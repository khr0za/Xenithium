// Xenithium · DeepSeek-V4.1 CSA on the device: compressor, indexer, selection (see csa_index.hpp).
#include "xenithium/kernels/attention/csa_index.hpp"

#include <algorithm>
#include <array>
#include <map>
#include <mutex>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>

#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/oneapi/backend/level_zero.hpp>

#include "xenithium/kernels/attention/qsa.hpp"  // qsa_select: the chunked exact top-512 (more than 16,384 rows)
#include "comm/mailbox_esimd.hpp"
#include "topk_wg.hpp"
#include "xenithium/rt/l0.hpp"

namespace xenithium::kernels {
namespace hop3 {
sycl::queue *copy_queue(sycl::queue &q);  // comm/wire_hop3.hpp
}
namespace {

namespace esimd = sycl::ext::intel::esimd;
namespace xmx = esimd::xmx;
using bf16 = csa_bf16;

constexpr int kL = kCsaLat, kID = kCsaIdxDim, kIH = kCsaIdxHeads, kBS = kCsaBlock;
constexpr int kStoreWg = 16;                  // ESIMD store work-group: 16 threads x 32 latent dims / 8 ik rows
constexpr int kDirectMax = 16384;           // rows a one-work-group select takes (topk_wg: counts < 32,768)
constexpr int kSelectSmallBound = 1024;     // select uses L=256 WG only for bound <= 1024 (rows * jobs >= 8), L=1024 above 1K
constexpr int kOpenRow = 2 * kL;            // floats per open entry: v | g
constexpr int kLocalRows = 2048, kLists = kDirectMax / kLocalRows;
constexpr int kListStride = 16 * kCsaTopK, kQuery = kID * kIH;
// The first eight lists hold winners. The remaining space holds the BF16
// query until scoring ends. Chunked selection can then reuse all 16 lists.
constexpr int kPackedAt = kLists * kCsaTopK;
static_assert(kPackedAt + kQuery / 2 <= kListStride);

struct SegW {
  const int32_t *rec = nullptr;
  int stride = 0, seg_rows = 0;
  const uint64_t *tree_mask = nullptr;
  const int32_t *tree_pos = nullptr;
  int first = 0;  // first query row owned by this rank
};

inline int popcount64_esimd(uint64_t x) SYCL_ESIMD_FUNCTION {
  return static_cast<int>(esimd::cbit(static_cast<uint32_t>(x)) + esimd::cbit(static_cast<uint32_t>(x >> 32)));
}

inline uint16_t f32_to_bf16_u16_esimd(float f) SYCL_ESIMD_FUNCTION {
  uint32_t u = sycl::bit_cast<uint32_t>(f);
  u += 0x7FFFu + ((u >> 16) & 1u);
  return static_cast<uint16_t>(u >> 16);
}

inline float bf16_u16_to_f32_esimd(uint16_t b) SYCL_ESIMD_FUNCTION {
  return sycl::bit_cast<float>(static_cast<uint32_t>(b) << 16);
}

// Quantize 32 fp32 latent values to OCP FP8 E4M3FN with 1 bf16 block scale (amax / 448).
inline void quant_e4m3_32(esimd::simd<float, 32> v, esimd::simd<uint8_t, 32> &q_out, float &scale_f32_out) SYCL_ESIMD_FUNCTION {
  const float amax = esimd::hmax<float>(esimd::abs(v));
  if (amax == 0.f) {
    scale_f32_out = 0.f;
    q_out = static_cast<uint8_t>(0);
    return;
  }
  const uint16_t sc_u = f32_to_bf16_u16_esimd(esimd::div_ieee(amax, 448.f));
  const float sc = bf16_u16_to_f32_esimd(sc_u);
  const float sc_safe = sc > 0.f ? sc : 1.17549435e-38f;
  scale_f32_out = sc_safe;
  const float inv = esimd::div_ieee(1.f, sc_safe);
  esimd::simd<float, 32> x = v * inv;
  x = esimd::max<float>(esimd::min<float>(x, esimd::simd<float, 32>(448.f)), esimd::simd<float, 32>(-448.f));
  esimd::simd<sycl::half, 32> hv = x * (1.f / 256.f);
  const esimd::simd<uint16_t, 32> u = hv.template bit_cast_view<uint16_t>();
  const esimd::simd<uint16_t, 32> sign = (u >> 8) & static_cast<uint16_t>(0x80u);
  esimd::simd<uint16_t, 32> mag = u & static_cast<uint16_t>(0x7FFFu);
  mag = mag + static_cast<uint16_t>(0x3Fu) + ((mag >> 7) & static_cast<uint16_t>(1u));
  const esimd::simd<uint16_t, 32> qm = esimd::min<uint16_t>(esimd::simd<uint16_t, 32>(mag >> 7), static_cast<uint16_t>(0x7Eu));
  const esimd::simd<uint16_t, 32> res = qm | sign;
  q_out = esimd::simd<uint8_t, 32>(res);
}

// Quantize 32 fp32 latent values to FP4 E2M1 (packed half-split: dims 0..15 low nibbles, 16..31 high nibbles)
// with 1 bf16 block scale (amax / 6).
inline void quant_e2m1_32(esimd::simd<float, 32> v, esimd::simd<uint8_t, 16> &q_out, float &scale_f32_out) SYCL_ESIMD_FUNCTION {
  const float amax = esimd::hmax<float>(esimd::abs(v));
  if (amax == 0.f) {
    scale_f32_out = 0.f;
    q_out = static_cast<uint8_t>(0);
    return;
  }
  const uint16_t sc_u = f32_to_bf16_u16_esimd(esimd::div_ieee(amax, 6.f));
  const float sc = bf16_u16_to_f32_esimd(sc_u);
  const float sc_safe = sc > 0.f ? sc : 1.17549435e-38f;
  scale_f32_out = sc_safe;
  const float inv = esimd::div_ieee(1.f, sc_safe);
  const esimd::simd<float, 32> x = v * inv;
  const esimd::simd<float, 32> ax = esimd::abs(x);
  esimd::simd<uint8_t, 32> c(static_cast<uint8_t>(0));
  c.merge(c + static_cast<uint8_t>(1), ax > 0.25f);
  c.merge(c + static_cast<uint8_t>(1), ax >= 0.75f);
  c.merge(c + static_cast<uint8_t>(1), ax > 1.25f);
  c.merge(c + static_cast<uint8_t>(1), ax >= 1.75f);
  c.merge(c + static_cast<uint8_t>(1), ax > 2.5f);
  c.merge(c + static_cast<uint8_t>(1), ax >= 3.5f);
  c.merge(c + static_cast<uint8_t>(1), ax > 5.0f);
  c.merge(c | static_cast<uint8_t>(8), (x < 0.f) & (c != static_cast<uint8_t>(0)));
  q_out = c.template select<16, 1>(0) | (c.template select<16, 1>(16) << 4);
}

struct Role {
  int ratio = 0;
  bool kv = false, idx = false, cand_src = false, cand_use = false;
  int xv = -1, xg = -1, xw = -1;  // columns of v, g, w in yx (-1: none)
};
Role role_of(const CsaShape &s, int layer) {
  const CsaLayer &L = s.layers[layer];
  Role r;
  r.ratio = L.ratio;
  if (L.ratio == 0) return r;
  r.kv = L.kv_src == layer;
  r.idx = L.topk_src == layer;
  r.cand_src = r.idx && layer == s.cand_src;
  r.cand_use = r.idx && s.cand_src >= 0 && s.cand_src < layer;
  int col = 0;
  if (r.kv) {
    r.xv = 0;
    col = kL;
    if (L.ratio == 2) r.xg = col, col += kL;
  }
  if (r.idx) r.xw = col;
  return r;
}

inline int phys_row(const int32_t *pages, int row) { return pages[row / kCsaPage] * kCsaPage + row % kCsaPage; }

inline const float *query_rope(const float *rope, const SegW &sw, int r) SYCL_ESIMD_FUNCTION {
  const SegRow sr = seg_row(sw.rec, sw.stride, sw.seg_rows, r);
  if (sr.slot < 0) return nullptr;
  int pos = sr.pos;
  if (sw.tree_mask) {
    const int dep = popcount64_esimd(sw.tree_mask[r]) - 1;
    pos = sw.tree_pos ? sw.tree_pos[r] : sr.pos - sr.j + (dep > 0 ? dep : 0);
  }
  return rope + static_cast<size_t>(pos) * kCsaRot;
}

inline esimd::simd<bf16, 16> pack_query_tile(esimd::simd<float, 16> v, const float *cr, int kq) SYCL_ESIMD_FUNCTION {
  constexpr int rot = (kID - kCsaRot) / 16;
  if (!cr) return esimd::simd<bf16, 16>(0.f);
  if (kq >= rot) {
    const auto rc = esimd::block_load<float, 8>(cr + (kq - rot) * 8);
    const auto rs = esimd::block_load<float, 8>(cr + kCsaRot / 2 + (kq - rot) * 8);
    const esimd::simd<float, 8> x0 = v.template select<8, 2>(0), x1 = v.template select<8, 2>(1);
    v.template select<8, 2>(0) = x0 * rc - x1 * rs;
    v.template select<8, 2>(1) = x0 * rs + x1 * rc;
  }
  return esimd::simd<bf16, 16>(v);
}

// A head shard changes the range of output tiles only. Packed IQB has a
// full-width tile stride in every 128-K group. Keep dense_gemm's full N
// split, ordered FP32 partial sums and final per-column INT8 scaling.
template <int M, bool I8>
class CsaProjectHeadsK;
template <int M, bool I8>
sycl::event project_head_tiles(sycl::queue &q, int rows, const bf16 *qr, const DenseWeights &w, const float *rope,
                               const SegW &sw, uint32_t *query, int rank, int cards) {
  constexpr int N = kIH * kID, tiles = N / 16, parts = 4, acc_elems = M * 16;
  const int local = tiles / cards, first = rank * local, k = w.k, groups = k / 128;
  const void *packed = w.w;
  const float *scale = w.scale;
  const sycl::nd_range<2> grid({static_cast<size_t>((rows + M - 1) / M), static_cast<size_t>(local) * parts}, {1, parts});
  return q.parallel_for<CsaProjectHeadsK<M, I8>>(grid, [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
#pragma clang fp reassociate(off)
    esimd::slm_init<parts * acc_elems * sizeof(float)>();
    constexpr auto stream = esimd::properties{esimd::cache_hint_L1<esimd::cache_hint::streaming>,
                                              esimd::cache_hint_L2<esimd::cache_hint::uncached>, esimd::alignment<16>};
    const int tile = first + static_cast<int>(it.get_group(1)), part = static_cast<int>(it.get_local_id(1));
    const int row0 = static_cast<int>(it.get_group(0)) * M;
    const int live = M == 8 ? rows - row0 : M;  // only M=8 can have a partial final group
    esimd::simd<float, acc_elems> acc(0.f);
    for (int g = part * groups / parts; g < (part + 1) * groups / parts; ++g) {
      const size_t base = (static_cast<size_t>(g) * tiles + tile) * kDenseCalls * kDenseCallElems;
      esimd::simd<bf16, M * 128> a(0.f);
#pragma unroll
      for (int r = 0; r < M; ++r)
        if (r < live)
          a.template select<128, 1>(r * 128) = esimd::block_load<bf16, 128>(qr + static_cast<size_t>(sw.first + row0 + r) * k + g * 128);
#pragma unroll
      for (int j = 0; j < kDenseCalls; ++j) {
        const size_t offset = base + j * kDenseCallElems;
        esimd::simd<bf16, kDenseCallElems> b;
        if constexpr (I8) {
          auto codes = esimd::block_load<int8_t, kDenseCallElems>(static_cast<const int8_t *>(packed) + offset, stream);
#pragma unroll
          for (int h = 0; h < 2; ++h) {
            const esimd::simd<float, 128> half = codes.template select<128, 1>(h * 128);
            b.template select<128, 1>(h * 128) = half;
          }
        } else {
          b = esimd::block_load<bf16, kDenseCallElems>(static_cast<const bf16 *>(packed) + offset, stream);
        }
        esimd::simd<bf16, acc_elems> x;
#pragma unroll
        for (int r = 0; r < M; ++r) x.template select<16, 1>(r * 16) = a.template select<16, 1>(r * 128 + j * 16);
        acc = xmx::dpas<8, M, float, float, bf16, bf16>(acc, b, x);
      }
    }
#pragma unroll
    for (int r = 0; r < M; ++r)
      esimd::slm_block_store<float, 16>(static_cast<uint32_t>((part * acc_elems + r * 16) * sizeof(float)),
                                        acc.template select<16, 1>(r * 16).read());
    esimd::barrier();
    for (int r = part; r < M && r < live; r += parts) {
      esimd::simd<float, 16> sum(0.f);
#pragma unroll
      for (int p = 0; p < parts; ++p)
        sum += esimd::slm_block_load<float, 16>(static_cast<uint32_t>((p * acc_elems + r * 16) * sizeof(float)));
      if constexpr (I8) sum *= esimd::block_load<float, 16>(scale + tile * 16);
      // Each producer owns 16 adjacent dimensions. Rotate in FP32, then
      // publish eight words at [row][head / 4][dim / 16][head % 4].
      const int row = sw.first + row0 + r, head = tile / 8, kq = tile % 8;
      auto a = pack_query_tile(sum, query_rope(rope, sw, row), kq);
      const int off = (head / 4 * 8 + kq) * 32 + (head % 4) * 8;
      esimd::block_store<uint32_t, 8>(query + row * kListStride + off, a.template bit_cast_view<uint32_t>().read());
    }
  });
}

sycl::event project_heads(sycl::queue &q, int rows, const bf16 *qr, const CsaIndexWeights &w, const SegW &sw,
                          uint32_t *query, int rank, int cards) {
  auto launch = [&]<int M>() {
    return w.iqb.kind == DenseKind::i8 ? project_head_tiles<M, true>(q, rows, qr, w.iqb, w.rope, sw, query, rank, cards)
                                       : project_head_tiles<M, false>(q, rows, qr, w.iqb, w.rope, sw, query, rank, cards);
  };
  switch (rows) {
    case 1: return launch.template operator()<1>();
    case 2: return launch.template operator()<2>();
    case 3: return launch.template operator()<3>();
    case 4: return launch.template operator()<4>();
    case 5: return launch.template operator()<5>();
    case 6: return launch.template operator()<6>();
    case 7: return launch.template operator()<7>();
    default: return launch.template operator()<8>();
  }
}

// ---- store: the compressor of a kv source (ESIMD; 16 threads/row x 32 dims, 128B/256B loads, 2.25 KB SLM) -------------
// Fuses on-the-fly FP8 (E4M3) or FP4 (E2M1) quantization with per-32 bf16 block scales when kv.fmt != bf16.
template <CsaKvFmt FMT>
class CsaStoreEsimdK;
template <CsaKvFmt FMT>
sycl::event store_launch(sycl::queue &q, const CsaShape &s, const Role &ro, int row0, int count, const CsaIndexWeights &w, const CsaKv &kv,
                         const SegW &sw, const CsaIndexScratch &sc) {
  const float *yx = sc.yx, *cn = w.c_norm, *ikn = w.ik_norm, *rope = w.rope;
  const bf16 *wik = w.ik;
  bf16 *lat = kv.lat, *ikc = kv.ik, *lat_s = kv.lat_s;
  uint8_t *lat_q = kv.lat_q;
  float *open = kv.open;
  const int32_t *pages0 = kv.pages, *rec = sw.rec;
  const int slot_pages = kv.slot_pages, rstride = sw.stride, seg_rows = sw.seg_rows, R = ro.ratio, xn = w.x.n, xg = ro.xg;
  const int open_rows = kv.open_rows > 0 ? kv.open_rows : kCsaOpen;
  const float eps = s.eps;
  constexpr uint32_t kRedOff = 0;                // 16 x 16 bytes = 256 B
  constexpr uint32_t kCsOff = kStoreWg * 16;     // 512 floats = 2048 B
  constexpr uint32_t kStoreSlm = kCsOff + kL * 4;
  return q.parallel_for<CsaStoreEsimdK<FMT>>(sycl::nd_range<1>(static_cast<size_t>(count) * kStoreWg, kStoreWg),
                                             [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
    esimd::slm_init<kStoreSlm>();
    const int r = row0 + static_cast<int>(it.get_group(0)), tid = static_cast<int>(it.get_local_id(0));
    const int d0 = tid * 32;
    const SegRow srw = seg_row(rec, rstride, seg_rows, r);
    if (srw.slot < 0) return;  // masked tail row: never mutate open or compressed KV pages
    const int p = srw.pos;
    const float *y = yx + static_cast<size_t>(r) * xn;
    if (R == 2 && p % 2 == 0) {
      float *o = open + (static_cast<size_t>(srw.slot) * open_rows + (p / 2) % open_rows) * kOpenRow;
      esimd::block_store<float, 32>(o + d0, esimd::block_load<float, 32>(y + d0));
      esimd::block_store<float, 32>(o + kL + d0, esimd::block_load<float, 32>(y + xg + d0));
    }
    if ((p + 1) % R) return;  // uniform across the work-group
    esimd::simd<float, 32> a;
    if (R == 1) {
      a = esimd::block_load<float, 32>(y + d0);
    } else {
      esimd::simd<float, 32> v0, g0;
      const bool prev_in_yx = srw.j >= 1 ||
                              (seg_rows == 1 && r > 0 && rec[(r - 1) * rstride + kSegSlot] == srw.slot &&
                               rec[(r - 1) * rstride + kSegPos] == p - 1);
      if (prev_in_yx) {
        const float *y0 = y - xn;
        v0 = esimd::block_load<float, 32>(y0 + d0);
        g0 = esimd::block_load<float, 32>(y0 + xg + d0);
      } else {
        const float *o = open + (static_cast<size_t>(srw.slot) * open_rows + ((p - 1) / 2) % open_rows) * kOpenRow;
        v0 = esimd::block_load<float, 32>(o + d0);
        g0 = esimd::block_load<float, 32>(o + kL + d0);
      }
      const esimd::simd<float, 32> v1 = esimd::block_load<float, 32>(y + d0);
      const esimd::simd<float, 32> g1 = esimd::block_load<float, 32>(y + xg + d0);
      const esimd::simd<float, 32> mx = esimd::max<float>(g0, g1);
      const esimd::simd<float, 32> e0 = esimd::exp(g0 - mx);
      const esimd::simd<float, 32> e1 = esimd::exp(g1 - mx);
      a = esimd::div_ieee(e0 * v0 + e1 * v1, e0 + e1);
    }
    esimd::simd<float, 4> s4(0.f);
    s4[0] = esimd::reduce<float>(a * a, std::plus<>());
    esimd::slm_block_store<float, 4>(kRedOff + static_cast<uint32_t>(tid * 16), s4);
    esimd::barrier();
    const float ss = esimd::reduce<float>(esimd::slm_block_load<float, 64>(kRedOff).template select<16, 4>(0), std::plus<>());
    const float inv = esimd::div_ieee(1.f, esimd::sqrt_ieee(ss / static_cast<float>(kL) + eps));
    esimd::simd<float, 32> csv = a * inv * esimd::block_load<float, 32>(cn + d0);
    esimd::slm_block_store<float, 32>(kCsOff + static_cast<uint32_t>(d0 * 4), csv);
    const int b = p / R;
    const float *cr = rope + static_cast<size_t>(b * R) * kCsaRot;
    const int32_t *pages = pages0 + static_cast<size_t>(srw.slot) * slot_pages;
    const size_t pr = static_cast<size_t>(phys_row(pages, b));
    if (d0 >= kL - kCsaRot) {
      const int m = (d0 - (kL - kCsaRot)) / 2;
      const esimd::simd<float, 16> rc = esimd::block_load<float, 16>(cr + m);
      const esimd::simd<float, 16> rs = esimd::block_load<float, 16>(cr + kCsaRot / 2 + m);
      const esimd::simd<float, 16> x0 = csv.template select<16, 2>(0), x1 = csv.template select<16, 2>(1);
      csv.template select<16, 2>(0) = x0 * rc - x1 * rs;
      csv.template select<16, 2>(1) = x0 * rs + x1 * rc;
    }
    if constexpr (FMT == CsaKvFmt::bf16) {
      esimd::block_store<bf16, 32>(lat + pr * kL + d0, esimd::simd<bf16, 32>(csv));
    } else if constexpr (FMT == CsaKvFmt::fp8) {
      esimd::simd<uint8_t, 32> q8;
      float sc_f;
      quant_e4m3_32(csv, q8, sc_f);
      esimd::block_store<uint8_t, 32>(lat_q + pr * kL + d0, q8);
      s4[0] = sc_f;
      esimd::slm_block_store<float, 4>(kRedOff + static_cast<uint32_t>(tid * 16), s4);
    } else {
      esimd::simd<uint8_t, 16> q4;
      float sc_f;
      quant_e2m1_32(csv, q4, sc_f);
      esimd::block_store<uint8_t, 16>(lat_q + pr * (kL / 2) + tid * 16, q4);
      s4[0] = sc_f;
      esimd::slm_block_store<float, 4>(kRedOff + static_cast<uint32_t>(tid * 16), s4);
    }
    esimd::barrier();  // unroped cs[512] visible in SLM for w.ik matvec; scales visible for coalesced store
    if constexpr (FMT != CsaKvFmt::bf16) {
      if (tid == 0) {
        const esimd::simd<float, 16> scf = esimd::slm_block_load<float, 64>(kRedOff).template select<16, 4>(0);
        esimd::block_store<bf16, 16>(lat_s + pr * kCsaQuantScales, esimd::simd<bf16, 16>(scf));
      }
    }

    esimd::simd<float, 8> kr;
#pragma unroll
    for (int jj = 0; jj < 8; ++jj) {
      const bf16 *wr = wik + static_cast<size_t>(tid * 8 + jj) * kL;
      esimd::simd<float, 128> vsum(0.f);
#pragma unroll
      for (int c = 0; c < kL; c += 128) {
        const esimd::simd<bf16, 128> wb = esimd::block_load<bf16, 128>(wr + c);
        const esimd::simd<float, 128> cv = esimd::slm_block_load<float, 128>(kCsOff + static_cast<uint32_t>(c * 4));
        vsum += esimd::simd<float, 128>(wb) * cv;
      }
      kr[jj] = esimd::reduce<float>(vsum, std::plus<>());
    }
    s4[0] = esimd::reduce<float>(kr * kr, std::plus<>());
    esimd::slm_block_store<float, 4>(kRedOff + static_cast<uint32_t>(tid * 16), s4);
    esimd::barrier();
    const float kss = esimd::reduce<float>(esimd::slm_block_load<float, 64>(kRedOff).template select<16, 4>(0), std::plus<>());
    const float kinv = esimd::div_ieee(1.f, esimd::sqrt_ieee(kss / static_cast<float>(kID) + eps));
    esimd::simd<float, 8> ks = kr * kinv * esimd::block_load<float, 8>(ikn + tid * 8);
    if (tid * 8 >= kID - kCsaRot) {
      const int m = (tid * 8 - (kID - kCsaRot)) / 2;
      const esimd::simd<float, 4> rc = esimd::block_load<float, 4>(cr + m);
      const esimd::simd<float, 4> rs = esimd::block_load<float, 4>(cr + kCsaRot / 2 + m);
      const esimd::simd<float, 4> x0 = ks.template select<4, 2>(0), x1 = ks.template select<4, 2>(1);
      ks.template select<4, 2>(0) = x0 * rc - x1 * rs;
      ks.template select<4, 2>(1) = x0 * rs + x1 * rc;
    }
    esimd::block_store<bf16, 8>(ikc + pr * kID + tid * 8, esimd::simd<bf16, 8>(ks));
  });
}

sycl::event store(sycl::queue &q, const CsaShape &s, const Role &ro, int rows, const CsaIndexWeights &w, const CsaKv &kv, const SegW &sw,
                  const CsaIndexScratch &sc, std::optional<sycl::event> &first) {
  auto launch = [&](int r0, int n) {
    if (kv.fmt == CsaKvFmt::fp8) return store_launch<CsaKvFmt::fp8>(q, s, ro, r0, n, w, kv, sw, sc);
    if (kv.fmt == CsaKvFmt::fp4) return store_launch<CsaKvFmt::fp4>(q, s, ro, r0, n, w, kv, sw, sc);
    return store_launch<CsaKvFmt::bf16>(q, s, ro, r0, n, w, kv, sw, sc);
  };
  // At R > 32 with ratio 2 and open_rows == 32, row 0 (odd p0) reads open[(p0-1)/2 % 32] while row 63 (even)
  // writes the same slot. Split into [0..31] then [32..rows-1] on the in-order queue so row 0 finishes first.
  const int open_rows = kv.open_rows > 0 ? kv.open_rows : kCsaOpen;
  if (ro.ratio == 2 && rows > kStepRows32 && open_rows < kStepRows64 &&
      (sw.seg_rows == 0 || sw.seg_rows == 1 || seg_size(rows, sw.seg_rows) > kStepRows32)) {
    first = launch(0, kStepRows32);
    return launch(kStepRows32, rows - kStepRows32);
  }
  return launch(0, rows);
}

// ---- score: the scored rows of each row (ESIMD, DPAS; one work-group of NT threads per (row, 16 scored rows)) ------
// C [8 heads][16 rows] per head block (4 blocks) over the 8 chunks of 16 dims: A = iq (fp32 GEMM output, the rope on the
// last 4 chunks, then bf16), B = the 16 rows' index keys. score = sum_h relu(C[h]) iw[h] in head order, stored as an
// order key. Scored row e is row e (full) or the e-th row of the candidate blocks (cand_use). The e == 0 work-group
// writes the row's count. A row with 512 or fewer scored rows needs no score (the select takes them all).
// Thread t computes the head blocks t 4 / NT .. (t + 1) 4 / NT. Each thread reads the 16 key rows in two halves of 64
// dims (16 x 128 B block loads, the VNNI order built in registers) and runs the DPAS chain of each head block over the 8
// chunks in order. relu(C) of each block goes to SLM; thread 0 forms the head-order sum. keep_scores retains
// this original path as the replicated reference.
template <int NT>
class CsaScoreFastK;
template <int NT>
sycl::event score_fast(sycl::queue &q, const CsaShape &s, const Role &ro, int rows, const CsaIndexWeights &w, const CsaKv &kv, const CsaSel *cand,
                       const SegW &sw, int bound, const CsaIndexScratch &sc) {
  constexpr int HPT = 4 / NT;  // head blocks (of 8 heads) per thread
  const float *yiq = sc.yiq, *yx = sc.yx, *rope = w.rope;
  const bf16 *ikc = kv.ik;
  const int32_t *pages0 = kv.pages, *rec = sw.rec;
  const uint64_t *tmask = sw.tree_mask;
  const int32_t *tpos = sw.tree_pos;
  const int32_t *cblk = cand ? cand->blocks : nullptr, *cnb = cand ? cand->nblocks : nullptr;
  uint32_t *out = sc.score;
  int32_t *cnt_out = sc.cnt;
  const int slot_pages = kv.slot_pages, rstride = sw.stride, seg_rows = sw.seg_rows, R = ro.ratio, xn = w.x.n, xw = ro.xw;
  const int stride = sc.score_stride, cbs = s.cand_blocks;
  const int nchunk = (bound + 15) / 16;
  return q.parallel_for<CsaScoreFastK<NT>>(sycl::nd_range<2>({static_cast<size_t>(rows), static_cast<size_t>(nchunk) * NT}, {1, NT}),
                                           [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
    if constexpr (NT > 1) esimd::slm_init<4 * 128 * 4>();
    const int r = static_cast<int>(it.get_global_id(0)), e0 = static_cast<int>(it.get_group(1)) * 16, t = static_cast<int>(it.get_local_id(1));
    const SegRow srw = seg_row(rec, rstride, seg_rows, r);
    if (srw.slot < 0) {
      if (e0 == 0 && t == 0) cnt_out[r] = 0;
      return;
    }
    const int p0 = srw.pos - srw.j;
    int p = srw.pos;
    int nv = (p + 1) / R;
    if (tmask) {
      const int dep = popcount64_esimd(tmask[r]) - 1;
      p = tpos ? tpos[r] : (p0 + (dep > 0 ? dep : 0));
      nv = p0 / R;
    }
    const int32_t *bl = cblk ? cblk + static_cast<size_t>(r) * cbs : nullptr;
    int cnt = nv;
    if (bl) {
      const int nb = cnb[r];
      cnt = nb ? kBS * (nb - 1) + nv - kBS * bl[nb - 1] : 0;
    }
    if (e0 == 0 && t == 0) cnt_out[r] = cnt;
    if (cnt <= kCsaTopK || e0 >= cnt) return;  // the same for every thread of the work-group
    const int32_t *pages = pages0 + static_cast<size_t>(srw.slot) * slot_pages;
    uint32_t roff[16];
#pragma unroll
    for (int pp = 0; pp < 16; ++pp) {
      int e = e0 + pp;
      e = e < cnt ? e : cnt - 1;
      const int row = bl ? bl[e / kBS] * kBS + e % kBS : e;
      roff[pp] = static_cast<uint32_t>(phys_row(pages, row) * kID);
    }
    const float *qrow = yiq + static_cast<size_t>(r) * kIH * kID;
    const float *cr = rope + static_cast<size_t>(p) * kCsaRot;
    esimd::simd<float, 128 * HPT> c(0.f);
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      esimd::simd<bf16, 1024> kt;  // [16 rows][64 dims]
#pragma unroll
      for (int pp = 0; pp < 16; ++pp) kt.template select<64, 1>(pp * 64) = esimd::block_load<bf16, 64>(ikc + roff[pp] + h * 64);
      esimd::simd<uint32_t, 512> kd = kt.template bit_cast_view<uint32_t>();  // [16 rows][32 dim pairs]
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int kq = h * 4 + j;
        esimd::simd<uint32_t, 128> bd;
#pragma unroll
        for (int pp = 0; pp < 8; ++pp) bd.template select<16, 1>(pp * 16) = kd.template select<16, 32>(j * 8 + pp);
        const esimd::simd<bf16, 256> bk = bd.template bit_cast_view<bf16>();
        const bool rot = kq >= (kID - kCsaRot) / 16;
        esimd::simd<float, 8> rc(1.f), rs(0.f);
        if (rot) {
          const int m0 = kq * 8 - (kID - kCsaRot) / 2;
          rc = esimd::block_load<float, 8>(cr + m0);
          rs = esimd::block_load<float, 8>(cr + kCsaRot / 2 + m0);
        }
#pragma unroll
        for (int hh = 0; hh < HPT; ++hh) {
          const int hb = t * HPT + hh;
          esimd::simd<bf16, 128> a;
#pragma unroll
          for (int rr = 0; rr < 8; ++rr) {
            esimd::simd<float, 16> v = esimd::block_load<float, 16>(qrow + (hb * 8 + rr) * kID + kq * 16);
            if (rot) {
              const esimd::simd<float, 8> x0 = v.template select<8, 2>(0), x1 = v.template select<8, 2>(1);
              v.template select<8, 2>(0) = x0 * rc - x1 * rs;
              v.template select<8, 2>(1) = x0 * rs + x1 * rc;
            }
            a.template select<16, 1>(rr * 16) = v;
          }
          esimd::simd<float, 128> cc = c.template select<128, 1>(hh * 128);
          cc = xmx::dpas<8, 8, float, float, bf16, bf16>(cc, bk, a);
          c.template select<128, 1>(hh * 128) = cc;
        }
      }
    }
    if constexpr (NT > 1) {
#pragma unroll
      for (int hh = 0; hh < HPT; ++hh)
        esimd::slm_block_store<float, 128>(static_cast<uint32_t>((t * HPT + hh) * 128 * 4), c.template select<128, 1>(hh * 128));
      esimd::barrier();
      if (t != 0) return;
    }
    const esimd::simd<float, 32> wv = esimd::block_load<float, 32>(yx + static_cast<size_t>(r) * xn + xw) * kCsaIdxScale;
    esimd::simd<float, 16> acc(0.f);
#pragma unroll
    for (int hb = 0; hb < 4; ++hb) {
      esimd::simd<float, 128> cc;
      if constexpr (NT > 1) cc = esimd::slm_block_load<float, 128>(static_cast<uint32_t>(hb * 128 * 4));
      else cc = c.template select<128, 1>(hb * 128);
#pragma unroll
      for (int rr = 0; rr < 8; ++rr) {
        esimd::simd<float, 16> v = cc.template select<16, 1>(rr * 16);
        v.merge(esimd::simd<float, 16>(0.f), v < 0.f);
        acc += v * static_cast<float>(wv[hb * 8 + rr]);
      }
    }
    const esimd::simd<uint32_t, 16> bits = acc.template bit_cast_view<uint32_t>();
    esimd::simd<uint32_t, 16> key = bits | 0x80000000u;
    key.merge(~bits, (bits & 0x80000000u) != 0u);
    const esimd::simd<uint32_t, 16> idx(0u, 1u);
    uint32_t *dst = out + static_cast<size_t>(r) * stride + e0;
    if (e0 + 16 <= cnt) esimd::block_store<uint32_t, 16>(dst, key);
    else esimd::scatter<uint32_t, 16>(dst, idx * 4u, key, idx < static_cast<uint32_t>(cnt - e0));
  });
}

// Dedicated integer all-gather. No arithmetic crosses a rank boundary.
// Each destination has two banks. A sender cannot enter round n+2 until
// every peer has sent n+1, after draining n. Send and take update each
// other's bank word on separate in-order launches, also on graph replay.
constexpr int kMsg = 64, kBank = kCsaMaxRows * (kCsaMaxCandBlocks + kMsg);
constexpr int kInbox = 2 * kBank + kMsg;
static_assert(kBank >= 7 * kLists * kCsaTopK * 2 && kBank >= 7 * kQuery);
enum class Share { query, winners, ids, blocks };

template <Share S, bool Send>
class CsaIndexExchangeK;
template <Share S, bool Send>
sycl::event exchange_pass(sycl::queue &q, const CsaIndexScratch &sc, int rows, int columns, const CsaSel &sel) {
  const auto tp = sc.tp;
  auto *own = tp.inbox[tp.rank];
  auto *keys = sc.cand_key;
  const int32_t *cnt = sc.cnt;
  auto *ids = S == Share::winners ? sc.cand_id : S == Share::blocks ? sel.blocks : sel.ids;
  auto *counts = S == Share::blocks ? sel.nblocks : sel.n;
  const int width = S == Share::query ? kQuery : S == Share::winners ? columns * 2 * kCsaTopK : (columns / kMsg + 1) * kMsg;
  const int messages = width / kMsg;
  return q.parallel_for<CsaIndexExchangeK<S, Send>>(sycl::range<1>(static_cast<size_t>(rows) * messages), [=](sycl::id<1> it) SYCL_ESIMD_KERNEL {
    const int i = static_cast<int>(it[0]), r = i / messages, col = (i % messages) * kMsg;
    const int owner = S == Share::query ? col / (kQuery / tp.size)
                    : S == Share::winners ? (col / (2 * kCsaTopK)) % tp.size
                    : row_owner(r, rows);
    const int bank = static_cast<int>(own[2 * kBank + (Send ? 0 : 1)] & 1u);
    if (i == 0) own[2 * kBank + (Send ? 1 : 0)] = static_cast<uint32_t>(Send ? bank : (bank ^ 1));
    if ((owner == tp.rank) != Send) return;
    const int at = bank * kBank + i * kMsg;
    esimd::simd<uint32_t, kMsg> v(0u);
    if constexpr (!Send) v = mail::mail_take<kMsg>(own + at, kPairMailEmpty, tp.wait_cycles, tp.error, 0u);
    if constexpr (S == Share::query) {
      // Zero-extension keeps every BF16 bit pattern distinct from the empty word.
      uint32_t *p = keys + r * kListStride + kPackedAt + col / 2;
      if constexpr (Send) {
        auto a = esimd::block_load<uint32_t, 32>(p);
        v = a.template bit_cast_view<uint16_t>().read();
      } else {
        esimd::simd<uint16_t, kMsg> a = v;
        esimd::block_store<uint32_t, 32>(p, a.template bit_cast_view<uint32_t>().read());
      }
    } else if constexpr (S == Share::winners) {
      // Store the key's high bit alongside the nonnegative id. A 31-bit
      // id of INT_MAX cannot occur (ids are strictly below the row count).
      const int off = r * kListStride + col / 2;
      if constexpr (Send) {
        const int tile = col / (2 * kCsaTopK), first = (col / 2) % kCsaTopK;
        const esimd::simd<uint32_t, 32> lane(0u, 1u);
        const auto pos = lane + static_cast<uint32_t>(tile * kLocalRows + first);
        const auto live = pos < static_cast<uint32_t>(cnt[r]);
        const auto pad = pos >= static_cast<uint32_t>(cnt[r]);
        auto key = esimd::gather<uint32_t, 32>(keys + off, lane * 4u, live);
        esimd::simd<uint32_t, 32> id = esimd::gather<int32_t, 32>(ids + off, lane * 4u, live);
        key.merge(0u, pad);
        id.merge(0u, pad);
        v.template select<32, 1>(0) = key & 0x7fffffffu;
        v.template select<32, 1>(32) = id | (key & 0x80000000u);
      } else {
        const esimd::simd<uint32_t, 32> id = v.template select<32, 1>(32);
        esimd::block_store<uint32_t, 32>(keys + off, v.template select<32, 1>(0).read() | (id & 0x80000000u));
        esimd::block_store<int32_t, 32>(ids + off, esimd::simd<int32_t, 32>(id & 0x7fffffffu));
      }
    } else {
      int32_t *p = ids + r * columns;
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        const esimd::simd<uint32_t, 32> lane(static_cast<uint32_t>(col + j * 32), 1u);
        if constexpr (Send) {
          const uint32_t n = counts[r];
          auto a = esimd::gather<int32_t, 32>(p, lane * 4u, lane < n);
          a.merge(0, lane >= n);
          v.template select<32, 1>(j * 32) = a;
        } else {
          const esimd::simd<int32_t, 32> a = v.template select<32, 1>(j * 32).read();
          esimd::scatter<int32_t, 32>(p, lane * 4u, a, lane < static_cast<uint32_t>(columns));
        }
      }
      if (col + kMsg > columns) {
        if constexpr (Send) v[columns - col] = counts[r];
        else counts[r] = static_cast<int>(v[columns - col]);
      }
    }
    if constexpr (Send) {
#pragma unroll
      for (int dst = 0; dst < 4; ++dst)
        if (dst != tp.rank) mail::mail_send<kMsg>(tp.inbox[dst] + at, v, kPairMailEmpty, 0u);
    }
  });
}

template <Share S>
sycl::event share(sycl::queue &q, const CsaIndexScratch &sc, int rows, int columns, const CsaSel &sel, std::optional<sycl::event> &sent) {
  sent = exchange_pass<S, true>(q, sc, rows, columns, sel);
  return exchange_pass<S, false>(q, sc, rows, columns, sel);
}

// One item writes one [4 heads][16 dims] BF16 operand. Keep the FP32
// projection read-only. The transposed stores overlap unread head data
// if scheduled independently in the original in-place layout.
class CsaPrepareIndexK;
sycl::event prepare_query(sycl::queue &q, int rows, const CsaIndexWeights &w, const SegW &sw,
                          const CsaIndexScratch &sc, int rank, int cards) {
  const int quads = kIH / (4 * cards);
  const float *rope = w.rope;
  const float *yiq = sc.yiq;
  uint32_t *packed = sc.cand_key + kPackedAt;
  return q.parallel_for<CsaPrepareIndexK>(sycl::range<1>(static_cast<size_t>(rows) * quads * 8), [=](sycl::id<1> it) SYCL_ESIMD_KERNEL {
    const int i = static_cast<int>(it[0]), r = sw.first + i / (quads * 8), quad = rank * quads + (i / 8) % quads, kq = i % 8;
    const float *cr = query_rope(rope, sw, r);
    const float *input = yiq + r * kQuery + quad * 512;
    esimd::simd<bf16, 64> a(0.f);
    if (cr) {
#pragma unroll
      for (int rr = 0; rr < 4; ++rr)
        a.template select<16, 1>(rr * 16) = pack_query_tile(esimd::block_load<float, 16>(input + rr * kID + kq * 16), cr, kq);
    }
    esimd::block_store<uint32_t, 32>(packed + r * kListStride + (quad * 8 + kq) * 32, a.template bit_cast_view<uint32_t>().read());
  });
}

// Reuse the staged BF16 query after the last DPAS. Each radix pass has
// independent counters, so a fast thread cannot overwrite a previous pass.
constexpr uint32_t kQuerySlm = kQuery * sizeof(bf16);
constexpr uint32_t kStripes = 8, kPassBytes = kStripes * 16 * sizeof(uint32_t);
constexpr uint32_t kPrefixAt = 8 * kPassBytes;
static_assert(kPrefixAt == 32 * 128 && kPrefixAt + 32 * sizeof(uint32_t) <= kQuerySlm);

// Keep ranks in lane order. A packed count is (equal << 16) | greater.
// Neither half can carry into the other in a 2048-element work-group.
inline esimd::simd<uint32_t, 16> lane_prefix(esimd::simd<uint32_t, 16> v) SYCL_ESIMD_FUNCTION {
  esimd::simd<uint32_t, 32> padded(0u);
  auto lanes = padded.template select<16, 1>(16);
  lanes = v;
  lanes += padded.template select<16, 1>(15).read();
  lanes += padded.template select<16, 1>(14).read();
  lanes += padded.template select<16, 1>(12).read();
  lanes += padded.template select<16, 1>(8).read();
  return lanes.read();
}

inline void local_select(esimd::simd<uint32_t, 64> keys, int t, int n, int start, const int32_t *bl,
                         uint32_t *out_key, int32_t *out_id) SYCL_ESIMD_FUNCTION {
  uint32_t threshold = 0, need = kCsaTopK;
  esimd::barrier();  // all 32 threads have finished reading the query
  if (n > kCsaTopK) {
    esimd::slm_block_store<uint32_t, 32>(t * 128u, esimd::simd<uint32_t, 32>(0u));
    esimd::barrier();
    // need is the one-based rank within the surviving prefix. Count
    // only live keys with that prefix, in descending digit order.
    const esimd::simd<uint32_t, 16> lane(0u, 1u);
#pragma nounroll
    for (int pass = 0; pass < 8; ++pass) {
      const int shift = 28 - 4 * pass;
      const uint32_t mask = 0xfffffff0u << shift, base = pass * kPassBytes;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const esimd::simd<uint32_t, 16> v = keys.template select<16, 1>(16 * j);
        const auto live = lane + static_cast<uint32_t>(64 * t + 16 * j) < static_cast<uint32_t>(n);
        const auto bin = 15u - ((v >> shift) & 15u);
        esimd::slm_atomic_update<esimd::atomic_op::inc, uint32_t, 16>(
            base + (t % kStripes) * 64u + bin * 4u, live & ((v & mask) == threshold));
      }
      esimd::barrier();
      esimd::simd<uint32_t, 16> counts(0u);
#pragma unroll
      for (uint32_t stripe = 0; stripe < kStripes; ++stripe)
        counts += esimd::slm_block_load<uint32_t, 16>(base + stripe * 64u);
      auto cumulative = lane_prefix(counts);
      esimd::simd<uint32_t, 16> digits = 15u - lane;
      digits.merge(0u, cumulative < need);
      const uint32_t digit = esimd::hmax<uint32_t>(digits);
      cumulative.merge(0u, cumulative >= need);
      need -= esimd::hmax<uint32_t>(cumulative);
      threshold |= digit << shift;
    }
  }
  // The remaining rank is exactly the number of threshold ties to keep.
  // Emit in input order, including for a partial tile with no pruning.
  const esimd::simd<uint32_t, 64> pos(static_cast<uint32_t>(64 * t), 1u);
  const auto live = pos < static_cast<uint32_t>(n);
  esimd::simd<uint32_t, 64> flags(0u);
  flags.merge(1u, live & (keys > threshold));
  flags.merge(0x10000u, live & (keys == threshold));
  esimd::slm_scalar_store<uint32_t>(kPrefixAt + 4 * t, esimd::reduce<uint32_t>(flags, std::plus<>()));
  esimd::barrier();
  auto scan = esimd::slm_block_load<uint32_t, 32>(kPrefixAt);
  scan.merge(0u, esimd::simd<uint32_t, 32>(0u, 1u) >= static_cast<uint32_t>(t));
  uint32_t before = esimd::reduce<uint32_t>(scan, std::plus<>());
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const esimd::simd<uint32_t, 16> f = flags.template select<16, 1>(16 * j);
    auto inclusive = lane_prefix(f);
    const auto prior = before + inclusive - f;
    const esimd::simd<uint32_t, 16> ng = prior & 65535u, ne = prior >> 16;
    const auto slot = ng + esimd::min<uint32_t>(ne, need);
    const auto take = ((f == 1u) | ((f == 0x10000u) & (ne < need))) & (slot < static_cast<uint32_t>(kCsaTopK));
    const auto dst = slot * 4u;
    const esimd::simd<uint32_t, 16> e(static_cast<uint32_t>(start + 64 * t + 16 * j), 1u);
    esimd::simd<int32_t, 16> id = e;
    if (bl) {
      const auto blocks = esimd::gather<int32_t, 16>(bl, (e / kBS) * 4u, take);
      id = blocks * kBS + esimd::simd<int32_t, 16>(e % kBS);
    }
    if (out_key) esimd::scatter<uint32_t, 16>(out_key, dst, keys.template select<16, 1>(16 * j).read(), take);
    esimd::scatter<int32_t, 16>(out_id, dst, id, take);
    before += static_cast<uint32_t>(inclusive[15]);
  }
}

// A work-group stages the prepared query once. In fused mode each
// thread owns four adjacent tiles and keeps their order keys in registers.
template <int W, bool Fused, bool Direct>
class CsaPreparedScoreK;
template <int W, bool Fused, bool Direct = false>
sycl::event prepared_score(sycl::queue &q, const CsaShape &s, const Role &ro, int rows, const CsaIndexWeights &w,
                           const CsaKv &kv, const CsaSel *cand, const SegW &sw, int bound, int rank, int cards,
                           const CsaIndexScratch &sc, const CsaSel &sel) {
  static_assert(!Fused || W * 64 == kLocalRows);
  static_assert(!Direct || Fused);
  const uint32_t *packed = sc.cand_key + kPackedAt;
  const float *yx = sc.yx;
  const bf16 *ikc = kv.ik;
  const int32_t *pages0 = kv.pages;
  const int32_t *cblk = cand ? cand->blocks : nullptr, *cnb = cand ? cand->nblocks : nullptr;
  uint32_t *out = sc.score, *winners = sc.cand_key;
  int32_t *cnt_out = sc.cnt, *winner_id = Direct ? sel.ids : sc.cand_id, *selected = sel.n;
  const int slot_pages = kv.slot_pages, R = ro.ratio, xn = w.x.n, xw = ro.xw;
  const int stride = sc.score_stride, cbs = s.cand_blocks;
  const int nchunk = (bound + 15) / 16;
  const int mt = Fused ? 4 : std::clamp((rows * nchunk + 2047) / 2048, 1, 16);
  const int ngrp = (nchunk + W * mt - 1) / (W * mt);
  const int local = (ngrp + cards - 1) / cards;
  const sycl::nd_range<2> grid({static_cast<size_t>(rows), static_cast<size_t>(local) * W}, {1, W});
  return q.parallel_for<CsaPreparedScoreK<W, Fused, Direct>>(grid, [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
    esimd::slm_init<kQuerySlm>();
    const int r = sw.first + static_cast<int>(it.get_global_id(0)), group = static_cast<int>(it.get_group(1));
    const int g = group * cards + rank, t = static_cast<int>(it.get_local_id(1));
    const SegRow sr = seg_row(sw.rec, sw.stride, sw.seg_rows, r);
    if (sr.slot < 0) {
      if (group == 0 && t == 0) {
        cnt_out[r] = 0;
        if constexpr (Direct) selected[r] = 0;
      }
      return;
    }
    const int nv = sw.tree_mask ? (sr.pos - sr.j) / R : (sr.pos + 1) / R;
    const int32_t *bl = cblk ? cblk + static_cast<size_t>(r) * cbs : nullptr;
    int cnt = nv;
    if (bl) {
      const int nb = cnb[r];
      cnt = nb ? kBS * (nb - 1) + nv - kBS * bl[nb - 1] : 0;
    }
    if (group == 0 && t == 0) {
      cnt_out[r] = cnt;
      if constexpr (Direct) selected[r] = cnt < kCsaTopK ? cnt : kCsaTopK;
    }
    const int start = g * W * mt * 16;
    if (start >= cnt || (!Fused && cnt <= kCsaTopK)) return;
    const uint32_t *qrow = packed + static_cast<size_t>(r) * kListStride;
#pragma unroll
    for (int pi = 0; pi < 32 / W; ++pi) {
      const int pc = t * (32 / W) + pi, hb = pc / 8, kq = pc % 8;
#pragma unroll
      for (int half = 0; half < 2; ++half) {
        const auto a = esimd::block_load<uint32_t, 32>(qrow + ((2 * hb + half) * 8 + kq) * 32);
        esimd::slm_block_store<uint32_t, 32>(static_cast<uint32_t>(pc * 256 + half * 128), a);
      }
    }
    esimd::barrier();
    const int32_t *pages = pages0 + static_cast<size_t>(sr.slot) * slot_pages;
    const esimd::simd<float, 32> wv = esimd::block_load<float, 32>(yx + static_cast<size_t>(r) * xn + xw) * kCsaIdxScale;
    esimd::simd<uint32_t, 64> local_keys(0u);
#pragma nounroll
    for (int m = 0; m < mt; ++m) {
      const int e0 = start + (Fused ? t * 4 + m : m * W + t) * 16;
      if (cnt <= kCsaTopK || e0 >= cnt) break;
      uint32_t roff[16];
#pragma unroll
      for (int pp = 0; pp < 16; ++pp) {
        int e = e0 + pp;
        e = e < cnt ? e : cnt - 1;
        const int row = bl ? bl[e / kBS] * kBS + e % kBS : e;
        roff[pp] = static_cast<uint32_t>(phys_row(pages, row) * kID);
      }
      esimd::simd<float, 512> c(0.f);
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        esimd::simd<bf16, 1024> kt;  // [16 rows][64 dims]
#pragma unroll
        for (int pp = 0; pp < 16; ++pp) kt.template select<64, 1>(pp * 64) = esimd::block_load<bf16, 64>(ikc + roff[pp] + h * 64);
        esimd::simd<uint32_t, 512> kd = kt.template bit_cast_view<uint32_t>();  // [16 rows][32 dim pairs]
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const int kq = h * 4 + j;
          esimd::simd<uint32_t, 128> bd;
#pragma unroll
          for (int pp = 0; pp < 8; ++pp) bd.template select<16, 1>(pp * 16) = kd.template select<16, 32>(j * 8 + pp);
          const esimd::simd<bf16, 256> bk = bd.template bit_cast_view<bf16>();
#pragma unroll
          for (int hb = 0; hb < 4; ++hb) {
            esimd::simd<uint32_t, 64> au = esimd::slm_block_load<uint32_t, 64>(static_cast<uint32_t>((hb * 8 + kq) * 256));
            const esimd::simd<bf16, 128> a = au.template bit_cast_view<bf16>();
            esimd::simd<float, 128> cc = c.template select<128, 1>(hb * 128);
            cc = xmx::dpas<8, 8, float, float, bf16, bf16>(cc, bk, a);
            c.template select<128, 1>(hb * 128) = cc;
          }
        }
      }
      esimd::simd<float, 16> acc(0.f);
#pragma unroll
      for (int hb = 0; hb < 4; ++hb) {
        esimd::simd<float, 128> cc = c.template select<128, 1>(hb * 128);
#pragma unroll
        for (int rr = 0; rr < 8; ++rr) {
          esimd::simd<float, 16> v = cc.template select<16, 1>(rr * 16);
          v.merge(esimd::simd<float, 16>(0.f), v < 0.f);
          acc += v * static_cast<float>(wv[hb * 8 + rr]);
        }
      }
      const esimd::simd<uint32_t, 16> bits = acc.template bit_cast_view<uint32_t>();
      esimd::simd<uint32_t, 16> key = bits | 0x80000000u;
      key.merge(~bits, (bits & 0x80000000u) != 0u);
      const esimd::simd<uint32_t, 16> idx(0u, 1u);
      if constexpr (Fused) {
        key.merge(0u, idx >= static_cast<uint32_t>(cnt - e0));
        // Fixed vector regions keep the four runs distinct across
        // iterations, including when the last run ends at a partial tile.
        if (m == 0) local_keys.template select<16, 1>(0) = key;
        else if (m == 1) local_keys.template select<16, 1>(16) = key;
        else if (m == 2) local_keys.template select<16, 1>(32) = key;
        else local_keys.template select<16, 1>(48) = key;
      } else {
        uint32_t *dst = out + static_cast<size_t>(r) * stride + e0;
        if (e0 + 16 <= cnt) esimd::block_store<uint32_t, 16>(dst, key);
        else esimd::scatter<uint32_t, 16>(dst, idx * 4u, key, idx < static_cast<uint32_t>(cnt - e0));
      }
    }
    if constexpr (Direct) {
      // The sole group emits in input order, including ties and partial
      // candidate blocks. There is no subsequent consumer of score keys.
      local_select(local_keys, t, cnt, 0, bl, nullptr, winner_id + r * kCsaTopK);
    } else if constexpr (Fused) {
      const int off = r * kListStride + g * kCsaTopK;
      local_select(local_keys, t, cnt - start < kLocalRows ? cnt - start : kLocalRows, start, bl, winners + off, winner_id + off);
    }
  });
}

// ---- topk_f: the exact top K of one work-group of L items, the result of topk_wg (topk_wg.hpp: ties to the lowest
// index, ascending) with fewer group-wide steps. (1) No valid count: every key is valid.
// (2) One 64-bit OR reduction gives the OR and the AND of the keys. The highest bit where they differ is the highest bit
// where kmax and kmin differ, and every key has the same bits above it, so the start prefix is the same. The caller
// forms the item's part v (its keys i = li, li + L, ...) while it fills the SLM keys. (3) One barrier per radix pass:
// every sub-group finds the digit itself (no shared digit), with three histogram buffers H3 (3 x 256; pass p clears the
// buffer of pass p + 2, which the scans of pass p - 1 read before this pass's barrier).
template <int L, class Key, class Id>
void topk_f(sycl::nd_item<1> it, uint32_t *H3, int N, uint64_t v, Key key, Id id, int K, int32_t *out, int32_t *out_n) {
  const auto grp = it.get_group();
  const auto sg = it.get_sub_group();
  const int li = static_cast<int>(it.get_local_id(0));
  const bool all = N <= K;
  uint32_t T = 0;
  int need = 0;
  if (!all) {
    v = sycl::reduce_over_group(grp, v, sycl::bit_or<uint64_t>());
    const uint32_t kor = static_cast<uint32_t>(v >> 32), kand = ~static_cast<uint32_t>(v);
    const uint32_t diff = kor ^ kand;
    need = K;
    for (int i = li; i < 512; i += L) H3[i] = 0;
    sycl::group_barrier(grp);  // the SLM keys and the cleared buffers 0 and 1
    if (diff == 0) {
      T = kor;
    } else {
      int left = 32 - sycl::clz(diff);
      uint32_t prefix = left == 32 ? 0u : (kor >> left) << left;
      const int SG = static_cast<int>(sg.get_local_linear_range()), ln = static_cast<int>(sg.get_local_linear_id());
      bool stop = false;
      for (int p = 0; left > 0; ++p) {
        const int wdt = left < 8 ? left : 8, shift = left - wdt;
        const uint32_t dmask = (1u << wdt) - 1u;
        const uint32_t himask = left == 32 ? 0u : ~((1u << left) - 1u);
        uint32_t *H = H3 + (p % 3) * 256;
        using slm_add = sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::work_group, sycl::access::address_space::local_space>;
        // The keys share their top bits, so in the first pass most keys hit one or two bins, and the SLM adds to one
        // bin wait for each other. Each sub-group first adds up its lanes of the same digit (two rounds: the largest
        // remaining digit, one add by lane 0), and the lanes still left add 1 each. The same histogram.
        for (int b0 = 0; b0 < N; b0 += L) {
          const int i = b0 + li;
          int d = -1;
          if (i < N) {
            const uint32_t k = key(i);
            if ((k & himask) == prefix) d = static_cast<int>((k >> shift) & dmask);
          }
#pragma unroll
          for (int rr = 0; rr < 2; ++rr) {
            const int ld = sycl::reduce_over_group(sg, d, sycl::maximum<int>());
            if (ld < 0) break;
            const bool mine = d == ld;
            const int c = sycl::reduce_over_group(sg, mine ? 1 : 0, sycl::plus<int>());
            if (ln == 0) slm_add(H[ld]).fetch_add(static_cast<uint32_t>(c));
            if (mine) d = -1;
          }
          if (d >= 0) slm_add(H[d]).fetch_add(1u);
        }
        sycl::group_barrier(grp);
        // the digit: the bins from the top, SG at a time, to the bin where the count reaches need (one lane, h > 0)
        const int nbin = static_cast<int>(dmask) + 1;
        int base = 0, dsel = 0, csel = 0, esel = 0;
        for (int j0 = 0; j0 < nbin; j0 += SG) {
          const int dg = static_cast<int>(dmask) - (j0 + ln);
          const int h = dg >= 0 ? static_cast<int>(H[dg]) : 0;
          const int cum = base + sycl::inclusive_scan_over_group(sg, h, sycl::plus<int>());
          const int hl = sycl::reduce_over_group(sg, cum >= need && cum - h < need ? ln : SG, sycl::minimum<int>());
          if (hl < SG) {
            dsel = sycl::select_from_group(sg, dg, hl);
            csel = sycl::select_from_group(sg, cum - h, hl);
            esel = sycl::select_from_group(sg, cum == need ? 1 : 0, hl);
            break;
          }
          base = sycl::select_from_group(sg, cum, SG - 1);
        }
        uint32_t *Hc = H3 + ((p + 2) % 3) * 256;
        for (int i = li; i < 256; i += L) Hc[i] = 0;
        need -= csel;
        prefix |= static_cast<uint32_t>(dsel) << shift;
        left = shift;
        stop = esel != 0;
        if (stop) break;
      }
      if (stop && left > 0) {
        T = prefix - 1u;  // prefix > 0: a zero floor would take every key, more than K
        need = 0;
      } else {
        T = prefix;
      }
    }
  }
  // ordered compaction: one scan of (keys == T, keys > T) packed in 16-bit halves (counts per group <= 32,768); taken
  // before an item = gt_before + min(eq_before, need).
  const int per = (N + L - 1) / L, i0 = std::min(N, li * per), i1 = std::min(N, i0 + per);
  int ceq = 0, cgt = 0;
  for (int i = i0; i < i1; ++i) {
    if (all) {
      ++cgt;
      continue;
    }
    const uint32_t k = key(i);
    cgt += k > T;
    ceq += k == T;
  }
  const int packed = sycl::exclusive_scan_over_group(grp, (ceq << 16) | cgt, sycl::plus<int>());
  const int eq_before = packed >> 16, gt_before = packed & 0xFFFF;
  int o = gt_before + (eq_before < need ? eq_before : need);
  {
    int e = eq_before;
    for (int i = i0; i < i1; ++i) {
      bool take = all;
      if (!all) {
        const uint32_t k = key(i);
        take = k > T || (k == T && e++ < need);
      }
      if (take) out[o++] = id(i);
    }
  }
  if (li == 0) *out_n = all ? N : K;
}

inline uint64_t orand_part(uint32_t k) { return (static_cast<uint64_t>(k) << 32) | static_cast<uint64_t>(~k); }

// The ordered union is a prefix of the list array. A rejected row has
// 512 predecessors in its own tile under the exact (key desc, id asc)
// order. The global top-512 is therefore unchanged, including ties.
class CsaMergeIndexListsK;
sycl::event merge_lists(sycl::queue &q, int first, int rows, const CsaSel &sel, const CsaIndexScratch &sc) {
  constexpr int L = 256;
  const auto *keys = sc.cand_key;
  const auto *ids = sc.cand_id;
  const auto *counts = sc.cnt;
  return q.submit([&](sycl::handler &h) {
    sycl::local_accessor<uint32_t, 1> hist(sycl::range<1>(768), h);
    sycl::local_accessor<uint32_t, 1> cache(sycl::range<1>(kLists * kCsaTopK), h);
    h.parallel_for<CsaMergeIndexListsK>(sycl::nd_range<1>(static_cast<size_t>(rows) * L, L), [=](sycl::nd_item<1> it) {
      const int r = first + static_cast<int>(it.get_group(0)), n = counts[r];
      const int valid = n / kLocalRows * kCsaTopK + sycl::min(n % kLocalRows, kCsaTopK);
      const int offset = r * kListStride;
      uint64_t v = 0;
      if (valid > kCsaTopK)
        for (int j = static_cast<int>(it.get_local_id(0)); j < valid; j += L) {
          const auto k = keys[offset + j];
          cache[j] = k;
          v |= orand_part(k);
        }
      topk_f<L>(it, &hist[0], valid, v, [&](int j) { return static_cast<uint32_t>(cache[j]); },
                [&](int j) { return ids[offset + j]; }, kCsaTopK, sel.ids + r * kCsaTopK, sel.n + r);
    });
  });
}

// ---- select: one work-group of L items (256 when bound <= 1024 and rows * jobs >= 8, else 1024) per (row, job). Sizes the SLM key
// cache to min(device_cap, bound) instead of always allocating 64 KB. Exact, ties to the lowest index, ascending (topk_f).
template <int L>
class CsaSelectK;
template <int L>
sycl::event select_launch(sycl::queue &q, const CsaShape &s, const Role &ro, int rows, int bound, bool do_rows, bool do_blocks, const CsaSel &out,
                          const CsaSel *cand, const SegW &sw, const CsaIndexScratch &sc) {
  const uint32_t *keys0 = sc.score;
  const int32_t *rec = sw.rec;
  const uint64_t *tmask = sw.tree_mask;
  const int32_t *cblk = cand ? cand->blocks : nullptr, *cnb = cand ? cand->nblocks : nullptr;
  int32_t *ids = out.ids, *nids = out.n, *blk = out.blocks, *nblk = out.nblocks;
  const int first = sw.first, rstride = sw.stride, seg_rows = sw.seg_rows, R = ro.ratio, stride = sc.score_stride, KB = s.cand_blocks, cbs = KB;
  const int jobs = (do_rows ? 1 : 0) + (do_blocks ? 1 : 0);
  static const int slm_keys_host = [&] {
    const size_t lm = q.get_device().get_info<sycl::info::device::local_mem_size>();
    const long cap = (static_cast<long>(lm) - 8192) / 4;
    return static_cast<int>(std::max(0L, std::min(16384L, cap)));
  }();
  const int slm_keys = std::min(slm_keys_host, std::max(0, bound));
  return q.submit([&](sycl::handler &h) {
    sycl::local_accessor<uint32_t, 1> hist(sycl::range<1>(768), h);  // topk_f: 3 x 256
    sycl::local_accessor<uint32_t, 1> sk(sycl::range<1>(std::max(1, slm_keys)), h);
    h.parallel_for<CsaSelectK<L>>(sycl::nd_range<1>(static_cast<size_t>(rows) * jobs * L, L), [=](sycl::nd_item<1> it) {
      const int g = static_cast<int>(it.get_group(0)), r = first + g / jobs, job = g % jobs, li = static_cast<int>(it.get_local_id(0));
      const bool rows_job = do_rows && job == 0;
      const SegRow srw = seg_row(rec, rstride, seg_rows, r);
      if (srw.slot < 0) {
        if (li == 0) {
          if (rows_job) nids[r] = 0;
          else nblk[r] = 0;
        }
        return;
      }
      const int nv = tmask ? ((srw.pos - srw.j) / R) : ((srw.pos + 1) / R);
      const uint32_t *keys = keys0 + static_cast<size_t>(r) * stride;
      if (rows_job) {
        const int32_t *bl = cblk ? cblk + static_cast<size_t>(r) * cbs : nullptr;
        int cnt = nv;
        if (bl) {
          const int nb = cnb[r];
          cnt = nb ? kBS * (nb - 1) + nv - kBS * bl[nb - 1] : 0;
        }
        const bool big = cnt > kCsaTopK, in_slm = big && cnt <= slm_keys;  // the same for the whole work-group
        auto rkey = [&](int i) { return in_slm ? static_cast<uint32_t>(sk[i]) : big ? keys[i] : 0u; };
        auto rid = [&](int i) { return bl ? bl[i / kBS] * kBS + i % kBS : i; };
        uint64_t v = 0;
        if (big)
          for (int i = li; i < cnt; i += L) {
            const uint32_t k = keys[i];
            if (in_slm) sk[i] = k;
            v |= orand_part(k);
          }
        topk_f<L>(it, &hist[0], cnt, v, rkey, rid, kCsaTopK, ids + static_cast<size_t>(r) * kCsaTopK, nids + r);
      } else {
        const int nb = (nv + kBS - 1) / kBS;
        const bool big = nb > KB;
        auto bkey = [&](int b) {
          if (!big) return 0u;
          if (b == nb - 1) return 0xFFFFFFFFu;  // the newest block: llama.cpp adds 1e30 to its score
          uint32_t k = keys[b * kBS];
#pragma unroll
          for (int j = 1; j < kBS; ++j) k = sycl::max(k, keys[b * kBS + j]);  // full blocks: only the newest is short
          return k;
        };
        const bool in_slm = big && nb <= slm_keys;
        auto skey = [&](int b) { return in_slm ? static_cast<uint32_t>(sk[b]) : bkey(b); };
        uint64_t v = 0;
        if (big)
          for (int b = li; b < nb; b += L) {
            const uint32_t k = bkey(b);
            if (in_slm) sk[b] = k;
            v |= orand_part(k);
          }
        topk_f<L>(it, &hist[0], nb, v, skey, [](int b) { return b; }, KB, blk + static_cast<size_t>(r) * cbs, nblk + r);
      }
    });
  });
}

sycl::event select(sycl::queue &q, const CsaShape &s, const Role &ro, int rows, int bound, bool do_rows, bool do_blocks, const CsaSel &out,
                   const CsaSel *cand, const SegW &sw, const CsaIndexScratch &sc) {
  const int jobs = (do_rows ? 1 : 0) + (do_blocks ? 1 : 0);
  // Keep L=1024 at low row counts so a single WG fills the Xe core; use L=256 only when multi-row WGs pack the card.
  if (bound <= kSelectSmallBound && rows * jobs >= 8)
    return select_launch<256>(q, s, ro, rows, bound, do_rows, do_blocks, out, cand, sw, sc);
  return select_launch<topk::kSelItems>(q, s, ro, rows, bound, do_rows, do_blocks, out, cand, sw, sc);
}

void check(const CsaShape &s, int layer, int rows, const Role &ro, const CsaIndexWeights &w, const CsaKv *kv, const CsaSel *sel,
           const CsaStep &step, const CsaIndexScratch &sc) {
  const std::string n = "csa_index: layer " + std::to_string(layer) + ": ";
  if (rows < 1 || rows > kCsaMaxRows) throw std::invalid_argument(n + "rows 1..64");
  if (!seg_rows_ok(rows, step.seg_rows, step.stride) || (step.seg_rows != 0 && step.stride < kSegRec) || !step.pos || step.pos_bound < rows)
    throw std::invalid_argument(n + "bad step (segments need records, pos_bound >= rows)");
  if (s.top_k != kCsaTopK || s.cand_block != kBS || s.cand_blocks < 1 || s.cand_blocks > kCsaMaxCandBlocks ||
      s.cand_blocks * kBS < s.top_k + kBS - 1)
    throw std::invalid_argument(n + "the kernels need top_k 512, blocks of 8, cand_blocks <= 2048 with cand_blocks x 8 >= 519");
  if (w.x.n != csa_index_x_rows(s, layer) || !w.x.valid() || !w.rope || w.rope_positions < step.pos_bound || !sc.yx)
    throw std::invalid_argument(n + "x weights, rope table or yx do not match the role");
  const CsaLayer &L = s.layers[layer];
  const CsaKv &k = kv[L.kv_src];
  const bool lat_ok = k.fmt == CsaKvFmt::bf16 ? (k.lat != nullptr) : (k.lat_q != nullptr && k.lat_s != nullptr);
  if (!lat_ok || !k.ik || !k.pages || k.max_rows % kCsaPage || step.pos_bound / ro.ratio > k.max_rows ||
      (ro.kv && !step.tree_mask && ro.ratio == 2 && !k.open))
    throw std::invalid_argument(n + "kv cache missing or smaller than pos_bound / ratio");
  if (ro.kv && (!w.ik || !w.c_norm || !w.ik_norm)) throw std::invalid_argument(n + "compressor weights missing");
  if (ro.idx) {
    const CsaSel &o = sel[layer];
    const auto &tp = sc.tp;
    if (!sc.keep_scores && (tp.mail || !tp.host_mailbox) && tp.size != 1) {
      if ((tp.size != 4 && tp.size != 8) || tp.rank < 0 || tp.rank >= tp.size || !tp.error)
        throw std::invalid_argument(n + "invalid index TP group or error record");
      if (tp.host_mailbox) {
        if (reinterpret_cast<uintptr_t>(tp.mail) % 128) throw std::invalid_argument(n + "unaligned host mailbox");
      } else {
        for (int i = 0; i < 4; ++i) {
          if (!tp.inbox[i] || reinterpret_cast<uintptr_t>(tp.inbox[i]) % 128)
            throw std::invalid_argument(n + "missing or unaligned device inbox");
          for (int j = 0; j < i; ++j)
            if (tp.inbox[i] == tp.inbox[j]) throw std::invalid_argument(n + "duplicate device inbox");
        }
      }
    }
    if (w.iqb.n != kIH * kID || w.iqb.k != s.q_rank || !w.iqb.valid() || !sc.score || !sc.cnt || sc.score_stride < k.max_rows)
      throw std::invalid_argument(n + "iqb weights or score scratch do not match");
    if (!o.ids || !o.n || (ro.cand_src && (!o.blocks || !o.nblocks)))
      throw std::invalid_argument(n + "selection buffers missing");
    if (ro.cand_use && (!sel[s.cand_src].blocks || !sel[s.cand_src].nblocks))
      throw std::invalid_argument(n + "the candidate source's blocks are missing");
    if (ro.cand_src && (step.pos_bound / ro.ratio + kBS - 1) / kBS >= 32768)
      throw std::invalid_argument(n + "more than 32,767 candidate blocks");
  }
}

}  // namespace

size_t csa_index_mail_bytes(int cards) {
  if (cards != 4 && cards != 8) throw std::invalid_argument("csa_index: expected TP4 or TP8");
  return static_cast<size_t>(cards) * kInbox * sizeof(uint32_t);
}

int csa_index_x_rows(const CsaShape &s, int layer) {
  const Role ro = role_of(s, layer);
  return (ro.kv ? kL * ro.ratio : 0) + (ro.idx ? kIH : 0);
}

int csa_score_stride(int max_rows) { return (max_rows + 63) / 64 * 64; }

CsaIndexEvents csa_index(sycl::queue &q, const CsaShape &s, int layer, int rows, const csa_bf16 *x, const csa_bf16 *qr,
                         const CsaIndexWeights &w, CsaKv *kv, CsaSel *sel, const CsaStep &step, const CsaIndexScratch &sc) {
  if (layer < 0 || layer >= static_cast<int>(s.layers.size())) throw std::invalid_argument("csa_index: layer out of range");
  const Role ro = role_of(s, layer);
  CsaIndexEvents e;
  if (!ro.kv && !ro.idx) return e;
  check(s, layer, rows, ro, w, kv, sel, step, sc);
  const SegW sw{step.pos, step.stride, step.seg_rows, step.tree_mask, step.tree_pos};
  const CsaKv &k = kv[s.layers[layer].kv_src];
  // Speculative tree verify does not overwrite committed compressed KV pages; only linear steps compress new blocks.
  const bool do_store = ro.kv && !step.tree_mask;
  // a row scores only when it can see more than 512 rows; below that bound its selection is every visible row
  const int nv_bound = step.pos_bound / ro.ratio;
  const bool scored = ro.idx && nv_bound > kCsaTopK;
  const bool prepared = scored && !sc.keep_scores && sc.cand_key;
  const bool pack = prepared && w.iqb.kind != DenseKind::i2 && w.iqb.k % 128 == 0 &&
                    dense_auto_ksplit(w.iqb.n, w.iqb.k) == 4;
  if (scored && !pack && !sc.yiq) throw std::invalid_argument("csa_index: FP32 projection scratch missing");
  // When tree verify shares the root selection across a single segment, only row 0 needs indexing and selection.
  const int idx_rows = (step.tree_mask && step.shared_sel && step.seg_rows == 0) ? 1 : rows;
  if (do_store || scored) e.x = dense_gemm(q, do_store ? rows : idx_rows, x, streamed(w.x), sc.yx);
  if (do_store) e.store = store(q, s, ro, rows, w, k, sw, sc, e.store_first);
  if (!ro.idx) return e;
  const CsaSel *cand = ro.cand_use ? &sel[s.cand_src] : nullptr;
  const int bound = ro.cand_use ? std::min(nv_bound, s.cand_blocks * kBS) : nv_bound;
  const CsaSel &out = sel[layer];
  const bool chunked = bound > kDirectMax;
  // The candidate source also ranks whole blocks. If pruning is required,
  // keep its full scores for the block maxima and newest-block rule.
  const bool fused = prepared && !chunked && sc.cand_id &&
                     (!ro.cand_src || bound <= s.cand_blocks * kBS);
  const bool enabled = prepared && (sc.tp.mail || !sc.tp.host_mailbox);
  const auto plan = csa_index_plan(idx_rows, bound, sc.tp.rank, enabled ? sc.tp.size : 1);
  const int first = plan.first, nr = plan.rows;
  // Resolve only the local quartet on the host. TP8's two groups never
  // see one another's device addresses. Host mail uses disjoint ranges.
  CsaIndexScratch group = sc;
  if (plan.size > 1) {
    if (sc.tp.host_mailbox)
      for (int i = 0; i < 4; ++i) group.tp.inbox[i] = sc.tp.mail + (sc.tp.rank - plan.rank + i) * kInbox;
    group.tp.mail = nullptr;
    group.tp.rank = plan.rank;
    group.tp.size = plan.size;
  }
  SegW owned = sw;
  owned.first = first;
  if (scored) {
    const int parts = plan.by_row ? 1 : plan.size, part = plan.by_row ? 0 : plan.rank;
    if (pack) {
      e.iqb = project_heads(q, nr, qr, w, owned, sc.cand_key + kPackedAt, part, parts);
    } else if (plan.by_row && first + row_shape(nr) <= row_shape(idx_rows)) {
      // The dense kernel may touch padded rows. Do not point a padded
      // launch past the end of the last rank's input or output.
      e.iqb = dense_gemm(q, nr, qr + first * s.q_rank, streamed(w.iqb), sc.yiq + first * kQuery);
    } else {
      e.iqb = dense_gemm(q, idx_rows, qr, streamed(w.iqb), sc.yiq);
    }
    if (!prepared) {
      e.score = score_fast<4>(q, s, ro, idx_rows, w, k, cand, sw, bound, sc);
    } else {
      if (!pack) e.prepare = prepare_query(q, nr, w, owned, sc, part, parts);
      if (parts > 1) e.queries = share<Share::query>(q, group, nr, kQuery, out, e.queries_send);
      if (fused && bound <= kLocalRows) {
        // One list per owned row, with no head split at these bounds.
        e.score = prepared_score<32, true, true>(q, s, ro, nr, w, k, cand, owned, bound, 0, 1, sc, out);
      } else if (fused) {
        e.score = prepared_score<32, true>(q, s, ro, nr, w, k, cand, owned, bound, part, parts, sc, out);
        // Every rank sends at least one list, even if it is empty. This
        // also keeps the double-buffer hand-off valid at short context.
        if (parts > 1)
          e.candidates = share<Share::winners>(q, group, nr, std::max(parts, (bound + kLocalRows - 1) / kLocalRows), out, e.candidates_send);
        e.select = merge_lists(q, first, nr, out, sc);
      } else {
        e.score = prepared_score<8, false>(q, s, ro, nr, w, k, cand, owned, bound, 0, 1, sc, out);
      }
    }
  }
  if ((!fused && !chunked) || ro.cand_src) {
    auto event = select(q, s, ro, nr, bound, !fused && !chunked, ro.cand_src, out, cand, owned, sc);
    if (fused) e.chunked = event;
    else e.select = event;
  }
  if (chunked) {
    QsaScratch qs;
    qs.cand_key = sc.cand_key;
    qs.cand_id = sc.cand_id;
    qs.cand_n = sc.cand_n;
    qs.sel = out.ids + first * kCsaTopK;
    qs.sel_n = out.n + first;
    auto *merge = qsa_select_chunk(bound) < bound ? &e.chunk_merge.emplace() : nullptr;
    e.chunked = qsa_select(q, nr, sc.score + static_cast<size_t>(first) * sc.score_stride, sc.score_stride, sc.cnt + first, bound, qs, merge);
  }
  if (plan.by_row) {
    e.share = share<Share::ids>(q, group, idx_rows, kCsaTopK, out, e.ids_send);
    if (ro.cand_src) {
      e.ids_take = e.share;
      e.share = share<Share::blocks>(q, group, idx_rows, s.cand_blocks, out, e.blocks_send);
    }
  }
  return e;
}

CsaIndexEvents csa_index_store(sycl::queue &q, const CsaShape &s, int layer, int rows, const csa_bf16 *x,
                               const CsaIndexWeights &w, CsaKv *kv, const CsaStep &step, const CsaIndexScratch &sc) {
  if (layer < 0 || layer >= static_cast<int>(s.layers.size())) throw std::invalid_argument("csa_index_store: layer out of range");
  const Role ro = role_of(s, layer);
  CsaIndexEvents e;
  if (!ro.kv) return e;
  if (rows < 1 || rows > kCsaMaxRows || step.tree_mask || !step.pos || step.pos_bound < rows)
    throw std::invalid_argument("csa_index_store: requires 1..64 linear rows");
  if (w.x.n != csa_index_x_rows(s, layer) || !w.x.valid() || !w.rope || w.rope_positions < step.pos_bound || !sc.yx ||
      !w.ik || !w.c_norm || !w.ik_norm)
    throw std::invalid_argument("csa_index_store: compressor weights or scratch missing");
  const CsaKv &k = kv[s.layers[layer].kv_src];
  const bool lat_ok = k.fmt == CsaKvFmt::bf16 ? (k.lat != nullptr) : (k.lat_q != nullptr && k.lat_s != nullptr);
  if (!lat_ok || !k.ik || !k.pages || k.max_rows % kCsaPage || step.pos_bound / ro.ratio > k.max_rows || (ro.ratio == 2 && !k.open))
    throw std::invalid_argument("csa_index_store: kv cache missing or smaller than pos_bound / ratio");
  const SegW sw{step.pos, step.stride, step.seg_rows, nullptr, nullptr};
  e.x = dense_gemm(q, rows, x, streamed(w.x), sc.yx);
  e.store = store(q, s, ro, rows, w, k, sw, sc, e.store_first);
  return e;
}

namespace {
struct SelRows {
  const CsaSel *dst = nullptr, *src = nullptr;
  int lo = 0, hi = 0;
};

// The gather's own copy-engine queue, one for each (context, device). hop3::copy_queue is in order and the prefill sums
// share it, so a gather on it would wait behind a sum's copies. Null where hop3::copy_queue is null. Never freed.
sycl::queue *index_copy_queue(sycl::queue &q) {
  if (!hop3::copy_queue(q)) return nullptr;
  const auto zctx = sycl::get_native<sycl::backend::ext_oneapi_level_zero>(q.get_context());
  const auto zdev = sycl::get_native<sycl::backend::ext_oneapi_level_zero>(q.get_device());
  struct Entry {
    sycl::context ctx;
    sycl::queue *queue;
  };
  static std::mutex mu;
  static auto &cache = *new std::map<std::pair<ze_context_handle_t, ze_device_handle_t>, Entry>;
  std::lock_guard<std::mutex> lk(mu);
  const auto key = std::make_pair(zctx, zdev);
  if (const auto it = cache.find(key); it != cache.end() && it->second.ctx == q.get_context()) return it->second.queue;
  ze_command_queue_desc_t desc{};
  desc.stype = ZE_STRUCTURE_TYPE_COMMAND_QUEUE_DESC;
  desc.ordinal = static_cast<uint32_t>(l0::query_queue_families(zdev).copy);
  desc.flags = ZE_COMMAND_QUEUE_FLAG_IN_ORDER;
  desc.mode = ZE_COMMAND_QUEUE_MODE_ASYNCHRONOUS;
  ze_command_list_handle_t list{};
  if (zeCommandListCreateImmediate(zctx, zdev, &desc, &list) != ZE_RESULT_SUCCESS) return nullptr;
  auto *cq = new sycl::queue(sycl::make_queue<sycl::backend::ext_oneapi_level_zero>(
      {list, q.get_device(), sycl::ext::oneapi::level_zero::ownership::transfer,
       sycl::property_list{sycl::property::queue::in_order()}},
      q.get_context()));
  cache.insert_or_assign(key, Entry{q.get_context(), cq});
  return cq;
}

// Copies start after q's earlier work, and q's later work waits for them. Without a copy engine they run on q.
sycl::event copy_sel_rows(sycl::queue &q, const CsaIndexGather &g, std::span<const SelRows> parts) {
  sycl::queue *ce = index_copy_queue(q);
  sycl::queue &cq = ce ? *ce : q;
  const sycl::event before = q.ext_oneapi_submit_barrier();
  sycl::event last = before;
  for (const SelRows &p : parts) {
    if (p.hi <= p.lo) continue;
    const auto copy = [&](int32_t *dst, const int32_t *src, int width) {
      const size_t at = static_cast<size_t>(p.lo) * static_cast<size_t>(width);
      const size_t words = static_cast<size_t>(p.hi - p.lo) * static_cast<size_t>(width);
      last = cq.memcpy(dst + at, src + at, words * sizeof(int32_t), before);
    };
    copy(p.dst->ids, p.src->ids, g.top_k);
    copy(p.dst->n, p.src->n, 1);
    if (g.cand_blocks > 0) {
      copy(p.dst->blocks, p.src->blocks, g.cand_blocks);
      copy(p.dst->nblocks, p.src->nblocks, 1);
    }
  }
  return q.ext_oneapi_submit_barrier({last});
}

void check_gather(const CsaIndexGather &g) {
  if (g.cards < 1 || g.cards > 8 || g.card < 0 || g.card >= g.cards || g.top_k < 1)
    throw std::invalid_argument("csa_index_gather: card or shape out of range");
}
}  // namespace

void csa_index_gather_stage(sycl::queue &q, const CsaIndexGather &g) {
  check_gather(g);
  if (g.cards <= 4) return;  // one socket: the peers read sel
  const size_t c = static_cast<size_t>(g.card);
  const SelRows own{&g.host, &g.sel[c], g.first[c], g.first[c + 1]};
  copy_sel_rows(q, g, {&own, 1});
}

sycl::event csa_index_gather(sycl::queue &q, const CsaIndexGather &g) {
  check_gather(g);
  const CsaSel *dst = &g.sel[static_cast<size_t>(g.card)];
  std::array<SelRows, 4> parts{};
  size_t n = 0;
  const auto add = [&](const CsaSel &src, int c0, int c1) {
    parts[n++] = {dst, &src, g.first[static_cast<size_t>(c0)], g.first[static_cast<size_t>(c1)]};
  };
  const int sock = g.card & ~3, other = sock ^ 4;
  for (int o = sock; o < std::min(sock + 4, g.cards); ++o)
    if (o != g.card) add(g.sel[static_cast<size_t>(o)], o, o + 1);
  if (g.cards > 4) add(g.host, other, std::min(other + 4, g.cards));
  return copy_sel_rows(q, g, {parts.data(), n});
}

}  // namespace xenithium::kernels
