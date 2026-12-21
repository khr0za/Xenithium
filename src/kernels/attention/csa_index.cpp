// Xenithium · DeepSeek-V4.1 CSA on the device: compressor, indexer, selection (see csa_index.hpp).
#include "xenithium/kernels/attention/csa_index.hpp"

#include <algorithm>
#include <stdexcept>
#include <string>

#include <sycl/ext/intel/esimd.hpp>

#include "xenithium/kernels/attention/qsa.hpp"  // qsa_select: the chunked exact top-512 (more than 16,384 rows)
#include "topk_wg.hpp"

namespace xenithium::kernels {
namespace {

namespace esimd = sycl::ext::intel::esimd;
namespace xmx = esimd::xmx;
using bf16 = csa_bf16;

constexpr int kL = kCsaLat, kID = kCsaIdxDim, kIH = kCsaIdxHeads, kBS = kCsaBlock;
constexpr int kStoreWg = 16;                  // ESIMD store work-group: 16 threads x 32 latent dims / 8 ik rows
constexpr int kDirectMax = 16384;           // rows a one-work-group select takes (topk_wg: counts < 32,768)
constexpr int kSelectSmallBound = 1024;     // select uses L=256 WG only for bound <= 1024 (rows * jobs >= 8), L=1024 above 1K
constexpr int kOpenRow = 2 * kL;            // floats per open entry: v | g

struct SegW {
  const int32_t *rec = nullptr;
  int stride = 0, seg_rows = 0;
  const uint64_t *tree_mask = nullptr;
  const int32_t *tree_pos = nullptr;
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
                  const CsaIndexScratch &sc) {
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
    launch(0, kStepRows32);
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
// chunks in order. relu(C) of each block goes to SLM; thread 0 forms the head-order sum. score_any() below chooses
// between this form and score_mt.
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
#pragma unroll 1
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

// ---- score_mt: the score for long rows. score_fast forms A (the 32 q heads, fp32 -> rope -> bf16) again in every
// work-group, 16 KB of fp32 reads and the rope per 16 scored rows, 4 times the key bytes. Here the W threads of a
// work-group form A once into SLM (8 KB bf16, each (head block, chunk) as the 128-value DPAS operand), then each thread
// scores MT tiles of 16 rows (tile = (group x MT + m) x W + t) with all 4 head blocks: the same A values, the same DPAS
// chain per head block, the same head-order sum as score_fast, so the same bits.
template <int W>
class CsaScoreMtK;
template <int W>
sycl::event score_mt(sycl::queue &q, const CsaShape &s, const Role &ro, int rows, const CsaIndexWeights &w, const CsaKv &kv, const CsaSel *cand,
                     const SegW &sw, int bound, int MT, const CsaIndexScratch &sc) {
  static_assert(32 % W == 0, "score_mt: the 32 A pieces split evenly over the threads");
  constexpr int PPT = 32 / W;  // A pieces (head block, chunk) per thread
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
  const int nchunk = (bound + 15) / 16, ngrp = (nchunk + W * MT - 1) / (W * MT);
  return q.parallel_for<CsaScoreMtK<W>>(sycl::nd_range<2>({static_cast<size_t>(rows), static_cast<size_t>(ngrp) * W}, {1, W}),
                                        [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
    esimd::slm_init<32 * 256>();
    const int r = static_cast<int>(it.get_global_id(0)), g = static_cast<int>(it.get_group(1)), t = static_cast<int>(it.get_local_id(1));
    const SegRow srw = seg_row(rec, rstride, seg_rows, r);
    if (srw.slot < 0) {
      if (g == 0 && t == 0) cnt_out[r] = 0;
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
    if (g == 0 && t == 0) cnt_out[r] = cnt;
    if (cnt <= kCsaTopK || g * W * MT * 16 >= cnt) return;  // the same for every thread of the work-group
    const float *qrow = yiq + static_cast<size_t>(r) * kIH * kID;
    const float *cr = rope + static_cast<size_t>(p) * kCsaRot;
    // A into SLM: piece pc = hb * 8 + kq, formed as score_fast forms a
#pragma unroll
    for (int pi = 0; pi < PPT; ++pi) {
      const int pc = t * PPT + pi, hb = pc / 8, kq = pc % 8;
      const bool rot = kq >= (kID - kCsaRot) / 16;
      esimd::simd<float, 8> rc(1.f), rs(0.f);
      if (rot) {
        const int m0 = kq * 8 - (kID - kCsaRot) / 2;
        rc = esimd::block_load<float, 8>(cr + m0);
        rs = esimd::block_load<float, 8>(cr + kCsaRot / 2 + m0);
      }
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
      esimd::simd<uint32_t, 64> au = a.template bit_cast_view<uint32_t>();
      esimd::slm_block_store<uint32_t, 64>(static_cast<uint32_t>(pc * 256), au);
    }
    esimd::barrier();
    const int32_t *pages = pages0 + static_cast<size_t>(srw.slot) * slot_pages;
    const esimd::simd<float, 32> wv = esimd::block_load<float, 32>(yx + static_cast<size_t>(r) * xn + xw) * kCsaIdxScale;
#pragma unroll 1
    for (int m = 0; m < MT; ++m) {
      const int e0 = ((g * MT + m) * W + t) * 16;
      if (e0 >= cnt) break;
      uint32_t roff[16];
#pragma unroll
      for (int pp = 0; pp < 16; ++pp) {
        int e = e0 + pp;
        e = e < cnt ? e : cnt - 1;
        const int row = bl ? bl[e / kBS] * kBS + e % kBS : e;
        roff[pp] = static_cast<uint32_t>(phys_row(pages, row) * kID);
      }
      esimd::simd<float, 512> c(0.f);
#pragma unroll 1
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
      uint32_t *dst = out + static_cast<size_t>(r) * stride + e0;
      if (e0 + 16 <= cnt) esimd::block_store<uint32_t, 16>(dst, key);
      else esimd::scatter<uint32_t, 16>(dst, idx * 4u, key, idx < static_cast<uint32_t>(cnt - e0));
    }
  });
}

// The score form by the launch's work-groups, rows x 16-row chunks (both forms give the same bits). score_fast<4> fills
// the card at short context; at long context its extra reads of A cost more than the extra threads give, and score_mt
// takes over. 1 row on Arc Pro B70, device us: 128-256 chunks score_fast<4> 7.1-7.7; 1024 chunks score_fast<4> 16.6,
// score_mt 8.6; 4375 chunks score_mt 28.7.
constexpr long kScoreNt4Max = 512;      // <= 512 chunks: score_fast<4> fills the card (7.1-7.7 us at 128-256 chunks on B70)
constexpr long kScoreMtThreads = 2048;  // score_mt: the threads it aims at (8 per XVE at 128 GRF, 32 Xe cores)
sycl::event score_any(sycl::queue &q, const CsaShape &s, const Role &ro, int rows, const CsaIndexWeights &w, const CsaKv &kv, const CsaSel *cand,
                      const SegW &sw, int bound, const CsaIndexScratch &sc) {
  const long wg = static_cast<long>(rows) * ((bound + 15) / 16);
  if (wg <= kScoreNt4Max) return score_fast<4>(q, s, ro, rows, w, kv, cand, sw, bound, sc);
  // MT tiles per thread for about kScoreMtThreads threads (8 per work-group)
  const int mt = static_cast<int>(std::min<long>(16, std::max<long>(1, (wg + kScoreMtThreads - 1) / kScoreMtThreads)));
  return score_mt<8>(q, s, ro, rows, w, kv, cand, sw, bound, mt, sc);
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
  const int rstride = sw.stride, seg_rows = sw.seg_rows, R = ro.ratio, stride = sc.score_stride, KB = s.cand_blocks, cbs = KB;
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
      const int g = static_cast<int>(it.get_group(0)), r = g / jobs, job = g % jobs, li = static_cast<int>(it.get_local_id(0));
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
    if (w.iqb.n != kIH * kID || w.iqb.k != s.q_rank || !w.iqb.valid() || !sc.yiq || !sc.score || !sc.cnt || sc.score_stride < k.max_rows)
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
  // When tree verify shares the root selection across a single segment, only row 0 needs indexing and selection.
  const int idx_rows = (step.tree_mask && step.shared_sel && step.seg_rows == 0) ? 1 : rows;
  if (do_store || scored) e.x = dense_gemm(q, do_store ? rows : idx_rows, x, streamed(w.x), sc.yx);
  if (do_store) e.store = store(q, s, ro, rows, w, k, sw, sc);
  if (!ro.idx) return e;
  const CsaSel *cand = ro.cand_use ? &sel[s.cand_src] : nullptr;
  const int bound = ro.cand_use ? std::min(nv_bound, s.cand_blocks * kBS) : nv_bound;
  if (scored) {
    e.iqb = dense_gemm(q, idx_rows, qr, streamed(w.iqb), sc.yiq);
    e.score = score_any(q, s, ro, idx_rows, w, k, cand, sw, bound, sc);
  }
  const bool chunked = bound > kDirectMax;  // only full scoring reaches it (candidates <= 2048 x 8)
  if (!chunked || ro.cand_src) e.select = select(q, s, ro, idx_rows, bound, !chunked, ro.cand_src, sel[layer], cand, sw, sc);
  if (chunked) {
    QsaScratch qs;
    qs.cand_key = sc.cand_key;
    qs.cand_id = sc.cand_id;
    qs.cand_n = sc.cand_n;
    qs.sel = sel[layer].ids;
    qs.sel_n = sel[layer].n;
    e.chunked = qsa_select(q, idx_rows, sc.score, sc.score_stride, sc.cnt, bound, qs);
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
  e.store = store(q, s, ro, rows, w, k, sw, sc);
  return e;
}

}  // namespace xenithium::kernels
