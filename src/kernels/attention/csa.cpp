// Xenithium · DeepSeek-V4.1 CSA decode & wide tree verification (see csa.hpp for semantics and states).
#include "xenithium/kernels/attention/csa.hpp"

#include "attention/csa_proj.hpp"

#include <algorithm>
#include <stdexcept>
#include <string>

#include <sycl/ext/intel/esimd.hpp>

namespace xenithium::kernels {
namespace {

namespace esimd = sycl::ext::intel::esimd;
namespace xmx = esimd::xmx;
using bf16 = csa_bf16;

constexpr int kL = kCsaLat, kG = kCsaHeadGroup, kTile = kCsaTile;
constexpr int kT = kCsaMaxTiles;            // tiles of a row at most (11: history + tree + top_k)
constexpr int kPS = kL + 16;                // a partial row: o[512] | max, sum (16-float aligned)
constexpr int kRot0 = kL - kCsaRot;         // 448: the first rotary dim
constexpr int kRope = kCsaRot;              // floats per rope table row: cos[32] | sin[32]
constexpr int kPrepItems = 128;             // q_rank alignment unit (chunks of 128 floats = 512B)
constexpr int kPrepWg = 16;                 // ESIMD prep work-group: 12 Q threads + 4 KV threads
constexpr int kAttnItems = kL / 32;         // attention dim-threads: 16 threads x 32 dims (64B BF16 / 32B FP8 / 16B FP4)
constexpr int kMergeWgs = 4;                // merge: 4 WGs x 4 threads x 32 dims = 512 dims per (row, head)
constexpr int kMergeItems = 4;
constexpr float kScale = 0.044194173824159216f;  // 1 / sqrt(512)
static_assert(kCsaMaxKeys % kCsaTile == 0 && kPrepItems * 4 == kL && kMergeWgs * kMergeItems * 32 == kL && kT < 16,
              "csa tile / prep / merge geometry");

struct SegW {
  const int32_t *rec = nullptr;
  int stride = 0, seg_rows = 0;
  const uint64_t *tree_mask = nullptr;
  const int32_t *tree_pos = nullptr;
  bool shared_sel = false;
  bool reuse_kv = false;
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

// ---- FP8 E4M3FN and FP4 E2M1 fused block-32 quantize / dequantize (0-spill 128-GRF ESIMD) ------------------------------
inline void quant_e4m3_32(esimd::simd<float, 32> v, esimd::simd<uint8_t, 32> &q_out, uint16_t &scale_u16) SYCL_ESIMD_FUNCTION {
  const float amax = esimd::hmax<float>(esimd::abs(v));
  if (amax == 0.f) {
    scale_u16 = 0u;
    q_out = static_cast<uint8_t>(0);
    return;
  }
  const uint16_t sc_u = f32_to_bf16_u16_esimd(esimd::div_ieee(amax, 448.f));
  const float sc = bf16_u16_to_f32_esimd(sc_u);
  const float sc_safe = sc > 0.f ? sc : 1.17549435e-38f;
  scale_u16 = sc > 0.f ? sc_u : f32_to_bf16_u16_esimd(sc_safe);
  const float inv = esimd::div_ieee(1.f, sc_safe);
  esimd::simd<float, 32> x = v * inv;
  x = esimd::max<float>(esimd::min<float>(x, esimd::simd<float, 32>(448.f)), esimd::simd<float, 32>(-448.f));
  esimd::simd<sycl::half, 32> hv = x * (1.f / 256.f);
  const esimd::simd<uint16_t, 32> u = hv.template bit_cast_view<uint16_t>();
  const esimd::simd<uint16_t, 32> sign = (u >> 8) & static_cast<uint16_t>(0x80u);
  esimd::simd<uint16_t, 32> mag = u & static_cast<uint16_t>(0x7FFFu);
  mag = mag + static_cast<uint16_t>(0x3Fu) + ((mag >> 7) & static_cast<uint16_t>(1u));
  const esimd::simd<uint16_t, 32> qm = esimd::min<uint16_t>(esimd::simd<uint16_t, 32>(mag >> 7), static_cast<uint16_t>(0x7Eu));
  q_out = esimd::simd<uint8_t, 32>(qm | sign);
}

inline esimd::simd<bf16, 32> dequant_e4m3_32(esimd::simd<uint8_t, 32> b, float sc_f) SYCL_ESIMD_FUNCTION {
  const esimd::simd<int8_t, 32> sb = b.template bit_cast_view<int8_t>();
  const esimd::simd<int16_t, 32> s = sb;
  esimd::simd<uint16_t, 32> h = (esimd::simd<uint16_t, 32>(s << 7)) & static_cast<uint16_t>(0xBF80u);
  const esimd::simd<sycl::half, 32> hv = h.template bit_cast_view<sycl::half>();
  const esimd::simd<float, 32> f = esimd::simd<float, 32>(hv) * (sc_f * 256.f);
  return esimd::simd<bf16, 32>(f);
}

inline void quant_e2m1_32(esimd::simd<float, 32> v, esimd::simd<uint8_t, 16> &q_out, uint16_t &scale_u16) SYCL_ESIMD_FUNCTION {
  const float amax = esimd::hmax<float>(esimd::abs(v));
  if (amax == 0.f) {
    scale_u16 = 0u;
    q_out = static_cast<uint8_t>(0);
    return;
  }
  const uint16_t sc_u = f32_to_bf16_u16_esimd(esimd::div_ieee(amax, 6.f));
  const float sc = bf16_u16_to_f32_esimd(sc_u);
  const float sc_safe = sc > 0.f ? sc : 1.17549435e-38f;
  scale_u16 = sc > 0.f ? sc_u : f32_to_bf16_u16_esimd(sc_safe);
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

inline esimd::simd<bf16, 32> dequant_e2m1_32(esimd::simd<uint8_t, 16> packed, float sc_f) SYCL_ESIMD_FUNCTION {
  esimd::simd<int16_t, 16> lut({0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12});
  const esimd::simd<uint16_t, 16> p16 = packed;
  const esimd::simd<int16_t, 16> lo = lut.iselect(esimd::simd<uint16_t, 16>(p16 & static_cast<uint16_t>(15u)));
  const esimd::simd<int16_t, 16> hi = lut.iselect(esimd::simd<uint16_t, 16>(p16 >> 4));
  const float hs = sc_f * 0.5f;
  esimd::simd<bf16, 32> out;
  out.template select<16, 1>(0) = esimd::simd<float, 16>(lo) * hs;
  out.template select<16, 1>(16) = esimd::simd<float, 16>(hi) * hs;
  return out;
}

template <CsaKvFmt FMT>
inline esimd::simd<bf16, 32> load_kv32(const bf16 *bf_base, const uint8_t *q_base, const bf16 *s_base, size_t row_idx, int i)
    SYCL_ESIMD_FUNCTION {
  if constexpr (FMT == CsaKvFmt::bf16) {
    return esimd::block_load<bf16, 32>(bf_base + row_idx * kL + i * 32);
  } else if constexpr (FMT == CsaKvFmt::fp8) {
    const esimd::simd<uint8_t, 32> q8 = esimd::block_load<uint8_t, 32>(q_base + row_idx * kL + i * 32);
    const uint16_t sc_u = reinterpret_cast<const uint16_t *>(s_base)[row_idx * kCsaQuantScales + i];
    return dequant_e4m3_32(q8, bf16_u16_to_f32_esimd(sc_u));
  } else {
    const esimd::simd<uint8_t, 16> q4 = esimd::block_load<uint8_t, 16>(q_base + row_idx * (kL / 2) + i * 16);
    const uint16_t sc_u = reinterpret_cast<const uint16_t *>(s_base)[row_idx * kCsaQuantScales + i];
    return dequant_e2m1_32(q4, bf16_u16_to_f32_esimd(sc_u));
  }
}

// ---- prep: q norm -> qr, kv norm + rope -> the window row (ESIMD; 16 threads/row, 512B 1-pass loads, 1 barrier) --------
// Supports R = 1..64, configurable ring_rows (160/192), tree virtual positions + optional step_rows buffer, and BF16/FP8/FP4.
template <CsaKvFmt FMT>
class CsaPrepEsimdK;
template <CsaKvFmt FMT>
sycl::event prep_launch(sycl::queue &q, const CsaShape &s, int rows, const CsaWeights &w, const CsaWin &win, const SegW &sw,
                        const CsaScratch &sc) {
  const float *ya = sc.ya, *qn = w.q_norm, *kvn = w.kv_norm, *rope = w.rope;
  bf16 *qr = sc.qr;
  const bool use_step = sw.tree_mask != nullptr &&
                        (FMT == CsaKvFmt::bf16 ? (win.step_rows != nullptr) : (win.step_qdata != nullptr && win.step_qscale != nullptr));
  bf16 *ring = use_step ? win.step_rows : win.rows;
  uint8_t *ring_q = use_step ? win.step_qdata : win.qdata;
  bf16 *ring_s = use_step ? win.step_qscale : win.qscale;
  const int ring_rows = win.ring_rows > 0 ? win.ring_rows : kCsaRing;
  const int32_t *rec = sw.rec, *tpos = sw.tree_pos;
  const uint64_t *tmask = sw.tree_mask;
  const int QR = s.q_rank, a_n = QR + kL, rstride = sw.stride, seg_rows = sw.seg_rows;
  const float eps = s.eps;
  return q.parallel_for<CsaPrepEsimdK<FMT>>(sycl::nd_range<2>({static_cast<size_t>(rows), kPrepWg}, {1, kPrepWg}),
                                            [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
    esimd::slm_init<kPrepWg * 16>();  // 16 bytes per thread for aligned 1-barrier reduction of both Q and KV
    const int r = static_cast<int>(it.get_group(0)), tid = static_cast<int>(it.get_local_id(1));
    const float *y = ya + static_cast<size_t>(r) * a_n;
    const int nq = QR / kPrepItems;
    constexpr int kQThreads = 12;
    esimd::simd<float, kPrepItems> v(0.f);
    float ss = 0.f;
    if (tid < kQThreads) {
      if (nq <= kQThreads) {
        if (tid < nq) {
          v = esimd::block_load<float, kPrepItems>(y + tid * kPrepItems);
          ss = esimd::reduce<float>(v * v, std::plus<>());
        }
      } else {
        for (int c = tid; c < nq; c += kQThreads) {
          const esimd::simd<float, kPrepItems> vc = esimd::block_load<float, kPrepItems>(y + c * kPrepItems);
          ss += esimd::reduce<float>(vc * vc, std::plus<>());
        }
      }
    } else {
      const int kt = tid - kQThreads;
      v = esimd::block_load<float, kPrepItems>(y + QR + kt * kPrepItems);
      ss = esimd::reduce<float>(v * v, std::plus<>());
    }
    esimd::simd<float, 4> s4(0.f);
    s4[0] = ss;
    esimd::slm_block_store<float, 4>(static_cast<uint32_t>(tid * 16), s4);
    esimd::barrier();
    esimd::simd<float, 64> raw = esimd::slm_block_load<float, 64>(0);
    if (tid < kQThreads) {
      esimd::simd<float, 16> qs = raw.template select<16, 4>(0);
      qs.template select<4, 1>(kQThreads) = 0.f;
      const float q_ss = esimd::reduce<float>(qs, std::plus<>());
      const float inv = esimd::div_ieee(1.f, esimd::sqrt_ieee(q_ss / static_cast<float>(QR) + eps));
      if (nq <= kQThreads) {
        if (tid < nq) {
          const int d0 = tid * kPrepItems;
          v = v * inv * esimd::block_load<float, kPrepItems>(qn + d0);
          esimd::block_store<bf16, kPrepItems>(qr + static_cast<size_t>(r) * QR + d0, esimd::simd<bf16, kPrepItems>(v));
        }
      } else {
        for (int c = tid; c < nq; c += kQThreads) {
          const int d0 = c * kPrepItems;
          esimd::simd<float, kPrepItems> vc = esimd::block_load<float, kPrepItems>(y + d0);
          vc = vc * inv * esimd::block_load<float, kPrepItems>(qn + d0);
          esimd::block_store<bf16, kPrepItems>(qr + static_cast<size_t>(r) * QR + d0, esimd::simd<bf16, kPrepItems>(vc));
        }
      }
      return;
    }
    const int kt = tid - kQThreads;
    const float kv_ss = esimd::reduce<float>(raw.template select<4, 4>(kQThreads * 4).read(), std::plus<>());
    const float inv = esimd::div_ieee(1.f, esimd::sqrt_ieee(kv_ss / static_cast<float>(kL) + eps));
    const int d0 = kt * kPrepItems;
    v = v * inv * esimd::block_load<float, kPrepItems>(kvn + d0);
    const SegRow srw = seg_row(rec, rstride, seg_rows, r);
    int p_rope = srw.pos;
    if (tmask) {
      const int p0 = srw.pos - srw.j;
      const int dep = popcount64_esimd(tmask[r]) - 1;
      p_rope = tpos ? tpos[r] : (p0 + (dep > 0 ? dep : 0));
    }
    if (kt == 3) {  // dims 384..511: upper half holds rotary dims 448..511 (32 pairs)
      const float *cs = rope + static_cast<size_t>(p_rope) * kRope;
      const esimd::simd<float, 32> rc = esimd::block_load<float, 32>(cs);
      const esimd::simd<float, 32> rs = esimd::block_load<float, 32>(cs + kCsaRot / 2);
      const esimd::simd<float, 32> x0 = v.template select<32, 2>(64);
      const esimd::simd<float, 32> x1 = v.template select<32, 2>(65);
      v.template select<32, 2>(64) = x0 * rc - x1 * rs;
      v.template select<32, 2>(65) = x0 * rs + x1 * rc;
    }
    const size_t dst_row = use_step ? (static_cast<size_t>(srw.slot) * kCsaMaxRows + srw.j)
                                    : (static_cast<size_t>(srw.slot) * ring_rows + static_cast<size_t>(srw.pos % ring_rows));
    if constexpr (FMT == CsaKvFmt::bf16) {
      esimd::block_store<bf16, kPrepItems>(ring + dst_row * kL + d0, esimd::simd<bf16, kPrepItems>(v));
    } else if constexpr (FMT == CsaKvFmt::fp8) {
      esimd::simd<uint16_t, 4> sc4;
#pragma unroll
      for (int b = 0; b < 4; ++b) {
        esimd::simd<uint8_t, 32> q8;
        uint16_t sc_u;
        quant_e4m3_32(v.template select<32, 1>(b * 32).read(), q8, sc_u);
        esimd::block_store<uint8_t, 32>(ring_q + dst_row * kL + d0 + b * 32, q8);
        sc4[b] = sc_u;
      }
      esimd::block_store<uint16_t, 4>(reinterpret_cast<uint16_t *>(ring_s) + dst_row * kCsaQuantScales + kt * 4, sc4);
    } else {
      esimd::simd<uint16_t, 4> sc4;
#pragma unroll
      for (int b = 0; b < 4; ++b) {
        esimd::simd<uint8_t, 16> q4;
        uint16_t sc_u;
        quant_e2m1_32(v.template select<32, 1>(b * 32).read(), q4, sc_u);
        esimd::block_store<uint8_t, 16>(ring_q + dst_row * (kL / 2) + kt * 64 + b * 16, q4);
        sc4[b] = sc_u;
      }
      esimd::block_store<uint16_t, 4>(reinterpret_cast<uint16_t *>(ring_s) + dst_row * kCsaQuantScales + kt * 4, sc4);
    }
  });
}

sycl::event prep(sycl::queue &q, const CsaShape &s, int rows, const CsaWeights &w, const CsaWin &win, const SegW &sw, const CsaScratch &sc) {
  if (win.fmt == CsaKvFmt::fp8) return prep_launch<CsaKvFmt::fp8>(q, s, rows, w, win, sw, sc);
  if (win.fmt == CsaKvFmt::fp4) return prep_launch<CsaKvFmt::fp4>(q, s, rows, w, win, sw, sc);
  return prep_launch<CsaKvFmt::bf16>(q, s, rows, w, win, sw, sc);
}

// ---- single-pass 32-thread BF16 linear attention fast path (HGN_WG = 1) -----------------------------------------------
// Holds all 4 KV sub-tiles (lt[4], 32 GRFs/thread) in registers so compressed KV pages are gathered ONCE per tile for
// both Q*K and P*V, resolves the 64 key addresses once in 256 B SLM, doubles thread occupancy at R=1 TP8 (32 vs 16
// threads/WG), and fuses score reduction + softmax directly into kPvOff in 3-5 barriers total.
class CsaAttn32Bf16K;
sycl::event attn_launch_bf16_32(sycl::queue &q, const CsaShape &s, const CsaTp &tp, bool comp, int rows, int tiles,
                                const CsaWeights &w, const CsaWin &win, const CsaKv *kv, const CsaSel *sel,
                                const SegW &sw, const CsaScratch &sc) {
  constexpr int kI = kL / 16;          // 32 threads x 16 dims
  constexpr int kSubs = kTile / 16;    // 4 sub-tiles of 16 keys
  constexpr int kTokOff = 0;           // 64 int32 key indices (256 B)
  constexpr int kSpBuf = kI * kG * 16; // 4096 floats (16 KB) per score-partial buffer
  constexpr int kSpOff = kTile;        // 2 buffers (32 KB)
  constexpr int kPvOff = kSpOff + 2 * kSpBuf;
  constexpr int kSlm = (kPvOff + kG * kTile) * 4;  // 35,072 B (~34.25 KB)
  const int hq = tp.hq(s), hgn = hq / kG, top_k = s.top_k;
  const int ring_rows = win.ring_rows > 0 ? win.ring_rows : kCsaRing;
  const bf16 *ring = win.rows, *lat = comp ? kv->lat : nullptr;
  const int32_t *pages0 = comp ? kv->pages : nullptr, *ids = comp ? sel->ids : nullptr, *nsel_p = comp ? sel->n : nullptr;
  const int32_t *rec = sw.rec;
  const int slot_pages = comp ? kv->slot_pages : 0, rstride = sw.stride, seg_rows = sw.seg_rows;
  const float *yq = sc.yq, *rope = w.rope;
  float *part = sc.part;
  return q.parallel_for<CsaAttn32Bf16K>(
      sycl::nd_range<3>({static_cast<size_t>(rows), static_cast<size_t>(hgn), static_cast<size_t>(tiles) * kI}, {1, 1, kI}),
      [=](sycl::nd_item<3> it) SYCL_ESIMD_KERNEL {
        esimd::slm_init<kSlm>();
        const int r = static_cast<int>(it.get_group(0)), hg = static_cast<int>(it.get_group(1));
        const int tile = static_cast<int>(it.get_group(2)), i = static_cast<int>(it.get_local_id(2));
        const SegRow srw = seg_row(rec, rstride, seg_rows, r);
        const int p = srw.pos;
        const int nw = p + 1 < kCsaWin ? p + 1 : kCsaWin;
        const int nsel = comp ? nsel_p[r] : 0;
        const int ntok = nw + nsel;
        const int t0 = tile * kTile;
        if (t0 >= ntok) return;
        const int nt = ntok - t0 < kTile ? ntok - t0 : kTile;
        auto so = [](int f) SYCL_ESIMD_FUNCTION { return static_cast<uint32_t>(f * 4); };

        if (i < kTile / 4) {
          esimd::simd<int32_t, 4> sl;
          const int32_t *pages = comp ? pages0 + static_cast<size_t>(srw.slot) * slot_pages : nullptr;
          const int32_t *id_row = comp ? ids + static_cast<size_t>(r) * top_k : nullptr;
          const int rbase = srw.slot * ring_rows;
          const int w0 = p - nw + 1;
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            int t = i * 4 + j;
            t = t0 + (t < nt ? t : nt - 1);
            if (t < nw) {
              sl[j] = rbase + (w0 + t) % ring_rows;
            } else {
              const int id = id_row[t - nw];
              sl[j] = -1 - (pages[id / kCsaPage] * kCsaPage + id % kCsaPage);
            }
          }
          esimd::slm_block_store<int32_t, 4>(so(kTokOff + i * 4), sl);
        }
        esimd::barrier();

        const bool do_rot = i * 16 >= kRot0;
        esimd::simd<float, 8> rc(1.f), rs(0.f);
        if (do_rot) {
          const float *cs = rope + static_cast<size_t>(p) * kRope + (i * 16 - kRot0) / 2;
          rc = esimd::block_load<float, 8>(cs);
          rs = esimd::block_load<float, 8>(cs + kCsaRot / 2);
        }
        esimd::simd<bf16, kG * 16> qa;
#pragma unroll
        for (int hh = 0; hh < kG; ++hh) {
          esimd::simd<float, 16> qv = esimd::block_load<float, 16>(yq + (static_cast<size_t>(r) * hq + hg * kG + hh) * kL + i * 16);
          if (do_rot) {
            const esimd::simd<float, 8> x0 = qv.template select<8, 2>(0), x1 = qv.template select<8, 2>(1);
            qv.template select<8, 2>(0) = x0 * rc - x1 * rs;
            qv.template select<8, 2>(1) = x0 * rs + x1 * rc;
          }
          qa.template select<16, 1>(hh * 16) = qv;
        }

        esimd::simd<bf16, 256> lt[kSubs];
        if (t0 >= nw) {
#pragma unroll
          for (int sub = 0; sub < kSubs; ++sub) {
            if (sub * 16 < nt) {
              const esimd::simd<int32_t, 16> sl = esimd::slm_block_load<int32_t, 16>(so(kTokOff + sub * 16));
#pragma unroll
              for (int tl = 0; tl < 16; ++tl)
                lt[sub].template select<16, 1>(tl * 16) = esimd::block_load<bf16, 16>(lat + static_cast<size_t>(-1 - sl[tl]) * kL + i * 16);
            }
          }
        } else if (t0 + nt <= nw) {
#pragma unroll
          for (int sub = 0; sub < kSubs; ++sub) {
            if (sub * 16 < nt) {
              const esimd::simd<int32_t, 16> sl = esimd::slm_block_load<int32_t, 16>(so(kTokOff + sub * 16));
#pragma unroll
              for (int tl = 0; tl < 16; ++tl)
                lt[sub].template select<16, 1>(tl * 16) = esimd::block_load<bf16, 16>(ring + static_cast<size_t>(sl[tl]) * kL + i * 16);
            }
          }
        } else {
#pragma unroll
          for (int sub = 0; sub < kSubs; ++sub) {
            if (sub * 16 < nt) {
              const esimd::simd<int32_t, 16> sl = esimd::slm_block_load<int32_t, 16>(so(kTokOff + sub * 16));
#pragma unroll
              for (int tl = 0; tl < 16; ++tl) {
                const int a = sl[tl];
                const bf16 *src = a >= 0 ? ring + static_cast<size_t>(a) * kL : lat + static_cast<size_t>(-1 - a) * kL;
                lt[sub].template select<16, 1>(tl * 16) = esimd::block_load<bf16, 16>(src + i * 16);
              }
            }
          }
        }

        auto score_sub = [&](int sub, int slot) SYCL_ESIMD_FUNCTION {
          esimd::simd<uint32_t, 128> bd;
          {
            esimd::simd<uint32_t, 128> kd = lt[sub].template bit_cast_view<uint32_t>();
#pragma unroll
            for (int pp = 0; pp < 8; ++pp) bd.template select<16, 1>(pp * 16) = kd.template select<16, 8>(pp);
          }
          const esimd::simd<bf16, 256> bk = bd.template bit_cast_view<bf16>();
          esimd::simd<float, 128> c8(0.f);
          c8 = xmx::dpas<8, 8, float, float, bf16, bf16>(c8, bk, qa);
          esimd::slm_block_store<float, 128>(so(kSpOff + slot * kSpBuf + i * 128), c8);
        };
        auto reduce_slot = [&](int slot, int h) SYCL_ESIMD_FUNCTION {
          esimd::simd<float, 16> acc(0.f);
#pragma unroll
          for (int dg = 0; dg < kI; ++dg) acc += esimd::slm_block_load<float, 16>(so(kSpOff + slot * kSpBuf + dg * 128 + h * 16));
          return acc * kScale;
        };

        esimd::simd<float, kTile> sv(-INFINITY);
        score_sub(0, 0);
        if (16 < nt) score_sub(1, 1);
        esimd::barrier();
        if (i < kG) {
          sv.template select<16, 1>(0) = reduce_slot(0, i);
          if (16 < nt) sv.template select<16, 1>(16) = reduce_slot(1, i);
        }
        if (32 < nt) {
          esimd::barrier();
          score_sub(2, 0);
          if (48 < nt) score_sub(3, 1);
          esimd::barrier();
          if (i < kG) {
            sv.template select<16, 1>(32) = reduce_slot(0, i);
            if (48 < nt) sv.template select<16, 1>(48) = reduce_slot(1, i);
          }
        }

        float Mh = 0.f, Lh = 0.f;
        if (i < kG) {
          const esimd::simd<int32_t, kTile> ti(0, 1);
          sv.merge(esimd::simd<float, kTile>(-INFINITY), ti >= nt);
          Mh = esimd::hmax<float>(sv);
          esimd::simd<float, kTile> pe = esimd::exp(sv - Mh);
          pe.merge(esimd::simd<float, kTile>(0.f), ti >= nt);
          Lh = esimd::reduce<float>(pe, std::plus<>());
          esimd::slm_block_store<float, kTile>(so(kPvOff + i * kTile), pe);
        }
        esimd::barrier();

        esimd::simd<float, 128> o8(0.f);
#pragma unroll
        for (int sub = 0; sub < kSubs; ++sub) {
          if (sub * 16 < nt) {
            esimd::simd<bf16, 256> bv;
#pragma unroll
            for (int qq = 0; qq < 8; ++qq) {
              bv.template select<16, 2>(qq * 32) = lt[sub].template select<16, 1>(2 * qq * 16);
              bv.template select<16, 2>(qq * 32 + 1) = lt[sub].template select<16, 1>((2 * qq + 1) * 16);
            }
            esimd::simd<float, 128> pw;
#pragma unroll
            for (int hh = 0; hh < kG; ++hh)
              pw.template select<16, 1>(hh * 16) = esimd::slm_block_load<float, 16>(so(kPvOff + hh * kTile + sub * 16));
            const esimd::simd<bf16, 128> ph = pw;
            const esimd::simd<bf16, 128> pl = pw - esimd::simd<float, 128>(ph);
            o8 = xmx::dpas<8, 8, float, float, bf16, bf16>(o8, bv, ph);
            o8 = xmx::dpas<8, 8, float, float, bf16, bf16>(o8, bv, pl);
          }
        }
        float *pb = part + ((static_cast<size_t>(r) * hgn + hg) * kT + tile) * kG * kPS;
#pragma unroll
        for (int hh = 0; hh < kG; ++hh)
          esimd::block_store<float, 16>(pb + hh * kPS + i * 16, o8.template select<16, 1>(hh * 16));
        if (i < kG) {
          esimd::simd<float, 2> ml;
          ml[0] = Mh;
          ml[1] = Lh;
          esimd::block_store<float, 2>(pb + i * kPS + kL, ml);
        }
      });
}

// ---- linear attention fast path: one work-group per (row, HGN_WG groups of 8 q heads, 64-key tile) ---------------------
// Used for HGN_WG=2 multi-head-group reuse and fused FP8/FP4 decode; resolves key addresses once in 256 B SLM.
template <int HGN_WG, CsaKvFmt WIN_FMT, CsaKvFmt KV_FMT>
class CsaAttnK;
template <int HGN_WG, CsaKvFmt WIN_FMT, CsaKvFmt KV_FMT>
sycl::event attn_launch(sycl::queue &q, const CsaShape &s, const CsaTp &tp, bool comp, int rows, int tiles, const CsaWeights &w, const CsaWin &win,
                        const CsaKv *kv, const CsaSel *sel, const SegW &sw, const CsaScratch &sc) {
  static_assert(HGN_WG == 1 || HGN_WG == 2, "csa attn_launch: HGN_WG = 1 or 2");
  constexpr int kI = kAttnItems;         // 16 threads
  constexpr int kSubs = kTile / 16;      // 4 sub-tiles of 16 keys
  constexpr int kTokOff = 0;             // 64 int32 key indices (256 B)
  constexpr int kSpBuf = kI * kG * 16;   // 2048 floats (8 KB) per score-partial buffer
  constexpr int kSpOff = kTile;
  constexpr int kPvOff = kSpOff + 4 * kSpBuf;  // HGN_WG=1: 4 sub-tiles; HGN_WG=2: 2 head groups x 2 sub-tiles (32 KB)
  constexpr int kSlm = (kPvOff + HGN_WG * kG * kTile) * 4;
  const int hq = tp.hq(s), hgn = hq / kG, hgn_wgs = hgn / HGN_WG, top_k = s.top_k;
  const int ring_rows = win.ring_rows > 0 ? win.ring_rows : kCsaRing;
  const bf16 *ring = win.rows, *ring_s = win.qscale;
  const uint8_t *ring_q = win.qdata;
  const bf16 *lat = comp ? kv->lat : nullptr, *lat_s = comp ? kv->lat_s : nullptr;
  const uint8_t *lat_q = comp ? kv->lat_q : nullptr;
  const int32_t *pages0 = comp ? kv->pages : nullptr, *ids = comp ? sel->ids : nullptr, *nsel_p = comp ? sel->n : nullptr;
  const int32_t *rec = sw.rec;
  const int slot_pages = comp ? kv->slot_pages : 0, rstride = sw.stride, seg_rows = sw.seg_rows;
  const float *yq = sc.yq, *rope = w.rope;
  float *part = sc.part;
  return q.parallel_for<CsaAttnK<HGN_WG, WIN_FMT, KV_FMT>>(
      sycl::nd_range<3>({static_cast<size_t>(rows), static_cast<size_t>(hgn_wgs), static_cast<size_t>(tiles) * kI}, {1, 1, kI}),
      [=](sycl::nd_item<3> it) SYCL_ESIMD_KERNEL {
        esimd::slm_init<kSlm>();
        const int r = static_cast<int>(it.get_group(0)), hg0 = static_cast<int>(it.get_group(1)) * HGN_WG;
        const int tile = static_cast<int>(it.get_group(2)), i = static_cast<int>(it.get_local_id(2));
        const SegRow srw = seg_row(rec, rstride, seg_rows, r);
        const int p = srw.pos;
        const int nw = p + 1 < kCsaWin ? p + 1 : kCsaWin;
        const int nsel = comp ? nsel_p[r] : 0;
        const int ntok = nw + nsel;
        const int t0 = tile * kTile;
        if (t0 >= ntok) return;
        const int nt = ntok - t0 < kTile ? ntok - t0 : kTile;
        auto so = [](int f) SYCL_ESIMD_FUNCTION { return static_cast<uint32_t>(f * 4); };

        const bool pure_comp = t0 >= nw;
        const bool pure_ring = t0 + nt <= nw;
        {
          esimd::simd<int32_t, 4> sl;
          const int32_t *pages = comp ? pages0 + static_cast<size_t>(srw.slot) * slot_pages : nullptr;
          const int32_t *id_row = comp ? ids + static_cast<size_t>(r) * top_k : nullptr;
          const int rbase = srw.slot * ring_rows;
          const int w0 = p - nw + 1;
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            int t = i * 4 + j;
            t = t0 + (t < nt ? t : nt - 1);
            if (t < nw) {
              sl[j] = rbase + (w0 + t) % ring_rows;
            } else {
              const int id = id_row[t - nw];
              sl[j] = -1 - (pages[id / kCsaPage] * kCsaPage + id % kCsaPage);
            }
          }
          esimd::slm_block_store<int32_t, 4>(so(kTokOff + i * 4), sl);
        }
        esimd::barrier();

        auto load_sub = [&](int sub) SYCL_ESIMD_FUNCTION {
          esimd::simd<bf16, 512> lt;
          const esimd::simd<int32_t, 16> sl = esimd::slm_block_load<int32_t, 16>(so(kTokOff + sub * 16));
          if (pure_comp) {
#pragma unroll
            for (int tl = 0; tl < 16; ++tl)
              lt.template select<32, 1>(tl * 32) = load_kv32<KV_FMT>(lat, lat_q, lat_s, static_cast<size_t>(-1 - sl[tl]), i);
          } else if (pure_ring) {
#pragma unroll
            for (int tl = 0; tl < 16; ++tl)
              lt.template select<32, 1>(tl * 32) = load_kv32<WIN_FMT>(ring, ring_q, ring_s, static_cast<size_t>(sl[tl]), i);
          } else {
#pragma unroll
            for (int tl = 0; tl < 16; ++tl) {
              const int a = sl[tl];
              if (a >= 0) lt.template select<32, 1>(tl * 32) = load_kv32<WIN_FMT>(ring, ring_q, ring_s, static_cast<size_t>(a), i);
              else lt.template select<32, 1>(tl * 32) = load_kv32<KV_FMT>(lat, lat_q, lat_s, static_cast<size_t>(-1 - a), i);
            }
          }
          return lt;
        };

        const bool do_rot = i * 32 >= kRot0;
        esimd::simd<float, 16> rc(1.f), rs(0.f);
        if (do_rot) {
          const float *cs = rope + static_cast<size_t>(p) * kRope + (i * 32 - kRot0) / 2;
          rc = esimd::block_load<float, 16>(cs);
          rs = esimd::block_load<float, 16>(cs + kCsaRot / 2);
        }
        esimd::simd<bf16, kG * 16> qa0[HGN_WG], qa1[HGN_WG];
#pragma unroll
        for (int g = 0; g < HGN_WG; ++g) {
#pragma unroll
          for (int hh = 0; hh < kG; ++hh) {
            esimd::simd<float, 32> qv = esimd::block_load<float, 32>(yq + (static_cast<size_t>(r) * hq + (hg0 + g) * kG + hh) * kL + i * 32);
            if (do_rot) {
              const esimd::simd<float, 16> x0 = qv.template select<16, 2>(0), x1 = qv.template select<16, 2>(1);
              qv.template select<16, 2>(0) = x0 * rc - x1 * rs;
              qv.template select<16, 2>(1) = x0 * rs + x1 * rc;
            }
            qa0[g].template select<16, 1>(hh * 16) = qv.template select<16, 1>(0);
            qa1[g].template select<16, 1>(hh * 16) = qv.template select<16, 1>(16);
          }
        }

        auto score_sub = [&](int sub, int sp_slot) SYCL_ESIMD_FUNCTION {
          esimd::simd<bf16, 512> lt = load_sub(sub);
          esimd::simd<uint32_t, 256> kd = lt.template bit_cast_view<uint32_t>();
          esimd::simd<float, 128> c8[HGN_WG];
#pragma unroll
          for (int g = 0; g < HGN_WG; ++g) c8[g] = 0.f;
          {
            esimd::simd<uint32_t, 128> bd;
#pragma unroll
            for (int pp = 0; pp < 8; ++pp) bd.template select<16, 1>(pp * 16) = kd.template select<16, 16>(pp);
            const esimd::simd<bf16, 256> bk = bd.template bit_cast_view<bf16>();
#pragma unroll
            for (int g = 0; g < HGN_WG; ++g) c8[g] = xmx::dpas<8, 8, float, float, bf16, bf16>(c8[g], bk, qa0[g]);
          }
          {
            esimd::simd<uint32_t, 128> bd;
#pragma unroll
            for (int pp = 0; pp < 8; ++pp) bd.template select<16, 1>(pp * 16) = kd.template select<16, 16>(8 + pp);
            const esimd::simd<bf16, 256> bk = bd.template bit_cast_view<bf16>();
#pragma unroll
            for (int g = 0; g < HGN_WG; ++g) c8[g] = xmx::dpas<8, 8, float, float, bf16, bf16>(c8[g], bk, qa1[g]);
          }
#pragma unroll
          for (int g = 0; g < HGN_WG; ++g) {
            const int idx = (HGN_WG == 1) ? sp_slot : (g * 2 + sp_slot);
            esimd::slm_block_store<float, 128>(so(kSpOff + idx * kSpBuf + i * 128), c8[g]);
          }
        };

        auto reduce_slot = [&](int slot, int h) SYCL_ESIMD_FUNCTION {
          esimd::simd<float, 16> acc(0.f);
#pragma unroll
          for (int dg = 0; dg < kI; ++dg) acc += esimd::slm_block_load<float, 16>(so(kSpOff + slot * kSpBuf + dg * 128 + h * 16));
          return acc * kScale;
        };

        // ---- scores + fused reduction into per-head register vector sv[64] ----
        esimd::simd<float, kTile> sv(-INFINITY);
        if constexpr (HGN_WG == 1) {
#pragma unroll 1
          for (int sub = 0; sub < kSubs; ++sub) {
            if (sub * 16 >= nt) break;
            score_sub(sub, sub);
          }
          esimd::barrier();
          if (i < kG) {
            sv.template select<16, 1>(0) = reduce_slot(0, i);
            if (16 < nt) sv.template select<16, 1>(16) = reduce_slot(1, i);
            if (32 < nt) sv.template select<16, 1>(32) = reduce_slot(2, i);
            if (48 < nt) sv.template select<16, 1>(48) = reduce_slot(3, i);
          }
        } else {
          const int g = i / kG, h = i % kG;
          score_sub(0, 0);
          if (16 < nt) score_sub(1, 1);
          esimd::barrier();
          sv.template select<16, 1>(0) = reduce_slot(g * 2 + 0, h);
          if (16 < nt) sv.template select<16, 1>(16) = reduce_slot(g * 2 + 1, h);
          if (32 < nt) {
            esimd::barrier();
            score_sub(2, 0);
            if (48 < nt) score_sub(3, 1);
            esimd::barrier();
            sv.template select<16, 1>(32) = reduce_slot(g * 2 + 0, h);
            if (48 < nt) sv.template select<16, 1>(48) = reduce_slot(g * 2 + 1, h);
          }
        }

        // ---- softmax per head directly into kPvOff ----
        float Mh = 0.f, Lh = 0.f;
        if (i < HGN_WG * kG) {
          const esimd::simd<int32_t, kTile> ti(0, 1);
          sv.merge(esimd::simd<float, kTile>(-INFINITY), ti >= nt);
          Mh = esimd::hmax<float>(sv);
          esimd::simd<float, kTile> pe = esimd::exp(sv - Mh);
          pe.merge(esimd::simd<float, kTile>(0.f), ti >= nt);
          Lh = esimd::reduce<float>(pe, std::plus<>());
          esimd::slm_block_store<float, kTile>(so(kPvOff + i * kTile), pe);
        }
        esimd::barrier();

        // ---- P V (reload sub-tile KV from 256 KB L1; reuse P weights across both 16-dim halves) ----
        esimd::simd<float, 128> o8_0[HGN_WG], o8_1[HGN_WG];
#pragma unroll
        for (int g = 0; g < HGN_WG; ++g) {
          o8_0[g] = 0.f;
          o8_1[g] = 0.f;
        }
#pragma unroll 1
        for (int sub = 0; sub < kSubs; ++sub) {
          if (sub * 16 >= nt) break;
          esimd::simd<bf16, 512> lt = load_sub(sub);
          esimd::simd<bf16, 256> bv0, bv1;
#pragma unroll
          for (int qq = 0; qq < 8; ++qq) {
            bv0.template select<16, 2>(qq * 32) = lt.template select<16, 1>(2 * qq * 32);
            bv0.template select<16, 2>(qq * 32 + 1) = lt.template select<16, 1>((2 * qq + 1) * 32);
            bv1.template select<16, 2>(qq * 32) = lt.template select<16, 1>(2 * qq * 32 + 16);
            bv1.template select<16, 2>(qq * 32 + 1) = lt.template select<16, 1>((2 * qq + 1) * 32 + 16);
          }
#pragma unroll
          for (int g = 0; g < HGN_WG; ++g) {
            esimd::simd<float, 128> pw;
#pragma unroll
            for (int hh = 0; hh < kG; ++hh)
              pw.template select<16, 1>(hh * 16) = esimd::slm_block_load<float, 16>(so(kPvOff + (g * kG + hh) * kTile + sub * 16));
            const esimd::simd<bf16, 128> ph = pw;
            const esimd::simd<bf16, 128> pl = pw - esimd::simd<float, 128>(ph);
            o8_0[g] = xmx::dpas<8, 8, float, float, bf16, bf16>(o8_0[g], bv0, ph);
            o8_0[g] = xmx::dpas<8, 8, float, float, bf16, bf16>(o8_0[g], bv0, pl);
            o8_1[g] = xmx::dpas<8, 8, float, float, bf16, bf16>(o8_1[g], bv1, ph);
            o8_1[g] = xmx::dpas<8, 8, float, float, bf16, bf16>(o8_1[g], bv1, pl);
          }
        }
#pragma unroll
        for (int g = 0; g < HGN_WG; ++g) {
          float *pb = part + ((static_cast<size_t>(r) * hgn + hg0 + g) * kT + tile) * kG * kPS;
#pragma unroll
          for (int hh = 0; hh < kG; ++hh) {
            esimd::simd<float, 32> out32;
            out32.template select<16, 1>(0) = o8_0[g].template select<16, 1>(hh * 16);
            out32.template select<16, 1>(16) = o8_1[g].template select<16, 1>(hh * 16);
            esimd::block_store<float, 32>(pb + hh * kPS + i * 32, out32);
          }
        }
        if (i < HGN_WG * kG) {
          const int g = i / kG, h = i % kG;
          float *pb = part + ((static_cast<size_t>(r) * hgn + hg0 + g) * kT + tile) * kG * kPS;
          esimd::simd<float, 2> ml;
          ml[0] = Mh;
          ml[1] = Lh;
          esimd::block_store<float, 2>(pb + h * kPS + kL, ml);
        }
      });
}

// ---- wide tree & cross-row KV tile reuse attention ---------------------------------------------------------------------
// One WG processes W * RB rows of the same segment (4, 8, or 16 rows) over one (head group, 64-key tile).
// Three uniform key zones per segment:
//   Zone 0 (tile < nh_tiles):  committed history window [p0 - nw_hist .. p0 - 1] (<= 2 tiles), masked per-row by vp - 127.
//   Zone 1 (tile == nh_tiles): speculative tree / step rows [0 .. seg_len - 1] (1 tile, <= 64), masked by uint64_t tree_mask.
//   Zone 2 (tile > nh_tiles):  compressed KV rows from sel->ids (<= 8 tiles). Shared across all W * RB rows when shared_sel
//                              is true or when all rows in the WG agree on this tile's IDs, else per-row fallback.
// For W = 1, RB = 4 (16 threads): 32 KB SLM, thread i loads each 16-key sub-tile once and reuses it across 4 rows (4x).
// For W = 4, RB = 2 or 4 (64 threads): 48 KB SLM, all 64 threads cooperatively load each 16-key sub-tile once into 16 KB
// SLM (4 keys per thread) and reuse it across 8 or 16 rows (8x / 16x lower KV DRAM traffic).
template <int W, int RB, CsaKvFmt WIN_FMT, CsaKvFmt KV_FMT>
class CsaAttnTreeK;
template <int W, int RB, CsaKvFmt WIN_FMT, CsaKvFmt KV_FMT>
sycl::event attn_tree_launch(sycl::queue &q, const CsaShape &s, const CsaTp &tp, bool comp, int rows, int tiles, const CsaWeights &w,
                             const CsaWin &win, const CsaKv *kv, const CsaSel *sel, const SegW &sw, const CsaScratch &sc) {
  static_assert((W == 1 && RB == 4) || (W == 4 && (RB == 2 || RB == 4)), "csa attn_tree_launch: (W, RB) = (1,4), (4,2), or (4,4)");
  constexpr int kI = kAttnItems;              // 16 dim-threads per row-slot
  constexpr int kWg = W * kI;                 // 16 or 64 threads per WG
  constexpr int kRowsWg = W * RB;             // 4, 8, or 16 rows per WG
  constexpr int kSubs = kTile / 16;           // 4 sub-tiles of 16 keys
  constexpr int kSpBuf = kI * kG * 16;        // 2048 floats (8 KB) per single-row score-partial buffer
  constexpr int kKvBytes = (W > 1) ? (kI * 16 * 32 * 2) : 0;  // 16 KB cooperative KV sub-tile buffer
  constexpr int kSpOff = kKvBytes / 4;        // float offset of score partials (0 for W=1, 4096 for W=4)
  constexpr int kSpSlots = (W == 1) ? RB : W; // 4 slots (32 KB) in both W=1,RB=4 and W=4,RB=2|4
  constexpr int kPvOff = kSpOff;              // P weights reuse kSpOff after score reduction (<= 32 KB; disjoint from kKvOff)
  constexpr int kSlm = kKvBytes + kSpSlots * kSpBuf * 4;      // 32 KB (W=1) or 48 KB (W=4)
  constexpr int kSvPerThread = (RB == 2) ? 1 : 2;             // 1 head/thread for RB=2, 2 heads/thread for RB=4

  const int hq = tp.hq(s), hgn = hq / kG, top_k = s.top_k;
  const int segs = seg_count(rows, sw.seg_rows);
  const int max_seg = seg_size(rows, sw.seg_rows);
  const int rb_per_seg = (max_seg + kRowsWg - 1) / kRowsWg;
  const int ring_rows = win.ring_rows > 0 ? win.ring_rows : kCsaRing;
  const bool use_step = sw.tree_mask != nullptr &&
                        (WIN_FMT == CsaKvFmt::bf16 ? (win.step_rows != nullptr) : (win.step_qdata != nullptr && win.step_qscale != nullptr));
  const bf16 *ring = win.rows, *ring_s = win.qscale;
  const uint8_t *ring_q = win.qdata;
  const bf16 *step_bf = use_step ? win.step_rows : win.rows;
  const uint8_t *step_q = use_step ? win.step_qdata : win.qdata;
  const bf16 *step_s = use_step ? win.step_qscale : win.qscale;
  const bf16 *lat = comp ? kv->lat : nullptr, *lat_s = comp ? kv->lat_s : nullptr;
  const uint8_t *lat_q = comp ? kv->lat_q : nullptr;
  const int32_t *pages0 = comp ? kv->pages : nullptr, *ids = comp ? sel->ids : nullptr, *nsel_p = comp ? sel->n : nullptr;
  const int32_t *rec = sw.rec, *tpos = sw.tree_pos;
  const uint64_t *tmask = sw.tree_mask;
  const int slot_pages = comp ? kv->slot_pages : 0, rstride = sw.stride, seg_rows = sw.seg_rows;
  const bool shared_sel = sw.shared_sel;
  const float *yq = sc.yq, *rope = w.rope;
  float *part = sc.part;

  return q.parallel_for<CsaAttnTreeK<W, RB, WIN_FMT, KV_FMT>>(
      sycl::nd_range<3>({static_cast<size_t>(segs) * rb_per_seg, static_cast<size_t>(hgn), static_cast<size_t>(tiles) * kWg}, {1, 1, kWg}),
      [=](sycl::nd_item<3> it) SYCL_ESIMD_KERNEL {
        esimd::slm_init<kSlm>();
        const int g0 = static_cast<int>(it.get_group(0));
        const int seg = g0 / rb_per_seg, rb_blk = g0 % rb_per_seg;
        const int hg = static_cast<int>(it.get_group(1));
        const int tile = static_cast<int>(it.get_group(2));
        const int lid = static_cast<int>(it.get_local_id(2));
        const int w_id = (W == 1) ? 0 : (lid / kI);
        const int i = (W == 1) ? lid : (lid % kI);
        auto so = [](int f) SYCL_ESIMD_FUNCTION { return static_cast<uint32_t>(f * 4); };

        int r_seg0 = 0, seg_len = 0;
        seg_span(seg_rows, rows, seg, r_seg0, seg_len);
        const int blk_r0 = rb_blk * kRowsWg;
        if (blk_r0 >= seg_len) return;
        const int n_blk = (seg_len - blk_r0 < kRowsWg) ? (seg_len - blk_r0) : kRowsWg;

        const SegRow srw0 = seg_row(rec, rstride, seg_rows, r_seg0);
        const int slot = srw0.slot, p0 = srw0.pos;
        const int nw_hist = p0 < (kCsaWin - 1) ? p0 : (kCsaWin - 1);
        const int nh_tiles = (nw_hist + kTile - 1) / kTile;
        const int w_lo = p0 - nw_hist;

        const int zone = tile < nh_tiles ? 0 : (tile == nh_tiles ? 1 : 2);
        if (zone == 2 && !comp) return;

        int nt = 0;
        int ct0 = 0;
        bool same_sel = true;
        const int32_t *pages = comp ? pages0 + static_cast<size_t>(slot) * slot_pages : nullptr;
        const int32_t *id_row0 = comp ? ids + static_cast<size_t>(shared_sel ? r_seg0 : (r_seg0 + blk_r0)) * top_k : nullptr;

        if (zone == 0) {
          const int ht0 = tile * kTile;
          nt = (nw_hist - ht0 < kTile) ? (nw_hist - ht0) : kTile;
        } else if (zone == 1) {
          nt = seg_len;
        } else {
          ct0 = (tile - nh_tiles - 1) * kTile;
          if (shared_sel) {
            const int nsel0 = nsel_p[r_seg0];
            if (ct0 >= nsel0) return;
            nt = (nsel0 - ct0 < kTile) ? (nsel0 - ct0) : kTile;
            same_sel = true;
          } else {
            int max_nsel = 0, nsel0 = nsel_p[r_seg0 + blk_r0];
            bool eq_n = true;
            for (int rr = 0; rr < n_blk; ++rr) {
              const int ns = nsel_p[r_seg0 + blk_r0 + rr];
              if (ns > max_nsel) max_nsel = ns;
              if (ns != nsel0) eq_n = false;
            }
            if (ct0 >= max_nsel) return;
            nt = (max_nsel - ct0 < kTile) ? (max_nsel - ct0) : kTile;
            if (!eq_n) {
              same_sel = false;
            } else if (n_blk > 1) {
              if (lid == 0) {
                esimd::simd<uint32_t, 4> fl(1u);
                esimd::slm_block_store<uint32_t, 4>(so(kSpOff), fl);
              }
              esimd::barrier();
              bool local_ok = true;
              for (int k = lid; k < nt && local_ok; k += kWg) {
                const int32_t ref_id = id_row0[ct0 + k];
                for (int rr = 1; rr < n_blk; ++rr) {
                  if (ids[static_cast<size_t>(r_seg0 + blk_r0 + rr) * top_k + ct0 + k] != ref_id) {
                    local_ok = false;
                    break;
                  }
                }
              }
              if (!local_ok) {
                esimd::simd<uint32_t, 4> fl(0u);
                esimd::slm_block_store<uint32_t, 4>(so(kSpOff), fl);
              }
              esimd::barrier();
              same_sel = (esimd::slm_block_load<uint32_t, 4>(so(kSpOff))[0] != 0u);
              esimd::barrier();
            }
          }
        }

        const size_t rbase = static_cast<size_t>(slot) * ring_rows;
        const size_t sbase = static_cast<size_t>(slot) * kCsaMaxRows;
        const int ht0 = tile * kTile;

        auto load_key_shared = [&](int tc) SYCL_ESIMD_FUNCTION {
          if (zone == 0) {
            const size_t rr = rbase + static_cast<size_t>((w_lo + ht0 + tc) % ring_rows);
            return load_kv32<WIN_FMT>(ring, ring_q, ring_s, rr, i);
          } else if (zone == 1) {
            const size_t sr = use_step ? (sbase + static_cast<size_t>(tc))
                                       : (rbase + static_cast<size_t>((p0 + tc) % ring_rows));
            return load_kv32<WIN_FMT>(step_bf, step_q, step_s, sr, i);
          } else {
            const int id = id_row0[ct0 + tc];
            const size_t pr = static_cast<size_t>(pages[id / kCsaPage] * kCsaPage + id % kCsaPage);
            return load_kv32<KV_FMT>(lat, lat_q, lat_s, pr, i);
          }
        };

        auto load_sub_shared = [&](int sub) SYCL_ESIMD_FUNCTION {
          const int s0 = sub * 16;
          if constexpr (W == 1) {
            esimd::simd<bf16, 512> lt;
#pragma unroll
            for (int tl = 0; tl < 16; ++tl) {
              const int tc = (s0 + tl < nt) ? (s0 + tl) : (nt - 1);
              lt.template select<32, 1>(tl * 32) = load_key_shared(tc);
            }
            return lt;
          } else {
            // Cooperative 64-thread load: each of the 4 w-slots loads 4 keys of dim-chunk i into SLM[kKvOff].
            esimd::simd<bf16, 128> kv4;
#pragma unroll
            for (int k = 0; k < 4; ++k) {
              const int tl = w_id * 4 + k;
              const int tc = (s0 + tl < nt) ? (s0 + tl) : (nt - 1);
              kv4.template select<32, 1>(k * 32) = load_key_shared(tc);
            }
            const uint32_t koff = static_cast<uint32_t>((i * 16 + w_id * 4) * 32 * 2);
            esimd::slm_block_store<bf16, 128>(koff, kv4);
            esimd::barrier();
            esimd::simd<bf16, 512> lt;
            const uint32_t roff = static_cast<uint32_t>(i * 512 * 2);
            lt.template select<256, 1>(0) = esimd::slm_block_load<bf16, 256>(roff);
            lt.template select<256, 1>(256) = esimd::slm_block_load<bf16, 256>(roff + 256u * 2u);
            return lt;
          }
        };

        auto load_sub_per_row = [&](int sub, int r_global) SYCL_ESIMD_FUNCTION {
          esimd::simd<bf16, 512> lt;
          const int s0 = sub * 16;
          const int nsel_r = nsel_p[r_global];
          const int nt_r = nsel_r > ct0 ? ((nsel_r - ct0 < kTile) ? (nsel_r - ct0) : kTile) : 0;
          const int32_t *id_r = ids + static_cast<size_t>(r_global) * top_k;
          if (nt_r == 0) {
            lt = esimd::simd<float, 512>(0.f);
            return lt;
          }
#pragma unroll
          for (int tl = 0; tl < 16; ++tl) {
            const int tc = (s0 + tl < nt_r) ? (s0 + tl) : (nt_r - 1);
            const int id = id_r[ct0 + tc];
            const size_t pr = static_cast<size_t>(pages[id / kCsaPage] * kCsaPage + id % kCsaPage);
            lt.template select<32, 1>(tl * 32) = load_kv32<KV_FMT>(lat, lat_q, lat_s, pr, i);
          }
          return lt;
        };

        // Precompute per-row positions, masks, and rotated Q for this thread's RB rows.
        const bool do_rot = i * 32 >= kRot0;
        esimd::simd<bf16, kG * 16> qa0[RB], qa1[RB];
        int r_glob[RB];
        int vp_row[RB];
        uint64_t mask_row[RB];
        bool live_row[RB];
#pragma unroll
        for (int rb = 0; rb < RB; ++rb) {
          const int j_loc = blk_r0 + w_id * RB + rb;
          live_row[rb] = j_loc < seg_len;
          r_glob[rb] = r_seg0 + (live_row[rb] ? j_loc : 0);
          if (live_row[rb]) {
            if (tmask) {
              mask_row[rb] = tmask[r_glob[rb]];
              const int dep = popcount64_esimd(mask_row[rb]) - 1;
              vp_row[rb] = tpos ? tpos[r_glob[rb]] : (p0 + (dep > 0 ? dep : 0));
            } else {
              mask_row[rb] = (j_loc >= 63) ? ~0ull : ((1ull << (j_loc + 1)) - 1ull);
              vp_row[rb] = p0 + j_loc;
            }
            esimd::simd<float, 16> rc(1.f), rs(0.f);
            if (do_rot) {
              const float *cs = rope + static_cast<size_t>(vp_row[rb]) * kRope + (i * 32 - kRot0) / 2;
              rc = esimd::block_load<float, 16>(cs);
              rs = esimd::block_load<float, 16>(cs + kCsaRot / 2);
            }
#pragma unroll
            for (int hh = 0; hh < kG; ++hh) {
              esimd::simd<float, 32> qv =
                  esimd::block_load<float, 32>(yq + (static_cast<size_t>(r_glob[rb]) * hq + hg * kG + hh) * kL + i * 32);
              if (do_rot) {
                const esimd::simd<float, 16> x0 = qv.template select<16, 2>(0), x1 = qv.template select<16, 2>(1);
                qv.template select<16, 2>(0) = x0 * rc - x1 * rs;
                qv.template select<16, 2>(1) = x0 * rs + x1 * rc;
              }
              qa0[rb].template select<16, 1>(hh * 16) = qv.template select<16, 1>(0);
              qa1[rb].template select<16, 1>(hh * 16) = qv.template select<16, 1>(16);
            }
          } else {
            mask_row[rb] = 0ull;
            vp_row[rb] = p0;
            qa0[rb] = esimd::simd<float, kG * 16>(0.f);
            qa1[rb] = esimd::simd<float, kG * 16>(0.f);
          }
        }

        auto reduce_row_slot = [&](int slot_idx, int h) SYCL_ESIMD_FUNCTION {
          esimd::simd<float, 16> acc(0.f);
#pragma unroll
          for (int dg = 0; dg < kI; ++dg) acc += esimd::slm_block_load<float, 16>(so(kSpOff + slot_idx * kSpBuf + dg * 128 + h * 16));
          return acc * kScale;
        };

        // ---- Phase 1: Q * K across all 4 sub-tiles, reducing into thread-owned sv[kSvPerThread][64] ----
        esimd::simd<float, kTile> sv[kSvPerThread];
#pragma unroll
        for (int sidx = 0; sidx < kSvPerThread; ++sidx) sv[sidx] = -INFINITY;

#pragma unroll 1
        for (int sub = 0; sub < kSubs; ++sub) {
          if (sub * 16 >= nt) break;
          if constexpr (W == 1) {
            // W = 1, RB = 4: all 4 rows share 1 register-loaded lt when same_sel is true.
            if (same_sel) {
              esimd::simd<bf16, 512> lt = load_sub_shared(sub);
              esimd::simd<uint32_t, 256> kd = lt.template bit_cast_view<uint32_t>();
              esimd::simd<bf16, 256> bk0, bk1;
              {
                esimd::simd<uint32_t, 128> bd0, bd1;
#pragma unroll
                for (int pp = 0; pp < 8; ++pp) {
                  bd0.template select<16, 1>(pp * 16) = kd.template select<16, 16>(pp);
                  bd1.template select<16, 1>(pp * 16) = kd.template select<16, 16>(8 + pp);
                }
                bk0 = bd0.template bit_cast_view<bf16>();
                bk1 = bd1.template bit_cast_view<bf16>();
              }
#pragma unroll
              for (int rb = 0; rb < RB; ++rb) {
                esimd::simd<float, 128> c8(0.f);
                if (live_row[rb]) {
                  c8 = xmx::dpas<8, 8, float, float, bf16, bf16>(c8, bk0, qa0[rb]);
                  c8 = xmx::dpas<8, 8, float, float, bf16, bf16>(c8, bk1, qa1[rb]);
                }
                esimd::slm_block_store<float, 128>(so(kSpOff + rb * kSpBuf + i * 128), c8);
              }
            } else {
#pragma unroll
              for (int rb = 0; rb < RB; ++rb) {
                esimd::simd<float, 128> c8(0.f);
                if (live_row[rb]) {
                  esimd::simd<bf16, 512> lt = load_sub_per_row(sub, r_glob[rb]);
                  esimd::simd<uint32_t, 256> kd = lt.template bit_cast_view<uint32_t>();
                  esimd::simd<uint32_t, 128> bd;
#pragma unroll
                  for (int pp = 0; pp < 8; ++pp) bd.template select<16, 1>(pp * 16) = kd.template select<16, 16>(pp);
                  c8 = xmx::dpas<8, 8, float, float, bf16, bf16>(c8, bd.template bit_cast_view<bf16>().read(), qa0[rb]);
#pragma unroll
                  for (int pp = 0; pp < 8; ++pp) bd.template select<16, 1>(pp * 16) = kd.template select<16, 16>(8 + pp);
                  c8 = xmx::dpas<8, 8, float, float, bf16, bf16>(c8, bd.template bit_cast_view<bf16>().read(), qa1[rb]);
                }
                esimd::slm_block_store<float, 128>(so(kSpOff + rb * kSpBuf + i * 128), c8);
              }
            }
            esimd::barrier();
            const int rb0 = i / kG, h0 = i % kG;
            sv[0].template select<16, 1>(sub * 16) = reduce_row_slot(rb0, h0);
            sv[1].template select<16, 1>(sub * 16) = reduce_row_slot(rb0 + 2, h0);
            esimd::barrier();
          } else {
            // W = 4, RB = 2 or 4: cooperative SLM KV load (when same_sel), then 1 row per w-slot reduced per barrier.
            esimd::simd<bf16, 256> bk0, bk1;
            if (same_sel) {
              esimd::simd<bf16, 512> lt = load_sub_shared(sub);
              esimd::simd<uint32_t, 256> kd = lt.template bit_cast_view<uint32_t>();
              esimd::simd<uint32_t, 128> bd0, bd1;
#pragma unroll
              for (int pp = 0; pp < 8; ++pp) {
                bd0.template select<16, 1>(pp * 16) = kd.template select<16, 16>(pp);
                bd1.template select<16, 1>(pp * 16) = kd.template select<16, 16>(8 + pp);
              }
              bk0 = bd0.template bit_cast_view<bf16>();
              bk1 = bd1.template bit_cast_view<bf16>();
            }
#pragma unroll
            for (int rb = 0; rb < RB; ++rb) {
              esimd::simd<float, 128> c8(0.f);
              if (live_row[rb]) {
                if (same_sel) {
                  c8 = xmx::dpas<8, 8, float, float, bf16, bf16>(c8, bk0, qa0[rb]);
                  c8 = xmx::dpas<8, 8, float, float, bf16, bf16>(c8, bk1, qa1[rb]);
                } else {
                  esimd::simd<bf16, 512> lt = load_sub_per_row(sub, r_glob[rb]);
                  esimd::simd<uint32_t, 256> kd = lt.template bit_cast_view<uint32_t>();
                  esimd::simd<uint32_t, 128> bd;
#pragma unroll
                  for (int pp = 0; pp < 8; ++pp) bd.template select<16, 1>(pp * 16) = kd.template select<16, 16>(pp);
                  c8 = xmx::dpas<8, 8, float, float, bf16, bf16>(c8, bd.template bit_cast_view<bf16>().read(), qa0[rb]);
#pragma unroll
                  for (int pp = 0; pp < 8; ++pp) bd.template select<16, 1>(pp * 16) = kd.template select<16, 16>(8 + pp);
                  c8 = xmx::dpas<8, 8, float, float, bf16, bf16>(c8, bd.template bit_cast_view<bf16>().read(), qa1[rb]);
                }
              }
              esimd::slm_block_store<float, 128>(so(kSpOff + w_id * kSpBuf + i * 128), c8);
              esimd::barrier();
              if ((rb & 1) == (i / kG)) {
                sv[rb >> 1].template select<16, 1>(sub * 16) = reduce_row_slot(w_id, i % kG);
              }
              esimd::barrier();
            }
          }
        }

        // ---- Phase 2: Per-row causal/window/tree mask + safe softmax directly into SLM[kPvOff] ----
        float Mh[kSvPerThread], Lh[kSvPerThread];
        const esimd::simd<int32_t, kTile> ti(0, 1);
#pragma unroll
        for (int sidx = 0; sidx < kSvPerThread; ++sidx) {
          const int rb_m = (i / kG) + sidx * 2;
          const int h_m = i % kG;
          Mh[sidx] = -INFINITY;
          Lh[sidx] = 0.f;
          esimd::simd<float, kTile> pe(0.f);
          if (live_row[rb_m]) {
            esimd::simd_mask<kTile> masked = (ti >= nt);
            if (zone == 0) {
              const int win_lo_r = vp_row[rb_m] - kCsaWin + 1;
              const int min_k = win_lo_r - (w_lo + ht0);
              masked = masked | (ti < min_k);
            } else if (zone == 1) {
              const uint64_t m = mask_row[rb_m];
              const uint32_t m_lo = static_cast<uint32_t>(m);
              const uint32_t m_hi = static_cast<uint32_t>(m >> 32);
              const esimd::simd<uint32_t, 32> bit32(0u, 1u);
              const esimd::simd<uint32_t, 32> sh = esimd::simd<uint32_t, 32>(1u) << bit32;
              esimd::simd<uint32_t, kTile> vu;
              vu.template select<32, 1>(0) = esimd::simd<uint32_t, 32>(m_lo) & sh;
              vu.template select<32, 1>(32) = esimd::simd<uint32_t, 32>(m_hi) & sh;
              masked = masked | (vu == 0u);
            } else if (!same_sel) {
              const int nsel_r = nsel_p[r_glob[rb_m]];
              const int nt_r = nsel_r > ct0 ? ((nsel_r - ct0 < kTile) ? (nsel_r - ct0) : kTile) : 0;
              masked = (ti >= nt_r);
            }
            esimd::simd<float, kTile> svec = sv[sidx];
            svec.merge(esimd::simd<float, kTile>(-INFINITY), masked);
            const float mx = esimd::hmax<float>(svec);
            Mh[sidx] = mx;
            if (mx > -INFINITY) {
              pe = esimd::exp(svec - mx);
              pe.merge(esimd::simd<float, kTile>(0.f), masked);
              Lh[sidx] = esimd::reduce<float>(pe, std::plus<>());
            }
          }
          esimd::slm_block_store<float, kTile>(so(kPvOff + ((w_id * RB + rb_m) * kG + h_m) * kTile), pe);
        }
        esimd::barrier();

        // ---- Phase 3: P * V (shared KV sub-tile reused across all W * RB rows; bv0/bv1 share 8 GRFs) ----
        esimd::simd<float, 128> o8_0[RB], o8_1[RB];
#pragma unroll
        for (int rb = 0; rb < RB; ++rb) {
          o8_0[rb] = 0.f;
          o8_1[rb] = 0.f;
        }
#pragma unroll 1
        for (int sub = 0; sub < kSubs; ++sub) {
          if (sub * 16 >= nt) break;
          if (same_sel) {
            esimd::simd<bf16, 512> lt = load_sub_shared(sub);
            if constexpr (W > 1) esimd::barrier();  // kKvOff free for next sub-tile
            esimd::simd<bf16, 256> bv;
#pragma unroll
            for (int qq = 0; qq < 8; ++qq) {
              bv.template select<16, 2>(qq * 32) = lt.template select<16, 1>(2 * qq * 32);
              bv.template select<16, 2>(qq * 32 + 1) = lt.template select<16, 1>((2 * qq + 1) * 32);
            }
#pragma unroll
            for (int rb = 0; rb < RB; ++rb) {
              if (!live_row[rb]) continue;
              esimd::simd<float, 128> pw;
#pragma unroll
              for (int hh = 0; hh < kG; ++hh)
                pw.template select<16, 1>(hh * 16) = esimd::slm_block_load<float, 16>(so(kPvOff + ((w_id * RB + rb) * kG + hh) * kTile + sub * 16));
              const esimd::simd<bf16, 128> ph = pw;
              const esimd::simd<bf16, 128> pl = pw - esimd::simd<float, 128>(ph);
              o8_0[rb] = xmx::dpas<8, 8, float, float, bf16, bf16>(o8_0[rb], bv, ph);
              o8_0[rb] = xmx::dpas<8, 8, float, float, bf16, bf16>(o8_0[rb], bv, pl);
            }
#pragma unroll
            for (int qq = 0; qq < 8; ++qq) {
              bv.template select<16, 2>(qq * 32) = lt.template select<16, 1>(2 * qq * 32 + 16);
              bv.template select<16, 2>(qq * 32 + 1) = lt.template select<16, 1>((2 * qq + 1) * 32 + 16);
            }
#pragma unroll
            for (int rb = 0; rb < RB; ++rb) {
              if (!live_row[rb]) continue;
              esimd::simd<float, 128> pw;
#pragma unroll
              for (int hh = 0; hh < kG; ++hh)
                pw.template select<16, 1>(hh * 16) = esimd::slm_block_load<float, 16>(so(kPvOff + ((w_id * RB + rb) * kG + hh) * kTile + sub * 16));
              const esimd::simd<bf16, 128> ph = pw;
              const esimd::simd<bf16, 128> pl = pw - esimd::simd<float, 128>(ph);
              o8_1[rb] = xmx::dpas<8, 8, float, float, bf16, bf16>(o8_1[rb], bv, ph);
              o8_1[rb] = xmx::dpas<8, 8, float, float, bf16, bf16>(o8_1[rb], bv, pl);
            }
          } else {
#pragma unroll
            for (int rb = 0; rb < RB; ++rb) {
              if (!live_row[rb]) continue;
              esimd::simd<bf16, 512> lt = load_sub_per_row(sub, r_glob[rb]);
              esimd::simd<float, 128> pw;
#pragma unroll
              for (int hh = 0; hh < kG; ++hh)
                pw.template select<16, 1>(hh * 16) = esimd::slm_block_load<float, 16>(so(kPvOff + ((w_id * RB + rb) * kG + hh) * kTile + sub * 16));
              const esimd::simd<bf16, 128> ph = pw;
              const esimd::simd<bf16, 128> pl = pw - esimd::simd<float, 128>(ph);
              esimd::simd<bf16, 256> bv;
#pragma unroll
              for (int qq = 0; qq < 8; ++qq) {
                bv.template select<16, 2>(qq * 32) = lt.template select<16, 1>(2 * qq * 32);
                bv.template select<16, 2>(qq * 32 + 1) = lt.template select<16, 1>((2 * qq + 1) * 32);
              }
              o8_0[rb] = xmx::dpas<8, 8, float, float, bf16, bf16>(o8_0[rb], bv, ph);
              o8_0[rb] = xmx::dpas<8, 8, float, float, bf16, bf16>(o8_0[rb], bv, pl);
#pragma unroll
              for (int qq = 0; qq < 8; ++qq) {
                bv.template select<16, 2>(qq * 32) = lt.template select<16, 1>(2 * qq * 32 + 16);
                bv.template select<16, 2>(qq * 32 + 1) = lt.template select<16, 1>((2 * qq + 1) * 32 + 16);
              }
              o8_1[rb] = xmx::dpas<8, 8, float, float, bf16, bf16>(o8_1[rb], bv, ph);
              o8_1[rb] = xmx::dpas<8, 8, float, float, bf16, bf16>(o8_1[rb], bv, pl);
            }
          }
        }

        // ---- Store partials o[8][512] and (Mh, Lh) for each live row ----
#pragma unroll
        for (int rb = 0; rb < RB; ++rb) {
          if (!live_row[rb]) continue;
          float *pb = part + ((static_cast<size_t>(r_glob[rb]) * hgn + hg) * kT + tile) * kG * kPS;
#pragma unroll
          for (int hh = 0; hh < kG; ++hh) {
            esimd::simd<float, 32> out32;
            out32.template select<16, 1>(0) = o8_0[rb].template select<16, 1>(hh * 16);
            out32.template select<16, 1>(16) = o8_1[rb].template select<16, 1>(hh * 16);
            esimd::block_store<float, 32>(pb + hh * kPS + i * 32, out32);
          }
        }
#pragma unroll
        for (int sidx = 0; sidx < kSvPerThread; ++sidx) {
          const int rb_m = (i / kG) + sidx * 2;
          const int h_m = i % kG;
          if (!live_row[rb_m]) continue;
          float *pb = part + ((static_cast<size_t>(r_glob[rb_m]) * hgn + hg) * kT + tile) * kG * kPS;
          esimd::simd<float, 2> ml;
          ml[0] = Mh[sidx];
          ml[1] = Lh[sidx];
          esimd::block_store<float, 2>(pb + h_m * kPS + kL, ml);
        }
      });
}

template <CsaKvFmt WIN_FMT, CsaKvFmt KV_FMT>
sycl::event attn_fmt(sycl::queue &q, const CsaShape &s, const CsaTp &tp, bool comp, int rows, int tiles, const CsaWeights &w, const CsaWin &win,
                     const CsaKv *kv, const CsaSel *sel, const SegW &sw, const CsaScratch &sc) {
  const int hgn = tp.hq(s) / kG;
  if (sw.tree_mask != nullptr || sw.reuse_kv) {
    const int max_seg = seg_size(rows, sw.seg_rows);
    const int rb = csa_tree_row_block(max_seg, hgn * seg_count(rows, sw.seg_rows), tiles);
    if (rb >= 16) return attn_tree_launch<4, 4, WIN_FMT, KV_FMT>(q, s, tp, comp, rows, tiles, w, win, kv, sel, sw, sc);
    if (rb >= 8) return attn_tree_launch<4, 2, WIN_FMT, KV_FMT>(q, s, tp, comp, rows, tiles, w, win, kv, sel, sw, sc);
    return attn_tree_launch<1, 4, WIN_FMT, KV_FMT>(q, s, tp, comp, rows, tiles, w, win, kv, sel, sw, sc);
  }
  // Linear decode/prefill fast path: fuse 2 head groups per WG on TP4/TP2/TP1 when grid fills all 32 B70 Xe cores.
  if (hgn % 2 == 0 && static_cast<long>(rows) * (hgn / 2) * tiles >= 32)
    return attn_launch<2, WIN_FMT, KV_FMT>(q, s, tp, comp, rows, tiles, w, win, kv, sel, sw, sc);
  // Single-pass 32-thread BF16 fast path avoids double KV gather and doubles occupancy at R=1 TP8 long context.
  if constexpr (WIN_FMT == CsaKvFmt::bf16 && KV_FMT == CsaKvFmt::bf16)
    return attn_launch_bf16_32(q, s, tp, comp, rows, tiles, w, win, kv, sel, sw, sc);
  return attn_launch<1, WIN_FMT, KV_FMT>(q, s, tp, comp, rows, tiles, w, win, kv, sel, sw, sc);
}

sycl::event attn(sycl::queue &q, const CsaShape &s, const CsaTp &tp, bool comp, int rows, int tiles, const CsaWeights &w, const CsaWin &win,
                 const CsaKv *kv, const CsaSel *sel, const SegW &sw, const CsaScratch &sc) {
  const CsaKvFmt wf = win.fmt;
  const CsaKvFmt kf = comp ? kv->fmt : wf;
  if (wf == CsaKvFmt::bf16 && kf == CsaKvFmt::bf16) return attn_fmt<CsaKvFmt::bf16, CsaKvFmt::bf16>(q, s, tp, comp, rows, tiles, w, win, kv, sel, sw, sc);
  if (wf == CsaKvFmt::bf16 && kf == CsaKvFmt::fp8) return attn_fmt<CsaKvFmt::bf16, CsaKvFmt::fp8>(q, s, tp, comp, rows, tiles, w, win, kv, sel, sw, sc);
  if (wf == CsaKvFmt::bf16 && kf == CsaKvFmt::fp4) return attn_fmt<CsaKvFmt::bf16, CsaKvFmt::fp4>(q, s, tp, comp, rows, tiles, w, win, kv, sel, sw, sc);
  if (wf == CsaKvFmt::fp8 && kf == CsaKvFmt::fp8) return attn_fmt<CsaKvFmt::fp8, CsaKvFmt::fp8>(q, s, tp, comp, rows, tiles, w, win, kv, sel, sw, sc);
  if (wf == CsaKvFmt::fp4 && kf == CsaKvFmt::fp4) return attn_fmt<CsaKvFmt::fp4, CsaKvFmt::fp4>(q, s, tp, comp, rows, tiles, w, win, kv, sel, sw, sc);
  throw std::invalid_argument("csa_decode: unsupported (win.fmt, kv.fmt) pair (use matching formats or bf16 window + fp8/fp4 kv)");
}

// ---- merge: LSE over the tiles and the sink, inverse rope -> ol (ESIMD; 4 WGs x 4 threads x 32 dims per (row, head),
// fills all 32 Xe cores at R=1 TP8 with 128B loads, 1 vector exp, 0 SLM, 0 barriers) -------------------------------------
class CsaMergeEsimdK;
sycl::event merge(sycl::queue &q, const CsaShape &s, const CsaTp &tp, bool comp, int rows, const CsaWeights &w, const CsaSel *sel, const SegW &sw,
                  const CsaScratch &sc) {
  const int hq = tp.hq(s), hgn = hq / kG;
  const float *part = sc.part, *rope = w.rope, *sinks = w.sinks + static_cast<size_t>(tp.card) * hq;
  const int32_t *nsel_p = comp ? sel->n : nullptr, *rec = sw.rec, *tpos = sw.tree_pos;
  const uint64_t *tmask = sw.tree_mask;
  const int rstride = sw.stride, seg_rows = sw.seg_rows;
  const bool tree_mode = (tmask != nullptr) || sw.reuse_kv;
  const bool shared_sel = sw.shared_sel;
  bf16 *ol = sc.ol;
  return q.parallel_for<CsaMergeEsimdK>(
      sycl::nd_range<3>({static_cast<size_t>(rows), static_cast<size_t>(hq), static_cast<size_t>(kMergeWgs * kMergeItems)}, {1, 1, kMergeItems}),
      [=](sycl::nd_item<3> it) SYCL_ESIMD_KERNEL {
        const int r = static_cast<int>(it.get_group(0)), h = static_cast<int>(it.get_group(1));
        const int d0 = static_cast<int>(it.get_global_id(2)) * 32;
        const SegRow srw = seg_row(rec, rstride, seg_rows, r);
        int p = srw.pos;
        int nt = 0;
        if (!tree_mode) {
          const int ntok = (p + 1 < kCsaWin ? p + 1 : kCsaWin) + (comp ? nsel_p[r] : 0);
          nt = (ntok + kTile - 1) / kTile;
        } else {
          const int p0 = srw.pos - srw.j;
          if (tmask) {
            const int dep = popcount64_esimd(tmask[r]) - 1;
            p = tpos ? tpos[r] : (p0 + (dep > 0 ? dep : 0));
          }
          const int nw_hist = p0 < (kCsaWin - 1) ? p0 : (kCsaWin - 1);
          const int nh_tiles = (nw_hist + kTile - 1) / kTile;
          const int r_seg0 = r - srw.j;
          const int nsel = comp ? (shared_sel ? nsel_p[r_seg0] : nsel_p[r]) : 0;
          const int nc_tiles = (nsel + kTile - 1) / kTile;
          nt = nh_tiles + 1 + nc_tiles;
        }
        const float *pb = part + (static_cast<size_t>(r) * hgn + h / kG) * kT * kG * kPS + (h % kG) * kPS;
        const size_t ts = static_cast<size_t>(kG) * kPS;
        esimd::simd<float, 16> mv(-INFINITY), lv(0.f);
#pragma unroll
        for (int t = 0; t < kT; ++t) {
          if (t < nt) {
            const esimd::simd<float, 2> ml = esimd::block_load<float, 2>(pb + static_cast<size_t>(t) * ts + kL);
            mv[t] = ml[0];
            lv[t] = ml[1];
          }
        }
        mv[kT] = sinks[h];
        lv[kT] = 1.f;
        const float M = esimd::hmax<float>(mv);
        esimd::simd<float, 16> we = esimd::exp(mv - M);
        const esimd::simd<int32_t, 16> ti(0, 1);
        we.merge(esimd::simd<float, 16>(0.f), (ti >= nt) & (ti != kT));
        const float L = esimd::reduce<float>(lv * we, std::plus<>());
        esimd::simd<float, 32> acc(0.f);
#pragma unroll
        for (int t = 0; t < kT; ++t) {
          if (t < nt) acc += esimd::block_load<float, 32>(pb + static_cast<size_t>(t) * ts + d0) * static_cast<float>(we[t]);
        }
        acc = esimd::div_ieee(acc, esimd::simd<float, 32>(L));
        if (d0 >= kRot0) {
          const float *cs = rope + static_cast<size_t>(p) * kRope + (d0 - kRot0) / 2;
          const esimd::simd<float, 16> rc = esimd::block_load<float, 16>(cs);
          const esimd::simd<float, 16> rs = esimd::block_load<float, 16>(cs + kCsaRot / 2);
          const esimd::simd<float, 16> x0 = acc.template select<16, 2>(0), x1 = acc.template select<16, 2>(1);
          acc.template select<16, 2>(0) = x0 * rc + x1 * rs;
          acc.template select<16, 2>(1) = x1 * rc - x0 * rs;
        }
        esimd::block_store<bf16, 32>(ol + (static_cast<size_t>(r) * hq + h) * kL + d0, esimd::simd<bf16, 32>(acc));
      });
}

void check_common(const CsaShape &s, const CsaTp &tp, int layer, int rows, const CsaWeights &w, const CsaWin &win, const CsaStep &step,
                  const CsaScratch &sc, const char *who) {
  const std::string n(who);
  if (layer < 0 || layer >= static_cast<int>(s.layers.size())) throw std::invalid_argument(n + ": layer out of range");
  if (tp.cards < 1 || tp.card < 0 || tp.card >= tp.cards || s.heads % tp.cards || tp.hq(s) % kG || s.q_rank % kPrepItems || s.hidden % 64)
    throw std::invalid_argument(n + ": heads must split over the cards in groups of 8, q_rank % 128 == 0, hidden % 64 == 0");
  if (rows < 1 || rows > tp.rows_cap || tp.rows_cap > kCsaMaxRows) throw std::invalid_argument(n + ": rows 1..rows_cap (<= 64)");
  if (!seg_rows_ok(rows, step.seg_rows, step.stride) || (step.seg_rows != 0 && step.stride < kSegRec))
    throw std::invalid_argument(n + ": segments need records (stride >= kSegRec)");
  if (step.pos_bound < rows || step.pos_bound > w.rope_positions || !w.rope)
    throw std::invalid_argument(n + ": pos_bound must lie in [rows, the rope table's positions]");
  const bool win_ok = win.fmt == CsaKvFmt::bf16 ? (win.rows != nullptr) : (win.qdata != nullptr && win.qscale != nullptr);
  const bool has_step_buf = win.fmt == CsaKvFmt::bf16 ? (win.step_rows != nullptr) : (win.step_qdata != nullptr && win.step_qscale != nullptr);
  if (!w.q_norm || !w.kv_norm || !win_ok || !sc.ya || !sc.qr) throw std::invalid_argument(n + ": norm weights, window or scratch missing");
  const int ring_rows = win.ring_rows > 0 ? win.ring_rows : kCsaRing;
  const int max_seg = seg_size(rows, step.seg_rows);
  if (!(step.tree_mask && has_step_buf) && ring_rows < kCsaWin + max_seg)
    throw std::invalid_argument(n + ": win.ring_rows must be >= 128 + segment rows (set kCsaRing64 = 192 or win.step_rows for R > 32)");
}

}  // namespace

size_t csa_part_floats(const CsaShape &s, const CsaTp &tp, int rows) { return static_cast<size_t>(rows) * (tp.hq(s) / kG) * kT * kG * kPS; }
size_t csa_win_elems() { return static_cast<size_t>(kCsaRing) * kL; }
size_t csa_page_lat_elems() { return static_cast<size_t>(kCsaPage) * kL; }
size_t csa_page_ik_elems() { return static_cast<size_t>(kCsaPage) * kCsaIdxDim; }

std::vector<float> csa_rope_table(const CsaRope &r, int positions) {
  std::vector<float> t(static_cast<size_t>(positions) * kRope);
  for (int p = 0; p < positions; ++p) csa_rope_cs(r, p, &t[static_cast<size_t>(p) * kRope], &t[static_cast<size_t>(p) * kRope + kCsaRot / 2]);
  return t;
}

CsaEvents csa_prep(sycl::queue &q, const CsaShape &s, const CsaTp &tp, int layer, int rows, const csa_bf16 *x, const CsaWeights &w,
                   const CsaWin &win, const CsaStep &step, const CsaScratch &sc) {
  check_common(s, tp, layer, rows, w, win, step, sc, "csa_prep");
  CsaEvents e;
  e.a = csa_proj_a(q, s, rows, x, w, sc);
  e.prep = prep(q, s, rows, w, win, SegW{step.pos, step.stride, step.seg_rows, step.tree_mask, step.tree_pos, step.shared_sel, step.reuse_kv}, sc);
  return e;
}

CsaEvents csa_decode(sycl::queue &q, const CsaShape &s, const CsaTp &tp, int layer, int rows, const CsaWeights &w, const CsaWin &win,
                     const CsaKv *kv, const CsaSel *sel, const CsaStep &step, const CsaScratch &sc, const PairWire *wire, int wire_parity,
                     csa_bf16 *out) {
  check_common(s, tp, layer, rows, w, win, step, sc, "csa_decode");
  const CsaLayer &L = s.layers[layer];
  const bool comp = L.ratio > 0;
  if (!w.sinks) throw std::invalid_argument("csa_decode: sinks missing");
  if (comp) {
    const bool lat_ok = kv && (kv->fmt == CsaKvFmt::bf16 ? (kv->lat != nullptr) : (kv->lat_q != nullptr && kv->lat_s != nullptr));
    if (!lat_ok || !kv->pages || !sel || !sel->ids || !sel->n || s.top_k > kCsaMaxKeys - kCsaWin)
      throw std::invalid_argument("csa_decode: a compressed layer needs the CsaKv and CsaSel of its sources (top_k <= 512)");
  }
  if ((tp.cards > 1) != (wire != nullptr)) throw std::invalid_argument("csa_decode: a wire is needed exactly with more than one card");
  if (!sc.yq || !sc.part || !sc.ol) throw std::invalid_argument("csa_decode: missing scratch buffers");
  const SegW sw{step.pos, step.stride, step.seg_rows, step.tree_mask, step.tree_pos, step.shared_sel, step.reuse_kv};
  int tiles = 0;
  if (step.tree_mask != nullptr || step.reuse_kv) {
    const int nh_bound = std::min(kCsaWin - 1, std::max(0, step.pos_bound - 1));
    const int nh_tiles = (nh_bound + kTile - 1) / kTile;
    const int nc_bound = comp ? std::min(s.top_k, step.pos_bound / L.ratio) : 0;
    const int nc_tiles = (nc_bound + kTile - 1) / kTile;
    tiles = nh_tiles + 1 + nc_tiles;
  } else {
    const int keys = std::min(kCsaWin, step.pos_bound) + (comp ? std::min(s.top_k, step.pos_bound / L.ratio) : 0);
    tiles = (keys + kTile - 1) / kTile;
  }
  CsaEvents e;
  e.qb = csa_proj_q(q, s, tp, rows, w, sc);
  e.attn = attn(q, s, tp, comp, rows, tiles, w, win, kv, sel, sw, sc);
  e.merge = merge(q, s, tp, comp, rows, w, sel, sw, sc);
  const CsaProjOut po = csa_proj_out(q, s, tp, rows, w, sc, wire, wire_parity, out);
  e.oa = po.oa;
  e.ob = po.ob;
  e.reduce = po.reduce;
  return e;
}

}  // namespace xenithium::kernels
