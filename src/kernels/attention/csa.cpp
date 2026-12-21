// Xenithium · DeepSeek-V4.1 CSA decode (see csa.hpp for the semantics and the states).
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
constexpr int kT = kCsaMaxKeys / kCsaTile;  // tiles of a row at most (10)
constexpr int kPS = kL + 16;                // a partial row: o[512] | max, sum (16-float aligned)
constexpr int kRot0 = kL - kCsaRot;         // 448: the first rotary dim
constexpr int kRope = kCsaRot;              // floats per rope table row: cos[32] | sin[32]
constexpr int kPrepItems = 128;             // q_rank alignment unit (chunks of 128 floats = 512B)
constexpr int kPrepWg = 16;                 // ESIMD prep work-group: 12 Q threads + 4 KV threads
constexpr int kAttnItems = kL / 32;         // attention work-group: 16 threads x 32 dims (64B KV loads)
constexpr int kMergeWgs = 4;                // merge: 4 WGs x 4 threads x 32 dims = 512 dims per (row, head)
constexpr int kMergeItems = 4;
constexpr float kScale = 0.044194173824159216f;  // 1 / sqrt(512)
static_assert(kCsaMaxKeys % kCsaTile == 0 && kPrepItems * 4 == kL && kMergeWgs * kMergeItems * 32 == kL,
              "csa tile / prep / merge geometry");

struct SegW {
  const int32_t *rec = nullptr;
  int stride = 0, seg_rows = 0;
};

// ---- prep: q norm -> qr, kv norm + rope -> the window row (ESIMD; 16 threads/row, 512B 1-pass loads, 1 barrier) --------
class CsaPrepEsimdK;
sycl::event prep(sycl::queue &q, const CsaShape &s, int rows, const CsaWeights &w, const CsaWin &win, const SegW &sw, const CsaScratch &sc) {
  const float *ya = sc.ya, *qn = w.q_norm, *kvn = w.kv_norm, *rope = w.rope;
  bf16 *qr = sc.qr, *ring = win.rows;
  const int32_t *rec = sw.rec;
  const int QR = s.q_rank, a_n = QR + kL, rstride = sw.stride, seg_rows = sw.seg_rows;
  const float eps = s.eps;
  return q.parallel_for<CsaPrepEsimdK>(sycl::nd_range<2>({static_cast<size_t>(rows), kPrepWg}, {1, kPrepWg}),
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
    const int p = srw.pos;
    if (kt == 3) {  // dims 384..511: upper half holds rotary dims 448..511 (32 pairs)
      const float *cs = rope + static_cast<size_t>(p) * kRope;
      const esimd::simd<float, 32> rc = esimd::block_load<float, 32>(cs);
      const esimd::simd<float, 32> rs = esimd::block_load<float, 32>(cs + kCsaRot / 2);
      const esimd::simd<float, 32> x0 = v.template select<32, 2>(64);
      const esimd::simd<float, 32> x1 = v.template select<32, 2>(65);
      v.template select<32, 2>(64) = x0 * rc - x1 * rs;
      v.template select<32, 2>(65) = x0 * rs + x1 * rc;
    }
    bf16 *dst = ring + (static_cast<size_t>(srw.slot) * kCsaRing + p % kCsaRing) * kL + d0;
    esimd::block_store<bf16, kPrepItems>(dst, esimd::simd<bf16, kPrepItems>(v));
  });
}

// ---- attention: one work-group per (row, HGN_WG groups of 8 q heads, 64-key tile of the row's list) -------------------
// 16 ESIMD threads x 32 dims (64-byte full cache-line KV loads, 128-byte yq/part transfers).
// Eliminates the token-address SLM pass + barrier and the intermediate score SLM pass: HGN_WG=1 reduces all 4 sub-tiles
// and fuses softmax directly into kPvOff in 2 barriers total (34 KB SLM); HGN_WG=2 processes 2 sub-tiles at a time across
// both head groups in 4 barriers total (2 when nt <= 32, 36 KB SLM) with bit-identical results to HGN_WG=1.
template <int HGN_WG>
class CsaAttnK;
template <int HGN_WG>
sycl::event attn_launch(sycl::queue &q, const CsaShape &s, const CsaTp &tp, bool comp, int rows, int tiles, const CsaWeights &w, const CsaWin &win,
                        const CsaKv *kv, const CsaSel *sel, const SegW &sw, const CsaScratch &sc) {
  static_assert(HGN_WG == 1 || HGN_WG == 2, "csa attn_launch: HGN_WG = 1 or 2");
  constexpr int kI = kAttnItems;         // 16 threads
  constexpr int kSubs = kTile / 16;      // 4 sub-tiles of 16 keys
  constexpr int kSpBuf = kI * kG * 16;   // 2048 floats (8 KB) per score-partial buffer
  constexpr int kSpOff = 0;
  constexpr int kPvOff = 4 * kSpBuf;     // HGN_WG=1: 4 sub-tiles; HGN_WG=2: 2 head groups x 2 sub-tiles (32 KB)
  constexpr int kSlm = (kPvOff + HGN_WG * kG * kTile) * 4;
  const int hq = tp.hq(s), hgn = hq / kG, hgn_wgs = hgn / HGN_WG, top_k = s.top_k;
  const bf16 *ring = win.rows, *lat = comp ? kv->lat : nullptr;
  const int32_t *pages0 = comp ? kv->pages : nullptr, *ids = comp ? sel->ids : nullptr, *nsel_p = comp ? sel->n : nullptr;
  const int32_t *rec = sw.rec;
  const int slot_pages = comp ? kv->slot_pages : 0, rstride = sw.stride, seg_rows = sw.seg_rows;
  const float *yq = sc.yq, *rope = w.rope;
  float *part = sc.part;
  return q.parallel_for<CsaAttnK<HGN_WG>>(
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
        const int32_t *pages = comp ? pages0 + static_cast<size_t>(srw.slot) * slot_pages : nullptr;
        const int32_t *id_row = comp ? ids + static_cast<size_t>(r) * top_k : nullptr;
        const int rbase = srw.slot * kCsaRing;
        const int w0 = p - nw + 1;

        auto load_sub = [&](int sub) SYCL_ESIMD_FUNCTION {
          esimd::simd<bf16, 512> lt;
          const int s0 = sub * 16;
          if (pure_comp) {
#pragma unroll
            for (int tl = 0; tl < 16; ++tl) {
              const int tc = s0 + tl < nt ? s0 + tl : nt - 1;
              const int id = id_row[t0 + tc - nw];
              const int pr = pages[id / kCsaPage] * kCsaPage + id % kCsaPage;
              lt.template select<32, 1>(tl * 32) = esimd::block_load<bf16, 32>(lat + static_cast<size_t>(pr) * kL + i * 32);
            }
          } else if (pure_ring) {
#pragma unroll
            for (int tl = 0; tl < 16; ++tl) {
              const int tc = s0 + tl < nt ? s0 + tl : nt - 1;
              const int rr = rbase + (w0 + t0 + tc) % kCsaRing;
              lt.template select<32, 1>(tl * 32) = esimd::block_load<bf16, 32>(ring + static_cast<size_t>(rr) * kL + i * 32);
            }
          } else {
#pragma unroll
            for (int tl = 0; tl < 16; ++tl) {
              const int tc = s0 + tl < nt ? s0 + tl : nt - 1;
              const int t = t0 + tc;
              const bf16 *src;
              if (t < nw) {
                src = ring + static_cast<size_t>(rbase + (w0 + t) % kCsaRing) * kL;
              } else {
                const int id = id_row[t - nw];
                src = lat + static_cast<size_t>(pages[id / kCsaPage] * kCsaPage + id % kCsaPage) * kL;
              }
              lt.template select<32, 1>(tl * 32) = esimd::block_load<bf16, 32>(src + i * 32);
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

sycl::event attn(sycl::queue &q, const CsaShape &s, const CsaTp &tp, bool comp, int rows, int tiles, const CsaWeights &w, const CsaWin &win,
                 const CsaKv *kv, const CsaSel *sel, const SegW &sw, const CsaScratch &sc) {
  const int hgn = tp.hq(s) / kG;
  // Fuse 2 head groups per WG on TP4/TP2/TP1 whenever the fused grid still fills all 32 B70 Xe cores (>= 32 WGs),
  // halving KV DRAM reads and transposes while keeping R=1 occupancy unchanged and bits identical.
  if (hgn % 2 == 0 && static_cast<long>(rows) * (hgn / 2) * tiles >= 32)
    return attn_launch<2>(q, s, tp, comp, rows, tiles, w, win, kv, sel, sw, sc);
  return attn_launch<1>(q, s, tp, comp, rows, tiles, w, win, kv, sel, sw, sc);
}

// ---- merge: LSE over the tiles and the sink, inverse rope -> ol (ESIMD; 4 WGs x 4 threads x 32 dims per (row, head),
// fills all 32 Xe cores at R=1 TP8 with 128B loads, 1 vector exp, 0 SLM, 0 barriers) -------------------------------------
class CsaMergeEsimdK;
sycl::event merge(sycl::queue &q, const CsaShape &s, const CsaTp &tp, bool comp, int rows, const CsaWeights &w, const CsaSel *sel, const SegW &sw,
                  const CsaScratch &sc) {
  const int hq = tp.hq(s), hgn = hq / kG;
  const float *part = sc.part, *rope = w.rope, *sinks = w.sinks + static_cast<size_t>(tp.card) * hq;
  const int32_t *nsel_p = comp ? sel->n : nullptr, *rec = sw.rec;
  const int rstride = sw.stride, seg_rows = sw.seg_rows;
  bf16 *ol = sc.ol;
  return q.parallel_for<CsaMergeEsimdK>(
      sycl::nd_range<3>({static_cast<size_t>(rows), static_cast<size_t>(hq), static_cast<size_t>(kMergeWgs * kMergeItems)}, {1, 1, kMergeItems}),
      [=](sycl::nd_item<3> it) SYCL_ESIMD_KERNEL {
        const int r = static_cast<int>(it.get_group(0)), h = static_cast<int>(it.get_group(1));
        const int d0 = static_cast<int>(it.get_global_id(2)) * 32;
        const int p = seg_row(rec, rstride, seg_rows, r).pos;
        const int ntok = (p + 1 < kCsaWin ? p + 1 : kCsaWin) + (comp ? nsel_p[r] : 0);
        const int nt = (ntok + kTile - 1) / kTile;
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
  if (rows < 1 || rows > tp.rows_cap || tp.rows_cap > kStepRows32) throw std::invalid_argument(n + ": rows 1..rows_cap (<= 32)");
  if (!seg_rows_ok(rows, step.seg_rows, step.stride) || (step.seg_rows != 0 && step.stride < kSegRec))
    throw std::invalid_argument(n + ": segments need records (stride >= kSegRec)");
  if (step.pos_bound < rows || step.pos_bound > w.rope_positions || !w.rope)
    throw std::invalid_argument(n + ": pos_bound must lie in [rows, the rope table's positions]");
  if (!w.q_norm || !w.kv_norm || !win.rows || !sc.ya || !sc.qr) throw std::invalid_argument(n + ": norm weights, window or scratch missing");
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
  e.prep = prep(q, s, rows, w, win, SegW{step.pos, step.stride, step.seg_rows}, sc);
  return e;
}

CsaEvents csa_decode(sycl::queue &q, const CsaShape &s, const CsaTp &tp, int layer, int rows, const CsaWeights &w, const CsaWin &win,
                     const CsaKv *kv, const CsaSel *sel, const CsaStep &step, const CsaScratch &sc, const PairWire *wire, int wire_parity,
                     csa_bf16 *out) {
  check_common(s, tp, layer, rows, w, win, step, sc, "csa_decode");
  const CsaLayer &L = s.layers[layer];
  const bool comp = L.ratio > 0;
  if (!w.sinks) throw std::invalid_argument("csa_decode: sinks missing");
  if (comp && (!kv || !sel || !kv->lat || !kv->pages || !sel->ids || !sel->n || s.top_k > kCsaMaxKeys - kCsaWin))
    throw std::invalid_argument("csa_decode: a compressed layer needs the CsaKv and CsaSel of its sources (top_k <= 512)");
  if ((tp.cards > 1) != (wire != nullptr)) throw std::invalid_argument("csa_decode: a wire is needed exactly with more than one card");
  if (!sc.yq || !sc.part || !sc.ol) throw std::invalid_argument("csa_decode: missing scratch buffers");
  const SegW sw{step.pos, step.stride, step.seg_rows};
  const int keys = std::min(kCsaWin, step.pos_bound) + (comp ? std::min(s.top_k, step.pos_bound / L.ratio) : 0);
  const int tiles = (keys + kTile - 1) / kTile;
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
