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
constexpr int kPrepItems = 128;             // prep work-group: kv dims 4i .. 4i + 3 per item
constexpr int kAttnItems = kL / 16;         // attention work-group: one item per 16 dims
constexpr float kScale = 0.044194173824159216f;  // 1 / sqrt(512)
static_assert(kCsaMaxKeys % kCsaTile == 0 && kPrepItems * 4 == kL, "csa tile / prep geometry");

struct SegW {
  const int32_t *rec = nullptr;
  int stride = 0, seg_rows = 0;
};

// ---- prep: q norm -> qr, kv norm + rope -> the window row (SIMT; one work-group of 128 items per (row, unit)) ---------
class CsaPrepK;
sycl::event prep(sycl::queue &q, const CsaShape &s, int rows, const CsaWeights &w, const CsaWin &win, const SegW &sw, const CsaScratch &sc) {
  const float *ya = sc.ya, *qn = w.q_norm, *kvn = w.kv_norm, *rope = w.rope;
  bf16 *qr = sc.qr, *ring = win.rows;
  const int32_t *rec = sw.rec;
  const int QR = s.q_rank, a_n = QR + kL, rstride = sw.stride, seg_rows = sw.seg_rows;
  const float eps = s.eps;
  return q.parallel_for<CsaPrepK>(sycl::nd_range<2>({static_cast<size_t>(rows), 2 * kPrepItems}, {1, kPrepItems}), [=](sycl::nd_item<2> it) {
    const int r = static_cast<int>(it.get_group(0)), u = static_cast<int>(it.get_group(1)), i = static_cast<int>(it.get_local_id(1));
    const auto g = it.get_group();
    const float *y = ya + static_cast<size_t>(r) * a_n;
    if (u == 0) {
      const int per = QR / kPrepItems;
      float ss = 0.f;
      for (int j = 0; j < per; ++j) {
        const float v = y[i + j * kPrepItems];
        ss += v * v;
      }
      ss = sycl::reduce_over_group(g, ss, sycl::plus<float>());
      const float inv = sycl::rsqrt(ss / QR + eps);
      for (int j = 0; j < per; ++j) {
        const int d = i + j * kPrepItems;
        qr[static_cast<size_t>(r) * QR + d] = bf16(y[d] * inv * qn[d]);
      }
      return;
    }
    const SegRow srw = seg_row(rec, rstride, seg_rows, r);
    const int p = srw.pos;
    float v[4], ss = 0.f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      v[j] = y[QR + 4 * i + j];
      ss += v[j] * v[j];
    }
    ss = sycl::reduce_over_group(g, ss, sycl::plus<float>());
    const float inv = sycl::rsqrt(ss / kL + eps);
#pragma unroll
    for (int j = 0; j < 4; ++j) v[j] = v[j] * inv * kvn[4 * i + j];
    if (4 * i >= kRot0) {
      const float *cs = rope + static_cast<size_t>(p) * kRope;
      const int m = (4 * i - kRot0) / 2;
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        const float c = cs[m + j], sn = cs[kCsaRot / 2 + m + j], x0 = v[2 * j], x1 = v[2 * j + 1];
        v[2 * j] = x0 * c - x1 * sn;
        v[2 * j + 1] = x0 * sn + x1 * c;
      }
    }
    bf16 *dst = ring + (static_cast<size_t>(srw.slot) * kCsaRing + p % kCsaRing) * kL + 4 * i;
#pragma unroll
    for (int j = 0; j < 4; ++j) dst[j] = bf16(v[j]);
  });
}

// ---- attention: one work-group per (row, HGN_WG groups of 8 q heads, 64-key tile of the row's list) -------------------
// The row's keys: its window positions (oldest first), then its selected compressed rows. 32 items x 16 dims: each key
// value is read once per work-group and serves as key (scores) and value (P V) across all HGN_WG head groups.
// HGN_WG=2 (TP4/TP2 multi-row) halves KV DRAM reads, page-table lookups, VNNI transposes, and barriers with identical
// bits to HGN_WG=1; HGN_WG=1 double-buffers kSpOff to remove 3 barriers per tile.
// A key's address in SLM: >= 0 = a window ring row, < 0 = -1 - a compressed row of the page pool.
template <int HGN_WG>
class CsaAttnK;
template <int HGN_WG>
sycl::event attn_launch(sycl::queue &q, const CsaShape &s, const CsaTp &tp, bool comp, int rows, int tiles, const CsaWeights &w, const CsaWin &win,
                        const CsaKv *kv, const CsaSel *sel, const SegW &sw, const CsaScratch &sc) {
  static_assert(HGN_WG == 1 || HGN_WG == 2, "csa attn_launch: HGN_WG = 1 or 2");
  constexpr int kI = kAttnItems;
  constexpr int kSpBuf = kI * kG * 16;  // 4096 floats (16 KB) per score-partial buffer
  constexpr int kTokOff = 0;
  constexpr int kSpOff = kTokOff + kTile;
  constexpr int kScOff = kSpOff + 2 * kSpBuf;  // HGN_WG=1: 2 ping-pong buffers; HGN_WG=2: 1 buffer per head group
  constexpr int kPvOff = kScOff + HGN_WG * kG * kTile;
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
        if (i < kTile / 4) {  // 4 slots (16 bytes) per item: the SLM block store's default alignment
          esimd::simd<int32_t, 4> sl;
          const int32_t *pages = comp ? pages0 + static_cast<size_t>(srw.slot) * slot_pages : nullptr;
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            int t = i * 4 + j;
            t = t0 + (t < nt ? t : nt - 1);  // dead slots repeat the last key
            if (t < nw) {
              sl[j] = srw.slot * kCsaRing + (p - nw + 1 + t) % kCsaRing;
            } else {
              const int id = ids[static_cast<size_t>(r) * top_k + (t - nw)];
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
        esimd::simd<bf16, kG * 16> qa[HGN_WG];  // [HGN_WG][8 heads][this item's 16 dims]
#pragma unroll
        for (int g = 0; g < HGN_WG; ++g) {
#pragma unroll
          for (int hh = 0; hh < kG; ++hh) {
            esimd::simd<float, 16> qv = esimd::block_load<float, 16>(yq + (static_cast<size_t>(r) * hq + (hg0 + g) * kG + hh) * kL + i * 16);
            if (do_rot) {
              const esimd::simd<float, 8> x0 = qv.template select<8, 2>(0), x1 = qv.template select<8, 2>(1);
              qv.template select<8, 2>(0) = x0 * rc - x1 * rs;
              qv.template select<8, 2>(1) = x0 * rs + x1 * rc;
            }
            qa[g].template select<16, 1>(hh * 16) = qv;
          }
        }

        constexpr int kSubs = kTile / 16;
        esimd::simd<bf16, 256> lt[kSubs];  // [16 keys][this item's 16 dims] per sub-tile
        if (t0 >= nw) {
          // Pure compressed-latent tile (all tiles >= 2 at full window): branchless load pipeline.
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
          // Pure window-ring tile (tiles 0..1 at full window): branchless load pipeline.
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

        // ---- scores ----
#pragma unroll
        for (int sub = 0; sub < kSubs; ++sub) {
          if (sub * 16 < nt) {
            esimd::simd<uint32_t, 128> bd;
            {
              esimd::simd<uint32_t, 128> kd = lt[sub].template bit_cast_view<uint32_t>();
#pragma unroll
              for (int pp = 0; pp < 8; ++pp) bd.template select<16, 1>(pp * 16) = kd.template select<16, 8>(pp);
            }
            const esimd::simd<bf16, 256> bk = bd.template bit_cast_view<bf16>();
            if constexpr (HGN_WG == 1) {
              const int sp_base = kSpOff + (sub & 1) * kSpBuf;
              esimd::simd<float, 128> c8(0.f);
              c8 = xmx::dpas<8, 8, float, float, bf16, bf16>(c8, bk, qa[0]);
              esimd::slm_block_store<float, 128>(so(sp_base + i * 128), c8);
              esimd::barrier();
              esimd::simd<float, 4> acc(0.f);
#pragma unroll
              for (int dg = 0; dg < kI; ++dg) acc += esimd::slm_block_load<float, 4>(so(sp_base + dg * 128 + i * 4));
              esimd::slm_block_store<float, 4>(so(kScOff + (i / 4) * kTile + sub * 16 + (i % 4) * 4), acc * kScale);
            } else {
#pragma unroll
              for (int g = 0; g < HGN_WG; ++g) {
                esimd::simd<float, 128> c8(0.f);
                c8 = xmx::dpas<8, 8, float, float, bf16, bf16>(c8, bk, qa[g]);
                esimd::slm_block_store<float, 128>(so(kSpOff + g * kSpBuf + i * 128), c8);
              }
              esimd::barrier();
#pragma unroll
              for (int g = 0; g < HGN_WG; ++g) {
                esimd::simd<float, 4> acc(0.f);
#pragma unroll
                for (int dg = 0; dg < kI; ++dg) acc += esimd::slm_block_load<float, 4>(so(kSpOff + g * kSpBuf + dg * 128 + i * 4));
                esimd::slm_block_store<float, 4>(so(kScOff + (g * kG + i / 4) * kTile + sub * 16 + (i % 4) * 4), acc * kScale);
              }
              esimd::barrier();
            }
          }
        }
        if constexpr (HGN_WG == 1) esimd::barrier();

        // ---- softmax per head over the tile (HGN_WG * 8 heads in parallel) ----
        float Mh = 0.f, Lh = 0.f;
        if (i < HGN_WG * kG) {
          esimd::simd<float, kTile> sv = esimd::slm_block_load<float, kTile>(so(kScOff + i * kTile));
          const esimd::simd<int32_t, kTile> ti(0, 1);
          sv.merge(esimd::simd<float, kTile>(-INFINITY), ti >= nt);
          Mh = esimd::hmax<float>(sv);
          esimd::simd<float, kTile> pe = esimd::exp(sv - Mh);
          pe.merge(esimd::simd<float, kTile>(0.f), ti >= nt);
          Lh = esimd::reduce<float>(pe, std::plus<>());
          esimd::slm_block_store<float, kTile>(so(kPvOff + i * kTile), pe);
        }
        esimd::barrier();

        // ---- P V ----
        esimd::simd<float, 128> o8[HGN_WG];
#pragma unroll
        for (int g = 0; g < HGN_WG; ++g) o8[g] = 0.f;
#pragma unroll
        for (int sub = 0; sub < kSubs; ++sub) {
          if (sub * 16 < nt) {
            esimd::simd<bf16, 256> bv;  // B = 16 keys x 16 dims, VNNI over key pairs
#pragma unroll
            for (int qq = 0; qq < 8; ++qq) {
              bv.template select<16, 2>(qq * 32) = lt[sub].template select<16, 1>(2 * qq * 16);
              bv.template select<16, 2>(qq * 32 + 1) = lt[sub].template select<16, 1>((2 * qq + 1) * 16);
            }
#pragma unroll
            for (int g = 0; g < HGN_WG; ++g) {
              esimd::simd<float, 128> pw;
#pragma unroll
              for (int hh = 0; hh < kG; ++hh)
                pw.template select<16, 1>(hh * 16) = esimd::slm_block_load<float, 16>(so(kPvOff + (g * kG + hh) * kTile + sub * 16));
              const esimd::simd<bf16, 128> ph = pw;
              const esimd::simd<bf16, 128> pl = pw - esimd::simd<float, 128>(ph);
              o8[g] = xmx::dpas<8, 8, float, float, bf16, bf16>(o8[g], bv, ph);
              o8[g] = xmx::dpas<8, 8, float, float, bf16, bf16>(o8[g], bv, pl);
            }
          }
        }
#pragma unroll
        for (int g = 0; g < HGN_WG; ++g) {
          float *pb = part + ((static_cast<size_t>(r) * hgn + hg0 + g) * kT + tile) * kG * kPS;
#pragma unroll
          for (int hh = 0; hh < kG; ++hh) esimd::block_store<float, 16>(pb + hh * kPS + i * 16, o8[g].template select<16, 1>(hh * 16));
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

// ---- merge: LSE over the tiles and the sink, the inverse rope -> ol (SIMT, one work-group of 256 items per (row, head);
// item i takes dims 2i, 2i + 1: one rotary pair) ------------------------------------------------------------------------
class CsaMergeK;
sycl::event merge(sycl::queue &q, const CsaShape &s, const CsaTp &tp, bool comp, int rows, const CsaWeights &w, const CsaSel *sel, const SegW &sw,
                  const CsaScratch &sc) {
  const int hq = tp.hq(s), hgn = hq / kG;
  const float *part = sc.part, *rope = w.rope, *sinks = w.sinks + static_cast<size_t>(tp.card) * hq;
  const int32_t *nsel_p = comp ? sel->n : nullptr, *rec = sw.rec;
  const int rstride = sw.stride, seg_rows = sw.seg_rows;
  bf16 *ol = sc.ol;
  return q.parallel_for<CsaMergeK>(sycl::nd_range<2>({static_cast<size_t>(rows), static_cast<size_t>(hq) * kL / 2}, {1, kL / 2}),
                                   [=](sycl::nd_item<2> it) {
    const int r = static_cast<int>(it.get_group(0)), h = static_cast<int>(it.get_group(1)), d = 2 * static_cast<int>(it.get_local_id(1));
    const int p = seg_row(rec, rstride, seg_rows, r).pos;
    const int ntok = (p + 1 < kCsaWin ? p + 1 : kCsaWin) + (comp ? nsel_p[r] : 0);
    const int nt = (ntok + kTile - 1) / kTile;
    const float *pb = part + (static_cast<size_t>(r) * hgn + h / kG) * kT * kG * kPS + (h % kG) * kPS;
    const size_t ts = static_cast<size_t>(kG) * kPS;
    const float sink = sinks[h];
    float M = sink;
    for (int t = 0; t < nt; ++t) M = sycl::fmax(M, pb[t * ts + kL]);
    float L = sycl::exp(sink - M), O0 = 0.f, O1 = 0.f;
    for (int t = 0; t < nt; ++t) {
      const float e = sycl::exp(pb[t * ts + kL] - M);
      L += pb[t * ts + kL + 1] * e;
      O0 += pb[t * ts + d] * e;
      O1 += pb[t * ts + d + 1] * e;
    }
    float o0 = O0 / L, o1 = O1 / L;
    if (d >= kRot0) {
      const float *cs = rope + static_cast<size_t>(p) * kRope + (d - kRot0) / 2;
      const float c = cs[0], sn = cs[kCsaRot / 2], x0 = o0, x1 = o1;
      o0 = x0 * c + x1 * sn;
      o1 = x1 * c - x0 * sn;
    }
    bf16 *dst = ol + (static_cast<size_t>(r) * hq + h) * kL + d;
    dst[0] = bf16(o0);
    dst[1] = bf16(o1);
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
