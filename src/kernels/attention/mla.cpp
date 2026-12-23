// Xenithium · MLA + DSA decode (see mla.hpp for the semantics and the cache layout).
#include "xenithium/kernels/attention/mla.hpp"

#include <cmath>
#include <stdexcept>
#include <string>

#include <sycl/ext/intel/esimd.hpp>

#include "xenithium/kernels/attention/qsa.hpp"  // qsa_select: the exact top-512 over order keys

namespace xenithium::kernels {
namespace {

namespace esimd = sycl::ext::intel::esimd;
namespace xmx = esimd::xmx;
using bf16 = mla_bf16;

constexpr int kL = kMlaLat, kID = kMlaIdxDim, kIH = kMlaIdxHeads, kG = kMlaHeadGroup, kT = kMlaTiles, kTile = kMlaTile;
constexpr int kPS = kL + 16;      // a partial row: o[512] | max, sum (16-float aligned)
constexpr int kPrepItems = 128;   // prep work-group: one item per indexer dim
constexpr int kAttnItems = kL / 16;  // attention work-group: one item per 16 latent dims

inline float bfr(float v) { return static_cast<float>(bf16(v)); }

struct SegW {
  const int32_t *rec = nullptr;
  int stride = 0, seg_rows = 0;
};

// The token of a row's attended list at index lt: every token (<= 512 complete pools), else the selected pools' 4 tokens
// each, then the open pool's tail.
inline int sel_token(bool every, int lt, int nsel, int nblk, const int32_t *sel_row) {
  if (every) return lt;
  return lt < nsel * kMlaPool ? sel_row[lt / kMlaPool] * kMlaPool + (lt % kMlaPool) : nblk * kMlaPool + (lt - nsel * kMlaPool);
}
inline int lat_slot(const int32_t *pages, int tok) { return pages[tok / kMlaPage] * kMlaPage + tok % kMlaPage; }

// ---- prep: norms, cache writes, pooling (SIMT; one work-group of 128 items per (row, unit)) -------------------------
// Units: 0 = q norm -> qr; 1 = kv norm -> the latent row in the cache; 2 = indexer: key | gate -> kg (the ring copy
// comes later, see ring_copy), head weights, and the pool the row completes. A pool member older than the step is read
// from the ring; a member in the step is recomputed from its row's projections by the same code (the same bits as that
// row's own unit stores), so no work-group reads what another one writes in this launch.
// I8: unit 1 stores the int8 latent (mla_ref.hpp): the codes of the bf16-rounded latent and the row's fp16 scale.
template <bool I8>
class MlaPrepK;
template <bool I8>
sycl::event prep_t(sycl::queue &q, const MlaShape &s, int rows, const MlaWeights &w, const MlaCache &c, const SegW &sw, const MlaScratch &sc) {
  const float *ya = sc.ya, *yi = sc.yi, *qn = w.q_norm, *kvn = w.kv_norm, *ikw = w.ik_w, *ikb = w.ik_b, *ape = w.ape;
  bf16 *qr = sc.qr, *lat = c.lat, *kc = c.kc, *kg = sc.kg;
  int8_t *lat8 = c.lat8;
  sycl::half *lscale = c.lscale;
  const bf16 *ring = c.ring;
  float *iw = sc.iw;
  int32_t *nblk_out = sc.nblk;
  const int32_t *pages0 = c.pages, *rec = sw.rec;
  const int slot_pages = c.slot_pages, rstride = sw.stride, seg_rows = sw.seg_rows;
  const int a_n = s.a_n(), ia_n = s.ia_n(), QR = s.q_rank;
  const float eps = s.eps, ieps = s.idx_eps;
  return q.parallel_for<MlaPrepK<I8>>(sycl::nd_range<2>({static_cast<size_t>(rows), 3 * kPrepItems}, {1, kPrepItems}), [=](sycl::nd_item<2> it) {
    const int r = static_cast<int>(it.get_group(0)), u = static_cast<int>(it.get_group(1)), i = static_cast<int>(it.get_local_id(1));
    const auto g = it.get_group();
    const SegRow srw = seg_row(rec, rstride, seg_rows, r);
    const int p = srw.pos;
    const int32_t *pages = pages0 + static_cast<size_t>(srw.slot) * slot_pages;
    if (u == 0) {
      constexpr int kPer = 1536 / kPrepItems;
      const float *y = ya + static_cast<size_t>(r) * a_n;
      float v[kPer], ss = 0.f;
#pragma unroll
      for (int j = 0; j < kPer; ++j) {
        v[j] = y[i + j * kPrepItems];
        ss += v[j] * v[j];
      }
      ss = sycl::reduce_over_group(g, ss, sycl::plus<float>());
      const float inv = sycl::rsqrt(ss / QR + eps);
#pragma unroll
      for (int j = 0; j < kPer; ++j) qr[static_cast<size_t>(r) * QR + i + j * kPrepItems] = bf16(v[j] * inv * qn[i + j * kPrepItems]);
    } else if (u == 1) {
      constexpr int kPer = kL / kPrepItems;
      const float *y = ya + static_cast<size_t>(r) * a_n + QR;
      float v[kPer], ss = 0.f;
#pragma unroll
      for (int j = 0; j < kPer; ++j) {
        v[j] = y[i + j * kPrepItems];
        ss += v[j] * v[j];
      }
      ss = sycl::reduce_over_group(g, ss, sycl::plus<float>());
      const float inv = sycl::rsqrt(ss / kL + eps);
      const size_t slot = static_cast<size_t>(lat_slot(pages, p));
      if constexpr (I8) {
        float am = 0.f;
#pragma unroll
        for (int j = 0; j < kPer; ++j) {
          v[j] = bfr(v[j] * inv * kvn[i + j * kPrepItems]);
          am = sycl::fmax(am, sycl::fabs(v[j]));
        }
        am = sycl::reduce_over_group(g, am, sycl::maximum<float>());
        const sycl::half hs = static_cast<sycl::half>(am * kMlaI8Inv);
        const float sf = static_cast<float>(hs);
        const float is = sf > 0.f ? 1.f / sf : 0.f;  // a zero scale: zero codes
        if (i == 0) lscale[slot] = hs;
        int8_t *dst = lat8 + slot * kL;
#pragma unroll
        for (int j = 0; j < kPer; ++j) dst[i + j * kPrepItems] = static_cast<int8_t>(sycl::clamp(sycl::rint(v[j] * is), -127.f, 127.f));
      } else {
        bf16 *dst = lat + slot * kL;
#pragma unroll
        for (int j = 0; j < kPer; ++j) dst[i + j * kPrepItems] = bf16(v[j] * inv * kvn[i + j * kPrepItems]);
      }
    } else {
      // the indexer key of step row `row` (bf16 value), item i = dim i
      auto key_of = [&](int row) {
        const float v = yi[static_cast<size_t>(row) * ia_n + i];
        const float mean = sycl::reduce_over_group(g, v, sycl::plus<float>()) / kID;
        const float dv = v - mean;
        const float var = sycl::reduce_over_group(g, dv * dv, sycl::plus<float>()) / kID;
        return bfr(dv * sycl::rsqrt(var + ieps) * ikw[i] + ikb[i]);
      };
      auto gate_of = [&](int row) { return bfr(yi[static_cast<size_t>(row) * ia_n + kID + i]); };
      if (i == 0) nblk_out[r] = (p + 1) / kMlaPool;
      const float key = key_of(r), gate = gate_of(r);
      kg[static_cast<size_t>(r) * kMlaRingRow + i] = bf16(key);
      kg[static_cast<size_t>(r) * kMlaRingRow + kID + i] = bf16(gate);
      if (i < kIH) iw[r * kIH + i] = yi[static_cast<size_t>(r) * ia_n + 2 * kID + i] * kMlaIdxScale;
      if ((p + 1) % kMlaPool == 0) {
        const int b = p / kMlaPool, p0 = p - srw.j;
        float kv[kMlaPool], lg[kMlaPool];
#pragma unroll
        for (int m = 0; m < kMlaPool; ++m) {
          const int t = b * kMlaPool + m;
          float gv;
          if (t >= p0) {
            const int row = r - (p - t);
            kv[m] = t == p ? key : key_of(row);
            gv = t == p ? gate : gate_of(row);
          } else {
            const bf16 *rr = ring + (static_cast<size_t>(srw.slot) * kMlaRing + t % kMlaRing) * kMlaRingRow;
            kv[m] = static_cast<float>(rr[i]);
            gv = static_cast<float>(rr[kID + i]);
          }
          lg[m] = gv + ape[m * kID + i];
        }
        float mx = lg[0];
#pragma unroll
        for (int m = 1; m < kMlaPool; ++m) mx = sycl::fmax(mx, lg[m]);
        float den = 0.f, num = 0.f;
#pragma unroll
        for (int m = 0; m < kMlaPool; ++m) {
          const float e = sycl::exp(lg[m] - mx);
          den += e;
          num += e * kv[m];
        }
        kc[(static_cast<size_t>(pages[b / kMlaPagePools]) * kMlaPagePools + b % kMlaPagePools) * kID + i] = bf16(num / den);
      }
    }
  });
}
sycl::event prep(sycl::queue &q, const MlaShape &s, int rows, const MlaWeights &w, const MlaCache &c, const SegW &sw, const MlaScratch &sc) {
  return c.lat8 ? prep_t<true>(q, s, rows, w, c, sw, sc) : prep_t<false>(q, s, rows, w, c, sw, sc);
}

// The ring rows of the step: each segment's last 16 rows copy their key | gate (kg) to ring row position % 16. Runs after
// prep (whose pools read the ring rows older than the step). One work-group of 256 items per row.
void ring_copy_row(sycl::nd_item<2> it, const SegW &sw, int rows, const bf16 *kg, bf16 *ring, int r, int e) {
  const SegRow srw = seg_row(sw.rec, sw.stride, sw.seg_rows, r);
  int row0, n;
  seg_span(sw.seg_rows, rows, srw.seg, row0, n);
  if (srw.j < n - kMlaRing) return;
  ring[(static_cast<size_t>(srw.slot) * kMlaRing + srw.pos % kMlaRing) * kMlaRingRow + e] = kg[static_cast<size_t>(r) * kMlaRingRow + e];
}
class MlaRingK;
sycl::event ring_copy(sycl::queue &q, int rows, const SegW &sw, const MlaCache &c, const MlaScratch &sc) {
  const bf16 *kg = sc.kg;
  bf16 *ring = c.ring;
  return q.parallel_for<MlaRingK>(sycl::nd_range<2>({static_cast<size_t>(rows), kMlaRingRow}, {1, kMlaRingRow}), [=](sycl::nd_item<2> it) {
    ring_copy_row(it, sw, rows, kg, ring, static_cast<int>(it.get_group(0)), static_cast<int>(it.get_local_id(1)));
  });
}

// ---- score: every complete pool of the rows above 512 pools (DPAS; one work-group of 4 threads per (row, 16 pools)) ---
// Thread hb: C [8 heads hb*8 ..][16 pools] over the 8 chunks of 16 dims; A = bf16(yiq) of its 8 heads, B = the pooled keys
// (16 consecutive pools share one page). It writes relu(C[h]) iw[h] of its 8 heads to SLM; thread 0 sums the 32 heads in
// order and stores the order keys.
class MlaScoreK;
sycl::event score(sycl::queue &q, const MlaShape &s, int rows, const MlaCache &c, const SegW &sw, int blk_bound, int stride, const MlaScratch &sc) {
  const float *yiq = sc.yiq, *iw = sc.iw;
  const bf16 *kc = c.kc;
  const int32_t *pages0 = c.pages, *rec = sw.rec, *nblk = sc.nblk;
  uint32_t *out = sc.score;
  const int slot_pages = c.slot_pages, rstride = sw.stride, seg_rows = sw.seg_rows, iq_n = s.iq_n();
  const int nchunk = (blk_bound + 15) / 16;
  constexpr int kHB = kIH / 8;  // head blocks = threads per work-group
  return q.parallel_for<MlaScoreK>(sycl::nd_range<2>({static_cast<size_t>(rows), static_cast<size_t>(nchunk) * kHB}, {1, kHB}),
                                   [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
    esimd::slm_init<kIH * 16 * 4>();
    const int r = static_cast<int>(it.get_global_id(0)), b0 = static_cast<int>(it.get_group(1)) * 16, hb = static_cast<int>(it.get_local_id(1));
    const int nb = nblk[r];
    if (nb <= kMlaTopPools || b0 >= nb) return;  // the same for the whole work-group: no barrier is skipped by a part of it
    const SegRow srw = seg_row(rec, rstride, seg_rows, r);
    const int32_t *pages = pages0 + static_cast<size_t>(srw.slot) * slot_pages;
    const bf16 *kb = kc + static_cast<size_t>(pages[b0 / kMlaPagePools]) * kMlaPagePools * kID;  // b0 % 16 == 0: one page
    const float *qrow = yiq + static_cast<size_t>(r) * iq_n + static_cast<size_t>(hb) * 8 * kID;
    esimd::simd<float, 128> cc(0.f);
#pragma unroll 2
    for (int kq = 0; kq < kID / 16; ++kq) {
      esimd::simd<bf16, 256> kt;  // [16 pools][16 dims]
#pragma unroll
      for (int pp = 0; pp < 16; ++pp) kt.template select<16, 1>(pp * 16) = esimd::block_load<bf16, 16>(kb + pp * kID + kq * 16);
      esimd::simd<uint32_t, 128> bd;
      {
        esimd::simd<uint32_t, 128> kd = kt.template bit_cast_view<uint32_t>();
#pragma unroll
        for (int pp = 0; pp < 8; ++pp) bd.template select<16, 1>(pp * 16) = kd.template select<16, 8>(pp);
      }
      const esimd::simd<bf16, 256> bk = bd.template bit_cast_view<bf16>();
      esimd::simd<bf16, 128> a;
#pragma unroll
      for (int rr = 0; rr < 8; ++rr) a.template select<16, 1>(rr * 16) = esimd::block_load<float, 16>(qrow + rr * kID + kq * 16);
      cc = xmx::dpas<8, 8, float, float, bf16, bf16>(cc, bk, a);
    }
    const esimd::simd<float, 8> w = esimd::block_load<float, 8>(iw + r * kIH + hb * 8);
#pragma unroll
    for (int rr = 0; rr < 8; ++rr) {
      esimd::simd<float, 16> v = cc.template select<16, 1>(rr * 16);
      v.merge(esimd::simd<float, 16>(0.f), v < 0.f);
      v *= static_cast<float>(w[rr]);
      esimd::slm_block_store<float, 16>(static_cast<uint32_t>(((hb * 8 + rr) * 16) * 4), v);
    }
    esimd::barrier();
    if (hb != 0) return;
    esimd::simd<float, 16> acc(0.f);
#pragma unroll
    for (int h = 0; h < kIH; ++h) acc += esimd::slm_block_load<float, 16>(static_cast<uint32_t>(h * 16 * 4));
    const esimd::simd<uint32_t, 16> bits = acc.template bit_cast_view<uint32_t>();
    esimd::simd<uint32_t, 16> key = bits | 0x80000000u;
    key.merge(~bits, (bits & 0x80000000u) != 0u);
    const esimd::simd<uint32_t, 16> idx(0u, 1u);
    uint32_t *dst = out + static_cast<size_t>(r) * stride + b0;
    if (b0 + 16 <= nb) esimd::block_store<uint32_t, 16>(dst, key);
    else esimd::scatter<uint32_t, 16>(dst, idx * 4u, key, idx < static_cast<uint32_t>(nb - b0));
  });
}

// ---- attention: one work-group per (row, group of 8 q heads, 64-token tile of the row's list) ----------------------
// 32 items x 16 latent dims: each latent value is read once per work-group and serves as key (scores) and value (P V).
// Scores on DPAS: A = qabs of the 8 heads (this item's 16 dims), B = 16 tokens' rows (VNNI), partials summed over the 32
// items in SLM in item order; softmax per head over the tile; P V on DPAS with P = hi + lo (two bf16 parts); the tile's
// (o, max, sum) per head to `part`.
// NB = 8-head blocks per work-group (1 or 2): with 2, a work-group reads each latent value once for 16 heads (half the
// work-groups and half the latent reads; the part layout stays per 8-head group). NB = 1 only when the card has an odd
// number of 8-head groups.
// I8: the int8 latent. The items that write the tile's token slots to SLM also write the tokens' scales there; an item
// loads its 16 codes of a token, widens them and multiplies by the scale into the same bf16 tile (bf16(code x scale)).
template <int NB, bool I8>
class MlaAttnK;
template <int NB, bool I8>
sycl::event attn_t(sycl::queue &q, const MlaShape &s, int rows, const MlaCache &c, const SegW &sw, const MlaScratch &sc) {
  constexpr int kI = kAttnItems, kH = NB * kG, kO = NB * 4;  // heads per work-group, score outputs per item and sub-tile
  constexpr int kTokOff = 0, kTsOff = kTokOff + kTile, kSpOff = kTsOff + (I8 ? kTile : 0), kScOff = kSpOff + kI * NB * 128;
  constexpr int kPvOff = kScOff + kH * kTile, kSlm = (kPvOff + kH * kTile) * 4;
  const int hq = s.hq(), hgn = hq / kG;
  const bf16 *latp = c.lat, *qabs = sc.qabs;
  const int8_t *lat8p = c.lat8;
  const sycl::half *lscalep = c.lscale;
  const int32_t *pages0 = c.pages, *sel = sc.sel, *sel_n = sc.sel_n, *rec = sw.rec;
  const int slot_pages = c.slot_pages, rstride = sw.stride, seg_rows = sw.seg_rows;
  float *part = sc.part;
  return q.parallel_for<MlaAttnK<NB, I8>>(
      sycl::nd_range<3>({static_cast<size_t>(rows), static_cast<size_t>(hgn / NB), static_cast<size_t>(kT) * kI}, {1, 1, kI}),
      [=](sycl::nd_item<3> it) SYCL_ESIMD_KERNEL {
        esimd::slm_init<kSlm>();
        const int r = static_cast<int>(it.get_group(0)), hg0 = static_cast<int>(it.get_group(1)) * NB, tile = static_cast<int>(it.get_group(2));
        const int i = static_cast<int>(it.get_local_id(2));
        const SegRow srw = seg_row(rec, rstride, seg_rows, r);
        const int32_t *pages = pages0 + static_cast<size_t>(srw.slot) * slot_pages;
        const int p = srw.pos, nblk = (p + 1) / kMlaPool;
        const bool every = nblk <= kMlaTopPools;
        const int nsel = every ? nblk : sel_n[r];
        const int ntok = nsel * kMlaPool + (p + 1 - nblk * kMlaPool);
        const int t0 = tile * kTile;
        if (t0 >= ntok) return;
        const int nt = ntok - t0 < kTile ? ntok - t0 : kTile;
        auto so = [](int f) SYCL_ESIMD_FUNCTION { return static_cast<uint32_t>(f * 4); };
        if (i < kTile / 4) {  // 4 slots (16 bytes) per item: the SLM block store's default alignment
          esimd::simd<int32_t, 4> sl;
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            int t = i * 4 + j;
            t = t < nt ? t : nt - 1;  // dead slots repeat the last token
            sl[j] = lat_slot(pages, sel_token(every, t0 + t, nsel, nblk, sel + static_cast<size_t>(r) * kMlaTopPools));
          }
          esimd::slm_block_store<int32_t, 4>(so(kTokOff + i * 4), sl);
          if constexpr (I8) {
            const esimd::simd<int32_t, 4> slc = sl;
            esimd::simd<float, 4> ts;
#pragma unroll
            for (int j = 0; j < 4; ++j) ts[j] = static_cast<float>(lscalep[slc[j]]);
            esimd::slm_block_store<float, 4>(so(kTsOff + i * 4), ts);
          }
        }
        esimd::barrier();
        esimd::simd<bf16, NB * kG * 16> qa;  // [NB x 8 heads][this item's 16 dims]
#pragma unroll
        for (int hh = 0; hh < kH; ++hh)
          qa.template select<16, 1>(hh * 16) = esimd::block_load<bf16, 16>(qabs + (static_cast<size_t>(r) * hq + hg0 * kG + hh) * kL + i * 16);
        constexpr int kSubs = kTile / 16;
        esimd::simd<bf16, 256> lt[kSubs];  // [16 tokens][this item's 16 dims] per sub-tile
#pragma unroll
        for (int sub = 0; sub < kSubs; ++sub) {
          if (sub * 16 < nt) {
            const esimd::simd<int32_t, 16> sl = esimd::slm_block_load<int32_t, 16>(so(kTokOff + sub * 16));
            if constexpr (I8) {
              const esimd::simd<float, 16> ts = esimd::slm_block_load<float, 16>(so(kTsOff + sub * 16));
#pragma unroll
              for (int tl = 0; tl < 16; ++tl) {
                const esimd::simd<int8_t, 16> codes = esimd::block_load<int8_t, 16>(lat8p + static_cast<size_t>(sl[tl]) * kL + i * 16);
                lt[sub].template select<16, 1>(tl * 16) = esimd::simd<float, 16>(codes) * static_cast<float>(ts[tl]);
              }
            } else {
#pragma unroll
              for (int tl = 0; tl < 16; ++tl) lt[sub].template select<16, 1>(tl * 16) = esimd::block_load<bf16, 16>(latp + static_cast<size_t>(sl[tl]) * kL + i * 16);
            }
          }
        }
        // ---- scores ----
        constexpr float kmul = 1.f / 16.f;  // 1 / sqrt(256)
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
#pragma unroll
            for (int nb = 0; nb < NB; ++nb) {
              esimd::simd<float, 128> c8(0.f);
              c8 = xmx::dpas<8, 8, float, float, bf16, bf16>(c8, bk, esimd::simd<bf16, 128>(qa.template select<128, 1>(nb * 128)));
              esimd::slm_block_store<float, 128>(so(kSpOff + (i * NB + nb) * 128), c8);
            }
            esimd::barrier();
            // item i: outputs kO i .. kO i + kO - 1 of [NB x 8 heads][16 tokens], summed over the 32 dim groups in order
            esimd::simd<float, kO> acc(0.f);
#pragma unroll
            for (int dg = 0; dg < kI; ++dg) acc += esimd::slm_block_load<float, kO>(so(kSpOff + dg * NB * 128 + i * kO));
            const int o0 = i * kO;
            esimd::slm_block_store<float, kO>(so(kScOff + (o0 / 16) * kTile + sub * 16 + o0 % 16), acc * kmul);
            esimd::barrier();
          }
        }
        // ---- softmax per head over the tile ----
        float Mh = 0.f, Lh = 0.f;
        if (i < kH) {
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
        esimd::simd<float, NB * 128> o8(0.f);  // [NB x 8 heads][this item's 16 dims]
#pragma unroll
        for (int sub = 0; sub < kSubs; ++sub) {
          if (sub * 16 < nt) {
            esimd::simd<bf16, 256> bv;  // B = 16 tokens x 16 dims, VNNI over token pairs
#pragma unroll
            for (int qq = 0; qq < 8; ++qq) {
              bv.template select<16, 2>(qq * 32) = lt[sub].template select<16, 1>(2 * qq * 16);
              bv.template select<16, 2>(qq * 32 + 1) = lt[sub].template select<16, 1>((2 * qq + 1) * 16);
            }
#pragma unroll
            for (int nb = 0; nb < NB; ++nb) {
              esimd::simd<float, 128> pw;
#pragma unroll
              for (int hh = 0; hh < kG; ++hh)
                pw.template select<16, 1>(hh * 16) = esimd::slm_block_load<float, 16>(so(kPvOff + (nb * kG + hh) * kTile + sub * 16));
              const esimd::simd<bf16, 128> ph = pw;
              const esimd::simd<bf16, 128> pl = pw - esimd::simd<float, 128>(ph);
              esimd::simd<float, 128> ob = o8.template select<128, 1>(nb * 128);
              ob = xmx::dpas<8, 8, float, float, bf16, bf16>(ob, bv, ph);
              ob = xmx::dpas<8, 8, float, float, bf16, bf16>(ob, bv, pl);
              o8.template select<128, 1>(nb * 128) = ob;
            }
          }
        }
#pragma unroll
        for (int nb = 0; nb < NB; ++nb) {
          float *pb = part + ((static_cast<size_t>(r) * hgn + hg0 + nb) * kT + tile) * kG * kPS;
#pragma unroll
          for (int hh = 0; hh < kG; ++hh) esimd::block_store<float, 16>(pb + hh * kPS + i * 16, o8.template select<16, 1>(nb * 128 + hh * 16));
        }
        if (i < kH) {
          esimd::simd<float, 2> ml;
          ml[0] = Mh;
          ml[1] = Lh;
          float *pb = part + ((static_cast<size_t>(r) * hgn + hg0 + i / kG) * kT + tile) * kG * kPS;
          esimd::block_store<float, 2>(pb + (i % kG) * kPS + kL, ml);
        }
      });
}
sycl::event attn(sycl::queue &q, const MlaShape &s, int rows, const MlaCache &c, const SegW &sw, const MlaScratch &sc) {
  // 16 heads per work-group when the groups pair up (4K context on one Arc Pro B70: attn 16.5 -> 13.1 us)
  const bool i8 = c.lat8 != nullptr;
  if ((s.hq() / kG) % 2 == 0) return i8 ? attn_t<2, true>(q, s, rows, c, sw, sc) : attn_t<2, false>(q, s, rows, c, sw, sc);
  return i8 ? attn_t<1, true>(q, s, rows, c, sw, sc) : attn_t<1, false>(q, s, rows, c, sw, sc);
}

// ---- merge: LSE over the tiles -> the attended latent (SIMT, one work-group of 512 items per (row, q head)) ---------
// Work-group (row, head 0) also copies the row's ring row (ring_copy; prep finished before this launch).
class MlaMergeK;
sycl::event merge(sycl::queue &q, const MlaShape &s, int rows, const MlaCache &c, const SegW &sw, const MlaScratch &sc) {
  const int hq = s.hq(), hgn = hq / kG;
  const float *part = sc.part;
  const int32_t *sel_n = sc.sel_n;
  const bf16 *kg = sc.kg;
  bf16 *ol = sc.ol, *ring = c.ring;
  return q.parallel_for<MlaMergeK>(sycl::nd_range<2>({static_cast<size_t>(rows), static_cast<size_t>(hq) * kL}, {1, kL}), [=](sycl::nd_item<2> it) {
    const int r = static_cast<int>(it.get_group(0)), h = static_cast<int>(it.get_group(1)), d = static_cast<int>(it.get_local_id(1));
    if (h == 0 && d < kMlaRingRow) ring_copy_row(it, sw, rows, kg, ring, r, d);
    const SegRow srw = seg_row(sw.rec, sw.stride, sw.seg_rows, r);
    const int p = srw.pos, nblk = (p + 1) / kMlaPool;
    const int ntok = (nblk <= kMlaTopPools ? nblk : sel_n[r]) * kMlaPool + (p + 1 - nblk * kMlaPool);
    const int nt = (ntok + kTile - 1) / kTile;
    const float *pb = part + (static_cast<size_t>(r) * hgn + h / kG) * kT * kG * kPS + (h % kG) * kPS;
    const size_t ts = static_cast<size_t>(kG) * kPS;
    // nt <= kT (33): unrolled with a guard, so the loads of all tiles are in flight at once
    float mt[kT];
    float M = -INFINITY;
#pragma unroll
    for (int t = 0; t < kT; ++t) {
      mt[t] = t < nt ? pb[t * ts + kL] : -INFINITY;
      M = sycl::fmax(M, mt[t]);
    }
    float L = 0.f, O = 0.f;
#pragma unroll
    for (int t = 0; t < kT; ++t) {
      if (t < nt) {
        const float e = sycl::exp(mt[t] - M);
        L += pb[t * ts + kL + 1] * e;
        O += pb[t * ts + d] * e;
      }
    }
    ol[(static_cast<size_t>(r) * hq + h) * kL + d] = bf16(O / L);
  });
}

// ---- per-head matrix-vector products on DPAS (absorb: Wkb, expand: Wvb) ------------------------------------------
// y[r][h][n] = bf16(sum_k W[h][n][k] x[r][h][k]) for this card's heads, KD = k. B = 16 weight rows x 16 k (int8 codes
// widen to bf16 exactly; the row's scale multiplies the fp32 sum), A = 8 rows of x (fp32 x rounds to bf16 first; rows
// past `rows` are zero). The same bits on every card: one work-group of KS = KD / KC threads per (head, 16 outputs);
// thread j sums k in [KC j, KC j + KC) for every row, in 64-k parts (16 weight rows x 64 k per load round);
// thread 0 adds the KS partials in thread order, scales and rounds. RB = DPAS row blocks (rows <= 8 RB, 1 or 4).
template <bool XF, bool I8W, int KD, int RB, int KC>
class MlaHeadMvK;
template <bool XF, bool I8W, int KD, int RB, int KC>
sycl::event head_mv(sycl::queue &q, int rows, int heads, int n, const MlaHeadWeights &w, const void *x, int x_ld, bf16 *y, int y_ld) {
  constexpr int KS = KD / KC, KH = 64;
  static_assert(KC % KH == 0 && KD % KC == 0 && KS >= 1 && KS <= 8, "KD = KC .. 8 KC");
  const int nb = n / 16;
  const auto *W8 = static_cast<const int8_t *>(w.w);
  const auto *Wb = static_cast<const bf16 *>(w.w);
  const float *ws = w.scale;
  return q.parallel_for<MlaHeadMvK<XF, I8W, KD, RB, KC>>(
      sycl::nd_range<1>(static_cast<size_t>(heads) * nb * KS, KS), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
        esimd::slm_init<KS * RB * 128 * 4>();
        const int g = static_cast<int>(it.get_group(0)), j = static_cast<int>(it.get_local_id(0));
        const int h = g / nb, n0 = (g % nb) * 16, k0 = j * KC;
        const size_t wrow0 = static_cast<size_t>(h) * n + n0;
        esimd::simd<float, 128 * RB> c(0.f);
#pragma unroll
        for (int kh = 0; kh < KC; kh += KH) {
          esimd::simd<bf16, 16 * KH> wr;  // [16 outputs][64 k]
#pragma unroll
          for (int nn = 0; nn < 16; ++nn) {
            if constexpr (I8W) {
              const esimd::simd<int8_t, KH> codes = esimd::block_load<int8_t, KH>(W8 + (wrow0 + nn) * KD + k0 + kh);
              wr.template select<KH, 1>(nn * KH) = esimd::simd<float, KH>(codes);
            } else {
              wr.template select<KH, 1>(nn * KH) = esimd::block_load<bf16, KH>(Wb + (wrow0 + nn) * KD + k0 + kh);
            }
          }
#pragma unroll
          for (int kc = 0; kc < KH / 16; ++kc) {
            esimd::simd<bf16, 256> wt;
#pragma unroll
            for (int nn = 0; nn < 16; ++nn) wt.template select<16, 1>(nn * 16) = wr.template select<16, 1>(nn * KH + kc * 16);
            esimd::simd<uint32_t, 128> kd = wt.template bit_cast_view<uint32_t>();
            esimd::simd<uint32_t, 128> bd;
#pragma unroll
            for (int pp = 0; pp < 8; ++pp) bd.template select<16, 1>(pp * 16) = kd.template select<16, 8>(pp);
            const esimd::simd<bf16, 256> bk = bd.template bit_cast_view<bf16>();
            const int kx = k0 + kh + kc * 16;
#pragma unroll
            for (int rb = 0; rb < RB; ++rb) {
              esimd::simd<bf16, 128> a(0.f);
#pragma unroll
              for (int rr = 0; rr < 8; ++rr) {
                const int row = rb * 8 + rr;
                if (row < rows) {
                  const size_t off = static_cast<size_t>(row) * x_ld + static_cast<size_t>(h) * KD + kx;
                  if constexpr (XF)
                    a.template select<16, 1>(rr * 16) = esimd::block_load<float, 16>(static_cast<const float *>(x) + off);
                  else
                    a.template select<16, 1>(rr * 16) = esimd::block_load<bf16, 16>(static_cast<const bf16 *>(x) + off);
                }
              }
              esimd::simd<float, 128> cb = c.template select<128, 1>(rb * 128);
              cb = xmx::dpas<8, 8, float, float, bf16, bf16>(cb, bk, a);
              c.template select<128, 1>(rb * 128) = cb;
            }
          }
        }
        if constexpr (KS > 1) {
#pragma unroll
          for (int rb = 0; rb < RB; ++rb) esimd::slm_block_store<float, 128>(static_cast<uint32_t>((j * RB + rb) * 128 * 4), c.template select<128, 1>(rb * 128));
          esimd::barrier();
          if (j != 0) return;
#pragma unroll
          for (int rb = 0; rb < RB; ++rb) {
            esimd::simd<float, 128> sum = esimd::slm_block_load<float, 128>(static_cast<uint32_t>(rb * 128 * 4));
#pragma unroll
            for (int t = 1; t < KS; ++t) sum += esimd::slm_block_load<float, 128>(static_cast<uint32_t>((t * RB + rb) * 128 * 4));
            c.template select<128, 1>(rb * 128) = sum;
          }
        }
        esimd::simd<float, 16> scale(1.f);
        if constexpr (I8W) scale = esimd::block_load<float, 16>(ws + wrow0);
#pragma unroll
        for (int rb = 0; rb < RB; ++rb)
#pragma unroll
          for (int rr = 0; rr < 8; ++rr) {
            const int row = rb * 8 + rr;
            if (row < rows) {
              const esimd::simd<float, 16> v = c.template select<16, 1>(rb * 128 + rr * 16) * scale;
              esimd::block_store<bf16, 16>(y + static_cast<size_t>(row) * y_ld + static_cast<size_t>(h) * n + n0, esimd::simd<bf16, 16>(v));
            }
          }
      });
}

// absorb (KD 256) / expand (KD 512) with the weight kind and the row count picked at run time. KC = 64 for rows <= 8
// (twice the threads of KC 128 for the small step), 128 above.
template <bool XF, int KD>
sycl::event head_product(sycl::queue &q, int rows, int heads, int n, const MlaHeadWeights &w, const void *x, int x_ld, bf16 *y, int y_ld) {
  const bool i8 = w.kind == DenseKind::i8;
  if (rows <= 8)
    return i8 ? head_mv<XF, true, KD, 1, 64>(q, rows, heads, n, w, x, x_ld, y, y_ld) : head_mv<XF, false, KD, 1, 64>(q, rows, heads, n, w, x, x_ld, y, y_ld);
  return i8 ? head_mv<XF, true, KD, 4, 128>(q, rows, heads, n, w, x, x_ld, y, y_ld) : head_mv<XF, false, KD, 4, 128>(q, rows, heads, n, w, x, x_ld, y, y_ld);
}

void check_shape(const MlaShape &s, const MlaWeights &w, const char *who) {
  const std::string n(who);
  if (s.latent != kL || s.qk_dim != kMlaQk || s.idx_heads != kIH || s.idx_dim != kID || s.idx_pool != kMlaPool ||
      s.idx_topk != kMlaTopPools * kMlaPool || s.q_rank != 1536)
    throw std::invalid_argument(n + ": the kernels are built for latent 512, qk 256, q_rank 1536, indexer 32 x 128, pool 4, top 2048");
  if (s.cards < 1 || s.card < 0 || s.card >= s.cards || s.heads % s.cards || s.hq() % kG || s.hidden % 64)
    throw std::invalid_argument(n + ": heads must split over the cards in groups of 8, hidden % 64 == 0");
  if (w.a.n != s.a_n() || w.a.k != s.hidden || w.ia.n != s.ia_n() || w.ia.k != s.hidden || !w.q_norm || !w.kv_norm || !w.ik_w ||
      !w.ik_b || !w.ape)
    throw std::invalid_argument(n + ": Wa / Wia shapes or norm weights do not match the shape");
}
void check_step(const MlaShape &s, int rows, const MlaCache &c, const MlaStep &step, const MlaScratch &sc, const char *who) {
  const std::string n(who);
  if (rows < 1 || rows > s.rows_cap || rows > kStepRows32) throw std::invalid_argument(n + ": rows 1..rows_cap (<= 32)");
  if (c.max_tokens % kMlaPage || c.max_tokens < kMlaPage || step.pos_bound < rows || step.pos_bound > c.max_tokens)
    throw std::invalid_argument(n + ": pos_bound must lie in [rows, cache.max_tokens], capacity a multiple of 64");
  if (!seg_rows_ok(rows, step.seg_rows, step.stride) || (step.seg_rows != 0 && step.stride < kSegRec))
    throw std::invalid_argument(n + ": segments need records (stride >= kSegRec)");
  if (!c.kc || !c.ring || !c.pages || !sc.ya || !sc.yi || !sc.qr || !sc.kg || !sc.iw || !sc.nblk)
    throw std::invalid_argument(n + ": missing cache or scratch buffers");
  if ((c.lat != nullptr) == (c.lat8 != nullptr) || (c.lat8 != nullptr) != (c.lscale != nullptr))
    throw std::invalid_argument(n + ": the cache holds the bf16 latent (lat) or the int8 latent (lat8 with lscale), one of the two");
}

}  // namespace

size_t mla_page_lat_elems() { return static_cast<size_t>(kMlaPage) * kL; }
size_t mla_page_kc_elems() { return static_cast<size_t>(kMlaPagePools) * kID; }
void mla_copy_pages(sycl::queue &q, const MlaCache &c, size_t dst, size_t src, size_t n) {
  const size_t lat = mla_page_lat_elems(), kc = mla_page_kc_elems();
  if (c.lat8) {
    q.memcpy(c.lat8 + dst * lat, c.lat8 + src * lat, n * lat);
    q.memcpy(c.lscale + dst * kMlaPage, c.lscale + src * kMlaPage, n * kMlaPage * sizeof(sycl::half));
  } else {
    q.memcpy(c.lat + dst * lat, c.lat + src * lat, n * lat * 2);
  }
  q.memcpy(c.kc + dst * kc, c.kc + src * kc, n * kc * 2);
}
size_t mla_score_words(int max_tokens, int rows) {
  const size_t pools = (static_cast<size_t>(max_tokens) / kMlaPool + 63) / 64 * 64;
  return static_cast<size_t>(rows) * pools;
}
size_t mla_part_floats(const MlaShape &s, int rows) { return static_cast<size_t>(rows) * (s.hq() / kG) * kT * kG * kPS; }

MlaEvents mla_store(sycl::queue &q, const MlaShape &s, int rows, const mla_bf16 *x, const MlaWeights &w, const MlaCache &c, const MlaStep &step,
                    const MlaScratch &sc) {
  check_shape(s, w, "mla_store");
  check_step(s, rows, c, step, sc, "mla_store");
  const SegW sw{step.pos, step.stride, step.seg_rows};
  MlaEvents e;
  e.a = dense_gemm(q, rows, x, w.a, sc.ya);
  e.ia = dense_gemm(q, rows, x, w.ia, sc.yi);
  e.prep = prep(q, s, rows, w, c, sw, sc);
  e.merge = ring_copy(q, rows, sw, c, sc);
  return e;
}

MlaEvents mla_decode(sycl::queue &q, const MlaShape &s, int rows, const mla_bf16 *x, const MlaWeights &w, const MlaCache &c, const MlaStep &step,
                     const MlaScratch &sc, const PairWire *wire, int wire_parity, mla_bf16 *out) {
  check_shape(s, w, "mla_decode");
  check_step(s, rows, c, step, sc, "mla_decode");
  const int hq = s.hq();
  if (w.qb.n != s.q_n() || w.qb.k != s.q_rank || w.iqb.n != s.iq_n() || w.iqb.k != s.q_rank || w.o.n != s.hidden || w.o.k != s.o_k() ||
      w.kb.n != kL || w.kb.k != kMlaQk || w.vb.n != kMlaQk || w.vb.k != kL || !w.kb.w || !w.vb.w ||
      (w.kb.kind == DenseKind::i8) != (w.kb.scale != nullptr) || (w.vb.kind == DenseKind::i8) != (w.vb.scale != nullptr) ||
      w.kb.kind == DenseKind::i2 || w.vb.kind == DenseKind::i2 || w.kb.kind == DenseKind::i8g32 || w.vb.kind == DenseKind::i8g32)
    throw std::invalid_argument("mla_decode: Wqb / Wiqb / Wkb / Wvb / Wo shapes do not match the shape");
  if ((s.cards > 1) != (wire != nullptr)) throw std::invalid_argument("mla_decode: a wire is needed exactly with more than one card");
  if (!sc.yq || !sc.yiq || !sc.qabs || !sc.part || !sc.ol || !sc.attn || !sc.partial)
    throw std::invalid_argument("mla_decode: missing scratch buffers");
  const SegW sw{step.pos, step.stride, step.seg_rows};
  // a row selects only past 2,051 positions (more than 512 complete pools): below the bound no score, no select
  const bool select = step.pos_bound > kMlaMaxSel;
  if (select && (!sc.score || !sc.sel || !sc.sel_n)) throw std::invalid_argument("mla_decode: the select needs score / sel / sel_n");
  MlaEvents e;
  e.a = dense_gemm(q, rows, x, w.a, sc.ya);
  e.ia = dense_gemm(q, rows, x, w.ia, sc.yi);
  e.prep = prep(q, s, rows, w, c, sw, sc);
  e.qb = dense_gemm(q, rows, sc.qr, w.qb, sc.yq);
  e.absorb = head_product<true, kMlaQk>(q, rows, hq, kL, w.kb, sc.yq, s.q_n(), sc.qabs, hq * kL);
  if (select) {
    const int stride = static_cast<int>(mla_score_words(c.max_tokens, kStepRows32) / kStepRows32);
    const int blk_bound = step.pos_bound / kMlaPool;
    e.iqb = dense_gemm(q, rows, sc.qr, w.iqb, sc.yiq);
    e.score = score(q, s, rows, c, sw, blk_bound, stride, sc);
    QsaScratch qs;
    qs.cand_key = sc.cand_key;
    qs.cand_id = sc.cand_id;
    qs.cand_n = sc.cand_n;
    qs.sel = sc.sel;
    qs.sel_n = sc.sel_n;
    e.select = qsa_select(q, rows, sc.score, stride, sc.nblk, blk_bound, qs);
  }
  e.attn = attn(q, s, rows, c, sw, sc);
  e.merge = merge(q, s, rows, c, sw, sc);
  e.expand = head_product<false, kL>(q, rows, hq, kMlaQk, w.vb, sc.ol, hq * kL, sc.attn, s.o_k());
  e.o = dense_gemm(q, rows, sc.attn, w.o, sc.partial);
  e.reduce = pair_reduce(q, rows, s.hidden, sc.partial, wire, wire_parity, out);
  return e;
}

}  // namespace xenithium::kernels
