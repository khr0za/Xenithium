// Xenithium · QSA decode (see qsa.hpp for the semantics, the cache layout and the row protocol).
#include "xenithium/kernels/attention/qsa.hpp"
#include "xenithium/kernels/attention/gqa.hpp"  // GqaShape / GqaCache of qsa_dense_fa (XEN_PF_ATTN2)
#include "xenithium/kernels/gemm/pf_dense.hpp"

#include <algorithm>
#include <iterator>
#include <type_traits>
#include <cstdlib>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>

#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/math.hpp>

#include "xenithium/kernels/rows.hpp"
#include "attention/topk_wg.hpp"
#include "comm/mailbox_esimd.hpp"

namespace xenithium::kernels {

// The QSA prefill's dense rows (qsa_rows with XEN_PF_ATTN2; defined in gqa_fa.cpp, the 256-GRF library): gqa_attn_fa's
// body (exact numerics: bf16 q.k, P hi + lo) on a QSA cache (int8-v4, grp 8, head_dim 256, gate), rows 0 .. m - 1 at
// positions rec[kSegPos] + r, each attending every position up to its own (the rows whose selection is every block).
// rec: the chunk's slice-0 segment record (the slot's page table c.pages + rec[kSegSlot] x c.slot_pages; c.slot_pages 0 =
// one slot). q [m][hq][256], y the projections (gate columns, ldy), attn [m][hq x 256] =
// bf16(bf16(o / l) bf16(sigmoid(bf16(gate)))). rows_per_group 16 or 32. Not the bits of attn + merge (one online
// softmax over the row, q.k chained over the dims).
sycl::event qsa_dense_fa(sycl::queue &q, const GqaShape &s, int m, const GqaCache &c, const int32_t *rec, const float *y, int ldy,
                         const gqa_bf16 *qb, gqa_bf16 *attn, int rows_per_group);
// The dense rows bit for bit (XEN_PF_ATTN2=1; qsa_fa.cpp, 256 GRF): rows r0 .. r0 + n - 1 of the chunk (at most
// kQsaMaxSel tokens each), attn<int8-v4, 8, kQsaPfTiles>'s partials into part [n][hkv][kQsaDenseXG][8][kPartStride]
// (merge with row_tiles kQsaDenseXG finishes); q rows from qb's row 0 (aq heads per row).
constexpr int kQsaDenseXG = (kQsaTiles + kQsaPfTiles - 1) / kQsaPfTiles;
sycl::event qsa_dense_x(sycl::queue &q, int hkv, int aq, int r0, int n, const GqaCache &c, const int32_t *rec, const gqa_bf16 *qb, float *part);
// The sparse rows (XEN_PF_ATTN2=3; qsa_fa.cpp, 256 GRF): rows r0 .. r0 + n - 1 of the chunk, each on one work-group per
// kv head walking its own selection (sel [row][kQsaTopBlocks], sel_n [row] of the chunk's rows; a row of at most
// kQsaTopBlocks complete blocks walks every position) with an online softmax, the gate fused: attn as qsa_dense_fa's.
sycl::event qsa_sparse_fa(sycl::queue &q, const GqaShape &s, int r0, int n, const GqaCache &c, const int32_t *rec, const int32_t *sel,
                          const int32_t *sel_n, const float *y, int ldy, const gqa_bf16 *qb, gqa_bf16 *attn);
namespace {

namespace esimd = sycl::ext::intel::esimd;
namespace xmx = esimd::xmx;
using bf16 = qsa_bf16;

constexpr int kD = kQsaDim, kID = kQsaIdxDim, kM = kQsaRows, kT = kQsaTiles, kTile = kQsaTile;
constexpr int kPartStride = kD + 16;  // o[256] | max, sum (16-float aligned rows)
constexpr int kSelItems = 1024;       // select work-group
constexpr int kSelStride = 8, kSelFiltMin = 8192, kSelFiltMax = 8192;  // the select's pre-filter
constexpr int kScoreItems = 16, kScoreBlocks = 64;  // blocks per score work-item (8 DPAS groups of 8)
// Up to 16,384 blocks (64K tokens) an item takes 16 blocks; above it 64. An item scores its blocks in independent
// groups of 8 (the same DPAS and sum per group whatever the item), so the split changes no bit; at a short context in a
// 64K bound bucket (4K tokens: about 1,150 real blocks) 16 blocks per item give 72 active items of 2 passes instead of
// 18 items of 8 dependent passes.
constexpr int kScoreBlocksShort = 16, kScoreShortBound = 16384;

inline float bfr(float v) { return static_cast<float>(bf16(v)); }

// The rows' positions and slots (rows.hpp): a bare position word (stride 0) or segment records.
struct SegW {
  const int32_t *rec = nullptr;
  int stride = 0, seg_rows = 0;
};

// Draft trees (qsa.hpp): a row's place in its segment's tree. vp = the virtual position (the segment's
// first position + depth), anc = the step row (in the segment) of each depth of its path, 4 bits per depth
// (tree_anc_word). A chain row: vp = its position, depth = its row, anc = the identity (chain segments of a tree step
// hold <= kQsaTreeRows rows, so every depth fits a nibble).
inline constexpr uint64_t kAncIdentity = 0xFEDCBA9876543210ull;
struct TreeRow {
  int vp, depth;
  uint64_t anc;
  bool tree;
};
inline TreeRow tree_row(const int32_t *rec, int stride, const SegRow &sr) {
  TreeRow t{sr.pos, sr.j, kAncIdentity, false};
  if (stride >= kSegRec) {
    const uint64_t tw = rec_word(rec + sr.seg * stride, kSegTree, kSegTreeHi);
    if (tw & kTreeFlag) {
      t.anc = tree_anc_word(tw, sr.j, &t.depth);
      t.vp = sr.pos - sr.j + t.depth;
      t.tree = true;
    }
  }
  return t;
}
// the step row (in the segment) at depth t of a path word
inline int anc_row(uint64_t anc, int t) { return static_cast<int>((anc >> (4 * t)) & 15u); }

// ---- prep: norms, rope, cache writes, block compression (SIMT, one work-group per (row, unit)) ----
// Units: q heads [0, attn_hq), kv heads [attn_hq, attn_hq + hkv), the indexer (last). 256 items, item d = dim d.
// TREE: the step may hold tree segments (qsa.hpp); TREE false is the chain instance.
// The split by tokens (kv_ways() 2): q head u of the kv head is one of the card's own (u / hq == kv_side(): its q | gate
// rows) or the partner's (its q rows after the own heads'); a row's K / V go to this card's cache only when it owns the
// position, and a tree row's to the step area on every card (qsa.hpp).
template <QsaKv KV, bool TREE>
class QsaPrepK;

// int8 KV code of v for a row with amax > 0 (qsa.hpp): rne(v (127 / amax)) clamped to +-127, IEEE
// divisions (fdiv_rn: the plain operator is approximate on the card), == qsa_ref_i8.
inline int8_t i8_enc(float v, float inv) {
  const float t = sycl::rint(v * inv);
  return static_cast<int8_t>(t > 127.f ? 127.f : (t < -127.f ? -127.f : t));
}
// int4 code (int8-v4's V): rne(v (1 / s)) clamped to +-7, == qsa_ref_v4.
inline int i4_enc(float v, float inv) {
  const float t = sycl::rint(v * inv);
  return static_cast<int>(t > 7.f ? 7.f : (t < -7.f ? -7.f : t));
}

// ring_from: rows >= it write the raw index key into the ring (decode: 0; many rows: none, see ring_tail).
template <QsaKv KV, bool TREE>
sycl::event prep(sycl::queue &q, const QsaShape &s, int rows, const QsaWeights &w, const QsaCache &c, const bf16 *rope, const SegW &sw,
                 const QsaScratch &sc, int ring_from = 0) {
  const int hq = s.hq(), aq = s.attn_hq(), hkv = s.hkv(), units = aq + hkv + kQsaIdxHeads + 1, ldy = w.qkv.n, ldi = w.idx.n, qn = s.q_n();
  const int kvq = qn + s.peer_q_n();  // k's first column
  const int ways = s.kv_ways(), side = s.kv_side(), ptok = s.page_tokens(), tree_row0 = c.tree_row0;
  const float eps = s.eps;
  const float *y = sc.y, *yi = sc.yi;
  bf16 *qo = sc.q, *iqo = sc.iq, *ring0 = c.ring, *kc = c.kc, *tkc = c.tkc;
  uint8_t *kp = c.k, *vp = c.v;
  float *ksp = c.ks, *vsp = c.vs;
  int32_t *nblk = sc.nblk;
  const int32_t *pages0 = c.pages, *rec = sw.rec;
  const int slot_pages = c.slot_pages, rstride = sw.stride, seg_rows = sw.seg_rows;
  const bf16 *qnw = w.q_norm, *knw = w.k_norm, *iqw = w.iq_norm, *ikw = w.ik_norm;
  return q.submit([&](sycl::handler &h) {
    sycl::local_accessor<float, 1> buf(sycl::range<1>(kD), h);
    sycl::local_accessor<float, 1> qd(sycl::range<1>(4), h);  // int8 KV: the K / V reciprocals and scales
    sycl::local_accessor<float, 1> vg(sycl::range<1>(KV == QsaKv::i8v4 ? kD : 1), h);  // int8-v4: |v| per dim
    sycl::local_accessor<float, 1> qv(sycl::range<1>(KV == QsaKv::i8v4 ? kQsaV4Scales : 1), h);  // int8-v4: 1 / s per group
    h.parallel_for<QsaPrepK<KV, TREE>>(sycl::nd_range<2>({static_cast<size_t>(rows), static_cast<size_t>(units) * kD}, {1, kD}), [=](sycl::nd_item<2> it) {
      // a (row, unit) grid: the ids come from the launch, not from a division by the run-time unit count in every item
      const int r = static_cast<int>(it.get_group(0)), u = static_cast<int>(it.get_group(1)), d = static_cast<int>(it.get_local_id(1));
      // the row's segment: its first position pos0 and first row rbase; the slot's page table / ring
      const SegRow sr = seg_row(rec, rstride, seg_rows, r);
      const int p = sr.pos, pos0 = p - sr.j, rbase = r - sr.j;
      // a tree row ropes, counts and closes blocks at its virtual position; its slots stay at p
      TreeRow tr{p, sr.j, kAncIdentity, false};
      if constexpr (TREE) tr = tree_row(rec, rstride, sr);
      const int vpos = tr.vp;
      const int32_t *pages = pages0 + static_cast<size_t>(sr.slot) * slot_pages;
      bf16 *ring = ring0 + static_cast<size_t>(sr.slot) * kQsaRing * kID;
      // the segment's rope delta (records: word kSegRope, a YaRN tier's first table row; a bare position word: 0)
      const int rdelta = rstride >= kSegRec ? rec[sr.seg * rstride + kSegRope] : 0;
      const auto grp = it.get_group();
      auto norm_rope = [&](float v, int L, const bf16 *nw, int rp) {
        const float ss = sycl::reduce_over_group(grp, d < L ? v * v : 0.f, sycl::plus<float>());
        const float wv = d < L ? static_cast<float>(nw[d]) : 0.f;
        const float n = bfr(v * sycl::rsqrt(ss / static_cast<float>(L) + eps) * (1.f + wv));
        sycl::group_barrier(grp);
        buf[d] = n;
        sycl::group_barrier(grp);
        float o = n;
        if (d < kQsaRot) {
          const int i = d & 31;
          const size_t row = static_cast<size_t>(rp + rdelta) * kQsaRopeRow;
          const float cs = static_cast<float>(rope[row + i]);
          const float sn = static_cast<float>(rope[row + 32 + i]);
          o = d < 32 ? bfr(n * cs - buf[d + 32] * sn) : bfr(n * cs + buf[d - 32] * sn);
        }
        return o;
      };
      const float *yr = y + static_cast<size_t>(r) * ldy;
      if (u < aq) {
        // (one kv head per card with the split: its own heads are [side hq, side hq + hq) of the kv head's)
        const bool own = ways == 1 || u / hq == side;
        const int col = own ? (u % hq) * 2 * kD : qn + (u % hq) * kD;
        const float o = norm_rope(bfr(yr[col + d]), kD, qnw, vpos);
        qo[(static_cast<size_t>(r) * aq + u) * kD + d] = bf16(o);
      } else if (u < aq + hkv) {
        const int kh = u - aq;
        size_t slot;
        if (ways == 1) {
          slot = (static_cast<size_t>(pages[p >> 6]) * hkv + kh) * kQsaPage + (p & 63);
        } else if (TREE && tr.tree) {
          slot = static_cast<size_t>(tree_row0) + static_cast<size_t>(r) * hkv + kh;  // the step area, every card
        } else if (p % ways == side) {
          slot = (static_cast<size_t>(pages[p >> 6]) * hkv + kh) * ptok + (p & 63) / ways;
        } else {
          return;  // the partner's position (the whole work-group: no barrier is left behind)
        }
        const float kn = norm_rope(bfr(yr[kvq + kh * kD + d]), kD, knw, vpos);
        const float vv = bfr(yr[kvq + (hkv + kh) * kD + d]);
        if constexpr (KV != QsaKv::bf16) {
          // The four IEEE divisions (a software sequence, fdiv_rn) once per work-group, each in its own
          // sub-group, broadcast through SLM (not once per lane).
          namespace imf = sycl::ext::intel::math;
          constexpr bool V4 = KV == QsaKv::i8v4;
          constexpr float vq = V4 ? 7.f : 127.f;  // V's largest code
          const float ka = sycl::reduce_over_group(grp, sycl::fabs(kn), sycl::maximum<float>());
          const float va = sycl::reduce_over_group(grp, sycl::fabs(vv), sycl::maximum<float>());
          const bool kz = !(ka > 0.f), vz = !(va > 0.f);
          if (d == 0) qd[0] = kz ? 0.f : imf::fdiv_rn(127.f, ka);
          if (!V4 && d == 64) qd[1] = vz ? 0.f : imf::fdiv_rn(vq, va);
          if (d == 128) qd[2] = kz ? 0.f : imf::fdiv_rn(ka, 127.f);
          if (!V4 && d == 192) qd[3] = vz ? 0.f : imf::fdiv_rn(va, vq);
          sycl::group_barrier(grp);
          reinterpret_cast<int8_t *>(kp)[slot * kD + d] = kz ? int8_t(0) : i8_enc(kn, qd[0]);
          if constexpr (V4) {  // two codes per byte: dim d (even) low, d + 1 high; the odd lane hands its code over
            // one bf16 scale per kQsaV4Group dims (== qsa_ref_v4): each sub-group's amax to SLM, then lane 32 g + 16 takes
            // group g: its two IEEE divisions (software sequences) run in the group's own sub-group, beside K's (lanes 0 /
            // 128), not one after another in sub-group 0
            const auto sg = it.get_sub_group();
            const int S = static_cast<int>(sg.get_max_local_range()[0]);  // 8 / 16 / 32: divides the group
            const float sm = sycl::reduce_over_group(sg, sycl::fabs(vv), sycl::maximum<float>());
            if (sg.get_local_linear_id() == 0) vg[d / S] = sm;
            sycl::group_barrier(grp);
            if (d % kQsaV4Group == kQsaV4Group / 2) {
              const int gq = d / kQsaV4Group;
              float am = 0.f;
              for (int j = gq * kQsaV4Group / S; j < (gq + 1) * kQsaV4Group / S; ++j) am = sycl::fmax(am, vg[j]);
              const bf16 sb = am > 0.f ? bf16(imf::fdiv_rn(am, 7.f)) : bf16(0.f);
              const float sf = static_cast<float>(sb);
              qv[gq] = sf > 0.f ? imf::fdiv_rn(1.f, sf) : 0.f;
              reinterpret_cast<bf16 *>(vsp)[slot * kQsaV4Scales + gq] = sb;
            }
            sycl::group_barrier(grp);
            const int cv = i4_enc(vv, qv[d / kQsaV4Group]);  // inv 0 (an all-zero group): code 0
            const int c1 = sycl::permute_group_by_xor(it.get_sub_group(), cv, 1);
            if ((d & 1) == 0) vp[slot * (kD / 2) + d / 2] = static_cast<uint8_t>((cv & 0xF) | ((c1 & 0xF) << 4));
          } else {
            reinterpret_cast<int8_t *>(vp)[slot * kD + d] = vz ? int8_t(0) : i8_enc(vv, qd[1]);
          }
          if (d == 0) {
            ksp[slot] = qd[2];
            if constexpr (!V4) vsp[slot] = qd[3];
          }
        } else {
          reinterpret_cast<bf16 *>(kp)[slot * kD + d] = bf16(kn);
          reinterpret_cast<bf16 *>(vp)[slot * kD + d] = bf16(vv);
        }
      } else if (u < aq + hkv + kQsaIdxHeads) {
        // an indexer head per work-group (they ran one after another in one work-group: the prep's critical path)
        const int hh = u - aq - hkv;
        const float *yir = yi + static_cast<size_t>(r) * ldi;
        const float o = norm_rope(d < kID ? bfr(yir[hh * kID + d]) : 0.f, kID, iqw, vpos);
        if (d < kID) iqo[(static_cast<size_t>(r) * kQsaIdxHeads + hh) * kID + d] = bf16(o);
      } else {
        // the raw index key to the ring, the row's complete blocks, and the block it closes (reads the ring at
        // positions before the step only: no other work-group of the launch writes them)
        const float *yir = yi + static_cast<size_t>(r) * ldi;
        if (d < kID && r >= ring_from) ring[(p % kQsaRing) * kID + d] = bf16(bfr(yir[kQsaIdxHeads * kID + d]));
        if (d == 0) nblk[r] = (vpos + 1) / kQsaCompress;
        if ((vpos + 1) % kQsaCompress == 0) {
          const int b = vpos / kQsaCompress;
          float sum = 0.f;
          if (d < kID) {
#pragma unroll
            for (int j = 0; j < kQsaCompress; ++j) {
              const int pj = b * kQsaCompress + j;
              // the path's raw key at pj: a tree row's ancestor (TREE), the row pj - pos0 of a chain
              const int prow = TREE ? anc_row(tr.anc, pj - pos0) : pj - pos0;
              const float v = pj >= pos0 ? bfr(yi[static_cast<size_t>(rbase + prow) * ldi + kQsaIdxHeads * kID + d])
                                         : static_cast<float>(ring[(pj % kQsaRing) * kID + d]);
              sum = j == 0 ? v : sum + v;
            }
          }
          const float o = norm_rope(bfr(sum / static_cast<float>(kQsaCompress)), kID, ikw, b * kQsaCompress);
          // the pool's key where a chain puts it: every chain row and a tree's main-chain rows (one per block: their
          // virtual positions differ); a tree row's own key in tkc (its descendants' scores, qsa_kv_move)
          if (d < kID && tr.depth == sr.j) kc[(static_cast<size_t>(pages[b / kQsaPageBlocks]) * kQsaPageBlocks + (b % kQsaPageBlocks)) * kID + d] = bf16(o);
          if constexpr (TREE)
            if (d < kID && tr.tree) tkc[static_cast<size_t>(r) * kID + d] = bf16(o);
        }
      }
    });
  });
}

// ---- score: every complete block of every row on DPAS (A = 8 compressed keys, B = the 16 query
// columns row x indexer head of a 4-row group). One work-item = 64 blocks; keys = score bits with
// the sign cleared. Spills 512 B at 128 GRF. Rows beyond 4 run as further 4-row groups; a group never spans two
// segments (each segment reads its own slot's keys): segments of seg rows take ceil(seg / 4) groups each.
// TREE: in a tree segment the blocks closed inside the step (b >= p0 / 4: their keys differ per
// branch) are rescored per row: the same DPAS body on the pool keys with those blocks' rows of A taken from the row's
// closing ancestor's tkc, the row's own columns kept. A chain step of the row's path computes the same products in the
// same order on the same key values, so the scores are its bits; the pool's in-step keys are never used for a tree row.
template <bool TREE>
class QsaScoreK;
// [r_lo, r_hi) = the rows whose keys are wanted (the groups of 4 rows outside it return; a group across a bound
// computes all its rows: the same bits). The default is every row (a prefill batch may have more rows than a decode
// step).
template <bool TREE>
sycl::event score(sycl::queue &q, int rows, const QsaCache &c, const SegW &sw, int blk_bound, const QsaScratch &sc, int stride, int r_lo = 0,
                  int r_hi = std::numeric_limits<int>::max()) {
  const int bpi = blk_bound <= kScoreShortBound ? kScoreBlocksShort : kScoreBlocks;
  const int wgs = std::max(1, (blk_bound + kScoreItems * bpi - 1) / (kScoreItems * bpi));
  const int sr_rows = seg_size(rows, sw.seg_rows), nseg = seg_count(rows, sw.seg_rows), gps = (sr_rows + kM - 1) / kM;
  const bf16 *iq0 = sc.iq, *kc = c.kc, *tkc = c.tkc;
  const int32_t *pages0 = c.pages, *rec = sw.rec;
  const int slot_pages = c.slot_pages, rstride = sw.stride, seg_rows = sw.seg_rows;
  uint32_t *out0 = sc.score;
  return q.parallel_for<QsaScoreK<TREE>>(
      sycl::nd_range<3>({static_cast<size_t>(nseg), static_cast<size_t>(gps), static_cast<size_t>(wgs) * kScoreItems}, {1, 1, kScoreItems}),
      [=](sycl::nd_item<3> it) SYCL_ESIMD_KERNEL {
        // a (segment, group, work-group) grid: the ids come from the launch, not from divisions by run-time counts in every item
        const int sg = static_cast<int>(it.get_group(0)), gi = static_cast<int>(it.get_group(1));
        const int b0 = (static_cast<int>(it.get_group(2)) * kScoreItems + static_cast<int>(it.get_local_id(2))) * bpi;
        int sg0 = 0, seg_n = 0;  // the segment's first row and rows (any layout)
        seg_span(seg_rows, rows, sg, sg0, seg_n);
        const int r0 = sg0 + gi * kM;  // the group's first row
        const int rows_g = seg_n - gi * kM < kM ? seg_n - gi * kM : kM;
        if (rows_g <= 0 || r0 + rows_g <= r_lo || r0 >= r_hi) return;
        const SegRow srw = seg_row(rec, rstride, seg_rows, r0);
        const int32_t *pages = pages0 + static_cast<size_t>(srw.slot) * slot_pages;
        const int nmax = (srw.pos + rows_g) / kQsaCompress;
        if (b0 >= nmax) return;
        const bf16 *iq = iq0 + static_cast<size_t>(r0) * kQsaIdxHeads * kID;
        uint32_t *out = out0 + static_cast<size_t>(r0) * stride;
        // B: the indexer queries packed for DPAS: dword (t, lane) at t * 16 + lane, t = k / 2.
        esimd::simd<uint32_t, 1024> bq;
        {
          esimd::simd<uint32_t, 1024> raw;
          const uint32_t *src = reinterpret_cast<const uint32_t *>(iq);
#pragma unroll
          for (int j = 0; j < 8; ++j) raw.template select<128, 1>(j * 128) = esimd::block_load<uint32_t, 128>(src + j * 128);
#pragma unroll
          for (int L = 0; L < 16; ++L) {
            esimd::simd<uint32_t, 64> col = raw.template select<64, 1>(L * 64);
            if (L >= rows_g * kQsaIdxHeads) col = 0u;
            bq.template select<64, 16>(L) = col;
          }
        }
        const float inv = 1.f / sycl::sqrt(static_cast<float>(kID));
        // C (8 blocks x 16 query columns) = A (8 keys) . B
        auto dpas8 = [&](esimd::simd<bf16, 1024> &A) SYCL_ESIMD_FUNCTION {
          esimd::simd<float, 128> acc(0.f);
#pragma unroll
          for (int j = 0; j < 8; ++j) {
            esimd::simd<bf16, 128> a;
#pragma unroll
            for (int m = 0; m < 8; ++m) a.template select<16, 1>(m * 16) = A.template select<16, 1>(m * kID + j * 16);
            esimd::simd<uint32_t, 128> bj = bq.template select<128, 1>(j * 128);
            esimd::simd<bf16, 256> b = bj.template bit_cast_view<bf16>();
            acc = xmx::dpas<8, 8, float, float, bf16, bf16>(acc, b, a);
          }
          return acc;
        };
        // row r's keys of the 8 blocks from bg: sum_h relu / sqrt(128), the sign bit cleared
        auto store_keys = [&](esimd::simd<float, 128> &acc, int r, int bg) SYCL_ESIMD_FUNCTION {
          esimd::simd<float, 8> s(0.f);
#pragma unroll
          for (int hh = 0; hh < kQsaIdxHeads; ++hh) {
            esimd::simd<float, 8> v = acc.template select<8, 16>(r * kQsaIdxHeads + hh);
            v.merge(esimd::simd<float, 8>(0.f), v < 0.f);
            s += v;
          }
          s *= inv;
          esimd::simd<uint32_t, 8> key = s.template bit_cast_view<uint32_t>();
          key &= 0x7FFFFFFFu;
          esimd::block_store<uint32_t, 8>(out + static_cast<size_t>(r) * stride + bg, key);
        };
        // the group's segment's tree word (0 = a chain) and its first position
        uint64_t tw = 0;
        if constexpr (TREE) tw = rstride >= kSegRec ? rec_word(rec + srw.seg * rstride, kSegTree, kSegTreeHi) : 0ull;
        const int p0 = srw.pos - srw.j;
        for (int g = 0; g < bpi / 8; ++g) {
          const int bg = b0 + g * 8;
          if (bg >= nmax) break;
          const size_t row = static_cast<size_t>(pages[bg / kQsaPageBlocks]) * kQsaPageBlocks + (bg % kQsaPageBlocks);
          esimd::simd<bf16, 1024> A;
#pragma unroll
          for (int j = 0; j < 4; ++j) A.template select<256, 1>(j * 256) = esimd::block_load<bf16, 256>(kc + row * kID + j * 256);
          esimd::simd<float, 128> acc = dpas8(A);
          for (int r = 0; r < rows_g; ++r) store_keys(acc, r, bg);
          if constexpr (TREE) {
            if ((tw & kTreeFlag) && bg + 8 > p0 / kQsaCompress) {  // the group holds blocks closed inside the step
              for (int r = 0; r < rows_g; ++r) {
                int dep = 0;
                const uint64_t anc = tree_anc_word(tw, srw.j + r, &dep);
                const int nb = (p0 + dep + 1) / kQsaCompress;  // the row's complete blocks
                esimd::simd<bf16, 1024> At = A;
#pragma unroll
                for (int m = 0; m < 8; ++m) {
                  const int b = bg + m, t = b * kQsaCompress + kQsaCompress - 1 - p0;  // the depth that closes block b
                  if (t >= 0 && b < nb)
                    At.template select<kID, 1>(m * kID) = esimd::block_load<bf16, kID>(tkc + static_cast<size_t>(sg0 + anc_row(anc, t)) * kID);
                }
                esimd::simd<float, 128> acct = dpas8(At);
                store_keys(acct, r, bg);
              }
            }
          }
        }
      });
}

// ---- score of a prefill batch (qsa_rows with XEN_QSA_PFSEL): QsaScoreK's keys with the DPAS operands swapped. One
// work-item = one page's 16 blocks as B (transposed 2-D loads, read once per batch), A = the 8 query columns (2 rows x 4
// indexer heads) of each row pair of the batch: one key read serves every row instead of one per 4-row group. Each key
// is the same products summed in the same k order (bf16 products are exact) and the same head sum, so the same bits.
// Chains of one segment only (the prefill chunk). Keys of blocks the batch's last row has complete are written for every
// row (a row reads its own nblk only). Few blocks (a short context): the row pairs split over up to 16 work-items per
// page, so the grid keeps about 8,192 items (each key's bits do not depend on the split).
class QsaScoreRowsK;
// gmax (set): also each row's largest key per page of 16 blocks, [rows][stride / 16] (sel_rows' threshold).
sycl::event score_rows(sycl::queue &q, int rows, const QsaCache &c, const SegW &sw, int blk_bound, const QsaScratch &sc, int stride,
                       uint32_t *gmax = nullptr) {
  constexpr int NB = kQsaPageBlocks, WG = 16;
  const int wgs = std::max(1, (blk_bound + NB * WG - 1) / (NB * WG));
  const int pairs = (rows + 1) / 2, split = std::clamp(8192 / (wgs * WG), 1, std::min(16, pairs)), tp = (pairs + split - 1) / split;
  const bf16 *iq0 = sc.iq, *kc = c.kc;
  const int32_t *pages0 = c.pages, *rec = sw.rec;
  const int slot_pages = c.slot_pages, rstride = sw.stride;
  uint32_t *out0 = sc.score;
  if (gmax && stride % NB) throw std::invalid_argument("score_rows: the score stride must be a multiple of 16 blocks");
  return q.parallel_for<QsaScoreRowsK>(
      sycl::nd_range<2>({static_cast<size_t>(split), static_cast<size_t>(wgs) * WG}, {1, WG}), [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
    const int b0 = static_cast<int>(it.get_global_id(1)) * NB;
    const int t0 = static_cast<int>(it.get_group(0)) * tp, t1 = t0 + tp < pairs ? t0 + tp : pairs;
    const SegRow srw = seg_row(rec, rstride, 0, 0);
    const int nmax = (srw.pos + rows) / kQsaCompress;
    if (b0 >= nmax) return;
    const int32_t *pages = pages0 + static_cast<size_t>(srw.slot) * slot_pages;
    const uint32_t *base = reinterpret_cast<const uint32_t *>(kc + static_cast<size_t>(pages[b0 / kQsaPageBlocks]) * kQsaPageBlocks * kID);
    // B: dword (t, block) at j * 128 + t * 16 + block = the dims 16 j + 2 t, 16 j + 2 t + 1 of the block's key
    esimd::simd<uint32_t, 1024> bk;
#pragma unroll
    for (int j = 0; j < 8; ++j)
      bk.template select<128, 1>(j * 128) = esimd::load_2d<uint32_t, 8, NB, 1, true, false>(base, kID * 2 - 1, NB - 1, kID * 2 - 1, j * 8, 0);
    const float inv = 1.f / sycl::sqrt(static_cast<float>(kID));
    const int cnt = nmax - b0 < NB ? nmax - b0 : NB;
    const esimd::simd<uint32_t, NB> lane(0, 1);
    for (int t = t0; t < t1; ++t) {
      const bf16 *src = iq0 + static_cast<size_t>(t) * 2 * kQsaIdxHeads * kID;  // rows 2 t, 2 t + 1: [row][head][128]
      esimd::simd<float, 128> acc(0.f);  // C (8 query columns x 16 blocks)
      esimd::simd<bf16, 1024> qa;
#pragma unroll
      for (int j = 0; j < 4; ++j) qa.template select<256, 1>(j * 256) = esimd::block_load<bf16, 256>(src + j * 256);
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        esimd::simd<bf16, 128> a;
#pragma unroll
        for (int m = 0; m < 8; ++m) a.template select<16, 1>(m * 16) = qa.template select<16, 1>(m * kID + j * 16);
        esimd::simd<uint32_t, 128> bj = bk.template select<128, 1>(j * 128);
        esimd::simd<bf16, 256> b = bj.template bit_cast_view<bf16>();
        acc = xmx::dpas<8, 8, float, float, bf16, bf16>(acc, b, a);
      }
#pragma unroll
      for (int rr = 0; rr < 2; ++rr) {
        const int r = 2 * t + rr;
        if (r >= rows) break;
        esimd::simd<float, NB> s(0.f);
#pragma unroll
        for (int hh = 0; hh < kQsaIdxHeads; ++hh) {
          esimd::simd<float, NB> v = acc.template select<NB, 1>((rr * kQsaIdxHeads + hh) * NB);
          v.merge(esimd::simd<float, NB>(0.f), v < 0.f);
          s += v;
        }
        s *= inv;
        esimd::simd<uint32_t, NB> key = s.template bit_cast_view<uint32_t>();
        key &= 0x7FFFFFFFu;
        uint32_t *dst = out0 + static_cast<size_t>(r) * stride + b0;
        if (cnt == NB) esimd::block_store<uint32_t, NB>(dst, key);
        else esimd::scatter<uint32_t, NB>(dst, lane * 4u, key, lane < static_cast<uint32_t>(cnt));
        if (gmax) {
          key.merge(esimd::simd<uint32_t, NB>(0u), lane >= static_cast<uint32_t>(cnt));
          const esimd::simd<uint32_t, 1> mx(esimd::hmax<uint32_t>(key));
          esimd::scatter<uint32_t, 1>(gmax + static_cast<size_t>(r) * (stride / NB) + b0 / NB, esimd::simd<uint32_t, 1>(0u), mx);
        }
      }
    }
  });
}

using topk::SelSlm;
using topk::topk_wg;

template <bool FILT>
class QsaSelChunkK;
class QsaSelMergeK;
class QsaSelNK;
}  // namespace

// The same native BF16 DPAS instruction as QsaScoreK, but transpose the
// operands: A is 8 prompt queries for one head, B is 16 adjacent pooled
// keys. Keep B for all four heads, then apply the trained scorer's ReLU
// and head sum (no scale). One K pack per prompt chunk, Q pack per tile.
template<class T> static sycl::event trained_xmx_pack_k(sycl::queue &q,const T *pool,int nkeys,bf16 *packed) {
  constexpr int K=16,D=128,panel=K*D;
  return q.parallel_for(sycl::range<1>(size_t((nkeys+K-1)/K)*panel),[=](sycl::id<1> id) {
    const size_t i=id[0]; const int elem=i%panel, col=(elem/2)%K, dim=(elem/(2*K))*2+elem%2;
    const int b=(i/panel)*K+col;
    packed[i]=b<nkeys?bf16(static_cast<float>(pool[size_t(b)*D+dim])):bf16(0.f);
  });
}
sycl::event qsa_trained_xmx_pack_k(sycl::queue &q,const float *pool,int nkeys,bf16 *packed) {
  return trained_xmx_pack_k(q,pool,nkeys,packed);
}
sycl::event qsa_trained_xmx_pack_k(sycl::queue &q,const sycl::half *pool,int nkeys,bf16 *packed) {
  return trained_xmx_pack_k(q,pool,nkeys,packed);
}
sycl::event qsa_trained_xmx_pack_q(sycl::queue &q,const float *query,int rows,bf16 *packed) {
  constexpr int R=8,H=4,D=128,S=16,panel=R*H*D;
  return q.parallel_for(sycl::range<1>(size_t((rows+R-1)/R)*panel),[=](sycl::id<1> id) {
    const size_t i=id[0]; const int e=i%panel, r=(i/panel)*R+(e/S)%R, h=(e/(R*S))%H, d=(e/(R*H*S))*S+e%S;
    packed[i]=r<rows?bf16(query[(size_t(r)*H+h)*D+d]):bf16(0.f);
  });
}
class QsaTrainedPrefillXmxK;
sycl::event qsa_trained_xmx_score(sycl::queue &q,const bf16 *query,const bf16 *keys,int rows,int pos,int nkeys,
                                 uint32_t *score,int pitch,int32_t *eligible) {
  constexpr int R=8,K=16,H=4,D=128,S=16,W=16;
  return q.parallel_for<QsaTrainedPrefillXmxK>(sycl::nd_range<2>({size_t((rows+R-1)/R),size_t((nkeys+K*W-1)/(K*W))*W},{1,W}),
      [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
        const int t=it.get_group(0),r0=t*R,n=(rows-r0<R?rows-r0:R);
        const int kb=it.get_global_id(1),b0=kb*K;
        if (b0==0)
#pragma unroll
          for(int r=0;r<R;++r) if(r<n) eligible[r0+r]=(pos+r0+r+1)/4;
        if(b0>=(pos+r0+n)/4) return;
        const bf16 *A=query+size_t(t)*R*D*H, *B=keys+size_t(kb)*K*D;
        esimd::simd<float,R*K> c0(0.f), c1(0.f), c2(0.f), c3(0.f);
#pragma unroll
        for(int d=0;d<D/S;++d) {
          const auto b=esimd::block_load<bf16,K*S>(B+d*K*S);
          const bf16 *a=A+d*H*R*S;
          c0=xmx::dpas<8,8,float,float,bf16,bf16>(c0,b,esimd::block_load<bf16,R*S>(a+0*R*S));
          c1=xmx::dpas<8,8,float,float,bf16,bf16>(c1,b,esimd::block_load<bf16,R*S>(a+1*R*S));
          c2=xmx::dpas<8,8,float,float,bf16,bf16>(c2,b,esimd::block_load<bf16,R*S>(a+2*R*S));
          c3=xmx::dpas<8,8,float,float,bf16,bf16>(c3,b,esimd::block_load<bf16,R*S>(a+3*R*S));
        }
        esimd::simd<float,R*K> sums=((esimd::max(c0,0.f)+esimd::max(c1,0.f))+esimd::max(c2,0.f))+esimd::max(c3,0.f);
        const esimd::simd<uint32_t,K> index(0,1);
#pragma unroll
        for(int r=0;r<R;++r) if(r<n) {
          const int count=(pos+r0+r+1)/4-b0;
          auto *dst=score+size_t(r0+r)*pitch+b0;
          esimd::simd<float,K> fs=sums.template select<K,1>(r*K);
          const esimd::simd<uint32_t,K> bits=fs.template bit_cast_view<uint32_t>();
          if(count>=K) esimd::block_store<uint32_t,K>(dst,bits);
          else if(count>0) esimd::scatter<uint32_t,K>(dst,index*4u,bits,index<uint32_t(count));
        }
      });
}


// The trained QSA decode tree scores on fp16 DPAS (trained_qsa_device.cpp index_scores_tile<Half, Tree>'s values up
// to fp32 summation order). query fp32 [rows][4][128]; pool16 fp16 [slots][pitch][128]; scores [rows][pitch] fp32 bits.
class QsaTrainedDecXmxK;
sycl::event qsa_trained_dec_xmx_score(sycl::queue &q, const float *query, const sycl::half *pool16, const int32_t *rec, int stride,
                                      int layout, int rows, int pitch, int bound, uint32_t *scores, int32_t *eligible) {
  constexpr int H = 4, D = 128, T = 8, NB = 16, KS = 16, MT = 8, TPT = 4;  // + tiles per thread  // heads, dims, threads, blocks per thread, K step, M tiles (16 rows x 4 / 8)
  constexpr int kTileH = 8 * KS;                                   // halfs per A operand (8 pairs x 16 dims)
  constexpr uint32_t kSlm = uint32_t(D / KS) * MT * 2 * kTileH * 2; // [kk][t][hi|lo][8][16] halfs = 32 KiB
  const int segments = seg_count(rows, layout);
  const int wgs = (bound + T * NB * TPT - 1) / (T * NB * TPT);
  return q.parallel_for<QsaTrainedDecXmxK>(sycl::nd_range<2>({size_t(segments), size_t(wgs) * T}, {1, T}), [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
    esimd::slm_init<kSlm>();
    const int sgi = int(it.get_group(0)), tid = int(it.get_local_id(1));
    int rseg, nseg;
    seg_span(layout, rows, sgi, rseg, nseg);
    const int start = rec[sgi * stride + kSegPos], slot = rec[sgi * stride + kSegSlot];
    const int nmax = start / 4;
    const int n = nseg < 16 ? nseg : 16;
    const int mt = (n * H + 7) / 8;
    if (eligible && it.get_group(1) == 0 && tid == 0)  // tree steps (null: the chains nblk is index_blocks)
      for (int r = 0; r < n; ++r) eligible[rseg + r] = nmax;
    // stage: thread tid = M tile tid (rows 2 tid, 2 tid + 1; pair i = (row - 2 tid) * 4 + head)
    if (tid < mt) {
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int row = 2 * tid + i / 4, head = i % 4;
        esimd::simd<float, D> qv = 0.f;
        if (row < n) qv = esimd::block_load<float, D>(query + (size_t(rseg + row) * H + head) * D);
        esimd::simd<sycl::half, D> hi = qv;
        esimd::simd<sycl::half, D> lo = esimd::simd<float, D>(qv - esimd::simd<float, D>(hi));
#pragma unroll
        for (int kk = 0; kk < D / KS; ++kk) {
          const uint32_t base = uint32_t(((kk * MT + tid) * 2) * kTileH + i * KS) * 2;
          esimd::slm_block_store<sycl::half, KS>(base, hi.select<KS, 1>(kk * KS));
          esimd::slm_block_store<sycl::half, KS>(base + kTileH * 2, lo.select<KS, 1>(kk * KS));
        }
      }
    }
    esimd::barrier();
    for (int tt = 0; tt < TPT; ++tt) {
    const int b0 = ((int(it.get_group(1)) * TPT + tt) * T + tid) * NB;
    if (b0 >= nmax) return;
    // B: 16 keys x 128 dims, per K step one transposed [16 keys][8 dwords] load -> [8 dim pairs][16 keys]
    const uint32_t *base = reinterpret_cast<const uint32_t *>(pool16 + size_t(slot) * pitch * D);
    esimd::simd<uint32_t, (D / 2) * NB> bk;
#pragma unroll
    for (int kk = 0; kk < D / KS; ++kk)
      bk.select<8 * NB, 1>(kk * 8 * NB) = esimd::load_2d<uint32_t, 8, NB, 1, true, false>(base, D * 2 - 1, pitch - 1, D * 2 - 1, kk * 8, b0);
    const int cnt = nmax - b0 < NB ? nmax - b0 : NB;
    const esimd::simd<uint32_t, NB> idx(0, 1);
    for (int t = 0; t < mt; ++t) {
      esimd::simd<float, 8 * NB> acc = 0.f;
#pragma unroll
      for (int kk = 0; kk < D / KS; ++kk) {
        const uint32_t ab = uint32_t(((kk * MT + t) * 2) * kTileH) * 2;
        const esimd::simd<sycl::half, kTileH> ahi = esimd::slm_block_load<sycl::half, kTileH>(ab);
        const esimd::simd<sycl::half, kTileH> alo = esimd::slm_block_load<sycl::half, kTileH>(ab + kTileH * 2);
        const esimd::simd<sycl::half, 2 * 8 * NB> bh = bk.select<8 * NB, 1>(kk * 8 * NB).bit_cast_view<sycl::half>();
        acc = xmx::dpas<8, 8, float, float, sycl::half, sycl::half>(acc, bh, ahi);
        acc = xmx::dpas<8, 8, float, float, sycl::half, sycl::half>(acc, bh, alo);
      }
#pragma unroll
      for (int ri = 0; ri < 2; ++ri) {
        const int row = 2 * t + ri;
        if (row >= n) break;
        esimd::simd<float, NB> sc = esimd::max(esimd::simd<float, NB>(acc.select<NB, 1>((ri * 4 + 0) * NB)), esimd::simd<float, NB>(0.f)) + esimd::max(esimd::simd<float, NB>(acc.select<NB, 1>((ri * 4 + 1) * NB)), esimd::simd<float, NB>(0.f));
        sc = sc + esimd::max(esimd::simd<float, NB>(acc.select<NB, 1>((ri * 4 + 2) * NB)), esimd::simd<float, NB>(0.f));
        sc = sc + esimd::max(esimd::simd<float, NB>(acc.select<NB, 1>((ri * 4 + 3) * NB)), esimd::simd<float, NB>(0.f));
        uint32_t *dst = scores + size_t(rseg + row) * pitch + b0;
        const esimd::simd<uint32_t, NB> bits = sc.bit_cast_view<uint32_t>();
        if (cnt == NB) esimd::block_store<uint32_t, NB>(dst, bits);
        else esimd::scatter<uint32_t, NB>(dst, idx * 4u, bits, idx < uint32_t(cnt));
      }
    }
    }
  });
}

int qsa_select_chunk(int bound) {
  // Up to 16 chunk work-groups per row (one per 4,096 blocks at least), as wide as the cap
  // of 16 candidate lists allows.
  const int c = ((bound + kQsaMaxChunks - 1) / kQsaMaxChunks + 63) / 64 * 64;
  return std::min(kQsaChunk, std::max(kQsaMinChunk, c));
}

sycl::event qsa_select(sycl::queue &q, int rows, const uint32_t *score, int stride, const int32_t *nblk, int bound, const QsaScratch &sc,
                       sycl::event *merge, int chunk) {
  if (rows<1 || bound<1 || bound>kQsaMaxBlocks || stride<bound || !score || !nblk || !sc.sel || !sc.sel_n)
    throw std::invalid_argument("qsa_select: invalid rows, score bounds or output buffers");
  if (chunk <= 0) chunk = qsa_select_chunk(bound);
  if (chunk < kQsaMinChunk || chunk > kQsaPfChunk) throw std::invalid_argument("qsa_select: chunk out of range");
  const int nch = std::max(1, (bound + chunk - 1) / chunk);
  if (nch > kQsaMaxBlocks / kQsaChunk) throw std::invalid_argument("qsa_select: more blocks than the kernel supports");
  const bool direct = nch == 1;
  if (!direct && (!sc.cand_id || !sc.cand_key || !sc.cand_n))
    throw std::invalid_argument("qsa_select: missing multi-chunk candidate buffers");
  int32_t *sel = sc.sel, *sel_n = sc.sel_n, *cid = sc.cand_id, *cn = sc.cand_n;
  uint32_t *ckey = sc.cand_key;
  constexpr int K = kQsaTopBlocks, kCh = kQsaMaxBlocks / kQsaChunk;
  auto launch = [&](auto filt_t) {
    constexpr bool FILT = decltype(filt_t)::value;
    return q.submit([&](sycl::handler &h) {
    sycl::local_accessor<uint32_t, 1> hist(sycl::range<1>(512), h);
    sycl::local_accessor<int32_t, 1> sh(sycl::range<1>(8), h);
    sycl::local_accessor<uint32_t, 1> fkey(sycl::range<1>(FILT ? kSelFiltMax : 1), h);  // the pre-filter's candidates
    sycl::local_accessor<int32_t, 1> fidx(sycl::range<1>(FILT ? kSelFiltMax : 1), h);
    sycl::local_accessor<uint32_t, 1> fsh(sycl::range<1>(4), h);
    h.parallel_for<QsaSelChunkK<FILT>>(sycl::nd_range<1>(static_cast<size_t>(rows) * nch * kSelItems, kSelItems),
                                 [=](sycl::nd_item<1> it) {
      const int g = static_cast<int>(it.get_group(0)), r = g / nch, ch = g % nch;
      const int c0 = ch * chunk;
      const int n = sycl::clamp(nblk[r] - c0, 0, chunk);
      const uint32_t *keys = score + static_cast<size_t>(r) * stride + c0;
      SelSlm m{&hist[0], &sh[0]};
      int32_t *o = direct ? sel + r * K : cid + (r * kCh + ch) * K;
      int32_t *on = direct ? sel_n + r : cn + r * kCh + ch;
      const auto grp = it.get_group();
      const int li = static_cast<int>(it.get_local_id(0));
      // A provable pre-filter. The K-th largest key of every kSelStride-th key is <= the
      // K-th largest of all, so every key of the exact top-K (ties included) is >= it. The keys >= it go to SLM in index
      // order and the exact top-K runs on them only: the same set, ties to the lowest index, the same bits. Too many
      // candidates (heavy ties) fall back to the full select.
      bool filt = false;
      int nc = 0;
      if (FILT && n >= kSelFiltMin) {
        const int ns = n / kSelStride;
        topk_wg(
            it, m, ns, [](int) { return true; }, [&](int i) { return keys[i * kSelStride]; }, [&](int i) { return i; }, K, o, on);
        sycl::group_barrier(grp, sycl::memory_scope::device);
        uint32_t tmin = 0xFFFFFFFFu;
        for (int j = li; j < K; j += kSelItems) {
          const uint32_t kk = keys[o[j] * kSelStride];
          tmin = kk < tmin ? kk : tmin;
        }
        const uint32_t Ts = sycl::reduce_over_group(grp, tmin, sycl::minimum<uint32_t>());
        const int per = (n + kSelItems - 1) / kSelItems, i0 = sycl::min(n, li * per), i1 = sycl::min(n, i0 + per);
        int cnt = 0;
        for (int i = i0; i < i1; ++i) cnt += keys[i] >= Ts;
        int at = sycl::exclusive_scan_over_group(grp, cnt, sycl::plus<int>());
        nc = sycl::reduce_over_group(grp, cnt, sycl::plus<int>());
        filt = nc <= kSelFiltMax;
        if (filt)
          for (int i = i0; i < i1; ++i)
            if (keys[i] >= Ts) fkey[at] = keys[i], fidx[at] = i, ++at;
        sycl::group_barrier(grp, sycl::memory_scope::device);  // o's sample ids read, the candidates stored
      }
      auto kf = [&](int i) { return filt ? fkey[i] : keys[i]; };
      auto xf = [&](int i) { return filt ? fidx[i] : i; };
      const int nn = filt ? nc : n;
      if (!direct) {  // keep the candidates' keys too
        uint32_t *ok = ckey + (r * kCh + ch) * K;
        topk_wg(
            it, m, nn, [](int) { return true; }, kf, xf, K, o, on);
        sycl::group_barrier(grp);
        const int cnt = *on;
        for (int i = li; i < cnt; i += kSelItems) {
          const int b = o[i];
          ok[i] = keys[b];
          o[i] = c0 + b;
        }
      } else {
        topk_wg(
            it, m, nn, [](int) { return true; }, kf, [&](int i) { return c0 + xf(i); }, K, o, on);
      }
    });
    });
  };
  // the pre-filter runs in the chunked selects only (chunks of kSelFiltMin blocks or more); a one-chunk select is the
  // plain select
  const bool filt = nch > 1 && chunk >= kSelFiltMin;
  sycl::event e = filt ? launch(std::true_type{}) : launch(std::false_type{});
  if (direct) {
    if (merge) *merge = e;
    return e;
  }
  sycl::event e2 = q.submit([&](sycl::handler &h) {
    sycl::local_accessor<uint32_t, 1> hist(sycl::range<1>(512), h);
    sycl::local_accessor<int32_t, 1> sh(sycl::range<1>(8), h);
    h.parallel_for<QsaSelMergeK>(sycl::nd_range<1>(static_cast<size_t>(rows) * kSelItems, kSelItems),
                                 [=](sycl::nd_item<1> it) {
      const int r = static_cast<int>(it.get_group(0));
      const int32_t *cnr = cn + r * kCh;
      const uint32_t *kr = ckey + r * kCh * K;
      const int32_t *ir = cid + r * kCh * K;
      SelSlm m{&hist[0], &sh[0]};
      topk_wg(
          it, m, nch * K, [&](int i) { return (i % K) < cnr[i / K]; }, [&](int i) { return kr[i]; }, [&](int i) { return ir[i]; }, K, sel + r * K,
          sel_n + r);
    });
  });
  if (merge) *merge = e2;
  return e;
}

namespace {

// ---- select of a prefill batch by page maxima (qsa_rows with XEN_QSA_PFSEL): one work-group per row, the same
// selection as qsa_select (an exact top-512, ties to the lowest block, ascending). A row of n <= kSelPageMin blocks:
// the plain select. Past it: T = the 512th largest of the row's page maxima (gmax from score_rows; the last page's from
// the row's own blocks). At least 512 pages hold a key >= T, so the 512th largest key is >= T, and every key >= T sits in
// a page whose maximum is >= T: the exact top-512 of those keys (gathered in block order) is the row's. Too many of
// them (heavy ties): kQsaPfChunk-block chunks, each an exact top-512 of its keys >= T, then their merge (the chunked
// select's form).
class QsaSelRowsK;
constexpr int kSelPageMin = 16384;  // blocks (64K tokens): past it a row selects by page maxima
sycl::event sel_rows(sycl::queue &q, int rows, const uint32_t *score, int stride, const uint32_t *gmax, const int32_t *nblk, const QsaScratch &sc) {
  constexpr int K = kQsaTopBlocks, G = kQsaPageBlocks, C = kQsaPfChunk, kCh = kQsaMaxBlocks / kQsaChunk;
  static_assert(kQsaMaxBlocks / C <= kCh, "the fallback's chunk lists fit the candidate buffers");
  int32_t *sel = sc.sel, *sel_n = sc.sel_n, *cid = sc.cand_id, *cn = sc.cand_n;
  uint32_t *ckey = sc.cand_key;
  return q.submit([&](sycl::handler &h) {
    sycl::local_accessor<uint32_t, 1> hist(sycl::range<1>(512), h);
    sycl::local_accessor<int32_t, 1> sh(sycl::range<1>(8), h);
    sycl::local_accessor<uint32_t, 1> fkey(sycl::range<1>(kSelFiltMax), h);
    sycl::local_accessor<int32_t, 1> fidx(sycl::range<1>(kSelFiltMax), h);
    h.parallel_for<QsaSelRowsK>(sycl::nd_range<1>(static_cast<size_t>(rows) * kSelItems, kSelItems), [=](sycl::nd_item<1> it) {
      const int r = static_cast<int>(it.get_group(0)), n = nblk[r];
      const uint32_t *keys = score + static_cast<size_t>(r) * stride;
      SelSlm m{&hist[0], &sh[0]};
      int32_t *o = sel + r * K, *on = sel_n + r;
      const auto grp = it.get_group();
      const int li = static_cast<int>(it.get_local_id(0));
      if (n <= kSelPageMin) {
        topk_wg(
            it, m, n, [](int) { return true; }, [&](int i) { return keys[i]; }, [](int i) { return i; }, K, o, on);
        return;
      }
      const int ng = (n + G - 1) / G;
      const uint32_t *gm_r = gmax + static_cast<size_t>(r) * (stride / G);
      uint32_t lmax = 0;  // the last page's maximum over the row's own blocks
      for (int b = (ng - 1) * G; b < n; ++b) lmax = keys[b] > lmax ? keys[b] : lmax;
      auto gm = [&](int i) { return i == ng - 1 ? lmax : gm_r[i]; };
      topk_wg(
          it, m, ng, [](int) { return true; }, gm, [](int i) { return i; }, K, o, on);  // o: the pages, for now
      sycl::group_barrier(grp, sycl::memory_scope::device);
      uint32_t tmin = 0xFFFFFFFFu;
      for (int j = li; j < K; j += kSelItems) {
        const uint32_t v = gm(o[j]);
        tmin = v < tmin ? v : tmin;
      }
      const uint32_t T = sycl::reduce_over_group(grp, tmin, sycl::minimum<uint32_t>());
      const int per = (ng + kSelItems - 1) / kSelItems, g0 = sycl::min(ng, li * per), g1 = sycl::min(ng, g0 + per);
      int cnt = 0;
      for (int g = g0; g < g1; ++g)
        if (gm(g) >= T)
          for (int b = g * G, e = sycl::min(n, b + G); b < e; ++b) cnt += keys[b] >= T;
      int at = sycl::exclusive_scan_over_group(grp, cnt, sycl::plus<int>());
      const int nc = sycl::reduce_over_group(grp, cnt, sycl::plus<int>());
      if (nc <= kSelFiltMax) {
        for (int g = g0; g < g1; ++g)
          if (gm(g) >= T)
            for (int b = g * G, e = sycl::min(n, b + G); b < e; ++b)
              if (keys[b] >= T) fkey[at] = keys[b], fidx[at] = b, ++at;
        sycl::group_barrier(grp, sycl::memory_scope::device);  // the candidates stored, o's pages read
        topk_wg(
            it, m, nc, [](int) { return true; }, [&](int i) { return fkey[i]; }, [&](int i) { return fidx[i]; }, K, o, on);
        return;
      }
      const int nch = (n + C - 1) / C;
      uint32_t *ck = ckey + static_cast<size_t>(r) * kCh * K;
      int32_t *ci = cid + static_cast<size_t>(r) * kCh * K, *cc = cn + r * kCh;
      for (int ch = 0; ch < nch; ++ch) {
        const int c0 = ch * C, nn = sycl::min(C, n - c0);
        topk_wg(
            it, m, nn, [&](int i) { return keys[c0 + i] >= T; }, [&](int i) { return keys[c0 + i]; }, [](int i) { return i; }, K, ci + ch * K, cc + ch);
        sycl::group_barrier(grp, sycl::memory_scope::device);
        for (int i = li; i < cc[ch]; i += kSelItems) {
          const int b = ci[ch * K + i];
          ck[ch * K + i] = keys[c0 + b];
          ci[ch * K + i] = c0 + b;
        }
        sycl::group_barrier(grp, sycl::memory_scope::device);
      }
      topk_wg(
          it, m, nch * K, [&](int i) { return (i % K) < cc[i / K]; }, [&](int i) { return ck[i]; }, [&](int i) { return ci[i]; }, K, o, on);
    });
  });
}

// XEN_PF_ATTN2 (default 0 = off), the prefill attention of the chunk's whole 64-row batches of dense rows (every row
// of the batch sees at most kQsaTopBlocks complete blocks: positions <= 4 x kQsaTopBlocks + 2), not while a graph
// records (bound), not with the split by tokens or the decode's tiling:
//   1: qsa_dense_x (qsa_fa.cpp: K / V of a tile staged once in SLM per 16 rows, attn's arithmetic per row) + merge:
//      bit-identical to 0 (the same partials, the same merge).
//   2: one causal flash attention (qsa_dense_fa, gqa_fa.cpp: 16 / 32-row blocks, one online softmax per row, the gate
//      fused) instead of attn + merge. Another fp32 order: NOT bit-identical.
//   3: 2, and the other rows, after every batch's select, on qsa_sparse_fa (qsa_fa.cpp: one work-group per row and kv
//      head over the row's selection, no partials, no merge). NOT bit-identical.
// Read at every call (host, once per layer), so a setenv before the first prefill takes effect.
// XEN_PF_ATTN2_QB: qsa_dense_fa's rows per work-group (16 or 32, default 32).
int pf_attn2_mode() {
  const char *e = std::getenv("XEN_PF_ATTN2");
  return e ? std::atoi(e) : 0;
}
// qsa_dense_x's rows per call: its partials (kQsaDenseXG groups per row and kv head) fit the batch's attn partials
// (kQsaRowsBatch rows x kT tiles, qsa_rows' scratch part)
constexpr int kDenseXRows = kQsaRowsBatch * kT / kQsaDenseXG / 16 * 16;
static_assert(kDenseXRows >= 64 && kDenseXRows % kM == 0, "whole 16-row blocks, the merge's words on a row slice");
int pf_attn2_qb() {
  const char *b = std::getenv("XEN_PF_ATTN2_QB");
  return b && std::atoi(b) == 16 ? 16 : 32;
}

// ---- attention: one work-group per (row, kv head, 64-token tile of the row's selection).
// 16 items x 16 dims: each K / V byte is read once; partial q.k per item, summed in SLM in item
// order; softmax per head over the tile; P V per item; (o, max, sum) per head to `part`.
// kLines (int8 K, six q heads per kv head = four cards; decode steps and the prefill's tile groups, TPW > 1): the
// scores' K by whole cache lines. An item takes a quarter of the dims (64 bytes = one line per token) of a quarter of
// the tile's tokens and computes that quarter's four 16-dim partials; the partials are then summed over the 16 dim
// groups in the same order as without kLines, so every score has the same bits, and the tile needs two barriers for
// its scores instead of eight.
// SPLIT (the split by tokens, qsa.hpp): the work-group's tokens are this card's half of the row's selection (the
// positions t with t % 2 == kv_side(), in selection order), read from the half pages (row (t % 64) / 2) or, for a tree
// row's path, from the step area; the scores' K by cache lines at G = 12 too.
// kChain (SPLIT with kLines): an item chains its quarter's four dim groups on one DPAS accumulator and stores one
// partial per (16 tokens, dims quarter) instead of four; the softmax item of a head then sums the four quarters of its
// 64 scores itself. A quarter of the SLM traffic and no score region: the work-group holds 16 KB of SLM instead of 55
// (two work-groups of that size filled a core's SLM, so half the threads idled), one barrier less per tile. The sums
// associate differently from the unchained form: the split's own bits (it shares none with the heads split), the same
// in every instance of it (decode, trees, prefill).
// kWhole (SPLIT, TPW = kQsaSplitPfTiles: the prefill's instance): the work-group walks every tile of the row's half, so
// its running state is the row's final one and goes straight to the pair, in merge_send's message layout: an own
// head's (o, max, sum) to sc.pend, a partner's head's to its inbox slot (sc.pair, sc.pair_parity). No partials are
// stored and no fold is launched; pair_combine follows.
template <QsaKv KV, int G, int TPW, bool TREE, bool SPLIT, bool LINES>
class QsaAttnK;

// The pair's mailbox slot of (parity, row, q head h of the receiver's hq own heads), in words (qsa.hpp, QsaPairMail).
inline size_t pair_slot(int parity, int rows_max, int row, int hq, int h) {
  return ((static_cast<size_t>(parity) * rows_max + row) * hq + h) * kQsaPairWords;
}

// TPW tiles per work-group, walked in order with an online softmax (one partial per TPW tiles:
// the merge reads ceil(tiles / TPW) partials). TPW 1 is the decode's shape and its bits (alpha = 0, beta = 1 exactly).
// TREE: a tree row's counts from its virtual position, its path's tokens >= p0 at its ancestors'
// row slots (decode only: TPW 1).
// LINES: kLines at 12 q heads per kv head too (the heads split's decode at few rows, attn_kv_g): the same bits (above).
template <QsaKv KV, int G, int TPW = 1, bool TREE = false, bool SPLIT = false, bool LINES = false>
sycl::event attn(sycl::queue &q, const QsaShape &s, int rows, const QsaCache &c, const SegW &sw, const QsaScratch &sc) {
  constexpr bool I8 = KV != QsaKv::bf16;  // int8 K codes (V int8 or int4) + per-token scales
  constexpr bool V4 = KV == QsaKv::i8v4;  // V as int4 codes, two per byte
  constexpr int kI = 16, kE = I8 ? 1 : 2;
  constexpr int kTokOff = 0, kKsOff = kTokOff + kTile, kVsOff = kKsOff + kTile;            // floats / ints
  constexpr bool kLines = I8 && (G <= 8 || SPLIT || LINES);  // the scores' K by cache lines (above): decode steps and the prefill's tile groups
  constexpr int kLq = 4;                               // kLines: an item = 1 / kLq of the dims x 1 / kLq of the tile's tokens
  constexpr int kSubs = kTile / 16;
  static_assert(kI == kLq * kLq && kD == kLq * 64 && kSubs == kLq, "kLines: 16 items = 4 dim quarters (a 64-byte line each) x 4 x 16 tokens");
  constexpr bool kChain = kLines && SPLIT;             // a quarter's dim groups chained on one accumulator (above)
  // partial dots: [dim group][head][token]; kLines: [sub][dim group][head][token]; kChain: [sub][dims quarter][head][token]
  constexpr int kSpOff = kVsOff + kTile, kSpN = (kChain ? kSubs * kLq : kLines ? kSubs * kI : kI) * G * 16 + 16;
  // the scores [head][token] (kChain: none, the softmax items sum the partials), then P
  constexpr int kScOff = kSpOff + kSpN, kPvOff = kScOff + (kChain ? 0 : G * kTile), kMlOff = kPvOff + G * kTile;
  constexpr int kAlOff = kMlOff + 2 * G + 16;  // the online softmax's per-head rescale of o
  constexpr int kSlm = (kAlOff + 16) * 4;
  constexpr bool kWhole = SPLIT && TPW == kQsaSplitPfTiles;  // the row's whole half in one work-group (above)
  constexpr int kOwn = G / 2;                                // kWhole: the card's own q heads of the kv head's G
  constexpr int kTG = kWhole ? 1 : (kT + TPW - 1) / TPW;     // tile groups per (row, kv head)
  const int aq = s.attn_hq(), hkv = s.hkv();
  const int side = s.kv_side(), tree_row0 = c.tree_row0;  // SPLIT
  if (kWhole && (s.hq() != kOwn || hkv != 1)) throw std::invalid_argument("qsa attention: the split's prefill instance takes one kv head and half its q heads per card");
  [[maybe_unused]] float *pend = sc.pend;  // kWhole: the pair's states
  [[maybe_unused]] uint32_t *peer_inbox = sc.pair.peer_inbox;
  [[maybe_unused]] const int pair_rows = sc.pair.rows_max, pair_parity = sc.pair_parity;
  const uint8_t *kp = c.k, *vp = c.v;
  const float *ksp = c.ks, *vsp = c.vs;
  const int32_t *pages0 = c.pages, *sel = sc.sel, *sel_n = sc.sel_n, *rec = sw.rec;
  const int slot_pages = c.slot_pages, rstride = sw.stride, seg_rows = sw.seg_rows;
  const bf16 *qb = sc.q;
  float *part = sc.part;
  static_assert(!TREE || TPW == 1, "tree rows run in decode steps (one tile per work-group)");
  static_assert(!kWhole || kQsaSplitSel <= TPW * kTile, "kWhole: one work-group holds the half's tiles");
  return q.parallel_for<QsaAttnK<KV, G, TPW, TREE, SPLIT, LINES>>(
      sycl::nd_range<3>({static_cast<size_t>(rows), static_cast<size_t>(hkv), static_cast<size_t>(kTG) * kI}, {1, 1, kI}),
      [=](sycl::nd_item<3> it) SYCL_ESIMD_KERNEL {
        esimd::slm_init<kSlm>();
        // a (row, kv head, tile group) grid: the ids come from the launch, not from divisions by the run-time head count in every item
        const int r = static_cast<int>(it.get_group(0)), kvh = static_cast<int>(it.get_group(1)), tg = static_cast<int>(it.get_group(2));
        const int i = static_cast<int>(it.get_local_id(2));
        // nblk <= 512: the selection is every block (select would write 0 .. nblk - 1), so token
        // lt of the selection is position lt and sel is not read (many-row batches skip select).
        const SegRow srw = seg_row(rec, rstride, seg_rows, r);
        const int32_t *pages = pages0 + static_cast<size_t>(srw.slot) * slot_pages;
        TreeRow tr{srw.pos, srw.j, kAncIdentity, false};
        if constexpr (TREE) tr = tree_row(rec, rstride, srw);
        const int p = tr.vp, nblk = (p + 1) / kQsaCompress, p0 = srw.pos - srw.j;
        const bool every = nblk <= kQsaTopBlocks;
        const int nsel = every ? nblk : sel_n[r];
        const int tail = p + 1 - nblk * kQsaCompress;  // the open block's tokens 4 nblk .. p
        // SPLIT: two of each selected block's four tokens (4 b + side, 4 b + side + 2), then the tail's of this side
        const int ntok = SPLIT ? 2 * nsel + (tail - side + 1) / 2 : nsel * kQsaCompress + tail;
        // (kWhole: a row without a token on this side - position 0 on side 1 - still sends its empty states, max -inf,
        // sum 0, o 0: the partner's combine waits for them)
        if (!kWhole && tg * TPW * kTile >= ntok) return;
        auto so = [](int f) SYCL_ESIMD_FUNCTION { return static_cast<uint32_t>(f * 4); };
        // the DPAS split: 12 heads = 8 + 4 rows; 8 heads (Qwen4) = one 8-row call; 6 heads (TP4) = one 8-row call,
        // rows 6-7 zero (a DPAS row's sums do not depend on the other rows: each head's bits are the 12-head kernel's)
        static_assert(G == 12 || G == 8 || G == 6, "attention DPAS split: 8 + 4 heads, 8, or 6 in 8 rows");
        constexpr int kQA = G > 8 ? G : 8;  // A operand rows
        // q of this item's dims, [head][dims]: its 16-dim group, or (kLines) its quarter of the dims = four groups
        constexpr int kQd = kLines ? kD / kLq : 16;
        esimd::simd<bf16, G * kQd> qi;
#pragma unroll
        for (int h = 0; h < G; ++h)
          qi.template select<kQd, 1>(h * kQd) =
              esimd::block_load<bf16, kQd>(qb + (static_cast<size_t>(r) * aq + kvh * G + h) * kD + (kLines ? (i % kLq) * kQd : i * 16));
        // the scores' A operand: [head][16 dims] of q's dim group d4 of qi (rows past G stay zero)
        auto q_group = [&](int d4) SYCL_ESIMD_FUNCTION {
          esimd::simd<bf16, kQA * 16> a(0.f);
#pragma unroll
          for (int h = 0; h < G; ++h) a.template select<16, 1>(h * 16) = qi.template select<16, 1>(h * kQd + d4 * 16);
          return a;
        };
        esimd::simd<float, 128> o8(0.f);
        esimd::simd<float, 64> o4(0.f);
        float Mrun = -INFINITY, Lrun = 0.f;  // item i < G: head i's running max and sum over the group's tiles
#pragma unroll 1
        for (int tt = 0; tt < TPW; ++tt) {
        const int tile = tg * TPW + tt;
        const int t0 = tile * kTile;
        if (t0 >= ntok) break;
        const int nt = ntok - t0 < kTile ? ntok - t0 : kTile;
        if (tt > 0) esimd::barrier();  // the previous tile's SLM reads are done
        // token slots of the tile (dead slots repeat the last token)
        {
          constexpr int kPer = kTile / kI;
          esimd::simd<int32_t, kPer> sl;
          esimd::simd<float, kPer> kss(1.f), vss(1.f);
#pragma unroll
          for (int j = 0; j < kPer; ++j) {
            int t = i * kPer + j;
            t = t < nt ? t : nt - 1;
            const int lt = t0 + t;
            int slot;
            if constexpr (SPLIT) {
              const int blk = lt / 2;  // the selection's block (lt < 2 nsel), else the tail
              const int tok = lt < 2 * nsel ? (every ? blk : sel[r * kQsaTopBlocks + blk]) * kQsaCompress + side + 2 * (lt & 1)
                                            : nblk * kQsaCompress + side + 2 * (lt - 2 * nsel);
              if (TREE && tr.tree && tok >= p0)  // a tree row's path: its ancestor's row in the step area
                slot = tree_row0 + ((r - srw.j) + anc_row(tr.anc, tok - p0)) * hkv + kvh;
              else
                slot = (pages[tok / kQsaPage] * hkv + kvh) * (kQsaPage / 2) + (tok % kQsaPage) / 2;
            } else {
              int tok = every                       ? lt
                        : lt < nsel * kQsaCompress ? sel[r * kQsaTopBlocks + lt / kQsaCompress] * kQsaCompress + (lt % kQsaCompress)
                                                   : nblk * kQsaCompress + (lt - nsel * kQsaCompress);
              if constexpr (TREE) tok = tok >= p0 ? p0 + anc_row(tr.anc, tok - p0) : tok;  // the path's row slot
              slot = (pages[tok / kQsaPage] * hkv + kvh) * kQsaPage + (tok % kQsaPage);
            }
            sl[j] = slot;
            if constexpr (I8) {
              kss[j] = ksp[slot];
              if constexpr (!V4) vss[j] = vsp[slot];  // int8-v4: per 16-dim slot, applied per item in P V
            }
          }
          esimd::slm_block_store<int32_t, kPer>(so(kTokOff + i * kPer), sl);
          esimd::slm_block_store<float, kPer>(so(kKsOff + i * kPer), kss);
          esimd::slm_block_store<float, kPer>(so(kVsOff + i * kPer), vss);
        }
        esimd::barrier();
        // int8 codes widen to bf16 exactly (|code| <= 127 has <= 7 significant bits)
        auto row16b = [&](const uint8_t *base, int slot) SYCL_ESIMD_FUNCTION {
          const uint8_t *src = base + (static_cast<size_t>(slot) * kD + i * 16) * kE;
          esimd::simd<bf16, 16> v;
          if constexpr (I8) {
            esimd::simd<uint8_t, 16> raw = esimd::block_load<uint8_t, 16>(src);
            const esimd::simd<int8_t, 16> sb = raw.template bit_cast_view<int8_t>();
            const esimd::simd<float, 16> f = sb;
            v = f;
          } else {
            v = esimd::block_load<bf16, 16>(reinterpret_cast<const bf16 *>(src));
          }
          return v;
        };
        // 16 tokens' rows (this item's 16 dims each) as B operand values: int8 codes widen as one
        // 256-element batch (exact)
        auto tile16 = [&](const uint8_t *base, esimd::simd<int32_t, 16> sl) SYCL_ESIMD_FUNCTION {
          esimd::simd<bf16, 256> out;
          if constexpr (I8) {
            esimd::simd<uint8_t, 256> raw;
#pragma unroll
            for (int tl = 0; tl < 16; ++tl)
              raw.template select<16, 1>(tl * 16) = esimd::block_load<uint8_t, 16>(base + static_cast<size_t>(sl[tl]) * kD + i * 16);
            esimd::simd<int8_t, 256> sb = raw.template bit_cast_view<int8_t>();
            const esimd::simd<float, 256> f = sb;
            out = f;
          } else {
#pragma unroll
            for (int tl = 0; tl < 16; ++tl) out.template select<16, 1>(tl * 16) = row16b(base, sl[tl]);
          }
          return out;
        };
        // V's tile: int4 codes (V4) = 8 bytes of this item's 16 dims per token, one 32-dword gather; nibbles widen
        // exactly (|code| <= 7) to the same [token][dim] order as tile16's
        auto tile16v = [&](esimd::simd<int32_t, 16> sl) SYCL_ESIMD_FUNCTION {
          if constexpr (V4) {
            esimd::simd<uint32_t, 32> off;
            const esimd::simd<uint32_t, 16> rb = esimd::simd<uint32_t, 16>(sl) * static_cast<uint32_t>(kD / 2) + static_cast<uint32_t>(i * 8);
            off.template select<16, 2>(0) = rb;
            off.template select<16, 2>(1) = rb + 4u;
            esimd::simd<uint32_t, 32> raw = esimd::gather<uint32_t, 32>(reinterpret_cast<const uint32_t *>(vp), off);
            const esimd::simd<int8_t, 128> sb = raw.template bit_cast_view<int8_t>();
            const esimd::simd<int32_t, 128> w = sb;  // sign-extended bytes
            const esimd::simd<int32_t, 128> l4 = w & 0xF;
            const esimd::simd<float, 128> lo = l4 - ((l4 & 8) << 1), hi = w >> 4;
            esimd::simd<bf16, 256> out;
            out.template select<128, 2>(0) = esimd::simd<bf16, 128>(lo);
            out.template select<128, 2>(1) = esimd::simd<bf16, 128>(hi);
            return out;
          } else {
            return tile16(vp, sl);
          }
        };
        const float kmul = 1.f / 16.f;  // 1 / sqrt(256)
        // ---- scores ----
        // Partial q.k of 16 dims x 16 tokens on DPAS: B = K^T (16 dims x 16 tokens, VNNI: dword (dim pair p, token t)
        // at p * 16 + t = a transpose of the K rows' dwords), A = q of 8 + 4 heads (6: one 8-row call). Products are
        // exact (bf16 x bf16-exact K), sums fp32.
        // (c8, c4) += the partial of kb (16 tokens x 16 dims) and a: heads 0-7 in c8, 8-11 in c4 (G = 12)
        auto add_partial = [&](esimd::simd<float, 128> &c8, esimd::simd<float, 64> &c4, esimd::simd<bf16, 256> kb,
                               esimd::simd<bf16, kQA * 16> a) SYCL_ESIMD_FUNCTION {
          esimd::simd<uint32_t, 128> bd;
          {
            esimd::simd<uint32_t, 128> kd = kb.template bit_cast_view<uint32_t>();
#pragma unroll
            for (int pp = 0; pp < 8; ++pp) bd.template select<16, 1>(pp * 16) = kd.template select<16, 8>(pp);
          }
          const esimd::simd<bf16, 256> bk = bd.template bit_cast_view<bf16>();
          const esimd::simd<bf16, 128> a8 = a.template select<128, 1>(0);
          c8 = xmx::dpas<8, 8, float, float, bf16, bf16>(c8, bk, a8);
          if constexpr (G > 8) {
            const esimd::simd<bf16, 64> a4 = a.template select<64, 1>(128);
            c4 = xmx::dpas<8, 4, float, float, bf16, bf16>(c4, bk, a4);
          }
        };
        // the heads' rows [head][token] of an accumulator pair
        auto head_rows = [&](esimd::simd<float, 128> &c8, esimd::simd<float, 64> &c4) SYCL_ESIMD_FUNCTION {
          esimd::simd<float, G * 16> sp;
          if constexpr (G > 8) {
            sp.template select<128, 1>(0) = c8;
            sp.template select<64, 1>(128) = c4;
          } else {
            sp = c8.template select<G * 16, 1>(0);
          }
          return sp;
        };
        auto partial = [&](esimd::simd<bf16, 256> kb, esimd::simd<bf16, kQA * 16> a) SYCL_ESIMD_FUNCTION {
          esimd::simd<float, 128> c8(0.f);
          esimd::simd<float, 64> c4(0.f);
          add_partial(c8, c4, kb, a);
          return head_rows(c8, c4);
        };
        // item i sums outputs [i G, i G + G) of sub's (h, tl) over the 16 dim groups' partials at sp0, in group order
        auto sum_scores = [&](int sub, int sp0) SYCL_ESIMD_FUNCTION {
          esimd::simd<float, 16> acc(0.f);
#pragma unroll
          for (int dg = 0; dg < kI; ++dg) acc += esimd::slm_block_load<float, 16>(so(sp0 + dg * G * 16 + i * G));
          const esimd::simd<float, 16> ks = esimd::slm_block_load<float, 16>(so(kKsOff + sub * 16));
#pragma unroll
          for (int j = 0; j < G; ++j) {
            const int o = i * G + j, h = o / 16, tl = o % 16;
            float sv = acc[j] * kmul;
            if constexpr (I8) sv *= static_cast<float>(ks[tl]);
            esimd::slm_scalar_store<float>(so(kScOff + h * kTile + sub * 16 + tl), sv);
          }
        };
        // kChain: q head h's scores of the tile: per 16 tokens the four quarters' partials in dims order, then the
        // tokens' scales
        auto head_scores = [&](int h) SYCL_ESIMD_FUNCTION {
          esimd::simd<float, kTile> sv;
#pragma unroll
          for (int sub = 0; sub < kSubs; ++sub) {
            esimd::simd<float, 16> acc(0.f);
#pragma unroll
            for (int dq = 0; dq < kLq; ++dq) acc += esimd::slm_block_load<float, 16>(so(kSpOff + (sub * kLq + dq) * G * 16 + h * 16));
            sv.template select<16, 1>(sub * 16) = acc * kmul * esimd::slm_block_load<float, 16>(so(kKsOff + sub * 16));
          }
          return sv;
        };
        if constexpr (kLines) {
          // item = (the 16 tokens of sub ts, dims quarter dq): one 64-byte line of each token's K row, then its four dim groups
          const int ts = i / kLq, dq = i % kLq;
          if (ts * 16 < nt) {
            const esimd::simd<int32_t, 16> sl = esimd::slm_block_load<int32_t, 16>(so(kTokOff + ts * 16));
            esimd::simd<uint8_t, 16 * 64> lines;  // [token][64 dims]
#pragma unroll
            for (int tl = 0; tl < 16; ++tl)
              lines.template select<64, 1>(tl * 64) = esimd::block_load<uint8_t, 64>(kp + static_cast<size_t>(sl[tl]) * kD + dq * 64);
            [[maybe_unused]] esimd::simd<float, 128> c8(0.f);  // kChain: the quarter's sums over its four dim groups
            [[maybe_unused]] esimd::simd<float, 64> c4(0.f);
#pragma unroll
            for (int d4 = 0; d4 < kLq; ++d4) {
              const int dg = dq * kLq + d4;
              esimd::simd<uint8_t, 256> raw;  // [token][the group's 16 dims]
#pragma unroll
              for (int tl = 0; tl < 16; ++tl) raw.template select<16, 1>(tl * 16) = lines.template select<16, 1>(tl * 64 + d4 * 16);
              const esimd::simd<int8_t, 256> codes = raw.template bit_cast_view<int8_t>();
              const esimd::simd<float, 256> f = codes;
              if constexpr (kChain)
                add_partial(c8, c4, esimd::simd<bf16, 256>(f), q_group(d4));
              else
                esimd::slm_block_store<float, G * 16>(so(kSpOff + (ts * kI + dg) * G * 16), partial(esimd::simd<bf16, 256>(f), q_group(d4)));
            }
            if constexpr (kChain) esimd::slm_block_store<float, G * 16>(so(kSpOff + (ts * kLq + dq) * G * 16), head_rows(c8, c4));
          }
          esimd::barrier();
          if constexpr (!kChain) {  // (kChain: the softmax items take the sums)
#pragma unroll
            for (int sub = 0; sub < kSubs; ++sub)
              if (sub * 16 < nt) sum_scores(sub, kSpOff + sub * kI * G * 16);
            esimd::barrier();
          }
        } else {
          // 16 tokens at a time: every item its 16 dims of them
#pragma unroll 1
          for (int sub = 0; sub < kSubs; ++sub) {
            if (sub * 16 >= nt) break;
            const esimd::simd<int32_t, 16> sl = esimd::slm_block_load<int32_t, 16>(so(kTokOff + sub * 16));
            esimd::slm_block_store<float, G * 16>(so(kSpOff + i * G * 16), partial(tile16(kp, sl), q_group(0)));
            esimd::barrier();
            sum_scores(sub, kSpOff);
            esimd::barrier();
          }
        }
        // ---- softmax per head over the tile ----
        if (i < G) {
          esimd::simd<float, kTile> sv;
          if constexpr (kChain)
            sv = head_scores(i);
          else
            sv = esimd::slm_block_load<float, kTile>(so(kScOff + i * kTile));
          esimd::simd<int32_t, kTile> ti(0, 1);
          sv.merge(esimd::simd<float, kTile>(-INFINITY), ti >= nt);
          const float mx = esimd::hmax<float>(sv);
          esimd::simd<float, kTile> pe = esimd::exp(sv - mx);
          pe.merge(esimd::simd<float, kTile>(0.f), ti >= nt);
          const float l = esimd::reduce<float>(pe, std::plus<>());
          if constexpr (TPW > 1) {  // online: rescale the group's running sums to the new max
            const float Mn = Mrun > mx ? Mrun : mx;
            esimd::simd<float, 2> d2;
            d2[0] = Mrun - Mn;
            d2[1] = mx - Mn;
            const esimd::simd<float, 2> e2 = esimd::exp(d2);
            const float al = e2[0], be = e2[1];
            pe *= be;
            Lrun = Lrun * al + l * be;
            Mrun = Mn;
            esimd::slm_scalar_store<float>(so(kAlOff + i), al);
          } else {
            Mrun = mx;
            Lrun = l;
          }
          if constexpr (I8 && !V4) pe *= esimd::slm_block_load<float, kTile>(so(kVsOff));
          esimd::slm_block_store<float, kTile>(so(kPvOff + i * kTile), pe);
        }
        esimd::barrier();
        if constexpr (TPW > 1) {
          const esimd::simd<float, 16> al = esimd::slm_block_load<float, 16>(so(kAlOff));
#pragma unroll
          for (int h = 0; h < G; ++h) {
            if (h < 8)
              o8.template select<16, 1>(h * 16) *= al[h];
            else
              o4.template select<16, 1>((h - 8) * 16) *= al[h];
          }
        }
        // ---- P V on DPAS: C (heads x 16 dims) += P (heads x 16 tokens) . V (16 tokens x 16 dims),
        // V as B in token-pair VNNI order; P = hi + lo (two bf16 parts, ~16 significant bits).
#pragma unroll 1
        for (int sub = 0; sub < kSubs; ++sub) {
          if (sub * 16 >= nt) break;
          const esimd::simd<int32_t, 16> sl = esimd::slm_block_load<int32_t, 16>(so(kTokOff + sub * 16));
          esimd::simd<bf16, 256> vb = tile16v(sl);
          esimd::simd<bf16, 256> bv;
#pragma unroll
          for (int qq = 0; qq < 8; ++qq) {
            bv.template select<16, 2>(qq * 32) = vb.template select<16, 1>(2 * qq * 16);
            bv.template select<16, 2>(qq * 32 + 1) = vb.template select<16, 1>((2 * qq + 1) * 16);
          }
          esimd::simd<float, kQA * 16> pw(0.f);  // rows past G stay zero (6 heads: the 8-row call's rows 6-7)
#pragma unroll
          for (int h = 0; h < G; ++h) pw.template select<16, 1>(h * 16) = esimd::slm_block_load<float, 16>(so(kPvOff + h * kTile + sub * 16));
          if constexpr (V4) {  // this item's dims share one scale per token: fold it into P (fp32) before the hi / lo split
            static_assert(kQsaV4Group % 16 == 0 && kQsaV4Scales % 2 == 0, "an item's 16 dims in one group; scales in dword pairs");
            constexpr int kIg = kQsaV4Group / 16;  // items per group
            const int gi = i / kIg;
            const esimd::simd<uint32_t, 16> so4 = (esimd::simd<uint32_t, 16>(sl) * static_cast<uint32_t>(kQsaV4Scales / 2) + static_cast<uint32_t>(gi / 2)) * 4u;
            const esimd::simd<uint32_t, 16> dw = esimd::gather<uint32_t, 16>(reinterpret_cast<const uint32_t *>(vsp), so4);
            esimd::simd<uint32_t, 16> fb = (gi & 1 ? dw >> 16 : dw & 0xFFFFu) << 16;  // the bf16 scale's bits as fp32
            const esimd::simd<float, 16> vsg = fb.template bit_cast_view<float>();
#pragma unroll
            for (int h = 0; h < G; ++h) pw.template select<16, 1>(h * 16) *= vsg;
          }
          esimd::simd<bf16, kQA * 16> ph = pw;
          esimd::simd<bf16, kQA * 16> pl = pw - esimd::simd<float, kQA * 16>(ph);
          const esimd::simd<bf16, 128> h8 = ph.template select<128, 1>(0), l8 = pl.template select<128, 1>(0);
          o8 = xmx::dpas<8, 8, float, float, bf16, bf16>(o8, bv, h8);
          o8 = xmx::dpas<8, 8, float, float, bf16, bf16>(o8, bv, l8);
          if constexpr (G > 8) {
            const esimd::simd<bf16, 64> h4 = ph.template select<64, 1>(128), l4 = pl.template select<64, 1>(128);
            o4 = xmx::dpas<8, 4, float, float, bf16, bf16>(o4, bv, h4);
            o4 = xmx::dpas<8, 4, float, float, bf16, bf16>(o4, bv, l4);
          }
        }
        }  // the group's tiles
        // head h's o of this item's 16 dims
        auto o_of = [&](int h) SYCL_ESIMD_FUNCTION {
          return h < 8 ? esimd::simd<float, 16>(o8.template select<16, 1>((h % 8) * 16)) : esimd::simd<float, 16>(o4.template select<16, 1>((h % 4) * 16));
        };
        if constexpr (kWhole) {
          // the row's final states to the pair: this item's 16 dims of every head's o, and (item h) head h's max | sum
          esimd::simd<float, 16> ml(0.f);
          ml[0] = Mrun;
          ml[1] = Lrun;
#pragma unroll
          for (int h = 0; h < G; ++h) {
            esimd::simd<float, 16> oh = o_of(h);
            if (h / kOwn == side) {
              float *own = pend + (static_cast<size_t>(r) * kOwn + h % kOwn) * kQsaPairWords;
              esimd::block_store<float, 16>(own + i * 16, oh);
              if (i == h) esimd::block_store<float, 16>(own + kD, ml);
            } else {
              uint32_t *slot = peer_inbox + pair_slot(pair_parity, pair_rows, r, kOwn, h % kOwn);
              mail::mail_send<16>(slot + i * 16, oh.template bit_cast_view<uint32_t>().read(), kPairMailEmpty, mail::kNanWord);
              if (i == h) mail::mail_send<16>(slot + kD, ml.template bit_cast_view<uint32_t>().read(), kPairMailEmpty, mail::kNanWord);
            }
          }
        } else {
          if (i < G) {
            float *pm = part + ((static_cast<size_t>(r * hkv + kvh) * kT + tg) * G + i) * kPartStride + kD;
            esimd::simd<float, 2> ml;
            ml[0] = Mrun;
            ml[1] = Lrun;
            esimd::block_store<float, 2>(pm, ml);
          }
#pragma unroll
          for (int h = 0; h < G; ++h)
            esimd::block_store<float, 16>(part + ((static_cast<size_t>(r * hkv + kvh) * kT + tg) * G + h) * kPartStride + i * 16, o_of(h));
        }
      });
}

// ---- merge: LSE over the tiles, bf16, output gate (SIMT, one work-group per (row, q head)) ----
// TREE: a tree row's token count from its virtual position.
template <bool TREE>
class QsaMergeK;
template <bool TREE = false>
// row_tiles: partial slots per (row, kv head) in sc.part (attn's kT; qsa_dense_x's kXG)
sycl::event merge(sycl::queue &q, const QsaShape &s, int rows, int ldy, const SegW &sw, const QsaScratch &sc, int tpw = 1, int row_tiles = kT) {
  const int hq = s.hq(), hkv = s.hkv(), G = s.lgrp();  // this card's q heads per kv head (6 at TP4)
  const float *part = sc.part, *y = sc.y;
  const int32_t *sel_n = sc.sel_n, *rec = sw.rec;
  const int rstride = sw.stride, seg_rows = sw.seg_rows;
  bf16 *out = sc.attn;
  return q.parallel_for<QsaMergeK<TREE>>(sycl::nd_range<3>({static_cast<size_t>(rows), static_cast<size_t>(hkv), static_cast<size_t>(G) * kD}, {1, 1, kD}), [=](sycl::nd_item<3> it) {
    // a (row, kv head, q head of it) grid: the ids come from the launch, not from divisions by run-time head counts in every item
    const int r = static_cast<int>(it.get_group(0)), kvh = static_cast<int>(it.get_group(1)), hh = static_cast<int>(it.get_group(2));
    const int d = static_cast<int>(it.get_local_id(2)), h = kvh * G + hh;
    const SegRow srw = seg_row(rec, rstride, seg_rows, r);
    int p = srw.pos;
    if constexpr (TREE) p = tree_row(rec, rstride, srw).vp;
    const int nblk = (p + 1) / kQsaCompress;
    const int ntok = (nblk <= kQsaTopBlocks ? nblk : sel_n[r]) * kQsaCompress + (p + 1 - nblk * kQsaCompress);
    const int nt = ((ntok + kTile - 1) / kTile + tpw - 1) / tpw;  // partials: one per tpw tiles
    const float *pb = part + (static_cast<size_t>(r * hkv + kvh) * row_tiles * G + hh) * kPartStride;
    const size_t ts = static_cast<size_t>(G) * kPartStride;
    // loads first (8 tiles per round, dead slots re-read the last tile with weight 0): the
    // sum order is fixed, the loads overlap.
    float M = -INFINITY;
#pragma unroll 8
    for (int t = 0; t < nt; ++t) M = sycl::fmax(M, pb[t * ts + kD]);
    float L = 0.f, O = 0.f;
    for (int t0 = 0; t0 < nt; t0 += 8) {
      float mv[8], lv[8], ov[8];
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const int t = t0 + j < nt ? t0 + j : nt - 1;
        mv[j] = pb[t * ts + kD];
        lv[j] = pb[t * ts + kD + 1];
        ov[j] = pb[t * ts + d];
      }
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const float e = t0 + j < nt ? sycl::exp(mv[j] - M) : 0.f;
        L += lv[j] * e;
        O += ov[j] * e;
      }
    }
    const float a = bfr(O / L);
    const float gt = bfr(y[static_cast<size_t>(r) * ldy + h * 2 * kD + kD + d]);
    const float sg = bfr(1.f / (1.f + sycl::exp(-gt)));
    out[(static_cast<size_t>(r) * hq + h) * kD + d] = bf16(a * sg);
  });
}

// ---- the split by tokens: the pair's merge (qsa.hpp). One work-item per (row, q head of the kv head): ----
// merge_send folds this card's tiles of the head into one unnormalised state (M = the tiles' max, L = sum l_t e^(m_t - M),
// o = sum o_t e^(m_t - M), tiles in order; no tile: M = -inf, L = 0, o = 0) and sends a partner's head's state to the
// partner's inbox slot or keeps an own head's in pend; pair_combine takes the partner's states of the own heads and
// writes bf16(bf16(o / L) bf16(sigmoid(gate))) from the two halves, side 0's state first. Rows [row0, row0 + rows) of
// the mailbox / pend (a batch's place in its call). The partials are the one-tile work-groups' (decode steps; the
// prefill's own instance sends its states itself, attn's kWhole).
template <bool TREE>
class QsaMergeSendK;
class QsaPairCombineK;
template <bool TREE = false>
sycl::event merge_send(sycl::queue &q, const QsaShape &s, int rows, const SegW &sw, const float *part, const int32_t *sel_n, float *pend,
                       const QsaPairMail &pm, int parity, int row0) {
  // 16 items per (row, q head), 16 dims each: the tiles' (max, sum) by two 32-lane gathers, then the o rows 8 tiles a
  // round (the round's loads first): the loads overlap, the sum order is fixed (tile order)
  constexpr int kMI = 16, kMD = kD / kMI, kL = 32;
  static_assert(kT <= 2 * kL, "two 32-lane gathers cover the tiles");
  const int G = s.attn_grp(), hq = s.hq(), side = s.kv_side(), rmax = pm.rows_max;
  const int32_t *rec = sw.rec;
  const int rstride = sw.stride, seg_rows = sw.seg_rows;
  uint32_t *peer = pm.peer_inbox;
  return q.parallel_for<QsaMergeSendK<TREE>>(sycl::nd_range<1>(static_cast<size_t>(rows) * G * kMI, kMI), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
    const int g = static_cast<int>(it.get_group(0)), i = static_cast<int>(it.get_local_id(0));
    const int r = g / G, h = g % G;
    const SegRow srw = seg_row(rec, rstride, seg_rows, r);
    int p = srw.pos;
    if constexpr (TREE) p = tree_row(rec, rstride, srw).vp;
    const int nblk = (p + 1) / kQsaCompress;
    const int nsel = nblk <= kQsaTopBlocks ? nblk : sel_n[r];
    const int ntok = 2 * nsel + (p + 1 - nblk * kQsaCompress - side + 1) / 2;  // this card's half (the attention's count)
    const int nt = (ntok + kTile - 1) / kTile;
    const float *pb = part + static_cast<size_t>(r) * kT * G * kPartStride + static_cast<size_t>(h) * kPartStride;
    const uint32_t ts = static_cast<uint32_t>(G * kPartStride);  // floats between tiles
    esimd::simd<float, 2 * kL> mv, lv;
#pragma unroll
    for (int b = 0; b < 2; ++b) {
      const esimd::simd<uint32_t, kL> t = esimd::simd<uint32_t, kL>(b * kL, 1);
      const esimd::simd<uint32_t, kL> off = esimd::merge(t, esimd::simd<uint32_t, kL>(0), t < static_cast<uint32_t>(nt)) * (ts * 4) + kD * 4;
      mv.template select<kL, 1>(b * kL) = esimd::gather<float, kL>(pb, off);
      lv.template select<kL, 1>(b * kL) = esimd::gather<float, kL>(pb, off + 4);
    }
    const esimd::simd<int32_t, 2 * kL> ti(0, 1);
    mv.merge(esimd::simd<float, 2 * kL>(-INFINITY), ti >= nt);
    const float M = esimd::hmax<float>(mv);
    esimd::simd<float, 2 * kL> e = esimd::exp(mv - M);
    e.merge(esimd::simd<float, 2 * kL>(0.f), ti >= nt);  // (no tile: M = -inf, L = 0, o = 0)
    float L = 0.f;
    esimd::simd<float, kMD> o(0.f);
    for (int t0 = 0; t0 < nt; t0 += 8) {
      esimd::simd<float, 8 * kMD> ov;
#pragma unroll
      for (int j = 0; j < 8; ++j) {  // dead slots re-read tile nt - 1 with weight 0
        const int t = t0 + j < nt ? t0 + j : nt - 1;
        ov.template select<kMD, 1>(j * kMD) = esimd::block_load<float, kMD>(pb + static_cast<size_t>(t) * ts + i * kMD);
      }
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const int t = t0 + j < 2 * kL ? t0 + j : 0;
        const float ej = t0 + j < nt ? static_cast<float>(e[t]) : 0.f, lj = t0 + j < nt ? static_cast<float>(lv[t]) : 0.f;
        L += lj * ej;
        o += ov.template select<kMD, 1>(j * kMD) * ej;
      }
    }
    esimd::simd<float, 16> ml(0.f);
    ml[0] = M;
    ml[1] = L;
    const int own = h / hq == side, hh = h % hq;
    if (own) {
      float *pd = pend + (static_cast<size_t>(row0 + r) * hq + hh) * kQsaPairWords;
      esimd::block_store<float, kMD>(pd + i * kMD, o);
      if (i == 0) esimd::block_store<float, 16>(pd + kD, ml);
    } else {
      uint32_t *slot = peer + pair_slot(parity, rmax, row0 + r, hq, hh);
      mail::mail_send<kMD>(slot + i * kMD, o.template bit_cast_view<uint32_t>().read(), kPairMailEmpty, mail::kNanWord);
      if (i == 0) mail::mail_send<16>(slot + kD, ml.template bit_cast_view<uint32_t>().read(), kPairMailEmpty, mail::kNanWord);
    }
  });
}
sycl::event pair_combine(sycl::queue &q, const QsaShape &s, int rows, int ldy, const float *y, const float *pend, const QsaPairMail &pm, int parity,
                         bf16 *out) {
  const int hq = s.hq(), side = s.kv_side(), rmax = pm.rows_max;
  uint32_t *inbox = pm.inbox, *error = pm.error;
  const uint64_t wait = pm.wait_cycles;
  return q.parallel_for<QsaPairCombineK>(sycl::nd_range<2>({static_cast<size_t>(rows), static_cast<size_t>(hq)}, {1, static_cast<size_t>(hq)}),
                                         [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
    const int r = static_cast<int>(it.get_group(0)), h = static_cast<int>(it.get_local_id(1));
    uint32_t *slot = inbox + pair_slot(parity, rmax, r, hq, h);
    esimd::simd<uint32_t, kD> po = mail::mail_take_words<kD>(slot, kPairMailEmpty, wait, error, mail::kNanWord);
    esimd::simd<uint32_t, 16> pml = mail::mail_take<16>(slot + kD, kPairMailEmpty, wait, error, mail::kNanWord);
    const float *pd = pend + (static_cast<size_t>(r) * hq + h) * kQsaPairWords;
    const esimd::simd<float, kD> mo = esimd::block_load<float, kD>(pd);
    const esimd::simd<float, 16> mml = esimd::block_load<float, 16>(pd + kD);
    const esimd::simd<float, kD> oo = po.template bit_cast_view<float>().read();
    const esimd::simd<float, 16> oml = pml.template bit_cast_view<float>().read();
    // side 0's state first: (a, b) = (side 0, side 1)
    const esimd::simd<float, kD> oa = side == 0 ? mo : oo, ob = side == 0 ? oo : mo;
    const float Ma = side == 0 ? mml[0] : oml[0], La = side == 0 ? mml[1] : oml[1];
    const float Mb = side == 0 ? oml[0] : mml[0], Lb = side == 0 ? oml[1] : mml[1];
    const float M = Ma > Mb ? Ma : Mb;
    const float ea = esimd::exp(Ma - M), eb = esimd::exp(Mb - M);
    const float L = La * ea + Lb * eb;
    const esimd::simd<float, kD> a = (oa * ea + ob * eb) / L;
    const esimd::simd<float, kD> ab = esimd::simd<bf16, kD>(a);
    const esimd::simd<float, kD> gt = esimd::simd<bf16, kD>(esimd::block_load<float, kD>(y + static_cast<size_t>(r) * ldy + h * 2 * kD + kD));
    const esimd::simd<float, kD> sg = esimd::simd<bf16, kD>(1.f / (1.f + esimd::exp(-gt)));
    esimd::block_store<bf16, kD>(out + (static_cast<size_t>(r) * hq + h) * kD, esimd::simd<bf16, kD>(ab * sg));
  });
}

// ---- the raw-key ring after a many-row prep: the chunk's last min(m, 16) rows ----
class QsaRingK;
sycl::event ring_tail(sycl::queue &q, int m, int ldi, const SegW &sw, const float *yi, bf16 *ring0) {
  const int r0 = m > kQsaRing ? m - kQsaRing : 0;
  const int32_t *rec = sw.rec;
  const int rstride = sw.stride;
  return q.parallel_for<QsaRingK>(sycl::nd_range<1>(static_cast<size_t>(m - r0) * kID, kID), [=](sycl::nd_item<1> it) {
    const int r = r0 + static_cast<int>(it.get_group(0)), d = static_cast<int>(it.get_local_id(0));
    const SegRow srw = seg_row(rec, rstride, 0, r);  // one segment: the chunk
    bf16 *ring = ring0 + static_cast<size_t>(srw.slot) * kQsaRing * kID;
    ring[(srw.pos % kQsaRing) * kID + d] = bf16(bfr(yi[static_cast<size_t>(r) * ldi + kQsaIdxHeads * kID + d]));
  });
}

// Tiles per prefill attention work-group; XEN_QSA_PF_TILES=1 selects the decode's tiling (the bits of
// qsa_rows == the decode path, test-qsa's contract).
int pf_tiles() {
  const char *e = std::getenv("XEN_QSA_PF_TILES");  // read per call (host, once per layer): a test switches it
  return e && std::atoi(e) == 1 ? 1 : kQsaPfTiles;
}

// XEN_QSA_PFSEL=1: the prefill batches score on score_rows (one key read per batch), and past kSelPageMin blocks (with
// QsaRowsScratch::gmax) score_rows writes page maxima and sel_rows selects. The same bits as 0.
bool pf_sel() {
  const char *e = std::getenv("XEN_QSA_PFSEL");  // read per call (host, once per layer): a test switches it
  return e && std::atoi(e) != 0;
}

// The KV dtype's prep / attention instances (TREE: decode steps with tree segments).
template <bool TREE = false>
sycl::event prep_kv(sycl::queue &q, const QsaShape &s, int rows, const QsaWeights &w, const QsaCache &c, const bf16 *rope, const SegW &sw,
                    const QsaScratch &sc, int ring_from = 0) {
  switch (s.kv) {
    case QsaKv::i8: return prep<QsaKv::i8, TREE>(q, s, rows, w, c, rope, sw, sc, ring_from);
    case QsaKv::i8v4: return prep<QsaKv::i8v4, TREE>(q, s, rows, w, c, rope, sw, sc, ring_from);
    default: return prep<QsaKv::bf16, TREE>(q, s, rows, w, c, rope, sw, sc, ring_from);
  }
}
constexpr int kLinesG12RowHeads = 2;  // rows x kv heads of a decode attention launch with kLines at G = 12
bool lines_g12() {
  static const bool on = [] {
    const char *e = std::getenv("XEN_QSA_LINES");
    return !(e && std::atoi(e) == 0);
  }();
  return on;
}
template <int G, bool TREE, bool SPLIT = false>
sycl::event attn_kv_g(sycl::queue &q, const QsaShape &s, int rows, const QsaCache &c, const SegW &sw, const QsaScratch &sc, int tpw) {
  if constexpr (!TREE) {
    // the prefill's tiling: kQsaPfTiles per work-group, or (the split by tokens) a row's whole half
    constexpr int kPf = SPLIT ? kQsaSplitPfTiles : kQsaPfTiles;
    if (tpw == kPf) {
      switch (s.kv) {
        case QsaKv::i8: return attn<QsaKv::i8, G, kPf, false, SPLIT>(q, s, rows, c, sw, sc);
        case QsaKv::i8v4: return attn<QsaKv::i8v4, G, kPf, false, SPLIT>(q, s, rows, c, sw, sc);
        default: return attn<QsaKv::bf16, G, kPf, false, SPLIT>(q, s, rows, c, sw, sc);
      }
    }
  }
  if (tpw != 1) throw std::invalid_argument("qsa attention: no instance walks " + std::to_string(tpw) + " tiles per work-group here");
  if constexpr (G == 12 && !TREE && !SPLIT) {
    // kLines at G = 12 (two barriers per tile's scores instead of eight, the same bits) while its 55 KB of SLM per
    // work-group costs no occupancy: at most kLinesG12RowHeads x 33 work-groups (two per Xe core). XEN_QSA_LINES=0: off.
    if (rows * s.hkv() <= kLinesG12RowHeads && lines_g12()) {
      if (s.kv == QsaKv::i8) return attn<QsaKv::i8, 12, 1, false, false, true>(q, s, rows, c, sw, sc);
      if (s.kv == QsaKv::i8v4) return attn<QsaKv::i8v4, 12, 1, false, false, true>(q, s, rows, c, sw, sc);
    }
  }
  switch (s.kv) {
    case QsaKv::i8: return attn<QsaKv::i8, G, 1, TREE, SPLIT>(q, s, rows, c, sw, sc);
    case QsaKv::i8v4: return attn<QsaKv::i8v4, G, 1, TREE, SPLIT>(q, s, rows, c, sw, sc);
    default: return attn<QsaKv::bf16, G, 1, TREE, SPLIT>(q, s, rows, c, sw, sc);
  }
}
// the attention's q heads per kv head: 12 (one / two cards, or four with the split by tokens), 6 (four cards),
// 8 (Qwen4: 16 q / 2 kv heads, one / two cards)
template <bool TREE = false>
sycl::event attn_kv(sycl::queue &q, const QsaShape &s, int rows, const QsaCache &c, const SegW &sw, const QsaScratch &sc, int tpw = 1) {
  if (s.kv_ways() > 1) return attn_kv_g<12, TREE, true>(q, s, rows, c, sw, sc, tpw);
  if (s.lgrp() == 8) return attn_kv_g<8, TREE>(q, s, rows, c, sw, sc, tpw);
  return s.lgrp() == 6 ? attn_kv_g<6, TREE>(q, s, rows, c, sw, sc, tpw) : attn_kv_g<12, TREE>(q, s, rows, c, sw, sc, tpw);
}
// XEN_DEC_PROFILE: the stage's stamp word (QsaScratch::stamps), when the caller asked for stamps (stamp_stage)
// sel_n_of_blocks: every row's selected-block count, min(complete blocks, 512)
sycl::event sel_n_of_blocks(sycl::queue &q, int rows, const int32_t *nblk, int32_t *sel_n) {
  return q.parallel_for<QsaSelNK>(sycl::range<1>(static_cast<size_t>(rows)),
                                  [=](sycl::id<1> i) { sel_n[i] = sycl::min(nblk[i], static_cast<int32_t>(kQsaTopBlocks)); });
}
void stamp_stage(sycl::queue &q, const QsaScratch &sc, QsaStage stage) {
  if (sc.stamps) stamp(q, sc.stamps + static_cast<int>(stage));
}
// qsa_decode's middle: prep, score, select, attention, merge (TREE: the step holds tree segments)
// every (QsaStep::every): no row selects (each has at most kQsaTopBlocks complete blocks), so the score
// and the select are not launched.
template <bool TREE>
void decode_middle(sycl::queue &q, const QsaShape &s, int rows, const QsaWeights &w, const QsaCache &c, const bf16 *rope, const SegW &sw,
                   const QsaScratch &sc, int blk_bound, int stride, bool every, QsaEvents &e) {
  e.prep = prep_kv<TREE>(q, s, rows, w, c, rope, sw, sc);
  stamp_stage(q, sc, QsaStage::prep);
  if (every) {
    e.score = e.select = e.merge_sel = e.prep;
    stamp_stage(q, sc, QsaStage::score);
    stamp_stage(q, sc, QsaStage::select);
  } else if (sc.sel_share && sc.sel_hi > sc.sel_lo) {
    // this card's rows of the step (owner_rows) scored and selected, their sel rows
    // shared, sel_n of every row from its complete blocks (a top-512 over n blocks keeps min(n, 512))
    const int lo = sc.sel_lo, n = sc.sel_hi - sc.sel_lo;
    e.score = score<TREE>(q, rows, c, sw, blk_bound, sc, stride, lo, sc.sel_hi);
    stamp_stage(q, sc, QsaStage::score);
    QsaScratch u = sc;
    u.nblk += lo, u.sel += static_cast<size_t>(lo) * kQsaTopBlocks, u.sel_n += lo;
    u.cand_key += static_cast<size_t>(lo) * kQsaMaxChunks * kQsaTopBlocks, u.cand_id += static_cast<size_t>(lo) * kQsaMaxChunks * kQsaTopBlocks;
    u.cand_n += static_cast<size_t>(lo) * kQsaMaxChunks;
    e.select = qsa_select(q, n, sc.score + static_cast<size_t>(lo) * stride, stride, u.nblk, std::max(1, blk_bound), u, &e.merge_sel);
    sel_n_of_blocks(q, rows, sc.nblk, sc.sel_n);
    owner_share(q, rows, 2 * kQsaTopBlocks, reinterpret_cast<bf16 *>(sc.sel), *sc.sel_share, sc.sel_parity);
    stamp_stage(q, sc, QsaStage::select);
  } else {
    e.score = score<TREE>(q, rows, c, sw, blk_bound, sc, stride);
    stamp_stage(q, sc, QsaStage::score);
    e.select = qsa_select(q, rows, sc.score, stride, sc.nblk, std::max(1, blk_bound), sc, &e.merge_sel);
    stamp_stage(q, sc, QsaStage::select);
  }
  e.attn = attn_kv<TREE>(q, s, rows, c, sw, sc);
  if (s.kv_ways() > 1) {
    merge_send<TREE>(q, s, rows, sw, sc.part, sc.sel_n, sc.pend, sc.pair, sc.pair_parity, 0);
    e.merge = pair_combine(q, s, rows, w.qkv.n, sc.y, sc.pend, sc.pair, sc.pair_parity, sc.attn);
  } else {
    e.merge = merge<TREE>(q, s, rows, w.qkv.n, sw, sc);
  }
  stamp_stage(q, sc, QsaStage::attention);
}
// The heads' split and the attention kernel's groups (12 or 6 q heads per card and kv head; 8 with whole kv heads per card).
void check_heads(const QsaShape &s, const char *who) {
  const bool g12 = s.grp() == 12 && (s.lgrp() == 12 || s.lgrp() == 6);
  const bool g8 = s.grp() == 8 && s.lgrp() == 8 && s.kv_ways() == 1;
  if (!s.split_ok() || !(g12 || g8))
    throw std::invalid_argument(std::string(who) + ": heads must split over the cards (whole kv heads per card, or a kv head's q heads over its cards); "
                                "the attention kernel is built for 12 q heads per kv head (12 or 6 per card), or 8 (whole kv heads per card)");
}
// The split by tokens' scratch and mailbox (rows: the call's rows).
void check_pair(const QsaShape &s, const float *pend, const QsaPairMail &pm, int rows, const char *who) {
  if (s.kv_ways() == 1) return;
  if (s.hkv() != 1 || !pend || !pm.inbox || !pm.peer_inbox || !pm.error || pm.rows_max < rows)
    throw std::invalid_argument(std::string(who) + ": the KV split by tokens needs one kv head per card, the pending states and the pair's mailbox for " +
                                std::to_string(rows) + " rows (rows_max " + std::to_string(pm.rows_max) + ")");
}

}  // namespace

const char *qsa_stage_name(QsaStage s) {
  static const char *n[] = {"projections", "prep", "score", "select", "attention", "o_proj + sum"};
  static_assert(std::size(n) == static_cast<size_t>(QsaStage::kCount), "a name per stage");
  const int i = static_cast<int>(s);
  return i >= 0 && i < static_cast<int>(QsaStage::kCount) ? n[i] : "?";
}

size_t qsa_page_kv_bytes(const QsaShape &s) { return static_cast<size_t>(s.hkv()) * s.page_tokens() * kD * s.kv_elem(); }
size_t qsa_page_v_bytes(const QsaShape &s) { return static_cast<size_t>(s.hkv()) * s.page_tokens() * s.v_row_bytes(); }
size_t qsa_page_scale_floats(const QsaShape &s) { return static_cast<size_t>(s.hkv()) * s.page_tokens(); }
size_t qsa_page_vscale_floats(const QsaShape &s) { return static_cast<size_t>(s.hkv()) * s.page_tokens() * s.v_scale_bytes() / 4; }
size_t qsa_pair_words(int rows_max, int hq) { return 2ull * rows_max * hq * kQsaPairWords; }
size_t qsa_pair_floats(int rows_max, int hq) { return static_cast<size_t>(rows_max) * hq * kQsaPairWords; }
sycl::event qsa_pair_init(sycl::queue &q, uint32_t *inbox, int rows_max, int hq) {
  return q.fill(inbox, kPairMailEmpty, qsa_pair_words(rows_max, hq));
}
size_t qsa_page_kc_elems() { return static_cast<size_t>(kQsaPageBlocks) * kID; }
size_t qsa_score_words(int max_tokens, int rows) {
  const size_t blocks = (static_cast<size_t>(max_tokens) / kQsaCompress + 63) / 64 * 64;
  return static_cast<size_t>(rows) * blocks;
}
size_t qsa_part_floats(const QsaShape &s, int rows) { return static_cast<size_t>(rows) * s.hkv() * kT * s.attn_grp() * kPartStride; }

QsaEvents qsa_decode(sycl::queue &q, const QsaShape &s, int rows, const bf16 *x, const QsaWeights &w, const QsaCache &c, const bf16 *rope,
                     const QsaStep &step, const QsaScratch &sc, const PairWire *wire, int wire_parity, bf16 *out, int qkv_ks, int o_ks) {
  if (rows < 1 || rows > kMaxRows) throw std::invalid_argument("qsa_decode: rows 1..8");
  check_heads(s, "qsa_decode");
  if (s.hidden % 64) throw std::invalid_argument("qsa_decode: hidden % 64 == 0");
  if (w.qkv.n < s.qkv_n() || w.qkv.k != s.hidden || w.idx.n < s.idx_n() || w.idx.k != s.hidden || w.o.n != s.hidden || w.o.k != s.o_k() ||
      !w.q_norm || !w.k_norm || !w.iq_norm || !w.ik_norm)
    throw std::invalid_argument("qsa_decode: weight shapes do not match the shape");
  if (c.max_tokens % kQsaPage || c.max_tokens > kQsaMaxTokens || step.pos_bound < rows || step.pos_bound > c.max_tokens)
    throw std::invalid_argument("qsa_decode: pos_bound must lie in [rows, cache.max_tokens], capacity a multiple of 64 up to 1,048,576");
  if ((s.cards > 1) != (wire != nullptr)) throw std::invalid_argument("qsa_decode: a wire is needed exactly with more than one card");
  if (qsa_kv_scaled(s.kv) && (!c.ks || !c.vs)) throw std::invalid_argument("qsa_decode: 8-bit KV needs scale pools");
  if (!seg_rows_ok(rows, step.seg_rows, step.stride) || (step.seg_rows > 0 && step.stride < kSegRec))
    throw std::invalid_argument("qsa_decode: segments need records (stride >= kSegRec) and 1..rows rows each");
  if (step.tree && (step.stride < kSegRec || !c.tkc || seg_size(rows, step.seg_rows) > kQsaTreeRows))
    throw std::invalid_argument("qsa_decode: a tree step needs segment records (stride >= kSegRec), the per-row compressed keys (cache.tkc) and "
                                "at most " + std::to_string(kQsaTreeRows) + " rows per segment (got " + std::to_string(seg_size(rows, step.seg_rows)) +
                                "): the 16-entry raw-key ring holds the row slots and the 3 committed keys a straddling block reads");
  if (step.every && step.pos_bound > kQsaTopBlocks * kQsaCompress)
    throw std::invalid_argument("qsa_decode: a step without a select holds rows of at most kQsaTopBlocks complete blocks (pos_bound <= 2,048)");
  check_pair(s, sc.pend, sc.pair, rows, "qsa_decode");
  if (s.kv_ways() > 1 && step.tree && c.tree_row0 < 0)
    throw std::invalid_argument("qsa_decode: a tree step with the KV split by tokens needs the step area (cache.tree_row0)");
  const int stride = static_cast<int>(qsa_score_words(c.max_tokens) / kM), blk_bound = step.pos_bound / kQsaCompress;
  const SegW sw{step.pos, step.stride, step.seg_rows};
  QsaEvents e;
  e.qkv = dense_gemm(q, rows, x, w.qkv, sc.y, qkv_ks);
  e.idx = dense_gemm(q, rows, x, w.idx, sc.yi);
  stamp_stage(q, sc, QsaStage::projections);
  if (step.tree) decode_middle<true>(q, s, rows, w, c, rope, sw, sc, blk_bound, stride, step.every, e);
  else decode_middle<false>(q, s, rows, w, c, rope, sw, sc, blk_bound, stride, step.every, e);
  e.o = dense_gemm(q, rows, sc.attn, w.o, sc.partial, o_ks);
  e.reduce = pair_reduce(q, rows, s.hidden, sc.partial, wire, wire_parity, out);
  return e;
}

QsaEvents qsa_store(sycl::queue &q, const QsaShape &s, int rows, const bf16 *x, const QsaWeights &w, const QsaCache &c, const bf16 *rope,
                    const QsaStep &step, const QsaScratch &sc, int qkv_ks) {
  if (rows < 1 || rows > kMaxRows) throw std::invalid_argument("qsa_store: rows 1..8");
  if (w.qkv.n < s.qkv_n() || w.qkv.k != s.hidden || w.idx.n < s.idx_n() || w.idx.k != s.hidden || !w.q_norm || !w.k_norm || !w.iq_norm || !w.ik_norm)
    throw std::invalid_argument("qsa_store: weight shapes do not match the shape");
  if (c.max_tokens % kQsaPage || c.max_tokens > kQsaMaxTokens || step.pos_bound < rows || step.pos_bound > c.max_tokens)
    throw std::invalid_argument("qsa_store: pos_bound must lie in [rows, cache.max_tokens]");
  if (qsa_kv_scaled(s.kv) && (!c.ks || !c.vs)) throw std::invalid_argument("qsa_store: 8-bit KV needs scale pools");
  if (!seg_rows_ok(rows, step.seg_rows, step.stride) || (step.seg_rows > 0 && step.stride < kSegRec))
    throw std::invalid_argument("qsa_store: segments need records (stride >= kSegRec) and 1..rows rows each");
  if (step.tree) throw std::invalid_argument("qsa_store: tree steps are not stored without attention (the drafter's passes are chains)");
  const SegW sw{step.pos, step.stride, step.seg_rows};
  QsaEvents e;
  // the same launches qsa_decode starts with, on the same inputs: the same stored bits
  e.qkv = dense_gemm(q, rows, x, w.qkv, sc.y, qkv_ks);
  e.idx = dense_gemm(q, rows, x, w.idx, sc.yi);
  e.prep = prep_kv(q, s, rows, w, c, rope, sw, sc);
  return e;
}

// ---- the accepted path of a tree step to the chain's slots ----
namespace {
class QsaKvMoveK;
// one launch's caches (kernel arguments by value)
struct QsaMoveBufs {
  uint8_t *k[kQsaMoveCaches], *v[kQsaMoveCaches];
  float *ks[kQsaMoveCaches], *vs[kQsaMoveCaches];
  bf16 *kc[kQsaMoveCaches], *ring[kQsaMoveCaches];
  const bf16 *tkc[kQsaMoveCaches];
  const int32_t *pages[kQsaMoveCaches];
  int area[kQsaMoveCaches];  // the split by tokens: QsaCache::tree_row0
};
constexpr int kMoveChunk = 16;                                   // bytes per item and row
constexpr int kMoveItems = kD * 2 / kMoveChunk;                  // items per (cache, kv head): a bf16 K / V row
static_assert(kID * 2 / kMoveChunk <= kMoveItems, "a raw / compressed index key in one item group");
}  // namespace

sycl::event qsa_kv_move(sycl::queue &q, const QsaShape &s, const QsaCache *caches, int n_caches, int slot, int p0, int r0, const QsaMove &mv) {
  if (n_caches < 1 || !caches || slot < 0 || p0 < 0 || r0 < 0 || mv.n < 1 || mv.n > kQsaTreeRows)
    throw std::invalid_argument("qsa_kv_move: caches, a slot, p0 >= 0, r0 >= 0 and 1.." + std::to_string(kQsaTreeRows) + " accepted rows (got " +
                                std::to_string(mv.n) + ")");
  bool moves = false;
  for (int x = 0; x < mv.n; ++x) {
    if (mv.from[x] < 0 || mv.from[x] >= kQsaTreeRows || (x == 0 ? mv.from[0] != 0 : mv.from[x] <= mv.from[x - 1]))
      throw std::invalid_argument("qsa_kv_move: from[0] = 0, then strictly increasing rows below " + std::to_string(kQsaTreeRows) + " (from[" +
                                  std::to_string(x) + "] = " + std::to_string(mv.from[x]) + ")");
    moves |= mv.from[x] != x;
  }
  if (r0 + mv.from[mv.n - 1] >= kMaxRows) throw std::invalid_argument("qsa_kv_move: the path's step rows past kMaxRows (tkc)");
  for (int l = 0; l < n_caches; ++l) {
    const QsaCache &c = caches[l];
    if (!c.k || !c.v || !c.kc || !c.ring || !c.pages || !c.tkc || (qsa_kv_scaled(s.kv) && (!c.ks || !c.vs)) || p0 + mv.from[mv.n - 1] >= c.max_tokens)
      throw std::invalid_argument("qsa_kv_move: cache " + std::to_string(l) + " lacks a pool / ring / page table / tkc, or the path passes its capacity");
    if (s.kv_ways() > 1 && c.tree_row0 < 0) throw std::invalid_argument("qsa_kv_move: the KV split by tokens needs cache " + std::to_string(l) + "'s step area");
  }
  // the path is the main chain: every row already sits at its position (the split: the tree rows' K / V are in the step
  // area, so every accepted position moves)
  if (!moves && s.kv_ways() == 1) return {};
  const int hkv = s.hkv(), krow = kD * s.kv_elem(), vrow = s.v_row_bytes();
  const int ways = s.kv_ways(), side = s.kv_side(), ptok = s.page_tokens();
  const bool scaled = qsa_kv_scaled(s.kv), v4 = qsa_kv_v4(s.kv);
  sycl::event e;
  for (int l0 = 0; l0 < n_caches; l0 += kQsaMoveCaches) {
    const int nl = std::min(kQsaMoveCaches, n_caches - l0);
    QsaMoveBufs b{};
    for (int l = 0; l < nl; ++l) {
      const QsaCache &c = caches[l0 + l];
      b.k[l] = c.k, b.v[l] = c.v, b.ks[l] = c.ks, b.vs[l] = c.vs, b.kc[l] = c.kc, b.tkc[l] = c.tkc;
      b.ring[l] = c.ring + static_cast<size_t>(slot) * kQsaRing * kID;
      b.pages[l] = c.pages + static_cast<size_t>(slot) * c.slot_pages;
      b.area[l] = c.tree_row0;
    }
    // item (cache, kv head, chunk): chunk c's 16 bytes of each moved row's K and V, its scales (c 0), and on kv head 0
    // the ring entry's / compressed key's chunk c. One item walks the rows in order (x ascending, see qsa.hpp).
    e = q.parallel_for<QsaKvMoveK>(sycl::range<3>(static_cast<size_t>(nl), static_cast<size_t>(hkv), kMoveItems), [=](sycl::item<3> it) {
      const int l = static_cast<int>(it[0]), h = static_cast<int>(it[1]), c = static_cast<int>(it[2]);
      const int32_t *pages = b.pages[l];
      auto slot_of = [&](int p) { return (static_cast<size_t>(pages[p / kQsaPage]) * hkv + h) * ptok + p % kQsaPage / ways; };
      using chunk = sycl::uint4;
      for (int x = ways > 1 ? 0 : 1; x < mv.n; ++x) {
        const int fx = mv.from[x];
        if (fx == x && ways == 1) continue;
        // K / V: from the step area into the owner's slot (the split), else from the tree row's slot to its position's
        if (ways == 1 || (p0 + x) % ways == side) {
          const size_t src = ways > 1 ? static_cast<size_t>(b.area[l]) + static_cast<size_t>(r0 + fx) * hkv + h : slot_of(p0 + fx);
          const size_t dst = slot_of(p0 + x);
          if (c * kMoveChunk < krow) reinterpret_cast<chunk *>(b.k[l] + dst * krow)[c] = reinterpret_cast<const chunk *>(b.k[l] + src * krow)[c];
          if (c * kMoveChunk < vrow) reinterpret_cast<chunk *>(b.v[l] + dst * vrow)[c] = reinterpret_cast<const chunk *>(b.v[l] + src * vrow)[c];
          if (scaled && c == 0) {
            b.ks[l][dst] = b.ks[l][src];
            if (v4) reinterpret_cast<chunk *>(b.vs[l])[dst] = reinterpret_cast<const chunk *>(b.vs[l])[src];  // 8 bf16 scales
            else b.vs[l][dst] = b.vs[l][src];
          }
        }
        if (fx == x) continue;  // the index keys of a main-chain position are in place
        if (h == 0 && c * kMoveChunk < kID * 2) {
          auto *ring = reinterpret_cast<chunk *>(b.ring[l]);
          constexpr int kRow = kID * 2 / kMoveChunk;  // chunks per index key
          ring[((p0 + x) % kQsaRing) * kRow + c] = ring[((p0 + fx) % kQsaRing) * kRow + c];
          if ((p0 + x + 1) % kQsaCompress == 0) {
            const int blk = (p0 + x) / kQsaCompress;
            const size_t kr = static_cast<size_t>(b.pages[l][blk / kQsaPageBlocks]) * kQsaPageBlocks + blk % kQsaPageBlocks;
            reinterpret_cast<chunk *>(b.kc[l])[kr * kRow + c] = reinterpret_cast<const chunk *>(b.tkc[l])[static_cast<size_t>(r0 + fx) * kRow + c];
          }
        }
      }
    });
  }
  return e;
}

QsaEvents qsa_rows(sycl::queue &q, const QsaShape &s, int m, const bf16 *x, const QsaWeights &w, const QsaCache &c, const bf16 *rope,
                   const int32_t *words, int word_stride, int64_t pos0, const QsaScratch &sc, const QsaRowsScratch &rs, const PairRowsWire *wire,
                   int wire_parity, bf16 *out, std::optional<int64_t> bound) {
  if (m < 1 || pos0 + m > c.max_tokens) throw std::invalid_argument("qsa_rows: rows / capacity");
  if (bound && (*bound < pos0 + m || *bound > c.max_tokens)) throw std::invalid_argument("qsa_rows: the bound must hold the call's rows and fit the cache");
  check_heads(s, "qsa_rows");
  if ((s.cards > 1) != (wire != nullptr)) throw std::invalid_argument("qsa_rows: a wire is needed exactly with more than one card");
  if (wire && wire->split && s.cards != 2 && s.cards != kWireCardsMax) throw std::invalid_argument("qsa_rows: the split sum is two- or four-card");
  if (wire && wire->split && wire->send && wire->send->sp && wire->send->sp->cards != s.cards)
    throw std::invalid_argument("qsa_rows: the split's cards differ from the shape's");
  if (!rs.q || !rs.iq || !rs.nblk || !rs.sel || !rs.sel_n || !rs.score || !rs.cand_key || !rs.cand_id || !rs.cand_n || !rs.part)
    throw std::invalid_argument("qsa_rows: the stage-B scratch is not allocated");
  static_assert(kQsaRowsBatch % kM == 0, "batches start on a 4-row slice");
  if (qsa_kv_scaled(s.kv) && (!c.ks || !c.vs)) throw std::invalid_argument("qsa_rows: 8-bit KV needs scale pools");
  check_pair(s, rs.pend, rs.pair, m, "qsa_rows");
  // score rows spaced by this call's blocks (or the bound's), not the capacity's (the same bits)
  const int stride = static_cast<int>(qsa_score_words(static_cast<int>(bound ? *bound : pos0 + m)) / kM);
  QsaEvents e;
  // one launch when both bodies pair (m <= 16: direct qkv + one-tile idx; the same bits)
  e.idx = pf_dense_pair(q, m, w.qkv, x, s.hidden, PfOut{rs.y, nullptr, w.qkv.n}, w.idx, x, s.hidden, PfOut{rs.yi, nullptr, w.idx.n}, true, nullptr,
                        rs.a8.on());  // qkv on W8A8 when set, idx on bf16 weights
  e.qkv = e.idx;
  // prefill profiling (rs.trace): each launch's event under its stage
  auto traced = [&](QsaStage stage, const sycl::event &ev) {
    if (rs.trace) rs.trace->add(static_cast<int>(stage), ev);
    return ev;
  };
  traced(QsaStage::projections, e.idx);
  // prep over the chunk: every row's K / V / compressed keys are in the cache before any row reads
  QsaScratch v = sc;
  v.y = rs.y;
  v.yi = rs.yi;
  v.q = rs.q;
  v.iq = rs.iq;
  v.nblk = rs.nblk;
  // the chunk is one segment: slice 0's word (a record with word_stride >= kSegRec) names the slot
  const int rec_stride = word_stride >= kSegRec ? word_stride : 0;
  const SegW all{words, rec_stride, 0};
  e.prep = traced(QsaStage::prep, prep_kv(q, s, m, w, c, rope, all, v, m));
  traced(QsaStage::prep, ring_tail(q, m, w.idx.n, all, rs.yi, c.ring));
  // the batch's scratch: its rows of the per-row buffers, the shared per-batch ones
  auto batch_of = [&](int b) {
    QsaScratch u = v;
    u.y = rs.y + static_cast<size_t>(b) * w.qkv.n;
    u.q = rs.q + static_cast<size_t>(b) * s.attn_hq() * kD;
    u.iq = rs.iq + static_cast<size_t>(b) * kQsaIdxHeads * kID;
    u.nblk = rs.nblk + b;
    u.sel = rs.sel + static_cast<size_t>(b) * kQsaTopBlocks;
    u.sel_n = rs.sel_n + b;
    u.attn = rs.attn + static_cast<size_t>(b) * s.o_k();
    u.score = rs.score;
    u.cand_key = rs.cand_key;
    u.cand_id = rs.cand_id;
    u.cand_n = rs.cand_n;
    u.part = rs.part;
    return u;
  };
  const bool psel = pf_sel();
  // score + select of rows [b, b + rows) (only when a row of them has more than 512 complete blocks: below that the
  // selection is every block, which attn / merge take directly); returns whether it launched
  auto select_rows = [&](int b, int rows) {
    const SegW pos{words + static_cast<size_t>(b / kM) * word_stride, rec_stride, 0};  // == pos0 + b
    const QsaScratch u = batch_of(b);
    const int blk_bound = static_cast<int>((bound ? *bound : pos0 + b + rows) / kQsaCompress);  // >= the batch's largest nblk
    if (blk_bound <= kQsaTopBlocks) return false;
    if (psel && rs.gmax && blk_bound > kSelPageMin) {  // score_rows with page maxima, then sel_rows
      e.score = traced(QsaStage::score, score_rows(q, rows, c, pos, blk_bound, u, stride, rs.gmax));
      e.select = e.merge_sel = traced(QsaStage::select, sel_rows(q, rows, u.score, stride, rs.gmax, u.nblk, u));
      return true;
    }
    e.score = traced(QsaStage::score, psel ? score_rows(q, rows, c, pos, blk_bound, u, stride) : score<false>(q, rows, c, pos, blk_bound, u, stride));
    // prefill batches: one select launch up to kQsaPfChunk blocks (no merge launch); past it kQsaChunk-block chunks.
    // An exact top-k: the same bits either way.
    const int pf_chunk = blk_bound <= kQsaPfChunk ? kQsaPfChunk : kQsaChunk;
    e.select = traced(QsaStage::select, qsa_select(q, rows, u.score, stride, u.nblk, blk_bound, u, &e.merge_sel, pf_chunk));
    if (e.merge_sel != e.select) traced(QsaStage::select, e.merge_sel);  // the chunked select's merge (direct: the same launch)
    return true;
  };
  // the selects of this card's rows first, then the caller's share, then every row's attention
  const bool owner = rs.between && rs.sel_hi > rs.sel_lo;
  if (owner) {
    if (rs.sel_lo % kM || rs.sel_lo < 0 || rs.sel_hi > m) throw std::invalid_argument("qsa_rows: the owner rows [sel_lo, sel_hi) of the call (sel_lo on a 4-row slice)");
    bool any = false;
    for (int b = rs.sel_lo; b < rs.sel_hi; b += kQsaRowsBatch) any |= select_rows(b, std::min(kQsaRowsBatch, rs.sel_hi - b));
    (*rs.between)(any ? &e.merge_sel : nullptr);
  }
  // The prefill walks pf_tiles() tiles per work-group (online softmax), a batch of rows per launch, then the batch's
  // merge. The split by tokens instead walks a row's whole half in one work-group whose states go straight to the pair
  // (attn's kWhole): one launch over the call's rows after every select, no partials and no fold. With the decode's
  // tiling (pf_tiles() 1, the tests' bit contract) it runs the decode's launches per batch.
  const int tpw = pf_tiles();
  const bool split = s.kv_ways() > 1, whole = split && tpw != 1;
  // XEN_PF_ATTN2 (above): rows [0, dense_end) on qsa_dense_x + merge (1) or qsa_dense_fa (2, 3). Not while a graph
  // records (bound: the position is the replay's) nor with the split by tokens / the decode's tiling.
  int dense_end = 0;
  bool sparse_fa = false;  // XEN_PF_ATTN2=3: rows [dense_end, m) on qsa_sparse_fa after the loop's selects
  GqaShape gs;
  GqaCache gc;
  if (const int mode = pf_attn2_mode(); mode >= 1 && !bound && !split && tpw == kQsaPfTiles && s.kv == QsaKv::i8v4 && s.lgrp() == 8 && s.hkv() <= 2) {
    const int qb = pf_attn2_qb();
    gs.hidden = s.hidden, gs.q_heads = s.attn_hq(), gs.kv_heads = s.hkv(), gs.cards = 1, gs.kv = s.kv, gs.head_dim = kD, gs.gate = true;
    gc.k = c.k, gc.v = c.v, gc.ks = c.ks, gc.vs = c.vs, gc.pages = c.pages, gc.max_tokens = c.max_tokens;
    gc.slot_pages = rec_stride >= kSegRec ? c.slot_pages : 0;  // bare position words: slot 0
    sparse_fa = mode >= 3 && rec_stride >= kSegRec;            // (it reads the slot from the record)
    const int64_t nd = std::clamp<int64_t>(int64_t{kQsaTopBlocks} * kQsaCompress + kQsaCompress - 1 - pos0, 0, m);
    dense_end = static_cast<int>(nd / kQsaRowsBatch * kQsaRowsBatch);
    if (dense_end > 0 && mode >= 2) e.attn = traced(QsaStage::attention, qsa_dense_fa(q, gs, dense_end, gc, words, rs.y, w.qkv.n, rs.q, rs.attn, qb));
    if (dense_end > 0 && mode == 1) {  // bit for bit: attn's partials (K / V staged once per 16 rows), then merge
      for (int c0 = 0; c0 < dense_end; c0 += kDenseXRows) {
        const int n = std::min(kDenseXRows, dense_end - c0);
        e.attn = traced(QsaStage::attention, qsa_dense_x(q, s.hkv(), s.attn_hq(), c0, n, gc, words, rs.q, rs.part));
        const SegW pos{words + static_cast<size_t>(c0 / kM) * word_stride, rec_stride, 0};  // == pos0 + c0
        const QsaScratch u = batch_of(c0);  // (u.part = rs.part)
        e.merge = traced(QsaStage::attention, merge(q, s, n, w.qkv.n, pos, u, tpw, kQsaDenseXG));
      }
    }
  }
  for (int b = 0; b < m; b += kQsaRowsBatch) {
    const int rows = std::min(kQsaRowsBatch, m - b);
    const SegW pos{words + static_cast<size_t>(b / kM) * word_stride, rec_stride, 0};  // == pos0 + b
    if (!owner) select_rows(b, rows);
    if (whole || b < dense_end || sparse_fa) continue;  // (a dense batch selects nothing: its rows hold <= kQsaTopBlocks blocks)
    const QsaScratch u = batch_of(b);
    e.attn = traced(QsaStage::attention, attn_kv(q, s, rows, c, pos, u, tpw));
    if (split)  // the batch's states to the partner / pend
      e.merge = traced(QsaStage::attention, merge_send(q, s, rows, pos, u.part, u.sel_n, rs.pend, rs.pair, rs.pair_parity, b));
    else
      e.merge = traced(QsaStage::attention, merge(q, s, rows, w.qkv.n, pos, u, tpw));
  }
  if (sparse_fa && dense_end < m)
    e.attn = traced(QsaStage::attention, qsa_sparse_fa(q, gs, dense_end, m - dense_end, gc, words, rs.sel, rs.sel_n, rs.y, w.qkv.n, rs.q, rs.attn));
  if (whole) {
    QsaScratch u = batch_of(0);  // the call's rows of q / sel / sel_n
    u.pend = rs.pend, u.pair = rs.pair, u.pair_parity = rs.pair_parity;
    e.attn = traced(QsaStage::attention, attn_kv(q, s, m, c, all, u, kQsaSplitPfTiles));
  }
  // the split: one combine of the pair's states over the call's rows
  if (split) e.merge = traced(QsaStage::attention, pair_combine(q, s, m, w.qkv.n, rs.y, rs.pend, rs.pair, rs.pair_parity, rs.attn));
  if (wire && wire->split && wire->send) {
    // the peer's rows first, their copy beside the own rows
    const int H = s.hidden, K = s.o_k();
    // (four cards = every other card's rows, [0, lo) and [hi, m); two: the peer's, the same launch)
    auto o_rows = [&](int r0, int rn) {
      return traced(QsaStage::out, pf_dense(q, rn, w.o, rs.attn + static_cast<size_t>(r0) * K, K, PfOut{rs.partial + static_cast<size_t>(r0) * H, nullptr, H}, rs.a8.on()));
    };
    int lo = 0, hi = 0;
    pair_split_owner_rows(s.card, m, &lo, &hi, wire->send->sp->cards);
    if (lo > 0) o_rows(0, lo);
    if (hi < m) o_rows(hi, m - hi);
    e.send = traced(QsaStage::out, pair_split_send(q, wire->send->side, s.card, m, H, rs.partial, *wire->send->sp, wire->send->seq));
    if (hi > lo) e.o = o_rows(lo, hi - lo);
  } else {
    e.o = traced(QsaStage::out, pf_dense(q, m, w.o, rs.attn, s.o_k(), PfOut{rs.partial, nullptr, s.hidden}, rs.a8.on()));
  }
  if (!wire || !wire->split) e.reduce = traced(QsaStage::out, pair_reduce_rows(q, m, s.hidden, rs.partial, wire, wire_parity, out));
  return e;
}

}  // namespace xenithium::kernels
