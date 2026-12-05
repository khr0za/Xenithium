// Xenithium · the QSA prefill's sparse rows on one work-group per (row, kv head) (qsa_rows with XEN_PF_ATTN2=2).
//
// A row past the dense range attends its own selection (kQsaTopBlocks blocks of kQsaCompress tokens, plus the open
// block's tail): no K / V is shared between rows, so the work-group is one row's: the kv head's 8 q heads are the 8 DPAS
// rows, kItems items split the row's tokens by 16-token units (unit u to item u % kItems), each with its own online
// softmax over all 256 dims of o (q in registers, o 128 GRF of fp32). An item gathers its unit's K rows (int8 codes
// widened exactly to bf16 DPAS operands, 64 dims at a time), its V rows (int4 codes widened exactly) and their scales
// straight from the cache: no SLM staging, no partials per tile group, no merge launch. At the end the items' states
// combine through SLM (M = max m_i, o = sum o_i exp(m_i - M), l likewise) and item 0 writes the gated bf16 output.
// The arithmetic per score and per P.V is the dense flash body's (qsa_dense_fa / gqa_attn_fa: q.k chained over the
// 16-dim chunks, P x the V group's scale split as bf16 hi + lo); the order of the softmax's sums is this kernel's own
// (16-token units, then the items' merge). Its own TU at 256 GRF (xenithium_kernels_xl).
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/experimental/esimd/math.hpp>  // fma (the dense rows' group sum)

#include <cmath>
#include <stdexcept>

#include "xenithium/kernels/attention/gqa.hpp"

namespace xenithium::kernels {
namespace {

namespace esimd = sycl::ext::intel::esimd;
namespace xmx = esimd::xmx;
using bf16 = gqa_bf16;

constexpr int kD = kQsaDim, kDc = kD / 16, kOp = 256;
constexpr int kItems = 2;                  // items per (row, kv head)
constexpr int kHalf = 4 * kD;               // o floats per merge pass: 8 dc x [head][16]
constexpr int kSlm = (kItems - 1) * (kHalf + 16) * 4;
static_assert(kQsaV4Group == 32 && kQsaV4Scales == 8, "int8-v4: one bf16 V scale per 32 dims");

// 16 tokens x 16 dims bf16 (row-major [tok][dim]) -> the q.k B operand (k = dims, n = tokens): dword pairs transposed
inline esimd::simd<bf16, kOp> k_op(esimd::simd<bf16, kOp> v) SYCL_ESIMD_FUNCTION {
  esimd::simd<uint32_t, 128> kd = v.template bit_cast_view<uint32_t>();
  esimd::simd<uint32_t, 128> bd;
#pragma unroll
  for (int pp = 0; pp < 8; ++pp) bd.template select<16, 1>(pp * 16) = kd.template select<16, 8>(pp);
  return bd.template bit_cast_view<bf16>();
}
// 16 tokens x 16 dims -> the P.V B operand (k = tokens, n = dims): token pairs interleaved
inline esimd::simd<bf16, kOp> v_op(esimd::simd<bf16, kOp> v) SYCL_ESIMD_FUNCTION {
  esimd::simd<bf16, kOp> bv;
#pragma unroll
  for (int qq = 0; qq < 8; ++qq) {
    bv.template select<16, 2>(qq * 32) = v.template select<16, 1>(2 * qq * 16);
    bv.template select<16, 2>(qq * 32 + 1) = v.template select<16, 1>((2 * qq + 1) * 16);
  }
  return bv;
}

class QsaSparseFaK;

}  // namespace

// rows r0 .. r0 + n - 1 of the chunk (row r at position rec[kSegPos] + r); sel / sel_n indexed by the chunk's row
sycl::event qsa_sparse_fa(sycl::queue &q, const GqaShape &s, int r0, int n, const GqaCache &c, const int32_t *rec, const int32_t *sel,
                          const int32_t *sel_n, const float *y, int ldy, const gqa_bf16 *qb, gqa_bf16 *attn) {
  if (s.kv != QsaKv::i8v4 || s.head_dim != kD || s.grp() != 8 || !s.gate || s.window > 0 || c.ring_pages > 0 || n < 1 || r0 < 0)
    throw std::invalid_argument("qsa_sparse_fa: built for the int8-v4 KV, 8 q heads per kv head at head_dim 256 with the gate");
  constexpr int G = 8;
  const int hq = s.hq(), hkv = s.hkv();
  const uint8_t *kp = c.k, *vp = c.v;
  const float *ksp = c.ks;
  const uint32_t *vsp = reinterpret_cast<const uint32_t *>(c.vs);
  const int32_t *pages0 = c.pages;
  const int slot_pages = c.slot_pages;
  return q.parallel_for<QsaSparseFaK>(sycl::nd_range<1>(static_cast<size_t>(n) * hkv * kItems, kItems), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
    esimd::slm_init<kSlm>();
    const int g = static_cast<int>(it.get_group(0)), i = static_cast<int>(it.get_local_id(0));
    const int r = r0 + g / hkv, kvh = g % hkv;
    const int32_t *pages = pages0 + static_cast<size_t>(rec[kSegSlot]) * slot_pages;
    const int p = rec[kSegPos] + r, nblk = (p + 1) / kQsaCompress;
    const bool every = nblk <= kQsaTopBlocks;
    const int nsel = every ? nblk : sel_n[r];
    const int nin = nsel * kQsaCompress;                  // tokens of the selected blocks
    const int ntok = nin + (p + 1 - nblk * kQsaCompress);  // + the open block's tail
    const int32_t *rsel = sel + static_cast<size_t>(r) * kQsaTopBlocks;
    // q of the 8 heads as A operands [dc][head][16 dims]
    esimd::simd<bf16, kDc * 128> qa;
#pragma unroll
    for (int h = 0; h < G; ++h) {
      esimd::simd<bf16, kD> row = esimd::block_load<bf16, kD>(qb + (static_cast<size_t>(r) * hq + kvh * G + h) * kD);
#pragma unroll
      for (int dc = 0; dc < kDc; ++dc) qa.template select<16, 1>(dc * 128 + h * 16) = row.template select<16, 1>(dc * 16);
    }
    esimd::simd<float, kDc * 128> oa(0.f);  // [dc][head][16 dims]
    esimd::simd<float, 8> m_run(-INFINITY), l_run(0.f);
    const esimd::simd<int32_t, 16> ti(0, 1);
    constexpr float kmul = 1.f / 16.f;
    // unit u's 16 token slots (dead lanes repeat the last token, masked)
    auto slots_of = [&](int u) SYCL_ESIMD_FUNCTION {
      esimd::simd<int32_t, 16> ltc = ti + u * 16;
      ltc.merge(esimd::simd<int32_t, 16>(ntok - 1), ltc >= ntok);
      esimd::simd<int32_t, 16> pos;
      if (every) {
        pos = ltc;
      } else {
        esimd::simd<int32_t, 16> bi = ltc >> 2;
        bi.merge(esimd::simd<int32_t, 16>(nsel - 1), bi >= nsel);
        const esimd::simd<int32_t, 16> sb = esimd::gather<int32_t, 16>(rsel, esimd::simd<uint32_t, 16>(bi) * 4u);
        pos = sb * kQsaCompress + (ltc & (kQsaCompress - 1));
        pos.merge(ltc - nin + nblk * kQsaCompress, ltc >= nin);
      }
      const esimd::simd<int32_t, 16> pg = esimd::gather<int32_t, 16>(pages, esimd::simd<uint32_t, 16>(pos >> 6) * 4u);
      return esimd::simd<uint32_t, 16>((pg * hkv + kvh) * kQsaPage + (pos & (kQsaPage - 1)));
    };
    constexpr auto pfp = esimd::properties{esimd::cache_hint_L1<esimd::cache_hint::cached>, esimd::cache_hint_L2<esimd::cache_hint::cached>};
    // the lines of a unit's K / V rows and scales into the caches (one dword per 64-byte line)
    auto prefetch_unit = [&](esimd::simd<uint32_t, 16> us) SYCL_ESIMD_FUNCTION {
#pragma unroll
      for (int j = 0; j < kD / 64; ++j) esimd::prefetch<uint32_t, 16, 1>(reinterpret_cast<const uint32_t *>(kp), us * static_cast<uint32_t>(kD) + j * 64u, pfp);
#pragma unroll
      for (int j = 0; j < kD / 128; ++j) esimd::prefetch<uint32_t, 16, 1>(reinterpret_cast<const uint32_t *>(vp), us * static_cast<uint32_t>(kD / 2) + j * 64u, pfp);
      esimd::prefetch<uint32_t, 16, 1>(vsp, us * 16u, pfp);
      esimd::prefetch<float, 16, 1>(ksp, us * 4u, pfp);
    };
    esimd::simd<uint32_t, 16> nslot = slots_of(i);
#pragma unroll 1
    for (int u = i; u * 16 < ntok; u += kItems) {
      const esimd::simd_mask<16> dead = (ti + u * 16) >= ntok;
      const esimd::simd<uint32_t, 16> uslot = nslot;
      if ((u + kItems) * 16 < ntok) {  // the next unit's slots, its lines on their way while this one computes
        nslot = slots_of(u + kItems);
        prefetch_unit(nslot);
      }
      // ---- q.k: S [head][16 tokens], 64 dims of K at a time ----
      esimd::simd<float, 128> cc(0.f);
#pragma unroll
      for (int part = 0; part < 4; ++part) {
        esimd::simd<uint8_t, 16 * 64> raw;
#pragma unroll
        for (int t = 0; t < 16; ++t) raw.template select<64, 1>(t * 64) = esimd::block_load<uint8_t, 64>(kp + static_cast<size_t>(static_cast<uint32_t>(uslot[t])) * kD + part * 64);
        auto r2 = raw.template bit_cast_view<int8_t, 16, 64>();
#pragma unroll
        for (int d4 = 0; d4 < 4; ++d4) {
          const esimd::simd<int8_t, kOp> sb = r2.template select<16, 1, 16, 1>(0, d4 * 16);
          const esimd::simd<float, kOp> f = sb;
          const esimd::simd<bf16, kOp> b = k_op(esimd::simd<bf16, kOp>(f));
          const int dc = part * 4 + d4;
          cc = xmx::dpas<8, 8, float, float, bf16, bf16>(cc, b, esimd::simd<bf16, 128>(qa.template select<128, 1>(dc * 128)));
        }
      }
      // ---- online softmax per head; P x the V group's scale, hi + lo ----
      const esimd::simd<float, 16> ks = esimd::gather<float, 16>(ksp, uslot * 4u);
      esimd::simd<float, 128> pw;
      esimd::simd<float, 8> alv;
#pragma unroll
      for (int h = 0; h < G; ++h) {
        esimd::simd<float, 16> sv = cc.template select<16, 1>(h * 16) * kmul;
        sv *= ks;
        sv.merge(esimd::simd<float, 16>(-INFINITY), dead);
        const float mt = esimd::hmax<float>(sv);
        const float mo = m_run[h];
        const float mn = mo > mt ? mo : mt;
        const esimd::simd<float, 1> al = esimd::exp(esimd::simd<float, 1>(mo - mn));
        esimd::simd<float, 16> pe = esimd::exp(sv - mn);
        pe.merge(esimd::simd<float, 16>(0.f), dead);
        l_run[h] = l_run[h] * static_cast<float>(al[0]) + esimd::reduce<float>(pe, std::plus<>());
        m_run[h] = mn;
        pw.template select<16, 1>(h * 16) = pe;
        alv[h] = al[0];
      }
      if ((alv != 1.f).any()) {
        esimd::simd<float, 128> ar;
#pragma unroll
        for (int h = 0; h < G; ++h) ar.template select<16, 1>(h * 16) = static_cast<float>(alv[h]);
#pragma unroll
        for (int dc = 0; dc < kDc; ++dc) oa.template select<128, 1>(dc * 128) *= ar;
      }
      // ---- P.V: V rows (128 bytes of int4 codes per token), per 32-dim group its scale folded into P ----
#pragma unroll
      for (int g4 = 0; g4 < kQsaV4Scales / 2; ++g4) {
        // 64 dims = 32 bytes of each token's V row
        esimd::simd<uint8_t, 16 * 32> vraw;
#pragma unroll
        for (int t = 0; t < 16; ++t)
          vraw.template select<32, 1>(t * 32) = esimd::block_load<uint8_t, 32>(vp + static_cast<size_t>(static_cast<uint32_t>(uslot[t])) * (kD / 2) + g4 * 32);
        auto v2 = vraw.template bit_cast_view<uint8_t, 16, 32>();
        // the scales of groups 2 g4, 2 g4 + 1 (one dword per token)
        const esimd::simd<uint32_t, 16> dw = esimd::gather<uint32_t, 16>(vsp, uslot * 16u + static_cast<uint32_t>(g4 * 4));
#pragma unroll
        for (int gh = 0; gh < 2; ++gh) {
          const int gr = g4 * 2 + gh;
          esimd::simd<uint32_t, 16> sbits = gh ? esimd::simd<uint32_t, 16>(dw & 0xFFFF0000u) : esimd::simd<uint32_t, 16>(dw << 16);
          esimd::simd<float, 16> sc = sbits.template bit_cast_view<float>();
          sc.merge(esimd::simd<float, 16>(0.f), dead);  // a dead lane's scale (and code) may be anything
          esimd::simd<float, 128> pg;
#pragma unroll
          for (int h = 0; h < G; ++h) pg.template select<16, 1>(h * 16) = pw.template select<16, 1>(h * 16) * sc;
          const esimd::simd<bf16, 128> gh8 = pg;
          const esimd::simd<bf16, 128> gl8 = pg - esimd::simd<float, 128>(gh8);
#pragma unroll
          for (int d2 = 0; d2 < 2; ++d2) {
            const int dc = gr * 2 + d2;
            const esimd::simd<int16_t, 128> bb = esimd::simd<uint8_t, 128>(v2.template select<16, 1, 8, 1>(0, (gh * 2 + d2) * 8));
            const esimd::simd<int16_t, 128> lo = (bb & 15) - ((bb & 8) << 1), hi = (bb >> 4) - ((bb & 128) >> 3);
            esimd::simd<bf16, kOp> b;
            b.template select<128, 2>(0) = esimd::simd<float, 128>(lo);
            b.template select<128, 2>(1) = esimd::simd<float, 128>(hi);
            const esimd::simd<bf16, kOp> bv = v_op(b);
            esimd::simd<float, 128> o8 = oa.template select<128, 1>(dc * 128);
            o8 = xmx::dpas<8, 8, float, float, bf16, bf16>(o8, bv, gh8);
            o8 = xmx::dpas<8, 8, float, float, bf16, bf16>(o8, bv, gl8);
            oa.template select<128, 1>(dc * 128) = o8;
          }
        }
      }
    }
    // ---- the items' states combine (SLM, two passes of 8 dc); item 0 finishes: o / l, bf16, gate ----
    auto sbase = [](int j) SYCL_ESIMD_FUNCTION { return static_cast<uint32_t>((j - 1) * (kHalf + 16) * 4); };
    esimd::simd<float, 8> e0, L, ej[kItems];
#pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
      if (pass) esimd::barrier();  // item 0 has read the first pass
      if (i > 0) {
#pragma unroll
        for (int d = 0; d < kDc / 2; ++d) esimd::slm_block_store<float, 128>(sbase(i) + d * 512, oa.template select<128, 1>((pass * kDc / 2 + d) * 128));
        if (pass == 0) {
          esimd::slm_block_store<float, 8>(sbase(i) + kHalf * 4, m_run);
          esimd::slm_block_store<float, 8>(sbase(i) + (kHalf + 8) * 4, l_run);
        }
      }
      esimd::barrier();
      if (i == 0) {
        if (pass == 0) {
          esimd::simd<float, 8> M = m_run, mj[kItems], lj[kItems];
#pragma unroll
          for (int j = 1; j < kItems; ++j) {
            mj[j] = esimd::slm_block_load<float, 8>(sbase(j) + kHalf * 4);
            lj[j] = esimd::slm_block_load<float, 8>(sbase(j) + (kHalf + 8) * 4);
            M = esimd::max(M, mj[j]);
          }
          e0 = esimd::exp(m_run - M);
          L = l_run * e0;
#pragma unroll
          for (int j = 1; j < kItems; ++j) {
            ej[j] = esimd::exp(mj[j] - M);
            ej[j].merge(esimd::simd<float, 8>(0.f), mj[j] == -INFINITY);
            L += lj[j] * ej[j];
          }
        }
#pragma unroll
        for (int h = 0; h < G; ++h) {
          const int hh = kvh * G + h;
          bf16 *op = attn + (static_cast<size_t>(r) * hq + hh) * kD;
          const float *gp = y + static_cast<size_t>(r) * ldy + hh * 2 * kD + kD;
#pragma unroll
          for (int d = 0; d < kDc / 2; ++d) {
            const int dc = pass * kDc / 2 + d;
            esimd::simd<float, 16> ov = oa.template select<16, 1>(dc * 128 + h * 16) * static_cast<float>(e0[h]);
#pragma unroll
            for (int j = 1; j < kItems; ++j) ov += esimd::slm_block_load<float, 16>(sbase(j) + (d * 128 + h * 16) * 4) * static_cast<float>(ej[j][h]);
            const esimd::simd<float, 16> a = esimd::simd<bf16, 16>(ov / static_cast<float>(L[h]));
            const esimd::simd<float, 16> gt = esimd::simd<bf16, 16>(esimd::block_load<float, 16>(gp + dc * 16));
            const esimd::simd<float, 16> sg = esimd::simd<bf16, 16>(esimd::simd<float, 16>(1.f) / (esimd::simd<float, 16>(1.f) + esimd::exp(-gt)));
            esimd::block_store<bf16, 16>(op + dc * 16, esimd::simd<bf16, 16>(a * sg));
          }
        }
      }
    }
  });
}


// ---- the dense rows, bit for bit (XEN_PF_ATTN2=1): attn<int8-v4, 8 heads, kQsaPfTiles>'s partials with K / V staged once
// per block of rows. One work-group per (kXRows rows, kv head, tile group of kQsaPfTiles tiles); item i = row i of the
// block with all 8 q heads as its DPAS rows (attn's) and all 256 dims of o. Per 64-token tile the items stage K and V
// once into SLM as bf16 DPAS operands (int8 / int4 codes widen exactly), then each item runs attn's arithmetic for its
// row: the score of 16 tokens = the 16 partials of 16 dims (one zero-accumulator DPAS each) summed in dims order, x 1/16
// x the K scale; the tile's softmax per head (max, exp, the 64-lane sum), the group's online state (alpha, beta), P x the
// V group's scale split as bf16 hi + lo, o accumulated sub by sub. The group's (o, max, sum) go to part in attn's
// partial layout with kXG groups per (row, kv head); merge (qsa.cpp, row_tiles = kXG) then finishes as for attn.
namespace {
constexpr int kPartStride = kD + 16;  // qsa.cpp: o [256] | max, sum
constexpr int kXRows = 16;
constexpr int kXG = (kQsaTiles + kQsaPfTiles - 1) / kQsaPfTiles;
constexpr int kSubs = kQsaTile / 16, kOpBytes = kOp * 2;
constexpr int kXKOff = 0, kXVOff = kDc * kSubs * kOpBytes, kXSlm = 2 * kDc * kSubs * kOpBytes;  // 64 KB
class QsaDenseXK;
}  // namespace

sycl::event qsa_dense_x(sycl::queue &q, int hkv, int aq, int r0, int n, const GqaCache &c, const int32_t *rec, const gqa_bf16 *qb, float *part) {
  static_assert(kQsaTile == 64 && kQsaPage == 64 && kQsaPfTiles == 8, "a tile = one KV page; 8 tiles per group");
  constexpr int G = 8, kTile = kQsaTile;
  constexpr int kUw = 64, kUdc = kUw / 16, kUnits = kSubs * (kD / kUw);  // staging units: 16 tokens x 64 bytes
  const uint8_t *kp = c.k, *vp = c.v;
  const float *ksp = c.ks;
  const uint32_t *vsp = reinterpret_cast<const uint32_t *>(c.vs);
  const int32_t *pages0 = c.pages;
  const int slot_pages = c.slot_pages;
  const int blocks = (n + kXRows - 1) / kXRows;
  return q.parallel_for<QsaDenseXK>(sycl::nd_range<1>(static_cast<size_t>(blocks) * hkv * kXG * kXRows, kXRows), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
    esimd::slm_init<kXSlm>();
    const int g = static_cast<int>(it.get_group(0)), i = static_cast<int>(it.get_local_id(0));
    const int tg = g % kXG, kvh = (g / kXG) % hkv, blk = g / (kXG * hkv);
    const int32_t *pages = pages0 + static_cast<size_t>(rec[kSegSlot]) * slot_pages;
    const int P0 = rec[kSegPos] + r0;  // the call's row 0
    const int rb = blk * kXRows, nrows = n - rb < kXRows ? n - rb : kXRows;
    const int ntok_max = P0 + rb + nrows;  // the block's last row's tokens
    const int tile0 = tg * kQsaPfTiles;
    if (tile0 * kTile >= ntok_max) return;
    const int tl_end = (ntok_max + kTile - 1) / kTile, ntg = tl_end - tile0 < kQsaPfTiles ? tl_end - tile0 : kQsaPfTiles;
    const bool live = i < nrows;
    const int jj = live ? i : 0, ntok = P0 + rb + jj + 1;
    const bool has = live && tile0 * kTile < ntok;
    esimd::simd<bf16, kDc * 128> qa;  // [dc][head][16 dims]
#pragma unroll
    for (int h = 0; h < G; ++h) {
      esimd::simd<bf16, kD> row = esimd::block_load<bf16, kD>(qb + (static_cast<size_t>(r0 + rb + jj) * aq + kvh * G + h) * kD);
#pragma unroll
      for (int dc = 0; dc < kDc; ++dc) qa.template select<16, 1>(dc * 128 + h * 16) = row.template select<16, 1>(dc * 16);
    }
    esimd::simd<float, kDc * 128> oa(0.f);  // [dc][head][16 dims]
    esimd::simd<float, 8> Mrun(-INFINITY), Lrun(0.f);
    const esimd::simd<int32_t, kTile> ti(0, 1);
    const esimd::simd<int32_t, 16> t16(0, 1);
    const float kmul = 1.f / 16.f;
    constexpr auto pfp = esimd::properties{esimd::cache_hint_L1<esimd::cache_hint::cached>, esimd::cache_hint_L2<esimd::cache_hint::cached>};
#pragma unroll 1
    for (int tt = 0; tt < ntg; ++tt) {
      const int tile = tile0 + tt, t0 = tile * kTile;
      const size_t slot = (static_cast<size_t>(pages[tile]) * hkv + kvh) * kQsaPage;
      esimd::barrier();  // the previous tile's readers are done
#pragma unroll 1
      for (int u = i; u < 2 * kUnits; u += kXRows) {
        const bool isv = u >= kUnits;
        const int uu = isv ? u - kUnits : u, sub = uu / (kD / kUw), gw = uu % (kD / kUw);
        if (isv) {  // 16 tokens x 64 dims = 32 bytes of each 128-byte V row; nibbles widen exactly
          esimd::simd<uint8_t, 16 * kUw / 2> raw = esimd::load_2d<uint8_t, kUw / 2, 16>(vp + slot * (kD / 2), kD / 2 - 1, kQsaPage - 1, kD / 2 - 1, gw * kUw / 2, sub * 16);
          auto r2 = raw.template bit_cast_view<uint8_t, 16, kUw / 2>();
#pragma unroll
          for (int d4 = 0; d4 < kUdc; ++d4) {
            const esimd::simd<int16_t, 128> bb = esimd::simd<uint8_t, 128>(r2.template select<16, 1, 8, 1>(0, d4 * 8));
            const esimd::simd<int16_t, 128> lo = (bb & 15) - ((bb & 8) << 1), hi = (bb >> 4) - ((bb & 128) >> 3);
            esimd::simd<bf16, kOp> b;
            b.template select<128, 2>(0) = esimd::simd<float, 128>(lo);
            b.template select<128, 2>(1) = esimd::simd<float, 128>(hi);
            esimd::slm_block_store<bf16, kOp>(static_cast<uint32_t>(kXVOff + (sub * kDc + gw * kUdc + d4) * kOpBytes), v_op(b));
          }
        } else {
          esimd::simd<uint8_t, 16 * kUw> raw = esimd::load_2d<uint8_t, kUw, 16>(kp + slot * kD, kD - 1, kQsaPage - 1, kD - 1, gw * kUw, sub * 16);
          auto r2 = raw.template bit_cast_view<int8_t, 16, kUw>();
#pragma unroll
          for (int d4 = 0; d4 < kUdc; ++d4) {
            const esimd::simd<int8_t, kOp> sb = r2.template select<16, 1, 16, 1>(0, d4 * 16);
            const esimd::simd<float, kOp> f = sb;
            esimd::slm_block_store<bf16, kOp>(static_cast<uint32_t>(kXKOff + ((gw * kUdc + d4) * kSubs + sub) * kOpBytes), k_op(esimd::simd<bf16, kOp>(f)));
          }
        }
      }
      esimd::barrier();  // the tile is staged
      if (tt + 1 < ntg) {  // the next tile's units into the caches while this one computes
        const size_t nslot = (static_cast<size_t>(pages[tile + 1]) * hkv + kvh) * kQsaPage;
#pragma unroll 1
        for (int u = i; u < 2 * kUnits; u += kXRows) {
          const bool isv = u >= kUnits;
          const int uu = isv ? u - kUnits : u, sub = uu / (kD / kUw), gw = uu % (kD / kUw);
          if (isv) esimd::prefetch_2d<uint8_t, kUw / 2, 16>(vp + nslot * (kD / 2), kD / 2 - 1, kQsaPage - 1, kD / 2 - 1, gw * kUw / 2, sub * 16, pfp);
          else esimd::prefetch_2d<uint8_t, kUw, 16>(kp + nslot * kD, kD - 1, kQsaPage - 1, kD - 1, gw * kUw, sub * 16, pfp);
        }
      }
      if (!has || t0 >= ntok) continue;
      const int nt = ntok - t0 < kTile ? ntok - t0 : kTile;
      // ---- scores: per 16 tokens the 16 dim groups' partials (zero accumulator each) summed in order ----
      esimd::simd<float, kSubs * 128> S(0.f);  // [sub][head][16 tokens]
#pragma unroll
      for (int sub = 0; sub < kSubs; ++sub) {
        if (sub * 16 < nt) {
          esimd::simd<float, 128> acc(0.f);
#pragma unroll
          for (int dg = 0; dg < kDc; ++dg) {
            const esimd::simd<bf16, kOp> b = esimd::slm_block_load<bf16, kOp>(static_cast<uint32_t>(kXKOff + (dg * kSubs + sub) * kOpBytes));
            esimd::simd<float, 128> z(0.f);
            acc += xmx::dpas<8, 8, float, float, bf16, bf16>(z, b, esimd::simd<bf16, 128>(qa.template select<128, 1>(dg * 128)));
          }
          S.template select<128, 1>(sub * 128) = acc;
        }
      }
      // ---- the tile's softmax per head, the group's online state ----
      const esimd::simd<float, kTile> ks = esimd::block_load<float, kTile>(ksp + slot);
      esimd::simd<float, 8> alv;
#pragma unroll
      for (int h = 0; h < G; ++h) {
        esimd::simd<float, kTile> sv;
#pragma unroll
        for (int sub = 0; sub < kSubs; ++sub) sv.template select<16, 1>(sub * 16) = S.template select<16, 1>(sub * 128 + h * 16);
        sv = sv * kmul;
        sv *= ks;
        sv.merge(esimd::simd<float, kTile>(-INFINITY), ti >= nt);
        const float mx = esimd::hmax<float>(sv);
        esimd::simd<float, kTile> pe = esimd::exp(sv - mx);
        pe.merge(esimd::simd<float, kTile>(0.f), ti >= nt);
        const float l = esimd::reduce<float>(pe, std::plus<>());
        float Mr = Mrun[h], Lr = Lrun[h];
        const float Mn = Mr > mx ? Mr : mx;
        esimd::simd<float, 2> d2;
        d2[0] = Mr - Mn;
        d2[1] = mx - Mn;
        const esimd::simd<float, 2> e2 = esimd::exp(d2);
        const float al = e2[0], be = e2[1];
        pe *= be;
        // attn's Lrun * al + l * be as its build contracts it: one fma over (Lrun, al), l * be rounded (checked
        // against attn's partials; the plain expression contracts the other way here)
        Lr = sycl::ext::intel::experimental::esimd::fma(esimd::simd<float, 1>(Lr), esimd::simd<float, 1>(al), esimd::simd<float, 1>(l * be))[0];
        Mr = Mn;
        Mrun[h] = Mr;
        Lrun[h] = Lr;
        alv[h] = al;
#pragma unroll
        for (int sub = 0; sub < kSubs; ++sub) S.template select<16, 1>(sub * 128 + h * 16) = pe.template select<16, 1>(sub * 16);
      }
#pragma unroll
      for (int h = 0; h < G; ++h) {
        const float a = alv[h];
#pragma unroll
        for (int dc = 0; dc < kDc; ++dc) oa.template select<16, 1>(dc * 128 + h * 16) *= a;
      }
      // ---- P V: per 16 tokens and 32-dim V group, P x the group's scale, hi + lo ----
#pragma unroll
      for (int sub = 0; sub < kSubs; ++sub) {
        if (sub * 16 >= nt) break;
        esimd::simd<uint32_t, 64> sw = esimd::block_load<uint32_t, 64>(vsp + (slot + sub * 16) * 4);  // 8 bf16 scales per token
        const esimd::simd_mask<16> dead = (t16 + sub * 16) >= nt;
        const esimd::simd<float, 128> pw0 = S.template select<128, 1>(sub * 128);
#pragma unroll
        for (int gr = 0; gr < kD / 32; ++gr) {
          const esimd::simd<uint32_t, 16> dw = sw.template select<16, 4>(gr / 2);
          esimd::simd<uint32_t, 16> fb = (gr & 1 ? dw >> 16 : dw & 0xFFFFu) << 16;
          esimd::simd<float, 16> vsg = fb.template bit_cast_view<float>();
          vsg.merge(esimd::simd<float, 16>(0.f), dead);  // a slot past the row (maybe unwritten): attn's P there is 0 x a finite scale
          esimd::simd<float, 128> pw = pw0;
#pragma unroll
          for (int h = 0; h < G; ++h) pw.template select<16, 1>(h * 16) *= vsg;
          const esimd::simd<bf16, 128> ph = pw;
          const esimd::simd<bf16, 128> pl = pw - esimd::simd<float, 128>(ph);
#pragma unroll
          for (int d2 = 0; d2 < 2; ++d2) {
            const int dc = gr * 2 + d2;
            const esimd::simd<bf16, kOp> b = esimd::slm_block_load<bf16, kOp>(static_cast<uint32_t>(kXVOff + (sub * kDc + dc) * kOpBytes));
            esimd::simd<float, 128> o8 = oa.template select<128, 1>(dc * 128);
            o8 = xmx::dpas<8, 8, float, float, bf16, bf16>(o8, b, ph);
            o8 = xmx::dpas<8, 8, float, float, bf16, bf16>(o8, b, pl);
            oa.template select<128, 1>(dc * 128) = o8;
          }
        }
      }
    }
    if (!has) return;
    float *pb = part + ((static_cast<size_t>(rb + i) * hkv + kvh) * kXG + tg) * G * kPartStride;
#pragma unroll
    for (int h = 0; h < G; ++h) {
#pragma unroll
      for (int dc = 0; dc < kDc; ++dc) esimd::block_store<float, 16>(pb + h * kPartStride + dc * 16, oa.template select<16, 1>(dc * 128 + h * 16));
      esimd::simd<float, 2> ml;
      ml[0] = Mrun[h];
      ml[1] = Lrun[h];
      esimd::block_store<float, 2>(pb + h * kPartStride + kD, ml);
    }
  });
}

}  // namespace xenithium::kernels
