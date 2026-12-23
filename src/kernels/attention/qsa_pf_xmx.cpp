// Changed by khr0za.
// Xenithium · the QSA prefill attention on integer XMX (qsa_pf_xmx.hpp) for int8-v4 KV at 8 or 6 q heads per kv head.
//
// The SIMD prefill kernel (qsa.cpp attn) widens every int8 K code and int4 V code to bf16 before its multiplies. This
// one keeps the codes as stored and puts q and P into integer codes instead.
//
// A work-group = (row, kv head, 512-token tile group), four items; item i owns dims [64 i, 64 i + 64) of o and heads
// 2 i, 2 i + 1 of the softmax state. The group's tokens go 64 per step, three phases a step:
//  A. scores: item i takes tokens 16 i .. 16 i + 15 of the step for all 8 heads. q (bf16) is a 24-bit code per head,
//     Q = rne(q 65536 / s), s = the smallest power of two >= amax / 127, split Q = hi 2^16 + mid 2^8 + lo (balanced
//     int8 digits, made once per (row, kv head) by qcodes() into QsaScratch::xmx_qcodes): hi, mid and lo against the
//     tokens' int8 K codes on s8 x s8 DPAS, chained over the 8 dim groups in int32 (|hi . k| << 8 + mid . k < 2^31;
//     int8 K has one scale per token), so score = ((hi . k << 8 + mid . k) 256 + lo . k) x the token's K scale x s /
//     65536 / 16. The code is q within amax 2^-24 (exact for every element >= amax 2^-15): bf16 q's own bits survive
//     next to a 64x outlier dim, where a 16-bit code did not. K comes in by one LSC gather per dim group (16 lanes =
//     the item's tokens, 8 dwords each: element-major order is the B operand's [dword row][token]). Scores -> SLM.
//  B. softmax: item i, heads 2 i and 2 i + 1, over the 64 scores: the running max / sum, P = exp(s - max) -> SLM, the
//     heads' rescale of o -> SLM.
//  C. P V: every item over its 64 dims, 32 tokens at a time: P' = P x the V scale as a 24-bit unsigned code per
//     (head, 32-dim group) against S = a power of two >= the 32 tokens' largest P' (bytes hi | mid | lo), V's int4
//     codes as stored, 8 tokens' nibbles of a dim per dword (an 8 x 8 nibble transpose by three delta swaps), as the
//     s4 operand of u8 x s4 DPAS: (hi . v << 8) + mid . v exact in int32 (< 2^25), lo . v apart, o += (hm 256 + lo) x
//     S / 2^24.
// The next step's token slots and K scales are found during this step. The kernels are built in the 256-GRF library:
// at 128 GRF phase A's K operand spilled. Partials as attn<KV, G, kQsaPfTiles>'s (o unnormalised, max, sum per q
// head): merge folds them unchanged.
// G = 6 (Flash-Next on four cards) runs in the same 8 DPAS lanes: q's codes keep their 8-lane record with lanes 6 and 7
// zero (codes and scales; a lane's sums do not depend on the other lanes), the q rows and the partials are 6 heads
// wide, every loop over heads stops at G, and item 3 owns no head's softmax state but meets every barrier.
#include "attention/qsa_pf_xmx.hpp"

#include <cmath>
#include <functional>
#include <stdexcept>
#include <string>
#include <type_traits>

#include <sycl/ext/intel/esimd.hpp>

#include "xenithium/kernels/attention/vrot.hpp"
#include "xenithium/kernels/rows.hpp"

namespace xenithium::kernels {
namespace {

namespace esimd = sycl::ext::intel::esimd;
namespace xmx = esimd::xmx;

constexpr int kD = kQsaDim;                          // 256
constexpr int kG = kQsaPfXmxLanes;                   // q head lanes of a DPAS call (G of them hold a q head)
constexpr int kGrp = 32;                             // dims per DPAS K step / V scale
constexpr int kNGrp = kD / kGrp;                     // 8
constexpr int kDQ = 4;                               // items per work-group
constexpr int kDims = kD / kDQ;                      // 64 dims of o per item
constexpr int kNT = kDims / 16;                      // 16-dim P V tiles per item
constexpr int kStep = 16 * kDQ;                      // tokens per step
constexpr int kKDw = kD / 4;                         // 64 dwords of a token's K
constexpr int kVRow = kD / 2;                        // V code bytes per token
constexpr int kVDw = kDims / 8;                      // 8 dwords of an item's V quarter
constexpr int kScDw = kQsaV4Scales / 2;              // 4 dwords of bf16 V scale pairs per token
static_assert(kNGrp == kQsaV4Scales && kGrp == kQsaV4Group && kGrp == kVRotBlock, "a bf16 V scale and a rotated block per 32 dims");

// q's codes of one (row, kv head) in global memory (QsaRowsScratch::xmx_qcodes), bytes
constexpr int kQcPart = kNGrp * kG * kGrp;           // 2,048: one digit's codes [dim group 8][lane 8][32] int8
constexpr int kQsOff = 3 * kQcPart;                  // the lanes' q scales [8] (s / 65536 / 16), after the three digits
static_assert(kQsOff + kG * 4 <= kQsaPfXmxQcodeBytes, "a (row, kv head)'s codes and scales");
// SLM, bytes
constexpr int kTsOff = 0;                            // token slots [2 parities][64]
constexpr int kScOff = kTsOff + 2 * kStep * 4;       // scores [8][64]
constexpr int kPOff = kScOff + kG * kStep * 4;       // P [8][64]
constexpr int kAlOff = kPOff + kG * kStep * 4;       // o's rescale [8]
constexpr int kLOff = kAlOff + kG * 4;               // the finish: every head's sum [8]
constexpr int kQcOff = kLOff + kG * 4;               // the (row, kv head)'s three digits of q's codes [3][2,048]
constexpr int kSlm = kQcOff + 3 * kQcPart;           // 10,816
constexpr int kQcPiece = 256;
constexpr int kQcPiecesPerItem = 3 * kQcPart / (kDQ * kQcPiece);  // 6
static_assert(kQcPiecesPerItem * kDQ * kQcPiece == 3 * kQcPart, "the items' pieces cover the three digits");

// G: the q heads per kv head on the card (qsa_pf_xmx_heads); MEAN: see attend
template <int G, bool MEAN>
class QsaPfXmxK;
template <int G>
class QsaPfXmxQCodeK;

// a q head (qh: its 256 values) as the 24-bit code's three int8 digits and its scale s / 65536 / 16, into lane h of its
// (row, kv head)'s codes
inline void q_code_head(const qsa_bf16 *qh, int h, uint8_t *dst) SYCL_ESIMD_FUNCTION {
  const esimd::simd<float, kD> qf = esimd::block_load<qsa_bf16, kD>(qh);
  const float am = esimd::hmax<float>(esimd::abs<float>(qf));
  const float s0 = am > 1e-30f ? am / 127.f : 1.f;  // (tinier heads: every code 0)
  const float s = sycl::bit_cast<float>((sycl::bit_cast<uint32_t>(s0) + 0x007FFFFFu) & 0x7F800000u);
  const esimd::simd<int32_t, kD> Q = esimd::rnde<float>(qf * (65536.f / s));
  // balanced base-256 digits, each in [-128, 127] (|Q| <= 127 2^16: hi in [-127, 127])
  const esimd::simd<int32_t, kD> lo = ((Q + 128) & 255) - 128;
  const esimd::simd<int32_t, kD> q1 = (Q - lo) >> 8;
  const esimd::simd<int32_t, kD> mid = ((q1 + 128) & 255) - 128;
  const esimd::simd<int32_t, kD> hi = (q1 - mid) >> 8;
  esimd::simd<int8_t, kD> digit[3];
  digit[0] = hi;
  digit[1] = mid;
  digit[2] = lo;
#pragma unroll
  for (int pt = 0; pt < 3; ++pt)
#pragma unroll
    for (int g = 0; g < kNGrp; ++g) {
      esimd::simd<int8_t, kGrp> cg = digit[pt].template select<kGrp, 1>(g * kGrp);
      esimd::block_store<uint32_t, kGrp / 4>(reinterpret_cast<uint32_t *>(dst + pt * kQcPart + (g * kG + h) * kGrp), cg.template bit_cast_view<uint32_t>().read());
    }
  *reinterpret_cast<float *>(dst + kQsOff + h * 4) = s * (1.f / 1048576.f);  // s / 65536 / 16
}

// lane h of a (row, kv head)'s codes without a q head (G < 8): zero codes and a zero scale
inline void q_code_pad(int h, uint8_t *dst) SYCL_ESIMD_FUNCTION {
#pragma unroll
  for (int pt = 0; pt < 3; ++pt)
#pragma unroll
    for (int g = 0; g < kNGrp; ++g)
      esimd::block_store<uint32_t, kGrp / 4>(reinterpret_cast<uint32_t *>(dst + pt * kQcPart + (g * kG + h) * kGrp), esimd::simd<uint32_t, kGrp / 4>(0u));
  *reinterpret_cast<float *>(dst + kQsOff + h * 4) = 0.f;
}

// q's codes of every (row, kv head) of the batch (qrows: [rows][hkv x G][256]): an item per lane, so a lane past G
// reads no q
template <int G>
sycl::event qcodes(sycl::queue &q, int rows, int hkv, const qsa_bf16 *qrows, uint8_t *codes) {
  return q.parallel_for<QsaPfXmxQCodeK<G>>(
      sycl::nd_range<3>({static_cast<size_t>(rows), static_cast<size_t>(hkv), static_cast<size_t>(kG)}, {1, 1, static_cast<size_t>(kG)}),
      [=](sycl::nd_item<3> it) SYCL_ESIMD_KERNEL {
        const int r = static_cast<int>(it.get_group(0)), kvh = static_cast<int>(it.get_group(1)), h = static_cast<int>(it.get_local_id(2));
        const size_t rk = static_cast<size_t>(r) * hkv + kvh;
        uint8_t *dst = codes + rk * kQsaPfXmxQcodeBytes;
        if constexpr (G < kG)
          if (h >= G) {
            q_code_pad(h, dst);
            return;
          }
        q_code_head(qrows + (rk * G + h) * kD, h, dst);
      });
}

// the bf16 scale of group g (two per dword: the even group in the low half) of each lane's dword, as fp32
template <int N>
inline esimd::simd<float, N> scale_of(esimd::simd<uint32_t, N> dw, int g) SYCL_ESIMD_FUNCTION {
  esimd::simd<uint32_t, N> b = (g & 1) ? (dw & 0xFFFF0000u) : (dw << 16);
  return b.template bit_cast_view<float>();
}

// the 8 x 8 nibble transpose, lane-wise over 32 lanes: r(i) = t[32 i, 32 i + 32); r(i) nibble j -> r(j) nibble i
inline void nib_transpose8(esimd::simd<uint32_t, 256> &t) SYCL_ESIMD_FUNCTION {
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const esimd::simd<uint32_t, 32> a = t.template select<32, 1>(32 * i), b = t.template select<32, 1>(32 * (i + 4));
    const esimd::simd<uint32_t, 32> x = ((a >> 16) ^ b) & 0x0000FFFFu;
    t.template select<32, 1>(32 * (i + 4)) = b ^ x;
    t.template select<32, 1>(32 * i) = a ^ (x << 16);
  }
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const int i = (k & 1) + (k & 2) * 2;  // 0, 1, 4, 5
    const esimd::simd<uint32_t, 32> a = t.template select<32, 1>(32 * i), b = t.template select<32, 1>(32 * (i + 2));
    const esimd::simd<uint32_t, 32> x = ((a >> 8) ^ b) & 0x00FF00FFu;
    t.template select<32, 1>(32 * (i + 2)) = b ^ x;
    t.template select<32, 1>(32 * i) = a ^ (x << 8);
  }
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const int i = 2 * k;  // 0, 2, 4, 6
    const esimd::simd<uint32_t, 32> a = t.template select<32, 1>(32 * i), b = t.template select<32, 1>(32 * (i + 1));
    const esimd::simd<uint32_t, 32> x = ((a >> 4) ^ b) & 0x0F0F0F0Fu;
    t.template select<32, 1>(32 * (i + 1)) = b ^ x;
    t.template select<32, 1>(32 * i) = a ^ (x << 4);
  }
}

// MEAN: the kv head's V means (v_mean [hkv][256], QsaWeights::v_mean) added in the finish
template <int G, bool MEAN>
sycl::event attend(sycl::queue &q, int rows, int hkv, const QsaCache &c, const int32_t *rec, int rstride, int seg_rows, const int32_t *sel,
                   const int32_t *sel_n, const uint8_t *codes, const float *y, int ldy, qsa_bf16 *out, const float *v_mean) {
  static_assert(qsa_pf_xmx_heads(G), "8 or 6 heads in the 8 DPAS lanes, two per item's softmax");
  const uint32_t *kp = reinterpret_cast<const uint32_t *>(c.k);
  const uint8_t *vp = c.v;
  const float *ksp = c.ks;
  const uint32_t *vsp = reinterpret_cast<const uint32_t *>(c.vs);
  const int32_t *pages0 = c.pages;
  const int slot_pages = c.slot_pages;
  return q.parallel_for<QsaPfXmxK<G, MEAN>>(
      sycl::nd_range<3>({static_cast<size_t>(rows), static_cast<size_t>(hkv), static_cast<size_t>(kDQ)}, {1, 1, kDQ}),
      [=](sycl::nd_item<3> it) SYCL_ESIMD_KERNEL {
        esimd::slm_init<kSlm>();
        const int r = static_cast<int>(it.get_group(0)), kvh = static_cast<int>(it.get_group(1));
        const int dq = static_cast<int>(it.get_local_id(2)), d0 = dq * kDims;
        const bool owns = G == kG || dq < G / 2;  // heads 2 dq, 2 dq + 1 are q heads (8: every item's; 6: not item 3's)
        const SegRow srw = seg_row(rec, rstride, seg_rows, r);
        const int32_t *pages = pages0 + static_cast<size_t>(srw.slot) * slot_pages;
        const int p = srw.pos, nblk = (p + 1) / kQsaCompress;
        const bool every = nblk <= kQsaTopBlocks;
        const int nsel = every ? nblk : sel_n[r];
        const int tail = p + 1 - nblk * kQsaCompress;
        const int ntok = nsel * kQsaCompress + tail;
        const esimd::simd<int32_t, 16> lane(0, 1);
        // this (row, kv head)'s q codes into SLM (visible after the prologue's barrier), phase A's operand rows from there
        const uint32_t *qsrc = reinterpret_cast<const uint32_t *>(codes + (static_cast<size_t>(r) * hkv + kvh) * kQsaPfXmxQcodeBytes);
#pragma unroll
        for (int i = 0; i < kQcPiecesPerItem; ++i) {
          const int off = (dq * kQcPiecesPerItem + i) * kQcPiece;
          esimd::slm_block_store<uint32_t, kQcPiece / 4>(kQcOff + off, esimd::block_load<uint32_t, kQcPiece / 4>(qsrc + off / 4));
        }
        auto qcode = [&](int pt, int g) SYCL_ESIMD_FUNCTION { return esimd::slm_block_load<uint32_t, 64>(kQcOff + pt * kQcPart + g * kG * kGrp); };

        // this item's 16 tokens of the step at t0: slots (tokens past ntok repeat the last token)
        auto slots_at = [&](int t0) SYCL_ESIMD_FUNCTION {
          esimd::simd<int32_t, 16> lt = lane + (t0 + 16 * dq);
          lt.merge(esimd::simd<int32_t, 16>(ntok - 1), lt >= ntok);
          esimd::simd<int32_t, 16> tok;
          if (every) {
            tok = lt;
          } else {
            const esimd::simd<int32_t, 16> bi = lt / kQsaCompress;
            esimd::simd<int32_t, 16> bc = bi;
            bc.merge(esimd::simd<int32_t, 16>(nsel - 1 > 0 ? nsel - 1 : 0), bi >= nsel);
            const esimd::simd<uint32_t, 16> so = esimd::simd<uint32_t, 16>(bc) * 4u;
            const esimd::simd<int32_t, 16> sb = esimd::gather<int32_t, 16>(sel + static_cast<size_t>(r) * kQsaTopBlocks, so);
            tok = sb * kQsaCompress + (lt % kQsaCompress);
            tok.merge(nblk * kQsaCompress + (lt - nsel * kQsaCompress), bi >= nsel);
          }
          const esimd::simd<uint32_t, 16> po = esimd::simd<uint32_t, 16>(tok / kQsaPage) * 4u;
          const esimd::simd<int32_t, 16> pg = esimd::gather<int32_t, 16>(pages, po);
          return esimd::simd<int32_t, 16>((pg * hkv + kvh) * kQsaPage + (tok % kQsaPage));
        };

        // ---- prologue: the first step's slots ----
        esimd::simd<int32_t, 16> slot = slots_at(0);
        esimd::simd<float, 16> kst = esimd::gather<float, 16>(ksp, esimd::simd<uint32_t, 16>(slot) * 4u);
        esimd::slm_block_store<int32_t, 16>(kTsOff + (16 * dq) * 4, slot);
        esimd::barrier();
        const esimd::simd<float, kG> qsc = esimd::block_load<float, kG>(reinterpret_cast<const float *>(qsrc) + kQsOff / 4);

        esimd::simd<float, kNT * G * 16> o(0.f);  // [dim tile][head][16 columns] (phase C's B order)
        float mrun[2] = {-INFINITY, -INFINITY}, lrun[2] = {0.f, 0.f};  // heads 2 dq, 2 dq + 1

#pragma unroll 1
        for (int t0 = 0, st = 0; t0 < ntok; t0 += kStep, ++st) {
          const int b = st & 1;
          // the next step's slots and K scales now
          esimd::simd<int32_t, 16> nslot;
          esimd::simd<float, 16> nkst;
          const bool more = t0 + kStep < ntok;
          if (more) {
            nslot = slots_at(t0 + kStep);
            nkst = esimd::gather<float, 16>(ksp, esimd::simd<uint32_t, 16>(nslot) * 4u);  // (the slots go to SLM after A's barrier)
          }

          // ---- A: scores of this item's 16 tokens, every head ----
          const int my0 = t0 + 16 * dq;
          esimd::simd<float, G * 16> sc(-INFINITY);  // [head][token]
          if (my0 < ntok) {
            esimd::simd<int32_t, 128> ah(0), amd(0), alo(0);
            // per dim group g one gather: lane t = token t's 8 dwords of dims 32 g ..; element-major = [dword row][token]
            const esimd::simd<uint32_t, 16> kofs = esimd::simd<uint32_t, 16>(slot) * static_cast<uint32_t>(kKDw * 4);
#pragma unroll
            for (int g = 0; g < kNGrp; ++g) {
              esimd::simd<uint32_t, 128> bd = esimd::gather<uint32_t, 128, 8>(kp + g * (kGrp / 4), kofs);
              const esimd::simd<int8_t, 512> bb = bd.template bit_cast_view<int8_t>();
              esimd::simd<uint32_t, 64> a0 = qcode(0, g);
              esimd::simd<uint32_t, 64> a1 = qcode(1, g);
              esimd::simd<uint32_t, 64> a2 = qcode(2, g);
              ah = xmx::dpas<8, 8, int32_t, int32_t, int8_t, int8_t, xmx::dpas_argument_type::s8, xmx::dpas_argument_type::s8, 128, 512, 256>(
                  ah, bb, esimd::simd<int8_t, 256>(a0.template bit_cast_view<int8_t>()));
              amd = xmx::dpas<8, 8, int32_t, int32_t, int8_t, int8_t, xmx::dpas_argument_type::s8, xmx::dpas_argument_type::s8, 128, 512, 256>(
                  amd, bb, esimd::simd<int8_t, 256>(a1.template bit_cast_view<int8_t>()));
              alo = xmx::dpas<8, 8, int32_t, int32_t, int8_t, int8_t, xmx::dpas_argument_type::s8, xmx::dpas_argument_type::s8, 128, 512, 256>(
                  alo, bb, esimd::simd<int8_t, 256>(a2.template bit_cast_view<int8_t>()));
            }
            const esimd::simd<int32_t, 128> hm = (ah << 8) + amd;
            esimd::simd<float, 128> f = esimd::simd<float, 128>(hm) * 256.f + esimd::simd<float, 128>(alo);
            const esimd::simd_mask<16> dead = (lane + my0) >= ntok;
#pragma unroll
            for (int h = 0; h < G; ++h) {
              esimd::simd<float, 16> v = f.template select<16, 1>(h * 16) * (kst * static_cast<float>(qsc[h]));
              v.merge(esimd::simd<float, 16>(-INFINITY), dead);
              sc.template select<16, 1>(h * 16) = v;
            }
          }
#pragma unroll
          for (int h = 0; h < G; ++h) esimd::slm_block_store<float, 16>(kScOff + (h * kStep + 16 * dq) * 4, sc.template select<16, 1>(h * 16).read());
          esimd::barrier();
          // The next step's slots into parity b ^ 1 only now: until this barrier another item may still be in the previous
          // step's C, which reads all four items' slots of that parity (a store before it races those reads: wrong V rows)
          if (more) esimd::slm_block_store<int32_t, 16>(kTsOff + ((b ^ 1) * kStep + 16 * dq) * 4, nslot);

          // ---- B: the softmax of heads 2 dq, 2 dq + 1 over the step's 64 scores ----
          if (owns) {
#pragma unroll
            for (int hh = 0; hh < 2; ++hh) {
              const int h = 2 * dq + hh;
              const esimd::simd<float, kStep> sv = esimd::slm_block_load<float, kStep>(kScOff + h * kStep * 4);
              const float mx = esimd::hmax<float>(sv), mo = mrun[hh];
              const float mn = mo > mx ? mo : mx;
              esimd::simd<float, 2> d2;
              d2[0] = mo - mn;
              d2[1] = 0.f;
              const esimd::simd<float, 2> e2 = esimd::exp(d2);
              const esimd::simd<float, kStep> pv = esimd::exp(sv - mn);  // (dead tokens: exp(-inf) = 0)
              lrun[hh] = lrun[hh] * e2[0] + esimd::reduce<float>(pv, std::plus<>());
              mrun[hh] = mn;
              esimd::slm_block_store<float, kStep>(kPOff + h * kStep * 4, pv);
              esimd::slm_scalar_store<float>(kAlOff + h * 4, e2[0]);
            }
          }
          esimd::barrier();

          // ---- C: P V over this item's 64 dims, 32 tokens at a time ----
          const esimd::simd<float, kG> al = esimd::slm_block_load<float, kG>(kAlOff);
#pragma unroll
          for (int nt = 0; nt < kNT; ++nt)
#pragma unroll
            for (int h = 0; h < G; ++h) o.template select<16, 1>((nt * G + h) * 16) *= static_cast<float>(al[h]);
#pragma unroll 1
          for (int c2 = 0; c2 < 2; ++c2) {
            if (t0 + 32 * c2 >= ntok) break;
            const esimd::simd<int32_t, 32> sl = esimd::slm_block_load<int32_t, 32>(kTsOff + (b * kStep + 32 * c2) * 4);
            const esimd::simd<uint32_t, 32> vsd = esimd::gather<uint32_t, 32>(vsp, (esimd::simd<uint32_t, 32>(sl) * static_cast<uint32_t>(kScDw) + static_cast<uint32_t>(dq)) * 4u);
            // V: r(i) lane tq 8 + w = token 8 tq + i's dword w of this item's dims; transposed, r(j) lane tq 8 + w = tokens
            // 8 tq .. 8 tq + 7's nibbles (token i at nibble i) of dim d0 + 8 w + j
            esimd::simd<uint32_t, 256> tv;
#pragma unroll
            for (int t = 0; t < 32; ++t)
              tv.template select<kVDw, 1>(32 * (t % 8) + 8 * (t / 8)) = esimd::block_load<uint32_t, kVDw>(reinterpret_cast<const uint32_t *>(vp + static_cast<size_t>(sl[t]) * kVRow + d0 / 2));
            nib_transpose8(tv);
#pragma unroll
            for (int gg = 0; gg < 2; ++gg) {
              const int g = 2 * dq + gg;
              const esimd::simd<float, 32> vsg = scale_of<32>(vsd, g);
              esimd::simd<float, G * 32> pw;  // [head][token]
#pragma unroll
              for (int h = 0; h < G; ++h) pw.template select<32, 1>(h * 32) = esimd::slm_block_load<float, 32>(kPOff + (h * kStep + 32 * c2) * 4) * vsg;
              // per head: S = max(the power of two >= max P', 2^-100); 2^24 / S and S / 2^24 from S's exponent (exact)
              esimd::simd<float, kG> mx;
              if constexpr (G < kG) mx = esimd::simd<float, kG>(0.f);  // (a lane past G: no P)
#pragma unroll
              for (int h = 0; h < G; ++h) mx[h] = esimd::hmax<float>(pw.template select<32, 1>(h * 32).read());
              esimd::simd<uint32_t, kG> se = (mx.template bit_cast_view<uint32_t>() + 0x007FFFFFu) & 0x7F800000u;
              se.merge(esimd::simd<uint32_t, kG>(27u << 23), se < (27u << 23));
              esimd::simd<uint32_t, kG> ie = (esimd::simd<uint32_t, kG>(278u << 23) - se);  // 2^24 / S
              esimd::simd<uint32_t, kG> oe = se - (24u << 23);                                // S / 2^24
              const esimd::simd<float, kG> inv = ie.template bit_cast_view<float>(), sh = oe.template bit_cast_view<float>();
              esimd::simd<int32_t, kG * 32> Q;
              if constexpr (G < kG) Q = esimd::simd<int32_t, kG * 32>(0);  // (a lane past G: zero codes)
#pragma unroll
              for (int h = 0; h < G; ++h) {
                const esimd::simd<float, 32> qf = esimd::rnde<float>(pw.template select<32, 1>(h * 32) * static_cast<float>(inv[h]));
                Q.template select<32, 1>(h * 32) = esimd::simd<int32_t, 32>(qf);
              }
              Q = esimd::min<int32_t>(Q, esimd::simd<int32_t, kG * 32>(16777215));
              const esimd::simd<uint8_t, kG * 32> ahi = Q >> 16, amd = (Q >> 8) & 255, alo = Q & 255;
#pragma unroll
              for (int tt = 0; tt < 2; ++tt) {
                const int nt = 2 * gg + tt;
                // tile nt's column n = 4 jj + w' is dim d0 + 32 gg + 8 w' + 4 tt + jj (four contiguous dwords per (tq, jj))
                esimd::simd<uint32_t, 64> bd;
#pragma unroll
                for (int tq = 0; tq < 4; ++tq)
#pragma unroll
                  for (int jj = 0; jj < 4; ++jj) bd.template select<4, 1>(tq * 16 + jj * 4) = tv.template select<4, 1>(32 * (4 * tt + jj) + tq * 8 + 4 * gg);
                const esimd::simd<uint8_t, 256> bb = bd.template bit_cast_view<uint8_t>();
                esimd::simd<int32_t, 128> acc(0), acl(0);
                acc = xmx::dpas<8, 8, int32_t, int32_t, uint8_t, uint8_t, xmx::dpas_argument_type::s4, xmx::dpas_argument_type::u8, 128, 256, 256>(acc, bb, ahi);
                acc = acc << 8;
                acc = xmx::dpas<8, 8, int32_t, int32_t, uint8_t, uint8_t, xmx::dpas_argument_type::s4, xmx::dpas_argument_type::u8, 128, 256, 256>(acc, bb, amd);
                acl = xmx::dpas<8, 8, int32_t, int32_t, uint8_t, uint8_t, xmx::dpas_argument_type::s4, xmx::dpas_argument_type::u8, 128, 256, 256>(acl, bb, alo);
                esimd::simd<float, 128> f = esimd::simd<float, 128>(acc) * 256.f + esimd::simd<float, 128>(acl);
#pragma unroll
                for (int h = 0; h < G; ++h) o.template select<16, 1>((nt * G + h) * 16) += f.template select<16, 1>(h * 16) * static_cast<float>(sh[h]);
              }
            }
          }
          if (more) {
            slot = nslot;
            kst = nkst;
          }
        }

        // ---- the finish: every head's sum to SLM (heads 2 dq, 2 dq + 1 from this item), then this item's dims of
        // every head: o / l rotated back, bf16, gated ----
        {
          esimd::simd<float, 2> l2;
          l2[0] = lrun[0];
          l2[1] = lrun[1];
          esimd::slm_block_store<float, 2>(kLOff + 2 * dq * 4, l2);
        }
        esimd::barrier();
        const esimd::simd<float, kG> lsum = esimd::slm_block_load<float, kG>(kLOff);
#pragma unroll
        for (int h = 0; h < G; ++h) {
          const int hg = kvh * G + h;  // the card's q head
          const float *gate = y + static_cast<size_t>(r) * ldy + static_cast<size_t>(hg) * 2 * kD + kD + d0;
          qsa_bf16 *orow = out + (static_cast<size_t>(r) * hkv * G + hg) * kD + d0;
#pragma unroll
          for (int gg = 0; gg < kDims / kVRotBlock; ++gg) {  // the item's two rotated blocks: o tiles 2 gg, 2 gg + 1
            esimd::simd<float, kVRotBlock> x;
#pragma unroll
            for (int tt = 0; tt < 2; ++tt)
#pragma unroll
              for (int jj = 0; jj < 4; ++jj) x.template select<4, 8>(4 * tt + jj) = o.template select<4, 1>(((2 * gg + tt) * G + h) * 16 + jj * 4);
            if constexpr (MEAN)
              vrot_finish_gated(x, lsum[h], gate + gg * kVRotBlock, v_mean + static_cast<size_t>(kvh) * kD + d0 + gg * kVRotBlock,
                                orow + gg * kVRotBlock);
            else
              vrot_finish_gated(x, lsum[h], gate + gg * kVRotBlock, orow + gg * kVRotBlock);
          }
        }
      });
}

}  // namespace

sycl::event qsa_attn_pf_xmx(sycl::queue &q, int rows, int hkv, int grp, const QsaCache &c, const int32_t *rec, int rstride, int seg_rows,
                            const qsa_bf16 *qrows, const int32_t *sel, const int32_t *sel_n, uint8_t *qcodes_buf, const float *y, int ldy, qsa_bf16 *out,
                            const float *v_mean) {
  const int aq = hkv * grp;
  if (rows < 1 || hkv < 1 || !qsa_pf_xmx_heads(grp) || !c.k || !c.v || !c.ks || !c.vs || !c.pages || !qrows || !qcodes_buf || !y || ldy < 2 * kD * aq || !out)
    throw std::invalid_argument("qsa_attn_pf_xmx: rows, 8 or 6 q heads per kv head (" + std::to_string(grp) + ", hkv " + std::to_string(hkv) +
                                "), the int8-v4 cache with its scales, q, its codes' buffer, the gates and the output");
  auto launch = [&]<int G>(std::integral_constant<int, G>) {
    qcodes<G>(q, rows, hkv, qrows, qcodes_buf);  // (in order on q: the attention reads them; the next batch's waits for this one)
    return v_mean ? attend<G, true>(q, rows, hkv, c, rec, rstride, seg_rows, sel, sel_n, qcodes_buf, y, ldy, out, v_mean)
                  : attend<G, false>(q, rows, hkv, c, rec, rstride, seg_rows, sel, sel_n, qcodes_buf, y, ldy, out, nullptr);
  };
  return grp == kG ? launch(std::integral_constant<int, kG>{}) : launch(std::integral_constant<int, 6>{});
}

}  // namespace xenithium::kernels
