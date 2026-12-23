// Changed by khr0za.
// Xenithium · the QSA prefill attention on integer XMX (qsa_pf_xmx.hpp) for int8 / int8-v4 KV at G = 6, 8 or 12 q heads
// per kv head.
//
// The SIMD prefill kernel (qsa.cpp attn) widens every K and V code to bf16 before its multiplies. This one keeps the
// codes as stored and puts q and P into integer codes instead.
//
// A work-group = (row, kv head), four items walking every selected token of the row; item i owns dims [64 i, 64 i + 64)
// of o and the softmax state of heads [Hi i, Hi i + Hi), Hi = ceil(G / 4). The tokens go 64 per step, three phases a
// step:
//  A. scores: item i takes tokens 16 i .. 16 i + 15 of the step for all G heads. q (bf16) is a 24-bit code per head,
//     Q = rne(q 65536 / s), s = the smallest power of two >= amax / 127, split Q = hi 2^16 + mid 2^8 + lo (balanced
//     int8 digits, made once per (row, kv head) by qcodes() into QsaRowsScratch::xmx_qcodes, staged in SLM by each
//     work-group): hi, mid and lo against the tokens' int8 K codes on s8 x s8 DPAS (A rows = heads, in blocks of at
//     most 8: one block at G 6 / 8, 8 + 4 at G 12), chained over the 8 dim groups in int32 (|hi . k| << 8 + mid . k <
//     2^31; int8 K has one scale per token), so score = ((hi . k << 8 + mid . k) 256 + lo . k) x the token's K scale x s
//     / 65536 / 16. The code is q within amax 2^-24 (exact for every element >= amax 2^-15): bf16 q's own bits survive
//     next to a 64x outlier dim, where a 16-bit code did not. K comes in by one LSC gather per dim group (16 lanes =
//     the item's tokens, 8 dwords each: element-major order is the B operand's [dword row][token]). Scores -> SLM.
//  B. softmax: item i, its heads, over the 64 scores: the running max / sum, P = exp(s - max) -> SLM, the heads'
//     rescale of o -> SLM.
//  C. P V: every item over its 64 dims, 32 tokens at a time: P' = P x the V scale as a 24-bit unsigned code per head
//     against S = a power of two >= the 32 tokens' largest P' (bytes hi | mid | lo), as the u8 A operand.
//     int8-v4: V's int4 codes as stored, one bf16 scale per (token, 32 dims), so P' per (head, 32-dim group); 8
//     tokens' nibbles of a dim per dword (an 8 x 8 nibble transpose by three delta swaps), the s4 operand of u8 x s4
//     DPAS: (hi . v << 8) + mid . v exact in int32 (< 2^25), lo . v apart, o += (hm 256 + lo) x S / 2^24.
//     int8: V's int8 codes as stored, one fp32 scale per token, so one P' per head for all 64 dims; 4 tokens' bytes of
//     a dim per dword (a 4 x 4 byte transpose by two delta swaps), the s8 operand of u8 x s8 DPAS: (hi . v << 8) +
//     mid . v < 2^29 in int32, lo . v apart, o += (hm 256 + lo) x S / 2^24.
// The next step's token slots and K scales are found during this step. The kernels are built in the 256-GRF library:
// at 128 GRF phase A's K operand spilled. After the last step the group ends the row as the SIMD form's merge does: o / l
// (rotated back on int8-v4: vrot_finish_gated), rounded to bf16 and gated. One work-group per row writes no partials
// and needs no merge launch: the 8-tile form's tile groups wrote 87 KB of fp32 partials per row, which the merge read
// back (a quarter of the attention's time at 28K), and its fifth group held a full step for the 0-3 tokens of the open
// block.
#include "attention/qsa_pf_xmx.hpp"

#include <algorithm>
#include <cmath>
#include <functional>
#include <stdexcept>
#include <string>

#include <sycl/ext/intel/esimd.hpp>

#include "xenithium/kernels/attention/vrot.hpp"
#include "xenithium/kernels/rows.hpp"
#include "comm/mailbox_esimd.hpp"

namespace xenithium::kernels {
namespace {

namespace esimd = sycl::ext::intel::esimd;
namespace xmx = esimd::xmx;
using xmx::dpas_argument_type;

constexpr int kD = kQsaDim;          // 256
constexpr int kGrp = 32;             // dims per DPAS K step / int4 V scale
constexpr int kNGrp = kD / kGrp;     // 8
constexpr int kDQ = 4;               // items per work-group
constexpr int kDims = kD / kDQ;      // 64 dims of o per item
constexpr int kNT = kDims / 16;      // 16-dim P V tiles per item
constexpr int kStep = 16 * kDQ;      // tokens per step
constexpr int kPvTokens = 32;        // tokens per P V DPAS (its K)
constexpr int kKDw = kD / 4;         // 64 dwords of a token's K
constexpr int kV4Row = kD / 2;       // int4 V code bytes per token
constexpr int kV4Dw = kDims / 8;     // 8 dwords of an item's int4 V quarter
constexpr int kV8Row = kD;           // int8 V code bytes per token
constexpr int kV8Dw = kDims / 4;     // 16 dwords of an item's int8 V quarter
constexpr int kScDw = kQsaV4Scales / 2;  // 4 dwords of bf16 V scale pairs per token (int8-v4)
constexpr int kDpasRows = 8;         // a DPAS call's most A rows (its repeat count): heads per block
static_assert(kNGrp == kQsaV4Scales && kGrp == kQsaV4Group && kGrp == kVRotBlock, "a bf16 V scale and a rotated block per 32 dims");

// A DPAS A operand of `rows` heads loaded from SLM as whole power-of-two messages: dwords read (6 heads: 64 for 48)
constexpr int operand_load_dw(int rows) {
  int dw = 8;
  while (dw < rows * 8) dw *= 2;
  return dw;
}
// the bytes such a load reads past its heads' codes
constexpr int operand_overread_bytes(int rows) { return rows > 0 ? 4 * (operand_load_dw(rows) - rows * 8) : 0; }

// The sizes and offsets of one head group G
template <int G>
struct Layout {
  static_assert(G >= 1 && G <= 2 * kDpasRows, "one or two DPAS head blocks");
  static constexpr int kRows0 = G < kDpasRows ? G : kDpasRows;  // heads of the first DPAS block
  static constexpr int kRows1 = G - kRows0;                     // the second block's (G 12: 4)
  static constexpr int kPad = G <= 8 ? 8 : 16;                  // per-head vectors (scales, rescales, sums), loaded whole
  static constexpr int kHeadsPerItem = (G + kDQ - 1) / kDQ;     // softmax heads of one item
  // q's codes of one (row, kv head) in global memory (QsaRowsScratch::xmx_qcodes), bytes
  static constexpr int kQcPart = kNGrp * G * kGrp;  // one digit's codes [dim group 8][head G][32] int8 (2,048 at G 8)
  static constexpr int kQsOff = 3 * kQcPart;        // q scales [G] (s / 65536 / 16), after the three digits
  static_assert(kQsOff + kPad * 4 <= qsa_pf_xmx_qcode_row_bytes(G), "a (row, kv head)'s codes and scales");
  // SLM, bytes
  static constexpr int kTsOff = 0;                      // token slots [2 parities][64]
  static constexpr int kScOff = kTsOff + 2 * kStep * 4;  // scores [G][64]
  static constexpr int kPOff = kScOff + G * kStep * 4;  // P [G][64]
  static constexpr int kAlOff = kPOff + G * kStep * 4;  // o's rescale [kPad]
  static constexpr int kLOff = kAlOff + kPad * 4;       // the finish: every head's sum [kPad]
  static constexpr int kQcOff = kLOff + kPad * 4;       // the (row, kv head)'s three digits of q's codes [3][kQcPart]
  // past the last digit: what a block's whole-message operand load reads beyond its heads (6 heads: 64 bytes)
  static constexpr int kQcOverread = std::max(operand_overread_bytes(kRows0), operand_overread_bytes(kRows1));
  static constexpr int kSlm = kQcOff + 3 * kQcPart + kQcOverread;  // 10,816 at G 8
  // q's digits go global -> SLM once per work-group, each item a quarter in whole pieces: phase A reads its operand
  // rows a step from SLM (from global memory, L1 hits, they cost 1 / 13 of the attention)
  static constexpr int kQcPiece = (3 * kQcPart / kDQ) % 256 == 0 ? 256 : 128;
  static constexpr int kQcPiecesPerItem = 3 * kQcPart / (kDQ * kQcPiece);  // 6 at G 8
  static_assert(kQcPiecesPerItem * kDQ * kQcPiece == 3 * kQcPart, "the items' pieces cover the three digits");
};

template <int G, bool V4, bool SPLIT, bool MEAN>
class QsaPfXmxK;
template <int G>
class QsaPfXmxQCodeK;

// q of head h of (row r, kv head kvh) as the 24-bit code's three int8 digits and its scale s / 65536 / 16, into that
// (row, kv head)'s codes
template <int G>
inline void q_code_head(const qsa_bf16 *qrows, int aq, int r, int kvh, int h, uint8_t *dst) SYCL_ESIMD_FUNCTION {
  using L = Layout<G>;
  const esimd::simd<float, kD> qf = esimd::block_load<qsa_bf16, kD>(qrows + (static_cast<size_t>(r) * aq + kvh * G + h) * kD);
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
      esimd::block_store<uint32_t, kGrp / 4>(reinterpret_cast<uint32_t *>(dst + pt * L::kQcPart + (g * G + h) * kGrp), cg.template bit_cast_view<uint32_t>().read());
    }
  *reinterpret_cast<float *>(dst + L::kQsOff + h * 4) = s * (1.f / 1048576.f);  // s / 65536 / 16
}

// q's codes of every (row, kv head) of the batch
template <int G>
sycl::event qcodes(sycl::queue &q, int rows, int hkv, int aq, const qsa_bf16 *qrows, uint8_t *codes) {
  constexpr size_t kRowBytes = qsa_pf_xmx_qcode_row_bytes(G);
  return q.parallel_for<QsaPfXmxQCodeK<G>>(
      sycl::nd_range<3>({static_cast<size_t>(rows), static_cast<size_t>(hkv), static_cast<size_t>(G)}, {1, 1, static_cast<size_t>(G)}),
      [=](sycl::nd_item<3> it) SYCL_ESIMD_KERNEL {
        const int r = static_cast<int>(it.get_group(0)), kvh = static_cast<int>(it.get_group(1)), h = static_cast<int>(it.get_local_id(2));
        q_code_head<G>(qrows, aq, r, kvh, h, codes + (static_cast<size_t>(r) * hkv + kvh) * kRowBytes);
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

// the 4 x 4 byte transpose, lane-wise over 128 lanes: r(i) = t[128 i, 128 i + 128); r(i) byte j -> r(j) byte i
inline void byte_transpose4(esimd::simd<uint32_t, 512> &t) SYCL_ESIMD_FUNCTION {
#pragma unroll
  for (int i = 0; i < 2; ++i) {  // half words: r(i) <-> r(i + 2)
    const esimd::simd<uint32_t, 128> a = t.template select<128, 1>(128 * i), b = t.template select<128, 1>(128 * (i + 2));
    const esimd::simd<uint32_t, 128> x = ((a >> 16) ^ b) & 0x0000FFFFu;
    t.template select<128, 1>(128 * (i + 2)) = b ^ x;
    t.template select<128, 1>(128 * i) = a ^ (x << 16);
  }
#pragma unroll
  for (int k = 0; k < 2; ++k) {  // bytes: r(i) <-> r(i + 1), i = 0, 2
    const int i = 2 * k;
    const esimd::simd<uint32_t, 128> a = t.template select<128, 1>(128 * i), b = t.template select<128, 1>(128 * (i + 1));
    const esimd::simd<uint32_t, 128> x = ((a >> 8) ^ b) & 0x00FF00FFu;
    t.template select<128, 1>(128 * (i + 1)) = b ^ x;
    t.template select<128, 1>(128 * i) = a ^ (x << 8);
  }
}

// q's digit pt of dim group g for heads [h0, h0 + RC) from SLM: the A operand of RC rows of 32 int8
template <int G, int RC>
inline esimd::simd<int8_t, RC * kGrp> q_operand(int pt, int g, int h0) SYCL_ESIMD_FUNCTION {
  using L = Layout<G>;
  constexpr int kLoadDw = operand_load_dw(RC);
  esimd::simd<uint32_t, kLoadDw> w = esimd::slm_block_load<uint32_t, kLoadDw>(L::kQcOff + pt * L::kQcPart + (g * G + h0) * kGrp);
  if constexpr (kLoadDw == RC * 8) {
    return w.template bit_cast_view<int8_t>();
  } else {
    esimd::simd<uint32_t, RC * 8> part = w.template select<RC * 8, 1>(0);
    return part.template bit_cast_view<int8_t>();
  }
}

// acc + the A codes (RC rows of 32 int8) . the K codes (32 dims x 16 tokens, s8 x s8)
template <int RC>
inline esimd::simd<int32_t, RC * 16> dot_qk(esimd::simd<int32_t, RC * 16> acc, const esimd::simd<int8_t, 512> &b,
                                            const esimd::simd<int8_t, RC * kGrp> &a) SYCL_ESIMD_FUNCTION {
  return xmx::dpas<8, RC, int32_t, int32_t, int8_t, int8_t, dpas_argument_type::s8, dpas_argument_type::s8, RC * 16, 512, RC * kGrp>(acc, b, a);
}

// The three digits' sums of one head block as fp32: (hi . k << 8 + mid . k) 256 + lo . k
template <int RC>
inline esimd::simd<float, RC * 16> digits_sum(const esimd::simd<int32_t, RC * 16> &ah, const esimd::simd<int32_t, RC * 16> &amd,
                                              const esimd::simd<int32_t, RC * 16> &alo) SYCL_ESIMD_FUNCTION {
  const esimd::simd<int32_t, RC * 16> hm = (ah << 8) + amd;
  return esimd::simd<float, RC * 16>(hm) * 256.f + esimd::simd<float, RC * 16>(alo);
}

// Phase A's dots of this item's 16 tokens (K codes at kp + kofs, the tokens' row offsets) with every head's q code,
// before the scales: [head][token]
template <int G>
inline esimd::simd<float, G * 16> q_code_dots(const uint32_t *kp, const esimd::simd<uint32_t, 16> &kofs) SYCL_ESIMD_FUNCTION {
  using L = Layout<G>;
  constexpr int R0 = L::kRows0, R1 = L::kRows1 ? L::kRows1 : 1;  // (R1 unused without a second block)
  esimd::simd<int32_t, R0 * 16> ah0(0), amd0(0), alo0(0);
  esimd::simd<int32_t, R1 * 16> ah1(0), amd1(0), alo1(0);
  // per dim group g one gather: lane t = token t's 8 dwords of dims 32 g ..; element-major = [dword row][token]
#pragma unroll
  for (int g = 0; g < kNGrp; ++g) {
    esimd::simd<uint32_t, 128> bd = esimd::gather<uint32_t, 128, 8>(kp + g * (kGrp / 4), kofs);
    const esimd::simd<int8_t, 512> bb = bd.template bit_cast_view<int8_t>();
    ah0 = dot_qk<R0>(ah0, bb, q_operand<G, R0>(0, g, 0));
    amd0 = dot_qk<R0>(amd0, bb, q_operand<G, R0>(1, g, 0));
    alo0 = dot_qk<R0>(alo0, bb, q_operand<G, R0>(2, g, 0));
    if constexpr (L::kRows1 > 0) {
      ah1 = dot_qk<R1>(ah1, bb, q_operand<G, R1>(0, g, R0));
      amd1 = dot_qk<R1>(amd1, bb, q_operand<G, R1>(1, g, R0));
      alo1 = dot_qk<R1>(alo1, bb, q_operand<G, R1>(2, g, R0));
    }
  }
  esimd::simd<float, G * 16> f;
  f.template select<R0 * 16, 1>(0) = digits_sum<R0>(ah0, amd0, alo0);
  if constexpr (L::kRows1 > 0) f.template select<R1 * 16, 1>(R0 * 16) = digits_sum<R1>(ah1, amd1, alo1);
  return f;
}

// P' (pw, [head][32 tokens], >= 0) as 24-bit codes per head: the bytes hi | mid | lo of rne(P' 2^24 / S), S = the
// power of two >= the head's largest P' (at least 2^-100), and sh = S / 2^24 (exact from S's exponent)
template <int G>
struct PCodes {
  esimd::simd<uint8_t, G * kPvTokens> hi, mid, lo;
  esimd::simd<float, G> sh;
};
template <int G>
inline PCodes<G> p_codes(esimd::simd<float, G * kPvTokens> &pw) SYCL_ESIMD_FUNCTION {
  esimd::simd<float, G> mx;
#pragma unroll
  for (int h = 0; h < G; ++h) mx[h] = esimd::hmax<float>(pw.template select<kPvTokens, 1>(h * kPvTokens).read());
  esimd::simd<uint32_t, G> se = (mx.template bit_cast_view<uint32_t>() + 0x007FFFFFu) & 0x7F800000u;
  se.merge(esimd::simd<uint32_t, G>(27u << 23), se < (27u << 23));
  esimd::simd<uint32_t, G> ie = (esimd::simd<uint32_t, G>(278u << 23) - se);  // 2^24 / S
  esimd::simd<uint32_t, G> oe = se - (24u << 23);                                // S / 2^24
  const esimd::simd<float, G> inv = ie.template bit_cast_view<float>();
  PCodes<G> c;
  c.sh = oe.template bit_cast_view<float>();
  esimd::simd<int32_t, G * kPvTokens> Q;
#pragma unroll
  for (int h = 0; h < G; ++h) {
    const esimd::simd<float, kPvTokens> qf = esimd::rnde<float>(pw.template select<kPvTokens, 1>(h * kPvTokens) * static_cast<float>(inv[h]));
    Q.template select<kPvTokens, 1>(h * kPvTokens) = esimd::simd<int32_t, kPvTokens>(qf);
  }
  Q = esimd::min<int32_t>(Q, esimd::simd<int32_t, G * kPvTokens>(16777215));
  c.hi = Q >> 16;
  c.mid = (Q >> 8) & 255;
  c.lo = Q & 255;
  return c;
}

// o's tile nt (16 columns) of every head of the block [h0, h0 + RC) += (P's codes . B) S / 2^24; B = 32 tokens x 16
// columns of V codes (VP: s4 or s8)
template <int G, int RC, dpas_argument_type VP, class BT, int BN>
inline void pv_block(esimd::simd<float, kNT * G * 16> &o, int nt, int h0, const esimd::simd<BT, BN> &bb, PCodes<G> &pc) SYCL_ESIMD_FUNCTION {
  const esimd::simd<uint8_t, RC * kPvTokens> ahi = pc.hi.template select<RC * kPvTokens, 1>(h0 * kPvTokens);
  const esimd::simd<uint8_t, RC * kPvTokens> amd = pc.mid.template select<RC * kPvTokens, 1>(h0 * kPvTokens);
  const esimd::simd<uint8_t, RC * kPvTokens> alo = pc.lo.template select<RC * kPvTokens, 1>(h0 * kPvTokens);
  esimd::simd<int32_t, RC * 16> acc(0), acl(0);
  acc = xmx::dpas<8, RC, int32_t, int32_t, BT, uint8_t, VP, dpas_argument_type::u8, RC * 16, BN, RC * kPvTokens>(acc, bb, ahi);
  acc = acc << 8;
  acc = xmx::dpas<8, RC, int32_t, int32_t, BT, uint8_t, VP, dpas_argument_type::u8, RC * 16, BN, RC * kPvTokens>(acc, bb, amd);
  acl = xmx::dpas<8, RC, int32_t, int32_t, BT, uint8_t, VP, dpas_argument_type::u8, RC * 16, BN, RC * kPvTokens>(acl, bb, alo);
  esimd::simd<float, RC * 16> f = esimd::simd<float, RC * 16>(acc) * 256.f + esimd::simd<float, RC * 16>(acl);
#pragma unroll
  for (int h = 0; h < RC; ++h) o.template select<16, 1>((nt * G + h0 + h) * 16) += f.template select<16, 1>(h * 16) * static_cast<float>(pc.sh[h0 + h]);
}

// o's tile nt of every head += (P's codes . B) S / 2^24, the heads in DPAS blocks
template <int G, dpas_argument_type VP, class BT, int BN>
inline void pv_tile(esimd::simd<float, kNT * G * 16> &o, int nt, const esimd::simd<BT, BN> &bb, PCodes<G> &pc) SYCL_ESIMD_FUNCTION {
  using L = Layout<G>;
  pv_block<G, L::kRows0, VP>(o, nt, 0, bb, pc);
  if constexpr (L::kRows1 > 0) pv_block<G, L::kRows1, VP>(o, nt, L::kRows0, bb, pc);
}

// P [head][32 tokens] of this step's chunk c2 from SLM, times the tokens' V scales vsc (one per token)
template <int G>
inline esimd::simd<float, G * kPvTokens> p_scaled(int c2, const esimd::simd<float, kPvTokens> &vsc) SYCL_ESIMD_FUNCTION {
  using L = Layout<G>;
  esimd::simd<float, G * kPvTokens> pw;  // [head][token]
#pragma unroll
  for (int h = 0; h < G; ++h) pw.template select<kPvTokens, 1>(h * kPvTokens) = esimd::slm_block_load<float, kPvTokens>(L::kPOff + (h * kStep + kPvTokens * c2) * 4) * vsc;
  return pw;
}

// Phase C on int8-v4: the 32 tokens sl of chunk c2 into this item's 64 dims of o
template <int G>
inline void pv_int4(esimd::simd<float, kNT * G * 16> &o, int dq, int c2, const esimd::simd<int32_t, kPvTokens> &sl, const uint8_t *vp,
                    const uint32_t *vsp) SYCL_ESIMD_FUNCTION {
  const int d0 = dq * kDims;
  const esimd::simd<uint32_t, kPvTokens> vsd =
      esimd::gather<uint32_t, kPvTokens>(vsp, (esimd::simd<uint32_t, kPvTokens>(sl) * static_cast<uint32_t>(kScDw) + static_cast<uint32_t>(dq)) * 4u);
  // V: r(i) lane tq 8 + w = token 8 tq + i's dword w of this item's dims; transposed, r(j) lane tq 8 + w = tokens
  // 8 tq .. 8 tq + 7's nibbles (token i at nibble i) of dim d0 + 8 w + j
  esimd::simd<uint32_t, 256> tv;
#pragma unroll
  for (int t = 0; t < kPvTokens; ++t)
    tv.template select<kV4Dw, 1>(32 * (t % 8) + 8 * (t / 8)) = esimd::block_load<uint32_t, kV4Dw>(reinterpret_cast<const uint32_t *>(vp + static_cast<size_t>(sl[t]) * kV4Row + d0 / 2));
  nib_transpose8(tv);
#pragma unroll
  for (int gg = 0; gg < 2; ++gg) {
    const int g = 2 * dq + gg;
    esimd::simd<float, G * kPvTokens> pw = p_scaled<G>(c2, scale_of<kPvTokens>(vsd, g));
    PCodes<G> pc = p_codes<G>(pw);
#pragma unroll
    for (int tt = 0; tt < 2; ++tt) {
      const int nt = 2 * gg + tt;
      // tile nt's column n = 4 jj + w' is dim d0 + 32 gg + 8 w' + 4 tt + jj (dword 4 gg + w', nibble 4 tt + jj):
      // B dword (tq, n) = r(4 tt + jj) lane tq 8 + 4 gg + w', four contiguous dwords per (tq, jj). (Columns in
      // dim order took one strided move per dword, 1 / 12 of the attention; the finish puts the dims in order.)
      esimd::simd<uint32_t, 64> bd;
#pragma unroll
      for (int tq = 0; tq < 4; ++tq)
#pragma unroll
        for (int jj = 0; jj < 4; ++jj) bd.template select<4, 1>(tq * 16 + jj * 4) = tv.template select<4, 1>(32 * (4 * tt + jj) + tq * 8 + 4 * gg);
      const esimd::simd<uint8_t, 256> bb = bd.template bit_cast_view<uint8_t>();
      pv_tile<G, dpas_argument_type::s4>(o, nt, bb, pc);
    }
  }
}

// Phase C on int8: the 32 tokens sl of chunk c2 into this item's 64 dims of o
template <int G>
inline void pv_int8(esimd::simd<float, kNT * G * 16> &o, int dq, int c2, const esimd::simd<int32_t, kPvTokens> &sl, const uint8_t *vp,
                    const float *vsf) SYCL_ESIMD_FUNCTION {
  const int d0 = dq * kDims;
  const esimd::simd<float, kPvTokens> vsc = esimd::gather<float, kPvTokens>(vsf, esimd::simd<uint32_t, kPvTokens>(sl) * 4u);
  // V: r(i) lane 16 kk + w = token 4 kk + i's dword w of this item's dims; transposed, r(j) lane 16 kk + w = tokens
  // 4 kk .. 4 kk + 3's bytes (token i at byte i) of dim d0 + 4 w + j
  esimd::simd<uint32_t, 512> tv;
#pragma unroll
  for (int t = 0; t < kPvTokens; ++t)
    tv.template select<kV8Dw, 1>(128 * (t % 4) + 16 * (t / 4)) = esimd::block_load<uint32_t, kV8Dw>(reinterpret_cast<const uint32_t *>(vp + static_cast<size_t>(sl[t]) * kV8Row + d0));
  byte_transpose4(tv);
  esimd::simd<float, G * kPvTokens> pw = p_scaled<G>(c2, vsc);
  PCodes<G> pc = p_codes<G>(pw);
#pragma unroll
  for (int nt = 0; nt < kNT; ++nt) {
    // tile nt's column n = 4 j + w' is dim d0 + 16 nt + 4 w' + j: B dword (kk, n) = r(j) lane 16 kk + 4 nt + w', four
    // contiguous dwords per (kk, j) (the finish puts the dims in order)
    esimd::simd<uint32_t, 128> bd;
#pragma unroll
    for (int kk = 0; kk < kPvTokens / 4; ++kk)
#pragma unroll
      for (int j = 0; j < 4; ++j) bd.template select<4, 1>(kk * 16 + 4 * j) = tv.template select<4, 1>(128 * j + 16 * kk + 4 * nt);
    const esimd::simd<int8_t, 512> bb = bd.template bit_cast_view<int8_t>();
    pv_tile<G, dpas_argument_type::s8>(o, nt, bb, pc);
  }
}

// The gated finish of 16 dims of an output row of int8 V (no rotation): bf16(o / l) times bf16(sigmoid(bf16(gate))),
// stored as bf16 at op (the SIMD form's merge, as vrot_finish_gated without the rotation)
inline void finish_gated16(esimd::simd<float, 16> x, float l, const float *gp, qsa_bf16 *op) SYCL_ESIMD_FUNCTION {
  constexpr int N = 16;
  x = x / l;
  const esimd::simd<float, N> a = esimd::simd<qsa_bf16, N>(x);
  const esimd::simd<float, N> gt = esimd::simd<qsa_bf16, N>(esimd::block_load<float, N>(gp));
  const esimd::simd<float, N> sg = esimd::simd<qsa_bf16, N>(esimd::simd<float, N>(1.f) / (esimd::simd<float, N>(1.f) + esimd::exp(-gt)));
  esimd::block_store<qsa_bf16, N>(op, esimd::simd<qsa_bf16, N>(a * sg));
}

// The attention of `rows` rows at G q heads per kv head (V4: int8-v4 KV, else int8), each finished into out
// ([rows][aq][256] bf16, gated by y's gate columns: head h's at y[r ldy + 512 h + 256 ..], the qkv projection's layout);
// SPLIT: over this card's half of the tokens, the row's states to the pair (sp) instead (pair_combine adds the means);
// MEAN (V4, not SPLIT): the kv head's V means (v_mean [hkv][256], QsaWeights::v_mean) added in the finish
template <int G, bool V4, bool SPLIT, bool MEAN = false>
sycl::event attend(sycl::queue &q, int rows, int hkv, const QsaCache &c, const int32_t *rec, int rstride, int seg_rows, const int32_t *sel,
                   const int32_t *sel_n, const uint8_t *codes, const float *y, int ldy, qsa_bf16 *out, QsaPfXmxSplit sp,
                   const float *v_mean = nullptr) {
  static_assert(!MEAN || (V4 && !SPLIT), "the means are added where a V4 row ends on this card");
  using L = Layout<G>;
  constexpr int Hi = L::kHeadsPerItem;
  constexpr int kOwn = G / 2;  // SPLIT: the card's own q heads of the kv head's G (the others are the partner's)
  constexpr size_t kRowBytes = qsa_pf_xmx_qcode_row_bytes(G);
  const uint32_t *kp = reinterpret_cast<const uint32_t *>(c.k);
  const uint8_t *vp = c.v;
  const float *ksp = c.ks;
  const float *vsf = c.vs;
  const uint32_t *vsp = reinterpret_cast<const uint32_t *>(c.vs);
  const int32_t *pages0 = c.pages;
  const int slot_pages = c.slot_pages;
  return q.parallel_for<QsaPfXmxK<G, V4, SPLIT, MEAN>>(
      sycl::nd_range<3>({static_cast<size_t>(rows), static_cast<size_t>(hkv), static_cast<size_t>(kDQ)}, {1, 1, kDQ}),
      [=](sycl::nd_item<3> it) SYCL_ESIMD_KERNEL {
        esimd::slm_init<L::kSlm>();
        const int r = static_cast<int>(it.get_group(0)), kvh = static_cast<int>(it.get_group(1));
        const int dq = static_cast<int>(it.get_local_id(2)), d0 = dq * kDims;
        const SegRow srw = seg_row(rec, rstride, seg_rows, r);
        const int32_t *pages = pages0 + static_cast<size_t>(srw.slot) * slot_pages;
        const int p = srw.pos, nblk = (p + 1) / kQsaCompress;
        const bool every = nblk <= kQsaTopBlocks;
        const int nsel = every ? nblk : sel_n[r];
        const int tail = p + 1 - nblk * kQsaCompress;
        // the row's tokens (>= 1: a row attends at least to itself); SPLIT: this side's two of each selected block's four
        // (4 b + side, 4 b + side + 2), then the open block's of this side - none for position 0 on side 1, whose empty
        // states (max -inf, sum 0, o 0) still go to the pair
        const int ntok = SPLIT ? 2 * nsel + (tail - sp.side + 1) / 2 : nsel * kQsaCompress + tail;
        const esimd::simd<int32_t, 16> lane(0, 1);
        // this (row, kv head)'s q codes: the digits into SLM (visible after the prologue's barrier), phase A's operand
        // rows (digit pt, dim group g) from there; the scales from global memory
        const uint32_t *qsrc = reinterpret_cast<const uint32_t *>(codes + (static_cast<size_t>(r) * hkv + kvh) * kRowBytes);
#pragma unroll
        for (int i = 0; i < L::kQcPiecesPerItem; ++i) {
          const int off = (dq * L::kQcPiecesPerItem + i) * L::kQcPiece;
          esimd::slm_block_store<uint32_t, L::kQcPiece / 4>(L::kQcOff + off, esimd::block_load<uint32_t, L::kQcPiece / 4>(qsrc + off / 4));
        }

        // this item's 16 tokens of the step at t0: slots (tokens past ntok repeat the last token)
        auto slots_at = [&](int t0) SYCL_ESIMD_FUNCTION {
          esimd::simd<int32_t, 16> lt = lane + (t0 + 16 * dq);
          lt.merge(esimd::simd<int32_t, 16>(ntok > 0 ? ntok - 1 : 0), lt >= ntok);
          esimd::simd<int32_t, 16> tok;
          if constexpr (SPLIT) {  // the half pages: a page's 64 positions on 32 rows, position t at row (t % 64) / 2
            const esimd::simd<int32_t, 16> bi = lt / 2;
            esimd::simd<int32_t, 16> bc = bi;
            bc.merge(esimd::simd<int32_t, 16>(nsel - 1 > 0 ? nsel - 1 : 0), bi >= nsel);
            esimd::simd<int32_t, 16> sb = bc;
            if (!every) sb = esimd::gather<int32_t, 16>(sel + static_cast<size_t>(r) * kQsaTopBlocks, esimd::simd<uint32_t, 16>(bc) * 4u);
            tok = sb * kQsaCompress + sp.side + 2 * (lt & 1);
            tok.merge(nblk * kQsaCompress + sp.side + 2 * (lt - 2 * nsel), bi >= nsel);
            const esimd::simd<int32_t, 16> pg = esimd::gather<int32_t, 16>(pages, esimd::simd<uint32_t, 16>(tok / kQsaPage) * 4u);
            return esimd::simd<int32_t, 16>((pg * hkv + kvh) * (kQsaPage / 2) + (tok % kQsaPage) / 2);
          } else {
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
          }
        };

        // ---- prologue: the first step's slots ----
        esimd::simd<int32_t, 16> slot = slots_at(0);
        esimd::simd<float, 16> kst = esimd::gather<float, 16>(ksp, esimd::simd<uint32_t, 16>(slot) * 4u);
        esimd::slm_block_store<int32_t, 16>(L::kTsOff + (16 * dq) * 4, slot);
        esimd::barrier();
        const esimd::simd<float, L::kPad> qsc = esimd::block_load<float, L::kPad>(reinterpret_cast<const float *>(qsrc) + L::kQsOff / 4);

        esimd::simd<float, kNT * G * 16> o(0.f);  // [dim tile][head][16 columns] (a tile's columns: phase C's B order)
        float mrun[Hi], lrun[Hi];                  // heads Hi dq + hh
#pragma unroll
        for (int hh = 0; hh < Hi; ++hh) mrun[hh] = -INFINITY, lrun[hh] = 0.f;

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
            esimd::simd<float, G * 16> f = q_code_dots<G>(kp, esimd::simd<uint32_t, 16>(slot) * static_cast<uint32_t>(kKDw * 4));
            const esimd::simd_mask<16> dead = (lane + my0) >= ntok;
#pragma unroll
            for (int h = 0; h < G; ++h) {
              esimd::simd<float, 16> v = f.template select<16, 1>(h * 16) * (kst * static_cast<float>(qsc[h]));
              v.merge(esimd::simd<float, 16>(-INFINITY), dead);
              sc.template select<16, 1>(h * 16) = v;
            }
          }
#pragma unroll
          for (int h = 0; h < G; ++h) esimd::slm_block_store<float, 16>(L::kScOff + (h * kStep + 16 * dq) * 4, sc.template select<16, 1>(h * 16).read());
          esimd::barrier();
          // The next step's slots into parity b ^ 1 only now: until this barrier another item may still be in the previous
          // step's C, which reads all four items' slots of that parity (a store before it races those reads: wrong V rows)
          if (more) esimd::slm_block_store<int32_t, 16>(L::kTsOff + ((b ^ 1) * kStep + 16 * dq) * 4, nslot);

          // ---- B: the softmax of this item's heads over the step's 64 scores ----
#pragma unroll
          for (int hh = 0; hh < Hi; ++hh) {
            const int h = Hi * dq + hh;
            if (Hi * kDQ != G && h >= G) continue;  // (the last items' missing heads when G is no multiple of 4)
            const esimd::simd<float, kStep> sv = esimd::slm_block_load<float, kStep>(L::kScOff + h * kStep * 4);
            const float mx = esimd::hmax<float>(sv), mo = mrun[hh];
            const float mn = mo > mx ? mo : mx;
            esimd::simd<float, 2> d2;
            d2[0] = mo - mn;
            d2[1] = 0.f;
            const esimd::simd<float, 2> e2 = esimd::exp(d2);
            const esimd::simd<float, kStep> pv = esimd::exp(sv - mn);  // (dead tokens: exp(-inf) = 0)
            lrun[hh] = lrun[hh] * e2[0] + esimd::reduce<float>(pv, std::plus<>());
            mrun[hh] = mn;
            esimd::slm_block_store<float, kStep>(L::kPOff + h * kStep * 4, pv);
            esimd::slm_scalar_store<float>(L::kAlOff + h * 4, e2[0]);
          }
          esimd::barrier();

          // ---- C: P V over this item's 64 dims, 32 tokens at a time ----
          const esimd::simd<float, L::kPad> al = esimd::slm_block_load<float, L::kPad>(L::kAlOff);
#pragma unroll
          for (int nt = 0; nt < kNT; ++nt)
#pragma unroll
            for (int h = 0; h < G; ++h) o.template select<16, 1>((nt * G + h) * 16) *= static_cast<float>(al[h]);
#pragma unroll 1
          for (int c2 = 0; c2 < kStep / kPvTokens; ++c2) {
            if (t0 + kPvTokens * c2 >= ntok) break;
            const esimd::simd<int32_t, kPvTokens> sl = esimd::slm_block_load<int32_t, kPvTokens>(L::kTsOff + (b * kStep + kPvTokens * c2) * 4);
            if constexpr (V4)
              pv_int4<G>(o, dq, c2, sl, vp, vsp);
            else
              pv_int8<G>(o, dq, c2, sl, vp, vsf);
          }
          if (more) {
            slot = nslot;
            kst = nkst;
          }
        }

        // ---- the end of the row: SPLIT, its states to the pair (o unnormalised in dim order, an own head's to pend, a
        // partner's head's to its inbox slot; the head's softmax item adds its max | sum); else every head's sum to SLM
        // (this item's heads), then this item's dims of every head: o / l (rotated back on int8-v4), bf16, gated ----
        if constexpr (SPLIT) {
          const int prow = sp.row0 + r;  // the row in the call's pend / mailbox
          auto to_pair = [&](int h, int off, esimd::simd<float, 16> v) SYCL_ESIMD_FUNCTION {
            if (h / kOwn == sp.side)
              esimd::block_store<float, 16>(sp.pend + (static_cast<size_t>(prow) * kOwn + h % kOwn) * kQsaPairWords + off, v);
            else
              mail::mail_send<16>(sp.peer_inbox + qsa_pair_slot(sp.parity, sp.rows_max, prow, kOwn, h % kOwn) + off, v.template bit_cast_view<uint32_t>().read(),
                                  kPairMailEmpty, mail::kNanWord);
          };
#pragma unroll
          for (int h = 0; h < G; ++h) {
            if constexpr (V4) {
#pragma unroll
              for (int gg = 0; gg < kDims / kVRotBlock; ++gg) {  // as the finish's blocks, unnormalised and unrotated (pair_combine rotates)
                esimd::simd<float, kVRotBlock> x;
#pragma unroll
                for (int tt = 0; tt < 2; ++tt)
#pragma unroll
                  for (int jj = 0; jj < 4; ++jj) x.template select<4, 8>(4 * tt + jj) = o.template select<4, 1>(((2 * gg + tt) * G + h) * 16 + jj * 4);
                to_pair(h, d0 + gg * kVRotBlock, x.template select<16, 1>(0));
                to_pair(h, d0 + gg * kVRotBlock + 16, x.template select<16, 1>(16));
              }
            } else {
#pragma unroll
              for (int nt = 0; nt < kNT; ++nt) {
                esimd::simd<float, 16> x;
#pragma unroll
                for (int j = 0; j < 4; ++j) x.template select<4, 4>(j) = o.template select<4, 1>((nt * G + h) * 16 + 4 * j);
                to_pair(h, d0 + nt * 16, x);
              }
            }
          }
#pragma unroll
          for (int hh = 0; hh < Hi; ++hh) {
            const int h = Hi * dq + hh;
            if (Hi * kDQ != G && h >= G) continue;
            esimd::simd<float, 16> ml(0.f);
            ml[0] = mrun[hh];
            ml[1] = lrun[hh];
            to_pair(h, kD, ml);
          }
          return;
        }
#pragma unroll
        for (int hh = 0; hh < Hi; ++hh) {
          const int h = Hi * dq + hh;
          if (Hi * kDQ == G || h < G) esimd::slm_scalar_store<float>(L::kLOff + h * 4, lrun[hh]);
        }
        esimd::barrier();
        const esimd::simd<float, L::kPad> lsum = esimd::slm_block_load<float, L::kPad>(L::kLOff);
#pragma unroll
        for (int h = 0; h < G; ++h) {
          const int hg = kvh * G + h;  // the card's q head
          const float *gate = y + static_cast<size_t>(r) * ldy + static_cast<size_t>(hg) * 2 * kD + kD + d0;
          qsa_bf16 *orow = out + (static_cast<size_t>(r) * hkv * G + hg) * kD + d0;
          if constexpr (V4) {
#pragma unroll
            for (int gg = 0; gg < kDims / kVRotBlock; ++gg) {  // the item's two rotated blocks: o tiles 2 gg, 2 gg + 1
              // tile 2 gg + tt's column 4 jj + w' = the block's dim 8 w' + 4 tt + jj (phase C's B order)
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
          } else {
#pragma unroll
            for (int nt = 0; nt < kNT; ++nt) {  // tile nt's column 4 j + w' = the tile's dim 4 w' + j (phase C's B order)
              esimd::simd<float, 16> x;
#pragma unroll
              for (int j = 0; j < 4; ++j) x.template select<4, 4>(j) = o.template select<4, 1>((nt * G + h) * 16 + 4 * j);
              finish_gated16(x, lsum[h], gate + nt * 16, orow + nt * 16);
            }
          }
        }
      });
}

template <int G>
sycl::event attend_group(sycl::queue &q, int rows, int hkv, int aq, QsaKv kv, const QsaCache &c, const int32_t *rec, int rstride, int seg_rows,
                         const qsa_bf16 *qrows, const int32_t *sel, const int32_t *sel_n, uint8_t *codes, const float *y, int ldy, qsa_bf16 *out,
                         const std::optional<QsaPfXmxSplit> &split, const float *v_mean) {
  qcodes<G>(q, rows, hkv, aq, qrows, codes);  // (in order on q: the attention reads them; the next batch's waits for this one)
  const bool v4 = kv == QsaKv::i8v4;
  if (split) {
    if constexpr (G == kQsaPfXmxSplitGroup) {
      return v4 ? attend<G, true, true>(q, rows, hkv, c, rec, rstride, seg_rows, sel, sel_n, codes, y, ldy, out, *split)
                : attend<G, false, true>(q, rows, hkv, c, rec, rstride, seg_rows, sel, sel_n, codes, y, ldy, out, *split);
    }
  }
  if (v4 && v_mean) return attend<G, true, false, true>(q, rows, hkv, c, rec, rstride, seg_rows, sel, sel_n, codes, y, ldy, out, {}, v_mean);
  return v4 ? attend<G, true, false>(q, rows, hkv, c, rec, rstride, seg_rows, sel, sel_n, codes, y, ldy, out, {})
            : attend<G, false, false>(q, rows, hkv, c, rec, rstride, seg_rows, sel, sel_n, codes, y, ldy, out, {});
}

}  // namespace

sycl::event qsa_attn_pf_xmx(sycl::queue &q, int rows, int hkv, int aq, QsaKv kv, const QsaCache &c, const int32_t *rec, int rstride, int seg_rows,
                            const qsa_bf16 *qrows, const int32_t *sel, const int32_t *sel_n, uint8_t *qcodes_buf, const float *y, int ldy, qsa_bf16 *out,
                            const std::optional<QsaPfXmxSplit> &split, const float *v_mean) {
  const int group = hkv > 0 && aq % hkv == 0 ? aq / hkv : 0;
  if (rows < 1 || hkv < 1 || std::ranges::find(kQsaPfXmxGroups, group) == kQsaPfXmxGroups.end() || (kv != QsaKv::i8 && kv != QsaKv::i8v4) || !c.k ||
      !c.v || !c.ks || !c.vs || !c.pages || !qrows || !qcodes_buf)
    throw std::invalid_argument("qsa_attn_pf_xmx: rows, 6, 8 or 12 q heads per kv head (aq " + std::to_string(aq) + ", hkv " + std::to_string(hkv) +
                                "), the int8 or int8-v4 cache with its scales, q and its codes' buffer");
  if (v_mean && kv != QsaKv::i8v4) throw std::invalid_argument("qsa_attn_pf_xmx: V means (QsaWeights::v_mean) centre the int8-v4 KV only");
  if (split ? (hkv != 1 || group != kQsaPfXmxSplitGroup || split->side < 0 || split->side > 1 || !split->pend || !split->peer_inbox || split->rows_max < 1 ||
               split->row0 < 0 || split->row0 + rows > split->rows_max)
            : (!y || ldy < 2 * kD * aq || !out))
    throw std::invalid_argument(split ? "qsa_attn_pf_xmx: the split by tokens takes one kv head with its " + std::to_string(kQsaPfXmxSplitGroup) +
                                            " q heads (here " + std::to_string(hkv) + " kv heads, " + std::to_string(aq) +
                                            " q heads), side 0 or 1, pend, the partner's inbox and rows [row0, row0 + rows) within the mailbox's rows"
                                      : "qsa_attn_pf_xmx: the gates (ldy " + std::to_string(ldy) + " >= 512 aq) and the output");
  switch (group) {
    case 6:
      return attend_group<6>(q, rows, hkv, aq, kv, c, rec, rstride, seg_rows, qrows, sel, sel_n, qcodes_buf, y, ldy, out, split, v_mean);
    case 8:
      return attend_group<8>(q, rows, hkv, aq, kv, c, rec, rstride, seg_rows, qrows, sel, sel_n, qcodes_buf, y, ldy, out, split, v_mean);
    default:
      return attend_group<12>(q, rows, hkv, aq, kv, c, rec, rstride, seg_rows, qrows, sel, sel_n, qcodes_buf, y, ldy, out, split, v_mean);
  }
}

}  // namespace xenithium::kernels
