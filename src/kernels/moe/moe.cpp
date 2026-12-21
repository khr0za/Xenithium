// Xenithium · MoE decode block.
#include "xenithium/kernels/moe/moe.hpp"
#include "xenithium/kernels/moe/moe_fp8.hpp"
#include "xenithium/kernels/moe/moe_i8.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <type_traits>

#include <sycl/ext/intel/esimd.hpp>

#include "xenithium/kernels/comm/wire.hpp"
#include "comm/wire_hop3.hpp"
#include "moe/moe_iq_launch.hpp"
#include "moe/moe_route_esimd.hpp"
#include "moe_dev.hpp"
#include "residual/hc_norm_esimd.hpp"
#include "xenithium/kernels/tile/w4_tile.hpp"
#include "xenithium/kernels/tile/w4_widen.hpp"
#include "xenithium/kernels/tile/w4a8_tile.hpp"
#include "xenithium/kernels/tile/rot_quant.hpp"
#include "xenithium/util/env.hpp"

namespace xenithium::kernels {
namespace {

namespace esimd = sycl::ext::intel::esimd;
namespace xmx = esimd::xmx;
using bf16 = moe_bf16;
using moed::i8_dot;
using moed::listed_rank;
using moed::ranked_entry;

// kM: the launch's row shape (rows.hpp: 4, 8 or 16), a template parameter of every row-dependent
// piece below. The 16-row shape's GEMM launches run two 8-row halves in each item (one load of each
// weight block, the 8-row body's DPAS chain per half: the same bits per row; two work-groups per tile read
// every tile twice) and the CPU path's fallback in two passes. Buffers inside one step (h, partial) are laid out by the
// shape; the routing record and the mailbox by the capacity kMoeRows, so steps of either shape can follow each other.
constexpr int kW = 16;  // columns per tile
constexpr int kKCall = 16;
constexpr int kGroup = 128;
constexpr int kCombineCols = 64;  // columns per combine work-item
// The four-card owner combine's item moves 128 columns (its partial, the peers' mailbox words and the output row). Each
// column keeps its sum, so no bit moves.
constexpr int kOwnerCombineCols = 128;
constexpr int kRouteLanes = 16;
// Prefetching the next
constexpr int kGateUpKSplit = 8;
constexpr int kDownKSplit = 2;  // (TP4's quarters: 1, moe_decode)

template <int M, int PER, bool CPU, bool FULL, bool SIG, bool SQRT>
class MoeRouteK;
template <int M, int KS, bool A8, int MC, bool OV>
class MoeGateUpK;
template <int M, int KS, bool A8, bool FH, int MC, int PK, int TW, bool OV>
class MoeDownK;
// How the combine's launch ends: the card's partial rounded (one card), the two-card exchange, the four-card two-hop
// sum, or the four-card owner sum (comm/wire.hpp, rows by owner: the card's own rows only).
// fp32: every row's sum to sc.acc, no exchange (the owner sum by copies follows); quad1: launch 1 of the four-card sum in
// three launches (combine_quad)
enum class CombineSum { local, pair, quad, owner, fp32, quad1 };
template <int M, CombineSum SUM>
class MoeCombineK;
class MoeQuadPairK;
class MoeQuadFinishK;

// XEN_MOE_CPU_JOIN (default 1; 0 = off): a step whose CPU link has no fallback and asks for the join
// (MoeCpuLink::no_fallback and ::join: GLM's full cold slab) runs no wait launch. Its combine joins the pool: an item whose row has pool rows waits for the request
// (cpu_wait's poll of the done word: the same request number, uncached loads, fences, bound and timeouts word) and
// reads each pool row from the pool's y where it reads the other slots' partials, in the same slot order with the same
// weights. The same sum: one launch fewer and no copy of the pool's rows into the partial. 0: the wait launch
// (cpu_wait) copies them, as before. A link with a fallback always takes the wait launch.
const bool g_cpu_join = util::env_int("XEN_MOE_CPU_JOIN").value_or(1) != 0;
inline bool cpu_join(const MoeCpuLink &l) { return l.mail != nullptr && l.no_fallback && l.join && g_cpu_join; }

// Order-preserving 16-bit image of bf16 bits: -0 -> +0, NaN -> lowest.
inline uint32_t ordered16(uint32_t b) {  // Selects only (the early return cost the route ~0.9 us per launch)
  b = b == 0x8000u ? 0u : b;
  const uint32_t o = (b & 0x8000u) ? (~b & 0xffffu) : (b | 0x8000u);
  return (b & 0x7fffu) > 0x7f80u ? 0u : o;
}
// Order-preserving 32-bit image of fp32 bits (MoeRouteMode::sigmoid_norm's keys): -0 -> +0, NaN -> 1 (below every
// number, -inf = 0x007fffff), so 0 is free for "taken" and for the padding past the experts.
inline uint32_t ordered32(uint32_t b) {
  b = b == 0x80000000u ? 0u : b;
  const uint32_t o = (b & 0x80000000u) ? ~b : (b | 0x80000000u);
  return (b & 0x7fffffffu) > 0x7f800000u ? 1u : o;
}
// The route's sigmoid (sigmoid_norm's p and the shared gate): one expression, so equal inputs give equal bits.
inline float route_sigmoid(float l) { return 1.f / (1.f + sycl::exp(-l)); }
// sqrt_softplus_norm's p (DeepSeek): sqrt(softplus(l)), softplus as ggml's (l > 20: l).
inline float route_sqrt_softplus(float l) { return sycl::sqrt(l > 20.f ? l : sycl::log1p(sycl::exp(l))); }
template <bool kSqrt>
inline float route_p(float l) {
  if constexpr (kSqrt) return route_sqrt_softplus(l);
  else return route_sigmoid(l);
}

// The route's selection key of expert e's logit: ordered16(bf16 bits) << 16 | (0xffff - e). Keys are unique, so one
// unsigned maximum is the larger bf16 value, then the lower expert id.
inline uint32_t route_key(float logit, int e) {
  return (ordered16(sycl::bit_cast<uint16_t>(bf16(logit))) << 16) | (0xffffu - static_cast<uint32_t>(e));
}
inline int route_key_expert(uint32_t key) { return static_cast<int>(0xffffu - (key & 0xffffu)); }
inline float route_key_value(uint32_t key) {  // the bf16 value back (ordered16's inverse on non-NaN values)
  const uint32_t o = key >> 16;
  const uint16_t vb = static_cast<uint16_t>((o & 0x8000u) ? (o ^ 0x8000u) : (~o & 0xffffu));
  return static_cast<float>(sycl::bit_cast<bf16>(vb));
}

// The largest of N keys as a tree (log2 N dependent steps; an in-order loop is N - 1). Exact in any order.
template <int N>
inline uint32_t tree_max(const uint32_t (&k)[N]) {
  static_assert((N & (N - 1)) == 0, "tree_max: a power of two");
  uint32_t t[N];
#pragma unroll
  for (int x = 0; x < N; ++x) t[x] = k[x];
#pragma unroll
  for (int w = N / 2; w >= 1; w /= 2)
#pragma unroll
    for (int x = 0; x < w; ++x) t[x] = t[x] > t[x + w] ? t[x] : t[x + w];
  return t[0];
}

// A bitmap's set bits below bit n (n < N x 32), and all of them.
template <int N>
inline int bits_below(const uint32_t (&w)[N], int n) {
  int c = 0;
#pragma unroll
  for (int k = 0; k < N; ++k) {
    const uint32_t keep = k < (n >> 5) ? ~0u : k == (n >> 5) ? (1u << (n & 31)) - 1u : 0u;
    c += static_cast<int>(sycl::popcount(w[k] & keep));
  }
  return c;
}
template <int N>
inline int bits_total(const uint32_t (&w)[N]) {
  int c = 0;
#pragma unroll
  for (int k = 0; k < N; ++k) c += static_cast<int>(sycl::popcount(w[k]));
  return c;
}

template <int N>
inline esimd::simd<float, N> sigmoid_v(esimd::simd<float, N> x) SYCL_ESIMD_FUNCTION {
  return esimd::inv(esimd::simd<float, N>(1.f) + esimd::exp(-x));
}
// MoeShape::act_clamp c > 0 (GLM 10): g = min(g, c), u = clamp(u, -c, c), on the bf16-rounded g and u, before
// silu(g) * u. c = 0: no change (a uniform branch; the h arithmetic after it is the same).
template <int N>
inline void act_clamp(esimd::simd<float, N> &g, esimd::simd<float, N> &u, float c) SYCL_ESIMD_FUNCTION {
  if (c > 0.f) {
    g = esimd::min(g, esimd::simd<float, N>(c));
    u = esimd::max(esimd::min(u, esimd::simd<float, N>(c)), esimd::simd<float, N>(-c));
  }
}

// The rows a slot computes, packed into dense kR-row blocks. At 16-32 rows a routed expert gets
// 1.5-2.1 rows on average, which sit in different 8-row quarters of the step: computing every quarter that holds one
// re-read x (the A operand) per quarter and stored every computed row. Packed, a routed slot computes ceil(n / kR)
// blocks of its own rows (one block for n <= kR) and stores only those n rows; every buffer keeps its per-row layout
// (h [slot][row], the partial [slot][row]), so the combine, the CPU path and the tests read them as before. Pack entry i
// = the i-th row of the slot's mask in ascending order; the last block's tail repeats the last routed row (computed,
// never stored). A DPAS row's sums do not depend on the other rows of its call, so a row's bits are the same in any
// block position (test-moe: 17-32-row steps == each row alone). The shared slot packs every row in order.
template <int kN>
struct RowPack {
  esimd::simd<int32_t, kN> row;  // one vector, not kN scalars: 32 scalar entries spilled the 32-row kernels
  int n = 0;  // rows stored: entries [0, n) of row
};
template <int kN>
inline RowPack<kN> pack_rows(uint32_t mask) SYCL_ESIMD_FUNCTION {
  RowPack<kN> p;
  int last = 0;
#pragma unroll
  for (int i = 0; i < kN; ++i) {
    const bool more = mask != 0u;
    last = more ? __builtin_ctz(mask) : last;
    p.row[i] = last;
    p.n += more ? 1 : 0;
    mask &= mask - 1u;  // 0 stays 0
  }
  return p;
}
// The 64-row shape's rows: lo = rows 0-31, hi = rows 32-63, in ascending row order as above. Two
// 32-bit words, not one 64-bit one: every item builds a pack, and 64-bit integer operations are emulated.
template <int kN>
inline RowPack<kN> pack_rows(uint32_t lo, uint32_t hi) SYCL_ESIMD_FUNCTION {
  RowPack<kN> p;
  int last = 0;
#pragma unroll
  for (int i = 0; i < kN; ++i) {
    const bool in_lo = lo != 0u, more = in_lo || hi != 0u;
    const int at = in_lo ? __builtin_ctz(lo) : 32 + __builtin_ctz(hi | 0x80000000u);  // (the guard bit: hi may be 0 when !more)
    last = more ? at : last;
    p.row[i] = last;
    p.n += more ? 1 : 0;
    lo &= lo - 1u;  // 0 stays 0
    hi &= in_lo ? hi : hi - 1u;  // hi's turn only once lo is empty
  }
  return p;
}
// A routed slot's rows as mask words: word w, bit r = row 32 w + r (MoeRoute::mask, then mask_hi). One word up to the
// 32-row shape, kM / 32 words above it.
template <int kM>
inline constexpr int kMaskWordsOf = kM > kStepRows32 ? kM / kMoeMaskBits : 1;
template <int kWords>
struct RowMask {
  uint32_t word[kWords];
};
// Slot u's mask from its first word (the caller's own load, issued beside the slot's blob pointer) and the record's
// further words.
template <int kWords>
inline RowMask<kWords> slot_mask(const MoeRoute *rt, int u, uint32_t first_word) SYCL_ESIMD_FUNCTION {
  RowMask<kWords> m;
  m.word[0] = first_word;
#pragma unroll
  for (int w = 1; w < kWords; ++w) m.word[w] = rt->mask_hi[w - 1][u];
  return m;
}
// (row_count, first_row and has_rows are plain scalar code: the route's SIMT kernel calls them too)
template <int kWords>
inline int row_count(const RowMask<kWords> &m) {
  int c = 0;
#pragma unroll
  for (int w = 0; w < kWords; ++w) c += __builtin_popcount(m.word[w]);
  return c;
}
// The lowest row of a mask (a mask with no row: 0), and whether it holds a row.
template <int kWords>
inline int first_row(const RowMask<kWords> &m) {
  int r = 0;
#pragma unroll
  for (int w = kWords - 1; w >= 0; --w) r = m.word[w] != 0u ? kMoeMaskBits * w + __builtin_ctz(m.word[w]) : r;
  return r;
}
template <int kWords>
inline bool has_rows(const RowMask<kWords> &m) {
  uint32_t any = 0u;
#pragma unroll
  for (int w = 0; w < kWords; ++w) any |= m.word[w];
  return any != 0u;
}
// The first kN rows of a mask, packed as above. One and two words keep their own forms; more words (the 128-row
// shape's four) take the next row from the lowest word that still holds one.
template <int kN, int kWords>
inline RowPack<kN> pack_rows(const RowMask<kWords> &m) SYCL_ESIMD_FUNCTION {
  if constexpr (kWords == 1) {
    return pack_rows<kN>(m.word[0]);
  } else if constexpr (kWords == 2) {
    return pack_rows<kN>(m.word[0], m.word[1]);
  } else {
    RowMask<kWords> left = m;
    RowPack<kN> p;
    int last = 0;
#pragma unroll
    for (int i = 0; i < kN; ++i) {
      const bool more = has_rows(left);
      last = more ? first_row(left) : last;
      p.row[i] = last;
      p.n += more ? 1 : 0;
      bool cleared = false;  // that row's bit: the lowest set bit of the lowest word that holds one
#pragma unroll
      for (int w = 0; w < kWords; ++w) {
        const bool here = !cleared && left.word[w] != 0u;
        left.word[w] &= here ? left.word[w] - 1u : ~0u;
        cleared = cleared || here;
      }
    }
    return p;
  }
}
// Pack entries [w kN, w kN + kN) of a wider pack: the w-th window of a slot's rows (64 rows = two 32-row windows).
template <int kN, int kAll>
inline RowPack<kN> pack_window(const RowPack<kAll> &all, int w) SYCL_ESIMD_FUNCTION {
  RowPack<kN> p;
  esimd::simd<int32_t, kAll> rows = all.row;  // (select needs a non-const vector)
  p.row = rows.template select<kN, 1>(w * kN);
  const int left = all.n - w * kN;
  p.n = left < 0 ? 0 : left > kN ? kN : left;
  return p;
}
// kN consecutive rows from `first` (the shared slot's rows of one window).
template <int kN>
inline RowPack<kN> row_run(int first) SYCL_ESIMD_FUNCTION {
  RowPack<kN> p;
  p.row = esimd::simd<int32_t, kN>(first, 1);
  p.n = kN;
  return p;
}
template <int kN>
inline RowPack<kN> all_rows() SYCL_ESIMD_FUNCTION {
  RowPack<kN> p;
#pragma unroll
  for (int i = 0; i < kN; ++i) p.row[i] = i;
  p.n = kN;
  return p;
}
// The blocks of kR packed rows that hold stored rows (bit b: pack entries [b kR, b kR + kR)).
template <int kR>
inline uint32_t pack_blocks(int n) SYCL_ESIMD_FUNCTION {
  return (1u << ((n + kR - 1) / kR)) - 1u;
}

// x rows (pack entries [at, at + kM)) -> the A operand of one 128-k group.
template <int kM, int kN>
inline esimd::simd<bf16, kM * kGroup> a_group(const bf16 *x, int ld, int k0, const RowPack<kN> &p, int at = 0) SYCL_ESIMD_FUNCTION {
  esimd::simd<bf16, kM * kGroup> a;
#pragma unroll
  for (int r = 0; r < kM; ++r) a.template select<kGroup, 1>(r * kGroup) = esimd::block_load<bf16, kGroup>(x + static_cast<size_t>(p.row[at + r]) * ld + k0);
  return a;
}
// x rows [kM][k] -> the A operand of one 128-k group (rows in order: the CPU path's fallback).
template <int kM>
inline esimd::simd<bf16, kM * kGroup> a_group(const bf16 *x, int ld, int k0) SYCL_ESIMD_FUNCTION {
  esimd::simd<bf16, kM * kGroup> a;
#pragma unroll
  for (int r = 0; r < kM; ++r) a.template select<kGroup, 1>(r * kGroup) = esimd::block_load<bf16, kGroup>(x + static_cast<size_t>(r) * ld + k0);
  return a;
}

// A k piece of a TP blob's down codes (moe_tp_layout): PK = 64, a half block (512 bytes = the first or second half of a
// 1024-byte block); PK = 32, a quarter block (256 bytes). Byte (kg/2)*16 +
// lane; PK / 16 bf16 DPAS calls give the piece's fp32 sum before its group's scale.
constexpr int kHalf = 64, kHalfBytes = kW4BlockBytes / 2, kQuarter = 32;
template <int PK>
inline constexpr int kPieceBytes = PK * kW4BlockBytes / kGroup;
template <int kM, int PK, int kN>
inline esimd::simd<bf16, kM * PK> a_piece(const bf16 *x, int ld, int k0, const RowPack<kN> &p) SYCL_ESIMD_FUNCTION {
  esimd::simd<bf16, kM * PK> a;
#pragma unroll
  for (int r = 0; r < kM; ++r) a.template select<PK, 1>(r * PK) = esimd::block_load<bf16, PK>(x + static_cast<size_t>(p.row[r]) * ld + k0);
  return a;
}
template <int kM, int PK = kHalf>
inline esimd::simd<float, kM * kW> piece_dot(esimd::simd<uint8_t, kPieceBytes<PK>> raw, esimd::simd<bf16, kM * PK> a) SYCL_ESIMD_FUNCTION {
  constexpr int kAcc = kM * kW;
  constexpr int kCB = w4::kCallBytes;  // 128
  esimd::simd<float, kAcc> gsum(0.f);
#pragma unroll
  for (int j = 0; j < PK / kKCall; ++j) {
    const esimd::simd<uint8_t, kCB> bytes = raw.template select<kCB, 1>(j * kCB);
    const esimd::simd<int16_t, kCB> lo = esimd::simd<int16_t, kCB>(bytes & 15) - kW4Zero;
    const esimd::simd<int16_t, kCB> hi = esimd::simd<int16_t, kCB>(bytes >> 4) - kW4Zero;
    esimd::simd<bf16, 2 * kCB> b;
    b.template select<kCB, 2>(0) = esimd::simd<float, kCB>(lo);
    b.template select<kCB, 2>(1) = esimd::simd<float, kCB>(hi);
    esimd::simd<bf16, kM * kKCall> at;
#pragma unroll
    for (int r = 0; r < kM; ++r) at.template select<kKCall, 1>(r * kKCall) = a.template select<kKCall, 1>(r * PK + j * kKCall);
    gsum = xmx::dpas<8, kM, float, float, bf16, bf16>(gsum, b, at);
  }
  return gsum;
}

// The 16-row shape's W4 x bf16 tiles. NC calls' B operands (q - 8 as bf16, VNNI: group_dot's /
// piece_dot's widening, call by call) from raw bytes, made once and shared by both 8-row halves; each half's DPAS chain
// then runs in group_dot's call order on its own sums: the same bits as the 8-row tile, one widening for 16 rows.
template <int NC, int NB>
inline esimd::simd<bf16, NC * 2 * w4::kCallBytes> b_calls(esimd::simd<uint8_t, NB> raw, int c0) SYCL_ESIMD_FUNCTION {
  constexpr int kCB = w4::kCallBytes;
  esimd::simd<bf16, NC * 2 * kCB> b;
#pragma unroll
  for (int c = 0; c < NC; ++c) {
    const esimd::simd<uint8_t, kCB> bytes = raw.template select<kCB, 1>((c0 + c) * kCB);
    const esimd::simd<int16_t, kCB> lo = esimd::simd<int16_t, kCB>(bytes & 15) - kW4Zero;
    const esimd::simd<int16_t, kCB> hi = esimd::simd<int16_t, kCB>(bytes >> 4) - kW4Zero;
    b.template select<kCB, 2>(c * 2 * kCB) = esimd::simd<float, kCB>(lo);
    b.template select<kCB, 2>(c * 2 * kCB + 1) = esimd::simd<float, kCB>(hi);
  }
  return b;
}
// b_calls on the gate|up codes, stored in the s4 order (tile/w4_widen.hpp): the same values per call.
template <int NC>
inline esimd::simd<bf16, NC * 2 * w4::kCallBytes> s4_calls(esimd::simd<uint8_t, kW4BlockBytes> raw, int c0) SYCL_ESIMD_FUNCTION {
  constexpr int kCB = w4::kCallBytes;
  esimd::simd<bf16, NC * 2 * kCB> b;
#pragma unroll
  for (int c = 0; c < NC; ++c) b.template select<2 * kCB, 1>(c * 2 * kCB) = w4::s4_call_codes(raw, c0 + c);
  return b;
}
// gsum [kHS][kR][16] += x rows (the pack's [kHS x kR] entries)[k0, k0 + NC x 16) * B, per block in call order (the
// blocks of hm only).
template <int kR, int kHS, int NC>
inline void dot_calls(esimd::simd<float, kHS * kR * kW> &gsum, esimd::simd<bf16, NC * 2 * w4::kCallBytes> b, const bf16 *x, int ld, int k0,
                      uint32_t hm, const RowPack<kHS * kR> &p) SYCL_ESIMD_FUNCTION {
  constexpr int kCB = w4::kCallBytes, kK = NC * kKCall;
#pragma unroll
  for (int hh = 0; hh < kHS; ++hh) {
    if (!((hm >> hh) & 1u)) continue;
    esimd::simd<bf16, kR * kK> a;
#pragma unroll
    for (int r = 0; r < kR; ++r) a.template select<kK, 1>(r * kK) = esimd::block_load<bf16, kK>(x + static_cast<size_t>(p.row[hh * kR + r]) * ld + k0);
    esimd::simd<float, kR * kW> gs = gsum.template select<kR * kW, 1>(hh * kR * kW);
#pragma unroll
    for (int c = 0; c < NC; ++c) {
      esimd::simd<bf16, kR * kKCall> at;
#pragma unroll
      for (int r = 0; r < kR; ++r) at.template select<kKCall, 1>(r * kKCall) = a.template select<kKCall, 1>(r * kK + c * kKCall);
      const esimd::simd<bf16, 2 * kCB> bc = b.template select<2 * kCB, 1>(c * 2 * kCB);
      gs = xmx::dpas<8, kR, float, float, bf16, bf16>(gs, bc, at);
    }
    gsum.template select<kR * kW, 1>(hh * kR * kW) = gs;
  }
}

// the 16- / 32-row shapes: 8-row blocks per item.
// The 64- and 128-row shapes: one body still computes at most four blocks (eight blocks of accumulators do not
// fit the registers), so a slot with more than 32 rows runs the four-block body once per 32-row window of its pack.
inline constexpr int kBodyBlocksMax = 4;
template <int MC>
inline constexpr int kBlockRows = MC > 8 ? 8 : MC;  // rows of one DPAS chain
template <int MC>
inline constexpr int kHalvesOf = MC > 8 ? std::min(MC / 8, kBodyBlocksMax) : 1;  // blocks one body computes
template <int MC>
inline constexpr int kWindowsOf = MC / (kHalvesOf<MC> * kBlockRows<MC>);  // packed-row windows of a slot (2 at 64 rows, 4 at 128)
// On the shapes above 32 rows a routed slot of 9-16 rows runs the two-block body (the 16-row shape's): with every
// multi-block slot in the window loop, gate_up + down cost more per layer than with this tier.
template <int MC>
inline constexpr bool kTwoBlockTier = kWindowsOf<MC> > 1;
// The first row of block hh of the shared slot's pack (its rows are consecutive): hh x 8 on the shapes of one window (a
// constant), the pack's entry on the wider shapes, whose later windows start at rows 32, 64 and 96.
template <int MC, int kN>
inline int block_row0(const RowPack<kN> &pk, int hh) SYCL_ESIMD_FUNCTION {
  if constexpr (kWindowsOf<MC> > 1) return pk.row[hh * kBlockRows<MC>];
  else return hh * kBlockRows<MC>;
}

// The h and partial scratch hold one row (max(inter, shared_inter) bf16 / hidden fp32) per entry. Up to 32 rows the
// entry of (slot u, row r) is u x kM + r at the launch's shape kM: [slot][row] (the CPU path, rot_quant and the A8 h
// use it). The shapes above 32 rows number them by (row, rank): entry r x (topk + 1) + j is row r's j-th listed slot
// (the route's row_slot, ascending), entry r x (topk + 1) + topk its shared slot. A [slot][row] 64-row scratch takes
// (64 topk + 1) x 64 entries, of which a step uses at most 64 (topk + 1); by rank the 64- and 128-row shapes fit in the
// 32-row shape's entries (moe_scratch_entries), which gives the cards' VRAM back to the KV pool. Every reader loads the
// same row from its entry, so the sums keep their bits.
template <int kM>
inline constexpr bool kRankedScratch = kM > kStepRows32;
// (ranked_entry and listed_rank: moe_dev.hpp)
// The entry of (slot u, row r) at the launch's shape kM (u == slots: the shared slot).
template <int kM>
inline int scratch_entry(const MoeRoute *rt, int u, int r, int slots, int topk) SYCL_ESIMD_FUNCTION {
  if constexpr (kRankedScratch<kM>) return ranked_entry(r, u == slots ? topk : listed_rank(rt, u, r), topk);
  else return u * kM + r;
}
// A slot's rows are addressed as entry_base(u) + row_entry(r): [slot][row] = the slot's block + the row, ranked = 0 + the
// row's entry. So the 1-32-row shapes keep their address arithmetic as it was.
template <int kM>
inline int entry_base(int u) SYCL_ESIMD_FUNCTION {
  if constexpr (kRankedScratch<kM>) return 0;
  else return u * kM;
}
template <int kM>
inline int row_entry(const MoeRoute *rt, int u, int r, int slots, int topk) SYCL_ESIMD_FUNCTION {
  if constexpr (kRankedScratch<kM>) return scratch_entry<kM>(rt, u, r, slots, topk);
  else return r;
}
// Entries from one row of the shared slot to the next (the shared slot holds every row, so its entries are evenly spaced).
template <int kM>
inline int shared_entry_pitch(int topk) {
  return kRankedScratch<kM> ? topk + 1 : 1;
}
// A pack's rows as row_entry values of slot u: the h / partial rows the pack names sit at (entry_base + entry) x width.
template <int kM, int kN>
inline RowPack<kN> entries_of(RowPack<kN> pk, const MoeRoute *rt, int u, int slots, int topk) SYCL_ESIMD_FUNCTION {
  if constexpr (kRankedScratch<kM>) {
#pragma unroll
    for (int i = 0; i < kN; ++i) pk.row[i] = scratch_entry<kM>(rt, u, pk.row[i], slots, topk);
  }
  return pk;
}

// ---- launch 2: route ----------------------------------------------------------------------------
// One work-group, one 16-lane sub-group per row. The launch is one chain of latencies (an item per hardware thread, no
// work to spread), so each phase keeps its dependent chain short and nothing waits on a global round trip it could
// have issued earlier:
// - lane l holds experts l, l + 16, l + 32, ... as keys (route_key: order-preserving bf16 value << 16 | 0xffff - id):
//   one load message reads 16 adjacent logits. Keys are unique, so a maximum is the larger value, then the lower id;
// - K passes: the lane's tree maximum, the sub-group maximum, the winner cleared; lane j keeps pass j's key;
// - the softmax over lanes < K: one sub-group sum, the same lanes in the same order whatever the layout;
// - the list is ascending expert id over this card's list range. Lane j of row r ORs bit r into the expert's row mask
//   and the expert's bit into a presence bitmap (SLM); after one barrier an expert's slot is the count of present
//   experts below it (bits_below), so every lane knows its slot without a work-group scan. The expert's first row
//   writes its list entry (id, blob, row mask, hits, the zeros of the rows not routed to it), every lane its own
//   weight and its row slot (its expert's rank among the row's listed experts, from the sub-group's other lanes);
// - the lane's expert's blob pointer and hit counter are read right after the selection, so their round trip runs
//   under the barriers. Hits (optional, device [experts]) += 1 per expert of the list: the decode reads the server's
//   hot-expert ranking counts. Each expert has one writer (its first row), so a plain add is race-free.
// Per-row rule for the CPU path: a row hands the layer's pool experts it routes to (cold[] == 2) to the host pool when
// it routes to at least cpu.min_cold of them (a sub-group sum over its top-k lanes), so a (row, expert) pair's unit is
// a function of that row alone. Experts with pool rows (a second bitmap) go to cpu_slot / cpu_blob / cpu_mask (the
// pool's rows) and the mailbox in list order (index = pool experts below it); an expert whose every row is the pool's
// gets a null blob[] entry (gate_up / down skip it), one that other rows need stays on the card (the wait launch
// overwrites only the pool's rows of its partial). Then x's rows to cpu.x and the request number (a device counter:
// unique per graph replay) to the mailbox after a system-scope release fence. A per-row rule keeps a sequence's bits
// from depending on its batch-mates' routes.
// The 128-row shape's 2,048 (row, lane) pairs do not fit one work-group (kRouteItemsMax), so its items carry two rows
// of their lane, one after the other in every phase: sub-group g holds rows g and g + 64. A row's selection, weights
// and list entries do not depend on which sub-group computes them or in which turn.
inline constexpr int kRouteItemsMax = 1024;  // the largest work-group the cards run
// One row's lane after the selection: its expert among the row's top-k (lanes >= K hold none) and where the card's
// list puts it.
struct RouteLane {
  int expert = 0;                // the lane's selected expert (global id)
  float weight = 0.f;            // its softmax weight over the row's top-k
  bool in = false;               // the row is live and the expert is on this card's list
  int el = 0;                    // its list entry (the expert id from the list's first)
  const uint8_t *blob = nullptr;  // its blob, from the card's table
  uint32_t hit = 0u;             // its hit counter as read
  int rank = 0;                  // among the row's listed experts (ascending id = ascending slot)
  bool pool = false;             // the CPU path: the expert is the host pool's
  int n_pool = 0;                // the CPU path: the row's pool experts
};
// kSig (MoeRouteMode::sigmoid_norm, GLM-5.3): lane keys = ordered32(p + bias[e]) in fp32, p = sigmoid(fp32 logit)
// (bias null: p alone). A pass takes the sub-group max of the keys, then the sub-group min of the expert ids at that
// key (the lowest id wins a tie; a lane's experts ascend, so its first match is its lowest). Lane j < K then reads
// its expert's logit again and computes p with the same expression; every lane sums the K p in rank order
// (select_from_group: the same order on every card); w = p / max(sum, route_floor) * route_scale.
// kSqrt (MoeRouteMode::sqrt_softplus_norm, DeepSeek-V4): the same with p = sqrt(softplus(fp32 logit)) and
// w = p / (sum + route_floor) * route_scale.
// shared_gate false: rt->shared_gate = 1 and column E is not read (the router has `experts` rows).
template <int kM, int PER, bool kCpu, bool kFull, bool kSig = false, bool kSqrt = false>
sycl::event route(sycl::queue &q, const MoeShape &s, int rows, const float *logits, int ld, const uint8_t *const *blobs, MoeRoute *rt,
                  uint32_t *hits = nullptr, const bf16 *xin = nullptr, const uint8_t *cold = nullptr, MoeCpuLink cpu = {},
                  const float *bias = nullptr) {
  static_assert(!kSig || !kFull, "moe route: sigmoid_norm takes the guarded key load");
  const int H = s.hidden;
  const bool sg_on = s.shared_gate;  // false: the shared expert's weight is 1
  const float r_scale = s.route_scale, r_floor = s.route_floor;
  const bool clamp_sum = s.clamp_route_sum;
  const int32_t *selected = kSqrt ? s.selected_experts : nullptr;
  const int E = s.experts, K = s.topk, card = s.card, cards = s.cards, per_ep = E / s.cards;
  const int l0 = s.tp ? 0 : card * per_ep, l1 = s.tp ? E : (card + 1) * per_ep;  // the list's experts
  const int T = s.shared_inter / kW;
  constexpr int kRowsPerItem = kM * kRouteLanes > kRouteItemsMax ? kM * kRouteLanes / kRouteItemsMax : 1;
  constexpr int kSubGroups = kM / kRowsPerItem;  // sub-group g holds rows g + j kSubGroups, j < kRowsPerItem
  constexpr int kItems = kSubGroups * kRouteLanes;
  // The shapes above 32 rows (kWide): an expert's rows are kMaskWords mask words (32 rows each). Each lane writes its
  // own weight into the record; the other shapes also write the zeros of a slot's unrouted rows (a wide record holds a
  // row's own slots only: the combine reads no others).
  const bool iq_hot = s.iq;  // MoeRoute::hot (uniform)
  constexpr bool kWide = kM > kStepRows32;
  constexpr int kMaskWords = kMaskWordsOf<kM>;
  static_assert(!kWide || !kCpu, "moe route: the CPU path stops at 32 rows");
  constexpr int kEntries = PER * kRouteLanes;  // the experts an instance can list (>= l1 - l0)
  constexpr int kPerItem = std::max(1, kEntries / kItems);  // table entries an item zeroes
  static_assert(kPerItem * kItems >= kEntries, "moe route: the items zero every table entry");
  constexpr int kBitWords = kEntries / 32;
  const bool join = kCpu && cpu_join(cpu);  // MoeRoute::join: the combine joins the pool (XEN_MOE_CPU_JOIN)
  return q.submit([&](sycl::handler &h) {
    sycl::local_accessor<uint32_t, 1> mask(sycl::range<1>(kEntries * kMaskWords), h);  // [expert][word]: its rows
    sycl::local_accessor<uint32_t, 1> present(sycl::range<1>(kBitWords), h);  // bit e: expert e is listed
    sycl::local_accessor<uint32_t, 1> cmask(sycl::range<1>(kCpu ? kEntries : 1), h);  // the pool's rows per expert
    sycl::local_accessor<uint32_t, 1> pooled(sycl::range<1>(kCpu ? kBitWords : 1), h);  // bit e: expert e has pool rows
    sycl::local_accessor<uint32_t, 1> hotb(sycl::range<1>(kBitWords), h);  // bit e: the card computes expert e (MoeRoute::hot)
    h.parallel_for<MoeRouteK<kM, PER, kCpu, kFull, kSig, kSqrt>>(
        sycl::nd_range<1>(kItems, kItems), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(kRouteLanes)]] {
          const auto sg = it.get_sub_group();
          const int g = static_cast<int>(sg.get_group_linear_id());
          const int lane = static_cast<int>(sg.get_local_linear_id());
          const int i = static_cast<int>(it.get_local_linear_id());
#pragma unroll
          for (int x = 0; x < kPerItem; ++x) {
            const int e = i * kPerItem + x;
            if (e < l1 - l0) {
#pragma unroll
              for (int w = 0; w < kMaskWords; ++w) mask[e * kMaskWords + w] = 0u;
              if constexpr (kCpu) cmask[e] = 0u;
            }
          }
          if (i < kBitWords) {
            present[i] = 0u;
            hotb[i] = 0u;
            if constexpr (kCpu) pooled[i] = 0u;
          }
          // the CPU path (uniform: every item reads the same words)
          const bool cpu_on = kCpu && cpu.mail != nullptr && rows >= cpu.min_rows && cpu.state[1] != 0u;
          // Row r's selection in this sub-group: the lane's expert and weight, and its place on the card's list.
          auto select = [&](int r) {
            RouteLane p;
            const float *lr = logits + static_cast<size_t>(r) * ld + lane;
            uint32_t key[PER];
            if constexpr (kSig) {  // fp32 keys p + bias (or p) in the 32-bit order; the ids stay implicit (x * kRouteLanes + lane)
#pragma unroll
              for (int x = 0; x < PER; ++x) {
                const int e = x * kRouteLanes + lane;
                const bool live = !selected && e < E;
                const float pe = route_p<kSqrt>(lr[live ? x * kRouteLanes : 0]);  // the fp32 logit, as llama.cpp
                const float kv = pe + (bias && live ? bias[e] : 0.f);  // + 0 without a bias: p >= +0, so the same bits
                key[x] = live ? ordered32(sycl::bit_cast<uint32_t>(kv)) : 0u;
              }
            } else {
#pragma unroll
              for (int x = 0; x < PER; ++x) {  // (kFull: every lane's PER keys exist; else a clamped load, then a select)
                const int e = x * kRouteLanes + lane;
                const bool live = kFull || e < E;
                key[x] = live ? route_key(lr[live ? x * kRouteLanes : 0], e) : 0u;
              }
            }
            // the shared expert's gate logit, read with the keys (shared_gate false: no gate row)
            const float gate_logit = sg_on ? logits[static_cast<size_t>(r) * ld + E] : 0.f;
            if constexpr (kSig) {
              constexpr int kNone = 0x7fffffff;
              int my_e = selected && r < rows && lane < K ? selected[static_cast<size_t>(r) * K + lane] : 0;
              for (int j = 0; !selected && j < K; ++j) {
                const uint32_t m = sycl::reduce_over_group(sg, tree_max(key), sycl::maximum<uint32_t>());
                int xi = PER;  // this lane's first expert at the key (its lowest id: a lane's ids ascend with x)
#pragma unroll
                for (int x = PER - 1; x >= 0; --x) xi = key[x] == m ? x : xi;
                const int win = sycl::reduce_over_group(sg, xi < PER ? xi * kRouteLanes + lane : kNone, sycl::minimum<int>());
#pragma unroll
                for (int x = 0; x < PER; ++x) key[x] = x * kRouteLanes + lane == win ? 0u : key[x];
                if (lane == j) my_e = win == kNone ? 0 : win;  // (kNone: topk > experts, refused by the callers)
              }
              p.expert = my_e;
              const float pv = lane < K ? route_p<kSqrt>(logits[static_cast<size_t>(r) * ld + my_e]) : 0.f;
              float z = 0.f;  // rank order on every lane: the same bits on every lane and card
              for (int k2 = 0; k2 < K; ++k2) z += sycl::select_from_group(sg, pv, k2);
              const float d = kSqrt && !clamp_sum ? z + r_floor : z < r_floor ? r_floor : z;
              p.weight = pv / d * r_scale;
            } else {
              uint32_t mine = 0u, top = 0u;  // lane j < K: the j-th largest key; top: the largest
              for (int j = 0; j < K; ++j) {
                const uint32_t m = sycl::reduce_over_group(sg, tree_max(key), sycl::maximum<uint32_t>());
#pragma unroll
                for (int x = 0; x < PER; ++x) key[x] = key[x] == m ? 0u : key[x];
                if (j == 0) top = m;
                if (lane == j) mine = m;
              }
              p.expert = lane < K ? route_key_expert(mine) : 0;
              const float my_v = lane < K ? route_key_value(mine) : 0.f;
              const float ex = lane < K ? sycl::exp(my_v - route_key_value(top)) : 0.f;
              const float z = sycl::reduce_over_group(sg, ex, sycl::plus<float>());
              p.weight = ex / z;
            }
            if (lane < K) {
              rt->ids[r][lane] = p.expert;
              rt->topw[r][lane] = p.weight;
            }
            if (lane == 0) rt->shared_gate[r] = sg_on ? 1.f / (1.f + sycl::exp(-static_cast<float>(bf16(gate_logit)))) : 1.f;
            // The list covers this card's experts (EP) or all of them (TP).
            p.in = lane < K && r < rows && p.expert >= l0 && p.expert < l1;
            p.el = p.in ? p.expert - l0 : 0;
            p.blob = p.in && blobs ? blobs[p.el] : nullptr;
            p.hit = p.in && hits ? hits[p.expert] : 0u;
            p.pool = cpu_on && p.in && cold[p.el] == 2;
            p.n_pool = cpu_on ? sycl::reduce_over_group(sg, p.pool ? 1 : 0, sycl::plus<int>()) : 0;  // this row's pool experts
            // The row's listed experts' count (its slot list: below, the combine's)
            const int n_in = sycl::reduce_over_group(sg, p.in ? 1 : 0, sycl::plus<int>());
            if (lane == 0) rt->row_n[r] = n_in;
            for (int k2 = 0; k2 < K; ++k2) {
              const int o = sycl::select_from_group(sg, p.in ? p.expert : -1, k2);
              p.rank += p.in && o >= 0 && o < p.expert ? 1 : 0;
            }
            return p;
          };
          RouteLane pick[kRowsPerItem];
#pragma unroll
          for (int j = 0; j < kRowsPerItem; ++j) pick[j] = select(g + j * kSubGroups);
          sycl::group_barrier(it.get_group());  // the tables zeroed
          auto atomic_or = [](uint32_t &word, uint32_t bit) {
            sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::work_group, sycl::access::address_space::local_space>(word)
                .fetch_or(bit);
          };
#pragma unroll
          for (int j = 0; j < kRowsPerItem; ++j) {
            const RouteLane &p = pick[j];
            if (!p.in) continue;
            const int r = g + j * kSubGroups;
            atomic_or(mask[p.el * kMaskWords + (kWide ? r / kMoeMaskBits : 0)], 1u << (kWide ? r % kMoeMaskBits : r));
            atomic_or(present[p.el >> 5], 1u << (p.el & 31));
            if constexpr (kCpu) {
              if (p.pool && p.n_pool >= cpu.min_cold) {
                atomic_or(cmask[p.el], 1u << r);
                atomic_or(pooled[p.el >> 5], 1u << (p.el & 31));
              }
            }
          }
          sycl::group_barrier(it.get_group());
          uint32_t listed[kBitWords];
#pragma unroll
          for (int w = 0; w < kBitWords; ++w) listed[w] = present[w];
          if (i == 0) {
            rt->count = bits_total(listed);
            rt->shared_lo = card * T / cards;
            rt->shared_hi = (card + 1) * T / cards;
          }
          int n_cpu = 0;
          uint32_t pool_bits[kCpu ? kBitWords : 1] = {};  // bit e: expert e has pool rows
          if constexpr (kCpu) {
#pragma unroll
            for (int w = 0; w < kBitWords; ++w) pool_bits[w] = cpu_on ? pooled[w] : 0u;
            n_cpu = sycl::min(bits_total(pool_bits), kMoeCpuMax);  // <= rows x topk <= kMoeCpuMax (setup checks)
          }
          int hot_el[kRowsPerItem], hot_slot[kRowsPerItem];  // the list entries this item wrote that kept a blob (else -1)
#pragma unroll
          for (int j = 0; j < kRowsPerItem; ++j) hot_el[j] = -1, hot_slot[j] = 0;
#pragma unroll
          for (int j = 0; j < kRowsPerItem; ++j) {
            const RouteLane &p = pick[j];
            if (!p.in) continue;
            const int r = g + j * kSubGroups;
            const int slot = bits_below(listed, p.el);
            rt->row_slot[r][p.rank] = static_cast<int16_t>(slot);
            rt->weight[r][slot] = p.weight;
            RowMask<kMaskWords> routed;  // the expert's rows
#pragma unroll
            for (int w = 0; w < kMaskWords; ++w) routed.word[w] = mask[p.el * kMaskWords + w];
            if (r != first_row(routed)) continue;  // the expert's first row writes its list entry
            const uint32_t mk = routed.word[0];
            const uint8_t *b = p.blob;
            if constexpr (kCpu) {
              const uint32_t cm = cmask[p.el];  // the pool's rows of it
              const int cpu_index = cm != 0u ? bits_below(pool_bits, p.el) : kMoeCpuMax;  // among the pool's experts
              rt->join.at[slot] = static_cast<int16_t>(cpu_index < kMoeCpuMax ? cpu_index : -1);  // cpu_slot's reverse
              if (cpu_index < kMoeCpuMax) {
                rt->cpu_slot[cpu_index] = slot;
                rt->cpu_blob[cpu_index] = b;
                rt->cpu_mask[cpu_index] = cm;
                cpu.mail->mask[cpu_index] = cm;
                cpu.mail->blob[cpu_index] = reinterpret_cast<uint64_t>(b);
                if (cm == mk) b = nullptr;  // every row the pool's: the card skips it
              }
            }
            rt->expert[slot] = p.expert;
            rt->blob[slot] = b;
            rt->mask[slot] = mk;
            if (iq_hot && b != nullptr) {
              atomic_or(hotb[p.el >> 5], 1u << (p.el & 31));
              hot_el[j] = p.el, hot_slot[j] = slot;
            }
#pragma unroll
            for (int w = 1; w < kMaskWords; ++w) rt->mask_hi[w - 1][slot] = routed.word[w];
            if (hits) hits[p.expert] = p.hit + 1u;
            if constexpr (!kWide) {
#pragma unroll
              for (int rr = 0; rr < kM; ++rr)
                if (!((mk >> rr) & 1u)) rt->weight[rr][slot] = 0.f;
            }
          }
          if (iq_hot) {  // moe_iq's hot list: the slots that kept a blob, ascending (an entry's rank among them, as its slot's among the listed)
            sycl::group_barrier(it.get_group());
            uint32_t hot_bits[kBitWords];
#pragma unroll
            for (int w = 0; w < kBitWords; ++w) hot_bits[w] = hotb[w];
            if (i == 0) rt->hot_n = bits_total(hot_bits);
#pragma unroll
            for (int j = 0; j < kRowsPerItem; ++j)
              if (hot_el[j] >= 0) rt->hot[bits_below(hot_bits, hot_el[j])] = static_cast<int16_t>(hot_slot[j]);
          }
          n_cpu = sycl::min(n_cpu, kMoeCpuMax);
          if (cpu.mail && i == 0) {
            rt->cpu_n = n_cpu;
            // No request: still clear the list count, so a host reader of the mailbox (prefill_group) does not take an
            // earlier layer's list. Safe for the pool: it reads n only when it sees a new req, and serve() copies n,
            // mask and blob at its start (a late serve of a timed-out request then serves 0 experts).
            if (n_cpu == 0) cpu.mail->n = 0;
          }
          if (i == 0) {  // every route launch: the combine reads join.mail (null: no join in this step)
            rt->join.mail = join && n_cpu > 0 ? cpu.mail : nullptr;
            rt->join.y = cpu.y, rt->join.wait_cycles = cpu.wait_cycles;
          }
          if (kCpu && n_cpu > 0) {  // uniform: x's rows to the pool, then the request
            using v4 = sycl::vec<uint32_t, 4>;
            const int chunks = rows * (H / 8);  // 16-byte chunks of the bf16 rows
            const v4 *src = reinterpret_cast<const v4 *>(xin);
            v4 *dst = reinterpret_cast<v4 *>(cpu.x);
            for (int w = i; w < chunks; w += kItems) dst[w] = src[w];
            sycl::atomic_fence(sycl::memory_order::release, sycl::memory_scope::system);
            sycl::group_barrier(it.get_group());
            if (i == 0) {
              cpu.mail->n = n_cpu;
              cpu.mail->rows = rows;
              const uint32_t c = cpu.state[0] + 1u;
              cpu.state[0] = c;
              rt->cpu_req = c;
              sycl::atomic_fence(sycl::memory_order::release, sycl::memory_scope::system);
              sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::system, sycl::access::address_space::global_space>(cpu.mail->req)
                  .store(c);
            }
          }
        });
  });
}

// The shared expert's work-groups lead the gate_up / down grids. The shared slot computes every
// row (int8 chains of a k part, 1-4 blocks) and, dispatched last, was the launch's tail. Work-group slot g: 0 = the shared slot
// (`slots`), then the routed slots in list order.
inline int slot_of_group(int g, int slots) { return g == 0 ? slots : g - 1; }

// The routed experts' weights are read once per step, so their loads stream
// past L1 and do not allocate in L2 (L1 streaming + L2 uncached), which keeps the 24 MiB L2 for what a step reuses.
// The hints change no bits.
template <int N>
inline esimd::simd<uint8_t, N> wload(const uint8_t *p) SYCL_ESIMD_FUNCTION {
  constexpr auto kStream = esimd::properties{esimd::cache_hint_L1<esimd::cache_hint::streaming>, esimd::cache_hint_L2<esimd::cache_hint::uncached>,
                                             esimd::alignment<64>};
  return esimd::block_load<uint8_t, N>(p, kStream);
}
inline esimd::simd<uint8_t, kW4BlockBytes> wload_block(const uint8_t *p) SYCL_ESIMD_FUNCTION {  // w4:load_block, streamed
  esimd::simd<uint8_t, kW4BlockBytes> raw;
  raw.template select<512, 1>(0) = wload<512>(p);
  raw.template select<512, 1>(512) = wload<512>(p + 512);
  return raw;
}

// ---- launch 3: gate_up -> h ---------------------------------------------------------------------
// A8 (MoeShape:a8): the routed experts read x as int8 (sc.xq, one scale per (row, 128-group)
// in sc.xs) on s8 x s4 DPAS; the shared expert keeps bf16 x.
// `live` routed slots launched (rows x topk of the step: the route record never lists more) beside the shared
// slot's work-groups (the grid's first: slot_of_group); a 1-row step launched kM x topk slots, 3 of 4 of them
// work-groups that only read the count and returned. -1 = all.
// MC rows computed (1-2 for a 1-2-row step; h keeps the kM layout, rows >= MC not written), bf16 x only.
// The operands of one gate_up launch, shared by its work-group bodies.
struct GateUpArgs {
  int H, I, SI, slots, topk, tiles, tiles_i, HW, G, sgu_tiles;
  int SW, w0;  // MoeShape::shared_w(), shared_w0(): shared tile jt is tile jt - w0 of the weights
  float clamp;  // MoeShape::act_clamp (0 = off)
  const MoeRoute *rt;
  bf16 *h;
  MoeBlobLayout lay;
  const int8_t *sgu;
  const float *sgu_scale;
  const uint8_t *xq;
  const float *xs;
  const bf16 *x, *xr;
};

// One gate_up work-group (slot u, tile j): its k parts' sums for NB packed blocks of KR rows (the shape's every block, or
// one), then h for the stored rows. A slot with one block runs the NB = 1 body - its registers are the
// 8-row body's, where the four-block 32-row body spills at 128 GRF. The body is a function over an operand struct,
// not a lambda in the kernel. KR: the rows of one DPAS chain, kBlockRows or (one block, bf16 x) a smaller row tier.
template <int kM, int KS, bool A8, int MC, int NB, int KR, int kN>
inline void gate_up_group(const GateUpArgs &a, int lid, int u, int j, const uint8_t *blob, const RowPack<kN> &pk) SYCL_ESIMD_FUNCTION {
  constexpr int kHS = kHalvesOf<MC>, kR = KR, kAcc = kR * kW;
  static_assert(KR == kBlockRows<MC> || (NB == 1 && !A8), "gate_up: a row tier on the one-block bf16 body only");
  static_assert(NB == 1 || NB == kHS || (NB == 2 && kTwoBlockTier<MC>), "gate_up: one block, a body's every block, or the two-block tier");
  const int proj = lid / KS, part = lid % KS;
  const bool shared = u == a.slots;
  const uint32_t hm = pack_blocks<kR>(pk.n);
  const int s_lo = a.rt->shared_lo;
  esimd::simd<float, NB * kAcc> acc(0.f);  // [block][kR][16]
  int col = j * kW;  // h column of this tile (the shared slot's: from its card's first tile)
  if (!shared) {
    const uint8_t *codes = blob + a.lay.gu_codes;
    const sycl::half *scales = reinterpret_cast<const sycl::half *>(blob + a.lay.gu_scales);
    const int nt = proj * a.tiles_i + j;
    for (int g = part * a.G / KS; g < (part + 1) * a.G / KS; ++g) {
      const auto raw = wload_block(codes + (static_cast<size_t>(g) * 2 * a.tiles_i + nt) * kW4BlockBytes);
      const esimd::simd<float, kW> scale = esimd::block_load<sycl::half, kW>(scales + static_cast<size_t>(g) * 2 * a.I + nt * kW);
      if constexpr (A8) {
        const auto b4 = raw;  // stored as s4 operands
#pragma unroll
        for (int hh = 0; hh < NB; ++hh) {
          if (!((hm >> hh) & 1u)) continue;  // a block with no packed rows
          esimd::simd<uint8_t, kR * kGroup> ah;
#pragma unroll
          for (int r = 0; r < kR; ++r)
            ah.template select<kGroup, 1>(r * kGroup) = esimd::block_load<uint8_t, kGroup>(a.xq + static_cast<size_t>(pk.row[hh * kR + r]) * a.H + g * kGroup);
          esimd::simd<int32_t, kAcc> gs = w4a8::dot_s8<kR, 4>(b4, ah);
          esimd::simd<float, kAcc> gf;
#pragma unroll
          for (int r = 0; r < kR; ++r) gf.template select<kW, 1>(r * kW) = esimd::simd<float, kW>(gs.template select<kW, 1>(r * kW)) * a.xs[pk.row[hh * kR + r] * a.G + g];
          esimd::simd<float, kAcc> ab = acc.template select<kAcc, 1>(hh * kAcc);
          w4::apply_scale<kR>(ab, gf, scale);
          acc.template select<kAcc, 1>(hh * kAcc) = ab;
        }
      } else if constexpr (NB == 1) {
        w4::apply_scale<kR>(acc, w4::s4_group_dot<kR>(raw, a_group<kR>(a.xr, a.H, g * kGroup, pk)), scale);  // routed: the rotated x under MoeShape:rot
      } else {  // Each call's B once for every block (two 64-k passes: fewer live registers)
        esimd::simd<float, NB * kAcc> gsum(0.f);
#pragma unroll
        for (int kk = 0; kk < 2; ++kk) dot_calls<kR, NB, 4>(gsum, s4_calls<4>(raw, kk * 4), a.xr, a.H, g * kGroup + kk * 4 * kKCall, hm, pk);
#pragma unroll
        for (int hh = 0; hh < NB; ++hh) {
          if (!((hm >> hh) & 1u)) continue;
          esimd::simd<float, kAcc> ab = acc.template select<kAcc, 1>(hh * kAcc);
          w4::apply_scale<kR>(ab, gsum.template select<kAcc, 1>(hh * kAcc), scale);
          acc.template select<kAcc, 1>(hh * kAcc) = ab;
        }
      }
    }
  } else if constexpr (KR == kBlockRows<MC>) {  // the shared slot (every row: never a row tier)
    const int jt = s_lo + j, nt = proj * (a.SW / kW) + jt - a.w0, calls = a.H / kKCall;
#pragma unroll
    for (int hh = 0; hh < NB; ++hh)
      acc.template select<kAcc, 1>(hh * kAcc) =
          i8_dot<kR>(a.sgu, a.sgu_tiles, nt, a.x + static_cast<size_t>(block_row0<MC>(pk, hh)) * a.H, a.H, part * calls / KS, (part + 1) * calls / KS);
    col = jt * kW;
    if (KS == 1) {
      const esimd::simd<float, kW> sc16 = esimd::block_load<float, kW>(a.sgu_scale + nt * kW);
#pragma unroll
      for (int r = 0; r < NB * kR; ++r) acc.template select<kW, 1>(r * kW) *= sc16;
    }
  }
#pragma unroll
  for (int hh = 0; hh < NB; ++hh) {
    if (!((hm >> hh) & 1u)) continue;
    esimd::slm_block_store<float, kAcc>(static_cast<uint32_t>((lid * NB + hh) * kAcc * sizeof(float)), acc.template select<kAcc, 1>(hh * kAcc));
  }
  esimd::barrier();
  if (lid != 0) return;
#pragma unroll
  for (int hh = 0; hh < NB; ++hh) {
    if (!((hm >> hh) & 1u)) continue;
    esimd::simd<float, kAcc> gs(0.f), us(0.f);
#pragma unroll
    for (int p = 0; p < KS; ++p) {
      gs += esimd::slm_block_load<float, kAcc>(static_cast<uint32_t>((p * NB + hh) * kAcc * sizeof(float)));
      us += esimd::slm_block_load<float, kAcc>(static_cast<uint32_t>(((KS + p) * NB + hh) * kAcc * sizeof(float)));
    }
    if (shared && KS > 1) {
      const int jt = s_lo + j - a.w0;
      const esimd::simd<float, kW> sg16 = esimd::block_load<float, kW>(a.sgu_scale + jt * kW);
      const esimd::simd<float, kW> su16 = esimd::block_load<float, kW>(a.sgu_scale + (a.SW / kW + jt) * kW);
#pragma unroll
      for (int r = 0; r < kR; ++r) {
        gs.template select<kW, 1>(r * kW) *= sg16;
        us.template select<kW, 1>(r * kW) *= su16;
      }
    }
    esimd::simd<float, kAcc> gb = esimd::simd<bf16, kAcc>(gs);
    esimd::simd<float, kAcc> ub = esimd::simd<bf16, kAcc>(us);
    act_clamp<kAcc>(gb, ub, a.clamp);  // routed and shared alike
    esimd::simd<bf16, kAcc> hv = gb * sigmoid_v<kAcc>(gb) * ub;
    bf16 *hp = a.h + static_cast<size_t>(entry_base<kM>(u)) * a.HW + col;
#pragma unroll
    for (int r = 0; r < kR; ++r) {
      if (hh * kR + r >= pk.n) continue;  // A block's tail (a repeated row) is not stored
      const esimd::simd<bf16, kW> row = hv.template select<kW, 1>(r * kW);
      row.copy_to(hp + static_cast<size_t>(row_entry<kM>(a.rt, u, pk.row[hh * kR + r], a.slots, a.topk)) * a.HW);
    }
  }
}

// The slots a gate_up / down launch covers. A step's unique experts are far fewer than its rows x topk on the 64-row
// shape (the probe's 16 x 4 routes: 253 of the 512 listed slots a layer), and every launched slot past the route's count
// is work-groups that only read the count and return (~42,000 threads a layer at 64 rows). So on that shape the main
// launches cover at most kSlotsPerRow slots a row of the step; the slots past that cap (a step whose rows route to
// unusually many experts) run in an overflow launch whose kOverflowRows work-group rows loop over them. Which launch
// computes a slot does not change its sums: the same bits. On the 32-row shape the cap read no faster (8 x 4 steps).
inline constexpr int kSlotsPerRow = 6;  // the 16 x 4 routes: 3.95 a row on average, 5.2 at the most (335 slots)
inline constexpr int kOverflowRows = 16;
struct SlotSplit {
  int main = 0;           // routed slots [0, main) in the main launches, beside the shared slot
  bool overflow = false;  // routed slots [main, count) in the overflow launches
};
inline SlotSplit split_slots(int live, int rows) {
  const int cap = std::min(live, kSlotsPerRow * rows);
  return {cap, cap < live};
}

// Row tiers: a routed slot of c <= 8 rows (one block) computes on the DPAS repeat count of its tier - 1, 2, 4 or 8 rows -
// not always 8: fewer x / h row loads (a 1-row slot loaded its one row eight times), a smaller SLM part sum and
// epilogue. A row's sums do not depend on the other rows of its DPAS call, so every row keeps its bits. On the 16 x 4
// routes 42 % of the slots have one row and 24 % two. bf16 operands only: the s8 x s4 DPAS changed bits at repeat
// counts 1-3. body: a generic lambda called as body.template operator()<rows of the tier>().
inline constexpr int kRowTierMax = 8;
template <typename Body>
inline void by_row_tier(int c, Body &&body) SYCL_ESIMD_FUNCTION {
  if (c <= 1) body.template operator()<1>();
  else if (c <= 2) body.template operator()<2>();
  else if (c <= 4) body.template operator()<4>();
  else body.template operator()<kRowTierMax>();
}

// OV: the overflow launch (split_slots): no shared slot; its kOverflowRows work-group rows loop over the routed slots
// [first, count). Otherwise the main launch: `live` routed slots and the shared one, a work-group row each.
template <int kM, int KS, bool A8, int MC = kM, bool OV = false>
sycl::event gate_up(sycl::queue &q, const MoeShape &s, const bf16 *x_in, const bf16 *xr_in, const MoeWeights &w, const MoeScratch &sc, int live = -1,
                    int first = 0) {
  static_assert(!A8 || MC == kM, "gate_up: fewer computed rows on the bf16 path only");
  // The 16-row shape = two 8-row halves in each item (kHS): one weight block load, the 8-row body's DPAS
  // chain per half on its rows (same bits per row). The halves ran as two work-groups before, which read every tile
  // twice. The 32-row shape = four blocks alike, packed rows.
  constexpr int kHS = kHalvesOf<MC>, kR = kBlockRows<MC>, kWin = kWindowsOf<MC>;
  constexpr int kWords = kMaskWordsOf<MC>;
  constexpr int kAcc = kR * kW;
  constexpr bool kRowTiers = kR == kRowTierMax && !A8;
  GateUpArgs a{};
  a.H = s.hidden, a.I = s.inter_local(), a.SI = s.shared_inter, a.slots = kM * s.topk, a.topk = s.topk;
  a.clamp = s.act_clamp;
  // A card's shared tiles come from the route record: a fixed 1/cards.
  const int tps_max = a.SI / kW / s.cards;
  a.tiles_i = a.I / kW, a.tiles = std::max(a.tiles_i, tps_max);
  a.SW = s.shared_w(), a.w0 = s.shared_w0();
  a.HW = std::max(s.inter, a.SI), a.G = a.H / kGroup, a.sgu_tiles = 2 * a.SW / kW;
  a.rt = sc.route, a.h = sc.h, a.lay = w.blob;
  a.sgu = static_cast<const int8_t *>(w.shared_gu.w), a.sgu_scale = w.shared_gu.scale;
  a.xq = reinterpret_cast<const uint8_t *>(sc.xq), a.xs = sc.xs, a.x = x_in, a.xr = xr_in;
  const int nl = live < 0 || live > a.slots ? a.slots : live, tiles = a.tiles;
  const size_t slot_rows = OV ? static_cast<size_t>(kOverflowRows) : static_cast<size_t>(nl + 1);
  return q.parallel_for<MoeGateUpK<kM, KS, A8, MC, OV>>(
      sycl::nd_range<2>({slot_rows, static_cast<size_t>(tiles) * 2 * KS}, {1, static_cast<size_t>(2 * KS)}), [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
        esimd::slm_init<2 * KS * kHS * kAcc * sizeof(float)>();
        // a grid of (slot, tile): the ids come from the launch, not from a division by the tile count in every item
        const int j = static_cast<int>(it.get_group(1));
        const int lid = static_cast<int>(it.get_local_id(1));
        const MoeRoute *rt = a.rt;
        // Slot u's work-group body. Every exit is uniform per work-group (the overflow loop's barriers rely on it).
        auto slot = [&](int u, int count) SYCL_ESIMD_FUNCTION {
          const bool shared = u == a.slots;
          // the shared columns, the blob pointer and the row mask are independent loads (one latency, not a chain).
          const int s_n = rt->shared_hi - rt->shared_lo;
          const uint8_t *blob = rt->blob[u < a.slots ? u : 0];
          const uint32_t mask_lo = rt->mask[u < a.slots ? u : 0];
          // A null blob = the host pool's expert (MoeCpuLink)
          if (shared ? j >= s_n : (u >= count || j >= a.tiles_i || !blob)) return;
          const RowMask<kWords> mask = slot_mask<kWords>(rt, u < a.slots ? u : 0, mask_lo);  // the wider shapes: rows 32 and up too
          auto pack = [&]<int kN>() SYCL_ESIMD_FUNCTION { return pack_rows<kN>(mask); };  // the slot's first kN rows
          // The body by the slot's row count (uniform per work-group); each packs only the entries it uses.
          // A routed slot with one block packs only that block's (tier's) entries. Every work-group of a
          // 32-row step used to build the 32-entry pack (a serial bit scan per item) to use 8 of them.
          const int c = shared ? MC : row_count(mask);
          if (!shared && c <= kR) {
            if constexpr (kRowTiers) {
              by_row_tier(c, [&]<int KR>() SYCL_ESIMD_FUNCTION { gate_up_group<kM, KS, A8, MC, 1, KR>(a, lid, u, j, blob, pack.template operator()<KR>()); });
            } else {
              gate_up_group<kM, KS, A8, MC, 1, kR>(a, lid, u, j, blob, pack.template operator()<kR>());
            }
            return;
          }
          if constexpr (kTwoBlockTier<MC>) {
            if (!shared && c <= 2 * kR) {
              gate_up_group<kM, KS, A8, MC, 2, kR>(a, lid, u, j, blob, pack.template operator()<2 * kR>());
              return;
            }
          }
          if constexpr (kWin > 1) {  // the wider shapes: the four-block body, once per 32-row window of the slot's rows
            if (!shared && c <= kHS * kR) {  // one window, outside the loop
              gate_up_group<kM, KS, A8, MC, kHS, kR>(a, lid, u, j, blob, pack.template operator()<kHS * kR>());
              return;
            }
            for (int w = 0; w * kHS * kR < c; ++w) {
              if (w > 0) esimd::barrier();  // item 0 has read the last window's sums: its SLM slots are free again
              const RowPack<kHS * kR> pk = shared ? row_run<kHS * kR>(w * kHS * kR) : pack_window<kHS * kR>(pack.template operator()<MC>(), w);
              gate_up_group<kM, KS, A8, MC, kHS, kR>(a, lid, u, j, blob, pk);
            }
          } else {
            const RowPack<kHS * kR> pk = shared ? all_rows<kHS * kR>() : pack.template operator()<kHS * kR>();
            if constexpr (kHS == 1) gate_up_group<kM, KS, A8, MC, 1, kR>(a, lid, u, j, blob, pk);
            else gate_up_group<kM, KS, A8, MC, kHS, kR>(a, lid, u, j, blob, pk);
          }
        };
        const int count = rt->count;
        if constexpr (OV) {
          for (int u = first + static_cast<int>(it.get_group(0)); u < count; u += kOverflowRows) {
            if (u >= first + kOverflowRows) esimd::barrier();  // item 0 has read the last slot's sums: SLM is free again
            slot(u, count);
          }
        } else {
          slot(slot_of_group(static_cast<int>(it.get_group(0)), a.slots), count);
        }
      });
}

// Gate_up on W4A8 with h's rotate + quantise in its epilogue. A work-group covers
// one 64-column group (4 tiles x gate|up x KS parts), so after the parts are summed the group's h is whole
// in SLM and kM items rotate (under rot) + quantise its rows straight into sc.hq / sc.hs (rot_quant.hpp:
// the bits of the separate launch). The routed slots write no bf16 h; the shared slot's tiles run exactly
// as in gate_up (bf16 h, its own scales). Per tile the sums are formed as in gate_up: the same bits.
template <int M, int KS, int MC>
class MoeGateUp8GK;
// MC: rows computed (1 for a 1-row step; the buffers keep the kM layout, rows >= MC untouched)
template <int kM, int KS, int MC = kM>
sycl::event gate_up8g(sycl::queue &q, const MoeShape &s, const bf16 *x_in, const MoeWeights &w, const MoeScratch &sc) {
  constexpr int kHS = kHalvesOf<MC>, kR = MC / kHS;  // 16 rows = two 8-row halves per item (gate_up); 32: four
  constexpr int kAcc = kR * kW, kT = kHalf / kW, kItems = kT * 2 * KS;  // 4 tiles per 64-group
  const int H = s.hidden, I = s.inter_local(), SI = s.shared_inter, slots = kM * s.topk;
  const int tps_max = SI / kW / s.cards;
  const int tiles_i = I / kW, tiles = std::max(tiles_i, tps_max), groups = (tiles + kT - 1) / kT;
  const int SW = s.shared_w(), w0 = s.shared_w0();  // shared tile jt is tile jt - w0 of the weights
  const int HW = std::max(s.inter, SI), G = H / kGroup, sgu_tiles = 2 * SW / kW, NH = I / kHalf;
  const MoeRoute *rt = sc.route;
  bf16 *hbuf = sc.h;
  int8_t *hq = sc.hq;
  float *hs = sc.hs;
  const bool rot = s.rot;
  const float clamp = s.act_clamp;
  const MoeBlobLayout lay = w.blob;
  const int8_t *sgu = static_cast<const int8_t *>(w.shared_gu.w);
  const float *sgu_scale = w.shared_gu.scale;
  const uint8_t *xq = reinterpret_cast<const uint8_t *>(sc.xq);
  const float *xs = sc.xs;
  return q.parallel_for<MoeGateUp8GK<kM, KS, MC>>(
      sycl::nd_range<1>(static_cast<size_t>(slots + 1) * groups * kItems, kItems), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
        constexpr uint32_t kHvAt = kItems * kHS * kAcc * sizeof(float);  // the group's h: [kT][kHS][kR][16] floats
        esimd::slm_init<kHvAt + kT * kHS * kAcc * sizeof(float)>();
        const int grp = static_cast<int>(it.get_group(0)), u = slot_of_group(grp / groups, slots), jg = grp % groups;
        const bf16 *x = x_in;
        const int lid = static_cast<int>(it.get_local_id(0)), tt = lid / (2 * KS), rem = lid % (2 * KS), proj = rem / KS, part = rem % KS;
        const int j = jg * kT + tt;
        const bool shared = u == slots;
        const int count = rt->count, s_lo = rt->shared_lo, s_hi = rt->shared_hi;
        const uint8_t *blob = rt->blob[u < slots ? u : 0];
        const RowPack<kHS * kR> pk = shared ? all_rows<kHS * kR>() : pack_rows<kHS * kR>(rt->mask[u < slots ? u : 0]);
        const uint32_t hm = pack_blocks<kR>(pk.n);  // The packed blocks to compute
        if (shared ? jg * kT >= s_hi - s_lo : (u >= count || jg * kT >= tiles_i || !blob)) return;  // uniform per work-group
        const bool active = shared ? j < s_hi - s_lo : j < tiles_i;  // the routed groups are always whole (I % 64 == 0)
        esimd::simd<float, kHS * kAcc> acc(0.f);  // [half][kR][16]
        if (active) {
          if (!shared) {
            const uint8_t *codes = blob + lay.gu_codes;
            const sycl::half *scales = reinterpret_cast<const sycl::half *>(blob + lay.gu_scales);
            const int nt = proj * tiles_i + j;
            for (int g = part * G / KS; g < (part + 1) * G / KS; ++g) {
              const auto raw = w4::load_block(codes + (static_cast<size_t>(g) * 2 * tiles_i + nt) * kW4BlockBytes);
              const esimd::simd<float, kW> scale = esimd::block_load<sycl::half, kW>(scales + static_cast<size_t>(g) * 2 * I + nt * kW);
              const auto b4 = raw;  // stored as s4 operands
#pragma unroll
              for (int hh = 0; hh < kHS; ++hh) {
                if (!((hm >> hh) & 1u)) continue;
                esimd::simd<uint8_t, kR * kGroup> ah;
#pragma unroll
                for (int r = 0; r < kR; ++r)
                  ah.template select<kGroup, 1>(r * kGroup) = esimd::block_load<uint8_t, kGroup>(xq + static_cast<size_t>(pk.row[hh * kR + r]) * H + g * kGroup);
                esimd::simd<int32_t, kAcc> gs = w4a8::dot_s8<kR, 4>(b4, ah);
                esimd::simd<float, kAcc> gf;
#pragma unroll
                for (int r = 0; r < kR; ++r) gf.template select<kW, 1>(r * kW) = esimd::simd<float, kW>(gs.template select<kW, 1>(r * kW)) * xs[pk.row[hh * kR + r] * G + g];
                esimd::simd<float, kAcc> a = acc.template select<kAcc, 1>(hh * kAcc);
                w4::apply_scale<kR>(a, gf, scale);
                acc.template select<kAcc, 1>(hh * kAcc) = a;
              }
            }
          } else {
            const int jt = s_lo + j - w0, nt = proj * (SW / kW) + jt, calls = H / kKCall;
#pragma unroll
            for (int hh = 0; hh < kHS; ++hh)
              acc.template select<kAcc, 1>(hh * kAcc) = i8_dot<kR>(sgu, sgu_tiles, nt, x + static_cast<size_t>(hh * kR) * H, H, part * calls / KS, (part + 1) * calls / KS);
            if (KS == 1) {
              const esimd::simd<float, kW> sc16 = esimd::block_load<float, kW>(sgu_scale + nt * kW);
#pragma unroll
              for (int r = 0; r < kHS * kR; ++r) acc.template select<kW, 1>(r * kW) *= sc16;
            }
          }
        }
#pragma unroll
        for (int hh = 0; hh < kHS; ++hh) {
          if (!((hm >> hh) & 1u)) continue;
          esimd::slm_block_store<float, kAcc>(static_cast<uint32_t>((lid * kHS + hh) * kAcc * sizeof(float)), acc.template select<kAcc, 1>(hh * kAcc));
        }
        esimd::barrier();
        if (rem == 0 && active) {  // one item per tile: gate_up's epilogue
#pragma unroll
          for (int hh = 0; hh < kHS; ++hh) {
            if (!((hm >> hh) & 1u)) continue;
            esimd::simd<float, kAcc> gs(0.f), us(0.f);
#pragma unroll
            for (int p = 0; p < KS; ++p) {
              gs += esimd::slm_block_load<float, kAcc>(static_cast<uint32_t>(((tt * 2 * KS + p) * kHS + hh) * kAcc * sizeof(float)));
              us += esimd::slm_block_load<float, kAcc>(static_cast<uint32_t>(((tt * 2 * KS + KS + p) * kHS + hh) * kAcc * sizeof(float)));
            }
            if (shared && KS > 1) {
              const int jt = s_lo + j - w0;
              const esimd::simd<float, kW> sg16 = esimd::block_load<float, kW>(sgu_scale + jt * kW);
              const esimd::simd<float, kW> su16 = esimd::block_load<float, kW>(sgu_scale + (SW / kW + jt) * kW);
#pragma unroll
              for (int r = 0; r < kR; ++r) {
                gs.template select<kW, 1>(r * kW) *= sg16;
                us.template select<kW, 1>(r * kW) *= su16;
              }
            }
            esimd::simd<float, kAcc> gb = esimd::simd<bf16, kAcc>(gs);
            esimd::simd<float, kAcc> ub = esimd::simd<bf16, kAcc>(us);
            act_clamp<kAcc>(gb, ub, clamp);
            esimd::simd<bf16, kAcc> hv = gb * sigmoid_v<kAcc>(gb) * ub;
            if (shared) {
              bf16 *hp = hbuf + (static_cast<size_t>(u) * kM + hh * kR) * HW + (s_lo + j) * kW;
#pragma unroll
              for (int r = 0; r < kR; ++r) {
                const esimd::simd<bf16, kW> row = hv.template select<kW, 1>(r * kW);
                row.copy_to(hp + static_cast<size_t>(r) * HW);
              }
            } else {
              esimd::slm_block_store<float, kAcc>(kHvAt + static_cast<uint32_t>((tt * kHS + hh) * kAcc * sizeof(float)), esimd::simd<float, kAcc>(hv));
            }
          }
        }
        if (shared) return;  // uniform per work-group
        esimd::barrier();
#pragma unroll
        for (int r = 0; r < MC; ++r) {  // one item per stored pack entry: the group's 64 h values of its row
          if (r % kItems != lid || r >= pk.n) continue;
          const int hh = r / kR, rr = r % kR;
          esimd::simd<float, kHalf> v;
#pragma unroll
          for (int t4 = 0; t4 < kT; ++t4)
            v.template select<kW, 1>(t4 * kW) = esimd::slm_block_load<float, kW>(kHvAt + static_cast<uint32_t>(((t4 * kHS + hh) * kAcc + rr * kW) * sizeof(float)));
          if (rot) rot_block<kHalf>(v);
          float sv;
          const esimd::simd<int8_t, kHalf> qb = quant_block<kHalf>(v, sv);
          const size_t row = static_cast<size_t>(u) * kM + pk.row[r];
          esimd::block_store<int8_t, kHalf>(hq + row * HW + jg * kHalf, qb);
          hs[row * NH + jg] = sv;
        }
      });
}

// ---- launch 4: down -> partial ------------------------------------------------------------------
// A8: the routed slots' h as int8 (sc.hq, laid out as h; one scale per (slot row, 64-k half)
// in sc.hs); tp only (checked by moe_decode). The shared slot keeps its bf16 h.
// PK: the tp blob's down piece (kHalf; kQuarter at TP4's 160 columns per card, moe_tp_piece). A8 runs on halves only.
// TW: output tiles per item of a routed slot with one packed block. TW = 2 (tp pieces, one k part):
// the work-group of an even tile computes its tile and the next one, the odd tile's work-group returns at once. A
// quarter piece is 256 bytes and a tile's five pieces lie 40 KB apart, so an item per tile streamed five 256-byte
// loads; two tiles' pieces are adjacent, so the pair reads 512 bytes per load and the slot's h rows once for both.
// Each tile's sums are formed exactly as before (the same pieces in the same order): the same bits. Micro on recorded
// routes (down per layer, us): 8 / 16 / 32 rows 29.95 / 49.13 / 85.67 -> 28.62 / 44.42 / 76.76; 1 row 5.73 -> 6.04
// so the caller picks it by the step's rows (kDownPairMinRows). Four tiles per item: 32 rows 75.7, 16 rows 45.6, 1 row
// 9.5: no better than two. With tile pairs an item's work-group is 16 items (16 tiles): ~260 empty slots a layer at 64
// rows were 41,600 one-item work-groups (micro: -2.3..-3.8 us a layer with 16-item groups); each item's tile is its own.
// OV: the overflow launch (gate_up).
template <int kM, int KS, bool A8, bool FH = false, int MC = kM, int PK = kHalf, int TW = 1, bool OV = false>
sycl::event down(sycl::queue &q, const MoeShape &s, const MoeWeights &w, const MoeScratch &sc, int live = -1, int first = 0) {  // live, first: as gate_up
  static_assert(PK == kHalf || !A8, "W4A8 down runs on 64-k half blocks");
  static_assert(TW == 1 || (TW == 2 && !A8 && KS == 1), "tile pairs: bf16 h, one k part");
  if (TW > 1 && (!s.tp || (s.hidden / kW) % 16 != 0))
    throw std::invalid_argument("moe down: tile pairs need the tp piece layout and a tile count that 16-tile work-groups divide");
  constexpr int kHS = kHalvesOf<MC>, kR = kBlockRows<MC>, kWin = kWindowsOf<MC>;  // 16 rows = two 8-row halves per item (gate_up); 32: four
  constexpr int kWords = kMaskWordsOf<MC>;
  constexpr int kAcc = kR * kW;
  const int H = s.hidden, I = s.inter_local(), SI = s.shared_inter, slots = kM * s.topk, topk = s.topk;
  const int tiles = H / kW, HW = std::max(s.inter, SI), G = I / kGroup, NH = I / kHalf;
  static_assert(!A8 || !kRankedScratch<kM>, "W4A8 down reads the [slot][row] h");
  const int w0 = s.shared_w0();  // the shared weights' first 16-column call
  const bool tp = s.tp;
  const int hg0 = s.card * NH;  // tp: this card's first global half block (A8)
  const int NP = I / PK, PG = kGroup / PK, pg0 = s.card * NP;  // tp: pieces per card, per 128-k group, this card's first
  const MoeRoute *rt = sc.route;
  const bf16 *hbuf = sc.h;
  float *part = sc.partial;
  const MoeBlobLayout lay = w.blob;
  const int8_t *sdn = static_cast<const int8_t *>(w.shared_down.w);
  const float *sdn_scale = w.shared_down.scale;
  const bool round_y = s.down_bf16;
  const uint8_t *hq = reinterpret_cast<const uint8_t *>(sc.hq);
  const float *hs = sc.hs;
  const bool rot = s.rot;
  const int nl = live < 0 || live > slots ? slots : live;
  constexpr int kGroupTiles = TW > 1 ? 16 : 1;  // tiles (items) per work-group; with k parts (KS > 1) an item per part
  static_assert(kGroupTiles == 1 || KS == 1, "down: tile work-groups with one k part only");
  const size_t slot_rows = OV ? static_cast<size_t>(kOverflowRows) : static_cast<size_t>(nl + 1);
  return q.parallel_for<MoeDownK<kM, KS, A8, FH, MC, PK, TW, OV>>(
      sycl::nd_range<2>({slot_rows, static_cast<size_t>(tiles) * KS}, {1, static_cast<size_t>(kGroupTiles > 1 ? kGroupTiles : KS)}),
      [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
        if constexpr (KS > 1) esimd::slm_init<KS * kHS * kAcc * sizeof(float)>();
        // a grid of (slot, tile): the ids come from the launch, not from a division by the tile count in every item
        const int t = kGroupTiles > 1 ? static_cast<int>(it.get_group(1)) * kGroupTiles + static_cast<int>(it.get_local_id(1)) : static_cast<int>(it.get_group(1));
        const int pt = kGroupTiles > 1 ? 0 : static_cast<int>(it.get_local_id(1));
        const int count = rt->count;
        // Slot u's item body (with k parts: every exit uniform per work-group, as its barrier needs)
        auto slot = [&](int u) SYCL_ESIMD_FUNCTION {
        const bool shared = u == slots;
        const uint8_t *blob = rt->blob[u < slots ? u : 0];
        const RowMask<kWords> mask = slot_mask<kWords>(rt, u < slots ? u : 0, rt->mask[u < slots ? u : 0]);  // the wider shapes: rows 32 and up too
        auto pack = [&]<int kN>() SYCL_ESIMD_FUNCTION { return pack_rows<kN>(mask); };  // the slot's first kN rows
        const int c = shared ? MC : row_count(mask);  // the slot's rows
        const bool one_block = !shared && c <= kR;  // uniform per work-group
        if constexpr (TW > 1) {  // a one-block routed slot's odd tile belongs to its even neighbour's work-group (below)
          if (one_block && t % TW != 0) return;
        }
        if (!shared && (u >= count || !blob)) return;  // Null = the host pool's expert
        if constexpr (TW > 1) {
          if (one_block) {  // a routed slot with one block, at its pair's first tile; KR rows: its row tier
            auto pair = [&]<int KR>() SYCL_ESIMD_FUNCTION {
              constexpr int kAccR = KR * kW;
              const RowPack<KR> pk = entries_of<kM>(pack.template operator()<KR>(), rt, u, slots, topk);  // h / partial entries
              constexpr int kPB = kPieceBytes<PK>;
              const bf16 *hp = hbuf + static_cast<size_t>(entry_base<kM>(u)) * HW;
              const uint8_t *codes = blob + lay.dn_codes;
              const sycl::half *scales = reinterpret_cast<const sycl::half *>(blob + lay.dn_scales);
              esimd::simd<float, TW * kAccR> acc(0.f);  // [tile][KR][16]
              for (int g = 0; g < NP; ++g) {
                esimd::simd<uint8_t, TW * kPB> raw = wload<TW * kPB>(codes + (static_cast<size_t>(g) * tiles + t) * kPB);
                const int row = (pg0 + g) / PG - pg0 / PG;  // the piece's 128-k group, from this card's first
                esimd::simd<float, TW * kW> scale = esimd::block_load<sycl::half, TW * kW>(scales + static_cast<size_t>(row) * H + t * kW);
                const esimd::simd<bf16, KR * PK> a = a_piece<KR, PK>(hp, HW, g * PK, pk);
#pragma unroll
                for (int tt = 0; tt < TW; ++tt) {
                  esimd::simd<float, kAccR> at = acc.template select<kAccR, 1>(tt * kAccR);
                  const esimd::simd<uint8_t, kPB> piece = raw.template select<kPB, 1>(tt * kPB);
                  const esimd::simd<float, kW> piece_scale = scale.template select<kW, 1>(tt * kW);
                  w4::apply_scale<KR>(at, piece_dot<KR, PK>(piece, a), piece_scale);
                  acc.template select<kAccR, 1>(tt * kAccR) = at;
                }
              }
              if (round_y) acc = esimd::simd<bf16, TW * kAccR>(acc);  // y_e in bf16 (MoeShape:down_bf16)
#pragma unroll
              for (int tt = 0; tt < TW; ++tt) {
                float *pp = part + static_cast<size_t>(entry_base<kM>(u)) * H + (t + tt) * kW;
#pragma unroll
                for (int r = 0; r < KR; ++r) {
                  if (r >= pk.n) continue;  // the stored pack entries only
                  const esimd::simd<float, kW> out = acc.template select<kW, 1>((tt * KR + r) * kW);
                  out.copy_to(pp + static_cast<size_t>(pk.row[r]) * H);
                }
              }
            };
            if constexpr (kR == kRowTierMax) by_row_tier(c, pair);
            else pair.template operator()<kR>();
            return;
          }
        }
        // The group's body for NB computed blocks (as gate_up_group: the shape's every block, or one). A lambda in the
        // kernel: as a function over an operand struct (gate_up's form) the 1-item down groups ran +0.4 us each (micro).
        auto group = [&]<int NB, int kN>(const RowPack<kN> &pk) SYCL_ESIMD_FUNCTION {
        const uint32_t hm = pack_blocks<kR>(pk.n);  // The packed blocks to compute
        const RowPack<kN> ek = entries_of<kM>(pk, rt, u, slots, topk);  // pk's rows as row entries (ranked: the rows' entries)
        const bf16 *hp = hbuf + static_cast<size_t>(entry_base<kM>(u)) * HW;
        esimd::simd<float, NB * kAcc> acc(0.f);  // [half][kR][16]
        if (!shared) {
          const uint8_t *codes = blob + lay.dn_codes;
          const sycl::half *scales = reinterpret_cast<const sycl::half *>(blob + lay.dn_scales);
          if constexpr (A8) {  // tp: 64-k half blocks, h as int8 per (slot row, half)
            const uint8_t *hqp = hq + static_cast<size_t>(u) * kM * HW;
            const float *hsp = hs + static_cast<size_t>(u) * kM * NH;
            for (int g = pt * NH / KS; g < (pt + 1) * NH / KS; ++g) {
              const esimd::simd<uint8_t, kHalfBytes> raw = esimd::block_load<uint8_t, kHalfBytes>(codes + (static_cast<size_t>(g) * tiles + t) * kHalfBytes);
              const int row = (hg0 + g) / 2 - hg0 / 2;
              const esimd::simd<float, kW> scale = esimd::block_load<sycl::half, kW>(scales + static_cast<size_t>(row) * H + t * kW);
              const auto b2 = w4a8::to_s4<2>(raw);
#pragma unroll
              for (int hh = 0; hh < NB; ++hh) {
                if (!((hm >> hh) & 1u)) continue;
                esimd::simd<uint8_t, kR * kHalf> ah;
                esimd::simd<float, kR> sa;
                if constexpr (FH) {  // h's rotate + quantise here, on the bf16 h (rot_quant.hpp: the launch's bits)
#pragma unroll
                  for (int r = 0; r < kR; ++r) {
                    esimd::simd<float, kHalf> v = esimd::block_load<bf16, kHalf>(hp + static_cast<size_t>(pk.row[hh * kR + r]) * HW + g * kHalf);
                    if (rot) rot_block<kHalf>(v);
                    float sv;
                    esimd::simd<int8_t, kHalf> qb = quant_block<kHalf>(v, sv);
                    ah.template select<kHalf, 1>(r * kHalf) = qb.template bit_cast_view<uint8_t>();
                    sa[r] = sv;
                  }
                } else {
#pragma unroll
                  for (int r = 0; r < kR; ++r) {
                    ah.template select<kHalf, 1>(r * kHalf) = esimd::block_load<uint8_t, kHalf>(hqp + static_cast<size_t>(pk.row[hh * kR + r]) * HW + g * kHalf);
                    sa[r] = hsp[pk.row[hh * kR + r] * NH + g];
                  }
                }
                esimd::simd<int32_t, kAcc> gs = w4a8::dot_s8<kR, 2>(b2, ah);
                esimd::simd<float, kAcc> gf;
#pragma unroll
                for (int r = 0; r < kR; ++r) gf.template select<kW, 1>(r * kW) = esimd::simd<float, kW>(gs.template select<kW, 1>(r * kW)) * static_cast<float>(sa[r]);
                esimd::simd<float, kAcc> a = acc.template select<kAcc, 1>(hh * kAcc);
                w4::apply_scale<kR>(a, gf, scale);
                acc.template select<kAcc, 1>(hh * kAcc) = a;
              }
            }
          } else if (tp) {  // PK-k pieces (moe_tp_layout), each with its group's scale row
            constexpr int kPB = kPieceBytes<PK>;
            for (int g = pt * NP / KS; g < (pt + 1) * NP / KS; ++g) {
              const esimd::simd<uint8_t, kPB> raw = wload<kPB>(codes + (static_cast<size_t>(g) * tiles + t) * kPB);
              const int row = (pg0 + g) / PG - pg0 / PG;  // the piece's 128-k group, from this card's first
              const esimd::simd<float, kW> scale = esimd::block_load<sycl::half, kW>(scales + static_cast<size_t>(row) * H + t * kW);
              if constexpr (NB == 1) {
                w4::apply_scale<kR>(acc, piece_dot<kR, PK>(raw, a_piece<kR, PK>(hp, HW, g * PK, ek)), scale);
              } else {  // Each call's B once for every block
                esimd::simd<float, NB * kAcc> gsum(0.f);
                dot_calls<kR, NB, PK / kKCall>(gsum, b_calls<PK / kKCall>(raw, 0), hp, HW, g * PK, hm, ek);
#pragma unroll
                for (int hh = 0; hh < NB; ++hh) {
                  if (!((hm >> hh) & 1u)) continue;
                  esimd::simd<float, kAcc> a = acc.template select<kAcc, 1>(hh * kAcc);
                  w4::apply_scale<kR>(a, gsum.template select<kAcc, 1>(hh * kAcc), scale);
                  acc.template select<kAcc, 1>(hh * kAcc) = a;
                }
              }
            }
          } else {
            for (int g = pt * G / KS; g < (pt + 1) * G / KS; ++g) {
              const auto raw = wload_block(codes + (static_cast<size_t>(g) * tiles + t) * kW4BlockBytes);
              const esimd::simd<float, kW> scale = esimd::block_load<sycl::half, kW>(scales + static_cast<size_t>(g) * H + t * kW);
              if constexpr (NB == 1) {
                w4::apply_scale<kR>(acc, w4::group_dot<kR>(raw, a_group<kR>(hp, HW, g * kGroup, ek)), scale);
              } else {  // Each call's B once for every block
                esimd::simd<float, NB * kAcc> gsum(0.f);
#pragma unroll
                for (int kk = 0; kk < 2; ++kk) dot_calls<kR, NB, 4>(gsum, b_calls<4>(raw, kk * 4), hp, HW, g * kGroup + kk * 4 * kKCall, hm, ek);
#pragma unroll
                for (int hh = 0; hh < NB; ++hh) {
                  if (!((hm >> hh) & 1u)) continue;
                  esimd::simd<float, kAcc> a = acc.template select<kAcc, 1>(hh * kAcc);
                  w4::apply_scale<kR>(a, gsum.template select<kAcc, 1>(hh * kAcc), scale);
                  acc.template select<kAcc, 1>(hh * kAcc) = a;
                }
              }
            }
          }
        } else {
          // k calls (16 shared columns each): call ci of the weights reads h columns (w0 + ci) x 16
          const int s_lo = rt->shared_lo - w0, n_sh = rt->shared_hi - rt->shared_lo;
          const int pitch = shared_entry_pitch<kM>(topk) * HW;  // from one row's h to the next
#pragma unroll
          for (int hh = 0; hh < NB; ++hh)
            acc.template select<kAcc, 1>(hh * kAcc) = i8_dot<kR>(sdn, tiles, t, hp + static_cast<size_t>(block_row0<MC>(ek, hh)) * HW + w0 * kKCall, pitch, s_lo + pt * n_sh / KS,
                                                                 s_lo + (pt + 1) * n_sh / KS);
        }
        if constexpr (KS > 1) {
#pragma unroll
          for (int hh = 0; hh < NB; ++hh) {
            if (!((hm >> hh) & 1u)) continue;
            esimd::slm_block_store<float, kAcc>(static_cast<uint32_t>((pt * NB + hh) * kAcc * sizeof(float)), acc.template select<kAcc, 1>(hh * kAcc));
          }
          esimd::barrier();
          if (pt != 0) return;
#pragma unroll
          for (int hh = 0; hh < NB; ++hh) {
            if (!((hm >> hh) & 1u)) continue;
            esimd::simd<float, kAcc> a(0.f);
#pragma unroll
            for (int p2 = 0; p2 < KS; ++p2) a += esimd::slm_block_load<float, kAcc>(static_cast<uint32_t>((p2 * NB + hh) * kAcc * sizeof(float)));
            acc.template select<kAcc, 1>(hh * kAcc) = a;
          }
        }
        if (shared) {
          const esimd::simd<float, kW> sc16 = esimd::block_load<float, kW>(sdn_scale + t * kW);
#pragma unroll
          for (int r = 0; r < NB * kR; ++r) acc.template select<kW, 1>(r * kW) *= sc16;
        } else if (round_y) {
          acc = esimd::simd<bf16, NB * kAcc>(acc);  // y_e in bf16 (MoeShape:down_bf16)
        }
        float *pp = part + static_cast<size_t>(entry_base<kM>(u)) * H + t * kW;
#pragma unroll
        for (int r = 0; r < NB * kR; ++r) {
          if (r >= pk.n) continue;  // The stored pack entries only (a block's tail repeats a row)
          const esimd::simd<float, kW> row = acc.template select<kW, 1>(r * kW);
          row.copy_to(pp + static_cast<size_t>(ek.row[r]) * H);
        }
        };
        // The body by the slot's row count, as gate_up.
        if (one_block) {  // Only the block's kR entries are packed
          group.template operator()<1>(pack.template operator()<kR>());
          return;
        }
        if constexpr (kTwoBlockTier<MC>) {
          if (!shared && c <= 2 * kR) {
            group.template operator()<2>(pack.template operator()<2 * kR>());
            return;
          }
        }
        if constexpr (kWin > 1) {  // , the wider shapes: the four-block body per 32-row window (a 17-32-row
                                   // slot's one window stays in the loop: its own call read +0.4 us per layer here)
          for (int w = 0; w * kHS * kR < c; ++w) {
            if constexpr (KS > 1) {
              if (w > 0) esimd::barrier();  // item 0 has read the last window's sums: its SLM slots are free again
            }
            const RowPack<kHS * kR> pk = shared                ? row_run<kHS * kR>(w * kHS * kR)
                                         : c <= kHS * kR       ? pack.template operator()<kHS * kR>()
                                                               : pack_window<kHS * kR>(pack.template operator()<MC>(), w);
            group.template operator()<kHS>(pk);
          }
        } else {
          const RowPack<kHS * kR> pk = shared ? all_rows<kHS * kR>() : pack.template operator()<kHS * kR>();
          if constexpr (kHS == 1) group.template operator()<1>(pk);
          else group.template operator()<kHS>(pk);
        }
        };
        if constexpr (OV) {
          for (int u = first + static_cast<int>(it.get_group(0)); u < count; u += kOverflowRows) {
            if constexpr (KS > 1) {
              if (u >= first + kOverflowRows) esimd::barrier();  // item 0 has read the last slot's sums: SLM is free again
            }
            slot(u);
          }
        } else {
          slot(slot_of_group(static_cast<int>(it.get_group(0)), slots));
        }
      });
}

// ---- the CPU path's wait launch ----------------------------------------------------------------------
// One work-group per pool expert (kMoeCpuMax groups; the ones past rt->cpu_n return). Item 0 polls the mailbox's done
// word with uncached loads (the only load that sees the host's store inside a recorded graph), bounded by
// cpu.wait_cycles; then the group copies the pool's y rows of its expert into the step's partial (uncached loads of
// host memory), so the combine runs unchanged. On a timeout the group computes the expert itself (gate_up into SLM, then
// down, the GPU path's tiles without its k split), clears the device's on word (state[1]: the next layers keep their
// cold experts) and raises the mailbox's timeouts word for the host.
template <int M>
class MoeCpuWaitK;
constexpr int kWaitItems = 16;
constexpr int kWaitHMax = 1024;  // inter_local columns the fallback's SLM h holds (MoeCpuLink::no_fallback: no limit)
template <int kM>
sycl::event cpu_wait(sycl::queue &q, const MoeShape &s, const bf16 *x, const MoeWeights &w, const MoeScratch &sc, MoeCpuLink cpu) {
  static_assert(!kRankedScratch<kM>, "the CPU path writes the [slot][row] partial");
  const int H = s.hidden, Ic = s.inter_local(), tic = Ic / kW, tiles = H / kW, NH = Ic / kHalf, G = H / kGroup, hg0 = s.card * NH;
  const MoeRoute *rt = sc.route;
  float *part = sc.partial;
  const MoeBlobLayout lay = w.blob;
  const float clamp = s.act_clamp;
  return q.parallel_for<MoeCpuWaitK<kM>>(
      sycl::nd_range<1>(static_cast<size_t>(kMoeCpuMax) * kWaitItems, kWaitItems), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
        constexpr uint32_t kHAt = 64;  // SLM: [0] the poll's verdict, [64...) h [kM][kWaitHMax] bf16
        esimd::slm_init<kHAt + kM * kWaitHMax * 2>();
        const int i = static_cast<int>(it.get_group(0)), tid = static_cast<int>(it.get_local_id(0));
        if (i >= rt->cpu_n) return;  // uniform per work-group
        const uint32_t req = rt->cpu_req;
        const int u = rt->cpu_slot[i];
        const uint32_t mk = rt->cpu_mask[i];  // The pool's rows (the card wrote the others)
        constexpr auto uc64 = esimd::properties{esimd::cache_hint_L1<esimd::cache_hint::uncached>, esimd::cache_hint_L2<esimd::cache_hint::uncached>,
                                                esimd::alignment<64>};
        constexpr auto uc256 = esimd::properties{esimd::cache_hint_L1<esimd::cache_hint::uncached>, esimd::cache_hint_L2<esimd::cache_hint::uncached>,
                                                 esimd::alignment<256>};
        if (tid == 0) {
          const uint32_t *dp = &cpu.mail->done;
          esimd::simd<uint32_t, 16> d = esimd::block_load<uint32_t, 16>(dp, uc64);
          bool ok = d[0] == req;
          if (!ok) {
            const uint64_t t0 = esimd::rdtsc();
            while (!ok) {
              esimd::fence<esimd::memory_kind::global, esimd::fence_flush_op::none, esimd::fence_scope::system>();
              d = esimd::block_load<uint32_t, 16>(dp, uc64);
              ok = d[0] == req;
              if (!ok && esimd::rdtsc() - t0 > cpu.wait_cycles) break;
            }
          }
          esimd::slm_block_store<uint32_t, 4>(0, esimd::simd<uint32_t, 4>(ok ? 1u : 0u));
          if (!ok) {
            if (!cpu.no_fallback) cpu.state[1] = 0u;  // the next layers keep their cold experts on the card
            esimd::block_store<uint32_t, 16>(&cpu.mail->timeouts, esimd::simd<uint32_t, 16>(1u), uc64);
          }
        }
        esimd::barrier();
        const bool ok = esimd::slm_block_load<uint32_t, 4>(0)[0] != 0u;
        if (!ok && cpu.no_fallback) return;
        float *pp = part + static_cast<size_t>(u) * kM * H;
        if (ok) {  // the pool's y rows -> the partial
#pragma unroll
          for (int r = 0; r < kM; ++r) {
            if (!((mk >> r) & 1u)) continue;
            const float *yr = cpu.y + (static_cast<size_t>(i) * kMoeCpuRows + r) * H;
            for (int c = tid * 64; c < H; c += kWaitItems * 64) {
              const esimd::simd<float, 64> v = esimd::block_load<float, 64>(yr + c, uc256);
              v.copy_to(pp + static_cast<size_t>(r) * H + c);
            }
          }
          return;
        }
        // timed out: this expert on the card
        const uint8_t *blob = rt->cpu_blob[i];
        const sycl::half *gsc = reinterpret_cast<const sycl::half *>(blob + lay.gu_scales);
        // The 16-row shape in two passes of 8 rows (kR: the 8-row body's bits)
        constexpr int kR = kM > 8 ? 8 : kM;
        for (int j = tid; j < tic; j += kWaitItems)
          for (int rb = 0; rb < kM; rb += kR) {
            esimd::simd<float, kR * kW> ag(0.f), au(0.f);
            for (int g = 0; g < G; ++g) {
              const auto a = a_group<kR>(x + static_cast<size_t>(rb) * H, H, g * kGroup);
              const auto rg = w4::load_block(blob + lay.gu_codes + (static_cast<size_t>(g) * 2 * tic + j) * kW4BlockBytes);
              const auto ru = w4::load_block(blob + lay.gu_codes + (static_cast<size_t>(g) * 2 * tic + tic + j) * kW4BlockBytes);
              const esimd::simd<float, kW> sg = esimd::block_load<sycl::half, kW>(gsc + static_cast<size_t>(g) * 2 * Ic + j * kW);
              const esimd::simd<float, kW> su = esimd::block_load<sycl::half, kW>(gsc + static_cast<size_t>(g) * 2 * Ic + Ic + j * kW);
              w4::apply_scale<kR>(ag, w4::s4_group_dot<kR>(rg, a), sg);
              w4::apply_scale<kR>(au, w4::s4_group_dot<kR>(ru, a), su);
            }
            esimd::simd<float, kR * kW> gb = esimd::simd<bf16, kR * kW>(ag);
            esimd::simd<float, kR * kW> ub = esimd::simd<bf16, kR * kW>(au);
            act_clamp<kR * kW>(gb, ub, clamp);
            esimd::simd<bf16, kR * kW> hv = gb * sigmoid_v<kR * kW>(gb) * ub;
#pragma unroll
            for (int r = 0; r < kR; ++r) {
              const esimd::simd<bf16, kW> hr = hv.template select<kW, 1>(r * kW);
              esimd::slm_block_store<bf16, kW>(kHAt + static_cast<uint32_t>(((rb + r) * kWaitHMax + j * kW) * 2), hr);
            }
          }
        esimd::barrier();
        const sycl::half *dsc = reinterpret_cast<const sycl::half *>(blob + lay.dn_scales);
        for (int t = tid; t < tiles; t += kWaitItems)
          for (int rb = 0; rb < kM; rb += kR) {
            esimd::simd<float, kR * kW> acc(0.f);
            for (int g = 0; g < NH; ++g) {
              const esimd::simd<uint8_t, kHalfBytes> raw = esimd::block_load<uint8_t, kHalfBytes>(blob + lay.dn_codes + (static_cast<size_t>(g) * tiles + t) * kHalfBytes);
              esimd::simd<bf16, kR * kHalf> a;
#pragma unroll
              for (int r = 0; r < kR; ++r)
                a.template select<kHalf, 1>(r * kHalf) = esimd::slm_block_load<bf16, kHalf>(kHAt + static_cast<uint32_t>(((rb + r) * kWaitHMax + g * kHalf) * 2));
              const int row = (hg0 + g) / 2 - hg0 / 2;
              const esimd::simd<float, kW> sc16 = esimd::block_load<sycl::half, kW>(dsc + static_cast<size_t>(row) * H + t * kW);
              w4::apply_scale<kR>(acc, piece_dot<kR>(raw, a), sc16);
            }
#pragma unroll
            for (int r = 0; r < kR; ++r) {
              if (!((mk >> (rb + r)) & 1u)) continue;  // Rows the card computed keep its bits
              const esimd::simd<float, kW> rowv = acc.template select<kW, 1>(r * kW);
              rowv.copy_to(pp + static_cast<size_t>(rb + r) * H + t * kW);
            }
          }
      });
}

// ---- the CPU path's join inside the combine (XEN_MOE_CPU_JOIN) ----------------------------------------
// cpu_wait's poll, for one combine item: uncached loads of the mailbox's done word until it holds the step's request
// number, a system fence before each further load, bounded by `cycles`. false: timed out, and the mailbox's timeouts
// word is raised for the host (the item then sums the partial's stale rows, as the no-fallback wait launch leaves them,
// and still completes its wire).
inline bool cpu_join_wait(MoeCpuMail *m, uint32_t req, uint64_t cycles) SYCL_ESIMD_FUNCTION {
  constexpr auto uc64 = esimd::properties{esimd::cache_hint_L1<esimd::cache_hint::uncached>, esimd::cache_hint_L2<esimd::cache_hint::uncached>,
                                          esimd::alignment<64>};
  const uint32_t *dp = &m->done;
  esimd::simd<uint32_t, 16> d = esimd::block_load<uint32_t, 16>(dp, uc64);
  bool ok = d[0] == req;
  if (!ok) {
    const uint64_t t0 = esimd::rdtsc();
    while (!ok) {
      esimd::fence<esimd::memory_kind::global, esimd::fence_flush_op::none, esimd::fence_scope::system>();
      d = esimd::block_load<uint32_t, 16>(dp, uc64);
      ok = d[0] == req;
      if (!ok && esimd::rdtsc() - t0 > cycles) break;
    }
  }
  if (!ok) esimd::block_store<uint32_t, 16>(&m->timeouts, esimd::simd<uint32_t, 16>(1u), uc64);
  return ok;
}
// N columns of one row of the pool's y (host memory): cpu_wait's uncached loads of 64 columns.
template <int N>
inline esimd::simd<float, N> cpu_join_row(const float *p) SYCL_ESIMD_FUNCTION {
  constexpr auto uc256 = esimd::properties{esimd::cache_hint_L1<esimd::cache_hint::uncached>, esimd::cache_hint_L2<esimd::cache_hint::uncached>,
                                           esimd::alignment<256>};
  esimd::simd<float, N> v;
#pragma unroll
  for (int k = 0; k < N; k += 64) v.template select<64, 1>(k) = esimd::block_load<float, 64>(p + k, uc256);
  return v;
}

// ---- launch 5: combine (+ all-reduce) -----------------------------------------------------------
// A combine item's sum: columns [c0, c0 + COLS) of row r's weighted partials, the shared slot's last.
// The row's own slots (the route's list: ascending slot), its partials 8 at a time: the 8 loads go
// out before the accumulation, a short tail re-reads the last slot with a zero weight, so the sum is still in
// ascending slot order over the slots weighing the row (every slot of the step read, the others weighed 0 and
// skipped): the same terms in the same order, so the same bits).
// kJoin: the pool's join (XEN_MOE_CPU_JOIN), when the route's record asks for it (MoeRoute::join.mail). ja[k]: the
// place in the pool's list of the row's slot k when the pool computed this row of it, else -1. jy: the pool's y once the
// request is done, for a row with pool rows; null: every slot's row comes from the partial (no join, or a timeout: the
// stale rows). A pool row is read from y where the partial's row would be, in the same slot order with the same weight.
template <int kM, int COLS, bool kJoin = false>
inline esimd::simd<float, COLS> combine_terms(const MoeRoute *rt, const float *part, int r, int c0, int H, int topk) SYCL_ESIMD_FUNCTION {
  const int slots = kM * topk;
  const int n = rt->row_n[r];
  const int16_t *rs = &rt->row_slot[r][0];
  const float *wrow = &rt->weight[r][0];
  [[maybe_unused]] const float *jy = nullptr;
  [[maybe_unused]] int16_t ja[kMoeMaxTopk];
  if constexpr (kJoin) {
    if (rt->join.mail != nullptr) {
      bool pool = false;
      for (int k = 0; k < n; ++k) {
        const int ci = rt->join.at[rs[k]];
        ja[k] = static_cast<int16_t>(ci >= 0 && ((rt->cpu_mask[ci] >> r) & 1u) != 0u ? ci : -1);
        pool = pool || ja[k] >= 0;
      }
      if (pool && cpu_join_wait(rt->join.mail, rt->cpu_req, rt->join.wait_cycles)) jy = rt->join.y;
    }
  }
  esimd::simd<float, COLS> acc(0.f);
  // the row's j-th listed term (slot u): [slot][row] at the launch's shape, or the ranked entry j (no list load)
  const float *pr = part + (kRankedScratch<kM> ? 0 : static_cast<size_t>(r) * H) + c0;
  auto term = [&](int j, int u) SYCL_ESIMD_FUNCTION {
    if constexpr (kRankedScratch<kM>) return pr + static_cast<size_t>(ranked_entry(r, j, topk)) * H;
    else return pr + static_cast<size_t>(u) * kM * H;
  };
  for (int k0 = 0; k0 < n; k0 += 8) {
    esimd::simd<float, COLS> pv[8];
    float wv[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int jj = k0 + j < n ? k0 + j : n - 1;
      const int u = rs[jj];
      if constexpr (kJoin) {
        const int ci = jy != nullptr && k0 + j < n ? ja[k0 + j] : -1;
        if (ci >= 0) pv[j] = cpu_join_row<COLS>(jy + (static_cast<size_t>(ci) * kMoeCpuRows + r) * H + c0);
        else pv[j] = esimd::block_load<float, COLS>(term(jj, u));
      } else {
        pv[j] = esimd::block_load<float, COLS>(term(jj, u));
      }
      wv[j] = k0 + j < n ? wrow[u] : 0.f;
    }
#pragma unroll
    for (int j = 0; j < 8; ++j)
      if (wv[j] != 0.f) acc = pv[j] * wv[j] + acc;
  }
  {
    const float g = rt->shared_gate[r];
    const esimd::simd<float, COLS> p = esimd::block_load<float, COLS>(term(topk, slots));
    acc = p * g + acc;
  }
  return acc;
}

// The two-card end of a combine item: its fp32 sum to the peer's slot, the peer's from this card's, and their sum.
template <int COLS>
inline esimd::simd<float, COLS> combine_pair(esimd::simd<float, COLS> acc, uint32_t *peer_slot, uint32_t *slot, uint64_t wait_cycles,
                                             uint32_t *error) SYCL_ESIMD_FUNCTION {
  constexpr auto uc = esimd::properties{esimd::cache_hint_L1<esimd::cache_hint::uncached>,
                                        esimd::cache_hint_L2<esimd::cache_hint::uncached>, esimd::alignment<256>};
  esimd::simd<uint32_t, COLS> mine = acc.template bit_cast_view<uint32_t>();
  mine.merge(esimd::simd<uint32_t, COLS>(0x7fc00000u), mine == kMoeMailEmpty);
  esimd::block_store<uint32_t, COLS>(peer_slot, mine, uc);
  // No fence here: the words are their own flags, so nothing orders this store against
  // the load below (a system-scope fence at this point waited for the PCIe write).
  esimd::simd<uint32_t, COLS> got = esimd::block_load<uint32_t, COLS>(slot, uc);
  bool ok = !(got == kMoeMailEmpty).any();
  if (!ok) {
    const uint64_t t0 = esimd::rdtsc();
    while (!ok) {
      esimd::fence<esimd::memory_kind::global, esimd::fence_flush_op::none, esimd::fence_scope::system>();
      got = esimd::block_load<uint32_t, COLS>(slot, uc);
      ok = !(got == kMoeMailEmpty).any();
      if (!ok && esimd::rdtsc() - t0 > wait_cycles) break;
    }
  }
  if (!ok) {
    mail::mail_capture(error, slot, COLS, got[0], got[COLS - 1]);
    error[0] = 1u;
    got = 0x7fc00000u;
  }
  esimd::block_store<uint32_t, COLS>(slot, esimd::simd<uint32_t, COLS>(kMoeMailEmpty), uc);
  const esimd::simd<float, COLS> other = got.template bit_cast_view<float>();
  return acc + other;
}

static_assert(kMoeRows == kPairRows, "the combine's inbox is laid out as pair_reduce's (pair_slot_at, by capacity: shapes may alternate)");

template <int kM, CombineSum SUM>
sycl::event combine(sycl::queue &q, const MoeShape &s, int rows, const MoeScratch &sc, MoeWire wire, int parity, bf16 *out) {
  constexpr int COLS = SUM == CombineSum::owner || SUM == CombineSum::fp32 ? kOwnerCombineCols : kCombineCols;  // the item's columns
  static_assert(kGroup % COLS == 0, "the combine's item columns divide a 128-column group");
  const int H = s.hidden, topk = s.topk, chunks = H / COLS;
  const MoeRoute *rt = sc.route;
  const float *part = sc.partial;
  const mail::QuadPeers qp = SUM == CombineSum::quad || SUM == CombineSum::quad1 ? mail::quad_peers(wire.quad) : mail::QuadPeers{};
  const size_t hop_words = pair_hop_words(H);  // (quad) hop 2's slot region after hop 1's
  const mail::OwnerBoxes boxes = SUM == CombineSum::owner ? mail::owner_boxes(wire.owner) : mail::OwnerBoxes{};
  const uint32_t opaque0 = static_cast<uint32_t>(rows < 0);  // 0: a kernel argument the compiler cannot know
  float *accbuf = sc.acc;
  float *hold = sc.partial + static_cast<size_t>(kM) * topk * kM * H;  // (quad1) the shared expert's rows, which the item read
  return q.parallel_for<MoeCombineK<kM, SUM>>(
      sycl::nd_range<2>({static_cast<size_t>(rows), static_cast<size_t>(chunks)}, {1, static_cast<size_t>(chunks % 8 == 0 ? 8 : 1)}),
      [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
        const int r = static_cast<int>(it.get_global_id(0)), c0 = static_cast<int>(it.get_global_id(1)) * COLS;  // a (row, chunk) grid
        // (kM <= kMoeCpuRows: the pool's join, XEN_MOE_CPU_JOIN, when the route asks for it)
        esimd::simd<float, COLS> acc = combine_terms<kM, COLS, kM <= kMoeCpuRows>(rt, part, r, c0, H, topk);
        if constexpr (SUM == CombineSum::fp32) {  // the row's fp32 sum as the mailbox would carry it
          acc.copy_to(accbuf + static_cast<size_t>(r) * H + c0);
          return;
        }
        if constexpr (SUM == CombineSum::quad1) {  // The item's sum kept where its shared operand was, and sent to the partner
          acc.copy_to(hold + static_cast<size_t>(r) * H + c0);
          const size_t at = pair_slot_at(parity, r, H, c0);
          mail::mail_send_words<COLS>(qp.partner + at, acc.template bit_cast_view<uint32_t>().read(), kMoeMailEmpty, mail::kNanWord);
          return;
        }
        if constexpr (SUM == CombineSum::owner) {  // The row's owner sums, the other cards send
          if (!mail::owner_sum<COLS>(acc, boxes, r, rows, H, c0, parity, kMoeMailEmpty, wire.wait_cycles, wire.error, opaque0)) return;
        } else if constexpr (SUM == CombineSum::quad) {  // Four cards, ((p0 + p1) + (p2 + p3)) on every card
          acc = mail::quad_sum<COLS>(acc, qp, pair_slot_at(parity, r, H, c0), hop_words, kMoeMailEmpty, wire.wait_cycles, wire.error);
        } else if constexpr (SUM == CombineSum::pair) {
          const size_t at = pair_slot_at(parity, r, H, c0);
          acc = combine_pair<COLS>(acc, wire.peer_inbox + at, wire.inbox + at, wire.wait_cycles, wire.error);
        }
        const esimd::simd<bf16, COLS> o = acc;
        o.copy_to(out + static_cast<size_t>(r) * H + c0);
      });
}

// ---- the combine inside the next mixer's combine + norm (moe_combine_norm) ----------------------
// One work-group per row: the mixer's 4 streams x 8 norm parts (comm/row_sum.hpp). Each item first runs the combine's
// item for its chunks of the row - combine_terms, then the same exchange on the same slots, so a peer card may run the
// combine - writes the rounded block to `out` and to SLM, and after a barrier runs the mixer's norm body with its block
// values from SLM (residual/hc_norm_esimd.hpp): the bits of the combine followed by hc_combine_norm_fast. A wait that
// times out sets the error word and carries NaN as the combine's, so its item still meets the barriers.
template <int kM, CombineSum SUM, int PER>
class MoeCombineNormK;

template <int kM, CombineSum SUM, int PER>
sycl::event combine_norm(sycl::queue &q, const MoeCombine &mc, float eps, bf16 *res, const float *inj, int inj_ld, int inj_col, const bf16 *norm_w,
                         bf16 *xn) {
  static_assert(!kRankedScratch<kM> && (SUM == CombineSum::pair || SUM == CombineSum::quad), "the [slot][row] partials, the mailbox sums");
  constexpr int COLS = kCombineCols, H = PER * hc_norm::kNormParts, kChunks = H / COLS;
  static_assert(H % COLS == 0 && COLS == hc_norm::kNormChunk, "whole chunks, a chunk an SLM store");
  const int topk = mc.topk, parity = mc.parity & 1;
  const MoeRoute *rt = mc.route;
  const float *part = mc.partial;
  bf16 *out = mc.out;
  uint32_t *inbox = mc.wire->inbox, *peer_inbox = mc.wire->peer_inbox, *error = mc.wire->error;
  const uint64_t wait_cycles = mc.wire->wait_cycles;
  const mail::QuadPeers qp = SUM == CombineSum::quad ? mail::quad_peers(mc.wire->quad) : mail::QuadPeers{};
  return q.parallel_for<MoeCombineNormK<kM, SUM, PER>>(
      sycl::nd_range<1>(static_cast<size_t>(mc.rows) * kRowSumItems, kRowSumItems), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
        esimd::slm_init<hc_norm::kSlmRowBytes<PER>>();
        const int r = static_cast<int>(it.get_group(0)), lid = static_cast<int>(it.get_local_id(0));
        for (int i = 0; i < row_sum_chunks(lid, kChunks); ++i) {
          const int c0 = row_sum_chunk(lid, i) * COLS;
          esimd::simd<float, COLS> acc = combine_terms<kM, COLS>(rt, part, r, c0, H, topk);
          const size_t at = pair_slot_at(parity, r, H, c0);
          if constexpr (SUM == CombineSum::quad) acc = mail::quad_sum<COLS>(acc, qp, at, pair_hop_words(H), kMoeMailEmpty, wait_cycles, error);
          else acc = combine_pair<COLS>(acc, peer_inbox + at, inbox + at, wait_cycles, error);
          const esimd::simd<bf16, COLS> o = acc;
          o.copy_to(out + static_cast<size_t>(r) * H + c0);
          esimd::slm_block_store<bf16, COLS>(static_cast<uint32_t>(c0 * sizeof(bf16)), o);
        }
        esimd::barrier();
        hc_norm::norm_from_slm<PER>(r, lid, res, inj, inj_ld, inj_col, norm_w, eps, xn);
      });
}

}  // namespace

MoeBlobLayout moe_tp_layout(int hidden, int inter, int cards, size_t *stride) {
  const size_t H = static_cast<size_t>(hidden), Ic = static_cast<size_t>(inter / cards);
  if (cards < 1 || inter % (kQuarter * cards) || hidden % kGroup)
    throw std::invalid_argument("moe_tp_layout: inter / cards must be a multiple of 32 (inter " + std::to_string(inter) + ", cards " + std::to_string(cards) + ")");
  MoeBlobLayout l;
  l.gu_codes = 0;
  l.dn_codes = H * 2 * Ic / 2;
  l.gu_scales = l.dn_codes + Ic * H / 2;
  l.dn_scales = l.gu_scales + (H / kGroup) * 2 * Ic * 2;
  // Down scales: one row per 128-k group the card's pieces touch (cards = 2: three rows each; 4: two).
  const size_t rows = static_cast<size_t>(moe_tp_scale_rows(inter, cards));
  const size_t bytes = l.dn_scales + rows * H * 2;
  if (stride) *stride = (bytes + 1023) / 1024 * 1024;  // 1 KiB: every block stays 1024-aligned
  return l;
}

void moe_split_tp(const MoeBlobLayout &fl, int hidden, int inter, int cards, int card, const uint8_t *full, const MoeBlobLayout &tl, uint8_t *out) {
  const int H = hidden, I = inter, Ic = inter / cards, G = H / kGroup, ti = I / kW, tic = Ic / kW, tiles = H / kW;
  const int PK = moe_tp_piece(Ic), NP = Ic / PK, PG = kGroup / PK;
  const size_t PB = static_cast<size_t>(PK) * kW4BlockBytes / kGroup;  // a piece's bytes
  // gate|up codes: per k group, this card's gate tiles then its up tiles (whole blocks: the s4 order is kept).
  for (int g = 0; g < G; ++g)
    for (int proj = 0; proj < 2; ++proj)
      std::memcpy(out + tl.gu_codes + (static_cast<size_t>(g) * 2 * tic + proj * tic) * kW4BlockBytes,
                  full + fl.gu_codes + (static_cast<size_t>(g) * 2 * ti + proj * ti + card * tic) * kW4BlockBytes, static_cast<size_t>(tic) * kW4BlockBytes);
  // gate|up scales: [g][2 I] -> [g][2 Ic].
  for (int g = 0; g < G; ++g)
    for (int proj = 0; proj < 2; ++proj)
      std::memcpy(out + tl.gu_scales + (static_cast<size_t>(g) * 2 * Ic + proj * Ic) * 2, full + fl.gu_scales + (static_cast<size_t>(g) * 2 * I + proj * I + card * Ic) * 2,
                  static_cast<size_t>(Ic) * 2);
  // down: local piece h = global piece card * NP + h = piece (gp % PG) of the full block gp / PG (contiguous bytes: a
  // block's k rows are in order, 16 bytes per k pair).
  const int g0 = card * NP / PG;  // first 128-k group this card touches
  for (int h = 0; h < NP; ++h) {
    const int gp = card * NP + h, g = gp / PG;
    const size_t off = static_cast<size_t>(gp % PG) * PB;
    for (int t = 0; t < tiles; ++t)
      std::memcpy(out + tl.dn_codes + (static_cast<size_t>(h) * tiles + t) * PB, full + fl.dn_codes + (static_cast<size_t>(g) * tiles + t) * kW4BlockBytes + off, PB);
  }
  // every scale row the layout holds is written (rows past the full expert's groups as zeros): callers rely on the split
  // writing every byte up to dn_scales + moe_tp_scale_rows x H x 2
  const int groups = I / kGroup;
  for (int r = 0; r < moe_tp_scale_rows(inter, cards); ++r) {
    uint8_t *dst = out + tl.dn_scales + static_cast<size_t>(r) * H * 2;
    if (g0 + r < groups) std::memcpy(dst, full + fl.dn_scales + static_cast<size_t>(g0 + r) * H * 2, static_cast<size_t>(H) * 2);
    else std::memset(dst, 0, static_cast<size_t>(H) * 2);
  }
}

namespace {
template <int kM>
sycl::event route_shape(sycl::queue &q, const MoeShape &s, int rows, const float *logits, int ld, const uint8_t *const *blobs, MoeRoute *rt,
                        uint32_t *hits = nullptr, const bf16 *xin = nullptr, const uint8_t *cold = nullptr, const MoeCpuLink &cpu = {},
                        const float *bias = nullptr) {
  if ((rows != 1 || s.route != MoeRouteMode::sqrt_softplus_norm) && moe_esimd::can_route_esimd<kM>(s, rows, cpu))
    return moe_esimd::dispatch_route_esimd<kM>(q, s, rows, logits, ld, blobs, rt, hits, bias);
  // The CPU path and the key guards compiled only where needed; with the select-only ordered16 the 512-expert
  constexpr int kBig = kMoeMaxExperts / kRouteLanes;
  const bool full = s.experts == 32 * kRouteLanes || s.experts == kBig * kRouteLanes;
  auto go = [&](auto per, auto cpu_t, auto full_t) {
    return route<kM, decltype(per)::value, decltype(cpu_t)::value, decltype(full_t)::value>(q, s, rows, logits, ld, blobs, rt, hits, xin, cold, cpu);
  };
  using T = std::true_type;
  using F = std::false_type;
  using P32 = std::integral_constant<int, 32>;
  using PB = std::integral_constant<int, kBig>;
  if (s.route == MoeRouteMode::sqrt_softplus_norm) {  // as sigmoid_norm (DeepSeek's 384 experts: P32)
    const float *b = s.route_bias ? bias : nullptr;
    auto sig = [&](auto per, auto cpu_t) {
      return route<kM, decltype(per)::value, decltype(cpu_t)::value, false, true, true>(q, s, rows, logits, ld, blobs, rt, hits, xin, cold, cpu, b);
    };
    if constexpr (kM <= kMoeCpuRows) {
      if (cpu.mail) return s.experts <= 32 * kRouteLanes ? sig(P32{}, T{}) : sig(PB{}, T{});
    }
    return s.experts <= 32 * kRouteLanes ? sig(P32{}, F{}) : sig(PB{}, F{});
  }
  if (s.route == MoeRouteMode::sigmoid_norm) {  // the guarded key load only (GLM's 288 experts are not a full lane set)
    const float *b = s.route_bias ? bias : nullptr;
    auto sig = [&](auto per, auto cpu_t) {
      return route<kM, decltype(per)::value, decltype(cpu_t)::value, false, true>(q, s, rows, logits, ld, blobs, rt, hits, xin, cold, cpu, b);
    };
    if constexpr (kM <= kMoeCpuRows) {
      if (cpu.mail) return s.experts <= 32 * kRouteLanes ? sig(P32{}, T{}) : sig(PB{}, T{});
    }
    return s.experts <= 32 * kRouteLanes ? sig(P32{}, F{}) : sig(PB{}, F{});
  }
  if constexpr (kM <= kMoeCpuRows) {  // the CPU path's launches
    if (cpu.mail) {
      if (s.experts <= 32 * kRouteLanes) return full ? go(P32{}, T{}, T{}) : go(P32{}, T{}, F{});
      return full ? go(PB{}, T{}, T{}) : go(PB{}, T{}, F{});
    }
  }
  if (s.experts <= 32 * kRouteLanes) return full ? go(P32{}, F{}, T{}) : go(P32{}, F{}, F{});
  return full ? go(PB{}, F{}, T{}) : go(PB{}, F{}, F{});
}
}  // namespace

sycl::event moe_cpu_state_init(sycl::queue &q, uint32_t *state) {
  return q.single_task([=] {
    for (int i = 0; i < 16; ++i) state[i] = i == 1 ? 1u : 0u;
  });
}

namespace {
// The route fields of MoeShape, checked by moe_decode and moe_route. bias: MoeWeights::route_bias.
void check_route(const MoeShape &s, const float *bias, int ld, const char *who) {
  const std::string w = who;
  if (s.route != MoeRouteMode::softmax_topk && s.route != MoeRouteMode::sigmoid_norm && s.route != MoeRouteMode::sqrt_softplus_norm)
    throw std::invalid_argument(w + ": unknown MoeShape::route");
  if (s.route == MoeRouteMode::softmax_topk && (s.route_bias || s.route_scale != 1.f || s.route_floor != 0.f))
    throw std::invalid_argument(w + ": route_bias, route_scale and route_floor need MoeRouteMode::sigmoid_norm or sqrt_softplus_norm");
  if (s.route_bias && !bias) throw std::invalid_argument(w + ": MoeShape::route_bias needs MoeWeights::route_bias (device fp32 [experts])");
  if (!(s.route_floor >= 0.f) || !std::isfinite(s.route_scale)) throw std::invalid_argument(w + ": route_floor must be >= 0 and route_scale finite");
  if (s.topk < 1 || s.topk > kMoeMaxTopk || s.topk > s.experts || s.experts > kMoeMaxExperts || s.experts % 4)
    throw std::invalid_argument(w + ": topk 1..min(16, experts), experts a multiple of 4 up to 1024");
  if (ld < s.experts + (s.shared_gate ? 1 : 0) || ld % 4) throw std::invalid_argument(w + ": logits ld must be >= experts (+ 1 with the shared gate) and a multiple of 4");
}
}  // namespace

sycl::event moe_route(sycl::queue &q, const MoeShape &s, int rows, const float *logits, int ld, const uint8_t *const *blobs, MoeRoute *rt,
                      const float *route_bias) {
  if (rows < 1 || rows > kMoeRows) throw std::invalid_argument("moe_route: rows");
  if (s.route != MoeRouteMode::softmax_topk) check_route(s, route_bias, ld, "moe_route");  // (the softmax path: unchecked, as before)
  const float *b = route_bias;
  const int sh = row_shape(rows);
  if (sh == kMaxShape) return route_shape<kMaxShape>(q, s, rows, logits, ld, blobs, rt, nullptr, nullptr, nullptr, {}, b);  // 128 rows
  if (sh == kStepRows64) return route_shape<kStepRows64>(q, s, rows, logits, ld, blobs, rt, nullptr, nullptr, nullptr, {}, b);
  if (sh == 32) return route_shape<32>(q, s, rows, logits, ld, blobs, rt, nullptr, nullptr, nullptr, {}, b);
  return sh == 4   ? route_shape<4>(q, s, rows, logits, ld, blobs, rt, nullptr, nullptr, nullptr, {}, b)
         : sh == 8 ? route_shape<8>(q, s, rows, logits, ld, blobs, rt, nullptr, nullptr, nullptr, {}, b)
                   : route_shape<16>(q, s, rows, logits, ld, blobs, rt, nullptr, nullptr, nullptr, {}, b);
}

MoeEvents moe_route_group(sycl::queue &q, const MoeShape &s, int rows, const bf16 *x, const MoeWeights &w, const MoeScratch &sc, const MoeCpuLink &cpu) {
  if (rows < 1 || rows > kMoeCpuRows || rows > s.rows_cap) throw std::invalid_argument("moe_route_group: rows 1..32 (and MoeShape::rows_cap)");
  if (s.a8 || s.rot || !s.tp || !w.cold || !cpu.mail || !cpu.x || !cpu.state || kMoeCpuRows * s.topk > kMoeCpuMax)
    throw std::invalid_argument("moe_route_group: bf16 x (no a8 / rot), tp, MoeWeights::cold, the link's mail / x / state, 32 x topk <= kMoeCpuMax");
  if (w.router.n < s.experts + (s.shared_gate ? 1 : 0) || w.router.k != s.hidden || w.router.kind != DenseKind::bf16)
    throw std::invalid_argument("moe_route_group: router must be bf16 [experts (+ 1)][hidden]");
  check_route(s, w.route_bias, w.router.n, "moe_route_group");
  MoeEvents e;
  e.router = dense_gemm(q, rows, x, w.router, sc.logits);  // moe_decode's router (bf16 x)
  auto go = [&](auto m) {
    return route_shape<decltype(m)::value>(q, s, rows, sc.logits, w.router.n, w.blobs, sc.route, nullptr, x, w.cold, cpu, w.route_bias);
  };
  const int sh = row_shape(rows);
  e.route = sh == 4   ? go(std::integral_constant<int, 4>{})
            : sh == 8 ? go(std::integral_constant<int, 8>{})
            : sh == 16 ? go(std::integral_constant<int, 16>{})
                       : go(std::integral_constant<int, 32>{});
  return e;
}

// The h / partial entries (scratch_entry): [slot][row] blocks at the model's largest step up to 32 rows (MoeShape:rows_cap;
// a launch lays them out by its own shape), or a wider shape's ranked entries where those are more
namespace {
size_t moe_scratch_entries(const MoeShape &s) {
  const size_t sparse_rows = static_cast<size_t>(std::min(s.rows_cap, kStepRows32));
  const size_t sparse = (sparse_rows * static_cast<size_t>(s.topk) + 1) * sparse_rows;
  const size_t ranked = s.rows_cap > kStepRows32 ? static_cast<size_t>(row_shape(s.rows_cap)) * static_cast<size_t>(s.topk + 1) : 0;
  return std::max(sparse, ranked);
}
}  // namespace
size_t moe_h_elems(const MoeShape &s) { return moe_scratch_entries(s) * static_cast<size_t>(std::max(s.inter, s.shared_inter)); }
size_t moe_hs_elems(const MoeShape &s) { return static_cast<size_t>(s.slots()) * s.rows_cap * std::max(1, s.inter_local() / kHalf); }
size_t moe_partial_elems(const MoeShape &s) { return moe_scratch_entries(s) * static_cast<size_t>(s.hidden); }
size_t moe_wire_words(const MoeShape &s) { return 2ull * kMoeRows * s.hidden * wire_hops(s.cards); }

sycl::event moe_wire_init(sycl::queue &q, const MoeShape &s, uint32_t *inbox) { return q.fill(inbox, kMoeMailEmpty, moe_wire_words(s)); }

// ----: block Hadamard of bf16 rows ------------------------------------------------------------
namespace {
template <int N>
struct MoeHadamardK;
// One ESIMD thread per N-block, the whole block in registers, each butterfly stage two
// N/2-wide vector ops (was: one SYCL item per block, a serial loop over a private array: ~22 us per
// launch, 2.1 ms per decode step over 48 layers x 2 launches). The same butterflies (a + c, a - c on
// the same pairs, stage by stage) and the same final scale + bf16 rounding: bit-identical.
template <int N, int Hh>
inline void hadamard_stage(esimd::simd<float, N> &v) SYCL_ESIMD_FUNCTION {
  auto mv = v.template bit_cast_view<float, N / (2 * Hh), 2 * Hh>();
  const esimd::simd<float, N / 2> a = mv.template select<N / (2 * Hh), 1, Hh, 1>(0, 0);
  const esimd::simd<float, N / 2> c = mv.template select<N / (2 * Hh), 1, Hh, 1>(0, Hh);
  mv.template select<N / (2 * Hh), 1, Hh, 1>(0, 0) = a + c;
  mv.template select<N / (2 * Hh), 1, Hh, 1>(0, Hh) = a - c;
  if constexpr (2 * Hh < N) hadamard_stage<N, 2 * Hh>(v);
}
template <int N>
sycl::event hadamard_rows(sycl::queue &q, int rows, int cols, int ld, const bf16 *src, bf16 *dst) {
  const size_t nb = static_cast<size_t>(cols / N), items = static_cast<size_t>(rows) * nb;
  return q.parallel_for<MoeHadamardK<N>>(sycl::range<1>(items), [=](sycl::id<1> id) SYCL_ESIMD_KERNEL {
    const size_t r = id[0] / nb, b = id[0] % nb;
    const bf16 *sp = src + r * static_cast<size_t>(ld) + b * N;
    bf16 *dp = dst + r * static_cast<size_t>(ld) + b * N;
    esimd::simd<float, N> v = esimd::block_load<bf16, N>(sp);
    hadamard_stage<N, 1>(v);
    const float sc = N == 64 ? 0.125f : 0.08838834764831845f;  // 1 / sqrt(N)
    v *= sc;
    esimd::block_store<bf16, N>(dp, esimd::simd<bf16, N>(v));
  });
}
}  // namespace

sycl::event moe_hadamard_rows(sycl::queue &q, int rows, int cols, int ld, const bf16 *src, bf16 *dst, int n) {
  if (rows < 0 || cols % n || ld < cols) throw std::invalid_argument("moe_hadamard_rows: shape");
  if (n == 64) return hadamard_rows<64>(q, rows, cols, ld, src, dst);
  if (n == 128) return hadamard_rows<128>(q, rows, cols, ld, src, dst);
  throw std::invalid_argument("moe_hadamard_rows: n must be 64 or 128");
}

// ----: (rotate +) int8 quantise per N-block, the decode W4A8 activations -----------------
// One ESIMD thread per (row, N-block): ROT = bf16(H_N v) exactly as hadamard_rows (same butterflies,
// scale, bf16 rounding), then row_quant.hpp's rule on those bf16 values (s = amax / 127, q = rne(v x
// 127 / amax) clamped to +-127, an all-zero block q = 0, s = 0). The rotation block is the quant group
// (128 for x, 64 for h), so the vector stays in registers: one launch where W4A16 under rot had one.
// dst at stride ld (like src), scl [rows][cols / N].
namespace {
template <int N, bool ROT>
struct MoeRotQuantK;
template <int N, bool ROT>
sycl::event rot_quant_rows(sycl::queue &q, int rows, int cols, int ld, const bf16 *src, int8_t *dst, float *scl) {
  const size_t nb = static_cast<size_t>(cols / N), items = static_cast<size_t>(rows) * nb;
  return q.parallel_for<MoeRotQuantK<N, ROT>>(sycl::range<1>(items), [=](sycl::id<1> id) SYCL_ESIMD_KERNEL {
    rot_quant_item<N, ROT>(src, ld, dst, scl, id[0], nb);  // rot_quant.hpp
  });
}
template <int N>
sycl::event rot_quant(sycl::queue &q, bool rot, int rows, int cols, int ld, const bf16 *src, int8_t *dst, float *scl) {
  return rot ? rot_quant_rows<N, true>(q, rows, cols, ld, src, dst, scl) : rot_quant_rows<N, false>(q, rows, cols, ld, src, dst, scl);
}
}  // namespace
sycl::event moe_rot_quant_rows(sycl::queue &q, int rows, int cols, int ld, const bf16 *src, int8_t *dst, float *scl, int n, bool rot) {
  if (rows < 0 || cols % n || ld < cols) throw std::invalid_argument("moe_rot_quant_rows: shape");
  if (rows == 0) return sycl::event{};
  if (n == 64) return rot_quant<64>(q, rot, rows, cols, ld, src, dst, scl);
  if (n == 128) return rot_quant<128>(q, rot, rows, cols, ld, src, dst, scl);
  throw std::invalid_argument("moe_rot_quant_rows: n must be 64 or 128");
}
namespace {
template <int kM, bool A8, int MC = kM, bool OV = false>
sycl::event gate_up_ks(sycl::queue &q, const MoeShape &s, const bf16 *x, const bf16 *xr, const MoeWeights &w, const MoeScratch &sc, int ks, int live = -1,
                       int first = 0) {
  return ks >= 16  ? gate_up<kM, 16, A8, MC, OV>(q, s, x, xr, w, sc, live, first)  // for 1-row steps (A/B)
         : ks >= 8 ? gate_up<kM, 8, A8, MC, OV>(q, s, x, xr, w, sc, live, first)
         : ks >= 4 ? gate_up<kM, 4, A8, MC, OV>(q, s, x, xr, w, sc, live, first)
         : ks >= 2 ? gate_up<kM, 2, A8, MC, OV>(q, s, x, xr, w, sc, live, first)
                   : gate_up<kM, 1, A8, MC, OV>(q, s, x, xr, w, sc, live, first);
}
template <int kM, int MC = kM>
sycl::event gate_up8g_ks(sycl::queue &q, const MoeShape &s, const bf16 *x, const MoeWeights &w, const MoeScratch &sc, int ks) {
  return ks >= 8   ? gate_up8g<kM, 8, MC>(q, s, x, w, sc)
         : ks >= 4 ? gate_up8g<kM, 4, MC>(q, s, x, w, sc)
         : ks >= 2 ? gate_up8g<kM, 2, MC>(q, s, x, w, sc)
                   : gate_up8g<kM, 1, MC>(q, s, x, w, sc);
}
// A step of this many rows or more runs the quarter-piece down in tile pairs (down, TW = 2): the 16- and 32-row
// shapes. From 5 rows the 8-row shape reads the same as without this split, and a 1-row step loses.
constexpr int kDownPairMinRows = 9;

template <int kM, bool A8, bool FH = false, int MC = kM, bool OV = false>
sycl::event down_ks(sycl::queue &q, const MoeShape &s, const MoeWeights &w, const MoeScratch &sc, int dks, int live = -1, int rows = 0, int first = 0) {
  auto by_ks = [&](auto pk) {
    constexpr int PK = decltype(pk)::value;
    return dks >= 4   ? down<kM, 4, A8, FH, MC, PK, 1, OV>(q, s, w, sc, live, first)
           : dks >= 2 ? down<kM, 2, A8, FH, MC, PK, 1, OV>(q, s, w, sc, live, first)
                      : down<kM, 1, A8, FH, MC, PK, 1, OV>(q, s, w, sc, live, first);
  };
  if constexpr (!A8) {  // TP4's 160 columns per card come in 32-k quarter blocks
    if (s.tp && moe_tp_piece(s.inter_local()) == kQuarter) {
      if (dks < 2 && rows >= kDownPairMinRows) return down<kM, 1, A8, FH, MC, kQuarter, 2, OV>(q, s, w, sc, live, first);
      return by_ks(std::integral_constant<int, kQuarter>{});
    }
  }
  return by_ks(std::integral_constant<int, kHalf>{});
}
// gate_up / down over a 64-row step's routed slots (split_slots): the main launch, then the overflow launch when the cap
// leaves slots out. Returns the main launch's event.
template <int kM>
sycl::event gate_up_slots(sycl::queue &q, const MoeShape &s, const bf16 *x, const bf16 *xr, const MoeWeights &w, const MoeScratch &sc, int ks, int live,
                          const SlotSplit &split) {
  const sycl::event main = gate_up_ks<kM, false>(q, s, x, xr, w, sc, ks, split.main);
  if (split.overflow) gate_up_ks<kM, false, kM, true>(q, s, x, xr, w, sc, ks, live, split.main);
  return main;
}
template <int kM>
sycl::event down_slots(sycl::queue &q, const MoeShape &s, const MoeWeights &w, const MoeScratch &sc, int dks, int live, int rows, const SlotSplit &split) {
  const sycl::event main = down_ks<kM, false>(q, s, w, sc, dks, split.main, rows);
  if (split.overflow) down_ks<kM, false, false, kM, true>(q, s, w, sc, dks, live, rows, split.main);
  return main;
}
}  // namespace

namespace {
// Launches 2 and 3 of the four-card sum in three launches (mailbox_esimd.hpp). hold: [rows][H] fp32, each item's own sum
// from launch 1; launch 2 leaves the pair's sum there for launch 3. The slots and the additions are quad_sum's.
sycl::event combine_quad_rest(sycl::queue &q, int H, int rows, float *hold, const MoeWire &wire, int parity, bf16 *out) {
  constexpr int C = kCombineCols;
  const int chunks = H / C;
  const mail::QuadPeers qp = mail::quad_peers(wire.quad);
  const size_t hop_words = pair_hop_words(H);
  const uint64_t wait_cycles = wire.wait_cycles;
  uint32_t *error = wire.error;
  const sycl::nd_range<2> range({static_cast<size_t>(rows), static_cast<size_t>(chunks)}, {1, static_cast<size_t>(chunks % 8 == 0 ? 8 : 1)});
  q.parallel_for<MoeQuadPairK>(range, [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
    const int r = static_cast<int>(it.get_global_id(0)), c0 = static_cast<int>(it.get_global_id(1)) * C;
    const size_t at = pair_slot_at(parity, r, H, c0);
    float *h = hold + static_cast<size_t>(r) * H + c0;
    esimd::simd<uint32_t, C> got = mail::mail_take_words<C>(qp.own + at, kMoeMailEmpty, wait_cycles, error, mail::kNanWord);
    const esimd::simd<float, C> pair = esimd::block_load<float, C>(h) + esimd::simd<float, C>(got.template bit_cast_view<float>().read());
    pair.copy_to(h);
    mail::quad_send2<C>(pair, qp, at, hop_words, kMoeMailEmpty);
  });
  if (qp.hops == kOctHops) {
    q.parallel_for<class MoeOctQuadK>(range, [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
      const int r = static_cast<int>(it.get_global_id(0)), c0 = static_cast<int>(it.get_global_id(1)) * C;
      const size_t at = pair_slot_at(parity, r, H, c0);
      float *h = hold + static_cast<size_t>(r) * H + c0;
      const esimd::simd<float, C> pair = esimd::block_load<float, C>(h);
      const esimd::simd<float, C> quad = mail::quad_take2<C>(pair, qp, at, hop_words, kMoeMailEmpty, wait_cycles, error);
      quad.copy_to(h);
      mail::quad_send3<C>(quad, qp, at, hop_words, kMoeMailEmpty);
    });
    return q.parallel_for<class MoeOctFinishK>(range, [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
      const int r = static_cast<int>(it.get_global_id(0)), c0 = static_cast<int>(it.get_global_id(1)) * C;
      const size_t at = pair_slot_at(parity, r, H, c0);
      const esimd::simd<float, C> quad = esimd::block_load<float, C>(hold + static_cast<size_t>(r) * H + c0);
      const esimd::simd<bf16, C> o = mail::quad_take3<C>(quad, qp, at, hop_words, kMoeMailEmpty, wait_cycles, error);
      o.copy_to(out + static_cast<size_t>(r) * H + c0);
    });
  }
  return q.parallel_for<MoeQuadFinishK>(range, [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
    const int r = static_cast<int>(it.get_global_id(0)), c0 = static_cast<int>(it.get_global_id(1)) * C;
    const size_t at = pair_slot_at(parity, r, H, c0);
    const esimd::simd<float, C> pair = esimd::block_load<float, C>(hold + static_cast<size_t>(r) * H + c0);
    const esimd::simd<bf16, C> o = mail::quad_take2<C>(pair, qp, at, hop_words, kMoeMailEmpty, wait_cycles, error);
    o.copy_to(out + static_cast<size_t>(r) * H + c0);
  });
}
// The four-card combine: quad_sum's one launch, or the three launches from mail::quad_split's item count for a model with
// IQ experts (glm53, deepseek41: MoeShape::iq is the same on every card, so every card takes the same form) at the
// [slot][row] partial. The three keep each item's sum in the partial's shared-expert rows (the combine is their last
// reader in a step). The other models keep quad_sum's one launch.
template <int kM>
sycl::event combine_quad(sycl::queue &q, const MoeShape &s, int rows, const MoeScratch &sc, const MoeWire &wire, int parity, bf16 *out) {
  if constexpr (!kRankedScratch<kM>) {
    if (s.iq && mail::quad_split(rows, static_cast<size_t>(rows) * (s.hidden / kCombineCols))) {
      combine<kM, CombineSum::quad1>(q, s, rows, sc, wire, parity, out);
      return combine_quad_rest(q, s.hidden, rows, sc.partial + static_cast<size_t>(kM) * s.topk * kM * s.hidden, wire, parity, out);
    }
  }
  return combine<kM, CombineSum::quad>(q, s, rows, sc, wire, parity, out);
}
// The combine with the step's sum: local (one card), the owner sum, the four-card or the two-card wire. Or no launch:
// the caller's next mixer runs it (MoeScratch::pending, moe_combine_norm).
template <int kM>
sycl::event combine_by_wire(sycl::queue &q, const MoeShape &s, int rows, const MoeScratch &sc, const MoeWire *wire, int parity, bf16 *out) {
  if (sc.pending) {
    *sc.pending = MoeCombine{rows, s.hidden, s.topk, sc.route, sc.partial, wire, parity, out};
    return {};
  }
  if (!wire) return combine<kM, CombineSum::local>(q, s, rows, sc, MoeWire{}, 0, out);
  if (wire->owner.on() && wire->copy.on() && sc.acc && rows >= kOwnerCopyMinRows) {  // the owner sum by copies
    combine<kM, CombineSum::fp32>(q, s, rows, sc, MoeWire{}, 0, out);
    PairWire pw;
    pw.error = wire->error, pw.wait_cycles = wire->wait_cycles, pw.owner = wire->owner, pw.copy = wire->copy;
    return pair_reduce(q, rows, s.hidden, sc.acc, &pw, parity, out);
  }
  if (wire->owner.on()) return combine<kM, CombineSum::owner>(q, s, rows, sc, *wire, parity & 1, out);
  const auto &quad = wire->quad;
  const bool oct = quad.on() && quad.cards == kWireOctMax && quad.dma.on() && s.hidden <= quad.dma.n_max;
  if (oct || (quad.on() && quad.cards == kWireCardsMax && hop3::policy().quad_bf16(s.hidden))) {
    PairWire pw;
    pw.error = wire->error, pw.wait_cycles = wire->wait_cycles, pw.quad = quad;
    if (hop3::use_stripes(rows, s.hidden) && (!oct || hop3::policy().rs)) {
      const int H = s.hidden, topk = s.topk;
      const auto *route = sc.route;
      const float *partial = sc.partial;
      return hop3::oct_intra_quad<kM>(q, rows, H, pw, parity, out, [=](int r, int col) SYCL_ESIMD_FUNCTION {
        return combine_terms<kM, mail::kMailMsgWords, kM <= kMoeCpuRows>(route, partial, r, col, H, topk);
      });
    }
    if (oct) {
      MoeScratch sc_dma = sc;
      sc_dma.acc = quad.dma.hold;
      combine<kM, CombineSum::fp32>(q, s, rows, sc_dma, MoeWire{}, 0, out);
      return pair_reduce(q, rows, s.hidden, sc_dma.acc, &pw, parity, out);
    }
  }
  if (wire->quad.on()) return combine_quad<kM>(q, s, rows, sc, *wire, parity & 1, out);
  return combine<kM, CombineSum::pair>(q, s, rows, sc, *wire, parity & 1, out);
}

// The profile's stamp after part n of moe_stamp_parts (MoeScratch::stamps).
inline void stamp_part(sycl::queue &q, const MoeScratch &sc, int n) {
  if (sc.stamps) stamp(q, sc.stamps + n);
}

// The 8-bit experts' gate_up and down (moe_fp8.hpp, moe_i8.hpp) over `live` routed slots. MoeShape::w8_fused: two
// launches, the shared slot's work-groups in front of the routed slots' (its k splits: this file's, ks at most 8).
// Otherwise four: the shared slot by this file's launches (no routed slot), the routed slots by their pair.
template <int kM>
void w8_experts(sycl::queue &q, const MoeShape &s, int rows, int live, const bf16 *x, const MoeWeights &w, const MoeScratch &sc, int ks, int dks,
                MoeEvents &e) {
  auto gate_up = [&](bool shared) {
    return s.i8() ? moe_i8_gate_up(q, s, kM, live, x, w, sc, ks, rows, shared) : moe_fp8_gate_up(q, s, kM, live, x, w, sc, ks, rows, shared);
  };
  auto down = [&](int shared_parts) {
    return s.i8() ? moe_i8_down(q, s, kM, live, w, sc, rows, shared_parts) : moe_fp8_down(q, s, kM, live, w, sc, rows, shared_parts);
  };
  int part = 2;  // after the router and the route
  if (s.w8_fused) {
    e.gate_up = gate_up(true);
    stamp_part(q, sc, part++);
    e.down = down(dks >= 4 ? 4 : dks >= 2 ? 2 : 1);  // down_ks' parts
    stamp_part(q, sc, part++);
    return;
  }
  e.gate_up = gate_up_ks<kM, false>(q, s, x, x, w, sc, ks, 0);
  stamp_part(q, sc, part++);
  e.w8_gate_up = gate_up(false);
  stamp_part(q, sc, part++);
  e.down = down_ks<kM, false>(q, s, w, sc, dks, 0, rows);
  stamp_part(q, sc, part++);
  e.w8_down = down(0);
  stamp_part(q, sc, part++);
}

template <int kM>
MoeEvents decode_shape(sycl::queue &q, const MoeShape &s, int rows, const bf16 *x, const MoeWeights &w, const MoeScratch &sc, const MoeWire *wire,
                       int parity, bf16 *out, int gu_ksplit, int dn_ksplit, const MoeCpuLink *cpu) {
  MoeEvents e;
  const bool fuse8 = s.a8 && s.a8_fuse;
  const MoeCpuLink link = cpu ? *cpu : MoeCpuLink{};
  // At one row the v3 GEMM and subgroup route beat the fused work groups on B70.
  const bool single_ds = rows == 1 && s.route == MoeRouteMode::sqrt_softplus_norm;
  if (!single_ds && !fuse8 && moe_esimd::can_fuse_router_route<kM>(s, rows, w, sc, link)) {
    e.router = moe_esimd::dispatch_fused<kM>(q, s, rows, x, w, sc);
  } else {
    if (fuse8) {  // x's rotate + quantise in the router's launch
      RotQuantJob j;
      j.src = x, j.dst = sc.xq, j.scl = sc.xs, j.rows = kM, j.cols = s.hidden, j.ld = s.hidden, j.rot = s.rot;
      e.router = dense_gemm_rq(q, rows, x, w.router, sc.logits, j);
    } else {
      DenseWeights rw = w.router;
      if (!single_ds && rows <= 8 && s.iq) rw.l2 = DenseL2::stream;
      e.router = dense_gemm(q, rows, x, rw, sc.logits);
    }
    stamp_part(q, sc, 0);
    e.route = route_shape<kM>(q, s, rows, sc.logits, w.router.n, w.blobs, sc.route, sc.hits, x, w.cold, link, w.route_bias);
    stamp_part(q, sc, 1);
  }
  const int ks = gu_ksplit > 0 ? gu_ksplit : kGateUpKSplit;
  // TP4's 160-column quarters read no faster with another split; gate_up ks 4 / 16 are no better than 8.
  const int dks = dn_ksplit > 0 ? dn_ksplit : s.tp && moe_tp_piece(s.inter_local()) == kQuarter ? 1 : kDownKSplit;
  const int HW = std::max(s.inter, s.shared_inter), hrows = kM * s.topk * kM;  // the routed slots x kM rows
  // A 1-2-row step runs the W4A8 gate_up / down at compute shape 2 (the h / partial layout keeps kM rows; rows >= 2
  // are not written), bit-identical to shape 8. Shape 1 (s8 x s4 DPAS repeat count 1, 2 and 3) changed row 0's bits,
  // unexplained, so it is not used. The 32-row shape's h epilogue would need 128 KiB of SLM at k split 8: h by its
  // own launch (rot_quant: the epilogue's bits).
  bool h8g = false;
  if constexpr (kM <= 16) {
    h8g = true;
    if (kM == 4 && fuse8 && s.a8_h_in_gate_up && rows <= 2) {
      e.gate_up = gate_up8g_ks<kM, 2>(q, s, x, w, sc, ks);
      stamp_part(q, sc, 2);
      e.down = down_ks<kM, true, false, 2>(q, s, w, sc, dks);
    } else if (fuse8 && s.a8_h_in_gate_up) {  // x in the router's launch, h in gate_up's epilogue: no extra launch
      e.gate_up = gate_up8g_ks<kM>(q, s, x, w, sc, ks);
      stamp_part(q, sc, 2);
      e.down = down_ks<kM, true>(q, s, w, sc, dks);
    } else {
      h8g = false;
    }
  }
  if (h8g) {
  } else if (fuse8) {  // x quantised by the router's launch; h by its own launch or inside down
    e.gate_up = gate_up_ks<kM, true>(q, s, x, x, w, sc, ks);
    if (s.a8_h_in_down && kM <= 16) {
      stamp_part(q, sc, 2);
      e.down = down_ks<kM, true, true>(q, s, w, sc, dks);
    } else {
      rot_quant<kHalf>(q, s.rot, hrows, s.inter_local(), HW, sc.h, sc.hq, sc.hs);
      stamp_part(q, sc, 2);
      e.down = down_ks<kM, true>(q, s, w, sc, dks);
    }
  } else if (s.a8) {  // x (rotated under rot) -> int8 per 128-group, all kM rows; h likewise per 64-group
    rot_quant<kGroup>(q, s.rot, kM, s.hidden, s.hidden, x, sc.xq, sc.xs);
    e.gate_up = gate_up_ks<kM, true>(q, s, x, x, w, sc, ks);
    rot_quant<kHalf>(q, s.rot, hrows, s.inter_local(), HW, sc.h, sc.hq, sc.hs);
    stamp_part(q, sc, 2);
    e.down = down_ks<kM, true>(q, s, w, sc, dks);
  } else if (s.w8()) {  // 8-bit experts: their own stamps
    w8_experts<kM>(q, s, rows, std::min(rows, kM) * s.topk, x, w, sc, ks, dks, e);
  } else {
    const bf16 *xr = x;
    if (s.rot) {  // the routed experts' input in the rotated basis
      moe_hadamard_rows(q, rows, s.hidden, s.hidden, x, sc.xr, kGroup);
      xr = sc.xr;
    }
    // The step's live slots only (rows x topk; a 1-row step used to launch 4 x topk), and a 1- / 2-row step
    // computes 1 / 2 rows (DPAS repeat count), bit-identical.
    // MoeShape::iq: the routed slots run moe_iq.cpp's launches; gate_up and down below then run the shared slot only
    // (live 0). Pool experts (null blob) are skipped by both, cpu_wait writes their partials as before.
    const int live_r = std::min(rows, kM) * s.topk, live = s.iq ? 0 : live_r;
    IqConfig iq_cfg;
    iq_cfg.hot = 1;  // the route launch above wrote MoeRoute::hot
    if (s.iq) moe_iq_gate_up(q, s, kM, rows, x, w, sc, live_r, iq_cfg);
    // 5-7 rows on the 8-row shape likewise
    const int mc = (kM == 4 && rows <= 2) || (kM == 8 && rows >= 5 && rows <= 7) ? rows : 0;
    bool done = false;
    if constexpr (kM == 4) {
      if (mc == 1) e.gate_up = gate_up_ks<4, false, 1>(q, s, x, xr, w, sc, ks, live), done = true;
      if (mc == 2) e.gate_up = gate_up_ks<4, false, 2>(q, s, x, xr, w, sc, ks, live), done = true;
    } else if constexpr (kM == 8) {
      if (mc == 5) e.gate_up = gate_up_ks<8, false, 5>(q, s, x, xr, w, sc, ks, live), done = true;
      if (mc == 6) e.gate_up = gate_up_ks<8, false, 6>(q, s, x, xr, w, sc, ks, live), done = true;
      if (mc == 7) e.gate_up = gate_up_ks<8, false, 7>(q, s, x, xr, w, sc, ks, live), done = true;
    }
    if (!done) e.gate_up = gate_up_ks<kM, false>(q, s, x, xr, w, sc, ks, live);
    if (s.rot)  // the routed slots' h, this card's inter_local columns ([slot][row][max(inter, shared_inter)])
      moe_hadamard_rows(q, hrows, s.inter_local(), HW, sc.h, sc.h, kHalf);
    stamp_part(q, sc, 2);
    if (s.iq) moe_iq_down(q, s, kM, rows, w, sc, live_r, iq_cfg);
    done = false;
    if constexpr (kM == 4) {
      if (mc == 1) e.down = down_ks<4, false, false, 1>(q, s, w, sc, dks, live, rows), done = true;
      if (mc == 2) e.down = down_ks<4, false, false, 2>(q, s, w, sc, dks, live, rows), done = true;
    } else if constexpr (kM == 8) {
      if (mc == 5) e.down = down_ks<8, false, false, 5>(q, s, w, sc, dks, live, rows), done = true;
      if (mc == 6) e.down = down_ks<8, false, false, 6>(q, s, w, sc, dks, live, rows), done = true;
      if (mc == 7) e.down = down_ks<8, false, false, 7>(q, s, w, sc, dks, live, rows), done = true;
    }
    if (!done) e.down = down_ks<kM, false>(q, s, w, sc, dks, live, rows);
    if (link.mail && !cpu_join(link)) e.cpu_wait = cpu_wait<kM>(q, s, x, w, sc, link);  // The pool's experts into the partials (else: the combine joins them)
  }
  if (!s.w8()) stamp_part(q, sc, 3);
  e.combine = combine_by_wire<kM>(q, s, rows, sc, wire, parity, out);
  return e;
}

// A step of 33-64 rows on the 64-row shape, or of 65-128 rows on the 128-row shape (bf16 x; moe_decode has refused rot,
// a8 and the CPU path). The router runs as dense_gemm's launches; route, gate_up, down and the combine are one launch
// each over the step's unique experts, which is where a wide step saves against two of half its rows (202 against
// 2 x 148 unique experts per layer at 16 streams x 4 rows, recorded routes). gate_up and down launch the capped slot
// grid and an overflow launch each (split_slots); the 8-bit experts (the 64-row shape only) launch every listed slot.
template <int kM>
MoeEvents decode_wide(sycl::queue &q, const MoeShape &s, int rows, const bf16 *x, const MoeWeights &w, const MoeScratch &sc, const MoeWire *wire, int parity,
                      bf16 *out, int gu_ksplit, int dn_ksplit) {
  static_assert(kM > kStepRows32, "decode_wide: the shapes above 32 rows");
  MoeEvents e;
  e.router = dense_gemm(q, rows, x, w.router, sc.logits);
  stamp_part(q, sc, 0);
  e.route = route_shape<kM>(q, s, rows, sc.logits, w.router.n, w.blobs, sc.route, sc.hits, nullptr, nullptr, {}, w.route_bias);
  stamp_part(q, sc, 1);
  const int ks = gu_ksplit > 0 ? gu_ksplit : kGateUpKSplit;
  const int dks = dn_ksplit > 0 ? dn_ksplit : s.tp && moe_tp_piece(s.inter_local()) == kQuarter ? 1 : kDownKSplit;
  const int live = std::min(rows * s.topk, s.per_card());  // the route lists no more slots than the card has experts
  if (s.w8()) {
    w8_experts<kM>(q, s, rows, live, x, w, sc, ks, dks, e);
  } else {
    const SlotSplit split = split_slots(live, rows);
    e.gate_up = gate_up_slots<kM>(q, s, x, x, w, sc, ks, live, split);
    stamp_part(q, sc, 2);
    e.down = down_slots<kM>(q, s, w, sc, dks, live, rows, split);
    stamp_part(q, sc, 3);
  }
  e.combine = combine_by_wire<kM>(q, s, rows, sc, wire, parity, out);
  return e;
}
}  // namespace

MoeEvents moe_decode(sycl::queue &q, const MoeShape &s, int rows, const bf16 *x, const MoeWeights &w, const MoeScratch &sc, const MoeWire *wire,
                     int parity, bf16 *out, int gu_ksplit, int dn_ksplit, const MoeCpuLink *cpu) {
  if (rows < 1 || rows > kMoeRows || rows > s.rows_cap)
    throw std::invalid_argument("moe_decode: " + std::to_string(rows) + " rows, the scratch holds steps of 1.." + std::to_string(std::min(s.rows_cap, kMoeRows)) +
                                " (MoeShape::rows_cap)");
  if (rows > kStepRows32 && (s.rot || s.a8 || (cpu && cpu->mail)))
    throw std::invalid_argument("moe_decode: a step above 32 rows runs bf16 x only (no rot, no a8) and without the CPU path");
  if (s.iq && (!s.tp || s.rot || s.a8 || s.down_bf16 || rows > kStepRows32 || w.iq.gu == IqType::none || w.iq.dn == IqType::none ||
               w.iq.hidden != s.hidden || w.iq.inter != s.inter || w.iq.cards != s.cards))
    throw std::invalid_argument("moe_decode: iq needs tp, no rot / a8 / down_bf16, steps of up to 32 rows and MoeWeights::iq of this shape");
  if (s.rot && !s.a8 && (!sc.xr || s.hidden % kGroup || s.inter_local() % kHalf)) throw std::invalid_argument("moe_decode: rot needs sc.xr and 128 / 64-aligned shapes");
  if (s.a8 && (!s.tp || !sc.xq || !sc.xs || !sc.hq || !sc.hs || s.hidden % kGroup || s.inter_local() % kHalf))
    throw std::invalid_argument("moe_decode: a8 needs tp, sc.xq / xs / hq / hs and 128 / 64-aligned shapes");
  if ((s.cards != 1 && s.cards != 2 && s.cards != kWireCardsMax && s.cards != kWireOctMax) || s.card < 0 || s.card >= s.cards || s.experts % s.cards ||
      s.experts > kMoeMaxExperts || s.topk < 1 || s.topk > kMoeMaxTopk || s.experts % 4)
    throw std::invalid_argument("moe_decode: shape");
  if ((s.cards == kWireCardsMax || s.cards == kWireOctMax) && !s.tp) throw std::invalid_argument("moe_decode: 4/8 cards run the expert TP layout only");
  if (s.hidden % kGroup || s.inter % kGroup || s.shared_inter % (kKCall * s.cards) || (s.shared_inter / kW) % s.cards ||
      s.hidden % kCombineCols)
    throw std::invalid_argument("moe_decode: hidden and inter must be multiples of 128 (shared inter split by 16-k calls)");
  // The router: [experts][hidden] + the shared gate's row E (MoeShape::shared_gate), padded to a multiple of 16 rows
  // (dense_gemm); the logits' row stride is router.n.
  if (w.router.n < s.experts + (s.shared_gate ? 1 : 0) || w.router.k != s.hidden || w.router.kind != DenseKind::bf16)
    throw std::invalid_argument(s.shared_gate ? "moe_decode: router must be bf16 [experts + 1][hidden] (row experts = the shared gate)"
                                              : "moe_decode: router must be bf16 [experts][hidden] (MoeShape::shared_gate false)");
  check_route(s, w.route_bias, w.router.n, "moe_decode");
  if (!(s.act_clamp >= 0.f) || std::isinf(s.act_clamp)) throw std::invalid_argument("moe_decode: act_clamp must be finite and >= 0 (0 = off)");
  if (w.shared_gu.kind != DenseKind::i8 || w.shared_gu.n != 2 * s.shared_w() || w.shared_gu.k != s.hidden ||
      w.shared_down.kind != DenseKind::i8 || w.shared_down.n != s.hidden || w.shared_down.k != s.shared_w())
    throw std::invalid_argument("moe_decode: shared expert must be int8 gate|up [2 si][hidden] and down [hidden][si] (si = MoeShape::shared_w())");
  if (s.shared_split && s.shared_w() % kGroup) throw std::invalid_argument("moe_decode: shared_split needs 128-column cards (shared_inter / cards)");
  if ((s.cards > 1) != (wire != nullptr)) throw std::invalid_argument("moe_decode: a wire is needed exactly with more than one card");
  if (wire && (wire->quad.on() != (s.cards == kWireCardsMax || s.cards == kWireOctMax) || (wire->quad.on() && !wire->quad.complete())))
    throw std::invalid_argument("moe_decode: four cards take the four-card wire (MoeWire::quad, every card's inbox), two cards the pair wire");
  // the owner mailbox holds kOwnerRowsMax rows per card, kPairRows / 4: the quad wire carries a step
  // above kPairRows rows until that capacity grows)
  if (wire && wire->owner.on() && rows > kPairRows)
    throw std::invalid_argument("moe_decode: an owner sum carries steps of up to " + std::to_string(kPairRows) + " rows, got " + std::to_string(rows));
  if (wire && wire->owner.on() && (s.cards != kWireCardsMax || !wire->owner.complete() || wire->owner.card != s.card || rows < kOwnerMinRows))
    throw std::invalid_argument("moe_decode: an owner sum (MoeWire::owner) needs four cards, this card's index, every card's inbox and 4+ rows");
  if (s.tp && s.inter % (kQuarter * s.cards))
    throw std::invalid_argument("moe_decode: tp needs inter a multiple of 32 x cards");
  if (cpu && cpu->mail &&
      (!s.tp || s.rot || s.a8 || !w.cold || !cpu->x || !cpu->y || !cpu->state || (!cpu->no_fallback && s.inter_local() > kWaitHMax) ||
       s.inter_local() % kHalf || s.hidden % 64 || kMoeCpuRows * s.topk > kMoeCpuMax))
    throw std::invalid_argument("moe_decode: the CPU path needs tp, no rot / a8, MoeWeights::cold, the link's buffers, inter_local <= 1024 (unless "
                                "no_fallback) and 8 x topk <= kMoeCpuMax");
  // A cold IQ expert's table entry is a store handle, not an address: no kernel may read it, so the pool takes every one.
  if (cpu && cpu->mail && s.iq && (!cpu->no_fallback || cpu->min_rows != 1 || cpu->min_cold != 1))
    throw std::invalid_argument("moe_decode: IQ experts with the CPU path need MoeCpuLink::no_fallback, min_rows 1 and min_cold 1");
  if (s.w8() && (!s.tp || s.rot || s.a8 || (cpu && cpu->mail) || rows > kStepRows64))
    throw std::invalid_argument("moe_decode: FP8 / int8 experts need tp, no rot / a8, no CPU path and steps of <= 64 rows");
  const int sh = row_shape(rows);
  if (sh == 4) return decode_shape<4>(q, s, rows, x, w, sc, wire, parity, out, gu_ksplit, dn_ksplit, cpu);
  if (sh == 8) return decode_shape<8>(q, s, rows, x, w, sc, wire, parity, out, gu_ksplit, dn_ksplit, cpu);
  if (sh == 16) return decode_shape<16>(q, s, rows, x, w, sc, wire, parity, out, gu_ksplit, dn_ksplit, cpu);
  if (sh == 32) return decode_shape<32>(q, s, rows, x, w, sc, wire, parity, out, gu_ksplit, dn_ksplit, cpu);
  if (sh == kStepRows64) return decode_wide<kStepRows64>(q, s, rows, x, w, sc, wire, parity, out, gu_ksplit, dn_ksplit);
  return decode_wide<kMaxShape>(q, s, rows, x, w, sc, wire, parity, out, gu_ksplit, dn_ksplit);  // 128 rows
}

namespace {
template <int kM, int PER>
sycl::event combine_norm_wire(sycl::queue &q, const MoeCombine &mc, float eps, bf16 *res, const float *inj, int inj_ld, int inj_col, const bf16 *norm_w,
                              bf16 *xn) {
  return mc.wire->quad.on() ? combine_norm<kM, CombineSum::quad, PER>(q, mc, eps, res, inj, inj_ld, inj_col, norm_w, xn)
                            : combine_norm<kM, CombineSum::pair, PER>(q, mc, eps, res, inj, inj_ld, inj_col, norm_w, xn);
}
// By the row shape of moe_decode's launches (the partials' [slot][row] layout).
template <int PER>
sycl::event combine_norm_shape(sycl::queue &q, const MoeCombine &mc, float eps, bf16 *res, const float *inj, int inj_ld, int inj_col, const bf16 *norm_w,
                               bf16 *xn) {
  const int sh = row_shape(mc.rows);
  if (sh == 4) return combine_norm_wire<4, PER>(q, mc, eps, res, inj, inj_ld, inj_col, norm_w, xn);
  if (sh == 8) return combine_norm_wire<8, PER>(q, mc, eps, res, inj, inj_ld, inj_col, norm_w, xn);
  if (sh == 16) return combine_norm_wire<16, PER>(q, mc, eps, res, inj, inj_ld, inj_col, norm_w, xn);
  return combine_norm_wire<32, PER>(q, mc, eps, res, inj, inj_ld, inj_col, norm_w, xn);
}
}  // namespace

bool moe_combine_norm_supported(const HcShape &hs, int rows, const MoeWire *wire) {
  return moe_sum_in_mixer(hs.streams, hs.hidden, rows, sum_wire(wire));
}

sycl::event moe_combine_norm(sycl::queue &q, const MoeCombine &mc, const HcShape &hs, bf16 *res, const float *inj, int inj_ld, int inj_col,
                             const bf16 *norm_w, bf16 *xn) {
  if (!moe_combine_norm_supported(hs, mc.rows, mc.wire) || mc.hidden != hs.hidden)
    throw std::invalid_argument("moe_combine_norm: 4 streams of 2048 or 2560, a step of <= 32 rows, the mailbox sum of two or four cards over hidden");
  if (!mc.route || !mc.partial || !mc.out || !mc.wire->error || mc.topk < 1 || mc.topk > kMoeMaxTopk || !inj || !res || !norm_w || !xn)
    throw std::invalid_argument("moe_combine_norm: the combine's route, partials, out and error word, the injection logits, res, the norm weights and xn");
  if (mc.wire->quad.on() ? !mc.wire->quad.complete() : !mc.wire->inbox || !mc.wire->peer_inbox)
    throw std::invalid_argument("moe_combine_norm: every card's inbox");
  return hs.hidden == 2560 ? combine_norm_shape<320>(q, mc, hs.eps, res, inj, inj_ld, inj_col, norm_w, xn)
                           : combine_norm_shape<256>(q, mc, hs.eps, res, inj, inj_ld, inj_col, norm_w, xn);
}

// ---- host reference -------------------------------------------------------------------------------
namespace {
float bf(float v) { return static_cast<float>(bf16(v)); }
}  // namespace

void moe_route_ref(const MoeShape &s, int rows, const float *x, const MoeRefWeights &w, MoeRefOut &o) {
  const int E = s.experts, H = s.hidden;
  std::vector<float> lg(static_cast<size_t>(rows) * E);
  for (int r = 0; r < rows; ++r)
    for (int e = 0; e < E; ++e) {
      double acc = 0;
      for (int k = 0; k < H; ++k) acc += static_cast<double>(x[static_cast<size_t>(r) * H + k]) * w.router[static_cast<size_t>(e) * H + k];
      lg[static_cast<size_t>(r) * E + e] = static_cast<float>(acc);  // fp32: sigmoid_norm uses it; softmax rounds to bf16 below
    }
  if (s.route_bias && w.route_bias.size() != static_cast<size_t>(E)) throw std::invalid_argument("moe_route_ref: MoeShape::route_bias needs MoeRefWeights::route_bias [experts]");
  moe_route_ref_logits(s, rows, lg.data(), E, s.route_bias ? w.route_bias.data() : nullptr, o);
}

void moe_route_ref_logits(const MoeShape &s, int rows, const float *logits, int ld, const float *route_bias, MoeRefOut &o) {
  const int E = s.experts, K = s.topk;
  if (s.route_bias && !route_bias) throw std::invalid_argument("moe_route_ref_logits: MoeShape::route_bias needs the bias");
  o.ids.assign(static_cast<size_t>(rows) * K, 0);
  o.topw.assign(static_cast<size_t>(rows) * K, 0.f);
  o.logits.assign(static_cast<size_t>(rows) * E, 0.f);
  for (int r = 0; r < rows; ++r) {
    for (int e = 0; e < E; ++e) o.logits[static_cast<size_t>(r) * E + e] = bf(logits[static_cast<size_t>(r) * ld + e]);
    const float *lr = &o.logits[static_cast<size_t>(r) * E];
    if (s.route == MoeRouteMode::sigmoid_norm || s.route == MoeRouteMode::sqrt_softplus_norm) {
      // p = sigmoid(fp32 logit), as llama.cpp; key = p + bias (fp32); the topk largest keys, ties to the lowest id (NaN
      // keys last); w = p / max(sum of the topk p in rank order, floor) * scale. (o.logits stays bf16: the softmax keys.)
      // sqrt_softplus_norm: p = sqrt(softplus(fp32 logit)) (ggml's softplus: l > 20 gives l), w = p / (sum + floor) * scale.
      const bool sq = s.route == MoeRouteMode::sqrt_softplus_norm;
      std::vector<float> p(E);
      std::vector<std::pair<float, int>> v(E);
      for (int e = 0; e < E; ++e) {
        const float l = logits[static_cast<size_t>(r) * ld + e];
        p[e] = sq ? std::sqrt(l > 20.f ? l : std::log1p(std::exp(l))) : 1.f / (1.f + std::exp(-l));
        const float kv = s.route_bias ? p[e] + route_bias[e] : p[e];
        v[e] = {kv == 0.f ? 0.f : kv, e};  // -0 == +0
      }
      std::stable_sort(v.begin(), v.end(), [](const auto &a, const auto &b) {
        const bool an = std::isnan(a.first), bn = std::isnan(b.first);
        if (an != bn) return bn;  // NaN last
        return a.first > b.first;
      });
      if (sq && s.selected_experts)
        for (int j = 0; j < K; ++j) v[j].second = s.selected_experts[static_cast<size_t>(r) * K + j];
      float z = 0.f;
      for (int j = 0; j < K; ++j) z += p[v[j].second];
      const float d = sq && !s.clamp_route_sum ? z + s.route_floor : z < s.route_floor ? s.route_floor : z;
      for (int j = 0; j < K; ++j) {
        o.ids[static_cast<size_t>(r) * K + j] = v[j].second;
        o.topw[static_cast<size_t>(r) * K + j] = p[v[j].second] / d * s.route_scale;
      }
      continue;
    }
    std::vector<std::pair<float, int>> v(E);
    for (int e = 0; e < E; ++e) {
      const float l = lr[e];
      v[e] = {l == 0.f ? 0.f : l, e};  // -0 == +0
    }
    std::stable_sort(v.begin(), v.end(), [](const auto &a, const auto &b) {
      const bool an = std::isnan(a.first), bn = std::isnan(b.first);
      if (an != bn) return bn;  // NaN last
      return a.first > b.first;
    });
    float z = 0.f;
    std::vector<float> ex(K);
    for (int j = 0; j < K; ++j) {
      ex[j] = std::exp(v[j].first - v[0].first);
      z += ex[j];
    }
    for (int j = 0; j < K; ++j) {
      o.ids[static_cast<size_t>(r) * K + j] = v[j].second;
      o.topw[static_cast<size_t>(r) * K + j] = ex[j] / z;
    }
  }
}

void moe_ref(const MoeShape &s, int rows, const float *x, const MoeRefWeights &w, MoeRefOut &o, const MoeRefH *force) {
  moe_route_ref(s, rows, x, w, o);
  o.h.clear();
  const int H = s.hidden, I = s.inter, SI = s.shared_inter, K = s.topk, C = s.cards, per = s.experts / s.cards;
  o.out.assign(static_cast<size_t>(rows) * H, 0.f);
  auto silu = [](float g) { return g / (1.f + std::exp(-g)); };
  // h from the bf16 g and u: MoeShape::act_clamp c > 0 clamps g to <= c and u to [-c, c] first
  const float cl = s.act_clamp;
  auto act = [&](float gb, float ub) {
    if (cl > 0.f) {
      gb = std::min(gb, cl);
      ub = std::min(std::max(ub, -cl), cl);
    }
    return bf(silu(gb) * ub);
  };
  if (s.shared_gate && w.shared_gate.size() != static_cast<size_t>(H)) throw std::invalid_argument("moe_ref: MoeShape::shared_gate needs MoeRefWeights::shared_gate [hidden]");
  // block Hadamard (host), bf16-rounded like the device
  auto hadamard_bf = [](float *v, int len, int n) {
    for (int b = 0; b < len; b += n) {
      float *p = v + b;
      for (int h = 1; h < n; h <<= 1)
        for (int i = 0; i < n; i += h << 1)
          for (int j = i; j < i + h; ++j) {
            const float a = p[j], c = p[j + h];
            p[j] = a + c, p[j + h] = a - c;
          }
      const float sc = n == 64 ? 0.125f : 0.08838834764831845f;
      for (int i = 0; i < n; ++i) p[i] = bf(p[i] * sc);
    }
  };
  for (int r = 0; r < rows; ++r) {
    const float *xr = x + static_cast<size_t>(r) * H;
    std::vector<float> xrot;
    const float *xe = xr;  // the routed experts' input
    if (s.rot) {
      xrot.assign(xr, xr + H);
      hadamard_bf(xrot.data(), H, 128);
      xe = xrot.data();
    }
    float sgate = 1.f;  // MoeShape::shared_gate false: weight 1
    if (s.shared_gate) {
      double sgl = 0;
      for (int k = 0; k < H; ++k) sgl += static_cast<double>(xr[k]) * w.shared_gate[k];
      sgate = 1.f / (1.f + std::exp(-bf(static_cast<float>(sgl))));
    }
    std::vector<float> total(H, 0.f);
    for (int c = 0; c < C; ++c) {
      std::vector<float> p(H, 0.f);
      // Routed: the device's list order, ascending expert id among this card's experts.
      std::vector<int> order;
      for (int rr = 0; rr < rows; ++rr)
        for (int j = 0; j < K; ++j) {
          const int e = o.ids[static_cast<size_t>(rr) * K + j];
          if ((s.tp || e / per == c) && std::find(order.begin(), order.end(), e) == order.end()) order.push_back(e);
        }
      std::sort(order.begin(), order.end());
      for (const int e : order) {
        int slot = -1;
        for (int j = 0; j < K; ++j)
          if (o.ids[static_cast<size_t>(r) * K + j] == e) slot = j;
        if (slot < 0) continue;
        const MoeRefExpert *ex = w.experts.at(e);
        if (!ex) throw std::runtime_error("moe_ref: expert not provided");
        std::vector<float> h(I);
        for (int n = 0; n < I; ++n) {
          double g = 0, u = 0;
          for (int k = 0; k < H; ++k) {
            g += static_cast<double>(xe[k]) * ex->gate[static_cast<size_t>(k) * I + n];
            u += static_cast<double>(xe[k]) * ex->up[static_cast<size_t>(k) * I + n];
          }
          const float gb = bf(static_cast<float>(g)), ub = bf(static_cast<float>(u));
          h[n] = act(gb, ub);
        }
        if (s.rot) hadamard_bf(h.data(), I, 64);  // 64-blocks: each card's TP slice is block-aligned
        o.h[{r, e}] = h;
        if (force) h = force->at({r, e});
        const float wv = o.topw[static_cast<size_t>(r) * K + slot];
        for (int n = 0; n < H; ++n) {
          double y = 0;
          const int k0 = s.tp ? c * I / C : 0, k1 = s.tp ? (c + 1) * I / C : I;  // tp: this card's k slice
          for (int k = k0; k < k1; ++k) y += static_cast<double>(h[k]) * ex->down[static_cast<size_t>(k) * H + n];
          const float yf = s.down_bf16 ? bf(static_cast<float>(y)) : static_cast<float>(y);
          p[n] = std::fma(yf, wv, p[n]);
        }
      }
      // Shared: this card's columns (a fixed 1/C, in 16-column tiles as the device's route).
      const int T = SI / 16, i0 = c * T / C * 16, i1 = (c + 1) * T / C * 16;
      std::vector<float> h(SI, 0.f);
      for (int n = i0; n < i1; ++n) {
        double g = 0, u = 0;
        for (int k = 0; k < H; ++k) {
          g += static_cast<double>(xr[k]) * w.s_gate[static_cast<size_t>(n) * H + k];
          u += static_cast<double>(xr[k]) * w.s_up[static_cast<size_t>(n) * H + k];
        }
        h[n] = act(bf(static_cast<float>(g)), bf(static_cast<float>(u)));
      }
      o.h[{r, -1 - c}] = h;
      if (force) h = force->at({r, -1 - c});
      for (int n = 0; n < H; ++n) {
        double y = 0;
        for (int k = i0; k < i1; ++k) y += static_cast<double>(h[k]) * w.s_down[static_cast<size_t>(n) * SI + k];
        p[n] = std::fma(static_cast<float>(y), sgate, p[n]);
      }
      for (int n = 0; n < H; ++n) total[n] += p[n];
    }
    for (int n = 0; n < H; ++n) o.out[static_cast<size_t>(r) * H + n] = bf(total[n]);
  }
}

}  // namespace xenithium:kernels
