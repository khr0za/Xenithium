// Xenithium · the vision encoder's attention on the matrix units (xenithium/kernels/encoder/vit.hpp,
// vit_attention_xmx): one image's bidirectional attention, flash-style, every query row over all `seq` tokens of its
// head, head_dim 72.
//
// Both products run TRANSPOSED on the DPAS, so that the operand a work-item keeps in registers is the wide one (B, 16
// columns = 16 query rows) and the operand streamed from SLM is the narrow one (A, 8 rows x 16 k):
//   s^T [token][query row] = K [8 tokens][16 dims] x Q^T [16 dims][16 query rows]
//   o^T [dim][query row]  += V^T [8 dims][16 tokens] x P^T [16 tokens][16 query rows]  (9 calls per 16 tokens)
// A lane is a query row in every register, so the softmax is vertical: no horizontal reductions, 16 rows at once.
// head_dim 72 is 4.5 k-steps of q.k. The half step's 8 dims of tokens t and t + 8 share ONE A operand (k 0..7: token
// t, k 8..15: token t + 8) read against two B operands holding the 8 dims of Q^T in their low / high k half, the other
// half zero: no padding bytes are streamed.
//
// Work-group = 32 items x 16 query rows of one head. Per tile of 128 tokens the group stages the head's K rows and V^T
// into SLM once (K as stored; V^T from the VNNI-transformed 2D load, dword-transposed), then every item runs its 16
// rows over the tile, a softmax step of 16 tokens at a time. The kernel is bound by the SLM bytes its items read (16
// flops per byte), then by the staging; the next tile's rows are prefetched while this one computes.
//
// An item holds Q^T (48 registers), o^T (72) and a step's K and V^T operands (36 each) at once: every loop below is
// shaped to stay inside 256 registers (a softmax step is a loop body, not unrolled over the tile; staging loads and
// stores a unit at a time; the softmax works a token at a time). A spill lands in the softmax steps: 256 bytes of it
// measured -23 %.
// Its own TU at 256 GRF (xenithium_kernels_xl).
#include <sycl/ext/intel/esimd.hpp>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>

#include "xenithium/kernels/encoder/vit.hpp"

namespace xenithium::kernels {
class VitAttnXmxK;
namespace {

namespace esimd = sycl::ext::intel::esimd;
namespace xmx = esimd::xmx;
using bf16 = vit_bf16;

constexpr int kHd = 72;                                  // the head_dim the DPAS call structure below is written for
constexpr int kLanes = 16;                               // the DPAS execution width on Xe2: query rows per item
constexpr int kDpasK = 16;                               // bf16 elements along k per DPAS call
constexpr int kDpasRows = 8;                             // the largest DPAS repeat count (rows of A)
constexpr int kStepTokens = 2 * kDpasRows;               // tokens per softmax step: two A operands of K
constexpr int kQkFull = kHd / kDpasK;                    // 4 whole k-steps of q.k
constexpr int kQkTailDims = kHd % kDpasK;                // 8 dims in the half step
constexpr int kQkOps = kQkFull + 2;                      // B operands of Q^T: the whole steps, the tail low / high
constexpr int kPvGroups = kHd / kDpasRows;               // 9 A operands of V^T (8 dims each)
constexpr int kVLoads = (kHd + kDpasK - 1) / kDpasK;     // 5 16-dim loads of V per 16 tokens
constexpr int kVTailDims = kHd % kDpasK;                 // 8 dims in the last V load
constexpr int kBOp = kDpasK * kLanes;                    // 256 bf16 of a B operand
constexpr int kAOp = kDpasRows * kDpasK;                 // 128 bf16 of an A operand
constexpr int kKFullBytes = 2 * kAOp * 2;                // 512: a whole k-step of 16 tokens (two A operands)
constexpr int kKTailBytes = kAOp * 2;                    // 256: the half step of 16 tokens (one paired A operand)
constexpr int kKStepBytes = kQkFull * kKFullBytes + kKTailBytes;  // 2,304: K of a softmax step
constexpr int kVGroupBytes = kAOp * 2;                   // 256: V^T of 8 dims x 16 tokens (one A operand)
constexpr int kVStepBytes = kPvGroups * kVGroupBytes;    // 2,304: V^T of a softmax step
constexpr int kStepKeys = kKStepBytes / 2;               // bf16 of a softmax step's K operands
constexpr int kStepValues = kVStepBytes / 2;             // bf16 of a softmax step's V^T operands
constexpr int kSumChains = 4;                            // independent partial sums of a step's 16 p
static_assert(kHd % kDpasRows == 0 && kVTailDims == kDpasRows, "V^T in whole 8-dim groups, the last V load one group");
static_assert(kQkTailDims * 2 == kDpasK, "the half k-step pairs two tokens in one A row");
static_assert(kStepTokens == kLanes, "P^T of one softmax step is one B operand");

// The launch shape, measured on a B70 at 3,072 / 12,288 / 49,152 tokens: 128-token tiles beat 64 by ~7 % (half the
// barriers and staging waits per token) and equal 256; the tile size and the group size change no output bits.
constexpr int kTileTokens = 128;
constexpr int kGroupItems = 32;                          // ESIMD work-groups stay at <= 32 items
constexpr int kTileSteps = kTileTokens / kStepTokens;
static_assert(kTileTokens % kStepTokens == 0, "tiles of whole softmax steps");

// SLM of a work-group: the tile's K [step] (4 whole k-steps, then the paired half step), then its V^T [step][group]
constexpr uint32_t kSlmKOff = 0;
constexpr uint32_t kSlmVOff = kTileSteps * kKStepBytes;
constexpr uint32_t kSlmBytes = kSlmVOff + kTileSteps * kVStepBytes;
constexpr int kUnitsPerStep = kQkFull + 1 + kVLoads;     // staging units of a softmax step: one 2D load each
constexpr int kTileUnits = kTileSteps * kUnitsPerStep;
constexpr int kItemUnits = (kTileUnits + kGroupItems - 1) / kGroupItems;  // staging units per item, at most

constexpr double kLog2E = 1.4426950408889634;            // exp(x) = exp2(x log2 e)
constexpr int kLoadAlignBytes = 64;                      // a 2D block load's surface pitch
constexpr int kStoreAlignBytes = 16;                     // a block store's address

// Where one head's q / k / v sit (words = bf16 elements): q in the call's query rows (row 0 = its first; rows past them
// read as zero), k and v in the rows of every token
struct HeadView {
  const uint16_t *q_rows;
  int q_row_words;
  int query_rows;          // rows of q_rows the call owns
  const uint16_t *kv_rows;
  int kv_row_words;
  int q_x, k_x, v_x;       // the head's first word of q in a q row, of k / v in a kv row
  int seq;
  // a 2D load's pitch - 1, bytes
  [[nodiscard]] unsigned q_pitch() const { return static_cast<unsigned>(q_row_words) * 2 - 1; }
  [[nodiscard]] unsigned kv_pitch() const { return static_cast<unsigned>(kv_row_words) * 2 - 1; }
};

// Q^T of 16 query rows from `row` on, as B operands [dim pair][query row]: the whole k-steps, then the half step's 8
// dims twice (in the low k half, in the high k half; the other half zero). A transposed dword 2D load of [16 rows][dims]
// is the operand as stored; rows past the call's read as zero.
inline esimd::simd<bf16, kQkOps * kBOp> load_queries(const HeadView &hv, int row) SYCL_ESIMD_FUNCTION {
  esimd::simd<uint32_t, kQkOps * kBOp / 2> qt(0u);
  const uint32_t *base = reinterpret_cast<const uint32_t *>(hv.q_rows + static_cast<size_t>(row) * hv.q_row_words);
  const unsigned last_row = static_cast<unsigned>(hv.query_rows - row - 1);
#pragma unroll
  for (int c = 0; c < kQkFull; ++c)
    qt.template select<kBOp / 2, 1>(c * kBOp / 2) = esimd::load_2d<uint32_t, kDpasK / 2, kLanes, 1, true>(base, hv.q_pitch(), last_row, hv.q_pitch(), (hv.q_x + c * kDpasK) / 2, 0);
  constexpr int kTail = kQkTailDims / 2 * kLanes;  // dwords of the half step
  const esimd::simd<uint32_t, kTail> tail = esimd::load_2d<uint32_t, kQkTailDims / 2, kLanes, 1, true>(base, hv.q_pitch(), last_row, hv.q_pitch(), (hv.q_x + kQkFull * kDpasK) / 2, 0);
  qt.template select<kTail, 1>(kQkFull * kBOp / 2) = tail;
  qt.template select<kTail, 1>((kQkFull + 1) * kBOp / 2 + kTail) = tail;
  return qt.template bit_cast_view<bf16>().read();
}

// A staging unit of a tile: one 2D load of a softmax step's 16 tokens. K: a whole k-step as stored, or the half step
// with tokens t and t + 8 paired in a row. V: a 16-dim (the last: 8-dim) VNNI-transformed load, [token pair][dim]
// dwords, stored dword-transposed as V^T A operands [dim][token pair].
struct StageUnit {
  int step, part;  // part: k-step 0..4 (4 = the half step), then V load 0..4
  explicit StageUnit(int unit) : step(unit / kUnitsPerStep), part(unit % kUnitsPerStep) {}
  [[nodiscard]] bool is_key() const { return part <= kQkFull; }
  [[nodiscard]] int value_load() const { return part - kQkFull - 1; }
  [[nodiscard]] bool in_tile(int tile_tokens) const { return step < kTileSteps && step * kStepTokens < tile_tokens; }
};

inline esimd::simd<uint16_t, kBOp> load_unit(const HeadView &hv, int t0, StageUnit u) SYCL_ESIMD_FUNCTION {
  const uint16_t *tile = hv.kv_rows + static_cast<size_t>(t0) * hv.kv_row_words;
  const unsigned last_row = static_cast<unsigned>(hv.seq - t0 - 1);
  const int y = u.step * kStepTokens;
  esimd::simd<uint16_t, kBOp> raw;
  if (u.is_key()) {
    if (u.part < kQkFull) {
      raw = esimd::load_2d<uint16_t, kDpasK, kStepTokens>(tile, hv.kv_pitch(), last_row, hv.kv_pitch(), hv.k_x + u.part * kDpasK, y);
    } else {
      raw.template select<kQkTailDims * kStepTokens, 1>(0) =
          esimd::load_2d<uint16_t, kQkTailDims, kStepTokens>(tile, hv.kv_pitch(), last_row, hv.kv_pitch(), hv.k_x + kQkFull * kDpasK, y);
    }
  } else if (u.value_load() < kVLoads - 1) {
    raw = esimd::load_2d<uint16_t, kDpasK, kStepTokens, 1, false, true>(tile, hv.kv_pitch(), last_row, hv.kv_pitch(), hv.v_x + u.value_load() * kDpasK, y);
  } else {
    raw.template select<kVTailDims * kStepTokens, 1>(0) =
        esimd::load_2d<uint16_t, kVTailDims, kStepTokens, 1, false, true>(tile, hv.kv_pitch(), last_row, hv.kv_pitch(), hv.v_x + u.value_load() * kDpasK, y);
  }
  return raw;
}

inline void store_key_unit(StageUnit u, esimd::simd<uint16_t, kBOp> raw) SYCL_ESIMD_FUNCTION {
  const uint32_t at = kSlmKOff + static_cast<uint32_t>(u.step * kKStepBytes + u.part * kKFullBytes);
  if (u.part < kQkFull) {
    esimd::slm_block_store<uint16_t, kKFullBytes / 2>(at, raw);
    return;
  }
  // raw [16 tokens][8 dims] -> [8 tokens][dims of token t | dims of token t + 8]
  esimd::simd<uint16_t, kAOp> paired;
#pragma unroll
  for (int t = 0; t < kDpasRows; ++t) {
    paired.template select<kQkTailDims, 1>(t * kDpasK) = raw.template select<kQkTailDims, 1>(t * kQkTailDims);
    paired.template select<kQkTailDims, 1>(t * kDpasK + kQkTailDims) = raw.template select<kQkTailDims, 1>((t + kDpasRows) * kQkTailDims);
  }
  esimd::slm_block_store<uint16_t, kKTailBytes / 2>(at, paired);
}

inline void store_value_unit(StageUnit u, esimd::simd<uint16_t, kBOp> raw) SYCL_ESIMD_FUNCTION {
  const int load = u.value_load();
  const bool tail = load == kVLoads - 1;
  esimd::simd<uint32_t, kBOp / 2> v32 = raw.template bit_cast_view<uint32_t>().read();
#pragma unroll
  for (int half = 0; half < 2; ++half) {
    if (half == 0 || !tail) {
      esimd::simd<uint32_t, kAOp / 2> a;
#pragma unroll
      for (int d = 0; d < kDpasRows; ++d) {
        // the dim's 8 token pairs: every 16th dword of a 16-dim load, every 8th of the 8-dim one
        if (tail) a.template select<kStepTokens / 2, 1>(d * kStepTokens / 2) = v32.template select<kStepTokens / 2, kVTailDims>(d);
        else a.template select<kStepTokens / 2, 1>(d * kStepTokens / 2) = v32.template select<kStepTokens / 2, kDpasK>(half * kDpasRows + d);
      }
      esimd::slm_block_store<uint32_t, kAOp / 2>(kSlmVOff + static_cast<uint32_t>(u.step * kVStepBytes + (load * 2 + half) * kVGroupBytes), a);
    }
  }
}

// An item's share of the tile's staging, a unit at a time: several units' loads held together do not fit beside the
// item's Q^T and o^T.
inline void stage_tile(const HeadView &hv, int t0, int tile_tokens, int item) SYCL_ESIMD_FUNCTION {
#pragma unroll 1
  for (int j = 0; j < kItemUnits; ++j) {
    const StageUnit u(item + j * kGroupItems);
    if (u.in_tile(tile_tokens)) {
      const esimd::simd<uint16_t, kBOp> raw = load_unit(hv, t0, u);
      if (u.is_key()) store_key_unit(u, raw);
      else store_value_unit(u, raw);
    }
  }
}

// The rows the item's staging units of the tile at t0 will load, into the caches: staging otherwise waits on memory
// at every tile.
inline void prefetch_tile(const HeadView &hv, int t0, int tile_tokens, int item) SYCL_ESIMD_FUNCTION {
  constexpr auto to_caches = esimd::properties{esimd::cache_hint_L1<esimd::cache_hint::cached>, esimd::cache_hint_L2<esimd::cache_hint::cached>};
  const uint16_t *tile = hv.kv_rows + static_cast<size_t>(t0) * hv.kv_row_words;
  const unsigned last_row = static_cast<unsigned>(hv.seq - t0 - 1);
#pragma unroll 1
  for (int j = 0; j < kItemUnits; ++j) {
    const StageUnit u(item + j * kGroupItems);
    if (u.in_tile(tile_tokens)) {
      const int x = u.is_key() ? hv.k_x + u.part * kDpasK : hv.v_x + u.value_load() * kDpasK;
      const bool half_width = u.part == kQkFull || u.value_load() == kVLoads - 1;
      if (half_width) esimd::prefetch_2d<uint16_t, kDpasK / 2, kStepTokens>(tile, hv.kv_pitch(), last_row, hv.kv_pitch(), x, u.step * kStepTokens, to_caches);
      else esimd::prefetch_2d<uint16_t, kDpasK, kStepTokens>(tile, hv.kv_pitch(), last_row, hv.kv_pitch(), x, u.step * kStepTokens, to_caches);
    }
  }
}

// A softmax step's K operands from SLM: the whole k-steps [k-step][token][16 dims], then the paired half step
inline esimd::simd<bf16, kStepKeys> load_keys(int step) SYCL_ESIMD_FUNCTION {
  esimd::simd<bf16, kStepKeys> keys;
  const uint32_t at = kSlmKOff + static_cast<uint32_t>(step * kKStepBytes);
#pragma unroll
  for (int c = 0; c < kQkFull; ++c) keys.template select<2 * kAOp, 1>(c * 2 * kAOp) = esimd::slm_block_load<bf16, 2 * kAOp>(at + static_cast<uint32_t>(c * kKFullBytes));
  keys.template select<kAOp, 1>(kQkFull * 2 * kAOp) = esimd::slm_block_load<bf16, kAOp>(at + static_cast<uint32_t>(kQkFull * kKFullBytes));
  return keys;
}

// A softmax step's V^T operands from SLM: [group][dim][16 tokens]
inline esimd::simd<bf16, kStepValues> load_values(int step) SYCL_ESIMD_FUNCTION {
  esimd::simd<bf16, kStepValues> values;
#pragma unroll
  for (int g = 0; g < kPvGroups; ++g)
    values.template select<kAOp, 1>(g * kAOp) = esimd::slm_block_load<bf16, kAOp>(kSlmVOff + static_cast<uint32_t>(step * kVStepBytes + g * kVGroupBytes));
  return values;
}

// s^T [token][query row] of a step's 16 tokens: K x Q^T, the k-steps chained in order (the half step last)
inline esimd::simd<float, 2 * kAOp> scores(esimd::simd<bf16, kQkOps * kBOp> qt, esimd::simd<bf16, kStepKeys> keys) SYCL_ESIMD_FUNCTION {
  esimd::simd<float, kAOp> s_lo(0.f), s_hi(0.f);  // tokens 0..7 / 8..15
#pragma unroll
  for (int c = 0; c < kQkFull; ++c) {
    const esimd::simd<bf16, kBOp> b = qt.template select<kBOp, 1>(c * kBOp);
    const esimd::simd<bf16, kAOp> a_lo = keys.template select<kAOp, 1>(c * 2 * kAOp), a_hi = keys.template select<kAOp, 1>(c * 2 * kAOp + kAOp);
    s_lo = xmx::dpas<8, 8, float, float, bf16, bf16>(s_lo, b, a_lo);
    s_hi = xmx::dpas<8, 8, float, float, bf16, bf16>(s_hi, b, a_hi);
  }
  const esimd::simd<bf16, kAOp> a_tail = keys.template select<kAOp, 1>(kQkFull * 2 * kAOp);
  const esimd::simd<bf16, kBOp> b_lo = qt.template select<kBOp, 1>(kQkFull * kBOp), b_hi = qt.template select<kBOp, 1>((kQkFull + 1) * kBOp);
  s_lo = xmx::dpas<8, 8, float, float, bf16, bf16>(s_lo, b_lo, a_tail);
  s_hi = xmx::dpas<8, 8, float, float, bf16, bf16>(s_hi, b_hi, a_tail);
  esimd::simd<float, 2 * kAOp> s;
  s.template select<kAOp, 1>(0) = s_lo;
  s.template select<kAOp, 1>(kAOp) = s_hi;
  return s;
}

// The running softmax state of an item's 16 query rows and their unnormalised o^T [dim][query row]
struct RowState {
  esimd::simd<float, kLanes> max, sum;
  esimd::simd<float, kPvGroups * kAOp> ot;
};

// One softmax step over s^T (tokens past `live_tokens` are the image's end): the running max and sum move, o^T is
// rescaled when a max moved, and P^T comes back as the P.V B operand (dword (token pair) x 16 + query row). Every
// stage works a token (one register of 16 query rows) at a time, in s's registers: a 16-token temporary would not fit
// beside the step's operands.
inline esimd::simd<bf16, kBOp> softmax_step(esimd::simd<float, 2 * kAOp> s, int live_tokens, float exp2_scale, RowState &st) SYCL_ESIMD_FUNCTION {
  if (live_tokens < kStepTokens) {
#pragma unroll
    for (int t = 0; t < kStepTokens; ++t)
      if (t >= live_tokens) s.template select<kLanes, 1>(t * kLanes) = -INFINITY;
  }
  esimd::simd<float, kLanes> new_max = st.max;
#pragma unroll
  for (int t = 0; t < kStepTokens; ++t) new_max = esimd::max<float, kLanes>(new_max, s.template select<kLanes, 1>(t * kLanes));
  if ((new_max > st.max).any()) {  // a lane whose max stayed is scaled by exp2(0) = 1: the same bits
    esimd::simd<float, kLanes> rescale = esimd::exp2<float, kLanes>((st.max - new_max) * exp2_scale);
    rescale.merge(esimd::simd<float, kLanes>(0.f), st.max == -INFINITY);
    st.sum *= rescale;
#pragma unroll
    for (int d = 0; d < kHd; ++d) st.ot.template select<kLanes, 1>(d * kLanes) *= rescale;
    st.max = new_max;
  }
#pragma unroll
  for (int t = 0; t < kStepTokens; ++t) {
    const esimd::simd<float, kLanes> scaled = (s.template select<kLanes, 1>(t * kLanes) - st.max) * exp2_scale;
    s.template select<kLanes, 1>(t * kLanes) = esimd::exp2<float, kLanes>(scaled);
  }
  if (live_tokens < kStepTokens) {
#pragma unroll
    for (int t = 0; t < kStepTokens; ++t)
      if (t >= live_tokens) s.template select<kLanes, 1>(t * kLanes) = 0.f;
  }
  esimd::simd<float, kSumChains * kLanes> chains(0.f);
  esimd::simd<bf16, kBOp> pt;
#pragma unroll
  for (int t = 0; t < kStepTokens; ++t) {
    const esimd::simd<float, kLanes> p = s.template select<kLanes, 1>(t * kLanes);
    chains.template select<kLanes, 1>((t % kSumChains) * kLanes) += p;
    pt.template select<kLanes, 2>((t / 2) * 2 * kLanes + t % 2) = esimd::simd<bf16, kLanes>(p);
  }
  const esimd::simd<float, kLanes> c0 = chains.template select<kLanes, 1>(0), c1 = chains.template select<kLanes, 1>(kLanes);
  const esimd::simd<float, kLanes> c2 = chains.template select<kLanes, 1>(2 * kLanes), c3 = chains.template select<kLanes, 1>(3 * kLanes);
  st.sum += (c0 + c1) + (c2 + c3);
  return pt;
}

// o^T += V^T x P^T, one call per 8-dim group
inline void accumulate_values(esimd::simd<bf16, kBOp> pt, esimd::simd<bf16, kStepValues> values, RowState &st) SYCL_ESIMD_FUNCTION {
#pragma unroll
  for (int g = 0; g < kPvGroups; ++g) {
    const esimd::simd<bf16, kAOp> vt = values.template select<kAOp, 1>(g * kAOp);
    esimd::simd<float, kAOp> acc = st.ot.template select<kAOp, 1>(g * kAOp);
    acc = xmx::dpas<8, 8, float, float, bf16, bf16>(acc, pt, vt);
    st.ot.template select<kAOp, 1>(g * kAOp) = acc;
  }
}

// An item's 16 rows over the staged tile's tokens. A step's V^T is loaded before its scores (in flight during them
// and the softmax), the next step's K after this step's P.V calls are issued (in flight while they run): of the
// orders that fit the registers this one measured fastest.
inline void attend_tile(esimd::simd<bf16, kQkOps * kBOp> qt, int tile_tokens, float exp2_scale, RowState &st) SYCL_ESIMD_FUNCTION {
  esimd::simd<bf16, kStepKeys> keys = load_keys(0);
  // one softmax step's code, looped: unrolled over the tile, the steps are one long block the allocator spills in
#pragma unroll 1
  for (int step = 0; step * kStepTokens < tile_tokens; ++step) {
    const esimd::simd<bf16, kStepValues> values = load_values(step);
    const esimd::simd<float, 2 * kAOp> s = scores(qt, keys);
    const esimd::simd<bf16, kBOp> pt = softmax_step(s, tile_tokens - step * kStepTokens, exp2_scale, st);
    accumulate_values(pt, values, st);
    if ((step + 1) * kStepTokens < tile_tokens) keys = load_keys(step + 1);
  }
}

// o of the item's live rows: o^T x (1 / sum), transposed back to [query row][dim], bf16
inline void store_rows(RowState &st, int live, bf16 *out, int out_row_words) SYCL_ESIMD_FUNCTION {
  const esimd::simd<float, kLanes> inv = esimd::div_ieee<float, kLanes>(esimd::simd<float, kLanes>(1.f), st.sum);
#pragma unroll
  for (int d = 0; d < kHd; ++d) st.ot.template select<kLanes, 1>(d * kLanes) *= inv;
  constexpr int kHead = (kPvGroups - 1) * kDpasRows;  // 64 dims in one store, the last group in a second
#pragma unroll
  for (int r = 0; r < kLanes; ++r) {
    if (r < live) {
      esimd::simd<float, kHead> lo;
#pragma unroll
      for (int g = 0; g < kPvGroups - 1; ++g) lo.template select<kDpasRows, 1>(g * kDpasRows) = st.ot.template select<kDpasRows, kLanes>(g * kAOp + r);
      const esimd::simd<float, kDpasRows> hi = st.ot.template select<kDpasRows, kLanes>((kPvGroups - 1) * kAOp + r);
      bf16 *dst = out + static_cast<size_t>(r) * out_row_words;
      esimd::block_store<bf16, kHead>(dst, esimd::simd<bf16, kHead>(lo));
      esimd::block_store<bf16, kDpasRows>(dst + kHead, esimd::simd<bf16, kDpasRows>(hi));
    }
  }
}

[[nodiscard]] bool aligned_to(const void *p, int bytes) { return reinterpret_cast<uintptr_t>(p) % static_cast<uintptr_t>(bytes) == 0; }

}  // namespace

bool vit_attention_xmx_takes(int heads, int hd) { return hd == kHd && heads >= 1 && (heads * hd * 2) % kLoadAlignBytes == 0; }

sycl::event vit_attention_xmx(sycl::queue &q, int seq, int heads, int hd, VitRows<const vit_bf16> qr, VitRows<const vit_bf16> kvr, vit_bf16 *o, int row0, int rows) {
  if (!vit_attention_xmx_takes(heads, hd))
    throw std::invalid_argument("vit_attention_xmx: " + std::to_string(heads) + " heads of head_dim " + std::to_string(hd) + " (built for head_dim " + std::to_string(kHd) +
                                " and q rows of whole 64-byte lines; vit_attention takes any)");
  if (seq < 1 || row0 < 0 || rows < 1 || row0 + rows > seq)
    throw std::invalid_argument("vit_attention_xmx: query rows [" + std::to_string(row0) + ", " + std::to_string(row0 + rows) + ") of " + std::to_string(seq) + " tokens");
  const auto whole_lines = [](int row_words) { return (row_words * 2) % kLoadAlignBytes == 0; };
  if (qr.row_words < heads * kHd || kvr.row_words < 2 * heads * kHd || !whole_lines(qr.row_words) || !whole_lines(kvr.row_words))
    throw std::invalid_argument("vit_attention_xmx: q rows of " + std::to_string(qr.row_words) + " and kv rows of " + std::to_string(kvr.row_words) + " words for " +
                                std::to_string(heads) + " heads (at least " + std::to_string(heads * kHd) + " / " + std::to_string(2 * heads * kHd) + ", whole 64-byte lines)");
  if (!aligned_to(qr.data, kLoadAlignBytes) || !aligned_to(kvr.data, kLoadAlignBytes) || !aligned_to(o, kStoreAlignBytes))
    throw std::invalid_argument("vit_attention_xmx: q and kv must be 64-byte aligned and o 16-byte aligned (device allocations are)");
  const int out_row_words = heads * kHd;
  const int group_rows_max = kGroupItems * kLanes;
  const int blocks = (rows + group_rows_max - 1) / group_rows_max;                       // work-groups per head
  const int block_rows = ((rows + blocks - 1) / blocks + kLanes - 1) / kLanes * kLanes;  // balanced, whole items
  const int tiles = (seq + kTileTokens - 1) / kTileTokens;
  const float exp2_scale = static_cast<float>(kLog2E / std::sqrt(static_cast<double>(kHd)));
  const auto *q_words = reinterpret_cast<const uint16_t *>(qr.data), *kv_words = reinterpret_cast<const uint16_t *>(kvr.data);
  const int q_row_words = qr.row_words, kv_row_words = kvr.row_words;
  return q.parallel_for<VitAttnXmxK>(sycl::nd_range<1>(static_cast<size_t>(heads) * blocks * kGroupItems, kGroupItems), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
    esimd::slm_init<kSlmBytes>();
    const int group = static_cast<int>(it.get_group(0)), item = static_cast<int>(it.get_local_id(0));
    // head-major: the groups running together read the same head's K / V
    const int head = group / blocks, block = group % blocks;
    const int first = block * block_rows + item * kLanes;  // of the call's rows
    const int block_end = (block + 1) * block_rows < rows ? (block + 1) * block_rows : rows;
    const int live = block_end - first;  // <= 0: the item only stages
    const HeadView hv{.q_rows = q_words, .q_row_words = q_row_words, .query_rows = rows, .kv_rows = kv_words, .kv_row_words = kv_row_words,
                      .q_x = head * kHd, .k_x = head * kHd, .v_x = (heads + head) * kHd, .seq = seq};
    esimd::simd<bf16, kQkOps * kBOp> qt;
    if (live > 0) qt = load_queries(hv, first);
    RowState st;
    st.max = -INFINITY;
    st.sum = 0.f;
    st.ot = 0.f;
#pragma unroll 1
    for (int w = 0; w < tiles; ++w) {
      const int t0 = w * kTileTokens;
      const int tile_tokens = seq - t0 < kTileTokens ? seq - t0 : kTileTokens;
      esimd::barrier();  // the previous tile's readers are done
      stage_tile(hv, t0, tile_tokens, item);
      esimd::barrier();  // the tile is staged
      if (w + 1 < tiles) prefetch_tile(hv, t0 + kTileTokens, seq - t0 - kTileTokens < kTileTokens ? seq - t0 - kTileTokens : kTileTokens, item);
      if (live > 0) attend_tile(qt, tile_tokens, exp2_scale, st);
    }
    if (live > 0) store_rows(st, live, o + (static_cast<size_t>(first) * heads + head) * kHd, out_row_words);
  });
}

}  // namespace xenithium::kernels
