// Changed by khr0za.
// Xenithium · which body the fused HC up-mix (hc_up_mix) runs: one column tile a work-group, or two (up_mix_pair), as
// a pure function of the launch profile and the call. hc_up_mix launches by it, and the sweep tool (blueshift-probe
// tune) and the host tests read the same rule. Host-only (no SYCL).
#pragma once

#include <cstdint>

#include "xenithium/rt/launch_profile.hpp"

namespace xenithium::kernels {

enum class HcUpMixBody {
  one_tile,  // one 16-column tile a work-group: streams x k parts items
  packed,  // two adjacent tiles a work-group (rt::pairs_into_one_wave), every output's arithmetic the one-tile form's
  // one_tile with the silu A operand formed once per work-group into SLM: the four streams' items of a k part read
  // the same A values, which one_tile forms in each item's registers (four times over); the same values and the same
  // DPAS order, so the same bits
  shared_a,
};

struct HcUpMixCall {
  int rows = 0;  // live rows, 1..32
  int hidden = 0;  // columns of one stream
  int ksplit = 0;  // items per stream sharing the k calls (> 0: after the default)
  int lowrank = 0;  // k of the up GEMM (the A operand's columns); 0 leaves shared_a out (probe tune's packing sweep)
};

inline constexpr int kHcUpMixTileCols = 16;  // columns per tile
inline constexpr int kHcUpMixStreams = 4;  // the fused up-mix is built for 4 streams
// Default k split of the fused up-mix: one k split for every row count, so batch invariance holds.
inline constexpr int kHcUpMixKSplit = 2;
// The packed up-mix up to this row shape, where it measured faster than the one-tile form's two waves (probe hc,
// Flash-Next's mixers on real weights, a B70 held to 1,024 thread slots: the up-mix kernel 0.69x at 1 row, 0.68x at 8
// rows; at the 16-row shape, two 8-row halves a tile, 1.07x).
inline constexpr int kHcUpMixPackMaxRows = 8;
// The shared A operand lives in the k parts' SLM region (the parts are stored after the last DPAS reads A), so it
// adds no SLM: rows x lowrank bf16 fit in streams x k split x rows x 16 fp32, lowrank <= 256 at the default k split.
// Qwen4-35B-A3B's 256 fits; Flash-Next's 320 runs one_tile.
inline constexpr int kHcUpMixSharedAMaxLowrank =
    kHcUpMixStreams * kHcUpMixKSplit * kHcUpMixTileCols * static_cast<int>(sizeof(float) / sizeof(uint16_t));
// The shared A operand from this many live rows, the 16- and 32-row shapes (probe hc, Qwen4-35B-A3B's mixers on real
// weights, a B70, the up-mix kernel: 8.53 -> 7.60 us at 12 rows, 8.64 -> 7.66 at 16, 21.38 -> 11.23 at 24, 21.73 ->
// 11.55 at 32; slower on the 4- and 8-row shapes: 6.08 -> 6.40 us at 1 row, 6.36 -> 6.73 at 8).
inline constexpr int kHcUpMixSharedAMinRows = 9;

// The threads of a one-tile launch: one per (tile, stream, k part).
[[nodiscard]] constexpr int64_t hc_up_mix_threads(const HcUpMixCall &c) { return int64_t{c.hidden / kHcUpMixTileCols} * kHcUpMixStreams * c.ksplit; }

[[nodiscard]] constexpr HcUpMixBody hc_up_mix_body(const rt::LaunchProfile &p, const HcUpMixCall &c) {
  const bool default_split = c.ksplit == kHcUpMixKSplit;
  const bool packable = c.rows <= kHcUpMixPackMaxRows && default_split;
  if (packable && rt::pairs_into_one_wave(p, hc_up_mix_threads(c))) return HcUpMixBody::packed;
  const bool a_fits = c.lowrank > 0 && c.lowrank <= kHcUpMixSharedAMaxLowrank;
  return default_split && a_fits && c.rows >= kHcUpMixSharedAMinRows ? HcUpMixBody::shared_a : HcUpMixBody::one_tile;
}

}  // namespace xenithium::kernels
