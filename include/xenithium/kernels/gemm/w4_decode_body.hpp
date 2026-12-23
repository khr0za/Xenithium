// Changed by khr0za.
// Xenithium · which body a W4 decode GEMM launch runs: the choice w4a16_gemm_rows / _swiglu make for a symmetric g128
// matrix (the zero-point and affine formats have no packed or two-halves body) and a 64-byte aligned A, as a pure
// function of the launch profile and the call. The kernels launch by it, and the sweep tool (blueshift-probe tune) and
// the host tests read the same rule. Host-only (no SYCL).
#pragma once

#include <algorithm>
#include <cstdint>

#include "xenithium/kernels/pack.hpp"
#include "xenithium/kernels/rows.hpp"
#include "xenithium/rt/launch_profile.hpp"

namespace xenithium::kernels {

// Default work-items in flight for the auto k split. The split changes the fp32 order of the group sums.
inline constexpr int kW4MinWorkItems = 1024;
inline constexpr int kW4MaxKSplit = 16;

// The auto k split of an (n, k) matrix for a target of `items` work-items in flight: the smallest power of two that
// reaches the target, at most kW4MaxKSplit and half the 128-k groups (w4a16_auto_ksplit takes the device's target).
[[nodiscard]] constexpr int w4a16_ksplit_for(int n, int k, int items) {
  const int ntiles = n / kW4Width;
  const int groups = k / kW4Group;
  int ks = 1;
  while (ks < kW4MaxKSplit && ntiles * ks < items && ks * 2 <= groups) ks *= 2;
  return ks;
}

enum class W4DecodeBody {
  one_tile,  // one output tile a thread: the 1 / 2 / 4 / 8-row bodies, C16 at 9-16 rows, C32 at 17-32 rows
  packed,  // two output tiles a thread (rt::pairs_into_one_wave), every tile's arithmetic the one-tile form's
  halves16,  // 9-16 rows of a plain call: two 8-row halves a work-group (H16), where both halves fit one wave
};

// One W4 decode GEMM call as its launch sees it.
struct W4DecodeCall {
  int rows = 0;  // live rows, 1..kStepRows32
  int n = 0;  // output columns of the whole matrix (the [gate | up] call: 2 x n_half)
  int k = 0;
  int ksplit = 0;  // the requested k split (> 0: after the auto split); the launch takes w4_launched_ksplit of it
  bool swiglu = false;  // the [gate | up] call with swiglu in its epilogue (w4a16_gemm_rows_swiglu)
  bool rows8_one_launch = true;  // 5-8 plain rows as one 8-row launch (w4a16_rows8_mode, the default), else two
};

// The k splits a launch has instances for: 1, 2, 4, 8, 16 (the largest not above the request and the k groups).
[[nodiscard]] constexpr int w4_launched_ksplit(int ksplit, int k) {
  const int ks = std::min(ksplit, k / kW4Group);
  return ks >= 16 ? 16 : ks >= 8 ? 8 : ks >= 4 ? 4 : ks >= 2 ? 2 : 1;
}

// The packed forms exist for the k splits the dense 27B's near-one-wave launches take.
inline constexpr int kW4PairMaxKSplit = 4;
// The row shapes packed where it measured faster than the one-tile form's two waves (probe mlp35, the 27B's gate | up
// and down at two cards, a B70 held to 1,024 thread slots, 0.70-0.98x where packed): gate | up at 1-4 rows (0.76 /
// 0.96 / 0.87x at 1 / 2 / 4 rows) and 9-12 rows (0.91x); plain at 1-2 rows (0.90 / 0.98x), 5-8 rows (0.86x) and 9-12
// rows (0.70x). Not packed where it was not faster: plain at 3-4 rows (1.00-1.01x), gate | up at 5-8 rows (the rows
// 1-8 body on two tiles 2.4x, C16's 8-row chain on two tiles 1.01x), 13-16 rows (C16 on two tiles 1.6-1.8x).
inline constexpr int kW4PackPlainMaxRows = 2;
inline constexpr int kW4PackGluMaxRows = 4;
inline constexpr int kW4PackC16MaxM2 = 4;  // 9-16 rows: the second DPAS chain's rows (4 = rows 9-12)
inline constexpr int kW4BodyM4Rows = 4;  // the 3-4-row body (kGemmM4Rows)
// The 1-8-row bodies on two tiles a thread gain only while the one-tile launch's second wave would hold at most this
// share of the slots, in percent. Swept with blueshift-probe tune over the 27B's launches on a B70 and on a B70 held to
// 1,280 / 1,024 thread slots: packed ran 0.85-0.99x the one-tile time at 1.06-1.50 waves (the rows-2 o / GDN out at
// 1.25 waves and the two-card q | gate | k | v rows 1-2 at 1.40 excepted, 1.01-1.09x), but 1.02-1.11x at 1.70-1.75
// waves (q | gate | k | v, 1,792 threads on 1,024 slots; the one-card gate | up prompt call, 2,176 on 1,280), where the
// one-tile launch keeps twice the loads in flight. The 9-16-row C16 body gained at every overflow up to 2 waves.
inline constexpr int kW4PackShortRowsMaxSecondWavePct = 60;

// Whether a 1-8-row launch of `threads` one-tile threads packs (given that it pairs into one wave at all).
[[nodiscard]] constexpr bool w4_short_rows_pack(const rt::LaunchProfile &p, int64_t threads) {
  return threads * 100 <= int64_t{p.thread_slots} * (100 + kW4PackShortRowsMaxSecondWavePct);
}

// The second chain's rows of a 9-16-row launch: 4 (rows 9-12) or 8 (rows 13-16).
constexpr int w4_rows16_m2(int rows) { return rows - kStepRows8 <= 4 ? 4 : 8; }

// The body w4a16_gemm_rows (plain) or w4a16_gemm_rows_swiglu runs for `c` on a card of profile `p`.
[[nodiscard]] constexpr W4DecodeBody w4_decode_body(const rt::LaunchProfile &p, const W4DecodeCall &c) {
  const int ks = w4_launched_ksplit(c.ksplit, c.k);
  const int64_t threads = int64_t{c.n / kW4Width} * ks;  // one thread per output tile and k part
  const bool pairs = ks <= kW4PairMaxKSplit && rt::pairs_into_one_wave(p, threads);
  if (c.rows > kStepRows16) return W4DecodeBody::one_tile;  // C32
  if (c.rows > kStepRows8) {
    if (!c.swiglu && 2 * threads <= p.thread_slots) return W4DecodeBody::halves16;
    return pairs && w4_rows16_m2(c.rows) <= kW4PackC16MaxM2 ? W4DecodeBody::packed : W4DecodeBody::one_tile;
  }
  bool has_packed_body = false;
  if (c.swiglu) has_packed_body = c.rows <= kW4PackGluMaxRows;
  else if (c.rows <= kW4BodyM4Rows) has_packed_body = c.rows <= kW4PackPlainMaxRows;
  else has_packed_body = c.rows8_one_launch;  // the 8-row body (C16's 8-row chain on two tiles)
  return pairs && has_packed_body && w4_short_rows_pack(p, threads) ? W4DecodeBody::packed : W4DecodeBody::one_tile;
}

}  // namespace xenithium::kernels
