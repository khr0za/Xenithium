// Changed by khr0za.
// Xenithium · how the GDN decode core runs one sequence's 9-16-row verify step (a 16-row draft tree, or the step after
// one), as a pure function of the launch profile and the call. Both forms run the same expressions on the same values in
// the same order, so the choice moves no bit, only how many work-groups a core holds and how many launches the step takes.
// Host-only (no SYCL).
#pragma once

#include <cstdint>

#include "xenithium/rt/launch_profile.hpp"
#include "xenithium/util/cards.hpp"

namespace xenithium::kernels {

enum class GdnCore16Form : uint8_t {
  wide,     // the 16-row tree core: one launch at 256 GRF, 108 KiB of shared memory, one work-group a core
  rows8x2,  // two calls of the 8-row tree core at 128 GRF, 54 KiB each, two work-groups a core (gdn_core.hpp CHUNK)
};

inline constexpr int kGdnXe2SlmBytes = 128 * 1024;
inline constexpr int kGdnCoreItems = 32;  // ESIMD work-items per (segment, value head) work-group: 128 value rows, 4 each
inline constexpr int kGdnCoreDim = 128;   // key / value head dimension
inline constexpr int kGdnCoreWideRows = 16, kGdnCoreChunkRows = 8;  // rows per segment the two forms' instances stage

// Shared local memory of one decode-core work-group staging `rows` rows: the projection stage and the conv rows (both
// 2 x rows x q|k|v x 128), the outputs (rows x 128) and the a / b partials (items x 2 x rows), as floats; gdn_core.hpp
// asserts its own size against this. Neither form keeps a saved state in shared memory.
[[nodiscard]] constexpr int gdn_core_slm_bytes(int rows) {
  const int floats = 2 * (2 * rows * 3 * kGdnCoreDim) + rows * kGdnCoreDim + kGdnCoreItems * 2 * rows;
  return floats * static_cast<int>(sizeof(float));
}
static_assert(gdn_core_slm_bytes(kGdnCoreWideRows) == 110'592 && gdn_core_slm_bytes(kGdnCoreChunkRows) == 55'296);

// Waves of a GDN core launch on a card of profile `p`.
[[nodiscard]] constexpr int64_t gdn_core_waves(const rt::LaunchProfile &p, int slm_bytes, bool grf256, int64_t groups) {
  const int cores = p.xe_cores > 0 ? p.xe_cores : 1;
  const int threads_per_core = (p.xe_cores > 0 ? p.thread_slots / p.xe_cores : rt::kXvePerCore * rt::kXe2ThreadsPerXve) / (grf256 ? 2 : 1);
  const int by_threads = threads_per_core / kGdnCoreItems;
  const int by_slm = slm_bytes > 0 ? kGdnXe2SlmBytes / slm_bytes : by_threads;
  const int per_core = by_threads < by_slm ? by_threads : by_slm;
  const int64_t wave_groups = int64_t{cores} * (per_core > 0 ? per_core : 1);
  return (groups + wave_groups - 1) / wave_groups;
}

// One sequence's verify step as the rule sees it.
struct GdnCore16Call {
  int v_heads = 0;     // value heads of this card: one work-group each
  int segments = 1;    // sequences in the step
  int seg_rows = 0;    // rows of the (largest) segment
  int replay_max = 0;  // the host's bound on the replayed rows (GdnState::accept_max)
};

// The two calls take one sequence's 9-16 rows after a replay of at most 8 rows; anything else has the wide form only.
[[nodiscard]] constexpr bool gdn_core16_chunkable(const GdnCore16Call &c) {
  return c.segments == 1 && c.seg_rows > kGdnCoreChunkRows && c.seg_rows <= kGdnCoreWideRows && c.replay_max <= kGdnCoreChunkRows;
}

// Cards with this many Xe cores or more keep the wide form (on a B70 the two calls measured slower where they do not
// save a wave and mixed where they do).
inline constexpr int kGdnCore16WideFromCores = util::card_by_key("b70")->xe_cores;

// The form of a chunkable call on a card of profile `p`: the two calls where the wide form takes more waves than one
// call of the 8-row form, on cards with fewer cores than a B70.
[[nodiscard]] constexpr GdnCore16Form gdn_core16_form(const rt::LaunchProfile &p, const GdnCore16Call &call) {
  if (!gdn_core16_chunkable(call)) return GdnCore16Form::wide;
  if (p.xe_cores >= kGdnCore16WideFromCores) return GdnCore16Form::wide;
  const int64_t groups = int64_t{call.v_heads} * call.segments;
  const int64_t wide_waves = gdn_core_waves(p, gdn_core_slm_bytes(kGdnCoreWideRows), true, groups);
  const int64_t call_waves = gdn_core_waves(p, gdn_core_slm_bytes(kGdnCoreChunkRows), false, groups);
  return wide_waves > call_waves && call_waves == 1 ? GdnCore16Form::rows8x2 : GdnCore16Form::wide;
}

}  // namespace xenithium::kernels
