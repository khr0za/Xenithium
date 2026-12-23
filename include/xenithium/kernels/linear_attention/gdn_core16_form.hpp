// Changed by khr0za.
// Xenithium · how the GDN decode core runs one sequence's 9-16-row verify step (a 16-row draft tree, or the step after
// one), as a pure function of the launch profile and the call. Both forms run the same expressions on the same values in
// the same order (tests/test_gdn.cpp: test_core16_paths compares them bit for bit), so the choice moves no bit, only how
// many work-groups a core holds and how many launches the step takes. gdn_decode launches by it; the host tests read the
// same rule. Host-only (no SYCL).
#pragma once

#include <array>
#include <cstdint>

#include "xenithium/rt/launch_profile.hpp"
#include "xenithium/rt/occupancy.hpp"
#include "xenithium/util/cards.hpp"

namespace xenithium::kernels {

enum class GdnCore16Form : uint8_t {
  wide,  // the 16-row tree core: one launch at 256 GRF, 108 KiB of shared memory, one work-group a core
  rows8x2,  // two calls of the 8-row tree core at 128 GRF, 54 KiB each, two work-groups a core (gdn_core.hpp CHUNK)
};

inline constexpr int kGdnCoreItems = 32;  // ESIMD work-items per (segment, value head) work-group: 128 value rows, 4 each
inline constexpr int kGdnCoreDim = 128;  // key / value head dimension
inline constexpr int kGdnCoreWideRows = 16, kGdnCoreChunkRows = 8;  // rows per segment the two forms' instances stage

// Shared local memory of one decode-core work-group staging `rows` rows: the projection stage and the conv rows (both
// 2 x rows x q|k|v x 128), the outputs (rows x 128) and the a / b partials (items x 2 x rows), as floats; gdn_core.hpp
// asserts its own size against this. Neither form keeps a saved state in shared memory.
[[nodiscard]] constexpr int gdn_core_slm_bytes(int rows) {
  const int floats = 2 * (2 * rows * 3 * kGdnCoreDim) + rows * kGdnCoreDim + kGdnCoreItems * 2 * rows;
  return floats * static_cast<int>(sizeof(float));
}
static_assert(gdn_core_slm_bytes(kGdnCoreWideRows) == 110'592 && gdn_core_slm_bytes(kGdnCoreChunkRows) == 55'296);

// One sequence's verify step as the rule sees it.
struct GdnCore16Call {
  int v_heads = 0;  // value heads of this card: one work-group each
  int segments = 1;  // sequences in the step
  int seg_rows = 0;  // rows of the (largest) segment
  int replay_max = 0;  // the host's bound on the replayed rows (GdnState:accept_max)
};

// The two calls take one sequence's 9-16 rows after a replay of at most 8 rows; anything else has the wide form only.
[[nodiscard]] constexpr bool gdn_core16_chunkable(const GdnCore16Call &c) {
  return c.segments == 1 && c.seg_rows > kGdnCoreChunkRows && c.seg_rows <= kGdnCoreWideRows && c.replay_max <= kGdnCoreChunkRows;
}

// One launch of `form` for `call` (rows8x2: each of its two calls).
[[nodiscard]] constexpr rt::LaunchShape gdn_core16_launch(GdnCore16Form form, const GdnCore16Call &call) {
  const bool wide = form == GdnCore16Form::wide;
  return {.group = {.threads = kGdnCoreItems,
                    .slm_bytes = gdn_core_slm_bytes(wide ? kGdnCoreWideRows : kGdnCoreChunkRows),
                    .grf = wide ? rt::Grf::k256 : rt::Grf::k128},
          .groups = int64_t{call.v_heads} * call.segments};
}

// In the order of the form names XEN_LAUNCH_FORMS takes (rt::kGdnCore16FormNames).
inline constexpr std::array kGdnCore16Forms = {GdnCore16Form::wide, GdnCore16Form::rows8x2};
static_assert(kGdnCore16Forms.size() == rt::launch_rule_info(rt::LaunchRule::gdn_core16).forms.size());

// Cards with this many Xe cores or more keep the wide form: on a B70 (32 cores) the two calls measured slower where
// they do not save a wave and mixed where they do (one decode-core call timed with profiling events, us, wide -> rows8x2,
// after an 8-row replay: 24 value heads, one wave either way: 16-row chain 43.8 -> 75.0, trees 50.2 / 50.4 -> 74.0 / 77.1,
// 9-row chain 33.6 -> 55.3; 48 heads, two waves -> one: 16-row chain 83.3 -> 90.9, trees 96.2 / 97.2 -> 89.6 / 92.1,
// 9-row chain 62.9 -> 66.9).
inline constexpr int kGdnCore16WideFromCores = util::card_by_key("b70")->xe_cores;

// The form of a chunkable call on a card of profile `p`: the two calls where the wide form takes more waves than one
// call of the 8-row form, on cards with fewer cores than a B70. That is a 20-core card (B65, B60) at 21-40 value heads
// (24: the dense 27B at two cards; measured on a B60 by the change's author, 16-row tree steps after a 4- / 7-row
// replay 111.5 / 116.1 -> 85.6 / 87.9 us a layer), a 16-core card (B50) at 17-32. Everything else, and every call
// that is not chunkable, runs wide. XEN_LAUNCH_FORMS=gdn-core16=<form> forces a form on chunkable calls (p.forced).
[[nodiscard]] constexpr GdnCore16Form gdn_core16_form(const rt::LaunchProfile &p, const GdnCore16Call &call) {
  if (!gdn_core16_chunkable(call)) return GdnCore16Form::wide;
  if (const auto f = p.forced.forced(rt::LaunchRule::gdn_core16)) return kGdnCore16Forms[*f];
  if (p.xe_cores >= kGdnCore16WideFromCores) return GdnCore16Form::wide;
  const int64_t wide_waves = rt::waves(p, gdn_core16_launch(GdnCore16Form::wide, call));
  const int64_t call_waves = rt::waves(p, gdn_core16_launch(GdnCore16Form::rows8x2, call));
  return wide_waves > call_waves && call_waves == 1 ? GdnCore16Form::rows8x2 : GdnCore16Form::wide;
}

}  // namespace xenithium::kernels
