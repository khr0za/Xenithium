// Changed by khr0za.
// Xenithium · where the 8-row GDN tree core keeps a draft tree's only saved state, as a pure function of the launch
// profile and the call. A branch row's parent state is saved when its first child starts and restored for the next
// child: with several saved rows always in GdnState::tree_S; with one (aux bit 48, rows.hpp) either in the
// work-group's shared local memory or in tree_S as well. Both forms store and load the same floats, so the choice moves
// no bit, only how many work-groups a core holds: the shared-memory form reserves the 64 KiB on every launch of the
// instance, trees without that save included. gdn_decode launches by it; the host tests read the same rule.
// Host-only (no SYCL).
#pragma once

#include <array>
#include <cstdint>
#include <span>

#include "xenithium/kernels/linear_attention/gdn_core16_form.hpp"
#include "xenithium/rt/launch_profile.hpp"
#include "xenithium/rt/occupancy.hpp"

namespace xenithium::kernels {

enum class GdnTree8Save : uint8_t {
  slm,  // in shared local memory: 118 KiB a work-group, one a core (the form the core was tuned with)
  tree_s,  // in tree_S like every other saved state: 54 KiB, two work-groups a core
};

// One value head's saved state (128 x 128 floats) in the shared-memory form.
inline constexpr int kGdnTree8SaveSlmBytes = kGdnCoreDim * kGdnCoreDim * static_cast<int>(sizeof(float));

// The work-group's shared local memory in `form`: the 8-row core's stage, conv rows, outputs and a / b partials
// (gdn_core_slm_bytes), plus the saved state in the shared-memory form; gdn_core.hpp asserts its own size against this.
[[nodiscard]] constexpr int gdn_tree8_slm_bytes(GdnTree8Save form) {
  return gdn_core_slm_bytes(kGdnCoreChunkRows) + (form == GdnTree8Save::slm ? kGdnTree8SaveSlmBytes : 0);
}
static_assert(gdn_tree8_slm_bytes(GdnTree8Save::slm) == 120'832 && gdn_tree8_slm_bytes(GdnTree8Save::tree_s) == 55'296);

// A tree step on the 8-row core as the rule sees it.
struct GdnTree8Call {
  int v_heads = 0;  // value heads of this card: one work-group each per segment
  int segments = 1;  // sequences in the step
};

// The 8-row tree core's launch in `form` for `call`.
[[nodiscard]] constexpr rt::LaunchShape gdn_tree8_launch(GdnTree8Save form, const GdnTree8Call &call) {
  return {.group = {.threads = kGdnCoreItems, .slm_bytes = gdn_tree8_slm_bytes(form), .grf = rt::Grf::k128},
          .groups = int64_t{call.v_heads} * call.segments};
}

// The forms, the one the core was tuned with first (a tie of waves keeps it), in the order of the form names
// XEN_LAUNCH_FORMS takes (rt::kGdnTree8SaveFormNames).
inline constexpr std::array kGdnTree8SaveForms = {GdnTree8Save::slm, GdnTree8Save::tree_s};
static_assert(kGdnTree8SaveForms.size() == rt::launch_rule_info(rt::LaunchRule::gdn_tree8_save).forms.size());

// The form of an 8-row tree step on a card of profile `p`: the shared-memory form unless tree_S runs the step's
// work-groups in fewer waves. On a B70 (32 cores) that is from 33 work-groups: the dense 27B's two-card 24 value heads
// from two sequences a step, its one-card 48 heads always, Flash-Next's four-card 12 heads from three. On 20 cores (B65,
// B60) from 21, on 16 (B50) from 17: the two-card 27B at one sequence too. Measured on a B70 (one core call, us, slm ->
// tree_s): 24 heads x 2 sequences 65.6 -> 41.8, x 4 99.7 -> 82.4; 48 x 1 72.1 -> 46.4, x 4 203.9 -> 134.6; at 24 x 1,
// one wave either way, -1.7 % .. +0.4 % by tree shape, so a tie keeps the shared-memory form.
// XEN_LAUNCH_FORMS=gdn-tree8-save=<form> forces a form (p.forced).
[[nodiscard]] constexpr GdnTree8Save gdn_tree8_save(const rt::LaunchProfile &p, const GdnTree8Call &call) {
  if (const auto f = p.forced.forced(rt::LaunchRule::gdn_tree8_save)) return kGdnTree8SaveForms[*f];
  return rt::fewest_waves<GdnTree8Save>(p, std::span{kGdnTree8SaveForms}, [&call](GdnTree8Save f) { return gdn_tree8_launch(f, call); });
}

}  // namespace xenithium::kernels
