// Changed by khr0za.
// Xenithium · where the 8-row GDN tree core keeps a draft tree's only saved state, as a pure function of the launch
// profile and the call. Both forms store and load the same floats, so the choice moves no bit, only how many work-groups
// a core holds: the shared-memory form reserves 64 KiB on every launch of the instance (118 KiB total, one work-group
// per Xe core), while tree_S keeps SLM at 54 KiB (two work-groups per Xe core).
// Host-only (no SYCL).
#pragma once

#include <cstdint>

#include "xenithium/kernels/linear_attention/gdn_core16_form.hpp"
#include "xenithium/rt/launch_profile.hpp"

namespace xenithium::kernels {

enum class GdnTree8Save : uint8_t {
  slm,     // in shared local memory: 118 KiB a work-group, one a core (the form the core was tuned with)
  tree_s,  // in tree_S like every other saved state: 54 KiB, two work-groups a core
};

// One value head's saved state (128 x 128 floats) in the shared-memory form.
inline constexpr int kGdnTree8SaveSlmBytes = kGdnCoreDim * kGdnCoreDim * static_cast<int>(sizeof(float));

// The work-group's shared local memory in `form`; gdn_core.hpp asserts its own size against this.
[[nodiscard]] constexpr int gdn_tree8_slm_bytes(GdnTree8Save form) {
  return gdn_core_slm_bytes(kGdnCoreChunkRows) + (form == GdnTree8Save::slm ? kGdnTree8SaveSlmBytes : 0);
}
static_assert(gdn_tree8_slm_bytes(GdnTree8Save::slm) == 120'832 && gdn_tree8_slm_bytes(GdnTree8Save::tree_s) == 55'296);

// A tree step on the 8-row core as the rule sees it.
struct GdnTree8Call {
  int v_heads = 0;   // value heads of this card: one work-group each per segment
  int segments = 1;  // sequences in the step
};

// The form of an 8-row tree step on a card of profile `p`: the shared-memory form unless tree_S runs the step's
// work-groups in fewer waves. On a B70 (32 cores) that is from 33 work-groups: 27B one-card 48 heads always, two-card
// 24 heads from two sequences a step. A tie of waves keeps slm.
[[nodiscard]] constexpr GdnTree8Save gdn_tree8_save(const rt::LaunchProfile &p, const GdnTree8Call &call) {
  const int64_t groups = int64_t{call.v_heads} * call.segments;
  const int64_t slm_waves = gdn_core_waves(p, gdn_tree8_slm_bytes(GdnTree8Save::slm), false, groups);
  const int64_t tree_s_waves = gdn_core_waves(p, gdn_tree8_slm_bytes(GdnTree8Save::tree_s), false, groups);
  return tree_s_waves < slm_waves ? GdnTree8Save::tree_s : GdnTree8Save::slm;
}

}  // namespace xenithium::kernels
