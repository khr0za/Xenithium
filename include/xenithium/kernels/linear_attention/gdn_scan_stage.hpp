// Xenithium · how the GDN prompt scan's state kernel (gdn_scan) stages a chunk's blocks in shared local memory, as a
// pure function of the launch profile and the call's value heads. Both forms compute every value the same way: the
// 64 KB form reads Kt's lo half through L1 where the 80 KB form stages it, so the choice moves no bit, only how many
// work-groups (one per value head) a core holds. gdn_scan launches by it; the host tests and the sweep tool
// (xenithium-probe tune) read the same rule. Host-only (no SYCL).
#pragma once

#include <array>
#include <cstdint>
#include <span>

#include "xenithium/rt/launch_profile.hpp"
#include "xenithium/rt/occupancy.hpp"

namespace xenithium::kernels {

enum class GdnScanStage : uint8_t {
  slm80,  // Wk^T, Qg^T, Kt hi and lo, M^T staged: 80 KB, one work-group a core (the form the kernel was tuned with)
  slm64,  // Kt lo read through L1 instead: 64 KB, two work-groups a core
};

inline constexpr int kGdnScanItems = 16;  // ESIMD work-items (hardware threads) per work-group: one per 8 value rows
inline constexpr int kGdnScanBlockBytes = 512;  // one staged bf16 DPAS B block
inline constexpr int kGdnScanOutBytes = 2 * 16 * 128 * 2;  // two [16 rows][128] bf16 output tiles after the blocks
inline constexpr rt::Grf kGdnScanGrf = rt::Grf::k256;  // the state kernel runs in the 256-GRF library

// Blocks a work-group stages per chunk: Wk^T, Qg^T, Kt hi, M^T (112), plus Kt lo (32) in the 80 KB form.
[[nodiscard]] constexpr int gdn_scan_staged_blocks(GdnScanStage stage) { return stage == GdnScanStage::slm80 ? 144 : 112; }

// The work-group's shared local memory: the staged blocks, then the output tiles.
[[nodiscard]] constexpr int gdn_scan_slm_bytes(GdnScanStage stage) { return gdn_scan_staged_blocks(stage) * kGdnScanBlockBytes + kGdnScanOutBytes; }
static_assert(gdn_scan_slm_bytes(GdnScanStage::slm80) == 80 * 1024 && gdn_scan_slm_bytes(GdnScanStage::slm64) == 64 * 1024);

// The state kernel's launch with `stage` for `v_heads` value heads a card: a work-group per head.
[[nodiscard]] constexpr rt::LaunchShape gdn_scan_launch(GdnScanStage stage, int v_heads) {
  return {.group = {.threads = kGdnScanItems, .slm_bytes = gdn_scan_slm_bytes(stage), .grf = kGdnScanGrf}, .groups = v_heads};
}

// The forms, the one the kernel was tuned with first (a tie of waves keeps it), in the order of the form names
// XEN_LAUNCH_FORMS takes (rt::kGdnScanStageFormNames).
inline constexpr std::array kGdnScanStages = {GdnScanStage::slm80, GdnScanStage::slm64};
static_assert(kGdnScanStages.size() == rt::launch_rule_info(rt::LaunchRule::gdn_scan_stage).forms.size());

// The staging gdn_scan takes for `v_heads` value heads a card on a card of profile `p`: the 80 KB form unless the
// 64 KB form, two work-groups a core, runs the heads in fewer waves. On a B70 (32 cores) that is 33 heads or more: the
// one-card dense 27B and Flash-Next (48 heads); Qwen4-35B-A3B's 32 heads and every two- and four-card setup keep
// 80 KB. On 20 cores (B65, B60) from 21 heads: Qwen4-35B-A3B at one card, 32 heads in one wave instead of two.
// XEN_LAUNCH_FORMS=gdn-scan-stage=<form> forces a form (p.forced).
[[nodiscard]] constexpr GdnScanStage gdn_scan_stage(const rt::LaunchProfile &p, int v_heads) {
  if (const auto f = p.forced.forced(rt::LaunchRule::gdn_scan_stage)) return kGdnScanStages[*f];
  return rt::fewest_waves<GdnScanStage>(p, std::span{kGdnScanStages}, [v_heads](GdnScanStage s) { return gdn_scan_launch(s, v_heads); });
}

}  // namespace xenithium::kernels
