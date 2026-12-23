// Xenithium · the qwen35 runtime's settings: the dense Qwen3.8-27B's profile, the part the llama and flint archs (the
// same runtime, src/arch/qwen35/serve.cpp) share with it, and the refusals its backend makes itself.
#pragma once

#include <cstdint>
#include <string_view>

#include "xenithium/model/config.hpp"
#include "xenithium/settings/profile.hpp"

namespace xenithium::arch::qwen35 {

// cfg = nullptr: the arch without a checkpoint (tests, a model not chosen yet).
[[nodiscard]] settings::Profile settings_profile(const model::ModelConfig *cfg);

// How an arch of this runtime runs its steps: what the shared rules depend on.
struct RuntimeShape {
  std::string_view arch{};
  bool drafts = true;  // a drafter (the 27B's MTP layer or a block drafter); llama has none
  bool step_graph_switch = true;  // XEN_STEP_GRAPHS records the decode graphs; flint always replays them
  bool fixed_rows = false;  // 8-row steps and segments whatever XEN_STEP_ROWS / XEN_SEG_ROWS say (flint)
};

// What the runtime is for every arch it serves: its card key and limits, the rules its options share, its declared
// backend refusals. The arch adds its capabilities, its own rules (first) and its tighter forms.
[[nodiscard]] settings::Profile runtime_profile(const RuntimeShape &shape);

// The features this runtime builds for the dense 27B only, refused on its other archs (llama, flint): the int8-v4 KV,
// the int8 wire, oneDNN's attention, page selection, every prefill GEMM on oneDNN, the decode numerics; at most 8 slots.
void refuse_dense27_features(settings::Profile &p);

// The refusals serve.cpp makes itself (they need the checkpoint, the drafter's config, the plan or the device).
enum class BackendRule : uint8_t {
  drafter_not_block,  // --drafter-model's config.json names no block drafter
  drafter_other_target,  // a drafter for another target
  lora_adapter,  // an adapter the runtime cannot serve
  trained_bank,  // an unreadable trained bank
  kv_pool_short,  // a KV pool below one max context after the plan
  decode_w4_unbuilt,  // --decode-w4 a8 on matrices it is not built for
  mtp_depth,  // the MTP depth past the adapter's
  tp_split,  // a split other than even on an arch or card count without one, or an uneven MLP with options it does not run with
};
[[nodiscard]] const settings::Rule &backend_rule(BackendRule r);

}  // namespace xenithium::arch::qwen35
