// Xenithium · the qwen38 arch's settings profile (Flash-Next MoE): its cards, expert tiering, drafters (the MTP layer
// and the DFlash 2 block drafter), the QSA prompt attention, and the refusals its backend makes itself.
#pragma once

#include <cstdint>

#include "xenithium/model/config.hpp"
#include "xenithium/settings/profile.hpp"

namespace xenithium::arch::qwen38 {

// cfg = nullptr: the arch without a checkpoint (tests, a model not chosen yet); with one, the routed experts in all.
[[nodiscard]] settings::Profile settings_profile(const model::ModelConfig *cfg);

// The refusals serve.cpp makes itself (they need the checkpoint, the drafter's config, the plan or the device).
enum class BackendRule : uint8_t {
  mtp_self,  // --mtp self on a checkpoint without the MTP layer
  qsa_prefill_rows,  // --qsa-prefill-rows off the kernel's batch
  qsa_prefill_xmx,  // --qsa-prefill xmx on a shape its kernel is not built for
  drafter_not_dflash2,  // --drafter-model's config.json does not name DFlash 2
  drafter_other_target,  // a drafter for another target
  experts,  // the expert options against the cards
  mtp_depth,  // the MTP depth past the adapter's
  tp_split,  // an uneven split of the routed experts with a checkpoint or options it does not run with
};
[[nodiscard]] const settings::Rule &backend_rule(BackendRule r);

}  // namespace xenithium::arch::qwen38
