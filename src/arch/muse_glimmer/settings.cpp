// Changed by khr0za.
// Xenithium · the muse_glimmer arch's settings profile (Muse Glimmer 1.5 on the qwen35 runtime): a block drafter and no
// MTP layer, decode step graphs always on, rotary attention inside its windows only, BF16 or int8 group-32 weights.
#include "xenithium/arch/muse_glimmer/settings.hpp"

#include <algorithm>
#include <vector>

#include "xenithium/arch/qwen35/settings.hpp"

namespace xenithium::arch::muse_glimmer {

namespace st = settings;

namespace {

std::vector<st::Rule> own_rules() {
  const st::Condition block_drafter = st::all_of({st::is("XEN_DRAFTER", "1"), st::set("XEN_DRAFTER_MODEL")});
  return {
      {.id = "step-graphs.always-on", .keys = {"XEN_STEP_GRAPHS"}, .when = st::never(), .why = "muse_glimmer always replays step graphs (XEN_GRAPHS)"},
      {.id = "drafter.needs-block-drafter", .keys = {"XEN_DRAFTER"}, .when = st::set("XEN_DRAFTER_MODEL"),
       .why = "muse_glimmer has no MTP layer: needs a DFlash drafter (XEN_DRAFTER_MODEL)"},
      {.id = "drafter.switches-need-block-drafter", .keys = {"XEN_DRAFTER_DEFER", "XEN_DRAFTER_CUT", "XEN_DRAFT_DEPTHS", "XEN_ADAPTIVE_DEPTH"},
       .when = block_drafter, .why = "needs the DFlash drafter (XEN_DRAFTER on + XEN_DRAFTER_MODEL)"},
      {.id = "mtp-depth.no-mtp-layer", .keys = {"XEN_MTP_DEPTH"}, .when = st::never(), .why = "no MTP layer"},
  };
}

}  // namespace

st::Profile settings_profile(const model::ModelConfig *) {
  st::Profile p = qwen35::runtime_profile({.arch = "muse_glimmer", .step_graph_switch = false});
  using C = st::Capability;
  p.has = {C::dense_runtime_cards, C::block_drafter, C::drafter_switch, C::segment_rows, C::dense_step, C::gqa_prefill, C::step_graphs, C::vision};
  p.reads = {"XEN_DENSE_BYTES"};
  p.windowed_rotary = true;
  qwen35::refuse_dense27_features(p);
  std::ranges::find(p.narrow, "XEN_SLOTS", &st::Narrow::key)->hi = 16;  // 16- and 32-row steps
  std::vector<st::Rule> rules = own_rules();
  rules.insert(rules.end(), p.rules.begin(), p.rules.end());
  p.rules = std::move(rules);
  return p;
}

}  // namespace xenithium::arch::muse_glimmer
