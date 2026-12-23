// Changed by khr0za.
// Xenithium · the names the catalog's enums have in the snapshot, the schema and the docs.
#include "xenithium/settings/finding.hpp"
#include "xenithium/settings/setting.hpp"

namespace xenithium::settings {

std::string_view kind_name(Kind k) {
  switch (k) {
    case Kind::integer: return "integer";
    case Kind::real: return "real";
    case Kind::toggle: return "toggle";
    case Kind::choice: return "choice";
    case Kind::path: return "path";
    case Kind::text: return "text";
    case Kind::int_list: return "int_list";
    case Kind::choice_list: return "choice_list";
  }
  return "?";
}

std::string_view output_name(Output o) {
  switch (o) {
    case Output::same: return "same";
    case Output::numerics: return "numerics";
    case Output::run_to_run: return "run_to_run";
  }
  return "?";
}

std::string_view delivery_name(Delivery d) {
  switch (d) {
    case Delivery::flag: return "flag";
    case Delivery::environment: return "environment";
    case Delivery::front_end: return "front_end";
  }
  return "?";
}

std::string_view path_role_name(PathRole p) {
  switch (p) {
    case PathRole::none: return "none";
    case PathRole::directory: return "directory";
    case PathRole::file: return "file";
    case PathRole::program: return "program";
    case PathRole::checkpoint: return "checkpoint";
    case PathRole::mtp: return "mtp";
    case PathRole::block_drafter: return "block_drafter";
    case PathRole::select_bank: return "select_bank";
    case PathRole::ranking: return "ranking";
  }
  return "?";
}

std::string_view capability_name(Capability c) {
  switch (c) {
    case Capability::arch_listed: return "arch_listed";
    case Capability::dense_runtime_cards: return "dense_runtime_cards";
    case Capability::moe_runtime_cards: return "moe_runtime_cards";
    case Capability::expert_tiering: return "expert_tiering";
    case Capability::moe_numerics: return "moe_numerics";
    case Capability::qsa_prompt: return "qsa_prompt";
    case Capability::layer_pipeline: return "layer_pipeline";
    case Capability::page_select: return "page_select";
    case Capability::trained_select: return "trained_select";
    case Capability::decode_numerics: return "decode_numerics";
    case Capability::segment_rows: return "segment_rows";
    case Capability::int4_prefill_gemm: return "int4_prefill_gemm";
    case Capability::int4_prefill_numerics: return "int4_prefill_numerics";
    case Capability::two_stage_head: return "two_stage_head";
    case Capability::lm_head_formats: return "lm_head_formats";
    case Capability::block_drafter: return "block_drafter";
    case Capability::drafter_switch: return "drafter_switch";
    case Capability::two_drafters: return "two_drafters";
    case Capability::draft_trees: return "draft_trees";
    case Capability::draft_scheduling: return "draft_scheduling";
    case Capability::onednn_prefill: return "onednn_prefill";
    case Capability::vision: return "vision";
    case Capability::kv_lend: return "kv_lend";
    case Capability::dense_step: return "dense_step";
    case Capability::gqa_prefill: return "gqa_prefill";
    case Capability::adapters: return "adapters";
    case Capability::yarn: return "yarn";
    case Capability::step_graphs: return "step_graphs";
    case Capability::int4_kv: return "int4_kv";
  }
  return "?";
}

std::string_view stage_name(Stage s) {
  switch (s) {
    case Stage::value: return "value";
    case Stage::settings: return "settings";
    case Stage::model: return "model";
    case Stage::plan: return "plan";
    case Stage::load: return "load";
  }
  return "?";
}

std::string_view severity_name(Severity s) {
  switch (s) {
    case Severity::error: return "error";
    case Severity::warning: return "warning";
    case Severity::unused: return "unused";
    case Severity::notice: return "notice";
  }
  return "?";
}

std::string Finding::headline(std::string_view name) const {
  std::string h(name);
  if (!value.empty()) h += " " + value;
  return h + ": " + message;
}

bool Report::ok() const { return first_error() == nullptr; }

const Finding *Report::first_error() const {
  for (const Finding &f : findings)
    if (f.severity == Severity::error) return &f;
  return nullptr;
}

bool Report::names(std::string_view key) const {
  for (const Finding &f : findings) {
    if (f.severity == Severity::unused) continue;
    for (const std::string &k : f.keys)
      if (k == key) return true;
  }
  return false;
}

}  // namespace xenithium::settings
