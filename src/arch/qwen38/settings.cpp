// Changed by khr0za.
// Xenithium · the qwen38 arch's settings profile (src/arch/qwen38/serve.cpp reads the options).
#include "xenithium/arch/qwen38/settings.hpp"

#include <string>
#include <vector>

#include "xenithium/arch/qwen38/arch.hpp"
#include "xenithium/kernels/attention/qsa_ref.hpp"

namespace xenithium::arch::qwen38 {

namespace st = settings;

namespace {

// A prefill chunk the int8 trunk's oneDNN route runs in (its calls of >= 1,024 rows, in chunks of twice that).
constexpr double kOneDnnMinChunk = 2048;
// More slots than this need four cards.
constexpr double kTwoCardMaxSlots = 16;

// 128-row steps need four cards. 64-row steps take four cards, or two with 8-bit experts (the model knows its
// checkpoint's experts and refuses the int4 ones on two cards at load).
bool wide_step_rows_two_cards(const st::View &v) {
  const std::string_view rows = v.get("XEN_STEP_ROWS"), tp = v.get("XEN_Q38_TP");
  return (rows == "128" && tp != "4") || (rows == "64" && tp != "4" && tp != "2");
}
std::string wide_step_rows_text(const st::View &v) {
  if (v.get("XEN_STEP_ROWS") == "128") return "128-row steps need four cards: XEN_Q38_TP 4";
  return "64-row steps need four cards, or two with FP8 / int8 experts: XEN_Q38_TP 4 or 2";
}

std::vector<st::Rule> option_rules() {
  const st::Condition any_drafter = st::any_of({st::set("XEN_MTP"), st::set("XEN_DRAFTER_MODEL")});
  const st::Condition dflash = st::set("XEN_DRAFTER_MODEL");
  return {
      // ---- needs ----
      {.id = "drafting.needs-drafter", .keys = {"XEN_DRAFT_VOCAB", "XEN_ADAPTIVE_DEPTH", "XEN_LOOKUP", "XEN_LOOKUP_DEEP"}, .when = any_drafter,
       .why = "needs a drafter (XEN_MTP or XEN_DRAFTER_MODEL)"},
      {.id = "mtp.replaced-by-block-drafter", .keys = {"XEN_MTP"}, .when = st::none_of({st::all_of({dflash, st::is("XEN_DRAFTER_MTP_FROM", "0")})}),
       .why = "the DFlash drafter (XEN_DRAFTER_MODEL) replaces MTP (XEN_DRAFTER_MTP_FROM 0)"},
      {.id = "mtp-depth.block-drafter-sets-it", .keys = {"XEN_MTP_DEPTH"}, .when = st::empty("XEN_DRAFTER_MODEL"),
       .why = "the DFlash drafter (XEN_DRAFTER_MODEL) sets the depth"},
      {.id = "drafter-mtp-from.needs-both", .keys = {"XEN_DRAFTER_MTP_FROM"}, .when = st::all_of({dflash, st::set("XEN_MTP")}),
       .why = "needs both drafters (XEN_DRAFTER_MODEL and XEN_MTP)"},
      {.id = "mtp-depth.needs-mtp", .keys = {"XEN_MTP_DEPTH"}, .when = st::set("XEN_MTP"), .why = "needs an MTP drafter (XEN_MTP)"},
      {.id = "block-drafter.switches", .keys = {"XEN_DRAFTER_DEFER", "XEN_DRAFTER_CUT"}, .when = dflash, .why = "needs the DFlash drafter"},
      {.id = "unequal-segments.needs-drafter", .keys = {"XEN_UNEQUAL_SEGMENTS"}, .when = any_drafter, .why = "needs a drafter (XEN_MTP or XEN_DRAFTER_MODEL)"},
      {.id = "unequal-segments.needs-adaptive", .keys = {"XEN_UNEQUAL_SEGMENTS"}, .when = st::is_not("XEN_ADAPTIVE_DEPTH", "0"),
       .why = "needs XEN_ADAPTIVE_DEPTH on"},
      {.id = "conf-rows.needs-block-drafter", .keys = {"XEN_CONF_ROWS"}, .when = dflash, .why = "needs the DFlash drafter"},
      {.id = "conf-rows.needs-unequal-segments", .keys = {"XEN_CONF_ROWS"}, .when = st::is_not("XEN_UNEQUAL_SEGMENTS", "0"),
       .why = "needs XEN_UNEQUAL_SEGMENTS on"},
      {.id = "drafter-feature.needs-block-drafter", .keys = {"XEN_DRAFTER_FEATURE"}, .when = dflash, .why = "needs the DFlash drafter",
       .unsupported = st::Unsupported::refused},
      // TP1 has one card to split a prompt call over (refused); four cards always run by owner rows (the switch is moot)
      {.id = "prefill-owner-rows.not-one-card", .keys = {"XEN_PREFILL_OWNER_ROWS"}, .when = st::is_not("XEN_Q38_TP", "1"),
       .why = "only with TP2 (four cards always run by owner rows)", .unsupported = st::Unsupported::refused},
      {.id = "prefill-owner-rows.two-cards", .keys = {"XEN_PREFILL_OWNER_ROWS"}, .when = st::is("XEN_Q38_TP", "2"),
       .why = "only with TP2 (four cards always run by owner rows)"},
      {.id = "qsa-prefill.xmx-needs-int8-kv", .keys = {"XEN_QSA_PREFILL"}, .when = st::one_of("XEN_KV", {"int8", "int8-v4"}),
       .why = "xmx needs the int8 or int8-v4 KV (XEN_KV); with bf16 simd is the only kernel", .unsupported = st::Unsupported::refused},
      {.id = "kv-v4-centre.needs-int8-v4", .keys = {"XEN_KV_V4_CENTRE"}, .when = st::is("XEN_KV", "int8-v4"),
       .why = "centres the int8-v4 KV's values: needs XEN_KV int8-v4"},
      {.id = "draft-trees.need-block-drafter", .keys = {"XEN_DRAFTER_TREE", "XEN_DRAFTER_TREE_SEQS"},
       .when = st::all_of({st::is("XEN_DRAFTER", "1"), dflash}), .why = "needs the DFlash drafter"},
      {.id = "draft-trees.chains-beside-mtp", .keys = {"XEN_DRAFTER_TREE", "XEN_DRAFTER_TREE_SEQS"},
       .when = st::none_of({st::all_of({st::set("XEN_MTP"), st::set("XEN_DRAFTER_MTP_FROM"), st::is_not("XEN_DRAFTER_MTP_FROM", "0")})}),
       .why = "chains beside the MTP layer (XEN_DRAFTER_MTP_FROM)"},
      // TP4's experts are in 32-column quarters; the CPU kernels read 64-column halves (and every expert fits at TP4)
      {.id = "moe-cpu.not-four-cards",
       .keys = {"XEN_MOE_CPU", "XEN_MOE_CPU_THREADS", "XEN_MOE_CPU_CORES", "XEN_MOE_CPU_PCT", "XEN_MOE_CPU_MIN_ROWS", "XEN_MOE_CPU_MIN_COLD",
                "XEN_MOE_CPU_TIMEOUT_MS"},
       .when = st::is_not("XEN_Q38_TP", "4"),
       .why = "not at TP4 (32-column expert quarters)"},
      {.id = "prefill-gemm.needs-long-chunks", .keys = {"XEN_PREFILL_GEMM"},
       .when = st::any_of({st::is("XEN_PREFILL_CHUNK", "0"), st::at_least("XEN_PREFILL_CHUNK", kOneDnnMinChunk)}),
       .why = "qwen38: only with a prefill chunk of 2,048+"},
      {.id = "prefill-wire.two-cards", .keys = {"XEN_PREFILL_WIRE"}, .when = st::is_not("XEN_Q38_TP", "1"), .why = "TP1 has no two-card sums"},

      // ---- refuses ----
      {.id = "step-rows.wide-on-four-cards", .kind = st::RuleKind::refuses, .keys = {"XEN_STEP_ROWS"}, .custom = wide_step_rows_two_cards,
       .message = wide_step_rows_text},
      {.id = "slots.past-16-on-four-cards", .kind = st::RuleKind::refuses, .keys = {"XEN_SLOTS"},
       .when = st::all_of({st::at_least("XEN_SLOTS", kTwoCardMaxSlots + 1), st::is_not("XEN_Q38_TP", "4")}),
       .why = "more than 16 slots need four cards: XEN_Q38_TP 4"},
      {.id = "prefill-owner-rows.no-fetch", .kind = st::RuleKind::refuses, .keys = {"XEN_PREFILL_OWNER_ROWS", "XEN_PREFILL_FETCH"},
       .when = st::all_of({st::is("XEN_PREFILL_OWNER_ROWS", "1"), st::at_least("XEN_PREFILL_FETCH", 1)}),
       .why = "the two-card owner rows replace the layer-ahead expert fetch: set XEN_PREFILL_FETCH 0"},
      // the steering's records and its gates' readback sit on one card (steer.cpp); the finding names the cards given
      {.id = "steering.one-card", .kind = st::RuleKind::refuses, .keys = {"XEN_Q38_TP", "XEN_STEERING"},
       .when = st::all_of({st::set("XEN_STEERING"), st::is_not("XEN_Q38_TP", "1")}), .why = "activation steering runs on one card",
       .fix = "XEN_Q38_TP 1, or XEN_STEERING empty"},
      // an uneven split is two cards' (one card holds every expert whole; four cards' sums and owner rows take equal parts)
      {.id = "tp-split.two-cards", .kind = st::RuleKind::refuses, .keys = {"XEN_TP_SPLIT", "XEN_Q38_TP"},
       .when = st::all_of({st::is_not("XEN_TP_SPLIT", "even"), st::is_not("XEN_Q38_TP", "2")}),
       .why = "a split other than even is built for two cards (one card holds every expert whole, four cards take equal parts): set XEN_TP_SPLIT even, "
              "or XEN_Q38_TP 2"},
  };
}

// Judged by serve.cpp, listed here; in BackendRule order.
std::vector<st::Rule> backend_rules() {
  const auto declared = [](std::string_view id, std::vector<std::string_view> keys, std::string_view why, st::Stage stage) {
    return st::Rule{.id = id, .kind = st::RuleKind::refuses, .keys = std::move(keys), .why = why, .stage = stage, .backend_checked = true};
  };
  return {
      declared("mtp.self-layer", {"XEN_MTP"}, "the checkpoint ships no MTP layer (self)", st::Stage::model),
      declared("qsa-prefill-rows.batch", {"XEN_QSA_PREFILL_ROWS"}, "a multiple of the prompt attention's batch", st::Stage::value),
      declared("qsa-prefill.xmx-shape", {"XEN_QSA_PREFILL"}, "the integer-XMX prompt attention is not built for this KV and head group", st::Stage::plan),
      declared("drafter-model.dflash2", {"XEN_DRAFTER_MODEL"}, "config.json does not name DFlash2DraftModel", st::Stage::model),
      declared("drafter-model.this-target", {"XEN_DRAFTER_MODEL"}, "a drafter for another model (hidden size or layers)", st::Stage::model),
      declared("experts.cards", {"XEN_HOT", "XEN_Q38_TP"}, "the expert options do not fit these cards", st::Stage::plan),
      declared("mtp-depth.adapter", {"XEN_MTP_DEPTH"}, "past the depth the adapter drafts", st::Stage::load),
      declared("tp-split.uneven-experts", {"XEN_TP_SPLIT"}, "an uneven split of the routed experts does not run with this checkpoint or these options",
               st::Stage::plan),
  };
}

}  // namespace

const st::Rule &backend_rule(BackendRule r) {
  static const std::vector<st::Rule> rules = backend_rules();
  return rules.at(static_cast<size_t>(r));
}

st::Profile settings_profile(const model::ModelConfig *cfg) {
  st::Profile p;
  p.arch = "qwen38";
  using C = st::Capability;
  p.has = {C::moe_runtime_cards, C::expert_tiering, C::moe_numerics, C::lm_head_formats, C::qsa_prompt, C::layer_pipeline, C::block_drafter, C::two_drafters,
           C::draft_trees, C::draft_scheduling, C::onednn_prefill, C::vision, C::kv_lend, C::yarn, C::step_graphs, C::int4_prefill_numerics};
  p.reads = {"XEN_MTP", "XEN_DRAFTER_FEATURE", "XEN_CONF_ROWS", "XEN_STEERING", "XEN_TP_SPLIT", "XEN_KV_V4_CENTRE", "XEN_PREFILL_MERGE"};
  p.setup_key = "XEN_Q38_TP";
  p.max_context = kernels::kQsaMaxTokens;  // the attention kernels' limit
  p.narrow = {
      {.key = "XEN_MTP_DEPTH", .without = {"4", "5", "6"}, .why = "1-3 for qwen38 (4-6 are the Qwen3.8-27B's)"},
      {.key = "XEN_GDN_W4", .without = {"bf16"}, .why = "int8, int4 or int4-qkvz for qwen38"},
      {.key = "XEN_DRAFT_VOCAB", .multiple_of = 64, .why = "a multiple of 64 for qwen38"},
      {.key = "XEN_LM_HEAD", .without = {"int4"}, .why = "int4 alone is not served for qwen38 (int4-rescore keeps the int8 picks)"},
      {.key = "XEN_PREFILL_GEMM", .without = {"onednn-all"}, .why = "every int4 prefill GEMM on oneDNN is built for the dense 27B (onednn or esimd here)"},
  };
  p.rules = option_rules();
  for (const st::Rule &r : backend_rules()) p.rules.push_back(r);
  if (cfg) {
    const Config c = Config::parse(*cfg);
    p.max_hot = static_cast<int64_t>(c.layers) * c.experts;  // every layer is a MoE layer (XEN_HOT counts over all)
    if (c.family == Config::Family::qwen4) {  // Flash-Next's decode sums are fp32 only
      p.reads.push_back("XEN_WIRE");
      p.narrow.push_back({.key = "XEN_WIRE", .without = {"int8"}, .why = "the int8 wire is built for the dense 27B (bf16 or fp32 here)"});
    }
  }
  return p;
}

}  // namespace xenithium::arch::qwen38
