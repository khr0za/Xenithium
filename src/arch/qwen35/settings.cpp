// Changed by khr0za.
// Xenithium · the qwen35 runtime's settings profiles (src/arch/qwen35/serve.cpp reads the options): the dense
// Qwen3.8-27B's, and the rules every arch of this runtime shares (llama and flint add theirs in their own files).
#include "xenithium/arch/qwen35/settings.hpp"

#include <string>
#include <vector>

#include "xenithium/kernels/attention/qsa_ref.hpp"
#include "xenithium/serve/options.hpp"

namespace xenithium::arch::qwen35 {

namespace st = settings;

namespace {

// What the archs of this runtime without an uneven split answer XEN_TP_SPLIT with: their cards take equal parts of
// every matrix, so only `even` runs.
constexpr std::string_view kEvenSplitOnly =
    "this arch splits every matrix evenly between its cards (an uneven split is built for qwen38's routed experts and the dense 27B's MLP): set "
    "XEN_TP_SPLIT even";

// The rows of a step and of a sequence's segment as this runtime runs them: XEN_STEP_ROWS 0 / unset = 32, XEN_SEG_ROWS
// unset = 16; flint's steps and segments hold 8 rows.
int step_rows(const st::View &v, bool fixed) {
  if (fixed) return 8;
  const std::string_view s = v.get("XEN_STEP_ROWS");
  return s == "8" ? 8 : s == "16" ? 16 : 32;
}
int seg_rows(const st::View &v, bool fixed) { return fixed || v.get("XEN_SEG_ROWS") == "8" ? 8 : 16; }

// The first draft depth past a segment, or a step: its message ("" = they fit).
std::string depths_problem(const st::View &v, bool fixed) {
  std::vector<int> depths;
  if (!serve::parse_draft_depths(std::string(v.get("XEN_DRAFT_DEPTHS")), depths)) return "";  // the value stage's
  const int step = step_rows(v, fixed), seg = seg_rows(v, fixed);
  for (size_t i = 0; i < depths.size(); ++i) {
    if (depths[i] > seg - 1) return std::to_string(depths[i]) + " guesses need XEN_SEG_ROWS 16 (at most 7 with 8)";
    const int streams = static_cast<int>(i + 1), rows = depths[i] + 1;
    if (streams * rows > step) return std::to_string(streams) + " streams x " + std::to_string(rows) + " rows exceed XEN_STEP_ROWS " + std::to_string(step);
  }
  return "";
}
bool depths_exceed(const st::View &v) { return !depths_problem(v, false).empty(); }
std::string depths_text(const st::View &v) { return depths_problem(v, false); }
bool depths_exceed_fixed(const st::View &v) { return !depths_problem(v, true).empty(); }
std::string depths_text_fixed(const st::View &v) { return depths_problem(v, true); }

// 64- and 128-row steps are qwen38's on four cards.
bool wide_step_rows(const st::View &v) { return v.get("XEN_STEP_ROWS") == "64" || v.get("XEN_STEP_ROWS") == "128"; }
std::string wide_step_rows_text(const st::View &v) { return std::string(v.get("XEN_STEP_ROWS")) + "-row steps run on qwen38 only (four cards)"; }

// The page-selected prefill runs in the exact numerics and in what auto serves on this KV (int8-fast on the int8 K
// codes, fast on bf16).
std::string_view select_prefill_numerics(const st::View &v) { return v.get("XEN_KV") == "bf16" ? "fast" : "int8-fast"; }
bool select_prefill_off_numerics(const st::View &v) {
  const std::string_view sel = v.get("XEN_PREFILL_SELECT"), attn = v.get("XEN_PREFILL_ATTN");
  return !sel.empty() && sel != "0" && attn != "auto" && attn != "exact" && attn != select_prefill_numerics(v);
}
std::string select_prefill_text(const st::View &v) {
  return "page-selected prefill runs with XEN_PREFILL_ATTN auto, exact or " + std::string(select_prefill_numerics(v)) + " on this KV (not " +
         std::string(v.get("XEN_PREFILL_ATTN")) + ")";
}

// The trained page selection's start needs (the bank's loader refuses a start without them).
// The max contexts the bank's summaries are built for.
constexpr int64_t kTrainedMinContext = 2049, kTrainedMaxContext = 262144;
bool trained_context_outside(const st::View &v) {
  const auto ctx = v.integer("XEN_CONTEXT");
  return !v.get("XEN_TRAINED_QSA_DELTA_DIR").empty() && ctx && (*ctx < kTrainedMinContext || *ctx > kTrainedMaxContext);
}
bool trained_prefill_slots(const st::View &v) {
  const std::string_view sel = v.get("XEN_PREFILL_SELECT");
  return !v.get("XEN_TRAINED_QSA_DELTA_DIR").empty() && v.get("XEN_TRAINED_QSA_PREFILL_XMX") == "1" && v.get("XEN_SLOTS") != "1" && v.get("XEN_TRAINED_QSA_PREFILL_4SLOT_SINGLE_SEG") != "1" &&
         (sel.empty() || sel == "0");
}

st::Condition drafter_on() { return st::is("XEN_DRAFTER", "1"); }
st::Condition block_drafter_on() { return st::all_of({st::is("XEN_DRAFTER", "1"), st::set("XEN_DRAFTER_MODEL")}); }
st::Condition onednn_a8() { return st::all_of({st::is("XEN_PREFILL_W4", "a8"), st::starts_with("XEN_PREFILL_GEMM", "onednn")}); }

// The rules every arch of the runtime shares, in the order a setting's first unmet one is reported.
std::vector<st::Rule> shared_rules(const RuntimeShape &shape) {
  std::vector<st::Rule> r;
  if (shape.step_graph_switch)
    r.push_back({.id = "step-graphs.needs-switch", .keys = {"XEN_STEP_GRAPHS_MAX", "XEN_GRAPH_ROOM_MIB"},
                 .when = st::any_of({st::is("XEN_STEP_GRAPHS", "1"), st::is("XEN_GRAPHS", "0")}),  // graphs off: its own reason
                 .why = "needs XEN_STEP_GRAPHS 1"});
  r.push_back({.id = "drafter.adaptive-needs-drafter", .keys = {"XEN_ADAPTIVE_DEPTH", "XEN_LOOKUP", "XEN_LOOKUP_DEEP"}, .when = drafter_on(), .why = "needs the drafter on"});
  r.push_back({.id = "draft-vocab.needs-checkpoint-drafter", .keys = {"XEN_DRAFT_VOCAB"}, .when = drafter_on(), .why = "needs the checkpoint drafter on"});
  r.push_back({.id = "unequal-segments.needs-drafter", .keys = {"XEN_UNEQUAL_SEGMENTS"}, .when = drafter_on(), .why = "needs the drafter on"});
  r.push_back({.id = "unequal-segments.needs-adaptive", .keys = {"XEN_UNEQUAL_SEGMENTS"}, .when = st::is_not("XEN_ADAPTIVE_DEPTH", "0"),
               .why = "needs XEN_ADAPTIVE_DEPTH on"});
  r.push_back({.id = "drafter-model.needs-drafter", .keys = {"XEN_DRAFTER_MODEL", "XEN_DRAFTER_DEFER"}, .when = drafter_on(), .why = "needs the drafter on"});
  r.push_back({.id = "block-drafter.needs-block-drafter",
               .keys = {"XEN_DRAFTER_CUT", "XEN_DRAFTER_TREE", "XEN_DRAFTER_TREE_SEQS", "XEN_DRAFTER_MTP_FROM", "XEN_DRAFTER_WIDE", "XEN_DRAFTER_TREE_WIDE",
                        "XEN_DRAFTER_TREE_NOISE", "XEN_DRAFTER_INT4"},
               .when = block_drafter_on(),
               .why = "needs the DFlash drafter"});
  r.push_back({.id = "segments.need-drafter", .keys = {"XEN_SEG_ROWS", "XEN_DRAFT_DEPTHS"}, .when = drafter_on(), .why = "needs the drafter on"});
  r.push_back({.id = "prefill-gemm.needs-a8", .keys = {"XEN_PREFILL_GEMM"}, .when = st::is("XEN_PREFILL_W4", "a8"), .why = "only with prefill int4 GEMMs a8"});
  r.push_back({.id = "reserve.needs-auto-pool", .keys = {"XEN_RESERVE"}, .when = st::is("XEN_KV_POOL_TOKENS", "auto"),
               .why = "qwen35 / llama / flint read it only with an auto KV pool"});
  r.push_back({.id = "prefill-wire.two-cards", .keys = {"XEN_PREFILL_WIRE"}, .when = st::is_not("XEN_TP", "1"), .why = "TP1 has no two-card sums"});

  r.push_back({.id = "step-rows.wide-on-four-cards", .kind = st::RuleKind::refuses, .keys = {"XEN_STEP_ROWS"}, .custom = wide_step_rows,
               .message = wide_step_rows_text});
  if (shape.drafts && !shape.fixed_rows) {
    r.push_back({.id = "segments.fit-a-step", .kind = st::RuleKind::refuses, .keys = {"XEN_SEG_ROWS", "XEN_STEP_ROWS"},
                 .when = st::all_of({st::is_not("XEN_SEG_ROWS", "8"), st::is("XEN_STEP_ROWS", "8")}), .why = "16 rows per sequence need XEN_STEP_ROWS 16 or 32"});
    r.push_back({.id = "draft-depths.fit-the-rows", .kind = st::RuleKind::refuses, .keys = {"XEN_DRAFT_DEPTHS"}, .custom = depths_exceed,
                 .message = depths_text});
  }
  if (shape.drafts && shape.fixed_rows)
    r.push_back({.id = "draft-depths.fit-the-rows", .kind = st::RuleKind::refuses, .keys = {"XEN_DRAFT_DEPTHS"}, .custom = depths_exceed_fixed,
                 .message = depths_text_fixed});
  return r;
}

// The dense 27B's own rules, before the shared ones.
std::vector<st::Rule> dense27_rules() {
  const st::Condition bank = st::set("XEN_TRAINED_QSA_DELTA_DIR");
  const auto on = [](std::string_view key) { return st::is(key, "1"); };
  return {
      {.id = "mtp-depth.needs-drafter", .keys = {"XEN_MTP_DEPTH"}, .when = drafter_on(), .why = "needs the drafter on"},
      {.id = "mtp-depth.per-stream-depths", .keys = {"XEN_MTP_DEPTH"}, .when = st::empty("XEN_DRAFT_DEPTHS"),
       .why = "the per-stream depths (XEN_DRAFT_DEPTHS) set it"},
      {.id = "mtp-depth.block-drafter-every-step", .keys = {"XEN_MTP_DEPTH"},
       .when = st::none_of({st::all_of({st::set("XEN_DRAFTER_MODEL"), st::is("XEN_DRAFTER_MTP_FROM", "0")})}),
       .why = "the block drafter drafts every step (XEN_DRAFTER_MTP_FROM 0)"},

      {.id = "trained-select.needs-bank",
       .keys = {"XEN_TRAINED_QSA_TILED_SCORE", "XEN_TRAINED_QSA_POOL_FP16", "XEN_TRAINED_QSA_TREE", "XEN_QSA_XMX_SCORE", "XEN_QSA_GATHER",
                "XEN_QSA_RESIDENT_SNAPSHOTS", "XEN_QSA_RESIDENT_FORK_COPY", "XEN_QSA_RESIDENT_KEEP", "XEN_QSA_TRACK_SHORT", "XEN_TRAINED_QSA_DECODE_MIN_POS",
                "XEN_TRAINED_QSA_PREFILL_XMX", "XEN_TRAINED_QSA_PREFILL_MIN_POS", "XEN_TRAINED_QSA_PREFILL_4SLOT_SINGLE_SEG", "XEN_TRAINED_QSA_PREFILL_MERGED",
                "XEN_PF_SUBTILE_SKIP", "XEN_TRAINED_QSA_SHARE_SCRATCH", "XEN_TRAINED_QSA_STREAM_PROJECTION", "XEN_QSA_TRIAL_ROUTE_LOG", "XEN_QSA_PACK_CHECK",
                "XEN_QSA_SCORE_CHECK"},
       .when = bank,
       .why = "needs a trained bank (XEN_TRAINED_QSA_DELTA_DIR)"},
      {.id = "trained-select.tree-needs-tiled", .keys = {"XEN_TRAINED_QSA_TREE"}, .when = on("XEN_TRAINED_QSA_TILED_SCORE"),
       .why = "needs tiled scoring (XEN_TRAINED_QSA_TILED_SCORE 1; refused without)", .unsupported = st::Unsupported::refused},
      {.id = "trained-select.xmx-needs-fp16", .keys = {"XEN_QSA_XMX_SCORE"}, .when = on("XEN_TRAINED_QSA_POOL_FP16"),
       .why = "needs FP16 summaries (XEN_TRAINED_QSA_POOL_FP16 1)"},
      {.id = "trained-select.score-check-needs-xmx", .keys = {"XEN_QSA_SCORE_CHECK"},
       .when = st::all_of({on("XEN_QSA_XMX_SCORE"), on("XEN_TRAINED_QSA_POOL_FP16")}), .why = "needs the XMX scorer (XEN_QSA_XMX_SCORE 1, FP16 summaries)"},
      {.id = "trained-select.resident-needs-cache", .keys = {"XEN_QSA_RESIDENT_SNAPSHOTS"}, .when = on("XEN_PREFIX_CACHE"),
       .why = "needs the prefix cache (XEN_PREFIX_CACHE 1)"},
      {.id = "trained-select.resident-switches", .keys = {"XEN_QSA_RESIDENT_FORK_COPY", "XEN_QSA_RESIDENT_KEEP"}, .when = on("XEN_QSA_RESIDENT_SNAPSHOTS"),
       .why = "needs XEN_QSA_RESIDENT_SNAPSHOTS 1"},
      {.id = "trained-select.prefill-off-with-page-select", .keys = {"XEN_TRAINED_QSA_PREFILL_XMX"},
       .when = st::any_of({st::empty("XEN_PREFILL_SELECT"), st::is("XEN_PREFILL_SELECT", "0")}),
       .why = "off while the long-prompt page selection is on (XEN_PREFILL_SELECT)"},
      {.id = "trained-select.prefill-switches", .keys = {"XEN_TRAINED_QSA_PREFILL_MIN_POS", "XEN_TRAINED_QSA_PREFILL_4SLOT_SINGLE_SEG", "XEN_PF_SUBTILE_SKIP"},
       .when = on("XEN_TRAINED_QSA_PREFILL_XMX"), .why = "needs the selected prompt reading (XEN_TRAINED_QSA_PREFILL_XMX 1; refused without)",
       .unsupported = st::Unsupported::refused},
      {.id = "trained-select.four-slots", .keys = {"XEN_TRAINED_QSA_PREFILL_4SLOT_SINGLE_SEG"}, .when = st::is("XEN_SLOTS", "4"),
       .why = "needs four slots (XEN_SLOTS 4; refused otherwise)", .unsupported = st::Unsupported::refused},
      {.id = "trained-select.merged-needs-four-slots", .keys = {"XEN_TRAINED_QSA_PREFILL_MERGED"}, .when = on("XEN_TRAINED_QSA_PREFILL_4SLOT_SINGLE_SEG"),
       .why = "needs XEN_TRAINED_QSA_PREFILL_4SLOT_SINGLE_SEG 1 (refused without)", .unsupported = st::Unsupported::refused},
      {.id = "page-select.int8-v4-selects-trained", .keys = {"XEN_ATTN_SELECT"}, .when = st::is_not("XEN_KV", "int8-v4"),
       .why = "not used with the int8-v4 KV (launched as 0): the trained page selection selects there", .unsupported = st::Unsupported::refused},
      {.id = "page-select.heads-int8-v4", .keys = {"XEN_SELECT_HEADS"}, .when = st::is_not("XEN_KV", "int8-v4"),
       .why = "not used with the int8-v4 KV (launched as 0): the trained page selection selects there"},
      {.id = "kv-lend.needs-onednn-a8", .keys = {"XEN_KV_LEND", "XEN_KV_LEND_KEEP"}, .when = onednn_a8(),
       .why = "only with the prefill GEMMs on oneDNN (int4 GEMMs a8)"},
      {.id = "kv-lend.needs-pool", .keys = {"XEN_KV_LEND", "XEN_KV_LEND_KEEP"}, .when = st::is_not("XEN_KV_POOL_TOKENS", "0"), .why = "needs the shared KV pool"},
      {.id = "kv-lend.keep-needs-lending", .keys = {"XEN_KV_LEND_KEEP"}, .when = st::is_not("XEN_KV_LEND", "off"), .why = "needs KV lending on"},

      {.id = "trained-select.int8-v4", .kind = st::RuleKind::refuses, .keys = {"XEN_TRAINED_QSA_DELTA_DIR"},
       .when = st::all_of({bank, st::is_not("XEN_KV", "int8-v4")}), .why = "the trained page selection runs on the int8-v4 KV: set XEN_KV int8-v4"},
      {.id = "trained-select.block-drafter", .kind = st::RuleKind::refuses, .keys = {"XEN_TRAINED_QSA_DELTA_DIR"},
       .when = st::all_of({bank, st::none_of({block_drafter_on()})}),
       .why = "the trained page selection needs a block drafter (XEN_DRAFTER on + XEN_DRAFTER_MODEL)"},
      {.id = "trained-select.context", .kind = st::RuleKind::refuses, .keys = {"XEN_TRAINED_QSA_DELTA_DIR"},
       .custom = trained_context_outside, .why = "the trained page selection needs a max context of 2,049-262,144"},
      {.id = "trained-select.prefill-one-slot", .kind = st::RuleKind::refuses, .keys = {"XEN_TRAINED_QSA_PREFILL_XMX"}, .custom = trained_prefill_slots,
       .why = "the selected prompt reading needs one slot (four with XEN_TRAINED_QSA_PREFILL_4SLOT_SINGLE_SEG)"},
      {.id = "prefill-attention.onednn-int8-v4", .kind = st::RuleKind::refuses, .keys = {"XEN_PREFILL_ATTN", "XEN_KV"},
       .when = st::all_of({st::is("XEN_PREFILL_ATTN", "onednn"), st::is("XEN_KV", "int8-v4")}),
       .why = "oneDNN's attention takes the int8 or bf16 KV, not int8-v4"},
      {.id = "page-select.prefill-numerics", .kind = st::RuleKind::refuses, .keys = {"XEN_PREFILL_SELECT", "XEN_PREFILL_ATTN"},
       .custom = select_prefill_off_numerics, .message = select_prefill_text},
      // an uneven split of the MLP is two cards' (one card holds every matrix whole)
      {.id = "tp-split.mlp-two-cards", .kind = st::RuleKind::refuses, .keys = {"XEN_TP_SPLIT", "XEN_TP"},
       .when = st::all_of({st::is_not("XEN_TP_SPLIT", "even"), st::is_not("XEN_TP", "2")}),
       .why = "a split other than even is built for two cards (one card holds every matrix whole): set XEN_TP_SPLIT even, or XEN_TP 2"},
  };
}

std::vector<st::Rule> backend_rules() {
  const auto declared = [](std::string_view id, std::vector<std::string_view> keys, std::string_view why, st::Stage stage) {
    return st::Rule{.id = id, .kind = st::RuleKind::refuses, .keys = std::move(keys), .why = why, .stage = stage, .backend_checked = true};
  };
  return {
      declared("drafter-model.block-drafter", {"XEN_DRAFTER_MODEL"}, "config.json names no block drafter", st::Stage::model),
      declared("drafter-model.this-target", {"XEN_DRAFTER_MODEL"}, "a drafter for another model (hidden size, vocabulary or layers)", st::Stage::model),
      declared("lora.adapter", {"XEN_LORA_ADAPTER"}, "an adapter this runtime cannot serve", st::Stage::model),
      declared("trained-select.bank", {"XEN_TRAINED_QSA_DELTA_DIR"}, "a trained bank the load cannot read", st::Stage::plan),
      declared("kv-pool.after-plan", {"XEN_KV_POOL_TOKENS"}, "the planned pool holds less than one max context", st::Stage::plan),
      declared("decode-w4.built-for", {"XEN_DECODE_W4"}, "the W4A8 decode GEMMs are not built for these matrices", st::Stage::load),
      declared("mtp-depth.adapter", {"XEN_MTP_DEPTH"}, "past the depth the adapter drafts", st::Stage::load),
      declared("tp-split.uneven-mlp", {"XEN_TP_SPLIT"}, "an uneven split of the dense MLP does not run on this arch, card count or with these options",
               st::Stage::plan),
  };
}

}  // namespace

const st::Rule &backend_rule(BackendRule r) {
  static const std::vector<st::Rule> rules = backend_rules();
  return rules.at(static_cast<size_t>(r));
}

st::Profile runtime_profile(const RuntimeShape &shape) {
  st::Profile p;
  p.arch = shape.arch;
  p.setup_key = "XEN_TP";
  p.max_context = kernels::kQsaMaxTokens;  // the attention kernels' limit
  p.rules = shared_rules(shape);
  for (const st::Rule &r : backend_rules()) p.rules.push_back(r);
  p.narrow = {{.key = "XEN_TP", .without = {"4"}, .why = "this arch runs on one or two cards"}};
  return p;
}

void refuse_dense27_features(st::Profile &p) {
  p.narrow.push_back({.key = "XEN_SLOTS", .lo = 1, .hi = 8});
  p.narrow.push_back({.key = "XEN_KV", .without = {"int8-v4"}, .why = "int8-v4 is built for qwen38 and the dense 27B (int8 or bf16 here)"});
  p.narrow.push_back({.key = "XEN_WIRE", .without = {"int8"}, .why = "the int8 wire is built for the dense 27B (bf16 or fp32 here)"});
  p.narrow.push_back({.key = "XEN_PREFILL_ATTN", .without = {"onednn"}, .why = "oneDNN's attention is built for head_dim 256 with the gate (the dense 27B)"});
  p.refuses_unread = {
      {.key = "XEN_ATTN_SELECT", .why = "page-selected attention is built for head_dim 256 (the dense 27B); this arch runs dense attention"},
      {.key = "XEN_PREFILL_SELECT", .why = "page-selected prefill is built for head_dim 256 (the dense 27B); this arch runs dense attention"},
      {.key = "XEN_PREFILL_GEMM", .values = {"onednn-all"}, .why = "every int4 prefill GEMM on oneDNN is built for the dense 27B (onednn or esimd here)"},
      {.key = "XEN_DECODE_W4", .values = {"a8"}, .why = "the W4A8 decode GEMMs are built for the dense 27B (exact here)"},
      {.key = "XEN_DECODE_ATTN", .values = {"fast", "int8", "int8-fast"}, .why = "the decode attention numerics are built for the dense 27B's heads (exact here)"},
      {.key = "XEN_TP_SPLIT", .why = kEvenSplitOnly},
  };
}

st::Profile settings_profile(const model::ModelConfig *) {
  st::Profile p = runtime_profile({.arch = "qwen35"});
  using C = st::Capability;
  p.has = {C::dense_runtime_cards, C::page_select, C::trained_select, C::decode_numerics, C::segment_rows, C::int4_prefill_gemm, C::int4_prefill_numerics,
           C::two_stage_head, C::lm_head_formats, C::block_drafter, C::drafter_switch, C::two_drafters, C::draft_trees, C::draft_scheduling,
           C::onednn_prefill, C::vision, C::kv_lend, C::dense_step, C::gqa_prefill, C::adapters, C::yarn};
  p.reads = {"XEN_DRAFTER_INT4", "XEN_PREFILL_MERGE", "XEN_DENSE_BYTES", "XEN_TP_SPLIT"};
  p.narrow.push_back({.key = "XEN_SLOTS", .lo = 1, .hi = 16});
  p.narrow.push_back({.key = "XEN_DRAFTER_MTP_FROM", .lo = 0, .hi = 16});
  std::vector<st::Rule> rules = dense27_rules();
  rules.insert(rules.end(), p.rules.begin(), p.rules.end());
  p.rules = std::move(rules);
  return p;
}

}  // namespace xenithium::arch::qwen35
