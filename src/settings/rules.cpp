// Changed by khr0za.
// Xenithium · rule conditions, what a rule reads, and the rules that hold for every arch.
#include "xenithium/settings/rule.hpp"

#include <algorithm>
#include <cstdio>

#include "paths.hpp"
#include "xenithium/serve/tp_split.hpp"
#include "xenithium/settings/profile.hpp"
#include "xenithium/util/model_dir.hpp"
#include "xenithium/util/token_rules.hpp"

namespace xenithium::settings {

namespace {

// The value as a number of its setting's type: a whole number for an integer setting ("1.5" is none).
std::optional<double> as_number(std::string_view key, std::string_view s) {
  if (const Setting *st = catalog().find(key); st && st->kind == Kind::integer) {
    int64_t n = 0;
    if (!parse_value(s, n)) return std::nullopt;
    return static_cast<double>(n);
  }
  double x = 0;
  if (!parse_value(s, x)) return std::nullopt;
  return x;
}

}  // namespace

std::string with_commas(int64_t v) {
  std::string s = std::to_string(v < 0 ? -v : v);
  for (int i = static_cast<int>(s.size()) - 3; i > 0; i -= 3) s.insert(static_cast<size_t>(i), ",");
  return v < 0 ? "-" + s : s;
}

// ---- View ----

std::string_view View::get(std::string_view key) const {
  const auto it = values_.find(key);
  return it == values_.end() ? std::string_view() : std::string_view(it->second);
}

std::optional<int64_t> View::integer(std::string_view key) const {
  int64_t x = 0;
  if (!parse_value(get(key), x)) return std::nullopt;
  return x;
}

// ---- conditions ----

bool Condition::holds(const View &v) const {
  const std::string_view value = v.get(key);
  switch (test) {
    case Test::always: return true;
    case Test::never: return false;
    case Test::is: return value == texts.front();
    case Test::is_not: return value != texts.front();
    case Test::one_of: return std::find(texts.begin(), texts.end(), value) != texts.end();
    case Test::set: return !value.empty();
    case Test::empty: return value.empty();
    case Test::below: {
      const auto x = as_number(key, value);
      return x && *x < number;
    }
    case Test::at_least: {
      const auto x = as_number(key, value);
      return x && *x >= number;
    }
    case Test::starts_with: return value.starts_with(texts.front());
    case Test::all_of: return std::all_of(parts.begin(), parts.end(), [&](const Condition &c) { return c.holds(v); });
    case Test::any_of: return std::any_of(parts.begin(), parts.end(), [&](const Condition &c) { return c.holds(v); });
    case Test::none_of: return std::none_of(parts.begin(), parts.end(), [&](const Condition &c) { return c.holds(v); });
  }
  return false;
}

Condition always() { return {}; }
Condition never() { return {.test = Test::never}; }
Condition is(std::string_view key, std::string_view value) { return {.test = Test::is, .key = std::string(key), .texts = {std::string(value)}}; }
Condition is_not(std::string_view key, std::string_view value) { return {.test = Test::is_not, .key = std::string(key), .texts = {std::string(value)}}; }
Condition one_of(std::string_view key, std::vector<std::string> values) { return {.test = Test::one_of, .key = std::string(key), .texts = std::move(values)}; }
Condition set(std::string_view key) { return {.test = Test::set, .key = std::string(key)}; }
Condition empty(std::string_view key) { return {.test = Test::empty, .key = std::string(key)}; }
Condition below(std::string_view key, double n) { return {.test = Test::below, .key = std::string(key), .number = n}; }
Condition at_least(std::string_view key, double n) { return {.test = Test::at_least, .key = std::string(key), .number = n}; }
Condition starts_with(std::string_view key, std::string_view prefix) {
  return {.test = Test::starts_with, .key = std::string(key), .texts = {std::string(prefix)}};
}
Condition all_of(std::vector<Condition> parts) { return {.test = Test::all_of, .parts = std::move(parts)}; }
Condition any_of(std::vector<Condition> parts) { return {.test = Test::any_of, .parts = std::move(parts)}; }
Condition none_of(std::vector<Condition> parts) { return {.test = Test::none_of, .parts = std::move(parts)}; }

// ---- the rules that hold for every arch ----

namespace {

// The streams an 8-row step holds (one row each); the ports below this one need root.
constexpr double kEightRowStreams = 8;
constexpr double kPrivilegedPorts = 1024;

// The load rounds the max context up to whole 64-token pages.
int64_t context_pages_tokens(int64_t context) { return (std::max<int64_t>(context, 64) + 63) / 64 * 64; }

// The YaRN factor the load applies past the trained positions: the smallest in steps of 0.01 that reaches the context.
double yarn_factor(int64_t context, int64_t trained) {
  if (trained <= 0 || context <= trained) return 1.0;
  return static_cast<double>((context * 100 + trained - 1) / trained) / 100.0;
}

std::string yarn_note(const View &v) {
  const auto ctx = v.integer("XEN_CONTEXT");
  const Profile &p = v.profile();
  if (!ctx || p.trained_positions <= 0) return "";
  const int64_t cap = context_pages_tokens(*ctx);
  if (cap <= p.trained_positions) return "";
  if (p.windowed_rotary)
    return "past the " + with_commas(p.trained_positions) + " trained positions: no YaRN needed (its rotary layers attend within a window)";
  char f[32];
  std::snprintf(f, sizeof f, "%.2f", yarn_factor(cap, p.trained_positions));
  return "past the " + with_commas(p.trained_positions) + " trained positions: YaRN factor " + f + " on every request (numerics change, short requests too)";
}

bool past_trained(const View &v) {
  const auto ctx = v.integer("XEN_CONTEXT");
  const int64_t max = v.profile().max_context;
  return ctx && (max <= 0 || *ctx <= max) && !yarn_note(v).empty();
}

bool past_kernel_limit(const View &v) {
  const auto ctx = v.integer("XEN_CONTEXT");
  return ctx && v.profile().max_context > 0 && context_pages_tokens(*ctx) > v.profile().max_context;
}
std::string kernel_limit_text(const View &v) { return "at most " + with_commas(v.profile().max_context) + " for this model (the attention kernels' limit)"; }

// XEN_Q38_CARD picks TP1's card and TP2's first one. Inkling 2 opens cards 0 and 1 at TP2, whatever it says.
bool q38_card_read(const View &v) {
  const std::string_view tp = v.get("XEN_Q38_TP");
  return tp == "1" || (tp == "2" && v.profile().arch != "inkling2");
}
bool pool_below_context(const View &v) {
  const auto pool = v.integer("XEN_KV_POOL_TOKENS"), ctx = v.integer("XEN_CONTEXT");
  return pool && ctx && *pool > 0 && *pool < *ctx;
}
std::string pool_text(const View &v) { return "must hold at least one context (" + with_commas(v.integer("XEN_CONTEXT").value_or(0)) + " tokens)"; }

// A text that is none of the split's forms (the one parser of the value: serve/tp_split.hpp).
bool tp_split_malformed(const View &v) { return !serve::parse_tp_split(v.get("XEN_TP_SPLIT")); }

bool hot_past_experts(const View &v) {
  const auto hot = v.integer("XEN_HOT");
  return v.profile().max_hot > 0 && hot && *hot > v.profile().max_hot;
}
std::string hot_text(const View &v) {
  return "more than this model's " + with_commas(v.profile().max_hot) + " routed experts in all; the load caps a higher count";
}

// No arch profile, and the model folder holds a checkpoint: an architecture this engine does not serve.
bool unknown_checkpoint(const View &v) {
  const std::string m(v.get("XEN_MODEL"));
  return v.profile().arch.empty() && !m.empty() && paths::is_dir(m) && paths::is_file(util::model_config_file(m));
}
// int4 KV: a runtime without its kernels would hold another KV without a word.
bool int4_kv_elsewhere(const View &v) { return v.get("XEN_KV") == "int4" && !v.profile().arch.empty() && !v.profile().has.has(Capability::int4_kv); }

bool unknown_checkpoint_refused(const View &v) { return unknown_checkpoint(v) && v.get("XEN_STUB") != "1"; }
bool unknown_checkpoint_stub(const View &v) { return unknown_checkpoint(v) && v.get("XEN_STUB") == "1"; }

// An admin token someone typed is the server's one secret: the console's token rule (util/token_rules.hpp) holds.
bool weak_admin_token(const View &v) { return !v.get("XEN_ADMIN_TOKEN").empty() && util::token_problem(v.get("XEN_ADMIN_TOKEN")).has_value(); }
std::string weak_admin_token_text(const View &v) { return "the admin token is weak: " + util::token_problem(v.get("XEN_ADMIN_TOKEN")).value_or(""); }

std::vector<Rule> make_generic_rules() {
  return {
      // ---- needs (in the order a setting's first unmet one is reported) ----
      {.id = "step-graphs.needs-graphs", .keys = {"XEN_STEP_GRAPHS", "XEN_STEP_GRAPHS_MAX", "XEN_GRAPH_ROOM_MIB"}, .when = is_not("XEN_GRAPHS", "0"),
       .why = "needs XEN_GRAPHS on"},
      {.id = "step-graphs.dense-attention", .keys = {"XEN_STEP_GRAPHS"}, .when = any_of({empty("XEN_ATTN_SELECT"), is("XEN_ATTN_SELECT", "0")}),
       .why = "not used with page-selected attention (XEN_ATTN_SELECT)"},
      {.id = "drafter-wide.needs-16-row-segments", .keys = {"XEN_DRAFTER_WIDE", "XEN_DRAFTER_TREE_WIDE"}, .when = is_not("XEN_SEG_ROWS", "8"),
       .why = "only with 16-row segments (XEN_SEG_ROWS 16, the default)"},
      {.id = "drafter-tree-wide.needs-wide-drafts", .keys = {"XEN_DRAFTER_TREE_WIDE"}, .when = is_not("XEN_DRAFTER_WIDE", "0"),
       .why = "only with 16-row drafts (XEN_DRAFTER_WIDE)"},
      {.id = "draft-tree.needs-trees", .keys = {"XEN_DRAFTER_TREE_WIDE", "XEN_DRAFTER_TREE_NOISE"}, .when = is_not("XEN_DRAFTER_TREE", "0"),
       .why = "only with draft trees (XEN_DRAFTER_TREE)"},
      {.id = "queue.aging-needs-sjf", .keys = {"XEN_QUEUE_AGING"}, .when = is("XEN_QUEUE_POLICY", "sjf"), .why = "only with queue policy sjf"},
      {.id = "prefill-gemm-rows.needs-onednn-a8", .keys = {"XEN_PREFILL_GEMM_ROWS"},
       .when = all_of({is("XEN_PREFILL_W4", "a8"), starts_with("XEN_PREFILL_GEMM", "onednn")}),
       .why = "only with the prefill GEMMs on oneDNN (int4 GEMMs a8)"},
      {.id = "prefill-a8.needs-a8", .keys = {"XEN_PREFILL_A8_KEEP", "XEN_PREFILL_A8_BODY"}, .when = is("XEN_PREFILL_W4", "a8"),
       .why = "only with prefill int4 GEMMs a8"},
      {.id = "lm-head-tiles.needs-rescore", .keys = {"XEN_LM_HEAD_TILES"}, .when = one_of("XEN_LM_HEAD", {"int4-rescore", "auto"}),
       .why = "only with lm_head int4-rescore (or auto on a two-head directory)"},
      {.id = "draft-head.needs-checkpoint-drafter", .keys = {"XEN_DRAFT_HEAD"}, .when = is("XEN_DRAFTER", "1"), .why = "needs the checkpoint drafter on"},
      {.id = "prefix-cache.needs-cache",
       .keys = {"XEN_PREFIX_CACHE_GIB", "XEN_PREFIX_MARK_MIN", "XEN_PREFIX_LIVE", "XEN_PC_MARK_LAST", "XEN_PC_SLOT_RESERVE", "XEN_PC_FORK_UNSHARED",
                "XEN_PC_LCP_LOG", "XEN_KV_STORE_DIR", "XEN_KV_STORE_DISK_GIB", "XEN_KV_STORE_RAM_GIB", "XEN_KV_STORE_DAYS"},
       .when = is("XEN_PREFIX_CACHE", "1"),
       .why = "needs the prefix cache on"},
      {.id = "kv-store.needs-folder", .keys = {"XEN_KV_STORE_DISK_GIB", "XEN_KV_STORE_RAM_GIB", "XEN_KV_STORE_DAYS"}, .when = set("XEN_KV_STORE_DIR"),
       .why = "needs a KV store folder (XEN_KV_STORE_DIR)"},
      {.id = "vision.needs-image-input",
       .keys = {"XEN_VISION_MAX_PIXELS", "XEN_VISION_IMAGES", "XEN_VISION_FFMPEG", "XEN_MEDIA_URLS", "XEN_MEDIA_DOMAINS", "XEN_MEDIA_TIMEOUT",
                "XEN_VIDEO_MAX_PIXELS", "XEN_VIDEO_FPS", "XEN_VISION_PROFILE"},
       .when = is("XEN_VISION", "1"),
       .why = "needs image input on"},
      {.id = "vision.video-needs-decoder", .keys = {"XEN_VIDEO_MAX_PIXELS", "XEN_VIDEO_FPS"}, .when = set("XEN_VISION_FFMPEG"),
       .why = "needs a video decoder (XEN_VISION_FFMPEG)"},
      {.id = "vision.links-need-urls", .keys = {"XEN_MEDIA_DOMAINS", "XEN_MEDIA_TIMEOUT"}, .when = is_not("XEN_MEDIA_URLS", "0"),
       .why = "needs images by link on"},
      {.id = "card.tp1-or-tp2", .keys = {"XEN_CARD"}, .when = any_of({is("XEN_TP", "1"), is("XEN_TP", "2")}),
       .why = "only with TP1 (that card) and TP2 (that card and the next)",
       .unsupported = Unsupported::refused},
      {.id = "kv-split.four-cards", .keys = {"XEN_KV_SPLIT"}, .when = is("XEN_Q38_TP", "4"),
       .why = "only with TP4 (at TP1 / TP2 each card holds whole KV heads)", .unsupported = Unsupported::refused},
      {.id = "q38-card.tp1-or-tp2", .keys = {"XEN_Q38_CARD"}, .custom = q38_card_read,
       .why = "only with TP1 (that card) and TP2 (that card and the next; inkling2 takes cards 0 and 1); TP4 runs on cards 0-3",
       .unsupported = Unsupported::refused},
      {.id = "wire.two-cards", .keys = {"XEN_WIRE"}, .when = is_not("XEN_TP", "1"), .why = "TP1 has no two-card sums"},

      // ---- refuses / warns ----
      {.id = "kv-pool.holds-a-context", .kind = RuleKind::refuses, .keys = {"XEN_KV_POOL_TOKENS", "XEN_CONTEXT"}, .custom = pool_below_context,
       .message = pool_text, .fix = "raise XEN_KV_POOL_TOKENS to the max context or more, or lower XEN_CONTEXT"},
      {.id = "tp-split.form", .kind = RuleKind::refuses, .keys = {"XEN_TP_SPLIT"}, .custom = tp_split_malformed, .why = serve::kTpSplitForms},
      {.id = "context.kernel-limit", .kind = RuleKind::refuses, .keys = {"XEN_CONTEXT"}, .custom = past_kernel_limit, .message = kernel_limit_text,
       .stage = Stage::model},
      {.id = "context.past-trained", .kind = RuleKind::warns, .keys = {"XEN_CONTEXT"}, .custom = past_trained, .message = yarn_note, .stage = Stage::model},
      {.id = "step-rows.eight-holds-eight", .kind = RuleKind::refuses, .keys = {"XEN_STEP_ROWS", "XEN_SLOTS"},
       .when = all_of({is("XEN_STEP_ROWS", "8"), at_least("XEN_SLOTS", kEightRowStreams + 1)}), .why = "8-row steps hold at most 8 streams: XEN_SLOTS 1..8"},
      {.id = "prefill-attention.int8-needs-int8-kv", .kind = RuleKind::refuses, .keys = {"XEN_PREFILL_ATTN", "XEN_KV"},
       .when = all_of({starts_with("XEN_PREFILL_ATTN", "int8"), is("XEN_KV", "bf16")}),
       .why = "int8 attention reads the int8 K codes: set XEN_KV int8 or int8-v4"},
      {.id = "decode-attention.int8-needs-int8-kv", .kind = RuleKind::refuses, .keys = {"XEN_DECODE_ATTN", "XEN_KV"},
       .when = all_of({starts_with("XEN_DECODE_ATTN", "int8"), is("XEN_KV", "bf16")}),
       .why = "int8 attention reads the int8 K codes: set XEN_KV int8 or int8-v4"},
      {.id = "attn-select.dense-decode-numerics", .kind = RuleKind::refuses, .keys = {"XEN_ATTN_SELECT", "XEN_DECODE_ATTN"},
       .when = all_of({set("XEN_ATTN_SELECT"), is_not("XEN_ATTN_SELECT", "0"), none_of({one_of("XEN_DECODE_ATTN", {"auto", "exact", "int8-fast"})})}),
       .why = "page-selected attention runs with XEN_DECODE_ATTN auto, exact or int8-fast (fast and int8 run on dense attention only)"},
      {.id = "port.privileged", .kind = RuleKind::warns, .keys = {"XEN_PORT"}, .when = all_of({at_least("XEN_PORT", 1), below("XEN_PORT", kPrivilegedPorts)}),
       .why = "below 1024: needs root"},
      {.id = "loopback-admin.no-token", .kind = RuleKind::warns, .keys = {"XEN_LOOPBACK_ADMIN", "XEN_ADMIN_TOKEN"},
       .when = all_of({is("XEN_LOOPBACK_ADMIN", "0"), empty("XEN_ADMIN_TOKEN")}),
       .why = "nobody is an admin: the requests log and drain answer 401 to every client", .fix = "set XEN_ADMIN_TOKEN"},
      {.id = "admin-token.weak", .kind = RuleKind::refuses, .keys = {"XEN_ADMIN_TOKEN"}, .custom = weak_admin_token, .message = weak_admin_token_text,
       .why = "a weak admin token", .fix = "use 16 to 256 characters, 6 or more different ones, no spaces; or leave it empty"},
      {.id = "hot.past-experts", .kind = RuleKind::warns, .keys = {"XEN_HOT"}, .custom = hot_past_experts, .message = hot_text, .stage = Stage::model},
      {.id = "kv.int4-runtime", .kind = RuleKind::refuses, .keys = {"XEN_KV"}, .custom = int4_kv_elsewhere, .why = "the int4 KV is built for NemoChonk-Nano",
       .stage = Stage::model},
      {.id = "model.unknown-arch", .kind = RuleKind::refuses, .keys = {"XEN_MODEL"}, .custom = unknown_checkpoint_refused,
       .why = "not an architecture this engine serves", .stage = Stage::model},
      {.id = "model.unknown-arch-stub", .kind = RuleKind::warns, .keys = {"XEN_MODEL"}, .custom = unknown_checkpoint_stub,
       .why = "not an architecture this engine serves", .stage = Stage::model},
  };
}

}  // namespace

const std::vector<Rule> &generic_rules() {
  static const std::vector<Rule> rules = make_generic_rules();
  return rules;
}

const Rule &engine_rule(EngineRule r) { return engine_rules()[static_cast<size_t>(r)]; }

std::span<const Rule> engine_rules() {
  static const std::vector<Rule> rules = {
      {.id = "runtime.none", .kind = RuleKind::refuses, .keys = {"XEN_MODEL"}, .why = "no serving runtime for this arch", .stage = Stage::model,
       .backend_checked = true},
      {.id = "plan.none", .kind = RuleKind::refuses, .keys = {"XEN_MODEL"}, .why = "this runtime has no memory plan", .stage = Stage::plan,
       .backend_checked = true},
      {.id = "lora.no-adapter-path", .kind = RuleKind::refuses, .keys = {"XEN_LORA_ADAPTER"}, .why = "this arch's runtime has no adapter path",
       .stage = Stage::model, .backend_checked = true},
      {.id = "vision.no-tower", .kind = RuleKind::refuses, .keys = {"XEN_VISION"}, .why = "the checkpoint has no vision tower", .stage = Stage::model,
       .backend_checked = true},
      {.id = "model.unreadable", .kind = RuleKind::refuses, .keys = {"XEN_MODEL"}, .why = "a checkpoint the load would refuse", .stage = Stage::plan,
       .backend_checked = true},
      {.id = "cards.visible", .kind = RuleKind::refuses, .keys = {"XEN_TP", "XEN_Q38_TP", "XEN_CARD"}, .why = "the deployment's cards are not visible",
       .stage = Stage::load, .backend_checked = true},
      {.id = "memory.does-not-fit", .kind = RuleKind::refuses, .keys = {"XEN_SLOTS", "XEN_CONTEXT", "XEN_KV_POOL_TOKENS"},
       .why = "the memory plan does not fit the card", .stage = Stage::plan, .backend_checked = true},
      {.id = "memory.host-ram", .kind = RuleKind::refuses, .keys = {"XEN_HOT", "XEN_PREFIX_CACHE_GIB"},
       .why = "the host RAM the load pins does not fit the free RAM", .stage = Stage::plan, .backend_checked = true},
      {.id = "memory.prefix-cut", .kind = RuleKind::warns, .keys = {"XEN_PREFIX_CACHE_GIB"}, .why = "the load cuts the prefix cache to the host RAM left",
       .stage = Stage::plan, .backend_checked = true},
      {.id = "memory.hot-cut", .kind = RuleKind::warns, .keys = {"XEN_HOT"}, .why = "the load cuts the hot-expert count to what fits",
       .stage = Stage::plan, .backend_checked = true},
      {.id = "memory.cards-busy", .kind = RuleKind::warns, .keys = {}, .why = "other processes hold VRAM on the setup's cards", .stage = Stage::plan,
       .backend_checked = true},
      {.id = "memory.cards-unlike", .kind = RuleKind::warns, .keys = {}, .why = "the setup's cards differ in memory; every card is sized as the smallest",
       .stage = Stage::plan, .backend_checked = true},
  };
  return rules;
}

}  // namespace xenithium::settings
