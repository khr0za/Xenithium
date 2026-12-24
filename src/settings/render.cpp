// Changed by khr0za.
// Xenithium · what is generated from the catalog.
#include "xenithium/settings/render.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <string_view>

#include "xenithium/core/kv_store.hpp"
#include "xenithium/settings/catalog.hpp"
#include "xenithium/settings/profile.hpp"
#include "xenithium/util/json.hpp"
#include "xenithium/util/secrets.hpp"
#include "xenithium/util/sha256.hpp"

namespace xenithium::settings {

namespace {

using json::Value;

Value string_array(std::span<const std::string_view> items) {
  Value a = Value::array();
  for (const std::string_view s : items) a.push(Value::string(s));
  return a;
}

Value bound_value(double v) {
  return v == std::trunc(v) && std::fabs(v) < 9.0e15 ? Value::integer(static_cast<int64_t>(v)) : Value::real(v);
}

Value bounds_json(const Setting &s) {
  const Bounds &b = s.bounds;
  Value o = Value::object();
  if (std::isfinite(b.lo)) o.set("lo", bound_value(b.lo));
  if (std::isfinite(b.hi)) o.set("hi", bound_value(b.hi));
  if (b.multiple_of) o.set("multiple_of", Value::integer(b.multiple_of));
  if (b.lo_open) o.set("lo_open", Value::boolean(true));
  if (b.hi_open) o.set("hi_open", Value::boolean(true));
  if (b.zero_is_off) o.set("zero_is_off", Value::boolean(true));
  if (b.empty_ok) o.set("empty_ok", Value::boolean(true));
  if (b.max_items) o.set("max_items", Value::integer(b.max_items));
  if (!b.choices.empty()) {
    Value c = Value::array();
    for (const Choice &ch : b.choices) c.push(Value::string(ch.value));
    o.set("choices", std::move(c));
  }
  if (!b.words.empty()) o.set("words", string_array(b.words));
  return o;
}

Value needs_json(Capabilities needs) {
  Value a = Value::array();
  for (int c = 0; c < kCapabilityCount; ++c)
    if (needs.has(static_cast<Capability>(c))) a.push(Value::string(capability_name(static_cast<Capability>(c))));
  return a;
}

Value snapshot_entry(const Catalog &cat, const Setting &s) {
  Value o = Value::object();
  o.set("key", Value::string(s.key));
  o.set("flag", Value::string(s.flag));
  o.set("group", Value::string(group_id(s.group)));
  o.set("kind", Value::string(kind_name(s.kind)));
  o.set("default", Value::string(cat.default_of(s)));
  o.set("bounds", bounds_json(s));
  o.set("delivery", Value::string(delivery_name(s.delivery)));
  o.set("needs", needs_json(s.needs));
  o.set("output", Value::string(output_name(s.output)));
  if (s.moves_memory) o.set("moves_memory", Value::boolean(true));
  if (s.stub_reads) o.set("stub_reads", Value::boolean(true));
  o.set("hidden", Value::boolean(s.hidden));
  if (s.file == FileScope::model) o.set("file", Value::string("model"));
  if (s.path != PathRole::none) o.set("path", Value::string(path_role_name(s.path)));
  if (!s.former_keys.empty()) o.set("former_keys", string_array(s.former_keys));
  return o;
}

// Settings that cannot change a byte of a stored cache (store_layout). Only rows that a prompt call wrote are stored, so
// what only shapes a decode step's drafts is here; a decode step's numerics are not (short prompt calls can run on its kernels).
constexpr std::string_view kNoStoredBytes[] = {
    // names, addresses, access (the chat template: the text is in the keys)
    "XEN_SERVED_NAME", "XEN_CHAT_TEMPLATE", "XEN_HOST", "XEN_PORT", "XEN_CORS_ORIGIN", "XEN_ADMIN_TOKEN", "XEN_API_KEYS_FILE", "XEN_PRESET_NAME",
    "XEN_LOOPBACK_ADMIN",
    // images: the rows of a text are the same with image input on and off, and the keys name an image by its scaled pixels
    "XEN_VISION", "XEN_VISION_MAX_PIXELS", "XEN_VISION_IMAGES", "XEN_MEDIA_URLS", "XEN_MEDIA_DOMAINS", "XEN_MEDIA_TIMEOUT", "XEN_VISION_FFMPEG",
    "XEN_VIDEO_MAX_PIXELS", "XEN_VIDEO_FPS", "XEN_VISION_PROFILE",
    // how much is held at once, and which card or memory holds it
    "XEN_SLOTS", "XEN_CARD", "XEN_Q38_CARD", "XEN_KV_POOL_TOKENS", "XEN_RESERVE", "XEN_HOT", "XEN_HOT_GIB", "XEN_HOT_RANK", "XEN_HOT_RANK_FILE",
    "XEN_EXPERT_EXCHANGE", "XEN_EXPERT_CACHE", "XEN_EXPERT_CACHE_KEEP", "XEN_WAIT_WARM_S", "XEN_KV_LEND", "XEN_KV_LEND_KEEP", "XEN_KV_LEND_PARK_S", "XEN_KV_LEND_PRESSURE", "XEN_KV_LEND_GRACE_S",
    "XEN_KV_ADMIT",
    // when prompts are read, and which caches are kept (XEN_PREFIX_LIVE is not here: it reads prompt rows after decoded ones)
    "XEN_PREFILL_STALL_MS", "XEN_PREFILL_PART_MS", "XEN_PREFILL_MERGE", "XEN_PREFILL_SHARE", "XEN_PREFILL_COHORT", "XEN_PF_COALESCE_MS",
    "XEN_PF_COALESCE_MIN", "XEN_PREFIX_CACHE", "XEN_PREFIX_CACHE_GIB", "XEN_PREFIX_MARK_MIN", "XEN_PC_MARK_LAST", "XEN_PC_SLOT_RESERVE",
    "XEN_PC_FORK_UNSHARED", "XEN_KV_STORE_DIR", "XEN_KV_STORE_DISK_GIB", "XEN_KV_STORE_RAM_GIB", "XEN_KV_STORE_DAYS",
    "XEN_KV_STORE_AGENT_DAYS",
    // how many drafts a decode step checks
    "XEN_DRAFTER_CUT", "XEN_DRAFTER_TREE", "XEN_DRAFTER_TREE_SEQS", "XEN_DRAFTER_TREE_NOISE", "XEN_DRAFTER_TREE_WIDE", "XEN_DRAFTER_WIDE",
    "XEN_DRAFT_DEPTHS", "XEN_MTP_DEPTH", "XEN_ADAPTIVE_DEPTH", "XEN_UNEQUAL_SEGMENTS", "XEN_LOOKUP", "XEN_LOOKUP_DEEP", "XEN_CONF_ROWS",
    "XEN_DEPTH_RESET", "XEN_DEPTH_HOLD", "XEN_DEPTH_MARGIN", "XEN_DEPTH_EXPLORE", "XEN_BATCH_DEPTHS", "XEN_DRAFT_CONF_CUT", "XEN_CONF_LOGIT_BINS",
    // a request's sampling where it names none
    "XEN_TEMPERATURE", "XEN_TOP_P", "XEN_TOP_K", "XEN_MIN_P", "XEN_PRESENCE_PENALTY", "XEN_REPETITION_PENALTY", "XEN_THINKING",
    // the queue, the connections, the process, the logs
    "XEN_MAX_QUEUE", "XEN_QUEUE_POLICY", "XEN_QUEUE_AGING", "XEN_QUEUE_TIMEOUT", "XEN_IDLE_TIMEOUT", "XEN_SSE_KEEPALIVE_MS", "XEN_SAMPLE_THREADS",
    "XEN_THREADS", "XEN_MOE_CPU_THREADS", "XEN_MOE_CPU_CORES", "XEN_RT_SPIN_US", "XEN_WARMUP", "XEN_LOG_INTERVAL", "XEN_STUB", "--stub-step-ms",
    "--stub-tokens-per-step", "XEN_REPORT_LAUNCH", "XEN_PF_LOG", "XEN_REQ_LOG", "XEN_TOOL_PARSE_LOG", "XEN_PC_LCP_LOG", "XEN_DEPTH_TRACE",
};

bool changes_stored_bytes(const Setting &s) {
  if (s.delivery == Delivery::front_end) return false;
  return s.output != Output::same || std::ranges::find(kNoStoredBytes, s.id()) == std::end(kNoStoredBytes);
}

// The description up to its first ". " or the end of its first paragraph.
std::string_view first_sentence(std::string_view brief) {
  const size_t para = std::min(brief.find('\n'), brief.size());
  const size_t dot = brief.substr(0, para).find(". ");
  return brief.substr(0, dot == std::string_view::npos ? para : dot + 1);
}

}  // namespace

std::string help_text(bool all) {
  const Catalog &cat = catalog();
  std::string out = "blueshift-server --model DIR [options]   (every setting: docs/server-env.md; --help all: the hidden ones too)\n";
  int hidden = 0;
  for (int g = 0; g < kGroupCount; ++g) {
    std::string block;
    for (const Setting &s : cat.all()) {
      if (static_cast<int>(s.group) != g || s.delivery != Delivery::flag) continue;
      if (s.hidden && !all) {
        ++hidden;
        continue;
      }
      if (&s != cat.find_flag(s.flag)) continue;  // a flag two runtimes' keys share: once
      std::string line = "  " + std::string(s.flag);
      if (!s.presence_flag) line += " " + std::string(s.value_hint.empty() ? "VALUE" : s.value_hint);
      // the binary's own default (a settings file's default words, XEN_HOT_RANK auto, are the resolver's)
      const std::string def = s.bound() ? s.bind.get(serve::Options{}) : cat.default_of(s);
      line += def.empty() ? "" : " [" + def + "]";
      block += line + "  " + std::string(first_sentence(s.brief)) + "\n";
    }
    if (!block.empty()) out += "\n" + std::string(group_name(static_cast<Group>(g))) + ":\n" + block;
  }
  if (hidden) out += "\n" + std::to_string(hidden) + " hidden flags: --help all\n";
  return out;
}

std::string snapshot_json(std::span<const Profile> profiles) {
  const Catalog &cat = catalog();
  std::string out = "{\"settings\": [\n";
  bool first = true;
  for (const Setting &s : cat.all()) {
    if (!first) out += ",\n";
    first = false;
    out += json::dump(snapshot_entry(cat, s));
  }
  out += "\n],\n\"applies\": {";
  first = true;
  for (const Profile &p : profiles) {
    Value keys = Value::array();
    for (const Setting &s : cat.all())
      if (applies(s, p)) keys.push(Value::string(s.id()));
    out += (first ? "\n" : ",\n") + json::dump(Value::string(p.arch)) + ": " + json::dump(keys);
    first = false;
  }
  out += "\n},\n\"kv_store_version\": " + std::to_string(core::kKvStoreVersion) + "}\n";
  return out;
}

std::vector<std::string> stored_default_changes(std::string_view old_snapshot) {
  std::vector<std::string> out;
  Value old;
  if (!json::parse(old_snapshot, old)) return out;
  const Value *version = old.get("kv_store_version"), *entries = old.get_array("settings");
  if (!entries || (version && version->num != core::kKvStoreVersion)) return out;
  for (const Value &e : entries->arr) {
    const std::string *key = e.get_string("key"), *flag = e.get_string("flag"), *was = e.get_string("default");
    const Setting *s = key && flag && was ? catalog().find(key->empty() ? *flag : *key) : nullptr;
    if (s && changes_stored_bytes(*s) && *was != catalog().default_of(*s)) out.emplace_back(s->id());
  }
  return out;
}

std::string store_layout(const Values &values, const std::function<std::string(const std::string &path)> &content_id) {
  std::string out;
  for (const Setting &s : catalog().all()) {
    if (!changes_stored_bytes(s)) continue;
    const auto v = values.find(s.id());
    std::string value = v == values.end() ? catalog().default_of(s) : v->second;
    const bool content = s.path != PathRole::none && !value.empty();  // a file: its content counts, also at the default path
    if (!content && (value == catalog().default_of(s) || (s.delivery == Delivery::environment && value.empty()))) continue;
    if (content) value = content_id(value);
    if (util::secret_name(s.id())) value = util::sha256_hex(value);  // the text goes to the disk
    out += std::string(s.id()) + "=" + value + "\n";
  }
  return out;
}

}  // namespace xenithium::settings
