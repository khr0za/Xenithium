// Changed by khr0za.
// Xenithium · the console's endpoint bodies (engine_api.hpp).
#include "xenithium/server/engine_api.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>

namespace xenithium::server {

std::string_view setting_source_name(SettingSource s) {
  switch (s) {
    case SettingSource::file: return "file";
    case SettingSource::env: return "env";
    case SettingSource::flag: return "flag";
    case SettingSource::default_value: return "default";
    case SettingSource::auto_value: return "auto";
  }
  return "default";
}

std::string_view bandwidth_source_name(BandwidthSource s) {
  switch (s) {
    case BandwidthSource::spec: return "spec";
  }
  return "spec";
}

std::optional<DecodeFloor> decode_floor_of(double step_bytes, double bandwidth_gbs, BandwidthSource source) {
  constexpr double kBytesPerGb = 1e9, kMsPerS = 1e3;
  if (!(step_bytes > 0) || !(bandwidth_gbs > 0)) return std::nullopt;
  return DecodeFloor{.ms = step_bytes / (bandwidth_gbs * kBytesPerGb) * kMsPerS, .source = source};
}

namespace api {

namespace {

using json::Value;

constexpr double kBytesPerGib = 1024.0 * 1024.0 * 1024.0;
constexpr double kMsPerSecond = 1000.0;
// git describe's mark before the abbreviated commit ("v0.2.0-5-gabc1234")
constexpr std::string_view kDescribeCommitMark = "-g";
constexpr std::string_view kDirtySuffix = "-dirty";

Value optional_string(const std::optional<std::string> &s) { return s ? Value::string(*s) : Value(); }
Value optional_real(const std::optional<double> &v) { return v ? Value::real(*v) : Value(); }
Value optional_int(const std::optional<int64_t> &v) { return v ? Value::integer(*v) : Value(); }
Value count(uint64_t v) { return Value::integer(static_cast<int64_t>(v)); }

bool is_hex(std::string_view s) { return !s.empty() && s.find_first_not_of("0123456789abcdef") == std::string_view::npos; }

Value model_identity(const ServerView &s) {
  Value m = Value::object();
  m.set("id", Value::string(s.model.name));
  m.set("arch", s.cfg.arch.empty() ? Value() : Value::string(s.cfg.arch));
  m.set("weights_id", optional_string(s.cfg.weights_id));
  return m;
}

Value cards(const Config &cfg) {
  Value list = Value::array();
  for (size_t i = 0; i < cfg.devices.size(); ++i) {
    const Device &d = cfg.devices[i];
    Value c = Value::object();
    c.set("index", Value::integer(static_cast<int64_t>(i)));
    c.set("name", Value::string(d.name));
    c.set("pci", d.pci.empty() ? Value() : Value::string(d.pci));
    // the card's nominal size where the card table knows it, else what the driver reports
    c.set("vram_gib", d.memory_gb > 0 ? Value::real(d.memory_gb) : Value::real(static_cast<double>(d.memory_bytes) / kBytesPerGib));
    list.push(std::move(c));
  }
  return list;
}

// The shared KV pool; null for an engine without one (each slot owns its context, or the stub).
Value kv_use(const core::Stats &st) {
  if (st.kv_pool_tokens <= 0) return Value();
  Value kv = Value::object();
  kv.set("pool_tokens", Value::integer(st.kv_pool_tokens));
  kv.set("used_tokens", Value::integer(st.kv_used_tokens));
  kv.set("full_speed_tokens", st.kv_full_speed_tokens > 0 ? Value::integer(st.kv_full_speed_tokens) : Value());
  kv.set("lent_tokens", Value());  // KV lending's pages are not counted by the engine yet
  return kv;
}

Value queue_use(const core::Stats &st, int max_queue) {
  Value q = Value::object();
  q.set("running", count(st.running));
  q.set("waiting", count(st.waiting));
  q.set("limit", max_queue > 0 ? Value::integer(max_queue) : Value());
  return q;
}

Value loop_seconds(const core::LoopSeconds &l) {
  Value v = Value::object();
  v.set("prefill", Value::real(l.prefill_s));
  v.set("restore", Value::real(l.restore_s));
  v.set("decode", Value::real(l.decode_s));
  v.set("idle", Value::real(l.idle_s));
  return v;
}

core::LoopSeconds operator-(const core::LoopSeconds &a, const core::LoopSeconds &b) {
  return {.prefill_s = a.prefill_s - b.prefill_s, .restore_s = a.restore_s - b.restore_s, .decode_s = a.decode_s - b.decode_s, .idle_s = a.idle_s - b.idle_s};
}

template <const auto &Bounds>
Value histogram(const core::BasicHistogram<Bounds> &h) {
  Value le = Value::array(), counts = Value::array();
  for (int i = 0; i < core::BasicHistogram<Bounds>::kBounds; ++i) {
    le.push(Value::real(h.bounds[i]));
    counts.push(count(h.bucket[i]));
  }
  Value v = Value::object();
  v.set("le", std::move(le));
  v.set("counts", std::move(counts));  // per bucket; the overflow bucket is `count` minus their sum
  v.set("sum_s", Value::real(h.sum));
  v.set("count", count(h.count));
  return v;
}

// Every monotonic counter of /metrics, under its metric name without the vllm: / xenithium: prefix.
Value counters(const core::Stats &st) {
  Value c = Value::object();
  c.set("num_preemptions_total", count(st.preemptions));
  c.set("prefix_cache_queries_total", count(st.prefix_queries));
  c.set("prefix_cache_hits_total", count(st.prefix_hits));
  c.set("prefix_cache_live_total", count(st.prefix_live));
  c.set("prefix_cache_restores_total", count(st.prefix_restores));
  c.set("prefix_cache_forks_total", count(st.prefix_forks));
  c.set("prefix_cache_holds_total", count(st.prefix_holds));
  c.set("kv_lend_park_drops_total", count(st.lend_park_drops));
  c.set("kv_lend_pressure_drops_total", count(st.lend_pressure_drops));
  if (st.kv_store.on)
    for (const KvStoreFigure &f : kv_store_figures())
      if (f.counter) c.set("kv_store_" + std::string(f.name) + "_total", count(st.kv_store.*f.value));
  c.set("prompt_tokens_total", count(st.prompt_tokens));
  c.set("prompt_tokens_computed_total", count(st.prompt_tokens_computed));
  c.set("generation_tokens_total", count(st.generation_tokens));
  c.set("spec_decode_num_drafts_total", count(st.spec_drafts));
  c.set("spec_decode_num_accepted_tokens_total", count(st.spec_accepted_tokens));
  c.set("spec_decode_num_draft_tokens_total", count(st.spec_draft_tokens));
  c.set("lookup_steps_total", count(st.lookup_steps));
  c.set("lookup_accepted_tokens_total", count(st.lookup_accepted_tokens));
  c.set("engine_steps_total", count(st.steps));
  c.set("requests_finished_total", count(st.requests_finished));
  Value ended = Value::object();
  for (int i = 1; i < core::Stats::kFinishKinds; ++i) ended.set(core::finish_name(static_cast<core::Finish>(i)), count(st.finished_by[i]));
  c.set("requests_ended_total", std::move(ended));
  return c;
}

// Every figure of the KV store; null when it is off.
Value kv_store(const core::KvStoreStats &s) {
  if (!s.on) return Value();
  Value v = Value::object();
  for (const KvStoreFigure &f : kv_store_figures()) v.set(std::string(f.name), count(s.*f.value));
  return v;
}

// Speculative decoding: the drafter and its acceptance by draft position. `drafted` at a position is the speculative
// steps (one per request per step), which draft every position up to the depth.
Value spec(const ServerView &s, const core::Stats &st) {
  const bool drafter = !s.cfg.drafter.empty() && s.cfg.drafter != "none";
  if (st.spec_drafts == 0 && !drafter) return Value();
  const int depth = st.spec_drafts ? static_cast<int>(std::min<uint64_t>(core::Stats::kSpecPositions, st.spec_draft_tokens / st.spec_drafts)) : 0;
  Value v = Value::object();
  v.set("drafter", drafter ? Value::string(s.cfg.drafter) : Value());
  v.set("depth", depth > 0 ? Value::integer(depth) : Value());
  Value positions = Value::array();
  for (int i = 0; i < depth; ++i) {
    Value p = Value::object();
    p.set("position", Value::integer(i + 1));
    p.set("drafted", count(st.spec_drafts));
    p.set("accepted", count(st.spec_accepted_at[i]));
    positions.push(std::move(p));
  }
  v.set("positions", std::move(positions));
  return v;
}

core::StepHistogram difference(const core::StepHistogram &before, const core::StepHistogram &now) {
  core::StepHistogram d;
  for (int i = 0; i <= core::StepHistogram::kBounds; ++i) d.bucket[i] = now.bucket[i] - std::min(now.bucket[i], before.bucket[i]);
  d.count = now.count - std::min(now.count, before.count);
  d.sum = now.sum - before.sum;
  return d;
}

// Mean tokens a request got per decode step over the interval: a speculative step gives its accepted drafts and one
// token of the model's own; without speculative steps every decode step gives one. Null without a decode step.
Value tokens_per_step(const core::Stats &before, const core::Stats &now) {
  const uint64_t drafts = now.spec_drafts - before.spec_drafts;
  if (drafts > 0) return Value::real(static_cast<double>(now.spec_accepted_tokens - before.spec_accepted_tokens + drafts) / static_cast<double>(drafts));
  return now.decode_step.count > before.decode_step.count ? Value::real(1.0) : Value();
}

Value per_second(uint64_t before, uint64_t now, double seconds) {
  return Value::real(seconds > 0 ? static_cast<double>(now - std::min(now, before)) / seconds : 0.0);
}

Value slot_body(const SlotView &v) {
  const bool prefilling = v.info.state == core::SlotState::prefill;
  Value s = Value::object();
  s.set("slot", Value::integer(v.info.slot));
  s.set("request_id", optional_string(v.request_id));
  s.set("state", Value::string(prefilling ? "prefill" : "decode"));
  s.set("tokens", Value::integer(v.info.context_tokens));
  s.set("context_tokens", optional_int(v.context_limit_tokens));
  s.set("tok_s", optional_real(v.tok_s));
  s.set("tokens_per_step", optional_real(v.tokens_per_step));
  s.set("ttft_ms", optional_real(v.ttft_ms));
  s.set("client", optional_string(v.client));
  s.set("prefill_tokens", prefilling ? Value::integer(v.info.prefilled_tokens) : Value());
  s.set("prefill_total_tokens", prefilling ? Value::integer(v.info.prompt_tokens) : Value());
  return s;
}

}  // namespace

std::string_view state_name(ServerState s) { return s == ServerState::draining ? "draining" : "serving"; }

int64_t unix_ms() {
  return std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::system_clock::now().time_since_epoch()).count();
}

std::optional<std::string> commit_of(std::string_view build) {
  if (build.ends_with(kDirtySuffix)) build.remove_suffix(kDirtySuffix.size());
  if (const size_t g = build.rfind(kDescribeCommitMark); g != std::string_view::npos && is_hex(build.substr(g + kDescribeCommitMark.size())))
    return std::string(build.substr(g + kDescribeCommitMark.size()));
  if (is_hex(build)) return std::string(build);  // --always without a tag: the commit alone
  return std::nullopt;
}

std::span<const KvStoreFigure> kv_store_figures() {
  using S = core::KvStoreStats;
  static constexpr KvStoreFigure kFigures[] = {
      {"ram_bytes", "Host RAM the KV store holds.", false, &S::ram_bytes},
      {"ram_limit_bytes", "The KV store's RAM limit (XEN_KV_STORE_RAM_GIB).", false, &S::ram_limit},
      {"disk_bytes", "Disk space of the KV store's folder, all models.", false, &S::disk_bytes},
      {"disk_limit_bytes", "The KV store's disk limit (XEN_KV_STORE_DISK_GIB).", false, &S::disk_limit},
      {"pending_bytes", "Bytes that wait to be written to the KV store's disk.", false, &S::pending_bytes},
      {"chats", "Chats the KV store holds for this layout.", false, &S::chats},
      {"loads_ram", "Requests continued from the KV store's RAM.", true, &S::loads_ram},
      {"loads_disk", "Requests continued from the KV store's disk.", true, &S::loads_disk},
      {"loads_failed", "KV store loads that failed (the prompt was read again).", true, &S::loads_failed},
      {"files_written", "Files the KV store wrote.", true, &S::files_written},
      {"bytes_written", "Bytes the KV store wrote to disk.", true, &S::bytes_written},
      {"bytes_read", "Bytes the KV store read from disk.", true, &S::bytes_read},
      {"chats_expired", "Chats deleted after XEN_KV_STORE_DAYS (agents: XEN_KV_STORE_AGENT_DAYS).", true, &S::chats_expired},
      {"chats_dropped", "Chats deleted for the disk limit.", true, &S::chats_dropped},
      {"agent_chats_dropped", "Chats of agents among chats_dropped.", true, &S::agent_chats_dropped},
      {"bad_files", "KV store files deleted for a wrong checksum.", true, &S::bad_files},
      {"write_errors", "KV store writes that failed.", true, &S::write_errors},
  };
  return kFigures;
}

json::Value sessions_body(const std::vector<core::SessionInfo> &sessions, const core::KvStoreStats &store) {
  Value list = Value::array(), unnamed = Value::object();
  int64_t chats = 0;
  uint64_t bytes = 0;
  for (const core::SessionInfo &s : sessions) {
    if (s.id.empty()) {
      chats += s.branches;
      bytes += s.bytes;
      continue;
    }
    Value e = Value::object();
    e.set("id", Value::string(s.id));
    e.set("tokens", Value::integer(s.tokens));
    e.set("bytes", count(s.bytes));
    e.set("level", Value::string(core::cache_source_name(s.level)));
    e.set("branches", Value::integer(s.branches));
    e.set("priority", Value::string(s.agent ? "agent" : "chat"));
    e.set("last_used_at_ms", Value::integer(s.last_used_at_ms));
    e.set("expires_at_ms", s.expires_at_ms > 0 ? Value::integer(s.expires_at_ms) : Value());  // not in the store (yet)
    list.push(std::move(e));
  }
  unnamed.set("chats", Value::integer(chats));
  unnamed.set("bytes", count(bytes));
  Value v = Value::object();
  v.set("schema", Value::string("xenithium.sessions/1"));
  v.set("sessions", std::move(list));
  v.set("unnamed", std::move(unnamed));
  v.set("store", kv_store(store));
  return v;
}

json::Value status_body(const ServerView &s, const core::Stats &st, int64_t now_ms) {
  Value v = Value::object();
  v.set("schema", Value::string("xenithium.status/1"));
  v.set("state", Value::string(state_name(s.state)));
  v.set("started_at_ms", Value::integer(s.started_at_ms));
  v.set("uptime_s", Value::integer((now_ms - s.started_at_ms) / static_cast<int64_t>(kMsPerSecond)));
  v.set("version", s.cfg.build.empty() ? Value() : Value::string(s.cfg.build));
  v.set("commit", optional_string(commit_of(s.cfg.build)));
  Value model = model_identity(s);
  model.set("max_context_tokens", Value::integer(s.model.max_model_len));
  v.set("model", std::move(model));
  v.set("cards", cards(s.cfg));
  v.set("tp", s.cfg.tensor_parallel > 0 ? Value::integer(s.cfg.tensor_parallel) : Value());
  v.set("slots", st.slots > 0 ? count(st.slots) : Value());
  v.set("kv", kv_use(st));
  v.set("queue", queue_use(st, s.cfg.max_queue));
  v.set("settings_file", Value::string(s.cfg.settings_file));
  v.set("preset", Value::string(s.cfg.preset));
  v.set("exact", Value::boolean(s.cfg.inexact_settings.empty()));
  Value inexact = Value::array();
  for (const std::string &k : s.cfg.inexact_settings) inexact.push(Value::string(k));
  v.set("inexact_settings", std::move(inexact));
  v.set("api_keys", Value::string(keys_mode_name(s.keys)));
  return v;
}

json::Value config_body(const ServerView &s) {
  Value v = Value::object();
  v.set("schema", Value::string("xenithium.config/1"));
  v.set("model", model_identity(s));
  Value list = Value::array();
  for (const SettingReport &r : s.cfg.settings) {
    Value e = Value::object();
    e.set("key", Value::string(r.key));
    e.set("value", optional_string(r.value));
    e.set("source", Value::string(setting_source_name(r.source)));
    e.set("resolved", optional_string(r.resolved));
    list.push(std::move(e));
  }
  v.set("settings", std::move(list));
  v.set("settings_file", Value::string(s.cfg.settings_file));
  v.set("preset", Value::string(s.cfg.preset));
  v.set("plan", s.cfg.plan);
  return v;
}

json::Value stats_body(const ServerView &s, const core::Stats &st, int64_t now_ms) {
  Value v = Value::object();
  v.set("schema", Value::string("xenithium.stats/1"));
  v.set("t_ms", Value::integer(now_ms));
  v.set("counters", counters(st));
  Value h = Value::object();
  h.set("step_seconds", histogram(st.decode_step));
  h.set("queue_time_seconds", histogram(st.queue_time));
  h.set("prefill_time_seconds", histogram(st.prefill_time));
  h.set("ttft_seconds", histogram(st.ttft));
  h.set("e2e_seconds", histogram(st.e2e));
  v.set("histograms", std::move(h));
  v.set("loop_seconds", loop_seconds(st.loop_s));
  const std::optional<DecodeFloor> &floor = s.cfg.decode_floor;
  v.set("decode_floor_ms", floor ? Value::real(floor->ms) : Value());
  v.set("decode_floor_source", floor ? Value::string(bandwidth_source_name(floor->source)) : Value());
  v.set("spec", spec(s, st));
  Value pc = Value::object();
  pc.set("snapshots", count(st.prefix_snapshots));
  pc.set("host_gib", st.prefix_host_bytes ? Value::real(static_cast<double>(*st.prefix_host_bytes) / kBytesPerGib) : Value());
  v.set("prefix_cache", std::move(pc));
  if (st.kv_store.on) v.set("kv_store", kv_store(st.kv_store));
  return v;
}

std::optional<double> step_quantile_ms(const core::StepHistogram &before, const core::StepHistogram &now, double q) {
  const core::StepHistogram d = difference(before, now);
  if (d.count == 0) return std::nullopt;
  const double rank = q * static_cast<double>(d.count);
  uint64_t below = 0;
  for (int i = 0; i <= core::StepHistogram::kBounds; ++i) {
    if (static_cast<double>(below + d.bucket[i]) < rank || d.bucket[i] == 0) {
      below += d.bucket[i];
      continue;
    }
    if (i == core::StepHistogram::kBounds) return core::StepHistogram::bounds[i - 1] * kMsPerSecond;  // past the last bound: its bound
    const double lo = i == 0 ? 0.0 : core::StepHistogram::bounds[i - 1], hi = core::StepHistogram::bounds[i];
    const double within = (rank - static_cast<double>(below)) / static_cast<double>(d.bucket[i]);
    return (lo + (hi - lo) * std::clamp(within, 0.0, 1.0)) * kMsPerSecond;
  }
  return core::StepHistogram::bounds[core::StepHistogram::kBounds - 1] * kMsPerSecond;
}

json::Value tick_body(const TickView &t) {
  Value v = Value::object();
  v.set("schema", Value::string("xenithium.tick/1"));
  v.set("t_ms", Value::integer(t.t_ms));
  v.set("interval_ms", Value::integer(t.interval_ms));
  const std::optional<double> p50 = step_quantile_ms(t.before.decode_step, t.now.decode_step, 0.50);
  const std::optional<double> p95 = step_quantile_ms(t.before.decode_step, t.now.decode_step, 0.95);
  if (p50 && p95) {
    Value step = Value::object();
    step.set("p50", Value::real(*p50));
    step.set("p95", Value::real(*p95));
    v.set("step_ms", std::move(step));
  } else {
    v.set("step_ms", Value());
  }
  v.set("decode_floor_ms", optional_real(t.decode_floor_ms));
  v.set("tokens_per_step", tokens_per_step(t.before, t.now));
  v.set("gen_tok_s", per_second(t.before.generation_tokens, t.now.generation_tokens, t.interval_s));
  v.set("prompt_tok_s", per_second(t.before.prompt_tokens_computed, t.now.prompt_tokens_computed, t.interval_s));
  v.set("prompt_cached_tok_s", per_second(t.before.prefix_hits, t.now.prefix_hits, t.interval_s));
  v.set("loop_s", loop_seconds(t.now.loop_s - t.before.loop_s));
  v.set("kv", kv_use(t.now));
  v.set("queue", queue_use(t.now, t.max_queue));
  Value slots = Value::array();
  for (const SlotView &s : t.slots) slots.push(slot_body(s));
  v.set("slots", std::move(slots));
  return v;
}

json::Value state_body(ServerState s, bool idle, int64_t t_ms) {
  Value v = Value::object();
  v.set("schema", Value::string("xenithium.state/1"));
  v.set("t_ms", Value::integer(t_ms));
  v.set("state", Value::string(state_name(s)));
  v.set("idle", Value::boolean(idle));
  v.set("detail", Value());
  return v;
}

json::Value drain_body(ServerState s, const core::Stats &st, int64_t deadline_at_ms) {
  Value v = Value::object();
  v.set("schema", Value::string("xenithium.drain/1"));
  v.set("state", Value::string(state_name(s)));
  v.set("running", count(st.running));
  v.set("waiting", count(st.waiting));
  v.set("deadline_at_ms", Value::integer(deadline_at_ms));
  return v;
}

}  // namespace api

}  // namespace xenithium::server
