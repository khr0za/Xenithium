// Changed by khr0za.
// Xenithium · the bodies of the console's endpoints (/xenithium/v1/*; docs/engine-endpoints.md), built from plain values
// on the server's loop thread: status, config, stats, sessions, the events stream's tick and state events, drain. JSON with a
// `schema` field, snake_case keys with their unit in the name, Unix milliseconds for times, null for what is not known.
#pragma once

#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "xenithium/core/engine.hpp"
#include "xenithium/server/api_keys.hpp"
#include "xenithium/server/server.hpp"
#include "xenithium/util/json.hpp"

namespace xenithium::server::api {

// A server answers once its model is loaded and warmed up, so it is serving until a drain starts (and stays draining).
enum class ServerState : uint8_t { serving, draining };
[[nodiscard]] std::string_view state_name(ServerState s);

[[nodiscard]] int64_t unix_ms();  // the system clock in Unix milliseconds

// What the server knows beyond the engine's counters.
struct ServerView {
  const Config &cfg;
  const core::ModelInfo &model;
  ServerState state = ServerState::serving;
  int64_t started_at_ms = 0;
  KeysMode keys = KeysMode::off;
};

// The commit of a `git describe` build name ("v0.2.0-5-gabc1234-dirty" -> "abc1234", a bare hash as it is); nullopt
// for a release tag or an unknown build.
[[nodiscard]] std::optional<std::string> commit_of(std::string_view build);

[[nodiscard]] json::Value status_body(const ServerView &s, const core::Stats &st, int64_t now_ms);
[[nodiscard]] json::Value config_body(const ServerView &s);
[[nodiscard]] json::Value stats_body(const ServerView &s, const core::Stats &st, int64_t now_ms);

// The KV store's figures (core::KvStoreStats), one table for /metrics, the stats and the sessions' `store`: `name` as JSON
// has it, xenithium:kv_store_<name> as a metric (a counter with _total).
struct KvStoreFigure {
  std::string_view name, help;
  bool counter;
  uint64_t core::KvStoreStats::*value;
};
[[nodiscard]] std::span<const KvStoreFigure> kv_store_figures();

// GET /xenithium/v1/sessions: the named chats, the unnamed ones' sum, the store (null when it is off).
[[nodiscard]] json::Value sessions_body(const std::vector<core::SessionInfo> &sessions, const core::KvStoreStats &store);

// One occupied slot of a tick, with what the server knows of its request (null for a caller that may not see them).
struct SlotView {
  core::SlotInfo info;
  std::optional<std::string> request_id, client;
  std::optional<int64_t> context_limit_tokens;  // prompt + max_tokens, at most the model's context
  std::optional<double> tok_s, tokens_per_step, ttft_ms;
};

struct TickView {
  const core::Stats &before, &now;  // the engine's counters at the previous tick and now
  double interval_s = 0;            // the time between the two
  int interval_ms = 0;              // the interval the client asked for
  int64_t t_ms = 0;
  int max_queue = 0;                // Config::max_queue (0 = no limit)
  std::optional<double> decode_floor_ms;  // Config::decode_floor's (nullopt = not known)
  std::vector<SlotView> slots;
};
[[nodiscard]] json::Value tick_body(const TickView &t);

[[nodiscard]] json::Value state_body(ServerState s, bool idle, int64_t t_ms);
[[nodiscard]] json::Value drain_body(ServerState s, const core::Stats &st, int64_t deadline_at_ms);

// The q-quantile (0..1) in ms of the decode steps between two snapshots of the step histogram, interpolated inside its
// bucket as Prometheus' histogram_quantile does; nullopt without a step in between.
[[nodiscard]] std::optional<double> step_quantile_ms(const core::StepHistogram &before, const core::StepHistogram &now, double q);

}  // namespace xenithium::server::api
