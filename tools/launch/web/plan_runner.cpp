// Xenithium · the memory plan as the console's API gives it (plan_runner.hpp).
#include "plan_runner.hpp"

#include <unistd.h>

#include <algorithm>
#include <filesystem>
#include <future>

#include "json_out.hpp"
#include "launching.hpp"

namespace xenithium::launch::web {

namespace {

// GiB figures to two decimals: the screen shows one, the parts sum without visible drift.
constexpr int kGibDigits = 2;
// One expert's size to two decimals of a MiB (about 1.5 MiB each on one card).
constexpr int kMibDigits = 2;
constexpr double kBytesPerMib = 1024.0 * 1024.0;
constexpr double kBytesPerGib = 1024.0 * kBytesPerMib;

json::Value part(std::string_view id, std::string_view label, double gib) {
  return jobj({{"id", jstr(id)}, {"label", jstr(label)}, {"gib", jround(gib, kGibDigits)}});
}

// One card's VRAM by part, as the plan sizes every card (memory::card_parts: the split the server's config endpoint
// reports too).
json::Value parts_of(const memory::Plan &p) {
  const memory::CardParts card = memory::card_parts(p);
  const bool moe = p.experts_total() > 0;
  json::Value parts = jarr();
  parts.push(part("weights", moe ? "Weights" : "Weights and drafter", card.weights_gib));
  parts.push(part("buffers", "Buffers and slot state", card.slot_state_gib + card.buffers_gib));
  if (moe) parts.push(part("other", "Hot experts", card.hot_experts_gib));
  parts.push(part("kv_pool", "KV pool", card.kv_pool_gib));
  parts.push(part("reserve", "Kept free", card.reserve_gib));
  return parts;
}

json::Value cards_of(const memory::Plan &p) {
  const json::Value parts = parts_of(p);
  const double used = p.vram_used_gib();
  json::Value cards = jarr();
  const std::vector<double> usable = memory::usable_gib_by_card(p);
  for (size_t i = 0; i < usable.size(); ++i)
    cards.push(jobj({{"index", jint(static_cast<int64_t>(i))}, {"usable_gib", jround(usable[i], kGibDigits)},
                     {"free_gib", jround(std::max(0.0, usable[i] - used), kGibDigits)}, {"parts", parts}}));
  return cards;
}

// How many pieces of `each_bytes` fit in `gib`, at most `cap` (0 for an unknown size).
int64_t pieces_in(double gib, double each_bytes, int64_t cap) {
  if (each_bytes <= 0) return 0;
  return std::clamp<int64_t>(static_cast<int64_t>(std::max(0.0, gib) * kBytesPerGib / each_bytes), 0, cap);
}

// A MoE plan's routed experts: where they sit, what one costs in VRAM per card and in pinned host RAM, and the bounds
// of moving them: the most the VRAM left holds (what auto places), the most the host RAM can pin beside the embedding
// (the prefix cache is cut first), and the cold ones the KV pool's VRAM holds while it is empty (what KV lending can lend
// back). null for a dense model.
json::Value experts_of(const memory::Plan &p) {
  if (!p.demand.experts) return jnull();
  const memory::ExpertDemand &e = *p.demand.experts;
  const int64_t cold = e.total - p.hot_experts;
  const double host_room_gib = p.host_room_gib() - p.demand.host.embed_gib;
  return jobj({{"total", jint(e.total)},
               {"moe_layers", jint(e.moe_layers)},
               {"hot", jint(p.hot_experts)},
               {"hot_most", jint(p.hot_fit)},
               {"hot_asked", jint_or_null(e.pinned_hot)},
               {"card_mib_each", jround(p.expert_card_bytes() / kBytesPerMib, kMibDigits)},
               {"host_mib_each", jround(e.host_bytes_each / kBytesPerMib, kMibDigits)},
               {"hot_gib", jround(p.hot_gib, kGibDigits)},
               {"cold_gib", jround(p.cold_gib, kGibDigits)},
               {"cold_most", p.available.host.ok ? jint(pieces_in(host_room_gib, e.host_bytes_each, e.total)) : jnull()},
               {"pool_holds", jint(pieces_in(p.kv_gib, p.expert_card_bytes(), cold))}});
}

json::Value problems_of(const memory::Plan &p, bool server_running) {
  json::Value list = jarr();
  for (const Issue &i : plan_issues(p, server_running))
    list.push(jobj({{"level", jstr(i.error ? "error" : "warning")}, {"setting", i.key.empty() ? jnull() : jstr(i.key)}, {"text", jstr(i.msg)}, {"fixes", jarr()}}));
  return list;
}

// What scripts/start-server.sh starts its own lines with: a reason in its words means the server never ran.
constexpr std::string_view kStartScriptPrefix = "start-server: ";
// A server flag's first characters: a reason that starts with one names the setting it refuses.
constexpr std::string_view kFlagLead = "--";

// No plan, and not because the server refused the values: it timed out, was killed, exited cleanly without a plan, or
// the start script stopped before the server ran (no server binary). A refusal exits with an error status.
bool plan_did_not_run(const RunResult &r, std::string_view reason) {
  return r.timed_out || r.status <= 0 || reason.starts_with(kStartScriptPrefix);
}

}  // namespace

bool PlanOutcome::loads() const { return plan && bool_at(*plan, "loads").value_or(false); }

std::string PlanOutcome::refusal() const {
  if (!plan) return error;
  if (const json::Value *problems = plan->get_array("problems"))
    for (const json::Value &pr : problems->arr)
      if (string_at(pr, "level") == "error") return string_at(pr, "text").value_or("");
  return "";
}

json::Value plan_json(const memory::Plan &p, bool server_running, const std::string &command) {
  const json::Value problems = problems_of(p, server_running);
  bool loads = true;
  for (const json::Value &pr : problems.arr) loads = loads && string_at(pr, "level") != "error";
  const double contexts = p.demand.context > 0 ? static_cast<double>(p.kv_tokens) / static_cast<double>(p.demand.context) : 0.0;
  return jobj({{"loads", jbool(loads)},
               {"cards", cards_of(p)},
               {"kv", jobj({{"pool_tokens", jint(p.kv_tokens)}, {"per_card_gib", jround(p.kv_gib, kGibDigits)}, {"contexts", jround(contexts, kGibDigits)}})},
               {"host",
                jobj({{"pinned_gib", jround(p.pinned_gib(), kGibDigits)},
                      {"free_gib", jround(p.available.host.available_gib, kGibDigits)},
                      {"prefix_cache_gib", jround(p.prefix_gib, kGibDigits)}})},
               {"experts", experts_of(p)},
               {"problems", problems},
               {"command", jstr(command)}});
}

json::Value refused_plan(const std::optional<std::string> &setting, const std::string &why) {
  json::Value problems = jarr();
  problems.push(jobj({{"level", jstr("error")}, {"setting", setting ? jstr(*setting) : jnull()}, {"text", jstr("Will not load: " + why)}, {"fixes", jarr()}}));
  return jobj({{"loads", jbool(false)},
               {"cards", jarr()},
               {"kv", jobj({{"pool_tokens", jint(0)}, {"per_card_gib", jint(0)}, {"contexts", jint(0)}})},
               {"host", jobj({{"pinned_gib", jint(0)}, {"free_gib", jint(0)}, {"prefix_cache_gib", jint(0)}})},
               {"experts", jnull()},
               {"problems", problems},
               {"command", jstr("")}});
}

std::optional<std::string> setting_of_reason(const Catalog &cat, std::string_view arch, const Values &values, std::string_view reason) {
  const std::string_view flag = reason.substr(0, reason.find_first_of(" :"));
  if (!flag.starts_with(kFlagLead)) return std::nullopt;
  const Spec *first = nullptr;
  for (const Spec &s : cat.specs) {
    if (s.flag != flag) continue;
    if (unused_reason(s, arch, values).empty()) return s.key;
    if (!first) first = &s;
  }
  return first ? std::optional<std::string>(first->key) : std::nullopt;
}

PlanRunner::PlanRunner(std::string root, std::string state_dir, const Catalog &cat) : root_(std::move(root)), state_dir_(std::move(state_dir)), cat_(cat) {}

std::string PlanRunner::next_env_file() const {
  std::error_code ec;
  std::filesystem::create_directories(state_dir_, ec);
  static_cast<void>(ensure_private_dir(state_dir_));  // a failure shows when the plan's file is written
  return join_path(state_dir_, "web-plan-" + std::to_string(getpid()) + "-" + std::to_string(serial_.fetch_add(1)) + ".env");
}

PlanOutcome PlanRunner::plan_of(const ModelInfo &m, const Values &launch_values, bool server_running) const {
  const std::string env = next_env_file();
  std::string err;
  if (!write_text_atomic(env, launch_env_text(cat_, launch_values, "the web console's memory plan"), &err)) return {.plan = std::nullopt, .error = err};
  const RunResult r = run_plan(env, root_, server_running);
  const std::optional<memory::Plan> p = read_plan(r);
  const LaunchCommand command = launch_command(root_, env, m.arch);
  std::error_code ec;
  std::filesystem::remove(env, ec);
  if (p) return {.plan = plan_json(*p, server_running, command.command), .error = {}};
  const std::string why = plan_error_of(r);
  if (plan_did_not_run(r, why)) return {.plan = std::nullopt, .error = why};
  return {.plan = refused_plan(setting_of_reason(cat_, m.arch, launch_values, why), why), .error = {}};
}

std::vector<PlanOutcome> PlanRunner::plans_of(const ModelInfo &m, const std::vector<Values> &launch_values, bool server_running) const {
  std::vector<std::future<PlanOutcome>> running;
  running.reserve(launch_values.size());
  for (const Values &v : launch_values)
    running.push_back(std::async(std::launch::async, [this, &m, &v, server_running] { return plan_of(m, v, server_running); }));
  std::vector<PlanOutcome> out;
  out.reserve(running.size());
  for (std::future<PlanOutcome> &f : running) out.push_back(f.get());
  return out;
}

}  // namespace xenithium::launch::web
