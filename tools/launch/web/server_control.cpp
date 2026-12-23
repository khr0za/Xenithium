// Xenithium · the server the console runs (server_control.hpp).
#include "server_control.hpp"

#include <signal.h>
#include <sys/wait.h>

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdlib>
#include <ctime>
#include <sstream>

#include "api_error.hpp"
#include "browser_values.hpp"
#include "clock.hpp"
#include "json_out.hpp"
#include "keys_file.hpp"
#include "launching.hpp"
#include "proc.hpp"

namespace xenithium::launch::web {

namespace {

using Clock = std::chrono::steady_clock;

// How often the watcher looks at the process, its log and its state.
constexpr std::chrono::milliseconds kWatchStep{500};
// How often the engine's own state (the status endpoint) is asked while a server runs; and how long one answer may take.
constexpr std::chrono::milliseconds kStatusPollEvery{1000};
constexpr std::chrono::milliseconds kStatusTimeout{800};
// A server asked to stop gets this long to end its requests and exit before SIGKILL (a restart, a job's stop).
constexpr std::chrono::seconds kStopWait{60};
constexpr std::chrono::seconds kKillWait{10};
// While draining, how often the engine's queue is read to see it idle.
constexpr std::chrono::milliseconds kDrainPollEvery{500};
// The log lines the state is read from when the engine has no status endpoint (tools/server/main.cpp prints them).
constexpr std::string_view kLoadedLine = "server: model loaded in ";
constexpr std::string_view kServingLine = "server: serving on ";
constexpr std::string_view kStubServingLine = "server: stub engine on ";
// The server's own default address when its command line names none (docs/server-env.md, XEN_HOST).
constexpr std::string_view kDefaultServerHost = "0.0.0.0";
// The exit status describe_exit / exit_reason use for "ended, status unknown" (a server adopted from its pid file).
constexpr int kUnknownExit = -1000;
constexpr double kBytesPerGb = 1e9;
// The last log lines searched for the reason a launch failed.
constexpr size_t kErrorSearchLines = 40;
// How long the kernel log is searched back from a server's start for an OOM kill of it.
constexpr long long kKernelLogSlackS = 60;
// The load bar's time left from the read rate once this much of the checkpoint is in: before it the reads are small
// files (config, tokenizer) and say nothing about the drive's rate.
constexpr double kMinReadForRateGb = 0.5;

// Sets a flag for the life of a scope (under the caller's lock discipline: the reset takes the lock).
class FlagScope {
 public:
  FlagScope(std::mutex &mu, bool &flag) : mu_(mu), flag_(flag) {}
  FlagScope(const FlagScope &) = delete;
  FlagScope &operator=(const FlagScope &) = delete;
  ~FlagScope() {
    std::lock_guard<std::mutex> g(mu_);
    flag_ = false;
  }

 private:
  std::mutex &mu_;
  bool &flag_;
};

std::optional<std::string> flag_value(const std::string &cmdline, std::string_view flag) {
  std::istringstream in(cmdline);
  std::string word, value;
  bool next = false, found = false;
  while (in >> word) {
    if (next) {
      value = word;
      found = true;
      next = false;
    }
    if (word == flag) next = true;
  }
  return found ? std::optional<std::string>(value) : std::nullopt;
}

std::optional<ServerState> state_named(std::string_view s) {
  if (s == "loading") return ServerState::loading;
  if (s == "warming") return ServerState::warming;
  if (s == "serving") return ServerState::serving;
  if (s == "draining") return ServerState::draining;
  return std::nullopt;
}

// The address the console reaches a server on: the one it listens on, or loopback for a wildcard.
std::string connect_host(const std::string &listen_host) {
  if (listen_host.empty() || listen_host == "0.0.0.0" || listen_host == "::" || listen_host == "[::]") return "127.0.0.1";
  return listen_host;
}

}  // namespace

std::string_view name_of(ServerState s) {
  switch (s) {
    case ServerState::stopped: return "stopped";
    case ServerState::loading: return "loading";
    case ServerState::warming: return "warming";
    case ServerState::serving: return "serving";
    case ServerState::draining: return "draining";
    case ServerState::restarting: return "restarting";
    case ServerState::stopping: return "stopping";
  }
  return "stopped";
}

ServerControl::Lease::~Lease() {
  if (!owner_) return;
  {
    std::lock_guard<std::mutex> g(owner_->mu_);
    owner_->busy_.reset();
  }
  owner_->publish_if_changed();
}

ServerControl::ServerControl(ServerPaths paths, const Catalog &catalog, const ModelShelf &shelf, EngineClient &engine, EventHub &hub, LogBook &log,
                             ActivityLog &activity, ConsoleAlerts &alerts, std::function<std::string()> admin_token)
    : paths_(std::move(paths)),
      catalog_(catalog),
      defaults_(defaults_of(catalog)),
      shelf_(shelf),
      engine_(engine),
      hub_(hub),
      log_(log),
      activity_(activity),
      alerts_(alerts),
      admin_token_(std::move(admin_token)) {}

ServerControl::~ServerControl() {
  watching_ = false;
  changed_.notify_all();
  if (watcher_.joinable()) watcher_.join();
  if (worker_.joinable()) worker_.join();
}

void ServerControl::start() {
  engine_events_ = hub_.on_engine_event([this](std::string_view name, std::string_view data) { on_engine_event(name, data); });
  watching_ = true;
  watch_once();
  watcher_ = std::thread([this] { watch_loop(); });
}

void ServerControl::set_hooks(Hooks h) {
  {
    std::lock_guard<std::mutex> g(mu_);
    hooks_ = std::move(h);
  }
  publish_if_changed();
}

// ---- what it is

ServerState ServerControl::state_locked() const {
  if (run_.pid < 0) return restarting_ ? ServerState::restarting : launching_ ? ServerState::loading : ServerState::stopped;
  if (stopping_) return restarting_ ? ServerState::restarting : ServerState::stopping;
  if (restarting_ && phase_ == ServerState::loading) return ServerState::restarting;
  return phase_;
}

ServerState ServerControl::state() const {
  std::lock_guard<std::mutex> g(mu_);
  return state_locked();
}

std::optional<std::string> ServerControl::model_id() const {
  std::lock_guard<std::mutex> g(mu_);
  return run_.pid > 0 ? run_.model_id : std::nullopt;
}

// The load bar of a server that is not serving yet: the engine's own progress when it sends one, else the bytes the
// process has read against the checkpoint's size (capped: it also reads a drafter and small files the size leaves out),
// a full bar once its log says the weights are in. The time left: the last load of this model, else the read rate so far.
json::Value ServerControl::load_locked() const {
  const double elapsed_s = std::chrono::duration<double>(Clock::now() - launched_at_).count();
  const double total_gb = progress_ && progress_->total_gb > 0 ? progress_->total_gb : run_.size_gb;
  const bool weights_in = phase_ == ServerState::warming;
  const double done_gb = progress_ ? progress_->done_gb : weights_in ? total_gb : std::min(run_.read_gb.value_or(0.0), total_gb);
  const std::string stage = progress_ ? progress_->stage : weights_in ? "Warming up" : "Reading the weights";
  const std::optional<std::string> &id = run_.model_id;
  const auto last = id ? last_load_s_.find(*id) : last_load_s_.end();
  json::Value eta = jnull();
  if (last != last_load_s_.end()) eta = jint(std::max<int64_t>(0, std::llround(last->second - elapsed_s)));
  else if (!weights_in && done_gb >= kMinReadForRateGb && total_gb > done_gb) eta = jint(std::llround(elapsed_s * (total_gb - done_gb) / done_gb));
  return jobj({{"stage", jstr(stage)},
               {"done_gb", jround(done_gb, 1)},
               {"total_gb", jround(total_gb, 1)},
               {"eta_s", eta},
               {"last_load_s", last != last_load_s_.end() ? jint(std::llround(last->second)) : jnull()}});
}

json::Value ServerControl::info_locked() const {
  const ServerState st = state_locked();
  const bool live = run_.pid > 0;
  const bool starting = st == ServerState::loading || st == ServerState::warming || st == ServerState::restarting;
  const json::Value load = live && starting ? load_locked() : jnull();
  const std::optional<std::string> model = live ? run_.model_id : last_model_id_;
  return jobj({{"state", jstr(name_of(st))},
               {"model_id", jstr_or_null(model)},
               {"pid", live ? jint(run_.pid) : jnull()},
               {"url", live && run_.port > 0 ? jstr("http://" + run_.host + ":" + std::to_string(run_.port)) : jnull()},
               {"started_at_ms", live ? jint_or_null(run_.started_at_ms) : jnull()},
               {"restart_pending", jbool(false)},
               {"pending_changes", jint(0)},
               {"preset", jnull()},
               {"load", load},
               {"busy", jstr_or_null(busy_)},
               {"error", error_}});
}

json::Value ServerControl::info() const {
  json::Value v;
  InfoDecorator decorate;
  {
    std::lock_guard<std::mutex> g(mu_);
    v = info_locked();
    decorate = hooks_.decorate_info;
  }
  if (decorate) decorate(v);  // outside the lock: the hook may ask this object again
  return v;
}

void ServerControl::publish_if_changed() {
  const std::string text = json::dump(info());
  {
    std::lock_guard<std::mutex> g(publish_mu_);
    if (text == last_published_) return;
    last_published_ = text;
  }
  hub_.publish("server", text);
}

std::optional<std::string> ServerControl::busy_reason() const {
  std::lock_guard<std::mutex> g(mu_);
  if (busy_) return *busy_;
  if (launching_) return std::string("a launch");
  if (restarting_) return std::string("a restart");
  return std::nullopt;
}

// ---- watching

void ServerControl::watch_loop() {
  while (watching_) {
    {
      std::unique_lock<std::mutex> lk(mu_);
      changed_.wait_for(lk, kWatchStep, [this] { return !watching_; });
    }
    if (!watching_) break;
    watch_once();
  }
}

void ServerControl::watch_once() {
  adopt_if_running();
  check_process();
  read_log();
  sample_load_reads();
  poll_engine_state();
  changed_.notify_all();  // a job waiting for the server to serve looks again
  publish_if_changed();
}

void ServerControl::set_endpoint_locked() {
  if (run_.pid > 0 && run_.port > 0) engine_.set_endpoint(EngineEndpoint{.host = connect_host(run_.host), .port = run_.port, .pid = run_.pid});
  else engine_.set_endpoint(std::nullopt);
}

void ServerControl::adopt_if_running() {
  {
    std::lock_guard<std::mutex> g(mu_);
    if (run_.pid > 0 || launching_ || restarting_) return;
  }
  // Only a server of this console's own account: the console sends it the admin token, and another local account's
  // process could name any address on its command line (--host) for that token to go to.
  std::optional<RecordedServer> recorded = recorded_server(paths_.state_dir);
  if (recorded && !owned_by_this_user(recorded->pid)) recorded.reset();
  std::vector<ProcInfo> servers = find_servers();
  std::erase_if(servers, [](const ProcInfo &p) { return !owned_by_this_user(p.pid); });
  Running r;
  if (recorded) {
    r.pid = recorded->pid;
    r.port = recorded->port;
    r.has_log = true;  // started by a launcher: its output is build/launch/server.log
  } else if (!servers.empty()) {
    r.pid = servers.front().pid;
    r.port = servers.front().port;
  } else {
    return;
  }
  std::string cmdline;
  for (const ProcInfo &p : servers)
    if (p.pid == r.pid) cmdline = p.cmdline;
  r.host = flag_value(cmdline, "--host").value_or(std::string(kDefaultServerHost));
  if (const std::optional<std::string> model = flag_value(cmdline, "--model")) {
    r.model_id = ModelShelf::id_of_path(*model);
    if (const std::optional<ModelInfo> m = shelf_.find(*r.model_id)) r.size_gb = static_cast<double>(m->bytes) / kBytesPerGb;
  }
  if (const double age_s = proc_age(r.pid); age_s >= 0) r.started_at_ms = unix_now_ms() - static_cast<int64_t>(age_s * 1000);
  {
    std::lock_guard<std::mutex> g(mu_);
    if (run_.pid > 0 || launching_ || restarting_) return;  // a launch got there first
    run_ = r;
    phase_ = ServerState::loading;  // until the engine or its log says more
    progress_.reset();
    stopping_ = false;
    error_ = jnull();
    engine_status_known_ = false;
    next_status_poll_ = Clock::time_point{};
    launched_at_ = Clock::now();
    if (r.model_id) last_model_id_ = r.model_id;
    set_endpoint_locked();
  }
  if (r.has_log) log_.follow_server_log(join_path(paths_.state_dir, "server.log"));
  activity_.note(ActivityLevel::info, "Found the running server (pid " + std::to_string(r.pid) + (r.model_id ? ", " + *r.model_id : std::string()) +
                                          (r.has_log ? ")" : "; started by hand, so without its log)"));
}

void ServerControl::check_process() {
  pid_t pid;
  bool child;
  {
    std::lock_guard<std::mutex> g(mu_);
    pid = run_.pid;
    child = run_.child;
  }
  if (pid <= 0) return;
  int code = INT_MIN;
  if (child) {
    int st = 0;
    const pid_t r = waitpid(pid, &st, WNOHANG);
    if (r == pid) code = WIFEXITED(st) ? WEXITSTATUS(st) : WIFSIGNALED(st) ? 128 + WTERMSIG(st) : kUnknownExit;
    else if (r < 0) code = kUnknownExit;
  } else if (!pid_alive(pid)) {
    code = kUnknownExit;
  }
  if (code != INT_MIN) handle_exit(pid, code);
}

std::string ServerControl::last_error_line() const {
  const std::vector<std::string> tail = log_.server_tail(kErrorSearchLines);
  for (auto it = tail.rbegin(); it != tail.rend(); ++it)
    if (tone_of(*it) == LogTone::error) return *it;
  for (auto it = tail.rbegin(); it != tail.rend(); ++it)
    if (!it->empty()) return *it;
  return {};
}

void ServerControl::handle_exit(pid_t pid, int code) {
  read_log();  // its last words
  bool asked, was_serving;
  std::optional<int64_t> started_ms;
  {
    std::lock_guard<std::mutex> g(mu_);
    if (run_.pid != pid) return;
    asked = stopping_;
    was_serving = phase_ == ServerState::serving || phase_ == ServerState::draining;
    started_ms = run_.started_at_ms;
  }
  std::string why;
  if (!asked) {  // outside the lock: exit_reason may read the kernel log (a few seconds)
    const long long since_s = (started_ms ? *started_ms / 1000 : static_cast<long long>(std::time(nullptr))) - kKernelLogSlackS;
    why = exit_reason(pid, code, since_s, false);
  }
  const std::string log_line = asked ? std::string() : last_error_line();
  const std::string message = "The server " + why + ". Open the log for the cause, then launch it again.";
  {
    std::lock_guard<std::mutex> g(mu_);
    run_ = Running{};
    phase_ = ServerState::stopped;
    progress_.reset();
    stopping_ = false;
    set_endpoint_locked();
    if (!asked) {
      restarting_ = false;
      error_ = jobj({{"at_ms", jint(unix_now_ms())}, {"message", jstr(message)}, {"log_line", log_line.empty() ? jnull() : jstr(log_line)}});
    }
  }
  changed_.notify_all();
  if (asked) {
    activity_.note(ActivityLevel::info, "Server stopped");
  } else {
    alerts_.raise({.id = "server-ended",
                   .level = AlertLevel::error,
                   .code = was_serving ? "server_crashed" : "launch_failed",
                   .title = was_serving ? "The server stopped unexpectedly." : "The server did not start.",
                   .text = message,
                   .setting = std::nullopt,
                   .at_ms = 0});
    activity_.note(ActivityLevel::error, was_serving ? "The server stopped unexpectedly" : "The server did not start");
  }
  publish_if_changed();
}

void ServerControl::read_log() {
  bool has_log;
  {
    std::lock_guard<std::mutex> g(mu_);
    has_log = run_.pid > 0 && run_.has_log;
  }
  if (!has_log) return;
  const std::vector<std::string> fresh = log_.poll_server_log();
  std::lock_guard<std::mutex> g(mu_);
  for (const std::string &line : fresh) {
    if (line.starts_with(kLoadedLine)) {  // "server: model loaded in 17.6 s (TP4); ..."
      if (run_.model_id) last_load_s_[*run_.model_id] = std::atof(line.c_str() + kLoadedLine.size());
      if (phase_ == ServerState::loading && !engine_status_known_) phase_ = ServerState::warming;
    } else if ((line.starts_with(kServingLine) || line.starts_with(kStubServingLine)) && !engine_status_known_) {
      phase_ = ServerState::serving;
    }
  }
}

void ServerControl::sample_load_reads() {
  pid_t pid;
  {
    std::lock_guard<std::mutex> g(mu_);
    if (run_.pid <= 0 || phase_ != ServerState::loading || progress_) return;
    pid = run_.pid;
  }
  const std::optional<uint64_t> read = proc_read_bytes(pid);  // outside the lock: a /proc read
  std::lock_guard<std::mutex> g(mu_);
  if (read && run_.pid == pid) run_.read_gb = static_cast<double>(*read) / kBytesPerGb;
}

void ServerControl::poll_engine_state() {
  {
    std::lock_guard<std::mutex> g(mu_);
    if (run_.pid <= 0 || stopping_ || Clock::now() < next_status_poll_) return;
    next_status_poll_ = Clock::now() + kStatusPollEvery;
  }
  const EngineReply reply = engine_.get("/xenithium/v1/status", client::kConsole, kStatusTimeout);
  std::optional<ServerState> seen;
  std::optional<int64_t> started;
  std::optional<bool> known;  // nullopt: no answer (still loading): what the log says stands
  if (reply.reachable && reply.status == status::kOk) {
    known = true;
    const json::Value v = reply.json();
    if (const std::optional<std::string> s = string_at(v, "state")) seen = state_named(*s);
    started = int_at(v, "started_at_ms");
  } else if (reply.reachable && reply.status == status::kNotFound) {
    known = false;  // no status endpoint: ready once the model list answers (its log says loading / warming)
    const EngineReply models = engine_.get("/v1/models", client::kConsole, kStatusTimeout);
    if (models.reachable && models.status == status::kOk) seen = ServerState::serving;
  }
  {
    std::lock_guard<std::mutex> g(mu_);
    if (run_.pid <= 0 || stopping_) return;
    if (known) engine_status_known_ = *known;
    if (seen) {
      phase_ = *seen;
      if (*seen != ServerState::loading) progress_.reset();
      if (*seen == ServerState::serving || *seen == ServerState::warming) restarting_ = false;
    }
    if (phase_ == ServerState::serving && !run_.started_at_ms) run_.started_at_ms = started.value_or(unix_now_ms());
  }
}

void ServerControl::on_engine_event(std::string_view name, std::string_view data) {
  if (name != "state") return;
  json::Value v;
  if (!json::parse(data, v)) return;
  std::lock_guard<std::mutex> g(mu_);
  if (run_.pid <= 0 || stopping_) return;
  if (const std::optional<std::string> s = string_at(v, "state"); s && state_named(*s)) phase_ = *state_named(*s);
  const json::Value *detail = v.get_object("detail");
  if (phase_ == ServerState::loading && detail)
    progress_ = LoadProgress{.stage = string_at(*detail, "stage").value_or("Loading weights"),
                             .done_gb = number_at(*detail, "done_gb").value_or(0),
                             .total_gb = number_at(*detail, "total_gb").value_or(0)};
  if (phase_ != ServerState::loading) progress_.reset();
  if (phase_ == ServerState::serving || phase_ == ServerState::warming) restarting_ = false;
}

// ---- actions

std::optional<std::string> ServerControl::refused_by_plan(const Values &launch_values, const ModelInfo &m) const {
  const std::string f = join_path(paths_.state_dir, "web-plan.env");
  std::string err;
  if (!write_text_atomic(f, launch_env_text(catalog_, launch_values, "the web console's launch check"), &err)) {
    log_.add(LogLevel::warn, LogSource::console, "memory plan not checked: " + err);
    return std::nullopt;
  }
  const RunResult r = run_plan(f, paths_.root, false);
  const std::optional<memory::Plan> plan = read_plan(r);
  if (!plan) {  // the plan could not run (no server binary, a resolver error): the launch itself will say more
    log_.add(LogLevel::warn, LogSource::console, "memory plan for " + m.name + " not available: " + plan_error_of(r));
    return std::nullopt;
  }
  for (const Issue &i : plan_issues(*plan, false))
    if (i.error) return i.msg;
  return std::nullopt;
}

void ServerControl::begin_launch(const LaunchRequest &r) {
  const std::optional<ModelInfo> model = shelf_.find(r.model_id);
  if (!model)
    throw ApiError(status::kNotFound, "not_found", r.model_id + " is not in " + tilde(shelf_.dir()) + ". Pick a model from the list.");
  const ModelSettings ms = read_model_settings(catalog_, defaults_, paths_.model_envs_dir, *model);
  Values values = ms.values;
  // Overrides come from presets a browser may have imported (a benchmark run, the Lab): held to the places a saved
  // value is (browser_values.hpp).
  const BrowserScope scope{.root = paths_.root, .model_dir = model->path, .models_dir = shelf_.dir(), .keys_file = paths_.api_keys_file};
  for (const auto &[k, v] : r.overrides) {
    if (const std::optional<std::string> why = browser_value_refusal(k, v, scope)) throw ApiError(status::kBadRequest, "invalid", k + " = " + v + ": " + *why + ".");
    values[k] = v;
  }
  Values launch_values = launch_values_of(catalog_, defaults_, model->arch, values);
  ensure_keys_file(paths_.api_keys_file);
  use_console_keys_file(launch_values, paths_.api_keys_file);
  const auto value = [&launch_values](const std::string &k) {
    const auto it = launch_values.find(k);
    return it == launch_values.end() ? std::string() : it->second;
  };
  const bool stub = value("XEN_STUB") == "1";
  if (model->arch.empty() && !stub)
    throw ApiError(status::kUnprocessable, "will_not_load",
                   r.model_id + " is not a checkpoint this engine serves" + (model->error.empty() ? "" : " (" + model->error + ")") + ". Pick another model.");
  if (!stub)
    if (const std::optional<std::string> refused = refused_by_plan(launch_values, *model))
      throw ApiError(status::kUnprocessable, "will_not_load", "The memory plan says it will not load. Change the settings it names in Configure.", refused);
  std::string preset = r.preset_name;
  PresetNamer namer;
  {
    std::lock_guard<std::mutex> g(mu_);
    namer = hooks_.preset_name_of;
  }
  if (preset.empty() && namer) preset = namer(r.model_id);
  std::vector<std::pair<std::string, std::string>> env = {{"XEN_PRESET_NAME", preset}};
  if (const std::string token = admin_token_ ? admin_token_() : std::string(); !token.empty()) env.emplace_back("XEN_ADMIN_TOKEN", token);
  std::vector<std::string_view> from_environment;
  for (const auto &kv : env) from_environment.push_back(kv.first);
  const int port = std::atoi(value("XEN_PORT").c_str());
  const StartedServer started = start_server({.root = paths_.root,
                                              .state_dir = paths_.state_dir,
                                              .env_text = launch_env_text(catalog_, launch_values, tilde(ms.file), from_environment),
                                              .port = port,
                                              .extra_env = env});
  if (started.pid < 0)
    throw ApiError(status::kInternal, "launch_failed", "The server did not start: " + started.error + ". Check that scripts/start-server.sh runs.");
  log_.follow_server_log(started.log_file);
  {
    std::lock_guard<std::mutex> g(mu_);
    run_ = Running{.pid = started.pid,
                   .child = true,
                   .port = port,
                   .host = value("XEN_HOST").empty() ? std::string(kDefaultServerHost) : value("XEN_HOST"),
                   .model_id = r.model_id,
                   .started_at_ms = std::nullopt,
                   .has_log = true,
                   .size_gb = static_cast<double>(model->bytes) / kBytesPerGb};
    phase_ = ServerState::loading;
    progress_.reset();
    stopping_ = false;
    error_ = jnull();
    engine_status_known_ = false;
    next_status_poll_ = Clock::time_point{};
    launched_at_ = Clock::now();
    last_model_id_ = r.model_id;
    set_endpoint_locked();
  }
  alerts_.clear("server-ended");
  activity_.note(ActivityLevel::info, "Launched " + r.model_id + (preset.empty() ? std::string() : " with preset " + preset) + (stub ? " (stub engine)" : ""));
}

void ServerControl::launch(const LaunchRequest &r) {
  {
    std::lock_guard<std::mutex> g(mu_);
    if (busy_) throw ApiError(status::kConflict, "busy", "A " + *busy_ + " has the server. Wait for it or cancel it.");
    if (launching_ || restarting_) throw ApiError(status::kConflict, "busy", "The server is already starting. Wait for it.");
    if (run_.pid > 0)
      throw ApiError(status::kConflict, "busy",
                     "A server is already running (pid " + std::to_string(run_.pid) + "). Stop it first, or restart it with the saved settings.");
    launching_ = true;
  }
  publish_if_changed();
  {
    FlagScope done(mu_, launching_);
    begin_launch(r);
  }
  publish_if_changed();
}

void ServerControl::signal_server(int sig) {
  std::lock_guard<std::mutex> g(mu_);
  if (run_.pid <= 0) return;
  if (sig == SIGTERM && !stopping_) stop_sent_ = Clock::now();
  stopping_ = true;
  kill(run_.pid, sig);
}

bool ServerControl::wait_until_gone(std::chrono::seconds timeout) {
  std::unique_lock<std::mutex> lk(mu_);
  return changed_.wait_for(lk, timeout, [this] { return run_.pid <= 0 || !watching_; }) && run_.pid <= 0;
}

bool ServerControl::drain_and_stop(int drain_timeout_s) {
  bool serving;
  {
    std::lock_guard<std::mutex> g(mu_);
    if (run_.pid <= 0) return true;
    serving = phase_ == ServerState::serving;
    if (serving) phase_ = ServerState::draining;
  }
  publish_if_changed();
  if (serving) {
    const EngineReply drain = engine_.post("/xenithium/v1/drain", jobj({{"timeout_s", jint(drain_timeout_s)}}));
    if (drain.reachable && (drain.status == status::kAccepted || drain.status == status::kOk)) {
      const auto deadline = Clock::now() + std::chrono::seconds(drain_timeout_s);
      while (Clock::now() < deadline && watching_) {  // running replies finish; then it is idle
        const json::Value s = engine_.get("/xenithium/v1/status", client::kConsole, kStatusTimeout).json();
        const json::Value *queue = s.is_object() ? s.get_object("queue") : nullptr;
        if (queue && int_at(*queue, "running").value_or(1) == 0 && int_at(*queue, "waiting").value_or(1) == 0) break;
        std::this_thread::sleep_for(kDrainPollEvery);
      }
    } else {
      log_.add(LogLevel::warn, LogSource::console, "the engine did not drain (" + (drain.reachable ? "status " + std::to_string(drain.status) : drain.error) +
                                                       "): stopping it now; replies in flight end");
    }
  }
  signal_server(SIGTERM);
  if (wait_until_gone(kStopWait)) return true;
  log_.add(LogLevel::warn, LogSource::console, "the server did not stop within " + std::to_string(kStopWait.count()) + " s: sending SIGKILL");
  signal_server(SIGKILL);
  return wait_until_gone(kKillWait);
}

void ServerControl::restart_worker(std::string model_id, int drain_timeout_s) {
  activity_.note(ActivityLevel::info, "Restarting " + model_id);
  const bool stopped = drain_and_stop(drain_timeout_s);
  bool cancelled;
  {
    std::lock_guard<std::mutex> g(mu_);
    cancelled = restart_cancelled_ || !stopped || !watching_;
    if (cancelled) restarting_ = false;
  }
  if (cancelled) {
    if (!stopped) activity_.note(ActivityLevel::error, "The restart stopped: the old server did not end");
    publish_if_changed();
    return;
  }
  try {
    begin_launch({.model_id = model_id, .preset_name = {}, .overrides = {}});
  } catch (const ApiError &e) {
    {
      std::lock_guard<std::mutex> g(mu_);
      restarting_ = false;
      error_ = jobj({{"at_ms", jint(unix_now_ms())}, {"message", jstr(e.what())}, {"log_line", jstr_or_null(e.details())}});
    }
    alerts_.raise({.id = "server-ended", .level = AlertLevel::error, .code = e.code(), .title = "The server did not start again.", .text = e.what(), .setting = std::nullopt, .at_ms = 0});
    activity_.note(ActivityLevel::error, "The restart failed: " + std::string(e.what()));
  }
  publish_if_changed();
}

void ServerControl::restart(int drain_timeout_s) {
  std::string model;
  {
    std::lock_guard<std::mutex> g(mu_);
    if (busy_) throw ApiError(status::kConflict, "busy", "A " + *busy_ + " has the server. Wait for it or cancel it.");
    if (launching_ || restarting_) throw ApiError(status::kConflict, "busy", "The server is already starting. Wait for it.");
    const std::optional<std::string> id = run_.pid > 0 ? run_.model_id : last_model_id_;
    if (!id) throw ApiError(status::kConflict, "busy", "No model to restart: the running server's model is not known. Stop it and launch one.");
    model = *id;
    restarting_ = true;
    restart_cancelled_ = false;
  }
  if (worker_.joinable()) worker_.join();  // the last restart's thread (it ended: restarting_ was false)
  worker_ = std::thread([this, model, drain_timeout_s] { restart_worker(model, drain_timeout_s); });
  publish_if_changed();
}

void ServerControl::stop() {
  {
    std::lock_guard<std::mutex> g(mu_);
    if (busy_) throw ApiError(status::kConflict, "busy", "A " + *busy_ + " has the server. Cancel it to stop the server.");
    if (restarting_) restart_cancelled_ = true;
    if (run_.pid <= 0) return;
  }
  bool kill_now;
  {
    std::lock_guard<std::mutex> g(mu_);
    kill_now = stopping_ && Clock::now() - stop_sent_ > kKillAfter;
  }
  signal_server(kill_now ? SIGKILL : SIGTERM);
  activity_.note(kill_now ? ActivityLevel::warn : ActivityLevel::info, kill_now ? "Server killed (SIGKILL): it did not stop" : "Stopping the server");
  publish_if_changed();
}

void ServerControl::cancel() {
  bool loading;
  {
    std::lock_guard<std::mutex> g(mu_);
    if (busy_) throw ApiError(status::kConflict, "busy", "A " + *busy_ + " has the server. Cancel it first.");
    if (restarting_) restart_cancelled_ = true;
    const ServerState st = state_locked();
    loading = run_.pid > 0 && (st == ServerState::loading || st == ServerState::warming || st == ServerState::restarting);
  }
  if (loading) {
    signal_server(SIGTERM);
    activity_.note(ActivityLevel::info, "Load cancelled");
  }
  publish_if_changed();
}

// ---- jobs

std::optional<ServerControl::Lease> ServerControl::try_reserve(std::string what) {
  {
    std::lock_guard<std::mutex> g(mu_);
    if (busy_ || launching_ || restarting_) return std::nullopt;
    busy_ = std::move(what);
  }
  publish_if_changed();
  return Lease(this);
}

std::optional<std::string> ServerControl::stop_and_wait(const Lease &, int drain_timeout_s) {
  const std::optional<std::string> served = model_id();
  drain_and_stop(drain_timeout_s);
  return served;
}

std::optional<std::string> ServerControl::launch_and_wait(const Lease &, const LaunchRequest &r, std::chrono::seconds timeout) {
  {
    std::lock_guard<std::mutex> g(mu_);
    if (run_.pid > 0) return "a server is still running (pid " + std::to_string(run_.pid) + ")";
    launching_ = true;
  }
  try {
    FlagScope done(mu_, launching_);
    begin_launch(r);
  } catch (const ApiError &e) {
    return std::string(e.what()) + (e.details() ? " " + *e.details() : std::string());
  }
  std::unique_lock<std::mutex> lk(mu_);
  changed_.wait_for(lk, timeout, [this] { return run_.pid <= 0 || phase_ == ServerState::serving || !watching_; });
  if (phase_ == ServerState::serving && run_.pid > 0) return std::nullopt;
  if (run_.pid <= 0) return error_.is_object() ? string_at(error_, "message").value_or("the server ended") : std::string("the server ended");
  return "the server did not serve within " + std::to_string(timeout.count()) + " s";
}

}  // namespace xenithium::launch::web
