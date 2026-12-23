// Changed by khr0za.
// Xenithium · the server the console runs: launch, restart (drain first), stop, cancel, and what state it is in.
// The same server is found and controlled whoever started it: the console (scripts/start-server.sh with the model's
// settings, as the terminal launcher does), the terminal launcher (build/launch/server.pid), or a start by hand (any
// running blueshift-server, without its log). State comes from the process, the engine's own state (the status
// endpoint and the event stream's state events) and, for an engine without them, its log lines.
//
//   stopped -> loading -> warming -> serving -> draining (restart) -> restarting -> warming -> serving
//   any running state -> stopping -> stopped;  a process that ends unasked -> stopped with `error` and an alert
//
// A job that needs the server to itself (a benchmark, a lab experiment) reserves it: while a Lease is held, launch,
// restart and stop from the API answer 409 busy, and the job stops and launches the server through the lease.
#pragma once

#include <sys/types.h>

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <functional>
#include <map>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <thread>

#include "activity.hpp"
#include "alerts.hpp"
#include "engine_client.hpp"
#include "events.hpp"
#include "logbook.hpp"
#include "models.hpp"
#include "settings.hpp"
#include "xenithium/util/json.hpp"

namespace xenithium::launch::web {

enum class ServerState { stopped, loading, warming, serving, draining, restarting, stopping };
[[nodiscard]] std::string_view name_of(ServerState s);

struct LaunchRequest {
  std::string model_id{};
  std::string preset_name{};  // passed as XEN_PRESET_NAME ("" = none; the engine reports it in the status endpoint)
  Values overrides{};  // over the model's saved settings (a benchmark's values); empty = as saved
};

struct ServerPaths {
  std::string root{};  // the repo: scripts/start-server.sh
  std::string state_dir{};  // build/launch: launch.env, server.log, server.pid (shared with the terminal launcher)
  std::string model_envs_dir{};  // models/: the per-model settings files
  std::string api_keys_file{};  // models/console/keys.json: a launch names it (XEN_API_KEYS_FILE) once it exists
};

class ServerControl {
 public:
  // Ends the reservation when destroyed.
  class Lease {
   public:
    Lease(Lease &&o) noexcept : owner_(o.owner_) { o.owner_ = nullptr; }
    Lease &operator=(Lease &&) = delete;
    Lease(const Lease &) = delete;
    ~Lease();

   private:
    friend class ServerControl;
    explicit Lease(ServerControl *owner) : owner_(owner) {}
    ServerControl *owner_;
  };

  using InfoDecorator = std::function<void(json::Value &info)>;
  using PresetNamer = std::function<std::string(const std::string &model_id)>;
  // What the settings and presets module adds: the saved preset's label, restart_pending and pending_changes in
  // info(), and the preset name a launch passes (XEN_PRESET_NAME) when the request names none.
  struct Hooks {
    InfoDecorator decorate_info{};
    PresetNamer preset_name_of{};
  };

  ServerControl(ServerPaths paths, const Catalog &catalog, const ModelShelf &shelf, EngineClient &engine, EventHub &hub, LogBook &log,
                ActivityLog &activity, ConsoleAlerts &alerts, std::function<std::string()> admin_token);
  ~ServerControl();
  ServerControl(const ServerControl &) = delete;
  ServerControl &operator=(const ServerControl &) = delete;

  // Finds a running server (the pid file, else any blueshift-server) and starts watching. The server outlives the
  // console: destroying this object stops the watching only.
  void start();

  // The GET /api/server body.
  [[nodiscard]] json::Value info() const;
  [[nodiscard]] ServerState state() const;
  [[nodiscard]] std::optional<std::string> model_id() const;
  [[nodiscard]] std::string engine_url() const { return engine_.base_url(); }

  // The API's actions. Each returns once the action is under way (the answer is 202) or throws ApiError: 409 `busy`
  // (a job holds the server, or a launch is under way), 404 `not_found` (no such model), 422 `will_not_load` (the
  // memory plan refuses: details carry its reason).
  void launch(const LaunchRequest &r);
  void restart(int drain_timeout_s);
  // SIGTERM; a second stop after kKillAfter of stopping sends SIGKILL (the terminal launcher's "Kill now").
  void stop();
  // Ends a load or a restart under way; a serving server is left alone.
  void cancel();

  // A reservation for a job; nullopt while another job, a launch or a restart is under way (busy_reason says which).
  [[nodiscard]] std::optional<Lease> try_reserve(std::string what);
  [[nodiscard]] std::optional<std::string> busy_reason() const;
  // Under a lease: drains the server (the drain endpoint, up to drain_timeout_s), stops it and waits until it is gone.
  // The model it served; nullopt when none ran.
  std::optional<std::string> stop_and_wait(const Lease &lease, int drain_timeout_s);
  // Under a lease: launches and waits until it serves. nullopt when it does; else why not.
  std::optional<std::string> launch_and_wait(const Lease &lease, const LaunchRequest &r, std::chrono::seconds timeout);

  // Hooks of the settings and presets module (part of the module interface; none = no preset, nothing pending).
  void set_hooks(Hooks h);

  // A second stop this long after the first sends SIGKILL.
  static constexpr std::chrono::seconds kKillAfter{5};

 private:
  struct Running {
    pid_t pid = -1;
    bool child = false;  // started by this console: waitpid gives its exit status
    int port = 0;
    std::string host{};  // the address it listens on, as its settings give it
    std::optional<std::string> model_id{};
    std::optional<int64_t> started_at_ms{};
    bool has_log = false;  // its output is build/launch/server.log
    double size_gb = 0;  // the checkpoint on disk (the load bar's total); 0 = not known
    std::optional<double> read_gb{};  // what the process has read while it loads (proc_read_bytes), for the load bar
  };
  struct LoadProgress {
    std::string stage{};
    double done_gb = 0;
    double total_gb = 0;
  };

  void watch_loop();
  void watch_once();
  void adopt_if_running();
  void check_process();
  void read_log();
  void sample_load_reads();
  void poll_engine_state();
  void on_engine_event(std::string_view name, std::string_view data);
  void handle_exit(pid_t pid, int code);
  void publish_if_changed();
  void set_endpoint_locked();

  void begin_launch(const LaunchRequest &r);  // the launch itself: plan, spawn, record; throws ApiError
  bool drain_and_stop(int drain_timeout_s);  // false: the server did not end
  void restart_worker(std::string model_id, int drain_timeout_s);
  bool wait_until_gone(std::chrono::seconds timeout);
  void signal_server(int sig);

  [[nodiscard]] ServerState state_locked() const;
  [[nodiscard]] json::Value info_locked() const;
  [[nodiscard]] json::Value load_locked() const;
  [[nodiscard]] std::optional<std::string> refused_by_plan(const Values &launch_values, const ModelInfo &m) const;
  [[nodiscard]] std::string last_error_line() const;

  ServerPaths paths_;
  const Catalog &catalog_;
  Values defaults_;
  const ModelShelf &shelf_;
  EngineClient &engine_;
  EventHub &hub_;
  LogBook &log_;
  ActivityLog &activity_;
  ConsoleAlerts &alerts_;
  std::function<std::string()> admin_token_;

  mutable std::mutex mu_;
  std::condition_variable changed_;  // the process ended, or the state moved
  Running run_{};
  ServerState phase_ = ServerState::stopped;  // of a live process: loading, warming, serving, draining
  std::optional<LoadProgress> progress_{};  // the engine's own load progress (the event stream's state detail)
  bool stopping_ = false;
  std::chrono::steady_clock::time_point stop_sent_{};
  bool restarting_ = false;
  bool restart_cancelled_ = false;  // stop or cancel during a restart: it does not launch again
  bool launching_ = false;  // between a launch's checks and its spawn
  std::optional<std::string> busy_{};  // the job holding the lease
  std::optional<std::string> last_model_id_{};  // what a restart launches while nothing runs
  json::Value error_{};  // {at_ms, message, log_line} after a failed launch or a crash; null otherwise
  std::map<std::string, double> last_load_s_{};  // by model id: the last load's seconds (the server's log)
  std::chrono::steady_clock::time_point launched_at_{};
  bool engine_status_known_ = false;  // the status endpoint answered this run (until then, and without one, its log says the state)
  std::chrono::steady_clock::time_point next_status_poll_{};
  Hooks hooks_{};
  std::mutex publish_mu_;
  std::string last_published_{};

  std::atomic<bool> watching_{false};
  std::thread watcher_{};
  std::thread worker_{};  // a restart in progress
  EventHub::Subscription engine_events_{};
};

}  // namespace xenithium::launch::web
