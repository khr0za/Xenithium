// Changed by khr0za.
// Xenithium · the web console's context: the paths it works in, the settings catalog, and the services every module
// uses. A module is one function `void add_<name>_routes(Router &, Console &)`, listed once in modules.cpp; it adds
// its routes and reaches the rest through this object:
//
//   void add_example_routes(Router &router, Console &c) {
//     router.add("POST", "/api/example/{model_id}", [&c](Call &call) {
//       const std::string id = call.param("model_id");
//       const json::Value body = call.body();                       // 400 invalid unless a JSON object
//       if (c.server.state() != ServerState::serving)
//         throw ApiError(status::kConflict, "busy", "The server is not serving. Launch it in Serve.");
//       const EngineReply r = c.engine.get("/xenithium/v1/stats");   // admin token + X-Xenithium-Client added
//       c.events.publish("example", jobj({{"model_id", jstr(id)}}));  // to every open /api/events stream
//       c.activity.note(ActivityLevel::info, "Example ran on " + id);
//       reply_json(call.res, status::kOk, r.json());
//     });
//   }
//
// A job that needs the server to itself takes c.server.try_reserve("benchmark") and stops / launches it through the
// lease; a module that needs the engine's ticks listens with c.events.on_engine_event(); one that keeps its own file
// section reads and writes it with c.store.get<T>() / put(); one that has a snapshot for new streams (power now)
// registers it with c.on_stream_open(); one with a background thread (the power sampler) adds it with c.add_worker().
#pragma once

#include <cstddef>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "access.hpp"
#include "activity.hpp"
#include "alerts.hpp"
#include "client_usage.hpp"
#include "engine_client.hpp"
#include "engine_relay.hpp"
#include "events.hpp"
#include "http_server.hpp"
#include "logbook.hpp"
#include "models.hpp"
#include "plan_runner.hpp"
#include "preset_lookup.hpp"
#include "preset_shelf.hpp"
#include "router.hpp"
#include "server_control.hpp"
#include "settings.hpp"
#include "settings_files.hpp"
#include "store.hpp"

namespace xenithium::launch::web {

struct ConsolePaths {
  std::string root{};  // the repo: scripts/, build/, models/
  std::string models_dir{};  // the checkpoints (resolve_models_dir)
  std::string model_envs_dir{};  // models/: the per-model settings files and models/presets/
  std::string state_dir{};  // build/launch: launch.env, server.log, server.pid (shared with the terminal launcher)
  std::string console_dir{};  // models/console: console.json, keys.json, logs/, energy/, bench/, lab/, versions/
  std::string console_env_file{};  // console.env (--console-env): its sign-in lines, read and written by AccessControl; "" = none
};

struct ConsoleOptions {
  ConsolePaths paths{};
  Bind bind{};
  AccessEnvironment environment{};
};

class Console {
 public:
  explicit Console(ConsoleOptions options);
  ~Console();
  Console(const Console &) = delete;
  Console &operator=(const Console &) = delete;

  // Starts watching the server and relaying the engine's events. Without it (tests) the services answer as stopped.
  void start();
  void stop();
  // The HTTP entry: Host check, static files, the write header, the session, then the routes.
  void handle(const http::Request &req, const Peer &peer, Response &res);
  // The same checks on a request's head alone, before its body is read: the body size its path may bring (1 MiB; the
  // imports and the engine proxy, which carries images, 256 MiB), or nullopt once refused through `res`.
  std::optional<size_t> admit_head(const http::Request &head, const Peer &peer, Response &res);
  // The limits the console's HttpServer runs with: admit_head, and the defaults for connections and slow clients.
  [[nodiscard]] ServeLimits serve_limits();

  // What a new /api/events stream gets after the server, the alerts and engine.reset (a module's own snapshot).
  using StreamOpener = std::function<void(Subscriber &)>;
  void on_stream_open(StreamOpener opener);
  void open_stream(Subscriber &s) const;

  // A module's background work (the power sampler): start() runs `begin`, stop() runs `end`. Without start() (tests)
  // nothing runs.
  struct Worker {
    std::function<void()> begin{};
    std::function<void()> end{};
  };
  void add_worker(Worker w);

  // Today's use per client name (the power module's ledger), for the Keys screen; every name zero without a source.
  void set_client_usage(ClientUsageSource source);
  [[nodiscard]] std::map<std::string, ClientUsage> client_usage(const std::vector<std::string> &names) const;

  // A model's settings preset by id, from the presets module (preset_lookup.hpp); nullopt without a source.
  void set_preset_source(PresetSource source);
  [[nodiscard]] std::optional<PresetSettings> preset_settings(const std::string &model_id, const std::string &preset_id) const;

  // The services, in construction order (each may use the ones above it).
  const ConsolePaths paths;
  const Catalog catalog;
  ConsoleStore store;
  EventHub events;
  LogBook log;
  ActivityLog activity;
  ConsoleAlerts alerts;
  ModelShelf models;
  EngineClient engine;
  ServerControl server;
  EngineRelay relay;
  AccessControl access;
  Router router;
  // The settings files, the presets and the memory plan (settings_files.hpp, preset_shelf.hpp, plan_runner.hpp).
  // Shared: the server's hooks hold them while its watcher may still ask, after this object's own members are gone.
  std::shared_ptr<SettingsFiles> settings_files = std::make_shared<SettingsFiles>(paths, catalog, models, events);
  std::shared_ptr<PresetShelf> presets = std::make_shared<PresetShelf>(paths, catalog, store, *settings_files);
  const PlanRunner plans{paths.root, paths.state_dir, catalog};

 private:
  std::vector<StreamOpener> openers_;
  std::vector<Worker> workers_;
  ClientUsageSource client_usage_{};
  PresetSource preset_source_{};
};

}  // namespace xenithium::launch::web
