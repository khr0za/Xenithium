// Changed by khr0za.
// Xenithium · `blueshift-launch --web [ADDR]` (run.hpp).
#include "run.hpp"

#include <signal.h>
#include <unistd.h>

#include <chrono>
#include <cstdio>
#include <stdexcept>
#include <thread>

#include "admin_token.hpp"
#include "assets.hpp"
#include "console.hpp"
#include "http_server.hpp"

namespace xenithium::launch::web {

namespace {

volatile sig_atomic_t g_stop_signal = 0;

void on_stop_signal(int sig) { g_stop_signal = sig; }

// How often the foreground thread looks for a stop signal.
constexpr std::chrono::milliseconds kSignalPoll{200};

void install_stop_handlers() {
  struct sigaction sa {};
  sa.sa_handler = on_stop_signal;
  sigemptyset(&sa.sa_mask);
  sigaction(SIGINT, &sa, nullptr);
  sigaction(SIGTERM, &sa, nullptr);
}

ConsolePaths paths_of(const WebOptions &o) {
  ConsolePaths p;
  p.root = o.root;
  p.models_dir = resolve_models_dir(o.root, o.models_dir);
  p.model_envs_dir = o.model_envs_dir.empty() ? join_path(o.root, "models") : o.model_envs_dir;
  p.state_dir = join_path(o.root, "build/launch");
  p.console_dir = join_path(p.model_envs_dir, "console");
  p.console_env_file = o.console_env;
  return p;
}

}  // namespace

int run_web_console(const WebOptions &o) {
  std::string error;
  const std::optional<Bind> bind = parse_bind(o.bind.empty() ? kDefaultBind : std::string_view(o.bind), error);
  if (!bind) {
    std::fprintf(stderr, "blueshift-launch: %s\n", error.c_str());
    return 2;
  }
  Console console({.paths = paths_of(o), .bind = *bind, .environment = AccessEnvironment::from_process()});
  std::optional<std::string> refused = console.access.refusal();
  if (!refused) refused = admin_token_refusal();
  if (refused) {
    std::fprintf(stderr, "blueshift-launch: %s\n", refused->c_str());
    return 2;
  }
  HttpServer http([&console](const http::Request &req, const Peer &peer, Response &res) { console.handle(req, peer, res); }, console.serve_limits());
  try {
    http.start(bind->host, bind->port);
  } catch (const std::runtime_error &e) {
    std::fprintf(stderr, "blueshift-launch: %s\n", e.what());
    return 2;
  }
  install_stop_handlers();
  console.start();
  const Bind shown{.host = bind->host == "0.0.0.0" ? std::string("127.0.0.1") : bind->host, .port = http.port(), .loopback = bind->loopback};
  std::printf("blueshift-launch: the web console is at http://%s/%s\n", shown.text().c_str(),
              assets_are_placeholder() ? " (this build holds a placeholder page: the app was built without Node.js)" : "");
  std::printf("  models %s; Ctrl-C stops the console (a server it launched keeps running)\n", tilde(console.paths.models_dir).c_str());
  std::fflush(stdout);
  while (!g_stop_signal) std::this_thread::sleep_for(kSignalPoll);
  std::printf("\nblueshift-launch: the web console stopped%s\n", console.server.state() == ServerState::stopped ? "" : "; the server keeps running");
  console.stop();
  http.stop();
  return 0;
}

}  // namespace xenithium::launch::web
