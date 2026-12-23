// Changed by khr0za.
// Xenithium · `blueshift-launch --web [ADDR]`: the web console in the foreground until Ctrl-C or SIGTERM. A server it
// launched keeps running after it ends (as with the terminal launcher), and the next start finds it again.
#pragma once

#include <string>

namespace xenithium::launch::web {

struct WebOptions {
  std::string root{};  // the repo
  std::string models_dir{};  // --models: the checkpoints ("" = server.env's XEN_MODELS_DIR, else <root>/models)
  std::string model_envs_dir{};  // --model-envs ("" = <root>/models)
  std::string bind{};  // --web ADDR ("" = 127.0.0.1:8800)
  std::string console_env{};  // --console-env FILE: the console's settings file, whose sign-in lines it reads and writes
};

// Exit status: 0 after a stop by signal, 2 when it must not or cannot start (the reason printed).
int run_web_console(const WebOptions &o);

}  // namespace xenithium::launch::web
