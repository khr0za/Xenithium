// Changed by khr0za.
// Xenithium · starting a server, shared by the launcher's screens and the web console: the values a launch hands the
// start script, the settings file it writes for it, the memory plan of a settings file, a model's own settings, and
// the pid file that lets a later launcher (terminal or web) find the server again.
#pragma once

#include <sys/types.h>

#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "proc.hpp"
#include "settings.hpp"
#include "xenithium/memory/plan.hpp"

namespace xenithium::launch {

// The values a launch uses: settings that do not apply to the model's arch go back to their default (empty when the
// setting allows it), so the command line carries only what the model reads.
[[nodiscard]] Values launch_values_of(const Catalog &cat, const Values &defaults, std::string_view arch, const Values &from);

// The settings file a launch hands scripts/start-server.sh (SERVE_ENV): every catalog key, an empty diagnostic switch
// left out, and XEN_MODEL_ENV empty so no per-model file is layered under them. `source` names where the values came
// from in its first line (the edited file). `from_environment` names keys the launch sets in the server's environment
// instead (ServerStart::extra_env): they are left out, because a line in the file, even an empty one, wins over the
// environment.
[[nodiscard]] std::string launch_env_text(const Catalog &cat, const Values &v, std::string_view source,
                                          std::span<const std::string_view> from_environment = {});

// The server's --plan on a settings file (SERVE_PLAN=1; idle = on idle cards, for a launch that stops a server first).
[[nodiscard]] RunResult run_plan(const std::string &env_file, const std::string &root, bool idle);
// A plan's JSON (printed also when it does not fit: its error finding says why); nullopt when there is none.
[[nodiscard]] std::optional<memory::Plan> read_plan(const RunResult &r);
// A failed plan's reason: the server's error line (never a warning or the resolver's notes), the start script's own
// refusal when the server did not run, or that it timed out.
[[nodiscard]] std::string plan_error_of(const RunResult &r);

// The command scripts/start-server.sh will run for a launch settings file (launch_env_text): the server's own resolver
// over it, $HOME shortened to ~. `arch` stands in when the checkpoint's config does not load in full (a partial copy).
struct LaunchCommand {
  std::string command{};  // "" when the resolver refuses the values
  std::string error{};  // the resolver's first error; "" when there is a command
};
[[nodiscard]] LaunchCommand launch_command(const std::string &root, const std::string &env_file, std::string_view arch);

// The text a user's settings file starts from when it does not exist yet: the shipped preset's lines
// (preset_env_path) under `header`, the preset's own leading comment left out (it describes the preset). "" when no
// preset is shipped for `user_path`.
[[nodiscard]] std::string preset_seed(const std::string &user_path, const std::string &header);

// One model's settings as a launch of it uses them: the defaults, its own settings file (the user's models/<id>.env,
// else the shipped preset) and its current setup's file (models/<id>.tp<N>.env) over it - the order
// scripts/start-server.sh layers them in. The served name takes the checkpoint's folder name when the file leaves it
// blank or at its default.
struct ModelSettings {
  std::string file{};  // the user's path of the model's file (written by a save; may not exist yet)
  bool file_exists = false;  // the user's file or its preset was read
  std::string setup_file{};  // the setup's file, the user's path; "" = the arch has no setups
  Values values{};  // every catalog key
};
[[nodiscard]] ModelSettings read_model_settings(const Catalog &cat, const Values &defaults, const std::string &model_envs_dir,
                                                const ModelInfo &model);
// The setup part of a model's values (every setting but the shared ones): the setup file's value, else the model
// file's, else the default.
[[nodiscard]] Values setup_values_over(const Catalog &cat, const Values &defaults, const Values &model_file_values,
                                       const std::string &setup_path);

// The files of one launch, under the launcher's state directory (build/launch): launch.env (the values), server.log
// (the output; the previous launch's is kept as server.prev.log) and server.pid ("PID PORT").
struct ServerStart {
  std::string root{};  // the repo: scripts/start-server.sh runs from it
  std::string state_dir{};
  std::string env_text{};  // launch_env_text of the values
  int port = 0;  // the port the settings give the server (recorded in the pid file)
  std::vector<std::pair<std::string, std::string>> extra_env{};  // set in the server's environment only
};
struct StartedServer {
  pid_t pid = -1;  // -1 = it did not start (error says why)
  std::string log_file{};
  std::string error{};
};
[[nodiscard]] StartedServer start_server(const ServerStart &s);

// The web console's folder under models/ and the API keys file its Keys screen keeps there; the server reads that
// file through XEN_API_KEYS_FILE.
inline constexpr std::string_view kConsoleDirName = "console";
inline constexpr std::string_view kConsoleKeysFileName = "keys.json";
[[nodiscard]] std::string console_keys_file(const std::string &model_envs_dir);
// A launch's values with XEN_API_KEYS_FILE naming `keys_file` (made absolute: the start script runs from the repo)
// when that file exists and the values name no keys file of their own, so a server started from either launcher checks
// the keys the console keeps. Without the file the values are left as they are.
void use_console_keys_file(Values &launch_values, const std::string &keys_file);

// The server a pid file names, when it still runs as blueshift-server: the one an earlier launcher started.
struct RecordedServer {
  pid_t pid = -1;
  int port = 0;
};
[[nodiscard]] std::optional<RecordedServer> recorded_server(const std::string &state_dir);

}  // namespace xenithium::launch
