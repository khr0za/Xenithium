// Changed by khr0za.
// Xenithium · starting a server, shared by the launcher's screens and the web console (launching.hpp).
#include "launching.hpp"

#include <sys/stat.h>

#include <algorithm>
#include <cstdio>
#include <filesystem>
#include <fstream>

#include "xenithium/model/arch.hpp"
#include "xenithium/settings/resolve.hpp"

namespace xenithium::launch {

namespace {

// The setup a model without a setup value in its file starts with: scripts/start-server.sh's default card count.
constexpr const char *kDefaultSetup = "2";
// The memory plan of one settings file takes ~0.4 s; past this it is reported as timed out.
constexpr int kPlanTimeoutMs = 15000;
constexpr int kMsPerSecond = 1000;
// How the server and scripts/start-server.sh start their stderr lines (tools/server/options.cpp check_settings, the
// resolver's notes): what plan_error_of reads past to find the reason.
constexpr std::string_view kServerPrefix = "server: ";
constexpr std::string_view kWarningPrefix = "warning: ";
constexpr std::string_view kScriptPrefix = "start-server: ";
// The server's setting that names the API keys file (src/settings/catalog/queue.cpp).
constexpr const char *kApiKeysFileKey = "XEN_API_KEYS_FILE";

std::string value_of(const Values &v, const std::string &key) {
  const auto it = v.find(key);
  return it == v.end() ? std::string() : it->second;
}

}  // namespace

Values launch_values_of(const Catalog &cat, const Values &defaults, std::string_view arch, const Values &from) {
  Values v = from;
  for (const auto &s : cat.specs)
    if (!unused_reason(s, arch, from).empty()) v[s.key] = s.allow_empty ? "" : value_of(defaults, s.key);
  return v;
}

std::string launch_env_text(const Catalog &cat, const Values &v, std::string_view source, std::span<const std::string_view> from_environment) {
  std::string out = "# Written by blueshift-launch from " + std::string(source) + "; read by scripts/start-server.sh (SERVE_ENV).\n"
                    "XEN_MODEL_ENV=\n";  // every value is below: no per-model file under them
  for (const auto &s : cat.specs) {
    if (std::ranges::find(from_environment, std::string_view(s.key)) != from_environment.end()) continue;
    const std::string x = value_of(v, s.key);
    if (s.diag && x.empty()) continue;
    out += settings::env_line(s.key, x) + "\n";
  }
  return out;
}

RunResult run_plan(const std::string &env_file, const std::string &root, bool idle) {
  return run_capture({"bash", "scripts/start-server.sh"}, {{"SERVE_ENV", env_file}, {"SERVE_PLAN", idle ? "idle" : "1"}}, root, kPlanTimeoutMs);
}

std::optional<memory::Plan> read_plan(const RunResult &r) {
  memory::Plan p;
  for (size_t at = 0; at < r.out.size();) {  // the JSON line among what the script printed
    const size_t end = std::min(r.out.find('\n', at), r.out.size());
    if (r.out.compare(at, 1, "{") == 0 && memory::from_json(std::string_view(r.out).substr(at, end - at), p)) return p;
    at = end + 1;
  }
  return std::nullopt;
}

std::string plan_error_of(const RunResult &r) {
  if (r.timed_out) return "the memory plan timed out after " + std::to_string(kPlanTimeoutMs / kMsPerSecond) + " s";
  // The server prints a refused setting bare ("--kv int8-v4h: one of ..."), its other failures as "server: ...", its
  // warnings as "server: warning: ...", and the resolver's notes and the script's own refusals as "start-server: ...".
  // A warning or a note can come last, so the reason is the last line that is neither; a script line only when nothing
  // else was printed (the script stopped before the server ran: no server binary).
  std::string reason, script_line;
  for (size_t at = 0; at < r.err.size();) {
    const size_t end = std::min(r.err.find('\n', at), r.err.size());
    std::string_view line = std::string_view(r.err).substr(at, end - at);
    at = end + 1;
    if (line.starts_with(kServerPrefix)) line.remove_prefix(kServerPrefix.size());
    if (line.empty() || line.starts_with(kWarningPrefix)) continue;
    (line.starts_with(kScriptPrefix) ? script_line : reason) = std::string(line);
  }
  if (!reason.empty()) return reason;
  if (!script_line.empty()) return script_line;
  return "the memory plan failed (status " + std::to_string(r.status) + ")";
}

LaunchCommand launch_command(const std::string &root, const std::string &env_file, std::string_view arch) {
  const std::string fallback_arch(arch);
  const auto profile_of = [&fallback_arch](const std::string &dir) {
    settings::Profile p = model::arch_settings_of(dir);
    return p.arch.empty() && !fallback_arch.empty() ? model::arch_settings(fallback_arch) : p;
  };
  const settings::Resolved r =
      settings::resolve({.root = root, .settings_file = env_file, .environment = settings::process_environment(), .profile_of = profile_of});
  if (const settings::Finding *e = r.report.first_error()) return {.command = {}, .error = e->message};
  std::string command = settings::command_line(r, settings::kServerProgram);
  const std::string home = home_dir();
  for (size_t at; !home.empty() && (at = command.find(home)) != std::string::npos;) command.replace(at, home.size(), "~");
  return {.command = command, .error = {}};
}

std::string preset_seed(const std::string &user_path, const std::string &header) {
  std::string text;
  if (!read_text(preset_env_path(user_path), text)) return "";
  size_t at = 0;
  while (at < text.size() && text[at] == '#') {
    const size_t nl = text.find('\n', at);
    at = nl == std::string::npos ? text.size() : nl + 1;
  }
  return header + text.substr(at);
}

Values setup_values_over(const Catalog &cat, const Values &defaults, const Values &model_file_values, const std::string &setup_path) {
  std::string text;
  const Values file = read_text(readable_env_path(setup_path), text) ? EnvFile::parse(text).values() : Values{};
  Values out;
  for (const auto &s : cat.specs) {
    if (is_shared_setting(s)) continue;
    const auto f = file.find(s.key);
    const auto m = model_file_values.find(s.key);
    out[s.key] = f != file.end() ? f->second : m != model_file_values.end() ? m->second : value_of(defaults, s.key);
  }
  return out;
}

ModelSettings read_model_settings(const Catalog &cat, const Values &defaults, const std::string &model_envs_dir, const ModelInfo &model) {
  ModelSettings ms;
  std::string f = find_model_env(model_envs_dir, model.path);
  if (f.empty()) f = model_env_new_path(model_envs_dir, model.path);
  std::string text;
  ms.file_exists = read_text(is_file(f) ? f : readable_env_path(f), text);  // the user's file, else the shipped preset
  ms.file = user_env_path(f);
  ms.values = defaults;
  Values file_values;
  if (ms.file_exists)
    for (const auto &[k, v] : EnvFile::parse(text).values())
      if (cat.find(k)) ms.values[k] = v, file_values[k] = v;
  ms.values["XEN_MODEL"] = model.path;
  if (const std::string key = setup_key_of(model.arch); !key.empty()) {
    const std::string setup = value_of(ms.values, key).empty() ? kDefaultSetup : value_of(ms.values, key);
    ms.setup_file = setup_env_path(ms.file, setup);
    for (auto &[k, v] : setup_values_over(cat, defaults, file_values, ms.setup_file)) ms.values[k] = std::move(v);
  }
  const std::string served = value_of(ms.values, "XEN_SERVED_NAME");
  if (!model.name.empty() && (served.empty() || served == value_of(defaults, "XEN_SERVED_NAME"))) ms.values["XEN_SERVED_NAME"] = model.name;
  return ms;
}

StartedServer start_server(const ServerStart &s) {
  StartedServer out;
  mkdir(join_path(s.root, "build").c_str(), 0755);
  if (!ensure_private_dir(s.state_dir, &out.error)) return out;
  const std::string env = join_path(s.state_dir, "launch.env");
  out.log_file = join_path(s.state_dir, "server.log");
  if (!write_text_atomic(env, s.env_text, &out.error)) return out;
  // the previous launch's output is kept once, as server.prev.log (still a .log for editors and viewers)
  if (is_file(out.log_file)) std::rename(out.log_file.c_str(), join_path(s.state_dir, "server.prev.log").c_str());
  out.pid = spawn_server(s.root, env, out.log_file, s.extra_env, out.error);
  if (out.pid < 0) return out;
  std::ofstream(join_path(s.state_dir, "server.pid")) << out.pid << " " << s.port << "\n";
  return out;
}

std::string console_keys_file(const std::string &model_envs_dir) {
  return join_path(join_path(model_envs_dir, std::string(kConsoleDirName)), std::string(kConsoleKeysFileName));
}

void use_console_keys_file(Values &launch_values, const std::string &keys_file) {
  if (!value_of(launch_values, kApiKeysFileKey).empty() || !is_file(keys_file)) return;
  std::error_code ec;
  const std::filesystem::path absolute = std::filesystem::absolute(keys_file, ec);
  launch_values[kApiKeysFileKey] = ec ? keys_file : absolute.string();
}

std::optional<RecordedServer> recorded_server(const std::string &state_dir) {
  std::ifstream f(join_path(state_dir, "server.pid"));
  long pid = 0;
  int port = 0;
  if (!(f >> pid >> port) || pid <= 0 || !pid_alive(static_cast<pid_t>(pid))) return std::nullopt;
  std::ifstream c("/proc/" + std::to_string(pid) + "/comm");
  std::string comm;
  std::getline(c, comm);
  if (!engine_comm(comm, "serve")) return std::nullopt;  // the kernel cuts blueshift-server to 15 characters
  return RecordedServer{.pid = static_cast<pid_t>(pid), .port = port};
}

}  // namespace xenithium::launch
