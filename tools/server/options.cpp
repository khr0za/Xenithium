// Changed by khr0za.
// blueshift-server's command line: every flag comes from the settings catalog (src/settings/catalog/: its value, default
// and description; docs/server-env.md is generated from it) and each value is checked against its setting there; then
// the whole configuration is judged against the model's arch profile (src/arch/<id>/settings.cpp: what it reads,
// refuses and limits). Model-specific resolution (an arch's `auto` values) is in its serving backend.
//
//   blueshift-server --model DIR [options]      --help: the flags with their defaults; --help all: the hidden ones too
//   blueshift-server --stub --model DIR ...     GPU-less: a scripted engine behind the real server
//   blueshift-server --plan [idle] --model DIR  the load's memory plan as JSON, no model load: on the cards' free VRAM
//                                               now (sysman, read-only), or `idle` cards (the card table); --check: the
//                                               same. Exit 2 when it does not fit (the plan still printed).
//   blueshift-server --settings FILE [flags]    the layers of a settings file (settings::resolve: the model's and the
//                                               setup's files, the environment, FILE, then the flags); "" = no file.
//                                               With --print-command: the equivalent explicit command, then exit;
//                                               with --explain [all]: where each value comes from, then exit.
#include "options.hpp"

#include <unistd.h>

#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "xenithium/model/arch.hpp"
#include "xenithium/settings/catalog.hpp"
#include "xenithium/settings/check.hpp"
#include "xenithium/settings/profile.hpp"
#include "xenithium/settings/render.hpp"
#include "xenithium/settings/resolve.hpp"
#include "xenithium/util/env.hpp"
#include "xenithium/util/secrets.hpp"

namespace xenithium::server_cli {

namespace {

namespace st = settings;


int refuse(const std::string &message) {
  std::fprintf(stderr, "%s\n", message.c_str());
  return 2;
}

int refuse(const st::Finding &f, std::string_view flag) {
  std::string m = f.headline(flag);
  if (!f.fix.empty()) m += "\n  fix: " + f.fix;
  return refuse(m);
}

// The command line's own words (not settings): the run's mode and the settings file.
struct Modes {
  std::optional<std::string> settings{};  // --settings FILE
  serve::Options::Plan plan = serve::Options::Plan::off;  // --plan [idle] / --check
  bool print_command = false;
  std::optional<bool> explain{};  // --explain [all]: true = every value
  std::vector<std::string> flags{};  // the rest: catalog flags and their values
};

// Splits argv into the modes and the flags; -1 to go on, else an exit code (--help printed: 0).
int split(int argc, char **argv, Modes &m) {
  for (int i = 1; i < argc; ++i) {
    const std::string_view a = argv[i];
    const bool next_is_all = i + 1 < argc && std::string_view(argv[i + 1]) == "all";
    const bool next_is_idle = i + 1 < argc && std::string_view(argv[i + 1]) == "idle";
    if (a == "--help" || a == "-h") {
      std::fputs(st::help_text(next_is_all).c_str(), stdout);
      return 0;
    }
    if (a == "--plan" || a == "--check") {
      m.plan = next_is_idle ? serve::Options::Plan::idle : serve::Options::Plan::measured;
      i += next_is_idle ? 1 : 0;
    } else if (a == "--print-command") m.print_command = true;
    else if (a == "--explain") m.explain = next_is_all, i += next_is_all ? 1 : 0;
    else if (a == "--settings") {
      if (i + 1 >= argc) return refuse("--settings needs a file (\"\" = none)");
      m.settings = argv[++i];
    } else
      m.flags.emplace_back(a);
  }
  return -1;
}

// The flags one by one (no settings file): each value checked against its setting.
int parse_flags(const std::vector<std::string> &flags, serve::Options &o) {
  for (size_t i = 0; i < flags.size(); ++i) {
    const std::string_view a = flags[i];
    const st::Setting *s = st::catalog().find_flag(a);
    if (!s) return refuse("unknown option " + std::string(a) + " (blueshift-server --help; docs/server-env.md)");
    if (s->presence_flag) {
      if (!s->bind.set(o, "1")) return refuse(std::string(a) + ": not a switch");
      continue;
    }
    if (i + 1 >= flags.size()) return refuse(std::string(a) + " needs a value");
    const std::string_view v = flags[++i];
    if (const auto f = st::check_flag_value(a, v)) return refuse(*f, a);
    if (!s->bind.set(o, v)) return refuse(std::string(a) + " " + std::string(v) + ": not a value of its field");
  }
  return -1;
}

// The ids of the settings the flags name (both entries of a shared flag: --tp names XEN_TP and XEN_Q38_TP; the check
// judges the one the arch reads). The flags were parsed already: an unknown one does not reach here.
std::vector<std::string> flag_ids(const std::vector<std::string> &flags) {
  std::vector<std::string> ids;
  for (size_t i = 0; i < flags.size(); ++i) {
    const st::Setting *s = st::catalog().find_flag(flags[i]);
    if (!s) continue;
    for (const st::Setting &e : st::catalog().all())
      if (e.flag == s->flag) ids.emplace_back(e.id());
    if (!s->presence_flag) ++i;  // its value
  }
  return ids;
}

// The environment switches and other keys a settings file set reach this process's reads (two run before main) by a
// second start of the server with them in its environment: once, when one differs from the environment it has.
void apply_environment(const st::Resolved &r, char **argv) {
  if (util::env_is_one(kSettingsApplied.data())) {
    unsetenv(kSettingsApplied.data());  // the bridge's own guard: not passed on to what the server starts
    return;
  }
  std::string changed;
  for (const auto &[k, v] : r.environment) {
    if (util::env_text(k.c_str()) == v) continue;
    setenv(k.c_str(), v.c_str(), 1);
    changed += (changed.empty() ? "" : ", ") + k;
  }
  if (changed.empty()) return;
  setenv(kSettingsApplied.data(), "1", 1);
  std::fprintf(stderr, "server: starting again with the settings files' environment (%s)\n", changed.c_str());
  std::fflush(stderr);
  execv("/proc/self/exe", argv);
  std::fprintf(stderr, "server: could not start again (%s); the environment switches stay unset\n", std::strerror(errno));
}

// A resolver layer as the config endpoint names it; nullopt for the defaults (a value nobody set).
std::optional<server::SettingSource> source_of(st::LayerKind layer) {
  switch (layer) {
    case st::LayerKind::defaults: return std::nullopt;
    case st::LayerKind::model_file:
    case st::LayerKind::setup_file:
    case st::LayerKind::settings_file: return server::SettingSource::file;
    case st::LayerKind::environment: return server::SettingSource::env;
    case st::LayerKind::flags: return server::SettingSource::flag;
  }
  return std::nullopt;
}

// A ranking the checkout's old folder still holds for an auto XEN_HOT_RANK: copied to the experts folder before the
// load reads it (state_dir.hpp); a copy that fails leaves the run on the default placement, said with the fix.
void import_ranking_of(const st::Resolved &r) {
  if (!r.ranking_import) return;
  const st::RankingImport &c = *r.ranking_import;
  if (const std::optional<std::string> error = st::import_ranking(c))
    std::fprintf(stderr, "server: hot-expert ranking: %s; this run starts from the default placement (copy the file there to keep it)\n",
                 error->c_str());
  else
    std::fprintf(stderr, "server: hot-expert ranking %s: copied from the checkout's old folder (%s)\n", c.to.c_str(), c.from.c_str());
}

// --settings: the layers resolved into `o` (or printed: --print-command, --explain), each value's layer into `prov`.
int resolve_settings(const Modes &m, char **argv, serve::Options &o, Provenance &prov) {
  const st::Resolved r = st::resolve({.root = std::filesystem::current_path().string(),
                                      .settings_file = m.settings,
                                      .environment = st::process_environment(),
                                      .args = m.flags,
                                      .profile_of = model::arch_settings_of});
  if (!util::env_is_one(kSettingsApplied.data())) {  // said once (not again on the second start)
    for (const std::string &n : r.notes) std::fprintf(stderr, "%s\n", n.c_str());
    for (const st::Finding &f : r.report.findings)
      if (f.severity == st::Severity::notice) std::fprintf(stderr, "server: %s\n", f.message.c_str());
  }
  if (const st::Finding *f = r.report.first_error()) return refuse(f->message);
  if (m.print_command) {
    std::printf("%s\n", st::command_line(r, st::kServerProgram).c_str());
    return 0;
  }
  if (m.explain) {
    std::fputs(st::explain_text(r, *m.explain).c_str(), stdout);
    return 0;
  }
  import_ranking_of(r);
  apply_environment(r, argv);
  o = r.options;
  prov.settings_file = m.settings && !m.settings->empty() ? *m.settings : r.model_file;
  for (const auto &[id, origin] : r.origins)
    if (const std::optional<server::SettingSource> s = source_of(origin.layer)) prov.sources.emplace(id, *s);
  return -1;
}

}  // namespace

int parse(int argc, char **argv, serve::Options &o, std::vector<std::string> &command_line, Provenance &provenance) {
  Modes m;
  if (const int rc = split(argc, argv, m); rc >= 0) return rc;
  if (!m.settings && (m.print_command || m.explain)) return refuse("--print-command and --explain read the layers of --settings FILE (\"\" = none)");
  if (const int rc = m.settings ? resolve_settings(m, argv, o, provenance) : parse_flags(m.flags, o); rc >= 0) return rc;
  o.plan = m.plan;
  if (o.model_dir.empty()) return refuse("--model DIR is required (the tokenizer and chat format come from it, also with --stub)");
  command_line = flag_ids(m.flags);
  if (!m.settings)
    for (const std::string &id : command_line) provenance.sources.emplace(id, server::SettingSource::flag);
  return -1;
}

std::vector<server::SettingReport> setting_reports(const serve::Options &o, const Provenance &provenance) {
  constexpr std::string_view kAuto = "auto";  // the word a setting's default uses for "the runtime picks"
  const st::Values values = st::values_of(o);
  std::vector<server::SettingReport> out;
  for (const st::Setting &s : st::catalog().all()) {
    if (s.key.empty() || !s.bound()) continue;  // flag-only words and values the server does not take
    const auto v = values.find(s.id());
    if (v == values.end()) continue;
    const auto from = provenance.sources.find(s.id());
    server::SettingReport r{.key = std::string(s.key),
                            .value = v->second,
                            .source = from != provenance.sources.end() ? from->second
                                      : v->second == kAuto        ? server::SettingSource::auto_value
                                                                  : server::SettingSource::default_value,
                            .resolved = v->second};
    if (util::secret_name(s.key)) r.value = r.resolved = std::nullopt;
    else if (v->second == kAuto) r.resolved = std::nullopt;
    out.push_back(std::move(r));
  }
  return out;
}

std::vector<std::string> inexact_settings(const serve::Options &o) {
  const st::Values values = st::values_of(o);
  std::vector<std::string> out;
  for (const st::Setting &s : st::catalog().all()) {
    if (s.key.empty() || s.output == st::Output::same) continue;
    const auto v = values.find(s.id());
    if (v != values.end() && v->second != st::catalog().default_of(s)) out.emplace_back(s.key);
  }
  return out;
}

int check_settings(const serve::Options &o, std::span<const std::string> command_line) {
  const st::Values values = st::values_of(o);
  const st::Profile profile = model::arch_settings_of(o.model_dir);
  const st::Report report = st::check({.values = values, .profile = profile, .spelling = st::Spelling::flag, .command_line = command_line});
  for (const st::Finding &f : report.findings) {
    const std::string text = st::headline_of(f, st::Spelling::flag);
    switch (f.severity) {
      case st::Severity::error: std::fprintf(stderr, "%s\n", text.c_str()); break;
      case st::Severity::warning:
      case st::Severity::unused: std::fprintf(stderr, "server: warning: %s\n", text.c_str()); break;
      case st::Severity::notice: std::fprintf(stderr, "server: %s\n", text.c_str()); break;
    }
  }
  return report.ok() ? -1 : 2;
}

}  // namespace xenithium::server_cli
