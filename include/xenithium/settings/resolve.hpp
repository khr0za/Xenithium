// Changed by khr0za.
// Xenithium · the resolver: one configuration from its layers, the way scripts/start-server.sh layered them, last wins:
//   defaults < the model's file < the setup's file < the caller's environment < the settings file < flags
// (the caller's XEN_MODEL_ENV wins over the settings file's). The model's file is models/<id>.env (a user file replaces
// the preset models/presets/<id>.env), found by XEN_MODEL_ENV or by the checkpoint it names; the setup's file is
// <id>.tp<N>.env for the arch's card count. Every value keeps where it came from (--explain).
#pragma once

#include <cstdint>
#include <functional>
#include <map>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "xenithium/serve/options.hpp"
#include "xenithium/settings/catalog.hpp"
#include "xenithium/settings/finding.hpp"
#include "xenithium/settings/profile.hpp"
#include "xenithium/settings/state_dir.hpp"

namespace xenithium::settings {

enum class LayerKind : uint8_t { defaults, model_file, setup_file, environment, settings_file, flags };
[[nodiscard]] std::string_view layer_name(LayerKind k);

struct Origin {
  LayerKind layer = LayerKind::defaults;
  std::string file{};  // the file the value was read from ("" for the environment, the flags and the defaults)
  int line = 0;
};

// The arch profile of a checkpoint folder (model::arch_settings_of: the library cannot call up to the model layer).
using ProfileOf = std::function<Profile(const std::string &model_dir)>;

struct ResolveInput {
  std::string root{};  // the project folder: models/, models/presets/ (relative paths from it)
  std::optional<std::string> settings_file{};  // nullopt or "": none; a named file that is missing is an error
  std::vector<std::pair<std::string, std::string>> environment{};  // the caller's environment (its XEN_* are read)
  std::vector<std::string> args{};  // catalog flags: --flag value, a presence flag alone
  ProfileOf profile_of{};
};

struct Resolved {
  Values values{};  // every catalog id, defaults filled in
  std::map<std::string, Origin, std::less<>> origins{};
  // what the server's environment gets beside the flags: the environment switches a file set, and the keys the catalog
  // does not know (a settings file's other lines, a model file's unknown XEN_ keys)
  std::vector<std::pair<std::string, std::string>> environment{};
  std::string model_file{}, setup_file{};  // the files applied ("" = none)
  Profile profile{};
  serve::Options options{};
  Report report{};  // file problems (missing, unknown or former keys) and flags that are not the catalog's
  std::vector<std::string> notes{};  // the lines a start prints ("start-server: per-model settings from ...")
  // An auto XEN_HOT_RANK whose file is missing in the experts folder while the checkout's old folder has one: the
  // server copies it before it reads the ranking (resolve itself writes nothing: the launcher previews with it).
  std::optional<RankingImport> ranking_import{};
};

[[nodiscard]] Resolved resolve(const ResolveInput &in);

// The calling process's environment, as ResolveInput::environment.
[[nodiscard]] std::vector<std::pair<std::string, std::string>> process_environment();

// How a command line names the server (scripts/start-server.sh runs it from the project folder).
inline constexpr std::string_view kServerProgram = "./build/blueshift-server";

// The equivalent explicit command line: every flag entry in catalog order at its resolved value (one per flag: the
// entry the arch reads), a flag left out when its value is empty and that is its default or the field's initialiser
// (XEN_HOT_RANK auto with no ranking: empty); shell-quoted.
[[nodiscard]] std::string command_line(const Resolved &r, std::string_view program);

// One line per value that is not its default (`all`: every value): "XEN_SLOTS = 8   models/x.tp2.env:4   (default 4)",
// then the files applied and the environment the server gets.
[[nodiscard]] std::string explain_text(const Resolved &r, bool all);

}  // namespace xenithium::settings
