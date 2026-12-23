// Changed by khr0za.
// blueshift-server's command line: the flags of the settings catalog, each value checked against its setting
// (serve::Options holds the values), then the configuration judged against the model's arch profile.
#pragma once

#include <map>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "xenithium/serve/options.hpp"
#include "xenithium/server/server.hpp"

namespace xenithium::server_cli {

// Set on the server's second start after it put a settings file's environment switches into its environment (--settings).
inline constexpr std::string_view kSettingsApplied = "XEN_SETTINGS_APPLIED";

// Where the values came from (GET /xenithium/v1/config): the settings file the start read, and each setting id's layer
// (an id not listed has its default).
struct Provenance {
  std::string settings_file{};  // --settings FILE, else the model's file the resolver applied; empty = none
  std::map<std::string, server::SettingSource, std::less<>> sources{};
};

// Parses argv into `o`, and into `command_line` the ids of the settings it names as flags (check_settings refuses a
// flag the model's arch does not read), and where each value came from into `provenance`. Returns -1 to go on, else
// the exit code (0 after --help, 2 on a bad option; the message is printed).
int parse(int argc, char **argv, serve::Options &o, std::vector<std::string> &command_line, Provenance &provenance);

// Every keyed setting the server takes, at its value, with where it came from; a secret (util::secret_name) without
// its value. `auto` stays unresolved: the runtime picks it inside the load.
[[nodiscard]] std::vector<server::SettingReport> setting_reports(const serve::Options &o, const Provenance &provenance);

// The settings whose value differs from the default and changes the output bits (Output::numerics, run_to_run).
[[nodiscard]] std::vector<std::string> inexact_settings(const serve::Options &o);

// Judges the options as a whole against the arch of --model's checkpoint (settings::check up to the model stage):
// prints every finding (errors, warnings, values that are not used) and returns -1 to go on, else 2.
int check_settings(const serve::Options &o, std::span<const std::string> command_line);

}  // namespace xenithium::server_cli
