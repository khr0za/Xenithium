// Changed by khr0za.
// Xenithium · an arch's settings profile: what its runtime has (capabilities), the keys it reads beyond them, its
// tighter bounds, its own rules and the checkpoint's limits. Each arch states it in its host file
// (src/arch/<id>/settings.cpp) behind the arch registry (model::arch_settings); the library never names an arch.
#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "xenithium/settings/catalog.hpp"
#include "xenithium/settings/rule.hpp"

namespace xenithium::settings {

// An arch's tighter form of one setting (checked at the model stage, on a setting that is used).
struct Narrow {
  std::string_view key{};
  std::optional<double> lo{}, hi{};  // XEN_SLOTS 1..8
  int64_t multiple_of = 0;
  std::vector<std::string_view> without{};  // values this arch does not take (int8-v4)
  std::string_view why{};  // the message for a value in `without` or off `multiple_of`; else the range's
};

// A setting this arch does not read whose non-default value (any, or one of `values`) the server refuses, where the
// setting's own answer (Setting::unsupported) is to ignore it.
struct Unread {
  std::string_view key{};
  std::vector<std::string_view> values{};  // empty = any value but the default
  std::string_view why{};
};

// What a path setting's file holds, judged where the readers of the formats live (the model layer). nullopt = fine.
struct PathVerdict {
  std::string message{};
  bool warning = false;  // the server starts anyway (without the feature)
};
using PathCheck = std::optional<PathVerdict> (*)(PathRole role, const std::string &path);

struct Profile {
  std::string_view arch{};  // "" = no model: every setting applies, no arch rule runs
  Capabilities has{};
  std::vector<std::string_view> reads{};  // keys it reads beyond its capabilities, by name (the only way for one that needs arch_listed)
  std::vector<Narrow> narrow{};
  std::vector<Unread> refuses_unread{};
  std::vector<Rule> rules{};  // the arch's rules, evaluated before the generic ones
  std::string_view setup_key{};  // XEN_TP / XEN_Q38_TP: picks <id>.tp<N>.env
  int64_t max_context = 0;  // the longest max context the attention kernels take (0 = no limit)
  int64_t trained_positions = 0;  // the checkpoint's positions past which the load scales the rotary (0 = unknown)
  int64_t max_hot = 0;  // the routed experts over all MoE layers (the cap of XEN_HOT; 0 = none)
  bool windowed_rotary = false;  // the rotary attends within windows: no YaRN past the trained positions
  PathCheck check_path = nullptr;  // the checkpoint, drafter and bank formats (model::arch_settings sets it)
};

[[nodiscard]] bool applies(const Setting &s, const Profile &p);
[[nodiscard]] const Narrow *narrow_of(const Profile &p, std::string_view key);

}  // namespace xenithium::settings
