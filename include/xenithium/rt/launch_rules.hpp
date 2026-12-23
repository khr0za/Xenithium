// Xenithium · the launch rules by name, and a form forced on one of them for a measurement (XEN_LAUNCH_FORMS).
// A launch rule picks one of a kernel's bit-neutral forms from the launch profile and the call (the GDN scan's
// staging: kernels/linear_attention/gdn_scan_stage.hpp), or from the fabric's cards (a two-card call's rows:
// rt/pair_rows.hpp). This table names each rule and its forms in the order of the
// rule's enum, so one setting can force a form for an A/B on any card and the load log can say what is forced. A new
// rule is a LaunchRule value, a row here, and a `forced` check at the top of its rule function.
// Host-only (no SYCL): rt resolves the forced forms with the launch profile when a fabric opens.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>

namespace xenithium::rt {

enum class LaunchRule : uint8_t {
  gdn_scan_stage,  // kernels::GdnScanStage
  qsa_score,  // kernels::QsaScoreForm
  gdn_core16,  // kernels::GdnCore16Form
  gdn_tree8_save,  // kernels::GdnTree8Save
  pair_rows,  // rt::PairRowsForm
};

struct LaunchRuleInfo {
  LaunchRule rule;
  std::string_view name;  // the XEN_LAUNCH_FORMS key
  std::span<const std::string_view> forms;  // in the order of the rule's enum
};

inline constexpr std::string_view kGdnScanStageFormNames[] = {"slm80", "slm64"};
inline constexpr std::string_view kQsaScoreFormNames[] = {"group", "quad"};
inline constexpr std::string_view kGdnCore16FormNames[] = {"wide", "rows8x2"};
inline constexpr std::string_view kGdnTree8SaveFormNames[] = {"slm", "tree-s"};
inline constexpr std::string_view kPairRowsFormNames[] = {"even", "by-card"};

inline constexpr std::array kLaunchRules = {
    LaunchRuleInfo{.rule = LaunchRule::gdn_scan_stage, .name = "gdn-scan-stage", .forms = kGdnScanStageFormNames},
    LaunchRuleInfo{.rule = LaunchRule::qsa_score, .name = "qsa-score", .forms = kQsaScoreFormNames},
    LaunchRuleInfo{.rule = LaunchRule::gdn_core16, .name = "gdn-core16", .forms = kGdnCore16FormNames},
    LaunchRuleInfo{.rule = LaunchRule::gdn_tree8_save, .name = "gdn-tree8-save", .forms = kGdnTree8SaveFormNames},
    LaunchRuleInfo{.rule = LaunchRule::pair_rows, .name = "pair-rows", .forms = kPairRowsFormNames},
};

// kLaunchRules is indexed by the enum: row i is rule i.
consteval bool launch_rules_in_enum_order() {
  for (size_t i = 0; i < kLaunchRules.size(); ++i)
    if (static_cast<size_t>(kLaunchRules[i].rule) != i) return false;
  return true;
}
static_assert(launch_rules_in_enum_order(), "kLaunchRules lists the rules in the order of LaunchRule");

[[nodiscard]] constexpr const LaunchRuleInfo &launch_rule_info(LaunchRule r) { return kLaunchRules[static_cast<size_t>(r)]; }

// The forms forced on the rules (an index into the rule's forms); a rule without one decides from the profile.
struct LaunchForms {
  std::array<std::optional<uint8_t>, kLaunchRules.size()> by_rule{};

  [[nodiscard]] constexpr std::optional<uint8_t> forced(LaunchRule r) const { return by_rule[static_cast<size_t>(r)]; }
  [[nodiscard]] constexpr bool any() const {
    for (const auto &f : by_rule)
      if (f) return true;
    return false;
  }
  constexpr bool operator==(const LaunchForms &) const = default;
  // "rule=form, ..." of the forced ones (empty when none): the load log's text.
  [[nodiscard]] std::string describe() const {
    std::string out;
    for (const LaunchRuleInfo &r : kLaunchRules)
      if (const auto f = forced(r.rule)) out += (out.empty() ? "" : ",") + std::string(r.name) + "=" + std::string(r.forms[*f]);
    return out;
  }
};

namespace launch_rules_detail {

inline std::string choices_of(const LaunchRuleInfo &r) {
  std::string all;
  for (std::string_view f : r.forms) all += (all.empty() ? "" : "|") + std::string(f);
  return all;
}

inline std::string rule_names() {
  std::string all;
  for (const LaunchRuleInfo &r : kLaunchRules) all += (all.empty() ? "" : ", ") + std::string(r.name);
  return all;
}

inline std::string_view trimmed(std::string_view s) {
  while (!s.empty() && s.front() == ' ') s.remove_prefix(1);
  while (!s.empty() && s.back() == ' ') s.remove_suffix(1);
  return s;
}

}  // namespace launch_rules_detail

// XEN_LAUNCH_FORMS: "rule=form" entries separated by commas ("gdn-scan-stage=slm64"); empty = every rule decides.
// Throws std::invalid_argument naming the entry and the names or forms it could have been.
[[nodiscard]] inline LaunchForms parse_launch_forms(std::string_view text) {
  namespace d = launch_rules_detail;
  LaunchForms out;
  while (!d::trimmed(text).empty()) {
    const size_t comma = text.find(',');
    const std::string_view entry = d::trimmed(text.substr(0, comma));
    text = comma == std::string_view::npos ? std::string_view{} : text.substr(comma + 1);
    const size_t eq = entry.find('=');
    if (eq == std::string_view::npos)
      throw std::invalid_argument("XEN_LAUNCH_FORMS: '" + std::string(entry) + "' is not rule=form (rules: " + d::rule_names() + ")");
    const std::string_view name = d::trimmed(entry.substr(0, eq)), form = d::trimmed(entry.substr(eq + 1));
    const LaunchRuleInfo *rule = nullptr;
    for (const LaunchRuleInfo &r : kLaunchRules)
      if (r.name == name) rule = &r;
    if (!rule) throw std::invalid_argument("XEN_LAUNCH_FORMS: no launch rule '" + std::string(name) + "' (rules: " + d::rule_names() + ")");
    std::optional<uint8_t> index;
    for (size_t i = 0; i < rule->forms.size(); ++i)
      if (rule->forms[i] == form) index = static_cast<uint8_t>(i);
    if (!index)
      throw std::invalid_argument("XEN_LAUNCH_FORMS: " + std::string(name) + " has no form '" + std::string(form) + "' (" + d::choices_of(*rule) + ")");
    out.by_rule[static_cast<size_t>(rule->rule)] = index;
  }
  return out;
}

}  // namespace xenithium::rt
