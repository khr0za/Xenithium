// Xenithium · the rules between settings: what a setting needs to be read, what is refused together, what only warns.
// A rule is data (a Condition over the values) where it can be, a predicate where it cannot; one evaluator (check.hpp)
// judges them wherever a configuration is judged: the server at start, the launcher, `--check`, a dashboard.
#pragma once

#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "xenithium/settings/catalog.hpp"
#include "xenithium/settings/finding.hpp"

namespace xenithium::settings {

struct Profile;

// What a rule reads: the values (every catalog key; defaults where none was given), the arch profile, the project
// folder relative paths resolve against.
class View {
 public:
  View(const Values &values, const Profile &profile, std::string_view root) : values_(values), profile_(profile), root_(root) {}
  [[nodiscard]] std::string_view get(std::string_view key) const;  // "" when the key has no value
  [[nodiscard]] std::optional<int64_t> integer(std::string_view key) const;  // empty when not a whole number
  [[nodiscard]] const Profile &profile() const { return profile_; }
  [[nodiscard]] std::string_view root() const { return root_; }

 private:
  const Values &values_;
  const Profile &profile_;
  std::string_view root_;
};

enum class Test : uint8_t { always, never, is, is_not, one_of, set, empty, below, at_least, starts_with, all_of, any_of, none_of };

// A condition over the values, as data (a web front end evaluates the same tree from the schema).
struct Condition {
  Test test = Test::always;
  std::string key{};
  std::vector<std::string> texts{};  // is / is_not / starts_with: one; one_of: the list
  double number = 0;  // below / at_least
  std::vector<Condition> parts{};  // all_of / any_of / none_of
  [[nodiscard]] bool holds(const View &v) const;
};

[[nodiscard]] Condition always();
[[nodiscard]] Condition never();
[[nodiscard]] Condition is(std::string_view key, std::string_view value);
[[nodiscard]] Condition is_not(std::string_view key, std::string_view value);
[[nodiscard]] Condition one_of(std::string_view key, std::vector<std::string> values);
[[nodiscard]] Condition set(std::string_view key);  // not empty
[[nodiscard]] Condition empty(std::string_view key);
[[nodiscard]] Condition below(std::string_view key, double n);  // a number below n (not a number: false)
[[nodiscard]] Condition at_least(std::string_view key, double n);
[[nodiscard]] Condition starts_with(std::string_view key, std::string_view prefix);
[[nodiscard]] Condition all_of(std::vector<Condition> parts);
[[nodiscard]] Condition any_of(std::vector<Condition> parts);
[[nodiscard]] Condition none_of(std::vector<Condition> parts);

// needs: the setting (each of `keys`) is read only when `when` holds; refuses: the combination does not start when it
// holds; warns: it starts, with a notice.
enum class RuleKind : uint8_t { needs, refuses, warns };

using Predicate = bool (*)(const View &);
using Message = std::string (*)(const View &);

struct Rule {
  std::string_view id;  // "prefix-cache.needs-cache": stable; reports and docs show it
  RuleKind kind = RuleKind::needs;
  std::vector<std::string_view> keys{};  // needs: the settings it greys; refuses / warns: keys[0] carries the finding
  Condition when{};
  Predicate custom = nullptr;  // replaces `when` where data cannot say it
  Message message = nullptr;  // a text with values in it; else `why`
  std::string_view why{};
  std::string_view fix{};
  // needs: what the server does with a non-default value while the rule greys the setting
  Unsupported unsupported = Unsupported::ignored;
  Stage stage = Stage::settings;
  bool backend_checked = false;  // judged by the serving backend at `stage` (plan / load): listed, not run here

  [[nodiscard]] bool holds(const View &v) const { return custom ? custom(v) : when.holds(v); }
  [[nodiscard]] std::string text(const View &v) const { return message ? message(v) : std::string(why); }
};

// The rules that hold for every arch.
[[nodiscard]] const std::vector<Rule> &generic_rules();

// The refusals the serving layer itself makes (judged there, listed here): each throw of serve::OptionError names one.
enum class EngineRule : uint8_t {
  no_runtime,  // no serving runtime for the checkpoint's arch
  no_plan,  // --plan on a runtime without a memory plan
  no_adapter_path,  // --lora on an arch whose runtime has no adapter path
  no_vision_tower,  // --vision 1 on a checkpoint without one
  unreadable_checkpoint,  // a checkpoint or drafter directory the load would refuse too
  cards,  // the cards of the deployment against the visible devices
  memory,  // the memory plan does not fit the card
  host_memory,  // the host RAM the load pins (and its peak) past the free RAM: the process would be OOM-killed
  prefix_cut,  // warning: the load cuts the prefix cache to the host RAM left
  hot_cut,  // warning: a pinned hot-expert count past what fits is cut by the load
  cards_busy,  // warning: other processes hold VRAM on the setup's cards
  cards_unlike,  // warning: the setup's cards differ in memory; the larger cards' extra stays unused
};
[[nodiscard]] const Rule &engine_rule(EngineRule r);
// Every EngineRule's rule, in the enum's order (the docs list them).
[[nodiscard]] std::span<const Rule> engine_rules();

// 1234567 -> "1,234,567": how a message shows a count.
[[nodiscard]] std::string with_commas(int64_t v);

}  // namespace xenithium::settings
