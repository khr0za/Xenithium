// Changed by khr0za.
// Xenithium · judging a configuration: one value against its setting (the value stage), the arch's tighter forms and the
// paths (the model stage), the rules between settings, what is unused, which settings a front end lists.
#include "xenithium/settings/check.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <concepts>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "paths.hpp"
#include "xenithium/settings/profile.hpp"
#include "xenithium/settings/rule.hpp"
#include "xenithium/util/env.hpp"
#include "xenithium/util/secrets.hpp"
#include "xenithium/util/video.hpp"

namespace xenithium::settings {

namespace {

// "%g" for reals, every digit for integers: the bound as a message shows it.
std::string bound_text(double v) {
  if (v == std::trunc(v) && std::fabs(v) < 9.0e15) return std::to_string(static_cast<long long>(v));
  char b[64];
  std::snprintf(b, sizeof b, "%g", v);
  return b;
}

bool below_lo(const Bounds &b, double x) { return b.lo_open ? x <= b.lo : x < b.lo; }
bool above_hi(const Bounds &b, double x) { return b.hi_open ? x >= b.hi : x > b.hi; }

// "between 1 and 64", "at least 0", "above 0 and at most 600", "0 or between 32 and 4096"
std::string range_text(const Bounds &b) {
  const bool has_lo = std::isfinite(b.lo), has_hi = std::isfinite(b.hi);
  std::string t;
  if (has_lo && has_hi && !b.lo_open && !b.hi_open) t = "between " + bound_text(b.lo) + " and " + bound_text(b.hi);
  else {
    if (has_lo) t = (b.lo_open ? "above " : "at least ") + bound_text(b.lo);
    if (has_hi) t += (t.empty() ? "" : " and ") + std::string(b.hi_open ? "below " : "at most ") + bound_text(b.hi);
  }
  return b.zero_is_off ? "0 or " + t : t;
}

bool in_range(const Bounds &b, double x) {
  if (b.zero_is_off && x == 0) return true;
  return !below_lo(b, x) && !above_hi(b, x);
}

std::string choices_text(const Bounds &b) {
  std::string all;
  for (const Choice &c : b.choices) all += (all.empty() ? "" : ", ") + (c.value.empty() ? std::string("(empty)") : std::string(c.value));
  return "one of " + all;
}

bool is_word(const Bounds &b, std::string_view v) { return std::ranges::find(b.words, v) != b.words.end(); }

// A comma-separated list: every item passes `item_ok`, and there are at most max_items of them (0 = any).
template <std::predicate<std::string_view> ItemOk>
bool list_ok(std::string_view v, int max_items, ItemOk item_ok) {
  int items = 0;
  size_t p = 0;
  while (p <= v.size()) {
    const size_t e = std::min(v.find(',', p), v.size());
    if (!item_ok(v.substr(p, e - p))) return false;
    if (max_items && ++items > max_items) return false;
    p = e + 1;
  }
  return true;
}

// int_list: comma-separated integers in [lo, hi], at most max_items ("15,7,4,3").
bool int_list_ok(const Bounds &b, std::string_view v) {
  if (v.empty()) return true;
  return list_ok(v, b.max_items, [&b](std::string_view item) {
    int64_t x = 0;
    return parse_value(item, x) && in_range(b, static_cast<double>(x));
  });
}

std::string int_list_text(const Bounds &b) {
  return "up to " + std::to_string(b.max_items) + " comma-separated numbers " + bound_text(b.lo) + ".." + bound_text(b.hi);
}

// choice_list: comma-separated values of the closed list, at most max_items ("off,b60").
bool choice_list_ok(const Bounds &b, std::string_view v) {
  return list_ok(v, b.max_items, [&b](std::string_view item) { return std::ranges::find(b.choices, item, &Choice::value) != b.choices.end(); });
}

std::string choice_list_text(const Bounds &b) {
  return (b.max_items ? "up to " + std::to_string(b.max_items) + " comma-separated values, each " : "comma-separated values, each ") + choices_text(b);
}

// The value stage's message for `value`, empty when it is a value of the setting.
std::string value_problem(const Setting &s, std::string_view v) {
  const Bounds &b = s.bounds;
  for (const RefusedValue &r : b.refused)
    if (r.value == v) return std::string(r.why);
  if (v.empty()) {
    if (b.empty_ok) return "";
    if (s.kind == Kind::text) return "must not be empty";
    if (s.kind != Kind::choice) return "required";
  }
  if (is_word(b, v)) return "";
  switch (s.kind) {
    case Kind::integer: {
      int64_t x = 0;
      if (!parse_value(v, x)) return b.words.empty() ? "a whole number" : "a whole number or " + std::string(b.words.front());
      if (!in_range(b, static_cast<double>(x))) return range_text(b);
      if (b.multiple_of > 0 && x % b.multiple_of) return "a multiple of " + std::to_string(b.multiple_of);
      return "";
    }
    case Kind::real: {
      double x = 0;
      if (!parse_value(v, x)) return "a number";
      return in_range(b, x) ? "" : range_text(b);
    }
    case Kind::choice:
      for (const Choice &c : b.choices)
        if (c.value == v) return "";
      return choices_text(b);
    case Kind::toggle: return v == "0" || v == "1" ? "" : "0 or 1";
    case Kind::int_list: return int_list_ok(b, v) ? "" : int_list_text(b);
    case Kind::choice_list: return choice_list_ok(b, v) ? "" : choice_list_text(b);
    case Kind::path:
    case Kind::text: return "";
  }
  return "";
}

// ---- the model stage: the arch's tighter form, the paths ----

// The arch's narrower form of a value the value stage took ("" = it fits).
std::string narrow_problem(const Narrow &n, std::string_view v) {
  if (std::ranges::find(n.without, v) != n.without.end()) return std::string(n.why);
  if (!n.lo && !n.hi && n.multiple_of == 0) return "";
  double x = 0;
  if (!parse_value(v, x)) return "";  // a word (auto) the value stage took
  if ((n.lo && x < *n.lo) || (n.hi && x > *n.hi)) {
    if (n.lo && n.hi) return "between " + bound_text(*n.lo) + " and " + bound_text(*n.hi);
    return n.lo ? "at least " + bound_text(*n.lo) : "at most " + bound_text(*n.hi);
  }
  if (n.multiple_of > 0 && std::fmod(x, static_cast<double>(n.multiple_of)) != 0)
    return n.why.empty() ? "a multiple of " + std::to_string(n.multiple_of) : std::string(n.why);
  return "";
}

// The value stage's finding; off the catalog's range, it shows the arch's own range where the arch narrows it
// (XEN_SLOTS 0 on llama: "between 1 and 8").
std::optional<Finding> value_finding(const Setting &s, const std::string &v, const Profile &p) {
  auto f = check_value(s, v);
  if (!f || s.kind == Kind::choice) return f;
  if (const Narrow *n = narrow_of(p, s.id()); n && (n->lo || n->hi))
    if (std::string narrowed = narrow_problem(*n, v); !narrowed.empty()) f->message = std::move(narrowed);
  return f;
}

using paths::absolute;
using paths::is_dir;
using paths::is_file;

// A path setting's file or folder; nullopt = fine (empty, a word, or there).
std::optional<PathVerdict> path_problem(const Setting &s, std::string_view v, const Profile &p, const std::string &root) {
  if (v.empty() || is_word(s.bounds, v)) return std::nullopt;
  switch (s.path) {
    case PathRole::none: return std::nullopt;
    case PathRole::ranking: return std::nullopt;  // written by the server itself: a file not there yet is the first run
    case PathRole::program: {  // a name looked up on PATH, or a path; the server starts without video when missing
      util::VideoTools vt;
      std::string why;
      if (util::find_video_tools(std::string(v), vt, why)) return std::nullopt;
      if (!vt.ffmpeg.empty()) return PathVerdict{.message = "no ffprobe beside it or on PATH: video stays off", .warning = true};
      return PathVerdict{.message = v.find('/') == std::string_view::npos ? "not on PATH: video stays off (pick a found ffmpeg or give its path)"
                                                                          : "no ffmpeg program at this path: video stays off",
                         .warning = true};
    }
    case PathRole::file: return is_file(absolute(root, v)) ? std::nullopt : std::optional<PathVerdict>(PathVerdict{.message = "file not found"});
    default: break;
  }
  const std::string path = absolute(root, v);
  if (!is_dir(path)) return PathVerdict{.message = "directory not found"};
  if (s.path == PathRole::checkpoint && !is_file(path + "/config.json") && !is_file(path + "/params.json"))
    return PathVerdict{.message = "no config.json or params.json in this directory"};
  if (s.path == PathRole::directory || !p.check_path) return std::nullopt;
  return p.check_path(s.path, path);
}

// ---- rules ----

bool names_key(const Rule &r, std::string_view id) { return std::ranges::find(r.keys, id) != r.keys.end(); }

template <class F>
void for_each_rule(const Profile &p, F &&f) {
  for (const Rule &r : p.rules) f(r);
  for (const Rule &r : generic_rules()) f(r);
}

std::string_view stub_reason() { return "not used by the stub engine"; }

// Why `s` is unused under `view` (the values with defaults filled in), and the rule that greys it (null: the arch or
// the stub engine).
std::string unused_why(const Setting &s, const View &view, const Rule **by = nullptr) {
  const Profile &p = view.profile();
  if (by) *by = nullptr;
  if (p.arch.empty()) return "";
  if (!applies(s, p)) return "ignored for " + std::string(p.arch);
  if (view.get("XEN_STUB") == "1" && !s.stub_reads) return std::string(stub_reason());
  std::string why;
  for_each_rule(p, [&](const Rule &r) {
    if (!why.empty() || r.kind != RuleKind::needs || !names_key(r, s.id()) || r.holds(view)) return;
    why = r.text(view);
    if (by) *by = &r;
  });
  return why;
}

// The message with the names of the keys spelled as the caller reads them (--slots on a command line).
std::string spelled(std::string text, Spelling spelling) {
  if (spelling == Spelling::key) return text;
  for (const Setting &s : catalog().all()) {
    if (s.key.empty() || s.flag.empty()) continue;
    for (size_t at = text.find(s.key); at != std::string::npos; at = text.find(s.key, at)) {
      const size_t end = at + s.key.size();
      const bool whole = (at == 0 || !(std::isalnum(static_cast<unsigned char>(text[at - 1])) || text[at - 1] == '_')) &&
                         (end == text.size() || !(std::isalnum(static_cast<unsigned char>(text[end])) || text[end] == '_'));
      if (!whole) {
        at = end;
        continue;
      }
      text.replace(at, s.key.size(), s.flag);
      at += s.flag.size();
    }
  }
  return text;
}

// A finding is attached to the setting it names first (a front end shows it beside that one).
bool attached(const Report &r, std::string_view id) {
  return std::ranges::any_of(r.findings, [&](const Finding &f) { return !f.keys.empty() && f.keys.front() == id; });
}

void add(Report &r, Finding f, Spelling spelling) {
  f.message = spelled(std::move(f.message), spelling);
  f.fix = spelled(std::move(f.fix), spelling);
  r.findings.push_back(std::move(f));
}

}  // namespace

std::string_view name_of(const Setting &s, Spelling spelling) { return spelling == Spelling::flag && !s.flag.empty() ? s.flag : s.id(); }

std::optional<Finding> check_value(const Setting &s, std::string_view value) {
  std::string why = value_problem(s, value);
  if (why.empty()) return std::nullopt;
  return Finding{.rule = "value." + std::string(kind_name(s.kind)),
                 .severity = Severity::error,
                 .keys = {std::string(s.id())},
                 .value = std::string(value),
                 .message = std::move(why),
                 .stage = Stage::value};
}

std::optional<Finding> check_flag_value(std::string_view flag, std::string_view value) {
  std::optional<Finding> first;
  for (const Setting &s : catalog().all()) {
    if (s.flag != flag) continue;
    auto f = check_value(s, value);
    if (!f) return std::nullopt;
    if (!first) first = std::move(f);
  }
  return first;
}

bool listed(const Setting &s, const Values &values, const Report &report, const ListOptions &opt) {
  if (!s.hidden || opt.show_hidden) return true;
  const auto it = values.find(s.id());
  if (it != values.end() && it->second != catalog().default_of(s)) return true;
  return report.names(s.id());
}

Values with_defaults(const Values &values) {
  Values all = catalog().defaults();
  for (const auto &[id, v] : values) all[id] = v;
  return all;
}

std::string unused_reason(const Setting &s, const Values &values, const Profile &profile) {
  const Values all = with_defaults(values);
  return unused_why(s, View(all, profile, ""));
}

Values launch_values(const Values &values, const Profile &profile) {
  const Values all = with_defaults(values);
  const View view(all, profile, "");
  Values out = values;
  for (const Setting &s : catalog().all())
    if (!unused_why(s, view).empty()) out[std::string(s.id())] = catalog().default_of(s);
  return out;
}

Values values_of(const serve::Options &o) {
  static const serve::Options initial{};
  Values out;
  for (const Setting &s : catalog().all()) {
    if (s.bound()) {
      std::string v = s.bind.get(o);
      out[std::string(s.id())] = v == s.bind.get(initial) ? catalog().default_of(s) : std::move(v);
    } else if (s.delivery == Delivery::environment && !s.key.empty())
      if (const auto v = util::env_text(std::string(s.key).c_str())) out[std::string(s.key)] = std::string(*v);
  }
  return out;
}

std::string headline_of(const Finding &f, Spelling spelling) {
  const std::string_view id = f.keys.empty() ? std::string_view() : std::string_view(f.keys.front());
  const Setting *s = id.empty() ? nullptr : catalog().find(id);
  std::string text = f.headline(s ? name_of(*s, spelling) : id);
  if (!f.fix.empty()) text += "\n  fix: " + f.fix;
  return text;
}

namespace {

// One judgement of a configuration: the values with defaults filled in, each setting's unused reason, the report.
class Judge {
 public:
  explicit Judge(const CheckInput &in) : in_(in), all_(with_defaults(in.values)), view_(all_, in.profile, in.root) {}

  Report run() {
    judge_values();
    if (in_.upto == Stage::value) return std::move(report_);
    const auto settings = catalog().all();
    unused_.reserve(settings.size());
    for (const Setting &s : settings) unused_.push_back(unused_why(s, view_));
    judge_unused_values();
    judge_rules(Stage::settings);
    if (in_.upto >= Stage::model) {
      judge_rules(Stage::model);
      judge_model_values();
    }
    return std::move(report_);
  }

 private:
  [[nodiscard]] std::string value_of(const Setting &s) const { return std::string(view_.get(s.id())); }
  [[nodiscard]] bool reads(const Setting &s) const { return in_.profile.arch.empty() || applies(s, in_.profile); }
  [[nodiscard]] bool on_command_line(const Setting &s) const { return std::ranges::find(in_.command_line, s.id()) != in_.command_line.end(); }
  [[nodiscard]] bool is_unused(std::string_view id) const {
    const auto settings = catalog().all();
    for (size_t i = 0; i < settings.size(); ++i)
      if (settings[i].id() == id) return !unused_[i].empty();
    return false;
  }
  // Another entry of the same flag speaks for it (--tp sets XEN_TP and XEN_Q38_TP: the arch reads one of them): that
  // one is used, or the arch reads that one and not this one.
  [[nodiscard]] bool flag_judged_elsewhere(const Setting &s) const {
    if (s.flag.empty()) return false;
    const auto settings = catalog().all();
    for (size_t i = 0; i < settings.size(); ++i)
      if (&settings[i] != &s && settings[i].flag == s.flag && (unused_[i].empty() || (reads(settings[i]) && !reads(s)))) return true;
    return false;
  }

  // The value stage: every setting the arch reads (a value it does not read is judged by judge_unused_values).
  void judge_values() {
    for (const Setting &s : catalog().all())
      if (reads(s))
        if (auto f = value_finding(s, value_of(s), in_.profile)) add(report_, std::move(*f), in_.spelling);
  }

  // A non-default value the server does not read now: refused (the rule's or the setting's answer, the arch's Unread
  // line, or a flag of the command line the arch does not read), else warned of once.
  void judge_unused_values() {
    const auto settings = catalog().all();
    for (size_t i = 0; i < settings.size(); ++i) {
      const Setting &s = settings[i];
      const std::string v = value_of(s);
      if (unused_[i].empty() || v == catalog().default_of(s) || attached(report_, s.id()) || flag_judged_elsewhere(s)) continue;
      const Rule *by = nullptr;
      unused_why(s, view_, &by);
      bool refused = by ? by->unsupported == Unsupported::refused : !applies(s, in_.profile) && s.unsupported == Unsupported::refused;
      std::string why = unused_[i];
      if (!by && !applies(s, in_.profile))
        for (const Unread &u : in_.profile.refuses_unread)
          if (u.key == s.id() && (u.values.empty() || std::ranges::find(u.values, v) != u.values.end())) refused = true, why = std::string(u.why);
      if (!refused && !by && !applies(s, in_.profile) && on_command_line(s)) {
        add(report_,
            {.rule = "unread.command-line",
             .severity = Severity::error,
             .keys = {std::string(s.id())},
             .value = v,
             .message = std::string(in_.profile.arch) + " does not read it (given on the command line)",
             .fix = "drop " + std::string(name_of(s, Spelling::flag)) + "; a settings file may keep it (then it is ignored)",
             .stage = Stage::settings},
            in_.spelling);
        continue;
      }
      add(report_,
          {.rule = "unused." + std::string(by ? by->id : in_.profile.arch),
           .severity = refused ? Severity::error : Severity::unused,
           .keys = {std::string(s.id())},
           .value = v,
           .message = refused ? why : why + " (the value is not used)",
           .stage = Stage::settings},
          in_.spelling);
    }
  }

  // The `refuses` / `warns` rules of one stage, skipped while one of their keys is unused.
  void judge_rules(Stage stage) {
    for_each_rule(in_.profile, [&](const Rule &r) {
      if (r.kind == RuleKind::needs || r.stage != stage || r.backend_checked) return;
      if (std::ranges::any_of(r.keys, [&](std::string_view k) { return is_unused(k); }) || !r.holds(view_)) return;
      const std::string key(r.keys.empty() ? std::string_view() : r.keys.front());
      add(report_,
          {.rule = std::string(r.id),
           .severity = r.kind == RuleKind::refuses ? Severity::error : Severity::warning,
           .keys = {r.keys.begin(), r.keys.end()},
           .value = util::secret_name(key) ? std::string() : std::string(view_.get(key)),  // a secret stays out of messages, refused or not
           .message = r.text(view_),
           .fix = std::string(r.fix),
           .stage = stage},
          in_.spelling);
    });
  }

  // The model stage of the settings that are used: the arch's tighter form, the paths.
  void judge_model_values() {
    const auto settings = catalog().all();
    for (size_t i = 0; i < settings.size(); ++i) {
      const Setting &s = settings[i];
      if (!unused_[i].empty() || attached(report_, s.id()) || !reads(s)) continue;
      const std::string v = value_of(s);
      if (const Narrow *n = narrow_of(in_.profile, s.id()))
        if (std::string why = narrow_problem(*n, v); !why.empty()) {
          add(report_, {.rule = "model.narrow", .keys = {std::string(s.id())}, .value = v, .message = std::move(why), .stage = Stage::model},
              in_.spelling);
          continue;
        }
      if (s.kind != Kind::path) continue;
      if (auto pv = path_problem(s, v, in_.profile, in_.root))
        add(report_,
            {.rule = "model.path",
             .severity = pv->warning ? Severity::warning : Severity::error,
             .keys = {std::string(s.id())},
             .value = v,
             .message = std::move(pv->message),
             .stage = Stage::model},
            in_.spelling);
    }
  }

  const CheckInput &in_;
  const Values all_;
  const View view_;
  std::vector<std::string> unused_{};
  Report report_{};
};

}  // namespace

Report check(const CheckInput &in) { return Judge(in).run(); }

namespace {

// The first generic refuses / warns rule on this setting alone that holds for this value: XEN_CONTEXT past the
// kernels' limit. (An arch's rules may read other settings beside the one they name; they are check()'s.)
std::optional<Finding> own_rule_finding(const Setting &s, const std::string &v, const Profile &p, const std::string &root) {
  const Values values = with_defaults({{std::string(s.id()), v}});
  const View view(values, p, root);
  std::optional<Finding> found;
  for (const Rule &r : generic_rules()) {
    if (found || r.kind == RuleKind::needs || r.backend_checked || r.keys.size() != 1 || r.keys.front() != s.id() || !r.holds(view)) continue;
    found = Finding{.rule = std::string(r.id),
                    .severity = r.kind == RuleKind::refuses ? Severity::error : Severity::warning,
                    .keys = {std::string(s.id())},
                    .value = v,
                    .message = r.text(view),
                    .fix = std::string(r.fix),
                    .stage = r.stage};
  }
  return found;
}

}  // namespace

std::optional<Finding> check_setting(const Setting &s, std::string_view value, const Profile &p, const std::string &root) {
  const std::string v(value);
  if (auto f = value_finding(s, v, p)) return f;
  if (const Narrow *n = narrow_of(p, s.id()))
    if (std::string why = narrow_problem(*n, v); !why.empty())
      return Finding{.rule = "model.narrow", .keys = {std::string(s.id())}, .value = v, .message = std::move(why), .stage = Stage::model};
  if (auto f = own_rule_finding(s, v, p, root)) return f;
  if (s.kind != Kind::path) return std::nullopt;
  if (auto pv = path_problem(s, v, p, root))
    return Finding{.rule = "model.path",
                   .severity = pv->warning ? Severity::warning : Severity::error,
                   .keys = {std::string(s.id())},
                   .value = v,
                   .message = std::move(pv->message),
                   .stage = Stage::model};
  return std::nullopt;
}

}  // namespace xenithium::settings
