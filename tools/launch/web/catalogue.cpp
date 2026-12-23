// Xenithium · the settings catalogue as the console's API gives it (catalogue.hpp).
#include "catalogue.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <charconv>
#include <cmath>
#include <cstdlib>
#include <optional>

#include "api_error.hpp"
#include "json_out.hpp"
#include "xenithium/settings/catalog.hpp"
#include "xenithium/settings/profile.hpp"

namespace xenithium::launch::web {

namespace {

// Spec::lo / hi start at -1e300 / 1e300 for "no bound" (settings.hpp); anything past these is unbounded.
constexpr double kNoLowerBound = -1e299;
constexpr double kNoUpperBound = 1e299;

// The labelled lines of a brief that are the console's four price lines (the help panel's layout, docs/launcher.md):
// "Gives: ..." -> gives, and so on. A model's KV effect counts as its memory line.
struct PriceLines {
  std::string help{}, gives{}, takes{}, output{}, memory{};
};

std::string_view trimmed(std::string_view s) {
  while (!s.empty() && std::isspace(static_cast<unsigned char>(s.front()))) s.remove_prefix(1);
  while (!s.empty() && std::isspace(static_cast<unsigned char>(s.back()))) s.remove_suffix(1);
  return s;
}

// "Gives: + more" -> "+ more" when `line` starts with `label` and ": ".
std::optional<std::string> labelled(std::string_view line, std::string_view label) {
  if (!line.starts_with(label) || line.substr(label.size(), 2) != ": ") return std::nullopt;
  return std::string(trimmed(line.substr(label.size() + 2)));
}

// What a non-default value does to the output, in the console's words, for a brief without an Output line.
std::string output_words(settings::Output o) {
  switch (o) {
    case settings::Output::same: return "Nothing. Replies are identical.";
    case settings::Output::numerics: return "Changes output slightly at any value but the default.";
    case settings::Output::run_to_run: return "Replies may differ from run to run at any value but the default.";
  }
  return "";
}

PriceLines price_lines(const Spec &s, const settings::Setting *e) {
  PriceLines p;
  bool in_first_paragraph = true;
  for (size_t at = 0; at <= s.brief.size();) {
    const size_t nl = std::min(s.brief.find('\n', at), s.brief.size());
    const std::string_view line = trimmed(std::string_view(s.brief).substr(at, nl - at));
    at = nl + 1;
    if (line.empty()) {
      in_first_paragraph = in_first_paragraph && p.help.empty();
      continue;
    }
    if (auto v = labelled(line, "Gives")) p.gives = *v;
    else if (auto t = labelled(line, "Takes")) p.takes = *t;
    else if (auto o = labelled(line, "Output")) p.output = *o;
    else if (auto m = labelled(line, "Memory")) p.memory = *m;
    else if (auto kv = labelled(line, "KV context"); kv && p.memory.empty()) p.memory = *kv;
    else if (in_first_paragraph) p.help += (p.help.empty() ? "" : " ") + std::string(line);
  }
  if (p.output.empty() && e) p.output = output_words(e->output);
  return p;
}

std::string_view type_name(Kind k) {
  switch (k) {
    case Kind::Int: return "int";
    case Kind::Float: return "float";
    case Kind::Bool: return "bool";
    case Kind::Choice: return "enum";
    case Kind::Path: return "path";
    case Kind::Text: return "text";
  }
  return "text";
}

// The value list a front end offers: a switch's two values, the choices or suggestions, and "auto" for a number that
// takes it.
std::vector<std::string> listed_values(const Spec &s) {
  if (s.kind == Kind::Bool) return {"1", "0"};
  std::vector<std::string> v;
  if (s.allow_auto) v.emplace_back("auto");
  for (const std::string &c : s.choices)
    if (std::ranges::find(v, c) == v.end()) v.push_back(c);
  return v;
}

// A path setting whose values are folders found on disk (FoundFolders): the app lists them and offers another folder.
bool lists_folders(const settings::Setting *e) {
  return e && (e->path == settings::PathRole::block_drafter || e->path == settings::PathRole::mtp);
}

// The folders a path setting lists as values, each with its size so two checkpoints of one family tell apart.
const std::vector<ModelInfo> &folders_of(const settings::Setting *e, const FoundFolders &found) {
  static const std::vector<ModelInfo> none;
  if (!e) return none;
  switch (e->path) {
    case settings::PathRole::block_drafter: return found.block_drafters;
    case settings::PathRole::mtp: return found.mtp_drafters;
    default: return none;
  }
}

// The entries a folder list starts with, as the terminal launcher's popup does: "" (none), then the words the arch
// reads (XEN_MTP's `self`: the model's own MTP layer). The folders found follow them.
std::vector<std::string> folder_leaders(const settings::Setting *e, std::string_view arch) {
  std::vector<std::string> out{std::string()};
  if (e->path == settings::PathRole::mtp && reads_mtp(arch))
    for (const std::string_view w : e->bounds.words) out.emplace_back(w);
  return out;
}

// A path whose meaning depends on the checkpoint (another build's drafter or ranking is not this one's).
bool depends_on_checkpoint(const settings::Setting *e) {
  if (!e) return false;
  using settings::PathRole;
  return e->path == PathRole::checkpoint || e->path == PathRole::mtp || e->path == PathRole::block_drafter || e->path == PathRole::select_bank ||
         e->path == PathRole::ranking;
}

std::optional<std::string> value_of(const Values &v, const std::string &key) {
  const auto it = v.find(key);
  return it == v.end() ? std::nullopt : std::optional<std::string>(it->second);
}

struct Bounds {
  std::optional<double> min{}, max{};
};

// The setting's range for this model: the catalog's, an arch's tighter form, and the model's own max context.
Bounds bounds_for(const Spec &s, const settings::Profile &profile) {
  Bounds b;
  if (s.kind != Kind::Int && s.kind != Kind::Float) return b;
  if (s.lo > kNoLowerBound) b.min = s.lo;
  if (s.hi < kNoUpperBound) b.max = s.hi;
  if (const settings::Narrow *n = settings::narrow_of(profile, s.key)) {
    if (n->lo) b.min = b.min ? std::max(*b.min, *n->lo) : *n->lo;
    if (n->hi) b.max = b.max ? std::min(*b.max, *n->hi) : *n->hi;
  }
  if (s.key == "XEN_CONTEXT" && profile.max_context > 0) b.max = static_cast<double>(profile.max_context);
  return b;
}

json::Value number_or_null(const std::optional<double> &v) {
  if (!v) return jnull();
  return std::floor(*v) == *v && std::fabs(*v) < 9e15 ? jint(static_cast<int64_t>(*v)) : jnum(*v);
}

json::Value string_array(const std::vector<std::string> &items) {
  json::Value a = jarr();
  for (const std::string &s : items) a.push(jstr(s));
  return a;
}

json::Value setting_json(const Spec &s, const settings::Profile &profile, std::string_view arch, const Values &saved,
                         const FoundFolders &found) {
  const settings::Setting *e = catalog_entry(s);
  const PriceLines price = price_lines(s, e);
  json::Value labels = json::Value::object();
  if (s.kind == Kind::Bool) {
    labels.set("1", jstr("on"));
    labels.set("0", jstr("off"));
  }
  for (const auto &[value, name] : s.names) labels.set(value, jstr(name));
  std::vector<std::string> values = lists_folders(e) ? folder_leaders(e, arch) : listed_values(s);
  for (const ModelInfo &folder : folders_of(e, found)) {
    values.push_back(folder.path);
    labels.set(folder.path, jstr(folder.name + " · " + human_bytes(folder.bytes)));
  }
  const bool relevant = arch.empty() || applies(s, arch);
  std::optional<std::string> irrelevant;
  if (!relevant) {
    const std::string why = unused_reason(s, arch, saved);
    irrelevant = why.empty() ? std::string("this model does not read it") : why;
  }
  const Bounds b = bounds_for(s, profile);
  return jobj({{"key", jstr(s.key)},
               {"name", jstr(s.label)},
               {"group", jstr(s.group)},
               {"type", jstr(type_name(s.kind))},
               {"unit", s.unit.empty() ? jnull() : jstr(s.unit)},
               {"values", string_array(values)},
               {"custom", jbool(s.kind != Kind::Choice && s.kind != Kind::Bool)},
               {"folder_list", jbool(lists_folders(e))},
               {"min", number_or_null(b.min)},
               {"max", number_or_null(b.max)},
               {"default", jstr(s.def)},
               {"help", jstr(price.help)},
               {"gives", jstr(price.gives)},
               {"takes", jstr(price.takes)},
               {"output", jstr(price.output)},
               {"memory", jstr(price.memory)},
               {"inexact_values", string_array(inexact_values(s))},
               {"labels", labels},
               {"format", jnull()},
               {"role", jnull()},
               {"relevant", jbool(relevant)},
               {"irrelevant_reason", jstr_or_null(irrelevant)},
               {"depends_on_checkpoint", jbool(depends_on_checkpoint(e))},
               {"in_plan", jbool(moves_memory(s.key))},
               {"restart", jbool(!e || e->delivery != settings::Delivery::front_end)}});
}

// A hidden setting (diagnostics, details behind a switch) is listed only when the file moves it off its default.
bool listed(const Spec &s, const Values &saved) {
  if (!s.hidden) return true;
  const std::optional<std::string> v = value_of(saved, s.key);
  return v && normalised_value(s, *v) != normalised_value(s, s.def);
}

// A number in the shortest text that reads back as itself.
std::string shortest_number(double v, bool integer) {
  if (integer) return std::to_string(static_cast<int64_t>(v));
  std::array<char, 64> buf{};
  const auto [end, ec] = std::to_chars(buf.data(), buf.data() + buf.size(), v);
  return ec == std::errc() ? std::string(buf.data(), end) : std::string();
}

std::string lower(std::string_view s) {
  std::string out(s);
  for (char &c : out) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  return out;
}

// A JSON value as the text of a settings file; nullopt for objects, arrays and null.
std::optional<std::string> value_text(const json::Value &v) {
  if (v.is_string() || v.is_number()) return v.str;  // a number keeps its source lexeme
  if (v.is_bool()) return std::string(v.b ? "1" : "0");
  return std::nullopt;
}

}  // namespace

std::string normalised_value(const Spec &s, std::string_view raw) {
  const std::string text(trimmed(raw));
  if (s.kind == Kind::Bool) {
    const std::string w = lower(text);
    if (w == "1" || w == "true" || w == "yes" || w == "on") return "1";
    if (w == "0" || w == "false" || w == "no" || w == "off") return "0";
    return text;
  }
  if (s.kind != Kind::Int && s.kind != Kind::Float) return text;
  std::string digits;
  for (const char c : text)
    if (c != ',' && c != '_' && c != ' ') digits += c;
  if (digits.empty()) return text;
  char *end = nullptr;
  const double v = std::strtod(digits.c_str(), &end);
  if (*end != '\0' || !std::isfinite(v)) return text;
  return shortest_number(v, s.kind == Kind::Int && std::floor(v) == v && std::fabs(v) < 9e15);
}

std::vector<std::string> inexact_values(const Spec &s) {
  const settings::Setting *e = catalog_entry(s);
  std::vector<std::string> out;
  if (!e || e->output == settings::Output::same) return out;
  const std::string def = normalised_value(s, s.def);
  for (const std::string &v : listed_values(s))
    if (normalised_value(s, v) != def) out.push_back(v);
  return out;
}

bool changes_output(const Spec &s, std::string_view value) {
  const settings::Setting *e = catalog_entry(s);
  return e && e->output != settings::Output::same && normalised_value(s, value) != normalised_value(s, s.def);
}

std::vector<std::string> changed_keys(const Catalog &cat, const Values &defaults, const Values &from, const Values &to) {
  std::vector<std::string> out;
  for (const Spec &s : cat.specs) {
    const std::string def = value_of(defaults, s.key).value_or(s.def);
    const std::string a = normalised_value(s, expand_home(value_of(from, s.key).value_or(def)));
    const std::string b = normalised_value(s, expand_home(value_of(to, s.key).value_or(def)));
    if (a != b) out.push_back(s.key);
  }
  return out;
}

json::Value catalogue_json(const Catalog &cat, const ModelInfo *model, const Values &saved, const FoundFolders &found) {
  const std::string arch = model ? model->arch : std::string();
  const settings::Profile profile =
      profile_for(arch, model ? Limits{.max_context = max_context_of(*model), .max_hot = max_hot_of(*model), .trained = trained_positions_of(*model)} : Limits{});
  json::Value groups = jarr();
  json::Value list = jarr();
  std::vector<std::string> seen_groups;
  for (const std::string &g : cat.groups)
    for (const Spec &s : cat.specs) {
      if (s.group != g || !listed(s, saved)) continue;
      if (std::ranges::find(seen_groups, g) == seen_groups.end()) {
        seen_groups.push_back(g);
        groups.push(jstr(g));
      }
      list.push(setting_json(s, profile, arch, saved, found));
    }
  json::Value aliases = json::Value::object();
  for (const settings::Setting &e : settings::catalog().all())
    for (const std::string_view former : e.former_keys) aliases.set(former, jstr(e.key));
  // The catalog keeps no record of removed keys: an unknown key reads as one from a newer engine or a typo.
  return jobj({{"groups", groups}, {"settings", list}, {"aliases", aliases}, {"removed", json::Value::object()}});
}

Values known_values(const Catalog &cat, const Values &values) {
  Values out;
  for (const auto &[key, value] : values) {
    const settings::Setting *e = settings::catalog().find(key);
    if (const Spec *s = e ? cat.find(e->key) : nullptr) out[s->key] = normalised_value(*s, value);
  }
  return out;
}

const Spec &setting_named(const Catalog &cat, std::string_view key, std::string_view what) {
  const settings::Setting *e = settings::catalog().find(key);  // a former key finds its setting
  const Spec *s = e ? cat.find(e->key) : nullptr;
  if (!s)
    throw ApiError(status::kBadRequest, "invalid",
                   std::string(key) + " is not a setting of this engine: from a newer engine, or a typo. Remove it from \"" + std::string(what) + "\".");
  return *s;
}

std::string setting_value(const Spec &s, const json::Value &value) {
  const std::optional<std::string> text = value_text(value);
  if (!text) throw ApiError(status::kBadRequest, "invalid", s.key + " needs a value written as text, a number or true / false.");
  // Settings files hold one KEY=value per line, so a newline would add a line the catalogue never checked; no setting
  // takes any other control character either.
  if (std::ranges::any_of(*text, [](unsigned char c) { return c < 0x20 || c == 0x7f; }))
    throw ApiError(status::kBadRequest, "invalid", s.key + " has a control character (a line break or a tab) in its value: remove it.");
  return normalised_value(s, *text);
}

Values values_from_json(const Catalog &cat, const json::Value &object, std::string_view what) {
  if (!object.is_object()) throw ApiError(status::kBadRequest, "invalid", "\"" + std::string(what) + "\" must be an object of settings: {\"XEN_SLOTS\": \"16\"}.");
  Values out;
  for (const auto &[raw_key, raw_value] : object.obj) {
    const Spec &s = setting_named(cat, raw_key, what);
    out[s.key] = setting_value(s, raw_value);
  }
  return out;
}

}  // namespace xenithium::launch::web
