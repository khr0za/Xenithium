// Changed by khr0za.
// Xenithium · the resolver (resolve.hpp): the layers of scripts/start-server.sh as data, and what is printed from the
// result (the equivalent command line, the origins).
#include "xenithium/settings/resolve.hpp"

#include <algorithm>
#include <array>
#include <cstdio>
#include <filesystem>
#include <set>

#include "paths.hpp"

extern char **environ;
#include "xenithium/settings/check.hpp"
#include "xenithium/settings/env_file.hpp"

namespace xenithium::settings {

namespace {

namespace fs = std::filesystem;

// The keys a settings file may hold beside the catalog's: the pointer to the model's file, a preset's marker.
constexpr std::string_view kModelFileKey = "XEN_MODEL_ENV";
constexpr std::string_view kExplicitPresetKey = "XEN_PRESET_EXPLICIT";
constexpr std::string_view kModelKey = "XEN_MODEL";
// The card count a setup file is picked for when no layer names one.
constexpr std::string_view kDefaultSetup = "2";
// The setup key of the open profile (no checkpoint this engine serves): the MoE runtime's, as the script read it.
constexpr std::string_view kOpenSetupKey = "XEN_Q38_TP";
// What a setup file never sets beside its setup key: the checkpoint and what names it (one model's file serves every
// card count of it).
constexpr std::array<std::string_view, 3> kModelOwnKeys = {"XEN_MODEL", "XEN_SERVED_NAME", "XEN_MODELS_DIR"};

// One layer's values, each with where it came from.
struct Layer {
  std::map<std::string, std::pair<std::string, Origin>, std::less<>> values{};
  [[nodiscard]] const std::string *get(std::string_view id) const {
    const auto it = values.find(id);
    return it == values.end() ? nullptr : &it->second.first;
  }
};

// A misspelt key is named with the catalog key it is this close to (a typo, a plural).
constexpr size_t kMaxSuggestEdits = 2;

size_t edit_distance(std::string_view a, std::string_view b) {
  std::vector<size_t> row(b.size() + 1);
  for (size_t j = 0; j <= b.size(); ++j) row[j] = j;
  for (size_t i = 1; i <= a.size(); ++i) {
    size_t diag = row[0];
    row[0] = i;
    for (size_t j = 1; j <= b.size(); ++j) {
      const size_t up = row[j];
      row[j] = std::min({row[j] + 1, row[j - 1] + 1, diag + (a[i - 1] == b[j - 1] ? 0 : 1)});
      diag = up;
    }
  }
  return row[b.size()];
}

bool is_setup_file(const std::string &name) {
  const std::string n = fs::path(name).filename().string();
  if (!n.ends_with(".env")) return false;
  const size_t t = n.rfind(".tp");
  if (t == std::string::npos || t + 3 >= n.size() - 4) return false;
  return std::all_of(n.begin() + static_cast<std::ptrdiff_t>(t + 3), n.end() - 4, [](char c) { return c >= '0' && c <= '9'; });
}

// dir/presets/name.env -> dir/name.env (where the user's file of that name is); any other path as it is.
std::string user_file(const std::string &path) {
  const fs::path p(path);
  if (p.parent_path().filename() != "presets") return path;
  return (p.parent_path().parent_path() / p.filename()).string();
}

// dir/name.env -> itself when it exists, else the preset dir/presets/name.env when that exists, else itself.
std::string settings_file_for(const std::string &path) {
  const std::string user = user_file(path);
  const std::string preset = (fs::path(user).parent_path() / "presets" / fs::path(user).filename()).string();
  return paths::is_file(user) || !paths::is_file(preset) ? user : preset;
}

// Two folders are one when their real paths are (a path that does not exist: its text without trailing slashes).
bool same_dir(const std::string &a, const std::string &b) {
  if (a.empty() || b.empty()) return false;
  std::error_code ea, eb;
  const fs::path ra = fs::canonical(a, ea), rb = fs::canonical(b, eb);
  if (!ea && !eb) return ra == rb;
  auto bare = [](std::string s) {
    while (s.size() > 1 && s.back() == '/') s.pop_back();
    return s;
  };
  return bare(a) == bare(b);
}

std::string file_value(const std::string &path, std::string_view key) {
  const EnvValues v = EnvFile::read(path).values();
  const auto it = v.find(std::string(key));
  return it == v.end() ? std::string() : it->second;
}

// The model files of models/ (sorted), then the presets that no user file of the same name replaces; setup files and
// presets marked explicit (they need files beyond the checkpoint: by name only) left out.
std::vector<std::string> model_file_candidates(const std::string &root) {
  auto env_files = [](const fs::path &dir) {
    std::vector<std::string> out;
    std::error_code ec;
    for (const auto &e : fs::directory_iterator(dir, ec))
      if (const std::string n = e.path().filename().string(); e.is_regular_file() && n.ends_with(".env") && !n.starts_with(".") && !is_setup_file(n))
        out.push_back(e.path().string());
    std::sort(out.begin(), out.end());
    return out;
  };
  const fs::path models = fs::path(root) / "models";
  std::vector<std::string> out = env_files(models);
  for (const std::string &p : env_files(models / "presets"))
    if (!paths::is_file(user_file(p))) out.push_back(p);
  std::erase_if(out, [](const std::string &p) { return file_value(p, kExplicitPresetKey) == "1"; });
  return out;
}

class Resolver {
 public:
  explicit Resolver(const ResolveInput &in) : in_(in) {}

  Resolved run() {
    read_settings_file();
    read_environment();
    read_flags();
    if (!r_.report.ok()) return std::move(r_);
    find_model_file();
    if (!r_.model_file.empty()) read_model_and_setup_files();
    merge();
    post_steps();
    r_.profile = in_.profile_of ? in_.profile_of(r_.values.at(std::string(kModelKey))) : Profile{};
    fill_options();
    return std::move(r_);
  }

 private:
  [[nodiscard]] std::string relative(const std::string &path) const {
    return path.starts_with('/') || in_.root.empty() ? path : (fs::path(in_.root) / path).string();
  }
  // a path under the project folder as the scripts print it (relative to it)
  [[nodiscard]] std::string shown(const std::string &path) const {
    const std::string root = in_.root.ends_with('/') ? in_.root : in_.root + "/";
    return !in_.root.empty() && path.starts_with(root) ? path.substr(root.size()) : path;
  }

  // the value of a key set by the caller: the settings file over the environment
  [[nodiscard]] const std::string *user_value(std::string_view id) const {
    if (const std::string *v = file_.get(id)) return v;
    return env_.get(id);
  }

  void error(std::string rule, std::string key, std::string message) {
    r_.report.findings.push_back({.rule = std::move(rule), .keys = {std::move(key)}, .message = std::move(message), .stage = Stage::value});
  }
  void notice(std::string rule, std::string key, std::string message) {
    r_.report.findings.push_back(
        {.rule = std::move(rule), .severity = Severity::notice, .keys = {std::move(key)}, .message = std::move(message), .stage = Stage::value});
  }

  // A file's lines into `layer`: catalog keys (a former key with a notice), the pointer; every other line is passed
  // through to the server's environment (an unknown XEN_ key with a notice).
  void read_file_into(Layer &layer, const std::string &path, LayerKind kind, bool pass_other_lines) {
    for (const EnvFile::Entry &e : EnvFile::read(path).entries()) {
      const Origin origin{.layer = kind, .file = path, .line = e.line};
      if (e.key == kModelFileKey || e.key == kExplicitPresetKey) {
        if (e.key == kModelFileKey && kind == LayerKind::settings_file) file_pointer_ = e.value;
        continue;
      }
      if (const Setting *s = catalog().find(e.key)) {
        if (s->id() != e.key)
          notice("file.former-key", e.key, path + ":" + std::to_string(e.line) + ": " + e.key + " is now " + std::string(s->id()));
        layer.values[std::string(s->id())] = {e.value, origin};
        continue;
      }
      const bool xen = e.key.starts_with("XEN_");
      if (!pass_other_lines && !xen) continue;
      if (xen)
        notice("file.unknown-key", e.key,
               path + ":" + std::to_string(e.line) + ": " + e.key + " is not a setting of this build (passed on)" + nearest(e.key));
      passed_[kind][e.key] = e.value;
    }
  }

  void read_settings_file() {
    if (!in_.settings_file || in_.settings_file->empty()) return;
    const std::string path = *in_.settings_file;
    if (!paths::is_file(relative(path))) {
      error("file.missing", "", "settings file " + path + " not found");
      return;
    }
    read_file_into(file_, relative(path), LayerKind::settings_file, true);
  }

  void read_environment() {
    for (const auto &[k, v] : in_.environment) {
      if (k == kModelFileKey) caller_pointer_ = v;
      if (const Setting *s = catalog().find(k); s && k.starts_with("XEN_"))
        env_.values[std::string(s->id())] = {v, Origin{.layer = LayerKind::environment}};
    }
  }

  void read_flags() {
    for (size_t i = 0; i < in_.args.size(); ++i) {
      const std::string &a = in_.args[i];
      const Setting *s = catalog().find_flag(a);
      if (!s) {
        error("flag.unknown", "", "unknown option " + a + " (blueshift-server --help; docs/server-env.md)");
        return;
      }
      std::string value = "1";
      if (!s->presence_flag) {
        if (i + 1 >= in_.args.size()) {
          error("flag.value", std::string(s->id()), a + " needs a value");
          return;
        }
        value = in_.args[++i];
      }
      for (const Setting &e : catalog().all())  // a flag two entries share (--tp: XEN_TP, XEN_Q38_TP) sets both
        if (e.flag == s->flag) flags_.values[std::string(e.id())] = {value, Origin{.layer = LayerKind::flags}};
    }
  }

  // XEN_MODEL_ENV: an id (models/<id>.env) or a path, the user's file over the preset; unset / auto = the first model
  // file whose XEN_MODEL is this checkpoint; empty = none. A named file for another checkpoint than the XEN_MODEL the
  // caller set is not applied (the lookup instead).
  void find_model_file() {
    const std::optional<std::string> pointer = caller_pointer_ ? caller_pointer_ : file_pointer_;
    std::string ref = pointer.value_or("auto");
    const std::string *set_model = user_value(kModelKey);
    std::string want = set_model && !set_model->empty() ? *set_model : catalog().default_of(*catalog().find(kModelKey));
    want = expand_home(want);
    if (!ref.empty() && ref != "auto") {
      const std::string named = ref.find('/') != std::string::npos || ref.ends_with(".env") ? settings_file_for(relative(expand_home(ref)))
                                                                                              : settings_file_for(relative("models/" + ref + ".env"));
      if (!paths::is_file(named)) {
        r_.notes.push_back("start-server: XEN_MODEL_ENV=" + ref + ": " + named + " not found; no per-model settings");
        return;
      }
      const std::string its_model = file_value(named, kModelKey);
      if (set_model && !set_model->empty() && !same_dir(want, its_model)) {
        r_.notes.push_back("start-server: " + named + " is for " + its_model + ", not XEN_MODEL=" + *set_model + "; looking up that model's file");
        ref = "auto";
      } else {
        r_.model_file = named;
        return;
      }
    }
    if (ref != "auto") return;
    for (const std::string &f : model_file_candidates(in_.root))
      if (same_dir(want, file_value(f, kModelKey))) {
        r_.model_file = f;
        return;
      }
  }

  // The setup's file (<model file>.tp<N>.env, N = the arch's card key from the caller or the model's file, else 2):
  // never the setup key or kModelOwnKeys.
  void read_model_and_setup_files() {
    read_file_into(model_, r_.model_file, LayerKind::model_file, false);
    r_.notes.push_back("start-server: per-model settings from " + shown(r_.model_file));
    const std::string *caller_model = user_value(kModelKey);
    const std::string setup_model = caller_model && !caller_model->empty() ? *caller_model : model_.get(kModelKey) ? *model_.get(kModelKey) : "";
    const Profile p = in_.profile_of ? in_.profile_of(expand_home(setup_model)) : Profile{};
    const std::string key(p.setup_key.empty() ? kOpenSetupKey : p.setup_key);
    const std::string *n = user_value(key);
    if (!n || n->empty()) n = model_.get(key);
    const std::string count = n && !n->empty() ? *n : std::string(kDefaultSetup);
    const std::string base = r_.model_file.substr(0, r_.model_file.size() - 4);
    const std::string setup = settings_file_for(user_file(base) + ".tp" + count + ".env");
    if (!paths::is_file(setup)) return;
    Layer all;
    read_file_into(all, setup, LayerKind::setup_file, false);
    for (auto &[id, v] : all.values) {
      if (id == key || std::ranges::find(kModelOwnKeys, id) != kModelOwnKeys.end()) continue;
      setup_.values[id] = std::move(v);
    }
    r_.setup_file = setup;
    r_.notes.push_back("start-server: per-setup settings from " + shown(setup));
  }

  void merge() {
    for (const Setting &s : catalog().all()) {
      const std::string id(s.id());
      const std::string def = catalog().default_of(s);
      std::pair<std::string, Origin> v{def, Origin{}};
      for (const Layer *l : {&model_, &setup_, &env_, &file_, &flags_})
        if (const auto it = l->values.find(id); it != l->values.end()) v = it->second;
      if (v.first.empty() && v.second.layer != LayerKind::flags && empty_is_unset(s, def)) v.first = def;
      r_.values[id] = v.first;
      r_.origins[id] = v.second;
    }
  }

  // A file's or the environment's empty value of a flag setting is its default (`KEY=` in a file: the script's
  // ${KEY:-default}), unless empty is a value of its own there (XEN_HOT_RANK: no ranking file; XEN_VISION_FFMPEG: no
  // video decoder).
  static bool empty_is_unset(const Setting &s, const std::string &def) {
    return s.delivery == Delivery::flag && !(s.bounds.empty_ok && !def.empty());
  }

  // What the script did after the layers: the ranking file of an auto XEN_HOT_RANK (the checkpoint's folder in the
  // experts folder where the arch tiers its experts, else none); ~ and $HOME in paths.
  void post_steps() {
    for (const Setting &s : catalog().all())
      if (s.kind == Kind::path || s.path != PathRole::none) r_.values[std::string(s.id())] = expand_home(r_.values[std::string(s.id())]);
    for (const Setting &s : catalog().all()) {
      if (s.path != PathRole::ranking || r_.values[std::string(s.id())] != "auto") continue;
      const std::string &model = r_.values[std::string(kModelKey)];
      const Profile p = in_.profile_of ? in_.profile_of(model) : Profile{};
      r_.values[std::string(s.id())] = p.has.has(Capability::expert_tiering) ? auto_ranking_file(model) : "";
    }
  }

  // The ranking file in the experts folder (state_dir.hpp); one the checkout's old folder still holds is noted for the
  // server to copy over, so an upgrade in place keeps what the model learned.
  std::string auto_ranking_file(const std::string &model) {
    const std::string file = ranking_file(experts_root(in_.environment, in_.root), model);
    const std::string legacy = ranking_file(legacy_experts_root(in_.root), model);
    if (file != legacy && !paths::is_file(file) && paths::is_file(legacy)) r_.ranking_import = RankingImport{.from = legacy, .to = file};
    return file;
  }

  // The options from the values; a flag two entries share takes the entry the arch reads (both read: the later one).
  void fill_options() {
    for (const Setting &s : catalog().all()) {
      if (!s.bound()) continue;
      const bool shadowed = !applies(s, r_.profile) && std::ranges::any_of(catalog().all(), [&](const Setting &o) {
                              return &o != &s && !o.flag.empty() && o.flag == s.flag && applies(o, r_.profile);
                            });
      const std::string &v = r_.values[std::string(s.id())];
      if (shadowed || v == catalog().default_of(s)) continue;  // the field's initialiser is the default
      if (s.bind.set(r_.options, v)) continue;
      const auto f = check_value(s, v);  // its words ("a whole number"), else the field's type refused it
      error("value." + std::string(kind_name(s.kind)), std::string(s.id()),
            std::string(s.id()) + " " + v + ": " + (f ? f->message : "not a value of its field"));
    }
    for (const Setting &s : catalog().all())
      if (s.delivery == Delivery::environment && r_.origins[std::string(s.id())].layer != LayerKind::defaults &&
          r_.origins[std::string(s.id())].layer != LayerKind::environment)
        r_.environment.emplace_back(std::string(s.id()), r_.values[std::string(s.id())]);
    pass_other_keys();
  }

  // The other keys, the highest layer's value each (the settings file over the setup's over the model's); a key the
  // caller's environment has is the caller's there.
  void pass_other_keys() {
    std::map<std::string, std::string, std::less<>> out;
    for (const LayerKind k : {LayerKind::model_file, LayerKind::setup_file, LayerKind::settings_file})
      for (const auto &[key, v] : passed_[k])
        if (k == LayerKind::settings_file || !caller_has(key)) out[key] = v;
    for (auto &[key, v] : out) r_.environment.emplace_back(key, std::move(v));
  }

  [[nodiscard]] bool caller_has(std::string_view key) const {
    return std::ranges::any_of(in_.environment, [&](const auto &kv) { return kv.first == key; });
  }

  // " (XEN_SLOTS?)" when a catalog key is one or two edits away from `key`, else "".
  static std::string nearest(std::string_view key) {
    std::string_view best;
    size_t best_edits = kMaxSuggestEdits + 1;
    for (const Setting &s : catalog().all())
      if (const size_t d = edit_distance(key, s.id()); d < best_edits) best = s.id(), best_edits = d;
    return best.empty() ? std::string() : " (" + std::string(best) + "?)";
  }

  const ResolveInput &in_;
  Resolved r_{};
  Layer file_{}, env_{}, flags_{}, model_{}, setup_{};
  std::optional<std::string> caller_pointer_{}, file_pointer_{};
  std::map<LayerKind, std::map<std::string, std::string, std::less<>>> passed_{};  // keys outside the catalog, by layer
};

// A word of a command line: plain as it is, else single-quoted as a settings file writes it; empty as ''.
std::string shell_word(std::string_view w) { return w.empty() ? std::string("''") : env_quote(w); }

}  // namespace

std::string_view layer_name(LayerKind k) {
  switch (k) {
    case LayerKind::defaults: return "default";
    case LayerKind::model_file: return "model file";
    case LayerKind::setup_file: return "setup file";
    case LayerKind::environment: return "environment";
    case LayerKind::settings_file: return "settings file";
    case LayerKind::flags: return "flag";
  }
  return "?";
}

Resolved resolve(const ResolveInput &in) { return Resolver(in).run(); }

std::vector<std::pair<std::string, std::string>> process_environment() {
  std::vector<std::pair<std::string, std::string>> out;
  for (char **e = environ; e && *e; ++e) {
    const std::string_view kv = *e;
    if (const size_t eq = kv.find('='); eq != std::string_view::npos) out.emplace_back(kv.substr(0, eq), kv.substr(eq + 1));
  }
  return out;
}

std::string command_line(const Resolved &r, std::string_view program) {
  static const serve::Options initial{};
  std::string out(program);
  std::set<std::string_view> printed;
  const auto settings = catalog().all();
  for (size_t i = 0; i < settings.size(); ++i) {
    const Setting &s = settings[i];
    if (s.flag.empty() || s.delivery != Delivery::flag || printed.contains(s.flag)) continue;
    // the entry the arch reads speaks for its flag; both read (the open profile): the later one
    const Setting *speaker = &s;
    for (size_t j = i + 1; j < settings.size(); ++j)
      if (settings[j].flag == s.flag && (applies(settings[j], r.profile) || !applies(*speaker, r.profile))) speaker = &settings[j];
    printed.insert(s.flag);
    // A setting the arch does not read is printed at its field's initial value (as if never set): the server ignores a
    // file's value of it (with a warning), and the command line, setting it, would be refused.
    const bool unread = !r.profile.arch.empty() && !applies(*speaker, r.profile);
    const std::string v = !unread ? r.values.at(std::string(speaker->id()))
                          : speaker->bound() ? speaker->bind.get(initial)
                                             : catalog().default_of(*speaker);
    if (speaker->presence_flag) {
      if (v == "1") out += " " + std::string(s.flag);
      continue;
    }
    if (v.empty() && (v == catalog().default_of(*speaker) || !speaker->bound() || speaker->bind.get(initial).empty())) continue;  // empty = unset
    out += " " + std::string(s.flag) + " " + shell_word(v);
  }
  return out;
}

std::string explain_text(const Resolved &r, bool all) {
  std::string out;
  for (const Setting &s : catalog().all()) {
    const std::string id(s.id());
    const std::string &v = r.values.at(id);
    const std::string def = catalog().default_of(s);
    const Origin &o = r.origins.at(id);
    if (!all && o.layer == LayerKind::defaults) continue;
    std::string where = o.file.empty() ? std::string(layer_name(o.layer)) : o.file + ":" + std::to_string(o.line);
    char line[512];
    std::snprintf(line, sizeof line, "%-34s = %-24s %s%s\n", id.c_str(), shell_word(v).c_str(), where.c_str(),
                  v == def ? "" : ("   (default " + shell_word(def) + ")").c_str());
    out += line;
  }
  out += "model file: " + (r.model_file.empty() ? std::string("none") : r.model_file) + "\n";
  out += "setup file: " + (r.setup_file.empty() ? std::string("none") : r.setup_file) + "\n";
  for (const auto &[k, v] : r.environment) out += "environment: " + k + "=" + shell_word(v) + "\n";
  return out;
}

}  // namespace xenithium::settings
