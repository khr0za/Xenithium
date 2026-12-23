// Xenithium · a model's settings files as the console keeps them (settings_files.hpp).
#include "settings_files.hpp"

#include <sys/stat.h>

#include <algorithm>
#include <filesystem>

#include "api_error.hpp"
#include "browser_values.hpp"
#include "catalogue.hpp"
#include "clock.hpp"
#include "console.hpp"
#include "json_out.hpp"
#include "launching.hpp"
#include "shipped_presets.hpp"
#include "xenithium/util/sha256.hpp"

namespace xenithium::launch::web {

namespace {

// The card count a model without a setup value starts with: scripts/start-server.sh's default setup (the same value
// read_model_settings layers).
constexpr std::string_view kDefaultSetup = "2";
// A rescan of the models folder (config.json and safetensors headers of every checkpoint) at most this often: the
// server's watcher asks for the running model's settings twice a second.
constexpr std::chrono::seconds kModelScanTtl{5};
constexpr std::string_view kStateFormat = "xenithium.settings-versions/1";

std::string shown_path(const std::string &root, const std::string &path) {
  return path.starts_with(root + "/") ? path.substr(root.size() + 1) : tilde(path);
}

std::optional<std::string> value_of(const Values &v, const std::string &key) {
  const auto it = v.find(key);
  return it == v.end() ? std::nullopt : std::optional<std::string>(it->second);
}

int64_t mtime_ms(const std::string &path) {
  struct stat st {};
  if (stat(path.c_str(), &st) != 0) return 0;
  return static_cast<int64_t>(st.st_mtim.tv_sec) * 1000 + st.st_mtim.tv_nsec / 1'000'000;
}

std::optional<ActivePreset> active_preset_from(const json::Value &v) {
  if (!v.is_object()) return std::nullopt;
  ActivePreset p{.id = string_at(v, "id").value_or(""), .name = string_at(v, "name").value_or(""), .applied = std::nullopt};
  if (const json::Value *a = v.get_object("applied"))
    p.applied = AppliedPart{.ticked = int_at(*a, "ticked").value_or(0), .total = int_at(*a, "total").value_or(0)};
  return p;
}

// Write a whole file, or remove it (nullopt: the file did not exist before the write being undone).
void restore_file(const std::string &path, const std::optional<std::string> &text) {
  if (!text) {
    std::error_code ec;
    std::filesystem::remove(path, ec);
    return;
  }
  std::string err;
  if (!write_text_atomic(path, *text, &err)) throw ApiError(status::kInternal, "write_failed", "Could not restore " + tilde(path) + ": " + err + ".");
}

}  // namespace

json::Value to_json(const std::optional<ActivePreset> &p) {
  if (!p) return jnull();
  return jobj({{"id", jstr(p->id)},
               {"name", jstr(p->name)},
               {"applied", p->applied ? jobj({{"ticked", jint(p->applied->ticked)}, {"total", jint(p->applied->total)}}) : jnull()}});
}

json::Value to_json(const SavedSettings &s) {
  json::Value values = json::Value::object();
  for (const auto &[k, v] : s.values) values.set(k, jstr(v));
  return jobj({{"model_id", jstr(s.model_id)},
               {"file", jstr(s.file)},
               {"version", jint(s.version)},
               {"saved_at_ms", jint(s.saved_at_ms)},
               {"values", values},
               {"preset", to_json(s.preset)}});
}

// ---- what is kept on disk

struct SettingsFiles::Files {
  std::string model_file{};  // the user's path
  std::string model_text{};  // the user's file, else the shipped preset ("" when neither exists)
  bool user_file = false;  // the user's file exists
  std::string setup_file{};  // the setup's file, the user's path; "" for an arch without setups
  std::string setup_text{};
  Values values{};  // the catalog keys the files set
  std::string setup{};
  [[nodiscard]] std::string sha() const { return util::sha256_hex(model_text + '\0' + setup_file + '\0' + setup_text); }
};

struct SettingsFiles::State {
  int64_t version = 0;  // 0: none recorded yet
  int64_t saved_at_ms = 0;
  std::string files_sha{};  // of the files as last read or written: another text is a change on disk
  std::optional<ActivePreset> preset{};
  bool preset_recorded = false;  // false: none chosen here yet (the shipped preset stands while no user file exists)
  std::optional<int64_t> launched_version{};
  std::vector<int64_t> undo{};  // snapshot versions, oldest first
};

struct SettingsFiles::Snapshot {
  int64_t version = 0;
  int64_t saved_at_ms = 0;
  std::optional<ActivePreset> preset{};
  bool preset_recorded = false;
  std::vector<std::pair<std::string, std::optional<std::string>>> files{};  // path -> text (nullopt: did not exist)

  [[nodiscard]] json::Value to_json() const {
    json::Value list = jarr();
    for (const auto &[path, text] : files) list.push(jobj({{"path", jstr(path)}, {"text", jstr_or_null(text)}}));
    return jobj({{"version", jint(version)},
                 {"saved_at_ms", jint(saved_at_ms)},
                 {"preset", web::to_json(preset)},
                 {"preset_recorded", jbool(preset_recorded)},
                 {"files", list}});
  }
  static std::optional<Snapshot> from_json(const json::Value &v) {
    const json::Value *list = v.is_object() ? v.get_array("files") : nullptr;
    if (!list) return std::nullopt;
    Snapshot s{.version = int_at(v, "version").value_or(0),
               .saved_at_ms = int_at(v, "saved_at_ms").value_or(0),
               .preset = v.get("preset") ? active_preset_from(*v.get("preset")) : std::nullopt,
               .preset_recorded = bool_at(v, "preset_recorded").value_or(false),
               .files = {}};
    for (const json::Value &f : list->arr) s.files.emplace_back(string_at(f, "path").value_or(""), string_at(f, "text"));
    return s;
  }
};

struct SettingsFiles::Synced {
  State state{};
  Files files{};
};

SettingsFiles::SettingsFiles(const ConsolePaths &paths, const Catalog &cat, const ModelShelf &shelf, EventHub &hub)
    : root_(paths.root), model_envs_dir_(paths.model_envs_dir), console_dir_(paths.console_dir), cat_(cat), shelf_(shelf), hub_(hub), defaults_(defaults_of(cat)) {}

std::string SettingsFiles::versions_dir(std::string_view model_id) const { return join_path(join_path(console_dir_, "versions"), std::string(model_id)); }

SettingsFiles::State SettingsFiles::load_state(std::string_view model_id) const {
  State st;
  std::string text;
  json::Value v;
  if (!read_text(join_path(versions_dir(model_id), "state.json"), text) || !json::parse(text, v) || !v.is_object()) return st;
  st.version = int_at(v, "version").value_or(0);
  st.saved_at_ms = int_at(v, "saved_at_ms").value_or(0);
  st.files_sha = string_at(v, "files_sha").value_or("");
  st.preset = v.get("preset") ? active_preset_from(*v.get("preset")) : std::nullopt;
  st.preset_recorded = bool_at(v, "preset_recorded").value_or(false);
  if (const std::optional<int64_t> l = int_at(v, "launched_version")) st.launched_version = l;
  if (const json::Value *undo = v.get_array("undo"))
    for (const json::Value &n : undo->arr)
      if (n.is_number()) st.undo.push_back(static_cast<int64_t>(n.num));
  return st;
}

void SettingsFiles::save_state(std::string_view model_id, const State &st) const {
  json::Value undo = jarr();
  for (const int64_t n : st.undo) undo.push(jint(n));
  const json::Value v = jobj({{"format", jstr(kStateFormat)},
                              {"version", jint(st.version)},
                              {"saved_at_ms", jint(st.saved_at_ms)},
                              {"files_sha", jstr(st.files_sha)},
                              {"preset", to_json(st.preset)},
                              {"preset_recorded", jbool(st.preset_recorded)},
                              {"launched_version", jint_or_null(st.launched_version)},
                              {"undo", undo}});
  std::error_code ec;
  std::filesystem::create_directories(versions_dir(model_id), ec);
  std::string err;
  if (!write_text_atomic(join_path(versions_dir(model_id), "state.json"), json::dump(v) + "\n", &err))
    throw ApiError(status::kInternal, "write_failed", "Could not record the settings version: " + err + ". Check that " + tilde(console_dir_) + " is writable.");
}

void SettingsFiles::publish(std::string_view model_id, int64_t version) { hub_.publish("settings", jobj({{"model_id", jstr(model_id)}, {"version", jint(version)}})); }

// ---- reading

ModelInfo SettingsFiles::model(std::string_view id) {
  std::lock_guard<std::mutex> g(mu_);
  const auto find = [&]() -> std::optional<ModelInfo> {
    for (const ModelInfo &m : scanned_)
      if (ModelShelf::id_of(m) == id) return m;
    return std::nullopt;
  };
  const bool fresh = std::chrono::steady_clock::now() - scanned_at_ < kModelScanTtl;
  if (fresh)
    if (std::optional<ModelInfo> m = find()) return *m;
  scanned_ = shelf_.scan();
  scanned_at_ = std::chrono::steady_clock::now();
  if (std::optional<ModelInfo> m = find()) return *m;
  throw ApiError(status::kNotFound, "not_found", std::string(id) + " is not in " + tilde(shelf_.dir()) + ". Pick a model from the list.");
}

std::string SettingsFiles::model_file(const ModelInfo &m) const { return read_model_settings(cat_, defaults_, model_envs_dir_, m).file; }

SettingsFiles::Files SettingsFiles::read_files(const ModelInfo &m) const {
  const ModelSettings ms = read_model_settings(cat_, defaults_, model_envs_dir_, m);
  Files f{.model_file = ms.file, .model_text = {}, .user_file = is_file(ms.file), .setup_file = ms.setup_file, .setup_text = {}, .values = {}, .setup = {}};
  read_text(readable_env_path(f.model_file), f.model_text);
  for (const auto &[k, v] : EnvFile::parse(f.model_text).values())
    if (cat_.find(k)) f.values[k] = v;
  if (!f.setup_file.empty()) {
    read_text(readable_env_path(f.setup_file), f.setup_text);
    for (const auto &[k, v] : EnvFile::parse(f.setup_text).values())
      if (const Spec *s = cat_.find(k); s && !is_shared_setting(*s)) f.values[k] = v;
    f.setup = setup_of_file(f.setup_file);
  }
  return f;
}

// The record of the files as they are now: the first read starts it; a file changed on disk since (an editor, the
// terminal launcher) is a new version, announced like a write here.
SettingsFiles::Synced SettingsFiles::sync_locked(const ModelInfo &m) {
  const std::string id = ModelShelf::id_of(m);
  Synced s{.state = load_state(id), .files = read_files(m)};
  const std::string sha = s.files.sha();
  if (s.state.version > 0 && s.state.files_sha == sha) return s;
  const bool changed_on_disk = s.state.version > 0;
  s.state.version += 1;
  s.state.saved_at_ms = changed_on_disk ? unix_now_ms() : mtime_ms(readable_env_path(s.files.model_file));
  s.state.files_sha = sha;
  save_state(id, s.state);
  if (changed_on_disk) publish(id, s.state.version);
  return s;
}

SavedSettings SettingsFiles::saved_of(const ModelInfo &m, const Synced &s) const {
  std::optional<ActivePreset> preset = s.state.preset;
  if (!s.state.preset_recorded && !s.files.user_file)
    if (const std::optional<ShippedPreset> shipped = shipped_preset_of_setup(cat_, s.files.model_file, m, s.files.setup))
      preset = ActivePreset{.id = shipped->id, .name = shipped->name, .applied = std::nullopt};
  return {.model_id = ModelShelf::id_of(m),
          .file = shown_path(root_, s.files.model_file),
          .version = s.state.version,
          .saved_at_ms = s.state.saved_at_ms,
          .values = s.files.values,
          .preset = preset,
          .setup = s.files.setup};
}

SavedSettings SettingsFiles::read(std::string_view model_id) {
  const ModelInfo m = model(model_id);
  std::lock_guard<std::mutex> g(mu_);
  return saved_of(m, sync_locked(m));
}

Values SettingsFiles::launch_values_for(const ModelInfo &m, const Values &file_values) const {
  Values v = full_values(m, file_values);
  const std::string served = value_of(v, "XEN_SERVED_NAME").value_or("");
  if (!m.name.empty() && (served.empty() || served == value_of(defaults_, "XEN_SERVED_NAME").value_or(""))) v["XEN_SERVED_NAME"] = m.name;
  return launch_values_of(cat_, defaults_, m.arch, v);
}

// ---- writing

Values SettingsFiles::full_values(const ModelInfo &m, const Values &file_values) const {
  Values full = defaults_;
  for (const auto &[k, v] : file_values) full[k] = v;
  if (!file_values.contains("XEN_MODEL")) full["XEN_MODEL"] = m.path;
  return full;
}

void SettingsFiles::refuse_invalid(const ModelInfo &m, const Values &before, const Values &after) const {
  const std::vector<std::string> changed = changed_keys(cat_, defaults_, before, after);
  const Values full = full_values(m, after);
  for (const Issue &i : validate(full, m.arch, root_, max_context_of(m), max_hot_of(m), trained_positions_of(m))) {
    // A value the file already had is not this write's: a file broken elsewhere stays editable.
    if (!i.error || std::ranges::find(changed, i.key) == changed.end()) continue;
    throw ApiError(status::kBadRequest, "invalid", i.key + " = " + value_of(full, i.key).value_or("") + ": " + i.msg + ". Change it before saving.");
  }
  const BrowserScope scope{.root = root_, .model_dir = m.path, .models_dir = shelf_.dir(), .keys_file = console_keys_file(model_envs_dir_)};
  for (const std::string &key : changed)
    if (const std::optional<std::string> why = browser_value_refusal(key, value_of(full, key).value_or(""), scope))
      throw ApiError(status::kBadRequest, "invalid", key + " = " + value_of(full, key).value_or("") + ": " + *why + ".");
}

// The model's file as the terminal launcher saves it: every line it has stays (a key it lists stays, also at its
// default), a new key is written when it differs from the default, the file names its checkpoint. With setups it
// holds the shared settings only.
std::string SettingsFiles::model_file_text(const ModelInfo &m, const Files &now, const Values &full) const {
  const bool split = !setup_key_of(m.arch).empty();
  const std::string who = m.name + " (" + m.arch + ")";
  std::string text = now.user_file ? now.model_text
                                   : preset_seed(now.model_file, "# " + who + ": your settings, started from the preset models/presets/" + model_env_id(now.model_file) +
                                                                     ".env.\n# Read by scripts/start-server.sh instead of the preset; delete this file to return to it.\n");
  if (text.empty())
    text = "# " + who + ": its settings, read by scripts/start-server.sh (docs/server-env.md,\n# \"Per-model settings files\"); edit by hand, with scripts/launch.sh or the web console.\n";
  EnvFile f = EnvFile::parse(text);
  Values shared;
  for (const Spec &s : cat_.specs)
    if (!split || is_shared_setting(s)) shared[s.key] = value_of(full, s.key).value_or("");
  apply_values(f, shared, defaults_, cat_, true);
  f.erase("XEN_MODELS_DIR");  // a global: it stays in server.env, not in a model's file
  if (!f.has("XEN_MODEL")) f.set("XEN_MODEL", value_of(full, "XEN_MODEL").value_or(m.path));
  return f.text();
}

// A setup's file as the terminal launcher saves it: the settings that are not shared, where they differ from the
// model's file and the defaults.
std::string SettingsFiles::setup_file_text(const ModelInfo &m, const std::string &setup_path, const std::string &setup, const Values &full,
                                           const Values &model_file_values) const {
  const std::string setup_key = setup_key_of(m.arch);
  const std::string who = m.name + " (" + m.arch + "), setup " + setup_key + "=" + setup;
  std::string text;
  if (!read_text(setup_path, text))
    text = preset_seed(setup_path, "# " + who + ": your settings, started from the preset models/presets/" + model_env_id(setup_path) +
                                       ".env.\n# Read by scripts/start-server.sh instead of the preset; delete this file to return to it.\n");
  if (text.empty())
    text = "# " + who + ": this setup's settings over the model's file, read by scripts/start-server.sh\n# (docs/server-env.md, \"Per-setup settings files\"); edit by hand, with scripts/launch.sh or the web console.\n";
  EnvFile f = EnvFile::parse(text);
  Values part;
  Values inherited = defaults_;
  for (const Spec &s : cat_.specs) {
    if (is_shared_setting(s)) {
      f.erase(s.key);  // shared settings live in the model's file
      continue;
    }
    part[s.key] = value_of(full, s.key).value_or("");
    if (const std::optional<std::string> v = value_of(model_file_values, s.key)) inherited[s.key] = *v;
  }
  apply_values(f, part, inherited, cat_, false);
  return f.text();
}

std::vector<std::pair<std::string, std::string>> SettingsFiles::texts_for(const ModelInfo &m, const Files &now, const Values &values) const {
  const Values full = full_values(m, values);
  const std::string model_text = model_file_text(m, now, full);
  std::vector<std::pair<std::string, std::string>> out{{now.model_file, model_text}};
  const std::string setup_key = setup_key_of(m.arch);
  if (setup_key.empty()) return out;
  const std::string asked = value_of(full, setup_key).value_or("");
  const std::string setup = asked.empty() ? std::string(kDefaultSetup) : asked;
  const std::string setup_path = setup_env_path(now.model_file, setup);
  out.emplace_back(setup_path, setup_file_text(m, setup_path, setup, full, EnvFile::parse(model_text).values()));
  return out;
}

// Keeps the files `texts` will replace (and the record's preset) as the snapshot of the current version, the oldest
// beyond kKeptVersions dropped. Thrown before any settings file is written: a write without its undo never happens.
void SettingsFiles::keep_for_undo(std::string_view model_id, State &st, const std::vector<std::pair<std::string, std::string>> &texts) const {
  Snapshot before{.version = st.version, .saved_at_ms = st.saved_at_ms, .preset = st.preset, .preset_recorded = st.preset_recorded, .files = {}};
  for (const auto &[path, text] : texts) {
    std::string old;
    before.files.emplace_back(path, is_file(path) && read_text(path, old) ? std::optional<std::string>(old) : std::nullopt);
  }
  const std::string dir = versions_dir(model_id);
  std::error_code ec;
  std::filesystem::create_directories(dir, ec);
  std::string err;
  if (!write_text_atomic(join_path(dir, std::to_string(before.version) + ".json"), json::dump(before.to_json()) + "\n", &err))
    throw ApiError(status::kInternal, "write_failed", "Could not keep the version for undo: " + err + ". Nothing was saved.");
  st.undo.push_back(before.version);
  while (st.undo.size() > kKeptVersions) {
    std::filesystem::remove(join_path(dir, std::to_string(st.undo.front()) + ".json"), ec);
    st.undo.erase(st.undo.begin());
  }
}

SavedSettings SettingsFiles::write(std::string_view model_id, int64_t base_version, const Values &values, std::optional<ActivePreset> preset) {
  const ModelInfo m = model(model_id);
  std::lock_guard<std::mutex> g(mu_);
  Synced s = sync_locked(m);
  if (base_version != s.state.version)
    throw ApiError(status::kConflict, "stale_version", shown_path(root_, s.files.model_file) + " changed since it was loaded. Reload it before saving.");
  refuse_invalid(m, s.files.values, values);
  const std::vector<std::pair<std::string, std::string>> texts = texts_for(m, s.files, values);
  keep_for_undo(model_id, s.state, texts);
  for (const auto &[path, text] : texts) {
    std::error_code ec;
    std::filesystem::create_directories(std::filesystem::path(path).parent_path(), ec);
    std::string err;
    if (!write_text_atomic(path, text, &err)) throw ApiError(status::kInternal, "write_failed", "Could not save " + tilde(path) + ": " + err + ".");
  }
  s.state.version += 1;
  s.state.saved_at_ms = unix_now_ms();
  s.state.preset = std::move(preset);
  s.state.preset_recorded = true;
  s.files = read_files(m);
  s.state.files_sha = s.files.sha();
  save_state(model_id, s.state);
  publish(model_id, s.state.version);
  return saved_of(m, s);
}

SavedSettings SettingsFiles::set_preset(std::string_view model_id, std::optional<ActivePreset> preset) {
  const ModelInfo m = model(model_id);
  std::lock_guard<std::mutex> g(mu_);
  Synced s = sync_locked(m);
  s.state.preset = std::move(preset);
  s.state.preset_recorded = true;
  save_state(model_id, s.state);
  publish(model_id, s.state.version);
  return saved_of(m, s);
}

SavedSettings SettingsFiles::undo(std::string_view model_id) {
  const ModelInfo m = model(model_id);
  std::lock_guard<std::mutex> g(mu_);
  Synced s = sync_locked(m);
  if (s.state.undo.empty()) throw ApiError(status::kConflict, "nothing_to_undo", "No earlier version is kept for " + std::string(model_id) + ". Nothing was changed.");
  const int64_t top = s.state.undo.back();
  if (s.state.launched_version && top < *s.state.launched_version)
    throw ApiError(status::kConflict, "nothing_to_undo", "A launch already used these settings, so undo stops here. Change them in Configure instead.");
  const std::string path = join_path(versions_dir(model_id), std::to_string(top) + ".json");
  std::string text;
  json::Value v;
  const std::optional<Snapshot> snap = read_text(path, text) && json::parse(text, v) ? Snapshot::from_json(v) : std::nullopt;
  if (!snap) throw ApiError(status::kConflict, "nothing_to_undo", "The kept version " + std::to_string(top) + " is unreadable (" + tilde(path) + "). Nothing was changed.");
  for (const auto &[file, contents] : snap->files) restore_file(file, contents);
  std::error_code ec;
  std::filesystem::remove(path, ec);
  s.state.undo.pop_back();
  s.state.version += 1;
  s.state.saved_at_ms = unix_now_ms();
  s.state.preset = snap->preset;
  s.state.preset_recorded = snap->preset_recorded;
  s.files = read_files(m);
  s.state.files_sha = s.files.sha();
  save_state(model_id, s.state);
  publish(model_id, s.state.version);
  return saved_of(m, s);
}

void SettingsFiles::note_launch(std::string_view model_id) {
  const ModelInfo m = model(model_id);
  std::lock_guard<std::mutex> g(mu_);
  Synced s = sync_locked(m);
  s.state.launched_version = s.state.version;
  save_state(model_id, s.state);
}

}  // namespace xenithium::launch::web
