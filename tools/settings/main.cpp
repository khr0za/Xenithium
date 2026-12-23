// Changed by khr0za.
// blueshift-settings: the settings catalog's generators and gates, and the resolver's views of a settings file.
//   blueshift-settings snapshot --write|--check [FILE]   tests/data/settings_catalog.json: every default, range and
//                                                       visibility, one line per setting, and the keys each arch reads
//                                                       (a change is a diff in review). --write refuses a changed
//                                                       default that the KV store's caches depend on (kKvStoreVersion)
//   blueshift-settings docs --write|--check [FILE]       the generated tables of docs/server-env.md (between its
//                                                       marker lines; the prose around them is hand-written)
//   blueshift-settings lint-presets [DIR]                 every file of models/presets/: each key a setting, each value
//                                                       one its arch takes; a value equal to its default is listed
//                                                       (kept: a preset may name it on purpose)
//   blueshift-settings explain FILE [all]                where each value FILE resolves to comes from (all: every key)
//   blueshift-settings diff A B                          the keys two settings files resolve differently, both origins
//   blueshift-settings check FILE                        the findings of FILE's configuration up to the model stage
// FILE is resolved as the server resolves --settings FILE (from the project folder: models/, the caller's environment).
// Exit 0 = done / equal / no error, 1 = the file differs or a check found an error, 2 = a usage error.
#include <algorithm>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <optional>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

#include "xenithium/model/arch.hpp"
#include "xenithium/settings/check.hpp"
#include "xenithium/settings/docs.hpp"
#include "xenithium/settings/env_file.hpp"
#include "xenithium/settings/render.hpp"
#include "xenithium/settings/resolve.hpp"

namespace {

constexpr std::string_view kSnapshotFile = "tests/data/settings_catalog.json";
constexpr std::string_view kDocsFile = "docs/server-env.md";
constexpr std::string_view kPresetsDir = "models/presets";

bool read_file(const std::string &path, std::string &out) {
  std::ifstream f(path, std::ios::binary);
  if (!f) return false;
  std::stringstream ss;
  ss << f.rdbuf();
  out = ss.str();
  return true;
}

bool write_file(const std::string &path, const std::string &text) {
  std::ofstream f(path, std::ios::binary | std::ios::trunc);
  f << text;
  return static_cast<bool>(f);
}

// The first line where two texts differ, both sides, for the gate's message.
void print_first_difference(std::string_view want, std::string_view have) {
  std::istringstream a{std::string(want)}, b{std::string(have)};
  std::string la, lb;
  for (int line = 1;; ++line) {
    const bool ga = static_cast<bool>(std::getline(a, la)), gb = static_cast<bool>(std::getline(b, lb));
    if (!ga && !gb) return;
    if (la != lb || ga != gb) {
      std::fprintf(stderr, "line %d\n  generated: %s\n  file:      %s\n", line, ga ? la.c_str() : "(end)", gb ? lb.c_str() : "(end)");
      return;
    }
  }
}

// --write: the file becomes `text`; --check: it must equal it.
int write_or_check(const std::string &mode, const std::string &path, const std::string &text, const char *regenerate) {
  if (mode == "--write") {
    if (!write_file(path, text)) {
      std::fprintf(stderr, "blueshift-settings: cannot write %s\n", path.c_str());
      return 2;
    }
    std::printf("wrote %s\n", path.c_str());
    return 0;
  }
  std::string have;
  if (!read_file(path, have)) {
    std::fprintf(stderr, "blueshift-settings: %s not readable; run `%s`\n", path.c_str(), regenerate);
    return 1;
  }
  if (have == text) return 0;
  std::fprintf(stderr, "blueshift-settings: %s is not what the catalog generates; run `%s` and review the diff\n", path.c_str(), regenerate);
  print_first_difference(text, have);
  return 1;
}

namespace st = xenithium::settings;

int docs(const std::string &mode, const std::string &path) {
  std::string text, error;
  if (!read_file(path, text)) {
    std::fprintf(stderr, "blueshift-settings: %s not readable\n", path.c_str());
    return 2;
  }
  const auto updated = st::docs_update(text, xenithium::model::arch_profiles(), error);
  if (!updated) {
    std::fprintf(stderr, "blueshift-settings: %s: %s\n", path.c_str(), error.c_str());
    return 2;
  }
  return write_or_check(mode, path, *updated, "build/blueshift-settings docs --write");
}

// FILE as the server resolves --settings FILE from the project folder; nullopt (said) when a layer has an error.
std::optional<st::Resolved> resolve_file(const std::string &file) {
  st::Resolved r = st::resolve({.root = std::filesystem::current_path().string(),
                                .settings_file = file,
                                .environment = st::process_environment(),
                                .profile_of = xenithium::model::arch_settings_of});
  if (const st::Finding *f = r.report.first_error()) {
    std::fprintf(stderr, "blueshift-settings: %s\n", f->message.c_str());
    return std::nullopt;
  }
  return r;
}

int explain(const std::string &file, bool all) {
  const auto r = resolve_file(file);
  if (!r) return 1;
  std::fputs(st::explain_text(*r, all).c_str(), stdout);
  return 0;
}

std::string origin_text(const st::Origin &o) {
  return o.file.empty() ? std::string(st::layer_name(o.layer)) : o.file + ":" + std::to_string(o.line);
}

int diff(const std::string &a, const std::string &b) {
  const auto ra = resolve_file(a), rb = resolve_file(b);
  if (!ra || !rb) return 1;
  int differ = 0;
  for (const st::Setting &s : st::catalog().all()) {
    const std::string id(s.id());
    const std::string &va = ra->values.at(id), &vb = rb->values.at(id);
    if (va == vb) continue;
    ++differ;
    std::printf("%-34s %s (%s)  |  %s (%s)\n", id.c_str(), va.c_str(), origin_text(ra->origins.at(id)).c_str(), vb.c_str(),
                origin_text(rb->origins.at(id)).c_str());
  }
  std::printf("%d setting(s) differ\n", differ);
  return 0;
}

int check(const std::string &file) {
  const auto r = resolve_file(file);
  if (!r) return 1;
  // the file's own lines first (a key that is not a setting of this build, a former key): the notices the server
  // prints at start, each message already naming the file, line and key
  for (const st::Finding &f : r->report.findings)
    std::printf("%-7s %s\n", std::string(st::severity_name(f.severity)).c_str(), f.message.c_str());
  const st::Report report = st::check({.values = r->values, .profile = r->profile, .root = std::filesystem::current_path().string()});
  for (const st::Finding &f : report.findings)
    std::printf("%-7s %s\n", std::string(st::severity_name(f.severity)).c_str(), st::headline_of(f, st::Spelling::key).c_str());
  return report.ok() ? 0 : 1;
}

// The arch profile of a preset's checkpoint (the open profile when the checkpoint is not on this host), and the
// preset's model file for a setup file (models/presets/<id>.tp<N>.env reads the checkpoint of <id>.env).
st::Profile preset_profile(const std::filesystem::path &file) {
  std::string name = file.filename().string();
  if (const size_t tp = name.rfind(".tp"); tp != std::string::npos && name.ends_with(".env") && tp + 3 < name.size() - 4) name = name.substr(0, tp) + ".env";
  const auto values = st::EnvFile::read((file.parent_path() / name).string()).values();
  const auto model = values.find("XEN_MODEL");
  return xenithium::model::arch_settings_of(model == values.end() ? std::string() : st::expand_home(model->second));
}

int lint_presets(const std::string &dir) {
  namespace fs = std::filesystem;
  std::vector<fs::path> files;
  std::error_code ec;
  for (const auto &e : fs::directory_iterator(dir, ec))
    if (e.path().extension() == ".env") files.push_back(e.path());
  if (ec || files.empty()) {
    std::fprintf(stderr, "blueshift-settings: no preset files in %s\n", dir.c_str());
    return 2;
  }
  std::sort(files.begin(), files.end());
  int errors = 0, at_default = 0;
  for (const fs::path &f : files) {
    const st::Profile profile = preset_profile(f);
    for (const st::EnvFile::Entry &e : st::EnvFile::read(f.string()).entries()) {
      if (e.key == "XEN_MODEL_ENV" || e.key == "XEN_PRESET_EXPLICIT") continue;
      const std::string where = f.string() + ":" + std::to_string(e.line) + ": " + e.key;
      const st::Setting *s = st::catalog().find(e.key);
      if (!s) {
        std::printf("error   %s is not a setting of this build\n", where.c_str());
        ++errors;
        continue;
      }
      if (const auto finding = st::check_setting(*s, e.value, profile, std::filesystem::current_path().string());
          finding && finding->severity == st::Severity::error && finding->stage == st::Stage::value) {
        std::printf("error   %s %s: %s\n", where.c_str(), e.value.c_str(), finding->message.c_str());
        ++errors;
        continue;
      }
      if (e.value == st::catalog().default_of(*s)) {
        std::printf("default %s %s: the default (a decision: keep it named, or drop the line)\n", where.c_str(), e.value.c_str());
        ++at_default;
      }
    }
  }
  std::printf("%zu preset file(s): %d error(s), %d value(s) at their default\n", files.size(), errors, at_default);
  return errors ? 1 : 0;
}

int usage() {
  std::fprintf(stderr,
               "usage: blueshift-settings snapshot --write|--check [FILE]\n"
               "       blueshift-settings docs --write|--check [FILE]\n"
               "       blueshift-settings lint-presets [DIR]\n"
               "       blueshift-settings explain FILE [all]\n"
               "       blueshift-settings diff A B\n"
               "       blueshift-settings check FILE\n");
  return 2;
}

}  // namespace

int main(int argc, char **argv) {
  const std::vector<std::string> args(argv + 1, argv + argc);
  const std::string_view cmd = args.empty() ? std::string_view() : std::string_view(args[0]);
  if (cmd == "snapshot" && args.size() >= 2 && (args[1] == "--write" || args[1] == "--check")) {
    const std::string path = args.size() > 2 ? args[2] : std::string(kSnapshotFile);
    std::string old;
    if (args[1] == "--write" && read_file(path, old))
      if (const std::vector<std::string> changed = st::stored_default_changes(old); !changed.empty()) {
        for (const std::string &key : changed) std::fprintf(stderr, "%s has a new default, and the KV store's caches depend on it\n", key.c_str());
        std::fprintf(stderr, "raise kKvStoreVersion (include/xenithium/core/kv_store.hpp), build and write again: nothing written\n");
        return 1;
      }
    return write_or_check(args[1], path, st::snapshot_json(xenithium::model::arch_profiles()), "build/blueshift-settings snapshot --write");
  }
  if (cmd == "docs" && args.size() >= 2 && (args[1] == "--write" || args[1] == "--check"))
    return docs(args[1], args.size() > 2 ? args[2] : std::string(kDocsFile));
  if (cmd == "lint-presets" && args.size() <= 2) return lint_presets(args.size() == 2 ? args[1] : std::string(kPresetsDir));
  if (cmd == "explain" && (args.size() == 2 || (args.size() == 3 && args[2] == "all"))) return explain(args[1], args.size() == 3);
  if (cmd == "diff" && args.size() == 3) return diff(args[1], args[2]);
  if (cmd == "check" && args.size() == 2) return check(args[1]);
  return usage();
}
