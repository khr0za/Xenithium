// Xenithium · setting values a browser may not choose (browser_values.hpp).
#include "browser_values.hpp"

#include <algorithm>
#include <filesystem>
#include <iterator>
#include <ranges>
#include <vector>

#include "settings.hpp"
#include "xenithium/settings/catalog.hpp"
#include "xenithium/settings/env_file.hpp"
#include "xenithium/util/video.hpp"

namespace xenithium::launch::web {

namespace {

namespace fs = std::filesystem;

constexpr std::string_view kChatTemplateKey = "XEN_CHAT_TEMPLATE";
constexpr std::string_view kFfmpegKey = "XEN_VISION_FFMPEG";

// `path` with ~ / $HOME expanded, taken from `root` when relative, symlinks and `..` resolved as far as it exists.
fs::path resolved(std::string_view path, const std::string &root) {
  fs::path p(xenithium::settings::expand_home(path));
  if (p.is_relative()) p = fs::path(root) / p;
  std::error_code ec;
  const fs::path r = fs::weakly_canonical(p, ec);
  return ec ? p.lexically_normal() : r;
}

bool inside(const fs::path &path, const fs::path &dir) {
  if (dir.empty()) return false;
  const auto [d, p] = std::ranges::mismatch(dir, path);
  return d == dir.end() && p != path.end();
}

std::optional<std::string> chat_template_refusal(std::string_view value, const BrowserScope &scope) {
  const xenithium::settings::Setting *s = xenithium::settings::catalog().find(kChatTemplateKey);
  if (value.empty() || (s && std::ranges::any_of(s->bounds.choices, [&](const xenithium::settings::Choice &c) { return c.value == value; }))) return std::nullopt;
  const fs::path file = resolved(value, scope.root);
  for (const std::string &dir : {scope.model_dir, scope.models_dir})
    if (!dir.empty() && inside(file, resolved(dir, scope.root))) return std::nullopt;
  return "a template file from the console must lie in the model's folder or the models folder (" + scope.models_dir +
         "): its text becomes the prompt. Copy it there, or set the path in the settings file by hand";
}

std::optional<std::string> ffmpeg_refusal(std::string_view value, const BrowserScope &scope) {
  if (value.empty() || value == xenithium::util::kDefaultFfmpeg) return std::nullopt;
  const fs::path program = resolved(value, scope.root);
  std::vector<std::string> known = ffmpeg_candidates();
  std::ranges::copy(xenithium::util::ffmpeg_install_paths(), std::back_inserter(known));
  if (std::ranges::any_of(known, [&](const std::string &k) { return resolved(k, scope.root) == program; })) return std::nullopt;
  return "the console starts only an ffmpeg found where the server looks for one (\"ffmpeg\", or a program the Video decoder list "
         "shows). Set another path in the settings file by hand";
}

// The repository's folder the server kept its own files in (the hot-expert rankings before they moved to the experts
// folder, settings::experts_root).
constexpr std::string_view kCacheDir = ".cache";

bool at_or_inside(const fs::path &path, const fs::path &dir) { return !dir.empty() && (path == dir || inside(path, dir)); }

std::optional<std::string> data_path_refusal(const xenithium::settings::Setting &s, std::string_view value, const BrowserScope &scope) {
  if (value.empty() || std::ranges::find(s.bounds.words, value) != s.bounds.words.end()) return std::nullopt;
  const fs::path path = resolved(value, scope.root);
  if (!scope.keys_file.empty()) {
    const fs::path keys = resolved(scope.keys_file, scope.root);
    if (path == keys) return std::nullopt;
    // The console's own folder holds its admin token: nothing else in it, whatever folder the models share it with.
    if (inside(path, keys.parent_path())) return "the console's own files are not settings values; leave it empty or name its keys file";
  }
  const std::string experts = default_experts_root(scope.root);
  for (const std::string &dir : {scope.model_dir, scope.models_dir, (fs::path(scope.root) / kCacheDir).string(), experts})
    if (!dir.empty() && at_or_inside(path, resolved(dir, scope.root))) return std::nullopt;
  const bool writes = s.path == xenithium::settings::PathRole::ranking;
  return std::string("the server ") + (writes ? "reads and writes" : "reads") + " this path as the console's account, so from the console it must lie in the " +
         "model's folder, the models folder (" + scope.models_dir + "), the experts folder (" + experts + ") or the project's " + std::string(kCacheDir) +
         "/. Move it there, or set the path in the settings file by hand";
}

}  // namespace

std::optional<std::string> browser_value_refusal(std::string_view key, std::string_view value, const BrowserScope &scope) {
  if (key == kChatTemplateKey) return chat_template_refusal(value, scope);
  if (key == kFfmpegKey) return ffmpeg_refusal(value, scope);
  if (const xenithium::settings::Setting *s = xenithium::settings::catalog().find(key); s && s->kind == xenithium::settings::Kind::path)
    return data_path_refusal(*s, value, scope);
  return std::nullopt;
}

}  // namespace xenithium::launch::web
