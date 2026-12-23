// Xenithium · the experts folder outside the checkout (state_dir.hpp).
#include "xenithium/settings/state_dir.hpp"

#include <filesystem>
#include <system_error>

namespace xenithium::settings {

namespace {

namespace fs = std::filesystem;

// The XDG base directory spec's state folder ("data that should persist between application restarts") and its
// default under the home folder; the server's own folder in it.
constexpr std::string_view kStateHomeKey = "XDG_STATE_HOME";
constexpr std::string_view kHomeKey = "HOME";
constexpr std::string_view kDefaultStateHome = ".local/state";
constexpr std::string_view kAppFolder = "xenithium";
constexpr std::string_view kExpertsFolder = "experts";
constexpr std::string_view kLegacyExpertsFolder = ".cache/experts";
constexpr std::string_view kRankingFileName = "hot-rank.xrc";

// The last value of `key` (the environment lists a key once; a later duplicate would win in a shell).
std::string_view value_of(std::span<const std::pair<std::string, std::string>> environment, std::string_view key) {
  std::string_view v;
  for (const auto &[k, x] : environment)
    if (k == key) v = x;
  return v;
}

}  // namespace

std::string experts_root(std::span<const std::pair<std::string, std::string>> environment, std::string_view root) {
  // a relative XDG_STATE_HOME is invalid by the spec and ignored, as an empty one
  if (const std::string_view state = value_of(environment, kStateHomeKey); state.starts_with('/'))
    return (fs::path(state) / kAppFolder / kExpertsFolder).string();
  if (const std::string_view home = value_of(environment, kHomeKey); !home.empty())
    return (fs::path(home) / kDefaultStateHome / kAppFolder / kExpertsFolder).string();
  return legacy_experts_root(root);
}

std::string legacy_experts_root(std::string_view root) { return (fs::path(root) / kLegacyExpertsFolder).string(); }

std::string ranking_file(std::string_view experts, std::string_view model_dir) {
  std::string_view model = model_dir;
  while (model.size() > 1 && model.ends_with('/')) model.remove_suffix(1);
  return (fs::path(experts) / fs::path(model).filename() / kRankingFileName).string();
}

std::optional<std::string> import_ranking(const RankingImport &c) {
  const fs::path to(c.to);
  const fs::path part(c.to + ".part");
  std::error_code ec;
  if (to.has_parent_path()) fs::create_directories(to.parent_path(), ec);
  if (!ec) fs::copy_file(c.from, part, fs::copy_options::overwrite_existing, ec);
  if (!ec) fs::rename(part, to, ec);
  if (!ec) return std::nullopt;
  std::error_code ignored;
  fs::remove(part, ignored);
  return "cannot copy " + c.from + " to " + c.to + ": " + ec.message();
}

}  // namespace xenithium::settings
