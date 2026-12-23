// Xenithium · where the server keeps what it learns across runs (the hot-expert rankings, one folder per model):
// outside any checkout, so a new tree or release starts with what the last one learned. The resolver, the server, the
// launcher and the console all take the folder from here.
#pragma once

#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>

namespace xenithium::settings {

// The experts folder: $XDG_STATE_HOME/xenithium/experts (an absolute XDG_STATE_HOME only, as the XDG base directory
// spec reads it), else $HOME/.local/state/xenithium/experts; with neither, the checkout's .cache/experts. Read from
// `environment` (the resolver's input, or process_environment()), so a test or a launcher can name another home.
[[nodiscard]] std::string experts_root(std::span<const std::pair<std::string, std::string>> environment, std::string_view root);

// Where the rankings lived before they moved out of the checkout: <root>/.cache/experts (git-ignored).
[[nodiscard]] std::string legacy_experts_root(std::string_view root);

// A model's ranking file under an experts folder: <experts>/<the checkpoint folder's name>/hot-rank.xrc.
[[nodiscard]] std::string ranking_file(std::string_view experts, std::string_view model_dir);

// A ranking to carry over from the checkout's old folder to the experts folder before the server reads it.
struct RankingImport {
  std::string from{}, to{};
};

// Copies `c.from` to `c.to`: folders created, written beside it and renamed, so no reader sees half a file. The
// error's text (naming both paths), nullopt when copied.
[[nodiscard]] std::optional<std::string> import_ranking(const RankingImport &c);

}  // namespace xenithium::settings
