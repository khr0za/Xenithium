// Xenithium · setting values a browser may not choose. The console reads files and starts programs as the account it
// runs as; some settings name a file whose text reaches a client, a program the server starts, or a file or folder the
// server reads or writes. From a browser they are held to the places a model, its parts or the video decoder normally
// live; a value set by hand in a settings file stays as written.
#pragma once

#include <optional>
#include <string>
#include <string_view>

namespace xenithium::launch::web {

// Where the files a browser may name live.
struct BrowserScope {
  std::string root{};  // the repository: a relative path is taken from here, as the server's start script does
  std::string model_dir{};  // the model the settings are for
  std::string models_dir{};  // every model the console lists
  std::string keys_file{};  // the console's own API keys file (models/console/keys.json)
};

// Why `key` may not be `value` when it comes from a browser; nullopt = it may.
//  - XEN_CHAT_TEMPLATE: a file's text becomes the prompt and a template error quotes it, so a path must lie in the
//    model's folder or the models folder (symlinks and `..` resolved first).
//  - XEN_VISION_FFMPEG: the server starts it; empty, the default name, or a program the install places hold.
//  - every other path setting (the model, an adapter, a drafter, a table, the hot-expert ranking the server writes,
//    the API keys file): empty, a word the setting takes ("auto", "self"), the console's own keys file, or a path
//    in the model's folder, the models folder, the experts folder (settings::experts_root) or the repository's .cache/
//    (symlinks and `..` resolved first).
[[nodiscard]] std::optional<std::string> browser_value_refusal(std::string_view key, std::string_view value, const BrowserScope &scope);

}  // namespace xenithium::launch::web
