// Xenithium · a settings file: `KEY=value` lines as bash would source them (quotes, `export`, a trailing comment, `~` and
// $HOME expanded), read without a shell; a rewrite keeps every other line (comments, unknown keys) as written.
// server.env, models/<id>.env, models/<id>.tp<N>.env and models/presets/ hold nothing else.
#pragma once

#include <map>
#include <string>
#include <string_view>
#include <vector>

namespace xenithium::settings {

// A file's last value of each key (the launcher's settings::Values-compatible map).
using EnvValues = std::map<std::string, std::string>;

class EnvFile {
 public:
  struct Entry {
    std::string key, value;  // the value unquoted, ~ / $HOME expanded
    int line = 0;  // 1-based
  };

  [[nodiscard]] static EnvFile parse(std::string_view text);
  // An unreadable file reads as an empty one (`ok`, when given, says which it was).
  [[nodiscard]] static EnvFile read(const std::string &path, bool *ok = nullptr);

  [[nodiscard]] std::vector<Entry> entries() const;  // in file order; a key set twice: both (the later wins)
  [[nodiscard]] EnvValues values() const;
  [[nodiscard]] bool has(std::string_view key) const;
  // In place, else appended. Throws std::invalid_argument for a value that would break its line (env_line).
  void set(const std::string &key, const std::string &value);
  void erase(std::string_view key);
  [[nodiscard]] std::string text() const;

 private:
  std::vector<std::string> lines_;
};

// The value text a file stores (single-quoted when it is not plain) and the value a line holds.
[[nodiscard]] std::string env_quote(std::string_view v);
// `KEY=value` as a file stores it, without its line break. Every writer of a settings file goes through it: a value
// with a line break (the reader would take what follows for a setting of its own) or a NUL throws
// std::invalid_argument naming the key. The console refuses every control character where a value comes in.
[[nodiscard]] std::string env_line(std::string_view key, std::string_view value);
[[nodiscard]] std::string env_unquote(std::string_view raw);
// "~/x", "$HOME/x", "${HOME}/x" -> the home folder's path.
[[nodiscard]] std::string expand_home(std::string_view s);

}  // namespace xenithium::settings
