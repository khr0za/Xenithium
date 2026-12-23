// Xenithium · settings files without a shell (env_file.hpp). The launcher's reader, moved: its tests in
// tests/test_launch.cpp hold for it unchanged.
#include "xenithium/settings/env_file.hpp"

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <stdexcept>

#include "xenithium/util/env.hpp"

namespace xenithium::settings {

namespace {

std::string trim(std::string_view s) {
  size_t a = 0, b = s.size();
  while (a < b && std::isspace(static_cast<unsigned char>(s[a]))) ++a;
  while (b > a && std::isspace(static_cast<unsigned char>(s[b - 1]))) --b;
  return std::string(s.substr(a, b - a));
}

// KEY of a `KEY=...` or `export KEY=...` line ("" for any other line); value_at = where the value starts.
std::string line_key(std::string_view line, size_t *value_at = nullptr) {
  size_t off = 0;
  while (off < line.size() && std::isspace(static_cast<unsigned char>(line[off]))) ++off;
  if (line.substr(off).starts_with("export ")) off += 7;
  size_t e = off;
  while (e < line.size() && (std::isalnum(static_cast<unsigned char>(line[e])) || line[e] == '_')) ++e;
  if (e == off || e >= line.size() || line[e] != '=') return "";
  if (value_at) *value_at = e + 1;
  return std::string(line.substr(off, e - off));
}

}  // namespace

std::string expand_home(std::string_view s) {
  const std::string home(util::env_text("HOME").value_or(""));
  std::string out(s);
  if (out == "~" || out.starts_with("~/")) out = home + out.substr(1);
  for (const std::string_view pat : {"${HOME}", "$HOME"})
    for (size_t p = out.find(pat); p != std::string::npos; p = out.find(pat, p + home.size())) out.replace(p, pat.size(), home);
  return out;
}

std::string env_quote(std::string_view v) {
  const bool plain = std::ranges::all_of(v, [](char c) { return std::isalnum(static_cast<unsigned char>(c)) || std::strchr("_./:@%+,=-", c); });
  if (plain) return std::string(v);
  std::string out = "'";
  for (const char c : v) out += c == '\'' ? std::string("'\\''") : std::string(1, c);
  return out + "'";
}

std::string env_unquote(std::string_view raw) {
  std::string t = trim(raw);
  if (!t.empty() && t[0] != '\'' && t[0] != '"')  // a trailing comment after whitespace (bash: KEY=v # note)
    if (const size_t c = t.find(" #"); c != std::string::npos) t = trim(t.substr(0, c));
  if (t.size() >= 2 && t.front() == '\'' && t.back() == '\'') {  // single quotes: as written
    std::string out = t.substr(1, t.size() - 2);
    for (size_t p = out.find("'\\''"); p != std::string::npos; p = out.find("'\\''", p + 1)) out.replace(p, 4, "'");
    return out;
  }
  if (t.size() >= 2 && t.front() == '"' && t.back() == '"') return expand_home(t.substr(1, t.size() - 2));
  return expand_home(t);
}

EnvFile EnvFile::parse(std::string_view text) {
  EnvFile f;
  std::istringstream in{std::string(text)};
  for (std::string line; std::getline(in, line);) f.lines_.push_back(line);
  return f;
}

EnvFile EnvFile::read(const std::string &path, bool *ok) {
  std::ifstream in(path, std::ios::binary);
  if (ok) *ok = static_cast<bool>(in);
  std::stringstream ss;
  ss << in.rdbuf();
  return parse(ss.str());
}

std::vector<EnvFile::Entry> EnvFile::entries() const {
  std::vector<Entry> out;
  for (size_t i = 0; i < lines_.size(); ++i) {
    size_t at = 0;
    if (std::string k = line_key(lines_[i], &at); !k.empty())
      out.push_back({.key = std::move(k), .value = env_unquote(std::string_view(lines_[i]).substr(at)), .line = static_cast<int>(i + 1)});
  }
  return out;
}

EnvValues EnvFile::values() const {
  EnvValues v;
  for (Entry &e : entries()) v[e.key] = std::move(e.value);
  return v;
}

bool EnvFile::has(std::string_view key) const {
  return std::ranges::any_of(lines_, [&](const std::string &l) { return line_key(l) == key; });
}

std::string env_line(std::string_view key, std::string_view value) {
  if (value.find_first_of(std::string_view("\n\r\0", 3)) != std::string_view::npos)
    throw std::invalid_argument(std::string(key) + " has a line break or a NUL in its value; a settings file takes one line per setting: remove it");
  return std::string(key) + "=" + env_quote(value);
}

void EnvFile::set(const std::string &key, const std::string &value) {
  const std::string line = env_line(key, value);
  for (std::string &l : lines_)
    if (line_key(l) == key) {
      l = line;
      return;
    }
  lines_.push_back(line);
}

void EnvFile::erase(std::string_view key) {
  std::erase_if(lines_, [&](const std::string &l) { return line_key(l) == key; });
}

std::string EnvFile::text() const {
  std::string out;
  for (const std::string &l : lines_) out += l + "\n";
  return out;
}

}  // namespace xenithium::settings
