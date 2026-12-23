// Changed by khr0za.
// Xenithium · following a log file as it grows (the server's, a benchmark's, a ranking run's), and what a line of it
// says: shared by the launcher's screens and the web console, so both mark the same lines as errors and warnings.
#pragma once

#include <sys/stat.h>

#include <algorithm>
#include <cctype>
#include <deque>
#include <fstream>
#include <string>
#include <string_view>

namespace xenithium::launch {

// The last lines of a file, read as it grows. A file that shrank is a new run: it is read again from its start.
struct LogTail {
  // Lines kept in memory; the file holds the rest.
  static constexpr size_t kKeptLines = 5000;
  // The most one poll reads, so a huge log does not stall its reader.
  static constexpr std::streamoff kMaxReadBytes = 4 << 20;

  std::string path;
  std::streamoff off = 0;
  std::string partial;
  std::deque<std::string> lines;
  size_t total = 0;  // lines ever read (for change detection)

  void reset(const std::string &p) {
    path = p;
    off = 0;
    partial.clear();
    lines.clear();
    ++total;
  }
  void poll() {
    if (path.empty()) return;
    struct stat st{};
    if (stat(path.c_str(), &st) != 0) return;
    if (st.st_size < off) {  // truncated: a new run
      off = 0;
      partial.clear();
      lines.clear();
    }
    if (st.st_size == off) return;
    std::ifstream f(path, std::ios::binary);
    f.seekg(off);
    std::string chunk(static_cast<size_t>(std::min<std::streamoff>(st.st_size - off, kMaxReadBytes)), '\0');
    f.read(chunk.data(), static_cast<std::streamsize>(chunk.size()));
    chunk.resize(static_cast<size_t>(f.gcount()));
    off += static_cast<std::streamoff>(chunk.size());
    partial += chunk;
    size_t p;
    while ((p = partial.find('\n')) != std::string::npos) {
      std::string l = partial.substr(0, p);
      if (!l.empty() && l.back() == '\r') l.pop_back();
      // A progress line redrawn with '\r': keep its last state.
      const size_t cr = l.rfind('\r');
      if (cr != std::string::npos) l = l.substr(cr + 1);
      lines.push_back(std::move(l));
      partial.erase(0, p + 1);
      ++total;
    }
    while (lines.size() > kKeptLines) lines.pop_front();
  }
};

// What a log line says, by its words: an error, a warning, the server ready, another server line, or plain output.
enum class LogTone { error, warning, ready, server, plain };

inline LogTone tone_of(std::string_view line) {
  std::string s(line);
  std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
  const auto has = [&s](std::string_view w) { return s.find(w) != std::string::npos; };
  if (has("error") || has("fail") || has("abort") || has("terminate") || has("refus") || has("unknown option") || has("needs a value") ||
      has("out of memory"))
    return LogTone::error;
  if (s.rfind("launcher: the server", 0) == 0 || has("server: crashed")) return LogTone::error;
  if (has("\xE2\x9C\x97")) return LogTone::error;  // a failed check (blueshift-bench marks wrong answers with it)
  if (has("warn") || s.rfind("start-server:", 0) == 0) return LogTone::warning;
  if (has("server: serving") || has("server: stub engine")) return LogTone::ready;
  if (s.rfind("server:", 0) == 0) return LogTone::server;
  return LogTone::plain;
}

}  // namespace xenithium::launch
