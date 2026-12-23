// Xenithium · a wait that grows with the wrong tokens one client sends: the console's sign-in token, the server's
// admin token and API keys. The first `free_attempts` wrong ones cost nothing (a mistyped token); after that, each
// next try waits one second more than the last, up to `max_wait`, so a token cannot be guessed at line rate while a
// person who mistyped is back within seconds. While a client waits, its tries are refused without looking at the
// token: a right guess made during the wait tells nothing.
//
// A client is forgotten `memory` after its last wrong token, and at once on a right one. Past `max_clients` the one
// whose last failure is oldest is forgotten, so many addresses (an IPv6 range) cannot grow the table without bound.
//
// Not thread-safe: the console calls it under its access lock, the server from its one event-loop thread. Time is
// passed in, so tests step it. Header-only.
#pragma once

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <map>
#include <optional>
#include <string>

namespace xenithium::util {

struct BackoffLimits {
  int free_attempts = 5;
  std::chrono::seconds max_wait{30};
  std::chrono::seconds memory{std::chrono::minutes(10)};
  size_t max_clients = 4096;
};

class FailureBackoff {
 public:
  using Clock = std::chrono::steady_clock;

  explicit FailureBackoff(BackoffLimits limits = {}) : limits_(limits) {}

  // How long `client` must still wait before a token it sends is judged; nullopt = judge it now.
  [[nodiscard]] std::optional<Clock::duration> wait_left(const std::string& client, Clock::time_point now) const {
    const auto it = failures_.find(client);
    if (it == failures_.end() || it->second.count < limits_.free_attempts) return std::nullopt;
    const auto wait = std::min(limits_.max_wait, std::chrono::seconds(it->second.count - limits_.free_attempts + 1));
    const Clock::duration left = it->second.last + wait - now;
    if (left <= Clock::duration::zero()) return std::nullopt;
    return left;
  }

  // One more wrong token from `client`.
  void note_failure(const std::string& client, Clock::time_point now) {
    if (!failures_.contains(client) && failures_.size() >= limits_.max_clients)
      failures_.erase(std::ranges::min_element(failures_, {}, [](const auto& f) { return f.second.last; }));
    Failures& f = failures_[client];
    ++f.count;
    f.last = now;
  }

  // A right token: the client starts again with its free attempts.
  void forget(const std::string& client) { failures_.erase(client); }

  // Forgets the clients whose last wrong token is `memory` old.
  void expire(Clock::time_point now) {
    std::erase_if(failures_, [&](const auto& f) { return now - f.second.last >= limits_.memory; });
  }

  [[nodiscard]] size_t clients() const { return failures_.size(); }
  [[nodiscard]] const BackoffLimits& limits() const { return limits_; }

 private:
  struct Failures {
    int count = 0;
    Clock::time_point last{};
  };
  BackoffLimits limits_;
  std::map<std::string, Failures> failures_;
};

// The whole seconds a client is told to wait (Retry-After, an error's text): one past the whole seconds left, so a
// client that waits that long is past the wait however its clock rounds.
[[nodiscard]] inline long long wait_seconds(FailureBackoff::Clock::duration left) {
  return std::chrono::duration_cast<std::chrono::seconds>(left).count() + 1;
}

}  // namespace xenithium::util
