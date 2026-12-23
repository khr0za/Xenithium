// Host-only gate for util/failure_backoff: the free wrong tokens, the wait growing a second per try up to its cap,
// the wait ending with time, a right token starting a client over, the memory, the cap on clients, and the seconds a
// client is told. Time is stepped by hand.
#include <chrono>
#include <cstdio>
#include <string>

#include "xenithium/util/failure_backoff.hpp"

using namespace xenithium::util;
using namespace std::chrono_literals;

namespace {
int g_failures = 0;
void expect(bool ok, const std::string &what) {
  std::printf("[%s] %s\n", ok ? "PASS" : "FAIL", what.c_str());
  if (!ok) ++g_failures;
}

using Clock = FailureBackoff::Clock;

void fail_times(FailureBackoff &b, const std::string &client, int n, Clock::time_point at) {
  for (int i = 0; i < n; ++i) b.note_failure(client, at);
}
}  // namespace

int main() {
  const Clock::time_point t0{};
  {
    FailureBackoff b;  // 5 free, then 1 s more per try up to 30 s
    fail_times(b, "a", 4, t0);
    expect(!b.wait_left("a", t0), "four wrong tokens: no wait");
    b.note_failure("a", t0);
    expect(b.wait_left("a", t0) == Clock::duration(1s), "the fifth wrong token: 1 s");
    expect(!b.wait_left("a", t0 + 1s), "the wait ends with time");
    b.note_failure("a", t0 + 1s);
    expect(b.wait_left("a", t0 + 1s) == Clock::duration(2s), "the sixth: 2 s from the last failure");
    fail_times(b, "a", 100, t0 + 2s);
    expect(b.wait_left("a", t0 + 2s) == Clock::duration(30s), "a hundred more: capped at 30 s");
    expect(!b.wait_left("b", t0 + 2s), "another client does not wait");
    b.forget("a");
    expect(!b.wait_left("a", t0 + 2s) && b.clients() == 0, "a right token starts the client over");
  }
  {
    FailureBackoff b({.free_attempts = 1, .max_wait = 5s, .memory = 60s, .max_clients = 3});
    b.note_failure("a", t0);
    b.note_failure("b", t0 + 1s);
    b.note_failure("c", t0 + 2s);
    b.note_failure("d", t0 + 3s);
    expect(b.clients() == 3 && !b.wait_left("a", t0 + 3s) && b.wait_left("d", t0 + 3s),
           "past max_clients the client with the oldest failure is forgotten");
    b.expire(t0 + 61s);
    expect(b.clients() == 2, "expire forgets clients whose last failure is memory old (b), keeps the rest");
    b.expire(t0 + 63s);
    expect(b.clients() == 0, "and the rest once they are as old");
  }
  expect(wait_seconds(1500ms) == 2, "1.5 s left is told as 2 s");
  expect(wait_seconds(3s) == 4, "3 s left exactly is told as 4 s (one past the whole seconds)");
  expect(wait_seconds(1ms) == 1, "1 ms left is told as 1 s");
  std::printf("%s\n", g_failures ? "FAILED" : "all passed");
  return g_failures ? 1 : 0;
}
