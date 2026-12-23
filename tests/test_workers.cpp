// Gate for the host worker threads (xenithium/util/workers.hpp): every item of [0, n) runs exactly once whatever the
// thread count and grain, ranges respect the grain, several callers share one set, a throwing range is rethrown to
// its caller after the others ran, and the set stays usable after it.
#include <algorithm>
#include <atomic>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "xenithium/util/workers.hpp"

namespace {
namespace u = xenithium::util;

int g_checks = 0, g_failures = 0;
#define CHECK(cond, ...)                                  \
  do {                                                    \
    ++g_checks;                                           \
    if (!(cond)) {                                        \
      ++g_failures;                                       \
      std::printf("[FAIL] %s:%d ", __FILE__, __LINE__);   \
      std::printf(__VA_ARGS__);                           \
      std::printf("\n");                                  \
    }                                                     \
  } while (0)

void coverage_cases() {
  for (const int threads : {1, 2, 8}) {
    u::Workers w(threads);
    CHECK(w.threads() == threads, "threads(): %d for %d", w.threads(), threads);
    for (const int64_t n : {int64_t{0}, int64_t{1}, int64_t{7}, int64_t{100}, int64_t{100003}})
      for (const int64_t grain : {int64_t{1}, int64_t{16}, int64_t{1000}}) {
        std::vector<std::atomic<int>> hits(static_cast<size_t>(n));
        std::atomic<int64_t> short_ranges{0}, ranges{0};
        w.for_ranges(n, grain, [&](int64_t b, int64_t e) {
          ranges.fetch_add(1);
          if (e - b < grain && e != n) short_ranges.fetch_add(1);  // only the last range may be shorter than the grain
          for (int64_t i = b; i < e; ++i) hits[static_cast<size_t>(i)].fetch_add(1);
        });
        const bool once = std::all_of(hits.begin(), hits.end(), [](const std::atomic<int> &h) { return h.load() == 1; });
        CHECK(once, "%d threads, n %lld, grain %lld: an item ran other than once", threads, static_cast<long long>(n), static_cast<long long>(grain));
        CHECK(short_ranges.load() == 0, "%d threads, n %lld, grain %lld: %lld ranges under the grain", threads, static_cast<long long>(n),
              static_cast<long long>(grain), static_cast<long long>(short_ranges.load()));
        CHECK(n > 0 || ranges.load() == 0, "%d threads: an empty call ran a range", threads);
      }
  }
}

// Callers on several threads at once share one set; each gets its own items back.
void shared_cases() {
  u::Workers w(4);
  constexpr int kCallers = 4, kCalls = 200;
  constexpr int64_t kItems = 5000;
  std::vector<int64_t> sums(kCallers, 0);
  {
    std::vector<std::jthread> callers;
    for (int c = 0; c < kCallers; ++c)
      callers.emplace_back([&, c] {
        for (int k = 0; k < kCalls; ++k) {
          std::atomic<int64_t> s{0};
          w.for_ranges(kItems, 64, [&](int64_t b, int64_t e) {
            int64_t part = 0;
            for (int64_t i = b; i < e; ++i) part += i;
            s.fetch_add(part);
          });
          sums[static_cast<size_t>(c)] += s.load();
        }
      });
  }
  const int64_t want = kCalls * (kItems * (kItems - 1) / 2);
  for (int c = 0; c < kCallers; ++c) CHECK(sums[static_cast<size_t>(c)] == want, "caller %d: sum %lld, want %lld", c, static_cast<long long>(sums[static_cast<size_t>(c)]), static_cast<long long>(want));
}

void exception_cases() {
  u::Workers w(4);
  std::atomic<int64_t> ran{0}, thrown_items{0};
  bool thrown = false;
  try {
    w.for_ranges(1000, 10, [&](int64_t b, int64_t e) {
      if (b <= 500 && 500 < e) {
        thrown_items.store(e - b);
        throw std::runtime_error("item 500");
      }
      ran.fetch_add(e - b);
    });
  } catch (const std::runtime_error &e) {
    thrown = std::string(e.what()) == "item 500";
  }
  CHECK(thrown, "the range's exception reached the caller");
  CHECK(ran.load() + thrown_items.load() == 1000, "the other ranges ran: %lld items of %lld", static_cast<long long>(ran.load()),
        static_cast<long long>(1000 - thrown_items.load()));
  std::atomic<int64_t> after{0};
  w.for_ranges(1000, 10, [&](int64_t b, int64_t e) { after.fetch_add(e - b); });
  CHECK(after.load() == 1000, "usable after a throw: %lld items of 1000", static_cast<long long>(after.load()));
}

// Starting and stopping a set with idle threads returns (no thread left waiting).
void lifetime_cases() {
  for (int i = 0; i < 50; ++i) {
    u::Workers w(1 + i % 8);
    if (i % 2) w.for_ranges(100, 1, [](int64_t, int64_t) {});
  }
  CHECK(u::media_workers().threads() >= 1 && u::media_workers().threads() <= static_cast<int>(u::kMediaThreadsMax), "media_workers: %d threads",
        u::media_workers().threads());
}

}  // namespace

int main() {
  coverage_cases();
  shared_cases();
  exception_cases();
  lifetime_cases();
  std::printf("%s: %d checks, %d failures\n", g_failures ? "FAIL" : "PASS", g_checks, g_failures);
  return g_failures ? 1 : 0;
}
