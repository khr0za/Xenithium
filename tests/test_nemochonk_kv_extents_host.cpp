// Changed by khr0za.
// arch nemochonk's KvExtents: whatever the slots reserve, trim and release, each one's rows keep their contents through the
// moves, no two ranges overlap, and a reservation fails only when the pool is short.
#include <cstdio>
#include <random>
#include <vector>

#include "xenithium/arch/nemochonk/kv_extents.hpp"

using xenithium::arch::nemochonk::KvExtents;

int main() {
  constexpr int kSlots = 6, kPages = 97;
  std::mt19937 rng(7);
  KvExtents kv(kSlots, kPages);
  std::vector<int> pool(kPages, -1);          // the page's owner x 1000 + its index in the range
  std::vector<int> n(kSlots, 0);              // what each slot holds
  int fails = 0, moves = 0, refused = 0;
  const auto check = [&](bool ok, const char *what) {
    if (!ok && fails++ < 10) std::printf("[FAIL] %s\n", what);
  };
  for (int round = 0; round < 200000; ++round) {
    const int s = static_cast<int>(rng() % kSlots);
    switch (rng() % 8) {
      case 0: kv.trim(s, 0), n[s] = 0; break;
      case 1: {
        const int to = static_cast<int>(rng() % (n[s] + 1));
        kv.trim(s, to), n[s] = to;
        break;
      }
      default: {
        const int want = n[s] + 1 + static_cast<int>(rng() % (rng() % 4 ? 3 : 60));
        int held = 0;
        for (const int x : n) held += x;
        const auto m = kv.reserve(s, want);
        check(m.has_value() == (held - n[s] + want <= kPages), "a reservation fails exactly when the pool is short");
        if (!m) {
          ++refused;
          break;
        }
        for (const KvExtents::Move &v : *m) {
          const std::vector<int> part(pool.begin() + v.from, pool.begin() + v.from + v.pages);
          std::copy(part.begin(), part.end(), pool.begin() + v.to);
          ++moves;
        }
        for (int i = n[s]; i < want; ++i) pool[static_cast<size_t>(kv.base(s) + i)] = s * 1000 + i;
        n[s] = want;
      }
    }
    std::vector<int> owner(kPages, -1);
    for (int t = 0; t < kSlots; ++t) {
      check(kv.held(t) == n[t], "the held pages");
      for (int i = 0; i < n[t]; ++i) {
        const int64_t at = kv.base(t) + i;
        if (at < 0 || at >= kPages) {
          check(false, "a range inside the pool");
          continue;
        }
        check(owner[static_cast<size_t>(at)] < 0, "no two ranges overlap");
        owner[static_cast<size_t>(at)] = t;
        check(pool[static_cast<size_t>(at)] == t * 1000 + i, "a row keeps its contents");
      }
    }
  }
  check(moves > 1000 && refused > 1000, "the rounds reach moves and refusals");
  std::printf("%s: %d moves, %d refusals\n", fails ? "FAIL" : "PASS", moves, refused);
  return fails != 0;
}
