// Xenithium · gate expert-cache: the decode expert cache's policy (model/expert_cache.hpp). Written for this engine. Host
// only: empty slots fill best-first without hysteresis, a resident leaves only past the hysteresis, the budget holds,
// ineligible experts never enter, the slot maps stay one-to-one, drop() empties a slot, the decay runs once a round, a
// bad shape or option is refused with its values.
#include <cmath>
#include <cstdio>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

#include "xenithium/model/expert_cache.hpp"

namespace {

int g_checks = 0, g_failures = 0;
#define CHECK(cond, ...)                                \
  do {                                                  \
    ++g_checks;                                         \
    if (!(cond)) {                                      \
      ++g_failures;                                     \
      std::printf("[FAIL] %s:%d: ", __FILE__, __LINE__); \
      std::printf(__VA_ARGS__);                         \
      std::printf("\n");                                \
    }                                                   \
  } while (0)

using xenithium::model::ExpertCache;
using xenithium::model::ExpertCacheOptions;

bool consistent(const ExpertCache &c, int n) {
  std::set<int> seen;
  for (int s = 0; s < c.slots(); ++s) {
    const auto k = c.resident(s);
    if (!k) continue;
    if (!seen.insert(*k).second || c.slot_of(*k) != s) return false;
  }
  int cached = 0;
  for (int k = 0; k < n; ++k) cached += c.slot_of(k) ? 1 : 0;
  return cached == static_cast<int>(seen.size());
}

std::string refusal(int layers, int experts, int slots, const ExpertCacheOptions &o) {
  try {
    ExpertCache c(layers, experts, slots, o);
  } catch (const std::invalid_argument &e) {
    return e.what();
  }
  return {};
}

}  // namespace

int main() {
  const int L = 2, E = 8, N = L * E;
  ExpertCacheOptions o;
  o.budget = 3;
  o.decay = 0.5;
  o.hysteresis = 1.5;
  o.margin = 1.0;
  ExpertCache c(L, E, 4, o);
  std::vector<uint8_t> elig(N, 1);
  elig[0] = 0;  // e.g. hot: never enters
  std::vector<double> d(N, 0.0);
  d[0] = 100, d[1] = 10, d[2] = 9, d[3] = 8, d[4] = 7, d[5] = 6;
  c.add_counts(d);
  auto mv = c.round(elig);
  CHECK(mv.size() == 3, "budget 3 caps the fill: %zu", mv.size());
  CHECK(!c.slot_of(0), "an ineligible expert never enters");
  CHECK(c.slot_of(1) && c.slot_of(2) && c.slot_of(3) && !c.slot_of(4), "the best three fill first");
  for (const auto &m : mv) CHECK(!m.out, "empty slots: nothing leaves");
  CHECK(consistent(c, N), "slot maps one-to-one");
  CHECK(std::fabs(c.score(1) - 5.0) < 1e-9, "decay once a round: %f", c.score(1));
  // the second round: one empty slot left, then a resident is beaten only past the hysteresis
  mv = c.round(elig);
  CHECK(mv.size() == 1 && mv[0].in == 4 && !mv[0].out, "the last empty slot takes the next best (%zu moves)", mv.size());
  CHECK(c.used() == 4, "full: %d", c.used());
  // scores now: 1: 2.5, 2: 2.25, 3: 2.0, 4: 1.75, 5: 1.5. A newcomer at 3.6 does not beat 1.75 x 1.5 + 1 = 3.625
  std::fill(d.begin(), d.end(), 0.0);
  d[6] = 3.6;
  c.add_counts(d);
  mv = c.round(elig);
  CHECK(mv.empty(), "inside the hysteresis: no move (%zu)", mv.size());
  // a strong newcomer replaces the weakest resident (expert 4)
  std::fill(d.begin(), d.end(), 0.0);
  d[7] = 50;
  c.add_counts(d);
  mv = c.round(elig);
  CHECK(mv.size() == 1 && mv[0].in == 7 && mv[0].out == 4, "the weakest resident leaves for a strong newcomer");
  CHECK(!c.slot_of(4) && c.slot_of(7), "maps follow the move");
  CHECK(consistent(c, N), "slot maps one-to-one after a replacement");
  // ineligible newcomers stay out even when strong
  std::fill(d.begin(), d.end(), 0.0);
  d[8] = 1000;
  c.add_counts(d);
  std::vector<uint8_t> no8 = elig;
  no8[8] = 0;
  mv = c.round(no8);
  CHECK(!c.slot_of(8), "an ineligible strong expert stays out");
  // drop empties a slot, the next round refills it without hysteresis
  const int s7 = c.slot_of(7).value_or(-1);
  c.drop(s7);
  CHECK(!c.slot_of(7) && !c.resident(s7), "drop empties the slot");
  mv = c.round(elig);
  bool filled = false;
  for (const auto &m : mv) filled |= m.slot == s7 && !m.out;
  CHECK(filled, "a dropped slot refills");
  CHECK(consistent(c, N), "slot maps one-to-one after drop + refill");
  // zero slots: nothing ever moves
  ExpertCache z(L, E, 0, o);
  z.add_counts(std::vector<double>(N, 1.0));
  CHECK(z.round(elig).empty(), "no slots, no moves");
  // refusals name the failing values
  ExpertCacheOptions bad = o;
  bad.hysteresis = 0.5;
  const std::string why = refusal(L, E, 4, bad);
  CHECK(why.find("hysteresis 0.5") != std::string::npos, "a bad option names its value (%s)", why.c_str());
  const std::string shape = refusal(0, E, 4, o);
  CHECK(shape.find("0 layers x 8 experts with 4 slots") != std::string::npos, "a bad shape names it (%s)", shape.c_str());
  std::printf("%s: %d checks, %d failures\n", g_failures ? "FAIL" : "PASS", g_checks, g_failures);
  return g_failures ? 1 : 0;
}
