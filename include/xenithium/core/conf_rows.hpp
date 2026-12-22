#pragma once
// Changed in 2026 by nxtlvltech for an unofficial Qwen4-35B-A3B / Arc Pro B70 port (not upstream; see NOTICE, CHANGES.md).
// Rows by the drafts' confidence (BatchConfig::conf_rows), the parts a host test can run on their own:
//   - the bins a draft's probability falls in: q (10 linear bins, the default) or logit(q) (16 bins over [-4, 9],
//     XEN_CONF_LOGIT_BINS=1: most drafts sit above q 0.9, where 10 linear bins have no resolution);
//   - the layout set of 9..16 streams on the 32-row budget (XEN_CONF_ROWS_WIDE=1): every stream drafts 3, the step
//     gives its rows to the drafts most likely accepted;
//   - the pick: among a layout set, the one of the most expected tokens per ms.
// The policy is the one of a host replay simulation on recorded traffic: the most expected tokens per ms over a fixed set of layouts.
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <numeric>
#include <vector>

namespace xenithium::core::conf {

inline constexpr int kQBins = 10, kLogitBins = 16, kBinsMax = 16;

// The default: p in [0, 1] into `bins` linear bins.
inline int bin_q(float p, int bins) { return std::clamp(static_cast<int>(p * static_cast<float>(bins)), 0, bins - 1); }

// logit(p) over [-4, 9] (p clamped to [1e-4, 1 - 1e-4]) into kLogitBins linear bins: the simulator's
// x = clamp((logit(clamp(q, 1e-4, 1 - 1e-4)) + 4) / 13, 0, 0.9999), bin = floor(x * 16). A NaN falls in bin 0.
inline int bin_logit(float p) {
  if (!(p == p)) return 0;
  constexpr float kEps = 1e-4f, kLo = -4.f, kSpan = 13.f;
  const float c = std::clamp(p, kEps, 1.f - kEps);
  const float x = std::clamp((std::log(c / (1.f - c)) - kLo) / kSpan, 0.f, 0.9999f);
  return std::clamp(static_cast<int>(x * static_cast<float>(kLogitBins)), 0, kLogitBins - 1);
}

// A draft's chance from its probability q under the drafter: sigmoid(bias[position] + slope * logit(q)), fitted online by
// one gradient step per verified draft. It starts at q. Unlike the bins it separates the drafts above q 0.9 from the
// first steps on, and a hit or miss at one q also moves the chances of the others.
template <int kPositions>
struct Fit {
  float bias[kPositions] = {};
  float slope = 1.f;
  static float logit(float q) {
    const float c = q > 1e-4f ? std::min(q, 1.f - 1e-4f) : 1e-4f;  // a NaN too
    return std::log(c / (1.f - c));
  }
  float chance(int j, float q) const { return 1.f / (1.f + std::exp(-(bias[j] + slope * logit(q)))); }
  void observe(int j, float q, bool hit) {
    const float miss = (hit ? 1.f : 0.f) - chance(j, q);
    bias[j] += 0.05f * miss;
    slope = std::clamp(slope + 0.005f * miss * logit(q), 0.1f, 2.f);
  }
};

// XEN_CONF_EXTRA_MS: the ms the wide layouts' second drafter pass adds to every layout's update (the pick only compares
// layouts of one stream count, so it moves the trade of rows for ms, not the order of the streams). Unset, empty or not
// a number in [0, 20]: `def`.
inline double parse_extra_ms(const char *s, double def) {
  if (s == nullptr || s[0] == '\0') return def;
  char *end = nullptr;
  const double v = std::strtod(s, &end);
  return end != s && *end == '\0' && v >= 0 && v <= 20 ? v : def;
}

inline int bin_of(float p, bool logit) { return logit ? bin_logit(p) : bin_q(p, kQBins); }
inline int bins_of(bool logit) { return logit ? kLogitBins : kQBins; }

// Whether the wide layouts take a step of n streams (XEN_CONF_ROWS_WIDE): the opt-in, the DFlash drafter alone (no MTP
// drafter at this count), 9-16 streams on a step budget of exactly 32 rows, today's depth for n streams (draft_depth) below
// the wide block's 3 drafts, and the user's depth cap and the model's segment limit allowing that block (4 rows).
inline constexpr int kWideFrom = 9, kWideTo = 16, kWideDrafts = 3, kWideBudget = 32;
inline bool wide_applies(bool on, bool dflash_alone, int n, int budget, int draft_depth, int depth_cap, int seg_rows_max) {
  return on && dflash_alone && n >= kWideFrom && n <= kWideTo && budget == kWideBudget && draft_depth < kWideDrafts && depth_cap >= kWideDrafts &&
         seg_rows_max >= kWideDrafts + 1 && 2 * n <= budget;
}

// The wide set at n streams on a step budget of `budget` rows: L{.b, .k, .b2} = k streams b rows, the rest b2 rows
// (rows = k b + (n - k) b2 <= budget, so every stream keeps at least b2 >= 1 rows, its anchor). In the order b2 ascending
// within b ascending, then k ascending; the simulator's first-best-wins tie rule reads the same order.
//   - today's layout n x 2 (one draft each) when it fits;
//   - (b, b2) in {(3, 1), (3, 2), (4, 1), (4, 2)}: k from kmax - 2 to kmax (kmax: the most streams the budget lets take b
//     rows, at most n), only k < n. The replay: 3 values of k lose at most 0.4 points against every k and every b in 1..4
//     (kmax alone loses up to 1.9 points at 9-10 streams); the plain n x 1 layout adds nothing.
// Empty where no layout fits (n * 2 > budget gives only the b2 = 1 layouts; n > budget gives none).
template <class L>
std::vector<L> wide_layouts(int n, int budget) {
  std::vector<L> out;
  if (n < 2 || n > budget) return out;
  if (2 * n <= budget) out.push_back(L{.b = 2, .k = n, .b2 = 2});
  for (const int b : {3, 4})
    for (const int b2 : {1, 2}) {
      const int room = budget - n * b2;
      if (room < 0) continue;
      const int kmax = std::min(n, room / (b - b2));
      for (int k = std::max(1, kmax - 2); k <= kmax; ++k)
        if (k < n) out.push_back(L{.b = b, .k = k, .b2 = b2});
    }
  std::stable_sort(out.begin(), out.end(), [](const L &x, const L &y) { return x.b != y.b ? x.b < y.b : x.b2 != y.b2 ? x.b2 < y.b2 : x.k < y.k; });
  return out;
}

// The pick over a layout set `set` (elements: .b .k .b2 .rows(n)) for n requests: for each layout the k requests whose
// expected tokens gain most from b rows over b2 take b (a stable order: equal gains keep the request order); among the
// layouts that `fits` (every request's capacity: fits(request, rows)) and `replays` (a recorded step graph:
// replays(rows per request)), the one of the most expected tokens per ms (`ms(layout)`; <= 0 skips the layout).
// value(request, rows) = the request's expected tokens at rows - 1 drafts. A layout wins over an earlier one only by a
// factor 1 + 1e-9. false: nothing qualifies, rr stays.
template <class Set, class Value, class Ms, class Fits, class Replays>
bool pick(const Set &set, int n, Value &&value, Ms &&ms, Fits &&fits, Replays &&replays, std::vector<int> &rr) {
  double best = -1;
  std::vector<int> best_rr, cand(static_cast<size_t>(n)), ord(static_cast<size_t>(n));
  for (const auto &L : set) {
    if (L.k < 0 || L.k > n || L.b2 < 1 || L.b < L.b2) continue;
    const double t_ms = ms(L);
    if (t_ms <= 0) continue;
    std::iota(ord.begin(), ord.end(), 0);
    std::stable_sort(ord.begin(), ord.end(), [&](int x, int y) { return value(x, L.b) - value(x, L.b2) > value(y, L.b) - value(y, L.b2); });
    double tok = 0;
    bool ok = true;
    for (int i = 0; i < n && ok; ++i) {
      const int k = ord[static_cast<size_t>(i)], r = i < L.k ? L.b : L.b2;
      cand[static_cast<size_t>(k)] = r;
      tok += value(k, r);
      ok = fits(k, r);
    }
    if (!ok || !replays(cand, L)) continue;
    if (tok / t_ms > best * (1 + 1e-9)) best = tok / t_ms, best_rr = cand;
  }
  if (best < 0) return false;
  rr = std::move(best_rr);
  return true;
}

}  // namespace xenithium::core::conf
