// Xenithium · the decode expert cache's policy: see model/expert_cache.hpp.
#include "xenithium/model/expert_cache.hpp"

#include <algorithm>
#include <format>
#include <stdexcept>

namespace xenithium::model {

namespace {

void check_shape(int layers, int experts, int slots, const ExpertCacheOptions &o) {
  if (layers < 1 || experts < 1 || slots < 0)
    throw std::invalid_argument(std::format("expert cache: {} layers x {} experts with {} slots; needs at least one layer and expert, no negative slots",
                                            layers, experts, slots));
  if (o.budget < 0 || o.decay < 0 || o.decay > 1 || o.hysteresis < 1 || o.margin < 0)
    throw std::invalid_argument(std::format("expert cache: budget {}, decay {}, hysteresis {}, margin {}; needs budget >= 0, decay in [0, 1], "
                                            "hysteresis >= 1, margin >= 0",
                                            o.budget, o.decay, o.hysteresis, o.margin));
}

void check_size(const char *what, size_t got, size_t want) {
  if (got != want) throw std::invalid_argument(std::format("expert cache: {} of {} entries; the cache has {} (layers x experts)", what, got, want));
}

}  // namespace

ExpertCache::ExpertCache(int layers, int experts, int slots, const ExpertCacheOptions &o) : o_(o) {
  check_shape(layers, experts, slots, o);
  const size_t n = static_cast<size_t>(layers) * static_cast<size_t>(experts);
  score_.assign(n, 0.0);
  slot_of_.assign(n, std::nullopt);
  held_.assign(static_cast<size_t>(slots), std::nullopt);
}

void ExpertCache::add_counts(const std::vector<double> &delta) {
  check_size("counts", delta.size(), score_.size());
  for (size_t i = 0; i < delta.size(); ++i) score_[i] += delta[i];
}

void ExpertCache::set_scores(const std::vector<double> &scores) {
  check_size("scores", scores.size(), score_.size());
  score_ = scores;
}

int ExpertCache::used() const { return static_cast<int>(std::ranges::count_if(held_, [](const std::optional<int> &k) { return k.has_value(); })); }

void ExpertCache::drop(int slot) {
  std::optional<int> &k = held_[static_cast<size_t>(slot)];
  if (k) slot_of_[static_cast<size_t>(*k)].reset();
  k.reset();
}

std::vector<ExpertCache::Move> ExpertCache::round(const std::vector<uint8_t> &eligible, std::optional<int> max_moves) {
  check_size("eligible", eligible.size(), score_.size());
  std::vector<Move> mv;
  const int S = slots(), budget = max_moves.value_or(o_.budget);
  const auto score_of = [&](int k) { return score_[static_cast<size_t>(k)]; };
  if (S > 0 && budget > 0) {
    // the newcomers: eligible, not cached, read at all; the best first (ties: lower index)
    std::vector<int> cand;
    for (size_t k = 0; k < score_.size(); ++k)
      if (eligible[k] && !slot_of_[k] && score_[k] > 0) cand.push_back(static_cast<int>(k));
    std::vector<int> empty, res;
    for (int s = 0; s < S; ++s) (held_[static_cast<size_t>(s)] ? res : empty).push_back(s);
    const size_t want = std::min<size_t>(cand.size(), static_cast<size_t>(budget));
    std::partial_sort(cand.begin(), cand.begin() + static_cast<std::ptrdiff_t>(want), cand.end(),
                      [&](int a, int b) { return score_of(a) != score_of(b) ? score_of(a) > score_of(b) : a < b; });
    size_t ci = 0;
    // empty slots first: no one leaves, no hysteresis
    for (size_t i = 0; i < empty.size() && ci < want; ++i, ++ci) mv.push_back({.slot = empty[i], .out = std::nullopt, .in = cand[ci], .gain = score_of(cand[ci])});
    // then the weakest residents (ties: higher index leaves first) against the strongest newcomers left
    const size_t left = want - ci;
    if (left > 0 && !res.empty()) {
      const size_t r = std::min(left, res.size());
      const auto held = [&](int s) { return *held_[static_cast<size_t>(s)]; };
      auto weaker = [&](int a, int b) { return score_of(held(a)) != score_of(held(b)) ? score_of(held(a)) < score_of(held(b)) : held(a) > held(b); };
      std::partial_sort(res.begin(), res.begin() + static_cast<std::ptrdiff_t>(r), res.end(), weaker);
      for (size_t i = 0; i < r && ci < want; ++i, ++ci) {
        const int s = res[i], out = held(s), in = cand[ci];
        if (score_of(in) <= score_of(out) * o_.hysteresis + o_.margin) break;
        mv.push_back({.slot = s, .out = out, .in = in, .gain = score_of(in) - score_of(out)});
      }
    }
    for (const Move &m : mv) {
      if (m.out) slot_of_[static_cast<size_t>(*m.out)].reset();
      slot_of_[static_cast<size_t>(m.in)] = m.slot;
      held_[static_cast<size_t>(m.slot)] = m.in;
    }
  }
  moves_ += static_cast<int64_t>(mv.size());
  for (double &x : score_) x *= o_.decay;
  ++rounds_;
  return mv;
}

}  // namespace xenithium::model
