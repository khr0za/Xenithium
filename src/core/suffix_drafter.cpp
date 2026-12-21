#include "xenithium/core/suffix_drafter.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

namespace xenithium::core {

namespace {

size_t round_pow2(size_t v) {
  size_t p = 64;
  while (p < v && p < (size_t{1} << 20)) p <<= 1;
  return p;
}

inline uint64_t mix64(uint64_t h, int32_t tok) {
  h ^= static_cast<uint64_t>(static_cast<uint32_t>(tok)) + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2);
  return h * 0xbf58476d1ce4e5b9ull;
}

}  // namespace

void SuffixDrafter::Table::init(size_t buckets) {
  const size_t n = round_pow2(buckets);
  mask = n - 1;
  slots.assign(n * kWays, -1);
  head.assign(n, 0);
}

void SuffixDrafter::Table::clear() {
  std::fill(slots.begin(), slots.end(), -1);
  std::fill(head.begin(), head.end(), 0);
}

void SuffixDrafter::Table::insert(uint64_t hash, int32_t next_pos) {
  const size_t b = static_cast<size_t>(hash & mask);
  uint8_t &w = head[b];
  slots[b * kWays + w] = next_pos;
  w = static_cast<uint8_t>((w + 1) & (kWays - 1));
}

SuffixDrafter::SuffixDrafter(int min_order, size_t buckets)
    : short_n_(std::clamp(min_order, 2, kShortOrder)), buckets_(round_pow2(buckets)) {
  tab_short_.init(buckets_);
  tab_long_.init(buckets_);
}

void SuffixDrafter::reset() {
  hist_.clear();
  tab_short_.clear();
  tab_long_.clear();
  cursor_next_ = -1;
  cursor_len_ = 0;
  rate_ = 0.88f;
  obs_ = 0;
}

void SuffixDrafter::reserve(size_t tokens) { hist_.reserve(tokens); }

uint64_t SuffixDrafter::hash_ngram(const int32_t *p, int n) {
  uint64_t h = 0x517cc1b727220a95ull ^ static_cast<uint64_t>(n);
  for (int i = 0; i < n; ++i) h = mix64(h, p[i]);
  return h ^ (h >> 31);
}

void SuffixDrafter::index_at(size_t next_pos) {
  // Index n-grams ending at next_pos - 1, whose known continuation begins at next_pos.
  if (next_pos >= static_cast<size_t>(short_n_)) {
    const uint64_t h = hash_ngram(hist_.data() + next_pos - static_cast<size_t>(short_n_), short_n_);
    tab_short_.insert(h, static_cast<int32_t>(next_pos));
  }
  if (next_pos >= static_cast<size_t>(kLongOrder)) {
    const uint64_t h = hash_ngram(hist_.data() + next_pos - static_cast<size_t>(kLongOrder), kLongOrder);
    tab_long_.insert(h, static_cast<int32_t>(next_pos));
  }
}

void SuffixDrafter::push(int32_t token) {
  const size_t pos = hist_.size();
  // O(1) sticky cursor maintenance: if the new token matches the predicted continuation,
  // advance the cursor without probing the tables.
  if (cursor_next_ >= 0 && static_cast<size_t>(cursor_next_) < pos && hist_[static_cast<size_t>(cursor_next_)] == token) {
    ++cursor_next_;
    cursor_len_ = std::min(kMaxMatch, cursor_len_ + 1);
  } else {
    cursor_next_ = -1;
    cursor_len_ = 0;
  }
  hist_.push_back(token);
  // Once token `pos` is present, the n-grams ending at `pos - 1` have a known continuation at `pos`.
  if (pos >= static_cast<size_t>(short_n_)) index_at(pos);
}

void SuffixDrafter::push(const int32_t *tokens, size_t n) {
  if (!tokens || n == 0) return;
  hist_.reserve(hist_.size() + n);
  for (size_t i = 0; i < n; ++i) push(tokens[i]);
}

SuffixDrafter::Match SuffixDrafter::find_best_suffix(const int32_t *tail_ptr, size_t tail_len, size_t virtual_len,
                                                     int min_match) const {
  Match best;
  const size_t L = hist_.size();
  const int req = std::max(short_n_, min_match);
  if (L <= static_cast<size_t>(short_n_) || tail_len < static_cast<size_t>(req)) return best;

  auto score_bucket = [&](const Table &tab, int order) {
    if (tail_len < static_cast<size_t>(order)) return;
    const uint64_t h = hash_ngram(tail_ptr + tail_len - static_cast<size_t>(order), order);
    const int32_t *ways = tab.bucket(h);
    for (int w = 0; w < kWays; ++w) {
      const int32_t cand = ways[w];
      if (cand < order || static_cast<size_t>(cand) >= L) continue;
      // Do not match a position at or past the virtual query end.
      if (static_cast<size_t>(cand) >= virtual_len) continue;
      const int limit = static_cast<int>(std::min<size_t>({static_cast<size_t>(kMaxMatch), static_cast<size_t>(cand), tail_len}));
      if (limit < req || limit < best.match_len) continue;
      // Fast reject on the last token before extending backwards.
      if (hist_[static_cast<size_t>(cand - 1)] != tail_ptr[tail_len - 1]) continue;
      int m = 1;
      while (m < limit && hist_[static_cast<size_t>(cand - 1 - m)] == tail_ptr[tail_len - 1 - static_cast<size_t>(m)]) ++m;
      if (m >= req && (m > best.match_len || (m == best.match_len && cand > best.next_pos))) {
        best.match_len = m;
        best.next_pos = cand;
      }
    }
  };

  if (tail_len >= static_cast<size_t>(kLongOrder)) score_bucket(tab_long_, kLongOrder);
  if (best.match_len < kLongOrder) score_bucket(tab_short_, short_n_);
  return best;
}

SuffixProposal SuffixDrafter::propose(int max_drafts, int min_match, int32_t vocab_limit) {
  SuffixProposal out;
  if (max_drafts <= 0) return out;
  const int req = min_match > 0 ? std::max(short_n_, min_match) : short_n_;
  const size_t L = hist_.size();

  // 1. O(1) sticky cursor fast path.
  if (cursor_next_ >= 0 && cursor_len_ >= req && static_cast<size_t>(cursor_next_) < L) {
    const size_t avail = std::min<size_t>(static_cast<size_t>(max_drafts), L - static_cast<size_t>(cursor_next_));
    if (avail > 0) {
      out.tokens.assign(hist_.begin() + cursor_next_, hist_.begin() + cursor_next_ + static_cast<std::ptrdiff_t>(avail));
      out.match_len = cursor_len_;
      out.from_cursor = true;
      return out;
    }
  }

  // 2. Dual-order 8-gram + 3-gram 8-way lookup with backwards extension up to kMaxMatch.
  if (L > static_cast<size_t>(req)) {
    const size_t tail_len = std::min<size_t>(L, static_cast<size_t>(kMaxMatch));
    const Match m = find_best_suffix(hist_.data() + (L - tail_len), tail_len, L, req);
    if (m.next_pos >= 0 && static_cast<size_t>(m.next_pos) < L) {
      cursor_next_ = m.next_pos;
      cursor_len_ = m.match_len;
      const size_t avail = std::min<size_t>(static_cast<size_t>(max_drafts), L - static_cast<size_t>(m.next_pos));
      out.tokens.assign(hist_.begin() + m.next_pos, hist_.begin() + m.next_pos + static_cast<std::ptrdiff_t>(avail));
      out.match_len = m.match_len;
      return out;
    }
  }

  // 3. Fallback to periodic / arithmetic series extrapolation.
  return propose_series(max_drafts, vocab_limit);
}

SuffixProposal SuffixDrafter::propose_after(std::span<const int32_t> neural_drafts, int max_extra, int min_tail_match) const {
  SuffixProposal out;
  if (max_extra <= 0 || neural_drafts.empty() || hist_.empty()) return out;
  const int req = std::max(short_n_, min_tail_match);
  const size_t L = hist_.size();
  const size_t m = neural_drafts.size();
  const size_t total = L + m;
  if (total < static_cast<size_t>(req)) return out;

  // Materialize only the last kMaxMatch tokens of (hist_ ++ neural_drafts) on the stack.
  int32_t tail[kMaxMatch];
  const size_t tlen = std::min<size_t>(total, static_cast<size_t>(kMaxMatch));
  const size_t start = total - tlen;
  for (size_t i = 0; i < tlen; ++i) tail[i] = virtual_at(start + i, neural_drafts);

  const Match hit = find_best_suffix(tail, tlen, total, req);
  if (hit.next_pos < 0 || static_cast<size_t>(hit.next_pos) >= L) return out;
  const size_t avail = std::min<size_t>(static_cast<size_t>(max_extra), L - static_cast<size_t>(hit.next_pos));
  if (avail == 0) return out;
  out.tokens.assign(hist_.begin() + hit.next_pos, hist_.begin() + hit.next_pos + static_cast<std::ptrdiff_t>(avail));
  out.match_len = hit.match_len;
  return out;
}

SuffixProposal SuffixDrafter::propose_series(int max_drafts, int32_t vocab_limit) const {
  SuffixProposal out;
  const size_t L = hist_.size();
  if (max_drafts <= 0 || L < 4) return out;

  auto id_valid = [&](int64_t v) {
    if (v < 0 || v > std::numeric_limits<int32_t>::max()) return false;
    return vocab_limit <= 0 || v < static_cast<int64_t>(vocab_limit);
  };

  // 1. Periodic token repetition: period P in 1..32 with at least max(6, 2*P) matching suffix tokens.
  const int max_p = static_cast<int>(std::min<size_t>(32, L / 2));
  for (int P = 1; P <= max_p; ++P) {
    const int need = std::max(6, 2 * P);
    if (L < static_cast<size_t>(need)) continue;
    int run = P;  // the last P tokens define the period
    const int limit = static_cast<int>(std::min<size_t>(static_cast<size_t>(kMaxMatch), L));
    while (run < limit && hist_[L - 1 - static_cast<size_t>(run)] == hist_[L - 1 - static_cast<size_t>(run - P)]) ++run;
    if (run >= need) {
      out.tokens.reserve(static_cast<size_t>(max_drafts));
      for (int k = 0; k < max_drafts; ++k) out.tokens.push_back(hist_[L - static_cast<size_t>(P) + static_cast<size_t>(k % P)]);
      out.match_len = run;
      out.from_series = true;
      return out;
    }
  }

  // 2. Pure arithmetic token-id progression: t[i] - t[i-1] == delta (0 < |delta| <= 16) for >= 4 tokens.
  {
    const int64_t delta = static_cast<int64_t>(hist_[L - 1]) - static_cast<int64_t>(hist_[L - 2]);
    if (delta != 0 && std::abs(delta) <= 16) {
      int run = 2;
      while (run < kMaxMatch && static_cast<size_t>(run) < L) {
        const int64_t d = static_cast<int64_t>(hist_[L - static_cast<size_t>(run)]) -
                          static_cast<int64_t>(hist_[L - 1 - static_cast<size_t>(run)]);
        if (d != delta) break;
        ++run;
      }
      if (run >= 4) {
        out.tokens.reserve(static_cast<size_t>(max_drafts));
        int64_t cur = hist_[L - 1];
        for (int k = 0; k < max_drafts; ++k) {
          cur += delta;
          if (!id_valid(cur)) break;
          out.tokens.push_back(static_cast<int32_t>(cur));
        }
        if (!out.tokens.empty()) {
          out.match_len = run;
          out.from_series = true;
          return out;
        }
      }
    }
  }

  // 3. Periodic template with one incrementing counter column (e.g. "\n1. ", "\n2. ", "\n3. "):
  //    period P in 2..16 across at least 3 full periods (3*P tokens), where P - 1 columns repeat
  //    identically and 1 column steps by constant nonzero delta (|delta| <= 16).
  const int max_tp = static_cast<int>(std::min<size_t>(16, L / 3));
  for (int P = 2; P <= max_tp; ++P) {
    int col = -1;
    int64_t delta = 0;
    bool ok = true;
    for (int r = 0; r < P && ok; ++r) {
      const int32_t a = hist_[L - static_cast<size_t>(3 * P) + static_cast<size_t>(r)];
      const int32_t b = hist_[L - static_cast<size_t>(2 * P) + static_cast<size_t>(r)];
      const int32_t c = hist_[L - static_cast<size_t>(P) + static_cast<size_t>(r)];
      if (a == b && b == c) continue;
      const int64_t d1 = static_cast<int64_t>(b) - static_cast<int64_t>(a);
      const int64_t d2 = static_cast<int64_t>(c) - static_cast<int64_t>(b);
      if (col < 0 && d1 != 0 && d1 == d2 && std::abs(d1) <= 16) {
        col = r;
        delta = d1;
      } else {
        ok = false;
      }
    }
    if (ok && col >= 0) {
      out.tokens.reserve(static_cast<size_t>(max_drafts));
      for (int k = 0; k < max_drafts; ++k) {
        const int r = k % P;
        const int64_t step = 1 + k / P;
        int64_t v = hist_[L - static_cast<size_t>(P) + static_cast<size_t>(r)];
        if (r == col) v += step * delta;
        if (!id_valid(v)) break;
        out.tokens.push_back(static_cast<int32_t>(v));
      }
      if (!out.tokens.empty()) {
        out.match_len = 3 * P;
        out.from_series = true;
        return out;
      }
    }
  }

  return out;
}

bool SuffixDrafter::replaces_launch(int match_len) const {
  if (match_len < kLaunchSkipMatch) return false;
  if (obs_ >= 2) return rate_ >= kLaunchSkipRate;
  // Cold start: allow immediate launch-skip on long exact spans (no 1.0 vs 4.0 dead zone)
  // unless an early observation already showed low acceptance.
  return rate_ >= 0.85f;
}

float SuffixDrafter::expected_yield(int match_len, int prop_len) const {
  if (match_len < short_n_ || prop_len <= 0) return 1.0f;
  // Blend empirical acceptance rate with match-length prior: longer exact suffix matches
  // have higher continuation reliability.
  const float len_prior = match_len >= 16 ? 0.96f : match_len >= 8 ? 0.90f : match_len >= 5 ? 0.80f : 0.50f;
  const float p = obs_ >= 2 ? std::clamp(0.75f * rate_ + 0.25f * len_prior, 0.05f, 0.99f) : len_prior;
  float e = 1.0f, run = 1.0f;
  for (int i = 0; i < prop_len; ++i) {
    run *= p;
    e += run;
  }
  return e;
}

void SuffixDrafter::observe(int proposed, int accepted) {
  if (proposed <= 0) return;
  const int acc = std::clamp(accepted, 0, proposed);
  // Count observed trials up to the first rejection (or all proposed if fully accepted),
  // matching conditional geometric acceptance.
  const int trials = std::min(proposed, acc + 1);
  const float sample = static_cast<float>(acc) / static_cast<float>(trials);
  ++obs_;
  const float alpha = obs_ <= 4 ? 0.35f : 0.20f;
  rate_ += (sample - rate_) * alpha;
}

float SuffixDrafter::tail_confidence() const { return std::clamp(rate_, 0.10f, 0.99f); }

}  // namespace xenithium::core
