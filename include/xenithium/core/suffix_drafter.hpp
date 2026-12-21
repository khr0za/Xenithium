// Xenithium · Dual-order 8-way suffix automaton / lookup drafter (host RAM, O(1) incremental).
//
// Indexes a request's token history (prompt + generated tokens) using dual-order 3-gram and 8-gram
// 8-way open-addressing hash tables with backwards extension up to kMaxMatch tokens and an O(1)
// sticky cursor for contiguous copy runs. Supports:
//   - propose(): direct longest-suffix match with periodic/arithmetic series fallback;
//   - propose_after(): hybrid neural-to-suffix tail extension behind drafter tokens;
//   - propose_series(): periodic repetition and arithmetic/strided counter extrapolation;
//   - replaces_launch(): drafter launch-skip predicate on high-confidence long matches.
#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace xenithium::core {

struct SuffixProposal {
  std::vector<int32_t> tokens;
  int match_len = 0;         // matched suffix length in tokens (or series span)
  bool from_series = false;  // produced by propose_series()
  bool from_cursor = false;  // hit O(1) sticky cursor
};

class SuffixDrafter {
 public:
  static constexpr int kWays = 8;
  static constexpr int kShortOrder = 3;
  static constexpr int kLongOrder = 8;
  static constexpr int kMaxMatch = 64;
  static constexpr int kLaunchSkipMatch = 16;
  static constexpr float kLaunchSkipRate = 0.90f;
  static constexpr float kNeuralTailConf = 0.60f;
  static constexpr int kDefaultTailMatch = 6;
  static constexpr size_t kDefaultBuckets = 4096;  // power of 2: 4096 x 8 x 4B = 128 KiB per order

  explicit SuffixDrafter(int min_order = kShortOrder, size_t buckets = kDefaultBuckets);

  void reset();
  void reserve(size_t tokens);

  // O(1) incremental updates (amortized).
  void push(int32_t token);
  void push(const int32_t *tokens, size_t n);

  size_t size() const { return hist_.size(); }
  bool empty() const { return hist_.empty(); }
  int min_order() const { return short_n_; }
  const std::vector<int32_t> &history() const { return hist_; }

  // Longest matching earlier suffix (or series extrapolation when no suffix matches).
  // Updates the sticky cursor on a suffix match.
  SuffixProposal propose(int max_drafts, int min_match = 0, int32_t vocab_limit = 0);

  // Hybrid neural-to-suffix tail extension: treats history ++ neural_drafts as a virtual
  // sequence (without mutating the index) and returns up to max_extra tokens continuing
  // the longest earlier match of length >= min_tail_match.
  SuffixProposal propose_after(std::span<const int32_t> neural_drafts, int max_extra,
                               int min_tail_match = kDefaultTailMatch) const;

  // Periodic repetition and arithmetic / strided-counter extrapolation over the recent tail.
  SuffixProposal propose_series(int max_drafts, int32_t vocab_limit = 0) const;

  // Drafter launch-skip decision: true when a match is long enough (>= kLaunchSkipMatch)
  // and recent SAM verification rate meets kLaunchSkipRate (or cold-start high-confidence span).
  bool replaces_launch(int match_len) const;

  // Expected accepted draft tokens for a proposal of length prop_len backed by match_len.
  float expected_yield(int match_len, int prop_len) const;

  // Record a verified SAM proposal outcome (accepted of proposed tokens) to update rate EMA.
  void observe(int proposed, int accepted);

  // Rolling per-token acceptance rate in [0, 1] and observation count.
  float rate() const { return rate_; }
  uint32_t observations() const { return obs_; }

  // Calibrated per-token confidence for a suffix tail token.
  float tail_confidence() const;

 private:
  struct Match {
    int32_t next_pos = -1;  // index in hist_ of first continuation token
    int match_len = 0;
  };

  struct Table {
    size_t mask = 0;
    std::vector<int32_t> slots;  // [buckets * kWays], -1 = empty
    std::vector<uint8_t> head;   // [buckets], next write slot mod kWays

    void init(size_t buckets);
    void clear();
    void insert(uint64_t hash, int32_t next_pos);
    const int32_t *bucket(uint64_t hash) const { return slots.data() + (hash & mask) * kWays; }
  };

  static uint64_t hash_ngram(const int32_t *p, int n);
  void index_at(size_t next_pos);
  Match find_best_suffix(const int32_t *tail_ptr, size_t tail_len, size_t virtual_len, int min_match) const;
  int32_t virtual_at(size_t idx, std::span<const int32_t> extra) const {
    return idx < hist_.size() ? hist_[idx] : extra[idx - hist_.size()];
  }

  int short_n_ = kShortOrder;
  size_t buckets_ = kDefaultBuckets;
  std::vector<int32_t> hist_;
  Table tab_short_;
  Table tab_long_;
  int32_t cursor_next_ = -1;
  int cursor_len_ = 0;
  float rate_ = 0.88f;  // unbiased initial prior; updated from actual SAM verifications
  uint32_t obs_ = 0;
};

}  // namespace xenithium::core
