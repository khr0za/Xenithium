#pragma once

#include <algorithm>
#include <array>
#include <memory>
#include <utility>
#include <iterator>
#include <cstdint>
#include <stdexcept>
#include <functional>
#include <future>
#include <vector>

#include "dspark_batch.hpp"

#include "xenithium/arch/deepseek41/arch.hpp"
#include "xenithium/kernels/residual/mhc_ref.hpp"

namespace xenithium::arch::deepseek41::pp2 {

constexpr int ranks = 4;
constexpr int split = 20;
constexpr int layers = 40;

inline void select_stage(Config &cfg, int stage) {
  if ((stage != 0 && stage != 1) || cfg.layers != layers || cfg.hc != kernels::kMhcStreams || !cfg.hc_lag_pre ||
      cfg.cand_src != split || cfg.engram.layers != std::vector<int>{1, 14})
    throw std::invalid_argument("deepseek41 PP2 requires the 40-layer lagged target with CSA candidates at layer 20");
  const auto shape = cfg.csa_shape();
  for (int l = 0; l < layers; ++l) {
    const auto &role = shape.layers.at(l);
    if (role.ratio && ((role.kv_src < split) != (l < split) || (role.topk_src < split) != (l < split)))
      throw std::invalid_argument("deepseek41 PP2 cannot share CSA state across the split");
  }
  cfg.first_layer = stage * split;
  cfg.end_layer = cfg.first_layer + split;
}

// Complete F19's post on the sender. The next attention pre still needs the lagged coefficients.
// Append whole FP32 records after the live BF16 streams so each peer pair needs only one copy.
inline size_t bytes(int rows, int hidden) {
  return static_cast<size_t>(rows) * (kernels::kMhcStreams * hidden * sizeof(uint16_t) + sizeof(kernels::MhcMix));
}
template <typename Bf16>
kernels::MhcMix *mix(Bf16 *res, int rows, int hidden) {
  static_assert(sizeof(Bf16) == 2);
  return reinterpret_cast<kernels::MhcMix *>(res + static_cast<size_t>(rows) * kernels::kMhcStreams * hidden);
}

// The sender and receiver use different SYCL contexts. Wait on the host
// at the first read of this lane, never on the peer's compute queue.
class Handoff {
 public:
  struct Link;
  std::shared_ptr<Link> link;

  template <class Sender, class Receiver>
  void transfer(Sender &src, Receiver &dst, int rows, int hidden) {
    if (pending_) throw std::logic_error("deepseek41 PP2 lane still in use");
    auto send = [&](int r) {
      return src.queue(r).memcpy(dst.res(r), src.res(r), bytes(rows, hidden));
    };
    std::array events{send(0), send(1), send(2), send(3)};
    pending_ = [events = std::move(events)]() mutable {
      for (auto &event : events) event.wait_and_throw();
    };
  }

  void drain();

  void consume() {
    if (!pending_) throw std::logic_error("deepseek41 PP2 missing or stale handoff");
    std::exchange(pending_, {})();
  }

 private:
  std::function<void()> pending_;
};

// Run Stage 0 independently through the end of the Stage 1 draft.
// Join before either side reuses a lane or the engine can change slots.
template<class Produce, class Consume>
void overlap(Produce produce, Consume consume) {
  auto pending = std::async(std::launch::async, produce);
  consume();
  pending.get();
}

// The bare step API has no host flag. Bind each projection to its final
// destination. Only Model::logits copies rows to the host. Head exposes a
// read-only card view, but this caller owns the mutable head exclusively.
template<class Head, class Submit>
void with_logits(Head &head, std::array<float *, ranks> buffers, Submit submit) {
  auto swap = [&] {
    for (int r = 0; r < ranks; ++r)
      std::swap(const_cast<typename Head::Card &>(head.card(r)).logits, buffers[r]);
  };
  swap();
  try {
    submit();
  } catch (...) {
    swap();
    throw;
  }
  swap();
}

// Only the accepted prefix can be committed to the drafter. The next Stage 0 Engram
// lookup must use that same prefix, including when verification rejected the first ID.
inline void rollback(int rejected, int64_t &first, int64_t &second, std::vector<int32_t> &history) {
  if (first != second || static_cast<size_t>(first) != history.size() || rejected < 0 || rejected > first)
    throw std::logic_error("deepseek41 PP2 inconsistent verification positions");
  second -= rejected;
  first = second;
  history.resize(static_cast<size_t>(first));
}

// Each stage reuses its step scratch once per microbatch. Round down
// before doubling so an odd chain width cannot overflow the first half.
constexpr int verify_rows_cap(int step_cap, int width) {
  return 2 * (step_cap / width) * width;
}

// Never split an anchor from its draft tokens.
constexpr int chunk_rows(int rows, int seg_rows, int step_cap) {
  return seg_rows ? ((rows / seg_rows + 1) / 2) * seg_rows : step_cap;
}

struct Chunk {
  int begin, rows;
};

// The producer sends into the inactive receiver buffers. Swap only after
// both the transfer and the previous consumer have finished on every rank.
template <class Send, class Swap, class Consume>
void prompt_pipeline(int n, int cap, Send send, Swap swap, Consume consume) {
  Chunk current{0, std::min(n, cap)};
  send(current);
  for (;;) {
    swap();
    const int end = current.begin + current.rows;
    if (end == n) {
      consume(current, true);
      return;
    }
    const Chunk next{end, std::min(n - end, cap)};
    auto pending = std::async(std::launch::async, send, next);
    consume(current, false);
    pending.get();
    current = next;
  }
}

// Only Stage 0 can run ahead of BatchEngine. It may write future CSA
// positions, but its logical history advances only on a matching step.
struct Carry {
  std::vector<int> members;
  std::vector<int64_t> starts;
  std::vector<int32_t> tokens;
  // Stage 0 reads starts and tokens while Stage 1 predicts the second half.
  std::vector<int64_t> tail_starts;
  std::vector<int32_t> tail_anchors;
  std::vector<DraftRow> drafts;
  int width = 0;

  bool matches(const int *slots, int count, const int64_t *positions, const int32_t *input, int span) const {
    if (!width || width != span || int(members.size()) != count ||
        !std::equal(members.begin(), members.end(), slots)) return false;
    for (size_t i = 0; i < starts.size(); ++i)
      if (positions[slots[i]] != starts[i]) return false;
    return std::equal(tokens.begin(), tokens.end(), input);
  }

  // Stop at the first rejected proposal, including when the physical
  // graph padded a short chain with copies of the anchor.
  template<class Draft>
  void predict(const int *slots, int count, const int64_t *ends, int64_t capacity,
               const int32_t *input, int span, const std::vector<int32_t> &picks,
               const std::vector<int> &lengths, int depth, int next_width, float cutoff, int eos, Draft draft, bool last = false) {
    const int half = (count + 1) / 2;
    const int begin = last ? half : 0, end = last ? count : half;
    std::vector<int32_t> anchors;
    std::vector<int64_t> positions;
    for (int i = begin; i < end; ++i) {
      int keep = 1;
      const int off = (i - begin) * span;
      const int length = lengths.empty() ? 1 : lengths[i];
      while (keep < length && picks[off + keep - 1] == input[off + keep]) ++keep;
      const auto start = ends[slots[i]] - span + keep;
      if (start + next_width > capacity || std::find(picks.begin() + off, picks.begin() + off + keep, eos) != picks.begin() + off + keep)
        return;
      positions.push_back(start);
      anchors.push_back(picks[off + keep - 1]);
    }
    if (depth) {
      auto rows = draft(std::vector<int>(slots + begin, slots + end), anchors, positions);
      drafts.insert(drafts.end(), std::make_move_iterator(rows.begin()), std::make_move_iterator(rows.end()));
    }
    if (last) {
      tail_starts = std::move(positions);
      tail_anchors = std::move(anchors);
      return;
    }
    members.assign(slots, slots + count);
    starts = std::move(positions);
    width = next_width;
    for (int i = 0; i < half; ++i) {
      tokens.push_back(anchors[i]);
      for (int j = 0; j < depth; ++j) {
        const auto &row = drafts[i];
        if (cutoff > 0 && j < int(row.confidence.size()) && !(row.confidence[j] >= cutoff)) break;
        tokens.push_back(row.ids[j]);
      }
      tokens.resize((i + 1) * width, anchors[i]);
    }
  }

  std::vector<DraftRow> take_drafts(const std::vector<int> &slots, const std::vector<int32_t> &anchors,
                                    int depth, const int64_t *positions) {
    if (slots != members || drafts.size() != slots.size()) return {};
    for (size_t i = 0; i < slots.size(); ++i) {
      const bool first = i < starts.size();
      const auto start = first ? starts[i] : tail_starts[i - starts.size()];
      const auto anchor = first ? tokens[i * width] : tail_anchors[i - starts.size()];
      if (positions[slots[i]] != start || anchors[i] != anchor || int(drafts[i].ids.size()) != depth) return {};
    }
    return std::exchange(drafts, {});
  }

  template<class Encode>
  void stage(int64_t *positions, std::vector<int32_t> *history, Encode encode) const {
    std::vector<std::vector<int32_t>> suffix(starts.size());
    for (size_t i = 0; i < starts.size(); ++i) {
      const int slot = members[i];
      auto &seq = history[slot];
      suffix[i].assign(seq.begin() + starts[i], seq.end());
      positions[slot] = starts[i];
    }
    auto restore = [&] {
      for (size_t i = 0; i < starts.size(); ++i) {
        const int slot = members[i];
        auto &seq = history[slot];
        seq.resize(starts[i]);
        seq.insert(seq.end(), suffix[i].begin(), suffix[i].end());
        positions[slot] = seq.size();
      }
    };
    try {
      encode(tokens.data(), int(tokens.size()), members.data(), width);
    } catch (...) {
      restore();
      throw;
    }
    restore();
  }

  void commit(int64_t *positions, std::vector<int32_t> *history) const {
    for (size_t i = 0; i < starts.size(); ++i) {
      const auto begin = tokens.begin() + i * width;
      auto &seq = history[members[i]];
      seq.insert(seq.end(), begin, begin + width);
      positions[members[i]] += width;
    }
  }
};

// Send the next lane as soon as its encoder finishes, even if the
// decoder is still running. Each lookahead must join before lane reuse.
template <class Encode, class Copy, class Decode>
void pipeline(int n, int cap, Encode encode, Copy copy, Decode decode, bool primed = false,
              const std::function<void()> &tail = {}) {
  Chunk current{0, std::min(n, cap)};
  if (!primed) encode(current);
  copy(current);
  while (current.rows) {
    const int end = current.begin + current.rows;
    Chunk next{end, std::min(n - end, cap)};
    decode(current, [&] {
      if (next.rows) {
        encode(next);
        copy(next);
      } else if (tail) tail();
    });
    current = next;
  }
}

}  // namespace xenithium::arch::deepseek41::pp2
