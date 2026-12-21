#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <utility>
#include <vector>

#include "dspark_batch.hpp"
#include "xenithium/core/batch_engine.hpp"

namespace xenithium::arch::deepseek41 {

struct DSparkOptions {
  int tree = 0, tree_seqs = 2, lookup = 0;
  float cutoff = 0.02f;
  std::vector<int> depths{};
};

// BatchEngine owns sampling and lookup after prefill. A logical batch
// may need several physical target steps.
template <class M>
class DSparkSchedule {
  using SpecSeg = core::StepModel::SpecSeg;
  using SpecAccept = core::StepModel::SpecAccept;
  struct Slot {
    std::vector<int32_t> prompt;
    int requested = 0;
    std::vector<float> confidence;
    bool host = false;
  };
  struct Segment {
    int slot, offset, rows, width;
  };

 public:
  DSparkSchedule(M &model, int slots, DSparkOptions opt) : m_(model), opt_(std::move(opt)), slots_(slots) {}

  int limit() const {
    if constexpr (requires { m_.draft_depth(); }) return m_.draft_depth();
    return 0;
  }
  int depth(int sequences) const {
    if (sequences < 1) return 0;
    const int k = sequences <= int(opt_.depths.size()) ? opt_.depths[sequences - 1]
                  : sequences == 1 ? 5 : sequences <= 4 ? 4 : sequences <= 8 ? 3 : large_depth_;
    return std::min(k, limit());
  }
  void begin(int slot) {
    slots_[slot] = {};
    verified_.clear();
  }
  void prompt(int slot, const int32_t *tokens, int n) {
    last_ = slot;
    auto &p = slots_[slot].prompt;
    if (opt_.lookup && depth(1)) p.insert(p.end(), tokens, tokens + n);
  }
  void host_logits() { slots_[last_].host = true; }
  const auto &confidence(int slot) const { return slots_[slot].confidence; }

  std::vector<int32_t> first(int slot, int32_t anchor, int count, int sequences) {
    auto &s = slots_[slot];
    auto prompt = std::move(s.prompt);
    count = std::min(count, depth(sequences));
    if (count <= 0) return {};
    // The engine's lookup starts only after the first verify. Search
    // the completed prompt once, including matches across prefill chunks.
    if (opt_.lookup > 0 && prompt.size() >= static_cast<size_t>(opt_.lookup)) {
      prompt.push_back(anchor);
      const auto suffix = prompt.end() - opt_.lookup;
      auto match = std::find_end(prompt.begin(), prompt.end() - 1, suffix, prompt.end());
      if (match != prompt.end() - 1) {
        match += opt_.lookup;
        return {match, match + std::min<std::ptrdiff_t>(count, prompt.end() - match)};
      }
    }
    auto rows = m_.draft_batch({slot}, {anchor}, count);
    return proposals(s, std::move(rows.front()), count);
  }

  void verify(const std::vector<SpecSeg> &segs) {
    if (segs.empty() || !depth(1)) throw std::invalid_argument("DSpark requires a nonempty batch");
    verified_.clear();
    tokens_.clear();
    uint32_t seen = 0;
    bool host = false;
    const int k = depth(int(segs.size()));
    int bucket = opt_.lookup ? 1 + k : 1;
    for (const auto &s : segs) {
      if (s.slot < 0 || size_t(s.slot) >= slots_.size() || (seen >> s.slot & 1u) || !s.tokens ||
          s.rows < 1 || s.rows > limit() + 1)
        throw std::invalid_argument("DSpark invalid verify segment");
      seen |= 1u << s.slot;
      host |= slots_[s.slot].host;
      if (s.parent) throw std::invalid_argument("DSpark requires a chain");
      bucket = std::max({bucket, s.rows, 1 + std::min(k, slots_[s.slot].requested)});
      verified_.push_back({s.slot, int(tokens_.size()), s.rows, 0});
      tokens_.insert(tokens_.end(), s.tokens, s.tokens + s.rows);
    }
    // DICE and lookup shorten the logical prefix. Keep the physical graph
    // width stable unless the next position would exceed the context.
    for (auto &s : verified_) {
      s.width = int(std::min<int64_t>(bucket, m_.capacity() - m_.position(s.slot)));
      if (s.width < s.rows) throw std::invalid_argument("DSpark verify exceeds context");
    }
    run(host);
  }

  bool verified() const { return !verified_.empty(); }
  void picks(int rows, int32_t *out) const {
    if (rows != int(picks_.size())) throw std::invalid_argument("DSpark pick count");
    std::copy(picks_.begin(), picks_.end(), out);
  }
  void logits(int rows, std::vector<float> &out) {
    if (rows != int(picks_.size())) throw std::invalid_argument("DSpark logits count");
    if (single_) {
      const int width = verified_.front().width;
      if (rows == int(verified_.size()) * width || verified_.size() == 1) return m_.logits(rows, out);
      std::vector<float> padded;
      m_.logits(int(verified_.size()) * width, padded);
      const size_t vocab = m_.config().vocab;
      out.resize(rows * vocab);
      for (size_t i = 0; i < verified_.size(); ++i) {
        const auto &s = verified_[i];
        std::copy_n(padded.data() + i * width * vocab, s.rows * vocab, out.data() + s.offset * vocab);
      }
      return;
    }
    if (logits_.empty()) {
      // Only a switch to host logits after a split device-only verify
      // needs the chunks whose logits the last step replaced.
      for (const auto &s : verified_) m_.discard_suffix(s.width, s.slot);
      run(true);
    }
    out = logits_;
  }

  std::vector<std::vector<int32_t>> accept(const std::vector<SpecAccept> &a) {
    if (a.empty() || a.size() != verified_.size()) throw std::invalid_argument("DSpark accept batch mismatch");
    std::vector<int> slots, selected;
    std::vector<int32_t> anchors;
    std::vector<std::vector<int32_t>> result(a.size());
    int count = 0, offered = 0, kept = 0;
    for (size_t i = 0; i < a.size(); ++i) {
      const auto &s = verified_[i];
      const auto &p = a[i];
      if (!p.next || p.n < 1 || p.n > s.rows) throw std::invalid_argument("DSpark invalid accepted prefix");
      for (int j = 0; p.path && j < p.n; ++j)
        if (p.path[j] != j) throw std::invalid_argument("DSpark invalid accepted path");
      m_.discard_suffix(s.width - p.n, s.slot);
      if (!slots_[s.slot].confidence.empty()) {
        offered += s.rows - 1;
        kept += p.n - 1;
      }
      slots_[s.slot].requested = 0;
      slots_[s.slot].confidence.clear();
      if (p.depth <= 0) continue;  // finished or the engine supplied lookup drafts
      selected.push_back(int(i));
      slots.push_back(s.slot);
      anchors.push_back(p.next[p.n - 1]);
      count = std::max(count, p.depth);
    }
    // Above eight streams, try a third proposal when at least three
    // quarters of the last batch survived. Explicit depths take priority.
    if (a.size() > 8 && offered) large_depth_ = 4 * kept >= 3 * offered ? 3 : 2;
    verified_.clear();
    if (!slots.empty()) {
      count = std::min(count, depth(int(slots.size())));
      auto rows = m_.draft_batch(slots, anchors, count);
      for (size_t j = 0; j < slots.size(); ++j) {
        const int i = selected[j];
        result[i] = proposals(slots_[slots[j]], std::move(rows[j]), std::min(a[i].depth, count));
      }
    }
    return result;
  }

 private:
  std::vector<int32_t> proposals(Slot &s, DraftRow row, int count) {
    s.requested = count;
    count = std::min(count, int(row.ids.size()));
    for (int j = 0; j < count && j < int(row.confidence.size()); ++j)
      if (opt_.cutoff > 0 && !(row.confidence[j] >= opt_.cutoff)) count = j;
    row.ids.resize(count);
    if (row.confidence.size() > row.ids.size()) row.confidence.resize(count);
    s.confidence = std::move(row.confidence);
    return std::move(row.ids);
  }

  int verify_cap(int width) const {
    if constexpr (requires { m_.verify_rows_cap(width); }) return m_.verify_rows_cap(width);
    return m_.step_rows_cap();
  }

  void run(bool host) {
    const size_t vocab = m_.config().vocab;
    const int width = verified_.front().width;
    single_ = int(verified_.size()) * width <= verify_cap(width) &&
              std::all_of(verified_.begin(), verified_.end(), [&](const auto &s) { return s.width == width; });
    picks_.resize(tokens_.size());
    logits_.clear();
    if (!single_ && host) logits_.resize(tokens_.size() * vocab);
    std::vector<float> logits;
    std::vector<int> slots;
    std::vector<int32_t> input;
    for (size_t first = 0; first < verified_.size();) {
      const int w = verified_[first].width;
      const int cap = verify_cap(w);
      slots.clear();
      input.clear();
      size_t end = first;
      while (end < verified_.size() && verified_[end].width == w && int(input.size()) + w <= cap) {
        const auto &s = verified_[end++];
        slots.push_back(s.slot);
        input.insert(input.end(), tokens_.begin() + s.offset, tokens_.begin() + s.offset + s.rows);
        input.insert(input.end(), w - s.rows, tokens_[s.offset]);
      }
      const int n = int(input.size());
      m_.verify_batch(slots, input.data(), w);
      const auto ids = m_.tokens(n);
      if (!logits_.empty()) m_.logits(n, logits);
      for (size_t i = first; i < end; ++i) {
        const auto &s = verified_[i];
        const auto start = (i - first) * w;
        std::copy_n(ids.data() + start, s.rows, picks_.data() + s.offset);
        if (!logits_.empty())
          std::copy_n(logits.data() + start * vocab, s.rows * vocab, logits_.data() + s.offset * vocab);
      }
      first = end;
    }
  }

  M &m_;
  DSparkOptions opt_;
  std::vector<Slot> slots_;
  int last_ = 0, large_depth_ = 2;
  std::vector<Segment> verified_;
  std::vector<int32_t> tokens_, picks_;
  std::vector<float> logits_;
  bool single_ = false;
};

}  // namespace xenithium::arch::deepseek41
