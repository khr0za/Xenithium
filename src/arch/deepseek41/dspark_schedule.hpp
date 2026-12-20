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

// BatchEngine owns sampling, the tree walk and the lookup index after
// prefill. Its logical batch may need several physical target steps.
template <class M>
class DSparkSchedule {
  using SpecSeg = core::StepModel::SpecSeg;
  using SpecAccept = core::StepModel::SpecAccept;
  struct Slot {
    std::vector<int32_t> prompt;
    std::vector<int> parents;
    std::vector<float> confidence;
    bool host = false;
  };
  struct Segment {
    int slot, offset, rows, main, fork;
    bool side = false;  // the target now holds the alternate leaf
    int live() const { return side ? fork + 2 : main; }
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
  bool trees(int sequences) const { return opt_.tree > 0 && sequences <= opt_.tree_seqs; }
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
  const auto &parents(int slot) const { return slots_[slot].parents; }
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
    return proposals(s, std::move(rows.front()), count, sequences);
  }

  void verify(const std::vector<SpecSeg> &segs) {
    if (segs.empty() || !depth(1)) throw std::invalid_argument("DSpark requires a nonempty batch");
    verified_.clear();
    tokens_.clear();
    uint32_t seen = 0;
    bool host = false;
    for (const auto &s : segs) {
      if (s.slot < 0 || size_t(s.slot) >= slots_.size() || (seen >> s.slot & 1u) || !s.tokens ||
          s.rows < 1 || s.rows > limit() + 1)
        throw std::invalid_argument("DSpark invalid verify segment");
      seen |= 1u << s.slot;
      host |= slots_[s.slot].host;
      int fork = -1;
      if (s.parent) {
        for (int i = 0; i < s.rows; ++i) {
          if (s.parent[i] == i - 1) continue;
          if (i != s.rows - 1 || s.parent[i] < 0 || s.parent[i] >= i - 1)
            throw std::invalid_argument("DSpark expects a chain with one alternate leaf");
          fork = s.parent[i];
        }
      }
      verified_.push_back({s.slot, int(tokens_.size()), s.rows, s.rows - (fork >= 0), fork});
      tokens_.insert(tokens_.end(), s.tokens, s.tokens + s.rows);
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
    if (direct_) return m_.logits(rows, out);
    if (logits_.empty()) {
      // A caller that changes from device picks to host logits after
      // prefill needs the chunks whose logits the last step replaced.
      for (auto &s : verified_) {
        m_.discard_suffix(s.live(), s.slot);
        s.side = false;
      }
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
      const bool side = p.path && s.fork >= 0 && p.n == s.fork + 2 && p.path[p.n - 1] == s.main;
      if (p.n - side > s.main || (side && !s.side)) throw std::invalid_argument("DSpark invalid accepted leaf");
      for (int j = 0; p.path && j < p.n - side; ++j)
        if (p.path[j] != j) throw std::invalid_argument("DSpark invalid accepted path");
      if (!side) {
        const int keep = s.side ? std::min(p.n, s.fork + 1) : p.n;
        m_.discard_suffix(s.live() - keep, s.slot);
        if (keep < p.n) m_.step(tokens_.data() + s.offset + keep, p.n - keep, s.slot);
      }
      if (!slots_[s.slot].confidence.empty()) {
        offered += s.rows - 1;
        kept += p.n - 1;
      }
      slots_[s.slot].parents.clear();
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
        result[i] = proposals(slots_[slots[j]], std::move(rows[j]), std::min(a[i].depth, count), int(slots.size()));
      }
    }
    return result;
  }

 private:
  std::vector<int32_t> proposals(Slot &s, DraftRow row, int count, int sequences) {
    count = std::min(count, int(row.ids.size()));
    for (int j = 0; j < count && j < int(row.confidence.size()); ++j)
      if (opt_.cutoff > 0 && !(row.confidence[j] >= opt_.cutoff)) count = j;
    row.ids.resize(count);
    if (row.confidence.size() > row.ids.size()) row.confidence.resize(count);
    s.confidence = std::move(row.confidence);
    if (trees(sequences) && count >= 2 && int(s.confidence.size()) == count &&
        int(row.alternate.size()) >= count - 1) {
      // Spend the final row on a sibling at the weakest prediction.
      const int fork = int(std::min_element(s.confidence.begin(), s.confidence.end() - 1) - s.confidence.begin());
      if (row.alternate[fork] >= 0 && row.alternate[fork] != row.ids[fork]) {
        row.ids.back() = row.alternate[fork];
        for (int i = 0; i < count; ++i) s.parents.push_back(i - 1);
        s.parents.push_back(fork);
        s.confidence.clear();
      }
    }
    return std::move(row.ids);
  }

  void run(bool host) {
    const int cap = m_.step_rows_cap();
    const size_t vocab = m_.config().vocab;
    direct_ = int(tokens_.size()) <= cap && std::all_of(verified_.begin(), verified_.end(), [&](const auto &s) {
      return s.fork < 0 && s.rows == verified_.front().rows;
    });
    picks_.assign(tokens_.size(), -1);
    logits_.clear();
    if (!direct_ && host) logits_.resize(tokens_.size() * vocab);
    std::vector<float> logits;
    std::vector<int> slots, offsets;
    std::vector<int32_t> input;
    auto submit = [&](int width) {
      const int n = int(input.size());
      m_.verify_batch(slots, input.data(), width);
      const auto ids = m_.tokens(n);
      if (!logits_.empty()) m_.logits(n, logits);
      for (size_t i = 0; i < offsets.size(); ++i) {
        std::copy_n(ids.data() + i * width, width, picks_.data() + offsets[i]);
        if (!logits_.empty())
          std::copy_n(logits.data() + i * width * vocab, width * vocab, logits_.data() + offsets[i] * vocab);
      }
      slots.clear();
      offsets.clear();
      input.clear();
    };
    int width = verified_.front().main;
    for (const auto &s : verified_) {
      if (s.main != width || int(input.size()) + width > cap) submit(width);
      width = s.main;
      slots.push_back(s.slot);
      offsets.push_back(s.offset);
      input.insert(input.end(), tokens_.begin() + s.offset, tokens_.begin() + s.offset + width);
    }
    submit(width);

    // CSA stores one lineage per slot. Remove the main suffix before
    // scoring a sibling so it sees only its ancestors. A greedy walk
    // never reads the leaf unless its parent predicted that token.
    for (auto &s : verified_) {
      if (s.fork < 0) continue;
      const int leaf = s.offset + s.main;
      if (!host && picks_[s.offset + s.fork] != tokens_[leaf]) continue;
      m_.discard_suffix(s.main - s.fork - 1, s.slot);
      s.side = true;
      slots.push_back(s.slot);
      offsets.push_back(leaf);
      input.push_back(tokens_[leaf]);
      if (int(input.size()) == cap) submit(1);
    }
    if (!input.empty()) submit(1);
  }

  M &m_;
  DSparkOptions opt_;
  std::vector<Slot> slots_;
  int last_ = 0, large_depth_ = 2;
  std::vector<Segment> verified_;
  std::vector<int32_t> tokens_, picks_;
  std::vector<float> logits_;
  bool direct_ = false;
};

}  // namespace xenithium::arch::deepseek41
