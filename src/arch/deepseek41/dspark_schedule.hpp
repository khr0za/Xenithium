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
    std::vector<int> parents;
    bool host = false;
  };
  struct Segment {
    int slot, offset, rows, width;
    int branch = -1, branch2 = -1;
  };
  static constexpr bool kTree2 = requires(M &m, const int32_t *t) {
    m.verify_tree(0, t, 8, 0, 1);
    m.accept_tree(0, 2, 1);
  };

 public:
  DSparkSchedule(M &model, int slots, DSparkOptions opt) : m_(model), opt_(std::move(opt)), slots_(slots) {}

  int limit() const {
    if constexpr (requires { m_.draft_depth(); }) return m_.draft_depth();
    return 0;
  }
  bool trees() const {
    if constexpr (requires { m_.tree_enabled(); })
      return opt_.tree > 0 && opt_.tree_seqs > 0 && m_.tree_enabled();
    return false;
  }
  int tree_leaves() const {
    if (!trees()) return 0;
    if constexpr (kTree2) {
      if (opt_.tree == 2 || opt_.tree >= 8) return 2;
    }
    return 1;
  }
  int max_width() const { return std::min(m_.step_rows_cap(), 1 + limit() + tree_leaves()); }
  const auto &parents(int slot) const { return slots_[slot].parents; }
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
    return proposals(s, std::move(rows.front()), count, sequences);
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
          s.rows < 1 || s.rows > max_width())
        throw std::invalid_argument("DSpark invalid verify segment");
      seen |= 1u << s.slot;
      host |= slots_[s.slot].host;
      // A shortened tree may have lost one or both trailing alternate rows.
      if (s.parent) {
        if (segs.size() != 1 || !trees() || s.parent[0] != -1)
          throw std::invalid_argument("DSpark invalid tree root");
        int chain = 1;
        while (chain < s.rows && s.parent[chain] == chain - 1) ++chain;
        const int leaves = s.rows - chain;
        if (leaves > tree_leaves()) throw std::invalid_argument("DSpark invalid main path");
        for (int i = 0; i < leaves; ++i) {
          const int p = s.parent[chain + i];
          if (p < 0 || p >= chain - 1) throw std::invalid_argument("DSpark invalid tree leaf");
        }
        if (leaves == 1) {
          if constexpr (requires { m_.tree_enabled(); }) {
            const int parent = s.parent[chain];
            m_.verify_tree(s.slot, s.tokens, s.rows, parent);
            verified_.push_back({s.slot, 0, s.rows, s.rows, parent, -1});
            picks_ = m_.tokens(s.rows);
            single_ = true;
            return;
          }
        } else if (leaves == 2) {
          if constexpr (kTree2) {
            const int p0 = s.parent[chain], p1 = s.parent[chain + 1];
            m_.verify_tree(s.slot, s.tokens, s.rows, p0, p1);
            verified_.push_back({s.slot, 0, s.rows, s.rows, p0, p1});
            picks_ = m_.tokens(s.rows);
            single_ = true;
            return;
          }
        }
      }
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
      const int chain = s.branch >= 0 ? s.rows - (s.branch2 >= 0 ? 2 : 1) : s.rows;
      int leaf = 0;
      if (s.branch >= 0 && p.path) {
        const int last = p.path[p.n - 1];
        if (last == chain) leaf = 1;
        else if (s.branch2 >= 0 && last == chain + 1) leaf = 2;
      }
      if (s.branch >= 0) {
        const int expected = leaf == 1 ? s.branch + 2 : leaf == 2 ? s.branch2 + 2 : 0;
        if ((leaf == 0 && p.n > chain) || (leaf > 0 && p.n != expected))
          throw std::invalid_argument("DSpark invalid accepted branch");
      }
      for (int j = 0; p.path && j < p.n - int(leaf > 0); ++j)
        if (p.path[j] != j) throw std::invalid_argument("DSpark invalid accepted path");
      if (s.branch >= 0) {
        if (s.branch2 >= 0) {
          if constexpr (kTree2) m_.accept_tree(s.slot, p.n, leaf);
        } else if constexpr (requires { m_.tree_enabled(); }) {
          m_.accept_tree(s.slot, p.n, leaf == 1);
        }
      } else {
        m_.discard_suffix(s.width - p.n, s.slot);
      }
      if (!slots_[s.slot].confidence.empty()) {
        offered += s.rows - 1;
        kept += p.n - 1;
      }
      slots_[s.slot].requested = 0;
      slots_[s.slot].confidence.clear();
      slots_[s.slot].parents.clear();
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
    s.requested = count;
    count = std::min(count, int(row.ids.size()));
    for (int j = 0; j < count && j < int(row.confidence.size()); ++j)
      if (opt_.cutoff > 0 && !(row.confidence[j] >= opt_.cutoff)) count = j;
    row.ids.resize(count);
    if (row.confidence.size() > row.ids.size()) row.confidence.resize(count);
    s.confidence = std::move(row.confidence);
    // Put siblings last so every truncated prefix remains a valid chain or smaller tree.
    const int leaves = sequences == 1 ? std::min(tree_leaves(), max_width() - (count + 1)) : 0;
    if (leaves > 0) {
      int chosen[2] = {-1, -1};
      int found = 0;
      for (int k = 0; k < leaves; ++k) {
        int best = -1;
        for (int j = 0; j < count && j < int(row.alternate.size()) && j < int(s.confidence.size()); ++j) {
          if (row.alternate[j] == row.ids[j] || (k && j == chosen[0])) continue;
          if (best < 0 || s.confidence[j] < s.confidence[best]) best = j;
        }
        if (best < 0) break;
        chosen[found++] = best;
      }
      // Put the deeper fork first so TreeMask keeps the trailing segment inside row_shape 16.
      if (found == 2 && chosen[0] < chosen[1]) std::swap(chosen[0], chosen[1]);
      if (found > 0) {
        for (int i = 0; i <= count; ++i) s.parents.push_back(i - 1);
        for (int k = 0; k < found; ++k) {
          s.parents.push_back(chosen[k]);
          row.ids.push_back(row.alternate[chosen[k]]);
        }
      }
    }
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
      if constexpr (requires { m_.preview_verify(0, 0.f, std::vector<int>{}, 1); }) {
        if (single_ && !host && slots.size() > 1) {
          std::vector<int> lengths;
          int requested = 0;
          for (const auto &s : verified_) {
            lengths.push_back(s.rows);
            requested = std::max(requested, slots_[s.slot].requested);
          }
          // The engine may cap depth below the model's policy. Follow
          // its last request. Lookup can still force a wider graph.
          const int policy = depth(int(slots.size()));
          const int next = std::min(requested, policy);
          m_.preview_verify(next, opt_.cutoff, std::move(lengths), opt_.lookup ? policy + 1 : next + 1);
        }
      }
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
