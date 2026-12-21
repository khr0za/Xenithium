#pragma once

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <vector>

#include "xenithium/arch/deepseek41/dspark.hpp"
#include "xenithium/kernels/rows.hpp"

namespace xenithium::arch::deepseek41 {

// Refresh the pinned records on every step, including cache hits. CSA
// needs a grid at least as large as the batch even at position zero.
inline int64_t stage_segments(int32_t *records, const int64_t *positions, const int *slots, int rows, int seg_rows) {
  int64_t need = rows;
  const int span = seg_rows ? seg_rows : rows;
  const int count = rows / span;
  for (int i = 0; i < count; ++i) {
    const int slot = slots[i];
    auto *rec = records + i * kernels::kSegRec;
    rec[kernels::kSegPos] = static_cast<int32_t>(positions[slot]);
    rec[kernels::kSegSlot] = slot;
    need = std::max(need, positions[slot] + span);
  }
  return need;
}

// A compact tree has a chain followed by one or two sibling leaves.
// Represent each leaf's ancestor mask as a separate causal segment inside
// CSA. All segments start at the same RoPE position with private KV slots.
struct TreeMask {
  int chain, ancestors, ancestors2 = 0;
  int leaves() const { return ancestors2 ? 2 : 1; }
  int seg_count() const { return ancestors2 ? 3 : 2; }
  int compact_rows() const { return chain + leaves(); }
  int attention_rows() const { return ancestors2 ? 2 * chain + ancestors2 + 1 : chain + ancestors + 1; }
  void records(int32_t *seg, int shadow, int shadow2 = -1) const {
    seg[kernels::kSegRec + kernels::kSegPos] = seg[kernels::kSegPos];
    seg[kernels::kSegRec + kernels::kSegSlot] = shadow;
    if (ancestors2) {
      seg[2 * kernels::kSegRec + kernels::kSegPos] = seg[kernels::kSegPos];
      seg[2 * kernels::kSegRec + kernels::kSegSlot] = shadow2 >= 0 ? shadow2 : shadow + 1;
    }
  }

  template<class Queue, class T>
  void expand(Queue &q, T *x, int hidden) const {
    if (ancestors2) q.memcpy(x + (2 * chain + ancestors2) * hidden, x + (chain + 1) * hidden, hidden * sizeof(T));
    q.memcpy(x + (chain + ancestors) * hidden, x + chain * hidden, hidden * sizeof(T));
    q.memcpy(x + chain * hidden, x, ancestors * hidden * sizeof(T));
    if (ancestors2) {
      if (ancestors + 1 < chain)
        q.memcpy(x + (chain + ancestors + 1) * hidden, x + (ancestors + 1) * hidden,
                 (chain - ancestors - 1) * hidden * sizeof(T));
      q.memcpy(x + 2 * chain * hidden, x, ancestors2 * hidden * sizeof(T));
    }
  }
  template<class Queue, class T>
  void compact(Queue &q, T *y, int hidden) const {
    q.memcpy(y + chain * hidden, y + (chain + ancestors) * hidden, hidden * sizeof(T));
    if (ancestors2) q.memcpy(y + (chain + 1) * hidden, y + (2 * chain + ancestors2) * hidden, hidden * sizeof(T));
  }
};

// Native causal ancestor bitmask descriptor for compact tree verification
// (R <= 64, including 16-node Markov trees). Bit j of tree_mask[r] is 1 iff
// node j is an ancestor of node r or j == r. Requires zero ancestor
// duplication and zero shadow KV slots in CSA.
struct NativeTreeMask {
  static constexpr int kMaxNodes = 64;
  static constexpr int kMarkovTreeMax = 16;

  int rows = 0;
  int max_depth = 0;
  uint64_t tree_mask[kMaxNodes]{};
  int8_t parent[kMaxNodes]{};
  int8_t depth[kMaxNodes]{};
  uint64_t dd_tree_word = 0;

  constexpr int attention_rows() const { return rows; }
  constexpr int shadow_slots() const { return 0; }
  constexpr bool attends(int q_row, int k_row) const {
    return q_row >= 0 && q_row < rows && k_row >= 0 && k_row < rows &&
           (((tree_mask[q_row] >> static_cast<unsigned>(k_row)) & 1ull) != 0ull);
  }
  constexpr bool is_chain() const {
    for (int r = 1; r < rows; ++r)
      if (parent[r] != r - 1) return false;
    return true;
  }
  constexpr uint64_t signature() const {
    if (rows <= 1 || is_chain()) return 0;
    uint64_t h = 14695981039346656037ull ^ static_cast<uint64_t>(rows);
    for (int r = 0; r < rows; ++r) {
      h ^= tree_mask[r];
      h *= 1099511628211ull;
    }
    return h ? h : 1ull;
  }
  void write_segment_tree_word(int32_t *seg) const {
    kernels::rec_word_set(seg, kernels::kSegTree, kernels::kSegTreeHi, dd_tree_word);
  }
  template <class Int>
  static void build_unchecked(const Int *par, int n, NativeTreeMask &out) {
    out = {};
    if (n < 1) return;
    if (n > kMaxNodes) n = kMaxNodes;
    out.rows = n;
    out.parent[0] = -1;
    out.depth[0] = 0;
    out.tree_mask[0] = 1ull;
    bool chain = true;
    int max_d = 0;
    for (int r = 1; r < n; ++r) {
      int p = static_cast<int>(par[r]);
      if (p < 0 || p >= r) p = r - 1;
      out.parent[r] = static_cast<int8_t>(p);
      const int d = static_cast<int>(out.depth[p]) + 1;
      out.depth[r] = static_cast<int8_t>(d);
      if (d > max_d) max_d = d;
      out.tree_mask[r] = out.tree_mask[p] | (1ull << static_cast<unsigned>(r));
      chain &= (p == r - 1);
    }
    out.max_depth = max_d;
    if (!chain && n <= kernels::kTreeRows) {
      uint64_t w = kernels::kTreeFlag;
      for (int r = 1; r < n; ++r) w |= static_cast<uint64_t>(out.parent[r]) << (4 * r);
      out.dd_tree_word = w;
    }
  }
  template <class Int>
  static NativeTreeMask from_parents(const Int *par, int n) {
    if (!par || n < 1 || n > kMaxNodes || static_cast<int>(par[0]) != -1)
      throw std::invalid_argument("DSpark invalid native tree root or size");
    for (int r = 1; r < n; ++r) {
      const int p = static_cast<int>(par[r]);
      if (p < 0 || p >= r) throw std::invalid_argument("DSpark invalid native tree parent");
    }
    NativeTreeMask out;
    build_unchecked(par, n, out);
    return out;
  }
  std::vector<int> path_to(int node) const {
    if (node < 0 || node >= rows) throw std::invalid_argument("DSpark native tree node out of range");
    std::vector<int> path;
    for (int cur = node; cur >= 0; cur = parent[cur]) path.push_back(cur);
    std::reverse(path.begin(), path.end());
    return path;
  }
};

// A padded row would update a real slot's CSA state. Keep exact row counts
// and separate a chain of tokens from the same number of independent slots.
struct StepGraphKey {
  static constexpr int max_rows = kernels::kStepRows64;
  static constexpr int widths = DSpark::max_depth + 4;
  static constexpr int tree_shapes = DSpark::max_depth * (DSpark::max_depth + 1);
  static constexpr int native_tree_slot = widths + tree_shapes;
  static constexpr int first_bound = 1024, bound_slots = 6;
  static constexpr int buckets = (native_tree_slot + 1) * bound_slots * max_rows;
  int rows, seg_rows;
  int64_t bound;
  int pair, moe;
  int ancestors = 0, ancestors2 = 0;
  bool native_tree = false;

  static constexpr StepGraphKey make(int rows, int seg_rows, int64_t need, int64_t cap, int pair, int moe) {
    int64_t bound = first_bound;
    while (bound < need) bound *= 2;
    return {rows, seg_rows, std::min(bound, cap), pair, moe};
  }
  static constexpr StepGraphKey make_native_tree(int rows, int64_t need, int64_t cap, int pair, int moe) {
    auto key = make(rows, 0, need, cap, pair, moe);
    key.native_tree = true;
    return key;
  }

  // Keep each power of two through 16K resident. Larger bounds share
  // the last slot, with the full key still checked before replay.
  constexpr int bound_slot() const {
    for (int slot = 0; slot < bound_slots - 1; ++slot)
      if (bound <= (first_bound << slot)) return slot;
    return bound_slots - 1;
  }

  constexpr int bucket() const {
    const int tree = ancestors ? widths + ancestors2 * DSpark::max_depth + ancestors - 1
                               : (native_tree ? native_tree_slot : seg_rows);
    return rows - 1 + (tree * bound_slots + bound_slot()) * max_rows;
  }
  bool operator==(const StepGraphKey &) const = default;
};

}  // namespace xenithium::arch::deepseek41
