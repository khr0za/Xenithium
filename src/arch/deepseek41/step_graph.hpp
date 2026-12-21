#pragma once

#include <algorithm>
#include <cstdint>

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

// A padded row would update a real slot's CSA state. Keep exact row counts
// and separate a chain of tokens from the same number of independent slots.
struct StepGraphKey {
  static constexpr int max_rows = kernels::kStepRows32;
  static constexpr int widths = DSpark::max_depth + 4;
  static constexpr int tree_shapes = DSpark::max_depth * (DSpark::max_depth + 1);
  static constexpr int buckets = (widths + tree_shapes) * max_rows;
  int rows, seg_rows;
  int64_t bound;
  int pair, moe;
  int ancestors = 0, ancestors2 = 0;

  static constexpr StepGraphKey make(int rows, int seg_rows, int64_t need, int64_t cap, int pair, int moe) {
    int64_t bound = 1024;
    while (bound < need) bound *= 2;
    return {rows, seg_rows, std::min(bound, cap), pair, moe};
  }

  constexpr int bucket() const {
    const int tree = ancestors ? widths + ancestors2 * DSpark::max_depth + ancestors - 1 : seg_rows;
    return rows - 1 + tree * max_rows;
  }
  bool operator==(const StepGraphKey &) const = default;
};

}  // namespace xenithium::arch::deepseek41
