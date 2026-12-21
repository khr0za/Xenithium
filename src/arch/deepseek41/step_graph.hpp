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

// A compact tree has a chain followed by one sibling leaf. Represent
// its ancestor mask as two causal segments only inside CSA. Both start
// at the same RoPE position, but the second writes a private cache.
struct TreeMask {
  int chain, ancestors;
  int attention_rows() const { return chain + ancestors + 1; }
  void records(int32_t *seg, int shadow) const {
    seg[kernels::kSegRec + kernels::kSegPos] = seg[kernels::kSegPos];
    seg[kernels::kSegRec + kernels::kSegSlot] = shadow;
  }

  template<class Queue, class T>
  void expand(Queue &q, T *x, int hidden) const {
    q.memcpy(x + (chain + ancestors) * hidden, x + chain * hidden, hidden * sizeof(T));
    q.memcpy(x + chain * hidden, x, ancestors * hidden * sizeof(T));
  }
  template<class Queue, class T>
  void compact(Queue &q, T *y, int hidden) const {
    q.memcpy(y + chain * hidden, y + (chain + ancestors) * hidden, hidden * sizeof(T));
  }
};

// A padded row would update a real slot's CSA state. Keep exact row counts
// and separate a chain of tokens from the same number of independent slots.
struct StepGraphKey {
  static constexpr int max_rows = kernels::kStepRows32;
  static constexpr int widths = DSpark::max_depth + 3;
  static constexpr int buckets = (widths + DSpark::max_depth) * max_rows;
  int rows, seg_rows;
  int64_t bound;
  int pair, moe;
  int ancestors = 0;

  static constexpr StepGraphKey make(int rows, int seg_rows, int64_t need, int64_t cap, int pair, int moe) {
    int64_t bound = 1024;
    while (bound < need) bound *= 2;
    return {rows, seg_rows, std::min(bound, cap), pair, moe};
  }

  constexpr int bucket() const { return rows - 1 + (ancestors ? widths + ancestors - 1 : seg_rows) * max_rows; }
  bool operator==(const StepGraphKey &) const = default;
};

}  // namespace xenithium::arch::deepseek41
