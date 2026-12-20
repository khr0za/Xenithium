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

// A padded row would update a real slot's CSA state. Keep exact row counts
// and separate a chain of tokens from the same number of independent slots.
struct StepGraphKey {
  static constexpr int max_rows = kernels::kStepRows32;
  static constexpr int buckets = (DSpark::max_depth + 2) * max_rows;
  int rows, seg_rows;
  int64_t bound;
  int pair, moe;

  static constexpr StepGraphKey make(int rows, int seg_rows, int64_t need, int64_t cap, int pair, int moe) {
    int64_t bound = 1024;
    while (bound < need) bound *= 2;
    return {rows, seg_rows, std::min(bound, cap), pair, moe};
  }

  constexpr int bucket() const { return rows - 1 + seg_rows * max_rows; }
  bool operator==(const StepGraphKey &) const = default;
};

}  // namespace xenithium::arch::deepseek41
