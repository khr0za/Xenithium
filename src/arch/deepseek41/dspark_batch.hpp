#pragma once

#include <cstdint>
#include <vector>

namespace xenithium::arch::deepseek41 {

// Socket one owns the first request on TP8. The mapping is stable when
// active slots enter, leave or change order during verification.
constexpr int draft_socket(bool split, int slot) { return split ? 1 - (slot & 1) : 0; }

// The 32-row head limit applies independently on each socket.
inline int draft_span(bool split, const int *slots, int count, int capacity) {
  int used[2]{};
  for (int i = 0; i < count; ++i)
    if (++used[draft_socket(split, slots[i])] > capacity) return i;
  return count;
}

struct DraftRow {
  std::vector<int32_t> ids, alternate;
  std::vector<float> confidence;
};

}  // namespace xenithium::arch::deepseek41
