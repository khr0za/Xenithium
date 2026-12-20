#pragma once

#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <stdexcept>

namespace xenithium::arch::deepseek4 {

inline constexpr int kBatchSlots = 16;
inline constexpr int kPromptRows = 128;

struct StepRow {
  int slot, pos, token;
};

struct Batch {
  std::array<int, kBatchSlots> positions{};
  int slots;
  int capacity;
  int64_t vocab;

  void check(int slot) const {
    if (slot < 0 || slot >= slots) throw std::invalid_argument("deepseek4: slot outside active range");
  }

  // A prompt or verify chain advances one slot by n tokens. Decode advances n distinct slots once.
  // Validate the entire batch before any queue can write to the cache.
  int prepare(StepRow *meta, const int *ids, const int32_t *tokens, int n, bool contiguous, int rows) const {
    if (!ids || !tokens || n < 1 || n > (contiguous ? kPromptRows : slots) || rows < n || rows > kPromptRows)
      throw std::invalid_argument("deepseek4: invalid batch");
    unsigned used = 0;
    int need = 0;
    for (int i = 0; i < n; ++i) {
      const int slot = ids[contiguous ? 0 : i];
      check(slot);
      if (!contiguous && (used & (1u << slot))) throw std::invalid_argument("deepseek4: duplicate decode slot");
      used |= 1u << slot;
      const int pos = positions[slot] + (contiguous ? i : 0);
      if (pos >= capacity) throw std::runtime_error("deepseek4: step exceeds slot context");
      if (tokens[i] < 0 || tokens[i] >= vocab) throw std::invalid_argument("deepseek4: token outside vocabulary");
      meta[i] = {slot, pos, tokens[i]};
      need = std::max(need, pos + 1);
    }
    std::fill(meta + n, meta + rows, StepRow{-1, 0, 0});
    return need;
  }

  // Rejected compressed blocks become inaccessible through block_count.
  // The next chain overwrites them before they become visible again.
  int rewind(int rejected, int margin) {
    if (slots != 1 || rejected < 0 || rejected > margin || rejected > positions[0])
      throw std::invalid_argument("deepseek4: invalid speculative suffix");
    return positions[0] -= rejected;
  }

  void commit(const StepRow *meta, int n) {
    for (int i = 0; i < n; ++i) positions[meta[i].slot] = meta[i].pos + 1;
  }
};

constexpr int decode_bucket(int n) { return static_cast<int>(std::bit_ceil(static_cast<unsigned>(n))); }

// Up to 2,048 tokens every CSA block fits in the 512-entry selection.
// Grow a recording geometrically after that, never past the allocated cache.
constexpr int graph_bound(int need, int capacity) {
  return std::min(capacity, std::max(2048, decode_bucket(need)));
}

}  // namespace xenithium::arch::deepseek4
