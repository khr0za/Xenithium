// Private bridge between the host table and the per-card Engram launches.
// The model drains the previous step before reusing its pinned rows. Graph
// replay still calls EngramTable::start, but does not call engram_add again.
#pragma once

#include <cstdint>
#include <memory>

namespace xenithium::arch::deepseek41::engram {

inline constexpr int max_rows = 32, width = 6144, outputs = 25600;
inline constexpr int quad = 4, tile = 16;
inline constexpr int shard_cols = outputs / quad;
inline constexpr int shard_begin(int rank) { return rank % quad * shard_cols; }

// Dense packing interleaves the 16 output lanes of each pair of input codes.
inline constexpr int pair_offset(int n, int col, int k) {
  return (k / 128 * n + col) * 128 + k % 128 * tile;
}

struct Buffers {
  virtual ~Buffers() = default;
  virtual void reset() = 0;
  virtual void publish(int rows) = 0;
  float *kv = nullptr;
};

struct Step {
  virtual ~Step() = default;
  virtual void begin(const int64_t *ids, int rows) = 0;
  // The first card supplies a copy of its packed int8 weights and scales.
  virtual void bind(const int8_t *packed, const float *scale, int n) = 0;
  std::unique_ptr<Buffers> buffers;
  uint64_t generation = 0;
  int rows = 0;
  bool cpu = false;
};

// Weak so a change of submission thread cannot extend the table or its mmap.
inline thread_local std::weak_ptr<Step> current;
inline thread_local uint64_t generation = 0;

std::shared_ptr<Step> make_step(const uint8_t *mapped, bool cpu);

}  // namespace xenithium::arch::deepseek41::engram
