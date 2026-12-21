// Private bridge between the host table and the per-card Engram launches.
// The model drains the previous step before reusing its pinned rows. Graph
// replay still calls EngramTable::start, but does not call engram_add again.
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

#if defined(__linux__)
#include <linux/mempolicy.h>
#include <sys/syscall.h>
#include <unistd.h>
#endif

namespace xenithium::arch::deepseek41::engram {

inline constexpr int max_rows = 64, width = 6144, outputs = 25600;
inline constexpr int quad = 4, tile = 16;
inline constexpr int shard_cols = outputs / quad;
inline constexpr int shard_begin(int rank) { return rank % quad * shard_cols; }

// Dense packing interleaves the 16 output lanes of each pair of input codes.
inline constexpr int pair_offset(int n, int col, int k) {
  return (k / 128 * n + col) * 128 + k % 128 * tile;
}

// Binds a host memory range to a single Linux NUMA node via MPOL_BIND.
// Returns true on success; false when unsupported or denied (caller keeps working).
inline bool bind_numa_node(void *ptr, size_t bytes, int node, unsigned flags = 0u) {
#if defined(__linux__) && defined(SYS_mbind)
  if (!ptr || bytes == 0 || node < 0 || node >= static_cast<int>(sizeof(unsigned long) * 8 - 1)) return false;
  const unsigned long mask = 1ul << static_cast<unsigned>(node);
  const unsigned long maxnode = static_cast<unsigned long>(sizeof(unsigned long) * 8);
  return ::syscall(SYS_mbind, ptr, bytes, MPOL_BIND, &mask, maxnode, flags) == 0;
#else
  (void)ptr;
  (void)bytes;
  (void)node;
  (void)flags;
  return false;
#endif
}

struct Buffers {
  virtual ~Buffers() = default;
  virtual void reset() = 0;
  virtual void publish(int rows) = 0;
  float *kv = nullptr;
  float *kv_node1 = nullptr;  // optional Socket 1 local replica for TP8 cards 4..7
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
  bool numa_dup = false;
  int numa_node0 = 0;
  int numa_node1 = -1;
};

// Weak so a change of submission thread cannot extend the table or its mmap.
inline thread_local std::weak_ptr<Step> current;
inline thread_local uint64_t generation = 0;

std::shared_ptr<Step> make_step(const uint8_t *mapped, bool cpu, uint8_t format_id = 0);
std::shared_ptr<Step> make_step(const uint8_t *mapped_node0, const uint8_t *mapped_node1, int node0, int node1,
                                std::vector<int> cpu_to_node, bool cpu, uint8_t format_id = 0);

}  // namespace xenithium::arch::deepseek41::engram
