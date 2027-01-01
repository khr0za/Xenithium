// Private bridge between the host table and the per-card Engram launches.
// The model drains the previous step before reusing its pinned rows. Graph
// replay still calls EngramTable::start, but does not call engram_add again.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <vector>

#if defined(__linux__)
#include <linux/mempolicy.h>
#include <sys/syscall.h>
#include <unistd.h>
#endif

namespace xenithium::arch::deepseek41 {

inline constexpr int moe_global_card(int rank, bool second_stage) {
  return rank + (second_stage ? 4 : 0);
}

inline constexpr int moe_shard_rank(int card, int cards) {
  return cards == 4 && card >= 4 && card < 8 ? card - 4 : card;
}

// Each socket supplies the cores for one group of four global cards.
inline std::vector<int> moe_card_cores(const std::vector<int> (&cores)[2], int card, int threads) {
  const auto begin = cores[card / 4].begin() + (card % 4) * threads;
  return {begin, begin + threads};
}

// A sampled slot requires the exact screened values. A greedy host
// request (for example, logprobs) can still fetch them on demand.
inline bool head_needs_candidates(const auto &slots, int segments, auto slot_at) {
  for (int i = 0; i < segments; ++i) {
    const int slot = slot_at(i);
    if (slot < 0) continue;  // masked window row
    if (static_cast<size_t>(slot) >= slots.size() || slots[slot].inv_temp > 0.f) return true;
  }
  return false;
}

// Like the sampling parameters, the decision belongs to the submission thread.
inline thread_local bool copy_head_candidates = true;

}  // namespace xenithium::arch::deepseek41

namespace xenithium::arch::deepseek41::engram {

// Up to this many rows, layer 0 runs while the host decodes the step's table rows.
inline constexpr int overlap_rows = 64;

// Submit the independent layers first. Only the host must wait for
// the gather. In-order queues keep the two device graphs in sequence.
inline void replay(bool pending, auto submit_prefix, auto finish, auto submit_rest) {
  if (pending) {
    submit_prefix();
    finish();
  }
  submit_rest();
}

inline constexpr int max_rows = 64, width = 6144, outputs = 25600;
inline constexpr int tile = 16;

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

namespace xenithium::arch::common {

// Each layer has one stride. A prefix by reads per byte therefore keeps the most
// frequent experts in each layer. The cold readers reuse the same scores.
inline std::vector<size_t> iq_ranked_hot(const std::vector<size_t> &blob_bytes, int experts, int cards, uint64_t cap,
                                         const std::vector<double> &rank, int first, int end, std::vector<double> &scores,
                                         int gap_first = 0, int gap_end = 0) {
  scores.assign(rank.size(), 0);
  std::vector<size_t> order;
  order.reserve(static_cast<size_t>(end - first) * experts);
  for (size_t i = static_cast<size_t>(first) * experts; i < static_cast<size_t>(end) * experts; ++i) {
    if (const int m = static_cast<int>(i / experts); gap_first <= m && m < gap_end) continue;
    const double score = rank[i] / (static_cast<double>(cards) * blob_bytes[i / experts]);
    scores[i] = score == score ? score : -std::numeric_limits<double>::infinity();
    order.push_back(i);
  }
  // The global index breaks ties by layer, then expert ID.
  std::sort(order.begin(), order.end(), [&](size_t a, size_t b) { return scores[a] != scores[b] ? scores[a] > scores[b] : a < b; });
  size_t count = 0;
  for (size_t i : order) {
    const size_t bytes = blob_bytes[i / experts];
    if (bytes > cap) break;
    cap -= bytes;
    ++count;
  }
  order.resize(count);
  return order;
}

}  // namespace xenithium::arch::common
