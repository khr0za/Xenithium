// Xenithium · the auto KV pool of a MoE load that sizes it before its hot experts (PoolSizing::after_experts): its pages
// from what the tightest card leaves. One rule for the load (qwen38 Model::kv_pool_pages_for) and its plan
// (memory::fit), so --plan books the pool the load allocates.
#pragma once

#include <algorithm>
#include <cstdint>

namespace xenithium::memory {

// What the pool is sized from, in KV pages of the tightest card.
struct PoolAfterExpertsRoom {
  int64_t least_pages = 0;        // the pool's least (qwen38: min(slots, 4) contexts of at most the trained length)
  int64_t one_context_pages = 0;  // one request at the max context: the smallest pool that serves every request
  int64_t all_pages = 0;          // every slot at the max context: more is never used
  int64_t beside_experts_pages = 0;  // the VRAM every routed expert, the reserve and the other parts leave
  // ... less the VRAM the step graphs recorded after the warm-up keep (the bound buckets: Model::pool_fill_keep_gib)
  int64_t beside_graphs_pages = 0;
};

struct PoolAfterExpertsPages {
  int64_t pages = 0;
  // the pool moved off its least for the step graphs' room (grown past it into the VRAM the graphs leave, or under it
  // to leave that VRAM): the graphs take that room, so a plan counts it
  bool keeps_graph_room = false;
};

// While some experts stay cold beside the least pool, the pool keeps its least and the experts take the rest (each GiB
// of pool would be ~800 experts read over PCIe). Once every expert is hot beside the least, the pool takes what the
// experts and the step graphs leave, at most every slot's context, at least one context: under the least when the
// graphs' room does not fit beside it. Why: a pool held at its least took the bound-bucket graphs' VRAM (Qwen4-35B-A3B
// on two B70s at a 1,048,576-token context: 0.08 GiB free after the load, the step graphs re-recorded as they were
// evicted; with the graphs' room kept, a 3 % smaller pool, one-stream decode was about 11 % faster).
[[nodiscard]] constexpr PoolAfterExpertsPages pool_after_experts(const PoolAfterExpertsRoom &r) {
  if (r.beside_experts_pages < r.least_pages) return {.pages = r.least_pages, .keeps_graph_room = false};
  const int64_t pages = std::clamp(r.beside_graphs_pages, r.one_context_pages, r.all_pages);
  return {.pages = pages, .keeps_graph_room = pages != r.least_pages && pages <= r.beside_graphs_pages};
}

}  // namespace xenithium::memory
