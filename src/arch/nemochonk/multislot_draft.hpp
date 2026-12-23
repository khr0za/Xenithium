// Changed by khr0za.
#pragma once
// B-Line v1.4.3 Lane D (#72): Pure-host policy & chunking helpers for shared multi-slot speculative drafting.
// Zero GPU/SYCL dependencies so both TpModel and host unit tests share the exact same invariants.

#include "xenithium/arch/nemochonk/arch.hpp"
#include <algorithm>
#include <cstdint>
#include <vector>

namespace xenithium::arch::nemochonk {

inline constexpr int kMaxMultiVerifyRows = kGpuSampleMaxRows; // 16 rows (GpuSampler + GDP tape + DFlash + k_ep_call16)

// Adaptive per-slot draft depth for concurrent multi-slot speculative decoding (#72).
// - C == 1: untouched at base_depth (preserves single-slot SYCL graph fast path).
// - C >= 2: caps depth so C * (1 + depth) <= multi_row_cap (default 16).
// - multi_row_cap <= 0: disables multi-slot drafting (forces plain 1-row fallback for A/B testing).
inline int multi_slot_draft_depth(int base_depth, int sequences, int num_slots,
                                  int multi_row_cap = kMaxMultiVerifyRows) {
  if (base_depth <= 0 || sequences < 1)
    return 0;
  if (sequences == 1)
    return base_depth;
  if (multi_row_cap <= 0 || sequences > num_slots || sequences > kMaxSlots || sequences > multi_row_cap)
    return 0;
  const int cap_d = (multi_row_cap / sequences) - 1;
  return std::max(0, std::min(base_depth, cap_d));
}

struct DFlashBatchChunk {
  std::vector<int> seg_idx; // indices into the caller's segment arrays
  int ctx_rows = 0;         // max keep[s] over seg_idx (passed as ctx_rows to DFlash::pass)
};

// Partition a group of segments sharing the same block_rows (0 for context-only, 2..row_cap for drafting)
// into minimal DFlash::pass chunks that strictly satisfy all DFlash::pass preconditions:
//   1) chunk.size() <= max_segs
//   2) chunk.size() * ctx_rows <= row_cap
//   3) block_rows == 0 || chunk.size() * block_rows <= row_cap
//   4) For every s in chunk: p0[s] + ctx_rows <= ctx
//      and (block_rows == 0 || p0[s] + keep[s] + block_rows <= ctx)
// Precondition on caller: every s in group satisfies p0[s] + keep[s] <= ctx
// and (block_rows == 0 || p0[s] + keep[s] + block_rows <= ctx).
inline std::vector<DFlashBatchChunk> plan_dflash_chunks(const std::vector<int> &group,
                                                        const std::vector<int> &p0,
                                                        const std::vector<int> &keep,
                                                        int block_rows, int ctx,
                                                        int row_cap = kMaxMultiVerifyRows,
                                                        int max_segs = 64) {
  std::vector<DFlashBatchChunk> chunks;
  if (group.empty())
    return chunks;
  const int max_by_block = (block_rows > 0) ? std::max(1, row_cap / block_rows) : max_segs;
  const int seg_limit = std::max(1, std::min(max_segs, max_by_block));

  DFlashBatchChunk cur;
  for (int s : group) {
    const int k_s = keep[static_cast<size_t>(s)];
    const int cand_n = static_cast<int>(cur.seg_idx.size()) + 1;
    const int cand_r = std::max(cur.ctx_rows, k_s);
    bool fits = !cur.seg_idx.empty() && cand_n <= seg_limit && cand_n * cand_r <= row_cap;
    if (fits) {
      if (p0[static_cast<size_t>(s)] + cand_r > ctx ||
          (block_rows > 0 && p0[static_cast<size_t>(s)] + k_s + block_rows > ctx))
        fits = false;
      else if (cand_r > cur.ctx_rows) {
        for (int prev : cur.seg_idx) {
          if (p0[static_cast<size_t>(prev)] + cand_r > ctx) {
            fits = false;
            break;
          }
        }
      }
    }
    if (fits) {
      cur.seg_idx.push_back(s);
      cur.ctx_rows = cand_r;
    } else {
      if (!cur.seg_idx.empty())
        chunks.push_back(std::move(cur));
      cur = DFlashBatchChunk{{s}, k_s};
    }
  }
  if (!cur.seg_idx.empty())
    chunks.push_back(std::move(cur));
  return chunks;
}

// Lossless 60-bit signature encoding (n_segs, seg_slot[0..n-1] in 0..7, seg_rows[0..n-1] in 1..16)
// for multi-slot verify SYCL graph keys.
inline uint64_t pack_slot_rows_sig(const int *seg_slot, const int *seg_rows, int n_segs) {
  uint64_t sig = static_cast<uint64_t>(n_segs & 0xF) << 60;
  for (int k = 0; k < n_segs && k < kMaxSlots; ++k) {
    const uint64_t entry = (static_cast<uint64_t>(seg_slot[k] & 0x7) << 4) |
                           static_cast<uint64_t>((seg_rows[k] - 1) & 0xF);
    sig |= (entry << (k * 7));
  }
  return sig;
}

} // namespace xenithium::arch::nemochonk
