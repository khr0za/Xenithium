// Xenithium · IQ decode masks and signed DPAS tile layout.
#pragma once

#include "xenithium/kernels/moe/moe_iq.hpp"

namespace xenithium::kernels::iqk {

// Four rows leave room for the eight independent group accumulators.
inline constexpr int iq_decode_width(int left, bool row2 = true) {
  return iq_pass_rows_n(left, 4, row2);
}

// Adaptive pass width up to max_mr (8 for WideIqGroupedK at 0-byte 128-GRF spill).
inline constexpr int iq_decode_width_mr(int left, int max_mr = 8, bool row2 = true) {
  if (left <= 1) return 1;
  if (row2 && left == 2) return 2;
  if (max_mr >= 8 && left >= 5) return 8;
  return 4;
}

// Inactive lanes repeat the last live row for loads only. The caller masks stores.
template <int MR>
inline void iq_next_rows(uint32_t &mm, int (&row)[MR]) {
  int last = 0;
#ifdef __SYCL_DEVICE_ONLY__
#pragma unroll
#endif
  for (int i = 0; i < MR; ++i) {
    last = mm ? __builtin_ctz(mm) : last;
    row[i] = last;
    mm &= mm - 1u;
  }
}

// Extract the next MR live row indices from a 64-bit mask (lo = rows 0..31, hi = rows 32..63).
// Inactive tail lanes repeat the last live row for loads only. The caller masks stores.
template <int MR>
inline void iq_next_rows64(uint32_t &lo, uint32_t &hi, int (&row)[MR]) {
  int last = 0;
#ifdef __SYCL_DEVICE_ONLY__
#pragma unroll
#endif
  for (int i = 0; i < MR; ++i) {
    const bool in_lo = lo != 0u;
    const bool more = in_lo || hi != 0u;
    const int at = in_lo ? __builtin_ctz(lo) : 32 + __builtin_ctz(hi | 0x80000000u);
    last = more ? at : last;
    row[i] = last;
    lo &= lo - 1u;
    hi &= in_lo ? hi : hi - 1u;
  }
}

// Persistent work-stealing (pk_moe) work-group cap for 32-core Xe2 (B70).
// Keeps resident threads near target_threads to saturate Xe-cores while collapsing imbalanced tails.
inline constexpr int iq_pk_wg_count(int max_tasks, int items_per_wg, int target_threads = 2560) {
  if (max_tasks <= 0) return 1;
  const int safe_items = items_per_wg > 0 ? items_per_wg : 1;
  const int cap = (target_threads + safe_items - 1) / safe_items;
  const int capped = cap > 1 ? cap : 1;
  return max_tasks < capped ? max_tasks : capped;
}

// Down output-tile groups per work-stealing task: 2 tiles (512 cols) at R >= 16 halves prologue work.
inline constexpr int iq_pk_down_tiles_per_task(int rows, int wg_tiles) {
  return (rows >= 16 && wg_tiles > 0 && (wg_tiles % 2) == 0) ? 2 : 1;
}

// Layout gate for fused SwiGLU -> INT8 down prologue (raw bf16 gate|up in sc.h, cooperative SLM quant).
inline constexpr bool iq_swiglu_down_fused_ok(int cards, IqType gu, IqType dn, int dn_nb, int hidden, int inter_c,
                                              int hoff, int dn_k, int hw, int max_s = 16) {
  if (cards != 4 && cards != 8) return false;
  if (gu != IqType::iq1_s && gu != IqType::iq2_xxs) return false;
  if (dn != IqType::iq1_s && dn != IqType::iq2_xxs) return false;
  if (dn_nb != 2 && dn_nb != 3) return false;
  if (hidden <= 0 || (hidden % 512) != 0 || hidden / 512 > max_s) return false;
  if (inter_c <= 0 || (inter_c % 32) != 0 || hoff < 0 || (hoff % 32) != 0 || hoff + inter_c > dn_k) return false;
  return 2 * inter_c <= hw;
}

// B is VNNI packed. Each dword holds four consecutive signed weights.
inline constexpr int iq_dpas_index(int col, int word) { return word * 16 + col; }

}  // namespace xenithium::kernels::iqk
