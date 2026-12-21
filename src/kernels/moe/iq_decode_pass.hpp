// Xenithium · IQ decode masks and signed DPAS tile layout.
#pragma once

#include "xenithium/kernels/moe/moe_iq.hpp"

namespace xenithium::kernels::iqk {

// Four rows leave room for the eight independent group accumulators.
inline constexpr int iq_decode_width(int left, bool row2 = true) {
  return iq_pass_rows_n(left, 4, row2);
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

// B is VNNI packed. Each dword holds four consecutive signed weights.
inline constexpr int iq_dpas_index(int col, int word) { return word * 16 + col; }

}  // namespace xenithium::kernels::iqk
