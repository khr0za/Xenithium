#pragma once
// EXPERIMENT: XEN_DEC_AB, a sum of 1 upstream's dense GEMM kernels, 2 upstream's automatic k split only, 4 upstream's FP8 decode pair,
// 16 device memory resident from its allocation.
#include "xenithium/util/env.hpp"
namespace xenithium::util {
[[nodiscard]] inline bool dec_ab(int bit) {
  static const int on = env_int_or("XEN_DEC_AB", 0);
  return (on & bit) != 0;
}
}  // namespace xenithium::util
