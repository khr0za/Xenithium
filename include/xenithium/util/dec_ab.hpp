#pragma once
// EXPERIMENT: XEN_DEC_AB, a sum of 1 dense GEMM weights through L2, 2 group-32 int8 GEMM weights through L2 (steps of 1-8 rows).
#include "xenithium/util/env.hpp"
namespace xenithium::util {
[[nodiscard]] inline bool dec_ab(int bit) {
  static const int on = env_int_or("XEN_DEC_AB", 0);
  return (on & bit) != 0;
}
}  // namespace xenithium::util
