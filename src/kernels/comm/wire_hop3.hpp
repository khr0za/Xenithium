#pragma once

#include <cstddef>
#include <cstdint>

#include "xenithium/kernels/comm/row_sum.hpp"
#include "xenithium/util/env.hpp"

namespace xenithium::kernels::hop3 {

inline bool compressed() { return util::env_unless_zero("XEN_WIRE_HOP3_BF16"); }

// A peer may already have sent the next parity. Counts wrap together.
constexpr bool ready(uint32_t got, uint32_t want) { return static_cast<int32_t>(got - want) >= 0; }

struct Plan {
  int rows, n, n_max, parity;
  bool bf16;

  size_t bytes() const { return static_cast<size_t>(rows) * n * (bf16 ? sizeof(uint16_t) : sizeof(float)); }
  size_t slot() const { return static_cast<size_t>(kPairRows) * n_max; }

  // OctDma allocates six FP32 slots. The first two receive alternating copies.
  // Pack in the third local slot so the MoE input may still occupy hold.
  float *receive(float *buf) const { return buf + parity * slot(); }
  float *send(float *own_buf, float *quad) const { return bf16 ? own_buf + 2 * slot() : quad; }
};

}  // namespace xenithium::kernels::hop3
