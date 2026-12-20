#pragma once

#include <cstddef>
#include <cstdint>

#include "xenithium/kernels/comm/row_sum.hpp"
#include "xenithium/util/env.hpp"

namespace xenithium::kernels::hop3 {

enum class Format { fp32, bf16, i8 };

inline Format format() {
  if (util::env_is_one("XEN_WIRE_HOP3_INT8")) return Format::i8;
  return util::env_unless_zero("XEN_WIRE_HOP3_BF16") ? Format::bf16 : Format::fp32;
}

constexpr float row_scale(float amax) { return amax > 0.f ? amax * (1.f / 127.f) : 1.f; }

// A peer may already have sent the next parity. Counts wrap together.
constexpr bool ready(uint32_t got, uint32_t want) { return static_cast<int32_t>(got - want) >= 0; }

struct Plan {
  int rows, n, n_max, parity;
  Format format;

  size_t elements() const { return static_cast<size_t>(rows) * n; }
  size_t bytes() const {
    if (format == Format::i8) return elements() + rows * sizeof(float);
    return elements() * (format == Format::bf16 ? sizeof(uint16_t) : sizeof(float));
  }
  size_t slot() const { return static_cast<size_t>(kPairRows) * n_max; }

  // Keep the codes contiguous and aligned. Append one FP32 scale per row.
  template <typename Float>
  Float *scales(Float *payload) const { return payload + elements() / sizeof(float); }

  // OctDma allocates six FP32 slots. The first two receive alternating copies.
  // Pack in the third local slot so the MoE input may still occupy hold.
  float *receive(float *buf) const { return buf + parity * slot(); }
  float *send(float *own_buf, float *quad) const { return format == Format::fp32 ? quad : own_buf + 2 * slot(); }
};

}  // namespace xenithium::kernels::hop3
