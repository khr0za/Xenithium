#pragma once

#include <cstddef>
#include <cstdint>

#include "xenithium/kernels/comm/row_sum.hpp"
#include "xenithium/util/env.hpp"

namespace xenithium::kernels::hop3 {

enum class Format { fp32, bf16, i8 };

struct Policy {
  bool int8 = util::env_is_one("XEN_WIRE_HOP3_INT8");
  int min_rows = util::env_int_or("XEN_WIRE_HOP3_INT8_MIN_ROWS", 4);
  Format fallback = util::env_unless_zero("XEN_WIRE_HOP3_BF16") ? Format::bf16 : Format::fp32;

  Format format(int rows) const { return int8 && rows >= min_rows ? Format::i8 : fallback; }
};

constexpr float row_scale(float amax) { return amax > 0.f ? amax * (1.f / 127.f) : 1.f; }

// A peer may already have sent the next parity. Counts wrap together.
constexpr bool ready(uint32_t got, uint32_t want) { return static_cast<int32_t>(got - want) >= 0; }

struct Plan {
  int rows, n, n_max, parity;
  Format format;
  int token_width = n;

  size_t elements() const { return static_cast<size_t>(rows) * n; }
  int tokens() const { return rows * (n / token_width); }
  uint32_t scale_index(uint32_t offset) const { return offset / token_width; }
  int add_cols() const {
    const int width = format == Format::i8 ? token_width : n;
    if (rows == 1 && width % 256 == 0) return 256;
    return width % 128 == 0 ? 128 : 64;
  }
  size_t add_wg() const { return rows == 1 ? 16 : 4; }
  size_t add_groups() const { return (elements() / add_cols() + add_wg() - 1) / add_wg(); }
  size_t bytes() const {
    if (format == Format::i8) return elements() + tokens() * sizeof(float);
    return elements() * (format == Format::bf16 ? sizeof(uint16_t) : sizeof(float));
  }
  size_t slot() const { return static_cast<size_t>(kPairRows) * n_max; }

  // A folded row can contain stale padding. No token shares its scale.
  template <typename Float>
  Float *scales(Float *payload) const { return payload + elements() / sizeof(float); }

  // OctDma allocates six FP32 slots. The first two receive alternating copies.
  // Pack in the third local slot so the MoE input may still occupy hold.
  float *receive(float *buf) const { return buf + parity * slot(); }
  float *send(float *own_buf, float *quad) const { return format == Format::fp32 ? quad : own_buf + 2 * slot(); }

  // Both sockets must use the transmitted precision, including for the local operand.
  struct Inputs { const float *lo, *hi; };
  Inputs add_inputs(const float *send, const float *recv, int card) const {
    return card < 4 ? Inputs{send, recv} : Inputs{recv, send};
  }
};

}  // namespace xenithium::kernels::hop3
