// GGML MXFP4 (type 39). One XIQ super-block is eight consecutive 17-byte blocks.
// Layout and E2M1 values from ggml (llama.cpp), MIT License, Copyright (c) 2023-2026 The ggml authors.
#pragma once

#include <bit>
#include <cstdint>

namespace xenithium::kernels {

struct DecMxfp4 {
  static constexpr int8_t values[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};

  // The signed codes above are twice the E2M1 weights. Halve the E8M0 scale, including its two subnormal results.
  static constexpr uint32_t scale_bits(uint32_t e) {
    return e < 2 ? 0x00200000u << e : (e - 1) << 23;
  }
  static float scale(uint8_t e) { return std::bit_cast<float>(scale_bits(e)); }

  static void block(const uint8_t *b, float *y) {
    const float d = scale(b[0]);
    for (int i = 0; i < 16; ++i) {
      y[i] = values[b[1 + i] & 15] * d;
      y[i + 16] = values[b[1 + i] >> 4] * d;
    }
  }
  static void decode(const uint8_t *b, float *y) {
    for (int g = 0; g < 8; ++g) block(b + 17 * g, y + 32 * g);
  }
};

}  // namespace xenithium::kernels
