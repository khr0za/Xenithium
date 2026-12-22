// Xenithium · ModelOpt's exported NVFP4 Linear (quant_method modelopt, group 16), host side, without SYCL:
//   weight U8 [n][k/2] (two E2M1 codes per byte, element 2j in the low nibble), weight_scale F8_E4M3 [n][k/16],
//   weight_scale_2 F32 (one per tensor); value = e2m1(code) x e4m3(scale) x weight_scale_2.
#pragma once

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <vector>

#include "xenithium/kernels/pack.hpp"

namespace xenithium::model {

inline constexpr int kNvfp4Group = 16;

inline float e2m1_value(uint8_t code) {
  constexpr float kMag[8] = {0.f, .5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f};
  return code & 8 ? -kMag[code & 7] : kMag[code & 7];
}

// bf16 bits of e2m1(code) x e4m3(scale) x global at [scale][code]. The first product is exact; a NaN scale gives NaN.
using Nvfp4Table = std::vector<std::array<uint16_t, 16>>;
inline Nvfp4Table nvfp4_table(float global) {
  if (!std::isfinite(global) || global <= 0.f) throw std::runtime_error("nvfp4: weight_scale_2 is not a positive number");
  Nvfp4Table t(256);
  for (int s = 0; s < 256; ++s)
    for (int c = 0; c < 16; ++c)
      t[static_cast<size_t>(s)][static_cast<size_t>(c)] =
          kernels::bf16_bits(e2m1_value(static_cast<uint8_t>(c)) * kernels::e4m3_value(static_cast<uint8_t>(s)) * global);
  return t;
}

// k elements (a multiple of 16) of one row: codes [k/2], scales [k/16] -> bf16 bits [k]
inline void nvfp4_row(const Nvfp4Table &t, const uint8_t *codes, const uint8_t *scales, int k, uint16_t *out) {
  for (int g = 0; g < k / kNvfp4Group; ++g) {
    const std::array<uint16_t, 16> &v = t[scales[g]];
    for (int j = 0; j < kNvfp4Group / 2; ++j) {
      const uint8_t b = codes[g * (kNvfp4Group / 2) + j];
      *out++ = v[b & 15];
      *out++ = v[b >> 4];
    }
  }
}

}  // namespace xenithium::model
