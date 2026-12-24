// Changed by khr0za.
// Xenithium · rounding a matrix to NVFP4 in ModelOpt's form (model/nvfp4.hpp reads it): E2M1 codes, an E4M3 scale per 16
// consecutive inputs of a row and one fp32 scale per matrix; value = e2m1(code) x e4m3(scale) x matrix scale.
// Our matrix scales are powers of two, so every value is exact in bf16 (2 x 4 significant bits).
#pragma once

#include <cstdint>

namespace xenithium::quant {

inline constexpr int kNvfp4K = 16;  // inputs per scale

enum class Nvfp4Rule : uint8_t {
  amax,  // ModelOpt's: the group's largest magnitude becomes 6
  lsq,  // the scale of least (weighted) squared error, from 1/2 to 4 times amax's
};

// The power of two that keeps 4 x amax / 6 within E4M3's 448; amax: the matrix's largest magnitude. Scales go down to E4M3's
// least normal value (2^-6, at most amax / 21,504), because the kernels read a subnormal scale as 0.
float nvfp4_matrix_scale(float amax);

struct Nvfp4Error {
  double err2 = 0, ref2 = 0;  // sums of input_weight x (error, value) squared
};

// One row [k] (k a multiple of 16) -> codes [k / 2] (element 2j in the low nibble of byte j), scales [k / 16].
// input_weight [k]: what a squared error at each input counts (the mean square of what the model sends there); null = 1.
Nvfp4Error nvfp4_quantize_row(const float *w, int k, float matrix_scale, uint8_t *codes, uint8_t *scales, const float *input_weight = nullptr,
                              Nvfp4Rule rule = Nvfp4Rule::lsq);
// The same from a row of bf16 bits.
Nvfp4Error nvfp4_quantize_row(const uint16_t *w, int k, float matrix_scale, uint8_t *codes, uint8_t *scales, const float *input_weight = nullptr,
                              Nvfp4Rule rule = Nvfp4Rule::lsq);
// The row's values again, exact in fp32.
void nvfp4_row_values(const uint8_t *codes, const uint8_t *scales, int k, float matrix_scale, float *out);

}  // namespace xenithium::quant
