// GLM-5.3 Full. The DSA and MLA kernels use these operations at the fp32 boundaries.
#pragma once

#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace xenithium::arch::glm_dsa::mla {

inline constexpr int latent = 512, rope = 64, width = latent + rope;
inline constexpr int tile = 64, max_tiles = 2048 / tile;
inline constexpr int part_stride = latent + 16;  // attended vector, maximum, denominator, padding
inline constexpr float qk_scale = 1.f / 16.f;     // 1 / sqrt(192 + 64), before absorption
inline constexpr float index_scale = 1.f / 64.f;  // 1 / sqrt(32 x 128)

// Orthonormal Walsh-Hadamard matrix [n][n], matching llama.cpp ggml_gen_hadamard (H^2 = I).
inline std::vector<float> make_hadamard(int n) {
  std::vector<float> h(static_cast<size_t>(n) * static_cast<size_t>(n), 0.0f);
  h[0] = 1.0f / std::sqrt(static_cast<float>(n));
  for (int s = 1; s < n; s *= 2) {
    for (int i = 0; i < s; ++i) {
      for (int j = 0; j < s; ++j) {
        const float v = h[static_cast<size_t>(i) * n + j];
        h[static_cast<size_t>(i) * n + (j + s)] = v;
        h[static_cast<size_t>(i + s) * n + j] = v;
        h[static_cast<size_t>(i + s) * n + (j + s)] = -v;
      }
    }
  }
  return h;
}

// The matrix is symmetric. Read a column so neighboring lanes read adjacent entries.
inline float hadamard_element(const float *matrix, const float *x, int dim) {
  float sum = 0.f;
  for (int j = 0; j < 128; ++j) sum += matrix[j * 128 + dim] * x[j];
  return sum;
}

// Match ggml-sycl/rope.cpp: round theta_scale once before raising it to the pair index.
// Computing base^(-2i/d) in double instead changes phases at long positions.
inline std::array<float, rope / 2> inverse_frequencies(float base) {
  const float theta_scale = std::pow(base, -2.f / rope);
  std::array<float, rope / 2> inv{};
  for (int i = 0; i < rope / 2; ++i) inv[i] = std::pow(theta_scale, static_cast<float>(i));
  return inv;
}

inline void rotate(float x0, float x1, int pos, float inv_f, float &y0, float &y1) {
  const float ang = static_cast<float>(pos) * inv_f;
  const float cs = std::cos(ang), sn = std::sin(ang);
  y0 = x0 * cs - x1 * sn;
  y1 = x0 * sn + x1 * cs;
}

inline float index_key(float centered, float variance, float eps, float gain, float bias) {
  return centered / std::sqrt(variance + eps) * gain + bias;
}

inline float index_term(float dot, float weight) {
  return dot > 0.f ? dot * weight : 0.f;
}

// A head projection can be negative. Radix order must include the sign.
inline uint32_t score_key(float score) {
  const auto bits = std::bit_cast<uint32_t>(score);
  if (bits == 0x80000000u) return 0x80000000u;  // -0 and +0 tie in ggml-sycl/topk-radix.cpp
  return (bits & 0x80000000u) ? ~bits : (bits | 0x80000000u);
}

// The tiles store unnormalized sums with a different softmax origin in each.
inline float merge_tiles(const float *part, int n, int dim) {
  float peak = -INFINITY;
  for (int t = 0; t < n; ++t) peak = std::fmax(peak, part[t * part_stride + latent]);
  float num = 0.f, den = 0.f;
  for (int t = 0; t < n; ++t) {
    const float *p = part + t * part_stride;
    const float factor = std::exp(p[latent] - peak);
    num += p[dim] * factor;
    den += p[latent + 1] * factor;
  }
  return num / den;
}

}  // namespace xenithium::arch::glm_dsa::mla
