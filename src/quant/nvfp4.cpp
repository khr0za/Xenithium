// Changed by khr0za.
// Xenithium · NVFP4 rounding (nvfp4.hpp).
#include "xenithium/quant/nvfp4.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstring>
#include <stdexcept>

namespace xenithium::quant {
namespace {

constexpr int kG = kNvfp4K;
constexpr int kTop = 126;  // E4M3's largest finite code, 448
constexpr std::array<float, 8> kMag = {0.f, .5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f};

// The positive E4M3 values by code.
const std::array<float, kTop + 1> &e4m3() {
  static const std::array<float, kTop + 1> t = [] {
    std::array<float, kTop + 1> v{};
    for (int c = 0; c <= kTop; ++c) v[static_cast<size_t>(c)] = c < 8 ? std::ldexp(static_cast<float>(c) / 8.f, -6) : std::ldexp(1.f + static_cast<float>(c & 7) / 8.f, (c >> 3) - 7);
    return v;
  }();
  return t;
}

// The E2M1 codes nearest to a[i] x inv. The compares are the midpoints of kMag, so the loop has no branch.
inline void nearest(const float *a, float inv, int32_t *code) {
  for (int i = 0; i < kG; ++i) {
    const float x = a[i] * inv;
    code[i] = (x > .25f) + (x > .75f) + (x > 1.25f) + (x > 1.75f) + (x > 2.5f) + (x > 3.5f) + (x > 5.f);
  }
}

// Eight floats; the compiler splits them where the host has only 128-bit registers. Masks select by "and": a loop with ?: stays scalar in GCC.
using V = float __attribute__((vector_size(32)));
using M = int32_t __attribute__((vector_size(32)));
static_assert(kG == 16);

inline V load(const float *p) {
  V v;
  std::memcpy(&v, p, sizeof(v));
  return v;
}

inline V rounded(V x) {  // the kMag value nearest to x >= 0
  const auto step = [&](float above, float add) { return std::bit_cast<V>((x > above) & std::bit_cast<M>(V{} + add)); };
  return ((step(.25f, .5f) + step(.75f, .5f)) + (step(1.25f, .5f) + step(1.75f, .5f))) + ((step(2.5f, 1.f) + step(3.5f, 1.f)) + step(5.f, 2.f));
}

// The weighted squared error of a[] at scale s, without the codes.
inline float error_at(V a0, V a1, V w0, V w1, float s, float inv) {
  const V d0 = a0 - rounded(a0 * inv) * s, d1 = a1 - rounded(a1 * inv) * s;
  const V e = w0 * d0 * d0 + w1 * d1 * d1;
  return ((e[0] + e[4]) + (e[1] + e[5])) + ((e[2] + e[6]) + (e[3] + e[7]));
}

}  // namespace

float nvfp4_matrix_scale(float amax) {
  if (!(amax >= 0.f) || std::isinf(amax)) throw std::invalid_argument("nvfp4_matrix_scale: the matrix has a value that is not finite");
  return amax == 0.f ? 1.f : std::ldexp(1.f, static_cast<int>(std::ceil(std::log2(amax * 4.f / 6.f / 448.f))));
}

Nvfp4Error nvfp4_quantize_row(const float *w, int k, float matrix_scale, uint8_t *codes, uint8_t *scales, const float *input_weight, Nvfp4Rule rule) {
  if (k <= 0 || k % kG) throw std::invalid_argument("nvfp4_quantize_row: k must be a multiple of 16");
  static constexpr std::array<float, kG> kOnes = {1.f, 1.f, 1.f, 1.f, 1.f, 1.f, 1.f, 1.f, 1.f, 1.f, 1.f, 1.f, 1.f, 1.f, 1.f, 1.f};
  const auto &e4 = e4m3();
  const float to_code = 1.f / (6.f * matrix_scale);
  Nvfp4Error sum;
  for (int g = 0; g < k; g += kG) {
    float a[kG], amax = 0.f;
    for (int i = 0; i < kG; ++i) a[i] = std::fabs(w[g + i]), amax = std::max(amax, a[i]);
    const float *iw = input_weight ? input_weight + g : kOnes.data();
    // amax / 6 on the scale grid, to nearest
    const float want = amax * to_code;
    int best = static_cast<int>(std::lower_bound(e4.begin() + 1, e4.end(), want) - e4.begin());
    best = std::min(best, kTop);
    if (best > 1 && want - e4[static_cast<size_t>(best - 1)] < e4[static_cast<size_t>(best)] - want) --best;
    const auto scale = [&](int c) { return e4[static_cast<size_t>(c)] * matrix_scale; };
    if (rule == Nvfp4Rule::lsq && amax > 0.f) {
      const int lo = std::max(1, best - 8), hi = std::min(kTop, best + 16);
      const V a0 = load(a), a1 = load(a + 8), w0 = load(iw), w1 = load(iw + 8);
      float least = INFINITY;
      for (int c = lo; c <= hi; ++c)
        if (const float s = scale(c), e = error_at(a0, a1, w0, w1, s, 1.f / s); e < least) least = e, best = c;
    }
    const float s = scale(best);
    int32_t code[kG];
    nearest(a, 1.f / s, code);
    for (int i = 0; i < kG; ++i) {
      const float d = a[i] - kMag[static_cast<size_t>(code[i])] * s;
      sum.err2 += static_cast<double>(iw[i]) * d * d, sum.ref2 += static_cast<double>(iw[i]) * a[i] * a[i];
      code[i] |= std::signbit(w[g + i]) && code[i] ? 8 : 0;
    }
    for (int i = 0; i < kG / 2; ++i) codes[g / 2 + i] = static_cast<uint8_t>(code[2 * i] | code[2 * i + 1] << 4);
    scales[g / kG] = static_cast<uint8_t>(best);
  }
  return sum;
}

Nvfp4Error nvfp4_quantize_row(const uint16_t *w, int k, float matrix_scale, uint8_t *codes, uint8_t *scales, const float *input_weight, Nvfp4Rule rule) {
  if (k <= 0 || k % kG) throw std::invalid_argument("nvfp4_quantize_row: k must be a multiple of 16");
  Nvfp4Error sum;
  for (int g = 0; g < k; g += kG) {
    float v[kG];
    for (int i = 0; i < kG; ++i) v[i] = std::bit_cast<float>(static_cast<uint32_t>(w[g + i]) << 16);
    const Nvfp4Error e = nvfp4_quantize_row(v, kG, matrix_scale, codes + g / 2, scales + g / kG, input_weight ? input_weight + g : nullptr, rule);
    sum.err2 += e.err2, sum.ref2 += e.ref2;
  }
  return sum;
}

void nvfp4_row_values(const uint8_t *codes, const uint8_t *scales, int k, float matrix_scale, float *out) {
  const auto &e4 = e4m3();
  for (int i = 0; i < k; ++i) {
    const int c = codes[i / 2] >> (i % 2 * 4) & 15;
    const float v = kMag[static_cast<size_t>(c & 7)] * (e4[static_cast<size_t>(std::min<int>(scales[i / kG], kTop))] * matrix_scale);
    out[i] = c & 8 ? -v : v;
  }
}

}  // namespace xenithium::quant
