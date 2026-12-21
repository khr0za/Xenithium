// Xenithium · the CPU cold path's kernels for GGUF IQ experts (moe_cpu.hpp: moe_cpu_iq_gate_up, moe_cpu_iq_down).
// Weights stay in GGUF blocks (32 weights for MXFP4, 256 for the other formats). A weight is a small signed integer (the grid magnitude
// with its sign, or the IQ4_NL value), exact in bf16; its scale for each 16 weights is d x the integer sub-scale x the
// type's power of 2, exact in fp32. So the dots run on the bf16 x and h as they are (no activation quantisation):
// for each 32-weight sub-block, vdpbf16ps of the weights with x into 16 fresh fp32 lanes, then lanes += that x scale;
// one weight row's 16 lanes are summed in a fixed tree (hsum16). The scalar code is a lane model of the AVX-512 code
// (vdpbf16ps = the odd pair's product, then the even one's, each rounded): the two give the same bits on normal inputs.
// AVX-512 needs F, BW, VL, BF16, VBMI (and BMI2 for IQ1_M): the grid of IQ2_XXS and IQ3_XXS is decoded from in-register codebooks
// (moe_cpu_iq_tables.hpp) to 2- or 3-bit codes, and a 32-entry word table gives the signed bf16 weight;
// IQ2_S, IQ2_XS and IQ1_M take their grids (1024, 512, 2048 entries) by masked broadcast loads; IQ4_XS maps its nibbles
// through the same kind of table;
// IQ3_S gathers its 512-entry grid (the magnitudes are their own codes); Q6_K builds its 6-bit codes from the nibbles
// and the 2 high bits and maps them through a 64-entry word table.
// Q4_K: a weight is scale x code - min (code 0..15, a scale and a min for each 32 weights). The codes go the same way
// (a 16-entry word table). The min part of a row's dot is the sum over its 32-groups of min x sum(a): the group sums of
// an activation row do not depend on the weights, so they are made once per call (group_sums) and a weight row adds 8
// products per super-block.
// Derived from ggml (llama.cpp), MIT License, Copyright (c) 2023-2024 The ggml authors.
#include "xenithium/kernels/moe/mxfp4.hpp"
#include <immintrin.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <stdexcept>

#include "moe_cpu_iq_pf.hpp"
#include "moe_cpu_mxfp4_avx2.hpp"
#include "moe_cpu_iq_tables.hpp"
#include "xenithium/kernels/moe/moe_cpu.hpp"
#include "xenithium/kernels/rows.hpp"  // kStepRows32
#include "xenithium/kernels/tile/iq_tile.hpp"

namespace xenithium::kernels {
namespace {

constexpr int kW = 16;

inline float bf2f(uint16_t b) { return std::bit_cast<float>(static_cast<uint32_t>(b) << 16); }
inline uint16_t f2bf(float f) {  // round to nearest even (NaN stays NaN)
  uint32_t u = std::bit_cast<uint32_t>(f);
  if ((u & 0x7fffffffu) > 0x7f800000u) return static_cast<uint16_t>((u >> 16) | 0x40u);
  u += 0x7fffu + ((u >> 16) & 1u);
  return static_cast<uint16_t>(u >> 16);
}
constexpr uint16_t bf_int(int v) { return static_cast<uint16_t>(std::bit_cast<uint32_t>(static_cast<float>(v)) >> 16); }  // |v| < 256: exact
inline float half2f(uint16_t h) {  // IEEE fp16 -> fp32 (exact)
  const uint32_t s = (h & 0x8000u) << 16, e = (h >> 10) & 0x1fu, m = h & 0x3ffu;
  uint32_t u;
  if (e == 0) {
    if (m == 0) u = s;
    else {
      int ee = -1;
      uint32_t mm = m;
      do { ++ee; mm <<= 1; } while (!(mm & 0x400u));
      u = s | static_cast<uint32_t>(127 - 15 - ee) << 23 | (mm & 0x3ffu) << 13;
    }
  } else if (e == 31) {
    u = s | 0x7f800000u | m << 13;
  } else {
    u = s | (e + 112u) << 23 | m << 13;
  }
  return std::bit_cast<float>(u);
}
template <typename T>
inline T ld(const uint8_t *p) {
  T v;
  std::memcpy(&v, p, sizeof v);
  return v;
}
// h = bf16(silu(min(g, c)) clamp(u, -c, c)) on the bf16 g and u (as moe_iq_ref); c = 0: no clamp
inline uint16_t h_of(float g, float u, float c) {
  float gb = bf2f(f2bf(g)), ub = bf2f(f2bf(u));
  if (c > 0.f) {
    gb = std::min(gb, c);
    ub = std::min(std::max(ub, -c), c);
  }
  const float sg = 1.f / (1.f + std::exp(-gb));
  return f2bf(gb * sg * ub);
}
int rows_of(uint32_t mask, int *r) {
  int n = 0;
  for (int i = 0; i < kStepRows32; ++i)
    if ((mask >> i) & 1u) r[n++] = i;
  return n;
}

// ---- both paths: the fp32 scale of each 16 weights of a super-block, sh[16] = d x integer sub-scale (exact) -----------
template <IqType T>
void scales(const uint8_t *b, float *sh);
template <>
void scales<IqType::iq2_xxs>(const uint8_t *b, float *sh) {  // (2s + 1) / 8
  const float d = half2f(ld<uint16_t>(b)) * 0.125f;
  for (int q = 0; q < 8; ++q) sh[2 * q] = sh[2 * q + 1] = d * static_cast<float>(2 * (ld<uint32_t>(b + 6 + 8 * q) >> 28) + 1);
}
template <>
void scales<IqType::iq3_xxs>(const uint8_t *b, float *sh) {  // (2s + 1) / 4
  const float d = half2f(ld<uint16_t>(b)) * 0.25f;
  for (int q = 0; q < 8; ++q) sh[2 * q] = sh[2 * q + 1] = d * static_cast<float>(2 * (ld<uint32_t>(b + iq::kIq3xxsSs + 4 * q) >> 28) + 1);
}
template <>
void scales<IqType::iq2_s>(const uint8_t *b, float *sh) {  // (2s + 1) / 8, a nibble for each 16 weights
  const float d = half2f(ld<uint16_t>(b)) * 0.125f;
  for (int h = 0; h < 16; ++h) sh[h] = d * static_cast<float>(2 * ((b[iq::kIq2sScales + h / 2] >> (4 * (h % 2))) & 15) + 1);
}
template <>
void scales<IqType::iq2_xs>(const uint8_t *b, float *sh) {  // (2s + 1) / 8, a nibble for each 16 weights
  const float d = half2f(ld<uint16_t>(b)) * 0.125f;
  for (int h = 0; h < 16; ++h) sh[h] = d * static_cast<float>(2 * ((b[iq::kIq2xsScales + h / 2] >> (4 * (h % 2))) & 15) + 1);
}
// IQ1_M: no d field. The fp16 d is the top 4 bits of the 4 scale words; 3 bits of each word for each 16 weights.
// The weights are 8 x (grid + delta) (weights<iq1_m>), so the scale is d (2s + 1) / 8.
inline float iq1m_d(const uint8_t *b) {
  const uint64_t s = ld<uint64_t>(b + iq::kIq1mScales);
  const uint16_t h = static_cast<uint16_t>(((s >> 12) & 0x000f) | ((s >> 24) & 0x00f0) | ((s >> 36) & 0x0f00) | ((s >> 48) & 0xf000));
  return half2f(h) * 0.125f;
}
template <>
void scales<IqType::iq1_m>(const uint8_t *b, float *sh) {
  const float d = iq1m_d(b);
  for (int h = 0; h < 16; ++h) sh[h] = d * static_cast<float>(2 * ((ld<uint16_t>(b + iq::kIq1mScales + 2 * (h / 4)) >> (3 * (h % 4))) & 7) + 1);
}
template <>
void scales<IqType::iq1_s>(const uint8_t *b, float *sh) {
  const float d = half2f(ld<uint16_t>(b + iq::kIq1sD)) * 0.125f;
  for (int ib = 0; ib < 8; ++ib) {
    const uint16_t qh = ld<uint16_t>(b + iq::kIq1sQh + 2 * ib);
    sh[2 * ib] = sh[2 * ib + 1] = d * static_cast<float>(2 * ((qh >> 12) & 7) + 1);
  }
}
template <>
void scales<IqType::mxfp4>(const uint8_t *b, float *sh) {
  sh[0] = sh[1] = DecMxfp4::scale(b[0]);
}
template <>
void scales<IqType::iq4_xs>(const uint8_t *b, float *sh) {  // ls - 32
  const float d = half2f(ld<uint16_t>(b));
  const uint32_t hi = ld<uint16_t>(b + iq::kIq4xsScalesH);
  const uint8_t *lo = b + iq::kIq4xsScalesL;
  for (int ib = 0; ib < 8; ++ib)
    sh[2 * ib] = sh[2 * ib + 1] = d * static_cast<float>(static_cast<int>(((lo[ib / 2] >> (4 * (ib % 2))) & 15) | (((hi >> (2 * ib)) & 3) << 4)) - 32);
}
template <>
void scales<IqType::iq3_s>(const uint8_t *b, float *sh) {  // 2s + 1, a nibble for each 32 weights
  const float d = half2f(ld<uint16_t>(b));
  for (int ib = 0; ib < 8; ++ib) sh[2 * ib] = sh[2 * ib + 1] = d * static_cast<float>(2 * ((b[iq::kIq3sScales + ib / 2] >> (4 * (ib % 2))) & 15) + 1);
}
template <>
void scales<IqType::q3_k>(const uint8_t *b, float *sh) {
  const float d = half2f(ld<uint16_t>(b + 108));
  const uint8_t *s = b + 96;
  for (int h = 0; h < 16; ++h) {
    const int lo = (s[h % 8] >> (4 * (h / 8))) & 15;
    const int hi = (s[8 + h % 4] >> (2 * (h / 4))) & 3;
    sh[h] = d * static_cast<float>((lo | (hi << 4)) - 32);
  }
}
template <>
void scales<IqType::q6_k>(const uint8_t *b, float *sh) {  // an int8 for each 16 weights
  const float d = half2f(ld<uint16_t>(b + iq::kQ6kD));
  for (int h = 0; h < 16; ++h) sh[h] = d * static_cast<float>(static_cast<int8_t>(b[iq::kQ6kScales + h]));
}
// Q4_K: the 6-bit scale and the 6-bit min of 32-group g (llama.cpp's get_scale_min_k4; iq_tile.hpp).
inline int q4k_scale(const uint8_t *s, int g) { return g < 4 ? s[g] & 63 : (s[g + 4] & 15) | ((s[g - 4] >> 6) << 4); }
inline int q4k_min(const uint8_t *s, int g) { return g < 4 ? s[g + 4] & 63 : (s[g + 4] >> 4) | ((s[g] >> 6) << 4); }
template <>
void scales<IqType::q4_k>(const uint8_t *b, float *sh) {
  const float d = half2f(ld<uint16_t>(b + iq::kQ4kD));
  for (int g = 0; g < 8; ++g) sh[2 * g] = sh[2 * g + 1] = d * static_cast<float>(q4k_scale(b + iq::kQ4kScales, g));
}
// mn[g] = dmin x the min of 32-group g: the weights of the group are scale x code - mn[g]
void q4k_mins(const uint8_t *b, float *mn) {
  const float dmin = half2f(ld<uint16_t>(b + iq::kQ4kDmin));
  for (int g = 0; g < 8; ++g) mn[g] = dmin * static_cast<float>(q4k_min(b + iq::kQ4kScales, g));
}
template <IqType T>
constexpr bool has_min = T == IqType::q4_k;
constexpr int kXsMax = 8 * 32;  // group sums of one activation row: 32 super-blocks (8,192 values) at most

template <IqType T>
constexpr bool split_scale = T == IqType::iq2_s || T == IqType::iq2_xs || T == IqType::iq1_m || T == IqType::q3_k || T == IqType::q6_k;

// ---- scalar: the signed integer weights of a super-block ---------------------------------------------------------------
template <IqType T>
void weights(const uint8_t *b, int8_t *w);
template <>
void weights<IqType::iq2_xxs>(const uint8_t *b, int8_t *w) {
  for (int q = 0; q < 8; ++q) {
    const uint32_t a0 = ld<uint32_t>(b + 2 + 8 * q), a1 = ld<uint32_t>(b + 6 + 8 * q);
    for (int l = 0; l < 4; ++l) {
      const uint64_t g = iq::iq2xxs_grid[(a0 >> 8 * l) & 255];
      const uint8_t s = iq::ksigns_iq2xs[(a1 >> 7 * l) & 127];
      for (int j = 0; j < 8; ++j) {
        const int v = static_cast<int>((g >> 8 * j) & 255);
        w[32 * q + 8 * l + j] = static_cast<int8_t>((s >> j) & 1 ? -v : v);
      }
    }
  }
}
template <>
void weights<IqType::iq3_xxs>(const uint8_t *b, int8_t *w) {
  const uint8_t *qs = b + iq::kIq3xxsQs;
  for (int q = 0; q < 8; ++q) {
    const uint32_t a = ld<uint32_t>(b + iq::kIq3xxsSs + 4 * q);
    for (int l = 0; l < 4; ++l) {
      const uint8_t s = iq::ksigns_iq2xs[(a >> 7 * l) & 127];
      const uint32_t g1 = iq::iq3xxs_grid[qs[8 * q + 2 * l]], g2 = iq::iq3xxs_grid[qs[8 * q + 2 * l + 1]];
      for (int j = 0; j < 4; ++j) {
        const int v1 = static_cast<int>((g1 >> 8 * j) & 255), v2 = static_cast<int>((g2 >> 8 * j) & 255);
        w[32 * q + 8 * l + j] = static_cast<int8_t>((s >> j) & 1 ? -v1 : v1);
        w[32 * q + 8 * l + 4 + j] = static_cast<int8_t>((s >> (j + 4)) & 1 ? -v2 : v2);
      }
    }
  }
}
template <>
void weights<IqType::iq2_s>(const uint8_t *b, int8_t *w) {
  const uint8_t *qs = b + iq::kIq2sQs, *sg = b + iq::kIq2sSigns, *qh = b + iq::kIq2sQh;
  for (int g = 0; g < 32; ++g) {
    const uint64_t grid = iq::iq2s_grid[qs[g] | (((qh[g / 4] >> (2 * (g % 4))) & 3) << 8)];
    for (int j = 0; j < 8; ++j) {
      const int v = static_cast<int>((grid >> 8 * j) & 255);
      w[8 * g + j] = static_cast<int8_t>((sg[g] >> j) & 1 ? -v : v);
    }
  }
}
template <>
void weights<IqType::iq2_xs>(const uint8_t *b, int8_t *w) {  // u16 g: grid index bits 0..8, sign index bits 9..15
  for (int g = 0; g < 32; ++g) {
    const uint16_t q = ld<uint16_t>(b + iq::kIq2xsQs + 2 * g);
    const uint64_t grid = iq::iq2xs_grid[q & 511];
    const uint8_t s = iq::ksigns_iq2xs[q >> 9];
    for (int j = 0; j < 8; ++j) {
      const int v = static_cast<int>((grid >> 8 * j) & 255);
      w[8 * g + j] = static_cast<int8_t>((s >> j) & 1 ? -v : v);
    }
  }
}
// IQ1_M group g of 8: index = qs[g] | 3 bits of nibble g % 2 of qh[g / 2] << 8, nibble bit 3 = negative delta.
// w = 8 (grid + delta), delta = +-1/8: -9, -7, -1, 1, 7, 9 (exact in bf16).
template <>
void weights<IqType::iq1_m>(const uint8_t *b, int8_t *w) {
  const uint8_t *qs = b + iq::kIq1mQs, *qh = b + iq::kIq1mQh;
  for (int g = 0; g < 32; ++g) {
    const int nib = (qh[g / 2] >> (4 * (g % 2))) & 15;
    const uint64_t grid = iq::iq1s_grid[qs[g] | (nib & 7) << 8];
    const int delta = nib & 8 ? -1 : 1;
    for (int j = 0; j < 8; ++j) w[8 * g + j] = static_cast<int8_t>(8 * static_cast<int8_t>((grid >> 8 * j) & 255) + delta);
  }
}
template <>
void weights<IqType::iq1_s>(const uint8_t *b, int8_t *w) {
  const uint8_t *qs = b + iq::kIq1sQs;
  for (int ib = 0; ib < 8; ++ib) {
    const uint16_t qh = ld<uint16_t>(b + iq::kIq1sQh + 2 * ib);
    const int delta = (qh & 0x8000u) ? -1 : 1;
    for (int l = 0; l < 4; ++l) {
      const uint64_t grid = iq::iq1s_grid[qs[4 * ib + l] | (((qh >> (3 * l)) & 7) << 8)];
      for (int j = 0; j < 8; ++j) w[32 * ib + 8 * l + j] = static_cast<int8_t>(8 * static_cast<int8_t>((grid >> (8 * j)) & 255) + delta);
    }
  }
}
template <>
void weights<IqType::mxfp4>(const uint8_t *b, int8_t *w) {
  for (int i = 0; i < 16; ++i) {
    const uint8_t q = b[1 + i];
    w[i] = DecMxfp4::values[q & 15];
    w[i + 16] = DecMxfp4::values[q >> 4];
  }
}
template <>
void weights<IqType::iq4_xs>(const uint8_t *b, int8_t *w) {
  const uint8_t *qs = b + iq::kIq4xsQs;
  for (int ib = 0; ib < 8; ++ib)
    for (int j = 0; j < 16; ++j) {
      w[32 * ib + j] = iq::kvalues_iq4nl[qs[16 * ib + j] & 15];
      w[32 * ib + 16 + j] = iq::kvalues_iq4nl[qs[16 * ib + j] >> 4];
    }
}

template <>
void weights<IqType::iq3_s>(const uint8_t *b, int8_t *w) {
  const uint8_t *qs = b + iq::kIq3sQs, *qh = b + iq::kIq3sQh, *sg = b + iq::kIq3sSigns;
  for (int g = 0; g < 64; ++g) {
    const uint32_t grid = iq::iq3s_grid[qs[g] | (((qh[g / 8] >> (g % 8)) & 1) << 8)];
    for (int j = 0; j < 4; ++j) {
      const int v = static_cast<int>((grid >> 8 * j) & 255);
      w[4 * g + j] = static_cast<int8_t>((sg[g / 2] >> (4 * (g % 2) + j)) & 1 ? -v : v);
    }
  }
}
template <>
void weights<IqType::q3_k>(const uint8_t *b, int8_t *w) {
  for (int g = 0; g < 8; ++g) {
    const uint8_t *q = b + 32 + (g / 4) * 32;
    for (int j = 0; j < 32; ++j) {
      const int lo = (q[j] >> (2 * (g % 4))) & 3;
      w[32 * g + j] = static_cast<int8_t>(lo - ((b[j] & (1 << g)) ? 0 : 4));
    }
  }
}
template <>
void weights<IqType::q6_k>(const uint8_t *b, int8_t *w) {
  for (int n = 0; n < 2; ++n) {
    const uint8_t *ql = b + iq::kQ6kQl + 64 * n, *qh = b + iq::kQ6kQh + 32 * n;
    for (int l = 0; l < 32; ++l) {
      w[128 * n + l] = static_cast<int8_t>(((ql[l] & 15) | ((qh[l] & 3) << 4)) - 32);
      w[128 * n + 32 + l] = static_cast<int8_t>(((ql[l + 32] & 15) | (((qh[l] >> 2) & 3) << 4)) - 32);
      w[128 * n + 64 + l] = static_cast<int8_t>(((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32);
      w[128 * n + 96 + l] = static_cast<int8_t>(((ql[l + 32] >> 4) | ((qh[l] >> 6) << 4)) - 32);
    }
  }
}
template <>
void weights<IqType::q4_k>(const uint8_t *b, int8_t *w) {  // the codes 0..15
  const uint8_t *qs = b + iq::kQ4kQs;
  for (int j = 0; j < 4; ++j)
    for (int l = 0; l < 32; ++l) {
      w[64 * j + l] = static_cast<int8_t>(qs[32 * j + l] & 15);
      w[64 * j + 32 + l] = static_cast<int8_t>(qs[32 * j + l] >> 4);
    }
}

inline float hsum16_scalar(const float *a) {
  float s8[8], s4[4], s2[2];
  for (int j = 0; j < 8; ++j) s8[j] = a[j] + a[j + 8];
  for (int j = 0; j < 4; ++j) s4[j] = s8[j] + s8[j + 4];
  for (int j = 0; j < 2; ++j) s2[j] = s4[j] + s4[j + 2];
  return s2[0] + s2[1];
}

inline float hsum8_scalar(const float *a) {
  float s4[4], s2[2];
  for (int j = 0; j < 4; ++j) s4[j] = a[j] + a[j + 4];
  for (int j = 0; j < 2; ++j) s2[j] = s4[j] + s4[j + 2];
  return s2[0] + s2[1];
}
// xs[g] = the sum of the 32 values of group g of x (nsb super-blocks): the lane model of vdpbf16ps with weights of 1
// (16 pair sums), then hsum16.
void group_sums_scalar(const uint16_t *x, int nsb, float *xs) {
  for (int g = 0; g < 8 * nsb; ++g) {
    float a[kW];
    for (int j = 0; j < kW; ++j) a[j] = bf2f(x[32 * g + 2 * j]) + bf2f(x[32 * g + 2 * j + 1]);
    xs[g] = hsum16_scalar(a);
  }
}

// 16 weight rows (row i at w0 + i rs, nsb native blocks each) . R bf16 activation rows xr[r] -> out[r][i]
// xs (has_min types): the group sums of the R rows.
template <IqType T, int R>
void rows16_scalar(const uint8_t *w0, size_t rs, int nsb, const uint16_t *const *xr, float (*out)[kW], int /*tail*/, int /*pfb*/,
                   [[maybe_unused]] const float (*xs)[kXsMax]) {
  constexpr int bb = iq_native_bytes(T), kb = iq_native_weights(T);
  int8_t w[kb];
  float sh[16];
  for (int i = 0; i < kW; ++i) {
    float acc[R][kW] = {};
    float macc[R][8] = {};
    for (int sb = 0; sb < nsb; ++sb) {
      const uint8_t *b = w0 + i * rs + static_cast<size_t>(sb) * bb;
      weights<T>(b, w);
      scales<T>(b, sh);
      if constexpr (has_min<T>) {
        float mn[8];
        q4k_mins(b, mn);
        for (int r = 0; r < R; ++r)
          for (int g = 0; g < 8; ++g) macc[r][g] = std::fma(mn[g], xs[r][8 * sb + g], macc[r][g]);
      }
      for (int r = 0; r < R; ++r) {
        const uint16_t *x = xr[r] + sb * kb;
        for (int q = 0; q < kb / 32; ++q)
          for (int j = 0; j < kW; ++j) {
            const int o = 32 * q + 2 * j;
            float dp = std::fma(static_cast<float>(w[o + 1]), bf2f(x[o + 1]), 0.f);
            dp = std::fma(static_cast<float>(w[o]), bf2f(x[o]), dp);
            acc[r][j] = std::fma(dp, sh[2 * q + j / 8], acc[r][j]);
          }
      }
    }
    for (int r = 0; r < R; ++r) out[r][i] = has_min<T> ? hsum16_scalar(acc[r]) - hsum8_scalar(macc[r]) : hsum16_scalar(acc[r]);
  }
}

// ---- AVX-512 ---------------------------------------------------------------------------------------------------------
#define XEN_IQ512 __attribute__((target("avx512f,avx512bw,avx512vl,avx512bf16,avx512vbmi,fma,bmi2")))

XEN_IQ512 inline __m512i ld512(const void *p) { return _mm512_loadu_si512(p); }

// Byte b of the result = byte idx[b] of the 256-byte table t0..t3.
XEN_IQ512 inline __m512i lut256(__m512i idx, __mmask64 hi7, __m512i t0, __m512i t1, __m512i t2, __m512i t3) {
  return _mm512_mask_blend_epi8(hi7, _mm512_permutex2var_epi8(t0, idx, t1), _mm512_permutex2var_epi8(t2, idx, t3));
}
// 64 byte codes (bit 4 = negative) -> the bf16 weights of the two 32-weight halves
XEN_IQ512 inline void to_bf16(__m512i codes, __m512i tbl, __m512i &lo, __m512i &hi) {
  lo = _mm512_permutexvar_epi16(_mm512_cvtepu8_epi16(_mm512_castsi512_si256(codes)), tbl);
  hi = _mm512_permutexvar_epi16(_mm512_cvtepu8_epi16(_mm512_extracti64x4_epi64(codes, 1)), tbl);
}
// The word table: entry e = bf16(v[e]), entry 16 + e = bf16(-v[e]).
template <size_t N>
XEN_IQ512 inline __m512i word_table(const int (&v)[N]) {
  alignas(64) uint16_t t[32] = {};
  for (size_t e = 0; e < N; ++e) {
    t[e] = bf_int(v[e]);
    t[16 + e] = bf_int(-v[e]);
  }
  return _mm512_load_si512(t);
}

// sh[2 q] = sh[2 q + 1] = d x (2 s_q + 1), s_q = the low dword of qword q of s (as scales<T> computes it: same bits)
XEN_IQ512 inline void store_sh(float *sh, float d, __m512i s) {
  const __m512i v = _mm512_add_epi32(_mm512_slli_epi32(_mm512_or_si512(s, _mm512_slli_epi64(s, 32)), 1), _mm512_set1_epi32(1));
  _mm512_store_ps(sh, _mm512_mul_ps(_mm512_set1_ps(d), _mm512_cvtepi32_ps(v)));
}

// sh[h] = d x (2 n_h + 1), n_h = nibble h of sc (scales<iq2_s>, scales<iq2_xs>: same bits)
XEN_IQ512 inline void store_sh_nib(float *sh, float d, uint64_t sc) {
  const __m512i w = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_set1_epi32(static_cast<int>(sc))), _mm256_set1_epi32(static_cast<int>(sc >> 32)), 1);
  const __m512i n = _mm512_and_si512(_mm512_srlv_epi32(w, _mm512_set_epi32(28, 24, 20, 16, 12, 8, 4, 0, 28, 24, 20, 16, 12, 8, 4, 0)), _mm512_set1_epi32(15));
  const __m512i v = _mm512_add_epi32(_mm512_slli_epi32(n, 1), _mm512_set1_epi32(1));
  _mm512_store_ps(sh, _mm512_mul_ps(_mm512_set1_ps(d), _mm512_cvtepi32_ps(v)));
}
// qword k = g[a[k]], k = 0..7, built as a tree of inserts (depth 3, not a chain of 8 masked broadcasts): IQ2_XS, IQ1_M
XEN_IQ512 inline __m512i grid8t(const uint64_t *g, const uint16_t *a) {
  const __m128i p0 = _mm_insert_epi64(_mm_cvtsi64_si128(static_cast<long long>(g[a[0]])), static_cast<long long>(g[a[1]]), 1);
  const __m128i p1 = _mm_insert_epi64(_mm_cvtsi64_si128(static_cast<long long>(g[a[2]])), static_cast<long long>(g[a[3]]), 1);
  const __m128i p2 = _mm_insert_epi64(_mm_cvtsi64_si128(static_cast<long long>(g[a[4]])), static_cast<long long>(g[a[5]]), 1);
  const __m128i p3 = _mm_insert_epi64(_mm_cvtsi64_si128(static_cast<long long>(g[a[6]])), static_cast<long long>(g[a[7]]), 1);
  const __m256i lo = _mm256_inserti128_si256(_mm256_castsi128_si256(p0), p1, 1), hi = _mm256_inserti128_si256(_mm256_castsi128_si256(p2), p3, 1);
  return _mm512_inserti64x4(_mm512_castsi256_si512(lo), hi, 1);
}
// qword k = g[a[k]], k = 0..7 (masked broadcast loads: IQ2_S's grid)
XEN_IQ512 inline __m512i grid8(const uint64_t *g, const uint16_t *a) {
  __m512i v = _mm512_maskz_set1_epi64(0x01, static_cast<long long>(g[a[0]]));
  v = _mm512_mask_set1_epi64(v, 0x02, static_cast<long long>(g[a[1]]));
  v = _mm512_mask_set1_epi64(v, 0x04, static_cast<long long>(g[a[2]]));
  v = _mm512_mask_set1_epi64(v, 0x08, static_cast<long long>(g[a[3]]));
  v = _mm512_mask_set1_epi64(v, 0x10, static_cast<long long>(g[a[4]]));
  v = _mm512_mask_set1_epi64(v, 0x20, static_cast<long long>(g[a[5]]));
  v = _mm512_mask_set1_epi64(v, 0x40, static_cast<long long>(g[a[6]]));
  return _mm512_mask_set1_epi64(v, 0x80, static_cast<long long>(g[a[7]]));
}

// IQ2_XXS / IQ3_XXS chunks: codes qword p holds the weights 8 ord[p] .. 8 ord[p] + 7 of the chunk (ord = 0, 4, 1, 5, 2, 6,
// 3, 7), so the in-lane unpacks give weights 0..31 (lo) and 32..63 (hi) in order. p2 / p3: the code permutations with
// their qwords in that order; spread: iq_sign_spread in the same order.
struct XxsTabs {
  alignas(64) uint8_t p2[4][64], p3[4][64], spread[4][64];
};
const XxsTabs &xxs_tabs() {
  static const XxsTabs t = [] {
    XxsTabs r{};
    constexpr int ord[8] = {0, 4, 1, 5, 2, 6, 3, 7};
    for (int c = 0; c < 4; ++c)
      for (int p = 0; p < 8; ++p) {
        for (int k = 0; k < 8; ++k) {
          r.p2[c][8 * p + k] = iqt::iq2xxs_cperm[c][8 * ord[p] + k];
          r.p3[c][8 * p + k] = iqt::iq3xxs_cperm[c][8 * ord[p] + k];
        }
        for (int k = 0; k < 8; ++k) r.spread[c][8 * p + k] = iqt::iq_sign_spread[c][8 * ord[p] + k];
      }
    return r;
  }();
  return t;
}
XEN_IQ512 inline void to_bf16_ilv(__m512i codes, __m512i tbl, __m512i &lo, __m512i &hi) {
  const __m512i z = _mm512_setzero_si512();
  lo = _mm512_permutexvar_epi16(_mm512_unpacklo_epi8(codes, z), tbl);
  hi = _mm512_permutexvar_epi16(_mm512_unpackhi_epi8(codes, z), tbl);
}

template <IqType T>
struct Dec512;

// IQ2_XXS: lane q of the 64 qs bytes = sub-block q: bytes 0..3 grid indices, bits 32..59 signs, bits 60..63 scale.
template <>
struct Dec512<IqType::iq2_xxs> {
  __m512i L0, L1, L2, L3, H0, H1, H2, H3, tbl, vctl, ctrl, bitpat, k0, k1;
  __m512i clo, chi, signs;
  const XxsTabs *tabs = &xxs_tabs();
  XEN_IQ512 Dec512()
      : L0(ld512(iqt::iq2xxs_code_lo)), L1(ld512(iqt::iq2xxs_code_lo + 64)), L2(ld512(iqt::iq2xxs_code_lo + 128)),
        L3(ld512(iqt::iq2xxs_code_lo + 192)), H0(ld512(iqt::iq2xxs_code_hi)), H1(ld512(iqt::iq2xxs_code_hi + 64)),
        H2(ld512(iqt::iq2xxs_code_hi + 128)), H3(ld512(iqt::iq2xxs_code_hi + 192)), tbl(word_table({8, 25, 43, 0})),
        vctl(_mm512_set1_epi64(0x0e0c0a0806040200LL)), ctrl(_mm512_set1_epi64(0x352e2720352e2720LL)),
        bitpat(_mm512_set1_epi64(static_cast<long long>(0x8040201008040201ULL))), k0(ld512(iq::ksigns_iq2xs)), k1(ld512(iq::ksigns_iq2xs + 64)) {}
  XEN_IQ512 void prep(const uint8_t *b, float *sh) {  // sh = scales<iq2_xxs>, in vector code
    const __m512i qv = ld512(b + iq::kIq2xxsQs);
    store_sh(sh, half2f(ld<uint16_t>(b)) * 0.125f, _mm512_srli_epi64(qv, 60));
    signs = _mm512_permutex2var_epi8(k0, _mm512_and_si512(_mm512_multishift_epi64_epi8(ctrl, qv), _mm512_set1_epi8(0x7f)), k1);
    const __mmask64 h7 = _mm512_movepi8_mask(qv);
    clo = lut256(qv, h7, L0, L1, L2, L3);
    chi = lut256(qv, h7, H0, H1, H2, H3);
  }
  XEN_IQ512 void chunk(const uint8_t *, int c, __m512i &lo, __m512i &hi) const {
    __m512i codes = _mm512_and_si512(_mm512_multishift_epi64_epi8(vctl, _mm512_permutex2var_epi8(clo, ld512(tabs->p2[c]), chi)), _mm512_set1_epi8(3));
    const __mmask64 neg = _mm512_test_epi8_mask(_mm512_permutexvar_epi8(ld512(tabs->spread[c]), signs), bitpat);
    codes = _mm512_mask_add_epi8(codes, neg, codes, _mm512_set1_epi8(16));
    to_bf16_ilv(codes, tbl, lo, hi);
  }
};

// IQ3_XXS: qs[64] grid indices (4 weights each), then 8 u32: bits 0..27 signs, 28..31 scale, one for each sub-block.
template <>
struct Dec512<IqType::iq3_xxs> {
  __m512i L0, L1, L2, L3, H0, H1, H2, H3, tbl, vctl, ctrl, bitpat, k0, k1;
  __m512i clo, chi, signs;
  const XxsTabs *tabs = &xxs_tabs();
  XEN_IQ512 Dec512()
      : L0(ld512(iqt::iq3xxs_code_lo)), L1(ld512(iqt::iq3xxs_code_lo + 64)), L2(ld512(iqt::iq3xxs_code_lo + 128)),
        L3(ld512(iqt::iq3xxs_code_lo + 192)), H0(ld512(iqt::iq3xxs_code_hi)), H1(ld512(iqt::iq3xxs_code_hi + 64)),
        H2(ld512(iqt::iq3xxs_code_hi + 128)), H3(ld512(iqt::iq3xxs_code_hi + 192)), tbl(word_table({4, 12, 20, 28, 36, 44, 52, 62})),
        vctl(_mm512_set1_epi64(0x1916131009060300LL)), ctrl(_mm512_set1_epi64(0x150e0700150e0700LL)),
        bitpat(_mm512_set1_epi64(static_cast<long long>(0x8040201008040201ULL))), k0(ld512(iq::ksigns_iq2xs)), k1(ld512(iq::ksigns_iq2xs + 64)) {}
  XEN_IQ512 void prep(const uint8_t *b, float *sh) {  // sh = scales<iq3_xxs>, in vector code
    const __m512i qi = ld512(b + iq::kIq3xxsQs);
    const __m512i qv = _mm512_cvtepu32_epi64(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(b + iq::kIq3xxsSs)));
    store_sh(sh, half2f(ld<uint16_t>(b)) * 0.25f, _mm512_srli_epi64(qv, 28));
    signs = _mm512_permutex2var_epi8(k0, _mm512_and_si512(_mm512_multishift_epi64_epi8(ctrl, qv), _mm512_set1_epi8(0x7f)), k1);
    const __mmask64 h7 = _mm512_movepi8_mask(qi);
    clo = lut256(qi, h7, L0, L1, L2, L3);
    chi = lut256(qi, h7, H0, H1, H2, H3);
  }
  XEN_IQ512 void chunk(const uint8_t *, int c, __m512i &lo, __m512i &hi) const {
    __m512i codes = _mm512_and_si512(_mm512_multishift_epi64_epi8(vctl, _mm512_permutex2var_epi8(clo, ld512(tabs->p3[c]), chi)), _mm512_set1_epi8(7));
    const __mmask64 neg = _mm512_test_epi8_mask(_mm512_permutexvar_epi8(ld512(tabs->spread[c]), signs), bitpat);
    codes = _mm512_mask_add_epi8(codes, neg, codes, _mm512_set1_epi8(16));
    to_bf16_ilv(codes, tbl, lo, hi);
  }
};

// IQ2_S: qs[32] grid index bits 0..7, signs[32] (bit j of byte g = weight 8 g + j: the chunk's 64-bit mask as is), qh[8]
// index bits 8..9. The grid magnitudes 8, 25, 43 become codes 1, 3, 5 (>> 3).
template <>
struct Dec512<IqType::iq2_s> {
  __m512i rep4, shf, tbl;
  alignas(64) uint16_t idx[32];
  XEN_IQ512 Dec512() : tbl(word_table({0, 8, 0, 25, 0, 43})) {
    alignas(64) uint16_t r[32], s[32];
    for (int g = 0; g < 32; ++g) r[g] = static_cast<uint16_t>(g / 4), s[g] = static_cast<uint16_t>(2 * (g % 4));
    rep4 = _mm512_load_si512(r);
    shf = _mm512_load_si512(s);
  }
  XEN_IQ512 void prep(const uint8_t *b, float *sh) {  // sh = scales<iq2_s>: lane h = nibble h of the 8 scale bytes
    store_sh_nib(sh, half2f(ld<uint16_t>(b)) * 0.125f, ld<uint64_t>(b + iq::kIq2sScales));
    const __m512i lo = _mm512_cvtepu8_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(b + iq::kIq2sQs)));
    const __m512i qh = _mm512_permutexvar_epi16(rep4, _mm512_cvtepu8_epi16(_mm256_castsi128_si256(_mm_loadl_epi64(reinterpret_cast<const __m128i *>(b + iq::kIq2sQh)))));
    const __m512i hi = _mm512_slli_epi16(_mm512_and_si512(_mm512_srlv_epi16(qh, shf), _mm512_set1_epi16(3)), 8);
    _mm512_store_si512(idx, _mm512_or_si512(lo, hi));
  }
  XEN_IQ512 void chunk(const uint8_t *b, int c, __m512i &lo, __m512i &hi) const {
    const __m512i v = grid8(iq::iq2s_grid, idx + 8 * c);
    __m512i codes = _mm512_and_si512(_mm512_srli_epi16(v, 3), _mm512_set1_epi8(0x1f));
    codes = _mm512_mask_add_epi8(codes, _cvtu64_mask64(ld<uint64_t>(b + iq::kIq2sSigns + 8 * c)), codes, _mm512_set1_epi8(16));
    to_bf16(codes, tbl, lo, hi);
  }
};

// IQ2_XS: qs[32] u16: grid index bits 0..8, sign index bits 9..15 (ksigns_iq2xs), then scales[8]. The grid magnitudes
// 8, 25, 43 become codes 1, 3, 5 (>> 3), as IQ2_S.
template <>
struct Dec512<IqType::iq2_xs> {
  __m512i tbl, k0, k1;
  alignas(64) uint16_t idx[32];
  alignas(32) uint8_t sgn[32];
  XEN_IQ512 Dec512() : tbl(word_table({0, 8, 0, 25, 0, 43})), k0(ld512(iq::ksigns_iq2xs)), k1(ld512(iq::ksigns_iq2xs + 64)) {}
  XEN_IQ512 void prep(const uint8_t *b, float *sh) {
    store_sh_nib(sh, half2f(ld<uint16_t>(b)) * 0.125f, ld<uint64_t>(b + iq::kIq2xsScales));
    const __m512i q = ld512(b + iq::kIq2xsQs);
    _mm512_store_si512(idx, _mm512_and_si512(q, _mm512_set1_epi16(511)));
    const __m512i s = _mm512_permutex2var_epi8(k0, _mm512_srli_epi16(q, 9), k1);  // even bytes: the sign bytes
    _mm256_store_si256(reinterpret_cast<__m256i *>(sgn), _mm512_cvtepi16_epi8(_mm512_and_si512(s, _mm512_set1_epi16(255))));
  }
  XEN_IQ512 void chunk(const uint8_t *, int c, __m512i &lo, __m512i &hi) const {
    const __m512i v = grid8t(iq::iq2xs_grid, idx + 8 * c);
    __m512i codes = _mm512_and_si512(_mm512_srli_epi16(v, 3), _mm512_set1_epi8(0x1f));
    codes = _mm512_mask_add_epi8(codes, _cvtu64_mask64(ld<uint64_t>(sgn + 8 * c)), codes, _mm512_set1_epi8(16));
    to_bf16(codes, tbl, lo, hi);
  }
};

// IQ1_M: qs[32] index bits 0..7, qh[16] (nibble g % 2 of byte g / 2: index bits 8..10, bit 3 = negative delta),
// scales[8]. Grid bytes -1, 0, 1 + 1 = codes 0, 1, 2; a negative delta adds 3. Word table: 8 (grid + delta).
template <>
struct Dec512<IqType::iq1_m> {
  __m512i tbl, rep2, shf;
  alignas(64) uint16_t idx[32];
  uint32_t neg = 0;  // bit g = group g has the negative delta
  XEN_IQ512 Dec512() {
    alignas(64) uint16_t t[32] = {}, r[32], s[32];
    constexpr int v[6] = {-7, 1, 9, -9, -1, 7};
    for (int e = 0; e < 6; ++e) t[e] = bf_int(v[e]);
    for (int g = 0; g < 32; ++g) r[g] = static_cast<uint16_t>(g / 2), s[g] = static_cast<uint16_t>(4 * (g % 2));
    tbl = _mm512_load_si512(t);
    rep2 = _mm512_load_si512(r);
    shf = _mm512_load_si512(s);
  }
  XEN_IQ512 void prep(const uint8_t *b, float *sh) {  // sh = scales<iq1_m>: lane h = bits 3 (h % 4) of scale word h / 4
    const __m512i w = _mm512_permutexvar_epi32(_mm512_set_epi32(3, 3, 3, 3, 2, 2, 2, 2, 1, 1, 1, 1, 0, 0, 0, 0),
                                               _mm512_cvtepu16_epi32(_mm256_castsi128_si256(_mm_loadl_epi64(reinterpret_cast<const __m128i *>(b + iq::kIq1mScales)))));
    const __m512i n = _mm512_and_si512(_mm512_srlv_epi32(w, _mm512_set_epi32(9, 6, 3, 0, 9, 6, 3, 0, 9, 6, 3, 0, 9, 6, 3, 0)), _mm512_set1_epi32(7));
    const __m512i v = _mm512_add_epi32(_mm512_slli_epi32(n, 1), _mm512_set1_epi32(1));
    _mm512_store_ps(sh, _mm512_mul_ps(_mm512_set1_ps(iq1m_d(b)), _mm512_cvtepi32_ps(v)));
    const __m512i lo = _mm512_cvtepu8_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(b + iq::kIq1mQs)));
    const __m512i qh = _mm512_permutexvar_epi16(rep2, _mm512_cvtepu8_epi16(_mm256_castsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i *>(b + iq::kIq1mQh)))));
    const __m512i nib = _mm512_srlv_epi16(qh, shf);
    _mm512_store_si512(idx, _mm512_or_si512(lo, _mm512_slli_epi16(_mm512_and_si512(nib, _mm512_set1_epi16(7)), 8)));
    neg = _mm512_test_epi16_mask(nib, _mm512_set1_epi16(8));
  }
  XEN_IQ512 void chunk(const uint8_t *, int c, __m512i &lo, __m512i &hi) const {
    const __m512i v = grid8t(iq::iq1s_grid, idx + 8 * c);
    const uint64_t m = _pdep_u64((neg >> (8 * c)) & 255u, 0x0101010101010101ull) * 255u;
    __m512i codes = _mm512_add_epi8(v, _mm512_set1_epi8(1));
    codes = _mm512_mask_add_epi8(codes, _cvtu64_mask64(m), codes, _mm512_set1_epi8(3));
    to_bf16(codes, tbl, lo, hi);
  }
};

template <>
struct Dec512<IqType::iq1_s> {
  __m512i tbl, rep4, shf;
  alignas(64) uint16_t idx[32];
  uint32_t neg = 0;
  XEN_IQ512 Dec512() {
    alignas(64) uint16_t t[32] = {}, r[32], s[32];
    constexpr int v[6] = {-7, 1, 9, -9, -1, 7};
    for (int e = 0; e < 6; ++e) t[e] = bf_int(v[e]);
    for (int g = 0; g < 32; ++g) r[g] = static_cast<uint16_t>(g / 4), s[g] = static_cast<uint16_t>(3 * (g % 4));
    tbl = _mm512_load_si512(t);
    rep4 = _mm512_load_si512(r);
    shf = _mm512_load_si512(s);
  }
  XEN_IQ512 void prep(const uint8_t *b, float *sh) {
    scales<IqType::iq1_s>(b, sh);
    const __m512i lo = _mm512_cvtepu8_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(b + iq::kIq1sQs)));
    const __m512i qh = _mm512_permutexvar_epi16(rep4, _mm512_zextsi128_si512(_mm_loadu_si128(reinterpret_cast<const __m128i *>(b + iq::kIq1sQh))));
    const __m512i hi = _mm512_and_si512(_mm512_srlv_epi16(qh, shf), _mm512_set1_epi16(7));
    _mm512_store_si512(idx, _mm512_or_si512(lo, _mm512_slli_epi16(hi, 8)));
    neg = _mm512_test_epi16_mask(qh, _mm512_set1_epi16(static_cast<int16_t>(0x8000u)));
  }
  XEN_IQ512 void chunk(const uint8_t *, int c, __m512i &lo, __m512i &hi) const {
    const __m512i v = grid8t(iq::iq1s_grid, idx + 8 * c);
    const uint64_t m = _pdep_u64((neg >> (8 * c)) & 255u, 0x0101010101010101ull) * 255u;
    __m512i codes = _mm512_add_epi8(v, _mm512_set1_epi8(1));
    codes = _mm512_mask_add_epi8(codes, _cvtu64_mask64(m), codes, _mm512_set1_epi8(3));
    to_bf16(codes, tbl, lo, hi);
  }
};

template <>
struct Dec512<IqType::mxfp4> {
  __m512i tbl;
  XEN_IQ512 Dec512() {
    alignas(64) uint16_t t[32] = {};
    for (int e = 0; e < 16; ++e) t[e] = bf_int(DecMxfp4::values[e]);
    tbl = _mm512_load_si512(t);
  }
  XEN_IQ512 void prep(const uint8_t *b, float *sh) { scales<IqType::mxfp4>(b, sh); }
  XEN_IQ512 void chunk(const uint8_t *b, int, __m512i &lo, __m512i &) const {
    const __m256i q = _mm256_cvtepu8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i *>(b + 1)));
    const __m256i low = _mm256_and_si256(q, _mm256_set1_epi16(15));
    const __m512i idx = _mm512_inserti64x4(_mm512_castsi256_si512(low), _mm256_srli_epi16(q, 4), 1);
    lo = _mm512_permutexvar_epi16(idx, tbl);
  }
};

// IQ4_XS: qs[128]: sub-block ib = the low nibbles of qs[16 ib .. 16 ib + 15], then their high nibbles.
template <>
struct Dec512<IqType::iq4_xs> {
  __m512i tbl;
  XEN_IQ512 Dec512() {
    alignas(64) uint16_t t[32] = {};
    for (int e = 0; e < 16; ++e) t[e] = bf_int(iq::kvalues_iq4nl[e]);
    tbl = _mm512_load_si512(t);
  }
  XEN_IQ512 void prep(const uint8_t *b, float *sh) {  // sh = scales<iq4_xs>: lane j -> sub-block j / 2
    const __m512i lo = _mm512_set1_epi32(static_cast<int>(ld<uint32_t>(b + iq::kIq4xsScalesL)));
    const __m512i hi = _mm512_set1_epi32(static_cast<int>(ld<uint16_t>(b + iq::kIq4xsScalesH)));
    const __m512i l4 = _mm512_and_si512(_mm512_srlv_epi32(lo, _mm512_set_epi32(28, 28, 24, 24, 20, 20, 16, 16, 12, 12, 8, 8, 4, 4, 0, 0)), _mm512_set1_epi32(15));
    const __m512i h2 = _mm512_and_si512(_mm512_srlv_epi32(hi, _mm512_set_epi32(14, 14, 12, 12, 10, 10, 8, 8, 6, 6, 4, 4, 2, 2, 0, 0)), _mm512_set1_epi32(3));
    const __m512i ls = _mm512_sub_epi32(_mm512_or_si512(l4, _mm512_slli_epi32(h2, 4)), _mm512_set1_epi32(32));
    _mm512_store_ps(sh, _mm512_mul_ps(_mm512_set1_ps(half2f(ld<uint16_t>(b))), _mm512_cvtepi32_ps(ls)));
  }
  XEN_IQ512 void chunk(const uint8_t *b, int c, __m512i &lo, __m512i &hi) const {
    const __m256i m4 = _mm256_set1_epi8(15);
    const __m256i q = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(b + iq::kIq4xsQs + 32 * c));
    const __m256i nl = _mm256_and_si256(q, m4), nh = _mm256_and_si256(_mm256_srli_epi16(q, 4), m4);
    __m512i z = _mm512_inserti64x4(_mm512_castsi256_si512(nl), nh, 1);
    z = _mm512_shuffle_i64x2(z, z, 0xd8);  // [low nibbles 0-15, high 0-15, low 16-31, high 16-31]
    to_bf16(z, tbl, lo, hi);
  }
};

// IQ3_S: qs[64] grid index bits 0..7 (4 weights each), qh[8] index bit 8 (bit g % 8 of qh[g / 8]), signs[32] (bit j of
// byte i = weight 8 i + j: the chunk's 64-bit mask as is). The grid magnitudes are the odd numbers 1..15: their own codes.
template <>
struct Dec512<IqType::iq3_s> {
  __m512i tbl;
  XEN_IQ512 Dec512() : tbl(word_table({0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15})) {}
  XEN_IQ512 void prep(const uint8_t *b, float *sh) {  // sh = scales<iq3_s>: lane j = nibble j / 2 of the 4 scale bytes
    const __m512i s = _mm512_set1_epi32(static_cast<int>(ld<uint32_t>(b + iq::kIq3sScales)));
    const __m512i n = _mm512_and_si512(_mm512_srlv_epi32(s, _mm512_set_epi32(28, 28, 24, 24, 20, 20, 16, 16, 12, 12, 8, 8, 4, 4, 0, 0)), _mm512_set1_epi32(15));
    const __m512i v = _mm512_add_epi32(_mm512_slli_epi32(n, 1), _mm512_set1_epi32(1));
    _mm512_store_ps(sh, _mm512_mul_ps(_mm512_set1_ps(half2f(ld<uint16_t>(b))), _mm512_cvtepi32_ps(v)));
  }
  XEN_IQ512 void chunk(const uint8_t *b, int c, __m512i &lo, __m512i &hi) const {
    __m512i idx = _mm512_cvtepu8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i *>(b + iq::kIq3sQs + 16 * c)));
    idx = _mm512_mask_or_epi32(idx, _cvtu32_mask16(ld<uint16_t>(b + iq::kIq3sQh + 2 * c)), idx, _mm512_set1_epi32(256));
    __m512i codes = _mm512_i32gather_epi32(idx, iq::iq3s_grid, 4);
    codes = _mm512_mask_add_epi8(codes, _cvtu64_mask64(ld<uint64_t>(b + iq::kIq3sSigns + 8 * c)), codes, _mm512_set1_epi8(16));
    to_bf16(codes, tbl, lo, hi);
  }
};

// Q3_K: each 32-byte plane supplies bits for two consecutive groups in this chunk.
// A set hmask bit selects the nonnegative half of the table.
template <>
struct Dec512<IqType::q3_k> {
  __m512i tbl;
  XEN_IQ512 Dec512() : tbl(word_table({-4, -3, -2, -1, 0, 1, 2, 3})) {}
  XEN_IQ512 void prep(const uint8_t *b, float *sh) { scales<IqType::q3_k>(b, sh); }
  XEN_IQ512 void chunk(const uint8_t *b, int c, __m512i &lo, __m512i &hi) const {
    const __m256i q = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(b + 32 + (c / 2) * 32));
    const __m512i pair = _mm512_inserti64x4(_mm512_castsi256_si512(q), _mm256_srli_epi16(q, 2), 1);
    const __m512i codes = _mm512_and_si512(c & 1 ? _mm512_srli_epi16(pair, 4) : pair, _mm512_set1_epi8(3));
    const __m512i mask = _mm512_broadcast_i64x4(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(b)));
    const __m512i bit = _mm512_mask_blend_epi8(0xffffffff00000000ull, _mm512_set1_epi8(1 << (2 * c)), _mm512_set1_epi8(2 << (2 * c)));
    to_bf16(_mm512_mask_add_epi8(codes, _mm512_test_epi8_mask(mask, bit), codes, _mm512_set1_epi8(4)), tbl, lo, hi);
  }
};

// Q6_K: chunk c = 64 weights of half c / 2: the low (c even) or high (c odd) nibbles of the half's 64 ql bytes, with bits
// 0-1 and 2-3 (c even) or 4-5 and 6-7 (c odd) of its 32 qh bytes as bits 4-5. A 64-entry word table gives bf16(code - 32).
template <>
struct Dec512<IqType::q6_k> {
  __m512i t0, t1;
  XEN_IQ512 Dec512() {
    alignas(64) uint16_t a[32], b[32];
    for (int e = 0; e < 32; ++e) a[e] = bf_int(e - 32), b[e] = bf_int(e);
    t0 = _mm512_load_si512(a);
    t1 = _mm512_load_si512(b);
  }
  XEN_IQ512 void prep(const uint8_t *b, float *sh) {  // sh = scales<q6_k>
    const __m512i s = _mm512_cvtepi8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i *>(b + iq::kQ6kScales)));
    _mm512_store_ps(sh, _mm512_mul_ps(_mm512_set1_ps(half2f(ld<uint16_t>(b + iq::kQ6kD))), _mm512_cvtepi32_ps(s)));
  }
  XEN_IQ512 void chunk(const uint8_t *b, int c, __m512i &lo, __m512i &hi) const {
    const int n = c / 2, p = c % 2;
    const __m512i m4 = _mm512_set1_epi8(15), m2 = _mm512_set1_epi8(3);
    __m512i ql = ld512(b + iq::kQ6kQl + 64 * n);
    const __m256i qh = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(b + iq::kQ6kQh + 32 * n));
    __m512i h2 = _mm512_inserti64x4(_mm512_castsi256_si512(qh), _mm256_srli_epi16(qh, 2), 1);  // weights 0..31: bits 0-1; 32..63: bits 2-3
    if (p) ql = _mm512_srli_epi16(ql, 4), h2 = _mm512_srli_epi16(h2, 4);
    const __m512i codes = _mm512_or_si512(_mm512_and_si512(ql, m4), _mm512_slli_epi16(_mm512_and_si512(h2, m2), 4));
    lo = _mm512_permutex2var_epi16(t0, _mm512_cvtepu8_epi16(_mm512_castsi512_si256(codes)), t1);
    hi = _mm512_permutex2var_epi16(t0, _mm512_cvtepu8_epi16(_mm512_extracti64x4_epi64(codes, 1)), t1);
  }
};

// Q4_K: chunk c = 64 weights: the low nibbles of qs[32 c .. 32 c + 31] (weights 0..31), then their high nibbles. A 16-entry
// word table gives bf16(code). prep also gives mn = q4k_mins (the same bits).
template <>
struct Dec512<IqType::q4_k> {
  __m512i tbl, dup;
  __m256 mn;
  XEN_IQ512 Dec512()
      : tbl(word_table({0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15})), dup(_mm512_set_epi32(7, 7, 6, 6, 5, 5, 4, 4, 3, 3, 2, 2, 1, 1, 0, 0)),
        mn(_mm256_setzero_ps()) {}
  XEN_IQ512 void prep(const uint8_t *b, float *sh) {  // sh = scales<q4_k>: lane j -> 32-group j / 2
    // the 12 scale bytes a[4] | b[4] | c[4]: lo = [a & 63, b & 63] (scales and mins 0..3), hi = [c & 15, c >> 4] | [a >> 6, b >> 6] << 4 (4..7)
    const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i *>(b + iq::kQ4kScales));  // 12 scale bytes + 4 of qs
    const __m256i ab = _mm256_cvtepu8_epi32(raw);
    const __m128i c = _mm_cvtepu8_epi32(_mm_srli_si128(raw, 8));
    const __m256i lo = _mm256_and_si256(ab, _mm256_set1_epi32(63));
    const __m256i cc = _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_and_si128(c, _mm_set1_epi32(15))), _mm_srli_epi32(c, 4), 1);
    const __m256i hi = _mm256_or_si256(cc, _mm256_slli_epi32(_mm256_srli_epi32(ab, 6), 4));
    const __m256i sc = _mm256_permute2x128_si256(lo, hi, 0x20), m = _mm256_permute2x128_si256(lo, hi, 0x31);
    const __m512i sc2 = _mm512_permutexvar_epi32(dup, _mm512_castsi256_si512(sc));
    _mm512_store_ps(sh, _mm512_mul_ps(_mm512_set1_ps(half2f(ld<uint16_t>(b + iq::kQ4kD))), _mm512_cvtepi32_ps(sc2)));
    mn = _mm256_mul_ps(_mm256_set1_ps(half2f(ld<uint16_t>(b + iq::kQ4kDmin))), _mm256_cvtepi32_ps(m));
  }
  XEN_IQ512 void chunk(const uint8_t *b, int c, __m512i &lo, __m512i &hi) const {
    const __m256i m4 = _mm256_set1_epi8(15);
    const __m256i q = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(b + iq::kQ4kQs + 32 * c));
    lo = _mm512_permutexvar_epi16(_mm512_cvtepu8_epi16(_mm256_and_si256(q, m4)), tbl);
    hi = _mm512_permutexvar_epi16(_mm512_cvtepu8_epi16(_mm256_and_si256(_mm256_srli_epi16(q, 4), m4)), tbl);
  }
};

XEN_IQ512 inline float hsum16_512(__m512 a) {
  const __m256 s8 = _mm256_add_ps(_mm512_castps512_ps256(a), _mm256_castpd_ps(_mm512_extractf64x4_pd(_mm512_castps_pd(a), 1)));
  const __m128 s4 = _mm_add_ps(_mm256_castps256_ps128(s8), _mm256_extractf128_ps(s8, 1));
  const __m128 s2 = _mm_add_ps(s4, _mm_movehl_ps(s4, s4));
  return _mm_cvtss_f32(_mm_add_ss(s2, _mm_shuffle_ps(s2, s2, 1)));
}
XEN_IQ512 inline float hsum8_256(__m256 a) {
  const __m128 s4 = _mm_add_ps(_mm256_castps256_ps128(a), _mm256_extractf128_ps(a, 1));
  const __m128 s2 = _mm_add_ps(s4, _mm_movehl_ps(s4, s4));
  return _mm_cvtss_f32(_mm_add_ss(s2, _mm_shuffle_ps(s2, s2, 1)));
}
XEN_IQ512 void group_sums_512(const uint16_t *x, int nsb, float *xs) {  // = group_sums_scalar
  const __m512bh one = reinterpret_cast<__m512bh>(_mm512_set1_epi16(static_cast<short>(bf_int(1))));
  for (int g = 0; g < 8 * nsb; ++g) xs[g] = hsum16_512(_mm512_dpbf16_ps(_mm512_setzero_ps(), one, reinterpret_cast<__m512bh>(ld512(x + 32 * g))));
}
template <IqType T>
XEN_IQ512 inline __m512 scale_of(const float *sh, int q) {
  if constexpr (split_scale<T>) return _mm512_mask_blend_ps(0xff00, _mm512_set1_ps(sh[2 * q]), _mm512_set1_ps(sh[2 * q + 1]));
  else return _mm512_set1_ps(sh[2 * q]);
}

template <IqType T, int R>
XEN_IQ512 void rows16_512(const uint8_t *w0, size_t rs, int nsb, const uint16_t *const *xr, float (*out)[kW], int tail, int pfb,
                          [[maybe_unused]] const float (*xs)[kXsMax]) {
  constexpr int bb = iq_native_bytes(T), kb = iq_native_weights(T);
  Dec512<T> dec;
  alignas(64) float sh[16];
  // Prefetch the rows about pfb bytes ahead (kPfBytes), inside this tile only (the next tile is another job, often on
  // another core). The pool reads cold experts from DRAM: +15% on 1 thread, +20% on 8 (bench, 1 row); 1 KB and 4 KB
  // were slower. tail > 0 (the pool's fast schedule, moe_cpu_iq_pf.hpp): the next tile follows in the same job, so the
  // prefetch runs on into its first `tail` rows (rows 16.. at the same stride). Prefetches only: the sums are the same.
  const int rbytes = nsb * bb, pf = std::max(1, (pfb + rbytes - 1) / rbytes);
  for (int k = 1; k < std::min(pf, kW); ++k)
    for (int o = 0; o < rbytes; o += 64) _mm_prefetch(reinterpret_cast<const char *>(w0 + k * rs + o), _MM_HINT_T0);
  for (int i = 0; i < kW; ++i) {
    if (i + pf < kW + tail)
      for (int o = 0; o < rbytes; o += 64) _mm_prefetch(reinterpret_cast<const char *>(w0 + (i + pf) * rs + o), _MM_HINT_T0);
    __m512 acc[R];
    __m256 macc[R];
    for (int r = 0; r < R; ++r) acc[r] = _mm512_setzero_ps(), macc[r] = _mm256_setzero_ps();
    for (int sb = 0; sb < nsb; ++sb) {
      const uint8_t *b = w0 + i * rs + static_cast<size_t>(sb) * bb;
      dec.prep(b, sh);
      if constexpr (has_min<T>)
        for (int r = 0; r < R; ++r) macc[r] = _mm256_fmadd_ps(dec.mn, _mm256_loadu_ps(xs[r] + 8 * sb), macc[r]);
      for (int c = 0; 64 * c < kb; ++c) {
        __m512i lo, hi;
        dec.chunk(b, c, lo, hi);
        const __m512 s0 = scale_of<T>(sh, 2 * c);
        for (int r = 0; r < R; ++r) {
          const uint16_t *x = xr[r] + sb * kb + 64 * c;
          const __m512 d0 = _mm512_dpbf16_ps(_mm512_setzero_ps(), reinterpret_cast<__m512bh>(lo), reinterpret_cast<__m512bh>(ld512(x)));
          acc[r] = _mm512_fmadd_ps(d0, s0, acc[r]);
          if constexpr (kb >= 64) {
            const __m512 d1 = _mm512_dpbf16_ps(_mm512_setzero_ps(), reinterpret_cast<__m512bh>(hi), reinterpret_cast<__m512bh>(ld512(x + 32)));
            acc[r] = _mm512_fmadd_ps(d1, scale_of<T>(sh, 2 * c + 1), acc[r]);
          }
        }
      }
    }
    for (int r = 0; r < R; ++r) out[r][i] = has_min<T> ? hsum16_512(acc[r]) - hsum8_256(macc[r]) : hsum16_512(acc[r]);
  }
}

bool iq512_ok() {
  static const bool ok = [] {
    __builtin_cpu_init();
    return __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw") && __builtin_cpu_supports("avx512vl") &&
           __builtin_cpu_supports("avx512bf16") && __builtin_cpu_supports("avx512vbmi") && __builtin_cpu_supports("fma") &&
           __builtin_cpu_supports("bmi2");
  }();
  return ok;
}

// ---- dispatch ------------------------------------------------------------------------------------------------------
using Rows16 = void (*)(const uint8_t *, size_t, int, const uint16_t *const *, float (*)[kW], int, int, const float (*)[kXsMax]);
constexpr int kPfBytes = 2048;
template <IqType T>
Rows16 pick_r(bool simd, int r) {
  switch (r) {
    case 1: return simd ? rows16_512<T, 1> : rows16_scalar<T, 1>;
    case 2: return simd ? rows16_512<T, 2> : rows16_scalar<T, 2>;
    case 3: return simd ? rows16_512<T, 3> : rows16_scalar<T, 3>;
    default: return simd ? rows16_512<T, 4> : rows16_scalar<T, 4>;
  }
}
Rows16 pick(IqType t, bool simd, int r) {
  switch (t) {
    case IqType::iq2_xxs: return pick_r<IqType::iq2_xxs>(simd, r);
    case IqType::iq3_xxs: return pick_r<IqType::iq3_xxs>(simd, r);
    case IqType::iq2_s: return pick_r<IqType::iq2_s>(simd, r);
    case IqType::iq4_xs: return pick_r<IqType::iq4_xs>(simd, r);
    case IqType::iq3_s: return pick_r<IqType::iq3_s>(simd, r);
    case IqType::q3_k: return pick_r<IqType::q3_k>(simd, r);
    case IqType::q6_k: return pick_r<IqType::q6_k>(simd, r);
    case IqType::iq2_xs: return pick_r<IqType::iq2_xs>(simd, r);
    case IqType::iq1_m: return pick_r<IqType::iq1_m>(simd, r);
    case IqType::iq1_s: return pick_r<IqType::iq1_s>(simd, r);
    case IqType::mxfp4: return pick_r<IqType::mxfp4>(simd, r);
    case IqType::q4_k: return pick_r<IqType::q4_k>(simd, r);
    default: throw std::invalid_argument("moe_cpu_iq: expert type not supported on the CPU");
  }
}

// out[n][16] for the rows xr[0..n): chunks of up to 4 rows (the register budget). xs: the rows' group sums (q4_k)
void rows16(IqType t, MoeCpuIsa isa, const uint8_t *w0, size_t rs, int nsb, const uint16_t *const *xr, int n, float (*out)[kW], int tail, int pfb,
            const float (*xs)[kXsMax], int width = kW, splitmoe::TileRange live = {}) {
  if (isa == MoeCpuIsa::avx2 && splitmoe::avx2_format(t))
    return splitmoe::rows16_avx2(t, w0, rs, nsb, xr, n, out, width, live);
  const bool simd = isa == MoeCpuIsa::avx512bf16;
  for (int c = 0; c < n; c += 4) pick(t, simd, std::min(4, n - c))(w0, rs, nsb, xr + c, out + c, tail, pfb, xs + c);
}

// q4_k: the group sums of the batch's rows, xs[i] for row xr[i] (n <= kStepRows32, nsb <= 32 super-blocks).
void group_sums(bool simd, const uint16_t *const *xr, int n, int nsb, float (*xs)[kXsMax]) {
  if (8 * nsb > kXsMax) throw std::invalid_argument("moe_cpu_iq: q4_k rows of more than 8,192 weights");
  for (int i = 0; i < n; ++i) {
    if (simd) group_sums_512(xr[i], nsb, xs[i]);
    else group_sums_scalar(xr[i], nsb, xs[i]);
  }
}

// The rows a prefetch covers for kPfBytes of one stream (rows16_512's pf), and a prefetch of rows [0, k) at stride rs.
inline int pf_rows(int rbytes, int pfb) { return std::max(1, (pfb + rbytes - 1) / rbytes); }
inline void pf_lines(const uint8_t *w, size_t rs, int rbytes, int k, bool l2) {
  for (int i = 0; i < k; ++i)
    for (int o = 0; o < rbytes; o += 64) {
      if (l2) _mm_prefetch(reinterpret_cast<const char *>(w + i * rs + o), _MM_HINT_T1);
      else _mm_prefetch(reinterpret_cast<const char *>(w + i * rs + o), _MM_HINT_T0);
    }
}

// Row lists (any count, in batches of kStepRows32 per tile): x row xr[i] -> h row hr[i]; the mask forms below build the lists.
// A row's sums do not depend on the other rows (rows16: one fp32 sum per row in the same order for 1-4 rows), so the
// bits are the same in any batch.
void gate_up_rows_impl(MoeCpuIsa isa, const IqBlobLayout &l, const IqExpertView &v, float act_clamp, const uint16_t *const *xr, int nr, int t0,
                       int t1, uint16_t *const *hr, bool pf, int width = kW) {
  if (isa == MoeCpuIsa::avx512bf16 && !iq512_ok()) isa = MoeCpuIsa::none;
  const bool simd = isa == MoeCpuIsa::avx512bf16;
  const size_t rb = static_cast<size_t>(l.gu_row_bytes());
  const int nsb = l.hidden / iq_native_weights(l.gu);
  const bool avx2 = isa == MoeCpuIsa::avx2 && splitmoe::avx2_format(l.gu);
  const int pfb = kPfBytes, k = pf && (simd || avx2) ? std::min(width, pf_rows(static_cast<int>(rb), pfb)) : 0;
  alignas(64) float g[kStepRows32][kW], u[kStepRows32][kW];
  // q4_k: the rows' group sums, once for all the tiles when the rows are one batch
  const bool mins = l.gu == IqType::q4_k;
  alignas(64) float xs[kStepRows32][kXsMax];
  if (mins && nr <= kStepRows32) group_sums(simd, xr, nr, nsb, xs);
  for (int j = t0; j < t1; ++j) {
    const uint8_t *wg = v.gate + static_cast<size_t>(j) * width * rb, *wu = v.up + static_cast<size_t>(j) * width * rb;
    for (int b0 = 0; b0 < nr; b0 += kStepRows32) {
      const int nb = std::min(kStepRows32, nr - b0);
      const bool last = b0 + nb >= nr;
      if (mins && nr > kStepRows32) group_sums(simd, xr + b0, nb, nsb, xs);
      if (k && b0 == 0) pf_lines(wu, rb, static_cast<int>(rb), k, false);  // the up rows' start, while the gate rows run
      const bool paired = avx2 && l.gu == IqType::mxfp4 &&
                          splitmoe::avx2::try_mx_pairs(wg, rb, nsb, xr + b0, nb, g, width, wu, u);
      if (!paired) {
        rows16(l.gu, isa, wg, rb, nsb, xr + b0, nb, g, last && j + 1 < t1 ? k : 0, pfb, xs, width);
        rows16(l.gu, isa, wu, rb, nsb, xr + b0, nb, u, 0, pfb, xs, width);
      }
      for (int i = 0; i < nb; ++i)
        for (int n = 0; n < width; ++n) hr[b0 + i][j * width + n] = h_of(g[i][n], u[i][n], act_clamp);
    }
  }
}

void down_rows_impl(MoeCpuIsa isa, const IqBlobLayout &l, const IqExpertView &v, const uint16_t *const *hr, int nr, int t0, int t1,
                    float *const *yr, bool pf, int card = -1) {
  if (v.dn_stride < static_cast<uint32_t>(l.dn_row_bytes()))
    throw std::invalid_argument("moe_cpu_iq_down requires native GGUF rows, including shared boundary blocks");
  if (isa == MoeCpuIsa::avx512bf16 && !iq512_ok()) isa = MoeCpuIsa::none;
  const bool simd = isa == MoeCpuIsa::avx512bf16;
  const int pfb = kPfBytes, k = pf && simd ? pf_rows(l.dn_row_bytes(), pfb) : 0;
  alignas(64) float o[kStepRows32][kW];
  const bool mins = l.dn == IqType::q4_k;  // as gate_up_rows_impl
  splitmoe::TileRange live{};
  if (card >= 0 && isa == MoeCpuIsa::avx2 && l.h_pad && splitmoe::avx2_format(l.dn) && l.dn != IqType::mxfp4) {
    const int first = l.h_off(card) / 32;
    live = {first, first + l.inter_c() / 32};
  }
  alignas(64) float xs[kStepRows32][kXsMax];
  if (mins && nr <= kStepRows32) group_sums(simd, hr, nr, l.dn_nb(), xs);
  for (int t = t0; t < t1; ++t)
    for (int b0 = 0; b0 < nr; b0 += kStepRows32) {
      const int nb = std::min(kStepRows32, nr - b0);
      const bool last = b0 + nb >= nr;
      if (mins && nr > kStepRows32) group_sums(simd, hr + b0, nb, l.dn_nb(), xs);
      rows16(l.dn, isa, v.down + static_cast<size_t>(t) * kW * v.dn_stride, v.dn_stride, l.dn_nb(), hr + b0, nb, o,
             last && t + 1 < t1 ? k : 0, pfb, xs, kW, live);
      for (int i = 0; i < nb; ++i) std::memcpy(yr[b0 + i] + t * kW, o[i], sizeof o[i]);
    }
}

void gate_up_impl(MoeCpuIsa isa, const IqBlobLayout &l, const IqExpertView &v, float act_clamp, const uint16_t *x, int ldx, uint32_t mask, int t0,
                  int t1, uint16_t *h, bool pf, int width = kW) {
  int rr[kStepRows32];
  // A mixed-format pool can reserve the widest layer's scratch stride for all layers.
  const int nr = rows_of(mask, rr), hs = v.h_stride ? v.h_stride : l.dn_k();
  const uint16_t *xr[kStepRows32];
  uint16_t *hr[kStepRows32];
  for (int i = 0; i < nr; ++i) xr[i] = x + static_cast<size_t>(rr[i]) * ldx, hr[i] = h + static_cast<size_t>(rr[i]) * hs;
  gate_up_rows_impl(isa, l, v, act_clamp, xr, nr, t0, t1, hr, pf, width);
}

void down_impl(MoeCpuIsa isa, const IqBlobLayout &l, const IqExpertView &v, const uint16_t *h, uint32_t mask, int t0, int t1, float *y, int ldy,
               bool pf, int card = -1) {
  int rr[kStepRows32];
  const int nr = rows_of(mask, rr), hs = v.h_stride ? v.h_stride : l.dn_k();
  const uint16_t *hr[kStepRows32];
  float *yr[kStepRows32];
  for (int i = 0; i < nr; ++i) hr[i] = h + static_cast<size_t>(rr[i]) * hs + v.h_offset, yr[i] = y + static_cast<size_t>(rr[i]) * ldy;
  down_rows_impl(isa, l, v, hr, nr, t0, t1, yr, pf, card);
}

}  // namespace

void moe_cpu_iq_gate_up(MoeCpuIsa isa, const IqBlobLayout &l, const IqExpertView &v, float act_clamp, const uint16_t *x, int ldx, uint32_t mask,
                        int t0, int t1, uint16_t *h) {
  gate_up_impl(isa, l, v, act_clamp, x, ldx, mask, t0, t1, h, false);
}

void moe_cpu_iq_down(MoeCpuIsa isa, const IqBlobLayout &l, const IqExpertView &v, const uint16_t *h, uint32_t mask, int t0, int t1, float *y,
                     int ldy) {
  down_impl(isa, l, v, h, mask, t0, t1, y, ldy, false);
}

// The pool's fast schedule (moe_cpu_iq_pf.hpp): the same sums, more prefetch.
void moe_cpu_iq_gate_up_pf(MoeCpuIsa isa, const IqBlobLayout &l, const IqExpertView &v, float act_clamp, const uint16_t *x, int ldx, uint32_t mask,
                           int t0, int t1, uint16_t *h, int width) {
  gate_up_impl(isa, l, v, act_clamp, x, ldx, mask, t0, t1, h, true, width);
}
void moe_cpu_iq_down_pf(MoeCpuIsa isa, const IqBlobLayout &l, const IqExpertView &v, const uint16_t *h, uint32_t mask, int t0, int t1, float *y,
                        int ldy, int card) {
  down_impl(isa, l, v, h, mask, t0, t1, y, ldy, true, card);
}
void moe_cpu_iq_gate_up_rows(MoeCpuIsa isa, const IqBlobLayout &l, const IqExpertView &v, float act_clamp, const uint16_t *const *xr, int nr,
                             int t0, int t1, uint16_t *const *hr, bool pf) {
  gate_up_rows_impl(isa, l, v, act_clamp, xr, nr, t0, t1, hr, pf);
}
void moe_cpu_iq_down_rows(MoeCpuIsa isa, const IqBlobLayout &l, const IqExpertView &v, const uint16_t *const *hr, int nr, int t0, int t1,
                          float *const *yr, bool pf) {
  down_rows_impl(isa, l, v, hr, nr, t0, t1, yr, pf);
}
void moe_cpu_iq_lead_in(const IqBlobLayout &l, const IqExpertView &v, bool down, int t0, int bytes) {
  if (bytes <= 0) return;
  if (down) {
    const int rbytes = l.dn_row_bytes(), k = std::min(kW, std::max(1, (bytes + rbytes - 1) / rbytes));
    pf_lines(v.down + static_cast<size_t>(t0) * kW * v.dn_stride, v.dn_stride, rbytes, k, true);
  } else {
    const int rbytes = l.gu_row_bytes(), k = std::min(kW, std::max(1, (bytes + rbytes - 1) / rbytes));
    pf_lines(v.gate + static_cast<size_t>(t0) * kW * rbytes, static_cast<size_t>(rbytes), rbytes, k, true);
    pf_lines(v.up + static_cast<size_t>(t0) * kW * rbytes, static_cast<size_t>(rbytes), rbytes, k, true);
  }
}

}  // namespace xenithium::kernels
