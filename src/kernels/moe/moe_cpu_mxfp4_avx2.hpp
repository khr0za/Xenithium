// Host-only XIQ tile kernel. Each output follows moe_cpu_iq.cpp's rows16_scalar
// lane order. Keep IEEE round-to-nearest, gradual underflow and no reassociation.
#pragma once

#include <immintrin.h>

#include <algorithm>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>

#include "xenithium/kernels/moe/moe_iq.hpp"
#include "xenithium/kernels/moe/mxfp4.hpp"
#include "xenithium/kernels/tile/iq_tile.hpp"

namespace xenithium::kernels::splitmoe {

inline bool avx2_available() {
  return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
}

inline constexpr bool avx2_format(IqType t) {
  return t == IqType::mxfp4 || t == IqType::iq3_xxs || t == IqType::iq3_s || t == IqType::q3_k;
}

// First-touch the same contiguous tile ranges that the pinned workers use.
// For a card-local blob pass nodes=1. For a shared blob split by socket first.
struct TileRange {
  int begin, end;
};

inline TileRange numa_tiles(int tiles, int node, int nodes, int worker, int workers) {
  if (tiles < 0 || node < 0 || node >= nodes || worker < 0 || worker >= workers)
    throw std::invalid_argument("Invalid NUMA tile partition");
  const int first = int(int64_t(tiles) * node / nodes);
  const int64_t count = int64_t(tiles) * (node + 1) / nodes - first;
  return {first + int(count * worker / workers), first + int(count * (worker + 1) / workers)};
}

namespace avx2 {
#define XEN_SPLIT_AVX2 __attribute__((target("avx2,fma")))

inline float half_scale(const uint8_t *p) {
  const unsigned h = p[0] | (unsigned(p[1]) << 8);
  const unsigned e = (h >> 10) & 31, m = h & 1023;
  if (!e) return (h & 0x8000 ? -float(m) : float(m)) * 0x1p-24f;
  return std::bit_cast<float>(((h & 0x8000u) << 16) | ((e == 31 ? 255u : e + 112) << 23) | (m << 13));
}

// Low nibbles cover columns 0..15. High nibbles cover 16..31.
XEN_SPLIT_AVX2 inline __m256i e2m1(const uint8_t *codes) {
  const auto lut = _mm_loadu_si128(reinterpret_cast<const __m128i *>(DecMxfp4::values));
  const auto a = _mm_loadu_si128(reinterpret_cast<const __m128i *>(codes));
  const auto both = _mm256_set_m128i(_mm_srli_epi16(a, 4), a);
  return _mm256_shuffle_epi8(_mm256_broadcastsi128_si256(lut), _mm256_and_si256(both, _mm256_set1_epi8(15)));
}

// Expand one sign bit per weight in each little-endian group of eight.
XEN_SPLIT_AVX2 inline __m256i spread(uint8_t bits) {
  const auto masks = _mm256_setr_epi32(1, 2, 4, 8, 16, 32, 64, 128);
  return _mm256_cmpeq_epi32(_mm256_and_si256(_mm256_set1_epi32(bits), masks), masks);
}

template <IqType T>
XEN_SPLIT_AVX2 inline __m256i iq3(const uint8_t *b, int q, float d, float &scale) {
  const auto indices = _mm_loadl_epi64(reinterpret_cast<const __m128i *>(b + 2 + 8 * q));
  auto idx = _mm256_cvtepu8_epi32(indices);
  uint32_t signs;
  const uint32_t *grid;
  if constexpr (T == IqType::iq3_xxs) {
    grid = iq::iq3xxs_grid;
    uint32_t a;
    std::memcpy(&a, b + iq::kIq3xxsSs + q * 4, 4);
    scale = (d * 0.25f) * float(2 * (a >> 28) + 1);
    signs = 0;
    for (int i = 0; i < 4; ++i)
      signs |= uint32_t(iq::ksigns_iq2xs[(a >> (7 * i)) & 127]) << (8 * i);
  } else {
    grid = iq::iq3s_grid;
    idx = _mm256_or_si256(idx, _mm256_and_si256(spread(b[iq::kIq3sQh + q]), _mm256_set1_epi32(256)));
    const int s = (b[iq::kIq3sScales + q / 2] >> (4 * (q % 2))) & 15;
    scale = d * float(2 * s + 1);
    std::memcpy(&signs, b + iq::kIq3sSigns + q * 4, 4);
  }
  const auto mags = _mm256_i32gather_epi32(reinterpret_cast<const int *>(grid), idx, 4);
  const auto bytes = _mm256_cvtepu8_epi64(_mm_cvtsi32_si128(std::bit_cast<int>(signs)));
  const auto repeated = _mm256_shuffle_epi8(bytes, _mm256_set_epi64x(0x0808080808080808LL, 0, 0x0808080808080808LL, 0));
  const auto bits = _mm256_set1_epi64x(std::bit_cast<int64_t>(uint64_t{0x8040201008040201}));
  const auto neg = _mm256_cmpeq_epi8(_mm256_and_si256(repeated, bits), bits);
  return _mm256_sub_epi8(_mm256_xor_si256(mags, neg), neg);
}

// Q3_K stores four 2-bit planes in each 32-byte group. A cleared
// hmask bit subtracts four. The two halves have independent 6-bit scales.
XEN_SPLIT_AVX2 inline __m256i q3_codes(const uint8_t *b, int q) {
  const auto mask = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(b));
  const auto plane = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(b + 32 + 32 * (q / 4)));
  const auto shifted = _mm256_srl_epi16(plane, _mm_cvtsi32_si128(2 * (q % 4)));
  const auto low = _mm256_and_si256(shifted, _mm256_set1_epi8(3));
  const auto high = _mm256_and_si256(mask, _mm256_set1_epi8(static_cast<char>(1u << q)));
  const auto neg = _mm256_cmpeq_epi8(high, _mm256_setzero_si256());
  return _mm256_sub_epi8(low, _mm256_and_si256(neg, _mm256_set1_epi8(4)));
}

inline float q3_scale(const uint8_t *s, int half, float d) {
  const int low = (s[half % 8] >> (4 * (half / 8))) & 15;
  const int high = (s[8 + half % 4] >> (2 * (half / 4))) & 3;
  return d * float(low + 16 * high - 32);
}

XEN_SPLIT_AVX2 inline float sum16(__m256 lo, __m256 hi) {
  const auto a = _mm256_add_ps(lo, hi);
  const auto b = _mm_add_ps(_mm256_castps256_ps128(a), _mm256_extractf128_ps(a, 1));
  const auto c = _mm_add_ps(b, _mm_movehl_ps(b, b));
  return _mm_cvtss_f32(_mm_add_ss(c, _mm_shuffle_ps(c, c, 1)));
}

// One signed byte pair and one bf16 pair per lane. Apply the scale only
// after the two FMAs, including for MXFP4 with a subnormal scale.
template <int R>
XEN_SPLIT_AVX2 inline void accumulate(__m128i w, const uint16_t *const *x, size_t offset, __m256 scale, __m256 *acc) {
  const auto pairs = _mm256_cvtepi16_epi32(w);
  const auto even = _mm256_cvtepi32_ps(_mm256_srai_epi32(_mm256_slli_epi32(pairs, 24), 24));
  const auto odd = _mm256_cvtepi32_ps(_mm256_srai_epi32(pairs, 8));
  for (int r = 0; r < R; ++r) {
    const auto v = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(x[r] + offset));
    const auto xo = _mm256_castsi256_ps(_mm256_and_si256(v, _mm256_set1_epi32(-65536)));
    const auto xe = _mm256_castsi256_ps(_mm256_slli_epi32(v, 16));
    auto dp = _mm256_fmadd_ps(odd, xo, _mm256_setzero_ps());
    dp = _mm256_fmadd_ps(even, xe, dp);
    acc[r] = _mm256_fmadd_ps(dp, scale, acc[r]);
  }
}

template <IqType T, int R>
XEN_SPLIT_AVX2 inline void dot(const uint8_t *w, int nsb, const uint16_t *const *x, float (*out)[16], int col) {
  __m256 lo[R]{}, hi[R]{};
  for (int sb = 0; sb < nsb; ++sb) {
    const auto *b = w + size_t(sb) * iq_native_bytes(T);
    float d = 0;
    if constexpr (T == IqType::q3_k) d = half_scale(b + 108);
    else if constexpr (T != IqType::mxfp4) d = half_scale(b);
    for (int q = 0; q < iq_native_weights(T) / 32; ++q) {
      float left, right;
      __m256i codes;
      if constexpr (T == IqType::mxfp4) {
        left = right = DecMxfp4::scale(b[0]);
        codes = e2m1(b + 1);
      } else if constexpr (T == IqType::q3_k) {
        codes = q3_codes(b, q);
        left = q3_scale(b + 96, 2 * q, d);
        right = q3_scale(b + 96, 2 * q + 1, d);
      } else {
        codes = iq3<T>(b, q, d, left);
        right = left;
      }
      const size_t k = size_t(sb) * iq_native_weights(T) + q * 32;
      accumulate<R>(_mm256_castsi256_si128(codes), x, k, _mm256_set1_ps(left), lo);
      accumulate<R>(_mm256_extracti128_si256(codes, 1), x, k + 16, _mm256_set1_ps(right), hi);
    }
  }
  for (int r = 0; r < R; ++r) out[r][col] = sum16(lo[r], hi[r]);
}

template <IqType T>
XEN_SPLIT_AVX2 inline void tile(const uint8_t *w, size_t stride, int nsb, const uint16_t *const *x, int rows, float (*out)[16]) {
  for (int col = 0; col < 16; ++col) {
    const auto *row = w + col * stride;
    int r = 0;
    for (; r + 4 <= rows; r += 4) dot<T, 4>(row, nsb, x + r, out + r, col);
    switch (rows - r) {
      case 3: dot<T, 3>(row, nsb, x + r, out + r, col); break;
      case 2: dot<T, 2>(row, nsb, x + r, out + r, col); break;
      case 1: dot<T, 1>(row, nsb, x + r, out + r, col); break;
    }
  }
}
#undef XEN_SPLIT_AVX2
}  // namespace avx2

// A pool worker owns one 16-column output tile. No shared scratch or waits.
// x points to rows of nsb native blocks (32 bf16 values for MXFP4, 256 otherwise). Weight stride is in bytes.
inline void rows16_avx2(IqType t, const uint8_t *w, size_t stride, int nsb, const uint16_t *const *x,
                        int rows, float (*out)[16]) {
  if (rows < 1 || rows > 32 || nsb < 1 || stride < size_t(nsb) * iq_native_bytes(t))
    throw std::invalid_argument("Invalid XIQ tile dimensions");
  if (!avx2_available()) throw std::runtime_error("XIQ tile requires AVX2 and FMA");
  switch (t) {
    case IqType::mxfp4: return avx2::tile<IqType::mxfp4>(w, stride, nsb, x, rows, out);
    case IqType::iq3_xxs: return avx2::tile<IqType::iq3_xxs>(w, stride, nsb, x, rows, out);
    case IqType::iq3_s: return avx2::tile<IqType::iq3_s>(w, stride, nsb, x, rows, out);
    case IqType::q3_k: return avx2::tile<IqType::q3_k>(w, stride, nsb, x, rows, out);
    default: throw std::invalid_argument("Unsupported AVX2 XIQ format");
  }
}

// Each socket can submit a disjoint range to its own pool while device
// experts run. No cross-socket reduction. Output strides are in floats.
inline void gemm_avx2(IqType t, const uint8_t *w, size_t stride, int nsb, const uint16_t *const *x,
                      int rows, TileRange tiles, float *y, size_t ldy) {
  if (tiles.begin < 0 || tiles.end < tiles.begin || size_t(tiles.end) > ldy / 16)
    throw std::invalid_argument("Invalid XIQ output range");
  alignas(64) float tile[32][16];
  for (int i = tiles.begin; i < tiles.end; ++i) {
    const size_t col = size_t(i) * 16;
    rows16_avx2(t, w + col * stride, stride, nsb, x, rows, tile);
    for (int r = 0; r < rows; ++r) std::memcpy(y + r * ldy + col, tile[r], sizeof tile[r]);
  }
}

}  // namespace xenithium::kernels::splitmoe
