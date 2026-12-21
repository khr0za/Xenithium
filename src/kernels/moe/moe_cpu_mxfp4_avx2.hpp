// Host-only XIQ tile kernel. Each output follows moe_cpu_iq.cpp's rows16_scalar
// lane order. Keep IEEE round-to-nearest, gradual underflow and no reassociation.
#pragma once

#include <immintrin.h>

#include <algorithm>
#include <array>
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

// Each IQ3_XXS sign index selects eight signed bytes for VPSIGNB.
// Expanding the 128 masks once avoids a serial bit-pack and unpack.
alignas(64) inline constexpr auto xxs_signs = [] {
  std::array<int64_t, 128> table{};
  for (unsigned i = 0; i < table.size(); ++i) {
    uint64_t v = 0;
    for (unsigned j = 0; j < 8; ++j)
      v |= uint64_t((iq::ksigns_iq2xs[i] >> j) & 1 ? 255 : 1) << (8 * j);
    table[i] = std::bit_cast<int64_t>(v);
  }
  return table;
}();

template <IqType T>
XEN_SPLIT_AVX2 inline __m256i iq3(const uint8_t *b, int q, float d, float &scale) {
  const auto indices = _mm_loadl_epi64(reinterpret_cast<const __m128i *>(b + 2 + 8 * q));
  auto idx = _mm256_cvtepu8_epi32(indices);
  if constexpr (T == IqType::iq3_xxs) {
    const auto mags = _mm256_i32gather_epi32(reinterpret_cast<const int *>(iq::iq3xxs_grid), idx, 4);
    uint32_t a;
    std::memcpy(&a, b + iq::kIq3xxsSs + q * 4, 4);
    scale = (d * 0.25f) * float(2 * (a >> 28) + 1);
    const auto signs = _mm256_set_epi64x(xxs_signs[(a >> 21) & 127], xxs_signs[(a >> 14) & 127],
                                         xxs_signs[(a >> 7) & 127], xxs_signs[a & 127]);
    return _mm256_sign_epi8(mags, signs);
  }
  idx = _mm256_or_si256(idx, _mm256_and_si256(spread(b[iq::kIq3sQh + q]), _mm256_set1_epi32(256)));
  const int s = (b[iq::kIq3sScales + q / 2] >> (4 * (q % 2))) & 15;
  scale = d * float(2 * s + 1);
  uint32_t signs;
  std::memcpy(&signs, b + iq::kIq3sSigns + q * 4, 4);
  const auto mags = _mm256_i32gather_epi32(reinterpret_cast<const int *>(iq::iq3s_grid), idx, 4);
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

// Bit 5 of each packed Q3_K scale selects the nonnegative half of
// [−32,31]. These little-endian masks select that bit in the left
// halves of groups [end,8). Right halves are one byte higher.
inline constexpr auto q3_suffix = [] {
  std::array<uint32_t, 9> masks{};
  for (int q = 7; q >= 0; --q) {
    const int half = 2 * q;
    masks[q] = masks[q + 1] | (1u << (8 * (half % 4) + 2 * (half / 4) + 1));
  }
  return masks;
}();

XEN_SPLIT_AVX2 inline float sum16(__m256 lo, __m256 hi) {
  const auto a = _mm256_add_ps(lo, hi);
  const auto b = _mm_add_ps(_mm256_castps256_ps128(a), _mm256_extractf128_ps(a, 1));
  const auto c = _mm_add_ps(b, _mm_movehl_ps(b, b));
  return _mm_cvtss_f32(_mm_add_ss(c, _mm_shuffle_ps(c, c, 1)));
}

// One signed byte pair and one bf16 pair per lane. Apply the scale only
// after the two FMAs, including for MXFP4 with a subnormal scale.
template <int R, bool Paired = false>
XEN_SPLIT_AVX2 inline void accumulate(__m128i w, const uint16_t *const *x, size_t offset, __m256 scale, __m256 *acc) {
  __m256 even, odd;
  if constexpr (Paired) {
    // Two independent word selectors, with no saturation. Use only in
    // the paired MXFP4 loop where these constants fit the register budget.
    const auto pairs = _mm256_cvtepi8_epi16(w);
    even = _mm256_cvtepi32_ps(_mm256_madd_epi16(pairs, _mm256_set1_epi32(1)));
    odd = _mm256_cvtepi32_ps(_mm256_madd_epi16(pairs, _mm256_set1_epi32(65536)));
  } else {
    const auto pairs = _mm256_cvtepi16_epi32(w);
    even = _mm256_cvtepi32_ps(_mm256_srai_epi32(_mm256_slli_epi32(pairs, 24), 24));
    odd = _mm256_cvtepi32_ps(_mm256_srai_epi32(pairs, 8));
  }
  for (int r = 0; r < R; ++r) {
    const auto v = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(x[r] + offset));
    const auto xo = _mm256_castsi256_ps(_mm256_and_si256(v, _mm256_set1_epi32(-65536)));
    const auto xe = _mm256_castsi256_ps(_mm256_slli_epi32(v, 16));
    auto dp = _mm256_fmadd_ps(odd, xo, _mm256_setzero_ps());
    dp = _mm256_fmadd_ps(even, xe, dp);
    acc[r] = _mm256_fmadd_ps(dp, scale, acc[r]);
  }
}

// Single-token MXFP4: share each activation load and BF16 expansion
// between two output columns. Each column still visits native 17-byte
// blocks in increasing order, including the ninth block on TP8.
XEN_SPLIT_AVX2 inline void mx_pair(const uint8_t *w, size_t stride, int blocks, const uint16_t *const *x, float *out) {
  __m256 lo[2]{}, hi[2]{};
  for (int b = 0; b < blocks; ++b) {
    const size_t k = size_t(b) * 32;
    for (int i = 0; i < 2; ++i) {
      const auto *p = w + i * stride + size_t(b) * 17;
      const auto scale = _mm256_set1_ps(DecMxfp4::scale(*p));
      const auto codes = e2m1(p + 1);
      accumulate<1, true>(_mm256_castsi256_si128(codes), x, k, scale, lo + i);
      accumulate<1, true>(_mm256_extracti128_si256(codes, 1), x, k + 16, scale, hi + i);
    }
  }
  out[0] = sum16(lo[0], hi[0]);
  out[1] = sum16(lo[1], hi[1]);
}

// Expand each BF16 pair once per worker tile, shared by all gate and up
// columns (or all down columns). Keep only one half of the 16 lanes live
// at a time so two columns at R=4 need eight YMM accumulators.
template <int R>
XEN_SPLIT_AVX2 inline void mx_pairs(const uint8_t *w, size_t stride, int blocks, const uint16_t *const *x,
                                   float (*out)[16], int columns, const uint8_t *up, float (*u)[16]) {
  constexpr int chunk = 16;
  struct Activation {
    __m256 even, odd;
  };
  Activation expanded[chunk][R];
  __m256 sums[2][32][R];
  const int total = up ? 2 * columns : columns;
  const auto lut = _mm_loadu_si128(reinterpret_cast<const __m128i *>(DecMxfp4::values));
  for (int start = 0; start < blocks; start += chunk) {
    const int count = std::min(chunk, blocks - start);
    for (int half = 0; half < 2; ++half) {
      for (int b = 0; b < count; ++b) {
        const size_t k = size_t(start + b) * 32 + 16 * half;
        for (int r = 0; r < R; ++r) {
          const auto v = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(x[r] + k));
          expanded[b][r].even = _mm256_castsi256_ps(_mm256_slli_epi32(v, 16));
          expanded[b][r].odd = _mm256_castsi256_ps(_mm256_and_si256(v, _mm256_set1_epi32(-65536)));
        }
      }
      for (int col = 0; col < total; col += 2) {
        const auto *row = (col < columns ? w + col * stride : up + (col - columns) * stride) + size_t(start) * 17;
        if (!half && stride > size_t(blocks) * 17 && col + 5 < columns)
          for (int i = 0; i < 2; ++i)
            for (int p = 0; p < count * 17; p += 64)
              _mm_prefetch(reinterpret_cast<const char *>(row + (4 + i) * stride + p), _MM_HINT_T0);
        __m256 acc[2][R];
        for (int i = 0; i < 2; ++i)
          for (int r = 0; r < R; ++r)
            acc[i][r] = start ? sums[half][col + i][r] : _mm256_setzero_ps();
        for (int b = 0; b < count; ++b) {
          for (int i = 0; i < 2; ++i) {
            const auto *p = row + i * stride + b * 17;
            const auto raw = _mm_loadu_si128(reinterpret_cast<const __m128i *>(p + 1));
            const auto q = _mm_and_si128(half ? _mm_srli_epi16(raw, 4) : raw, _mm_set1_epi8(15));
            const auto pairs = _mm256_cvtepi8_epi16(_mm_shuffle_epi8(lut, q));
            const auto even = _mm256_cvtepi32_ps(_mm256_madd_epi16(pairs, _mm256_set1_epi32(1)));
            const auto odd = _mm256_cvtepi32_ps(_mm256_madd_epi16(pairs, _mm256_set1_epi32(65536)));
            const auto scale = _mm256_set1_ps(DecMxfp4::scale(*p));
            for (int r = 0; r < R; ++r) {
              auto dp = _mm256_fmadd_ps(odd, expanded[b][r].odd, _mm256_setzero_ps());
              dp = _mm256_fmadd_ps(even, expanded[b][r].even, dp);
              acc[i][r] = _mm256_fmadd_ps(dp, scale, acc[i][r]);
            }
          }
        }
        // Carry the unreduced lane values across chunks in native block order.
        for (int i = 0; i < 2; ++i)
          for (int r = 0; r < R; ++r) sums[half][col + i][r] = acc[i][r];
      }
    }
  }
  for (int col = 0; col < columns; ++col)
    for (int r = 0; r < R; ++r) {
      out[r][col] = sum16(sums[0][col][r], sums[1][col][r]);
      if (up) u[r][col] = sum16(sums[0][columns + col][r], sums[1][columns + col][r]);
    }
}

inline bool try_mx_pairs(const uint8_t *w, size_t stride, int blocks, const uint16_t *const *x, int rows,
                         float (*out)[16], int columns, const uint8_t *up = nullptr, float (*u)[16] = nullptr) {
  if (rows < 2 || rows > 4 || columns < 2 || columns > 16 || (columns & 1) || blocks < 1 ||
      stride < size_t(blocks) * 17 || (up && !u) || !avx2_available())
    return false;
  switch (rows) {
    case 2: mx_pairs<2>(w, stride, blocks, x, out, columns, up, u); break;
    case 3: mx_pairs<3>(w, stride, blocks, x, out, columns, up, u); break;
    case 4: mx_pairs<4>(w, stride, blocks, x, out, columns, up, u); break;
  }
  return true;
}

template <IqType T, int R, bool Padded>
XEN_SPLIT_AVX2 inline void dot(const uint8_t *w, int nsb, const uint16_t *const *x, float (*out)[16], int col, TileRange live) {
  __m256 lo[R]{}, hi[R]{};
  for (int sb = 0; sb < nsb; ++sb) {
    const auto *b = w + size_t(sb) * iq_native_bytes(T);
    float d = 0;
    if constexpr (T == IqType::q3_k) d = half_scale(b + 108);
    else if constexpr (T != IqType::mxfp4) d = half_scale(b);
    int begin = 0, end = iq_native_weights(T) / 32;
    if constexpr (Padded) {
      // First and last GGUF blocks are shared with adjacent cards.
      // Leading +0 products leave the initial +0 unchanged. Retain the
      // full path for nonfinite d (0 * infinity must still produce NaN).
      if ((std::bit_cast<uint32_t>(d) & 0x7f800000u) != 0x7f800000u) {
        begin = std::max(0, live.begin - 8 * sb);
        end = std::min(8, live.end - 8 * sb);
      }
    }
    for (int q = begin; q < end; ++q) {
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
    if constexpr (Padded) {
      // Trailing pads can change -0 to +0. Preserve that rounding
      // without decoding codes or reading padded activations. IQ3's
      // multipliers are strictly positive, so every scale has d's sign.
      if (end < 8) {
        float left = d, right = d;
        if constexpr (T == IqType::q3_k) {
          // Adding a sequence of signed zeros preserves -0 iff every
          // added zero is negative. Fold the sign of d into all bits.
          uint32_t pos;
          std::memcpy(&pos, b + 104, sizeof pos);
          pos ^= 0u - (std::bit_cast<uint32_t>(d) >> 31);
          left = (pos & q3_suffix[end]) ? 1.f : -1.f;
          right = (pos & (q3_suffix[end] << 8)) ? 1.f : -1.f;
        }
        for (int r = 0; r < R; ++r) {
          lo[r] = _mm256_fmadd_ps(_mm256_setzero_ps(), _mm256_set1_ps(left), lo[r]);
          hi[r] = _mm256_fmadd_ps(_mm256_setzero_ps(), _mm256_set1_ps(right), hi[r]);
        }
      }
    }
  }
  for (int r = 0; r < R; ++r) out[r][col] = sum16(lo[r], hi[r]);
}

template <IqType T, bool Padded = false>
XEN_SPLIT_AVX2 inline void tile(const uint8_t *w, size_t stride, int nsb, const uint16_t *const *x, int rows, float (*out)[16],
                                int columns, TileRange live = {}) {
  const size_t bytes = size_t(nsb) * iq_native_bytes(T);
  for (int col = 0; col < columns; ++col) {
    const auto *row = w + col * stride;
    // GGUF down: only 153 of every 1224 bytes belong to this TP8
    // MXFP4 shard. Fetch just the live span, never the intervening cards.
    if (stride > bytes && col + 4 < columns) {
      for (size_t i = 0; i < bytes; i += 64)
        _mm_prefetch(reinterpret_cast<const char *>(row + 4 * stride + i), _MM_HINT_T0);
    }
    if constexpr (T == IqType::mxfp4) {
      if (rows == 1 && col + 1 < columns) {
        if (stride > bytes && col + 5 < columns)
          for (size_t i = 0; i < bytes; i += 64)
            _mm_prefetch(reinterpret_cast<const char *>(row + 5 * stride + i), _MM_HINT_T0);
        mx_pair(row, stride, nsb, x, out[0] + col);
        ++col;
        continue;
      }
    }
    int r = 0;
    for (; r + 4 <= rows; r += 4) dot<T, 4, Padded>(row, nsb, x + r, out + r, col, live);
    switch (rows - r) {
      case 3: dot<T, 3, Padded>(row, nsb, x + r, out + r, col, live); break;
      case 2: dot<T, 2, Padded>(row, nsb, x + r, out + r, col, live); break;
      case 1: dot<T, 1, Padded>(row, nsb, x + r, out + r, col, live); break;
    }
  }
}
#undef XEN_SPLIT_AVX2
}  // namespace avx2

// A pool worker owns up to 16 output columns. For an explicitly padded
// down row, live is the interval of 32-weight groups with non-padding
// activations. Outside it the pool guarantees BF16 +0. {} means all live.
// x points to rows of nsb native blocks (32 bf16 values for MXFP4, 256 otherwise). Weight stride is in bytes.
inline void rows16_avx2(IqType t, const uint8_t *w, size_t stride, int nsb, const uint16_t *const *x,
                        int rows, float (*out)[16], int columns = 16, TileRange live = {}) {
  if (rows < 1 || rows > 32 || columns < 1 || columns > 16 || nsb < 1 || stride < size_t(nsb) * iq_native_bytes(t))
    throw std::invalid_argument("Invalid XIQ tile dimensions");
  if (!avx2_available()) throw std::runtime_error("XIQ tile requires AVX2 and FMA");
  if (live.end || live.begin) {
    if (live.begin < 0 || live.begin >= 8 || live.end <= live.begin ||
        live.end <= (nsb - 1) * 8 || live.end > nsb * 8)
      throw std::invalid_argument("Invalid XIQ down window");
    switch (t) {
      case IqType::iq3_xxs: return avx2::tile<IqType::iq3_xxs, true>(w, stride, nsb, x, rows, out, columns, live);
      case IqType::iq3_s: return avx2::tile<IqType::iq3_s, true>(w, stride, nsb, x, rows, out, columns, live);
      case IqType::q3_k: return avx2::tile<IqType::q3_k, true>(w, stride, nsb, x, rows, out, columns, live);
      default: throw std::invalid_argument("Unsupported XIQ down window format");
    }
  }
  switch (t) {
    case IqType::mxfp4:
      if (avx2::try_mx_pairs(w, stride, nsb, x, rows, out, columns)) return;
      return avx2::tile<IqType::mxfp4>(w, stride, nsb, x, rows, out, columns);
    case IqType::iq3_xxs: return avx2::tile<IqType::iq3_xxs>(w, stride, nsb, x, rows, out, columns);
    case IqType::iq3_s: return avx2::tile<IqType::iq3_s>(w, stride, nsb, x, rows, out, columns);
    case IqType::q3_k: return avx2::tile<IqType::q3_k>(w, stride, nsb, x, rows, out, columns);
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
