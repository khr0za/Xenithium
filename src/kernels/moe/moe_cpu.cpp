// Changed by khr0za.
// Xenithium · the decode MoE's optional CPU path for cold experts (moe_cpu.hpp).
#include "xenithium/kernels/moe/moe_cpu.hpp"
#include "xenithium/arch/deepseek41/mxfp4_e8m0_palette.hpp"
#include "xenithium/kernels/moe/iq_compact.hpp"
#include "moe_cpu_mxfp4_avx2.hpp"
#include "../../arch/deepseek41/engram_table.hpp"
#include "xenithium/kernels/moe/tp_blob.hpp"  // moe_check_span
#include "xenithium/kernels/pack.hpp"  // the gate|up codes' s4 order
#include "xenithium/kernels/rows.hpp"  // RowRange, kStepRows32
#include "moe_cpu_iq_pf.hpp"  // the fast schedule's kernel variants
#include "xenithium/util/env.hpp"

#include <immintrin.h>
#include <pthread.h>
#include <sched.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <thread>
#include <unordered_map>

namespace xenithium::kernels {
namespace {

constexpr int kW = 16, kGroup = 128, kHalf = 64, kBlock = 1024, kHalfBlock = 512;

inline float bf2f(uint16_t b) {
  uint32_t u = static_cast<uint32_t>(b) << 16;
  float f;
  std::memcpy(&f, &u, 4);
  return f;
}
inline uint16_t f2bf(float f) {  // round to nearest even (NaN stays NaN)
  uint32_t u;
  std::memcpy(&u, &f, 4);
  if ((u & 0x7fffffffu) > 0x7f800000u) return static_cast<uint16_t>((u >> 16) | 0x40u);
  u += 0x7fffu + ((u >> 16) & 1u);
  return static_cast<uint16_t>(u >> 16);
}
inline float half2f(uint16_t h) {  // IEEE fp16 -> fp32 (exact)
  const uint32_t s = (h & 0x8000u) << 16, e = (h >> 10) & 0x1fu, m = h & 0x3ffu;
  uint32_t u;
  if (e == 0) {
    if (m == 0) u = s;
    else {  // subnormal: normalise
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
  float f;
  std::memcpy(&f, &u, 4);
  return f;
}
// h = bf16(silu(bf16 g) bf16 u), the GPU path's form gb * sigmoid(gb) * ub with sigmoid = 1 / (1 + exp(-x))
inline uint16_t h_of(float g, float u) {
  const float gb = bf2f(f2bf(g)), ub = bf2f(f2bf(u));
  const float sg = 1.f / (1.f + std::exp(-gb));
  return f2bf(gb * sg * ub);
}

// Rows of a mask, ascending.
int rows_of(uint64_t mask, int *r) {
  int n = 0;
  for (; mask; mask &= mask - 1) r[n++] = __builtin_ctzll(mask);
  return n;
}

// ---- scalar (the canonical order: per (k, k+1) pair, acc = fma(q_{k+1} - 8, x_{k+1}, acc) then the even k, which is
// vdpbf16ps's order; AVX2 follows it, so all three agree bit for bit on normal inputs) -------------------------------
template <int R>
void gu_tile_scalar(const MoeCpuShape &s, const uint8_t *blob, const uint16_t *const *xr, int j, uint16_t *const *hr) {
  const int Ic = s.span.len, tic = Ic / kW, G = s.hidden / kGroup, KS = s.gu_ks;
  const uint16_t *scl = reinterpret_cast<const uint16_t *>(blob + s.gu_scales);
  float tot[2][R][kW] = {};
  for (int p = 0; p < KS; ++p) {
    float acc[2][R][kW] = {};
    for (int g = p * G / KS; g < (p + 1) * G / KS; ++g)
      for (int proj = 0; proj < 2; ++proj) {
        const uint8_t *c = blob + s.gu_codes + (static_cast<size_t>(g) * 2 * tic + proj * tic + j) * kBlock;
        float gs[R][kW] = {};
        for (int kp = 0; kp < kGroup / 2; ++kp)
          for (int n = 0; n < kW; ++n) {
            const uint8_t b = c[w4_s4_byte(2 * kp, n)] ^ kW4S4Flip;  // gate|up codes: the s4 order (pack.hpp)
            const float lo = static_cast<float>(static_cast<int>(b & 15) - 8), hi = static_cast<float>(static_cast<int>(b >> 4) - 8);
            for (int r = 0; r < R; ++r) {
              const uint16_t *x = xr[r] + g * kGroup + 2 * kp;
              gs[r][n] = std::fma(hi, bf2f(x[1]), gs[r][n]);
              gs[r][n] = std::fma(lo, bf2f(x[0]), gs[r][n]);
            }
          }
        for (int n = 0; n < kW; ++n) {
          const float sc = half2f(scl[static_cast<size_t>(g) * 2 * Ic + proj * Ic + j * kW + n]);
          for (int r = 0; r < R; ++r) acc[proj][r][n] = std::fma(gs[r][n], sc, acc[proj][r][n]);
        }
      }
    for (int proj = 0; proj < 2; ++proj)
      for (int r = 0; r < R; ++r)
        for (int n = 0; n < kW; ++n) tot[proj][r][n] += acc[proj][r][n];
  }
  for (int r = 0; r < R; ++r)
    for (int n = 0; n < kW; ++n) hr[r][j * kW + n] = h_of(tot[0][r][n], tot[1][r][n]);
}

template <int R>
void dn_tile_scalar(const MoeCpuShape &s, const uint8_t *blob, const uint16_t *const *hr, int t, float *const *yr) {
  const int H = s.hidden, tiles = H / kW, NH = s.span.len / kHalf, KS = s.dn_ks, hg0 = s.span.start / kHalf;
  const uint16_t *scl = reinterpret_cast<const uint16_t *>(blob + s.dn_scales);
  float tot[R][kW] = {};
  for (int p = 0; p < KS; ++p) {
    float acc[R][kW] = {};
    for (int g = p * NH / KS; g < (p + 1) * NH / KS; ++g) {
      const uint8_t *c = blob + s.dn_codes + (static_cast<size_t>(g) * tiles + t) * kHalfBlock;
      const int row = (hg0 + g) / 2 - hg0 / 2;
      float gs[R][kW] = {};
      for (int kp = 0; kp < kHalf / 2; ++kp)
        for (int n = 0; n < kW; ++n) {
          const uint8_t b = c[kp * kW + n];
          const float lo = static_cast<float>(static_cast<int>(b & 15) - 8), hi = static_cast<float>(static_cast<int>(b >> 4) - 8);
          for (int r = 0; r < R; ++r) {
            const uint16_t *h = hr[r] + g * kHalf + 2 * kp;
            gs[r][n] = std::fma(hi, bf2f(h[1]), gs[r][n]);
            gs[r][n] = std::fma(lo, bf2f(h[0]), gs[r][n]);
          }
        }
      for (int n = 0; n < kW; ++n) {
        const float sc = half2f(scl[static_cast<size_t>(row) * H + t * kW + n]);
        for (int r = 0; r < R; ++r) acc[r][n] = std::fma(gs[r][n], sc, acc[r][n]);
      }
    }
    for (int r = 0; r < R; ++r)
      for (int n = 0; n < kW; ++n) tot[r][n] += acc[r][n];
  }
  for (int r = 0; r < R; ++r) std::memcpy(yr[r] + t * kW, tot[r], sizeof tot[r]);
}

// ---- AVX-512 BF16 ----------------------------------------------------------------------------------------------
#define XEN_AVX512 __attribute__((target("avx512f,avx512bw,avx512vl,avx512bf16,f16c,fma")))
#define XEN_AVX2 __attribute__((target("avx2,fma,f16c")))

XEN_AVX512 inline __m512i lut512() {  // words 0..15: bf16(q - 8) (exact); the rest unused
  alignas(64) uint16_t w[32] = {};
  for (int q = 0; q < 16; ++q) w[q] = f2bf(static_cast<float>(q - 8));
  return _mm512_load_si512(w);
}
// 16 code bytes (one per column, low nibble k even, high nibble k odd) -> 16 (bf16 even, bf16 odd) pairs
XEN_AVX512 inline __m512bh pairs512(const uint8_t *p, __m512i lut) {
  const __m512i d = _mm512_cvtepu8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i *>(p)));
  const __m512i idx = _mm512_or_si512(_mm512_and_si512(d, _mm512_set1_epi32(15)), _mm512_slli_epi32(_mm512_and_si512(d, _mm512_set1_epi32(0xf0)), 12));
  return reinterpret_cast<__m512bh>(_mm512_permutexvar_epi16(idx, lut));
}
// pairs512 of pair row kp of an s4-ordered block (the gate|up codes, pack.hpp w4_blocks_to_s4): the 64 bytes of rows
// kp & ~3 .. kp | 3 are one dword per column, row kp in byte kp % 4; nibbles ^ 8 back to q. The same pairs.
XEN_AVX512 inline __m512bh s4_pairs512(const uint8_t *block, int kp, __m512i lut) {
  const __m512i w = _mm512_loadu_si512(block + (kp / 4) * 64);
  const __m512i d = _mm512_xor_si512(_mm512_and_si512(_mm512_srli_epi32(w, 8 * (kp % 4)), _mm512_set1_epi32(0xff)), _mm512_set1_epi32(kW4S4Flip));
  const __m512i idx = _mm512_or_si512(_mm512_and_si512(d, _mm512_set1_epi32(15)), _mm512_slli_epi32(_mm512_and_si512(d, _mm512_set1_epi32(0xf0)), 12));
  return reinterpret_cast<__m512bh>(_mm512_permutexvar_epi16(idx, lut));
}
XEN_AVX512 inline __m512bh xpair512(const uint16_t *x) {
  int32_t v;
  std::memcpy(&v, x, 4);
  return reinterpret_cast<__m512bh>(_mm512_set1_epi32(v));
}
XEN_AVX512 inline __m512 scale512(const uint16_t *p) { return _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(p))); }

template <int R>
XEN_AVX512 void gu_tile_512(const MoeCpuShape &s, const uint8_t *blob, const uint16_t *const *xr, int j, uint16_t *const *hr) {
  const int Ic = s.span.len, tic = Ic / kW, G = s.hidden / kGroup, KS = s.gu_ks;
  const uint16_t *scl = reinterpret_cast<const uint16_t *>(blob + s.gu_scales);
  const __m512i lut = lut512();
  __m512 tg[R], tu[R];
  for (int r = 0; r < R; ++r) tg[r] = tu[r] = _mm512_setzero_ps();
  for (int p = 0; p < KS; ++p) {
    __m512 ag[R], au[R];
    for (int r = 0; r < R; ++r) ag[r] = au[r] = _mm512_setzero_ps();
    for (int g = p * G / KS; g < (p + 1) * G / KS; ++g) {
      const uint8_t *cg = blob + s.gu_codes + (static_cast<size_t>(g) * 2 * tic + j) * kBlock;
      const uint8_t *cu = cg + static_cast<size_t>(tic) * kBlock;
      if (g + 1 < G) {  // the next group's two blocks (40 KB away: not a stream the prefetcher follows)
        for (int o = 0; o < kBlock; o += 64) {
          _mm_prefetch(reinterpret_cast<const char *>(cg + 2 * static_cast<size_t>(tic) * kBlock + o), _MM_HINT_T0);
          _mm_prefetch(reinterpret_cast<const char *>(cu + 2 * static_cast<size_t>(tic) * kBlock + o), _MM_HINT_T0);
        }
      }
      __m512 gg[R], gu[R];
      for (int r = 0; r < R; ++r) gg[r] = gu[r] = _mm512_setzero_ps();
      for (int kp = 0; kp < kGroup / 2; ++kp) {
        const __m512bh bg = s4_pairs512(cg, kp, lut), bu = s4_pairs512(cu, kp, lut);
        for (int r = 0; r < R; ++r) {
          const __m512bh xp = xpair512(xr[r] + g * kGroup + 2 * kp);
          gg[r] = _mm512_dpbf16_ps(gg[r], bg, xp);
          gu[r] = _mm512_dpbf16_ps(gu[r], bu, xp);
        }
      }
      const __m512 sg = scale512(scl + static_cast<size_t>(g) * 2 * Ic + j * kW), su = scale512(scl + static_cast<size_t>(g) * 2 * Ic + Ic + j * kW);
      for (int r = 0; r < R; ++r) {
        ag[r] = _mm512_fmadd_ps(gg[r], sg, ag[r]);
        au[r] = _mm512_fmadd_ps(gu[r], su, au[r]);
      }
    }
    for (int r = 0; r < R; ++r) {
      tg[r] = _mm512_add_ps(tg[r], ag[r]);
      tu[r] = _mm512_add_ps(tu[r], au[r]);
    }
  }
  for (int r = 0; r < R; ++r) {
    alignas(64) float g16[kW], u16[kW];
    _mm512_store_ps(g16, tg[r]);
    _mm512_store_ps(u16, tu[r]);
    for (int n = 0; n < kW; ++n) hr[r][j * kW + n] = h_of(g16[n], u16[n]);
  }
}

template <int R>
XEN_AVX512 void dn_tile_512(const MoeCpuShape &s, const uint8_t *blob, const uint16_t *const *hr, int t, float *const *yr) {
  const int H = s.hidden, tiles = H / kW, NH = s.span.len / kHalf, KS = s.dn_ks, hg0 = s.span.start / kHalf;
  const uint16_t *scl = reinterpret_cast<const uint16_t *>(blob + s.dn_scales);
  const __m512i lut = lut512();
  __m512 tot[R];
  for (int r = 0; r < R; ++r) tot[r] = _mm512_setzero_ps();
  for (int p = 0; p < KS; ++p) {
    __m512 acc[R];
    for (int r = 0; r < R; ++r) acc[r] = _mm512_setzero_ps();
    for (int g = p * NH / KS; g < (p + 1) * NH / KS; ++g) {
      const uint8_t *c = blob + s.dn_codes + (static_cast<size_t>(g) * tiles + t) * kHalfBlock;
      __m512 gs[R];
      for (int r = 0; r < R; ++r) gs[r] = _mm512_setzero_ps();
      for (int kp = 0; kp < kHalf / 2; ++kp) {
        const __m512bh b = pairs512(c + kp * kW, lut);
        for (int r = 0; r < R; ++r) gs[r] = _mm512_dpbf16_ps(gs[r], b, xpair512(hr[r] + g * kHalf + 2 * kp));
      }
      const int row = (hg0 + g) / 2 - hg0 / 2;
      const __m512 sc = scale512(scl + static_cast<size_t>(row) * H + t * kW);
      for (int r = 0; r < R; ++r) acc[r] = _mm512_fmadd_ps(gs[r], sc, acc[r]);
    }
    for (int r = 0; r < R; ++r) tot[r] = _mm512_add_ps(tot[r], acc[r]);
  }
  for (int r = 0; r < R; ++r) _mm512_storeu_ps(yr[r] + t * kW, tot[r]);
}

// ---- AVX2 + FMA (16 columns = two 8-lane halves; gate and up in two passes to keep the accumulators in registers) --
XEN_AVX2 inline void codes256(const uint8_t *p, __m256 *lo, __m256 *hi) {  // columns 0-7 -> [0], 8-15 -> [1]
  const __m128i b = _mm_loadu_si128(reinterpret_cast<const __m128i *>(p));
  const __m256 eight = _mm256_set1_ps(8.f);
  const __m256i d0 = _mm256_cvtepu8_epi32(b), d1 = _mm256_cvtepu8_epi32(_mm_srli_si128(b, 8));
  const __m256i m = _mm256_set1_epi32(15);
  lo[0] = _mm256_sub_ps(_mm256_cvtepi32_ps(_mm256_and_si256(d0, m)), eight);
  lo[1] = _mm256_sub_ps(_mm256_cvtepi32_ps(_mm256_and_si256(d1, m)), eight);
  hi[0] = _mm256_sub_ps(_mm256_cvtepi32_ps(_mm256_srli_epi32(d0, 4)), eight);
  hi[1] = _mm256_sub_ps(_mm256_cvtepi32_ps(_mm256_srli_epi32(d1, 4)), eight);
}
// codes256 of pair row kp of an s4-ordered block (the gate|up codes): row kp is byte kp % 4 of each column's dword in
// the 64 bytes at (kp / 4) * 64; nibbles ^ 8 back to q. The same values.
XEN_AVX2 inline void s4_codes256(const uint8_t *block, int kp, __m256 *lo, __m256 *hi) {
  const __m256 eight = _mm256_set1_ps(8.f);
  const __m256i byte = _mm256_set1_epi32(0xff), flip = _mm256_set1_epi32(kW4S4Flip), m = _mm256_set1_epi32(15);
  const __m128i shift = _mm_cvtsi32_si128(8 * (kp % 4));
  const uint8_t *p = block + (kp / 4) * 64;
  const __m256i d0 = _mm256_xor_si256(_mm256_and_si256(_mm256_srl_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(p)), shift), byte), flip);
  const __m256i d1 = _mm256_xor_si256(_mm256_and_si256(_mm256_srl_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(p + 32)), shift), byte), flip);
  lo[0] = _mm256_sub_ps(_mm256_cvtepi32_ps(_mm256_and_si256(d0, m)), eight);
  lo[1] = _mm256_sub_ps(_mm256_cvtepi32_ps(_mm256_and_si256(d1, m)), eight);
  hi[0] = _mm256_sub_ps(_mm256_cvtepi32_ps(_mm256_srli_epi32(d0, 4)), eight);
  hi[1] = _mm256_sub_ps(_mm256_cvtepi32_ps(_mm256_srli_epi32(d1, 4)), eight);
}
XEN_AVX2 inline __m256 bcast_bf(uint16_t v) { return _mm256_castsi256_ps(_mm256_set1_epi32(static_cast<int32_t>(static_cast<uint32_t>(v) << 16))); }
XEN_AVX2 inline void scale256(const uint16_t *p, __m256 *s) {
  s[0] = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i *>(p)));
  s[1] = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i *>(p + 8)));
}

// One projection's 16 columns of tile nt over groups [g0, g1) for R rows: acc += per group (sum) x scale
template <int R>
XEN_AVX2 void gu_part_256(const MoeCpuShape &s, const uint8_t *blob, const uint16_t *const *xr, int proj, int j, int g0, int g1, __m256 (*acc)[2]) {
  const int Ic = s.span.len, tic = Ic / kW;
  const uint16_t *scl = reinterpret_cast<const uint16_t *>(blob + s.gu_scales);
  for (int g = g0; g < g1; ++g) {
    const uint8_t *c = blob + s.gu_codes + (static_cast<size_t>(g) * 2 * tic + proj * tic + j) * kBlock;
    __m256 gs[R][2];
    for (int r = 0; r < R; ++r) gs[r][0] = gs[r][1] = _mm256_setzero_ps();
    for (int kp = 0; kp < kGroup / 2; ++kp) {
      __m256 lo[2], hi[2];
      s4_codes256(c, kp, lo, hi);
      for (int r = 0; r < R; ++r) {
        const uint16_t *x = xr[r] + g * kGroup + 2 * kp;
        const __m256 xa = bcast_bf(x[0]), xb = bcast_bf(x[1]);
        for (int h = 0; h < 2; ++h) {
          gs[r][h] = _mm256_fmadd_ps(hi[h], xb, gs[r][h]);
          gs[r][h] = _mm256_fmadd_ps(lo[h], xa, gs[r][h]);
        }
      }
    }
    __m256 sc[2];
    scale256(scl + static_cast<size_t>(g) * 2 * Ic + proj * Ic + j * kW, sc);
    for (int r = 0; r < R; ++r)
      for (int h = 0; h < 2; ++h) acc[r][h] = _mm256_fmadd_ps(gs[r][h], sc[h], acc[r][h]);
  }
}

template <int R>
XEN_AVX2 void gu_tile_256(const MoeCpuShape &s, const uint8_t *blob, const uint16_t *const *xr, int j, uint16_t *const *hr) {
  const int G = s.hidden / kGroup, KS = s.gu_ks;
  alignas(32) float tot[2][R][kW];
  for (int proj = 0; proj < 2; ++proj) {
    __m256 t[R][2];
    for (int r = 0; r < R; ++r) t[r][0] = t[r][1] = _mm256_setzero_ps();
    for (int p = 0; p < KS; ++p) {
      __m256 acc[R][2];
      for (int r = 0; r < R; ++r) acc[r][0] = acc[r][1] = _mm256_setzero_ps();
      gu_part_256<R>(s, blob, xr, proj, j, p * G / KS, (p + 1) * G / KS, acc);
      for (int r = 0; r < R; ++r)
        for (int h = 0; h < 2; ++h) t[r][h] = _mm256_add_ps(t[r][h], acc[r][h]);
    }
    for (int r = 0; r < R; ++r) {
      _mm256_store_ps(tot[proj][r], t[r][0]);
      _mm256_store_ps(tot[proj][r] + 8, t[r][1]);
    }
  }
  for (int r = 0; r < R; ++r)
    for (int n = 0; n < kW; ++n) hr[r][j * kW + n] = h_of(tot[0][r][n], tot[1][r][n]);
}

template <int R>
XEN_AVX2 void dn_tile_256(const MoeCpuShape &s, const uint8_t *blob, const uint16_t *const *hr, int t, float *const *yr) {
  const int H = s.hidden, tiles = H / kW, NH = s.span.len / kHalf, KS = s.dn_ks, hg0 = s.span.start / kHalf;
  const uint16_t *scl = reinterpret_cast<const uint16_t *>(blob + s.dn_scales);
  __m256 tot[R][2];
  for (int r = 0; r < R; ++r) tot[r][0] = tot[r][1] = _mm256_setzero_ps();
  for (int p = 0; p < KS; ++p) {
    __m256 acc[R][2];
    for (int r = 0; r < R; ++r) acc[r][0] = acc[r][1] = _mm256_setzero_ps();
    for (int g = p * NH / KS; g < (p + 1) * NH / KS; ++g) {
      const uint8_t *c = blob + s.dn_codes + (static_cast<size_t>(g) * tiles + t) * kHalfBlock;
      __m256 gs[R][2];
      for (int r = 0; r < R; ++r) gs[r][0] = gs[r][1] = _mm256_setzero_ps();
      for (int kp = 0; kp < kHalf / 2; ++kp) {
        __m256 lo[2], hi[2];
        codes256(c + kp * kW, lo, hi);
        for (int r = 0; r < R; ++r) {
          const uint16_t *h = hr[r] + g * kHalf + 2 * kp;
          const __m256 ha = bcast_bf(h[0]), hb = bcast_bf(h[1]);
          for (int q = 0; q < 2; ++q) {
            gs[r][q] = _mm256_fmadd_ps(hi[q], hb, gs[r][q]);
            gs[r][q] = _mm256_fmadd_ps(lo[q], ha, gs[r][q]);
          }
        }
      }
      const int row = (hg0 + g) / 2 - hg0 / 2;
      __m256 sc[2];
      scale256(scl + static_cast<size_t>(row) * H + t * kW, sc);
      for (int r = 0; r < R; ++r)
        for (int q = 0; q < 2; ++q) acc[r][q] = _mm256_fmadd_ps(gs[r][q], sc[q], acc[r][q]);
    }
    for (int r = 0; r < R; ++r)
      for (int q = 0; q < 2; ++q) tot[r][q] = _mm256_add_ps(tot[r][q], acc[r][q]);
  }
  for (int r = 0; r < R; ++r) {
    _mm256_storeu_ps(yr[r] + t * kW, tot[r][0]);
    _mm256_storeu_ps(yr[r] + t * kW + 8, tot[r][1]);
  }
}

// Rows in chunks of up to 4 (the register budget), per ISA.
template <typename F1, typename F2, typename F3, typename F4>
void by_rows(int nr, F1 f1, F2 f2, F3 f3, F4 f4) {
  for (int c = 0; c < nr; c += 4) {
    switch (std::min(4, nr - c)) {
      case 1: f1(c); break;
      case 2: f2(c); break;
      case 3: f3(c); break;
      default: f4(c); break;
    }
  }
}

}  // namespace

MoeCpuIsa moe_cpu_detect(const std::string &want) {
  __builtin_cpu_init();
  const bool a512 = __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw") && __builtin_cpu_supports("avx512vl") &&
                    __builtin_cpu_supports("avx512bf16");
  const bool a2 = splitmoe::avx2_available() && __builtin_cpu_supports("f16c");
  if (want == "avx512") return a512 ? MoeCpuIsa::avx512bf16 : MoeCpuIsa::none;
  if (want == "avx2") return a2 ? MoeCpuIsa::avx2 : MoeCpuIsa::none;
  return a512 ? MoeCpuIsa::avx512bf16 : a2 ? MoeCpuIsa::avx2 : MoeCpuIsa::none;
}

const char *moe_cpu_isa_name(MoeCpuIsa isa) {
  switch (isa) {
    case MoeCpuIsa::avx512bf16: return "avx512-bf16";
    case MoeCpuIsa::avx2: return "avx2";
    default: return "scalar";
  }
}

void moe_cpu_gate_up_rows(MoeCpuIsa isa, const MoeCpuShape &s, const uint8_t *blob, const uint16_t *const *xr, int nr, int t0, int t1,
                          uint16_t *const *hr) {
  for (int j = t0; j < t1; ++j) {
    if (isa == MoeCpuIsa::avx512bf16)
      by_rows(nr, [&](int c) { gu_tile_512<1>(s, blob, xr + c, j, hr + c); }, [&](int c) { gu_tile_512<2>(s, blob, xr + c, j, hr + c); },
              [&](int c) { gu_tile_512<3>(s, blob, xr + c, j, hr + c); }, [&](int c) { gu_tile_512<4>(s, blob, xr + c, j, hr + c); });
    else if (isa == MoeCpuIsa::avx2)
      by_rows(nr, [&](int c) { gu_tile_256<1>(s, blob, xr + c, j, hr + c); }, [&](int c) { gu_tile_256<2>(s, blob, xr + c, j, hr + c); },
              [&](int c) { gu_tile_256<3>(s, blob, xr + c, j, hr + c); }, [&](int c) { gu_tile_256<4>(s, blob, xr + c, j, hr + c); });
    else
      by_rows(nr, [&](int c) { gu_tile_scalar<1>(s, blob, xr + c, j, hr + c); }, [&](int c) { gu_tile_scalar<2>(s, blob, xr + c, j, hr + c); },
              [&](int c) { gu_tile_scalar<3>(s, blob, xr + c, j, hr + c); }, [&](int c) { gu_tile_scalar<4>(s, blob, xr + c, j, hr + c); });
  }
}

void moe_cpu_down_rows(MoeCpuIsa isa, const MoeCpuShape &s, const uint8_t *blob, const uint16_t *const *hr, int nr, int t0, int t1,
                       float *const *yr) {
  for (int t = t0; t < t1; ++t) {
    if (isa == MoeCpuIsa::avx512bf16)
      by_rows(nr, [&](int c) { dn_tile_512<1>(s, blob, hr + c, t, yr + c); }, [&](int c) { dn_tile_512<2>(s, blob, hr + c, t, yr + c); },
              [&](int c) { dn_tile_512<3>(s, blob, hr + c, t, yr + c); }, [&](int c) { dn_tile_512<4>(s, blob, hr + c, t, yr + c); });
    else if (isa == MoeCpuIsa::avx2)
      by_rows(nr, [&](int c) { dn_tile_256<1>(s, blob, hr + c, t, yr + c); }, [&](int c) { dn_tile_256<2>(s, blob, hr + c, t, yr + c); },
              [&](int c) { dn_tile_256<3>(s, blob, hr + c, t, yr + c); }, [&](int c) { dn_tile_256<4>(s, blob, hr + c, t, yr + c); });
    else
      by_rows(nr, [&](int c) { dn_tile_scalar<1>(s, blob, hr + c, t, yr + c); }, [&](int c) { dn_tile_scalar<2>(s, blob, hr + c, t, yr + c); },
              [&](int c) { dn_tile_scalar<3>(s, blob, hr + c, t, yr + c); }, [&](int c) { dn_tile_scalar<4>(s, blob, hr + c, t, yr + c); });
  }
}

void moe_cpu_gate_up(MoeCpuIsa isa, const MoeCpuShape &s, const uint8_t *blob, const uint16_t *x, int ldx, uint64_t mask, int t0, int t1, uint16_t *h) {
  int rr[kMoeCpuRows];
  const int nr = rows_of(mask, rr);
  const uint16_t *xr[kMoeCpuRows];
  uint16_t *hr[kMoeCpuRows];
  for (int i = 0; i < nr; ++i) xr[i] = x + static_cast<size_t>(rr[i]) * ldx, hr[i] = h + static_cast<size_t>(rr[i]) * s.span.len;
  moe_cpu_gate_up_rows(isa, s, blob, xr, nr, t0, t1, hr);
}

void moe_cpu_down(MoeCpuIsa isa, const MoeCpuShape &s, const uint8_t *blob, const uint16_t *h, uint64_t mask, int t0, int t1, float *y, int ldy) {
  int rr[kMoeCpuRows];
  const int nr = rows_of(mask, rr);
  const uint16_t *hr[kMoeCpuRows];
  float *yr[kMoeCpuRows];
  for (int i = 0; i < nr; ++i) hr[i] = h + static_cast<size_t>(rr[i]) * s.span.len, yr[i] = y + static_cast<size_t>(rr[i]) * ldy;
  moe_cpu_down_rows(isa, s, blob, hr, nr, t0, t1, yr);
}

// ---- the pool ------------------------------------------------------------------------------------------------------
namespace {
thread_local bool worker_pinned = false;

// The resident AVX2 schedule claims up to four jobs at once. Bring in at
// most 16 lines of the next job, split equally between gate and up.
void prefetch_iq_job(const IqBlobLayout &l, const IqExpertView &v, bool down, int tile, int gu_width, int lead) {
  const IqType type = down ? l.dn : l.gu;
  if (type != IqType::mxfp4 && type != IqType::q4_k && type != IqType::iq3_xxs && type != IqType::iq3_s) return;
  const int width = down ? kW : gu_width;
  const int bytes = down ? l.dn_row_bytes() : l.gu_row_bytes();
  const size_t stride = down ? v.dn_stride : static_cast<size_t>(bytes);
  if (bytes <= 0 || stride < static_cast<size_t>(bytes)) return;
  const size_t start = static_cast<size_t>(tile) * width * stride;
  const int budget = std::min(lead, down ? 1024 : 512);
  auto stream = [&](const uint8_t *base) {
    // A mapped down row can contain other cards' blocks. Skip those
    // bytes. Packed rows form one span even with a 153-byte row.
    const bool packed = stride == static_cast<size_t>(bytes);
    const int span = packed ? width * bytes : bytes;
    int left = budget;
    for (int r = 0; r < (packed ? 1 : width) && left > 0; ++r) {
      const char *row = reinterpret_cast<const char *>(base + start + r * stride);
      for (int b = 0; b < span && left > 0; b += 64, left -= 64) {
        if (budget - left < 256) _mm_prefetch(row + b, _MM_HINT_T1);
        else _mm_prefetch(row + b, _MM_HINT_T2);
      }
    }
  };
  if (down) stream(v.down);
  else {
    stream(v.gate);
    stream(v.up);
  }
}

// The native mask kernels accept 32 rows. Rebase a high-only mask without
// changing its tile width. For a mixed mask, gather both halves into the
// same row list and let the existing kernel batch the active rows.
void pool_iq_gate_up(MoeCpuIsa isa, const IqBlobLayout &l, const IqExpertView &v, float clamp, const uint16_t *x, int ldx,
                     uint64_t mask, int t0, int t1, uint16_t *h, bool pf = false, int width = kW) {
  const uint32_t lo = static_cast<uint32_t>(mask), hi = static_cast<uint32_t>(mask >> 32);
  const int hs = v.h_stride ? v.h_stride : l.dn_k();
  if (!lo || !hi) {
    const int base = hi ? kStepRows32 : 0;
    if (pf) moe_cpu_iq_gate_up_pf(isa, l, v, clamp, x + base * ldx, ldx, lo | hi, t0, t1, h + base * hs, width);
    else moe_cpu_iq_gate_up(isa, l, v, clamp, x + base * ldx, ldx, lo | hi, t0, t1, h + base * hs);
    return;
  }
  const uint16_t *xr[kMoeCpuRows];
  uint16_t *hr[kMoeCpuRows];
  int n = 0;
  for (; mask; mask &= mask - 1) {
    const int r = __builtin_ctzll(mask);
    xr[n] = x + r * ldx;
    hr[n++] = h + r * hs;
  }
  moe_cpu_iq_gate_up_rows(isa, l, v, clamp, xr, n, t0, t1, hr, pf);
}

void pool_iq_down(MoeCpuIsa isa, const IqBlobLayout &l, const IqExpertView &v, const uint16_t *h, uint64_t mask,
                  int t0, int t1, float *y, int ldy, bool pf = false, int card = -1) {
  const uint32_t lo = static_cast<uint32_t>(mask), hi = static_cast<uint32_t>(mask >> 32);
  const int hs = v.h_stride ? v.h_stride : l.dn_k();
  // Preserve the AVX2 card-specific live K range for padded down tiles.
  if (!lo || !hi || (card >= 0 && l.h_pad && l.dn != IqType::mxfp4)) {
    for (int base = 0; base < kMoeCpuRows; base += kStepRows32) {
      const uint32_t bits = base ? hi : lo;
      if (!bits) continue;
      if (pf) moe_cpu_iq_down_pf(isa, l, v, h + base * hs, bits, t0, t1, y + base * ldy, ldy, card);
      else moe_cpu_iq_down(isa, l, v, h + base * hs, bits, t0, t1, y + base * ldy, ldy);
    }
    return;
  }
  const uint16_t *hr[kMoeCpuRows];
  float *yr[kMoeCpuRows];
  int n = 0;
  for (; mask; mask &= mask - 1) {
    const int r = __builtin_ctzll(mask);
    hr[n] = h + r * hs + v.h_offset;
    yr[n++] = y + r * ldy;
  }
  moe_cpu_iq_down_rows(isa, l, v, hr, n, t0, t1, yr, pf);
}

constexpr int kDnChunk = 8;  // down tiles per job (2.5 KB of codes each; a gate_up job reads 40 KB)
inline void cpu_relax() { _mm_pause(); }
using clk = std::chrono::steady_clock;
inline uint32_t vload(const uint32_t *p) { return __atomic_load_n(p, __ATOMIC_ACQUIRE); }
inline void vstore(uint32_t *p, uint32_t v) { __atomic_store_n(p, v, __ATOMIC_RELEASE); }
void nap() {
  const timespec ts{0, 50000};
  nanosleep(&ts, nullptr);
}
int env_int(const char *name, int def, int lo, int hi) {
  const std::optional<long long> v = util::env_int(name);
  return v ? static_cast<int>(std::clamp<long long>(*v, lo, hi)) : def;
}
// "0-7,16-19" -> {0..7, 16..19}; empty or unset -> {}; a bad list throws
std::vector<int> core_list(const char *name) {
  std::vector<int> out;
  const std::optional<std::string_view> v = util::env_text(name);
  if (!v) return out;
  const std::string t(*v);
  size_t i = 0;
  while (i < t.size()) {
    size_t j = t.find(',', i);
    if (j == std::string::npos) j = t.size();
    const std::string part = t.substr(i, j - i);
    int a = -1, b = -1;
    const int got = std::sscanf(part.c_str(), "%d-%d", &a, &b);
    if (got == 1) b = a;
    if (got < 1 || a < 0 || b < a || b > 1023) throw std::invalid_argument(std::string("MoeCpuPool: bad core list in ") + name);
    for (int c = a; c <= b; ++c) out.push_back(c);
    i = j + 1;
  }
  return out;
}

// The CPUs in this process's mask on a host with two sockets: the first CPU of each core by socket, and the core's other
// CPU in sibling[first] (0: not in the mask). False: another topology, or it cannot be read.
bool socket_cores(std::vector<int> (&cores)[2], int (&sibling)[CPU_SETSIZE]) {
  std::string online;
  cpu_set_t allowed;
  if (!(std::ifstream("/sys/devices/system/node/online") >> online) || online != "0-1" ||
      sched_getaffinity(0, sizeof allowed, &allowed) != 0) return false;
  for (int cpu = 0; cpu < CPU_SETSIZE; ++cpu) {
    if (!CPU_ISSET(cpu, &allowed)) continue;
    const std::string path = "/sys/devices/system/cpu/cpu" + std::to_string(cpu);
    int first = -1;
    if (!(std::ifstream(path + "/topology/thread_siblings_list") >> first)) return false;
    if (first < 0 || first >= CPU_SETSIZE) return false;
    if (first != cpu) {
      sibling[first] = cpu;
      continue;
    }
    const int node = access((path + "/node0").c_str(), F_OK) == 0 ? 0 : 1;
    if (node && access((path + "/node1").c_str(), F_OK) != 0) return false;
    cores[node].push_back(cpu);
  }
  return true;
}

// The model supplies [card * threads, (card + 1) * threads). On two
// 48-core sockets, 8 threads/card would put six groups on one node
// and two on the other. TP8 and PP2 use the same 4+4 card order.
// An explicit pin list overrides the default for that card alone.
std::vector<int> numa_cores(const MoeCpuShape &s, const MoeCpuOptions &o) {
  if (!s.iq || o.isa != MoeCpuIsa::avx2 || (s.cards != 4 && s.cards != 8) || s.card < 0 || s.card >= 8 ||
      s.hidden != 5120 || s.span.len != 2304 / s.cards || o.first_core != s.card * o.threads) return {};
  std::vector<int> cores[2];
  int sibling[CPU_SETSIZE] = {};
  if (!socket_cores(cores, sibling)) return {};
  const auto count = static_cast<size_t>(4 * o.threads);
  for (auto &ids : cores) {
    if (ids.size() < count) return {};
    // PP2 keeps primary CPUs on both sockets. Its exchange threads take
    // other CPUs (moe_cpu_helper_cpu).
    if (s.cards == 4) continue;
    // Model::setup_exchange reserves CPU 8 * threads for its worker.
    if (ids.size() > count) ids.erase(std::remove(ids.begin(), ids.end(), 8 * o.threads), ids.end());
    // Engram's async projection pins one worker on the *first* CPU
    // of each physical core. Avoid scheduling a spinning MoE worker
    // on that same logical CPU. Keep the last sibling for RT dispatch.
    for (int &id : ids)
      if (id != ids.back() && sibling[id] && sibling[id] != 8 * o.threads) id = sibling[id];
  }
  return arch::deepseek41::moe_card_cores(cores, s.card, o.threads);
}
}  // namespace

int moe_cpu_fit_threads(int threads) {
  std::vector<int> cores[2];
  int sibling[CPU_SETSIZE] = {};
  if (!socket_cores(cores, sibling)) return threads;
  const int fit = static_cast<int>(std::min(cores[0].size(), cores[1].size()) / 4);
  return fit > 0 ? std::min(threads, fit) : threads;
}

int moe_cpu_helper_cpu(int socket, int threads) {
  std::vector<int> cores[2];
  int sibling[CPU_SETSIZE] = {};
  if (socket < 0 || socket > 1 || threads < 1 || !socket_cores(cores, sibling)) return -1;
  const std::vector<int> &own = cores[socket];
  std::vector<int> cpus(own.begin() + static_cast<std::ptrdiff_t>(std::min(own.size(), static_cast<size_t>(4 * threads))), own.end());
  for (size_t i = 0; i < own.size(); ++i)
    if (sibling[own[i]] && i % static_cast<size_t>(threads) != 0) cpus.push_back(sibling[own[i]]);  // not a poller's core
  for (const int id : cpus)
    if (std::find(cpus.begin(), cpus.end(), id + 1) != cpus.end()) return id;
  return -1;
}

MoeCpuPool::MoeCpuPool(const MoeCpuShape &s, const MoeCpuOptions &o, MoeCpuMail *mail, const uint16_t *x, float *y)
    : s_(s), o_(o), mail_(mail), x_(x), y_(y) {
  // The fast schedule (IQ path; default off = the code above it): one job list per request, gate_up jobs of every
  // expert, then their down jobs; a down job waits only for its own expert's gate_up jobs (no barrier over all experts);
  // each thread prefetches the next job in its range. Within a job, prefetch spans the tiles.
  // The tile boundaries and sums stay the same. Knobs: XEN_MOE_CPU_GU_TILES (1),
  // XEN_MOE_CPU_DN_TILES (4), XEN_MOE_CPU_LEAD (lead-in bytes per stream, 2048; 0 = none).
  fast_ = s.iq && env_int("XEN_MOE_CPU_FAST", 0, 0, 1) == 1;
  gu_job_ = env_int("XEN_MOE_CPU_GU_TILES", 1, 1, 64);
  dn_job_ = env_int("XEN_MOE_CPU_DN_TILES", 4, 1, 256);
  lead_ = env_int("XEN_MOE_CPU_LEAD", 2048, 0, 1 << 16);
  // The caller supplies a global card for affinity. All IQ weights,
  // scratch offsets and cache callbacks use the stage-local TP rank.
  const int global_card = s.card;
  pin_ = core_list(("XEN_MOE_CPU_PIN" + std::to_string(global_card)).c_str());
  if (!pin_.empty()) o_.threads = static_cast<int>(pin_.size());
  steal_ = !fast_ && env_int("XEN_MOE_CPU_STEAL", 0, 0, 1) == 1;  // work stealing (moe_cpu.hpp)
  steal_ns_ = static_cast<int64_t>(env_int("XEN_MOE_CPU_STEAL_US", 30, 0, 1000000)) * 1000;
  if (s.iq) {
    if (!s.resolve || s.hidden % 256 || s.span.len % kW || s.iq[0].inter_c() != s.span.len)
      throw std::invalid_argument("MoeCpuPool: IQ shape (resolve, hidden, span)");
    s_.card = arch::deepseek41::moe_shard_rank(global_card, s.cards);
    // Keep gate outputs at the same position for every layer. A compact
    // MXFP4 down reads only the live interval of this common scratch row.
    const auto &first = s.iq[0];
    const int tiles = iq_tp_dn_blocks(first.inter, first.cards);
    hs_ = tiles * 256;
    const int start = std::min(s_.card * s.span.len / 256, first.inter / 256 - tiles);
    hoff_ = s_.card * s.span.len - start * 256;
  } else {
    if (s.hidden % kGroup || s.gu_ks < 1 || s.dn_ks < 1) throw std::invalid_argument("MoeCpuPool: shape");
    moe_check_span(s.span, s.span.end(), kMoeSpanHalf, "MoeCpuPool");  // (the pool reads the card's blob alone: the span is its whole width)
  }
  if (o_.threads < 1 || o_.threads > 96) throw std::invalid_argument("MoeCpuPool: threads");
  if (pin_.empty()) pin_ = numa_cores(s, o_);
  if (s_.iq && !s_.pin && !fast_ && !steal_ && !util::env_set("XEN_MOE_CPU_FAST") && o_.isa == MoeCpuIsa::avx2 &&
      s_.hidden == 5120 && (s_.cards == 4 || s_.cards == 8) && s_.cards * s_.span.len == 2304)
    local_x_.reset(new uint16_t[static_cast<size_t>(kMoeCpuRows) * s_.hidden]);
  if (local_x_ && !pin_.empty()) {
    std::string ids;
    for (int cpu : pin_) ids += (ids.empty() ? "" : ",") + std::to_string(cpu);
    std::fprintf(stderr, "MoE CPU card %d AVX2 worker CPUs %s\n", global_card, ids.c_str());
  }
  if (!s.iq) hs_ = s.span.len;
  // Allocate here (so allocation failure propagates to the caller).
  // The pinned poller initializes the pages before publishing any work.
  h_.reserve(static_cast<size_t>(kMoeCpuMax) * kMoeCpuRows * hs_);
  if (steal_) {
    const size_t jobs = static_cast<size_t>(kMoeCpuMax) * (s.span.len / kW + s.hidden / kW / kDnChunk);
    for (Req &q : req_) {
      q.st = std::make_unique<std::atomic<uint32_t>[]>(jobs);
      q.ts = std::make_unique<std::atomic<int64_t>[]>(jobs);
      for (size_t j = 0; j < jobs; ++j) q.st[j].store(0, std::memory_order_relaxed), q.ts[j].store(0, std::memory_order_relaxed);
    }
  }
  seen0_ = vload(&mail_->req);  // before the threads start: a request may arrive before the poller first runs
  vstore(&mail_->done, seen0_);
  for (int t = 0; t < o_.threads; ++t) th_.emplace_back([this, t] { worker(t); });
}

MoeCpuPool::~MoeCpuPool() {
  stop_.store(true);
  wake_idle();
  for (auto &t : th_) t.join();
  if (local_x_ && slow()) {
    constexpr const char *labels[] = {"1", "2-4", "5-64"};
    for (int i = 0; i < 3; ++i) {
      const auto &m = widths_[i];
      if (!m.calls) continue;
      std::fprintf(stderr, "MoE CPU card %d compute rows %s: %llu requests, %llu experts (%llu with scalar projection), "
                           "%llu over %d us, mean %.1f us, max %.1f us\n",
                   s_.card, labels[i], static_cast<unsigned long long>(m.calls), static_cast<unsigned long long>(m.experts),
                   static_cast<unsigned long long>(m.scalar), static_cast<unsigned long long>(m.slow), kMoeCpuSlowUs,
                   double(m.ns) / double(m.calls) * 1e-3, double(m.max_ns) * 1e-3);
    }
  }
}

// The GPU cannot signal a host condition variable. Only the poller
// needs timed naps. Helpers park after the spin budget and wake once
// per request, never per expert or tile. No mutex in the active case.
void MoeCpuPool::wake_idle() {
  if (!parked_.load()) return;
  // Pair with the last predicate check before wait releases the lock.
  // The seq_cst generation/stop store precedes the parked count check.
  std::lock_guard lock(idle_mutex_);
  idle_cv_.notify_all();
}

void MoeCpuPool::views(const uint64_t *handle, int n, const IqBlobLayout **lay, IqExpertView *view, const std::atomic<int> **ready, int *slot,
                       int *ord) {
  int k = 0, b = n;
  for (int i = 0; i < n; ++i) {
    const uint64_t hd = handle[i];
    lay[i] = &s_.iq[(hd >> 32) & 0x7fffffffu];
    IqPin p;
    if (s_.pin) p = s_.pin(s_.resolve_ctx, hd, s_.card);
    else p.view = s_.resolve(s_.resolve_ctx, hd, s_.card);
    view[i] = p.view, ready[i] = p.ready, slot[i] = p.slot;
    view[i].h_stride = hs_;
    view[i].h_offset = hoff_ - lay[i]->h_off(s_.card);
    if (p.ready == nullptr || p.ready->load(std::memory_order_acquire) != 0) ord[k++] = i;
    else ord[--b] = i;
  }
  std::reverse(ord + k, ord + n);  // the experts whose read runs: in the order of their reads
}

void MoeCpuPool::unpin(const int *slot, int n) {
  if (!s_.unpin) return;
  for (int i = 0; i < n; ++i)
    if (slot[i] >= 0) s_.unpin(s_.resolve_ctx, slot[i]);
}

bool MoeCpuPool::wait_ready(const std::atomic<int> *ready, const std::atomic<bool> *abort) const {
  if (ready == nullptr) return true;
  while (ready->load(std::memory_order_acquire) == 0) {
    if (stop_.load(std::memory_order_relaxed) || (abort != nullptr && abort->load(std::memory_order_relaxed))) return false;
    cpu_relax();
  }
  return true;
}

// MoeCpuShape::pin: expert after expert in q.ord (the experts in place first), each expert's gate_up jobs and then its
// down jobs. So the pool computes the experts in place in full while the cache reads the others, and each of those as
// soon as its read ends. A down job waits only for its own expert's gate_up jobs. The kernels and the tiles of a job are
// those of compute() (of compute_fast() with XEN_MOE_CPU_FAST, and its lead-in for a next job whose bytes are there):
// the same bits.
void MoeCpuPool::compute_pinned(Req &q) {
  const int tic = s_.span.len / kW, hc = s_.hidden / kW;
  const int gt = fast_ ? gu_job_ : 1, dt = fast_ ? dn_job_ : kDnChunk;
  const int gj = (tic + gt - 1) / gt, dj = (hc + dt - 1) / dt, per = gj + dj, total = q.n * per;
  const bool ahead = fast_ && lead_ > 0;  // take the next job now: its start loads into L2 while this one runs
  int j = q.next_gu.fetch_add(1);
  while (j < total) {
    const int jn = ahead ? q.next_gu.fetch_add(1) : total;
    if (jn < total) {
      const int en = q.ord[jn / per], rn = jn % per;
      if (q.ready[en] == nullptr || q.ready[en]->load(std::memory_order_acquire) != 0)
        moe_cpu_iq_lead_in(*q.lay[en], q.view[en], rn >= gj, (rn < gj ? rn : rn - gj) * (rn < gj ? gt : dt), lead_);
    }
    const int e = q.ord[j / per], r = j % per;
    const bool ok = wait_ready(q.ready[e]);  // false: the pool stops
    if (r < gj) {
      const int t0 = r * gt, t1 = std::min(tic, t0 + gt);
      uint16_t *h = h_.data() + static_cast<size_t>(e) * kMoeCpuRows * hs_ + hoff_;
      if (ok) pool_iq_gate_up(o_.isa, *q.lay[e], q.view[e], s_.act_clamp, x_, s_.hidden, q.mask[e], t0, t1, h, fast_);
      q.left_e[e].fetch_sub(1);
    } else {
      const int t0 = (r - gj) * dt, t1 = std::min(hc, t0 + dt);
      while (q.left_e[e].load() > 0) cpu_relax();  // this expert's h written
      const uint16_t *h = h_.data() + static_cast<size_t>(e) * kMoeCpuRows * hs_;
      float *y = y_ + static_cast<size_t>(e) * q.y_pitch * s_.hidden;
      if (ok) pool_iq_down(o_.isa, *q.lay[e], q.view[e], h, q.mask[e], t0, t1, y, s_.hidden, fast_);
      q.left_dn.fetch_sub(1);
    }
    j = ahead ? jn : q.next_gu.fetch_add(1);
  }
}

void MoeCpuPool::compute_fast(Req &q) {
  static_assert(std::atomic<int>::is_always_lock_free);
  const int tic = s_.span.len / q.gu_width, hc = s_.hidden / kW;
  const int gt = fast_ ? gu_job_ : 1, dt = fast_ ? dn_job_ : kDnChunk;
  const int gj = (tic + gt - 1) / gt, dj = (hc + dt - 1) / dt;
  const int n = q.n, ng = n * gj, total = ng + n * dj;
  auto lead_in = [&](int j) {
    const bool down = j >= ng;
    const int e = down ? (j - ng) / dj : j / gj;
    const int tile = down ? ((j - ng) % dj) * dt : (j % gj) * gt;
    if (fast_) moe_cpu_iq_lead_in(*q.lay[e], q.view[e], down, tile, lead_);
    else prefetch_iq_job(*q.lay[e], q.view[e], down, tile, q.gu_width, lead_);
  };
  const bool ahead = lead_ > 0 && (fast_ || (local_x_ && worker_pinned));
  for (;;) {
    const RowRange jobs = moe_cpu_claim_jobs(q.next_gu, total, o_.threads);
    if (jobs.lo == jobs.hi) break;
    // A range can cross the gate/down boundary. Publish the gate jobs
    // first so no worker waits for a later job in its own range.
    for (int j = jobs.lo; j < jobs.hi; ++j) {
      if (ahead && j + 1 < jobs.hi) lead_in(j + 1);
      if (j < ng) {
        const int e = j / gj, t0 = (j % gj) * gt, t1 = std::min(tic, t0 + gt);
        uint16_t *h = h_.data() + static_cast<size_t>(e) * kMoeCpuRows * hs_ + hoff_;
        pool_iq_gate_up(o_.isa, *q.lay[e], q.view[e], s_.act_clamp, local_x_ ? local_x_.get() : x_,
                        s_.hidden, q.mask[e], t0, t1, h, true, q.gu_width);
        q.left_e[e].fetch_sub(1, std::memory_order_release);
      } else {
        const int e = (j - ng) / dj, t0 = ((j - ng) % dj) * dt, t1 = std::min(hc, t0 + dt);
        if (local_x_ && lead_ > 0 && q.left_e[e].load(std::memory_order_relaxed) > 0)
          moe_cpu_iq_lead_in(*q.lay[e], q.view[e], true, t0, lead_);
        while (q.left_e[e].load(std::memory_order_acquire) > 0) cpu_relax();
        const uint16_t *h = h_.data() + static_cast<size_t>(e) * kMoeCpuRows * hs_;
        float *y = y_ + static_cast<size_t>(e) * q.y_pitch * s_.hidden;
        pool_iq_down(o_.isa, *q.lay[e], q.view[e], h, q.mask[e], t0, t1, y, s_.hidden, true, local_x_ ? s_.card : -1);
      }
    }
    // The poller needs only the final count. Publish all down tiles
    // in this range with one release.
    const int done = jobs.hi - std::max(ng, jobs.lo);
    if (done > 0) q.left_dn.fetch_sub(done, std::memory_order_release);
  }
}

// Work stealing (XEN_MOE_CPU_STEAL=1, moe_cpu.hpp). Job j < n x tic: gate_up of expert j / tic, tile j % tic; else down
// of expert (j - n tic) / dn_jobs, tiles from ((j - n tic) % dn_jobs) x kDnChunk. The job runs into this thread's scratch
// (the same kernel, same rows and tiles), then claim() picks one winner per job and generation; the winner copies the
// tile into h_ / y_ and counts the job. A thread that lost (a helper was first, or its request has ended) drops it.
namespace {
inline int64_t now_ns() { return std::chrono::duration_cast<std::chrono::nanoseconds>(clk::now().time_since_epoch()).count(); }
inline bool claim(std::atomic<uint32_t> &st, uint32_t g) {
  const uint32_t tag = g << 2;
  uint32_t v = st.load(std::memory_order_acquire);
  while ((v & ~3u) == tag && (v & 3u) != 2u)
    if (st.compare_exchange_weak(v, tag | 2u, std::memory_order_acq_rel, std::memory_order_acquire)) return true;
  return false;
}
}  // namespace

bool MoeCpuPool::steal_job(Req &q, uint32_t g, int j) {
  static thread_local std::vector<uint16_t> hs;
  static thread_local std::vector<float> ys;
  const int tic = s_.span.len / kW, dn_jobs = s_.hidden / kW / kDnChunk, ng = q.n * tic;
  const bool iq = s_.iq != nullptr;
  // h row stride and this card's offset in a row: the same as compute() uses (ds41-integ's tree: hs_ and hoff_)
  const size_t hrow = hs_, hoff = hoff_;
  const int e = j < ng ? j / tic : (j - ng) / dn_jobs;
  if (e < 0 || e >= kMoeCpuMax) return false;  // a thread whose request ended: q may hold a newer request
  const uint64_t mask = q.mask[e];
  const IqBlobLayout *lay = q.lay[e];
  const IqExpertView view = q.view[e];
  const uint8_t *blob = q.blob[e];
  if (iq && lay == nullptr) return false;
  for (const std::atomic<int> *rd = q.ready[e]; s_.pin && rd && rd->load(std::memory_order_acquire) == 0;) {  // the cache reads this expert
    if (gen_.load(std::memory_order_acquire) != g || stop_.load(std::memory_order_relaxed)) return false;
    cpu_relax();
  }
  if (j < ng) {
    const int tile = j % tic;
    const size_t need = static_cast<size_t>(kMoeCpuRows) * hrow;
    if (hs.size() < need) hs.resize(need);
    if (iq) pool_iq_gate_up(o_.isa, *lay, view, s_.act_clamp, x_, s_.hidden, mask, tile, tile + 1, hs.data() + hoff);
    else moe_cpu_gate_up(o_.isa, s_, blob, x_, s_.hidden, mask, tile, tile + 1, hs.data() + hoff);
    if (!claim(q.st[static_cast<size_t>(j)], g)) return false;
    uint16_t *h = h_.data() + static_cast<size_t>(e) * kMoeCpuRows * hrow;
    for (uint64_t mk = mask; mk; mk &= mk - 1) {
      const size_t o = static_cast<size_t>(__builtin_ctzll(mk)) * hrow + hoff + static_cast<size_t>(tile) * kW;
      std::memcpy(h + o, hs.data() + o, kW * sizeof(uint16_t));
    }
    q.left_gu.fetch_sub(1);
  } else {
    const int t0 = ((j - ng) % dn_jobs) * kDnChunk;
    const size_t need = static_cast<size_t>(kMoeCpuRows) * s_.hidden;
    if (ys.size() < need) ys.resize(need);
    const uint16_t *h = h_.data() + static_cast<size_t>(e) * kMoeCpuRows * hrow;
    if (iq) pool_iq_down(o_.isa, *lay, view, h, mask, t0, t0 + kDnChunk, ys.data(), s_.hidden);
    else moe_cpu_down(o_.isa, s_, blob, h, mask, t0, t0 + kDnChunk, ys.data(), s_.hidden);
    if (!claim(q.st[static_cast<size_t>(j)], g)) return false;
    float *y = y_ + static_cast<size_t>(e) * q.y_pitch * s_.hidden;
    for (uint64_t mk = mask; mk; mk &= mk - 1) {
      const size_t o = static_cast<size_t>(__builtin_ctzll(mk)) * s_.hidden + static_cast<size_t>(t0) * kW;
      std::memcpy(y + o, ys.data() + o, kDnChunk * kW * sizeof(float));
    }
    q.left_dn.fetch_sub(1);
  }
  return true;
}

void MoeCpuPool::compute_steal(Req &q, uint32_t g) {
  const int tic = s_.span.len / kW, dn_jobs = s_.hidden / kW / kDnChunk;
  const int n = q.n, ng = n * tic, total = ng + n * dn_jobs;
  const uint32_t tag = g << 2;
  // One phase: [lo, hi) of the job list, fresh jobs from `next`, then help until `left` is 0. False: this thread's
  // request has ended (a newer one is in gen_ or in the slot): leave at once.
  auto phase = [&](std::atomic<int> &next, int lo, int hi, std::atomic<int> &left) -> bool {
    for (;;) {
      if (gen_.load(std::memory_order_acquire) != g) return false;
      const int j = lo + next.fetch_add(1);
      if (j >= hi) break;
      const size_t u = static_cast<size_t>(j);
      q.ts[u].store(now_ns(), std::memory_order_relaxed);
      uint32_t v = tag;
      if (!q.st[u].compare_exchange_strong(v, tag | 1u, std::memory_order_acq_rel, std::memory_order_acquire)) {
        if ((v & ~3u) != tag) return false;  // the slot holds a newer request
        continue;  // a helper took it first
      }
      steal_job(q, g, j);
    }
    const int64_t t_help = now_ns();
    int first = lo;  // jobs before it are done
    while (left.load(std::memory_order_acquire) > 0) {
      if (gen_.load(std::memory_order_acquire) != g) return false;
      int64_t now = now_ns();
      for (int j = first; j < hi && left.load(std::memory_order_acquire) > 0; ++j) {
        const size_t u = static_cast<size_t>(j);
        uint32_t v = q.st[u].load(std::memory_order_acquire);
        if ((v & ~3u) != tag) return false;
        if ((v & 3u) == 2u) {
          if (j == first) ++first;
          continue;
        }
        const int64_t since = (v & 3u) == 1u ? q.ts[u].load(std::memory_order_relaxed) : t_help;
        if (now - since < steal_ns_) continue;
        q.ts[u].store(now, std::memory_order_relaxed);  // the other helpers wait another steal_ns_ for this job
        if (!q.st[u].compare_exchange_strong(v, tag | 1u, std::memory_order_acq_rel, std::memory_order_acquire)) continue;
        if (steal_job(q, g, j)) stolen_.fetch_add(1, std::memory_order_relaxed);
        now = now_ns();
      }
      cpu_relax();
    }
    return true;
  };
  if (!phase(q.next_gu, 0, ng, q.left_gu)) return;  // the barrier: every h written
  phase(q.next_dn, ng, total, q.left_dn);
}

void MoeCpuPool::compute(Req &q, uint32_t g) {
  if (s_.pin && !steal_) return compute_pinned(q);
  if (fast_ || local_x_) return compute_fast(q);
  if (steal_) return compute_steal(q, g);
  const int tic = s_.span.len / kW, dn_jobs = s_.hidden / kW / kDnChunk;
  const int n = q.n, gu_total = n * tic, dn_total = n * dn_jobs;
  const bool iq = s_.iq != nullptr;
  for (int j; (j = q.next_gu.fetch_add(1)) < gu_total;) {
    const int e = j / tic, tile = j % tic;
    uint16_t *h = h_.data() + static_cast<size_t>(e) * kMoeCpuRows * hs_ + hoff_;
    if (iq) pool_iq_gate_up(o_.isa, *q.lay[e], q.view[e], s_.act_clamp, x_, s_.hidden, q.mask[e], tile, tile + 1, h);
    else moe_cpu_gate_up(o_.isa, s_, q.blob[e], x_, s_.hidden, q.mask[e], tile, tile + 1, h);
    q.left_gu.fetch_sub(1);
  }
  while (q.left_gu.load() > 0) cpu_relax();  // every h written
  for (int j; (j = q.next_dn.fetch_add(1)) < dn_total;) {
    const int e = j / dn_jobs, t0 = (j % dn_jobs) * kDnChunk;
    const uint16_t *h = h_.data() + static_cast<size_t>(e) * kMoeCpuRows * hs_;
    float *y = y_ + static_cast<size_t>(e) * q.y_pitch * s_.hidden;
    if (iq) pool_iq_down(o_.isa, *q.lay[e], q.view[e], h, q.mask[e], t0, t0 + kDnChunk, y, s_.hidden);
    else moe_cpu_down(o_.isa, s_, q.blob[e], h, q.mask[e], t0, t0 + kDnChunk, y, s_.hidden);
    q.left_dn.fetch_sub(1);
  }
}

// A request's experts and their rows, counted before its done word (the poller: the one writer). The card's step ends
// only after it read `done`, so a reader that waited for the step sees every request of it (x86: the stores keep their
// order).
void MoeCpuPool::count_request(const uint64_t *mask, int n) {
  uint64_t rows = 0;
  for (int i = 0; i < n; ++i) rows += static_cast<uint64_t>(__builtin_popcountll(mask[i]));
  row_picks_.fetch_add(rows);
  experts_.fetch_add(static_cast<uint64_t>(n));
}

void MoeCpuPool::serve(uint32_t r) {
  if (serve_from_group(r)) return;
  const auto t0 = clk::now();
  const uint32_t g = gen_.load() + 1;
  Req &q = req_[g & 1u];
  // A worker still leaving request g - 2. With work stealing, a thread that lost its core inside a compute request leaves
  // by itself (its jobs' states carry the old generation), so only the other request kinds wait.
  if (!steal_ || q.fill || q.group)
    while (q.users.load() > 0) cpu_relax();
  const int n = std::min<int>(std::max(mail_->n, 0), kMoeCpuMax);
  const int rows = mail_->rows;
  int scalar = 0;
  q.n = n;
  q.group = nullptr;
  q.fill = nullptr;
  q.y_pitch = mail_->pitch();
  for (int i = 0; i < n; ++i) {
    q.mask[i] = mail_->row_mask(i);
    q.blob[i] = reinterpret_cast<const uint8_t *>(mail_->blob[i]);
  }
  // IQ: blob[i] is a handle (IqExpertStore::handle); a bad handle throws in resolve (a bug: it ends the process). With a
  // cache (MoeCpuShape::pin) this pins every expert of the request and starts the reads of all that the cache does not hold
  if (s_.iq) views(mail_->blob, n, q.lay, q.view, q.ready, q.pin_slot, q.ord);
  const bool pinned = s_.pin != nullptr && !steal_;  // compute_pinned
  if (o_.stall_us > 0) std::this_thread::sleep_for(std::chrono::microseconds(o_.stall_us));
  const int tic = s_.span.len / kW, dn_jobs = s_.hidden / kW / kDnChunk;
  q.next_gu.store(0);
  q.next_dn.store(0);
  if (local_x_) {
    // TP8: 24 jobs of 12 columns balance 8 or 12 workers. Only the
    // native AVX2 kernels accept a partial tile. All other paths use 16.
    q.gu_width = tic * n % o_.threads ? 12 : kW;
    uint64_t mask = 0;
    for (int i = 0; i < n; ++i) {
      mask |= q.mask[i];
      const bool vector_gate = splitmoe::avx2_format(q.lay[i]->gu);
      // A mixed mask uses the row-list kernel so both halves share the weights.
      if (!vector_gate || (static_cast<uint32_t>(q.mask[i]) && (q.mask[i] >> 32))) q.gu_width = kW;
      scalar += !vector_gate || !splitmoe::avx2_format(q.lay[i]->dn);
    }
    for (; mask; mask &= mask - 1) {
      const size_t at = static_cast<size_t>(__builtin_ctzll(mask)) * s_.hidden;
      std::memcpy(local_x_.get() + at, x_ + at, sizeof(uint16_t) * s_.hidden);
    }
  }
  if (fast_ || pinned || local_x_) {
    const int gt = fast_ ? gu_job_ : 1, dt = fast_ ? dn_job_ : kDnChunk;
    const int gj = (s_.span.len / q.gu_width + gt - 1) / gt, dj = (s_.hidden / kW + dt - 1) / dt;
    for (int i = 0; i < n; ++i) q.left_e[i].store(gj, std::memory_order_relaxed);
    q.left_gu.store(0);
    q.left_dn.store(n * dj);
  } else {
    q.left_gu.store(n * tic);
    q.left_dn.store(n * dn_jobs);
    if (steal_)  // free in generation g; before next_gu / gen_ publish them (seq_cst stores)
      for (int j = 0, jt = n * (tic + dn_jobs); j < jt; ++j) q.st[static_cast<size_t>(j)].store(g << 2, std::memory_order_relaxed);
  }
  if (steal_) q.next_gu.store(0), q.next_dn.store(0);  // again, after the states: a late thread's fetch_add sees them
  gen_.store(g);  // the workers go
  wake_idle();
  if (s_.advise) s_.advise(s_.advise_ctx, mail_->blob, n);  // after the go; it must not wait (the request's done word follows)
  compute(q, g);
  while (q.left_dn.load() > 0) cpu_relax();
  if (s_.iq) unpin(q.pin_slot, n);  // every worker is past its last read of them
  count_request(q.mask, n);
  vstore(&mail_->done, r);
  served_.fetch_add(1, std::memory_order_relaxed);
  const auto ns = static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(clk::now() - t0).count());
  busy_ns_.fetch_add(ns, std::memory_order_relaxed);
  if (ns > max_ns_.load(std::memory_order_relaxed)) max_ns_.store(ns, std::memory_order_relaxed);  // only the poller writes it
  if (ns > static_cast<uint64_t>(kMoeCpuSlowUs) * 1000u) slow_.fetch_add(1, std::memory_order_relaxed);
  if (local_x_) {
    auto &m = widths_[rows == 1 ? 0 : rows <= 4 ? 1 : 2];
    ++m.calls;
    m.experts += static_cast<uint64_t>(n);
    m.ns += ns;
    m.max_ns = std::max(m.max_ns, ns);
    m.slow += ns > static_cast<uint64_t>(kMoeCpuSlowUs) * 1000u;
    m.scalar += static_cast<uint64_t>(scalar);
  }
  if (ns > static_cast<uint64_t>(kMoeCpuLateUs) * 1000u) late_.fetch_add(1, std::memory_order_relaxed);
  for (uint64_t m = step_max_ns_.load(std::memory_order_relaxed); ns > m && !step_max_ns_.compare_exchange_weak(m, ns, std::memory_order_relaxed);) {
  }
}

void MoeCpuPool::worker(int t) {
  if (!pin_.empty() || o_.first_core >= 0) {
    cpu_set_t set;
    CPU_ZERO(&set);
    const int cpu = pin_.empty() ? o_.first_core + t : pin_[static_cast<size_t>(t)];
    CPU_SET(cpu, &set);
    const int err = pthread_setaffinity_np(pthread_self(), sizeof set, &set);
    worker_pinned = err == 0;
    if (err) std::fprintf(stderr, "MoE CPU rank %d worker %d affinity to CPU %d failed (%d)\n", s_.card, t, cpu, err);
  }
  auto last = clk::now();
  const auto spin = std::chrono::microseconds(o_.spin_us);
  if (t == 0) {  // the poller: the card's requests
    h_.resize(static_cast<size_t>(kMoeCpuMax) * kMoeCpuRows * hs_, 0);
    uint32_t seen = seen0_, gseen = 0, fseen = 0;
    while (!stop_.load(std::memory_order_relaxed)) {
      const uint32_t r = vload(&mail_->req);
      if (r != seen) {
        seen = r;
        serve(r);
        last = clk::now();
        continue;
      }
      const uint32_t gs = group_seq_.load(std::memory_order_acquire);
      if (gs != gseen) {
        gseen = gs;
        serve_group_compute(*group_job_.load(std::memory_order_acquire));
        group_done_.store(gs, std::memory_order_release);
        last = clk::now();
        continue;
      }
      const uint32_t fs = fill_seq_.load(std::memory_order_acquire);
      if (fs != fseen) {
        fseen = fs;
        serve_fill(*fill_job_.load(std::memory_order_acquire));
        fill_done_.store(fs, std::memory_order_release);
        last = clk::now();
        continue;
      }
      if (clk::now() - last > spin) nap();
      else cpu_relax();
    }
    return;
  }
  uint32_t done_g = 0, spins = 0;  // a late worker can still help the first request
  while (!stop_.load(std::memory_order_relaxed)) {
    const uint32_t g = gen_.load();
    if (g == done_g) {
      if ((++spins & 31u) == 0 && clk::now() - last > spin) {
        parked_.fetch_add(1);
        std::unique_lock lock(idle_mutex_);
        idle_cv_.wait(lock, [&] { return stop_.load() || gen_.load() != done_g; });
        parked_.fetch_sub(1);
      } else cpu_relax();
      continue;
    }
    Req &q = req_[g & 1u];
    q.users.fetch_add(1);
    if (gen_.load() != g) {  // moved on meanwhile: the slot may be refilled; look again
      q.users.fetch_sub(1);
      continue;
    }
    run(q, g);
    q.users.fetch_sub(1);
    done_g = g;
    last = clk::now();
  }
}

// ---- the prompt group (MoeCpuGroup) -------------------------------------------------------------------------------
namespace {
// The group's plan: each expert once (first-seen order), its pairs (rows) together; the chunks' pairs in the mailboxes'
// order map to their rows in the store (at).
// h rows: hs values each (IQ: dn_k; DeepSeek: this card's inter_c values at hoff = card x h_pad, the rest stay 0).
void plan_group(MoeCpuGroup &g, int hidden, int hs, int hoff) {
  if (g.chunks < 1 || g.mail == nullptr || g.x == nullptr) throw std::invalid_argument("MoeCpuPool::run_group: chunks, mail, x");
  g.handle.clear();
  g.chunk0.assign(static_cast<size_t>(g.chunks) + 1, 0);
  std::unordered_map<uint64_t, int> id;
  id.reserve(2048);
  std::vector<int> cnt, pe, prow;  // per expert: pairs; per pair (chunk order): expert, x row
  pe.reserve(static_cast<size_t>(g.chunks) * 64), prow.reserve(static_cast<size_t>(g.chunks) * 64);
  for (int c = 0; c < g.chunks; ++c) {
    const MoeCpuMail &m = g.mail[c];
    g.chunk0[static_cast<size_t>(c)] = static_cast<int>(pe.size());
    const int n = std::min<int>(std::max(m.n, 0), kMoeCpuMax);
    for (int i = 0; i < n; ++i) {
      const auto [it, fresh] = id.try_emplace(m.blob[i], static_cast<int>(g.handle.size()));
      if (fresh) g.handle.push_back(m.blob[i]), cnt.push_back(0);
      const int e = it->second;
      for (uint64_t mk = m.row_mask(i); mk; mk &= mk - 1) {
        pe.push_back(e);
        prow.push_back(c * m.pitch() + __builtin_ctzll(mk));
        ++cnt[static_cast<size_t>(e)];
      }
    }
  }
  const int P = static_cast<int>(pe.size()), E = static_cast<int>(g.handle.size());
  g.chunk0[static_cast<size_t>(g.chunks)] = P;
  g.pair0.assign(static_cast<size_t>(E) + 1, 0);
  for (int e = 0; e < E; ++e) g.pair0[static_cast<size_t>(e) + 1] = g.pair0[static_cast<size_t>(e)] + cnt[static_cast<size_t>(e)];
  const size_t ny = static_cast<size_t>(P) * hidden, nh = static_cast<size_t>(P) * hs;
  if (g.y.size() < ny) g.y.resize(ny);  // grows only (no zero fill per layer)
  if (g.h.size() < nh) g.h.resize(nh);
  g.xr.resize(static_cast<size_t>(P)), g.hr.resize(static_cast<size_t>(P)), g.yr.resize(static_cast<size_t>(P)), g.at.resize(static_cast<size_t>(P));
  g.hg.resize(static_cast<size_t>(P));
  std::vector<int> cur(g.pair0.begin(), g.pair0.end() - 1);
  for (int k = 0; k < P; ++k) {
    const int a = cur[static_cast<size_t>(pe[static_cast<size_t>(k)])]++;
    g.at[static_cast<size_t>(k)] = a;
    g.xr[static_cast<size_t>(a)] = g.x + static_cast<size_t>(prow[static_cast<size_t>(k)]) * hidden;
    g.hr[static_cast<size_t>(a)] = g.h.data() + static_cast<size_t>(a) * hs;
    g.hg[static_cast<size_t>(a)] = g.hr[static_cast<size_t>(a)] + hoff;
    g.yr[static_cast<size_t>(a)] = g.y.data() + static_cast<size_t>(a) * hidden;
  }
}
}  // namespace

void MoeCpuPool::run_group(MoeCpuGroup &g, int timeout_ms) {
  const auto t0 = clk::now();
  plan_group(g, s_.hidden, hs_, hoff_);
  if (g.experts() > 0) {
    group_abort_.store(false);
    group_job_.store(&g, std::memory_order_release);
    const uint32_t seq = group_seq_.load() + 1;
    group_seq_.store(seq, std::memory_order_release);
    const auto end = t0 + std::chrono::milliseconds(std::max(1, timeout_ms));
    bool late = false;
    while (group_done_.load(std::memory_order_acquire) != seq) {  // after an abort the jobs left are skipped: a short wait
      if (!late && clk::now() > end) late = true, group_abort_.store(true);
      std::this_thread::yield();
    }
    if (late) throw std::runtime_error("MoeCpuPool: a prompt group took longer than " + std::to_string(timeout_ms) + " ms");
  }
  group_runs_.fetch_add(1, std::memory_order_relaxed);
  group_pairs_.fetch_add(static_cast<uint64_t>(g.pairs()), std::memory_order_relaxed);
  group_ns_.fetch_add(static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(clk::now() - t0).count()), std::memory_order_relaxed);
}

void MoeCpuPool::serve_group(const MoeCpuGroup *g) {
  serve_c_.store(0, std::memory_order_relaxed);
  serve_g_.store(g, std::memory_order_release);
}

void MoeCpuPool::serve_group_compute(MoeCpuGroup &g) {
  const uint32_t gg = gen_.load() + 1;
  Req &q = req_[gg & 1u];
  while (q.users.load() > 0) cpu_relax();
  const int E = g.experts(), tic = s_.span.len / kW, hc = s_.hidden / kW;
  const int gj = (tic + gu_job_ - 1) / gu_job_, dj = (hc + dn_job_ - 1) / dn_job_;
  if (s_.iq) {
    g.lay.resize(static_cast<size_t>(E)), g.view.resize(static_cast<size_t>(E));
    g.ready.resize(static_cast<size_t>(E)), g.pin_slot.resize(static_cast<size_t>(E)), g.ord.resize(static_cast<size_t>(E));
    views(g.handle.data(), E, g.lay.data(), g.view.data(), g.ready.data(), g.pin_slot.data(), g.ord.data());
    for (int e = 0; e < E; ++e) {
      const auto offset = g.view[e].h_offset;
      if (offset)
        for (int i = g.pair0[e]; i < g.pair0[e + 1]; ++i) g.hr[i] += offset;
    }
  }
  if (g.left_cap < E) g.left.reset(new std::atomic<int>[static_cast<size_t>(E)]), g.left_cap = E;
  for (int e = 0; e < E; ++e) g.left[static_cast<size_t>(e)].store(gj, std::memory_order_relaxed);
  q.n = 0;
  q.group = &g;
  q.fill = nullptr;
  q.next_gu.store(0);
  q.left_gu.store(0);
  q.left_dn.store(E * (gj + dj));
  gen_.store(gg);  // the workers go
  wake_idle();
  compute_group(q);
  while (q.left_dn.load() > 0) cpu_relax();
  if (s_.iq) unpin(g.pin_slot.data(), E);
}

// Native sections use gate halves, up halves and down row quarters.
// A palette section has one directory, so only its first job packs it.
namespace {
constexpr int kFillJobs = 8;
}
void MoeCpuPool::start_fill(const MoeCpuFill &f) {
  if (!s_.iq || !s_.resolve) throw std::logic_error("MoeCpuPool::start_fill: the IQ path only");
  if (f.n < 0 || f.n > kMoeCpuMax || (f.n > 0 && (!f.handle || !f.ring || f.stride == 0))) throw std::invalid_argument("MoeCpuPool::start_fill");
  group_abort_.store(false);
  fill_t0_ = clk::now();
  fill_job_.store(&f, std::memory_order_release);
  fill_seq_.store(fill_seq_.load() + 1, std::memory_order_release);
}

void MoeCpuPool::wait_fill(int timeout_ms) {
  const uint32_t seq = fill_seq_.load();
  const auto end = fill_t0_ + std::chrono::milliseconds(std::max(1, timeout_ms));
  bool late = false;
  while (fill_done_.load(std::memory_order_acquire) != seq) {  // after an abort the jobs left are skipped: a short wait
    if (!late && clk::now() > end) late = true, group_abort_.store(true);
    std::this_thread::yield();
  }
  if (late) throw std::runtime_error("MoeCpuPool: a stream fill took longer than " + std::to_string(timeout_ms) + " ms");
  fill_ns_.fetch_add(static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(clk::now() - fill_t0_).count()), std::memory_order_relaxed);
}

void MoeCpuPool::serve_fill(const MoeCpuFill &f) {
  const uint32_t gg = gen_.load() + 1;
  Req &q = req_[gg & 1u];
  while (q.users.load() > 0) cpu_relax();
  for (int e = 0; e < f.n; ++e)
    if (s_.iq[(f.handle[e] >> 32) & 0x7fffffffu].bytes > f.stride) throw std::logic_error("MoeCpuPool::serve_fill: a blob past the ring stride");
  views(f.handle, f.n, q.lay, q.view, q.ready, q.pin_slot, q.ord);
  q.n = f.n;
  q.group = nullptr;
  q.fill = &f;
  q.next_gu.store(0);
  q.left_gu.store(0);
  q.left_dn.store(f.n * kFillJobs);
  gen_.store(gg);  // the workers go
  wake_idle();
  fill(q);
  while (q.left_dn.load() > 0) cpu_relax();
  unpin(q.pin_slot, f.n);
  fill_blobs_.fetch_add(static_cast<uint64_t>(f.n), std::memory_order_relaxed);
}

void MoeCpuPool::fill(Req &q) {
  const MoeCpuFill &f = *q.fill;
  const int total = q.n * kFillJobs;
  for (int j; (j = q.next_gu.fetch_add(1)) < total;) {
    if (const int e = j / kFillJobs, part = j % kFillJobs; !group_abort_.load(std::memory_order_relaxed) && wait_ready(q.ready[e], &group_abort_)) {
      const IqBlobLayout &l = *q.lay[e];
      const IqExpertView &v = q.view[e];
      uint8_t *dst = f.ring + static_cast<size_t>(e) * f.stride;
      if (part < 4) {
        const uint8_t *src = part < 2 ? v.gate : v.up;
        dst += part < 2 ? l.gate : l.up;
        if (l.mx_gu) {
          if (!(part & 1)) mxgpu::pack(src, l.gu_row_bytes(), l.inter_c(), l.hidden / 32, dst, l.up - l.gate);
        } else {
          const size_t gu = static_cast<size_t>(l.inter_c()) * l.gu_row_bytes(), half = gu / 2;
          const size_t off = (part & 1) ? half : 0, len = (part & 1) ? gu - half : half;
          std::memcpy(dst + off, src + off, len);
        }
      } else if (l.mx_dn) {
        if (part == 4) mxgpu::pack(v.down, v.dn_stride, l.hidden, l.dn_nb(), dst + l.down, l.bytes - l.down);
      } else {  // down: convert the native DDR view to the same row layout as the hot store
        const int H = l.hidden, n0 = H * (part - 4) / 4, n1 = H * (part - 3) / 4;
        const size_t rb = l.device_dn_row_bytes();
        for (int n = n0; n < n1; ++n)
          iq_pack_down_row(l, s_.card, v.down + static_cast<size_t>(n) * v.dn_stride, dst + l.down + static_cast<size_t>(n) * rb);
      }
    }
    q.left_dn.fetch_sub(1);
  }
}

// Jobs: every expert's gate_up jobs (gu_job_ tiles each), then their down jobs (dn_job_ tiles); a down job waits only for
// its own expert's gate_up jobs. All the expert's rows in each job (the row-list forms, in batches of kStepRows32).
void MoeCpuPool::compute_group(Req &q) {
  MoeCpuGroup &g = *q.group;
  const int tic = s_.span.len / kW, hc = s_.hidden / kW, E = g.experts();
  const int gj = (tic + gu_job_ - 1) / gu_job_, dj = (hc + dn_job_ - 1) / dn_job_, ng = E * gj, total = ng + E * dj;
  const bool iq = s_.iq != nullptr;
  // MoeCpuShape::pin: expert after expert in g.ord, each expert's gate_up jobs and then its down jobs (compute_pinned)
  const bool major = s_.pin != nullptr;
  const int per = gj + dj;
  for (int j; (j = q.next_gu.fetch_add(1)) < total;) {
    const bool gu = major ? j % per < gj : j < ng;
    const int e = major ? g.ord[static_cast<size_t>(j / per)] : gu ? j / gj : (j - ng) / dj;
    const int r = major ? (gu ? j % per : j % per - gj) : gu ? j % gj : (j - ng) % dj;
    const bool skip = group_abort_.load(std::memory_order_relaxed) || (major && !wait_ready(g.ready[static_cast<size_t>(e)], &group_abort_));
    if (gu) {
      const int t0 = r * gu_job_, t1 = std::min(tic, t0 + gu_job_);
      const int p0 = g.pair0[static_cast<size_t>(e)], n = g.pair0[static_cast<size_t>(e) + 1] - p0;
      if (!skip) {
        if (iq)
          moe_cpu_iq_gate_up_rows(o_.isa, *g.lay[static_cast<size_t>(e)], g.view[static_cast<size_t>(e)], s_.act_clamp, g.xr.data() + p0, n, t0, t1,
                                  g.hg.data() + p0, fast_);
        else
          moe_cpu_gate_up_rows(o_.isa, s_, reinterpret_cast<const uint8_t *>(g.handle[static_cast<size_t>(e)]), g.xr.data() + p0, n, t0, t1,
                               g.hg.data() + p0);
      }
      g.left[static_cast<size_t>(e)].fetch_sub(1);
    } else {
      const int t0 = r * dn_job_, t1 = std::min(hc, t0 + dn_job_);
      const int p0 = g.pair0[static_cast<size_t>(e)], n = g.pair0[static_cast<size_t>(e) + 1] - p0;
      while (g.left[static_cast<size_t>(e)].load() > 0) cpu_relax();  // this expert's h written
      if (!skip) {
        if (iq)
          moe_cpu_iq_down_rows(o_.isa, *g.lay[static_cast<size_t>(e)], g.view[static_cast<size_t>(e)], g.hr.data() + p0, n, t0, t1, g.yr.data() + p0,
                               fast_);
        else
          moe_cpu_down_rows(o_.isa, s_, reinterpret_cast<const uint8_t *>(g.handle[static_cast<size_t>(e)]), g.hr.data() + p0, n, t0, t1,
                            g.yr.data() + p0);
      }
    }
    q.left_dn.fetch_sub(1);
  }
}

bool MoeCpuPool::serve_from_group(uint32_t r) {
  const MoeCpuGroup *g = serve_g_.load(std::memory_order_acquire);
  if (g == nullptr) return false;
  int c = serve_c_.load(std::memory_order_relaxed);
  // a chunk with no CPU expert sent no request (moe.cpp's route: n_cpu == 0, the list count cleared): this request is
  // the next chunk's that has one
  while (c < g->chunks && g->mail[c].n <= 0) ++c;
  if (c >= g->chunks) return false;
  serve_c_.store(c + 1, std::memory_order_relaxed);
  const auto t0 = clk::now();
  const MoeCpuMail &m = g->mail[c];
  const int n = std::min<int>(std::max(mail_->n, 0), kMoeCpuMax);
  bool ok = n == std::min<int>(std::max(m.n, 0), kMoeCpuMax);
  uint64_t mask[kMoeCpuMax];
  for (int i = 0; ok && i < n; ++i) {
    mask[i] = m.row_mask(i);
    ok = mail_->row_mask(i) == mask[i] && mail_->blob[i] == m.blob[i];
  }
  if (!ok) {
    group_missed_.fetch_add(1, std::memory_order_relaxed);
    return false;  // computed as before
  }
  const size_t H = static_cast<size_t>(s_.hidden);
  int k = g->chunk0[static_cast<size_t>(c)];
  for (int i = 0; i < n; ++i)
    for (uint64_t mk = mask[i]; mk; mk &= mk - 1) {
      const int rr = __builtin_ctzll(mk);
      std::memcpy(y_ + (static_cast<size_t>(i) * mail_->pitch() + rr) * H, g->y.data() + static_cast<size_t>(g->at[static_cast<size_t>(k++)]) * H, H * 4);
    }
  count_request(mask, n);
  vstore(&mail_->done, r);
  group_served_.fetch_add(1, std::memory_order_relaxed);
  served_.fetch_add(1, std::memory_order_relaxed);
  busy_ns_.fetch_add(static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(clk::now() - t0).count()), std::memory_order_relaxed);
  return true;
}

void MoeCpuPool::run_once(int n, int rows, const uint32_t *mask, const uint8_t *const *blob) {
  uint64_t w[kMoeCpuMax];
  if (n < 0 || n > kMoeCpuMax) throw std::invalid_argument("MoeCpuPool::run_once: expert count");
  for (int i = 0; i < n; ++i) w[i] = reinterpret_cast<uint64_t>(blob[i]);
  run_once(n, rows, mask, w);
}

void MoeCpuPool::run_once(int n, int rows, const uint32_t *mask, const uint64_t *blob) {
  if (n < 0 || n > kMoeCpuMax) throw std::invalid_argument("MoeCpuPool::run_once: expert count");
  uint64_t wide[kMoeCpuMax];
  for (int i = 0; i < n; ++i) wide[i] = mask[i];
  run_request(n, rows, wide, blob, kStepRows32);
}

void MoeCpuPool::run_once(int n, int rows, const uint64_t *mask, const uint64_t *blob) {
  run_request(n, rows, mask, blob, kMoeCpuRows);
}

void MoeCpuPool::run_request(int n, int rows, const uint64_t *mask, const uint64_t *blob, int pitch) {
  if (n < 0 || n > kMoeCpuMax || rows < 1 || rows > pitch) throw std::invalid_argument("MoeCpuPool::run_once: request size");
  const uint64_t valid = moe_cpu_valid_mask(rows);
  for (int i = 0; i < n; ++i)
    if (mask[i] & ~valid) throw std::invalid_argument("MoeCpuPool::run_once: mask outside request");
  mail_->n = n;
  mail_->rows = rows;
  mail_->row_pitch = pitch;
  for (int i = 0; i < n; ++i) {
    mail_->mask[i] = static_cast<uint32_t>(mask[i]);
    if (rows > kStepRows32) mail_->mask_hi[i] = static_cast<uint32_t>(mask[i] >> 32);
    mail_->blob[i] = blob[i];
  }
  const uint32_t r = vload(&mail_->req) + 1;
  vstore(&mail_->req, r);
  while (vload(&mail_->done) != r) cpu_relax();
}

}  // namespace xenithium:kernels
