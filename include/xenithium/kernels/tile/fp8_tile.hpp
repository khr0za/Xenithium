// Changed by khr0za.
// Xenithium · FP8 E4M3 weight tiles on XMX (Xe2 DPAS has no FP8 input): W8A16.
// Layout: the bf16 tile layout (bf16_tile.hpp) with one byte per element - block
// (128-k group g, 16-column tile t) is 2048 bytes at (g * tiles + t) * 2048, 8 DPAS
// calls of 16 k x 16 columns in VNNI order (pack_fp8_tiles in dense_bf16.hpp).
// Widening is exact: an E4M3 byte b shifted into fp16 position,
// h = (int16(int8(b)) << 7) & 0xBF80 (sign -> bit 15, eeee mmm -> bits 13..7)
// is the fp16 number w * 2^-8 (normal and subnormal codes alike: fp16 has 1 more
// exponent bit and 7 more mantissa bits), and fp16 -> fp32 -> bf16 keeps it exact
// (bf16 holds every value with <= 4 significant bits in [2^-17, 2^0]). The 2^8 is
// folded with the per-output-channel scale into one multiply of the fp32 sum.
#pragma once

#include <sycl/ext/intel/esimd.hpp>
#include <sycl/sycl.hpp>

#include "xenithium/kernels/tile/bf16_tile.hpp"
#include "xenithium/kernels/tile/w8_load.hpp"

namespace xenithium::kernels::fp8t {

namespace esimd = sycl::ext::intel::esimd;
namespace xmx = esimd::xmx;
using bf16 = sycl::ext::oneapi::bfloat16;

inline constexpr int kBlockBytes = kW4Group * kW4Width;  // 2048
inline constexpr float kWidenScale = 256.f;  // widen yields w * 2^-8

template <int N>
inline esimd::simd<bf16, N> widen(esimd::simd<uint8_t, N> b) SYCL_ESIMD_FUNCTION {
  const esimd::simd<int8_t, N> sb = b.template bit_cast_view<int8_t>();
  const esimd::simd<int16_t, N> s = sb;  // sign-extend
  esimd::simd<uint16_t, N> h = (esimd::simd<uint16_t, N>(s << 7)) & static_cast<uint16_t>(0xBF80);
  const esimd::simd<sycl::half, N> hv = h.template bit_cast_view<sycl::half>();
  const esimd::simd<float, N> f = hv;
  return f;
}

// One DPAS call's codes, widened in two halves: 8 registers of fp32 live at a time, not 16.
inline esimd::simd<bf16, bf16t::kCallElems> widen_call(esimd::simd<uint8_t, bf16t::kCallElems> c) SYCL_ESIMD_FUNCTION {
  constexpr int kHalf = bf16t::kCallElems / 2;
  esimd::simd<bf16, bf16t::kCallElems> b;
  b.template select<kHalf, 1>(0) = widen<kHalf>(c.template select<kHalf, 1>(0));
  b.template select<kHalf, 1>(kHalf) = widen<kHalf>(c.template select<kHalf, 1>(kHalf));
  return b;
}

// gsum (M x 16 fp32, in units of 2^-8 * scale) = A (M x 128 bf16) * one FP8 block. STREAM: the single-use loads of
// w8_load.hpp; next: the block this thread reads after this one (prefetched; nullptr: none).
// Registers at M = 8 (64 bytes each): 32 (A) + 16 (two loads) + 8 (widening) + 8 (B) + 4 (A tile) + 8 (gsum) = 76.
// LD (experiment): 0 as above; 1 through L2, the whole block's loads issued together up to 4 rows; 2 as 0 with one load live at 8 streamed rows.
template <int M, bool STREAM_IN = false, int LD = 0>
inline esimd::simd<float, M * kW4Width> dot(const uint8_t *wp, esimd::simd<bf16, M * kW4Group> a_group, const uint8_t *next = nullptr)
    SYCL_ESIMD_FUNCTION {
  constexpr int kCallElems = bf16t::kCallElems;  // 256 bytes per call, two calls per load
  static_assert(w4::kCalls * kCallElems == w8t::kBlockBytes && 2 * kCallElems == w8t::kLoadBytes);
  constexpr bool STREAM = STREAM_IN && LD != 1, kAhead = !(M == 8 && (LD == 1 || (LD == 2 && STREAM)));
  if constexpr (LD == 1 && M <= 4) {
    esimd::simd<uint8_t, w8t::kBlockBytes> raw;
#pragma unroll
    for (int p = 0; p < w8t::kLoads; ++p) raw.template select<w8t::kLoadBytes, 1>(p * w8t::kLoadBytes) = w8t::load<false>(wp + p * w8t::kLoadBytes);
    esimd::simd<float, M * kW4Width> sum(0.f);
#pragma unroll
    for (int j = 0; j < w4::kCalls; ++j) {
      const esimd::simd<bf16, kCallElems> bj = widen_call(raw.template select<kCallElems, 1>(j * kCallElems));
      esimd::simd<bf16, M * w4::kKPerCall> a_tile;
#pragma unroll
      for (int row = 0; row < M; ++row)
        a_tile.template select<w4::kKPerCall, 1>(row * w4::kKPerCall) = a_group.template select<w4::kKPerCall, 1>(row * kW4Group + j * w4::kKPerCall);
      sum = xmx::dpas<8, M, float, float, bf16, bf16>(sum, bj, a_tile);
    }
    return sum;
  }
  if constexpr (STREAM) {
    if (next) w8t::prefetch_block(next);
  }
  esimd::simd<float, M * kW4Width> gsum(0.f);
  esimd::simd<uint8_t, w8t::kLoadBytes> cur = w8t::load<STREAM>(wp);
#pragma unroll
  for (int p = 0; p < w8t::kLoads; ++p) {
    esimd::simd<uint8_t, w8t::kLoadBytes> nxt;
    if constexpr (kAhead) {
      if (p + 1 < w8t::kLoads) nxt = w8t::load<STREAM>(wp + (p + 1) * w8t::kLoadBytes);
    }
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const int j = 2 * p + i;
      const esimd::simd<bf16, kCallElems> bj = widen_call(cur.template select<kCallElems, 1>(i * kCallElems));
      esimd::simd<bf16, M * w4::kKPerCall> a_tile;
#pragma unroll
      for (int row = 0; row < M; ++row)
        a_tile.template select<w4::kKPerCall, 1>(row * w4::kKPerCall) =
            a_group.template select<w4::kKPerCall, 1>(row * kW4Group + j * w4::kKPerCall);
      gsum = xmx::dpas<8, M, float, float, bf16, bf16>(gsum, bj, a_tile);
    }
    if (p + 1 < w8t::kLoads) {
      if constexpr (kAhead) cur = nxt;
      else cur = w8t::load<STREAM>(wp + (p + 1) * w8t::kLoadBytes);
    }
  }
  return gsum;
}

}  // namespace xenithium:kernels:fp8t
