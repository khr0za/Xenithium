// Xenithium · NVFP4 weight tiles on XMX: the expansion of a packed call (pack.hpp: pack_nvfp4_rows, pack_nvfp4_scales) in
// registers, as the bf16 B operand (W4A16) or, with the next call, as the s8 B operand (W4A8).
//
// A call is 16 k x 16 columns: 128 bytes of E2M1 codes and one E4M3 scale byte per column. value(code) x scale has at most 6
// significant bits, so bf16 holds it exactly. E2M1 and E4M3 both sit in fp16 bits by a shift (subnormal codes included), so
// the product is one fp16 multiply on 32 lanes:
//   t = s000eem000000000 = value x 2^-14 (the code 0.5 is an fp16 subnormal), s = the scale x 2^7, t x s = value x scale x 2^-7.
// The packer keeps no scale below 2^-6, so a product is 0 or an fp16 normal.
#pragma once

#include <cstdint>

#include <sycl/ext/intel/esimd.hpp>
#include <sycl/sycl.hpp>

#include "xenithium/kernels/pack.hpp"

namespace xenithium::kernels::fp4t {

namespace esimd = sycl::ext::intel::esimd;
using bf16 = sycl::ext::oneapi::bfloat16;

inline constexpr int kLanes = 32;                       // uint16 lanes of a vector: a VNNI pair row (16 columns x 2 k)
inline constexpr int kCallElems = 256;                  // 16 k x 16 columns
inline constexpr int kPairRows = kCallElems / kLanes;   // 8

// How the fp16 product becomes bf16. NOT MEASURED YET: keep the faster one, then delete the other.
//  true:  its bits shifted by 3. The exponent keeps fp16's bias, so the operand is value x scale x 2^-119 with a true zero, and
//         the activations take a factor 2^64 (shift_a) to keep the fp32 sums far from underflow. 2 integer instructions per 32.
//  false: through fp32. The operand is value x scale x 2^-7, the activations stay. 4 conversions per 32.
inline constexpr bool kIntegerPath = true;
inline constexpr float kSumFactor = kIntegerPath ? 0x1p55f : 0x1p7f;  // y = the DPAS sum x this x the row's multiplier

// x 2^64 by the exponent field: exact for every |a| < 2^64. A zero becomes 2^-63, 2^-127 before the factor: below any
// rounding of a sum.
template <int N>
inline esimd::simd<bf16, N> shift_a(esimd::simd<bf16, N> a) SYCL_ESIMD_FUNCTION {
  if constexpr (!kIntegerPath) return a;
  esimd::simd<uint16_t, N> u = a.template bit_cast_view<uint16_t>();
  esimd::simd<uint16_t, N> v = u + static_cast<uint16_t>(64 << 7);
  return v.template bit_cast_view<bf16>().read();
}

// E4M3 scale bytes (0 or 8..0x7E) as fp16 x 2^-8, exact.
template <int N>
inline esimd::simd<sycl::half, N> scale_fp16(esimd::simd<uint8_t, N> b) SYCL_ESIMD_FUNCTION {
  const esimd::simd<uint16_t, N> w = b;
  esimd::simd<uint16_t, N> h = w << 7;
  return h.template bit_cast_view<sycl::half>().read();
}

// The scales as expand_call takes them: x 2^7, at most 57,344.
template <int N>
inline esimd::simd<sycl::half, N> call_scales(esimd::simd<uint8_t, N> b) SYCL_ESIMD_FUNCTION {
  const esimd::simd<sycl::half, N> up(sycl::half(32768.f));
  const esimd::simd<sycl::half, N> s = scale_fp16<N>(b) * up;
  return s;
}

// Lanes 2 l and 2 l + 1 = v[l]: a column's two consecutive k.
inline esimd::simd<sycl::half, kLanes> both_k(esimd::simd<sycl::half, kW4Width> v) SYCL_ESIMD_FUNCTION {
  return v.template replicate_vs_w_hs<kW4Width, 1, 2, 0>(0);
}

// Nibble p of every lane, as fp16 value x 2^-14.
inline esimd::simd<sycl::half, kLanes> values(esimd::simd<uint16_t, kLanes> lanes, int p) SYCL_ESIMD_FUNCTION {
  esimd::simd<uint16_t, kLanes> top = lanes << (12 - 4 * p);  // the nibble s|ee|m at bits 15..12
  const esimd::simd<int16_t, kLanes> signed_top = top.template bit_cast_view<int16_t>();
  esimd::simd<int16_t, kLanes> spread = signed_top >> 3;  // s at bits 15..12, eem at 11..9
  const esimd::simd<uint16_t, kLanes> bits = spread.template bit_cast_view<uint16_t>();
  esimd::simd<uint16_t, kLanes> h = bits & static_cast<uint16_t>(0x8E00);
  return h.template bit_cast_view<sycl::half>().read();
}

// An fp16 product (0 or a normal with at most 7 mantissa bits) as bf16: kIntegerPath's note.
inline esimd::simd<bf16, kLanes> to_bf16(esimd::simd<sycl::half, kLanes> p) SYCL_ESIMD_FUNCTION {
  if constexpr (kIntegerPath) {
    const esimd::simd<int16_t, kLanes> i = p.template bit_cast_view<int16_t>();
    esimd::simd<int16_t, kLanes> down = i >> 3;
    const esimd::simd<uint16_t, kLanes> bits = down.template bit_cast_view<uint16_t>();
    esimd::simd<uint16_t, kLanes> b = bits & static_cast<uint16_t>(0x8FFF);
    return b.template bit_cast_view<bf16>().read();
  } else {
    const esimd::simd<float, kLanes> f = p;
    const esimd::simd<bf16, kLanes> b = f;
    return b;
  }
}

// One call's bf16 B operand (VNNI order). scales: call_scales of its 16 columns. Registers beside the operand's 8: 6.
inline esimd::simd<bf16, kCallElems> expand_call(esimd::simd<uint8_t, kFp4CallBytes> codes, esimd::simd<sycl::half, kW4Width> scales) SYCL_ESIMD_FUNCTION {
  esimd::simd<uint16_t, 2 * kLanes> lanes = codes.template bit_cast_view<uint16_t>();
  const esimd::simd<sycl::half, kLanes> s = both_k(scales);
  esimd::simd<bf16, kCallElems> b;
#pragma unroll
  for (int r = 0; r < kPairRows; ++r) {
    const esimd::simd<sycl::half, kLanes> product = values(lanes.template select<kLanes, 1>(r / 4 * kLanes).read(), r % 4) * s;
    b.template select<kLanes, 1>(r * kLanes) = to_bf16(product);
  }
  return b;
}

// ---- W4A8: two calls (32 k) as one s8 x s8 operand with one scale per column ------------------------------------------
// q = rne(value x scale / unit), unit = max(both groups' scales, 2^-6) / kS8Full. kS8Full 20 makes every value of the group
// with the larger scale exact (20 x 0.5 .. 6 = 10 .. 120); the other group's error is at most half a unit.
inline constexpr int kS8Full = 20;
inline constexpr int kS8Codes = 2 * kFp4CallBytes, kS8Scales = 2 * kW4Width;  // bytes of a 32-k group and tile

inline esimd::simd<float, kW4Width> larger_scale(esimd::simd<float, kS8Scales> s) SYCL_ESIMD_FUNCTION {
  const esimd::simd<float, kW4Width> a = s.template select<kW4Width, 1>(0), b = s.template select<kW4Width, 1>(kW4Width);
  const esimd::simd<float, kW4Width> floor(0x1p-6f);
  return esimd::max<float, kW4Width>(esimd::max<float, kW4Width>(a, b), floor);
}
inline esimd::simd<float, kS8Scales> scale_fp32(esimd::simd<uint8_t, kS8Scales> b) SYCL_ESIMD_FUNCTION {
  const esimd::simd<float, kS8Scales> f = scale_fp16<kS8Scales>(b);
  return f * 256.f;
}

// The columns' units: the operand's scales.
inline esimd::simd<float, kW4Width> s8_units(esimd::simd<uint8_t, kS8Scales> scales) SYCL_ESIMD_FUNCTION {
  return larger_scale(scale_fp32(scales)) * (1.f / kS8Full);
}

// The operand: dword (k / 4) * 16 + column holds k % 4 of the 32 k. An fp16 sum with 192 = 1.5 x 2^7 has the unit 2^-3 in its
// last place, so value x scale / unit x 2^-3 + 192 is rounded to the integer q and its low byte is q as int8.
inline esimd::simd<int8_t, 2 * kCallElems> s8_operand(esimd::simd<uint8_t, kS8Codes> codes, esimd::simd<uint8_t, kS8Scales> scales) SYCL_ESIMD_FUNCTION {
  const esimd::simd<float, kS8Scales> s = scale_fp32(scales);
  // values() carries 2^-14 and the result 2^-3: the factor is scale / larger x kS8Full x 2^11, at most 40,960
  const esimd::simd<float, kW4Width> up = esimd::inv(larger_scale(s)) * static_cast<float>(kS8Full << 11);
  esimd::simd<uint16_t, 4 * kLanes> lanes = codes.template bit_cast_view<uint16_t>();
  const esimd::simd<sycl::half, kLanes> magic(sycl::half(192.f));
  esimd::simd<uint16_t, kCallElems> out;
#pragma unroll
  for (int j = 0; j < 2; ++j) {
    const esimd::simd<float, kW4Width> f = s.template select<kW4Width, 1>(j * kW4Width) * up;
    const esimd::simd<sycl::half, kW4Width> h = f;
    const esimd::simd<sycl::half, kLanes> factor = both_k(h);
#pragma unroll
    for (int r = 0; r < kPairRows; ++r) {
      const esimd::simd<sycl::half, kLanes> v = values(lanes.template select<kLanes, 1>((2 * j + r / 4) * kLanes).read(), r % 4);
      esimd::simd<sycl::half, kLanes> q = v * factor + magic;
      esimd::simd<uint8_t, 2 * kLanes> bytes = q.template bit_cast_view<uint8_t>();
      esimd::simd<uint8_t, kLanes> low = bytes.template select<kLanes, 2>(0);  // k, k + 1 of each column
      // pair row r of call j is word r % 2 of the dwords of k / 4 = 4 j + r / 2
      out.template select<kW4Width, 2>((4 * j + r / 2) * kLanes + r % 2) = low.template bit_cast_view<uint16_t>().read();
    }
  }
  return out.template bit_cast_view<int8_t>().read();
}

}  // namespace xenithium::kernels::fp4t
