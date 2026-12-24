// Xenithium · NVFP4 weight tiles on XMX: the expansion of a packed call (pack.hpp: pack_nvfp4_rows, pack_nvfp4_scales) in
// registers, as the bf16 B operand (W4A16) or, with the next call, as the s8 B operand (W4A8).
//
// A call is 16 k x 16 columns: 128 bytes of E2M1 codes and one E4M3 scale byte per column. value(code) x scale has at most 6
// significant bits, so bf16 holds it exactly. E2M1 and E4M3 both sit in fp16 bits by a shift: a nibble becomes
// t = s000eem000000000 = value x 2^-14. The code 0.5 is an fp16 subnormal there. A conversion to fp32 keeps it (fp8_tile.hpp
// depends on the same); whether an fp16 multiply on the card keeps it is not known yet, and an fp32 multiply is known to
// flush its subnormals. The packer keeps no scale below 2^-6, so a product is 0 or a normal number in every form here.
#pragma once

#include <cstdint>
#include <type_traits>

#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/experimental/esimd/math.hpp>
#include <sycl/sycl.hpp>

#include "xenithium/kernels/pack.hpp"

namespace xenithium::kernels::fp4t {

namespace esimd = sycl::ext::intel::esimd;
using bf16 = sycl::ext::oneapi::bfloat16;

inline constexpr int kLanes = 32;                       // uint16 lanes of a vector: a VNNI pair row (16 columns x 2 k)
inline constexpr int kCallElems = 256;                  // 16 k x 16 columns
inline constexpr int kPairRows = kCallElems / kLanes;   // 8
static_assert(2 * kFp4CallBytes == kCallElems && kFp4BlockScales == kW4Group);

// The arithmetic of the expansion. NOT MEASURED YET: keep the faster correct form, then delete the other. xenithium-test-nvfp4
// checks both on the card.
//  true:  fp16 and integers. t x (scale x 2^7) is one fp16 multiply, and its bits shifted by 3 are bf16 with fp16's exponent
//         bias: the operand is value x scale x 2^-119 with a true zero. The activations take a factor 2^64 (shift_a) to keep
//         the fp32 sums far from underflow. 3 instructions per 32 values after the nibble's 3. Correct only where the fp16
//         multiply keeps the subnormal t of the code 0.5.
//  false: t to fp32, x (scale x 2^14), to bf16: the operand is value x scale. 6 instructions per 32 values after the nibble's 3.
inline constexpr bool kIntegerPath = false;
inline constexpr float kSumFactor = kIntegerPath ? 0x1p55f : 1.f;  // y = the DPAS sum x this x the row's multiplier
template <bool kInt = kIntegerPath>
using ScaleT = std::conditional_t<kInt, sycl::half, float>;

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
  esimd::simd<uint16_t, N> h = w << static_cast<uint16_t>(7);
  return h.template bit_cast_view<sycl::half>().read();
}

// The scales as expand_call takes them: fp16 x 2^7 (at most 57,344), or fp32 x 2^14.
template <int N, bool kInt = kIntegerPath>
inline esimd::simd<ScaleT<kInt>, N> call_scales(esimd::simd<uint8_t, N> b) SYCL_ESIMD_FUNCTION {
  if constexpr (kInt) {
    const esimd::simd<sycl::half, N> up(sycl::half(32768.f));
    const esimd::simd<sycl::half, N> s = scale_fp16<N>(b) * up;
    return s;
  } else {
    const esimd::simd<float, N> f = scale_fp16<N>(b);
    const esimd::simd<float, N> s = f * 0x1p22f;
    return s;
  }
}

// Lanes 2 l and 2 l + 1 = v[l]: a column's two consecutive k.
template <class T>
inline esimd::simd<T, kLanes> both_k(esimd::simd<T, kW4Width> v) SYCL_ESIMD_FUNCTION {
  return v.template replicate_vs_w_hs<kW4Width, 1, 2, 0>(0);
}

// Nibble p of every lane, as fp16 value x 2^-14.
inline esimd::simd<sycl::half, kLanes> values(esimd::simd<uint16_t, kLanes> lanes, int p) SYCL_ESIMD_FUNCTION {
  esimd::simd<uint16_t, kLanes> top = lanes << static_cast<uint16_t>(12 - 4 * p);  // the nibble s|ee|m at bits 15..12
  const esimd::simd<int16_t, kLanes> signed_top = top.template bit_cast_view<int16_t>();
  esimd::simd<int16_t, kLanes> spread = signed_top >> static_cast<int16_t>(3);  // s at bits 15..12, eem at 11..9
  const esimd::simd<uint16_t, kLanes> bits = spread.template bit_cast_view<uint16_t>();
  esimd::simd<uint16_t, kLanes> h = bits & static_cast<uint16_t>(0x8E00);
  return h.template bit_cast_view<sycl::half>().read();
}

// One vector of a call: values() x the scales as bf16.
template <bool kInt>
inline esimd::simd<bf16, kLanes> scaled(esimd::simd<sycl::half, kLanes> v, esimd::simd<ScaleT<kInt>, kLanes> s) SYCL_ESIMD_FUNCTION {
  if constexpr (kInt) {
    esimd::simd<sycl::half, kLanes> p = v * s;
    const esimd::simd<int16_t, kLanes> i = p.template bit_cast_view<int16_t>();
    esimd::simd<int16_t, kLanes> down = i >> static_cast<int16_t>(3);
    const esimd::simd<uint16_t, kLanes> bits = down.template bit_cast_view<uint16_t>();
    esimd::simd<uint16_t, kLanes> b = bits & static_cast<uint16_t>(0x8FFF);
    return b.template bit_cast_view<bf16>().read();
  } else {
    const esimd::simd<float, kLanes> f = v;
    const esimd::simd<float, kLanes> p = f * s;
    const esimd::simd<bf16, kLanes> b = p;
    return b;
  }
}

// One call's bf16 B operand (VNNI order). scales: call_scales of its 16 columns. Registers beside the operand's 8: 6 (integer
// form) or 8.
template <bool kInt = kIntegerPath>
inline esimd::simd<bf16, kCallElems> expand_call(esimd::simd<uint8_t, kFp4CallBytes> codes, esimd::simd<ScaleT<kInt>, kW4Width> scales) SYCL_ESIMD_FUNCTION {
  esimd::simd<uint16_t, 2 * kLanes> lanes = codes.template bit_cast_view<uint16_t>();
  const esimd::simd<ScaleT<kInt>, kLanes> s = both_k<ScaleT<kInt>>(scales);
  esimd::simd<bf16, kCallElems> b;
#pragma unroll
  for (int r = 0; r < kPairRows; ++r)
    b.template select<kLanes, 1>(r * kLanes) = scaled<kInt>(values(lanes.template select<kLanes, 1>(r / 4 * kLanes).read(), r % 4), s);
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

// The operand: dword (k / 4) * 16 + column holds k % 4 of the 32 k. The sum with a magic number is rounded to the integer q,
// and its low byte is q as int8: in fp32 1.5 x 2^23 + q; in fp16 (kInt) 192 + q / 8, whose last place has the unit 2^-3.
template <bool kInt = kIntegerPath>
inline esimd::simd<int8_t, 2 * kCallElems> s8_operand(esimd::simd<uint8_t, kS8Codes> codes, esimd::simd<uint8_t, kS8Scales> scales) SYCL_ESIMD_FUNCTION {
  esimd::simd<float, kS8Scales> s = scale_fp32(scales);
  // values() carries 2^-14, the fp16 result 2^-3: the factor is scale / larger x kS8Full x 2^14 or x 2^11 (at most 40,960)
  const esimd::simd<float, kW4Width> larger = larger_scale(s);
  const esimd::simd<float, kW4Width> up = esimd::inv(larger) * static_cast<float>(kS8Full << (kInt ? 11 : 14));
  esimd::simd<uint16_t, 4 * kLanes> lanes = codes.template bit_cast_view<uint16_t>();
  esimd::simd<uint16_t, kCallElems> out;
#pragma unroll
  for (int j = 0; j < 2; ++j) {
    const esimd::simd<float, kW4Width> f = s.template select<kW4Width, 1>(j * kW4Width).read() * up;
    const esimd::simd<ScaleT<kInt>, kW4Width> h = f;
    const esimd::simd<ScaleT<kInt>, kLanes> factor = both_k<ScaleT<kInt>>(h);
#pragma unroll
    for (int r = 0; r < kPairRows; ++r) {
      const esimd::simd<sycl::half, kLanes> v = values(lanes.template select<kLanes, 1>((2 * j + r / 4) * kLanes).read(), r % 4);
      esimd::simd<uint8_t, kLanes> low;  // k, k + 1 of each column
      if constexpr (kInt) {
        const esimd::simd<sycl::half, kLanes> magic(sycl::half(192.f));
        esimd::simd<sycl::half, kLanes> q = v * factor + magic;
        esimd::simd<uint8_t, 2 * kLanes> bytes = q.template bit_cast_view<uint8_t>();
        low = bytes.template select<kLanes, 2>(0);
      } else {
        const esimd::simd<float, kLanes> vf = v, magic(12582912.f);
        esimd::simd<float, kLanes> q = sycl::ext::intel::experimental::esimd::fma(vf, factor, magic);
        esimd::simd<uint8_t, 4 * kLanes> bytes = q.template bit_cast_view<uint8_t>();
        low = bytes.template select<kLanes, 4>(0);
      }
      // pair row r of call j is word r % 2 of the dwords of k / 4 = 4 j + r / 2
      out.template select<kW4Width, 2>((4 * j + r / 2) * kLanes + r % 2) = low.template bit_cast_view<uint16_t>().read();
    }
  }
  return out.template bit_cast_view<int8_t>().read();
}

}  // namespace xenithium::kernels::fp4t
