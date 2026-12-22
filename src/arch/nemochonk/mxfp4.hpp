// Xenithium · MXFP4 weights on XMX: the E2M1 codes and E8M0 scales of a 16-column tile as DPAS operands, and the experts'
// clamped ReLU^2. Shared by the decode (kernels.cpp) and the prompt (prefill_kernels.cpp) kernels.
#pragma once

#include <cstdint>

#include <sycl/ext/intel/esimd.hpp>

#include "xenithium/arch/nemochonk/kernels.hpp"

namespace xenithium::arch::nemochonk {

namespace esimd = sycl::ext::intel::esimd;

constexpr auto kPastL2 = esimd::properties{
    esimd::cache_hint_L1<esimd::cache_hint::cached>,
    esimd::cache_hint_L2<esimd::cache_hint::uncached>,
    esimd::alignment<16>,
};

// Exact bit-level E2M1 nibble -> BF16 SIMD decode (zero LUT, pure 16-bit integer bit ops).
template <int N>
inline esimd::simd<bf16, N> e2m1_nibbles_to_bf16(esimd::simd<uint8_t, N> nib) SYCL_ESIMD_FUNCTION {
  esimd::simd<uint16_t, N> n16 = nib;
  esimd::simd<uint16_t, N> sign = (n16 & static_cast<uint16_t>(8)) << 12;
  esimd::simd<uint16_t, N> mag = n16 & static_cast<uint16_t>(7);
  esimd::simd<uint16_t, N> bits = (mag << 6) + static_cast<uint16_t>(0x3F00u);
  bits.merge(static_cast<uint16_t>(0x3F00u), mag == static_cast<uint16_t>(1));
  bits.merge(static_cast<uint16_t>(0x0000u), mag == static_cast<uint16_t>(0));
  bits |= sign;
  return bits.template bit_cast_view<bf16>().read();
}

// Unpack one 128-byte VNNI slice ([k_pair=8][lane=16]) -> 256 bf16 XMX DPAS B-operand.
inline esimd::simd<bf16, 256> mxfp4_vnni_call(esimd::simd<uint8_t, 128> bytes) SYCL_ESIMD_FUNCTION {
  esimd::simd<bf16, 256> b;
  b.select<128, 2>(0) = e2m1_nibbles_to_bf16<128>(bytes & static_cast<uint8_t>(0x0Fu));
  b.select<128, 2>(1) = e2m1_nibbles_to_bf16<128>(bytes >> static_cast<uint8_t>(4));
  return b;
}

inline esimd::simd<float, 16> e8m0_scales16(const uint8_t *s_ptr) SYCL_ESIMD_FUNCTION {
  const esimd::simd<uint8_t, 16> raw = esimd::block_load<uint8_t, 16>(s_ptr, kPastL2);
  esimd::simd<uint32_t, 16> bits = esimd::simd<uint32_t, 16>(raw) << 23;
  return bits.template bit_cast_view<float>().read();
}

inline esimd::simd<bf16, 16> esimd_clamped_relu2_v16(esimd::simd<float, 16> x, float clamp_scale) SYCL_ESIMD_FUNCTION {
  esimd::simd<float, 16> z = esimd::max<float>(x, 0.0f) / clamp_scale;
  esimd::simd<float, 16> e = esimd::exp(-2.0f * z);
  esimd::simd<float, 16> c = clamp_scale * ((1.0f - e) / (1.0f + e));
  esimd::simd<float, 16> r = esimd::simd<bf16, 16>(c);
  r.merge(0.0f, x <= 0.0f);
  return esimd::simd<bf16, 16>(r * r);
}

}  // namespace xenithium::arch::nemochonk
