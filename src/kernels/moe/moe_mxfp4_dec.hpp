// MXFP4 stays in GGUF byte order. Emit ordinary (non-interleaved) int8 rows for both dp4a and DPAS.
#pragma once

#include "moe_iq_dec.hpp"
#include "xenithium/kernels/moe/mxfp4.hpp"

namespace xenithium::kernels::iqk {

// The low 4-bit code of every byte as its signed MXFP4 value (DecMxfp4::values).
// Codes 0 to 3 stay, 4 to 7 become 4, 6, 8, 12, bit 3 negates and -0 gives 0.
// The high nibbles are ignored and no carry crosses a byte. A table lookup
// (iselect) costs one register-indirect read per weight instead.
template <int N>
inline simd<uint32_t, N> mx_signed_codes(simd<uint32_t, N> x) SYCL_ESIMD_FUNCTION {
  const simd<uint32_t, N> mag = x & 0x07070707u;
  const simd<uint32_t, N> big = x & 0x04040404u;
  const simd<uint32_t, N> add = mag & (big - (big >> 2));
  const simd<uint32_t, N> v = mag + add + ((add << 1) & add);
  const simd<uint32_t, N> neg = x & 0x08080808u;
  const simd<uint32_t, N> one = neg >> 3;
  const simd<uint32_t, N> top = neg << 4;  // bit 7 stops the carry of the byte negation
  return ((v ^ (top - one)) + one) ^ top;
}

// Eight groups of 16 code bytes as eight rows of 32 int8 weights. The low
// nibbles are weights 0 to 15 of a group and the high nibbles are 16 to 31.
inline simd<int32_t, 64> mx_signed_rows(simd<uint32_t, 32> raw) SYCL_ESIMD_FUNCTION {
  const simd<uint32_t, 8> shift = simd<uint32_t, 8>(0, 1) & 4u;
  simd<uint32_t, 64> w;
#pragma unroll
  for (int g = 0; g < 8; ++g) w.template select<8, 1>(8 * g) = raw.template replicate_w<2, 4>(4 * g) >> shift;
#pragma unroll
  for (int i = 0; i < 64; i += 16)
    w.template select<16, 1>(i) = mx_signed_codes<16>(w.template select<16, 1>(i).read());
  return w.template bit_cast_view<int32_t>().read();
}

struct DecMxfp4Device : DecMxfp4 {
  static constexpr IqType kType = IqType::mxfp4;
  static constexpr int BX = iq_block_bytes(kType), NS = 8, kTableBytes = 0;
  static constexpr bool kIL = false;
  static const uint32_t *table32() SYCL_ESIMD_FUNCTION { return nullptr; }

  template <int LK, int SG, typename V8, typename V16>
  static void weights(V8 x8, V16, int o, IqCtx &, simd<int32_t, 64> &w, simd<float, NS> &sc) SYCL_ESIMD_FUNCTION {
    simd<uint32_t, 32> raw;
    auto bytes = raw.template bit_cast_view<uint8_t>();
#pragma unroll
    for (int g = 0; g < NS; ++g) {
      const int at = o + 17 * g;
      sc[g] = sycl::bit_cast<float>(scale_bits(static_cast<uint8_t>(x8[at])));
      bytes.template select<16, 1>(16 * g) = simd<uint8_t, 16>(x8.template select<16, 1>(at + 1));
    }
    w = mx_signed_rows(raw);
  }
};

}  // namespace xenithium::kernels::iqk
