// MXFP4 stays in GGUF byte order. Emit ordinary (non-interleaved) int8 rows for both dp4a and DPAS.
#pragma once

#include "moe_iq_dec.hpp"
#include "xenithium/kernels/moe/mxfp4.hpp"

namespace xenithium::kernels::iqk {

struct DecMxfp4Device : DecMxfp4 {
  static constexpr IqType kType = IqType::mxfp4;
  static constexpr int BX = iq_block_bytes(kType), NS = 8, kTableBytes = 0;
  static constexpr bool kIL = false;
  static const uint32_t *table32() SYCL_ESIMD_FUNCTION { return nullptr; }

  template <int LK, int SG, typename V8, typename V16>
  static void weights(V8 x8, V16, int o, IqCtx &, simd<int32_t, 64> &w, simd<float, NS> &sc) SYCL_ESIMD_FUNCTION {
    simd<int16_t, 16> lut;
#pragma unroll
    for (int i = 0; i < 16; ++i) lut[i] = values[i];
    simd<int8_t, 256> codes;
#pragma unroll
    for (int g = 0; g < NS; ++g) {
      const int at = o + 17 * g;
      sc[g] = sycl::bit_cast<float>(scale_bits(static_cast<uint8_t>(x8[at])));
      const simd<uint16_t, 16> q = simd<uint8_t, 16>(x8.template select<16, 1>(at + 1));
      codes.template select<16, 1>(32 * g) = lut.iselect(simd<uint16_t, 16>(q & 15u));
      codes.template select<16, 1>(32 * g + 16) = lut.iselect(simd<uint16_t, 16>(q >> 4));
    }
    w = codes.template bit_cast_view<int32_t>();
  }
};

}  // namespace xenithium::kernels::iqk
