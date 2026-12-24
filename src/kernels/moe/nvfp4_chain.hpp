// Changed by khr0za.
// Xenithium · one 128-k x 16-column block of an NVFP4 routed expert (nvfp4_experts.hpp) on XMX, for the kernels of moe_fp8.cpp.
// Device code, private to src/kernels/moe.
//
// value x scale is exact in bf16 (tile/nvfp4_tile.hpp's expand_call), so a (row, column)'s sum is one DPAS chain in k order over
// all blocks, without a scale between them. The activations carry shift_a's factor; the finished sum takes multiplier().
#pragma once

#include <cstddef>
#include <cstdint>

#include <sycl/ext/intel/esimd.hpp>
#include <sycl/sycl.hpp>

#include "xenithium/kernels/moe/nvfp4_experts.hpp"
#include "xenithium/kernels/tile/nvfp4_tile.hpp"

namespace xenithium::kernels::fp4e {

namespace esimd = sycl::ext::intel::esimd;
namespace xmx = esimd::xmx;
using bf16 = fp4t::bf16;

inline constexpr int kW = 16, kK = 16, kGroup = 128, kCalls = kGroup / kK;  // columns, k per DPAS call, k and calls per block
inline constexpr int kLoad = 2 * kFp4CallBytes, kLoads = kNvfp4ExpertBlock / kLoad;  // two calls' codes in a load

// Block nb of a section's codes, and its scales behind the section's head.
inline const uint8_t *codes_of(const uint8_t *section, ptrdiff_t nb) SYCL_ESIMD_FUNCTION { return section + nb * kNvfp4ExpertBlock; }
inline const uint8_t *scales_of(const uint8_t *section, ptrdiff_t nb) SYCL_ESIMD_FUNCTION { return section + kNvfp4ExpertHead + nb * kNvfp4ExpertBlockScales; }
// What a finished sum is multiplied by: matrix i of the section (gate 0, up 1; down 0).
inline float multiplier(const uint8_t *section, int i) SYCL_ESIMD_FUNCTION { return reinterpret_cast<const float *>(section)[i] * fp4t::kSumFactor; }

// acc (M x 16 fp32) continued over one block: acc + a (M x 128 bf16, through fp4t::shift_a) x the block's weights. The codes come
// through L2, two calls at a time with one load in advance.
// Registers at M = 8: 32 (a) + 8 (two loads) + 2 (scales) + 8 (B) + 6 (expansion) + 4 (A tile) + 8 (acc) = 68.
template <int M>
inline esimd::simd<float, M * kW> chain(esimd::simd<float, M * kW> acc, const uint8_t *codes, const uint8_t *scales, esimd::simd<bf16, M * kGroup> a) SYCL_ESIMD_FUNCTION {
  const esimd::simd<uint8_t, kNvfp4ExpertBlockScales> sb = esimd::block_load<uint8_t, kNvfp4ExpertBlockScales>(scales);
  esimd::simd<uint8_t, kLoad> cur = esimd::block_load<uint8_t, kLoad>(codes);
#pragma unroll
  for (int p = 0; p < kLoads; ++p) {
    esimd::simd<uint8_t, kLoad> nxt;
    if (p + 1 < kLoads) nxt = esimd::block_load<uint8_t, kLoad>(codes + (p + 1) * kLoad);
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const int j = 2 * p + i;
      const esimd::simd<bf16, fp4t::kCallElems> b =
          fp4t::expand_call(cur.template select<kFp4CallBytes, 1>(i * kFp4CallBytes).read(), fp4t::call_scales<kW>(sb.template select<kW, 1>(j * kW).read()));
      esimd::simd<bf16, M * kK> tile;
#pragma unroll
      for (int row = 0; row < M; ++row) tile.template select<kK, 1>(row * kK) = a.template select<kK, 1>(row * kGroup + j * kK);
      acc = xmx::dpas<8, M, float, float, bf16, bf16>(acc, b, tile);
    }
    if (p + 1 < kLoads) cur = nxt;
  }
  return acc;
}

}  // namespace xenithium::kernels::fp4e
