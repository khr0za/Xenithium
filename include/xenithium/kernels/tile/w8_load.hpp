// Xenithium · weight loads of the 8-bit tiles (fp8_tile.hpp, i8_tile.hpp): a 2048-byte block as four 512-byte loads
// through L1 and L2. Blocks sit at 2048-byte multiples of 1 KiB aligned blobs, so no load splits a 256-byte DRAM access.
// Loads past L2 (L1 streaming, L2 uncached, the next block prefetched) were slower: two B70 at 150 W, Qwen4-35B-A3B
// with FP8 experts, 16 streams: 696 tok/s past L2, 847 with these.
#pragma once

#include <cstdint>

#include <sycl/ext/intel/esimd.hpp>
#include <sycl/sycl.hpp>

namespace xenithium::kernels::w8t {

namespace esimd = sycl::ext::intel::esimd;

inline constexpr int kBlockBytes = 2048, kLoadBytes = 512, kLoads = kBlockBytes / kLoadBytes;
inline constexpr int kCallBytes = kLoadBytes / 2, kCalls = 2 * kLoads;  // one bf16 DPAS call's codes

// How many of a block's loads are live at a time: registers against loads in flight.
enum class Loads : uint8_t {
  one,    // 8 registers
  two,    // 16: each load is issued one load ahead of its use
  block,  // 32: all four issued together
};
// The decode launches' choice for M rows a DPAS call: 8 rows hold 32 registers of activations, and with two loads IGC
// spilled the gate | up kernels.
template <int M>
inline constexpr Loads kDecodeLoads = M <= 4 ? Loads::block : Loads::one;

// use(j, codes) for the block's DPAS calls j = 0 .. kCalls - 1 in order.
template <Loads L, typename Use>
inline void for_calls(const uint8_t *wp, Use &&use) SYCL_ESIMD_FUNCTION {
  if constexpr (L == Loads::block) {
    esimd::simd<uint8_t, kBlockBytes> raw;
#pragma unroll
    for (int p = 0; p < kLoads; ++p) raw.template select<kLoadBytes, 1>(p * kLoadBytes) = esimd::block_load<uint8_t, kLoadBytes>(wp + p * kLoadBytes);
#pragma unroll
    for (int j = 0; j < kCalls; ++j) use(j, raw.template select<kCallBytes, 1>(j * kCallBytes).read());
  } else {
    esimd::simd<uint8_t, kLoadBytes> cur = esimd::block_load<uint8_t, kLoadBytes>(wp);
#pragma unroll
    for (int p = 0; p < kLoads; ++p) {
      const uint8_t *next = wp + (p + 1) * kLoadBytes;
      esimd::simd<uint8_t, kLoadBytes> ahead;
      if constexpr (L == Loads::two) {
        if (p + 1 < kLoads) ahead = esimd::block_load<uint8_t, kLoadBytes>(next);
      }
      use(2 * p, cur.template select<kCallBytes, 1>(0).read());
      use(2 * p + 1, cur.template select<kCallBytes, 1>(kCallBytes).read());
      if (p + 1 < kLoads) {
        if constexpr (L == Loads::two) cur = ahead;
        else cur = esimd::block_load<uint8_t, kLoadBytes>(next);
      }
    }
  }
}

}  // namespace xenithium::kernels::w8t
