// Xenithium · weight loads of the 8-bit tiles (fp8_tile.hpp, i8_tile.hpp): a 2048-byte block as four 512-byte loads.
// STREAM: L1 streaming + L2 uncached, for a block that one thread of the launch reads once (a routed expert's tile in
// a decode step). The experts a step reads then leave the L2 to activations, KV windows and logits.
// Not for a block that several work-groups read: past L2 each of them reads it from DRAM again. Blocks sit at
// 2048-byte multiples of 1 KiB aligned blobs, so no load splits a 256-byte DRAM access.
#pragma once

#include <cstdint>

#include <sycl/ext/intel/esimd.hpp>
#include <sycl/sycl.hpp>

namespace xenithium::kernels::w8t {

namespace esimd = sycl::ext::intel::esimd;

inline constexpr int kBlockBytes = 2048, kLoadBytes = 512, kLoads = kBlockBytes / kLoadBytes;
inline constexpr int kPrefetchBytes = 256;  // the most one LSC prefetch message takes

inline constexpr auto kStreamL1L2 = esimd::properties{esimd::cache_hint_L1<esimd::cache_hint::streaming>,
                                                      esimd::cache_hint_L2<esimd::cache_hint::uncached>, esimd::alignment<16>};

template <bool STREAM>
inline esimd::simd<uint8_t, kLoadBytes> load(const uint8_t *p) SYCL_ESIMD_FUNCTION {
  if constexpr (STREAM) return esimd::block_load<uint8_t, kLoadBytes>(p, kStreamL1L2);
  else return esimd::block_load<uint8_t, kLoadBytes>(p);
}

// The block the thread reads after this one, into L1 with the demand loads' hints (it bypasses L2 as they do). One block
// ahead is 2 KiB a thread, 128 KiB for a core's 64 threads: with gate_up's 64 KiB of SLM that fits the 256 KiB of L1.
// Two blocks ahead would not.
inline void prefetch_block(const uint8_t *p) SYCL_ESIMD_FUNCTION {
#pragma unroll
  for (int j = 0; j < kBlockBytes / kPrefetchBytes; ++j)
    esimd::prefetch<uint32_t, kPrefetchBytes / 4>(reinterpret_cast<const uint32_t *>(p + j * kPrefetchBytes), kStreamL1L2);
}

}  // namespace xenithium::kernels::w8t
