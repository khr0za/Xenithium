// Xenithium · weight loads of the 8-bit tiles (fp8_tile.hpp, i8_tile.hpp): a 2048-byte block as four 512-byte loads,
// through L2 (past L2 they cost a Qwen4 decode step a fifth of its speed). Blocks sit at 2048-byte multiples
// of 1 KiB aligned blobs, so no load splits a 256-byte DRAM access.
#pragma once

#include <cstdint>

#include <sycl/ext/intel/esimd.hpp>
#include <sycl/sycl.hpp>

namespace xenithium::kernels::w8t {

namespace esimd = sycl::ext::intel::esimd;

inline constexpr int kBlockBytes = 2048, kLoadBytes = 512, kLoads = kBlockBytes / kLoadBytes;

inline esimd::simd<uint8_t, kLoadBytes> load(const uint8_t *p) SYCL_ESIMD_FUNCTION { return esimd::block_load<uint8_t, kLoadBytes>(p); }

}  // namespace xenithium::kernels::w8t
