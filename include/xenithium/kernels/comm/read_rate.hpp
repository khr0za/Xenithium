// Xenithium · the rate a kernel reads memory in place at: a grid-stride sweep of 16-byte words, timed on the host.
//
// For a load-time readout (the expert read counters' share of a step), not a hot path: pointed at pinned host memory it
// reads over PCIe the way the decode MoE reads a cold expert's blob, so its rate prices those reads.
#pragma once

#include <cstddef>
#include <cstdint>

#include <sycl/sycl.hpp>

namespace xenithium::kernels {

// A shorter sweep is timed mostly as launch overhead.
inline constexpr size_t kReadRateMinBytes = size_t{16} << 20;
inline constexpr size_t kReadRateWordBytes = 16;  // one sycl::uint4 per read

// GB/s of one sweep over `bytes` at src (a multiple of kReadRateWordBytes, at least kReadRateMinBytes): the best of the
// timed sweeps after an untimed first one, which touches the pages. sink: 4 bytes of device memory the sweep may write,
// so the compiler keeps its reads. Waits for each sweep on q.
[[nodiscard]] double read_rate_gbps(sycl::queue &q, const void *src, size_t bytes, uint32_t *sink);

}  // namespace xenithium::kernels
