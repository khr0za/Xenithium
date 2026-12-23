// Xenithium · the in-place read-rate sweep (comm/read_rate.hpp).
#include "xenithium/kernels/comm/read_rate.hpp"

#include <algorithm>
#include <chrono>
#include <stdexcept>
#include <string>

namespace xenithium::kernels {

namespace {

// Work-items in flight and their work-group: 4 MiB of reads outstanding per pass, enough to cover the PCIe latency on a
// B70 (not swept; the rate is a readout, not a tuned path).
constexpr size_t kSweepItems = size_t{1} << 18;
constexpr size_t kSweepGroup = 256;
constexpr int kTimedSweeps = 3;
// Any value: an XOR of the sweep's words equal to it stores to the sink, which keeps the reads from being dropped.
constexpr uint32_t kKeepReadsValue = 0x9E3779B9u;

}  // namespace

double read_rate_gbps(sycl::queue &q, const void *src, size_t bytes, uint32_t *sink) {
  if (bytes < kReadRateMinBytes || bytes % kReadRateWordBytes != 0)
    throw std::invalid_argument("read_rate_gbps: " + std::to_string(bytes) + " bytes; needs a multiple of " + std::to_string(kReadRateWordBytes) +
                                " and at least " + std::to_string(kReadRateMinBytes));
  const size_t words = bytes / kReadRateWordBytes;
  const auto *v = static_cast<const sycl::uint4 *>(src);
  double best_gbps = 0;
  for (int sweep = 0; sweep <= kTimedSweeps; ++sweep) {
    const auto t0 = std::chrono::steady_clock::now();
    q.parallel_for(sycl::nd_range<1>(kSweepItems, kSweepGroup), [=](sycl::nd_item<1> it) {
       uint32_t acc = 0;
       for (size_t i = it.get_global_id(0); i < words; i += kSweepItems) {
         const sycl::uint4 w = v[i];
         acc ^= w.x() ^ w.y() ^ w.z() ^ w.w();
       }
       if (acc == kKeepReadsValue) sink[0] = acc;
     }).wait();
    const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    if (sweep > 0 && s > 0) best_gbps = std::max(best_gbps, static_cast<double>(bytes) / s / 1e9);
  }
  return best_gbps;
}

}  // namespace xenithium::kernels
