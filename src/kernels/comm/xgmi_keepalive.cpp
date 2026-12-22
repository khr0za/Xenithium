// Xenithium · host reads across the two sockets (comm/xgmi_keepalive.hpp).
#include "xenithium/kernels/comm/xgmi_keepalive.hpp"

#include <linux/mempolicy.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <unistd.h>

#include <chrono>
#include <cstddef>
#include <cstdio>
#include <cstring>
#include <string>

#include "xenithium/util/env.hpp"

namespace xenithium::kernels {

XgmiKeepalive::XgmiKeepalive(double pace_gbps) : pace_gbps_(pace_gbps) {
  cpu_set_t allowed, on[2];
  CPU_ZERO(&allowed);
  CPU_ZERO(&on[0]);
  CPU_ZERO(&on[1]);
  if (sched_getaffinity(0, sizeof allowed, &allowed) != 0) return;
  for (int node = 0; node < 2; ++node) {
    const std::string dir = "/sys/devices/system/node/node" + std::to_string(node) + "/cpu";
    for (int cpu = 0; cpu < CPU_SETSIZE; ++cpu)
      if (CPU_ISSET(cpu, &allowed) && access((dir + std::to_string(cpu)).c_str(), F_OK) == 0) CPU_SET(cpu, &on[node]);
  }
  if (CPU_COUNT(&on[0]) == 0 || CPU_COUNT(&on[1]) == 0) return;
  for (int node = 0; node < 2; ++node)
    for (int i = 0; i < kPerSocket; ++i)
      threads_.emplace_back([this, cpus = on[node], node](std::stop_token stop) { read(stop, cpus, node); });
  while (prepared_ < 2 * kPerSocket) std::this_thread::sleep_for(std::chrono::milliseconds(1));
}

XgmiKeepalive::~XgmiKeepalive() {
  for (auto &t : threads_) t.request_stop();
  start();  // wakes the threads
  threads_.clear();
}

void XgmiKeepalive::start() {
  ++active_;
  active_.notify_all();
}

void XgmiKeepalive::stop() { --active_; }

void XgmiKeepalive::read(std::stop_token stop, cpu_set_t cpus, int node) {
  using Clock = std::chrono::steady_clock;
  constexpr size_t kBytes = size_t{64} << 20, kStep = size_t{1} << 20;  // an L3 cache holds 32 MiB
  constexpr auto kBurst = std::chrono::milliseconds(15);
  // One thread reads 7-8 GB/s on a wide link. A narrow link gives both threads of a socket 2-3 GB/s together.
  constexpr double kNarrowGbps = 4.0;
  const auto period = std::chrono::nanoseconds(static_cast<int64_t>(kStep * kPerSocket / pace_gbps_));

  void *p = mmap(nullptr, kBytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  const unsigned long far = 1ul << (node ^ 1);
  const bool ok = p != MAP_FAILED && sched_setaffinity(0, sizeof cpus, &cpus) == 0 &&
                  syscall(SYS_mbind, p, kBytes, MPOL_BIND, &far, sizeof far * 8, 0ul) == 0;
  if (ok) std::memset(p, 1, kBytes);  // the pages of an untouched mapping are all the same zero page
  bound_ += ok;
  ++prepared_;

  const auto *data = static_cast<const volatile uint8_t *>(p);
  size_t at = 0;
  while (ok) {
    active_.wait(0);
    auto burst_end = Clock::now() + kBurst;
    while (active_ > 0 && !stop.stop_requested()) {
      const auto begin = Clock::now();
      for (size_t i = 0; i < kStep; i += 64) (void)data[at + i];
      const auto end = Clock::now();
      at = (at + kStep) % kBytes;
      bytes_[node] += kStep;
      if (static_cast<double>(kStep) / std::chrono::duration<double, std::nano>(end - begin).count() < kNarrowGbps) {
        narrowed_ += end > burst_end;
        burst_end = end + kBurst;
      }
      if (end > burst_end) std::this_thread::sleep_until(begin + period);
    }
    if (stop.stop_requested()) break;
  }
  if (p != MAP_FAILED) munmap(p, kBytes);
}

ScopedXgmiKeepalive::ScopedXgmiKeepalive(bool tp8) {
  static const bool on = util::env_is_one("XEN_WIRE_XGMI_KEEPALIVE");
  if (!on || !tp8) return;
  static XgmiKeepalive reads;
  [[maybe_unused]] static const int said =
      std::fprintf(stderr, reads.ready() ? "wire: XEN_WIRE_XGMI_KEEPALIVE: four host threads read across the sockets during a prompt\n"
                                         : "wire: XEN_WIRE_XGMI_KEEPALIVE: off, it needs allowed CPUs and memory on both sockets\n");
  if (!reads.ready()) return;
  reads_ = &reads;
  reads_->start();
}

ScopedXgmiKeepalive::~ScopedXgmiKeepalive() {
  if (reads_) reads_->stop();
}

}  // namespace xenithium::kernels
