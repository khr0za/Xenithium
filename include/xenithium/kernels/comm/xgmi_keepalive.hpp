// Xenithium · host reads that keep the link between two AMD EPYC sockets (xGMI) at its full width.
//
// The CPUs narrow the link when it carries little. A TP8 prompt's third hop crosses it in bursts of about 2 ms, which do
// not widen it: hop 3 then takes about 2.15 us per token in place of 0.3-0.5 (xenithium-test-wire --shader-hop-profile).
// About 6 ms of full traffic widen it. A host setting (HSMP message 0Ch, or the BIOS) that fixes the width is better:
// it costs no CPU time and no traffic.
#pragma once

#include <sched.h>

#include <atomic>
#include <cstdint>
#include <stop_token>
#include <thread>
#include <vector>

namespace xenithium::kernels {

// Two threads on each socket read memory of the other socket between start() and stop(), and sleep otherwise. They run
// only on CPUs that the creating thread may use. When those are all on one socket, or the memory cannot be bound to a
// socket, there are no reads and ready() is false.
//
// A thread reads without a pause for 15 ms after start(), and for 15 ms after each read that shows a narrow link. Then
// it keeps the pace.
class XgmiKeepalive {
 public:
  static constexpr double kPaceGbps = 3.0;

  explicit XgmiKeepalive(double pace_gbps = kPaceGbps);  // the pace in GB/s, each way
  ~XgmiKeepalive();
  XgmiKeepalive(const XgmiKeepalive &) = delete;
  XgmiKeepalive &operator=(const XgmiKeepalive &) = delete;

  bool ready() const { return bound_ == 2 * kPerSocket; }
  void start();
  void stop();

  uint64_t bytes_to(int socket) const { return bytes_[socket]; }  // since the constructor
  int narrowed() const { return narrowed_; }                       // times that a paced read found the link narrow

 private:
  static constexpr int kPerSocket = 2;
  void read(std::stop_token stop, cpu_set_t cpus, int node);

  double pace_gbps_;
  std::atomic<int> prepared_ = 0, bound_ = 0, active_ = 0, narrowed_ = 0;
  std::atomic<uint64_t> bytes_[2] = {0, 0};
  std::vector<std::jthread> threads_;
};

// The process's reads during one TP8 prompt group. They are off unless XEN_WIRE_XGMI_KEEPALIVE is 1.
class ScopedXgmiKeepalive {
 public:
  explicit ScopedXgmiKeepalive(bool tp8);
  ~ScopedXgmiKeepalive();
  ScopedXgmiKeepalive(const ScopedXgmiKeepalive &) = delete;
  ScopedXgmiKeepalive &operator=(const ScopedXgmiKeepalive &) = delete;

 private:
  XgmiKeepalive *reads_ = nullptr;
};

}  // namespace xenithium::kernels
