// Xenithium · bulk copies between device memory and plain host memory beside the step loop (the KV store's threads).
//
// Each card has kLanes lanes: an in-order queue of its own and a pinned staging buffer. A call takes a free lane of its
// card (it waits while all are in use), so any thread may call and several calls run at once. The caller orders the
// copies against the compute queues: Fence waits, on the host, for everything submitted to them before it.
#pragma once

#include <condition_variable>
#include <cstddef>
#include <functional>
#include <memory>
#include <mutex>
#include <vector>

#include <sycl/sycl.hpp>

#include "xenithium/model/kv_bytes.hpp"
#include "xenithium/rt/fabric.hpp"

namespace xenithium::arch {

class SideCopy {
 public:
  explicit SideCopy(Fabric &fab);
  ~SideCopy();
  SideCopy(const SideCopy &) = delete;
  SideCopy &operator=(const SideCopy &) = delete;

  void read(int card, const std::vector<model::KvRun> &from, char *to) { copy(card, from, to, true); }
  void write(int card, const std::vector<model::KvRun> &to, const char *from) { copy(card, to, const_cast<char *>(from), false); }
  // The end of the server: no copy starts any more (it throws), and the running ones are done when this returns.
  void close();
  // Step thread: a function that waits (any thread) for what the cards' compute queues hold now.
  std::function<void()> fence();

 private:
  static constexpr int kLanes = 3;
  static constexpr size_t kStaging = size_t{16} << 20;
  struct Lane {
    sycl::queue q;
    char *staging = nullptr;  // pinned on the lane's first use
    bool busy = false;
  };
  void copy(int card, const std::vector<model::KvRun> &runs, char *host, bool read);
  Fabric &fab_;
  std::mutex mu_;
  std::condition_variable cv_;
  bool closed_ = false;
  std::vector<std::vector<Lane>> lanes_;  // [card]
};

}  // namespace xenithium::arch
