// Host side of graph replay. Keep this independent of SYCL and the Level Zero loader.
#pragma once

#include <sched.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <exception>
#include <fstream>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#include "xenithium/util/env.hpp"

namespace xenithium::rt {

inline constexpr unsigned kDefaultSpinBudgetUs = 50;

inline unsigned spin_budget_us_from(std::optional<long long> env_us) {
  const auto us = std::clamp(env_us.value_or(kDefaultSpinBudgetUs), 0LL, 100000LL);
  return static_cast<unsigned>(us);
}

inline unsigned spin_budget_us() {
  static const unsigned us = spin_budget_us_from(util::env_int("XEN_RT_SPIN_US"));
  return us;
}

inline int card_node(size_t ordinal, std::string_view bdf, std::string_view sys_root = "/sys") {
  const std::string root(sys_root);
  auto present = [&](int n) { return access((root + "/devices/system/node/node" + std::to_string(n)).c_str(), F_OK) == 0; };
  int node = -1;
  if (!bdf.empty() && std::ifstream(root + "/bus/pci/devices/" + std::string(bdf) + "/numa_node") >> node && node >= 0 && present(node))
    return node;
  return ordinal >= 4 && ordinal < 8 && present(1) ? 1 : 0;
}

// The CPU expert pools allocate upwards from CPU 0.
inline int local_cpu(const cpu_set_t &available, int node) {
  const std::string prefix = "/sys/devices/system/node/node" + std::to_string(node) + "/cpu";
  for (int cpu = CPU_SETSIZE - 1; cpu >= 0; --cpu)
    if (CPU_ISSET(cpu, &available) && access((prefix + std::to_string(cpu)).c_str(), F_OK) == 0) return cpu;
  return -1;
}

inline bool pin_cpu(int cpu) {
  if (cpu < 0) return false;
  cpu_set_t mask{};
  CPU_SET(cpu, &mask);
  return sched_setaffinity(0, sizeof(mask), &mask) == 0;
}

inline void spin_pause() {
#if defined(__x86_64__) || defined(__i386__)
  __builtin_ia32_pause();
#else
  std::this_thread::yield();
#endif
}

// Bounded pause spin up to deadline (default 50 us), then brief yielding backoff
// before parking on atomic::wait so host CPU cores stay free for Engram and HTTP workers.
class SpinWait {
 public:
  using Clock = std::chrono::steady_clock;
  static constexpr int kPauseMax = 16;
  static constexpr int kYieldMax = 8;

  explicit SpinWait(Clock::time_point deadline, int max_yields = kYieldMax)
      : deadline_(deadline), max_yields_(max_yields) {}

  bool step() {
    if (Clock::now() < deadline_) {
      for (int i = 0; i < pauses_; ++i) spin_pause();
      if (pauses_ < kPauseMax) pauses_ <<= 1;
      return true;
    }
    if (yields_ < max_yields_) {
      ++yields_;
      std::this_thread::yield();
      return true;
    }
    return false;
  }

  int yields() const { return yields_; }

 private:
  Clock::time_point deadline_;
  int max_yields_;
  int pauses_ = 1;
  int yields_ = 0;
};

// Publish an odd generation to wake the whole group. Only after all ranks
// acknowledge it do we publish the even generation that starts submission.
// A late wake from an idle pool thus costs time before the first launch.
class DispatchPool {
  using Clock = std::chrono::steady_clock;
  struct alignas(64) Rank {
    std::atomic<unsigned> ack{0};
    std::exception_ptr error;
    std::thread worker;
  };

 public:
  explicit DispatchPool(const std::vector<int> &nodes, unsigned spin_us = spin_budget_us())
      : ranks_(nodes.size()), budget_(spin_us) {
    cpu_set_t available{};
    sched_getaffinity(0, sizeof(available), &available);
    try {
      for (size_t r = 0; r < nodes.size(); ++r) {
        const int cpu = local_cpu(available, nodes[r]);
        if (cpu >= 0) CPU_CLR(cpu, &available);
        ranks_[r].worker = std::thread([this, r, cpu] { work(r, cpu); });
      }
    } catch (...) {
      stop();
      throw;
    }
  }

  ~DispatchPool() { stop(); }

  template <class Task>
  void run(Task task) {
    std::lock_guard lock(submit_);
    // Borrow the caller's stack until every rank has reported completion.
    task_ = &task;
    call_ = [](void *p, size_t r) { (*static_cast<Task *>(p))(r); };
    advance();
    advance();
    for (auto &rank : ranks_)
      if (rank.error) std::rethrow_exception(rank.error);
  }

 private:
  static void await(std::atomic<unsigned> &word, unsigned previous, Clock::time_point deadline, bool allow_yield) {
    SpinWait wait(deadline, allow_yield ? SpinWait::kYieldMax : 1);
    while (word.load(std::memory_order_acquire) == previous) {
      if (!wait.step()) word.wait(previous, std::memory_order_seq_cst);
    }
  }

  void advance() {
    const unsigned previous = phase_.fetch_add(1, std::memory_order_seq_cst);
    phase_.notify_all();
    const auto deadline = Clock::now() + budget_;
    const bool allow_yield = budget_.count() > 0;
    for (auto &rank : ranks_) await(rank.ack, previous, deadline, allow_yield);
  }

  void work(size_t r, int cpu) {
    pin_cpu(cpu);
    auto &rank = ranks_[r];
    unsigned seen = 0;
    const bool allow_yield = budget_.count() > 0;
    for (;;) {
      await(phase_, seen, Clock::now() + budget_, allow_yield);
      if (!call_) return;
      if ((++seen & 1u) == 0) {
        rank.error = nullptr;
        try {
          call_(task_, r);
        } catch (...) {
          rank.error = std::current_exception();
        }
      }
      rank.ack.store(seen, std::memory_order_seq_cst);
      rank.ack.notify_one();
    }
  }

  void stop() {
    call_ = nullptr;
    phase_.fetch_add(1, std::memory_order_seq_cst);
    phase_.notify_all();
    for (auto &rank : ranks_)
      if (rank.worker.joinable()) rank.worker.join();
  }

  std::vector<Rank> ranks_;
  std::chrono::microseconds budget_;
  std::mutex submit_;
  void *task_ = nullptr;
  void (*call_)(void *, size_t) = nullptr;
  alignas(64) std::atomic<unsigned> phase_{0};
};

}  // namespace xenithium::rt
