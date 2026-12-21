// Xenithium · host gate for TP8 replay dispatch. No device or driver is required.
#include <sched.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <thread>
#include <vector>

#include "../src/rt/dispatch.hpp"

namespace {

using namespace std::chrono_literals;
using namespace xenithium::rt;
namespace fs = std::filesystem;

void check(bool ok, const char *message) {
  if (!ok) throw std::runtime_error(message);
}

void test_numa() {
  char root[] = "/tmp/xen-rt-numa-XXXXXX";
  check(::mkdtemp(root), "cannot create the temporary sysfs tree");
  struct Cleanup {
    fs::path path;
    ~Cleanup() { fs::remove_all(path); }
  } cleanup{root};
  const auto nodes = fs::path(root) / "devices/system/node";
  const auto pci = fs::path(root) / "bus/pci/devices/0000:04:00.0";
  fs::create_directories(nodes / "node0");
  fs::create_directories(pci);
  check(card_node(7, "", root) == 0, "single-node fallback failed");
  fs::create_directory(nodes / "node1");
  check(card_node(3, "", root) == 0 && card_node(4, "", root) == 1, "ordinal fallback failed");
  std::ofstream(pci / "numa_node") << "1\n";
  check(card_node(0, "0000:04:00.0", root) == 1, "PCI node did not override the ordinal");
  std::ofstream(pci / "numa_node") << "-1\n";
  check(card_node(7, "0000:04:00.0", root) == 1, "unknown PCI node did not use the fallback");
}

void test_dispatch() {
  using Clock = std::chrono::steady_clock;
  constexpr int cycles = 10000;
  cpu_set_t allowed{};
  const bool enough_cpus = sched_getaffinity(0, sizeof(allowed), &allowed) == 0 && CPU_COUNT(&allowed) >= 8;
  DispatchPool pool(std::vector<int>(8, 0), enough_cpus ? 2000 : 0);
  struct alignas(64) Sample {
    Clock::time_point start;
    std::thread::id worker;
    int calls = 0;
  };
  std::array<Sample, 8> ranks{};
  pool.run([&](size_t r) { ranks.at(r).worker = std::this_thread::get_id(); });
  for (size_t i = 0; i < ranks.size(); ++i)
    for (size_t j = 0; j < i; ++j) check(ranks[i].worker != ranks[j].worker, "two ranks share a worker");
  std::vector<double> skew(cycles);
  for (int step = 0; step < cycles; ++step) {
    pool.run([&](size_t r) {
      auto &s = ranks.at(r);
      s.start = Clock::now();
      check(s.worker == std::this_thread::get_id(), "worker changed ranks");
      check(s.calls++ == step, "missed or duplicate dispatch");
    });
    for (const auto &s : ranks) check(s.calls == step + 1, "dispatch returned before all ranks completed");
    auto [first, last] = std::minmax_element(ranks.begin(), ranks.end(), [](auto &a, auto &b) { return a.start < b.start; });
    skew[step] = std::chrono::duration<double, std::micro>(last->start - first->start).count();
  }
  std::sort(skew.begin(), skew.end());
  const double median = (skew[cycles / 2 - 1] + skew[cycles / 2]) / 2;
  std::printf("TP8 host dispatch, %d cycles, median %.3f us, p99 %.3f us, max %.3f us\n", cycles, median,
              skew[cycles * 99 / 100], skew.back());
  if (enough_cpus) check(median < 10, "median skew reached 10 us");

  std::this_thread::sleep_for(40ms);
  const auto start = std::clock();
  std::this_thread::sleep_for(100ms);
  const double cpu_ms = 1000.0 * (std::clock() - start) / CLOCKS_PER_SEC;
  std::printf("Idle CPU time in 100 ms was %.3f ms\n", cpu_ms);
  check(cpu_ms < 10, "idle workers still spin");

  bool caught = false;
  try {
    pool.run([](size_t r) {
      if (r == 4) throw std::logic_error("rank 4");
    });
  } catch (const std::logic_error &) {
    caught = true;
  }
  check(caught, "worker exception lost after idle");

  std::array<std::array<int, 8>, 2> counts{};
  auto submit = [&](int caller) {
    for (int i = 0; i < 100; ++i) pool.run([&](size_t r) { ++counts[caller].at(r); });
  };
  std::thread other(submit, 1);
  submit(0);
  other.join();
  for (auto &caller : counts)
    for (int n : caller) check(n == 100, "concurrent callers lost work");
}

void test_dispatch_futex_stress() {
  using Clock = std::chrono::steady_clock;
  constexpr int cycles = 50000;
  std::vector<int> nodes(8, 0);
  for (size_t r = 0; r < nodes.size(); ++r) nodes[r] = card_node(r, "");
  DispatchPool pool(nodes, 0);
  struct alignas(64) Slot {
    int calls = 0;
  };
  std::array<Slot, 8> slots{};
  const auto t0 = Clock::now();
  for (int step = 0; step < cycles; ++step) {
    if (step > 0 && (step & 1023) == 0) std::this_thread::sleep_for(200us);
    pool.run([&](size_t r) {
      if ((step & 15) == 0 && r == static_cast<size_t>((step >> 4) & 7)) std::this_thread::yield();
      check(slots.at(r).calls++ == step, "futex stress: missed or duplicate dispatch");
    });
    for (const auto &s : slots) check(s.calls == step + 1, "futex stress: dispatch returned before all ranks completed");
  }
  const double elapsed_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
  std::printf("TP8 futex stress (spin_us=0), %d cycles in %.1f ms\n", cycles, elapsed_ms);
}

}  // namespace

int main() try {
  test_numa();
  test_dispatch();
  test_dispatch_futex_stress();
  return 0;
} catch (const std::exception &e) {
  std::fprintf(stderr, "[FAIL] %s\n", e.what());
  return 1;
}
