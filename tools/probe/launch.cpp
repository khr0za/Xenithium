// blueshift-probe launch: the cost of one kernel launch on each card, inside a replayed SYCL graph (the decode
// steps' form) and eager. One card at a time, no cross-card code. --tp 1 runs device 0 only (with ZE_AFFINITY_MASK=1:
// card B alone). Kernels: the decode profile's stamp (1 item, writes
// rdtsc) and a small grid (512 work-groups of 16 items, one float store each). Per card and N:
//   graph span / N   = the replay's GPU time (its event) per launch;
//   graph stamps / N = rdtsc distance from the first to the last stamp per launch (stamp kernel only);
//   eager stamps / N = the same for N stamps submitted one by one.
// The decode profile adds about 270 stamps per Flash-Next step; this says what each one costs. First the counter rate
// that every mailbox wait bound counts in (a 1 ms spin at the assumed 2.8 GHz).
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <vector>

#include <sycl/ext/oneapi/experimental/graph.hpp>

#include "probe.hpp"
#include "xenithium/kernels/comm/wire.hpp"
#include "xenithium/rt/fabric.hpp"

namespace {
namespace k = xenithium::kernels;
namespace l0 = xenithium::l0;
namespace sx = sycl::ext::oneapi::experimental;
namespace ip = sycl::info::event_profiling;

double med(std::vector<double> v) {
  if (v.empty()) return 0;
  std::sort(v.begin(), v.end());
  return v[v.size() / 2];
}
}  // namespace

int cmd_launch(int iters) {
  const auto loader = l0::Loader::open();
  const std::vector<size_t> devs = tp_devices("launch", false);
  xenithium::Fabric fab(loader, devs);
  constexpr int kMaxN = 512, kGroups = 512, kItems = 16;
  std::printf("launch: us per launch, median of %d replays; ns per rdtsc cycle calibrated per card by events\n", iters);
  std::printf("card  kernel  N    graph span/N  graph stamps/N  eager stamps/N  graph wall/N (host)\n");
  for (int c = 0; c < static_cast<int>(devs.size()); ++c) {
    sycl::queue &q = fab.compute(c);
    auto *st = static_cast<uint64_t *>(fab.alloc(c, (kMaxN + 2) * 8));
    auto *buf = static_cast<float *>(fab.alloc(c, kGroups * kItems * 4));
    q.memset(buf, 0, kGroups * kItems * 4).wait();
    // ns per rdtsc cycle: two stamps 256 launches apart, timed by their events
    double ns_per = 1.0 / 2.8;
    {
      const sycl::event a = k::stamp(q, st + kMaxN);
      for (int i = 0; i < 256; ++i) k::stamp(q, st);
      const sycl::event b = k::stamp(q, st + kMaxN + 1);
      q.wait();
      uint64_t cw[2];
      q.memcpy(cw, st + kMaxN, 16).wait();
      const double ns = static_cast<double>(b.get_profiling_info<ip::command_end>() - a.get_profiling_info<ip::command_end>());
      if (ns > 0 && cw[1] > cw[0]) ns_per = ns / static_cast<double>(cw[1] - cw[0]);
    }
    // The counter rate as the mailbox bounds see it: spin 2.8e6 counts (1 ms at the assumed 2.8 GHz; 100 ms if the
    // counter were 100 times slower, still far below the 640 ms preempt timeout), timed by the kernel's event.
    {
      std::vector<double> ghz;
      for (int r = 0; r < 5; ++r) {
        sycl::event e = k::stamp_rate(q, st + kMaxN, 2800000ull);  // [start, end] of the spin
        e.wait();
        uint64_t se[2] = {0, 0};
        q.memcpy(se, st + kMaxN, 16).wait();
        const uint64_t seen = se[1] - se[0];
        const double ns = static_cast<double>(e.get_profiling_info<ip::command_end>() - e.get_profiling_info<ip::command_start>());
        if (ns > 0) ghz.push_back(static_cast<double>(seen) / ns);
      }
      std::printf("card %d: mailbox-bound counter %.3f GHz (spin of 2.8e6 counts, median of 5; bounds assume 2.8): a 2.8e9 bound = %.2f s\n", c, med(ghz),
                  med(ghz) > 0 ? 2.8 / med(ghz) : 0.0);
    }
    auto grid = [&](sycl::queue &qq) {
      return qq.parallel_for(sycl::nd_range<1>(kGroups * kItems, kItems), [=](sycl::nd_item<1> it) { buf[it.get_global_id(0)] += 1.f; });
    };
    auto stamps_us = [&](int n) {
      std::vector<uint64_t> h(static_cast<size_t>(n));
      q.memcpy(h.data(), st, static_cast<size_t>(n) * 8).wait();
      return static_cast<double>(h[static_cast<size_t>(n) - 1] - h[0]) * ns_per * 1e-3 / (n - 1);
    };
    for (int kind = 0; kind < 2; ++kind)
      for (int n : {16, 64, 256, kMaxN}) {
        sx::command_graph<sx::graph_state::modifiable> g(q.get_context(), q.get_device());
        g.begin_recording(q);
        for (int i = 0; i < n; ++i) {
          if (kind == 0) k::stamp(q, st + i);
          else grid(q);
        }
        g.end_recording();
        auto exec = g.finalize({sx::property::graph::enable_profiling{}});
        std::vector<double> span, wall, stamp_v, eager_v;
        for (int r = 0; r < iters + 3; ++r) {
          const auto t0 = std::chrono::steady_clock::now();
          sycl::event e = q.ext_oneapi_graph(exec);
          e.wait();
          const double w = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
          if (r < 3) continue;
          wall.push_back(w / n);
          span.push_back(static_cast<double>(e.get_profiling_info<ip::command_end>() - e.get_profiling_info<ip::command_start>()) * 1e-3 / n);
          if (kind == 0) stamp_v.push_back(stamps_us(n));
        }
        if (kind == 0)
          for (int r = 0; r < iters; ++r) {
            for (int i = 0; i < n; ++i) k::stamp(q, st + i);
            q.wait();
            eager_v.push_back(stamps_us(n));
          }
        std::printf("%4d  %-6s %4d  %12.2f  %14.2f  %14.2f  %12.2f\n", c, kind == 0 ? "stamp" : "grid", n, med(span), med(stamp_v), med(eager_v), med(wall));
        std::fflush(stdout);
      }
    std::printf("card %d: %.4f ns per rdtsc cycle (%.3f GHz)\n", c, ns_per, 1.0 / ns_per);
    fab.release(st);
    fab.release(buf);
  }
  return 0;
}
