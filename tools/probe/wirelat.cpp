// xenithium-probe wirelat: the cost of one TP2 pair exchange (pair_reduce, card 0 <-> card 1) by mailbox placement,
// rows, wire format and width. Each row chains kChain calls on both cards (interleaved submits, so the host skew is
// paid once) and reports the steady GPU time per call on each card (calls 16 .. kChain) and one call's kernel time.
// "none" is the same launch with no peer (launch gap + rounding): a call's exchange cost is its time minus none's.
// (none has no peer: its value is 1.00/2.00.)
// Every call sums 1.0 (card 0) and 2.0 (card 1): value must be 3.0 on both cards, err 0.
// "vram" (inboxes in each card's own VRAM, written by the peer over PCIe P2P) runs only with XEN_WIRELAT_VRAM=1:
// a card without a P2P path to its peer can fault there. "mixed" (card 0's inbox in host, card 1's in card 1's VRAM,
// written by card 0 over P2P: card 1 polls locally) runs only with XEN_WIRELAT_P2P=1 and the driver's yes for 0 -> 1.
//
// Safety (a killed probe with a kernel still polling its mailbox reset card B's GT, 2026-11-30): every mailbox wait
// is short (XEN_WIRELAT_WAIT_CYCLES, default 2.8e7 rdtsc cycles), each placement starts with a 4-call dry run, the
// probe stops at its first mailbox error (lead, 02:45: no retry), and SIGTERM / SIGINT stop the probe after the calls in flight drain.
// Each stage prints a line on stderr, so a hang shows where it is.
#include <algorithm>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "probe.hpp"
#include "xenithium/kernels/comm/wire.hpp"
#include "xenithium/rt/fabric.hpp"

namespace {
namespace k = xenithium::kernels;
namespace l0 = xenithium::l0;
using bf16 = sycl::ext::oneapi::bfloat16;

volatile std::sig_atomic_t g_stop = 0;
void on_stop(int) { g_stop = 1; }

double med(std::vector<double> v) {
  if (v.empty()) return 0;
  std::sort(v.begin(), v.end());
  return v[v.size() / 2];
}
}  // namespace

int cmd_wirelat(int iters) {
  std::setvbuf(stdout, nullptr, _IOLBF, 0);
  std::signal(SIGTERM, on_stop);
  std::signal(SIGINT, on_stop);
  const char *wc = std::getenv("XEN_WIRELAT_WAIT_CYCLES");
  const uint64_t wait_cycles = wc ? std::strtoull(wc, nullptr, 10) : 28000000ull;
  const auto loader = l0::Loader::open();
  xenithium::Fabric fab(loader, {0, 1});
  constexpr int kN = 5120, kRowsMax = 32, kChain = 96;
  std::fprintf(stderr, "wirelat: fabric up; buffers\n");
  float *part[2];
  bf16 *out[2];
  uint32_t *err[2];
  for (int c = 0; c < 2; ++c) {
    part[c] = static_cast<float *>(fab.alloc(c, static_cast<size_t>(kRowsMax) * kN * 4));
    out[c] = static_cast<bf16 *>(fab.alloc(c, static_cast<size_t>(kRowsMax) * kN * 2));
    err[c] = static_cast<uint32_t *>(fab.alloc(c, 4096));
    std::vector<float> ones(static_cast<size_t>(kRowsMax) * kN, static_cast<float>(c + 1));
    fab.compute(c).memcpy(part[c], ones.data(), ones.size() * 4).wait();
    fab.compute(c).memset(err[c], 0, 4).wait();
  }
  auto read_err = [&](uint32_t e[2]) {
    for (int c = 0; c < 2; ++c) fab.compute(c).memcpy(&e[c], err[c], 4).wait();
    for (int c = 0; c < 2; ++c) fab.compute(c).memset(err[c], 0, 4).wait();
    return e[0] | e[1];
  };
  const size_t bytes = k::pair_wire_words(kN) * 4;
  struct Place {
    const char *name;
    int kind;  // 0 none, 1 host, 2 host uncached, 3 host write-combined, 4 own VRAM, 5 mixed
  };
  std::vector<Place> places = {{"none", 0}, {"host", 1}, {"hostuc", 2}, {"hostwc", 3}};
  if (const char *v = std::getenv("XEN_WIRELAT_VRAM"); v && v[0] == '1') places.push_back({"vram", 4});
  std::printf("wirelat: driver peer access 0 -> 1 %s, 1 -> 0 %s; mailbox wait bound %llu rdtsc cycles\n", fab.can_access(0, 1) ? "yes" : "no",
              fab.can_access(1, 0) ? "yes" : "no", static_cast<unsigned long long>(wait_cycles));
  if (const char *v = std::getenv("XEN_WIRELAT_P2P"); v && v[0] == '1' && fab.can_access(0, 1)) places.push_back({"mixed", 5});
  std::printf("wirelat: %d calls chained per run, %d runs per row; us per call = steady GPU time per call on each card\n", kChain, iters);
  std::printf("place   rows wire     n  c0 us/call  c1 us/call  c0 kern  c1 kern  err  value\n");
  bool failed = false;
  for (const auto &pl : places) {
    if (g_stop || failed) break;
    std::fprintf(stderr, "wirelat: place %s\n", pl.name);
    uint32_t *box[2] = {nullptr, nullptr};
    for (int c = 0; pl.kind && c < 2; ++c) {
      box[c] = static_cast<uint32_t *>(pl.kind == 4 || (pl.kind == 5 && c == 1) ? fab.alloc(c, bytes)
                                                    : fab.alloc_host(bytes, pl.kind == 1 || pl.kind == 5 ? l0::MemKind::Host
                                                                            : pl.kind == 2 ? l0::MemKind::HostUncached
                                                                                           : l0::MemKind::HostWC));
      k::pair_wire_init(fab.compute(c), kN, box[c]).wait();
    }
    k::PairWire w[2];
    for (int c = 0; c < 2; ++c) {
      w[c].inbox = box[c];
      w[c].peer_inbox = box[1 - c];
      w[c].error = err[c];
      w[c].wait_cycles = wait_cycles;
    }
    // Runs `calls` chained calls on both cards; ev gets each call's event when given.
    auto chain = [&](int rows, int n, int calls, std::vector<sycl::event> *ev) {
      for (int i = 0; i < calls; ++i)
        for (int c = 0; c < 2; ++c) {
          const sycl::event e = k::pair_reduce(fab.compute(c), rows, n, part[c], pl.kind ? &w[c] : nullptr, i & 1, out[c]);
          if (ev) ev[c].push_back(e);
        }
      for (int c = 0; c < 2; ++c) fab.compute(c).wait_and_throw();
    };
    uint32_t e[2];
    bool broken = false;
    chain(1, 64, 4, nullptr);
    if (read_err(e)) {
      std::printf("%-7s dry run (4 calls, 1 row, n 64): mailbox error %u/%u; probe stopped\n", pl.name, e[0], e[1]);
      failed = true;
    } else {
      for (int rows : {1, 2, 4, 8, 16, 32})
        for (int wf = 0; wf < (pl.kind ? 3 : 1); ++wf)
          for (int n : {64, 2560, kN}) {
            if (broken || g_stop) continue;
            for (int c = 0; c < 2; ++c) {
              w[c].bf16 = wf == 1;
              w[c].i8 = wf == 2;
            }
            std::vector<double> per[2], kern[2];
            for (int rep = 0; rep < iters + 2 && !broken && !g_stop; ++rep) {
              std::vector<sycl::event> ev[2];
              chain(rows, n, kChain, ev);
              if (rep == 0 && read_err(e)) broken = true;  // a broken row costs one run, not iters + 2
              if (rep < 2) continue;
              namespace ip = sycl::info::event_profiling;
              for (int c = 0; c < 2; ++c) {
                const auto a = ev[c][15].get_profiling_info<ip::command_end>(), b = ev[c].back().get_profiling_info<ip::command_end>();
                per[c].push_back(static_cast<double>(b - a) * 1e-3 / (kChain - 16));
                kern[c].push_back(static_cast<double>(ev[c][50].get_profiling_info<ip::command_end>() - ev[c][50].get_profiling_info<ip::command_start>()) *
                                  1e-3);
              }
            }
            if (!broken && read_err(e)) broken = true;
            bf16 v[2];
            for (int c = 0; c < 2; ++c) fab.compute(c).memcpy(&v[c], out[c] + static_cast<size_t>(rows - 1) * n + n - 1, 2).wait();
            std::printf("%-7s %4d %-5s %5d %11.2f %11.2f %8.2f %8.2f  %u/%u  %.2f/%.2f%s\n", pl.name, rows, wf == 2 ? "int8" : wf == 1 ? "bf16" : "fp32", n,
                        med(per[0]), med(per[1]), med(kern[0]), med(kern[1]), e[0], e[1], static_cast<float>(v[0]), static_cast<float>(v[1]),
                        broken ? "  (mailbox error: probe stopped)" : "");
          }
    }
    for (int c = 0; c < 2; ++c)
      if (box[c]) fab.release(box[c]);
    failed = failed || broken;
  }
  if (g_stop) std::printf("wirelat: stopped by a signal after the calls in flight drained\n");
  if (failed) std::printf("wirelat: FAIL mailbox error\n");
  return g_stop || failed ? 1 : 0;
}
