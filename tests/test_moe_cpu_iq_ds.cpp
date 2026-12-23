// Xenithium · test moe-cpu-iq-ds (GPU): the decode MoE's CPU path for DeepSeek-V4.1-Flash's cold IQ experts.
// A copy of test_moe_cpu_iq.cpp (GLM) with the DeepSeek shape: hidden 5120, inter 2304 at TP2 (1,152 per card; a
// down row of 9 super-blocks, card c reads 5 from dn_first(c), h padded to 1,280), 384 experts, top-6, route
// sqrt_softplus_norm (scale 1.5, floor 1e-20, bias), clamp 10, no shared gate. Layers 0 (iq1_m) and 10 (iq2_xxs) of
// the GGUF (xen_test_gguf::ds_files() in the folder $XEN_DS_GGUF). One device (ZE_AFFINITY_MASK /
// ONEAPI_DEVICE_SELECTOR picks it) runs card 0's TP2 half as test-moe-iq-ds --bench-decode does (cards 1, inter 1152:
// card 0's TP2 blob is a 1-card blob of inter 1152), with the 384 real experts' card-0 blobs in VRAM, bf16 router of random
// weights, int8 shared expert of random weights (2,304 columns). A route bias of +100 on 6 experts per step picks
// them: 2 of the cold set (e % 4 == 0: table entry = IqExpertStore::handle(0, e), cold flag 2) and 4 hot ones, other
// experts each step. The pool (8 threads, card 0 of 2) reads the cold experts in place from the GGUF map (resolve).
// Gates, for each layer:
//  1. 1 and 4 rows, 10 steps each: the output with the pool is within 3e-3 (rel L2 per row) of the all-hot output; the
//     pool served each step; no timeout.
//  2. XEN_CPU_IQ_STEPS (default 10000) steps of 1 row: no timeout (the mailbox's timeouts word, the state word), the
//     pool served each step. Prints the call times, all hot against 2 cold, and the pool's busy, max and slow counts.
//  3. Stall: a pool that sleeps 20 ms per request against a 2 ms bound: the wait launch reports the timeout with no
//     fallback, the pool still completes the request, and the next normal step is within the bound of gate 1 again.
// XEN_CPU_IQ_LAYERS (default "0,10") picks the layers. No GGUF: prints [SKIP] and passes. Reads about 2 GB of the GGUF
// for each layer (page cache, read only): needs MemAvailable >= 30 GiB.
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <random>
#include <string>
#include <thread>
#include <vector>

#include <sycl/sycl.hpp>

#include "test_moe_cpu_iq_gguf.hpp"
#include "xenithium/kernels/moe/moe.hpp"
#include "xenithium/kernels/moe/moe_cpu.hpp"
#include "xenithium/kernels/moe/moe_iq.hpp"
#include "xenithium/kernels/pack.hpp"

namespace k = xenithium::kernels;
using bf16 = k::moe_bf16;

namespace {

int g_checks = 0, g_failures = 0;
#define CHECK(cond, ...)                                \
  do {                                                  \
    ++g_checks;                                         \
    if (!(cond)) {                                      \
      ++g_failures;                                     \
      std::printf("[FAIL] %s:%d: ", __FILE__, __LINE__); \
      std::printf(__VA_ARGS__);                         \
      std::printf("\n");                                \
    }                                                   \
  } while (0)

constexpr int H = 5120, I = 2304, Ih = I / 2, E = 384, SI = 2304, kTopk = 6, kCold = 2, kXRows = 32;
constexpr float kClamp = 10.f, kBound = 3e-3f;

k::IqType iq_of(uint32_t t) {
  switch (t) {
    case 16: return k::IqType::iq2_xxs;
    case 17: return k::IqType::iq2_xs;
    case 29: return k::IqType::iq1_m;
    default: return k::IqType::none;
  }
}

// A layer's expert tensors in the GGUF maps; the TP2 layout (cards 2).
struct Layer {
  k::IqBlobLayout l;
  const uint8_t *gate = nullptr, *up = nullptr, *down = nullptr;
  size_t gbytes = 0, dbytes = 0;
  k::IqExpertView view(int e, int c) const {
    const size_t rb = static_cast<size_t>(l.gu_row_bytes());
    k::IqExpertView v;
    v.gate = gate + e * gbytes + static_cast<size_t>(c) * Ih * rb;
    v.up = up + e * gbytes + static_cast<size_t>(c) * Ih * rb;
    v.dn_stride = static_cast<uint32_t>(I / 256 * k::iq_block_bytes(l.dn));  // the whole GGUF row: 9 blocks
    v.down = down + e * dbytes + static_cast<size_t>(l.dn_first(c)) * k::iq_block_bytes(l.dn);
    return v;
  }
  std::vector<uint8_t> card_blob(int e, int c) const {  // [gate rows][up rows][down rows]
    std::vector<uint8_t> b(l.stride, 0);
    const k::IqExpertView v = view(e, c);
    const size_t gb = static_cast<size_t>(Ih) * l.gu_row_bytes();
    std::memcpy(b.data() + l.gate, v.gate, gb);
    std::memcpy(b.data() + l.up, v.up, gb);
    for (int n = 0; n < H; ++n) std::memcpy(b.data() + l.down + static_cast<size_t>(n) * l.dn_row_bytes(), v.down + static_cast<size_t>(n) * v.dn_stride, l.dn_row_bytes());
    return b;
  }
};

k::IqExpertView resolve(void *ctx, uint64_t hd, int card) {
  if ((hd >> 63) == 0 || ((hd >> 32) & 0x7fffffffu) != 0 || (hd & 0xffffffffu) >= static_cast<uint64_t>(E)) {
    std::fprintf(stderr, "resolve: bad handle %llx\n", static_cast<unsigned long long>(hd));
    std::abort();
  }
  return static_cast<const Layer *>(ctx)->view(static_cast<int>(hd & 0xffffffffu), card);
}
uint64_t handle(int m, int e) { return 0x8000000000000000ull | (uint64_t(m) << 32) | uint32_t(e); }

double mem_available_gib() {
  FILE *f = std::fopen("/proc/meminfo", "r");
  char line[256];
  double kb = 0;
  while (f && std::fgets(line, sizeof line, f))
    if (std::sscanf(line, "MemAvailable: %lf kB", &kb) == 1) break;
  if (f) std::fclose(f);
  return kb / (1024.0 * 1024.0);
}

double pct(std::vector<double> v, double p) {
  if (v.empty()) return 0;
  std::sort(v.begin(), v.end());
  return v[std::min(v.size() - 1, static_cast<size_t>(p * v.size()))];
}

// Maps each shard once (read only, shared): the tensors of a layer can be in two shards.
struct Maps {
  std::vector<std::pair<std::string, std::pair<void *, size_t>>> m;
  const uint8_t *at(const xen_test_gguf::Tensor &t) {
    for (auto &p : m)
      if (p.first == t.file) return static_cast<const uint8_t *>(p.second.first) + t.offset;
    const int fd = ::open(t.file.c_str(), O_RDONLY);
    struct stat st;
    if (fd < 0 || fstat(fd, &st) != 0) throw std::runtime_error("cannot open " + t.file);
    void *map = mmap(nullptr, static_cast<size_t>(st.st_size), PROT_READ, MAP_SHARED, fd, 0);
    ::close(fd);
    if (map == MAP_FAILED) throw std::runtime_error("mmap failed");
    m.push_back({t.file, {map, static_cast<size_t>(st.st_size)}});
    return static_cast<const uint8_t *>(map) + t.offset;
  }
  ~Maps() {
    for (auto &p : m) munmap(p.second.first, p.second.second);
  }
};

int run(sycl::queue &q, const std::map<std::string, xen_test_gguf::Tensor> &ix, Maps &maps, const int kLayer) {
  // ---- the layer in the map, and the 384 card-0 blobs in VRAM
  const std::string b = "blk." + std::to_string(kLayer) + ".ffn_";
  const auto &tg = ix.at(b + "gate_exps.weight"), &tu = ix.at(b + "up_exps.weight"), &td = ix.at(b + "down_exps.weight");
  Layer L;
  L.l = k::iq_tp_layout(H, I, 2, iq_of(tg.type), iq_of(td.type));
  L.gate = maps.at(tg), L.up = maps.at(tu), L.down = maps.at(td);
  L.gbytes = tg.bytes / E, L.dbytes = td.bytes / E;
  if (L.l.gu != iq_of(tu.type) || L.l.gu == k::IqType::none || L.l.dn == k::IqType::none) throw std::runtime_error("layer " + std::to_string(kLayer) + ": an expert type this test does not know");
  if (L.l.dn_nb() != 5 || L.l.h_pad != 128) throw std::runtime_error("the TP2 layout has no 5-block card rows (dn_nb / h_pad)");

  k::MoeShape s;
  s.hidden = H, s.inter = Ih, s.experts = E, s.topk = kTopk, s.shared_inter = SI;
  s.cards = 1, s.card = 0, s.tp = true, s.iq = true, s.act_clamp = kClamp;
  s.route = k::MoeRouteMode::sqrt_softplus_norm, s.route_scale = 1.5f, s.route_floor = 1e-20f, s.shared_gate = false, s.route_bias = true;
  std::vector<void *> mem;
  auto dev = [&](size_t bytes) {
    void *p = sycl::malloc_device(std::max<size_t>(bytes, 64), q);
    if (!p) throw std::runtime_error("malloc_device failed");
    mem.push_back(p);
    return p;
  };
  auto up = [&](const void *src, size_t bytes) {
    void *p = dev(bytes);
    q.memcpy(p, src, bytes).wait();
    return p;
  };
  std::vector<void *> hmem;
  auto host = [&](size_t bytes) {
    void *p = sycl::malloc_host(std::max<size_t>(bytes, 4096), q);
    if (!p) throw std::runtime_error("malloc_host failed");
    std::memset(p, 0, std::max<size_t>(bytes, 4096));
    hmem.push_back(p);
    return p;
  };
  k::MoeWeights w;
  w.iq = k::iq_tp_layout(H, Ih, 1, L.l.gu, L.l.dn);
  if (L.l.gate != w.iq.gate || L.l.up != w.iq.up || L.l.down != w.iq.down || L.l.bytes != w.iq.bytes || L.l.dn_nb() != w.iq.dn_nb() ||
      L.l.h_pad != w.iq.h_pad) {
    std::printf("[FAIL] the TP2 half layout differs from the 1-card layout\n");
    return 1;
  }
  auto *vram = static_cast<uint8_t *>(dev(static_cast<size_t>(E) * L.l.stride));
  std::vector<const uint8_t *> hot(E), mixed(E);
  std::vector<uint8_t> coldf(std::max(E, 4096), 0);
  std::vector<int> cold_set, hot_set;
  const auto tr0 = std::chrono::steady_clock::now();
  for (int e = 0; e < E; ++e) {
    const auto blob = L.card_blob(e, 0);
    q.memcpy(vram + static_cast<size_t>(e) * L.l.stride, blob.data(), blob.size()).wait();
    hot[e] = vram + static_cast<size_t>(e) * L.l.stride;
    const bool cold = e % 4 == 0;
    mixed[e] = cold ? reinterpret_cast<const uint8_t *>(handle(0, e)) : hot[e];
    coldf[e] = cold ? 2 : 0;
    (cold ? cold_set : hot_set).push_back(e);
  }
  std::printf("layer %d (gu %d, dn %d): 384 card-0 blobs to VRAM in %.1f s; cold set %zu experts (e %% 4 == 0)\n", kLayer, static_cast<int>(L.l.gu),
              static_cast<int>(L.l.dn), std::chrono::duration<double>(std::chrono::steady_clock::now() - tr0).count(), cold_set.size());
  auto *tab_hot = static_cast<const uint8_t *const *>(up(hot.data(), E * sizeof(void *)));
  auto *tab_mixed = static_cast<const uint8_t *const *>(up(mixed.data(), E * sizeof(void *)));
  auto *cold_dev = static_cast<const uint8_t *>(up(coldf.data(), coldf.size()));

  std::mt19937 rng(1234);
  std::normal_distribution<float> nd(0.f, 0.02f);
  std::vector<uint16_t> rbits(static_cast<size_t>(E) * H);
  for (auto &v : rbits) {
    const bf16 bb(nd(rng));
    std::memcpy(&v, &bb, 2);
  }
  std::vector<uint16_t> rp(k::dense_packed_elems(E, H));
  k::pack_dense_bf16(rbits.data(), E, H, rp.data());
  w.router = k::DenseWeights{up(rp.data(), rp.size() * 2), nullptr, k::DenseKind::bf16, E, H};
  auto i8 = [&](int n, int kk) {
    std::uniform_int_distribution<int> uc(-127, 127);
    std::vector<int8_t> codes(static_cast<size_t>(n) * kk), packed(k::dense_packed_elems(n, kk));
    for (auto &v : codes) v = static_cast<int8_t>(uc(rng));
    k::pack_dense_i8(codes.data(), n, kk, packed.data());
    std::vector<float> sc(n, 0.0006f);
    return k::DenseWeights{up(packed.data(), packed.size()), static_cast<const float *>(up(sc.data(), sc.size() * 4)), k::DenseKind::i8, n, kk};
  };
  w.shared_gu = i8(2 * SI, H);
  w.shared_down = i8(H, SI);
  auto *bias_dev = static_cast<float *>(dev(E * 4));
  w.route_bias = bias_dev;
  k::MoeScratch sc;
  sc.logits = static_cast<float *>(dev(static_cast<size_t>(kXRows) * E * 4));
  sc.route = static_cast<k::MoeRoute *>(dev(sizeof(k::MoeRoute)));
  sc.h = static_cast<bf16 *>(dev(k::moe_h_elems(s) * 2));
  sc.partial = static_cast<float *>(dev(k::moe_partial_elems(s) * 4));
  bf16 *dx = static_cast<bf16 *>(dev(static_cast<size_t>(kXRows) * H * 2));
  bf16 *out = static_cast<bf16 *>(dev(static_cast<size_t>(kXRows) * H * 2));
  {
    std::normal_distribution<float> xd(0.f, 1.f);
    std::vector<bf16> xb(static_cast<size_t>(kXRows) * H);
    for (size_t i = 0; i < xb.size(); ++i) xb[i] = bf16(xd(rng) * (i % 509 == 3 ? 25.f : 1.f) * 0.08f);
    q.memcpy(dx, xb.data(), xb.size() * 2).wait();
  }

  // ---- the CPU link and the pool
  auto *mail = static_cast<k::MoeCpuMail *>(host(sizeof(k::MoeCpuMail)));
  auto *xh = static_cast<bf16 *>(host(static_cast<size_t>(k::kMoeRows) * H * 2));
  auto *yh = static_cast<float *>(host(static_cast<size_t>(k::kMoeCpuMax) * k::kMoeCpuRows * H * 4));
  auto *state = static_cast<uint32_t *>(dev(4096));
  k::moe_cpu_state_init(q, state).wait();
  k::MoeCpuLink link;
  link.mail = mail, link.x = xh, link.y = yh, link.state = state;
  link.min_rows = 1, link.min_cold = 1;  // every cold pick goes to the pool: no kernel can read a handle
  link.no_fallback = true;               // the same after a timeout
  const k::MoeCpuIsa isa = k::moe_cpu_detect("auto");
  const char *core_env = std::getenv("XEN_CPU_IQ_CORE");
  std::unique_ptr<k::MoeCpuPool> pool;
  auto start_pool = [&](int stall_us) {
    pool.reset();
    k::MoeCpuShape cs;
    cs.hidden = H, cs.span.len = Ih, cs.card = 0, cs.cards = 2;
    cs.iq = &L.l, cs.resolve = resolve, cs.resolve_ctx = &L, cs.act_clamp = kClamp;
    k::MoeCpuOptions o;
    o.isa = isa, o.threads = 8, o.first_core = core_env ? std::atoi(core_env) : -1, o.stall_us = stall_us;
    pool = std::make_unique<k::MoeCpuPool>(cs, o, mail, reinterpret_cast<const uint16_t *>(xh), yh);
  };
  start_pool(0);
  std::printf("pool: isa %s, 8 threads, %s\n", k::moe_cpu_isa_name(isa), core_env ? core_env : "unpinned");

  // ---- one step: bias picks 2 cold + 4 hot experts (by t), then moe_decode
  std::vector<float> bias(E);
  auto step = [&](int t, int rows, bool cpu, double *span_us, double *call_us) {
    std::fill(bias.begin(), bias.end(), 0.f);
    const size_t nc = cold_set.size(), nh = hot_set.size();
    bias[cold_set[(2 * static_cast<size_t>(t)) % nc]] = 100.f;
    bias[cold_set[(2 * static_cast<size_t>(t) + 1) % nc]] = 100.f;
    for (int j = 0; j < kTopk - kCold; ++j) bias[hot_set[((kTopk - kCold) * static_cast<size_t>(t) + j) % nh]] = 100.f;
    q.memcpy(bias_dev, bias.data(), E * 4);
    w.blobs = cpu ? tab_mixed : tab_hot;
    w.cold = cpu ? cold_dev : nullptr;
    const bf16 *xi = dx + static_cast<size_t>(t % (kXRows - rows + 1)) * H;
    const auto c0 = std::chrono::steady_clock::now();
    const k::MoeEvents ev = k::moe_decode(q, s, rows, xi, w, sc, nullptr, 0, out, 0, 0, cpu ? &link : nullptr);
    q.wait_and_throw();
    if (call_us) *call_us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - c0).count();
    if (span_us)
      *span_us = static_cast<double>(ev.combine.get_profiling_info<sycl::info::event_profiling::command_end>() -
                                     ev.router.get_profiling_info<sycl::info::event_profiling::command_start>()) * 1e-3;
  };
  auto read_out = [&](int rows) {
    std::vector<uint16_t> o(static_cast<size_t>(rows) * H);
    q.memcpy(o.data(), out, o.size() * 2).wait();
    return o;
  };
  auto f32 = [](uint16_t v) {
    const uint32_t u = static_cast<uint32_t>(v) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
  };
  auto worst_rel = [&](const std::vector<uint16_t> &a, const std::vector<uint16_t> &ref) {
    double worst = 0;
    for (size_t r0 = 0; r0 < ref.size(); r0 += H) {
      double num = 0, den = 0;
      for (int c = 0; c < H; ++c) {
        const double d = f32(a[r0 + c]) - f32(ref[r0 + c]);
        num += d * d, den += static_cast<double>(f32(ref[r0 + c])) * f32(ref[r0 + c]);
      }
      worst = std::max(worst, std::sqrt(num / std::max(den, 1e-30)));
    }
    return worst;
  };
  auto timeouts = [&]() {
    uint32_t st3[4];
    q.memcpy(st3, state, sizeof st3).wait();
    return std::make_pair(__atomic_load_n(&mail->timeouts, __ATOMIC_ACQUIRE), st3[2]);
  };
  auto wait_pool = [&](uint64_t n) {  // served is counted just after done
    for (int i = 0; i < 2000 && pool->served() < n; ++i) std::this_thread::sleep_for(std::chrono::milliseconds(1));
  };

  // ---- gate 1: pool output vs all hot
  for (int rows : {1, 4}) {
    double worst = 0;
    const uint64_t s0 = pool->served();
    for (int t = 0; t < 10; ++t) {
      step(t, rows, false, nullptr, nullptr);
      const auto ref = read_out(rows);
      step(t, rows, true, nullptr, nullptr);
      worst = std::max(worst, worst_rel(read_out(rows), ref));
    }
    wait_pool(s0 + 10);
    const auto to = timeouts();
    std::printf("layer %d gate 1, rows %d: worst rel L2 per row (pool vs all hot) %.2e; pool served %llu of 10\n", kLayer, rows, worst,
                static_cast<unsigned long long>(pool->served() - s0));
    CHECK(worst <= kBound, "rows %d: pool vs all hot %.2e > %.0e", rows, worst, kBound);
    CHECK(pool->served() - s0 == 10, "rows %d: pool served %llu of 10 requests", rows, static_cast<unsigned long long>(pool->served() - s0));
    CHECK(to.first == 0 && to.second == 0, "rows %d: timeouts (mailbox %u, state %u)", rows, to.first, to.second);
  }

  // ---- gate 2: many steps of 1 row, timing
  const int steps = std::getenv("XEN_CPU_IQ_STEPS") ? std::atoi(std::getenv("XEN_CPU_IQ_STEPS")) : 10000;
  {
    std::vector<double> span_hot, call_hot, span_cpu, call_cpu;
    double sp, cl;
    for (int t = 0; t < std::min(steps, 1000) + 20; ++t) {
      step(t, 1, false, &sp, &cl);
      if (t >= 20) span_hot.push_back(sp), call_hot.push_back(cl);
    }
    start_pool(0);  // fresh counters
    for (int t = 0; t < steps; ++t) {
      step(t, 1, true, &sp, &cl);
      span_cpu.push_back(sp), call_cpu.push_back(cl);
    }
    wait_pool(static_cast<uint64_t>(steps));
    const auto to = timeouts();
    std::printf("layer %d gate 2, 1 row: all hot  span p50 %.1f us p99 %.1f max %.1f; call p50 %.1f us p99 %.1f (%zu steps)\n", kLayer, pct(span_hot, 0.5),
                pct(span_hot, 0.99), pct(span_hot, 1.0), pct(call_hot, 0.5), pct(call_hot, 0.99), span_hot.size());
    std::printf("layer %d gate 2, 1 row: 2 cold   span p50 %.1f us p99 %.1f max %.1f; call p50 %.1f us p99 %.1f (%d steps)\n", kLayer, pct(span_cpu, 0.5),
                pct(span_cpu, 0.99), pct(span_cpu, 1.0), pct(call_cpu, 0.5), pct(call_cpu, 0.99), steps);
    std::printf("pool: served %llu, experts %llu, busy %.0f us/request, max %.0f us, slow (> %d us) %llu; timeouts: mailbox %u, state %u\n",
                static_cast<unsigned long long>(pool->served()), static_cast<unsigned long long>(pool->experts()),
                pool->busy_us() / std::max<uint64_t>(1, pool->served()), pool->max_us(), k::kMoeCpuSlowUs,
                static_cast<unsigned long long>(pool->slow()), to.first, to.second);
    CHECK(to.first == 0 && to.second == 0, "%d steps: timeouts (mailbox %u, state %u)", steps, to.first, to.second);
    CHECK(pool->served() == static_cast<uint64_t>(steps), "%d steps: pool served %llu", steps, static_cast<unsigned long long>(pool->served()));
  }

  // ---- gate 3: a stalled pool against a short bound (the wait launch must time out, the pool must still finish)
  {
    start_pool(20000);
    link.wait_cycles = 2800000ull * 2;
    step(0, 1, true, nullptr, nullptr);
    const auto to = timeouts();
    const uint32_t req = __atomic_load_n(&mail->req, __ATOMIC_ACQUIRE);
    for (int i = 0; i < 2000 && __atomic_load_n(&mail->done, __ATOMIC_ACQUIRE) != req; ++i) std::this_thread::sleep_for(std::chrono::milliseconds(1));
    wait_pool(1);
    std::printf("layer %d gate 3, stall 20 ms vs bound 2 ms: timeouts mailbox %u, state %u; pool served %llu, slow %llu, done %s\n", kLayer, to.first, to.second,
                static_cast<unsigned long long>(pool->served()), static_cast<unsigned long long>(pool->slow()),
                __atomic_load_n(&mail->done, __ATOMIC_ACQUIRE) == req ? "= req" : "!= req");
    CHECK(to.first != 0, "stall: the wait launch did not report the timeout");
    CHECK(pool->served() == 1 && pool->slow() == 1 && __atomic_load_n(&mail->done, __ATOMIC_ACQUIRE) == req,
          "stall: the pool did not complete the request (served %llu, slow %llu)", static_cast<unsigned long long>(pool->served()),
          static_cast<unsigned long long>(pool->slow()));
    // back to normal: clear the words, normal pool and bound; the next step matches all hot again
    __atomic_store_n(&mail->timeouts, 0u, __ATOMIC_RELEASE);
    k::moe_cpu_state_init(q, state).wait();
    link.wait_cycles = 2800000ull * 500;
    start_pool(0);
    step(5, 1, false, nullptr, nullptr);
    const auto ref = read_out(1);
    step(5, 1, true, nullptr, nullptr);
    const double rel = worst_rel(read_out(1), ref);
    const auto to2 = timeouts();
    CHECK(rel <= kBound && to2.first == 0 && to2.second == 0, "after the stall: rel %.2e, timeouts %u / %u", rel, to2.first, to2.second);
  }

  pool.reset();
  for (void *p : mem) sycl::free(p, q);
  for (void *p : hmem) sycl::free(p, q);
  return 0;
}

}  // namespace

int main() {
  const std::vector<std::string> files = xen_test_gguf::ds_files();
  struct stat st;
  if (stat(files[0].c_str(), &st) != 0) {
    std::printf("[SKIP] no GGUF at %s (set XEN_DS_GGUF to the DeepSeek-V4.1-Flash GGUF folder)\n", files[0].c_str());
    return 0;
  }
  const double avail = mem_available_gib();
  if (avail < 30) {
    std::printf("[FAIL] MemAvailable %.1f GiB < 30: not run (the test reads about 2 GB of the GGUF for each layer)\n", avail);
    return 1;
  }
  std::vector<int> layers;
  {
    const char *le = std::getenv("XEN_CPU_IQ_LAYERS");
    std::string ls = le && *le ? le : "0,10";
    for (size_t p = 0; p < ls.size();) {
      const size_t c = ls.find(',', p);
      layers.push_back(std::atoi(ls.substr(p, c - p).c_str()));
      p = c == std::string::npos ? ls.size() : c + 1;
    }
  }
  sycl::queue q{sycl::gpu_selector_v, sycl::property_list{sycl::property::queue::in_order(), sycl::property::queue::enable_profiling()}};
  std::printf("device: %s\n", q.get_device().get_info<sycl::info::device::name>().c_str());
  try {
    const auto ix = xen_test_gguf::read_files(files);
    Maps maps;
    for (int layer : layers) run(q, ix, maps, layer);
  } catch (const std::exception &e) {
    std::printf("[FAIL] exception: %s\n", e.what());
    return 1;
  }
  std::printf("%s: %d checks, %d failures\n", g_failures ? "FAIL" : "PASS", g_checks, g_failures);
  return g_failures ? 1 : 0;
}
