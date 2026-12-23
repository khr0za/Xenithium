// bench_moe_cpu_iq: the CPU cold path's speed on GGUF IQ experts of GLM-5.3-Flash or DeepSeek-V4.1-Flash
// (--model ds: inner 2,304, a card reads 5 super-blocks of each down row). No GPU. Not a ctest.
// Maps the GGUF shards read-only and shared. Takes every k-th expert of the MoE layers so that the set holds --set-gb of
// expert bytes spread over the whole map, reads the set into the page cache (MADV_POPULATE_READ, timed apart), then runs
// --requests requests: each = --experts random experts of the set, --rows rows. --pools pools (pool c = card c's part)
// of --threads threads each serve every request at the same time, as the two cards' pools do.
// GB/s = expert bytes the pools read (all pools' parts) / wall time from the post to the last pool's done.
// Usage: xenithium-bench-moe-cpu-iq [--pools 2] [--threads 8] [--cores 0,8 | -1] [--set-gb 22] [--requests 2000]
//                                   [--experts 4] [--rows 1] [--isa auto|avx512|avx2|none] [--dir GGUF_DIR] [--synthetic SLOTS]
//                                   [--model glm|ds] [--type iq1_m|iq2_xxs|iq2_xs|...: only layers whose gate, up and down have it]
// --synthetic N: no GGUF; N MoE slots of random IQ2_XXS / IQ3_XXS experts in RAM (2.16 GB each; computers without the GGUF).
// The CPU pool's env settings (moe_cpu.cpp) apply; with a core pin list, --threads and --cores are ignored.
#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <random>
#include <string>
#include <vector>

#include "test_moe_cpu_iq_gguf.hpp"
#include "xenithium/kernels/moe/moe_cpu.hpp"
#include "xenithium/kernels/moe/moe_iq.hpp"

namespace k = xenithium::kernels;

namespace {

constexpr int kMaxSlots = 128;
int H = 4096, I = 2048, E = 288;  // GLM; --model ds: 5120, 2304, 384

k::IqType iq_of(uint32_t t) {
  switch (t) {
    case 14: return k::IqType::q6_k;
    case 16: return k::IqType::iq2_xxs;
    case 17: return k::IqType::iq2_xs;
    case 18: return k::IqType::iq3_xxs;
    case 21: return k::IqType::iq3_s;
    case 22: return k::IqType::iq2_s;
    case 23: return k::IqType::iq4_xs;
    case 29: return k::IqType::iq1_m;
    default: return k::IqType::none;
  }
}
k::IqType iq_named(const std::string &n) {
  if (n == "iq1_m") return k::IqType::iq1_m;
  if (n == "iq2_xxs") return k::IqType::iq2_xxs;
  if (n == "iq2_xs") return k::IqType::iq2_xs;
  if (n == "iq2_s") return k::IqType::iq2_s;
  if (n == "iq3_xxs") return k::IqType::iq3_xxs;
  if (n == "iq4_xs") return k::IqType::iq4_xs;
  return k::IqType::none;
}

struct Slot {  // one MoE layer: its layout and its three tensors in the maps
  int layer = -1;
  k::IqBlobLayout l;
  const uint8_t *gate = nullptr, *up = nullptr, *down = nullptr;
  size_t gbytes = 0, dbytes = 0;  // one expert in the gate (= up) tensor, in the down tensor
};

struct Store {
  int cards = 2;
  std::vector<Slot> slots;  // [m]
  k::IqExpertView view(int m, int e, int c) const {
    const Slot &s = slots[m];
    const size_t rb = static_cast<size_t>(s.l.gu_row_bytes()), ic = static_cast<size_t>(s.l.inter_c());
    k::IqExpertView v;
    v.gate = s.gate + e * s.gbytes + c * ic * rb;
    v.up = s.up + e * s.gbytes + c * ic * rb;
    v.down = s.down + e * s.dbytes + static_cast<size_t>(s.l.dn_first(c)) * k::iq_block_bytes(s.l.dn);
    v.dn_stride = static_cast<uint32_t>(s.l.inter / 256 * k::iq_block_bytes(s.l.dn));
    return v;
  }
  size_t part_bytes(int m) const {  // the bytes one card's part reads
    const k::IqBlobLayout &l = slots[m].l;
    return 2 * static_cast<size_t>(l.inter_c()) * l.gu_row_bytes() + static_cast<size_t>(H) * l.dn_row_bytes();
  }
};

k::IqExpertView resolve(void *ctx, uint64_t hd, int card) {
  return static_cast<const Store *>(ctx)->view(static_cast<int>((hd >> 32) & 0x7fffffffu), static_cast<int>(hd & 0xffffffffu), card);
}

double mem_available_gib() {
  FILE *f = std::fopen("/proc/meminfo", "r");
  char line[256];
  double kb = 0;
  while (f && std::fgets(line, sizeof line, f))
    if (std::sscanf(line, "MemAvailable: %lf kB", &kb) == 1) break;
  if (f) std::fclose(f);
  return kb / (1024.0 * 1024.0);
}

uint16_t f2bf(float f) {
  uint32_t u;
  std::memcpy(&u, &f, 4);
  return static_cast<uint16_t>((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

inline uint32_t vload(const uint32_t *p) { return __atomic_load_n(p, __ATOMIC_ACQUIRE); }
inline void vstore(uint32_t *p, uint32_t v) { __atomic_store_n(p, v, __ATOMIC_RELEASE); }

}  // namespace

int main(int argc, char **argv) {
  int pools = 2, threads = 8, requests = 2000, nexp = 4, rows = 1, synth = 0, thp = 0;
  double set_gb = 22;
  std::string cores = "0,8", isa_s = "auto", dir, model = "glm", type_s;
  for (int i = 1; i + 1 < argc; i += 2) {
    const std::string a = argv[i], v = argv[i + 1];
    if (a == "--pools") pools = std::atoi(v.c_str());
    else if (a == "--threads") threads = std::atoi(v.c_str());
    else if (a == "--cores") cores = v;
    else if (a == "--set-gb") set_gb = std::atof(v.c_str());
    else if (a == "--requests") requests = std::atoi(v.c_str());
    else if (a == "--experts") nexp = std::atoi(v.c_str());
    else if (a == "--rows") rows = std::atoi(v.c_str());
    else if (a == "--isa") isa_s = v;
    else if (a == "--dir") dir = v;
    else if (a == "--synthetic") synth = std::atoi(v.c_str());
    else if (a == "--model") model = v;
    else if (a == "--type") type_s = v;
    else if (a == "--thp") thp = std::atoi(v.c_str());
    else {
      std::fprintf(stderr, "unknown argument %s\n", a.c_str());
      return 2;
    }
  }
  if (pools < 1 || pools > 2 || threads < 1 || pools * threads > 24 || nexp < 1 || nexp > k::kMoeCpuMax || rows < 1 || rows > 32) {
    std::fprintf(stderr, "bad arguments (pools 1-2, pools x threads <= 24, rows 1-32)\n");
    return 2;
  }
  const double avail = mem_available_gib();
  if (synth > 0 && avail < 8 + 2.2 * synth) {
    std::fprintf(stderr, "MemAvailable %.1f GiB < 8 + 2.2 x %d slots: not run\n", avail, synth);
    return 3;
  }
  if (synth == 0 && set_gb > 2 && avail < 30 + set_gb) {
    std::fprintf(stderr, "MemAvailable %.1f GiB < 30 + set %.1f GB: not run\n", avail, set_gb);
    return 3;
  }
  const k::MoeCpuIsa isa = k::moe_cpu_detect(isa_s);
  const bool ds = model == "ds";
  if (ds) H = 5120, I = 2304, E = 384;
  if (dir.empty()) dir = ds ? xen_test_gguf::kDsDir : xen_test_gguf::kGlmDir;
  const k::IqType only = type_s.empty() ? k::IqType::none : iq_named(type_s);
  if (!type_s.empty() && only == k::IqType::none) {
    std::fprintf(stderr, "unknown --type %s\n", type_s.c_str());
    return 2;
  }

  // the maps and the MoE slots
  std::vector<std::pair<void *, size_t>> fake;  // --synthetic: the slots' tensors (anonymous maps; --thp 1: MADV_HUGEPAGE)
  const auto ix = synth > 0 ? decltype(xen_test_gguf::read_index(dir)){} : ds ? xen_test_gguf::read_files(xen_test_gguf::ds_files(dir)) : xen_test_gguf::read_index(dir);
  std::map<std::string, const uint8_t *> maps;
  auto map_of = [&](const std::string &file) {
    auto it = maps.find(file);
    if (it != maps.end()) return it->second;
    const int fd = ::open(file.c_str(), O_RDONLY);
    struct stat st;
    if (fd < 0 || fstat(fd, &st) != 0) {
      std::fprintf(stderr, "cannot open %s\n", file.c_str());
      std::exit(1);
    }
    void *p = mmap(nullptr, static_cast<size_t>(st.st_size), PROT_READ, MAP_SHARED, fd, 0);
    ::close(fd);
    if (p == MAP_FAILED) {
      std::fprintf(stderr, "mmap %s failed\n", file.c_str());
      std::exit(1);
    }
    madvise(p, static_cast<size_t>(st.st_size), MADV_RANDOM);
    return maps[file] = static_cast<const uint8_t *>(p);
  };
  Store store;
  store.cards = 2;
  for (int L = 0; L < kMaxSlots; ++L) {
    const std::string b = "blk." + std::to_string(L) + ".ffn_";
    if (!ix.count(b + "gate_exps.weight")) continue;
    const auto &tg = ix.at(b + "gate_exps.weight"), &tu = ix.at(b + "up_exps.weight"), &td = ix.at(b + "down_exps.weight");
    if (iq_of(tg.type) == k::IqType::none || iq_of(td.type) == k::IqType::none) continue;  // layer 45 (MTP): Q2_K / Q3_K
    if (only != k::IqType::none && (iq_of(tg.type) != only || iq_of(td.type) != only)) continue;
    Slot s;
    s.layer = L;
    s.l = k::iq_tp_layout(H, I, store.cards, iq_of(tg.type), iq_of(td.type));
    s.gate = map_of(tg.file) + tg.offset;
    s.up = map_of(tu.file) + tu.offset;
    s.down = map_of(td.file) + td.offset;
    s.gbytes = tg.bytes / E;
    s.dbytes = td.bytes / E;
    store.slots.push_back(s);
  }
  for (int m = 0; m < synth; ++m) {  // random codes, d = 2^-10 in every super-block (any code byte is a valid grid index)
    Slot s;
    s.layer = m;
    s.l = k::iq_tp_layout(H, I, store.cards, k::IqType::iq2_xxs, k::IqType::iq3_xxs);
    s.gbytes = static_cast<size_t>(I) * (H / 256) * k::iq_block_bytes(k::IqType::iq2_xxs);
    s.dbytes = static_cast<size_t>(H) * (I / 256) * k::iq_block_bytes(k::IqType::iq3_xxs);
    uint64_t z = 0x9e3779b97f4a7c15ull * static_cast<uint64_t>(m + 1);
    auto make = [&](size_t bytes, int bb) {
      void *mp = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
      if (mp == MAP_FAILED) {
        std::fprintf(stderr, "mmap failed\n");
        std::exit(1);
      }
      if (thp) madvise(mp, bytes, MADV_HUGEPAGE);
      fake.emplace_back(mp, bytes);
      uint8_t *p = static_cast<uint8_t *>(mp);
      for (size_t i = 0; i + 8 <= bytes; i += 8) {
        z ^= z << 13, z ^= z >> 7, z ^= z << 17;
        std::memcpy(p + i, &z, 8);
      }
      for (size_t i = 0; i + static_cast<size_t>(bb) <= bytes; i += static_cast<size_t>(bb)) p[i] = 0x00, p[i + 1] = 0x14;
      return static_cast<const uint8_t *>(p);
    };
    s.gate = make(s.gbytes * E, k::iq_block_bytes(k::IqType::iq2_xxs));
    s.up = make(s.gbytes * E, k::iq_block_bytes(k::IqType::iq2_xxs));
    s.down = make(s.dbytes * E, k::iq_block_bytes(k::IqType::iq3_xxs));
    store.slots.push_back(s);
  }
  const int nslots = static_cast<int>(store.slots.size());
  std::vector<k::IqBlobLayout> lays;
  size_t all_bytes = 0;
  for (int m = 0; m < nslots; ++m) {
    lays.push_back(store.slots[m].l);
    all_bytes += store.cards * store.part_bytes(m) * E;
  }

  // the set: every step-th expert over all slots (global index m x E + e)
  struct Ref {
    int m, e;
  };
  std::vector<Ref> set;
  const int total = nslots * E;
  const int step = std::max(1, static_cast<int>(std::ceil(static_cast<double>(all_bytes) / (set_gb * 1e9))));  // the set is at most --set-gb
  size_t set_bytes = 0;
  for (int g = 0; g < total; g += step) {
    set.push_back({g / E, g % E});
    set_bytes += store.cards * store.part_bytes(g / E);
  }
  std::printf("GGUF %s: %d MoE slots (layers %d-%d), experts %.1f GB; set: every %d-th expert, %zu experts, %.2f GB\n", dir.c_str(), nslots,
              store.slots.front().layer, store.slots.back().layer, all_bytes / 1e9, step, set.size(), set_bytes / 1e9);
  std::printf("isa %s, pools %d x %d threads, cores %s, %d experts x %d rows per request, MemAvailable %.1f GiB\n", k::moe_cpu_isa_name(isa), pools,
              threads, cores.c_str(), nexp, rows, avail);

  // the set into the page cache (whole pages of each card part's ranges)
  const auto tp0 = std::chrono::steady_clock::now();
  const size_t pg = static_cast<size_t>(sysconf(_SC_PAGESIZE));
  auto populate = [&](const uint8_t *p, size_t n) {
    const uintptr_t a = reinterpret_cast<uintptr_t>(p) / pg * pg, z = (reinterpret_cast<uintptr_t>(p) + n + pg - 1) / pg * pg;
    if (madvise(reinterpret_cast<void *>(a), z - a, MADV_POPULATE_READ) != 0) {
      volatile uint8_t s = 0;
      for (uintptr_t q = a; q < z; q += pg) s ^= *reinterpret_cast<const uint8_t *>(q);
    }
  };
  for (const Ref &r : set) {
    const Slot &s = store.slots[r.m];
    populate(s.gate + r.e * s.gbytes, s.gbytes);
    populate(s.up + r.e * s.gbytes, s.gbytes);
    populate(s.down + r.e * s.dbytes, s.dbytes);
  }
  std::printf("populate: %.2f s\n", std::chrono::duration<double>(std::chrono::steady_clock::now() - tp0).count());

  // x, y, the mailboxes and the pools
  std::vector<uint16_t> x(static_cast<size_t>(32) * H, 0);
  std::mt19937 rng(1);
  std::normal_distribution<float> nd(0.f, 0.08f);
  for (int i = 0; i < rows * H; ++i) x[i] = f2bf(nd(rng));
  std::vector<int> first(2, -1);
  if (cores != "-1") std::sscanf(cores.c_str(), "%d,%d", &first[0], &first[1]);
  std::vector<std::vector<float>> y(pools);
  std::vector<k::MoeCpuMail *> mail(pools);
  std::vector<std::unique_ptr<k::MoeCpuPool>> pool(pools);
  const size_t mail_bytes = (sizeof(k::MoeCpuMail) + 4095) & ~size_t(4095);
  for (int c = 0; c < pools; ++c) {
    y[c].assign(static_cast<size_t>(k::kMoeCpuMax) * 32 * H, 0.f);
    mail[c] = static_cast<k::MoeCpuMail *>(std::aligned_alloc(4096, mail_bytes));
    std::memset(mail[c], 0, mail_bytes);
    k::MoeCpuShape s;
    s.hidden = H, s.span.len = I / store.cards, s.card = c, s.cards = store.cards;
    s.iq = lays.data(), s.resolve = resolve, s.resolve_ctx = &store, s.act_clamp = 10.f;
    k::MoeCpuOptions o;
    o.isa = isa, o.threads = threads, o.first_core = first[c];
    pool[c] = std::make_unique<k::MoeCpuPool>(s, o, mail[c], x.data(), y[c].data());
  }

  // the requests
  const uint32_t mask = rows == 32 ? ~0u : (1u << rows) - 1u;
  std::uniform_int_distribution<size_t> pick(0, set.size() - 1);
  std::vector<double> us;
  us.reserve(requests);
  double bytes_sum = 0, t_sum = 0;
  const int warm = std::min(50, requests / 10);
  for (int q = 0; q < requests + warm; ++q) {
    size_t req_bytes = 0;
    for (int c = 0; c < pools; ++c) mail[c]->n = nexp, mail[c]->rows = rows;
    for (int i = 0; i < nexp; ++i) {
      const Ref r = set[pick(rng)];
      const uint64_t hd = 0x8000000000000000ull | (uint64_t(r.m) << 32) | uint32_t(r.e);
      for (int c = 0; c < pools; ++c) mail[c]->mask[i] = mask, mail[c]->blob[i] = hd;
      req_bytes += pools * store.part_bytes(r.m);
    }
    const auto t0 = std::chrono::steady_clock::now();
    std::vector<uint32_t> want(pools);
    for (int c = 0; c < pools; ++c) {
      want[c] = vload(&mail[c]->req) + 1;
      vstore(&mail[c]->req, want[c]);
    }
    for (int c = 0; c < pools; ++c)
      while (vload(&mail[c]->done) != want[c]) __builtin_ia32_pause();
    const double t = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
    if (q < warm) continue;
    us.push_back(t);
    bytes_sum += static_cast<double>(req_bytes);
    t_sum += t;
  }
  std::sort(us.begin(), us.end());
  const auto pct = [&](double p) { return us[std::min(us.size() - 1, static_cast<size_t>(p * us.size()))]; };
  std::printf("requests %d: mean %.0f us, p50 %.0f, p90 %.0f, p99 %.0f, max %.0f; expert bytes %.2f MB per request; %.1f GB/s\n", requests,
              t_sum / requests, pct(0.5), pct(0.9), pct(0.99), us.back(), bytes_sum / requests / 1e6, bytes_sum / (t_sum * 1e-6) / 1e9);
  for (int c = 0; c < pools; ++c)
    std::printf("pool %d: served %llu, busy %.0f us/request, max %.0f us\n", c, static_cast<unsigned long long>(pool[c]->served()),
                pool[c]->busy_us() / std::max<uint64_t>(1, pool[c]->served()), pool[c]->max_us());
  pool.clear();
  for (auto *m : mail) std::free(m);
  for (auto &f : fake) munmap(f.first, f.second);
  return 0;
}
