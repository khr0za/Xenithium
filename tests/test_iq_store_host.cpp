// Xenithium · the GGUF IQ expert store in host mode (no card).
//   - The placement rule (iq_hot_set) on small synthetic cases.
//   - The cold pre-warm's range walker (iq_advise_ranges) on a temporary file.
//   - The real GLM-5.3-Flash GGUF: 50 random hot (m, expert, card): the card blob the store gathered equals the bytes at
//     the GGUF addresses of its iq_tp_layout parts (read here with pread). 50 random (m, expert, card) of all experts:
//     resolve(handle) and gather() give the same bytes. With a synthetic rank the hot set is the best by count / bytes
//     and fits the budget.
// XIQ.json: from XEN_XIQ_DIR (a model folder with native/XIQ.json, or argv[1]); else this test parses the GGUF tensor
// tables itself and writes its own XIQ.json to a temporary folder. GGUF folder (GLM-5.3-Flash UD-IQ2_XXS): XEN_GGUF_DIR.
// Skips the GGUF checks (exit 0) when XEN_GGUF_DIR is unset, the folder is absent or MemAvailable < 30 GiB. Reads about
// 1 GB of tensor data.
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "xenithium/arch/common/iq_expert_store.hpp"
#include "xenithium/arch/deepseek41/mxfp4_e8m0_palette.hpp"
#include "xenithium/kernels/moe/iq_compact.hpp"
#include "iq_exchange_check.hpp"

namespace {

int g_checks = 0, g_failures = 0;
#define CHECK(cond, ...)                                 \
  do {                                                   \
    ++g_checks;                                          \
    if (!(cond)) {                                       \
      ++g_failures;                                      \
      std::printf("[FAIL] %s:%d: ", __FILE__, __LINE__); \
      std::printf(__VA_ARGS__);                          \
      std::printf("\n");                                 \
    }                                                    \
  } while (0)

using namespace xenithium;
using arch::common::IqExpertStore;
using arch::common::IqStoreConfig;
using arch::common::IqStoreOptions;
using kernels::IqType;

uint64_t mem_available() {
  std::ifstream f("/proc/meminfo");
  std::string k, unit;
  uint64_t v = 0;
  while (f >> k >> v >> unit)
    if (k == "MemAvailable:") return v * 1024;
  return 0;
}

// ---- a small GGUF tensor-table reader (independent of src/model/gguf*) ----
struct TensorRec {
  std::string file;
  uint64_t offset = 0;  // absolute, in the file
  uint32_t type = 0;
  std::vector<uint64_t> dims;
};

struct Rd {
  FILE *f;
  template <typename T>
  T get() {
    T v{};
    if (std::fread(&v, sizeof v, 1, f) != 1) throw std::runtime_error("gguf: short header");
    return v;
  }
  std::string str() {
    const uint64_t n = get<uint64_t>();
    std::string s(n, '\0');
    if (n && std::fread(s.data(), 1, n, f) != n) throw std::runtime_error("gguf: short string");
    return s;
  }
  void skip(uint32_t t) {
    static const int sz[] = {1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8};
    if (t == 8) {
      const uint64_t n = get<uint64_t>();
      std::fseek(f, static_cast<long>(n), SEEK_CUR);
    } else if (t == 9) {
      const uint32_t et = get<uint32_t>();
      const uint64_t n = get<uint64_t>();
      if (et == 8 || et == 9)
        for (uint64_t i = 0; i < n; ++i) skip(et);
      else
        std::fseek(f, static_cast<long>(n * sz[et]), SEEK_CUR);
    } else if (t < 13) {
      std::fseek(f, sz[t], SEEK_CUR);
    } else {
      throw std::runtime_error("gguf: bad kv type");
    }
  }
};

void read_gguf(const std::string &path, std::map<std::string, TensorRec> &out) {
  FILE *f = std::fopen(path.c_str(), "rb");
  if (!f) throw std::runtime_error("cannot open " + path);
  Rd r{f};
  if (r.get<uint32_t>() != 0x46554747u) throw std::runtime_error(path + ": not GGUF");
  r.get<uint32_t>();  // version
  const uint64_t nt = r.get<uint64_t>(), nkv = r.get<uint64_t>();
  uint64_t align = 32;
  for (uint64_t i = 0; i < nkv; ++i) {
    const std::string k = r.str();
    const uint32_t t = r.get<uint32_t>();
    if (k == "general.alignment" && t == 4) align = r.get<uint32_t>();
    else r.skip(t);
  }
  std::vector<TensorRec> ts;
  std::vector<std::string> names;
  for (uint64_t i = 0; i < nt; ++i) {
    TensorRec t;
    names.push_back(r.str());
    const uint32_t nd = r.get<uint32_t>();
    for (uint32_t d = 0; d < nd; ++d) t.dims.push_back(r.get<uint64_t>());
    t.type = r.get<uint32_t>();
    t.offset = r.get<uint64_t>();
    t.file = path;
    ts.push_back(t);
  }
  const uint64_t data = (static_cast<uint64_t>(std::ftell(f)) + align - 1) / align * align;
  std::fclose(f);
  for (size_t i = 0; i < ts.size(); ++i) {
    ts[i].offset += data;
    out[names[i]] = ts[i];
  }
}

const char *type_name(uint32_t g) {
  switch (g) {
    case 16: return "iq2_xxs";
    case 17: return "iq2_xs";
    case 22: return "iq2_s";
    case 18: return "iq3_xxs";
    case 21: return "iq3_s";
    case 23: return "iq4_xs";
    case 19: return "iq1_s";
    case 29: return "iq1_m";
  }
  return nullptr;
}
IqType type_of(const std::string &s) {
  const std::pair<const char *, IqType> t[] = {{"iq2_xxs", IqType::iq2_xxs}, {"iq2_xs", IqType::iq2_xs}, {"iq2_s", IqType::iq2_s}, {"iq3_xxs", IqType::iq3_xxs},
                                               {"iq3_s", IqType::iq3_s},     {"iq4_xs", IqType::iq4_xs}, {"iq1_s", IqType::iq1_s}, {"iq1_m", IqType::iq1_m}};
  for (const auto &[n, v] : t)
    if (s == n) return v;
  return IqType::none;
}

// One slot's tensors, as the test knows them (from its own GGUF read).
struct SlotRec {
  IqType gu = IqType::none, dn = IqType::none;
  TensorRec gate, up, down;
};

// Writes <dir>/native/XIQ.json for 42 slots from the GGUF tensor tables.
std::vector<SlotRec> make_xiq(const std::string &gguf, const std::string &dir) {
  std::vector<std::string> files;
  for (const auto &e : std::filesystem::directory_iterator(gguf))
    if (e.path().extension() == ".gguf") files.push_back(e.path().string());
  std::sort(files.begin(), files.end());
  std::map<std::string, TensorRec> ts;
  for (const auto &f : files) read_gguf(f, ts);
  std::string j = "{\"format\": \"XIQ1\", \"hidden\": 4096, \"inter\": 2048, \"experts\": 288, \"topk\": 8, \"first_layer\": 3,\n \"shards\": [";
  for (size_t i = 0; i < files.size(); ++i) {
    struct stat st {};
    ::stat(files[i].c_str(), &st);
    j += (i ? ",\n  " : "\n  ") + std::string("{\"file\": \"") + files[i] + "\", \"size\": " + std::to_string(st.st_size) +
         ", \"mtime\": " + std::to_string(static_cast<long long>(st.st_mtime)) + "}";
  }
  j += "],\n \"layers\": [";
  std::vector<SlotRec> slots;
  for (int m = 0; m < 42; ++m) {
    const std::string p = "blk." + std::to_string(m + 3) + ".ffn_";
    SlotRec s;
    s.gate = ts.at(p + "gate_exps.weight");
    s.up = ts.at(p + "up_exps.weight");
    s.down = ts.at(p + "down_exps.weight");
    s.gu = type_of(type_name(s.gate.type));
    s.dn = type_of(type_name(s.down.type));
    auto part = [&](const char *n, const TensorRec &t) {
      const uint64_t el = t.dims[0] * t.dims[1] * t.dims[2];
      const uint64_t bytes = el / 256 * kernels::iq_block_bytes(type_of(type_name(t.type)));
      return std::string("\"") + n + "\": {\"file\": \"" + t.file + "\", \"offset\": " + std::to_string(t.offset) + ", \"bytes\": " + std::to_string(bytes) + "}";
    };
    j += (m ? ",\n  " : "\n  ") + std::string("{\"m\": ") + std::to_string(m) + ", \"layer\": " + std::to_string(m + 3) + ", \"gu\": \"" +
         type_name(s.gate.type) + "\", \"dn\": \"" + type_name(s.down.type) + "\", " + part("gate", s.gate) + ", " + part("up", s.up) + ", " +
         part("down", s.down) + "}";
    slots.push_back(s);
  }
  j += "]}\n";
  std::filesystem::create_directories(dir + "/native");
  std::ofstream(dir + "/native/XIQ.json") << j;
  return slots;
}

std::vector<uint8_t> pread_all(const std::string &file, uint64_t off, uint64_t n) {
  std::vector<uint8_t> b(n);
  const int fd = ::open(file.c_str(), O_RDONLY);
  uint64_t done = 0;
  while (fd >= 0 && done < n) {
    const ssize_t r = ::pread(fd, b.data() + done, n - done, static_cast<off_t>(off + done));
    if (r <= 0) break;
    done += static_cast<uint64_t>(r);
  }
  if (fd >= 0) ::close(fd);
  if (done != n) throw std::runtime_error("pread failed on " + file);
  return b;
}

// The card part of (m, e, c) read straight from the GGUF at the addresses iq_tp_layout gives.
struct CardBytes {
  std::vector<uint8_t> gate, up, down_full;  // down_full: the whole expert's down data (hidden rows x inter/256 blocks)
};
CardBytes read_card(const SlotRec &s, int e, int c) {
  const int bg = kernels::iq_block_bytes(s.gu), bd = kernels::iq_block_bytes(s.dn);
  const uint64_t gu_card = 1024ull * 16 * bg;
  CardBytes r;
  r.gate = pread_all(s.gate.file, s.gate.offset + (static_cast<uint64_t>(e) * 2048 + c * 1024) * 16 * bg, gu_card);
  r.up = pread_all(s.up.file, s.up.offset + (static_cast<uint64_t>(e) * 2048 + c * 1024) * 16 * bg, gu_card);
  r.down_full = pread_all(s.down.file, s.down.offset + static_cast<uint64_t>(e) * 4096 * 8 * bd, 4096ull * 8 * bd);
  return r;
}

// Compares a view (gate, up, down rows with its dn_stride) with the GGUF bytes. Returns true when equal.
bool same_view(const kernels::IqExpertView &v, const SlotRec &s, int c, const CardBytes &want) {
  const int bd = kernels::iq_block_bytes(s.dn);
  if (std::memcmp(v.gate, want.gate.data(), want.gate.size()) != 0) return false;
  if (std::memcmp(v.up, want.up.data(), want.up.size()) != 0) return false;
  for (int n = 0; n < 4096; ++n)  // row n, k blocks 4c .. 4c + 3
    if (std::memcmp(v.down + static_cast<size_t>(n) * v.dn_stride, want.down_full.data() + (static_cast<size_t>(n) * 8 + 4 * c) * bd, 4ull * bd) != 0)
      return false;
  return true;
}

void test_rule() {
  using arch::common::iq_hot_set;
  // 3 slots, 4 experts, blob bytes 10, 10, 20, budget 40 for each card
  const std::vector<size_t> bb{10, 10, 20};
  const std::vector<double> rank{
      1, 5, 0, 2,   // m 0
      5, 0, 0, 1,   // m 1: (1, 0) ties (0, 1); (0, 1) goes first (lower m)
      30, 9, 0, 0,  // m 2: 30 / 20 = 1.5 per byte unit, 9 / 20 = 0.45
  };
  // keys (count / (2 x bytes)): (2,0) .75, (0,1) .25, (1,0) .25, (2,1) .225, (0,3) .1, ...
  // take (2,0) 20, (0,1) 30, (1,0) 40; (2,1) does not fit: stop
  const auto h = iq_hot_set(bb, 4, 2, 40, &rank);
  std::vector<uint8_t> want(12, 0);
  want[8] = want[1] = want[4] = 1;
  CHECK(h == want, "rule: rank order with ties and the budget");
  // stop at the first expert that does not fit: budget 25 takes (2,0) only, not (0,1) after it (20 + 10 > 25)
  const auto h2 = iq_hot_set(bb, 4, 2, 25, &rank);
  std::vector<uint8_t> want2(12, 0);
  want2[8] = 1;
  CHECK(h2 == want2, "rule: stops at the first expert that does not fit");
  // even split: round robin, budget 50 = (0,0) (1,0) (2,0) then (0,1); (1,1) does not fit (60 > 50): stop
  const auto h3 = iq_hot_set(bb, 4, 2, 50, nullptr);
  std::vector<uint8_t> want3(12, 0);
  want3[0] = want3[4] = want3[8] = want3[1] = 1;
  CHECK(h3 == want3, "rule: even split");
  const auto h4 = iq_hot_set(bb, 4, 2, -1, nullptr);
  CHECK(std::count(h4.begin(), h4.end(), 1) == 12, "rule: -1 = all hot");
}

// Copy runs: neighbour blobs merge only inside one allocation. Two allocations next to each other in the address
// space (as the driver places 2 MiB-rounded allocations) must give ops that never span the border between them.
void test_copy_ops() {
  using arch::common::IqCopy;
  using arch::common::IqCopyBlob;
  using arch::common::iq_copy_ops;
  std::vector<uint8_t> dev(1000), stage(1000);
  uint8_t *d = dev.data();
  const uint8_t *s = stage.data();
  // alloc 0 = dev[0, 300) (3 blobs of 100), alloc 1 = dev[300, 500) (2 blobs of 100), all contiguous in dst and src
  const std::vector<IqCopyBlob> b{{0, d, s, 100}, {0, d + 100, s + 100, 100}, {0, d + 200, s + 200, 100}, {1, d + 300, s + 300, 100},
                                  {1, d + 400, s + 400, 100}};
  auto ops = iq_copy_ops(b, 1000);
  CHECK(ops.size() == 2 && ops[0].dst == d && ops[0].bytes == 300 && ops[1].dst == d + 300 && ops[1].bytes == 200,
        "copy ops: one run for each allocation, none over the border (%zu ops)", ops.size());
  // chunking: chunk 128 cuts each run, no op crosses dev + 300
  ops = iq_copy_ops(b, 128);
  bool cross = false;
  size_t sum = 0;
  for (const IqCopy &o : ops) {
    cross |= o.dst < d + 300 && o.dst + o.bytes > d + 300;
    sum += o.bytes;
  }
  CHECK(!cross && sum == 500 && ops.size() == 5, "copy ops: chunk 128 gives 3 + 2 ops, none over the border");
  // a gap in src (other staging place) or in dst (other slot) breaks a run inside one allocation
  const std::vector<IqCopyBlob> g{{0, d, s, 100}, {0, d + 100, s + 200, 100}, {0, d + 300, s + 300, 100}};
  ops = iq_copy_ops(g, 1000);
  CHECK(ops.size() == 3, "copy ops: gaps in src or dst break the run (%zu ops)", ops.size());
}

// The range walker of the cold pre-warm on a 4 MiB file: whole pages, the bound, the stop flag, and the advised pages
// are in the page cache after it (a walker with calls above the kernel's read-ahead size leaves most of them out). On a
// tmpfs that last check cannot fail: set TMPDIR to a folder on a drive to make it count.
void test_advise() {
  using arch::common::iq_advise_ranges;
  using arch::common::IqAdviseEnd;
  using arch::common::IqFileRange;
  constexpr size_t size = 4u << 20;
  std::string path = (std::filesystem::temp_directory_path() / "iq-advise-test-XXXXXX").string();
  const int fd = ::mkstemp(path.data());
  const std::vector<uint8_t> data(size, 0x5a);
  void *map = MAP_FAILED;
  if (fd >= 0 && ::write(fd, data.data(), size) == static_cast<ssize_t>(size) && ::fsync(fd) == 0) map = ::mmap(nullptr, size, PROT_READ, MAP_SHARED, fd, 0);
  CHECK(map != MAP_FAILED, "advise: the temporary file");
  if (map != MAP_FAILED) {
    ::posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
    // range 0 = pages [0, 257), range 1 = pages [513, 880)
    const std::vector<IqFileRange> ranges{{fd, 100, (1u << 20) + 37}, {fd, (2u << 20) + 5000, 1500000}};
    std::atomic<bool> stop{false};
    std::atomic<uint64_t> advised{0};
    CHECK(iq_advise_ranges(ranges, 0, 0, stop, advised) == IqAdviseEnd::bound && advised == 0, "advise: max_bytes 0 gives nothing");
    stop = true;
    CHECK(iq_advise_ranges(ranges, size, 0, stop, advised) == IqAdviseEnd::stopped && advised == 0, "advise: a set stop flag ends it");
    stop = false;
    const uint64_t bound = 329 * 4096 + 1000;  // range 0 and 72 pages of range 1
    const IqAdviseEnd end = iq_advise_ranges(ranges, bound, 0, stop, advised);
    CHECK(end == IqAdviseEnd::bound && advised == 329 * 4096, "advise: bound %llu gives %llu bytes", (unsigned long long)bound,
          (unsigned long long)advised.load());
    const auto cached = [&](size_t first, size_t n) {
      std::vector<unsigned char> v(n, 0);
      ::mincore(static_cast<uint8_t *>(map) + first * 4096, n * 4096, v.data());
      return std::count_if(v.begin(), v.end(), [](unsigned char c) { return (c & 1) != 0; });
    };
    long got = 0;
    for (int t = 0; t < 100 && got < 329; ++t) {  // the kernel reads them without a wait in the call
      if (t > 0) ::usleep(50000);
      got = cached(0, 257) + cached(513, 72);
    }
    CHECK(got == 329, "advise: %ld of the 329 advised pages are in the page cache", got);
    CHECK(iq_advise_ranges(ranges, size, 0, stop, advised) == IqAdviseEnd::all && advised == (257 + 367) * 4096, "advise: both ranges give %llu bytes",
          (unsigned long long)advised.load());
    ::munmap(map, size);
  }
  if (fd >= 0) {
    ::close(fd);
    ::unlink(path.c_str());
  }
}

// IqAdviseWorker: post() returns while the thread's call is blocked (a WILLNEED in the kernel's reclaim), a list not yet
// taken is replaced by a newer one, and the destructor ends the thread.
void test_advise_worker() {
  using arch::common::IqAdviseWorker;
  std::mutex mu;
  std::condition_variable cv;
  bool entered = false, release = false;
  std::vector<std::vector<uint64_t>> ran;
  {
    IqAdviseWorker w([&](const uint64_t *h, int n) {
      std::unique_lock<std::mutex> lk(mu);
      ran.emplace_back(h, h + n);
      entered = true;
      cv.notify_all();
      cv.wait(lk, [&] { return release; });
    });
    const uint64_t a[2] = {1, 2}, b[1] = {3}, c[3] = {4, 5, 6};
    CHECK(!w.post(a, 0), "advise worker: an empty list is dropped");
    CHECK(w.post(a, 2), "advise worker: the first list is taken");
    {
      std::unique_lock<std::mutex> lk(mu);
      cv.wait(lk, [&] { return entered; });
    }
    // the thread is inside the blocked call now: both posts return, and the second replaces the first
    CHECK(w.post(b, 1) && w.post(c, 3), "advise worker: post returns while the call is blocked");
    {
      std::lock_guard<std::mutex> lk(mu);
      release = true;
    }
    cv.notify_all();
  }  // the destructor joins: the thread ran list c or stopped before it
  CHECK(!ran.empty() && ran[0] == std::vector<uint64_t>({1, 2}), "advise worker: the first list ran");
  CHECK(ran.size() <= 2 && (ran.size() < 2 || ran[1] == std::vector<uint64_t>({4, 5, 6})), "advise worker: the newest list replaced the waiting one (%zu calls)", ran.size());
}

// iq_cgroup_room on a fake cgroup tree: the tightest level counts (a 68 GiB slice above a 72 GiB scope), "max" and
// missing files are no limit, a level over its limit gives 0, and page cache that the kernel reclaims first (the
// cgroup's pages read once, an ancestor's file pages of other units) takes no room.
void test_cgroup_room() {
  namespace fs = std::filesystem;
  using arch::common::iq_cgroup_room;
  constexpr uint64_t G = 1ull << 30;
  const fs::path root = fs::temp_directory_path() / ("xen-cg-" + std::to_string(::getpid()));
  const auto put = [&](const std::string &dir, const char *name, const std::string &v) {
    fs::create_directories(root / dir);
    std::ofstream(root / dir / name) << v << "\n";
  };
  put("a", "memory.high", "max"), put("a", "memory.max", std::to_string(72 * G)), put("a", "memory.current", std::to_string(10 * G));
  put("a/b", "memory.high", std::to_string(68 * G)), put("a/b", "memory.max", "max"), put("a/b", "memory.current", std::to_string(9 * G));
  put("a/b/c", "memory.high", "max"), put("a/b/c", "memory.max", "max"), put("a/b/c", "memory.current", std::to_string(8 * G));
  CHECK(iq_cgroup_room(root.string(), "/a/b/c") == 59 * G, "cgroup: the 68 GiB level above the leaf gives %llu", (unsigned long long)iq_cgroup_room(root.string(), "/a/b/c"));
  CHECK(iq_cgroup_room(root.string(), "/a") == 62 * G, "cgroup: one level, memory.max");
  CHECK(iq_cgroup_room(root.string(), "/none") == UINT64_MAX, "cgroup: no files = no limit");
  put("a/b", "memory.current", std::to_string(70 * G));
  CHECK(iq_cgroup_room(root.string(), "/a/b/c") == 0, "cgroup: a level over its limit gives 0");
  // core5's slice (68.76 GiB limit): 70.58 GB in use, 37.80 GB of it inactive and 31.21 GB active file pages that exited
  // scopes left, above a clean 64 GiB / 68 GiB scope (1 GiB, half of it pages read once). The scope's own limit sets
  // the room (memory.current alone gave 3.0 GiB at the slice).
  constexpr uint64_t M = 1ull << 20, GB = 1000000000ull, slice = 68 * G + 778 * M;
  const auto stat = [&](const std::string &dir, uint64_t anon, uint64_t inactive, uint64_t active) {
    put(dir, "memory.stat", "anon " + std::to_string(anon) + "\nfile " + std::to_string(inactive + active) + "\ninactive_file " + std::to_string(inactive) +
                                "\nactive_file " + std::to_string(active));
  };
  const auto room = [&] { return iq_cgroup_room(root.string(), "/s/x"); };
  put("s", "memory.high", "max"), put("s", "memory.max", std::to_string(slice)), put("s", "memory.current", std::to_string(7058 * GB / 100));
  stat("s", 157 * GB / 100, 3780 * GB / 100, 3121 * GB / 100);
  put("s/x", "memory.high", std::to_string(64 * G)), put("s/x", "memory.max", std::to_string(68 * G)), put("s/x", "memory.current", std::to_string(1 * G));
  stat("s/x", 512 * M, 512 * M, 0);
  CHECK(room() == 64 * G - 512 * M, "cgroup: a slice's stale page cache (inactive and active) takes no room: %llu", (unsigned long long)room());
  // the same scope under a slice that holds 55 GiB of pages read once and 2 GiB of anonymous memory beside it
  put("s", "memory.current", std::to_string(58 * G));
  stat("s", 2 * G + 512 * M, 55 * G + 512 * M, 0);
  CHECK(room() == 64 * G - 512 * M, "cgroup: 55 GiB of inactive file pages in the slice take no room: %llu", (unsigned long long)room());
  // the slice's anonymous memory grows by 10 GiB: it is in use, so the slice's level sets the room
  put("s", "memory.current", std::to_string(7058 * GB / 100 + 10 * G));
  stat("s", 157 * GB / 100 + 10 * G, 3780 * GB / 100, 3121 * GB / 100);
  CHECK(room() == slice - (157 * GB / 100 + 10 * G), "cgroup: an ancestor's anonymous memory takes room: %llu", (unsigned long long)room());
  // The scope holds 40 GiB: 1 GiB anonymous, 9 GiB read once, 30 GiB of active file pages (cold experts in use). Beside
  // it the slice holds 2 GiB anonymous and 20 GiB of other units' page cache. The scope's 31 GiB count at both levels.
  put("s/x", "memory.current", std::to_string(40 * G));
  stat("s/x", 1 * G, 9 * G, 30 * G);
  put("s", "memory.current", std::to_string(62 * G));
  stat("s", 3 * G, 19 * G, 40 * G);
  CHECK(room() == 33 * G, "cgroup: the scope's anonymous and active file pages take room: %llu", (unsigned long long)room());
  put("s/x", "memory.high", "max"), put("s/x", "memory.max", "max");
  CHECK(room() == slice - 33 * G, "cgroup: the scope's active file pages take room at the slice: %llu", (unsigned long long)room());
  fs::remove_all(root);
}

// Rebuild each 2,304-weight GGML row from the compact device shards.
// Random bit patterns also exercise sign planes, shared scale nibbles and
// fp16 payloads that would change if the packer converted them to floats.
void test_compact_down_rows() {
  std::mt19937 rng(731);
  std::vector<uint8_t> row(9 * 110), restored(row.size());
  for (auto t : {IqType::q3_k, IqType::iq3_s}) {
    for (int cards : {4, 8}) {
      const auto l = kernels::iq_tp_layout(5120, 2304, cards, IqType::iq3_xxs, t, true);
      const int bytes = cards == 8 ? 132 : 260;
      CHECK(l.compact_dn && l.device_dn_row_bytes() == bytes && l.bytes == l.down + l.hidden * size_t(bytes),
            "TP%d compact device stride", cards);
      std::vector<uint8_t> packed(bytes + 1, 0xa5);
      int bad = 0;
      for (int n = 0; n < l.hidden; ++n) {
        for (auto &v : row) v = static_cast<uint8_t>(rng());
        std::fill(restored.begin(), restored.end(), 0x5a);
        for (int c = cards - 1; c >= 0; --c) {
          const int off = l.dn_byte_offset(c);
          kernels::iq_pack_down_row(l, c, row.data() + off, packed.data());
          bad += packed[0] != l.h_off(c) / 32 || packed.back() != 0xa5;
          kernels::iq_unpack_down_row(l, packed.data(), restored.data() + off);
        }
        bad += restored != row;
      }
      CHECK(bad == 0, "TP%d type %d compact down lost native bits in %d checks", cards, int(t), bad);
    }
  }
}

// One full expert. Only the compressed stride fits the hot budget. The last
// card has a fifth scale in the last up group and the last down group.
void test_mxfp4_palette_store() {
  namespace fs = std::filesystem;
  constexpr int H = 5120, I = 2304;
  constexpr size_t bytes = H * I / 32 * 17;
  const fs::path root = fs::temp_directory_path() / ("iq-palette-" + std::to_string(::getpid()));
  fs::create_directories(root / "native");
  const std::string path = (root / "mx.gguf").string();
  std::vector<uint8_t> native(3 * bytes);
  std::mt19937 rng(172);
  for (auto &b : native) b = static_cast<uint8_t>(rng());
  for (size_t i = 0; i < native.size(); i += 17) native[i] = 119 + i / 17 % 4;
  native[2 * bytes - 17] = 0;
  native[3 * bytes - 17] = 255;
  std::ofstream(path, std::ios::binary).write(reinterpret_cast<const char *>(native.data()), native.size());
  struct stat st{};
  if (::stat(path.c_str(), &st)) throw std::runtime_error("cannot stat MXFP4 fixture");
  {
    std::ofstream j(root / "native/XIQ.json");
    j << R"({"format":"XIQ1","hidden":5120,"inter":2304,"experts":1,"topk":1,"first_layer":0,)"
      << R"("shards":[{"file":")" << path << R"(","size":)" << st.st_size << R"(,"mtime":)" << st.st_mtime
      << R"(}],"layers":[{"m":0,"layer":0,"gu":"mxfp4","dn":"mxfp4")";
    size_t off = 0;
    for (auto name : {"gate", "up", "down"}) {
      j << R"(,")" << name << R"(":{"file":")" << path << R"(","offset":)" << off << R"(,"bytes":)" << bytes << '}';
      off += bytes;
    }
    j << "}]}";
  }
  for (int cards : {4, 8}) {
    const auto raw = kernels::iq_tp_layout(H, I, cards, IqType::mxfp4, IqType::mxfp4);
    IqExpertStore store(IqStoreConfig{0, 1, 1, H, I, cards});
    IqStoreOptions opt;
    opt.model_dir = root.string();
    opt.hot_bytes_per_card = raw.stride - 1;
    opt.threads = 1;
    opt.populate = false;
    store.load(opt);
    const auto &l = store.layout(0);
    const bool packed = l.mx_gu && l.mx_dn && store.hot(0, 0) && l.stride < raw.stride;
    CHECK(packed, "TP%d MXFP4 palette must reduce the allocated stride before placement", cards);
    if (!packed) continue;
    const auto stats = store.stats();
    CHECK(stats.mx_hot_saved_bytes == (raw.stride - l.stride) * cards &&
          stats.mx_all_saved_bytes == stats.mx_hot_saved_bytes && stats.h2d_bytes == l.stride * cards,
          "TP%d MXFP4 accounting must include mixed panels and per-card padding", cards);
    std::vector<uint8_t> gathered(l.stride), restored(native.size());
    const size_t gu_bytes = bytes / cards, full_row = I / 32 * 17;
    int bad = 0;
    for (int c = 0; c < cards; ++c) {
      const auto *blob = store.card_blob(0, 0, c);
      store.gather(0, 0, c, gathered.data());
      bad += std::memcmp(blob, gathered.data(), l.stride) != 0;
      const auto cold = store.cold_view(0, 0, c);
      const size_t col = c * l.dn_row_bytes();
      bad += std::memcmp(cold.gate, native.data() + c * gu_bytes, gu_bytes) != 0;
      bad += std::memcmp(cold.up, native.data() + bytes + c * gu_bytes, gu_bytes) != 0;
      bad += cold.dn_stride != full_row;
      for (int n = 0; n < H; ++n)
        bad += std::memcmp(cold.down + n * full_row, native.data() + 2 * bytes + n * full_row + col, l.dn_row_bytes()) != 0;
      kernels::mxgpu::unpack(blob + l.gate, I / cards, H / 32, restored.data() + c * gu_bytes, l.gu_row_bytes());
      kernels::mxgpu::unpack(blob + l.up, I / cards, H / 32, restored.data() + bytes + c * gu_bytes, l.gu_row_bytes());
      kernels::mxgpu::unpack(blob + l.down, H, I / cards / 32, restored.data() + 2 * bytes + col, full_row);
    }
    CHECK(!bad && native == restored, "TP%d MXFP4 load, gather, cold view and raw fallback must preserve every byte", cards);
  }
  fs::remove_all(root);
}

// Synthetic host-mode IqExpertStore load/gather/cold_view/resolve parity for DeepSeek TP8 (inter=2304, 8 cards)
// across IQ3_XXS, IQ3_S, Q3_K, Q4_K, and MXFP4 (32-elem down sharding) without requiring an external GGUF folder.
void test_synthetic_iq3_q4k_mxfp4_tp8() {
  namespace fs = std::filesystem;
  const fs::path root = fs::temp_directory_path() / ("iq-store-iq3-tp8-" + std::to_string(::getpid()));
  fs::remove_all(root);
  fs::create_directories(root / "native");

  constexpr int kH = 256, kInter = 2304, kExp = 2, kLayers = 5, kCards = 8;
  struct LayerSpec {
    const char *gu_name, *dn_name;
    IqType gu, dn;
  };
  const LayerSpec specs[kLayers] = {
      {"iq3_xxs", "mxfp4", IqType::iq3_xxs, IqType::mxfp4},
      {"iq3_s", "iq3_s", IqType::iq3_s, IqType::iq3_s},
      {"q3_k", "q3_k", IqType::q3_k, IqType::q3_k},
      {"q4_k", "q4_k", IqType::q4_k, IqType::q4_k},
      {"mxfp4", "mxfp4", IqType::mxfp4, IqType::mxfp4},
  };

  std::vector<uint8_t> shard;
  struct Offs { uint64_t go, gb, uo, ub, dn_o, dn_b; };
  std::vector<Offs> offs(kLayers);
  std::mt19937 rng(4138u);
  auto append_section = [&](uint64_t bytes) -> uint64_t {
    const uint64_t off = (shard.size() + 63u) & ~uint64_t{63u};
    shard.resize(static_cast<size_t>(off + bytes));
    for (uint64_t i = 0; i < bytes; ++i) shard[static_cast<size_t>(off + i)] = static_cast<uint8_t>(rng() & 0xffu);
    return off;
  };
  for (int m = 0; m < kLayers; ++m) {
    const uint64_t gb = static_cast<uint64_t>(kExp) * kInter * (kH / 256) * kernels::iq_block_bytes(specs[m].gu);
    const uint64_t db = static_cast<uint64_t>(kExp) * kH * (kInter / 256) * kernels::iq_block_bytes(specs[m].dn);
    offs[m] = {append_section(gb), gb, append_section(gb), gb, append_section(db), db};
  }
  const std::string shard_path = (root / "synthetic-iq3-mxfp4.gguf").string();
  {
    std::ofstream sf(shard_path, std::ios::binary);
    sf.write(reinterpret_cast<const char *>(shard.data()), static_cast<std::streamsize>(shard.size()));
  }
  struct stat st_buf{};
  ::stat(shard_path.c_str(), &st_buf);
  {
    std::string j = "{\"format\":\"XIQ1\",\"hidden\":256,\"inter\":2304,\"experts\":2,\"topk\":2,\"first_layer\":0,\n\"shards\":[{\"file\":\"" +
                    shard_path + "\",\"size\":" + std::to_string(st_buf.st_size) + ",\"mtime\":" +
                    std::to_string(static_cast<long long>(st_buf.st_mtime)) + "}],\n\"layers\":[";
    for (int m = 0; m < kLayers; ++m) {
      j += (m ? ",\n" : "\n") + std::string("{\"m\":") + std::to_string(m) + ",\"layer\":" + std::to_string(m) +
           ",\"gu\":\"" + specs[m].gu_name + "\",\"dn\":\"" + specs[m].dn_name +
           "\",\"gate\":{\"file\":\"" + shard_path + "\",\"offset\":" + std::to_string(offs[m].go) + ",\"bytes\":" + std::to_string(offs[m].gb) +
           "},\"up\":{\"file\":\"" + shard_path + "\",\"offset\":" + std::to_string(offs[m].uo) + ",\"bytes\":" + std::to_string(offs[m].ub) +
           "},\"down\":{\"file\":\"" + shard_path + "\",\"offset\":" + std::to_string(offs[m].dn_o) + ",\"bytes\":" + std::to_string(offs[m].dn_b) + "}}";
    }
    j += "]}\n";
    std::ofstream(root / "native/XIQ.json") << j;
  }

  IqStoreConfig cfg;
  cfg.first_layer = 0, cfg.layers = kLayers, cfg.experts = kExp, cfg.hidden = kH, cfg.inter = kInter, cfg.cards = kCards;
  IqExpertStore hot_st(cfg), cold_st(cfg);
  IqStoreOptions opt;
  opt.model_dir = root.string();
  opt.populate = false;
  opt.hash = true;
  opt.threads = 2;
  opt.hot_bytes_per_card = -1;
  hot_st.load(opt);
  opt.hot_bytes_per_card = 0;
  opt.hash = false;
  cold_st.load(opt);

  CHECK(hot_st.verify(2) == 0, "synthetic IQ3/Q4_K/MXFP4 TP8 store: verify() == 0");
  int bad = 0;
  for (int m = 0; m < kLayers; ++m) {
    const auto &lay = hot_st.layout(m);
    const int bg = kernels::iq_block_bytes(specs[m].gu), bd = kernels::iq_block_bytes(specs[m].dn);
    const size_t gu_row = static_cast<size_t>(kH / 256) * bg;
    const size_t dn_full_row = static_cast<size_t>(kInter / 256) * bd;
    const size_t dn_card_row = static_cast<size_t>(lay.dn_row_bytes());
    const bool mx_dn = specs[m].dn == IqType::mxfp4;
    const bool compact = specs[m].dn == IqType::iq3_s || specs[m].dn == IqType::q3_k;
    bad += lay.compact_dn != compact;
    std::vector<uint8_t> packed(lay.device_dn_row_bytes());
    bad += (lay.gu != specs[m].gu || lay.dn != specs[m].dn || lay.inter_c() != 288);
    if (mx_dn) bad += (lay.dn_nb() != 9 || lay.dn_tiles() != 2 || dn_card_row != 153);
    else bad += (lay.dn_nb() != 2 || lay.h_pad != 224 || dn_card_row != static_cast<size_t>(2 * bd));
    for (int e = 0; e < kExp; ++e) {
      for (int c = 0; c < kCards; ++c) {
        const auto vh = kernels::iq_view(lay, hot_st.card_blob(m, e, c));
        const auto vc = cold_st.cold_view(m, e, c);
        const auto vr = cold_st.resolve(IqExpertStore::handle(m, e), c);
        const size_t g_want = static_cast<size_t>(offs[m].go) + (static_cast<size_t>(e) * kInter + c * lay.inter_c()) * gu_row;
        const size_t u_want = static_cast<size_t>(offs[m].uo) + (static_cast<size_t>(e) * kInter + c * lay.inter_c()) * gu_row;
        const size_t gu_bytes = static_cast<size_t>(lay.inter_c()) * gu_row;
        bad += (std::memcmp(vh.gate, shard.data() + g_want, gu_bytes) != 0);
        bad += (std::memcmp(vh.up, shard.data() + u_want, gu_bytes) != 0);
        bad += (std::memcmp(vc.gate, shard.data() + g_want, gu_bytes) != 0);
        bad += (std::memcmp(vr.up, shard.data() + u_want, gu_bytes) != 0);
        if (mx_dn) bad += (static_cast<size_t>(lay.dn_byte_offset(c)) != static_cast<size_t>(c) * 153);
        for (int n = 0; n < kH; ++n) {
          const size_t d_want = static_cast<size_t>(offs[m].dn_o) + (static_cast<size_t>(e) * kH + n) * dn_full_row +
                                static_cast<size_t>(lay.dn_byte_offset(c));
          kernels::iq_pack_down_row(lay, c, shard.data() + d_want, packed.data());
          bad += vh.dn_stride != packed.size() || std::memcmp(vh.down + static_cast<size_t>(n) * vh.dn_stride, packed.data(), packed.size()) != 0;
          bad += (std::memcmp(vc.down + static_cast<size_t>(n) * vc.dn_stride, shard.data() + d_want, dn_card_row) != 0);
          bad += (std::memcmp(vr.down + static_cast<size_t>(n) * vr.dn_stride, shard.data() + d_want, dn_card_row) != 0);
        }
      }
    }
  }
  CHECK(bad == 0, "synthetic IQ3_XXS/IQ3_S/Q3_K/Q4_K/MXFP4 TP8 store load/gather/cold_view/resolve parity (%d mismatches)", bad);
  fs::remove_all(root);
}

}  // namespace

int main(int argc, char **argv) {
  test_rule();
  test_copy_ops();
  test_advise();
  test_cgroup_room();
  test_advise_worker();
  test_compact_down_rows();
  test_mxfp4_palette_store();
  test_synthetic_iq3_q4k_mxfp4_tp8();

  const char *gd = std::getenv("XEN_GGUF_DIR");
  const std::string gguf = gd ? gd : "";
  if (gguf.empty() || !std::filesystem::is_directory(gguf)) {
    std::printf("iq_store_host: skip the GGUF checks (no GGUF folder '%s'; set XEN_GGUF_DIR)\n", gguf.c_str());
    std::printf("iq_store_host: %d checks, %d failures\n", g_checks, g_failures);
    return g_failures ? 1 : 0;
  }
  const uint64_t avail = mem_available();
  if (avail < (30ull << 30)) {
    std::printf("iq_store_host: skip the GGUF checks (MemAvailable %.1f GiB < 30 GiB)\n", avail / double(1ull << 30));
    std::printf("iq_store_host: %d checks, %d failures\n", g_checks, g_failures);
    return g_failures ? 1 : 0;
  }

  // the test's own XIQ.json (always: it also gives the test the tensor addresses); XEN_XIQ_DIR / argv[1]: load that
  char tmpl[] = "/tmp/iq-store-test-XXXXXX";
  if (::mkdtemp(tmpl) == nullptr) {
    std::printf("[FAIL] mkdtemp\n");
    return 1;
  }
  const std::string tmp = tmpl;
  int rc = 0;
  try {
    const std::vector<SlotRec> slots = make_xiq(gguf, tmp);
    const char *xd = argc > 1 ? argv[1] : std::getenv("XEN_XIQ_DIR");
    const std::string model_dir = xd && *xd ? xd : tmp;
    std::printf("iq_store_host: XIQ.json from %s\n", model_dir.c_str());

    // known values of the GLM-5.3-Flash UD-IQ2_XXS GGUF
    CHECK(slots[0].gate.offset == 2365808480ull && slots[0].gate.file.find("00002-of") != std::string::npos, "layer 3 gate offset %llu",
          (unsigned long long)slots[0].gate.offset);
    CHECK(slots[0].down.offset == 1434083168ull && slots[0].dn == IqType::iq3_xxs, "layer 3 down offset %llu", (unsigned long long)slots[0].down.offset);
    CHECK(slots[8].gu == IqType::iq2_s && slots[8].dn == IqType::iq4_xs, "layer 11 types");

    const IqStoreConfig cfg;
    const int L = cfg.layers, E = cfg.experts;
    // synthetic rank: small integers (many equal counts, so the tie rule matters), a few large ones
    std::mt19937_64 rng(1234);
    std::vector<double> rank(static_cast<size_t>(L) * E);
    for (auto &x : rank) x = static_cast<double>(rng() % 40) + (rng() % 50 == 0 ? 1000.0 : 0.0);
    const int64_t budget = 256ll << 20;

    IqExpertStore st(cfg);
    IqStoreOptions opt;
    opt.model_dir = model_dir;
    opt.hot_bytes_per_card = budget;
    opt.rank = &rank;
    opt.populate = false;
    opt.hash = true;
    st.load(opt);
    const auto &S = st.stats();
    std::printf("iq_store_host: load %.2f s, gather %.2f s, read %.1f MB, to blobs %.1f MB, mapped %.1f GB, cold %.1f GB, buffered reads %d\n",
                S.load_s, S.gather_s, S.read_bytes / 1e6, S.h2d_bytes / 1e6, S.mapped_bytes / 1e9, S.cold_bytes / 1e9, S.buffered_reads);

    // the card blob layouts by layer
    uint64_t all = 0;
    for (int m = 0; m < L; ++m) all += 2ull * E * st.layout(m).stride;
    CHECK(all == 92541026304ull, "all trunk experts: %llu B", (unsigned long long)all);
    CHECK(st.layout(0).stride == 3768320 && st.layout(0).up == 1081344 && st.layout(0).down == 2162688, "layer 3 layout");
    CHECK(st.layout(9).stride == 4390912 && st.layout(41).stride == 4390912, "layers 12, 44 layout");
    CHECK(st.layout(8).stride == 4915200 && st.layout(8).up == 1343488 && st.layout(8).down == 2686976, "layer 11 layout");

    // placement: the hot set = the best prefix by count / bytes (ties: lower m, then lower expert), within the budget
    std::vector<int> order(static_cast<size_t>(L) * E);
    std::iota(order.begin(), order.end(), 0);
    auto kf = [&](int i) { return rank[static_cast<size_t>(i)] / (2.0 * st.layout(i / E).stride); };
    std::sort(order.begin(), order.end(), [&](int a, int b) { return kf(a) != kf(b) ? kf(a) > kf(b) : a < b; });
    int64_t used = 0;
    int nhot = 0, wrong = 0;
    bool stopped = false;  // the first expert that does not fit ends the hot set
    for (const int i : order) {
      const int64_t b = static_cast<int64_t>(st.layout(i / E).stride);
      if (!stopped && used + b > budget) stopped = true;
      const bool want = !stopped;
      if (want) used += b, ++nhot;
      if (st.hot(i / E, i % E) != want) ++wrong;
    }
    int counted = 0;
    for (int m = 0; m < L; ++m) counted += st.hot_count(m);
    CHECK(wrong == 0, "placement: %d experts differ from the best-by-count/bytes prefix", wrong);
    CHECK(counted == nhot && nhot > 0, "placement: hot count %d, want %d", counted, nhot);
    CHECK(st.hot_bytes(0) == used && st.hot_bytes(1) == used && used <= budget, "placement: hot bytes %lld (want %lld, budget %lld)",
          (long long)st.hot_bytes(0), (long long)used, (long long)budget);
    std::printf("iq_store_host: placement %d hot experts, %lld of %lld bytes for each card\n", nhot, (long long)used, (long long)budget);
    int mc_m = -1;
    const int mc = st.max_cold(&mc_m);
    CHECK(mc == E - st.hot_count(mc_m), "max_cold");
    CHECK(st.verify(8) == 0, "verify");

    // 50 random hot (m, expert, card): the gathered card blob equals the GGUF bytes
    std::vector<int> hot_list;
    for (int i = 0; i < L * E; ++i)
      if (st.hot(i / E, i % E)) hot_list.push_back(i);
    int blob_bad = 0, view_bad = 0, gather_bad = 0, pad_bad = 0;
    std::vector<uint8_t> buf;
    for (int t = 0; t < 50; ++t) {
      const int i = hot_list[rng() % hot_list.size()], m = i / E, e = i % E, c = static_cast<int>(rng() % 2);
      const auto &l = st.layout(m);
      const CardBytes want = read_card(slots[static_cast<size_t>(m)], e, c);
      const uint8_t *blob = st.card_blob(m, e, c);
      if (blob == nullptr || !same_view(kernels::iq_view(l, blob), slots[static_cast<size_t>(m)], c, want)) ++blob_bad;
      if (blob != nullptr && std::any_of(blob + l.bytes, blob + l.stride, [](uint8_t x) { return x != 0; })) ++pad_bad;
    }
    CHECK(blob_bad == 0 && pad_bad == 0, "hot card blobs: %d of 50 differ from the GGUF, %d with non-zero padding", blob_bad, pad_bad);
    // 50 random (m, expert, card) of all experts: resolve(handle) and gather() give the GGUF bytes
    for (int t = 0; t < 50; ++t) {
      const int m = static_cast<int>(rng() % L), e = static_cast<int>(rng() % E), c = static_cast<int>(rng() % 2);
      const auto &l = st.layout(m);
      const CardBytes want = read_card(slots[static_cast<size_t>(m)], e, c);
      const kernels::IqExpertView v = st.resolve(IqExpertStore::handle(m, e), c);
      const uint32_t want_stride = 2048 / 256 * kernels::iq_block_bytes(l.dn);
      if (v.dn_stride != want_stride || !same_view(v, slots[static_cast<size_t>(m)], c, want)) ++view_bad;
      buf.assign(l.stride, 0xAB);
      st.gather(m, e, c, buf.data());
      if (!same_view(kernels::iq_view(l, buf.data()), slots[static_cast<size_t>(m)], c, want)) ++gather_bad;
      const uint8_t *blob = st.card_blob(m, e, c);
      if (blob != nullptr && std::memcmp(blob, buf.data(), l.stride) != 0) ++gather_bad;
    }
    CHECK(view_bad == 0, "resolve: %d of 50 differ from the GGUF", view_bad);
    CHECK(gather_bad == 0, "gather: %d of 50 differ from the GGUF or from the hot blob", gather_bad);

    // relocate: a hot and a cold expert of one slot change places
    {
      int m = -1, eh = -1, ec = -1;
      for (int i = 0; i < L * E && m < 0; ++i)
        if (st.hot(i / E, i % E)) {
          for (int e2 = 0; e2 < E; ++e2)
            if (!st.hot(i / E, e2)) {
              m = i / E, eh = i % E, ec = e2;
              break;
            }
        }
      if (m >= 0) {
        const int before = st.hot_count(m);
        uint8_t *to[2] = {const_cast<uint8_t *>(st.card_blob(m, eh, 0)), const_cast<uint8_t *>(st.card_blob(m, eh, 1))};
        st.relocate(m, eh, nullptr, false);
        for (int c = 0; c < 2; ++c) st.gather(m, ec, c, to[c]);
        st.relocate(m, ec, to, true);
        CHECK(st.hot(m, ec) && !st.hot(m, eh) && st.hot_count(m) == before && st.card_blob(m, eh, 0) == nullptr && st.card_blob(m, ec, 1) == to[1],
              "relocate");
        bool threw = false;
        try {
          st.verify(4);
        } catch (const std::logic_error &) {
          threw = true;
        }
        CHECK(threw, "verify refuses after relocate");
      }
    }
    bool bad_handle = false;
    try {
      st.resolve(5, 0);
    } catch (const std::runtime_error &) {
      bad_handle = true;
    }
    CHECK(bad_handle, "resolve refuses a value without the handle bit");

    // live exchange: 1,000 random exchanges in host mode, spares = 1 of each blob size (so that a slot must at
    // times take a larger size), a second thread on gather and prefetch. Reads at most 6 slots x 16 ids of the GGUF.
    {
      IqExpertStore sx(cfg);
      IqStoreOptions ox;
      ox.model_dir = model_dir;
      ox.hot_bytes_per_card = 128ll << 20;
      ox.rank = &rank;
      ox.populate = false;
      ox.spares = 1;
      sx.load(ox);
      const int64_t spare_want = 3768320ll + 4390912ll + 4915200ll;
      CHECK(sx.stats().spare_bytes == spare_want && sx.spares_free() == 3 && sx.spares_free(4915200) == 1,
            "spares: %lld B, %d free", (long long)sx.stats().spare_bytes, sx.spares_free());
      CHECK(sx.hot_bytes(0) + spare_want <= ox.hot_bytes_per_card, "spares: inside the hot budget");
      auto write = [&](int m, int e, uint8_t *const *to) {
        for (int c = 0; c < sx.cards(); ++c) sx.gather(m, e, c, to[c]);
      };
      auto read = [&](int m, int e, int c, uint8_t *dst) { std::memcpy(dst, sx.card_blob(m, e, c), sx.layout(m).stride); };
      const xchg::Result x = xchg::run(sx, L, E, 1000, 77, 6, 16, write, read);
      std::printf("iq_store_host: exchange: %d exchanges (%d double steps, %d on a larger blob, %d takes refused), slots", x.exchanges,
                  x.doubles, x.mixed, x.take_fail);
      for (int m : x.slots) std::printf(" %d", m);
      std::printf("; second thread: %ld calls\n", x.bg_calls);
      CHECK(x.exchanges == 1000 && x.blob_bad == 0, "exchange: %d of %d blobs differ from gather", x.blob_bad, x.exchanges);
      CHECK(x.bytes_bad == 0 && x.count_bad == 0, "exchange: hot bytes changed %d times, hot counts %d times", x.bytes_bad, x.count_bad);
      CHECK(x.free_bad == 0 && x.distinct_bad == 0, "exchange: free count wrong %d times, shared blobs %d times", x.free_bad, x.distinct_bad);
      CHECK(x.guard_bad == 0, "exchange: %d spare_put misuses not refused", x.guard_bad);
      CHECK(x.mixed > 0, "exchange: a slot took a larger spare");
      CHECK(x.bg_bad == 0 && x.bg_calls > 0, "exchange: second thread: %d bad of %ld calls", x.bg_bad, x.bg_calls);
      // drop and prefetch: the pages of an expert leave the page cache and come back (mincore on the map). An expert
      // that no other map of this process touched (the kernel keeps pages that another map still maps): the last id.
      const int m = x.slots[0], e = E - 1;
      CHECK(sx.prefetch(m, e), "prefetch");
      sx.drop(m, e);
      const auto v = sx.cold_view(m, e, 0);
      auto resident = [&](const uint8_t *p, size_t n) {
        const uintptr_t pg = 4096, a = (reinterpret_cast<uintptr_t>(p) + pg - 1) & ~(pg - 1), b = (reinterpret_cast<uintptr_t>(p) + n) & ~(pg - 1);
        std::vector<unsigned char> vec((b - a) / pg);
        if (b <= a || ::mincore(reinterpret_cast<void *>(a), b - a, vec.data()) != 0) return -1;
        int in = 0;
        for (unsigned char q : vec) in += q & 1;
        return in * 100 / static_cast<int>(vec.size());
      };
      const size_t gu = static_cast<size_t>(sx.layout(m).inter_c()) * sx.layout(m).gu_row_bytes();
      const int after_drop = resident(v.gate, gu);
      const bool pf = sx.prefetch(m, e);
      const int after_pf = resident(v.gate, gu);
      std::printf("iq_store_host: drop/prefetch: gate pages in the cache %d %% after drop, %d %% after prefetch\n", after_drop, after_pf);
      CHECK(pf && after_drop <= 10 && after_pf == 100, "drop then prefetch (%d %%, %d %%)", after_drop, after_pf);
      sx.drop(m, e);
      // advise_cold gives the dropped expert to the store's thread and returns at once (test_advise_worker has the thread)
      const uint64_t hd = IqExpertStore::handle(m, e);
      const int first = sx.advise_cold(&hd, 1);
      CHECK(first == 1, "advise_cold: %d experts given to the advise thread", first);
      sx.drop(m, e);
      for (int mm : x.slots)
        for (int ee = 0; ee < 16; ++ee) sx.drop(mm, ee);  // give the page cache back
    }

    // even split (no rank), a smaller budget
    {
      IqExpertStore s2(cfg);
      IqStoreOptions o2;
      o2.model_dir = model_dir;
      o2.hot_bytes_per_card = 64ll << 20;
      o2.populate = false;
      s2.load(o2);
      int lo = E, hi = 0, total = 0, not_low = 0;
      for (int m = 0; m < L; ++m) {
        const int h = s2.hot_count(m);
        lo = std::min(lo, h), hi = std::max(hi, h), total += h;
        for (int e = 0; e < E; ++e) not_low += s2.hot(m, e) != (e < h) ? 1 : 0;
      }
      CHECK(hi - lo <= 1 && total > 0 && not_low == 0 && s2.hot_bytes(0) <= o2.hot_bytes_per_card, "even split: hot %d..%d for each slot, %d lowest-id errors",
            lo, hi, not_low);
      const int m = 8, e = 0, c = 1;  // layer 11 (IQ2_S, IQ4_XS), hot
      const CardBytes want = read_card(slots[m], e, c);
      CHECK(s2.hot(m, e) && same_view(kernels::iq_view(s2.layout(m), s2.card_blob(m, e, c)), slots[m], c, want), "even split: layer 11 blob");
    }

    // a changed shard (other mtime in XIQ.json) is refused (the test's own XIQ.json, changed)
    {
      std::ifstream in(tmp + "/native/XIQ.json");
      std::string j((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
      const size_t p = j.find("\"mtime\": ");
      j.insert(p + 9, "1");
      std::ofstream(tmp + "/native/XIQ.json") << j;
      bool refused = false;
      try {
        IqExpertStore s3(cfg);
        IqStoreOptions o3;
        o3.model_dir = tmp;
        o3.hot_bytes_per_card = 0;
        o3.populate = false;
        s3.load(o3);
      } catch (const std::runtime_error &e) {
        refused = std::string(e.what()).find("changed") != std::string::npos;
      }
      CHECK(refused, "a shard with another mtime is refused");
    }
  } catch (const std::exception &e) {
    std::printf("[FAIL] %s\n", e.what());
    rc = 1;
  }
  std::filesystem::remove_all(tmp);
  std::printf("iq_store_host: %d checks, %d failures\n", g_checks, g_failures);
  return (rc || g_failures) ? 1 : 0;
}
