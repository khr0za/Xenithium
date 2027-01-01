// Xenithium · the GGUF IQ expert store: see include/xenithium/arch/common/iq_expert_store.hpp.
#include "xenithium/arch/common/iq_expert_store.hpp"

#include <fcntl.h>
#if defined(__linux__)
#include <sched.h>
#endif
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#if defined(__x86_64__)
#include <immintrin.h>
#endif

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <thread>

#include "../deepseek41/engram_table.hpp"
#include "xenithium/arch/deepseek41/mxfp4_e8m0_palette.hpp"
#include "xenithium/kernels/moe/iq_compact.hpp"
#include "xenithium/rt/fabric.hpp"
#include "xenithium/util/env.hpp"
#include "xenithium/util/json.hpp"

namespace xenithium::arch::common {

namespace {

using clk = std::chrono::steady_clock;
double secs(clk::time_point t0) { return std::chrono::duration<double>(clk::now() - t0).count(); }

[[noreturn]] void fail(const std::string &what) { throw std::runtime_error("iq expert store: " + what); }

constexpr uint64_t kPage = 4096;
constexpr size_t kStage = 512ull << 20;  // one staging slot of one card (2 slots for each card)
constexpr size_t kChunk = 64ull << 20;   // one copy op

namespace mxgpu = kernels::mxgpu;

// Runs f(i) for i in [0, n) on `threads` threads; rethrows the first error.
template <typename F>
void parallel_for(int64_t n, int threads, F &&f) {
  threads = static_cast<int>(std::max<int64_t>(1, std::min<int64_t>(threads, n)));
  std::atomic<int64_t> next{0};
  std::vector<std::string> err(static_cast<size_t>(threads));
  std::vector<std::thread> th;
  for (int t = 0; t < threads; ++t)
    th.emplace_back([&, t] {
      try {
        for (int64_t i; (i = next.fetch_add(1)) < n;) f(i);
      } catch (const std::exception &e) {
        err[static_cast<size_t>(t)] = e.what();
        next = n;
      }
    });
  for (auto &x : th) x.join();
  for (const auto &e : err)
    if (!e.empty()) throw std::runtime_error(e);
}

// 64-bit hash of a byte range (the same mixing as qwen38::blob_hash); for load checks, not for security.
uint64_t blob_hash(const uint8_t *p, size_t n) {
  uint64_t h = 0x9E3779B97F4A7C15ull ^ n;
  size_t i = 0;
  for (; i + 8 <= n; i += 8) {
    uint64_t w;
    std::memcpy(&w, p + i, 8);
    h = (h ^ (w * 0xBF58476D1CE4E5B9ull)) * 0x94D049BB133111EBull;
    h ^= h >> 29;
  }
  for (; i < n; ++i) h = (h ^ p[i]) * 0x100000001B3ull;
  return h;
}

// The time bound of each copy-engine wait. l0::Queue waits with no bound, so the store polls Queue::done() and throws
// at the bound. XEN_STORE_COPY_WAIT_MS, default 10000 (a staging slot of 512 MiB takes about 25 ms), at most 600000.
double copy_wait_s() {
  static const double s = [] {
    const long long ms = util::env_int("XEN_STORE_COPY_WAIT_MS").value_or(10000);
    return static_cast<double>(std::clamp(ms, 1LL, 600000LL)) / 1000.0;
  }();
  return s;
}

void settle(l0::Queue &q, const char *what) {
  const auto t0 = clk::now();
  while (!q.done()) {
    if (secs(t0) > copy_wait_s()) fail(std::string("copy engine wait passed its bound (XEN_STORE_COPY_WAIT_MS): ") + what);
    std::this_thread::sleep_for(std::chrono::microseconds(50));
  }
}

void add_chunked(std::vector<l0::Queue::CopyOp> &ops, void *dst, const void *src, size_t bytes) {
  for (size_t off = 0; off < bytes; off += kChunk)
    ops.push_back({static_cast<uint8_t *>(dst) + off, static_cast<const uint8_t *>(src) + off, std::min(kChunk, bytes - off)});
}

int64_t json_int(const json::Value *v, const std::string &what) {
  if (v == nullptr || !v->is_number() || !v->is_int()) fail("XIQ.json: " + what + " is not an integer");
  char *end = nullptr;
  const long long x = std::strtoll(v->str.c_str(), &end, 10);
  if (end == nullptr || *end != '\0') fail("XIQ.json: " + what + " is not an integer");
  return x;
}

const std::string &json_str(const json::Value &o, const char *key, const std::string &where) {
  const std::string *s = o.get_string(key);
  if (s == nullptr) fail("XIQ.json: " + where + " has no string \"" + key + "\"");
  return *s;
}

kernels::IqType type_of(const std::string &s) {
  using kernels::IqType;
  static const std::pair<const char *, IqType> names[] = {{"iq2_xxs", IqType::iq2_xxs}, {"iq2_xs", IqType::iq2_xs}, {"iq2_s", IqType::iq2_s},
                                                          {"iq3_xxs", IqType::iq3_xxs}, {"iq3_s", IqType::iq3_s},   {"iq4_xs", IqType::iq4_xs},
                                                          {"iq1_m", IqType::iq1_m},     {"iq1_s", IqType::iq1_s},   {"q6_k", IqType::q6_k},
                                                          {"q4_k", IqType::q4_k}, {"mxfp4", IqType::mxfp4}, {"q3_k", IqType::q3_k}};
  for (const auto &[n, t] : names)
    if (s == n) return t;
  fail("XIQ.json: type \"" + s + "\" has no IQ decoder here");
}

uint64_t ns_since(clk::time_point t0) {
  return static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(clk::now() - t0).count());
}

// MemAvailable of /proc/meminfo in bytes (0 when it cannot be read).
uint64_t mem_available() {
  std::ifstream f("/proc/meminfo");
  std::string k;
  uint64_t v = 0;
  std::string unit;
  while (f >> k >> v >> unit)
    if (k == "MemAvailable:") return v * 1024;
  return 0;
}

uint64_t cgroup_room() {
  std::ifstream f("/proc/self/cgroup");
  std::string line, path;
  while (std::getline(f, line))
    if (line.rfind("0::", 0) == 0) path = line.substr(3);
  return path.empty() ? std::numeric_limits<uint64_t>::max() : iq_cgroup_room("/sys/fs/cgroup", path);
}

// Drop only whole pages inside this range. A neighboring expert may share a boundary page.
void discard_pages(uint8_t *map, int fd, uint64_t offset, uint64_t bytes) {
  const uint64_t lo = (offset + kPage - 1) & ~(kPage - 1), hi = (offset + bytes) & ~(kPage - 1);
  if (hi <= lo) return;
  ::madvise(map + lo, hi - lo, MADV_DONTNEED);
  ::posix_fadvise(fd, static_cast<off_t>(lo), static_cast<off_t>(hi - lo), POSIX_FADV_DONTNEED);
}

// The card parts of one expert, cut from the expert's full tensor data (src = the expert's first byte in the tensor).
void cut_gu(const kernels::IqBlobLayout &l, int card, const uint8_t *src, uint8_t *dst) {
  const size_t n = static_cast<size_t>(l.inter_c()) * l.gu_row_bytes();
  src += static_cast<size_t>(card) * n;
  if (l.mx_gu) mxgpu::pack(src, l.gu_row_bytes(), l.inter_c(), l.hidden / 32, dst, l.up - l.gate);
  else std::memcpy(dst, src, n);
}
// The full slab can store the native GGUF blocks by card. Only GPU blobs use the palette.
void cut_dn(const kernels::IqBlobLayout &l, int card, const uint8_t *src, uint8_t *dst, bool by_card = false) {
  const size_t row = static_cast<size_t>(l.device_dn_row_bytes());
  const size_t stride = by_card ? l.dn_row_bytes() : l.inter / 256 * kernels::iq_block_bytes(l.dn);
  src += by_card ? static_cast<size_t>(card) * l.hidden * stride : l.dn_byte_offset(card);
  if (l.mx_dn) mxgpu::pack(src, stride, l.hidden, l.dn_nb(), dst, l.bytes - l.down);
  else if (by_card) std::memcpy(dst, src, stride * l.hidden);
  else
    for (int n = 0; n < l.hidden; ++n)
      kernels::iq_pack_down_row(l, card, src + n * stride, dst + n * row);
}
// The inverse of cut_gu and cut_dn: one card's part of an expert back to its place in the expert's full tensor data.
// The parts of all cards cover every byte (cards x inter_c = inter; the cards' down super-blocks are next to each other
// or share a block). Compact shards contribute disjoint bit planes to a shared block.
void uncut_gu(const kernels::IqBlobLayout &l, int card, const uint8_t *src, uint8_t *dst) {
  const size_t n = static_cast<size_t>(l.inter_c()) * l.gu_row_bytes();
  dst += static_cast<size_t>(card) * n;
  if (l.mx_gu) mxgpu::unpack(src, l.inter_c(), l.hidden / 32, dst, l.gu_row_bytes());
  else std::memcpy(dst, src, n);
}
void uncut_dn(const kernels::IqBlobLayout &l, int card, const uint8_t *src, uint8_t *dst, bool by_card) {
  const size_t row = static_cast<size_t>(l.device_dn_row_bytes());
  const size_t stride = by_card ? l.dn_row_bytes() : l.inter / 256 * kernels::iq_block_bytes(l.dn);
  // back_fill visits cards in order. Initialize the output before merging shared bytes.
  if (l.compact_dn && card == 0) std::memset(dst, 0, stride * l.hidden);
  dst += by_card ? static_cast<size_t>(card) * l.hidden * stride : l.dn_byte_offset(card);
  if (l.mx_dn) mxgpu::unpack(src, l.hidden, l.dn_nb(), dst, stride);
  else if (by_card) std::memcpy(dst, src, stride * l.hidden);
  else
    for (int n = 0; n < l.hidden; ++n)
      kernels::iq_unpack_down_row(l, src + n * row, dst + n * stride);
}
// The full slab's packed down data (XEN_IQ_DN_PACK, full_setup): an expert's down data from the GGUF order
// [output row][card] to [card][output row], in place (one element = one card's dn_row_bytes of one row; the cards' parts
// tile the row). Each element goes straight to its place, round the cycles of the transposition: no second copy of the
// data (a bit for each element and one element of scratch).
void pack_dn(const kernels::IqBlobLayout &l, uint8_t *d) {
  const size_t row = static_cast<size_t>(l.dn_row_bytes()), R = static_cast<size_t>(l.hidden), C = static_cast<size_t>(l.cards), n = R * C;
  std::vector<uint64_t> seen((n + 63) / 64, 0);
  std::vector<uint8_t> a(row);
  for (size_t i = 0; i < n; ++i) {
    if ((seen[i / 64] >> (i % 64)) & 1u) continue;
    std::memcpy(a.data(), d + i * row, row);
    for (size_t j = i;;) {  // the element in `a` came from place j = row j / C, card j % C
      const size_t to = j % C * R + j / C;
      seen[to / 64] |= 1ull << (to % 64);
      if (to == i) {
        std::memcpy(d + i * row, a.data(), row);
        break;
      }
      std::swap_ranges(a.begin(), a.end(), d + to * row);
      j = to;
    }
  }
}
// Zero the bytes of a card blob that no section covers (the 64-byte gaps, the tail up to the stride).
void zero_pad(const kernels::IqBlobLayout &l, uint8_t *blob) {
  if (!l.mx_gu) {  // pack() already zeros the unused bytes inside a palette section
    const size_t gu = static_cast<size_t>(l.inter_c()) * l.gu_row_bytes();
    std::memset(blob + l.gate + gu, 0, l.up - (l.gate + gu));
    std::memset(blob + l.up + gu, 0, l.down - (l.up + gu));
  }
  std::memset(blob + l.bytes, 0, l.stride - l.bytes);
}

}  // namespace

uint64_t iq_cgroup_room(const std::string &root, const std::string &path) {
  constexpr uint64_t none = std::numeric_limits<uint64_t>::max();
  const auto rd = [](const std::string &d, const char *name) -> uint64_t {
    std::ifstream g(d + name);
    std::string s;
    if (!(g >> s) || s == "max") return none;
    char *end = nullptr;
    const unsigned long long v = std::strtoull(s.c_str(), &end, 10);
    return end != nullptr && *end == '\0' ? v : none;
  };
  // The file pages on the cgroup's LRU lists, from memory.stat (hierarchical: the descendants' pages count; shmem is on
  // neither list); 0 when it cannot be read.
  struct FilePages {
    uint64_t inactive = 0, active = 0;
  };
  const auto file_pages = [](const std::string &d) {
    FilePages f;
    std::ifstream g(d + "memory.stat");
    std::string k;
    uint64_t v = 0;
    while (g >> k >> v) {
      if (k == "inactive_file") f.inactive = v;
      if (k == "active_file") f.active = v;
    }
    return f;
  };
  uint64_t room = none, own_active = 0;
  bool own = true;  // the first level is the process's cgroup
  for (std::string p = path;;) {
    const std::string d = root + p + (p.empty() || p.back() != '/' ? "/" : "");
    const uint64_t lim = std::min(rd(d, "memory.high"), rd(d, "memory.max")), cur = rd(d, "memory.current");
    const FilePages f = file_pages(d);
    if (lim != none && cur != none) {
      // Page cache the kernel reclaims before the limit takes pages in use. In this cgroup: its inactive file pages (read
      // once: the load's reads of the hot experts, a warm read not used yet). In an ancestor: every file page outside
      // this cgroup's active ones (an exited sibling scope leaves its page cache, active pages too, charged to the
      // slice). This cgroup's active file pages count at every level: they are the cold experts in use.
      const uint64_t cache = own ? f.inactive : f.inactive + f.active - std::min(f.active, own_active);
      const uint64_t used = cur - std::min(cur, cache);
      room = std::min(room, lim > used ? lim - used : 0);
    }
    if (own) own_active = f.active, own = false;
    const size_t k = p.find_last_of('/');
    if (p.empty() || p == "/" || k == std::string::npos) break;
    p.resize(k);
  }
  return room;
}

IqAdviseWorker::IqAdviseWorker(Run run) : run_(std::move(run)) {
  next_.reserve(512);
  thread_ = std::thread([this] {
    std::vector<uint64_t> list;
    list.reserve(512);
    std::unique_lock<std::mutex> lk(mu_);
    for (;;) {
      cv_.wait(lk, [this] { return stop_ || !next_.empty(); });
      if (stop_) return;
      list.swap(next_);
      next_.clear();
      lk.unlock();
      run_(list.data(), static_cast<int>(list.size()));
      lk.lock();
    }
  });
}

IqAdviseWorker::~IqAdviseWorker() {
  {
    std::lock_guard<std::mutex> lk(mu_);
    stop_ = true;
  }
  cv_.notify_one();
  thread_.join();
}

bool IqAdviseWorker::post(const uint64_t *handles, int n) {
  if (n < 1) return false;
  {
    std::unique_lock<std::mutex> lk(mu_, std::try_to_lock);
    if (!lk) return false;  // the thread or another poster holds it for a list copy: drop, do not wait
    next_.assign(handles, handles + n);
  }
  cv_.notify_one();
  return true;
}

static std::vector<size_t> hot_order(const std::vector<size_t> &blob_bytes, int experts, int cards, int64_t budget,
                                     const std::vector<double> *rank, int first, int end, std::vector<double> &scores,
                                     int gap_first = 0, int gap_end = 0) {
  const int L = static_cast<int>(blob_bytes.size());
  if (!end) end = L;
  if (first < 0 || first > end || end > L) fail("bad MoE slot range");
  uint64_t cap = budget < 0 ? std::numeric_limits<uint64_t>::max() : static_cast<uint64_t>(budget);
  if (rank) {
    if (rank->size() != blob_bytes.size() * experts)
      fail("route counts must be [" + std::to_string(L) + "][" + std::to_string(experts) + "]");
    return iq_ranked_hot(blob_bytes, experts, cards, cap, *rank, first, end, scores, gap_first, gap_end);
  }
  // Without a profile split the budget evenly, lowest expert IDs first.
  std::vector<size_t> order;
  for (int e = 0; e < experts; ++e)
    for (int m = first; m < end; ++m) {
      if (gap_first <= m && m < gap_end) continue;
      const size_t bytes = blob_bytes[static_cast<size_t>(m)];
      if (bytes > cap) return order;
      cap -= bytes;
      order.push_back(static_cast<size_t>(m) * experts + e);
    }
  return order;
}

std::vector<uint8_t> iq_hot_set(const std::vector<size_t> &blob_bytes, int experts, int cards, int64_t budget,
                                const std::vector<double> *rank, int first, int end) {
  std::vector<double> scores;
  std::vector<uint8_t> hot(blob_bytes.size() * experts, 0);
  for (size_t i : hot_order(blob_bytes, experts, cards, budget, rank, first, end, scores)) hot[i] = 1;
  return hot;
}

std::vector<IqCopy> iq_copy_ops(const std::vector<IqCopyBlob> &blobs, size_t chunk) {
  if (chunk == 0) fail("iq_copy_ops: chunk 0");
  std::vector<IqCopy> ops;
  auto flush = [&](uint8_t *dst, const uint8_t *src, size_t bytes) {
    for (size_t off = 0; off < bytes; off += chunk) ops.push_back({dst + off, src + off, std::min(chunk, bytes - off)});
  };
  size_t i = 0;
  while (i < blobs.size()) {
    const IqCopyBlob &a = blobs[i];
    size_t run = a.bytes, k = i + 1;
    for (; k < blobs.size(); ++k) {
      const IqCopyBlob &b = blobs[k];
      if (b.alloc != a.alloc || b.dst != a.dst + run || b.src != a.src + run) break;
      run += b.bytes;
    }
    flush(a.dst, a.src, run);
    i = k;
  }
  return ops;
}

IqAdviseEnd iq_advise_ranges(const std::vector<IqFileRange> &ranges, uint64_t max_bytes, uint64_t min_avail, const std::atomic<bool> &stop,
                             std::atomic<uint64_t> &advised) {
  constexpr uint64_t kCall = 128ull << 10, kCheck = 1ull << 30;  // one WILLNEED call; bytes between two MemAvailable reads
  uint64_t done = 0, checked = 0;
  for (const IqFileRange &r : ranges) {
    if (r.bytes == 0) continue;
    const uint64_t hi = (r.offset + r.bytes + kPage - 1) & ~(kPage - 1);
    for (uint64_t a = r.offset & ~(kPage - 1); a < hi;) {
      if (stop.load(std::memory_order_relaxed)) return IqAdviseEnd::stopped;
      const uint64_t n = std::min(std::min(kCall, hi - a), (max_bytes - done) & ~(kPage - 1));
      if (n == 0) return IqAdviseEnd::bound;
      (void)::posix_fadvise(r.fd, static_cast<off_t>(a), static_cast<off_t>(n), POSIX_FADV_WILLNEED);
      a += n;
      done += n;
      advised.store(done, std::memory_order_relaxed);
      if (min_avail > 0 && done - checked >= kCheck) {
        checked = done;
        if (mem_available() < min_avail) return IqAdviseEnd::low_memory;
      }
    }
  }
  return IqAdviseEnd::all;
}

IqExpertStore::IqExpertStore(Fabric &fab, const IqStoreConfig &cfg) : fab_(&fab), cfg_(cfg), cards_(static_cast<int>(fab.size())) {
  if (cards_ != cfg.cards) fail("the fabric has " + std::to_string(cards_) + " cards, the config " + std::to_string(cfg.cards));
}

IqExpertStore::IqExpertStore(const IqStoreConfig &cfg) : cfg_(cfg), cards_(cfg.cards) {}

IqExpertStore::~IqExpertStore() { release_all(); }

void IqExpertStore::release_all() {
  stop_warm();
  direct_stop();        // after the warm read (it feeds the readers), before the shard fds close
  if (dfull_) std::fprintf(stderr, "iq store: at exit: %s\n", full_line().c_str());
  if (slab_ != nullptr) ::munmap(slab_, slab_bytes_);
  slab_ = nullptr;
  stop_cold_prewarm();  // before the shard fds close
  advise_.reset();      // also before: its thread advises on those fds
  if (fab_ != nullptr)
    for (int c = 0; c < cards_; ++c) try {
        settle(fab_->copy(static_cast<size_t>(c)), "store teardown");
      } catch (const std::exception &e) {
        std::fprintf(stderr, "%s\n", e.what());
      }
  for (auto *p : dev_)
    if (p != nullptr) fab_ != nullptr ? fab_->release(p) : std::free(p);
  dev_.clear();
  for (auto &sp : spare_pools_)
    for (auto *p : sp.base)
      if (p != nullptr) fab_ != nullptr ? fab_->release(p) : std::free(p);
  spare_pools_.clear();
  free_.clear();
  for (auto &s : shards_) {
    if (s.map != nullptr) ::munmap(s.map, s.size);
    if (s.fd >= 0) ::close(s.fd);
    if (s.fd_direct >= 0) ::close(s.fd_direct);
    s.map = nullptr;
    s.fd = s.fd_direct = -1;
  }
}

void IqExpertStore::read_manifest(const std::string &path) {
  std::ifstream f(path, std::ios::binary);
  if (!f) fail("cannot read " + path);
  const std::string text((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
  json::Value v;
  std::string err;
  if (!json::parse(text, v, &err) || !v.is_object()) fail(path + ": " + (err.empty() ? "not a JSON object" : err));
  const std::string *fmt = v.get_string("format");
  if (fmt == nullptr || *fmt != "XIQ1") fail(path + ": format is not XIQ1");
  auto want = [&](const char *k, int x) {
    const int64_t got = json_int(v.get(k), k);
    if (got != x) fail(path + ": " + k + " = " + std::to_string(got) + ", the config has " + std::to_string(x));
  };
  want("hidden", cfg_.hidden);
  want("inter", cfg_.inter);
  want("experts", cfg_.experts);
  want("first_layer", cfg_.first_layer);
  // An inter_c of 1,152 (4.5 super-blocks, DeepSeek-V4.1-Flash) is allowed on 2 cards (each card then takes 5 whole down
  // super-blocks), and one of 576 on 4 cards (3 super-blocks)
  if (cfg_.hidden % 256 != 0 || !kernels::iq_tp_split_ok(cfg_.inter, cards_))
    fail("needs hidden % 256 == 0, inter % 256 == 0, and inter / cards % 256 == 0 (or 128 on 2 cards, 64 or 128 on 4 cards)");

  const json::Value *sh = v.get_array("shards");
  if (sh == nullptr || sh->arr.empty()) fail(path + ": no shards");
  for (const auto &s : sh->arr) {
    if (!s.is_object()) fail(path + ": a shard is not an object");
    Shard d;
    d.path = json_str(s, "file", "a shard");
    d.size = static_cast<uint64_t>(json_int(s.get("size"), d.path + " size"));
    d.mtime = json_int(s.get("mtime"), d.path + " mtime");
    shards_.push_back(std::move(d));
  }
  auto shard_of = [&](const std::string &file) {
    for (size_t i = 0; i < shards_.size(); ++i)
      if (shards_[i].path == file) return static_cast<int>(i);
    fail(path + ": " + file + " is not in the shard list");
  };

  const json::Value *ls = v.get_array("layers");
  if (ls == nullptr || static_cast<int>(ls->arr.size()) != cfg_.layers)
    fail(path + ": wants " + std::to_string(cfg_.layers) + " layers entries");
  slots_.assign(static_cast<size_t>(cfg_.layers), Slot{});
  std::vector<uint8_t> seen(static_cast<size_t>(cfg_.layers), 0);
  for (const auto &o : ls->arr) {
    if (!o.is_object()) fail(path + ": a layers entry is not an object");
    const int64_t m = json_int(o.get("m"), "m");
    if (m < 0 || m >= cfg_.layers || seen[static_cast<size_t>(m)]) fail(path + ": bad or repeated m " + std::to_string(m));
    seen[static_cast<size_t>(m)] = 1;
    const std::string where = "m " + std::to_string(m);
    if (json_int(o.get("layer"), where + " layer") != cfg_.first_layer + m) fail(path + ": " + where + " is not layer first_layer + m");
    Slot &s = slots_[static_cast<size_t>(m)];
    s.lay = kernels::iq_tp_layout(cfg_.hidden, cfg_.inter, cards_, type_of(json_str(o, "gu", where)), type_of(json_str(o, "dn", where)), true);
    if (!kernels::iq_tp_down_runs(s.lay))
      fail(path + ": " + where + ": down type " + json_str(o, "dn", where) + " has no kernel for " + std::to_string(s.lay.dn_nb()) +
           " super-blocks per card row (" + std::to_string(cards_) + " cards); iq4_xs, q4_k and q6_k down run this model on 4 cards");
    s.gu_expert = static_cast<uint64_t>(cfg_.inter) * s.lay.gu_row_bytes();
    s.dn_expert = static_cast<uint64_t>(cfg_.hidden) * (cfg_.inter / 256) * kernels::iq_block_bytes(s.lay.dn);
    auto part = [&](const char *name, uint64_t per_expert) {
      const json::Value *p = o.get_object(name);
      if (p == nullptr) fail(path + ": " + where + " has no " + name);
      Part r;
      r.shard = shard_of(json_str(*p, "file", where + " " + name));
      r.offset = static_cast<uint64_t>(json_int(p->get("offset"), where + " " + name + " offset"));
      r.bytes = static_cast<uint64_t>(json_int(p->get("bytes"), where + " " + name + " bytes"));
      if (r.bytes != per_expert * cfg_.experts)
        fail(path + ": " + where + " " + name + " has " + std::to_string(r.bytes) + " bytes, the types give " + std::to_string(per_expert * cfg_.experts));
      if (r.offset + r.bytes > shards_[static_cast<size_t>(r.shard)].size) fail(path + ": " + where + " " + name + " ends after its shard");
      return r;
    };
    s.gate = part("gate", s.gu_expert);
    s.up = part("up", s.gu_expert);
    s.down = part("down", s.dn_expert);
  }
}

void IqExpertStore::open_shards() {
  for (auto &s : shards_) {
    struct stat st {};
    if (::stat(s.path.c_str(), &st) != 0) fail("cannot stat " + s.path);
    if (static_cast<uint64_t>(st.st_size) != s.size || static_cast<int64_t>(st.st_mtime) != s.mtime)
      fail(s.path + " changed: size " + std::to_string(st.st_size) + " mtime " + std::to_string(st.st_mtime) + ", XIQ.json has size " +
           std::to_string(s.size) + " mtime " + std::to_string(s.mtime) + " (pack the model again)");
    s.fd = ::open(s.path.c_str(), O_RDONLY | O_CLOEXEC);
    if (s.fd < 0) fail("cannot open " + s.path);
    s.fd_direct = ::open(s.path.c_str(), O_RDONLY | O_DIRECT | O_CLOEXEC);  // -1: buffered reads (then the pages are dropped)
    void *p = ::mmap(nullptr, s.size, PROT_READ, MAP_SHARED, s.fd, 0);
    if (p == MAP_FAILED) fail("cannot map " + s.path);
    s.map = static_cast<uint8_t *>(p);
    s.mincore_ok = st.st_uid == ::geteuid() || ::access(s.path.c_str(), W_OK) == 0;
    stats_.mapped_bytes += s.size;
  }
}

bool IqExpertStore::native_mx_stage() const {
  return (cards_ == 8 || cards_ == 4) && cfg_.hidden == 5120 && cfg_.inter == 2304 &&
         std::all_of(own_.begin(), own_.end(), [&](int m) {
           const auto &lay = slots_[static_cast<size_t>(m)].lay;
           return lay.gu == kernels::IqType::mxfp4 && lay.dn == kernels::IqType::mxfp4 && !lay.h_pad;
         });
}

void IqExpertStore::load(const IqStoreOptions &opt) {
  if (loaded_ || !slots_.empty()) fail("load() runs once");
  const auto t_all = clk::now();
  stats_ = {};
  const int L = cfg_.layers, E = cfg_.experts;
  first_ = opt.first_layer;
  end_ = opt.end_layer ? opt.end_layer : L;
  gap_first_ = opt.gap_first, gap_end_ = opt.gap_end;
  if (first_ < 0 || first_ >= end_ || end_ > L) fail("bad MoE slot range");
  if (gap_first_ != gap_end_ && (gap_first_ <= first_ || gap_end_ <= gap_first_ || gap_end_ >= end_)) fail("bad MoE slot gap");
  for (int m = first_; m < end_; ++m)
    if (m < gap_first_ || m >= gap_end_) own_.push_back(m);
  read_manifest(opt.model_dir + "/native/XIQ.json");
  open_shards();
  std::vector<size_t> mx_saved(static_cast<size_t>(L));
  // Placement and live exchange use a common stride per layer. Include
  // every possible incoming expert, including groups that need raw scales.
  if (cfg_.hidden == 5120 && cfg_.inter == 2304 && (cards_ == 4 || cards_ == 8)) {
    parallel_for(static_cast<int64_t>(own_.size()), std::min(opt.threads, 8), [&](int64_t i) {
      const size_t slot = static_cast<size_t>(own_[static_cast<size_t>(i)]);
      Slot &s = slots_[slot];
      auto &l = s.lay;
      const auto measure = [&](const Part &part, bool down) {
        const Shard &sh = shards_[static_cast<size_t>(part.shard)];
        const int rows = down ? l.hidden : l.inter_c(), blocks = down ? l.dn_nb() : l.hidden / 32;
        const size_t bytes = down ? s.dn_expert : s.gu_expert;
        const size_t stride = down ? bytes / l.hidden : l.gu_row_bytes();
        size_t capacity = 0;
        for (int e = 0; e < E; ++e) {
          const uint64_t offset = part.offset + e * bytes;
          for (int c = 0; c < cards_; ++c) {
            const uint8_t *src = sh.map + offset + (down ? l.dn_byte_offset(c) : c * (bytes / cards_));
            capacity = std::max(capacity, mxgpu::measure(src, stride, rows, blocks));
          }
          discard_pages(sh.map, sh.fd, offset, bytes);
          if (capacity >= bytes / cards_) break;  // the native section already fits at least as well
        }
        return capacity;
      };
      const bool gu = l.gu == kernels::IqType::mxfp4, dn = l.dn == kernels::IqType::mxfp4;
      if (!gu && !dn) return;
      const size_t max_gu = gu ? std::max(measure(s.gate, false), measure(s.up, false)) : 0;
      const size_t original = l.stride;
      mxgpu::configure(l, max_gu, dn ? measure(s.down, true) : 0);
      mx_saved[slot] = (original - l.stride) * cards_;
    });
  }
  advised_ms_ = std::make_unique<std::atomic<uint64_t>[]>(static_cast<size_t>(L) * E);

  // ---- placement ----
  std::vector<size_t> bb(static_cast<size_t>(L));
  for (int m = 0; m < L; ++m) bb[static_cast<size_t>(m)] = slots_[static_cast<size_t>(m)].lay.stride;
  // live exchange: `spares` free blobs of each distinct blob size, out of the hot budget
  std::vector<size_t> sizes;
  for (const int m : own_) sizes.push_back(bb[static_cast<size_t>(m)]);
  std::sort(sizes.begin(), sizes.end());
  sizes.erase(std::unique(sizes.begin(), sizes.end()), sizes.end());
  if (opt.spares < 0) fail("spares < 0");
  int64_t budget = opt.hot_bytes_per_card;
  // Every expert fits: no exchange can run, and spares could push experts off the cards.
  int64_t all_bytes = 0;
  for (const int m : own_) all_bytes += static_cast<int64_t>(E) * static_cast<int64_t>(bb[static_cast<size_t>(m)]);
  const int spares = budget >= 0 && all_bytes <= budget ? 0 : opt.spares;
  if (spares > 0) {
    int64_t spare_bytes = 0;
    for (const size_t z : sizes) spare_bytes += static_cast<int64_t>(spares) * static_cast<int64_t>(z);
    if (budget >= 0 && budget < spare_bytes)
      fail("hot budget " + std::to_string(budget) + " B is smaller than the spares (" + std::to_string(spare_bytes) + " B)");
    if (budget >= 0) budget -= spare_bytes;
    stats_.spare_bytes = spare_bytes;
  }
  is_hot_.assign(static_cast<size_t>(L) * E, 0);
  hot_.assign(static_cast<size_t>(L), 0);
  slot_.assign(is_hot_.size(), -1);
  // Only the initial layout uses these slots. Live exchange updates loc_ by expert ID.
  uint64_t room = budget < 0 ? std::numeric_limits<uint64_t>::max() : static_cast<uint64_t>(budget);
  auto place = [&](size_t i) {
    is_hot_[i] = 1;
    slot_[i] = hot_[i / E]++;
    room -= bb[i / E];
  };
  if (!place_late_cold(bb, budget, opt.rank, place))
    for (size_t i : hot_order(bb, E, cards_, budget, opt.rank, first_, end_, order_key_, gap_first_, gap_end_)) place(i);
  // A raw-scale layer can stop the prefix while a smaller palette blob
  // still fits. Spend only this stage's remainder, after exchange spares.
  if (opt.rank && budget >= 0 && sizes.size() > 1 && native_mx_stage()) {
    while (room >= sizes.front()) {
      const size_t i = iq_best_cold(bb, E, first_, end_, room, order_key_, is_hot_, gap_first_, gap_end_);
      if (i == is_hot_.size()) break;
      place(i);
    }
  }

  // ---- memory for the hot blobs: one allocation for each (card, slot) ----
  const auto t_alloc = clk::now();
  dev_.assign(static_cast<size_t>(cards_) * L, nullptr);
  for (int c = 0; c < cards_; ++c)
    for (int m = 0; m < L; ++m) {
      const size_t n = static_cast<size_t>(hot_[static_cast<size_t>(m)]) * bb[static_cast<size_t>(m)];
      if (n == 0) continue;
      void *p = fab_ != nullptr ? fab_->alloc(static_cast<size_t>(c), n) : std::aligned_alloc(kPage, n);
      if (p == nullptr) fail("cannot allocate " + std::to_string(n) + " bytes of hot blobs");
      dev_[static_cast<size_t>(c) * L + m] = static_cast<uint8_t *>(p);
    }
  alloc_n_ = hot_;
  if (spares > 0)
    for (const size_t z : sizes) {
      SparePool sp;
      sp.stride = z;
      sp.count = spares;
      const size_t n = static_cast<size_t>(spares) * z;
      for (int c = 0; c < cards_; ++c) {
        void *p = fab_ != nullptr ? fab_->alloc(static_cast<size_t>(c), n) : std::aligned_alloc(kPage, n);
        if (p == nullptr) fail("cannot allocate " + std::to_string(n) + " bytes of spare blobs");
        sp.base.push_back(static_cast<uint8_t *>(p));
      }
      spare_pools_.push_back(std::move(sp));
      const SparePool &q = spare_pools_.back();
      for (int i = 0; i < q.count; ++i) {
        FreeBlob f;
        f.stride = z;
        for (int c = 0; c < cards_; ++c) f.p.push_back(q.base[static_cast<size_t>(c)] + static_cast<size_t>(i) * z);
        free_.push_back(std::move(f));
      }
    }
  stats_.alloc_s = secs(t_alloc);
  loc_.assign(static_cast<size_t>(cards_) * L * E, nullptr);
  for (int c = 0; c < cards_; ++c)
    for (int m = 0; m < L; ++m)
      for (int e = 0; e < E; ++e)
        if (is_hot_[key(m, e)])
          loc_[loc_idx(c, m, e)] = dev_[static_cast<size_t>(c) * L + m] + static_cast<size_t>(slot_[key(m, e)]) * bb[static_cast<size_t>(m)];
  if (opt.hash) hash_.assign(is_hot_.size() * cards_, 0);

  const auto t_g = clk::now();
  gather_hot(opt);
  stats_.gather_s = secs(t_g);
  for (const int m : own_) {
    const Slot &s = slots_[static_cast<size_t>(m)];
    stats_.cold_bytes += static_cast<uint64_t>(E - hot_[static_cast<size_t>(m)]) * (2 * s.gu_expert + s.dn_expert);
    stats_.mx_hot_saved_bytes += mx_saved[m] * hot_[m];
    stats_.mx_all_saved_bytes += mx_saved[m] * E;
  }
  if (stats_.mx_all_saved_bytes)
    std::fprintf(stderr, "iq store: MXFP4 palette TP%d slots [%d,%d) saves %llu B at current placement, %llu B at full residency\n",
                 cards_, first_, end_, static_cast<unsigned long long>(stats_.mx_hot_saved_bytes),
                 static_cast<unsigned long long>(stats_.mx_all_saved_bytes));
  if (opt.populate) {
    const auto t_p = clk::now();
    populate_cold(opt);
    stats_.populate_s = secs(t_p);
  }
  loaded_ = true;
  if (opt.direct_lru) direct_setup(opt);
  if (opt.direct_full && !direct_ && !opt.populate) {  // no direct cache came up: the page cache holds the cold experts
    const auto t_p = clk::now();
    populate_cold(opt);
    stats_.populate_s = secs(t_p);
  }
  if (dfull_ && !needs_pin() && advise_cold_max() > 0) {
    cold_seed_.assign(L, -1);
    if (opt.rank) {
      for (const int m : own_) {
        const size_t i = iq_best_cold(bb, E, m, m + 1, bb[m], order_key_, is_hot_);
        if (i < is_hot_.size() && order_key_[i] > 0) cold_seed_[m] = static_cast<int>(i % E);
      }
    }
    cold_lanes_.resize(cards_);
    for (int c = 0; c < cards_; ++c) {
      auto &lane = cold_lanes_[c];
      lane.store = this;
      lane.card = c;
      lane.predictor.init(first_, end_, E);
    }
  }
  stats_.load_s = secs(t_all);
  if (!direct_) advise_ = std::make_unique<IqAdviseWorker>([this](const uint64_t *handles, int n) { advise_cold_now(handles, n); });
  if (dfull_) return;  // every cold expert is in the slab
  if (opt.warm_gib > 0) start_warm(opt);
  else if (opt.direct_full && direct_) {  // the full slab did not fit: the cache of slots, warm as deepseek41's
    IqStoreOptions w = opt;
    w.warm_gib = 1e9;  // the read's own bound: 80 % of the slots
    start_warm(w);
  }
}

std::vector<size_t> IqExpertStore::cold_keys() const {
  std::vector<size_t> cold;
  for (const int m : own_)
    for (size_t i = key(m, 0); i < key(m + 1, 0); ++i)
      if (!is_hot_[i]) cold.push_back(i);
  if (!order_key_.empty())
    std::stable_sort(cold.begin(), cold.end(), [&](size_t a, size_t b) { return order_key_[a] > order_key_[b]; });
  return cold;
}

// The cold experts (as at load), best rank first (else by m, expert), read into the page cache by warm_threads threads,
// each taking the next whole expert, until warm_gib (or min(MemAvailable, cgroup room) - 4 GiB) is taken.
void IqExpertStore::start_warm(const IqStoreOptions &opt) {
  auto cold = cold_keys();
  if (!order_key_.empty()) {
    // The read ends at the first expert that the route counts never picked (XEN_WARM_ZERO_COUNT=1: it goes on, as
    // before). core5, v3: 1,140 such experts took 25 GB, and the cgroup's limit then dropped the experts in use.
    if (!util::env_is_one("XEN_WARM_ZERO_COUNT"))
      cold.erase(std::find_if(cold.begin(), cold.end(), [&](size_t i) { return !(order_key_[i] > 0); }), cold.end());
  }
  const uint64_t avail = std::min(mem_available(), cgroup_room()), keep = 4ull << 30;
  // Direct cache: the slab has its memory bound already; the read fills at most 80 % of the slots, so a session's first
  // misses find free slots and evict no warm expert.
  const uint64_t budget = std::min(static_cast<uint64_t>(opt.warm_gib * static_cast<double>(1ull << 30)),
                                   direct_ ? std::numeric_limits<uint64_t>::max() : avail > keep ? avail - keep : 0);
  const size_t cap = direct_ ? static_cast<size_t>(dslots_n_) * 4 / 5 : cold.size();
  auto list = std::make_shared<std::vector<size_t>>();
  uint64_t total = 0;
  for (const size_t i : cold) {
    const Slot &s = slots_[i / static_cast<size_t>(cfg_.experts)];
    const uint64_t n = 2 * s.gu_expert + s.dn_expert;
    if (list->size() >= cap || total + n > budget) break;
    total += n;
    list->push_back(i);
  }
  if (direct_) {
    warm_stop_ = false;
    warm_left_ = 1;
    warm_.emplace_back([this, list] { warm_direct(list); });
    return;
  }
  const int threads = std::max(1, std::min<int>(opt.warm_threads, static_cast<int>(list->size())));
  auto next = std::make_shared<std::atomic<size_t>>(0);
  const auto t0 = clk::now();
  warm_stop_ = false;
  warm_left_ = threads;
  for (int t = 0; t < threads; ++t)
    warm_.emplace_back([this, list, next, t0] {
      for (size_t k;;) {
        while (!warm_stop_ && std::chrono::duration_cast<std::chrono::nanoseconds>(clk::now().time_since_epoch()).count() <
                                  warm_hold_ns_.load(std::memory_order_relaxed))
          std::this_thread::sleep_for(std::chrono::milliseconds(2));
        if (warm_stop_ || (k = next->fetch_add(1)) >= list->size()) break;
        const size_t i = (*list)[k];
        const int m = static_cast<int>(i / static_cast<size_t>(cfg_.experts)), e = static_cast<int>(i % static_cast<size_t>(cfg_.experts));
        const Slot &s = slots_[static_cast<size_t>(m)];
        if (!read_ahead(m, e)) ++warm_errors_;
        warm_bytes_ += 2 * s.gu_expert + s.dn_expert;
        warm_ns_ = ns_since(t0);
      }
      --warm_left_;
    });
}

void IqExpertStore::hold_warm(double ms) {
  const int64_t now = std::chrono::duration_cast<std::chrono::nanoseconds>(clk::now().time_since_epoch()).count();
  warm_hold_ns_.store(now + static_cast<int64_t>(ms * 1e6), std::memory_order_relaxed);
}

// The warm read into the direct cache: one feeder for the readers. It takes free slots only and keeps at most one job for
// each reader in the warm queue, so a pin that finds its expert there waits for few reads.
void IqExpertStore::warm_direct(std::shared_ptr<std::vector<size_t>> list) {
  const auto t0 = clk::now();
  for (const size_t k : *list) {
    while (!warm_stop_ && std::chrono::duration_cast<std::chrono::nanoseconds>(clk::now().time_since_epoch()).count() <
                              warm_hold_ns_.load(std::memory_order_relaxed))
      std::this_thread::sleep_for(std::chrono::milliseconds(2));
    std::unique_lock<std::mutex> lk(dmu_);
    ddone_cv_.wait(lk, [&] { return warm_stop_ || dwarm_out_ < dreaders_n_; });
    if (warm_stop_) break;
    if (dslot_of_[k] >= 0) continue;  // a pin read it first
    if (direct_insert(k, DirectUse::warm, false) < 0) break;  // the pins took the free slots
  }
  uint64_t experts = 0;
  size_t free_slots = 0;
  {
    std::unique_lock<std::mutex> lk(dmu_);
    ddone_cv_.wait(lk, [&] { return warm_stop_ || dwarm_out_ == 0; });
    experts = dwarm_experts_, free_slots = dfree_.size();
  }
  warm_ns_ = ns_since(t0);
  const double sec = static_cast<double>(warm_ns_.load()) * 1e-9, bytes = static_cast<double>(warm_bytes_.load());
  std::fprintf(stderr, "iq store: direct cache: warm read %llu of %zu experts, %.2f GiB in %.1f s (%.0f MB/s), %zu of %d slots free%s\n",
               static_cast<unsigned long long>(experts), list->size(), bytes / static_cast<double>(1ull << 30), sec, sec > 0 ? bytes * 1e-6 / sec : 0.0,
               free_slots, dslots_n_, warm_stop_ ? " (stopped)" : "");
  --warm_left_;
}

void IqExpertStore::stop_warm() {
  warm_stop_ = true;
  { std::lock_guard<std::mutex> lk(dmu_); }  // the direct feeder reads warm_stop_ under dmu_
  ddone_cv_.notify_all();
  for (auto &t : warm_) t.join();
  warm_.clear();
}

uint64_t IqExpertStore::cold_prewarm_bound() {
  const uint64_t avail = mem_available(), room = cgroup_room(), keep = 4ull << 30;
  return std::min(avail > kIqPrewarmKeep ? avail - kIqPrewarmKeep : 0, room > keep ? room - keep : 0);
}

uint64_t IqExpertStore::start_cold_prewarm(uint64_t max_bytes, bool whole_only, const std::string &tag) {
  if (!loaded_) fail("not loaded");
  if (prewarm_.joinable()) {
    if (!prewarm_done_) return 0;
    prewarm_.join();
  }
  const size_t E = static_cast<size_t>(cfg_.experts);
  const auto cold = cold_keys();
  const auto pages = [](const IqFileRange &r) { return ((r.offset + r.bytes + kPage - 1) & ~(kPage - 1)) - (r.offset & ~(kPage - 1)); };
  std::vector<IqFileRange> ranges;
  uint64_t planned = 0;
  bool all = true;
  for (const size_t i : cold) {
    const Slot &s = slots_[i / E];
    const uint64_t e = i % E;
    const IqFileRange r[3] = {{shards_[static_cast<size_t>(s.gate.shard)].fd, s.gate.offset + e * s.gu_expert, s.gu_expert},
                              {shards_[static_cast<size_t>(s.up.shard)].fd, s.up.offset + e * s.gu_expert, s.gu_expert},
                              {shards_[static_cast<size_t>(s.down.shard)].fd, s.down.offset + e * s.dn_expert, s.dn_expert}};
    const uint64_t n = pages(r[0]) + pages(r[1]) + pages(r[2]);
    if (planned + n > max_bytes) {
      all = false;
      break;
    }
    planned += n;
    ranges.insert(ranges.end(), r, r + 3);
  }
  if (ranges.empty() || (whole_only && !all)) return 0;
  prewarm_planned_ = planned;
  prewarm_bytes_ = 0;
  prewarm_ns_ = 0;
  prewarm_stop_ = false;
  prewarm_done_ = false;
  prewarm_ = std::thread([this, ranges = std::move(ranges), max_bytes, tag] {
    const auto t0 = clk::now();
    const IqAdviseEnd end = iq_advise_ranges(ranges, max_bytes, kIqPrewarmKeep, prewarm_stop_, prewarm_bytes_);
    prewarm_ns_ = ns_since(t0);
    const char *const why = end == IqAdviseEnd::stopped ? " (stopped)" : end == IqAdviseEnd::low_memory ? " (MemAvailable fell below the keep)" : "";
    std::fprintf(stderr, "%s: cold pre-warm: advised %.2f GiB in %.1f s%s\n", tag.c_str(),
                 static_cast<double>(prewarm_bytes_.load()) / static_cast<double>(1ull << 30), static_cast<double>(prewarm_ns_.load()) / 1e9, why);
    prewarm_done_ = true;
  });
  return planned;
}

void IqExpertStore::stop_cold_prewarm() {
  prewarm_stop_ = true;
  if (prewarm_.joinable()) prewarm_.join();
}

bool IqExpertStore::wait_warm(double max_s, const std::string &tag) const {
  const auto t0 = clk::now();
  const auto running = [&] { return warm_left_ > 0 || (prewarm_.joinable() && !prewarm_done_); };
  while (running() && static_cast<double>(ns_since(t0)) * 1e-9 < max_s) std::this_thread::sleep_for(std::chrono::milliseconds(100));
  const bool ended = !running();
  std::fprintf(stderr, "%s: --wait-warm: background reads %s after %.1f s (limit %.0f s): warm read %.2f GB in %.1f s, %llu read errors; "
                       "cold pre-warm %.2f of %.2f GB advised\n",
               tag.c_str(), ended ? "ended" : "NOT ended", static_cast<double>(ns_since(t0)) * 1e-9, max_s, warm_bytes_.load() * 1e-9,
               warm_ns_.load() * 1e-9, static_cast<unsigned long long>(warm_errors_.load()), prewarm_bytes_.load() * 1e-9, prewarm_planned_.load() * 1e-9);
  return ended;
}

IqStoreStats IqExpertStore::stats() const {
  IqStoreStats s = stats_;
  s.prewarm_planned_bytes = prewarm_planned_;
  s.prewarm_bytes = prewarm_bytes_;
  s.prewarm_s = static_cast<double>(prewarm_ns_) / 1e9;
  s.prewarm_done = prewarm_done_;
  s.warm_bytes = warm_bytes_;
  s.warm_s = static_cast<double>(warm_ns_) / 1e9;
  s.warm_done = warm_left_ == 0;
  s.warm_errors = warm_errors_;
  s.prefetch_bytes = prefetch_bytes_;
  s.cold_advise_bytes = cold_advise_bytes_;
  s.prefetch_s = static_cast<double>(prefetch_ns_) / 1e9;
  s.dropped_bytes = dropped_bytes_;
  s.drop_s = static_cast<double>(drop_ns_) / 1e9;
  return s;
}

// The hot experts, in allocation order. Each reader thread takes the next expert: it reads the expert's gate, up and
// down data (whole, for all cards) with O_DIRECT into its bounce buffer, drops those pages from the page cache, and cuts
// one card blob for each card into its place: the staging slot of its batch (cards), or the final host blob (host mode).
// Cards: a batch = the experts that fill one staging slot (kStage bytes for each card). The load thread waits for a
// batch's reads, then copies its staging to each card (one copy batch for each card, not blocking). Batch b + 1 reuses
// the slot of batch b - 1, so its reads start only after the copy of batch b - 1 is done (the copy of batch b waits
// for it). As qwen38's load_native.
void IqExpertStore::gather_hot(const IqStoreOptions &opt) {
  const int E = cfg_.experts;
  const bool host = fab_ == nullptr;
  struct Job {
    int m, e, batch;
    size_t stage_off;
  };
  std::vector<Job> jobs;
  std::vector<size_t> first{0};  // first job of each batch
  size_t fill = 0, stage_bytes = 0;
  // Stage in VRAM order so adjacent blobs still merge into one copy.
  std::vector<int> by_slot(static_cast<size_t>(E));
  for (const int m : own_) {
    for (int e = 0; e < E; ++e) {
      const int slot = slot_[key(m, e)];
      if (slot >= 0) by_slot[static_cast<size_t>(slot)] = e;
    }
    for (int slot = 0; slot < hot_[static_cast<size_t>(m)]; ++slot) {
      const int e = by_slot[static_cast<size_t>(slot)];
      const size_t S = slots_[static_cast<size_t>(m)].lay.stride;
      if (!host && fill + S > kStage && fill > 0) {
        first.push_back(jobs.size());
        fill = 0;
      }
      jobs.push_back({m, e, static_cast<int>(first.size()) - 1, fill});
      fill += S;
      stage_bytes = std::max(stage_bytes, fill);
    }
  }
  if (jobs.empty()) return;
  first.push_back(jobs.size());
  const int batches = static_cast<int>(first.size()) - 1;

  std::vector<uint8_t *> stage;  // [card][2]
  if (!host) {
    stage.assign(static_cast<size_t>(cards_) * 2, nullptr);
    for (auto &p : stage) p = static_cast<uint8_t *>(fab_->alloc_host(stage_bytes));
  }
  auto dst_of = [&](const Job &j, int c) {
    return host ? loc_[loc_idx(c, j.m, j.e)] : stage[static_cast<size_t>(c) * 2 + j.batch % 2] + j.stage_off;
  };
  uint64_t bounce_bytes = 0;
  for (const Slot &s : slots_) bounce_bytes = std::max({bounce_bytes, s.gu_expert, s.dn_expert});
  bounce_bytes = (bounce_bytes + 2 * kPage + kPage - 1) / kPage * kPage;

  std::mutex mu;
  std::condition_variable cv_slot, cv_done;
  int freed_upto = 1;  // jobs of batch b may start when b <= freed_upto (batches 0 and 1: free)
  std::vector<int> left(static_cast<size_t>(batches), 0);
  for (const Job &j : jobs) ++left[static_cast<size_t>(j.batch)];
  std::atomic<bool> stop{false};
  std::atomic<uint64_t> read_bytes{0};
  std::atomic<int> buffered{0};
  std::string err;
  std::atomic<size_t> next{0};

  // Reads [off, off + len) of shard sh into bounce (4 KiB aligned range); returns the pointer to off.
  auto read_range = [&](const Shard &sh, uint64_t off, uint64_t len, uint8_t *bounce) {
    const uint64_t a0 = off & ~(kPage - 1), a1 = std::min<uint64_t>((off + len + kPage - 1) & ~(kPage - 1), (sh.size + kPage - 1) & ~(kPage - 1));
    const uint64_t need = off + len - a0;
    int fd = sh.fd_direct >= 0 ? sh.fd_direct : sh.fd;
    uint64_t done = 0;
    while (done < need) {
      const ssize_t r = ::pread(fd, bounce + done, a1 - a0 - done, static_cast<off_t>(a0 + done));
      if (r < 0 && errno == EINTR) continue;
      if (r < 0 && fd == sh.fd_direct) {  // O_DIRECT refused here: buffered
        fd = sh.fd;
        buffered.fetch_add(1);
        continue;
      }
      if (r <= 0) fail("short read of " + sh.path + " at " + std::to_string(a0 + done));
      done += static_cast<uint64_t>(r);
    }
    // Hot pages must not stay in the page cache: drop them (also when they were there before the load).
    ::posix_fadvise(sh.fd, static_cast<off_t>(a0), static_cast<off_t>(a1 - a0), POSIX_FADV_DONTNEED);
    read_bytes.fetch_add(done);
    return bounce + (off - a0);
  };
  auto do_job = [&](const Job &j, uint8_t *bounce) {
    const Slot &s = slots_[static_cast<size_t>(j.m)];
    const kernels::IqBlobLayout &l = s.lay;
    const uint8_t *g = read_range(shards_[static_cast<size_t>(s.gate.shard)], s.gate.offset + j.e * s.gu_expert, s.gu_expert, bounce);
    for (int c = 0; c < cards_; ++c) cut_gu(l, c, g, dst_of(j, c) + l.gate);
    const uint8_t *u = read_range(shards_[static_cast<size_t>(s.up.shard)], s.up.offset + j.e * s.gu_expert, s.gu_expert, bounce);
    for (int c = 0; c < cards_; ++c) cut_gu(l, c, u, dst_of(j, c) + l.up);
    const uint8_t *d = read_range(shards_[static_cast<size_t>(s.down.shard)], s.down.offset + j.e * s.dn_expert, s.dn_expert, bounce);
    for (int c = 0; c < cards_; ++c) {
      uint8_t *dst = dst_of(j, c);
      cut_dn(l, c, d, dst + l.down);
      zero_pad(l, dst);
      if (!hash_.empty()) hash_[key(j.m, j.e) * cards_ + c] = blob_hash(dst, l.stride);
    }
  };
  auto reader = [&] {
    std::unique_ptr<uint8_t, decltype(&std::free)> bounce(static_cast<uint8_t *>(std::aligned_alloc(kPage, bounce_bytes)), &std::free);
    try {
      if (!bounce) fail("cannot allocate the read buffer");
      for (size_t i; !stop && (i = next.fetch_add(1)) < jobs.size();) {
        const Job &j = jobs[i];
        if (!host) {
          std::unique_lock<std::mutex> lk(mu);
          cv_slot.wait(lk, [&] { return stop || j.batch <= freed_upto; });
          if (stop) return;
        }
        do_job(j, bounce.get());
        std::lock_guard<std::mutex> lk(mu);
        if (--left[static_cast<size_t>(j.batch)] == 0) cv_done.notify_all();
      }
    } catch (const std::exception &e) {
      std::lock_guard<std::mutex> lk(mu);
      if (err.empty()) err = e.what();
      stop = true;
      cv_done.notify_all();
      cv_slot.notify_all();
    }
  };

  std::vector<std::thread> pool;
  auto shutdown = [&] {
    {
      std::lock_guard<std::mutex> lk(mu);
      stop = true;
    }
    cv_slot.notify_all();
    for (auto &t : pool) t.join();
    pool.clear();
  };
  auto free_stage = [&] {
    for (auto *p : stage)
      if (p != nullptr) fab_->release(p);
    stage.clear();
  };
  try {
    const int threads = std::max(1, std::min<int>(opt.threads, static_cast<int>(jobs.size())));
    for (int t = 0; t < threads; ++t) pool.emplace_back(reader);
    for (int b = 0; b < batches; ++b) {
      {
        std::unique_lock<std::mutex> lk(mu);
        cv_done.wait(lk, [&] { return !err.empty() || left[static_cast<size_t>(b)] == 0; });
        if (!err.empty()) fail(err);
      }
      for (size_t i = first[static_cast<size_t>(b)]; i < first[static_cast<size_t>(b) + 1]; ++i)
        stats_.h2d_bytes += static_cast<uint64_t>(cards_) * slots_[static_cast<size_t>(jobs[i].m)].lay.stride;
      if (host) continue;
      for (int c = 0; c < cards_; ++c) {
        // one run never spans two (card, slot) allocations, also when the driver put them next to each other
        std::vector<IqCopyBlob> blobs;
        for (size_t i = first[static_cast<size_t>(b)]; i < first[static_cast<size_t>(b) + 1]; ++i) {
          const Job &j = jobs[i];
          blobs.push_back({j.m, loc_[loc_idx(c, j.m, j.e)], dst_of(j, c), slots_[static_cast<size_t>(j.m)].lay.stride});
        }
        std::vector<l0::Queue::CopyOp> ops;
        for (const IqCopy &o : iq_copy_ops(blobs, kChunk)) ops.push_back({o.dst, o.src, o.bytes});
        const auto t0 = clk::now();
        settle(fab_->copy(static_cast<size_t>(c)), "staging copy of the previous batch");
        stats_.h2d_wait_s += secs(t0);
        fab_->copy(static_cast<size_t>(c)).copy_batch(ops, false);
      }
      {  // the copies of batch b - 1 are done (settled above): its slot is free for batch b + 1
        std::lock_guard<std::mutex> lk(mu);
        freed_upto = b + 1;
      }
      cv_slot.notify_all();
    }
    if (!host) {
      const auto t0 = clk::now();
      for (int c = 0; c < cards_; ++c) settle(fab_->copy(static_cast<size_t>(c)), "last staging copy");
      stats_.h2d_wait_s += secs(t0);
    }
    shutdown();
  } catch (...) {
    shutdown();
    if (!host) {
      try {
        for (int c = 0; c < cards_; ++c) settle(fab_->copy(static_cast<size_t>(c)), "staging copy after an error");
        free_stage();
      } catch (...) {
        stage.clear();  // a copy may still read the staging: leave it allocated
      }
    }
    throw;
  }
  free_stage();
  stats_.read_bytes = read_bytes.load();
  stats_.buffered_reads = buffered.load();
}

// The cold experts' pages into the page cache (MADV_POPULATE_READ: read from the drive when not there), on many
// threads, so that the CPU pool's first use takes no page faults. Order: best rank first (else by m, expert). Stops
// when the populated bytes would leave less than 4 GiB of MemAvailable, or less than 4 GiB below the limit of the
// process's cgroup or an ancestor (iq_cgroup_room). Above that limit the kernel reclaims the cgroup's oldest pages, which
// are the best-ranked experts: UD-IQ4_XS on 2 cards (88 GiB cold) in a 41 GiB unit lost them, and its first prompt step
// passed the CPU pool's wait bound on page reads.
void IqExpertStore::populate_cold(const IqStoreOptions &opt) {
  constexpr int kPopulateRead = 22;  // MADV_POPULATE_READ (Linux 5.14)
  const int E = cfg_.experts;
  const auto cold = cold_keys();
  const uint64_t avail = mem_available(), room = cgroup_room(), keep = 4ull << 30;
  const uint64_t budget = std::min(avail, room) > keep ? std::min(avail, room) - keep : 0;
  struct Range {
    const uint8_t *p;
    uint64_t n;
  };
  std::vector<Range> ranges;
  uint64_t total = 0;
  for (const size_t i : cold) {
    const int m = static_cast<int>(i / E), e = static_cast<int>(i % E);
    const Slot &s = slots_[static_cast<size_t>(m)];
    const uint64_t n = 2 * s.gu_expert + s.dn_expert;
    if (total + n > budget) break;
    total += n;
    ranges.push_back({shards_[static_cast<size_t>(s.gate.shard)].map + s.gate.offset + e * s.gu_expert, s.gu_expert});
    ranges.push_back({shards_[static_cast<size_t>(s.up.shard)].map + s.up.offset + e * s.gu_expert, s.gu_expert});
    ranges.push_back({shards_[static_cast<size_t>(s.down.shard)].map + s.down.offset + e * s.dn_expert, s.dn_expert});
  }
  std::atomic<int> errors{0};
  parallel_for(static_cast<int64_t>(ranges.size()), std::max(1, opt.threads), [&](int64_t k) {
    const Range &r = ranges[static_cast<size_t>(k)];
    const uintptr_t a = reinterpret_cast<uintptr_t>(r.p), lo = a & ~uintptr_t(kPage - 1), hi = a + r.n;
    if (::madvise(reinterpret_cast<void *>(lo), hi - lo, kPopulateRead) != 0) errors.fetch_add(1);
  });
  if (errors.load() > 0) std::fprintf(stderr, "iq expert store: MADV_POPULATE_READ failed on %d of %zu ranges\n", errors.load(), ranges.size());
  if (total < stats_.cold_bytes) {
    char rb[48] = "no limit";
    if (room != std::numeric_limits<uint64_t>::max()) std::snprintf(rb, sizeof rb, "%.2f GB", room / 1e9);
    std::fprintf(stderr, "iq expert store: populated %.2f of %.2f GB of cold experts (MemAvailable %.2f GB, room in this cgroup %s; 4 GiB kept); "
                         "the CPU pool reads the other cold experts from the drive at their first use\n",
                 total / 1e9, stats_.cold_bytes / 1e9, avail / 1e9, rb);
  }
  stats_.populated_bytes = total;
}

void IqExpertStore::check(int m, int e, int card) const {
  if (!loaded_) fail("not loaded");
  if (m < 0 || m >= cfg_.layers || e < 0 || e >= cfg_.experts || card < 0 || card >= cards_)
    fail("bad (m, expert, card) = (" + std::to_string(m) + ", " + std::to_string(e) + ", " + std::to_string(card) + ")");
}

const kernels::IqBlobLayout &IqExpertStore::layout(int m) const {
  if (m < 0 || m >= static_cast<int>(slots_.size())) fail("bad m " + std::to_string(m));
  return slots_[static_cast<size_t>(m)].lay;
}

// XEN_COLD_LAYER_MIN = N (unset or 0: off): every expert of the layers below N is hot, and the ranking gives the rest of
// the budget to layers N and above. false: off, or this stage cannot do it, so load() ranks all its slots together.
bool IqExpertStore::place_late_cold(const std::vector<size_t> &blob_bytes, int64_t budget, const std::vector<double> *rank,
                                    const std::function<void(size_t)> &place) {
  const long long layer = util::env_int("XEN_COLD_LAYER_MIN").value_or(0);
  if (layer <= 0) return false;
  const int split = static_cast<int>(std::clamp<long long>(layer - cfg_.first_layer, first_, end_));
  uint64_t early = 0;
  for (int m = first_; m < split; ++m)
    if (m < gap_first_ || m >= gap_end_) early += static_cast<uint64_t>(cfg_.experts) * blob_bytes[static_cast<size_t>(m)];
  const bool fits = budget < 0 || early <= static_cast<uint64_t>(budget);
  if (split == first_ || split == end_ || !fits) {
    std::fprintf(stderr, "iq store: XEN_COLD_LAYER_MIN=%lld not used in slots [%d,%d): %s\n", layer, first_, end_,
                 fits ? "the stage has no slot on one side of it" : "the slots below it do not fit the hot budget");
    return false;
  }
  for (size_t i : hot_order(blob_bytes, cfg_.experts, cards_, budget, rank, first_, split, order_key_, gap_first_, gap_end_)) place(i);
  const std::vector<double> early_key = order_key_;
  const int64_t rest = budget < 0 ? budget : budget - static_cast<int64_t>(early);
  for (size_t i : hot_order(blob_bytes, cfg_.experts, cards_, rest, rank, split, end_, order_key_, gap_first_, gap_end_)) place(i);
  if (rank) std::copy(early_key.begin() + key(first_, 0), early_key.begin() + key(split, 0), order_key_.begin() + key(first_, 0));
  std::fprintf(stderr, "iq store: XEN_COLD_LAYER_MIN=%lld: slots [%d,%d) have every expert on the cards, cold experts only in [%d,%d)\n",
               layer, first_, split, split, end_);
  return true;
}

bool IqExpertStore::layer_all_resident(int layer) const {
  const int m = layer - cfg_.first_layer;
  return loaded_ && m >= 0 && m < cfg_.layers && hot_[static_cast<size_t>(m)] == cfg_.experts;
}

int IqExpertStore::hot_count(int m) const {
  check(m, 0, 0);
  return hot_[static_cast<size_t>(m)];
}

int64_t IqExpertStore::hot_bytes(int card) const {
  check(0, 0, card);
  int64_t s = 0;
  for (int m = 0; m < cfg_.layers; ++m) s += static_cast<int64_t>(hot_[static_cast<size_t>(m)]) * static_cast<int64_t>(slots_[static_cast<size_t>(m)].lay.stride);
  return s;
}

int IqExpertStore::max_cold(int *mp) const {
  check(0, 0, 0);
  int most = -1, at = 0;
  for (const int m : own_)
    if (cfg_.experts - hot_[static_cast<size_t>(m)] > most) most = cfg_.experts - hot_[static_cast<size_t>(m)], at = m;
  if (mp != nullptr) *mp = at;
  return most;
}

bool IqExpertStore::hot(int m, int e) const {
  check(m, e, 0);
  return is_hot_[key(m, e)] != 0;
}

const uint8_t *IqExpertStore::card_blob(int m, int e, int card) const {
  check(m, e, card);
  return loc_[loc_idx(card, m, e)];
}

// One card's view of an expert whose gate, up and down data (all cards, as in the GGUF) start at these addresses.
kernels::IqExpertView IqExpertStore::view_of(int m, int card, const uint8_t *gate, const uint8_t *up, const uint8_t *down) const {
  const kernels::IqBlobLayout &l = slots_[static_cast<size_t>(m)].lay;
  const size_t gu_card = static_cast<size_t>(l.inter_c()) * l.gu_row_bytes();
  kernels::IqExpertView v;
  v.gate = gate + card * gu_card;
  v.up = up + card * gu_card;
  v.down = down + static_cast<size_t>(l.dn_byte_offset(card));
  v.dn_stride = static_cast<uint32_t>(l.inter / 256 * kernels::iq_block_bytes(l.dn));
  return v;
}

kernels::IqExpertView IqExpertStore::cold_view(int m, int e, int card) const {
  check(m, e, card);
  const Slot &s = slots_[static_cast<size_t>(m)];
  return view_of(m, card, shards_[static_cast<size_t>(s.gate.shard)].map + s.gate.offset + e * s.gu_expert,
                 shards_[static_cast<size_t>(s.up.shard)].map + s.up.offset + e * s.gu_expert,
                 shards_[static_cast<size_t>(s.down.shard)].map + s.down.offset + e * s.dn_expert);
}

// ---- the direct cache (the header comment) ------------------------------------------------------------------------

IqExpertStore::DirectParts IqExpertStore::direct_parts(int m, int e) const {
  const Slot &s = slots_[static_cast<size_t>(m)];
  const Part *parts[3] = {&s.gate, &s.up, &s.down};
  const uint64_t per[3] = {s.gu_expert, s.gu_expert, s.dn_expert};
  DirectParts p;
  uint64_t at = 0;
  for (int k = 0; k < 3; ++k) {
    const uint64_t a = parts[k]->offset + static_cast<uint64_t>(e) * per[k];
    p.shard[k] = parts[k]->shard;
    p.lo[k] = a & ~(kPage - 1);
    p.len[k] = ((a + per[k] + kPage - 1) & ~(kPage - 1)) - p.lo[k];
    p.lead[k] = a - p.lo[k];
    p.need[k] = p.lead[k] + per[k];
    p.at[k] = at;
    at += p.len[k];
  }
  return p;
}

void IqExpertStore::direct_setup(const IqStoreOptions &opt) {
  const std::optional<std::string_view> on = util::env_text("XEN_DIRECT_LRU");
  if (on == "0") return;
  const bool force = on == "1";
  uint64_t slot = 0, cold = 0;
  for (const int own : own_) {
    const auto m = static_cast<size_t>(own);
    // a range that starts off a 4 KiB border takes one page more than its bytes
    const auto pages = [](uint64_t n) { return ((n + kPage - 1) & ~(kPage - 1)) + kPage; };
    slot = std::max(slot, 2 * pages(slots_[m].gu_expert) + pages(slots_[m].dn_expert));
    cold += static_cast<uint64_t>(cfg_.experts - hot_[m]);
  }
  constexpr uint64_t kRoomKeep = 10ull << 30, kAvailKeep = 22ull << 30;
  const uint64_t room = cgroup_room(), avail = mem_available();
  uint64_t bytes = std::min(room > kRoomKeep ? room - kRoomKeep : 0, avail > kAvailKeep ? avail - kAvailKeep : 0);
  const double gib = util::env_real("XEN_DIRECT_CACHE_GIB").value_or(0);
  const bool fixed = gib > 0;
  if (fixed) bytes = static_cast<uint64_t>(gib * static_cast<double>(1ull << 30));
  bytes -= std::min(bytes, opt.host_reserve_bytes);
  if (opt.direct_full && (cold == 0 || full_setup(opt, bytes, cold * slot))) return;
  // the cold experts fit the page cache: the map (direct_full: the full slab did not fit, so the cache of slots)
  if (!force && !opt.direct_full && stats_.cold_bytes <= bytes) return;
  const uint64_t n = std::min(bytes / slot, cold);
  const double g = static_cast<double>(1ull << 30);
  if (n < (force ? 1u : 256u)) {  // not forced: a cache below 256 experts (4 requests of 64) is no gain over the map
    std::fprintf(stderr, "iq store: direct cache off: %.2f GiB hold %llu experts (cgroup room %.2f GiB, MemAvailable %.2f GiB)\n",
                 static_cast<double>(bytes) / g, static_cast<unsigned long long>(n),
                 room == std::numeric_limits<uint64_t>::max() ? -1.0 : static_cast<double>(room) / g, static_cast<double>(avail) / g);
    return;
  }
  // NORESERVE: a page takes memory at its first read from the drive, not here
  void *p = ::mmap(nullptr, n * slot, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
  if (p == MAP_FAILED) fail("cannot map " + std::to_string(n * slot) + " bytes for the direct cache");
  slab_ = static_cast<uint8_t *>(p), slab_bytes_ = n * slot, dslot_bytes_ = slot, dslots_n_ = static_cast<int>(n);
  dslots_ = std::make_unique<DirectSlot[]>(n);
  dslot_of_.assign(is_hot_.size(), -1);
  for (int s = dslots_n_ - 1; s >= 0; --s) dfree_.push_back(s);
  const std::optional<long long> rd = util::env_int("XEN_DIRECT_READERS");
  dreaders_n_ = rd ? static_cast<int>(std::clamp(*rd, 1LL, 64LL)) : 4;  // 4: 5,532 MB/s, longest read 17 ms (core5)
  direct_ = true;
  for (int r = 0; r < dreaders_n_; ++r) dreaders_.emplace_back([this] { direct_reader(); });
  std::fprintf(stderr, "iq store: direct cache on: %d slots x %llu B = %.2f GiB (%s; cgroup room %.2f GiB - 10, MemAvailable %.2f GiB - 22), "
                       "%d O_DIRECT readers, %llu cold experts of %.2f GiB\n",
               dslots_n_, static_cast<unsigned long long>(slot), static_cast<double>(slab_bytes_) / g, fixed ? "XEN_DIRECT_CACHE_GIB" : "auto",
               room == std::numeric_limits<uint64_t>::max() ? -1.0 : static_cast<double>(room) / g, static_cast<double>(avail) / g, dreaders_n_,
               static_cast<unsigned long long>(cold), static_cast<double>(stats_.cold_bytes) / g);
}

// The full slab (the header comment): an extent for each cold expert and the spare extents (the mirror: an extent for each
// expert and no spare extent), then the read of every extent's expert. false: the extents do not fit `bound`.
// one_size_bytes: what slots of the largest expert's size would take.
bool IqExpertStore::full_setup(const IqStoreOptions &opt, uint64_t bound, uint64_t one_size_bytes) {
  const int L = cfg_.layers, E = cfg_.experts;
  const double g = static_cast<double>(1ull << 30);
  const bool pack = util::env_unless_zero("XEN_IQ_DN_PACK");
  // The native Q4_K_XL matrices tile exactly. Each set of four cards
  // takes 9,400,320 bytes per expert on TP8, a multiple of the page size.
  const bool shard = pack && native_mx_stage();
  dclass_.assign(static_cast<size_t>(L), 0);
  for (const int m : own_)
    for (int e = 0; e < E; ++e) {
      const DirectParts p = direct_parts(m, e);
      dclass_[static_cast<size_t>(m)] = std::max<size_t>(dclass_[static_cast<size_t>(m)], p.len[0] + p.len[1] + p.len[2]);
    }
  // File reads still need the leading and trailing bytes of aligned pages.
  // Reserve that space once per reader, outside the resident weight data.
  const size_t read_bytes = *std::max_element(dclass_.begin() + first_, dclass_.begin() + end_);  // a gap's slots hold 0
  if (shard)
    for (const int m : own_) {
      const Slot &s = slots_[static_cast<size_t>(m)];
      dclass_[static_cast<size_t>(m)] = 2 * s.gu_expert + s.dn_expert;
    }
  std::vector<size_t> sizes;
  for (const int m : own_) sizes.push_back(dclass_[static_cast<size_t>(m)]);
  std::sort(sizes.begin(), sizes.end());
  sizes.erase(std::unique(sizes.begin(), sizes.end()), sizes.end());
  uint64_t need = 0, all_bytes = 0;
  int cold = 0;
  for (const int m : own_) {
    need += static_cast<uint64_t>(E - hot_[static_cast<size_t>(m)]) * dclass_[static_cast<size_t>(m)];
    all_bytes += static_cast<uint64_t>(E) * dclass_[static_cast<size_t>(m)];
    cold += E - hot_[static_cast<size_t>(m)];
  }
  dmirror_ = false;
  if (util::env_is_one("XEN_DIRECT_MIRROR")) {
    dmirror_ = opt.spares > 0 && all_bytes <= bound;
    if (dmirror_) need = all_bytes, cold = static_cast<int>(own_.size()) * E;
    else
      std::fprintf(stderr, "iq store: XEN_DIRECT_MIRROR=1 not used: %s (every expert takes %.2f GiB, the cache's size is %.2f GiB)\n",
                   opt.spares > 0 ? "the mirror does not fit" : "live exchange is off, so no expert leaves the cards",
                   static_cast<double>(all_bytes) / g, static_cast<double>(bound) / g);
  }
  const int spare_extents = dmirror_ ? 0 : opt.spares;
  const uint64_t cold_bytes = need;
  for (const size_t z : sizes) need += static_cast<uint64_t>(spare_extents) * z;
  if (need > bound) {
    std::fprintf(stderr, "iq store: full slab off: %d cold experts and %d spare extents for each of %zu sizes take %.2f GiB, the cache's size is %.2f GiB "
                         "(XEN_DIRECT_CACHE_GIB, or cgroup room - 10 GiB and MemAvailable - 22 GiB; less %.2f GiB reserved): the cache of slots\n",
                 cold, opt.spares, sizes.size(), static_cast<double>(need) / g, static_cast<double>(bound) / g, static_cast<double>(opt.host_reserve_bytes) / g);
    return false;
  }
  auto map_slab = [need] {
    void *p = ::mmap(nullptr, need, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    if (p == MAP_FAILED) fail("cannot map " + std::to_string(need) + " bytes for the full slab");
    return static_cast<uint8_t *>(p);
  };
  slab_ = map_slab(), slab_bytes_ = need, dslot_bytes_ = read_bytes;
  dslots_n_ = cold + spare_extents * static_cast<int>(sizes.size());
  if (shard) {
    dmx_ = IqMxSlab(slots_[static_cast<size_t>(first_)].lay, dslots_n_);
    // Bind disjoint ranges before first touch. TP4 owns one whole range
    // on its stage's socket. A host-only store has no device topology.
    if (fab_) {
      const int first_node = static_cast<int>(fab_->rank_index(0) / 4);
      const int nodes = cards_ / 4;
      bool bound_all = first_node + nodes <= 2 && ::access("/sys/devices/system/node/node1", F_OK) == 0;
      for (int c = 0; bound_all && c < cards_; ++c)
        bound_all = fab_->rank_index(c) / 4 == static_cast<size_t>(first_node + c / 4);
      int bound_count = 0;
      while (bound_all && bound_count < nodes) {
        uint8_t *base = slab_ + bound_count * dmx_.socket_bytes;
        bound_all = deepseek41::engram::bind_numa_node(base, dmx_.socket_bytes, first_node + bound_count);
        if (bound_all) ++bound_count;
      }
      if (!bound_all && bound_count) {  // discard a partial policy before any reader can fault a page
        ::munmap(slab_, slab_bytes_);
        slab_ = nullptr;
        slab_ = map_slab();
      }
      std::fprintf(stderr, "iq store: native MXFP4 TP%d, %u B down stride, %zu B per four cards, %s (first node %d)\n",
                   cards_, dmx_.row_bytes, dmx_.socket_bytes, bound_all ? "MPOL_BIND" : "default memory policy", first_node);
    }
  }
  dslots_ = std::make_unique<DirectSlot[]>(static_cast<size_t>(dslots_n_));
  dext_off_.resize(static_cast<size_t>(dslots_n_)), dext_bytes_.resize(static_cast<size_t>(dslots_n_));
  dslot_of_.assign(is_hot_.size(), -1);
  size_t at = 0;
  int s = 0;
  std::vector<int> order;
  for (const int m : own_)
    for (int e = 0; e < E; ++e) {
      if (is_hot_[key(m, e)] && !dmirror_) continue;
      dext_off_[static_cast<size_t>(s)] = at, dext_bytes_[static_cast<size_t>(s)] = dclass_[static_cast<size_t>(m)];
      dslots_[s].key = static_cast<int64_t>(key(m, e)), dslots_[s].pins = 1;  // the read's pin (direct_reader ends it)
      dslot_of_[key(m, e)] = s;
      order.push_back(s);
      at += dclass_[static_cast<size_t>(m)], ++s;
    }
  for (const size_t z : sizes)
    for (int i = 0; i < spare_extents; ++i) {
      dext_off_[static_cast<size_t>(s)] = at, dext_bytes_[static_cast<size_t>(s)] = z;
      dfree_.push_back(s);
      at += z, ++s;
    }
  if (!order_key_.empty())
    std::stable_sort(order.begin(), order.end(),
                     [&](int a, int b) { return order_key_[static_cast<size_t>(dslots_[a].key)] > order_key_[static_cast<size_t>(dslots_[b].key)]; });
  const std::optional<long long> rd = util::env_int("XEN_DIRECT_READERS");
  dreaders_n_ = rd ? static_cast<int>(std::clamp(*rd, 1LL, 64LL)) : 4;
  dfull_ = direct_ = true;
  // XEN_IQ_DN_PACK (default on; 0 = off): an extent holds its expert's down data as [card][output row][the card's bytes
  // of the row] in place of the GGUF order [output row][card], in the slots where the cards' parts tile a row (h_pad 0:
  // GLM). A card's pool then reads its rows next to each other: stride 272 B in place of 1,088 B (iq4_xs on 4 cards),
  // 420 B in place of 1,680 B (q6_k). Readers pack each expert before publishing it. With packing off, each
  // extent keeps the GGUF order and a pin's view has the map's stride.
  dpack_ = pack;
  const auto t0 = clk::now();
  for (const int x : order) dq_warm_.push_back({x, false, true});
  dwarm_out_ = cold;
  for (int r = 0; r < dreaders_n_; ++r) dreaders_.emplace_back([this] { direct_reader(); });
  {
    std::unique_lock<std::mutex> lk(dmu_);
    ddone_cv_.wait(lk, [&] { return dwarm_out_ == 0; });  // a failed read ends the process (direct_reader)
  }
  warm_ns_ = ns_since(t0);
  dready_calls_ = dread_calls_, dready_bytes_ = dread_bytes_;
  const double sec = static_cast<double>(warm_ns_.load()) * 1e-9;
  std::fprintf(stderr, "iq store: %s on: %d experts in %.2f GiB of extents (the cold experts are %.2f GiB of GGUF bytes; slots of one size would take %.2f GiB), "
                       "%d spare extents (%.3f GiB), cache size %.2f GiB; all read in %.1f s with %d O_DIRECT readers (%.0f MB/s, %llu ranges buffered)\n",
               dmirror_ ? "host mirror" : "full slab", cold, static_cast<double>(cold_bytes) / g, static_cast<double>(stats_.cold_bytes) / g,
               static_cast<double>(one_size_bytes) / g, static_cast<int>(dfree_.size()), static_cast<double>(need - cold_bytes) / g, static_cast<double>(bound) / g, sec, dreaders_n_,
               sec > 0 ? static_cast<double>(dready_bytes_) * 1e-6 / sec : 0.0, static_cast<unsigned long long>(dbuffered_.load()));
  int packed = 0;
  for (int m = 0; m < L; ++m) packed += dn_packed(m) ? 1 : 0;
  std::fprintf(stderr, "iq store: full slab: down rows packed by card in %d of %d slots (XEN_IQ_DN_PACK)\n", packed, L);
  return true;
}

void IqExpertStore::direct_stop() {
  {
    std::lock_guard<std::mutex> lk(dmu_);
    dstop_ = true;
  }
  dcv_.notify_all();
  ddone_cv_.notify_all();
  for (auto &t : dreaders_) t.join();
  dreaders_.clear();
}

// One expert into a slot (or a buffer of a slot's size): its three ranges, each one O_DIRECT pread from the 4 KiB border
// below its first byte to the border above its last. The read of a shard's last range ends at the file's end (short).
bool IqExpertStore::direct_read(int m, int e, uint8_t *buf) const {
  const DirectParts p = direct_parts(m, e);
  ++dread_calls_;
  for (int k = 0; k < 3; ++k) {
    const Shard &sh = shards_[static_cast<size_t>(p.shard[k])];
    const auto t0 = clk::now();
    uint64_t got = 0;
    bool ok = sh.fd_direct >= 0;
    while (ok && got < p.need[k]) {
      const ssize_t r = ::pread(sh.fd_direct, buf + p.at[k] + got, p.len[k] - got, static_cast<off_t>(p.lo[k] + got));
      if (r < 0 && errno == EINTR) continue;
      if (r <= 0) ok = false;
      else got += static_cast<uint64_t>(r);
    }
    if (ok) dread_bytes_ += got;
    else {  // O_DIRECT refused here (tmpfs): a buffered read of the same range
      ++dbuffered_;
      for (got = 0; got < p.need[k];) {
        const ssize_t r = ::pread(sh.fd, buf + p.at[k] + got, p.need[k] - got, static_cast<off_t>(p.lo[k] + got));
        if (r < 0 && errno == EINTR) continue;
        if (r <= 0) return false;
        got += static_cast<uint64_t>(r);
      }
    }
    const uint64_t ns = ns_since(t0);
    for (uint64_t was = dmax_ns_.load(std::memory_order_relaxed); ns > was && !dmax_ns_.compare_exchange_weak(was, ns, std::memory_order_relaxed);) {
    }
  }
  return true;
}

void IqExpertStore::direct_reader() {
  const size_t E = static_cast<size_t>(cfg_.experts);
  std::unique_ptr<uint8_t, decltype(&std::free)> scratch(nullptr, &std::free);
  for (;;) {
    DirectJob j;
    size_t k = 0;
    {
      std::unique_lock<std::mutex> lk(dmu_);
      if (dmx_.socket_bytes && dq_warm_.empty()) return;  // full slab has no reads after load
      dcv_.wait(lk, [&] { return dstop_ || !dq_.empty() || !dq_warm_.empty(); });
      if (dstop_) return;
      std::deque<DirectJob> &q = dq_.empty() ? dq_warm_ : dq_;
      j = q.front();
      q.pop_front();
      k = static_cast<size_t>(dslots_[j.slot].key);
      if (dinflight_++ == 0) dbusy_t0_ = clk::now();
    }
    const int m = static_cast<int>(k / E), e = static_cast<int>(k % E);
    if (dmx_.socket_bytes && !scratch) scratch.reset(static_cast<uint8_t *>(std::aligned_alloc(kPage, dslot_bytes_)));
    uint8_t *buf = dmx_.socket_bytes ? scratch.get() : dslot_ptr(j.slot);
    if (!buf || !direct_read(m, e, buf)) {
      // The CPU pool's workers wait for this expert and have no other source: as a failed read under the map (SIGBUS)
      std::fprintf(stderr, "iq store: direct cache: the read of slot %d expert %d failed (%s)\n", m, e, std::strerror(errno));
      std::abort();
    }
    if (dmx_.socket_bytes) {
      const DirectParts dp = direct_parts(m, e);
      dmx_.pack(slab_, j.slot, cards_, buf + dp.at[0] + dp.lead[0], buf + dp.at[1] + dp.lead[1], buf + dp.at[2] + dp.lead[2]);
    } else if (dn_packed(m)) {
      const DirectParts dp = direct_parts(m, e);
      pack_dn(slots_[static_cast<size_t>(m)].lay, buf + dp.at[2] + dp.lead[2]);
    }
    {
      std::lock_guard<std::mutex> lk(dmu_);
      DirectSlot &d = dslots_[j.slot];
      d.ready.store(1, std::memory_order_release);
      if (!j.hold) --d.pins;
      const Slot &s = slots_[static_cast<size_t>(m)];
      if (j.warm) {
        --dwarm_out_, ++dwarm_experts_;
        warm_bytes_ += 2 * s.gu_expert + s.dn_expert;
      } else if (!j.hold) {
        prefetch_bytes_ += 2 * s.gu_expert + s.dn_expert;  // the exchange's read (prefetch): off the step path
      }
      ++dreads_;
      if (--dinflight_ == 0) dbusy_ns_ += ns_since(dbusy_t0_);
    }
    ddone_cv_.notify_all();
  }
}

// dmu_ held. The clock: a slot that nobody holds and whose counter is 0 goes; the hand lowers the other counters on its
// way. scan: the slot with the lowest counter that nobody holds goes, and no counter falls. A prompt's reads enter with
// counter 0, so they reuse each other's slots and take a decode expert only while all their own slots are held.
int IqExpertStore::direct_victim(bool scan, bool free_only) {
  if (!dfree_.empty()) {
    const int s = dfree_.back();
    dfree_.pop_back();
    return s;
  }
  if (free_only) return -1;
  const int n = dslots_n_;
  const auto idle = [](const DirectSlot &d) { return d.pins == 0 && d.ready.load(std::memory_order_relaxed) != 0; };
  int found = -1;
  for (int i = 0; scan && i < n && (found < 0 || dslots_[found].ref > 0); ++i) {
    const int s = (dhand_ + i) % n;
    if (idle(dslots_[s]) && (found < 0 || dslots_[s].ref < dslots_[found].ref)) found = s;
  }
  for (int i = 0; !scan && found < 0 && i < 3 * n; ++i) {  // 3 rounds: a counter of 2 is at 0 after two
    const int s = (dhand_ + i) % n;
    DirectSlot &d = dslots_[s];
    if (!idle(d)) continue;
    if (d.ref > 0) --d.ref;
    else found = s;
  }
  if (found < 0) return -1;
  dhand_ = (found + 1) % n;
  dslot_of_[static_cast<size_t>(dslots_[found].key)] = -1;
  dslots_[found].key = -1;
  ++devictions_;
  return found;
}

// dmu_ held. A slot for expert k, which the cache does not hold, with one pin (hold: until the caller's unpin; else until
// the read ends), and its read in a queue. -1: no slot.
int IqExpertStore::direct_insert(size_t k, DirectUse use, bool hold) {
  const int s = direct_victim(use == DirectUse::scan, use == DirectUse::warm);
  if (s < 0) return -1;
  DirectSlot &d = dslots_[s];
  d.key = static_cast<int64_t>(k), d.pins = 1, d.ref = use == DirectUse::scan ? 0 : use == DirectUse::warm ? 2 : 1;
  d.ready.store(0, std::memory_order_relaxed);
  dslot_of_[k] = s;
  (use == DirectUse::warm ? dq_warm_ : dq_).push_back({s, hold, use == DirectUse::warm});
  if (use == DirectUse::warm) ++dwarm_out_;
  dcv_.notify_one();
  return s;
}

kernels::IqPin IqExpertStore::pin(uint64_t h, int card) {
  if ((h >> 63) == 0) fail("pin: not an expert handle");
  const int m = static_cast<int>((h >> 32) & 0x7FFFFFFFu), e = static_cast<int>(h & 0xFFFFFFFFu);
  kernels::IqPin p;
  p.view = cold_view(m, e, card);  // (checks m, e, card) cache off, or every slot held: the map
  if (!direct_) return p;
  const bool scan = scan_.load(std::memory_order_relaxed);
  int s = -1;
  {
    std::lock_guard<std::mutex> lk(dmu_);
    const size_t k = key(m, e);
    s = dslot_of_[k];
    if (s >= 0) {
      DirectSlot &d = dslots_[s];
      ++d.pins;
      if (d.ready.load(std::memory_order_relaxed) != 0) {
        ++dhits_;
        if (!scan) d.ref = 2;  // not for the other cards' pins of one miss: that expert keeps its 1
      } else {
        ++dshared_;
        // its read is in the warm queue: to the pins' queue
        const auto it = std::find_if(dq_warm_.begin(), dq_warm_.end(), [s](const DirectJob &j) { return j.slot == s; });
        if (it != dq_warm_.end()) dq_.push_back(*it), dq_warm_.erase(it);
      }
    } else if (!dfull_ && (s = direct_insert(k, scan ? DirectUse::scan : DirectUse::decode, true)) >= 0) ++dmisses_;
    else ++doverflow_;  // full slab: a hot expert has no extent
  }
  if (s < 0) return p;
  p.view = slot_view(s, m, e, card);
  p.ready = &dslots_[s].ready, p.slot = s;
  return p;
}

kernels::IqExpertView IqExpertStore::slot_view(int s, int m, int e, int card) const {
  if (dmx_.socket_bytes) return dmx_.view(slab_, s, card);
  const DirectParts dp = direct_parts(m, e);
  const uint8_t *b = dslot_ptr(s);
  auto v = view_of(m, card, b + dp.at[0] + dp.lead[0], b + dp.at[1] + dp.lead[1], b + dp.at[2] + dp.lead[2]);
  if (dn_packed(m)) {  // this card's rows, one after the other
    v.down = b + dp.at[2] + dp.lead[2] + static_cast<size_t>(card) * dn_card_bytes(m);
    v.dn_stride = static_cast<uint32_t>(slots_[static_cast<size_t>(m)].lay.dn_row_bytes());
  }
  return v;
}

void IqExpertStore::unpin(int slot) {
  if (slot < 0 || slot >= dslots_n_) fail("unpin: not a slot of the direct cache");
  std::lock_guard<std::mutex> lk(dmu_);
  --dslots_[slot].pins;
}

IqDirectStats IqExpertStore::direct_stats(bool take_max) const {
  IqDirectStats s;
  if (!direct_) return s;
  std::lock_guard<std::mutex> lk(dmu_);
  s.on = true, s.slots = dslots_n_, s.free_slots = static_cast<int>(dfree_.size()), s.readers = dreaders_n_;
  s.slot_bytes = dmx_.socket_bytes ? dclass_[static_cast<size_t>(first_)] : dslot_bytes_;
  s.hits = dhits_, s.shared = dshared_, s.misses = dmisses_, s.overflow = doverflow_, s.evictions = devictions_, s.reads = dreads_;
  s.read_bytes = dread_bytes_, s.buffered = dbuffered_, s.warm_experts = dwarm_experts_;
  s.busy_s = static_cast<double>(dbusy_ns_ + (dinflight_ > 0 ? ns_since(dbusy_t0_) : 0)) * 1e-9;
  s.max_read_ms = static_cast<double>(take_max ? dmax_ns_.exchange(0) : dmax_ns_.load()) * 1e-6;
  s.full = dfull_, s.slab_bytes = slab_bytes_, s.backs = dbacks_;
  if (dfull_) s.late_reads = dread_calls_ - dready_calls_, s.late_read_bytes = dread_bytes_ - dready_bytes_;
  return s;
}

std::string IqExpertStore::full_line() const {
  const IqDirectStats s = direct_stats();
  if (!s.full) return "full slab: off";
  char b[400];
  std::snprintf(b, sizeof b, "full slab: %d extents (%d spare) in %.2f GiB; after load: %llu experts read from the drive (%llu B), "
                             "%llu pins through the map, %llu experts back from VRAM; %llu pins from the slab",
                s.slots, s.free_slots, static_cast<double>(s.slab_bytes) / static_cast<double>(1ull << 30),
                static_cast<unsigned long long>(s.late_reads), static_cast<unsigned long long>(s.late_read_bytes),
                static_cast<unsigned long long>(s.overflow), static_cast<unsigned long long>(s.backs), static_cast<unsigned long long>(s.hits));
  return b;
}

int IqExpertStore::back_take(int m) {
  check(m, 0, 0);
  if (!full()) return -1;  // the mirror: the leaving expert already has its extent
  std::lock_guard<std::mutex> lk(dmu_);
  for (size_t i = 0; i < dfree_.size(); ++i) {
    const int s = dfree_[i];
    if (dext_bytes_[static_cast<size_t>(s)] != dclass_[static_cast<size_t>(m)] || dslots_[s].pins != 0) continue;  // the spare rule
    dfree_.erase(dfree_.begin() + static_cast<std::ptrdiff_t>(i));
    dslots_[s].ready.store(0, std::memory_order_relaxed);
    return s;
  }
  return -1;
}

void IqExpertStore::back_fill(int m, int e, int extent, const uint8_t *const *blobs) {
  check(m, e, 0);
  if (!dfull_ || extent < 0 || extent >= dslots_n_ || dext_bytes_[static_cast<size_t>(extent)] != dclass_[static_cast<size_t>(m)] || blobs == nullptr)
    fail("back_fill: not an extent of slot " + std::to_string(m));
  const DirectParts dp = direct_parts(m, e);
  const kernels::IqBlobLayout &l = slots_[static_cast<size_t>(m)].lay;
  for (int c = 0; c < cards_; ++c) {
    if (dmx_.socket_bytes) {
      uint8_t *p = slab_ + dmx_.offset(extent, c);
      uncut_gu(l, 0, blobs[c] + l.gate, p);
      uncut_gu(l, 0, blobs[c] + l.up, p + dmx_.matrix_bytes);
      uncut_dn(l, 0, blobs[c] + l.down, p + 2 * dmx_.matrix_bytes, true);
      continue;
    }
    uint8_t *b = dslot_ptr(extent);
    uncut_gu(l, c, blobs[c] + l.gate, b + dp.at[0] + dp.lead[0]);
    uncut_gu(l, c, blobs[c] + l.up, b + dp.at[1] + dp.lead[1]);
    uncut_dn(l, c, blobs[c] + l.down, b + dp.at[2] + dp.lead[2], dn_packed(m));
  }
  ++dbacks_;
}

bool IqExpertStore::gather_cards(int m, int e, uint8_t *const *dst) {
  check(m, e, 0);
  if (!direct_) {
    for (int c = 0; c < cards_; ++c) gather(m, e, c, dst[c]);
    return true;
  }
  int s = -1;
  {
    std::unique_lock<std::mutex> lk(dmu_);
    s = dslot_of_[key(m, e)];
    if (s >= 0) {
      DirectSlot &d = dslots_[s];
      ++d.pins;
      d.ref = 0;  // it goes to VRAM: the first slot to go
      ddone_cv_.wait(lk, [&] { return dstop_ || d.ready.load(std::memory_order_relaxed) != 0; });
      if (d.ready.load(std::memory_order_relaxed) == 0) {
        --d.pins;
        return false;
      }
    }
  }
  struct Free {
    void operator()(uint8_t *p) const { std::free(p); }
  };
  thread_local std::unique_ptr<uint8_t, Free> tmp;
  thread_local size_t tmp_bytes = 0;
  const uint8_t *b = s >= 0 ? dslot_ptr(s) : nullptr;
  if (b == nullptr) {
    if (tmp_bytes < dslot_bytes_) {
      tmp.reset(static_cast<uint8_t *>(std::aligned_alloc(kPage, dslot_bytes_)));
      tmp_bytes = tmp ? dslot_bytes_ : 0;
    }
    if (!tmp || !direct_read(m, e, tmp.get())) return false;
    b = tmp.get();
    prefetch_bytes_ += 2 * slots_[static_cast<size_t>(m)].gu_expert + slots_[static_cast<size_t>(m)].dn_expert;  // as prefetch
  }
  const DirectParts dp = direct_parts(m, e);
  const kernels::IqBlobLayout &l = slots_[static_cast<size_t>(m)].lay;
  for (int c = 0; c < cards_; ++c) {
    if (s >= 0 && dmx_.socket_bytes) {
      const auto v = dmx_.view(slab_, s, c);
      cut_gu(l, 0, v.gate, dst[c] + l.gate);
      cut_gu(l, 0, v.up, dst[c] + l.up);
      cut_dn(l, 0, v.down, dst[c] + l.down, true);
    } else {
      cut_gu(l, c, b + dp.at[0] + dp.lead[0], dst[c] + l.gate);
      cut_gu(l, c, b + dp.at[1] + dp.lead[1], dst[c] + l.up);
      // The read buffer (s < 0) always has the GGUF order.
      cut_dn(l, c, b + dp.at[2] + dp.lead[2], dst[c] + l.down, s >= 0 && dn_packed(m));
    }
    zero_pad(l, dst[c]);
  }
  if (s >= 0) unpin(s);
  return true;
}

kernels::IqExpertView IqExpertStore::resolve(uint64_t h, int card) const {
  if ((h >> 63) == 0) fail("resolve: not an expert handle");
  const int m = static_cast<int>((h >> 32) & 0x7FFFFFFFu), e = static_cast<int>(h & 0xFFFFFFFFu);
  if (dfull_ && !needs_pin()) {
    check(m, e, card);
    const int s = dslot_of_[key(m, e)];
    if (s >= 0) return slot_view(s, m, e, card);
  }
  return cold_view(m, e, card);
}

void IqExpertStore::relocate(int m, int e, uint8_t *const *to, bool hot, int extent) {
  check(m, e, 0);
  if (hot && to == nullptr) fail("relocate: a hot expert needs its card blobs");
  if (dfull_) {
    std::lock_guard<std::mutex> lk(dmu_);
    const size_t k = key(m, e);
    const int s = dslot_of_[k];
    if (dmirror_) {  // every expert keeps its extent, and its bytes never change after load()
      if (s < 0 || extent >= 0) fail("relocate: host mirror: an expert without its extent, or an extent from back_take");
    } else if (hot && s >= 0) {  // the extent is a spare from now; ready stays 1 for the pins that still read it
      dslots_[s].key = -1, dslot_of_[k] = -1;
      dfree_.push_back(s);
    } else if (!hot) {
      if (s >= 0 || extent < 0 || extent >= dslots_n_ || dslots_[extent].key != -1 || dext_bytes_[static_cast<size_t>(extent)] != dclass_[static_cast<size_t>(m)] ||
          std::find(dfree_.begin(), dfree_.end(), extent) != dfree_.end())
        fail("relocate: full slab: the leaving expert needs an extent from back_take, written by back_fill");
      dslots_[extent].key = static_cast<int64_t>(k), dslots_[extent].pins = 0, dslots_[extent].ref = 0;
      dslots_[extent].ready.store(1, std::memory_order_release);
      dslot_of_[k] = extent;
    }
  }
  for (int c = 0; c < cards_; ++c) loc_[loc_idx(c, m, e)] = hot ? to[c] : nullptr;
  uint8_t &f = is_hot_[key(m, e)];
  if ((f != 0) != hot) hot_[static_cast<size_t>(m)] += hot ? 1 : -1;
  f = hot ? 1 : 0;
  moved_ = true;
}

void IqExpertStore::gather(int m, int e, int card, uint8_t *dst) const {
  check(m, e, card);
  const Slot &s = slots_[static_cast<size_t>(m)];
  const kernels::IqBlobLayout &l = s.lay;
  cut_gu(l, card, shards_[static_cast<size_t>(s.gate.shard)].map + s.gate.offset + e * s.gu_expert, dst + l.gate);
  cut_gu(l, card, shards_[static_cast<size_t>(s.up.shard)].map + s.up.offset + e * s.gu_expert, dst + l.up);
  cut_dn(l, card, shards_[static_cast<size_t>(s.down.shard)].map + s.down.offset + e * s.dn_expert, dst + l.down);
  zero_pad(l, dst);
}

// The blob of this store that starts at p on this card: its stride, its index in its allocation, and an id that is the
// same for the same blob on every card. false: p is not the start of a blob.
bool IqExpertStore::blob_of(const uint8_t *p, int card, size_t *stride, size_t *index, int64_t *id) const {
  const int L = cfg_.layers;
  auto in = [&](const uint8_t *base, size_t z, int n, int64_t group) {
    if (base == nullptr || p < base || p >= base + static_cast<size_t>(n) * z) return false;
    const size_t off = static_cast<size_t>(p - base);
    if (off % z != 0) return false;
    *stride = z, *index = off / z, *id = (group << 32) | static_cast<int64_t>(off / z);
    return true;
  };
  for (int m = 0; m < L; ++m)
    if (in(dev_[static_cast<size_t>(card) * L + m], slots_[static_cast<size_t>(m)].lay.stride, alloc_n_[static_cast<size_t>(m)], m)) return true;
  for (size_t k = 0; k < spare_pools_.size(); ++k)
    if (in(spare_pools_[k].base[static_cast<size_t>(card)], spare_pools_[k].stride, spare_pools_[k].count, L + static_cast<int64_t>(k))) return true;
  return false;
}

bool IqExpertStore::spare_take(int m, uint8_t **to) {
  check(m, 0, 0);
  if (to == nullptr) fail("spare_take: to is null");
  const size_t S = slots_[static_cast<size_t>(m)].lay.stride;
  size_t best = free_.size();
  for (size_t i = 0; i < free_.size(); ++i)
    if (free_[i].stride >= S && (best == free_.size() || free_[i].stride < free_[best].stride)) best = i;
  if (best == free_.size()) return false;
  for (int c = 0; c < cards_; ++c) to[c] = free_[best].p[static_cast<size_t>(c)];
  free_.erase(free_.begin() + static_cast<std::ptrdiff_t>(best));
  return true;
}

void IqExpertStore::spare_put(int m, uint8_t *const *blobs) {
  check(0, 0, 0);
  const std::string where = "spare_put (m " + std::to_string(m) + "): ";
  if (blobs == nullptr) fail(where + "blobs is null");
  FreeBlob f;
  int64_t id0 = -1;
  for (int c = 0; c < cards_; ++c) {
    size_t z = 0, idx = 0;
    int64_t id = 0;
    if (!blob_of(blobs[c], c, &z, &idx, &id)) fail(where + "card " + std::to_string(c) + ": not the start of a blob of this store");
    if (c == 0) id0 = id, f.stride = z;
    else if (id != id0) fail(where + "the cards' blobs are not the same blob index");
    f.p.push_back(blobs[c]);
  }
  for (const FreeBlob &x : free_)
    if (x.p[0] == f.p[0]) fail(where + "the blob is free already");
  for (size_t i = 0; i < is_hot_.size(); ++i)
    if (loc_[i] == f.p[0]) fail(where + "a hot expert uses the blob (m " + std::to_string(i / cfg_.experts) + ", expert " +
                                std::to_string(i % cfg_.experts) + ")");
  free_.push_back(std::move(f));
}

int IqExpertStore::spares_free(int64_t stride) const {
  int n = 0;
  for (const FreeBlob &x : free_)
    if (stride < 0 || x.stride == static_cast<size_t>(stride)) ++n;
  return n;
}

bool IqExpertStore::prefetch(int m, int e) {
  check(m, e, 0);
  if (direct_) {
    std::lock_guard<std::mutex> lk(dmu_);
    if (!dfull_ && dslot_of_[key(m, e)] < 0) direct_insert(key(m, e), DirectUse::exchange, false);
    return true;
  }
  const auto t0 = clk::now();
  const bool ok = read_ahead(m, e);
  const Slot &s = slots_[static_cast<size_t>(m)];
  prefetch_bytes_ += 2 * s.gu_expert + s.dn_expert;
  prefetch_ns_ += ns_since(t0);
  return ok;
}

int IqExpertStore::advise_cold_max() {
  static const int cap = static_cast<int>(std::max(0LL, util::env_int("XEN_COLD_PREFETCH_MAX").value_or(16)));
  return cap;
}

int IqExpertStore::advise_cold(const uint64_t *handles, int n) const { return !direct_ && advise_ && advise_->post(handles, n) ? n : 0; }

void *IqExpertStore::cold_advice_context(int card) {
  if (card < 0 || size_t(card) >= cold_lanes_.size()) return nullptr;
  return &cold_lanes_[card];
}

void IqExpertStore::advise_resident(void *ctx, const uint64_t *handles, int n) {
  if (!ctx || !handles || n <= 0) return;
#if defined(__linux__)
  // The poller sets affinity once at startup. Skip speculative reads if
  // it can migrate across sockets. Leave the mapped-file callback alone.
  thread_local const bool pinned = [] {
    cpu_set_t allowed;
    return sched_getaffinity(0, sizeof allowed, &allowed) == 0 && CPU_COUNT(&allowed) == 1;
  }();
  if (!pinned) return;
#endif
  auto &lane = *static_cast<ColdLane *>(ctx);
  const auto batch = lane.predictor.decode(handles, n, lane.store->dslot_of_);
  if (batch.count) lane.store->advise_cold(batch.layer, batch.ids.data(), batch.count, lane.card);
}

int IqExpertStore::advise_cold(int layer, const int *expert_ids, int count, int card) {
  if (card < 0 || size_t(card) >= cold_lanes_.size() || layer < first_ || layer >= end_) return 0;
  const int next = layer + 1 == gap_first_ && gap_end_ > gap_first_ ? end_ : layer + 1;  // the next slot can be another stage's
  const int e = cold_lanes_[card].predictor.predict(layer, expert_ids, count, dslot_of_, next < end_ ? cold_seed_[next] : -1);
  if (e < 0) return 0;
#if defined(__x86_64__)
  const auto &l = slots_[next].lay;
  const auto v = slot_view(dslot_of_[key(next, e)], next, e, card);
  iq_cold_lines(l, v, [](const uint8_t *p) { _mm_prefetch(reinterpret_cast<const char *>(p), _MM_HINT_T2); });
  return 1;
#else
  return 0;
#endif
}

void IqExpertStore::advise_cold_now(const uint64_t *handles, int n) const {
  const int cap = advise_cold_max();
  // The cards of one step send the same list within a fraction of a ms. A later step that names the expert again
  // finds its pages in the page cache (mincore), so a longer window only loses a re-read of evicted pages.
  constexpr uint64_t kWindowMs = 50;
  thread_local std::vector<unsigned char> vec;
  const auto now = static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::milliseconds>(clk::now().time_since_epoch()).count());
  int advised = 0;
  for (int i = 0; i < n && advised < cap; ++i) {
    const int m = static_cast<int>((handles[i] >> 32) & 0x7FFFFFFFu), e = static_cast<int>(handles[i] & 0xFFFFFFFFu);
    check(m, e, 0);
    std::atomic<uint64_t> &last = advised_ms_[key(m, e)];
    uint64_t was = last.load(std::memory_order_relaxed);
    if (was + kWindowMs > now || !last.compare_exchange_strong(was, now, std::memory_order_relaxed)) continue;  // another card has it
    const Slot &s = slots_[static_cast<size_t>(m)];
    const Part *parts[3] = {&s.gate, &s.up, &s.down};
    const uint64_t per[3] = {s.gu_expert, s.gu_expert, s.dn_expert};
    uint64_t lo[3], hi[3];
    for (int k = 0; k < 3; ++k) {
      const uint64_t a = parts[k]->offset + e * per[k];
      lo[k] = a & ~(kPage - 1), hi[k] = (a + per[k] + kPage - 1) & ~(kPage - 1);
    }
    bool cached = true;
    for (int k = 0; k < 3 && cached; ++k) {
      const Shard &sh = shards_[static_cast<size_t>(parts[k]->shard)];
      vec.resize((hi[k] - lo[k]) / kPage);
      cached = sh.mincore_ok && ::mincore(sh.map + lo[k], hi[k] - lo[k], vec.data()) == 0 &&
               std::all_of(vec.begin(), vec.end(), [](unsigned char b) { return (b & 1) != 0; });
    }
    if (cached) continue;
    for (int k = 0; k < 3; ++k)  // 128 KiB calls: one call reads at most read_ahead_kb of its range (iq_advise_ranges)
      for (uint64_t a = lo[k]; a < hi[k]; a += 128ull << 10)
        (void)::posix_fadvise(shards_[static_cast<size_t>(parts[k]->shard)].fd, static_cast<off_t>(a),
                              static_cast<off_t>(std::min<uint64_t>(128ull << 10, hi[k] - a)), POSIX_FADV_WILLNEED);
    cold_advise_bytes_ += 2 * s.gu_expert + s.dn_expert;
    ++advised;
  }
}

// Buffered pread into a scratch buffer: the pages land in the page cache. Measured on one NVMe drive with 9.1 MB
// experts: pread 3.8 ms for one expert and 4.0 GB/s with 8 threads; MADV_POPULATE_READ 7.4 ms and 1.3 GB/s at any
// thread count.
bool IqExpertStore::read_ahead(int m, int e) const {
  constexpr size_t kBuf = 4u << 20;
  thread_local std::vector<uint8_t> buf(kBuf);
  const Slot &s = slots_[static_cast<size_t>(m)];
  const Part *parts[3] = {&s.gate, &s.up, &s.down};
  const uint64_t per[3] = {s.gu_expert, s.gu_expert, s.dn_expert};
  for (int k = 0; k < 3; ++k) {
    const int fd = shards_[static_cast<size_t>(parts[k]->shard)].fd;
    const uint64_t a = parts[k]->offset + e * per[k];
    for (uint64_t d = 0; d < per[k];) {
      const ssize_t r = ::pread(fd, buf.data(), std::min<uint64_t>(kBuf, per[k] - d), static_cast<off_t>(a + d));
      if (r < 0 && errno == EINTR) continue;
      if (r <= 0) return false;
      d += static_cast<uint64_t>(r);
    }
  }
  return true;
}

void IqExpertStore::drop(int m, int e) const {
  check(m, e, 0);
  if (direct_) return;
  const auto t0 = clk::now();
  const Slot &s = slots_[static_cast<size_t>(m)];
  const Part *parts[3] = {&s.gate, &s.up, &s.down};
  const uint64_t per[3] = {s.gu_expert, s.gu_expert, s.dn_expert};
  for (int k = 0; k < 3; ++k) {
    const Shard &sh = shards_[static_cast<size_t>(parts[k]->shard)];
    discard_pages(sh.map, sh.fd, parts[k]->offset + e * per[k], per[k]);
  }
  dropped_bytes_ += 2 * s.gu_expert + s.dn_expert;
  drop_ns_ += ns_since(t0);
}

int64_t IqExpertStore::verify(int threads) const {
  if (!loaded_) fail("not loaded");
  if (hash_.empty()) fail("verify() needs load(..., hash = true)");
  if (moved_) throw std::logic_error("iq expert store: verify() after the live exchange moved blobs");
  const int L = cfg_.layers, E = cfg_.experts;
  std::atomic<int64_t> bad{0};
  std::vector<uint8_t> back;
  for (int c = 0; c < cards_; ++c)
    for (int m = 0; m < L; ++m) {
      const int h = hot_[static_cast<size_t>(m)];
      if (h == 0) continue;
      const size_t S = slots_[static_cast<size_t>(m)].lay.stride;
      const uint8_t *base = dev_[static_cast<size_t>(c) * L + m];
      if (fab_ != nullptr) {
        back.resize(static_cast<size_t>(h) * S);
        std::vector<l0::Queue::CopyOp> ops;
        add_chunked(ops, back.data(), base, back.size());
        l0::Queue &q = fab_->copy(static_cast<size_t>(c));
        settle(q, "verify");
        q.copy_batch(ops, false);
        settle(q, "verify read back");
        base = back.data();
      }
      parallel_for(E, threads, [&](int64_t e) {
        const size_t k = key(m, static_cast<int>(e));
        if (is_hot_[k] && blob_hash(base + static_cast<size_t>(slot_[k]) * S, S) != hash_[k * cards_ + c]) bad.fetch_add(1);
      });
    }
  for (const auto &s : shards_) {
    struct stat st {};
    if (::stat(s.path.c_str(), &st) != 0 || static_cast<uint64_t>(st.st_size) != s.size || static_cast<int64_t>(st.st_mtime) != s.mtime) bad.fetch_add(1);
  }
  return bad.load();
}

}  // namespace xenithium::arch::common
