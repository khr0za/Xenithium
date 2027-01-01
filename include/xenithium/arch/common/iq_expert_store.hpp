// Xenithium · the GGUF IQ routed experts (GLM-5.3-Flash, DeepSeek-V4.1-Flash): hot experts on the cards, cold experts in
// place.
//
// The experts stay in the GGUF shards, bit for bit. native/XIQ.json (written by blueshift-bake gguf-pack) gives, for each
// MoE slot m, the shard file, offset and bytes of its gate, up and down tensors. The store:
//   - maps every shard read-only and shared (the page cache is the cold store);
//   - measures eligible MXFP4 tensors before placement. Each layer reserves enough space for its largest
//     card sections, including groups with raw scales. Only the GPU blobs use the E8M0 palette.
//   - picks the hot set by count / expert bytes, highest first. Ties use lower m, then lower expert ID.
//     Native DeepSeek MXFP4 also fills any gap after the ranked prefix with smaller blobs that fit.
//   - reads each hot expert with O_DIRECT (many reads at once: the NVMe sleeps when it is idle), cuts it into one card
//     blob per card ([gate rows][up rows][down rows], kernels::IqBlobLayout) in pinned staging, and copies the staging
//     to VRAM;
//   - drops the hot experts' pages from the page cache (POSIX_FADV_DONTNEED), so only cold experts stay there;
//   - reads the cold experts' pages into the page cache at the end (MADV_POPULATE_READ), best rank first: all of them
//     during load (populate), or up to warm_gib on a background thread after load (for a model whose cold experts do
//     not all fit the page cache).
// An expert is hot on all cards or cold on all cards (TP). A kernel on a card never reads a cold expert: the CPU pool
// reads it through resolve (fixed slab or map) or pin (a cache that can move an expert).
//
// Live exchange (default off: spares = 0). load() keeps `spares` free card blobs for each distinct blob size, inside
// hot_bytes_per_card. One exchange in slot m (the engine moves the bytes, the store keeps the books):
//   spare_take(m, to) -> gather/copy the entering expert's card blobs to to[c] -> relocate(m, in, to, true)
//   -> old = card_blob(m, out, c) for each c -> relocate(m, out, nullptr, false) -> spare_put(m, old)
//
// THREAD RULE. relocate, spare_take, spare_put, and every call that reads the placement (hot, hot_count, hot_bytes,
// max_cold, card_blob, spares_free, verify) run on one thread only (the engine thread), at a step boundary, when no
// CPU pool request is active. gather, prefetch, drop, cold_view, resolve, layout and handle can run on any thread.
// Resolve and resident advice can read the full slab when live exchange is off and the placement is fixed.
//
// The background read (warm_gib) uses only the manifest, the map and the cold list taken at load; the destructor stops
// it and waits for it.
//
// The cold pre-warm (start_cold_prewarm; load never starts it, glm53 does): one thread gives the cold experts' GGUF
// ranges to the kernel (POSIX_FADV_WILLNEED: the kernel reads them into the page cache, the call does not wait), inside
// a byte bound. It uses only a copy of the ranges taken at the start; the destructor stops it and waits for it.
//
// The direct cache (IqStoreOptions::direct_lru; deepseek41: the cold experts do not fit the page cache). The cold experts
// then live in a slab of anonymous memory, one slot for each cached expert, and the page cache holds none of them: no
// read of a cold expert goes through the map, and no WILLNEED / DONTNEED call names an expert shard.
//   - XEN_DIRECT_LRU: 0 = off (the map, as before); 1 = on; not set = on when the cold experts' bytes are above the
//     cache's size.
//   - XEN_DIRECT_CACHE_GIB: the slab's size; not set = min(room of the cgroup tree (iq_cgroup_room) - 10 GiB,
//     MemAvailable - 22 GiB). A slot = the largest expert's three 4 KiB-aligned ranges (DeepSeek Q4_K_M: 22,962,176 B).
//   - XEN_DIRECT_READERS (default 4): the reader threads. Each read is one expert: three O_DIRECT preads (gate, up,
//     down; each range grown outward to 4 KiB) on the shard's O_DIRECT descriptor into the expert's slot, for all
//     cards and all rows at once. The views of the cards point into the slot (the leading bytes skipped, the down rows at
//     the GGUF's full row stride).
//   - pin(handle, card): the view, held in place until unpin. A cached expert is a hit; another one takes a free slot or
//     evicts an expert that nobody holds (a clock: counter 2 for a warm expert and for a decode hit, 1 for a decode
//     miss) and queues its read. It never waits. When every slot is held, it gives the map's view (overflow).
//   - scan(true) (deepseek41: inside a prompt): a miss gets counter 0 and takes a free slot, else the slot with the
//     lowest counter that nobody holds; it lowers no counter, and a hit raises none. So a long prompt reuses its own
//     slots and the decode experts stay.
//   - The warm read (warm_gib) fills at most 80 % of the slots, through the same readers, behind the pins' reads.
// pin, unpin, scan, gather_cards and prefetch may run on any thread.
//
// The full slab (IqStoreOptions::direct_full; glm53: all the cold experts fit the host memory). The direct cache then
// holds EVERY cold expert, and no cold expert is read from the drive after load():
//   - Each cold expert has its own extent of the slab: the three 4 KiB-aligned ranges of the largest expert of its slot
//     m (a size class for each slot; glm53: an expert's bytes are a multiple of 4 KiB, so every expert of a slot has
//     the same ranges and the class is exact). UD-IQ4_XS on 4 cards: 42-46 GiB, where slots of the largest expert's
//     size would take 56-60 GiB.
//   - It is used when the extents (and the spare extents below) fit the cache's size (XEN_DIRECT_CACHE_GIB, or the
//     automatic bound above) less IqStoreOptions::host_reserve_bytes. If they do not fit, the cache above (slots of one
//     size, the clock) is made in its place, and its warm read starts. XEN_DIRECT_LRU=0 turns both off.
//   - load() reads every cold expert before it returns (XEN_DIRECT_READERS readers, best rank first; an expert that the
//     route counts never picked is read too). There is no eviction, no warm cutoff and no 80 % cap.
//   - pin() of a cold expert is always a hit. pin() of a hot expert (a late pool request after an exchange) gets the
//     map's view and counts as overflow. IqDirectStats::late_reads and ::overflow stay 0 when no read reached the drive
//     after load().
//   - Live exchange, no drive read. `spares` spare extents exist for each extent size. The entering expert's card blobs
//     come from its extent (gather_cards). The leaving expert's bytes come back from VRAM: back_take gives a spare
//     extent, the caller copies the expert's card blobs from the cards to host memory, back_fill writes them into the
//     extent as GGUF bytes (the inverse of the card cut: the card blobs of an expert cover each of its bytes), and
//     relocate(m, expert, nullptr, false, extent) makes the extent the expert's place. relocate(m, expert, to, true)
//     makes the entering expert's extent a spare.
//   - XEN_IQ_DN_PACK (default on; 0 = off). In a slot whose cards' parts tile a down row (IqBlobLayout::h_pad 0: glm53),
//     an extent holds the expert's down data by card: [card][output row][dn_row_bytes], the native down sections
//     one after the other, in place of the GGUF order [output row][card]. The same bytes in the same memory (a reader
//     repacks an expert in place before its `ready`). A pin's view then has dn_stride = dn_row_bytes (iq4_xs on 4 cards:
//     272 B in place of 1,088 B; q6_k: 420 B in place of 1,680 B). For MXFP4, gather_cards encodes palette sections
//     and back_fill restores their native bytes. The map and the buffer of an O_DIRECT read keep the GGUF order.
//   - Native DeepSeek MXFP4 with packing enabled stores [socket][extent][card][gate, up, down].
//     The reader removes file alignment padding as it fills each range. TP8 gives each socket half the bytes.
//     TP4 puts the whole stage on its socket. If binding fails the packed layout uses the default memory policy.
//   - SPARE RULE. A spare extent still holds the bytes of the expert that left it, and a pool request that pinned that
//     expert before the relocate can still read them. So back_take gives only an extent that no pin holds, and after
//     load() only back_fill writes to the slab (to an extent that back_take gave).
// back_take and back_fill may run on any thread.
//
// The host mirror (XEN_DIRECT_MIRROR=1, default off): the full slab with an extent for every expert of the stage, hot
// ones too, and no spare extents. An exchange then copies the entering expert to the cards and copies nothing back: the
// leaving expert's extent still holds its bytes. It needs live exchange (spares > 0) and the room for every expert
// (UD-Q4_K_XL: 269 GiB). Without either, load() prints one line and makes the full slab above.
//
// Late cold layers (XEN_COLD_LAYER_MIN=N, default off): every expert of the model layers below N is on the cards, and
// cold experts are only in layers N and above. layer_all_resident(layer) tells the caller which layers have none.
//
// Host mode (the constructor without a Fabric): no card is used. The hot card blobs go to host memory in place of
// VRAM, and card_blob returns a host pointer. For tests and tools on a computer without cards.
#pragma once

#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <deque>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "xenithium/kernels/moe/moe_iq.hpp"

namespace xenithium {
class Fabric;
}

namespace xenithium::arch::common {

struct IqStoreConfig {
  int first_layer = 3, layers = 42, experts = 288, hidden = 4096, inter = 2048, cards = 2;
};

// Native MXFP4 in the resident slab. Each group of four cards has its own
// range. Each card owns equal numbers of bytes in gate, up and down.
// Device offsets can refer to palette data and do not apply to these bytes.
struct IqMxSlab {
  size_t matrix_bytes = 0, socket_bytes = 0;
  uint32_t row_bytes = 0;

  IqMxSlab() = default;
  IqMxSlab(const kernels::IqBlobLayout &l, size_t slots)
      : matrix_bytes(size_t(l.hidden) * l.dn_row_bytes()), socket_bytes(slots * 4 * 3 * matrix_bytes),
        row_bytes(static_cast<uint32_t>(l.dn_row_bytes())) {}

  size_t offset(size_t slot, int card) const {
    return size_t(card / 4) * socket_bytes + (slot * 4 + card % 4) * 3 * matrix_bytes;
  }
  kernels::IqExpertView view(const uint8_t *slab, size_t slot, int card) const {
    const uint8_t *p = slab + offset(slot, card);
    return {p, p + matrix_bytes, p + 2 * matrix_bytes, row_bytes};
  }
  void pack(uint8_t *slab, size_t slot, int cards, const uint8_t *gate, const uint8_t *up, const uint8_t *down) const {
    for (int c = 0; c < cards; ++c) {
      uint8_t *p = slab + offset(slot, c);
      std::memcpy(p, gate + c * matrix_bytes, matrix_bytes);
      std::memcpy(p + matrix_bytes, up + c * matrix_bytes, matrix_bytes);
      const uint8_t *src = down + size_t(c) * row_bytes;
      for (size_t i = 0; i < matrix_bytes; i += row_bytes)
        std::memcpy(p + 2 * matrix_bytes + i, src + i * cards, row_bytes);
    }
  }
};

// Find the best remaining expert that fits. The native MXFP4 palette can
// give layers different strides. Keep the ranked prefix and use any gap
// for smaller blobs. The same rule seeds the next-layer cold prediction.
inline size_t iq_best_cold(const std::vector<size_t> &bytes, int experts, int first, int end, uint64_t room,
                           const std::vector<double> &scores, const std::vector<uint8_t> &hot, int gap_first = 0,
                           int gap_end = 0) {
  size_t best = hot.size();
  for (int m = first; m < end; ++m) {
    if (bytes[m] > room || (gap_first <= m && m < gap_end)) continue;
    for (int e = 0; e < experts; ++e) {
      const size_t i = size_t(m) * experts + e;
      if (!hot[i] && (best == hot.size() || scores[i] > scores[best])) best = i;
    }
  }
  return best;
}

// Visit at most 80 cache lines in the caller's card view. Touch two
// lines per 4 KiB in gate and up. Down can have a full GGUF row stride.
template <class Hint>
inline void iq_cold_lines(const kernels::IqBlobLayout &l, const kernels::IqExpertView &v, Hint hint) {
  const size_t bytes = size_t(l.inter_c()) * l.gu_row_bytes();
  for (size_t page = 0; page < bytes && page < 16 * 4096; page += 4096) {
    for (size_t b = page; b < bytes && b < page + 128; b += 64) {
      hint(v.gate + b);
      hint(v.up + b);
    }
  }
  for (int r = 0; r < l.hidden && r < 16; ++r) hint(v.down + size_t(r) * v.dn_stride);
}

// One poller owns the history for each card. Each cold ID has one
// candidate successor and a saturating vote count. Only consecutive cold
// requests with adjacent layer IDs train a transition. There is no step ID.
class IqColdPredictor {
 public:
  struct Batch {
    int layer = -1, count = 0;
    std::array<int, 32> ids{};
  };

  void init(int first, int end, int experts) {
    first_ = first;
    end_ = end;
    experts_ = experts;
    last_ = -1;
    used_ = 0;
    edges_.assign(size_t(end - first) * experts, Edge{});
  }

  // Copy only cold handles for the first valid layer. Never retain a
  // pointer into the mailbox after the poller completes the request.
  Batch decode(const uint64_t *handles, int n, const std::vector<int> &slots) const {
    Batch batch;
    if (!handles || slots.size() < size_t(end_) * experts_) return batch;
    for (int i = 0; i < n && i < int(batch.ids.size()); ++i) {
      const uint64_t h = handles[i];
      if (!(h >> 63)) continue;
      const int layer = static_cast<int>((h >> 32) & 0x7FFFFFFFu);
      const uint32_t e = static_cast<uint32_t>(h);
      if (layer < first_ || layer >= end_ || e >= uint32_t(experts_)) continue;
      if (slots[size_t(layer) * experts_ + e] < 0) continue;
      if (batch.layer < 0) batch.layer = layer;
      if (layer == batch.layer) batch.ids[batch.count++] = static_cast<int>(e);
    }
    return batch;
  }

  // Return at most one cold ID in layer m + 1. A negative slot identifies
  // a hot expert. The caller supplies the fixed slab's global slot table.
  int predict(int m, const int *ids, int n, const std::vector<int> &slots, int fallback = -1) {
    if (!ids || n <= 0 || m < first_ || m >= end_ || slots.size() < size_t(end_) * experts_) return -1;
    auto cold = [&](int layer, int e) {
      return e >= 0 && e < experts_ && slots[size_t(layer) * experts_ + e] >= 0;
    };
    std::array<int, 4> current{};
    int count = 0;
    for (int i = 0; i < n && i < 32 && count < 4; ++i) {
      if (!cold(m, ids[i])) continue;
      int j = 0;
      while (j < count && current[j] != ids[i]) ++j;
      if (j == count) current[count++] = ids[i];
    }
    if (!count) return -1;
    if (used_ && last_ == m - 1) {
      for (int j = 0; j < used_; ++j) {
        Edge &edge = edges_[size_t(last_ - first_) * experts_ + prev_[j]];
        if (!edge.votes) edge.id = current[0];
        if (edge.id != current[0]) --edge.votes;
        else if (edge.votes < 7) ++edge.votes;
      }
    }
    last_ = m;
    prev_ = current;
    used_ = count;
    if (m + 1 == end_) return -1;
    int best = cold(m + 1, fallback) ? fallback : -1;
    int votes = 1;  // Require two observations to override the profile.
    for (int j = 0; j < count; ++j) {
      const Edge &edge = edges_[size_t(m - first_) * experts_ + current[j]];
      if (edge.votes > votes && cold(m + 1, edge.id)) {
        best = edge.id;
        votes = edge.votes;
      }
    }
    return best;
  }

 private:
  struct Edge {
    int id = -1, votes = 0;
  };
  int first_ = 0, end_ = 0, experts_ = 0, last_ = -1, used_ = 0;
  std::array<int, 4> prev_{};
  std::vector<Edge> edges_;
};

struct IqStoreOptions {
  std::string model_dir;                      // <OUT>: reads native/XIQ.json
  int64_t hot_bytes_per_card = -1;            // VRAM for card blobs on each card; -1 = all
  const std::vector<double> *rank = nullptr;  // route counts [layers][experts] (model/route_counts.hpp); null = even split
  int threads = 16;                           // reader threads of the gather and of the populate
  bool populate = true;                       // read the cold experts' pages into the page cache at load
  bool hash = false;                          // keep a hash of each hot card blob (for verify())
  int spares = 0;                             // live exchange: free card blobs for each distinct blob size, on each
                                              // card, taken out of hot_bytes_per_card before the placement. 0 = none
  double warm_gib = 0;                        // > 0: after load, a background thread reads the cold experts into the
                                              // page cache, best rank first, up to this size (and MemAvailable - 4 GiB).
                                              // Use with populate = false
  int warm_threads = 8;                       // threads of that read; each reads whole experts (8 threads: 4.0 GB/s on
                                              // one NVMe drive)
  bool direct_lru = false;                    // the direct cache may be used (the header comment; XEN_DIRECT_LRU decides)
  bool direct_full = false;                   // with direct_lru: the full slab when it fits (the header comment). With
                                              // populate = false: when no direct cache is made, load() populates
  uint64_t host_reserve_bytes = 0;            // host memory that the caller takes later (prefix-cache snapshots): the
                                              // direct cache's size is smaller by this
  // Pipeline stage: own MoE slots [first_layer, end_layer). Zero end means all remaining slots.
  // The manifest, ranks and cold handles keep their original slot numbers.
  int first_layer = 0, end_layer = 0;
  // Slots [gap_first, gap_end) inside that range belong to another stage (deepseek41's A, B, A layout).
  int gap_first = 0, gap_end = 0;
};

// The direct cache's counters, from load on. A pin counts once for each card that asks.
struct IqDirectStats {
  bool on = false;
  int slots = 0, free_slots = 0, readers = 0;
  uint64_t slot_bytes = 0;
  uint64_t hits = 0;         // pins of an expert whose bytes were in place
  uint64_t shared = 0;       // pins of an expert whose read ran (another card's miss, the warm read)
  uint64_t misses = 0;       // pins that started a read
  uint64_t overflow = 0;     // pins that got the map's view: every slot was held
  uint64_t evictions = 0;
  uint64_t reads = 0;        // experts read (pins' misses, the warm read, the exchange)
  uint64_t read_bytes = 0;   // bytes the O_DIRECT preads returned (the 4 KiB-aligned ranges)
  uint64_t buffered = 0;     // ranges that O_DIRECT refused and a buffered pread read
  double busy_s = 0;         // wall time with one read or more in flight: read_bytes / busy_s = the drive's rate
  double max_read_ms = 0;    // the longest pread
  uint64_t warm_experts = 0; // experts the warm read put in the cache
  // The full slab (slots = the cold experts' extents + the spare extents, free_slots = the spare extents, slot_bytes =
  // the largest extent).
  bool full = false;
  uint64_t slab_bytes = 0;      // all extents
  uint64_t late_reads = 0;      // experts read from the drive after load() (0 = every read came from the slab)
  uint64_t late_read_bytes = 0; // their O_DIRECT bytes
  uint64_t backs = 0;           // leaving experts written into an extent from their card blobs (back_fill)
};

struct IqStoreStats {
  double load_s = 0;                // wall time of load()
  double alloc_s = 0;               // VRAM (or host blob) and staging allocations
  double gather_s = 0;              // reads of the hot experts + cut into card blobs + copies to the cards
  double h2d_wait_s = 0;            // load thread: waits for the copy engine
  double populate_s = 0;            // MADV_POPULATE_READ of the cold experts
  uint64_t read_bytes = 0;          // bytes read from the drive for the hot experts (4 KiB aligned ranges)
  uint64_t h2d_bytes = 0;           // bytes to the cards, all cards (host mode: bytes to the host blobs)
  // MXFP4 stride savings at load across this stage's cards, after raw panels and padding. Excludes spares.
  uint64_t mx_hot_saved_bytes = 0;  // compared with the same hot set in native format
  uint64_t mx_all_saved_bytes = 0;  // if all experts in this stage were resident
  uint64_t mapped_bytes = 0;        // the shard maps (all shards, whole files)
  uint64_t cold_bytes = 0;          // the cold experts' bytes in the GGUF (all cards)
  uint64_t populated_bytes = 0;     // of cold_bytes: the bytes given to MADV_POPULATE_READ
  int buffered_reads = 0;           // reads that O_DIRECT refused and that were done buffered
  int64_t spare_bytes = 0;          // spare blobs on each card (live exchange), inside hot_bytes_per_card
  // Counted from load on (any thread). Bytes are whole expert ranges; times are the sums of the calls' wall times.
  uint64_t warm_bytes = 0;          // the background read (warm_gib): bytes read into the page cache so far
  double warm_s = 0;                // its wall time so far (from the end of load)
  bool warm_done = false;           // it ended (budget reached, all cold experts read, or stopped)
  uint64_t warm_errors = 0;         // of its experts: a pread failed or came short (the rest of that expert is not read)
  uint64_t prefetch_bytes = 0;      // prefetch() calls (direct cache: the exchange's reads)
  uint64_t cold_advise_bytes = 0;   // advise_cold(): expert bytes given to POSIX_FADV_WILLNEED
  double prefetch_s = 0;
  uint64_t dropped_bytes = 0;       // drop() calls
  double drop_s = 0;
  uint64_t prewarm_planned_bytes = 0;  // start_cold_prewarm: the whole pages of the experts it took (<= max_bytes)
  uint64_t prewarm_bytes = 0;       // of them: given to POSIX_FADV_WILLNEED so far
  double prewarm_s = 0;             // its wall time (set when it ends)
  bool prewarm_done = false;        // it ended (all given, stopped, or MemAvailable under the keep); false = never started
};

// The cold pre-warm keeps this much MemAvailable: its bound is MemAvailable less this, and it ends when MemAvailable
// falls below this.
constexpr uint64_t kIqPrewarmKeep = 20ull << 30;

// The room for new pages under the cgroup v2 limits, in bytes: the smallest min(memory.high, memory.max) - the memory
// in use (0 when over) of the cgroup `path` (as in /proc/self/cgroup, "/a/b") and each ancestor up to the root, read
// under `root` (/sys/fs/cgroup). A level with no limit or no readable file is skipped. UINT64_MAX when no level has a
// limit. The ancestors count: a 68 GiB slice above a 72 GiB scope stops the scope at 68 GiB. Page-cache pages are
// charged to the cgroup that reads them first, and the kernel reclaims a cgroup's oldest pages above memory.high.
// In use = memory.current less the page cache the kernel reclaims first (memory.stat; none when it cannot be read):
//   in `path`        its inactive_file (pages read once)
//   in an ancestor   inactive_file + active_file, less the active_file of `path`: an exited sibling scope leaves its
//                    page cache charged to the slice (core5: 69 of 70.6 GB, 31 GB of it active)
// So anonymous, shared and kernel memory count at every level, and so do the active file pages of `path`.
uint64_t iq_cgroup_room(const std::string &root, const std::string &path);

// The CPU pools' batch read-ahead, off their threads: one background thread calls `run` with the newest list given to
// post(). post() never waits: it copies the list when the mailbox's lock is free and drops it otherwise, and a list the
// thread did not take yet is replaced. So a `run` that blocks (POSIX_FADV_WILLNEED in the kernel's reclaim) delays only
// later lists, never the caller. The destructor stops the thread after the call in flight.
class IqAdviseWorker {
 public:
  using Run = std::function<void(const uint64_t *handles, int n)>;
  explicit IqAdviseWorker(Run run);
  IqAdviseWorker(const IqAdviseWorker &) = delete;
  IqAdviseWorker &operator=(const IqAdviseWorker &) = delete;
  ~IqAdviseWorker();
  bool post(const uint64_t *handles, int n);  // false: dropped (the lock was taken, or n < 1)

 private:
  Run run_;
  std::mutex mu_;
  std::condition_variable cv_;
  std::vector<uint64_t> next_;  // the list to run; empty = none
  bool stop_ = false;
  std::thread thread_;
};

// One byte range of an open file.
struct IqFileRange {
  int fd;
  uint64_t offset, bytes;
};
enum class IqAdviseEnd { all, bound, stopped, low_memory };
// The range walker of the cold pre-warm. Gives the whole pages of each range, in order, to POSIX_FADV_WILLNEED in calls
// of at most 128 KiB (the kernel reads them into the page cache; the call does not wait for the reads). `advised` = the
// bytes given so far (whole pages; a page that two ranges share counts twice); it never passes max_bytes. Before each
// call it reads `stop`. min_avail > 0: after each 1 GiB it reads MemAvailable and ends when that is below min_avail.
// 128 KiB, not more: one WILLNEED call reads at most max(read_ahead_kb, max_sectors_kb) of its range and ignores the
// rest with no error (Linux 7.3, both 128 KiB, the kernel's defaults: a 64 MiB call read 128 KiB).
IqAdviseEnd iq_advise_ranges(const std::vector<IqFileRange> &ranges, uint64_t max_bytes, uint64_t min_avail, const std::atomic<bool> &stop,
                             std::atomic<uint64_t> &advised);

// The placement rule alone (no I/O). blob_bytes[m] = one card blob of slot m (IqBlobLayout::stride); experts per slot;
// budget = bytes of card blobs for each card (-1 = all). Returns hot flags [m][expert].
// Only slots in [first, end) compete for this budget. Zero end extends to the last slot.
// rank given: sort (m, e) by rank[m][e] / (cards * blob_bytes[m]), highest first; ties: lower m, then lower e. Take
// experts in that order and stop at the first one that does not fit (so the hot set is always a prefix of the order).
// rank null: an even split. Round robin over m (m = 0, 1, ...), each slot takes its next lowest expert id; stop at the
// first one that does not fit.
std::vector<uint8_t> iq_hot_set(const std::vector<size_t> &blob_bytes, int experts, int cards, int64_t budget,
                                const std::vector<double> *rank, int first = 0, int end = 0);

// One blob of a staging batch: its destination allocation (an id, e.g. the slot m), dst and src address, bytes.
struct IqCopyBlob {
  int alloc;
  uint8_t *dst;
  const uint8_t *src;
  size_t bytes;
};
// One copy op (as l0::Queue::CopyOp).
struct IqCopy {
  uint8_t *dst;
  const uint8_t *src;
  size_t bytes;
};
// The copy ops of one batch (blobs in job order). Neighbour blobs merge into one run only when dst and src are both
// contiguous AND the two blobs have the same alloc. A Level Zero copy range must lie in one allocation: a range over two
// neighbouring allocations fails at append with ZE_RESULT_ERROR_OUT_OF_DEVICE_MEMORY. Each run is cut into ops of at
// most chunk bytes.
std::vector<IqCopy> iq_copy_ops(const std::vector<IqCopyBlob> &blobs, size_t chunk);

class IqExpertStore {
 public:
  IqExpertStore(Fabric &, const IqStoreConfig &);
  explicit IqExpertStore(const IqStoreConfig &);  // host mode: host buffers in place of VRAM
  IqExpertStore(const IqExpertStore &) = delete;
  IqExpertStore &operator=(const IqExpertStore &) = delete;
  ~IqExpertStore();

  // Call once. Throws when XIQ.json does not match the config, or a shard's size or mtime differs from XIQ.json.
  void load(const IqStoreOptions &);
  const kernels::IqBlobLayout &layout(int m) const;  // m = MoE slot
  int hot_count(int m) const;
  // True when every expert of this model layer is on the cards, so its MoE needs no CPU request. False before load() and
  // for a layer outside this stage. Live exchange swaps two experts of one slot, so the answer is fixed after load().
  bool layer_all_resident(int layer) const;
  int64_t hot_bytes(int card) const;  // bytes of the hot card blobs on this card now (sum of hot count x stride)
  int max_cold(int *m = nullptr) const;  // the largest cold count of one slot; *m = the first slot with it
  bool hot(int m, int expert) const;
  // The direct cache (the header comment). direct() is fixed at load. pin: for the CPU pool, in place of resolve (cache
  // off: resolve's view, nothing held). unpin: the slot of a pin (IqPin::slot >= 0).
  bool direct() const { return direct_; }
  // Leave the pool's pin callback null for a fixed slab. A moving cache
  // (LRU or live exchange) still needs a pin for the duration of each job.
  // Not the host mirror: after load() no extent moves or changes.
  bool needs_pin() const { return direct_ && (!dfull_ || (!dmirror_ && !spare_pools_.empty())); }
  kernels::IqPin pin(uint64_t handle, int card);
  void unpin(int slot);
  void scan(bool on) { scan_.store(on, std::memory_order_relaxed); }
  IqDirectStats direct_stats(bool take_max = false) const;  // take_max: max_read_ms starts again at 0
  // The full slab (the header comment). full() is fixed at load. full_line: "full slab: 4,136 extents (32 spare) in
  // 45.71 GiB; after load: 0 experts read from the drive (0 B), 0 pins through the map, 12 experts back from VRAM; ...".
  // The host mirror gives false: its exchange needs no back_take, no back_fill and no copy from the cards.
  bool full() const { return dfull_ && !dmirror_; }
  bool mirror() const { return dmirror_; }
  std::string full_line() const;
  // One exchange in slot m, the leaving expert. back_take: a spare extent of slot m's size that no pin holds (-1: none,
  // or no full slab). back_fill: writes the expert's bytes into the taken extent from its card blobs (blobs[c]:
  // layout(m).stride bytes of host memory, as card_blob's bytes), in the extent's layout (the header comment).
  int back_take(int m);
  void back_fill(int m, int expert, int extent, const uint8_t *const *blobs);
  // The exchange's entering expert: its card blobs of all cards to dst[c] (each as gather). Cache on: from the cache
  // when it holds the expert (no drive read; that slot is then the first to go), else from an O_DIRECT read into a
  // buffer of the calling thread. false: the read failed.
  bool gather_cards(int m, int expert, uint8_t *const *dst);
  // Hot only: the device pointer (host mode: a host pointer). nullptr for a cold expert.
  const uint8_t *card_blob(int m, int expert, int card) const;
  // A view into the GGUF map (dn_stride = inter / 256 * iq_block_bytes(dn)). Valid for every expert; kernels on the
  // cards must not read it, the CPU pool reads it for cold experts.
  kernels::IqExpertView cold_view(int m, int expert, int card) const;
  static uint64_t handle(int m, int expert) { return 0x8000000000000000ull | (uint64_t(m) << 32) | uint32_t(expert); }
  // For the CPU pool: the fixed slab when present, else the map. Throws on a bad handle.
  kernels::IqExpertView resolve(uint64_t handle, int card) const;
  // The live exchange, all cards together. hot = true: the expert's card blob on card c is at to[c] from now (the caller
  // wrote it there, for example with gather). hot = false: the expert is cold (to is not used; it may be null).
  // The hot counts follow. verify() refuses after a move. Full slab: hot = true makes the expert's extent a spare;
  // hot = false needs `extent`, taken with back_take and written with back_fill for this expert.
  void relocate(int m, int expert, uint8_t *const *to, bool hot, int extent = -1);
  // Live exchange (engine thread). spare_take: a free card blob on each card whose stride fits slot m (the smallest
  // such size that has a free blob; the same index on every card), to to[0 .. cards-1]. false: none free.
  bool spare_take(int m, uint8_t **to);
  // Gives back one card blob on each card (blobs[c]): a blob from spare_take, or a blob that card_blob gave for an
  // expert of any slot before that expert became cold. It goes to the free list of its own size. Throws on a pointer
  // that is not the start of a blob of this store, on a blob that is free already, on a blob that a hot expert uses,
  // and when the cards' blobs are not the same index. m: for the message only.
  void spare_put(int m, uint8_t *const *blobs);
  // Free card blobs on each card now: all sizes (stride < 0), or the size `stride` only.
  int spares_free(int64_t stride = -1) const;
  // Reads the expert's 3 GGUF ranges into the page cache (buffered pread; a drive read if they are not there).
  // false: the read failed (the caller drops the exchange). Any thread. Direct cache on: queues the expert's read into
  // the cache (no wait; nothing when no slot is free of holders) and returns true.
  bool prefetch(int m, int expert);
  // The CPU pool's batch read-ahead of one request's cold experts (handles as for resolve). It only hands the list to
  // the store's advise thread (IqAdviseWorker: no wait, the newest list wins) and returns the experts handed over (0:
  // dropped). That thread advises an expert when no list named it in the last 50 ms (each card's pool sends the same
  // list) and mincore finds a page of its 3 GGUF ranges out of the page cache (POSIX_FADV_WILLNEED; at most
  // XEN_COLD_PREFETCH_MAX experts of a list, default 16). Any thread. Direct cache on: does nothing, returns 0.
  int advise_cold(const uint64_t *handles, int n) const;
  // For a fixed resident slab only. One writer per stage-local card.
  // No pin, I/O, allocation or wait in the poller's callback.
  int advise_cold(int layer, const int *expert_ids, int count, int card = 0);
  void *cold_advice_context(int card);
  static void advise_resident(void *ctx, const uint64_t *handles, int n);
  static int advise_cold_max();  // XEN_COLD_PREFETCH_MAX (default 16), read once
  // Drops the whole pages inside the expert's 3 GGUF ranges from this map and from the page cache (MADV_DONTNEED, then
  // POSIX_FADV_DONTNEED). The bytes stay valid: a later read takes them from the drive again. Any thread. The kernel
  // keeps a page that another map still maps (another process, or another store of this process). Direct cache on: does
  // nothing (no page of a cold expert is in the page cache).
  void drop(int m, int expert) const;
  // Writes the card blob of (m, expert, card) to host memory dst (layout(m).stride bytes; padding = 0), from the map.
  // For the exchange (a cold expert that becomes hot) and for tests.
  void gather(int m, int expert, int card, uint8_t *dst) const;
  // Needs hash = true at load. Reads every hot card blob back and compares its hash with the one taken at load; checks
  // each shard's size and mtime again (one mismatch for each changed shard). Returns the mismatches.
  int64_t verify(int threads = 16) const;
  // Pauses the background read (warm_gib) for `ms` from now: each warm thread ends the expert in hand, then waits until
  // the pause ends; a later call moves the end. No effect when no read runs. Only deepseek41 calls it (XEN_DS_WARM_STOP_DECODE:
  // the read then does not compete on the drive with the CPU pool's page faults in decode); never called = as before.
  // warm_s counts the paused time too.
  void hold_warm(double ms);
  // The cold pre-warm (engine thread: it reads the placement). Takes the experts that are cold now, best rank first
  // (the populate order; no rank: by m, expert), while the whole pages of their 3 GGUF ranges fit max_bytes; whole_only:
  // takes none unless all of them fit. One background thread then runs iq_advise_ranges on a copy of those ranges with
  // min_avail = kIqPrewarmKeep, and prints one line "<tag>: cold pre-warm: ..." at its end. Returns the bytes it took
  // (0: no thread started). A call while a pre-warm runs does nothing and returns 0.
  uint64_t start_cold_prewarm(uint64_t max_bytes, bool whole_only, const std::string &tag);
  // Stops the pre-warm and waits for it (at most one advise call). Safe when none was started. Also in the destructor.
  void stop_cold_prewarm();
  // The max_bytes for start_cold_prewarm: the smaller of MemAvailable - kIqPrewarmKeep and the room of this process's
  // cgroup tree (iq_cgroup_room) - 4 GiB (0: below either keep, or MemAvailable not readable).
  static uint64_t cold_prewarm_bound();
  // Waits up to max_s seconds for the background read (warm_gib) and the cold pre-warm to end (server --wait-warm), and
  // prints one line "<tag>: --wait-warm: ..." with the bytes each read, the seconds waited and the warm read's errors
  // (the pre-warm's WILLNEED calls give no read result). true = both ended or never started. Engine thread.
  bool wait_warm(double max_s, const std::string &tag) const;
  IqStoreStats stats() const;  // a copy: the background read and other threads update some fields
  bool host_mode() const { return fab_ == nullptr; }
  int cards() const { return cards_; }

 private:
  struct Part {  // one expert tensor of one slot in the GGUF
    int shard = -1;
    uint64_t offset = 0, bytes = 0;
  };
  struct Slot {
    kernels::IqBlobLayout lay;
    Part gate, up, down;
    uint64_t gu_expert = 0, dn_expert = 0;  // bytes of one expert in the gate (or up) tensor, in the down tensor
  };
  struct Shard {
    std::string path;
    uint64_t size = 0;
    int64_t mtime = 0;
    int fd = -1, fd_direct = -1;
    uint8_t *map = nullptr;
    bool mincore_ok = false;  // mincore says "all resident" for a file that we neither own nor may write
  };
  size_t key(int m, int e) const { return static_cast<size_t>(m) * cfg_.experts + e; }
  size_t loc_idx(int card, int m, int e) const { return (static_cast<size_t>(card) * cfg_.layers + m) * cfg_.experts + e; }
  void check(int m, int e, int card) const;
  void read_manifest(const std::string &path);
  void open_shards();
  void gather_hot(const IqStoreOptions &opt);
  std::vector<size_t> cold_keys() const;
  void populate_cold(const IqStoreOptions &opt);
  void start_warm(const IqStoreOptions &opt);
  // ---- the direct cache ----
  struct DirectParts {  // an expert's gate, up, down: the 4 KiB-aligned file range, the bytes of it that must arrive (the
    int shard[3];       // last range of a shard ends past the file), the range's place in a slot, the expert's first byte in it
    uint64_t lo[3], len[3], need[3], at[3], lead[3];
  };
  struct DirectSlot {
    std::atomic<int> ready{0};  // 1: the expert's bytes are in the slot (IqPin::ready)
    int64_t key = -1;           // key(m, expert); -1 = empty (on the free list)
    int pins = 0;
    int ref = 0;                // the clock's counter
  };
  struct DirectJob {
    int slot;
    bool hold, warm;  // hold: the pin stays after the read (the pool's unpin ends it); warm: the warm read's job
  };
  enum class DirectUse { decode, scan, warm, exchange };
  DirectParts direct_parts(int m, int e) const;
  void direct_setup(const IqStoreOptions &opt);
  bool native_mx_stage() const;
  bool place_late_cold(const std::vector<size_t> &blob_bytes, int64_t budget, const std::vector<double> *rank,
                       const std::function<void(size_t)> &place);
  bool full_setup(const IqStoreOptions &opt, uint64_t bound, uint64_t one_size_bytes);
  uint8_t *dslot_ptr(int s) const { return slab_ + (dfull_ ? dext_off_[static_cast<size_t>(s)] : static_cast<size_t>(s) * dslot_bytes_); }
  kernels::IqExpertView slot_view(int s, int m, int e, int card) const;
  void direct_stop();
  void direct_reader();
  bool direct_read(int m, int e, uint8_t *buf) const;
  int direct_victim(bool scan, bool free_only);  // dmu_ held: a slot for a new expert, -1 = none
  int direct_insert(size_t k, DirectUse use, bool hold);  // dmu_ held: a slot and a queued read for an expert not cached
  kernels::IqExpertView view_of(int m, int card, const uint8_t *gate, const uint8_t *up, const uint8_t *down) const;
  void warm_direct(std::shared_ptr<std::vector<size_t>> list);
  bool read_ahead(int m, int expert) const;  // prefetch without the checks and the counters
  void stop_warm();
  void release_all();

  Fabric *fab_ = nullptr;
  IqStoreConfig cfg_;
  int cards_ = 0;
  int first_ = 0, end_ = 0;
  int gap_first_ = 0, gap_end_ = 0;
  std::vector<int> own_;  // the slots of [first_, end_) outside the gap
  bool loaded_ = false;
  std::vector<Slot> slots_;          // [m]
  std::vector<Shard> shards_;
  std::vector<int> hot_;             // [m] hot count
  std::vector<uint8_t> is_hot_;      // [m][expert]
  std::vector<int> slot_;            // [m][expert]: index in the slot's hot array (hot experts only)
  std::vector<uint8_t *> dev_;       // [card][m] hot blobs (VRAM, or host in host mode), may be null
  std::vector<uint8_t *> loc_;       // [card][m][expert] where the hot blob is now; null when cold
  std::vector<uint64_t> hash_;       // [m][expert][card], hot experts at load
  std::vector<double> order_key_;    // [m][expert] rank / expert bytes (for the populate order); empty = no rank
  struct SparePool {  // the spare blobs of one size: one allocation for each card
    size_t stride = 0;
    int count = 0;
    std::vector<uint8_t *> base;  // [card]
  };
  struct FreeBlob {  // a free blob: its size, and its pointer on each card
    size_t stride = 0;
    std::vector<uint8_t *> p;  // [card]
  };
  bool blob_of(const uint8_t *p, int card, size_t *stride, size_t *index, int64_t *id) const;
  std::vector<int> alloc_n_;         // [m] blobs in dev_[card][m] (the hot count at load)
  std::vector<SparePool> spare_pools_;
  std::vector<FreeBlob> free_;       // the free list (all sizes)
  bool moved_ = false;
  IqStoreStats stats_;
  std::vector<std::thread> warm_;
  std::atomic<bool> warm_stop_{false};
  std::atomic<int> warm_left_{0};  // warm threads still running
  std::atomic<int64_t> warm_hold_ns_{0};  // hold_warm: the warm threads wait until this steady-clock time (ns)
  mutable std::atomic<uint64_t> warm_errors_{0}, warm_bytes_{0}, warm_ns_{0}, prefetch_bytes_{0}, prefetch_ns_{0}, dropped_bytes_{0}, drop_ns_{0};
  std::thread prewarm_;  // the cold pre-warm: of the store it uses only prewarm_stop_, prewarm_done_, prewarm_bytes_, prewarm_ns_
  std::atomic<bool> prewarm_stop_{false}, prewarm_done_{false};
  std::atomic<uint64_t> prewarm_planned_{0}, prewarm_bytes_{0}, prewarm_ns_{0};
  mutable std::atomic<uint64_t> cold_advise_bytes_{0};
  struct alignas(64) ColdLane {
    IqExpertStore *store = nullptr;
    int card = 0;
    IqColdPredictor predictor;
  };
  std::vector<ColdLane> cold_lanes_;
  std::vector<int> cold_seed_;
  void advise_cold_now(const uint64_t *handles, int n) const;  // the advise thread's work on one list
  std::unique_ptr<IqAdviseWorker> advise_;  // made by load(), stopped before the shard fds close
  std::unique_ptr<std::atomic<uint64_t>[]> advised_ms_;  // [m][expert]: advise_cold's last claim (steady-clock ms)
  // ---- the direct cache. dmu_ guards the slots' key / pins / ref, the queues, the free list and the plain counters ----
  bool direct_ = false;
  std::atomic<bool> scan_{false};
  uint8_t *slab_ = nullptr;
  size_t slab_bytes_ = 0, dslot_bytes_ = 0;
  int dslots_n_ = 0, dreaders_n_ = 0;
  std::unique_ptr<DirectSlot[]> dslots_;
  std::vector<int32_t> dslot_of_;  // [m][expert]: the expert's slot, -1 = not cached
  std::vector<int> dfree_;
  mutable std::mutex dmu_;
  std::condition_variable dcv_, ddone_cv_;  // a job is queued; a read ended
  std::deque<DirectJob> dq_, dq_warm_;      // the readers take dq_ (pins, exchange) first
  std::vector<std::thread> dreaders_;
  bool dstop_ = false;
  int dhand_ = 0, dwarm_out_ = 0, dinflight_ = 0;
  std::chrono::steady_clock::time_point dbusy_t0_{};
  uint64_t dhits_ = 0, dshared_ = 0, dmisses_ = 0, doverflow_ = 0, devictions_ = 0, dreads_ = 0, dbusy_ns_ = 0, dwarm_experts_ = 0;
  mutable std::atomic<uint64_t> dread_bytes_{0}, dbuffered_{0}, dmax_ns_{0};
  // ---- the full slab. A slot is an extent: dext_off_ and dext_bytes_ are fixed at load; dfree_ holds the spare extents ----
  bool dfull_ = false;
  bool dmirror_ = false;  // XEN_DIRECT_MIRROR: with dfull_, an extent for every expert, hot ones too
  IqMxSlab dmx_;  // socket_bytes == 0 for the ordinary file-aligned extents
  std::vector<size_t> dext_off_, dext_bytes_;  // [slot] the extent's place in the slab, its size
  std::vector<size_t> dclass_;                 // [m] the extent size of slot m's experts
  bool dpack_ = false;                         // XEN_IQ_DN_PACK: the extents hold the down data by card (the header comment)
  bool dn_packed(int m) const { return dpack_ && cards_ > 1 && slots_[static_cast<size_t>(m)].lay.h_pad == 0; }
  size_t dn_card_bytes(int m) const {  // one card's down section: every output row's dn_row_bytes
    const kernels::IqBlobLayout &l = slots_[static_cast<size_t>(m)].lay;
    return static_cast<size_t>(l.hidden) * static_cast<size_t>(l.dn_row_bytes());
  }
  mutable std::atomic<uint64_t> dread_calls_{0}, dbacks_{0};  // direct_read calls; back_fill calls
  uint64_t dready_calls_ = 0, dready_bytes_ = 0;              // dread_calls_ and dread_bytes_ at the end of load()
};

}  // namespace xenithium::arch::common
