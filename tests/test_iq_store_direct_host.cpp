// Xenithium · host test of the expert store's direct cache (IqExpertStore, XEN_DIRECT_LRU) and of its full slab
// (IqStoreOptions::direct_full): no card, no model.
//
// A pack of its own: one shard of random bytes with 2 MoE slots (q4_k gate / up; q4_k and q6_k down), 8 experts each,
// hidden 256, inner 2,304 on 4 cards (576 inner columns for each card: the cards' down rows share super-blocks). Every
// tensor starts off a 4 KiB border, and the last one ends at the file's end, also off a border.
//   1. Each card's pinned view (three O_DIRECT reads for each expert, 4 readers) = the map's view, byte for byte: gate,
//      up, every down row at the full row stride. gather_cards = gather, from the cache and from a direct read.
//   2. The warm read ends at the first expert with route count 0, and fills at most 80 % of the slots.
//   3. A held slot is never evicted (every slot held: the map's view); 4 threads that pin one expert start one read.
//   4. A prompt's one-time reads (scan) evict no warm expert; the same reads as decode reads do.
//   5. The full slab, with 3 hot experts in each slot (host blobs) and 10 cold ones, 8 of them with route count 0:
//      a. The slab = the cold experts' extents + one spare extent of each size; an extent = the largest sum of an
//         expert's three 4 KiB-aligned ranges in its slot. It fits a cache of that size, and it is smaller than the same
//         number of slots of the largest size.
//      b. load() reads every cold expert, also one with count 0. Then each card's pin of each cold expert is a hit
//         with the map's bytes, and no read reaches the drive.
//      c. An exchange as ExpertExchange does it, host blobs in place of VRAM: the entering expert's card blobs come
//         from its extent; the leaving expert's bytes go from its card blobs into a spare extent, and its pins read the
//         map's bytes there. No read reaches the drive. An extent that an older pin holds is not given out.
//      d. The extents do not fit (host_reserve_bytes): the cache of slots and its warm read.
//   6. XEN_IQ_DN_PACK, on a second pack whose cards' parts tile a down row (inner 2,048 on 4 cards, as glm53; iq4_xs and
//      q6_k down). On (default): a pinned view's down rows have the stride of one card's part (272 B of 1,088 B; 420 B of
//      1,680 B), card c's rows start at c x (rows x part) of the expert's down data, and they are the map's bytes. An
//      exchange and its reverse (an expert comes back from the extent that back_fill wrote) give the map's bytes, and no
//      read reaches the drive. =0: the same with the GGUF row stride. (Pack 1's cards share super-blocks: never packed.)
// The folder: XEN_TEST_DIR, else /srv/data when it can be written (tmpfs refuses O_DIRECT: the store then reads
// buffered, and the test prints that), else /tmp.
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <thread>
#include <vector>

#include <sys/stat.h>

#include "xenithium/arch/common/iq_expert_store.hpp"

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
using arch::common::IqDirectStats;
using arch::common::IqExpertStore;
using arch::common::IqStoreConfig;
using arch::common::IqStoreOptions;
using kernels::IqPin;
using kernels::IqType;

constexpr int kHidden = 256, kInter = 2304, kExperts = 8, kCards = 4, kSlots = 2;
uint64_t g_at[kSlots][3], g_per[kSlots][3];  // make_pack: each tensor's offset in the shard and one expert's bytes

constexpr int kInterTile = 2048;  // test 6's pack: 512 inner columns for each card, so the cards' parts tile a down row (glm53)

IqStoreConfig config(int inter = kInter) {
  IqStoreConfig c;
  c.first_layer = 3, c.layers = kSlots, c.experts = kExperts, c.hidden = kHidden, c.inter = inter, c.cards = kCards;
  return c;
}

// Writes <dir>/shard.bin and <dir>/native/XIQ.json: q4_k gate / up, down rows of types dn0 (slot 0) and dn1 (slot 1).
void make_pack(const std::string &dir, int inter = kInter, IqType dn0 = IqType::q4_k, IqType dn1 = IqType::q6_k) {
  const IqType dn[kSlots] = {dn0, dn1};
  const auto name_of = [](IqType t) { return t == IqType::q4_k ? "q4_k" : t == IqType::q6_k ? "q6_k" : "iq4_xs"; };
  const char *dn_name[kSlots] = {name_of(dn0), name_of(dn1)};
  std::vector<uint8_t> bytes(1000);  // the first tensor starts at 1,000
  std::string layers;
  const std::string file = dir + "/shard.bin";
  for (int m = 0; m < kSlots; ++m) {
    const kernels::IqBlobLayout l = kernels::iq_tp_layout(kHidden, inter, kCards, IqType::q4_k, dn[m]);
    const uint64_t gu = static_cast<uint64_t>(inter) * l.gu_row_bytes() * kExperts;
    const uint64_t down = static_cast<uint64_t>(kHidden) * (inter / 256) * kernels::iq_block_bytes(dn[m]) * kExperts;
    const uint64_t n[3] = {gu, gu, down};
    const char *name[3] = {"gate", "up", "down"};
    layers += std::string(m ? "," : "") + "{\"m\":" + std::to_string(m) + ",\"layer\":" + std::to_string(3 + m) + ",\"gu\":\"q4_k\",\"dn\":\"" + dn_name[m] + "\"";
    for (int k = 0; k < 3; ++k) {
      g_at[m][k] = bytes.size(), g_per[m][k] = n[k] / kExperts;
      layers += std::string(",\"") + name[k] + "\":{\"file\":\"" + file + "\",\"offset\":" + std::to_string(bytes.size()) + ",\"bytes\":" + std::to_string(n[k]) + "}";
      bytes.resize(bytes.size() + n[k] + (m == kSlots - 1 && k == 2 ? 0 : 777));  // 777: the next tensor is off a border too
    }
    layers += "}";
  }
  uint64_t x = 0x9E3779B97F4A7C15ull;
  for (uint8_t &b : bytes) {
    x ^= x << 13, x ^= x >> 7, x ^= x << 17;
    b = static_cast<uint8_t>(x);
  }
  std::ofstream(file, std::ios::binary).write(reinterpret_cast<const char *>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
  struct stat st {};
  ::stat(file.c_str(), &st);
  std::filesystem::create_directories(dir + "/native");
  std::ofstream(dir + "/native/XIQ.json") << "{\"format\":\"XIQ1\",\"hidden\":" << kHidden << ",\"inter\":" << inter << ",\"experts\":" << kExperts
                                          << ",\"first_layer\":3,\"shards\":[{\"file\":\"" << file << "\",\"size\":" << bytes.size()
                                          << ",\"mtime\":" << static_cast<long long>(st.st_mtime) << "}],\"layers\":[" << layers << "]}";
  CHECK(bytes.size() % 4096 != 0, "the shard must end off a 4 KiB border");
}

bool wait_ready(const IqPin &p) {
  for (int i = 0; i < 100000 && p.ready != nullptr && p.ready->load() == 0; ++i) std::this_thread::sleep_for(std::chrono::microseconds(100));
  return p.ready == nullptr || p.ready->load() != 0;
}

// One card's view against the map's view of the same expert. stride: the view's down row stride (0: the map's).
bool same_bytes(const IqExpertStore &st, int m, int e, int c, const kernels::IqExpertView &v, uint32_t stride = 0) {
  const kernels::IqBlobLayout &l = st.layout(m);
  const kernels::IqExpertView w = st.cold_view(m, e, c);
  const size_t gu = static_cast<size_t>(l.inter_c()) * l.gu_row_bytes(), row = static_cast<size_t>(l.dn_row_bytes());
  bool ok = v.dn_stride == (stride ? stride : w.dn_stride) && std::memcmp(v.gate, w.gate, gu) == 0 && std::memcmp(v.up, w.up, gu) == 0;
  for (int n = 0; ok && n < l.hidden; ++n) ok = std::memcmp(v.down + static_cast<size_t>(n) * v.dn_stride, w.down + static_cast<size_t>(n) * w.dn_stride, row) == 0;
  return ok;
}

bool same_gather(IqExpertStore &st, int m, int e) {
  const size_t z = st.layout(m).stride;
  std::vector<std::vector<uint8_t>> got(kCards, std::vector<uint8_t>(z, 0xAA)), want(kCards, std::vector<uint8_t>(z, 0x55));
  uint8_t *dst[kCards];
  for (int c = 0; c < kCards; ++c) dst[c] = got[c].data(), st.gather(m, e, c, want[c].data());
  return st.gather_cards(m, e, dst) && got == want;
}

void load(IqExpertStore &st, const std::string &dir, int slots, uint64_t slot_bytes, const std::vector<double> *rank) {
  char gib[32];
  std::snprintf(gib, sizeof gib, "%.9f", static_cast<double>(static_cast<uint64_t>(slots) * slot_bytes + 4096) / static_cast<double>(1ull << 30));
  setenv("XEN_DIRECT_CACHE_GIB", gib, 1);
  IqStoreOptions o;
  o.model_dir = dir, o.hot_bytes_per_card = 0, o.populate = false, o.threads = 2, o.direct_lru = true;
  o.rank = rank, o.warm_gib = rank != nullptr ? 1 : 0;
  st.load(o);
}

// 1: every view of every expert, the counters, gather_cards
uint64_t test_bytes(const std::string &dir) {
  IqExpertStore st(config());
  load(st, dir, 64, 2 << 20, nullptr);  // 128 MiB: more slots than the 16 experts
  IqDirectStats s = st.direct_stats();
  CHECK(st.direct() && s.slots == kSlots * kExperts && s.free_slots == s.slots && s.readers == 4, "cache: on %d, %d slots, %d free, %d readers",
        static_cast<int>(st.direct()), s.slots, s.free_slots, s.readers);
  CHECK(s.slot_bytes % 4096 == 0, "slot bytes %llu", static_cast<unsigned long long>(s.slot_bytes));
  std::vector<IqPin> pins;
  for (int m = 0; m < kSlots; ++m)
    for (int e = 0; e < kExperts; ++e)
      for (int c = 0; c < kCards; ++c) pins.push_back(st.pin(IqExpertStore::handle(m, e), c));  // all at once: the 4 readers run together
  int bad = 0, in_map = 0;
  for (size_t i = 0; i < pins.size(); ++i) {
    const int m = static_cast<int>(i) / (kExperts * kCards), e = static_cast<int>(i) / kCards % kExperts, c = static_cast<int>(i) % kCards;
    if (!wait_ready(pins[i]) || !same_bytes(st, m, e, c, pins[i].view)) ++bad;
    if (pins[i].ready == nullptr || pins[i].view.gate == st.cold_view(m, e, c).gate) ++in_map;
  }
  CHECK(bad == 0 && in_map == 0, "%d of %zu pinned views differ from the map's bytes; %d point into the map", bad, pins.size(), in_map);
  s = st.direct_stats();
  CHECK(s.misses == 16 && s.hits + s.shared == 48 && s.overflow == 0 && s.reads == 16 && s.free_slots == 0,
        "first pins: %llu misses, %llu hits, %llu shared, %llu overflow, %llu reads, %d free", static_cast<unsigned long long>(s.misses),
        static_cast<unsigned long long>(s.hits), static_cast<unsigned long long>(s.shared), static_cast<unsigned long long>(s.overflow),
        static_cast<unsigned long long>(s.reads), s.free_slots);
  CHECK(s.buffered > 0 || s.read_bytes >= st.stats().cold_bytes, "O_DIRECT bytes %llu below the experts' %llu", static_cast<unsigned long long>(s.read_bytes),
        static_cast<unsigned long long>(st.stats().cold_bytes));
  CHECK(same_gather(st, 0, 5) && same_gather(st, 1, 7), "gather_cards from the cache differs from gather");
  for (const IqPin &p : pins) st.unpin(p.slot);
  const IqPin again = st.pin(IqExpertStore::handle(1, 3), 2);
  CHECK(again.ready != nullptr && again.ready->load() == 1 && st.direct_stats().misses == 16, "a second pin is a hit with no read");
  st.unpin(again.slot);
  std::printf("direct cache: %d slots x %llu B, %llu O_DIRECT bytes, %llu ranges read buffered, longest read %.2f ms\n", s.slots,
              static_cast<unsigned long long>(s.slot_bytes), static_cast<unsigned long long>(s.read_bytes), static_cast<unsigned long long>(s.buffered),
              s.max_read_ms);
  return s.slot_bytes;
}

// 2: the warm read ends at the first expert that the counts never picked
void test_warm_cutoff(const std::string &dir, uint64_t slot_bytes) {
  std::vector<double> rank(static_cast<size_t>(kSlots) * kExperts, 0.0);
  rank[1] = 9, rank[kExperts + 2] = 7, rank[kExperts + 5] = 5;
  IqExpertStore st(config());
  load(st, dir, 16, slot_bytes, &rank);
  CHECK(st.wait_warm(30, "test"), "the warm read did not end");
  const IqDirectStats s = st.direct_stats();
  CHECK(s.warm_experts == 3 && s.reads == 3 && s.free_slots == 13, "warm read: %llu experts, %llu reads, %d free (3 experts have a count)",
        static_cast<unsigned long long>(s.warm_experts), static_cast<unsigned long long>(s.reads), s.free_slots);
  CHECK(same_gather(st, 0, 0), "gather_cards from a direct read differs from gather");
  CHECK(st.direct_stats().reads == 3, "gather_cards of an expert outside the cache took a slot");
}

// 2 (the 80 % bound), 3 and 4, on 6 slots
void test_lru(const std::string &dir, uint64_t slot_bytes) {
  std::vector<double> rank(static_cast<size_t>(kSlots) * kExperts, 0.0);
  rank[1] = 900, rank[kExperts + 2] = 800, rank[kExperts + 5] = 700, rank[7] = 600, rank[2] = 5, rank[kExperts] = 4;  // 6 experts with a count
  const int warm[4][2] = {{0, 1}, {1, 2}, {1, 5}, {0, 7}};
  const auto is_warm = [&](int m, int e) {
    for (const auto &w : warm)
      if (w[0] == m && w[1] == e) return true;
    return false;
  };
  IqExpertStore st(config());
  load(st, dir, 6, slot_bytes, &rank);
  CHECK(st.wait_warm(30, "test"), "the warm read did not end");
  IqDirectStats s = st.direct_stats();
  CHECK(s.slots == 6 && s.warm_experts == 4 && s.free_slots == 2, "%d slots: warm read %llu experts, %d free (80 %% of 6 slots = 4)", s.slots,
        static_cast<unsigned long long>(s.warm_experts), s.free_slots);

  // 3: one read for 4 threads; held slots stay; every slot held: the map
  std::vector<IqPin> held;
  held.push_back(st.pin(IqExpertStore::handle(0, 1), 0));
  CHECK(held[0].ready != nullptr && held[0].ready->load() == 1 && st.direct_stats().hits == 1, "a warm expert is a hit");
  std::vector<IqPin> four(kCards);
  {
    std::vector<std::thread> th;
    for (int c = 0; c < kCards; ++c) th.emplace_back([&, c] { four[static_cast<size_t>(c)] = st.pin(IqExpertStore::handle(0, 3), c); });
    for (auto &t : th) t.join();
  }
  int bad = 0;
  for (int c = 0; c < kCards; ++c) {
    if (!wait_ready(four[static_cast<size_t>(c)]) || !same_bytes(st, 0, 3, c, four[static_cast<size_t>(c)].view)) ++bad;
    held.push_back(four[static_cast<size_t>(c)]);
  }
  s = st.direct_stats();
  CHECK(bad == 0 && s.misses == 1 && s.reads == 5, "4 threads on one expert: %d bad views, %llu misses, %llu reads", bad,
        static_cast<unsigned long long>(s.misses), static_cast<unsigned long long>(s.reads));
  held.push_back(st.pin(IqExpertStore::handle(0, 4), 0));
  for (int w = 1; w < 4; ++w) held.push_back(st.pin(IqExpertStore::handle(warm[w][0], warm[w][1]), 0));
  const IqPin over = st.pin(IqExpertStore::handle(0, 6), 1);
  s = st.direct_stats();
  CHECK(over.ready == nullptr && over.slot < 0 && over.view.gate == st.cold_view(0, 6, 1).gate && s.overflow == 1 && s.evictions == 0,
        "every slot held: the pin must give the map's view (overflow %llu, evictions %llu)", static_cast<unsigned long long>(s.overflow),
        static_cast<unsigned long long>(s.evictions));
  for (const IqPin &p : held) CHECK(wait_ready(p), "a held pin's read did not end");
  for (const IqPin &p : held) st.unpin(p.slot);

  // 4: 12 one-time reads. As a prompt's reads they leave the 4 warm experts; as decode reads they evict one
  const auto one_time_reads = [&] {
    int wrong = 0;
    for (int m = 0; m < kSlots; ++m)
      for (int e = 0; e < kExperts; ++e) {
        if (is_warm(m, e)) continue;
        const IqPin p = st.pin(IqExpertStore::handle(m, e), 3);
        if (!wait_ready(p) || !same_bytes(st, m, e, 3, p.view)) ++wrong;
        if (p.slot >= 0) st.unpin(p.slot);
      }
    return wrong;
  };
  const auto warm_misses = [&] {
    const uint64_t before = st.direct_stats().misses;
    for (const auto &w : warm) {
      const IqPin p = st.pin(IqExpertStore::handle(w[0], w[1]), 0);
      wait_ready(p);
      st.unpin(p.slot);
    }
    return st.direct_stats().misses - before;
  };
  st.scan(true);
  CHECK(one_time_reads() == 0, "a prompt's views differ from the map's bytes");
  st.scan(false);
  CHECK(st.direct_stats().evictions >= 10, "the prompt's reads must evict (%llu evictions)", static_cast<unsigned long long>(st.direct_stats().evictions));
  const uint64_t after_scan = warm_misses();
  CHECK(after_scan == 0, "a prompt's one-time reads evicted %llu of the 4 warm experts", static_cast<unsigned long long>(after_scan));
  CHECK(one_time_reads() == 0, "a decode read's views differ from the map's bytes");
  const uint64_t after_decode = warm_misses();
  CHECK(after_decode >= 1, "the control: the same reads as decode reads must evict a warm expert (the clock), %llu did", static_cast<unsigned long long>(after_decode));
}

// One exchange in the full slab with the store calls of ExpertExchange (start_copies, fill_back, finish), host blobs in
// place of VRAM: expert `in` enters (its card blobs from its extent), expert `out` leaves (its bytes into a spare extent).
// Returns the leaving expert's extent, or -1 when the entering expert's blobs or the leaving expert's pinned views
// (down rows at `stride`; 0: the map's) differ from the map's bytes.
int exchange(IqExpertStore &st, int m, int in, int out, uint32_t stride = 0) {
  uint8_t *to[kCards], *old[kCards];
  const int x = st.back_take(m);
  if (x < 0 || !st.spare_take(m, to) || !st.gather_cards(m, in, to)) return -1;
  for (int c = 0; c < kCards; ++c) old[c] = const_cast<uint8_t *>(st.card_blob(m, out, c));
  st.back_fill(m, out, x, old);
  st.relocate(m, in, to, true);
  st.relocate(m, out, nullptr, false, x);
  st.spare_put(m, old);
  bool ok = true;
  std::vector<uint8_t> blob(st.layout(m).stride);
  for (int c = 0; c < kCards; ++c) {
    st.gather(m, in, c, blob.data());
    const IqPin p = st.pin(IqExpertStore::handle(m, out), c);
    ok = ok && std::memcmp(st.card_blob(m, in, c), blob.data(), blob.size()) == 0 && p.slot == x && p.ready->load() == 1 && same_bytes(st, m, out, c, p.view, stride);
    if (p.slot >= 0) st.unpin(p.slot);
  }
  return ok ? x : -1;
}

// 5: the full slab. lru_slot_bytes: one slot of the cache of slots on this pack
void test_full(const std::string &dir, uint64_t lru_slot_bytes) {
  std::vector<double> rank(static_cast<size_t>(kSlots) * kExperts, 0.0);
  rank[1] = 900, rank[4] = 800, rank[6] = 700, rank[kExperts + 2] = 900, rank[kExperts + 5] = 800, rank[kExperts + 7] = 700;  // the 6 hot experts
  rank[2] = 5, rank[kExperts] = 4;  // 2 of the 10 cold ones have a count
  uint64_t ext[kSlots], want = 0;
  int64_t blobs = 4096;
  for (int m = 0; m < kSlots; ++m) {
    ext[m] = 0;
    for (int e = 0; e < kExperts; ++e) {
      uint64_t sum = 0;
      for (int k = 0; k < 3; ++k) {
        const uint64_t a = g_at[m][k] + static_cast<uint64_t>(e) * g_per[m][k];
        sum += ((a + g_per[m][k] + 4095) & ~4095ull) - (a & ~4095ull);
      }
      ext[m] = std::max(ext[m], sum);
    }
    want += 6 * ext[m];  // 5 cold experts and 1 spare extent
    blobs += 4 * static_cast<int64_t>(kernels::iq_tp_layout(kHidden, kInter, kCards, IqType::q4_k, m ? IqType::q6_k : IqType::q4_k).stride);  // 3 hot, 1 spare
  }
  char gib[32];
  std::snprintf(gib, sizeof gib, "%.9f", static_cast<double>(want + 4096) / static_cast<double>(1ull << 30));
  setenv("XEN_DIRECT_CACHE_GIB", gib, 1);
  IqStoreOptions o;
  o.model_dir = dir, o.hot_bytes_per_card = blobs, o.populate = false, o.threads = 2, o.rank = &rank, o.spares = 1;
  o.direct_lru = o.direct_full = true;
  {  // room for every expert, none left for the spares: every expert is hot and there is no spare blob
    IqStoreOptions all = o;
    all.hot_bytes_per_card = (blobs - 4096) / 4 * kExperts;
    IqExpertStore sa(config());
    sa.load(all);
    CHECK(sa.hot_count(0) == kExperts && sa.hot_count(1) == kExperts && sa.spares_free() == 0, "all experts fit: %d and %d hot, %d spare blobs",
          sa.hot_count(0), sa.hot_count(1), sa.spares_free());
  }
  IqExpertStore st(config());
  st.load(o);

  // a
  IqDirectStats s = st.direct_stats();
  CHECK(st.hot_count(0) == 3 && st.hot_count(1) == 3, "the pack's placement: %d and %d hot experts (3 and 3)", st.hot_count(0), st.hot_count(1));
  CHECK(st.full() && s.full && s.slab_bytes == want && s.slots == 12 && s.free_slots == 2 && s.readers == 4,
        "full slab: on %d, %llu B (10 cold and 2 spare extents of the experts' page-aligned ranges: %llu B), %d extents, %d spare, %d readers",
        static_cast<int>(st.full()), static_cast<unsigned long long>(s.slab_bytes), static_cast<unsigned long long>(want), s.slots, s.free_slots, s.readers);
  CHECK(ext[0] < ext[1] && s.slot_bytes == ext[1] && s.slot_bytes <= lru_slot_bytes && s.slab_bytes < 12 * s.slot_bytes,
        "extents of %llu and %llu B: the slab (%llu B) must be smaller than 12 slots of the largest (%llu B; a slot of the cache of slots: %llu B)",
        static_cast<unsigned long long>(ext[0]), static_cast<unsigned long long>(ext[1]), static_cast<unsigned long long>(s.slab_bytes),
        static_cast<unsigned long long>(s.slot_bytes), static_cast<unsigned long long>(lru_slot_bytes));

  // b
  CHECK(s.reads == 10 && s.warm_experts == 10 && (s.buffered > 0 || s.read_bytes >= st.stats().cold_bytes), "load read %llu of the 10 cold experts (%llu B)",
        static_cast<unsigned long long>(s.reads), static_cast<unsigned long long>(s.read_bytes));
  const uint64_t load_bytes = s.read_bytes;
  int cold = 0, zero = 0, bad = 0;
  for (int m = 0; m < kSlots; ++m)
    for (int e = 0; e < kExperts; ++e) {
      if (st.hot(m, e)) continue;
      ++cold, zero += rank[static_cast<size_t>(m) * kExperts + e] == 0 ? 1 : 0;
      for (int c = 0; c < kCards; ++c) {
        const IqPin p = st.pin(IqExpertStore::handle(m, e), c);
        if (p.ready == nullptr || p.ready->load() != 1 || p.view.gate == st.cold_view(m, e, c).gate || !same_bytes(st, m, e, c, p.view)) ++bad;
        if (p.slot >= 0) st.unpin(p.slot);
      }
    }
  s = st.direct_stats();
  CHECK(cold == 10 && zero == 8 && bad == 0, "%d pins of the %d cold experts (%d with count 0) are not ready views of the map's bytes in the slab", bad, cold, zero);
  CHECK(s.hits == 40 && s.misses == 0 && s.shared == 0 && s.overflow == 0 && s.late_reads == 0 && s.late_read_bytes == 0 && s.reads == 10 && s.read_bytes == load_bytes,
        "after load: %llu hits, %llu misses, %llu shared, %llu overflow, %llu late reads (%llu B), %llu reads", static_cast<unsigned long long>(s.hits),
        static_cast<unsigned long long>(s.misses), static_cast<unsigned long long>(s.shared), static_cast<unsigned long long>(s.overflow),
        static_cast<unsigned long long>(s.late_reads), static_cast<unsigned long long>(s.late_read_bytes), static_cast<unsigned long long>(s.reads));

  // c
  const IqPin held = st.pin(IqExpertStore::handle(0, 3), 0);  // a pool request from before the exchange
  CHECK(exchange(st, 0, 3, 1) >= 0, "exchange in slot 0: the entering expert's blobs or the leaving expert's extent differ from the map's bytes");
  CHECK(st.back_take(0) < 0 && same_bytes(st, 0, 3, 0, held.view), "a pin holds the extent that expert 3 left: it must not be given out, and its bytes must stay");
  st.unpin(held.slot);
  CHECK(exchange(st, 0, 5, 4) == held.slot, "the second exchange in slot 0 must write the leaving expert into the extent that expert 3 left");
  CHECK(exchange(st, 1, 6, 2) >= 0, "exchange in slot 1 (q6_k down): the blobs or the extent differ from the map's bytes");
  bool threw = false;
  try {
    st.relocate(0, 6, nullptr, false);
  } catch (const std::exception &) {
    threw = true;
  }
  CHECK(threw && st.hot(0, 6), "a hot expert must not become cold without an extent");
  s = st.direct_stats();
  CHECK(s.backs == 3 && s.free_slots == 2 && s.late_reads == 0 && s.late_read_bytes == 0 && s.overflow == 0 && s.misses == 0 && s.reads == 10,
        "after 3 exchanges: %llu back, %d spare extents, %llu late reads (%llu B), %llu overflow, %llu misses, %llu reads", static_cast<unsigned long long>(s.backs),
        s.free_slots, static_cast<unsigned long long>(s.late_reads), static_cast<unsigned long long>(s.late_read_bytes),
        static_cast<unsigned long long>(s.overflow), static_cast<unsigned long long>(s.misses), static_cast<unsigned long long>(s.reads));
  const IqPin hot = st.pin(IqExpertStore::handle(0, 3), 2);
  CHECK(hot.slot < 0 && hot.ready == nullptr && hot.view.gate == st.cold_view(0, 3, 2).gate && st.direct_stats().overflow == 1,
        "a pin of a hot expert must give the map's view and count as overflow");
  std::printf("%s\n", st.full_line().c_str());

  // d
  o.host_reserve_bytes = 8192;
  IqExpertStore lru(config());
  lru.load(o);
  CHECK(lru.wait_warm(30, "test"), "the warm read did not end");
  s = lru.direct_stats();
  CHECK(lru.direct() && !lru.full() && s.slot_bytes == lru_slot_bytes && s.warm_experts == 2 && s.free_slots == s.slots - 2,
        "8 KiB reserved: the cache of slots (on %d, full %d, slot %llu B), warm read of the 2 cold experts with a count (%llu experts, %d of %d slots free)",
        static_cast<int>(lru.direct()), static_cast<int>(lru.full()), static_cast<unsigned long long>(s.slot_bytes),
        static_cast<unsigned long long>(s.warm_experts), s.free_slots, s.slots);
}

// 6: the full slab's down data by card (XEN_IQ_DN_PACK), on the pack whose cards' parts tile a down row. `dir`: that pack.
void test_pack(const std::string &dir) {
  std::vector<double> rank(static_cast<size_t>(kSlots) * kExperts, 0.0);
  rank[1] = 900, rank[4] = 800, rank[6] = 700, rank[kExperts + 2] = 900, rank[kExperts + 5] = 800, rank[kExperts + 7] = 700;  // the 6 hot experts
  const IqType dn[kSlots] = {IqType::iq4_xs, IqType::q6_k};
  uint32_t part[kSlots], full[kSlots];  // a down row's bytes: one card's part, all cards
  int64_t blobs = 4096;
  for (int m = 0; m < kSlots; ++m) {
    const kernels::IqBlobLayout l = kernels::iq_tp_layout(kHidden, kInterTile, kCards, IqType::q4_k, dn[m]);
    part[m] = static_cast<uint32_t>(l.dn_row_bytes()), full[m] = static_cast<uint32_t>(kCards * l.dn_row_bytes());
    blobs += 4 * static_cast<int64_t>(l.stride);  // 3 hot, 1 spare
  }
  CHECK(part[0] == 272 && full[0] == 1088 && part[1] == 420 && full[1] == 1680, "down row bytes: iq4_xs %u of %u, q6_k %u of %u (272 of 1,088; 420 of 1,680)",
        part[0], full[0], part[1], full[1]);
  setenv("XEN_DIRECT_CACHE_GIB", "0.25", 1);
  IqStoreOptions o;
  o.model_dir = dir, o.hot_bytes_per_card = blobs, o.populate = false, o.threads = 2, o.rank = &rank, o.spares = 1;
  o.direct_lru = o.direct_full = true;
  for (const bool pack : {true, false}) {
    setenv("XEN_IQ_DN_PACK", pack ? "1" : "0", 1);
    IqExpertStore st(config(kInterTile));
    st.load(o);
    CHECK(st.full() && st.hot_count(0) == 3 && st.hot_count(1) == 3, "pack %d: full slab %d, %d and %d hot experts (3 and 3)", static_cast<int>(pack),
          static_cast<int>(st.full()), st.hot_count(0), st.hot_count(1));
    // every cold expert's pins: the map's bytes; packed: card c's rows start at c x (rows x part) and follow each other
    int bad = 0, order_bad = 0;
    for (int m = 0; m < kSlots; ++m) {
      const uint32_t stride = pack ? part[m] : full[m];
      for (int e = 0; e < kExperts; ++e) {
        if (st.hot(m, e)) continue;
        const uint8_t *down0 = nullptr;
        for (int c = 0; c < kCards; ++c) {
          const IqPin p = st.pin(IqExpertStore::handle(m, e), c);
          if (p.ready == nullptr || p.ready->load() != 1 || !same_bytes(st, m, e, c, p.view, stride)) ++bad;
          if (c == 0) down0 = p.view.down;
          if (p.view.down != down0 + static_cast<size_t>(c) * (pack ? static_cast<size_t>(kHidden) * part[m] : part[m])) ++order_bad;
          if (p.slot >= 0) st.unpin(p.slot);
        }
      }
    }
    CHECK(bad == 0 && order_bad == 0, "pack %d: %d pinned views differ from the map's bytes or stride, %d cards' rows are not at their place", static_cast<int>(pack),
          bad, order_bad);
    // promote + evict, then the evicted expert back (its card blobs from the extent that back_fill wrote)
    for (int m = 0; m < kSlots; ++m) {
      const uint32_t stride = pack ? part[m] : full[m];
      const int in = 3, out = m ? 2 : 1;
      CHECK(exchange(st, m, in, out, stride) >= 0, "pack %d slot %d: the entering expert's blobs or the leaving expert's extent differ from the map's bytes",
            static_cast<int>(pack), m);
      CHECK(exchange(st, m, out, in, stride) >= 0, "pack %d slot %d: the expert that left does not come back from its extent with the map's bytes",
            static_cast<int>(pack), m);
    }
    const IqDirectStats s = st.direct_stats();
    CHECK(s.backs == 4 && s.late_reads == 0 && s.late_read_bytes == 0 && s.misses == 0 && s.overflow == 0 && s.reads == 10,
          "pack %d: after 4 exchanges: %llu back, %llu late reads (%llu B), %llu misses, %llu overflow, %llu reads", static_cast<int>(pack),
          static_cast<unsigned long long>(s.backs), static_cast<unsigned long long>(s.late_reads), static_cast<unsigned long long>(s.late_read_bytes),
          static_cast<unsigned long long>(s.misses), static_cast<unsigned long long>(s.overflow), static_cast<unsigned long long>(s.reads));
  }
  unsetenv("XEN_IQ_DN_PACK");
}

// XEN_DIRECT_LRU=0: the map, as before
void test_off(const std::string &dir, uint64_t slot_bytes) {
  setenv("XEN_DIRECT_LRU", "0", 1);
  IqExpertStore st(config());
  load(st, dir, 6, slot_bytes, nullptr);
  const IqPin p = st.pin(IqExpertStore::handle(1, 4), 2);
  CHECK(!st.direct() && p.ready == nullptr && p.slot < 0 && p.view.gate == st.cold_view(1, 4, 2).gate && !st.direct_stats().on,
        "XEN_DIRECT_LRU=0: pin must give the map's view");
  setenv("XEN_DIRECT_LRU", "1", 1);
}

}  // namespace

int main() {
  const char *env = std::getenv("XEN_TEST_DIR");
  const std::string base = env != nullptr && *env ? env : ::access("/srv/data", W_OK) == 0 ? "/srv/data" : "/tmp";
  std::string tmpl = base + "/iq-direct-test-XXXXXX";
  if (::mkdtemp(tmpl.data()) == nullptr) {
    std::printf("[FAIL] mkdtemp in %s\n", base.c_str());
    return 1;
  }
  std::printf("iq_store_direct_host: pack in %s\n", tmpl.c_str());
  setenv("XEN_DIRECT_LRU", "1", 1);
  unsetenv("XEN_DIRECT_READERS"), unsetenv("XEN_WARM_ZERO_COUNT");
  try {
    make_pack(tmpl);
    const uint64_t slot_bytes = test_bytes(tmpl);
    test_warm_cutoff(tmpl, slot_bytes);
    test_lru(tmpl, slot_bytes);
    test_full(tmpl, slot_bytes);
    test_off(tmpl, slot_bytes);
    std::filesystem::create_directories(tmpl + "/tile");
    make_pack(tmpl + "/tile", kInterTile, IqType::iq4_xs, IqType::q6_k);
    test_pack(tmpl + "/tile");
  } catch (const std::exception &e) {
    ++g_failures;
    std::printf("[FAIL] exception: %s\n", e.what());
  }
  std::filesystem::remove_all(tmpl);
  std::printf("%s: %d checks, %d failures\n", g_failures ? "FAIL" : "PASS", g_checks, g_failures);
  return g_failures ? 1 : 0;
}
