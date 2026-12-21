// Xenithium · DeepSeek-V4.1-Flash lossless DDR4-RAM-to-VRAM CSA Sparse KV Cache Tiering (host-only, header-only).
//
// DeepSeek-V4.1-Flash CSA maintains 4 compressed KV sources:
//   - ratio-2 sources (layers 2, 8, 14): 64 compressed rows/page = 128 tokens/page
//   - ratio-1 source  (layer 20):        64 compressed rows/page =  64 tokens/page (also cand_src, 2048 x 8 blocks)
// Each compressed row stores two tensors:
//   - kv.ik  (index keys,  128 BF16 =  256 B/row = 16 KiB/page): read by csa_index across all visible rows.
//   - kv.lat (latents K=V, 512 BF16 = 1024 B/row = 64 KiB/page; 34 KiB FP8; 18 KiB FP4): read by csa_decode ONLY for
//     the top-k (<= 512) CSA-selected rows per query.
//
// Split-table lossless tiering keeps kv.ik 100% VRAM-resident (20% of BF16 KV) and tiers kv.lat (80% of BF16 KV)
// between a compact VRAM hot cache [0, vram_lat_pages) and pinned NUMA-local DDR4 shadow buffers:
//   - Hot write zone [0, vram_lat_pages): lat_phys == ik_phys, so unmodified csa_index::store writes both lat and ik
//     at the same physical page id without any kernel edits.
//   - Permanent cold-ik zone [vram_lat_pages, vram_lat_pages + max_vids): on a page's first eviction, its 16 KiB ik
//     page relocates D2D to permanent slot (vram_lat_pages + vid) and its lat page copies D2H to pinned NUMA DDR4.
//     Subsequent evictions of that page after read-only promotions are 0-byte O(1) metadata flips (HotClean -> Cold).
//   - Before csa_decode, any CSA-selected cold page promotes asynchronously via the card's dedicated Level-Zero copy
//     engine into [0, vram_lat_pages) and updates lat_table while ik_table stays untouched. Attention reads bit-exact
//     original bytes (0 ULP drift) with zero changes to csa_index.* or csa.*.
//   - Auto high-water tiering adds zero overhead when active pages fit 100% in VRAM (no new XEN_* env vars).
#pragma once

#include <algorithm>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numeric>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

namespace xenithium::arch::deepseek41 {

inline constexpr int kCsaTierPageRows = 64;
inline constexpr int kCsaTierLatDims = 512;
inline constexpr int kCsaTierIdxDims = 128;
inline constexpr int kCsaTierQuantScales = 16;  // 512 / 32
inline constexpr int kCsaTierTopK = 512;
inline constexpr int kCsaTierCandBlock = 8;
inline constexpr int kCsaTierCandBlocks = 2048;
inline constexpr int kCsaTierMaxSlots = 32;
inline constexpr int32_t kCsaTierColdPage = -1;

// Bit-compatible with xenithium::kernels::CsaKvFmt without pulling SYCL headers into host tests.
enum class CsaTierKvFmt : uint8_t { bf16 = 0, fp8 = 1, fp4 = 2 };

inline constexpr size_t csa_tier_lat_payload_bytes(CsaTierKvFmt fmt) {
  return fmt == CsaTierKvFmt::fp4 ? static_cast<size_t>(kCsaTierPageRows) * (kCsaTierLatDims / 2)
       : fmt == CsaTierKvFmt::fp8 ? static_cast<size_t>(kCsaTierPageRows) * kCsaTierLatDims
                                  : static_cast<size_t>(kCsaTierPageRows) * kCsaTierLatDims * 2;
}

inline constexpr size_t csa_tier_lat_scale_bytes(CsaTierKvFmt fmt) {
  return fmt == CsaTierKvFmt::bf16 ? 0 : static_cast<size_t>(kCsaTierPageRows) * kCsaTierQuantScales * 2;
}

inline constexpr size_t csa_tier_lat_page_bytes(CsaTierKvFmt fmt) {
  return csa_tier_lat_payload_bytes(fmt) + csa_tier_lat_scale_bytes(fmt);
}

inline constexpr size_t csa_tier_ik_page_bytes() {
  return static_cast<size_t>(kCsaTierPageRows) * kCsaTierIdxDims * 2;
}

inline constexpr int csa_tier_numa_replicas(int cards) { return cards > 4 ? 2 : 1; }
inline constexpr int csa_tier_card_numa_replica(int card, int cards) { return (cards > 4 && card >= 4) ? 1 : 0; }

// Namespace-scope config struct (avoids Clang/ICPX nested-struct default-initializer issue).
struct CsaKvTierConfig {
  int slots = 1;
  int64_t context = 4096;
  int cards = 8;                          // cards in this TP group (TP8: 8, PP2 stage: 4)
  int r2_sources = 3;                     // owned ratio-2 KV sources (layers 2, 8, 14)
  int r1_sources = 1;                     // owned ratio-1 KV sources (layer 20)
  CsaTierKvFmt fmt = CsaTierKvFmt::bf16;
  int64_t vram_lat_budget_per_card = 0;   // 0 = auto; > 0 = explicit per-card VRAM cap for lat + hot-zone ik
  int64_t auto_tier_threshold_bytes = int64_t{1} << 30;  // 1 GiB/card: keep smaller KV pools 100% in VRAM
  double high_water_frac = 0.85;          // trigger auto-eviction at >= 85% VRAM lat occupancy
  double low_water_frac = 0.72;           // evict down to 72% target for hysteresis (prevents thrashing)
  int hot_pages_per_slot_r2 = 64;         // default resident working set per slot at ratio-2 (8,192 tokens)
  int hot_pages_per_slot_r1 = 128;        // default resident working set per slot at ratio-1 (8,192 tokens)
  int64_t max_ram_shadow_bytes = 0;       // 0 = unlimited; > 0 = cap total host DDR4 shadow bytes across replicas
};

struct CsaKvTierBudget {
  bool tiering = false;
  int slot_pages_r2 = 0;
  int slot_pages_r1 = 0;
  int total_vpages_r2 = 0;
  int total_vpages_r1 = 0;
  int vram_lat_pages_r2 = 0;
  int vram_lat_pages_r1 = 0;
  int total_ik_pages_r2 = 0;
  int total_ik_pages_r1 = 0;
  int high_water_r2 = 0;
  int low_water_r2 = 0;
  int high_water_r1 = 0;
  int low_water_r1 = 0;
  int numa_replicas = 1;
  int64_t full_vram_per_card = 0;
  int64_t tiered_vram_per_card = 0;
  int64_t saved_vram_per_card = 0;
  int64_t full_vram_total = 0;
  int64_t tiered_vram_total = 0;
  int64_t saved_vram_total = 0;
  int64_t ram_shadow_per_replica = 0;
  int64_t ram_shadow_total = 0;
};

inline CsaKvTierBudget csa_kv_tier_plan_budget(const CsaKvTierConfig &cfg) {
  CsaKvTierBudget b;
  if (cfg.slots < 1 || cfg.slots > kCsaTierMaxSlots || cfg.context < 64 || cfg.cards < 1) {
    throw std::invalid_argument("csa kv tier: invalid slots, context, or cards");
  }
  if (cfg.r2_sources < 0 || cfg.r1_sources < 0 || (cfg.r2_sources == 0 && cfg.r1_sources == 0)) {
    throw std::invalid_argument("csa kv tier: at least one KV source required");
  }
  const int64_t lat_pg = static_cast<int64_t>(csa_tier_lat_page_bytes(cfg.fmt));
  const int64_t ik_pg = static_cast<int64_t>(csa_tier_ik_page_bytes());

  b.slot_pages_r2 = cfg.r2_sources > 0 ? static_cast<int>(((cfg.context + 1) / 2 + kCsaTierPageRows - 1) / kCsaTierPageRows) : 0;
  b.slot_pages_r1 = cfg.r1_sources > 0 ? static_cast<int>((cfg.context + kCsaTierPageRows - 1) / kCsaTierPageRows) : 0;
  b.total_vpages_r2 = cfg.slots * b.slot_pages_r2;
  b.total_vpages_r1 = cfg.slots * b.slot_pages_r1;
  b.numa_replicas = csa_tier_numa_replicas(cfg.cards);

  const int64_t full_lat_r2 = static_cast<int64_t>(cfg.r2_sources) * b.total_vpages_r2 * lat_pg;
  const int64_t full_lat_r1 = static_cast<int64_t>(cfg.r1_sources) * b.total_vpages_r1 * lat_pg;
  const int64_t full_lat_card = full_lat_r2 + full_lat_r1;
  const int64_t full_ik_card =
      (static_cast<int64_t>(cfg.r2_sources) * b.total_vpages_r2 + static_cast<int64_t>(cfg.r1_sources) * b.total_vpages_r1) * ik_pg;
  b.full_vram_per_card = full_lat_card + full_ik_card;
  b.full_vram_total = b.full_vram_per_card * cfg.cards;

  auto set_all_vram = [&]() {
    b.tiering = false;
    b.vram_lat_pages_r2 = b.total_vpages_r2;
    b.vram_lat_pages_r1 = b.total_vpages_r1;
    b.total_ik_pages_r2 = b.total_vpages_r2;
    b.total_ik_pages_r1 = b.total_vpages_r1;
    b.high_water_r2 = b.total_vpages_r2;
    b.low_water_r2 = b.total_vpages_r2;
    b.high_water_r1 = b.total_vpages_r1;
    b.low_water_r1 = b.total_vpages_r1;
    b.tiered_vram_per_card = b.full_vram_per_card;
    b.tiered_vram_total = b.full_vram_total;
    b.saved_vram_per_card = 0;
    b.saved_vram_total = 0;
    b.ram_shadow_per_replica = 0;
    b.ram_shadow_total = 0;
  };

  const int64_t shadow_per_rep = full_lat_card;
  const int64_t shadow_total = shadow_per_rep * b.numa_replicas;
  if (cfg.max_ram_shadow_bytes > 0 && shadow_total > cfg.max_ram_shadow_bytes) {
    set_all_vram();
    return b;
  }

  const bool want_tier = cfg.vram_lat_budget_per_card > 0 ? (cfg.vram_lat_budget_per_card < full_lat_card)
                                                          : (full_lat_card > cfg.auto_tier_threshold_bytes);
  if (!want_tier) {
    set_all_vram();
    return b;
  }

  // Floor keeps single-slot adversarial worst case (top_k=512 scattered pages + 2 write tails) and per-slot hot set safe.
  const int safe_floor_r2 =
      cfg.r2_sources > 0
          ? std::min(b.total_vpages_r2,
                     std::max(std::min(b.slot_pages_r2, kCsaTierTopK + 2), cfg.slots * std::max(1, cfg.hot_pages_per_slot_r2)))
          : 0;
  const int safe_floor_r1 =
      cfg.r1_sources > 0
          ? std::min(b.total_vpages_r1,
                     std::max(std::min(b.slot_pages_r1, kCsaTierTopK + 2), cfg.slots * std::max(1, cfg.hot_pages_per_slot_r1)))
          : 0;

  if (cfg.vram_lat_budget_per_card > 0) {
    // Explicit budget scales hot-zone (lat + hot ik) proportionally across ratio-2 and ratio-1 sources.
    const int64_t hot_unit = lat_pg + ik_pg;
    const int64_t denom = static_cast<int64_t>(cfg.r2_sources) * b.total_vpages_r2 +
                          static_cast<int64_t>(cfg.r1_sources) * b.total_vpages_r1;
    const double scale = denom > 0 ? static_cast<double>(cfg.vram_lat_budget_per_card) / static_cast<double>(denom * hot_unit) : 1.0;
    const int hard_min_r2 = cfg.r2_sources > 0 ? std::min(b.total_vpages_r2, std::max(2, cfg.slots + 1)) : 0;
    const int hard_min_r1 = cfg.r1_sources > 0 ? std::min(b.total_vpages_r1, std::max(2, cfg.slots + 1)) : 0;
    b.vram_lat_pages_r2 = cfg.r2_sources > 0 ? std::clamp(static_cast<int>(b.total_vpages_r2 * scale), hard_min_r2, b.total_vpages_r2) : 0;
    b.vram_lat_pages_r1 = cfg.r1_sources > 0 ? std::clamp(static_cast<int>(b.total_vpages_r1 * scale), hard_min_r1, b.total_vpages_r1) : 0;
  } else {
    b.vram_lat_pages_r2 = safe_floor_r2;
    b.vram_lat_pages_r1 = safe_floor_r1;
  }

  const bool tier_r2 = cfg.r2_sources > 0 && b.vram_lat_pages_r2 < b.total_vpages_r2;
  const bool tier_r1 = cfg.r1_sources > 0 && b.vram_lat_pages_r1 < b.total_vpages_r1;
  b.total_ik_pages_r2 = tier_r2 ? (b.vram_lat_pages_r2 + b.total_vpages_r2) : b.total_vpages_r2;
  b.total_ik_pages_r1 = tier_r1 ? (b.vram_lat_pages_r1 + b.total_vpages_r1) : b.total_vpages_r1;

  const int64_t tiered_lat_card =
      (static_cast<int64_t>(cfg.r2_sources) * b.vram_lat_pages_r2 + static_cast<int64_t>(cfg.r1_sources) * b.vram_lat_pages_r1) * lat_pg;
  const int64_t tiered_ik_card =
      (static_cast<int64_t>(cfg.r2_sources) * b.total_ik_pages_r2 + static_cast<int64_t>(cfg.r1_sources) * b.total_ik_pages_r1) * ik_pg;
  b.tiered_vram_per_card = tiered_lat_card + tiered_ik_card;
  b.saved_vram_per_card = b.full_vram_per_card - b.tiered_vram_per_card;

  if ((!tier_r2 && !tier_r1) || b.saved_vram_per_card <= 0) {
    set_all_vram();
    return b;
  }

  b.tiering = true;
  b.tiered_vram_total = b.tiered_vram_per_card * cfg.cards;
  b.saved_vram_total = b.saved_vram_per_card * cfg.cards;
  b.ram_shadow_per_replica =
      (tier_r2 ? full_lat_r2 : 0) + (tier_r1 ? full_lat_r1 : 0);
  b.ram_shadow_total = b.ram_shadow_per_replica * b.numa_replicas;

  const double hw = std::clamp(cfg.high_water_frac, 0.50, 0.99);
  const double lw = std::clamp(cfg.low_water_frac, 0.25, hw);
  b.high_water_r2 = b.vram_lat_pages_r2 > 0 ? std::clamp(static_cast<int>(b.vram_lat_pages_r2 * hw), 1, b.vram_lat_pages_r2) : 0;
  b.low_water_r2 = b.vram_lat_pages_r2 > 0 ? std::clamp(static_cast<int>(b.vram_lat_pages_r2 * lw), 0, b.high_water_r2) : 0;
  b.high_water_r1 = b.vram_lat_pages_r1 > 0 ? std::clamp(static_cast<int>(b.vram_lat_pages_r1 * hw), 1, b.vram_lat_pages_r1) : 0;
  b.low_water_r1 = b.vram_lat_pages_r1 > 0 ? std::clamp(static_cast<int>(b.vram_lat_pages_r1 * lw), 0, b.high_water_r1) : 0;
  return b;
}

enum class CsaPageTierState : uint8_t { Free = 0, HotDirty = 1, HotClean = 2, Cold = 3 };

struct CsaTierEvictOp {
  int32_t vid = -1;
  int32_t src_lat_phys = -1;  // [0, vram_lat_pages)
  int32_t dst_ram_slot = -1;  // [0, ram_shadow_pages)
  int32_t src_ik_phys = -1;
  int32_t dst_ik_phys = -1;   // permanent cold-ik slot = vram_lat_pages + vid
  bool copy_lat_d2h = false;  // true only on first eviction or after write-tail mutation
  bool copy_ik_d2d = false;   // true only while ik still sits in the hot write zone
};

struct CsaTierPromoteOp {
  int32_t vid = -1;
  int32_t src_ram_slot = -1;    // [0, ram_shadow_pages)
  int32_t dst_lat_phys = -1;    // [0, vram_lat_pages)
  int32_t src_ik_phys = -1;     // permanent cold-ik slot when restore_ik_d2d is true
  bool copy_lat_h2d = false;    // true when promoting from Cold -> Hot*
  bool restore_ik_d2d = false;  // true only when reopening an archived page for write (e.g., trim/rewind)
};

struct CsaTierCowOp {
  int32_t src_lat_phys = -1;  // >= 0 if source is Hot*; -1 if source is Cold (read src_ram_slot)
  int32_t src_ram_slot = -1;  // >= 0 if source is Cold
  int32_t dst_lat_phys = -1;  // fresh private hot frame
  int32_t src_ik_phys = -1;
  int32_t dst_ik_phys = -1;   // == dst_lat_phys
};

struct CsaTierPlan {
  std::vector<CsaTierEvictOp> evicts;
  std::vector<CsaTierPromoteOp> promotes;
  std::vector<CsaTierCowOp> cow_copies;

  bool empty() const { return evicts.empty() && promotes.empty() && cow_copies.empty(); }
  void clear() {
    evicts.clear();
    promotes.clear();
    cow_copies.clear();
  }
};

struct CsaTierStats {
  uint64_t hits = 0;
  uint64_t promotions = 0;
  uint64_t evictions = 0;
  uint64_t dirty_evictions = 0;
  uint64_t zero_copy_evictions = 0;
  uint64_t ik_relocations = 0;
  uint64_t cow_shares = 0;
  uint64_t cow_unshares = 0;
  uint64_t prefetches = 0;
  uint64_t capacity_rejects = 0;
};

struct CsaTierSlotSelection {
  int slot = 0;
  const int32_t *row_ids = nullptr;  // compressed row ids (sel->ids[r])
  int count = 0;                     // sel->n[r]
};

// Host-side tiering state machine for one CSA KV source layer (e.g., layer 2, 8, 14, or 20).
// Produces exact, race-free DMA plans (evicts before promotes) and maintains both device page tables:
//   - ik_table():  passed to csa_index (every live page maps to a valid VRAM ik slot)
//   - lat_table(): passed to csa_decode (every promoted/hot page maps to [0, vram_lat_pages); unmapped/cold holds 0)
class CsaKvTierTable {
 public:
  CsaKvTierTable() = default;

  CsaKvTierTable(int slots, int slot_pages, int vram_lat_pages, int total_virtual_pages = 0,
                 int high_water_pages = 0, int low_water_pages = 0)
      : slots_(slots),
        slot_pages_(slot_pages),
        max_vids_(total_virtual_pages > 0 ? total_virtual_pages : slots * slot_pages),
        vram_lat_pages_(std::clamp(vram_lat_pages, 1, max_vids_)) {
    if (slots_ < 1 || slots_ > kCsaTierMaxSlots || slot_pages_ < 1 || max_vids_ < slot_pages_) {
      throw std::invalid_argument("csa kv tier table: invalid geometry");
    }
    tiering_ = (vram_lat_pages_ < max_vids_);
    total_ik_pages_ = tiering_ ? (vram_lat_pages_ + max_vids_) : max_vids_;
    ram_shadow_pages_ = tiering_ ? max_vids_ : 0;
    high_water_ = high_water_pages > 0 ? std::clamp(high_water_pages, 1, vram_lat_pages_)
                                       : std::clamp(static_cast<int>(vram_lat_pages_ * 0.85), 1, vram_lat_pages_);
    low_water_ = low_water_pages > 0 ? std::clamp(low_water_pages, 0, high_water_)
                                     : std::clamp(static_cast<int>(vram_lat_pages_ * 0.72), 0, high_water_);

    const size_t tsz = static_cast<size_t>(slots_) * static_cast<size_t>(slot_pages_);
    slot_vid_.assign(tsz, kCsaTierColdPage);
    ik_table_.assign(tsz, 0);
    lat_table_.assign(tsz, 0);
    held_.assign(static_cast<size_t>(slots_), 0);
    vpages_.resize(static_cast<size_t>(max_vids_));
    vram_owner_.assign(static_cast<size_t>(vram_lat_pages_), kCsaTierColdPage);

    free_vids_.resize(static_cast<size_t>(max_vids_));
    std::iota(free_vids_.rbegin(), free_vids_.rend(), 0);
    free_vram_.resize(static_cast<size_t>(vram_lat_pages_));
    std::iota(free_vram_.rbegin(), free_vram_.rend(), 0);
    if (ram_shadow_pages_ > 0) {
      free_ram_.resize(static_cast<size_t>(ram_shadow_pages_));
      std::iota(free_ram_.rbegin(), free_ram_.rend(), 0);
    }
    mark_ik(0, tsz);
    mark_lat(0, tsz);
  }

  static int pages_for_rows(int64_t compressed_rows) {
    return static_cast<int>((std::max<int64_t>(0, compressed_rows) + kCsaTierPageRows - 1) / kCsaTierPageRows);
  }

  int slots() const { return slots_; }
  int slot_pages() const { return slot_pages_; }
  int max_virtual_pages() const { return max_vids_; }
  int vram_lat_pages() const { return vram_lat_pages_; }
  int total_ik_pages() const { return total_ik_pages_; }
  int ram_shadow_pages() const { return ram_shadow_pages_; }
  int high_water_pages() const { return high_water_; }
  int low_water_pages() const { return low_water_; }

  bool tiering_enabled() const { return tiering_; }
  // Fast-path guard: false when every live page sits in VRAM (zero promotion overhead).
  bool has_cold_pages() const { return cold_count_ > 0; }
  bool tiering_active() const { return tiering_ && (cold_count_ > 0 || hot_count_ >= high_water_); }

  int hot_pages() const { return hot_count_; }
  int cold_pages() const { return cold_count_; }
  int free_vram_pages() const { return static_cast<int>(free_vram_.size()); }
  int free_virtual_pages() const { return static_cast<int>(free_vids_.size()); }
  int held_pages(int slot) const { return held_.at(static_cast<size_t>(slot)); }

  int32_t vid_at(int slot, int lp) const {
    check_slot(slot);
    if (lp < 0 || lp >= held_[static_cast<size_t>(slot)]) return kCsaTierColdPage;
    return slot_vid_[flat_idx(slot, lp)];
  }
  int32_t lat_phys_at(int slot, int lp) const {
    const int32_t vid = vid_at(slot, lp);
    return vid >= 0 ? vpages_[static_cast<size_t>(vid)].lat_phys : kCsaTierColdPage;
  }
  int32_t ik_phys_at(int slot, int lp) const {
    const int32_t vid = vid_at(slot, lp);
    return vid >= 0 ? vpages_[static_cast<size_t>(vid)].ik_phys : kCsaTierColdPage;
  }
  int32_t ram_slot_at(int slot, int lp) const {
    const int32_t vid = vid_at(slot, lp);
    return vid >= 0 ? vpages_[static_cast<size_t>(vid)].ram_slot : kCsaTierColdPage;
  }
  CsaPageTierState page_state_at(int slot, int lp) const {
    const int32_t vid = vid_at(slot, lp);
    return vid >= 0 ? vpages_[static_cast<size_t>(vid)].tier : CsaPageTierState::Free;
  }
  bool page_shared(int slot, int lp) const {
    const int32_t vid = vid_at(slot, lp);
    return vid >= 0 && std::popcount(vpages_[static_cast<size_t>(vid)].slot_mask) > 1;
  }
  bool page_pinned(int slot, int lp) const {
    const int32_t vid = vid_at(slot, lp);
    return vid >= 0 && vpages_[static_cast<size_t>(vid)].pinned();
  }

  const std::vector<int32_t> &ik_table() const { return ik_table_; }
  const std::vector<int32_t> &lat_table() const { return lat_table_; }
  bool ik_dirty() const { return ik_dirty_hi_ > ik_dirty_lo_; }
  size_t ik_dirty_lo() const { return ik_dirty_lo_; }
  size_t ik_dirty_hi() const { return ik_dirty_hi_; }
  void clear_ik_dirty() { ik_dirty_lo_ = ik_dirty_hi_ = 0; }

  bool lat_dirty() const { return lat_dirty_hi_ > lat_dirty_lo_; }
  size_t lat_dirty_lo() const { return lat_dirty_lo_; }
  size_t lat_dirty_hi() const { return lat_dirty_hi_; }
  void clear_lat_dirty() { lat_dirty_lo_ = lat_dirty_hi_ = 0; }

  const CsaTierStats &stats() const { return stats_; }
  void reset_stats() { stats_ = CsaTierStats{}; }

  // Reserve logical pages [0, ceil(compressed_rows / 64)) for `slot`.
  // Auto-evicts unpinned LRU pages when VRAM occupancy reaches high_water_pages.
  // Large upfront reservations exceeding vram_lat_pages place overflow tail pages in Cold (unwritten, 0 D2H)
  // until prepare_write promotes each chunk's active write pages on demand.
  bool reserve(int slot, int64_t compressed_rows, CsaTierPlan &plan) {
    check_slot(slot);
    const int want = pages_for_rows(compressed_rows);
    if (want > slot_pages_) return false;
    int &h = held_[static_cast<size_t>(slot)];
    if (want <= h) return true;
    const int add = want - h;
    if (add > static_cast<int>(free_vids_.size())) return false;

    const uint32_t sbit = uint32_t{1} << slot;
    // Unpin strictly older write pages when growing incrementally so auto high-water eviction can reclaim them.
    if (h >= 2) {
      for (int lp = 0; lp < h - 1; ++lp) {
        const int32_t old_vid = slot_vid_[flat_idx(slot, lp)];
        if (old_vid >= 0) vpages_[static_cast<size_t>(old_vid)].write_pin_mask &= ~sbit;
      }
    }

    const size_t row_base = static_cast<size_t>(slot) * static_cast<size_t>(slot_pages_);
    for (int lp = h; lp < want; ++lp) {
      const int32_t vid = free_vids_.back();
      free_vids_.pop_back();
      VPage &vp = vpages_[static_cast<size_t>(vid)];
      vp = VPage{};
      vp.logical_page = lp;
      vp.slot_mask = sbit;
      vp.last_epoch = ++epoch_;

      // Auto high-water eviction before allocating a new hot frame.
      if (tiering_ && (free_vram_.empty() || hot_count_ >= high_water_)) {
        const int target = std::max(0, std::min(low_water_, vram_lat_pages_ - 1));
        while (hot_count_ > target || free_vram_.empty()) {
          if (!evict_one_lru(plan)) break;
        }
      }

      if (!free_vram_.empty()) {
        const int32_t frame = free_vram_.back();
        free_vram_.pop_back();
        vram_owner_[static_cast<size_t>(frame)] = vid;
        vp.tier = CsaPageTierState::HotDirty;
        vp.lat_phys = frame;
        vp.ik_phys = frame;
        if (lp == want - 1) vp.write_pin_mask |= sbit;
        ++hot_count_;
        slot_vid_[row_base + static_cast<size_t>(lp)] = vid;
        ik_table_[row_base + static_cast<size_t>(lp)] = frame;
        lat_table_[row_base + static_cast<size_t>(lp)] = frame;
      } else {
        // Pool full of pinned frames (e.g., giant upfront reserve > vram_lat_pages): place unwritten page in Cold.
        const int32_t rslot = alloc_ram_slot();
        const int32_t ik_cold = vram_lat_pages_ + vid;
        vp.tier = CsaPageTierState::Cold;
        vp.lat_phys = kCsaTierColdPage;
        vp.ik_phys = ik_cold;
        vp.ram_slot = rslot;
        ++cold_count_;
        slot_vid_[row_base + static_cast<size_t>(lp)] = vid;
        ik_table_[row_base + static_cast<size_t>(lp)] = ik_cold;
        lat_table_[row_base + static_cast<size_t>(lp)] = 0;
      }
    }
    mark_ik(row_base + static_cast<size_t>(h), row_base + static_cast<size_t>(want));
    mark_lat(row_base + static_cast<size_t>(h), row_base + static_cast<size_t>(want));
    h = want;
    return true;
  }

  // Seal (unpin write-pins on) all logical pages strictly before `first_open_page` for `slot`.
  void seal_before(int slot, int first_open_page) {
    check_slot(slot);
    const uint32_t sbit = uint32_t{1} << slot;
    const int limit = std::min(first_open_page, held_[static_cast<size_t>(slot)]);
    const size_t row_base = static_cast<size_t>(slot) * static_cast<size_t>(slot_pages_);
    for (int lp = 0; lp < limit; ++lp) {
      const int32_t vid = slot_vid_[row_base + static_cast<size_t>(lp)];
      if (vid >= 0) vpages_[static_cast<size_t>(vid)].write_pin_mask &= ~sbit;
    }
  }

  // Ensure compressed rows [start_row, start_row + num_rows) of `slot` reside in private, HotDirty VRAM frames
  // with ik_phys == lat_phys and write-pinned so unmodified csa_index::store writes both lat and ik safely.
  bool prepare_write(int slot, int64_t start_row, int64_t num_rows, CsaTierPlan &plan) {
    check_slot(slot);
    if (num_rows <= 0) return true;
    const int lp0 = static_cast<int>(std::max<int64_t>(0, start_row) / kCsaTierPageRows);
    const int lp1 = static_cast<int>((start_row + num_rows - 1) / kCsaTierPageRows);
    if (lp1 >= slot_pages_) return false;
    if (lp1 + 1 > held_[static_cast<size_t>(slot)]) {
      if (!reserve(slot, start_row + num_rows, plan)) return false;
    }
    seal_before(slot, lp0);
    const uint32_t sbit = uint32_t{1} << slot;
    const size_t row_base = static_cast<size_t>(slot) * static_cast<size_t>(slot_pages_);
    // First pin already-hot pages in [lp0, lp1] so evicting for another page in [lp0, lp1] cannot evict them.
    for (int lp = lp0; lp <= lp1; ++lp) {
      const int32_t vid = slot_vid_[row_base + static_cast<size_t>(lp)];
      if (vid >= 0 && vpages_[static_cast<size_t>(vid)].tier != CsaPageTierState::Cold) {
        vpages_[static_cast<size_t>(vid)].write_pin_mask |= sbit;
      }
    }
    for (int lp = lp0; lp <= lp1; ++lp) {
      int32_t vid = slot_vid_[row_base + static_cast<size_t>(lp)];
      if (vid < 0) return false;
      // Copy-on-write if shared with another slot.
      if (std::popcount(vpages_[static_cast<size_t>(vid)].slot_mask) > 1) {
        if (!unshare_single_page(slot, lp, plan)) return false;
        vid = slot_vid_[row_base + static_cast<size_t>(lp)];
      }
      if (!promote_vid(vid, /*for_write=*/true, plan)) return false;
      vpages_[static_cast<size_t>(vid)].write_pin_mask |= sbit;
    }
    return true;
  }

  // Atomic demand promotion for one or more slots' CSA-selected compressed row IDs before csa_decode.
  // Pass 1: deduplicates and pins all selected pages (zero chance of self-eviction).
  // Pass 2: checks capacity atomically (returns false without mutating on capacity overflow so caller can split batch).
  // Pass 3: emits evict-then-promote DMA plan and updates lat_table.
  bool plan_promote_selected(std::span<const CsaTierSlotSelection> sels, CsaTierPlan &plan) {
    if (!has_cold_pages()) return true;  // O(1) fast path: all live pages already in VRAM

    tmp_vids_.clear();
    for (const auto &sel : sels) {
      check_slot(sel.slot);
      if (!sel.row_ids || sel.count <= 0) continue;
      const int held = held_[static_cast<size_t>(sel.slot)];
      const size_t row_base = static_cast<size_t>(sel.slot) * static_cast<size_t>(slot_pages_);
      for (int idx = 0; idx < sel.count; ++idx) {
        const int32_t rid = sel.row_ids[idx];
        if (rid < 0) continue;
        const int lp = rid / kCsaTierPageRows;
        if (lp < 0 || lp >= held) continue;
        const int32_t vid = slot_vid_[row_base + static_cast<size_t>(lp)];
        if (vid >= 0) tmp_vids_.push_back(vid);
      }
    }
    if (tmp_vids_.empty()) return true;
    std::sort(tmp_vids_.begin(), tmp_vids_.end());
    tmp_vids_.erase(std::unique(tmp_vids_.begin(), tmp_vids_.end()), tmp_vids_.end());

    // Pass 1: pin all selected vids FIRST and count how many are Cold.
    int need_cold = 0;
    for (int32_t vid : tmp_vids_) {
      VPage &vp = vpages_[static_cast<size_t>(vid)];
      ++vp.step_pin_count;
      vp.last_epoch = ++epoch_;
      if (vp.tier == CsaPageTierState::Cold) ++need_cold;
      else ++stats_.hits;
    }

    // Pass 2: atomic feasibility check (unpinned hot frames + free frames >= need_cold).
    int avail = static_cast<int>(free_vram_.size());
    if (need_cold > avail) {
      for (int32_t h = 0; h < vram_lat_pages_; ++h) {
        const int32_t owner = vram_owner_[static_cast<size_t>(h)];
        if (owner >= 0 && !vpages_[static_cast<size_t>(owner)].pinned()) ++avail;
      }
    }
    if (need_cold > avail) {
      // Roll back Pass 1 step pins cleanly; caller splits batch and retries.
      for (int32_t vid : tmp_vids_) --vpages_[static_cast<size_t>(vid)].step_pin_count;
      ++stats_.capacity_rejects;
      return false;
    }

    step_pinned_.insert(step_pinned_.end(), tmp_vids_.begin(), tmp_vids_.end());

    // Pass 3: promote every Cold vid (each eviction strictly skips pinned vids).
    for (int32_t vid : tmp_vids_) {
      if (vpages_[static_cast<size_t>(vid)].tier == CsaPageTierState::Cold) {
        if (!promote_vid(vid, /*for_write=*/false, plan)) {
          throw std::logic_error("csa kv tier: internal promote failure after feasibility check");
        }
      }
    }
    return true;
  }

  // Convenience single-slot overload.
  bool plan_promote_selected(int slot, const int32_t *row_ids, int count, CsaTierPlan &plan) {
    const CsaTierSlotSelection s{slot, row_ids, count};
    return plan_promote_selected(std::span<const CsaTierSlotSelection>(&s, 1), plan);
  }

  // Release step-selection pins after csa_decode finishes (preserves active write-tail pins).
  void unpin_step() {
    for (int32_t vid : step_pinned_) {
      if (vid >= 0 && vid < max_vids_ && vpages_[static_cast<size_t>(vid)].step_pin_count > 0) {
        --vpages_[static_cast<size_t>(vid)].step_pin_count;
      }
    }
    step_pinned_.clear();
  }

  // Budget-bounded speculative prefetch from Layer 20 candidate blocks (cand_block = 8 rows -> 8 blocks/page).
  // Never evicts pinned pages and caps promotions to `max_prefetch_pages` so it never thrashes the hot cache.
  int plan_prefetch_candidates(int slot, const int32_t *cand_blocks, int num_blocks, int max_prefetch_pages, CsaTierPlan &plan) {
    check_slot(slot);
    if (!has_cold_pages() || !cand_blocks || num_blocks <= 0 || max_prefetch_pages <= 0) return 0;
    const int held = held_[static_cast<size_t>(slot)];
    const size_t row_base = static_cast<size_t>(slot) * static_cast<size_t>(slot_pages_);

    tmp_vids_.clear();
    for (int idx = 0; idx < num_blocks; ++idx) {
      const int32_t blk = cand_blocks[idx];
      if (blk < 0) continue;
      const int lp = (blk * kCsaTierCandBlock) / kCsaTierPageRows;
      if (lp < 0 || lp >= held) continue;
      const int32_t vid = slot_vid_[row_base + static_cast<size_t>(lp)];
      if (vid >= 0 && vpages_[static_cast<size_t>(vid)].tier == CsaPageTierState::Cold) {
        tmp_vids_.push_back(vid);
      }
    }
    if (tmp_vids_.empty()) return 0;
    std::sort(tmp_vids_.begin(), tmp_vids_.end());
    tmp_vids_.erase(std::unique(tmp_vids_.begin(), tmp_vids_.end()), tmp_vids_.end());

    // Keep prefetch within currently free + comfortably evictable budget without starving active slots.
    int promoted = 0;
    const int cap = std::min<int>(max_prefetch_pages, static_cast<int>(tmp_vids_.size()));
    for (int idx = 0; idx < cap; ++idx) {
      const int32_t vid = tmp_vids_[static_cast<size_t>(idx)];
      if (vpages_[static_cast<size_t>(vid)].tier != CsaPageTierState::Cold) continue;
      if (free_vram_.empty() && count_unpinned_hot() <= std::max(1, vram_lat_pages_ / 8)) break;
      if (!promote_vid(vid, /*for_write=*/false, plan)) break;
      ++promoted;
      ++stats_.prefetches;
    }
    return promoted;
  }

  // Zero-copy CoW share of logical pages [0, num_pages) from `src` into `dst` (works across Hot and Cold pages!).
  bool share(int dst, int src, int num_pages) {
    check_slot(dst);
    check_slot(src);
    if (dst == src || num_pages < 1 || num_pages > held_[static_cast<size_t>(src)] || num_pages > slot_pages_) return false;
    int &hd = held_[static_cast<size_t>(dst)];
    const size_t rd = static_cast<size_t>(dst) * static_cast<size_t>(slot_pages_);
    const size_t rs = static_cast<size_t>(src) * static_cast<size_t>(slot_pages_);
    const uint32_t dbit = uint32_t{1} << dst;

    for (int lp = 0; lp < num_pages; ++lp) {
      const int32_t src_vid = slot_vid_[rs + static_cast<size_t>(lp)];
      if (src_vid < 0) return false;
      const int32_t old_dst_vid = lp < hd ? slot_vid_[rd + static_cast<size_t>(lp)] : kCsaTierColdPage;
      if (old_dst_vid != src_vid) {
        vpages_[static_cast<size_t>(src_vid)].slot_mask |= dbit;
        if (old_dst_vid >= 0) detach_slot_from_vid(dst, old_dst_vid);
        slot_vid_[rd + static_cast<size_t>(lp)] = src_vid;
      }
      const VPage &vp = vpages_[static_cast<size_t>(src_vid)];
      ik_table_[rd + static_cast<size_t>(lp)] = vp.ik_phys;
      lat_table_[rd + static_cast<size_t>(lp)] = vp.lat_phys >= 0 ? vp.lat_phys : 0;
    }
    if (num_pages > hd) hd = num_pages;
    mark_ik(rd, rd + static_cast<size_t>(num_pages));
    mark_lat(rd, rd + static_cast<size_t>(num_pages));
    ++stats_.cow_shares;
    return true;
  }

  // Trim slot down to [0, ceil(compressed_rows / 64)). If the new tail page is Cold, caller can reopen via prepare_write.
  void trim(int slot, int64_t compressed_rows) {
    check_slot(slot);
    int &h = held_[static_cast<size_t>(slot)];
    const int keep = std::min(h, pages_for_rows(compressed_rows));
    if (keep == h) return;
    const size_t row_base = static_cast<size_t>(slot) * static_cast<size_t>(slot_pages_);
    for (int lp = h - 1; lp >= keep; --lp) {
      const int32_t vid = slot_vid_[row_base + static_cast<size_t>(lp)];
      if (vid >= 0) detach_slot_from_vid(slot, vid);
      slot_vid_[row_base + static_cast<size_t>(lp)] = kCsaTierColdPage;
      ik_table_[row_base + static_cast<size_t>(lp)] = 0;
      lat_table_[row_base + static_cast<size_t>(lp)] = 0;
    }
    mark_ik(row_base + static_cast<size_t>(keep), row_base + static_cast<size_t>(h));
    mark_lat(row_base + static_cast<size_t>(keep), row_base + static_cast<size_t>(h));
    h = keep;
  }

  void release(int slot) {
    check_slot(slot);
    trim(slot, 0);
  }

  // Proactively evict unpinned hot pages down to `target_hot_pages` (for VRAM reclamation or tests).
  int evict_to(int target_hot_pages, CsaTierPlan &plan) {
    if (!tiering_) return 0;
    const int tgt = std::clamp(target_hot_pages, 0, vram_lat_pages_);
    int count = 0;
    while (hot_count_ > tgt) {
      if (!evict_one_lru(plan)) break;
      ++count;
    }
    return count;
  }

  // Exhaustive structural invariant verifier for unit tests and debug checks.
  bool check_invariants() const {
    if (hot_count_ < 0 || cold_count_ < 0 || hot_count_ > vram_lat_pages_) return false;
    if (hot_count_ + static_cast<int>(free_vram_.size()) != vram_lat_pages_) return false;
    if (hot_count_ + cold_count_ + static_cast<int>(free_vids_.size()) != max_vids_) return false;

    std::vector<uint8_t> seen_vram(static_cast<size_t>(vram_lat_pages_), 0);
    std::vector<uint8_t> seen_ik(static_cast<size_t>(total_ik_pages_), 0);
    std::vector<uint8_t> seen_ram(static_cast<size_t>(ram_shadow_pages_), 0);
    int hot_chk = 0, cold_chk = 0;

    for (int32_t vid = 0; vid < max_vids_; ++vid) {
      const VPage &vp = vpages_[static_cast<size_t>(vid)];
      if (vp.tier == CsaPageTierState::Free) {
        if (vp.slot_mask != 0 || vp.lat_phys != kCsaTierColdPage || vp.ik_phys != kCsaTierColdPage ||
            vp.ram_slot != kCsaTierColdPage || vp.pinned()) {
          return false;
        }
        continue;
      }
      if (vp.slot_mask == 0 || vp.logical_page < 0 || vp.logical_page >= slot_pages_) return false;
      if (vp.ik_phys < 0 || vp.ik_phys >= total_ik_pages_ || seen_ik[static_cast<size_t>(vp.ik_phys)]) return false;
      seen_ik[static_cast<size_t>(vp.ik_phys)] = 1;
      if (vp.ram_slot >= 0) {
        if (vp.ram_slot >= ram_shadow_pages_ || seen_ram[static_cast<size_t>(vp.ram_slot)]) return false;
        seen_ram[static_cast<size_t>(vp.ram_slot)] = 1;
      }
      if (vp.tier == CsaPageTierState::Cold) {
        if (vp.lat_phys != kCsaTierColdPage || vp.ram_slot < 0 || vp.write_pin_mask != 0 || vp.step_pin_count != 0) return false;
        if (tiering_ && vp.ik_phys != vram_lat_pages_ + vid) return false;
        ++cold_chk;
      } else {
        if (vp.lat_phys < 0 || vp.lat_phys >= vram_lat_pages_ || seen_vram[static_cast<size_t>(vp.lat_phys)]) return false;
        if (vram_owner_[static_cast<size_t>(vp.lat_phys)] != vid) return false;
        seen_vram[static_cast<size_t>(vp.lat_phys)] = 1;
        if (vp.tier == CsaPageTierState::HotDirty && vp.ik_phys != vp.lat_phys) return false;
        if (vp.tier == CsaPageTierState::HotClean && vp.ram_slot < 0) return false;
        ++hot_chk;
      }
    }
    if (hot_chk != hot_count_ || cold_chk != cold_count_) return false;

    for (int s = 0; s < slots_; ++s) {
      const uint32_t sbit = uint32_t{1} << s;
      for (int lp = 0; lp < slot_pages_; ++lp) {
        const size_t idx = flat_idx(s, lp);
        const int32_t vid = slot_vid_[idx];
        if (lp >= held_[static_cast<size_t>(s)]) {
          if (vid != kCsaTierColdPage || ik_table_[idx] != 0 || lat_table_[idx] != 0) return false;
        } else {
          if (vid < 0 || vid >= max_vids_) return false;
          const VPage &vp = vpages_[static_cast<size_t>(vid)];
          if ((vp.slot_mask & sbit) == 0 || vp.logical_page != lp) return false;
          if (ik_table_[idx] != vp.ik_phys) return false;
          const int32_t expect_lat = vp.lat_phys >= 0 ? vp.lat_phys : 0;
          if (lat_table_[idx] != expect_lat) return false;
        }
      }
    }
    return true;
  }

 private:
  struct VPage {
    CsaPageTierState tier = CsaPageTierState::Free;
    int32_t lat_phys = kCsaTierColdPage;
    int32_t ik_phys = kCsaTierColdPage;
    int32_t ram_slot = kCsaTierColdPage;
    int32_t logical_page = -1;
    uint32_t slot_mask = 0;
    uint32_t write_pin_mask = 0;
    uint16_t step_pin_count = 0;
    uint64_t last_epoch = 0;

    bool pinned() const { return write_pin_mask != 0 || step_pin_count != 0; }
  };

  void check_slot(int slot) const {
    if (slot < 0 || slot >= slots_) throw std::invalid_argument("csa kv tier: invalid slot");
  }
  size_t flat_idx(int slot, int lp) const {
    return static_cast<size_t>(slot) * static_cast<size_t>(slot_pages_) + static_cast<size_t>(lp);
  }

  void mark_ik(size_t lo, size_t hi) {
    if (lo >= hi) return;
    if (ik_dirty_hi_ <= ik_dirty_lo_) {
      ik_dirty_lo_ = lo;
      ik_dirty_hi_ = hi;
    } else {
      ik_dirty_lo_ = std::min(ik_dirty_lo_, lo);
      ik_dirty_hi_ = std::max(ik_dirty_hi_, hi);
    }
  }
  void mark_lat(size_t lo, size_t hi) {
    if (lo >= hi) return;
    if (lat_dirty_hi_ <= lat_dirty_lo_) {
      lat_dirty_lo_ = lo;
      lat_dirty_hi_ = hi;
    } else {
      lat_dirty_lo_ = std::min(lat_dirty_lo_, lo);
      lat_dirty_hi_ = std::max(lat_dirty_hi_, hi);
    }
  }

  int32_t alloc_ram_slot() {
    if (free_ram_.empty()) throw std::runtime_error("csa kv tier: DDR4 shadow pool exhausted");
    const int32_t rs = free_ram_.back();
    free_ram_.pop_back();
    return rs;
  }

  int count_unpinned_hot() const {
    int n = 0;
    for (int32_t h = 0; h < vram_lat_pages_; ++h) {
      const int32_t owner = vram_owner_[static_cast<size_t>(h)];
      if (owner >= 0 && !vpages_[static_cast<size_t>(owner)].pinned()) ++n;
    }
    return n;
  }

  void update_tables_for_vid(int32_t vid, bool update_ik, bool update_lat) {
    const VPage &vp = vpages_[static_cast<size_t>(vid)];
    uint32_t mask = vp.slot_mask;
    const int32_t lat_val = vp.lat_phys >= 0 ? vp.lat_phys : 0;
    while (mask != 0) {
      const int s = std::countr_zero(mask);
      mask &= mask - 1;
      const size_t idx = flat_idx(s, vp.logical_page);
      if (update_ik) {
        ik_table_[idx] = vp.ik_phys;
        mark_ik(idx, idx + 1);
      }
      if (update_lat) {
        lat_table_[idx] = lat_val;
        mark_lat(idx, idx + 1);
      }
    }
  }

  void detach_slot_from_vid(int slot, int32_t vid) {
    VPage &vp = vpages_[static_cast<size_t>(vid)];
    const uint32_t sbit = uint32_t{1} << slot;
    vp.slot_mask &= ~sbit;
    vp.write_pin_mask &= ~sbit;
    if (vp.slot_mask != 0) return;

    if (vp.tier == CsaPageTierState::Cold) {
      --cold_count_;
    } else if (vp.tier != CsaPageTierState::Free) {
      vram_owner_[static_cast<size_t>(vp.lat_phys)] = kCsaTierColdPage;
      free_vram_.push_back(vp.lat_phys);
      --hot_count_;
    }
    if (vp.step_pin_count > 0) {
      step_pinned_.erase(std::remove(step_pinned_.begin(), step_pinned_.end(), vid), step_pinned_.end());
    }
    if (vp.ram_slot >= 0) free_ram_.push_back(vp.ram_slot);
    vp = VPage{};
    free_vids_.push_back(vid);
  }

  bool evict_one_lru(CsaTierPlan &plan) {
    if (!tiering_) return false;
    int32_t best_frame = -1;
    uint64_t best_epoch = std::numeric_limits<uint64_t>::max();
    bool best_clean = false;

    for (int32_t h = 0; h < vram_lat_pages_; ++h) {
      const int32_t vid = vram_owner_[static_cast<size_t>(h)];
      if (vid < 0) continue;
      const VPage &vp = vpages_[static_cast<size_t>(vid)];
      if (vp.pinned()) continue;
      const bool clean = (vp.tier == CsaPageTierState::HotClean);
      if (vp.last_epoch < best_epoch || (vp.last_epoch == best_epoch && clean && !best_clean)) {
        best_epoch = vp.last_epoch;
        best_clean = clean;
        best_frame = h;
      }
    }
    if (best_frame < 0) return false;

    const int32_t vid = vram_owner_[static_cast<size_t>(best_frame)];
    VPage &vp = vpages_[static_cast<size_t>(vid)];
    const bool need_d2h = (vp.tier == CsaPageTierState::HotDirty);
    const bool need_d2d_ik = (vp.ik_phys < vram_lat_pages_);
    if (vp.ram_slot < 0) vp.ram_slot = alloc_ram_slot();
    const int32_t dst_ik = vram_lat_pages_ + vid;

    if (need_d2h || need_d2d_ik) {
      plan.evicts.push_back(CsaTierEvictOp{vid, best_frame, vp.ram_slot, vp.ik_phys, dst_ik, need_d2h, need_d2d_ik});
    }
    if (need_d2h) ++stats_.dirty_evictions;
    else ++stats_.zero_copy_evictions;
    if (need_d2d_ik) ++stats_.ik_relocations;
    ++stats_.evictions;

    vram_owner_[static_cast<size_t>(best_frame)] = kCsaTierColdPage;
    free_vram_.push_back(best_frame);
    vp.lat_phys = kCsaTierColdPage;
    if (need_d2d_ik) vp.ik_phys = dst_ik;
    vp.tier = CsaPageTierState::Cold;
    --hot_count_;
    ++cold_count_;
    update_tables_for_vid(vid, /*update_ik=*/need_d2d_ik, /*update_lat=*/true);
    return true;
  }

  bool promote_vid(int32_t vid, bool for_write, CsaTierPlan &plan) {
    VPage &vp = vpages_[static_cast<size_t>(vid)];
    if (vp.tier == CsaPageTierState::Free) return false;

    if (vp.tier != CsaPageTierState::Cold) {
      if (for_write) {
        const bool restore_ik = (vp.ik_phys >= vram_lat_pages_);
        if (restore_ik) {
          plan.promotes.push_back(CsaTierPromoteOp{vid, vp.ram_slot, vp.lat_phys, vp.ik_phys,
                                                   /*copy_lat_h2d=*/false, /*restore_ik_d2d=*/true});
          vp.ik_phys = vp.lat_phys;
          update_tables_for_vid(vid, /*update_ik=*/true, /*update_lat=*/false);
        }
        vp.tier = CsaPageTierState::HotDirty;
      }
      vp.last_epoch = ++epoch_;
      return true;
    }

    if (free_vram_.empty() && !evict_one_lru(plan)) return false;
    const int32_t frame = free_vram_.back();
    free_vram_.pop_back();
    vram_owner_[static_cast<size_t>(frame)] = vid;
    vp.lat_phys = frame;
    const bool restore_ik = for_write && (vp.ik_phys >= vram_lat_pages_);
    plan.promotes.push_back(CsaTierPromoteOp{vid, vp.ram_slot, frame, vp.ik_phys,
                                             /*copy_lat_h2d=*/true, restore_ik});
    if (restore_ik) vp.ik_phys = frame;
    vp.tier = for_write ? CsaPageTierState::HotDirty : CsaPageTierState::HotClean;
    vp.last_epoch = ++epoch_;
    ++hot_count_;
    --cold_count_;
    ++stats_.promotions;
    update_tables_for_vid(vid, /*update_ik=*/restore_ik, /*update_lat=*/true);
    return true;
  }

  bool unshare_single_page(int slot, int lp, CsaTierPlan &plan) {
    const size_t idx = flat_idx(slot, lp);
    const int32_t old_vid = slot_vid_[idx];
    if (old_vid < 0 || std::popcount(vpages_[static_cast<size_t>(old_vid)].slot_mask) <= 1) return true;
    if (free_vids_.empty()) return false;
    if (free_vram_.empty() && !evict_one_lru(plan)) return false;

    const int32_t new_vid = free_vids_.back();
    free_vids_.pop_back();
    const int32_t frame = free_vram_.back();
    free_vram_.pop_back();

    const VPage &old_vp = vpages_[static_cast<size_t>(old_vid)];
    plan.cow_copies.push_back(CsaTierCowOp{old_vp.lat_phys, old_vp.ram_slot, frame, old_vp.ik_phys, frame});

    const uint32_t sbit = uint32_t{1} << slot;
    vpages_[static_cast<size_t>(old_vid)].slot_mask &= ~sbit;
    vpages_[static_cast<size_t>(old_vid)].write_pin_mask &= ~sbit;

    VPage &nvp = vpages_[static_cast<size_t>(new_vid)];
    nvp = VPage{};
    nvp.tier = CsaPageTierState::HotDirty;
    nvp.lat_phys = frame;
    nvp.ik_phys = frame;
    nvp.logical_page = lp;
    nvp.slot_mask = sbit;
    nvp.write_pin_mask = sbit;
    nvp.last_epoch = ++epoch_;

    vram_owner_[static_cast<size_t>(frame)] = new_vid;
    ++hot_count_;
    slot_vid_[idx] = new_vid;
    ik_table_[idx] = frame;
    lat_table_[idx] = frame;
    mark_ik(idx, idx + 1);
    mark_lat(idx, idx + 1);
    ++stats_.cow_unshares;
    return true;
  }

  int slots_ = 0;
  int slot_pages_ = 0;
  int max_vids_ = 0;
  int vram_lat_pages_ = 0;
  int total_ik_pages_ = 0;
  int ram_shadow_pages_ = 0;
  int high_water_ = 0;
  int low_water_ = 0;
  bool tiering_ = false;
  int hot_count_ = 0;
  int cold_count_ = 0;
  uint64_t epoch_ = 0;

  std::vector<int32_t> slot_vid_;    // [slots][slot_pages] -> vid (-1 unmapped)
  std::vector<int32_t> ik_table_;    // [slots][slot_pages] -> VRAM ik physical page
  std::vector<int32_t> lat_table_;   // [slots][slot_pages] -> VRAM lat physical page (0 when cold/unmapped)
  std::vector<int> held_;            // [slots] held logical pages
  std::vector<VPage> vpages_;        // [max_vids]
  std::vector<int32_t> vram_owner_;  // [vram_lat_pages] -> owning vid (-1 free)
  std::vector<int32_t> free_vids_;
  std::vector<int32_t> free_vram_;
  std::vector<int32_t> free_ram_;
  std::vector<int32_t> step_pinned_;
  std::vector<int32_t> tmp_vids_;

  size_t ik_dirty_lo_ = 0, ik_dirty_hi_ = 0;
  size_t lat_dirty_lo_ = 0, lat_dirty_hi_ = 0;
  CsaTierStats stats_;
};

// Multi-source DeepSeek-V4.1 tier manager owning independent CsaKvTierTables per owned KV source layer
// (layers {2, 8, 14, 20} on TP8; {2, 8, 14} on PP2 Stage 0; {20} on PP2 Stage 1) so each indexer keeps its
// own independent hot working set without cross-layer thrashing.
class Ds41CsaKvTier {
 public:
  struct SourceEntry {
    int layer = -1;
    int ratio = 1;
    CsaKvTierTable table;
  };

  Ds41CsaKvTier() = default;

  Ds41CsaKvTier(std::span<const int> kv_sources, std::span<const int> ratios, const CsaKvTierConfig &cfg)
      : cfg_(cfg), budget_(csa_kv_tier_plan_budget(cfg)) {
    sources_.reserve(kv_sources.size());
    for (int l : kv_sources) {
      if (l < 0 || static_cast<size_t>(l) >= ratios.size()) throw std::invalid_argument("ds41 csa kv tier: invalid kv source");
      const int ratio = ratios[static_cast<size_t>(l)];
      const bool is_r2 = ratio > 1;
      const int sp = is_r2 ? budget_.slot_pages_r2 : budget_.slot_pages_r1;
      const int vram_p = is_r2 ? budget_.vram_lat_pages_r2 : budget_.vram_lat_pages_r1;
      const int tot_p = is_r2 ? budget_.total_vpages_r2 : budget_.total_vpages_r1;
      const int hw = is_r2 ? budget_.high_water_r2 : budget_.high_water_r1;
      const int lw = is_r2 ? budget_.low_water_r2 : budget_.low_water_r1;
      sources_.push_back(SourceEntry{l, ratio, CsaKvTierTable(cfg.slots, sp, vram_p, tot_p, hw, lw)});
    }
  }

  const CsaKvTierConfig &config() const { return cfg_; }
  const CsaKvTierBudget &budget() const { return budget_; }
  bool tiering_enabled() const { return budget_.tiering; }
  bool has_cold_pages() const {
    for (const auto &s : sources_)
      if (s.table.has_cold_pages()) return true;
    return false;
  }

  size_t num_sources() const { return sources_.size(); }
  SourceEntry &source_at(size_t idx) { return sources_.at(idx); }
  const SourceEntry &source_at(size_t idx) const { return sources_.at(idx); }

  SourceEntry *find_source(int kv_src_layer) {
    for (auto &s : sources_)
      if (s.layer == kv_src_layer) return &s;
    return nullptr;
  }
  const SourceEntry *find_source(int kv_src_layer) const {
    for (const auto &s : sources_)
      if (s.layer == kv_src_layer) return &s;
    return nullptr;
  }

  bool reserve_tokens(int slot, int64_t tokens, std::vector<CsaTierPlan> &plans) {
    plans.resize(sources_.size());
    for (auto &p : plans) p.clear();
    // Atomic check across all sources before mutating any table.
    for (const auto &s : sources_) {
      const int64_t rows = (std::max<int64_t>(0, tokens) + s.ratio - 1) / s.ratio;
      const int want = CsaKvTierTable::pages_for_rows(rows);
      if (want > s.table.slot_pages()) return false;
      const int add = std::max(0, want - s.table.held_pages(slot));
      if (add > s.table.free_virtual_pages()) return false;
    }
    for (size_t idx = 0; idx < sources_.size(); ++idx) {
      const int64_t rows = (std::max<int64_t>(0, tokens) + sources_[idx].ratio - 1) / sources_[idx].ratio;
      if (!sources_[idx].table.reserve(slot, rows, plans[idx])) return false;
    }
    return true;
  }

  bool share_tokens(int dst, int src, int64_t prefix_tokens) {
    if (prefix_tokens <= 0 || prefix_tokens % 128 != 0) return false;
    for (const auto &s : sources_) {
      const int np = static_cast<int>(prefix_tokens / (static_cast<int64_t>(s.ratio) * kCsaTierPageRows));
      if (np < 1 || np > s.table.held_pages(src) || np > s.table.slot_pages()) return false;
    }
    for (auto &s : sources_) {
      const int np = static_cast<int>(prefix_tokens / (static_cast<int64_t>(s.ratio) * kCsaTierPageRows));
      if (!s.table.share(dst, src, np)) return false;
    }
    return true;
  }

  void trim_tokens(int slot, int64_t tokens) {
    for (auto &s : sources_) {
      const int64_t rows = (std::max<int64_t>(0, tokens) + s.ratio - 1) / s.ratio;
      s.table.trim(slot, rows);
    }
  }

  void release_slot(int slot) {
    for (auto &s : sources_) s.table.release(slot);
  }

  bool check_invariants() const {
    for (const auto &s : sources_)
      if (!s.table.check_invariants()) return false;
    return true;
  }

 private:
  CsaKvTierConfig cfg_;
  CsaKvTierBudget budget_;
  std::vector<SourceEntry> sources_;
};

}  // namespace xenithium::arch::deepseek41
