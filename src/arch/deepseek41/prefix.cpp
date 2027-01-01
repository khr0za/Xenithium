// Xenithium · DeepSeek-V4.1-Flash prefix cache: paged CSA KvPages (CoW share / copy),
// host-RAM recurrent snapshots (window rings + ratio-2 open blocks + Engram history),
// and RAM-backed prefix archive for large system RAM (1.0 TiB friendly).
//
// All cards in a TP group hold bit-identical CSA windows, open blocks and compressed KV pages,
// so each host-RAM snapshot and archived KV copy stores a single copy per pipeline stage and
// broadcasts to every card on restore.
#include "model_internal.hpp"
#include "head.hpp"
#include "dspark_gpu.hpp"
#include "xenithium/arch/deepseek41/dspark.hpp"
#include "xenithium/arch/deepseek41/prefix_cache.hpp"
#include "xenithium/arch/deepseek41/prompt_stream.hpp"
#include "xenithium/arch/common/side_copy.hpp"
#include "csa_kv_tier_rt.hpp"

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstring>
#include <future>
#include <limits>
#include <stdexcept>
#include <vector>

namespace xenithium::arch::deepseek41 {

namespace k = xenithium::kernels;

struct Model::PrefixCache {
  struct SnapRec {
    bool used = false;
    int64_t pos = 0;
    std::vector<int32_t> seq;
    std::shared_ptr<std::vector<uint8_t>> state;  // win rings + ratio-2 open blocks (single copy per stage); the KV store's threads can hold it
    int enc_id = -1;             // PP2 Stage 0 linked snapshot id
    // Lower-only: valid are every layer's compressed KV and the windows of the layers below the last KV source (20).
    // The windows of layers 20..39 are NOT populated, so only a prompt of pos + upper_span() tokens continues here.
    bool lower = false;

    // The buffer for a new state: another one while the KV store still copies the last one.
    std::vector<uint8_t> &fresh_state() {
      if (!state || state.use_count() > 1) state = std::make_shared<std::vector<uint8_t>>();
      return *state;
    }
  };

  struct StageRam {
    std::vector<uint8_t> state;  // win rings + ratio-2 open blocks
    std::vector<uint8_t> kv;     // compressed lat + ik pages for [0, pos / ratio)
  };

  struct RamPayload {
    int64_t pos = 0;
    std::vector<int32_t> seq;
    StageRam local;
    StageRam enc;  // PP2 Stage 0 state + compressed KV
    bool lower = false;  // SnapRec::lower
  };

  Fabric &fab;
  int nc = 0;
  Ds41KvPool pool;
  std::vector<int32_t *> pages_r2;  // per-card device page table for ratio-2 KV sources
  std::vector<int32_t *> pages_r1;  // per-card device page table for ratio-1 KV sources
  int32_t *pin_r2 = nullptr;        // pinned host mirror for async ratio-2 page-table DMA
  int32_t *pin_r1 = nullptr;        // pinned host mirror for async ratio-1 page-table DMA
  std::array<sycl::event, kMaxCards> upload_ev{};
  bool upload_pending = false;
  size_t state_bytes = 0;
  int snap_cap = 0;
  std::vector<SnapRec> snaps;
  RamPrefixArchive<RamPayload> ram;
  std::shared_ptr<CsaKvTierRuntime> tier;
  std::vector<CsaTierPlan> tier_plans;
  std::unique_ptr<SideCopy> side;  // the KV store's copies (store_ready)

  // A record that is not in use, or -1.
  int snap_slot() {
    for (size_t i = 0; i < snaps.size(); ++i)
      if (!snaps[i].used) return static_cast<int>(i);
    if (static_cast<int>(snaps.size()) >= snap_cap) return -1;
    snaps.emplace_back();
    return static_cast<int>(snaps.size()) - 1;
  }

  PrefixCache(Fabric &f, int cards) : fab(f), nc(cards), pages_r2(static_cast<size_t>(cards), nullptr),
                                      pages_r1(static_cast<size_t>(cards), nullptr) {}

  void wait_uploads() {
    if (!upload_pending) return;
    for (int c = 0; c < nc; ++c) upload_ev[static_cast<size_t>(c)].wait_and_throw();
    upload_pending = false;
  }

  ~PrefixCache() {
    tier.reset();
    if (upload_pending) {
      for (int c = 0; c < nc; ++c) {
        try { upload_ev[static_cast<size_t>(c)].wait(); } catch (...) {}
      }
      upload_pending = false;
    }
    if (pin_r2) fab.release(pin_r2);
    if (pin_r1) fab.release(pin_r1);
    for (int32_t *p : pages_r2)
      if (p) fab.release(p);
    for (int32_t *p : pages_r1)
      if (p) fab.release(p);
  }

  static void restore_stage_state(Fabric &fab, const std::vector<std::unique_ptr<Card>> &cards, const Config &cfg,
                                  k::CsaKvFmt kv_fmt, int nc, size_t state_bytes, int slot,
                                  const uint8_t *src, size_t bytes) {
    if (bytes != state_bytes) throw std::logic_error("deepseek41 prefix: snapshot state size mismatch");
    const int ring_rows = cards[0]->win[static_cast<size_t>(cfg.first_layer)].ring_rows > 0
                              ? cards[0]->win[static_cast<size_t>(cfg.first_layer)].ring_rows
                              : k::kCsaRing;
    const size_t win_data_bytes = k::csa_win_bytes(ring_rows, kv_fmt);
    const size_t win_scale_elems = k::csa_win_scale_elems(ring_rows, kv_fmt);
    const size_t win_scale_bytes = win_scale_elems * 2;
    const size_t win_bf_elems = static_cast<size_t>(ring_rows) * k::kCsaLat;
    const size_t open_elems = static_cast<size_t>(k::kCsaOpen) * 2 * k::kCsaLat;
    // Fan out H2D restores across all cards in parallel (in-order queues order after prior work), then wait once.
    for (int c = 0; c < nc; ++c) {
      auto &q = fab.compute(static_cast<size_t>(c));
      Card &K = *cards[static_cast<size_t>(c)];
      size_t off = 0;
      for (int l = cfg.first_layer; l < cfg.layer_end(); ++l) {
        if (!cfg.owns(l)) continue;
        const auto &w = K.win[static_cast<size_t>(l)];
        if (kv_fmt == k::CsaKvFmt::bf16) {
          q.memcpy(w.rows + static_cast<size_t>(slot) * win_bf_elems, src + off, win_data_bytes);
          off += win_data_bytes;
        } else {
          q.memcpy(w.qdata + static_cast<size_t>(slot) * win_data_bytes, src + off, win_data_bytes);
          off += win_data_bytes;
          q.memcpy(w.qscale + static_cast<size_t>(slot) * win_scale_elems, src + off, win_scale_bytes);
          off += win_scale_bytes;
        }
      }
      for (int l : cfg.kv_sources) {
        if (!cfg.owns(l) || cfg.ratios[static_cast<size_t>(l)] <= 1) continue;
        const size_t n = open_elems * 4;
        q.memcpy(K.kv[static_cast<size_t>(l)].open + static_cast<size_t>(slot) * open_elems, src + off, n);
        off += n;
      }
    }
    for (int c = 0; c < nc; ++c) fab.compute(static_cast<size_t>(c)).wait_and_throw();
  }

  static void restore_stage_kv_ram(Fabric &fab, const std::vector<std::unique_ptr<Card>> &cards, const Config &cfg,
                                   k::CsaKvFmt kv_fmt, int nc, const Ds41KvPool &pool, int slot, int64_t pos,
                                   const uint8_t *src, size_t bytes, CsaKvTierRuntime *tier = nullptr) {
    const size_t lat_pg_bytes = k::csa_page_lat_bytes(kv_fmt);
    const size_t lat_s_elems = k::csa_page_scale_elems(kv_fmt);
    const size_t lat_s_bytes = lat_s_elems * 2;
    const size_t ik_pg_bytes = k::csa_page_ik_elems() * 2;
    const bool tiered = tier != nullptr && tier->enabled();
    auto pages_for_layer = [&](int l) -> int {
      const int ratio = cfg.ratios[static_cast<size_t>(l)];
      return static_cast<int>((pos / ratio + k::kCsaPage - 1) / k::kCsaPage);
    };
    auto phys_page = [&](int l, int logical) -> int32_t {
      const int ratio = cfg.ratios[static_cast<size_t>(l)];
      if (pool.shared()) return ratio > 1 ? pool.page_r2(slot, logical) : pool.page_r1(slot, logical);
      const k::CsaKv &kv = cards[0]->kv[static_cast<size_t>(l)];
      const int sp = kv.slot_pages > 0 ? kv.slot_pages : (kv.max_rows / k::kCsaPage);
      return static_cast<int32_t>(slot * sp + logical);
    };
    size_t total = 0;
    for (int l : cfg.kv_sources) {
      if (!cfg.needs_kv_cache(l)) continue;
      total += static_cast<size_t>(pages_for_layer(l)) * (lat_pg_bytes + lat_s_bytes + ik_pg_bytes);
    }
    if (bytes != total) throw std::logic_error("deepseek41 prefix: RAM KV payload size mismatch");
    if (tiered) {
      // Write cold lat pages once directly into NUMA-local pinned DDR4 shadows (0 PCIe H2D for cold lat).
      size_t off_cold = 0;
      for (int l : cfg.kv_sources) {
        if (!cfg.needs_kv_cache(l)) continue;
        const int np = pages_for_layer(l);
        for (int p = 0; p < np; ++p) {
          const uint8_t *lat_ptr = src + off_cold;
          const uint8_t *sc_ptr = lat_s_bytes > 0 ? (src + off_cold + lat_pg_bytes) : nullptr;
          tier->copy_host_lat_to_cold(l, slot, p, lat_ptr, sc_ptr);
          off_cold += lat_pg_bytes + lat_s_bytes + ik_pg_bytes;
        }
      }
    }
    for (int c = 0; c < nc; ++c) {
      auto &q = fab.compute(static_cast<size_t>(c));
      Card &K = *cards[static_cast<size_t>(c)];
      size_t off = 0;
      for (int l : cfg.kv_sources) {
        if (!cfg.needs_kv_cache(l)) continue;
        k::CsaKv &kv = K.kv[static_cast<size_t>(l)];
        const auto *tsrc = tiered ? tier->tier().find_source(l) : nullptr;
        const int np = pages_for_layer(l);
        for (int p = 0; p < np; ++p) {
          const int32_t lat_pp = tsrc ? tsrc->table.lat_phys_at(slot, p) : phys_page(l, p);
          const int32_t ik_pp = tsrc ? tsrc->table.ik_phys_at(slot, p) : phys_page(l, p);
          if (lat_pp >= 0) {
            const size_t pp = static_cast<size_t>(lat_pp);
            if (kv_fmt == k::CsaKvFmt::bf16) {
              q.memcpy(kv.lat + pp * k::csa_page_lat_elems(), src + off, lat_pg_bytes);
            } else {
              q.memcpy(kv.lat_q + pp * lat_pg_bytes, src + off, lat_pg_bytes);
              q.memcpy(kv.lat_s + pp * lat_s_elems, src + off + lat_pg_bytes, lat_s_bytes);
            }
          }
          off += lat_pg_bytes + lat_s_bytes;
          q.memcpy(kv.ik + static_cast<size_t>(ik_pp) * k::csa_page_ik_elems(), src + off, ik_pg_bytes);
          off += ik_pg_bytes;
        }
      }
    }
    for (int c = 0; c < nc; ++c) fab.compute(static_cast<size_t>(c)).wait_and_throw();
  }
};

namespace {

size_t stage_state_bytes(const Config &cfg, int ring_rows, k::CsaKvFmt fmt) {
  const size_t win_bytes = k::csa_win_bytes(ring_rows, fmt) + k::csa_win_scale_elems(ring_rows, fmt) * 2;
  size_t total = static_cast<size_t>(cfg.owned_layers()) * win_bytes;
  for (int l : cfg.kv_sources)
    if (cfg.owns(l) && cfg.ratios[static_cast<size_t>(l)] > 1)
      total += static_cast<size_t>(k::kCsaOpen) * 2 * k::kCsaLat * 4;
  return total;
}

}  // namespace

void Model::enable_prefix_cache(double host_gib) {
  if (host_gib <= 0.0 || hattn_) return;
  bool has_r2 = false, has_r1 = false;
  for (int l : cfg_.kv_sources) {
    if (!cfg_.needs_kv_cache(l)) continue;
    if (cfg_.ratios[static_cast<size_t>(l)] > 1) has_r2 = true;
    else has_r1 = true;
  }
  if (pp_) pp_->encoder.enable_prefix_cache(host_gib * 0.5);

  auto pc = std::make_shared<PrefixCache>(fab_, nc_);
  // Native CsaStep::tree_mask uses zero shadow KV slots, so CoW KvPages works even with opt_.tree enabled.
  const bool shared_cow = true;
  pc->pool = Ds41KvPool(slots_, cap_, shared_cow, has_r2, has_r1, static_cast<int>(pool_cap_ / 2 / k::kCsaPage),
                        static_cast<int>(pool_cap_ / k::kCsaPage));
  const int ring_rows = cards_[0]->win[static_cast<size_t>(cfg_.first_layer)].ring_rows;
  pc->state_bytes = stage_state_bytes(cfg_, ring_rows > 0 ? ring_rows : k::kCsaRing, kv_fmt_);

  const size_t total_state = pc->state_bytes + (pp_ && pp_->encoder.prefix_ ? pp_->encoder.prefix_->state_bytes : 0);
  const double budget_bytes = host_gib * 1073741824.0;
  const size_t snap_budget = static_cast<size_t>(budget_bytes * 0.25);
  const size_t ram_budget = static_cast<size_t>(budget_bytes * 0.75);
  pc->snap_cap = total_state > 0 ? static_cast<int>(std::clamp<size_t>(snap_budget / total_state, 16, 256)) : 0;
  // Allocate up to 256 RAM-archived prefixes within the remaining host RAM budget (1.0 TiB RAM friendly).
  pc->ram = RamPrefixArchive<PrefixCache::RamPayload>(256, std::max<size_t>(ram_budget, 64ull << 20));

  if (shared_cow) {
    if (has_r2) {
      const auto &tbl = pc->pool.r2().table();
      pc->pin_r2 = static_cast<int32_t *>(fab_.alloc_host(std::max<size_t>(tbl.size() * 4, 64)));
      if (!tbl.empty()) std::memcpy(pc->pin_r2, tbl.data(), tbl.size() * 4);
    }
    if (has_r1) {
      const auto &tbl = pc->pool.r1().table();
      pc->pin_r1 = static_cast<int32_t *>(fab_.alloc_host(std::max<size_t>(tbl.size() * 4, 64)));
      if (!tbl.empty()) std::memcpy(pc->pin_r1, tbl.data(), tbl.size() * 4);
    }
    for (int c = 0; c < nc_; ++c) {
      Card &K = *cards_[static_cast<size_t>(c)];
      auto &q = fab_.compute(static_cast<size_t>(c));
      if (has_r2) {
        const auto &tbl = pc->pool.r2().table();
        pc->pages_r2[static_cast<size_t>(c)] = static_cast<int32_t *>(fab_.alloc(static_cast<size_t>(c), std::max<size_t>(tbl.size() * 4, 64)));
        if (!tbl.empty()) q.memcpy(pc->pages_r2[static_cast<size_t>(c)], pc->pin_r2, tbl.size() * 4);
      }
      if (has_r1) {
        const auto &tbl = pc->pool.r1().table();
        pc->pages_r1[static_cast<size_t>(c)] = static_cast<int32_t *>(fab_.alloc(static_cast<size_t>(c), std::max<size_t>(tbl.size() * 4, 64)));
        if (!tbl.empty()) q.memcpy(pc->pages_r1[static_cast<size_t>(c)], pc->pin_r1, tbl.size() * 4);
      }
      for (int l : cfg_.kv_sources) {
        if (!cfg_.needs_kv_cache(l)) continue;
        K.kv[static_cast<size_t>(l)].pages = cfg_.ratios[static_cast<size_t>(l)] > 1 ? pc->pages_r2[static_cast<size_t>(c)]
                                                                                     : pc->pages_r1[static_cast<size_t>(c)];
      }
    }
    for (int c = 0; c < nc_; ++c) fab_.compute(static_cast<size_t>(c)).wait_and_throw();
    if (has_r2) pc->pool.r2().clear_dirty();
    if (has_r1) pc->pool.r1().clear_dirty();
  }
  if (kv_tier_ && kv_tier_->enabled()) {
    // Reuse Model's auto-tiered runtime and re-bind split ik page tables onto cards_[c]->kv[l].pages.
    pc->tier = kv_tier_;
    pc->tier->attach_index_page_tables(cards_);
  } else {
    // Full VRAM slabs allocated in Model::Model: keep zero-overhead pass-through mode.
    CsaKvTierConfig tier_cfg;
    tier_cfg.vram_lat_budget_per_card = std::numeric_limits<int64_t>::max();
    tier_cfg.max_ram_shadow_bytes = static_cast<int64_t>(std::max<size_t>(ram_budget, 64ull << 20));
    pc->tier = std::make_shared<CsaKvTierRuntime>(fab_, cfg_, kv_fmt_, nc_, slots_, cap_, cards_, tier_cfg);
  }
  prefix_ = std::move(pc);
}

void Model::prefix_upload_pages() {
  if (!prefix_ || !prefix_->pool.shared()) return;
  if (prefix_->tier && prefix_->tier->enabled()) prefix_->tier->upload_all_dirty_tables();
  const bool raw_d2 = prefix_->pool.has_r2() && prefix_->pool.r2().dirty();
  const bool raw_d1 = prefix_->pool.has_r1() && prefix_->pool.r1().dirty();
  if (!raw_d2 && !raw_d1) return;
  const size_t lo2 = raw_d2 ? prefix_->pool.r2().dirty_lo() : 0;
  const size_t hi2 = raw_d2 ? prefix_->pool.r2().dirty_hi() : 0;
  const size_t lo1 = raw_d1 ? prefix_->pool.r1().dirty_lo() : 0;
  const size_t hi1 = raw_d1 ? prefix_->pool.r1().dirty_hi() : 0;
  const bool d2 = raw_d2 && hi2 > lo2;
  const bool d1 = raw_d1 && hi1 > lo1;
  if (d2 || d1) {
    // Fence against any prior async pinned upload before updating the pinned host mirror.
    prefix_->wait_uploads();
    if (d2) std::memcpy(prefix_->pin_r2 + lo2, prefix_->pool.r2().table().data() + lo2, (hi2 - lo2) * 4);
    if (d1) std::memcpy(prefix_->pin_r1 + lo1, prefix_->pool.r1().table().data() + lo1, (hi1 - lo1) * 4);
    // Fan out non-blocking pinned H2D page-table updates across all cards on their in-order compute queues.
    for (int c = 0; c < nc_; ++c) {
      auto &q = fab_.compute(static_cast<size_t>(c));
      sycl::event ev;
      if (d2) ev = q.memcpy(prefix_->pages_r2[static_cast<size_t>(c)] + lo2, prefix_->pin_r2 + lo2, (hi2 - lo2) * 4);
      if (d1) ev = q.memcpy(prefix_->pages_r1[static_cast<size_t>(c)] + lo1, prefix_->pin_r1 + lo1, (hi1 - lo1) * 4);
      prefix_->upload_ev[static_cast<size_t>(c)] = ev;
    }
    prefix_->upload_pending = true;
  }
  if (raw_d2) prefix_->pool.r2().clear_dirty();
  if (raw_d1) prefix_->pool.r1().clear_dirty();
}

// The cards hold copies of this table (prefix_upload_pages), so a page lookup needs no device read.
const int32_t *Model::prefix_page_row(int layer, int slot) const {
  if (!prefix_ || !prefix_->pool.shared()) return nullptr;
  const auto &pages = cfg_.ratios[static_cast<size_t>(layer)] > 1 ? prefix_->pool.r2() : prefix_->pool.r1();
  return pages.table().data() + static_cast<size_t>(slot) * static_cast<size_t>(pages.slot_pages());
}

void Model::prefix_copy_stage_state(int slot, std::vector<uint8_t> &buf, bool save) {
  const size_t bytes = prefix_->state_bytes;
  if (save) buf.resize(bytes);
  else if (buf.size() != bytes) throw std::logic_error("deepseek41 prefix: snapshot state size mismatch");

  const int ring_rows = cards_[0]->win[static_cast<size_t>(cfg_.first_layer)].ring_rows > 0
                            ? cards_[0]->win[static_cast<size_t>(cfg_.first_layer)].ring_rows
                            : k::kCsaRing;
  const size_t win_data_bytes = k::csa_win_bytes(ring_rows, kv_fmt_);
  const size_t win_scale_elems = k::csa_win_scale_elems(ring_rows, kv_fmt_);
  const size_t win_scale_bytes = win_scale_elems * 2;
  const size_t win_bf_elems = static_cast<size_t>(ring_rows) * k::kCsaLat;

  if (save) {
    auto &q = fab_.compute(0);
    const Card &K = *cards_[0];
    size_t off = 0;
    for (int l = cfg_.first_layer; l < cfg_.layer_end(); ++l) {
      if (!cfg_.owns(l)) continue;
      const auto &w = K.win[static_cast<size_t>(l)];
      if (kv_fmt_ == k::CsaKvFmt::bf16) {
        q.memcpy(buf.data() + off, w.rows + static_cast<size_t>(slot) * win_bf_elems, win_data_bytes);
        off += win_data_bytes;
      } else {
        q.memcpy(buf.data() + off, w.qdata + static_cast<size_t>(slot) * win_data_bytes, win_data_bytes);
        off += win_data_bytes;
        q.memcpy(buf.data() + off, w.qscale + static_cast<size_t>(slot) * win_scale_elems, win_scale_bytes);
        off += win_scale_bytes;
      }
    }
    const size_t open_elems = static_cast<size_t>(k::kCsaOpen) * 2 * k::kCsaLat;
    for (int l : cfg_.kv_sources) {
      if (!cfg_.owns(l) || cfg_.ratios[static_cast<size_t>(l)] <= 1) continue;
      const size_t n = open_elems * 4;
      q.memcpy(buf.data() + off, K.kv[static_cast<size_t>(l)].open + static_cast<size_t>(slot) * open_elems, n);
      off += n;
    }
    q.wait_and_throw();
  } else {
    PrefixCache::restore_stage_state(fab_, cards_, cfg_, kv_fmt_, nc_, prefix_->state_bytes, slot, buf.data(), buf.size());
  }
}

void Model::prefix_copy_stage_kv_ram(int slot, int64_t pos, std::vector<uint8_t> &buf, bool save) {
  if (!save) {
    PrefixCache::restore_stage_kv_ram(fab_, cards_, cfg_, kv_fmt_, nc_, prefix_->pool, slot, pos, buf.data(), buf.size(),
                                      prefix_->tier.get());
    return;
  }
  const size_t lat_pg_bytes = k::csa_page_lat_bytes(kv_fmt_);
  const size_t lat_s_elems = k::csa_page_scale_elems(kv_fmt_);
  const size_t lat_s_bytes = lat_s_elems * 2;
  const size_t ik_pg_bytes = k::csa_page_ik_elems() * 2;
  const bool tiered = prefix_->tier && prefix_->tier->enabled();
  auto pages_for_layer = [&](int l) -> int {
    const int ratio = cfg_.ratios[static_cast<size_t>(l)];
    return static_cast<int>((pos / ratio + k::kCsaPage - 1) / k::kCsaPage);
  };
  auto phys_page = [&](int l, int logical) -> int32_t {
    const int ratio = cfg_.ratios[static_cast<size_t>(l)];
    if (prefix_->pool.shared()) return ratio > 1 ? prefix_->pool.page_r2(slot, logical) : prefix_->pool.page_r1(slot, logical);
    const k::CsaKv &kv = cards_[0]->kv[static_cast<size_t>(l)];
    const int sp = kv.slot_pages > 0 ? kv.slot_pages : (kv.max_rows / k::kCsaPage);
    return static_cast<int32_t>(slot * sp + logical);
  };

  size_t total = 0;
  for (int l : cfg_.kv_sources) {
    if (!cfg_.needs_kv_cache(l)) continue;
    total += static_cast<size_t>(pages_for_layer(l)) * (lat_pg_bytes + lat_s_bytes + ik_pg_bytes);
  }
  buf.resize(total);
  auto &q = fab_.compute(0);
  const Card &K = *cards_[0];
  size_t off = 0;
  for (int l : cfg_.kv_sources) {
    if (!cfg_.needs_kv_cache(l)) continue;
    const k::CsaKv &kv = K.kv[static_cast<size_t>(l)];
    const auto *tsrc = tiered ? prefix_->tier->tier().find_source(l) : nullptr;
    const int np = pages_for_layer(l);
    for (int p = 0; p < np; ++p) {
      const bool from_ram = tiered && prefix_->tier->copy_cold_lat_to_host(
                                          l, slot, p, buf.data() + off,
                                          lat_s_bytes > 0 ? (buf.data() + off + lat_pg_bytes) : nullptr);
      if (!from_ram) {
        const size_t pp = static_cast<size_t>(tsrc ? tsrc->table.lat_phys_at(slot, p) : phys_page(l, p));
        if (kv_fmt_ == k::CsaKvFmt::bf16) {
          q.memcpy(buf.data() + off, kv.lat + pp * k::csa_page_lat_elems(), lat_pg_bytes);
        } else {
          q.memcpy(buf.data() + off, kv.lat_q + pp * lat_pg_bytes, lat_pg_bytes);
          q.memcpy(buf.data() + off + lat_pg_bytes, kv.lat_s + pp * lat_s_elems, lat_s_bytes);
        }
      }
      off += lat_pg_bytes + lat_s_bytes;
      const size_t ik_pp = static_cast<size_t>(tsrc ? tsrc->table.ik_phys_at(slot, p) : phys_page(l, p));
      q.memcpy(buf.data() + off, kv.ik + ik_pp * k::csa_page_ik_elems(), ik_pg_bytes);
      off += ik_pg_bytes;
    }
  }
  q.wait_and_throw();
}

int64_t Model::kv_pool_tokens() const {
  if (!prefix_) return 0;
  const int64_t loc = prefix_->pool.pool_tokens();
  return pp_ && pp_->encoder.prefix_ ? std::min(loc, pp_->encoder.prefix_->pool.pool_tokens()) : loc;
}

int64_t Model::kv_free_tokens() const {
  if (!prefix_) return 0;
  const int64_t loc = prefix_->pool.free_tokens();
  return pp_ && pp_->encoder.prefix_ ? std::min(loc, pp_->encoder.prefix_->pool.free_tokens()) : loc;
}

bool Model::kv_reserve(int slot, int64_t tokens) {
  if (!prefix_) return true;
  auto tier_reserve = [&](Model &m) -> bool {
    if (!m.prefix_ || !m.prefix_->tier || !m.prefix_->tier->enabled()) return true;
    if (!m.prefix_->tier->tier().reserve_tokens(slot, tokens, m.prefix_->tier_plans)) return false;
    for (size_t sidx = 0; sidx < m.prefix_->tier_plans.size(); ++sidx) {
      m.prefix_->tier->execute_plan(sidx, m.prefix_->tier_plans[sidx], m.cards_);
    }
    return true;
  };
  if (pp_ && pp_->encoder.prefix_) {
    const int64_t prev_enc = pp_->encoder.prefix_->pool.held_tokens(slot);
    const int64_t prev_loc = prefix_->pool.held_tokens(slot);
    if (!pp_->encoder.prefix_->pool.reserve(slot, tokens)) return false;
    if (!prefix_->pool.reserve(slot, tokens)) {
      pp_->encoder.prefix_->pool.trim(slot, prev_enc);
      return false;
    }
    const bool enc_ok = tier_reserve(pp_->encoder);
    const bool loc_ok = enc_ok && tier_reserve(*this);
    if (!loc_ok) {
      if (enc_ok && pp_->encoder.prefix_->tier && pp_->encoder.prefix_->tier->enabled())
        pp_->encoder.prefix_->tier->tier().trim_tokens(slot, prev_enc);
      pp_->encoder.prefix_->pool.trim(slot, prev_enc);
      prefix_->pool.trim(slot, prev_loc);
      return false;
    }
    pp_->encoder.prefix_upload_pages();
    prefix_upload_pages();
    return true;
  }
  const int64_t prev = prefix_->pool.held_tokens(slot);
  if (!prefix_->pool.reserve(slot, tokens)) return false;
  if (!tier_reserve(*this)) {
    prefix_->pool.trim(slot, prev);
    return false;
  }
  prefix_upload_pages();
  return true;
}

void Model::kv_release(int slot) {
  if (!prefix_) return;
  if (pp_ && pp_->encoder.prefix_) {
    pp_->encoder.prefix_->pool.release(slot);
    if (pp_->encoder.prefix_->tier && pp_->encoder.prefix_->tier->enabled())
      pp_->encoder.prefix_->tier->tier().release_slot(slot);
    pp_->encoder.prefix_upload_pages();
  }
  prefix_->pool.release(slot);
  if (prefix_->tier && prefix_->tier->enabled()) prefix_->tier->tier().release_slot(slot);
  prefix_upload_pages();
}

void Model::kv_trim(int slot, int64_t tokens) {
  if (!prefix_) return;
  if (pp_ && pp_->encoder.prefix_) {
    pp_->encoder.prefix_->pool.trim(slot, tokens);
    if (pp_->encoder.prefix_->tier && pp_->encoder.prefix_->tier->enabled())
      pp_->encoder.prefix_->tier->tier().trim_tokens(slot, tokens);
    pp_->encoder.prefix_upload_pages();
  }
  prefix_->pool.trim(slot, tokens);
  if (prefix_->tier && prefix_->tier->enabled()) prefix_->tier->tier().trim_tokens(slot, tokens);
  prefix_upload_pages();
}

int64_t Model::kv_held_tokens(int slot) const {
  if (!prefix_) return 0;
  const int64_t loc = prefix_->pool.held_tokens(slot);
  return pp_ && pp_->encoder.prefix_ ? std::min(loc, pp_->encoder.prefix_->pool.held_tokens(slot)) : loc;
}

void Model::kv_check_held(int slot, int64_t pos0, int64_t tokens) const {
  if (!prefix_ || !prefix_->pool.shared()) return;
  if (const int64_t held = prefix_->pool.held_tokens(slot); pos0 + tokens > held)
    throw std::logic_error("deepseek41: slot " + std::to_string(slot) + " writes positions " + std::to_string(pos0) + " .. " +
                           std::to_string(pos0 + tokens - 1) + ", but has KV pages for " + std::to_string(held) + " only");
}

bool Model::kv_fork_shares() const { return prefix_ && prefix_->pool.shared(); }

int Model::snap_capacity() const { return prefix_ ? prefix_->snap_cap : 0; }

uint64_t Model::snap_host_bytes() const {
  if (!prefix_) return 0;
  return static_cast<uint64_t>(prefix_->state_bytes + (pp_ && pp_->encoder.prefix_ ? pp_->encoder.prefix_->state_bytes : 0));
}

// The compressed KV has its last writer at layer 20, which stores every row of a skipped call too. Layers 20..39 keep
// besides it only their window of the last 128 rows. Unknown window rows at positions < L reach 127 positions further
// per layer, so a prompt of L + span tokens reads none of them, for its last token, the drafter's rows or a later step.
int64_t Model::upper_span() const {
  int last = -1;
  for (int l : cfg_.kv_sources) last = std::max(last, l);
  for (int l : cfg_.engram.layers) last = std::max(last, l);
  return PromptSkipPlan::make(cfg_.layers, last, cfg_.window, 1, false, true, DSpark::feature_rows).span();
}

int64_t Model::snap_prompt_min(int id) const {
  if (!prefix_ || id < 0 || id >= static_cast<int>(prefix_->snaps.size())) return 0;
  const PrefixCache::SnapRec &rec = prefix_->snaps[static_cast<size_t>(id)];
  return rec.used && rec.lower ? rec.pos + upper_span() : 0;
}

int Model::snap_save(int slot) {
  if (!prefix_ || prefix_->snap_cap <= 0) return -1;
  if (slot < 0 || slot >= slots_) throw std::invalid_argument("deepseek41 prefix: invalid slot");
  // of the skipped calls only the prompt's last one leaves a (lower-only) snapshot
  if (prompt_skipped_[slot] && prompt_end_[slot] - pos_[slot] > group_rows_) return -2;
  const int id = prefix_->snap_slot();
  if (id < 0) return -1;
  int enc_id = -1;
  if (pp_) {
    enc_id = pp_->encoder.snap_save(slot);
    if (enc_id < 0) return enc_id;
  }
  PrefixCache::SnapRec &rec = prefix_->snaps[static_cast<size_t>(id)];
  rec.pos = pos_[slot];
  rec.enc_id = enc_id;
  rec.lower = !upper_ready(slot);
  if (keeps_tokens()) {
    const size_t n = std::min<size_t>(seq_[slot].size(), static_cast<size_t>(std::max<int64_t>(0, pos_[slot])));
    rec.seq.assign(seq_[slot].begin(), seq_[slot].begin() + static_cast<std::ptrdiff_t>(n));
  } else {
    rec.seq.clear();
  }
  prefix_copy_stage_state(slot, rec.fresh_state(), true);
  rec.used = true;
  return id;
}

void Model::snap_free(int id) {
  if (!prefix_ || id < 0 || id >= static_cast<int>(prefix_->snaps.size()) || !prefix_->snaps[static_cast<size_t>(id)].used)
    throw std::invalid_argument("deepseek41 prefix: invalid snapshot id");
  auto &rec = prefix_->snaps[static_cast<size_t>(id)];
  if (pp_ && rec.enc_id >= 0) pp_->encoder.snap_free(rec.enc_id);
  rec.used = false;
  rec.enc_id = -1;
}

void Model::snap_restore(int slot, int id) {
  if (!prefix_ || slot < 0 || slot >= slots_) throw std::invalid_argument("deepseek41 prefix: invalid slot");
  if (id < 0 || id >= static_cast<int>(prefix_->snaps.size()) || !prefix_->snaps[static_cast<size_t>(id)].used)
    throw std::invalid_argument("deepseek41 prefix: invalid snapshot id");
  PrefixCache::SnapRec &rec = prefix_->snaps[static_cast<size_t>(id)];
  std::future<void> enc_fut;
  if (pp_) {
    pp_->carry = {};
    pp_->preview = {};
    pp_->prefix.clear();
    enc_fut = std::async(std::launch::async, [this, slot, enc_id = rec.enc_id] { pp_->encoder.snap_restore(slot, enc_id); });
  }
  PrefixCache::restore_stage_state(fab_, cards_, cfg_, kv_fmt_, nc_, prefix_->state_bytes, slot, rec.state->data(), rec.state->size());
  if (enc_fut.valid()) enc_fut.get();
  pos_[slot] = rec.pos;
  prompt_end_[slot] = 0;
  prompt_skipped_[slot] = false;
  upper_from_[slot] = rec.lower ? rec.pos : 0;
  if (keeps_tokens()) seq_[slot] = rec.seq;
  if (slot == native_tree_slot_) native_tree_slot_ = -1;
  if (dspark_) dspark_->reset();
  if (head_->spark) head_->spark->reset(slot);
}

void Model::snap_fork(int dst, int src, int id) {
  if (!prefix_ || dst == src || dst < 0 || src < 0 || dst >= slots_ || src >= slots_)
    throw std::invalid_argument("deepseek41 prefix: fork requires two distinct slots");
  if (id < 0 || id >= static_cast<int>(prefix_->snaps.size()) || !prefix_->snaps[static_cast<size_t>(id)].used)
    throw std::invalid_argument("deepseek41 prefix: invalid snapshot id");
  PrefixCache::SnapRec &rec = prefix_->snaps[static_cast<size_t>(id)];
  std::future<void> enc_fut;
  if (pp_) {
    pp_->carry = {};
    pp_->preview = {};
    pp_->prefix.clear();
    enc_fut = std::async(std::launch::async, [this, dst, src, enc_id = rec.enc_id] { pp_->encoder.snap_fork(dst, src, enc_id); });
  }
  if (prefix_->pool.shared()) {
    if (!prefix_->pool.share(dst, src, rec.pos)) {
      if (enc_fut.valid()) enc_fut.get();
      throw std::logic_error("deepseek41 prefix: CoW page share failed");
    }
    if (prefix_->tier && prefix_->tier->enabled() && !prefix_->tier->tier().share_tokens(dst, src, rec.pos)) {
      if (enc_fut.valid()) enc_fut.get();
      throw std::logic_error("deepseek41 prefix: tiered CoW page share failed");
    }
    prefix_upload_pages();
  } else {
    // Tree mode preserves identity pages so copy_tree_state stays valid: copy compressed rows across all cards in parallel.
    for (int c = 0; c < nc_; ++c) {
      auto &q = fab_.compute(static_cast<size_t>(c));
      Card &K = *cards_[static_cast<size_t>(c)];
      for (int l : cfg_.kv_sources) {
        if (!cfg_.needs_kv_cache(l)) continue;
        const k::CsaKv &kv = K.kv[static_cast<size_t>(l)];
        const size_t n = static_cast<size_t>(rec.pos / cfg_.ratios[static_cast<size_t>(l)]);
        if (n == 0) continue;
        const size_t lat_b = k::csa_row_payload_bytes(kv_fmt_);
        const size_t lat_s = k::csa_row_scale_elems(kv_fmt_);
        const size_t ik_w = k::csa_page_ik_elems() / k::kCsaPage;
        if (kv_fmt_ == k::CsaKvFmt::bf16) {
          const size_t lat_w = k::csa_page_lat_elems() / k::kCsaPage;
          q.memcpy(kv.lat + static_cast<size_t>(dst) * static_cast<size_t>(kv.max_rows) * lat_w,
                   kv.lat + static_cast<size_t>(src) * static_cast<size_t>(kv.max_rows) * lat_w, n * lat_b);
        } else {
          q.memcpy(kv.lat_q + static_cast<size_t>(dst) * static_cast<size_t>(kv.max_rows) * lat_b,
                   kv.lat_q + static_cast<size_t>(src) * static_cast<size_t>(kv.max_rows) * lat_b, n * lat_b);
          q.memcpy(kv.lat_s + static_cast<size_t>(dst) * static_cast<size_t>(kv.max_rows) * lat_s,
                   kv.lat_s + static_cast<size_t>(src) * static_cast<size_t>(kv.max_rows) * lat_s, n * lat_s * 2);
        }
        q.memcpy(kv.ik + static_cast<size_t>(dst) * static_cast<size_t>(kv.max_rows) * ik_w,
                 kv.ik + static_cast<size_t>(src) * static_cast<size_t>(kv.max_rows) * ik_w, n * ik_w * 2);
      }
    }
  }
  PrefixCache::restore_stage_state(fab_, cards_, cfg_, kv_fmt_, nc_, prefix_->state_bytes, dst, rec.state->data(), rec.state->size());
  if (enc_fut.valid()) enc_fut.get();
  pos_[dst] = rec.pos;
  prompt_end_[dst] = 0;
  prompt_skipped_[dst] = false;
  upper_from_[dst] = rec.lower ? rec.pos : 0;
  if (keeps_tokens()) seq_[dst] = rec.seq;
  if (dst == native_tree_slot_) native_tree_slot_ = -1;
  if (dspark_) dspark_->reset();
  if (head_->spark) head_->spark->reset(dst);
}

bool Model::snap_live(int slot) const {
  if (!prefix_ || slot < 0 || slot >= slots_) return false;
  return pos_[slot] > 0 && upper_ready(slot);
}

void Model::resume_sequence(int slot) {
  if (slot < 0 || slot >= slots_) throw std::invalid_argument("deepseek41 prefix: invalid slot");
  if (pp_) {
    pp_->carry = {};
    pp_->preview = {};
    pp_->prefix.clear();
  }
  if (slot == native_tree_slot_) native_tree_slot_ = -1;
  if (dspark_) dspark_->reset();
  if (head_->spark) head_->spark->reset(slot);
}

int Model::ram_prefix_capacity() const { return prefix_ ? prefix_->ram.capacity() : 0; }

bool Model::ram_prefix_save(int slot, int64_t pos, std::span<const int32_t> tokens) {
  if (!prefix_ || prefix_->ram.capacity() <= 0 || slot < 0 || slot >= slots_ || pos <= 0 || pos % kPrefixAlign != 0)
    return false;
  if (static_cast<int64_t>(tokens.size()) != pos || pos > pos_[slot]) return false;
  PrefixCache::RamPayload pay;
  pay.pos = pos;
  pay.seq.assign(tokens.begin(), tokens.end());
  const bool at_pos = pos == pos_[slot] && upper_ready(slot);
  if (!at_pos) {
    // Slot decoded past `pos` (or its upper windows are not exact): compressed KV pages [0, pos / ratio) are still
    // intact in VRAM, while the recurrent window + open-block state at `pos` comes from the matching snapshot
    // captured at `pos`, a full one before a lower-only one.
    const PrefixCache::SnapRec *match = nullptr;
    for (const auto &rec : prefix_->snaps) {
      if (!rec.used || rec.pos != pos || (match && rec.lower)) continue;
      const std::vector<int32_t> *rseq = nullptr;
      if (pp_) {
        if (!pp_->encoder.prefix_ || rec.enc_id < 0 ||
            rec.enc_id >= static_cast<int>(pp_->encoder.prefix_->snaps.size()) ||
            !pp_->encoder.prefix_->snaps[static_cast<size_t>(rec.enc_id)].used)
          continue;
        rseq = &pp_->encoder.prefix_->snaps[static_cast<size_t>(rec.enc_id)].seq;
      } else {
        rseq = &rec.seq;
      }
      if (rseq->size() == tokens.size() && std::equal(rseq->begin(), rseq->end(), tokens.begin())) {
        match = &rec;
        if (!rec.lower) break;
      }
    }
    if (!match) return false;
    pay.local.state = *match->state;
    pay.lower = match->lower;
    if (pp_ && pp_->encoder.prefix_)
      pay.enc.state = *pp_->encoder.prefix_->snaps[static_cast<size_t>(match->enc_id)].state;
  }
  // Overlap Stage 0 (Socket 0) and Stage 1 (Socket 1) D2H copies concurrently on PP2.
  std::future<void> enc_fut;
  if (pp_ && pp_->encoder.prefix_) {
    enc_fut = std::async(std::launch::async, [this, slot, pos, at_pos, &pay] {
      if (at_pos) pp_->encoder.prefix_copy_stage_state(slot, pay.enc.state, true);
      pp_->encoder.prefix_copy_stage_kv_ram(slot, pos, pay.enc.kv, true);
    });
  }
  if (at_pos) prefix_copy_stage_state(slot, pay.local.state, true);
  prefix_copy_stage_kv_ram(slot, pos, pay.local.kv, true);
  if (enc_fut.valid()) enc_fut.get();
  const size_t bytes = pay.local.state.size() + pay.local.kv.size() + pay.enc.state.size() + pay.enc.kv.size() +
                       pay.seq.size() * sizeof(int32_t);
  const int64_t min_prompt = pay.lower ? pos + upper_span() : 0;
  return prefix_->ram.save(tokens, std::move(pay), bytes, min_prompt);
}

int Model::ram_prefix_find(std::span<const int32_t> tokens, int64_t min_tokens, int64_t &pos) const {
  if (!prefix_ || prefix_->ram.capacity() <= 0) return -1;
  return prefix_->ram.find(tokens, min_tokens, kPrefixAlign, pos);
}

void Model::ram_prefix_restore(int dst, int entry_id) {
  if (!prefix_ || dst < 0 || dst >= slots_) throw std::invalid_argument("deepseek41 prefix: invalid slot");
  const auto *entry = prefix_->ram.get(entry_id);
  if (!entry) throw std::invalid_argument("deepseek41 prefix: invalid RAM archive entry");
  const auto &pay = entry->payload;
  // Zero host-RAM copies: restore directly from const archived buffers and overlap PP2 stages concurrently.
  std::future<void> enc_fut;
  if (pp_ && pp_->encoder.prefix_) {
    pp_->carry = {};
    pp_->preview = {};
    pp_->prefix.clear();
    enc_fut = std::async(std::launch::async, [this, dst, &pay] {
      auto &enc = pp_->encoder;
      PrefixCache::restore_stage_kv_ram(enc.fab_, enc.cards_, enc.cfg_, enc.kv_fmt_, enc.nc_, enc.prefix_->pool,
                                        dst, pay.pos, pay.enc.kv.data(), pay.enc.kv.size(), enc.prefix_->tier.get());
      PrefixCache::restore_stage_state(enc.fab_, enc.cards_, enc.cfg_, enc.kv_fmt_, enc.nc_, enc.prefix_->state_bytes,
                                       dst, pay.enc.state.data(), pay.enc.state.size());
      enc.pos_[dst] = pay.pos;
      enc.prompt_end_[dst] = 0;
      enc.prompt_skipped_[dst] = false;
      enc.seq_[dst] = pay.seq;
    });
  }
  PrefixCache::restore_stage_kv_ram(fab_, cards_, cfg_, kv_fmt_, nc_, prefix_->pool,
                                    dst, pay.pos, pay.local.kv.data(), pay.local.kv.size(), prefix_->tier.get());
  PrefixCache::restore_stage_state(fab_, cards_, cfg_, kv_fmt_, nc_, prefix_->state_bytes,
                                   dst, pay.local.state.data(), pay.local.state.size());
  if (enc_fut.valid()) enc_fut.get();
  pos_[dst] = pay.pos;
  prompt_end_[dst] = 0;
  prompt_skipped_[dst] = false;
  upper_from_[dst] = pay.lower ? pay.pos : 0;
  if (keeps_tokens()) seq_[dst] = pay.seq;
  if (dst == native_tree_slot_) native_tree_slot_ = -1;
  if (dspark_) dspark_->reset();
  if (head_->spark) head_->spark->reset(dst);
}

// ---- the KV store (core::StepModel::store_*) ----
// Every card of a stage holds the same bytes, so a file has one part per stage: read from the stage's first card,
// written to all of them. Stage 0 here is this model (the last stage), 1 is the encoder of PP2.

namespace {
struct StoreMeta {
  int64_t pos, lower, enc_lower;
};
}  // namespace

Model &Model::store_stage(int stage) { return stage == 0 ? *this : pp_->encoder; }

int Model::store_stages() const { return pp_ ? 2 : 1; }

bool Model::store_ready() {
  for (int i = 0; i < store_stages(); ++i) {
    Model &m = store_stage(i);
    if (!m.prefix_ || !m.prefix_->pool.shared()) return false;
    if (m.prefix_->tier && m.prefix_->tier->enabled()) return false;  // its pages move between VRAM and RAM while a copy runs
    if (!m.prefix_->side) m.prefix_->side = std::make_unique<SideCopy>(m.fab_);
  }
  return true;
}

std::vector<Model::StoreBuf> Model::store_bufs(int card) const {
  std::vector<StoreBuf> v;
  for (int l : cfg_.kv_sources) {
    if (!cfg_.needs_kv_cache(l)) continue;
    const k::CsaKv &kv = cards_[static_cast<size_t>(card)]->kv[static_cast<size_t>(l)];
    const int ratio = cfg_.ratios[static_cast<size_t>(l)] > 1 ? 2 : 1;
    if (kv_fmt_ == k::CsaKvFmt::bf16) {
      v.push_back({kv.lat, k::csa_page_lat_bytes(kv_fmt_), ratio});
    } else {
      v.push_back({kv.lat_q, k::csa_page_lat_bytes(kv_fmt_), ratio});
      v.push_back({kv.lat_s, k::csa_page_scale_elems(kv_fmt_) * 2, ratio});
    }
    v.push_back({kv.ik, k::csa_page_ik_elems() * 2, ratio});
  }
  return v;
}

std::string Model::store_layout() {
  std::string s = "deepseek41 stages " + std::to_string(store_stages());
  for (int i = 0; i < store_stages(); ++i) {
    const Model &m = store_stage(i);
    s += "\nstage layers " + std::to_string(m.cfg_.first_layer) + ".." + std::to_string(m.cfg_.layer_end()) +
         (m.cfg_.owned_layers() < m.cfg_.layer_end() - m.cfg_.first_layer
              ? " less " + std::to_string(m.cfg_.gap_first) + ".." + std::to_string(m.cfg_.gap_end)
              : "") + " cards " + std::to_string(m.nc_) +
         " ring rows " + std::to_string(m.cards_[0]->win[static_cast<size_t>(m.cfg_.first_layer)].ring_rows) + " pages";
    for (const StoreBuf &b : m.store_bufs(0)) s += " " + std::to_string(b.page_bytes) + "/" + std::to_string(b.ratio);
  }
  return s;
}

size_t Model::store_page_bytes(int stage) {
  size_t n = 0;
  for (const StoreBuf &b : store_stage(stage).store_bufs(0)) n += b.page_bytes / static_cast<size_t>(b.ratio);
  return n;
}

size_t Model::store_state_bytes(int stage) { return store_stage(stage).prefix_->state_bytes; }

// The runs of the stage's first card, then the same runs of its other cards. A ratio-2 page holds 128 tokens, so page0
// and n are even (snapshots lie at multiples of kPrefixAlign).
std::vector<model::KvRun> Model::store_runs(int stage, int slot, int page0, int n) {
  if (page0 % 2 || n % 2) throw std::logic_error("deepseek41 prefix: the KV store asks for half a page");
  Model &m = store_stage(stage);
  std::vector<model::KvRun> v;
  for (int c = 0; c < m.nc_; ++c)
    for (const StoreBuf &b : m.store_bufs(c))
      model::add_page_runs(v, b.base, b.page_bytes, b.ratio > 1 ? m.prefix_->pool.r2() : m.prefix_->pool.r1(), slot, page0 / b.ratio, n / b.ratio);
  return v;
}

std::function<void()> Model::store_fence() {
  std::vector<std::function<void()>> waits;
  for (int i = 0; i < store_stages(); ++i) waits.push_back(store_stage(i).prefix_->side->fence());
  return [waits = std::move(waits)] {
    for (const auto &w : waits) w();
  };
}

void Model::store_read(int stage, const std::vector<model::KvRun> &from, char *to) {
  Model &m = store_stage(stage);
  m.prefix_->side->read(0, {from.begin(), from.begin() + static_cast<std::ptrdiff_t>(from.size() / static_cast<size_t>(m.nc_))}, to);
}

void Model::store_write(int stage, const std::vector<model::KvRun> &to, const char *from) {
  Model &m = store_stage(stage);
  const auto per_card = static_cast<std::ptrdiff_t>(to.size() / static_cast<size_t>(m.nc_));
  for (int c = 0; c < m.nc_; ++c) m.prefix_->side->write(c, {to.begin() + c * per_card, to.begin() + (c + 1) * per_card}, from);
}

void Model::store_close() {
  for (int i = 0; i < store_stages(); ++i)
    if (const auto &p = store_stage(i).prefix_; p && p->side) p->side->close();
}

size_t Model::snap_meta_bytes() { return sizeof(StoreMeta); }

model::SnapBytes Model::snap_bytes_of(int id) {
  const PrefixCache::SnapRec &r = prefix_->snaps.at(static_cast<size_t>(id));
  auto hold = std::make_shared<std::vector<std::shared_ptr<std::vector<uint8_t>>>>(1, r.state);
  StoreMeta m{r.pos, r.lower, 0};
  if (pp_) {
    const PrefixCache::SnapRec &e = pp_->encoder.prefix_->snaps.at(static_cast<size_t>(r.enc_id));
    hold->push_back(e.state);
    m.enc_lower = e.lower;
  }
  model::SnapBytes b{.id = id, .meta = {reinterpret_cast<const char *>(&m), sizeof m}, .host = {}, .wait = [] {}, .hold = hold};
  for (const auto &s : *hold) b.host.push_back(reinterpret_cast<char *>(s->data()));
  return b;
}

model::SnapBytes Model::snap_new() {
  const int id = prefix_->snap_slot(), enc_id = pp_ ? pp_->encoder.prefix_->snap_slot() : -1;
  if (id < 0 || (pp_ && enc_id < 0)) return {};
  auto take = [](PrefixCache &p, int i) {
    PrefixCache::SnapRec &r = p.snaps[static_cast<size_t>(i)];
    r.fresh_state().resize(p.state_bytes);
    r.used = true;
    r.pos = -1;
    r.seq.clear();  // note_restored: the store keeps no tokens
    return &r;
  };
  take(*prefix_, id)->enc_id = enc_id;
  if (pp_) take(*pp_->encoder.prefix_, enc_id);
  return snap_bytes_of(id);
}

void Model::snap_set_meta(int id, const std::string &meta) {
  StoreMeta m;
  if (meta.size() != sizeof m) throw std::logic_error("deepseek41 prefix: a stored snapshot of another layout");
  std::memcpy(&m, meta.data(), sizeof m);
  PrefixCache::SnapRec &r = prefix_->snaps.at(static_cast<size_t>(id));
  r.pos = m.pos;
  r.lower = m.lower != 0;
  if (!pp_) return;
  PrefixCache::SnapRec &e = pp_->encoder.prefix_->snaps.at(static_cast<size_t>(r.enc_id));
  e.pos = m.pos;
  e.lower = m.enc_lower != 0;
}

void Model::note_restored(int slot, const int32_t *tokens, int64_t n) {
  if (pp_) pp_->encoder.note_restored(slot, tokens, n);
  Model &m = *this;
  if (!m.prefix_ || !keeps_tokens()) return;
  for (PrefixCache::SnapRec &r : m.prefix_->snaps) {
    if (!r.used || r.pos != n || !r.seq.empty()) continue;
    r.seq.assign(tokens, tokens + n);
    m.seq_[slot] = r.seq;
  }
}

}  // namespace xenithium::arch::deepseek41
