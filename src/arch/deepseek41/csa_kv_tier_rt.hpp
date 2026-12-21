// Xenithium · DeepSeek-V4.1-Flash CSA Sparse KV Tiering device/copy-engine runtime (header-only).
//
// Executes CsaTierPlan transfers produced by CsaKvTierTable (include/xenithium/arch/deepseek41/csa_kv_tier.hpp):
//   - Pinned NUMA-local DDR4 shadow buffers via Fabric::alloc_host(rep_card, bytes):
//       * PP2 x TP4 (4 cards/stage): 1 NUMA-local shadow replica per stage (Node 0 for Stage 0, Node 1 for Stage 1).
//       * TP8 (8 cards): 2 NUMA-local shadow replicas (Node 0 for cards 0..3, Node 1 for cards 4..7), zero UPI/xGMI hops.
//   - Dedicated asynchronous Level-Zero copy-engine queues per card (l0::query_queue_families(dev).copy) imported into
//     each card's own Fabric::card_context(c) so compute/copy barriers execute GPU-side with zero host blocking and
//     zero cross-context SYCL event violations.
//   - Exact eviction-before-promotion ordering + cross-card DDR4 visibility fence guarantees zero WAR/WAW/RAW races
//     and 0-ULP bit-exact CSA attention with zero edits to csa_index.* or csa.*.
//
// Optional 2-point merge hook in src/arch/deepseek41/model.cpp to activate VRAM slab reduction end-to-end:
//   1) At Model::Model KV allocation (lines 423-441): size kv.lat/lat_q/lat_s to budget.vram_lat_pages_{r2,r1} and
//      kv.ik to budget.total_ik_pages_{r2,r1} when csa_kv_tier_plan_budget(cfg).tiering is true.
//   2) In Model::Card::submit_attention (lines 1329-1331): between csa_index(...) and csa_decode(...), call
//      tier->promote_layer_from_device_sel(role.kv_src, role.topk_src, rows, seg_host, seg_rows, cards_) and pass
//      tier->kv_for_decode(c, role.kv_src) into csa_decode(...), then call tier->unpin_layer_step(role.kv_src).
#pragma once

#include "model_internal.hpp"
#include "xenithium/arch/deepseek41/csa_kv_tier.hpp"
#include "xenithium/kernels/rows.hpp"
#include "xenithium/rt/l0.hpp"

#include <sycl/ext/oneapi/backend/level_zero.hpp>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <vector>

namespace xenithium::arch::deepseek41 {

inline constexpr CsaTierKvFmt csa_tier_fmt_from_kernel(kernels::CsaKvFmt fmt) {
  return fmt == kernels::CsaKvFmt::fp4 ? CsaTierKvFmt::fp4
       : fmt == kernels::CsaKvFmt::fp8 ? CsaTierKvFmt::fp8
                                       : CsaTierKvFmt::bf16;
}

class CsaKvTierRuntime {
 public:
  static constexpr int kMaxNumaReplicas = 2;

  struct SourceBuffers {
    int layer = -1;
    int ratio = 1;
    size_t table_elems = 0;
    bool tiered = false;

    // Pinned NUMA-local DDR4 shadow storage: [replica] (replica 0 = Socket 0, replica 1 = Socket 1 on TP8).
    std::array<uint8_t *, kMaxNumaReplicas> ram_lat{};
    std::array<uint16_t *, kMaxNumaReplicas> ram_scale{};

    // Split device page tables per card + pinned host mirrors for async H2D updates.
    std::array<int32_t *, kMaxCards> ik_pages_dev{};
    std::array<int32_t *, kMaxCards> lat_pages_dev{};
    int32_t *ik_pages_pin = nullptr;
    int32_t *lat_pages_pin = nullptr;
  };

  CsaKvTierRuntime(Fabric &fab, const Config &cfg, kernels::CsaKvFmt kv_fmt, int nc, int slots, int64_t cap,
                   const std::vector<std::unique_ptr<Model::Card>> &cards, const CsaKvTierConfig &tier_cfg)
      : fab_(fab), cfg_(cfg), kv_fmt_(kv_fmt), tier_fmt_(csa_tier_fmt_from_kernel(kv_fmt)), nc_(nc),
        numa_replicas_(csa_tier_numa_replicas(nc)) {
    std::vector<int> owned_kv;
    for (int l : cfg_.kv_sources) {
      if (cfg_.needs_kv_cache(l)) owned_kv.push_back(l);
    }
    if (owned_kv.empty()) return;

    CsaKvTierConfig eff = tier_cfg;
    eff.slots = slots;
    eff.context = cap;
    eff.cards = nc;
    eff.fmt = tier_fmt_;
    eff.r2_sources = 0;
    eff.r1_sources = 0;
    for (int l : owned_kv) {
      if (cfg_.ratios[static_cast<size_t>(l)] > 1) ++eff.r2_sources;
      else ++eff.r1_sources;
    }

    tier_ = Ds41CsaKvTier(owned_kv, cfg_.ratios, eff);
    lat_payload_bytes_ = csa_tier_lat_payload_bytes(tier_fmt_);
    lat_scale_bytes_ = csa_tier_lat_scale_bytes(tier_fmt_);
    ik_page_bytes_ = csa_tier_ik_page_bytes();

    // Create one dedicated async Level-Zero copy-engine queue per card in fab_.card_context(c).
    for (int c = 0; c < nc_; ++c) {
      const auto fam = l0::query_queue_families(fab_.ze_device(static_cast<size_t>(c)));
      if (!fab_.profiling() && fam.copy >= 0 && fam.copy != fam.compute) {
        ze_command_queue_desc_t desc{};
        desc.stype = ZE_STRUCTURE_TYPE_COMMAND_QUEUE_DESC;
        desc.ordinal = static_cast<uint32_t>(fam.copy);
        desc.flags = ZE_COMMAND_QUEUE_FLAG_IN_ORDER;
        desc.mode = ZE_COMMAND_QUEUE_MODE_ASYNCHRONOUS;
        ze_command_list_handle_t list{};
        l0::check(zeCommandListCreateImmediate(fab_.ze_context(), fab_.ze_device(static_cast<size_t>(c)), &desc, &list),
                  "CSA KV tier async copy engine");
        copy_q_[static_cast<size_t>(c)] = std::make_unique<sycl::queue>(
            sycl::make_queue<sycl::backend::ext_oneapi_level_zero>(
                {list, fab_.device(static_cast<size_t>(c)), sycl::ext::oneapi::level_zero::ownership::transfer,
                 Fabric::queue_props(false)},
                fab_.card_context(static_cast<size_t>(c))));
      } else {
        copy_q_[static_cast<size_t>(c)] = std::make_unique<sycl::queue>(
            fab_.card_context(static_cast<size_t>(c)), fab_.device(static_cast<size_t>(c)), Fabric::queue_props(fab_.profiling()));
      }
    }

    bufs_.resize(tier_.num_sources());
    for (size_t sidx = 0; sidx < tier_.num_sources(); ++sidx) {
      auto &src = tier_.source_at(sidx);
      SourceBuffers &sb = bufs_[sidx];
      sb.layer = src.layer;
      sb.ratio = src.ratio;
      sb.table_elems = src.table.ik_table().size();
      sb.tiered = src.table.tiering_enabled();
      if (!sb.tiered) continue;

      const size_t n_ram = static_cast<size_t>(src.table.ram_shadow_pages());
      for (int rep = 0; rep < numa_replicas_; ++rep) {
        const size_t rep_card = rep == 0 ? 0u : 4u;
        sb.ram_lat[static_cast<size_t>(rep)] =
            static_cast<uint8_t *>(fab_.alloc_host(rep_card, std::max<size_t>(n_ram * lat_payload_bytes_, 64)));
        if (lat_scale_bytes_ > 0) {
          sb.ram_scale[static_cast<size_t>(rep)] =
              static_cast<uint16_t *>(fab_.alloc_host(rep_card, std::max<size_t>(n_ram * lat_scale_bytes_, 64)));
        }
      }

      const size_t tbl_bytes = std::max<size_t>(sb.table_elems * sizeof(int32_t), 64);
      sb.ik_pages_pin = static_cast<int32_t *>(fab_.alloc_host(0, tbl_bytes));
      sb.lat_pages_pin = static_cast<int32_t *>(fab_.alloc_host(0, tbl_bytes));
      if (sb.table_elems > 0) {
        std::memcpy(sb.ik_pages_pin, src.table.ik_table().data(), sb.table_elems * sizeof(int32_t));
        std::memcpy(sb.lat_pages_pin, src.table.lat_table().data(), sb.table_elems * sizeof(int32_t));
      }
      for (int c = 0; c < nc_; ++c) {
        sb.ik_pages_dev[static_cast<size_t>(c)] = static_cast<int32_t *>(fab_.alloc(static_cast<size_t>(c), tbl_bytes));
        sb.lat_pages_dev[static_cast<size_t>(c)] = static_cast<int32_t *>(fab_.alloc(static_cast<size_t>(c), tbl_bytes));
        if (sb.table_elems > 0) {
          auto &cq = *copy_q_[static_cast<size_t>(c)];
          cq.memcpy(sb.ik_pages_dev[static_cast<size_t>(c)], sb.ik_pages_pin, sb.table_elems * sizeof(int32_t));
          cq.memcpy(sb.lat_pages_dev[static_cast<size_t>(c)], sb.lat_pages_pin, sb.table_elems * sizeof(int32_t));
        }
      }
      src.table.clear_ik_dirty();
      src.table.clear_lat_dirty();
    }

    if (tier_.tiering_enabled()) {
      static_assert(kernels::kCsaMaxRows * kCsaTierTopK >= kCsaTierCandBlocks,
                    "sel_ids_pin_ must accommodate both top-k row selections and candidate blocks");
      // Pinned host staging for compact CSA selection readback (<= 64 rows x 512 int32 = 128 KiB).
      sel_n_pin_ = static_cast<int32_t *>(fab_.alloc_host(size_t{0}, static_cast<size_t>(kernels::kCsaMaxRows) * sizeof(int32_t)));
      sel_ids_pin_ = static_cast<int32_t *>(
          fab_.alloc_host(size_t{0}, static_cast<size_t>(kernels::kCsaMaxRows) * static_cast<size_t>(kCsaTierTopK) * sizeof(int32_t)));
      for (int c = 0; c < nc_; ++c) copy_q_[static_cast<size_t>(c)]->wait_and_throw();
      // Point each card's CsaKv::pages to ik_pages_dev when the model allocated a tiered KV slab.
      (void)cards;
    }
  }

  CsaKvTierRuntime(const CsaKvTierRuntime &) = delete;
  CsaKvTierRuntime &operator=(const CsaKvTierRuntime &) = delete;

  ~CsaKvTierRuntime() {
    drain_nothrow();
    if (sel_n_pin_) fab_.release(sel_n_pin_);
    if (sel_ids_pin_) fab_.release(sel_ids_pin_);
    for (auto &sb : bufs_) {
      for (int rep = 0; rep < numa_replicas_; ++rep) {
        if (sb.ram_lat[static_cast<size_t>(rep)]) fab_.release(sb.ram_lat[static_cast<size_t>(rep)]);
        if (sb.ram_scale[static_cast<size_t>(rep)]) fab_.release(sb.ram_scale[static_cast<size_t>(rep)]);
      }
      if (sb.ik_pages_pin) fab_.release(sb.ik_pages_pin);
      if (sb.lat_pages_pin) fab_.release(sb.lat_pages_pin);
      for (int c = 0; c < nc_; ++c) {
        if (sb.ik_pages_dev[static_cast<size_t>(c)]) fab_.release(sb.ik_pages_dev[static_cast<size_t>(c)]);
        if (sb.lat_pages_dev[static_cast<size_t>(c)]) fab_.release(sb.lat_pages_dev[static_cast<size_t>(c)]);
      }
    }
  }

  bool enabled() const { return tier_.tiering_enabled(); }
  bool has_cold_pages() const { return tier_.has_cold_pages(); }
  const CsaKvTierBudget &budget() const { return tier_.budget(); }
  Ds41CsaKvTier &tier() { return tier_; }
  const Ds41CsaKvTier &tier() const { return tier_; }

  // Bind split device page tables onto cards_[c]->kv[l] when the model was constructed with tiered VRAM slabs.
  void attach_index_page_tables(const std::vector<std::unique_ptr<Model::Card>> &cards) {
    if (!enabled()) return;
    for (size_t sidx = 0; sidx < bufs_.size(); ++sidx) {
      const SourceBuffers &sb = bufs_[sidx];
      if (!sb.tiered) continue;
      for (int c = 0; c < nc_; ++c) {
        cards[static_cast<size_t>(c)]->kv[static_cast<size_t>(sb.layer)].pages = sb.ik_pages_dev[static_cast<size_t>(c)];
      }
    }
  }

  // Build a CsaKv descriptor with .pages pointing to lat_pages_dev for unmodified csa_decode.
  kernels::CsaKv kv_for_decode(int c, int kv_src_layer, const kernels::CsaKv &base_kv) const {
    kernels::CsaKv out = base_kv;
    const int sidx = find_source_idx(kv_src_layer);
    if (sidx >= 0 && bufs_[static_cast<size_t>(sidx)].tiered) {
      out.pages = bufs_[static_cast<size_t>(sidx)].lat_pages_dev[static_cast<size_t>(c)];
    }
    return out;
  }

  void drain() {
    for (int c = 0; c < nc_; ++c) {
      if (copy_q_[static_cast<size_t>(c)]) copy_q_[static_cast<size_t>(c)]->wait_and_throw();
    }
    for (int rep = 0; rep < kMaxNumaReplicas; ++rep) d2h_pending_[static_cast<size_t>(rep)] = false;
    tbl_pending_ = false;
  }

  void drain_nothrow() noexcept {
    for (int c = 0; c < nc_; ++c) {
      if (copy_q_[static_cast<size_t>(c)]) {
        try { copy_q_[static_cast<size_t>(c)]->wait(); } catch (...) {}
      }
    }
    for (int rep = 0; rep < kMaxNumaReplicas; ++rep) d2h_pending_[static_cast<size_t>(rep)] = false;
    tbl_pending_ = false;
  }

  // Execute a CsaTierPlan asynchronously on dedicated Level-Zero copy engines with strict race-free barriers:
  //   1) Compute -> Copy GPU-side barrier per card
  //   2) Evicts (NUMA-local D2H lat + per-card D2D 16 KiB ik relocation)
  //   3) Cross-card DDR4 visibility fence when any Promote/Cow reads a pending D2H replica
  //   4) Promotes (per-card NUMA-local H2D lat + optional D2D ik restore) and CoW copies
  //   5) Async pinned page-table dirty-span uploads (ik_table + lat_table)
  //   6) Copy -> Compute GPU-side barrier per card (zero host wait before csa_decode!)
  void execute_plan(size_t sidx, const CsaTierPlan &plan, const std::vector<std::unique_ptr<Model::Card>> &cards) {
    if (sidx >= bufs_.size() || !bufs_[sidx].tiered) return;
    auto &src = tier_.source_at(sidx);
    SourceBuffers &sb = bufs_[sidx];
    const bool has_tbl_dirty = src.table.ik_dirty() || src.table.lat_dirty();
    if (plan.empty() && !has_tbl_dirty) return;

    const size_t layer = static_cast<size_t>(sb.layer);

    // 1. Order copy engines strictly after prior compute work on each card (GPU-side barrier in card_context(c)),
    //    even for metadata-only page-table uploads so in-flight attention reads never observe half-updated tables.
    for (int c = 0; c < nc_; ++c) {
      const sycl::event cmp_ev = fab_.compute(static_cast<size_t>(c)).ext_oneapi_submit_barrier();
      copy_q_[static_cast<size_t>(c)]->ext_oneapi_submit_barrier({cmp_ev});
    }

    // 2. Evictions first (in-order copy queue ensures evicted frames drain before any promotion reuses them).
    for (const auto &ev : plan.evicts) {
      if (ev.copy_lat_d2h) {
        for (int rep = 0; rep < numa_replicas_; ++rep) {
          const int rep_card = rep == 0 ? 0 : 4;
          auto &cq = *copy_q_[static_cast<size_t>(rep_card)];
          const kernels::CsaKv &kv = cards[static_cast<size_t>(rep_card)]->kv[layer];
          sycl::event last = submit_d2h_lat(cq, kv, ev.src_lat_phys, sb, rep, ev.dst_ram_slot);
          d2h_ev_[static_cast<size_t>(rep)] = last;
          d2h_pending_[static_cast<size_t>(rep)] = true;
        }
      }
      if (ev.copy_ik_d2d) {
        for (int c = 0; c < nc_; ++c) {
          auto &cq = *copy_q_[static_cast<size_t>(c)];
          const kernels::CsaKv &kv = cards[static_cast<size_t>(c)]->kv[layer];
          cq.memcpy(kv.ik + static_cast<size_t>(ev.dst_ik_phys) * kernels::csa_page_ik_elems(),
                    kv.ik + static_cast<size_t>(ev.src_ik_phys) * kernels::csa_page_ik_elems(), ik_page_bytes_);
        }
      }
    }

    // 3. Cross-card DDR4 visibility fence: if any H2D promotion or cold CoW read runs on a replica with an
    //    in-flight D2H from rep_card, wait on rep_card's D2H event (avoids cross-card_context SYCL event error).
    bool need_h2d = false;
    for (const auto &pr : plan.promotes)
      if (pr.copy_lat_h2d) need_h2d = true;
    for (const auto &cw : plan.cow_copies)
      if (cw.src_lat_phys < 0) need_h2d = true;
    if (need_h2d) {
      for (int rep = 0; rep < numa_replicas_; ++rep) {
        if (d2h_pending_[static_cast<size_t>(rep)]) {
          d2h_ev_[static_cast<size_t>(rep)].wait_and_throw();
          d2h_pending_[static_cast<size_t>(rep)] = false;
        }
      }
    }

    // 4. Promotions and CoW copies in parallel across all cards from their NUMA-local pinned DDR4 shadows.
    for (const auto &pr : plan.promotes) {
      for (int c = 0; c < nc_; ++c) {
        auto &cq = *copy_q_[static_cast<size_t>(c)];
        const kernels::CsaKv &kv = cards[static_cast<size_t>(c)]->kv[layer];
        const int rep = csa_tier_card_numa_replica(c, nc_);
        if (pr.copy_lat_h2d) submit_h2d_lat(cq, kv, pr.dst_lat_phys, sb, rep, pr.src_ram_slot);
        if (pr.restore_ik_d2d) {
          cq.memcpy(kv.ik + static_cast<size_t>(pr.dst_lat_phys) * kernels::csa_page_ik_elems(),
                    kv.ik + static_cast<size_t>(pr.src_ik_phys) * kernels::csa_page_ik_elems(), ik_page_bytes_);
        }
      }
    }
    for (const auto &cw : plan.cow_copies) {
      for (int c = 0; c < nc_; ++c) {
        auto &cq = *copy_q_[static_cast<size_t>(c)];
        const kernels::CsaKv &kv = cards[static_cast<size_t>(c)]->kv[layer];
        const int rep = csa_tier_card_numa_replica(c, nc_);
        if (cw.src_lat_phys >= 0) {
          submit_d2d_lat(cq, kv, cw.dst_lat_phys, cw.src_lat_phys);
        } else {
          submit_h2d_lat(cq, kv, cw.dst_lat_phys, sb, rep, cw.src_ram_slot);
        }
        cq.memcpy(kv.ik + static_cast<size_t>(cw.dst_ik_phys) * kernels::csa_page_ik_elems(),
                  kv.ik + static_cast<size_t>(cw.src_ik_phys) * kernels::csa_page_ik_elems(), ik_page_bytes_);
      }
    }

    // 5. Async pinned dirty-span page-table upload (ik_table and lat_table).
    upload_dirty_tables(sidx);

    // 6. Order each card's compute queue after its copy engine (GPU-side semaphore, zero host stall).
    for (int c = 0; c < nc_; ++c) {
      const sycl::event copy_done = copy_q_[static_cast<size_t>(c)]->ext_oneapi_submit_barrier();
      fab_.compute(static_cast<size_t>(c)).ext_oneapi_submit_barrier({copy_done});
    }
  }

  // Mid-step demand promotion between csa_index and csa_decode (ready for the 2-line model.cpp hook).
  // Fast-path O(1) return when !has_cold_pages(). Returns false if the batch exceeds vram_lat_pages so caller can split.
  bool promote_layer_from_device_sel(int kv_src_layer, int topk_src_layer, int rows, const int32_t *seg_host, int seg_rows,
                                     const std::vector<std::unique_ptr<Model::Card>> &cards,
                                     const kernels::CsaSel *sel0_override = nullptr) {
    const int sidx = find_source_idx(kv_src_layer);
    if (sidx < 0 || !bufs_[static_cast<size_t>(sidx)].tiered) return true;
    auto &src = tier_.source_at(static_cast<size_t>(sidx));
    if (!src.table.has_cold_pages() || rows <= 0) return true;

    const kernels::CsaSel &sel0 = sel0_override ? *sel0_override : cards[0]->sel[static_cast<size_t>(topk_src_layer)];
    if (!sel0.ids || !sel0.n) return true;

    // Read compact CSA-selected IDs from Card 0 into pinned host staging after csa_index finishes on Card 0.
    auto &q0 = fab_.compute(0);
    const size_t n_rows = static_cast<size_t>(std::min(rows, kernels::kCsaMaxRows));
    q0.memcpy(sel_n_pin_, sel0.n, n_rows * sizeof(int32_t));
    q0.memcpy(sel_ids_pin_, sel0.ids, n_rows * static_cast<size_t>(kCsaTierTopK) * sizeof(int32_t));
    q0.wait_and_throw();

    std::vector<CsaTierSlotSelection> reqs;
    reqs.reserve(n_rows);
    for (size_t r = 0; r < n_rows; ++r) {
      const int slot = seg_host ? kernels::seg_row(seg_host, kernels::kSegRec, seg_rows, static_cast<int>(r)).slot : 0;
      if (slot < 0) continue;  // masked tail row
      const int cnt = std::clamp(sel_n_pin_[r], 0, kCsaTierTopK);
      if (cnt > 0) reqs.push_back(CsaTierSlotSelection{slot, sel_ids_pin_ + r * static_cast<size_t>(kCsaTierTopK), cnt});
    }

    plan_scratch_.clear();
    if (!src.table.plan_promote_selected(reqs, plan_scratch_)) return false;
    execute_plan(static_cast<size_t>(sidx), plan_scratch_, cards);
    return true;
  }

  // Optional non-blocking prefetch of Layer-20 candidate blocks (cand_block = 8 rows -> 8 blocks/page)
  // across Layers 20..23 so Layers 24/28/32/36 hit VRAM with zero copy-engine stall.
  int prefetch_cand_from_device(int kv_src_layer, int cand_src_layer, int slot, int max_prefetch_pages,
                                const std::vector<std::unique_ptr<Model::Card>> &cards) {
    const int sidx = find_source_idx(kv_src_layer);
    if (sidx < 0 || !bufs_[static_cast<size_t>(sidx)].tiered || max_prefetch_pages <= 0) return 0;
    auto &src = tier_.source_at(static_cast<size_t>(sidx));
    if (!src.table.has_cold_pages()) return 0;
    const kernels::CsaSel &sel0 = cards[0]->sel[static_cast<size_t>(cand_src_layer)];
    if (!sel0.blocks || !sel0.nblocks) return 0;

    auto &q0 = fab_.compute(0);
    q0.memcpy(sel_n_pin_, sel0.nblocks, sizeof(int32_t));
    q0.memcpy(sel_ids_pin_, sel0.blocks, static_cast<size_t>(kCsaTierCandBlocks) * sizeof(int32_t));
    q0.wait_and_throw();
    const int nb = std::clamp(sel_n_pin_[0], 0, kCsaTierCandBlocks);
    if (nb <= 0) return 0;
    plan_scratch_.clear();
    const int promoted = src.table.plan_prefetch_candidates(slot, sel_ids_pin_, nb, max_prefetch_pages, plan_scratch_);
    if (promoted > 0) execute_plan(static_cast<size_t>(sidx), plan_scratch_, cards);
    return promoted;
  }

  void unpin_layer_step(int kv_src_layer) {
    const int sidx = find_source_idx(kv_src_layer);
    if (sidx >= 0) tier_.source_at(static_cast<size_t>(sidx)).table.unpin_step();
  }

  // Zero-PCIe host read of a cold page's lat bytes directly from pinned NUMA DDR4 shadow (for ram_prefix_save).
  // Returns true if the page was served from DDR4 shadow; false if it is HotDirty in VRAM (caller reads VRAM).
  bool copy_cold_lat_to_host(int kv_src_layer, int slot, int logical_page, uint8_t *dst_lat, uint8_t *dst_scale) {
    const int sidx = find_source_idx(kv_src_layer);
    if (sidx < 0 || !bufs_[static_cast<size_t>(sidx)].tiered) return false;
    const auto &tbl = tier_.source_at(static_cast<size_t>(sidx)).table;
    const CsaPageTierState st = tbl.page_state_at(slot, logical_page);
    if (st != CsaPageTierState::Cold && st != CsaPageTierState::HotClean) return false;
    const int32_t rslot = tbl.ram_slot_at(slot, logical_page);
    if (rslot < 0) return false;
    if (d2h_pending_[0]) {
      d2h_ev_[0].wait_and_throw();
      d2h_pending_[0] = false;
    }
    const SourceBuffers &sb = bufs_[static_cast<size_t>(sidx)];
    std::memcpy(dst_lat, sb.ram_lat[0] + static_cast<size_t>(rslot) * lat_payload_bytes_, lat_payload_bytes_);
    if (lat_scale_bytes_ > 0 && dst_scale) {
      std::memcpy(dst_scale,
                  reinterpret_cast<const uint8_t *>(sb.ram_scale[0]) + static_cast<size_t>(rslot) * lat_scale_bytes_,
                  lat_scale_bytes_);
    }
    return true;
  }

  // Zero-PCIe host restore of a cold page's lat bytes directly into all NUMA DDR4 shadow replicas (for ram_prefix_restore).
  // Returns true if the page is currently Cold and was restored directly into DDR4; false if Hot (caller broadcasts H2D).
  bool copy_host_lat_to_cold(int kv_src_layer, int slot, int logical_page, const uint8_t *src_lat, const uint8_t *src_scale) {
    const int sidx = find_source_idx(kv_src_layer);
    if (sidx < 0 || !bufs_[static_cast<size_t>(sidx)].tiered) return false;
    const auto &tbl = tier_.source_at(static_cast<size_t>(sidx)).table;
    if (tbl.page_state_at(slot, logical_page) != CsaPageTierState::Cold) return false;
    const int32_t rslot = tbl.ram_slot_at(slot, logical_page);
    if (rslot < 0) return false;
    const SourceBuffers &sb = bufs_[static_cast<size_t>(sidx)];
    for (int rep = 0; rep < numa_replicas_; ++rep) {
      if (d2h_pending_[static_cast<size_t>(rep)]) {
        d2h_ev_[static_cast<size_t>(rep)].wait_and_throw();
        d2h_pending_[static_cast<size_t>(rep)] = false;
      }
      std::memcpy(sb.ram_lat[static_cast<size_t>(rep)] + static_cast<size_t>(rslot) * lat_payload_bytes_, src_lat,
                  lat_payload_bytes_);
      if (lat_scale_bytes_ > 0 && src_scale) {
        std::memcpy(reinterpret_cast<uint8_t *>(sb.ram_scale[static_cast<size_t>(rep)]) +
                        static_cast<size_t>(rslot) * lat_scale_bytes_,
                    src_scale, lat_scale_bytes_);
      }
    }
    return true;
  }

  void upload_all_dirty_tables() {
    bool any_dirty = false;
    for (size_t sidx = 0; sidx < bufs_.size(); ++sidx) {
      if (!bufs_[sidx].tiered) continue;
      const auto &tbl = tier_.source_at(sidx).table;
      if ((tbl.ik_dirty() && tbl.ik_dirty_hi() > tbl.ik_dirty_lo()) ||
          (tbl.lat_dirty() && tbl.lat_dirty_hi() > tbl.lat_dirty_lo())) {
        any_dirty = true;
        break;
      }
    }
    if (!any_dirty) {
      for (size_t sidx = 0; sidx < bufs_.size(); ++sidx) {
        if (!bufs_[sidx].tiered) continue;
        tier_.source_at(sidx).table.clear_ik_dirty();
        tier_.source_at(sidx).table.clear_lat_dirty();
      }
      return;
    }
    for (int c = 0; c < nc_; ++c) {
      const sycl::event cmp_ev = fab_.compute(static_cast<size_t>(c)).ext_oneapi_submit_barrier();
      copy_q_[static_cast<size_t>(c)]->ext_oneapi_submit_barrier({cmp_ev});
    }
    bool uploaded = false;
    for (size_t sidx = 0; sidx < bufs_.size(); ++sidx) {
      if (bufs_[sidx].tiered) uploaded |= upload_dirty_tables(sidx);
    }
    if (uploaded) {
      for (int c = 0; c < nc_; ++c) {
        const sycl::event copy_done = copy_q_[static_cast<size_t>(c)]->ext_oneapi_submit_barrier();
        fab_.compute(static_cast<size_t>(c)).ext_oneapi_submit_barrier({copy_done});
      }
    }
  }

  int find_source_idx(int kv_src_layer) const {
    for (size_t idx = 0; idx < bufs_.size(); ++idx) {
      if (bufs_[idx].layer == kv_src_layer) return static_cast<int>(idx);
    }
    return -1;
  }

 private:
  void wait_tbl_uploads() {
    if (!tbl_pending_) return;
    for (int c = 0; c < nc_; ++c) tbl_ev_[static_cast<size_t>(c)].wait_and_throw();
    tbl_pending_ = false;
  }

  bool upload_dirty_tables(size_t sidx) {
    auto &tbl = tier_.source_at(sidx).table;
    SourceBuffers &sb = bufs_[sidx];
    const bool dik = tbl.ik_dirty() && tbl.ik_dirty_hi() > tbl.ik_dirty_lo();
    const bool dlat = tbl.lat_dirty() && tbl.lat_dirty_hi() > tbl.lat_dirty_lo();
    if (!dik && !dlat) {
      tbl.clear_ik_dirty();
      tbl.clear_lat_dirty();
      return false;
    }
    wait_tbl_uploads();
    const size_t lo_ik = tbl.ik_dirty_lo(), hi_ik = tbl.ik_dirty_hi();
    const size_t lo_lat = tbl.lat_dirty_lo(), hi_lat = tbl.lat_dirty_hi();
    if (dik) std::memcpy(sb.ik_pages_pin + lo_ik, tbl.ik_table().data() + lo_ik, (hi_ik - lo_ik) * sizeof(int32_t));
    if (dlat) std::memcpy(sb.lat_pages_pin + lo_lat, tbl.lat_table().data() + lo_lat, (hi_lat - lo_lat) * sizeof(int32_t));
    for (int c = 0; c < nc_; ++c) {
      auto &cq = *copy_q_[static_cast<size_t>(c)];
      sycl::event ev;
      if (dik) ev = cq.memcpy(sb.ik_pages_dev[static_cast<size_t>(c)] + lo_ik, sb.ik_pages_pin + lo_ik, (hi_ik - lo_ik) * sizeof(int32_t));
      if (dlat) ev = cq.memcpy(sb.lat_pages_dev[static_cast<size_t>(c)] + lo_lat, sb.lat_pages_pin + lo_lat, (hi_lat - lo_lat) * sizeof(int32_t));
      tbl_ev_[static_cast<size_t>(c)] = ev;
    }
    tbl_pending_ = true;
    tbl.clear_ik_dirty();
    tbl.clear_lat_dirty();
    return true;
  }

  sycl::event submit_d2h_lat(sycl::queue &cq, const kernels::CsaKv &kv, int32_t phys, const SourceBuffers &sb, int rep, int32_t rslot) {
    uint8_t *dst_lat = sb.ram_lat[static_cast<size_t>(rep)] + static_cast<size_t>(rslot) * lat_payload_bytes_;
    if (kv_fmt_ == kernels::CsaKvFmt::bf16) {
      return cq.memcpy(dst_lat, kv.lat + static_cast<size_t>(phys) * kernels::csa_page_lat_elems(), lat_payload_bytes_);
    }
    cq.memcpy(dst_lat, kv.lat_q + static_cast<size_t>(phys) * lat_payload_bytes_, lat_payload_bytes_);
    uint8_t *dst_sc =
        reinterpret_cast<uint8_t *>(sb.ram_scale[static_cast<size_t>(rep)]) + static_cast<size_t>(rslot) * lat_scale_bytes_;
    return cq.memcpy(dst_sc, kv.lat_s + static_cast<size_t>(phys) * kernels::csa_page_scale_elems(kv_fmt_), lat_scale_bytes_);
  }

  sycl::event submit_h2d_lat(sycl::queue &cq, const kernels::CsaKv &kv, int32_t phys, const SourceBuffers &sb, int rep, int32_t rslot) {
    const uint8_t *src_lat = sb.ram_lat[static_cast<size_t>(rep)] + static_cast<size_t>(rslot) * lat_payload_bytes_;
    if (kv_fmt_ == kernels::CsaKvFmt::bf16) {
      return cq.memcpy(kv.lat + static_cast<size_t>(phys) * kernels::csa_page_lat_elems(), src_lat, lat_payload_bytes_);
    }
    cq.memcpy(kv.lat_q + static_cast<size_t>(phys) * lat_payload_bytes_, src_lat, lat_payload_bytes_);
    const uint8_t *src_sc =
        reinterpret_cast<const uint8_t *>(sb.ram_scale[static_cast<size_t>(rep)]) + static_cast<size_t>(rslot) * lat_scale_bytes_;
    return cq.memcpy(kv.lat_s + static_cast<size_t>(phys) * kernels::csa_page_scale_elems(kv_fmt_), src_sc, lat_scale_bytes_);
  }

  void submit_d2d_lat(sycl::queue &cq, const kernels::CsaKv &kv, int32_t dst_phys, int32_t src_phys) {
    if (kv_fmt_ == kernels::CsaKvFmt::bf16) {
      cq.memcpy(kv.lat + static_cast<size_t>(dst_phys) * kernels::csa_page_lat_elems(),
                kv.lat + static_cast<size_t>(src_phys) * kernels::csa_page_lat_elems(), lat_payload_bytes_);
    } else {
      cq.memcpy(kv.lat_q + static_cast<size_t>(dst_phys) * lat_payload_bytes_,
                kv.lat_q + static_cast<size_t>(src_phys) * lat_payload_bytes_, lat_payload_bytes_);
      cq.memcpy(kv.lat_s + static_cast<size_t>(dst_phys) * kernels::csa_page_scale_elems(kv_fmt_),
                kv.lat_s + static_cast<size_t>(src_phys) * kernels::csa_page_scale_elems(kv_fmt_), lat_scale_bytes_);
    }
  }

  Fabric &fab_;
  Config cfg_;
  kernels::CsaKvFmt kv_fmt_ = kernels::CsaKvFmt::bf16;
  CsaTierKvFmt tier_fmt_ = CsaTierKvFmt::bf16;
  int nc_ = 0;
  int numa_replicas_ = 1;
  size_t lat_payload_bytes_ = 0;
  size_t lat_scale_bytes_ = 0;
  size_t ik_page_bytes_ = 0;

  Ds41CsaKvTier tier_;
  std::vector<SourceBuffers> bufs_;
  std::array<std::unique_ptr<sycl::queue>, kMaxCards> copy_q_;
  std::array<sycl::event, kMaxNumaReplicas> d2h_ev_{};
  std::array<bool, kMaxNumaReplicas> d2h_pending_{};
  std::array<sycl::event, kMaxCards> tbl_ev_{};
  bool tbl_pending_ = false;

  int32_t *sel_n_pin_ = nullptr;
  int32_t *sel_ids_pin_ = nullptr;
  CsaTierPlan plan_scratch_;
};

}  // namespace xenithium::arch::deepseek41
