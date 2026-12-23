// Xenithium · qwen38: the decode expert cache's engine side (ModelOptions::expert_cache; the policy is
// model/expert_cache.hpp). Copies of cold experts in the VRAM the warm-up left free. Its stages run at the step
// boundary after Head::wait has drained every card's compute queue (no step runs, the exchange's boundary too) and share
// the exchange's copy queue, one batch at a time. An expert holds one VRAM place at a time: hot, lent or cached.
#include <algorithm>
#include <chrono>
#include <format>
#include <limits>
#include <ranges>
#include <span>
#include <string>
#include <vector>

#include "model_internal.hpp"
#include "xenithium/memory/card_fit.hpp"

namespace xenithium::arch::qwen38 {

std::vector<uint8_t> Model::cache_eligible() const {
  const int L = cfg_.layers, per = experts_->per_card();
  std::vector<uint8_t> elig(static_cast<size_t>(L) * per, 0);
  for (int l = 0; l < L; ++l)
    for (int i = 0; i < per; ++i) {
      bool hot = false;
      experts_->blob(l, i, &hot, 0);
      elig[static_cast<size_t>(l) * per + i] = hot ? 0 : 1;
    }
  // a lent expert is in VRAM already; a cold expert the exchange is bringing in leaves host memory. (Lending takes an
  // expert out of the cache when it lends it: cache_release.)
  const std::vector<uint8_t> lent = lent_mask();
  for (size_t e = 0; e < lent.size(); ++e)
    if (lent[e]) elig[e] = 0;
  for (const XSwap &x : xr_) elig[static_cast<size_t>(x.layer) * per + x.cold] = 0;
  return elig;
}

// Lending points blob e's entry at a lent slot, so the cache forgets its copy: the slot refills at a later round, and
// when lending gives e back (lend_raise) its entry goes to its placement, where the cache may take it in again. A copy
// of e still on its way in is forgotten too, so stage 2 writes no entry for it.
void Model::cache_release(size_t e) {
  if (!xc_) return;
  const int k = static_cast<int>(e);
  const std::optional<int> s = xc_->slot_of(k);
  if (!s) return;
  xc_->drop(*s);
  xc_in_[e] = 0;
  std::erase_if(xc_pend_, [k](const model::ExpertCache::Move &m) { return m.in == k; });
  ++xc_st_.released;
}

std::optional<std::string> Model::cache_refusal() const {
  if (!experts_ || !opt_.moe_tp) return "needs the expert TP layout";
  if (cpu_on_ || opt_.moe_cpu.mode != "off") return "the MoE CPU path is on";
  if (ls_.cold[0] == 0) return "every expert is in VRAM";
  if (!hits_) return "no reads histogram";
  if (experts_->per_card() != cfg_.experts) return "needs every expert on every card";
  if (!loader_) return "no free-VRAM reading";
  return std::nullopt;
}

// The slots are one count for every card (an expert is cached on every card or on none), each card's slot its own
// blob stride: the least over the cards of what each card's free VRAM holds beyond the keep
// (memory::pieces_every_card_holds), at most the count asked for.
int64_t Model::cache_room_blobs(std::span<const double> vram_free) const {
  std::vector<memory::CardRoom> rooms;
  for (int c = 0; c < nc_; ++c)
    rooms.push_back({.room_bytes = vram_free[static_cast<size_t>(c)] - opt_.expert_cache_keep_gib * kGiB,
                     .bytes_each = static_cast<double>(experts_->stride(c))});
  return memory::pieces_every_card_holds(rooms, opt_.expert_cache > 0 ? int64_t{opt_.expert_cache} : std::numeric_limits<int64_t>::max());
}

void Model::cache_alloc(int slots) {
  for (int c = 0; c < nc_; ++c) {  // the slots in buffers of up to kCacheBufBlobs blobs
    const size_t S = experts_->stride(c);
    for (int s0 = 0; s0 < slots; s0 += kCacheBufBlobs) {
      const int m = std::min(kCacheBufBlobs, slots - s0);
      auto *p = static_cast<uint8_t *>(fab_.alloc(c, static_cast<size_t>(m) * S));
      xc_mem_[c].push_back(p);
      for (int j = 0; j < m; ++j) xc_slot_[c].push_back(p + static_cast<size_t>(j) * S);
    }
    xc_upd_[c] = static_cast<XUpd *>(fab_.alloc_host(2 * static_cast<size_t>(std::max(1, opt_.expert_cache_budget)) * sizeof(XUpd)));
  }
  model::ExpertCacheOptions co;
  co.budget = std::max(1, opt_.expert_cache_budget);
  xc_ = std::make_unique<model::ExpertCache>(cfg_.layers, experts_->per_card(), slots, co);
}

// Scores from every read so far (the warm-up's too), every slot filled at once while nothing runs: the blobs, then every
// card's table and cold flags.
size_t Model::cache_first_fill(const std::vector<uint8_t> &elig) {
  const int per = experts_->per_card();
  const size_t n = static_cast<size_t>(cfg_.layers) * per;
  xc_seen_ = hits_now();
  xc_->set_scores(std::vector<double>(xc_seen_.begin(), xc_seen_.end()));
  xc_in_.assign(n, 0);
  const auto mv = xc_->round(elig, xc_->slots());
  for (int c = 0; c < nc_; ++c) {
    std::vector<l0::Queue::CopyOp> ops;
    for (const auto &v : mv) ops.push_back({xc_slot_[c][static_cast<size_t>(v.slot)], experts_->where(v.in / per, v.in % per, c), experts_->stride(c)});
    if (!ops.empty()) fab_.copy(static_cast<size_t>(c)).copy_batch(ops, true);
    Card &K = *cards_[static_cast<size_t>(c)];
    std::vector<const uint8_t *> tab(n);
    std::vector<uint8_t> cold(K.cold ? n : 0);
    auto &q = fab_.compute(static_cast<size_t>(c));
    q.memcpy(tab.data(), K.tab, tab.size() * sizeof(const uint8_t *)).wait();
    if (K.cold) q.memcpy(cold.data(), K.cold, cold.size()).wait();
    for (const auto &v : mv) {
      const uint8_t *at = xc_slot_[c][static_cast<size_t>(v.slot)];
      tab[static_cast<size_t>(v.in)] = at;
      if (K.cold) cold[static_cast<size_t>(v.in)] = 0;
      mirror_entry(c, static_cast<size_t>(v.in), at, 0);
    }
    q.memcpy(K.tab, tab.data(), tab.size() * sizeof(const uint8_t *));
    if (K.cold) q.memcpy(K.cold, cold.data(), cold.size());
    q.wait();
  }
  for (const auto &v : mv) xc_in_[static_cast<size_t>(v.in)] = 1;
  return mv.size();
}

std::string Model::expert_cache_start() {
  if (opt_.expert_cache == 0) return "off";
  if (const auto why = cache_refusal()) return "off (" + *why + ")";
  const std::vector<double> vf = vram_free_per_card(*loader_, fab_, nc_);
  if (vf.empty()) return "off (sysman free VRAM unavailable)";
  // the line's GiB figures are the tighter card's (the least free VRAM); the slot count is the least over the cards
  const auto tight = std::ranges::min_element(vf);
  const double free_b = *tight;
  const std::vector<uint8_t> elig = cache_eligible();
  const auto can = static_cast<int64_t>(std::ranges::count(elig, uint8_t{1}));
  const int64_t room = cache_room_blobs(vf), n = std::min(room, can);
  if (n < kCacheMinSlots)
    return std::format("off ({:.2f} GiB free on the tighter card, {:.2f} GiB kept: room for {} blobs, {} eligible)", free_b / kGiB, opt_.expert_cache_keep_gib,
                       std::max<int64_t>(room, 0), can);
  const int slots = static_cast<int>(n);
  cache_alloc(slots);
  const size_t filled = cache_first_fill(elig);
  xc_st_.on = true;
  xc_st_.slots = slots;
  xc_st_.moves += static_cast<int64_t>(filled);
  // the cards' slots differ in bytes once their blobs do: the line then says which card its GiB figures are for
  const int tight_card = static_cast<int>(tight - vf.begin());
  const bool one_slot_size = std::ranges::all_of(std::views::iota(0, nc_), [this](int c) { return experts_->stride(c) == experts_->stride(0); });
  const std::string where = one_slot_size ? "per card" : std::format("on card {}, the tighter one", tight_card);
  const double slot_bytes = static_cast<double>(slots) * static_cast<double>(experts_->stride(tight_card));
  return std::format("on: {} blobs ({:.2f} GiB {}, {:.2f} GiB left free), {} filled from the reads so far; a round every {} decode steps, up to {} copies",
                     slots, slot_bytes / kGiB, where, (free_b - slot_bytes) / kGiB, filled, std::max(1, opt_.expert_cache_period), xc_->options().budget);
}

Model::CacheStats Model::cache_stats() const {
  CacheStats s = xc_st_;
  if (xc_) s.used = xc_->used();
  return s;
}

void Model::cache_tick() {
  if (!xc_) return;
  const auto t0 = std::chrono::steady_clock::now();
  ++xc_step_;
  if (xc_stage_ == 0) cache_round_begin();
  else cache_round_finish();
  xc_st_.host_ms += since_ms(t0);
}

// Stage 1: the leaving experts' entries back to their host copies (an update launch before the next step; a cached
// expert is never lent, cache_release), the entering blobs to their slots on the copy queue (the slots' old entries are
// gone from every later step; no earlier one runs). Put off while the copy queue is busy (a prompt call split in parts
// does not hold it off: see the exchange's boundaries in model.hpp).
void Model::cache_round_begin() {
  if (xc_step_ % std::max(1, opt_.expert_cache_period) != 0) return;
  if (!copy_queues_idle()) {
    ++xc_st_.deferred;
    return;
  }
  xc_->add_counts(hits_since(xc_seen_));
  auto mv = xc_->round(cache_eligible());
  ++xc_st_.rounds;
  if (mv.empty()) return;
  const int per = experts_->per_card();
  for (int c = 0; c < nc_; ++c) {
    XUpd *u = xc_upd_[c];
    int m = 0;
    std::vector<l0::Queue::CopyOp> ops;
    for (const auto &v : mv) {
      if (v.out) {
        const auto out = static_cast<size_t>(*v.out);
        const uint8_t *at = experts_->where(*v.out / per, *v.out % per, c);
        u[m++] = {at, static_cast<uint32_t>(out), 1u};
        mirror_entry(c, out, at, 1);
      }
      ops.push_back({xc_slot_[c][static_cast<size_t>(v.slot)], experts_->where(v.in / per, v.in % per, c), experts_->stride(c)});
    }
    exchange_apply(c, u, m);
    fab_.copy(static_cast<size_t>(c)).copy_batch(ops, false);
  }
  for (const auto &v : mv)
    if (v.out) xc_in_[static_cast<size_t>(*v.out)] = 0;
  xc_pend_ = std::move(mv);
  xc_stage_ = 1;
}

// Stage 2, once the copies are done: the entering experts' entries to their slots.
void Model::cache_round_finish() {
  if (!copy_queues_idle()) {
    ++xc_st_.deferred;
    return;
  }
  const size_t B = static_cast<size_t>(xc_->options().budget);
  for (int c = 0; c < nc_; ++c) {
    XUpd *u = xc_upd_[c] + B;
    int m = 0;
    for (const auto &v : xc_pend_) {
      const uint8_t *at = xc_slot_[c][static_cast<size_t>(v.slot)];
      u[m++] = {at, static_cast<uint32_t>(v.in), 0u};
      mirror_entry(c, static_cast<size_t>(v.in), at, 0);
    }
    exchange_apply(c, u, m);
  }
  for (const auto &v : xc_pend_) xc_in_[static_cast<size_t>(v.in)] = 1;
  xc_st_.moves += static_cast<int64_t>(xc_pend_.size());
  xc_pend_.clear();
  xc_stage_ = 0;
}

}  // namespace xenithium::arch::qwen38
