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

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace xenithium::arch::deepseek41 {

namespace k = xenithium::kernels;

struct Model::PrefixCache {
  struct SnapRec {
    bool used = false;
    int64_t pos = 0;
    std::vector<int32_t> seq;
    std::vector<uint8_t> state;  // win rings + ratio-2 open blocks (single copy per stage)
    int enc_id = -1;             // PP2 Stage 0 linked snapshot id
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
  };

  Fabric &fab;
  int nc = 0;
  Ds41KvPool pool;
  std::vector<int32_t *> pages_r2;  // per-card device page table for ratio-2 KV sources
  std::vector<int32_t *> pages_r1;  // per-card device page table for ratio-1 KV sources
  size_t state_bytes = 0;
  int snap_cap = 0;
  std::vector<SnapRec> snaps;
  RamPrefixArchive<RamPayload> ram;

  PrefixCache(Fabric &f, int cards) : fab(f), nc(cards), pages_r2(static_cast<size_t>(cards), nullptr),
                                      pages_r1(static_cast<size_t>(cards), nullptr) {}

  ~PrefixCache() {
    for (int32_t *p : pages_r2)
      if (p) fab.release(p);
    for (int32_t *p : pages_r1)
      if (p) fab.release(p);
  }
};

namespace {

size_t stage_state_bytes(const Config &cfg, int ring_rows, k::CsaKvFmt fmt) {
  const size_t win_bytes = k::csa_win_bytes(ring_rows, fmt) + k::csa_win_scale_elems(ring_rows, fmt) * 2;
  size_t total = 0;
  for (int l = cfg.first_layer; l < cfg.layer_end(); ++l) total += win_bytes;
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
    if (!cfg_.owns(l)) continue;
    if (cfg_.ratios[static_cast<size_t>(l)] > 1) has_r2 = true;
    else has_r1 = true;
  }
  if (pp_) pp_->encoder.enable_prefix_cache(host_gib * 0.5);

  auto pc = std::make_shared<PrefixCache>(fab_, nc_);
  // Native CsaStep::tree_mask uses zero shadow KV slots, so CoW KvPages works even with opt_.tree enabled.
  const bool shared_cow = true;
  pc->pool = Ds41KvPool(slots_, cap_, shared_cow, has_r2, has_r1);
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
    for (int c = 0; c < nc_; ++c) {
      Card &K = *cards_[static_cast<size_t>(c)];
      auto &q = fab_.compute(static_cast<size_t>(c));
      if (has_r2) {
        const auto &tbl = pc->pool.r2().table();
        pc->pages_r2[static_cast<size_t>(c)] = static_cast<int32_t *>(fab_.alloc(static_cast<size_t>(c), std::max<size_t>(tbl.size() * 4, 64)));
        q.memcpy(pc->pages_r2[static_cast<size_t>(c)], tbl.data(), tbl.size() * 4).wait();
      }
      if (has_r1) {
        const auto &tbl = pc->pool.r1().table();
        pc->pages_r1[static_cast<size_t>(c)] = static_cast<int32_t *>(fab_.alloc(static_cast<size_t>(c), std::max<size_t>(tbl.size() * 4, 64)));
        q.memcpy(pc->pages_r1[static_cast<size_t>(c)], tbl.data(), tbl.size() * 4).wait();
      }
      for (int l : cfg_.kv_sources) {
        if (!cfg_.owns(l)) continue;
        K.kv[static_cast<size_t>(l)].pages = cfg_.ratios[static_cast<size_t>(l)] > 1 ? pc->pages_r2[static_cast<size_t>(c)]
                                                                                     : pc->pages_r1[static_cast<size_t>(c)];
      }
    }
    if (has_r2) pc->pool.r2().clear_dirty();
    if (has_r1) pc->pool.r1().clear_dirty();
  }
  prefix_ = std::move(pc);
}

void Model::prefix_upload_pages() {
  if (!prefix_ || !prefix_->pool.shared()) return;
  if (prefix_->pool.has_r2() && prefix_->pool.r2().dirty()) {
    const auto &tbl = prefix_->pool.r2().table();
    const size_t lo = prefix_->pool.r2().dirty_lo(), hi = prefix_->pool.r2().dirty_hi();
    for (int c = 0; c < nc_; ++c)
      fab_.compute(static_cast<size_t>(c)).memcpy(prefix_->pages_r2[static_cast<size_t>(c)] + lo, tbl.data() + lo, (hi - lo) * 4).wait();
    prefix_->pool.r2().clear_dirty();
  }
  if (prefix_->pool.has_r1() && prefix_->pool.r1().dirty()) {
    const auto &tbl = prefix_->pool.r1().table();
    const size_t lo = prefix_->pool.r1().dirty_lo(), hi = prefix_->pool.r1().dirty_hi();
    for (int c = 0; c < nc_; ++c)
      fab_.compute(static_cast<size_t>(c)).memcpy(prefix_->pages_r1[static_cast<size_t>(c)] + lo, tbl.data() + lo, (hi - lo) * 4).wait();
    prefix_->pool.r1().clear_dirty();
  }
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
    q.wait();
    const Card &K = *cards_[0];
    size_t off = 0;
    for (int l = cfg_.first_layer; l < cfg_.layer_end(); ++l) {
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
    q.wait();
  } else {
    const size_t open_elems = static_cast<size_t>(k::kCsaOpen) * 2 * k::kCsaLat;
    for (int c = 0; c < nc_; ++c) {
      auto &q = fab_.compute(static_cast<size_t>(c));
      q.wait();
      Card &K = *cards_[static_cast<size_t>(c)];
      size_t off = 0;
      for (int l = cfg_.first_layer; l < cfg_.layer_end(); ++l) {
        const auto &w = K.win[static_cast<size_t>(l)];
        if (kv_fmt_ == k::CsaKvFmt::bf16) {
          q.memcpy(w.rows + static_cast<size_t>(slot) * win_bf_elems, buf.data() + off, win_data_bytes);
          off += win_data_bytes;
        } else {
          q.memcpy(w.qdata + static_cast<size_t>(slot) * win_data_bytes, buf.data() + off, win_data_bytes);
          off += win_data_bytes;
          q.memcpy(w.qscale + static_cast<size_t>(slot) * win_scale_elems, buf.data() + off, win_scale_bytes);
          off += win_scale_bytes;
        }
      }
      for (int l : cfg_.kv_sources) {
        if (!cfg_.owns(l) || cfg_.ratios[static_cast<size_t>(l)] <= 1) continue;
        const size_t n = open_elems * 4;
        q.memcpy(K.kv[static_cast<size_t>(l)].open + static_cast<size_t>(slot) * open_elems, buf.data() + off, n);
        off += n;
      }
      q.wait();
    }
  }
}

void Model::prefix_copy_stage_kv_ram(int slot, int64_t pos, std::vector<uint8_t> &buf, bool save) {
  const size_t lat_pg_bytes = k::csa_page_lat_bytes(kv_fmt_);
  const size_t lat_s_elems = k::csa_page_scale_elems(kv_fmt_);
  const size_t lat_s_bytes = lat_s_elems * 2;
  const size_t ik_pg_bytes = k::csa_page_ik_elems() * 2;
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
    if (!cfg_.owns(l)) continue;
    total += static_cast<size_t>(pages_for_layer(l)) * (lat_pg_bytes + lat_s_bytes + ik_pg_bytes);
  }
  if (save) {
    buf.resize(total);
    auto &q = fab_.compute(0);
    q.wait();
    const Card &K = *cards_[0];
    size_t off = 0;
    for (int l : cfg_.kv_sources) {
      if (!cfg_.owns(l)) continue;
      const k::CsaKv &kv = K.kv[static_cast<size_t>(l)];
      const int np = pages_for_layer(l);
      for (int p = 0; p < np; ++p) {
        const size_t pp = static_cast<size_t>(phys_page(l, p));
        if (kv_fmt_ == k::CsaKvFmt::bf16) {
          q.memcpy(buf.data() + off, kv.lat + pp * k::csa_page_lat_elems(), lat_pg_bytes);
          off += lat_pg_bytes;
        } else {
          q.memcpy(buf.data() + off, kv.lat_q + pp * lat_pg_bytes, lat_pg_bytes);
          off += lat_pg_bytes;
          q.memcpy(buf.data() + off, kv.lat_s + pp * lat_s_elems, lat_s_bytes);
          off += lat_s_bytes;
        }
        q.memcpy(buf.data() + off, kv.ik + pp * k::csa_page_ik_elems(), ik_pg_bytes);
        off += ik_pg_bytes;
      }
    }
    q.wait();
  } else {
    if (buf.size() != total) throw std::logic_error("deepseek41 prefix: RAM KV payload size mismatch");
    for (int c = 0; c < nc_; ++c) {
      auto &q = fab_.compute(static_cast<size_t>(c));
      q.wait();
      Card &K = *cards_[static_cast<size_t>(c)];
      size_t off = 0;
      for (int l : cfg_.kv_sources) {
        if (!cfg_.owns(l)) continue;
        k::CsaKv &kv = K.kv[static_cast<size_t>(l)];
        const int np = pages_for_layer(l);
        for (int p = 0; p < np; ++p) {
          const size_t pp = static_cast<size_t>(phys_page(l, p));
          if (kv_fmt_ == k::CsaKvFmt::bf16) {
            q.memcpy(kv.lat + pp * k::csa_page_lat_elems(), buf.data() + off, lat_pg_bytes);
            off += lat_pg_bytes;
          } else {
            q.memcpy(kv.lat_q + pp * lat_pg_bytes, buf.data() + off, lat_pg_bytes);
            off += lat_pg_bytes;
            q.memcpy(kv.lat_s + pp * lat_s_elems, buf.data() + off, lat_s_bytes);
            off += lat_s_bytes;
          }
          q.memcpy(kv.ik + pp * k::csa_page_ik_elems(), buf.data() + off, ik_pg_bytes);
          off += ik_pg_bytes;
        }
      }
      q.wait();
    }
  }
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
  if (pp_ && pp_->encoder.prefix_) {
    const int64_t prev_enc = pp_->encoder.prefix_->pool.held_tokens(slot);
    if (!pp_->encoder.prefix_->pool.reserve(slot, tokens)) return false;
    if (!prefix_->pool.reserve(slot, tokens)) {
      pp_->encoder.prefix_->pool.trim(slot, prev_enc);
      return false;
    }
    pp_->encoder.prefix_upload_pages();
    prefix_upload_pages();
    return true;
  }
  if (!prefix_->pool.reserve(slot, tokens)) return false;
  prefix_upload_pages();
  return true;
}

void Model::kv_release(int slot) {
  if (!prefix_) return;
  if (pp_ && pp_->encoder.prefix_) {
    pp_->encoder.prefix_->pool.release(slot);
    pp_->encoder.prefix_upload_pages();
  }
  prefix_->pool.release(slot);
  prefix_upload_pages();
}

void Model::kv_trim(int slot, int64_t tokens) {
  if (!prefix_) return;
  if (pp_ && pp_->encoder.prefix_) {
    pp_->encoder.prefix_->pool.trim(slot, tokens);
    pp_->encoder.prefix_upload_pages();
  }
  prefix_->pool.trim(slot, tokens);
  prefix_upload_pages();
}

int64_t Model::kv_held_tokens(int slot) const {
  if (!prefix_) return 0;
  const int64_t loc = prefix_->pool.held_tokens(slot);
  return pp_ && pp_->encoder.prefix_ ? std::min(loc, pp_->encoder.prefix_->pool.held_tokens(slot)) : loc;
}

bool Model::kv_fork_shares() const { return prefix_ && prefix_->pool.shared(); }

int Model::snap_capacity() const { return prefix_ ? prefix_->snap_cap : 0; }

uint64_t Model::snap_host_bytes() const {
  if (!prefix_) return 0;
  return static_cast<uint64_t>(prefix_->state_bytes + (pp_ && pp_->encoder.prefix_ ? pp_->encoder.prefix_->state_bytes : 0));
}

int Model::snap_save(int slot) {
  if (!prefix_ || prefix_->snap_cap <= 0) return -1;
  if (slot < 0 || slot >= slots_) throw std::invalid_argument("deepseek41 prefix: invalid slot");
  int id = -1;
  for (size_t i = 0; i < prefix_->snaps.size() && id < 0; ++i)
    if (!prefix_->snaps[i].used) id = static_cast<int>(i);
  if (id < 0) {
    if (static_cast<int>(prefix_->snaps.size()) >= prefix_->snap_cap) return -1;
    prefix_->snaps.emplace_back();
    id = static_cast<int>(prefix_->snaps.size()) - 1;
  }
  int enc_id = -1;
  if (pp_) {
    enc_id = pp_->encoder.snap_save(slot);
    if (enc_id < 0) return -1;
  }
  PrefixCache::SnapRec &rec = prefix_->snaps[static_cast<size_t>(id)];
  rec.pos = pos_[slot];
  rec.enc_id = enc_id;
  if (!pp_) {
    const size_t n = std::min<size_t>(seq_[slot].size(), static_cast<size_t>(std::max<int64_t>(0, pos_[slot])));
    rec.seq.assign(seq_[slot].begin(), seq_[slot].begin() + static_cast<std::ptrdiff_t>(n));
  } else {
    rec.seq.clear();
  }
  prefix_copy_stage_state(slot, rec.state, true);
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
  if (pp_) {
    pp_->carry = {};
    pp_->preview = {};
    pp_->prefix.clear();
    pp_->encoder.snap_restore(slot, rec.enc_id);
  }
  prefix_copy_stage_state(slot, rec.state, false);
  pos_[slot] = rec.pos;
  if (!pp_) seq_[slot] = rec.seq;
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
  if (pp_) {
    pp_->carry = {};
    pp_->preview = {};
    pp_->prefix.clear();
    pp_->encoder.snap_fork(dst, src, rec.enc_id);
  }
  if (prefix_->pool.shared()) {
    if (!prefix_->pool.share(dst, src, rec.pos))
      throw std::logic_error("deepseek41 prefix: CoW page share failed");
    prefix_upload_pages();
  } else {
    // Tree mode preserves identity pages so copy_tree_state stays valid: copy compressed rows directly.
    for (int c = 0; c < nc_; ++c) {
      auto &q = fab_.compute(static_cast<size_t>(c));
      q.wait();
      Card &K = *cards_[static_cast<size_t>(c)];
      for (int l : cfg_.kv_sources) {
        if (!cfg_.owns(l)) continue;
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
      q.wait();
    }
  }
  prefix_copy_stage_state(dst, rec.state, false);
  pos_[dst] = rec.pos;
  if (!pp_) seq_[dst] = rec.seq;
  if (dst == native_tree_slot_) native_tree_slot_ = -1;
  if (dspark_) dspark_->reset();
  if (head_->spark) head_->spark->reset(dst);
}

bool Model::snap_live(int slot) const {
  if (!prefix_ || slot < 0 || slot >= slots_) return false;
  return pos_[slot] > 0;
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
  if (pos == pos_[slot]) {
    prefix_copy_stage_state(slot, pay.local.state, true);
    if (pp_ && pp_->encoder.prefix_) pp_->encoder.prefix_copy_stage_state(slot, pay.enc.state, true);
  } else {
    // Slot decoded past `pos`: compressed KV pages [0, pos / ratio) are still intact in VRAM, while the
    // recurrent window + open-block state at `pos` comes from the matching snapshot captured at `pos`.
    const PrefixCache::SnapRec *match = nullptr;
    for (const auto &rec : prefix_->snaps) {
      if (!rec.used || rec.pos != pos) continue;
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
        break;
      }
    }
    if (!match) return false;
    pay.local.state = match->state;
    if (pp_ && pp_->encoder.prefix_)
      pay.enc.state = pp_->encoder.prefix_->snaps[static_cast<size_t>(match->enc_id)].state;
  }
  prefix_copy_stage_kv_ram(slot, pos, pay.local.kv, true);
  if (pp_ && pp_->encoder.prefix_) pp_->encoder.prefix_copy_stage_kv_ram(slot, pos, pay.enc.kv, true);
  const size_t bytes = pay.local.state.size() + pay.local.kv.size() + pay.enc.state.size() + pay.enc.kv.size() +
                       pay.seq.size() * sizeof(int32_t);
  return prefix_->ram.save(tokens, std::move(pay), bytes);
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
  // Cast away const on local temporary copies to reuse bidirectional copy helper cleanly.
  auto local_state = pay.local.state;
  auto local_kv = pay.local.kv;
  if (pp_ && pp_->encoder.prefix_) {
    pp_->carry = {};
    pp_->preview = {};
    pp_->prefix.clear();
    auto enc_state = pay.enc.state;
    auto enc_kv = pay.enc.kv;
    pp_->encoder.prefix_copy_stage_kv_ram(dst, pay.pos, enc_kv, false);
    pp_->encoder.prefix_copy_stage_state(dst, enc_state, false);
    pp_->encoder.pos_[dst] = pay.pos;
    pp_->encoder.seq_[dst] = pay.seq;
  }
  prefix_copy_stage_kv_ram(dst, pay.pos, local_kv, false);
  prefix_copy_stage_state(dst, local_state, false);
  pos_[dst] = pay.pos;
  if (!pp_) seq_[dst] = pay.seq;
  if (dst == native_tree_slot_) native_tree_slot_ = -1;
  if (dspark_) dspark_->reset();
  if (head_->spark) head_->spark->reset(dst);
}

}  // namespace xenithium::arch::deepseek41
