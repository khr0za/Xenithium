// Changed by khr0za.
// Xenithium · qwen38 prefix cache: snapshots of a slot's sequence state, restore, fork, trim.
//
// The state of a slot outside its KV pages (model.hpp, "the prefix cache"): per GDN layer S and both conv windows, per
// QSA layer the raw indexer-key ring (position % 16), the PLE position ring, the drafter's indexer ring; on the host the
// position, the GDN parity and the PLE n-gram context. Every copy runs on the compute queue of its card, in order with
// the calls around it: a save gathers the pieces into a device staging buffer and copies it to pinned host memory in one
// transfer (nothing waits); a restore copies host -> staging -> the pieces. A fork copies the source's KV pages below the
// snapshot (every QSA layer's K / V / scales / compressed keys and the drafter's) into the destination's pages with
// kernels:kv_copy_pages, then restores.
#include <cstdio>
#include <algorithm>
#include <array>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <tuple>

#include "model_internal.hpp"
#include "xenithium/kernels/attention/kv_copy.hpp"
#include "xenithium/kernels/attention/qsa_ref.hpp"

namespace xenithium::arch::qwen38 {

namespace k = xenithium::kernels;

std::vector<std::pair<void *, size_t>> Model::snap_pieces(int c, int slot) const {
  const Card &K = *cards_.at(static_cast<size_t>(c));
  const size_t s = static_cast<size_t>(slot);
  std::vector<std::pair<void *, size_t>> v;
  for (int l : gs_.layers) {
    const k::GdnState &st = K.gst[static_cast<size_t>(l)];
    v.push_back({st.S + s * st.slot_S, st.slot_S * sizeof(float)});
    for (int pr = 0; pr < 2; ++pr) v.push_back({st.win[pr] + s * st.slot_win, st.slot_win * 2});
  }
  const size_t ring = static_cast<size_t>(k::kQsaRing) * k::kQsaIdxDim;
  for (int l : qs_.layers) v.push_back({K.qc[static_cast<size_t>(l)].ring + s * ring, ring * 2});
  v.push_back({K.ple_st.ring + s * K.ple_st.slot_elems, K.ple_st.slot_elems * 2});
  if (mtp_) v.push_back({mtp_->cards[static_cast<size_t>(c)].qc.ring + s * ring, ring * 2});
  if (dflash_)  // the DFlash drafter's context rings (per slot, not paged: a fork restores them)
    for (const auto &pc : dflash_->ring_pieces(c, slot)) v.push_back(pc);
  return v;
}

std::vector<size_t> Model::snap_piece_bytes(int c) const {
  std::vector<size_t> v;
  for (const auto &p : snap_pieces(c, 0)) v.push_back(p.second);
  return v;
}

size_t Model::snap_bytes(int c) const {
  size_t b = 0;
  for (const auto &p : snap_pieces(c, 0)) b += p.second;
  return b;
}

char *Model::capt_layer(int c, int layer) const {
  return capt_.buf[c] + static_cast<size_t>(std::ranges::find(gs_.layers, layer) - gs_.layers.begin()) * capt_.layer_bytes[c];
}

std::vector<std::pair<void *, size_t>> Model::capt_pieces(int c, int slot) const {
  auto v = snap_pieces(c, slot);
  size_t i = 0;
  for (int l : gs_.layers) {
    char *at = capt_layer(c, l);
    v[i].first = at;
    v[i + 1].first = v[i + 2].first = at + v[i].second;  // the window at the position, whatever parity reads it
    i += 3;
  }
  v[i + qs_.layers.size()].first = capt_.buf[c] + gs_.layers.size() * capt_.layer_bytes[c];
  return v;
}

void Model::snap_copy(int slot, SnapRec &r, bool save, bool captured) {
  for (int c = 0; c < nc_; ++c) {
    auto &q = fab_.compute(c);
    char *stage = static_cast<char *>(snap_stage_[c]);
    const auto pieces = captured ? capt_pieces(c, slot) : snap_pieces(c, slot);
    size_t total = 0;
    for (const auto &p : pieces) total += p.second;
    // Kernels, not d2d memcpys the next step's kernels may overtake; the host copy and the kernels on each other's
    // events explicitly (the in-order queue alone did not order a copy and a kernel on the B60, L0 v2)
    std::vector<sycl::event> deps;
    if (!save) deps.push_back(r.host_ev[c][1] = q.memcpy(stage, r.host[c], total));
    std::vector<sycl::event> done;
    size_t off = 0;
    for (const auto &[dev, n] : pieces) {
      done.push_back(save ? k::copy_by_kernel(q, stage + off, dev, n) : k::copy_by_kernel(q, dev, stage + off, n, deps));
      off += n;
    }
    if (save) r.host_ev[c][0] = q.memcpy(r.host[c], stage, total, done);
  }
}

int Model::snap_slot() {
  int id = -1, leased = 0;
  for (size_t i = 0; i < snaps_.size() && id < 0; ++i) {
    if (snaps_[i].idle()) id = static_cast<int>(i);
    else leased += !snaps_[i].used;  // freed, but the KV store still copies it: it does not count against the capacity
  }
  if (id < 0) {
    if (static_cast<int>(snaps_.size()) - leased >= snap_cap_) return -1;
    snaps_.emplace_back();
    id = static_cast<int>(snaps_.size()) - 1;
  }
  SnapRec &r = snaps_[static_cast<size_t>(id)];
  for (int c = 0; c < nc_; ++c)
    if (!r.host[c]) r.host[c] = fab_.alloc_host(std::max<size_t>(snap_bytes(c), 4096));
  return id;
}

int Model::snap_save(int slot) {
  if (snap_cap_ <= 0) return -1;
  if (slot < 0 || slot >= slots()) throw std::invalid_argument("qwen38 model: no such slot");
  if (pf_run_has(slot)) throw std::logic_error("qwen38 model: a snapshot with the slot's prefill call pending");
  const Seq &sq = seqs_[static_cast<size_t>(slot)];
  if (!sq.pf_committed || sq.pending) throw std::logic_error("qwen38 model: a snapshot is taken right after a prefill call");
  const int id = snap_slot();
  if (id < 0) return -1;
  SnapRec &r = snaps_[static_cast<size_t>(id)];
  r.pos = sq.pos;
  r.rope_delta = sq.rope_delta;
  r.mrope = sq.mrope;
  r.gdn_par = sq.gdn_par;
  r.ple = sq.ple_ctx;
  r.used = true;
  if (dflash_) dflash_->settle(slot, std::numeric_limits<int64_t>::max());  // its deferred rows into the rings first
  snap_copy(slot, r, true);
  return id;
}

int Model::snap_take() {
  if (!capt_.ready) return -2;
  const int id = snap_slot();
  if (id < 0) return -1;
  const int slot = capt_.slot;
  const Seq &sq = seqs_[static_cast<size_t>(slot)];
  SnapRec &r = snaps_[static_cast<size_t>(id)];
  r.pos = capt_.pos;
  r.rope_delta = sq.rope_delta;
  r.mrope = capt_.mrope;
  r.gdn_par = sq.gdn_par;
  r.ple = capt_.ple;
  r.used = true;
  if (dflash_) dflash_->settle(slot, std::numeric_limits<int64_t>::max());
  sycl::event::wait(capt_.ple_ev);
  for (int c = 0; c < nc_; ++c)
    fab_.compute(c).memcpy(capt_.buf[c] + gs_.layers.size() * capt_.layer_bytes[c], capt_.ple_host, cards_[static_cast<size_t>(c)]->ple_st.slot_elems * 2).wait();
  snap_copy(slot, r, true, true);
  capt_.ready = false;
  return id;
}

int Model::snap_prepin(int n) {
  int done = 0;
  while (done < n && static_cast<int>(snaps_.size()) < snap_cap_) {
    snaps_.emplace_back();  // unused: snap_save picks it before growing the store
    for (int c = 0; c < nc_; ++c) snaps_.back().host[c] = fab_.alloc_host(std::max<size_t>(snap_bytes(c), 4096));
    ++done;
  }
  if (done > 0 && static_cast<int>(snaps_.size()) == snap_cap_)
    std::fprintf(stderr, "qwen38 model: prefix cache: all %d snapshot ids' host buffers pinned ahead of use\n", snap_cap_);
  return done;
}

void Model::snap_sync() {
  for (int c = 0; c < nc_; ++c) fab_.compute(c).wait();
}

void Model::snap_free(int id) {
  if (id < 0 || id >= static_cast<int>(snaps_.size()) || !snaps_[static_cast<size_t>(id)].used) throw std::invalid_argument("qwen38 model: no such snapshot");
  snaps_[static_cast<size_t>(id)].used = false;  // the host buffers stay; a later copy queues behind the last (in order)
}

void Model::snap_restore(int slot, int id) {
  if (slot < 0 || slot >= slots()) throw std::invalid_argument("qwen38 model: no such slot");
  if (id < 0 || id >= static_cast<int>(snaps_.size()) || !snaps_[static_cast<size_t>(id)].used) throw std::invalid_argument("qwen38 model: no such snapshot");
  if (pf_run_has(slot)) throw std::logic_error("qwen38 model: a restore with the slot's prefill call pending");
  SnapRec &r = snaps_[static_cast<size_t>(id)];
  if (kv_held_tokens(slot) < r.pos) throw std::logic_error("qwen38 model: the slot holds no pages for the snapshot's positions");
  if (dflash_) dflash_->settle(slot, 0);  // the slot's deferred rows are replaced with the snapshot's rings
  snap_copy(slot, r, false);
  Seq &sq = seqs_[static_cast<size_t>(slot)];
  sq = Seq{};
  sq.pos = r.pos;
  sq.rope_delta = r.rope_delta;  // the snapshot's YaRN tier (the engine restores a tier's snapshots in that tier only)
  sq.mrope = r.mrope;
  sq.gdn_par = r.gdn_par;
  sq.last_rows = 0;  // as after a prefill call: committed, nothing to replay
  sq.ple_ctx = r.ple;
  sq.pf_committed = true;
  batch_slots_.erase(std::remove(batch_slots_.begin(), batch_slots_.end(), slot), batch_slots_.end());
}

std::vector<k::KvPageBuf> Model::kv_page_bufs(int c) const {
  std::vector<k::KvPageBuf> bufs;
  auto add = [&](const k::QsaCache &cc, const k::QsaShape &sh) {
    bufs.push_back({cc.k, k::qsa_page_kv_bytes(sh)});
    bufs.push_back({cc.v, k::qsa_page_v_bytes(sh)});
    if (cc.ks && cc.vs) {
      bufs.push_back({cc.ks, k::qsa_page_scale_floats(sh) * 4});
      bufs.push_back({cc.vs, k::qsa_page_vscale_floats(sh) * 4});
    }
    bufs.push_back({cc.kc, k::qsa_page_kc_elems() * 2});
  };
  const Card &K = *cards_[static_cast<size_t>(c)];
  for (int l : qs_.layers) add(K.qc[static_cast<size_t>(l)], qs_.shape_of(c));
  if (mtp_) {  // the drafter's layer: the target's shape with its own KV dtype (drafter.cpp)
    auto sh = qs_.shape_of(c);
    sh.kv = opt_.mtp_kv;
    add(mtp_->cards[static_cast<size_t>(c)].qc, sh);
  }
  return bufs;
}

// ---- the KV store's view ----

namespace {
struct SnapMeta {  // SnapRec's host part as stored (kKvStoreVersion covers its layout)
  int64_t pos, rope_delta, gdn_par;
  std::array<int64_t, std::tuple_size_v<decltype(k::PleContext::prev)>> ple;
  int64_t mrope_delta, mrope_end;  // Model::MropeState
  std::array<std::array<int64_t, 3>, k::kQsaCompress> mrope_thw;
};
}  // namespace

SideCopy &Model::side_copy() {
  if (!side_copy_) side_copy_ = std::make_unique<SideCopy>(fab_);
  return *side_copy_;
}

std::string Model::store_layout() const {
  std::string s = "qwen38 cards " + std::to_string(nc_) + " v-means " + v_mean_id_;
  for (size_t t = 0; t < tier_limit_.size(); ++t)
    s += "\ntier " + std::to_string(tier_limit_[t]) + " " + std::to_string(tier_factor_[t]) + " " + std::to_string(tier_base_[t]);
  for (int c = 0; c < nc_; ++c) {
    s += "\ncard";
    for (const auto &b : kv_page_bufs(c)) s += " " + std::to_string(b.page_bytes);
    s += " |";
    for (const size_t b : snap_piece_bytes(c)) s += " " + std::to_string(b);
  }
  return s;
}

model::SnapBytes Model::snap_bytes_of(int id) {
  const SnapRec &r = snaps_.at(static_cast<size_t>(id));
  const SnapMeta m{r.pos, r.rope_delta, r.gdn_par, r.ple.prev, r.mrope.delta, r.mrope.end, r.mrope.thw};
  model::SnapBytes b{.id = id, .meta = {reinterpret_cast<const char *>(&m), sizeof m}, .host = {}, .wait = {}, .hold = r.lease};
  std::vector<sycl::event> copies;
  for (int c = 0; c < nc_; ++c) {
    b.host.push_back(static_cast<char *>(r.host[c]));
    copies.insert(copies.end(), r.host_ev[c].begin(), r.host_ev[c].end());
  }
  b.wait = [copies = std::move(copies)]() mutable {
    for (sycl::event &e : copies) e.wait_and_throw();
  };
  return b;
}

model::SnapBytes Model::snap_new() {
  const int id = snap_slot();
  if (id < 0) return {};
  snaps_[static_cast<size_t>(id)].used = true;
  return snap_bytes_of(id);  // (its wait: a restore of the id's last snapshot may still read the buffers)
}

size_t Model::snap_meta_bytes() { return sizeof(SnapMeta); }

void Model::snap_set_meta(int id, const std::string &meta) {
  SnapMeta m;
  if (meta.size() != sizeof m) throw std::logic_error("qwen38 model: a stored snapshot of another layout");
  std::memcpy(&m, meta.data(), sizeof m);
  SnapRec &r = snaps_.at(static_cast<size_t>(id));
  r.pos = m.pos;
  r.rope_delta = m.rope_delta;
  r.gdn_par = static_cast<int>(m.gdn_par);
  r.ple.prev = m.ple;
  r.mrope.delta = m.mrope_delta;
  r.mrope.end = m.mrope_end;
  r.mrope.thw = m.mrope_thw;
}

void Model::snap_fork(int dst, int src, int id) {
  if (dst == src || dst < 0 || src < 0 || dst >= slots() || src >= slots()) throw std::invalid_argument("qwen38 model: a fork takes two slots");
  if (id < 0 || id >= static_cast<int>(snaps_.size()) || !snaps_[static_cast<size_t>(id)].used) throw std::invalid_argument("qwen38 model: no such snapshot");
  const int n = model::KvPages::pages_for(snaps_[static_cast<size_t>(id)].pos);
  if (kvp_.held_pages(src) < n || kvp_.held_pages(dst) < n) throw std::logic_error("qwen38 model: a fork needs the snapshot's pages on both slots");
  std::vector<int32_t> pairs(2 * static_cast<size_t>(n));
  for (int i = 0; i < n; ++i) {
    pairs[static_cast<size_t>(i)] = kvp_.page(src, i);
    pairs[static_cast<size_t>(n + i)] = kvp_.page(dst, i);
  }
  for (int c = 0; c < nc_; ++c) {
    auto &q = fab_.compute(c);
    const std::vector<k::KvPageBuf> bufs = kv_page_bufs(c);
    // waited: kv_copy_pages reads the pairs right behind, and the in-order queue alone did not order a copy and the
    // next kernel on the B60 (L0 v2)
    q.memcpy(fork_pages_[c], pairs.data(), pairs.size() * 4).wait();
    k::kv_copy_pages(q, bufs, fork_pages_[c], fork_pages_[c] + n, n);
  }
  snap_restore(dst, id);
  for (int c = 0; c < nc_; ++c) fab_.compute(c).wait();  // the pairs live in pageable host memory here
}

bool Model::live_ok(int slot) const {
  if (slot < 0 || slot >= slots()) throw std::invalid_argument("qwen38 model: no such slot");
  const Seq &sq = seqs_[static_cast<size_t>(slot)];
  if (sq.broken || sq.pending || pf_run_has(slot)) return false;
  // a prefill call replays up to 4 pending GDN rows (kSegAccept), as a chain (not a tree's branch)
  return sq.pf_committed || (sq.last_rows <= k::kGdnRows && (sq.last_rows == 0 || sq.path == 0));
}

void Model::kv_trim(int slot, int64_t tokens) {
  if (slot < 0 || slot >= slots()) throw std::invalid_argument("qwen38 model: no such slot");
  kvp_.trim(slot, tokens);
  kv_upload();
}

}  // namespace xenithium::arch::qwen38
