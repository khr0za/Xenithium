// Changed by khr0za.
// Xenithium · core::StepModel adapter over nemochonk::Model.
#pragma once

#include <algorithm>
#include <vector>

#include "xenithium/arch/nemochonk/model.hpp"
#include "xenithium/arch/nemochonk/vision.hpp"
#include "xenithium/core/batch_engine.hpp"

namespace xenithium::arch::nemochonk {

class StepModelAdapter final : public core::StepModel {
 public:
  explicit StepModelAdapter(Model &m) : m_(m) {}
  int slots() const override { return m_.slots(); }
  int64_t capacity() const override { return m_.capacity(); }
  int64_t vocab() const override { return m_.config().vocab; }
  int max_rows() const override { return m_.has_mtp() ? m_.max_verify_rows() : m_.slots(); }
  int seg_rows_max() const override { return m_.has_mtp() ? (1 + m_.mtp_depth()) : 1; }
  int prefill_chunk() const override { return m_.prefill_chunk(); }
  void begin(int slot) override { m_.begin_sequence(slot); }
  int64_t kv_pool_tokens() const override { return m_.kv_pool_tokens(); }
  int64_t kv_free_tokens() const override { return m_.kv_free_tokens(); }
  int64_t kv_held_tokens(int slot) const override { return m_.kv_held_tokens(slot); }
  int kv_page_tokens() const override { return KvExtents::kPage; }
  bool kv_reserve(int slot, int64_t tokens) override { return m_.kv_reserve(slot, tokens); }
  void kv_release(int slot) override { m_.kv_trim(slot, 0); }
  void kv_trim(int slot, int64_t tokens) override { m_.kv_trim(slot, tokens); }
  void prefill(int slot, const int32_t *tokens, int n, int32_t next) override { m_.prefill(slot, tokens, n, next); }
  // --prefill-fair: prompt calls of this many rows in parts of whole blocks while others decode; 0: whole calls of the
  // stall budget.
  void set_long_rows(int rows) { long_rows_ = rows; }
  int prefill_layers() const override { return long_rows_ > 0 ? static_cast<int>(m_.config().blocks.size()) : 0; }
  bool prefill_long_parts() const override { return long_rows_ > 0; }
  int prefill_long_rows() const override { return std::min(prefill_chunk(), long_rows_); }
  void prefill_begin(int slot, const int32_t *tokens, int n, int32_t next) override { m_.prefill_begin(slot, tokens, n, next); }
  bool prefill_advance(int blocks) override { return m_.prefill_advance(blocks); }
  void prefill_abort() override { m_.prefill_abort(); }
  bool prefill_inputs_begin(int, const int32_t *tokens, int n) override { return m_.images() && m_.images()->begin(tokens, n); }
  bool prefill_inputs_advance(double budget_ms) override { return m_.images()->advance(budget_ms); }
  void prefill_inputs_abort() override {
    if (m_.images()) m_.images()->abort();
  }
  bool content_ids(const int32_t *tokens, int64_t n, int32_t *out) const override {
    if (!m_.images()) return false;
    m_.images()->content_ids(tokens, n, out);
    return true;
  }
  int32_t prefill_pick() override { return m_.prefill_pick(); }
  void prefill_logits(std::vector<float> &row) override { m_.prefill_logits(row); }
  void step(const std::vector<int> &slots, const int32_t *tokens) override { m_.step(slots, tokens); }
  void picks(int rows, int32_t *out) override { m_.picks(rows, out); }
  void logits(int rows, std::vector<float> &out) override { m_.logits(rows, out); }
  int cand_tiles() const override { return m_.cand_tiles(); }
  int logits_cands(int rows, int T, std::vector<int32_t> &ids, std::vector<float> &vals) override {
    return m_.logits_cands(rows, T, ids, vals);
  }
  void draft_sampling(int slot, uint64_t key, uint64_t pos, float inv_t) override {
    m_.draft_sampling(slot, key, pos, inv_t);
  }

  bool couples_filtered() const override { return true; }  // its recommended sampling is min_p alone
  int draft_depth(int sequences) const override {
    if (!m_.has_mtp() || sequences <= 0) return 0;
    const int max_per_seq = m_.max_verify_rows() / sequences - 1;
    return max_per_seq > 0 ? std::min(m_.mtp_depth(), max_per_seq) : 0;
  }

  std::vector<int32_t> first_drafts(int slot, int32_t first, int depth, int) override {
    if (!m_.has_mtp()) return {};
    return m_.first_drafts(slot, first, depth);
  }

  void verify(const std::vector<SpecSeg> &segs) override {
    std::vector<Model::VerifySeg> v;
    v.reserve(segs.size());
    for (const auto &s : segs) v.push_back({s.slot, s.tokens, s.rows});
    m_.verify_batch(v);
  }

  std::vector<std::vector<int32_t>> accept(const std::vector<SpecAccept> &a) override {
    std::vector<Model::AcceptSeg> v;
    v.reserve(a.size());
    for (const auto &x : a) v.push_back({x.n, x.next, x.depth});
    return m_.accept_batch(v);
  }

  // Prefix cache: recurrent GDP + MTP hidden snapshots in pinned host RAM; DSA KV in place or D2D-forked.
  int snap_capacity() const override { return m_.snap_capacity(); }
  std::optional<uint64_t> snap_host_bytes() const override {
    if (m_.snap_capacity() <= 0) return std::nullopt;
    return static_cast<uint64_t>(m_.cards()) * static_cast<uint64_t>(m_.snap_card_bytes());
  }
  int snap_save(int slot) override { return m_.snap_save(slot); }
  void snap_restore(int slot, int id) override { m_.snap_restore(slot, id); }
  void snap_fork(int dst, int src, int id) override { m_.snap_fork(dst, src, id); }
  void snap_free(int id) override { m_.snap_free(id); }
  bool snap_live(int slot) const override { return m_.snap_live(slot); }
  void resume(int slot) override { m_.resume(slot); }
  // The KV store takes snapshots at its page boundaries only.
  int snap_align() const override { return m_.store_on() ? static_cast<int>(KvExtents::kPage) : 1; }
  std::optional<StoreShape> store_shape() const override {
    if (!m_.store_on()) return std::nullopt;
    const size_t cards = static_cast<size_t>(m_.cards());
    StoreShape s{.layout = m_.store_layout(), .page_bytes = std::vector<size_t>(cards, 0), .state_bytes = std::vector<size_t>(cards, m_.snap_card_bytes()), .meta_bytes = Model::kSnapMetaBytes};
    s.page_bytes[0] = m_.kv_page_bytes();  // the other cards hold the same rows
    return s;
  }
  std::vector<StoreRun> store_runs(int card, int slot, int page0, int n) const override { return m_.store_runs(card, slot, page0, n); }
  std::function<void()> store_fence(int) override { return m_.store_fence(); }
  void store_read(int, const std::vector<StoreRun> &from, char *to) override { m_.store_read(from, to); }
  void store_write(int, const std::vector<StoreRun> &to, const char *from) override { m_.store_write(to, from); }
  StoreState store_state(int id) override { return m_.snap_bytes_of(id); }
  StoreState store_state_new() override { return m_.snap_new(); }
  void store_state_meta(int id, const std::string &meta) override { m_.snap_set_meta(id, meta); }
  // Keep the W8A8 prefill path when a simultaneous decode splits a large
  // prompt. A tiny final call would switch GEMMs and change its logits.
  int prefill_budget_align() const override {
    const int chunk = m_.prefill_chunk();
    return chunk >= 128 && chunk % 64 == 0 ? 64 : 1;
  }
  bool prefix_strict() const override { return false; }

 private:
  Model &m_;
  int long_rows_ = 0;
};

}  // namespace xenithium::arch::nemochonk
