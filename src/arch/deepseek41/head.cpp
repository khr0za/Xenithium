#include "head.hpp"
#include "xenithium/util/env.hpp"

#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <string>

#include "xenithium/kernels/comm/wire.hpp"  // kWireCapAt

namespace xenithium::arch::deepseek41 {

namespace k = xenithium::kernels;

Head::Head(Fabric &fab, const load::DenseStore &dense, const Config &cfg, bool drafter)
    : fab_(fab), hidden_(cfg.hidden), streams_(cfg.hc) {
  const int C = static_cast<int>(fab.size());
  if (C != 2 && C != 4 && C != 8) throw std::runtime_error("deepseek41 head: runs on 2, 4, or 8 cards");
  if (cfg.vocab % (16 * C)) throw std::runtime_error("deepseek41 head: vocab does not split into 16-row tiles per card");
  vpc_ = static_cast<int>(cfg.vocab / C);
  const bool project = cfg.owns(cfg.layers - 1);
  const bool pipeline = cfg.first_layer || cfg.end_layer;
  const size_t H = static_cast<size_t>(hidden_), R = static_cast<size_t>(kRows);
  // The handoff places the lagged FFN mix immediately after the live residual rows.
  const size_t res_bytes = (pipeline ? 2 : 1) * R * (streams_ * H * sizeof(bf16) + (pipeline ? sizeof(k::MhcMix) : 0));
  if (pipeline) lane_stride_ = res_bytes / 2 / sizeof(bf16);
  cards_.resize(static_cast<size_t>(C));
  ev_.resize(static_cast<size_t>(C));
  for (int c = 0; c < C; ++c) {
    if (cfg.owns(0) || drafter) {
      const auto &emb = dense.at(c, "token_embd.weight");
      if (emb.bytes != static_cast<size_t>(cfg.vocab) * H * 2)
        throw std::runtime_error("deepseek41 head: token_embd must be bf16 [vocab][hidden]");
      embed_.push_back(reinterpret_cast<const bf16 *>(emb.ptr));
    }

    Card &K = cards_[static_cast<size_t>(c)];
    auto dev = [&](size_t bytes) { return fab.alloc(static_cast<size_t>(c), std::max<size_t>(bytes, 4096)); };
    K.res = static_cast<bf16 *>(dev(res_bytes));
    K.wire.error = static_cast<uint32_t *>(dev(3 * 64));  // pick, attention and MoE captures, one cache line each
    if (!project) continue;
    const auto &norm = dense.at(c, "output_norm.weight");
    if (norm.bytes != H * 4) throw std::runtime_error("deepseek41 head: output_norm must be fp32 [hidden]");
    norm_.push_back(reinterpret_cast<const float *>(norm.ptr));
    lm_.push_back(dense.at(c, "output.weight").dense());
    if (lm_.back().n != vpc_ || lm_.back().k != hidden_) throw std::runtime_error("deepseek41 head: output.weight must hold vocab / cards rows per card");
    K.out = static_cast<bf16 *>(dev(R * H * 2));
    K.logits = static_cast<float *>(dev(R * vpc_ * 4));
    K.tokens = static_cast<int32_t *>(dev(k::kPickMaxRows * 4));
    const size_t scratch = k::pick_scratch_bytes(vpc_);
    const bool leader = C == 8 && c % 4 == 0;
    K.scratch = dev(scratch + (leader ? R * sizeof(uint64_t) : 0));
    if (leader) K.wire.winning_keys = reinterpret_cast<uint64_t *>(static_cast<char *>(K.scratch) + scratch);
    K.wire.inbox = static_cast<uint32_t *>(fab.alloc_mailbox(static_cast<size_t>(c), 8192, !pipeline));
    K.wire.step = static_cast<int32_t *>(dev(4));
  }
  ids_host_ = static_cast<int32_t *>(fab.alloc_host(4096));
  static_assert(2 * kRows * (sizeof(int32_t) + sizeof(uint64_t)) <= 4096);
  if (C == 8) socket_keys_ = reinterpret_cast<uint64_t *>(ids_host_ + 2 * kRows);
  std::memset(ids_host_, 0, 4096);
  static_assert(k::kPickWireWords8 * 4 <= 8192, "the pick inbox holds all three hops' regions");
  const std::vector<uint32_t> empty(2048, k::kMailEmpty);
  for (int c = 0; c < C; ++c) {
    Card &K = cards_[static_cast<size_t>(c)];
    auto &q = fab.compute(static_cast<size_t>(c));
    // Rows past a step's live rows are read by the GEMMs (row_shape): zero them once, so they stay finite.
    q.memset(K.res, 0, res_bytes);
    q.memset(K.wire.error, 0, 64);
    q.fill(K.wire.error + k::kWireCapAt, k::kWireCapArmed, 1);  // the first timed-out pick's record (comm/wire.hpp)
    if (!project) {
      q.wait();
      continue;
    }
    q.memset(K.out, 0, R * H * 2);
    K.wire.peer_inbox = cards_[static_cast<size_t>(c ^ 1)].wire.inbox;
    if (C >= 4) K.wire.peer2_inbox = cards_[static_cast<size_t>(c ^ 2)].wire.inbox;  // the second hop
    q.memcpy(K.wire.inbox, empty.data(), 8192);
    q.memset(K.wire.step, 0, 4);
    q.wait();
  }
}

Head::~Head() {
  for (size_t c = 0; c < cards_.size(); ++c) fab_.compute(c).wait();
  spark.reset();  // the draft graphs reference the target buffers below
  for (Card &K : cards_)
    for (void *p : {(void *)K.res, (void *)K.out, (void *)K.logits, (void *)K.tokens, K.scratch, (void *)K.wire.inbox, (void *)K.wire.step, (void *)K.wire.error})
      if (p) fab_.release(p);
  if (ids_host_) fab_.release(ids_host_);
}

void Head::set_ids(const int32_t *ids, int rows) {
  if (rows < 1 || rows > kRows) throw std::invalid_argument("deepseek41 head: rows");
  std::memcpy(ids_host_, ids, static_cast<size_t>(rows) * 4);
}

void Head::embed(int rows) {
  for (size_t c = 0; c < cards_.size(); ++c)
    ev_[c].embed = k::embed_gather(fab_.compute(c), embed_[c], ids_host_, rows, hidden_, streams_, res(c));
}

void Head::embed_group(int c, const int32_t *ids, int rows, bf16 *res) {
  ev_[c].embed = k::embed_gather(fab_.compute(c), embed_[c], ids, rows, hidden_, streams_, res);
}

void Head::final_norm(int rows, const kernels::MhcShape &shape, const kernels::MhcMix *const *prev) {
  for (size_t c = 0; c < cards_.size(); ++c) ev_[c].norm = k::mhc_collapse(fab_.compute(c), shape, rows, res(c), prev[c], norm_[c], cards_[c].out);
}

std::vector<float> Head::embedding(int id) const {
  const bf16 *row = embed_.front() + static_cast<size_t>(id) * hidden_;
  return std::vector<float>(row, row + hidden_);
}

void Head::project_draft(const std::vector<std::vector<float>> &rows) {
  // Called after the engine consumed all target logits. Keep the host source
  // alive until all vocabulary shards have read it.
  std::vector<bf16> x;
  x.reserve(rows.size() * hidden_);
  for (const auto &r : rows)
    for (float v : r) x.emplace_back(v);
  try {
    for (size_t c = 0; c < cards_.size(); ++c) {
      auto &q = fab_.compute(c);
      q.memcpy(cards_[c].out, x.data(), x.size() * sizeof(bf16));
      k::dense_gemm(q, static_cast<int>(rows.size()), cards_[c].out, lm_[c], cards_[c].logits);
    }
    wait();
  } catch (...) {
    for (size_t c = 0; c < cards_.size(); ++c) fab_.compute(c).wait();
    throw;
  }
}

void Head::lm_pick(int rows) {
  for (size_t c = 0; c < cards_.size(); ++c) ev_[c].lm = k::dense_gemm(fab_.compute(c), rows, cards_[c].out, lm_[c], cards_[c].logits);
  for (size_t c = 0; c < cards_.size(); ++c)
    ev_[c].pick = k::greedy_pick(fab_.compute(c), cards_[c].logits, vpc_, rows, vpc_, static_cast<int>(c) * vpc_, cards_[c].scratch, &cards_[c].wire,
                                 cards_[c].tokens, &ev_[c].chunks);
  // Keep both ESIMD hops local. Copy the two TP4 winners inside the
  // recorded queues and compare them after the existing wire barrier.
  if (socket_keys_) {
    for (int s = 0; s < 2; ++s)
      fab_.compute(4 * s).memcpy(socket_keys_ + s * kRows, cards_[4 * s].wire.winning_keys, rows * sizeof(uint64_t));
    return;
  }
  // Put the result in a separate range of the pinned ID page. This copy
  // runs inside replay and completes with the wire check.
  fab_.compute(0).memcpy(ids_host_ + kRows, cards_[0].tokens, static_cast<size_t>(rows) * sizeof(int32_t));
}

void Head::wait() {
  for (size_t c = 0; c < cards_.size(); ++c) fab_.compute(c).wait_and_throw();
}

std::vector<int32_t> Head::tokens(int card, int rows) {
  if (socket_keys_) {
    std::vector<int32_t> result(rows);
    for (int r = 0; r < rows; ++r) {
      const auto key = std::max(socket_keys_[r], socket_keys_[kRows + r]);
      result[r] = static_cast<int32_t>(0xfffffffeu - static_cast<uint32_t>(key));
    }
    return result;
  }
  if (card == 0) return {ids_host_ + kRows, ids_host_ + kRows + rows};
  std::vector<int32_t> t(static_cast<size_t>(rows));
  fab_.compute(static_cast<size_t>(card)).memcpy(t.data(), cards_[static_cast<size_t>(card)].tokens, t.size() * 4).wait();
  return t;
}

uint32_t Head::wire_error(int c, uint32_t *capture) {
  uint32_t w[16] = {};
  fab_.compute(static_cast<size_t>(c)).memcpy(w, cards_[static_cast<size_t>(c)].wire.error, sizeof w).wait();
  if (capture) std::memcpy(capture, w + k::kWireCapAt, k::kWireCapWords * 4);
  return w[0];
}

}  // namespace xenithium::arch::deepseek41
