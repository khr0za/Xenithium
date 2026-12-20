#include "head.hpp"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>

#include "xenithium/kernels/comm/wire.hpp"  // kWireCapAt
#include "xenithium/kernels/residual/mhc.hpp"
#include "xenithium/util/env.hpp"

namespace xenithium::arch::glm53 {

namespace k = xenithium::kernels;

namespace {

// XEN_HEAD_FUSE (default 1): the decode step's terminal mhc_post and the head's mean / norm run as one launch
// (post_norm; the same bits in the streams and in `out`). 0 = the two launches. 4 streams only.
bool head_fuse() { return util::env_unless_zero("XEN_HEAD_FUSE"); }

}  // namespace

Head::Head(Fabric &fab, const load::DenseStore &dense, const Config &cfg)
    : fab_(fab), hidden_(cfg.hidden), streams_(cfg.hc), eps_(static_cast<float>(cfg.rms_eps)), fuse_(cfg.hc == k::kMhcStreams && head_fuse()) {
  const int C = static_cast<int>(fab.size());
  if (C != 2 && C != 4 && C != 8) throw std::runtime_error("glm53 head: runs on 2, 4, or 8 cards");
  if (cfg.vocab % (16 * C)) throw std::runtime_error("glm53 head: vocab does not split into 16-row tiles per card");
  vpc_ = static_cast<int>(cfg.vocab / C);
  const size_t H = static_cast<size_t>(hidden_), R = static_cast<size_t>(kRows);
  cards_.resize(static_cast<size_t>(C));
  ev_.resize(static_cast<size_t>(C));
  for (int c = 0; c < C; ++c) {
    const auto &emb = dense.at(c, "token_embd.weight");
    const auto &norm = dense.at(c, "output_norm.weight");
    if (emb.bytes != static_cast<size_t>(cfg.vocab) * H * 2 || norm.bytes != H * 4)
      throw std::runtime_error("glm53 head: token_embd must be bf16 [vocab][hidden] and output_norm fp32 [hidden] (raw)");
    embed_.push_back(reinterpret_cast<const bf16 *>(emb.ptr));
    norm_.push_back(reinterpret_cast<const float *>(norm.ptr));
    lm_.push_back(dense.at(c, "output.weight").dense());
    if (lm_.back().n != vpc_ || lm_.back().k != hidden_) throw std::runtime_error("glm53 head: output.weight must hold vocab / cards rows per card");

    Card &K = cards_[static_cast<size_t>(c)];
    auto dev = [&](size_t bytes) { return fab.alloc(static_cast<size_t>(c), std::max<size_t>(bytes, 4096)); };
    K.res = static_cast<bf16 *>(dev(R * streams_ * H * 2));
    K.out = static_cast<bf16 *>(dev(R * H * 2));
    K.logits = static_cast<float *>(dev(R * vpc_ * 4));
    K.tokens = static_cast<int32_t *>(dev(k::kPickMaxRows * 4));
    K.scratch = dev(k::pick_scratch_bytes(vpc_));
    K.wire.inbox = static_cast<uint32_t *>(fab.alloc_mailbox(static_cast<size_t>(c), 8192, true));
    K.wire.step = static_cast<int32_t *>(dev(4));
    K.wire.error = static_cast<uint32_t *>(dev(64));  // the error word and the capture record (16 words)
  }
  ids_host_ = static_cast<int32_t *>(fab.alloc_host(4096));
  std::memset(ids_host_, 0, 4096);
  static_assert(k::kPickWireWords8 * 4 <= 8192, "the pick inbox holds all three hops' regions");
  const std::vector<uint32_t> empty(2048, k::kMailEmpty);
  for (int c = 0; c < C; ++c) {
    Card &K = cards_[static_cast<size_t>(c)];
    auto &q = fab.compute(static_cast<size_t>(c));
    // Rows past a step's live rows are read by the GEMMs (row_shape): zero them once, so they stay finite.
    q.memset(K.res, 0, R * streams_ * H * 2);
    q.memset(K.out, 0, R * H * 2);
    K.wire.peer_inbox = cards_[static_cast<size_t>(c ^ 1)].wire.inbox;
    if (C >= 4) K.wire.peer2_inbox = cards_[static_cast<size_t>(c ^ 2)].wire.inbox;  // the second hop
    if (C == 8) K.wire.peer3_inbox = cards_[static_cast<size_t>(c ^ 4)].wire.inbox;  // the third hop
    q.memcpy(K.wire.inbox, empty.data(), 8192);
    q.memset(K.wire.step, 0, 4);
    q.memset(K.wire.error, 0, 64);
    q.fill(K.wire.error + k::kWireCapAt, k::kWireCapArmed, 1);  // the first timed-out pick's record (comm/wire.hpp)
    q.wait();
  }
}

Head::~Head() {
  for (size_t c = 0; c < cards_.size(); ++c) fab_.compute(c).wait();
  for (Card &K : cards_)
    for (void *p : {(void *)K.res, (void *)K.out, (void *)K.logits, (void *)K.tokens, K.scratch, (void *)K.wire.inbox, (void *)K.wire.step, (void *)K.wire.error})
      if (p) fab_.release(p);
  if (ids_host_) fab_.release(ids_host_);
}

void Head::set_ids(const int32_t *ids, int rows) {
  if (rows < 1 || rows > kRows) throw std::invalid_argument("glm53 head: rows");
  for (size_t c = 0; c < cards_.size(); ++c) fab_.compute(c).wait();
  std::memcpy(ids_host_, ids, static_cast<size_t>(rows) * 4);
}

void Head::embed(int rows) {
  for (size_t c = 0; c < cards_.size(); ++c)
    ev_[c].embed = k::embed_gather(fab_.compute(c), embed_[c], ids_host_, rows, hidden_, streams_, cards_[c].res);
}

void Head::final_norm(int rows) {
  for (size_t c = 0; c < cards_.size(); ++c)
    ev_[c].norm = k::mhc_mean_norm(fab_.compute(c), rows, hidden_, streams_, cards_[c].res, norm_[c], eps_, cards_[c].out);
}

void Head::post_norm(int c, int rows, const bf16 *block, const k::MhcMix *mix) {
  const size_t i = static_cast<size_t>(c);
  ev_[i].norm = k::mhc_post_mean_norm(fab_.compute(i), rows, hidden_, streams_, cards_[i].res, block, mix, norm_[i], eps_, cards_[i].out);
}

void Head::lm_pick(int rows) {
  for (size_t c = 0; c < cards_.size(); ++c) ev_[c].lm = k::dense_gemm(fab_.compute(c), rows, cards_[c].out, lm_[c], cards_[c].logits);
  for (size_t c = 0; c < cards_.size(); ++c)
    ev_[c].pick = k::greedy_pick(fab_.compute(c), cards_[c].logits, vpc_, rows, vpc_, static_cast<int>(c) * vpc_, cards_[c].scratch, &cards_[c].wire,
                                 cards_[c].tokens, &ev_[c].chunks);
}

// The 1-row GEMM reads row_shape(1) = 4 rows from `row`: they must be rows of `out`.
void Head::lm_pick_row(int row, int tok) {
  if (row < 0 || row + k::row_shape(1) > kRows || tok < 0 || tok >= k::kPickMaxRows) throw std::invalid_argument("glm53 head: lm_pick_row row / tok");
  for (size_t c = 0; c < cards_.size(); ++c)
    ev_[c].lm = k::dense_gemm(fab_.compute(c), 1, cards_[c].out + static_cast<size_t>(row) * hidden_, lm_[c], cards_[c].logits);
  for (size_t c = 0; c < cards_.size(); ++c)
    ev_[c].pick = k::greedy_pick(fab_.compute(c), cards_[c].logits, vpc_, 1, vpc_, static_cast<int>(c) * vpc_, cards_[c].scratch, &cards_[c].wire,
                                 cards_[c].tokens + tok, &ev_[c].chunks);
}

void Head::wait() {
  for (size_t c = 0; c < cards_.size(); ++c) fab_.compute(c).wait_and_throw();
}

std::vector<int32_t> Head::tokens(int card, int rows) {
  std::vector<int32_t> t(static_cast<size_t>(rows));
  fab_.compute(static_cast<size_t>(card)).memcpy(t.data(), cards_[static_cast<size_t>(card)].tokens, t.size() * 4).wait();
  return t;
}

uint32_t Head::wire_error(int c, uint32_t *capture) {
  uint32_t e = 0;
  fab_.compute(static_cast<size_t>(c)).memcpy(&e, cards_[static_cast<size_t>(c)].wire.error, 4).wait();
  if (capture)
    fab_.compute(static_cast<size_t>(c)).memcpy(capture, cards_[static_cast<size_t>(c)].wire.error + k::kWireCapAt, k::kWireCapWords * 4).wait();
  return e;
}

}  // namespace xenithium::arch::glm53
