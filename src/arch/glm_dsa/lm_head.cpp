#include "lm_head.hpp"

#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <string>

#include "layers.hpp"
#include "xenithium/kernels/comm/wire.hpp"

namespace xenithium::arch::glm_dsa {

namespace k = xenithium::kernels;

LmHead::LmHead(Fabric &fab, const load::DenseStore &dense, const Config &cfg) : fab_(fab), hidden_(cfg.hidden) {
  const int C = static_cast<int>(fab.size());
  if (C != 2 && C != 4 && C != 8) throw std::runtime_error("glm_dsa lm_head: runs on 2, 4, or 8 cards");
  if (cfg.vocab % (16 * C)) throw std::runtime_error("glm_dsa lm_head: vocab does not split into 16-row tiles per card");
  vpc_ = static_cast<int>(cfg.vocab / C);
  const size_t H = static_cast<size_t>(hidden_), R = static_cast<size_t>(kRows);
  cards_.resize(static_cast<size_t>(C));
  for (int c = 0; c < C; ++c) {
    const auto &emb = dense.at(c, "token_embd.weight");
    const auto &norm = dense.at(c, "output_norm.weight");
    if (emb.bytes != static_cast<size_t>(cfg.vocab) * H * 2 || norm.bytes != H * 4)
      throw std::runtime_error("glm_dsa lm_head: token_embd must be bf16 [vocab][hidden] and output_norm fp32 [hidden]");
    embed_.push_back(reinterpret_cast<const bf16 *>(emb.ptr));
    norm_.push_back(reinterpret_cast<const float *>(norm.ptr));
    lm_.push_back(dense.at(c, "output.weight").dense());
    if (lm_.back().n != vpc_ || lm_.back().k != hidden_)
      throw std::runtime_error("glm_dsa lm_head: output.weight must hold vocab / cards rows per card");

    Card &K = cards_[static_cast<size_t>(c)];
    auto dev = [&](size_t bytes) { return fab.alloc(static_cast<size_t>(c), std::max<size_t>(bytes, 4096)); };
    K.res = static_cast<bf16 *>(dev(R * H * 2));
    K.out = static_cast<bf16 *>(dev(R * H * 2));
    K.logits = static_cast<float *>(dev(R * static_cast<size_t>(vpc_) * 4));
    K.tokens = static_cast<int32_t *>(dev(k::kPickMaxRows * 4));
    K.scratch = dev(k::pick_scratch_bytes(vpc_));
    K.wire.inbox = static_cast<uint32_t *>(fab.alloc_mailbox(static_cast<size_t>(c), 8192, true));
    K.wire.step = static_cast<int32_t *>(dev(4));
    K.wire.error = static_cast<uint32_t *>(dev(64));
  }
  ids_host_ = static_cast<int32_t *>(fab.alloc_host(4096));
  std::memset(ids_host_, 0, 4096);
  static_assert(k::kPickWireWords8 * 4 <= 8192, "pick inbox holds all 3 TP8 hops");
  const std::vector<uint32_t> empty(2048, k::kMailEmpty);
  for (int c = 0; c < C; ++c) {
    Card &K = cards_[static_cast<size_t>(c)];
    auto &q = fab.compute(static_cast<size_t>(c));
    q.memset(K.res, 0, R * H * 2);
    q.memset(K.out, 0, R * H * 2);
    K.wire.peer_inbox = cards_[static_cast<size_t>(c ^ 1)].wire.inbox;
    if (C >= 4) K.wire.peer2_inbox = cards_[static_cast<size_t>(c ^ 2)].wire.inbox;
    if (C == 8) K.wire.peer3_inbox = cards_[static_cast<size_t>(c ^ 4)].wire.inbox;
    q.memcpy(K.wire.inbox, empty.data(), 8192);
    q.memset(K.wire.step, 0, 4);
    q.memset(K.wire.error, 0, 64);
    q.fill(K.wire.error + k::kWireCapAt, k::kWireCapArmed, 1);
    q.wait();
  }
}

LmHead::~LmHead() {
  for (size_t c = 0; c < cards_.size(); ++c) fab_.compute(c).wait();
  for (Card &K : cards_)
    for (void *p : {(void *)K.res, (void *)K.out, (void *)K.logits, (void *)K.tokens, K.scratch, (void *)K.wire.inbox,
                    (void *)K.wire.step, (void *)K.wire.error})
      if (p) fab_.release(p);
  if (ids_host_) fab_.release(ids_host_);
}

void LmHead::set_ids(const int32_t *ids, int rows) {
  if (rows < 1 || rows > kRows) throw std::invalid_argument("glm_dsa lm_head: rows out of range");
  for (size_t c = 0; c < cards_.size(); ++c) fab_.compute(c).wait();
  std::memcpy(ids_host_, ids, static_cast<size_t>(rows) * 4);
}

void LmHead::embed(int rows) {
  for (size_t c = 0; c < cards_.size(); ++c)
    k::embed_gather(fab_.compute(c), embed_[c], ids_host_, rows, hidden_, 1, cards_[c].res);
}

void LmHead::final_norm(int rows, float eps) {
  for (size_t c = 0; c < cards_.size(); ++c)
    rms_norm_f32(fab_.compute(c), rows, hidden_, cards_[c].res, nullptr, norm_[c], eps, cards_[c].out);
}

void LmHead::lm_pick(int rows) {
  for (size_t c = 0; c < cards_.size(); ++c) k::dense_gemm(fab_.compute(c), rows, cards_[c].out, lm_[c], cards_[c].logits);
  for (size_t c = 0; c < cards_.size(); ++c)
    k::greedy_pick(fab_.compute(c), cards_[c].logits, vpc_, rows, vpc_, static_cast<int>(c) * vpc_, cards_[c].scratch,
                   &cards_[c].wire, cards_[c].tokens, nullptr);
}

void LmHead::wait() {
  for (size_t c = 0; c < cards_.size(); ++c) fab_.compute(c).wait_and_throw();
}

std::vector<int32_t> LmHead::tokens(int card, int rows) {
  std::vector<int32_t> t(static_cast<size_t>(rows));
  fab_.compute(static_cast<size_t>(card)).memcpy(t.data(), cards_[static_cast<size_t>(card)].tokens, t.size() * 4).wait();
  return t;
}

uint32_t LmHead::wire_error(int c, uint32_t *capture) {
  uint32_t w[16] = {};
  fab_.compute(static_cast<size_t>(c)).memcpy(w, cards_[static_cast<size_t>(c)].wire.error, sizeof w).wait();
  if (capture) std::memcpy(capture, w + k::kWireCapAt, k::kWireCapWords * 4);
  return w[0];
}

}  // namespace xenithium::arch::glm_dsa
