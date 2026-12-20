#include "head.hpp"
#include "layers.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <string>

#include "xenithium/kernels/comm/wire.hpp"

namespace xenithium::arch::deepseek4 {

namespace k = xenithium::kernels;

using bf16 = sycl::ext::oneapi::bfloat16;

// DeepSeek-V4 output_hc head collapse (llama.cpp build_hc_head) + output_norm:
//   flat_norm = rms_norm(flat(res), norm_eps)
//   pre[s]    = sigmoid(dot(hc_fn[s], flat_norm) * hc_scale[0] + hc_base[s]) + hc_eps
//   cur       = sum_s pre[s] * res[s]
//   out       = bf16(rms_norm(cur, norm_eps) * output_norm)
sycl::event launch_hc_head_norm(sycl::queue &q, const k::MhcShape &shape, int rows, const bf16 *res, const bf16 *hc_fn,
                                const float *hc_base, const float *hc_scale, const float *out_norm, bf16 *out) {
  constexpr int kWg = 256;
  const int H = shape.hidden;
  const int W = k::kMhcStreams * H;
  const float eps = shape.eps;
  const float norm_eps = shape.norm_eps;
  return q.parallel_for(sycl::nd_range<1>(static_cast<size_t>(rows) * kWg, kWg), [=](sycl::nd_item<1> it) {
    const int r = static_cast<int>(it.get_group(0));
    const int tid = static_cast<int>(it.get_local_id(0));
    const bf16 *row = res + static_cast<size_t>(r) * static_cast<size_t>(W);

    // 1. RMS norm factor of flat [S * H] and dot(hc_fn[s], flat)
    float ss_flat = 0.0f;
    float dot[k::kMhcStreams] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int i = tid; i < W; i += kWg) {
      const float v = static_cast<float>(row[i]);
      ss_flat += v * v;
      for (int s = 0; s < k::kMhcStreams; ++s) {
        dot[s] += v * static_cast<float>(hc_fn[static_cast<size_t>(s) * static_cast<size_t>(W) + static_cast<size_t>(i)]);
      }
    }
    auto grp = it.get_group();
    ss_flat = sycl::reduce_over_group(grp, ss_flat, sycl::plus<float>());
    const float inv_flat = sycl::rsqrt(ss_flat / static_cast<float>(W) + norm_eps);
    const float sc = hc_scale[0];
    float pre[k::kMhcStreams];
    for (int s = 0; s < k::kMhcStreams; ++s) {
      const float d = sycl::reduce_over_group(grp, dot[s], sycl::plus<float>()) * inv_flat;
      const float x = d * sc + hc_base[s];
      pre[s] = 1.0f / (1.0f + sycl::exp(-x)) + eps;
    }

    // 2. Collapse streams and compute RMS norm factor of collapsed [H]
    float ss_cur = 0.0f;
    for (int j = tid; j < H; j += kWg) {
      float acc = 0.0f;
      for (int s = 0; s < k::kMhcStreams; ++s) {
        acc += pre[s] * static_cast<float>(row[static_cast<size_t>(s) * static_cast<size_t>(H) + static_cast<size_t>(j)]);
      }
      ss_cur += acc * acc;
    }
    ss_cur = sycl::reduce_over_group(grp, ss_cur, sycl::plus<float>());
    const float inv_cur = sycl::rsqrt(ss_cur / static_cast<float>(H) + norm_eps);

    // 3. Apply output_norm and store bf16
    bf16 *dst = out + static_cast<size_t>(r) * static_cast<size_t>(H);
    for (int j = tid; j < H; j += kWg) {
      float acc = 0.0f;
      for (int s = 0; s < k::kMhcStreams; ++s) {
        acc += pre[s] * static_cast<float>(row[static_cast<size_t>(s) * static_cast<size_t>(H) + static_cast<size_t>(j)]);
      }
      dst[j] = bf16(acc * inv_cur * out_norm[j]);
    }
  });
}

Head::Head(Fabric &fab, const load::DenseStore &dense, const Config &cfg, const HashRouteSet &hash)
    : fab_(fab), hidden_(cfg.hidden), streams_(cfg.hc), hash_layers_(cfg.hash_layers), topk_(cfg.topk) {
  const int C = static_cast<int>(fab.size());
  if (C != 2 && C != 4 && C != 8) throw std::runtime_error("deepseek4 head: runs on 2, 4, or 8 cards");
  if (cfg.vocab % (16 * C)) throw std::runtime_error("deepseek4 head: vocab does not split into 16-row tiles per card");
  if (streams_ != k::kMhcStreams) throw std::runtime_error("deepseek4 head: requires 4 mHC streams");
  vpc_ = static_cast<int>(cfg.vocab / C);
  const size_t H = static_cast<size_t>(hidden_), R = static_cast<size_t>(kRows);
  const size_t W = static_cast<size_t>(streams_) * H;
  cards_.resize(static_cast<size_t>(C));
  ev_.resize(static_cast<size_t>(C));
  for (int c = 0; c < C; ++c) {
    const auto &emb = dense.at(c, "token_embd.weight");
    const auto &norm = dense.at(c, "output_norm.weight");
    const auto &hfn = dense.at(c, "output_hc_fn.weight");
    const auto &hbase = dense.at(c, "output_hc_base.weight");
    const auto &hscale = dense.at(c, "output_hc_scale.weight");
    if (emb.bytes != static_cast<size_t>(cfg.vocab) * H * 2 || norm.bytes != H * 4)
      throw std::runtime_error("deepseek4 head: token_embd must be bf16 [vocab][hidden] and output_norm fp32 [hidden]");
    if (hfn.bytes != static_cast<size_t>(streams_) * W * 2 || hbase.bytes != static_cast<size_t>(streams_) * 4 || hscale.bytes != 4)
      throw std::runtime_error("deepseek4 head: unexpected output_hc_* tensor sizes");
    embed_.push_back(reinterpret_cast<const bf16 *>(emb.ptr));
    norm_.push_back(reinterpret_cast<const float *>(norm.ptr));
    hc_fn_.push_back(reinterpret_cast<const bf16 *>(hfn.ptr));
    hc_base_.push_back(reinterpret_cast<const float *>(hbase.ptr));
    hc_scale_.push_back(reinterpret_cast<const float *>(hscale.ptr));
    lm_.push_back(dense.at(c, "output.weight").dense());
    if (lm_.back().n != vpc_ || lm_.back().k != hidden_) throw std::runtime_error("deepseek4 head: output.weight must hold vocab / cards rows per card");

    Card &K = cards_[static_cast<size_t>(c)];
    auto dev = [&](size_t bytes) { return fab.alloc(static_cast<size_t>(c), std::max<size_t>(bytes, 4096)); };
    K.tid2eid = static_cast<int32_t *>(dev(static_cast<size_t>(cfg.vocab) * topk_ * hash_layers_ * sizeof(int32_t)));
    K.selected = static_cast<int32_t *>(dev(R * topk_ * hash_layers_ * sizeof(int32_t)));
    K.res = static_cast<bf16 *>(dev(R * W * 2));
    K.out = static_cast<bf16 *>(dev(R * H * 2));
    K.logits = static_cast<float *>(dev(R * vpc_ * 4));
    K.tokens = static_cast<int32_t *>(dev(k::kPickMaxRows * 4));
    K.scratch = dev(k::pick_scratch_bytes(vpc_));
    K.wire.inbox = static_cast<uint32_t *>(fab.alloc_mailbox(static_cast<size_t>(c), 8192, true));
    K.wire.step = static_cast<int32_t *>(dev(4));
    K.wire.error = static_cast<uint32_t *>(dev(64));
  }
  picks_ = static_cast<int32_t *>(fab.alloc_host(kRows * sizeof(int32_t)));
  static_assert(k::kPickWireWords8 * 4 <= 8192, "the pick inbox holds all three hops' regions");
  const std::vector<uint32_t> empty(2048, k::kMailEmpty);
  for (int c = 0; c < C; ++c) {
    Card &K = cards_[static_cast<size_t>(c)];
    auto &q = fab.compute(static_cast<size_t>(c));
    const size_t entries = static_cast<size_t>(cfg.vocab) * topk_;
    for (size_t l = 0; l < hash.tid2eid.size(); ++l)
      q.memcpy(K.tid2eid + l * entries, hash.tid2eid[l], entries * sizeof(int32_t));
    q.memset(K.res, 0, R * W * 2);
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

Head::~Head() {
  for (size_t c = 0; c < cards_.size(); ++c) fab_.compute(c).wait();
  for (Card &K : cards_)
    for (void *p : {(void *)K.tid2eid, (void *)K.selected, (void *)K.res, (void *)K.out, (void *)K.logits, (void *)K.tokens,
                    K.scratch, (void *)K.wire.inbox, (void *)K.wire.step, (void *)K.wire.error})
      if (p) fab_.release(p);
  fab_.release(picks_);
}

void Head::embed(int c, int rows, const StepRow *meta) {
  if (rows < 1 || rows > kRows) throw std::invalid_argument("deepseek4 head: rows");
  const size_t rank = static_cast<size_t>(c);
  const auto *table = embed_[rank];
  const auto *hash = cards_[rank].tid2eid;
  auto *res = cards_[rank].res;
  auto *selected = cards_[rank].selected;
  const int hidden = hidden_, streams = streams_, topk = topk_, hashes = hash_layers_ * topk_;
  const size_t vocab = cards_.size() * vpc_;
  // A replay can change every token. Gather all hash layers alongside the embedding.
  ev_[rank].embed = fab_.compute(rank).parallel_for(sycl::range<1>(static_cast<size_t>(rows) * hidden), [=](sycl::id<1> id) {
    const int r = static_cast<int>(id[0]) / hidden, j = static_cast<int>(id[0]) % hidden;
    const int token = meta[r].token;
    const bf16 v = table[static_cast<size_t>(token) * hidden + j];
    for (int s = 0; s < streams; ++s) res[(r * streams + s) * hidden + j] = v;
    if (j < hashes) {
      const int l = j / topk, expert_rank = j % topk;
      selected[(l * kRows + r) * topk + expert_rank] = hash[(l * vocab + token) * topk + expert_rank];
    }
  });
}

void Head::final_norm(int rows, const kernels::MhcShape &shape, int first) {
  const size_t offset = static_cast<size_t>(first) * streams_ * hidden_;
  for (size_t c = 0; c < cards_.size(); ++c)
    ev_[c].norm = launch_hc_head_norm(fab_.compute(c), shape, rows, cards_[c].res + offset, hc_fn_[c], hc_base_[c], hc_scale_[c], norm_[c], cards_[c].out);
}

// Only the host reference transfers embeddings and logits across PCIe.
std::vector<float> Head::embedding(int id) {
  std::vector<bf16> x(hidden_);
  fab_.compute(0).memcpy(x.data(), embed_[0] + size_t(id) * hidden_, x.size() * sizeof(bf16)).wait_and_throw();
  return {x.begin(), x.end()};
}

std::vector<float> Head::project_draft(const std::vector<std::vector<float>> &rows) {
  const int n = static_cast<int>(rows.size());
  std::vector<bf16> x;
  x.reserve(rows.size() * hidden_);
  for (const auto &row : rows)
    for (float v : row) x.emplace_back(v);
  std::vector<float> out(rows.size() * cards_.size() * vpc_);
  try {
    for (size_t c = 0; c < cards_.size(); ++c) {
      auto &q = fab_.compute(c);
      q.memcpy(cards_[c].out, x.data(), x.size() * sizeof(bf16));
      k::dense_gemm(q, n, cards_[c].out, lm_[c], cards_[c].logits);
      for (int r = 0; r < n; ++r)
        q.memcpy(out.data() + (r * cards_.size() + c) * vpc_, cards_[c].logits + r * vpc_, vpc_ * sizeof(float));
    }
    wait();
  } catch (...) {
    for (size_t c = 0; c < cards_.size(); ++c) fab_.compute(c).wait();
    throw;
  }
  return out;
}

void Head::lm_pick(int rows) {
  for (size_t c = 0; c < cards_.size(); ++c) ev_[c].lm = k::dense_gemm(fab_.compute(c), rows, cards_[c].out, lm_[c], cards_[c].logits);
  for (size_t c = 0; c < cards_.size(); ++c)
    ev_[c].pick = k::greedy_pick(fab_.compute(c), cards_[c].logits, vpc_, rows, vpc_, static_cast<int>(c) * vpc_, cards_[c].scratch, &cards_[c].wire,
                                 cards_[c].tokens, &ev_[c].chunks);
}

void Head::copy_tokens(int rows) {
  if (rows < 1 || rows > kRows) throw std::invalid_argument("deepseek4 head: pick rows");
  fab_.compute(0).memcpy(picks_, cards_[0].tokens, static_cast<size_t>(rows) * sizeof(int32_t));
  pick_rows_ = rows;
}

void Head::wait() {
  for (size_t c = 0; c < cards_.size(); ++c) fab_.compute(c).wait_and_throw();
}

std::vector<int32_t> Head::tokens(int card, int rows) {
  if (rows < 1 || rows > pick_rows_) throw std::invalid_argument("deepseek4 head: token rows");
  if (card == 0) return {picks_, picks_ + rows};
  std::vector<int32_t> t(static_cast<size_t>(rows));
  fab_.compute(static_cast<size_t>(card)).memcpy(t.data(), cards_[static_cast<size_t>(card)].tokens, t.size() * 4).wait();
  return t;
}

void Head::copy_error(int c, uint32_t *dst) {
  fab_.compute(static_cast<size_t>(c)).memcpy(dst, card(c).wire.error, sizeof(*dst));
}

uint32_t Head::wire_error(int c, uint32_t *capture) {
  uint32_t w[16] = {};
  fab_.compute(static_cast<size_t>(c)).memcpy(w, cards_[static_cast<size_t>(c)].wire.error, sizeof w).wait();
  if (capture) std::memcpy(capture, w + k::kWireCapAt, k::kWireCapWords * 4);
  return w[0];
}

}  // namespace xenithium::arch::deepseek4
