#include "head.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <string>

#include "xenithium/kernels/comm/wire.hpp"

namespace xenithium::arch::deepseek4 {

namespace k = xenithium::kernels;

namespace {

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

}  // namespace

Head::Head(Fabric &fab, const load::DenseStore &dense, const Config &cfg)
    : fab_(fab), hidden_(cfg.hidden), streams_(cfg.hc) {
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
    K.res = static_cast<bf16 *>(dev(R * W * 2));
    K.out = static_cast<bf16 *>(dev(R * H * 2));
    K.logits = static_cast<float *>(dev(R * vpc_ * 4));
    K.tokens = static_cast<int32_t *>(dev(k::kPickMaxRows * 4));
    K.scratch = dev(k::pick_scratch_bytes(vpc_));
    K.wire.inbox = static_cast<uint32_t *>(fab.alloc_mailbox(static_cast<size_t>(c), 8192, true));
    K.wire.step = static_cast<int32_t *>(dev(4));
    K.wire.error = static_cast<uint32_t *>(dev(64));
  }
  ids_host_ = static_cast<int32_t *>(fab.alloc_host(4096));
  std::memset(ids_host_, 0, 4096);
  static_assert(k::kPickWireWords8 * 4 <= 8192, "the pick inbox holds all three hops' regions");
  const std::vector<uint32_t> empty(2048, k::kMailEmpty);
  for (int c = 0; c < C; ++c) {
    Card &K = cards_[static_cast<size_t>(c)];
    auto &q = fab.compute(static_cast<size_t>(c));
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
    for (void *p : {(void *)K.res, (void *)K.out, (void *)K.logits, (void *)K.tokens, K.scratch, (void *)K.wire.inbox, (void *)K.wire.step, (void *)K.wire.error})
      if (p) fab_.release(p);
  if (ids_host_) fab_.release(ids_host_);
}

void Head::set_ids(const int32_t *ids, int rows) {
  if (rows < 1 || rows > kRows) throw std::invalid_argument("deepseek4 head: rows");
  for (size_t c = 0; c < cards_.size(); ++c) fab_.compute(c).wait();
  std::memcpy(ids_host_, ids, static_cast<size_t>(rows) * 4);
}

void Head::embed(int rows) {
  for (size_t c = 0; c < cards_.size(); ++c)
    ev_[c].embed = k::embed_gather(fab_.compute(c), embed_[c], ids_host_, rows, hidden_, streams_, cards_[c].res);
}

void Head::final_norm(int rows, const kernels::MhcShape &shape) {
  for (size_t c = 0; c < cards_.size(); ++c)
    ev_[c].norm = launch_hc_head_norm(fab_.compute(c), shape, rows, cards_[c].res, hc_fn_[c], hc_base_[c], hc_scale_[c], norm_[c], cards_[c].out);
}

void Head::lm_pick(int rows) {
  for (size_t c = 0; c < cards_.size(); ++c) ev_[c].lm = k::dense_gemm(fab_.compute(c), rows, cards_[c].out, lm_[c], cards_[c].logits);
  for (size_t c = 0; c < cards_.size(); ++c)
    ev_[c].pick = k::greedy_pick(fab_.compute(c), cards_[c].logits, vpc_, rows, vpc_, static_cast<int>(c) * vpc_, cards_[c].scratch, &cards_[c].wire,
                                 cards_[c].tokens, &ev_[c].chunks);
}

void Head::wait() {
  for (size_t c = 0; c < cards_.size(); ++c) fab_.compute(c).wait_and_throw();
}

std::vector<int32_t> Head::tokens(int card, int rows) {
  if (rows != 1) throw std::invalid_argument("deepseek4 head: tokens requires one row");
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

}  // namespace xenithium::arch::deepseek4
