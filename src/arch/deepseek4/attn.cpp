#include "attn.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>

#include "xenithium/kernels/attention/csa.hpp"

namespace xenithium::arch::deepseek4 {

namespace k = xenithium::kernels;

namespace {

using bf16 = sycl::ext::oneapi::bfloat16;
constexpr int D = k::kCsaLat, W = k::kCsaWin, Rot = k::kCsaRot, Top = k::kQsaTopBlocks;
constexpr int Group = k::kCsaHeadGroup, WG = 128;
constexpr int Pad = k::kDenseRows;

// The last 64 coordinates use adjacent rotary pairs. The same table implements
// inverse RoPE on the output by negating the sine.
inline void rotate(float &a, float &b, const float *cs, int offset, bool inverse = false) {
  const float c = cs[offset], s = inverse ? -cs[offset + Rot / 2] : cs[offset + Rot / 2];
  const float u = a;
  a = u * c - b * s;
  b = u * s + b * c;
}

// Q-A and KV use learned RMS scales. Q-B uses a separate unweighted RMS
// normalization for every head. The LID queries only rotate.
template <class T>
void normalize(sycl::queue &q, const float *src, T *dst, int rows, int width, const float *norm, float eps, const float *cs) {
  q.parallel_for(sycl::nd_range<1>(static_cast<size_t>(rows) * WG, WG), [=](sycl::nd_item<1> it) {
    const int i = static_cast<int>(it.get_local_id(0)), base = static_cast<int>(it.get_group(0)) * width;
    float scale = 1.f;
    if (eps > 0) {
      float sum = 0.f;
      for (int d = i; d < width; d += WG) {
        const float v = src[base + d];
        sum += v * v;
      }
      scale = sycl::rsqrt(sycl::reduce_over_group(it.get_group(), sum, sycl::plus<float>()) / width + eps);
    }
    for (int d = 2 * i; d < width; d += 2 * WG) {
      float a = src[base + d] * scale, b = src[base + d + 1] * scale;
      if (norm) {
        a *= norm[d];
        b *= norm[d + 1];
      }
      if (cs && d >= width - Rot) rotate(a, b, cs, (d - width + Rot) / 2);
      dst[base + d] = T(a);
      dst[base + d + 1] = T(b);
    }
  });
}

}  // namespace

DeviceAttn::DeviceAttn(sycl::queue &q, const load::DenseStore &dense, const Config &cfg, int cards, int card, int capacity,
                       const std::function<void *(size_t)> &alloc)
    : capacity_(capacity), heads_(cfg.heads / cards), groups_(cfg.o_groups / cards), rank_(cfg.q_rank), o_rank_(cfg.o_rank),
      hidden_(cfg.hidden), eps_(static_cast<float>(cfg.rms_eps)) {
  if (capacity < 1 || capacity > k::kQsaMaxTokens || cfg.heads % (cards * Group) || groups_ < 1 || groups_ > Pad ||
      cfg.head_dim != D || cfg.window != W || cfg.idx_heads != kIdxHeads || cfg.idx_dim != kIdxDim || cfg.idx_topk != Top)
    throw std::invalid_argument("deepseek4 attention: invalid context, indexer or TP head split");
  auto f32 = [&](size_t n) { return static_cast<float *>(alloc(n * sizeof(float))); };
  auto bf = [&](size_t n) { return static_cast<bf16 *>(alloc(n * sizeof(bf16))); };
  auto table = [&](const k::CsaRope &rope) {
    const auto t = k::csa_rope_table(rope, capacity);
    float *ptr = f32(t.size());
    q.memcpy(ptr, t.data(), t.size() * sizeof(float)).wait_and_throw();
    return ptr;
  };
  const float *plain = table(cfg.rope_plain()), *comp = table(cfg.rope_comp());

  layers_.resize(cfg.layers);
  for (int l = 0; l < cfg.layers; ++l) {
    auto mat = [&](const std::string &key, int n, int width) {
      const auto name = block_name(l, key + ".weight");
      const auto w = dense.at(card, name).dense();
      if (!w.valid() || w.n != n || w.k != width)
        throw std::runtime_error("deepseek4 attention: wrong matrix shape for " + name);
      return w;
    };
    auto raw = [&](const std::string &key, size_t count) {
      const auto name = block_name(l, key + ".weight");
      const auto &t = dense.at(card, name);
      if (t.store != model::DenseSpec::Store::raw || t.bytes != count * sizeof(float))
        throw std::runtime_error("deepseek4 attention: expected raw F32 for " + name);
      return reinterpret_cast<const float *>(t.ptr);
    };
    Layer &w = layers_[l];
    w.ratio = cfg.ratio_of(l);
    w.rope = w.ratio ? comp : plain;
    w.qa = mat("attn_q_a", rank_, hidden_);
    w.kv = mat("attn_kv", D, hidden_);
    w.qb = mat("attn_q_b", heads_ * D, rank_);
    w.oa = mat("attn_output_a", groups_ * o_rank_, Group * D);
    w.ob = mat("attn_output_b", hidden_, groups_ * o_rank_);
    w.qn = raw("attn_q_a_norm", rank_);
    w.kvn = raw("attn_kv_a_norm", D);
    w.sinks = raw("attn_sinks", cfg.heads) + card * heads_;
    w.window = bf(W * D);
    if (!w.ratio) continue;

    const bool overlap = w.ratio == kCsaRatio;
    auto compressor = [&](Compressor &c, const std::string &prefix, int dim) {
      const int width = overlap ? dim * 2 : dim;
      c.kv = mat(prefix + "_kv", width, hidden_);
      c.gate = mat(prefix + "_gate", width, hidden_);
      c.ape = raw(prefix + "_ape", w.ratio * width);
      c.norm = raw(prefix + "_norm", dim);
      const int slots = overlap ? 2 * w.ratio : w.ratio;
      c.values = f32(slots * width);
      c.scores = f32(slots * width);
      if (capacity >= w.ratio) c.rows = bf(static_cast<size_t>(capacity / w.ratio) * dim);
    };
    compressor(w.attn, "attn_compressor", D);
    if (overlap) {
      compressor(w.indexer, "indexer_compressor", kIdxDim);
      w.iqb = mat("indexer.attn_q_b", kIdxHeads * kIdxDim, rank_);
      w.proj = mat("indexer.proj", kIdxHeads, hidden_);
    }
  }

  qr_ = bf(Pad * rank_);
  query_ = f32(Pad * heads_ * D);
  value_ = f32(Pad * std::max(rank_, 2 * D));
  gate_ = f32(Pad * 2 * D);
  iq_ = f32(Pad * kIdxHeads * kIdxDim);
  iw_ = f32(Pad * kIdxHeads);
  logits_ = f32(heads_ * (W + std::max(Top, capacity / kHcaRatio)));
  attended_ = bf(Pad * Group * D);
  oa_ = bf(Pad * groups_ * o_rank_);
  partial_ = f32(Pad * std::max(hidden_, groups_ * o_rank_));

  if (capacity / kCsaRatio > Top) {
    auto ids = [&](size_t n) { return static_cast<int32_t *>(alloc(n * sizeof(int32_t))); };
    top_.score = static_cast<uint32_t *>(alloc((capacity / kCsaRatio) * sizeof(uint32_t)));
    top_.nblk = ids(1);
    top_.sel = ids(Top);
    top_.sel_n = ids(1);
    top_.cand_key = static_cast<uint32_t *>(alloc(k::kQsaMaxChunks * Top * sizeof(uint32_t)));
    top_.cand_id = ids(k::kQsaMaxChunks * Top);
    top_.cand_n = ids(k::kQsaMaxChunks);
  }
}
