#include "attn.hpp"

#include <algorithm>
#include <cmath>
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
      // Each lane reads the same pairs it writes. Q-B normalizes in place.
      for (int d = 2 * i; d < width; d += 2 * WG) {
        const float a = src[base + d], b = src[base + d + 1];
        sum += a * a + b * b;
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

// llama.cpp rotates both indexer operands after RoPE. Keep the butterfly in
// float until the final write so that key rounding takes place in this basis.
template <class T>
void index_rotate(sycl::queue &q, const float *src, T *dst, int rows) {
  constexpr int half = kIdxDim / 2;
  const float scale = 1.f / std::sqrt(float(kIdxDim));
  q.submit([&](sycl::handler &h) {
    sycl::local_accessor<float, 1> x(sycl::range<1>(kIdxDim), h);
    h.parallel_for(sycl::nd_range<1>(static_cast<size_t>(rows) * half, half), [=](sycl::nd_item<1> it) {
      const int lane = static_cast<int>(it.get_local_id(0)), base = static_cast<int>(it.get_group(0)) * kIdxDim;
      x[lane] = src[base + lane];
      x[lane + half] = src[base + lane + half];
      for (int stride = 1; stride <= half; stride *= 2) {
        it.barrier(sycl::access::fence_space::local_space);
        const int i = 2 * lane - (lane & (stride - 1));
        const float a = x[i], b = x[i + stride];
        x[i] = a + b;
        x[i + stride] = a - b;
      }
      // Last stage writes this lane's two outputs.
      dst[base + lane] = T(x[lane] * scale);
      dst[base + lane + half] = T(x[lane + half] * scale);
    });
  });
}

}  // namespace

DeviceAttn::DeviceAttn(sycl::queue &q, const load::DenseStore &dense, const Config &cfg, int cards, int card, int capacity,
                       const std::function<void *(size_t)> &alloc)
    : capacity_(capacity), rank_(cfg.q_rank), o_rank_(cfg.o_rank), hidden_(cfg.hidden), eps_(static_cast<float>(cfg.rms_eps)) {
  if ((cards != 2 && cards != 4 && cards != 8) || card < 0 || card >= cards)
    throw std::invalid_argument("deepseek4 attention: invalid TP rank");
  heads_ = cfg.heads / cards;
  groups_ = cfg.o_groups / cards;
  if (capacity < 1 || capacity > k::kQsaMaxTokens || cfg.heads % (cards * Group) || groups_ < 1 || groups_ > Pad ||
      groups_ * Group != heads_ ||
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

void DeviceAttn::compress(sycl::queue &q, const Layer &l, const Compressor &c, int pos, int dim, const bf16 *x) {
  const int ratio = l.ratio;
  const bool overlap = ratio == kCsaRatio;
  const int width = c.kv.n, slots = overlap ? 2 * ratio : ratio;
  float *v = value_, *s = gate_, *values = c.values, *scores = c.scores;
  const float *ape = c.ape + (pos % ratio) * width;
  k::dense_gemm(q, 1, x, c.kv, v);
  k::dense_gemm(q, 1, x, c.gate, s);
  q.parallel_for(sycl::range<1>(width), [=](sycl::id<1> i) {
    const int d = static_cast<int>(i[0]), row = (pos % slots) * width;
    values[row + d] = v[d];
    scores[row + d] = s[d] + ape[d];
  });
  if ((pos + 1) % ratio) return;

  // CSA and LID attend to the previous block's first half and the current
  // block's second half. Missing history has zero probability. HCA instead
  // uses one complete 128-token block, with no overlap.
  const int start = pos + 1 - ratio;
  const int first = overlap && start ? -ratio : 0;
  q.parallel_for(sycl::range<1>(dim), [=](sycl::id<1> i) {
    const int d = static_cast<int>(i[0]);
    auto at = [=](int j) { return ((start + j) % slots) * width + (overlap && j >= 0 ? dim : 0) + d; };
    float mx = scores[at(first)];
    for (int j = first + 1; j < ratio; ++j) mx = sycl::fmax(mx, scores[at(j)]);
    float mass = 0.f, sum = 0.f;
    for (int j = first; j < ratio; ++j) {
      const int a = at(j);
      const float weight = sycl::exp(scores[a] - mx);
      mass += weight;
      sum += weight * values[a];
    }
    v[d] = sum / mass;
  });
  bf16 *dst = c.rows + (pos / ratio) * dim;
  if (dim == kIdxDim) {
    normalize(q, v, v, 1, dim, c.norm, eps_, l.rope + start * Rot);
    index_rotate(q, v, dst, 1);
  } else {
    normalize(q, v, dst, 1, dim, c.norm, eps_, l.rope + start * Rot);
  }
}

// The Lightning Indexer ranks all complete CSA blocks.
void DeviceAttn::select(sycl::queue &q, const Layer &l, int pos, const bf16 *x) {
  const int n = (pos + 1) / kCsaRatio;
  if (n <= Top) return;
  float *iq = iq_, *iw = iw_;
  k::dense_gemm(q, 1, qr_, l.iqb, iq);
  normalize(q, iq, iq, kIdxHeads, kIdxDim, nullptr, 0.f, l.rope + pos * Rot);
  index_rotate(q, iq, iq, kIdxHeads);
  k::dense_gemm(q, 1, x, l.proj, iw);
  const float scale = 1.f / std::sqrt(static_cast<float>(kIdxDim * kIdxHeads));
  const bf16 *keys = l.indexer.rows;
  uint32_t *score = top_.score;
  int32_t *count = top_.nblk;
  q.parallel_for(sycl::nd_range<1>(static_cast<size_t>(n) * WG, WG), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
    const int row = static_cast<int>(it.get_group(0));
    const auto sg = it.get_sub_group();
    const int lane = static_cast<int>(sg.get_local_linear_id());
    float key[kIdxDim / 16];
    for (int j = 0; j < kIdxDim / 16; ++j) key[j] = float(keys[row * kIdxDim + 16 * j + lane]);
    float total = 0.f;
    for (int h = static_cast<int>(sg.get_group_linear_id()); h < kIdxHeads; h += WG / 16) {
      float dot = 0.f;
      for (int j = 0; j < kIdxDim / 16; ++j) dot += iq[h * kIdxDim + 16 * j + lane] * key[j];
      dot = sycl::reduce_over_group(sg, dot, sycl::plus<float>());
      total += sycl::fmax(dot, 0.f) * (iw[h] * scale);
    }
    total = sycl::reduce_over_group(it.get_group(), lane == 0 ? total : 0.f, sycl::plus<float>());
    if (it.get_local_id(0) == 0) {
      // Projection weights can be negative. Transform the sign as in CSA
      // before passing scores to the unsigned radix selector.
      const uint32_t bits = sycl::bit_cast<uint32_t>(total);
      score[row] = (bits & 0x80000000u) ? ~bits : bits | 0x80000000u;
      if (row == 0) *count = n;
    }
  });
  k::qsa_select(q, 1, score, n, count, n, top_);
}

void DeviceAttn::attend(sycl::queue &q, const Layer &l, int pos) {
  const int raw = std::min(pos + 1, W);
  const int blocks = l.ratio ? (pos + 1) / l.ratio : 0;
  const bool indexed = l.ratio == kCsaRatio && blocks > Top;
  const int n = raw + (indexed ? Top : blocks);
  const auto key = [window = l.window, rows = l.attn.rows, ids = top_.sel, raw, pos, indexed](int i) {
    if (i < raw) return window + ((pos + 1 - raw + i) % W) * D;
    const int row = indexed ? ids[i - raw] : i - raw;
    return rows + row * D;
  };
  const float scale = 1.f / std::sqrt(static_cast<float>(D));
  const float *query = query_, *sinks = l.sinks, *cs = l.rope + pos * Rot;
  float *prob = logits_;
  const size_t heads = heads_;
  q.parallel_for(sycl::nd_range<1>(heads * n * WG, WG), [=](sycl::nd_item<1> it) {
    const int k = static_cast<int>(it.get_group(0)), h = k / n;
    const bf16 *kv = key(k % n);
    float sum = 0.f;
    for (int d = static_cast<int>(it.get_local_id(0)); d < D; d += WG) sum += query[h * D + d] * float(kv[d]);
    sum = sycl::reduce_over_group(it.get_group(), sum, sycl::plus<float>());
    if (it.get_local_id(0) == 0) prob[k] = sum * scale;
  });
  // The learned sink contributes to the denominator only.
  q.parallel_for(sycl::nd_range<1>(heads * WG, WG), [=](sycl::nd_item<1> it) {
    const int h = static_cast<int>(it.get_group(0)), i = static_cast<int>(it.get_local_id(0));
    float *p = prob + h * n;
    float mx = sinks[h];
    for (int j = i; j < n; j += WG) mx = sycl::fmax(mx, p[j]);
    mx = sycl::reduce_over_group(it.get_group(), mx, sycl::maximum<float>());
    float sum = 0.f;
    for (int j = i; j < n; j += WG) {
      p[j] = sycl::exp(p[j] - mx);
      sum += p[j];
    }
    const float denom = sycl::reduce_over_group(it.get_group(), sum, sycl::plus<float>()) + sycl::exp(sinks[h] - mx);
    for (int j = i; j < n; j += WG) p[j] /= denom;
  });
  bf16 *out = attended_;
  q.parallel_for(sycl::range<1>(heads * (D / 2)), [=](sycl::id<1> i) {
    const int pair = 2 * static_cast<int>(i[0]), h = pair / D, d = pair % D;
    float a = 0.f, b = 0.f;
    for (int j = 0; j < n; ++j) {
      const bf16 *kv = key(j);
      const float p = prob[h * n + j];
      a += p * float(kv[d]);
      b += p * float(kv[d + 1]);
    }
    if (d >= D - Rot) rotate(a, b, cs, (d - D + Rot) / 2, true);
    out[pair] = bf16(a);
    out[pair + 1] = bf16(b);
  });
}

void DeviceAttn::step(sycl::queue &q, int layer, int pos, const bf16 *x, bf16 *out, const k::PairWire *wire, int parity) {
  if (pos < 0 || pos >= capacity_) throw std::out_of_range("deepseek4 attention: position exceeds cache capacity");
  const auto &l = layers_.at(layer);
  const float *cs = l.rope + pos * Rot;
  k::dense_gemm(q, 1, x, l.qa, value_);
  normalize(q, value_, qr_, 1, rank_, l.qn, eps_, nullptr);
  k::dense_gemm(q, 1, x, l.kv, value_);
  normalize(q, value_, l.window + (pos % W) * D, 1, D, l.kvn, eps_, cs);
  k::dense_gemm(q, 1, qr_, l.qb, query_);
  normalize(q, query_, query_, heads_, D, nullptr, eps_, cs);
  if (l.ratio) compress(q, l, l.attn, pos, D, x);
  if (l.ratio == kCsaRatio) {
    compress(q, l, l.indexer, pos, kIdxDim, x);
    select(q, l, pos, x);
  }
  attend(q, l, pos);

  // One group per TP8 card. At TP2/4 the GEMM evaluates each local group
  // against all local output rows. Keep only matching group/row pairs.
  k::dense_gemm(q, groups_, attended_, l.oa, partial_);
  const int rank = o_rank_, width = groups_ * rank;
  const float *partial = partial_;
  bf16 *oa = oa_;
  q.parallel_for(sycl::range<1>(width), [=](sycl::id<1> i) {
    const int d = static_cast<int>(i[0]);
    oa[d] = bf16(partial[(d / rank) * width + d]);
  });
  k::dense_gemm(q, 1, oa, l.ob, partial_);
  k::pair_reduce(q, 1, hidden_, partial_, wire, parity, out);
}

}  // namespace xenithium::arch::deepseek4
