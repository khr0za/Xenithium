#include "attn.hpp"
#include "cache.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

#include "attn_layout.hpp"
#include "xenithium/kernels/attention/csa.hpp"
#include "xenithium/kernels/gemm/pf_dense.hpp"

namespace xenithium::arch::deepseek4 {

namespace k = xenithium::kernels;

namespace {

using bf16 = sycl::ext::oneapi::bfloat16;
constexpr int D = k::kCsaLat, W = k::kCsaWin, Rot = k::kCsaRot, Top = k::kQsaTopBlocks;
constexpr int Group = k::kCsaHeadGroup, WG = 128;
constexpr int Rows = kPromptRows;
static_assert(Rows <= W && Rows <= k::kPairRows);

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
template <bool Index = false, class T>
void normalize(sycl::queue &q, const float *src, T *dst, int rows, int heads, int width, const float *norm, float eps,
               const StepRow *meta, const float *rope, AttnLayout pool = {}) {
  const float idx_scale = 1.f / std::sqrt(float(kIdxDim));
  q.submit([&](sycl::handler &h) {
    sycl::local_accessor<float, 1> x(sycl::range<1>(Index ? kIdxDim : 1), h);
    h.parallel_for(sycl::nd_range<1>(static_cast<size_t>(rows) * heads * WG, WG), [=](sycl::nd_item<1> it) {
      const int i = static_cast<int>(it.get_local_id(0)), head = static_cast<int>(it.get_group(0));
      const auto row = meta[head / heads];
      if (row.slot < 0) return;
      const int base = head * width;
      int pos = row.pos, out = base;
      if (pool.ratio) {
        if ((pos + 1) % pool.ratio) return;
        out = pool.compressed(row.slot, pos / pool.ratio) * width;
        pos += 1 - pool.ratio;
      }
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
        if (rope && d >= width - Rot) rotate(a, b, rope + pos * Rot, (d - width + Rot) / 2);
        if constexpr (Index) {
          x[d] = a;
          x[d + 1] = b;
        } else {
          dst[out + d] = T(a);
          dst[out + d + 1] = T(b);
        }
      }
      // Rotate both LID operands after RoPE. The key rounds to cache precision only
      // after the final stage of the Hadamard transform.
      if constexpr (Index) {
        constexpr int half = kIdxDim / 2;
        for (int stride = 1; stride <= half; stride *= 2) {
          sycl::group_barrier(it.get_group());
          if (i < half) {
            const int j = 2 * i - (i & (stride - 1));
            const float a = x[j], b = x[j + stride];
            x[j] = a + b;
            x[j + stride] = a - b;
          }
        }
        if (i < half) {
          dst[out + i] = T(x[i] * idx_scale);
          dst[out + i + half] = T(x[i + half] * idx_scale);
        }
      }
    });
  });
}

}  // namespace

struct DeviceAttn::AttentionStep {
  int rows;
  const StepRow *meta;
  bool prompt, contiguous;
  int bound;

  void gemm(sycl::queue &q, const bf16 *x, const Matrix &w, float *out, int groups = 1) const {
    const int m = rows * groups;
    if (prompt) k::pf_dense(q, m, w, x, w.k, {out});
    else k::dense_gemm(q, m, x, w, out);
  }
};

DeviceAttn::DeviceAttn(sycl::queue &q, const load::DenseStore &dense, const Config &cfg, int cards, int card, int capacity,
                       int slots, const int32_t *pages, const std::function<void *(size_t)> &alloc, bool fp8)
    : capacity_(capacity), rank_(cfg.q_rank), o_rank_(cfg.o_rank), hidden_(cfg.hidden), eps_(static_cast<float>(cfg.rms_eps)), fp8_(fp8), pages_(pages) {
  if ((cards != 2 && cards != 4 && cards != 8) || card < 0 || card >= cards)
    throw std::invalid_argument("deepseek4 attention: invalid TP rank");
  // Reserve the rollback margin only on the single-sequence TP8 path.
  extra_ = rollback_rows(cards, slots);
  heads_ = cfg.heads / cards;
  groups_ = cfg.o_groups / cards;
  if (slots < 1 || capacity < 1 || capacity > k::kQsaMaxTokens || cfg.heads % (cards * Group) || groups_ < 1 || groups_ > k::kDenseRows ||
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
    w.window = bf(slots * (W + extra_) * D);
    if (!w.ratio) continue;

    const bool overlap = w.ratio == kCsaRatio;
    auto compressor = [&](Compressor &c, const std::string &prefix, int dim) {
      const int width = overlap ? dim * 2 : dim;
      c.kv = mat(prefix + "_kv", width, hidden_);
      c.gate = mat(prefix + "_gate", width, hidden_);
      c.ape = raw(prefix + "_ape", w.ratio * width);
      c.norm = raw(prefix + "_norm", dim);
      const int history = slots * AttnLayout{capacity, w.ratio, pages, extra_}.ring_size();
      c.values = f32(history * width);
      c.scores = f32(history * width);
      const size_t tokens = pool_pages(slots, capacity) * kPage;
      c.rows = alloc(tokens / w.ratio * dim * (fp8 ? 1 : 2));
    };
    compressor(w.attn, "attn_compressor", D);
    if (overlap) {
      compressor(w.indexer, "indexer_compressor", kIdxDim);
      w.iqb = mat("indexer.attn_q_b", kIdxHeads * kIdxDim, rank_);
      w.proj = mat("indexer.proj", kIdxHeads, hidden_);
    }
  }

  qr_ = bf(Rows * rank_);
  query_ = f32(Rows * heads_ * D);
  value_ = f32(Rows * std::max(rank_, 2 * D));
  gate_ = f32(Rows * 2 * D);
  pooled_ = f32(Rows * D);
  raw_ = bf(Rows * D);
  iq_ = f32(Rows * kIdxHeads * kIdxDim);
  iw_ = f32(Rows * kIdxHeads);
  logits_ = f32(Rows * heads_ * (W + std::max(Top, capacity / kHcaRatio)));
  attended_ = bf(Rows * heads_ * D);
  oa_ = bf(Rows * groups_ * o_rank_);
  partial_ = f32(Rows * std::max(hidden_, groups_ * groups_ * o_rank_));

  if (capacity / kCsaRatio > Top) {
    auto ids = [&](size_t n) { return static_cast<int32_t *>(alloc(n * sizeof(int32_t))); };
    top_.score = static_cast<uint32_t *>(alloc(Rows * (capacity / kCsaRatio) * sizeof(uint32_t)));
    top_.nblk = ids(Rows);
    top_.sel = ids(Rows * Top);
    top_.sel_n = ids(Rows);
    if (capacity / kCsaRatio > k::kQsaSelWholeMax) {
      top_.cand_key = static_cast<uint32_t *>(alloc(Rows * k::kQsaMaxChunks * Top * sizeof(uint32_t)));
      top_.cand_id = ids(Rows * k::kQsaMaxChunks * Top);
      top_.cand_n = ids(Rows * k::kQsaMaxChunks);
    }
  }
}

template <class Stored>
void DeviceAttn::compress(sycl::queue &q, const Layer &l, const Compressor &c, AttentionStep batch, int dim, const bf16 *x) {
  const int ratio = l.ratio, width = c.kv.n;
  const AttnLayout layout{capacity_, ratio, pages_, extra_};
  float *v = value_, *s = gate_, *values = c.values, *scores = c.scores, *pool = pooled_;
  const float *ape = c.ape;
  batch.gemm(q, x, c.kv, v);
  batch.gemm(q, x, c.gate, s);

  const CompressorInput input{layout, dim, values, scores, v, s, ape};
  q.parallel_for(sycl::range<2>(batch.rows, dim), [=](sycl::id<2> i) {
    const int r = static_cast<int>(i[0]), d = static_cast<int>(i[1]);
    const auto row = batch.meta[r];
    if (row.slot < 0 || (row.pos + 1) % ratio) return;
    pool[r * dim + d] = input.pool(row, r, batch.contiguous, d);
  });
  // Multiple rows of a prompt can alias a ring entry. Only the latest wins.
  const int keep = batch.prompt ? std::min(batch.rows, layout.ring_size()) : batch.rows;
  q.parallel_for(sycl::range<2>(keep, width), [=](sycl::id<2> i) {
    const int r = batch.rows - keep + static_cast<int>(i[0]), d = static_cast<int>(i[1]);
    const auto row = batch.meta[r];
    if (row.slot < 0) return;
    const int at = layout.ring(row.slot, row.pos) * width + d;
    values[at] = v[r * width + d];
    scores[at] = s[r * width + d] + ape[(row.pos % ratio) * width + d];
  });
  if (dim == kIdxDim)
    normalize<true>(q, pool, static_cast<Stored *>(c.rows), batch.rows, 1, dim, c.norm, eps_, batch.meta, l.rope, layout);
  else
    normalize(q, pool, static_cast<Stored *>(c.rows), batch.rows, 1, dim, c.norm, eps_, batch.meta, l.rope, layout);
}

template <class Stored>
void DeviceAttn::select(sycl::queue &q, const Layer &l, AttentionStep batch, const bf16 *x) {
  const AttnLayout layout{capacity_, kCsaRatio, pages_, extra_};
  const int bound = batch.bound / kCsaRatio;
  if (bound <= Top) return;
  float *iq = iq_, *iw = iw_;
  batch.gemm(q, qr_, l.iqb, iq);
  normalize<true>(q, iq, iq, batch.rows, kIdxHeads, kIdxDim, nullptr, 0.f, batch.meta, l.rope);
  batch.gemm(q, x, l.proj, iw);
  const float scale = 1.f / std::sqrt(static_cast<float>(kIdxDim * kIdxHeads));
  const auto *keys = static_cast<const Stored *>(l.indexer.rows);
  uint32_t *score = top_.score;
  int32_t *count = top_.nblk;
  q.parallel_for(sycl::nd_range<1>(static_cast<size_t>(batch.rows) * bound * WG, WG),
                 [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
    const int g = static_cast<int>(it.get_group(0)), r = g / bound, block = g % bound;
    const auto row = batch.meta[r];
    const int n = row.slot < 0 ? 0 : layout.block_count(row.pos);
    if (block == 0 && it.get_local_id(0) == 0) count[r] = n > Top ? n : 0;
    if (n <= Top || block >= n) return;
    const auto sg = it.get_sub_group();
    const int lane = static_cast<int>(sg.get_local_linear_id());
    const int base = layout.compressed(row.slot, block) * kIdxDim;
    float key[kIdxDim / 16];
    for (int j = 0; j < kIdxDim / 16; ++j) key[j] = float(keys[base + 16 * j + lane]);
    float total = 0.f;
    for (int h = static_cast<int>(sg.get_group_linear_id()); h < kIdxHeads; h += WG / 16) {
      const int head = r * kIdxHeads + h;
      float dot = 0.f;
      for (int j = 0; j < kIdxDim / 16; ++j) dot += iq[head * kIdxDim + 16 * j + lane] * key[j];
      dot = sycl::reduce_over_group(sg, dot, sycl::plus<float>());
      total += sycl::fmax(dot, 0.f) * (iw[head] * scale);
    }
    total = sycl::reduce_over_group(it.get_group(), lane == 0 ? total : 0.f, sycl::plus<float>());
    if (it.get_local_id(0) == 0) {
      // Projection weights can be negative. Transform the sign as in CSA
      // before passing scores to the unsigned radix selector.
      const uint32_t bits = sycl::bit_cast<uint32_t>(total);
      score[g] = (bits & 0x80000000u) ? ~bits : bits | 0x80000000u;
    }
  });
  if (batch.prompt) k::qsa_select_rows(q, batch.rows, score, bound, count, bound, top_);
  else k::qsa_select(q, batch.rows, score, bound, count, bound, top_);
}

template <class Stored>
void DeviceAttn::attend(sycl::queue &q, const Layer &l, AttentionStep batch) {
  const AttnLayout layout{capacity_, l.ratio, pages_, extra_};
  const int pitch = W + (l.ratio == kCsaRatio ? std::min(Top, batch.bound / kCsaRatio) : layout.block_count(batch.bound - 1));
  const int heads = heads_;
  const size_t work = static_cast<size_t>(batch.rows) * heads;
  const auto *blocks = static_cast<const Stored *>(l.attn.rows);
  const auto *selected = top_.sel;
  bf16 *window = l.window, *raw = raw_;
  const CausalKeys<D, Top, bf16, Stored> keys{layout, batch.contiguous, window, raw, blocks, selected};

  const float scale = 1.f / std::sqrt(static_cast<float>(D));
  const float *query = query_, *sinks = l.sinks, *rope = l.rope;
  float *prob = logits_;
  q.parallel_for(sycl::nd_range<1>(work * pitch * WG, WG), [=](sycl::nd_item<1> it) {
    const int g = static_cast<int>(it.get_group(0)), h = g / pitch, j = g % pitch, r = h / heads;
    const auto row = batch.meta[r];
    if (j >= keys.count(row)) return;
    float sum = 0.f;
    for (int d = static_cast<int>(it.get_local_id(0)); d < D; d += WG) sum += query[h * D + d] * keys.get(r, row, j, d);
    sum = sycl::reduce_over_group(it.get_group(), sum, sycl::plus<float>());
    if (it.get_local_id(0) == 0) prob[g] = sum * scale;
  });
  // The learned sink contributes to the denominator only.
  q.parallel_for(sycl::nd_range<1>(work * WG, WG), [=](sycl::nd_item<1> it) {
    const int h = static_cast<int>(it.get_group(0)), i = static_cast<int>(it.get_local_id(0));
    const auto row = batch.meta[h / heads];
    if (row.slot < 0) return;
    const int n = keys.count(row);
    float *p = prob + h * pitch;
    const float sink = sinks[h % heads];
    float mx = sink;
    for (int j = i; j < n; j += WG) mx = sycl::fmax(mx, p[j]);
    mx = sycl::reduce_over_group(it.get_group(), mx, sycl::maximum<float>());
    float sum = 0.f;
    for (int j = i; j < n; j += WG) {
      p[j] = sycl::exp(p[j] - mx);
      sum += p[j];
    }
    const float denom = sycl::reduce_over_group(it.get_group(), sum, sycl::plus<float>()) + sycl::exp(sink - mx);
    for (int j = i; j < n; j += WG) p[j] /= denom;
  });
  bf16 *out = attended_;
  q.parallel_for(sycl::range<1>(work * (D / 2)), [=](sycl::id<1> i) {
    const int pair = 2 * static_cast<int>(i[0]), h = pair / D, d = pair % D, r = h / heads;
    const auto row = batch.meta[r];
    float a = 0.f, b = 0.f;
    if (row.slot >= 0) {
      const int n = keys.count(row);
      for (int j = 0; j < n; ++j) {
        const float p = prob[h * pitch + j];
        a += p * keys.get(r, row, j, d);
        b += p * keys.get(r, row, j, d + 1);
      }
      if (d >= D - Rot) rotate(a, b, rope + row.pos * Rot, (d - D + Rot) / 2, true);
    }
    out[pair] = bf16(a);
    out[pair + 1] = bf16(b);
  });

  // A full prompt chunk can overwrite every window entry. Commit only
  // after the earliest query has finished reading its previous window.
  q.parallel_for(sycl::range<2>(batch.rows, D), [=](sycl::id<2> i) {
    const int r = static_cast<int>(i[0]), d = static_cast<int>(i[1]);
    const auto row = batch.meta[r];
    if (row.slot >= 0) window[layout.window(row.slot, row.pos) * D + d] = raw[r * D + d];
  });
}

void DeviceAttn::step(sycl::queue &q, int layer, int rows, const StepRow *meta, bool prompt, const bf16 *x, bf16 *out,
                      const k::PairWire *wire, int parity, int pos_bound, bool verify) {
  if (rows < 1 || rows > (prompt ? Rows : kBatchSlots) || pos_bound < 0 || pos_bound > capacity_)
    throw std::out_of_range("deepseek4 attention: invalid batch size or position bound");
  const AttentionStep batch{rows, meta, prompt, prompt || verify, pos_bound ? pos_bound : capacity_};
  const auto &l = layers_.at(layer);
  batch.gemm(q, x, l.qa, value_);
  normalize(q, value_, qr_, rows, 1, rank_, l.qn, eps_, meta, nullptr);
  batch.gemm(q, x, l.kv, value_);
  normalize(q, value_, raw_, rows, 1, D, l.kvn, eps_, meta, l.rope);
  batch.gemm(q, qr_, l.qb, query_);
  normalize(q, query_, query_, rows, heads_, D, nullptr, eps_, meta, l.rope);
  auto run = [&]<class Stored>() {
    if (l.ratio) compress<Stored>(q, l, l.attn, batch, D, x);
    if (l.ratio == kCsaRatio) {
      compress<Stored>(q, l, l.indexer, batch, kIdxDim, x);
      select<Stored>(q, l, batch, x);
    }
    attend<Stored>(q, l, batch);
  };
  if (fp8_) run.template operator()<KvFp8>();
  else run.template operator()<bf16>();

  // One group per TP8 card. At TP2/4 the GEMM evaluates each local group
  // against all local output rows. Keep only matching group/row pairs.
  batch.gemm(q, attended_, l.oa, partial_, groups_);
  const int rank = o_rank_, width = groups_ * rank;
  const float *partial = partial_;
  bf16 *oa = oa_;
  q.parallel_for(sycl::range<1>(rows * width), [=](sycl::id<1> i) {
    const int d = static_cast<int>(i[0]);
    oa[d] = bf16(partial[(d / rank) * width + d % width]);
  });
  batch.gemm(q, oa, l.ob, partial_);
  k::pair_reduce(q, rows, hidden_, partial_, wire, parity, out);
}

}  // namespace xenithium::arch::deepseek4
