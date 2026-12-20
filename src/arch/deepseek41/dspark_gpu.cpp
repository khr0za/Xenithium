// DSpark 1017. A rank owns one output group on TP8 or two on TP4.
#include "dspark_gpu.hpp"
#include "dspark_gpu_linear.hpp"
#include "dspark_gpu_markov.hpp"
#include "dspark_weights.hpp"
#include "head.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <optional>
#include <stdexcept>

namespace xenithium::arch::deepseek41 {

namespace k = xenithium::kernels;
namespace sx = sycl::ext::oneapi::experimental;
using namespace spark;
using bf16 = sycl::ext::oneapi::bfloat16;

namespace {
constexpr int D = 512, group_heads = 8, rank_q = 1280, group_rank = 1024;
constexpr int window = DSpark::window, depth_max = DSpark::max_depth;
constexpr int batch = DSpark::window;
static_assert(batch <= k::kPairRows);
constexpr int wg = 256;

struct Mixer {
  k::MhcWeights weights;
  const float *norm;
};

struct Layer {
  Mixer attn, ffn;
  const uint8_t *qa, *qb, *kv, *oa, *ob;
  const float *q_norm, *kv_norm, *sinks, *router, *bias;
  const uint8_t *gate, *up, *down, *shared_gate, *shared_up, *shared_down;
  float *cache;  // committed ring, followed by temporary draft keys
};

template <class T>
void norm(sycl::queue &q, int rows, int width, const T *x, const float *gamma, float *y) {
  q.parallel_for(sycl::nd_range<1>(size_t(rows) * wg, wg), [=](sycl::nd_item<1> it) {
    const int lane = it.get_local_linear_id(), off = it.get_group_linear_id() * width;
    float ss = 0;
    for (int j = lane; j < width; j += wg) {
      const float v = x[off + j];
      ss += v * v;
    }
    const float inv = sycl::rsqrt(sycl::reduce_over_group(it.get_group(), ss, sycl::plus<float>()) / width + 1e-20f);
    for (int j = lane; j < width; j += wg) y[off + j] = float(x[off + j]) * inv * gamma[j];
  });
}

// Follow csa_rope_cs's FP32 recurrence, including at long positions. The
// inverse rotation uses the same frequencies with the position negated.
void rotary(sycl::queue &q, float *x, int rows, int count, const int32_t *position, int offset, int sign) {
  const float factor = std::pow(10000.f, -2.f / 64);
  q.parallel_for(sycl::range<1>(size_t(rows) * count * 32), [=](sycl::id<1> id) {
    const int h = id[0] / 32, j = id[0] % 32;
    float theta = sign * (*position + offset + h / count);
    for (int i = 0; i < j; ++i) theta *= factor;
    const float c = sycl::cos(theta), s = sycl::sin(theta);
    auto *p = x + h * D + D - 64 + 2 * j;
    const float a = p[0], b = p[1];
    p[0] = a * c - b * s;
    p[1] = a * s + b * c;
  });
}

// One work-group per query head. All queries see the entire draft block
// and the same committed window. The sink contributes only to the denominator.
void attend(sycl::queue &q, int depth, int heads, const int32_t *position, float *query, const float *cache, const float *sinks) {
  q.submit([&](sycl::handler &h) {
    sycl::local_accessor<float> scores(window + depth_max, h);
    h.parallel_for(sycl::nd_range<1>(size_t(depth) * heads * wg, wg), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
      const int g = it.get_group_linear_id(), j = it.get_local_linear_id();
      const auto sg = it.get_sub_group();
      const int pos = *position, n = sycl::min(pos, window);
      auto key = [&](int t) {
        return cache + (t < n ? (pos - n + t) % window : window + t - n) * D;
      };
      float *x = query + g * D;
      for (int t = sg.get_group_linear_id(); t < n + depth; t += wg / 16) {
        const float *v = key(t);
        float dot = 0;
        for (int i = sg.get_local_linear_id(); i < D; i += 16) dot += x[i] * v[i];
        dot = sycl::reduce_over_group(sg, dot, sycl::plus<float>());
        if (sg.leader()) scores[t] = dot * (1.f / sycl::sqrt(float(D)));
      }
      sycl::group_barrier(it.get_group());
      const float score = j < n + depth ? scores[j] : sinks[g % heads];
      const float peak = sycl::reduce_over_group(it.get_group(), score, sycl::maximum<float>());
      const float weight = j <= n + depth ? sycl::exp(score - peak) : 0.f;
      const float den = sycl::reduce_over_group(it.get_group(), weight, sycl::plus<float>());
      if (j < n + depth) scores[j] = weight;
      sycl::group_barrier(it.get_group());
      float a = 0, b = 0;
      for (int t = 0; t < n + depth; ++t) {
        const float *v = key(t);
        a += scores[t] * v[j];
        b += scores[t] * v[j + wg];
      }
      x[j] = a / den;
      x[j + wg] = b / den;
    });
  });
}

void route(sycl::queue &q, int rows, const float *x, const float *router, const float *bias,
           float *prob, int *ids, float *weights) {
  q.parallel_for(sycl::nd_range<1>(size_t(rows) * 128 * wg, wg), [=](sycl::nd_item<1> it) {
    const int i = it.get_group_linear_id();
    float sum = 0;
    for (int j = it.get_local_linear_id(); j < H; j += wg) sum += x[i / 128 * H + j] * router[i % 128 * H + j];
    const float v = sycl::reduce_over_group(it.get_group(), sum, sycl::plus<float>());
    if (!it.get_local_linear_id()) prob[i] = sycl::sqrt(v > 20.f ? v : sycl::log1p(sycl::exp(v)));
  });
  q.parallel_for(sycl::nd_range<1>(size_t(rows) * 128, 128), [=](sycl::nd_item<1> it) {
    const int r = it.get_group_linear_id(), e = it.get_local_linear_id();
    float score = prob[r * 128 + e] + bias[e];
    // A wire timeout can inject NaNs. Keep indices in range until the
    // sticky wire error reaches the caller.
    if (!sycl::isfinite(score)) score = -std::numeric_limits<float>::max();
    int top[3];
    float den = 0;
    for (int i = 0; i < 3; ++i) {
      const float best = sycl::reduce_over_group(it.get_group(), score, sycl::maximum<float>());
      top[i] = sycl::reduce_over_group(it.get_group(), score == best ? e : 128, sycl::minimum<int>());
      if (top[i] == e) score = -INFINITY;
      den += prob[r * 128 + top[i]];
    }
    if (e < 3) {
      ids[r * 3 + e] = top[e];
      weights[r * 3 + e] = prob[r * 128 + top[e]] / sycl::max(den, 0x1p-14f) * 1.5f;
    }
  });
}
}  // namespace

struct DSparkGpu::Card {
  Fabric &fab;
  const int c, cards, groups, heads, rank_o, inter;
  std::vector<void *> allocations;
  size_t bytes = 0;
  std::array<Layer, 3> layer;
  const uint8_t *fc;
  const float *enc_norm, *output_norm;
  const bf16 *w1, *w2;
  float *ring, *features, *x, *part, *keys, *query, *qr, *oa, *gate, *up, *prob, *weights, *expert;
  bf16 *block;
  int *ids;
  void *scratch;
  k::MhcShape shape;
  k::MhcScratch hc;
  k::MhcMix *mix;
  // Entry zero holds the full draft. Entries 1..6 commit the accepted
  // prefix, which can include the anchor and all five proposals.
  std::array<std::optional<sx::command_graph<sx::graph_state::executable>>, depth_max + 2> graphs;
  int32_t *host, *input;  // [anchor, mask x 4, position]

  Card(Fabric &f, int i) : fab(f), c(i), cards(f.size()), groups(8 / cards), heads(groups * group_heads),
                           rank_o(groups * group_rank), inter(2304 / cards) {}
  ~Card() {
    for (auto &g : graphs) g.reset();
    for (auto *p : allocations) fab.release(p);
  }
  template <class T> T *alloc(size_t count) {
    bytes += sizeof(T) * count;
    auto *p = static_cast<T *>(fab.alloc(c, sizeof(T) * count));
    allocations.push_back(p);
    return p;
  }

  void load(const File &file) {
    auto &q = fab.compute(c);
    std::vector<uint8_t> buffer;
    auto matrix = [&](const std::string &name, Split split) {
      const Shard shard{file.tensors.at(name + ".weight"), c, split, cards};
      buffer.resize(shard.bytes());
      shard.pack(buffer.data());
      auto *dst = alloc<uint8_t>(buffer.size());
      q.memcpy(dst, buffer.data(), buffer.size()).wait_and_throw();
      return dst;
    };
    auto fp32 = [&](const std::string &name) {
      const auto &t = file.tensors.at(name);
      auto *dst = alloc<float>(t.rows * t.cols);
      q.memcpy(dst, t.data, t.rows * t.cols * sizeof(float)).wait_and_throw();
      return dst;
    };
    fc = matrix("fc", Split::taps);
    w1 = reinterpret_cast<const bf16 *>(matrix("markov_w1", Split::rows));
    w2 = reinterpret_cast<const bf16 *>(matrix("markov_w2", Split::rows));
    enc_norm = fp32("enc.output_norm.weight");
    output_norm = fp32("output_norm.weight");
    for (int l = 0; l < 3; ++l) {
      auto &L = layer[l];
      const auto p = "blk." + std::to_string(l) + ".";
      auto mixer = [&](const std::string &stage) {
        const auto prefix = p + "hc_" + stage;
        const auto *src = reinterpret_cast<const float *>(file.tensors.at(prefix + "_fn.weight").data);
        const std::vector<bf16> fn(src, src + 24 * 4 * H);
        auto *dst = alloc<bf16>(fn.size());
        q.memcpy(dst, fn.data(), fn.size() * sizeof(bf16)).wait_and_throw();
        return Mixer{{dst, fp32(prefix + "_base.weight"), fp32(prefix + "_scale.weight")}, fp32(p + stage + "_norm.weight")};
      };
      L.attn = mixer("attn");
      L.ffn = mixer("ffn");
      L.qa = matrix(p + "attn_q_a", Split::replicate);
      L.qb = matrix(p + "attn_q_b", Split::rows);
      L.kv = matrix(p + "attn_kv", Split::replicate);
      L.oa = matrix(p + "attn_output_a", Split::rows);
      L.ob = matrix(p + "attn_output_b", Split::columns);
      L.sinks = fp32(p + "attn_sinks.weight") + c * heads;
      L.q_norm = fp32(p + "attn_q_a_norm.weight");
      L.kv_norm = fp32(p + "attn_kv_a_norm.weight");
      L.router = fp32(p + "ffn_gate_inp.weight");
      L.bias = fp32(p + "exp_probs_b.bias");
      L.gate = matrix(p + "ffn_gate_exps", Split::experts);
      L.up = matrix(p + "ffn_up_exps", Split::experts);
      L.down = matrix(p + "ffn_down_exps", Split::columns);
      L.shared_gate = matrix(p + "ffn_gate_shexp", Split::rows);
      L.shared_up = matrix(p + "ffn_up_shexp", Split::rows);
      L.shared_down = matrix(p + "ffn_down_shexp", Split::columns);
      L.cache = alloc<float>((window + depth_max) * D);
    }
    shape.hidden = H;
    shape.norm_eps = 1e-20f;
    shape.lag_pre = true;
    hc.part = alloc<float>(k::mhc_part_floats(shape));
    hc.count = alloc<uint32_t>(k::mhc_count_words(shape));
    q.memset(hc.count, 0, k::mhc_count_words(shape) * sizeof(uint32_t)).wait_and_throw();
    mix = alloc<k::MhcMix>(depth_max);
    const int feature_width = DSpark::taps * (H / cards);
    ring = alloc<float>(DSpark::feature_rows * feature_width);
    features = alloc<float>(batch * feature_width);
    part = alloc<float>(batch * H);
    x = alloc<float>(batch * H);
    block = alloc<bf16>(batch * H);
    keys = alloc<float>(batch * D);
    query = alloc<float>(depth_max * heads * D);
    qr = alloc<float>(depth_max * rank_q);
    oa = alloc<float>(depth_max * rank_o);
    gate = alloc<float>(depth_max * inter);
    up = alloc<float>(depth_max * inter);
    prob = alloc<float>(depth_max * 128);
    ids = alloc<int>(depth_max * 3);
    weights = alloc<float>(depth_max * 3);
    expert = alloc<float>(depth_max * 3 * inter);
    scratch = alloc<uint8_t>(markov_scratch_bytes);
    host = static_cast<int32_t *>(fab.alloc_host(4096));
    allocations.push_back(host);
    std::fill_n(host, depth_max, DSpark::mask);
    input = cards == 4 ? alloc<int32_t>(depth_max + 1) : host;
  }

  // The TP4 graph reads only local VRAM, including the target embedding table.
  void stage(int anchor, int end) {
    host[0] = anchor;
    host[depth_max] = end;
    if (input != host) fab.compute(c).memcpy(input, host, (depth_max + 1) * sizeof(int32_t));
  }

  void commit(const k::PairWire *wire, int n) {
    auto &q = fab.compute(c);
    const auto *pos = input + depth_max;
    const float *src = ring;
    float *dst = features;
    const int feature_width = DSpark::taps * (H / cards);
    q.parallel_for(sycl::range<1>(n * feature_width), [=](sycl::id<1> i) {
      dst[i] = src[(((*pos - n) % DSpark::feature_rows) * feature_width + i[0]) % (DSpark::feature_rows * feature_width)];
    });
    q8(q, fc, features, part, n, H, feature_width);
    k::pair_reduce(q, n, H, part, wire, 1, block);
    norm(q, n, H, block, enc_norm, x);
    for (const auto &L : layer) {
      q8(q, L.kv, x, keys, n, D, H);
      norm(q, n, D, keys, L.kv_norm, keys);
      rotary(q, keys, n, 1, pos, -n, 1);
      const float *kv = keys;
      float *cache = L.cache;
      q.parallel_for(sycl::range<1>(n * D), [=](sycl::id<1> i) {
        cache[((*pos - n) * D + i[0]) % (window * D)] = kv[i];
      });
    }
  }

  void forward(const Head::Card &target, const bf16 *embedding, const k::DenseWeights &lm,
               const k::PairWire *wire, int n) {
    auto &q = fab.compute(c);
    const auto *pos = input + depth_max;
    k::embed_gather(q, embedding, input, n, H, 4, target.res);
    bool first = true;
    auto pre = [&](const Mixer &m) {
      if (first) k::mhc_pre(q, shape, n, target.res, m.weights, hc, m.norm, target.out, mix);
      else k::mhc_post_pre(q, shape, n, target.res, block, m.weights, hc, m.norm, target.out, mix, mix);
      first = false;
      float *dst = x;
      const auto *src = target.out;
      q.parallel_for(sycl::range<1>(n * H), [=](sycl::id<1> i) { dst[i] = float(src[i]); });
    };
    for (const auto &L : layer) {
      pre(L.attn);
      auto *tmp = L.cache + window * D;
      q8(q, L.kv, x, tmp, n, D, H);
      norm(q, n, D, tmp, L.kv_norm, tmp);
      rotary(q, tmp, n, 1, pos, 0, 1);
      q8(q, L.qa, x, qr, n, rank_q, H);
      norm(q, n, rank_q, qr, L.q_norm, qr);
      q8(q, L.qb, qr, query, n, heads * D, rank_q);
      rotary(q, query, n, heads, pos, 0, 1);
      attend(q, n, heads, pos, query, L.cache, L.sinks);
      rotary(q, query, n, heads, pos, 0, -1);
      // Output A is block diagonal. Each 1,024-row group consumes only
      // its own eight heads. Output B consumes the concatenated groups.
      for (int g = 0; g < groups; ++g)
        k::i2_q8_gemv(q, n, query + g * group_heads * D, heads * D, L.oa, g * group_rank,
                      group_rank, group_heads * D, oa, rank_o, g * group_rank);
      q8(q, L.ob, oa, part, n, H, rank_o);
      k::pair_reduce(q, n, H, part, wire, 0, block);

      pre(L.ffn);
      route(q, n, x, L.router, L.bias, prob, ids, weights);
      q8(q, L.shared_gate, x, gate, n, inter, H);
      q8(q, L.shared_up, x, up, n, inter, H);
      float *g = gate, *u = up;
      q.parallel_for(sycl::range<1>(n * inter), [=](sycl::id<1> i) {
        const float v = sycl::min(g[i], 10.f);
        g[i] = v / (1.f + sycl::exp(-v)) * sycl::clamp(u[i], -10.f, 10.f);
      });
      q8(q, L.shared_down, gate, part, n, H, inter);
      experts(q, L.gate, L.up, L.down, x, ids, weights, expert, part, n, inter);
      k::pair_reduce(q, n, H, part, wire, 1, block);
    }
    k::mhc_post(q, shape, n, target.res, block, mix);
    k::mhc_collapse(q, shape, n, target.res, mix, output_norm, target.out);
    k::dense_gemm(q, n, target.out, lm, target.logits);
    markov(q, c, cards, n, input, w1, w2, target.logits, target.wire, target.tokens, scratch);
  }
};

DSparkGpu::DSparkGpu(Fabric &fab, const std::string &path, bool graphs) : fab_(fab), cards_(fab.size()), graphs_(graphs) {
  const int cards = fab.size();
  if (cards != 4 && cards != 8) throw std::invalid_argument("DSpark GPU requires four or eight ranks");
  const File file(path);
  for (int c = 0; c < cards; ++c) {
    cards_[c] = std::make_unique<Card>(fab, c);
    cards_[c]->load(file);
  }
  ids_ = static_cast<int32_t *>(fab.alloc_host(4096));
  std::fprintf(stderr, "DSpark 1017 TP%d: %zu bytes per card including cache and scratch\n", cards, cards_[0]->bytes);
}

DSparkGpu::~DSparkGpu() { fab_.release(ids_); }

void DSparkGpu::capture(int card, int tap, int rows, int pos, const int32_t *seg, const bf16 *res) {
  auto *dst = cards_[card]->ring;
  const int slice = H / cards_.size(), feature_width = DSpark::taps * slice;
  fab_.compute(card).parallel_for(sycl::range<1>(rows * slice), [=](sycl::id<1> id) {
    const int r = id[0] / slice, j = id[0] % slice;
    const int first = pos < 0 ? seg[k::kSegPos] : pos;
    const auto *x = res + r * 4 * H + card * slice + j;
    float sum = 0;
    for (int s = 0; s < 4; ++s) sum += float(x[s * H]);
    dst[((first + r) % DSpark::feature_rows) * feature_width + tap * slice + j] = sum * 0.25f;
  });
}

void DSparkGpu::submit(Head &head, const std::array<const k::PairWire *, 8> &wires, int end, int anchor, int depth) {
  const int cards = cards_.size();
  if (end < end_ || end + depth > 1048576) throw std::invalid_argument("DSpark: invalid committed position");
  const int accepted = std::min(end - end_, window);
  for (int c = 0; c < cards; ++c) cards_[c]->stage(anchor, end);
  auto commit = [&](int c) { cards_[c]->commit(wires[c], accepted); };
  auto forward = [&](int c) {
    cards_[c]->forward(head.card(c), head.embed_[c], head.lm_[c], wires[c], depth);
  };
  // Finish recording on every rank before starting any wire operation.
  // A failed recording is safe to retry eagerly. A partial launch is not.
  auto record = [&](int slot, auto submit) {
    if (!graphs_ || cards_[0]->graphs[slot]) return;
    try {
      for (int c = 0; c < cards; ++c) {
        auto &q = fab_.compute(c);
        sx::command_graph<sx::graph_state::modifiable> graph(q.get_context(), q.get_device());
        graph.begin_recording(q);
        try {
          submit(c);
        } catch (...) {
          graph.end_recording();
          throw;
        }
        graph.end_recording();
        cards_[c]->graphs[slot].emplace(graph.finalize());
      }
    } catch (const sycl::exception &e) {
      for (auto &card : cards_) card->graphs[slot].reset();
      graphs_ = false;
      std::fprintf(stderr, "DSpark: using eager TP%d draft (%s)\n", cards, e.what());
    }
  };
  if (accepted && accepted <= depth_max + 1) record(accepted, commit);
  if (depth == depth_max) record(0, forward);

  // The target has finished using the wire. Feature projection uses slot
  // one, then the three attention and FFN pairs alternate zero and one.
  if (accepted) {
    for (int c = 0; c < cards; ++c) {
      if (graphs_ && accepted <= depth_max + 1) fab_.compute(c).ext_oneapi_graph(*cards_[c]->graphs[accepted]);
      else commit(c);
    }
  }
  for (int c = 0; c < cards; ++c) {
    if (graphs_ && depth == depth_max) fab_.compute(c).ext_oneapi_graph(*cards_[c]->graphs[0]);
    else forward(c);
  }
  fab_.compute(0).memcpy(ids_, head.card(0).tokens, depth * sizeof(int32_t));
  end_ = end;
}

}  // namespace xenithium::arch::deepseek41
