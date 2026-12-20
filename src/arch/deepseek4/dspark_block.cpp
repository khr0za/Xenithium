// DSpark host reference for llama.cpp's graph_dsv4. Each query sees the
// entire noise block and the committed keys in its own sliding window.
#include "dspark.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <numeric>
#include <stdexcept>

#include "xenithium/kernels/attention/csa_ref.hpp"
#include "xenithium/kernels/residual/mhc_ref.hpp"

namespace xenithium::arch::deepseek4 {
namespace {

namespace k = xenithium::kernels;
using Row = DSpark::Row;
using Block = DSpark::Block;
constexpr int D = k::kCsaLat;
constexpr int group_width = k::kCsaHeadGroup * D;
constexpr int groups = 8, experts = 256, top_k = 6;
constexpr float rms_eps = 1e-6f;

void rotary(Row &heads, int pos) {
  float c[k::kCsaRot / 2], s[k::kCsaRot / 2];
  k::csa_rope_cs(k::csa_rope_plain(10000.f), pos, c, s);
  for (size_t h = 0; h < heads.size(); h += D) {
    float *tail = heads.data() + h + D - k::kCsaRot;
    for (int j = 0; j < k::kCsaRot / 2; ++j) {
      const float a = tail[2 * j], b = tail[2 * j + 1];
      tail[2 * j] = a * c[j] - b * s[j];
      tail[2 * j + 1] = a * s[j] + b * c[j];
    }
  }
}

void attend(Row &q, const Block &kv, const Row &sinks, int pos, int first) {
  for (size_t h = 0; h < q.size(); h += D) {
    const auto start = q.begin() + h;
    const double ss = std::inner_product(start, start + D, start, 0.);
    const float inv = static_cast<float>(1 / std::sqrt(ss / D + rms_eps));
    for (int d = 0; d < D; ++d) q[h + d] *= inv;
  }
  rotary(q, pos);
  std::vector<double> scores(kv.size());
  const double scale = 1.f / std::sqrt(static_cast<float>(D));
  for (size_t h = 0; h < sinks.size(); ++h) {
    float *head = q.data() + h * D;
    double peak = sinks[h];
    for (size_t t = first; t < kv.size(); ++t) {
      double dot = 0;
      for (int d = 0; d < D; ++d) dot += static_cast<double>(head[d]) * kv[t][d];
      scores[t] = dot * scale;
      peak = std::max(peak, scores[t]);
    }
    double den = std::exp(sinks[h] - peak);
    std::array<double, D> sum{};
    for (size_t t = first; t < kv.size(); ++t) {
      const double w = std::exp(scores[t] - peak);
      den += w;
      for (int d = 0; d < D; ++d) sum[d] += w * kv[t][d];
    }
    for (int d = 0; d < D; ++d) head[d] = static_cast<float>(sum[d] / den);
  }
  rotary(q, -pos);
}

}  // namespace

void DSpark::norm(Row &x, const Row &weight) {
  double ss = 0;
  for (float v : x) ss += static_cast<double>(v) * v;
  const double inv = 1.0 / std::sqrt(ss / x.size() + rms_eps);
  for (size_t j = 0; j < x.size(); ++j) x[j] = static_cast<float>(x[j] * inv * weight[j]);
}

DSpark::Row DSpark::key(int layer, const Row &x, int pos) const {
  const std::string p = "blk." + std::to_string(layer) + ".";
  Row kv = mv(p + "attn_kv.weight", x);
  norm(kv, vector(p + "attn_kv_a_norm.weight"));
  rotary(kv, pos);
  return kv;
}

DSpark::Block DSpark::forward(const Block &embeddings, int pos) const {
  k::MhcShape shape;
  shape.hidden = width;
  shape.norm_eps = rms_eps;
  const int n = static_cast<int>(embeddings.size());
  Block res(n, Row(shape.width())), x(n, Row(shape.hidden));
  std::vector<k::MhcMix> mix(n);
  for (int r = 0; r < n; ++r) {
    if (embeddings[r].size() != static_cast<size_t>(shape.hidden)) throw std::invalid_argument("DSpark embedding width");
    for (int s = 0; s < shape.streams; ++s)
      std::copy(embeddings[r].begin(), embeddings[r].end(), res[r].begin() + s * shape.hidden);
  }

  for (int l = 0; l < 3; ++l) {
    const std::string p = "blk." + std::to_string(l) + ".";
    auto pre = [&](const std::string &stage) {
      const std::string hc = p + "hc_" + stage;
      const Row fn = vector(hc + "_fn.weight"), base = vector(hc + "_base.weight"), scale = vector(hc + "_scale.weight");
      const Row gamma = vector(p + stage + "_norm.weight");
      for (int r = 0; r < n; ++r)
        k::mhc_pre_ref(shape, 1, res[r].data(), fn.data(), base.data(), scale.data(), gamma.data(), x[r].data(), &mix[r]);
    };
    pre("attn");
    Block kv = cache_[l];
    for (int r = 0; r < n; ++r) kv.push_back(key(l, x[r], pos + r));
    const Row q_norm = vector(p + "attn_q_a_norm.weight"), sinks = vector(p + "attn_sinks.weight");
    for (int r = 0; r < n; ++r) {
      Row qr = mv(p + "attn_q_a.weight", x[r]);
      norm(qr, q_norm);
      Row heads = mv(p + "attn_q_b.weight", qr);
      const int first = std::max(0, int(cache_[l].size()) + r + 1 - window);
      attend(heads, kv, sinks, pos + r, first);
      Row oa;
      for (int g = 0; g < groups; ++g) {
        const auto start = heads.begin() + g * group_width;
        const Row part = mv(p + "attn_output_a.weight", Row(start, start + group_width), g, groups);
        oa.insert(oa.end(), part.begin(), part.end());
      }
      const Row out = mv(p + "attn_output_b.weight", oa);
      k::mhc_post_ref(shape, 1, res[r].data(), out.data(), &mix[r]);
    }

    pre("ffn");
    const Row bias = vector(p + "exp_probs_b.bias");
    for (int r = 0; r < n; ++r) {
      Row prob = mv(p + "ffn_gate_inp.weight", x[r]);
      for (float &v : prob) v = std::sqrt(v > 20.f ? v : std::log1p(std::exp(v)));
      std::array<int, experts> ids;
      std::iota(ids.begin(), ids.end(), 0);
      std::partial_sort(ids.begin(), ids.begin() + top_k, ids.end(), [&](int a, int b) {
        const float u = prob[a] + bias[a], v = prob[b] + bias[b];
        return u == v ? a < b : u > v;
      });
      // DFlash clamps the unbiased sum at the minimum normal FP16 value.
      float den = 0;
      for (int i = 0; i < top_k; ++i) den += prob[ids[i]];
      den = std::max(den, 0x1p-14f);
      Row out(shape.hidden);
      auto add_expert = [&](const std::string &suffix, int e, int count, float weight) {
        Row gate = mv(p + "ffn_gate_" + suffix, x[r], e, count);
        const Row up = mv(p + "ffn_up_" + suffix, x[r], e, count);
        for (size_t j = 0; j < gate.size(); ++j) {
          const float v = std::min(gate[j], 10.f);
          gate[j] = v / (1.f + std::exp(-v)) * std::clamp(up[j], -10.f, 10.f);
        }
        const Row down = mv(p + "ffn_down_" + suffix, gate, e, count);
        for (size_t j = 0; j < out.size(); ++j) out[j] += weight * down[j];
      };
      for (int i = 0; i < top_k; ++i) add_expert("exps.weight", ids[i], experts, prob[ids[i]] / den * 1.5f);
      add_expert("shexp.weight", 0, 1, 1.f);
      k::mhc_post_ref(shape, 1, res[r].data(), out.data(), &mix[r]);
    }
  }
  const Row base = vector("output_hc_base.weight"), scale = vector("output_hc_scale.weight");
  const Row ones(shape.width(), 1.f);
  for (int r = 0; r < n; ++r) {
    Row flat = res[r];
    norm(flat, ones);
    const Row logits = mv("output_hc_fn.weight", flat);
    for (int s = 0; s < shape.streams; ++s) {
      const float v = logits[s] * scale[0] + base[s];
      mix[r].pre[s] = 1.f / (1.f + std::exp(-v)) + shape.eps;
    }
    k::mhc_collapse_ref(shape, 1, res[r].data(), &mix[r], nullptr, x[r].data());
  }
  return x;
}

}  // namespace xenithium::arch::deepseek4
