#include "xenithium/arch/muse_glimmer/reference.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace xenithium::arch::muse_glimmer {
namespace {

using Mat = std::vector<double>;

// y = x / rms(x), times (1 + w) or w when given
void rms(const double *x, int n, double eps, const RefTensor *w, bool plus_one, double *y) {
  double ss = 0;
  for (int i = 0; i < n; ++i) ss += x[i] * x[i];
  const double s = 1.0 / std::sqrt(ss / n + eps);
  for (int i = 0; i < n; ++i) y[i] = x[i] * s * (w ? static_cast<double>(w->v[static_cast<size_t>(i)]) + (plus_one ? 1.0 : 0.0) : 1.0);
}

struct Net {
  const Config &c;
  const RefTensors &w;
  size_t T;  // tokens

  const RefTensor &get(const std::string &name, std::vector<int64_t> shape) const {
    const auto it = w.find(name);
    if (it == w.end()) throw std::runtime_error("muse_glimmer reference: no tensor " + name);
    if (it->second.shape != shape) throw std::runtime_error("muse_glimmer reference: unexpected shape of " + name);
    return it->second;
  }

  // x [T][k] . W^T, W [n][k]
  Mat linear(const Mat &x, const std::string &name, int64_t n, int64_t k) const {
    const RefTensor &m = get(name, {n, k});
    Mat y(T * static_cast<size_t>(n));
    for (size_t t = 0; t < T; ++t)
      for (int64_t r = 0; r < n; ++r) {
        double s = 0;
        const double *xr = x.data() + t * static_cast<size_t>(k);
        const float *mr = m.v.data() + r * k;
        for (int64_t i = 0; i < k; ++i) s += xr[i] * static_cast<double>(mr[i]);
        y[t * static_cast<size_t>(n) + static_cast<size_t>(r)] = s;
      }
    return y;
  }

  Mat norm(const Mat &x, const std::string &name, double eps, bool plus_one) const {
    const RefTensor *m = name.empty() ? nullptr : &get(name, {c.hidden});
    Mat y(x.size());
    const auto H = static_cast<size_t>(c.hidden);
    for (size_t t = 0; t < T; ++t) rms(x.data() + t * H, c.hidden, eps, m, plus_one, y.data() + t * H);
    return y;
  }

  // Rotary over the whole head: channel i pairs with i + d / 2.
  void rotate(double *v, int64_t pos) const {
    const int h = c.head_dim / 2;
    for (int i = 0; i < h; ++i) {
      const double a = static_cast<double>(pos) * std::pow(c.rope_theta, -2.0 * i / c.head_dim), cs = std::cos(a), sn = std::sin(a);
      const double x = v[i], y = v[i + h];
      v[i] = x * cs - y * sn;
      v[i + h] = y * cs + x * sn;
    }
  }

  Mat attention(const Mat &x, int layer, const std::string &P) const {
    const int d = c.head_dim, group = c.q_heads / c.kv_heads;
    const bool sliding = c.sliding[static_cast<size_t>(layer)];
    const auto D = static_cast<size_t>(d), QD = static_cast<size_t>(c.q_dim()), KD = static_cast<size_t>(c.kv_dim());
    Mat q = linear(x, P + "q_proj.weight", c.q_dim(), c.hidden), k = linear(x, P + "k_proj.weight", c.kv_dim(), c.hidden);
    const Mat v = linear(x, P + "v_proj.weight", c.kv_dim(), c.hidden), gate = linear(x, P + "gate_proj.weight", c.q_dim(), c.hidden);
    for (size_t t = 0; t < T; ++t) {
      for (int h = 0; h < c.q_heads; ++h) {
        double *p = q.data() + t * QD + static_cast<size_t>(h) * D;
        rms(p, d, c.rms_eps, nullptr, false, p);
        for (int i = 0; i < d; ++i) p[i] *= c.q_scale;
        if (sliding) rotate(p, static_cast<int64_t>(t));
      }
      for (int h = 0; h < c.kv_heads; ++h) {
        double *p = k.data() + t * KD + static_cast<size_t>(h) * D;
        rms(p, d, c.rms_eps, nullptr, false, p);
        if (sliding) rotate(p, static_cast<int64_t>(t));
      }
    }
    Mat out(T * QD, 0.0);
    std::vector<double> s(T);
    for (size_t t = 0; t < T; ++t) {
      const size_t lo = sliding && t + 1 > static_cast<size_t>(c.window) ? t + 1 - static_cast<size_t>(c.window) : 0;
      for (int h = 0; h < c.q_heads; ++h) {
        const double *qp = q.data() + t * QD + static_cast<size_t>(h) * D;
        const size_t kh = static_cast<size_t>(h / group) * D;
        double top = -INFINITY, sum = 0;
        for (size_t u = lo; u <= t; ++u) {
          double dot = 0;
          for (size_t i = 0; i < D; ++i) dot += qp[i] * k[u * KD + kh + i];
          top = std::max(top, s[u] = dot / std::sqrt(static_cast<double>(d)));
        }
        for (size_t u = lo; u <= t; ++u) sum += s[u] = std::exp(s[u] - top);
        double *o = out.data() + t * QD + static_cast<size_t>(h) * D;
        for (size_t u = lo; u <= t; ++u)
          for (size_t i = 0; i < D; ++i) o[i] += s[u] / sum * v[u * KD + kh + i];
      }
    }
    for (size_t i = 0; i < out.size(); ++i) out[i] /= 1.0 + std::exp(-gate[i]);
    return linear(out, P + "o_proj.weight", c.hidden, c.q_dim());
  }

  Mat mlp(const Mat &x, const std::string &P) const {
    Mat g = linear(x, P + "gate_proj.weight", c.inter, c.hidden);
    const Mat u = linear(x, P + "up_proj.weight", c.inter, c.hidden);
    for (size_t i = 0; i < g.size(); ++i) g[i] = g[i] / (1.0 + std::exp(-g[i])) * u[i];
    return linear(g, P + "down_proj.weight", c.hidden, c.inter);
  }
};

void add(Mat &x, const Mat &y) {
  for (size_t i = 0; i < x.size(); ++i) x[i] += y[i];
}

}  // namespace

RefStates forward_ref(const Config &c, const RefTensors &w, std::span<const int32_t> ids) {
  const Net n{c, w, ids.size()};
  const std::string P = kPrefix;
  const auto H = static_cast<size_t>(c.hidden);
  RefStates s;
  const RefTensor &table = n.get(P + "embed_tokens.weight", {c.vocab, c.hidden});
  Mat x(ids.size() * H);
  for (size_t t = 0; t < ids.size(); ++t) {
    if (ids[t] < 0 || ids[t] >= c.vocab) throw std::invalid_argument("muse_glimmer reference: token id out of range");
    std::copy_n(table.v.begin() + static_cast<std::ptrdiff_t>(ids[t]) * c.hidden, H, x.begin() + static_cast<std::ptrdiff_t>(t * H));
  }
  x = n.norm(x, "", c.rms_eps, false);
  s.embed = x;
  for (int l = 0; l < c.layers; ++l) {
    const std::string L = P + "layers." + std::to_string(l) + ".";
    add(x, n.norm(n.attention(n.norm(x, L + "input_layernorm.weight", c.rms_eps, true), l, L + "self_attn."), L + "post_attention_layernorm.weight", c.post_eps, true));
    add(x, n.norm(n.mlp(n.norm(x, L + "pre_feedforward_layernorm.weight", c.rms_eps, true), L + "mlp."), L + "post_feedforward_layernorm.weight", c.post_eps, true));
    s.layers.push_back(x);
  }
  s.final = n.norm(x, P + "norm.weight", c.rms_eps, false);
  s.raw_logits = n.linear(s.final, "lm_head.weight", c.vocab, c.hidden);
  s.logits = s.raw_logits;
  for (double &v : s.logits) v = c.logit_cap * std::tanh(v * c.logit_mult / c.logit_cap);
  return s;
}

}  // namespace xenithium::arch::muse_glimmer
