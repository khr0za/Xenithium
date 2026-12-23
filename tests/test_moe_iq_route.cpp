// Xenithium · gate for the GLM-5.3-Flash additions to the decode MoE: MoeRouteMode::sigmoid_norm with the
// selection bias, the floor and the scale; MoeShape::shared_gate = false (router of `experts` rows, shared weight 1);
// MoeShape::act_clamp in the routed and the shared experts.
// Host part (no queue; `--host` runs only this part):
//   1. moe_route_ref_logits against an independent copy of llama.cpp's rule (llama-graph.cpp build_moe_ffn: sigmoid,
//      exp_probs_b, the top k, ggml_sum_rows in double, the clamp floor, the scale), ties to the lowest id.
//   2. moe_route_ref (x . router) == moe_route_ref_logits on its own logits; route_bias reaches the reference.
//   3. moe_ref: h = bf16(silu(min(g, c)) clamp(u, -c, c)) on the bf16 g and u, the shared expert at weight 1.
// Device part:
//   4. moe_route, 288 experts, top-8, sigmoid_norm + bias + floor + scale, no shared gate, rows 1 .. 64, bf16 logits
//      with exact ties, tie blocks and near ties (one bf16 ulp): ids == moe_route_ref_logits, weights within 1e-6
//      relative (3e-6 on rows whose logits are near -12: the device exp's argument rounding), the whole route record
//      consistent, the same bits on a rerun. Also the shared gate column in sigmoid mode and the softmax path.
//   5. moe_decode on int4 synthetic experts (test_moe's), sigmoid_norm + bias, shared_gate false, act_clamp 10, inputs
//      large enough that the clamp acts: a small shape (EP and TP, rows 1 .. 32, two k splits), GLM's dims (4096 /
//      2048 / 288 / top-8 / 2048, TP, rows 1 and 4), two cards (TP2) when two are visible, and W4A8 with the clamp.
//      Bounds of test_moe: routing exact, h within 4 bf16 ulps of max(|ref|, rms) (<= 0.5 % off), out within 2 bf16 ulps of
//      max(|ref|, rms) (<= 1 % off) from the device's h, run to run bit for bit, cards bit for bit.
// DeepSeek-V4.1: MoeRouteMode::sqrt_softplus_norm, 384 experts, top-6, bias, floor 1e-20, scale 1.5.
//   Host: moe_route_ref_logits == an independent copy of llama.cpp's rule (sqrt(softplus), exp_probs_b, the top k,
//   sum + 1e-20, the scale) on rows with logits above 20 (softplus = l), near -30 (p ~ 3e-7) and equal-key pairs.
//   Device: moe_route == moe_route_ref_logits (ids exact, weights within 1e-5 relative), rows 1, 4, 32, the record
//   consistent, the same bits on a rerun.
// `--golden-ds` (host, external data): the same for DeepSeek's 40 layers (sqrt_softplus_norm, top-6). XEN_DS_GOLDEN,
// XEN_DS_GGUF (a shard of the GGUF).
// `--golden` (host, external data): the GLM router of the GGUF (rounded to bf16) on llama.cpp's golden inputs of the 42
// MoE layers: ids == the golden top-8, weights within 1e-3 relative. XEN_GLM_GOLDEN, XEN_GLM_GGUF. Each skips when its
// variables are unset.
// The router weights are sparse with grid values and x is on a 1/8 grid, so every fp32 router sum is exact and the
// device's logits equal the reference's: the routing compare does not depend on the GEMM's summation order.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <initializer_list>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "xenithium/kernels/moe/moe.hpp"
#include "xenithium/kernels/comm/wire.hpp"
#include "xenithium/kernels/pack.hpp"
#include "xenithium/model/gguf.hpp"
#include "xenithium/rt/fabric.hpp"

namespace {
namespace k = xenithium::kernels;
using bf16 = sycl::ext::oneapi::bfloat16;

int g_failures = 0;
void expect(bool ok, const std::string &what) {
  std::printf("[%s] %s\n", ok ? "PASS" : "FAIL", what.c_str());
  if (!ok) ++g_failures;
}
float bfv(float v) { return k::bf16_value(k::bf16_bits(v)); }
double rel_err(float a, float ref) { return std::fabs(static_cast<double>(a) - ref) / std::max(std::fabs(static_cast<double>(ref)), 1e-30); }

constexpr float kGlmScale = 2.5f, kGlmFloor = 6.103515625e-5f, kGlmClamp = 10.f;

// ---- 1. llama.cpp's GLM router, simple loops ---------------------------------------------------------------------
// probs = sigmoid(logits) (f32); selection = probs + exp_probs_b; argsort desc, the first k (ties: the lowest id);
// weights = probs[ids]; sum = ggml_sum_rows (double accumulation, stored as f32); clamp(sum, floor, inf); weights / sum;
// weights * scale when scale is not 0 or 1.
void llama_route(const float *l, const float *b, int E, int K, float floor, float scale, int *ids, float *w) {
  std::vector<float> probs(E), sel(E);
  for (int e = 0; e < E; ++e) {
    probs[e] = 1.0f / (1.0f + std::exp(-l[e]));
    sel[e] = b ? probs[e] + b[e] : probs[e];
  }
  std::vector<bool> used(E, false);
  for (int j = 0; j < K; ++j) {
    int best = -1;
    for (int e = 0; e < E; ++e)
      if (!used[e] && (best < 0 || sel[e] > sel[best])) best = e;
    ids[j] = best;
    used[best] = true;
  }
  double sum = 0;
  for (int j = 0; j < K; ++j) sum += probs[ids[j]];
  float s = static_cast<float>(sum);
  if (s < floor) s = floor;
  for (int j = 0; j < K; ++j) {
    w[j] = probs[ids[j]] / s;
    if (scale != 0.f && scale != 1.f) w[j] *= scale;
  }
}

// DeepSeek: probs = sqrt(softplus(logits)) (ggml: l > 20 gives l), selection = probs + exp_probs_b, the first k of
// argsort desc; weights = probs[ids] / (ggml_sum_rows (double) + 1e-20) * scale.
float ds_p(float l) { return std::sqrt(l > 20.0f ? l : log1pf(expf(l))); }
void llama_route_ds(const float *l, const float *b, int E, int K, float scale, int *ids, float *w) {
  std::vector<float> probs(E), sel(E);
  for (int e = 0; e < E; ++e) {
    probs[e] = ds_p(l[e]);
    sel[e] = b ? probs[e] + b[e] : probs[e];
  }
  std::vector<bool> used(E, false);
  for (int j = 0; j < K; ++j) {
    int best = -1;
    for (int e = 0; e < E; ++e)
      if (!used[e] && (best < 0 || sel[e] > sel[best])) best = e;
    ids[j] = best;
    used[best] = true;
  }
  double sum = 0;
  for (int j = 0; j < K; ++j) sum += probs[ids[j]];
  const float s = static_cast<float>(sum) * 1.0f + 1e-20f;
  for (int j = 0; j < K; ++j) w[j] = probs[ids[j]] / s * scale;
}

// ---- route test data -----------------------------------------------------------------------------------------------
// Bias [E]: U(-0.25, 0.25), with equal-bias pairs (e, e + 1) for e = 40, 60, ..., 260 and a block 100..119 of bias 0.4.
// Logits [rows][E], bf16 values. Row kinds by r % 8:
//   0, 6, 7 random N(0, 2) in [-7, 7];  1 the equal-bias pairs at the same high logit, the other experts low (N(-4, 1)):
//   exact ties inside the top k;  2 the bias block at logit 7 (20 equal keys above every other: the 8 lowest ids);
//   3 the equal-bias pairs one bf16 ulp apart, high, the other experts low (near ties inside the top k);  4 every logit near -12 (the floor acts at 6.1e-5),
//     the equal-bias experts at equal logits;  5 every logit in [-4, -3] (the floor acts when the floor is 0.5).
// A random row is drawn again while two of its top k + 1 keys differ by less than 1e-6 (relative) and are not equal:
// the device's exp may move a key by a few fp32 ulps, so only exact ties and clear gaps are compared.
struct RouteData {
  int E = 0, rows = 0;
  std::vector<float> bias, logits;  // logits [rows][E]
  std::vector<int> kind;  // per row
};
bool is_tie_pair(int e) { return e >= 40 && e <= 261 && (e - 40) % 20 <= 1; }
float bf_next(float v, int dir) {  // the next bf16 value up (+1) or down (-1)
  uint16_t b = k::bf16_bits(v);
  const bool neg = (b & 0x8000u) != 0;
  b = static_cast<uint16_t>(((dir > 0) != neg) ? b + 1 : b - 1);
  return k::bf16_value(b);
}
// Keys of a row as the reference computes them, sorted descending (ties by id).
std::vector<std::pair<float, int>> row_keys(const float *l, const float *b, int E) {
  std::vector<std::pair<float, int>> v(E);
  for (int e = 0; e < E; ++e) {
    const float p = 1.f / (1.f + std::exp(-l[e]));
    v[e] = {b ? p + b[e] : p, e};
  }
  std::stable_sort(v.begin(), v.end(), [](const auto &a, const auto &c) { return a.first > c.first; });
  return v;
}
// Equal keys must come from equal (logit, bias) pairs: then every implementation ties them.
bool clear_gaps(const float *l, const float *b, int E, int K) {
  const auto v = row_keys(l, b, E);
  for (int j = 0; j < K && j + 1 < E; ++j) {
    const float a = v[j].first, c = v[j + 1].first;
    const int ia = v[j].second, ic = v[j + 1].second;
    if (a == c && (l[ia] != l[ic] || (b && b[ia] != b[ic]))) return false;
    if (a != c && std::fabs(a - c) < 1e-6f * std::max(std::fabs(a), 1e-3f)) return false;
  }
  return true;
}
RouteData make_route_data(int E, int K, int rows, uint32_t seed) {
  RouteData d;
  d.E = E, d.rows = rows;
  std::mt19937 rng(seed);
  std::uniform_real_distribution<float> ub(-0.25f, 0.25f);
  d.bias.resize(E);
  for (auto &v : d.bias) v = ub(rng);
  for (int e = 0; e < E; ++e)
    if (is_tie_pair(e) && (e - 40) % 20 == 1) d.bias[e] = d.bias[e - 1];
  for (int e = 100; e < std::min(E, 120); ++e) d.bias[e] = 0.4f;
  d.logits.assign(static_cast<size_t>(rows) * E, 0.f);
  d.kind.resize(rows);
  std::normal_distribution<float> nd(0.f, 2.f);
  std::uniform_real_distribution<float> lo(-12.5f, -11.8f), mid(-4.f, -3.f);
  for (int r = 0; r < rows; ++r) {
    float *l = &d.logits[static_cast<size_t>(r) * E];
    const int kind = r % 8;
    d.kind[r] = kind;
    for (int tries = 0;; ++tries) {
      const float shift = kind == 1 || kind == 3 ? -4.f : 0.f, sd = kind == 1 || kind == 3 ? 0.5f : 1.f;
      for (int e = 0; e < E; ++e) l[e] = bfv(std::clamp(shift + sd * nd(rng), -7.f, 7.f));
      if (kind == 1)
        for (int e = 40; e + 1 < E && e <= 260; e += 20) l[e] = l[e + 1] = bfv(5.f + 0.25f * static_cast<float>((e / 20) % 4));
      if (kind == 2)
        for (int e = 100; e < std::min(E, 120); ++e) l[e] = 7.f;
      if (kind == 3)
        for (int e = 40; e + 1 < E && e <= 260; e += 20) {
          l[e] = bfv(2.f + 0.37f * static_cast<float>((e / 20) % 5));
          l[e + 1] = bf_next(l[e], (e / 20) % 2 ? 1 : -1);
        }
      if (kind == 4) {
        for (int e = 0; e < E; ++e) l[e] = bfv(lo(rng));
        for (int e = 0; e < E; ++e)
          if (is_tie_pair(e) && (e - 40) % 20 == 1) l[e] = l[e - 1];
        for (int e = 100; e < std::min(E, 120); ++e) l[e] = -12.f;
      }
      if (kind == 5) {
        for (int e = 0; e < E; ++e) l[e] = bfv(mid(rng));
        for (int e = 100; e < std::min(E, 120); ++e) l[e] = -3.5f;
      }
      if (clear_gaps(l, d.bias.data(), E, K) && clear_gaps(l, nullptr, E, K)) break;
      if (tries > 200) {
        std::printf("[FAIL] route data: row %d (kind %d) has no clear key gaps after 200 draws\n", r, kind);
        ++g_failures;
        break;
      }
    }
  }
  return d;
}
k::MoeShape route_shape(int E, int K, bool bias, float floor, bool shared_gate) {
  k::MoeShape s;
  s.hidden = 128, s.inter = 128, s.experts = E, s.topk = K, s.shared_inter = 128;
  s.cards = 1, s.card = 0, s.tp = true;  // tp: the list holds every expert
  s.route = k::MoeRouteMode::sigmoid_norm;
  s.route_scale = kGlmScale, s.route_floor = floor, s.route_bias = bias, s.shared_gate = shared_gate;
  return s;
}

// ---- host checks ---------------------------------------------------------------------------------------------------
void host_route_vs_llama() {
  const int E = 288, K = 8, rows = 64;
  const RouteData d = make_route_data(E, K, rows, 31u);
  for (int bias = 0; bias < 2; ++bias)
    for (float floor : {kGlmFloor, 0.5f}) {
      const k::MoeShape s = route_shape(E, K, bias, floor, false);
      k::MoeRefOut o;
      k::moe_route_ref_logits(s, rows, d.logits.data(), E, bias ? d.bias.data() : nullptr, o);
      size_t bad_ids = 0;
      double worst = 0;
      int floored = 0;
      for (int r = 0; r < rows; ++r) {
        int ids[k::kMoeMaxTopk];
        float w[k::kMoeMaxTopk];
        llama_route(&d.logits[static_cast<size_t>(r) * E], bias ? d.bias.data() : nullptr, E, K, floor, kGlmScale, ids, w);
        double sum = 0;
        for (int j = 0; j < K; ++j) {
          bad_ids += o.ids[static_cast<size_t>(r) * K + j] != ids[j];
          worst = std::max(worst, rel_err(o.topw[static_cast<size_t>(r) * K + j], w[j]));
          sum += 1.0 / (1.0 + std::exp(-static_cast<double>(d.logits[static_cast<size_t>(r) * E + ids[j]])));
        }
        floored += sum < floor;
      }
      char what[240];
      std::snprintf(what, sizeof what, "host: moe_route_ref_logits == llama.cpp's rule (288 experts, top-8, bias %d, floor %.3g: %d of 64 rows floored): %zu ids differ, weights worst %.2e relative (<= 1e-6)",
                    bias, floor, floored, bad_ids, worst);
      expect(bad_ids == 0 && worst <= 1e-6 && floored > 0, what);
    }
  {  // the tie rules on their own rows: kind 1 / 4 pairs adjacent, lower id first; kind 2 = experts 100..107
    const k::MoeShape s = route_shape(E, K, true, kGlmFloor, false);
    k::MoeRefOut o;
    k::moe_route_ref_logits(s, rows, d.logits.data(), E, d.bias.data(), o);
    bool ok = true;
    int pairs = 0;
    for (int r = 0; r < rows; ++r) {
      const int *ids = &o.ids[static_cast<size_t>(r) * K];
      if (d.kind[r] == 2)
        for (int j = 0; j < K; ++j) ok &= ids[j] == 100 + j;
      if (d.kind[r] == 1)
        for (int j = 0; j + 1 < K; ++j)
          if (is_tie_pair(ids[j]) && (ids[j] - 40) % 20 == 0 && ids[j + 1] == ids[j] + 1) ++pairs;
    }
    char what[160];
    std::snprintf(what, sizeof what, "host: ties go to the lowest id (tie block -> experts 100..107; %d equal-key pairs adjacent, lower id first)", pairs);
    expect(ok && pairs >= 16, what);
  }
}

// DeepSeek route data: E 384, bias U(-0.25, 0.25) with equal-bias pairs (e, e + 1), e = 40, 60, ..., 360. Row kinds
// by r % 4: 0 random N(0, 2); 1 the pairs at equal high logits (exact ties in the top k); 2 six experts at logits
// 21..26 (softplus = l), the rest N(0, 2); 3 every logit near -30 (p ~ 3e-7, the sum near 2e-6). Rows are drawn again
// until the keys of ranks 0..k differ by more than 1e-5 (relative) or are exact ties of equal (logit, bias) pairs.
constexpr float kDsScale = 1.5f, kDsFloor = 1e-20f;
RouteData make_route_data_ds(int E, int K, int rows, uint32_t seed) {
  RouteData d;
  d.E = E, d.rows = rows;
  std::mt19937 rng(seed);
  std::uniform_real_distribution<float> ub(-0.25f, 0.25f), deep(-30.5f, -29.5f);
  std::normal_distribution<float> nd(0.f, 2.f);
  auto pair_lo = [](int e) { return e >= 40 && e <= 360 && e % 20 == 0; };
  d.bias.resize(E);
  for (auto &v : d.bias) v = ub(rng);
  for (int e = 0; e + 1 < E; ++e)
    if (pair_lo(e)) d.bias[e + 1] = d.bias[e];
  d.logits.assign(static_cast<size_t>(rows) * E, 0.f);
  d.kind.resize(rows);
  for (int r = 0; r < rows; ++r) {
    float *l = &d.logits[static_cast<size_t>(r) * E];
    const int kind = r % 4;
    d.kind[r] = kind;
    for (int tries = 0;; ++tries) {
      for (int e = 0; e < E; ++e) l[e] = kind == 3 ? deep(rng) : std::clamp(nd(rng), -7.f, 7.f);
      if (kind == 1)
        for (int e = 40; e + 1 < E && e <= 360; e += 20) l[e] = l[e + 1] = 5.f + 0.25f * static_cast<float>((e / 20) % 4);
      if (kind == 2)
        for (int j = 0; j < 6; ++j) l[7 + 50 * j] = 21.f + static_cast<float>(j) + 0.1f * nd(rng);
      if (kind == 3)
        for (int e = 0; e + 1 < E; ++e)
          if (pair_lo(e)) l[e + 1] = l[e];
      std::vector<std::pair<float, int>> v(E);
      for (int e = 0; e < E; ++e) v[e] = {ds_p(l[e]) + d.bias[e], e};
      std::stable_sort(v.begin(), v.end(), [](const auto &a, const auto &c) { return a.first > c.first; });
      bool ok = true;
      for (int j = 0; j < K && ok; ++j) {
        const float a = v[j].first, c = v[j + 1].first;
        const int ia = v[j].second, ic = v[j + 1].second;
        if (a == c) ok = l[ia] == l[ic] && d.bias[ia] == d.bias[ic];
        else ok = std::fabs(a - c) > 1e-5f * std::max(std::fabs(a), 1e-3f);
      }
      if (ok) break;
      if (tries > 200) {
        std::printf("[FAIL] ds route data: row %d (kind %d) has no clear key gaps after 200 draws\n", r, kind);
        ++g_failures;
        break;
      }
    }
  }
  return d;
}
k::MoeShape route_shape_ds(int E, int K) {
  k::MoeShape s = route_shape(E, K, true, kDsFloor, false);
  s.route = k::MoeRouteMode::sqrt_softplus_norm;
  s.route_scale = kDsScale;
  return s;
}
void host_route_ds() {
  const int E = 384, K = 6, rows = 64;
  const RouteData d = make_route_data_ds(E, K, rows, 41u);
  const k::MoeShape s = route_shape_ds(E, K);
  k::MoeRefOut o;
  k::moe_route_ref_logits(s, rows, d.logits.data(), E, d.bias.data(), o);
  size_t bad_ids = 0;
  double worst = 0;
  int lin = 0, pairs = 0;
  for (int r = 0; r < rows; ++r) {
    int ids[k::kMoeMaxTopk];
    float w[k::kMoeMaxTopk];
    llama_route_ds(&d.logits[static_cast<size_t>(r) * E], d.bias.data(), E, K, kDsScale, ids, w);
    for (int j = 0; j < K; ++j) {
      bad_ids += o.ids[static_cast<size_t>(r) * K + j] != ids[j];
      worst = std::max(worst, rel_err(o.topw[static_cast<size_t>(r) * K + j], w[j]));
      lin += d.logits[static_cast<size_t>(r) * E + ids[j]] > 20.f;
      if (j + 1 < K && ids[j + 1] == ids[j] + 1 && ids[j] >= 40 && ids[j] % 20 == 0) ++pairs;
    }
  }
  char what[240];
  std::snprintf(what, sizeof what, "host ds: moe_route_ref_logits sqrt_softplus_norm == llama.cpp's rule (384 experts, top-6, bias, + 1e-20, scale 1.5): %zu ids differ, weights worst %.2e relative (<= 1e-6); %d picks above 20, %d tie pairs",
                bad_ids, worst, lin, pairs);
  expect(bad_ids == 0 && worst <= 1e-6 && lin >= 16 && pairs >= 8, what);
}

// A tiny float model for the host checks of moe_route_ref and moe_ref (no quantisation: the reference takes floats).
struct TinyModel {
  k::MoeShape s;
  k::MoeRefWeights w;
  std::vector<k::MoeRefExpert> ex;
};
TinyModel make_tiny(uint32_t seed) {
  TinyModel m;
  const int H = 128, I = 64, SI = 64, E = 16, K = 4;
  m.s = route_shape(E, K, true, kGlmFloor, false);
  m.s.hidden = H, m.s.inter = I, m.s.shared_inter = SI, m.s.act_clamp = kGlmClamp;
  std::mt19937 rng(seed);
  std::normal_distribution<float> nd(0.f, 1.f);
  auto fill = [&](std::vector<float> &v, size_t n, float sd) {
    v.resize(n);
    for (auto &x : v) x = bfv(nd(rng) * sd);
  };
  fill(m.w.router, static_cast<size_t>(E) * H, 0.1f);
  fill(m.w.route_bias, E, 0.2f);
  fill(m.w.s_gate, static_cast<size_t>(SI) * H, 0.2f);
  fill(m.w.s_up, static_cast<size_t>(SI) * H, 0.2f);
  fill(m.w.s_down, static_cast<size_t>(H) * SI, 0.1f);
  m.ex.resize(E);
  for (auto &e : m.ex) {
    fill(e.gate, static_cast<size_t>(H) * I, 0.2f);
    fill(e.up, static_cast<size_t>(H) * I, 0.2f);
    fill(e.down, static_cast<size_t>(I) * H, 0.1f);
  }
  for (auto &e : m.ex) m.w.experts.push_back(&e);
  return m;
}
void host_ref_checks() {
  TinyModel m = make_tiny(41u);
  const int H = m.s.hidden, I = m.s.inter, SI = m.s.shared_inter, K = m.s.topk, rows = 3;
  std::mt19937 rng(43u);
  std::normal_distribution<float> nd(0.f, 3.f);
  std::vector<float> x(static_cast<size_t>(rows) * H);
  for (auto &v : x) v = bfv(nd(rng));
  {  // 2. moe_route_ref == moe_route_ref_logits on the fp32 router logits, with the bias
    // (not on a.logits: those are rounded to bf16, and sigmoid_norm takes the fp32 logits)
    const int E = m.s.experts;
    std::vector<float> lg(static_cast<size_t>(rows) * E);
    for (int r = 0; r < rows; ++r)
      for (int e = 0; e < E; ++e) {
        double acc = 0;
        for (int i = 0; i < H; ++i) acc += static_cast<double>(x[static_cast<size_t>(r) * H + i]) * m.w.router[static_cast<size_t>(e) * H + i];
        lg[static_cast<size_t>(r) * E + e] = static_cast<float>(acc);
      }
    k::MoeRefOut a, b;
    k::moe_route_ref(m.s, rows, x.data(), m.w, a);
    k::moe_route_ref_logits(m.s, rows, lg.data(), E, m.w.route_bias.data(), b);
    k::MoeRefOut nb;
    k::MoeShape s0 = m.s;
    s0.route_bias = false;
    k::moe_route_ref(s0, rows, x.data(), m.w, nb);
    expect(a.ids == b.ids && a.topw == b.topw && a.ids != nb.ids,
           "host: moe_route_ref == moe_route_ref_logits on the fp32 router logits; the bias changes the routing of this data");
  }
  // 3. moe_ref's h and out against plain loops (clamp 10, shared weight 1)
  k::MoeRefOut o;
  k::moe_ref(m.s, rows, x.data(), m.w, o);
  const float c = m.s.act_clamp;
  auto act = [&](double g, double u, bool &clamped) {
    float gb = bfv(static_cast<float>(g)), ub = bfv(static_cast<float>(u));
    clamped |= gb > c || ub > c || ub < -c;
    gb = std::min(gb, c);
    ub = std::clamp(ub, -c, c);
    return bfv(gb / (1.f + std::exp(-gb)) * ub);
  };
  size_t hbad = 0, nclamp = 0, nh = 0;
  double worst = 0;
  for (int r = 0; r < rows; ++r) {
    const float *xr = &x[static_cast<size_t>(r) * H];
    std::vector<double> out(H, 0.0);
    for (int j = 0; j < K; ++j) {
      const int e = o.ids[static_cast<size_t>(r) * K + j];
      const k::MoeRefExpert &ex = m.ex[e];
      std::vector<float> h(I);
      for (int n = 0; n < I; ++n) {
        double g = 0, u = 0;
        for (int kk = 0; kk < H; ++kk) g += static_cast<double>(xr[kk]) * ex.gate[static_cast<size_t>(kk) * I + n], u += static_cast<double>(xr[kk]) * ex.up[static_cast<size_t>(kk) * I + n];
        bool cl = false;
        h[n] = act(g, u, cl);
        nclamp += cl, ++nh;
        hbad += h[n] != o.h.at({r, e})[n];
      }
      for (int n = 0; n < H; ++n) {
        double y = 0;
        for (int kk = 0; kk < I; ++kk) y += static_cast<double>(h[kk]) * ex.down[static_cast<size_t>(kk) * H + n];
        out[n] += static_cast<double>(o.topw[static_cast<size_t>(r) * K + j]) * y;
      }
    }
    std::vector<float> hs(SI);
    for (int n = 0; n < SI; ++n) {
      double g = 0, u = 0;
      for (int kk = 0; kk < H; ++kk) g += static_cast<double>(xr[kk]) * m.w.s_gate[static_cast<size_t>(n) * H + kk], u += static_cast<double>(xr[kk]) * m.w.s_up[static_cast<size_t>(n) * H + kk];
      bool cl = false;
      hs[n] = act(g, u, cl);
      nclamp += cl, ++nh;
      hbad += hs[n] != o.h.at({r, -1})[n];
    }
    for (int n = 0; n < H; ++n) {
      double y = 0;
      for (int kk = 0; kk < SI; ++kk) y += static_cast<double>(hs[kk]) * m.w.s_down[static_cast<size_t>(n) * SI + kk];
      out[n] += y;  // weight 1: no shared gate
    }
    double ss = 0;
    for (int n = 0; n < H; ++n) ss += out[n] * out[n];
    const double rms = std::sqrt(ss / H);
    for (int n = 0; n < H; ++n)
      worst = std::max(worst, std::fabs(o.out[static_cast<size_t>(r) * H + n] - out[n]) / std::max({std::fabs(out[n]), rms, 1e-30}));
  }
  // (h: <= 2 differ - the two files' exp may round apart by an ulp; a wrong clamp moves a few % of the h)
  char what[240];
  std::snprintf(what, sizeof what, "host: moe_ref clamp 10 + shared weight 1 == plain loops: %zu of %zu h differ (<= 2), clamp acts on %.1f %% of (g, u) (> 5 %%), out worst %.2e (< 1/200: one bf16 rounding)",
                hbad, nh, 100.0 * nclamp / std::max<size_t>(1, nh), worst);
  expect(hbad <= 2 && nclamp * 20 > nh && worst < 1.0 / 200, what);
}

// ---- 4. device route -----------------------------------------------------------------------------------------------
// The route record against the reference's ids / weights: the list, masks, weight table, slots, shared gate.
struct RecordCheck {
  size_t bad_ids = 0;
  double worst = 0, worst_low = 0;  // weights' relative error: ordinary rows, rows near -12
  bool record = true;
};
RecordCheck check_record(const k::MoeRoute &rt, const k::MoeShape &s, int rows, const k::MoeRefOut &o, const RouteData *d, float shared_want) {
  RecordCheck c;
  const int K = s.topk, M = k::row_shape(rows);
  const bool wide = M > k::kStepRows32;
  std::map<int, std::pair<uint32_t, uint32_t>> want;  // expert -> masks (rows 0-31, 32-63)
  for (int r = 0; r < rows; ++r)
    for (int j = 0; j < K; ++j) {
      const int e = o.ids[static_cast<size_t>(r) * K + j];
      c.bad_ids += rt.ids[r][j] != e;
      const double er = rel_err(rt.topw[r][j], o.topw[static_cast<size_t>(r) * K + j]);
      if (d && d->kind[r] == 4) c.worst_low = std::max(c.worst_low, er);
      else c.worst = std::max(c.worst, er);
      auto &mk = want[e];
      (r < 32 ? mk.first : mk.second) |= 1u << (r & 31);
    }
  if (c.bad_ids) return c;
  c.record &= rt.count == static_cast<int>(want.size());
  int u = 0;
  for (const auto &[e, mk] : want) {  // ascending expert id
    if (u >= rt.count) break;
    c.record &= rt.expert[u] == e && rt.mask[u] == mk.first && (!wide || rt.mask_hi[0][u] == mk.second);
    for (int r = 0; r < rows; ++r) {
      const bool in = r < 32 ? (mk.first >> r) & 1u : (mk.second >> (r - 32)) & 1u;
      float w = 0.f;
      for (int j = 0; j < K; ++j)
        if (rt.ids[r][j] == e) w = rt.topw[r][j];
      if (in || !wide) c.record &= rt.weight[r][u] == w;  // (the 64-row shape writes a row's own slots only)
    }
    ++u;
  }
  for (int r = 0; r < rows; ++r) {
    c.record &= rt.row_n[r] == K && (shared_want < 0.f || rt.shared_gate[r] == shared_want);
    for (int j = 0; j < K; ++j) {
      const int slot = rt.row_slot[r][j];
      c.record &= slot >= 0 && slot < rt.count && (j == 0 || slot > rt.row_slot[r][j - 1]);
      bool mine = false;
      for (int jj = 0; jj < K; ++jj) mine |= slot >= 0 && slot < rt.count && rt.expert[slot] == rt.ids[r][jj];
      c.record &= mine;
    }
  }
  return c;
}
void device_route(sycl::queue &q) {
  const int E = 288, K = 8, rows_max = k::kMoeRows;
  const RouteData d = make_route_data(E, K, rows_max, 51u);
  const int ld_gate = (E + 1 + 15) / 16 * 16;  // with the shared gate's column (304)
  float *logits = sycl::malloc_device<float>(static_cast<size_t>(rows_max) * ld_gate, q);
  float *bias = sycl::malloc_device<float>(E, q);
  auto *rt_d = static_cast<k::MoeRoute *>(sycl::malloc_device(sizeof(k::MoeRoute), q));
  q.memcpy(bias, d.bias.data(), E * 4).wait();
  auto upload = [&](int ld, float gate_logit) {
    std::vector<float> l(static_cast<size_t>(rows_max) * ld, 0.f);
    for (int r = 0; r < rows_max; ++r) {
      std::copy_n(&d.logits[static_cast<size_t>(r) * E], E, &l[static_cast<size_t>(r) * ld]);
      if (ld > E) l[static_cast<size_t>(r) * ld + E] = bfv(gate_logit + 0.25f * static_cast<float>(r % 7));
    }
    q.memcpy(logits, l.data(), l.size() * 4).wait();
    return l;
  };
  k::MoeRoute rt{}, rt2{};
  auto run = [&](const k::MoeShape &s, int rows, int ld, const float *b, k::MoeRoute &out) {
    q.memset(rt_d, 0xff, sizeof(k::MoeRoute)).wait();
    k::moe_route(q, s, rows, logits, ld, nullptr, rt_d, b);
    q.wait_and_throw();
    q.memcpy(&out, rt_d, sizeof out).wait();
  };
  // GLM: no shared gate column (ld = experts), sigmoid_norm, bias, floor, scale
  upload(E, 0.f);
  for (int bias_on = 1; bias_on >= 0; --bias_on)
    for (float floor : {kGlmFloor, 0.5f})
      for (int rows : {1, 4, 5, 13, 32, 64}) {
        if (!bias_on && floor != kGlmFloor && rows != 32) continue;
        const k::MoeShape s = route_shape(E, K, bias_on, floor, false);
        k::MoeRefOut o;
        k::moe_route_ref_logits(s, rows, d.logits.data(), E, bias_on ? d.bias.data() : nullptr, o);
        run(s, rows, E, bias_on ? bias : nullptr, rt);
        const RecordCheck c = check_record(rt, s, rows, o, &d, 1.f);
        run(s, rows, E, bias_on ? bias : nullptr, rt2);
        const bool same = std::memcmp(&rt, &rt2, sizeof rt) == 0;
        char what[300];
        std::snprintf(what, sizeof what,
                      "device route: 288 experts top-8 sigmoid_norm, bias %d, floor %.3g, scale 2.5, no shared gate, rows %d: ids %s (%zu differ), weights worst %.2e (<= 1e-6), near -12 %.2e (<= 3e-6), record %s, rerun %s",
                      bias_on, floor, rows, c.bad_ids ? "DIFFER" : "== reference", c.bad_ids, c.worst, c.worst_low, c.record ? "consistent" : "INCONSISTENT",
                      same ? "bit-identical" : "DIFFERS");
        expect(c.bad_ids == 0 && c.worst <= 1e-6 && c.worst_low <= 3e-6 && c.record && same, what);
      }
  {  // MoeShape::iq: the record's hot list = the slots whose blob is not null, ascending (moe_iq's XEN_IQ_GRID6 grid)
    std::vector<const uint8_t *> bl(E);
    for (int e = 0; e < E; ++e) bl[e] = e % 3 == 1 ? nullptr : reinterpret_cast<const uint8_t *>(static_cast<uintptr_t>(4096) * (e + 1));  // never read
    auto **bl_d = sycl::malloc_device<const uint8_t *>(E, q);
    q.memcpy(bl_d, bl.data(), E * sizeof(bl[0])).wait();
    k::MoeShape s = route_shape(E, K, true, kGlmFloor, false);
    s.iq = true;
    for (int rows : {1, 12, 32, 64}) {
      q.memset(rt_d, 0xff, sizeof(k::MoeRoute)).wait();
      k::moe_route(q, s, rows, logits, E, bl_d, rt_d, bias);
      q.wait_and_throw();
      q.memcpy(&rt, rt_d, sizeof rt).wait();
      int n = 0;
      bool ok = rt.count >= K && rt.count <= rows * K;
      for (int u = 0; ok && u < rt.count; ++u) {
        ok &= rt.blob[u] == bl[rt.expert[u]];
        if (rt.blob[u]) ok &= rt.hot[n] == u, ++n;
      }
      ok &= rt.hot_n == n && (rows < 12 || (n > 0 && n < rt.count));
      char what[200];
      std::snprintf(what, sizeof what, "device route, MoeShape::iq, rows %d: the hot list = the %d slots with a blob of %d, ascending (hot_n %d)", rows, n,
                    rt.count, rt.hot_n);
      expect(ok, what);
    }
    sycl::free(bl_d, q);
  }
  {  // the shared gate column in sigmoid mode (ld 304): shared_gate = sigmoid(bf16 logit), routing unchanged
    const auto l = upload(ld_gate, -1.f);
    const k::MoeShape s = route_shape(E, K, true, kGlmFloor, true);
    const int rows = 8;
    k::MoeRefOut o;
    k::moe_route_ref_logits(s, rows, l.data(), ld_gate, d.bias.data(), o);
    run(s, rows, ld_gate, bias, rt);
    const RecordCheck c = check_record(rt, s, rows, o, &d, -1.f);  // (the gate: below)
    double gw = 0;
    for (int r = 0; r < rows; ++r) {
      const float g = l[static_cast<size_t>(r) * ld_gate + E];
      gw = std::max(gw, rel_err(rt.shared_gate[r], 1.f / (1.f + std::exp(-g))));
    }
    char what[200];
    std::snprintf(what, sizeof what, "device route: sigmoid_norm with the shared gate column (ld 304): ids %s, record %s, shared gate worst %.2e (<= 1e-6)",
                  c.bad_ids ? "DIFFER" : "== reference", c.record ? "consistent" : "INCONSISTENT", gw);
    expect(c.bad_ids == 0 && c.worst <= 1e-6 && c.record && gw <= 1e-6, what);
    // the softmax path on the same logits (the default MoeShape route fields): moe_route_ref_logits' softmax branch
    k::MoeShape sm = s;
    sm.route = k::MoeRouteMode::softmax_topk, sm.route_bias = false, sm.route_scale = 1.f, sm.route_floor = 0.f;
    k::MoeRefOut os;
    k::moe_route_ref_logits(sm, rows, l.data(), ld_gate, nullptr, os);
    run(sm, rows, ld_gate, nullptr, rt);
    size_t bad = 0;
    double wa = 0;
    for (int r = 0; r < rows; ++r)
      for (int j = 0; j < K; ++j) {
        bad += rt.ids[r][j] != os.ids[static_cast<size_t>(r) * K + j];
        wa = std::max(wa, static_cast<double>(std::fabs(rt.topw[r][j] - os.topw[static_cast<size_t>(r) * K + j])));
      }
    std::snprintf(what, sizeof what, "device route: softmax_topk on the same logits == moe_route_ref_logits (%zu ids differ, weights worst %.2e absolute, <= 1e-5)", bad, wa);
    expect(bad == 0 && wa <= 1e-5, what);
  }
  {  // shapes the route refuses
    auto refused = [&](k::MoeShape s, int ld, const float *b) {
      try {
        k::moe_route(q, s, 4, logits, ld, nullptr, rt_d, b);
      } catch (const std::invalid_argument &) {
        return true;
      }
      return false;
    };
    const k::MoeShape s = route_shape(E, K, true, kGlmFloor, false);
    k::MoeShape big_k = s, gate = s;
    big_k.topk = 17;
    gate.shared_gate = true;
    expect(refused(s, E, nullptr) && refused(big_k, E, bias) && refused(gate, E, bias), "device route: refused without the bias, with topk 17, and with a shared gate on ld = experts");
  }
  q.wait();
  sycl::free(logits, q);
  sycl::free(bias, q);
  sycl::free(rt_d, q);
}

// ---- 5. moe_decode -------------------------------------------------------------------------------------------------
// test_moe's synthetic experts and helpers.
struct Cmp {
  double scaled = 0;
  size_t off = 0, n = 0;
};
Cmp compare(const std::vector<uint16_t> &a, const std::vector<float> &ref, size_t row) {
  Cmp c;
  c.n = a.size();
  for (size_t r0 = 0; r0 < a.size(); r0 += row) {
    double ss = 0;
    for (size_t i = r0; i < r0 + row; ++i) ss += static_cast<double>(ref[i]) * ref[i];
    const double rms = std::sqrt(ss / static_cast<double>(row));
    for (size_t i = r0; i < r0 + row; ++i) {
      const double dv = std::fabs(k::bf16_value(a[i]) - ref[i]);
      c.off += k::bf16_value(a[i]) != ref[i];
      c.scaled = std::max(c.scaled, dv / std::max({static_cast<double>(std::fabs(ref[i])), rms, 1e-30}));
    }
  }
  return c;
}
std::string cmp_text(const Cmp &c) {
  char b[128];
  std::snprintf(b, sizeof b, "worst %.2e of max(|ref|, rms), %zu / %zu differ (%.3f %%)", c.scaled, c.off, c.n, 100.0 * c.off / std::max<size_t>(1, c.n));
  return b;
}
bool cmp_ok(const Cmp &c) { return c.scaled <= 1.0 / 128 && c.off * 100 <= c.n; }

struct Expert {
  std::vector<uint8_t> blob;
  k::MoeRefExpert ref;
};
k::MoeBlobLayout layout_of(int H, int I, size_t *stride) {
  k::MoeBlobLayout l;
  l.gu_codes = 0;
  l.dn_codes = static_cast<size_t>(H) * 2 * I / 2;
  l.gu_scales = l.dn_codes + static_cast<size_t>(I) * H / 2;
  l.dn_scales = l.gu_scales + static_cast<size_t>(H / 128) * 2 * I * 2;
  *stride = (l.dn_scales + static_cast<size_t>(I / 128) * H * 2 + 4095) / 4096 * 4096;
  return l;
}
void gptq(std::mt19937 &rng, int n, int kk, float smax, std::vector<uint32_t> &qw, std::vector<sycl::half> &sc, std::vector<float> &deq) {
  qw.resize(static_cast<size_t>(kk / 8) * n);
  sc.resize(static_cast<size_t>(kk / 128) * n);
  deq.resize(static_cast<size_t>(kk) * n);
  for (auto &v : qw) v = static_cast<uint32_t>(rng());
  std::uniform_real_distribution<float> us(0.5f * smax, smax);
  for (auto &v : sc) v = sycl::half(us(rng));
  for (int r = 0; r < kk; ++r)
    for (int c = 0; c < n; ++c) {
      const int qv = static_cast<int>((qw[static_cast<size_t>(r / 8) * n + c] >> (4 * (r % 8))) & 15u);
      deq[static_cast<size_t>(r) * n + c] = static_cast<float>(qv - 8) * static_cast<float>(sc[static_cast<size_t>(r / 128) * n + c]);
    }
}
Expert make_expert(std::mt19937 &rng, int H, int I, const k::MoeBlobLayout &lay, size_t stride) {
  Expert e;
  std::vector<uint32_t> qg, qu, qd;
  std::vector<sycl::half> sg, su, sd;
  gptq(rng, I, H, 0.02f, qg, sg, e.ref.gate);
  gptq(rng, I, H, 0.02f, qu, su, e.ref.up);
  gptq(rng, H, I, 0.02f, qd, sd, e.ref.down);
  e.blob.assign(stride, 0);
  k::pack_w4_gptq_cat_s4(qg.data(), qu.data(), I, 2 * I, H, e.blob.data() + lay.gu_codes);
  k::pack_w4_gptq(qd.data(), H, I, e.blob.data() + lay.dn_codes);
  auto *gs = reinterpret_cast<sycl::half *>(e.blob.data() + lay.gu_scales);
  for (int g = 0; g < H / 128; ++g)
    for (int c = 0; c < I; ++c) {
      gs[static_cast<size_t>(g) * 2 * I + c] = sg[static_cast<size_t>(g) * I + c];
      gs[static_cast<size_t>(g) * 2 * I + I + c] = su[static_cast<size_t>(g) * I + c];
    }
  std::memcpy(e.blob.data() + lay.dn_scales, sd.data(), sd.size() * 2);
  return e;
}
void make_i8(std::mt19937 &rng, int n, int kk, float smax, std::vector<int8_t> &codes, std::vector<int8_t> &packed, std::vector<float> &scale,
             std::vector<float> &deq) {
  codes.resize(static_cast<size_t>(n) * kk);
  std::uniform_int_distribution<int> uc(-127, 127);
  for (auto &v : codes) v = static_cast<int8_t>(uc(rng));
  std::uniform_real_distribution<float> us(0.5f * smax, smax);
  scale.resize(n);
  for (auto &v : scale) v = us(rng);
  packed.assign(k::dense_packed_elems(n, kk), 0);
  k::pack_dense_i8(codes.data(), n, kk, packed.data());
  deq.resize(codes.size());
  for (int r = 0; r < n; ++r)
    for (int c = 0; c < kk; ++c) deq[static_cast<size_t>(r) * kk + c] = codes[static_cast<size_t>(r) * kk + c] * scale[r];
}

// GLM's MoE fields on test_moe's synthetic model. The router has `experts` rows (padded to 16), sparse: 16 nonzero
// columns per row with values j / 256, |j| <= 16; x on a 1/8 grid in [-16, 16]: every partial sum of a logit is a
// multiple of 2^-11 below 16 in magnitude, so fp32 adds it exactly in any order.
struct Model {
  k::MoeShape s;
  int distinct = 0;
  size_t stride = 0;
  k::MoeBlobLayout lay;
  std::vector<Expert> ex;
  std::vector<uint16_t> router_bits;  // [router_n][H]
  int router_n = 0;
  std::vector<int8_t> sgu_c, sdn_c, sgu_p, sdn_p;  // the shared expert's codes [2 SI][H], [H][SI] and their packs
  std::vector<float> sgu_s, sdn_s;
  k::MoeRefWeights ref;
};
int alias(const Model &m, int e) { return (e * 7 + e / 5) % m.distinct; }
Model make_model(int H, int I, int SI, int E, int K, int distinct, uint32_t seed) {
  Model m;
  m.s = k::MoeShape{H, I, E, K, SI, 1, 0};
  m.s.route = k::MoeRouteMode::sigmoid_norm;
  m.s.route_scale = kGlmScale, m.s.route_floor = kGlmFloor, m.s.route_bias = true;
  m.s.shared_gate = false;
  m.s.act_clamp = kGlmClamp;
  m.distinct = distinct;
  m.lay = layout_of(H, I, &m.stride);
  std::mt19937 rng(seed);
  for (int i = 0; i < distinct; ++i) m.ex.push_back(make_expert(rng, H, I, m.lay, m.stride));
  m.router_n = (E + 15) / 16 * 16;
  m.router_bits.assign(static_cast<size_t>(m.router_n) * H, 0);
  m.ref.router.assign(static_cast<size_t>(E) * H, 0.f);
  std::uniform_int_distribution<int> col(0, H - 1), val(-16, 16);
  for (int e = 0; e < E; ++e)
    for (int i = 0; i < 16; ++i) {
      const int c = col(rng);
      const float v = static_cast<float>(val(rng)) / 256.f;
      m.router_bits[static_cast<size_t>(e) * H + c] = k::bf16_bits(v);
      m.ref.router[static_cast<size_t>(e) * H + c] = v;
    }
  std::uniform_real_distribution<float> ub(-0.25f, 0.25f);
  m.ref.route_bias.resize(E);
  for (auto &v : m.ref.route_bias) v = ub(rng);
  std::vector<float> sgu_deq;
  make_i8(rng, 2 * SI, H, 0.0006f, m.sgu_c, m.sgu_p, m.sgu_s, sgu_deq);
  m.ref.s_gate.assign(sgu_deq.begin(), sgu_deq.begin() + static_cast<size_t>(SI) * H);
  m.ref.s_up.assign(sgu_deq.begin() + static_cast<size_t>(SI) * H, sgu_deq.end());
  make_i8(rng, H, SI, 0.0006f, m.sdn_c, m.sdn_p, m.sdn_s, m.ref.s_down);
  m.ref.experts.resize(E);
  for (int e = 0; e < E; ++e) m.ref.experts[e] = &m.ex[alias(m, e)].ref;
  return m;
}
struct Card {
  sycl::queue *q = nullptr;
  std::vector<void *> mem;
  k::MoeWeights w;
  k::MoeScratch sc;
  k::MoeWire wire;
  bf16 *x = nullptr, *out = nullptr;
};
template <typename T>
T *up(xenithium::Fabric &f, int c, const std::vector<T> &v, std::vector<void *> &mem) {
  auto *p = static_cast<T *>(f.alloc(c, std::max<size_t>(64, v.size() * sizeof(T))));
  f.compute(c).memcpy(p, v.data(), v.size() * sizeof(T)).wait();
  mem.push_back(p);
  return p;
}
Card make_card(xenithium::Fabric &f, int c, const Model &m, int cards) {
  Card d;
  d.q = &f.compute(c);
  const auto &s = m.s;
  std::vector<uint16_t> rp(k::dense_packed_elems(m.router_n, s.hidden));
  k::pack_dense_bf16(m.router_bits.data(), m.router_n, s.hidden, rp.data());
  d.w.router = k::DenseWeights{up(f, c, rp, d.mem), nullptr, k::DenseKind::bf16, m.router_n, s.hidden};
  d.w.route_bias = up(f, c, m.ref.route_bias, d.mem);
  d.w.shared_gu = k::DenseWeights{up(f, c, m.sgu_p, d.mem), up(f, c, m.sgu_s, d.mem), k::DenseKind::i8, 2 * s.shared_inter, s.hidden};
  d.w.shared_down = k::DenseWeights{up(f, c, m.sdn_p, d.mem), up(f, c, m.sdn_s, d.mem), k::DenseKind::i8, s.hidden, s.shared_inter};
  if (s.shared_split) {  // this card's 1/cards of the shared columns, with the whole matrices' codes and row scales
    const size_t SI = static_cast<size_t>(s.shared_inter), SW = SI / cards, H = static_cast<size_t>(s.hidden);
    std::vector<int8_t> gu(2 * SW * H), dn(H * SW), gup(k::dense_packed_elems(static_cast<int>(2 * SW), s.hidden)), dnp(k::dense_packed_elems(s.hidden, static_cast<int>(SW)));
    std::vector<float> gs(2 * SW);
    for (size_t p = 0; p < 2; ++p) {
      std::memcpy(&gu[p * SW * H], &m.sgu_c[(p * SI + c * SW) * H], SW * H);
      std::memcpy(&gs[p * SW], &m.sgu_s[p * SI + c * SW], SW * 4);
    }
    for (size_t r = 0; r < H; ++r) std::memcpy(&dn[r * SW], &m.sdn_c[r * SI + c * SW], SW);
    k::pack_dense_i8(gu.data(), static_cast<int>(2 * SW), s.hidden, gup.data());
    k::pack_dense_i8(dn.data(), s.hidden, static_cast<int>(SW), dnp.data());
    d.w.shared_gu = k::DenseWeights{up(f, c, gup, d.mem), up(f, c, gs, d.mem), k::DenseKind::i8, static_cast<int>(2 * SW), s.hidden};
    d.w.shared_down = k::DenseWeights{up(f, c, dnp, d.mem), up(f, c, m.sdn_s, d.mem), k::DenseKind::i8, s.hidden, static_cast<int>(SW)};
  }
  std::vector<uint8_t> all;
  size_t stride = m.stride;
  k::MoeBlobLayout lay = m.lay;
  if (s.tp) {
    const xenithium::util::CardSpan span{.start = c * (s.inter / cards), .len = s.inter / cards};
    lay = k::moe_tp_layout(s.hidden, s.inter, span, &stride);
    for (const auto &e : m.ex) {
      std::vector<uint8_t> cut(stride, 0);
      k::moe_split_tp(m.lay, s.hidden, s.inter, span, e.blob.data(), lay, cut.data());
      all.insert(all.end(), cut.begin(), cut.end());
    }
  } else {
    for (const auto &e : m.ex) all.insert(all.end(), e.blob.begin(), e.blob.end());
  }
  const uint8_t *blobs = up(f, c, all, d.mem);
  const int per = s.tp ? s.experts : s.experts / cards, first = s.tp ? 0 : c * per;
  std::vector<const uint8_t *> table(per);
  for (int i = 0; i < per; ++i) table[i] = blobs + static_cast<size_t>(alias(m, first + i)) * stride;
  d.w.blobs = up(f, c, table, d.mem);
  d.w.blob = lay;
  k::MoeShape sh = s;
  sh.cards = cards;
  sh.card = c;
  auto dev = [&](size_t bytes) {
    void *p = f.alloc(c, bytes);
    d.mem.push_back(p);
    return p;
  };
  const size_t cap = static_cast<size_t>(sh.rows_cap);
  d.sc.logits = static_cast<float *>(dev(cap * m.router_n * 4));
  d.sc.route = static_cast<k::MoeRoute *>(dev(sizeof(k::MoeRoute)));
  d.sc.h = static_cast<bf16 *>(dev(k::moe_h_elems(sh) * 2));
  d.sc.partial = static_cast<float *>(dev(k::moe_partial_elems(sh) * 4));
  d.sc.xq = static_cast<int8_t *>(dev(cap * s.hidden));
  d.sc.xs = static_cast<float *>(dev(cap * (s.hidden / 128) * 4));
  d.sc.hq = static_cast<int8_t *>(dev(k::moe_h_elems(sh)));
  d.sc.hs = static_cast<float *>(dev(k::moe_hs_elems(sh) * 4));
  d.x = static_cast<bf16 *>(dev(cap * s.hidden * 2));
  d.out = static_cast<bf16 *>(dev(cap * s.hidden * 2));
  return d;
}
void free_card(xenithium::Fabric &f, Card &d) {
  for (void *p : d.mem) f.release(p);
  d.mem.clear();
}
// x on the 1/8 grid in [-16, 16] (bf16 exact), N(0, 8): large enough that the clamp acts.
std::vector<float> make_x(int H, uint32_t seed, int rows) {
  std::mt19937 rng(seed);
  std::normal_distribution<float> nd(0.f, 8.f);
  std::vector<float> x(static_cast<size_t>(rows) * H);
  for (auto &v : x) v = std::clamp(std::round(nd(rng) * 8.f) / 8.f, -16.f, 16.f);
  return x;
}
// x on the step's shape rows (row_shape(rows): every row the router reads is set), drawn again (seed + 7919) while a
// routed row's reference keys have a near tie (clear_gaps): the device's exp may move a key by a few fp32 ulps.
std::vector<float> make_x_clear(const Model &m, int rows, uint32_t seed) {
  const int M = k::row_shape(rows), E = m.s.experts;
  for (int t = 0; t < 50; ++t, seed += 7919u) {
    auto x = make_x(m.s.hidden, seed, M);
    k::MoeRefOut o;
    k::moe_route_ref(m.s, rows, x.data(), m.ref, o);
    bool ok = true;
    for (int r = 0; r < rows && ok; ++r) ok = clear_gaps(&o.logits[static_cast<size_t>(r) * E], m.ref.route_bias.data(), E, m.s.topk);
    if (ok) return x;
  }
  throw std::runtime_error("make_x_clear: no x without near ties in 50 draws");
}
std::vector<uint16_t> bits_of(const std::vector<float> &x) {
  std::vector<uint16_t> b(x.size());
  for (size_t i = 0; i < x.size(); ++i) b[i] = k::bf16_bits(x[i]);
  return b;
}
std::vector<uint16_t> read16(sycl::queue &q, const bf16 *p, size_t n) {
  std::vector<uint16_t> v(n);
  q.memcpy(v.data(), p, n * 2).wait();
  return v;
}
void read_h(sycl::queue &q, const k::MoeShape &s, int rows, const k::MoeScratch &sc, k::MoeRefH &out) {
  k::MoeRoute rt;
  q.memcpy(&rt, sc.route, sizeof rt).wait();
  const int HW = std::max(s.inter, s.shared_inter);
  std::vector<uint16_t> hb(k::moe_h_elems(s));
  q.memcpy(hb.data(), sc.h, hb.size() * 2).wait();
  const int M = k::row_shape(rows);
  auto fill = [&](std::vector<float> &v, int slot, int r, int n0, int n1, int n, int shift) {
    if (v.empty()) v.assign(n, 0.f);
    for (int i = n0; i < n1; ++i) v[i] = k::bf16_value(hb[(static_cast<size_t>(slot) * M + r) * HW + i - shift]);
  };
  const int il = s.inter_local(), e0 = s.tp ? s.card * il : 0;
  for (int u = 0; u < rt.count; ++u)
    for (int r = 0; r < rows; ++r)
      if ((rt.mask[u] >> r) & 1u) fill(out[{r, rt.expert[u]}], u, r, e0, e0 + il, s.inter, e0);
  const int i0 = rt.shared_lo * 16, i1 = rt.shared_hi * 16;
  for (int r = 0; r < rows; ++r) fill(out[{r, -1 - s.card}], M * s.topk, r, i0, i1, s.shared_inter, 0);
}
struct HCmp {
  size_t n = 0, off = 0;
  double worst = 0;
  float wref = 0, wdev = 0;  // the worst element's reference and device values
  bool keys = true;
};
HCmp compare_h(const k::MoeRefH &dev, const k::MoeRefH &ref) {
  HCmp c;
  c.keys = dev.size() == ref.size();
  for (const auto &[key, v] : ref) {
    const auto it = dev.find(key);
    if (it == dev.end()) {
      c.keys = false;
      continue;
    }
    // the distance in bf16 ulps of max(|ref|, the key's rms): an h near 0 (g or u summed to about 0, its sign
    // set by the sum order) counts against the vector's scale, as the outputs do
    double ss = 0;
    for (const float x : v) ss += static_cast<double>(x) * x;
    const double rms = v.empty() ? 0.0 : std::sqrt(ss / static_cast<double>(v.size()));
    for (size_t i = 0; i < v.size(); ++i) {
      ++c.n;
      if (it->second[i] != v[i]) {
        ++c.off;
        const double a = std::max(std::fabs(static_cast<double>(v[i])), rms);
        const double ulp = a > 0 ? std::ldexp(1.0, std::ilogb(a) - 7) : 1.0;
        const double d = std::fabs(static_cast<double>(it->second[i]) - v[i]) / ulp;
        if (d > c.worst) c.worst = d, c.wref = v[i], c.wdev = it->second[i];
      }
    }
  }
  return c;
}
bool h_ok(const HCmp &c) { return c.keys && c.worst <= 4 && c.off * 200 <= c.n; }
std::string h_text(const HCmp &c) {
  char b[192];
  std::snprintf(b, sizeof b, "%zu / %zu h differ (%.3f %%), worst %.2f ulp of max(|ref|, rms) (ref %.3g, device %.3g)%s", c.off, c.n,
                100.0 * c.off / std::max<size_t>(1, c.n), c.worst, c.wref, c.wdev, c.keys ? "" : ", KEYS DIFFER");
  return b;
}
// ids exact, weights within 1e-6 relative, shared weight 1 (the device's logits equal the reference's: exact router).
bool routes_equal(sycl::queue &q, const k::MoeRoute *rt, const k::MoeShape &s, int rows, const k::MoeRefOut &o, double *worst) {
  k::MoeRoute h;
  q.memcpy(&h, rt, sizeof h).wait();
  bool ok = true;
  for (int r = 0; r < rows; ++r) {
    ok &= h.shared_gate[r] == 1.f;
    for (int j = 0; j < s.topk; ++j) {
      ok &= h.ids[r][j] == o.ids[static_cast<size_t>(r) * s.topk + j];
      *worst = std::max(*worst, rel_err(h.topw[r][j], o.topw[static_cast<size_t>(r) * s.topk + j]));
    }
  }
  return ok && *worst <= 1e-6;
}
// The share of h values the clamp changes (reference with and without it), routed and shared keys.
double clamp_share(const k::MoeShape &s, int rows, const std::vector<float> &x, const k::MoeRefWeights &w) {
  k::MoeShape s0 = s;
  s0.act_clamp = 0.f;
  k::MoeRefOut a, b;
  k::moe_ref(s, rows, x.data(), w, a);
  k::moe_ref(s0, rows, x.data(), w, b);
  size_t n = 0, diff = 0;
  for (const auto &[key, v] : a.h)
    for (size_t i = 0; i < v.size(); ++i) ++n, diff += v[i] != b.h.at(key)[i];
  return n ? static_cast<double>(diff) / static_cast<double>(n) : 0.0;
}

// One card (cards = 1): routing, h, out, run to run.
void test_one(xenithium::Fabric &f, const Model &m, const char *tag, std::initializer_list<int> rows_list, std::initializer_list<int> ks_list) {
  Card d = make_card(f, 0, m, 1);
  const k::MoeShape s = m.s;
  for (int rows : rows_list) {
    const auto x = make_x_clear(m, rows, 500u + rows);
    k::MoeRefOut o;
    k::moe_ref(s, rows, x.data(), m.ref, o);
    const auto xb = bits_of(x);
    d.q->memcpy(d.x, xb.data(), xb.size() * 2).wait();
    for (int ks : ks_list) {
      const int dks = ks == 8 ? 4 : ks;
      k::moe_decode(*d.q, s, rows, d.x, d.w, d.sc, nullptr, 0, d.out, ks, dks);
      d.q->wait_and_throw();
      const auto got = read16(*d.q, d.out, static_cast<size_t>(rows) * s.hidden);
      double ww = 0;
      const bool route_ok = routes_equal(*d.q, d.sc.route, s, rows, o, &ww);
      k::MoeRefH dh;
      read_h(*d.q, s, rows, d.sc, dh);
      const HCmp hc = compare_h(dh, o.h);
      k::MoeRefOut of;
      k::moe_ref(s, rows, x.data(), m.ref, of, &dh);
      const Cmp c = compare(got, of.out, s.hidden), cf = compare(got, o.out, s.hidden);
      k::moe_decode(*d.q, s, rows, d.x, d.w, d.sc, nullptr, 0, d.out, ks, dks);
      const bool same = read16(*d.q, d.out, got.size()) == got;
      char what[400];
      std::snprintf(what, sizeof what, "%s rows %d ks %d: routing %s (weights worst %.2e), h %s, out from the device's h %s (free-running %s), rerun %s", tag, rows, ks,
                    route_ok ? "== reference" : "DIFFERS", ww, h_text(hc).c_str(), cmp_text(c).c_str(), cmp_text(cf).c_str(), same ? "bit-identical" : "DIFFERS");
      expect(route_ok && h_ok(hc) && cmp_ok(c) && cf.scaled <= 1.0 / 128 && same, what);
    }
  }
  free_card(f, d);
}

// Two cards (TP2 or EP2): both cards' outputs bit for bit, against the reference from both cards' h.
void test_cards(xenithium::Fabric &f, const Model &m, const char *tag, std::initializer_list<int> rows_list) {
  const int C = 2;
  std::vector<Card> d;
  std::vector<k::MoeShape> s(C, m.s);
  for (int c = 0; c < C; ++c) {
    d.push_back(make_card(f, c, m, C));
    s[c].cards = C;
    s[c].card = c;
    d[c].wire.inbox = static_cast<uint32_t *>(f.alloc_mailbox(c, k::moe_wire_words(s[c]) * 4));
    d[c].wire.error = static_cast<uint32_t *>(f.alloc(c, 4096));
  }
  for (int c = 0; c < C; ++c) {
    d[c].wire.peer_inbox = d[1 - c].wire.inbox;
    k::moe_wire_init(f.compute(c), s[c], d[c].wire.inbox).wait();
    f.compute(c).memset(d[c].wire.error, 0, 4).wait();
  }
  int parity = 0;
  for (int rows : rows_list) {
    const auto x = make_x_clear(m, rows, 900u + rows);
    k::MoeRefOut o;
    k::moe_ref(s[0], rows, x.data(), m.ref, o);
    const auto xb = bits_of(x);
    for (int c = 0; c < C; ++c) f.compute(c).memcpy(d[c].x, xb.data(), xb.size() * 2).wait();
    for (int c = 0; c < C; ++c) k::moe_decode(f.compute(c), s[c], rows, d[c].x, d[c].w, d[c].sc, &d[c].wire, parity, d[c].out);
    ++parity;
    for (int c = 0; c < C; ++c) f.compute(c).wait_and_throw();
    const auto a = read16(f.compute(0), d[0].out, static_cast<size_t>(rows) * m.s.hidden);
    const bool same = read16(f.compute(1), d[1].out, a.size()) == a;
    double ww = 0;
    bool route_ok = true;
    for (int c = 0; c < C; ++c) route_ok &= routes_equal(f.compute(c), d[c].sc.route, s[c], rows, o, &ww);
    k::MoeRefH dh;
    for (int c = 0; c < C; ++c) read_h(f.compute(c), s[c], rows, d[c].sc, dh);
    const HCmp hc = compare_h(dh, o.h);
    k::MoeRefOut of;
    k::moe_ref(s[0], rows, x.data(), m.ref, of, &dh);
    const Cmp cmp = compare(a, of.out, m.s.hidden);
    uint32_t err[2] = {0, 0};
    for (int c = 0; c < C; ++c) f.compute(c).memcpy(&err[c], d[c].wire.error, 4).wait();
    char what[400];
    std::snprintf(what, sizeof what, "%s two cards rows %d: cards %s, routing %s (weights worst %.2e), h %s, out from the device's h %s, wire errors %u %u", tag, rows,
                  same ? "bit for bit" : "DIFFER", route_ok ? "== reference" : "DIFFERS", ww, h_text(hc).c_str(), cmp_text(cmp).c_str(), err[0], err[1]);
    expect(same && route_ok && h_ok(hc) && cmp_ok(cmp) && !err[0] && !err[1], what);
  }
  for (int c = 0; c < C; ++c) {
    f.release(d[c].wire.inbox);
    f.release(d[c].wire.error);
    free_card(f, d[c]);
  }
}

// W4A8 with the clamp (tp, one card): the fused path (h in gate_up's epilogue: gate_up8g at <= 16 rows, gate_up's A8
// body at 32 rows) and the separate path (a8_fuse off: gate_up's A8 body) against W4A16 with the clamp (int8 rounding:
// relative rms < 3e-2: test_moe's 2e-2 at N(0, 1) x, more here for the int8 steps of x and h at these large inputs), and
// the clamp changes the W4A8 output.
void test_a8(xenithium::Fabric &f, const Model &m0, const char *tag) {
  Model m = m0;
  m.s.tp = true;
  Card d = make_card(f, 0, m, 1);
  auto run = [&](const k::MoeShape &s, int rows) {
    k::moe_decode(*d.q, s, rows, d.x, d.w, d.sc, nullptr, 0, d.out);
    d.q->wait_and_throw();
    return read16(*d.q, d.out, static_cast<size_t>(rows) * s.hidden);
  };
  auto rel = [](const std::vector<uint16_t> &a, const std::vector<uint16_t> &b) {
    double se = 0, sr = 0;
    for (size_t i = 0; i < a.size(); ++i) {
      const double dv = k::bf16_value(a[i]) - k::bf16_value(b[i]);
      se += dv * dv;
      sr += static_cast<double>(k::bf16_value(b[i])) * k::bf16_value(b[i]);
    }
    return std::sqrt(se / std::max(sr, 1e-30));
  };
  for (int rows : {1, 4, 8, 32}) {
    const auto xb = bits_of(make_x_clear(m, rows, 1100u + rows));
    d.q->memcpy(d.x, xb.data(), xb.size() * 2).wait();
    const auto o16 = run(m.s, rows);
    k::MoeShape s8 = m.s, s8u = m.s, s8n = m.s;
    s8.a8 = s8u.a8 = s8n.a8 = true;
    s8u.a8_fuse = false;
    s8n.act_clamp = 0.f;
    const auto o8 = run(s8, rows), o8u = run(s8u, rows), o8n = run(s8n, rows);
    const double r8 = rel(o8, o16), r8u = rel(o8u, o16), rn = rel(o8n, o8);
    char what[300];
    std::snprintf(what, sizeof what, "%s a8 + clamp rows %d: fused vs W4A16 %.2e, separate vs W4A16 %.2e (< 3e-2); without the clamp vs with %.2e (> 5e-2: the clamp acts)", tag, rows,
                  r8, r8u, rn);
    expect(r8 < 3e-2 && r8u < 3e-2 && rn > 5e-2, what);
  }
  free_card(f, d);
}

void refusals(xenithium::Fabric &f, const Model &m, const char *tag) {
  Card d = make_card(f, 0, m, 1);
  auto refused = [&](const k::MoeShape &s, const k::MoeWeights &w) {
    try {
      k::moe_decode(*d.q, s, 1, d.x, w, d.sc, nullptr, 0, d.out);
    } catch (const std::invalid_argument &) {
      return true;
    }
    return false;
  };
  k::MoeShape gate = m.s, neg = m.s, soft = m.s;
  gate.shared_gate = true;  // the router has no row E
  neg.act_clamp = -1.f;
  soft.route = k::MoeRouteMode::softmax_topk;  // route_bias / scale / floor without sigmoid_norm
  k::MoeWeights nobias = d.w;
  nobias.route_bias = nullptr;
  expect(refused(gate, d.w) && refused(neg, d.w) && refused(soft, d.w) && refused(m.s, nobias),
         std::string(tag) + ": moe_decode refuses a shared gate without its router row, act_clamp < 0, bias / scale / floor with softmax_topk, route_bias without MoeWeights::route_bias");
  free_card(f, d);
}


void device_route_ds(sycl::queue &q) {
  const int E = 384, K = 6, rows_max = 32;
  const RouteData d = make_route_data_ds(E, K, rows_max, 43u);
  const k::MoeShape s = route_shape_ds(E, K);
  float *logits = sycl::malloc_device<float>(d.logits.size(), q);
  float *bias = sycl::malloc_device<float>(E, q);
  auto *rt_d = static_cast<k::MoeRoute *>(sycl::malloc_device(sizeof(k::MoeRoute), q));
  q.memcpy(bias, d.bias.data(), E * 4).wait();
  q.memcpy(logits, d.logits.data(), d.logits.size() * 4).wait();
  k::MoeRoute rt{}, rt2{};
  auto run = [&](int rows, k::MoeRoute &out) {
    q.memset(rt_d, 0xff, sizeof(k::MoeRoute)).wait();
    k::moe_route(q, s, rows, logits, E, nullptr, rt_d, bias);
    q.wait_and_throw();
    q.memcpy(&out, rt_d, sizeof out).wait();
  };
  for (int rows : {1, 4, 32}) {
    k::MoeRefOut o;
    k::moe_route_ref_logits(s, rows, d.logits.data(), E, d.bias.data(), o);
    run(rows, rt);
    const RecordCheck c = check_record(rt, s, rows, o, nullptr, 1.f);
    run(rows, rt2);
    const bool same = std::memcmp(&rt, &rt2, sizeof rt) == 0;
    char what[300];
    std::snprintf(what, sizeof what, "device route ds: 384 experts top-6 sqrt_softplus_norm, bias, floor 1e-20, scale 1.5, rows %d: ids %s (%zu differ), weights worst %.2e (<= 1e-5), record %s, rerun %s",
                  rows, c.bad_ids ? "DIFFER" : "== reference", c.bad_ids, c.worst, c.record ? "consistent" : "INCONSISTENT", same ? "bit-identical" : "DIFFERS");
    expect(c.bad_ids == 0 && c.worst <= 1e-5 && c.record && same, what);
  }
  sycl::free(logits, q);
  sycl::free(bias, q);
  sycl::free(rt_d, q);
}

// ---- --golden: GLM's router on llama.cpp's golden data -------------------------------------------------------------
std::vector<char> read_bytes(const std::string &path, size_t want) {
  std::FILE *f = std::fopen(path.c_str(), "rb");
  if (!f) return {};
  std::vector<char> b(want);
  const size_t got = std::fread(b.data(), 1, want, f);
  const bool more = std::fgetc(f) != EOF;
  std::fclose(f);
  return got == want && !more ? b : std::vector<char>{};
}

// The 42 MoE layers (3..44): x = ffn_norm-L [32][4096]; the router = blk.L.ffn_gate_inp.weight rounded to bf16 (as the
// store writes it), bias = blk.L.exp_probs_b.bias; fp32 logits (double sums); moe_route_ref_logits (the device route's
// rule). ids == ffn_moe_topk-L, weights within 1e-3 relative of ffn_moe_weights_scaled-L. Also: llama_route on the
// golden logits (ffn_moe_logits-L) == the golden ids (the dump and the rule agree), and the max logit error vs the
// golden logits. A row with other ids prints the golden selection-score gap of the swapped experts.
int run_golden() {
  const char *gd = std::getenv("XEN_GLM_GOLDEN"), *gg = std::getenv("XEN_GLM_GGUF");
  const std::string gdir = gd ? gd : "", gguf = gg ? gg : "";
  constexpr int T = 32, Hd = 4096, E = 288, K = 8;
  if (gguf.empty() || read_bytes(gdir + "/ffn_moe_topk-3.i32", static_cast<size_t>(T) * K * 4).empty()) {
    std::printf("[SKIP] golden: no %s/ffn_moe_topk-3.i32 (XEN_GLM_GOLDEN) or no XEN_GLM_GGUF\n", gdir.c_str());
    return 0;
  }
  const auto model = xenithium::model::GgufModel::open(gguf);
  k::MoeShape s;
  s.hidden = Hd, s.experts = E, s.topk = K, s.shared_gate = false;
  s.route = k::MoeRouteMode::sigmoid_norm, s.route_bias = true, s.route_scale = kGlmScale, s.route_floor = kGlmFloor;
  int bad_layers = 0, bad_rows_total = 0, rule_bad = 0, flog_bad = 0, f32_bad = 0;
  double tw_max = 0, lerr_max = 0;
  for (int L = 3; L <= 44; ++L) {
    const std::string sfx = "-" + std::to_string(L);
    const auto xb = read_bytes(gdir + "/ffn_norm" + sfx + ".f32", static_cast<size_t>(T) * Hd * 4);
    const auto ib = read_bytes(gdir + "/ffn_moe_topk" + sfx + ".i32", static_cast<size_t>(T) * K * 4);
    const auto wb = read_bytes(gdir + "/ffn_moe_weights_scaled" + sfx + ".f32", static_cast<size_t>(T) * K * 4);
    const auto lb = read_bytes(gdir + "/ffn_moe_logits" + sfx + ".f32", static_cast<size_t>(T) * E * 4);
    const auto pb = read_bytes(gdir + "/ffn_moe_probs_biased" + sfx + ".f32", static_cast<size_t>(T) * E * 4);
    if (xb.empty() || ib.empty() || wb.empty() || lb.empty() || pb.empty()) {
      expect(false, "golden L" + std::to_string(L) + ": a dump is missing or has another size");
      continue;
    }
    const float *x = reinterpret_cast<const float *>(xb.data()), *gw = reinterpret_cast<const float *>(wb.data());
    const float *gl = reinterpret_cast<const float *>(lb.data()), *gsel = reinterpret_cast<const float *>(pb.data());
    const int32_t *gid = reinterpret_cast<const int32_t *>(ib.data());
    const std::string pre = "blk." + std::to_string(L) + ".";
    const auto &wt = model.at(pre + "ffn_gate_inp.weight");
    const auto &bt = model.at(pre + "exp_probs_b.bias");
    if (wt.row_elems() != Hd || wt.rows() != E || bt.numel() != E) throw std::runtime_error("golden: router shape at layer " + std::to_string(L));
    std::vector<float> w(static_cast<size_t>(E) * Hd), bias(E);
    model.read_rows_f32(wt, 0, E, w.data());
    model.read_rows_f32(bt, 0, 1, bias.data());
    std::vector<float> logits(static_cast<size_t>(T) * E), logits32(logits.size());  // bf16 router / fp32 router
    double lmax = 0, lss = 0;
    for (int r = 0; r < T; ++r)
      for (int e = 0; e < E; ++e) {
        double acc = 0, acc32 = 0;
        for (int i = 0; i < Hd; ++i) {
          const float wv = w[static_cast<size_t>(e) * Hd + i], xv = x[static_cast<size_t>(r) * Hd + i];
          acc += static_cast<double>(bfv(wv)) * xv, acc32 += static_cast<double>(wv) * xv;
        }
        const float v = static_cast<float>(acc), g = gl[static_cast<size_t>(r) * E + e];
        logits[static_cast<size_t>(r) * E + e] = v, logits32[static_cast<size_t>(r) * E + e] = static_cast<float>(acc32);
        lmax = std::max(lmax, std::fabs(static_cast<double>(v) - g));
        lss += static_cast<double>(g) * g;
      }
    lerr_max = std::max(lerr_max, lmax / std::sqrt(lss / (T * E)));
    k::MoeRefOut o;
    k::moe_route_ref_logits(s, T, logits.data(), E, bias.data(), o);
    int bad_rows = 0;
    for (int r = 0; r < T; ++r) {
      int lid[K], fid[K], f32id[K];
      float lw[K];
      llama_route(gl + static_cast<size_t>(r) * E, bias.data(), E, K, kGlmFloor, kGlmScale, lid, lw);
      llama_route(logits.data() + static_cast<size_t>(r) * E, bias.data(), E, K, kGlmFloor, kGlmScale, fid, lw);
      llama_route(logits32.data() + static_cast<size_t>(r) * E, bias.data(), E, K, kGlmFloor, kGlmScale, f32id, lw);
      bool same = true, rule = true, fl = true, f32 = true;
      for (int j = 0; j < K; ++j) {
        rule &= lid[j] == gid[r * K + j];
        same &= o.ids[r * K + j] == gid[r * K + j];
        fl &= fid[j] == gid[r * K + j];
        f32 &= f32id[j] == gid[r * K + j];
      }
      rule_bad += !rule, flog_bad += !fl, f32_bad += !f32;
      if (same) {
        for (int j = 0; j < K; ++j) tw_max = std::max(tw_max, rel_err(o.topw[r * K + j], gw[r * K + j]));
        continue;
      }
      ++bad_rows;
      // the golden score of the weakest golden pick vs the best one we picked instead
      const float *sc = gsel + static_cast<size_t>(r) * E;
      float g_low = 1e30f, o_extra = -1e30f;
      for (int j = 0; j < K; ++j) g_low = std::min(g_low, sc[gid[r * K + j]]);
      for (int j = 0; j < K; ++j) {
        const int e = o.ids[r * K + j];
        if (std::find(gid + r * K, gid + r * K + K, e) == gid + r * K + K) o_extra = std::max(o_extra, sc[e]);
      }
      std::printf("  L%d row %d: other ids; golden score gap %.3g (weakest golden pick %.6f, our extra pick %.6f)\n", L, r, g_low - o_extra, g_low, o_extra);
    }
    bad_rows_total += bad_rows;
    bad_layers += bad_rows > 0;
  }
  std::printf("golden route: %d of 42 layers with other ids (%d of %d rows); max weight error %.3g (rel); max logit error %.3g x rms "
              "(bf16 router); llama_route on the golden logits: %d rows differ\n"
              "  without the bf16 logit rounding (llama_route on our fp32 logits): %d rows differ; and with the fp32 router: %d rows\n",
              bad_layers, bad_rows_total, 42 * T, tw_max, lerr_max, rule_bad, flog_bad, f32_bad);
  expect(rule_bad == 0, "golden: llama_route on the golden logits gives the golden ids (the dump and the rule agree)");
  expect(bad_rows_total == 0, "golden: moe_route_ref_logits (bf16 router, fp32 logits) gives the golden ids in all 42 MoE layers");
  expect(tw_max <= 1e-3, "golden: weights within 1e-3 relative of ffn_moe_weights_scaled");
  std::printf("%s: %d failure(s) (golden route)\n", g_failures ? "FAILED" : "OK", g_failures);
  return g_failures ? 1 : 0;
}

// ---- --golden-ds: DeepSeek's router on llama.cpp's golden data -----------------------------------------------------
// The 40 MoE layers: x = ffn_norm-L [32][5120] rounded to bf16, the router blk.L.ffn_gate_inp.weight (BF16 in the GGUF),
// bias = blk.L.exp_probs_b.bias; fp32 logits (double sums); moe_route_ref_logits sqrt_softplus_norm. moe_decode's router
// and llama.cpp's CPU product (vec_dot_type BF16) both round x to bf16. "fp32 x" counts the rows the rounding changes.
// ids == ffn_moe_topk-L, weights within 1e-3 relative of ffn_moe_weights_scaled-L. Also: llama_route_ds on the golden
// logits == the golden ids (the dump and the rule agree). XEN_DS_GOLDEN, XEN_DS_GGUF.
int run_golden_ds() {
  const char *gd = std::getenv("XEN_DS_GOLDEN"), *gg = std::getenv("XEN_DS_GGUF");
  const std::string gdir = gd ? gd : "", gguf = gg ? gg : "";
  constexpr int T = 32, Hd = 5120, E = 384, K = 6, NL = 40;
  if (gguf.empty() || read_bytes(gdir + "/ffn_moe_topk-0.i32", static_cast<size_t>(T) * K * 4).empty()) {
    std::printf("[SKIP] golden-ds: no %s/ffn_moe_topk-0.i32 (XEN_DS_GOLDEN) or no XEN_DS_GGUF\n", gdir.c_str());
    return 0;
  }
  const auto model = xenithium::model::GgufModel::open(gguf);
  k::MoeShape s;
  s.hidden = Hd, s.experts = E, s.topk = K, s.shared_gate = false;
  s.route = k::MoeRouteMode::sqrt_softplus_norm, s.route_bias = true, s.route_scale = kDsScale, s.route_floor = kDsFloor;
  int bad_layers = 0, bad_rows_total = 0, rule_bad = 0, f32_bad = 0;
  double tw_max = 0, lerr_max = 0;
  for (int L = 0; L < NL; ++L) {
    const std::string sfx = "-" + std::to_string(L);
    const auto xb = read_bytes(gdir + "/ffn_norm" + sfx + ".f32", static_cast<size_t>(T) * Hd * 4);
    const auto ib = read_bytes(gdir + "/ffn_moe_topk" + sfx + ".i32", static_cast<size_t>(T) * K * 4);
    const auto wb = read_bytes(gdir + "/ffn_moe_weights_scaled" + sfx + ".f32", static_cast<size_t>(T) * K * 4);
    const auto lb = read_bytes(gdir + "/ffn_moe_logits" + sfx + ".f32", static_cast<size_t>(T) * E * 4);
    if (xb.empty() || ib.empty() || wb.empty() || lb.empty()) {
      expect(false, "golden-ds L" + std::to_string(L) + ": a dump is missing or has another size");
      continue;
    }
    const float *x = reinterpret_cast<const float *>(xb.data()), *gw = reinterpret_cast<const float *>(wb.data());
    const float *gl = reinterpret_cast<const float *>(lb.data());
    const int32_t *gid = reinterpret_cast<const int32_t *>(ib.data());
    const std::string pre = "blk." + std::to_string(L) + ".";
    const auto &wt = model.at(pre + "ffn_gate_inp.weight");
    const auto &bt = model.at(pre + "exp_probs_b.bias");
    if (wt.row_elems() != Hd || wt.rows() != E || bt.numel() != E) throw std::runtime_error("golden-ds: router shape at layer " + std::to_string(L));
    std::vector<float> w(static_cast<size_t>(E) * Hd), bias(E);
    model.read_rows_f32(wt, 0, E, w.data());
    model.read_rows_f32(bt, 0, 1, bias.data());
    std::vector<float> logits(static_cast<size_t>(T) * E), logits32(logits.size());  // bf16 x / fp32 x
    double lmax = 0, lss = 0;
    for (int r = 0; r < T; ++r)
      for (int e = 0; e < E; ++e) {
        double acc = 0, acc32 = 0;
        for (int i = 0; i < Hd; ++i) {
          const float wv = w[static_cast<size_t>(e) * Hd + i], xv = x[static_cast<size_t>(r) * Hd + i];
          acc += static_cast<double>(wv) * bfv(xv), acc32 += static_cast<double>(wv) * xv;
        }
        const float v = static_cast<float>(acc), g = gl[static_cast<size_t>(r) * E + e];
        logits[static_cast<size_t>(r) * E + e] = v, logits32[static_cast<size_t>(r) * E + e] = static_cast<float>(acc32);
        lmax = std::max(lmax, std::fabs(static_cast<double>(v) - g));
        lss += static_cast<double>(g) * g;
      }
    lerr_max = std::max(lerr_max, lmax / std::sqrt(lss / (T * E)));
    k::MoeRefOut o;
    k::moe_route_ref_logits(s, T, logits.data(), E, bias.data(), o);
    int bad_rows = 0;
    for (int r = 0; r < T; ++r) {
      int lid[K], f32id[K];
      float lw[K];
      llama_route_ds(gl + static_cast<size_t>(r) * E, bias.data(), E, K, kDsScale, lid, lw);
      llama_route_ds(logits32.data() + static_cast<size_t>(r) * E, bias.data(), E, K, kDsScale, f32id, lw);
      bool same = true, rule = true, f32 = true;
      for (int j = 0; j < K; ++j) {
        rule &= lid[j] == gid[r * K + j];
        same &= o.ids[r * K + j] == gid[r * K + j];
        f32 &= f32id[j] == gid[r * K + j];
      }
      rule_bad += !rule, f32_bad += !f32;
      if (same) {
        for (int j = 0; j < K; ++j) tw_max = std::max(tw_max, rel_err(o.topw[r * K + j], gw[r * K + j]));
        continue;
      }
      ++bad_rows;
      std::printf("  L%d row %d: other ids (golden %d %d %d %d %d %d)\n", L, r, gid[r * K], gid[r * K + 1], gid[r * K + 2], gid[r * K + 3], gid[r * K + 4],
                  gid[r * K + 5]);
    }
    bad_rows_total += bad_rows;
    bad_layers += bad_rows > 0;
  }
  std::printf("golden-ds route: %d of %d layers with other ids (%d of %d rows); max weight error %.3g (rel); max logit error %.3g x rms "
              "(bf16 x); llama_route_ds on the golden logits: %d rows differ; with fp32 x: %d rows\n",
              bad_layers, NL, bad_rows_total, NL * T, tw_max, lerr_max, rule_bad, f32_bad);
  expect(rule_bad == 0, "golden-ds: llama_route_ds on the golden logits gives the golden ids (the dump and the rule agree)");
  expect(bad_rows_total == 0, "golden-ds: moe_route_ref_logits (bf16 x, fp32 logits) gives the golden ids in all 40 layers");
  expect(tw_max <= 1e-3, "golden-ds: weights within 1e-3 relative of ffn_moe_weights_scaled");
  std::printf("%s: %d failure(s) (golden-ds route)\n", g_failures ? "FAILED" : "OK", g_failures);
  return g_failures ? 1 : 0;
}

}  // namespace

int main(int argc, char **argv) {
  const bool host_only = argc > 1 && std::string(argv[1]) == "--host";
  try {
    if (argc > 1 && std::string(argv[1]) == "--golden") return run_golden();
    if (argc > 1 && std::string(argv[1]) == "--golden-ds") return run_golden_ds();
    host_route_vs_llama();
    host_route_ds();
    host_ref_checks();
    if (host_only) {
      std::printf("%s: %d failure(s) (host part only)\n", g_failures ? "FAILED" : "OK", g_failures);
      return g_failures ? 1 : 0;
    }
    const auto loader = xenithium::l0::Loader::open();
    const bool two = loader.size() > 1;
    xenithium::Fabric f(loader, two ? std::vector<size_t>{0, 1} : std::vector<size_t>{0});
    device_route(f.compute(0));
    device_route_ds(f.compute(0));
    {
      const Model small = make_model(512, 256, 256, 32, 4, 6, 7u);
      {
        const auto x = make_x_clear(small, 4, 77u);
        k::MoeShape s = small.s;
        const double share = clamp_share(s, 4, x, small.ref);
        char what[160];
        std::snprintf(what, sizeof what, "small: the clamp changes %.1f %% of the reference's h at these inputs (> 5 %%)", 100.0 * share);
        expect(share > 0.05, what);
      }
      test_one(f, small, "small (h 512, inter 256, 32 experts, top-4), EP", {1, 2, 4, 5, 8, 13, 32}, {0, 1});
      Model tp = small;
      tp.s.tp = true;
      test_one(f, tp, "small, TP", {1, 4, 7, 16, 32}, {0, 8});
      test_a8(f, small, "small, TP");
      refusals(f, small, "small");
      if (two) {
        test_cards(f, tp, "small, TP2", {1, 4, 8});
        Model split = tp;  // glm53's plan: each card holds its half of the shared expert's columns
        split.s.shared_split = true;
        test_cards(f, split, "small, TP2, shared expert split", {1, 4, 8});
        test_cards(f, small, "small, EP2", {1, 4, 8});
      }
    }
    {
      Model glm = make_model(4096, 2048, 2048, 288, 8, 3, 11u);  // GLM's MoE dims, int4 experts
      glm.s.tp = true;
      glm.s.rows_cap = 4;  // the scratch for steps of 1-4 rows
      test_one(f, glm, "GLM dims (h 4096, inter 2048, 288 experts, top-8, shared 2048), TP one card", {1, 4}, {0});
      if (two) {
        test_cards(f, glm, "GLM dims, TP2", {1, 4});
        glm.s.shared_split = true;
        test_cards(f, glm, "GLM dims, TP2, shared expert split", {1, 4});
      } else
        std::printf("[SKIP] two-card cases: %zu card visible\n", loader.size());
    }
  } catch (const std::exception &e) {
    std::printf("[FAIL] exception: %s\n", e.what());
    return 1;
  }
  std::printf("%s: %d failure(s)\n", g_failures ? "FAILED" : "OK", g_failures);
  return g_failures ? 1 : 0;
}
