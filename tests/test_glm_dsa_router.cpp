// GLM-5.3 Full. Check the shape passed to moe_decode and its host reference
// against llama.cpp build_moe_ffn (115deee8), including the small-sum clamp.
#include "../src/arch/glm_dsa/moe_set.hpp"
#ifdef GLM_DSA_GGML_REFERENCE
#include "glm_dsa_ggml.hpp"
#endif

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <numeric>
#include <stdexcept>

namespace dsa = xenithium::arch::glm_dsa;
namespace k = xenithium::kernels;

int main() {
  dsa::Config cfg;
  cfg.hidden = 6144;
  cfg.moe_inter = 2048;
  cfg.shared_experts = 1;
  cfg.experts = 256;
  cfg.topk = 8;
  cfg.route_scale = 2.5;
  cfg.route_floor = 0x1p-14;
  const auto s = dsa::moe_shape(cfg.moe_dims(), 8);
  if (!s.tp || !s.iq || s.shared_gate || s.shared_w() != 256 || s.inter_local() != 256 ||
      s.act_clamp != 0 || s.rows_cap < 16 || s.route != k::MoeRouteMode::sigmoid_norm)
    throw std::runtime_error("incorrect GLM TP8 MoE layout");

  constexpr int E = 256, K = 8;
  float logits[3][E], bias[E] = {};
  for (int e = 0; e < E; ++e) {
    logits[0][e] = (e - 128) / 64.f;
    logits[1][e] = -19.f + e / 1024.f;  // distinct, still well below the small-sum clamp
    logits[2][e] = 1.f + e * 0.00001f;
  }
  bias[3] = 1.f;  // changes the selection only
  bias[255] = -2.f;
  k::MoeRefOut result;
  k::moe_route_ref_logits(s, 3, logits[0], E, bias, result);
#ifdef GLM_DSA_GGML_REFERENCE
  glm_dsa_test::Graph g;
  auto *prob = ggml_sigmoid(g.ctx, g.input(logits[0], E, 3));
  auto *selection = ggml_add(g.ctx, prob, g.input(bias, E));
  auto *picks = ggml_cont(g.ctx, ggml_argsort_top_k(g.ctx, selection, K));
  auto *gather = ggml_get_rows(g.ctx, ggml_reshape_3d(g.ctx, prob, 1, E, 3), picks);
  auto *raw = ggml_reshape_2d(g.ctx, gather, K, 3);
  auto *total = ggml_clamp(g.ctx, ggml_sum_rows(g.ctx, raw), 0x1p-14f, INFINITY);
  auto *weights = ggml_scale(g.ctx, ggml_div(g.ctx, raw, total), 2.5f);
  g.run(weights);
  for (int i = 0; i < 3 * K; ++i) {
    const float weight = ggml_get_data_f32(weights)[i];
    if (result.ids.at(i) != static_cast<int32_t *>(picks->data)[i] ||
        !(std::abs(result.topw.at(i) - weight) <= 1e-6f * weight))
      throw std::runtime_error("ggml router mismatch at pick " + std::to_string(i));
  }
  std::puts("ggml CPU sigmoid router passed");
#endif
  for (int r = 0; r < 3; ++r) {
    double p[E];
    int ids[E];
    std::iota(ids, ids + E, 0);
    for (int i = 0; i < E; ++i) p[i] = 1 / (1 + std::exp(-double(logits[r][i])));
    std::stable_sort(ids, ids + E, [&](int i, int j) { return p[i] + bias[i] > p[j] + bias[j]; });
    double sum = 0;
    for (int i = 0; i < K; ++i) sum += p[ids[i]];
    for (int i = 0; i < K; ++i) {
      const double w = 2.5 * p[ids[i]] / std::max(sum, 0x1p-14);
      const int at = r * K + i;
      if (result.ids.at(at) != ids[i] || !(std::abs(result.topw.at(at) - w) <= 1e-6 * w))
        throw std::runtime_error("GLM route differs from llama.cpp at pick " + std::to_string(at));
    }
  }
}
