#include "ffn.hpp"

#include <stdexcept>
#include <string>

namespace xenithium::arch::glm_dsa {

namespace k = xenithium::kernels;
using bf16 = sycl::ext::oneapi::bfloat16;

namespace {

sycl::event swiglu_plain(sycl::queue &q, int rows, int inter_c, const float *gu, bf16 *h) {
  const size_t n = static_cast<size_t>(rows) * static_cast<size_t>(inter_c);
  return q.parallel_for(sycl::range<1>(n), [=](sycl::id<1> i) {
    const size_t r = i[0] / static_cast<size_t>(inter_c);
    const size_t j = i[0] % static_cast<size_t>(inter_c);
    const float *row = gu + r * static_cast<size_t>(2 * inter_c);
    const float g = static_cast<float>(bf16(row[j]));
    const float u = static_cast<float>(bf16(row[static_cast<size_t>(inter_c) + j]));
    h[i[0]] = bf16(g / (1.0f + sycl::exp(-g)) * u);
  });
}

}  // namespace

FfnSet FfnSet::from(const load::DenseStore &dense, const Config &cfg, int cards) {
  FfnSet s;
  if (cfg.dense_layers > 0 && cfg.inter % (16 * cards))
    throw std::runtime_error("glm_dsa ffn: intermediate_size does not split into 16-column tiles per card");
  s.inter_c = cfg.dense_layers > 0 ? cfg.inter / cards : 0;
  s.w.assign(static_cast<size_t>(cards), std::vector<FfnWeights>(static_cast<size_t>(cfg.layers)));
  for (int c = 0; c < cards; ++c)
    for (int l = 0; l < cfg.dense_layers; ++l) {
      FfnWeights w;
      w.gu = dense.at(c, block_name(l, "ffn_gate.weight")).dense();
      w.down = dense.at(c, block_name(l, "ffn_down.weight")).dense();
      if (w.gu.n != 2 * s.inter_c || w.gu.k != cfg.hidden || w.down.n != cfg.hidden || w.down.k != s.inter_c)
        throw std::runtime_error("glm_dsa ffn: layer " + std::to_string(l) + " unexpected gate|up / down shapes");
      s.w[static_cast<size_t>(c)][static_cast<size_t>(l)] = w;
    }
  return s;
}

sycl::event ffn_decode(sycl::queue &q, int rows, const bf16 *x, const FfnWeights &w, int inter_c, const FfnScratch &sc,
                       const k::PairWire *wire, int parity, bf16 *out) {
  k::dense_gemm(q, rows, x, w.gu, sc.gu);
  swiglu_plain(q, rows, inter_c, sc.gu, sc.h);
  k::dense_gemm(q, rows, sc.h, w.down, sc.partial);
  return k::pair_reduce(q, rows, w.down.n, sc.partial, wire, parity, out);
}

}  // namespace xenithium::arch::glm_dsa
