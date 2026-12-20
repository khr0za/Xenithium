// Host checks of the fp32 operations used by the GLM-5.3 Full attention kernels.
// Reference equations: llama.cpp src/models/glm-dsa.cpp and ggml-cpu/ops.cpp
// (ggml_compute_forward_lightning_indexer). Device DPAS and bf16 rounding require a GPU check.
#include "../src/arch/glm_dsa/attn_math.hpp"
#include "../src/arch/glm_dsa/step.hpp"
#ifdef GLM_DSA_GGML_REFERENCE
#include "glm_dsa_ggml.hpp"
#endif

#include <algorithm>
#include <array>
#include <complex>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <vector>

namespace {
namespace mla = xenithium::arch::glm_dsa::mla;

void near(const char *name, double got, double want, double tolerance) {
  if (std::abs(got - want) <= tolerance) return;
  std::fprintf(stderr, "%s got %.10g, expected %.10g within %.3g\n", name, got, want, tolerance);
  std::exit(1);
}

using Index = std::array<float, 128>;
const auto inv = mla::inverse_frequencies(8000000.f);
const auto hadamard = mla::make_hadamard(128);

Index prepare(Index x, int pos) {
  for (int p = 0; p < 32; ++p) {
    const int i = p * 2;
    mla::rotate(x[i], x[i + 1], pos, inv[p], x[i], x[i + 1]);
  }
  Index out{};
  for (int i = 0; i < 128; ++i) out[i] = mla::hadamard_element(hadamard.data(), x.data(), i);
  return out;
}

// Use complex multiplication for LLAMA_ROPE_TYPE_NORM. The frequency follows
// ggml-sycl/rope.cpp, including its single precision theta_scale at long positions.
Index rotate_reference(Index x, int pos) {
  const float step = std::pow(8000000.f, -2.f / 64);
  for (int p = 0; p < 32; ++p) {
    const float phase = pos * std::pow(step, static_cast<float>(p));
    const auto y = std::complex<double>(x[2 * p], x[2 * p + 1]) * std::polar(1., static_cast<double>(phase));
    x[2 * p] = static_cast<float>(y.real());
    x[2 * p + 1] = static_cast<float>(y.imag());
  }
  return x;
}

void segments() {
  namespace k = xenithium::kernels;
  using xenithium::arch::glm_dsa::prepare_segments;
  int32_t records[16 * k::kSegRec]{};
  int64_t positions[16]{};
  int slots[16];
  for (int i = 0; i < 16; ++i) slots[i] = 15 - i;
  for (int n = 1; n <= 16; ++n)
    near("empty slots", prepare_segments(records, positions, 16, 4096, slots, n, n > 1), 1, 0);
  for (int i = 0; i < 16; ++i) positions[i] = 256 * i;
  for (int n = 1; n <= 16; ++n) {
    near("batch bound", prepare_segments(records, positions, 16, 4096, slots, n, n > 1), 3841, 0);
    for (int r = 0; r < n; ++r) {
      const auto row = k::seg_row(records, k::kSegRec, n > 1, r);
      near("batch slot", row.slot, 15 - r, 0);
      near("batch position", row.pos, 256 * (15 - r), 0);
    }
  }
  near("prompt bound", prepare_segments(records, positions, 16, 4096, slots, 32, false), 3872, 0);
  near("last prompt position", k::seg_row(records, k::kSegRec, 0, 31).pos, 3871, 0);
  slots[15] = slots[0];
  try {
    prepare_segments(records, positions, 16, 4096, slots, 16, true);
  } catch (const std::invalid_argument &) {
    return;
  }
  throw std::runtime_error("repeated slot would overwrite a cache entry");
}

void indexer() {
  near("signed-zero score tie", mla::score_key(-0.f), mla::score_key(+0.f), 0);
  constexpr int n = 2065, topk = 2048;
  std::array<Index, 32> q{}, qr{};
  for (int h = 0; h < 32; ++h) {
    Index x;
    for (int i = 0; i < 128; ++i) x[i] = ((h * 17 + i * 13 + h * i) % 97 - 48) / 32.f;
    q[h] = prepare(x, 1048575);
    qr[h] = rotate_reference(x, 1048575);
  }
  std::vector<float> scores(n);
  std::vector<double> reference(n);
#ifdef GLM_DSA_GGML_REFERENCE
  std::vector<Index> keys(n);
#endif
  for (int t = 0; t < n; ++t) {
    // Low variance distinguishes the graph's zero LayerNorm epsilon from RMS epsilon.
    Index key, ref;
    for (int i = 0; i < 128; ++i) key[i] = 0.125f + ((i * 61 + t * 3) % 127 - 63) / 65536.f;
    const double mean = std::accumulate(key.begin(), key.end(), 0.) / 128;
    double variance = 0;
    for (float x : key) variance += (x - mean) * (x - mean) / 128;
    for (int i = 0; i < 128; ++i) {
      const float gain = 0.75f + (i % 7) / 16.f, bias = (i % 11 - 5) / 32.f;
      ref[i] = static_cast<float>((key[i] - mean) / std::sqrt(variance) * gain + bias);
      key[i] = mla::index_key(static_cast<float>(key[i] - mean), static_cast<float>(variance), 0.f, gain, bias);
    }
    key = prepare(key, t);
    // H is orthogonal. The untransformed double dot is an independent score reference.
    ref = rotate_reference(ref, t);
#ifdef GLM_DSA_GGML_REFERENCE
    keys[t] = key;
#endif
    for (int h = 0; h < 32; ++h) {
      const float w = (h % 9 - 4) / 4.f;
      const float dot = std::inner_product(key.begin(), key.end(), q[h].begin(), 0.f);
      scores[t] += mla::index_term(dot, w * mla::index_scale);
      double raw = 0;
      for (int i = 0; i < 128; ++i) raw += static_cast<double>(qr[h][i]) * ref[i];
      reference[t] += std::max(raw, 0.) * w / std::sqrt(32. * 128);
    }
    near("indexer score", scores[t], reference[t], 5e-6);
  }
  std::vector<int> ids(n);
  std::iota(ids.begin(), ids.end(), 0);
  auto expected = ids;
  std::stable_sort(ids.begin(), ids.end(), [&](int a, int b) { return mla::score_key(scores[a]) > mla::score_key(scores[b]); });
  std::stable_sort(expected.begin(), expected.end(), [&](int a, int b) { return reference[a] > reference[b]; });
  std::sort(ids.begin(), ids.begin() + topk);
  std::sort(expected.begin(), expected.begin() + topk);
  for (int i = 0; i < topk; ++i) near("top-2048 membership", ids[i], expected[i], 0);
#ifdef GLM_DSA_GGML_REFERENCE
  glm_dsa_test::Graph g;
  float weights[32];
  for (int h = 0; h < 32; ++h) weights[h] = (h % 9 - 4) / 4.f;
  auto *proj = ggml_scale(g.ctx, g.input(weights, 32), 1.f / std::sqrt(128.f * 32));
  auto *mask = ggml_set_zero(ggml_new_tensor_2d(g.ctx, GGML_TYPE_F16, n, 1));
  auto *score = ggml_lightning_indexer(g.ctx, g.input(q[0].data(), 128, 32), g.input(keys[0].data(), 128, 1, n), proj, mask);
  auto *selected = ggml_cont(g.ctx, ggml_top_k(g.ctx, score, topk));
  g.run(selected);
  for (int i = 0; i < n; ++i) near("ggml_lightning_indexer", scores[i], ggml_get_data_f32(score)[i], 5e-6);
  auto *picks = static_cast<int32_t *>(selected->data);
  std::sort(picks, picks + topk);
  for (int i = 0; i < topk; ++i) near("ggml_top_k membership", ids[i], picks[i], 0);
  std::puts("ggml CPU lightning indexer and top-2048 passed");
#endif
}

void attention(int count) {
  // Sparse Wkb with one nonzero per latent lets the reference expand each key
  // into the original 192 coordinates before the dot. The kernel absorbs Wkb into Q.
  std::array<float, 256> query;
  for (int i = 0; i < 256; ++i) query[i] = (i % 17 - 8) / 8.f;
  std::array<float, 576> qabs;
  for (int i = 0; i < 512; ++i) qabs[i] = query[i % 192] * (i % 5 - 2);
  std::copy(query.begin() + 192, query.end(), qabs.begin() + 512);
  std::vector<std::array<float, 576>> cache(count);
  std::vector<double> ref(count);
  std::vector<float> logits(count);
  for (int t = 0; t < count; ++t) {
    auto &kv = cache[t];
    for (int i = 0; i < 576; ++i) kv[i] = ((t * 7 + i * 13 + t * i) % 131 - 65) / 32.f;
    logits[t] = std::inner_product(kv.begin(), kv.end(), qabs.begin(), 0.f) * mla::qk_scale;
    std::array<double, 256> expanded{};
    for (int i = 0; i < 512; ++i) expanded[i % 192] += kv[i] * (i % 5 - 2);
    std::copy(kv.begin() + 512, kv.end(), expanded.begin() + 192);
    ref[t] = std::inner_product(query.begin(), query.end(), expanded.begin(), 0.) / std::sqrt(256.);
    near("MLA logit", logits[t], ref[t], 1e-6);
  }

  const int tiles = (count + mla::tile - 1) / mla::tile;
  std::vector<float> partial(tiles * mla::part_stride);
  for (int j = 0; j < tiles; ++j) {
    float *p = partial.data() + j * mla::part_stride;
    const int lo = j * mla::tile, hi = std::min(count, lo + mla::tile);
    p[512] = *std::max_element(logits.begin() + lo, logits.begin() + hi);
    for (int t = lo; t < hi; ++t) {
      const float e = std::exp(logits[t] - p[512]);
      p[513] += e;
      for (int i = 0; i < 512; ++i) p[i] += cache[t][i] * e;
    }
  }
  // Compare the device merge with a single global double softmax.
  const double peak = *std::max_element(ref.begin(), ref.end());
  double den = 0;
  std::array<double, 512> out{};
  for (int t = 0; t < count; ++t) {
    const double p = std::exp(ref[t] - peak);
    den += p;
    for (int i = 0; i < 512; ++i) out[i] += cache[t][i] * p;
  }
  for (int i = 0; i < 512; ++i)
    near("MLA normalized latent", mla::merge_tiles(partial.data(), tiles, i), out[i] / den, 2e-6);
#ifdef GLM_DSA_GGML_REFERENCE
  glm_dsa_test::Graph g;
  // QK uses all 576 components. Only the 512 latent components contribute to V.
  auto *k = g.input(cache[0].data(), 576, count);
  auto *dot = ggml_mul_mat(g.ctx, k, g.input(qabs.data(), 576));
  auto *prob = ggml_soft_max(g.ctx, ggml_scale(g.ctx, dot, 1.f / std::sqrt(256.f)));
  auto *v = ggml_view_2d(g.ctx, k, 512, count, k->nb[1], 0);
  auto *values = ggml_cont(g.ctx, ggml_transpose(g.ctx, v));
  auto *latent = ggml_mul_mat(g.ctx, values, prob);
  g.run(latent);
  for (int i = 0; i < 512; ++i)
    near("ggml MLA", mla::merge_tiles(partial.data(), tiles, i), ggml_get_data_f32(latent)[i], 2e-6);
  std::printf("ggml CPU MLA passed with %d keys\n", count);
#endif
}
}  // namespace

int main() {
  segments();
  indexer();
  for (int n : {1, 67, 2048}) attention(n);
  std::puts("GLM-DSA host math passed");
}
