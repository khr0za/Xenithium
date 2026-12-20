#include "layers.hpp"
#include "attn_math.hpp"

#include <cmath>
#include <stdexcept>
#include <string>
#include <vector>

namespace xenithium::arch::glm_dsa {

namespace k = xenithium::kernels;
using bf16 = sycl::ext::oneapi::bfloat16;
using Store = model::DenseSpec::Store;

namespace {

const load::DeviceTensor &raw(const load::DenseStore &d, int c, const std::string &name, size_t bytes) {
  const auto &t = d.at(c, name);
  if (t.store != Store::raw) throw std::runtime_error("glm_dsa: " + name + " must be raw in dense plan");
  if (t.bytes != bytes)
    throw std::runtime_error("glm_dsa: " + name + " has " + std::to_string(t.bytes) + " bytes on card " + std::to_string(c) +
                             ", want " + std::to_string(bytes));
  return t;
}

const float *f32(const load::DenseStore &d, int c, const std::string &name, size_t n) {
  return reinterpret_cast<const float *>(raw(d, c, name, n * 4).ptr);
}

k::DenseWeights mat(const load::DenseStore &d, int c, const std::string &name, int n, int cols) {
  const auto w = d.at(c, name).dense();
  if (w.n != n || w.k != cols)
    throw std::runtime_error("glm_dsa: " + name + " is " + std::to_string(w.n) + "x" + std::to_string(w.k) + " on card " +
                             std::to_string(c) + ", want " + std::to_string(n) + "x" + std::to_string(cols));
  return w;
}

}  // namespace

NormSet NormSet::from(const load::DenseStore &dense, const Config &cfg, int cards) {
  NormSet s;
  s.eps = static_cast<float>(cfg.rms_eps);
  s.attn.assign(static_cast<size_t>(cards), std::vector<const float *>(static_cast<size_t>(cfg.layers)));
  s.ffn.assign(static_cast<size_t>(cards), std::vector<const float *>(static_cast<size_t>(cfg.layers)));
  for (int c = 0; c < cards; ++c) {
    for (int l = 0; l < cfg.layers; ++l) {
      s.attn[static_cast<size_t>(c)][static_cast<size_t>(l)] =
          f32(dense, c, block_name(l, "attn_norm.weight"), static_cast<size_t>(cfg.hidden));
      s.ffn[static_cast<size_t>(c)][static_cast<size_t>(l)] =
          f32(dense, c, block_name(l, "ffn_norm.weight"), static_cast<size_t>(cfg.hidden));
    }
  }
  return s;
}

MlaDsaSet MlaDsaSet::from(Fabric &fab, const load::DenseStore &dense, const Config &cfg, int cards, const SetAlloc &alloc) {
  MlaDsaSet s;
  s.dims = cfg.mla_dims();
  s.cards = cards;
  if (cfg.heads % cards) throw std::runtime_error("glm_dsa mla: num_attention_heads does not divide by cards");
  const int hq = cfg.heads / cards;
  const int H = cfg.hidden, R = cfg.q_rank, K = cfg.latent, DN = cfg.qk_nope(), DV = cfg.v_dim, D = cfg.qk_dim;
  const int KVA = cfg.kv_a_width(), IH = cfg.idx_heads, ID = cfg.idx_dim;

  const auto hd = mla::make_hadamard(ID);
  const auto inv_f = mla::inverse_frequencies(static_cast<float>(cfg.rope_base));

  s.w.assign(static_cast<size_t>(cards), std::vector<MlaDsaWeights>(static_cast<size_t>(cfg.layers)));
  s.hadamard.resize(static_cast<size_t>(cards));
  s.inv_freq.resize(static_cast<size_t>(cards));
  for (int c = 0; c < cards; ++c) {
    auto &q = fab.compute(static_cast<size_t>(c));
    auto *hd_dev = static_cast<float *>(alloc(c, hd.size() * sizeof(float)));
    auto *if_dev = static_cast<float *>(alloc(c, inv_f.size() * sizeof(float)));
    q.memcpy(hd_dev, hd.data(), hd.size() * sizeof(float));
    q.memcpy(if_dev, inv_f.data(), inv_f.size() * sizeof(float));
    q.wait();
    s.hadamard[static_cast<size_t>(c)] = hd_dev;
    s.inv_freq[static_cast<size_t>(c)] = if_dev;

    for (int l = 0; l < cfg.layers; ++l) {
      auto B = [&](const char *rest) { return block_name(l, rest); };
      MlaDsaWeights w;
      w.a = mat(dense, c, B("attn_q_a.weight"), R + KVA, H);
      w.qb = mat(dense, c, B("attn_q_b.weight"), hq * D, R);
      w.kb = reinterpret_cast<const bf16 *>(raw(dense, c, B("attn_k_b.weight"), static_cast<size_t>(hq) * K * DN * 2).ptr);
      w.vb = reinterpret_cast<const bf16 *>(raw(dense, c, B("attn_v_b.weight"), static_cast<size_t>(hq) * DV * K * 2).ptr);
      w.o = mat(dense, c, B("attn_output.weight"), H, hq * DV);
      w.q_norm = f32(dense, c, B("attn_q_a_norm.weight"), static_cast<size_t>(R));
      w.kv_norm = f32(dense, c, B("attn_kv_a_norm.weight"), static_cast<size_t>(K));
      w.full_indexer = cfg.is_indexer_full(l);
      if (w.full_indexer) {
        w.iqb = mat(dense, c, B("indexer.attn_q_b.weight"), IH * ID, R);
        w.ikp = mat(dense, c, B("indexer.attn_k.weight"), ID + IH, H);
        w.ik_w = f32(dense, c, B("indexer.k_norm.weight"), static_cast<size_t>(ID));
        w.ik_b = f32(dense, c, B("indexer.k_norm.bias"), static_cast<size_t>(ID));
      }
      s.w[static_cast<size_t>(c)][static_cast<size_t>(l)] = w;
    }
  }
  return s;
}

class GlmDsaRmsNormK;
sycl::event rms_norm_f32(sycl::queue &q, int rows, int hidden, bf16 *res, const bf16 *add, const float *w, float eps, bf16 *xn) {
  constexpr int kWg = 256;
  return q.parallel_for<GlmDsaRmsNormK>(
      sycl::nd_range<2>({static_cast<size_t>(rows), kWg}, {1, kWg}), [=](sycl::nd_item<2> it) {
        const int r = static_cast<int>(it.get_group(0));
        const int lid = static_cast<int>(it.get_local_id(1));
        const auto g = it.get_group();
        const size_t base = static_cast<size_t>(r) * static_cast<size_t>(hidden);
        float ss = 0.0f;
        for (int i = lid; i < hidden; i += kWg) {
          float v = static_cast<float>(res[base + i]);
          if (add) {
            v = static_cast<float>(bf16(v + static_cast<float>(add[base + i])));
            res[base + i] = bf16(v);
          }
          ss += v * v;
        }
        ss = sycl::reduce_over_group(g, ss, sycl::plus<float>());
        const float inv = sycl::rsqrt(ss / static_cast<float>(hidden) + eps);
        for (int i = lid; i < hidden; i += kWg) {
          const float v = static_cast<float>(res[base + i]);
          xn[base + i] = bf16(v * inv * w[i]);
        }
      });
}

class GlmDsaResAddK;
sycl::event residual_add(sycl::queue &q, int rows, int hidden, bf16 *res, const bf16 *add) {
  const size_t n = static_cast<size_t>(rows) * static_cast<size_t>(hidden);
  return q.parallel_for<GlmDsaResAddK>(sycl::range<1>(n), [=](sycl::id<1> i) {
    res[i[0]] = bf16(static_cast<float>(res[i[0]]) + static_cast<float>(add[i[0]]));
  });
}

}  // namespace xenithium::arch::glm_dsa
