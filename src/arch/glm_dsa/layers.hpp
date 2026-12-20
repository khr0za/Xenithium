// Xenithium · glm_dsa layer weight sets (RMSNorm weights, MLA + DSA weights, RoPE/Hadamard tables) and plain RMSNorm kernel.
#pragma once

#include <cstddef>
#include <functional>
#include <vector>
#include <sycl/sycl.hpp>

#include "xenithium/arch/glm_dsa/arch.hpp"
#include "xenithium/kernels/gemm/dense.hpp"
#include "xenithium/load/dense_store.hpp"
#include "xenithium/rt/fabric.hpp"

namespace xenithium::arch::glm_dsa {

using SetAlloc = std::function<void *(int card, size_t bytes)>;

struct NormSet {
  float eps = 1e-5f;
  std::vector<std::vector<const float *>> attn;  // [card][layer] fp32 [hidden]
  std::vector<std::vector<const float *>> ffn;   // [card][layer] fp32 [hidden]
  static NormSet from(const load::DenseStore &dense, const Config &cfg, int cards);
};

struct MlaDsaWeights {
  kernels::DenseWeights a;    // [q_rank + latent + rope_dims][hidden] (replicated)
  kernels::DenseWeights qb;   // [hq * qk_dim][q_rank] (row-split)
  const sycl::ext::oneapi::bfloat16 *kb = nullptr;  // [hq][latent][qk_nope] raw bf16
  const sycl::ext::oneapi::bfloat16 *vb = nullptr;  // [hq][v_dim][latent] raw bf16
  kernels::DenseWeights o;    // [hidden][hq * v_dim] (col-split)
  const float *q_norm = nullptr;   // [q_rank] fp32
  const float *kv_norm = nullptr;  // [latent] fp32
  // Full indexer layers only (null on shared indexer layers):
  bool full_indexer = false;
  kernels::DenseWeights iqb;  // [idx_heads * idx_dim][q_rank] (replicated bf16)
  kernels::DenseWeights ikp;  // [idx_dim + idx_heads][hidden] = [indexer.attn_k | indexer.proj] (replicated bf16)
  const float *ik_w = nullptr;  // [idx_dim] fp32
  const float *ik_b = nullptr;  // [idx_dim] fp32
};

struct MlaDsaSet {
  MlaDsaDims dims;
  int cards = 2;
  std::vector<std::vector<MlaDsaWeights>> w;  // [card][layer]
  std::vector<const float *> hadamard;        // [card] fp32 [idx_dim][idx_dim] orthonormal Walsh-Hadamard matrix
  std::vector<const float *> inv_freq;        // [card] fp32 [rope_dims / 2] RoPE inverse frequencies
  int hq() const { return dims.heads / cards; }
  static MlaDsaSet from(Fabric &fab, const load::DenseStore &dense, const Config &cfg, int cards, const SetAlloc &alloc);
};

// Plain pre-norm residual update + RMSNorm with F32 weights:
//   if (add != nullptr) res[r][i] = bf16(res[r][i] + add[r][i]);
//   xn[r][i] = bf16(res[r][i] * rsqrt(mean(res[r]^2) + eps) * w[i]);
sycl::event rms_norm_f32(sycl::queue &q, int rows, int hidden, sycl::ext::oneapi::bfloat16 *res,
                         const sycl::ext::oneapi::bfloat16 *add, const float *w, float eps,
                         sycl::ext::oneapi::bfloat16 *xn);

// Plain residual add without norm: res[r][i] = bf16(res[r][i] + add[r][i]).
sycl::event residual_add(sycl::queue &q, int rows, int hidden, sycl::ext::oneapi::bfloat16 *res,
                         const sycl::ext::oneapi::bfloat16 *add);

}  // namespace xenithium::arch::glm_dsa
