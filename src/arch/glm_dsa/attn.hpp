// Xenithium · GLM-DSA MLA + Lightning Indexer decode attention (SYCL).
//
// Matches llama.cpp's llama_model_glm_dsa::graph (src/models/glm-dsa.cpp):
//   [qa(2048) | kv_cmpr(512) | k_pe(64)] = x . Wa^T
//   qr        = bf16(rmsnorm(qa) * q_norm)
//   kv_lat    = bf16(rmsnorm(kv_cmpr) * kv_norm)
//   k_pe      = bf16(rope_norm(k_pe, pos))
//   kv_cache[slot][pos] = [kv_lat(512) | k_pe(64)]
//   q         = qr . Wqb^T  -> per head h: [q_nope(192) | q_pe(64)]
//   q_abs[h]  = [bf16(Wkb[h] . q_nope[h]) (512) | bf16(rope_norm(q_pe[h], pos)) (64)]
//   Full indexer layers (0, 1, 2, 6, 10, ..., 74):
//     [ik(128) | iw(32)] = x . Wikp^T;  iq(32x128) = qr . Wiqb^T
//     ik = hadamard(rope_norm_64(layernorm(ik, ik_w, ik_b), pos)) -> idx_cache[slot][pos]
//     iq = hadamard(rope_norm_64(iq, pos));  iw *= 1 / sqrt(idx_heads * idx_dim)
//     when pos >= idx_topk (2048): score(t) = sum_h max(dot(iq_h, ik_t), 0) * iw_h -> top_k[r][0..2047]
//   Shared indexer layers reuse the previous full layer's top_k indices.
//   MLA attention (absorbed MQA):
//     score(t) = dot(q_abs[h], kv_cache[slot][t]) / sqrt(qk_dim)
//     ol[h]    = bf16(sum_t softmax(score(t)) * kv_cache[slot][t][0..511])
//     attn[h]  = bf16(Wvb[h] . ol[h])  (512 -> 256)
//     out      = pair_reduce(attn . Wo^T)
#pragma once

#include <cstdint>
#include <sycl/sycl.hpp>

#include "attn_math.hpp"
#include "layers.hpp"
#include "xenithium/kernels/comm/wire.hpp"
#include "xenithium/kernels/rows.hpp"

namespace xenithium::arch::glm_dsa {

struct MlaDsaCache {
  sycl::ext::oneapi::bfloat16 *kv = nullptr;   // [slots][max_tokens][latent + rope_dims] (576 bf16/token)
  sycl::ext::oneapi::bfloat16 *ik = nullptr;   // [slots][max_tokens][idx_dim] (128 bf16/token; null on shared layers)
  int max_tokens = 0;
};

inline size_t mla_dsa_part_floats(size_t rows, int hq) {
  return rows * hq * mla::max_tiles * mla::part_stride;
}

struct MlaDsaScratch {
  float *part = nullptr;                              // [R][hq][max_tiles][part_stride]
  float *ya = nullptr;                                // [R][q_rank + latent + rope_dims]
  sycl::ext::oneapi::bfloat16 *qr = nullptr;          // [R][q_rank]
  float *yq = nullptr;                                // [R][hq * qk_dim]
  sycl::ext::oneapi::bfloat16 *qabs = nullptr;        // [R][hq][latent + rope_dims]
  sycl::ext::oneapi::bfloat16 *ol = nullptr;          // [R][hq][latent]
  sycl::ext::oneapi::bfloat16 *attn = nullptr;        // [R][hq * v_dim]
  float *partial = nullptr;                           // [R][hidden]
  // Lightning indexer scratch (shared across layers; sel/sel_n persist from each full layer to following shared layers):
  float *yikp = nullptr;                              // [R][idx_dim + idx_heads]
  float *yiq = nullptr;                               // [R][idx_heads * idx_dim]
  sycl::ext::oneapi::bfloat16 *iq_rot = nullptr;      // [R][idx_heads * idx_dim]
  float *iw = nullptr;                                // [R][idx_heads]
  float *idx_scores = nullptr;                        // [R][max_tokens]
  int32_t *sel = nullptr;                             // [R][idx_topk]
  int32_t *sel_n = nullptr;                           // [R]
};

struct MlaDsaStep {
  const int32_t *seg = nullptr;  // device segment records (kernels/rows.hpp kSegRec)
  int pos_bound = 0;             // max(pos) + 1 <= max_tokens
  int stride = kernels::kSegRec;
  int seg_rows = 0;              // 0 = single sequence, 1 = one sequence per row (step_slots)
};

sycl::event mla_dsa_decode(sycl::queue &q, const MlaDsaDims &d, int hq, int rows,
                           const sycl::ext::oneapi::bfloat16 *x, const MlaDsaWeights &w, const float *inv_freq,
                           const float *hadamard, const MlaDsaCache &c, const MlaDsaStep &step,
                           const MlaDsaScratch &sc, const kernels::PairWire *wire, int wire_parity,
                           sycl::ext::oneapi::bfloat16 *out);

}  // namespace xenithium::arch::glm_dsa
