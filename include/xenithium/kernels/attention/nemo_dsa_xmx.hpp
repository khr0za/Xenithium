#pragma once
// B-Line, built on Niluthon's Xenithium (Apache-2.0).
// 256-GRF ESIMD XMX prefill kernels for NemoChonk 8-layer DSA-MQA:
//   1. Tiled BF16-DPAS Lightning Indexer (32-row Q x 256-key L2-ordered blocks, FP8 E4M3 & FP16 keys)
//      with fused per-16-key tile maximum (block_max) for exact two-stage Top-2048 filtering.
//   2. Exact Block-Max-Filtered Top-2048 token selector (bit-identical to full radix scan).
//   3. 4-thread ESIMD BF16-DPAS Flash Attention for LH={4,8,16}, D=256 (int4 / int8-v4 / fp16 KV,
//      sparse top-2048 or dense causal prefill).

#include <cstddef>
#include <cstdint>
#include <sycl/sycl.hpp>

namespace xenithium::kernels::nemo_dsa {

using bf16 = sycl::ext::oneapi::bfloat16;

enum class KvKind : int {
  fp16 = 0,
  int8_v4 = 1,
  int4 = 2,
};

struct KvView {
  const void *keys = nullptr;
  const void *values = nullptr;
  const void *ks = nullptr;
  const void *vs = nullptr;
  size_t base_off = 0;
  KvKind kind = KvKind::int4;
};

void index_scores_fp8_xmx(sycl::queue &q, const float *query, const uint8_t *keys, const float *weights,
                          uint32_t *ranks, uint32_t *block_max, int pos_imm, int rows, int stride, int bm_stride);

void index_scores_f16_xmx(sycl::queue &q, const float *query, const sycl::half *keys, const float *weights,
                          uint32_t *ranks, uint32_t *block_max, int pos_imm, int rows, int stride, int bm_stride);

void select_tokens_bm(sycl::queue &q, const uint32_t *ranks, const uint32_t *block_max, int32_t *selected,
                      int pos_imm, int rows, int stride, int bm_stride);

void attend_i4_s8_128(sycl::queue &q, const float *query, KvView kv, const int32_t *selected, int pos_imm,
                      int lh, int rows, int nsplit, float *partials, bf16 *result_bf16);

void attend_i4_bf16_decode_128(sycl::queue &q, const float *query, KvView kv, const int32_t *selected,
                               const int32_t *pos_d, int pos_imm, int lh, int rows, int nsplit, float *partials,
                               bf16 *result_bf16, const uint32_t *tree_mask_d = nullptr, int row_off = 0);

void attend_i4_s8_decode_128(sycl::queue &q, const float *query, KvView kv, const int32_t *selected,
                             const int32_t *pos_d, int pos_imm, int lh, int rows, int nsplit, float *partials,
                             bf16 *result_bf16, const uint32_t *tree_mask_d = nullptr, int row_off = 0);

void index_scores_fp8_dec_128(sycl::queue &q, const float *query, const uint8_t *keys, const float *weights,
                              uint32_t *ranks, const int32_t *pos_d, int pos_imm, int bucket_max, int rows,
                              int stride, const uint32_t *tree_mask_d = nullptr, int row_off = 0);

void index_scores_fp8_128(sycl::queue &q, const float *query, const uint8_t *keys, const float *weights,
                          uint32_t *ranks, uint32_t *block_max, int pos_imm, int rows, int stride, int bm_stride);

void select_tokens_bm_128(sycl::queue &q, const uint32_t *ranks, const uint32_t *block_max, int32_t *selected,
                          int pos_imm, int rows, int stride, int bm_stride);

void attend_xmx_prefill(sycl::queue &q, const float *query, KvView kv, const int32_t *selected, int pos_imm,
                        int lh, int rows, int nsplit, float *partials, bf16 *result_bf16);

}  // namespace xenithium::kernels::nemo_dsa
