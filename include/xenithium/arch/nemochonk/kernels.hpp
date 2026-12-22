// Xenithium · SYCL kernels for Mistral 5 NemoChonk (Wide Residual, Clamped ReLU^2,
// Householder-3 Gated DeltaProduct, DSA Sparse MQA, Latent Shortcut MXFP4 MoE).
#pragma once

#include <cstdint>
#include <utility>
#include <vector>

#include <sycl/sycl.hpp>

namespace xenithium::arch::nemochonk {

using bf16 = sycl::ext::oneapi::bfloat16;

// Profiling: several kernels make more launches than the one whose event they return. While a log is set, those on
// its queue are written there. Null (the default) = no log. Not thread-safe: the model's own thread sets and runs it.
enum class Stage : uint8_t { conv, recurrence, score, select, attention };
struct AttnRowsScratch;  // prefill_kernels.hpp

struct LaunchLog {
  const sycl::queue *queue = nullptr;
  std::vector<std::pair<Stage, sycl::event>> launches;
};
void log_launches(LaunchLog *log);

// Wide residual read + RMSNorm:
//   mix[r, d] = sum_{s=0}^{S-1} bf16(sigmoid(read_logit[s])) * R[r, s, d]
//   out[r, d] = bf16( rmsnorm(bf16(mix[r, :]), eps) * weight[d] )
sycl::event wide_read_rmsnorm(sycl::queue &q, int rows, int hidden, int streams,
                              const bf16 *R, const float *read_logit, const bf16 *weight, float eps,
                              bf16 *out);

// Fused dual wide residual read + RMSNorm (reads R once for both mixer and shortcut MoE inputs).
sycl::event wide_read_rmsnorm_pair(sycl::queue &q, int rows, int hidden, int streams,
                                   const bf16 *R,
                                   const float *read_logit_a, const bf16 *weight_a, bf16 *out_a,
                                   const float *read_logit_b, const bf16 *weight_b, bf16 *out_b,
                                   float eps);

// Wide residual write (in-place update of R[rows][streams][hidden]):
//   write_s = 2 * sigmoid(write_logit[s])
//   ret_s   = 1 - max_forget * sigmoid(-retention_logit[s])
//   R[r, s, d] = bf16( R[r, s, d] * ret_s + (update[r, d] + bf16(extra_f32[r, d])) * write_s )
// extra_f32 may be nullptr.
sycl::event wide_write(sycl::queue &q, int rows, int hidden, int streams,
                       bf16 *R, const bf16 *update, const float *extra_f32,
                       const float *write_logit, const float *retention_logit, float max_forget);

// Clamped squared ReLU: out[i] = bf16( relu(bf16(scale * tanh(x[i] / scale)))^2 )
sycl::event clamped_relu2_f32_to_bf16(sycl::queue &q, size_t n, const float *in, bf16 *out, float clamp_scale);

// Standard RMSNorm: out[r, d] = bf16( x[r, d] * rsqrt(mean(x^2) + eps) * w[d] )
sycl::event rmsnorm_bf16(sycl::queue &q, int rows, int dim, const bf16 *x, const bf16 *w, float eps, bf16 *out);

// Standard LayerNorm: out[r, d] = bf16( (x - mean) * rsqrt(var + eps) * w[d] + b[d] )
sycl::event layernorm_bf16(sycl::queue &q, int rows, int dim, const bf16 *x, const bf16 *w, const bf16 *b, float eps, bf16 *out);
sycl::event layernorm_f32_to_bf16(sycl::queue &q, int rows, int dim, const float *x, int x_stride,
                                  const bf16 *w, const bf16 *b, float eps, bf16 *out);

// Wide residual raw read (without RMSNorm, for MTP hidden-state tap):
//   out[r, d] = bf16( sum_{s=0}^{S-1} bf16(sigmoid(read_logit[s])) * R[r, s, d] )
sycl::event wide_read_raw(sycl::queue &q, int rows, int hidden, int streams,
                          const bf16 *R, const float *read_logit, bf16 *out);

// Single-stream residual add (for MTP layer):
//   out[i] = bf16( float(x[i]) + float(a[i]) + (extra_f32 ? float(bf16(extra_f32[i])) : 0) )
sycl::event residual_add_bf16(sycl::queue &q, size_t n, const bf16 *x, const bf16 *a, const float *extra_f32, bf16 *out);

// Gather selected rows: dst[i, :] = src[src_rows[i], :] for i in 0..n_rows-1.
sycl::event gather_rows_bf16(sycl::queue &q, int n_rows, int dim, const bf16 *src, const int32_t *src_rows, bf16 *dst);

// dst[r, :] = src[r, col0 .. col0 + cols), packed.
sycl::event take_columns_bf16(sycl::queue &q, int rows, int dim, int col0, int cols, const bf16 *src, bf16 *dst);

// Float32 -> BF16 cast
sycl::event f32_to_bf16(sycl::queue &q, size_t n, const float *in, bf16 *out);

// ---- GDP Linear Attention (Gated DeltaProduct, H=3 Householder updates) ------------------------------

// Causal Conv1D (kernel_size=4, no bias) + SiLU for a contiguous sequence of `rows` tokens on one slot,
// OR for a batch of 1-row decode steps across `n_slots` slots (slot_ids != nullptr).
// qkv_in: [rows, total_ch] fp32 (from dense_gemm / pf_dense), qkv_out: [rows, total_ch] bf16.
// conv_w: [total_ch, 4] bf16 (oldest tap 0 .. newest tap 3).
// conv_state: [max_slots, 3, total_ch] bf16 (slot_s, tap 0..2 = x[t-3], x[t-2], x[t-1]).
sycl::event gdp_conv1d_silu_prefill(sycl::queue &q, int rows, int total_ch, int in_stride,
                                    const float *qkv_in, const bf16 *conv_w,
                                    bf16 *conv_state_slot, bf16 *qkv_out);

sycl::event gdp_conv1d_silu_decode(sycl::queue &q, int batch, int total_ch, int in_stride, const int32_t *slot_ids,
                                   const float *qkv_in, const bf16 *conv_w,
                                   bf16 *conv_state_all, bf16 *qkv_out);

// Speculative verify Conv1D + SiLU: reads conv_state_all[seg_slots[s]] read-only, runs j=0..seg_rows-1,
// writes qkv_out and saves per-row 3-tap post-state into conv_snap_all[row * 3 * total_ch].
sycl::event gdp_conv1d_silu_verify(sycl::queue &q, int n_segs, int seg_rows, int total_ch, int in_stride,
                                   const int32_t *seg_slots, const float *qkv_in, const bf16 *conv_w,
                                   const bf16 *conv_state_all, bf16 *conv_snap_all, bf16 *qkv_out);

// Columns of the decay + beta projection's output: whole 16-column GEMM tiles (12 heads: 48; 6 heads: 24 -> 32).
constexpr int decay_beta_cols(int heads, int n_hh) { return (heads * (1 + n_hh) + 15) / 16 * 16; }

// Householder-3 Gated DeltaProduct recurrence:
// qkv_silu: [rows, q_ch + k_ch + v_ch] bf16 where
//   q_ch = local_heads * 128, k_ch = local_heads * 3 * 128, v_ch = local_heads * 3 * 64.
// decay_beta: [rows, decay_beta_cols] fp32 (decay[0..local_heads), beta[local_heads..local_heads * 4), the rest unused).
// a_log, dt_bias: [local_heads] fp32.
// ssm_state_slot: [local_heads, 64, 128] fp32 (updated in place).
// out: [rows, local_heads * 64] bf16.
sycl::event gdp_recurrence_prefill(sycl::queue &q, int rows, int local_heads, int k_dim, int v_dim, int n_hh,
                                   const bf16 *qkv_silu, const float *decay_beta,
                                   const float *a_log, const float *dt_bias,
                                   float *ssm_state_slot, bf16 *out, float *coef = nullptr);

sycl::event gdp_recurrence_decode(sycl::queue &q, int batch, int local_heads, int k_dim, int v_dim, int n_hh,
                                  const int32_t *slot_ids, const bf16 *qkv_silu, const float *decay_beta,
                                  const float *a_log, const float *dt_bias,
                                  float *ssm_state_all, bf16 *out);

// Speculative verify recurrence: reads ssm_state_all[seg_slots[s]] read-only, runs j=0..seg_rows-1,
// writes out and saves per-row post-state into ssm_snap_all[row * state_elems].
sycl::event gdp_recurrence_verify(sycl::queue &q, int n_segs, int seg_rows, int local_heads, int k_dim, int v_dim, int n_hh,
                                  const int32_t *seg_slots, const bf16 *qkv_silu, const float *decay_beta,
                                  const float *a_log, const float *dt_bias,
                                  const float *ssm_state_all, float *ssm_snap_all, bf16 *out);

// Commit accepted GDP states across all n_linear layers in 2 launches:
// copies snap[s * seg_rows + seg_keep[s] - 1] -> state[seg_slots[s]].
sycl::event gdp_commit_all(sycl::queue &q, int n_linear, int n_segs, int seg_rows, int total_ch, size_t state_elems,
                           const int32_t *seg_slots, const int32_t *seg_keep,
                           const bf16 *const *conv_snap_ptrs, bf16 *const *conv_state_ptrs,
                           const float *const *ssm_snap_ptrs, float *const *ssm_state_ptrs);

// Gated RMSNorm (norm_before_gate = false, group_size = 64):
//   z = float(o) * silu(float(gate))
//   out = bf16( rmsnorm_group(z, 64, eps) * weight )
sycl::event gdp_rms_norm_gated(sycl::queue &q, int rows, int local_heads, int v_dim,
                               const bf16 *o, const float *gate_f32, int gate_stride,
                               const bf16 *weight, float eps, bf16 *out);

// ---- DSA Sparse MQA Attention (NoPE, 1 KV head, head_dim=256) ----------------------------------------

// Write K, V ([rows, head_dim] fp32 at row stride kv_stride) into slot's BF16 or INT8 KV cache.
sycl::event dsa_kv_write_prefill(sycl::queue &q, int rows, int head_dim, int64_t pos0,
                                 const float *k_f32, const float *v_f32, int kv_stride,
                                 bf16 *k_cache_slot, bf16 *v_cache_slot);

sycl::event dsa_kv_write_decode(sycl::queue &q, int batch, int head_dim, int64_t cap,
                                const int32_t *slot_ids, const int64_t *positions,
                                const float *k_f32, const float *v_f32, int kv_stride,
                                bf16 *k_cache_all, bf16 *v_cache_all);

sycl::event dsa_kv_write_i8_prefill(sycl::queue &q, int rows, int head_dim, int64_t pos0,
                                    const float *k_f32, const float *v_f32, int kv_stride,
                                    int8_t *k_cache_slot, float *k_scale_slot,
                                    int8_t *v_cache_slot, float *v_scale_slot);

sycl::event dsa_kv_write_i8_decode(sycl::queue &q, int batch, int head_dim, int64_t cap,
                                   const int32_t *slot_ids, const int64_t *positions,
                                   const float *k_f32, const float *v_f32, int kv_stride,
                                   int8_t *k_cache_all, float *k_scale_all,
                                   int8_t *v_cache_all, float *v_scale_all);

// Write indexer K ([rows, 128] bf16 after LayerNorm) into slot's BF16 or INT8 indexer K cache.
sycl::event dsa_idx_k_write_prefill(sycl::queue &q, int rows, int idx_dim, int64_t pos0,
                                    const bf16 *k_idx, bf16 *idx_k_cache_slot);

sycl::event dsa_idx_k_write_decode(sycl::queue &q, int batch, int idx_dim, int64_t cap,
                                   const int32_t *slot_ids, const int64_t *positions,
                                   const bf16 *k_idx, bf16 *idx_k_cache_all);

sycl::event dsa_idx_k_write_i8_prefill(sycl::queue &q, int rows, int idx_dim, int64_t pos0,
                                       const bf16 *k_idx, int8_t *idx_k_cache_slot, float *idx_k_scale_slot);

sycl::event dsa_idx_k_write_i8_decode(sycl::queue &q, int batch, int idx_dim, int64_t cap,
                                      const int32_t *slot_ids, const int64_t *positions,
                                      const bf16 *k_idx, int8_t *idx_k_cache_all, float *idx_k_scale_all);

// One scratch record per concurrent indexer query. The tiled path uses up to
// 256 workgroups per query and no dynamic allocation during graph capture.
struct SelectionRow {
  float lo, hi;
  int bins[17];
  float minv[256], maxv[256];
  int above[256], ties[256];
};

// Compute DSA indexer scores + select top-k positions for rows with seq_len > topk.
// q_idx: [rows, 4, 128] fp32; w_idx: [rows, 16] fp32 (only first 4 used); idx_k_cache: [cap, 128] bf16 or int8+scale.
// Optional selection_work must have at least rows (or batch) entries. Null selects the single-group path.
// Writes topk_pos [rows, topk] int32 (-1 padded if unused).
sycl::event dsa_indexer_topk(sycl::queue &q, int rows, int idx_heads, int idx_dim, int topk,
                             int64_t pos0, const float *q_idx, const float *w_idx, int w_stride,
                             const bf16 *idx_k_cache_slot, float *scores_scratch, int32_t *topk_pos, SelectionRow *selection_work = nullptr);

sycl::event dsa_indexer_topk_i8(sycl::queue &q, int rows, int idx_heads, int idx_dim, int topk,
                                int64_t pos0, const float *q_idx, const float *w_idx, int w_stride,
                                const int8_t *idx_k_cache_slot, const float *idx_k_scale_slot,
                                float *scores_scratch, int32_t *topk_pos, SelectionRow *selection_work = nullptr,
                                int64_t key_rows = 0, bf16 *query_pack = nullptr);

// Device-driven decode indexer (reads slot_ids & positions on device for SYCL command_graph replay!).
sycl::event dsa_indexer_topk_decode(sycl::queue &q, int batch, int idx_heads, int idx_dim, int topk,
                                    int64_t cap, int64_t grid_len,
                                    const int32_t *slot_ids, const int64_t *positions,
                                    const float *q_idx, const float *w_idx, int w_stride,
                                    const bf16 *idx_k_cache_all, float *scores_scratch, int32_t *topk_pos, SelectionRow *selection_work = nullptr);

sycl::event dsa_indexer_topk_i8_decode(sycl::queue &q, int batch, int idx_heads, int idx_dim, int topk,
                                       int64_t cap, int64_t grid_len,
                                       const int32_t *slot_ids, const int64_t *positions,
                                       const float *q_idx, const float *w_idx, int w_stride,
                                       const int8_t *idx_k_cache_all, const float *idx_k_scale_all,
                                       float *scores_scratch, int32_t *topk_pos, SelectionRow *selection_work = nullptr);

// Causal MQA attention (NoPE, scale = 1/sqrt(head_dim)):
// If topk_pos == nullptr (seq_len <= topk), attends densely over [0, pos_r].
// Otherwise attends over topk_pos[r, 0..topk).
// q_f32: [rows, local_q_heads, head_dim] fp32; out: [rows, local_q_heads * head_dim] bf16.
sycl::event dsa_mqa_prefill(sycl::queue &q, int rows, int local_q_heads, int head_dim, int64_t pos0,
                            const float *q_f32, int q_stride, const bf16 *k_cache_slot, const bf16 *v_cache_slot,
                            const int32_t *topk_pos, int topk, bf16 *out);

sycl::event dsa_mqa_decode(sycl::queue &q, int batch, int local_q_heads, int head_dim, int64_t cap,
                           const int32_t *slot_ids, const int64_t *positions,
                           const float *q_f32, int q_stride, const bf16 *k_cache_all, const bf16 *v_cache_all,
                           const int32_t *topk_pos, int topk, bf16 *out);

sycl::event dsa_mqa_i8_prefill(sycl::queue &q, int rows, int local_q_heads, int head_dim, int64_t pos0,
                               const float *q_f32, int q_stride,
                               const int8_t *k_cache_slot, const float *k_scale_slot,
                               const int8_t *v_cache_slot, const float *v_scale_slot,
                               const int32_t *topk_pos, int topk, bf16 *out,
                               const AttnRowsScratch *scratch = nullptr);

// Staged INT8 decode uses one aligned row per selected key, shared by the card's heads (at most eight).
struct alignas(64) MqaRow {
  float dot[8], key_scale, value_scale;
  alignas(64) int8_t value[256];
};
constexpr int kMqaBatch = 4;

// Optional workspace has batch * topk rows. The queue must be in order.
sycl::event dsa_mqa_i8_decode(sycl::queue &q, int batch, int local_q_heads, int head_dim, int64_t cap,
                              const int32_t *slot_ids, const int64_t *positions,
                              const float *q_f32, int q_stride,
                              const int8_t *k_cache_all, const float *k_scale_all,
                              const int8_t *v_cache_all, const float *v_scale_all,
                              const int32_t *topk_pos, int topk, bf16 *out, MqaRow *work = nullptr);

// ---- Latent Shortcut MoE (MXFP4 E2M1 + UE8M0 group-32) -----------------------------------------------

// Sigmoid routing with score-space bias (+ optional fused f32->bf16 cast of z_in[rows, latent]):
//   scores[e] = sigmoid(logits[r, e])
//   keys[e]   = scores[e] + bias[e]
//   pick topk ids by keys, w[k] = scores[id[k]] / sum(scores[id]) * routed_scale
sycl::event moe_route_sigmoid(sycl::queue &q, int rows, int num_experts, int topk, float routed_scale,
                              const float *logits, const float *bias,
                              int32_t *topk_ids, float *topk_weights,
                              const float *z_f32 = nullptr, bf16 *z_bf16 = nullptr, int latent = 0);

// Scratch buffers for grouped-expert prefill (allocated once per card).
struct MoeTileScratch {
  int32_t *num_tiles = nullptr;  // [2]: tiles, blocks
  int32_t *tile_exp = nullptr;   // [max_tiles]
  int32_t *tile_cnt = nullptr;   // [max_tiles]
  int32_t *tile_r = nullptr;     // [max_tiles * 8]
  int32_t *tile_k = nullptr;     // [max_tiles * 8]
  int32_t *blocks = nullptr;     // [max_blocks * 4]: expert, first tile, tiles
  bf16 *z_pack = nullptr;        // [max_tiles * 8 * latent]
  bf16 *h_pack = nullptr;        // [max_tiles * 8 * inter_local]
  float *z_exp = nullptr;        // [max_rows * topk * latent]
};

// Group (r, k) assignments by expert into <= 8-token tiles for weight-reusing prefill.
sycl::event moe_build_tiles(sycl::queue &q, int rows, int topk, int num_experts,
                            const int32_t *topk_ids, const MoeTileScratch &ts);

// MXFP4 W1 + Clamped ReLU^2 (per-expert pointer tables support hot VRAM + cold host-pinned offload):
sycl::event moe_mxfp4_w1_act(sycl::queue &q, int rows, int topk, int inter_local, int latent, float clamp_scale,
                             const bf16 *z_in, const int32_t *topk_ids,
                             const uint8_t *const *w1_data_ptrs, const uint8_t *const *w1_scale_ptrs,
                             bf16 *h_out);

// MXFP4 W2 weighted accumulate (per-expert pointer tables support hot VRAM + cold host-pinned offload):
sycl::event moe_mxfp4_w2_accum(sycl::queue &q, int rows, int topk, int inter_local, int latent,
                               const bf16 *h_in, const int32_t *topk_ids, const float *topk_weights,
                               const uint8_t *const *w2_data_ptrs, const uint8_t *const *w2_scale_ptrs,
                               float *z_part);

}  // namespace xenithium::arch::nemochonk
