// Xenithium · Inkling 2 Mini (inkling2_loop): the host reference of the whole text decoder.
//
// The ground truth of the device kernels: the native expert blocks (NVFP4: E2M1 codes, one unsigned E4M3 scale per 16,
// one FP32 scale per matrix; Q8_0: one FP16 scale per 32), the Q8_0 projections and head, the block-residual mixes, the
// loop controllers, the short convolutions, the clips, relative-position attention with a sink, the router, the SiTU
// experts and the logit softcap, and RefModel, the 48-visit walk over them with its per-visit state.
//
// Precision: every activation is FP32. The cached keys and values are FP16, as in the release engine. Dot products use
// 16 FP32 partial sums in a fixed order (i2_dot). The small reductions (sums of squares, mix scores) accumulate in
// double.
// NOT reproduced: Basalt's sm_86 decode rounds the inputs of the dense and expert products and the SiTU output to q8_1
// blocks (int8 with one FP16 scale per 32). This reference keeps them FP32, so its logits differ from Basalt's within
// that rounding. The router reads the unrounded normed row in both.
//
// A row's result does not depend on the rows beside it: RefModel runs a call's rows one after the other.
// Parts derived from Basalt (https://github.com/jesdga95/basalt), MIT License, Copyright (c) 2026 Jesús Gulfo.
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

namespace xenithium::kernels {

inline constexpr int kI2TypeQ8_0 = 8;    // GGUF type id of a Q8_0 expert matrix (experts.layout)
inline constexpr int kI2TypeNvfp4 = 40;  // the pack's type id of an NVFP4 expert matrix
inline constexpr int kI2Conv = 4;        // short-convolution taps
inline constexpr int kI2ConvRing = 16;   // positions a convolution history keeps: a window of 8 rows + the 3 before it
inline constexpr int kI2MaxMix = 6;      // states one mix reads: the finished blocks and the partial
inline constexpr int kI2Streams = 4;     // loop controller streams: q, k, v, ffn

// ---- number formats --------------------------------------------------------------------------------------------------
float i2_e2m1(uint8_t code);     // 4-bit code: magnitudes [0, .5, 1, 1.5, 2, 3, 4, 6] by bits 0-2, sign = bit 3
float i2_ue4m3(uint8_t byte);    // FP8 E4M3 (1.4.3, bias 7; exponent 0 = subnormal); the scales are unsigned
float i2_fp16(uint16_t h);       // IEEE half -> float
uint16_t i2_to_fp16(float f);    // float -> IEEE half, round to nearest even
inline float i2_bf16(uint16_t b) {
  union { uint32_t u; float f; } v = {static_cast<uint32_t>(b) << 16};
  return v.f;
}

// ---- native weight rows ----------------------------------------------------------------------------------------------
// NVFP4 row of `cols` (multiple of 64): cols / 64 blocks of 36 bytes = 4 scale bytes, then 32 code bytes. For
// subblock s = 0..3 and j = 0..7, code byte 4 + 8 s + j holds coordinate 16 s + j in the low nibble and 16 s + j + 8
// in the high nibble; scale byte s scales the 16 coordinates of subblock s.
inline size_t i2_nvfp4_row_bytes(int cols) { return static_cast<size_t>(cols) / 64 * 36; }
// Q8_0 row of `cols` (multiple of 32): cols / 32 blocks of 34 bytes = an FP16 scale, then 32 int8 (ggml block_q8_0).
inline size_t i2_q8_0_row_bytes(int cols) { return static_cast<size_t>(cols) / 32 * 34; }
// w[cols] = the row's values. NVFP4: without the matrix's outer scale.
void i2_nvfp4_decode_row(const uint8_t *row, int cols, float *w);
void i2_q8_0_decode_row(const uint8_t *row, int cols, float *w);
// ggml's reference Q8_0 quantiser (d = max|w| / 127 in FP32, FP16(d), codes roundf(w x (1 / d))): what the binder runs
// on output.weight's BF16 rows.
void i2_q8_0_quantize_row(const float *w, int cols, uint8_t *row);

// sum of a[i] x b[i] with 16 FP32 partial sums (lane = i mod 16), the lanes added pairwise in a fixed order
float i2_dot(const float *a, const float *b, int n);
// y[rows] = W x (FP32). NVFP4: y = outer x (decoded row . x), the outer scale applied once per product.
// Rows run on the reference's thread pool.
void i2_nvfp4_gemv(const uint8_t *w, int rows, int cols, float outer, const float *x, float *y);
void i2_q8_0_gemv(const uint8_t *w, int rows, int cols, const float *x, float *y);
// Threads of the reference's products (0 = the machine's hardware threads). Default 0.
void i2_set_threads(int threads);

// ---- primitives (one row) --------------------------------------------------------------------------------------------
// (gate_cap tanh(g / gate_cap)) x sigmoid(g) x (up_cap tanh(u / up_cap)); the sigmoid takes the original g
float i2_situ(float g, float u, float gate_cap = 4.f, float up_cap = 25.f);
// y = x / sqrt(mean(x^2) + eps)
void i2_rms(const float *x, int n, float eps, float *y);
// y = w x RMS(x)
void i2_norm(const float *x, const float *w, int n, float eps, float *y);
// Basalt's clip, in place: z x min(1, c / (sqrt(sum z^2) + 1e-6))
void i2_clip(float *z, int n, float c);
// out = sum_i softmax_i(query . RMS(states[i]) / sqrt(E)) RMS(states[i]), states oldest first, the current one last.
// query == nullptr: out = the last state as it is (layer 0).
void i2_mix(const float *const *states, int n_states, const float *query, int E, float eps, float *out);
// The loop controller: a = down [RMS(dest); RMS(msg)] (down [rank][2E]), g = tanh(gain a), f = tanh(forget a)
// (gain, forget [E][rank]), out = (1 - f) x dest + g x msg (the unnormed dest and msg). out may be dest.
void i2_controller(const float *dest, const float *msg, const float *down, const float *gain, const float *forget, int E, int rank,
                   float eps, float *out);
// The causal short convolution of one position: x[j] = the raw row at position p - j (x[0] the current row; nullptr =
// before position 0 = zero), taps [C][4] with tap 3 the current position, dyn (or nullptr) the row's per-head taps
// [C / head_dim][4] with tap 0 the current position:
//   y[c] = (x[0][c] + sum_j (taps[c][3 - j] + dyn[c / head_dim][j]) x[j][c]) / s,  s = sqrt(5) fixed, 3 with dyn.
void i2_shortconv(const float *const x[kI2Conv], const float *taps, const float *dyn, int C, int head_dim, float *y);
// s = sigmoid(router x) (router [experts][E], FP32); the k experts of the largest s + bias, descending, the lower id
// first on a tie; w[i] = scale x s[ids[i]] / (sum of the selected s + 1e-20). ids, w [k] in rank order.
void i2_route(const float *x, const float *router, const float *bias, int experts, int E, int k, float scale, int32_t *ids, float *w);
// x = cap tanh(x / cap), in place
void i2_softcap(float *x, int n, float cap);

// One expert blob: gate rows [F][E], up rows [F][E], down rows [E][F] (row-major, in this order), and when a matrix is
// NVFP4 a 16-byte FP32 tail [s_gate, s_up, s_down, 0].
struct I2ExpertLayout {
  int gu_type = 0, d_type = 0, E = 0, F = 0;
  size_t gu_row = 0, d_row = 0;                 // bytes of a gate / up row and of a down row
  size_t up_off = 0, down_off = 0, tail_off = 0;  // gate at 0; tail_off == bytes when there is no tail
  size_t bytes = 0;                             // 4,478,992 (40 / 40) and 8,460,288 (8 / 8) at E 2304, F 1152
};
I2ExpertLayout i2_expert_layout(int gu_type, int d_type, int E, int F);
// y[E] = down (SiTU(gate x, up x)); h [F] is scratch (the SiTU output).
void i2_expert(const uint8_t *blob, const I2ExpertLayout &l, const float *x, float gate_cap, float up_cap, float *h, float *y);

// Relative-position attention of one row. Query head h reads key/value head h / (Hq / Hkv).
struct I2AttnRow {
  const float *q = nullptr;          // [Hq][D], clipped and scaled
  const float *r = nullptr;          // [Hq][R], clipped and scaled
  const float *sink = nullptr;       // [Hq]
  const float *gate = nullptr;       // [Hq x D] gate logits (the output is multiplied by their sigmoid), or nullptr
  const float *rel_table = nullptr;  // [R][rel]: bias(d) = r . table[:, d] for 0 <= d < rel, 0 beyond
  const uint16_t *k_cache = nullptr; // FP16 [cap][Hkv][D], position t in cell t % cap
  const uint16_t *v_cache = nullptr;
  int64_t cap = 0;
  int64_t pos = 0;                   // the row's position p: keys t <= p
  int window = 0;                    // > 0: keys t >= p - window + 1 only
  int Hq = 24, Hkv = 8, D = 128, R = 16, rel = 1024;
};
// out[Hq x D]: per head, sum_t softmax_t(q . k_t / sqrt(D) + bias(p - t)) v_t with exp(sink) beside the keys in the
// softmax's denominator (a sink with value zero), then the gate.
void i2_attention_row(const I2AttnRow &a, float *out);

// ---- the model ---------------------------------------------------------------------------------------------------------
struct RefDims {
  int E = 2304, Hq = 24, Hkv = 8, D = 128, R = 16, F = 1152;
  int experts = 128, topk = 8, layers = 24, vocab = 200058;
  int rel = 1024;      // inkling2.attention.relative_extent
  int window = 1024;   // inkling2.attention.sliding_window
  int ring_margin = 8; // window cache cells beyond the window: speculative rows of one call
  int rank = 64;       // inkling2.loop.gate_rank
  int core_begin = 6, core_end = 18, passes = 3, block = 6;  // loop.start, loop.end, loop.count, attn_res.block_size
  float eps = 1e-6f;                // attention.layer_norm_rms_epsilon
  float qk_clip = 22.62741661f;     // attention.qk_clip
  float rel_clip = 8.f;             // attention.relative_clip
  float log_floor = 8192.f;         // attention.log_scale_floor
  float log_alpha = 0.1f;           // attention.log_scale_alpha: tau = 1 + alpha ln(max(1, (p + 1) / floor)), global layers
  float expert_scale = 8.f;         // expert_weights_scale
  float gate_cap = 4.f, up_cap = 25.f;  // expert_gate_softcap, expert_up_softcap
  float logit_cap = 30.f;           // final_logit_softcapping
};

// Views of one physical layer's weights, "blk.<L>." + the name below. Every F32 tensor is read as it is. Every BF16
// tensor is widened to FP32 once by the binder (the struct holds FP32). Every Q8_0 tensor is the pack's native bytes
// (i2_q8_0_row_bytes per row). Dims are [rows][columns] as the reference indexes them (the GGUF metadata lists the
// innermost dimension first, so GGUF dims = [columns, rows]).
struct RefLayerWeights {
  bool global = false;  // !inkling2.attention.sliding_window_pattern[L]: full attention (layers 5, 11, 17, 23)
  // attn_res_query.weight F32 [1][E] (window) or [3][E] (global: q, k, v). nullptr at layer 0 (it has no such tensor).
  const float *attn_query = nullptr;
  // window: all three = attn_norm.weight F32 [E]. global: attn_q_inp_norm.weight, attn_k_inp_norm.weight,
  // attn_v_inp_norm.weight F32 [E] each.
  const float *attn_norm[3] = {};
  const uint8_t *wq = nullptr;       // attn_q.weight Q8_0 [Hq x D = 3072][E]
  const uint8_t *wrel = nullptr;     // attn_rel.weight Q8_0 [Hq x R = 384][E]
  const uint8_t *wgate = nullptr;    // attn_gate.weight Q8_0 [3072][E]
  const uint8_t *wsink = nullptr;    // attn_sink.weight Q8_0 [Hq = 24][E]
  const uint8_t *wk = nullptr;       // attn_k.weight Q8_0 [Hkv x D = 1024][E]
  const uint8_t *wv = nullptr;       // attn_v.weight Q8_0 [1024][E]
  const uint8_t *wk_taps = nullptr;  // attn_k_conv_proj.weight Q8_0 [Hkv x 4 = 32][E]; global layers only, else nullptr
  const uint8_t *wv_taps = nullptr;  // attn_v_conv_proj.weight Q8_0 [32][E]; global layers only, else nullptr
  const uint8_t *wo = nullptr;       // attn_output.weight Q8_0 [E][Hq x D = 3072]
  const float *q_clip = nullptr;     // attn_q_clip.weight F32 [Hq][D]
  const float *rel_clip = nullptr;   // attn_rel_clip.weight F32 [Hq][R]
  const float *rel_table = nullptr;  // attn_rel_bias.weight F32 [R][rel]: 16 contiguous rows of 1024 (GGUF dims [1024, 16])
  const float *k_conv = nullptr;     // attn_k_conv.weight F32 [Hkv x D = 1024][4]
  const float *v_conv = nullptr;     // attn_v_conv.weight F32 [1024][4]
  const float *attn_post_conv = nullptr;  // attn_post_conv.weight F32 [E][4]
  const float *ffn_post_conv = nullptr;   // ffn_post_conv.weight F32 [E][4]
  const float *ffn_query = nullptr;  // ffn_res_query.weight F32 [E]
  const float *ffn_norm = nullptr;   // ffn_norm.weight F32 [E]
  const float *router = nullptr;     // ffn_gate_inp.weight F32 [experts][E]
  const float *router_bias = nullptr;  // exp_probs_b.bias F32 [experts]
  // core layers only (core_begin <= L < core_end), else nullptr:
  const float *msg_query = nullptr;  // loop_msg_query.weight F32 [4][E]: streams q, k, v, ffn
  // stream s in {q, k, v, ffn}: loop_<s>_ctrl_down.weight BF16 [rank][2E] (columns: RMS(dest) then RMS(msg)),
  // loop_<s>_ctrl_gain.weight BF16 [E][rank], loop_<s>_ctrl_forget.weight BF16 [E][rank]; widened to FP32
  const float *ctrl_down[kI2Streams] = {};
  const float *ctrl_gain[kI2Streams] = {};
  const float *ctrl_forget[kI2Streams] = {};
  // experts.layout row L: gate/up type, down type, bytes per expert; expert e at experts + e x blob_bytes =
  // section "experts" offset + the row's start + e x blob_bytes
  int gu_type = 0, d_type = 0;
  const uint8_t *experts = nullptr;
  size_t blob_bytes = 0;
};

struct RefWeights {
  const uint16_t *token_embd = nullptr;      // token_embd.weight BF16 [vocab][E], the pack's bytes (widened per gather)
  const float *token_embd_norm = nullptr;    // token_embd_norm.weight F32 [E]
  const float *output_norm = nullptr;        // output_norm.weight F32 [E]
  const float *output_query = nullptr;       // output_res_query.weight F32 [E]
  // output.weight BF16 [vocab][E] rounded to Q8_0 rows by the binder (i2_q8_0_quantize_row on each widened row), as
  // Basalt does at load
  const uint8_t *head = nullptr;
  std::vector<RefLayerWeights> layers;       // [layers]
};

// What a forward hands back besides the logits (bring-up diffs, the DSpark taps). forward sizes the vectors.
struct RefTaps {
  std::vector<float> visit_in[3];   // [T][E]: the inputs of visits 5, 23, 41 (arch/inkling2/walk.hpp kTapVisits)
  std::vector<float> final_norm;    // [T][E]: the final normed hidden state (the head's input)
  bool dump_visits = false;         // also fill the two below
  std::vector<float> visit_out;     // [T][visits][E]: every visit's output
  std::vector<int32_t> route_ids;   // [T][visits][topk]: the router's experts in rank order
};

// The text decoder. Holds the per-slot state: the FP16 key / value caches (a ring of window + ring_margin cells for a
// window layer, cells by absolute position for a global layer) and the raw FP32 convolution histories (kI2ConvRing
// positions for K, V, the attention output and the MoE sum). The weights' memory must outlive the model.
class RefModel {
 public:
  RefModel(const RefDims &dims, const RefWeights &weights);
  ~RefModel();
  const RefDims &dims() const;
  // Forgets every position.
  void reset();
  // Runs the T causal rows ids[0 .. T) at positions pos .. pos + T - 1. The state of positions >= pos is overwritten:
  // a caller rolls back by calling forward again at an earlier position (at most ring_margin rows back on a window
  // ring that has wrapped, and within the convolution histories' 16 positions). Positions < pos must hold the rows
  // that precede `pos`.
  // logits (or nullptr with n_out 0): [n_out][vocab], softcapped, for the last n_out rows.
  void forward(const int32_t *ids, int T, int64_t pos, float *logits, int n_out, RefTaps *taps = nullptr);

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace xenithium::kernels
