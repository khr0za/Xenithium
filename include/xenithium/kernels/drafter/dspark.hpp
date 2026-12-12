// Xenithium · the DSpark drafter's own kernels for Inkling 2 Mini (the pack's `dspark.*` tensors).
//
// The math follows /srv/data/b70-inkling-design/blueprint.md, "DSpark block and target verification", and the private
// Basalt reference (basalt-sm86-inkling b1d6885: src/models/inkling2/dspark.cpp, kernels/dspark.cu):
//   mix       f_j = gamma_j * RMS(sum_i coeff[j][i] tap_i), coeff = softmax(fuse_weight[j]) made in FP64, eps 1e-6.
//   context   k = rope(k_ctx_norm * RMS_head(Wk_ctx f_j), p), v = Wv_ctx f_j for draft layer j = 0..2 (FP16 cells).
//   block     8 rows at p..p+7, bidirectional over the block, layers 0 and 2 see [max(0, p - 1024), p), layer 1 sees [0, p).
//   markov    r = b + W_h h + W_f f + W_sp [state ; w1[prev]], g = sigmoid(r[0:256]), state = g state + (1 - g) tanh(r[256:512]),
//             latent = tanh(r[512:768]).
//   head      logit[v] = 30 tanh((H[v].h + F[v].latent + b_F[v]) / 30), F = H x out.weight (Q8_0), b_F = H x out.bias (FP32).
//             The pick is the lowest ID with the maximum, its confidence the exact softmax probability.
// Every kernel has a CPU reference (the `_ref` functions) that builds without SYCL, for tests/test_dspark_host.cpp.
// The SYCL / ESIMD launchers exist only when the compiler is a SYCL compiler (SYCL_LANGUAGE_VERSION).
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#if defined(SYCL_LANGUAGE_VERSION)
#include <sycl/sycl.hpp>
#endif

namespace xenithium::kernels::dspark {

constexpr int kWidth = 2304;        // target and drafter hidden width E
constexpr int kHeads = 24;          // drafter query heads
constexpr int kKvHeads = 8;         // drafter key/value heads (GQA 3:1)
constexpr int kHeadDim = 128;
constexpr int kQ = kHeads * kHeadDim;      // 3072
constexpr int kKV = kKvHeads * kHeadDim;   // 1024
constexpr int kFfn = 9216;
constexpr int kLayers = 3;
constexpr int kBlock = 8;           // block rows: the anchor and seven mask rows
constexpr int kMaxDrafts = kBlock - 1;
constexpr int kTaps = 4;            // target visits 5, 23, 41 inputs and the final normalized hidden (visit 48)
constexpr int kMixes = 4;           // three draft layers and the Markov head
constexpr int kRank = 256;
constexpr int kRnn = 3 * kRank;                    // 768
constexpr int kRnnIn = 2 * kRank + 2 * kWidth;     // 5120: [state ; w1] | h | f
constexpr int kWindow = 1024;
constexpr int kLocalCells = kWindow + 64;          // 1088
constexpr int kMarkovRing = 16;
constexpr int kQ8Block = 34;                       // ggml block_q8_0: an FP16 scale, then 32 int8 codes
constexpr float kEps = 1e-6f;
constexpr double kRopeTheta = 1000000.0;
constexpr float kSoftcap = 30.f;
constexpr int kTapVisits[3] = {5, 23, 41};
constexpr int kFinalVisit = 48;

enum class DType : uint8_t { F32, BF16, F16, Q8_0 };

/// A row-major matrix [rows][cols] (or a vector with rows = 1). `data` is a host pointer for the CPU reference and a device
/// (USM) pointer for the SYCL launchers. Q8_0 rows hold cols / 32 blocks.
struct DsparkTensorView {
  const void *data = nullptr;
  DType type = DType::F32;
  int64_t rows = 0;
  int64_t cols = 0;
  size_t row_bytes() const;
  bool empty() const { return data == nullptr; }
};

/// The 2-bit screen copy of a matrix (Basalt head_proxy.cuh's levels and scale fit, its own layout): rows in
/// tile-transposed order (copy row r is token (r % 32) * tiles + r / 32), group-major so adjacent rows are adjacent in
/// memory. Each 32-wide group has one FP16 scale and 8 bytes of 2-bit codes (weight l at bits 2 (l % 4) of byte l / 4).
/// A weight is scale * (code - 1.5).
struct DsparkScreen {
  std::vector<uint8_t> codes;    // [cols / 32][tiles * 32][8]
  std::vector<uint16_t> scales;  // [cols / 32][tiles * 32], FP16 bits
  int64_t n_rows = 0;
  int64_t tiles = 0;
  int cols = 0;
};

// ---- numeric helpers shared by the reference and the arch layer -------------------------------------------------------
float bf16_to_f32(uint16_t u);
uint16_t f32_to_bf16(float f);   // round to nearest even
float f16_to_f32(uint16_t u);
uint16_t f32_to_f16(float f);
/// Element (r, c) of a view, any type.
float view_at(const DsparkTensorView &m, int64_t r, int64_t c);
/// out[r] = m[r] . x for every row (FP32 accumulation, any weight type).
void matvec_ref(const DsparkTensorView &m, const float *x, float *out);
/// One row of a view dot x.
float row_dot_ref(const DsparkTensorView &m, int64_t r, const float *x);
/// ggml quantize_row_q8_0_ref: n values (n % 32 == 0) into n / 32 blocks.
void quantize_q8_0(const float *x, int64_t n, uint8_t *out);

// ---- the kernels' CPU reference -------------------------------------------------------------------------------------------
/// coeff[j][i] = softmax_i(fuse[j][0..3]) computed in FP64, stored FP32.
void fuse_coeffs(const float fuse[kMixes * kTaps], float coeff[kMixes * kTaps]);
/// f = gamma * RMS(sum_i coeff_row[i] taps[i]) over kWidth values. taps[i] points at a kWidth row.
void mix_ref(const float *const taps[kTaps], const float coeff_row[kTaps], const float *gamma, float *out);
/// In place: x[h] = w * RMS(x[h]) for each of `heads` heads of kHeadDim values.
void head_rms_ref(float *x, int heads, const float *w);
/// In place NeoX rotary on `heads` heads of kHeadDim at position `pos` (pairs i and i + 64, theta 1e6).
void rope_neox_ref(float *x, int heads, int64_t pos);
/// The first key position a block row at `pos` sees in layer `layer` (0 and 2 local, 1 global).
int64_t context_begin(int layer, int64_t pos);
/// The 8-row bidirectional block attention of one layer. q [kBlock][kQ] (normed and rotated), the cache holds FP16
/// [cells][kKV] keys and values with position t at cell t % cap (block keys already at cells pos..pos+7).
/// out [kBlock][kQ]. Every row sees [context_begin(layer, pos), pos) and all eight block positions.
void block_attn_ref(const float *q, const uint16_t *k_cache, const uint16_t *v_cache, int64_t cap, int layer, int64_t pos,
                    float *out);
/// One Markov GRU step. ctx = b + W_h h + W_f f (precomputed per draft), w_sp [kRnn][2 kRank], w1_row the prev token's
/// row (kRank). state in place, latent out.
void markov_step_ref(const float *ctx, const DsparkTensorView &w_sp, const float *w1_row, float *state, float *latent);

/// The folded draft head: F = H x out.weight (Q8_0 [n_vocab][kRank]) and b_F = H x out.bias (FP32 [n_vocab]).
/// H is [n_vocab][width] (any type), out_w [width][kRank], out_b [width].
void fold_ref(const DsparkTensorView &head, const DsparkTensorView &out_w, const float *out_b, std::vector<uint8_t> &fold_q8,
              std::vector<float> &fold_b);

struct DsparkHeadArgs {
  DsparkTensorView head;   // H [n_vocab][kWidth]
  DsparkTensorView fold;   // F [n_vocab][kRank], Q8_0
  const float *fold_b = nullptr;
  int64_t n_vocab = 0;
  float cap = kSoftcap;
  const DsparkScreen *head_sc = nullptr;   // the screen copies (screen mode only)
  const DsparkScreen *fold_sc = nullptr;
  int screen_keep = 4;         // best rows kept per tile of 32 (Basalt px::kPer)
  int screen_max = 64;         // most candidates rescored (px::kMaxCand)
  float screen_margin = 5.f;   // rescore rows within this of the best approximate score (px::kDelta)
};

struct DsparkPick {
  int32_t id = 0;
  float conf = 0.f;
  int rescored = 0;   // screen mode: candidates scored exactly
};

/// One exact logit: cap tanh((H[v].h + F[v].latent + b_F[v]) / cap).
float head_logit_ref(const DsparkHeadArgs &a, int64_t v, const float *h, const float *latent);
/// Exhaustive head: every row's logit, the lowest-ID argmax and its exact softmax probability. `logits` may be null.
DsparkPick head_exact_ref(const DsparkHeadArgs &a, const float *h, const float *latent, float *logits);
/// Screen head (Basalt px::collect and px::pick): 2-bit approximate scores of every row, the best `screen_keep` of each
/// tile, those within `screen_margin` of the best (over `screen_max`: the best `screen_max` by approximate score) rescored
/// exactly, the lowest-ID exact maximum picked. The confidence is 1 / max(1, the approximate softmax sum relative to the
/// pick with the rescored rows made exact).
DsparkPick head_screen_ref(const DsparkHeadArgs &a, const float *h, const float *latent);
/// The screen copy of a Q8_0 (or any type) matrix.
DsparkScreen screen_pack(const DsparkTensorView &m);

#if defined(SYCL_LANGUAGE_VERSION)
// ---- the B70 launchers (USM device pointers, FP32 activations unless named) ------------------------------------------------
constexpr int kScreenKeep = 4;
constexpr int kScreenMaxCand = 64;
constexpr float kScreenDelta = 5.f;
using float2_t = sycl::float2;

/// The draft head on the device. head: the target's H [n_vocab][kWidth], BF16 or Q8_0. fold: F Q8_0 [n_vocab][kRank].
/// The screen copies are group-major (DsparkScreen's layout) over tiles * 32 copy rows.
struct DsHeadDev {
  const void *head = nullptr;
  DType head_type = DType::Q8_0;
  const uint8_t *fold = nullptr;
  const float *fold_b = nullptr;
  int64_t n_vocab = 0;
  int64_t tiles = 0;
  float cap = kSoftcap;
  const uint8_t *head_codes = nullptr, *fold_codes = nullptr;
  const uint16_t *head_scales = nullptr, *fold_scales = nullptr;
};

/// Row r, mix j (grid rows x 4, ESIMD): j < 3 into out[j][r], j == 3 into the Markov ring at pos[r] % ring.
sycl::event mix(sycl::queue &q, const float *tap, int64_t tap_stride, int rows, const float *coeff /*[4][4]*/,
                const float *const *gamma /*device array of 4*/, float *out, int64_t out_stride, const int32_t *pos, float *ring,
                int ring_cap);
/// A matrix [n_out][k] packed for gemm8 (n_out and k multiples of 32): tiles of 32 output rows, k-major inside a tile, so
/// one k step of a tile is 32 adjacent values (one per SIMD lane). BF16: w[(t * k + c) * 32 + j]. Q8_0: int8 codes at
/// w[(t * k + c) * 32 + j] and FP16 scales at scales[(t * (k / 32) + c / 32) * 32 + j], ggml's block_q8_0 values
/// (d = amax / 127, code = round(x / d)) of row 32 t + j, columns c..c+31.
struct DsMat8 {
  DType type = DType::BF16;   // BF16 or Q8_0
  const void *w = nullptr;
  const sycl::half *scales = nullptr;
  int n_out = 0, k = 0;
};
/// Bytes of a packed matrix's weights (BF16 values or int8 codes) and of its FP16 scales (Q8_0 only).
inline size_t mat8_weight_bytes(DType t, int n_out, int k) { return static_cast<size_t>(n_out) * k * (t == DType::Q8_0 ? 1 : 2); }
inline size_t mat8_scale_count(DType t, int n_out, int k) { return t == DType::Q8_0 ? static_cast<size_t>(n_out) * (k / 32) : 0; }
/// Once at load: pack BF16 rows (row stride ld, a column slice when ld > k) into DsMat8's layout, quantized when Q8_0.
sycl::event pack_mat8(sycl::queue &q, const uint16_t *src, int64_t ld, const DsMat8 &dst);
/// out[r][n] (+)= W[n] . x[r] for rows <= 8 (ESIMD): a work-group of 16 threads per tile of 32 output rows, each thread a
/// k slice with the 32 rows on its SIMD lanes, every weight read once for all rows, the slices summed through SLM.
sycl::event gemm8(sycl::queue &q, const DsMat8 &m, const float *x, int64_t x_stride, int rows, float *out, int64_t out_stride,
                  bool accumulate);
/// out[r] = w * RMS(x[r]) over kWidth, eps 1e-6.
sycl::event rms_rows(sycl::queue &q, const float *x, const float *w, float *out, int rows);
/// gate = SiLU(gate) * up.
sycl::event swiglu(sycl::queue &q, float *gate, const float *up, int64_t n);
/// Block rows: row 0 = embd_norm * RMS(bf16 embd[anchor]), rows 1..7 = mask.
sycl::event block_inputs(sycl::queue &q, const uint16_t *embd, int32_t anchor, const float *embd_norm, const float *mask, float *x);
/// pos[i] = pos0 + i.
sycl::event iota_pos(sycl::queue &q, int32_t *pos, int64_t pos0, int rows);
/// Per-head learned RMS, NeoX RoPE (theta 1e6) and FP16 store of K and V for `rows` rows at pos[r] into cell pos % cap.
/// q may be null (context K/V). With q: q heads normed and rotated in place.
sycl::event qk_prepare(sycl::queue &q, float *qv, const float *q_norm, float *k, const float *k_norm, const float *v,
                       const int32_t *pos, int rows, sycl::half *k_cache, sycl::half *v_cache, int64_t cap);
/// Scratch floats block_attn needs for a layer whose rows see up to `max_keys` keys.
size_t block_attn_scratch_floats(int64_t max_keys);
/// The block attention of one layer for the 8 rows at `pos` (out [8][kQ]): a work-group per (KV head, 256-key split)
/// shares each key across its 3 query heads and 8 rows, then a log-sum-exp merge.
sycl::event block_attn(sycl::queue &q, const float *qv, const sycl::half *k_cache, const sycl::half *v_cache, int64_t cap, int layer,
                       int64_t pos, float *scratch, float *out);
/// One Markov step (ESIMD): r = ctx_h + ctx_f + bias + W_sp [state ; w1_row], W_sp BF16 rows of stride ld (the RNN matrix's
/// first 512 columns), w1_row BF16 [kRank]; state_in -> state_out, latent.
sycl::event markov_step(sycl::queue &q, const float *ctx_h, const float *ctx_f, const float *bias, const uint16_t *w_sp, int64_t ld,
                        const uint16_t *w1_row, const float *state_in, float *state_out, float *latent);
/// Exhaustive head logits into logits[n_vocab], a sub-group per row.
sycl::event head_exact(sycl::queue &q, const DsHeadDev &hd, const float *h, const float *latent, float *logits);
/// The pick over logits[n_vocab] in one work-group: lowest-ID argmax, its exact probability, and the pick's w1 row copied
/// for the next step. Every work-item reads the pick from the group reduction, never from *prev (Basalt ee91017).
sycl::event head_pick(sycl::queue &q, const float *logits, int64_t n_vocab, int32_t *prev, int32_t *ids, float *conf, int i,
                      const uint16_t *w1, uint16_t *w1_row);
/// Int32 words per 32-value group of a screen activation record.
constexpr int kXRec = 16;
/// The screen's activations as Basalt's X81 (q8_1, the CPU reference's rule): for row i < rows of n values (stride
/// x_stride) and group g, rec[(i * n / 32 + g) * kXRec]: 8 words of int8 codes in the 2-bit codes' order (word 4 d + s
/// holds the codes of values 16 d + s, + 4, + 8, + 12), then the FP16-rounded scale d and the scaled sum as float bits.
sycl::event screen_quant(sycl::queue &q, const float *x, int64_t x_stride, int rows, int n, int32_t *rec);
/// The screen's head term for `rows` draft rows in one pass over the head copy (ESIMD, dp4a, 32 copy rows a thread):
/// base[i][r] = H~[r] . h[i], from h's records (screen_quant).
sycl::event head_screen_base(sycl::queue &q, const DsHeadDev &hd, const int32_t *h_rec, int rows, float *base);
/// One draft's screen: approx[r] = cap tanh((base_i[r] + F~[r] . latent + b_F[tok]) / cap) from the latent's record; per
/// tile of 32 (a sub-group) its best kScreenKeep rows into cand[tile][k] = (score, copy row bits) and (max, sum exp) into
/// part[tile].
sycl::event head_screen_step(sycl::queue &q, const DsHeadDev &hd, const float *base_i, const int32_t *latent_rec, float *approx,
                             float2_t *cand, float2_t *part);
/// Basalt px::collect + pick in one work-group: candidates within kScreenDelta of the best (over kScreenMaxCand: the best
/// kScreenMaxCand by approximate score, radix-selected), rescored exactly, the lowest-ID exact best is the pick, its
/// probability 1 / max(1, sum). All items copy the pick's w1 row from the group's reduction (Basalt ee91017).
sycl::event head_rescore_pick(sycl::queue &q, const DsHeadDev &hd, const float2_t *cand, const float2_t *part, const float *h,
                              const float *latent, int32_t *prev, int32_t *ids, float *conf, int i, const uint16_t *w1, uint16_t *w1_row);
/// Once at load: F = H x out_w (BF16 [kWidth][kRank]) as Q8_0 and b_F = H x out_b, a work-group per vocabulary row.
sycl::event fold(sycl::queue &q, const void *head, DType head_type, int64_t n_vocab, const uint16_t *out_w, const float *out_b,
                 uint8_t *fold_q8, float *fold_b);
/// Once at load: the 2-bit screen copy of a BF16 or Q8_0 matrix (DsparkScreen's layout and Basalt's scale fit).
sycl::event screen_pack(sycl::queue &q, const void *m, DType type, int64_t n_rows, int cols, uint8_t *codes, uint16_t *scales);
#endif

}  // namespace xenithium::kernels::dspark
