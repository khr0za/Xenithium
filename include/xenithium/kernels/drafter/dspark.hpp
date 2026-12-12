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

/// The 2-bit screen copy of a Q8_0 matrix: rows in tile-transposed order (copy row r is token (r % 32) * tiles + r / 32),
/// for each row and 32-wide group one FP16 scale and 8 bytes of 2-bit codes. A weight is scale * (code - 1.5).
struct DsparkScreen {
  std::vector<uint8_t> codes;    // [tiles * 32][cols / 32][8]
  std::vector<uint16_t> scales;  // [tiles * 32][cols / 32], FP16 bits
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
  int screen_keep = 5;     // best rows kept per tile of 32
  int screen_max = 64;     // most candidates rescored
  float screen_margin = 4.f;   // rescore rows within this many logits of the best approximate one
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
/// Screen head: 2-bit approximate scores of every row, the best `screen_keep` of each tile, candidates within the
/// approximate margin rescored exactly, the lowest-ID exact maximum picked. The confidence uses the approximate softmax
/// sum with the rescored rows made exact.
DsparkPick head_screen_ref(const DsparkHeadArgs &a, const float *h, const float *latent);
/// The screen copy of a Q8_0 (or any type) matrix.
DsparkScreen screen_pack(const DsparkTensorView &m);

#if defined(SYCL_LANGUAGE_VERSION)
// ---- the B70 launchers (USM device pointers, FP32 activations unless named) ------------------------------------------------
/// Row r, mix j (grid rows x 4, ESIMD): j < 3 into out[j][r], j == 3 into the Markov ring at pos[r] % ring.
sycl::event mix(sycl::queue &q, const float *tap, int64_t tap_stride, int rows, const float *coeff /*[4][4]*/,
                const float *const *gamma /*device array of 4*/, float *out, int64_t out_stride, const int32_t *pos, float *ring,
                int ring_cap);
/// Per-head learned RMS, NeoX RoPE (theta 1e6) and FP16 store of K and V for `rows` rows at pos[r] into cell pos % cap.
/// q may be null (context K/V). With q: q heads normed and rotated in place.
sycl::event qk_prepare(sycl::queue &q, float *qv, const float *q_norm, float *k, const float *k_norm, const float *v,
                       const int32_t *pos, int rows, sycl::half *k_cache, sycl::half *v_cache, int64_t cap);
/// The block attention of one layer for the 8 rows at `pos` (out [8][kQ]).
sycl::event block_attn(sycl::queue &q, const float *qv, const sycl::half *k_cache, const sycl::half *v_cache, int64_t cap, int layer,
                       int64_t pos, float *out);
/// One Markov step (ESIMD): ctx [kRnn], w_sp BF16 [kRnn][2 kRank], w1_row BF16 [kRank]; state_in -> state_out, latent.
sycl::event markov_step(sycl::queue &q, const float *ctx, const uint16_t *w_sp, const uint16_t *w1_row, const float *state_in,
                        float *state_out, float *latent);
/// Exhaustive head logits into logits[n_vocab] (H, F Q8_0, a work-group per 8 rows).
sycl::event head_exact(sycl::queue &q, const uint8_t *head_q8, const uint8_t *fold_q8, const float *fold_b, int64_t n_vocab, float cap,
                       const float *h, const float *latent, float *logits);
/// The pick over logits[n_vocab] in one work-group: lowest-ID argmax, its exact probability, and the pick's w1 row copied
/// for the next step. Every work-item reads the pick from the group broadcast, never from *prev (Basalt ee91017).
sycl::event head_pick(sycl::queue &q, const float *logits, int64_t n_vocab, int32_t *prev, int32_t *ids, float *conf, int i,
                      const uint16_t *w1, uint16_t *w1_row);
/// 2-bit screen scores of every copy row: approx[r] = cap tanh((H~[r].h + F~[r].latent + b_F[tok]) / cap).
sycl::event head_screen(sycl::queue &q, const uint8_t *head_codes, const uint16_t *head_scales, const uint8_t *fold_codes,
                        const uint16_t *fold_scales, const float *fold_b, int64_t n_vocab, int64_t tiles, float cap, const float *h,
                        const float *latent, float *approx);
/// Rescore the screen's candidates exactly and pick: per tile the best `keep` rows of approx, those within `margin` of the
/// best rescored (the margin halved until at most kScreenMaxCand remain), the lowest-ID exact best is the pick. The pick's w1 row is copied by all lanes
/// from the broadcast pick (Basalt ee91017).
constexpr int kScreenMaxCand = 64;
sycl::event head_rescore_pick(sycl::queue &q, const float *approx, int64_t n_vocab, int64_t tiles, int keep, float margin,
                              const uint8_t *head_q8, const uint8_t *fold_q8, const float *fold_b, float cap, const float *h,
                              const float *latent, int32_t *prev, int32_t *ids, float *conf, int i, const uint16_t *w1,
                              uint16_t *w1_row);
#endif

}  // namespace xenithium::kernels::dspark
