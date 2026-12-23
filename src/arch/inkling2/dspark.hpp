// Xenithium · Inkling 2 Mini's DSpark drafter: the weights' descriptors, the host reference of the whole draft (feature
// commit, 8-row block, Markov head, draft head), prefix acceptance and the adaptive draft depth.
//
// The steps in the comments below: 1 commits the features, 2-4 run the block and draft, 5 verifies. The kernels and
// their CPU reference are in xenithium/kernels/drafter/dspark.hpp. Nothing here reads the .basalt loader: the target engine
// fills a DsparkWeightsDesc with views of the pack's dspark.* tensors and the target's head and embedding.
#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <string>
#include <vector>

#include "xenithium/kernels/drafter/dspark.hpp"

namespace xenithium::arch::inkling2 {

namespace ds = xenithium::kernels::dspark;
using ds::DsparkTensorView;

struct DsparkLayerDesc {
  DsparkTensorView wq, wk, wv, wo;            // [3072][2304], [1024][2304] x2, [2304][3072]
  DsparkTensorView gate, up, down;            // [9216][2304] x2, [2304][9216]
  DsparkTensorView k_ctx, v_ctx;              // [1024][2304]: the context projections of this layer's mix
  const float *attn_norm = nullptr, *post_norm = nullptr, *dflare_norm = nullptr;   // [2304]
  const float *q_norm = nullptr, *k_norm = nullptr, *k_ctx_norm = nullptr;          // [128]
};

/// The pack's dspark.* tensors and what the drafter shares with the target. Host pointers for DsparkHostDrafter.
struct DsparkWeightsDesc {
  const float *fuse_weight = nullptr;          // [4][4] raw, softmaxed in FP64 at init
  std::array<DsparkLayerDesc, ds::kLayers> layer;
  const float *norm = nullptr;                 // final block norm [2304]
  const float *mask_embed = nullptr;           // [2304]
  const float *markov_dflare_norm = nullptr;   // [2304]
  DsparkTensorView rnn_w;                      // markov [768][5120]: [state ; w1] (512) | h (2304) | f (2304)
  const float *rnn_b = nullptr;                // [768]
  DsparkTensorView out_w;                      // markov.out.weight [2304][256]
  const float *out_b = nullptr;                // markov.out.bias [2304]
  DsparkTensorView w1;                         // [n_vocab][256]
  DsparkTensorView head;                       // target output head H [n_vocab][2304]
  DsparkTensorView token_embd;                 // target token_embd [n_vocab][2304]
  const float *token_embd_norm = nullptr;      // [2304]
};

enum class DsparkHeadMode : uint8_t { Exhaustive, Screen };
/// The block layers' 9 projection matrices: BF16 as the pack stores them (the exact reference), or Q8_0 quantized at
/// init() (ggml block_q8_0 of the BF16 values): ~263 MB read per draft instead of ~495 MB.
enum class DsparkBlockQuant : uint8_t { Bf16, Q8_0 };

struct DsparkConfig {
  int64_t context = 0;      // target positions; the global draft cache holds context + 8 cells
  int64_t n_vocab = 200058;
  DsparkHeadMode head_mode = DsparkHeadMode::Exhaustive;
  DsparkBlockQuant block_quant = DsparkBlockQuant::Q8_0;
  int screen_keep = 4;         // Basalt px::kPer
  int screen_max = 64;         // px::kMaxCand
  float screen_margin = 5.f;   // px::kDelta
};

struct DsparkDraftResult {
  std::array<int32_t, ds::kMaxDrafts> ids{};
  std::array<float, ds::kMaxDrafts> conf{};
  int n = 0;
  std::vector<float> h;   // block rows 1..7 after the final norm [7][2304] (for tests and dumps)
};

/// The whole draft on the host, FP32 activations, FP16 caches as the B70 path stores them.
class DsparkHostDrafter {
 public:
  bool init(const DsparkWeightsDesc &w, const DsparkConfig &cfg, std::string &err);
  /// Step 1: the features of `rows` target rows at positions pos0..pos0+rows-1. taps[i] points at the first of `rows`
  /// contiguous kWidth rows: visits 5, 23, 41 inputs and the final normalized hidden. Every run row goes in, accepted or not.
  void commit(const float *const taps[ds::kTaps], int rows, int64_t pos0);
  /// After verification: positions >= `end` are not committed any more (their cells are overwritten on reuse).
  void rollback(int64_t end);
  /// Steps 2-4: the block at `pos` for unconsumed anchor `anchor`, then `k` drafts (k <= 7). False when the features of
  /// pos - 1 are not in the Markov ring or the block does not fit the context.
  bool draft(int32_t anchor, int64_t pos, int k, DsparkDraftResult &out, std::string &err);

  int64_t committed_end() const { return hi_; }
  const ds::DsparkHeadArgs &head_args() const { return head_; }
  const float *coeff() const { return coeff_; }

 private:
  void layer_forward(int l, int64_t pos, std::vector<float> &x);
  struct Cache {
    std::vector<uint16_t> k, v;   // FP16 [cap][1024]
    int64_t cap = 0;
  };
  DsparkWeightsDesc w_;
  DsparkConfig cfg_;
  float coeff_[ds::kMixes * ds::kTaps] = {};
  std::array<Cache, ds::kLayers> cache_;
  std::vector<float> ring_;   // [16][2304]
  std::vector<std::vector<uint8_t>> q8_;   // the Q8_0 block matrices (block_quant Q8_0)
  std::vector<float> w_sp_, w_h_, w_f_;   // the RNN matrix split by columns, FP32
  ds::DsparkTensorView w_sp_v_, w_h_v_, w_f_v_;
  std::vector<uint8_t> fold_q8_;
  std::vector<float> fold_b_;
  ds::DsparkScreen head_sc_, fold_sc_;
  ds::DsparkHeadArgs head_;
  int64_t hi_ = 0;
};

/// What verification may emit.
struct DsparkVerifyPolicy {
  std::vector<int32_t> eos_ids = {200006};
  int64_t budget = 0;   // tokens still allowed in the reply
};

struct DsparkVerifyResult {
  int accepted = 0;        // m: drafts equal to the target's picks, a prefix
  int emit = 0;            // tokens emitted: y_0 .. y_(emit-1)
  std::array<int32_t, ds::kBlock> tokens{};
  int64_t advance = 0;     // positions consumed (p .. p + advance - 1) = rows kept
  int32_t next_anchor = 0; // the last emitted token, not yet run
  bool eos = false;
  bool budget_end = false;
};

/// Step 5: drafts d[0..k), target picks y[0..k] of the window [a, d_0 .. d_(k-1)]. Accept the longest prefix with d_i == y_i,
/// emit y_0 .. y_m (the bonus y_k when all k match), cut at the first EOS (emitted) and at the budget.
DsparkVerifyResult dspark_accept(const int32_t *drafts, int k, const int32_t *target, const DsparkVerifyPolicy &policy);

/// The adaptive draft depth: choose k (0..7) that maximizes expected committed tokens per second from the drafts'
/// calibrated confidences and the observed verify time of a T = k + 1 row window.
class DsparkDepthPolicy {
 public:
  /// A verify window of T rows took `seconds` (EWMA per T).
  void observe_verify(int T, double seconds);
  /// The drafter's own time per block (EWMA).
  void observe_draft(double seconds);
  /// After acceptance: drafts 0..k-1 with their confidences, m accepted. Updates the per-depth calibration over the
  /// drafts the target reached (0..min(m, k-1)).
  void observe_accept(const float *conf, int k, int m);
  /// The depth for drafts with `conf` (n available), at most `room` drafts (context and budget).
  int choose(const float *conf, int n, int room) const;
  /// The expected committed tokens of depth k.
  double expected_tokens(const float *conf, int k) const;
  double verify_time(int T) const;

 private:
  std::array<double, ds::kBlock + 1> verify_{};   // by T, 0 = not seen
  double draft_ = 0.0;
  std::array<double, ds::kMaxDrafts> pred_{}, seen_{};   // EWMA of confidence and of acceptance, by depth
};

#if defined(SYCL_LANGUAGE_VERSION)
/// What the drafter reads from the target on the device: its output head H [n_vocab][kWidth] (BF16 or Q8_0) and its BF16
/// embedding rows with the embedding norm (F32 [kWidth]).
struct DsparkDeviceShared {
  const void *head = nullptr;
  ds::DType head_type = ds::DType::Q8_0;
  const uint16_t *token_embd = nullptr;
  const float *token_embd_norm = nullptr;
};

/// The drafter on one card. The queue must be in order: every launch follows the previous one, and draft() reads back
/// once (the 7 ids and confidences) at its end. The pack stores every dspark.* matrix in BF16 and the vectors in F32
/// (Inkling-2-Mini-NVFP4-q8.basalt's manifest); init() uploads BF16 views as they are and rounds F32 matrix views to BF16.
class DsparkDeviceDrafter {
 public:
  ~DsparkDeviceDrafter();
  /// `w`: host views of the dspark.* tensors (its head and token_embd are not read). Builds F, b_F and, in Screen mode,
  /// the 2-bit copies of H and F on the device.
  bool init(sycl::queue &q, const DsparkWeightsDesc &w, const DsparkDeviceShared &shared, const DsparkConfig &cfg, std::string &err);
  /// Step 1 on the device: taps (device) holds 4 slices of tap_stride floats, each `rows` contiguous kWidth rows.
  void commit(const float *taps, int64_t tap_stride, int rows, int64_t pos0);
  void rollback(int64_t end) { hi_ = std::min(hi_, end); }
  /// Steps 2-4 on the device for the anchor at `pos`; one host readback at the end.
  bool draft(int32_t anchor, int64_t pos, int k, DsparkDraftResult &out, std::string &err);
  /// commit() of the rows the target just ran, then draft() at pos0 + rows.
  bool commit_and_draft(const float *taps, int64_t tap_stride, int rows, int64_t pos0, int32_t anchor, int k, DsparkDraftResult &out,
                        std::string &err);

  /// The device path against the host reference on the same inputs (`host` initialized from the same weights, and the same
  /// head and embedding as `shared`). To check the drafter on a card: commits `rows` host tap rows to both, drafts k at pos0 + rows.
  struct Check {
    int n = 0;
    int ids_equal = 0;          // drafts equal to the host's, a prefix count
    float max_conf_diff = 0.f;
    float max_h_rel = 0.f;      // block rows 1..7, max |device - host| / max |host|
    std::string err;
  };
  Check verify_against_host(DsparkHostDrafter &host, const float *const taps_host[ds::kTaps], int rows, int64_t pos0, int32_t anchor,
                            int k);
  uint64_t device_bytes() const { return bytes_; }

 private:
  template <class T>
  T *alloc(size_t n);
  const uint16_t *upload_bf16(const DsparkTensorView &m);
  /// m (host) packed for gemm8 as `type`, through a temporary BF16 upload.
  ds::DsMat8 upload_mat8(const DsparkTensorView &m, ds::DType type);
  /// Columns [col0, col0 + k) of a device BF16 matrix [n_out][ld] packed for gemm8.
  ds::DsMat8 pack_slice(const uint16_t *src, int64_t ld, int64_t col0, int n_out, int k, ds::DType type);
  const float *upload_f32(const float *v, size_t n);
  bool run_draft(int32_t anchor, int64_t pos, int k, DsparkDraftResult &out, bool want_h, std::string &err);

  struct Layer {
    ds::DsMat8 wq, wk, wv, wo, gate, up, down, k_ctx, v_ctx;
    const float *attn_norm, *post_norm, *q_norm, *k_norm, *k_ctx_norm;
    sycl::half *kc = nullptr, *vc = nullptr;
    int64_t cap = 0;
  };
  sycl::queue *q_ = nullptr;
  DsparkConfig cfg_;
  DsparkDeviceShared shared_;
  std::array<Layer, ds::kLayers> L_{};
  const float *coeff_ = nullptr, *norm_ = nullptr, *mask_ = nullptr, *rnn_b_ = nullptr;
  const float **gamma_ = nullptr;
  const uint16_t *rnn_w_ = nullptr, *w1_ = nullptr;
  ds::DsMat8 w_h_, w_f_;   // the RNN matrix's h and f columns (BF16)
  ds::DsHeadDev hd_;
  float *ring_ = nullptr, *mix_ = nullptr, *kb_ = nullptr, *vb_ = nullptr;
  float *x_ = nullptr, *y_ = nullptr, *qb_ = nullptr, *kbb_ = nullptr, *vbb_ = nullptr, *att_ = nullptr, *g_ = nullptr, *u_ = nullptr,
        *h_ = nullptr, *att_scr_ = nullptr;
  float *ctx_h_ = nullptr, *ctx_f_ = nullptr, *state_ = nullptr, *latent_ = nullptr, *logits_ = nullptr, *base_ = nullptr,
        *approx_ = nullptr;
  ds::float2_t *cand_ = nullptr, *part_ = nullptr;
  int32_t *xrec_h_ = nullptr, *xrec_l_ = nullptr;   // the screen's q8_1 activation records
  int32_t *pos_ = nullptr, *posb_ = nullptr, *prev_ = nullptr, *ids_ = nullptr;
  float *conf_ = nullptr;
  uint16_t *w1_row_ = nullptr;
  int32_t *ids_h_ = nullptr;   // pinned host
  float *conf_h_ = nullptr;
  std::vector<void *> allocs_;
  uint64_t bytes_ = 0;
  int64_t hi_ = 0;
};
#endif

}  // namespace xenithium::arch::inkling2
