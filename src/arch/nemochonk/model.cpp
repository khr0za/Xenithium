// Changed by khr0za.
// Xenithium · Mistral 5 NemoChonk-Nano-95B-A7B-Preview multi-card model (TP=2).
#include "xenithium/arch/nemochonk/model.hpp"
#include "xenithium/arch/nemochonk/prefill_kernels.hpp"
#include "xenithium/arch/nemochonk/vision.hpp"

#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <map>
#include <optional>
#include <stdexcept>
#include <thread>
#include <tuple>

#include "xenithium/kernels/gemm/pf_dense.hpp"
#include "xenithium/kernels/gemm/w4a16_gemm.hpp"
#include "xenithium/kernels/pack.hpp"
#include "xenithium/kernels/rows.hpp"
#include "xenithium/model/checkpoint.hpp"
#include "xenithium/model/config.hpp"
#include "xenithium/rt/l0.hpp"
#include "xenithium/util/env.hpp"

namespace xenithium::arch::nemochonk {

namespace k = kernels;
using Clock = std::chrono::steady_clock;
constexpr size_t kKvStage = size_t{4} << 20;
constexpr int kFusedSumRows = 8;  // the rows that go by the mailbox sum (all_reduce)
constexpr int kDecodeMoeRows = 8;  // more rows run the experts grouped (prefill_kernels.hpp)
constexpr int kIdxRows = 128;  // maximum query rows per index selection
constexpr int kIdxScoreBatch = 16;  // the scores of 16 rows at the full context: 64 MiB at 1M, within L2 at 128K

namespace {

void pread_exact(int fd, void *dst, size_t n, uint64_t off) {
  auto *p = static_cast<uint8_t *>(dst);
  while (n > 0) {
    const ssize_t got = ::pread(fd, p, n, static_cast<off_t>(off));
    if (got < 0 && errno == EINTR) continue;
    if (got <= 0) throw std::runtime_error("nemochonk: pread failed");
    p += got;
    n -= static_cast<size_t>(got);
    off += static_cast<uint64_t>(got);
  }
}

struct ShardFds {
  std::vector<int> fds;
  explicit ShardFds(const model::Checkpoint &ck) {
    fds.reserve(ck.shards().size());
    for (const auto &s : ck.shards()) {
      const int fd = ::open(s.path.c_str(), O_RDONLY | O_CLOEXEC);
      if (fd < 0) throw std::runtime_error("nemochonk: cannot open " + s.path);
      fds.push_back(fd);
    }
  }
  ~ShardFds() {
    for (int fd : fds)
      if (fd >= 0) ::close(fd);
  }
  ShardFds(const ShardFds &) = delete;
  ShardFds &operator=(const ShardFds &) = delete;

  void read_tensor(const model::Checkpoint &ck, const std::string &name, void *dst, size_t expected_bytes) const {
    const model::TensorInfo *t = ck.find(name);
    if (!t) throw std::runtime_error("nemochonk: missing tensor " + name);
    if (t->bytes != expected_bytes)
      throw std::runtime_error("nemochonk: tensor " + name + " bytes " + std::to_string(t->bytes) +
                               " != expected " + std::to_string(expected_bytes));
    pread_exact(fds[t->shard], dst, expected_bytes, t->offset);
  }

  void read_slice(const model::Checkpoint &ck, const std::string &name, uint64_t byte_off, void *dst, size_t bytes) const {
    const model::TensorInfo *t = ck.find(name);
    if (!t) throw std::runtime_error("nemochonk: missing tensor " + name);
    if (byte_off + bytes > t->bytes)
      throw std::runtime_error("nemochonk: slice out of range for " + name);
    pread_exact(fds[t->shard], dst, bytes, t->offset + byte_off);
  }
};

}  // namespace

struct Model::LayerWeights {
  // Common mixer wide-residual & norm
  bf16 *attn_norm = nullptr;
  float *attn_read = nullptr;
  float *attn_write = nullptr;
  float *attn_ret = nullptr;

  // GDP linear attention weights (TP2 split by heads)
  k::DenseWeights gdp_wqkv_gate{};  // fused [wq | wk | wv | wo_gate] -> [8448 + 768, H]
  k::DenseWeights gdp_w_decay_beta{};
  k::DenseWeights gdp_wo{};
  bf16 *gdp_conv_w = nullptr;   // [total_ch_local, 4]
  float *gdp_a_log = nullptr;   // [local_heads]
  float *gdp_dt_bias = nullptr; // [local_heads]
  bf16 *gdp_o_norm = nullptr;   // [local_heads * v_dim]

  // DSA sparse MQA weights
  k::DenseWeights dsa_wqkv_idxk{};  // fused [wq | wk | wv | (idx_wk)] -> [2688 or 2560, H]
  k::DenseWeights dsa_wo{};
  bf16 *idx_q_norm_w = nullptr;
  bf16 *idx_q_norm_b = nullptr;
  k::DenseWeights idx_wq_b{};
  bf16 *idx_k_norm_w = nullptr;
  bf16 *idx_k_norm_b = nullptr;
  k::DenseWeights idx_weights_proj{};  // [16, hidden] (rows 0..3 active, 4..15 zero)

  // FFN / MoE wide-residual & norm
  bf16 *ffn_norm = nullptr;
  float *ffn_read = nullptr;
  float *ffn_write = nullptr;
  float *ffn_ret = nullptr;

  // Dense FFN weights (TP2 split)
  k::DenseWeights dense_w1{};
  k::DenseWeights dense_w2{};

  // Latent Shortcut MoE weights
  float *shortcut_read = nullptr;
  bf16 *shortcut_norm = nullptr;
  k::DenseWeights shared_w1{};
  k::DenseWeights shared_w2{};
  k::DenseWeights router_gate{};
  float *router_bias = nullptr;
  k::DenseWeights routed_down{};
  bf16 *routed_norm = nullptr;
  k::DenseWeights routed_up{};
  uint8_t *exp_w1_data = nullptr;   // [hot, inter_local, latent/2] VNNI-tiled in VRAM
  uint8_t *exp_w1_scale = nullptr;  // [hot, inter_local, latent/32]
  uint8_t *exp_w2_data = nullptr;   // [hot, latent, inter_local/2] VNNI-tiled in VRAM
  uint8_t *exp_w2_scale = nullptr;  // [hot, latent, inter_local/32]
  const uint8_t **exp_w1_data_ptrs = nullptr;   // device [E] pointers (VRAM or host-pinned)
  const uint8_t **exp_w1_scale_ptrs = nullptr;  // device [E]
  const uint8_t **exp_w2_data_ptrs = nullptr;   // device [E]
  const uint8_t **exp_w2_scale_ptrs = nullptr;  // device [E]
};

struct Model::MtpWeights {
  bf16 *norm_e = nullptr;
  bf16 *norm_h = nullptr;
  bf16 *out_norm = nullptr;
  k::DenseWeights linear_part{};  // the card's columns of mtp_linear [3072, 6144]

  bf16 *attn_norm = nullptr;
  k::DenseWeights dsa_wqkv_idxk{};
  k::DenseWeights dsa_wo{};
  bf16 *idx_q_norm_w = nullptr;
  bf16 *idx_q_norm_b = nullptr;
  k::DenseWeights idx_wq_b{};
  bf16 *idx_k_norm_w = nullptr;
  bf16 *idx_k_norm_b = nullptr;
  k::DenseWeights idx_weights_proj{};

  bf16 *shortcut_norm = nullptr;
  bf16 *ffn_norm = nullptr;
  k::DenseWeights shared_w1{};
  k::DenseWeights shared_w2{};
  k::DenseWeights router_gate{};
  float *router_bias = nullptr;
  k::DenseWeights routed_down{};
  bf16 *routed_norm = nullptr;
  k::DenseWeights routed_up{};
  uint8_t *exp_w1_data = nullptr;
  uint8_t *exp_w1_scale = nullptr;
  uint8_t *exp_w2_data = nullptr;
  uint8_t *exp_w2_scale = nullptr;
  const uint8_t **exp_w1_data_ptrs = nullptr;
  const uint8_t **exp_w1_scale_ptrs = nullptr;
  const uint8_t **exp_w2_data_ptrs = nullptr;
  const uint8_t **exp_w2_scale_ptrs = nullptr;
};

struct Model::CardMem {
  std::vector<void *> dev_allocs;
  std::vector<void *> mail_allocs;
  std::vector<void *> host_allocs;
  size_t total_vram_bytes = 0;
  size_t total_host_bytes = 0;

  // Final readout & LM head
  float *readout_logit = nullptr;
  bf16 *final_norm = nullptr;
  k::DenseWeights lm_head{};
  k::DenseWeights draft_head{};
  uint8_t *draft_codes = nullptr;
  sycl::half *draft_scales = nullptr;
  int vocab_local = 0;
  int vocab_base = 0;

  std::vector<LayerWeights> blocks;
  MtpWeights mtp{};

  // Per-slot states:
  // GDP: [n_linear] pointers to [slots, 3, total_ch_local] bf16 conv_state and [slots, local_heads, 64, 128] fp32 ssm_state
  std::vector<bf16 *> gdp_conv_state;
  std::vector<float *> gdp_ssm_state;
  // GDP verify snapshots (only allocated when mtp_loaded_): [n_linear] pointers to [kMaxVerifyRows, ...]
  std::vector<bf16 *> gdp_conv_snap;
  std::vector<float *> gdp_ssm_snap;
  const bf16 **gdp_conv_snap_ptrs = nullptr;
  bf16 **gdp_conv_state_ptrs = nullptr;
  const float **gdp_ssm_snap_ptrs = nullptr;
  float **gdp_ssm_state_ptrs = nullptr;
  // DSA BF16 caches (when !kv_int8_): [n_attn] pointers + 1 MTP DSA layer
  std::vector<bf16 *> dsa_k_cache;
  std::vector<bf16 *> dsa_v_cache;
  std::vector<bf16 *> dsa_idx_k_cache;
  bf16 *mtp_k_cache = nullptr;
  bf16 *mtp_v_cache = nullptr;
  bf16 *mtp_idx_k_cache = nullptr;
  // DSA INT8 caches + per-token FP32 scales (when kv_int8_): ~5.1 KiB/tok vs 10.0 KiB/tok BF16
  std::vector<int8_t *> dsa_k_cache_i8;
  std::vector<float *> dsa_k_scale;
  std::vector<int8_t *> dsa_v_cache_i8;
  std::vector<float *> dsa_v_scale;
  std::vector<int8_t *> dsa_idx_k_cache_i8;
  std::vector<float *> dsa_idx_k_scale;
  int8_t *mtp_k_cache_i8 = nullptr;
  float *mtp_k_scale = nullptr;
  int8_t *mtp_v_cache_i8 = nullptr;
  float *mtp_v_scale = nullptr;
  int8_t *mtp_idx_k_cache_i8 = nullptr;
  float *mtp_idx_k_scale = nullptr;
  // MTP scratch & hidden-state buffers (only allocated when mtp_loaded_)
  bf16 *last_h_slots = nullptr;     // [slots, H]
  bf16 *verify_h = nullptr;         // [kMaxVerifyRows, H]
  bf16 *prefill_h = nullptr;        // [max_rows, H]
  bf16 *mtp_e = nullptr;            // [max_rows, H]
  bf16 *mtp_x = nullptr;            // [max_rows, H]
  bf16 *mtp_h_in = nullptr;         // [kMaxVerifyRows, H]
  bf16 *mtp_h_out = nullptr;        // [kMaxVerifyRows, H]
  bf16 *mtp_h_gather = nullptr;     // [kMaxVerifyRows, H]
  bf16 *mtp_h_chain[2] = {};        // [kMaxVerifyRows, H] ping-pong
  int32_t *mtp_tok[2] = {};         // [kMaxVerifyRows] ping-pong
  int32_t *d_draft_out = nullptr;   // [8 * kMaxVerifyRows] collected drafts across chained passes
  int32_t *d_seg_slots = nullptr;   // [kMaxVerifyRows]
  int32_t *d_seg_keep = nullptr;    // [kMaxVerifyRows]
  int32_t *d_gather_rows = nullptr; // [kMaxVerifyRows]
  int32_t *d_seg_recs = nullptr;    // [kMaxVerifyRows * kSegRec] for coupled draft_gumbel
  k::DraftNoiseRec *d_noise = nullptr;  // [slots] coupled draft noise

  // Scratch buffers (sized for max_rows = max(chunk_, 64))
  int32_t *d_tokens = nullptr;
  int32_t *d_slots = nullptr;
  int32_t *d_kv_pages = nullptr;
  uint8_t *kv_stage = nullptr;  // [kKvStage]: a move whose ranges overlap
  int64_t *d_positions = nullptr;
  bf16 *R = nullptr;               // [max_rows, 3, hidden]
  bf16 *R_part = nullptr;          // [kMaxVerifyRows, 3, hidden]: R's first rows between two parts of a prompt call
  bf16 *x_attn = nullptr;          // [max_rows, hidden]
  bf16 *x_shortcut = nullptr;      // [max_rows, hidden]
  bf16 *x_ffn = nullptr;           // [max_rows, hidden]
  bf16 *y_attn = nullptr;          // [max_rows, hidden]
  bf16 *y_sh = nullptr;            // [max_rows, hidden]
  bf16 *y_routed = nullptr;        // [max_rows, hidden]
  float *part_hidden = nullptr;    // [max_rows, hidden]
  float *part_latent = nullptr;    // [max_rows, latent]
  bf16 *z_in = nullptr;            // [max_rows, latent]
  bf16 *z_out = nullptr;           // [max_rows, latent]
  // One sum over the cards for the shared and the routed experts of a decode step: [rows][hidden], then [rows][latent].
  float *part_ffn = nullptr;       // [kFusedSumRows, hidden + latent]
  bf16 *out_ffn = nullptr;
  bf16 *z_norm = nullptr;          // [max_rows, latent]
  float *qkv_f32 = nullptr;        // [max_rows, 8448] (covers both GDP qkv 8448 and DSA q 2048, dense_w1 6144)
  bf16 *qkv_bf16 = nullptr;        // [max_rows, 8448] (covers GDP conv+silu, dense_w1 act 6144, shared_w1 act 2048)
  float *gate_f32 = nullptr;       // [max_rows, 768] (also DSA k/v 256, indexer wq_b 512)
  float *decay_beta_f32 = nullptr; // [max_rows, 48] (also DSA v 256, idx wk 128)
  float *dsa_v_f32 = nullptr;      // [max_rows, 256]
  bf16 *gdp_o = nullptr;           // [max_rows, 2048] (covers GDP 768 and DSA 2048)
  bf16 *gdp_o_normed = nullptr;    // [max_rows, 768]
  bf16 *idx_q_in = nullptr;        // [max_rows, hidden]
  float *idx_q_f32 = nullptr;      // [max_rows, 512]
  float *idx_k_f32 = nullptr;      // [max_rows, 128]
  bf16 *idx_k_bf16 = nullptr;      // [max_rows, 128]
  float *idx_w_f32 = nullptr;      // [max_rows, 16]
  SelectionRow *idx_work = nullptr;
  MqaRow *mqa_work = nullptr;
  float *idx_scores = nullptr;     // [kIdxScoreBatch, cap], re-tiled for shorter contexts
  bf16 *idx_q_pack = nullptr;      // [kIdxRows, 512], the prompt score's queries
  float *gdp_coef = nullptr;       // [max_rows, 24 / cards, 8]
  AttnRowsScratch attn_rows;
  int32_t *idx_topk = nullptr;     // [max_rows, topk]
  float *router_logits = nullptr;  // [max_rows, 512]
  int32_t *topk_ids = nullptr;     // [max_rows, topk]
  float *topk_weights = nullptr;   // [max_rows, topk]
  bf16 *moe_h = nullptr;           // [kDecodeMoeRows, topk, inter_local]
  MoeTileScratch moe_tiles{};      // grouped-expert prefill scratch (< 8 MiB)

  // Head & greedy pick
  float *logits_f32 = nullptr;     // [max_decode_rows, vocab_local]
  void *pick_scratch = nullptr;
  int32_t *d_picks = nullptr;
  uint32_t *pick_inbox = nullptr;
  int32_t *pick_step = nullptr;
  uint32_t *pick_err = nullptr;
  k::PickWire pick_wire{};

  // Two-card all-reduce wires + DMA split-copy prefill all-reduce + W8A8 prefill scratch
  uint32_t *wire_inbox = nullptr, *ffn_wire_inbox = nullptr;  // sums of the hidden width, and of every other width
  uint32_t *wire_err = nullptr;
  k::PairWire wire{}, ffn_wire{};
  uint32_t *rows_wire_inbox = nullptr;
  uint32_t *rows_wire_err = nullptr;
  k::PairRowsWire rows_wire{};
  float *split_recv = nullptr;
  bf16 *split_stage = nullptr;
  uint32_t *index_flags = nullptr;
  uint32_t *decode_index_flags = nullptr;
  uint32_t *split_flags = nullptr;
  uint32_t *split_err = nullptr;
  k::PairSplit split{};
  std::optional<sycl::queue> side;  // a prompt's split sums: the copies, beside the compute queue's kernels
  k::PfA8 pf_a8{};

  void *alloc(Fabric &fab, int c, size_t bytes) {
    bytes = std::max<size_t>(bytes, 64);
    void *p = fab.alloc(static_cast<size_t>(c), bytes);
    dev_allocs.push_back(p);
    total_vram_bytes += bytes;
    return p;
  }

  void *alloc_mail(Fabric &fab, int c, size_t bytes) {
    bytes = std::max<size_t>(bytes, 64);
    void *p = fab.alloc_mailbox(static_cast<size_t>(c), bytes);
    mail_allocs.push_back(p);
    return p;
  }

  void *alloc_host(Fabric &fab, size_t bytes) {
    bytes = std::max<size_t>(bytes, 64);
    void *p = fab.alloc_host(bytes);
    host_allocs.push_back(p);
    total_host_bytes += bytes;
    return p;
  }

  void release_all(Fabric &fab) {
    for (void *p : dev_allocs) fab.release(p);
    for (void *p : mail_allocs) fab.release(p);
    for (void *p : host_allocs) fab.release(p);
    dev_allocs.clear();
    mail_allocs.clear();
    host_allocs.clear();
  }
};

struct Model::Graphs {
  using Exec = sycl::ext::oneapi::experimental::command_graph<sycl::ext::oneapi::experimental::graph_state::executable>;
  struct Entry {
    std::vector<Exec> exec;
    int end_wire_parity = 0;
    int end_rows_wire_parity = 0;
  };
  // Keyed by (batch, start_parity, sparse_bucket) for plain step.
  std::map<std::tuple<int, int, int>, Entry> map;
  // Keyed by (n_segs, seg_rows, start_parity, sparse_bucket) for speculative verify_batch.
  std::map<std::tuple<int, int, int, int>, Entry> verify_map;
  // Keyed by (n_segs, seg_rows, total_kept, max_depth, start_parity, sparse_bucket, use_noise) for accept_batch + chained MTP. seg_rows is
  // the stride of the state snapshots: without it a step after a shorter draft commits another sequence's state.
  std::map<std::tuple<int, int, int, int, int, int, int>, Entry> accept_map;
  int dropped = 0;  // times that all of them went for room
};

Model::Model(const l0::Loader &loader, Fabric &fab, const std::string &model_dir, const ModelOptions &opt)
    : loader_(loader),
      fab_(fab),
      cfg_(Config::parse(model::ModelConfig::load(model_dir))),
      nc_(static_cast<int>(fab.size())),
      slots_(std::max(1, opt.slots)),
      cap_(std::max<int64_t>(256, opt.context)),
      chunk_(std::clamp(opt.prefill_chunk, 16, 4096)),
      threads_(std::max(1, opt.threads)),
      pos_(static_cast<size_t>(slots_), 0),
      kv_pool_opt_(opt.kv_pool_tokens),
      mtp_needs_prev_(static_cast<size_t>(slots_), false),
      snap_gib_(std::max(0.0, opt.snap_gib)),
      dense_int8_(opt.dense_int8),
      lm_head_int8_(opt.lm_head_int8),
      kv_int8_(opt.kv_int8),
      wire_bf16_(opt.wire_bf16),
      use_graphs_(opt.graphs),
      mtp_opt_(opt.mtp && cfg_.has_mtp),
      mtp_depth_(std::clamp(opt.mtp_depth, 1, cfg_.mtp_depth)),
      hot_experts_opt_(opt.hot_experts),
      reserve_gib_(opt.reserve_gib),
      later_bytes_(opt.later_bytes),
      store_(opt.store) {
  if (nc_ != 2 && nc_ != kMaxCards) throw std::runtime_error("nemochonk: needs two or four cards");
  for (int c = 0; c < nc_; ++c) card_[c] = std::make_unique<CardMem>();

  const auto t0 = Clock::now();
  prof_ = fab_.profiling() && util::env_flag("XEN_DEC_PROFILE");
  if (prof_) {
    use_graphs_ = false;
    prof_log_.queue = &fab_.compute(0);
    log_launches(&prof_log_);
  }
  load_weights(loader, model_dir, opt.draft_head);
  for (int c = 0; c < nc_; ++c) fab_.compute(static_cast<size_t>(c)).wait();
  stats_.total_s = std::chrono::duration<double>(Clock::now() - t0).count();
  stats_.vram_per_card_gib = static_cast<double>(card_[0]->total_vram_bytes) / 1073741824.0;
  size_t host_b = 0;
  for (int c = 0; c < nc_; ++c) host_b += card_[c]->total_host_bytes;
  stats_.host_experts_gib = static_cast<double>(host_b) / 1073741824.0;
}

namespace {
enum ProfCat {
  kProfEmbed = 0,
  kProfWideRead,
  kProfWideWrite,
  kProfGdpGemm,
  kProfGdpConv,
  kProfGdpRec,
  kProfGdpNorm,
  kProfDsaGemm,
  kProfDsaPrep,
  kProfDsaScore,
  kProfDsaSelect,
  kProfDsaShare,
  kProfDsaAttn,
  kProfDenseFfn,
  kProfSharedFfn,
  kProfMoeRouter,
  kProfMoePack,
  kProfMoeW1,
  kProfMoeW2,
  kProfMoeUp,
  kProfAllReduce,
  kProfLmHead,
  kProfMtpGemm,
  kProfMtpAttn,
  kProfMtpMoe,
  kProfMtpPick,
  kProfCount
};
constexpr const char *kProfNames[kProfCount] = {
    "embed",      "wide_read", "wide_write", "gdp_gemm",   "gdp_conv",   "gdp_rec",
    "gdp_norm",   "dsa_gemm",  "dsa_prep",   "dsa_score",  "dsa_select", "dsa_share",
    "dsa_attn",   "dense_ffn",  "shared_ffn", "moe_router", "moe_pack",
    "moe_w1",     "moe_w2",    "moe_up",     "all_reduce", "lm_head",
    "mtp_gemm",   "mtp_attn",   "mtp_moe",    "mtp_pick"};
}  // namespace

void Model::prof_rec(int bucket, sycl::event ev) {
  if (prof_) prof_evs_.emplace_back(bucket, std::move(ev));
}

// One line per call, card 0's launches in the order they ran. For each stage: its kernels' own time + the idle time
// before them (submission, or a launch this profile does not name) / launches. busy + idle of all stages = span.
void Model::prof_flush(const char *tag, int rows, int64_t pos, Clock::time_point t0) {
  if (!prof_) return;
  const auto ms_since = [&t0] { return std::chrono::duration<double, std::milli>(Clock::now() - t0).count(); };
  const double submit = ms_since();
  for (int c = 0; c < nc_; ++c) fab_.compute(static_cast<size_t>(c)).wait();
  const double wall = ms_since();
  for (auto &[stage, ev] : prof_log_.launches) {
    const int b = stage == Stage::conv      ? kProfGdpConv
                  : stage == Stage::recurrence ? kProfGdpRec
                  : stage == Stage::score   ? kProfDsaScore
                  : stage == Stage::attention ? kProfDsaAttn
                                            : kProfDsaSelect;
    prof_evs_.emplace_back(b, std::move(ev));
  }
  prof_log_.launches.clear();
  struct Span {
    uint64_t start, end;
    int bucket;
  };
  std::vector<Span> spans;
  spans.reserve(prof_evs_.size());
  for (auto &[b, ev] : prof_evs_)
    spans.push_back({ev.get_profiling_info<sycl::info::event_profiling::command_start>(),
                     ev.get_profiling_info<sycl::info::event_profiling::command_end>(), b});
  prof_evs_.clear();
  if (spans.empty()) return;
  std::sort(spans.begin(), spans.end(), [](const Span &a, const Span &b) { return a.start < b.start; });
  double busy[kProfCount] = {}, idle[kProfCount] = {};
  int calls[kProfCount] = {};
  uint64_t at = spans.front().start;
  for (const Span &sp : spans) {
    if (sp.start > at) idle[sp.bucket] += static_cast<double>(sp.start - at) * 1e-6;
    const uint64_t from = std::max(at, sp.start);
    if (sp.end > from) busy[sp.bucket] += static_cast<double>(sp.end - from) * 1e-6;
    at = std::max(at, sp.end);
    ++calls[sp.bucket];
  }
  std::fprintf(stderr, "nemochonk profile: %s rows %d pos %lld wall %.3f submit %.3f span %.3f ms |", tag, rows,
               static_cast<long long>(pos), wall, submit, static_cast<double>(at - spans.front().start) * 1e-6);
  for (int i = 0; i < kProfCount; ++i)
    if (calls[i]) std::fprintf(stderr, " %s %.3f+%.3f/%d", kProfNames[i], busy[i], idle[i], calls[i]);
  std::fprintf(stderr, "\n");
}

void Model::drain() {
  if (side_copy_) side_copy_->close();
  fab_.drain();
  for (int c = 0; c < nc_; ++c)
    if (card_[c] && card_[c]->side) card_[c]->side->wait();
}

Model::~Model() {
  if (kv_moves_ > 0) std::fprintf(stderr, "nemochonk: %lld moves of a slot's KV in the pool\n", static_cast<long long>(kv_moves_));
  if (prof_) log_launches(nullptr);
  graphs_.reset();
  drain();
  side_copy_.reset();
  cands_.reset();
  for (int c = 0; c < nc_; ++c) {
    if (card_[c]) {
      card_[c]->release_all(fab_);
    }
  }
  if (embed_host_) fab_.release(embed_host_);
  for (int i = 0; i < 2; ++i) {
    if (h_prefill_tokens_[i]) fab_.release(h_prefill_tokens_[i]);
    if (h_mtp_tokens_[i]) fab_.release(h_mtp_tokens_[i]);
  }
  if (h_tokens_) fab_.release(h_tokens_);
  if (h_slots_) fab_.release(h_slots_);
  if (h_kv_pages_) fab_.release(h_kv_pages_);
  if (h_positions_) fab_.release(h_positions_);
  if (h_seg_slots_) fab_.release(h_seg_slots_);
  if (h_seg_keep_) fab_.release(h_seg_keep_);
  if (h_gather_rows_) fab_.release(h_gather_rows_);
  if (h_lm_gather_) fab_.release(h_lm_gather_);
  if (h_slots_chain_) fab_.release(h_slots_chain_);
  if (h_kv_pages_chain_) fab_.release(h_kv_pages_chain_);
  if (h_positions_chain_) fab_.release(h_positions_chain_);
  if (h_seg_recs_) fab_.release(h_seg_recs_);
  if (h_noise_) fab_.release(h_noise_);
  if (h_logits_) fab_.release(h_logits_);
  for (auto &sn : snaps_) {
    for (int c = 0; c < nc_; ++c) {
      if (sn.host_buf[c]) fab_.release(sn.host_buf[c]);
    }
  }
}

void Model::load_weights(const l0::Loader &loader, const std::string &model_dir, DraftHead draft_head) {
  const auto t_dense0 = Clock::now();
  const model::Checkpoint ck = model::Checkpoint::open(model_dir, false);
  ShardFds fds(ck);

  const int H = cfg_.hidden;
  const int local_gdp_heads = cfg_.gdp_qk_heads / nc_;
  const int q_ch_l = local_gdp_heads * cfg_.gdp_qk_dim;
  const int k_ch_l = local_gdp_heads * cfg_.gdp_householder * cfg_.gdp_qk_dim;
  const int v_ch_l = local_gdp_heads * cfg_.gdp_householder * cfg_.gdp_v_dim;
  const int qkv_ch_l = q_ch_l + k_ch_l + v_ch_l;
  const int o_ch_l = local_gdp_heads * cfg_.gdp_v_dim;
  const int local_q_heads = cfg_.q_heads / nc_;
  const int local_q_dim = local_q_heads * cfg_.head_dim;
  const int dense_inter_l = cfg_.dense_inter / nc_;
  const int shared_inter_l = cfg_.shared_inter / nc_;
  const int moe_inter_l = cfg_.moe_inter / nc_;
  const int latent = cfg_.latent_dim;

  // Helper to upload raw bytes to card c (wait before caller destroys host staging vector)
  auto upload = [&](int c, const void *src, size_t bytes) -> void * {
    void *dst = card_[c]->alloc(fab_, c, bytes);
    fab_.compute(static_cast<size_t>(c)).memcpy(dst, src, bytes).wait();
    return dst;
  };
  auto upload_bf16_as_f32 = [&](int c, const std::vector<uint16_t> &raw) -> float * {
    std::vector<float> f(raw.size());
    for (size_t i = 0; i < raw.size(); ++i) f[i] = k::bf16_value(raw[i]);
    return static_cast<float *>(upload(c, f.data(), f.size() * sizeof(float)));
  };
  auto pack_and_upload_bf16 = [&](int c, const uint16_t *raw, int n, int k_dim) -> k::DenseWeights {
    const size_t elems = k::dense_packed_elems(n, k_dim);
    std::vector<uint16_t> packed(elems);
    if (static_cast<size_t>(n) * k_dim >= 4ull * 1024 * 1024 && n >= 64) {
      const int nt = std::min(threads_, n / 16);
      std::vector<std::thread> pool;
      for (int t = 0; t < nt; ++t) {
        const int r0 = (t * (n / 16) / nt) * 16;
        const int r1 = ((t + 1) * (n / 16) / nt) * 16;
        if (r0 < r1) {
          pool.emplace_back([&, r0, r1] { k::pack_dense_bf16_rows(raw, n, k_dim, r0, r1, packed.data()); });
        }
      }
      for (auto &th : pool) th.join();
    } else {
      k::pack_dense_bf16(raw, n, k_dim, packed.data());
    }
    void *dev = upload(c, packed.data(), elems * sizeof(uint16_t));
    k::DenseWeights dw;
    dw.w = dev;
    dw.kind = k::DenseKind::bf16;
    dw.n = n;
    dw.k = k_dim;
    dw.l2 = k::DenseL2::stream;
    return dw;
  };
  auto pack_and_upload_i8 = [&](int c, const uint16_t *raw, int n, int k_dim) -> k::DenseWeights {
    const size_t elems = k::dense_packed_elems(n, k_dim);
    std::vector<int8_t> codes(static_cast<size_t>(n) * k_dim);
    std::vector<float> scales(static_cast<size_t>(n));
    std::vector<int8_t> packed(elems);
    if (static_cast<size_t>(n) * k_dim >= 2ull * 1024 * 1024 && n >= 64) {
      const int nt = std::min(threads_, n / 16);
      std::vector<std::thread> pool;
      for (int t = 0; t < nt; ++t) {
        const int r0 = (t * (n / 16) / nt) * 16;
        const int r1 = ((t + 1) * (n / 16) / nt) * 16;
        if (r0 < r1) {
          pool.emplace_back([&, r0, r1] {
            k::quantize_i8_rows(raw + static_cast<size_t>(r0) * k_dim, r1 - r0, k_dim,
                                codes.data() + static_cast<size_t>(r0) * k_dim, scales.data() + r0);
            k::pack_dense_i8_rows(codes.data(), n, k_dim, r0, r1, packed.data());
          });
        }
      }
      for (auto &th : pool) th.join();
    } else {
      k::quantize_i8_rows(raw, n, k_dim, codes.data(), scales.data());
      k::pack_dense_i8(codes.data(), n, k_dim, packed.data());
    }
    void *dev_w = upload(c, packed.data(), elems);
    auto *dev_s = static_cast<float *>(upload(c, scales.data(), scales.size() * sizeof(float)));
    k::DenseWeights dw;
    dw.w = dev_w;
    dw.scale = dev_s;
    dw.kind = k::DenseKind::i8;
    dw.n = n;
    dw.k = k_dim;
    dw.l2 = k::DenseL2::stream;
    return dw;
  };
  auto pack_and_upload = [&](int c, const uint16_t *raw, int n, int k_dim, bool use_i8) -> k::DenseWeights {
    return use_i8 ? pack_and_upload_i8(c, raw, n, k_dim) : pack_and_upload_bf16(c, raw, n, k_dim);
  };

  auto load_row_split = [&](const std::string &name, int n_total, int k_dim, k::DenseWeights out_w[kMaxCards], bool use_i8) {
    const int n_l = n_total / nc_;
    std::vector<uint16_t> raw(static_cast<size_t>(n_l) * k_dim);
    for (int c = 0; c < nc_; ++c) {
      const uint64_t off = static_cast<uint64_t>(c) * n_l * k_dim * 2;
      fds.read_slice(ck, name, off, raw.data(), raw.size() * 2);
      out_w[c] = pack_and_upload(c, raw.data(), n_l, k_dim, use_i8);
    }
  };
  auto load_col_split = [&](const std::string &name, int n_total, int k_total, k::DenseWeights out_w[kMaxCards], bool use_i8) {
    const int k_l = k_total / nc_;
    std::vector<uint16_t> full(static_cast<size_t>(n_total) * k_total);
    fds.read_tensor(ck, name, full.data(), full.size() * 2);
    std::vector<uint16_t> slice(static_cast<size_t>(n_total) * k_l);
    for (int c = 0; c < nc_; ++c) {
      for (int r = 0; r < n_total; ++r) {
        std::memcpy(slice.data() + static_cast<size_t>(r) * k_l,
                    full.data() + static_cast<size_t>(r) * k_total + static_cast<size_t>(c) * k_l,
                    static_cast<size_t>(k_l) * 2);
      }
      out_w[c] = pack_and_upload(c, slice.data(), n_total, k_l, use_i8);
    }
  };
  auto load_replicated = [&](const std::string &name, int n_total, int k_dim, k::DenseWeights out_w[kMaxCards], bool use_i8) {
    std::vector<uint16_t> raw(static_cast<size_t>(n_total) * k_dim);
    fds.read_tensor(ck, name, raw.data(), raw.size() * 2);
    const size_t elems = k::dense_packed_elems(n_total, k_dim);
    if (use_i8) {
      std::vector<int8_t> codes(static_cast<size_t>(n_total) * k_dim);
      std::vector<float> scales(static_cast<size_t>(n_total));
      std::vector<int8_t> packed(elems);
      k::quantize_i8_rows(raw.data(), n_total, k_dim, codes.data(), scales.data());
      k::pack_dense_i8(codes.data(), n_total, k_dim, packed.data());
      for (int c = 0; c < nc_; ++c) {
        void *dev_w = upload(c, packed.data(), elems);
        auto *dev_s = static_cast<float *>(upload(c, scales.data(), scales.size() * sizeof(float)));
        out_w[c] = {dev_w, dev_s, k::DenseKind::i8, n_total, k_dim, k::DenseL2::stream};
      }
    } else {
      std::vector<uint16_t> packed(elems);
      k::pack_dense_bf16(raw.data(), n_total, k_dim, packed.data());
      for (int c = 0; c < nc_; ++c) {
        void *dev = upload(c, packed.data(), elems * sizeof(uint16_t));
        out_w[c] = {dev, nullptr, k::DenseKind::bf16, n_total, k_dim, k::DenseL2::stream};
      }
    }
  };

  // 1. Embeddings (host pinned)
  const size_t emb_bytes = static_cast<size_t>(cfg_.vocab) * H * sizeof(bf16);
  // and behind the table a row for each token of a prompt call and the one after it, for the images' cells (ImageStore::map)
  embed_host_ = static_cast<bf16 *>(fab_.alloc_host(emb_bytes + static_cast<size_t>(chunk_ + 1) * H * sizeof(bf16)));
  fds.read_tensor(ck, "tok_embeddings.weight", embed_host_, emb_bytes);

  // 2. Final readout & norm & LM head
  {
    std::vector<uint16_t> rl(static_cast<size_t>(cfg_.num_residuals));
    fds.read_tensor(ck, "wide_residual_readout.read_logit", rl.data(), rl.size() * 2);
    std::vector<uint16_t> fn(static_cast<size_t>(H));
    fds.read_tensor(ck, "norm.weight", fn.data(), fn.size() * 2);
    for (int c = 0; c < nc_; ++c) {
      card_[c]->readout_logit = upload_bf16_as_f32(c, rl);
      card_[c]->final_norm = static_cast<bf16 *>(upload(c, fn.data(), fn.size() * 2));
      card_[c]->vocab_local = static_cast<int>(cfg_.vocab / nc_);
      card_[c]->vocab_base = c * card_[c]->vocab_local;
    }
    // The target and speculative verifier always use lm_head. Only draft
    // picks can use a second, smaller copy of the vocabulary projection.
    const int n = card_[0]->vocab_local;
    const bool separate = mtp_opt_ && ck.find("mtp_norm.weight") && draft_head != DraftHead::shared;
    std::vector<uint16_t> raw(static_cast<size_t>(n) * H);
    for (int c = 0; c < nc_; ++c) {
      auto &cm = *card_[c];
      fds.read_slice(ck, "output.weight", c * raw.size() * 2, raw.data(), raw.size() * 2);
      cm.lm_head = pack_and_upload(c, raw.data(), n, H, lm_head_int8_);
      cm.lm_head.l2 = k::DenseL2::keep;
      cm.draft_head = cm.lm_head;
      if (!separate) continue;
      if (draft_head == DraftHead::int8) {
        if (!lm_head_int8_) {
          cm.draft_head = pack_and_upload_i8(c, raw.data(), n, H);
          cm.draft_head.l2 = k::DenseL2::keep;
        }
        continue;
      }

      // Quantize from the checkpoint, avoiding a second rounding of INT8
      // weights. The W4 reader consumes group-major FP16 scales.
      if (H % 128 || n % 16) throw std::invalid_argument("nemochonk: unsupported INT4 draft head shape");
      const int groups = H / 128;
      std::vector<uint32_t> codes(raw.size() / 8);
      std::vector<uint8_t> packed(raw.size() / 2);
      std::vector<uint16_t> scales(static_cast<size_t>(n) * groups);
      std::vector<std::thread> pool;
      const int nt = std::min(threads_, n / 16);
      for (int t = 0; t < nt; ++t) {
        const int first = (n / 16 * t / nt) * 16, last = (n / 16 * (t + 1) / nt) * 16;
        pool.emplace_back([&, first, last] {
          std::vector<uint16_t> local(groups);
          for (int i = first; i < last; ++i) {
            const size_t offset = static_cast<size_t>(i) * H;
            k::quantize_w4_row(raw.data() + offset, H, codes.data() + offset / 8, local.data(), /*mse=*/true);
            for (int g = 0; g < groups; ++g) scales[static_cast<size_t>(g) * n + i] = local[g];
          }
          k::pack_w4_ct_rows(codes.data(), n, H, first, last, packed.data());
        });
      }
      for (auto &th : pool) th.join();
      cm.draft_codes = static_cast<uint8_t *>(upload(c, packed.data(), packed.size()));
      cm.draft_scales = static_cast<sycl::half *>(upload(c, scales.data(), scales.size() * sizeof(uint16_t)));
    }
    if (card_[0]->draft_codes) std::fprintf(stderr, "nemochonk: INT4 draft head, group size 128\n");
  }

  // 3. Per-block dense weights
  for (int c = 0; c < nc_; ++c) card_[c]->blocks.resize(cfg_.blocks.size());

  for (size_t bi = 0; bi < cfg_.blocks.size(); ++bi) {
    const BlockSpec &bs = cfg_.blocks[bi];
    const std::string mp = "layers." + std::to_string(bs.mixer_sublayer) + ".";

    // Mixer wide residual & norm
    {
      std::vector<uint16_t> an(static_cast<size_t>(H)), rl(3), wl(3), retl(3);
      fds.read_tensor(ck, mp + "attention_norm.weight", an.data(), an.size() * 2);
      fds.read_tensor(ck, mp + "attention_connection.reader.read_logit", rl.data(), 6);
      fds.read_tensor(ck, mp + "attention_connection.writer.write_logit", wl.data(), 6);
      fds.read_tensor(ck, mp + "attention_connection.writer.discount.retention_logit", retl.data(), 6);
      for (int c = 0; c < nc_; ++c) {
        auto &lw = card_[c]->blocks[bi];
        lw.attn_norm = static_cast<bf16 *>(upload(c, an.data(), an.size() * 2));
        lw.attn_read = upload_bf16_as_f32(c, rl);
        lw.attn_write = upload_bf16_as_f32(c, wl);
        lw.attn_ret = upload_bf16_as_f32(c, retl);
      }
    }

    if (bs.is_linear) {
      // GDP: fused stack [wq | wk | wv | wo_gate] per card -> [9216, H]
      const int qkv_gate_ch_l = qkv_ch_l + o_ch_l;
      std::vector<uint16_t> qkv_buf(static_cast<size_t>(qkv_gate_ch_l) * H);
      std::vector<uint16_t> conv_buf(static_cast<size_t>(qkv_ch_l) * 4);
      std::vector<uint16_t> db_buf(static_cast<size_t>(decay_beta_cols(local_gdp_heads, cfg_.gdp_householder)) * H);
      std::vector<uint16_t> a_log_raw(static_cast<size_t>(local_gdp_heads));
      std::vector<uint16_t> dt_raw(static_cast<size_t>(local_gdp_heads));
      std::vector<uint16_t> onorm_raw(static_cast<size_t>(o_ch_l));
      for (int c = 0; c < nc_; ++c) {
        fds.read_slice(ck, mp + "attention.wq.weight", static_cast<uint64_t>(c) * q_ch_l * H * 2,
                       qkv_buf.data(), static_cast<size_t>(q_ch_l) * H * 2);
        fds.read_slice(ck, mp + "attention.wk.weight", static_cast<uint64_t>(c) * k_ch_l * H * 2,
                       qkv_buf.data() + static_cast<size_t>(q_ch_l) * H, static_cast<size_t>(k_ch_l) * H * 2);
        fds.read_slice(ck, mp + "attention.wv.weight", static_cast<uint64_t>(c) * v_ch_l * H * 2,
                       qkv_buf.data() + static_cast<size_t>(q_ch_l + k_ch_l) * H, static_cast<size_t>(v_ch_l) * H * 2);
        fds.read_slice(ck, mp + "attention.wo_gate.weight", static_cast<uint64_t>(c) * o_ch_l * H * 2,
                       qkv_buf.data() + static_cast<size_t>(qkv_ch_l) * H, static_cast<size_t>(o_ch_l) * H * 2);
        card_[c]->blocks[bi].gdp_wqkv_gate = pack_and_upload(c, qkv_buf.data(), qkv_gate_ch_l, H, dense_int8_);

        fds.read_slice(ck, mp + "attention.q_conv1d.weight", static_cast<uint64_t>(c) * q_ch_l * 4 * 2,
                       conv_buf.data(), static_cast<size_t>(q_ch_l) * 4 * 2);
        fds.read_slice(ck, mp + "attention.k_conv1d.weight", static_cast<uint64_t>(c) * k_ch_l * 4 * 2,
                       conv_buf.data() + static_cast<size_t>(q_ch_l) * 4, static_cast<size_t>(k_ch_l) * 4 * 2);
        fds.read_slice(ck, mp + "attention.v_conv1d.weight", static_cast<uint64_t>(c) * v_ch_l * 4 * 2,
                       conv_buf.data() + static_cast<size_t>(q_ch_l + k_ch_l) * 4, static_cast<size_t>(v_ch_l) * 4 * 2);
        card_[c]->blocks[bi].gdp_conv_w = static_cast<bf16 *>(upload(c, conv_buf.data(), conv_buf.size() * 2));

        const int beta_ch_l = local_gdp_heads * cfg_.gdp_householder;
        fds.read_slice(ck, mp + "attention.w_decay.weight", static_cast<uint64_t>(c) * local_gdp_heads * H * 2,
                       db_buf.data(), static_cast<size_t>(local_gdp_heads) * H * 2);
        fds.read_slice(ck, mp + "attention.w_beta.weight", static_cast<uint64_t>(c) * beta_ch_l * H * 2,
                       db_buf.data() + static_cast<size_t>(local_gdp_heads) * H, static_cast<size_t>(beta_ch_l) * H * 2);
        // Keep tiny decay/beta projection BF16 for exact SSM dynamics.
        card_[c]->blocks[bi].gdp_w_decay_beta = pack_and_upload_bf16(c, db_buf.data(), decay_beta_cols(local_gdp_heads, cfg_.gdp_householder), H);

        fds.read_slice(ck, mp + "attention.decay.A_log", static_cast<uint64_t>(c) * local_gdp_heads * 2,
                       a_log_raw.data(), a_log_raw.size() * 2);
        fds.read_slice(ck, mp + "attention.decay.dt_bias", static_cast<uint64_t>(c) * local_gdp_heads * 2,
                       dt_raw.data(), dt_raw.size() * 2);
        fds.read_slice(ck, mp + "attention.o_norm.weight", static_cast<uint64_t>(c) * o_ch_l * 2,
                       onorm_raw.data(), onorm_raw.size() * 2);
        card_[c]->blocks[bi].gdp_a_log = upload_bf16_as_f32(c, a_log_raw);
        card_[c]->blocks[bi].gdp_dt_bias = upload_bf16_as_f32(c, dt_raw);
        card_[c]->blocks[bi].gdp_o_norm = static_cast<bf16 *>(upload(c, onorm_raw.data(), onorm_raw.size() * 2));
      }
      k::DenseWeights wo[kMaxCards];
      load_col_split(mp + "attention.wo.weight", H, cfg_.gdp_v_heads * cfg_.gdp_v_dim, wo, dense_int8_);
      for (int c = 0; c < nc_; ++c) {
        card_[c]->blocks[bi].gdp_wo = wo[c];
      }
    } else {
      // DSA Sparse MQA: fused stack [wq (row-split) | wk (rep) | wv (rep) | (idx_wk rep)]
      const int kv_dim = cfg_.kv_heads * cfg_.head_dim;
      const int idx_k_dim = bs.has_indexer ? cfg_.dsa_idx_dim : 0;
      const int dsa_in_rows = local_q_dim + 2 * kv_dim + idx_k_dim;
      std::vector<uint16_t> dsa_buf(static_cast<size_t>(dsa_in_rows) * H);
      std::vector<uint16_t> wk_raw(static_cast<size_t>(kv_dim) * H);
      std::vector<uint16_t> wv_raw(static_cast<size_t>(kv_dim) * H);
      std::vector<uint16_t> iwk_raw(static_cast<size_t>(idx_k_dim) * H);
      fds.read_tensor(ck, mp + "attention.wk.weight", wk_raw.data(), wk_raw.size() * 2);
      fds.read_tensor(ck, mp + "attention.wv.weight", wv_raw.data(), wv_raw.size() * 2);
      if (bs.has_indexer) {
        fds.read_tensor(ck, mp + "attention.indexer.wk.weight", iwk_raw.data(), iwk_raw.size() * 2);
      }
      for (int c = 0; c < nc_; ++c) {
        fds.read_slice(ck, mp + "attention.wq.weight", static_cast<uint64_t>(c) * local_q_dim * H * 2,
                       dsa_buf.data(), static_cast<size_t>(local_q_dim) * H * 2);
        std::memcpy(dsa_buf.data() + static_cast<size_t>(local_q_dim) * H, wk_raw.data(), wk_raw.size() * 2);
        std::memcpy(dsa_buf.data() + static_cast<size_t>(local_q_dim + kv_dim) * H, wv_raw.data(), wv_raw.size() * 2);
        if (bs.has_indexer) {
          std::memcpy(dsa_buf.data() + static_cast<size_t>(local_q_dim + 2 * kv_dim) * H, iwk_raw.data(), iwk_raw.size() * 2);
        }
        card_[c]->blocks[bi].dsa_wqkv_idxk = pack_and_upload(c, dsa_buf.data(), dsa_in_rows, H, dense_int8_);
      }
      k::DenseWeights wo[kMaxCards];
      load_col_split(mp + "attention.wo.weight", H, cfg_.q_heads * cfg_.head_dim, wo, dense_int8_);
      for (int c = 0; c < nc_; ++c) card_[c]->blocks[bi].dsa_wo = wo[c];
      if (bs.has_indexer) {
        std::vector<uint16_t> qnw(static_cast<size_t>(H)), qnb(static_cast<size_t>(H));
        std::vector<uint16_t> knw(static_cast<size_t>(cfg_.dsa_idx_dim)), knb(static_cast<size_t>(cfg_.dsa_idx_dim));
        fds.read_tensor(ck, mp + "attention.indexer.q_input_norm.weight", qnw.data(), qnw.size() * 2);
        fds.read_tensor(ck, mp + "attention.indexer.q_input_norm.bias", qnb.data(), qnb.size() * 2);
        fds.read_tensor(ck, mp + "attention.indexer.k_norm.weight", knw.data(), knw.size() * 2);
        fds.read_tensor(ck, mp + "attention.indexer.k_norm.bias", knb.data(), knb.size() * 2);
        k::DenseWeights wqb[kMaxCards];
        load_replicated(mp + "attention.indexer.wq_b.weight", cfg_.dsa_idx_heads * cfg_.dsa_idx_dim, H, wqb, dense_int8_);
        // weights_proj: [4, H] zero-padded to [16, H]
        std::vector<uint16_t> wp(static_cast<size_t>(16) * H, 0);
        fds.read_tensor(ck, mp + "attention.indexer.weights_proj.weight", wp.data(), static_cast<size_t>(cfg_.dsa_idx_heads) * H * 2);
        std::vector<uint16_t> wp_packed(k::dense_packed_elems(16, H));
        k::pack_dense_bf16(wp.data(), 16, H, wp_packed.data());
        for (int c = 0; c < nc_; ++c) {
          auto &lw = card_[c]->blocks[bi];
          lw.idx_q_norm_w = static_cast<bf16 *>(upload(c, qnw.data(), qnw.size() * 2));
          lw.idx_q_norm_b = static_cast<bf16 *>(upload(c, qnb.data(), qnb.size() * 2));
          lw.idx_k_norm_w = static_cast<bf16 *>(upload(c, knw.data(), knw.size() * 2));
          lw.idx_k_norm_b = static_cast<bf16 *>(upload(c, knb.data(), knb.size() * 2));
          lw.idx_wq_b = wqb[c];
          void *dev_wp = upload(c, wp_packed.data(), wp_packed.size() * 2);
          lw.idx_weights_proj = {dev_wp, nullptr, k::DenseKind::bf16, 16, H, k::DenseL2::keep};
        }
      }
    }

    if (bs.has_ffn) {
      const std::string fp = "layers." + std::to_string(bs.ffn_sublayer) + ".";
      std::vector<uint16_t> fn(static_cast<size_t>(H)), rl(3), wl(3), retl(3);
      fds.read_tensor(ck, fp + "ffn_norm.weight", fn.data(), fn.size() * 2);
      fds.read_tensor(ck, fp + "ffn_connection.reader.read_logit", rl.data(), 6);
      fds.read_tensor(ck, fp + "ffn_connection.writer.write_logit", wl.data(), 6);
      fds.read_tensor(ck, fp + "ffn_connection.writer.discount.retention_logit", retl.data(), 6);
      for (int c = 0; c < nc_; ++c) {
        auto &lw = card_[c]->blocks[bi];
        lw.ffn_norm = static_cast<bf16 *>(upload(c, fn.data(), fn.size() * 2));
        lw.ffn_read = upload_bf16_as_f32(c, rl);
        lw.ffn_write = upload_bf16_as_f32(c, wl);
        lw.ffn_ret = upload_bf16_as_f32(c, retl);
      }

      if (!bs.is_moe) {
        k::DenseWeights w1[kMaxCards], w2[kMaxCards];
        load_row_split(fp + "ffn.ffn.w1.weight", cfg_.dense_inter, H, w1, dense_int8_);
        load_col_split(fp + "ffn.ffn.w2.weight", H, cfg_.dense_inter, w2, dense_int8_);
        for (int c = 0; c < nc_; ++c) {
          card_[c]->blocks[bi].dense_w1 = w1[c];
          card_[c]->blocks[bi].dense_w2 = w2[c];
        }
      } else {
        std::vector<uint16_t> srl(3), sn(static_cast<size_t>(H)), rn(static_cast<size_t>(latent));
        std::vector<float> rb(static_cast<size_t>(cfg_.num_experts));
        fds.read_tensor(ck, fp + "shortcut_moe_reader.read_logit", srl.data(), 6);
        fds.read_tensor(ck, fp + "shortcut_moe_pre_norm.weight", sn.data(), sn.size() * 2);
        fds.read_tensor(ck, fp + "routed_expert_norm.weight", rn.data(), rn.size() * 2);
        fds.read_tensor(ck, fp + "router_biases", rb.data(), rb.size() * sizeof(float));
        k::DenseWeights sw1[kMaxCards], sw2[kMaxCards], gw[kMaxCards], rdn[kMaxCards], rup[kMaxCards];
        load_row_split(fp + "shared_experts.w1.weight", cfg_.shared_inter, H, sw1, dense_int8_);
        load_col_split(fp + "shared_experts.w2.weight", H, cfg_.shared_inter, sw2, dense_int8_);
        // Keep router gate BF16 for exact top-10 expert selection.
        load_replicated(fp + "gate.weight", cfg_.num_experts, H, gw, false);
        load_replicated(fp + "routed_expert_down_proj.weight", latent, H, rdn, dense_int8_);
        load_replicated(fp + "routed_expert_up_proj.weight", H, latent, rup, dense_int8_);
        for (int c = 0; c < nc_; ++c) {
          auto &lw = card_[c]->blocks[bi];
          lw.shortcut_read = upload_bf16_as_f32(c, srl);
          lw.shortcut_norm = static_cast<bf16 *>(upload(c, sn.data(), sn.size() * 2));
          lw.routed_norm = static_cast<bf16 *>(upload(c, rn.data(), rn.size() * 2));
          lw.router_bias = static_cast<float *>(upload(c, rb.data(), rb.size() * sizeof(float)));
          lw.shared_w1 = sw1[c];
          lw.shared_w2 = sw2[c];
          lw.router_gate = gw[c];
          lw.routed_down = rdn[c];
          lw.routed_up = rup[c];
        }
      }
    }
  }
  // 3b. Optional MTP speculative drafter dense weights (1 DSA + Shortcut MoE layer)
  if (mtp_opt_ && ck.find("mtp_norm.weight") != nullptr) {
    mtp_loaded_ = true;
    const std::string mp = "mtp_layers.0.";
    std::vector<uint16_t> ne(static_cast<size_t>(H)), nh(static_cast<size_t>(H)), on(static_cast<size_t>(H));
    std::vector<uint16_t> an(static_cast<size_t>(H)), sn(static_cast<size_t>(H)), fn(static_cast<size_t>(H)), rn(static_cast<size_t>(latent));
    std::vector<float> rb(static_cast<size_t>(cfg_.num_experts));
    fds.read_tensor(ck, "mtp_norm_e.weight", ne.data(), ne.size() * 2);
    fds.read_tensor(ck, "mtp_norm_h.weight", nh.data(), nh.size() * 2);
    fds.read_tensor(ck, "mtp_norm.weight", on.data(), on.size() * 2);
    fds.read_tensor(ck, mp + "attention_norm.weight", an.data(), an.size() * 2);
    fds.read_tensor(ck, mp + "shortcut_moe_pre_norm.weight", sn.data(), sn.size() * 2);
    fds.read_tensor(ck, mp + "ffn_norm.weight", fn.data(), fn.size() * 2);
    fds.read_tensor(ck, mp + "routed_expert_norm.weight", rn.data(), rn.size() * 2);
    fds.read_tensor(ck, mp + "router_biases", rb.data(), rb.size() * sizeof(float));

    k::DenseWeights lin_part[kMaxCards];
    // Keep MTP dense projections BF16 (only 1 layer = ~55 MiB/card, preserves high outlier-ratio mtp_linear precision!).
    load_col_split("mtp_linear.weight", H, 2 * H, lin_part, false);

    // Fused DSA [wq (row-split) | wk (rep) | wv (rep) | idx_wk (rep)]
    const int kv_dim = cfg_.kv_heads * cfg_.head_dim;
    const int dsa_in_rows = local_q_dim + 2 * kv_dim + cfg_.dsa_idx_dim;
    std::vector<uint16_t> dsa_buf(static_cast<size_t>(dsa_in_rows) * H);
    std::vector<uint16_t> wk_raw(static_cast<size_t>(kv_dim) * H);
    std::vector<uint16_t> wv_raw(static_cast<size_t>(kv_dim) * H);
    std::vector<uint16_t> iwk_raw(static_cast<size_t>(cfg_.dsa_idx_dim) * H);
    fds.read_tensor(ck, mp + "attention.wk.weight", wk_raw.data(), wk_raw.size() * 2);
    fds.read_tensor(ck, mp + "attention.wv.weight", wv_raw.data(), wv_raw.size() * 2);
    fds.read_tensor(ck, mp + "attention.indexer.wk.weight", iwk_raw.data(), iwk_raw.size() * 2);
    for (int c = 0; c < nc_; ++c) {
      fds.read_slice(ck, mp + "attention.wq.weight", static_cast<uint64_t>(c) * local_q_dim * H * 2,
                     dsa_buf.data(), static_cast<size_t>(local_q_dim) * H * 2);
      std::memcpy(dsa_buf.data() + static_cast<size_t>(local_q_dim) * H, wk_raw.data(), wk_raw.size() * 2);
      std::memcpy(dsa_buf.data() + static_cast<size_t>(local_q_dim + kv_dim) * H, wv_raw.data(), wv_raw.size() * 2);
      std::memcpy(dsa_buf.data() + static_cast<size_t>(local_q_dim + 2 * kv_dim) * H, iwk_raw.data(), iwk_raw.size() * 2);
      card_[c]->mtp.dsa_wqkv_idxk = pack_and_upload(c, dsa_buf.data(), dsa_in_rows, H, dense_int8_);
    }
    k::DenseWeights dwo[kMaxCards], wqb[kMaxCards], sw1[kMaxCards], sw2[kMaxCards], gw[kMaxCards], rdn[kMaxCards], rup[kMaxCards];
    load_col_split(mp + "attention.wo.weight", H, cfg_.q_heads * cfg_.head_dim, dwo, dense_int8_);
    load_replicated(mp + "attention.indexer.wq_b.weight", cfg_.dsa_idx_heads * cfg_.dsa_idx_dim, H, wqb, dense_int8_);
    load_row_split(mp + "shared_experts.w1.weight", cfg_.shared_inter, H, sw1, dense_int8_);
    load_col_split(mp + "shared_experts.w2.weight", H, cfg_.shared_inter, sw2, dense_int8_);
    load_replicated(mp + "gate.weight", cfg_.num_experts, H, gw, false);
    load_replicated(mp + "routed_expert_down_proj.weight", latent, H, rdn, dense_int8_);
    load_replicated(mp + "routed_expert_up_proj.weight", H, latent, rup, dense_int8_);

    std::vector<uint16_t> qnw(static_cast<size_t>(H)), qnb(static_cast<size_t>(H));
    std::vector<uint16_t> knw(static_cast<size_t>(cfg_.dsa_idx_dim)), knb(static_cast<size_t>(cfg_.dsa_idx_dim));
    fds.read_tensor(ck, mp + "attention.indexer.q_input_norm.weight", qnw.data(), qnw.size() * 2);
    fds.read_tensor(ck, mp + "attention.indexer.q_input_norm.bias", qnb.data(), qnb.size() * 2);
    fds.read_tensor(ck, mp + "attention.indexer.k_norm.weight", knw.data(), knw.size() * 2);
    fds.read_tensor(ck, mp + "attention.indexer.k_norm.bias", knb.data(), knb.size() * 2);
    std::vector<uint16_t> wp(static_cast<size_t>(16) * H, 0);
    fds.read_tensor(ck, mp + "attention.indexer.weights_proj.weight", wp.data(), static_cast<size_t>(cfg_.dsa_idx_heads) * H * 2);

    for (int c = 0; c < nc_; ++c) {
      auto &mw = card_[c]->mtp;
      mw.norm_e = static_cast<bf16 *>(upload(c, ne.data(), ne.size() * 2));
      mw.norm_h = static_cast<bf16 *>(upload(c, nh.data(), nh.size() * 2));
      mw.out_norm = static_cast<bf16 *>(upload(c, on.data(), on.size() * 2));
      mw.linear_part = lin_part[c];
      mw.attn_norm = static_cast<bf16 *>(upload(c, an.data(), an.size() * 2));
      mw.dsa_wo = dwo[c];
      mw.idx_q_norm_w = static_cast<bf16 *>(upload(c, qnw.data(), qnw.size() * 2));
      mw.idx_q_norm_b = static_cast<bf16 *>(upload(c, qnb.data(), qnb.size() * 2));
      mw.idx_wq_b = wqb[c];
      mw.idx_k_norm_w = static_cast<bf16 *>(upload(c, knw.data(), knw.size() * 2));
      mw.idx_k_norm_b = static_cast<bf16 *>(upload(c, knb.data(), knb.size() * 2));
      mw.idx_weights_proj = pack_and_upload_bf16(c, wp.data(), 16, H);
      mw.shortcut_norm = static_cast<bf16 *>(upload(c, sn.data(), sn.size() * 2));
      mw.ffn_norm = static_cast<bf16 *>(upload(c, fn.data(), fn.size() * 2));
      mw.routed_norm = static_cast<bf16 *>(upload(c, rn.data(), rn.size() * 2));
      mw.router_bias = static_cast<float *>(upload(c, rb.data(), rb.size() * sizeof(float)));
      mw.shared_w1 = sw1[c];
      mw.shared_w2 = sw2[c];
      mw.router_gate = gw[c];
      mw.routed_down = rdn[c];
      mw.routed_up = rup[c];
    }
  }

  for (int c = 0; c < nc_; ++c) fab_.compute(static_cast<size_t>(c)).wait();
  stats_.dense_s = std::chrono::duration<double>(Clock::now() - t_dense0).count();
  std::fprintf(stderr, "nemochonk: dense weights loaded in %.1fs%s\n", stats_.dense_s,
               mtp_loaded_ ? " (incl. MTP layer)" : "");

  // GDP states and scratch, then the KV pool, before the experts: each sizes itself by the VRAM that is left.
  alloc_state_and_scratch();
  for (int c = 0; c < nc_; ++c) fab_.compute(static_cast<size_t>(c)).wait();

  // 4. Routed MXFP4 experts: 28 main MoE layers (+ 1 MTP MoE layer if enabled) x 512 experts, each split by its inner columns.
  const auto t_exp0 = Clock::now();
  const int E = cfg_.num_experts;
  const int n_moe_total = cfg_.n_moe + (mtp_loaded_ ? 1 : 0);
  const size_t w1d_exp = static_cast<size_t>(moe_inter_l) * (latent / 2);
  const size_t w1s_exp = static_cast<size_t>(moe_inter_l) * (latent / 32);
  const size_t w2d_exp = static_cast<size_t>(latent) * (moe_inter_l / 2);
  const size_t w2s_exp = static_cast<size_t>(latent) * (moe_inter_l / 32);
  const size_t per_exp_bytes = w1d_exp + w1s_exp + w2d_exp + w2s_exp;
  const int64_t total_experts = static_cast<int64_t>(n_moe_total) * E;
  const size_t lazy_idx_bytes =
      (cap_ > cfg_.dsa_topk) ? (static_cast<size_t>(kIdxScoreBatch) * static_cast<size_t>(cap_) * sizeof(float)) : 0;
  const size_t reserve_bytes =
      static_cast<size_t>(std::max(0.25, reserve_gib_) * 1073741824.0) + later_bytes_ + lazy_idx_bytes;
  alloc_kv(loader, static_cast<size_t>(total_experts) * per_exp_bytes + reserve_bytes);
  for (int c = 0; c < nc_; ++c) fab_.compute(static_cast<size_t>(c)).wait();

  // Query tighter card free VRAM after dense + KV + scratch allocation.
  size_t min_free_bytes = std::numeric_limits<size_t>::max();
  for (int c = 0; c < nc_; ++c) {
    const auto vs = l0::vram_state(loader.info(fab_.rank_index(static_cast<size_t>(c))));
    if (vs.ok) min_free_bytes = std::min(min_free_bytes, vs.free);
  }
  int64_t hot_total = total_experts;
  if (hot_experts_opt_ > 0) {
    hot_total = std::clamp<int64_t>(hot_experts_opt_, 0, total_experts);
  } else if (min_free_bytes < std::numeric_limits<size_t>::max()) {
    const size_t avail = min_free_bytes > reserve_bytes ? (min_free_bytes - reserve_bytes) : 0;
    hot_total = std::clamp<int64_t>(static_cast<int64_t>(avail / per_exp_bytes), 0, total_experts);
  }
  stats_.hot_experts = hot_total;
  stats_.total_experts = total_experts;
  if (hot_total < total_experts) {
    const double host_gib = static_cast<double>((total_experts - hot_total) * per_exp_bytes * nc_) / 1073741824.0;
    const double vram_gib = static_cast<double>(hot_total * per_exp_bytes) / 1073741824.0;
    std::fprintf(stderr,
                 "nemochonk: MoE offload active: %lld/%lld experts hot in VRAM (%.2f GiB/card), %lld cold in pinned host RAM (%.2f GiB total)\n",
                 static_cast<long long>(hot_total), static_cast<long long>(total_experts), vram_gib,
                 static_cast<long long>(total_experts - hot_total), host_gib);
  }

  std::vector<uint8_t> stage_w1d[kMaxCards], stage_w1s[kMaxCards], stage_w2d[kMaxCards], stage_w2s[kMaxCards];
  for (int c = 0; c < nc_; ++c) {
    stage_w1d[c].resize(static_cast<size_t>(E) * w1d_exp);
    stage_w1s[c].resize(static_cast<size_t>(E) * w1s_exp);
    stage_w2d[c].resize(static_cast<size_t>(E) * w2d_exp);
    stage_w2s[c].resize(static_cast<size_t>(E) * w2s_exp);
  }

  auto load_one_moe_layer = [&](const std::string &fp, int moe_idx,
                                auto &&bind_ptrs) {
    const int hot_m = static_cast<int>(hot_total / n_moe_total + (moe_idx < (hot_total % n_moe_total) ? 1 : 0));
    const int cold_m = E - hot_m;

    auto pack_mxfp4_vnni = [](const uint8_t *src_d, const uint8_t *src_s,
                              size_t src_d_stride, size_t src_s_stride,
                              int n, int k_dim, uint8_t *dst_d, uint8_t *dst_s) {
      const int n_tiles = n / 16;
      const int k_blks = k_dim / 32;
      for (int t = 0; t < n_tiles; ++t) {
        for (int blk = 0; blk < k_blks; ++blk) {
          uint8_t *bd = dst_d + (static_cast<size_t>(t) * k_blks + blk) * 256;
          uint8_t *bs = dst_s + (static_cast<size_t>(t) * k_blks + blk) * 16;
          for (int lane = 0; lane < 16; ++lane) {
            const size_t row = static_cast<size_t>(t * 16 + lane);
            const uint8_t *rd = src_d + row * src_d_stride + static_cast<size_t>(blk) * 16;
            bs[lane] = src_s[row * src_s_stride + blk];
            for (int kp = 0; kp < 16; ++kp) {
              bd[kp * 16 + lane] = rd[kp];
            }
          }
        }
      }
    };

    std::atomic<int> next_e{0};
    std::vector<std::thread> workers;
    const int nt = std::min(threads_, 16);
    for (int t = 0; t < nt; ++t) {
      workers.emplace_back([&] {
        std::vector<uint8_t> tmp_w1d(w1d_exp);
        std::vector<uint8_t> tmp_w1s(w1s_exp);
        std::vector<uint8_t> tmp_w2d(static_cast<size_t>(latent) * (cfg_.moe_inter / 2));
        std::vector<uint8_t> tmp_w2s(static_cast<size_t>(latent) * (cfg_.moe_inter / 32));
        for (;;) {
          const int e = next_e.fetch_add(1, std::memory_order_relaxed);
          if (e >= E) break;
          const std::string ep = fp + "experts." + std::to_string(e) + ".";
          for (int c = 0; c < nc_; ++c) {
            fds.read_slice(ck, ep + "w1.weight", static_cast<uint64_t>(c) * w1d_exp, tmp_w1d.data(), w1d_exp);
            fds.read_slice(ck, ep + "w1.weight_scale", static_cast<uint64_t>(c) * w1s_exp, tmp_w1s.data(), w1s_exp);
            pack_mxfp4_vnni(tmp_w1d.data(), tmp_w1s.data(),
                            static_cast<size_t>(latent / 2), static_cast<size_t>(latent / 32),
                            moe_inter_l, latent,
                            stage_w1d[c].data() + static_cast<size_t>(e) * w1d_exp,
                            stage_w1s[c].data() + static_cast<size_t>(e) * w1s_exp);
          }
          fds.read_tensor(ck, ep + "w2.weight", tmp_w2d.data(), tmp_w2d.size());
          fds.read_tensor(ck, ep + "w2.weight_scale", tmp_w2s.data(), tmp_w2s.size());
          const size_t full_d_row = static_cast<size_t>(cfg_.moe_inter / 2);
          const size_t half_d_row = static_cast<size_t>(moe_inter_l / 2);
          const size_t full_s_row = static_cast<size_t>(cfg_.moe_inter / 32);
          const size_t half_s_row = static_cast<size_t>(moe_inter_l / 32);
          for (int c = 0; c < nc_; ++c) {
            pack_mxfp4_vnni(tmp_w2d.data() + static_cast<size_t>(c) * half_d_row,
                            tmp_w2s.data() + static_cast<size_t>(c) * half_s_row,
                            full_d_row, full_s_row,
                            latent, moe_inter_l,
                            stage_w2d[c].data() + static_cast<size_t>(e) * w2d_exp,
                            stage_w2s[c].data() + static_cast<size_t>(e) * w2s_exp);
          }
        }
      });
    }
    for (auto &th : workers) th.join();

    for (int c = 0; c < nc_; ++c) {
      auto &q = fab_.compute(static_cast<size_t>(c));
      uint8_t *v_w1d = nullptr, *v_w1s = nullptr, *v_w2d = nullptr, *v_w2s = nullptr;
      if (hot_m > 0) {
        v_w1d = static_cast<uint8_t *>(card_[c]->alloc(fab_, c, static_cast<size_t>(hot_m) * w1d_exp));
        v_w1s = static_cast<uint8_t *>(card_[c]->alloc(fab_, c, static_cast<size_t>(hot_m) * w1s_exp));
        v_w2d = static_cast<uint8_t *>(card_[c]->alloc(fab_, c, static_cast<size_t>(hot_m) * w2d_exp));
        v_w2s = static_cast<uint8_t *>(card_[c]->alloc(fab_, c, static_cast<size_t>(hot_m) * w2s_exp));
        q.memcpy(v_w1d, stage_w1d[c].data(), static_cast<size_t>(hot_m) * w1d_exp);
        q.memcpy(v_w1s, stage_w1s[c].data(), static_cast<size_t>(hot_m) * w1s_exp);
        q.memcpy(v_w2d, stage_w2d[c].data(), static_cast<size_t>(hot_m) * w2d_exp);
        q.memcpy(v_w2s, stage_w2s[c].data(), static_cast<size_t>(hot_m) * w2s_exp);
      }
      uint8_t *h_w1d = nullptr, *h_w1s = nullptr, *h_w2d = nullptr, *h_w2s = nullptr;
      if (cold_m > 0) {
        h_w1d = static_cast<uint8_t *>(card_[c]->alloc_host(fab_, static_cast<size_t>(cold_m) * w1d_exp));
        h_w1s = static_cast<uint8_t *>(card_[c]->alloc_host(fab_, static_cast<size_t>(cold_m) * w1s_exp));
        h_w2d = static_cast<uint8_t *>(card_[c]->alloc_host(fab_, static_cast<size_t>(cold_m) * w2d_exp));
        h_w2s = static_cast<uint8_t *>(card_[c]->alloc_host(fab_, static_cast<size_t>(cold_m) * w2s_exp));
        std::memcpy(h_w1d, stage_w1d[c].data() + static_cast<size_t>(hot_m) * w1d_exp, static_cast<size_t>(cold_m) * w1d_exp);
        std::memcpy(h_w1s, stage_w1s[c].data() + static_cast<size_t>(hot_m) * w1s_exp, static_cast<size_t>(cold_m) * w1s_exp);
        std::memcpy(h_w2d, stage_w2d[c].data() + static_cast<size_t>(hot_m) * w2d_exp, static_cast<size_t>(cold_m) * w2d_exp);
        std::memcpy(h_w2s, stage_w2s[c].data() + static_cast<size_t>(hot_m) * w2s_exp, static_cast<size_t>(cold_m) * w2s_exp);
      }
      std::vector<const uint8_t *> p1d(E), p1s(E), p2d(E), p2s(E);
      for (int e = 0; e < E; ++e) {
        if (e < hot_m) {
          p1d[e] = v_w1d + static_cast<size_t>(e) * w1d_exp;
          p1s[e] = v_w1s + static_cast<size_t>(e) * w1s_exp;
          p2d[e] = v_w2d + static_cast<size_t>(e) * w2d_exp;
          p2s[e] = v_w2s + static_cast<size_t>(e) * w2s_exp;
        } else {
          const size_t ce = static_cast<size_t>(e - hot_m);
          p1d[e] = h_w1d + ce * w1d_exp;
          p1s[e] = h_w1s + ce * w1s_exp;
          p2d[e] = h_w2d + ce * w2d_exp;
          p2s[e] = h_w2s + ce * w2s_exp;
        }
      }
      bind_ptrs(c, v_w1d, v_w1s, v_w2d, v_w2s,
                static_cast<const uint8_t **>(upload(c, p1d.data(), p1d.size() * sizeof(uint8_t *))),
                static_cast<const uint8_t **>(upload(c, p1s.data(), p1s.size() * sizeof(uint8_t *))),
                static_cast<const uint8_t **>(upload(c, p2d.data(), p2d.size() * sizeof(uint8_t *))),
                static_cast<const uint8_t **>(upload(c, p2s.data(), p2s.size() * sizeof(uint8_t *))));
    }
    for (int c = 0; c < nc_; ++c) fab_.compute(static_cast<size_t>(c)).wait();
  };

  int moe_done = 0;
  for (size_t bi = 0; bi < cfg_.blocks.size(); ++bi) {
    const BlockSpec &bs = cfg_.blocks[bi];
    if (!bs.has_ffn || !bs.is_moe) continue;
    const std::string fp = "layers." + std::to_string(bs.ffn_sublayer) + ".";
    load_one_moe_layer(fp, moe_done,
                       [&](int c, uint8_t *w1d, uint8_t *w1s, uint8_t *w2d, uint8_t *w2s,
                           const uint8_t **p1d, const uint8_t **p1s, const uint8_t **p2d, const uint8_t **p2s) {
                         auto &lw = card_[c]->blocks[bi];
                         lw.exp_w1_data = w1d;
                         lw.exp_w1_scale = w1s;
                         lw.exp_w2_data = w2d;
                         lw.exp_w2_scale = w2s;
                         lw.exp_w1_data_ptrs = p1d;
                         lw.exp_w1_scale_ptrs = p1s;
                         lw.exp_w2_data_ptrs = p2d;
                         lw.exp_w2_scale_ptrs = p2s;
                       });
    ++moe_done;
    if (moe_done % 7 == 0 || moe_done == cfg_.n_moe) {
      std::fprintf(stderr, "nemochonk: loaded %d/%d MoE layers (%.1fs)\n",
                   moe_done, n_moe_total, std::chrono::duration<double>(Clock::now() - t_exp0).count());
    }
  }
  if (mtp_loaded_) {
    load_one_moe_layer("mtp_layers.0.", moe_done,
                       [&](int c, uint8_t *w1d, uint8_t *w1s, uint8_t *w2d, uint8_t *w2s,
                           const uint8_t **p1d, const uint8_t **p1s, const uint8_t **p2d, const uint8_t **p2s) {
                         auto &mw = card_[c]->mtp;
                         mw.exp_w1_data = w1d;
                         mw.exp_w1_scale = w1s;
                         mw.exp_w2_data = w2d;
                         mw.exp_w2_scale = w2s;
                         mw.exp_w1_data_ptrs = p1d;
                         mw.exp_w1_scale_ptrs = p1s;
                         mw.exp_w2_data_ptrs = p2d;
                         mw.exp_w2_scale_ptrs = p2s;
                       });
    ++moe_done;
    std::fprintf(stderr, "nemochonk: loaded %d/%d MoE layers incl. MTP (%.1fs)\n",
                 moe_done, n_moe_total, std::chrono::duration<double>(Clock::now() - t_exp0).count());
  }
  stats_.experts_s = std::chrono::duration<double>(Clock::now() - t_exp0).count();
  (void)local_q_dim;
  (void)dense_inter_l;
  (void)shared_inter_l;
}

void Model::alloc_state_and_scratch() {
  const int H = cfg_.hidden;
  const int local_gdp_heads = cfg_.gdp_qk_heads / nc_;
  const int qkv_ch_l = local_gdp_heads * (cfg_.gdp_qk_dim * (1 + cfg_.gdp_householder) + cfg_.gdp_v_dim * cfg_.gdp_householder);
  const int max_rows = std::max(chunk_, 64);
  const int moe_inter_l = cfg_.moe_inter / nc_;
  const int max_dec_rows = std::max(slots_, 16);

  for (int c = 0; c < nc_; ++c) {
    auto &cm = *card_[c];
    auto &q = fab_.compute(static_cast<size_t>(c));

    // GDP states (+ speculative verify snapshots & commit tables when MTP is loaded)
    cm.gdp_conv_state.resize(static_cast<size_t>(cfg_.n_linear));
    cm.gdp_ssm_state.resize(static_cast<size_t>(cfg_.n_linear));
    for (int i = 0; i < cfg_.n_linear; ++i) {
      const size_t cb = static_cast<size_t>(slots_) * 3 * qkv_ch_l * sizeof(bf16);
      const size_t sb = static_cast<size_t>(slots_) * local_gdp_heads * cfg_.gdp_v_dim * cfg_.gdp_qk_dim * sizeof(float);
      cm.gdp_conv_state[static_cast<size_t>(i)] = static_cast<bf16 *>(cm.alloc(fab_, c, cb));
      cm.gdp_ssm_state[static_cast<size_t>(i)] = static_cast<float *>(cm.alloc(fab_, c, sb));
      q.memset(cm.gdp_conv_state[static_cast<size_t>(i)], 0, cb);
      q.memset(cm.gdp_ssm_state[static_cast<size_t>(i)], 0, sb);
    }
    if (mtp_loaded_) {
      cm.gdp_conv_snap.resize(static_cast<size_t>(cfg_.n_linear));
      cm.gdp_ssm_snap.resize(static_cast<size_t>(cfg_.n_linear));
      std::vector<const bf16 *> csnap_h(cfg_.n_linear);
      std::vector<bf16 *> cst_h(cfg_.n_linear);
      std::vector<const float *> ssnap_h(cfg_.n_linear);
      std::vector<float *> sst_h(cfg_.n_linear);
      const size_t csb = static_cast<size_t>(kMaxVerifyRows) * 3 * qkv_ch_l * sizeof(bf16);
      const size_t ssb = static_cast<size_t>(kMaxVerifyRows) * local_gdp_heads * cfg_.gdp_v_dim * cfg_.gdp_qk_dim * sizeof(float);
      for (int i = 0; i < cfg_.n_linear; ++i) {
        cm.gdp_conv_snap[static_cast<size_t>(i)] = static_cast<bf16 *>(cm.alloc(fab_, c, csb));
        cm.gdp_ssm_snap[static_cast<size_t>(i)] = static_cast<float *>(cm.alloc(fab_, c, ssb));
        csnap_h[i] = cm.gdp_conv_snap[static_cast<size_t>(i)];
        cst_h[i] = cm.gdp_conv_state[static_cast<size_t>(i)];
        ssnap_h[i] = cm.gdp_ssm_snap[static_cast<size_t>(i)];
        sst_h[i] = cm.gdp_ssm_state[static_cast<size_t>(i)];
      }
      const size_t ptr_b = static_cast<size_t>(cfg_.n_linear) * sizeof(void *);
      cm.gdp_conv_snap_ptrs = static_cast<const bf16 **>(cm.alloc(fab_, c, ptr_b));
      cm.gdp_conv_state_ptrs = static_cast<bf16 **>(cm.alloc(fab_, c, ptr_b));
      cm.gdp_ssm_snap_ptrs = static_cast<const float **>(cm.alloc(fab_, c, ptr_b));
      cm.gdp_ssm_state_ptrs = static_cast<float **>(cm.alloc(fab_, c, ptr_b));
      q.memcpy(cm.gdp_conv_snap_ptrs, csnap_h.data(), ptr_b);
      q.memcpy(cm.gdp_conv_state_ptrs, cst_h.data(), ptr_b);
      q.memcpy(cm.gdp_ssm_snap_ptrs, ssnap_h.data(), ptr_b);
      q.memcpy(cm.gdp_ssm_state_ptrs, sst_h.data(), ptr_b);
    }

    if (mtp_loaded_) {
      cm.last_h_slots = static_cast<bf16 *>(cm.alloc(fab_, c, static_cast<size_t>(slots_) * H * sizeof(bf16)));
      cm.verify_h = static_cast<bf16 *>(cm.alloc(fab_, c, static_cast<size_t>(kMaxVerifyRows) * H * sizeof(bf16)));
      cm.prefill_h = static_cast<bf16 *>(cm.alloc(fab_, c, static_cast<size_t>(max_rows) * H * sizeof(bf16)));
      cm.mtp_e = static_cast<bf16 *>(cm.alloc(fab_, c, static_cast<size_t>(max_rows) * H * sizeof(bf16)));
      cm.mtp_x = static_cast<bf16 *>(cm.alloc(fab_, c, static_cast<size_t>(max_rows) * H * sizeof(bf16)));
      cm.mtp_h_in = static_cast<bf16 *>(cm.alloc(fab_, c, static_cast<size_t>(kMaxVerifyRows) * H * sizeof(bf16)));
      cm.mtp_h_out = static_cast<bf16 *>(cm.alloc(fab_, c, static_cast<size_t>(kMaxVerifyRows) * H * sizeof(bf16)));
      cm.mtp_h_gather = static_cast<bf16 *>(cm.alloc(fab_, c, static_cast<size_t>(kMaxVerifyRows) * H * sizeof(bf16)));
      cm.mtp_h_chain[0] = static_cast<bf16 *>(cm.alloc(fab_, c, static_cast<size_t>(kMaxVerifyRows) * H * sizeof(bf16)));
      cm.mtp_h_chain[1] = static_cast<bf16 *>(cm.alloc(fab_, c, static_cast<size_t>(kMaxVerifyRows) * H * sizeof(bf16)));
      cm.mtp_tok[0] = static_cast<int32_t *>(cm.alloc(fab_, c, static_cast<size_t>(kMaxVerifyRows) * sizeof(int32_t)));
      cm.mtp_tok[1] = static_cast<int32_t *>(cm.alloc(fab_, c, static_cast<size_t>(kMaxVerifyRows) * sizeof(int32_t)));
      cm.d_draft_out = static_cast<int32_t *>(cm.alloc(fab_, c, static_cast<size_t>(8) * kMaxVerifyRows * sizeof(int32_t)));
      cm.d_seg_slots = static_cast<int32_t *>(cm.alloc(fab_, c, static_cast<size_t>(kMaxVerifyRows) * sizeof(int32_t)));
      cm.d_seg_keep = static_cast<int32_t *>(cm.alloc(fab_, c, static_cast<size_t>(kMaxVerifyRows) * sizeof(int32_t)));
      cm.d_gather_rows = static_cast<int32_t *>(cm.alloc(fab_, c, static_cast<size_t>(kMaxVerifyRows) * sizeof(int32_t)));
      cm.d_seg_recs = static_cast<int32_t *>(cm.alloc(fab_, c, static_cast<size_t>(kMaxVerifyRows) * k::kSegRec * sizeof(int32_t)));
      cm.d_noise = static_cast<k::DraftNoiseRec *>(cm.alloc(fab_, c, static_cast<size_t>(slots_) * sizeof(k::DraftNoiseRec)));
      q.memset(cm.d_noise, 0, static_cast<size_t>(slots_) * sizeof(k::DraftNoiseRec));
    }

    // Scratch buffers
    cm.d_tokens = static_cast<int32_t *>(cm.alloc(fab_, c, static_cast<size_t>(max_rows) * sizeof(int32_t)));
    cm.d_slots = static_cast<int32_t *>(cm.alloc(fab_, c, static_cast<size_t>(max_rows) * sizeof(int32_t)));
    cm.d_kv_pages = static_cast<int32_t *>(cm.alloc(fab_, c, static_cast<size_t>(max_rows) * sizeof(int32_t)));
    cm.d_positions = static_cast<int64_t *>(cm.alloc(fab_, c, static_cast<size_t>(max_rows) * sizeof(int64_t)));
    cm.R = static_cast<bf16 *>(cm.alloc(fab_, c, static_cast<size_t>(max_rows) * cfg_.num_residuals * H * sizeof(bf16)));
    cm.R_part = static_cast<bf16 *>(cm.alloc(fab_, c, part_state_bytes()));
    cm.x_attn = static_cast<bf16 *>(cm.alloc(fab_, c, static_cast<size_t>(max_rows) * H * sizeof(bf16)));
    cm.x_shortcut = static_cast<bf16 *>(cm.alloc(fab_, c, static_cast<size_t>(max_rows) * H * sizeof(bf16)));
    cm.x_ffn = static_cast<bf16 *>(cm.alloc(fab_, c, static_cast<size_t>(max_rows) * H * sizeof(bf16)));
    cm.y_attn = static_cast<bf16 *>(cm.alloc(fab_, c, static_cast<size_t>(max_rows) * H * sizeof(bf16)));
    cm.y_sh = static_cast<bf16 *>(cm.alloc(fab_, c, static_cast<size_t>(max_rows) * H * sizeof(bf16)));
    cm.y_routed = static_cast<bf16 *>(cm.alloc(fab_, c, static_cast<size_t>(max_rows) * H * sizeof(bf16)));
    cm.part_hidden = static_cast<float *>(cm.alloc(fab_, c, static_cast<size_t>(max_rows) * H * sizeof(float)));
    cm.part_latent = static_cast<float *>(cm.alloc(fab_, c, static_cast<size_t>(max_rows) * cfg_.latent_dim * sizeof(float)));
    cm.z_in = static_cast<bf16 *>(cm.alloc(fab_, c, static_cast<size_t>(max_rows) * cfg_.latent_dim * sizeof(bf16)));
    cm.z_out = static_cast<bf16 *>(cm.alloc(fab_, c, static_cast<size_t>(max_rows) * cfg_.latent_dim * sizeof(bf16)));
    cm.part_ffn = static_cast<float *>(cm.alloc(fab_, c, static_cast<size_t>(kFusedSumRows) * (H + cfg_.latent_dim) * sizeof(float)));
    cm.out_ffn = static_cast<bf16 *>(cm.alloc(fab_, c, static_cast<size_t>(kFusedSumRows) * (H + cfg_.latent_dim) * sizeof(bf16)));
    cm.z_norm = static_cast<bf16 *>(cm.alloc(fab_, c, static_cast<size_t>(max_rows) * cfg_.latent_dim * sizeof(bf16)));
    const int qkv_gate_ch_l = qkv_ch_l + local_gdp_heads * cfg_.gdp_v_dim;
    cm.qkv_f32 = static_cast<float *>(cm.alloc(fab_, c, static_cast<size_t>(max_rows) * qkv_gate_ch_l * sizeof(float)));
    cm.qkv_bf16 = static_cast<bf16 *>(cm.alloc(fab_, c, static_cast<size_t>(max_rows) * qkv_ch_l * sizeof(bf16)));
    cm.gate_f32 = static_cast<float *>(cm.alloc(fab_, c, static_cast<size_t>(max_rows) * 768 * sizeof(float)));
    cm.decay_beta_f32 = static_cast<float *>(cm.alloc(fab_, c, static_cast<size_t>(max_rows) * 256 * sizeof(float)));
    cm.dsa_v_f32 = static_cast<float *>(cm.alloc(fab_, c, static_cast<size_t>(max_rows) * cfg_.head_dim * sizeof(float)));
    cm.gdp_o = static_cast<bf16 *>(cm.alloc(fab_, c, static_cast<size_t>(max_rows) * (cfg_.q_heads / nc_ * cfg_.head_dim) * sizeof(bf16)));
    cm.gdp_o_normed = static_cast<bf16 *>(cm.alloc(fab_, c, static_cast<size_t>(max_rows) * 768 * sizeof(bf16)));
    cm.idx_q_in = static_cast<bf16 *>(cm.alloc(fab_, c, static_cast<size_t>(max_rows) * H * sizeof(bf16)));
    cm.idx_q_f32 = static_cast<float *>(cm.alloc(fab_, c, static_cast<size_t>(max_rows) * cfg_.dsa_idx_heads * cfg_.dsa_idx_dim * sizeof(float)));
    cm.idx_k_f32 = static_cast<float *>(cm.alloc(fab_, c, static_cast<size_t>(max_rows) * cfg_.dsa_idx_dim * sizeof(float)));
    cm.idx_k_bf16 = static_cast<bf16 *>(cm.alloc(fab_, c, static_cast<size_t>(max_rows) * cfg_.dsa_idx_dim * sizeof(bf16)));
    cm.idx_w_f32 = static_cast<float *>(cm.alloc(fab_, c, static_cast<size_t>(max_rows) * 16 * sizeof(float)));
    cm.idx_work = static_cast<SelectionRow *>(cm.alloc(fab_, c, kIdxRows * sizeof(SelectionRow)));
    cm.gdp_coef = static_cast<float *>(cm.alloc(fab_, c, static_cast<size_t>(max_rows) * local_gdp_heads * 8 * sizeof(float)));
    if (kv_int8_) {
      cm.idx_q_pack = static_cast<bf16 *>(cm.alloc(fab_, c, static_cast<size_t>(kIdxRows) * 512 * sizeof(bf16)));
      cm.attn_rows = {.q = static_cast<bf16 *>(cm.alloc(fab_, c, static_cast<size_t>(kAttnBatch) * 4096 * sizeof(bf16))),
                      .s = static_cast<float *>(cm.alloc(fab_, c, static_cast<size_t>(kAttnBatch) * 8 * 2048 * sizeof(float))),
                      .max = static_cast<float *>(cm.alloc(fab_, c, static_cast<size_t>(kAttnBatch) * 64 * 8 * sizeof(float))),
                      .sum = static_cast<float *>(cm.alloc(fab_, c, static_cast<size_t>(kAttnBatch) * 8 * 8 * sizeof(float)))};
    }
    if (kv_int8_ && cap_ > cfg_.dsa_topk && cfg_.dsa_topk == 2048)
      cm.mqa_work = static_cast<MqaRow *>(cm.alloc(fab_, c, kMqaBatch * cfg_.dsa_topk * sizeof(MqaRow)));
    cm.idx_topk = static_cast<int32_t *>(cm.alloc(fab_, c, static_cast<size_t>(max_rows) * cfg_.dsa_topk * sizeof(int32_t)));
    cm.router_logits = static_cast<float *>(cm.alloc(fab_, c, static_cast<size_t>(max_rows) * cfg_.num_experts * sizeof(float)));
    cm.topk_ids = static_cast<int32_t *>(cm.alloc(fab_, c, static_cast<size_t>(max_rows) * cfg_.topk * sizeof(int32_t)));
    cm.topk_weights = static_cast<float *>(cm.alloc(fab_, c, static_cast<size_t>(max_rows) * cfg_.topk * sizeof(float)));
    cm.moe_h = static_cast<bf16 *>(cm.alloc(fab_, c, static_cast<size_t>(kDecodeMoeRows) * cfg_.topk * moe_inter_l * sizeof(bf16)));
    {
      const size_t max_tiles = static_cast<size_t>(moe_max_tiles(max_rows, cfg_.topk, cfg_.num_experts));
      const size_t max_blocks = static_cast<size_t>(moe_max_blocks(max_rows, cfg_.topk, cfg_.num_experts));
      cm.moe_tiles.num_tiles = static_cast<int32_t *>(cm.alloc(fab_, c, 2 * sizeof(int32_t)));
      cm.moe_tiles.tile_exp = static_cast<int32_t *>(cm.alloc(fab_, c, max_tiles * sizeof(int32_t)));
      cm.moe_tiles.tile_cnt = static_cast<int32_t *>(cm.alloc(fab_, c, max_tiles * sizeof(int32_t)));
      cm.moe_tiles.tile_r = static_cast<int32_t *>(cm.alloc(fab_, c, max_tiles * 8 * sizeof(int32_t)));
      cm.moe_tiles.tile_k = static_cast<int32_t *>(cm.alloc(fab_, c, max_tiles * 8 * sizeof(int32_t)));
      cm.moe_tiles.blocks = static_cast<int32_t *>(cm.alloc(fab_, c, max_blocks * 4 * sizeof(int32_t)));
      cm.moe_tiles.z_pack = static_cast<bf16 *>(cm.alloc(fab_, c, max_tiles * 8 * cfg_.latent_dim * sizeof(bf16)));
      cm.moe_tiles.h_pack = static_cast<bf16 *>(cm.alloc(fab_, c, max_tiles * 8 * moe_inter_l * sizeof(bf16)));
      cm.moe_tiles.z_exp = static_cast<float *>(
          cm.alloc(fab_, c, static_cast<size_t>(max_rows) * cfg_.topk * cfg_.latent_dim * sizeof(float)));
    }

    // Head & pick buffers
    const size_t pick_words = nc_ == kMaxCards ? k::kPickWireWords4 : k::kPickWireWords;
    cm.logits_f32 = static_cast<float *>(cm.alloc(fab_, c, static_cast<size_t>(max_dec_rows) * cm.vocab_local * sizeof(float)));
    cm.pick_scratch = cm.alloc(fab_, c, k::pick_scratch_bytes(cm.vocab_local));
    cm.d_picks = static_cast<int32_t *>(cm.alloc(fab_, c, static_cast<size_t>(k::kPickMaxRows) * sizeof(int32_t)));
    cm.pick_inbox = static_cast<uint32_t *>(cm.alloc_mail(fab_, c, pick_words * sizeof(uint32_t)));
    cm.pick_step = static_cast<int32_t *>(cm.alloc(fab_, c, sizeof(int32_t)));
    cm.pick_err = static_cast<uint32_t *>(cm.alloc(fab_, c, sizeof(uint32_t)));
    q.memset(cm.pick_inbox, 0xFF, pick_words * sizeof(uint32_t));
    q.memset(cm.pick_step, 0, sizeof(int32_t));
    q.memset(cm.pick_err, 0, sizeof(uint32_t));

    // All-reduce mailboxes
    const size_t w_words = k::pair_wire_words(H + cfg_.latent_dim, nc_);
    cm.wire_inbox = static_cast<uint32_t *>(cm.alloc_mail(fab_, c, w_words * sizeof(uint32_t)));
    cm.wire_err = static_cast<uint32_t *>(cm.alloc(fab_, c, sizeof(uint32_t)));
    k::pair_wire_init(q, H + cfg_.latent_dim, cm.wire_inbox, nc_);
    // A slot's address depends on the sum's width, so sums of another width take their own inbox: in one inbox, a sum
    // could write over the rows of the sum before it.
    cm.ffn_wire_inbox = static_cast<uint32_t *>(cm.alloc_mail(fab_, c, w_words * sizeof(uint32_t)));
    k::pair_wire_init(q, H + cfg_.latent_dim, cm.ffn_wire_inbox, nc_);
    q.memset(cm.wire_err, 0, sizeof(uint32_t));

    const size_t rw_words = k::pair_rows_wire_words(max_rows, H, nc_);
    cm.rows_wire_inbox = static_cast<uint32_t *>(cm.alloc_mail(fab_, c, rw_words * sizeof(uint32_t)));
    cm.rows_wire_err = static_cast<uint32_t *>(cm.alloc(fab_, c, sizeof(uint32_t)));
    k::pair_rows_wire_init(q, max_rows, H, cm.rows_wire_inbox, nc_);
    q.memset(cm.rows_wire_err, 0, sizeof(uint32_t));

    // DMA split-copy prefill all-reduce (rows >= 64) + W8A8 prefill GEMM scratch
    const size_t sp_recv_elems = k::pair_split_recv_elems(max_rows, H, nc_, c);
    cm.split_recv = static_cast<float *>(cm.alloc(fab_, c, sp_recv_elems * sizeof(float)));
    cm.split_stage = static_cast<bf16 *>(cm.alloc(fab_, c, k::pair_split_stage_elems(max_rows, H, nc_, c) * sizeof(bf16)));
    // Use a separate flag line so the index exchange cannot overtake an
    // outstanding mixer reduction on the peer.
    cm.index_flags = static_cast<uint32_t *>(cm.alloc_mail(fab_, c, k::kPairSplitFlagBytes));
    q.memset(cm.index_flags, 0, k::kPairSplitFlagBytes);
    cm.decode_index_flags = static_cast<uint32_t *>(cm.alloc_mail(fab_, c, k::kPairSplitFlagBytes));
    q.memset(cm.decode_index_flags, 0, k::kPairSplitFlagBytes);
    cm.split_flags = static_cast<uint32_t *>(cm.alloc_mail(fab_, c, k::kPairSplitFlagBytes));
    cm.split_err = static_cast<uint32_t *>(cm.alloc(fab_, c, sizeof(uint32_t)));
    q.memset(cm.split_flags, 0, k::kPairSplitFlagBytes);
    q.memset(cm.split_err, 0, sizeof(uint32_t));
    auto *seq_tab = static_cast<uint32_t *>(cm.alloc(fab_, c, k::kPairSplitSeqTabBytes));
    k::pair_split_seq_tab_init(q, seq_tab);
    cm.split.seq_tab = seq_tab;
    cm.side.emplace(fab_.card_context(static_cast<size_t>(c)), fab_.device(static_cast<size_t>(c)), Fabric::queue_props(fab_.profiling()));

    const int max_k = std::max(H, cfg_.dense_inter / nc_);
    cm.pf_a8.q = static_cast<int8_t *>(cm.alloc(fab_, c, static_cast<size_t>(max_rows) * max_k));
    cm.pf_a8.s = static_cast<float *>(cm.alloc(fab_, c, k::pf_a8_scales(max_rows, max_k) * sizeof(float)));
    cm.pf_a8.row = true;
  }

  // Host-pinned step/prefill metadata (ping-pong buffers + event tracking so async H2D copies never race)
  for (int i = 0; i < 2; ++i) {
    h_prefill_tokens_[i] = static_cast<int32_t *>(fab_.alloc_host(static_cast<size_t>(max_rows) * sizeof(int32_t)));
    h_mtp_tokens_[i] = static_cast<int32_t *>(fab_.alloc_host(static_cast<size_t>(max_rows) * sizeof(int32_t)));
  }
  h_tokens_ = static_cast<int32_t *>(fab_.alloc_host(static_cast<size_t>(max_rows) * sizeof(int32_t)));
  h_slots_ = static_cast<int32_t *>(fab_.alloc_host(static_cast<size_t>(max_rows) * sizeof(int32_t)));
  h_kv_pages_ = static_cast<int32_t *>(fab_.alloc_host(static_cast<size_t>(max_rows) * sizeof(int32_t)));
  h_positions_ = static_cast<int64_t *>(fab_.alloc_host(static_cast<size_t>(max_rows) * sizeof(int64_t)));
  h_seg_slots_ = static_cast<int32_t *>(fab_.alloc_host(static_cast<size_t>(kMaxVerifyRows) * sizeof(int32_t)));
  h_seg_keep_ = static_cast<int32_t *>(fab_.alloc_host(static_cast<size_t>(kMaxVerifyRows) * sizeof(int32_t)));
  h_gather_rows_ = static_cast<int32_t *>(fab_.alloc_host(static_cast<size_t>(kMaxVerifyRows) * sizeof(int32_t)));
  h_lm_gather_ = static_cast<int32_t *>(fab_.alloc_host(static_cast<size_t>(kMaxVerifyRows) * sizeof(int32_t)));
  h_slots_chain_ = static_cast<int32_t *>(fab_.alloc_host(static_cast<size_t>(kMaxVerifyRows) * sizeof(int32_t)));
  h_kv_pages_chain_ = static_cast<int32_t *>(fab_.alloc_host(static_cast<size_t>(kMaxVerifyRows) * sizeof(int32_t)));
  h_positions_chain_ = static_cast<int64_t *>(fab_.alloc_host(static_cast<size_t>(8) * kMaxVerifyRows * sizeof(int64_t)));
  h_seg_recs_ = static_cast<int32_t *>(fab_.alloc_host(static_cast<size_t>(kMaxVerifyRows) * k::kSegRec * sizeof(int32_t)));
  std::memset(h_seg_recs_, 0, static_cast<size_t>(kMaxVerifyRows) * k::kSegRec * sizeof(int32_t));
  h_noise_ = static_cast<k::DraftNoiseRec *>(fab_.alloc_host(static_cast<size_t>(slots_) * sizeof(k::DraftNoiseRec)));
  std::memset(h_noise_, 0, static_cast<size_t>(slots_) * sizeof(k::DraftNoiseRec));
  h_logits_ = static_cast<float *>(fab_.alloc_host(static_cast<size_t>(max_dec_rows) * static_cast<size_t>(cfg_.vocab) * sizeof(float)));
  cands_ = std::make_unique<arch::HeadCands>(fab_, card_[0]->vocab_local, max_dec_rows);

  link_cards(max_rows);

  // Prefix-cache snapshot sizing (lazy pinned host allocation on first snap_save).
  const size_t conv_bytes = static_cast<size_t>(cfg_.n_linear) * 3 * qkv_ch_l * sizeof(bf16);
  const size_t ssm_bytes = static_cast<size_t>(cfg_.n_linear) * local_gdp_heads * cfg_.gdp_v_dim * cfg_.gdp_qk_dim * sizeof(float);
  const size_t mtp_h_bytes = mtp_loaded_ ? (static_cast<size_t>(H) * sizeof(bf16)) : 0;
  snap_card_bytes_ = conv_bytes + ssm_bytes + mtp_h_bytes;
  if (snap_gib_ > 0.0 && snap_card_bytes_ > 0) {
    const double total_one = static_cast<double>(nc_) * static_cast<double>(snap_card_bytes_);
    const int cap = static_cast<int>(std::floor((snap_gib_ * 1073741824.0) / total_one));
    snap_cap_ = std::clamp(cap, 0, 512);
    snaps_.resize(static_cast<size_t>(snap_cap_));
  }
}

// The KV pool, after every other buffer but the experts': by itself it takes what they leave.
void Model::alloc_kv(const l0::Loader &loader, size_t expert_bytes) {
  const size_t elem = kv_int8_ ? 1 : sizeof(bf16), scale = kv_int8_ ? sizeof(float) : 0;
  const size_t key = static_cast<size_t>(cfg_.head_dim) * elem, idx = static_cast<size_t>(cfg_.dsa_idx_dim) * elem;
  const size_t layers = static_cast<size_t>(cfg_.n_attn) + (mtp_loaded_ ? 1 : 0), row = layers * (2 * key + idx + 3 * scale);
  const int64_t whole = slots_ * cap_, one = std::min<int64_t>(whole, cap_);
  int64_t tokens = std::clamp<int64_t>(kv_pool_opt_, one, whole);
  if (kv_pool_opt_ < 0) {
    size_t room = std::numeric_limits<size_t>::max();
    for (int c = 0; c < nc_; ++c)
      if (const auto vs = l0::vram_state(loader.info(fab_.rank_index(static_cast<size_t>(c)))); vs.ok) room = std::min(room, vs.free);
    room -= std::min(room, expert_bytes + kKvStage + layers * (kv_int8_ ? 6 : 3) * (size_t{2} << 20));  // each buffer ends in a part of a 2 MiB page
    tokens = std::clamp<int64_t>(static_cast<int64_t>(std::min<size_t>(room / row, static_cast<size_t>(whole))), one, whole);
  }
  const int64_t pages = (tokens + KvExtents::kPage - 1) / KvExtents::kPage;
  kv_ = KvExtents(slots_, pages);
  if (store_) side_copy_ = std::make_unique<SideCopy>(fab_), pins_ = std::make_unique<KvPins>(slots_);
  const size_t rows = static_cast<size_t>(pages * KvExtents::kPage);
  std::fprintf(stderr, "nemochonk: KV pool of %zu tokens (%.2f GiB per card), at most %lld for one request\n", rows,
               static_cast<double>(rows * row) / 1073741824.0, static_cast<long long>(cap_));
  for (int c = 0; c < nc_; ++c) {
    CardMem &cm = *card_[c];
    cm.kv_stage = static_cast<uint8_t *>(cm.alloc(fab_, c, kKvStage));
    const auto buf = [&](size_t row_bytes, bool mtp) {
      auto *at = static_cast<uint8_t *>(cm.alloc(fab_, c, rows * row_bytes));
      kv_bufs_[static_cast<size_t>(c)].push_back({at, row_bytes, mtp});
      return at;
    };
    const auto layer = [&](bool mtp, auto &&i8, auto &&b16) {
      if (kv_int8_) {
        int8_t *k = reinterpret_cast<int8_t *>(buf(key, mtp)), *v = reinterpret_cast<int8_t *>(buf(key, mtp)), *x = reinterpret_cast<int8_t *>(buf(idx, mtp));
        float *ks = reinterpret_cast<float *>(buf(scale, mtp)), *vs = reinterpret_cast<float *>(buf(scale, mtp)), *xs = reinterpret_cast<float *>(buf(scale, mtp));
        i8(k, ks, v, vs, x, xs);
      } else {
        bf16 *k = reinterpret_cast<bf16 *>(buf(key, mtp)), *v = reinterpret_cast<bf16 *>(buf(key, mtp)), *x = reinterpret_cast<bf16 *>(buf(idx, mtp));
        b16(k, v, x);
      }
    };
    for (int i = 0; i < cfg_.n_attn; ++i)
      layer(false,
            [&](int8_t *k, float *ks, int8_t *v, float *vs, int8_t *x, float *xs) {
              cm.dsa_k_cache_i8.push_back(k), cm.dsa_k_scale.push_back(ks), cm.dsa_v_cache_i8.push_back(v), cm.dsa_v_scale.push_back(vs);
              cm.dsa_idx_k_cache_i8.push_back(x), cm.dsa_idx_k_scale.push_back(xs);
            },
            [&](bf16 *k, bf16 *v, bf16 *x) { cm.dsa_k_cache.push_back(k), cm.dsa_v_cache.push_back(v), cm.dsa_idx_k_cache.push_back(x); });
    if (mtp_loaded_)
      layer(true,
            [&](int8_t *k, float *ks, int8_t *v, float *vs, int8_t *x, float *xs) {
              cm.mtp_k_cache_i8 = k, cm.mtp_k_scale = ks, cm.mtp_v_cache_i8 = v, cm.mtp_v_scale = vs;
              cm.mtp_idx_k_cache_i8 = x, cm.mtp_idx_k_scale = xs;
            },
            [&](bf16 *k, bf16 *v, bf16 *x) { cm.mtp_k_cache = k, cm.mtp_v_cache = v, cm.mtp_idx_k_cache = x; });
  }
}

bool Model::kv_reserve(int slot, int64_t tokens) {
  const auto moves = kv_.reserve(slot, (std::min(tokens, cap_) + KvExtents::kPage - 1) / KvExtents::kPage);
  if (!moves) return false;
  kv_moves_ += static_cast<int64_t>(moves->size());
  if (!pins_) return kv_move(*moves), true;
  pins_->follow(kv_, *moves, [&] {
    kv_move(*moves);
    return side_copy_->fence();
  });
  return true;
}

void Model::kv_move(const std::vector<KvExtents::Move> &moves) {
  for (const KvExtents::Move &m : moves)
    for (int c = 0; c < nc_; ++c) {
      auto &q = fab_.compute(static_cast<size_t>(c));  // in order: after the steps that wrote the rows, before the next one
      for (const KvBuf &b : kv_bufs_[static_cast<size_t>(c)]) {
        const size_t page = static_cast<size_t>(KvExtents::kPage) * b.row_bytes, bytes = static_cast<size_t>(m.pages) * page;
        const size_t gap = static_cast<size_t>(std::abs(m.to - m.from)) * page;
        uint8_t *src = b.at + static_cast<size_t>(m.from) * page, *dst = b.at + static_cast<size_t>(m.to) * page;
        const bool staged = gap < std::min(bytes, kKvStage);
        const size_t part = staged ? kKvStage : std::min(bytes, gap);  // parts that do not overlap themselves
        for (size_t done = 0; done < bytes; done += part) {
          const size_t n = std::min(part, bytes - done), at = m.to < m.from ? done : bytes - done - n;
          if (staged) q.memcpy(card_[c]->kv_stage, src + at, n);
          q.memcpy(dst + at, staged ? card_[c]->kv_stage : src + at, n);
        }
      }
    }
}

// Each card's wires, once every card's buffers exist: a null peer inbox would fault the device.
void Model::link_cards(int max_rows) {
  const int H = cfg_.hidden;
  const bool quad = nc_ == k::kWireCardsMax;
  k::WireQuad wq, fq, rq;
  for (int c = 0; c < nc_ && quad; ++c)
    wq.inbox[static_cast<size_t>(c)] = card_[c]->wire_inbox, fq.inbox[static_cast<size_t>(c)] = card_[c]->ffn_wire_inbox,
    rq.inbox[static_cast<size_t>(c)] = card_[c]->rows_wire_inbox;
  for (int c = 0; c < nc_; ++c) {
    const int p = c ^ 1;
    auto &cm = *card_[c];
    cm.pick_wire = {cm.pick_inbox, card_[p]->pick_inbox, cm.pick_step, cm.pick_err};
    if (quad) cm.pick_wire.peer2_inbox = card_[c ^ 2]->pick_inbox;
    cm.wire = {cm.wire_inbox, card_[p]->wire_inbox, cm.wire_err};
    cm.wire.bf16 = wire_bf16_;
    cm.ffn_wire = {cm.ffn_wire_inbox, card_[p]->ffn_wire_inbox, cm.wire_err};
    cm.ffn_wire.bf16 = wire_bf16_;
    cm.rows_wire = {cm.rows_wire_inbox, card_[p]->rows_wire_inbox, cm.rows_wire_err, max_rows, H};
    cm.rows_wire.bf16 = wire_bf16_;
    if (quad) {
      wq.card = fq.card = rq.card = c;
      cm.wire.quad = wq;
      cm.ffn_wire.quad = fq;
      cm.rows_wire.quad = rq;
    }
    k::PairSplit &sp = cm.split;
    sp.recv = cm.split_recv;
    sp.flags = cm.split_flags;
    sp.peer_recv = card_[p]->split_recv;
    sp.peer_flags = card_[p]->split_flags;
    sp.error = cm.split_err;
    sp.rows_max = max_rows;
    sp.n_max = H;
    sp.bf16 = wire_bf16_;
    sp.stage = cm.split_stage;
    sp.cards = nc_;
    sp.card = c;
    for (int d = 0; d < nc_; ++d) sp.recv_of[d] = card_[d]->split_recv, sp.flags_of[d] = card_[d]->split_flags;
    void *peer_bufs[6] = {cm.idx_topk, cm.split_recv, cm.y_attn, cm.y_sh, cm.z_out, mtp_loaded_ ? cm.mtp_x : cm.y_attn};
    fab_.ready_for_peer_copies(static_cast<size_t>(c), peer_bufs);
  }
}

sycl::event Model::gemm_card_ev(int c, int rows, const bf16 *x, const k::DenseWeights &w, float *y_f32, bf16 *y_b16) {
  auto &q = fab_.compute(static_cast<size_t>(c));
  if (rows <= 16 && y_f32 != nullptr && y_b16 == nullptr) {
    return k::dense_gemm(q, rows, x, w, y_f32);
  } else {
    const k::PfA8 *a8 = (rows >= 64 && w.kind == k::DenseKind::i8 && (w.k % 32) == 0) ? &card_[c]->pf_a8 : nullptr;
    return k::pf_dense(q, rows, w, x, w.k, k::PfOut{y_f32, y_b16, w.n}, a8);
  }
}

void Model::gemm_card(int c, int rows, const bf16 *x, const k::DenseWeights &w, float *y_f32, bf16 *y_b16) {
  const auto ev = gemm_card_ev(c, rows, x, w, y_f32, y_b16);
  if (c == 0) prof_rec(kProfMtpGemm, ev);  // the drafter's GEMMs: the trunk calls gemm_card_ev
}

struct Model::SplitSum {
  sycl::queue *q[kMaxCards] = {}, *side[kMaxCards] = {};
  const float *part[kMaxCards] = {};
  bf16 *out[kMaxCards] = {};
  k::PairSplit sp[kMaxCards];
  int rows = 0, n = 0;
  uint32_t seq = 0;
};

Model::SplitSum Model::split_sum(int rows, int n, float *CardMem::*part, bf16 *CardMem::*out) {
  split_seq_ = k::pair_split_next_seq(split_seq_);
  SplitSum s;
  s.rows = rows, s.n = n, s.seq = split_seq_;
  for (int c = 0; c < nc_; ++c) {
    CardMem &cm = *card_[c];
    s.q[c] = &fab_.compute(static_cast<size_t>(c)), s.side[c] = &*cm.side;
    s.part[c] = cm.*part, s.out[c] = cm.*out, s.sp[c] = cm.split;
  }
  return s;
}

// Before a graph is recorded: the queues are empty, and each card has room for it. The KV pool takes the memory that the
// weights leave, and mixed traffic can record hundreds of graphs, so all of them go when little is left.
void Model::graph_room() {
  for (int c = 0; c < nc_; ++c) fab_.compute(static_cast<size_t>(c)).wait();
  static const double room = util::env_real_or("XEN_GRAPH_ROOM_MIB", 128.0);
  double lo = std::numeric_limits<double>::max();
  for (int c = 0; c < nc_; ++c)
    if (const auto vs = l0::vram_state(loader_.info(fab_.rank_index(static_cast<size_t>(c)))); vs.ok)
      lo = std::min(lo, static_cast<double>(vs.free) / 1048576.0);
  if (lo >= room) return;
  if (!graphs_->dropped++)
    std::fprintf(stderr, "nemochonk: step graphs: %.0f MiB free on the tighter card (< %.0f, XEN_GRAPH_ROOM_MIB): the recorded graphs start again\n", lo, room);
  graphs_->map.clear(), graphs_->verify_map.clear(), graphs_->accept_map.clear();
}

sycl::event Model::all_reduce(int rows, int n, float *CardMem::*part, bf16 *CardMem::*out) {
  if (rows >= k::kPairSplitMinRows) {
    const SplitSum s = split_sum(rows, n, part, out);
    return k::pair_split_rows(s.q, rows, n, s.part, s.out, s.sp, s.seq).done[0];
  }
  sycl::event ev0;
  int &parity = rows <= 8 ? wire_parity_ : rows_wire_parity_;
  const int par = parity;
  parity ^= 1;
  for (int c = 0; c < nc_; ++c) {
    CardMem &cm = *card_[c];
    auto &q = fab_.compute(static_cast<size_t>(c));
    const auto ev = rows <= 8 ? k::pair_reduce(q, rows, n, cm.*part, n == cfg_.hidden ? &cm.wire : &cm.ffn_wire, par, cm.*out)
                              : k::pair_reduce_rows(q, rows, n, cm.*part, &cm.rows_wire, par, cm.*out);
    if (c == 0) ev0 = ev;
  }
  return ev0;
}

void Model::wait_meta_evs() {
  for (auto &ev : h_meta_evs_) ev.wait();
  h_meta_evs_.clear();
}

void Model::begin_sequence(int slot) {
  if (slot < 0 || slot >= slots_) throw std::out_of_range("nemochonk: bad slot");
  pos_[static_cast<size_t>(slot)] = 0;
  mtp_needs_prev_[static_cast<size_t>(slot)] = false;
  if (h_noise_) {
    wait_meta_evs();
    h_noise_[slot] = {};
    noise_any_ = false;
    for (int s = 0; s < slots_; ++s) noise_any_ |= (h_noise_[s].inv_t > 0.0f);
  }
  const int local_gdp_heads = cfg_.gdp_qk_heads / nc_;
  const int qkv_ch_l = local_gdp_heads * (cfg_.gdp_qk_dim * (1 + cfg_.gdp_householder) + cfg_.gdp_v_dim * cfg_.gdp_householder);
  const size_t cb = static_cast<size_t>(3) * qkv_ch_l * sizeof(bf16);
  const size_t sb = static_cast<size_t>(local_gdp_heads) * cfg_.gdp_v_dim * cfg_.gdp_qk_dim * sizeof(float);
  for (int c = 0; c < nc_; ++c) {
    auto &q = fab_.compute(static_cast<size_t>(c));
    for (int i = 0; i < cfg_.n_linear; ++i) {
      q.memset(card_[c]->gdp_conv_state[static_cast<size_t>(i)] + static_cast<size_t>(slot) * 3 * qkv_ch_l, 0, cb);
      q.memset(card_[c]->gdp_ssm_state[static_cast<size_t>(i)] +
                   static_cast<size_t>(slot) * local_gdp_heads * cfg_.gdp_v_dim * cfg_.gdp_qk_dim,
               0, sb);
    }
  }
}

// Each card has the same indexer inputs but consumes different attention
// heads. Copy only the selected positions for its contiguous slice of rows.
void Model::exchange_index_rows(int rows, bool decode) {
  if (!decode) index_seq_ = k::pair_split_next_seq(index_seq_);
  const uint32_t seq = decode ? 1 : index_seq_;
  void *buffers[kMaxCards] = {};
  uint32_t *flags[kMaxCards] = {};
  for (int c = 0; c < nc_; ++c) buffers[c] = card_[c]->idx_topk, flags[c] = decode ? card_[c]->decode_index_flags : card_[c]->index_flags;
  const k::SplitShare sets[] = {{buffers, static_cast<size_t>(cfg_.dsa_topk) * sizeof(int32_t)}};
  k::PairSplit sp[kMaxCards];
  for (int c = 0; c < nc_; ++c) {
    sp[c] = card_[c]->split;
    sp[c].flags = flags[c];
    sp[c].peer_flags = flags[c ^ 1];
    std::copy_n(flags, nc_, sp[c].flags_of);
    k::pair_split_share(fab_.compute(static_cast<size_t>(c)), nullptr, c, rows, sets, sp[c], seq);
  }
  for (int c = 0; c < nc_; ++c) {
    auto &q = fab_.compute(static_cast<size_t>(c));
    const auto ev = k::pair_split_wait(q, sp[c], seq);
    if (c == 0) prof_rec(kProfDsaShare, ev);
    // Replayed graphs reuse their captured tag. Consume it (a line per source card) before the
    // attention output all-reduce, which gates the other cards' next write.
    if (decode) q.memset(flags[c] + k::kPairSplitOutWord, 0, (nc_ == 2 ? 4 : 4 * static_cast<size_t>(nc_)) * sizeof(uint32_t));
  }
}

// The index's score rows, from the first context past dsa_topk on. Not while a command_graph records.
void Model::ensure_index_scores() {
  if (card_[0]->idx_scores) return;
  for (int c = 0; c < nc_; ++c)
    card_[c]->idx_scores = static_cast<float *>(card_[c]->alloc(fab_, c, static_cast<size_t>(kIdxScoreBatch) * static_cast<size_t>(cap_) * sizeof(float)));
}

// The routed experts of card c's rows (cm.z_in, topk_ids, topk_weights) into out (more than kDecodeMoeRows rows:
// cm.part_latent): W1's event, the last one's.
std::pair<sycl::event, sycl::event> Model::run_experts(int c, int rows, const uint8_t *const *w1_data, const uint8_t *const *w1_scale,
                                                       const uint8_t *const *w2_data, const uint8_t *const *w2_scale, float *out) {
  auto &q = fab_.compute(static_cast<size_t>(c));
  auto &cm = *card_[c];
  const int inter = cfg_.moe_inter / nc_, latent = cfg_.latent_dim, topk = cfg_.topk, experts = cfg_.num_experts;
  const float clamp_scale = static_cast<float>(cfg_.clamp_scale);
  if (rows <= kDecodeMoeRows) {
    const auto e1 = moe_mxfp4_w1_act(q, rows, topk, inter, latent, clamp_scale, cm.z_in, cm.topk_ids, w1_data, w1_scale, cm.moe_h);
    return {e1, moe_mxfp4_w2_accum(q, rows, topk, inter, latent, cm.moe_h, cm.topk_ids, cm.topk_weights, w2_data, w2_scale, out)};
  }
  pack_experts(c, rows);
  const auto e1 = moe_w1_rows(q, moe_max_blocks(rows, topk, experts), inter, latent, clamp_scale, w1_data, w1_scale, cm.moe_tiles);
  return {e1, sum_experts(c, rows, w2_data, w2_scale)};
}

// The prompt kernels around W1: the rows packed per expert; then W2 and the sum of a row's routes (W2's event).
void Model::pack_experts(int c, int rows) {
  auto &q = fab_.compute(static_cast<size_t>(c));
  auto &cm = *card_[c];
  const auto e1 = moe_build_tiles(q, rows, cfg_.topk, cfg_.num_experts, cm.topk_ids, cm.moe_tiles);
  const auto e2 = moe_pack_rows(q, moe_max_tiles(rows, cfg_.topk, cfg_.num_experts), cfg_.latent_dim, cm.z_in, cm.moe_tiles);
  if (c == 0) prof_rec(kProfMoePack, e1), prof_rec(kProfMoePack, e2);
}
sycl::event Model::sum_experts(int c, int rows, const uint8_t *const *w2_data, const uint8_t *const *w2_scale) {
  auto &q = fab_.compute(static_cast<size_t>(c));
  auto &cm = *card_[c];
  const auto ev = moe_w2_rows(q, moe_max_blocks(rows, cfg_.topk, cfg_.num_experts), cfg_.topk, cfg_.moe_inter / nc_, cfg_.latent_dim,
                              cm.topk_weights, w2_data, w2_scale, cm.moe_tiles);
  const auto es = moe_sum_routes(q, rows, cfg_.topk, cfg_.latent_dim, cm.moe_tiles.z_exp, cm.part_latent);
  if (c == 0) prof_rec(kProfMoePack, es);
  return ev;
}

void Model::route_experts(int c, int rows, const LayerWeights &lw) {
  auto &q = fab_.compute(static_cast<size_t>(c));
  auto &cm = *card_[c];
  const auto e1 = gemm_card_ev(c, rows, cm.x_shortcut, lw.router_gate, cm.router_logits);
  const auto e2 = gemm_card_ev(c, rows, cm.x_shortcut, lw.routed_down, cm.part_latent);
  const auto e3 = moe_route_sigmoid(q, rows, cfg_.num_experts, cfg_.topk, static_cast<float>(cfg_.routed_scale), cm.router_logits, lw.router_bias,
                                    cm.topk_ids, cm.topk_weights, cm.part_latent, cm.z_in, cfg_.latent_dim);
  if (c == 0) prof_rec(kProfMoeRouter, e1), prof_rec(kProfMoeRouter, e2), prof_rec(kProfMoeRouter, e3);
}

void Model::write_mixer_read_ffn(int c, int rows, const LayerWeights &lw) {
  auto &q = fab_.compute(static_cast<size_t>(c));
  auto &cm = *card_[c];
  const auto e1 = wide_write(q, rows, cfg_.hidden, cfg_.num_residuals, cm.R, cm.y_attn, nullptr, lw.attn_write, lw.attn_ret, static_cast<float>(cfg_.max_forget));
  const auto e2 = wide_read_rmsnorm(q, rows, cfg_.hidden, cfg_.num_residuals, cm.R, lw.ffn_read, lw.ffn_norm, static_cast<float>(cfg_.norm_eps), cm.x_ffn);
  if (c == 0) prof_rec(kProfWideWrite, e1), prof_rec(kProfWideRead, e2);
}

void Model::shared_expert(int c, int rows, const LayerWeights &lw, float *out) {
  auto &q = fab_.compute(static_cast<size_t>(c));
  auto &cm = *card_[c];
  const auto e1 = gemm_card_ev(c, rows, cm.x_ffn, lw.shared_w1, cm.qkv_f32);
  const auto e2 = clamped_relu2_f32_to_bf16(q, static_cast<size_t>(rows) * (cfg_.shared_inter / nc_), cm.qkv_f32, cm.qkv_bf16, static_cast<float>(cfg_.clamp_scale));
  const auto e3 = gemm_card_ev(c, rows, cm.qkv_bf16, lw.shared_w2, out);
  if (c == 0) prof_rec(kProfSharedFfn, e1), prof_rec(kProfSharedFfn, e2), prof_rec(kProfSharedFfn, e3);
}

// An expert block of a prompt call from the mixer's partial (part_hidden) to the shared expert's sum (y_sh) and the routed
// experts' partial (part_latent). The routed experts read x_shortcut, taken before the mixer's write, so their kernels run
// while the two sums' copies are on the link. One lane serves both sums: a card that has every row of a sum knows the
// others have read its part of it.
void Model::run_moe_beside_sums(int rows, size_t block) {
  const int H = cfg_.hidden;
  const auto send = [&](const SplitSum &s) {
    for (int c = 0; c < nc_; ++c) k::pair_split_send(*s.q[c], s.side[c], c, s.rows, s.n, s.part[c], s.sp[c], s.seq);
  };
  const auto finish = [&](const SplitSum &s) { k::pair_split_finish(s.q, s.side, s.rows, s.n, s.part, s.out, s.sp, s.seq, nullptr, k::SplitRows::deferred); };
  const auto wait = [&](const SplitSum &s, int c) {
    const auto ev = k::pair_split_wait(*s.q[c], s.sp[c], s.seq);
    if (c == 0) prof_rec(kProfAllReduce, ev);
  };

  const SplitSum mixer = split_sum(rows, H, &CardMem::part_hidden, &CardMem::y_attn);
  send(mixer);
  for (int c = 0; c < nc_; ++c) {
    route_experts(c, rows, card_[c]->blocks[block]);
    pack_experts(c, rows);
  }
  finish(mixer);
  for (int c = 0; c < nc_; ++c) {
    CardMem &cm = *card_[c];
    const LayerWeights &lw = cm.blocks[block];
    const auto ev = moe_w1_rows(*mixer.q[c], moe_max_blocks(rows, cfg_.topk, cfg_.num_experts), cfg_.moe_inter / nc_, cfg_.latent_dim,
                                static_cast<float>(cfg_.clamp_scale), lw.exp_w1_data_ptrs, lw.exp_w1_scale_ptrs, cm.moe_tiles);
    if (c == 0) prof_rec(kProfMoeW1, ev);
    wait(mixer, c);
    write_mixer_read_ffn(c, rows, lw);
    shared_expert(c, rows, lw, cm.part_hidden);
  }
  const SplitSum shared = split_sum(rows, H, &CardMem::part_hidden, &CardMem::y_sh);
  send(shared);
  for (int c = 0; c < nc_; ++c) {
    const LayerWeights &lw = card_[c]->blocks[block];
    const auto ev = sum_experts(c, rows, lw.exp_w2_data_ptrs, lw.exp_w2_scale_ptrs);
    if (c == 0) prof_rec(kProfMoeW2, ev);
  }
  finish(shared);
  for (int c = 0; c < nc_; ++c) wait(shared, c);
}

void Model::run_blocks(int rows, bool is_prefill, int prefill_slot, int64_t pos0,
                       int64_t decode_grid_len, int verify_n_segs, int verify_seg_rows, size_t first, size_t count) {
  const int H = cfg_.hidden;
  const int S = cfg_.num_residuals;
  const float eps = static_cast<float>(cfg_.norm_eps);
  const float max_forget = static_cast<float>(cfg_.max_forget);
  const float clamp_scale = static_cast<float>(cfg_.clamp_scale);
  const int local_gdp_heads = cfg_.gdp_qk_heads / nc_;
  const int qkv_ch_l = local_gdp_heads * (cfg_.gdp_qk_dim * (1 + cfg_.gdp_householder) + cfg_.gdp_v_dim * cfg_.gdp_householder);
  const int local_q_heads = cfg_.q_heads / nc_;
  const int dense_inter_l = cfg_.dense_inter / nc_;

  // Check if any row exceeds dsa_topk (need sparse indexer scoring)
  const bool need_sparse = is_prefill ? (pos0 + rows > cfg_.dsa_topk) : (decode_grid_len > 0);
  if (need_sparse) ensure_index_scores();

  for (size_t bi = first; bi < cfg_.blocks.size() && bi - first < count; ++bi) {
    const BlockSpec &bs = cfg_.blocks[bi];

    // Step A: Wide residual read for mixer (+ shortcut MoE read BEFORE mixer write!)
    for (int c = 0; c < nc_; ++c) {
      auto &q = fab_.compute(static_cast<size_t>(c));
      auto &cm = *card_[c];
      const auto &lw = cm.blocks[bi];
      if (bs.has_ffn && bs.is_moe) {
        auto e = wide_read_rmsnorm_pair(q, rows, H, S, cm.R,
                                        lw.attn_read, lw.attn_norm, cm.x_attn,
                                        lw.shortcut_read, lw.shortcut_norm, cm.x_shortcut, eps);
        if (c == 0) prof_rec(kProfWideRead, e);
      } else {
        auto e1 = wide_read_rmsnorm(q, rows, H, S, cm.R, lw.attn_read, lw.attn_norm, eps, cm.x_attn);
        if (c == 0) prof_rec(kProfWideRead, e1);
      }
    }

    // Step B: Mixer (GDP or DSA Sparse MQA)
    if (bs.is_linear) {
      const int qkv_gate_stride = qkv_ch_l + local_gdp_heads * cfg_.gdp_v_dim;
      for (int c = 0; c < nc_; ++c) {
        auto &q = fab_.compute(static_cast<size_t>(c));
        auto &cm = *card_[c];
        const auto &lw = cm.blocks[bi];
        auto eg1 = gemm_card_ev(c, rows, cm.x_attn, lw.gdp_wqkv_gate, cm.qkv_f32);
        auto eg3 = gemm_card_ev(c, rows, cm.x_attn, lw.gdp_w_decay_beta, cm.decay_beta_f32);
        sycl::event ec, er;
        if (is_prefill) {
          bf16 *conv_st = cm.gdp_conv_state[static_cast<size_t>(bs.linear_idx)] + static_cast<size_t>(prefill_slot) * 3 * qkv_ch_l;
          float *ssm_st = cm.gdp_ssm_state[static_cast<size_t>(bs.linear_idx)] +
                          static_cast<size_t>(prefill_slot) * local_gdp_heads * cfg_.gdp_v_dim * cfg_.gdp_qk_dim;
          ec = gdp_conv1d_silu_prefill(q, rows, qkv_ch_l, qkv_gate_stride, cm.qkv_f32, lw.gdp_conv_w, conv_st, cm.qkv_bf16);
          er = gdp_recurrence_prefill(q, rows, local_gdp_heads, cfg_.gdp_qk_dim, cfg_.gdp_v_dim, cfg_.gdp_householder,
                                      cm.qkv_bf16, cm.decay_beta_f32, lw.gdp_a_log, lw.gdp_dt_bias, ssm_st, cm.gdp_o, cm.gdp_coef);
        } else if (verify_n_segs > 0) {
          const size_t li = static_cast<size_t>(bs.linear_idx);
          ec = gdp_conv1d_silu_verify(q, verify_n_segs, verify_seg_rows, qkv_ch_l, qkv_gate_stride, cm.d_seg_slots,
                                      cm.qkv_f32, lw.gdp_conv_w, cm.gdp_conv_state[li], cm.gdp_conv_snap[li], cm.qkv_bf16);
          er = gdp_recurrence_verify(q, verify_n_segs, verify_seg_rows, local_gdp_heads, cfg_.gdp_qk_dim, cfg_.gdp_v_dim,
                                     cfg_.gdp_householder, cm.d_seg_slots, cm.qkv_bf16, cm.decay_beta_f32,
                                     lw.gdp_a_log, lw.gdp_dt_bias, cm.gdp_ssm_state[li], cm.gdp_ssm_snap[li], cm.gdp_o);
        } else {
          ec = gdp_conv1d_silu_decode(q, rows, qkv_ch_l, qkv_gate_stride, cm.d_slots, cm.qkv_f32, lw.gdp_conv_w,
                                      cm.gdp_conv_state[static_cast<size_t>(bs.linear_idx)], cm.qkv_bf16);
          er = gdp_recurrence_decode(q, rows, local_gdp_heads, cfg_.gdp_qk_dim, cfg_.gdp_v_dim, cfg_.gdp_householder,
                                     cm.d_slots, cm.qkv_bf16, cm.decay_beta_f32, lw.gdp_a_log, lw.gdp_dt_bias,
                                     cm.gdp_ssm_state[static_cast<size_t>(bs.linear_idx)], cm.gdp_o);
        }
        auto en = gdp_rms_norm_gated(q, rows, local_gdp_heads, cfg_.gdp_v_dim, cm.gdp_o,
                                     cm.qkv_f32 + qkv_ch_l, qkv_gate_stride, lw.gdp_o_norm, eps, cm.gdp_o_normed);
        auto eg4 = gemm_card_ev(c, rows, cm.gdp_o_normed, lw.gdp_wo, cm.part_hidden);
        if (c == 0) {
          prof_rec(kProfGdpGemm, eg1);
          prof_rec(kProfGdpGemm, eg3);
          prof_rec(kProfGdpConv, ec);
          prof_rec(kProfGdpRec, er);
          prof_rec(kProfGdpNorm, en);
          prof_rec(kProfGdpGemm, eg4);
        }
      }
    } else {
      // DSA Sparse MQA (fused [wq | wk | wv | (idx_wk)] in cm.qkv_f32)
      const int local_q_dim = local_q_heads * cfg_.head_dim;
      const int kv_dim = cfg_.kv_heads * cfg_.head_dim;
      const int dsa_stride = local_q_dim + 2 * kv_dim + (bs.has_indexer ? cfg_.dsa_idx_dim : 0);
      // The indexer projections and key cache are replicated. Score each
      // prompt row once and exchange only its selected positions before the
      // cards consume them with their respective attention heads.
      const bool share = bs.has_indexer && need_sparse &&
                         (is_prefill ? rows >= k::kPairSplitMinRows && pos0 + rows >= 8192
                                     : kv_int8_ && rows >= nc_ && decode_grid_len >= 65536);
      const size_t ai = static_cast<size_t>(bs.attn_idx);
      const size_t slot_tok_off = is_prefill ? kv_base(prefill_slot) : 0;
      for (int c = 0; c < nc_; ++c) {
        auto &q = fab_.compute(static_cast<size_t>(c));
        auto &cm = *card_[c];
        const auto &lw = cm.blocks[bi];
        auto ed1 = gemm_card_ev(c, rows, cm.x_attn, lw.dsa_wqkv_idxk, cm.qkv_f32);
        if (c == 0) prof_rec(kProfDsaGemm, ed1);

        const float *k_src = cm.qkv_f32 + local_q_dim;
        const float *v_src = cm.qkv_f32 + local_q_dim + kv_dim;
        sycl::event ekv;
        if (kv_int8_) {
          if (is_prefill) {
            ekv = dsa_kv_write_i8_prefill(q, rows, cfg_.head_dim, pos0, k_src, v_src, dsa_stride,
                                          cm.dsa_k_cache_i8[ai] + slot_tok_off * cfg_.head_dim,
                                          cm.dsa_k_scale[ai] + slot_tok_off,
                                          cm.dsa_v_cache_i8[ai] + slot_tok_off * cfg_.head_dim,
                                          cm.dsa_v_scale[ai] + slot_tok_off);
          } else {
            ekv = dsa_kv_write_i8_decode(q, rows, cfg_.head_dim, KvExtents::kPage, cm.d_kv_pages, cm.d_positions, k_src, v_src, dsa_stride,
                                         cm.dsa_k_cache_i8[ai], cm.dsa_k_scale[ai], cm.dsa_v_cache_i8[ai], cm.dsa_v_scale[ai]);
          }
        } else {
          if (is_prefill) {
            bf16 *kc = cm.dsa_k_cache[ai] + slot_tok_off * cfg_.head_dim;
            bf16 *vc = cm.dsa_v_cache[ai] + slot_tok_off * cfg_.head_dim;
            ekv = dsa_kv_write_prefill(q, rows, cfg_.head_dim, pos0, k_src, v_src, dsa_stride, kc, vc);
          } else {
            ekv = dsa_kv_write_decode(q, rows, cfg_.head_dim, KvExtents::kPage, cm.d_kv_pages, cm.d_positions,
                                      k_src, v_src, dsa_stride, cm.dsa_k_cache[ai], cm.dsa_v_cache[ai]);
          }
        }
        if (c == 0) prof_rec(kProfDsaPrep, ekv);

        // Indexer K update (always maintain indexer K cache so contexts crossing 2048 work seamlessly)
        if (bs.has_indexer) {
          const float *ik_src = cm.qkv_f32 + local_q_dim + 2 * kv_dim;
          auto ei2 = layernorm_f32_to_bf16(q, rows, cfg_.dsa_idx_dim, ik_src, dsa_stride, lw.idx_k_norm_w, lw.idx_k_norm_b,
                                           static_cast<float>(cfg_.dsa_norm_eps), cm.idx_k_bf16);
          if (c == 0) prof_rec(kProfDsaPrep, ei2);
          if (is_prefill) {
            sycl::event ei3;
            if (kv_int8_) {
              ei3 = dsa_idx_k_write_i8_prefill(q, rows, cfg_.dsa_idx_dim, pos0, cm.idx_k_bf16,
                                               cm.dsa_idx_k_cache_i8[ai] + slot_tok_off * cfg_.dsa_idx_dim,
                                               cm.dsa_idx_k_scale[ai] + slot_tok_off);
            } else {
              ei3 = dsa_idx_k_write_prefill(q, rows, cfg_.dsa_idx_dim, pos0, cm.idx_k_bf16,
                                            cm.dsa_idx_k_cache[ai] + slot_tok_off * cfg_.dsa_idx_dim);
            }
            if (c == 0) prof_rec(kProfDsaPrep, ei3);
            if (need_sparse) {
              auto ei4 = layernorm_bf16(q, rows, H, cm.x_attn, lw.idx_q_norm_w, lw.idx_q_norm_b,
                                        static_cast<float>(cfg_.dsa_norm_eps), cm.idx_q_in);
              auto ei5 = gemm_card_ev(c, rows, cm.idx_q_in, lw.idx_wq_b, cm.idx_q_f32);
              auto ei6 = gemm_card_ev(c, rows, cm.x_attn, lw.idx_weights_proj, cm.idx_w_f32);
              if (c == 0) {
                prof_rec(kProfDsaPrep, ei4);
                prof_rec(kProfDsaGemm, ei5);
                prof_rec(kProfDsaGemm, ei6);
              }
              // Reuse the full score buffer for short prompts. Each call writes
              // br * (pos0 + r0 + br) scores, bounded by kIdxScoreBatch * cap_.
              const int group_rows = static_cast<int>(std::min<int64_t>(
                  kIdxRows, static_cast<int64_t>(kIdxScoreBatch) * cap_ / ((pos0 + rows + 15) / 16 * 16)));
              const auto [lo, hi] = share ? k::pair_split_owner_rows(cm.split, c, rows) : k::RowRange{0, rows};
              for (int r0 = lo; r0 < hi; r0 += group_rows) {
                const int br = std::min(group_rows, hi - r0);
                sycl::event ei7;
                if (kv_int8_) {
                  ei7 = dsa_indexer_topk_i8(
                      q, br, cfg_.dsa_idx_heads, cfg_.dsa_idx_dim, cfg_.dsa_topk, pos0 + r0,
                      cm.idx_q_f32 + static_cast<size_t>(r0) * cfg_.dsa_idx_heads * cfg_.dsa_idx_dim,
                      cm.idx_w_f32 + static_cast<size_t>(r0) * 16, 16,
                      cm.dsa_idx_k_cache_i8[ai] + slot_tok_off * cfg_.dsa_idx_dim,
                      cm.dsa_idx_k_scale[ai] + slot_tok_off, cm.idx_scores,
                      cm.idx_topk + static_cast<size_t>(r0) * cfg_.dsa_topk, cm.idx_work, cap_, cm.idx_q_pack);
                } else {
                  ei7 = dsa_indexer_topk(
                      q, br, cfg_.dsa_idx_heads, cfg_.dsa_idx_dim, cfg_.dsa_topk, pos0 + r0,
                      cm.idx_q_f32 + static_cast<size_t>(r0) * cfg_.dsa_idx_heads * cfg_.dsa_idx_dim,
                      cm.idx_w_f32 + static_cast<size_t>(r0) * 16, 16,
                      cm.dsa_idx_k_cache[ai] + slot_tok_off * cfg_.dsa_idx_dim, cm.idx_scores,
                      cm.idx_topk + static_cast<size_t>(r0) * cfg_.dsa_topk, cm.idx_work);
                }
                if (c == 0) prof_rec(kProfDsaSelect, ei7);
              }
            }
          } else {
            sycl::event ei3;
            if (kv_int8_) {
              ei3 = dsa_idx_k_write_i8_decode(q, rows, cfg_.dsa_idx_dim, KvExtents::kPage, cm.d_kv_pages, cm.d_positions,
                                              cm.idx_k_bf16, cm.dsa_idx_k_cache_i8[ai], cm.dsa_idx_k_scale[ai]);
            } else {
              ei3 = dsa_idx_k_write_decode(q, rows, cfg_.dsa_idx_dim, KvExtents::kPage, cm.d_kv_pages, cm.d_positions,
                                           cm.idx_k_bf16, cm.dsa_idx_k_cache[ai]);
            }
            if (c == 0) prof_rec(kProfDsaPrep, ei3);
            if (need_sparse) {
              auto ei4 = layernorm_bf16(q, rows, H, cm.x_attn, lw.idx_q_norm_w, lw.idx_q_norm_b,
                                        static_cast<float>(cfg_.dsa_norm_eps), cm.idx_q_in);
              auto ei5 = gemm_card_ev(c, rows, cm.idx_q_in, lw.idx_wq_b, cm.idx_q_f32);
              auto ei6 = gemm_card_ev(c, rows, cm.x_attn, lw.idx_weights_proj, cm.idx_w_f32);
              sycl::event ei7;
              if (kv_int8_) {
                const auto [lo, hi] = share ? k::pair_split_owner_rows(cm.split, c, rows) : k::RowRange{0, rows};
                ei7 = dsa_indexer_topk_i8_decode(q, hi - lo, cfg_.dsa_idx_heads, cfg_.dsa_idx_dim, cfg_.dsa_topk,
                                                 KvExtents::kPage, decode_grid_len, cm.d_kv_pages + lo, cm.d_positions + lo,
                                                 cm.idx_q_f32 + lo * cfg_.dsa_idx_heads * cfg_.dsa_idx_dim,
                                                 cm.idx_w_f32 + lo * 16, 16,
                                                 cm.dsa_idx_k_cache_i8[ai], cm.dsa_idx_k_scale[ai],
                                                 cm.idx_scores, cm.idx_topk + lo * cfg_.dsa_topk, cm.idx_work);
              } else {
                ei7 = dsa_indexer_topk_decode(q, rows, cfg_.dsa_idx_heads, cfg_.dsa_idx_dim, cfg_.dsa_topk,
                                              KvExtents::kPage, decode_grid_len, cm.d_kv_pages, cm.d_positions,
                                              cm.idx_q_f32, cm.idx_w_f32, 16,
                                              cm.dsa_idx_k_cache[ai], cm.idx_scores, cm.idx_topk, cm.idx_work);
              }
              if (c == 0) {
                prof_rec(kProfDsaPrep, ei4);
                prof_rec(kProfDsaGemm, ei5);
                prof_rec(kProfDsaGemm, ei6);
                prof_rec(kProfDsaSelect, ei7);
              }
            }
          }
        }
      }
      if (share) exchange_index_rows(rows, !is_prefill);
      for (int c = 0; c < nc_; ++c) {
        auto &q = fab_.compute(static_cast<size_t>(c));
        auto &cm = *card_[c];
        const auto &lw = cm.blocks[bi];
        const int32_t *topk_ptr = bs.has_indexer && need_sparse ? cm.idx_topk : nullptr;
        sycl::event ea;
        if (kv_int8_) {
          if (is_prefill) {
            ea = dsa_mqa_i8_prefill(q, rows, local_q_heads, cfg_.head_dim, pos0, cm.qkv_f32, dsa_stride,
                                    cm.dsa_k_cache_i8[ai] + slot_tok_off * cfg_.head_dim,
                                    cm.dsa_k_scale[ai] + slot_tok_off,
                                    cm.dsa_v_cache_i8[ai] + slot_tok_off * cfg_.head_dim,
                                    cm.dsa_v_scale[ai] + slot_tok_off, topk_ptr, cfg_.dsa_topk, cm.gdp_o, &cm.attn_rows);
          } else {
            ea = dsa_mqa_i8_decode(q, rows, local_q_heads, cfg_.head_dim, KvExtents::kPage, cm.d_kv_pages, cm.d_positions,
                                   cm.qkv_f32, dsa_stride, cm.dsa_k_cache_i8[ai], cm.dsa_k_scale[ai],
                                   cm.dsa_v_cache_i8[ai], cm.dsa_v_scale[ai], topk_ptr, cfg_.dsa_topk, cm.gdp_o, cm.mqa_work);
          }
        } else {
          if (is_prefill) {
            bf16 *kc = cm.dsa_k_cache[ai] + slot_tok_off * cfg_.head_dim;
            bf16 *vc = cm.dsa_v_cache[ai] + slot_tok_off * cfg_.head_dim;
            ea = dsa_mqa_prefill(q, rows, local_q_heads, cfg_.head_dim, pos0, cm.qkv_f32, dsa_stride, kc, vc, topk_ptr, cfg_.dsa_topk, cm.gdp_o);
          } else {
            ea = dsa_mqa_decode(q, rows, local_q_heads, cfg_.head_dim, KvExtents::kPage, cm.d_kv_pages, cm.d_positions,
                                cm.qkv_f32, dsa_stride, cm.dsa_k_cache[ai], cm.dsa_v_cache[ai], topk_ptr, cfg_.dsa_topk, cm.gdp_o);
          }
        }
        auto ed4 = gemm_card_ev(c, rows, cm.gdp_o, lw.dsa_wo, cm.part_hidden);
        if (c == 0) {
          prof_rec(kProfDsaAttn, ea);
          prof_rec(kProfDsaGemm, ed4);
        }
      }
    }

    const bool beside = is_prefill && bs.has_ffn && bs.is_moe && rows >= k::kPairSplitSendMinRows;
    const bool fused = rows <= kFusedSumRows;  // the shared and the routed experts by one sum (part_ffn)
    const size_t ffn_rows = static_cast<size_t>(rows) * H;
    if (beside) {
      run_moe_beside_sums(rows, bi);
    } else {
      // All-reduce mixer output -> y_attn, then write into wide residual R
      prof_rec(kProfAllReduce, all_reduce(rows, H, &CardMem::part_hidden, &CardMem::y_attn));
      if (!bs.has_ffn) {
        for (int c = 0; c < nc_; ++c) {
          const auto &lw = card_[c]->blocks[bi];
          auto ew = wide_write(fab_.compute(static_cast<size_t>(c)), rows, H, S, card_[c]->R, card_[c]->y_attn, nullptr, lw.attn_write, lw.attn_ret, max_forget);
          if (c == 0) prof_rec(kProfWideWrite, ew);
        }
        continue;
      }
      for (int c = 0; c < nc_; ++c) write_mixer_read_ffn(c, rows, card_[c]->blocks[bi]);
    }

    // Step C: FFN (Dense or Latent Shortcut MoE)
    if (!bs.is_moe) {
      for (int c = 0; c < nc_; ++c) {
        auto &q = fab_.compute(static_cast<size_t>(c));
        auto &cm = *card_[c];
        const auto &lw = cm.blocks[bi];
        auto e1 = gemm_card_ev(c, rows, cm.x_ffn, lw.dense_w1, cm.qkv_f32);
        auto e2 = clamped_relu2_f32_to_bf16(q, static_cast<size_t>(rows) * dense_inter_l, cm.qkv_f32, cm.qkv_bf16, clamp_scale);
        auto e3 = gemm_card_ev(c, rows, cm.qkv_bf16, lw.dense_w2, cm.part_hidden);
        if (c == 0) {
          prof_rec(kProfDenseFfn, e1);
          prof_rec(kProfDenseFfn, e2);
          prof_rec(kProfDenseFfn, e3);
        }
      }
      prof_rec(kProfAllReduce, all_reduce(rows, H, &CardMem::part_hidden, &CardMem::y_sh));
      for (int c = 0; c < nc_; ++c) {
        auto &q = fab_.compute(static_cast<size_t>(c));
        const auto &lw = card_[c]->blocks[bi];
        auto ew = wide_write(q, rows, H, S, card_[c]->R, card_[c]->y_sh, nullptr, lw.ffn_write, lw.ffn_ret, max_forget);
        if (c == 0) prof_rec(kProfWideWrite, ew);
      }
    } else {
      if (!beside) {
        // Shared expert (on x_ffn), then the routed experts (on x_shortcut saved BEFORE mixer write!)
        for (int c = 0; c < nc_; ++c) shared_expert(c, rows, card_[c]->blocks[bi], fused ? card_[c]->part_ffn : card_[c]->part_hidden);
        if (!fused) prof_rec(kProfAllReduce, all_reduce(rows, H, &CardMem::part_hidden, &CardMem::y_sh));
        for (int c = 0; c < nc_; ++c) {
          const auto &lw = card_[c]->blocks[bi];
          route_experts(c, rows, lw);
          const auto [e1, e2] = run_experts(c, rows, lw.exp_w1_data_ptrs, lw.exp_w1_scale_ptrs, lw.exp_w2_data_ptrs, lw.exp_w2_scale_ptrs,
                                           fused ? card_[c]->part_ffn + ffn_rows : card_[c]->part_latent);
          if (c == 0) prof_rec(kProfMoeW1, e1), prof_rec(kProfMoeW2, e2);
        }
      }
      prof_rec(kProfAllReduce, fused ? all_reduce(rows, H + cfg_.latent_dim, &CardMem::part_ffn, &CardMem::out_ffn)
                                     : all_reduce(rows, cfg_.latent_dim, &CardMem::part_latent, &CardMem::z_out));
      for (int c = 0; c < nc_; ++c) {
        auto &q = fab_.compute(static_cast<size_t>(c));
        auto &cm = *card_[c];
        const auto &lw = cm.blocks[bi];
        auto e1 = rmsnorm_bf16(q, rows, cfg_.latent_dim, fused ? cm.out_ffn + ffn_rows : cm.z_out, lw.routed_norm, eps, cm.z_norm);
        auto e2 = gemm_card_ev(c, rows, cm.z_norm, lw.routed_up, cm.part_hidden);
        auto e4 = wide_write(q, rows, H, S, cm.R, fused ? cm.out_ffn : cm.y_sh, cm.part_hidden, lw.ffn_write, lw.ffn_ret, max_forget);
        if (c == 0) {
          prof_rec(kProfMoeUp, e1);
          prof_rec(kProfMoeUp, e2);
          prof_rec(kProfWideWrite, e4);
        }
      }
    }
  }
}

void Model::run_head(int rows, int last_row_only, bool save_prefill_h, int save_last_slot, bool save_verify_h) {
  const int H = cfg_.hidden;
  const int S = cfg_.num_residuals;
  const float eps = static_cast<float>(cfg_.norm_eps);
  const int head_rows = last_row_only ? 1 : rows;
  const size_t r_off = last_row_only ? static_cast<size_t>(rows - 1) * S * H : 0;

  for (int c = 0; c < nc_; ++c) {
    auto &q = fab_.compute(static_cast<size_t>(c));
    auto &cm = *card_[c];
    if (save_prefill_h) {
      // Megatron MTP receives the pre-final_norm wide-residual readout h.
      wide_read_raw(q, rows, H, S, cm.R, cm.readout_logit, cm.prefill_h);
      if (save_last_slot >= 0) {
        q.memcpy(cm.last_h_slots + static_cast<size_t>(save_last_slot) * H,
                 cm.prefill_h + static_cast<size_t>(rows - 1) * H, static_cast<size_t>(H) * sizeof(bf16));
      }
    }
    if (save_verify_h) {
      wide_read_raw(q, head_rows, H, S, cm.R + r_off, cm.readout_logit, cm.verify_h);
    }
    auto e1 = wide_read_rmsnorm(q, head_rows, H, S, cm.R + r_off, cm.readout_logit, cm.final_norm, eps, cm.x_attn);
    auto e2 = gemm_card_ev(c, head_rows, cm.x_attn, cm.lm_head, cm.logits_f32);
    auto e3 = k::greedy_pick(q, cm.logits_f32, cm.vocab_local, head_rows, cm.vocab_local, cm.vocab_base,
                             cm.pick_scratch, &cm.pick_wire, cm.d_picks);
    if (c == 0) {
      prof_rec(kProfLmHead, e1);
      prof_rec(kProfLmHead, e2);
      prof_rec(kProfLmHead, e3);
    }
  }
  last_rows_ = head_rows;
  last_pick_row_ = 0;
}

// The drafter's input on every card: mtp_x = mtp_linear . [norm_e(embedding) | norm_h(h)]. The columns are split over the
// cards, so the first half of the cards takes the embedding, the second half h.
void Model::mtp_fuse(int rows, const int32_t *const tok_in[kMaxCards], const bf16 *const h_in[kMaxCards]) {
  const int H = cfg_.hidden, half = nc_ / 2, cols = H / half;
  const float eps = static_cast<float>(cfg_.norm_eps);
  for (int c = 0; c < nc_; ++c) {
    auto &q = fab_.compute(static_cast<size_t>(c));
    auto &cm = *card_[c];
    bf16 *normed = half == 1 ? cm.x_attn : cm.x_ffn;
    if (c < half) {
      k::embed_gather(q, embed_host_, tok_in[c], rows, H, 1, cm.mtp_e);
      rmsnorm_bf16(q, rows, H, cm.mtp_e, cm.mtp.norm_e, eps, normed);
    } else {
      rmsnorm_bf16(q, rows, H, h_in[c], cm.mtp.norm_h, eps, normed);
    }
    if (half > 1) take_columns_bf16(q, rows, H, c % half * cols, cols, normed, cm.x_attn);
    gemm_card(c, rows, cm.x_attn, cm.mtp.linear_part, cm.part_hidden);
  }
  prof_rec(kProfAllReduce, all_reduce(rows, H, &CardMem::part_hidden, &CardMem::mtp_x));
}

void Model::run_mtp_prefill_kv(int slot, int64_t pos0, int rows, const int32_t *next_tokens, bool from_last_h) {
  if (!mtp_loaded_ || rows <= 0) return;
  const int H = cfg_.hidden;
  const float eps = static_cast<float>(cfg_.norm_eps);
  const int local_q_dim = (cfg_.q_heads / nc_) * cfg_.head_dim;
  const int kv_dim = cfg_.kv_heads * cfg_.head_dim;
  const int dsa_stride = local_q_dim + 2 * kv_dim + cfg_.dsa_idx_dim;
  const size_t slot_tok_off = kv_base(slot);

  const int mp = mtp_prefill_tok_parity_;
  mtp_prefill_tok_parity_ ^= 1;
  for (auto &ev : h_mtp_tok_evs_[mp]) ev.wait();
  h_mtp_tok_evs_[mp].clear();
  std::memcpy(h_mtp_tokens_[mp], next_tokens, static_cast<size_t>(rows) * sizeof(int32_t));
  const int32_t *tok[kMaxCards] = {};
  const bf16 *h[kMaxCards] = {};
  for (int c = 0; c < nc_; ++c) {
    auto &cm = *card_[c];
    if (c < nc_ / 2)  // the cards that read the embeddings (mtp_fuse)
      h_mtp_tok_evs_[mp].push_back(
          fab_.compute(static_cast<size_t>(c)).memcpy(cm.d_tokens, h_mtp_tokens_[mp], static_cast<size_t>(rows) * sizeof(int32_t)));
    tok[c] = cm.d_tokens;
    h[c] = from_last_h ? cm.last_h_slots + static_cast<size_t>(slot) * H : cm.prefill_h;
  }
  mtp_fuse(rows, tok, h);
  for (int c = 0; c < nc_; ++c) {
    auto &q = fab_.compute(static_cast<size_t>(c));
    auto &cm = *card_[c];
    rmsnorm_bf16(q, rows, H, cm.mtp_x, cm.mtp.attn_norm, eps, cm.x_attn);
    gemm_card(c, rows, cm.x_attn, cm.mtp.dsa_wqkv_idxk, cm.qkv_f32);
    const float *k_src = cm.qkv_f32 + local_q_dim;
    const float *v_src = cm.qkv_f32 + local_q_dim + kv_dim;
    const float *ik_src = cm.qkv_f32 + local_q_dim + 2 * kv_dim;
    if (kv_int8_) {
      dsa_kv_write_i8_prefill(q, rows, cfg_.head_dim, pos0, k_src, v_src, dsa_stride,
                              cm.mtp_k_cache_i8 + slot_tok_off * cfg_.head_dim, cm.mtp_k_scale + slot_tok_off,
                              cm.mtp_v_cache_i8 + slot_tok_off * cfg_.head_dim, cm.mtp_v_scale + slot_tok_off);
      layernorm_f32_to_bf16(q, rows, cfg_.dsa_idx_dim, ik_src, dsa_stride, cm.mtp.idx_k_norm_w, cm.mtp.idx_k_norm_b,
                            static_cast<float>(cfg_.dsa_norm_eps), cm.idx_k_bf16);
      dsa_idx_k_write_i8_prefill(q, rows, cfg_.dsa_idx_dim, pos0, cm.idx_k_bf16,
                                 cm.mtp_idx_k_cache_i8 + slot_tok_off * cfg_.dsa_idx_dim,
                                 cm.mtp_idx_k_scale + slot_tok_off);
    } else {
      dsa_kv_write_prefill(q, rows, cfg_.head_dim, pos0, k_src, v_src, dsa_stride,
                           cm.mtp_k_cache + slot_tok_off * cfg_.head_dim,
                           cm.mtp_v_cache + slot_tok_off * cfg_.head_dim);
      layernorm_f32_to_bf16(q, rows, cfg_.dsa_idx_dim, ik_src, dsa_stride, cm.mtp.idx_k_norm_w, cm.mtp.idx_k_norm_b,
                            static_cast<float>(cfg_.dsa_norm_eps), cm.idx_k_bf16);
      dsa_idx_k_write_prefill(q, rows, cfg_.dsa_idx_dim, pos0, cm.idx_k_bf16,
                              cm.mtp_idx_k_cache + slot_tok_off * cfg_.dsa_idx_dim);
    }
  }
}

void Model::run_mtp_step(int rows, bool kv_only, int lm_rows, const int32_t *const d_lm_gather[kMaxCards],
                         const bf16 *const h_in[kMaxCards], const int32_t *const tok_in[kMaxCards],
                         int out_buf, int64_t decode_grid_len, int draft_pass, int fixed_slot, bool use_noise) {
  const int H = cfg_.hidden;
  const float eps = static_cast<float>(cfg_.norm_eps);
  const float clamp_scale = static_cast<float>(cfg_.clamp_scale);
  const float routed_scale = static_cast<float>(cfg_.routed_scale);
  const int local_q_heads = cfg_.q_heads / nc_;
  const int local_q_dim = local_q_heads * cfg_.head_dim;
  const int kv_dim = cfg_.kv_heads * cfg_.head_dim;
  const int dsa_stride = local_q_dim + 2 * kv_dim + cfg_.dsa_idx_dim;
  const int shared_inter_l = cfg_.shared_inter / nc_;

  // 1. Input fusion
  mtp_fuse(rows, tok_in, h_in);

  const bool share = !kv_only && kv_int8_ && rows >= nc_ && decode_grid_len >= 65536;
  // 2. DSA MQA + KV/indexer update (+ pre-attention shortcut MoE pre-norm!)
  for (int c = 0; c < nc_; ++c) {
    auto &q = fab_.compute(static_cast<size_t>(c));
    auto &cm = *card_[c];
    const auto &mw = cm.mtp;
    rmsnorm_bf16(q, rows, H, cm.mtp_x, mw.attn_norm, eps, cm.x_attn);
    if (!kv_only) rmsnorm_bf16(q, rows, H, cm.mtp_x, mw.shortcut_norm, eps, cm.x_shortcut);
    gemm_card(c, rows, cm.x_attn, mw.dsa_wqkv_idxk, cm.qkv_f32);
    const float *k_src = cm.qkv_f32 + local_q_dim;
    const float *v_src = cm.qkv_f32 + local_q_dim + kv_dim;
    const float *ik_src = cm.qkv_f32 + local_q_dim + 2 * kv_dim;
    if (kv_int8_) {
      dsa_kv_write_i8_decode(q, rows, cfg_.head_dim, KvExtents::kPage, cm.d_kv_pages, cm.d_positions, k_src, v_src, dsa_stride,
                             cm.mtp_k_cache_i8, cm.mtp_k_scale, cm.mtp_v_cache_i8, cm.mtp_v_scale);
      layernorm_f32_to_bf16(q, rows, cfg_.dsa_idx_dim, ik_src, dsa_stride, mw.idx_k_norm_w, mw.idx_k_norm_b,
                            static_cast<float>(cfg_.dsa_norm_eps), cm.idx_k_bf16);
      dsa_idx_k_write_i8_decode(q, rows, cfg_.dsa_idx_dim, KvExtents::kPage, cm.d_kv_pages, cm.d_positions, cm.idx_k_bf16,
                                cm.mtp_idx_k_cache_i8, cm.mtp_idx_k_scale);
    } else {
      dsa_kv_write_decode(q, rows, cfg_.head_dim, KvExtents::kPage, cm.d_kv_pages, cm.d_positions, k_src, v_src, dsa_stride,
                          cm.mtp_k_cache, cm.mtp_v_cache);
      layernorm_f32_to_bf16(q, rows, cfg_.dsa_idx_dim, ik_src, dsa_stride, mw.idx_k_norm_w, mw.idx_k_norm_b,
                            static_cast<float>(cfg_.dsa_norm_eps), cm.idx_k_bf16);
      dsa_idx_k_write_decode(q, rows, cfg_.dsa_idx_dim, KvExtents::kPage, cm.d_kv_pages, cm.d_positions, cm.idx_k_bf16,
                             cm.mtp_idx_k_cache);
    }
    if (kv_only) continue;

    if (decode_grid_len > 0) {
      layernorm_bf16(q, rows, H, cm.x_attn, mw.idx_q_norm_w, mw.idx_q_norm_b,
                     static_cast<float>(cfg_.dsa_norm_eps), cm.idx_q_in);
      gemm_card(c, rows, cm.idx_q_in, mw.idx_wq_b, cm.idx_q_f32);
      gemm_card(c, rows, cm.x_attn, mw.idx_weights_proj, cm.idx_w_f32);
      if (kv_int8_) {
        const auto [lo, hi] = share ? k::pair_split_owner_rows(cm.split, c, rows) : k::RowRange{0, rows};
        dsa_indexer_topk_i8_decode(q, hi - lo, cfg_.dsa_idx_heads, cfg_.dsa_idx_dim, cfg_.dsa_topk,
                                   KvExtents::kPage, decode_grid_len, cm.d_kv_pages + lo, cm.d_positions + lo,
                                   cm.idx_q_f32 + lo * cfg_.dsa_idx_heads * cfg_.dsa_idx_dim,
                                   cm.idx_w_f32 + lo * 16, 16,
                                   cm.mtp_idx_k_cache_i8, cm.mtp_idx_k_scale, cm.idx_scores, cm.idx_topk + lo * cfg_.dsa_topk, cm.idx_work);
      } else {
        dsa_indexer_topk_decode(q, rows, cfg_.dsa_idx_heads, cfg_.dsa_idx_dim, cfg_.dsa_topk,
                                KvExtents::kPage, decode_grid_len, cm.d_kv_pages, cm.d_positions,
                                cm.idx_q_f32, cm.idx_w_f32, 16, cm.mtp_idx_k_cache, cm.idx_scores, cm.idx_topk, cm.idx_work);
      }
    }
  }
  if (kv_only) return;
  if (share) exchange_index_rows(rows, true);
  for (int c = 0; c < nc_; ++c) {
    auto &q = fab_.compute(static_cast<size_t>(c));
    auto &cm = *card_[c];
    const auto &mw = cm.mtp;
    const int32_t *topk_ptr = decode_grid_len > 0 ? cm.idx_topk : nullptr;
    if (kv_int8_) {
      const auto ea = dsa_mqa_i8_decode(q, rows, local_q_heads, cfg_.head_dim, KvExtents::kPage, cm.d_kv_pages, cm.d_positions,
                        cm.qkv_f32, dsa_stride, cm.mtp_k_cache_i8, cm.mtp_k_scale,
                        cm.mtp_v_cache_i8, cm.mtp_v_scale, topk_ptr, cfg_.dsa_topk, cm.gdp_o, cm.mqa_work);
      if (c == 0) prof_rec(kProfMtpAttn, ea);
    } else {
      dsa_mqa_decode(q, rows, local_q_heads, cfg_.head_dim, KvExtents::kPage, cm.d_kv_pages, cm.d_positions,
                     cm.qkv_f32, dsa_stride, cm.mtp_k_cache, cm.mtp_v_cache, topk_ptr, cfg_.dsa_topk, cm.gdp_o);
    }
    gemm_card(c, rows, cm.gdp_o, mw.dsa_wo, cm.part_hidden);
  }

  prof_rec(kProfAllReduce, all_reduce(rows, H, &CardMem::part_hidden, &CardMem::y_attn));

  // 3. Residual add + Shared FFN + Shortcut Routed MoE
  const bool fused = rows <= kFusedSumRows;  // one sum for both (part_ffn)
  const size_t ffn_rows = static_cast<size_t>(rows) * H;
  for (int c = 0; c < nc_; ++c) {
    auto &q = fab_.compute(static_cast<size_t>(c));
    auto &cm = *card_[c];
    const auto &mw = cm.mtp;
    residual_add_bf16(q, static_cast<size_t>(rows) * H, cm.mtp_x, cm.y_attn, nullptr, cm.mtp_x);
    rmsnorm_bf16(q, rows, H, cm.mtp_x, mw.ffn_norm, eps, cm.x_ffn);
    gemm_card(c, rows, cm.x_ffn, mw.shared_w1, cm.qkv_f32);
    clamped_relu2_f32_to_bf16(q, static_cast<size_t>(rows) * shared_inter_l, cm.qkv_f32, cm.qkv_bf16, clamp_scale);
    gemm_card(c, rows, cm.qkv_bf16, mw.shared_w2, fused ? cm.part_ffn : cm.part_hidden);
  }
  if (!fused) prof_rec(kProfAllReduce, all_reduce(rows, H, &CardMem::part_hidden, &CardMem::y_sh));
  for (int c = 0; c < nc_; ++c) {
    auto &q = fab_.compute(static_cast<size_t>(c));
    auto &cm = *card_[c];
    const auto &mw = cm.mtp;
    gemm_card(c, rows, cm.x_shortcut, mw.router_gate, cm.router_logits);
    gemm_card(c, rows, cm.x_shortcut, mw.routed_down, cm.part_latent);
    moe_route_sigmoid(q, rows, cfg_.num_experts, cfg_.topk, routed_scale,
                      cm.router_logits, mw.router_bias, cm.topk_ids, cm.topk_weights,
                      cm.part_latent, cm.z_in, cfg_.latent_dim);
    const auto [ew1, ew2] = run_experts(c, rows, mw.exp_w1_data_ptrs, mw.exp_w1_scale_ptrs, mw.exp_w2_data_ptrs, mw.exp_w2_scale_ptrs,
                                        fused ? cm.part_ffn + ffn_rows : cm.part_latent);
    if (c == 0) prof_rec(kProfMtpMoe, ew1);
    if (c == 0) prof_rec(kProfMtpMoe, ew2);
  }
  prof_rec(kProfAllReduce, fused ? all_reduce(rows, H + cfg_.latent_dim, &CardMem::part_ffn, &CardMem::out_ffn)
                                 : all_reduce(rows, cfg_.latent_dim, &CardMem::part_latent, &CardMem::z_out));
  for (int c = 0; c < nc_; ++c) {
    auto &q = fab_.compute(static_cast<size_t>(c));
    auto &cm = *card_[c];
    const auto &mw = cm.mtp;
    rmsnorm_bf16(q, rows, cfg_.latent_dim, fused ? cm.out_ffn + ffn_rows : cm.z_out, mw.routed_norm, eps, cm.z_norm);
    gemm_card(c, rows, cm.z_norm, mw.routed_up, cm.part_hidden);
    residual_add_bf16(q, static_cast<size_t>(rows) * H, cm.mtp_x, fused ? cm.out_ffn : cm.y_sh, cm.part_hidden, cm.mtp_h_out);

    // 4. Gather rows needing draft picks, apply mtp_norm, run the draft head + greedy_pick
    const bf16 *src = cm.mtp_h_out;
    if (d_lm_gather != nullptr) {
      gather_rows_bf16(q, lm_rows, H, cm.mtp_h_out, d_lm_gather[c], cm.mtp_h_gather);
      src = cm.mtp_h_gather;
    }
    rmsnorm_bf16(q, lm_rows, H, src, mw.out_norm, eps, cm.x_attn);
    q.memcpy(cm.mtp_h_chain[out_buf], cm.x_attn, static_cast<size_t>(lm_rows) * H * sizeof(bf16));
    if (cm.draft_codes) {
      k::w4a16_gemm_rows(q, lm_rows, cm.x_attn, cm.draft_codes, cm.draft_scales, cm.logits_f32, cm.vocab_local, H);
    } else {
      gemm_card(c, lm_rows, cm.x_attn, cm.draft_head, cm.logits_f32);
    }
    if (use_noise) {
      k::draft_gumbel(q, cm.logits_f32, cm.vocab_local, lm_rows, cm.vocab_local, cm.vocab_base,
                      0, 0, fixed_slot < 0 ? cm.d_seg_recs : nullptr, k::kSegRec, 1, fixed_slot,
                      cm.d_noise, draft_pass);
    }
    const auto ep = k::greedy_pick(q, cm.logits_f32, cm.vocab_local, lm_rows, cm.vocab_local, cm.vocab_base,
                   cm.pick_scratch, &cm.pick_wire, cm.mtp_tok[out_buf]);
    if (c == 0) prof_rec(kProfMtpPick, ep);
  }
}

void Model::prefill(int slot, const int32_t *tokens, int n, int32_t next_tok) {
  prefill_begin(slot, tokens, n, next_tok);
  prefill_advance(static_cast<int>(cfg_.blocks.size()));
}

void Model::prefill_begin(int slot, const int32_t *tokens, int n, int32_t next_tok) {
  if (pf_.slot >= 0) throw std::logic_error("nemochonk: a prompt call while another one is in parts");
  if (slot < 0 || slot >= slots_) throw std::out_of_range("nemochonk: bad slot");
  if (n <= 0 || n > chunk_) throw std::invalid_argument("nemochonk: prefill n out of range");
  const int64_t pos0 = pos_[static_cast<size_t>(slot)];
  if (pos0 + n > kv_held_tokens(slot)) throw std::runtime_error("nemochonk: a prompt call past the slot's KV");

  pf_.t0 = Clock::now();
  std::vector<int32_t> mapped;
  if (images_) {
    std::vector<int32_t> ids(tokens, tokens + n);
    if (next_tok >= 0) ids.push_back(next_tok);
    mapped.resize(ids.size());
    if (images_->map(ids.data(), static_cast<int>(ids.size()), mapped.data(), reinterpret_cast<uint16_t *>(embed_host_ + static_cast<size_t>(cfg_.vocab) * cfg_.hidden))) {
      tokens = mapped.data();
      if (next_tok >= 0) next_tok = mapped.back();
    }
  }
  if (mtp_loaded_ && mtp_needs_prev_[static_cast<size_t>(slot)]) {
    mtp_needs_prev_[static_cast<size_t>(slot)] = false;
    if (pos0 > 0) run_mtp_prefill_kv(slot, pos0 - 1, 1, tokens, /*from_last_h=*/true);
  }
  const int pp = prefill_tok_parity_;
  prefill_tok_parity_ ^= 1;
  for (auto &ev : h_prefill_tok_evs_[pp]) ev.wait();
  h_prefill_tok_evs_[pp].clear();
  std::memcpy(h_prefill_tokens_[pp], tokens, static_cast<size_t>(n) * sizeof(int32_t));
  for (int c = 0; c < nc_; ++c) {
    auto &q = fab_.compute(static_cast<size_t>(c));
    h_prefill_tok_evs_[pp].push_back(q.memcpy(card_[c]->d_tokens, h_prefill_tokens_[pp], static_cast<size_t>(n) * sizeof(int32_t)));
    auto ee = k::embed_gather(q, embed_host_, card_[c]->d_tokens, n, cfg_.hidden, cfg_.num_residuals, card_[c]->R);
    if (c == 0) prof_rec(kProfEmbed, ee);
  }
  pf_.slot = slot;
  pf_.tokens.assign(tokens, tokens + n);
  pf_.next = next_tok;
  pf_.block = 0;
}

bool Model::prefill_advance(int blocks) {
  if (pf_.slot < 0 || blocks < 1) throw std::logic_error("nemochonk: no prompt call in parts");
  const int slot = pf_.slot, n = static_cast<int>(pf_.tokens.size());
  const int32_t *tokens = pf_.tokens.data(), next_tok = pf_.next;
  const int64_t pos0 = pos_[static_cast<size_t>(slot)];
  if (pf_.block > 0)
    for (int c = 0; c < nc_; ++c) fab_.compute(static_cast<size_t>(c)).memcpy(card_[c]->R, card_[c]->R_part, part_state_bytes());
  run_blocks(n, true, slot, pos0, 0, 0, 0, pf_.block, static_cast<size_t>(blocks));
  pf_.block += static_cast<size_t>(blocks);
  if (pf_.block < cfg_.blocks.size()) {
    for (int c = 0; c < nc_; ++c) fab_.compute(static_cast<size_t>(c)).memcpy(card_[c]->R_part, card_[c]->R, part_state_bytes());
    for (int c = 0; c < nc_; ++c) fab_.compute(static_cast<size_t>(c)).wait();  // the engine times each part
    return false;
  }
  pf_.slot = -1;
  run_head(n, 1, /*save_prefill_h=*/mtp_loaded_, /*save_last_slot=*/mtp_loaded_ ? slot : -1, false);
  if (mtp_loaded_) {
    const int kv_rows = (next_tok >= 0) ? n : (n - 1);
    if (kv_rows > 0) {
      std::vector<int32_t> nxt(static_cast<size_t>(kv_rows));
      for (int i = 0; i < n - 1; ++i) nxt[static_cast<size_t>(i)] = tokens[i + 1];
      if (next_tok >= 0) nxt[static_cast<size_t>(n - 1)] = next_tok;
      run_mtp_prefill_kv(slot, pos0, kv_rows, nxt.data());
    }
  }
  // The engine times this call to size the next one while other requests decode (BatchConfig::prefill_stall_ms).
  for (int c = 0; c < nc_; ++c) fab_.compute(static_cast<size_t>(c)).wait();
  prof_flush("prefill", n, pos0, pf_.t0);
  pos_[static_cast<size_t>(slot)] = pos0 + n;
  return true;
}

int32_t Model::prefill_pick() {
  int32_t tok = 0;
  auto &q = fab_.compute(0);
  q.memcpy(&tok, card_[0]->d_picks, sizeof(int32_t)).wait();
  for (int c = 1; c < nc_; ++c) fab_.compute(static_cast<size_t>(c)).wait();
  for (int i = 0; i < 2; ++i) {
    h_prefill_tok_evs_[i].clear();
    h_mtp_tok_evs_[i].clear();
  }
  h_meta_evs_.clear();
  return tok;
}

void Model::prefill_logits(std::vector<float> &row) {
  const size_t V = static_cast<size_t>(cfg_.vocab);
  const size_t vpc = static_cast<size_t>(card_[0]->vocab_local);
  const size_t max_dec_rows = static_cast<size_t>(std::max(slots_, kMaxVerifyRows));
  row.resize(V);
  for (int c = 0; c < nc_; ++c) {
    fab_.compute(static_cast<size_t>(c))
        .memcpy(h_logits_ + static_cast<size_t>(c) * max_dec_rows * vpc, card_[c]->logits_f32, vpc * sizeof(float));
  }
  for (int c = 0; c < nc_; ++c) {
    fab_.compute(static_cast<size_t>(c)).wait();
    k::bf16_round_floats(h_logits_ + static_cast<size_t>(c) * max_dec_rows * vpc,
                         row.data() + card_[c]->vocab_base, vpc);
  }
  for (int i = 0; i < 2; ++i) {
    h_prefill_tok_evs_[i].clear();
    h_mtp_tok_evs_[i].clear();
  }
  h_meta_evs_.clear();
}

void Model::step(const std::vector<int> &slots, const int32_t *tokens) {
  const int batch = static_cast<int>(slots.size());
  if (batch <= 0 || batch > slots_) throw std::invalid_argument("nemochonk: step batch out of range");
  wait_meta_evs();
  int64_t max_len = 0;
  for (int b = 0; b < batch; ++b) {
    const int s = slots[static_cast<size_t>(b)];
    if (s < 0 || s >= slots_) throw std::out_of_range("nemochonk: bad slot in step");
    h_tokens_[b] = tokens[b];
    h_slots_[b] = s;
    h_kv_pages_[b] = kv_page(s);
    h_positions_[b] = pos_[static_cast<size_t>(s)];
    if (h_positions_[b] >= kv_held_tokens(s)) throw std::runtime_error("nemochonk: a step past the slot's KV");
    max_len = std::max(max_len, h_positions_[b] + 1);
  }
  int sparse_bucket = 0;
  int64_t decode_grid_len = 0;
  if (max_len > cfg_.dsa_topk) {
    decode_grid_len = std::min<int64_t>(cap_, static_cast<int64_t>(cfg_.dsa_topk) * 2);
    sparse_bucket = 1;
    while (decode_grid_len < max_len && decode_grid_len < cap_) {
      decode_grid_len = std::min<int64_t>(cap_, decode_grid_len * 2);
      ++sparse_bucket;
    }
    ensure_index_scores();
  }

  // Fast path: SYCL command_graph replay for BOTH short context (bucket 0) and sparse long context up to 1M!
  if (use_graphs_) {
    namespace sx = sycl::ext::oneapi::experimental;
    if (!graphs_) graphs_ = std::make_unique<Graphs>();
    const auto key = std::make_tuple(batch, batch <= 8 ? wire_parity_ : rows_wire_parity_, sparse_bucket);
    auto it = graphs_->map.find(key);
    if (it == graphs_->map.end()) {
      graph_room();
      const int start_par = wire_parity_, start_rows_par = rows_wire_parity_;
      std::vector<sx::command_graph<sx::graph_state::modifiable>> g;
      g.reserve(static_cast<size_t>(nc_));
      for (int c = 0; c < nc_; ++c) {
        g.emplace_back(fab_.compute(static_cast<size_t>(c)).get_context(),
                       fab_.compute(static_cast<size_t>(c)).get_device());
      }
      for (int c = 0; c < nc_; ++c) g[static_cast<size_t>(c)].begin_recording(fab_.compute(static_cast<size_t>(c)));
      try {
        for (int c = 0; c < nc_; ++c) {
          auto &q = fab_.compute(static_cast<size_t>(c));
          q.memcpy(card_[c]->d_tokens, h_tokens_, static_cast<size_t>(batch) * sizeof(int32_t));
          q.memcpy(card_[c]->d_slots, h_slots_, static_cast<size_t>(batch) * sizeof(int32_t));
          q.memcpy(card_[c]->d_kv_pages, h_kv_pages_, static_cast<size_t>(batch) * sizeof(int32_t));
          q.memcpy(card_[c]->d_positions, h_positions_, static_cast<size_t>(batch) * sizeof(int64_t));
          k::embed_gather(q, embed_host_, card_[c]->d_tokens, batch, cfg_.hidden, cfg_.num_residuals, card_[c]->R);
        }
        run_blocks(batch, false, -1, 0, decode_grid_len);
        run_head(batch, 0);
      } catch (...) {
        wire_parity_ = start_par;
        rows_wire_parity_ = start_rows_par;
        for (int c = 0; c < nc_; ++c) g[static_cast<size_t>(c)].end_recording();
        throw;
      }
      for (int c = 0; c < nc_; ++c) g[static_cast<size_t>(c)].end_recording();
      Graphs::Entry ent;
      ent.end_wire_parity = wire_parity_;
      ent.end_rows_wire_parity = rows_wire_parity_;
      wire_parity_ = start_par;
      rows_wire_parity_ = start_rows_par;
      ent.exec.reserve(static_cast<size_t>(nc_));
      for (int c = 0; c < nc_; ++c) ent.exec.push_back(g[static_cast<size_t>(c)].finalize());
      it = graphs_->map.emplace(key, std::move(ent)).first;
    }
    for (int c = 0; c < nc_; ++c)
      h_meta_evs_.push_back(fab_.compute(static_cast<size_t>(c)).ext_oneapi_graph(it->second.exec[static_cast<size_t>(c)]));
    wire_parity_ = it->second.end_wire_parity;
    rows_wire_parity_ = it->second.end_rows_wire_parity;
    last_rows_ = batch;
    last_pick_row_ = 0;
    for (int b = 0; b < batch; ++b) pos_[static_cast<size_t>(h_slots_[b])]++;
    return;
  }

  const auto t0 = Clock::now();
  for (int c = 0; c < nc_; ++c) {
    auto &q = fab_.compute(static_cast<size_t>(c));
    h_meta_evs_.push_back(q.memcpy(card_[c]->d_tokens, h_tokens_, static_cast<size_t>(batch) * sizeof(int32_t)));
    h_meta_evs_.push_back(q.memcpy(card_[c]->d_slots, h_slots_, static_cast<size_t>(batch) * sizeof(int32_t)));
    h_meta_evs_.push_back(q.memcpy(card_[c]->d_kv_pages, h_kv_pages_, static_cast<size_t>(batch) * sizeof(int32_t)));
    h_meta_evs_.push_back(q.memcpy(card_[c]->d_positions, h_positions_, static_cast<size_t>(batch) * sizeof(int64_t)));
    auto ee = k::embed_gather(q, embed_host_, card_[c]->d_tokens, batch, cfg_.hidden, cfg_.num_residuals, card_[c]->R);
    if (c == 0) prof_rec(kProfEmbed, ee);
  }
  run_blocks(batch, false, -1, 0, decode_grid_len);
  run_head(batch, 0);
  prof_flush("decode", batch, max_len, t0);
  for (int b = 0; b < batch; ++b) pos_[static_cast<size_t>(h_slots_[b])]++;
}

void Model::picks(int rows, int32_t *out) {
  auto &q = fab_.compute(0);
  q.memcpy(out, card_[0]->d_picks, static_cast<size_t>(rows) * sizeof(int32_t)).wait();
  for (int c = 1; c < nc_; ++c) fab_.compute(static_cast<size_t>(c)).wait();
  h_meta_evs_.clear();
}

void Model::logits(int rows, std::vector<float> &out) {
  const size_t V = static_cast<size_t>(cfg_.vocab);
  const size_t vpc = static_cast<size_t>(card_[0]->vocab_local);
  const size_t max_dec_rows = static_cast<size_t>(std::max(slots_, kMaxVerifyRows));
  if (rows < 1 || static_cast<size_t>(rows) > max_dec_rows)
    throw std::invalid_argument("nemochonk: logits rows out of range");
  out.resize(static_cast<size_t>(rows) * V);
  for (int c = 0; c < nc_; ++c) {
    fab_.compute(static_cast<size_t>(c))
        .memcpy(h_logits_ + static_cast<size_t>(c) * max_dec_rows * vpc, card_[c]->logits_f32,
                static_cast<size_t>(rows) * vpc * sizeof(float));
  }
  for (int c = 0; c < nc_; ++c) {
    fab_.compute(static_cast<size_t>(c)).wait();
    const float *src = h_logits_ + static_cast<size_t>(c) * max_dec_rows * vpc;
    const size_t base = static_cast<size_t>(card_[c]->vocab_base);
    for (int r = 0; r < rows; ++r) {
      k::bf16_round_floats(src + static_cast<size_t>(r) * vpc,
                           out.data() + static_cast<size_t>(r) * V + base, vpc);
    }
  }
  h_meta_evs_.clear();
}

int Model::logits_cands(int rows, int T, std::vector<int32_t> &ids, std::vector<float> &vals) {
  std::vector<const float *> ptrs;
  for (int c = 0; c < nc_; ++c) ptrs.push_back(card_[c]->logits_f32);
  const int n = cands_->run(ptrs, rows, T, ids, vals);
  h_meta_evs_.clear();
  return n;
}

void Model::draft_sampling(int slot, uint64_t key, uint64_t pos, float inv_t) {
  if (!mtp_loaded_ || slot < 0 || slot >= slots_ || !h_noise_) return;
  wait_meta_evs();
  h_noise_[slot] = {key, pos, inv_t, {0.0f, 0.0f, 0.0f}};
  noise_any_ = false;
  for (int s = 0; s < slots_; ++s) noise_any_ |= (h_noise_[s].inv_t > 0.0f);
}

std::vector<int32_t> Model::first_drafts(int slot, int32_t first, int depth) {
  if (!mtp_loaded_ || slot < 0 || slot >= slots_) return {};
  const int64_t p_last = pos_[static_cast<size_t>(slot)] - 1;
  if (p_last < 0) return {};
  const int max_d = static_cast<int>(std::min<int64_t>(std::clamp(depth, 0, mtp_depth_), std::max<int64_t>(0, cap_ - pos_[static_cast<size_t>(slot)] - 1)));
  const int H = cfg_.hidden;

  auto calc_grid_len = [&](int64_t pos_val) -> int64_t {
    if (pos_val + 1 <= cfg_.dsa_topk) return 0;
    ensure_index_scores();
    return std::min<int64_t>(cap_, pos_val + 1);
  };

  wait_meta_evs();
  const auto t0 = Clock::now();
  const bool use_noise = (max_d > 0 && h_noise_ != nullptr && h_noise_[slot].inv_t > 0.0f);
  // Pass 1: (last_h_slots[slot], first) at MTP KV pos = p_last (distinct chain slot per depth avoids H2D overwrite race)
  h_tokens_[0] = first;
  h_slots_[0] = slot;
  h_kv_pages_[0] = kv_page(slot);
  h_positions_chain_[0] = p_last;
  for (int d = 1; d < max_d; ++d) h_positions_chain_[d] = p_last + d;
  const bf16 *h_ptrs[kMaxCards];
  const int32_t *t_ptrs[kMaxCards];
  for (int c = 0; c < nc_; ++c) {
    auto &q = fab_.compute(static_cast<size_t>(c));
    q.memcpy(card_[c]->d_tokens, h_tokens_, sizeof(int32_t));
    q.memcpy(card_[c]->d_slots, h_slots_, sizeof(int32_t));
    q.memcpy(card_[c]->d_kv_pages, h_kv_pages_, sizeof(int32_t));
    q.memcpy(card_[c]->d_positions, h_positions_chain_, sizeof(int64_t));
    if (use_noise) q.memcpy(card_[c]->d_noise, h_noise_, static_cast<size_t>(slots_) * sizeof(k::DraftNoiseRec));
    h_ptrs[c] = card_[c]->last_h_slots + static_cast<size_t>(slot) * H;
    t_ptrs[c] = card_[c]->d_tokens;
  }
  run_mtp_step(1, /*kv_only=*/(max_d == 0), 1, nullptr, h_ptrs, t_ptrs, 0, calc_grid_len(p_last), 0, slot, use_noise);
  if (max_d == 0) {
    for (int c = 0; c < nc_; ++c) fab_.compute(static_cast<size_t>(c)).wait();
    return {};
  }

  std::vector<int32_t> out(static_cast<size_t>(max_d));
  fab_.compute(0).memcpy(&out[0], card_[0]->mtp_tok[0], sizeof(int32_t));
  int cur_buf = 0;
  for (int d = 1; d < max_d; ++d) {
    const int nxt_buf = cur_buf ^ 1;
    const int64_t p_d = p_last + d;
    for (int c = 0; c < nc_; ++c) {
      fab_.compute(static_cast<size_t>(c)).memcpy(card_[c]->d_positions, h_positions_chain_ + d, sizeof(int64_t));
      h_ptrs[c] = card_[c]->mtp_h_chain[cur_buf];
      t_ptrs[c] = card_[c]->mtp_tok[cur_buf];
    }
    run_mtp_step(1, false, 1, nullptr, h_ptrs, t_ptrs, nxt_buf, calc_grid_len(p_d), d, slot, use_noise);
    fab_.compute(0).memcpy(&out[static_cast<size_t>(d)], card_[0]->mtp_tok[nxt_buf], sizeof(int32_t));
    cur_buf = nxt_buf;
  }
  prof_flush("first_drafts", 1, p_last, t0);
  for (int c = 0; c < nc_; ++c) fab_.compute(static_cast<size_t>(c)).wait();
  return out;
}

void Model::verify_batch(const std::vector<VerifySeg> &segs) {
  if (!mtp_loaded_) throw std::runtime_error("nemochonk: verify_batch called without MTP loaded");
  const int n_segs = static_cast<int>(segs.size());
  if (n_segs <= 0 || n_segs > slots_) throw std::invalid_argument("nemochonk: verify_batch bad n_segs");
  const int seg_rows = segs[0].rows;
  const int total_rows = n_segs * seg_rows;
  if (seg_rows <= 0 || total_rows > kMaxVerifyRows)
    throw std::invalid_argument("nemochonk: verify_batch total_rows exceeds kMaxVerifyRows");

  wait_meta_evs();

  verify_slots_.resize(static_cast<size_t>(n_segs));
  verify_pos0_.resize(static_cast<size_t>(n_segs));
  verify_seg_rows_ = seg_rows;

  int64_t max_len = 0;
  for (int s = 0; s < n_segs; ++s) {
    if (segs[static_cast<size_t>(s)].rows != seg_rows)
      throw std::invalid_argument("nemochonk: verify_batch requires uniform seg_rows");
    const int slot = segs[static_cast<size_t>(s)].slot;
    if (slot < 0 || slot >= slots_) throw std::out_of_range("nemochonk: bad slot in verify_batch");
    const int64_t p0 = pos_[static_cast<size_t>(slot)];
    if (p0 + seg_rows > kv_held_tokens(slot)) throw std::runtime_error("nemochonk: a verify past the slot's KV");
    verify_slots_[static_cast<size_t>(s)] = slot;
    verify_pos0_[static_cast<size_t>(s)] = p0;
    h_seg_slots_[s] = slot;
    for (int j = 0; j < seg_rows; ++j) {
      const int row = s * seg_rows + j;
      h_tokens_[row] = segs[static_cast<size_t>(s)].tokens[j];
      h_slots_[row] = slot;
      h_kv_pages_[row] = kv_page(slot);
      h_positions_[row] = p0 + j;
    }
    max_len = std::max(max_len, p0 + seg_rows);
  }

  int sparse_bucket = 0;
  int64_t decode_grid_len = 0;
  if (max_len > cfg_.dsa_topk) {
    decode_grid_len = std::min<int64_t>(cap_, static_cast<int64_t>(cfg_.dsa_topk) * 2);
    sparse_bucket = 1;
    while (decode_grid_len < max_len && decode_grid_len < cap_) {
      decode_grid_len = std::min<int64_t>(cap_, decode_grid_len * 2);
      ++sparse_bucket;
    }
    ensure_index_scores();
  }

  if (use_graphs_ && total_rows <= kMaxVerifyRows) {
    namespace sx = sycl::ext::oneapi::experimental;
    if (!graphs_) graphs_ = std::make_unique<Graphs>();
    const int start_p = (total_rows <= 8) ? wire_parity_ : rows_wire_parity_;
    const auto key = std::make_tuple(n_segs, seg_rows, start_p, sparse_bucket);
    auto it = graphs_->verify_map.find(key);
    if (it == graphs_->verify_map.end()) {
      graph_room();
      const int saved_wp = wire_parity_;
      const int saved_rwp = rows_wire_parity_;
      std::vector<sx::command_graph<sx::graph_state::modifiable>> g;
      g.reserve(static_cast<size_t>(nc_));
      for (int c = 0; c < nc_; ++c) {
        g.emplace_back(fab_.compute(static_cast<size_t>(c)).get_context(),
                       fab_.compute(static_cast<size_t>(c)).get_device());
      }
      for (int c = 0; c < nc_; ++c) g[static_cast<size_t>(c)].begin_recording(fab_.compute(static_cast<size_t>(c)));
      try {
        for (int c = 0; c < nc_; ++c) {
          auto &q = fab_.compute(static_cast<size_t>(c));
          q.memcpy(card_[c]->d_tokens, h_tokens_, static_cast<size_t>(total_rows) * sizeof(int32_t));
          q.memcpy(card_[c]->d_slots, h_slots_, static_cast<size_t>(total_rows) * sizeof(int32_t));
          q.memcpy(card_[c]->d_kv_pages, h_kv_pages_, static_cast<size_t>(total_rows) * sizeof(int32_t));
          q.memcpy(card_[c]->d_positions, h_positions_, static_cast<size_t>(total_rows) * sizeof(int64_t));
          q.memcpy(card_[c]->d_seg_slots, h_seg_slots_, static_cast<size_t>(n_segs) * sizeof(int32_t));
          k::embed_gather(q, embed_host_, card_[c]->d_tokens, total_rows, cfg_.hidden, cfg_.num_residuals, card_[c]->R);
        }
        run_blocks(total_rows, false, -1, 0, decode_grid_len, n_segs, seg_rows);
        run_head(total_rows, 0, false, -1, /*save_verify_h=*/true);
      } catch (...) {
        wire_parity_ = saved_wp;
        rows_wire_parity_ = saved_rwp;
        for (int c = 0; c < nc_; ++c) g[static_cast<size_t>(c)].end_recording();
        throw;
      }
      for (int c = 0; c < nc_; ++c) g[static_cast<size_t>(c)].end_recording();
      Graphs::Entry ent;
      ent.end_wire_parity = wire_parity_;
      ent.end_rows_wire_parity = rows_wire_parity_;
      wire_parity_ = saved_wp;
      rows_wire_parity_ = saved_rwp;
      ent.exec.reserve(static_cast<size_t>(nc_));
      for (int c = 0; c < nc_; ++c) ent.exec.push_back(g[static_cast<size_t>(c)].finalize());
      it = graphs_->verify_map.emplace(key, std::move(ent)).first;
    }
    for (int c = 0; c < nc_; ++c)
      h_meta_evs_.push_back(fab_.compute(static_cast<size_t>(c)).ext_oneapi_graph(it->second.exec[static_cast<size_t>(c)]));
    wire_parity_ = it->second.end_wire_parity;
    rows_wire_parity_ = it->second.end_rows_wire_parity;
    last_rows_ = total_rows;
    last_pick_row_ = 0;
    return;
  }

  const auto t0 = Clock::now();
  for (int c = 0; c < nc_; ++c) {
    auto &q = fab_.compute(static_cast<size_t>(c));
    h_meta_evs_.push_back(q.memcpy(card_[c]->d_tokens, h_tokens_, static_cast<size_t>(total_rows) * sizeof(int32_t)));
    h_meta_evs_.push_back(q.memcpy(card_[c]->d_slots, h_slots_, static_cast<size_t>(total_rows) * sizeof(int32_t)));
    h_meta_evs_.push_back(q.memcpy(card_[c]->d_kv_pages, h_kv_pages_, static_cast<size_t>(total_rows) * sizeof(int32_t)));
    h_meta_evs_.push_back(q.memcpy(card_[c]->d_positions, h_positions_, static_cast<size_t>(total_rows) * sizeof(int64_t)));
    h_meta_evs_.push_back(q.memcpy(card_[c]->d_seg_slots, h_seg_slots_, static_cast<size_t>(n_segs) * sizeof(int32_t)));
    k::embed_gather(q, embed_host_, card_[c]->d_tokens, total_rows, cfg_.hidden, cfg_.num_residuals, card_[c]->R);
  }
  run_blocks(total_rows, false, -1, 0, decode_grid_len, n_segs, seg_rows);
  run_head(total_rows, 0, false, -1, /*save_verify_h=*/true);
  prof_flush("verify", total_rows, max_len, t0);
  last_rows_ = total_rows;
  last_pick_row_ = 0;
}

std::vector<std::vector<int32_t>> Model::accept_batch(const std::vector<AcceptSeg> &acc) {
  const int n_segs = static_cast<int>(verify_slots_.size());
  if (static_cast<int>(acc.size()) != n_segs)
    throw std::invalid_argument("nemochonk: accept_batch size mismatch");
  wait_meta_evs();

  const int H = cfg_.hidden;
  const int local_gdp_heads = cfg_.gdp_qk_heads / nc_;
  const int qkv_ch_l = local_gdp_heads * (cfg_.gdp_qk_dim * (1 + cfg_.gdp_householder) + cfg_.gdp_v_dim * cfg_.gdp_householder);
  const size_t state_elems = static_cast<size_t>(local_gdp_heads) * cfg_.gdp_v_dim * cfg_.gdp_qk_dim;

  // 1. Prepare host-pinned commit + Pass 1..max_depth metadata (allows single command_graph replay!).
  int total_kept = 0;
  int max_depth = 0;
  int64_t max_len_all = 0;
  std::vector<int> seg_max_d(static_cast<size_t>(n_segs), 0);
  for (int s = 0; s < n_segs; ++s) {
    const int keep = std::clamp(acc[static_cast<size_t>(s)].keep, 1, verify_seg_rows_);
    const int slot = verify_slots_[static_cast<size_t>(s)];
    const int64_t p0 = verify_pos0_[static_cast<size_t>(s)];
    h_seg_slots_[s] = slot;
    h_seg_keep_[s] = keep;
    h_slots_chain_[s] = slot;
    h_kv_pages_chain_[s] = kv_page(slot);
    h_seg_recs_[static_cast<size_t>(s) * k::kSegRec + k::kSegSlot] = slot;
    pos_[static_cast<size_t>(slot)] = p0 + keep;

    for (int j = 0; j < keep; ++j) {
      h_gather_rows_[total_kept] = s * verify_seg_rows_ + j;
      h_tokens_[total_kept] = acc[static_cast<size_t>(s)].next[j];
      h_slots_[total_kept] = slot;
      h_kv_pages_[total_kept] = kv_page(slot);
      h_positions_[total_kept] = p0 + j;
      ++total_kept;
    }
    h_lm_gather_[s] = total_kept - 1;

    const int avail = static_cast<int>(std::max<int64_t>(0, cap_ - pos_[static_cast<size_t>(slot)] - 1));
    const int d = std::min(std::clamp(acc[static_cast<size_t>(s)].depth, 0, mtp_depth_), avail);
    seg_max_d[static_cast<size_t>(s)] = d;
    max_depth = std::max(max_depth, d);
    max_len_all = std::max(max_len_all, p0 + keep + std::max(0, d - 1));
  }
  for (int d = 1; d < max_depth; ++d) {
    for (int s = 0; s < n_segs; ++s) {
      const int slot = verify_slots_[static_cast<size_t>(s)];
      h_positions_chain_[static_cast<size_t>(d) * kMaxVerifyRows + s] = std::min(cap_ - 1, pos_[static_cast<size_t>(slot)] - 1 + d);  // a segment at its limit drafts in the row it has
    }
  }

  int sparse_bucket = 0;
  int64_t decode_grid_len = 0;
  if (max_len_all > cfg_.dsa_topk) {
    decode_grid_len = std::min<int64_t>(cap_, static_cast<int64_t>(cfg_.dsa_topk) * 2);
    sparse_bucket = 1;
    while (decode_grid_len < max_len_all && decode_grid_len < cap_) {
      decode_grid_len = std::min<int64_t>(cap_, decode_grid_len * 2);
      ++sparse_bucket;
    }
    ensure_index_scores();
  }

  const bool use_noise = (noise_any_ && max_depth > 0);
  auto emit_accept_body = [&]() {
    for (int c = 0; c < nc_; ++c) {
      auto &q = fab_.compute(static_cast<size_t>(c));
      auto &cm = *card_[c];
      q.memcpy(cm.d_seg_slots, h_seg_slots_, static_cast<size_t>(n_segs) * sizeof(int32_t));
      q.memcpy(cm.d_seg_keep, h_seg_keep_, static_cast<size_t>(n_segs) * sizeof(int32_t));
      if (use_noise) {
        q.memcpy(cm.d_seg_recs, h_seg_recs_, static_cast<size_t>(n_segs) * k::kSegRec * sizeof(int32_t));
        q.memcpy(cm.d_noise, h_noise_, static_cast<size_t>(slots_) * sizeof(k::DraftNoiseRec));
      }
      gdp_commit_all(q, cfg_.n_linear, n_segs, verify_seg_rows_, qkv_ch_l, state_elems,
                     cm.d_seg_slots, cm.d_seg_keep,
                     cm.gdp_conv_snap_ptrs, cm.gdp_conv_state_ptrs,
                     cm.gdp_ssm_snap_ptrs, cm.gdp_ssm_state_ptrs);
      q.memcpy(cm.d_gather_rows, h_gather_rows_, static_cast<size_t>(total_kept) * sizeof(int32_t));
      gather_rows_bf16(q, total_kept, H, cm.verify_h, cm.d_gather_rows, cm.mtp_h_in);
      q.memcpy(cm.d_tokens, h_tokens_, static_cast<size_t>(total_kept) * sizeof(int32_t));
      q.memcpy(cm.d_slots, h_slots_, static_cast<size_t>(total_kept) * sizeof(int32_t));
      q.memcpy(cm.d_kv_pages, h_kv_pages_, static_cast<size_t>(total_kept) * sizeof(int32_t));
      q.memcpy(cm.d_positions, h_positions_, static_cast<size_t>(total_kept) * sizeof(int64_t));
      if (max_depth > 0 && total_kept != n_segs) {
        q.memcpy(cm.d_gather_rows, h_lm_gather_, static_cast<size_t>(n_segs) * sizeof(int32_t));
      }
    }
    const bf16 *h_ptrs[kMaxCards] = {};
    const int32_t *t_ptrs[kMaxCards] = {}, *g_ptrs[kMaxCards] = {};
    for (int c = 0; c < nc_; ++c) h_ptrs[c] = card_[c]->mtp_h_in, t_ptrs[c] = card_[c]->d_tokens, g_ptrs[c] = card_[c]->d_gather_rows;
    run_mtp_step(total_kept, /*kv_only=*/(max_depth == 0), n_segs, (total_kept == n_segs ? nullptr : g_ptrs),
                 h_ptrs, t_ptrs, 0, decode_grid_len, 0, -1, use_noise);
    if (max_depth == 0) return;

    fab_.compute(0).memcpy(card_[0]->d_draft_out, card_[0]->mtp_tok[0], static_cast<size_t>(n_segs) * sizeof(int32_t));
    int cur_buf = 0;
    for (int d = 1; d < max_depth; ++d) {
      const int nxt_buf = cur_buf ^ 1;
      for (int c = 0; c < nc_; ++c) {
        auto &q = fab_.compute(static_cast<size_t>(c));
        q.memcpy(card_[c]->d_slots, h_slots_chain_, static_cast<size_t>(n_segs) * sizeof(int32_t));
        q.memcpy(card_[c]->d_kv_pages, h_kv_pages_chain_, static_cast<size_t>(n_segs) * sizeof(int32_t));
        q.memcpy(card_[c]->d_positions, h_positions_chain_ + static_cast<size_t>(d) * kMaxVerifyRows,
                 static_cast<size_t>(n_segs) * sizeof(int64_t));
        h_ptrs[c] = card_[c]->mtp_h_chain[cur_buf];
        t_ptrs[c] = card_[c]->mtp_tok[cur_buf];
      }
      run_mtp_step(n_segs, false, n_segs, nullptr, h_ptrs, t_ptrs, nxt_buf, decode_grid_len, d, -1, use_noise);
      fab_.compute(0).memcpy(card_[0]->d_draft_out + static_cast<size_t>(d) * static_cast<size_t>(n_segs),
                             card_[0]->mtp_tok[nxt_buf], static_cast<size_t>(n_segs) * sizeof(int32_t));
      cur_buf = nxt_buf;
    }
  };

  if (use_graphs_ && total_kept <= kMaxVerifyRows) {
    namespace sx = sycl::ext::oneapi::experimental;
    if (!graphs_) graphs_ = std::make_unique<Graphs>();
    const int start_p = (wire_parity_ << 1) | rows_wire_parity_;
    const auto key = std::make_tuple(n_segs, verify_seg_rows_, total_kept, max_depth, start_p, sparse_bucket, use_noise ? 1 : 0);
    auto it = graphs_->accept_map.find(key);
    if (it == graphs_->accept_map.end()) {
      graph_room();
      const int saved_wp = wire_parity_;
      const int saved_rwp = rows_wire_parity_;
      std::vector<sx::command_graph<sx::graph_state::modifiable>> g;
      g.reserve(static_cast<size_t>(nc_));
      for (int c = 0; c < nc_; ++c) {
        g.emplace_back(fab_.compute(static_cast<size_t>(c)).get_context(),
                       fab_.compute(static_cast<size_t>(c)).get_device());
      }
      for (int c = 0; c < nc_; ++c) g[static_cast<size_t>(c)].begin_recording(fab_.compute(static_cast<size_t>(c)));
      try {
        emit_accept_body();
      } catch (...) {
        wire_parity_ = saved_wp;
        rows_wire_parity_ = saved_rwp;
        for (int c = 0; c < nc_; ++c) g[static_cast<size_t>(c)].end_recording();
        throw;
      }
      for (int c = 0; c < nc_; ++c) g[static_cast<size_t>(c)].end_recording();
      Graphs::Entry ent;
      ent.end_wire_parity = wire_parity_;
      ent.end_rows_wire_parity = rows_wire_parity_;
      wire_parity_ = saved_wp;
      rows_wire_parity_ = saved_rwp;
      ent.exec.reserve(static_cast<size_t>(nc_));
      for (int c = 0; c < nc_; ++c) ent.exec.push_back(g[static_cast<size_t>(c)].finalize());
      it = graphs_->accept_map.emplace(key, std::move(ent)).first;
    }
    for (int c = 0; c < nc_; ++c) fab_.compute(static_cast<size_t>(c)).ext_oneapi_graph(it->second.exec[static_cast<size_t>(c)]);
    wire_parity_ = it->second.end_wire_parity;
    rows_wire_parity_ = it->second.end_rows_wire_parity;
  } else {
    const auto t0 = Clock::now();
    emit_accept_body();
    prof_flush("accept", total_kept, max_len_all, t0);
  }

  std::vector<std::vector<int32_t>> out(static_cast<size_t>(n_segs));
  if (max_depth == 0) {
    // Save last hidden state for finishing segments so live prefix resume has exact last_h_slots.
    for (int s = 0; s < n_segs; ++s) {
      const int slot = verify_slots_[static_cast<size_t>(s)];
      const int row = h_lm_gather_[s];
      for (int c = 0; c < nc_; ++c) {
        fab_.compute(static_cast<size_t>(c))
            .memcpy(card_[c]->last_h_slots + static_cast<size_t>(slot) * H,
                    card_[c]->mtp_h_in + static_cast<size_t>(row) * H,
                    static_cast<size_t>(H) * sizeof(bf16));
      }
    }
    for (int c = 0; c < nc_; ++c) fab_.compute(static_cast<size_t>(c)).wait();
    return out;
  }

  std::vector<int32_t> draft_grid(static_cast<size_t>(max_depth) * static_cast<size_t>(n_segs));
  fab_.compute(0).memcpy(draft_grid.data(), card_[0]->d_draft_out, draft_grid.size() * sizeof(int32_t)).wait();
  for (int c = 1; c < nc_; ++c) fab_.compute(static_cast<size_t>(c)).wait();

  // Save last hidden state for any individual finishing segment in a mixed batch.
  bool saved_any_last_h = false;
  for (int s = 0; s < n_segs; ++s) {
    if (acc[static_cast<size_t>(s)].depth == 0) {
      const int slot = verify_slots_[static_cast<size_t>(s)];
      const int row = h_lm_gather_[s];
      for (int c = 0; c < nc_; ++c) {
        fab_.compute(static_cast<size_t>(c))
            .memcpy(card_[c]->last_h_slots + static_cast<size_t>(slot) * H,
                    card_[c]->mtp_h_in + static_cast<size_t>(row) * H,
                    static_cast<size_t>(H) * sizeof(bf16));
      }
      saved_any_last_h = true;
    }
  }
  if (saved_any_last_h) {
    for (int c = 0; c < nc_; ++c) fab_.compute(static_cast<size_t>(c)).wait();
  }

  for (int s = 0; s < n_segs; ++s) {
    const int d = seg_max_d[static_cast<size_t>(s)];
    out[static_cast<size_t>(s)].resize(static_cast<size_t>(d));
    for (int j = 0; j < d; ++j) {
      out[static_cast<size_t>(s)][static_cast<size_t>(j)] =
          draft_grid[static_cast<size_t>(j) * static_cast<size_t>(n_segs) + static_cast<size_t>(s)];
    }
  }
  return out;
}

int Model::snap_slot() {
  for (int i = 0; i < snap_cap_; ++i) {
    SnapEntry &sn = snaps_[static_cast<size_t>(i)];
    if (sn.used || sn.lease.use_count() > 1) continue;
    for (int c = 0; c < nc_; ++c)
      if (!sn.host_buf[c]) sn.host_buf[c] = static_cast<uint8_t *>(fab_.alloc_host(snap_card_bytes_));
    return i;
  }
  return -1;
}

int Model::snap_save(int slot) {
  if (snap_cap_ <= 0 || slot < 0 || slot >= slots_ || pos_[static_cast<size_t>(slot)] <= 0) return -1;
  const int id = snap_slot();
  if (id < 0) return -1;
  auto &sn = snaps_[static_cast<size_t>(id)];

  const int H = cfg_.hidden;
  const int local_gdp_heads = cfg_.gdp_qk_heads / nc_;
  const int qkv_ch_l = local_gdp_heads * (cfg_.gdp_qk_dim * (1 + cfg_.gdp_householder) + cfg_.gdp_v_dim * cfg_.gdp_householder);
  const size_t conv_elems = static_cast<size_t>(3) * qkv_ch_l;
  const size_t ssm_elems = static_cast<size_t>(local_gdp_heads) * cfg_.gdp_v_dim * cfg_.gdp_qk_dim;
  const size_t cb = conv_elems * sizeof(bf16);
  const size_t sb = ssm_elems * sizeof(float);

  for (int c = 0; c < nc_; ++c) {
    auto &q = fab_.compute(static_cast<size_t>(c));
    auto &cm = *card_[c];
    uint8_t *dst = sn.host_buf[c];
    for (int i = 0; i < cfg_.n_linear; ++i) {
      q.memcpy(dst, cm.gdp_conv_state[static_cast<size_t>(i)] + static_cast<size_t>(slot) * conv_elems, cb);
      dst += cb;
      q.memcpy(dst, cm.gdp_ssm_state[static_cast<size_t>(i)] + static_cast<size_t>(slot) * ssm_elems, sb);
      dst += sb;
    }
    if (mtp_loaded_) {
      q.memcpy(dst, cm.last_h_slots + static_cast<size_t>(slot) * H, static_cast<size_t>(H) * sizeof(bf16));
    }
  }
  for (int c = 0; c < nc_; ++c) fab_.compute(static_cast<size_t>(c)).wait();
  sn.used = true;
  sn.pos = pos_[static_cast<size_t>(slot)];
  return id;
}

void Model::snap_restore(int slot, int id) {
  if (slot < 0 || slot >= slots_ || id < 0 || id >= snap_cap_ || !snaps_[static_cast<size_t>(id)].used)
    throw std::out_of_range("nemochonk: bad snap_restore slot/id");
  wait_meta_evs();
  const auto &sn = snaps_[static_cast<size_t>(id)];
  const int H = cfg_.hidden;
  const int local_gdp_heads = cfg_.gdp_qk_heads / nc_;
  const int qkv_ch_l = local_gdp_heads * (cfg_.gdp_qk_dim * (1 + cfg_.gdp_householder) + cfg_.gdp_v_dim * cfg_.gdp_householder);
  const size_t conv_elems = static_cast<size_t>(3) * qkv_ch_l;
  const size_t ssm_elems = static_cast<size_t>(local_gdp_heads) * cfg_.gdp_v_dim * cfg_.gdp_qk_dim;
  const size_t cb = conv_elems * sizeof(bf16);
  const size_t sb = ssm_elems * sizeof(float);

  for (int c = 0; c < nc_; ++c) {
    auto &q = fab_.compute(static_cast<size_t>(c));
    auto &cm = *card_[c];
    const uint8_t *src = sn.host_buf[c];
    for (int i = 0; i < cfg_.n_linear; ++i) {
      q.memcpy(cm.gdp_conv_state[static_cast<size_t>(i)] + static_cast<size_t>(slot) * conv_elems, src, cb);
      src += cb;
      q.memcpy(cm.gdp_ssm_state[static_cast<size_t>(i)] + static_cast<size_t>(slot) * ssm_elems, src, sb);
      src += sb;
    }
    if (mtp_loaded_) {
      q.memcpy(cm.last_h_slots + static_cast<size_t>(slot) * H, src, static_cast<size_t>(H) * sizeof(bf16));
    }
  }
  for (int c = 0; c < nc_; ++c) fab_.compute(static_cast<size_t>(c)).wait();
  pos_[static_cast<size_t>(slot)] = sn.pos;
  mtp_needs_prev_[static_cast<size_t>(slot)] = mtp_loaded_;
}

void Model::snap_fork(int dst, int src, int id) {
  if (dst < 0 || dst >= slots_ || src < 0 || src >= slots_ || id < 0 || id >= snap_cap_ || !snaps_[static_cast<size_t>(id)].used)
    throw std::out_of_range("nemochonk: bad snap_fork slot/id");
  snap_restore(dst, id);
  if (dst == src) return;

  const size_t n_toks = static_cast<size_t>(snaps_[static_cast<size_t>(id)].pos);
  const size_t m_toks = n_toks > 1 ? (n_toks - 1) : 0;
  if (kv_held_tokens(dst) < static_cast<int64_t>(n_toks)) throw std::logic_error("nemochonk: snap_fork without the KV of its rows");
  for (int c = 0; c < nc_; ++c)
    for (const KvBuf &b : kv_bufs_[static_cast<size_t>(c)])
      if (const size_t rows = b.mtp ? m_toks : n_toks)
        fab_.compute(static_cast<size_t>(c)).memcpy(b.at + kv_base(dst) * b.row_bytes, b.at + kv_base(src) * b.row_bytes, rows * b.row_bytes);
  for (int c = 0; c < nc_; ++c) fab_.compute(static_cast<size_t>(c)).wait();
}

void Model::snap_free(int id) {
  if (id < 0 || id >= snap_cap_) return;
  snaps_[static_cast<size_t>(id)].used = false;
  snaps_[static_cast<size_t>(id)].pos = 0;
}

bool Model::snap_live(int slot) const {
  return slot >= 0 && slot < slots_ && pos_[static_cast<size_t>(slot)] > 0 && kv_held_tokens(slot) >= pos_[static_cast<size_t>(slot)];
}

void Model::resume(int slot) {
  if (slot < 0 || slot >= slots_) throw std::out_of_range("nemochonk: bad resume slot");
  mtp_needs_prev_[static_cast<size_t>(slot)] = mtp_loaded_;
}

}  // namespace xenithium::arch::nemochonk
