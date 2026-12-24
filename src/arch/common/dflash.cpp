// Changed by khr0za.
#include "xenithium/arch/common/dflash.hpp"
#include "xenithium/arch/common/drafter_archs.hpp"
#include "xenithium/arch/common/dspine_head.hpp"

#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <functional>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <limits>
#include <stdexcept>
#include <string>

#include "xenithium/kernels/drafter/dspine.hpp"
#include "xenithium/kernels/head/head.hpp"
#include "xenithium/kernels/gemm/mlp.hpp"
#include "xenithium/kernels/pack.hpp"
#include "xenithium/kernels/gemm/pf_dense.hpp"
#include "xenithium/kernels/residual/rmsnorm.hpp"
#include "xenithium/model/checkpoint.hpp"
#include "xenithium/model/config.hpp"
#include "xenithium/model/linear_form.hpp"
#include "xenithium/model/nvfp4.hpp"
#include "xenithium/util/env.hpp"
#include "xenithium/util/fused.hpp"

namespace xenithium::arch {

namespace k = kernels;
using model::ModelConfig;

namespace {

int as_int(int64_t v, const char *what) {
  if (v < 0 || v > 1 << 30) throw std::runtime_error(std::string("dflash config.json: ") + what + " out of range");
  return static_cast<int>(v);
}
void need(bool ok, const std::string &what) {
  if (!ok) throw std::runtime_error("dflash config.json: " + what);
}

// pinned host words (DFlash::host_): block ids, records, anchors, drafts
// Four cards: a pass's sums of this many rows and more go as an owner sum + a share by copies (DFlash::submit).
// Served (qwen38 TP4, measured): the update gap -0.35 ms at 12 streams and -0.38 at 16 (32-64 rows a sum); from 24
// rows instead (6 / 7 streams) -0.1 / 0.0 ms, inside the spread, so 32.
constexpr int kOwnerSumRows = 32;
constexpr int kIdsOff = 0, kRecOff = k::kMaxRows, kAnchorOff = kRecOff + k::kMaxSegs * k::kSegRec, kDraftOff = kAnchorOff + k::kMaxSegs;
constexpr int kPfRecOff = kDraftOff + k::kMaxSegs * k::kMaxRows;
constexpr int kKeysOff = (kPfRecOff + k::kSegRec + 1) / 2 * 2;  // the block rows' top-16 keys (uint64, 8-byte aligned)
// the segments' draft-noise records (k::DraftNoiseRec, 8 words each, 8-byte aligned)
constexpr int kNoiseOff = kKeysOff + 2 * k::kMaxRows * k::kDfTopK;
constexpr int kNoiseWords = static_cast<int>(sizeof(k::DraftNoiseRec) / 4);
constexpr int kHostWords = kNoiseOff + k::kMaxSegs * kNoiseWords;

}  // namespace

bool DFlashConfig::is_dflash(const std::string &dir) {
  try {
    const auto mc = ModelConfig::load(dir);
    for (const auto &a : mc.architectures())
      if (is_block_drafter_arch(a)) return true;
  } catch (const std::exception &) {
  }
  return false;
}

DFlashConfig DFlashConfig::load(const std::string &dir, int max_block) {
  const auto mc = ModelConfig::load(dir);
  bool arch = false, ds = false;
  for (const auto &a : mc.architectures()) arch |= a == kDFlash2Arch, ds |= is_dspine_arch(a);
  need(arch || ds, "architectures names none of " + block_drafter_arch_names() + " (" + dir + ")");
  const json::Value &t = mc.root();
  DFlashConfig c;
  c.kind = ds && !arch ? Kind::dspine : Kind::dflash2;
  c.hidden = as_int(ModelConfig::need_int(t, "hidden_size"), "hidden_size");
  c.layers = as_int(ModelConfig::need_int(t, "num_hidden_layers"), "num_hidden_layers");
  c.q_heads = as_int(ModelConfig::need_int(t, "num_attention_heads"), "num_attention_heads");
  c.kv_heads = as_int(ModelConfig::need_int(t, "num_key_value_heads"), "num_key_value_heads");
  c.head_dim = as_int(ModelConfig::need_int(t, "head_dim"), "head_dim");
  c.inter = as_int(ModelConfig::need_int(t, "intermediate_size"), "intermediate_size");
  c.vocab = ModelConfig::need_int(t, "vocab_size");
  c.max_positions = ModelConfig::need_int(t, "max_position_embeddings");
  c.eps = ModelConfig::need_num(t, "rms_norm_eps");
  c.window = as_int(ModelConfig::need_int(t, "sliding_window"), "sliding_window");
  // num_target_layers: null or absent in some exports, which take the count from the target
  if (const json::Value *n = t.get("num_target_layers"); n && !n->is_null()) c.target_layers_total = as_int(ModelConfig::need_int(t, "num_target_layers"), "num_target_layers");
  c.causal = ModelConfig::need_bool(t, "is_causal");
  const json::Value &rope = ModelConfig::need(t, "rope_parameters");
  c.theta = ModelConfig::need_num(rope, "rope_theta");
  need(ModelConfig::str_or(rope, "rope_type", "default") == "default", "rope_type other than default is not implemented");
  need(ModelConfig::num_or(t, "partial_rotary_factor", 1.0) == 1.0, "partial rotary is not implemented");
  if (const json::Value *b = t.get("attention_bias")) need(!(b->is_bool() && b->b), "attention_bias true is not implemented");
  need(ModelConfig::str_or(t, "hidden_act", "silu") == "silu", "hidden_act other than silu");
  for (const auto &s : ModelConfig::need_strs(t, "layer_types")) need(s == "sliding_attention", "layer type '" + s + "' (sliding_attention expected)");
  const json::Value &d = ModelConfig::need(t, "dflash_config");
  if (c.kind == Kind::dspine) {  // DSpine's config contract
    c.block = as_int(ModelConfig::need_int(t, "block_size"), "block_size");
    const json::Value &b = ModelConfig::need(d, "selected_prefix_code_bridge");
    need(ModelConfig::need_int(b, "code_size") == k::kDsCode && ModelConfig::need_int(b, "rank") == k::kDsRank, "selected_prefix_code_bridge code_size 1024, rank 512 (kernel constants)");
    c.bridge_eps = ModelConfig::need_num(b, "eps");
    need(ModelConfig::need_bool(d, "draft_block_causal"), "draft_block_causal true");
    need(ModelConfig::str_or(d, "selected_prefix_decode_mode", "") == "serial", "selected_prefix_decode_mode serial");
    need(ModelConfig::str_or(d, "selected_prefix_feature_write_mode", "") == "independent", "selected_prefix_feature_write_mode independent");
    need(!ModelConfig::need_bool(d, "selected_prefix_terminal"), "selected_prefix_terminal false");
    const auto fl = ModelConfig::need_ints(d, "selected_prefix_feature_layers");
    need(static_cast<int>(fl.size()) == c.layers, "selected_prefix_feature_layers = every layer");
    for (size_t i = 0; i < fl.size(); ++i) need(fl[i] == static_cast<int64_t>(i) + 1, "selected_prefix_feature_layers = 1..layers");
    const json::Value &sp = ModelConfig::need(t, "code_bridge_second_pass");
    need(ModelConfig::str_or(sp, "mode", "") == "serial_table" && ModelConfig::need_int(sp, "first_exact") == c.layers - 1 && ModelConfig::need_int(sp, "head_topk") == k::kDfTopK,
         "code_bridge_second_pass: serial_table, first_exact = layers - 1, head_topk 16");
    need(c.causal, "is_causal true");
    c.sel_topk = k::kDfTopK;
  } else {
    c.block = as_int(ModelConfig::need_int(d, "block_size"), "block_size");
    c.conv_group = as_int(ModelConfig::need_int(d, "conv_group_size"), "conv_group_size");
    c.conv_taps = as_int(ModelConfig::need_int(d, "conv_kernel_size"), "conv_kernel_size");
    c.sel_rank = as_int(ModelConfig::need_int(d, "selector_rank"), "selector_rank");
    c.sel_topk = as_int(ModelConfig::need_int(d, "selector_top_k"), "selector_top_k");
    // is_causal true: a block row attends the context and the block's rows up to its own; false: the whole block. The
    // grouped convolution reads earlier block rows only either way.
    need(c.conv_taps == 2, "conv_kernel_size 2 (kernel constant)");
    need(c.sel_rank % 16 == 0, "selector_rank a multiple of 16");
    need(c.conv_group > 0 && c.hidden % c.conv_group == 0, "hidden a multiple of conv_group_size");
  }
  c.mask_id = ModelConfig::need_int(d, "mask_token_id");
  for (const int64_t v : ModelConfig::need_ints(d, "target_layer_ids")) c.target_layers.push_back(as_int(v, "target_layer_ids"));
  if (const json::Value *s = d.get("input_embedding_scale")) need(!s->is_number() || s->num == 1.0, "input_embedding_scale != 1 is not implemented");
  if (const json::Value *s = t.get("output_multiplier")) need(!s->is_number() || s->num == 1.0, "output_multiplier != 1 is not implemented");
  if (const json::Value *s = t.get("final_logit_softcapping")) need(s->is_null() || (s->is_number() && s->num <= 0), "final_logit_softcapping is not implemented");
  need(c.head_dim == k::kDfDim, "head_dim 128 (kernel constant)");
  need(c.sel_topk == k::kDfTopK, "selector_top_k 16 (kernel constant)");
  need(c.hidden % 128 == 0, "hidden a multiple of 128");
  need(c.q_heads % c.kv_heads == 0 && c.q_heads / c.kv_heads <= k::kDfMaxGroup, "q heads per kv head <= 8");
  // a pass drafts at most a verify's rows per sequence; DSpine's block is causal, so its first rows are exactly what the
  // trained block gives
  c.trained_block = c.block;
  // the 27B verifies <= 8 rows per sequence (qwen35 kGdnMaxRows); 16 with the 16-row trees (kGdnWideRows)
  c.block = std::min(c.block, max_block);
  need(c.block >= 2 && c.block <= k::kStepRows16, "block_size 2..16 (a verify segment's rows)");
  need(!c.target_layers.empty() && c.mask_id >= 0 && c.mask_id < c.vocab, "target_layer_ids / mask_token_id");
  need(c.window >= 2, "sliding_window");
  // GPTQ int4 Linears (dflash_dense_plan): the loader reads scale x (code - 8) per 128-k group, in order
  const json::Value *q = t.get("quantization_config");
  if (q && !q->is_null() && ModelConfig::str_or(*q, "quant_method", "") == "modelopt") {  // NVFP4 Linears (load_nvfp4)
    need(ModelConfig::str_or(*q, "quant_algo", "") == "W4A16_NVFP4" && ModelConfig::need_int(*q, "group_size") == model::kNvfp4Group,
         "quantization_config: modelopt quant_algo W4A16_NVFP4, group_size 16");
  } else if (q && !q->is_null()) {
    need(ModelConfig::str_or(*q, "quant_method", "") == "gptq", "quantization_config: quant_method gptq or modelopt");
    need(ModelConfig::need_int(*q, "bits") == 4 && ModelConfig::need_int(*q, "group_size") == k::kW4Group, "quantization_config: bits 4, group_size 128");
    const json::Value *sym = q->get("sym"), *act = q->get("desc_act");
    need(sym && sym->is_bool() && sym->b, "quantization_config: sym true");
    need(!act || !act->is_bool() || !act->b, "quantization_config: desc_act true (act order) is not implemented");
  }
  return c;
}

namespace {

// The rows a pass may draft per sequence (DFlashConfig::load's max_block): 16 with the 16-row trees, else 8.
int max_block_of(const DFlashOptions &opt) { return opt.wide > 0 ? k::kStepRows16 : 8; }

// The rope tables' bytes over `capacity` positions: bf16 cos and sin of each of the head's dim / 2 frequencies.
size_t rope_bytes(int64_t capacity) { return static_cast<size_t>(capacity) * (k::kDfDim / 2) * 2 * 2; }

// One slot's context rings on a card: every layer's K and V, ring rows x the card's kv heads x kDfDim, bf16.
size_t ring_slot_bytes_of(int layers, int ring_rows, int kv_heads_per_card) {
  return static_cast<size_t>(layers) * 2 * static_cast<size_t>(ring_rows) * static_cast<size_t>(kv_heads_per_card) * k::kDfDim * 2;
}

// One DSpine bridge matrix [n][kk] on a card: its packed tiles (int8, or bf16 beside bf16 drafter matrices) and the
// int8 rows' fp32 scales.
size_t bridge_bytes(int n, int kk, bool i8) { return k::dense_packed_elems(n, kk) * (i8 ? 1 : 2) + (i8 ? static_cast<size_t>(n) * 4 : 0); }

// DSpine's vocabulary tables on card 0 cover the draft head's candidates: the draft vocabulary's rows, else all.
int64_t dspine_table_rows(int sub_k, int64_t vocab) { return sub_k > 0 ? sub_k + 128 : vocab; }

// DFlashOptions::logit_mult / logit_cap against the target's config.json (a target without one is not compared)
void check_target_cap(const std::string &target_dir, const DFlashOptions &opt) {
  if (!std::filesystem::exists(target_dir + "/config.json")) return;
  const auto mc = ModelConfig::load(target_dir);
  auto num = [&](const char *key, double none) {
    const json::Value *v = mc.text().get(key);
    return static_cast<float>(v && v->is_number() ? v->num : none);
  };
  const float mult = num("output_multiplier", 1.0), cap = std::max(0.f, num("final_logit_softcapping", 0.0));
  if (mult != opt.logit_mult || cap != opt.logit_cap)
    throw std::invalid_argument("dflash: the target's logits have output_multiplier " + std::to_string(mult) + " and final_logit_softcapping " + std::to_string(cap) +
                                ", DFlashOptions::logit_mult / logit_cap are " + std::to_string(opt.logit_mult) + " / " + std::to_string(opt.logit_cap));
}

}  // namespace

DFlashVram DFlash::vram(const std::string &dir, const std::string &target_dir, const std::vector<int64_t> &target_eos, int cards, int64_t capacity,
                        const DFlashOptions &opt) {
  const DFlashConfig cfg = DFlashConfig::load(dir, max_block_of(opt));
  const model::Checkpoint ck = model::Checkpoint::open(dir);
  const bool ds = cfg.kind == DFlashConfig::Kind::dspine;
  DFlashVram v;
  std::vector<DFlashNvfp4> nvfp4;
  v.weights_bytes = static_cast<double>(load::dense_card_bytes(ck, dflash_dense_plan(ck, cfg, opt.dense_bytes, &nvfp4), cards).front());
  v.weights_bytes += static_cast<double>(dflash_nvfp4_card_bytes(ck, nvfp4, cards, opt.dense_bytes));
  if (opt.vocab > 0) {
    const model::Checkpoint tck = model::Checkpoint::open(target_dir);
    const model::DenseSpec head = dflash_head_spec(tck, opt.vocab, dflash_specials_row(target_eos), opt.head_w4, opt.dense_bytes);
    v.weights_bytes += static_cast<double>(load::dense_card_bytes(tck, {head}, cards).front());
  }
  if (!ds) {  // the selector's codebooks, card 0
    for (const char *nm : {"candidate_selector.predecessor_codebook", "candidate_selector.successor_codebook"}) v.weights_bytes += static_cast<double>(ck.at(nm).bytes);
  } else {  // the code bridge on every card (load_dspine), the vocabulary tables on card 0
    const bool i8 = opt.dense_bytes != 2;
    const int H = cfg.hidden, Cd = k::kDsCode, Rk = k::kDsRank;
    v.weights_bytes += static_cast<double>(cfg.layers * (bridge_bytes(Cd, H, i8) + bridge_bytes(H, Rk, i8)) + bridge_bytes(3 * Rk, Cd, i8));
    v.weights_bytes += static_cast<double>(dspine_table_rows(opt.vocab, cfg.vocab)) * (Rk + 2 * Rk) * 2;
  }
  const int step_rows = opt.rows > 0 ? opt.rows : kRows;
  const double fcols = static_cast<double>(cfg.target_layers.size()) * cfg.hidden / cards;
  v.snap_ring_bytes = ring_slot_bytes_of(cfg.layers, dflash_ring_rows(cfg.window, step_rows), cfg.kv_heads / cards);
  v.slot_bytes = static_cast<double>(v.snap_ring_bytes) + (opt.ctx_defer > 0 ? opt.ctx_defer * fcols * 2 : 0.0);
  v.capacity_bytes = static_cast<double>(rope_bytes(capacity));
  v.prompt_bytes = static_cast<double>(opt.prefill_rows) * fcols * 2;
  return v;
}

DFlash::DFlash(Fabric &fab, const std::string &dir, const std::string &target_dir, const DFlashTarget &tcfg, int64_t capacity, const DFlashOptions &opt)
    : fab_(fab), dir_(dir), cfg_(DFlashConfig::load(dir, max_block_of(opt))), tgt_(tcfg), opt_(opt) {
  const int C = static_cast<int>(fab.size());
  if (C != 1 && C != 2 && C != 4) throw std::runtime_error("dflash: runs on one card (TP1), two (TP2) or four (TP4)");
  if (opt.slots < 1 || opt.slots > k::kMaxSegs) throw std::invalid_argument("dflash: slots 1..64");
  if (opt.tree_noise == DFlashOptions::TreeNoise::always && cfg_.kind != DFlashConfig::Kind::dspine)
    throw std::invalid_argument("dflash: tree noise (--drafter-tree-noise on) scores DSpine trees; " + dir + " is a DFlash 2 drafter");
  if ((!tcfg.gather && static_cast<int>(tcfg.embed.size()) != C) || (opt.vocab == 0 && static_cast<int>(tcfg.lm.size()) != C))
    throw std::invalid_argument("dflash: the target's embedding table (or gather) and lm_head rows per card");
  if (!cfg_.fits_target(tcfg.hidden, tcfg.layers) || cfg_.vocab != tcfg.vocab)
    throw std::runtime_error("dflash: the drafter's hidden / vocabulary / target layers do not match the target");
  for (int l : cfg_.target_layers)
    if (l < 0 || l + 1 >= tcfg.layers) throw std::runtime_error("dflash: a target layer id past the target's layers - 1");
  check_target_cap(target_dir, opt);
  const int H = cfg_.hidden, L = cfg_.layers, D = k::kDfDim;
  if ((cfg_.q_heads % C) || (cfg_.kv_heads % C) || (cfg_.inter % C) || (static_cast<int64_t>(cfg_.target_layers.size()) * H) % (C * 128))
    throw std::runtime_error("dflash: heads / intermediate / features must split over the cards");
  cap_ = capacity;
  hq_ = cfg_.q_heads / C;
  hkv_ = cfg_.kv_heads / C;
  ipc_ = cfg_.inter / C;
  fcols_ = static_cast<int>(cfg_.target_layers.size()) * H / C;
  const int step_rows = opt.rows > 0 ? opt.rows : kRows;
  ring_ = dflash_ring_rows(cfg_.window, step_rows);
  const model::Checkpoint ck = model::Checkpoint::open(dir);
  dense_ = std::make_unique<load::DenseStore>(fab);
  std::vector<DFlashNvfp4> nvfp4;
  dense_->load(ck, dflash_dense_plan(ck, cfg_, opt.dense_bytes, &nvfp4), opt.threads);
  if (opt.vocab > 0) {  // the draft vocabulary: ids [0, K) + 128 rows at the first eos rounded down to 64 (MtpOptions::vocab)
    if (opt.vocab % 32 || tcfg.eos.empty()) throw std::invalid_argument("dflash: draft vocabulary K a multiple of 32, and an eos id");
    if (opt.vocab % (16 * C)) throw std::invalid_argument("dflash: draft vocabulary K a multiple of 64 at four cards (16 rows per card)");
    const int64_t s0 = dflash_specials_row(tcfg.eos);
    if (opt.vocab > s0 || s0 + 128 > tcfg.vocab) throw std::invalid_argument("dflash: draft vocabulary past the special tokens");
    sub_k_ = opt.vocab;
    sub_s0_ = static_cast<int>(s0);
    const model::Checkpoint tck = model::Checkpoint::open(target_dir);
    head_store_ = std::make_unique<load::DenseStore>(fab);
    head_store_->load(tck, {dflash_head_spec(tck, opt.vocab, s0, opt.head_w4, opt.dense_bytes)}, opt.threads);
    head_n_ = (sub_k_ + 128) / C;
  }
  // rope (Qwen3 default): inv_freq_i = theta^(-2i / 128) in fp32, angle = fp32(pos x inv_freq_i), bf16 cos / sin
  // (rope_bytes: both tables' size)
  std::vector<uint16_t> cs(static_cast<size_t>(cap_) * (D / 2)), sn(cs.size());
  {
    std::vector<float> inv(D / 2);
    for (int i = 0; i < D / 2; ++i) inv[static_cast<size_t>(i)] = static_cast<float>(1.0 / std::pow(cfg_.theta, static_cast<double>(2 * i) / D));
    for (int64_t p = 0; p < cap_; ++p)
      for (int i = 0; i < D / 2; ++i) {
        const float a = static_cast<float>(p) * inv[static_cast<size_t>(i)];
        cs[static_cast<size_t>(p) * (D / 2) + i] = k::bf16_bits(static_cast<float>(std::cos(static_cast<double>(a))));
        sn[static_cast<size_t>(p) * (D / 2) + i] = k::bf16_bits(static_cast<float>(std::sin(static_cast<double>(a))));
      }
  }
  // the selector's codebooks (card 0 only): bf16 [vocab][rank] each, read as stored
  std::vector<std::pair<const model::TensorInfo *, const bf16 **>> books;
  cards_.resize(static_cast<size_t>(C));
  bytes_.assign(static_cast<size_t>(C), 0);
  const std::vector<std::map<std::string, load::DeviceTensor>> converted = load_nvfp4(ck, nvfp4);
  if (opt.rows < 0 || opt.rows > kRows) throw std::invalid_argument("dflash: rows 0..kRows");
  rows_ = opt.rows > 0 ? opt.rows : kRows;
  const size_t R = static_cast<size_t>(rows_), NS = static_cast<size_t>(opt.slots);
  const bool ds = cfg_.kind == DFlashConfig::Kind::dspine;
  const int kvn = 2 * hkv_ * D, proj_n = ds ? 0 : 2 * cfg_.conv_taps * (H / cfg_.conv_group);
  for (int c = 0; c < C; ++c) {
    Card &cd = cards_[static_cast<size_t>(c)];
    auto &q = fab.compute(static_cast<size_t>(c));
    auto at = [&](const std::string &n) -> const load::DeviceTensor & {
      const auto &m = converted[static_cast<size_t>(c)];
      const auto it = m.find(n);
      return it != m.end() ? it->second : dense_->at(c, n);
    };
    auto vec = [&](const std::string &n) { return reinterpret_cast<const bf16 *>(at(n).ptr); };
    auto dev = [&](size_t b) {
      b = std::max<size_t>(b, 4096);
      void *p = fab.alloc(static_cast<size_t>(c), b);
      cd.mem.push_back(p);
      bytes_[static_cast<size_t>(c)] += b;
      return p;
    };
    cd.fc = at("fc.weight").dense();
    if (!ds) cd.sel = at("candidate_selector.hidden_projection.weight").dense();
    cd.hnorm = vec("hidden_norm.weight");
    cd.fnorm = vec("norm.weight");
    if (cd.fc.n != H || cd.fc.k != fcols_ || (!ds && (cd.sel.n != cfg_.sel_rank || cd.sel.k != H))) throw std::runtime_error("dflash: fc / selector slice shapes");
    for (int l = 0; l < L; ++l) {
      const std::string P = "layers." + std::to_string(l) + ".";
      Layer ly;
      ly.in_ln = vec(P + "input_layernorm.weight");
      ly.post_ln = vec(P + "post_attention_layernorm.weight");
      ly.qn = vec(P + "self_attn.q_norm.weight");
      ly.kn = vec(P + "self_attn.k_norm.weight");
      if (!ds) {
        ly.abase = vec(P + "attention_conv.base_kernel");
        ly.mbase = vec(P + "mlp_conv.base_kernel");
        ly.aproj = at(P + "attention_conv.kernel_projection.weight").dense();
        ly.mproj = at(P + "mlp_conv.kernel_projection.weight").dense();
      }
      ly.q = lm_mat(at(P + "self_attn.q_proj.weight"));
      ly.kv = at(P + "self_attn.k_proj.weight").dense();
      ly.o = lm_mat(at(P + "self_attn.o_proj.weight"));
      ly.gate_up = lm_mat(at(P + "mlp.gate_proj.weight"));
      ly.down = lm_mat(at(P + "mlp.down_proj.weight"));
      if (ly.q.n != hq_ * D || ly.q.k != H || ly.kv.n != kvn || ly.kv.k != H || ly.o.n != H || ly.o.k != hq_ * D || ly.aproj.n != proj_n ||
          ly.mproj.n != proj_n || ly.gate_up.n != 2 * ipc_ || ly.down.n != H || ly.down.k != ipc_)
        throw std::runtime_error("dflash: unexpected layer slice shapes (layer " + std::to_string(l) + ")");
      const size_t rb = NS * static_cast<size_t>(ring_) * hkv_ * D * 2;
      ly.ring.k = static_cast<bf16 *>(dev(rb));
      ly.ring.v = static_cast<bf16 *>(dev(rb));
      q.memset(ly.ring.k, 0, rb);  // a key the window never wrote stays finite (0 x V)
      q.memset(ly.ring.v, 0, rb);
      ly.ring.ring = ring_;
      ly.ring.hkv = hkv_;
      cd.layers.push_back(ly);
    }
    if (sub_k_ > 0) {
      head_w_.push_back(lm_mat(head_store_->at(c, "lm_head.weight")));
      if (head_w_.back().n != head_n_ || head_w_.back().k != H) throw std::runtime_error("dflash: draft head slice shape");
    }
    const int vpc = sub_k_ > 0 ? head_n_ : tcfg.lm[static_cast<size_t>(c)].n;
    cd.feat_step = static_cast<bf16 *>(dev(R * fcols_ * 2));
    cd.feat_save = static_cast<bf16 *>(dev(R * fcols_ * 2));
    cd.feat_pf = static_cast<bf16 *>(dev(static_cast<size_t>(opt.prefill_rows) * fcols_ * 2));
    for (bf16 **pp : {&cd.t, &cd.tn, &cd.res, &cd.xn, &cd.xc, &cd.mix, &cd.mlp, &cd.hout}) *pp = static_cast<bf16 *>(dev(R * H * 2));
    cd.part = static_cast<float *>(dev(R * H * 4));
    cd.dyn = static_cast<float *>(dev(R * std::max(proj_n, 16) * 4));
    cd.yq = static_cast<float *>(dev(R * hq_ * D * 4));
    cd.ykv_b = static_cast<float *>(dev(R * kvn * 4));
    cd.ykv_c = static_cast<float *>(dev(R * kvn * 4));
    cd.qb = static_cast<bf16 *>(dev(R * hq_ * D * 2));
    cd.kb = static_cast<bf16 *>(dev(R * hkv_ * D * 2));
    cd.vb = static_cast<bf16 *>(dev(R * hkv_ * D * 2));
    cd.apart = static_cast<float *>(dev(k::df_attn_part_floats(rows_, 1, hq_, cfg_.window) * 4));
    cd.attn = static_cast<bf16 *>(dev(R * hq_ * D * 2));
    cd.gu = static_cast<float *>(dev(R * 2 * ipc_ * 4));
    cd.silu = static_cast<float *>(dev(static_cast<size_t>(k::kSiluTabSize) * 4));
    k::swiglu_table(q, cd.silu);
    cd.h = static_cast<bf16 *>(dev(R * ipc_ * 2));
    cd.logits = static_cast<float *>(dev(R * vpc * 4));
    cd.hp = static_cast<float *>(dev(R * std::max(cfg_.sel_rank, 16) * 4));
    cd.topk_scratch = dev(k::df_topk_scratch_bytes(vpc));
    cd.keys = static_cast<uint64_t *>(dev(R * k::kDfTopK * 8));
    cd.rec = static_cast<int32_t *>(dev(k::kMaxSegs * k::kSegRec * 4));
    cd.pf_rec = static_cast<int32_t *>(dev(k::kSegRec * 4));
    cd.anchors = static_cast<int32_t *>(dev(k::kMaxSegs * 4));
    cd.noise = static_cast<k::DraftNoiseRec *>(dev(k::kMaxSegs * sizeof(k::DraftNoiseRec)));
    q.memset(cd.noise, 0, k::kMaxSegs * sizeof(k::DraftNoiseRec));
    cd.drafts = static_cast<int32_t *>(dev(k::kMaxSegs * k::kMaxRows * 4));
    cd.cos = static_cast<bf16 *>(dev(cs.size() * 2));
    cd.sin = static_cast<bf16 *>(dev(sn.size() * 2));
    q.memcpy(cd.cos, cs.data(), cs.size() * 2);
    q.memcpy(cd.sin, sn.data(), sn.size() * 2);
    // GEMM inputs past the live rows stay finite: zero every activation once
    for (bf16 *p : {cd.t, cd.tn, cd.res, cd.xn, cd.xc, cd.mix, cd.mlp, cd.hout}) q.memset(p, 0, R * H * 2);
    q.memset(cd.feat_step, 0, R * fcols_ * 2);
    q.memset(cd.attn, 0, R * hq_ * D * 2);
    q.memset(cd.h, 0, R * ipc_ * 2);
    q.memset(cd.rec, 0, k::kMaxSegs * k::kSegRec * 4);
    cd.wire.error = static_cast<uint32_t *>(dev(64));
    q.memset(cd.wire.error, 0, 64);
    if (C > 1) {  // TP1: no wire (the sums are the card's own partials, the top-k its own list)
      const size_t tw_words = C == 4 ? k::kDfTopkWireWords4 : k::kDfTopkWireWords;  // two hops at four cards
      cd.wire.inbox = static_cast<uint32_t *>(fab.alloc_mailbox(static_cast<size_t>(c), k::pair_wire_words(H, C) * 4));
      cd.mem.push_back(cd.wire.inbox);
      cd.tw.inbox = static_cast<uint32_t *>(fab.alloc_mailbox(static_cast<size_t>(c), tw_words * 4));
      cd.mem.push_back(cd.tw.inbox);
      k::df_topk_wire_init(q, cd.tw.inbox, tw_words);
    }
    cd.tw.step = static_cast<int32_t *>(dev(64));
    q.memset(cd.tw.step, 0, 64);
    cd.tw.error = cd.wire.error + 1;  // its own word (wire_error: bit 0 the sums, bit 1 the top-k merge)
    if (opt.ctx_defer > 0) {  // the deferred context's rows, scratch and many-row wire
      const size_t B = static_cast<size_t>(opt.ctx_defer);
      cd.backlog = static_cast<bf16 *>(dev(NS * B * fcols_ * 2));
      q.memset(cd.backlog, 0, NS * B * fcols_ * 2);
      cd.fl_t = static_cast<bf16 *>(dev(B * H * 2));
      cd.fl_tn = static_cast<bf16 *>(dev(B * H * 2));
      cd.fl_part = static_cast<float *>(dev(B * H * 4));
      cd.fl_ykv = static_cast<float *>(dev(B * kvn * 4));
      cd.fl_rec = static_cast<int32_t *>(dev(NS * k::kSegRec * 4));
      if (C > 1) {
        cd.fl_wire.rows_max = opt.ctx_defer;
        cd.fl_wire.n_max = H;
        cd.fl_wire.inbox = static_cast<uint32_t *>(fab.alloc_mailbox(static_cast<size_t>(c), k::pair_rows_wire_words(opt.ctx_defer, H, C) * 4));
        cd.mem.push_back(cd.fl_wire.inbox);
        cd.fl_wire.error = cd.wire.error;
      }
    }
    if (c == 0 && !ds) {
      for (const char *nm : {"candidate_selector.predecessor_codebook", "candidate_selector.successor_codebook"}) {
        const model::TensorInfo &ti = ck.at(nm);
        if (ti.dtype != model::DType::bf16 || ti.shape.size() != 2 || ti.shape[0] != tcfg.vocab || ti.shape[1] != cfg_.sel_rank)
          throw std::runtime_error(std::string("dflash: ") + nm + " is not bf16 [vocab][selector_rank]");
        void *dst = dev(ti.bytes);
        void *stage = fab.alloc_host(ti.bytes);
        const int fd = ::open(ck.shards()[ti.shard].path.c_str(), O_RDONLY);
        if (fd < 0) throw std::runtime_error("dflash: cannot open " + ck.shards()[ti.shard].path);
        size_t got = 0;
        while (got < ti.bytes) {
          const ssize_t r = ::pread(fd, static_cast<char *>(stage) + got, ti.bytes - got, static_cast<off_t>(ti.offset + got));
          if (r <= 0) break;
          got += static_cast<size_t>(r);
        }
        ::close(fd);
        if (got != ti.bytes) throw std::runtime_error(std::string("dflash: short read of ") + nm);
        q.memcpy(dst, stage, ti.bytes).wait();
        fab.release(stage);
        (std::string(nm).find("predecessor") != std::string::npos ? cd.pred_cb : cd.succ_cb) = static_cast<const bf16 *>(dst);
      }
    }
    q.wait();
  }
  for (int c = 0; c < C && C == 2; ++c) {
    Card &cd = cards_[static_cast<size_t>(c)];
    cd.wire.peer_inbox = cards_[static_cast<size_t>(1 - c)].wire.inbox;
    cd.tw.peer_inbox = cards_[static_cast<size_t>(1 - c)].tw.inbox;
    k::pair_wire_init(fab.compute(static_cast<size_t>(c)), H, cd.wire.inbox).wait();
    if (cd.fl_wire.inbox) {
      cd.fl_wire.peer_inbox = cards_[static_cast<size_t>(1 - c)].fl_wire.inbox;
      k::pair_rows_wire_init(fab.compute(static_cast<size_t>(c)), opt.ctx_defer, H, cd.fl_wire.inbox).wait();
    }
  }
  if (C == 4) {  // the four-card sums (recursive doubling, every inbox by the host), the top-k in two hops
    k::WireQuad dq, rq;
    for (int c = 0; c < C; ++c) dq.inbox[c] = cards_[static_cast<size_t>(c)].wire.inbox, rq.inbox[c] = cards_[static_cast<size_t>(c)].fl_wire.inbox;
    for (int c = 0; c < C; ++c) {
      Card &cd = cards_[static_cast<size_t>(c)];
      cd.wire.quad = dq;
      cd.wire.quad.card = c;
      cd.tw.peer_inbox = cards_[static_cast<size_t>(c ^ 1)].tw.inbox;
      cd.tw.peer2_inbox = cards_[static_cast<size_t>(c ^ 2)].tw.inbox;
      k::pair_wire_init(fab.compute(static_cast<size_t>(c)), H, cd.wire.inbox, C).wait();
      if (cd.fl_wire.inbox) {
        cd.fl_wire.quad = rq;
        cd.fl_wire.quad.card = c;
        k::pair_rows_wire_init(fab.compute(static_cast<size_t>(c)), opt.ctx_defer, H, cd.fl_wire.inbox, C).wait();
      }
    }
    // The pass's sums of kOwnerSumRows rows and more (submit): an owner sum and a share by copies. One use each for the
    // whole pass: its sums alternate their parity, so a card's sum after next cannot land in a receive region its peer
    // still reads, and every card sends once per exchange, so the counts agree.
    auto zeroed = [&](int c, size_t bytes, bool mailbox) {
      bytes = std::max<size_t>(bytes, 4096);
      void *p = mailbox ? fab.alloc_mailbox(static_cast<size_t>(c), bytes) : fab.alloc(static_cast<size_t>(c), bytes);
      cards_[static_cast<size_t>(c)].mem.push_back(p);
      fab.compute(static_cast<size_t>(c)).memset(p, 0, bytes).wait();
      return p;
    };
    k::OwnerMail sum_mail, share_mail;
    std::array<uint32_t *, k::kWireCardsMax> sum_lines{}, share_lines{};
    std::array<float *, k::kWireCardsMax> recv{};
    for (int c = 0; c < C; ++c) {
      const size_t sc = static_cast<size_t>(c);
      sum_mail.inbox[sc] = static_cast<uint32_t *>(zeroed(c, k::owner_sum_words(H) * 4, true));
      share_mail.inbox[sc] = static_cast<uint32_t *>(zeroed(c, k::owner_share_words(H) * 4, true));
      k::owner_mail_init(fab.compute(sc), sum_mail.inbox[sc], k::owner_sum_words(H)).wait();
      k::owner_mail_init(fab.compute(sc), share_mail.inbox[sc], k::owner_share_words(H)).wait();
      sum_lines[sc] = static_cast<uint32_t *>(zeroed(c, k::kOwnerCopyLineBytes, true));
      share_lines[sc] = static_cast<uint32_t *>(zeroed(c, k::kOwnerCopyLineBytes, true));
      recv[sc] = static_cast<float *>(zeroed(c, k::owner_sum_copy_elems(H) * sizeof(float), false));
    }
    for (int c = 0; c < C; ++c) {
      Card &cd = cards_[static_cast<size_t>(c)];
      cd.own_wire = cd.wire;
      cd.own_wire.owner = sum_mail;
      cd.own_wire.owner.card = c;
      cd.own_wire.copy.recv = recv;
      cd.own_wire.copy.flags.lines = sum_lines;
      cd.own_wire.copy.flags.count = static_cast<uint32_t *>(zeroed(c, k::kOwnerCopyCountBytes, false));
      cd.own_share = k::OwnerShare{share_mail, cd.wire.error, cd.wire.wait_cycles};
      cd.own_share.mail.card = c;
      cd.own_share.copy.flags.lines = share_lines;
      cd.own_share.copy.flags.count = static_cast<uint32_t *>(zeroed(c, k::kOwnerCopyCountBytes, false));
    }
    // Every buffer the peers' copies land in (the sums' receive buffers, the shared outputs), mapped on them now: a
    // pass's first copy into an unmapped one stalls until the owner's wait times out (Fabric::ready_for_peer_copies).
    for (int c = 0; c < C; ++c) {
      const Card &cd = cards_[static_cast<size_t>(c)];
      fab.ready_for_peer_copies(static_cast<size_t>(c), std::array<void *, 4>{recv[static_cast<size_t>(c)], cd.t, cd.mix, cd.mlp});
    }
  }
  host_ = static_cast<int32_t *>(fab.alloc_host(kHostWords * 4));
  std::memset(host_, 0, kHostWords * 4);
  if (ds) load_dspine(dir, target_dir);
}

namespace {
// a bf16 tensor's elements [off, off + n) from its shard (pread)
void read_bf16(const model::Checkpoint &ck, const std::string &nm, size_t off, size_t n, void *dst) {
  const model::TensorInfo &ti = ck.at(nm);
  if (ti.dtype != model::DType::bf16 || (off + n) * 2 > ti.bytes) throw std::runtime_error("dflash: " + nm + " is not bf16 of the expected size");
  const int fd = ::open(ck.shards()[ti.shard].path.c_str(), O_RDONLY);
  if (fd < 0) throw std::runtime_error("dflash: cannot open " + ck.shards()[ti.shard].path);
  size_t got = 0;
  const size_t want = n * 2;
  while (got < want) {
    const ssize_t r = ::pread(fd, static_cast<char *>(dst) + got, want - got, static_cast<off_t>(ti.offset + off * 2 + got));
    if (r <= 0) break;
    got += static_cast<size_t>(r);
  }
  ::close(fd);
  if (got != want) throw std::runtime_error("dflash: short read of " + nm);
}
}  // namespace

// DSpine's code bridge (replicated per card, bf16), its codebook (pinned host: only anchor rows are read per pass) and
// card 0's vocabulary tables over the draft head's candidate indices (built here on the card: TG = bf16(bf16(lm_head
// row x norm) W_last), TSV = bf16(bf16(32 codebook row) [G_p; A]^T)).
void DFlash::load_dspine(const std::string &dir, const std::string &target_dir) {
  const int H = cfg_.hidden, L = cfg_.layers, Cd = k::kDsCode, Rk = k::kDsRank;
  const size_t R = static_cast<size_t>(rows_), C = cards_.size();
  const model::Checkpoint ck = model::Checkpoint::open(dir);
  auto shape_is = [&](const std::string &nm, std::vector<int64_t> s) {
    if (ck.at(nm).shape != s) throw std::runtime_error("dflash (DSpine): unexpected shape of " + nm);
  };
  shape_is("selected_prefix_bridge.read_weight", {Cd, H});
  shape_is("selected_prefix_bridge.early_read_weights", {L - 1, Cd, H});
  shape_is("selected_prefix_bridge.feature_write_weights", {L, H, Rk});
  for (const char *nm : {"selected_prefix_bridge.gate.weight", "selected_prefix_bridge.predecessor_gate.weight", "selected_prefix_bridge.prev.weight"}) shape_is(nm, {Rk, Cd});
  shape_is("selected_prefix_bridge.gate.bias", {Rk});
  shape_is("selected_prefix_bridge.codebook", {cfg_.vocab, Cd});
  {  // the terminal projection is disabled in the checkpoints this serves: a nonzero one is refused
    std::vector<uint16_t> o(static_cast<size_t>(Cd) * Rk);
    read_bf16(ck, "selected_prefix_bridge.out.weight", 0, o.size(), o.data());
    for (uint16_t v : o)
      if (v & 0x7fff) throw std::runtime_error("dflash (DSpine): a nonzero terminal projection (selected_prefix_bridge.out.weight) is not implemented");
  }
  // bf16 [n][k] row-major -> packed tiles on every card: int8 per row (absmax / 127) like the drafter's other int8
  // matrices, or bf16 when its matrices are (DFlashOptions::dense_bytes 2)
  const bool bridge_i8 = opt_.dense_bytes != 2;
  auto upload = [&](const std::vector<uint16_t> &w, int n, int kk) {
    const size_t elems = k::dense_packed_elems(n, kk);
    std::vector<int8_t> codes, pk_i8;
    std::vector<uint16_t> pk_bf16;
    std::vector<float> scale;
    if (bridge_i8) {
      codes.resize(static_cast<size_t>(n) * kk);
      scale.resize(static_cast<size_t>(n));
      k::quantize_i8_rows(w.data(), n, kk, codes.data(), scale.data());
      pk_i8.resize(elems);
      k::pack_dense_i8(codes.data(), n, kk, pk_i8.data());
    } else {
      pk_bf16.resize(elems);
      k::pack_dense_bf16(w.data(), n, kk, pk_bf16.data());
    }
    const void *tiles = bridge_i8 ? static_cast<const void *>(pk_i8.data()) : static_cast<const void *>(pk_bf16.data());
    const size_t tile_bytes = elems * (bridge_i8 ? 1 : 2), scale_bytes = scale.size() * 4;  // (bridge_bytes: the sum)
    std::vector<k::DenseWeights> out;
    for (size_t c = 0; c < C; ++c) {
      k::DenseWeights dw;
      void *tile_mem = fab_.alloc(c, tile_bytes);
      cards_[c].mem.push_back(tile_mem);
      fab_.compute(c).memcpy(tile_mem, tiles, tile_bytes).wait();
      dw.w = tile_mem;
      if (bridge_i8) {
        auto *scale_mem = static_cast<float *>(fab_.alloc(c, scale_bytes));
        cards_[c].mem.push_back(scale_mem);
        fab_.compute(c).memcpy(scale_mem, scale.data(), scale_bytes).wait();
        dw.scale = scale_mem;
      }
      bytes_[c] += tile_bytes + scale_bytes;
      dw.kind = bridge_i8 ? k::DenseKind::i8 : k::DenseKind::bf16;
      dw.n = n;
      dw.k = kk;
      out.push_back(dw);
    }
    return out;
  };
  std::vector<uint16_t> buf;
  for (int l = 0; l < L; ++l) {
    buf.resize(static_cast<size_t>(Cd) * H);
    if (l < L - 1) read_bf16(ck, "selected_prefix_bridge.early_read_weights", static_cast<size_t>(l) * Cd * H, buf.size(), buf.data());
    else read_bf16(ck, "selected_prefix_bridge.read_weight", 0, buf.size(), buf.data());
    const auto rw = upload(buf, Cd, H);
    buf.resize(static_cast<size_t>(H) * Rk);
    read_bf16(ck, "selected_prefix_bridge.feature_write_weights", static_cast<size_t>(l) * H * Rk, buf.size(), buf.data());
    const auto ww = upload(buf, H, Rk);
    for (size_t c = 0; c < C; ++c) cards_[c].layers[static_cast<size_t>(l)].bread = rw[c], cards_[c].layers[static_cast<size_t>(l)].bwrite = ww[c];
  }
  std::vector<uint16_t> wl_t(static_cast<size_t>(Rk) * H);  // W_last^T [rank][hidden] (the TG build's weight)
  for (int h = 0; h < H; ++h)
    for (int r = 0; r < Rk; ++r) wl_t[static_cast<size_t>(r) * H + h] = buf[static_cast<size_t>(h) * Rk + r];
  buf.resize(static_cast<size_t>(3) * Rk * Cd);
  read_bf16(ck, "selected_prefix_bridge.gate.weight", 0, static_cast<size_t>(Rk) * Cd, buf.data());
  read_bf16(ck, "selected_prefix_bridge.predecessor_gate.weight", 0, static_cast<size_t>(Rk) * Cd, buf.data() + static_cast<size_t>(Rk) * Cd);
  read_bf16(ck, "selected_prefix_bridge.prev.weight", 0, static_cast<size_t>(Rk) * Cd, buf.data() + static_cast<size_t>(2) * Rk * Cd);
  const auto pw = upload(buf, 3 * Rk, Cd);
  const std::vector<uint16_t> p2(buf.begin() + static_cast<std::ptrdiff_t>(Rk) * Cd, buf.end());  // [G_p; A] (the TSV build's weight)
  std::vector<uint16_t> bias(static_cast<size_t>(Rk));
  read_bf16(ck, "selected_prefix_bridge.gate.bias", 0, bias.size(), bias.data());
  for (size_t c = 0; c < C; ++c) {
    Card &cd = cards_[c];
    auto &q = fab_.compute(c);
    auto dev = [&](size_t b) {
      b = std::max<size_t>(b, 4096);
      void *p = fab_.alloc(c, b);
      cd.mem.push_back(p);
      bytes_[c] += b;
      q.memset(p, 0, b);
      return p;
    };
    cd.bpack = pw[c];
    auto *bb = static_cast<bf16 *>(dev(bias.size() * 2));
    q.memcpy(bb, bias.data(), bias.size() * 2);
    cd.bbias = bb;
    cd.brms = static_cast<float *>(dev(R * 4));
    cd.bproj = static_cast<float *>(dev(R * Cd * 4));
    cd.bcode = static_cast<bf16 *>(dev(R * Cd * 2));
    cd.bpacked = static_cast<float *>(dev(R * 3 * Rk * 4));
    cd.bmsg = static_cast<bf16 *>(dev(R * Rk * 2));
    q.wait();
  }
  // the codebook, pinned host
  const size_t cb_elems = static_cast<size_t>(cfg_.vocab) * Cd;
  codebook_ = static_cast<bf16 *>(fab_.alloc_host(cb_elems * 2));
  read_bf16(ck, "selected_prefix_bridge.codebook", 0, cb_elems, codebook_);
  // card 0's tables over the candidate indices: v < sub_k -> token v, else v - sub_k + sub_s0 (the draft vocabulary); all
  // of the vocabulary without one
  const int64_t n = dspine_table_rows(sub_k_, cfg_.vocab);
  auto tok_of = [&](int64_t v) { return sub_k_ > 0 && v >= sub_k_ ? v - sub_k_ + sub_s0_ : v; };
  Card &c0 = cards_[0];
  auto &q = fab_.compute(0);
  auto alloc0 = [&](size_t b) {
    void *p = fab_.alloc(0, std::max<size_t>(b, 4096));
    c0.mem.push_back(p);
    bytes_[0] += b;
    return p;
  };
  auto *tg = static_cast<bf16 *>(alloc0(static_cast<size_t>(n) * Rk * 2));
  auto *tsv = static_cast<bf16 *>(alloc0(static_cast<size_t>(n) * 2 * Rk * 2));
  c0.tg = tg;
  c0.tsv = tsv;
  // the build's weights on card 0 (freed after)
  auto pack0 = [&](const std::vector<uint16_t> &w, int nn, int kk, void *&mem) {
    std::vector<uint16_t> pk(k::dense_packed_elems(nn, kk));
    k::pack_dense_bf16(w.data(), nn, kk, pk.data());
    mem = fab_.alloc(0, pk.size() * 2);
    q.memcpy(mem, pk.data(), pk.size() * 2).wait();
    k::DenseWeights dw;
    dw.w = mem;
    dw.kind = k::DenseKind::bf16;
    dw.n = nn;
    dw.k = kk;
    return dw;
  };
  void *m_wl = nullptr, *m_p2 = nullptr;
  const k::DenseWeights w_tg = pack0(wl_t, Rk, H, m_wl), w_tsv = pack0(p2, 2 * Rk, Cd, m_p2);
  const model::Checkpoint tck = model::Checkpoint::open(target_dir);
  // TG rows: bf16 lm_head.weight, or the GPTQ int4 head dequantised to bf16 a chunk at a time (no dense copy kept).
  if (!model::linear_tensor(tck, "lm_head.weight") && !tck.find("lm_head.qweight"))
    throw std::runtime_error("dflash (DSpine): the target needs lm_head.weight bf16 [vocab][hidden] or GPTQ lm_head.qweight (int4, dequantised at load)");
  constexpr int kChunk = 4096;
  auto *stage = static_cast<uint16_t *>(fab_.alloc_host(static_cast<size_t>(kChunk) * H * 2));
  void *a = fab_.alloc(0, static_cast<size_t>(kChunk) * H * 2), *a2 = fab_.alloc(0, static_cast<size_t>(kChunk) * H * 2);
  for (int64_t r0 = 0; r0 < n; r0 += kChunk) {
    const int m = static_cast<int>(std::min<int64_t>(kChunk, n - r0));
    // head rows of the chunk's tokens (contiguous runs: at most two, the draft vocabulary's specials start a new one)
    for (int i = 0; i < m;) {
      const int64_t t0 = tok_of(r0 + i);
      int run = 1;
      while (i + run < m && tok_of(r0 + i + run) == t0 + run) ++run;
      dflash::read_lm_head_rows_bf16(tck, cfg_.vocab, H, t0, run, stage + static_cast<size_t>(i) * H);
      i += run;
    }
    q.memcpy(a, stage, static_cast<size_t>(m) * H * 2).wait();  // the stage is rewritten below
    k::ds_scale_rows(q, m, H, static_cast<const bf16 *>(a), c0.fnorm, 1.f, static_cast<bf16 *>(a2));
    k::pf_dense(q, m, w_tg, static_cast<const bf16 *>(a2), H, k::PfOut{nullptr, tg + static_cast<size_t>(r0) * Rk, Rk});
    // codebook rows of the same tokens (pinned host: gather on the host into the stage)
    for (int i = 0; i < m; ++i) std::memcpy(stage + static_cast<size_t>(i) * Cd, codebook_ + static_cast<size_t>(tok_of(r0 + i)) * Cd, static_cast<size_t>(Cd) * 2);
    q.wait();  // the head rows' GEMM has read a
    q.memcpy(a, stage, static_cast<size_t>(m) * Cd * 2);
    k::ds_scale_rows(q, m, Cd, static_cast<const bf16 *>(a), nullptr, 32.f, static_cast<bf16 *>(a2));
    k::pf_dense(q, m, w_tsv, static_cast<const bf16 *>(a2), Cd, k::PfOut{nullptr, tsv + static_cast<size_t>(r0) * 2 * Rk, 2 * Rk});
    q.wait();
  }
  for (void *p : {a, a2, m_wl, m_p2}) fab_.release(p);
  fab_.release(stage);
}

std::vector<std::map<std::string, load::DeviceTensor>> DFlash::load_nvfp4(const model::Checkpoint &ck, const std::vector<DFlashNvfp4> &mats) {
  const bool i8 = opt_.dense_bytes != 2;
  std::vector<std::map<std::string, load::DeviceTensor>> out(cards_.size());
  for (const DFlashNvfp4 &m : mats) {
    const DFlashShape s = dflash_nvfp4_shape(ck, m, static_cast<int>(cards_.size()));
    std::vector<std::vector<uint16_t>> slices = dflash_nvfp4_read(ck, m, static_cast<int>(cards_.size()), opt_.threads);
    const size_t kk = static_cast<size_t>(s.k), tile_bytes = k::dense_packed_elems(s.n, s.k) * (i8 ? 1 : 2);
    for (size_t c = 0; c < cards_.size(); ++c) {
      const std::vector<uint16_t> &w = slices[c];
      std::vector<uint8_t> tiles(tile_bytes);
      std::vector<float> scale(i8 ? static_cast<size_t>(s.n) : 0);
      if (i8) {
        std::vector<int8_t> codes(w.size());
        dflash_rows_parallel(s.n, opt_.threads, [&](int r0, int r1) {
          k::quantize_i8_rows(w.data() + r0 * kk, r1 - r0, s.k, codes.data() + r0 * kk, scale.data() + r0);
          k::pack_dense_i8_rows(codes.data(), s.n, s.k, r0, r1, reinterpret_cast<int8_t *>(tiles.data()));
        });
      } else {
        dflash_rows_parallel(s.n, opt_.threads, [&](int r0, int r1) { k::pack_dense_bf16_rows(w.data(), s.n, s.k, r0, r1, reinterpret_cast<uint16_t *>(tiles.data())); });
      }
      auto put = [&](const void *src, size_t bytes) {
        void *p = fab_.alloc(c, bytes);
        cards_[c].mem.push_back(p);
        bytes_[c] += bytes;
        fab_.compute(c).memcpy(p, src, bytes).wait();
        return p;
      };
      load::DeviceTensor t;
      t.store = i8 ? model::DenseSpec::Store::i8 : model::DenseSpec::Store::bf16;
      t.ptr = static_cast<const uint8_t *>(put(tiles.data(), tile_bytes));
      if (i8) t.scale = static_cast<const float *>(put(scale.data(), scale.size() * 4));
      t.rows = s.n, t.cols = s.k;
      t.bytes = tile_bytes + scale.size() * 4;
      out[c].emplace(m.key, t);
    }
  }
  return out;
}

DFlash::~DFlash() {
  for (size_t c = 0; c < fab_.size(); ++c) fab_.compute(c).wait();
  graphs_.clear();
  for (auto &cd : cards_)
    for (void *p : cd.mem) fab_.release(p);
  if (host_) fab_.release(host_);
  if (codebook_) fab_.release(codebook_);
}

size_t DFlash::card_bytes(int c) const {
  size_t b = bytes_[static_cast<size_t>(c)];
  for (const auto &kv : dense_->stats().card_bytes[static_cast<size_t>(c)]) b += kv.second;
  if (head_store_)
    for (const auto &kv : head_store_->stats().card_bytes[static_cast<size_t>(c)]) b += kv.second;
  return b;
}

int DFlash::feature_of(int layer) const {
  for (size_t j = 0; j < cfg_.target_layers.size(); ++j)
    if (cfg_.target_layers[j] == layer) return static_cast<int>(j);
  return -1;
}

void DFlash::capture(int c, sycl::queue &q, int j, const bf16 *res, int rows, bf16 *dst) const {
  const int H = cfg_.hidden;
  const int lo = std::max(j * H, c * fcols_), hi = std::min((j + 1) * H, (c + 1) * fcols_);
  if (hi > lo) k::df_copy_cols(q, rows, res, H, lo - j * H, dst, fcols_, lo - c * fcols_, hi - lo);
}

void DFlash::capture_mean(int c, sycl::queue &q, int j, const bf16 *res, int streams, int rows, bf16 *dst) const {
  const int H = cfg_.hidden;
  const int lo = std::max(j * H, c * fcols_), hi = std::min((j + 1) * H, (c + 1) * fcols_);
  if (hi > lo) k::df_mean_cols(q, rows, res, streams, H, lo - j * H, dst, fcols_, lo - c * fcols_, hi - lo);
}

const char *const *DFlash::stage_names() {
  static const char *const n[kStages] = {"context fc + norm", "context k|v + prep", "norm + conv proj + conv", "q, k|v", "prep + attention",
                                         "o + sum + conv", "mlp norm + conv proj + conv", "gate|up + swiglu", "down + sum + conv", "head + top-k + select"};
  return n;
}

namespace {
// ds_tree's noise for a DFlashOptions::tree_noise mode over the segments' records
k::DsTreeNoise ds_tree_noise(DFlashOptions::TreeNoise mode, const k::DraftNoiseRec *rec) {
  switch (mode) {
    case DFlashOptions::TreeNoise::off: return {};
    case DFlashOptions::TreeNoise::always: return {rec};
    case DFlashOptions::TreeNoise::by_temperature:  // core::Sampler's inv_t is 1.0f / T: equal at T = the bound
      return {rec, 1.0f / static_cast<float>(kTreeNoiseFromTemperature)};
  }
  return {};
}
}  // namespace

// Every GPU operation of a pass (pass() fills the pinned words first). Recorded into graphs, or run directly with
// DFlashOptions::profile (each stage waited and timed).
void DFlash::submit(int ns, int ctx_rows, int block_rows, int ctx_row0, int tree) {
  const int H = cfg_.hidden, rc = ns * ctx_rows, rb = ns * block_rows;
  const size_t C = cards_.size();
  const float eps = static_cast<float>(cfg_.eps);
  auto wire_of = [&](Card &cd) -> const k::PairWire * { return C > 1 ? &cd.wire : nullptr; };  // TP1: no two-card sum
  // A sum of the pass: every card ends with every row. Four cards, from kOwnerSumRows rows: each row is summed by its
  // owner (the partials go there by copies) and the owners share their rows by copies, instead of two hops of every
  // row's fp32 partial through the mailboxes; the same bits ((p0 + p1) + (p2 + p3) either way). A card writes its rows
  // into its peers' `out`: safe by the pass's order, because the next sum into the same buffer completes on a card only
  // after every peer sent the partial of that sum, and a peer's GEMM that makes it is queued behind its readers of `out`.
  auto reduce = [&](Card &cd, sycl::queue &q, int rows, int parity, bf16 *Card::*out) {
    if (C != 4 || rows < kOwnerSumRows) {
      k::pair_reduce(q, rows, H, cd.part, wire_of(cd), parity, cd.*out);
      return;
    }
    k::pair_reduce(q, rows, H, cd.part, &cd.own_wire, parity, cd.*out);
    k::OwnerShare share = cd.own_share;
    for (size_t i = 0; i < C; ++i) share.copy.buf[i] = cards_[i].*out;
    k::owner_share(q, rows, H, cd.*out, share, parity);
  };
  int32_t *ids = host_ + kIdsOff, *rec = host_ + kRecOff, *anc = host_ + kAnchorOff;
  // every pair_reduce on the wire alternates its parity: draw one only for a sum that runs
  const int pc = rc > 0 ? wire_parity() : 0;  // the fc sum (context rows)
  auto t_mark = std::chrono::steady_clock::now();
  auto mark = [&](int stage) {  // profile only: every stage waited on both cards
    if (!opt_.profile) return;
    for (size_t c = 0; c < C; ++c) fab_.compute(c).wait();
    const auto now = std::chrono::steady_clock::now();
    stage_ms_[stage] += std::chrono::duration<double, std::milli>(now - t_mark).count();
    t_mark = now;
  };
  if (opt_.profile) {
    for (size_t c = 0; c < C; ++c) fab_.compute(c).wait();
    t_mark = std::chrono::steady_clock::now();
  }
  for (size_t c = 0; c < C; ++c) {
    Card &cd = cards_[c];
    auto &q = fab_.compute(c);
    q.memcpy(cd.rec, rec, static_cast<size_t>(ns) * k::kSegRec * 4);
    // DSpine: every card's bridge reads the anchors (before the fc sum: a host copy behind a queued mailbox wait can hold
    // the submitting thread until the peer's 1 s wait gives up, eager / profile passes)
    if (rb > 0 && cfg_.kind == DFlashConfig::Kind::dspine) q.memcpy(cd.anchors, anc, static_cast<size_t>(ns) * 4);
    if (rc > 0) {
      k::dense_gemm(q, rc, cd.feat_step + static_cast<size_t>(ctx_row0) * fcols_, cd.fc, cd.part);
      reduce(cd, q, rc, pc, &Card::t);
      k::rms_norm_plain(q, rc, H, cd.t, nullptr, cd.hnorm, eps, cd.tn);
    }
    if (rb > 0) {
      if (tgt_.gather) tgt_.gather(q, static_cast<int>(c), ids, rb, cd.res);  // the target's own gather (arch flint)
      else k::embed_gather(q, tgt_.embed[c], ids, rb, H, 1, cd.res);
    }
  }
  mark(0);
  const k::DfRope rope{nullptr, nullptr, static_cast<int>(cap_)};
  // gate | up + swiglu: the dense GEMM and the swiglu launch, or (int4 matrices) the W4 GEMM with swiglu in its epilogue
  auto gate_up = [&](sycl::queue &q, int rows, const bf16 *x, const Layer &ly, Card &cd) {
    if (ly.gate_up.is_w4()) {  // its kernel takes 32 rows: a wider pass (64-row steps) in calls of 32
      for (int r0 = 0; r0 < rows; r0 += k::kStepRows32)
        k::w4a16_gemm_rows_swiglu(q, std::min(rows - r0, k::kStepRows32), x + static_cast<size_t>(r0) * H, ly.gate_up.w4.w, ly.gate_up.w4.scales, cd.silu,
                                  cd.h + static_cast<size_t>(r0) * ipc_, ipc_, H);
      return;
    }
    k::dense_gemm(q, rows, x, ly.gate_up.d, cd.gu);
    k::swiglu(q, rows, ipc_, cd.gu, cd.h);
  };
  // Stage-major: each stage is submitted for both cards before the next (a card's sum never waits on the peer's host
  // submission of the whole layer); profile marks sit between the stages.
  for (int l = 0; l < cfg_.layers; ++l) {
    const int pa = rb > 0 ? wire_parity() : 0, pm = rb > 0 ? wire_parity() : 0;
    auto each = [&](int stage, const std::function<void(Card &, const Layer &, sycl::queue &)> &fn) {
      for (size_t c = 0; c < C; ++c) fn(cards_[c], cards_[c].layers[static_cast<size_t>(l)], fab_.compute(c));
      mark(stage);
    };
    const int pn = cards_[0].layers[static_cast<size_t>(l)].aproj.n;
    if (rc > 0)  // the verified rows' context K / V
      each(1, [&](Card &cd, const Layer &ly, sycl::queue &q) {
        k::dense_gemm(q, rc, cd.tn, ly.kv, cd.ykv_c);
        k::df_prep(q, rc, ctx_rows, cd.rec, hq_, hkv_, nullptr, cd.ykv_c, ly.qn, ly.kn, eps, k::DfRope{cd.cos, cd.sin, rope.positions}, nullptr, nullptr, nullptr, ly.ring);
      });
    if (rb == 0) continue;
    if (cfg_.kind == DFlashConfig::Kind::dspine) {  // DSpine's layer (no convolution, a causal block) + its bridge
      const float beps = static_cast<float>(cfg_.bridge_eps);
      each(2, [&](Card &cd, const Layer &ly, sycl::queue &q) { k::rms_norm_plain(q, rb, H, cd.res, nullptr, ly.in_ln, eps, cd.xn); });
      each(3, [&](Card &cd, const Layer &ly, sycl::queue &q) {
        lm_gemm(q, rb, cd.xn, ly.q, cd.yq);
        k::dense_gemm(q, rb, cd.xn, ly.kv, cd.ykv_b);
      });
      each(4, [&](Card &cd, const Layer &ly, sycl::queue &q) {
        k::df_prep(q, rb, block_rows, cd.rec, hq_, hkv_, cd.yq, cd.ykv_b, ly.qn, ly.kn, eps, k::DfRope{cd.cos, cd.sin, rope.positions}, cd.qb, cd.kb, cd.vb, ly.ring);
        k::df_attn(q, rb, block_rows, cd.rec, hq_, hkv_, cd.qb, cd.kb, cd.vb, ly.ring, cfg_.window, cd.apart, cd.attn, true);
      });
      each(5, [&](Card &cd, const Layer &ly, sycl::queue &q) {
        lm_gemm(q, rb, cd.attn, ly.o, cd.part);
        reduce(cd, q, rb, pa, &Card::mix);
      });
      each(6, [&](Card &cd, const Layer &ly, sycl::queue &q) { k::rms_norm_plain(q, rb, H, cd.res, cd.mix, ly.post_ln, eps, cd.xn); });
      each(7, [&](Card &cd, const Layer &ly, sycl::queue &q) {
        gate_up(q, rb, cd.xn, ly, cd);
      });
      each(8, [&](Card &cd, const Layer &ly, sycl::queue &q) {
        lm_gemm(q, rb, cd.h, ly.down, cd.part);
        reduce(cd, q, rb, pm, &Card::mlp);
        // the bridge: raw = res + mlp -> codes -> the predecessor message -> res = raw + rms delta (rows past the anchor)
        k::ds_bridge_in(q, rb, H, cd.res, cd.mlp, beps, cd.brms, cd.xc);
        k::dense_gemm(q, rb, cd.xc, ly.bread, cd.bproj);
        k::ds_codes(q, rb, block_rows, cd.bproj, cd.anchors, codebook_, beps, cd.bcode);
        k::dense_gemm(q, rb, cd.bcode, cd.bpack, cd.bpacked);
        k::ds_message(q, rb, block_rows, cd.bpacked, cd.bbias, cd.bmsg);
        k::dense_gemm(q, rb, cd.bmsg, ly.bwrite, cd.part);
        k::ds_bridge_out(q, rb, block_rows, H, cd.res, cd.brms, cd.part);
      });
      continue;
    }
    // attention sublayer: norm, prepare conv, q | k | v, prep, attention, o + sum, finish conv
    each(2, [&](Card &cd, const Layer &ly, sycl::queue &q) {
      k::rms_norm_plain(q, rb, H, cd.res, l > 0 ? cd.mlp : nullptr, ly.in_ln, eps, cd.xn);
      k::dense_gemm(q, rb, cd.xn, ly.aproj, cd.dyn);
      k::df_conv(q, rb, block_rows, H, cfg_.conv_group, cd.xn, cd.dyn, pn, 0, ly.abase, cd.xc);
    });
    each(3, [&](Card &cd, const Layer &ly, sycl::queue &q) {
      lm_gemm(q, rb, cd.xc, ly.q, cd.yq);
      k::dense_gemm(q, rb, cd.xc, ly.kv, cd.ykv_b);
    });
    each(4, [&](Card &cd, const Layer &ly, sycl::queue &q) {
      k::df_prep(q, rb, block_rows, cd.rec, hq_, hkv_, cd.yq, cd.ykv_b, ly.qn, ly.kn, eps, k::DfRope{cd.cos, cd.sin, rope.positions}, cd.qb, cd.kb, cd.vb, ly.ring);
      k::df_attn(q, rb, block_rows, cd.rec, hq_, hkv_, cd.qb, cd.kb, cd.vb, ly.ring, cfg_.window, cd.apart, cd.attn, cfg_.causal);
    });
    each(5, [&](Card &cd, const Layer &ly, sycl::queue &q) {
      lm_gemm(q, rb, cd.attn, ly.o, cd.part);
      reduce(cd, q, rb, pa, &Card::mix);
      k::df_conv(q, rb, block_rows, H, cfg_.conv_group, cd.mix, cd.dyn, pn, 1, ly.abase + 2 * H, cd.xc);
    });
    // MLP sublayer
    each(6, [&](Card &cd, const Layer &ly, sycl::queue &q) {
      k::rms_norm_plain(q, rb, H, cd.res, cd.xc, ly.post_ln, eps, cd.xn);
      k::dense_gemm(q, rb, cd.xn, ly.mproj, cd.dyn);
      k::df_conv(q, rb, block_rows, H, cfg_.conv_group, cd.xn, cd.dyn, pn, 0, ly.mbase, cd.xc);
    });
    each(7, [&](Card &cd, const Layer &ly, sycl::queue &q) {
      gate_up(q, rb, cd.xc, ly, cd);
    });
    each(8, [&](Card &cd, const Layer &ly, sycl::queue &q) {
      lm_gemm(q, rb, cd.h, ly.down, cd.part);
      reduce(cd, q, rb, pm, &Card::mix);
      k::df_conv(q, rb, block_rows, H, cfg_.conv_group, cd.mix, cd.dyn, pn, 1, ly.mbase + 2 * H, cd.mlp);
    });
  }
  if (rb > 0) {
    for (size_t c = 0; c < C; ++c) {
      Card &cd = cards_[c];
      auto &q = fab_.compute(c);
      k::rms_norm_plain(q, rb, H, cd.res, cfg_.kind == DFlashConfig::Kind::dspine ? nullptr : cd.mlp, cd.fnorm, eps, cd.hout);
      const LmMat &hw = head_w_.empty() ? tgt_.lm[c] : head_w_[c];
      lm_gemm(q, rb, cd.hout, hw, cd.logits);
      k::df_topk(q, cd.logits, hw.n, rb, hw.n, static_cast<int>(c) * hw.n, cd.topk_scratch, C > 1 ? &cd.tw : nullptr, cd.keys);
    }
    // card 0 selects only after both cards' merges are queued: a device-to-host copy can block the submitting thread
    // until its queue drains, and card 0's merge waits on card 1's list (a 1 s mailbox timeout per pass)
    Card &cd = cards_[0];
    auto &q = fab_.compute(0);
    if (opt_.logit_cap > 0.f || opt_.logit_mult != 1.f) k::df_cap_keys(q, rb, cd.keys, opt_.logit_mult, opt_.logit_cap);
    q.memcpy(cd.noise, host_ + kNoiseOff, static_cast<size_t>(ns) * sizeof(k::DraftNoiseRec));  // read at replay
    if (cfg_.kind == DFlashConfig::Kind::dspine) {
      const k::DsTail tail{cd.res, H, eps, cd.brms, cd.bmsg};
      if (tree > 0)  // DSpine's best-first tree
        k::ds_tree(q, ns, block_rows, cd.keys, cd.bpacked, cd.tsv, cd.tg, cd.bbias, tail, sub_k_, sub_s0_, tree, static_cast<float>(opt_.tree_cut), cd.drafts,
                   static_cast<float>(1.0 / (opt_.tree_temp > 0 ? opt_.tree_temp : 1.5)),  // DSpine's auto 1.5
                   ds_tree_noise(opt_.tree_noise, cd.noise));
      else
        k::ds_select(q, ns, block_rows, cd.keys, cd.bpacked, cd.tsv, cd.tg, cd.bbias, tail, sub_k_, sub_s0_, cd.drafts, cd.noise);
    } else {
      k::dense_gemm(q, rb, cd.hout, cd.sel, cd.hp);
      q.memcpy(cd.anchors, anc, static_cast<size_t>(ns) * 4);
      if (tree > 0)  // the best-first tree (its words in the drafts' buffers)
        k::df_tree(q, ns, block_rows, cd.keys, cd.hp, cfg_.sel_rank, cd.pred_cb, cd.succ_cb, cd.anchors, sub_k_, sub_s0_, tree, static_cast<float>(opt_.tree_cut), cd.drafts,
                   static_cast<float>(1.0 / (opt_.tree_temp > 0 ? opt_.tree_temp : 1.0)));  // DFlash 2's auto 1
      else
        k::df_select(q, ns, block_rows, cd.keys, cd.hp, cfg_.sel_rank, cd.pred_cb, cd.succ_cb, cd.anchors, sub_k_, sub_s0_, cd.drafts, cd.noise);
    }
    q.memcpy(host_ + kDraftOff, cd.drafts, static_cast<size_t>(tree > 0 ? ns * k::kDfTreeInts : ns * (block_rows - 1)) * 4);
    q.memcpy(host_ + kKeysOff, cd.keys, static_cast<size_t>(rb) * k::kDfTopK * 8);  // the drafts' confidences
  }
  mark(9);
}

int DFlash::tree_nodes(int ns, int block_rows, int step_seqs) const {
  if (!drafts_trees_at(std::max(ns, step_seqs)) || block_rows < 2) return 0;
  return std::min({block_rows > k::kStepRows8 ? opt_.tree_wide : opt_.tree, k::kTreeRows - 1, block_rows - 1});
}

size_t DFlash::graph_cap() const {
  double gib = std::numeric_limits<double>::infinity();  // the smallest card's
  for (size_t c = 0; c < cards_.size(); ++c)
    gib = std::min(gib, static_cast<double>(fab_.compute(c).get_device().get_info<sycl::info::device::global_mem_size>()) / 1073741824.0);
  return draft_graph_cap(util::env_int("XEN_DRAFT_GRAPHS"), util::env_starts_with_one("XEN_STEP_GRAPHS"), opt_.graphs_large, gib);
}

// A pass's launches recorded from the key's start parity, one graph per card; nothing runs and par_ stays.
DFlash::Graph DFlash::record(const GraphKey &key) {
  namespace sx = sycl::ext::oneapi::experimental;
  const auto [ns, ctx_rows, block_rows, ctx_row0, start_par, tree] = key;
  const auto tr = std::chrono::steady_clock::now();
  const size_t C = cards_.size();
  std::vector<sx::command_graph<sx::graph_state::modifiable>> g;
  for (size_t c = 0; c < C; ++c) g.emplace_back(fab_.compute(c).get_context(), fab_.compute(c).get_device());
  const int p0 = par_;
  par_ = start_par;
  for (size_t c = 0; c < C; ++c) g[c].begin_recording(fab_.compute(c));
  try {
    submit(ns, ctx_rows, block_rows, ctx_row0, tree);
  } catch (...) {
    for (size_t c = 0; c < C; ++c) g[c].end_recording();
    par_ = p0;
    throw;
  }
  for (size_t c = 0; c < C; ++c) g[c].end_recording();
  Graph e;
  e.end_par = par_;
  par_ = p0;
  for (size_t c = 0; c < C; ++c) e.exec.push_back(g[c].finalize());
  ++graphs_n_;
  graphs_ms_ += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tr).count();
  return e;
}

int DFlash::record_pass(const DraftPassShape &p) {
  if (opt_.profile || p.ns < 1 || p.ns > opt_.slots || p.ctx_rows < 0 || p.block_rows < 2 || p.block_rows > cfg_.block || p.ns * std::max(p.ctx_rows, p.block_rows) > rows_)
    return 0;
  int n = 0;
  for (const int par : {par_, par_ ^ 1}) {  // a pass with context rows flips the parity of the next one's start
    const GraphKey key{p.ns, p.ctx_rows, p.block_rows, 0, par, tree_nodes(p.ns, p.block_rows, p.step_seqs)};
    if (graphs_.count(key) || graphs_.size() >= graph_cap()) continue;
    graphs_.emplace(key, record(key)).first->second.used = ++graph_tick_;
    ++n;
  }
  return n;
}

std::vector<std::vector<int32_t>> DFlash::pass(const std::vector<Seg> &segs, int ctx_rows, int block_rows, int ctx_row0, int step_seqs) {
  const int ns = static_cast<int>(segs.size());
  if (ns < 1 || ns > k::kMaxSegs || ctx_rows < 0 || block_rows < 0 || block_rows == 1 || ctx_row0 < 0 || ctx_row0 + ns * ctx_rows > rows_ || ns * block_rows > rows_ ||
      block_rows > cfg_.block || (ctx_rows == 0 && block_rows == 0))
    throw std::invalid_argument("dflash: pass segments / rows");
  for (const auto &g : segs)
    if (g.slot < 0 || g.slot >= opt_.slots || g.ctx_p0 < 0 || g.ctx_p0 + ctx_rows > cap_ || (block_rows > 0 && (g.start < 1 || g.start + block_rows > cap_)))
      throw std::invalid_argument("dflash: pass slot / positions");
  const size_t C = cards_.size();
  const int rb = ns * block_rows;
  if (opt_.ctx_defer > 0) {  // the deferred context
    if (block_rows == 0) {   // context only: stash the rows, no pass
      const auto t0 = std::chrono::steady_clock::now();
      defer(segs, ctx_rows, ctx_row0);
      ms_ = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
      return std::vector<std::vector<int32_t>>(static_cast<size_t>(ns));
    }
    // the block reads the ring below its start: the deferred rows first (this pass's own context rows rewrite from ctx_p0)
    for (const auto &g : segs) settle(g.slot, ctx_rows > 0 ? g.ctx_p0 : g.start);
  }
  // The pinned words of the last pass are free: only a pass's launches read or write them, and they are its graphs'.
  // Waited at the pass's end already, unless an error ended that wait early. XEN_UNFUSED's draft_wait bit drains the
  // queues here and at the pass's end, as before: no GPU has shown yet that a graph's event ends after its host copies.
  static const bool drain = !util::fused(util::Fused::draft_wait);
  for (sycl::event &e : pass_ev_) e.wait();
  for (size_t c = 0; c < C && drain; ++c) fab_.compute(c).wait();
  const auto t0 = std::chrono::steady_clock::now();
  // A tree for one greedy sequence (DFlash 2's selector or DSpine's), or a tree per segment for steps of up to tree_seqs
  // sequences. Sampled segments draft the same tree (the engine walks it with the sampler's draws); with
  // DFlashOptions::tree_noise (DSpine) their tree scores also carry those draws. The tree holds at most the step's depth (block_rows - 1 drafts):
  // a best-first tree of that budget, not the preorder prefix of a larger one (several sequences draft shallower blocks).
  const int tree = tree_nodes(ns, block_rows, step_seqs);
  tree_par_.assign(static_cast<size_t>(ns), {});
  int32_t *ids = host_ + kIdsOff, *rec = host_ + kRecOff, *anc = host_ + kAnchorOff;
  std::memset(rec, 0, k::kMaxSegs * k::kSegRec * 4);
  auto *nz = reinterpret_cast<k::DraftNoiseRec *>(host_ + kNoiseOff);
  for (int i = 0; i < ns; ++i) {
    const Seg &g = segs[static_cast<size_t>(i)];
    nz[i] = static_cast<size_t>(g.slot) < noise_.size() ? noise_[static_cast<size_t>(g.slot)] : k::DraftNoiseRec{};
    int32_t *w = rec + i * k::kSegRec;
    w[k::kDfRecStart] = static_cast<int32_t>(g.start);
    w[k::kDfRecCtx] = static_cast<int32_t>(g.ctx_p0);
    w[k::kDfRecSlot] = g.slot;
    anc[i] = g.anchor;
    for (int r = 0; r < block_rows; ++r) ids[i * block_rows + r] = r == 0 ? g.anchor : static_cast<int32_t>(cfg_.mask_id);
  }
  if (opt_.profile) {  // stage waits inside: no graph, the pass ends with the queues drained
    submit(ns, ctx_rows, block_rows, ctx_row0, tree);
    ++stage_passes_;
    for (size_t c = 0; c < C; ++c) fab_.compute(c).wait_and_throw();
  } else {
    // One recorded graph per card per (segments, context rows, block rows, first context row, start parity); every
    // per-pass input is in the pinned words / device records.
    const GraphKey key{ns, ctx_rows, block_rows, ctx_row0, par_, tree};
    auto it = graphs_.find(key);
    if (it == graphs_.end()) {
      // Bounded: each pass graph holds ~10 MiB of device memory per card, and mixed concurrency with adaptive draft depths
      // keeps producing new keys (unbounded, multi-agent traffic filled 24 GB cards in 15-25 min). Every pass waits for
      // its graphs on every card (below, and at the next pass's start), so an evicted graph is never in flight.
      const size_t cap = graph_cap();
      while (graphs_.size() >= cap) {
        auto lru = graphs_.begin();
        for (auto g = graphs_.begin(); g != graphs_.end(); ++g)
          if (g->second.used < lru->second.used) lru = g;
        graphs_.erase(lru);
        if (graphs_evicted_++ == 0)
          std::fprintf(stderr, "dflash: pass graphs at the cap of %zu (XEN_DRAFT_GRAPHS): the least recently used is evicted from now on\n", cap);
      }
      it = graphs_.emplace(key, record(key)).first;
    }
    it->second.used = ++graph_tick_;
    // both cards' graphs in flight together: the mailbox waits inside pair up across the cards
    pass_ev_.resize(C);
    for (size_t c = 0; c < C; ++c) pass_ev_[c] = fab_.compute(c).ext_oneapi_graph(it->second.exec[c]);
    par_ = it->second.end_par;
    // The graphs' ends, not the queues': card 0's graph ends with the copies of the drafts and their keys into the
    // pinned words (read below), and every card's graph holds its readers of the pinned words.
    for (sycl::event &e : pass_ev_) e.wait_and_throw();
    for (size_t c = 0; c < C && drain; ++c) fab_.compute(c).wait_and_throw();
  }
  std::vector<std::vector<int32_t>> out(static_cast<size_t>(ns));
  if (keep_probs_ && rb > 0 && probs_.empty()) probs_.resize(static_cast<size_t>(opt_.slots));
  if (rb > 0 && tree > 0) {  // the tree's nodes (join order) as verify rows (preorder), per segment
    for (int s = 0; s < ns; ++s) {
      if (keep_probs_) probs_[static_cast<size_t>(segs[static_cast<size_t>(s)].slot)].clear();
      const int32_t *w = host_ + kDraftOff + s * k::kDfTreeInts;
      const int n = std::clamp(w[0], 0, k::kTreeRows - 1);
      int jpar[k::kTreeRows] = {-1}, node[k::kTreeRows] = {}, par[k::kTreeRows] = {};
      for (int i = 1; i <= n; ++i) jpar[i] = w[k::kTreeRows + i];
      k::tree_preorder(jpar, n + 1, node, par);
      tree_par_[static_cast<size_t>(s)].assign(par, par + n + 1);
      for (int r = 1; r <= n; ++r) out[static_cast<size_t>(s)].push_back(w[node[r]]);
    }
  } else if (rb > 0)
    for (int i = 0; i < ns; ++i) {
      auto &o = out[static_cast<size_t>(i)];
      o.assign(host_ + kDraftOff + i * (block_rows - 1), host_ + kDraftOff + (i + 1) * (block_rows - 1));
      if (keep_probs_) {  // the drafts' probabilities (draft_probs), before a cut below shortens the drafts
        std::vector<double> p;
        probs_of(o, i * block_rows, p);
        probs_[static_cast<size_t>(segs[static_cast<size_t>(i)].slot)].assign(p.begin(), p.end());
      }
      // one sequence only: a step of several shares its rows (the shortest segment sets them for all)
      if (opt_.conf_cut > 0 && ns == 1) o.resize(static_cast<size_t>(confident(o, i * block_rows)));
    }
  ms_ = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  return out;
}

void DFlash::prefill_ctx(int m, int64_t pos0, int slot, const std::vector<Lend> &lend, int parity, int row0) {
  if (m < 1 || row0 < 0 || row0 + m > opt_.prefill_rows || pos0 < 0 || pos0 + m > cap_ || slot < 0 || slot >= opt_.slots)
    throw std::invalid_argument("dflash: prefill rows");
  settle(slot, pos0);  // the slot's deferred rows below the chunk first
  const int H = cfg_.hidden;
  const float eps = static_cast<float>(cfg_.eps);
  // Stage-major over the cards: every card's fc and sum are queued before any card's later work. A sum waits on the
  // device for the peer card's partial, so a host wait after card 0's sum but before card 1's fc (pf_dense's oneDNN
  // route checks a new shape with a read-back and frees a scratch: both wait for the queue) would stall card 0 until the
  // sum's bounded wait gives up and leave a wrong context sum.
  for (size_t c = 0; c < cards_.size(); ++c) {
    Card &cd = cards_[c];
    auto &q = fab_.compute(c);
    // the record from kernel arguments: no pinned words a later chunk could rewrite before the copy runs (the 27B waits
    // after every chunk; qwen38's next chunk may be submitted before this one ran)
    k::df_rec_set(q, cd.pf_rec, pos0, slot);
    k::pf_dense(q, m, cd.fc, cd.feat_pf + static_cast<size_t>(row0) * fcols_, fcols_, k::PfOut{lend[c].part, nullptr, H});
  }
  for (size_t c = 0; c < cards_.size(); ++c) k::pair_reduce_rows(fab_.compute(c), m, H, lend[c].part, lend[c].wire, parity, lend[c].t);
  for (size_t c = 0; c < cards_.size(); ++c) {
    Card &cd = cards_[c];
    const Lend &b = lend[c];
    auto &q = fab_.compute(c);
    k::rms_norm_plain(q, m, H, b.t, nullptr, cd.hnorm, eps, b.tn);
    const k::DfRope rp{cd.cos, cd.sin, static_cast<int>(cap_)};
    for (const Layer &ly : cd.layers) {
      k::pf_dense(q, m, ly.kv, b.tn, H, k::PfOut{b.ykv, nullptr, ly.kv.n});
      k::df_prep(q, m, 0, cd.pf_rec, hq_, hkv_, nullptr, b.ykv, ly.qn, ly.kn, eps, rp, nullptr, nullptr, nullptr, ly.ring);
    }
  }
}

void DFlash::save_step_features(int rows) {
  if (rows < 1 || rows > rows_) throw std::invalid_argument("dflash: save_step_features rows");
  for (size_t c = 0; c < cards_.size(); ++c)
    fab_.compute(c).memcpy(cards_[c].feat_save, cards_[c].feat_step, static_cast<size_t>(rows) * fcols_ * 2);
}

void DFlash::stage_step_features(const int (&map)[kRows], int n) {
  for (size_t c = 0; c < cards_.size(); ++c) k::df_rows_gather(fab_.compute(c), n, fcols_, cards_[c].feat_save, cards_[c].feat_step, map);
}

void DFlash::set_noise(int slot, uint64_t key, uint64_t pos, float inv_t) {
  if (slot < 0 || slot >= opt_.slots) return;
  if (noise_.size() != static_cast<size_t>(opt_.slots)) noise_.assign(static_cast<size_t>(opt_.slots), k::DraftNoiseRec{});
  auto &r = noise_[static_cast<size_t>(slot)];
  r.key = key, r.pos = pos, r.inv_t = inv_t;
}

// How many of a segment's drafts to keep: the chain of their confidences (each draft's softmax probability among its
// block row's top-16 logits; draft j comes from block row j + 1) stays >= conf_cut.
int DFlash::confident(const std::vector<int32_t> &drafts, int row0) const {
  std::vector<double> p;
  probs_of(drafts, row0, p);
  double run = 1;
  for (size_t j = 0; j < p.size(); ++j) {
    run *= p[j];
    if (run < opt_.conf_cut) return static_cast<int>(j);
  }
  return static_cast<int>(drafts.size());
}

void DFlash::probs_of(const std::vector<int32_t> &drafts, int row0, std::vector<double> &out) const {
  const auto *keys = reinterpret_cast<const uint64_t *>(host_ + kKeysOff);
  out.resize(drafts.size());
  for (size_t j = 0; j < drafts.size(); ++j) {
    const uint64_t *kr = keys + (static_cast<size_t>(row0) + j + 1) * k::kDfTopK;
    double mx = -1e30, se = 0, sel = -1e30;
    for (int b = 0; b < k::kDfTopK; ++b) mx = std::max(mx, static_cast<double>(k::df_key_value(kr[b])));
    for (int b = 0; b < k::kDfTopK; ++b) {
      const double v = k::df_key_value(kr[b]);
      se += std::exp(v - mx);
      int64_t t = k::df_key_index(kr[b]);
      if (sub_k_ > 0 && t >= sub_k_) t = t - sub_k_ + sub_s0_;
      if (t == drafts[j]) sel = v;
    }
    out[j] = sel > -1e29 ? std::exp(sel - mx) / se : 0.0;
  }
}

// ---- the deferred context ----
// A context-only pass's rows (the verified rows of a step without drafts) are stashed per slot; the ring sees them at
// the next settle(), as one many-row pass (fc, sum, norm, five kv projections, ring writes: prefill_ctx's kernels).
// Rows of a later step that start inside the stashed rows replace the rows from there on (a step rewrites the
// positions its last verify rejected), as the passes would have in order.
void DFlash::defer(const std::vector<Seg> &segs, int ctx_rows, int ctx_row0) {
  const int ns = static_cast<int>(segs.size()), B = opt_.ctx_defer;
  if (ctx_rows < 1) return;
  if (ctx_rows > B) throw std::invalid_argument("dflash: context rows past the deferred backlog");
  if (pend_.empty()) pend_.resize(static_cast<size_t>(opt_.slots));
  int64_t dst[k::kMaxSegs] = {};
  for (int i = 0; i < ns; ++i) {
    const Seg &g = segs[static_cast<size_t>(i)];
    Pend &p = pend_[static_cast<size_t>(g.slot)];
    if (p.n > 0 && (g.ctx_p0 < p.p0 || g.ctx_p0 > p.p0 + p.n)) settle(g.slot, g.ctx_p0);  // not a continuation
    if (p.n == 0) p.p0 = g.ctx_p0;
    int keep = static_cast<int>(g.ctx_p0 - p.p0);
    if (keep + ctx_rows > B) {  // full: the rows before these into the ring now
      settle(g.slot, g.ctx_p0);
      p.p0 = g.ctx_p0;
      keep = 0;
    }
    dst[i] = static_cast<int64_t>(g.slot) * B + keep;
    p.n = keep + ctx_rows;
  }
  for (size_t c = 0; c < cards_.size(); ++c) {
    Card &cd = cards_[c];
    k::df_ctx_stash(fab_.compute(c), ns, ctx_rows, fcols_, cd.feat_step + static_cast<size_t>(ctx_row0) * fcols_, cd.backlog, dst);
  }
}

void DFlash::settle(int slot, int64_t pos) {
  if (pend_.empty() || slot < 0 || slot >= opt_.slots) return;
  Pend &p = pend_[static_cast<size_t>(slot)];
  if (p.n == 0) return;
  const int64_t keep = std::clamp<int64_t>(pos - p.p0, 0, p.n);
  if (keep > 0) flush(slot, static_cast<int>(keep));
  p.n = 0;
}

void DFlash::flush(int slot, int m) {
  const int H = cfg_.hidden;
  const float eps = static_cast<float>(cfg_.eps);
  const int par = fl_par_;
  fl_par_ ^= 1;
  const int64_t p0 = pend_[static_cast<size_t>(slot)].p0;
  // stage-major over the cards, as prefill_ctx (no host wait between a card's sum and its peer's fc)
  for (size_t c = 0; c < cards_.size(); ++c) {
    Card &cd = cards_[c];
    auto &q = fab_.compute(c);
    k::df_rec_set(q, cd.fl_rec + static_cast<size_t>(slot) * k::kSegRec, p0, slot);
    const bf16 *feat = cd.backlog + static_cast<size_t>(slot) * opt_.ctx_defer * fcols_;
    k::pf_dense(q, m, cd.fc, feat, fcols_, k::PfOut{cd.fl_part, nullptr, H});
  }
  for (size_t c = 0; c < cards_.size(); ++c)
    k::pair_reduce_rows(fab_.compute(c), m, H, cards_[c].fl_part, cards_.size() > 1 ? &cards_[c].fl_wire : nullptr, par, cards_[c].fl_t);
  for (size_t c = 0; c < cards_.size(); ++c) {
    Card &cd = cards_[c];
    auto &q = fab_.compute(c);
    int32_t *rec = cd.fl_rec + static_cast<size_t>(slot) * k::kSegRec;
    k::rms_norm_plain(q, m, H, cd.fl_t, nullptr, cd.hnorm, eps, cd.fl_tn);
    const k::DfRope rp{cd.cos, cd.sin, static_cast<int>(cap_)};
    for (const Layer &ly : cd.layers) {
      k::pf_dense(q, m, ly.kv, cd.fl_tn, H, k::PfOut{cd.fl_ykv, nullptr, ly.kv.n});
      k::df_prep(q, m, 0, rec, hq_, hkv_, nullptr, cd.fl_ykv, ly.qn, ly.kn, eps, rp, nullptr, nullptr, nullptr, ly.ring);
    }
  }
  ++flushes_;
}

void DFlash::set_wire_bf16(bool on) {
  if (on == wire_bf16_) return;
  for (size_t c = 0; c < cards_.size(); ++c) fab_.compute(c).wait();  // no recorded pass in flight
  graphs_.clear();
  wire_bf16_ = on;
  for (auto &cd : cards_) cd.wire.bf16 = on;
}

uint32_t DFlash::wire_error() {
  uint32_t e = 0;
  for (size_t c = 0; c < cards_.size(); ++c) {
    uint32_t v = 0;
    uint32_t v2[2] = {0, 0};
    fab_.compute(c).memcpy(v2, cards_[c].wire.error, 8).wait();
    v = (v2[0] ? 1u : 0u) | (v2[1] ? 2u : 0u);
    e |= v;
  }
  return e;
}

std::vector<uint16_t> DFlash::read_hidden(int rows) {
  std::vector<uint16_t> v(static_cast<size_t>(rows) * cfg_.hidden);
  fab_.compute(0).memcpy(v.data(), cards_[0].hout, v.size() * 2).wait();
  return v;
}

std::vector<uint64_t> DFlash::read_keys(int rows) {
  std::vector<uint64_t> v(static_cast<size_t>(rows) * k::kDfTopK);
  fab_.compute(0).memcpy(v.data(), cards_[0].keys, v.size() * 8).wait();
  return v;
}

std::vector<float> DFlash::read_hp(int rows) {
  std::vector<float> v(static_cast<size_t>(rows) * cfg_.sel_rank);
  fab_.compute(0).memcpy(v.data(), cards_[0].hp, v.size() * 4).wait();
  return v;
}

size_t DFlash::ring_slot_bytes(int c) const {
  return ring_slot_bytes_of(static_cast<int>(cards_[static_cast<size_t>(c)].layers.size()), ring_, hkv_);
}

std::vector<std::pair<void *, size_t>> DFlash::ring_pieces(int c, int slot) const {
  const size_t n = static_cast<size_t>(ring_) * hkv_ * k::kDfDim;
  std::vector<std::pair<void *, size_t>> v;
  for (const auto &ly : cards_[static_cast<size_t>(c)].layers)
    for (bf16 *r : {ly.ring.k, ly.ring.v}) v.push_back({r + static_cast<size_t>(slot) * n, n * 2});
  return v;
}

void DFlash::ring_copy(int c, sycl::queue &q, int slot, void *host, bool save) const {
  const size_t n = static_cast<size_t>(ring_) * hkv_ * k::kDfDim;  // elements of one slot's ring of one layer
  auto *h = static_cast<bf16 *>(host);
  for (const auto &ly : cards_[static_cast<size_t>(c)].layers)
    for (bf16 *r : {ly.ring.k, ly.ring.v}) {
      bf16 *d = r + static_cast<size_t>(slot) * n;
      if (save) q.memcpy(h, d, n * 2);
      else q.memcpy(d, h, n * 2);
      h += n;
    }
}

std::vector<uint16_t> DFlash::read_ring(int c, int layer, int slot, bool v) {
  settle(slot, std::numeric_limits<int64_t>::max());  // the deferred rows first
  const auto &ly = cards_[static_cast<size_t>(c)].layers.at(static_cast<size_t>(layer));
  const size_t n = static_cast<size_t>(ring_) * hkv_ * k::kDfDim;
  std::vector<uint16_t> out(n);
  fab_.compute(static_cast<size_t>(c)).memcpy(out.data(), (v ? ly.ring.v : ly.ring.k) + static_cast<size_t>(slot) * n, n * 2).wait();
  return out;
}

}  // namespace xenithium::arch
