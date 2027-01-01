#include "xenithium/arch/deepseek41/arch.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <map>
#include <sstream>
#include <stdexcept>

#include "xenithium/arch/deepseek41/mxfp4_e8m0_palette.hpp"  // mxgpu::packed_bytes, configure (host-only header)
#include "xenithium/kernels/moe/moe_iq.hpp"  // IqType, iq_block_bytes (host-only header)

namespace xenithium::arch::deepseek41 {

using model::Component;
using model::DType;
using model::ModelConfig;

namespace {

[[noreturn]] void invariant(const std::string &what) { throw std::runtime_error("deepseek41 config: " + what); }

int as_int(int64_t v, const char *key) {
  if (v < 0 || v > (1ll << 31) - 1) invariant(std::string(key) + " out of range");
  return static_cast<int>(v);
}

std::vector<int> as_ints(const std::vector<int64_t> &v, const char *key) {
  std::vector<int> out;
  for (const int64_t x : v) out.push_back(as_int(x, key));
  return out;
}

bool has(const std::vector<int> &v, int x) { return std::find(v.begin(), v.end(), x) != v.end(); }

// The trunk this build serves.
constexpr int kLayers = 40;
constexpr int kMaxExperts = 1024, kMaxTopk = 16;  // kernels::kMoeMaxExperts / kMoeMaxTopk (moe.hpp needs SYCL)

}  // namespace

int64_t slot_state_bytes(const Config &c, int64_t context) {
  const int64_t lat = kernels::kCsaLat, idx = kernels::kCsaIdxDim;
  int64_t bytes = static_cast<int64_t>(c.owned_layers()) * kSlotRing * lat * 2;
  for (const int l : c.kv_sources) {
    if (!c.needs_kv_cache(l)) continue;
    const int ratio = c.ratios[static_cast<size_t>(l)];
    const int64_t pages = (context / ratio + kSlotPage - 1) / kSlotPage;
    bytes += pages * kSlotPage * (lat + idx) * 2;
    if (ratio > 1 && c.owns(l)) bytes += static_cast<int64_t>(kSlotOpen) * 2 * lat * 4;
  }
  return bytes;
}

int mate_ob_layers(const Config &c, const MateObRoom &room) {
  if (room.cards != 8 || !room.int8_dense || room.free_bytes < 0 || c.first_layer != 0) return 0;
  const int64_t spare = room.free_bytes - room.floor_bytes - kMateObMargin - room.exchange_bytes;
  const int64_t layer = 3 * mate_ob_slice_bytes(c.hidden, c.o_width() / room.cards);
  return static_cast<int>(std::clamp<int64_t>(spare / layer, 0, std::min(room.resident_layers, c.layer_end())));
}

std::vector<int> own_row_layers(const Config &c) {
  std::vector<int> layers;
  for (int l = c.first_layer; l <= c.last_state_layer(); ++l)
    if (c.owns(l)) layers.push_back(l);
  return layers;
}

void own_row_scales(const Config &c, std::vector<model::DenseSpec> &plan) {
  for (const int l : own_row_layers(c))
    for (auto &s : plan)
      if (s.name == block_name(l, "attn_output_b.weight")) s.row_scale_all = true;
}

int64_t own_row_bytes(const Config &c) {
  return mate_ob_slice_bytes(c.q_width(), c.q_rank) + mate_ob_slice_bytes(c.o_width(), int64_t{kernels::kCsaHeadGroup} * c.head_dim) +
         mate_ob_slice_bytes(c.hidden, c.o_width());
}

std::string block_name(int layer, const std::string &rest) { return "blk." + std::to_string(layer) + "." + rest; }

int64_t EngramDims::rows_of_layer(int i) const {
  const size_t per = static_cast<size_t>(rows_per_token() / static_cast<int>(layers.size()));
  const size_t first = static_cast<size_t>(i) * per, last = first + per - 1;
  return head_offsets[last] + head_sizes[last] - head_offsets[first];
}

Config Config::truncated(int n) const {
  if (n < 1 || n > layers) throw std::invalid_argument("deepseek41: truncated layers " + std::to_string(n) + " (want 1.." + std::to_string(layers) + ")");
  Config c = *this;
  c.layers = n;
  c.ratios.resize(static_cast<size_t>(n));
  auto cut = [n](std::vector<int> &v) { v.erase(std::remove_if(v.begin(), v.end(), [n](int l) { return l >= n; }), v.end()); };
  cut(c.kv_sources);
  cut(c.index_sources);
  if (!c.is_index_source(c.cand_src)) c.cand_src = c.index_sources.empty() ? -1 : c.index_sources.front();
  return c;  // engram.layers stays whole: the table and its weights do not depend on the trunk's length
}

bool Config::is_kv_source(int layer) const { return has(kv_sources, layer); }
bool Config::is_index_source(int layer) const { return has(index_sources, layer); }
bool Config::is_engram(int layer) const { return has(engram.layers, layer); }

bool Config::needs_kv_cache(int layer) const {
  if (!is_kv_source(layer)) return false;
  if (owns(layer)) return true;
  if (layer >= layer_end()) return false;
  int cur_kv = -1;
  for (int l = 0; l < layer_end(); ++l) {
    if (is_kv_source(l)) cur_kv = l;
    if (owns(l) && l < static_cast<int>(ratios.size()) && ratios[static_cast<size_t>(l)] > 0 && cur_kv == layer)
      return true;
  }
  return false;
}

bool Config::needs_index_sel(int layer) const {
  if (!is_index_source(layer)) return false;
  if (owns(layer)) return true;
  if (layer >= layer_end()) return false;
  int cur_idx = -1;
  for (int l = 0; l < layer_end(); ++l) {
    if (is_index_source(l)) cur_idx = l;
    if (!owns(l) || l >= static_cast<int>(ratios.size()) || ratios[static_cast<size_t>(l)] <= 0) continue;
    if (cur_idx == layer) return true;
    if (layer == cand_src && cur_idx > cand_src) return true;
  }
  return false;
}

MoeDims Config::moe_dims() const {
  MoeDims d;
  d.hidden = hidden, d.inter = moe_inter, d.experts = experts, d.topk = topk, d.shared_inter = shared_inter();
  d.route_scale = static_cast<float>(route_scale), d.route_floor = static_cast<float>(route_floor), d.act_clamp = static_cast<float>(act_clamp);
  return d;
}

MhcDims Config::mhc_dims() const {
  return {hidden, hc, hc_sinkhorn, static_cast<float>(hc_eps), static_cast<float>(rms_eps), hc_lag_pre};
}

kernels::CsaShape Config::csa_shape() const {
  kernels::CsaShape s;
  s.hidden = hidden, s.heads = heads, s.q_rank = q_rank, s.groups = o_groups, s.o_rank = o_rank;
  s.top_k = idx_topk, s.cand_src = cand_src, s.cand_blocks = cand_blocks, s.cand_block = cand_block;
  s.eps = static_cast<float>(rms_eps);
  s.rope_plain = kernels::csa_rope_plain(static_cast<float>(rope_base));
  s.rope_comp = kernels::csa_rope_yarn(static_cast<float>(comp_rope_base), static_cast<float>(yarn_factor), static_cast<float>(yarn_beta_fast),
                                       static_cast<float>(yarn_beta_slow), yarn_orig_ctx);
  s.layers = kernels::csa_layers(ratios, kv_sources, index_sources);
  return s;
}

Config Config::parse(const ModelConfig &mc) {
  const json::Value &t = mc.text();
  Config c;
  if (mc.model_type() != "deepseek41") invariant("model_type '" + mc.model_type() + "' (want deepseek41)");
  auto I = [&](const char *key) { return as_int(ModelConfig::need_int(t, key), key); };
  auto N = [&](const char *key) { return ModelConfig::need_num(t, key); };
  auto V = [&](const char *key) { return as_ints(ModelConfig::need_ints(t, key), key); };
  c.hidden = I("hidden_size");
  c.vocab = ModelConfig::need_int(t, "vocab_size");
  c.layers = I("num_hidden_layers");
  c.rms_eps = N("rms_norm_eps");
  c.experts = I("n_routed_experts");
  c.topk = I("num_experts_per_tok");
  c.moe_inter = I("moe_intermediate_size");
  c.shared_experts = I("n_shared_experts");
  c.route_scale = N("routed_scaling_factor");
  c.route_floor = N("router_norm_floor");
  const std::string score = ModelConfig::need_str(t, "router_score");
  c.act_clamp = N("swiglu_clamp");
  c.hc = I("hc_mult");
  c.hc_sinkhorn = I("hc_sinkhorn_iters");
  c.hc_eps = N("hc_eps");
  c.hc_lag_pre = ModelConfig::need_bool(t, "hc_lag_pre");
  c.heads = I("num_attention_heads");
  c.head_dim = I("head_dim");
  c.q_rank = I("q_lora_rank");
  c.o_groups = I("o_groups");
  c.o_rank = I("o_lora_rank");
  c.window = I("sliding_window");
  c.rope_dims = I("rope_dims");
  c.rope_base = N("rope_base");
  c.comp_rope_base = N("compress_rope_base");
  c.yarn_factor = N("yarn_factor");
  c.yarn_orig_ctx = I("yarn_original_context");
  c.yarn_beta_fast = N("yarn_beta_fast");
  c.yarn_beta_slow = N("yarn_beta_slow");
  c.ratios = V("compress_ratios");
  c.kv_sources = V("kv_source_layers");
  c.index_sources = V("index_source_layers");
  c.idx_heads = I("index_n_heads");
  c.idx_dim = I("index_head_dim");
  c.idx_topk = I("index_topk");
  c.cand_src = I("cand_source_layer");
  c.cand_blocks = I("cand_top_blocks");
  c.cand_block = I("cand_block_size");
  c.engram.layers = V("engram_layers");
  c.engram.ngram = I("engram_ngram");
  c.engram.heads = I("engram_heads");
  c.engram.dim = I("engram_dim");
  c.engram.pad_id = ModelConfig::need_int(t, "engram_pad_id");
  c.engram.multipliers = ModelConfig::need_ints(t, "engram_multipliers");
  c.engram.head_offsets = ModelConfig::need_ints(t, "engram_head_offsets");
  c.engram.head_sizes = ModelConfig::need_ints(t, "engram_head_sizes");
  c.engram_token_map = ModelConfig::need_str(t, "engram_token_map");
  c.bos = ModelConfig::need_int(t, "bos_token_id");
  c.eos = ModelConfig::need_int(t, "eos_token_id");

  // ---- invariants the engine's kernels, placement and budget rely on ----
  if (c.layers != kLayers) invariant("num_hidden_layers " + std::to_string(c.layers) + " (this build serves the 40 trunk layers)");
  if (c.hidden <= 0 || c.hidden % 256) invariant("hidden_size " + std::to_string(c.hidden) + " is not a multiple of 256 (IQ super-blocks)");
  if (c.vocab <= 0 || c.vocab % 32) invariant("vocab_size " + std::to_string(c.vocab) + " (want a multiple of 32: lm_head rows split over 2 cards in tiles of 16)");
  if (!(c.rms_eps > 0)) invariant("rms_norm_eps must be > 0");
  // A down row is whole super-blocks. A card's half may end inside one (2,304 / 2 = 4.5 super-blocks).
  if (c.moe_inter <= 0 || c.moe_inter % 256) invariant("moe_intermediate_size " + std::to_string(c.moe_inter) + " is not a multiple of 256");
  if (c.experts < 1 || c.experts > kMaxExperts) invariant("n_routed_experts " + std::to_string(c.experts) + " (want 1..1024)");
  if (c.topk < 1 || c.topk > kMaxTopk || c.topk > c.experts) invariant("num_experts_per_tok " + std::to_string(c.topk) + " (want 1..16, <= n_routed_experts)");
  if (c.shared_experts != 1) invariant("n_shared_experts " + std::to_string(c.shared_experts) + " (want 1)");
  if (!(c.route_scale > 0)) invariant("routed_scaling_factor must be > 0");
  if (!(c.route_floor > 0)) invariant("router_norm_floor must be > 0");
  if (score != "sqrt_softplus") invariant("router_score '" + score + "' (want sqrt_softplus)");
  if (!(c.act_clamp > 0)) invariant("swiglu_clamp must be > 0");
  if (c.hc != 4) invariant("hc_mult " + std::to_string(c.hc) + " (want 4: MhcMix holds 4 post and 16 comb values)");
  if (c.hc_sinkhorn < 1) invariant("hc_sinkhorn_iters must be >= 1");
  if (!(c.hc_eps > 0)) invariant("hc_eps must be > 0");
  if (!c.hc_lag_pre) invariant("hc_lag_pre false (this model's block input uses the pre weights of the mix before it)");
  // attention: the CSA kernels' compile-time sizes (csa_ref.hpp)
  if (c.heads < 2 * kernels::kCsaHeadGroup || c.heads % (2 * kernels::kCsaHeadGroup))
    invariant("num_attention_heads " + std::to_string(c.heads) + " (want a multiple of 16: whole groups of 8 heads on each of 2 cards)");
  if (c.head_dim != kernels::kCsaLat) invariant("head_dim " + std::to_string(c.head_dim) + " (want 512)");
  if (c.window != kernels::kCsaWin) invariant("sliding_window " + std::to_string(c.window) + " (want 128)");
  if (c.rope_dims != kernels::kCsaRot) invariant("rope_dims " + std::to_string(c.rope_dims) + " (want 64)");
  if (c.o_groups * kernels::kCsaHeadGroup != c.heads) invariant("o_groups " + std::to_string(c.o_groups) + " (want num_attention_heads / 8)");
  if (c.q_rank <= 0 || c.q_rank % 16) invariant("q_lora_rank " + std::to_string(c.q_rank) + " is not a multiple of 16");
  if (c.o_rank <= 0 || c.o_rank % 16) invariant("o_lora_rank " + std::to_string(c.o_rank) + " is not a multiple of 16");
  if (!(c.rope_base > 0) || !(c.comp_rope_base > 0)) invariant("rope_base and compress_rope_base must be > 0");
  if (!(c.yarn_factor >= 1) || c.yarn_orig_ctx < 1) invariant("yarn_factor must be >= 1 and yarn_original_context >= 1");
  if (static_cast<int>(c.ratios.size()) != c.layers)
    invariant("compress_ratios has " + std::to_string(c.ratios.size()) + " entries (want num_hidden_layers = " + std::to_string(c.layers) + ")");
  for (const auto &[key, v] : {std::pair<const char *, const std::vector<int> *>{"kv_source_layers", &c.kv_sources}, {"index_source_layers", &c.index_sources}})
    for (const int l : *v)
      if (l >= c.layers) invariant(std::string(key) + ": layer " + std::to_string(l) + " is outside the trunk");
  if (c.idx_heads != kernels::kCsaIdxHeads) invariant("index_n_heads " + std::to_string(c.idx_heads) + " (want 32)");
  if (c.idx_dim != kernels::kCsaIdxDim) invariant("index_head_dim " + std::to_string(c.idx_dim) + " (want 128)");
  if (c.idx_topk < 1) invariant("index_topk must be >= 1");
  if (!c.is_index_source(c.cand_src)) invariant("cand_source_layer " + std::to_string(c.cand_src) + " is not an index source layer");
  if (c.cand_blocks < 1 || c.cand_block < 1) invariant("cand_top_blocks and cand_block_size must be >= 1");
  try {
    (void)kernels::csa_layers(c.ratios, c.kv_sources, c.index_sources);
  } catch (const std::exception &e) {
    invariant(std::string("compress_ratios / kv_source_layers / index_source_layers: ") + e.what());
  }
  // the n-gram table
  EngramDims &E = c.engram;
  if (E.layers.empty()) invariant("engram_layers is empty");
  for (const int l : E.layers)
    if (l < 1 || l >= c.layers) invariant("engram_layers: layer " + std::to_string(l) + " (want 1..num_hidden_layers - 1: the add needs the streams of a layer before)");
  if (E.ngram < 2) invariant("engram_ngram must be >= 2");
  if (E.heads < 1) invariant("engram_heads must be >= 1");
  if (E.dim <= 0 || E.dim % 32) invariant("engram_dim " + std::to_string(E.dim) + " is not a multiple of 32 (Engram quant blocks)");
  if (static_cast<int>(E.multipliers.size()) != 2 * E.ngram)
    invariant("engram_multipliers has " + std::to_string(E.multipliers.size()) + " entries (want 2 x engram_ngram)");
  const size_t heads_all = E.layers.size() * static_cast<size_t>(E.ngram - 1) * static_cast<size_t>(E.heads);
  if (E.head_offsets.size() != heads_all || E.head_sizes.size() != heads_all)
    invariant("engram_head_offsets / engram_head_sizes: " + std::to_string(E.head_offsets.size()) + " / " + std::to_string(E.head_sizes.size()) +
              " entries (want engram_layers x (engram_ngram - 1) x engram_heads = " + std::to_string(heads_all) + ")");
  for (size_t h = 0; h < heads_all; ++h) {
    if (E.head_sizes[h] < 1) invariant("engram_head_sizes[" + std::to_string(h) + "] must be >= 1");
    if (E.head_offsets[h] != (h ? E.head_offsets[h - 1] + E.head_sizes[h - 1] : 0))
      invariant("engram_head_offsets[" + std::to_string(h) + "] " + std::to_string(E.head_offsets[h]) + " (the heads' rows must follow each other from row 0)");
  }
  if (E.pad_id < 0 || E.pad_id >= c.vocab) invariant("engram_pad_id " + std::to_string(E.pad_id) + " is outside the vocabulary");
  if (c.engram_token_map.empty()) invariant("engram_token_map is empty");
  const std::pair<const char *, int64_t> ids[] = {{"bos_token_id", c.bos}, {"eos_token_id", c.eos}};
  for (const auto &[key, id] : ids)
    if (id < 0 || id >= c.vocab) invariant(std::string(key) + " " + std::to_string(id) + " is outside the vocabulary");
  return c;
}

// ---------------------------------------------------------------- XIQ.json
namespace {

[[noreturn]] void xiq_fail(const std::string &what) { throw std::runtime_error(std::string(kXiqManifest) + ": " + what); }

json::Value read_xiq(const std::string &dir) {
  namespace fs = std::filesystem;
  const fs::path p = fs::path(dir) / kXiqManifest;
  if (!fs::exists(p)) xiq_fail("missing (the routed experts' manifest, made by blueshift-bake gguf-pack-ds41)");
  json::Value root;
  std::string err;
  if (!json::parse(model::read_text_file(p.string()), root, &err) || !root.is_object()) xiq_fail("not a JSON object (" + err + ")");
  return root;
}

int64_t xiq_int(const json::Value &o, const std::string &key, const std::string &where) {
  const json::Value *x = o.get(key);
  if (!x || !x->is_number() || !x->is_int()) xiq_fail(where + "key '" + key + "' missing or not an integer");
  return static_cast<int64_t>(x->num);
}

// The expert types this build decodes. q6_k is down-only; all IQ/Q3_K/Q4_K/MXFP4 types work for gate, up, and down.
kernels::IqType xiq_type(const std::string &s, const std::string &where, bool down) {
  using kernels::IqType;
  if (s == "iq1_m") return IqType::iq1_m;
  if (s == "iq1_s") return IqType::iq1_s;
  if (s == "iq2_xxs") return IqType::iq2_xxs;
  if (s == "iq2_xs") return IqType::iq2_xs;
  if (s == "iq2_s") return IqType::iq2_s;
  if (s == "iq3_xxs") return IqType::iq3_xxs;
  if (s == "iq3_s") return IqType::iq3_s;
  if (s == "iq4_xs") return IqType::iq4_xs;
  if (s == "q3_k") return IqType::q3_k;
  if (s == "q4_k") return IqType::q4_k;
  if (s == "mxfp4") return IqType::mxfp4;
  if (s == "q6_k" && down) return IqType::q6_k;
  xiq_fail(where + "type '" + s + "' (this build decodes iq1_m, iq1_s, iq2_xxs, iq2_xs, iq2_s, iq3_xxs, iq3_s, iq4_xs, q3_k, q4_k, mxfp4" +
           (down ? ", and q6_k for down)" : " for gate and up)"));
}

}  // namespace

std::vector<LayerTypes> read_layer_types(const std::string &dir, int layers) {
  const json::Value root = read_xiq(dir);
  const json::Value *arr = root.get("layers");
  if (!arr || !arr->is_array()) xiq_fail("key 'layers' missing or not an array");
  std::vector<LayerTypes> out(static_cast<size_t>(layers));
  std::vector<bool> seen(static_cast<size_t>(layers), false);
  for (const json::Value &e : arr->arr) {
    const int l = static_cast<int>(xiq_int(e, "layer", "layers[]: "));
    const std::string where = "layer " + std::to_string(l) + ": ";
    if (l < 0 || l >= layers) xiq_fail(where + "outside the trunk");
    if (seen[static_cast<size_t>(l)]) xiq_fail(where + "listed twice");
    seen[static_cast<size_t>(l)] = true;
    const json::Value *gu = e.get("gu"), *dn = e.get("dn");
    if (!gu || !gu->is_string() || !dn || !dn->is_string()) xiq_fail(where + "key 'gu' or 'dn' missing or not a string");
    (void)xiq_type(gu->str, where, false);
    (void)xiq_type(dn->str, where, true);
    out[static_cast<size_t>(l)] = {gu->str, dn->str};
  }
  for (int l = 0; l < layers; ++l)
    if (!seen[static_cast<size_t>(l)]) xiq_fail("layer " + std::to_string(l) + " is not listed");
  return out;
}

void card_dense_bytes_by_layer(const Config &c, int cards, int dense_bytes, bool drafter,
                               std::vector<uint64_t> &layer_dense, uint64_t &lm_head, uint64_t &dspark_embed) {
  if (cards < 1 || (dense_bytes != 1 && dense_bytes != 2))
    throw std::invalid_argument("deepseek41 card_dense_bytes_by_layer: invalid cards or dense_bytes");
  constexpr uint64_t kAlign = 4096;
  auto up4k = [](uint64_t v) { return (v + kAlign - 1) / kAlign * kAlign; };
  auto pad16 = [](int64_t r) { return static_cast<uint64_t>((r + 15) / 16 * 16); };
  const bool mat_i8 = dense_bytes == 1;
  auto mat = [&](int64_t rows, int64_t cols, int split_mode, bool force_i8) -> uint64_t {
    const int64_t r = split_mode == 1 ? rows / cards : rows;
    const int64_t k = split_mode == 2 ? cols / cards : cols;
    const uint64_t rp = pad16(r), ku = static_cast<uint64_t>(k);
    if (force_i8 || mat_i8) return up4k(rp * ku) + up4k(rp * 4);
    return up4k(rp * ku * 2);
  };
  auto bf16 = [&](int64_t rows, int64_t cols) -> uint64_t { return up4k(pad16(rows) * static_cast<uint64_t>(cols) * 2); };
  auto raw = [&](int64_t elems, uint64_t esize) -> uint64_t { return up4k(static_cast<uint64_t>(elems) * esize); };

  const int64_t H = c.hidden, D = c.head_dim, R = c.q_rank, IH = c.idx_heads, ID = c.idx_dim, S = c.shared_inter();
  layer_dense.assign(static_cast<size_t>(c.layers), 0);
  for (int l = 0; l < c.layers; ++l) {
    uint64_t b = 0;
    b += raw(H, 4) * 2;  // attn_norm, ffn_norm
    b += 2 * (raw(static_cast<int64_t>(c.hc_mixes()) * c.hc_width(), 2) + raw(c.hc_mixes(), 4) + raw(3, 4));  // hc_attn, hc_ffn
    b += mat(R + D, H, 0, false);                                   // attn_q_a | attn_kv (replicate)
    b += raw(R, 4) + raw(D, 4) + raw(c.heads, 4);                   // q_a_norm, kv_a_norm, sinks
    b += mat(c.q_width(), R, 1, false);                             // attn_q_b (rows)
    b += mat(c.o_width(), kernels::kCsaHeadGroup * D, 1, true);     // attn_output_a (rows, i8)
    b += mat(H, c.o_width(), 2, false);                             // attn_output_b (cols)
    const bool kvs = c.is_kv_source(l), ixs = c.is_index_source(l);
    if (kvs) {
      const int64_t x_rows = (c.ratios[static_cast<size_t>(l)] > 1 ? 2 * D : D) + (ixs ? IH : 0);
      b += bf16(x_rows, H) + raw(D, 4) + raw(ID * D, 2) + raw(ID, 4);
    } else if (ixs) {
      b += bf16(IH, H);
    }
    if (ixs) b += bf16(IH * ID, R);
    b += bf16(c.experts, H) + raw(c.experts, 4);                    // router + exp_probs_b
    b += mat(2 * S, H, 1, true);                                    // shared gate | up (rows, i8)
    b += mat(H, S, 2, true);                                        // shared down (cols, i8)
    if (c.is_engram(l)) {
      b += mat(static_cast<int64_t>(c.hc + 1) * H, c.engram.width(), 0, false);
      b += raw(static_cast<int64_t>(c.hc) * H, 4);
    }
    layer_dense[static_cast<size_t>(l)] = b;
  }
  lm_head = mat(c.vocab, H, 1, false) + raw(H, 4);
  // PP2 Stage 1 DSpark reads token_embd.weight from Socket-1 pinned host RAM (0 VRAM per card).
  (void)drafter;
  dspark_embed = 0;
}

void gather_stage1_embed_rows(const uint16_t *table, int64_t vocab, int hidden,
                              const int32_t *ids, int rows, uint16_t *dst) {
  if (!table || !ids || !dst || vocab < 1 || hidden < 1 || rows < 1)
    throw std::invalid_argument("deepseek41: invalid Stage 1 host embedding gather arguments");
  const size_t row_elems = static_cast<size_t>(hidden);
  const size_t row_bytes = row_elems * sizeof(uint16_t);
  for (int r = 0; r < rows; ++r) {
    const int32_t tok = ids[r];
    if (tok < 0 || static_cast<int64_t>(tok) >= vocab)
      throw std::out_of_range("deepseek41: Stage 1 host embedding token id out of range");
    uint16_t *out = dst + static_cast<size_t>(r) * row_elems;
    if (r > 0 && tok == ids[r - 1]) {
      std::memcpy(out, dst + static_cast<size_t>(r - 1) * row_elems, row_bytes);
    } else {
      std::memcpy(out, table + static_cast<size_t>(tok) * row_elems, row_bytes);
    }
  }
}

std::vector<uint64_t> card_expert_bytes_by_layer(const Config &c, const std::vector<LayerTypes> &types,
                                                 int cards, bool compact_dn, bool mxfp4_palette) {
  if (static_cast<int>(types.size()) != c.layers)
    throw std::invalid_argument("deepseek41 card_expert_bytes_by_layer: layer type count mismatch");
  if (!kernels::iq_tp_split_ok(c.moe_inter, cards))
    throw std::invalid_argument("deepseek41 card_expert_bytes_by_layer: inner size does not split over " + std::to_string(cards) + " cards");
  std::vector<uint64_t> out(static_cast<size_t>(c.layers), 0);
  for (int l = 0; l < c.layers; ++l) {
    const std::string where = "layer " + std::to_string(l) + ": ";
    const kernels::IqType gu = xiq_type(types[static_cast<size_t>(l)].gu, where, false);
    const kernels::IqType dn = xiq_type(types[static_cast<size_t>(l)].dn, where, true);
    kernels::IqBlobLayout lay = kernels::iq_tp_layout(c.hidden, c.moe_inter, cards, gu, dn, compact_dn);
    if (!kernels::iq_tp_down_runs(lay))
      xiq_fail(where + "down type '" + types[static_cast<size_t>(l)].dn + "' has no kernel on " + std::to_string(cards) + " cards");
    if (mxfp4_palette && c.hidden == 5120 && c.moe_inter == 2304 && (cards == 4 || cards == 8) &&
        (gu == kernels::IqType::mxfp4 || dn == kernels::IqType::mxfp4)) {
      const size_t p_gu = gu == kernels::IqType::mxfp4 ? kernels::mxgpu::packed_bytes(lay.inter_c(), c.hidden / 32) : 0;
      const size_t p_dn = dn == kernels::IqType::mxfp4 ? kernels::mxgpu::packed_bytes(c.hidden, lay.dn_nb()) : 0;
      kernels::mxgpu::configure(lay, p_gu, p_dn);
    }
    out[static_cast<size_t>(l)] = static_cast<uint64_t>(lay.stride) * static_cast<uint64_t>(c.experts);
  }
  return out;
}

namespace {

bool eat(std::string_view &s, std::string_view p) {
  if (s.substr(0, p.size()) != p) return false;
  s.remove_prefix(p.size());
  return true;
}

int eat_int(std::string_view &s) {
  int v = 0;
  size_t i = 0;
  while (i < s.size() && i < 6 && s[i] >= '0' && s[i] <= '9') v = v * 10 + (s[i++] - '0');
  if (i == 0) return -1;
  s.remove_prefix(i);
  return v;
}

std::string fmt_shape(const std::vector<int64_t> &v) {
  std::string s = "[";
  for (size_t i = 0; i < v.size(); ++i) s += (i ? ", " : "") + std::to_string(v[i]);
  return s + "]";
}

// One expected non-expert tensor of a block: its name after "blk.L.", class, dtype and shape in the safetensors.
struct Want {
  std::string rest;
  Component comp;
  DType dtype;
  std::vector<int64_t> shape;
};

// The routed experts: in the GGUF shards (native/XIQ.json), never in the safetensors.
bool is_expert_rest(std::string_view rest) {
  return rest == "ffn_gate_exps.weight" || rest == "ffn_up_exps.weight" || rest == "ffn_down_exps.weight";
}

// The image-token router bias: in the GGUF, not loaded by a text engine.
constexpr std::string_view kVlBias = "exp_probs_b_vl.bias";
// The n-gram table: in the GGUF Engram file, read by EngramTable through XIQ.json.
constexpr std::string_view kEngramTable = "per_layer_token_embd.weight";

class Deepseek41 final : public model::Arch {
 public:
  explicit Deepseek41(Config c) : c_(std::move(c)) {}

  std::string_view id() const override { return "deepseek41"; }

  std::string describe() const override {
    std::ostringstream o;
    o << "deepseek41 (DeepSeek-V4.1-Flash): " << c_.layers << " layers, all MoE, hidden " << c_.hidden << ", vocab " << c_.vocab << "\n"
      << "  CSA attention: " << c_.heads << " heads x " << c_.head_dim << " on 1 latent row, q rank " << c_.q_rank << ", output " << c_.o_groups
      << " groups x " << c_.o_rank << ", window " << c_.window << "; compressed rows from " << c_.kv_sources.size() << " kv sources, top "
      << c_.idx_topk << " by " << c_.index_sources.size() << " index sources (" << c_.idx_heads << " heads x " << c_.idx_dim << "), candidates from layer "
      << c_.cand_src << "; rope " << c_.rope_dims << " dims, base " << c_.rope_base << " / " << c_.comp_rope_base << " YaRN x" << c_.yarn_factor << "\n"
      << "  FFN: MoE " << c_.experts << " experts top-" << c_.topk << ", inner " << c_.moe_inter << ", " << c_.shared_experts << " shared (inner "
      << c_.shared_inter() << ", no gate); sqrt(softplus) router + bias, weight x " << c_.route_scale << " (floor " << c_.route_floor
      << "); SwiGLU clamp " << c_.act_clamp << "; experts GGUF IQ in place (" << kXiqManifest << ")\n"
      << "  mHC: " << c_.hc << " streams, Sinkhorn " << c_.hc_sinkhorn << " iterations, eps " << c_.hc_eps << ", lagged collapse; rms eps "
      << c_.rms_eps << "\n"
      << "  n-gram table: layers";
    for (const int l : c_.engram.layers) o << " " << l;
    o << ", orders 2-" << c_.engram.ngram << " x " << c_.engram.heads << " heads = " << c_.engram.rows_per_token() << " rows of " << c_.engram.dim
      << " per token";
    return o.str();
  }

  // Every expected non-expert tensor of block `l`, in a fixed order (validate, classify and the test use it).
  std::vector<Want> block_tensors(int l) const {
    const auto A = Component::attention;
    const DType bf = DType::bf16, f32 = DType::f32;
    const int64_t H = c_.hidden, D = c_.head_dim, R = c_.q_rank, IH = c_.idx_heads, ID = c_.idx_dim;
    std::vector<Want> w = {
        {"attn_norm.weight", Component::norm, f32, {H}},
        {"ffn_norm.weight", Component::norm, f32, {H}},
    };
    for (const char *hc : {"hc_attn_", "hc_ffn_"}) {
      const std::string p = hc;
      w.push_back({p + "fn.weight", Component::hyper_connection, bf, {c_.hc_mixes(), c_.hc_width()}});
      w.push_back({p + "base.weight", Component::hyper_connection, f32, {c_.hc_mixes()}});
      w.push_back({p + "scale.weight", Component::hyper_connection, f32, {3}});
    }
    for (const Want &x : std::initializer_list<Want>{
             {"attn_q_a.weight", A, bf, {R, H}},
             {"attn_q_a_norm.weight", A, f32, {R}},
             {"attn_q_b.weight", A, bf, {c_.q_width(), R}},
             {"attn_kv.weight", A, bf, {D, H}},
             {"attn_kv_a_norm.weight", A, f32, {D}},
             {"attn_sinks.weight", A, f32, {c_.heads}},
             {"attn_output_a.weight", A, bf, {c_.o_width(), kernels::kCsaHeadGroup * D}},
             {"attn_output_b.weight", A, bf, {H, c_.o_width()}},
         })
      w.push_back(x);
    if (c_.is_kv_source(l)) {
      w.push_back({"attn_compressor_kv.weight", A, bf, {D, H}});
      if (c_.ratios[static_cast<size_t>(l)] > 1) w.push_back({"attn_compressor_gate.weight", A, bf, {D, H}});
      w.push_back({"attn_compressor_norm.weight", A, f32, {D}});
      w.push_back({"indexer.attn_k.weight", A, bf, {ID, D}});
      w.push_back({"indexer.k_norm.weight", A, f32, {ID}});
    }
    if (c_.is_index_source(l)) {
      w.push_back({"indexer.attn_q_b.weight", A, bf, {IH * ID, R}});
      w.push_back({"indexer.proj.weight", A, bf, {IH, H}});
    }
    if (c_.is_engram(l)) {
      w.push_back({"engram_kv.weight", Component::ple, bf, {(c_.hc + 1) * H, c_.engram.width()}});
      w.push_back({"engram_gate.weight", Component::ple, f32, {c_.hc, H}});
    }
    const int64_t S = c_.shared_inter();
    w.push_back({"ffn_gate_inp.weight", Component::router, bf, {c_.experts, H}});
    w.push_back({"exp_probs_b.bias", Component::router, f32, {c_.experts}});
    w.push_back({"ffn_gate_shexp.weight", Component::shared_expert, bf, {S, H}});
    w.push_back({"ffn_up_shexp.weight", Component::shared_expert, bf, {S, H}});
    w.push_back({"ffn_down_shexp.weight", Component::shared_expert, bf, {H, S}});
    return w;
  }

  std::vector<Want> global_tensors() const {
    return {{"token_embd.weight", Component::embedding, DType::bf16, {c_.vocab, c_.hidden}},
            {"output.weight", Component::lm_head, DType::bf16, {c_.vocab, c_.hidden}},
            {"output_norm.weight", Component::norm, DType::f32, {c_.hidden}}};
  }

  model::TensorRole classify(std::string_view name) const override {
    for (const Want &g : global_tensors())
      if (name == g.rest) return {g.comp, -1, -1};
    if (name == kEngramTable) return {Component::ple_table, -1, -1};
    std::string_view s = name;
    if (!eat(s, "blk.")) return {};
    const int l = eat_int(s);
    if (l < 0 || !eat(s, ".") || l >= c_.layers) return {};
    if (is_expert_rest(s)) return {Component::routed_experts, l, -1};  // stacked [experts][..]
    if (s == kVlBias) return {Component::router, l, -1};
    for (const Want &w : block_tensors(l))
      if (s == w.rest) return {w.comp, l, -1};
    return {Component::other, l, -1};
  }

  std::vector<std::string> validate(const model::Checkpoint &ck, std::vector<std::string> *warnings) const override {
    std::vector<std::string> bad;
    auto want = [&](const std::string &name, const Want &w) {
      const model::TensorInfo *t = ck.find(name);
      if (!t) {
        bad.push_back("missing " + name);
        return;
      }
      if (t->dtype != w.dtype || t->shape != w.shape)
        bad.push_back(name + ": " + t->dtype_str + " " + fmt_shape(t->shape) + ", want " + std::string(model::dtype_name(w.dtype)) + " " + fmt_shape(w.shape));
    };
    for (const Want &g : global_tensors()) want(g.rest, g);
    for (int l = 0; l < c_.layers; ++l)
      for (const Want &w : block_tensors(l)) want(block_name(l, w.rest), w);

    namespace fs = std::filesystem;
    // The token map of the n-gram table: int32 x vocab.
    {
      const fs::path tm = fs::path(ck.dir()) / c_.engram_token_map;
      const uint64_t want_bytes = static_cast<uint64_t>(c_.vocab) * 4;
      if (!fs::exists(tm)) bad.push_back("missing " + c_.engram_token_map + " (the n-gram table's token map, int32 x vocab)");
      else if (fs::file_size(tm) != want_bytes)
        bad.push_back(c_.engram_token_map + ": " + std::to_string(fs::file_size(tm)) + " B, want " + std::to_string(want_bytes) + " (int32 x vocab)");
    }
    // The manifest: the MoE shape, every layer's expert types, and the n-gram table.
    try {
      const json::Value root = read_xiq(ck.dir());
      const std::pair<const char *, int64_t> keys[] = {{"hidden", c_.hidden}, {"inter", c_.moe_inter}, {"experts", c_.experts}, {"topk", c_.topk}};
      for (const auto &[key, v] : keys) {
        const json::Value *x = root.get(key);
        if (!x || !x->is_number() || !x->is_int()) bad.push_back(std::string(kXiqManifest) + ": key '" + key + "' missing or not an integer");
        else if (static_cast<int64_t>(x->num) != v)
          bad.push_back(std::string(kXiqManifest) + ": " + key + " " + x->str + ", config.json says " + std::to_string(v));
      }
      (void)read_layer_types(ck.dir(), c_.layers);
      const json::Value *e = root.get("engram");
      if (!e || !e->is_object()) {
        bad.push_back(std::string(kXiqManifest) + ": key 'engram' missing or not an object (the n-gram table)");
      } else {
        const json::Value *file = e->get("file"), *rows = e->get("rows");
        if (!file || !file->is_string()) bad.push_back(std::string(kXiqManifest) + ": engram.file missing or not a string");
        (void)xiq_int(*e, "offset", "engram: ");
        const int64_t rb = xiq_int(*e, "row_bytes", "engram: ");
        const int64_t rb_iq4nl = static_cast<int64_t>(c_.engram.dim) / 32 * 18;
        const int64_t rb_q6k = c_.engram.dim % 256 == 0 ? static_cast<int64_t>(c_.engram.dim) / 256 * 210 : -1;
        const int64_t rb_mxfp8 = static_cast<int64_t>(c_.engram.dim) / 32 * 33;
        const int64_t rb_q8_0 = static_cast<int64_t>(c_.engram.dim) / 32 * 34;
        const bool rb_ok = rb == rb_iq4nl || (rb_q6k > 0 && rb == rb_q6k) || rb == rb_mxfp8 || rb == rb_q8_0;
        if (!rb_ok) {
          bad.push_back(std::string(kXiqManifest) + ": engram.row_bytes " + std::to_string(rb) + ", want " +
                        std::to_string(rb_iq4nl) + " (IQ4_NL), " + std::to_string(rb_q6k) + " (Q6_K), " +
                        std::to_string(rb_mxfp8) + " (MXFP8), or " + std::to_string(rb_q8_0) + " (Q8_0)");
        } else if (const json::Value *et = e->get("type"); et != nullptr) {
          if (!et->is_string()) {
            bad.push_back(std::string(kXiqManifest) + ": engram.type is not a string");
          } else {
            std::string lo = et->str;
            for (char &ch : lo) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
            const int64_t want_rb = lo == "iq4_nl" ? rb_iq4nl : lo == "q6_k" ? rb_q6k : lo == "mxfp8" ? rb_mxfp8 : lo == "q8_0" ? rb_q8_0 : -1;
            if (want_rb <= 0)
              bad.push_back(std::string(kXiqManifest) + ": engram.type '" + et->str + "' (want iq4_nl, q6_k, q8_0, or mxfp8)");
            else if (rb != want_rb)
              bad.push_back(std::string(kXiqManifest) + ": engram.row_bytes " + std::to_string(rb) + " does not match engram.type '" + et->str + "' (" + std::to_string(want_rb) + ")");
          }
        }
        bool rows_ok = rows && rows->is_array() && rows->arr.size() == c_.engram.layers.size();
        for (size_t i = 0; rows_ok && i < rows->arr.size(); ++i)
          rows_ok = rows->arr[i].is_number() && rows->arr[i].is_int() && static_cast<int64_t>(rows->arr[i].num) == c_.engram.rows_of_layer(static_cast<int>(i));
        if (!rows_ok) bad.push_back(std::string(kXiqManifest) + ": engram.rows differ from the rows of engram_head_sizes in config.json");
      }
    } catch (const std::exception &e) {
      bad.push_back(e.what());
    }

    size_t other = 0, experts = 0, vl = 0;
    std::map<std::string, int> other_names;
    for (const auto &t : ck.tensors()) {
      const auto role = classify(t.name);
      if (role.comp == Component::routed_experts) ++experts;
      if (role.comp == Component::ple_table) bad.push_back(t.name + " in the safetensors (the n-gram table stays in the GGUF)");
      if (t.name.size() > kVlBias.size() && t.name.compare(t.name.size() - kVlBias.size(), kVlBias.size(), kVlBias) == 0) ++vl;
      if (role.comp == Component::other) {
        ++other;
        if (other_names.size() < 8) other_names[t.name] = 1;
      }
    }
    if (warnings) {
      if (experts) warnings->push_back(std::to_string(experts) + " routed-expert tensors in the safetensors: not read (the experts come from " + kXiqManifest + ")");
      if (vl) warnings->push_back(std::to_string(vl) + " image-token router biases (exp_probs_b_vl): not loaded");
    }
    for (const auto &kv : other_names) bad.push_back("unclassified tensor " + kv.first);
    if (other > other_names.size()) bad.push_back("... " + std::to_string(other - other_names.size()) + " more unclassified");
    return bad;
  }

  model::Budget budget(const model::Checkpoint &ck, const model::DeployParams &p) const override;

  // Placement of every non-expert tensor (TP over the cards by head):
  //   CSA: q_a with kv appended (both read x), replicated int8; q_b rows split (card c: heads 32c ..), every head's sink
  //        raw on both cards; output_a rows split (card c: groups 4c ..); output_b columns split; one pair sum after it.
  //        The compressor and the indexer replicated bf16 (both cards make the same selection): compressor kv | gate |
  //        indexer proj as one matrix (they all read x), indexer attn_k raw; norms raw.
  //   MoE: the router has exactly `experts` rows (the shared expert has weight 1) and exp_probs_b rides beside it raw.
  //        The shared expert as GLM: gate | up one int8 matrix and down, both replicated; the MoE kernel takes each
  //        card's fixed 1/cards of its columns.
  //   n-gram add: engram_kv int8 replicated, engram_gate raw.
  //   mHC: hc_*_fn raw (bf16 row-major: mhc.hpp reads it so) replicated, base / scale raw; norms raw replicated.
  std::vector<model::DenseSpec> dense_plan(const model::Checkpoint &ck, const model::DeployParams &p) const override {
    return deepseek41::dense_plan(c_, ck, p);
  }

  Config c_;
};

}  // namespace

std::vector<model::DenseSpec> dense_plan(const Config &c_, const model::Checkpoint &ck, const model::DeployParams &p) {
  using S = model::DenseSpec;
  std::vector<S> out;
  const S::Store mat = p.dense_bytes == 1 ? S::Store::i8 : S::Store::bf16;
  // csa_proj_out (Woa) and moe_decode (the shared expert) take int8 only: these stay int8 at dense_bytes 2
  const S::Store i8 = S::Store::i8;
  auto need = [&](const std::string &name) {
    if (!ck.find(name)) throw std::runtime_error("deepseek41 dense plan: missing " + name);
    return name;
  };
  auto add = [&](std::string name, S::Split split, S::Store store, Component comp, int layer) {
    S sp;
    sp.name = need(name);
    sp.split = split;
    sp.store = store;
    sp.comp = comp;
    sp.layer = layer;
    out.push_back(std::move(sp));
  };
  auto append = [&](std::initializer_list<std::string> names) {
    for (const auto &n : names) out.back().append.push_back(need(n));
  };
  const auto R = S::Split::replicate, ROWS = S::Split::rows, COLS = S::Split::cols;
  const auto RAW = S::Store::raw, BF = S::Store::bf16;
  const auto A = Component::attention;
  if (c_.owns(0) || p.drafter) add("token_embd.weight", S::Split::host, RAW, Component::embedding, -1);
  if (c_.owns(c_.layers - 1)) {
    add("output.weight", ROWS, mat, Component::lm_head, -1);
    add("output_norm.weight", R, RAW, Component::norm, -1);
  }
  for (int l = c_.first_layer; l < c_.layer_end(); ++l) {
    if (!c_.owns(l)) continue;
    auto B = [&](const char *rest) { return block_name(l, rest); };
    add(B("attn_norm.weight"), R, RAW, Component::norm, l);
    add(B("ffn_norm.weight"), R, RAW, Component::norm, l);
    for (const char *hc : {"hc_attn_", "hc_ffn_"}) {
      const std::string h = hc;
      add(block_name(l, h + "fn.weight"), R, RAW, Component::hyper_connection, l);
      add(block_name(l, h + "base.weight"), R, RAW, Component::hyper_connection, l);
      add(block_name(l, h + "scale.weight"), R, RAW, Component::hyper_connection, l);
    }
    add(B("attn_q_a.weight"), R, mat, A, l);
    append({B("attn_kv.weight")});
    add(B("attn_q_a_norm.weight"), R, RAW, A, l);
    add(B("attn_kv_a_norm.weight"), R, RAW, A, l);
    add(B("attn_q_b.weight"), ROWS, mat, A, l);
    add(B("attn_sinks.weight"), R, RAW, A, l);  // every head's sink on both cards (csa.hpp: the card reads its own)
    add(B("attn_output_a.weight"), ROWS, i8, A, l);
    add(B("attn_output_b.weight"), COLS, mat, A, l);
    // csa_index.hpp CsaIndexWeights::x = [c_kv 512 | c_gate 512 (ratio 2) | proj 32 (index source)] x hidden, one bf16
    // matrix on both cards; indexer.attn_k raw bf16 [128][512]
    const bool kvs = c_.is_kv_source(l), ixs = c_.is_index_source(l);
    if (kvs) {
      add(B("attn_compressor_kv.weight"), R, BF, A, l);
      if (c_.ratios[static_cast<size_t>(l)] > 1) append({B("attn_compressor_gate.weight")});
      if (ixs) append({B("indexer.proj.weight")});
    } else if (ixs) {
      add(B("indexer.proj.weight"), R, BF, A, l);
    }
    if (kvs) {
      add(B("attn_compressor_norm.weight"), R, RAW, A, l);
      add(B("indexer.attn_k.weight"), R, RAW, A, l);
      add(B("indexer.k_norm.weight"), R, RAW, A, l);
    }
    if (ixs) add(B("indexer.attn_q_b.weight"), R, BF, A, l);
    add(B("ffn_gate_inp.weight"), R, BF, Component::router, l);
    add(B("exp_probs_b.bias"), R, RAW, Component::router, l);
    add(B("ffn_gate_shexp.weight"), ROWS, i8, Component::shared_expert, l);
    append({B("ffn_up_shexp.weight")});
    add(B("ffn_down_shexp.weight"), COLS, i8, Component::shared_expert, l);
    out.back().row_scale_all = true;
  }
  for (const int l : c_.engram.layers) {
    if (!c_.owns_engram(l)) continue;
    add(block_name(l, "engram_kv.weight"), R, mat, Component::ple, l);
    add(block_name(l, "engram_gate.weight"), R, RAW, Component::ple, l);
  }
  return out;
}

namespace {

// ---------------------------------------------------------------- budget
// Per-card bytes: TP over the cards for the attention heads and the vocab; the compressor, indexer,
// router, mHC, n-gram add and the shared expert on every card; every routed expert as one card blob per card (an expert
// is hot on both cards or cold on both), with the types of each layer from XIQ.json.
model::Budget Deepseek41::budget(const model::Checkpoint &ck, const model::DeployParams &p) const {
  const int C = p.cards;
  // iq_tp_layout: a card's part of the inner size is whole super-blocks, or a part of one more (2 cards 4.5, 4 cards 2.25)
  if (C < 1 || c_.heads % (kernels::kCsaHeadGroup * C) || c_.vocab % (16 * C) || !kernels::iq_tp_split_ok(c_.moe_inter, C))
    throw std::runtime_error("deepseek41 budget: the head groups / vocab / inner size do not split over " + std::to_string(C) + " cards");
  if (p.dense_bytes != 1 && p.dense_bytes != 2) throw std::runtime_error("dense_bytes must be 1 or 2");
  if (p.kv_bytes != 2 || p.kv_v4) throw std::runtime_error("deepseek41 budget: the attention cache is bf16 (kv_bytes 2) in this build");
  if (p.kv_shard == model::DeployParams::KvShard::tokens) throw std::runtime_error("deepseek41 budget: every card holds every token's rows (no token split)");
  if (p.drafter) throw std::runtime_error("deepseek41 budget: this model has no MTP block");
  const std::vector<LayerTypes> types = read_layer_types(ck.dir(), c_.layers);

  const double Cd = C, db = p.dense_bytes;
  // int8 adds one fp32 scale per output row
  auto dense = [&](double rows, double cols, double split) { return rows * cols * db / split + (db == 1 ? rows / split * 4 : 0); };
  auto dense8 = [&](double rows, double cols, double split) { return rows * cols / split + rows / split * 4; };  // int8 always
  auto bf16 = [&](double rows, double cols) { return rows * cols * 2; };
  auto f32 = [&](double n, double split) { return n * 4 / split; };

  model::Budget b;
  auto row = [&](std::string name, double resident, double step, std::string note) { b.rows.push_back({std::move(name), resident, step, std::move(note)}); };
  const double H = c_.hidden, L = c_.layers, D = c_.head_dim;

  if (p.embed_on_host) row("embedding", 0, 0, "host table (bf16 rows), a step gathers its row over PCIe");
  else row("embedding", bf16(static_cast<double>(c_.vocab), H), 0, "replicated bf16 table");
  {
    const double lm = dense(static_cast<double>(c_.vocab), H, Cd);
    row("lm_head", lm, lm, "vocab rows split");
  }
  {
    const double per = dense(c_.q_rank + D, H, 1) + dense(c_.q_width(), c_.q_rank, Cd) + dense8(c_.o_width(), kernels::kCsaHeadGroup * D, Cd) +
                       dense(H, c_.o_width(), Cd) + f32(c_.q_rank + D, 1) + f32(c_.heads, 1);
    row("attention (CSA) x" + std::to_string(c_.layers), per * L, per * L, "q heads and output groups split; q_a | kv replicated");
  }
  {
    double res = 0;
    for (int l = 0; l < c_.layers; ++l) {
      if (c_.is_kv_source(l))
        res += bf16(c_.ratios[static_cast<size_t>(l)] > 1 ? 2 * D : D, H) + bf16(c_.idx_dim, D) + f32(D + c_.idx_dim, 1);
      if (c_.is_index_source(l)) res += bf16(static_cast<double>(c_.idx_heads) * c_.idx_dim, c_.q_rank) + bf16(c_.idx_heads, H);
    }
    row("compressor + indexer (" + std::to_string(c_.kv_sources.size()) + " + " + std::to_string(c_.index_sources.size()) + " layers)", res, res,
        "replicated bf16: both cards make the same selection");
  }
  {
    const double per = bf16(c_.experts, H) + f32(c_.experts, 1);
    row("router x" + std::to_string(c_.layers), per * L, per * L, "replicated, bf16 (routing must match on every card) + exp_probs_b");
  }
  {
    const double S = c_.shared_inter(), per = dense8(2 * S, H, Cd) + H * S / Cd + H * 4;
    row("shared expert x" + std::to_string(c_.layers), per * L, per * L, "inner columns split (each card holds and computes a fixed 1/cards)");
  }
  {
    const double per = 2 * (bf16(c_.hc_mixes(), c_.hc_width()) + f32(c_.hc_mixes() + 3, 1));
    row("mHC x" + std::to_string(c_.layers), per * L, per * L, "replicated (each card runs every mixer)");
  }
  {
    const double n = static_cast<double>(c_.engram.layers.size());
    const double per = dense((c_.hc + 1) * H, c_.engram.width(), 1) + f32(c_.hc * H, 1);
    row("n-gram add x" + std::to_string(c_.engram.layers.size()), per * n, per * n, "engram_kv replicated; the table rows come from the drive (host)");
  }
  {
    const double norms = f32((2.0 * c_.layers + 1) * H, 1);
    row("norms", norms, norms, "replicated fp32");
  }

  // Attention cache, on every card (each card attends with its heads over all rows and makes the same selection):
  // the window ring of every layer (128 roped rows of 512 bf16 per slot) and, at the kv sources, one compressed row of
  // 512 + 128 bf16 per `ratio` tokens. A step reads the window, at most top_k selected latents per compressed layer, and
  // every index key at the index sources. The compressors' open blocks (< ratio rows) are not counted.
  const double row_bytes = (kernels::kCsaLat + kernels::kCsaIdxDim) * 2.0;
  double kv_tok = 0;
  for (const int l : c_.kv_sources) kv_tok += row_bytes / c_.ratios[static_cast<size_t>(l)];
  b.kv_bytes_per_token = kv_tok;
  {
    const double ctx = static_cast<double>(p.context);
    const double tokens = p.kv_tokens > 0 ? static_cast<double>(p.kv_tokens) : ctx * p.seqs;
    const double win = L * kernels::kCsaWin * D * 2.0;
    double step = win;
    for (int l = 0; l < c_.layers; ++l) {
      const int r = c_.ratios[static_cast<size_t>(l)];
      if (r == 0) continue;
      const double rows = ctx / r;
      step += std::min(rows, static_cast<double>(c_.idx_topk)) * D * 2.0;
      if (c_.is_index_source(l)) step += rows * c_.idx_dim * 2.0;
    }
    row("attention cache (" + std::to_string(p.context) + " x " + std::to_string(p.seqs) + " slot)", kv_tok * tokens + win * p.seqs, step * p.seqs,
        std::to_string(c_.kv_sources.size()) + " kv sources, bf16 rows of 640, every row on every card; + the 128-row windows of every layer");
  }

  // Routed experts: one card blob per expert per card, types by layer from XIQ.json.
  double expert_total = 0, blob_min = 0, blob_max = 0;
  for (int l = 0; l < c_.layers; ++l) {
    const LayerTypes &t = types[static_cast<size_t>(l)];
    const kernels::IqBlobLayout lay = kernels::iq_tp_layout(c_.hidden, c_.moe_inter, C, xiq_type(t.gu, "", false), xiq_type(t.dn, "", true));
    if (!kernels::iq_tp_down_runs(lay))
      xiq_fail("layer " + std::to_string(l) + ": down type '" + t.dn + "' has no kernel for the " + std::to_string(lay.dn_tiles()) +
               " down tiles on " + std::to_string(C) + " cards");
    const double stride = static_cast<double>(lay.stride);
    expert_total += stride * c_.experts;
    blob_min = blob_min == 0 ? stride : std::min(blob_min, stride);
    blob_max = std::max(blob_max, stride);
  }
  b.experts_per_card = static_cast<int64_t>(c_.layers) * c_.experts;
  b.expert_bytes = expert_total / static_cast<double>(b.experts_per_card);
  b.unique_experts = p.unique_experts > 0 ? p.unique_experts
                                          : c_.experts * (1.0 - std::pow(1.0 - static_cast<double>(c_.topk) / c_.experts, p.rows * p.seqs));
  b.expert_step_bytes = b.unique_experts * L * b.expert_bytes;

  double resident = 0, step = 0;
  for (const auto &r : b.rows) {
    resident += r.resident_bytes;
    step += r.step_bytes;
  }
  b.resident_non_expert = resident;
  const double room = p.vram_gib * (1ull << 30) - p.reserve_gib * (1ull << 30) - resident;
  b.hot_experts_fit = room <= 0 ? 0 : std::min<int64_t>(b.experts_per_card, static_cast<int64_t>(room / b.expert_bytes));
  b.floor_ms = (step + b.expert_step_bytes) / (p.bandwidth_gbs * 1e9) * 1e3;
  {
    std::ostringstream o;
    o << "expert card blobs " << static_cast<int64_t>(blob_min) << " .. " << static_cast<int64_t>(blob_max) << " B by layer (" << kXiqManifest
      << " types); all experts " << static_cast<int64_t>(expert_total) << " B per card; the fit uses the mean";
    b.notes.push_back(o.str());
  }
  if (p.unique_experts <= 0)
    b.notes.push_back("unique experts per layer per step from independent routing (" + std::to_string(p.rows * p.seqs) +
                      " rows); real routing is correlated and touches fewer - pass a measured value to replace it");
  if (b.hot_experts_fit < b.experts_per_card)
    b.notes.push_back(std::to_string(b.experts_per_card - b.hot_experts_fit) + " experts stay cold (read from the GGUF page cache by the CPU pool)");
  b.notes.push_back("not modelled: activation scratch, mailboxes, the exchange spares (covered by the reserve)");
  return b;
}

}  // namespace

// Serve also accepts --mtp dspark (in the pack) or a directory with the 1017 sidecar.
settings::Profile settings_profile(const ModelConfig *) {
  settings::Profile p;
  p.arch = "deepseek41";
  using C = settings::Capability;
  p.has = {C::moe_runtime_cards, C::expert_tiering, C::step_graphs, C::draft_trees};
  p.reads = {"XEN_MTP", "XEN_SPLIT_FLUSH", "XEN_STEP_GRAPHS", "XEN_DRAFT_DEPTHS", "XEN_LOOKUP", "XEN_LOOKUP_DEEP",
             "XEN_DS41_PP2_CONTINUOUS", "XEN_DS41_PP2_TP4", "XEN_DS_DSPARK_HOST", "XEN_DSPARK_MARKOV_TOPK",
             "XEN_ENGRAM_CPU_ASYNC"};
  p.setup_key = "XEN_Q38_TP";
  return p;
}

model::ArchEntry entry() {
  return {
      "deepseek41",
      "DeepSeek-V4.1-Flash (deepseek41): CSA attention, 384-expert sqrt-softplus MoE (GGUF IQ experts in place), mHC with a lagged collapse, n-gram table",
      "DeepSeek-V4.1-Flash MoE",
      "deepseek41",
      [](const ModelConfig &mc) { return mc.model_type() == "deepseek41"; },
      [](const ModelConfig &mc) -> std::unique_ptr<model::Arch> { return std::make_unique<Deepseek41>(Config::parse(mc)); },
      settings_profile,
      "DeepSeek-V4.1-Flash MoE",
  };
}

}  // namespace xenithium::arch::deepseek41
