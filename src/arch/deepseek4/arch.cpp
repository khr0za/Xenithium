#include "xenithium/arch/deepseek4/arch.hpp"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <map>
#include <sstream>
#include <stdexcept>

#include "xenithium/kernels/moe/moe_iq.hpp"

namespace xenithium::arch::deepseek4 {

using model::Component;
using model::DType;
using model::ModelConfig;

namespace {

[[noreturn]] void invariant(const std::string &what) { throw std::runtime_error("deepseek4 config: " + what); }

int as_int(int64_t v, const char *key) {
  if (v < 0 || v > (1ll << 31) - 1) invariant(std::string(key) + " out of range");
  return static_cast<int>(v);
}

std::vector<int> as_ints(const std::vector<int64_t> &v, const char *key) {
  std::vector<int> out;
  for (const int64_t x : v) out.push_back(as_int(x, key));
  return out;
}

constexpr int kLayers = 43;
constexpr int kMaxExperts = 1024, kMaxTopk = 16;

}  // namespace

int64_t slot_state_bytes(const Config &c, int64_t context) {
  const int64_t lat = kernels::kCsaLat, idx = kIdxDim;
  int64_t bytes = static_cast<int64_t>(c.layers) * kSlotRing * lat * 2;
  for (int l = 0; l < c.layers; ++l) {
    const int r = c.ratio_of(l);
    if (r == 0) continue;
    const int64_t pages = (context / r + kSlotPage - 1) / kSlotPage;
    if (r == kCsaRatio) {
      // Overlap CSA (ratio 4): compressed KV latents (512) + LID indexer keys (128), plus overlap buffers
      bytes += pages * kSlotPage * (lat + idx) * 2;
      bytes += static_cast<int64_t>(2 * kCsaRatio) * (2 * lat + 2 * idx) * 4;
    } else if (r == kHcaRatio) {
      // HCA (ratio 128): compressed KV latents (512) + open block buffer (128 x 2 x 512 fp32)
      bytes += pages * kSlotPage * lat * 2;
      bytes += static_cast<int64_t>(kHcaRatio) * 2 * lat * 4;
    }
  }
  return bytes;
}

std::string block_name(int layer, const std::string &rest) { return "blk." + std::to_string(layer) + "." + rest; }

Config Config::truncated(int n) const {
  if (n < 1 || n > layers) throw std::invalid_argument("deepseek4: truncated layers " + std::to_string(n) + " (want 1.." + std::to_string(layers) + ")");
  Config c = *this;
  c.layers = n;
  c.ratios.resize(static_cast<size_t>(n));
  c.hash_layers = std::min(c.hash_layers, n);
  return c;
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

kernels::CsaRope Config::rope_plain() const { return kernels::csa_rope_plain(static_cast<float>(rope_base)); }

kernels::CsaRope Config::rope_comp() const {
  return kernels::csa_rope_yarn(static_cast<float>(comp_rope_base), static_cast<float>(yarn_factor), static_cast<float>(yarn_beta_fast),
                                static_cast<float>(yarn_beta_slow), yarn_orig_ctx);
}

Config Config::parse(const ModelConfig &mc) {
  const json::Value &t = mc.text();
  Config c;
  if (mc.model_type() != "deepseek4") invariant("model_type '" + mc.model_type() + "' (want deepseek4)");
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
  c.hash_layers = I("hash_layer_count");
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
  c.idx_heads = I("index_n_heads");
  c.idx_dim = I("index_head_dim");
  c.idx_topk = I("index_topk");
  c.bos = ModelConfig::need_int(t, "bos_token_id");
  c.eos = ModelConfig::need_int(t, "eos_token_id");

  if (c.layers != kLayers) invariant("num_hidden_layers " + std::to_string(c.layers) + " (this build serves the 43 trunk layers)");
  if (c.hidden <= 0 || c.hidden % 256) invariant("hidden_size " + std::to_string(c.hidden) + " is not a multiple of 256");
  if (c.vocab <= 0 || c.vocab % 32) invariant("vocab_size " + std::to_string(c.vocab) + " (want a multiple of 32)");
  if (!(c.rms_eps > 0)) invariant("rms_norm_eps must be > 0");
  if (c.moe_inter <= 0 || c.moe_inter % 256) invariant("moe_intermediate_size " + std::to_string(c.moe_inter) + " is not a multiple of 256");
  if (c.experts < 1 || c.experts > kMaxExperts) invariant("n_routed_experts " + std::to_string(c.experts) + " (want 1..1024)");
  if (c.topk < 1 || c.topk > kMaxTopk || c.topk > c.experts) invariant("num_experts_per_tok " + std::to_string(c.topk) + " (want 1..16, <= n_routed_experts)");
  if (c.shared_experts != 1) invariant("n_shared_experts " + std::to_string(c.shared_experts) + " (want 1)");
  if (c.hash_layers < 0 || c.hash_layers > c.layers) invariant("hash_layer_count " + std::to_string(c.hash_layers) + " out of range");
  if (!(c.route_scale > 0)) invariant("routed_scaling_factor must be > 0");
  if (!(c.route_floor > 0)) invariant("router_norm_floor must be > 0");
  if (score != "sqrt_softplus") invariant("router_score '" + score + "' (want sqrt_softplus)");
  if (!(c.act_clamp > 0)) invariant("swiglu_clamp must be > 0");
  if (c.hc != 4) invariant("hc_mult " + std::to_string(c.hc) + " (want 4)");
  if (c.hc_sinkhorn < 1) invariant("hc_sinkhorn_iters must be >= 1");
  if (!(c.hc_eps > 0)) invariant("hc_eps must be > 0");
  if (c.hc_lag_pre) invariant("hc_lag_pre true (DeepSeek-V4-0731 uses standard non-lagged mHC + output_hc head)");
  if (c.heads < 2 * kernels::kCsaHeadGroup || c.heads % (2 * kernels::kCsaHeadGroup))
    invariant("num_attention_heads " + std::to_string(c.heads) + " (want a multiple of 16)");
  if (c.head_dim != kernels::kCsaLat) invariant("head_dim " + std::to_string(c.head_dim) + " (want 512)");
  if (c.window != kernels::kCsaWin) invariant("sliding_window " + std::to_string(c.window) + " (want 128)");
  if (c.rope_dims != kernels::kCsaRot) invariant("rope_dims " + std::to_string(c.rope_dims) + " (want 64)");
  if (c.o_groups * kernels::kCsaHeadGroup != c.heads) invariant("o_groups " + std::to_string(c.o_groups) + " (want num_attention_heads / 8)");
  if (c.q_rank <= 0 || c.q_rank % 16) invariant("q_lora_rank " + std::to_string(c.q_rank) + " is not a multiple of 16");
  if (c.o_rank <= 0 || c.o_rank % 16) invariant("o_lora_rank " + std::to_string(c.o_rank) + " is not a multiple of 16");
  if (!(c.rope_base > 0) || !(c.comp_rope_base > 0)) invariant("rope_base and compress_rope_base must be > 0");
  if (!(c.yarn_factor >= 1) || c.yarn_orig_ctx < 1) invariant("yarn_factor must be >= 1 and yarn_original_context >= 1");
  if (static_cast<int>(c.ratios.size()) != c.layers)
    invariant("compress_ratios has " + std::to_string(c.ratios.size()) + " entries (want " + std::to_string(c.layers) + ")");
  for (int l = 0; l < c.layers; ++l) {
    const int r = c.ratios[static_cast<size_t>(l)];
    if (r != 0 && r != kCsaRatio && r != kHcaRatio)
      invariant("compress_ratios[" + std::to_string(l) + "] = " + std::to_string(r) + " (want 0, 4, or 128)");
  }
  if (c.idx_heads != kIdxHeads) invariant("index_n_heads " + std::to_string(c.idx_heads) + " (want 64)");
  if (c.idx_dim != kIdxDim) invariant("index_head_dim " + std::to_string(c.idx_dim) + " (want 128)");
  if (c.idx_topk < 1) invariant("index_topk must be >= 1");
  for (const auto &[key, id] : {std::pair<const char *, int64_t>{"bos_token_id", c.bos}, {"eos_token_id", c.eos}})
    if (id < 0 || id >= c.vocab) invariant(std::string(key) + " " + std::to_string(id) + " is outside the vocabulary");
  return c;
}

// ---------------------------------------------------------------- XIQ.json
namespace {

[[noreturn]] void xiq_fail(const std::string &what) { throw std::runtime_error(std::string(kXiqManifest) + ": " + what); }

json::Value read_xiq(const std::string &dir) {
  namespace fs = std::filesystem;
  const fs::path p = fs::path(dir) / kXiqManifest;
  if (!fs::exists(p)) xiq_fail("missing (the routed experts' manifest, made by xenithium-bake gguf-pack-ds4)");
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

// TODO(deepseek4-mxfp4): DeepSeek-V4-Flash-0731-UD-Q4_K_XL stores routed experts as MXFP4 (ggml type 39, 17 B / 32 w).
// Adding IqType::mxfp4 + ESIMD/CPU dequant kernels (or repacking MXFP4 -> IQ4_XS/Q4_K at pack time) enables loading it.
kernels::IqType xiq_type(const std::string &s, const std::string &where, bool down) {
  using kernels::IqType;
  if (s == "iq1_m") return IqType::iq1_m;
  if (s == "iq1_s") return IqType::iq1_s;
  if (s == "iq2_xxs") return IqType::iq2_xxs;
  if (s == "iq2_xs") return IqType::iq2_xs;
  if (s == "iq3_s" && !down) return IqType::iq3_s;
  if (s == "iq4_xs") return IqType::iq4_xs;
  if (s == "q4_k") return IqType::q4_k;
  if (s == "q6_k" && down) return IqType::q6_k;
  if (s == "mxfp4")
    xiq_fail(where + "type 'mxfp4' needs MXFP4 MoE kernels (ggml type 39, 17 B / 32 weights) or repack to IQ4_XS/Q4_K");
  xiq_fail(where + "type '" + s + "' (supported: iq1_m, iq1_s, iq2_xxs, iq2_xs, iq4_xs, q4_k, and " +
           (down ? "q6_k for down)" : "iq3_s for gate and up)"));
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

struct Want {
  std::string rest;
  Component comp;
  DType dtype;
  std::vector<int64_t> shape;
};

bool is_expert_rest(std::string_view rest) {
  return rest == "ffn_gate_exps.weight" || rest == "ffn_up_exps.weight" || rest == "ffn_down_exps.weight";
}

constexpr std::string_view kVlBias = "exp_probs_b_vl.bias";

class Deepseek4 final : public model::Arch {
 public:
  explicit Deepseek4(Config c) : c_(std::move(c)) {}

  std::string_view id() const override { return "deepseek4"; }

  std::string describe() const override {
    int n_csa = 0, n_hca = 0;
    for (int l = 0; l < c_.layers; ++l) {
      n_csa += c_.is_csa(l) ? 1 : 0;
      n_hca += c_.is_hca(l) ? 1 : 0;
    }
    std::ostringstream o;
    o << "deepseek4 (DeepSeek-V4-Flash-0731): " << c_.layers << " layers, all MoE, hidden " << c_.hidden << ", vocab " << c_.vocab << "\n"
      << "  Attention: " << c_.heads << " heads x " << c_.head_dim << " (per-head Q RMSNorm, 1 KV latent), q rank " << c_.q_rank << ", output "
      << c_.o_groups << " groups x " << c_.o_rank << ", window " << c_.window << "; " << n_csa << " overlap CSA-4+LID layers (" << c_.idx_heads
      << " x " << c_.idx_dim << ", top-" << c_.idx_topk << "), " << n_hca << " HCA-128 layers; rope " << c_.rope_dims << " dims, base "
      << c_.rope_base << " / " << c_.comp_rope_base << " YaRN x" << c_.yarn_factor << "\n"
      << "  FFN: MoE " << c_.experts << " experts top-" << c_.topk << ", inner " << c_.moe_inter << ", " << c_.shared_experts << " shared (inner "
      << c_.shared_inter() << ", no gate); layers 0-" << (c_.hash_layers - 1) << " hash-routed (tid2eid), layers " << c_.hash_layers << "-"
      << (c_.layers - 1) << " sqrt(softplus) + exp_probs_b, scale " << c_.route_scale << "; SwiGLU clamp " << c_.act_clamp << "\n"
      << "  mHC: " << c_.hc << " streams, Sinkhorn " << c_.hc_sinkhorn << " iterations, eps " << c_.hc_eps << ", non-lagged + output_hc head; rms eps "
      << c_.rms_eps;
    return o.str();
  }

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
    const int ratio = c_.ratio_of(l);
    if (ratio != 0) {
      const int64_t coff = ratio == kCsaRatio ? 2 : 1;
      w.push_back({"attn_compressor_kv.weight", A, bf, {coff * D, H}});
      w.push_back({"attn_compressor_gate.weight", A, bf, {coff * D, H}});
      w.push_back({"attn_compressor_ape.weight", A, f32, {ratio, coff * D}});
      w.push_back({"attn_compressor_norm.weight", A, f32, {D}});
      if (ratio == kCsaRatio) {
        w.push_back({"indexer.attn_q_b.weight", A, bf, {IH * ID, R}});
        w.push_back({"indexer.proj.weight", A, bf, {IH, H}});
        w.push_back({"indexer_compressor_kv.weight", A, bf, {2 * ID, H}});
        w.push_back({"indexer_compressor_gate.weight", A, bf, {2 * ID, H}});
        w.push_back({"indexer_compressor_ape.weight", A, f32, {ratio, 2 * ID}});
        w.push_back({"indexer_compressor_norm.weight", A, f32, {ID}});
      }
    }
    const int64_t S = c_.shared_inter();
    w.push_back({"ffn_gate_inp.weight", Component::router, bf, {c_.experts, H}});
    if (c_.is_hash_layer(l)) w.push_back({"ffn_gate_tid2eid.weight", Component::router, DType::i32, {c_.vocab, c_.topk}});
    else w.push_back({"exp_probs_b.bias", Component::router, f32, {c_.experts}});
    w.push_back({"ffn_gate_shexp.weight", Component::shared_expert, bf, {S, H}});
    w.push_back({"ffn_up_shexp.weight", Component::shared_expert, bf, {S, H}});
    w.push_back({"ffn_down_shexp.weight", Component::shared_expert, bf, {H, S}});
    return w;
  }

  std::vector<Want> global_tensors() const {
    return {{"token_embd.weight", Component::embedding, DType::bf16, {c_.vocab, c_.hidden}},
            {"output.weight", Component::lm_head, DType::bf16, {c_.vocab, c_.hidden}},
            {"output_norm.weight", Component::norm, DType::f32, {c_.hidden}},
            {"output_hc_fn.weight", Component::hyper_connection, DType::bf16, {c_.hc, c_.hc_width()}},
            {"output_hc_base.weight", Component::hyper_connection, DType::f32, {c_.hc}},
            {"output_hc_scale.weight", Component::hyper_connection, DType::f32, {1}}};
  }

  model::TensorRole classify(std::string_view name) const override {
    for (const Want &g : global_tensors())
      if (name == g.rest) return {g.comp, -1, -1};
    std::string_view s = name;
    if (!eat(s, "blk.")) return {};
    const int l = eat_int(s);
    if (l < 0 || !eat(s, ".") || l >= c_.layers) return {};
    if (is_expert_rest(s)) return {Component::routed_experts, l, -1};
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
    } catch (const std::exception &e) {
      bad.push_back(e.what());
    }

    size_t other = 0, experts = 0, vl = 0;
    std::map<std::string, int> other_names;
    for (const auto &t : ck.tensors()) {
      const auto role = classify(t.name);
      if (role.comp == Component::routed_experts) ++experts;
      if (t.name.size() > kVlBias.size() && t.name.compare(t.name.size() - kVlBias.size(), kVlBias.size(), kVlBias) == 0) ++vl;
      if (role.comp == Component::other) {
        ++other;
        if (other_names.size() < 8) other_names[t.name] = 1;
      }
    }
    if (warnings) {
      if (experts) warnings->push_back(std::to_string(experts) + " routed-expert tensors in the safetensors: not read (loaded from " + kXiqManifest + ")");
      if (vl) warnings->push_back(std::to_string(vl) + " image-token router biases (exp_probs_b_vl): not loaded");
    }
    for (const auto &kv : other_names) bad.push_back("unclassified tensor " + kv.first);
    if (other > other_names.size()) bad.push_back("... " + std::to_string(other - other_names.size()) + " more unclassified");
    return bad;
  }

  model::Budget budget(const model::Checkpoint &ck, const model::DeployParams &p) const override;

  std::vector<model::DenseSpec> dense_plan(const model::Checkpoint &ck, const model::DeployParams &p) const override {
    return deepseek4::dense_plan(c_, ck, p);
  }

  Config c_;
};

}  // namespace

std::vector<model::DenseSpec> dense_plan(const Config &c_, const model::Checkpoint &ck, const model::DeployParams &p) {
  using S = model::DenseSpec;
  std::vector<S> out;
  const S::Store mat = p.dense_bytes == 1 ? S::Store::i8 : S::Store::bf16;
  const S::Store i8 = S::Store::i8;
  auto need = [&](const std::string &name) {
    if (!ck.find(name)) throw std::runtime_error("deepseek4 dense plan: missing " + name);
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
  const auto R = S::Split::replicate, ROWS = S::Split::rows;
  const auto RAW = S::Store::raw, BF = S::Store::bf16;
  add("token_embd.weight", S::Split::host, RAW, Component::embedding, -1);
  add("output.weight", ROWS, mat, Component::lm_head, -1);
  add("output_norm.weight", R, RAW, Component::norm, -1);
  add("output_hc_fn.weight", R, RAW, Component::hyper_connection, -1);
  add("output_hc_base.weight", R, RAW, Component::hyper_connection, -1);
  add("output_hc_scale.weight", R, RAW, Component::hyper_connection, -1);
  for (int l = 0; l < c_.layers; ++l) {
    auto B = [&](const char *rest) { return block_name(l, rest); };
    add(B("attn_norm.weight"), R, RAW, Component::norm, l);
    add(B("ffn_norm.weight"), R, RAW, Component::norm, l);
    for (const char *hc : {"hc_attn_", "hc_ffn_"}) {
      const std::string h = hc;
      add(block_name(l, h + "fn.weight"), R, RAW, Component::hyper_connection, l);
      add(block_name(l, h + "base.weight"), R, RAW, Component::hyper_connection, l);
      add(block_name(l, h + "scale.weight"), R, RAW, Component::hyper_connection, l);
    }
    // Attention tensors stay on host for HostAttn until device CSA-4/HCA-128 kernels are added.
    // TODO(deepseek4-device-attn): place attn_{q_a,kv,q_b,output_a,output_b,sinks} and compressor/indexer tensors on cards.
    add(B("ffn_gate_inp.weight"), R, BF, Component::router, l);
    if (!c_.is_hash_layer(l)) add(B("exp_probs_b.bias"), R, RAW, Component::router, l);
    add(B("ffn_gate_shexp.weight"), R, i8, Component::shared_expert, l);
    append({B("ffn_up_shexp.weight")});
    add(B("ffn_down_shexp.weight"), R, i8, Component::shared_expert, l);
  }
  return out;
}

namespace {

model::Budget Deepseek4::budget(const model::Checkpoint &ck, const model::DeployParams &p) const {
  const int C = p.cards;
  if (C < 1 || c_.heads % (kernels::kCsaHeadGroup * C) || c_.vocab % (16 * C) || !kernels::iq_tp_split_ok(c_.moe_inter, C))
    throw std::runtime_error("deepseek4 budget: the head groups / vocab / inner size do not split over " + std::to_string(C) + " cards");
  if (p.dense_bytes != 1 && p.dense_bytes != 2) throw std::runtime_error("dense_bytes must be 1 or 2");
  if (p.kv_bytes != 2 || p.kv_v4) throw std::runtime_error("deepseek4 budget: the attention cache is bf16 (kv_bytes 2) in this build");
  if (p.kv_shard == model::DeployParams::KvShard::tokens) throw std::runtime_error("deepseek4 budget: no token split");
  if (p.drafter) throw std::runtime_error("deepseek4 budget: no MTP block in this build");
  const std::vector<LayerTypes> types = read_layer_types(ck.dir(), c_.layers);

  const double Cd = C, db = p.dense_bytes;
  auto dense = [&](double rows, double cols, double split) { return rows * cols * db / split + (db == 1 ? rows / split * 4 : 0); };
  auto dense8 = [&](double rows, double cols, double split) { return rows * cols / split + rows / split * 4; };
  auto bf16 = [&](double rows, double cols) { return rows * cols * 2; };
  auto f32 = [&](double n, double split) { return n * 4 / split; };

  model::Budget b;
  auto row = [&](std::string name, double resident, double step, std::string note) { b.rows.push_back({std::move(name), resident, step, std::move(note)}); };
  const double H = c_.hidden, L = c_.layers, D = c_.head_dim;

  if (p.embed_on_host) row("embedding", 0, 0, "host table (bf16 rows)");
  else row("embedding", bf16(static_cast<double>(c_.vocab), H), 0, "replicated bf16 table");
  {
    const double lm = dense(static_cast<double>(c_.vocab), H, Cd);
    row("lm_head", lm, lm, "vocab rows split");
  }
  {
    const double per = bf16(c_.experts, H) + f32(c_.experts, 1);
    row("router x" + std::to_string(c_.layers), per * L, per * L, "replicated bf16 router (+ exp_probs_b on layers >= hash_layers)");
  }
  {
    const double S = c_.shared_inter(), per = dense8(2 * S, H, 1) + dense8(H, S, 1);
    row("shared expert x" + std::to_string(c_.layers), per * L, per * L / Cd, "replicated; each card computes 1/cards of columns");
  }
  {
    const double per = 2 * (bf16(c_.hc_mixes(), c_.hc_width()) + f32(c_.hc_mixes() + 3, 1));
    const double head_hc = bf16(c_.hc, c_.hc_width()) + f32(c_.hc + 1, 1);
    row("mHC x" + std::to_string(c_.layers) + " + head", per * L + head_hc, per * L + head_hc, "replicated non-lagged mHC + output_hc head");
  }
  {
    const double norms = f32((2.0 * c_.layers + 1) * H, 1);
    row("norms", norms, norms, "replicated fp32");
  }

  double kv_tok = 0;
  for (int l = 0; l < c_.layers; ++l) {
    if (c_.is_csa(l)) kv_tok += (D + c_.idx_dim) * 2.0 / kCsaRatio;
    else if (c_.is_hca(l)) kv_tok += D * 2.0 / kHcaRatio;
  }
  b.kv_bytes_per_token = kv_tok;
  {
    const double ctx = static_cast<double>(p.context);
    const double tokens = p.kv_tokens > 0 ? static_cast<double>(p.kv_tokens) : ctx * p.seqs;
    const double win = L * kernels::kCsaWin * D * 2.0;
    row("attention cache (" + std::to_string(p.context) + " x " + std::to_string(p.seqs) + " slot)", kv_tok * tokens + win * p.seqs, win * p.seqs,
        "21 CSA-4+LID layers + 20 HCA-128 layers + 43 raw SWA windows");
  }

  double expert_total = 0, blob_min = 0, blob_max = 0;
  for (int l = 0; l < c_.layers; ++l) {
    const LayerTypes &t = types[static_cast<size_t>(l)];
    const kernels::IqBlobLayout lay = kernels::iq_tp_layout(c_.hidden, c_.moe_inter, C, xiq_type(t.gu, "", false), xiq_type(t.dn, "", true));
    if (!kernels::iq_tp_down_runs(lay))
      xiq_fail("layer " + std::to_string(l) + ": down type '" + t.dn + "' has no kernel for " + std::to_string(lay.dn_nb()) + " super-blocks on " +
               std::to_string(C) + " cards");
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
      << "); all experts " << static_cast<int64_t>(expert_total) << " B per card";
    b.notes.push_back(o.str());
  }
  return b;
}

}  // namespace

settings::Profile settings_profile(const ModelConfig *) {
  settings::Profile p;
  p.arch = "deepseek4";
  using C = settings::Capability;
  p.has = {C::moe_runtime_cards, C::expert_tiering};
  p.reads = {"XEN_SPLIT_FLUSH"};
  p.setup_key = "XEN_Q38_TP";
  return p;
}

model::ArchEntry entry() {
  return {
      "deepseek4",
      "DeepSeek-V4-Flash-0731 (deepseek4): SWA / CSA-4+LID / HCA-128 attention, 256-expert MoE (3 hash-routed layers), non-lagged mHC + output_hc head",
      "DeepSeek-V4-Flash MoE",
      "deepseek4",
      [](const ModelConfig &mc) { return mc.model_type() == "deepseek4"; },
      [](const ModelConfig &mc) -> std::unique_ptr<model::Arch> { return std::make_unique<Deepseek4>(Config::parse(mc)); },
      settings_profile,
      "DeepSeek-V4-Flash MoE",
  };
}

}  // namespace xenithium::arch::deepseek4
