#include "xenithium/arch/glm53/arch.hpp"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <map>
#include <sstream>
#include <stdexcept>

#include "xenithium/kernels/attention/mla_ref.hpp"  // mla_int8 (host-only header)
#include "xenithium/kernels/moe/moe_iq.hpp"  // IqType, iq_tp_layout (host-only header)

namespace xenithium::arch::glm53 {

using model::Component;
using model::DType;
using model::ModelConfig;

namespace {

[[noreturn]] void invariant(const std::string &what) { throw std::runtime_error("glm53 config: " + what); }

int as_int(int64_t v, const char *key) {
  if (v < 0 || v > (1ll << 31) - 1) invariant(std::string(key) + " out of range");
  return static_cast<int>(v);
}

// The trunk this build serves: 45 layers, MLA every 4th layer from layer 3.
constexpr int kLayers = 45, kMlaEvery = 4, kDenseLayers = 3;
constexpr int kMaxExperts = 1024, kMaxTopk = 16;  // kernels::kMoeMaxExperts / kMoeMaxTopk (moe.hpp needs SYCL)

}  // namespace

std::string block_name(int layer, const std::string &rest) { return "blk." + std::to_string(layer) + "." + rest; }

int Config::mla_layers() const { return static_cast<int>(std::count(mla.begin(), mla.end(), true)); }

MoeDims Config::moe_dims() const {
  MoeDims d;
  d.hidden = hidden, d.inter = moe_inter, d.experts = experts, d.topk = topk, d.shared_inter = shared_inter();
  d.route_scale = static_cast<float>(route_scale), d.route_floor = static_cast<float>(route_floor), d.act_clamp = static_cast<float>(act_clamp);
  return d;
}
KdaDims Config::kda_dims() const {
  return {hidden, kda_heads, kda_dim, kda_taps, kda_dim, static_cast<float>(kda_gate_lower)};
}
MlaDims Config::mla_dims() const { return {hidden, mla_heads, q_rank, latent, qk_dim, idx_heads, idx_dim, idx_topk, idx_pool}; }
MhcDims Config::mhc_dims() const { return {hidden, hc, hc_sinkhorn, static_cast<float>(hc_eps)}; }

Config Config::parse(const ModelConfig &mc) {
  const json::Value &t = mc.text();
  Config c;
  if (mc.model_type() != "glm53") invariant("model_type '" + mc.model_type() + "' (want glm53)");
  auto I = [&](const char *key) { return as_int(ModelConfig::need_int(t, key), key); };
  c.hidden = I("hidden_size");
  c.vocab = ModelConfig::need_int(t, "vocab_size");
  c.layers = I("num_hidden_layers");
  c.rms_eps = ModelConfig::need_num(t, "rms_norm_eps");
  {
    const auto types = ModelConfig::need_strs(t, "layer_types");
    for (size_t l = 0; l < types.size(); ++l) {
      if (types[l] != "kda" && types[l] != "mla") invariant("layer_types: '" + types[l] + "' at layer " + std::to_string(l) + " (want kda or mla)");
      c.mla.push_back(types[l] == "mla");
    }
  }
  c.dense_layers = I("first_k_dense_replace");
  c.inter = I("intermediate_size");
  c.experts = I("n_routed_experts");
  c.topk = I("num_experts_per_tok");
  c.moe_inter = I("moe_intermediate_size");
  c.shared_experts = I("n_shared_experts");
  c.route_scale = ModelConfig::need_num(t, "routed_scaling_factor");
  c.route_floor = ModelConfig::need_num(t, "router_norm_floor");
  c.act_clamp = ModelConfig::need_num(t, "swiglu_clamp");
  c.hc = I("hc_mult");
  c.hc_sinkhorn = I("hc_sinkhorn_iters");
  c.hc_eps = ModelConfig::need_num(t, "hc_eps");
  c.kda_heads = I("kda_heads");
  c.kda_dim = I("kda_head_dim");
  c.kda_taps = I("kda_conv_kernel");
  c.kda_gate_lower = ModelConfig::need_num(t, "kda_gate_lower_bound");
  c.mla_heads = I("mla_heads");
  c.q_rank = I("q_lora_rank");
  c.latent = I("kv_lora_rank");
  c.qk_dim = I("qk_head_dim");
  c.idx_heads = I("index_n_heads");
  c.idx_dim = I("index_head_dim");
  c.idx_topk = I("index_topk");
  c.idx_pool = I("index_kpool");
  c.bos = ModelConfig::need_int(t, "bos_token_id");
  c.eos = ModelConfig::need_int(t, "eos_token_id");
  c.eot = ModelConfig::need_int(t, "eot_token_id");
  c.eom = ModelConfig::need_int(t, "eom_token_id");

  // ---- invariants the engine's kernels, placement and budget rely on ----
  if (c.layers != kLayers) invariant("num_hidden_layers " + std::to_string(c.layers) + " (this build serves the 45 trunk layers; the MTP block is not counted)");
  if (static_cast<int>(c.mla.size()) != c.layers)
    invariant("layer_types has " + std::to_string(c.mla.size()) + " entries (want num_hidden_layers = " + std::to_string(c.layers) + ")");
  for (int l = 0; l < c.layers; ++l)
    if (c.mla[static_cast<size_t>(l)] != (l % kMlaEvery == kMlaEvery - 1))
      invariant("layer_types: layer " + std::to_string(l) + " is '" + (c.mla[static_cast<size_t>(l)] ? "mla" : "kda") +
                "' (MLA layers are exactly 3, 7, ..., 43)");
  if (c.dense_layers != kDenseLayers) invariant("first_k_dense_replace " + std::to_string(c.dense_layers) + " (want 3)");
  if (c.hidden <= 0 || c.hidden % 256) invariant("hidden_size " + std::to_string(c.hidden) + " is not a multiple of 256 (IQ super-blocks)");
  if (c.vocab <= 0 || c.vocab % 2) invariant("vocab_size " + std::to_string(c.vocab) + " (want a positive even count: lm_head rows split over 2 cards)");
  if (!(c.rms_eps > 0)) invariant("rms_norm_eps must be > 0");
  if (c.inter <= 0 || c.inter % 512) invariant("intermediate_size " + std::to_string(c.inter) + " is not a multiple of 512");
  if (c.moe_inter <= 0 || c.moe_inter % 512)
    invariant("moe_intermediate_size " + std::to_string(c.moe_inter) + " is not a multiple of 512 (256 x 2 cards)");
  if (c.experts < 1 || c.experts > kMaxExperts) invariant("n_routed_experts " + std::to_string(c.experts) + " (want 1..1024)");
  if (c.topk < 1 || c.topk > kMaxTopk || c.topk > c.experts) invariant("num_experts_per_tok " + std::to_string(c.topk) + " (want 1..16, <= n_routed_experts)");
  if (c.shared_experts != 1) invariant("n_shared_experts " + std::to_string(c.shared_experts) + " (want 1)");
  if (!(c.route_scale > 0)) invariant("routed_scaling_factor must be > 0");
  if (!(c.route_floor > 0)) invariant("router_norm_floor must be > 0");
  if (!(c.act_clamp > 0)) invariant("swiglu_clamp must be > 0");
  if (c.hc != 4) invariant("hc_mult " + std::to_string(c.hc) + " (want 4: MhcMix holds 4 post and 16 comb values)");
  if (c.hc_sinkhorn < 1) invariant("hc_sinkhorn_iters must be >= 1");
  if (!(c.hc_eps > 0)) invariant("hc_eps must be > 0");
  if (c.kda_heads < 2 || c.kda_heads % 2) invariant("kda_heads " + std::to_string(c.kda_heads) + " (want a positive even count: heads split over 2 cards)");
  if (c.kda_dim != 128) invariant("kda_head_dim " + std::to_string(c.kda_dim) + " (want 128: the state is [128][128] per head)");
  if (c.kda_taps < 2) invariant("kda_conv_kernel must be >= 2");
  if (!(c.kda_gate_lower < 0)) invariant("kda_gate_lower_bound must be < 0");
  if (c.mla_heads < 2 || c.mla_heads % 2) invariant("mla_heads " + std::to_string(c.mla_heads) + " (want a positive even count: heads split over 2 cards)");
  if (c.q_rank <= 0 || c.q_rank % 16) invariant("q_lora_rank " + std::to_string(c.q_rank) + " is not a multiple of 16");
  if (c.latent <= 0 || c.latent % 16) invariant("kv_lora_rank " + std::to_string(c.latent) + " is not a multiple of 16");
  if (c.qk_dim <= 0 || c.qk_dim % 16) invariant("qk_head_dim " + std::to_string(c.qk_dim) + " is not a multiple of 16");
  if (c.idx_heads < 1) invariant("index_n_heads must be >= 1");
  if (c.idx_dim <= 0 || c.idx_dim % 16) invariant("index_head_dim " + std::to_string(c.idx_dim) + " is not a multiple of 16");
  if (c.idx_pool < 1) invariant("index_kpool must be >= 1");
  if (c.idx_topk < c.idx_pool || c.idx_topk % c.idx_pool) invariant("index_topk " + std::to_string(c.idx_topk) + " is not a multiple of index_kpool");
  const std::pair<const char *, int64_t> ids[] = {{"bos_token_id", c.bos}, {"eos_token_id", c.eos}, {"eot_token_id", c.eot}, {"eom_token_id", c.eom}};
  for (const auto &[key, id] : ids)
    if (id < 0 || id >= c.vocab) invariant(std::string(key) + " " + std::to_string(id) + " is outside the vocabulary");
  return c;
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

// The routed experts of a MoE block: in the GGUF shards (native/XIQ.json), never in the safetensors.
bool is_expert_rest(std::string_view rest) {
  return rest == "ffn_gate_exps.weight" || rest == "ffn_up_exps.weight" || rest == "ffn_down_exps.weight";
}

// The UD-IQ2_XXS pack's expert types by layer. The store's XIQ.json is the authority at run time; the budget
// uses this table.
std::pair<kernels::IqType, kernels::IqType> ud_iq2_xxs_types(int layer) {
  using kernels::IqType;
  return {layer == 11 ? IqType::iq2_s : IqType::iq2_xxs, layer == 11 || layer == 12 || layer == 44 ? IqType::iq4_xs : IqType::iq3_xxs};
}

class Glm53 final : public model::Arch {
 public:
  explicit Glm53(Config c) : c_(std::move(c)) {}

  std::string_view id() const override { return "glm53"; }

  std::string describe() const override {
    std::ostringstream o;
    o << "glm53 (GLM-5.3-Flash): " << c_.layers << " layers (" << c_.mla_layers() << " MLA + DSA, " << c_.kda_layers()
      << " KDA), hidden " << c_.hidden << ", vocab " << c_.vocab << ", no RoPE\n"
      << "  MLA: " << c_.mla_heads << " heads x " << c_.qk_dim << ", q rank " << c_.q_rank << ", latent " << c_.latent << "; indexer "
      << c_.idx_heads << " heads x " << c_.idx_dim << ", 1 key per " << c_.idx_pool << " tokens, top " << c_.idx_topk << " tokens\n"
      << "  KDA: " << c_.kda_heads << " heads x " << c_.kda_dim << ", conv " << c_.kda_taps << ", gate lower bound " << c_.kda_gate_lower << "\n"
      << "  FFN: layers 0-" << c_.dense_layers - 1 << " dense SwiGLU inner " << c_.inter << "; layers " << c_.dense_layers << "-" << c_.layers - 1
      << " MoE " << c_.experts << " experts top-" << c_.topk << ", inner " << c_.moe_inter << ", " << c_.shared_experts
      << " shared (inner " << c_.shared_inter() << ", no gate); sigmoid router + bias, weight x " << c_.route_scale << " (floor "
      << c_.route_floor << "); SwiGLU clamp " << c_.act_clamp << "; experts GGUF IQ in place (" << kXiqManifest << ")\n"
      << "  mHC: " << c_.hc << " streams, Sinkhorn " << c_.hc_sinkhorn << " iterations, eps " << c_.hc_eps << "; rms eps " << c_.rms_eps
      << "; MTP block not loaded";
    return o.str();
  }

  // Every expected non-expert tensor of block `l`, in a fixed order (validate, classify and the test use it).
  std::vector<Want> block_tensors(int l) const {
    const auto LA = Component::linear_attention, A = Component::attention;
    const DType bf = DType::bf16, f32 = DType::f32;
    const int64_t H = c_.hidden, HCW = c_.hc_width(), MX = c_.hc_mixes();
    std::vector<Want> w = {
        {"attn_norm.weight", Component::norm, f32, {H}},
        {"ffn_norm.weight", Component::norm, f32, {H}},
    };
    for (const char *hc : {"hc_attn_", "hc_ffn_"}) {
      const std::string p = hc;
      w.push_back({p + "fn.weight", Component::hyper_connection, bf, {MX, HCW}});
      w.push_back({p + "base.weight", Component::hyper_connection, f32, {MX}});
      w.push_back({p + "scale.weight", Component::hyper_connection, f32, {3}});
    }
    if (c_.is_mla(l)) {
      const int64_t Q = c_.mla_q_width(), R = c_.q_rank, K = c_.latent, D = c_.qk_dim, IH = c_.idx_heads, ID = c_.idx_dim;
      for (const Want &x : std::initializer_list<Want>{
               {"attn_q_a.weight", A, bf, {R, H}},
               {"attn_q_a_norm.weight", A, f32, {R}},
               {"attn_q_b.weight", A, bf, {Q, R}},
               {"attn_kv_a_mqa.weight", A, bf, {K, H}},
               {"attn_kv_a_norm.weight", A, f32, {K}},
               {"attn_k_b.weight", A, bf, {c_.mla_heads, K, D}},  // per head [latent out][qk in]: q into the latent space
               {"attn_v_b.weight", A, bf, {c_.mla_heads, D, K}},  // per head [qk out][latent in]
               {"attn_output.weight", A, bf, {H, Q}},
               {"indexer.attn_q_b.weight", A, bf, {IH * ID, R}},
               {"indexer.attn_k.weight", A, bf, {ID, H}},
               {"indexer.k_norm.weight", A, f32, {ID}},
               {"indexer.k_norm.bias", A, f32, {ID}},
               {"indexer.proj.weight", A, bf, {IH, H}},
               {"indexer_compressor_gate.weight", A, bf, {ID, H}},
               {"indexer_compressor_ape.weight", A, f32, {c_.idx_pool, ID}},
           })
        w.push_back(x);
    } else {
      const int64_t W = c_.kda_width(), NH = c_.kda_heads, D = c_.kda_dim;
      for (const Want &x : std::initializer_list<Want>{
               {"attn_q.weight", LA, bf, {W, H}},
               {"attn_k.weight", LA, bf, {W, H}},
               {"attn_v.weight", LA, bf, {W, H}},
               {"attn_output.weight", LA, bf, {H, W}},
               {"ssm_conv1d_q.weight", LA, f32, {W, 1, c_.kda_taps}},
               {"ssm_conv1d_k.weight", LA, f32, {W, 1, c_.kda_taps}},
               {"ssm_conv1d_v.weight", LA, f32, {W, 1, c_.kda_taps}},
               {"ssm_a", LA, f32, {NH}},
               {"ssm_dt.bias", LA, f32, {W}},
               {"ssm_f_a.weight", LA, bf, {D, H}},
               {"ssm_f_b.weight", LA, bf, {W, D}},
               {"ssm_beta.weight", LA, bf, {NH, H}},
               {"ssm_g_a.weight", LA, bf, {D, H}},
               {"ssm_g_b.weight", LA, bf, {W, D}},
               {"ssm_norm.weight", LA, f32, {D}},
           })
        w.push_back(x);
    }
    if (c_.moe_slot(l) < 0) {
      const int64_t F = c_.inter;
      w.push_back({"ffn_gate.weight", Component::dense_mlp, bf, {F, H}});
      w.push_back({"ffn_up.weight", Component::dense_mlp, bf, {F, H}});
      w.push_back({"ffn_down.weight", Component::dense_mlp, bf, {H, F}});
    } else {
      const int64_t S = c_.shared_inter();
      w.push_back({"ffn_gate_inp.weight", Component::router, bf, {c_.experts, H}});
      w.push_back({"exp_probs_b.bias", Component::router, f32, {c_.experts}});
      w.push_back({"ffn_gate_shexp.weight", Component::shared_expert, bf, {S, H}});
      w.push_back({"ffn_up_shexp.weight", Component::shared_expert, bf, {S, H}});
      w.push_back({"ffn_down_shexp.weight", Component::shared_expert, bf, {H, S}});
    }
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
    std::string_view s = name;
    if (!eat(s, "blk.")) return {};
    const int l = eat_int(s);
    if (l < 0 || !eat(s, ".")) return {};
    if (l >= c_.layers) return {Component::mtp, -1, -1};  // block 45: the MTP block (not loaded in this build)
    if (c_.moe_slot(l) >= 0 && is_expert_rest(s)) return {Component::routed_experts, l, -1};  // stacked [experts][..]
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

    // The expert manifest: present, and made for this model's MoE shape.
    namespace fs = std::filesystem;
    const fs::path xiq = fs::path(ck.dir()) / kXiqManifest;
    if (!fs::exists(xiq)) {
      bad.push_back("missing " + std::string(kXiqManifest) + " (the routed experts' manifest, made by blueshift-bake gguf-pack)");
    } else {
      json::Value root;
      std::string err;
      if (!json::parse(model::read_text_file(xiq.string()), root, &err) || !root.is_object()) {
        bad.push_back(std::string(kXiqManifest) + ": not a JSON object (" + err + ")");
      } else {
        const std::pair<const char *, int64_t> keys[] = {{"hidden", c_.hidden}, {"inter", c_.moe_inter}, {"experts", c_.experts}, {"topk", c_.topk}};
        for (const auto &[key, v] : keys) {
          const json::Value *x = root.get(key);
          if (!x || !x->is_number() || !x->is_int()) bad.push_back(std::string(kXiqManifest) + ": key '" + key + "' missing or not an integer");
          else if (static_cast<int64_t>(x->num) != v)
            bad.push_back(std::string(kXiqManifest) + ": " + key + " " + x->str + ", config.json says " + std::to_string(v));
        }
      }
    }

    size_t other = 0, mtp = 0, experts = 0;
    std::map<std::string, int> other_names;
    for (const auto &t : ck.tensors()) {
      const auto role = classify(t.name);
      if (role.comp == Component::mtp) ++mtp;
      if (role.comp == Component::routed_experts) ++experts;
      if (role.comp == Component::other) {
        ++other;
        if (other_names.size() < 8) other_names[t.name] = 1;
      }
    }
    if (warnings) {
      if (mtp) warnings->push_back(std::to_string(mtp) + " MTP block tensors present: not loaded in this build");
      if (experts) warnings->push_back(std::to_string(experts) + " routed-expert tensors in the safetensors: not read (the experts come from " + kXiqManifest + ")");
    }
    for (const auto &kv : other_names) bad.push_back("unclassified tensor " + kv.first);
    if (other > other_names.size()) bad.push_back("... " + std::to_string(other - other_names.size()) + " more unclassified");
    return bad;
  }

  model::Budget budget(const model::Checkpoint &ck, const model::DeployParams &p) const override;

  // Placement of every non-expert tensor (TP over the cards by head). What differs from qwen38:
  //   KDA: q, k, v are three tensors: q with k and v appended under a rows split = this card's q | k | v heads, one
  //        int8 matrix (qwen38's GDN in_proj_qkv sections give the same rows). f_a with g_a appended (both read x),
  //        replicated bf16, and beta bf16 rows split by head: the model joins them on the card into the kernel's one lr
  //        matrix (the store cannot append row-split rows to a replicated matrix). f_b, g_b raw (bf16 row-major) rows
  //        split by head; conv q / k / v, dt bias and A raw rows split by head (the model joins the three convs).
  //   MLA: q_a with kv_a_mqa appended (both read x), replicated int8; q_b rows split by head; k_b / v_b raw (bf16) rows
  //        split by head: they are 3-D [heads][..][..] and the dense store sees a matrix as [d0][rest], so an int8
  //        matrix would get one scale per head. The whole indexer replicated bf16, its three x projections one matrix
  //        (attn_k | compressor_gate | proj).
  //   MoE: the router has exactly `experts` rows (no shared gate row: the shared expert has weight 1) and exp_probs_b
  //        rides beside it raw. The shared expert: gate | up one int8 matrix (rows split) and down (columns split, each
  //        row's scale from the whole row): each card holds the fixed 1/cards of the inner columns that the MoE kernel
  //        computes on it (MoeRoute::shared_lo / shared_hi, MoeShape::shared_split), with the replicated matrices' bits.
  //   Dense FFN (layers 0-2): gate | up rows split, down columns split (the qwen35 dense MLP).
  //   mHC: hc_*_fn raw (bf16 row-major) replicated, base / scale raw; norms raw replicated.
  std::vector<model::DenseSpec> dense_plan(const model::Checkpoint &ck, const model::DeployParams &p) const override {
    using S = model::DenseSpec;
    std::vector<S> out;
    const S::Store mat = p.dense_bytes == 1 ? S::Store::i8 : S::Store::bf16;
    auto need = [&](const std::string &name) {
      if (!ck.find(name)) throw std::runtime_error("glm53 dense plan: missing " + name);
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
    add("token_embd.weight", S::Split::host, RAW, Component::embedding, -1);
    add("output.weight", ROWS, mat, Component::lm_head, -1);
    add("output_norm.weight", R, RAW, Component::norm, -1);
    for (int l = 0; l < c_.layers; ++l) {
      auto B = [&](const char *rest) { return block_name(l, rest); };
      add(B("attn_norm.weight"), R, RAW, Component::norm, l);
      add(B("ffn_norm.weight"), R, RAW, Component::norm, l);
      for (const char *hc : {"hc_attn_", "hc_ffn_"}) {
        const std::string h = hc;
        add(block_name(l, h + "fn.weight"), R, RAW, Component::hyper_connection, l);  // mhc.hpp reads it row-major
        add(block_name(l, h + "base.weight"), R, RAW, Component::hyper_connection, l);
        add(block_name(l, h + "scale.weight"), R, RAW, Component::hyper_connection, l);
      }
      if (c_.is_mla(l)) {
        const auto A = Component::attention;
        add(B("attn_q_a.weight"), R, mat, A, l);
        append({B("attn_kv_a_mqa.weight")});
        add(B("attn_q_a_norm.weight"), R, RAW, A, l);
        add(B("attn_kv_a_norm.weight"), R, RAW, A, l);
        add(B("attn_q_b.weight"), ROWS, mat, A, l);
        add(B("attn_k_b.weight"), ROWS, RAW, A, l);
        add(B("attn_v_b.weight"), ROWS, RAW, A, l);
        add(B("attn_output.weight"), COLS, mat, A, l);
        add(B("indexer.attn_q_b.weight"), R, BF, A, l);
        add(B("indexer.attn_k.weight"), R, BF, A, l);
        append({B("indexer_compressor_gate.weight"), B("indexer.proj.weight")});
        add(B("indexer.k_norm.weight"), R, RAW, A, l);
        add(B("indexer.k_norm.bias"), R, RAW, A, l);
        add(B("indexer_compressor_ape.weight"), R, RAW, A, l);
      } else {
        const auto LA = Component::linear_attention;
        add(B("attn_q.weight"), ROWS, mat, LA, l);
        append({B("attn_k.weight"), B("attn_v.weight")});
        add(B("attn_output.weight"), COLS, mat, LA, l);
        add(B("ssm_conv1d_q.weight"), ROWS, RAW, LA, l);
        add(B("ssm_conv1d_k.weight"), ROWS, RAW, LA, l);
        add(B("ssm_conv1d_v.weight"), ROWS, RAW, LA, l);
        add(B("ssm_f_a.weight"), R, BF, LA, l);
        append({B("ssm_g_a.weight")});
        add(B("ssm_f_b.weight"), ROWS, RAW, LA, l);  // kda.hpp: fb / gb raw row-major bf16 [width][rank]
        add(B("ssm_g_b.weight"), ROWS, RAW, LA, l);
        add(B("ssm_beta.weight"), ROWS, BF, LA, l);
        add(B("ssm_dt.bias"), ROWS, RAW, LA, l);
        add(B("ssm_a"), ROWS, RAW, LA, l);
        add(B("ssm_norm.weight"), R, RAW, LA, l);
      }
      if (c_.moe_slot(l) < 0) {
        add(B("ffn_gate.weight"), ROWS, mat, Component::dense_mlp, l);
        append({B("ffn_up.weight")});
        add(B("ffn_down.weight"), COLS, mat, Component::dense_mlp, l);
      } else {
        add(B("ffn_gate_inp.weight"), R, BF, Component::router, l);
        add(B("exp_probs_b.bias"), R, RAW, Component::router, l);
        add(B("ffn_gate_shexp.weight"), ROWS, mat, Component::shared_expert, l);
        append({B("ffn_up_shexp.weight")});
        add(B("ffn_down_shexp.weight"), COLS, mat, Component::shared_expert, l);
        out.back().row_scale_all = true;
      }
    }
    return out;
  }

  Config c_;
};

// ---------------------------------------------------------------- budget
// Per-card bytes: TP over the cards for the attention heads, the dense FFN and the vocab; the latent cache,
// the index rows, the router, the indexer and mHC on every card; the shared expert's inner columns split; every routed expert as one card blob
// per card (an expert is hot on both cards or cold on both).
model::Budget Glm53::budget(const model::Checkpoint &ck, const model::DeployParams &p) const {
  (void)ck;  // shapes from the config; expert bytes from the IQ layouts
  const int C = p.cards;
  if (C < 1 || c_.kda_heads % C || c_.mla_heads % C || c_.idx_heads < 1 || c_.inter % C || c_.vocab % C || c_.moe_inter % (256 * C))
    throw std::runtime_error("glm53 budget: the head / inner / vocab counts do not split over " + std::to_string(C) + " cards");
  if (p.dense_bytes != 1 && p.dense_bytes != 2) throw std::runtime_error("dense_bytes must be 1 or 2");
  if (p.kv_bytes != 2 || p.kv_v4)
    throw std::runtime_error("glm53 budget: XEN_MLA_INT8 picks the latent cache's format (int8 codes + fp16 scale, or bf16 with 0), not kv_bytes");
  if (p.kv_shard == model::DeployParams::KvShard::tokens) throw std::runtime_error("glm53 budget: every card holds every token's latent (no token split)");
  if (p.drafter) throw std::runtime_error("glm53 budget: the MTP block is not loaded in this build");

  const double Cd = C, db = p.dense_bytes;
  // int8 adds one fp32 scale per output row
  auto dense = [&](double rows, double cols, double split) { return rows * cols * db / split + (db == 1 ? rows / split * 4 : 0); };
  auto bf16 = [&](double rows, double cols, double split) { return rows * cols * 2 / split; };
  auto f32 = [&](double n, double split) { return n * 4 / split; };

  model::Budget b;
  auto row = [&](std::string name, double resident, double step, std::string note) { b.rows.push_back({std::move(name), resident, step, std::move(note)}); };
  const double H = c_.hidden;
  const int mla = c_.mla_layers(), kda = c_.kda_layers(), moe = c_.moe_layers(), dense_l = c_.dense_layers;

  if (p.embed_on_host) row("embedding", 0, 0, "host table (bf16 rows), a step gathers its rows over PCIe");
  else row("embedding", bf16(static_cast<double>(c_.vocab), H, 1), 0, "replicated bf16 table");
  {
    const double lm = dense(static_cast<double>(c_.vocab), H, Cd);
    row("lm_head", lm, lm, "vocab rows split");
  }
  {
    const double Q = c_.mla_q_width(), R = c_.q_rank, K = c_.latent, D = c_.qk_dim, IH = c_.idx_heads, ID = c_.idx_dim;
    const double per = dense(R + K, H, 1) + dense(Q, R, Cd) + 2 * bf16(c_.mla_heads * K, D, Cd) + dense(H, Q, Cd) + bf16(IH * ID, R, 1) +
                       bf16(2 * ID + IH, H, 1) + f32(R + K + 2 * ID + c_.idx_pool * ID, 1);
    row("attention (MLA + DSA) x" + std::to_string(mla), per * mla, per * mla, "q heads split; q_a | kv_a and the indexer replicated (indexer bf16); k_b / v_b bf16");
  }
  {
    const double W = c_.kda_width(), NH = c_.kda_heads, D = c_.kda_dim;
    const double per = dense(3 * W, H, Cd) + dense(H, W, Cd) + bf16(2 * D, H, 1) + bf16(NH, H, Cd) + 2 * bf16(W, D, Cd) +
                       f32(3 * W * c_.kda_taps + W + NH, Cd) + f32(D, 1);
    row("linear attention (KDA) x" + std::to_string(kda), per * kda, per * kda, "heads split; f_a | g_a replicated bf16; f_b, g_b, beta bf16");
  }
  {
    const double per = dense(2.0 * c_.inter, H, Cd) + dense(H, c_.inter, Cd);
    row("dense FFN x" + std::to_string(dense_l), per * dense_l, per * dense_l, "inner columns split");
  }
  {
    const double per = bf16(c_.experts, H, 1) + f32(c_.experts, 1);
    row("router x" + std::to_string(moe), per * moe, per * moe, "replicated, bf16 (routing must match on every card) + exp_probs_b");
  }
  {
    const double S = c_.shared_inter(), per = dense(2 * S, H, Cd) + dense(H, S, Cd);
    row("shared expert x" + std::to_string(moe), per * moe, per * moe, "inner columns split (each card holds and computes a fixed 1/cards)");
  }
  {
    const double per = 2 * (bf16(c_.hc_mixes(), c_.hc_width(), 1) + f32(c_.hc_mixes() + 3, 1));
    row("mHC x" + std::to_string(c_.layers), per * c_.layers, per * c_.layers, "replicated (each card runs every mixer)");
  }
  {
    const double norms = f32((2.0 * c_.layers + 1) * H, 1);
    row("norms", norms, norms, "replicated fp32");
  }

  // Latent cache: per MLA layer and token, the 512 latent values (int8 codes + one fp16 scale; bf16 with XEN_MLA_INT8=0)
  // and the indexer's pooled key (idx_dim bf16 values per idx_pool tokens), both on every card (each card attends with
  // its heads over all tokens and makes the same selection). The open pool's per-token key | gate rows (< idx_pool
  // tokens) are not counted.
  const bool lat_i8 = kernels::mla_int8();
  const double lat_tok = lat_i8 ? c_.latent + 2.0 : c_.latent * 2.0;
  const double kv_tok = mla * (lat_tok + c_.idx_dim * 2.0 / c_.idx_pool);
  b.kv_bytes_per_token = kv_tok;
  {
    const double ctx = static_cast<double>(p.context);
    const double tokens = p.kv_tokens > 0 ? static_cast<double>(p.kv_tokens) : ctx * p.seqs;
    const double attended = std::min(ctx, static_cast<double>(c_.idx_topk + c_.idx_pool - 1));
    const double step = mla * (attended * lat_tok + ctx / c_.idx_pool * c_.idx_dim * 2.0) * p.seqs;
    row("latent cache (" + std::to_string(p.context) + " x " + std::to_string(p.seqs) + " slot)", kv_tok * tokens, step,
        std::to_string(mla) + " MLA layers, " + (lat_i8 ? "int8 + fp16 scale" : "bf16") + ", every token on every card; a step reads <= " +
            std::to_string(static_cast<int>(attended)) +
            " tokens + all pooled keys");
  }
  {
    // KDA state per sequence: this card's heads' fp32 [dim][dim], plus the conv tails (taps - 1 inputs of this card's
    // q, k and v channels, counted as fp32). A step reads it and writes it back.
    const double state = kda * (static_cast<double>(c_.kda_heads) / Cd * c_.kda_dim * c_.kda_dim * 4 +
                                (c_.kda_taps - 1) * 3.0 * c_.kda_width() / Cd * 4);
    row("KDA state (" + std::to_string(p.seqs) + " slot)", state * p.seqs, state * p.seqs,
        std::to_string(kda) + " layers x " + std::to_string(c_.kda_heads / C) + " heads x " + std::to_string(c_.kda_dim) + "^2 fp32 + conv tails; read and written each step");
  }

  // Routed experts: one card blob per expert per card, types by layer from the UD-IQ2_XXS table.
  double expert_total = 0, blob_min = 0, blob_max = 0;
  for (int l = c_.dense_layers; l < c_.layers; ++l) {
    const auto [gu, dn] = ud_iq2_xxs_types(l);
    const double stride = static_cast<double>(kernels::iq_tp_layout(c_.hidden, c_.moe_inter, C, gu, dn).stride);
    expert_total += stride * c_.experts;
    blob_min = blob_min == 0 ? stride : std::min(blob_min, stride);
    blob_max = std::max(blob_max, stride);
  }
  b.experts_per_card = static_cast<int64_t>(moe) * c_.experts;
  b.expert_bytes = expert_total / static_cast<double>(b.experts_per_card);
  b.unique_experts = p.unique_experts > 0 ? p.unique_experts
                                          : c_.experts * (1.0 - std::pow(1.0 - static_cast<double>(c_.topk) / c_.experts, p.rows * p.seqs));
  b.expert_step_bytes = b.unique_experts * moe * b.expert_bytes;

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
    o << "expert card blobs " << static_cast<int64_t>(blob_min) << " .. " << static_cast<int64_t>(blob_max) << " B by layer (UD-IQ2_XXS types); "
      << "all experts " << static_cast<int64_t>(expert_total) << " B per card; the fit uses the mean";
    b.notes.push_back(o.str());
  }
  if (p.unique_experts <= 0)
    b.notes.push_back("unique experts per layer per step from independent routing (" + std::to_string(p.rows * p.seqs) +
                      " rows); real routing is correlated and touches fewer - pass a measured value to replace it");
  if (b.hot_experts_fit < b.experts_per_card)
    b.notes.push_back(std::to_string(b.experts_per_card - b.hot_experts_fit) + " experts stay cold (read from the GGUF page cache by the CPU pool)");
  b.notes.push_back("not modelled: activation scratch, recorded graphs, mailboxes (covered by the reserve)");
  return b;
}

}  // namespace

// The settings the glm53 runtime reads (serve.cpp refuses the rest it is given): the MoE cards (XEN_Q38_TP: 2 or 4),
// the expert tiers (CPU pool, hot ranking, exchange; --hot itself is refused), the step graphs and its MTP sidecar.
settings::Profile settings_profile(const ModelConfig *) {
  settings::Profile p;
  p.arch = "glm53";
  using C = settings::Capability;
  p.has = {C::moe_runtime_cards, C::expert_tiering, C::step_graphs};
  p.reads = {"XEN_MTP", "XEN_SPLIT_FLUSH"};
  p.setup_key = "XEN_Q38_TP";
  return p;
}

model::ArchEntry entry() {
  return {
      "glm53",
      "GLM-5.3-Flash (glm53): KDA + MLA/DSA hybrid, 288-expert sigmoid MoE (GGUF IQ experts in place), mHC residual",
      "GLM-5.3-Flash MoE",
      "glm53",
      [](const ModelConfig &mc) { return mc.model_type() == "glm53"; },
      [](const ModelConfig &mc) -> std::unique_ptr<model::Arch> { return std::make_unique<Glm53>(Config::parse(mc)); },
      settings_profile,
      "GLM-5.3-Flash MoE",
  };
}

}  // namespace xenithium::arch::glm53
