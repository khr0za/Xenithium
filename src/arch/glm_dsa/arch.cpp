#include "xenithium/arch/glm_dsa/arch.hpp"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <map>
#include <sstream>
#include <stdexcept>

#include "xenithium/kernels/moe/moe_iq.hpp"
#include "xenithium/load/dense_layout.hpp"
#include "xenithium/util/json.hpp"

namespace xenithium::arch::glm_dsa {

using model::Component;
using model::DType;
using model::ModelConfig;

namespace {

[[noreturn]] void invariant(const std::string &what) { throw std::runtime_error("glm_dsa config: " + what); }

int as_int(int64_t v, const char *key) {
  if (v < 0 || v > (1ll << 31) - 1) invariant(std::string(key) + " out of range");
  return static_cast<int>(v);
}

constexpr int kMaxExperts = 1024, kMaxTopk = 16;

// GLM-5.2 / GLM-5.3 default indexer schedule for 1M-context checkpoints when indexer_types is omitted:
// layers 0, 1, 2, 6, 10, ..., 74 are full indexer layers; the remaining layers share the prior full layer's top-k.
bool default_indexer_full(int layer, int64_t max_pos) {
  if (max_pos < 1048576) return true;
  return layer < 2 || (layer - 2) % 4 == 0;
}

kernels::IqType parse_iq_type(const std::string &name) {
  using kernels::IqType;
  if (name == "iq1_m") return IqType::iq1_m;
  if (name == "iq1_s") return IqType::iq1_s;
  if (name == "iq2_xxs") return IqType::iq2_xxs;
  if (name == "iq2_xs") return IqType::iq2_xs;
  if (name == "iq2_s") return IqType::iq2_s;
  if (name == "iq3_xxs") return IqType::iq3_xxs;
  if (name == "iq3_s") return IqType::iq3_s;
  if (name == "iq4_xs") return IqType::iq4_xs;
  if (name == "q4_k") return IqType::q4_k;
  if (name == "q6_k") return IqType::q6_k;
  throw std::runtime_error("glm_dsa: unsupported XIQ type '" + name + "'");
}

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

}  // namespace

std::string block_name(int layer, const std::string &rest) { return "blk." + std::to_string(layer) + "." + rest; }

int Config::full_indexer_layers() const { return static_cast<int>(std::count(indexer_full.begin(), indexer_full.end(), true)); }

MoeDims Config::moe_dims() const {
  MoeDims d;
  d.hidden = hidden;
  d.inter = moe_inter;
  d.experts = experts;
  d.topk = topk;
  d.shared_inter = shared_inter();
  d.route_scale = static_cast<float>(route_scale);
  d.route_floor = static_cast<float>(route_floor);
  d.act_clamp = 0.0f;  // glm-dsa uses unclamped SwiGLU
  d.route_bias = true;
  d.shared_gate = false;
  return d;
}

MlaDsaDims Config::mla_dims() const {
  return {hidden, heads, q_rank, latent, qk_dim, v_dim, rope_dims, idx_heads, idx_dim, idx_topk,
          static_cast<float>(rms_eps), static_cast<float>(idx_ln_eps), static_cast<float>(rope_base)};
}

Config Config::parse(const ModelConfig &mc) {
  if (mc.model_type() != "glm_dsa" && mc.model_type() != "glm-dsa")
    invariant("model_type '" + mc.model_type() + "' (want glm_dsa or glm-dsa)");
  return from_text(mc.text());
}

Config Config::from_text(const json::Value &t) {
  Config c;
  auto I = [&](const char *key) { return as_int(ModelConfig::need_int(t, key), key); };
  c.hidden = I("hidden_size");
  c.vocab = ModelConfig::need_int(t, "vocab_size");
  c.layers = I("num_hidden_layers");
  c.rms_eps = ModelConfig::need_num(t, "rms_norm_eps");
  // llama.cpp glm-dsa initializes only f_norm_rms_eps. LLM_NORM uses f_norm_eps, which remains zero.
  c.idx_ln_eps = ModelConfig::num_or(t, "layer_norm_eps", 0);
  c.dense_layers = I("first_k_dense_replace");
  c.inter = I("intermediate_size");
  c.experts = I("n_routed_experts");
  c.topk = I("num_experts_per_tok");
  c.moe_inter = I("moe_intermediate_size");
  c.shared_experts = I("n_shared_experts");
  c.route_scale = ModelConfig::need_num(t, "routed_scaling_factor");
  c.route_floor = ModelConfig::num_or(t, "router_norm_floor", 6.103515625e-5);
  c.heads = I("num_attention_heads");
  c.q_rank = I("q_lora_rank");
  c.latent = I("kv_lora_rank");
  c.qk_dim = I("qk_head_dim");
  c.v_dim = static_cast<int>(ModelConfig::int_or(t, "v_head_dim", c.qk_dim));
  c.rope_dims = I("rope_dims");
  c.rope_base = ModelConfig::need_num(t, "rope_base");
  c.max_position_embeddings = ModelConfig::int_or(t, "max_position_embeddings", 1048576);
  c.idx_heads = I("index_n_heads");
  c.idx_dim = I("index_head_dim");
  c.idx_topk = I("index_topk");
  c.bos = ModelConfig::need_int(t, "bos_token_id");
  c.eos = ModelConfig::need_int(t, "eos_token_id");
  c.eot = ModelConfig::int_or(t, "eot_token_id", -1);
  c.eom = ModelConfig::int_or(t, "eom_token_id", -1);

  if (const json::Value *it = t.get("indexer_types")) {
    if (!it->is_array()) invariant("indexer_types must be an array");
    if (static_cast<int>(it->arr.size()) != c.layers)
      invariant("indexer_types length " + std::to_string(it->arr.size()) + " differs from num_hidden_layers " + std::to_string(c.layers));
    c.indexer_full.reserve(static_cast<size_t>(c.layers));
    for (const json::Value &v : it->arr) {
      if (v.is_bool()) c.indexer_full.push_back(v.b);
      else if (v.is_number() && (v.num == 0 || v.num == 1)) c.indexer_full.push_back(v.num != 0);
      else invariant("indexer_types entries must be boolean or 0/1");
    }
  } else {
    c.indexer_full.resize(static_cast<size_t>(c.layers));
    for (int l = 0; l < c.layers; ++l) c.indexer_full[static_cast<size_t>(l)] = default_indexer_full(l, c.max_position_embeddings);
  }

  // ---- invariants ----
  if (c.layers < 1) invariant("num_hidden_layers must be >= 1");
  if (!c.indexer_full[0]) invariant("layer 0 must be a full indexer layer");
  if (c.dense_layers < 0 || c.dense_layers >= c.layers) invariant("first_k_dense_replace out of range");
  if (c.hidden <= 0 || c.hidden % 256) invariant("hidden_size " + std::to_string(c.hidden) + " must be a multiple of 256");
  if (c.vocab <= 0 || c.vocab % 16) invariant("vocab_size " + std::to_string(c.vocab) + " must be a positive multiple of 16");
  if (!(c.rms_eps > 0) || !(c.idx_ln_eps >= 0)) invariant("rms_norm_eps must be positive and layer_norm_eps nonnegative");
  if (c.dense_layers > 0 && (c.inter <= 0 || c.inter % 128)) invariant("intermediate_size must be a multiple of 128");
  if (c.moe_inter <= 0 || c.moe_inter % 256) invariant("moe_intermediate_size must be a multiple of 256");
  if (c.experts < 1 || c.experts > kMaxExperts) invariant("n_routed_experts out of range 1..1024");
  if (c.topk < 1 || c.topk > kMaxTopk || c.topk > c.experts) invariant("num_experts_per_tok out of range");
  if (c.shared_experts != 1) invariant("n_shared_experts must be 1");
  if (!(c.route_scale > 0) || !(c.route_floor > 0)) invariant("router scale and floor must be > 0");
  if (c.heads < 8 || c.heads % 8) invariant("num_attention_heads must be a positive multiple of 8");
  if (c.q_rank <= 0 || c.q_rank % 16) invariant("q_lora_rank must be a multiple of 16");
  if (c.latent != 512 || c.qk_dim != 256 || c.v_dim != 256 || c.rope_dims != 64)
    invariant("the MLA kernel requires KV rank 512, QK and V widths 256, and 64 RoPE dimensions");
  if (!(c.rope_base > 0)) invariant("rope_base must be > 0");
  if (c.idx_heads != 32 || c.idx_dim != 128 || c.idx_topk < 1 || c.idx_topk > 2048)
    invariant("the indexer requires 32 heads of width 128 and top-k in 1..2048");
  if (c.bos < 0 || c.bos >= c.vocab || c.eos < 0 || c.eos >= c.vocab) invariant("bos_token_id / eos_token_id outside vocab");
  return c;
}

Config Config::truncated(int n) const {
  if (n < 1 || n > layers) throw std::invalid_argument("glm_dsa truncated: layers must be in 1.." + std::to_string(layers));
  Config c = *this;
  c.layers = n;
  c.dense_layers = std::min(c.dense_layers, n);
  c.indexer_full.resize(static_cast<size_t>(n));
  return c;
}

int64_t slot_state_bytes(const Config &c, int64_t context) {
  // Per layer: MLA cache holds [context][latent + rope_dims] bf16 (576 x 2 = 1152 B/token).
  // Per full indexer layer: indexer cache holds [context][idx_dim] bf16 (128 x 2 = 256 B/token).
  const int64_t mla_bytes = static_cast<int64_t>(c.layers) * context * c.kv_a_width() * 2;
  const int64_t idx_bytes = static_cast<int64_t>(c.full_indexer_layers()) * context * c.idx_dim * 2;
  return mla_bytes + idx_bytes;
}

std::vector<LayerTypes> read_layer_types(const std::string &dir, int moe_layers) {
  const std::string path = dir + "/" + kXiqManifest;
  json::Value root;
  std::string err;
  if (!json::parse(model::read_text_file(path), root, &err) || !root.is_object())
    throw std::runtime_error(path + ": invalid JSON (" + err + ")");
  const json::Value *arr = root.get("layers");
  if (!arr || !arr->is_array() || static_cast<int>(arr->arr.size()) < moe_layers)
    throw std::runtime_error(path + ": missing or short 'layers' array");
  std::vector<LayerTypes> out(static_cast<size_t>(moe_layers));
  for (int m = 0; m < moe_layers; ++m) {
    const json::Value &e = arr->arr[static_cast<size_t>(m)];
    const json::Value *gu = e.get("gu"), *dn = e.get("dn");
    if (!gu || !gu->is_string() || !dn || !dn->is_string())
      throw std::runtime_error(path + ": layer " + std::to_string(m) + " missing gu/dn");
    out[static_cast<size_t>(m)] = {gu->str, dn->str};
  }
  return out;
}

int64_t expert_bytes_per_card(const Config &c, const std::string &dir, int cards) {
  if (c.moe_layers() == 0) return 0;
  if (!kernels::iq_tp_split_ok(c.moe_inter, cards)) invariant("expert width does not split over the cards");
  int64_t bytes = 0;
  for (const auto &t : read_layer_types(dir, c.moe_layers())) {
    const auto layout = kernels::iq_tp_layout(c.hidden, c.moe_inter, cards, parse_iq_type(t.gu), parse_iq_type(t.dn));
    bytes += static_cast<int64_t>(layout.stride) * c.experts;
  }
  return bytes;
}

namespace {

void check_split(const Config &c, int cards) {
  if (cards != 2 && cards != 4 && cards != 8) invariant("TP must be 2, 4 or 8");
  if (c.heads % (8 * cards) || c.inter % (16 * cards) || c.vocab % (16 * cards) || !kernels::iq_tp_split_ok(c.moe_inter, cards))
    invariant("each rank needs whole groups of 8 heads and complete FFN, vocabulary and expert tiles");
}

}  // namespace

std::vector<model::DenseSpec> dense_plan(const Config &c, const model::Checkpoint &ck, const model::DeployParams &p) {
  check_split(c, p.cards);
  using S = model::DenseSpec;
  std::vector<S> out;
  const S::Store mat = p.dense_bytes == 1 ? S::Store::i8 : S::Store::bf16;
  auto need = [&](const std::string &name) {
    if (!ck.find(name)) throw std::runtime_error("glm_dsa dense plan: missing " + name);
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
  add("token_embd.weight", p.embed_on_host ? S::Split::host : R, RAW, Component::embedding, -1);
  add("output.weight", ROWS, mat, Component::lm_head, -1);
  add("output_norm.weight", R, RAW, Component::norm, -1);
  for (int l = 0; l < c.layers; ++l) {
    auto B = [&](const char *rest) { return block_name(l, rest); };
    add(B("attn_norm.weight"), R, RAW, Component::norm, l);
    add(B("ffn_norm.weight"), R, RAW, Component::norm, l);

    // MLA + DSA attention (every trunk layer)
    const auto A = Component::attention;
    add(B("attn_q_a.weight"), R, mat, A, l);
    append({B("attn_kv_a_mqa.weight")});
    add(B("attn_q_a_norm.weight"), R, RAW, A, l);
    add(B("attn_kv_a_norm.weight"), R, RAW, A, l);
    add(B("attn_q_b.weight"), ROWS, mat, A, l);
    add(B("attn_k_b.weight"), ROWS, RAW, A, l);
    add(B("attn_v_b.weight"), ROWS, RAW, A, l);
    add(B("attn_output.weight"), COLS, mat, A, l);
    if (c.is_indexer_full(l)) {
      add(B("indexer.attn_q_b.weight"), R, BF, A, l);
      add(B("indexer.attn_k.weight"), R, BF, A, l);
      append({B("indexer.proj.weight")});
      add(B("indexer.k_norm.weight"), R, RAW, A, l);
      add(B("indexer.k_norm.bias"), R, RAW, A, l);
    }

    if (c.moe_slot(l) < 0) {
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

namespace {

class GlmDsa final : public model::Arch {
 public:
  explicit GlmDsa(Config c) : c_(std::move(c)) {}

  std::string_view id() const override { return "glm_dsa"; }

  std::string describe() const override {
    std::ostringstream o;
    o << "glm_dsa (GLM-5.3): " << c_.layers << " trunk layers, hidden " << c_.hidden << ", vocab " << c_.vocab
      << ", plain RMSNorm residual (eps " << c_.rms_eps << ")\n"
      << "  MLA + DSA: " << c_.heads << " heads (qk_nope " << c_.qk_nope() << " + rope " << c_.rope_dims << " = " << c_.qk_dim
      << ", v " << c_.v_dim << "), q_rank " << c_.q_rank << ", kv_rank " << c_.latent << ", RoPE base " << c_.rope_base
      << "; indexer " << c_.idx_heads << " x " << c_.idx_dim << " top-" << c_.idx_topk << " (" << c_.full_indexer_layers()
      << " full layers, " << (c_.layers - c_.full_indexer_layers()) << " shared)\n"
      << "  FFN: layers 0-" << (c_.dense_layers - 1) << " dense SwiGLU inner " << c_.inter << "; layers " << c_.dense_layers
      << "-" << (c_.layers - 1) << " MoE " << c_.experts << " experts top-" << c_.topk << ", inner " << c_.moe_inter
      << ", " << c_.shared_experts << " shared (no gate); sigmoid router + bias, weight x " << c_.route_scale
      << "; experts GGUF IQ in place (" << kXiqManifest << "); MTP block not loaded";
    return o.str();
  }

  std::vector<Want> block_tensors(int l) const {
    const auto A = Component::attention;
    const DType bf = DType::bf16, f32 = DType::f32;
    const int64_t H = c_.hidden, R = c_.q_rank, K = c_.latent, DN = c_.qk_nope(), DV = c_.v_dim;
    const int64_t Q = c_.q_width(), V = c_.v_width(), KVA = c_.kv_a_width();
    const int64_t IH = c_.idx_heads, ID = c_.idx_dim;
    std::vector<Want> w = {
        {"attn_norm.weight", Component::norm, f32, {H}},
        {"ffn_norm.weight", Component::norm, f32, {H}},
        {"attn_q_a.weight", A, bf, {R, H}},
        {"attn_q_a_norm.weight", A, f32, {R}},
        {"attn_q_b.weight", A, bf, {Q, R}},
        {"attn_kv_a_mqa.weight", A, bf, {KVA, H}},
        {"attn_kv_a_norm.weight", A, f32, {K}},
        {"attn_k_b.weight", A, bf, {c_.heads, K, DN}},
        {"attn_v_b.weight", A, bf, {c_.heads, DV, K}},
        {"attn_output.weight", A, bf, {H, V}},
        {"indexer.attn_q_b.weight", A, bf, {IH * ID, R}},
        {"indexer.attn_k.weight", A, bf, {ID, H}},
        {"indexer.k_norm.weight", A, f32, {ID}},
        {"indexer.k_norm.bias", A, f32, {ID}},
        {"indexer.proj.weight", A, bf, {IH, H}},
    };
    if (c_.moe_slot(l) < 0) {
      w.push_back({"ffn_gate.weight", Component::dense_mlp, bf, {c_.inter, H}});
      w.push_back({"ffn_up.weight", Component::dense_mlp, bf, {c_.inter, H}});
      w.push_back({"ffn_down.weight", Component::dense_mlp, bf, {H, c_.inter}});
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
    if (l >= c_.layers) return {Component::mtp, -1, -1};
    if (c_.moe_slot(l) >= 0 && is_expert_rest(s)) return {Component::routed_experts, l, -1};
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
        bad.push_back(name + ": " + t->dtype_str + " " + fmt_shape(t->shape) + ", want " + std::string(model::dtype_name(w.dtype)) +
                      " " + fmt_shape(w.shape));
    };
    for (const Want &g : global_tensors()) want(g.rest, g);
    for (int l = 0; l < c_.layers; ++l)
      for (const Want &w : block_tensors(l)) {
        // Shared indexer layers do not require indexer tensors if omitted by a pruned pack.
        if (!c_.is_indexer_full(l) && w.rest.rfind("indexer.", 0) == 0 && !ck.find(block_name(l, w.rest))) continue;
        want(block_name(l, w.rest), w);
      }

    namespace fs = std::filesystem;
    const fs::path xiq = fs::path(ck.dir()) / kXiqManifest;
    if (!fs::exists(xiq)) {
      bad.push_back("missing " + std::string(kXiqManifest) + " (run xenithium-bake gguf-pack-glmdsa)");
    } else {
      json::Value root;
      std::string err;
      if (!json::parse(model::read_text_file(xiq.string()), root, &err) || !root.is_object()) {
        bad.push_back(std::string(kXiqManifest) + ": not a JSON object (" + err + ")");
      } else {
        const std::pair<const char *, int64_t> keys[] = {
            {"hidden", c_.hidden}, {"inter", c_.moe_inter}, {"experts", c_.experts}, {"topk", c_.topk}, {"first_layer", c_.dense_layers}};
        for (const auto &[key, v] : keys) {
          const json::Value *x = root.get(key);
          if (!x || !x->is_number() || !x->is_int()) bad.push_back(std::string(kXiqManifest) + ": key '" + key + "' missing");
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
      if (experts) warnings->push_back(std::to_string(experts) + " routed-expert tensors in safetensors: ignored (read from " + kXiqManifest + ")");
    }
    for (const auto &kv : other_names) bad.push_back("unclassified tensor " + kv.first);
    if (other > other_names.size()) bad.push_back("... " + std::to_string(other - other_names.size()) + " more unclassified");
    return bad;
  }

  model::Budget budget(const model::Checkpoint &ck, const model::DeployParams &p) const override {
    const int C = p.cards;
    if (p.kv_bytes != 2 || p.kv_v4) throw std::runtime_error("glm_dsa budget: KV cache must use bf16");
    if (p.dense_bytes != 1 && p.dense_bytes != 2) throw std::runtime_error("dense_bytes must be 1 or 2");
    if (p.drafter) throw std::runtime_error("glm_dsa budget: MTP block is not loaded in this build");

    if (p.kv_shard == model::DeployParams::KvShard::tokens)
      throw std::runtime_error("glm_dsa budget: each rank holds every token's latent");
    model::Budget b;
    const int L = c_.layers, M = c_.moe_layers(), FI = c_.full_indexer_layers();
    // The loader aligns data and int8 scales separately. In a column split each rank needs all row scales.
    const auto plan = dense_plan(ck, p);
    std::map<Component, model::BudgetRow> weights;
    for (const auto &s : load::dense_slices(ck, plan, C)) {
      if (s.card != 0) continue;
      const auto &sp = plan[s.spec];
      auto &r = weights[sp.comp];
      r.name = model::component_name(sp.comp);
      if (sp.split == model::DenseSpec::Split::host) {
        r.note = "host embedding table";
        continue;
      }
      r.resident_bytes += static_cast<double>(s.bytes);
      r.step_bytes += sp.comp == Component::embedding ? 2.0 * c_.hidden * p.seqs : static_cast<double>(s.payload);
    }
    for (auto &[_, r] : weights) b.rows.push_back(std::move(r));

    const double kv_tok = static_cast<double>(slot_state_bytes(c_, 1));
    b.kv_bytes_per_token = kv_tok;
    {
      const double ctx = static_cast<double>(p.context);
      // Each slot has its own 64-token-aligned cache. There is no shared token pool.
      const double tokens = std::max(1.0, std::ceil(ctx / 64)) * 64 * p.seqs;
      const double attended = std::min(ctx, static_cast<double>(c_.idx_topk));
      const double step = (L * attended * c_.kv_a_width() * 2.0 + FI * ctx * c_.idx_dim * 2.0) * p.seqs;
      b.rows.push_back({"MLA + DSA cache (" + std::to_string(p.context) + " x " + std::to_string(p.seqs) + " slot)", kv_tok * tokens, step,
          std::to_string(L) + " MLA bf16 caches + " + std::to_string(FI) + " full indexer bf16 caches"});
    }

    const double expert_total = static_cast<double>(expert_bytes_per_card(c_, ck.dir(), C));
    b.experts_per_card = static_cast<int64_t>(M) * c_.experts;
    b.expert_bytes = expert_total / static_cast<double>(b.experts_per_card);
    b.unique_experts = p.unique_experts > 0
                           ? p.unique_experts
                           : c_.experts * (1.0 - std::pow(1.0 - static_cast<double>(c_.topk) / c_.experts, p.rows * p.seqs));
    b.expert_step_bytes = b.unique_experts * M * b.expert_bytes;

    double resident = 0, step = 0;
    for (const auto &r : b.rows) resident += r.resident_bytes, step += r.step_bytes;
    b.resident_non_expert = resident;
    const double room = p.vram_gib * (1ull << 30) - p.reserve_gib * (1ull << 30) - resident;
    b.hot_experts_fit = room <= 0 ? 0 : std::min<int64_t>(b.experts_per_card, static_cast<int64_t>(room / b.expert_bytes));
    b.floor_ms = (step + b.expert_step_bytes) / (p.bandwidth_gbs * 1e9) * 1e3;
    return b;
  }

  std::vector<model::DenseSpec> dense_plan(const model::Checkpoint &ck, const model::DeployParams &p) const override {
    return glm_dsa::dense_plan(c_, ck, p);
  }

  Config c_;
};

settings::Profile settings_profile(const ModelConfig *) {
  settings::Profile p;
  p.arch = "glm_dsa";
  using C = settings::Capability;
  p.has = {C::moe_runtime_cards, C::step_graphs};
  p.narrow = {{.key = "XEN_SLOTS", .lo = 1, .hi = 16},
              {.key = "XEN_STEP_ROWS", .hi = 32},
              {.key = "XEN_Q38_TP", .without = {"1"}, .why = "glm_dsa requires TP2, TP4 or TP8"}};
  p.refuses_unread = {{.key = "XEN_MOE_CPU", .why = "glm_dsa keeps all experts in VRAM"}};
  p.setup_key = "XEN_Q38_TP";
  return p;
}

}  // namespace

model::ArchEntry entry() {
  return {
      "glm_dsa",
      "GLM-5.3 (glm_dsa): 78-layer MLA + DSA lightning indexer, 256-expert sigmoid MoE (GGUF XIQ experts), plain residual",
      "GLM-5.3 744B MoE",
      "glm_dsa",
      [](const ModelConfig &mc) { return mc.model_type() == "glm_dsa" || mc.model_type() == "glm-dsa"; },
      [](const ModelConfig &mc) -> std::unique_ptr<model::Arch> { return std::make_unique<GlmDsa>(Config::parse(mc)); },
      settings_profile,
      "GLM-5.3 744B MoE",
  };
}

}  // namespace xenithium::arch::glm_dsa
