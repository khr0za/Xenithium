#include "xenithium/arch/nemochonk/arch.hpp"
#include "xenithium/arch/nemochonk/settings.hpp"

#include <sstream>
#include <stdexcept>

namespace xenithium::arch::nemochonk {

using model::Component;
using model::ModelConfig;

namespace {

[[noreturn]] void bad(const std::string &what) { throw std::runtime_error("nemochonk config: " + what); }

int as_int(int64_t v, const char *key) {
  if (v < 0 || v > (1ll << 31) - 1) bad(std::string(key) + " out of range");
  return static_cast<int>(v);
}

std::vector<std::string> split_csv(const std::string &s) {
  std::vector<std::string> out;
  size_t start = 0;
  while (start <= s.size()) {
    size_t pos = s.find(',', start);
    if (pos == std::string::npos) {
      out.push_back(s.substr(start));
      break;
    }
    out.push_back(s.substr(start, pos - start));
    start = pos + 1;
  }
  return out;
}

}  // namespace

bool Config::is_nemochonk(const ModelConfig &mc) {
  const json::Value &r = mc.root();
  return r.get_string("hybrid_layer_pattern") != nullptr &&
         r.get_object("gdp") != nullptr &&
         r.get_object("residual") != nullptr &&
         r.get_object("moe") != nullptr;
}

Config Config::parse(const ModelConfig &mc) {
  const json::Value &r = mc.root();
  Config c;
  c.hidden = as_int(ModelConfig::need_int(r, "dim"), "dim");
  c.n_sublayers = as_int(ModelConfig::need_int(r, "n_layers"), "n_layers");
  c.head_dim = as_int(ModelConfig::need_int(r, "head_dim"), "head_dim");
  c.dense_inter = as_int(ModelConfig::need_int(r, "hidden_dim"), "hidden_dim");
  c.q_heads = as_int(ModelConfig::need_int(r, "n_heads"), "n_heads");
  c.kv_heads = as_int(ModelConfig::need_int(r, "n_kv_heads"), "n_kv_heads");
  c.norm_eps = ModelConfig::num_or(r, "norm_eps", 1e-5);
  c.vocab = ModelConfig::need_int(r, "vocab_size");
  c.max_positions = ModelConfig::int_or(r, "max_position_embeddings", 1048576);
  c.tied_embeddings = r.get("tied_embeddings") && r.get("tied_embeddings")->is_bool() && r.get("tied_embeddings")->b;
  c.clamp_scale = ModelConfig::num_or(r, "squared_relu_tanh_clamp_scale", 16.0);
  c.hybrid_pattern = ModelConfig::need_str(r, "hybrid_layer_pattern");
  if (static_cast<int>(c.hybrid_pattern.size()) != c.n_sublayers)
    bad("hybrid_layer_pattern length != n_layers");

  if (const json::Value *res = r.get_object("residual")) {
    if (const json::Value *wr = res->get_object("wide_residual")) {
      c.num_residuals = as_int(ModelConfig::int_or(*wr, "num_residuals", 3), "num_residuals");
      if (const json::Value *ret = wr->get_object("retention"))
        c.max_forget = ModelConfig::num_or(*ret, "max_forget", 0.1);
    }
  }
  if (const json::Value *gdp = r.get_object("gdp")) {
    c.gdp_qk_heads = as_int(ModelConfig::int_or(*gdp, "n_qk_heads", 24), "gdp.n_qk_heads");
    c.gdp_v_heads = as_int(ModelConfig::int_or(*gdp, "n_v_heads", 24), "gdp.n_v_heads");
    c.gdp_qk_dim = as_int(ModelConfig::int_or(*gdp, "qk_head_dim", 128), "gdp.qk_head_dim");
    c.gdp_v_dim = as_int(ModelConfig::int_or(*gdp, "v_head_dim", 64), "gdp.v_head_dim");
    c.gdp_conv_kernel = as_int(ModelConfig::int_or(*gdp, "conv_kernel_size", 4), "gdp.conv_kernel_size");
    c.gdp_householder = as_int(ModelConfig::int_or(*gdp, "num_householder", 3), "gdp.num_householder");
  }
  std::vector<std::string> dsa_sharing;
  if (const json::Value *dsa = r.get_object("dsa")) {
    c.dsa_topk = as_int(ModelConfig::int_or(*dsa, "topk", 2048), "dsa.topk");
    c.dsa_idx_heads = as_int(ModelConfig::int_or(*dsa, "n_heads", 4), "dsa.n_heads");
    c.dsa_idx_dim = as_int(ModelConfig::int_or(*dsa, "head_dim", 128), "dsa.head_dim");
    c.dsa_norm_eps = ModelConfig::num_or(*dsa, "norm_eps", 1e-6);
    if (const std::string *sh = dsa->get_string("sharing")) dsa_sharing = split_csv(*sh);
  }
  if (const json::Value *moe = r.get_object("moe")) {
    c.num_experts = as_int(ModelConfig::int_or(*moe, "num_experts", 512), "moe.num_experts");
    c.topk = as_int(ModelConfig::int_or(*moe, "num_experts_per_tok", 10), "moe.num_experts_per_tok");
    c.routed_scale = ModelConfig::num_or(*moe, "routed_scale", 3.16);
    c.moe_inter = as_int(ModelConfig::int_or(*moe, "expert_hidden_dim", 4096), "moe.expert_hidden_dim");
    const int n_sh = as_int(ModelConfig::int_or(*moe, "num_shared_experts", 1), "moe.num_shared_experts");
    c.shared_inter = c.moe_inter * n_sh;
    c.latent_dim = as_int(ModelConfig::int_or(*moe, "expert_latent_dim", 768), "moe.expert_latent_dim");
    c.router_bias_score = ModelConfig::str_or(*moe, "router_bias_space", "score") == "score";
  }
  if (const json::Value *mtp = r.get_object("mtp")) {
    const int n_mtp = as_int(ModelConfig::int_or(*mtp, "n_layers", 0), "mtp.n_layers");
    c.has_mtp = (n_mtp > 0);
    c.mtp_depth = std::clamp(as_int(ModelConfig::int_or(*mtp, "depth", 3), "mtp.depth"), 1, 8);
  }

  // Parse hybrid_layer_pattern into fused blocks:
  // Each 'M' (GDP) or '*' (DSA MQA) starts a new block.
  // An immediately following '-' (dense FFN, stored at sublayer+1) or 'E' (shortcut MoE, fused into mixer sublayer)
  // attaches to the preceding mixer's block.
  c.blocks.clear();
  for (int i = 0; i < c.n_sublayers; ++i) {
    const char ch = c.hybrid_pattern[static_cast<size_t>(i)];
    if (ch == 'M' || ch == '*') {
      BlockSpec b;
      b.block_idx = static_cast<int>(c.blocks.size());
      b.mixer_sublayer = i;
      b.is_linear = (ch == 'M');
      if (b.is_linear) {
        b.linear_idx = c.n_linear++;
      } else {
        b.attn_idx = c.n_attn++;
        if (i < static_cast<int>(dsa_sharing.size())) {
          b.has_indexer = (dsa_sharing[static_cast<size_t>(i)] == "full");
        } else {
          b.has_indexer = true;
        }
      }
      c.blocks.push_back(b);
    } else if (ch == '-' || ch == 'E') {
      if (c.blocks.empty() || c.blocks.back().has_ffn)
        bad("unexpected FFN symbol in hybrid_layer_pattern at index " + std::to_string(i));
      BlockSpec &b = c.blocks.back();
      b.has_ffn = true;
      b.is_moe = (ch == 'E');
      if (b.is_moe) {
        b.ffn_sublayer = b.mixer_sublayer;  // Shortcut MoE tensors live at the mixer's sublayer index
        b.moe_idx = c.n_moe++;
      } else {
        b.ffn_sublayer = i;  // Dense FFN tensors live at their own sublayer index
        c.n_dense_ffn++;
      }
    } else {
      bad(std::string("unknown symbol '") + ch + "' in hybrid_layer_pattern");
    }
  }
  return c;
}

namespace {

class NemoChonkArch final : public model::Arch {
 public:
  explicit NemoChonkArch(Config cfg) : cfg_(std::move(cfg)) {}

  std::string_view id() const override { return "nemochonk"; }
  std::string_view chat_format() const override { return "nemochonk"; }

  std::string describe() const override {
    std::ostringstream ss;
    ss << "Mistral 5 NemoChonk-Nano (dim=" << cfg_.hidden
       << ", blocks=" << cfg_.blocks.size()
       << " [GDP=" << cfg_.n_linear << ", DSA=" << cfg_.n_attn
       << ", MoE=" << cfg_.n_moe << ", DenseFFN=" << cfg_.n_dense_ffn << "]"
       << ", experts=" << cfg_.num_experts << " top-" << cfg_.topk
       << " latent=" << cfg_.latent_dim << " inter=" << cfg_.moe_inter
       << " MXFP4, vocab=" << cfg_.vocab << ")";
    return ss.str();
  }

  model::TensorRole classify(std::string_view name) const override {
    if (name == "tok_embeddings.weight") return {Component::embedding, -1, -1};
    if (name == "output.weight") return {Component::lm_head, -1, -1};
    if (name == "norm.weight" || name == "wide_residual_readout.read_logit") return {Component::norm, -1, -1};
    if (name.starts_with("mtp_")) return {Component::mtp, -1, -1};
    if (name.starts_with("vision_encoder.") || name.starts_with("patch_merger.") ||
        name.starts_with("pre_mm_projector_norm.") || name.starts_with("vision_language_adapter."))
      return {Component::vision, -1, -1};
    if (name.starts_with("layers.")) {
      const size_t dot = name.find('.', 7);
      const int layer = dot != std::string_view::npos ? std::atoi(std::string(name.substr(7, dot - 7)).c_str()) : -1;
      const std::string_view rest = dot != std::string_view::npos ? name.substr(dot + 1) : std::string_view{};
      if (rest.starts_with("experts.")) return {Component::routed_experts, layer, -1};
      if (rest.starts_with("shared_experts.")) return {Component::shared_expert, layer, -1};
      if (rest.starts_with("gate.") || rest == "router_biases") return {Component::router, layer, -1};
      if (rest.starts_with("ffn.ffn.")) return {Component::dense_mlp, layer, -1};
      if (rest.find("_connection.") != std::string_view::npos || rest.find("_reader.") != std::string_view::npos)
        return {Component::hyper_connection, layer, -1};
      if (rest.starts_with("attention.indexer.") || rest.starts_with("attention.")) {
        if (rest.find("conv1d") != std::string_view::npos || rest.find("decay") != std::string_view::npos ||
            rest.find("w_beta") != std::string_view::npos || rest.find("wo_gate") != std::string_view::npos)
          return {Component::linear_attention, layer, -1};
        return {Component::attention, layer, -1};
      }
      if (rest.find("norm") != std::string_view::npos) return {Component::norm, layer, -1};
      return {Component::other, layer, -1};
    }
    return {Component::other, -1, -1};
  }

  std::vector<std::string> validate(const model::Checkpoint &ck, std::vector<std::string> *) const override {
    std::vector<std::string> errs;
    auto need = [&](const std::string &name) {
      if (!ck.find(name)) errs.push_back("missing tensor: " + name);
    };
    need("tok_embeddings.weight");
    need("output.weight");
    need("norm.weight");
    need("wide_residual_readout.read_logit");
    for (const BlockSpec &b : cfg_.blocks) {
      const std::string mp = "layers." + std::to_string(b.mixer_sublayer) + ".";
      need(mp + "attention_norm.weight");
      need(mp + "attention.wq.weight");
      need(mp + "attention.wo.weight");
      if (b.has_ffn && b.is_moe) {
        need(mp + "gate.weight");
        need(mp + "experts.0.w1.weight");
        need(mp + "experts.0.w1.weight_scale");
      } else if (b.has_ffn) {
        const std::string fp = "layers." + std::to_string(b.ffn_sublayer) + ".";
        need(fp + "ffn.ffn.w1.weight");
        need(fp + "ffn.ffn.w2.weight");
      }
    }
    return errs;
  }

  model::Budget budget(const model::Checkpoint &, const model::DeployParams &p) const override {
    model::Budget b;
    const int cards = std::max(1, p.cards);
    // MXFP4 routed expert bytes per card (TP split along intermediate dim):
    const double expert_bytes =
        static_cast<double>(cfg_.moe_inter / cards) * (cfg_.latent_dim / 2 + cfg_.latent_dim / 32) +
        static_cast<double>(cfg_.latent_dim) * ((cfg_.moe_inter / cards) / 2 + (cfg_.moe_inter / cards) / 32);
    b.expert_bytes = expert_bytes;
    b.experts_per_card = static_cast<int64_t>(cfg_.n_moe) * cfg_.num_experts;
    b.unique_experts = cfg_.topk;
    b.expert_step_bytes = static_cast<double>(cfg_.n_moe) * cfg_.topk * expert_bytes;
    // DSA KV cache (1 KV head replicated, head_dim 256, K+V + indexer K 128) across 8 DSA layers:
    // INT8 (+3 fp32 scales/tok) = 5,216 B/tok (~5.1 KiB/tok); BF16 = 10,240 B/tok (10.0 KiB/tok).
    const bool kv_i8 = (p.kv_bytes <= 1);
    b.kv_bytes_per_token = static_cast<double>(cfg_.n_attn) *
                           (kv_i8 ? static_cast<double>(2 * cfg_.head_dim + cfg_.dsa_idx_dim + 12)
                                  : static_cast<double>(2 * cfg_.head_dim + cfg_.dsa_idx_dim) * 2.0);
    // Non-expert dense trunk + lm_head per card (~2.09 GiB in INT8 or ~4.10 GiB in BF16 on TP=2) + KV:
    const bool i8 = (p.dense_bytes <= 1);
    const double dense_bytes = (i8 ? 2.09 : 4.10) * 1073741824.0 * (2.0 / cards);
    const int64_t kv_toks = p.kv_tokens > 0 ? p.kv_tokens : p.context * p.seqs;
    b.resident_non_expert = dense_bytes + static_cast<double>(kv_toks) * b.kv_bytes_per_token;
    b.rows.push_back({i8 ? "dense_i8" : "dense_bf16", dense_bytes, dense_bytes,
                      i8 ? "TP-sharded per-row INT8 trunk + lm_head (BF16 router/decay)"
                         : "TP-sharded BF16 trunk + lm_head"});
    b.rows.push_back({"kv_and_indexer", static_cast<double>(kv_toks) * b.kv_bytes_per_token, 0,
                      kv_i8 ? "INT8 DSA KV + indexer K (+fp32 per-token scales)" : "BF16 DSA KV + indexer K"});
    const double avail = (p.vram_gib - p.reserve_gib) * 1073741824.0 - b.resident_non_expert;
    b.hot_experts_fit = avail > 0 ? std::min<int64_t>(b.experts_per_card, static_cast<int64_t>(avail / expert_bytes)) : 0;
    const double step_bytes = dense_bytes + b.expert_step_bytes;
    b.floor_ms = p.bandwidth_gbs > 0 ? (step_bytes / (p.bandwidth_gbs * 1e9)) * 1e3 : 0;
    return b;
  }

  std::vector<model::DenseSpec> dense_plan(const model::Checkpoint &, const model::DeployParams &) const override {
    return {};  // nemochonk::Model loads directly from consolidated safetensors
  }

 private:
  Config cfg_;
};

}  // namespace

model::ArchEntry entry() {
  return {
      .id = "nemochonk",
      .description = "Mistral 5 NemoChonk-Nano-95B-A7B-Preview (GDP + DSA MQA + MXFP4 Latent Shortcut MoE)",
      .label = "NemoChonk 95B-A7B",
      .model_type = "nemochonk",
      .matches = [](const ModelConfig &mc) { return Config::is_nemochonk(mc); },
      .create = [](const ModelConfig &mc) -> std::unique_ptr<model::Arch> {
        return std::make_unique<NemoChonkArch>(Config::parse(mc));
      },
      .settings = settings_profile,
      .card = "Mistral 5 Nano MoE",
  };
}

}  // namespace xenithium::arch::nemochonk
