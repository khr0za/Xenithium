// Changed by khr0za.
// Xenithium · arch module "nemochonk": the typed configuration, the tensor roles and the byte budget of a NemoChonk-Nano
// pack (include/xenithium/arch/nemochonk/arch.hpp). Host only.
#include "xenithium/arch/nemochonk/arch.hpp"

#include <algorithm>
#include <cstdlib>
#include <filesystem>
#include <sstream>
#include <stdexcept>
#include <utility>

namespace xenithium::arch::nemochonk {

namespace {

using model::Component;
using model::ModelConfig;

constexpr double kExpertBytes = 2.0 * 768 * 4096 * 17 / 32;  // up + down, MXFP4: 4-bit codes, one scale byte per 32
// The trunk as the cards hold it, INT8 with one FP32 scale per row: per block kind, all cards.
constexpr double kGdpBytes = 3072.0 * (3072 + 9216 + 4608 + 1536 + 1536) + 4 * 24 * 3072.0 * 2;  // q k v gate o | alpha beta BF16
constexpr double kDsaBytes = 3072.0 * (4096 + 256 + 256 + 4096) + (512 + 128) * 3072.0 * 2;      // q k v o | the indexer BF16
constexpr double kDenseFfnBytes = 2.0 * 12288 * 3072, kSharedBytes = 2.0 * 4096 * 3072, kLatentBytes = 2.0 * 768 * 3072;
constexpr double kRouterBytes = 512.0 * 3072 * 4;
constexpr double kHeadBytes = 262144.0 * 3072;
constexpr double kStateBytes = kGdpBlocks * 4.0 * (3 * 16896 + 24 * 64 * 128);  // per sequence: the convolutions' history, the GDP state

bool is_nemochonk(const ModelConfig &mc) { return mc.model_type() == "nemochonk"; }

class NemoChonk final : public model::Arch {
 public:
  explicit NemoChonk(Config c) : c_(std::move(c)) {}

  std::string_view id() const override { return "nemochonk"; }

  std::string describe() const override {
    std::ostringstream o;
    o << "nemochonk (NemoChonk-Nano-95B-A7B): 40 blocks on 3 residual streams, hidden 3072, vocab " << c_.vocab << ", positions " << c_.trained_context << "\n"
      << "  mixers: 32 GDP (24 heads, 3 Householder updates), 8 sparse attention (16 query heads on 1 KV head x 256, top 2048 by a 4-head indexer)\n"
      << "  FFN: 28 MoE (512 experts top-10, inner 4096, latent 768, MXFP4, 1 shared expert), 4 dense\n"
      << "  MTP " << (c_.mtp ? "in the folder" : "not in the folder") << (c_.vision ? "; the vision encoder is not served" : "");
    return o.str();
  }

  model::TensorRole classify(std::string_view name) const override {
    model::TensorRole r;
    const auto has = [&](std::string_view part) { return name.find(part) != std::string_view::npos; };
    if (name.starts_with("mtp")) r.comp = Component::mtp;
    else if (name.starts_with("token_embd")) r.comp = Component::embedding;
    else if (name.starts_with("output.weight")) r.comp = Component::lm_head;
    else if (name.starts_with("hc_")) r.comp = Component::hyper_connection;
    else if (name.starts_with("output_norm")) r.comp = Component::norm;
    if (!name.starts_with("blk.")) return r;
    r.layer = std::atoi(std::string(name.substr(4, 2)).c_str());
    if (has("_exps.")) {
      r.comp = Component::routed_experts;
      r.expert = std::atoi(std::string(name.substr(name.find("_exps.") + 6)).c_str());
    } else if (has("_shexp")) r.comp = Component::shared_expert;
    else if (has("ffn_gate_inp") || has("exp_probs_b") || has("ffn_latent")) r.comp = Component::router;
    else if (has(".hc_")) r.comp = Component::hyper_connection;
    else if (has("norm")) r.comp = Component::norm;
    else if (has(".ffn_")) r.comp = Component::dense_mlp;
    else if (has(".ssm_") || has(".attn_gate")) r.comp = Component::linear_attention;
    else if (has(".attn_") || has(".indexer.")) r.comp = dsa_block(r.layer) ? Component::attention : Component::linear_attention;
    return r;
  }

  std::vector<std::string> validate(const model::Checkpoint &ck, std::vector<std::string> *) const override {
    std::vector<std::string> problems;
    const auto need = [&](const std::string &name) {
      if (!ck.find(name)) problems.push_back("missing tensor " + name);
    };
    need("token_embd.weight.q8_0");
    need("output.weight.q8_0");
    for (int b = 0; b < kBlocks; ++b) {
      const std::string p = "blk." + std::to_string(b) + ".";
      need(p + "attn_q.weight.q8_0");
      need(p + (dsa_block(b) ? "indexer.attn_k.weight" : "ssm_conv1d.weight"));
      if (!ck.find(p + "ffn_gate_inp.weight")) continue;
      for (const char *side : {"ffn_up_exps.", "ffn_down_exps."})
        for (const int e : {0, 511})
          for (const char *part : {".weight", ".weight_scale"}) need(p + side + std::to_string(e) + part);
    }
    return problems;
  }

  model::Budget budget(const model::Checkpoint &, const model::DeployParams &p) const override {
    if (p.cards != 1 && p.cards != 2 && p.cards != 4) throw std::runtime_error("nemochonk: the budget models 1, 2 or 4 cards");
    const double n = p.cards;
    const KvMode kv = p.kv_v4 ? KvMode::int8_v4 : KvMode::fp16;
    const double tokens = static_cast<double>(p.kv_tokens > 0 ? p.kv_tokens : p.context * p.seqs);
    model::Budget b;
    b.rows = {
        {"GDP blocks", kGdpBlocks * kGdpBytes / n, kGdpBlocks * kGdpBytes / n, "INT8, 32 blocks"},
        {"sparse attention blocks", kDsaBlocks * kDsaBytes / n, kDsaBlocks * kDsaBytes / n, "INT8, the indexer BF16, 8 blocks"},
        {"dense and shared feed-forwards", (4 * kDenseFfnBytes + kMoeBlocks * kSharedBytes) / n, (4 * kDenseFfnBytes + kMoeBlocks * kSharedBytes) / n, "INT8"},
        {"routers, latent projections", kMoeBlocks * (kRouterBytes + kLatentBytes), kMoeBlocks * (kRouterBytes + kLatentBytes), "on every card"},
        {"head", kHeadBytes / n, kHeadBytes / n, "INT8; the embedding is in host memory"},
        {"GDP state", p.seqs * kStateBytes / n, 0, "FP32, per sequence"},
        {"KV", kDsaBlocks * static_cast<double>(kv_block_bytes(kv)) * tokens, 0, "on every card, with the sparse index"},
    };
    b.kv_bytes_per_token = kDsaBlocks * static_cast<double>(kv_block_bytes(kv));
    b.expert_bytes = kExpertBytes;
    b.experts_per_card = 512 * kMoeBlocks / p.cards;
    // a token takes 10 experts of a layer, whole ones of the card that owns them
    b.unique_experts = 10.0 * p.rows;
    b.expert_step_bytes = kMoeBlocks * b.unique_experts / n * kExpertBytes;
    for (const auto &r : b.rows) b.resident_non_expert += r.resident_bytes;
    const double left = (p.vram_gib - p.reserve_gib) * 1073741824.0 - b.resident_non_expert;
    b.hot_experts_fit = std::clamp<int64_t>(static_cast<int64_t>(left / b.expert_bytes), 0, b.experts_per_card);
    double step = b.expert_step_bytes;
    for (const auto &r : b.rows) step += r.step_bytes;
    b.floor_ms = step / (p.bandwidth_gbs * 1e9) * 1e3;
    b.notes.push_back("every expert is on a card: the runtime has no cold-expert path");
    return b;
  }

  // The runtime reads the pack itself (src/arch/nemochonk/model.cpp).
  std::vector<model::DenseSpec> dense_plan(const model::Checkpoint &, const model::DeployParams &) const override { return {}; }

 private:
  static bool dsa_block(int b) { return b == 3 || b == 7 || b == 12 || b == 17 || b == 22 || b == 27 || b == 32 || b == 36; }
  Config c_;
};

// The settings that the nemochonk runtime reads: the general ones, the MoE cards (--tp 1, 2 or 4) and the drafters.
settings::Profile settings_profile(const ModelConfig *cfg) {
  settings::Profile p;
  p.arch = "nemochonk";
  using C = settings::Capability;
  p.has = {C::moe_runtime_cards, C::step_graphs, C::drafter_switch, C::block_drafter, C::draft_trees, C::int4_kv};
  p.narrow = {{.key = "XEN_SLOTS", .lo = 1, .hi = kMaxSlots},
              {.key = "XEN_THINKING", .without = {"off"}, .why = "NemoChonk always reasons (reasoning_effort low, high or max)"}};
  p.reads = {"XEN_MTP"};
  p.setup_key = "XEN_Q38_TP";
  p.max_context = kMaxContext;
  if (cfg) p.trained_positions = Config::parse(*cfg).trained_context;
  return p;
}

}  // namespace

KvMode kv_mode_of(std::string_view kv) {
  if (kv == "int8-v4" || kv == "int8") return KvMode::int8_v4;
  if (kv == "int4") return KvMode::int4;
  return KvMode::fp16;
}

Config Config::parse(const ModelConfig &mc) {
  if (!is_nemochonk(mc)) throw std::runtime_error("model_type '" + mc.model_type() + "' is not nemochonk");
  const json::Value &r = mc.root();
  const auto expect = [](const json::Value &obj, const char *key, int64_t want) {
    if (const int64_t v = ModelConfig::need_int(obj, key); v != want)
      throw std::runtime_error("params.json: " + std::string(key) + " is " + std::to_string(v) + ", the nemochonk runtime takes " + std::to_string(want));
  };
  expect(r, "dim", 3072);
  expect(r, "n_layers", 72);
  expect(r, "head_dim", 256);
  expect(r, "hidden_dim", 12288);
  expect(r, "n_heads", 16);
  expect(r, "n_kv_heads", 1);
  expect(r, "vocab_size", 262144);
  const json::Value &moe = ModelConfig::need(r, "moe"), &gdp = ModelConfig::need(r, "gdp"), &dsa = ModelConfig::need(r, "dsa");
  expect(moe, "num_experts", 512);
  expect(moe, "num_experts_per_tok", 10);
  expect(moe, "expert_hidden_dim", 4096);
  expect(moe, "expert_latent_dim", 768);
  expect(moe, "num_shared_experts", 1);
  expect(gdp, "n_qk_heads", 24);
  expect(gdp, "n_v_heads", 24);
  expect(gdp, "qk_head_dim", 128);
  expect(gdp, "v_head_dim", 64);
  expect(gdp, "conv_kernel_size", 4);
  expect(gdp, "num_householder", 3);
  expect(dsa, "topk", 2048);
  expect(dsa, "n_heads", 4);
  expect(dsa, "head_dim", 128);
  if (ModelConfig::need_str(r, "hybrid_layer_pattern") != "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-")
    throw std::runtime_error("params.json: hybrid_layer_pattern is not NemoChonk-Nano's");
  Config c;
  c.dir = mc.dir();
  c.trained_context = ModelConfig::int_or(r, "max_position_embeddings", c.trained_context);
  c.vision = r.get_object("vision_encoder") != nullptr;
  c.mtp = std::filesystem::exists(std::filesystem::path(c.dir) / "mtp" / "mtp-dense.safetensors");
  return c;
}

model::ArchEntry entry() {
  return {
      "nemochonk",
      "NemoChonk-Nano-95B-A7B: 40 blocks (32 GDP, 8 sparse attention) on 3 residual streams, 512-expert latent MoE (MXFP4), from a nemochonk-mxfp4-v1 pack",
      "NemoChonk-Nano-95B MoE",
      "nemochonk",
      [](const ModelConfig &mc) { return is_nemochonk(mc); },
      [](const ModelConfig &mc) -> std::unique_ptr<model::Arch> { return std::make_unique<NemoChonk>(Config::parse(mc)); },
      settings_profile,
      "NemoChonk Nano hybrid MoE",
  };
}

}  // namespace xenithium::arch::nemochonk
