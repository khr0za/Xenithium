// Host registry, validation and deployment accounting for the single-sequence
// NemoChonk Nano Preview text runtime. No GPU or model payload load is needed.
#include "xenithium/arch/nemochonk/arch.hpp"

#include "prefill.hpp"
#include <openssl/evp.h>

#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <stdexcept>

namespace xenithium::arch::nemochonk {
namespace {
using model::Component;
using model::ModelConfig;
using model::TensorRole;
namespace fs = std::filesystem;

constexpr auto kBase = "3ab2a4c131d728ff6e4f20505a727510b805766bec7771d92d83584a42f71da1";
constexpr auto kIndex = "5f84c829db94fa7f4cdf5acfd676e3fbbaffc64f641e28b152df76d65de4479a";
constexpr int64_t kBaseBytes = 58024733888LL;
constexpr int64_t kExpertBytes = 2 * 768 * 4096 / 128 * 66; // up + down, one expert
constexpr int64_t kOverlayBytes = kExpertBytes / 2 * 512;
constexpr int64_t kGiB = 1LL << 30;
constexpr int kSparseLayers[] = {3, 7, 12, 17, 22, 27, 32, 36};

void require(bool condition, const std::string &what) {
  if (!condition)
    throw std::runtime_error("NemoChonk: " + what);
}

void check_config(const ModelConfig &cfg) {
  const auto &c = cfg.root();
  require(cfg.model_type() == "nemochonk" && cfg.architectures() == std::vector<std::string>{"NemoChonkForCausalLM"},
          "expected the prepared NemoChonkForCausalLM text configuration");
  const std::pair<const char *, int> fields[] = {
      {"hidden_size", 3072},       {"num_hidden_layers", 40}, {"vocab_size", 262144}, {"num_experts", 512},
      {"num_experts_per_tok", 10}, {"bos_token_id", 1},       {"eos_token_id", 2}};
  for (auto [key, expected] : fields)
    require(ModelConfig::need_int(c, key) == expected, std::string("unexpected ") + key);
  const std::string pfmt = ModelConfig::str_or(c, "pack_format", "");
  if (pfmt != "nemochonk-mxfp4-v1" && pfmt != "nemochonk-iq-v1" && pfmt != "nemochonk-mixed-v1")
    require(ModelConfig::need_str(c, "base_sha256") == kBase, "unsupported text GGUF revision");
}

TensorRole classify_name(std::string_view name) {
  if (name == "token_embd.weight")
    return {Component::embedding};
  if (name == "output.weight")
    return {Component::lm_head};
  if (name == "output_norm.weight")
    return {Component::norm};
  if (name == "hc_head_read.weight")
    return {Component::hyper_connection};
  if (!name.starts_with("blk."))
    return {};
  name.remove_prefix(4);
  const auto dot = name.find('.');
  if (dot == std::string_view::npos)
    return {};
  int layer = -1;
  const auto [end, ec] = std::from_chars(name.data(), name.data() + dot, layer);
  if (ec != std::errc{} || end != name.data() + dot || layer < 0 || layer >= 40)
    return {};
  name.remove_prefix(dot + 1);
  const bool sparse = std::binary_search(std::begin(kSparseLayers), std::end(kSparseLayers), layer);
  Component c = Component::other;
  if (name == "ffn_up_exps.weight" || name == "ffn_down_exps.weight")
    c = Component::routed_experts;
  else if (name == "ffn_up_shexp.weight" || name == "ffn_down_shexp.weight")
    c = Component::shared_expert;
  else if (name == "ffn_gate_inp.weight" || name == "exp_probs_b.bias")
    c = Component::router;
  else if (name == "ffn_up.weight" || name == "ffn_down.weight" || name == "ffn_latent_down.weight" ||
           name == "ffn_latent_up.weight")
    c = Component::dense_mlp;
  else if (name == "attn_norm.weight" || name == "ffn_norm.weight" || name == "ffn_pre_exp_norm.weight" ||
           name == "ffn_routed_norm.weight")
    c = Component::norm;
  else if (name == "hc_attn_mix.weight" || name == "hc_attn_read.weight" || name == "hc_attn_write.weight" ||
           name == "hc_ffn_mix.weight" || name == "hc_ffn_read.weight" || name == "hc_ffn_write.weight" ||
           name == "hc_moe_read.weight")
    c = Component::hyper_connection;
  else if (name == "attn_q.weight" || name == "attn_k.weight" || name == "attn_v.weight" ||
           name == "attn_output.weight")
    c = sparse ? Component::attention : Component::linear_attention;
  else if (sparse &&
           (name == "indexer.attn_q_b.weight" || name == "indexer.attn_k.weight" || name == "indexer.proj.weight" ||
            name == "indexer.k_norm.weight" || name == "indexer.k_norm.bias" || name == "indexer.q_norm.weight" ||
            name == "indexer.q_norm.bias"))
    c = Component::attention;
  else if (!sparse && (name == "attn_gate.weight" || name == "ssm_a.weight" || name == "ssm_conv1d.weight" ||
                       name == "ssm_alpha.weight" || name == "ssm_beta.weight" || name == "ssm_norm.weight" ||
                       name == "ssm_dt.bias"))
    c = Component::linear_attention;
  return {c, layer};
}

struct Card {
  int64_t dense = 0;
  int gpu_moe = 0, host_moe = 0, dense_ff = 0, attention = 0;
};

std::array<Card, 2> inspect(const fs::path &dir) {
  if (fs::exists(dir / "trunk.safetensors") && !fs::exists(dir / "base.gguf")) {
    constexpr int kMoeBlocks[] = {3,  4,  5,  7,  8,  9,  10, 12, 13, 14, 15, 17, 18, 19,
                                  20, 22, 23, 24, 25, 27, 28, 29, 30, 32, 33, 34, 36, 37};
    for (int b : kMoeBlocks) {
      char fn_m[64], fn_i[64], fn_x[64];
      std::snprintf(fn_m, sizeof(fn_m), "experts-mixed-L%02d.safetensors", b);
      std::snprintf(fn_i, sizeof(fn_i), "experts-iq-L%02d.safetensors", b);
      std::snprintf(fn_x, sizeof(fn_x), "experts-mxfp4-L%02d.safetensors", b);
      require(fs::exists(dir / fn_m) || fs::exists(dir / fn_i) || fs::exists(dir / fn_x),
              std::string("missing pack file for block ") + std::to_string(b));
    }
    const int64_t trunk_sz = static_cast<int64_t>(fs::file_size(dir / "trunk.safetensors"));
    require(trunk_sz > 0, "empty trunk.safetensors");
    std::array<Card, 2> cards{};
    cards[0] = {trunk_sz / 2, 14, 0, 1, 4};
    cards[1] = {trunk_sz - trunk_sz / 2, 14, 0, 1, 4};
    return cards;
  }
  const auto base = dir / "base.gguf";
  require(fs::file_size(base) == kBaseBytes, "base.gguf size mismatch");
  char magic[4];
  std::ifstream f(base, std::ios::binary);
  require(f.read(magic, 4) && std::string_view(magic, 4) == "GGUF", "invalid GGUF header");
  const auto index = dir / "tensors.tsv";
  require(fs::file_size(index) < 1024 * 1024, "oversized tensor index");
  const auto text = model::read_text_file(index.string());
  const int per_card = gpu_blocks_per_card(text);

  std::array<Card, 2> cards{};
  std::istringstream rows(text);
  std::string key, type, digest;
  int k, n, experts, count = 0;
  int64_t offset, bytes;
  while (rows >> key >> type >> k >> n >> experts >> offset >> bytes >> digest) {
    ++count;
    const auto role = classify_name(key);
    require(role.comp != Component::other, "unknown tensor " + key);
    if (role.comp == Component::embedding)
      continue;
    // Non-layer weights other than the host embedding live on the head card.
    auto &card = cards[role.layer < 0 || role.layer >= 20 ? 1 : 0];
    if (role.comp == Component::routed_experts) {
      const bool gpu = digest != "-";
      if (gpu)
        require(fs::file_size(dir / "int4" / (key + ".i4")) == kOverlayBytes, "bad overlay size for " + key);
      if (key.ends_with(".ffn_up_exps.weight"))
        ++(gpu ? card.gpu_moe : card.host_moe);
    } else {
      card.dense += bytes;
      if (key.ends_with(".ffn_up.weight"))
        ++card.dense_ff;
      if (key.ends_with(".indexer.proj.weight"))
        ++card.attention;
    }
  }
  require(count == 1048, "truncated tensor index");
  for (auto &c : cards)
    require(c.gpu_moe == per_card && c.host_moe == 14 - per_card && c.attention == 4, "unexpected layer split");
  return cards;
}

class Nano final : public model::Arch {
  fs::path dir_;
  std::array<Card, 2> cards_;

public:
  explicit Nano(const ModelConfig &cfg) : dir_(cfg.dir()) {
    check_config(cfg);
    cards_ = inspect(dir_);
  }
  std::string_view id() const override { return "nemochonk"; }
  std::string describe() const override {
    const std::string placement =
        cards_[0].host_moe ? std::to_string(2 * cards_[0].gpu_moe) + " GPU INT4 blocks and " +
                                std::to_string(2 * cards_[0].host_moe) + " CPU MXFP4 blocks"
                           : "28 GPU INT4 blocks (experimental dual B70)";
    return "NemoChonk Nano 95B A7B Preview, text, 40 blocks (32 GDP + 8 sparse MQA), 28 MoE\n"
           "Contiguous layers 0-19 / 20-39. " +
           placement +
           ".\n"
           "One sequence, FP16 or INT8-V4 KV plus FP16 index keys, optional native MTP, no vision.";
  }
  TensorRole classify(std::string_view name) const override { return classify_name(name); }
  std::vector<std::string> validate(const model::Checkpoint &ck, std::vector<std::string> *warnings) const override {
    if (ck.size() && !fs::exists(dir_ / "trunk.safetensors"))
      return {"NemoChonk requires base.gguf+tensors.tsv or a nemochonk-{mxfp4,iq}-v1 pack"};
    try {
      check_config(ModelConfig::load(dir_.string()));
      inspect(dir_);
    } catch (const std::exception &e) {
      return {e.what()};
    }
    if (warnings)
      warnings->push_back("NemoChonk structural check only. GGUF SHA-256 is verified at preparation, INT4 at load.");
    return {};
  }
  std::vector<model::DenseSpec> dense_plan(const model::Checkpoint &, const model::DeployParams &) const override {
    throw std::runtime_error(
        "NemoChonk needs its contiguous GGUF layer loader. The generic SafeTensors DenseSpec loader cannot place it.");
  }

  model::Budget budget(const model::Checkpoint &ck, const model::DeployParams &p) const override {
    require(!ck.size(), "SafeTensors-only budget is unsupported");
    require(p.cards == 2 && p.seqs >= 1 && p.seqs <= kMaxSlots && !p.drafter && context_supported(p.context),
            "expected two cards, 1..8 sequences, context 1..1048576 and no drafter");
    require(std::isfinite(p.bandwidth_gbs) && p.bandwidth_gbs > 0 && std::isfinite(p.vram_gib) &&
                std::isfinite(p.reserve_gib) && p.reserve_gib >= 0,
            "invalid device budget");

    // Fixed runtime shapes. Only count live device buffers, excluding CPU
    // mappings, allocator overhead and driver state (covered by the reserve).
    constexpr int64_t gdp_state = (3 * 16896 + 24 * 128 * 64) * 4;
    const KvMode kv_mode = (p.kv_v4 && p.kv_bytes == 1) ? KvMode::int4 : (p.kv_v4 ? KvMode::int8_v4 : KvMode::fp16);
    const auto kv_token = cache_bytes(kv_mode);
    const int rows = ::xenithium::nemochonk::configured_prefill_rows();
    auto scratch = [&](int i) -> int64_t {
      const auto &c = cards_[i];
      return device_scratch(i, p.context, c.attention, c.gpu_moe, c.host_moe, c.dense_ff,
                            std::max(kPrefillRows, rows));
    };
    // Both cards own exactly four sparse layers and equal GPU expert counts.
    const int i = cards_[1].dense + scratch(1) >= cards_[0].dense + scratch(0) ? 1 : 0;
    const auto &card = cards_[i];
    model::Budget b;
    b.kv_bytes_per_token = card.attention * kv_token;
    b.expert_bytes = kExpertBytes;
    b.experts_per_card = card.gpu_moe * 512;
    b.unique_experts = 10;
    b.expert_step_bytes = card.gpu_moe * b.unique_experts * b.expert_bytes;
    const int64_t idx_bytes = kv_mode == KvMode::int4 ? 132 : 256;
    const auto kv_read = card.attention * (std::min<int64_t>(2048, p.context) * (kv_token - idx_bytes) +
                                           (p.context > 2048 ? p.context * idx_bytes : 0));
    const auto state = double(p.seqs) * double((20 - card.attention) * gdp_state);
    const char *kv_desc = kv_mode == KvMode::int4    ? "Rotated G64 INT4 K/V, FP8 E4M3 scaled index"
                          : kv_mode == KvMode::int8_v4 ? "INT8 K / INT4 V, FP16 index"
                                                       : "FP16 uncompressed cache";
    b.rows = {
        {"Dense weights", double(card.dense), double(card.dense), "BF16 matrices, FP32 parameters"},
        {"GDP state", state, state, "FP32 convolution history and recurrent state"},
        {"KV + index keys", b.kv_bytes_per_token * double(p.context) * double(p.seqs), double(kv_read), kv_desc},
        {"Scratch", double(scratch(i)), 0, "explicit native device allocations"},
    };
    double step = b.expert_step_bytes;
    for (const auto &r : b.rows) {
      b.resident_non_expert += r.resident_bytes;
      step += r.step_bytes;
    }
    const auto room = (p.vram_gib - p.reserve_gib) * kGiB - b.resident_non_expert;
    b.hot_experts_fit = int64_t(std::clamp(room / b.expert_bytes, 0., double(b.experts_per_card)));
    b.floor_ms = step / (p.bandwidth_gbs * 1e6);
    b.notes = {"Reports the larger device budget, card " + std::to_string(i) +
                   ". One sequence, up to " + std::to_string(rows) + " prefill rows. Fixed layer ownership and FP16 index.",
               card.host_moe ? "Host weights include " + std::to_string(2 * card.host_moe * 1632) +
                                   " MiB MXFP4 plus 1.5 GiB embedding."
                             : "Only the 1.5 GiB embedding is host mapped for target execution.",
               "Single-card traffic estimate only. CPU work, synchronization and cross-card transfer are excluded."};
    if (b.hot_experts_fit < b.experts_per_card)
      b.notes.push_back("Insufficient device memory. All assigned GPU experts must fit.");
    return b;
  }
};
} // namespace

int gpu_blocks_per_card(std::string_view text) {
  // This pins every name, shape, dtype, byte extent, placement and overlay
  // digest. prepare.py hashes the GGUF; the GPU loader hashes the INT4 files.
  unsigned char hash[32];
  unsigned len = 0;
  require(EVP_Digest(text.data(), text.size(), hash, &len, EVP_sha256(), nullptr) == 1 && len == 32, "hash failed");
  constexpr char hex[] = "0123456789abcdef";
  std::string sha;
  for (auto b : hash) {
    sha += hex[b >> 4];
    sha += hex[b & 15];
  }
  if (sha == kIndex)
    return 10;
  if (sha == "2c375d7fc23b9a9775be19d36cf3c35d31fff3bcdef9dcb3fd8889d619839ea5")
    return 12;
  require(sha == "a2bf8012c7b1ea7ec50f5747e5b4d272aff9589ab795b97003eb54ba2687378b",
          "unexpected tensors.tsv, expected a pinned 20-, 24- or 28-block INT4 layout");
  return 14;
}

model::ArchEntry entry() {
  return {
      "nemochonk",
      "NemoChonk Nano 95B A7B Preview text, GDP + indexed MQA, INT4 with optional host MXFP4",
      "NemoChonk Nano INT4 hybrid",
      "nemochonk",
      [](const ModelConfig &cfg) { return cfg.model_type() == "nemochonk"; },
      [](const ModelConfig &cfg) -> std::unique_ptr<model::Arch> { return std::make_unique<Nano>(cfg); },
  };
}

} // namespace xenithium::arch::nemochonk
