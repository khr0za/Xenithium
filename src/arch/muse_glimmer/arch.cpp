// Changed by khr0za.
#include "xenithium/arch/muse_glimmer/arch.hpp"

#include <algorithm>
#include <map>
#include <sstream>
#include <stdexcept>

#include "xenithium/arch/muse_glimmer/settings.hpp"
#include "xenithium/model/linear_form.hpp"

namespace xenithium::arch::muse_glimmer {

using model::Component;
using model::DType;
using model::ModelConfig;

namespace {

[[noreturn]] void invariant(const std::string &what) { throw std::runtime_error("muse_glimmer config: " + what); }

int need_size(const json::Value &obj, const char *key) {
  const int64_t v = ModelConfig::need_int(obj, key);
  if (v < 1 || v > (1ll << 31) - 1) invariant(std::string(key) + " out of range");
  return static_cast<int>(v);
}

void add_eos(const json::Value *v, std::vector<int64_t> &eos) {
  if (!v) return;
  const auto one = [&](const json::Value &e) {
    if (!e.is_number()) return;
    const auto id = static_cast<int64_t>(e.num);
    if (std::find(eos.begin(), eos.end(), id) == eos.end()) eos.push_back(id);
  };
  if (v->is_array()) std::for_each(v->arr.begin(), v->arr.end(), one);
  else one(*v);
}

}  // namespace

int Config::full_layers() const { return static_cast<int>(std::count(sliding.begin(), sliding.end(), false)); }

int64_t ring_tokens(const Config &c, int rows) { return ((static_cast<int64_t>(c.window) + rows - 2) / 64 + 2) * 64; }

Config Config::parse(const ModelConfig &mc) {
  const json::Value &t = mc.text();
  Config c;
  c.hidden = need_size(t, "hidden_size");
  c.layers = need_size(t, "num_hidden_layers");
  c.vocab = ModelConfig::need_int(t, "vocab_size");
  c.max_positions = ModelConfig::need_int(t, "max_position_embeddings");
  c.rms_eps = ModelConfig::need_num(t, "rms_norm_eps");
  c.post_eps = ModelConfig::need_num(t, "post_norm_eps");
  c.q_heads = need_size(t, "num_attention_heads");
  c.kv_heads = need_size(t, "num_key_value_heads");
  c.head_dim = need_size(t, "head_dim");
  c.q_scale = ModelConfig::need_num(t, "qk_scale_factor");
  c.inter = need_size(t, "intermediate_size");
  c.window = need_size(t, "sliding_window");
  c.logit_mult = ModelConfig::need_num(t, "output_multiplier");
  c.logit_cap = ModelConfig::need_num(t, "final_logit_softcapping");

  const std::vector<std::string> types = ModelConfig::need_strs(t, "layer_types");
  if (static_cast<int>(types.size()) != c.layers) invariant("layer_types: want one entry per layer");
  for (const std::string &ty : types) {
    if (ty != "sliding_attention" && ty != "full_attention") invariant("layer_types: only sliding_attention / full_attention");
    c.sliding.push_back(ty == "sliding_attention");
  }
  const json::Value &rope = ModelConfig::need(t, "rope_parameters");
  if (const std::string ty = ModelConfig::str_or(rope, "rope_type", "default"); ty != "default") invariant("rope_parameters.rope_type '" + ty + "' (only default)");
  c.rope_theta = ModelConfig::need_num(rope, "rope_theta");
  // One theta for every sliding layer, 0 (no positions) for every full one: the runtime has one rope table.
  const json::Value &thetas = ModelConfig::need(t, "layer_rope_theta");
  if (!thetas.is_array() || static_cast<int>(thetas.arr.size()) != c.layers) invariant("layer_rope_theta: want one entry per layer");
  for (int l = 0; l < c.layers; ++l) {
    const json::Value &v = thetas.arr[static_cast<size_t>(l)];
    if (!v.is_number() || v.num != (c.sliding[static_cast<size_t>(l)] ? c.rope_theta : 0.0))
      invariant("layer_rope_theta at layer " + std::to_string(l) + ": want rope_theta on sliding layers, 0 on full ones");
  }

  c.bos = ModelConfig::int_or(t, "bos_token_id", -1);
  c.pad = ModelConfig::int_or(t, "pad_token_id", -1);
  add_eos(t.get("eos_token_id"), c.eos);

  if (ModelConfig::need_bool(t, "tie_word_embeddings")) invariant("tied embeddings are not implemented");
  if (ModelConfig::need_bool(t, "attention_bias")) invariant("attention_bias true is not implemented");
  if (const std::string act = ModelConfig::need_str(t, "hidden_activation"); act != "silu") invariant("hidden_activation '" + act + "' (only silu)");
  if (c.q_heads % c.kv_heads) invariant("num_attention_heads is not a multiple of num_key_value_heads");
  if (c.window < 2) invariant("sliding_window < 2");
  if (c.logit_cap <= 0) invariant("final_logit_softcapping <= 0");
  if (c.full_layers() == 0 || c.sliding_layers() == 0) invariant("layer_types: want sliding and full layers");
  return c;
}

namespace {

bool eat(std::string_view &s, std::string_view p) {
  if (!s.starts_with(p)) return false;
  s.remove_prefix(p.size());
  return true;
}

int eat_int(std::string_view &s) {
  int v = 0;
  size_t i = 0;
  while (i < s.size() && s[i] >= '0' && s[i] <= '9') v = v * 10 + (s[i++] - '0');
  if (i == 0) return -1;
  s.remove_prefix(i);
  return v;
}

std::string T(std::string_view rest) { return std::string(kPrefix) + std::string(rest); }
std::string L(int layer, std::string_view rest) { return T("layers." + std::to_string(layer) + "." + std::string(rest)); }

constexpr const char *kLayerNorms[] = {"input_layernorm.weight", "post_attention_layernorm.weight", "pre_feedforward_layernorm.weight",
                                       "post_feedforward_layernorm.weight"};

class MuseGlimmer final : public model::Arch {
 public:
  explicit MuseGlimmer(Config c) : c_(std::move(c)) {}

  std::string_view id() const override { return "muse_glimmer"; }

  std::string describe() const override {
    std::ostringstream o;
    o << "muse_glimmer (Muse Glimmer 1.5): " << c_.layers << " layers, hidden " << c_.hidden << ", vocab " << c_.vocab << "\n"
      << "  attention: " << c_.q_heads << " q / " << c_.kv_heads << " kv heads x " << c_.head_dim << " (group " << c_.q_heads / c_.kv_heads
      << "), weightless q/k RMSNorm, q x " << c_.q_scale << ", sigmoid output gate; " << c_.sliding_layers() << " sliding (window " << c_.window
      << ", rotary theta " << c_.rope_theta << ") + " << c_.full_layers() << " full (no positions)\n"
      << "  MLP: dense SwiGLU, inter " << c_.inter << "; four (1 + w) norms per layer, eps " << c_.rms_eps << " / " << c_.post_eps << " (post)\n"
      << "  logits: " << c_.logit_cap << " tanh(" << c_.logit_mult << " x / " << c_.logit_cap << "), untied lm_head; positions " << c_.max_positions
      << "; Linears BF16, FP8 or NVFP4 by tensor";
    return o.str();
  }

  model::TensorRole classify(std::string_view name) const override {
    std::string_view s = name;
    if (eat(s, "lm_head.")) return {Component::lm_head, -1, -1};
    if (eat(s, "model.vision_tower.") || eat(s, "model.vision_adapter.") || eat(s, "model.vision_projection.")) return {Component::vision, -1, -1};
    if (!eat(s, kPrefix)) return {};
    if (eat(s, "embed_tokens.")) return {Component::embedding, -1, -1};
    if (eat(s, "norm.")) return {Component::norm, -1, -1};
    if (!eat(s, "layers.")) return {};
    const int layer = eat_int(s);
    if (layer < 0 || layer >= c_.layers || !eat(s, ".")) return {};
    if (eat(s, "self_attn.")) return {Component::attention, layer, -1};
    if (eat(s, "mlp.")) return {Component::dense_mlp, layer, -1};
    for (const char *n : kLayerNorms)
      if (s == n) return {Component::norm, layer, -1};
    return {Component::other, layer, -1};
  }

  std::vector<std::string> validate(const model::Checkpoint &ck, std::vector<std::string> *warnings) const override {
    std::vector<std::string> bad;
    auto fmt = [](const std::vector<int64_t> &v) {
      std::string s = "[";
      for (size_t i = 0; i < v.size(); ++i) s += (i ? ", " : "") + std::to_string(v[i]);
      return s + "]";
    };
    auto want = [&](const std::string &name, std::vector<int64_t> shape) {
      const model::TensorInfo *t = ck.find(name);
      if (!t) bad.push_back("missing " + name);
      else if (t->dtype != DType::bf16 || t->shape != shape) bad.push_back(name + ": " + t->dtype_str + " " + fmt(t->shape) + ", want BF16 " + fmt(shape));
    };
    auto linear = [&](const std::string &name, int64_t n, int64_t k) {
      if (std::string p = model::linear_problem(ck, name, n, k); !p.empty()) bad.push_back(std::move(p));
    };
    const int64_t H = c_.hidden, QD = c_.q_dim(), KD = c_.kv_dim(), I = c_.inter;
    linear(T("embed_tokens.weight"), c_.vocab, H);
    linear("lm_head.weight", c_.vocab, H);
    want(T("norm.weight"), {H});
    for (int l = 0; l < c_.layers; ++l) {
      for (const char *n : kLayerNorms) want(L(l, n), {H});
      linear(L(l, "self_attn.q_proj.weight"), QD, H);
      linear(L(l, "self_attn.gate_proj.weight"), QD, H);
      linear(L(l, "self_attn.k_proj.weight"), KD, H);
      linear(L(l, "self_attn.v_proj.weight"), KD, H);
      linear(L(l, "self_attn.o_proj.weight"), H, QD);
      linear(L(l, "mlp.gate_proj.weight"), I, H);
      linear(L(l, "mlp.up_proj.weight"), I, H);
      linear(L(l, "mlp.down_proj.weight"), H, I);
    }
    size_t other = 0, vision = 0, record = 0;
    for (const auto &t : ck.tensors()) {
      const Component comp = classify(t.name).comp;
      vision += comp == Component::vision;
      if (comp != Component::other) continue;
      // abliteration_edit.safetensors beside the shards: the record (V, s) of an edit the shards already hold
      if (t.name.starts_with("V.layers.")) ++record;
      else if (++other <= 8) bad.push_back("unclassified tensor " + t.name);
    }
    if (other > 8) bad.push_back("... " + std::to_string(other - 8) + " more unclassified");
    if (warnings) {
      if (vision) warnings->push_back(std::to_string(vision) + " vision tensors present (loaded with XEN_VISION=1)");
      if (record) warnings->push_back(std::to_string(record) + " tensors of an abliteration's record present (the shards hold the edited weights: not loaded)");
    }
    return bad;
  }

  // Placement (TP over the cards): one matrix [q x hq | gate x hq | k x hkv | v x hkv] of each card's heads, o_proj along
  // k; gate | up by intermediate row in one matrix, down along k; norms replicated; lm_head by vocabulary row; the
  // embedding in pinned host memory as BF16. dense_bytes 2: BF16. 1: the decoder's BF16 Linears as int8 in groups of 32,
  // converted at load, a BF16 lm_head as it is; an NVFP4 one stays NVFP4 (model::linear_store).
  // Four cards (KvShard::tokens): cards 2h and 2h + 1 share kv head h, each with its k / v rows whole and half of its
  // tokens. A card attends the q heads of both over its tokens: [q x own | q x partner's | gate x own | k | v]. No
  // runtime loads this plan yet.
  std::vector<model::DenseSpec> dense_plan(const model::Checkpoint &ck, const model::DeployParams &p) const override {
    using S = model::DenseSpec;
    std::vector<S> out;
    auto add = [&](std::string name, S::Split split, S::Store store, Component comp, int layer, std::vector<std::string> append = {}) {
      S sp;
      sp.name = std::move(name);
      sp.split = split;
      sp.store = store;
      sp.comp = comp;
      sp.layer = layer;
      sp.append = std::move(append);
      if (!ck.find(sp.name)) throw std::runtime_error("muse_glimmer dense plan: missing " + sp.name);
      for (const auto &n : sp.append)
        if (!ck.find(n)) throw std::runtime_error("muse_glimmer dense plan: missing " + n);
      out.push_back(std::move(sp));
    };
    const auto mat = [&](const std::string &name) { return model::linear_store(ck, name, S::Store::i8g32, p.dense_bytes); };
    const auto R = S::Split::replicate;
    add(T("embed_tokens.weight"), S::Split::host, S::Store::raw, Component::embedding, -1);
    add("lm_head.weight", S::Split::rows, model::linear_store(ck, "lm_head.weight", S::Store::bf16, p.dense_bytes), Component::lm_head, -1);
    add(T("norm.weight"), R, S::Store::raw, Component::norm, -1);
    for (int l = 0; l < c_.layers; ++l) {
      for (const char *n : kLayerNorms) add(L(l, n), R, S::Store::raw, Component::norm, l);
      add(L(l, "self_attn.q_proj.weight"), S::Split::rows, mat(L(l, "self_attn.q_proj.weight")), Component::attention, l,
          {L(l, "self_attn.gate_proj.weight"), L(l, "self_attn.k_proj.weight"), L(l, "self_attn.v_proj.weight")});
      if (kv_by_tokens(p)) {
        out.back().append_heads = c_.kv_heads, out.back().append_heads_from = 1;
        out.back().peer_block = out.back().peer_keep = c_.q_dim() / p.cards;
      }
      add(L(l, "self_attn.o_proj.weight"), S::Split::cols, mat(L(l, "self_attn.o_proj.weight")), Component::attention, l);
      add(L(l, "mlp.gate_proj.weight"), S::Split::rows, mat(L(l, "mlp.gate_proj.weight")), Component::dense_mlp, l, {L(l, "mlp.up_proj.weight")});
      add(L(l, "mlp.down_proj.weight"), S::Split::cols, mat(L(l, "mlp.down_proj.weight")), Component::dense_mlp, l);
    }
    return out;
  }

  // Per-card bytes, of the placement dense_plan gives.
  model::Budget budget(const model::Checkpoint &ck, const model::DeployParams &p) const override {
    const bool by_tokens = kv_by_tokens(p);
    const int kv_split = by_tokens ? c_.kv_heads : p.cards;
    if (p.cards < 1 || c_.kv_heads % kv_split || p.cards % kv_split || c_.q_heads % p.cards || c_.vocab % (16ll * p.cards) || c_.inter % (32 * p.cards))
      throw std::runtime_error("muse_glimmer budget: the head / vocab / intermediate counts do not split over " + std::to_string(p.cards) + " cards" +
                               (p.cards > c_.kv_heads ? " (more cards than kv heads: KvShard::tokens)" : ""));
    if (p.kv_bytes != 1 && p.kv_bytes != 2) throw std::runtime_error("muse_glimmer budget: kv_bytes 1 or 2");
    if (p.dense_bytes != 1 && p.dense_bytes != 2) throw std::runtime_error("muse_glimmer budget: dense_bytes 1 or 2");
    const double C = p.cards, H = c_.hidden, QD = c_.q_dim(), KD = c_.kv_dim(), I = c_.inter;
    using Store = model::DenseSpec::Store;
    bool nvfp4 = false;
    const auto w = [&](const std::string &name, Store bf16_as) {  // bytes per weight on the card
      const Store s = model::linear_store(ck, name, bf16_as, p.dense_bytes);
      nvfp4 = nvfp4 || s == Store::nvfp4;
      return model::linear_store_bytes(s);
    };

    model::Budget b;
    auto row = [&](std::string name, double resident, double step, std::string note) { b.rows.push_back({std::move(name), resident, step, std::move(note)}); };
    if (p.embed_on_host) row("embedding", 0, 0, "pinned host table, a step gathers its rows over PCIe");
    else row("embedding", c_.vocab * H * 2, 0, "replicated bf16 table");
    const double lm = c_.vocab * H * w("lm_head.weight", Store::bf16) / C;
    row("lm_head", lm, lm, "vocab-parallel");
    double attn = 0, mlp = 0;
    nvfp4 = false;
    for (int l = 0; l < c_.layers; ++l) {
      attn += (((by_tokens ? 3 : 2) * QD / C + 2 * KD / kv_split) * H) * w(L(l, "self_attn.q_proj.weight"), Store::i8g32) +  // (by tokens: the partner's q rows too)
              QD / C * H * w(L(l, "self_attn.o_proj.weight"), Store::i8g32);
      mlp += I * H / C * (2 * w(L(l, "mlp.gate_proj.weight"), Store::i8g32) + w(L(l, "mlp.down_proj.weight"), Store::i8g32));
    }
    const std::string fmt = p.dense_bytes == 2 ? "bf16" : nvfp4 ? "NVFP4 (or int8 + a bf16 scale per 32)" : "int8 + a bf16 scale per 32";
    row("attention x" + std::to_string(c_.layers), attn, attn, fmt + "; heads split (q, gate, k, v one GEMM)");
    row("dense MLP x" + std::to_string(c_.layers), mlp, mlp, fmt + "; gate | up by intermediate row, down along k");
    const double norms = (4.0 * c_.layers + 1) * H * 2;
    row("norms x" + std::to_string(4 * c_.layers + 1), norms, norms, "replicated bf16 vectors");

    // K and V of the card's kv heads (+ one fp32 scale per token and head for 8-bit KV).
    const double kv_layer = (2.0 * KD * p.kv_bytes + (p.kv_bytes == 1 ? 2.0 * c_.kv_heads * 4 : 0)) / C;
    b.kv_bytes_per_token = c_.full_layers() * kv_layer;
    const double ctx = static_cast<double>(p.context);
    const double pool = b.kv_bytes_per_token * (p.kv_tokens > 0 ? static_cast<double>(p.kv_tokens) : ctx * p.seqs);
    const std::string how = by_tokens ? ", each kv head's tokens split over its cards" : ", split by kv head";
    row("KV full attention", pool, pool, std::to_string(c_.full_layers()) + " layers" + how + "; a step reads every token");
    const auto ring = static_cast<double>(ring_tokens(c_, p.rows));
    row("KV sliding window (ring " + std::to_string(static_cast<int64_t>(ring)) + " x " + std::to_string(p.seqs) + ")",
        c_.sliding_layers() * kv_layer * ring * p.seqs, c_.sliding_layers() * kv_layer * std::min(ctx, static_cast<double>(c_.window)) * p.seqs,
        std::to_string(c_.sliding_layers()) + " layers" + how + "; a step reads <= " + std::to_string(c_.window) + " tokens per layer");

    double step = 0;
    for (const auto &r : b.rows) b.resident_non_expert += r.resident_bytes, step += r.step_bytes;
    b.floor_ms = step / (p.bandwidth_gbs * 1e9) * 1e3;
    if (b.resident_non_expert > (p.vram_gib - p.reserve_gib) * (1ull << 30)) b.notes.push_back("does not fit in VRAM at this context");
    b.notes.push_back("not modelled: activation scratch, recorded graphs, mailboxes, a drafter");
    return b;
  }

 private:
  bool kv_by_tokens(const model::DeployParams &p) const { return p.kv_shard == model::DeployParams::KvShard::tokens && p.cards > c_.kv_heads; }

  Config c_;
};

}  // namespace

qwen35::Config runtime_config(const ModelConfig &mc) {
  const Config m = Config::parse(mc);
  // what the runtime's kernels are built for
  if (m.head_dim != 128) invariant("head_dim " + std::to_string(m.head_dim) + " (only 128 is implemented)");
  if (m.q_heads != 16 * m.kv_heads) invariant("the attention kernels are built for 16 q heads per kv head");
  if (m.hidden % 128 || m.inter % 128) invariant("hidden_size and intermediate_size must be multiples of 128");
  qwen35::Config c;
  c.muse = true;
  c.w_dense = true;
  c.w_method = "none";
  c.prefix = kPrefix;
  c.hidden = m.hidden;
  c.layers = m.layers;
  c.vocab = m.vocab;
  c.max_positions = m.max_positions;
  c.rms_eps = m.rms_eps;
  c.post_eps = m.post_eps;
  c.full_attention.assign(static_cast<size_t>(m.layers), true);  // every layer GQA (`sliding` says which kind)
  c.full_interval = 1;
  c.q_heads = m.q_heads;
  c.kv_heads = m.kv_heads;
  c.head_dim = m.head_dim;
  c.attn_output_gate = true;
  c.q_scale = static_cast<float>(m.q_scale);
  c.partial_rotary = 1.0;
  c.rope_theta = m.rope_theta;
  c.rope_type = "default";
  c.sliding = m.sliding;
  c.window = m.window;
  c.moe.assign(static_cast<size_t>(m.layers), false);
  c.inter = m.inter;
  c.hidden_act = "silu";
  c.logit_mult = static_cast<float>(m.logit_mult);
  c.logit_cap = static_cast<float>(m.logit_cap);
  c.bos = m.bos;
  c.eos = m.eos;
  return c;
}

model::ArchEntry entry() {
  return {
      "muse_glimmer",
      "Muse Glimmer 1.5 (muse_glimmer): dense, sliding-window + full gated GQA (16 q heads per kv head), capped logits, BF16, int8 g32 or NVFP4",
      "dense Muse Glimmer 1.5",
      "muse_glimmer",
      [](const ModelConfig &mc) { return mc.model_type() == "muse_glimmer" || mc.model_type() == "muse_glimmer_text"; },
      [](const ModelConfig &mc) -> std::unique_ptr<model::Arch> { return std::make_unique<MuseGlimmer>(Config::parse(mc)); },
      settings_profile,
      "dense 30B, block drafter",
  };
}

}  // namespace xenithium::arch::muse_glimmer
