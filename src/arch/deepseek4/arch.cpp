// Changed by khr0za.
#include "xenithium/arch/deepseek4/arch.hpp"

#include "batch.hpp"
#include "cache.hpp"
#include "pages.hpp"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <filesystem>
#include <map>
#include <sstream>
#include <stdexcept>

#include "xenithium/kernels/moe/moe_iq.hpp"
#include "xenithium/load/dense_layout.hpp"

namespace xenithium::arch::deepseek4 {

using model::Component;
using model::DType;
using model::ModelConfig;

namespace {

[[noreturn]] void invariant(const std::string &what) { throw std::runtime_error("deepseek4 config: " + what); }

constexpr int kLayers = 43;
constexpr int kHidden = 4096, kExperts = 256, kInter = 2048, kTopk = 6;

}  // namespace

int64_t slot_state_bytes(const Config &c, int64_t context) { return cache_bytes(c, context, false); }

int64_t cache_bytes(const Config &c, int64_t context, bool fp8, int extra) {
  if (context < 1 || context > c.max_position_embeddings) invariant("context outside max_position_embeddings");
  const int64_t lat = c.head_dim;
  int64_t bytes = static_cast<int64_t>(c.layers) * (c.window + extra) * lat * 2;
  for (int l = 0; l < c.layers; ++l) {
    const int r = c.ratio_of(l);
    if (!r) continue;
    const int64_t width = lat + (r == kCsaRatio ? c.idx_dim : 0);
    bytes += context / r * width * (fp8 ? 1 : 2);
    // Two FP32 streams (KV and gating). Overlap CSA keeps the previous block as well.
    const int overlap = r == kCsaRatio ? 2 : 1;
    bytes += 2 * 4 * (r * overlap + extra) * width * overlap;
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

Config Config::parse(const ModelConfig &mc) { return parse(mc.root()); }

Config Config::parse(const json::Value &root) {
  if (ModelConfig::need_str(root, "model_type") != "deepseek4") invariant("model_type must be deepseek4");
  const auto *text_config = root.get_object("text_config");
  const auto &t = text_config ? *text_config : root;
  // The device kernels and the hash router implement the Flash-0731 geometry only.
  auto integer = [&](const char *key, int expected) {
    const auto n = ModelConfig::need_int(t, key);
    if (n != expected) invariant(std::string(key) + " " + std::to_string(n) + " (want " + std::to_string(expected) + ")");
    return expected;
  };
  auto number = [&](const char *key, float expected) {
    const double n = ModelConfig::need_num(t, key);
    if (static_cast<float>(n) != expected) invariant(std::string(key) + " does not match DeepSeek-V4-Flash-0731");
    return n;
  };
  Config c;
  c.hidden = integer("hidden_size", kHidden);
  c.vocab = integer("vocab_size", 129280);
  c.layers = integer("num_hidden_layers", kLayers);
  c.max_position_embeddings = integer("max_position_embeddings", 1048576);
  c.rms_eps = number("rms_norm_eps", 1e-6f);
  c.experts = integer("n_routed_experts", kExperts);
  c.topk = integer("num_experts_per_tok", kTopk);
  c.moe_inter = integer("moe_intermediate_size", kInter);
  c.shared_experts = integer("n_shared_experts", 1);
  c.hash_layers = integer("hash_layer_count", 3);
  c.route_scale = number("routed_scaling_factor", 1.5f);
  c.route_floor = number("router_norm_floor", 6.103515625e-5f);
  if (ModelConfig::need_str(t, "router_score") != "sqrt_softplus") invariant("router_score must be sqrt_softplus");
  c.act_clamp = number("swiglu_clamp", 10.f);
  c.hc = integer("hc_mult", 4);
  c.hc_sinkhorn = integer("hc_sinkhorn_iters", 20);
  c.hc_eps = number("hc_eps", 1e-6f);
  c.hc_lag_pre = ModelConfig::need_bool(t, "hc_lag_pre");
  if (c.hc_lag_pre) invariant("hc_lag_pre must be false");
  c.heads = integer("num_attention_heads", 64);
  c.kv_heads = integer("num_key_value_heads", 1);
  c.head_dim = integer("head_dim", kernels::kCsaLat);
  c.q_rank = integer("q_lora_rank", 1024);
  c.o_groups = integer("o_groups", c.heads / kernels::kCsaHeadGroup);
  c.o_rank = integer("o_lora_rank", 1024);
  c.window = integer("sliding_window", kernels::kCsaWin);
  c.rope_dims = integer("rope_dims", kernels::kCsaRot);
  c.rope_base = number("rope_base", 10000.f);
  c.comp_rope_base = number("compress_rope_base", 160000.f);
  c.yarn_factor = number("yarn_factor", 16.f);
  c.yarn_orig_ctx = integer("yarn_original_context", 65536);
  c.yarn_beta_fast = number("yarn_beta_fast", 32.f);
  c.yarn_beta_slow = number("yarn_beta_slow", 1.f);
  const auto ratios = ModelConfig::need_ints(t, "compress_ratios");
  if (ratios.size() != kLayers) invariant("compress_ratios must have 43 entries");
  for (int l = 0; l < c.layers; ++l) {
    const int expected = l < 2 ? 0 : (l % 2 ? kHcaRatio : kCsaRatio);
    if (ratios[l] != expected) invariant("compress_ratios[" + std::to_string(l) + "] must be " + std::to_string(expected));
    c.ratios.push_back(expected);
  }
  c.idx_heads = integer("index_n_heads", kIdxHeads);
  c.idx_dim = integer("index_head_dim", kIdxDim);
  c.idx_topk = integer("index_topk", 512);
  c.bos = integer("bos_token_id", 0);
  c.eos = integer("eos_token_id", 1);
  return c;
}

// ---------------------------------------------------------------- XIQ.json
namespace {

[[noreturn]] void xiq_fail(const std::string &what) { throw std::runtime_error(std::string(kXiqManifest) + ": " + what); }

json::Value read_xiq(const std::string &dir) {
  namespace fs = std::filesystem;
  const fs::path p = fs::path(dir) / kXiqManifest;
  if (!fs::exists(p)) xiq_fail("missing (the routed experts' manifest, made by blueshift-bake gguf-pack-ds4)");
  json::Value root;
  std::string err;
  if (!json::parse(model::read_text_file(p.string()), root, &err) || !root.is_object()) xiq_fail("not a JSON object (" + err + ")");
  return root;
}

int64_t xiq_int(const json::Value &o, const char *key, const std::string &where) {
  const auto *x = o.get(key);
  if (!x || !x->is_int()) xiq_fail(where + key + " is missing or not an integer");
  int64_t n = 0;
  const auto result = std::from_chars(x->str.data(), x->str.data() + x->str.size(), n);
  if (result.ec != std::errc{} || n < 0) xiq_fail(where + key + " out of range");
  return n;
}

// These are the gate/up and down dispatch sets of moe_iq.cpp, respectively.
kernels::IqType xiq_type(const std::string &s, const std::string &where, bool down) {
  using kernels::IqType;
  if (s == "mxfp4") return IqType::mxfp4;
  if (s == "iq1_m") return IqType::iq1_m;
  if (s == "iq1_s") return IqType::iq1_s;
  if (s == "iq2_xxs") return IqType::iq2_xxs;
  if (s == "iq2_xs") return IqType::iq2_xs;
  if (s == "iq2_s" && !down) return IqType::iq2_s;
  if (s == "iq3_xxs" && down) return IqType::iq3_xxs;
  if (s == "iq3_s" && !down) return IqType::iq3_s;
  if (s == "iq4_xs") return IqType::iq4_xs;
  if (s == "q4_k") return IqType::q4_k;
  if (s == "q6_k" && down) return IqType::q6_k;
  xiq_fail(where + "unsupported " + (down ? "down" : "gate/up") + " type '" + s + "'");
}

}  // namespace

std::vector<LayerTypes> read_layer_types(const std::string &dir, int layers) {
  return parse_layer_types(read_xiq(dir), layers);
}

std::vector<LayerTypes> parse_layer_types(const json::Value &root, int layers) {
  const std::string *fmt = root.get_string("format");
  if (!fmt || *fmt != "XIQ1") xiq_fail("format must be XIQ1");
  for (const auto &[key, expected] : {std::pair{"first_layer", 0}, {"hidden", kHidden}, {"inter", kInter},
                                      {"experts", kExperts}, {"topk", kTopk}})
    if (xiq_int(root, key, "") != expected) xiq_fail(std::string(key) + " must be " + std::to_string(expected));

  struct Shard {
    int64_t size;
    std::vector<std::pair<int64_t, int64_t>> ranges;
  };
  std::map<std::string, Shard> shards;
  const auto *files = root.get_array("shards");
  if (!files || files->arr.empty()) xiq_fail("missing or empty shards");
  for (const auto &f : files->arr) {
    const auto *file = f.get_string("file");
    if (!file || file->empty()) xiq_fail("missing shard file");
    const int64_t size = xiq_int(f, "size", *file + " ");
    xiq_int(f, "mtime", *file + " ");
    if (!shards.emplace(*file, Shard{size, {}}).second) xiq_fail("duplicate shard " + *file);
  }

  const auto *arr = root.get_array("layers");
  if (!arr || layers != kLayers || arr->arr.size() != kLayers) xiq_fail("expected 43 layers");
  std::vector<LayerTypes> out(kLayers);
  for (const auto &e : arr->arr) {
    const int64_t l = xiq_int(e, "layer", "layers[]: ");
    const std::string where = "layer " + std::to_string(l) + ": ";
    if (l >= kLayers || xiq_int(e, "m", where) != l) xiq_fail(where + "invalid layer or slot");
    if (!out[l].gu.empty()) xiq_fail(where + "listed twice");
    const auto *gu = e.get_string("gu"), *dn = e.get_string("dn");
    if (!gu || !dn) xiq_fail(where + "missing gu or dn type");
    const auto gate_up = xiq_type(*gu, where, false);
    const auto down = xiq_type(*dn, where, true);
    auto part = [&](const char *name, kernels::IqType type) {
      const std::string id = where + name + " ";
      const auto *p = e.get_object(name);
      const auto *file = p ? p->get_string("file") : nullptr;
      if (!file || !shards.contains(*file)) xiq_fail(id + "references an unknown shard");
      auto &shard = shards.at(*file);
      const int64_t offset = xiq_int(*p, "offset", id), bytes = xiq_int(*p, "bytes", id);
      constexpr int64_t blocks = int64_t{kExperts} * kHidden * kInter / 256;
      if (bytes != blocks * kernels::iq_block_bytes(type)) xiq_fail(id + "bytes disagree with the quantization type");
      if (offset > shard.size - bytes) xiq_fail(id + "extends past its shard");
      shard.ranges.emplace_back(offset, offset + bytes);
    };
    part("gate", gate_up);
    part("up", gate_up);
    part("down", down);
    out[l] = {*gu, *dn};
  }
  for (auto &[path, shard] : shards) {
    auto &ranges = shard.ranges;
    std::sort(ranges.begin(), ranges.end());
    for (size_t i = 1; i < ranges.size(); ++i)
      if (ranges[i].first < ranges[i - 1].second) xiq_fail("overlapping expert ranges in " + path);
  }
  return out;
}

namespace {

std::string fmt_shape(const std::vector<int64_t> &v) {
  std::string s = "[";
  for (size_t i = 0; i < v.size(); ++i) s += (i ? ", " : "") + std::to_string(v[i]);
  return s + "]";
}

}  // namespace

std::vector<TensorSpec> tensor_specs(const Config &c) {
  std::vector<TensorSpec> out = {
      {"token_embd.weight", Component::embedding, DType::bf16, {c.vocab, c.hidden}},
      {"output.weight", Component::lm_head, DType::bf16, {c.vocab, c.hidden}},
      {"output_norm.weight", Component::norm, DType::f32, {c.hidden}},
      {"output_hc_fn.weight", Component::hyper_connection, DType::bf16, {c.hc, c.hc_width()}},
      {"output_hc_base.weight", Component::hyper_connection, DType::f32, {c.hc}},
      {"output_hc_scale.weight", Component::hyper_connection, DType::f32, {1}}};
  for (int l = 0; l < c.layers; ++l) {
    const auto A = Component::attention;
    const DType bf = DType::bf16, f32 = DType::f32;
    const int64_t H = c.hidden, D = c.head_dim, R = c.q_rank, IH = c.idx_heads, ID = c.idx_dim;
    std::vector<TensorSpec> w = {
        {"attn_norm.weight", Component::norm, f32, {H}},
        {"ffn_norm.weight", Component::norm, f32, {H}},
    };
    for (const char *hc : {"hc_attn_", "hc_ffn_"}) {
      const std::string p = hc;
      w.push_back({p + "fn.weight", Component::hyper_connection, bf, {c.hc_mixes(), c.hc_width()}});
      w.push_back({p + "base.weight", Component::hyper_connection, f32, {c.hc_mixes()}});
      w.push_back({p + "scale.weight", Component::hyper_connection, f32, {3}});
    }
    w.insert(w.end(), {
        {"attn_q_a.weight", A, bf, {R, H}},
        {"attn_q_a_norm.weight", A, f32, {R}},
        {"attn_q_b.weight", A, bf, {c.q_width(), R}},
        {"attn_kv.weight", A, bf, {D, H}},
        {"attn_kv_a_norm.weight", A, f32, {D}},
        {"attn_sinks.weight", A, f32, {c.heads}},
        {"attn_output_a.weight", A, bf, {c.o_width(), kernels::kCsaHeadGroup * D}},
        {"attn_output_b.weight", A, bf, {H, c.o_width()}},
    });
    const int ratio = c.ratio_of(l);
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
    const int64_t S = c.shared_inter();
    w.push_back({"ffn_gate_inp.weight", Component::router, bf, {c.experts, H}});
    if (c.is_hash_layer(l)) w.push_back({"ffn_gate_tid2eid.weight", Component::router, DType::i32, {c.vocab, c.topk}});
    else w.push_back({"exp_probs_b.bias", Component::router, f32, {c.experts}});
    w.push_back({"ffn_gate_shexp.weight", Component::shared_expert, bf, {S, H}});
    w.push_back({"ffn_up_shexp.weight", Component::shared_expert, bf, {S, H}});
    w.push_back({"ffn_down_shexp.weight", Component::shared_expert, bf, {H, S}});
    for (auto &t : w) {
      t.name = block_name(l, t.name);
      t.layer = l;
      out.push_back(std::move(t));
    }
  }
  return out;
}

void validate_gguf(const Config &cfg, const std::vector<model::GgufTensor> &tensors) {
  using model::GgmlType;
  std::map<std::string, const model::GgufTensor *> by_name;
  for (const auto &t : tensors)
    if (!by_name.emplace(t.name, &t).second) invariant("duplicate GGUF tensor " + t.name);
  auto take = [&](const std::string &name, const std::vector<int64_t> &dims) {
    const auto it = by_name.find(name);
    if (it == by_name.end()) invariant("missing GGUF tensor " + name);
    const auto &t = *it->second;
    by_name.erase(it);
    if (t.dims != dims) invariant(name + " has GGUF dimensions " + fmt_shape(t.dims) + ", expected " + fmt_shape(dims));
    return t.type;
  };
  for (const auto &t : tensor_specs(cfg)) {
    const auto type = take(t.name, {t.shape.rbegin(), t.shape.rend()});
    const auto expected = t.dtype == DType::i32 ? GgmlType::i32
                        : t.dtype == DType::f32 || t.comp == Component::hyper_connection ? GgmlType::f32
                        : t.comp == Component::router ? GgmlType::bf16 : GgmlType::q8_0;
    if (type != expected)
      invariant(t.name + " has GGUF type " + model::ggml_type_name(type) + ", expected " + model::ggml_type_name(expected));
  }
  for (int l = 0; l < cfg.layers; ++l) {
    const auto prefix = block_name(l, "ffn_");
    const std::vector<int64_t> gu{cfg.hidden, cfg.moe_inter, cfg.experts};
    const auto gate = take(prefix + "gate_exps.weight", gu);
    if (gate != take(prefix + "up_exps.weight", gu)) invariant(prefix + "gate and up types differ");
    const auto down = take(prefix + "down_exps.weight", {cfg.moe_inter, cfg.hidden, cfg.experts});
    xiq_type(model::ggml_type_name(gate), prefix, false);
    xiq_type(model::ggml_type_name(down), prefix, true);
  }
  if (!by_name.empty()) invariant("unexpected GGUF tensor " + by_name.begin()->first);
}

namespace {

class Deepseek4 final : public model::Arch {
 public:
  explicit Deepseek4(const ModelConfig &mc) : c_(Config::parse(mc)), fp8_(fp8_cache(mc)), tensors_(tensor_specs(c_)) {
    for (const auto &t : tensors_) roles_.emplace(t.name, model::TensorRole{t.comp, t.layer, -1});
    for (int l = 0; l < c_.layers; ++l)
      for (const char *name : {"ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight"})
        roles_.emplace(block_name(l, name), model::TensorRole{Component::routed_experts, l, -1});
  }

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

  model::TensorRole classify(std::string_view name) const override {
    const auto it = roles_.find(name);
    return it == roles_.end() ? model::TensorRole{} : it->second;
  }

  std::vector<std::string> validate(const model::Checkpoint &ck, std::vector<std::string> *) const override {
    std::vector<std::string> bad;
    for (const auto &w : tensors_) {
      const model::TensorInfo *t = ck.find(w.name);
      if (!t) bad.push_back("missing " + w.name);
      else if (t->dtype != w.dtype || t->shape != w.shape)
        bad.push_back(w.name + ": " + t->dtype_str + " " + fmt_shape(t->shape) + ", want " +
                      std::string(model::dtype_name(w.dtype)) + " " + fmt_shape(w.shape));
    }
    for (const auto &t : ck.tensors()) {
      const auto comp = classify(t.name).comp;
      if (comp == Component::other || comp == Component::routed_experts) bad.push_back("unexpected trunk tensor " + t.name);
    }
    try {
      (void)read_layer_types(ck.dir(), c_.layers);
    } catch (const std::exception &e) {
      bad.push_back(e.what());
    }
    return bad;
  }

  model::Budget budget(const model::Checkpoint &ck, const model::DeployParams &p) const override;

  std::vector<model::DenseSpec> dense_plan(const model::Checkpoint &ck, const model::DeployParams &p) const override {
    return deepseek4::dense_plan(c_, ck, p);
  }

 private:
  Config c_;
  bool fp8_;
  std::vector<TensorSpec> tensors_;
  std::map<std::string, model::TensorRole, std::less<>> roles_;
};

}  // namespace

std::vector<model::DenseSpec> dense_plan(const Config &c, const model::Checkpoint &ck, const model::DeployParams &p) {
  using S = model::DenseSpec;
  const int cards = p.cards;
  if (cards != 2 && cards != 4 && cards != 8) invariant("supported card counts are 2, 4 and 8");
  if (c.heads % (cards * kernels::kCsaHeadGroup) || c.o_groups % cards || c.vocab % (cards * 16) ||
      c.experts % cards || c.shared_inter() % (cards * 128) || !kernels::iq_tp_split_ok(c.moe_inter, cards))
    invariant("head groups, vocabulary or expert dimensions do not split across " + std::to_string(cards) + " cards");
  if (p.dense_bytes != 1 && p.dense_bytes != 2) invariant("dense_bytes must be 1 or 2");
  const auto mat = p.dense_bytes == 1 ? S::Store::i8 : S::Store::bf16;
  std::vector<S> out;
  for (const auto &t : tensor_specs(c)) {
    const auto *src = ck.find(t.name);
    if (!src) throw std::runtime_error("deepseek4 dense plan: missing " + t.name);
    if (src->shape != t.shape || src->dtype != t.dtype)
      throw std::runtime_error("deepseek4 dense plan: wrong shape or dtype for " + t.name);
    S sp;
    sp.name = t.name;
    sp.comp = t.comp;
    sp.layer = t.layer;
    switch (t.comp) {
      case Component::lm_head:
        sp.split = S::Split::rows;
        sp.store = mat;
        break;
      case Component::attention:
        // Q and grouped O_A keep the same whole groups. O_B reduces their contributions.
        if (t.name == block_name(t.layer, "attn_q_b.weight") || t.name == block_name(t.layer, "attn_output_a.weight"))
          sp.split = S::Split::rows;
        else if (t.name == block_name(t.layer, "attn_output_b.weight"))
          sp.split = S::Split::cols;
        if (t.dtype == DType::bf16) sp.store = mat;
        break;
      case Component::shared_expert:
        if (t.name.ends_with(".ffn_up_shexp.weight")) continue;
        if (t.name.ends_with(".ffn_gate_shexp.weight")) {
          sp.split = S::Split::rows;
          sp.append.push_back(block_name(t.layer, "ffn_up_shexp.weight"));
        } else {
          sp.split = S::Split::cols;
        }
        // moe_decode requires INT8 shared projections even with a BF16 attention trunk.
        sp.store = S::Store::i8;
        break;
      case Component::router:
        if (t.dtype == DType::i32) sp.split = S::Split::host;
        if (t.dtype == DType::bf16) sp.store = S::Store::bf16;
        break;
      default: break;  // embeddings, norms and mHC are replicated in their original layout
    }
    sp.row_scale_all = sp.split == S::Split::cols && sp.store == S::Store::i8;
    out.push_back(std::move(sp));
  }
  return out;
}

namespace {

model::Budget Deepseek4::budget(const model::Checkpoint &ck, const model::DeployParams &p) const {
  const int C = p.cards;
  if (p.kv_bytes != 2 || p.kv_v4) throw std::runtime_error("deepseek4 budget: the attention cache is bf16 (kv_bytes 2)");
  if (p.kv_shard == model::DeployParams::KvShard::tokens) throw std::runtime_error("deepseek4 budget: no token split");
  if (p.drafter && (C != 8 || p.seqs != 1)) throw std::runtime_error("deepseek4 budget: DSpark requires TP8 and one slot");
  // least_decode_step_bytes requests zero prior tokens.
  if (p.context < 0 || p.context > c_.max_position_embeddings || p.seqs < 1 || p.seqs > kBatchSlots || p.rows < 1)
    throw std::runtime_error("deepseek4 budget: expected 1..16 sequences, context 0..1048576 and positive rows");
  const auto plan = dense_plan(ck, p);
  const auto types = read_layer_types(ck.dir(), c_.layers);

  model::Budget b;
  // Include row, scale and allocation padding from the same slices the device loader uses.
  std::map<Component, model::BudgetRow> dense;
  for (const auto &s : load::dense_slices(ck, plan, C)) {
    const auto &sp = plan[s.spec];
    if (s.card != 0 || sp.split == model::DenseSpec::Split::host) continue;
    auto &row = dense[sp.comp];
    row.name = model::component_name(sp.comp);
    row.resident_bytes += s.bytes;
    row.step_bytes += sp.comp == Component::embedding ? 2.0 * p.rows * c_.hidden : s.payload;
  }
  for (auto &[comp, row] : dense) b.rows.push_back(std::move(row));
  const int64_t context = std::max(1, page_count(p.context)) * kPage;
  const double L = c_.layers, D = c_.head_dim;
  const double bytes = fp8_ ? 1.0 : 2.0;
  for (int l = 0; l < c_.layers; ++l) {
    if (c_.is_csa(l)) b.kv_bytes_per_token += (D + c_.idx_dim) * bytes / kCsaRatio;
    if (c_.is_hca(l)) b.kv_bytes_per_token += D * bytes / kHcaRatio;
  }
  const double win = L * std::min<int64_t>(p.context, c_.window) * D * 2.0;
  const double fixed = cache_bytes(c_, context, fp8_, rollback_rows(C, p.seqs)) - context * b.kv_bytes_per_token;
  const double pool = pool_pages(p.seqs, context) * kPage * b.kv_bytes_per_token;
  b.rows.push_back({"attention cache", fixed * p.seqs + pool, win * p.seqs,
                    "per-layer SWA windows, compressed latents, index keys and open blocks"});
  b.rows.push_back({"RoPE", 2.0 * context * c_.rope_dims * 4, 2.0 * c_.rope_dims * 4, "plain and compressed tables"});

  if (p.drafter) {
    // One draft reads the dense weights and up to six routed experts per row and layer.
    constexpr double experts = 3.0 * 3 * 256 * 4096 * 256 * 17 / 32;
    const double active = std::min(DSpark::max_depth, std::max(1, p.rows - 1)) * 6.0 / 256;
    b.rows.push_back({"DSpark", DSpark::reserve_gib * (1ull << 30), 1388173724.0 - experts + experts * active,
                      "TP8 0731 weights, cache and scratch. Assumes distinct routes."});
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
  p.has = {C::moe_runtime_cards, C::expert_tiering, C::moe_numerics, C::step_graphs};
  p.reads = {"XEN_MTP", "XEN_SPLIT_FLUSH"};
  p.setup_key = "XEN_Q38_TP";
  p.max_context = 1048576;
  p.narrow = {
      {.key = "XEN_SLOTS", .hi = kBatchSlots},
      {.key = "XEN_Q38_TP", .without = {"1"}, .why = "deepseek4 runs on 2, 4 or 8 cards"},
      {.key = "XEN_KV_SPLIT", .without = {"tokens"}, .why = "deepseek4 splits queries and replicates the KV latent"},
      // moe_numerics exposes --dense-bytes. Other architectures' expert formats do not apply to XIQ.
      {.key = "XEN_PREFILL_MOE", .without = {"w4a8", "w4a16", "w4a16-fast"}, .why = "deepseek4 uses XIQ for prefill"},
      {.key = "XEN_W8_EXPERT_ACT", .without = {"int8"}, .why = "deepseek4 has no W8 experts"},
      {.key = "XEN_PREFILL_DENSE", .without = {"w8a8", "w8a16"}, .why = "deepseek4 uses the packed projection types for prefill"},
      {.key = "XEN_DECODE_MOE", .without = {"auto", "w4a8"}, .why = "deepseek4 uses the expert types in XIQ.json"},
      {.key = "XEN_GDN_W4", .without = {"int4", "int4-qkvz", "bf16"}, .why = "deepseek4 has no GDN layers"},
  };
  return p;
}

model::ArchEntry entry() {
  return {
      "deepseek4",
      "DeepSeek-V4-Flash-0731 (deepseek4): SWA / CSA-4+LID / HCA-128 attention, 256-expert MoE (3 hash-routed layers), non-lagged mHC + output_hc head",
      "DeepSeek-V4-Flash MoE",
      "deepseek4",
      [](const ModelConfig &mc) { return mc.model_type() == "deepseek4"; },
      [](const ModelConfig &mc) -> std::unique_ptr<model::Arch> { return std::make_unique<Deepseek4>(mc); },
      settings_profile,
      "DeepSeek-V4-Flash MoE",
  };
}

}  // namespace xenithium::arch::deepseek4
