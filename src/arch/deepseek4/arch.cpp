#include "xenithium/arch/deepseek4/arch.hpp"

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

int64_t slot_state_bytes(const Config &c, int64_t context) {
  if (context < 1 || context > c.max_position_embeddings) invariant("context outside max_position_embeddings");
  const int64_t lat = c.head_dim;
  int64_t bytes = static_cast<int64_t>(c.layers) * c.window * lat * 2;
  for (int l = 0; l < c.layers; ++l) {
    const int r = c.ratio_of(l);
    if (!r) continue;
    const int64_t width = lat + (r == kCsaRatio ? c.idx_dim : 0);
    bytes += context / r * width * 2;
    // Two FP32 streams (KV and gating). Overlap CSA keeps the previous block as well.
    bytes += 2 * 4 * r * width * (r == kCsaRatio ? 4 : 1);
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
  c.route_floor = number("router_norm_floor", 1e-20f);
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
  if (!fs::exists(p)) xiq_fail("missing (the routed experts' manifest, made by xenithium-bake gguf-pack-ds4)");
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
  const json::Value root = read_xiq(dir);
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
  std::vector<TensorSpec> out = {{"token_embd.weight", Component::embedding, DType::bf16, {c.vocab, c.hidden}},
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
    for (const TensorSpec &x : std::initializer_list<TensorSpec>{
             {"attn_q_a.weight", A, bf, {R, H}},
             {"attn_q_a_norm.weight", A, f32, {R}},
             {"attn_q_b.weight", A, bf, {c.q_width(), R}},
             {"attn_kv.weight", A, bf, {D, H}},
             {"attn_kv_a_norm.weight", A, f32, {D}},
             {"attn_sinks.weight", A, f32, {c.heads}},
             {"attn_output_a.weight", A, bf, {c.o_width(), kernels::kCsaHeadGroup * D}},
             {"attn_output_b.weight", A, bf, {H, c.o_width()}},
         })
      w.push_back(x);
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

namespace {

class Deepseek4 final : public model::Arch {
 public:
  explicit Deepseek4(Config c) : c_(std::move(c)), tensors_(tensor_specs(c_)) {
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
  std::vector<TensorSpec> tensors_;
  std::map<std::string, model::TensorRole, std::less<>> roles_;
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
