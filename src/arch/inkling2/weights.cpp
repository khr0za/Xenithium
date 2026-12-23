// Parts derived from Basalt (https://github.com/jesdga95/basalt), MIT License, Copyright (c) 2026 Jesús Gulfo.
#include "weights.hpp"

#include <algorithm>
#include <stdexcept>
#include <string>
#include <thread>

namespace xenithium::arch::inkling2 {
namespace {

using kernels::RefDims;
using kernels::RefLayerWeights;
using model::BasaltFile;
using model::BasaltTensor;

[[noreturn]] void bad(const BasaltFile &pack, const std::string &name, const std::string &why) {
  throw std::runtime_error(pack.path() + ": tensor " + name + " " + why);
}

// The tensor `name` of `type` with `rows` x `cols` elements (cols = the innermost dimension). An F32 tensor passes on
// its element count, as in Basalt: the pack stores some of them flat.
const BasaltTensor &tensor(const BasaltFile &pack, const std::string &name, int type, int64_t rows, int64_t cols) {
  const BasaltTensor *t = pack.tensor(name);
  if (!t) bad(pack, name, "is missing");
  if (t->type != type) bad(pack, name, "has type " + std::to_string(t->type) + ", expected " + std::to_string(type));
  if (t->elems() != rows * cols || (rows > 1 && type != model::kBasaltTypeF32 && t->row_elems() != cols))
    bad(pack, name, "does not hold " + std::to_string(rows) + " rows of " + std::to_string(cols));
  return *t;
}

const float *f32(const BasaltFile &pack, const std::string &name, int64_t rows, int64_t cols) {
  return reinterpret_cast<const float *>(pack.tensor_data(tensor(pack, name, model::kBasaltTypeF32, rows, cols)));
}

const uint8_t *q8(const BasaltFile &pack, const std::string &name, int64_t rows, int64_t cols) {
  return pack.tensor_data(tensor(pack, name, model::kBasaltTypeQ8, rows, cols));
}

const float *widen(const BasaltFile &pack, BoundWeights &w, const std::string &name, int64_t rows, int64_t cols) {
  const uint16_t *src = reinterpret_cast<const uint16_t *>(pack.tensor_data(tensor(pack, name, model::kBasaltTypeBf16, rows, cols)));
  std::vector<float> &dst = w.widened.emplace_back(static_cast<size_t>(rows * cols));
  for (size_t i = 0; i < dst.size(); ++i) dst[i] = kernels::i2_bf16(src[i]);
  return dst.data();
}

RefDims read_dims(const BasaltFile &pack) {
  RefDims d;
  auto i = [&](const char *key) { return static_cast<int>(pack.kv_int(std::string("inkling2.") + key)); };
  auto f = [&](const char *key, double fallback) { return static_cast<float>(pack.kv_num_or(std::string("inkling2.") + key, fallback)); };
  d.E = i("embedding_length");
  d.Hq = i("attention.head_count");
  d.Hkv = i("attention.head_count_kv");
  d.D = i("attention.key_length");
  d.R = i("attention.relative_length");
  d.F = i("expert_feed_forward_length");
  d.experts = i("expert_count");
  d.topk = i("expert_used_count");
  d.layers = i("block_count");
  d.vocab = static_cast<int>(pack.vocab());
  d.rel = i("attention.relative_extent");
  d.window = i("attention.sliding_window");
  d.rank = i("loop.gate_rank");
  d.core_begin = i("loop.start");
  d.core_end = i("loop.end");
  d.passes = static_cast<int>(pack.kv_int_or("inkling2.loop.count", 1));
  d.block = i("attn_res.block_size");
  d.eps = f("attention.layer_norm_rms_epsilon", 1e-6);
  d.qk_clip = f("attention.qk_clip", d.qk_clip);
  d.rel_clip = f("attention.relative_clip", d.rel_clip);
  d.log_floor = f("attention.log_scale_floor", d.log_floor);
  d.log_alpha = f("attention.log_scale_alpha", d.log_alpha);
  d.expert_scale = f("expert_weights_scale", 1.0);
  d.gate_cap = f("expert_gate_softcap", d.gate_cap);
  d.up_cap = f("expert_up_softcap", d.up_cap);
  d.logit_cap = f("final_logit_softcapping", d.logit_cap);
  if (pack.kv_int("inkling2.shortconv.l_cache") != kernels::kI2Conv)
    throw std::runtime_error(pack.path() + ": inkling2.shortconv.l_cache is not 4");
  // the layout the kernels are built for
  if (d.E != 2304 || d.Hq != 24 || d.Hkv != 8 || d.D != 128 || d.R != 16 || d.rel != 1024 || d.window != d.rel || d.F % 64 || d.topk != 8 ||
      d.experts != 128 || d.core_begin <= 0 || d.core_begin >= d.core_end || d.core_end > d.layers || d.core_begin % d.block ||
      d.core_end % d.block || d.passes < 1 || d.rank <= 0)
    throw std::runtime_error(pack.path() + ": an Inkling 2 layout this engine does not run (width 2304, 24 query and 8 key/value heads "
                                           "of 128, relative states of 16 over 1,024 positions, 8 of 128 experts, a loop on block boundaries)");
  return d;
}

// inkling2.attention.sliding_window_pattern[layer]: true = a window layer.
std::vector<bool> window_pattern(const BasaltFile &pack, int layers) {
  const json::Value *p = pack.gguf_kv().get("inkling2.attention.sliding_window_pattern");
  if (!p || !p->is_array() || static_cast<int>(p->arr.size()) != layers)
    throw std::runtime_error(pack.path() + ": inkling2.attention.sliding_window_pattern does not list every layer");
  std::vector<bool> v;
  for (const json::Value &x : p->arr) v.push_back(x.is_number() ? x.num != 0 : x.b);
  return v;
}

void quantize_head(const BasaltFile &pack, BoundWeights &w, int threads) {
  const RefDims &d = w.dims;
  const uint16_t *src = reinterpret_cast<const uint16_t *>(pack.tensor_data(tensor(pack, "output.weight", model::kBasaltTypeBf16, d.vocab, d.E)));
  const size_t row_bytes = kernels::i2_q8_0_row_bytes(d.E);
  w.head_q8.resize(static_cast<size_t>(d.vocab) * row_bytes);
  const int n = threads > 0 ? threads : std::max(1u, std::thread::hardware_concurrency());
  std::vector<std::thread> pool;
  for (int t = 0; t < n; ++t)
    pool.emplace_back([&, t] {
      std::vector<float> row(static_cast<size_t>(d.E));
      for (int64_t r = t; r < d.vocab; r += n) {
        const uint16_t *s = src + r * d.E;
        for (int c = 0; c < d.E; ++c) row[static_cast<size_t>(c)] = kernels::i2_bf16(s[c]);
        kernels::i2_q8_0_quantize_row(row.data(), d.E, w.head_q8.data() + static_cast<size_t>(r) * row_bytes);
      }
    });
  for (std::thread &t : pool) t.join();
}

}  // namespace

Shard BoundWeights::single_card() const { return {{0, dims.Hq}, {0, dims.Hkv}, {0, dims.F}, {0, dims.vocab}}; }

std::unique_ptr<BoundWeights> bind_weights(const BasaltFile &pack, int threads) {
  auto w = std::make_unique<BoundWeights>();
  const RefDims &d = w->dims = read_dims(pack);
  const std::vector<bool> window = window_pattern(pack, d.layers);
  const int64_t E = d.E, qd = int64_t{d.Hq} * d.D, kd = int64_t{d.Hkv} * d.D;

  w->ref.token_embd = reinterpret_cast<const uint16_t *>(pack.tensor_data(tensor(pack, "token_embd.weight", model::kBasaltTypeBf16, d.vocab, E)));
  w->ref.token_embd_norm = f32(pack, "token_embd_norm.weight", 1, E);
  w->ref.output_norm = f32(pack, "output_norm.weight", 1, E);
  w->ref.output_query = f32(pack, "output_res_query.weight", 1, E);

  if (static_cast<int>(pack.expert_layers().size()) != d.layers) throw std::runtime_error(pack.path() + ": experts.layout does not list every layer");
  w->ref.layers.resize(static_cast<size_t>(d.layers));
  static const char *const kStreams[kernels::kI2Streams] = {"q", "k", "v", "ffn"};
  for (int l = 0; l < d.layers; ++l) {
    RefLayerWeights &lw = w->ref.layers[static_cast<size_t>(l)];
    const std::string b = "blk." + std::to_string(l) + ".";
    lw.global = !window[static_cast<size_t>(l)];
    if (l > 0) lw.attn_query = f32(pack, b + "attn_res_query.weight", lw.global ? 3 : 1, E);
    if (lw.global) {
      lw.attn_norm[0] = f32(pack, b + "attn_q_inp_norm.weight", 1, E);
      lw.attn_norm[1] = f32(pack, b + "attn_k_inp_norm.weight", 1, E);
      lw.attn_norm[2] = f32(pack, b + "attn_v_inp_norm.weight", 1, E);
      lw.wk_taps = q8(pack, b + "attn_k_conv_proj.weight", int64_t{d.Hkv} * kernels::kI2Conv, E);
      lw.wv_taps = q8(pack, b + "attn_v_conv_proj.weight", int64_t{d.Hkv} * kernels::kI2Conv, E);
    } else {
      lw.attn_norm[0] = lw.attn_norm[1] = lw.attn_norm[2] = f32(pack, b + "attn_norm.weight", 1, E);
    }
    lw.wq = q8(pack, b + "attn_q.weight", qd, E);
    lw.wrel = q8(pack, b + "attn_rel.weight", int64_t{d.Hq} * d.R, E);
    lw.wgate = q8(pack, b + "attn_gate.weight", qd, E);
    lw.wsink = q8(pack, b + "attn_sink.weight", d.Hq, E);
    lw.wk = q8(pack, b + "attn_k.weight", kd, E);
    lw.wv = q8(pack, b + "attn_v.weight", kd, E);
    lw.wo = q8(pack, b + "attn_output.weight", E, qd);
    lw.q_clip = f32(pack, b + "attn_q_clip.weight", d.Hq, d.D);
    lw.rel_clip = f32(pack, b + "attn_rel_clip.weight", d.Hq, d.R);
    lw.rel_table = f32(pack, b + "attn_rel_bias.weight", d.R, d.rel);
    lw.k_conv = f32(pack, b + "attn_k_conv.weight", kd, kernels::kI2Conv);
    lw.v_conv = f32(pack, b + "attn_v_conv.weight", kd, kernels::kI2Conv);
    lw.attn_post_conv = f32(pack, b + "attn_post_conv.weight", E, kernels::kI2Conv);
    lw.ffn_post_conv = f32(pack, b + "ffn_post_conv.weight", E, kernels::kI2Conv);
    lw.ffn_query = f32(pack, b + "ffn_res_query.weight", 1, E);
    lw.ffn_norm = f32(pack, b + "ffn_norm.weight", 1, E);
    lw.router = f32(pack, b + "ffn_gate_inp.weight", d.experts, E);
    lw.router_bias = f32(pack, b + "exp_probs_b.bias", 1, d.experts);
    if (l >= d.core_begin && l < d.core_end) {
      lw.msg_query = f32(pack, b + "loop_msg_query.weight", kernels::kI2Streams, E);
      for (int s = 0; s < kernels::kI2Streams; ++s) {
        const std::string c = b + "loop_" + kStreams[s] + "_ctrl_";
        lw.ctrl_down[s] = widen(pack, *w, c + "down.weight", d.rank, 2 * E);
        lw.ctrl_gain[s] = widen(pack, *w, c + "gain.weight", E, d.rank);
        lw.ctrl_forget[s] = widen(pack, *w, c + "forget.weight", E, d.rank);
      }
    }
    const model::BasaltExpertLayer &el = pack.expert_layers()[static_cast<size_t>(l)];
    lw.gu_type = el.gate_up_type;
    lw.d_type = el.down_type;
    lw.blob_bytes = el.blob_bytes;
    lw.experts = pack.expert(l, 0);
    if (kernels::i2_expert_layout(lw.gu_type, lw.d_type, d.E, d.F).bytes != lw.blob_bytes)
      throw std::runtime_error(pack.path() + ": experts.layout layer " + std::to_string(l) + " has " + std::to_string(lw.blob_bytes) +
                               " bytes per expert, not the size of its types");
  }
  quantize_head(pack, *w, threads);
  w->ref.head = w->head_q8.data();
  return w;
}

}  // namespace xenithium::arch::inkling2
