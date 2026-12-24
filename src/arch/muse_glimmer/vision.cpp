// Xenithium · Muse Glimmer 1.5's image input on the host (vision.hpp).
// Changed by khr0za. The configuration and the tables come from munikor's Muse port in Niluthon/Xenithium (pull request 96).
#include "xenithium/arch/muse_glimmer/vision.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>

#include "xenithium/kernels/pack.hpp"

namespace xenithium::arch::muse_glimmer {

namespace {

[[noreturn]] void bad(const std::string &what) { throw std::runtime_error("muse_glimmer vision_config: " + what); }

int size_of(const json::Value &obj, const char *key) {
  const int64_t v = model::ModelConfig::need_int(obj, key);
  if (v < 1 || v > (1ll << 31) - 1) bad(std::string(key) + " out of range");
  return static_cast<int>(v);
}

// One axis of the position table's bilinear sample at half-pixel centres; a tap outside the table has weight 0.
struct Tap {
  int index = 0;
  float weight = 0;
};
std::array<Tap, 2> axis_taps(int i, int size, int side) {
  const float s = (static_cast<float>(i) + 0.5f) * (static_cast<float>(side) / static_cast<float>(size)) - 0.5f;
  const float lo = std::floor(s), frac = s - lo;
  const auto tap = [&](int at, float w) { return Tap{std::clamp(at, 0, side - 1), at >= 0 && at < side ? w : 0.0f}; };
  return {tap(static_cast<int>(lo), 1.0f - frac), tap(static_cast<int>(lo) + 1, frac)};
}

}  // namespace

VisionConfig VisionConfig::parse(const model::ModelConfig &mc) {
  VisionConfig c;
  const json::Value *v = mc.root().get("vision_config");
  if (!v || !v->is_object() || model::ModelConfig::str_or(*v, "model_type", "") != "muse_glimmer_vision") return c;
  c.present = true;
  c.layers = size_of(*v, "num_hidden_layers"), c.hidden = size_of(*v, "hidden_size");
  c.heads = size_of(*v, "num_attention_heads"), c.inter = size_of(*v, "intermediate_size");
  c.patch = size_of(*v, "patch_size"), c.temporal = size_of(*v, "patch_temporal"), c.merge = size_of(*v, "merge_size");
  c.side = size_of(*v, "pos_emb_height");
  c.eps = model::ModelConfig::need_num(*v, "layer_norm_eps");
  c.rope_theta = model::ModelConfig::need_num(model::ModelConfig::need(*v, "rope_parameters"), "rope_theta");
  for (const std::string &t : model::ModelConfig::need_strs(*v, "layer_types")) {
    if (t != "full_attention" && t != "window_attention") bad("layer_types: " + t);
    c.full.push_back(t == "full_attention");
  }
  c.merged = size_of(mc.root(), "out_hidden_size"), c.projector = size_of(mc.root(), "projector_hidden_size");
  c.text_hidden = size_of(mc.text(), "hidden_size");
  c.image_token = size_of(mc.root(), "image_token_id");
  if (static_cast<int>(c.full.size()) != c.layers) bad("layer_types: want one entry per layer");
  if (size_of(*v, "pos_emb_width") != c.side) bad("the position table is not square");
  if (model::ModelConfig::need_str(*v, "hidden_act") != "gelu" || model::ModelConfig::need_str(mc.root(), "projector_hidden_act") != "gelu")
    bad("hidden_act / projector_hidden_act (gelu is served)");
  if (c.hidden % c.heads || c.head_dim() % 4) bad("hidden_size / num_attention_heads is not a multiple of 4");
  if (c.merged != c.hidden * c.merge * c.merge) bad("out_hidden_size is not hidden_size x merge_size^2");
  return c;
}

model::VisionConfig VisionConfig::store_config() const {
  model::VisionConfig s;
  s.present = true;
  s.depth = layers, s.hidden = hidden, s.heads = heads, s.inter = inter, s.out_hidden = text_hidden;
  s.patch = patch, s.merge = merge, s.temporal = temporal;
  s.image_token = image_token, s.image_open = "<|image_start|>", s.image_close = "<|image_end|>";
  return s;
}

void smart_resize(int height, int width, int cell, int max_tokens, int &out_h, int &out_w) {
  double gh = static_cast<double>(height) / cell, gw = static_cast<double>(width) / cell;
  const double ratio = gw / gh, want = static_cast<double>(height) / width;
  if (gh * gw > max_tokens) gh = std::sqrt(max_tokens / ratio), gw = gh * ratio;
  int best_h = 0, best_w = 0;
  double best = 0;
  for (const double h : {std::floor(gh), std::ceil(gh)})
    for (const double w : {std::floor(gw), std::ceil(gw)}) {
      if (h < 1 || w < 1 || h * w > max_tokens) continue;
      const double off = std::fabs(h / w - want);
      if (best_h && (off > best || (off == best && h * w <= static_cast<double>(best_h) * best_w))) continue;
      best = off, best_h = static_cast<int>(h), best_w = static_cast<int>(w);
    }
  if (!best_h) {  // an image thinner than a cell, or one row or column longer than the cap
    best_h = std::clamp(static_cast<int>(std::nearbyint(gh)), 1, max_tokens);
    best_w = std::clamp(static_cast<int>(std::nearbyint(gw)), 1, max_tokens / best_h);
  }
  out_h = best_h * cell, out_w = best_w * cell;
}

PatchOrder patch_order(int gh, int gw, int window) {
  PatchOrder o;
  o.source.reserve(static_cast<size_t>(gh) * gw);
  o.slot.resize(static_cast<size_t>(gh) * gw);
  for (int r0 = 0; r0 < gh; r0 += window)
    for (int c0 = 0; c0 < gw; c0 += window) {
      o.windows.push_back(static_cast<int32_t>(o.source.size()));
      for (int r = r0; r < std::min(r0 + window, gh); ++r)
        for (int c = c0; c < std::min(c0 + window, gw); ++c) {
          o.slot[static_cast<size_t>(r) * gw + c] = static_cast<int32_t>(o.source.size());
          o.source.push_back(r * gw + c);
        }
    }
  o.windows.push_back(static_cast<int32_t>(o.source.size()));
  return o;
}

void patchify(const VisionConfig &vc, const util::Image &img, model::VisionInput &out, util::Workers &workers) {
  const int P = vc.patch, gh = img.h / P, gw = img.w / P, pd = vc.patch_dim(), frame = pd / vc.temporal;
  out.gh = gh, out.gw = gw, out.height = img.h, out.width = img.w, out.video = false;
  uint16_t lut[256];
  for (int v = 0; v < 256; ++v) lut[v] = kernels::bf16_bits((static_cast<float>(v) - 127.5f) / 127.5f);
  const PatchOrder order = patch_order(gh, gw, vc.side);
  out.patches.clear(), out.patches.resize(order.source.size() * static_cast<size_t>(pd));
  workers.for_ranges(static_cast<int64_t>(order.source.size()), 256, [&](int64_t s0, int64_t s1) {
    for (int64_t s = s0; s < s1; ++s) {
      const int src = order.source[static_cast<size_t>(s)], r = src / gw, c = src % gw;
      uint16_t *dst = out.patches.data() + static_cast<size_t>(s) * pd;
      for (int ch = 0; ch < 3; ++ch)
        for (int y = 0; y < P; ++y) {
          const uint8_t *px = img.rgb.data() + (static_cast<size_t>(r * P + y) * img.w + c * P) * 3 + ch;
          for (int x = 0; x < P; ++x) dst[(ch * P + y) * P + x] = lut[px[x * 3]];
        }
      for (int t = 1; t < vc.temporal; ++t) std::copy_n(dst, frame, dst + t * frame);
    }
  });
}

PatchTables patch_tables(const VisionConfig &vc, int gh, int gw, const PatchOrder &order) {
  PatchTables t;
  const size_t n = order.source.size();
  const int half = vc.head_dim() / 2, nf = half / 2, side = vc.side;
  std::vector<float> inv(static_cast<size_t>(nf));
  for (int j = 0; j < nf; ++j) inv[static_cast<size_t>(j)] = 1.0f / std::pow(static_cast<float>(vc.rope_theta), static_cast<float>(2 * j) / static_cast<float>(half));
  t.pos_idx.resize(n * 4), t.pos_w.resize(n * 4);
  t.cos.resize(n * half), t.sin.resize(n * half);
  for (size_t s = 0; s < n; ++s) {
    const int src = order.source[s], r = src / gw, c = src % gw;
    // The model's own code samples the table on the grid with its sides exchanged (gw rows of gh) and reads the samples
    // in the patches' order. On an image that is not square a patch then takes another place's position. Copied as it is.
    const auto v = axis_taps(src / gh, gw, side), h = axis_taps(src % gh, gh, side);
    for (int a = 0; a < 2; ++a)
      for (int b = 0; b < 2; ++b) {
        t.pos_idx[s * 4 + static_cast<size_t>(a * 2 + b)] = v[static_cast<size_t>(a)].index * side + h[static_cast<size_t>(b)].index;
        t.pos_w[s * 4 + static_cast<size_t>(a * 2 + b)] = v[static_cast<size_t>(a)].weight * h[static_cast<size_t>(b)].weight;
      }
    for (int j = 0; j < nf; ++j) {  // positions start at 1
      const float ac = static_cast<float>(c + 1) * inv[static_cast<size_t>(j)], ar = static_cast<float>(r + 1) * inv[static_cast<size_t>(j)];
      t.cos[s * half + j] = std::cos(ac), t.sin[s * half + j] = std::sin(ac);
      t.cos[s * half + nf + j] = std::cos(ar), t.sin[s * half + nf + j] = std::sin(ar);
    }
  }
  const int M = vc.merge;
  t.merge.reserve(n);
  for (int r = 0; r < gh; r += M)
    for (int c = 0; c < gw; c += M)
      for (int y = 0; y < M; ++y)
        for (int x = 0; x < M; ++x) t.merge.push_back(order.slot[static_cast<size_t>(r + y) * gw + c + x]);
  return t;
}

}  // namespace xenithium::arch::muse_glimmer
