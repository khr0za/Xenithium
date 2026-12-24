// Changed by khr0za.
// The host side of nemochonk's image input: the configuration and mistral-common's image processor (vision.hpp).
#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>

#include "xenithium/arch/nemochonk/vision.hpp"
#include "xenithium/kernels/pack.hpp"
#include "xenithium/util/workers.hpp"

namespace xenithium::arch::nemochonk {

using model::ModelConfig;

VisionConfig VisionConfig::parse(const ModelConfig &cfg) {
  VisionConfig c;
  const json::Value *v = cfg.root().get_object("vision_encoder");
  if (!v) return c;
  const auto need = [&](const char *key) { return static_cast<int>(ModelConfig::need_int(*v, key)); };
  c.present = true;
  c.hidden = need("hidden_size"), c.inter = need("intermediate_size"), c.layers = need("num_hidden_layers"), c.heads = need("num_attention_heads");
  c.patch = need("patch_size"), c.merge = need("spatial_merge_size"), c.max_side = need("max_image_size");
  c.theta = ModelConfig::num_or(*v, "rope_theta", 10000.0);
  c.mm_norm_eps = ModelConfig::num_or(cfg.root(), "norm_eps", 1e-5);
  const json::Value *tanh = v->get("projector_gelu_tanh_approximate");
  c.gelu_tanh = tanh && tanh->is_bool() && tanh->b;
  c.text_hidden = static_cast<int>(ModelConfig::need_int(cfg.root(), "dim"));
  c.image_token = need("image_token_id"), c.break_token = need("image_break_token_id"), c.end_token = need("image_end_token_id");
  if (ModelConfig::str_or(*v, "mm_projector_id", "") != "patch_merge" || need("num_channels") != 3 || c.hidden % c.heads || c.head_dim() % 4)
    throw std::runtime_error("nemochonk: this vision_encoder is not one the engine runs");
  return c;
}

ImageGrid image_grid(const VisionConfig &vc, int width, int height, int64_t max_pixels) {
  double w = width, h = height;
  const double ratio = std::max(h / vc.max_side, w / vc.max_side);
  if (ratio > 1) w = std::max(std::nearbyint(w / ratio), 1.0), h = std::max(std::nearbyint(h / ratio), 1.0);  // half to even, as Python's round
  if (w * h > static_cast<double>(max_pixels)) {
    const double s = std::sqrt(static_cast<double>(max_pixels) / (w * h));
    w = std::max(std::floor(w * s), 1.0), h = std::max(std::floor(h * s), 1.0);
  }
  return {.w = (static_cast<int>(w) - 1) / vc.cell() + 1, .h = (static_cast<int>(h) - 1) / vc.cell() + 1};
}

int max_patches(const VisionConfig &vc, int64_t max_pixels) {
  int most = 1;  // over the widths, the tallest image under the cap
  for (int w = 1; w <= vc.max_side; ++w) {
    const auto h = static_cast<int>(std::min<int64_t>(vc.max_side, std::max<int64_t>(1, max_pixels / w)));
    most = std::max(most, ((w - 1) / vc.cell() + 1) * ((h - 1) / vc.cell() + 1));
  }
  return most * vc.merge * vc.merge;
}

namespace {

// cv2.INTER_CUBIC on fp32 samples along one axis: four taps (a = -0.75) per output, no antialiasing, the edge repeated.
struct CubicTaps {
  std::vector<std::array<int, 4>> at;
  std::vector<std::array<float, 4>> w;
  CubicTaps(int src, int dst) : at(static_cast<size_t>(dst)), w(static_cast<size_t>(dst)) {
    const double scale = 1.0 / (static_cast<double>(dst) / src);
    for (int i = 0; i < dst; ++i) {
      float x = static_cast<float>((i + 0.5) * scale - 0.5);
      const int s = static_cast<int>(std::floor(x));
      x -= static_cast<float>(s);
      constexpr float a = -0.75f;
      auto &c = w[static_cast<size_t>(i)];
      c[0] = ((a * (x + 1) - 5 * a) * (x + 1) + 8 * a) * (x + 1) - 4 * a;
      c[1] = ((a + 2) * x - (a + 3)) * x * x + 1;
      c[2] = ((a + 2) * (1 - x) - (a + 3)) * (1 - x) * (1 - x) + 1;
      c[3] = 1.f - c[0] - c[1] - c[2];
      for (int k = 0; k < 4; ++k) at[static_cast<size_t>(i)][static_cast<size_t>(k)] = std::clamp(s - 1 + k, 0, src - 1);
    }
  }
};

}  // namespace

std::vector<uint16_t> image_patches(const VisionConfig &vc, const util::Image &img, ImageGrid g) {
  constexpr std::array<float, 3> mean = {0.48145466f, 0.4578275f, 0.40821073f}, dev = {0.26862954f, 0.26130258f, 0.27577711f};
  const int W = g.w * vc.cell(), H = g.h * vc.cell(), P = vc.patch, gw = g.w * vc.merge;
  const CubicTaps tx(img.w, W), ty(img.h, H);
  const bool same_w = W == img.w, same_h = H == img.h;
  util::Workers &workers = util::media_workers();
  std::vector<float> rows(static_cast<size_t>(img.h) * W * 3);
  workers.for_ranges(img.h, 16, [&](int64_t y0, int64_t y1) {
    for (int64_t y = y0; y < y1; ++y) {
      const uint8_t *in = img.rgb.data() + static_cast<size_t>(y) * img.w * 3;
      float *out = rows.data() + static_cast<size_t>(y) * W * 3;
      for (int x = 0; x < W; ++x)
        for (int c = 0; c < 3; ++c) {
          if (same_w) {
            out[x * 3 + c] = in[x * 3 + c];
            continue;
          }
          const auto &at = tx.at[static_cast<size_t>(x)];
          const auto &w = tx.w[static_cast<size_t>(x)];
          out[x * 3 + c] = in[at[0] * 3 + c] * w[0] + in[at[1] * 3 + c] * w[1] + in[at[2] * 3 + c] * w[2] + in[at[3] * 3 + c] * w[3];
        }
    }
  });
  std::vector<uint16_t> patches(static_cast<size_t>(g.h) * vc.merge * gw * vc.patch_dim());
  workers.for_ranges(H, P, [&](int64_t y0, int64_t y1) {
    for (int64_t y = y0; y < y1; ++y) {
      const auto &at = ty.at[static_cast<size_t>(y)];
      const auto &w = ty.w[static_cast<size_t>(y)];
      const float *r[4];
      for (size_t k = 0; k < 4; ++k) r[k] = rows.data() + static_cast<size_t>(at[k]) * W * 3;
      const float *own = rows.data() + static_cast<size_t>(std::min<int64_t>(y, img.h - 1)) * W * 3;
      uint16_t *line = patches.data() + static_cast<size_t>(y / P) * gw * vc.patch_dim();
      for (int x = 0; x < W; ++x)
        for (int c = 0; c < 3; ++c) {
          const int i = x * 3 + c;
          const float v = same_h ? own[i] : r[0][i] * w[0] + r[1][i] * w[1] + r[2][i] * w[2] + r[3][i] * w[3];
          line[static_cast<size_t>(x / P) * vc.patch_dim() + static_cast<size_t>(c * P * P + (y % P) * P + x % P)] =
              kernels::bf16_bits((v / 255.0f - mean[static_cast<size_t>(c)]) / dev[static_cast<size_t>(c)]);
        }
    }
  });
  return patches;
}

}  // namespace xenithium::arch::nemochonk
