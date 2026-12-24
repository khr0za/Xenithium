// Changed by khr0za.
// Xenithium · NVFP4 routed experts (nvfp4_experts.hpp): the per-card blob layout and its packer, the host dequantisation and
// the host references with the kernels' rounding points.
#include "xenithium/kernels/moe/nvfp4_experts.hpp"

#include <cmath>
#include <cstring>
#include <stdexcept>
#include <string>

#include "exact_sum.hpp"
#include "xenithium/kernels/moe/tp_blob.hpp"  // moe_check_span
#include "xenithium/kernels/pack.hpp"

namespace xenithium::kernels {

namespace {
static_assert(kNvfp4ExpertBlock == kFp4BlockBytes && kNvfp4ExpertBlockScales == kFp4BlockScales && kNvfp4ExpertK == kFp4Group);

float bf16_round(float v) { return bf16_value(bf16_bits(v)); }

// The scale as the kernels hold it: no subnormal codes (pack_nvfp4_scales).
float held_scale(uint8_t s) { return s < 8 ? 0.f : e4m3_value(s); }

uint8_t code_at(const uint8_t *codes, size_t element) { return (codes[element / 2] >> (4 * (element & 1))) & 15; }

// A matrix [n][k] of n rows from [n][k / 2] codes and [n][k / 16] scales into one codes section and one scales section.
size_t pack_section(const std::vector<uint8_t> &codes, const std::vector<uint8_t> &scales, int n, int k, const std::vector<float> &multipliers, uint8_t *out_codes,
                    uint8_t *out_scales) {
  for (const float m : multipliers)
    if (!std::isfinite(m) || m <= 0.f) throw std::invalid_argument("nvfp4_pack_expert: weight_scale_2 " + std::to_string(m) + " is not a positive number");
  pack_nvfp4_rows(codes.data(), n, k, 0, n, out_codes);
  std::memset(out_scales, 0, kNvfp4ExpertHead);
  std::memcpy(out_scales, multipliers.data(), multipliers.size() * sizeof(float));
  return pack_nvfp4_scales(scales.data(), n, k, out_scales + kNvfp4ExpertHead);
}

// Rows [r0, r0 + n) of a [..][k] matrix, its columns [c0, c0 + cols), appended to codes and scales.
void take(const uint8_t *src, const uint8_t *src_s, int r0, int n, int k, int c0, int cols, std::vector<uint8_t> &codes, std::vector<uint8_t> &scales) {
  for (int r = r0; r < r0 + n; ++r) {
    const uint8_t *c = src + static_cast<size_t>(r) * (k / 2) + c0 / 2, *s = src_s + static_cast<size_t>(r) * (k / kNvfp4ExpertK) + c0 / kNvfp4ExpertK;
    codes.insert(codes.end(), c, c + cols / 2);
    scales.insert(scales.end(), s, s + cols / kNvfp4ExpertK);
  }
}

// One output: k activations against one row's codes and scales, in `parts` DPAS chains over whole 128-k groups.
float project(const float *act, const uint8_t *codes, const uint8_t *scales, float multiplier, int k, int parts, bool &order_free) {
  const int groups = k / kFp8Block;
  ExactSum across;
  float total = 0.f;
  for (int p = 0; p < parts; ++p) {
    ExactSum chain;
    for (int i = p * groups / parts * kFp8Block; i < (p + 1) * groups / parts * kFp8Block; ++i)
      chain.add(static_cast<double>(act[i]) * e2m1_value(code_at(codes, static_cast<size_t>(i))) * held_scale(scales[i / kNvfp4ExpertK]));
    order_free &= chain.order_free();
    across.add(chain.sum);
    total += static_cast<float>(chain.sum);
  }
  order_free &= across.order_free();
  return total * multiplier;
}

}  // namespace

Nvfp4ExpertLayout nvfp4_expert_layout(int hidden, int inter, util::CardSpan span) {
  if (hidden <= 0 || hidden % kFp8Block) throw std::invalid_argument("nvfp4_expert_layout: hidden " + std::to_string(hidden) + " must be a multiple of 128");
  moe_check_span(span, inter, kMoeSpanGroup, "nvfp4_expert_layout");
  Nvfp4ExpertLayout l;
  l.hidden = hidden, l.inter = inter, l.span = span;
  l.gu_codes = 0;
  l.dn_codes = fp4_code_bytes(2 * span.len, hidden);
  l.gu_scales = l.dn_codes + fp4_code_bytes(hidden, span.len);
  l.dn_scales = l.gu_scales + kNvfp4ExpertHead + fp4_scale_bytes(2 * span.len, hidden);
  l.bytes = l.dn_scales + kNvfp4ExpertHead + fp4_scale_bytes(hidden, span.len);
  l.stride = (l.bytes + 1023) / 1024 * 1024;
  return l;
}

size_t nvfp4_pack_expert(const Nvfp4ExpertLayout &lay, const Nvfp4ExpertSrc &src, uint8_t *out) {
  const int H = lay.hidden, I = lay.inter, IC = lay.span.len, c0 = lay.span.start;
  std::vector<uint8_t> codes, scales;  // this card's part of a section's matrix, row-major
  codes.reserve(fp4_code_bytes(2 * IC, H)), scales.reserve(fp4_scale_bytes(2 * IC, H));
  take(src.gate, src.gate_s, c0, IC, H, 0, H, codes, scales);
  take(src.up, src.up_s, c0, IC, H, 0, H, codes, scales);
  size_t lost = pack_section(codes, scales, 2 * IC, H, {src.gate_m, src.up_m}, out + lay.gu_codes, out + lay.gu_scales);
  codes.clear(), scales.clear();
  take(src.down, src.down_s, 0, H, I, c0, IC, codes, scales);
  lost += pack_section(codes, scales, H, IC, {src.down_m}, out + lay.dn_codes, out + lay.dn_scales);
  if (lay.stride > lay.bytes) std::memset(out + lay.bytes, 0, lay.stride - lay.bytes);
  return lost;
}

void nvfp4_dequant_expert(int hidden, int inter, const Nvfp4ExpertSrc &src, std::vector<float> &gate, std::vector<float> &up, std::vector<float> &down) {
  if (hidden % kNvfp4ExpertK || inter % kNvfp4ExpertK) throw std::invalid_argument("nvfp4_dequant_expert: dims must be multiples of 16");
  // [n][k] in, [k][n] out
  auto turn = [](const uint8_t *codes, const uint8_t *scales, float multiplier, int n, int k, std::vector<float> &w) {
    w.assign(static_cast<size_t>(n) * k, 0.f);
    for (int r = 0; r < n; ++r)
      for (int kk = 0; kk < k; ++kk) {
        const size_t at = static_cast<size_t>(r) * k + kk;
        w[static_cast<size_t>(kk) * n + r] = e2m1_value(code_at(codes, at)) * held_scale(scales[at / kNvfp4ExpertK]) * multiplier;
      }
  };
  turn(src.gate, src.gate_s, src.gate_m, inter, hidden, gate);
  turn(src.up, src.up_s, src.up_m, inter, hidden, up);
  turn(src.down, src.down_s, src.down_m, hidden, inter, down);
}

Fp8GateUpRef nvfp4_gate_up_ref(const Nvfp4ExpertLayout &lay, const Nvfp4ExpertSrc &src, const float *x, int rows, int ksplit) {
  if (ksplit < 1) throw std::invalid_argument("nvfp4_gate_up_ref: ksplit " + std::to_string(ksplit) + " (1 or more)");
  const int H = lay.hidden, IC = lay.span.len, c0 = lay.span.start;
  Fp8GateUpRef r;
  const size_t n_out = static_cast<size_t>(rows) * IC;
  r.g.resize(n_out), r.u.resize(n_out), r.h.resize(n_out);
  for (int row = 0; row < rows; ++row)
    for (int n = 0; n < IC; ++n) {
      const float *xr = x + static_cast<size_t>(row) * H;
      const size_t col = static_cast<size_t>(c0 + n), at = static_cast<size_t>(row) * IC + n, half = static_cast<size_t>(H) / 2, group = static_cast<size_t>(H) / kNvfp4ExpertK;
      const float g = project(xr, src.gate + col * half, src.gate_s + col * group, src.gate_m, H, ksplit, r.order_free);
      const float u = project(xr, src.up + col * half, src.up_s + col * group, src.up_m, H, ksplit, r.order_free);
      const float gb = bf16_round(g), ub = bf16_round(u);
      const float sigmoid = 1.f / (1.f + std::exp(-gb));
      r.g[at] = g, r.u[at] = u;
      r.h[at] = bf16_round(gb * sigmoid * ub);
    }
  return r;
}

Fp8DownRef nvfp4_down_ref(const Nvfp4ExpertLayout &lay, const Nvfp4ExpertSrc &src, const float *h, int rows, bool round_y) {
  const int H = lay.hidden, I = lay.inter, IC = lay.span.len, c0 = lay.span.start;
  Fp8DownRef r;
  r.y.resize(static_cast<size_t>(rows) * H);
  for (int row = 0; row < rows; ++row)
    for (int n = 0; n < H; ++n) {
      const size_t out = static_cast<size_t>(n);
      const float y = project(h + static_cast<size_t>(row) * IC, src.down + out * (I / 2) + c0 / 2, src.down_s + out * (I / kNvfp4ExpertK) + c0 / kNvfp4ExpertK, src.down_m,
                              IC, 1, r.order_free);
      r.y[static_cast<size_t>(row) * H + n] = round_y ? bf16_round(y) : y;
    }
  return r;
}

}  // namespace xenithium::kernels
