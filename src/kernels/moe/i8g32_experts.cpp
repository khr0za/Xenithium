// Changed by khr0za.
// Xenithium · signed int8 routed experts with one bf16 scale per 32 k (i8g32_experts.hpp): the per-card blob layout and
// its packer, the host dequantisation and the host references with the kernels' rounding points.
#include "xenithium/kernels/moe/i8g32_experts.hpp"

#include <bit>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <string>

#include "exact_sum.hpp"
#include "xenithium/kernels/moe/tp_blob.hpp"  // moe_check_span
#include "xenithium/kernels/pack.hpp"

namespace xenithium::kernels {

namespace {
// Row r of an [n][k] matrix into its dense i8g32 form (pack.hpp: dense_elem, i8g32_scale_elem). The blob's gate|up and
// down sections are two such matrices.
void pack_row(int n, int k, int r, const int8_t *codes, const uint16_t *scales, int8_t *out_codes, uint16_t *out_scales) {
  for (int g = 0; g < k / kFp8Block; ++g) {
    int8_t *lane = out_codes + dense_elem(n, k, r, g * kFp8Block);
    for (int kk = 0; kk < kFp8Block; ++kk) lane[kk / 16 * 256 + kk % 16 / 2 * 32 + (kk & 1)] = codes[g * kFp8Block + kk];
  }
  for (int i = 0; i < k / kI8g32K; ++i) out_scales[i8g32_scale_elem(n, k, r, i)] = scales[i];
}

float bf16_round(float v) { return bf16_value(bf16_bits(v)); }

// Lowest set bits of a row of activations (0 for zeros, which add nothing).
std::vector<int> lowest_bits(const float *row, int n) {
  std::vector<int> low(static_cast<size_t>(n), 0);
  for (int i = 0; i < n; ++i)
    if (row[i] != 0.f) low[static_cast<size_t>(i)] = lowest_bit_exponent(row[i]);
  return low;
}

// One output: `groups` 128-k groups of activations (act, lowest bits act_low) against one row's codes and scales. The
// groups split into `parts` accumulators as the decode kernel's k split (parts = 1: one fp32 chain in k order).
float project(const float *act, const int *act_low, const int8_t *codes, const uint16_t *scales, int groups, int parts, bool &order_free) {
  ExactSum across;
  float total = 0.f;
  for (int p = 0; p < parts; ++p) {
    float acc = 0.f;
    for (int i = p * groups / parts * kI8g32PerBlock; i < (p + 1) * groups / parts * kI8g32PerBlock; ++i) {
      ExactSum group;
      for (int k = i * kI8g32K; k < (i + 1) * kI8g32K; ++k) {
        const int c = codes[k];
        if (c != 0) group.add(static_cast<double>(act[k]) * c, act_low[k] + std::countr_zero(static_cast<unsigned>(c < 0 ? -c : c)));
      }
      order_free &= group.order_free();
      const float sum = static_cast<float>(group.sum), scale = bf16_value(scales[i]);
      across.add(static_cast<double>(sum) * scale);
      acc = std::fma(sum, scale, acc);
    }
    total += acc;
  }
  order_free &= across.order_free();
  return total;
}

}  // namespace

I8g32ExpertLayout i8g32_expert_layout(int hidden, int inter, util::CardSpan span) {
  if (hidden <= 0 || hidden % kFp8Block) throw std::invalid_argument("i8g32_expert_layout: hidden " + std::to_string(hidden) + " must be a multiple of 128");
  moe_check_span(span, inter, kMoeSpanGroup, "i8g32_expert_layout");
  I8g32ExpertLayout l;
  l.hidden = hidden, l.inter = inter, l.span = span;
  const size_t H = static_cast<size_t>(hidden), IC = static_cast<size_t>(span.len);
  l.gu_codes = 0;
  l.dn_codes = H * 2 * IC;
  l.gu_scales = l.dn_codes + IC * H;
  l.dn_scales = l.gu_scales + i8g32_scales(2 * span.len, hidden) * sizeof(uint16_t);
  l.bytes = l.dn_scales + i8g32_scales(hidden, span.len) * sizeof(uint16_t);
  l.stride = (l.bytes + 1023) / 1024 * 1024;
  return l;
}

void i8g32_pack_expert(const I8g32ExpertLayout &lay, const I8g32ExpertSrc &src, uint8_t *out) {
  const int H = lay.hidden, I = lay.inter, IC = lay.span.len, c0 = lay.span.start, HG = H / kI8g32K, IG = I / kI8g32K;
  auto codes = [&](size_t at) { return reinterpret_cast<int8_t *>(out + at); };
  auto scales = [&](size_t at) { return reinterpret_cast<uint16_t *>(out + at); };
  for (int n = 0; n < IC; ++n) {
    const size_t row = static_cast<size_t>(c0 + n);
    pack_row(2 * IC, H, n, src.gate + row * H, src.gate_s + row * HG, codes(lay.gu_codes), scales(lay.gu_scales));
    pack_row(2 * IC, H, IC + n, src.up + row * H, src.up_s + row * HG, codes(lay.gu_codes), scales(lay.gu_scales));
  }
  for (int n = 0; n < H; ++n) {
    const size_t row = static_cast<size_t>(n);
    pack_row(H, IC, n, src.down + row * I + c0, src.down_s + row * IG + c0 / kI8g32K, codes(lay.dn_codes), scales(lay.dn_scales));
  }
  if (lay.stride > lay.bytes) std::memset(out + lay.bytes, 0, lay.stride - lay.bytes);
}

void i8g32_dequant_expert(int hidden, int inter, const I8g32ExpertSrc &src, std::vector<float> &gate, std::vector<float> &up, std::vector<float> &down) {
  if (hidden % kI8g32K || inter % kI8g32K) throw std::invalid_argument("i8g32_dequant_expert: dims must be multiples of 32");
  const int H = hidden, I = inter;
  gate.assign(static_cast<size_t>(H) * I, 0.f);
  up.assign(gate.size(), 0.f);
  down.assign(gate.size(), 0.f);
  for (int n = 0; n < I; ++n)
    for (int kk = 0; kk < H; ++kk) {
      const size_t at = static_cast<size_t>(n) * H + kk;
      gate[static_cast<size_t>(kk) * I + n] = static_cast<float>(src.gate[at]) * bf16_value(src.gate_s[at / kI8g32K]);
      up[static_cast<size_t>(kk) * I + n] = static_cast<float>(src.up[at]) * bf16_value(src.up_s[at / kI8g32K]);
    }
  for (int n = 0; n < H; ++n)
    for (int kk = 0; kk < I; ++kk) {
      const size_t at = static_cast<size_t>(n) * I + kk;
      down[static_cast<size_t>(kk) * H + n] = static_cast<float>(src.down[at]) * bf16_value(src.down_s[at / kI8g32K]);
    }
}

Fp8GateUpRef i8g32_gate_up_ref(const I8g32ExpertLayout &lay, const I8g32ExpertSrc &src, const float *x, int rows, int ksplit) {
  if (ksplit < 1) throw std::invalid_argument("i8g32_gate_up_ref: ksplit " + std::to_string(ksplit) + " (1 or more)");
  const int H = lay.hidden, IC = lay.span.len, G = H / kFp8Block, HG = H / kI8g32K, c0 = lay.span.start;
  Fp8GateUpRef r;
  const size_t n_out = static_cast<size_t>(rows) * IC;
  r.g.resize(n_out), r.u.resize(n_out), r.h.resize(n_out);
  for (int row = 0; row < rows; ++row) {
    const float *xr = x + static_cast<size_t>(row) * H;
    const std::vector<int> x_low = lowest_bits(xr, H);
    for (int n = 0; n < IC; ++n) {
      const size_t col = static_cast<size_t>(c0 + n), at = static_cast<size_t>(row) * IC + n;
      const float g = project(xr, x_low.data(), src.gate + col * H, src.gate_s + col * HG, G, ksplit, r.order_free);
      const float u = project(xr, x_low.data(), src.up + col * H, src.up_s + col * HG, G, ksplit, r.order_free);
      const float gb = bf16_round(g), ub = bf16_round(u);
      const float sigmoid = 1.f / (1.f + std::exp(-gb));
      r.g[at] = g, r.u[at] = u;
      r.h[at] = bf16_round(gb * sigmoid * ub);
    }
  }
  return r;
}

Fp8DownRef i8g32_down_ref(const I8g32ExpertLayout &lay, const I8g32ExpertSrc &src, const float *h, int rows, bool round_y) {
  const int H = lay.hidden, I = lay.inter, IC = lay.span.len, G = IC / kFp8Block, IG = I / kI8g32K, c0 = lay.span.start;
  Fp8DownRef r;
  r.y.resize(static_cast<size_t>(rows) * H);
  for (int row = 0; row < rows; ++row) {
    const float *hr = h + static_cast<size_t>(row) * IC;
    const std::vector<int> h_low = lowest_bits(hr, IC);
    for (int n = 0; n < H; ++n) {
      const size_t out = static_cast<size_t>(n);
      const float y = project(hr, h_low.data(), src.down + out * I + c0, src.down_s + out * IG + c0 / kI8g32K, G, 1, r.order_free);
      r.y[static_cast<size_t>(row) * H + n] = round_y ? bf16_round(y) : y;
    }
  }
  return r;
}

}  // namespace xenithium::kernels
