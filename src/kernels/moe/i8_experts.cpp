// Xenithium · signed int8 routed experts (i8_experts.hpp): the quantiser, the per-card blob layout and its packer, the
// host dequantisation and the host references with the kernels' rounding points.
#include "xenithium/kernels/moe/i8_experts.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <string>

#include "exact_sum.hpp"
#include "xenithium/kernels/moe/tp_blob.hpp"  // moe_check_span
#include "xenithium/kernels/pack.hpp"

namespace xenithium::kernels {

namespace {
constexpr int kW = 16;  // columns per tile
// Byte of (kin, lane) inside a 2048-byte block, k = 16 j + kin (fp8_experts.cpp's order).
inline size_t in_block(int kk, int lane) {
  const int j = kk / 16, kin = kk % 16;
  return static_cast<size_t>(j) * 256 + static_cast<size_t>(kin / 2) * 32 + static_cast<size_t>(lane) * 2 + static_cast<size_t>(kin & 1);
}

float bf16_round(float v) { return bf16_value(bf16_bits(v)); }

// Lowest set bits of a row of activations (0 for zeros, which add nothing).
std::vector<int> lowest_bits(const float *row, int n) {
  std::vector<int> low(static_cast<size_t>(n), 0);
  for (int i = 0; i < n; ++i)
    if (row[i] != 0.f) low[static_cast<size_t>(i)] = lowest_bit_exponent(row[i]);
  return low;
}

// One DPAS chain from zero: the exact sum of act[k] x code[k] over [k0, k1), rounded to fp32 once.
float chain(const float *act, const int *act_low, const int8_t *codes, int k0, int k1, bool &order_free) {
  ExactSum s;
  for (int k = k0; k < k1; ++k) {
    const int c = codes[k];
    if (c != 0) s.add(static_cast<double>(act[k]) * c, act_low[k] + std::countr_zero(static_cast<unsigned>(c < 0 ? -c : c)));
  }
  order_free &= s.order_free();
  return static_cast<float>(s.sum);
}

// One gate / up output on W8A16: kI8Parts chains, added in order, times the row's scale.
float project_parts(const float *act, const int *act_low, const int8_t *codes, int groups, float scale, bool &order_free) {
  float total = 0.f;
  for (int p = 0; p < kI8Parts; ++p)
    total += chain(act, act_low, codes, i8_part_begin(groups, p) * kI8Block, i8_part_begin(groups, p + 1) * kI8Block, order_free);
  return total * scale;
}

// One output on W8A8: an int32 dot per activation group, acc = fma(dot, group scale, acc) in order, times the weight scale.
float project_a8(const int8_t *q, const float *qs, int group, const int8_t *codes, int k, float scale) {
  float acc = 0.f;
  for (int g = 0; g < k / group; ++g) {
    int32_t dot = 0;
    for (int i = g * group; i < (g + 1) * group; ++i) dot += static_cast<int32_t>(q[i]) * codes[i];
    acc = std::fma(static_cast<float>(dot), qs[g], acc);
  }
  return acc * scale;
}

float silu_mul(float g, float u) {
  const float gb = bf16_round(g), ub = bf16_round(u);
  const float sigmoid = 1.f / (1.f + std::exp(-gb));
  return bf16_round(gb * sigmoid * ub);
}

}  // namespace

I8ExpertLayout i8_expert_layout(int hidden, int inter, util::CardSpan span) {
  if (hidden <= 0 || hidden % kI8Block) throw std::invalid_argument("i8_expert_layout: hidden " + std::to_string(hidden) + " must be a multiple of 128");
  moe_check_span(span, inter, kMoeSpanGroup, "i8_expert_layout");
  I8ExpertLayout l;
  l.hidden = hidden, l.inter = inter, l.span = span;
  const size_t H = static_cast<size_t>(hidden), IC = static_cast<size_t>(span.len);
  l.gu_codes = 0;
  l.dn_codes = H * 2 * IC;
  l.gu_scales = l.dn_codes + IC * H;
  l.dn_scales = l.gu_scales + 2 * IC * sizeof(float);
  l.bytes = l.dn_scales + H * sizeof(float);
  l.stride = (l.bytes + 1023) / 1024 * 1024;
  return l;
}

double i8_quantize_rows(const float *w, int rows, int cols, int8_t *codes, float *scales, double *ref2) {
  double err2 = 0, sum2 = 0;
  for (int r = 0; r < rows; ++r) {
    const float *row = w + static_cast<size_t>(r) * cols;
    int8_t *out = codes + static_cast<size_t>(r) * cols;
    float amax = 0.f;
    for (int c = 0; c < cols; ++c) amax = std::max(amax, std::fabs(row[c]));
    const float scale = amax / 127.0f;
    scales[r] = scale;
    for (int c = 0; c < cols; ++c) {
      const float t = scale > 0.f ? std::nearbyint(row[c] / scale) : 0.f;  // round to nearest even
      const int q = static_cast<int>(std::clamp(t, -127.f, 127.f));
      out[c] = static_cast<int8_t>(q);
      const double d = static_cast<double>(q) * scale - row[c];
      err2 += d * d, sum2 += static_cast<double>(row[c]) * row[c];
    }
  }
  if (ref2) *ref2 = sum2;
  return err2;
}

void i8_pack_expert(const I8ExpertLayout &lay, const I8ExpertSrc &src, uint8_t *out) {
  const int H = lay.hidden, I = lay.inter, IC = lay.span.len, TI = IC / kW, T = H / kW, HB = H / kI8Block, CB = IC / kI8Block, c0 = lay.span.start;
  // gate|up: tile t (proj p) lane l = checkpoint row c0 + 16 t + l; its k = hidden.
  for (int p = 0; p < 2; ++p) {
    const int8_t *w = p == 0 ? src.gate : src.up;
    for (int t = 0; t < TI; ++t)
      for (int lane = 0; lane < kW; ++lane) {
        const int8_t *row = w + static_cast<size_t>(c0 + t * kW + lane) * H;
        for (int g = 0; g < HB; ++g) {
          uint8_t *blk = out + lay.gu_codes + (static_cast<size_t>(g) * 2 * TI + static_cast<size_t>(p) * TI + t) * kFp8TileBytes;
          for (int kk = 0; kk < kI8Block; ++kk) blk[in_block(kk, lane)] = static_cast<uint8_t>(row[g * kI8Block + kk]);
        }
      }
  }
  // down: tile t lane l = output column 16 t + l (checkpoint row); k = this card's intermediate columns.
  for (int t = 0; t < T; ++t)
    for (int lane = 0; lane < kW; ++lane) {
      const int8_t *row = src.down + static_cast<size_t>(t * kW + lane) * I + c0;
      for (int g = 0; g < CB; ++g) {
        uint8_t *blk = out + lay.dn_codes + (static_cast<size_t>(g) * T + t) * kFp8TileBytes;
        for (int kk = 0; kk < kI8Block; ++kk) blk[in_block(kk, lane)] = static_cast<uint8_t>(row[g * kI8Block + kk]);
      }
    }
  std::memcpy(out + lay.gu_scales, src.gate_s + c0, static_cast<size_t>(IC) * sizeof(float));
  std::memcpy(out + lay.gu_scales + static_cast<size_t>(IC) * sizeof(float), src.up_s + c0, static_cast<size_t>(IC) * sizeof(float));
  std::memcpy(out + lay.dn_scales, src.down_s, static_cast<size_t>(H) * sizeof(float));
  if (lay.stride > lay.bytes) std::memset(out + lay.bytes, 0, lay.stride - lay.bytes);
}

void i8_dequant_expert(int hidden, int inter, const I8ExpertSrc &src, std::vector<float> &gate, std::vector<float> &up, std::vector<float> &down) {
  const int H = hidden, I = inter;
  gate.assign(static_cast<size_t>(H) * I, 0.f);
  up.assign(gate.size(), 0.f);
  down.assign(gate.size(), 0.f);
  for (int n = 0; n < I; ++n)
    for (int kk = 0; kk < H; ++kk) {
      const size_t at = static_cast<size_t>(n) * H + kk;
      gate[static_cast<size_t>(kk) * I + n] = static_cast<float>(src.gate[at]) * src.gate_s[n];
      up[static_cast<size_t>(kk) * I + n] = static_cast<float>(src.up[at]) * src.up_s[n];
    }
  for (int n = 0; n < H; ++n)
    for (int kk = 0; kk < I; ++kk) down[static_cast<size_t>(kk) * H + n] = static_cast<float>(src.down[static_cast<size_t>(n) * I + kk]) * src.down_s[n];
}

I8GateUpRef i8_gate_up_ref(const I8ExpertLayout &lay, const I8ExpertSrc &src, const float *x, int rows) {
  const int H = lay.hidden, IC = lay.span.len, G = H / kI8Block, c0 = lay.span.start;
  I8GateUpRef r;
  const size_t n_out = static_cast<size_t>(rows) * IC;
  r.g.resize(n_out), r.u.resize(n_out), r.h.resize(n_out);
  for (int row = 0; row < rows; ++row) {
    const float *xr = x + static_cast<size_t>(row) * H;
    const std::vector<int> x_low = lowest_bits(xr, H);
    for (int n = 0; n < IC; ++n) {
      const size_t col = static_cast<size_t>(c0 + n), at = static_cast<size_t>(row) * IC + n;
      const float g = project_parts(xr, x_low.data(), src.gate + col * H, G, src.gate_s[col], r.order_free);
      const float u = project_parts(xr, x_low.data(), src.up + col * H, G, src.up_s[col], r.order_free);
      r.g[at] = g, r.u[at] = u;
      r.h[at] = silu_mul(g, u);
    }
  }
  return r;
}

I8DownRef i8_down_ref(const I8ExpertLayout &lay, const I8ExpertSrc &src, const float *h, int rows, bool round_y) {
  const int H = lay.hidden, I = lay.inter, IC = lay.span.len, c0 = lay.span.start;
  I8DownRef r;
  r.y.resize(static_cast<size_t>(rows) * H);
  for (int row = 0; row < rows; ++row) {
    const float *hr = h + static_cast<size_t>(row) * IC;
    const std::vector<int> h_low = lowest_bits(hr, IC);
    for (int n = 0; n < H; ++n) {
      const float sum = chain(hr, h_low.data(), src.down + static_cast<size_t>(n) * I + c0, 0, IC, r.order_free);
      const float y = sum * src.down_s[n];
      r.y[static_cast<size_t>(row) * H + n] = round_y ? bf16_round(y) : y;
    }
  }
  return r;
}

void i8_quantize_act(const float *v, int rows, int cols, int group, int8_t *q, float *scales) {
  const int gpr = cols / group;
  for (int r = 0; r < rows; ++r)
    for (int g = 0; g < gpr; ++g) {
      const float *src = v + static_cast<size_t>(r) * cols + static_cast<size_t>(g) * group;
      int8_t *dst = q + static_cast<size_t>(r) * cols + static_cast<size_t>(g) * group;
      float amax = 0.f;
      for (int i = 0; i < group; ++i) amax = std::max(amax, std::fabs(src[i]));
      float scale = 0.f;
      std::memset(dst, 0, static_cast<size_t>(group));
      if (amax > 0.f) {
        const float inv = 127.f / amax;
        scale = amax / 127.f;
        for (int i = 0; i < group; ++i) dst[i] = static_cast<int8_t>(std::clamp(std::nearbyint(src[i] * inv), -127.f, 127.f));
      }
      scales[static_cast<size_t>(r) * gpr + g] = scale;
    }
}

I8GateUpRef i8_gate_up_a8_ref(const I8ExpertLayout &lay, const I8ExpertSrc &src, const float *x, int rows) {
  const int H = lay.hidden, IC = lay.span.len, G = H / kI8XGroup, c0 = lay.span.start;
  I8GateUpRef r;
  const size_t n_out = static_cast<size_t>(rows) * IC;
  r.g.resize(n_out), r.u.resize(n_out), r.h.resize(n_out);
  std::vector<int8_t> xq(static_cast<size_t>(rows) * H);
  std::vector<float> xs(static_cast<size_t>(rows) * G);
  i8_quantize_act(x, rows, H, kI8XGroup, xq.data(), xs.data());
  for (int row = 0; row < rows; ++row)
    for (int n = 0; n < IC; ++n) {
      const size_t col = static_cast<size_t>(c0 + n), at = static_cast<size_t>(row) * IC + n;
      const int8_t *q = xq.data() + static_cast<size_t>(row) * H;
      const float *qs = xs.data() + static_cast<size_t>(row) * G;
      const float g = project_a8(q, qs, kI8XGroup, src.gate + col * H, H, src.gate_s[col]);
      const float u = project_a8(q, qs, kI8XGroup, src.up + col * H, H, src.up_s[col]);
      r.g[at] = g, r.u[at] = u;
      r.h[at] = silu_mul(g, u);
    }
  return r;
}

I8DownRef i8_down_a8_ref(const I8ExpertLayout &lay, const I8ExpertSrc &src, const float *h, int rows) {
  const int H = lay.hidden, I = lay.inter, IC = lay.span.len, NG = IC / kI8HGroup, c0 = lay.span.start;
  I8DownRef r;
  r.y.resize(static_cast<size_t>(rows) * H);
  std::vector<int8_t> hq(static_cast<size_t>(rows) * IC);
  std::vector<float> hs(static_cast<size_t>(rows) * NG);
  i8_quantize_act(h, rows, IC, kI8HGroup, hq.data(), hs.data());
  for (int row = 0; row < rows; ++row)
    for (int n = 0; n < H; ++n)
      r.y[static_cast<size_t>(row) * H + n] = bf16_round(project_a8(hq.data() + static_cast<size_t>(row) * IC, hs.data() + static_cast<size_t>(row) * NG, kI8HGroup,
                                                                    src.down + static_cast<size_t>(n) * I + c0, IC, src.down_s[n]));
  return r;
}

}  // namespace xenithium::kernels
