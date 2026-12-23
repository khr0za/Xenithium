// Changed by khr0za.
// Xenithium · FP8 routed experts: the per-card blob layout, its packer, the host dequantisation and the host reference
// with the kernels' rounding points (fp8_experts.hpp).
#include "xenithium/kernels/moe/fp8_experts.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <climits>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <string>

#include "exact_sum.hpp"
#include "xenithium/kernels/pack.hpp"

namespace xenithium::kernels {

namespace {
constexpr int kW = 16;  // columns per tile
// Byte of (kin, lane) inside a 2048-byte block, k = 16 j + kin.
inline size_t in_block(int kk, int lane) {
  const int j = kk / 16, kin = kk % 16;
  return static_cast<size_t>(j) * 256 + static_cast<size_t>(kin / 2) * 32 + static_cast<size_t>(lane) * 2 + static_cast<size_t>(kin & 1);
}

// The kernels widen a code to e4m3 x 2^-8 (fp8_tile.hpp) and fold the 2^8 into the block scale.
constexpr float kWidenScale = 256.f;
constexpr double kWidenUnit = 1.0 / 256.0;

// One code's widened value and its lowest set bit, by code.
struct WidenedCodes {
  std::array<double, 256> value{};
  std::array<int, 256> lowest{};
  WidenedCodes() {
    for (int c = 0; c < 256; ++c) {
      value[static_cast<size_t>(c)] = static_cast<double>(e4m3_value(static_cast<uint8_t>(c))) * kWidenUnit;
      lowest[static_cast<size_t>(c)] = value[static_cast<size_t>(c)] != 0 && std::isfinite(value[static_cast<size_t>(c)]) ? lowest_bit_exponent(value[static_cast<size_t>(c)]) : 0;
    }
  }
};
const WidenedCodes &widened_codes() {
  static const WidenedCodes table;
  return table;
}

// One output of a 128-k-group projection: `groups` groups of 128 activations (act, lowest bits act_low) against codes
// (code k of group g at codes[g * 128 + k]) with one scale per group (scale(g)). The groups split into `parts`
// accumulators as the decode kernel's KS items (parts = 1: one fp32 chain in k order).
template <class ScaleOf>
float project(const float *act, const int *act_low, const uint8_t *codes, int groups, int parts, ScaleOf scale, bool &order_free) {
  const WidenedCodes &wc = widened_codes();
  ExactSum across;
  float total = 0.f;
  for (int p = 0; p < parts; ++p) {
    float part = 0.f;
    for (int g = p * groups / parts; g < (p + 1) * groups / parts; ++g) {
      ExactSum group;
      for (int k = g * kFp8Block; k < (g + 1) * kFp8Block; ++k) {
        const uint8_t code = codes[k];
        group.add(static_cast<double>(act[k]) * wc.value[code], act_low[k] + wc.lowest[code]);
      }
      order_free &= group.order_free();
      const float group_sum = static_cast<float>(group.sum);
      const float scaled = scale(g) * kWidenScale;
      const float contribution = group_sum * scaled;  // its own statement: no contraction with the add below
      across.add(static_cast<double>(group_sum) * scaled);
      part += contribution;
    }
    total += part;
  }
  order_free &= across.order_free();
  return total;
}

// Lowest set bits of a row of activations (0 for zeros, which add nothing).
std::vector<int> lowest_bits(const float *row, int n) {
  std::vector<int> low(static_cast<size_t>(n), 0);
  for (int i = 0; i < n; ++i)
    if (row[i] != 0.f) low[static_cast<size_t>(i)] = lowest_bit_exponent(row[i]);
  return low;
}

float bf16_round(float v) { return bf16_value(bf16_bits(v)); }

void check_card(const Fp8ExpertLayout &lay, int card, const char *who) {
  if (card < 0 || card >= lay.cards)
    throw std::invalid_argument(std::string(who) + ": card " + std::to_string(card) + " of " + std::to_string(lay.cards));
}

}  // namespace

Fp8ExpertLayout fp8_expert_layout(int hidden, int inter, int cards) {
  if (cards < 1 || inter % cards || hidden % kFp8Block || (inter / cards) % kFp8Block)
    throw std::invalid_argument("fp8_expert_layout: hidden and inter / cards must be multiples of 128 (hidden " + std::to_string(hidden) + ", inter " +
                                std::to_string(inter) + ", cards " + std::to_string(cards) + ")");
  Fp8ExpertLayout l;
  l.hidden = hidden, l.inter = inter, l.cards = cards, l.inter_c = inter / cards;
  const size_t H = static_cast<size_t>(hidden), IC = static_cast<size_t>(l.inter_c);
  l.gu_codes = 0;
  l.dn_codes = H * 2 * IC;
  l.gu_scales = l.dn_codes + IC * H;
  l.dn_scales = l.gu_scales + (H / kFp8Block) * 2 * (IC / kFp8Block) * 4;
  l.bytes = l.dn_scales + (IC / kFp8Block) * (H / kFp8Block) * 4;
  l.stride = (l.bytes + 1023) / 1024 * 1024;
  return l;
}

void fp8_pack_expert(const Fp8ExpertLayout &lay, const Fp8ExpertSrc &src, int card, uint8_t *out) {
  if (card < 0 || card >= lay.cards) throw std::invalid_argument("fp8_pack_expert: card");
  const int H = lay.hidden, I = lay.inter, IC = lay.inter_c, TI = IC / kW, T = H / kW, HB = H / kFp8Block, IB = I / kFp8Block,
            CB = IC / kFp8Block, c0 = card * IC;
  // gate|up: tile t (proj p) lane l = checkpoint row c0 + 16 t + l; its k = hidden.
  for (int p = 0; p < 2; ++p) {
    const uint8_t *w = p == 0 ? src.gate : src.up;
    for (int t = 0; t < TI; ++t)
      for (int lane = 0; lane < kW; ++lane) {
        const uint8_t *row = w + static_cast<size_t>(c0 + t * kW + lane) * H;
        for (int g = 0; g < HB; ++g) {
          uint8_t *blk = out + lay.gu_codes + (static_cast<size_t>(g) * 2 * TI + static_cast<size_t>(p) * TI + t) * kFp8TileBytes;
          for (int kk = 0; kk < kFp8Block; ++kk) blk[in_block(kk, lane)] = row[g * kFp8Block + kk];
        }
      }
  }
  // down: tile t lane l = output column 16 t + l (checkpoint row); k = this card's intermediate columns.
  for (int t = 0; t < T; ++t)
    for (int lane = 0; lane < kW; ++lane) {
      const uint8_t *row = src.down + static_cast<size_t>(t * kW + lane) * I + c0;
      for (int g = 0; g < CB; ++g) {
        uint8_t *blk = out + lay.dn_codes + (static_cast<size_t>(g) * T + t) * kFp8TileBytes;
        for (int kk = 0; kk < kFp8Block; ++kk) blk[in_block(kk, lane)] = row[g * kFp8Block + kk];
      }
    }
  auto *gs = reinterpret_cast<float *>(out + lay.gu_scales);
  for (int g = 0; g < HB; ++g)
    for (int b = 0; b < CB; ++b) {
      gs[static_cast<size_t>(g) * 2 * CB + b] = src.gate_s[static_cast<size_t>(card * CB + b) * HB + g];
      gs[static_cast<size_t>(g) * 2 * CB + CB + b] = src.up_s[static_cast<size_t>(card * CB + b) * HB + g];
    }
  auto *ds = reinterpret_cast<float *>(out + lay.dn_scales);
  for (int g = 0; g < CB; ++g)
    for (int b = 0; b < HB; ++b) ds[static_cast<size_t>(g) * HB + b] = src.down_s[static_cast<size_t>(b) * IB + card * CB + g];
  if (lay.stride > lay.bytes) std::memset(out + lay.bytes, 0, lay.stride - lay.bytes);
}

void fp8_dequant_expert(int hidden, int inter, const Fp8ExpertSrc &src, std::vector<float> &gate, std::vector<float> &up, std::vector<float> &down) {
  if (hidden % kFp8Block || inter % kFp8Block) throw std::invalid_argument("fp8_dequant_expert: dims must be multiples of 128");
  float lut[256];
  for (int c = 0; c < 256; ++c) lut[c] = e4m3_value(static_cast<uint8_t>(c));
  const int H = hidden, I = inter, HB = H / kFp8Block, IB = I / kFp8Block;
  gate.assign(static_cast<size_t>(H) * I, 0.f);
  up.assign(gate.size(), 0.f);
  down.assign(gate.size(), 0.f);
  for (int n = 0; n < I; ++n)
    for (int kk = 0; kk < H; ++kk) {
      const size_t at = static_cast<size_t>(n) * H + kk, sb = static_cast<size_t>(n / kFp8Block) * HB + kk / kFp8Block;
      gate[static_cast<size_t>(kk) * I + n] = lut[src.gate[at]] * src.gate_s[sb];
      up[static_cast<size_t>(kk) * I + n] = lut[src.up[at]] * src.up_s[sb];
    }
  for (int n = 0; n < H; ++n)
    for (int kk = 0; kk < I; ++kk)
      down[static_cast<size_t>(kk) * H + n] = lut[src.down[static_cast<size_t>(n) * I + kk]] * src.down_s[static_cast<size_t>(n / kFp8Block) * IB + kk / kFp8Block];
}

Fp8GateUpRef fp8_gate_up_ref(const Fp8ExpertLayout &lay, const Fp8ExpertSrc &src, int card, const float *x, int rows, int ksplit) {
  check_card(lay, card, "fp8_gate_up_ref");
  const int H = lay.hidden, IC = lay.inter_c, HB = H / kFp8Block, c0 = card * IC;
  if (ksplit < 1) throw std::invalid_argument("fp8_gate_up_ref: ksplit " + std::to_string(ksplit) + " (1 or more)");
  Fp8GateUpRef r;
  const size_t n_out = static_cast<size_t>(rows) * IC;
  r.g.resize(n_out), r.u.resize(n_out), r.h.resize(n_out);
  for (int row = 0; row < rows; ++row) {
    const float *xr = x + static_cast<size_t>(row) * H;
    const std::vector<int> x_low = lowest_bits(xr, H);
    for (int n = 0; n < IC; ++n) {
      const size_t col = static_cast<size_t>(c0 + n), at = static_cast<size_t>(row) * IC + n, scale_row = col / kFp8Block * HB;
      const float g = project(xr, x_low.data(), src.gate + col * H, HB, ksplit, [&](int grp) { return src.gate_s[scale_row + grp]; }, r.order_free);
      const float u = project(xr, x_low.data(), src.up + col * H, HB, ksplit, [&](int grp) { return src.up_s[scale_row + grp]; }, r.order_free);
      const float gb = bf16_round(g), ub = bf16_round(u);
      const float sigmoid = 1.f / (1.f + std::exp(-gb));
      r.g[at] = g, r.u[at] = u;
      r.h[at] = bf16_round(gb * sigmoid * ub);
    }
  }
  return r;
}

Fp8DownRef fp8_down_ref(const Fp8ExpertLayout &lay, const Fp8ExpertSrc &src, int card, const float *h, int rows, bool round_y) {
  check_card(lay, card, "fp8_down_ref");
  const int H = lay.hidden, I = lay.inter, IC = lay.inter_c, IB = I / kFp8Block, CB = IC / kFp8Block, c0 = card * IC;
  Fp8DownRef r;
  r.y.resize(static_cast<size_t>(rows) * H);
  std::vector<uint8_t> codes(static_cast<size_t>(IC));  // one output column's codes over this card's k
  for (int row = 0; row < rows; ++row) {
    const float *hr = h + static_cast<size_t>(row) * IC;
    const std::vector<int> h_low = lowest_bits(hr, IC);
    for (int n = 0; n < H; ++n) {
      std::memcpy(codes.data(), src.down + static_cast<size_t>(n) * I + c0, codes.size());
      const size_t scale_row = static_cast<size_t>(n / kFp8Block) * IB + static_cast<size_t>(c0 / kFp8Block);
      const float y = project(hr, h_low.data(), codes.data(), CB, 1, [&](int grp) { return src.down_s[scale_row + grp]; }, r.order_free);
      r.y[static_cast<size_t>(row) * H + n] = round_y ? bf16_round(y) : y;
    }
  }
  return r;
}

}  // namespace xenithium::kernels
