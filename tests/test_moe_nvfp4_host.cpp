// Changed by khr0za.
// Xenithium · gate moe-nvfp4-host: the host side of the NVFP4 routed experts (kernels/moe/nvfp4_experts.hpp). Host only:
//   the TP blob    Qwen4-35B-A3B's size on two cards (885,760 bytes per card and expert), every code, scale and multiplier
//                  of both cards' blobs at the place the header names;
//   the references nvfp4_gate_up_ref / nvfp4_down_ref against the product of the dequantised weights in double: within fp32
//                  rounding on normal activations at every k split, the same bits where every sum is exact.
// The device kernels are held to these references by xenithium-test-moe-fp8 (GPU).
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "xenithium/kernels/moe/nvfp4_experts.hpp"
#include "xenithium/kernels/pack.hpp"

namespace k = xenithium::kernels;

namespace {

int g_failures = 0;
void expect(bool ok, const std::string &what) {
  std::printf("[%s] %s\n", ok ? "PASS" : "FAIL", what.c_str());
  if (!ok) ++g_failures;
}

struct Expert {
  int H, I;
  std::vector<uint8_t> g, u, d, gs, us, ds;
  float gm, um, dm;
  k::Nvfp4ExpertSrc view() const { return {g.data(), u.data(), d.data(), gs.data(), us.data(), ds.data(), gm, um, dm}; }
};
// Every code, scales of the normal E4M3 codes. pow2: scales and multipliers are powers of two, so that sums of small integers
// are exact in fp32.
Expert make_expert(int H, int I, uint32_t seed, bool pow2) {
  Expert e{H, I, {}, {}, {}, {}, {}, {}, pow2 ? .5f : 3e-4f, pow2 ? .25f : 7e-4f, pow2 ? 2.f : 5e-4f};
  std::mt19937 rng(seed);
  const size_t n = static_cast<size_t>(H) * I;
  for (auto *w : {&e.g, &e.u, &e.d}) {
    w->resize(n / 2);
    for (auto &c : *w) c = static_cast<uint8_t>(rng());
  }
  for (auto *s : {&e.gs, &e.us, &e.ds}) {
    s->resize(n / 16);
    for (auto &v : *s) v = static_cast<uint8_t>(pow2 ? (5 + rng() % 3u) << 3 : 8 + rng() % 119u);
  }
  return e;
}
int code_of(const std::vector<uint8_t> &codes, size_t element) { return codes[element / 2] >> (4 * (element & 1)) & 15; }

void test_layout_and_pack() {
  const k::Nvfp4ExpertLayout q4 = k::nvfp4_expert_layout(2048, 512, {.start = 0, .len = 256});
  expect(q4.dn_codes == 524288 && q4.gu_scales == 786432 && q4.dn_scales == 786432 + 64 + 65536 && q4.bytes == 884864 && q4.stride == 885760,
         "layout: Qwen4-35B-A3B on two cards is " + std::to_string(q4.stride) + " bytes per card and expert (want 885760)");
  bool refused = false;
  try {
    k::nvfp4_expert_layout(2560, 640, {.start = 0, .len = 160});
  } catch (const std::invalid_argument &) {
    refused = true;
  }
  expect(refused, "layout: a card's columns that are not whole 128-column blocks are refused");

  const int H = 256, I = 512, IC = I / 2, TI = IC / 16, T = H / 16;
  Expert e = make_expert(H, I, 7u, false);
  // pack.hpp's rule: call j of a block holds two vectors of 32 uint16; lane 2 l + (k & 1) of vector c has in nibble p the code
  // of column l at k = 2 (4 c + p) + (k & 1)
  auto code_at = [](const uint8_t *section, size_t block, int kk, int lane) {
    const int j = kk % 128 / 16, kin = kk % 16, pair = kin / 2;
    uint16_t w;
    std::memcpy(&w, section + block * 1024 + static_cast<size_t>(j * 128 + pair / 4 * 64 + (lane * 2 + (kin & 1)) * 2), 2);
    return w >> (4 * (pair % 4)) & 15;
  };
  auto scale_at = [](const uint8_t *section, size_t block, int kk, int lane) { return section[64 + block * 128 + static_cast<size_t>(kk % 128 / 16 * 16 + lane)]; };
  auto head = [](const uint8_t *section, int i) {
    float v;
    std::memcpy(&v, section + i * 4, 4);
    return v;
  };
  bool codes = true, scales = true, heads = true, padding = true;
  for (int c = 0; c < 2; ++c) {
    const k::Nvfp4ExpertLayout l = k::nvfp4_expert_layout(H, I, {.start = c * IC, .len = IC});
    std::vector<uint8_t> blob(l.stride, 0xAA);
    codes &= k::nvfp4_pack_expert(l, e.view(), blob.data()) == 0;
    const uint8_t *gu = blob.data() + l.gu_codes, *dn = blob.data() + l.dn_codes, *gu_s = blob.data() + l.gu_scales, *dn_s = blob.data() + l.dn_scales;
    for (int n = 0; n < IC; ++n)
      for (int kk = 0; kk < H; ++kk) {
        const size_t gate = static_cast<size_t>(kk / 128 * 2 * TI + n / 16), up = gate + TI, at = static_cast<size_t>(c * IC + n) * H + kk;
        codes &= code_at(gu, gate, kk, n % 16) == code_of(e.g, at) && code_at(gu, up, kk, n % 16) == code_of(e.u, at);
        scales &= scale_at(gu_s, gate, kk, n % 16) == e.gs[at / 16] && scale_at(gu_s, up, kk, n % 16) == e.us[at / 16];
      }
    for (int n = 0; n < H; ++n)
      for (int kk = 0; kk < IC; ++kk) {
        const size_t block = static_cast<size_t>(kk / 128 * T + n / 16), at = static_cast<size_t>(n) * I + c * IC + kk;
        codes &= code_at(dn, block, kk, n % 16) == code_of(e.d, at);
        scales &= scale_at(dn_s, block, kk, n % 16) == e.ds[at / 16];
      }
    heads &= head(gu_s, 0) == e.gm && head(gu_s, 1) == e.um && head(gu_s, 2) == 0.f && head(dn_s, 0) == e.dm && head(dn_s, 1) == 0.f;
    for (size_t i = l.bytes; i < l.stride; ++i) padding &= blob[i] == 0;
  }
  expect(codes, "packer: both cards' blobs hold every code where the header says");
  expect(scales, "packer: both cards' blobs hold every scale where the header says");
  expect(heads, "packer: the multipliers lead the scale sections");
  expect(padding, "packer: the padding is zero");

  const k::Nvfp4ExpertLayout l = k::nvfp4_expert_layout(H, I, {.start = 0, .len = I});
  std::vector<uint8_t> blob(l.stride);
  e.us[5] = 3;  // a subnormal scale: 3/8 x 2^-6
  const size_t lost = k::nvfp4_pack_expert(l, e.view(), blob.data());
  e.um = 0.f;
  bool bad = false;
  try {
    k::nvfp4_pack_expert(l, e.view(), blob.data());
  } catch (const std::invalid_argument &) {
    bad = true;
  }
  expect(lost == 1 && bad, "packer: a subnormal scale is counted, a zero multiplier is refused");
}

// The references on both cards of one expert. exact: integer activations on power-of-two scales.
void test_references(bool exact) {
  const int H = 1024, I = 512, IC = I / 2, rows = 3;
  const Expert e = make_expert(H, I, 11u, exact);
  std::vector<float> gate, up, down;
  k::nvfp4_dequant_expert(H, I, e.view(), gate, up, down);
  std::mt19937 rng(12u);
  std::normal_distribution<float> nd(0.f, 1.f);
  auto activations = [&](int cols) {
    std::vector<float> v(static_cast<size_t>(rows) * cols);
    for (auto &x : v) x = exact ? static_cast<float>(static_cast<int>(rng() % 9u) - 4) : k::bf16_value(k::bf16_bits(nd(rng)));
    return v;
  };
  const std::vector<float> x = activations(H), h = activations(IC);
  double worst = 0;  // error over the sum of the terms' magnitudes
  bool order_free = true, same_h = true;
  auto product = [&](const float *a, const std::vector<float> &w, int k0, int kn, int cols, int col, float got) {
    double sum = 0, mag = 0;
    for (int kk = 0; kk < kn; ++kk) {
      const double t = static_cast<double>(a[kk]) * w[static_cast<size_t>(k0 + kk) * cols + col];
      sum += t, mag += std::fabs(t);
    }
    worst = std::max(worst, std::fabs(got - sum) / mag);
  };
  for (int c = 0; c < 2; ++c) {
    const k::Nvfp4ExpertLayout l = k::nvfp4_expert_layout(H, I, {.start = c * IC, .len = IC});
    for (int ksplit : {1, 2, 4, 8}) {
      const k::Fp8GateUpRef r = k::nvfp4_gate_up_ref(l, e.view(), x.data(), rows, ksplit);
      order_free &= r.order_free;
      for (int row = 0; row < rows; ++row)
        for (int n = 0; n < IC; ++n) {
          const size_t at = static_cast<size_t>(row) * IC + n;
          product(x.data() + static_cast<size_t>(row) * H, gate, 0, H, I, c * IC + n, r.g[at]);
          product(x.data() + static_cast<size_t>(row) * H, up, 0, H, I, c * IC + n, r.u[at]);
          const float g = k::bf16_value(k::bf16_bits(r.g[at])), u = k::bf16_value(k::bf16_bits(r.u[at]));
          same_h &= r.h[at] == k::bf16_value(k::bf16_bits(g * (1.f / (1.f + std::exp(-g))) * u));
        }
    }
    const k::Fp8DownRef y = k::nvfp4_down_ref(l, e.view(), h.data(), rows, false), yb = k::nvfp4_down_ref(l, e.view(), h.data(), rows, true);
    order_free &= y.order_free;
    for (int row = 0; row < rows; ++row)
      for (int n = 0; n < H; ++n) {
        const size_t at = static_cast<size_t>(row) * H + n;
        product(h.data() + static_cast<size_t>(row) * IC, down, c * IC, IC, H, n, y.y[at]);
        same_h &= yb.y[at] == k::bf16_value(k::bf16_bits(y.y[at]));
      }
  }
  if (exact) {
    expect(order_free && worst == 0, "references: exact sums are the double product's bits at k splits 1-8, on both cards");
    return;
  }
  // at most 8 part sums, 8 additions and the multiplier round, each by half an fp32 ulp of a value below the magnitudes'
  // sum, and each dequantised weight by half an ulp of itself
  char what[160];
  std::snprintf(what, sizeof what, "references: normal activations within fp32 rounding of the double product (worst %.1e, bound %.1e)", worst, 18 * 0x1p-24);
  expect(worst > 0 && worst <= 18 * 0x1p-24, what);
  expect(!order_free, "references: normal activations are not order free");
  expect(same_h, "references: h = bf16(silu(bf16 g) bf16 u), y rounded to bf16 on request");
}

}  // namespace

int main() {
  test_layout_and_pack();
  test_references(false);
  test_references(true);
  std::printf("%s: %d failure(s)\n", g_failures ? "FAILED" : "OK", g_failures);
  return g_failures ? 1 : 0;
}
