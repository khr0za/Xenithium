// Changed by khr0za.
// Xenithium · gate moe-i8g32-host: the host side of the int8 routed experts with one bf16 scale per 32 k
// (kernels/moe/i8g32_experts.hpp, format "w8g32"). Host only:
//   the TP blob    Qwen4-35B-A3B's size on two cards (1,671,168 bytes per card and expert), every code and scale of both
//                  cards' blobs at the byte the header names;
//   the references i8g32_gate_up_ref / i8g32_down_ref against the product of the dequantised weights in double: within fp32
//                  rounding on normal activations at every k split, the same bits where every sum is exact.
// The quantiser is the dense weights' (xenithium-test-w8g32-host). The device kernels are held to these references by
// xenithium-test-moe-fp8 (GPU).
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "xenithium/kernels/moe/i8g32_experts.hpp"
#include "xenithium/kernels/pack.hpp"

namespace k = xenithium::kernels;

namespace {

int g_failures = 0;
void expect(bool ok, const std::string &what) {
  std::printf("[%s] %s\n", ok ? "PASS" : "FAIL", what.c_str());
  if (!ok) ++g_failures;
}

// One expert's codes (uniform in [-127, 127]) and scales.
struct Expert {
  int H, I;
  std::vector<int8_t> g, u, d;
  std::vector<uint16_t> gs, us, ds;
  k::I8g32ExpertSrc view() const { return {g.data(), u.data(), d.data(), gs.data(), us.data(), ds.data()}; }
};
// pow2: scales are powers of two and codes small, so that sums of small integers are exact in fp32.
Expert make_expert(int H, int I, uint32_t seed, bool pow2) {
  Expert e{H, I, {}, {}, {}, {}, {}, {}};
  std::mt19937 rng(seed);
  const size_t n = static_cast<size_t>(H) * I;
  for (auto *w : {&e.g, &e.u, &e.d}) {
    w->resize(n);
    for (auto &c : *w) c = static_cast<int8_t>(static_cast<int>(rng() % (pow2 ? 15u : 255u)) - (pow2 ? 7 : 127));
  }
  for (auto *s : {&e.gs, &e.us, &e.ds}) {
    s->resize(n / 32);
    for (auto &v : *s) v = k::bf16_bits(pow2 ? std::ldexp(1.f, -static_cast<int>(rng() % 3u) - 4) : 1e-4f * static_cast<float>(1u + rng() % 100u));
  }
  return e;
}

void test_layout_and_pack() {
  const k::I8g32ExpertLayout q4 = k::i8g32_expert_layout(2048, 512, {.start = 0, .len = 256});
  expect(q4.dn_codes == 1048576 && q4.gu_scales == 1572864 && q4.dn_scales == 1572864 + 65536 && q4.bytes == 1671168 && q4.stride == 1671168,
         "layout: Qwen4-35B-A3B on two cards is " + std::to_string(q4.stride) + " bytes per card and expert (want 1671168)");
  bool refused = false;
  try {
    k::i8g32_expert_layout(2560, 640, {.start = 0, .len = 160});
  } catch (const std::invalid_argument &) {
    refused = true;
  }
  expect(refused, "layout: a card's columns that are not whole 128-column blocks are refused");

  const int H = 256, I = 512, IC = I / 2, TI = IC / 16, T = H / 16;
  const Expert e = make_expert(H, I, 7u, false);
  // the byte of code (k, lane) and the bf16 value of its scale from the block's index, the header's rule
  auto code_at = [](size_t block, int kk, int lane) {
    const int j = kk % 128 / 16, kin = kk % 16;
    return block * 2048 + static_cast<size_t>(j * 256 + kin / 2 * 32 + lane * 2 + (kin & 1));
  };
  auto scale_at = [](size_t block, int kk, int lane) { return (block * 4 + static_cast<size_t>(kk % 128 / 32)) * 16 + static_cast<size_t>(lane); };
  bool codes = true, scales = true, padding = true;
  for (int c = 0; c < 2; ++c) {
    const k::I8g32ExpertLayout l = k::i8g32_expert_layout(H, I, {.start = c * IC, .len = IC});
    std::vector<uint8_t> blob(l.stride, 0xAA);
    k::i8g32_pack_expert(l, e.view(), blob.data());
    const auto *gu_s = reinterpret_cast<const uint16_t *>(blob.data() + l.gu_scales), *dn_s = reinterpret_cast<const uint16_t *>(blob.data() + l.dn_scales);
    for (int n = 0; n < IC; ++n)
      for (int kk = 0; kk < H; ++kk) {
        const size_t gate = static_cast<size_t>(kk / 128 * 2 * TI + n / 16), up = gate + TI, at = static_cast<size_t>(c * IC + n) * H + kk;
        codes &= static_cast<int8_t>(blob[l.gu_codes + code_at(gate, kk, n % 16)]) == e.g[at];
        codes &= static_cast<int8_t>(blob[l.gu_codes + code_at(up, kk, n % 16)]) == e.u[at];
        scales &= gu_s[scale_at(gate, kk, n % 16)] == e.gs[at / 32] && gu_s[scale_at(up, kk, n % 16)] == e.us[at / 32];
      }
    for (int n = 0; n < H; ++n)
      for (int kk = 0; kk < IC; ++kk) {
        const size_t block = static_cast<size_t>(kk / 128 * T + n / 16), at = static_cast<size_t>(n) * I + c * IC + kk;
        codes &= static_cast<int8_t>(blob[l.dn_codes + code_at(block, kk, n % 16)]) == e.d[at];
        scales &= dn_s[scale_at(block, kk, n % 16)] == e.ds[at / 32];
      }
    for (size_t i = l.bytes; i < l.stride; ++i) padding &= blob[i] == 0;
  }
  expect(codes, "packer: both cards' blobs hold every code where the header says");
  expect(scales, "packer: both cards' blobs hold every scale where the header says");
  expect(padding, "packer: the padding is zero");
}

// The references on both cards of one expert. exact: integer activations on power-of-two scales.
void test_references(bool exact) {
  const int H = 1024, I = 512, IC = I / 2, rows = 3;
  const Expert e = make_expert(H, I, 11u, exact);
  std::vector<float> gate, up, down;
  k::i8g32_dequant_expert(H, I, e.view(), gate, up, down);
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
    const k::I8g32ExpertLayout l = k::i8g32_expert_layout(H, I, {.start = c * IC, .len = IC});
    for (int ksplit : {1, 2, 4, 8}) {
      const k::Fp8GateUpRef r = k::i8g32_gate_up_ref(l, e.view(), x.data(), rows, ksplit);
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
    const k::Fp8DownRef y = k::i8g32_down_ref(l, e.view(), h.data(), rows, false), yb = k::i8g32_down_ref(l, e.view(), h.data(), rows, true);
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
  // at most 32 group sums, 32 fmas and 8 additions round, each by half an fp32 ulp of a value below the magnitudes' sum
  char what[160];
  std::snprintf(what, sizeof what, "references: normal activations within fp32 rounding of the double product (worst %.1e, bound %.1e)", worst, 41 * 0x1p-24);
  expect(worst > 0 && worst <= 41 * 0x1p-24, what);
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
