// Host gate for int8 weights with one bf16 scale per (row, 32 k) (DenseKind::i8g32): the quantiser's error bound, the packed
// layout as the kernels index it, and a cols split's codes and scales == the whole matrix's.
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <random>
#include <vector>

#include "xenithium/kernels/pack.hpp"

namespace k = xenithium::kernels;

namespace {

int g_fail = 0;
void expect(bool ok, const char *what, int n, int kk) {
  std::printf("[%s] n %d k %d: %s\n", ok ? "PASS" : "FAIL", n, kk, what);
  g_fail += !ok;
}

std::vector<uint16_t> weights(int n, int kk) {
  std::mt19937 rng(static_cast<uint32_t>(n * 131 + kk));
  std::normal_distribution<float> d(0.f, 0.02f);
  std::vector<uint16_t> w(static_cast<size_t>(n) * kk);
  for (size_t i = 0; i < w.size(); ++i) w[i] = k::bf16_bits(d(rng) * std::exp2(static_cast<float>(i / 32 % 9) - 4.f));  // group ranges 2^-4 .. 2^4
  for (int i = 0; i < 32; ++i) w[static_cast<size_t>(kk) + 32 * (kk / 32 - 1) + i] = 0;  // row 1's last group
  return w;
}

// One tile's 32-k group as the kernels read it: codes at block base + i * 512, scales at that offset / 32.
double kernel_order(const std::vector<int8_t> &codes, const std::vector<uint16_t> &scale, const float *x, int n, int kk, int col) {
  const int tiles = n / 16, full = kk / 128, tail = kk % 128 / 32, t = col / 16, lane = col % 16;
  double acc = 0;
  for (int i = 0; i < full * 4 + tail; ++i) {
    const int g = i / 4;
    const size_t at = g < full ? (static_cast<size_t>(g) * tiles + t) * 2048 + static_cast<size_t>(i % 4) * 512
                               : static_cast<size_t>(full) * tiles * 2048 + (static_cast<size_t>(t) * tail + i % 4) * 512;
    double sum = 0;
    for (int j = 0; j < 2; ++j)
      for (int d = 0; d < 8; ++d)  // a systolic depth step: 16 lanes of a pair of consecutive k
        for (int p = 0; p < 2; ++p) sum += static_cast<double>(x[i * 32 + j * 16 + d * 2 + p]) * codes[at + j * 256 + d * 32 + lane * 2 + p];
    acc += sum * k::bf16_value(scale[at / 32 + lane]);
  }
  return acc;
}

void run(int n, int kk) {
  const std::vector<uint16_t> w = weights(n, kk);
  const int groups = kk / 32;
  std::vector<int8_t> codes(w.size()), packed(w.size());
  std::vector<uint16_t> scale(k::i8g32_scales(n, kk)), pscale(scale.size());
  k::quantize_i8g32_rows(w.data(), n, kk, codes.data(), scale.data());
  k::pack_dense_i8(codes.data(), n, kk, packed.data());
  k::pack_i8g32_scales(scale.data(), n, kk, pscale.data());

  double worst = 0;
  bool top = true;
  for (size_t g = 0; g < scale.size(); ++g) {
    const double s = k::bf16_value(scale[g]);
    int amax = 0;
    for (int i = 0; i < 32; ++i) {
      const int c = codes[g * 32 + i];
      amax = std::max(amax, std::abs(c));
      const double e = std::fabs(k::bf16_value(w[g * 32 + i]) - s * c);
      worst = std::max(worst, s > 0 ? e / s : e > 0 ? 1e9 : 0);
    }
    top &= s > 0 ? amax == 127 || amax == 126 : amax == 0;
  }
  expect(worst <= 0.5 * (1 + 1e-6) && top, "|w - s q| <= s / 2, every group reaches the code range's end", n, kk);
  const size_t z = static_cast<size_t>(2 * groups - 1);
  bool zero = scale[z] == 0;
  for (int i = 0; i < 32; ++i) zero &= codes[z * 32 + i] == 0;
  expect(zero, "a zero group has scale 0 and codes 0", n, kk);

  bool back = true;
  std::vector<uint8_t> hit(w.size(), 0), shit(scale.size(), 0);
  for (int r = 0; r < n; ++r) {
    for (int c = 0; c < kk; ++c) {
      const size_t at = k::dense_elem(n, kk, r, c);
      back &= packed[at] == codes[static_cast<size_t>(r) * kk + c] && !hit[at]++;
    }
    for (int g = 0; g < groups; ++g) {
      const size_t at = k::i8g32_scale_elem(n, kk, r, g);
      back &= pscale[at] == scale[static_cast<size_t>(r) * groups + g] && !shit[at]++;
    }
  }
  expect(back, "pack / unpack of codes and scales bit for bit, each place used once", n, kk);

  constexpr int m = 3;
  std::mt19937 rng(7);
  std::vector<float> x(static_cast<size_t>(m) * kk);
  for (float &v : x) v = k::bf16_value(k::bf16_bits(static_cast<float>(static_cast<int>(rng() % 2001) - 1000) * 1e-3f));
  std::vector<double> ref(static_cast<size_t>(m) * n), full(ref.size());
  k::dense_ref_i8g32(x.data(), codes.data(), scale.data(), m, n, kk, ref.data());
  k::dense_ref_bf16(x.data(), w.data(), m, n, kk, full.data());
  bool same = true;
  double err = 0, mag = 0;
  for (int r = 0; r < m; ++r)
    for (int c = 0; c < n; ++c) {
      const size_t at = static_cast<size_t>(r) * n + c;
      same &= kernel_order(packed, pscale, x.data() + static_cast<size_t>(r) * kk, n, kk, c) == ref[at];
      err += (ref[at] - full[at]) * (ref[at] - full[at]), mag += full[at] * full[at];
    }
  expect(same, "the kernels' order over the packed bytes == the reference on the unpacked ones, in double", n, kk);
  std::printf("       relative rms error of the products against bf16 weights %.2e\n", std::sqrt(err / mag));
  expect(std::sqrt(err / mag) < 0.01, "the products stay within 1 % of the bf16 weights'", n, kk);

  // a cols split in two, where each half is whole 32-k groups
  if (kk % 64) return;
  const int half = kk / 2;
  bool split = true;
  for (int c = 0; c < 2; ++c)
    for (int r = 0; r < n; ++r) {
      std::vector<int8_t> qc(half);
      std::vector<uint16_t> qs(half / 32);
      k::quantize_i8g32_rows(w.data() + static_cast<size_t>(r) * kk + c * half, 1, half, qc.data(), qs.data());
      split &= std::equal(qc.begin(), qc.end(), codes.begin() + static_cast<long>(r) * kk + c * half);
      split &= std::equal(qs.begin(), qs.end(), scale.begin() + static_cast<long>(r) * groups + c * half / 32);
    }
  expect(split, "a cols split's codes and scales == the whole matrix's", n, kk);
}

}  // namespace

int main() {
  run(16, 32);  // a tail alone
  run(48, 128);
  run(32, 448);  // 3 full 128-k groups and a tail of 2
  run(4352 / 16, 2048);
  bool threw = false;
  try {
    uint16_t w[48]{}, s[2];
    int8_t c[48];
    k::quantize_i8g32_rows(w, 1, 48, c, s);
  } catch (const std::exception &) {
    threw = true;
  }
  expect(threw, "k that is not a multiple of 32 is refused", 1, 48);
  std::printf("%s\n", g_fail ? "FAILED" : "all passed");
  return g_fail != 0;
}
