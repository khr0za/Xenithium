// Host gate for NVFP4 weights (DenseKind::nvfp4): the packed layout as the kernels index it (tile/nvfp4_tile.hpp), packing by
// row ranges, and what the packer does with scales that the kernels do not hold.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <random>
#include <stdexcept>
#include <vector>

#include "xenithium/kernels/pack.hpp"

namespace k = xenithium::kernels;

namespace {

int g_fail = 0;
void expect(bool ok, const char *what, int n, int kk) {
  std::printf("[%s] n %d k %d: %s\n", ok ? "PASS" : "FAIL", n, kk, what);
  g_fail += !ok;
}

// Column `col` as a DPAS chain reads it: per call two vectors of 32 uint16; pair row r = nibble r % 4 of vector r / 4.
double kernel_order(const std::vector<uint8_t> &codes, const std::vector<uint8_t> &scales, const float *x, int n, int kk, int col) {
  const int tiles = n / 16, t = col / 16, lane = col % 16;
  double acc = 0;
  for (int g = 0; g < kk / 128; ++g)
    for (int j = 0; j < 8; ++j) {
      const size_t block = static_cast<size_t>(g) * tiles + t;
      const uint8_t *call = codes.data() + block * 1024 + static_cast<size_t>(j) * 128;
      double sum = 0;
      for (int r = 0; r < 8; ++r)
        for (int p = 0; p < 2; ++p) {
          const size_t at = static_cast<size_t>(r / 4) * 64 + static_cast<size_t>(lane * 2 + p) * 2;
          const int word = call[at] | call[at + 1] << 8;
          sum += static_cast<double>(x[g * 128 + j * 16 + 2 * r + p]) * k::e2m1_value(static_cast<uint8_t>((word >> (4 * (r % 4))) & 15));
        }
      acc += sum * k::e4m3_value(scales[block * 128 + static_cast<size_t>(j) * 16 + lane]);
    }
  return acc;
}

void run(int n, int kk) {
  std::mt19937 rng(static_cast<uint32_t>(n * 131 + kk));
  std::vector<uint8_t> codes(k::fp4_code_bytes(n, kk)), scale(k::fp4_scale_bytes(n, kk));
  std::vector<float> x(static_cast<size_t>(kk)), mul(static_cast<size_t>(n));
  for (uint8_t &c : codes) c = static_cast<uint8_t>(rng());
  size_t subnormal = 0;
  for (uint8_t &s : scale) {
    s = static_cast<uint8_t>(rng() % 0x7F);
    subnormal += s > 0 && s < 8;
  }
  for (float &v : x) v = static_cast<float>(static_cast<int>(rng() % 255) - 127);
  for (float &v : mul) v = std::ldexp(1.f + static_cast<float>(rng() % 8) / 8.f, static_cast<int>(rng() % 9) - 4);

  std::vector<uint8_t> packed(codes.size(), 0xA5), pieces(codes.size(), 0x5A), pscale(scale.size());
  k::pack_nvfp4_rows(codes.data(), n, kk, 0, n, packed.data());
  for (int r = 0; r < n; r += 48) k::pack_nvfp4_rows(codes.data(), n, kk, r, std::min(n, r + 48), pieces.data());
  expect(packed == pieces, "packing by row ranges == the whole matrix", n, kk);
  const size_t lost = k::pack_nvfp4_scales(scale.data(), n, kk, pscale.data());
  expect(lost == subnormal && subnormal > 0, "the packer counts the subnormal scales that it drops", n, kk);

  std::vector<double> ref(static_cast<size_t>(n));
  k::dense_ref_nvfp4(x.data(), codes.data(), scale.data(), mul.data(), 1, n, kk, ref.data());
  bool same = true;  // every value is a short binary fraction: the doubles are exact
  for (int c = 0; c < n; ++c) same &= kernel_order(packed, pscale, x.data(), n, kk, c) * mul[static_cast<size_t>(c)] == ref[static_cast<size_t>(c)];
  expect(same, "the packed codes and scales in the kernels' order == the reference", n, kk);

  for (const int bad : {0x7F, 0x80, 0xFF}) {
    std::vector<uint8_t> s = scale;
    s[s.size() / 2] = static_cast<uint8_t>(bad);
    bool threw = false;
    try {
      k::pack_nvfp4_scales(s.data(), n, kk, pscale.data());
    } catch (const std::invalid_argument &) {
      threw = true;
    }
    expect(threw, "a NaN or negative scale is refused", n, kk);
  }
}

}  // namespace

int main() {
  run(16, 128);
  run(144, 1152);
  std::printf("%s\n", g_fail ? "FAILED" : "all passed");
  return g_fail != 0;
}
