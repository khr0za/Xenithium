// GPU gate for the group-32 int8 GEMMs (kernels/gemm/w8g32.hpp) behind dense_gemm and pf_dense: the products against the
// host reference on the same codes and scales, a row's bits at every row count and row shape, prefill == decode at k split 1,
// the fused [gate | up] + swiglu launch, and the W8A8 prefill.
#include <sycl/sycl.hpp>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#include "xenithium/kernels/gemm/dense.hpp"
#include "xenithium/kernels/gemm/mlp.hpp"
#include "xenithium/kernels/gemm/pf_dense.hpp"
#include "xenithium/kernels/gemm/w8g32.hpp"
#include "xenithium/kernels/pack.hpp"

namespace k = xenithium::kernels;
using bf16 = sycl::ext::oneapi::bfloat16;

int g_failures = 0;
void expect(bool ok, const char *what, int n, int kk) {
  std::printf("[%s] n %d k %d: %s\n", ok ? "PASS" : "FAIL", n, kk, what);
  if (!ok) ++g_failures;
}

void run(sycl::queue &q, int n, int kk) {
  constexpr int M = 300;  // two row blocks of the prefill body, the second partly empty
  std::mt19937 rng(static_cast<uint32_t>(n * 7 + kk));
  std::normal_distribution<float> d(0.f, 1.f);
  const size_t nk = static_cast<size_t>(n) * kk, mk = static_cast<size_t>(M) * kk, mn = static_cast<size_t>(M) * n;
  std::vector<uint16_t> w(nk), scale(k::i8g32_scales(n, kk)), pscale(scale.size()), xb(mk);
  std::vector<int8_t> codes(nk), packed(nk);
  for (size_t i = 0; i < nk; ++i) w[i] = k::bf16_bits(0.02f * d(rng) * std::exp2(static_cast<float>(i / 32 % 5) - 2.f));
  for (uint16_t &v : xb) v = k::bf16_bits(d(rng));
  k::quantize_i8g32_rows(w.data(), n, kk, codes.data(), scale.data());
  k::pack_dense_i8(codes.data(), n, kk, packed.data());
  k::pack_i8g32_scales(scale.data(), n, kk, pscale.data());
  auto *dw = sycl::aligned_alloc_device<int8_t>(64, nk, q);
  auto *ds = sycl::aligned_alloc_device<bf16>(64, scale.size(), q), *dx = sycl::aligned_alloc_device<bf16>(64, mk, q);
  auto *dy = sycl::aligned_alloc_device<float>(64, mn, q);
  auto *db = sycl::aligned_alloc_device<bf16>(64, mn, q);
  q.memcpy(dw, packed.data(), nk), q.memcpy(ds, pscale.data(), pscale.size() * 2), q.memcpy(dx, xb.data(), mk * 2).wait();
  k::DenseWeights W;
  W.w = dw, W.scale16 = ds, W.kind = k::DenseKind::i8g32, W.n = n, W.k = kk;

  constexpr int R = 8;  // rows held against the reference
  std::vector<float> x(static_cast<size_t>(R) * kk);
  for (size_t i = 0; i < x.size(); ++i) x[i] = k::bf16_value(xb[i]);
  std::vector<double> ref(static_cast<size_t>(R) * n);
  k::dense_ref_i8g32(x.data(), codes.data(), scale.data(), R, n, kk, ref.data());
  double mag = 0;
  for (double v : ref) mag = std::max(mag, std::fabs(v));
  const auto close = [&](const std::vector<float> &y) {
    double e = 0;
    for (size_t i = 0; i < ref.size(); ++i) e = std::max(e, std::fabs(y[i] - ref[i]));
    return e <= 1e-5 * mag;
  };

  std::vector<float> one(mn), y(mn);
  for (int ks : {1, 0}) {
    const int kMax = 128;
    for (int r = 0; r < kMax; ++r) k::dense_gemm(q, 1, dx + static_cast<size_t>(r) * kk, W, dy + static_cast<size_t>(r) * n, ks);
    q.memcpy(one.data(), dy, static_cast<size_t>(kMax) * n * 4).wait();
    expect(close(one), ks ? "dense_gemm at k split 1 == the reference" : "dense_gemm at the auto k split == the reference", n, kk);
    bool bits = true, kept = true;
    for (int rows : {2, 3, 4, 5, 8, 9, 13, 16, 17, 27, 32, 33, 50, 128}) {
      q.memset(dy, 0xff, mn * 4).wait();
      k::dense_gemm(q, rows, dx, W, dy, ks).wait();
      q.memcpy(y.data(), dy, mn * 4).wait();
      const size_t live = static_cast<size_t>(rows) * n;
      bits &= std::memcmp(y.data(), one.data(), live * 4) == 0;
      for (size_t i = live; i < mn; ++i) kept &= std::isnan(y[i]);
    }
    expect(bits, "a row's bits do not depend on the rows of the call", n, kk);
    expect(kept, "rows past the call's are not written", n, kk);
    if (ks != 1) continue;
    bool pf = true, round = true;
    std::vector<uint16_t> b(mn);
    for (int m : {1, 20, 32, 33, 256, M}) {
      q.memset(dy, 0xff, mn * 4), q.memset(db, 0xff, mn * 2).wait();
      k::pf_dense(q, m, W, dx, kk, k::PfOut{dy, db, 0}).wait();
      q.memcpy(y.data(), dy, mn * 4), q.memcpy(b.data(), db, mn * 2).wait();
      const size_t live = static_cast<size_t>(m) * n;
      pf &= std::memcmp(y.data(), one.data(), std::min(live, static_cast<size_t>(kMax) * n) * 4) == 0;
      for (size_t i = 0; i < live; ++i) round &= b[i] == k::bf16_bits(y[i]);
    }
    expect(pf, "pf_dense's rows == dense_gemm's at k split 1, bit for bit", n, kk);
    expect(round, "the bf16 output is the fp32 output rounded", n, kk);
  }
  // the matrix as [gate | up]: the fused launch == dense_gemm, then swiglu
  auto *tab = sycl::aligned_alloc_device<float>(64, k::kSiluTabSize, q);
  k::swiglu_table(q, tab).wait();
  for (int ks : {1, 2, 4, 8, 16, 0}) {
    if (n % 32) break;  // no two halves of whole tiles
    bool same = true, kept = true;
    std::vector<uint16_t> h(mn), f(mn);
    for (int rows : {1, 2, 4, 7, 8, 9, 16, 17, 27, 32, 50}) {
      const size_t live = static_cast<size_t>(rows) * (n / 2);
      k::dense_gemm(q, rows, dx, W, dy, ks);
      k::swiglu(q, rows, n / 2, dy, db).wait();
      q.memcpy(h.data(), db, live * 2).wait();
      q.memset(db, 0xff, mn * 2).wait();
      k::w8g32_gemm_swiglu(q, rows, dx, W, tab, db, ks).wait();
      q.memcpy(f.data(), db, mn * 2).wait();
      same &= std::memcmp(h.data(), f.data(), live * 2) == 0;
      for (size_t i = live; i < mn; ++i) kept &= f[i] == 0xffff;
    }
    expect(same, "w8g32_gemm_swiglu == dense_gemm + swiglu, bit for bit", n, kk);
    expect(kept, "the fused launch writes the live rows only", n, kk);
  }
  for (const auto a8 : {k::W8PfA8::off, k::W8PfA8::group})
    for (int m : {256, M})
      if (k::w8g32_pf_swiglu_fits(m, W, dx, kk)) {
        const size_t live = static_cast<size_t>(m) * (n / 2);
        std::vector<uint16_t> h(mn), f(mn);
        k::w8g32_pf_set_a8(a8);
        k::pf_dense(q, m, W, dx, kk, k::PfOut{dy, nullptr, 0});
        k::swiglu(q, m, n / 2, dy, db).wait();
        q.memcpy(h.data(), db, live * 2).wait();
        q.memset(db, 0xff, mn * 2).wait();
        k::w8g32_pf_swiglu(q, m, W, dx, kk, tab, db, n / 2).wait();
        k::w8g32_pf_set_a8(k::W8PfA8::off);
        q.memcpy(f.data(), db, mn * 2).wait();
        bool kept = true;
        for (size_t i = live; i < mn; ++i) kept &= f[i] == 0xffff;
        expect(kept && std::memcmp(h.data(), f.data(), live * 2) == 0, "w8g32_pf_swiglu == pf_dense + swiglu, bit for bit", n, kk);
      }
  sycl::free(tab, q);
  // W8A8 prefill against the host's sums over the same activation codes and scales
  auto *aq = sycl::aligned_alloc_device<int8_t>(4096, mk, q);
  auto *as = sycl::aligned_alloc_device<float>(4096, k::pf_a8_scales(M, kk), q);
  std::vector<int8_t> hq(mk);
  std::vector<float> hs(k::pf_a8_scales(M, kk)), own(mn), few;  // few: the rows of the 33-row call, another body
  for (const bool row : {true, false})
    for (int m : {33, 256, M}) {
      const k::PfA8 a8{.q = aq, .s = as, .row = row};
      const size_t live = static_cast<size_t>(m) * n;
      q.memset(dy, 0xff, mn * 4).wait();
      k::pf_dense(q, m, W, dx, kk, k::PfOut{dy, nullptr, 0}, &a8).wait();
      q.memcpy(y.data(), dy, mn * 4), q.memcpy(hq.data(), aq, static_cast<size_t>(m) * kk);
      q.memcpy(hs.data(), as, (row ? static_cast<size_t>(m) : k::pf_a8_scales(m, kk)) * 4).wait();
      double top = 0, err = 0, noise = 0, power = 0;
      for (int r = 0; r < m; r += r < R ? 1 : 31)
        for (int c = 0; c < n; ++c) {
          double v = 0;
          for (int g = 0; g < kk / 32; ++g) {
            int64_t sum = 0;
            for (int j = g * 32; j < (g + 1) * 32; ++j) sum += hq[static_cast<size_t>(r) * kk + j] * codes[static_cast<size_t>(c) * kk + j];
            const float sa = hs[row ? static_cast<size_t>(r) : static_cast<size_t>(g / 4) * k::pf_a8_ld(m) + r];
            v += static_cast<double>(sum) * k::bf16_value(scale[static_cast<size_t>(c) * (kk / 32) + g]) * sa;
          }
          const double got = y[static_cast<size_t>(r) * n + c];
          top = std::max(top, std::fabs(v)), err = std::max(err, std::fabs(got - v));
          if (r < R) noise += (got - ref[static_cast<size_t>(r) * n + c]) * (got - ref[static_cast<size_t>(r) * n + c]), power += ref[static_cast<size_t>(r) * n + c] * ref[static_cast<size_t>(r) * n + c];
        }
      std::printf("  a8 %s m %d: max error %.2e of the largest output, rms against bf16 activations %.2e\n", row ? "row" : "group", m, err / top, std::sqrt(noise / power));
      expect(err <= 1e-3 * top, "W8A8 prefill == the host's sums over the same codes", n, kk);
      expect(noise <= 4e-4 * power, "W8A8 prefill is within 2% rms of the bf16 activations", n, kk);
      bool kept = true;
      for (size_t i = live; i < mn; ++i) kept &= std::isnan(y[i]);
      expect(kept, "W8A8 rows past the call's are not written", n, kk);
      if (m == 33) few.assign(y.begin(), y.begin() + static_cast<std::ptrdiff_t>(live));
      expect(std::memcmp(few.data(), y.data(), few.size() * 4) == 0, "a W8A8 row's bits do not depend on the rows of the call", n, kk);
      k::w8g32_pf_set_a8(row ? k::W8PfA8::row : k::W8PfA8::group);
      k::pf_dense(q, m, W, dx, kk, k::PfOut{dy, nullptr, 0}).wait();
      k::w8g32_pf_set_a8(k::W8PfA8::off);
      q.memcpy(own.data(), dy, mn * 4).wait();
      expect(std::memcmp(own.data(), y.data(), live * 4) == 0, "w8g32_pf_set_a8 == the caller's PfA8, bit for bit", n, kk);
    }
  sycl::free(aq, q), sycl::free(as, q);
  for (void *p : {static_cast<void *>(dw), static_cast<void *>(ds), static_cast<void *>(dx), static_cast<void *>(dy), static_cast<void *>(db)}) sycl::free(p, q);
}

// [n k]: one case alone
int main(int argc, char **argv) {
  std::setvbuf(stdout, nullptr, _IOLBF, 0);
  sycl::queue q{sycl::gpu_selector_v, sycl::property::queue::in_order{}};
  if (argc == 3) {
    run(q, std::atoi(argv[1]), std::atoi(argv[2]));
  } else {
    run(q, 64, 96);       // a tail alone
    run(q, 272, 2048);    // the auto split is 16
    run(q, 416, 1120);    // 8 full 128-k groups and a tail of 3
    run(q, 416, 1024);    // whole groups: the 256-register prefill bodies, the last column block part empty
    run(q, 4352, 512);    // two tiles per prefill work-group, weights past L2 at 1-8 rows
  }
  std::printf("%s\n", g_failures ? "FAILED" : "all passed");
  return g_failures != 0;
}
