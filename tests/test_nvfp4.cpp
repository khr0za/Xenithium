// GPU gate for the NVFP4 GEMMs (kernels/gemm/nvfp4.hpp) behind dense_gemm and pf_dense: the expansion in registers for every
// code and scale, the products bit for bit against the bf16 kernels on the expanded weights, a row's bits at every row count,
// prefill == decode at k split 1, the fused [gate | up] + swiglu launches, and the prefill on int8 activations.
//   xenithium-test-nvfp4            the gate
//   xenithium-test-nvfp4 n k        one shape alone
//   xenithium-test-nvfp4 time [n k] launch times beside the int8 group-32 kernels (no gate)
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/sycl.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "xenithium/kernels/gemm/dense.hpp"
#include "xenithium/kernels/gemm/mlp.hpp"
#include "xenithium/kernels/gemm/nvfp4.hpp"
#include "xenithium/kernels/gemm/pf_dense.hpp"
#include "xenithium/kernels/gemm/w8g32.hpp"
#include "xenithium/kernels/pack.hpp"
#include "xenithium/kernels/tile/nvfp4_tile.hpp"

namespace k = xenithium::kernels;
namespace esimd = sycl::ext::intel::esimd;
using bf16 = sycl::ext::oneapi::bfloat16;

template <bool kInt>
class ExpandCalls;
template <bool kInt>
class StageS8;

int g_failures = 0;
void expect(bool ok, const char *what, int n, int kk) {
  std::printf("[%s] n %d k %d: %s\n", ok ? "PASS" : "FAIL", n, kk, what);
  if (!ok) ++g_failures;
}

// The s8 operands and the units of every 32-k group and tile of a packed matrix, as the W8A8 bodies stage them:
// ops [groups * tiles][512], units [groups * tiles][16], groups = k / 32.
template <bool kInt>
void stage_s8(sycl::queue &q, const k::DenseWeights &w, int8_t *ops, float *units) {
  const auto *codes = static_cast<const uint8_t *>(w.w);
  const uint8_t *scales = w.scale8;
  const size_t tiles = static_cast<size_t>(w.n / 16), groups = static_cast<size_t>(w.k / 32);
  q.parallel_for<StageS8<kInt>>(sycl::nd_range<1>(groups * tiles, 1), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
     const size_t id = it.get_global_id(0), g = id / tiles, t = id % tiles, block = g / 4 * tiles + t;
     const esimd::simd<uint8_t, 256> c = esimd::block_load<uint8_t, 256>(codes + block * 1024 + g % 4 * 256);
     const esimd::simd<uint8_t, 32> s = esimd::block_load<uint8_t, 32>(scales + block * 128 + g % 4 * 32);
     const esimd::simd<int8_t, 512> op = k::fp4t::s8_operand<kInt>(c, s);
     const esimd::simd<float, 16> u = k::fp4t::s8_units(s);
     op.copy_to(ops + id * 512);
     u.copy_to(units + id * 16);
   }).wait();
}

// Every code under every scale. Each column of a call holds all 16 codes, in an order that turns from call to call. The form
// that the kernels do not use (fp4t::kIntegerPath) is reported only.
template <bool kInt>
void expansion(sycl::queue &q) {
  constexpr int kCalls = 128 * 16, kTurns = 16;
  std::vector<uint8_t> codes(static_cast<size_t>(kCalls) * 128), scales(static_cast<size_t>(kCalls) * 16);
  const auto code_of = [](int call, int col, int kin) { return (kin * 5 + col + call / 128) & 15; };
  for (int i = 0; i < kCalls; ++i)
    for (int col = 0; col < 16; ++col) {
      const int s = (i + col * 8 + i / 128 * (col & 1) * 3) & 127;
      scales[static_cast<size_t>(i) * 16 + col] = static_cast<uint8_t>(s < 8 || s == 127 ? 0 : s);
      for (int kin = 0; kin < 16; ++kin) {
        const size_t at = static_cast<size_t>(i) * 128 + static_cast<size_t>(kin / 8) * 64 + static_cast<size_t>(col * 2 + (kin & 1)) * 2;
        const int bit = 4 * (kin / 2 % 4);
        codes[at + bit / 8] = static_cast<uint8_t>(codes[at + bit / 8] | code_of(i, col, kin) << (bit % 8));
      }
    }
  static_assert(kTurns * 128 == kCalls);
  auto *dc = sycl::aligned_alloc_device<uint8_t>(64, codes.size(), q), *ds = sycl::aligned_alloc_device<uint8_t>(64, scales.size(), q);
  auto *db = sycl::aligned_alloc_device<bf16>(64, static_cast<size_t>(kCalls) * 256, q);
  q.memcpy(dc, codes.data(), codes.size()), q.memcpy(ds, scales.data(), scales.size()).wait();
  q.parallel_for<ExpandCalls<kInt>>(sycl::nd_range<1>(static_cast<size_t>(kCalls), 1), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
     const size_t i = it.get_global_id(0);
     const esimd::simd<uint8_t, 128> c = esimd::block_load<uint8_t, 128>(dc + i * 128);
     const esimd::simd<uint8_t, 16> s = esimd::block_load<uint8_t, 16>(ds + i * 16);
     const esimd::simd<bf16, 256> b = k::fp4t::expand_call<kInt>(c, k::fp4t::call_scales<16, kInt>(s));
     b.copy_to(db + i * 256);
   }).wait();
  std::vector<uint16_t> got(static_cast<size_t>(kCalls) * 256);
  q.memcpy(got.data(), db, got.size() * 2).wait();
  constexpr float kUnit = kInt ? 0x1p-119f : 1.f;
  size_t wrong = 0;
  for (int i = 0; i < kCalls; ++i)
    for (int col = 0; col < 16; ++col)
      for (int kin = 0; kin < 16; ++kin) {
        const auto c = static_cast<uint8_t>(code_of(i, col, kin));
        const uint8_t s = scales[static_cast<size_t>(i) * 16 + col];
        const uint16_t want = k::bf16_bits(k::e2m1_value(c) * k::e4m3_value(s) * kUnit);
        const uint16_t have = got[static_cast<size_t>(i) * 256 + static_cast<size_t>(kin / 2 * 32 + col * 2 + (kin & 1))];
        if (have != want && wrong++ < 5) std::printf("  code %d scale 0x%02x: 0x%04x, want 0x%04x\n", c, s, have, want);
      }
  if (kInt == k::fp4t::kIntegerPath) expect(wrong == 0, "every code x scale in registers == its bf16 value, bit for bit", 16, 16);
  std::printf("  the %s form of the expansion%s: %zu of %zu values wrong\n", kInt ? "integer" : "fp32", kInt == k::fp4t::kIntegerPath ? "" : " (not in use)", wrong, got.size());
  for (void *p : {static_cast<void *>(dc), static_cast<void *>(ds), static_cast<void *>(db)}) sycl::free(p, q);
}

struct Matrix {
  std::vector<uint8_t> codes, scale;  // as a checkpoint holds them
  std::vector<float> mul;             // per row
};

// flat: random codes under random scales of the whole E4M3 range, some of them 0 or subnormal. Else: Gaussian weights whose
// 16-k groups differ in size, rounded to the nearest code under the group's scale.
Matrix make(int n, int kk, bool flat) {
  std::mt19937 rng(static_cast<uint32_t>(n * 7 + kk + flat));
  std::normal_distribution<float> d(0.f, 1.f);
  Matrix m{std::vector<uint8_t>(k::fp4_code_bytes(n, kk)), std::vector<uint8_t>(k::fp4_scale_bytes(n, kk)), std::vector<float>(static_cast<size_t>(n))};
  for (int r = 0; r < n; ++r) m.mul[static_cast<size_t>(r)] = r < n / 2 ? 3.1e-4f : 7.7e-5f;  // two joined matrices, no powers of two
  if (flat) {
    for (uint8_t &c : m.codes) c = static_cast<uint8_t>(rng());
    for (uint8_t &s : m.scale) s = static_cast<uint8_t>(rng() % 0x7F);
    return m;
  }
  float table[0x7F];
  for (int s = 0; s < 0x7F; ++s) table[s] = k::e4m3_value(static_cast<uint8_t>(s));
  for (size_t g = 0; g < m.scale.size(); ++g) {
    float v[16], amax = 0;
    const float size = 60.f * std::exp2(static_cast<float>(rng() % 5) - 2.f);
    for (float &x : v) x = size * d(rng), amax = std::max(amax, std::fabs(x));
    const auto s = static_cast<uint8_t>(std::clamp<ptrdiff_t>(std::lower_bound(table, table + 0x7F, amax / 6.f) - table, 8, 0x7E));
    m.scale[g] = s;
    for (int i = 0; i < 16; ++i) {
      int best = 0;
      for (int c = 1; c < 8; ++c)
        if (std::fabs(std::fabs(v[i]) / table[s] - k::e2m1_value(static_cast<uint8_t>(c))) < std::fabs(std::fabs(v[i]) / table[s] - k::e2m1_value(static_cast<uint8_t>(best)))) best = c;
      m.codes[g * 8 + static_cast<size_t>(i / 2)] = static_cast<uint8_t>(m.codes[g * 8 + static_cast<size_t>(i / 2)] | (best | (v[i] < 0 ? 8 : 0)) << (4 * (i & 1)));
    }
  }
  return m;
}

void run(sycl::queue &q, int n, int kk, bool flat) {
  constexpr int M = 300;  // two row blocks of the prefill body, the second partly empty
  std::printf("---- n %d k %d, %s\n", n, kk, flat ? "random codes and scales" : "rounded Gaussian weights");
  const Matrix mat = make(n, kk, flat);
  std::mt19937 rng(static_cast<uint32_t>(n * 3 + kk));
  std::normal_distribution<float> d(0.f, 1.f);
  const size_t nk = static_cast<size_t>(n) * kk, mk = static_cast<size_t>(M) * kk, mn = static_cast<size_t>(M) * n;
  std::vector<uint16_t> xb(mk), wide(nk), pwide(nk);
  for (size_t i = 0; i < mk; ++i) xb[i] = rng() % 16 == 0 ? 0 : k::bf16_bits(d(rng) * std::exp2(static_cast<float>(i % 7) - 3.f));  // exact zeros too
  std::fill(xb.begin() + kk, xb.begin() + 2 * kk, uint16_t{0});  // row 1 is all zero
  for (int r = 0; r < n; ++r)
    for (int c = 0; c < kk; ++c) {
      const uint8_t s = mat.scale[static_cast<size_t>(r) * (kk / 16) + c / 16];
      const auto code = static_cast<uint8_t>((mat.codes[static_cast<size_t>(r) * (kk / 2) + c / 2] >> (4 * (c & 1))) & 15);
      wide[static_cast<size_t>(r) * kk + c] = k::bf16_bits(k::e2m1_value(code) * (s < 8 ? 0.f : k::e4m3_value(s)));
    }
  k::pack_dense_bf16(wide.data(), n, kk, pwide.data());
  std::vector<uint8_t> pcodes(mat.codes.size()), pscale(mat.scale.size());
  k::pack_nvfp4_rows(mat.codes.data(), n, kk, 0, n, pcodes.data());
  k::pack_nvfp4_scales(mat.scale.data(), n, kk, pscale.data());
  auto *dw = sycl::aligned_alloc_device<uint8_t>(64, pcodes.size(), q), *ds = sycl::aligned_alloc_device<uint8_t>(64, pscale.size(), q);
  auto *dm = sycl::aligned_alloc_device<float>(64, static_cast<size_t>(n), q), *dy = sycl::aligned_alloc_device<float>(64, mn, q);
  auto *dwide = sycl::aligned_alloc_device<bf16>(64, nk, q), *dx = sycl::aligned_alloc_device<bf16>(64, mk, q), *db = sycl::aligned_alloc_device<bf16>(64, mn, q);
  q.memcpy(dw, pcodes.data(), pcodes.size()), q.memcpy(ds, pscale.data(), pscale.size()), q.memcpy(dm, mat.mul.data(), static_cast<size_t>(n) * 4);
  q.memcpy(dwide, pwide.data(), nk * 2), q.memcpy(dx, xb.data(), mk * 2).wait();
  k::DenseWeights W, B;
  W.w = dw, W.scale8 = ds, W.scale = dm, W.kind = k::DenseKind::nvfp4, W.n = n, W.k = kk;
  B.w = dwide, B.kind = k::DenseKind::bf16, B.n = n, B.k = kk;

  constexpr int R = 8;  // rows held against the reference in double
  std::vector<float> x(static_cast<size_t>(R) * kk);
  for (size_t i = 0; i < x.size(); ++i) x[i] = k::bf16_value(xb[i]);
  std::vector<double> ref(static_cast<size_t>(R) * n);
  k::dense_ref_nvfp4(x.data(), mat.codes.data(), mat.scale.data(), mat.mul.data(), R, n, kk, ref.data());

  std::vector<float> one(mn), y(mn);
  for (int ks : {1, 0}) {
    const int kMax = 128;
    for (int r = 0; r < kMax; ++r) k::dense_gemm(q, 1, dx + static_cast<size_t>(r) * kk, B, dy + static_cast<size_t>(r) * n, ks);
    q.memcpy(y.data(), dy, static_cast<size_t>(kMax) * n * 4).wait();
    for (int r = 0; r < kMax; ++r) k::dense_gemm(q, 1, dx + static_cast<size_t>(r) * kk, W, dy + static_cast<size_t>(r) * n, ks);
    q.memcpy(one.data(), dy, static_cast<size_t>(kMax) * n * 4).wait();
    size_t differ = 0;
    for (size_t i = 0; i < static_cast<size_t>(kMax) * n; ++i) differ += !(one[i] == y[i] * mat.mul[i % static_cast<size_t>(n)]);  // (-0 == 0)
    if (differ) std::printf("  %zu of %zu outputs differ\n", differ, static_cast<size_t>(kMax) * n);
    expect(differ == 0, ks ? "k split 1: == dense_gemm on the bf16 weights x the multiplier, bit for bit" : "auto k split: == dense_gemm on the bf16 weights x the multiplier, bit for bit", n, kk);
    double err = 0, mag = 0;
    for (int half = 0; half < 2; ++half)  // the two multipliers apart
      for (int r = 0; r < R; ++r)
        for (int c = half * n / 2; c < (half + 1) * n / 2; ++c) {
          const size_t i = static_cast<size_t>(r) * n + c;
          mag = std::max(mag, std::fabs(ref[i]) / mat.mul[static_cast<size_t>(c)]), err = std::max(err, std::fabs(one[i] - ref[i]) / mat.mul[static_cast<size_t>(c)]);
        }
    expect(err <= 1e-5 * mag, "== the reference in double", n, kk);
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
  // the matrix as [gate | up]: the fused launches == the GEMM, then swiglu
  auto *tab = sycl::aligned_alloc_device<float>(64, k::kSiluTabSize, q);
  k::swiglu_table(q, tab).wait();
  std::vector<uint16_t> h(mn), f(mn);
  const auto fused = [&](int rows, auto &&gemm, auto &&glu) {  // both into the same rows: equal, and nothing past them
    const size_t live = static_cast<size_t>(rows) * (n / 2);
    gemm();
    k::swiglu(q, rows, n / 2, dy, db).wait();
    q.memcpy(h.data(), db, live * 2).wait();
    q.memset(db, 0xff, mn * 2).wait();
    glu();
    q.wait();
    q.memcpy(f.data(), db, mn * 2).wait();
    bool ok = std::memcmp(h.data(), f.data(), live * 2) == 0;
    for (size_t i = live; i < mn; ++i) ok &= f[i] == 0xffff;
    return ok;
  };
  for (int ks : {1, 2, 4, 8, 16, 0}) {
    if (n % 32) break;  // no two halves of whole tiles
    bool ok = true;
    for (int rows : {1, 2, 4, 7, 8, 9, 16, 17, 27, 32, 50})
      ok &= fused(rows, [&] { k::dense_gemm(q, rows, dx, W, dy, ks); }, [&] { k::nvfp4_gemm_swiglu(q, rows, dx, W, tab, db, ks); });
    expect(ok, "nvfp4_gemm_swiglu == dense_gemm + swiglu, bit for bit, live rows only", n, kk);
  }
  for (const auto a8 : {k::W8PfA8::off, k::W8PfA8::group})
    for (int m : {256, M})
      if (k::nvfp4_pf_swiglu_fits(m, W, dx, kk)) {
        k::w8g32_pf_set_a8(a8);
        const bool ok = fused(m, [&] { k::pf_dense(q, m, W, dx, kk, k::PfOut{dy, nullptr, 0}); }, [&] { k::nvfp4_pf_swiglu(q, m, W, dx, kk, tab, db, n / 2); });
        k::w8g32_pf_set_a8(k::W8PfA8::off);
        expect(ok, "nvfp4_pf_swiglu == pf_dense + swiglu, bit for bit, live rows only", n, kk);
      }
  sycl::free(tab, q);
  // W8A8 prefill: the staged int8 weights, then the host's sums over the card's own codes
  const int tiles = n / 16, groups = kk / 32;
  const size_t staged = static_cast<size_t>(groups) * tiles;
  auto *dop = sycl::aligned_alloc_device<int8_t>(64, staged * 512, q);
  auto *du = sycl::aligned_alloc_device<float>(64, staged * 16, q);
  std::vector<int8_t> op(staged * 512), op2(staged * 512);
  stage_s8<!k::fp4t::kIntegerPath>(q, W, dop, du);
  q.memcpy(op2.data(), dop, op2.size()).wait();
  stage_s8<k::fp4t::kIntegerPath>(q, W, dop, du);
  std::vector<float> unit(staged * 16);
  q.memcpy(op.data(), dop, op.size()), q.memcpy(unit.data(), du, unit.size() * 4).wait();
  const auto staged_code = [&](int c, int i) { return op[(static_cast<size_t>(i / 32) * tiles + c / 16) * 512 + static_cast<size_t>((i % 32 / 4 * 16 + c % 16) * 4 + i % 4)]; };
  const auto staged_unit = [&](int c, int g) { return unit[(static_cast<size_t>(g) * tiles + c / 16) * 16 + c % 16]; };
  double off = 0, exact = 0;  // in units; exact: the codes of the group with the larger scale
  for (int c = 0; c < n; ++c)
    for (int i = 0; i < kk; ++i) {
      const auto sc = [&](int g16) { const uint8_t s = mat.scale[static_cast<size_t>(c) * (kk / 16) + g16]; return s < 8 ? 0.f : k::e4m3_value(s); };
      const double u = staged_unit(c, i / 32), e = std::fabs(staged_code(c, i) - k::bf16_value(wide[static_cast<size_t>(c) * kk + i]) / u);
      off = std::max(off, e);
      if (sc(i / 16) >= sc((i / 16) ^ 1)) exact = std::max(exact, e);
    }
  std::printf("  staged int8 weights: at most %.3f units off, %.1e in the group with the larger scale\n", off, exact);
  size_t forms = 0;
  for (size_t i = 0; i < op.size(); ++i) forms += op[i] != op2[i];
  std::printf("  the expansion's other form stages %zu of %zu int8 weights differently (ties apart: 0)\n", forms, op.size());
  expect(off <= 0.58 && exact <= 1e-4, "the staged int8 weights are the nearest ones", n, kk);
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
          for (int g = 0; g < groups; ++g) {
            int64_t sum = 0;
            for (int j = g * 32; j < (g + 1) * 32; ++j) sum += hq[static_cast<size_t>(r) * kk + j] * staged_code(c, j);
            v += static_cast<double>(sum) * staged_unit(c, g) * hs[row ? static_cast<size_t>(r) : static_cast<size_t>(g / 4) * k::pf_a8_ld(m) + r];
          }
          const double mul = mat.mul[static_cast<size_t>(c)], got = y[static_cast<size_t>(r) * n + c] / mul;
          top = std::max(top, std::fabs(v)), err = std::max(err, std::fabs(got - v));
          if (r < R) {
            const double want = ref[static_cast<size_t>(r) * n + c] / mul;
            noise += (got - want) * (got - want), power += want * want;
          }
        }
      std::printf("  a8 %s m %d: max error %.2e of the largest output, rms against bf16 activations %.2e\n", row ? "row" : "group", m, err / top, std::sqrt(noise / power));
      expect(err <= 1e-3 * top, "W8A8 prefill == the host's sums over the same codes", n, kk);
      expect(noise <= (row ? 36e-4 : 9e-4) * power, "W8A8 prefill is near the bf16 activations (rms 3%, per row 6%)", n, kk);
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
  for (void *p : {static_cast<void *>(aq), static_cast<void *>(as), static_cast<void *>(dop), static_cast<void *>(du), static_cast<void *>(dw), static_cast<void *>(ds),
                  static_cast<void *>(dm), static_cast<void *>(dy), static_cast<void *>(dwide), static_cast<void *>(dx), static_cast<void *>(db)})
    sycl::free(p, q);
}

// Launch times on one card, NVFP4 beside int8 group-32 at the same shape. Two copies of each matrix take turns, so L2 does not
// keep the weights from one launch to the next.
void timing(sycl::queue &q, int n, int kk) {
  constexpr int kPf = 2048;
  const size_t nk = static_cast<size_t>(n) * kk;
  std::mt19937 rng(1);
  std::vector<uint32_t> noise(nk / 4);
  for (uint32_t &v : noise) v = rng();
  std::vector<uint8_t> s8(k::fp4_scale_bytes(n, kk));
  for (size_t i = 0; i < s8.size(); ++i) s8[i] = static_cast<uint8_t>(0x60 + (noise[i / 4] >> (8 * (i % 4))) % 16);
  const std::vector<uint16_t> s16(k::i8g32_scales(n, kk), k::bf16_bits(0x1p-10f));
  std::vector<uint16_t> xb(static_cast<size_t>(kPf) * kk);
  for (size_t i = 0; i < xb.size(); ++i) xb[i] = k::bf16_bits(static_cast<float>(static_cast<int>(noise[i % noise.size()] % 255) - 127) / 64.f);
  k::DenseWeights W[2][2];  // [nvfp4, i8g32][copy]
  std::vector<void *> mem;
  const auto up = [&](const void *src, size_t bytes) {
    void *p = sycl::aligned_alloc_device(4096, bytes, q);
    q.memcpy(p, src, bytes).wait();
    mem.push_back(p);
    return p;
  };
  const std::vector<float> mul(static_cast<size_t>(n), 1e-4f);
  for (int c = 0; c < 2; ++c) {
    k::DenseWeights &a = W[0][c], &b = W[1][c];
    a.w = up(noise.data(), nk / 2), a.scale8 = static_cast<const uint8_t *>(up(s8.data(), s8.size())), a.scale = static_cast<const float *>(up(mul.data(), mul.size() * 4));
    a.kind = k::DenseKind::nvfp4;
    b.w = up(noise.data(), nk), b.scale16 = static_cast<const bf16 *>(up(s16.data(), s16.size() * 2)), b.kind = k::DenseKind::i8g32;
    a.n = b.n = n, a.k = b.k = kk;
  }
  const auto *x = static_cast<const bf16 *>(up(xb.data(), xb.size() * 2));
  auto *y = sycl::aligned_alloc_device<float>(4096, static_cast<size_t>(16) * n, q), *tab = sycl::aligned_alloc_device<float>(4096, k::kSiluTabSize, q);
  auto *h = sycl::aligned_alloc_device<bf16>(4096, static_cast<size_t>(kPf) * n, q);
  k::swiglu_table(q, tab).wait();
  const auto time = [&](int form, int rows, int reps, const char *what, auto &&launch) {
    for (int i = 0; i < 4; ++i) launch(W[form][i & 1]);
    q.wait();
    double best = 1e30;
    for (int round = 0; round < 3; ++round) {
      const auto t0 = std::chrono::steady_clock::now();
      for (int i = 0; i < reps; ++i) launch(W[form][i & 1]);
      q.wait();
      best = std::min(best, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() / reps);
    }
    std::printf("n %5d k %5d  %-6s %-16s rows %4d: %9.1f us  %7.1f GB/s of weights  %10.0f rows/s\n", n, kk, form ? "i8g32" : "nvfp4", what, rows, best * 1e6,
                static_cast<double>(W[form][0].bytes()) / best / 1e9, rows / best);
  };
  for (int rows : {1, 4, 8, 16})
    for (int form : {0, 1}) {
      time(form, rows, 200, "gemm", [&](const k::DenseWeights &w) { k::dense_gemm(q, rows, x, w, y); });
      time(form, rows, 200, "gemm + swiglu", [&](const k::DenseWeights &w) { form ? k::w8g32_gemm_swiglu(q, rows, x, w, tab, h) : k::nvfp4_gemm_swiglu(q, rows, x, w, tab, h); });
    }
  for (const auto mode : {k::W8PfA8::group, k::W8PfA8::off})
    for (int rows : {64, 512, kPf})
      for (int form : {0, 1}) {
        k::w8g32_pf_set_a8(mode);
        const bool a8 = mode != k::W8PfA8::off;
        time(form, rows, 10, a8 ? "prefill a8" : "prefill bf16", [&](const k::DenseWeights &w) { k::pf_dense(q, rows, w, x, kk, k::PfOut{nullptr, h, 0}); });
        if (rows >= 256)
          time(form, rows, 10, a8 ? "pf a8 + swiglu" : "pf bf16 + swiglu", [&](const k::DenseWeights &w) { form ? k::w8g32_pf_swiglu(q, rows, w, x, kk, tab, h, n / 2) : k::nvfp4_pf_swiglu(q, rows, w, x, kk, tab, h, n / 2); });
      }
  k::w8g32_pf_set_a8(k::W8PfA8::off);
  for (void *p : {static_cast<void *>(y), static_cast<void *>(tab), static_cast<void *>(h)}) mem.push_back(p);
  for (void *p : mem) sycl::free(p, q);
}

int main(int argc, char **argv) {
  std::setvbuf(stdout, nullptr, _IOLBF, 0);
  sycl::queue q{sycl::gpu_selector_v, sycl::property::queue::in_order{}};
  if (argc >= 2 && std::string(argv[1]) == "time") {
    if (argc == 4) {
      timing(q, std::atoi(argv[2]), std::atoi(argv[3]));
    } else {
      timing(q, 17408, 5120);  // Qwen3.8 on two cards: a card's [gate | up], then its down
      timing(q, 5120, 8704);
    }
    return 0;
  }
  expansion<false>(q);
  expansion<true>(q);
  if (argc == 3) {
    for (const bool flat : {true, false}) run(q, std::atoi(argv[1]), std::atoi(argv[2]), flat);
  } else {
    for (const bool flat : {true, false}) {
      run(q, 64, 128, flat);     // one group
      run(q, 272, 2048, flat);   // the auto split is 16, no two halves
      run(q, 416, 1024, flat);   // the last column block of the prefill bodies part empty
      run(q, 4352, 512, flat);   // two tiles per prefill work-group, weights past L2 at 1-8 rows when they are large
    }
  }
  std::printf("%s\n", g_failures ? "FAILED" : "all passed");
  return g_failures != 0;
}
