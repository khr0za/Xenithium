// The Muse Glimmer shape (32 q / 2 kv heads x 128, window 2048) on the GQA kernels' index maths (gqa_index.hpp), without
// SYCL and without a card: g++ -std=c++20 -Iinclude tests/test_gqa_muse_host.cpp. Ring pages, split assignment, gate
// columns, and one attention row computed two ways: directly, and as the kernels cut it (tiles -> splits -> merge).
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "xenithium/kernels/attention/gqa_index.hpp"

namespace k = xenithium::kernels;

namespace {

constexpr int kT = k::kGqaIndexTile, kWin = 2048, kD = 128, kG = 16;

int g_pass = 0, g_fail = 0;
void expect(bool ok, const std::string &what) {
  std::printf("[%s] %s\n", ok ? "PASS" : "FAIL", what.c_str());
  ok ? ++g_pass : ++g_fail;
}

// fp32 -> bf16 (nearest even) -> fp32; finite inputs
uint16_t bf_bits(float f) {
  uint32_t u;
  std::memcpy(&u, &f, 4);
  return static_cast<uint16_t>((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}
float bf(float f) {
  const uint32_t u = static_cast<uint32_t>(bf_bits(f)) << 16;
  float o;
  std::memcpy(&o, &u, 4);
  return o;
}

// Every token that a row reads lies in one tile, that tile in exactly one split, and the merge finds it there.
void splits(int window, int ns, int rows, const std::string &name) {
  bool once = true, merge_ok = true, sub_ok = true, fits = true;
  for (int pos = 0; pos < 3 * window + 3 * kT; ++pos) {
    const int lo = k::gqa_win_lo_tile(pos, window), last = pos / kT;
    fits = fits && last - lo + 1 <= ns && k::gqa_win_lo_tile(pos, window) + ns > (pos + rows - 1) / kT;
    std::vector<int> hit(static_cast<size_t>(last + 1), 0);
    for (int sp = 0; sp < ns; ++sp) {
      const int t = k::gqa_win_split_tile(lo, sp, ns);
      if (t < lo || t >= lo + ns || t % ns != sp) once = false;
      if (t <= last) ++hit[static_cast<size_t>(t)];
    }
    for (int t = 0; t <= last; ++t) once = once && hit[static_cast<size_t>(t)] == (t >= lo ? 1 : 0);
    for (int i = 0; i < last - lo + 1; ++i) {
      const int sp = (lo + i) % ns;  // merge_d / merge_sp
      merge_ok = merge_ok && k::gqa_win_split_tile(lo, sp, ns) == lo + i;
      const int w = i + lo % ns;  // merge_d's gather offsets: one subtraction
      sub_ok = sub_ok && (w >= ns ? w - ns : w) == sp;
    }
  }
  expect(fits, name + ": the tiles of a " + std::to_string(rows) + "-row group fit " + std::to_string(ns) + " splits");
  expect(once, name + ": every visible tile lands in exactly one split, no other tile is read");
  expect(merge_ok && sub_ok, name + ": the merge reads each tile from the split that wrote it");
}

// A ring of gqa_win_tiles(window, rows) pages: after a call of `rows` rows is written, each row's whole window is there.
void ring(int window, int rows) {
  const int pages = k::gqa_win_tiles(window, rows);
  std::vector<int> held(static_cast<size_t>(pages) * kT, -1);
  bool ok = true;
  for (int p0 = 0; p0 < 3 * window + 5 * rows; p0 += rows) {
    for (int r = 0; r < rows; ++r) held[static_cast<size_t>(k::gqa_ring_page(p0 + r, pages) * kT + (p0 + r) % kT)] = p0 + r;
    for (int r = 0; r < rows; r += std::max(1, rows - 1))
      for (int t = std::max(0, p0 + r + 1 - window); t <= p0 + r; ++t) ok = ok && held[static_cast<size_t>(k::gqa_ring_page(t, pages) * kT + t % kT)] == t;
  }
  expect(ok, "ring: window " + std::to_string(window) + ", " + std::to_string(rows) + "-row calls, " + std::to_string(pages) + " pages");
}

void columns(int hq, int hkv) {
  const int q_n = 2 * hq * kD, n = q_n + 2 * hkv * kD;
  std::vector<int> used(static_cast<size_t>(n), 0);
  auto mark = [&](int col) {
    for (int d = 0; d < kD; ++d) ++used[static_cast<size_t>(col + d)];
  };
  bool order = true;
  for (int h = 0; h < hq; ++h) {
    const int qc = h * k::gqa_q_stride(true, true, kD), gc = k::gqa_gate_col(true, hq, h, kD);
    order = order && qc == h * kD && gc == hq * kD + h * kD;
    mark(qc), mark(gc);
  }
  for (int h = 0; h < 2 * hkv; ++h) mark(q_n + h * kD);
  expect(order && std::all_of(used.begin(), used.end(), [](int u) { return u == 1; }),
         "columns: [q | gate | k | v] at " + std::to_string(hq) + " q / " + std::to_string(hkv) + " kv heads, no overlap, no gap");
  bool old = true;
  for (int h = 0; h < hq; ++h)
    old = old && k::gqa_gate_col(false, hq, h, 256) == h * 2 * 256 + 256 && k::gqa_q_stride(true, false, 256) == 512 && k::gqa_q_stride(false, false, 128) == 128;
  expect(old, "columns: the interleaved shapes keep their offsets");
}

struct Row {
  std::vector<float> k, v, q, gate;  // K / V [tokens][D] after the prep, q [G][D] (normed, scaled, roped), gate [G][D]
};
void norm(float *x, float scale, float eps) {
  double ss = 0;
  for (int d = 0; d < kD; ++d) ss += double(x[d]) * x[d];
  const float r = static_cast<float>(1.0 / std::sqrt(ss / kD + eps));
  for (int d = 0; d < kD; ++d) x[d] = bf(x[d] * r * scale);
}
void rope(float *x, int pos, double theta) {
  float o[kD];
  for (int i = 0; i < kD / 2; ++i) {
    const double a = pos * std::pow(theta, -2.0 * i / kD);
    const float c = bf(static_cast<float>(std::cos(a))), s = bf(static_cast<float>(std::sin(a)));
    o[i] = bf(x[i] * c - x[i + kD / 2] * s), o[i + kD / 2] = bf(x[i + kD / 2] * c + x[i] * s);
  }
  std::copy(o, o + kD, x);
}
Row make_row(int pos, bool sliding, uint32_t seed) {
  std::mt19937 g(seed);
  std::normal_distribution<float> n(0.f, 1.f);
  Row w;
  const size_t T = static_cast<size_t>(pos) + 1;
  w.k.resize(T * kD), w.v.resize(T * kD), w.q.resize(kG * kD), w.gate.resize(kG * kD);
  for (auto *a : {&w.k, &w.v, &w.q, &w.gate})
    for (float &f : *a) f = bf(n(g));
  for (size_t t = 0; t < T; ++t) {
    norm(&w.k[t * kD], 1.f, 1e-5f);
    if (sliding) rope(&w.k[t * kD], static_cast<int>(t), 1e4);
  }
  for (int h = 0; h < kG; ++h) {
    norm(&w.q[static_cast<size_t>(h) * kD], 3.87f, 1e-5f);
    if (sliding) rope(&w.q[static_cast<size_t>(h) * kD], pos, 1e4);
  }
  return w;
}
float finish(float o, float gate) { return bf(bf(o) * bf(1.f / (1.f + std::exp(-bf(gate))))); }

// One row, head by head: softmax(q . K / sqrt(128)) . V over the visible tokens in fp64, then the gate; against the
// kernels' cut: partials (o, max, sum) per tile, put in split order, merged as merge_d does. The bound is fp32's: logits
// are sums of 128 terms of |q k| / sqrt(128) up to about 28 in total, so a weight is off by some 1e-5 of itself.
// drop: the control: the merge skips one tile, which the bound must see.
void attend(int pos, int window, const std::string &name, bool drop = false) {
  const Row w = make_row(pos, window > 0, static_cast<uint32_t>(pos) * 7u + 1u);
  const int lo = window > 0 ? std::max(0, pos + 1 - window) : 0;
  const int wlo = lo / kT, last = pos / kT, ntiles = last + 1;
  const int tps = window > 0 ? 1 : (ntiles + k::kGqaSplits - 1) / k::kGqaSplits;  // cut_tps
  const int ns = window > 0 ? k::gqa_wide_win_splits(window) : (ntiles + tps - 1) / tps;
  const int nt = window > 0 ? last - wlo + 1 : ns;
  double worst = 0;
  for (int h = 0; h < kG; ++h) {
    const float *q = &w.q[static_cast<size_t>(h) * kD];
    std::vector<double> s(static_cast<size_t>(pos) + 1, 0);
    double m = -1e300, l = 0;
    std::vector<double> o(kD, 0);
    for (int t = lo; t <= pos; ++t) {
      double a = 0;
      for (int d = 0; d < kD; ++d) a += double(q[d]) * w.k[static_cast<size_t>(t) * kD + d];
      s[static_cast<size_t>(t)] = a / std::sqrt(128.0);
      m = std::max(m, s[static_cast<size_t>(t)]);
    }
    for (int t = lo; t <= pos; ++t) {
      const double p = std::exp(s[static_cast<size_t>(t)] - m);
      l += p;
      for (int d = 0; d < kD; ++d) o[static_cast<size_t>(d)] += p * w.v[static_cast<size_t>(t) * kD + d];
    }
    // the kernels' cut
    std::vector<float> part(static_cast<size_t>(ns) * (kD + 2), NAN);
    for (int sp = 0; sp < ns; ++sp) {
      const int t0 = window > 0 ? k::gqa_win_split_tile(wlo, sp, ns) : sp * tps, t1 = window > 0 ? t0 + 1 : std::min(t0 + tps, ntiles);
      if (t0 > last) continue;
      float mr = -INFINITY, lr = 0.f;
      std::vector<float> po(kD, 0.f);
      for (int t = std::max(lo, t0 * kT); t <= std::min(pos, t1 * kT - 1); ++t) {
        float a = 0;
        for (int d = 0; d < kD; ++d) a += q[d] * w.k[static_cast<size_t>(t) * kD + d];
        a *= 0.08838834764831845f;
        const float mn = std::max(mr, a), al = std::exp(mr - mn), p = std::exp(a - mn);
        lr = lr * al + p, mr = mn;
        for (int d = 0; d < kD; ++d) po[static_cast<size_t>(d)] = po[static_cast<size_t>(d)] * al + p * w.v[static_cast<size_t>(t) * kD + d];
      }
      std::copy(po.begin(), po.end(), part.begin() + static_cast<ptrdiff_t>(sp) * (kD + 2));
      part[static_cast<size_t>(sp) * (kD + 2) + kD] = mr, part[static_cast<size_t>(sp) * (kD + 2) + kD + 1] = lr;
    }
    float M = -INFINITY, L = 0.f;
    std::vector<float> O(kD, 0.f);
    auto pb = [&](int i) { return &part[static_cast<size_t>(window > 0 ? (wlo + i) % ns : i) * (kD + 2)]; };
    for (int i = 0; i < nt; ++i) M = std::max(M, pb(i)[kD]);
    for (int i = 0; i < nt; ++i) {
      if (drop && i == nt / 2) continue;
      const float e = std::exp(pb(i)[kD] - M);
      L += pb(i)[kD + 1] * e;
      for (int d = 0; d < kD; ++d) O[static_cast<size_t>(d)] += pb(i)[d] * e;
    }
    for (int d = 0; d < kD; ++d) {
      const double ref = o[static_cast<size_t>(d)] / l, got = O[static_cast<size_t>(d)] / L;
      const double g1 = finish(static_cast<float>(ref), w.gate[static_cast<size_t>(h) * kD + d]), g2 = finish(static_cast<float>(got), w.gate[static_cast<size_t>(h) * kD + d]);
      worst = std::max({worst, std::isnan(got) ? 1e9 : std::fabs(ref - got), std::fabs(g1 - g2) > 0.02 * std::fabs(g1) + 1e-5 ? 1e9 : 0.0});
    }
  }
  if (drop) expect(worst > 1e-3, name + ": control, one tile left out of the merge is seen");
  else expect(worst < 1e-5, name + ": direct == cut and merged, worst |o| difference " + std::to_string(worst * 1e6) + "e-6");
}

// One rounding of norm x 3.87 (the prep) against two (HF: bf16 norm, then bf16 x 3.87): at most one bf16 step apart.
void q_scale() {
  std::mt19937 g(5);
  std::normal_distribution<float> n(0.f, 1.f);
  int worst = 0, differ = 0;
  constexpr int kN = 200000;
  for (int i = 0; i < kN; ++i) {
    const float x = n(g);
    const int d = std::abs(int(bf_bits(x * 3.87f)) - int(bf_bits(bf(x) * 3.87f)));
    worst = std::max(worst, d), differ += d != 0;
  }
  expect(worst <= 1, "q scale: one rounding vs two, worst " + std::to_string(worst) + " bf16 step, " + std::to_string(100.0 * differ / kN) + " % of the elements differ");
}

}  // namespace

int main() {
  const int ns = k::gqa_wide_win_splits(kWin);
  expect(ns == 34 && ns <= k::kGqaSplits, "window 2048: 34 splits, inside the partials' 64");
  expect(k::gqa_wide_win_splits(0) == k::kGqaWinSplits && k::gqa_wide_win_splits(513) == k::kGqaWinSplits, "short windows keep 16 splits");
  splits(kWin, ns, 1, "muse");
  splits(kWin, ns, 16, "muse");
  splits(513, k::kGqaWinSplits, 8, "flint");
  for (int rows : {1, 8, 16, 64, 512, 2048}) ring(kWin, rows);
  columns(16, 1);  // a card of two
  columns(32, 2);
  for (int pos : {0, 63, 64, 2046, 2047, 2048, 2111, 5000}) attend(pos, kWin, "sliding row at " + std::to_string(pos));
  for (int pos : {0, 700, 4095, 4096, 5000}) attend(pos, 0, "global row at " + std::to_string(pos));
  attend(5000, kWin, "sliding row at 5000", true);
  attend(4095, 0, "global row at 4095", true);
  q_scale();
  std::printf("%d passed, %d failed\n", g_pass, g_fail);
  return g_fail ? 1 : 0;
}
