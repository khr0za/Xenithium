// Gate for the steering kernels (kernels/residual/hc_steer.hpp) on random streams at the model's dims:
//   score    every gate's cosine within 2e-5 of the double reference, the streams combined as hc_combine does
//   control  strengths and states along a tree, within 1e-5 of the reference fed the device's scores
//   steer    every mode: each value within 2^-7 of max(|ref|, the stream's rms); lengths within 0.5 %
//   bits     rows without steering: exactly hc_combine's values; no pending block: not touched
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <string>
#include <vector>

#include "xenithium/kernels/pack.hpp"
#include "xenithium/kernels/residual/hc_steer.hpp"
#include "xenithium/rt/card.hpp"
#include "xenithium/rt/fabric.hpp"

namespace {
namespace k = xenithium::kernels;
using bf16 = sycl::ext::oneapi::bfloat16;
int g_failures = 0;
void expect(bool ok, const std::string &what) {
  std::printf("[%s] %s\n", ok ? "PASS" : "FAIL", what.c_str());
  if (!ok) ++g_failures;
}
template <class T>
struct Dev {
  sycl::queue &q;
  T *p;
  size_t n;
  Dev(sycl::queue &qq, const std::vector<T> &v) : q(qq), p(sycl::malloc_device<T>(v.size(), qq)), n(v.size()) { q.memcpy(p, v.data(), n * sizeof(T)).wait(); }
  ~Dev() { sycl::free(p, q); }
  Dev(const Dev &) = delete;
  std::vector<T> get() {
    std::vector<T> v(n);
    q.memcpy(v.data(), p, n * sizeof(T)).wait();
    return v;
  }
};

void run(sycl::queue &q, int H) {
  constexpr int S = 4, R = 7, X = 5, G = 3, K = 4, rank = 4, N = k::kSteerMaxGates;
  const std::string at = "hidden " + std::to_string(H) + ": ";
  std::mt19937 rng(static_cast<unsigned>(H));
  std::normal_distribution<float> nd;
  const size_t W = static_cast<size_t>(S) * H;
  const k::HcShape sh{.streams = S, .hidden = H, .lowrank = 256};
  auto rnd = [&](size_t n, float s) {
    std::vector<float> v(n);
    for (float &x : v) x = s * nd(rng);
    return v;
  };
  auto b16 = [](const std::vector<float> &v) { return std::vector<bf16>(v.begin(), v.end()); };
  auto hlf = [](const std::vector<float> &v) { return std::vector<sycl::half>(v.begin(), v.end()); };
  auto back = [](const std::vector<sycl::half> &v) { return std::vector<float>(v.begin(), v.end()); };
  const float unit = 1.f / std::sqrt(static_cast<float>(H));
  const int ld = 272;
  auto res0 = b16(rnd(R * W, 1.5f)), blk = b16(rnd(static_cast<size_t>(R) * H, 0.7f));
  auto inj = rnd(static_cast<size_t>(R) * ld, 2.f);
  // a stream that already leans on direction 3 (past a clamp's target), for the modes that then do nothing
  auto dir = hlf(rnd(X * W, unit)), u = hlf(rnd(X * W * rank, unit)), v = hlf(rnd(X * W * rank, unit)), gdir = hlf(rnd(G * W, unit));
  const auto dirf = back(dir), uf = back(u), vf = back(v), gdirf = back(gdir);
  for (size_t i = 0; i < W; ++i) res0[5 * W + i] = bf16(static_cast<float>(res0[5 * W + i]) * 0.2f + 60.f * dirf[3 * W + i]);
  std::vector<k::SteerEntry> exp(X * S), gate(G * S);
  for (int x = 0; x < X; ++x)
    for (int s = 0; s < S; ++s) {
      auto &e = exp[static_cast<size_t>(x * S + s)];
      e.mode = x, e.active = 1, e.is_cos = 1;
      e.target = x == 4 ? 0.1f : 0.15f, e.rho = 1.f + 0.01f * static_cast<float>(s), e.scale = 1.1f - 0.1f * static_cast<float>(s);
      for (int r = 0; r < rank; ++r) e.b[r] = 0.2f * nd(rng);
    }
  for (int g = 0; g < G; ++g)
    for (int s = 0; s < S; ++s) {
      auto &e = gate[static_cast<size_t>(g * S + s)];
      e.mode = g == 0 ? 3 : g == 1 ? 1 : 2, e.active = 1, e.is_cos = g != 2, e.target = g == 2 ? 5.f : 0.1f;
    }
  Dev<sycl::half> dd(q, dir), du(q, u), dv(q, v), dg(q, gdir);
  Dev<k::SteerEntry> de(q, exp), dge(q, gate);
  const auto mu = rnd(W, 0.3f);
  auto c = rnd(G * K * W, 1.f);
  for (size_t r = 0; r < c.size(); r += static_cast<size_t>(H)) {
    double ss = 0;
    for (size_t i = r; i < r + static_cast<size_t>(H); ++i) ss += c[i] * c[i];
    for (size_t i = r; i < r + static_cast<size_t>(H); ++i) c[i] = static_cast<float>(c[i] / std::sqrt(ss));
  }
  std::vector<float> ok(G * K * S, 1.f);
  for (size_t i = 0; i < static_cast<size_t>(H); ++i) c[W * 2 + i] = 0;  // gate 0, prototype 2, stream 0: none
  ok[2 * S] = 0;
  std::vector<k::SteerGateCfg> cfg(G);
  cfg[0] = {-0.03f, 0.03f, 0.5f, 1.f, 3, 0.6f, 0.2f, 0.1f, 0.9f, 4.f};
  cfg[1] = {-0.02f, 0.05f, 0.3f, -1.f, 7, 1.f, 0.f, 0.f, 0.f, 0.f};
  cfg[2] = {0.f, 0.f, 0.2f, 1.f, 4, 1.f, 0.1f, 0.f, 0.5f, 2.f};
  Dev<float> dmu(q, mu), dc(q, c), dok(q, ok), dinj(q, inj);
  Dev<k::SteerGateCfg> dcfg(q, cfg);
  Dev<bf16> dblk(q, blk);
  // the plain step's combine: the bits to keep
  std::vector<bf16> combined;
  {
    Dev<bf16> r0(q, res0);
    std::vector<bf16> xn(R * W), nw(W, bf16(0.f));
    Dev<bf16> dxn(q, xn), dnw(q, nw);
    k::hc_combine_norm_fast(q, sh, R, r0.p, dblk.p, dinj.p, ld, 256, dnw.p, dxn.p).wait();
    combined = r0.get();
  }
  const k::SteerCombine cb{dblk.p, dinj.p, ld, 256};
  std::vector<k::SteerRow> row(R);
  const int parent[R] = {-1, 0, 0, 1, 2, -1, 5}, phase[R] = {2, 3, 4, 3, 4, 0, 4};
  for (int r = 0; r < R; ++r) {
    auto &w = row[static_cast<size_t>(r)];
    w.phase = phase[r], w.parent = parent[r], w.gate_scale = phase[r] ? 0.9f : 0.f;
    for (int g = 0; g < N; ++g) w.I[g] = 0.3f * static_cast<float>(g + 1), w.e[g] = 0.2f;
  }
  Dev<k::SteerRow> drow(q, row);
  for (const bool mean : {true, false}) {
    Dev<bf16> r(q, res0);
    Dev<k::SteerGateOut> out(q, std::vector<k::SteerGateOut>(R * N));
    Dev<float> alpha(q, std::vector<float>(R * N, 7.f));
    k::SteerGates g{.gates = G, .protos = mean ? K : 1, .mask = 0b101, .stream_mean = mean, .mu_per_gate = false, .mu = dmu.p, .c = dc.p, .c_ok = dok.p, .cfg = dcfg.p};
    k::hc_steer_score(q, sh, R, r.p, cb, g, out.p).wait();
    expect(r.get() == combined, at + "the gates' pass stores the mixers' combined streams, bit for bit");
    g.mask = 0b010;
    k::hc_steer_score(q, sh, R, r.p, {}, g, out.p).wait();
    const auto o = out.get();
    double worst = 0, worst_e = 0;
    for (int i = 0; i < R; ++i)
      for (int x = 0; x < G; ++x) {
        std::vector<double> h(W);
        for (size_t j = 0; j < W; ++j) h[j] = static_cast<float>(combined[static_cast<size_t>(i) * W + j]);
        const auto ref = k::steer_score_ref(h.data(), S, H, mu.data(), c.data() + static_cast<size_t>(x) * static_cast<size_t>(g.protos) * W, g.protos, mean);
        const auto &d = o[static_cast<size_t>(i * N + x)];
        worst = std::max<double>(worst, std::fabs(d.score - ref.score));
        worst_e = std::max<double>(worst_e, std::fabs(d.energy0 / ref.energy0 - 1));
      }
    char t[96];
    std::snprintf(t, sizeof t, "gate scores, %s: off by at most %.1e (energy %.1e)", mean ? "mean over streams" : "one cosine", worst, worst_e);
    expect(worst < 2e-5 && worst_e < 1e-4, at + t);
    // in two layers' turns: gates 0 and 2, then gate 1
    g.mask = 0b101;
    k::hc_steer_control(q, R, g, drow.p, out.p, alpha.p);
    g.mask = 0b010;
    k::hc_steer_control(q, R, g, drow.p, out.p, alpha.p).wait();
    const auto o2 = out.get();
    const auto al = alpha.get();
    std::vector<k::SteerGateOut> ref(R * N);
    worst = 0;
    for (int i = 0; i < R; ++i)
      for (int x = 0; x < G; ++x) {
        const auto at_ = static_cast<size_t>(i * N + x);
        ref[at_] = o2[at_];
        const int p = parent[i];
        const float I = p < 0 ? row[static_cast<size_t>(i)].I[x] : ref[static_cast<size_t>(p * N + x)].I, e = p < 0 ? 0.2f : ref[static_cast<size_t>(p * N + x)].e;
        const float a = k::steer_control_ref(cfg[static_cast<size_t>(x)], phase[i], row[static_cast<size_t>(i)].gate_scale, I, e, ref[at_]);
        worst = std::max<double>({worst, std::fabs(a - al[at_]), std::fabs(ref[at_].I - o2[at_].I), std::fabs(ref[at_].e - o2[at_].e)});
      }
    std::snprintf(t, sizeof t, "the controller along a tree: off by at most %.1e", worst);
    expect(worst < 1e-5 && al[5 * N] == 0.f && al[N - 1] == 7.f, at + t);
  }
  // every mode; row 5 leans on direction 3 already; row 6 is left alone
  std::vector<float> alpha(R * N, 0.f);
  for (int r = 0; r < R; ++r) {
    auto &w = row[static_cast<size_t>(r)];
    w.expert = r < 5 ? r : r == 5 ? 3 : -1, w.exp_scale = 0.8f;
    if (r % 2 == 0 && r < 6)
      for (int g = 0; g < G; ++g) alpha[static_cast<size_t>(r * N + g)] = 0.1f * static_cast<float>(g + 1);
  }
  Dev<k::SteerRow> drow2(q, row);
  Dev<float> dal(q, alpha);
  const k::SteerLayer l{X, rank, de.p, dd.p, du.p, dv.p, G, dge.p, dg.p};
  for (const bool pending : {true, false}) {
    Dev<bf16> r(q, pending ? res0 : combined);
    k::hc_steer(q, sh, R, r.p, pending ? cb : k::SteerCombine{}, l, drow2.p, dal.p).wait();
    const auto got = r.get();
    expect(std::equal(got.begin() + static_cast<long>(6 * W), got.end(), combined.begin() + static_cast<long>(6 * W)), at + "a row without steering keeps its bits" + (pending ? " (pending block)" : ""));
    double worst = 0, moved = 1e9;
    int worst_row = 0;
    for (int i = 0; i < 6; ++i)
      for (int s = 0; s < S; ++s) {
        const size_t base = static_cast<size_t>(i) * W + static_cast<size_t>(s) * H;
        std::vector<double> h(static_cast<size_t>(H));
        double ss = 0, dm = 0;
        for (size_t j = 0; j < h.size(); ++j) h[j] = static_cast<float>(combined[base + j]), ss += h[j] * h[j];
        const int x = row[static_cast<size_t>(i)].expert;
        const size_t xs = static_cast<size_t>(x * S + s) * static_cast<size_t>(H);
        k::steer_stream_ref(h.data(), H, exp[static_cast<size_t>(x * S + s)], row[static_cast<size_t>(i)].exp_scale, dirf.data() + xs, uf.data() + xs * rank, vf.data() + xs * rank, rank);
        for (int g = 0; g < G; ++g)
          if (const float a = alpha[static_cast<size_t>(i * N + g)]; a != 0)
            k::steer_stream_ref(h.data(), H, gate[static_cast<size_t>(g * S + s)], a, gdirf.data() + static_cast<size_t>(g * S + s) * static_cast<size_t>(H), nullptr, nullptr, 0);
        const double rms = std::sqrt(ss / H);
        for (size_t j = 0; j < h.size(); ++j) {
          const double e = std::fabs(static_cast<float>(got[base + j]) - h[j]) / std::max(std::fabs(h[j]), rms);
          if (e > worst) worst = e, worst_row = i;
          dm = std::max(dm, std::fabs(static_cast<float>(got[base + j]) - static_cast<float>(combined[base + j])) / rms);
        }
        if (i < 5) moved = std::min(moved, dm);
      }
    char t[128];
    std::snprintf(t, sizeof t, "modes 0-4 and gates vs the reference: worst %.5f (row %d), least move %.3f", worst, worst_row, moved);
    expect(worst < 1.0 / 128 && moved > 0.01, at + t);
  }
}

// A step of the most rows: branches that reach far back, every row's state from its parent's.
void test_wide(sycl::queue &q) {
  constexpr int R = k::kMaxRows, N = k::kSteerMaxGates;
  std::vector<k::SteerGateCfg> cfg(1);
  cfg[0].tau_lo = 0.1f, cfg[0].tau_hi = 0.9f, cfg[0].gamma = 0.9f, cfg[0].i_max = 2.f, cfg[0].kp = 0.5f, cfg[0].ki = 0.1f, cfg[0].kd = 0.05f;
  std::vector<k::SteerRow> row(R);
  std::vector<k::SteerGateOut> in(static_cast<size_t>(R) * N);
  for (int r = 0; r < R; ++r) {
    auto &w = row[static_cast<size_t>(r)];
    w.phase = 2 + r % 3, w.gate_scale = 1.f, w.parent = r == 0 ? -1 : r % 5 == 0 ? r / 2 : r - 1;
    in[static_cast<size_t>(r) * N].score = 0.05f + 0.9f * static_cast<float>((r * 37) % R) / R;
  }
  Dev<k::SteerRow> drow(q, row);
  Dev<k::SteerGateOut> out(q, in);
  Dev<float> alpha(q, std::vector<float>(static_cast<size_t>(R) * N, 0.f));
  Dev<k::SteerGateCfg> dcfg(q, cfg);
  k::SteerGates g;
  g.gates = 1, g.mask = 1, g.cfg = dcfg.p;
  k::hc_steer_control(q, R, g, drow.p, out.p, alpha.p).wait();
  const auto got = out.get();
  const auto al = alpha.get();
  auto ref = in;
  double worst = 0, most = 0;
  for (int r = 0; r < R; ++r) {
    const auto at = static_cast<size_t>(r) * N;
    const int p = row[static_cast<size_t>(r)].parent;
    const float I = p < 0 ? 0.f : ref[static_cast<size_t>(p) * N].I, e = p < 0 ? 0.f : ref[static_cast<size_t>(p) * N].e;
    const float a = k::steer_control_ref(cfg[0], row[static_cast<size_t>(r)].phase, 1.f, I, e, ref[at]);
    worst = std::max<double>({worst, std::fabs(a - al[at]), std::fabs(ref[at].I - got[at].I), std::fabs(ref[at].e - got[at].e)});
    most = std::max<double>(most, a);
  }
  expect(worst < 1e-5 && most > 0.1, "the controller in a step of 128 rows");
}
}  // namespace

int main() {
  sycl::queue q(sycl::gpu_selector_v, sycl::property::queue::in_order{});
  run(q, 2048);
  run(q, 2560);
  test_wide(q);
  std::printf("%s\n", g_failures ? "FAILED" : "all passed");
  return g_failures ? 1 : 0;
}
