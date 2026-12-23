// CPU, reference code only: the device model gets NaN in the open pair (as make_card's memset 0xFF), the reference gets zeros.
#include "xenithium/kernels/attention/csa_ref.hpp"
#include "xenithium/kernels/attention/csa.hpp"
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>
namespace k = xenithium::kernels;
int main() {
  constexpr int H = 512, D = 512, K = 128;  // reduced hidden width: the pairing does not depend on it
  k::CsaShape s; s.hidden = H; s.eps = 1e-6f; s.cand_src = 1; s.cand_blocks = 2048;
  s.rope_plain = k::csa_rope_plain(10000.f); s.rope_comp = k::csa_rope_yarn(160000.f, 16.f, 32.f, 1.f, 65536);
  s.layers = k::csa_layers({0, 2}, {1}, {1});
  for (int N : {4096, 4097, 70000, 70001, 262145, 262146}) for (int seeded = 0; seeded < 2; ++seeded) {
    std::mt19937 rng(N); std::normal_distribution<float> nd;
    auto f = [&](size_t n, float sd, float mean) { std::vector<float> v(n); for (float &x : v) x = mean + sd * nd(rng); return v; };
    const float sh = 1 / std::sqrt(float(H));
    auto kv = f(size_t(D) * H, sh, 0), kn = f(D, .1f, 1), cv = f(size_t(D) * H, sh, 0), cg = f(size_t(D) * H, sh, 0), cn = f(D, .1f, 1), ik = f(size_t(K) * D, 1 / std::sqrt(512.f), 0), in = f(K, .1f, 1);
    k::CsaRefWeights w; w.kv = kv.data(); w.kv_norm = kn.data(); w.c_kv = cv.data(); w.c_gate = cg.data(); w.c_norm = cn.data(); w.ik = ik.data(); w.ik_norm = in.data();
    const int P = N - 4;
    k::CsaRefSeq ref(2), dev(2);
    auto open = f(2 * D, 1, 0);
    for (auto *st : {&ref, &dev}) {
      st->win[1].n = P; const float fill = st == &ref ? 0.f : NAN;
      st->kv[1].open_v.assign(2 * D, fill); st->kv[1].open_s.assign(2 * D, fill);
      if (seeded) for (int d = 0; d < D; ++d) st->kv[1].open_v[d] = open[d], st->kv[1].open_s[d] = open[D + d];
    }
    k::CsaRefOpts o; o.bf16_points = true;
    for (int r = 0; r < 4; ++r) { auto x = f(H, 1, 0); for (auto *st : {&ref, &dev}) k::csa_ref_store(s, 1, w, x.data(), *st, nullptr, o); }
    const auto &a = ref.kv[1].rows, &b = dev.kv[1].rows; size_t lat = 0, key = 0;
    for (size_t i = 0; i < a.size(); ++i) if (!(a[i] == b[i])) (i % 640 < 512 ? lat : key)++;
    const size_t rows = a.size() / 640;
    std::printf("N=%d (%s) first half of the pair %s: %zu rows, latents wrong %zu of %zu, index keys wrong %zu of %zu\n", N, N % 2 ? "odd" : "even", seeded ? "given" : "missing", rows, lat, rows * 512, key, rows * 128);
  }
}
