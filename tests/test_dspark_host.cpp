// Host-only gate for the Inkling 2 DSpark drafter's CPU reference (xenithium/kernels/drafter/dspark.hpp,
// src/arch/inkling2/dspark.hpp): the 4-tap fuse and NeoX RoPE, the 8-row block mask, the Markov recurrence and its prev
// update over 7 drafts (Basalt ee91017), exhaustive vs 2-bit screen head parity, and prefix acceptance.
// Standalone: g++ -std=c++20 -O2 -Iinclude -Isrc tests/test_dspark_host.cpp src/kernels/drafter/dspark.cpp
//             src/arch/inkling2/dspark.cpp
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "arch/inkling2/dspark.hpp"
#include "xenithium/kernels/drafter/dspark.hpp"

namespace ds = xenithium::kernels::dspark;
namespace ik = xenithium::arch::inkling2;

namespace {

int g_fail = 0;
#define CHECK(cond, ...)                         \
  do {                                           \
    if (!(cond)) {                               \
      std::printf("FAIL %s:%d ", __FILE__, __LINE__); \
      std::printf(__VA_ARGS__);                  \
      std::printf("\n");                         \
      ++g_fail;                                  \
    }                                            \
  } while (0)

std::mt19937 rng(1234);
std::vector<float> randv(size_t n, float scale) {
  std::uniform_real_distribution<float> u(-scale, scale);
  std::vector<float> v(n);
  for (auto &x : v) x = u(rng);
  return v;
}
ds::DsparkTensorView f32v(const std::vector<float> &v, int64_t rows, int64_t cols) { return {v.data(), ds::DType::F32, rows, cols}; }

void test_fuse_and_rope() {
  const float fuse[16] = {0.1f, -2.f, 3.f, 0.5f, 1, 1, 1, 1, -5, 0, 5, 0, 20, 21, 19, 18};
  float coeff[16];
  ds::fuse_coeffs(fuse, coeff);
  for (int j = 0; j < 4; ++j) {
    double s = 0, e[4];
    for (int i = 0; i < 4; ++i) s += e[i] = std::exp(static_cast<double>(fuse[j * 4 + i]));
    for (int i = 0; i < 4; ++i) CHECK(std::fabs(coeff[j * 4 + i] - e[i] / s) < 1e-7, "coeff %d %d", j, i);
  }
  std::vector<std::vector<float>> taps(4);
  for (auto &t : taps) t = randv(ds::kWidth, 3.f);
  const auto gamma = randv(ds::kWidth, 1.f);
  const float *tp[4] = {taps[0].data(), taps[1].data(), taps[2].data(), taps[3].data()};
  std::vector<float> f(ds::kWidth);
  ds::mix_ref(tp, coeff + 4, gamma.data(), f.data());
  std::vector<double> m(ds::kWidth);
  double ss = 0;
  for (int c = 0; c < ds::kWidth; ++c) {
    for (int i = 0; i < 4; ++i) m[c] += static_cast<double>(coeff[4 + i]) * taps[i][c];
    ss += m[c] * m[c];
  }
  const double inv = 1.0 / std::sqrt(ss / ds::kWidth + 1e-6);
  double err = 0;
  for (int c = 0; c < ds::kWidth; ++c) err = std::max(err, std::fabs(f[c] - gamma[c] * m[c] * inv));
  CHECK(err < 1e-5, "mix max error %g", err);

  // NeoX: pair (i, i + 64) rotated by p * 1e6^(-2i/128); scores depend only on the position difference
  auto q = randv(ds::kHeadDim, 1.f), k = randv(ds::kHeadDim, 1.f);
  auto q0 = q;
  ds::rope_neox_ref(q0.data(), 1, 0);
  CHECK(q0 == q, "rope at 0 is the identity");
  auto qr = q;
  ds::rope_neox_ref(qr.data(), 1, 777);
  for (int i : {0, 31, 63}) {
    const double a = 777.0 * std::pow(1e6, -2.0 * i / 128.0);
    const double e0 = q[i] * std::cos(a) - q[i + 64] * std::sin(a), e1 = q[i] * std::sin(a) + q[i + 64] * std::cos(a);
    CHECK(std::fabs(qr[i] - e0) < 1e-4 && std::fabs(qr[i + 64] - e1) < 1e-4, "rope pair %d", i);
  }
  auto dot_at = [&](int64_t pq, int64_t pk) {
    auto a = q, b = k;
    ds::rope_neox_ref(a.data(), 1, pq);
    ds::rope_neox_ref(b.data(), 1, pk);
    double s = 0;
    for (int d = 0; d < ds::kHeadDim; ++d) s += static_cast<double>(a[d]) * b[d];
    return s;
  };
  CHECK(std::fabs(dot_at(5, 3) - dot_at(1002, 1000)) < 2e-3, "rope relative");
}

// Zero keys make every visible score equal: channel 0 of V holds the position, so the output is the mean visible position.
// Channel 1 of V holds the KV group, so query head h reads group h / 3.
void test_block_mask() {
  for (int layer = 0; layer < 3; ++layer)
    for (const int64_t pos : {int64_t{10}, int64_t{2000}}) {
      const int64_t context = 4096, cap = layer == 1 ? context + ds::kBlock : ds::kLocalCells;
      std::vector<uint16_t> k(static_cast<size_t>(cap) * ds::kKV, 0), v(static_cast<size_t>(cap) * ds::kKV, 0);
      for (int64_t t = 0; t < pos + ds::kBlock; ++t)   // older positions first: the ring keeps the newest
        for (int g = 0; g < ds::kKvHeads; ++g) {
          v[static_cast<size_t>(t % cap) * ds::kKV + g * ds::kHeadDim + 0] = ds::f32_to_f16(static_cast<float>(t));
          v[static_cast<size_t>(t % cap) * ds::kKV + g * ds::kHeadDim + 1] = ds::f32_to_f16(static_cast<float>(g));
        }
      std::vector<float> q(static_cast<size_t>(ds::kBlock) * ds::kQ, 0.f), out(q.size());
      ds::block_attn_ref(q.data(), k.data(), v.data(), cap, layer, pos, out.data());
      const int64_t lo = layer == 1 ? 0 : std::max<int64_t>(0, pos - ds::kWindow);
      const double want = (lo + pos + ds::kBlock - 1) / 2.0;
      for (int r = 0; r < ds::kBlock; ++r)
        for (int h = 0; h < ds::kHeads; ++h) {
          const float *o = out.data() + static_cast<size_t>(r) * ds::kQ + h * ds::kHeadDim;
          CHECK(std::fabs(o[0] - want) < 1e-2 * std::max(1.0, want * 1e-3), "layer %d pos %lld row %d head %d: mean %g want %g", layer,
                static_cast<long long>(pos), r, h, o[0], want);
          CHECK(o[1] == static_cast<float>(h / 3), "GQA group of head %d", h);
        }
    }
}

void test_markov_step() {
  const auto w = randv(static_cast<size_t>(ds::kRnn) * 2 * ds::kRank, 0.06f);
  const auto ctx = randv(ds::kRnn, 1.f), w1 = randv(ds::kRank, 1.f);
  auto state = randv(ds::kRank, 0.5f);
  std::vector<double> st(state.begin(), state.end());
  std::vector<float> latent(ds::kRank);
  for (int step = 0; step < 7; ++step) {
    std::vector<double> xs(2 * ds::kRank);
    for (int i = 0; i < ds::kRank; ++i) xs[i] = st[i], xs[ds::kRank + i] = w1[i];
    std::vector<double> r(ds::kRnn), nst(ds::kRank), lat(ds::kRank);
    for (int o = 0; o < ds::kRnn; ++o) {
      r[o] = ctx[o];
      for (int c = 0; c < 2 * ds::kRank; ++c) r[o] += static_cast<double>(w[static_cast<size_t>(o) * 2 * ds::kRank + c]) * xs[c];
    }
    for (int j = 0; j < ds::kRank; ++j) {
      const double g = 1.0 / (1.0 + std::exp(-r[j]));
      nst[j] = g * st[j] + (1 - g) * std::tanh(r[ds::kRank + j]);
      lat[j] = std::tanh(r[2 * ds::kRank + j]);
    }
    st = nst;
    ds::markov_step_ref(ctx.data(), f32v(w, ds::kRnn, 2 * ds::kRank), w1.data(), state.data(), latent.data());
    double e = 0;
    for (int j = 0; j < ds::kRank; ++j) e = std::max({e, std::fabs(state[j] - st[j]), std::fabs(static_cast<double>(latent[j]) - lat[j])});
    CHECK(e < 1e-4, "markov step %d error %g", step, e);
  }
}

// The synthetic drafter: full geometry, a small vocabulary, block weights small enough that rows differ.
struct Synth {
  int64_t vocab = 512;
  std::vector<float> big, embd, head, w1, rnn, rnn_b, out_w, out_b, ones, mask;
  float fuse[16] = {0.3f, 0.1f, -0.2f, 0.9f, 0, 0, 0, 0, 1, 0.5f, 0, -1, -0.4f, 0.2f, 0.6f, 1.2f};
  ik::DsparkWeightsDesc desc;
  Synth() {
    big = randv(static_cast<size_t>(ds::kFfn) * ds::kWidth, 0.01f);
    embd = randv(static_cast<size_t>(vocab) * ds::kWidth, 1.f);
    head = randv(static_cast<size_t>(vocab) * ds::kWidth, 0.05f);
    w1 = randv(static_cast<size_t>(vocab) * ds::kRank, 8.f);
    rnn = randv(static_cast<size_t>(ds::kRnn) * ds::kRnnIn, 0.03f);
    rnn_b = randv(ds::kRnn, 0.1f);
    out_w = randv(static_cast<size_t>(ds::kWidth) * ds::kRank, 1.f);
    out_b = randv(ds::kWidth, 0.1f);
    ones.assign(ds::kFfn, 1.f);
    mask = randv(ds::kWidth, 1.f);
    desc.fuse_weight = fuse;
    for (auto &L : desc.layer) {
      L.wq = f32v(big, ds::kQ, ds::kWidth);
      L.wk = L.wv = L.k_ctx = L.v_ctx = f32v(big, ds::kKV, ds::kWidth);
      L.wo = f32v(big, ds::kWidth, ds::kQ);
      L.gate = L.up = f32v(big, ds::kFfn, ds::kWidth);
      L.down = f32v(big, ds::kWidth, ds::kFfn);
      L.attn_norm = L.post_norm = L.dflare_norm = L.q_norm = L.k_norm = L.k_ctx_norm = ones.data();
    }
    desc.norm = desc.markov_dflare_norm = desc.token_embd_norm = ones.data();
    desc.mask_embed = mask.data();
    desc.rnn_w = f32v(rnn, ds::kRnn, ds::kRnnIn);
    desc.rnn_b = rnn_b.data();
    desc.out_w = f32v(out_w, ds::kWidth, ds::kRank);
    desc.out_b = out_b.data();
    desc.w1 = f32v(w1, vocab, ds::kRank);
    desc.head = f32v(head, vocab, ds::kWidth);
    desc.token_embd = f32v(embd, vocab, ds::kWidth);
  }
};

// Each draft's recurrence reads the w1 row of the previous draft's pick (Basalt ee91017: on sm_86 the other lanes read a
// stale *prev). The expected chain is rebuilt from the kernels; the stale chain must differ, or the test cannot see the bug.
void test_prev_chain(Synth &s) {
  ik::DsparkConfig cfg;
  cfg.context = 64;
  cfg.n_vocab = s.vocab;
  ik::DsparkHostDrafter d;
  std::string err;
  CHECK(d.init(s.desc, cfg, err), "init: %s", err.c_str());
  const int64_t pos = 20;
  std::vector<std::vector<float>> taps(4);
  for (auto &t : taps) t = randv(static_cast<size_t>(pos) * ds::kWidth, 1.f);
  const float *tp[4] = {taps[0].data(), taps[1].data(), taps[2].data(), taps[3].data()};
  d.commit(tp, static_cast<int>(pos), 0);
  ik::DsparkDraftResult r;
  CHECK(d.draft(7, pos, 7, r, err), "draft: %s", err.c_str());

  // f at pos - 1, the Markov mix of the last committed row
  std::vector<float> f(ds::kWidth);
  const float *last[4] = {tp[0] + (pos - 1) * ds::kWidth, tp[1] + (pos - 1) * ds::kWidth, tp[2] + (pos - 1) * ds::kWidth,
                          tp[3] + (pos - 1) * ds::kWidth};
  ds::mix_ref(last, d.coeff() + 12, s.ones.data(), f.data());
  // the block rows come from the drafter (r.h); the chain owns the recurrence and the prev update
  auto chain = [&](bool stale, std::vector<int32_t> &ids) {
    std::vector<float> state(ds::kRank, 0.f), latent(ds::kRank), ctx(ds::kRnn), w1r(ds::kRank);
    int32_t prev = 7, prev_prev = 7;
    for (int i = 0; i < 7; ++i) {
      const float *hrow = r.h.data() + static_cast<size_t>(i) * ds::kWidth;
      for (int o = 0; o < ds::kRnn; ++o) {
        double a = s.rnn_b[o];
        for (int c = 0; c < ds::kWidth; ++c)
          a += static_cast<double>(s.rnn[static_cast<size_t>(o) * ds::kRnnIn + 2 * ds::kRank + c]) * hrow[c] +
               static_cast<double>(s.rnn[static_cast<size_t>(o) * ds::kRnnIn + 2 * ds::kRank + ds::kWidth + c]) * f[c];
        ctx[o] = static_cast<float>(a);
      }
      const int32_t use = stale ? prev_prev : prev;
      std::memcpy(w1r.data(), s.w1.data() + static_cast<size_t>(use) * ds::kRank, sizeof(float) * ds::kRank);
      std::vector<float> sp(static_cast<size_t>(ds::kRnn) * 2 * ds::kRank);
      for (int o = 0; o < ds::kRnn; ++o)
        std::memcpy(sp.data() + static_cast<size_t>(o) * 2 * ds::kRank, s.rnn.data() + static_cast<size_t>(o) * ds::kRnnIn,
                    sizeof(float) * 2 * ds::kRank);
      ds::markov_step_ref(ctx.data(), f32v(sp, ds::kRnn, 2 * ds::kRank), w1r.data(), state.data(), latent.data());
      const ds::DsparkPick p = ds::head_exact_ref(d.head_args(), hrow, latent.data(), nullptr);
      ids.push_back(p.id);
      prev_prev = prev;
      prev = p.id;
    }
  };
  std::vector<int32_t> good, stale;
  chain(false, good);
  chain(true, stale);
  for (int i = 0; i < 7; ++i) CHECK(good[i] == r.ids[i], "draft %d: drafter %d, chain %d", i, r.ids[i], good[i]);
  CHECK(good != stale, "the stale-prev chain equals the correct one: the test cannot see the bug");
  for (int i = 0; i < 7; ++i) CHECK(r.conf[i] > 0.f && r.conf[i] <= 1.f, "conf %d = %g", i, r.conf[i]);
  std::printf("drafts:");
  for (int i = 0; i < 7; ++i) std::printf(" %d(%.3f)", r.ids[i], r.conf[i]);
  std::printf("\n");
}

// Q8_0 block weights against BF16 block weights: the same commits and anchors, the drafts and confidences compared.
void test_block_quant(Synth &s) {
  ik::DsparkConfig cb, cq;
  cb.context = cq.context = 64;
  cb.n_vocab = cq.n_vocab = s.vocab;
  cb.block_quant = ik::DsparkBlockQuant::Bf16;
  cq.block_quant = ik::DsparkBlockQuant::Q8_0;
  ik::DsparkHostDrafter db, dq;
  std::string err;
  CHECK(db.init(s.desc, cb, err), "init bf16: %s", err.c_str());
  CHECK(dq.init(s.desc, cq, err), "init q8_0: %s", err.c_str());
  const int64_t pos = 24;
  std::vector<std::vector<float>> taps(4);
  for (auto &t : taps) t = randv(static_cast<size_t>(pos) * ds::kWidth, 1.f);
  const float *tp[4] = {taps[0].data(), taps[1].data(), taps[2].data(), taps[3].data()};
  db.commit(tp, static_cast<int>(pos), 0);
  dq.commit(tp, static_cast<int>(pos), 0);
  int equal = 0, total = 0, prefix_cases = 0;
  float max_dc = 0.f, max_h = 0.f;
  const int32_t anchors[4] = {7, 100, 311, 499};
  const int64_t at[4] = {24, 24, 20, 17};   // a rollback before the last two: their blocks reuse committed cells
  for (int c = 0; c < 4; ++c) {
    if (at[c] < pos) {
      db.rollback(at[c]);
      dq.rollback(at[c]);
    }
    ik::DsparkDraftResult rb, rq;
    CHECK(db.draft(anchors[c], at[c], 7, rb, err), "draft bf16: %s", err.c_str());
    CHECK(dq.draft(anchors[c], at[c], 7, rq, err), "draft q8_0: %s", err.c_str());
    int pre = 0;
    while (pre < 7 && rb.ids[pre] == rq.ids[pre]) ++pre;
    prefix_cases += pre == 7;
    for (int i = 0; i < 7; ++i) {
      equal += rb.ids[i] == rq.ids[i];
      ++total;
      if (i < pre) max_dc = std::max(max_dc, std::fabs(rb.conf[i] - rq.conf[i]));
    }
    float hm = 0.f, dm = 0.f;
    for (size_t e = 0; e < rb.h.size(); ++e) {
      hm = std::max(hm, std::fabs(rb.h[e]));
      dm = std::max(dm, std::fabs(rb.h[e] - rq.h[e]));
    }
    max_h = std::max(max_h, dm / hm);
  }
  std::printf("q8_0 vs bf16 block weights: %d / %d drafts equal, %d / 4 cases equal in all 7, max conf delta %.4f, max h error "
              "%.4f of max |h|\n",
              equal, total, prefix_cases, max_dc, max_h);
  CHECK(equal == total, "q8_0 drafts differ from bf16: %d / %d", equal, total);
  CHECK(max_dc < 0.02f, "q8_0 confidence delta %g", max_dc);
  CHECK(max_h < 0.02f, "q8_0 block rows error %g", max_h);
}

void test_screen_parity() {
  const int64_t vocab = 4096;
  const auto head = randv(static_cast<size_t>(vocab) * ds::kWidth, 0.05f);
  const auto out_w = randv(static_cast<size_t>(ds::kWidth) * ds::kRank, 0.1f), out_b = randv(ds::kWidth, 0.1f);
  std::vector<uint16_t> head_bf(head.size());
  for (size_t i = 0; i < head.size(); ++i) head_bf[i] = ds::f32_to_bf16(head[i]);
  std::vector<uint8_t> head_q8(static_cast<size_t>(vocab) * (ds::kWidth / 32) * ds::kQ8Block);
  for (int64_t v = 0; v < vocab; ++v)
    ds::quantize_q8_0(head.data() + v * ds::kWidth, ds::kWidth, head_q8.data() + v * (ds::kWidth / 32) * ds::kQ8Block);
  ds::DsparkTensorView H{head_q8.data(), ds::DType::Q8_0, vocab, ds::kWidth};
  std::vector<uint8_t> fold;
  std::vector<float> fold_b;
  ds::fold_ref(H, f32v(out_w, ds::kWidth, ds::kRank), out_b.data(), fold, fold_b);
  ds::DsparkHeadArgs a;
  a.head = H;
  a.fold = {fold.data(), ds::DType::Q8_0, vocab, ds::kRank};
  a.fold_b = fold_b.data();
  a.n_vocab = vocab;
  const ds::DsparkScreen hs = ds::screen_pack(H), fs = ds::screen_pack(a.fold);
  a.head_sc = &hs;
  a.fold_sc = &fs;
  // A clear winner must be the exhaustive pick. A flat row may lose a near-tie to the 2-bit error (the blueprint: the
  // screen "can affect proposals"); its pick must then be within 0.1 logit of the best.
  int same = 0, lean_same = 0, trials = 60, max_rescored = 0;
  float worst_gap = 0.f;
  for (int t = 0; t < trials; ++t) {
    const bool lean = t % 2 == 0;
    auto h = randv(ds::kWidth, 1.f);
    if (lean)
      for (int c = 0; c < ds::kWidth; ++c) h[c] += 8.f * head[static_cast<size_t>(t * 61 % vocab) * ds::kWidth + c];
    const auto lat = randv(ds::kRank, 1.f);
    std::vector<float> lg(static_cast<size_t>(vocab));
    const ds::DsparkPick ex = ds::head_exact_ref(a, h.data(), lat.data(), lg.data());
    const ds::DsparkPick sc = ds::head_screen_ref(a, h.data(), lat.data());
    same += ex.id == sc.id;
    lean_same += lean && ex.id == sc.id;
    max_rescored = std::max(max_rescored, sc.rescored);
    worst_gap = std::max(worst_gap, lg[static_cast<size_t>(ex.id)] - lg[static_cast<size_t>(sc.id)]);
    CHECK(sc.conf > 0.f && sc.conf <= 1.f, "screen conf %g", sc.conf);
    if (ex.id == sc.id) CHECK(std::fabs(sc.conf - ex.conf) <= 0.1f * ex.conf + 1e-3f, "conf %g vs exact %g", sc.conf, ex.conf);
  }
  std::printf("screen parity: %d / %d picks equal the exhaustive head (%d / %d with a clear winner), worst gap %.4f logits, "
              "at most %d rows rescored\n", same, trials, lean_same, trials / 2, worst_gap, max_rescored);
  CHECK(lean_same == trials / 2, "a clear winner was missed by the screen");
  CHECK(worst_gap < 0.1f, "a screen pick is %.4f logits below the best", worst_gap);
}

void test_accept() {
  ik::DsparkVerifyPolicy pol;
  pol.eos_ids = {200006};
  pol.budget = 100;
  const int32_t d[7] = {11, 12, 13, 14, 15, 16, 17};
  {  // none accepted: the target's first pick still commits
    const int32_t y[8] = {99, 12, 13, 14, 15, 16, 17, 18};
    const auto r = ik::dspark_accept(d, 7, y, pol);
    CHECK(r.accepted == 0 && r.emit == 1 && r.tokens[0] == 99 && r.advance == 1 && r.next_anchor == 99, "zero accepted");
  }
  {  // partial: 3 accepted, y_3 emitted
    const int32_t y[8] = {11, 12, 13, 50, 15, 16, 17, 18};
    const auto r = ik::dspark_accept(d, 7, y, pol);
    CHECK(r.accepted == 3 && r.emit == 4 && r.tokens[3] == 50 && r.advance == 4 && r.next_anchor == 50, "partial");
  }
  {  // all 7: the bonus pick
    const int32_t y[8] = {11, 12, 13, 14, 15, 16, 17, 18};
    const auto r = ik::dspark_accept(d, 7, y, pol);
    CHECK(r.accepted == 7 && r.emit == 8 && r.tokens[7] == 18 && r.advance == 8 && r.next_anchor == 18, "full");
  }
  {  // EOS inside the accepted prefix ends the reply there
    const int32_t de[7] = {11, 200006, 13, 14, 15, 16, 17};
    const int32_t y[8] = {11, 200006, 13, 14, 15, 99, 17, 18};
    const auto r = ik::dspark_accept(de, 7, y, pol);
    CHECK(r.accepted == 5 && r.emit == 2 && r.eos && r.advance == 2, "eos mid-prefix");
  }
  {  // budget
    ik::DsparkVerifyPolicy b = pol;
    b.budget = 3;
    const int32_t y[8] = {11, 12, 13, 14, 15, 16, 17, 18};
    const auto r = ik::dspark_accept(d, 7, y, b);
    CHECK(r.emit == 3 && r.budget_end && r.advance == 3 && r.next_anchor == 13, "budget");
  }
  {  // depth: sure drafts and a flat verify time take all 7, unsure ones none
    ik::DsparkDepthPolicy p;
    for (int T = 1; T <= 8; ++T) p.observe_verify(T, 0.010 + 0.004 * (T - 1));
    p.observe_draft(0.002);
    const float hi[7] = {0.99f, 0.99f, 0.99f, 0.99f, 0.99f, 0.99f, 0.99f}, lo[7] = {0.01f, 0.01f, 0.01f, 0.01f, 0.01f, 0.01f, 0.01f};
    CHECK(p.choose(hi, 7, 7) == 7, "depth high conf %d", p.choose(hi, 7, 7));
    CHECK(p.choose(lo, 7, 7) == 0, "depth low conf %d", p.choose(lo, 7, 7));
    CHECK(p.choose(hi, 7, 2) == 2, "depth bounded by room");
  }
}

}  // namespace

int main() {
  test_fuse_and_rope();
  test_block_mask();
  test_markov_step();
  test_accept();
  test_screen_parity();
  Synth s;
  test_prev_chain(s);
  test_block_quant(s);
  if (g_fail) {
    std::printf("test_dspark_host: %d failures\n", g_fail);
    return 1;
  }
  std::printf("test_dspark_host: ok\n");
  return 0;
}
