// Gate for the GQA kernels at arch muse's shape (Muse Glimmer: head_dim 128, 16 q heads per kv head, the block output gate,
// weightless q / k norms, q x 3.87), modelled on test_gqa_flint.cpp. Two layer kinds: sliding (rope over 128 dims, window
// 2048, the KV in a ring) and global (no rope, the whole context). One card with the model's 32 q / 2 kv heads, hidden 512,
// synthetic projections (dense bf16 and W4); the KV pool holds random history.
// Checks, teacher-forced at the device's own projections: q and the written K / V rows vs the host's norm / scale / rope
// (<= 1 bf16 ulp), the gated attention rows vs softmax . V x sigmoid(gate) in double over the stored K / V; and bit
// identities: R rows == R one-row steps, rerun. The split merge, the many-row batch body and the fa body against the
// reference; the refused shapes.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "xenithium/kernels/attention/gqa.hpp"
#include "xenithium/kernels/attention/qsa_ref.hpp"
#include "xenithium/kernels/pack.hpp"
#include "xenithium/kernels/rows.hpp"
#include "xenithium/rt/device.hpp"

namespace {
namespace k = xenithium::kernels;
using bf16 = sycl::ext::oneapi::bfloat16;
using MK = xenithium::l0::MemKind;

int g_failures = 0;
void expect(bool ok, const std::string &what) {
  std::printf("[%s] %s\n", ok ? "PASS" : "FAIL", what.c_str());
  if (!ok) ++g_failures;
}
float bfr(float v) { return k::bf16_value(k::bf16_bits(v)); }
float ulp_bf16(float v) {
  const float a = std::fabs(v);
  if (a < 1e-30f) return 1e-30f;
  return std::ldexp(1.f, std::ilogb(a) - 7);
}

struct Ctx {
  xenithium::Device &dev;
  sycl::queue &q;
  std::vector<void *> mem;
  template <class T>
  T *alloc(size_t n) {
    T *p = dev.alloc<T>(std::max<size_t>(n, 4096 / sizeof(T)), MK::Device);
    mem.push_back(p);
    return p;
  }
  void clear() {
    for (void *p : mem) dev.release(p);
    mem.clear();
  }
};

k::W4Mat make_w4(Ctx &cx, int n, int kk, float sd, std::mt19937 &rng) {
  std::vector<uint32_t> qw(static_cast<size_t>(kk / 8) * n);
  for (auto &v : qw) v = static_cast<uint32_t>(rng());
  std::vector<sycl::half> sc(static_cast<size_t>(kk / 128) * n);
  std::uniform_real_distribution<float> us(0.5f, 1.5f);
  for (auto &v : sc) v = sycl::half(us(rng) * sd / 4.6f);
  std::vector<uint8_t> blocks(static_cast<size_t>(n) * kk / 2);
  k::pack_w4_gptq(qw.data(), n, kk, blocks.data());
  auto *wb = cx.alloc<uint8_t>(blocks.size());
  auto *sb = cx.alloc<sycl::half>(sc.size());
  cx.q.memcpy(wb, blocks.data(), blocks.size());
  cx.q.memcpy(sb, sc.data(), sc.size() * 2).wait();
  k::W4Mat m;
  m.w = wb, m.scales = sb, m.n = n, m.k = kk;
  return m;
}

k::DenseWeights make_bf16(Ctx &cx, int n, int kk, float sd, std::mt19937 &rng) {
  std::normal_distribution<float> nd(0.f, sd);
  std::vector<uint16_t> b(static_cast<size_t>(n) * kk), packed(k::dense_packed_elems(n, kk));
  for (auto &v : b) v = k::bf16_bits(nd(rng));
  k::pack_dense_bf16(b.data(), n, kk, packed.data());
  auto *p = cx.alloc<uint16_t>(packed.size());
  cx.q.memcpy(p, packed.data(), packed.size() * 2).wait();
  return k::DenseWeights{p, nullptr, k::DenseKind::bf16, n, kk};
}

constexpr int kD = 128, kWin = 2048, kRowsMax = 16;

struct Rig {
  k::GqaShape s;
  k::GqaWeights w;
  k::GqaCache c;
  k::GqaScratch sc;
  int32_t *pos = nullptr;
  bf16 *rope = nullptr, *x = nullptr, *out = nullptr;
  std::vector<uint16_t> rope_h;
  int cap = 0, phys = 0;
};

Rig make_rig(Ctx &cx, k::QsaKv kv, int cap, bool sliding, int ring, uint32_t seed, bool dense) {
  Rig r;
  r.s = k::GqaShape{512, 32, 2, 1, 0, 1e-5f, kv};
  r.s.head_dim = kD, r.s.gate = true, r.s.gate_block = true, r.s.qk_norm = true, r.s.q_scale = 3.87f;
  r.s.rot = sliding ? 128 : 0, r.s.window = sliding ? kWin : 0;
  r.cap = cap;
  std::mt19937 rng(seed);
  const float osd = 1.f / std::sqrt(static_cast<float>(r.s.o_k()));
  if (dense) r.w.qkv_d = make_bf16(cx, r.s.qkv_n(), r.s.hidden, 0.05f, rng), r.w.o_d = make_bf16(cx, r.s.hidden, r.s.o_k(), osd, rng);
  else r.w.qkv = make_w4(cx, r.s.qkv_n(), r.s.hidden, 0.05f, rng), r.w.o = make_w4(cx, r.s.hidden, r.s.o_k(), osd, rng);
  const int hkv = r.s.hkv(), hq = r.s.hq();
  r.phys = sliding ? ring : cap / 64;
  r.c.max_tokens = cap, r.c.ring_pages = sliding ? ring : 0, r.c.slot_pages = r.phys;
  std::vector<int32_t> pt(r.phys);
  for (int i = 0; i < r.phys; ++i) pt[i] = r.phys - 1 - i;
  auto *ptd = cx.alloc<int32_t>(r.phys);
  cx.q.memcpy(ptd, pt.data(), r.phys * 4).wait();
  r.c.pages = ptd;
  const size_t elems = static_cast<size_t>(r.phys) * hkv * 64 * kD * r.s.kv_elem(), ns = static_cast<size_t>(r.phys) * hkv * 64;
  r.c.k = cx.alloc<uint8_t>(elems), r.c.v = cx.alloc<uint8_t>(elems);
  std::vector<uint8_t> hk(elems), hv(elems);
  std::normal_distribution<float> nd(0.f, 1.f);
  if (kv == k::QsaKv::i8) {
    for (size_t i = 0; i < elems; ++i) hk[i] = static_cast<uint8_t>(rng() % 255 - 127), hv[i] = static_cast<uint8_t>(rng() % 255 - 127);
    r.c.ks = cx.alloc<float>(ns), r.c.vs = cx.alloc<float>(ns);
    const std::vector<float> sv(ns, 1.7f / 127.f);
    cx.q.memcpy(r.c.ks, sv.data(), ns * 4);
    cx.q.memcpy(r.c.vs, sv.data(), ns * 4).wait();
  } else {
    auto *pk = reinterpret_cast<uint16_t *>(hk.data()), *pv = reinterpret_cast<uint16_t *>(hv.data());
    for (size_t i = 0; i < elems / 2; ++i) pk[i] = k::bf16_bits(nd(rng)), pv[i] = k::bf16_bits(nd(rng));
  }
  cx.q.memcpy(r.c.k, hk.data(), elems);
  cx.q.memcpy(r.c.v, hv.data(), elems).wait();
  if (sliding) {
    r.rope_h = k::qsa_rope_table(cap, 128, 1e4, k::QsaYarn{});
    r.rope = cx.alloc<bf16>(r.rope_h.size());
    cx.q.memcpy(r.rope, r.rope_h.data(), r.rope_h.size() * 2).wait();
  }
  const size_t R = kRowsMax;
  r.sc.y = cx.alloc<float>(R * r.s.qkv_n()), r.sc.q = cx.alloc<bf16>(R * hq * kD), r.sc.part = cx.alloc<float>(k::gqa_part_floats(r.s, kRowsMax));
  r.sc.attn = cx.alloc<bf16>(R * hq * kD), r.sc.partial = cx.alloc<float>(R * r.s.hidden);
  r.pos = cx.alloc<int32_t>(1), r.x = cx.alloc<bf16>(R * r.s.hidden), r.out = cx.alloc<bf16>(R * r.s.hidden);
  std::vector<bf16> xh(R * r.s.hidden);
  for (auto &v : xh) v = bf16(nd(rng));
  cx.q.memcpy(r.x, xh.data(), xh.size() * 2).wait();
  return r;
}

std::vector<uint16_t> host16(Ctx &cx, const bf16 *p, size_t n) {
  std::vector<uint16_t> a(n);
  cx.q.memcpy(a.data(), p, n * 2).wait();
  return a;
}

std::vector<uint16_t> step(Ctx &cx, Rig &r, int rows, int p, const bf16 *x = nullptr, int attn_rows = 0, int grf = 0) {
  cx.q.memcpy(r.pos, &p, 4).wait();
  k::GqaStep st;
  st.attn_rows = attn_rows, st.attn_grf = grf;
  st.pos = r.pos, st.pos_bound = std::min(r.cap, p + rows + 64);
  k::gqa_decode(cx.q, r.s, rows, x ? x : r.x, r.w, r.c, r.rope, st, r.sc, nullptr, 0, r.out);
  cx.q.wait_and_throw();
  return host16(cx, r.sc.attn, static_cast<size_t>(rows) * r.s.o_k());
}

void check(Ctx &cx, Rig &r, int rows, int p, const std::vector<uint16_t> &attn, const std::string &label, const float *dy, const bf16 *dq) {
  const int hq = r.s.hq(), hkv = r.s.hkv(), G = r.s.grp(), ldy = r.s.qkv_n(), qn = r.s.q_n(), win = r.s.window;
  std::vector<float> y(static_cast<size_t>(rows) * ldy);
  cx.q.memcpy(y.data(), dy, y.size() * 4).wait();
  const std::vector<uint16_t> qd = host16(cx, dq, static_cast<size_t>(rows) * hq * kD);
  const bool i8 = r.s.kv == k::QsaKv::i8;
  const size_t elems = static_cast<size_t>(r.phys) * hkv * 64 * kD * r.s.kv_elem(), ns = static_cast<size_t>(r.phys) * hkv * 64;
  std::vector<uint8_t> hk(elems), hv(elems);
  std::vector<float> ks(i8 ? ns : 0), vs(i8 ? ns : 0);
  std::vector<int32_t> pt(r.phys);
  cx.q.memcpy(pt.data(), r.c.pages, r.phys * 4);
  cx.q.memcpy(hk.data(), r.c.k, elems);
  cx.q.memcpy(hv.data(), r.c.v, elems).wait();
  if (i8) cx.q.memcpy(ks.data(), r.c.ks, ns * 4), cx.q.memcpy(vs.data(), r.c.vs, ns * 4).wait();
  auto kval = [&](const std::vector<uint8_t> &pool, const std::vector<float> &sc, int tok, int h, int d) -> float {
    const size_t slot = (static_cast<size_t>(pt[k::gqa_ring_page(tok, r.c.ring_pages)]) * hkv + h) * 64 + tok % 64;
    if (i8) return static_cast<float>(static_cast<int8_t>(pool[slot * kD + d])) * sc[slot];
    uint16_t b;
    std::memcpy(&b, &pool[(slot * kD + d) * 2], 2);
    return k::bf16_value(b);
  };
  auto norm_rope = [&](const float *v, float scale, int pos, float *o) {
    float n[kD];
    double ss = 0;
    for (int d = 0; d < kD; ++d) ss += static_cast<double>(bfr(v[d])) * bfr(v[d]);
    const float inv = 1.f / std::sqrt(static_cast<float>(ss / kD) + r.s.eps);
    for (int d = 0; d < kD; ++d) n[d] = bfr(bfr(v[d]) * inv * scale);
    for (int d = 0; d < kD; ++d) {
      if (!r.s.rot) {
        o[d] = n[d];
        continue;
      }
      const uint16_t *row = &r.rope_h[static_cast<size_t>(pos) * kD];
      const float cs = k::bf16_value(row[d % 64]), sn = k::bf16_value(row[64 + d % 64]);
      o[d] = bfr(d < 64 ? n[d] * cs - n[d + 64] * sn : n[d] * cs + n[d - 64] * sn);
    }
  };
  size_t q_off = 0, q_bad = 0, kv_bad = 0;
  double worst = 0;
  std::vector<float> qh(kD), kh(kD);
  for (int rr = 0; rr < rows; ++rr) {
    const int pp = p + rr;
    const float *yr = &y[static_cast<size_t>(rr) * ldy];
    for (int h = 0; h < hq; ++h) {
      norm_rope(yr + h * kD, r.s.q_scale, pp, qh.data());  // the q rows lie side by side (gate_block)
      for (int d = 0; d < kD; ++d) {
        const float dv = k::bf16_value(qd[(static_cast<size_t>(rr) * hq + h) * kD + d]);
        q_off += dv != qh[d], q_bad += std::fabs(dv - qh[d]) > ulp_bf16(qh[d]);
      }
    }
    for (int h = 0; h < hkv; ++h) {
      norm_rope(yr + qn + h * kD, 1.f, pp, kh.data());
      const float *vr = yr + qn + (hkv + h) * kD;
      float ak = 0, av = 0;
      for (int d = 0; d < kD; ++d) ak = std::max(ak, std::fabs(kh[d])), av = std::max(av, std::fabs(bfr(vr[d])));
      for (int d = 0; d < kD; ++d) {
        const float tk = i8 ? ak / 127.f * 1.01f : ulp_bf16(kh[d]) * 2.01f, tv = i8 ? av / 127.f * 1.01f : ulp_bf16(bfr(vr[d]));
        kv_bad += std::fabs(kval(hk, ks, pp, h, d) - kh[d]) > tk || std::fabs(kval(hv, vs, pp, h, d) - bfr(vr[d])) > tv;
      }
    }
    const int lo = win > 0 && pp + 1 > win ? pp + 1 - win : 0;
    for (int h = 0; h < hq; ++h) {
      const int kvh = h / G;
      std::vector<double> sc(static_cast<size_t>(pp) + 1), o(kD, 0.0);
      double mx = -1e300, l = 0, ss = 0;
      for (int t = lo; t <= pp; ++t) {
        double dot = 0;
        for (int d = 0; d < kD; ++d) dot += static_cast<double>(k::bf16_value(qd[(static_cast<size_t>(rr) * hq + h) * kD + d])) * kval(hk, ks, t, kvh, d);
        sc[t] = dot / std::sqrt(128.0), mx = std::max(mx, sc[t]);
      }
      for (int t = lo; t <= pp; ++t) l += (sc[t] = std::exp(sc[t] - mx));
      for (int t = lo; t <= pp; ++t)
        for (int d = 0; d < kD; ++d) o[d] += sc[t] / l * kval(hv, vs, t, kvh, d);
      for (int d = 0; d < kD; ++d) o[d] *= 1.0 / (1.0 + std::exp(-static_cast<double>(bfr(yr[k::gqa_gate_col(true, hq, h, kD) + d])))), ss += o[d] * o[d];
      const double rms = std::sqrt(ss / kD);
      for (int d = 0; d < kD; ++d) {
        const double e = std::fabs(k::bf16_value(attn[(static_cast<size_t>(rr) * hq + h) * kD + d]) - o[d]) / std::max({std::fabs(o[d]), rms, 1e-30});
        worst = std::isfinite(e) ? std::max(worst, e) : HUGE_VAL;
      }
    }
  }
  const size_t nq = static_cast<size_t>(rows) * hq * kD;
  char buf[320];
  std::snprintf(buf, sizeof buf, "%s: q %zu / %zu off by 1 ulp (%zu worse), K / V rows %zu bad, gated attn worst %.2e of max(|ref|, rms)", label.c_str(), q_off, nq,
                q_bad, kv_bad, worst);
  expect(q_bad * 1000 <= nq && q_off * 100 <= nq && kv_bad == 0 && worst <= 2.0 / 128, buf);
}

template <class F>
bool refuses(F &&f) {
  try {
    f();
  } catch (const std::invalid_argument &) {
    return true;
  }
  return false;
}

void run(Ctx &cx, k::QsaKv kv, bool sliding, bool dense) {
  const std::string kn = std::string(kv == k::QsaKv::i8 ? "int8" : "bf16") + (sliding ? " sliding" : " global") + (dense ? " bf16 weights" : " W4 weights");
  const int cap = 6144;
  for (const int p : {0, 63, 2040, 2048, 5000})
    for (const int rows : {1, 4, 7, 8, 16}) {
      Rig r = make_rig(cx, kv, cap, sliding, k::gqa_win_tiles(kWin, kRowsMax), 1000 + p, dense);
      const std::string lab = kn + " " + std::to_string(rows) + " row(s) at " + std::to_string(p);
      const auto a = step(cx, r, rows, p);
      check(cx, r, rows, p, a, lab, r.sc.y, r.sc.q);
      expect(step(cx, r, rows, p) == a, lab + ": rerun bit-identical");
      expect(step(cx, r, rows, p, nullptr, 4, 256) == a, lab + ": 4-row groups at 256 GRF == 1-row groups bit for bit");
      r.s.split_merge = true;
      check(cx, r, rows, p, step(cx, r, rows, p), lab + " (split merge)", r.sc.y, r.sc.q);
      if (rows > 1) {
        Rig r1 = make_rig(cx, kv, cap, sliding, k::gqa_win_tiles(kWin, kRowsMax), 1000 + p, dense);
        bool seq = true;
        for (int i = 0; i < rows; ++i) {
          const auto a1 = step(cx, r1, 1, p + i, r.x + static_cast<size_t>(i) * r.s.hidden);
          seq &= std::equal(a1.begin(), a1.end(), a.begin() + static_cast<size_t>(i) * r.s.o_k());
        }
        expect(seq, lab + " == one-row steps bit for bit");
      }
      cx.clear();
    }
  Rig r = make_rig(cx, kv, cap, sliding, 33, 78, dense);
  if (sliding) expect(refuses([&] { step(cx, r, 8, 700); }), kn + ": a 33-page ring is refused for window 2048 at 8 rows");
  r.s.gate_block = false;
  expect(refuses([&] { step(cx, r, 1, 700); }), kn + ": null norms and q_scale without gate_block are refused");
  cx.clear();
}

void run_rows(Ctx &cx, k::QsaKv kv, bool sliding, bool dense, int m, int pos0) {
  Rig r = make_rig(cx, kv, 6144, sliding, k::gqa_win_tiles(kWin, m), 7000 + pos0, dense);
  const int H = r.s.hidden;
  std::mt19937 rng(99 + m);
  std::normal_distribution<float> nd(0.f, 1.f);
  std::vector<bf16> xh(static_cast<size_t>(m) * H);
  for (auto &v : xh) v = bf16(nd(rng));
  auto *x = cx.alloc<bf16>(xh.size());
  cx.q.memcpy(x, xh.data(), xh.size() * 2).wait();
  std::vector<int32_t> p4((m + 3) / 4);
  for (size_t i = 0; i < p4.size(); ++i) p4[i] = pos0 + 4 * static_cast<int>(i);
  auto *dp4 = cx.alloc<int32_t>(p4.size());
  cx.q.memcpy(dp4, p4.data(), p4.size() * 4).wait();
  k::GqaRowsScratch sc;
  sc.y = cx.alloc<float>(static_cast<size_t>(m) * r.s.qkv_n()), sc.q = cx.alloc<bf16>(static_cast<size_t>(m) * r.s.o_k());
  sc.part = cx.alloc<float>(k::gqa_part_floats(r.s, k::kGqaRowsBatch));
  sc.attn = cx.alloc<bf16>(static_cast<size_t>(m) * r.s.o_k()), sc.partial = cx.alloc<float>(static_cast<size_t>(m) * H);
  auto *out = cx.alloc<bf16>(static_cast<size_t>(m) * H);
  r.c.slot_pages = 0;
  const std::string kn = std::string(kv == k::QsaKv::i8 ? "int8" : "bf16") + (sliding ? " sliding" : " global") + (dense ? " bf16 weights " : " W4 weights ") +
                         std::to_string(m) + " rows at " + std::to_string(pos0);
  struct Body {
    int attn, qk;
    bool p_lo;
    const char *name;
  };
  for (const Body &b : {Body{k::kGqaAttnBatch, 0, true, "batch body"}, Body{k::kGqaAttnFa, 0, true, "fa body"}, Body{k::kGqaAttnFa, 0, false, "fa body, P hi only"},
                        Body{k::kGqaAttnFa, 2, false, "fa body, int8 q.k"}}) {
    if (b.qk && kv != k::QsaKv::i8) continue;
    k::gqa_rows(cx.q, r.s, m, x, r.w, r.c, r.rope, dp4, pos0, sc, nullptr, 0, out, b.attn, 0, b.p_lo, b.qk);
    cx.q.wait_and_throw();
    check(cx, r, m, pos0, host16(cx, sc.attn, static_cast<size_t>(m) * r.s.o_k()), kn + " (" + b.name + ")", sc.y, sc.q);
  }
  cx.clear();
}

}  // namespace

int main() {
  try {
    const auto loader = xenithium::l0::Loader::open();
    if (loader.size() == 0) {
      std::printf("no device\n");
      return 1;
    }
    xenithium::Device dev = xenithium::Device::open(loader, 0);
    Ctx cx{dev, dev.compute(), {}};
    for (const k::QsaKv kv : {k::QsaKv::bf16, k::QsaKv::i8})
      for (const bool sl : {true, false}) {
        run(cx, kv, sl, true);
        for (const auto &[m, pos0] : std::vector<std::pair<int, int>>{{64, 0}, {300, 2000}, {37, 4000}, {700, 300}}) run_rows(cx, kv, sl, true, m, pos0);
        run_rows(cx, kv, sl, false, 300, 2000);
      }
  } catch (const std::exception &e) {
    std::printf("[FAIL] exception: %s\n", e.what());
    return 1;
  }
  std::printf("%s: %d failure(s)\n", g_failures ? "FAILED" : "OK", g_failures);
  return g_failures ? 1 : 0;
}
