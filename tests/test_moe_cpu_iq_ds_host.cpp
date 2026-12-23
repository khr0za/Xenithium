// Xenithium · gate moe-cpu-iq-ds-host: the CPU cold path's IQ kernels on real DeepSeek-V4.1-Flash experts,
// read in place from the GGUF: layers 0 (IQ1_M, IQ1_M), 10 (IQ2_XXS, IQ2_XXS), 23 (IQ2_XXS, IQ2_XS), 39 (IQ2_XS, IQ2_XS).
// Inner 2,304: a card's h is 1,152 values in a buffer of dn_k() = 1,280 (card 0 at 0, card 1 at 128, the rest 0), and its
// down part is 5 whole super-blocks of each row (card 0 blocks 0..4, card 1 blocks 4..8).
// Host only. For 1 and 8 rows and both cards' parts: AVX-512 and scalar give the same bits (h and y); a card blob gives the
// same bits as the GGUF in place; y (both cards summed) is within NMSE 1e-4 of moe_iq_ref. The pool (2 cards) gives the
// direct calls' bits. Inputs: XEN_MOE_IN (raw fp32 [rows][5120]) if set, else heavy-tailed random rows. GGUF: the
// folder $XEN_DS_GGUF (xen_test_gguf::ds_files()). Skips (exit 0) when the GGUF is absent. First, with no GGUF: the
// 8-card AVX2 mailbox on mixed native formats (tp8_avx2), the 4-card split on synthetic experts (tp4_synthetic),
// and Q4_K_M's types on 4 cards against gguf_dequant_row's weights (tp4_q4k).
#include <sys/stat.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "test_moe_cpu_iq_gguf.hpp"
#include "xenithium/kernels/moe/moe_cpu.hpp"
#include "xenithium/kernels/moe/moe_iq.hpp"
#include "xenithium/model/gguf.hpp"

namespace k = xenithium::kernels;

namespace {

int g_checks = 0, g_failures = 0;
#define CHECK(cond, ...)                                 \
  do {                                                   \
    ++g_checks;                                          \
    if (!(cond)) {                                       \
      ++g_failures;                                      \
      std::printf("[FAIL] %s:%d: ", __FILE__, __LINE__); \
      std::printf(__VA_ARGS__);                          \
      std::printf("\n");                                 \
    }                                                    \
  } while (0)

constexpr int H = 5120, I = 2304, C = 2, Ic = I / C, E = 384;

uint16_t f2bf(float f) {
  uint32_t u;
  std::memcpy(&u, &f, 4);
  u += 0x7fffu + ((u >> 16) & 1u);
  return static_cast<uint16_t>(u >> 16);
}

k::IqType iq_of(uint32_t ggml) {
  switch (ggml) {
    case 16: return k::IqType::iq2_xxs;
    case 17: return k::IqType::iq2_xs;
    case 29: return k::IqType::iq1_m;
    default: return k::IqType::none;
  }
}

struct Expert {
  k::IqBlobLayout l;
  std::vector<uint8_t> gate, up, down;  // the whole expert, GGUF order
  k::IqExpertView gguf(int c) const {
    k::IqExpertView v;
    const size_t rb = static_cast<size_t>(l.gu_row_bytes()), bb = static_cast<size_t>(k::iq_block_bytes(l.dn));
    v.gate = gate.data() + static_cast<size_t>(c) * l.inter_c() * rb;
    v.up = up.data() + static_cast<size_t>(c) * l.inter_c() * rb;
    v.down = down.data() + l.dn_byte_offset(c);
    v.dn_stride = static_cast<uint32_t>(I / 256 * bb);
    return v;
  }
  std::vector<uint8_t> blob(int c) const {  // a card blob: [gate rows][up rows][down rows of dn_nb() blocks]
    std::vector<uint8_t> b(l.stride, 0);
    const k::IqExpertView v = gguf(c);
    const size_t gb = static_cast<size_t>(l.inter_c()) * l.gu_row_bytes();
    std::memcpy(b.data() + l.gate, v.gate, gb);
    std::memcpy(b.data() + l.up, v.up, gb);
    for (int n = 0; n < H; ++n) std::memcpy(b.data() + l.down + static_cast<size_t>(n) * l.dn_row_bytes(), v.down + static_cast<size_t>(n) * v.dn_stride, l.dn_row_bytes());
    return b;
  }
};

Expert load(const std::map<std::string, xen_test_gguf::Tensor> &ix, int layer, int e) {
  const auto &tg = ix.at("blk." + std::to_string(layer) + ".ffn_gate_exps.weight");
  const auto &tu = ix.at("blk." + std::to_string(layer) + ".ffn_up_exps.weight");
  const auto &td = ix.at("blk." + std::to_string(layer) + ".ffn_down_exps.weight");
  Expert x;
  x.l = k::iq_tp_layout(H, I, C, iq_of(tg.type), iq_of(td.type));
  const size_t gbytes = tg.bytes / E, dbytes = td.bytes / E;
  x.gate.resize(gbytes);
  x.up.resize(gbytes);
  x.down.resize(dbytes);
  xen_test_gguf::read_bytes(tg.file, tg.offset + static_cast<uint64_t>(e) * gbytes, x.gate.data(), gbytes);
  xen_test_gguf::read_bytes(tu.file, tu.offset + static_cast<uint64_t>(e) * gbytes, x.up.data(), gbytes);
  xen_test_gguf::read_bytes(td.file, td.offset + static_cast<uint64_t>(e) * dbytes, x.down.data(), dbytes);
  return x;
}

// One card's part with the kernels: h [32][dn_k] (this card's columns at h_off: 2 cards card x h_pad) and y [32][H] for
// the rows of `mask`
void run_card(k::MoeCpuIsa isa, const k::IqBlobLayout &l, const k::IqExpertView &v, int card, float clamp, const std::vector<uint16_t> &xb,
              uint32_t mask, std::vector<uint16_t> &h, std::vector<float> &y) {
  h.assign(static_cast<size_t>(32) * l.dn_k(), 0);
  y.assign(static_cast<size_t>(32) * H, 0.f);
  k::moe_cpu_iq_gate_up(isa, l, v, clamp, xb.data(), H, mask, 0, l.inter_c() / 16, h.data() + l.h_off(card));
  k::moe_cpu_iq_down(isa, l, v, h.data(), mask, 0, H / 16, y.data(), H);
}

std::vector<float> inputs(int rows) {
  std::vector<float> x(static_cast<size_t>(rows) * H);
  if (const char *p = std::getenv("XEN_MOE_IN")) {
    FILE *f = std::fopen(p, "rb");
    if (!f || std::fread(x.data(), sizeof(float), x.size(), f) != x.size()) {
      std::printf("[FAIL] XEN_MOE_IN %s: cannot read %d rows\n", p, rows);
      std::exit(1);
    }
    std::fclose(f);
    return x;
  }
  std::mt19937 rng(7);
  std::normal_distribution<float> nd(0.f, 1.f);
  for (int r = 0; r < rows; ++r)
    for (int i = 0; i < H; ++i) x[static_cast<size_t>(r) * H + i] = nd(rng) * (i % 509 == 3 ? 25.f : 1.f) * 0.08f;
  return x;
}

struct FakeStore {  // slot m = experts[m], this card's part in place in the GGUF
  explicit FakeStore(const std::vector<Expert> *v) : x(v) {}
  const std::vector<Expert> *x;
  // MoeCpuShape::pin: the bytes of an expert in an odd slot are "read" 2 ms after its pin; held = pins less unpins
  std::atomic<int> ready[8] = {}, held{0};
  std::vector<std::thread> late;
};
k::IqPin fake_pin(void *ctx, uint64_t hd, int card) {
  FakeStore &f = *static_cast<FakeStore *>(ctx);
  const int m = static_cast<int>((hd >> 32) & 0x7fffffffu);
  k::IqPin p;
  p.view = (*f.x)[static_cast<size_t>(m)].gguf(card), p.slot = m;
  ++f.held;
  if (m % 2 == 1) {
    f.ready[m] = 0, p.ready = &f.ready[m];
    f.late.emplace_back([&f, m] {
      std::this_thread::sleep_for(std::chrono::milliseconds(2));
      f.ready[m] = 1;
    });
  }
  return p;
}
void fake_unpin(void *ctx, int) { --static_cast<FakeStore *>(ctx)->held; }
k::IqExpertView fake_resolve(void *ctx, uint64_t hd, int card) {
  const FakeStore &f = *static_cast<const FakeStore *>(ctx);
  return (*f.x)[(hd >> 32) & 0x7fffffffu].gguf(card);
}
uint64_t handle(int m, int e) { return 0x8000000000000000ull | (uint64_t(m) << 32) | uint32_t(e); }

// A whole expert of random codes (no GGUF). MXFP4 uses E8M0 bytes 119..122. Each fp16 scale is 0.01 (0x211f).
// iq2_xxs / iq2_xs / q4_k keep it in bytes 0-1, iq1_m in the top nibbles of the 4 uint16 at byte 48, q6_k in bytes 208-209.
// q4_k's dmin (bytes 2-3) is 0.005 (0x1d1f), negative in every second block.
Expert synthetic(int cards, k::IqType gu, k::IqType dn, uint32_t seed) {
  Expert x;
  x.l = k::iq_tp_layout(H, I, cards, gu, dn);
  std::mt19937 rng(seed);
  auto fill = [&](std::vector<uint8_t> &b, k::IqType t, size_t blocks) {
    const size_t bb = static_cast<size_t>(k::iq_block_bytes(t));
    b.resize(blocks * bb);
    for (uint8_t &v : b) v = static_cast<uint8_t>(rng());
    for (size_t i = 0; i < blocks; ++i) {
      uint8_t *p = b.data() + i * bb;
      if (t == k::IqType::mxfp4) {
        for (int q = 0; q < 8; ++q) p[17 * q] = static_cast<uint8_t>(119 + (i + q) % 4);
      } else if (t == k::IqType::q3_k) {
        p[108] = 0x1f, p[109] = 0x21;
      } else if (t == k::IqType::iq1_m) {
        const uint8_t nib[4] = {0xf, 0x1, 0x1, 0x2};
        for (int n = 0; n < 4; ++n) p[48 + 2 * n + 1] = static_cast<uint8_t>((p[48 + 2 * n + 1] & 0x0f) | (nib[n] << 4));
      } else if (t == k::IqType::q6_k) {
        p[208] = 0x1f, p[209] = 0x21;
      } else {
        p[0] = 0x1f, p[1] = 0x21;
        if (t == k::IqType::q4_k) p[2] = 0x1f, p[3] = static_cast<uint8_t>(0x1d | ((i & 1) << 7));
      }
    }
  };
  fill(x.gate, gu, static_cast<size_t>(I) * (H / 256));
  fill(x.up, gu, static_cast<size_t>(I) * (H / 256));
  fill(x.down, dn, static_cast<size_t>(H) * (I / 256));
  return x;
}

// The last TP8 card starts 224 values into an IQ3/Q3_K down window. MXFP4 instead
// reads exactly nine native blocks at byte 1071 of every 1224-byte GGUF row.
void tp8_avx2() {
  const auto isa = k::moe_cpu_detect("avx2");
  if (isa != k::MoeCpuIsa::avx2) {
    std::puts("[SKIP] TP8 mailbox requires AVX2 and FMA");
    return;
  }
  constexpr int card = 7, n = 4;
  constexpr float clamp = 10.f;
  const k::IqType types[n] = {k::IqType::mxfp4, k::IqType::q3_k, k::IqType::iq3_xxs, k::IqType::iq3_s};
  const auto xin = inputs(4);
  std::vector<uint16_t> xb(32 * H, 0);
  for (size_t i = 0; i < xin.size(); ++i) xb[i] = f2bf(xin[i]);
  std::vector<Expert> xs;
  k::IqBlobLayout lays[n];
  uint64_t hd[n];
  std::vector<float> want[n];
  for (int e = 0; e < n; ++e) {
    xs.push_back(synthetic(8, types[e], types[e], 300 + e));
    const Expert &x = xs.back();
    lays[e] = x.l;
    hd[e] = handle(e, e);
    const auto v = x.gguf(card);
    CHECK(e == 0 ? x.l.dn_nb() == 9 && v.down == x.down.data() + 1071 && v.dn_stride == 1224
                 : x.l.h_off(card) == 224 && x.l.dn_nb() == 2, "TP8 expert %d has the wrong down window", e);
    std::vector<uint16_t> hs, hv;
    std::vector<float> yv;
    run_card(k::MoeCpuIsa::none, x.l, v, card, clamp, xb, 0xfu, hs, want[e]);
    const auto blob = x.blob(card);
    run_card(isa, x.l, k::iq_view(x.l, blob.data()), card, clamp, xb, 0xfu, hv, yv);
    CHECK(hv == hs && std::memcmp(yv.data(), want[e].data(), yv.size() * sizeof(float)) == 0,
          "TP8 expert %d AVX2 card blob differs from scalar GGUF", e);
  }
  FakeStore fs{&xs};
  k::MoeCpuShape s;
  s.hidden = H, s.span.len = I / 8, s.card = card, s.cards = 8;
  s.iq = lays, s.resolve = fake_resolve, s.resolve_ctx = &fs, s.act_clamp = clamp;
  k::MoeCpuOptions o;
  o.isa = isa, o.threads = 8;
  o.spin_us = 0;  // exercise the helper sleep/wake path between requests
  alignas(64) k::MoeCpuMail mail{};
  std::vector<float> y(n * 32 * H), expected(y.size());
  k::MoeCpuPool pool(s, o, &mail, xb.data(), y.data());
  auto check = [&](int first, int count, int rows, const uint32_t *masks) {
    // Any write to a masked row or an inactive expert must fail the comparison.
    std::fill(y.begin(), y.end(), -777.f);
    expected = y;
    for (int e = 0; e < count; ++e)
      for (int r = 0; r < rows; ++r)
        if (masks[e] & (1u << r))
          std::memcpy(expected.data() + (e * 32 + r) * H, want[first + e].data() + r * H, H * sizeof(float));
    pool.run_once(count, rows, masks, hd + first);
    CHECK(std::memcmp(y.data(), expected.data(), y.size() * sizeof(float)) == 0,
          "TP8 AVX2 mailbox differs from scalar at first %d, experts %d, rows %d", first, count, rows);
  };
  const uint32_t masks[n] = {1u, 0xau, 0xdu, 0xfu};
  for (int e = 0; e < n; ++e) check(e, 1, 1, masks);
  check(0, n, 4, masks);
  check(1, 3, 4, masks + 1);
  CHECK(pool.experts() == 11 && pool.row_picks() == 23, "TP8 mailbox expert or row count differs");
}

// 4 cards (TP4) on synthetic experts of DeepSeek's type pairs: a card has 576 inner columns, inside 3 whole super-blocks
// of each down row, its h at h_off = 0, 64, 128, 192 of 768. The 4 cards' y sum to the 2 cards' sum (the same h bits and
// 32-value groups: only the order of the float sums differs). On each card: AVX-512 = scalar, a card blob = the bytes in
// place, and the pool = the direct calls.
void tp4_synthetic(k::MoeCpuIsa simd) {
  const float clamp = 10.f;
  const k::IqType types[4][2] = {{k::IqType::iq1_m, k::IqType::iq1_m}, {k::IqType::iq2_xxs, k::IqType::iq2_xxs}, {k::IqType::iq2_xxs, k::IqType::iq2_xs},
                                 {k::IqType::iq2_xs, k::IqType::iq2_xs}};
  const std::vector<float> xin = inputs(8);
  std::vector<uint16_t> xb(static_cast<size_t>(32) * H, 0);
  for (size_t i = 0; i < xin.size(); ++i) xb[i] = f2bf(xin[i]);
  const uint32_t mask = 0xffu;
  std::vector<Expert> xs;
  for (int t = 0; t < 4; ++t) {
    xs.push_back(synthetic(4, types[t][0], types[t][1], 100 + t));
    const Expert &x4 = xs.back();
    Expert x2 = x4;
    x2.l = k::iq_tp_layout(H, I, 2, types[t][0], types[t][1]);
    const k::IqBlobLayout &l = x4.l;
    CHECK(k::iq_tp_split_ok(I, 4) && l.inter_c() == 576 && l.dn_nb() == 3 && l.dn_k() == 768 && l.h_off(1) == 64 && l.h_off(2) == 128 && l.h_off(3) == 192 &&
              l.dn_first(1) == 2 && l.dn_first(3) == 6,
          "tp4 types %d: layout dn_nb %d dn_k %d h_off %d %d %d", t, l.dn_nb(), l.dn_k(), l.h_off(1), l.h_off(2), l.h_off(3));
    std::vector<float> y2(static_cast<size_t>(32) * H, 0.f), y4(y2.size(), 0.f);
    for (int c = 0; c < 2; ++c) {
      std::vector<uint16_t> h;
      std::vector<float> y;
      run_card(simd, x2.l, x2.gguf(c), c, clamp, xb, mask, h, y);
      for (size_t i = 0; i < y.size(); ++i) y2[i] += y[i];
    }
    for (int c = 0; c < 4; ++c) {
      std::vector<uint16_t> hs, hv, hb;
      std::vector<float> ys, yv, yb;
      run_card(k::MoeCpuIsa::none, l, x4.gguf(c), c, clamp, xb, mask, hs, ys);
      run_card(simd, l, x4.gguf(c), c, clamp, xb, mask, hv, yv);
      CHECK(hv == hs && yv == ys, "tp4 types %d card %d: AVX-512 differs from scalar", t, c);
      const std::vector<uint8_t> blob = x4.blob(c);
      run_card(simd, l, k::iq_view(l, blob.data()), c, clamp, xb, mask, hb, yb);
      CHECK(hb == hs && yb == ys, "tp4 types %d card %d: card blob differs from the bytes in place", t, c);
      for (size_t i = 0; i < ys.size(); ++i) y4[i] += ys[i];
    }
    double num = 0, den = 0;
    for (size_t i = 0; i < y2.size(); ++i) {
      num += (static_cast<double>(y4[i]) - y2[i]) * (static_cast<double>(y4[i]) - y2[i]);
      den += static_cast<double>(y2[i]) * y2[i];
    }
    const double nmse = den > 0 ? num / den : 1.0;
    std::printf("tp4 synthetic types %d: 4 cards against 2 cards NMSE %.3e  |y| rms %.3e\n", t, nmse, std::sqrt(den / y2.size()));
    CHECK(den > 0 && nmse <= 1e-9, "tp4 types %d: the 4 cards' sum differs from the 2 cards' sum, NMSE %.3e", t, nmse);
  }
  // the pool of cards 1 and 3 of 4 (h at 64 and 192 of the 768)
  std::vector<k::IqBlobLayout> lays;
  for (const Expert &x : xs) lays.push_back(x.l);
  FakeStore fs{&xs};
  k::MoeCpuMail *mail = static_cast<k::MoeCpuMail *>(std::aligned_alloc(4096, (sizeof(k::MoeCpuMail) + 4095) & ~size_t(4095)));
  std::memset(mail, 0, sizeof(k::MoeCpuMail));
  std::vector<float> ypool(static_cast<size_t>(k::kMoeCpuMax) * 32 * H, 0.f);
  const uint32_t masks[4] = {0x1u, 0xffu, 0x24u, 0x8u};
  // pin 0: resolve. 1: MoeCpuShape::pin, experts 1 and 3 arrive 2 ms after the request starts (the pool computes experts
  // 0 and 2 first). 2: the same with XEN_MOE_CPU_STEAL=1. 3: the same with XEN_MOE_CPU_FAST=1. Each: the direct calls' bits,
  // and every pin given back.
  for (int pin = 0; pin < 4; ++pin)
  for (int card : {1, 3}) {
    k::MoeCpuShape s;
    s.hidden = H, s.span.len = I / 4, s.card = card, s.cards = 4;
    s.iq = lays.data(), s.resolve = fake_resolve, s.resolve_ctx = &fs, s.act_clamp = clamp;
    if (pin > 0) s.pin = fake_pin, s.unpin = fake_unpin;
    if (pin == 2) setenv("XEN_MOE_CPU_STEAL", "1", 1);
    if (pin == 3) setenv("XEN_MOE_CPU_FAST", "1", 1);
    k::MoeCpuOptions o;
    o.isa = simd, o.threads = 3;
    k::MoeCpuPool pool(s, o, mail, xb.data(), ypool.data());
    unsetenv("XEN_MOE_CPU_STEAL"), unsetenv("XEN_MOE_CPU_FAST");
    uint64_t hd[4];
    int bad = 0;
    for (int e = 0; e < 4; ++e) hd[e] = handle(e, e);
    for (int run = 0; run < (pin > 0 ? 5 : 1); ++run) {
      std::fill(ypool.begin(), ypool.end(), 0.f);
      pool.run_once(4, 8, masks, hd);
      for (auto &t : fs.late) t.join();
      fs.late.clear();
      for (int e = 0; e < 4; ++e) {
        std::vector<uint16_t> h;
        std::vector<float> want;
        run_card(simd, xs[e].l, xs[e].gguf(card), card, clamp, xb, masks[e], h, want);
        if (std::memcmp(ypool.data() + static_cast<size_t>(e) * 32 * H, want.data(), want.size() * sizeof(float)) != 0) ++bad;
      }
    }
    CHECK(bad == 0 && fs.held == 0, "tp4 pool card %d pin %d: %d of the experts' y differ from the direct calls; %d pins not given back", card, pin, bad,
          fs.held.load());
  }
  std::free(mail);
}

// Q4_K_M's types on 4 cards (TP4): q4_k gate / up with q4_k or q6_k down, synthetic experts, 5 rows (a pass of 4 rows and
// a pass of 1). The kernels' q4_k dequantiser gives gguf_dequant_row's bits. On each card: AVX-512 = scalar, a card blob =
// the bytes in place. The 4 cards' y sum (576 inner columns each, in 3-block card rows of 768) is within NMSE 1e-6 of a
// double reference on gguf_dequant_row's weights of the whole expert. The pool = the direct calls.
void tp4_q4k(k::MoeCpuIsa simd) {
  namespace xm = xenithium::model;
  const float clamp = 10.f;
  const k::IqType dns[2] = {k::IqType::q4_k, k::IqType::q6_k};
  const xm::GgmlType dts[2] = {xm::GgmlType::q4_k, xm::GgmlType::q6_k};
  auto bf2f = [](uint16_t b) {
    const uint32_t u = static_cast<uint32_t>(b) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
  };
  const std::vector<float> xin = inputs(8);
  std::vector<uint16_t> xb(static_cast<size_t>(32) * H, 0);
  for (size_t i = 0; i < xin.size(); ++i) xb[i] = f2bf(xin[i]);
  const uint32_t mask = 0xa7u;
  const int rr[5] = {0, 1, 2, 5, 7};
  std::vector<Expert> xs;
  for (int t = 0; t < 2; ++t) {
    xs.push_back(synthetic(4, k::IqType::q4_k, dns[t], 200 + t));
    const Expert &x = xs.back();
    const k::IqBlobLayout &l = x.l;
    const size_t grb = static_cast<size_t>(H / 256) * 144, drb = static_cast<size_t>(I / 256) * (t ? 210 : 144);
    CHECK(l.inter_c() == 576 && l.dn_nb() == 3 && l.dn_k() == 768 && static_cast<size_t>(l.gu_row_bytes()) == grb && l.dn_row_bytes() == 3 * (t ? 210 : 144),
          "q4k types %d: layout dn_nb %d dn_k %d row bytes %d %d", t, l.dn_nb(), l.dn_k(), l.gu_row_bytes(), l.dn_row_bytes());
    std::vector<float> wg(H), wu(H), wd(I);
    int bad = 0;
    for (int i = 0; i < 8; ++i) {
      k::iq_dequant_row(k::IqType::q4_k, x.gate.data() + i * grb, wg.data(), H);
      xm::gguf_dequant_row(xm::GgmlType::q4_k, x.gate.data() + i * grb, wu.data(), H);
      if (std::memcmp(wg.data(), wu.data(), H * sizeof(float)) != 0) ++bad;
    }
    CHECK(bad == 0, "q4k types %d: iq_dequant_row differs from gguf_dequant_row on %d of 8 rows", t, bad);
    std::vector<float> y4(static_cast<size_t>(32) * H, 0.f);
    for (int c = 0; c < 4; ++c) {
      std::vector<uint16_t> hs, hv, hb;
      std::vector<float> ys, yv, yb;
      run_card(k::MoeCpuIsa::none, l, x.gguf(c), c, clamp, xb, mask, hs, ys);
      run_card(simd, l, x.gguf(c), c, clamp, xb, mask, hv, yv);
      CHECK(hv == hs && yv == ys, "q4k types %d card %d: AVX-512 differs from scalar", t, c);
      const std::vector<uint8_t> blob = x.blob(c);
      run_card(simd, l, k::iq_view(l, blob.data()), c, clamp, xb, mask, hb, yb);
      CHECK(hb == hs && yb == ys, "q4k types %d card %d: card blob differs from the bytes in place", t, c);
      for (size_t i = 0; i < ys.size(); ++i) y4[i] += ys[i];
    }
    std::vector<float> hf(static_cast<size_t>(5) * I);
    for (int i = 0; i < I; ++i) {
      xm::gguf_dequant_row(xm::GgmlType::q4_k, x.gate.data() + i * grb, wg.data(), H);
      xm::gguf_dequant_row(xm::GgmlType::q4_k, x.up.data() + i * grb, wu.data(), H);
      for (int r = 0; r < 5; ++r) {
        const uint16_t *xr = xb.data() + static_cast<size_t>(rr[r]) * H;
        double g = 0, u = 0;
        for (int n = 0; n < H; ++n) {
          const double xv = bf2f(xr[n]);
          g += wg[n] * xv, u += wu[n] * xv;
        }
        const float gb = std::min(bf2f(f2bf(static_cast<float>(g))), clamp), ub = std::min(std::max(bf2f(f2bf(static_cast<float>(u))), -clamp), clamp);
        hf[static_cast<size_t>(r) * I + i] = bf2f(f2bf(gb / (1.f + std::exp(-gb)) * ub));
      }
    }
    double num = 0, den = 0;
    for (int n = 0; n < H; ++n) {
      xm::gguf_dequant_row(dts[t], x.down.data() + n * drb, wd.data(), I);
      for (int r = 0; r < 5; ++r) {
        double y = 0;
        for (int i = 0; i < I; ++i) y += static_cast<double>(wd[i]) * hf[static_cast<size_t>(r) * I + i];
        const double d = y4[static_cast<size_t>(rr[r]) * H + n] - y;
        num += d * d, den += y * y;
      }
    }
    const double nmse = den > 0 ? num / den : 1.0;
    std::printf("tp4 q4k types %d (q4_k / %s): 4 cards against gguf_dequant_row's weights NMSE %.3e  |y| rms %.3e\n", t, t ? "q6_k" : "q4_k", nmse,
                std::sqrt(den / (5.0 * H)));
    CHECK(den > 0 && nmse <= 1e-6, "q4k types %d: the 4 cards' sum differs from the reference, NMSE %.3e", t, nmse);
  }
  std::vector<k::IqBlobLayout> lays;
  for (const Expert &x : xs) lays.push_back(x.l);
  FakeStore fs{&xs};
  k::MoeCpuMail *mail = static_cast<k::MoeCpuMail *>(std::aligned_alloc(4096, (sizeof(k::MoeCpuMail) + 4095) & ~size_t(4095)));
  std::memset(mail, 0, sizeof(k::MoeCpuMail));
  std::vector<float> ypool(static_cast<size_t>(k::kMoeCpuMax) * 32 * H, 0.f);
  const uint32_t masks[2] = {0x1u, 0xa7u};
  k::MoeCpuShape s;
  s.hidden = H, s.span.len = I / 4, s.card = 2, s.cards = 4;
  s.iq = lays.data(), s.resolve = fake_resolve, s.resolve_ctx = &fs, s.act_clamp = clamp;
  k::MoeCpuOptions o;
  o.isa = simd, o.threads = 3;
  {
    k::MoeCpuPool pool(s, o, mail, xb.data(), ypool.data());
    const uint64_t hd[2] = {handle(0, 0), handle(1, 1)};
    pool.run_once(2, 8, masks, hd);
    int bad = 0;
    for (int e = 0; e < 2; ++e) {
      std::vector<uint16_t> h;
      std::vector<float> want;
      run_card(simd, xs[e].l, xs[e].gguf(2), 2, clamp, xb, masks[e], h, want);
      if (std::memcmp(ypool.data() + static_cast<size_t>(e) * 32 * H, want.data(), want.size() * sizeof(float)) != 0) ++bad;
    }
    CHECK(bad == 0, "q4k pool card 2: %d of the experts' y differ from the direct calls", bad);
  }
  std::free(mail);
}

}  // namespace

int main() {
  tp8_avx2();
  tp4_synthetic(k::moe_cpu_detect("avx512"));
  tp4_q4k(k::moe_cpu_detect("avx512"));
  struct stat st;
  const auto files = xen_test_gguf::ds_files();
  if (stat(files[0].c_str(), &st) != 0) {
    std::printf("[SKIP] no GGUF at %s (set XEN_DS_GGUF to the DeepSeek-V4.1-Flash GGUF folder; synthetic part: %d checks, %d failures)\n",
                files[0].c_str(), g_checks, g_failures);
    return g_failures ? 1 : 0;
  }
  const k::MoeCpuIsa simd = k::moe_cpu_detect("avx512");
  std::printf("isa: %s\n", k::moe_cpu_isa_name(simd));
  const auto ix = xen_test_gguf::read_files(files);
  const float clamp = 10.f;
  const int layers[4] = {0, 10, 23, 39};
  const int experts[2] = {3, 377};
  std::vector<Expert> xs;
  std::vector<int> xs_layer, xs_e;
  for (int L : layers)
    for (int e : experts) xs.push_back(load(ix, L, e)), xs_layer.push_back(L), xs_e.push_back(e);
  for (size_t xi = 0; xi < xs.size(); ++xi) {
    const Expert &x = xs[xi];
    const int L = xs_layer[xi];
    CHECK(x.l.dn_nb() == 5 && x.l.h_pad == 128 && x.l.dn_k() == 1280, "layer %d: layout dn_nb %d h_pad %d", L, x.l.dn_nb(), x.l.h_pad);
    for (int rows : {1, 8}) {
      const std::vector<float> xin = inputs(rows);
      std::vector<uint16_t> xb(static_cast<size_t>(32) * H, 0);
      for (size_t i = 0; i < xin.size(); ++i) xb[i] = f2bf(xin[i]);
      const uint32_t mask = (1u << rows) - 1u;
      std::vector<float> yref(static_cast<size_t>(rows) * H);
      bool have_ref = true;
      try {
        k::moe_iq_ref(x.l, x.gguf(0), x.gguf(1), clamp, rows, xin.data(), yref.data());
      } catch (const std::exception &ex) {
        have_ref = false;
        CHECK(false, "layer %d: moe_iq_ref: %s", L, ex.what());
      }
      std::vector<float> ysum(static_cast<size_t>(rows) * H, 0.f);
      for (int c = 0; c < C; ++c) {
        std::vector<uint16_t> hs, hv, hb;
        std::vector<float> ys, yv, yb;
        run_card(k::MoeCpuIsa::none, x.l, x.gguf(c), c, clamp, xb, mask, hs, ys);
        if (simd != k::MoeCpuIsa::none) {
          run_card(simd, x.l, x.gguf(c), c, clamp, xb, mask, hv, yv);
          CHECK(hv == hs && yv == ys, "layer %d expert %d rows %d card %d: AVX-512 differs from scalar", L, xs_e[xi], rows, c);
        }
        const std::vector<uint8_t> blob = x.blob(c);
        run_card(simd, x.l, k::iq_view(x.l, blob.data()), c, clamp, xb, mask, hb, yb);
        CHECK(hb == hs && yb == ys, "layer %d expert %d rows %d card %d: card blob differs from GGUF in place", L, xs_e[xi], rows, c);
        for (size_t i = 0; i < ysum.size(); ++i) ysum[i] += ys[i];
      }
      if (!have_ref) continue;
      double num = 0, den = 0;
      for (size_t i = 0; i < ysum.size(); ++i) {
        num += (static_cast<double>(ysum[i]) - yref[i]) * (static_cast<double>(ysum[i]) - yref[i]);
        den += static_cast<double>(yref[i]) * yref[i];
      }
      const double nmse = den > 0 ? num / den : 1.0;
      std::printf("layer %2d expert %3d (gu %s, dn %s) rows %d: NMSE %.3e  |y| rms %.3e\n", L, xs_e[xi], x.l.gu == k::IqType::iq1_m ? "iq1_m" : x.l.gu == k::IqType::iq2_xs ? "iq2_xs" : "iq2_xxs",
                  x.l.dn == k::IqType::iq1_m ? "iq1_m" : x.l.dn == k::IqType::iq2_xs ? "iq2_xs" : "iq2_xxs", rows, nmse, std::sqrt(den / ysum.size()));
      CHECK(nmse <= 1e-4, "layer %d expert %d rows %d: NMSE %.3e > 1e-4", L, xs_e[xi], rows, nmse);
    }
  }

  // The pool, both cards (card 1 writes its h at 128 of the 1,280): y = the direct calls' y, every run.
  {
    const std::vector<float> xin = inputs(8);
    std::vector<uint16_t> xb(static_cast<size_t>(32) * H, 0);
    for (size_t i = 0; i < xin.size(); ++i) xb[i] = f2bf(xin[i]);
    std::vector<k::IqBlobLayout> lays;
    for (const Expert &x : xs) lays.push_back(x.l);
    FakeStore fs{&xs};
    k::MoeCpuMail *mail = static_cast<k::MoeCpuMail *>(std::aligned_alloc(4096, (sizeof(k::MoeCpuMail) + 4095) & ~size_t(4095)));
    std::memset(mail, 0, sizeof(k::MoeCpuMail));
    std::vector<float> ypool(static_cast<size_t>(k::kMoeCpuMax) * 32 * H, 0.f);
    const uint32_t masks[4] = {0x1u, 0xffu, 0x24u, 0x8u};
    const int slot[4] = {0, 3, 5, 7};
    // mode 0: the default schedule; 1: XEN_MOE_CPU_STEAL=1; 2: the same with XEN_MOE_CPU_STEAL_US=0 (every helper
    // recomputes every unfinished job at once: many lost claims) and 200 requests. Each mode: the direct calls' bits
    // (slots of layers 0 / 10 / 23 / 39: IQ1_M, IQ2_XXS, IQ2_XS paths; card 1's h at 128 of the 1,280).
    for (int mode = 0; mode < 3; ++mode)
    for (int card = 0; card < C; ++card) {
      if (mode > 0) setenv("XEN_MOE_CPU_STEAL", "1", 1);
      if (mode == 2) setenv("XEN_MOE_CPU_STEAL_US", "0", 1);
      k::MoeCpuShape s;
      s.hidden = H, s.span.len = Ic, s.card = card, s.cards = C;
      s.iq = lays.data(), s.resolve = fake_resolve, s.resolve_ctx = &fs, s.act_clamp = clamp;
      k::MoeCpuOptions o;
      o.isa = simd, o.threads = 3;
      k::MoeCpuPool pool(s, o, mail, xb.data(), ypool.data());
      unsetenv("XEN_MOE_CPU_STEAL"), unsetenv("XEN_MOE_CPU_STEAL_US");
      CHECK(pool.steal() == (mode > 0), "pool card %d mode %d: steal %d", card, mode, static_cast<int>(pool.steal()));
      std::vector<std::vector<float>> want(4);
      for (int e = 0; e < 4; ++e) {
        std::vector<uint16_t> h;
        run_card(simd, xs[slot[e]].l, xs[slot[e]].gguf(card), card, clamp, xb, masks[e], h, want[e]);
      }
      int bad = 0;
      for (int run = 0; run < (mode == 2 ? 200 : 20); ++run) {
        std::fill(ypool.begin(), ypool.end(), 0.f);
        const int n = 1 + run % 4;
        uint64_t hd[4];
        for (int e = 0; e < n; ++e) hd[e] = handle(slot[e], xs_e[slot[e]]);
        pool.run_once(n, 8, masks, hd);
        for (int e = 0; e < n; ++e)
          if (std::memcmp(ypool.data() + static_cast<size_t>(e) * 32 * H, want[e].data(), want[e].size() * sizeof(float)) != 0) ++bad;
      }
      CHECK(bad == 0, "pool card %d mode %d: %d of the experts' y differ from the direct calls", card, mode, bad);
      std::printf("pool card %d mode %d (%s): %llu requests, %llu experts, max %.0f us, stolen %llu\n", card, mode,
                  mode == 0 ? "default" : mode == 1 ? "steal" : "steal, 0 us", static_cast<unsigned long long>(pool.served()),
                  static_cast<unsigned long long>(pool.experts()), pool.max_us(), static_cast<unsigned long long>(pool.stolen()));
    }
    // A stalled pool (5 ms for each request): slow() counts each one, take_step_max_us gives the longest and resets
    {
      k::MoeCpuShape s;
      s.hidden = H, s.span.len = Ic, s.card = 1, s.cards = C;
      s.iq = lays.data(), s.resolve = fake_resolve, s.resolve_ctx = &fs, s.act_clamp = clamp;
      k::MoeCpuOptions o;
      o.isa = simd, o.threads = 3, o.stall_us = 5000;
      k::MoeCpuPool pool(s, o, mail, xb.data(), ypool.data());
      const uint64_t hd = handle(0, xs_e[0]);
      for (int i = 0; i < 3; ++i) pool.run_once(1, 8, masks, &hd);
      for (int i = 0; i < 100 && pool.slow() < 3; ++i) std::this_thread::sleep_for(std::chrono::milliseconds(1));  // counted after done
      const double m1 = pool.take_step_max_us(), m2 = pool.take_step_max_us();
      CHECK(pool.served() == 3 && pool.slow() == 3 && m1 >= 5000 && m2 == 0, "stalled pool: served %llu, slow %llu, step max %.0f then %.0f us",
            static_cast<unsigned long long>(pool.served()), static_cast<unsigned long long>(pool.slow()), m1, m2);
    }
    std::free(mail);
  }
  std::printf("%s: %d checks, %d failures\n", g_failures ? "FAIL" : "PASS", g_checks, g_failures);
  return g_failures ? 1 : 0;
}
