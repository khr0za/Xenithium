// Changed by khr0za.
// Gate G3 for the FP8 routed experts (MoeShape::fp8, kernels/moe/moe_fp8.hpp): E4M3 codes with 128 x 128 block scales,
// widened in the DPAS tile.
//
// Kernel gates, bit-exact against the host reference with the kernels' rounding points (fp8_gate_up_ref /
// fp8_down_ref in fp8_experts.hpp), on inputs whose every sum the kernels form is exact in fp32 in any order (the
// reference reports it, and the gate requires it), at Qwen4-35B-A3B's dims (hidden 2048, inter 512, top-8):
//   gate_up  integer activations 0..3 (one row all zero), gate codes 0 or 1..15, up codes 0 or +-1..15,
//            power-of-two block scales: every bf16 g is 0 or at least 17, where fp32 sigmoid is 0.5 or 1 on the host and
//            the device alike, so h = bf16(bf16 g * sigmoid * bf16 u) is determined bit for bit;
//   down     h written by the test (teacher forcing): integers -4..4 against codes 0 or +-1..15 with power-of-two
//            scales, and one-hot h rows against every finite code with checkpoint-like scales (each output a single
//            product; every code read at least once);
// on the decode pair (moe_fp8_gate_up at ksplit 1 / 2 / 4 / 8 over 1-64 rows, routes from chosen logits;
// moe_fp8_down with y in fp32 and in bf16) and the moe_rows pair (segments from a moe_rows call), on one card and on
// each TP2 half; slot rows a route does not carry stay untouched. A 1-row step runs gate_up's 1 KiB form. Steps of 33,
// 63 and 64 rows run the 64-row shape (two mask words, ranked entries) on ragged slots: one of every row (whole 8-row
// blocks and a tail), one across the mask words' boundary, one with rows 32 and up only, one with the last row only.
// Prompt blocks: moe_rows with the block list against the segment kernels, within one bf16 step.
// Block checks (bounded): moe_decode and moe_rows end to end on real-valued data (synthetic experts, and the FP8
// checkpoint's own layers when present: $XEN_FP8_CKPT, default ~/models/qwen4-35b-a3b-fp8, only the routed experts
// read): top-8 ids == the host reference's, run-to-run bit-identical, a8 refused, and out within the int4 MoE gate's
// bound (test_moe) of the double reference: every element within 2 bf16 ulps of max(|ref|, row rms), at most 1 % of
// bf16 outputs differing at all; decode against the reference fed the device's h (teacher forcing at h).
//
// The signed int8 routed experts (MoeShape::i8, kernels/moe/moe_i8.hpp) run the same gates on their own banks: the
// kernel gates against i8_gate_up_ref / i8_down_ref (integer activations, power-of-two row scales), the block checks,
// and W8A8 (moe_rows' a8) against i8_gate_up_a8_ref / i8_down_a8_ref on the device's own h.
// The group-32 int8 routed experts (MoeShape::i8g32, i8g32_experts.hpp: a bf16 scale per 32 k), the FP8 kernels' other
// weight form, run FP8's gates on their own banks against i8g32_gate_up_ref / i8g32_down_ref; on real-valued data the
// block kernels must give the segment kernels' bits exactly.
//
// The NVFP4 routed experts (MoeShape::nvfp4, nvfp4_experts.hpp: E2M1 codes, an E4M3 scale per 16 k, a multiplier per matrix),
// the third weight form, run the same gates against nvfp4_gate_up_ref / nvfp4_down_ref; the block kernels must give the
// segment kernels' bits exactly.
//
// Row-count gate (every format, real-valued data): a token's routed h and its y part keep their bits whatever shares
// its step (decode steps of every row count 1-64) or its call (moe_rows calls of 1-37 rows), and with the shared slot
// in the routed launches or in its own (MoeShape::w8_fused); with int8 experts also at every k split, and between
// decode and moe_rows.
// The fused launches against the launches they replace: decode with the shared slot's work-groups in gate_up / down
// (the routed h and y bit-equal, out within the block bound in both forms, the shared slot's differing values
// printed), and the W8A8 gate_up that quantises its h (hq, hs, y and out bit-equal to the quantiser launch's).
#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <map>
#include <memory>
#include <numeric>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

#include "xenithium/kernels/moe/fp8_experts.hpp"
#include "xenithium/kernels/moe/i8_experts.hpp"
#include "xenithium/kernels/moe/i8g32_experts.hpp"
#include "xenithium/kernels/moe/moe.hpp"
#include "xenithium/kernels/moe/moe_fp8.hpp"
#include "xenithium/kernels/moe/moe_i8.hpp"
#include "xenithium/kernels/moe/moe_rows.hpp"
#include "xenithium/kernels/moe/nvfp4_experts.hpp"
#include "xenithium/kernels/pack.hpp"
#include "xenithium/model/checkpoint.hpp"
#include "xenithium/rt/fabric.hpp"

namespace {
namespace k = xenithium::kernels;
using bf16 = sycl::ext::oneapi::bfloat16;

int g_failures = 0;
void expect(bool ok, const std::string &what) {
  std::printf("[%s] %s\n", ok ? "PASS" : "FAIL", what.c_str());
  std::fflush(stdout);
  if (!ok) ++g_failures;
}

// ---- the block checks' bound: the int4 MoE gate's (test_moe) ---------------------------------------------------
constexpr double kBlockBound = 1.0 / 128;  // 2 bf16 ulps of max(|ref|, row rms)
constexpr double kBlockDifferMax = 0.01;   // bf16 outputs differing from the reference at all
struct Bound {
  bool count_differ = true;  // false: fp32 outputs against a double reference (they never compare equal)
  size_t n = 0, differ = 0;
  double worst = 0;
  // rows of `row` values; rms per row of the reference
  void add_rows(const float *dev, const double *ref, size_t count, size_t row) {
    for (size_t r0 = 0; r0 < count; r0 += row) {
      double ss = 0;
      for (size_t i = r0; i < r0 + row; ++i) ss += ref[i] * ref[i];
      const double rms = std::sqrt(ss / static_cast<double>(row));
      for (size_t i = r0; i < r0 + row; ++i) {
        ++n;
        differ += static_cast<double>(dev[i]) != ref[i];
        worst = std::max(worst, std::fabs(dev[i] - ref[i]) / std::max({std::fabs(ref[i]), rms, 1e-30}));
      }
    }
  }
  bool ok() const { return n > 0 && worst <= kBlockBound && (!count_differ || static_cast<double>(differ) <= kBlockDifferMax * static_cast<double>(n)); }
  std::string text() const {
    char b[200];
    if (count_differ)
      std::snprintf(b, sizeof b, "worst %.2e of max(|ref|, rms) (bound %.2e), %zu / %zu differ (%.3f %%)", worst, kBlockBound, differ, n,
                    100.0 * static_cast<double>(differ) / static_cast<double>(std::max<size_t>(n, 1)));
    else
      std::snprintf(b, sizeof b, "worst %.2e of max(|ref|, rms) (bound %.2e) over %zu", worst, kBlockBound, n);
    return b;
  }
};

// ---- an expert bank: the checkpoint tensors of the experts in use, their dequantised reference ----------------------
struct Src {
  std::vector<uint8_t> g, u, d;  // E4M3 codes, or (Bank::i8, Bank::g32) signed int8 codes
  std::vector<float> gs, us, ds;  // 128 x 128 block scales, or (Bank::i8) one scale per output row
  std::vector<uint16_t> gs32, us32, ds32;  // (Bank::g32) bf16 [output row][k / 32]
  std::vector<uint8_t> gs4, us4, ds4;  // (Bank::fp4, two codes in a byte of g, u, d) E4M3 [output row][k / 16]
  float gm = 1.f, um = 1.f, dm = 1.f;  // (Bank::fp4) the multipliers
  const int8_t *s8(const std::vector<uint8_t> &v) const { return reinterpret_cast<const int8_t *>(v.data()); }
  k::Fp8ExpertSrc view() const { return {g.data(), u.data(), d.data(), gs.data(), us.data(), ds.data()}; }
  k::I8ExpertSrc view8() const { return {s8(g), s8(u), s8(d), gs.data(), us.data(), ds.data()}; }
  k::I8g32ExpertSrc view32() const { return {s8(g), s8(u), s8(d), gs32.data(), us32.data(), ds32.data()}; }
  k::Nvfp4ExpertSrc view4() const { return {g.data(), u.data(), d.data(), gs4.data(), us4.data(), ds4.data(), gm, um, dm}; }
};
struct Bank {
  std::string name;
  int H = 2048, I = 512, E = 0, K = 8, SI = 512;
  bool i8 = false;   // signed int8 experts (i8_experts.hpp)
  bool g32 = false;  // int8 codes with a scale per 32 k (i8g32_experts.hpp)
  bool fp4 = false;  // NVFP4 (nvfp4_experts.hpp); none of the three: FP8
  int router_n = 0;
  std::vector<uint16_t> router_bits;  // [router_n][H]: E rows, the shared gate, zeros
  std::vector<int8_t> sgu_p, sdn_p;
  std::vector<float> sgu_s, sdn_s;
  k::MoeRefWeights ref;
  bool float_ref = true;  // the block checks' dequantised experts (the kernel gates read the codes)
  std::map<int, Src> src;
  std::map<int, std::unique_ptr<k::MoeRefExpert>> deq;
  std::function<Src(int)> load;
  void ensure(int e) {
    if (src.count(e)) return;
    src[e] = load(e);
    if (!float_ref) return;
    auto r = std::make_unique<k::MoeRefExpert>();
    if (i8) k::i8_dequant_expert(H, I, src[e].view8(), r->gate, r->up, r->down);
    else if (g32) k::i8g32_dequant_expert(H, I, src[e].view32(), r->gate, r->up, r->down);
    else if (fp4) k::nvfp4_dequant_expert(H, I, src[e].view4(), r->gate, r->up, r->down);
    else k::fp8_dequant_expert(H, I, src[e].view(), r->gate, r->up, r->down);
    ref.experts[static_cast<size_t>(e)] = r.get();
    deq[e] = std::move(r);
  }
};

// ---- the 8-bit formats' host side behind one face ------------------------------------------------------------
k::Fp8ExpertLayout layout_of(const Bank &b, const xenithium::util::CardSpan &span) {
  return b.i8 ? k::i8_expert_layout(b.H, b.I, span) : b.g32 ? k::i8g32_expert_layout(b.H, b.I, span)
         : b.fp4 ? k::nvfp4_expert_layout(b.H, b.I, span) : k::fp8_expert_layout(b.H, b.I, span);
}
struct GateUpRef {
  std::vector<float> g, h;
  bool order_free = true;
};
// One row of expert e on the card whose layout `lay` is (FP8 and g32: one k part, moe_rows' order; int8: its fixed parts).
GateUpRef gate_up_ref(const Bank &b, const k::Fp8ExpertLayout &lay, int e, const float *x) {
  if (b.i8) {
    k::I8GateUpRef r = k::i8_gate_up_ref(lay, b.src.at(e).view8(), x, 1);
    return {std::move(r.g), std::move(r.h), r.order_free};
  }
  k::Fp8GateUpRef r = b.g32   ? k::i8g32_gate_up_ref(lay, b.src.at(e).view32(), x, 1, 1)
                      : b.fp4 ? k::nvfp4_gate_up_ref(lay, b.src.at(e).view4(), x, 1, 1)
                              : k::fp8_gate_up_ref(lay, b.src.at(e).view(), x, 1, 1);
  return {std::move(r.g), std::move(r.h), r.order_free};
}
struct DownRef {
  std::vector<float> y;
  bool order_free = true;
};
DownRef down_ref(const Bank &b, const k::Fp8ExpertLayout &lay, int e, const float *h, bool round_y) {
  if (b.i8) {
    k::I8DownRef r = k::i8_down_ref(lay, b.src.at(e).view8(), h, 1, round_y);
    return {std::move(r.y), r.order_free};
  }
  k::Fp8DownRef r = b.g32   ? k::i8g32_down_ref(lay, b.src.at(e).view32(), h, 1, round_y)
                    : b.fp4 ? k::nvfp4_down_ref(lay, b.src.at(e).view4(), h, 1, round_y)
                            : k::fp8_down_ref(lay, b.src.at(e).view(), h, 1, round_y);
  return {std::move(r.y), r.order_free};
}

// Nearest E4M3 code (ties to the even code), saturating at 448.
uint8_t e4m3_code(float v) {
  static float table[127];
  static bool init = false;
  if (!init) {
    for (int c = 0; c < 127; ++c) table[c] = k::e4m3_value(static_cast<uint8_t>(c));
    init = true;
  }
  const float a = std::fabs(v);
  int lo = static_cast<int>(std::upper_bound(table, table + 127, a) - table) - 1;
  lo = std::clamp(lo, 0, 126);
  int c = lo;
  if (lo + 1 < 127) {
    const float dl = a - table[lo], dh = table[lo + 1] - a;
    if (dh < dl || (dh == dl && (lo + 1) % 2 == 0)) c = lo + 1;
  }
  return static_cast<uint8_t>(c | (v < 0 ? 0x80 : 0));
}
// [n][kk] values from N(0, sd), one scale per 128 x 128 block (amax / 448), as the checkpoint's quantiser.
void quant_fp8(std::mt19937 &rng, int n, int kk, float sd, std::vector<uint8_t> &codes, std::vector<float> &sc) {
  std::normal_distribution<float> nd(0.f, sd);
  std::vector<float> w(static_cast<size_t>(n) * kk);
  for (auto &v : w) v = nd(rng);
  const int nb = n / 128, kb = kk / 128;
  sc.assign(static_cast<size_t>(nb) * kb, 0.f);
  codes.assign(w.size(), 0);
  for (int bi = 0; bi < nb; ++bi)
    for (int bj = 0; bj < kb; ++bj) {
      float amax = 0;
      for (int r = 0; r < 128; ++r)
        for (int c = 0; c < 128; ++c) amax = std::max(amax, std::fabs(w[static_cast<size_t>(bi * 128 + r) * kk + bj * 128 + c]));
      const float s = amax > 0 ? amax / 448.f : 1.f;
      sc[static_cast<size_t>(bi) * kb + bj] = s;
      for (int r = 0; r < 128; ++r)
        for (int c = 0; c < 128; ++c) {
          const size_t at = static_cast<size_t>(bi * 128 + r) * kk + bj * 128 + c;
          codes[at] = e4m3_code(w[at] / s);
        }
    }
}
void make_i8(std::mt19937 &rng, int n, int kk, float smax, std::vector<int8_t> &packed, std::vector<float> &scale, std::vector<float> &deq) {
  std::vector<int8_t> codes(static_cast<size_t>(n) * kk);
  std::uniform_int_distribution<int> uc(-127, 127);
  for (auto &v : codes) v = static_cast<int8_t>(uc(rng));
  std::uniform_real_distribution<float> us(0.5f * smax, smax);
  scale.resize(static_cast<size_t>(n));
  for (auto &v : scale) v = us(rng);
  packed.assign(k::dense_packed_elems(n, kk), 0);
  k::pack_dense_i8(codes.data(), n, kk, packed.data());
  deq.resize(codes.size());
  for (int r = 0; r < n; ++r)
    for (int c = 0; c < kk; ++c) deq[static_cast<size_t>(r) * kk + c] = codes[static_cast<size_t>(r) * kk + c] * scale[static_cast<size_t>(r)];
}
// bf16 [n][kk] -> per-row int8 (the engine's dense plan for the shared expert), packed + dequantised.
void i8_of_bf16(const std::vector<uint16_t> &w, int n, int kk, std::vector<int8_t> &packed, std::vector<float> &scale, std::vector<float> &deq) {
  std::vector<int8_t> codes(static_cast<size_t>(n) * kk);
  scale.resize(static_cast<size_t>(n));
  k::quantize_i8_rows(w.data(), n, kk, codes.data(), scale.data());
  packed.assign(k::dense_packed_elems(n, kk), 0);
  k::pack_dense_i8(codes.data(), n, kk, packed.data());
  deq.resize(codes.size());
  for (int r = 0; r < n; ++r)
    for (int c = 0; c < kk; ++c) deq[static_cast<size_t>(r) * kk + c] = codes[static_cast<size_t>(r) * kk + c] * scale[static_cast<size_t>(r)];
}
void set_shared(Bank &b, const std::vector<float> &sgu_deq, const std::vector<float> &sdn_deq) {
  b.ref.s_gate.assign(sgu_deq.begin(), sgu_deq.begin() + static_cast<std::ptrdiff_t>(b.SI) * b.H);
  b.ref.s_up.assign(sgu_deq.begin() + static_cast<std::ptrdiff_t>(b.SI) * b.H, sgu_deq.end());
  b.ref.s_down = sdn_deq;
}
void set_router(Bank &b, const std::vector<uint16_t> &rows /* [E + 1][H] */) {
  b.router_n = (b.E + 1 + 15) / 16 * 16;
  b.router_bits.assign(static_cast<size_t>(b.router_n) * b.H, 0);
  std::copy(rows.begin(), rows.end(), b.router_bits.begin());
  b.ref.router.resize(static_cast<size_t>(b.E) * b.H);
  b.ref.shared_gate.resize(static_cast<size_t>(b.H));
  for (int r = 0; r <= b.E; ++r)
    for (int c = 0; c < b.H; ++c) {
      const float v = k::bf16_value(rows[static_cast<size_t>(r) * b.H + c]);
      (r < b.E ? b.ref.router[static_cast<size_t>(r) * b.H + c] : b.ref.shared_gate[static_cast<size_t>(c)]) = v;
    }
  b.ref.experts.assign(static_cast<size_t>(b.E), nullptr);
}
// The synthetic bank's router (random bf16) and int8 shared expert.
void synthetic_router_and_shared(Bank &b, std::mt19937 &rng) {
  std::normal_distribution<float> nd(0.f, 1.f / std::sqrt(static_cast<float>(b.H)));
  std::vector<uint16_t> rows(static_cast<size_t>(b.E + 1) * b.H);
  for (auto &v : rows) v = k::bf16_bits(nd(rng));
  set_router(b, rows);
  std::vector<float> sgu_deq, sdn_deq;
  make_i8(rng, 2 * b.SI, b.H, 0.0006f, b.sgu_p, b.sgu_s, sgu_deq);
  make_i8(rng, b.H, b.SI, 0.0006f, b.sdn_p, b.sdn_s, sdn_deq);
  set_shared(b, sgu_deq, sdn_deq);
}

std::unique_ptr<Bank> synthetic_bank(uint32_t seed) {
  auto b = std::make_unique<Bank>();
  b->name = "synthetic";
  b->E = 64;
  std::mt19937 rng(seed);
  synthetic_router_and_shared(*b, rng);
  const int H = b->H, I = b->I;
  b->load = [H, I, seed](int e) {
    std::mt19937 r(seed * 7919u + static_cast<uint32_t>(e));
    Src s;
    quant_fp8(r, I, H, 0.02f, s.g, s.gs);
    quant_fp8(r, I, H, 0.02f, s.u, s.us);
    quant_fp8(r, H, I, 0.02f, s.d, s.ds);
    return s;
  };
  return b;
}

// [n][kk] values from N(0, sd) as int8 codes with one scale per output row (the bake's quantiser).
void quant_i8(std::mt19937 &rng, int n, int kk, float sd, std::vector<uint8_t> &codes, std::vector<float> &sc) {
  std::normal_distribution<float> nd(0.f, sd);
  std::vector<float> w(static_cast<size_t>(n) * kk);
  for (auto &v : w) v = nd(rng);
  codes.resize(w.size()), sc.resize(static_cast<size_t>(n));
  k::i8_quantize_rows(w.data(), n, kk, reinterpret_cast<int8_t *>(codes.data()), sc.data());
}
std::unique_ptr<Bank> synthetic_i8_bank(uint32_t seed) {
  auto b = std::make_unique<Bank>();
  b->name = "int8 synthetic";
  b->E = 64, b->i8 = true;
  std::mt19937 rng(seed);
  synthetic_router_and_shared(*b, rng);
  const int H = b->H, I = b->I;
  b->load = [H, I, seed](int e) {
    std::mt19937 r(seed * 7919u + static_cast<uint32_t>(e));
    Src s;
    quant_i8(r, I, H, 0.02f, s.g, s.gs);
    quant_i8(r, I, H, 0.02f, s.u, s.us);
    quant_i8(r, H, I, 0.02f, s.d, s.ds);
    return s;
  };
  return b;
}

// The same weights in bf16 as int8 codes with one bf16 scale per 32 k (the bake's and the dense matrices' quantiser).
void quant_g32(std::mt19937 &rng, int n, int kk, float sd, std::vector<uint8_t> &codes, std::vector<uint16_t> &sc) {
  std::normal_distribution<float> nd(0.f, sd);
  std::vector<uint16_t> w(static_cast<size_t>(n) * kk);
  for (auto &v : w) v = k::bf16_bits(nd(rng));
  codes.resize(w.size()), sc.resize(k::i8g32_scales(n, kk));
  k::quantize_i8g32_rows(w.data(), n, kk, reinterpret_cast<int8_t *>(codes.data()), sc.data());
}
std::unique_ptr<Bank> synthetic_g32_bank(uint32_t seed) {
  auto b = std::make_unique<Bank>();
  b->name = "int8 g32 synthetic";
  b->E = 64, b->g32 = true;
  std::mt19937 rng(seed);
  synthetic_router_and_shared(*b, rng);
  const int H = b->H, I = b->I;
  b->load = [H, I, seed](int e) {
    std::mt19937 r(seed * 7919u + static_cast<uint32_t>(e));
    Src s;
    quant_g32(r, I, H, 0.02f, s.g, s.gs32);
    quant_g32(r, I, H, 0.02f, s.u, s.us32);
    quant_g32(r, H, I, 0.02f, s.d, s.ds32);
    return s;
  };
  return b;
}

// Normal weights as NVFP4: per 16 k the largest magnitude at code 6 (E4M3 scales of normal codes), the nearest code each. The
// block checks compare against these very values, so a better scale would change nothing here.
void quant_fp4(std::mt19937 &rng, int n, int kk, float sd, std::vector<uint8_t> &codes, std::vector<uint8_t> &sc, float &mul) {
  std::normal_distribution<float> nd(0.f, sd);
  mul = sd / 24.f;  // not a power of two, as in the published files
  codes.assign(static_cast<size_t>(n) * kk / 2, 0), sc.resize(static_cast<size_t>(n) * kk / 16);
  for (size_t g = 0; g < sc.size(); ++g) {
    float v[16], top = 0.f;
    for (auto &w : v) w = nd(rng) / mul, top = std::max(top, std::fabs(w));
    sc[g] = std::max<uint8_t>(8, e4m3_code(top / 6.f));
    const float s = k::e4m3_value(sc[g]);
    for (int i = 0; i < 16; ++i) {
      int best = 0;
      for (int c = 1; c < 8; ++c)
        if (std::fabs(std::fabs(v[i]) - k::e2m1_value(static_cast<uint8_t>(c)) * s) < std::fabs(std::fabs(v[i]) - k::e2m1_value(static_cast<uint8_t>(best)) * s)) best = c;
      codes[g * 8 + static_cast<size_t>(i) / 2] |= static_cast<uint8_t>((best | (v[i] < 0 && best ? 8 : 0)) << (4 * (i & 1)));
    }
  }
}
std::unique_ptr<Bank> synthetic_fp4_bank(uint32_t seed) {
  auto b = std::make_unique<Bank>();
  b->name = "nvfp4 synthetic";
  b->E = 64, b->fp4 = true;
  std::mt19937 rng(seed);
  synthetic_router_and_shared(*b, rng);
  const int H = b->H, I = b->I;
  b->load = [H, I, seed](int e) {
    std::mt19937 r(seed * 7919u + static_cast<uint32_t>(e));
    Src s;
    quant_fp4(r, I, H, 0.02f, s.g, s.gs4, s.gm);
    quant_fp4(r, I, H, 0.02f, s.u, s.us4, s.um);
    quant_fp4(r, H, I, 0.02f, s.d, s.ds4, s.dm);
    return s;
  };
  return b;
}

// ---- exact inputs: every sum the kernels form is exact in fp32, in any order --------------------------------------
// Activations: integers 0..kExactXMax (bf16-exact), every 1 in kExactZeroRowEvery rows all zero. Windowed codes: the
// e4m3 exponent fields kWindowExpLo..kWindowExpHi (values 1..15, a 1/8 step at the smallest), zero 1 in
// kWindowZeroOdds. Block scales 2^kScaleExpLo..2^0. With hidden 2048 a gate / up sum stays below 2^17 at a grid of
// 2^-6: under fp32's 2^24 steps; down sums over 512 k likewise. Gate codes are non-negative, so g >= 17 unless the
// row is zero (the reference checks both).
constexpr int kExactXMax = 3;
constexpr int kExactZeroRow = 2;  // the degenerate row (all-zero x)
constexpr int kTeacherHMax = 4;
constexpr int kWindowExpLo = 7, kWindowExpHi = 10;
constexpr int kWindowZeroOdds = 8;
constexpr int kScaleExpLo = -3;
constexpr uint8_t kE4m3NanMagnitude = 0x7F;  // S.1111.111: the only NaN codes
constexpr int kFiniteCodes = 254;
// Checkpoint-like down scales for the one-hot rows (any fp32 value: each output is one product).
constexpr float kSweepScaleLo = 1e-4f, kSweepScaleHi = 1e-2f;

enum class DownData { window_dense, all_codes_one_hot };

std::vector<uint16_t> bf_bits_of(const std::vector<float> &x) {
  std::vector<uint16_t> b(x.size());
  for (size_t i = 0; i < x.size(); ++i) b[i] = k::bf16_bits(x[i]);
  return b;
}
uint8_t window_code(std::mt19937 &rng, bool signed_codes) {
  if (std::uniform_int_distribution<int>(0, kWindowZeroOdds - 1)(rng) == 0) return 0;
  const int e = std::uniform_int_distribution<int>(kWindowExpLo, kWindowExpHi)(rng), m = std::uniform_int_distribution<int>(0, 7)(rng);
  const bool negative = signed_codes && (rng() & 1u);
  return static_cast<uint8_t>((negative ? 0x80 : 0) | (e << 3) | m);
}
uint8_t finite_code(std::mt19937 &rng) {
  for (;;) {
    const auto c = static_cast<uint8_t>(rng() & 0xFFu);
    if ((c & 0x7F) != kE4m3NanMagnitude) return c;
  }
}
std::vector<float> pow2_scales(std::mt19937 &rng, size_t n) {
  std::vector<float> s(n);
  for (auto &v : s) v = std::ldexp(1.f, std::uniform_int_distribution<int>(kScaleExpLo, 0)(rng));
  return s;
}

std::unique_ptr<Bank> exact_bank(uint32_t seed, DownData down) {
  auto b = std::make_unique<Bank>();
  b->name = down == DownData::window_dense ? "exact" : "exact one-hot";
  b->E = 64;
  b->float_ref = false;
  std::mt19937 rng(seed);
  synthetic_router_and_shared(*b, rng);
  const int H = b->H, I = b->I;
  b->load = [H, I, seed, down](int e) {
    std::mt19937 r(seed * 7919u + static_cast<uint32_t>(e));
    const size_t n = static_cast<size_t>(I) * H, blocks = n / (k::kFp8Block * k::kFp8Block);
    Src s;
    s.g.resize(n), s.u.resize(n), s.d.resize(n);
    for (auto &c : s.g) c = window_code(r, false);
    for (auto &c : s.u) c = window_code(r, true);
    s.gs = pow2_scales(r, blocks), s.us = pow2_scales(r, blocks);
    if (down == DownData::window_dense) {
      for (auto &c : s.d) c = window_code(r, true);
      s.ds = pow2_scales(r, blocks);
    } else {
      for (auto &c : s.d) c = finite_code(r);
      s.ds.resize(blocks);
      std::uniform_real_distribution<float> us(kSweepScaleLo, kSweepScaleHi);
      for (auto &v : s.ds) v = us(r);
    }
    return s;
  };
  for (int e = 0; e < b->E; ++e) b->ensure(e);
  return b;
}
// The int8 experts' exact bank: gate codes 0..127 (g >= 17 unless the row is zero), up and down codes -127..127, every
// code zero 1 in kWindowZeroOdds, power-of-two scales per row (g32: per row and 32 k). A gate / up sum stays below
// 2048 x 3 x 127 < 2^20 and a down sum below 512 x 4 x 127 < 2^18: integers, exact in fp32 in any order, and so are their
// power-of-two multiples; g32's sums across its scales 2^kScaleExpLo..1 are below 2^23 steps of 2^kScaleExpLo.
std::unique_ptr<Bank> exact_i8_bank(uint32_t seed, bool g32) {
  auto b = std::make_unique<Bank>();
  b->name = g32 ? "int8 g32 exact" : "int8 exact";
  b->E = 64, b->i8 = !g32, b->g32 = g32;
  b->float_ref = false;
  std::mt19937 rng(seed);
  synthetic_router_and_shared(*b, rng);
  const int H = b->H, I = b->I;
  b->load = [H, I, seed, g32](int e) {
    std::mt19937 r(seed * 7919u + static_cast<uint32_t>(e));
    auto code = [&r](int lo) {
      if (std::uniform_int_distribution<int>(0, kWindowZeroOdds - 1)(r) == 0) return static_cast<uint8_t>(0);
      return static_cast<uint8_t>(static_cast<int8_t>(std::uniform_int_distribution<int>(lo, 127)(r)));
    };
    const size_t n = static_cast<size_t>(I) * H;
    Src s;
    s.g.resize(n), s.u.resize(n), s.d.resize(n);
    for (auto &c : s.g) c = code(0);
    for (auto &c : s.u) c = code(-127);
    for (auto &c : s.d) c = code(-127);
    if (g32) {
      auto scales = [&](int rows, int cols) { return bf_bits_of(pow2_scales(r, k::i8g32_scales(rows, cols))); };
      s.gs32 = scales(I, H), s.us32 = scales(I, H), s.ds32 = scales(H, I);
      return s;
    }
    s.gs = pow2_scales(r, static_cast<size_t>(I)), s.us = pow2_scales(r, static_cast<size_t>(I)), s.ds = pow2_scales(r, static_cast<size_t>(H));
    return s;
  };
  for (int e = 0; e < b->E; ++e) b->ensure(e);
  return b;
}
// NVFP4's exact bank: every code (gate: the positive ones), code zero 1 in kWindowZeroOdds, power-of-two scales 2^kScaleExpLo..1
// per row and 16 k, multipliers that are no power of two. A gate / up sum stays below 2048 x 3 x 6 < 2^16 in steps of
// 2^(kScaleExpLo - 1), so it is exact in fp32 in any order; the multiplier then rounds once on both sides.
std::unique_ptr<Bank> exact_fp4_bank(uint32_t seed) {
  auto b = std::make_unique<Bank>();
  b->name = "nvfp4 exact";
  b->E = 64, b->fp4 = true;
  b->float_ref = false;
  std::mt19937 rng(seed);
  synthetic_router_and_shared(*b, rng);
  const int H = b->H, I = b->I;
  b->load = [H, I, seed](int e) {
    std::mt19937 r(seed * 7919u + static_cast<uint32_t>(e));
    auto code = [&r](bool sign) {
      if (std::uniform_int_distribution<int>(0, kWindowZeroOdds - 1)(r) == 0) return 0;
      return std::uniform_int_distribution<int>(1, 7)(r) | (sign ? std::uniform_int_distribution<int>(0, 1)(r) << 3 : 0);
    };
    const size_t n = static_cast<size_t>(I) * H;
    Src s;
    s.g.resize(n / 2), s.u.resize(n / 2), s.d.resize(n / 2);
    for (auto &c : s.g) c = static_cast<uint8_t>(code(false) | code(false) << 4);
    for (auto &c : s.u) c = static_cast<uint8_t>(code(true) | code(true) << 4);
    for (auto &c : s.d) c = static_cast<uint8_t>(code(true) | code(true) << 4);
    for (auto *v : {&s.gs4, &s.us4, &s.ds4}) {
      v->resize(n / 16);
      for (auto &c : *v) c = static_cast<uint8_t>((7 + std::uniform_int_distribution<int>(kScaleExpLo, 0)(r)) << 3);
    }
    s.gm = 0.7f, s.um = 0.3f, s.dm = 1.1f;
    return s;
  };
  for (int e = 0; e < b->E; ++e) b->ensure(e);
  return b;
}
std::vector<float> exact_x(int H, int rows, uint32_t seed) {
  std::mt19937 rng(seed);
  std::uniform_int_distribution<int> ui(0, kExactXMax);
  std::vector<float> x(static_cast<size_t>(rows) * H);
  for (int r = 0; r < rows; ++r)
    for (int c = 0; c < H; ++c) x[static_cast<size_t>(r) * H + c] = r == kExactZeroRow ? 0.f : static_cast<float>(ui(rng));
  return x;
}

// ---- the checkpoint, read one tensor at a time --------------------------------------------------------------------
struct Reader {
  xenithium::model::Checkpoint ck;
  explicit Reader(const std::string &dir) : ck(xenithium::model::Checkpoint::open(dir, false)) {}
  std::vector<uint8_t> raw(const std::string &name, xenithium::model::DType want, const std::vector<int64_t> &shape) const {
    const auto &t = ck.at(name);
    if (t.dtype != want || t.shape != shape) throw std::runtime_error(name + ": unexpected dtype or shape");
    std::vector<uint8_t> v(t.bytes);
    const int fd = ::open(ck.shards()[t.shard].path.c_str(), O_RDONLY);
    if (fd < 0) throw std::runtime_error("cannot open " + ck.shards()[t.shard].path);
    size_t done = 0;
    while (done < v.size()) {
      const ssize_t r = ::pread(fd, v.data() + done, v.size() - done, static_cast<off_t>(t.offset + done));
      if (r <= 0) {
        ::close(fd);
        throw std::runtime_error("short read of " + name);
      }
      done += static_cast<size_t>(r);
    }
    ::close(fd);
    return v;
  }
  std::vector<float> f32(const std::string &name, const std::vector<int64_t> &shape) const {
    const auto v = raw(name, xenithium::model::DType::f32, shape);
    std::vector<float> f(v.size() / 4);
    std::memcpy(f.data(), v.data(), v.size());
    return f;
  }
  std::vector<uint16_t> b16(const std::string &name, const std::vector<int64_t> &shape) const {
    const auto v = raw(name, xenithium::model::DType::bf16, shape);
    std::vector<uint16_t> f(v.size() / 2);
    std::memcpy(f.data(), v.data(), v.size());
    return f;
  }
};

// mlp = "model.language_model.layers.L.mlp." or "mtp.layers.0.mlp."
std::unique_ptr<Bank> real_bank(std::shared_ptr<Reader> rd, const std::string &mlp) {
  auto b = std::make_unique<Bank>();
  b->name = "real " + mlp;
  b->E = 256;
  const int H = b->H, I = b->I, SI = b->SI, E = b->E;
  auto rows = rd->b16(mlp + "gate.weight", {E, H});
  const auto sg = rd->b16(mlp + "shared_expert_gate.weight", {1, H});
  rows.insert(rows.end(), sg.begin(), sg.end());
  set_router(*b, rows);
  auto gu = rd->b16(mlp + "shared_expert.gate_proj.weight", {SI, H});
  const auto su = rd->b16(mlp + "shared_expert.up_proj.weight", {SI, H});
  gu.insert(gu.end(), su.begin(), su.end());
  const auto sd = rd->b16(mlp + "shared_expert.down_proj.weight", {H, SI});
  std::vector<float> sgu_deq, sdn_deq;
  i8_of_bf16(gu, 2 * SI, H, b->sgu_p, b->sgu_s, sgu_deq);
  i8_of_bf16(sd, H, SI, b->sdn_p, b->sdn_s, sdn_deq);
  set_shared(*b, sgu_deq, sdn_deq);
  b->load = [rd, mlp, H, I](int e) {
    using xenithium::model::DType;
    const std::string p = mlp + "experts." + std::to_string(e) + ".";
    Src s;
    s.g = rd->raw(p + "gate_proj.weight", DType::f8_e4m3, {I, H});
    s.u = rd->raw(p + "up_proj.weight", DType::f8_e4m3, {I, H});
    s.d = rd->raw(p + "down_proj.weight", DType::f8_e4m3, {H, I});
    s.gs = rd->f32(p + "gate_proj.weight_scale_inv", {I / 128, H / 128});
    s.us = rd->f32(p + "up_proj.weight_scale_inv", {I / 128, H / 128});
    s.ds = rd->f32(p + "down_proj.weight_scale_inv", {H / 128, I / 128});
    return s;
  };
  return b;
}

// ---- the device side ---------------------------------------------------------------------------------------------
struct Dev {
  sycl::queue *q = nullptr;
  std::vector<void *> mem;
  k::MoeShape s;
  k::MoeWeights w;
  k::MoeScratch sc;
  k::MoeRowsScratch rs;
  bf16 *x = nullptr, *out = nullptr;
  float *logits_in = nullptr;  // decode kernel gates: the chosen logits
  size_t h_rows = 0;           // rs.h / rs.y rows (list positions)
};
template <typename T>
T *up(xenithium::Fabric &f, const std::vector<T> &v, std::vector<void *> &mem) {
  auto *p = static_cast<T *>(f.alloc(0, std::max<size_t>(64, v.size() * sizeof(T))));
  f.compute(0).memcpy(p, v.data(), v.size() * sizeof(T)).wait();
  mem.push_back(p);
  return p;
}
// cards / card: whose blobs (card 0's or card 1's span under TP2: `spans`, the equal halves when none is given); every
// expert the bank holds, the rest of the table at
// the first blob (never read: not routed). x: rows [R][H]. blocks: moe_rows gets the block list (MoeRowsScratch::blk), so
// it runs the block kernels (moe_rows_fp8_gate_up_blk / _down_blk) instead of the segment ones. rows_cap 64: the decode
// scratch also holds the 64-row shape.
Dev make_dev(xenithium::Fabric &f, const Bank &b, int cards, int card, const std::vector<uint16_t> &xb, int R, bool blocks = false,
             const xenithium::util::CardSpans &spans = {}, int rows_cap = k::kStepRows32) {
  Dev d;
  d.q = &f.compute(0);
  k::MoeShape &s = d.s;
  s = k::MoeShape{b.H, b.I, b.E, b.K, b.SI, cards, card};
  s.tp = true, s.format = b.i8 ? k::MoeWeightFormat::i8 : b.g32 ? k::MoeWeightFormat::i8g32 : b.fp4 ? k::MoeWeightFormat::nvfp4 : k::MoeWeightFormat::fp8;
  s.spans = spans.cards > 0 ? spans : k::moe_even_spans(b.I, cards);
  s.rows_cap = rows_cap;
  std::vector<uint16_t> rp(k::dense_packed_elems(b.router_n, b.H));
  k::pack_dense_bf16(b.router_bits.data(), b.router_n, b.H, rp.data());
  d.w.router = k::DenseWeights{up(f, rp, d.mem), nullptr, k::DenseKind::bf16, b.router_n, b.H};
  d.w.shared_gu = k::DenseWeights{up(f, b.sgu_p, d.mem), up(f, b.sgu_s, d.mem), k::DenseKind::i8, 2 * b.SI, b.H};
  d.w.shared_down = k::DenseWeights{up(f, b.sdn_p, d.mem), up(f, b.sdn_s, d.mem), k::DenseKind::i8, b.H, b.SI};
  const k::Fp8ExpertLayout lay = layout_of(b, s.span());
  const size_t stride = lay.stride;
  d.w.blob = {.gu_codes = lay.gu_codes, .dn_codes = lay.dn_codes, .gu_scales = lay.gu_scales, .dn_scales = lay.dn_scales};
  std::vector<uint8_t> all(b.src.size() * stride);
  std::vector<int> idx(static_cast<size_t>(b.E), 0);
  int i = 0;
  for (const auto &[e, src] : b.src) {
    if (b.i8) k::i8_pack_expert(lay, src.view8(), all.data() + static_cast<size_t>(i) * stride);
    else if (b.g32) k::i8g32_pack_expert(lay, src.view32(), all.data() + static_cast<size_t>(i) * stride);
    else if (b.fp4) k::nvfp4_pack_expert(lay, src.view4(), all.data() + static_cast<size_t>(i) * stride);
    else k::fp8_pack_expert(lay, src.view(), all.data() + static_cast<size_t>(i) * stride);
    idx[static_cast<size_t>(e)] = i++;
  }
  const uint8_t *blobs = up(f, all, d.mem);
  std::vector<const uint8_t *> table(static_cast<size_t>(b.E));
  for (int e = 0; e < b.E; ++e) table[static_cast<size_t>(e)] = blobs + static_cast<size_t>(idx[static_cast<size_t>(e)]) * stride;
  d.w.blobs = up(f, table, d.mem);
  auto dev = [&](size_t bytes) {
    void *p = f.alloc(0, std::max<size_t>(bytes, 64));
    d.mem.push_back(p);
    return p;
  };
  const size_t cap = static_cast<size_t>(s.rows_cap);
  d.sc.logits = static_cast<float *>(dev(cap * b.router_n * 4));
  d.sc.route = static_cast<k::MoeRoute *>(dev(sizeof(k::MoeRoute)));
  d.sc.h = static_cast<bf16 *>(dev(k::moe_h_elems(s) * 2));
  d.sc.partial = static_cast<float *>(dev(k::moe_partial_elems(s) * 4));
  const auto z = k::moe_rows_sizes(s, R, b.router_n);
  k::MoeRowsScratch &rs = d.rs;
  rs.logits = static_cast<float *>(dev(z.logits * 4));
  rs.ids = static_cast<int32_t *>(dev(z.ids * 4));
  rs.topw = static_cast<float *>(dev(z.ids * 4));
  rs.sg = static_cast<float *>(dev(z.sg * 4));
  rs.slot = static_cast<int32_t *>(dev(z.ids * 4));
  rs.row = static_cast<int32_t *>(dev(z.row * 4));
  rs.seg = static_cast<int32_t *>(dev(z.seg * 4));
  rs.seg_n = static_cast<int32_t *>(dev(64));
  if (blocks) {
    rs.blk = static_cast<int32_t *>(dev(z.blk * 4));
    rs.blk_n = static_cast<int32_t *>(dev(64));
  }
  rs.h = static_cast<bf16 *>(dev(z.h * 2));
  rs.y = static_cast<bf16 *>(dev(z.y * 2));
  rs.sgu = static_cast<float *>(dev(z.sgu * 4));
  rs.sh = static_cast<bf16 *>(dev(z.sh * 2));
  rs.sy = static_cast<float *>(dev(z.sy * 4));
  rs.xq = static_cast<int8_t *>(dev(z.xq));
  rs.xs = static_cast<float *>(dev(z.xs * 4));
  rs.hq = static_cast<int8_t *>(dev(z.hq));
  rs.hs = static_cast<float *>(dev(z.hs * 4));
  rs.part = static_cast<float *>(dev(static_cast<size_t>(R) * b.H * 4));
  d.h_rows = z.y / static_cast<size_t>(b.H);
  d.x = reinterpret_cast<bf16 *>(up(f, xb, d.mem));
  d.out = static_cast<bf16 *>(dev(std::max<size_t>(static_cast<size_t>(R), cap) * b.H * 2));
  d.logits_in = static_cast<float *>(dev(cap * (b.E + 1) * 4));
  return d;
}
void free_dev(xenithium::Fabric &f, Dev &d) {
  for (void *p : d.mem) f.release(p);
  d.mem.clear();
}
template <typename T>
std::vector<T> read_back(sycl::queue &q, const void *p, size_t n) {
  std::vector<T> v(n);
  q.memcpy(v.data(), p, n * sizeof(T)).wait();
  return v;
}
std::vector<uint16_t> read16(sycl::queue &q, const bf16 *p, size_t n) { return read_back<uint16_t>(q, p, n); }
// The format's routed kernels alone (decode gate_up and down of a step of `rows` rows, moe_rows' down).
void dev_gate_up(Dev &d, const k::MoeShape &s, int M, int live, int ks, int rows) {
  if (s.i8()) k::moe_i8_gate_up(*d.q, s, M, live, d.x, d.w, d.sc, ks, rows);
  else k::moe_fp8_gate_up(*d.q, s, M, live, d.x, d.w, d.sc, ks, rows);
}
void dev_down(Dev &d, const k::MoeShape &s, int M, int live, int rows) {
  if (s.i8()) k::moe_i8_down(*d.q, s, M, live, d.w, d.sc, rows);
  else k::moe_fp8_down(*d.q, s, M, live, d.w, d.sc, rows);
}
// A decode launch's scratch (moe.cpp's scratch_entry): does slot u carry row r, and the h / partial entry of the pair:
// [slot][row] at the launch's shape M up to 32 rows, the row's ranked entry (its listed slots in ascending order, then
// the shared slot) on the 64-row shape. u == kSharedSlot: the shared slot's entry of row r.
constexpr int kSharedSlot = -1;
bool slot_has(const k::MoeRoute &rt, int u, int r) { return ((r < 32 ? rt.mask[u] >> r : rt.mask_hi[0][u] >> (r - 32)) & 1u) != 0; }
size_t entry_of(const k::MoeRoute &rt, int M, int K, int u, int r) {
  if (M <= k::kStepRows32) return static_cast<size_t>(u == kSharedSlot ? M * K : u) * M + r;
  int rank = K;
  if (u != kSharedSlot) {
    rank = 0;
    for (int j = 0; j < rt.row_n[r]; ++j) rank += rt.row_slot[r][j] < u;
  }
  return static_cast<size_t>(r) * (K + 1) + rank;
}
// A decode launch's routed slots: rows x topk up to 32 rows, the listed slots (at most the card's experts) above.
int live_slots(const k::MoeShape &s, int rows) { return rows > k::kStepRows32 ? std::min(rows * s.topk, s.per_card()) : rows * s.topk; }
void dev_rows_down(Dev &d, const k::MoeShape &s, int max_segs) {
  if (s.i8()) k::moe_rows_i8_down(*d.q, s, max_segs, d.w, d.rs);
  else k::moe_rows_fp8_down(*d.q, s, max_segs, d.w, d.rs);
}
std::vector<double> as_double(const std::vector<float> &v) { return {v.begin(), v.end()}; }
std::vector<float> bf_floats(const std::vector<uint16_t> &v) {
  std::vector<float> f(v.size());
  for (size_t i = 0; i < v.size(); ++i) f[i] = k::bf16_value(v[i]);
  return f;
}
bool ids_equal(const std::vector<int32_t> &dev, const std::vector<int32_t> &ref, int rows, int K) {
  for (int r = 0; r < rows; ++r) {
    std::vector<int32_t> a(dev.begin() + r * K, dev.begin() + (r + 1) * K), b(ref.begin() + r * K, ref.begin() + (r + 1) * K);
    std::sort(a.begin(), a.end());
    std::sort(b.begin(), b.end());
    if (a != b) return false;
  }
  return true;
}
uint32_t float_bits(float v) {
  uint32_t b = 0;
  std::memcpy(&b, &v, 4);
  return b;
}

// ---- the kernel gates: bit-exact against fp8_gate_up_ref / fp8_down_ref -------------------------------------------
constexpr uint8_t kPoison = 0xA5;  // fill of every output buffer before a launch: rows the kernels must not store keep it
constexpr uint16_t kPoison16 = 0xA5A5;
constexpr uint32_t kPoison32 = 0xA5A5A5A5u;

// "TP1", or the card and its span of the expert columns under TP2.
std::string card_tag(const k::MoeShape &s) {
  if (s.cards == 1) return "TP1";
  return "TP2 card " + std::to_string(s.card) + " (columns " + std::to_string(s.inter_start()) + ".." + std::to_string(s.span().end()) + ")";
}

// The references of one card configuration, by (token row, expert): h from the exact x, the teacher h, y from it.
class ExactRefs {
 public:
  ExactRefs(const Bank &b, const std::vector<float> &x, DownData down, const xenithium::util::CardSpan &span, int card)
      : b_(b), x_(x), down_(down), lay_(layout_of(b, span)), card_(card) {}
  struct Pair {
    std::vector<float> h;        // [inter_c] from x (bf16 values)
    std::vector<float> h_teach;  // [inter_c] the down gates' input
    std::vector<float> y, y_bf16;  // [hidden] from h_teach
  };
  const Pair &at(int row, int e, bool want_h) {
    Pair &p = pairs_[{row, e}];
    if (want_h && p.h.empty()) {
      const GateUpRef r = gate_up_ref(b_, lay_, e, x_.data() + static_cast<size_t>(row) * b_.H);
      order_free_ &= r.order_free;
      for (const float g : r.g) {
        const float gb = k::bf16_value(k::bf16_bits(g));
        sigmoid_exact_ &= gb == 0.f || gb >= k::kFp8SigmoidOneFrom;
      }
      p.h = r.h;
    }
    if (p.y.empty()) {
      p.h_teach = teacher_h(row, e);
      const DownRef y = down_ref(b_, lay_, e, p.h_teach.data(), false);
      const DownRef yb = down_ref(b_, lay_, e, p.h_teach.data(), true);
      order_free_ &= y.order_free && yb.order_free;
      p.y = y.y, p.y_bf16 = yb.y;
      if (down_ == DownData::all_codes_one_hot) note_codes(p.h_teach, e);
    }
    return p;
  }
  const k::Fp8ExpertLayout &layout() const { return lay_; }
  int card() const { return card_; }
  // every sum exact in any order, and every g where fp32 sigmoid is exact (the gate's premise)
  bool premise() const { return order_free_ && sigmoid_exact_; }
  std::string premise_text() const {
    return std::string("sums order-free ") + (order_free_ ? "yes" : "NO") + ", every bf16 g 0 or >= 17 " + (sigmoid_exact_ ? "yes" : "NO");
  }
  size_t codes_read() const { return codes_.size(); }

 private:
  std::vector<float> teacher_h(int row, int e) const {
    std::mt19937 rng(static_cast<uint32_t>(row) * 1000003u + static_cast<uint32_t>(e) * 7919u + static_cast<uint32_t>(card_) * 13u);
    std::vector<float> h(static_cast<size_t>(lay_.span.len), 0.f);
    if (down_ == DownData::window_dense) {
      std::uniform_int_distribution<int> ui(-kTeacherHMax, kTeacherHMax);
      for (auto &v : h) v = static_cast<float>(ui(rng));
    } else {
      h[rng() % h.size()] = 1.f;
    }
    return h;
  }
  void note_codes(const std::vector<float> &h, int e) {
    const size_t kk = static_cast<size_t>(std::find(h.begin(), h.end(), 1.f) - h.begin());
    const uint8_t *down = b_.src.at(e).d.data();
    for (int n = 0; n < b_.H; ++n) codes_.insert(down[static_cast<size_t>(n) * b_.I + static_cast<size_t>(lay_.span.start) + kk]);
  }
  const Bank &b_;
  const std::vector<float> &x_;
  DownData down_;
  k::Fp8ExpertLayout lay_;
  int card_;
  std::map<std::pair<int, int>, Pair> pairs_;
  bool order_free_ = true, sigmoid_exact_ = true;
  std::set<uint8_t> codes_;
};

// Mismatch counts of one kernel gate: values against the reference, untouched rows against the poison.
struct BitCount {
  size_t n = 0, off = 0, rows_untouched = 0, rows_written = 0;
  std::string text() const {
    char b[160];
    std::snprintf(b, sizeof b, "%zu / %zu values differ, %zu stray rows written (%zu rows untouched)", off, n, rows_written, rows_untouched);
    return b;
  }
  bool ok() const { return n > 0 && off == 0 && rows_written == 0; }
};
void count_bf16(BitCount &c, const uint16_t *dev, const std::vector<float> &ref) {
  for (size_t i = 0; i < ref.size(); ++i) c.off += dev[i] != k::bf16_bits(ref[i]), ++c.n;
}
void count_untouched16(BitCount &c, const uint16_t *dev, size_t n) {
  const bool clean = std::all_of(dev, dev + n, [](uint16_t v) { return v == kPoison16; });
  ++(clean ? c.rows_untouched : c.rows_written);
}

// Each decode row's routed experts (topk distinct of E), chosen by the test so the experts are known before the load.
std::vector<std::vector<int>> chosen_routes(int rows, int E, int K, uint32_t seed) {
  std::mt19937 rng(seed);
  std::vector<std::vector<int>> v(static_cast<size_t>(rows));
  std::vector<int> all(static_cast<size_t>(E));
  std::iota(all.begin(), all.end(), 0);
  for (auto &r : v) {
    std::shuffle(all.begin(), all.end(), rng);
    r.assign(all.begin(), all.begin() + K);
  }
  return v;
}
// Logits that route row r to routes[r] (the chosen experts well above the rest, distinct), the shared gate's column 0.
std::vector<float> route_logits(const std::vector<std::vector<int>> &routes, int rows, int M, int E) {
  std::vector<float> lg(static_cast<size_t>(M) * (E + 1), 0.f);
  for (int r = 0; r < rows; ++r) {
    for (int e = 0; e < E; ++e) lg[static_cast<size_t>(r) * (E + 1) + e] = -4.f + 0.01f * static_cast<float>(e);
    for (size_t j = 0; j < routes[static_cast<size_t>(r)].size(); ++j)
      lg[static_cast<size_t>(r) * (E + 1) + routes[static_cast<size_t>(r)][j]] = 4.f + 0.25f * static_cast<float>(j);
  }
  return lg;
}

// The 64-row shape's ragged slots over a step of `rows` rows: expert 0 on every row (whole 8-row blocks and a tail),
// expert 1 on rows 31-33 (both mask words), expert 2 on rows 32 and up (no row in the first word), expert 3 on the last
// row only; each row's list filled from its random experts, then from the lowest other ids.
std::vector<std::vector<int>> ragged_routes(const std::vector<std::vector<int>> &random, int rows, int K) {
  auto v = random;
  for (int r = 0; r < rows; ++r) {
    std::vector<int> row{0};
    if (r >= 31 && r <= 33) row.push_back(1);
    if (r >= 32) row.push_back(2);
    if (r == rows - 1) row.push_back(3);
    for (const int e : random[static_cast<size_t>(r)])
      if (e > 3 && static_cast<int>(row.size()) < K) row.push_back(e);
    for (int e = 4; static_cast<int>(row.size()) < K; ++e)
      if (std::find(row.begin(), row.end(), e) == row.end()) row.push_back(e);
    v[static_cast<size_t>(r)] = row;
  }
  return v;
}

// Decode pair: moe_fp8_gate_up at every ksplit, then moe_fp8_down on the teacher h with y in fp32 and in bf16.
void exact_decode(Dev &d, const Bank &b, ExactRefs &refs, const std::vector<int> &rows_list, bool gate_up) {
  sycl::queue &q = *d.q;
  const k::MoeShape s0 = d.s;
  const int H = b.H, E = b.E, K = b.K, IC = s0.inter_local(), HW = std::max(s0.inter, s0.shared_inter);
  const auto random_routes = chosen_routes(k::kStepRows64, E, K, 4242u);
  const std::string tag = b.name + " decode " + card_tag(s0);
  for (const int rows : rows_list) {
    const int M = k::row_shape(rows), live = live_slots(s0, rows);
    const auto routes = M > k::kStepRows32 ? ragged_routes(random_routes, rows, K) : random_routes;
    const auto lg = route_logits(routes, rows, M, E);
    q.memcpy(d.logits_in, lg.data(), lg.size() * 4).wait();
    k::moe_route(q, s0, rows, d.logits_in, E + 1, d.w.blobs, d.sc.route);
    k::MoeRoute rt;
    q.memcpy(&rt, d.sc.route, sizeof rt).wait();
    bool route_ok = true;
    for (int r = 0; r < rows; ++r) {
      std::vector<int> got(rt.ids[r], rt.ids[r] + K), want = routes[static_cast<size_t>(r)];
      std::sort(got.begin(), got.end()), std::sort(want.begin(), want.end());
      route_ok &= got == want;
    }
    expect(route_ok, tag + " rows " + std::to_string(rows) + ": the route record carries the chosen experts");
    // fn(entry, u, r, routed): every [slot][row] entry up to 32 rows; on the 64-row shape each row's listed slots, then
    // the routed entries of the rows past the step (not routed: they stay untouched).
    auto slot_rows = [&](auto &&fn) {
      if (M <= k::kStepRows32) {
        for (int u = 0; u < rt.count; ++u)
          for (int r = 0; r < M; ++r) fn(entry_of(rt, M, K, u, r), u, r, slot_has(rt, u, r));
        return;
      }
      for (int u = 0; u < rt.count; ++u)
        for (int r = 0; r < rows; ++r)
          if (slot_has(rt, u, r)) fn(entry_of(rt, M, K, u, r), u, r, true);
      for (int r = rows; r < M; ++r)
        for (int j = 0; j < K; ++j) fn(static_cast<size_t>(r) * (K + 1) + j, 0, r, false);
    };
    if (gate_up) {
      for (const int ks : {1, 2, 4, 8}) {
        q.memset(d.sc.h, kPoison, k::moe_h_elems(s0) * 2).wait();
        dev_gate_up(d, s0, M, live, ks, rows);
        q.wait_and_throw();
        const auto h = read16(q, d.sc.h, k::moe_h_elems(s0));
        BitCount c;
        slot_rows([&](size_t at, int u, int r, bool routed) {
          const uint16_t *row = h.data() + at * HW;
          if (routed) count_bf16(c, row, refs.at(r, rt.expert[u], true).h);
          else count_untouched16(c, row, static_cast<size_t>(IC));
        });
        expect(c.ok(), tag + " rows " + std::to_string(rows) + " (shape " + std::to_string(M) + ") gate_up ksplit " + std::to_string(ks) +
                           ": h bit-exact vs the host reference, " + c.text());
      }
    }
    std::vector<uint16_t> teach(k::moe_h_elems(s0), kPoison16);
    slot_rows([&](size_t at, int u, int r, bool routed) {
      if (!routed) return;
      const auto bits = bf_bits_of(refs.at(r, rt.expert[u], false).h_teach);
      std::copy(bits.begin(), bits.end(), teach.begin() + static_cast<std::ptrdiff_t>(at * HW));
    });
    q.memcpy(d.sc.h, teach.data(), teach.size() * 2).wait();
    for (const bool round_y : {false, true}) {
      k::MoeShape s = s0;
      s.down_bf16 = round_y;
      q.memset(d.sc.partial, kPoison, k::moe_partial_elems(s) * 4).wait();
      dev_down(d, s, M, live, rows);
      q.wait_and_throw();
      const auto y = read_back<uint32_t>(q, d.sc.partial, k::moe_partial_elems(s));
      BitCount c;
      slot_rows([&](size_t at, int u, int r, bool routed) {
        const uint32_t *row = y.data() + at * H;
        if (!routed) {
          ++(std::all_of(row, row + H, [](uint32_t v) { return v == kPoison32; }) ? c.rows_untouched : c.rows_written);
          return;
        }
        const auto &p = refs.at(r, rt.expert[u], false);
        const std::vector<float> &want = round_y ? p.y_bf16 : p.y;
        for (int n = 0; n < H; ++n) c.off += row[n] != float_bits(want[static_cast<size_t>(n)]), ++c.n;
      });
      expect(c.ok(), tag + " rows " + std::to_string(rows) + " down (y " + (round_y ? "bf16" : "fp32") + "): bit-exact vs the host reference, " + c.text());
    }
  }
}

// moe_rows pair: the segments of a moe_rows call, then moe_rows_fp8_down alone on the teacher h.
void exact_rows(Dev &d, const Bank &b, ExactRefs &refs, int R, const std::vector<int> &m_list, bool gate_up) {
  sycl::queue &q = *d.q;
  const k::MoeShape &s = d.s;
  const int H = b.H, IC = s.inter_local();
  const std::string tag = b.name + (d.rs.blk ? " rows (blocks) " : " rows ") + card_tag(s);
  for (const int M : m_list) {
    k::MoeRowsWire rw;
    rw.split = true, rw.rows_max = R;
    q.memset(d.rs.h, kPoison, d.h_rows * IC * 2).wait();
    k::moe_rows(q, s, M, d.x, d.w, d.rs, s.cards > 1 ? &rw : nullptr, 0, d.out, false);
    q.wait_and_throw();
    const int segs = read_back<int32_t>(q, d.rs.seg_n, 1)[0];
    const auto seg = read_back<int32_t>(q, d.rs.seg, static_cast<size_t>(segs) * 4);
    const auto row = read_back<int32_t>(q, d.rs.row, d.h_rows);
    auto each_row = [&](auto &&fn) {  // fn(list position, token row, expert)
      for (int i = 0; i < segs; ++i)
        for (int j = 0; j < seg[static_cast<size_t>(i) * 4 + 2]; ++j) {
          const int pos = seg[static_cast<size_t>(i) * 4 + 1] + j;
          fn(pos, row[static_cast<size_t>(pos)], seg[static_cast<size_t>(i) * 4]);
        }
    };
    if (gate_up) {
      const auto h = read16(q, d.rs.h, d.h_rows * IC);
      BitCount c;
      each_row([&](int pos, int r, int e) { count_bf16(c, h.data() + static_cast<size_t>(pos) * IC, refs.at(r, e, true).h); });
      expect(c.ok() && segs > 0, tag + " m " + std::to_string(M) + " (" + std::to_string(segs) + " segments) gate_up: h bit-exact vs the host reference, " + c.text());
    }
    std::vector<uint16_t> teach(d.h_rows * IC, kPoison16);
    std::vector<char> stored(d.h_rows, 0);
    each_row([&](int pos, int r, int e) {
      const auto bits = bf_bits_of(refs.at(r, e, false).h_teach);
      std::copy(bits.begin(), bits.end(), teach.begin() + static_cast<std::ptrdiff_t>(pos) * IC);
      stored[static_cast<size_t>(pos)] = 1;
    });
    q.memcpy(d.rs.h, teach.data(), teach.size() * 2).wait();
    q.memset(d.rs.y, kPoison, d.h_rows * H * 2).wait();
    if (d.rs.blk) k::moe_rows_fp8_down_blk(q, s, k::moe_rows_max_blks(s, M), d.w, d.rs);  // the blocks moe_rows listed
    else dev_rows_down(d, s, k::moe_rows_max_segs(s, M));
    q.wait_and_throw();
    const auto y = read16(q, d.rs.y, d.h_rows * H);
    BitCount c;
    each_row([&](int pos, int r, int e) { count_bf16(c, y.data() + static_cast<size_t>(pos) * H, refs.at(r, e, false).y_bf16); });
    for (size_t pos = 0; pos < d.h_rows; ++pos)
      if (!stored[pos]) count_untouched16(c, y.data() + pos * H, static_cast<size_t>(H));
    expect(c.ok(), tag + " m " + std::to_string(M) + " down: y bit-exact vs the host reference, " + c.text());
  }
}

// The block kernels refuse a card whose columns have no block form, naming the columns it holds.
bool blocks_refused(xenithium::Fabric &f, const Dev &d) {
  try {
    k::moe_rows_fp8_gate_up_blk(f.compute(0), d.s, 1, d.x, d.w, d.rs);
  } catch (const std::invalid_argument &e) {
    return std::string(e.what()).find("inter_local " + std::to_string(d.s.inter_local())) != std::string::npos;
  }
  return false;
}

// Every card configuration of one exact bank: one card; two cards at the equal split and at the uneven splits
// 128 : 384 and 384 : 128 of the expert columns, each card's span against the reference of that span. Decode 1-64 rows
// and moe_rows 1-37 rows on the segment kernels; moe_rows on the block kernels where the card's columns have a block
// form, their refusal where not. The inputs make every sum exact in any order, so the cards' parts of y add up to the
// one-card y at every split.
void exact_kernel_gates(xenithium::Fabric &f, Bank &b, DownData down, bool gate_up) {
  using xenithium::util::CardSpans;
  constexpr int R = 37;
  const auto x = exact_x(b.H, k::kStepRows64, 77u);
  const auto xb = bf_bits_of(x);
  const std::vector<CardSpans> tables = {k::moe_even_spans(b.I, 1), k::moe_even_spans(b.I, 2), CardSpans{.of = {{{0, 128}, {128, 384}}}, .cards = 2},
                                         CardSpans{.of = {{{0, 384}, {384, 128}}}, .cards = 2}};
  for (const CardSpans &spans : tables)
    for (int card = 0; card < spans.cards; ++card) {
      ExactRefs refs(b, x, down, spans[card], card);
      Dev d = make_dev(f, b, spans.cards, card, xb, R, false, spans, k::kStepRows64);
      const std::string tag = b.name + " " + card_tag(d.s);
      exact_decode(d, b, refs, {1, 2, 3, 5, 8, 13, 32, 33, 63, 64}, gate_up);
      exact_rows(d, b, refs, R, {1, 16, R}, gate_up);
      if (k::moe_rows_fp8_blk_shape(d.s)) {
        Dev db = make_dev(f, b, spans.cards, card, xb, R, true, spans);
        exact_rows(db, b, refs, R, {1, 16, R}, gate_up);
        free_dev(f, db);
      } else if (!b.i8) {  // (the one-scale-per-row int8 experts have the segment kernels alone)
        expect(blocks_refused(f, d), tag + ": the block kernels refuse the card's " + std::to_string(d.s.inter_local()) + " columns by name");
      }
      free_dev(f, d);
      expect(refs.premise(), tag + ": the inputs make every compared value unique (" + refs.premise_text() + ")");
      if (down == DownData::all_codes_one_hot)
        expect(refs.codes_read() == kFiniteCodes, tag + ": the one-hot rows read " + std::to_string(refs.codes_read()) + " of the " +
                                                      std::to_string(kFiniteCodes) + " finite codes");
    }
  if (b.i8) return;  // the int8 kernels have one k order at every ksplit
  // The reference's ksplit order (the decode kernel's KS parts) gives the same bits on order-free inputs.
  const k::Fp8ExpertLayout lay = layout_of(b, k::moe_even_spans(b.I, 1)[0]);
  const Src &src = b.src.begin()->second;
  auto split = [&](int ks) { return b.g32   ? k::i8g32_gate_up_ref(lay, src.view32(), x.data(), 4, ks)
                                       : b.fp4 ? k::nvfp4_gate_up_ref(lay, src.view4(), x.data(), 4, ks)
                                               : k::fp8_gate_up_ref(lay, src.view(), x.data(), 4, ks); };
  const auto whole = split(1), parts = split(8);
  expect(whole.h == parts.h && whole.order_free && parts.order_free, b.name + ": the gate_up reference at ksplit 8 == ksplit 1 on order-free inputs");
}

// ---- block checks: decode, one card, TP1 ------------------------------------------------------------------------
// Each (k split, shared slot fused) form of moe_decode against the reference; the form with the shared slot's own
// launches (MoeShape::w8_fused off) against the fused one at the same k split: the routed h bit-equal, the shared
// slot's h and out counted (two compilations of one expression: fused.hpp).
void test_decode(xenithium::Fabric &f, Bank &b, const std::vector<float> &x, const std::vector<int> &rows_list) {
  const int R = static_cast<int>(x.size()) / b.H;
  Dev d = make_dev(f, b, 1, 0, bf_bits_of(x), R, false, {}, k::kStepRows64);
  const int HW = std::max(d.s.inter, d.s.shared_inter), K = d.s.topk;
  struct Form {
    int ks;
    bool fused;
  };
  for (const int rows : rows_list) {
    k::MoeRefOut o;
    k::moe_ref(d.s, rows, x.data(), b.ref, o);
    const int M = k::row_shape(rows);
    std::vector<uint16_t> first, fused_h, fused_out;
    for (const Form fm : {Form{1, true}, Form{8, true}, Form{8, false}}) {
      k::MoeShape s = d.s;
      s.w8_fused = fm.fused;
      const int ks = fm.ks;
      d.q->fill(d.out, bf16(-777.f), static_cast<size_t>(M) * s.hidden).wait();
      k::moe_decode(*d.q, s, rows, d.x, d.w, d.sc, nullptr, 0, d.out, ks, 0);
      d.q->wait_and_throw();
      const auto got = read16(*d.q, d.out, static_cast<size_t>(rows) * s.hidden);
      k::MoeRoute rt;
      d.q->memcpy(&rt, d.sc.route, sizeof rt).wait();
      std::vector<int32_t> ids(static_cast<size_t>(rows) * s.topk);
      for (int r = 0; r < rows; ++r)
        for (int j = 0; j < s.topk; ++j) ids[static_cast<size_t>(r) * s.topk + j] = rt.ids[r][j];
      // the device's h (routed slots, the shared slot) as reference keys: teacher forcing at the h rounding point
      const auto hb = read16(*d.q, d.sc.h, k::moe_h_elems(s));
      k::MoeRefH dh;
      for (int u = 0; u < rt.count; ++u)
        for (int r = 0; r < rows; ++r)
          if (slot_has(rt, u, r)) {
            auto &v = dh[{r, rt.expert[u]}];
            v.resize(static_cast<size_t>(s.inter));
            for (int i = 0; i < s.inter; ++i) v[static_cast<size_t>(i)] = k::bf16_value(hb[entry_of(rt, M, K, u, r) * HW + i]);
          }
      for (int r = 0; r < rows; ++r) {
        auto &v = dh[{r, -1}];
        v.assign(static_cast<size_t>(s.shared_inter), 0.f);
        for (int i = rt.shared_lo * 16; i < rt.shared_hi * 16; ++i) v[static_cast<size_t>(i)] = k::bf16_value(hb[entry_of(rt, M, K, kSharedSlot, r) * HW + i]);
      }
      k::MoeRefOut of;
      k::moe_ref(s, rows, x.data(), b.ref, of, &dh);
      Bound forced, free_run;
      const auto gf = bf_floats(got);
      forced.add_rows(gf.data(), as_double(of.out).data(), gf.size(), static_cast<size_t>(s.hidden));
      free_run.add_rows(gf.data(), as_double(o.out).data(), gf.size(), static_cast<size_t>(s.hidden));
      char what[500];
      const char *form = fm.fused ? "" : ", the shared slot by its own launches";
      std::snprintf(what, sizeof what, "%s decode TP1 rows %d (shape %d) ks %d%s: top-8 ids == reference", b.name.c_str(), rows, M, ks, form);
      expect(ids_equal(ids, o.ids, rows, s.topk), what);
      std::snprintf(what, sizeof what, "%s decode TP1 rows %d ks %d%s: out vs the reference from the device's h %s (from its own h: %s)", b.name.c_str(), rows,
                    ks, form, forced.text().c_str(), free_run.text().c_str());
      expect(forced.ok(), what);
      if (fm.fused && ks == 8) fused_h = hb, fused_out = got;
      if (!fm.fused) {
        size_t routed_n = 0, routed_off = 0, shared_n = 0, shared_off = 0, out_off = 0;
        for (int r = 0; r < rows; ++r) {
          for (int u = 0; u < rt.count; ++u)
            if (slot_has(rt, u, r)) {
              const size_t at = entry_of(rt, M, K, u, r) * HW;
              for (int i = 0; i < s.inter; ++i) ++routed_n, routed_off += hb[at + i] != fused_h[at + i];
            }
          const size_t at = entry_of(rt, M, K, kSharedSlot, r) * HW;
          for (int i = rt.shared_lo * 16; i < rt.shared_hi * 16; ++i) ++shared_n, shared_off += hb[at + i] != fused_h[at + i];
        }
        for (size_t i = 0; i < got.size(); ++i) out_off += got[i] != fused_out[i];
        std::snprintf(what, sizeof what, "%s decode TP1 rows %d ks %d: the routed h with the shared slot fused == by its own launches, %zu / %zu differ",
                      b.name.c_str(), rows, ks, routed_off, routed_n);
        expect(routed_n > 0 && routed_off == 0, what);
        std::printf("[INFO] %s decode TP1 rows %d ks %d: shared slot fused vs its own launches: %zu / %zu shared h and %zu / %zu out values differ\n",
                    b.name.c_str(), rows, ks, shared_off, shared_n, out_off, got.size());
      }
      if (fm.fused && ks == 1) {
        first = got;
        k::moe_decode(*d.q, s, rows, d.x, d.w, d.sc, nullptr, 0, d.out, ks, 0);
        const auto again = read16(*d.q, d.out, static_cast<size_t>(rows) * s.hidden);
        std::snprintf(what, sizeof what, "%s decode TP1 rows %d: run-to-run bit-identical", b.name.c_str(), rows);
        expect(again == first, what);
      }
    }
  }
  free_dev(f, d);
}

// ---- block checks: prefill rows (moe_rows), TP1 whole, and the TP2 halves in split mode -----------------------------
void test_rows(xenithium::Fabric &f, Bank &b, const std::vector<float> &x, int M) {
  const int R = static_cast<int>(x.size()) / b.H, H = b.H, I = b.I, E = b.E, K = b.K;
  const auto xb = bf_bits_of(x);
  char what[500];
  k::MoeShape s1{H, I, E, K, b.SI, 1, 0};
  s1.tp = true, s1.down_bf16 = true;  // moe_rows rounds each y_e to bf16
  s1.spans = k::moe_even_spans(I, 1);
  k::MoeRefOut o;
  k::moe_ref(s1, M, x.data(), b.ref, o);
  {  // TP1 whole
    Dev d = make_dev(f, b, 1, 0, xb, R);
    k::moe_rows(*d.q, d.s, M, d.x, d.w, d.rs, nullptr, 0, d.out, false);
    d.q->wait_and_throw();
    const std::vector<uint16_t> got = read16(*d.q, d.out, static_cast<size_t>(M) * H);
    // FP8 and g32 experts have no int8-activation form: moe_rows refuses a8 instead of running W8A16 under it (the
    // one-scale-per-row int8 experts' a8 is W8A8: test_rows_a8)
    bool a8_refused = b.i8;
    if (!b.i8) try {
        k::moe_rows(*d.q, d.s, M, d.x, d.w, d.rs, nullptr, 0, d.out, true);
      } catch (const std::invalid_argument &) {
        a8_refused = true;
      }
    const auto ids = read_back<int32_t>(*d.q, d.rs.ids, static_cast<size_t>(M) * K);
    k::moe_rows(*d.q, d.s, M, d.x, d.w, d.rs, nullptr, 0, d.out, false);
    const auto again = read16(*d.q, d.out, static_cast<size_t>(M) * H);
    Bound g;
    const auto gf = bf_floats(got);
    g.add_rows(gf.data(), as_double(o.out).data(), gf.size(), static_cast<size_t>(H));
    std::snprintf(what, sizeof what, "%s rows TP1 m %d: top-8 ids == reference", b.name.c_str(), M);
    expect(ids_equal(ids, o.ids, M, K), what);
    std::snprintf(what, sizeof what, "%s rows TP1 m %d: out %s", b.name.c_str(), M, g.text().c_str());
    expect(g.ok(), what);
    std::snprintf(what, sizeof what, "%s rows TP1 m %d: run-to-run bit-identical%s", b.name.c_str(), M, b.i8 ? "" : ", a8 refused");
    expect(again == got && a8_refused, what);
    free_dev(f, d);
    Dev db = make_dev(f, b, 1, 0, xb, R, true);
    k::moe_rows(*db.q, db.s, M, db.x, db.w, db.rs, nullptr, 0, db.out, false);
    db.q->wait_and_throw();
    std::snprintf(what, sizeof what, "%s rows TP1 m %d: the block kernels' out == the segment kernels' bit for bit", b.name.c_str(), M);
    expect(read16(*db.q, db.out, static_cast<size_t>(M) * H) == got, what);
    free_dev(f, db);
  }
  // TP2 halves: each card's fp32 sum of w x bf16(y_c) in split mode
  std::vector<float> part[2];
  bool ids_ok = true, blocks_equal = true;
  for (int c = 0; c < 2; ++c)
    for (const bool blocks : {false, true}) {
      Dev d = make_dev(f, b, 2, c, xb, R, blocks);
      k::MoeRowsWire rw;
      rw.split = true, rw.rows_max = R;
      k::moe_rows(*d.q, d.s, M, d.x, d.w, d.rs, &rw, 0, d.out, false);
      d.q->wait_and_throw();
      const auto p = read_back<float>(*d.q, d.rs.part, static_cast<size_t>(M) * H);
      if (blocks) blocks_equal &= std::memcmp(p.data(), part[c].data(), p.size() * sizeof(float)) == 0;
      else part[c] = p;
      ids_ok &= ids_equal(read_back<int32_t>(*d.q, d.rs.ids, static_cast<size_t>(M) * K), o.ids, M, K);
      free_dev(f, d);
    }
  std::snprintf(what, sizeof what, "%s rows TP2 m %d: each card's block-kernel sum == its segment-kernel sum bit for bit", b.name.c_str(), M);
  expect(blocks_equal, what);
  // The TP2 reference rounds each card's y_e half to bf16, as moe_rows does
  std::vector<double> pref(static_cast<size_t>(M) * H, 0.0);
  for (int r = 0; r < M; ++r)
    for (int j = 0; j < K; ++j) {
      const int e = o.ids[static_cast<size_t>(r) * K + j];
      const double wv = o.topw[static_cast<size_t>(r) * K + j];
      const auto &h = o.h.at({r, e});
      const k::MoeRefExpert *ex = b.ref.experts[static_cast<size_t>(e)];
      for (int c = 0; c < 2; ++c)
        for (int n = 0; n < H; ++n) {
          double yc = 0;
          for (int kk = c * I / 2; kk < (c + 1) * I / 2; ++kk) yc += static_cast<double>(h[static_cast<size_t>(kk)]) * ex->down[static_cast<size_t>(kk) * H + n];
          pref[static_cast<size_t>(r) * H + n] += wv * k::bf16_value(k::bf16_bits(static_cast<float>(yc)));
        }
    }
  Bound sum{.count_differ = false};
  std::vector<float> ps(pref.size());
  for (size_t i = 0; i < ps.size(); ++i) ps[i] = part[0][i] + part[1][i];
  sum.add_rows(ps.data(), pref.data(), ps.size(), static_cast<size_t>(H));
  std::snprintf(what, sizeof what, "%s rows TP2 m %d: top-8 ids == reference on both cards", b.name.c_str(), M);
  expect(ids_ok, what);
  std::snprintf(what, sizeof what, "%s rows TP2 m %d: card 0 + card 1 expert sums vs the TP2 reference (each half's y in bf16) %s", b.name.c_str(), M,
                sum.text().c_str());
  expect(sum.ok(), what);
}

// ---- the block list (MoeRowsScratch::blk, moe_rows_fp8_blk.cpp) against the segment kernels ------------------------------
// h and y of every (row, expert), read through sc.slot: an expert's list order changes from call to call.
struct RowsHy {
  std::vector<uint16_t> h, y;  // [row x topk + rank][inter_local], [..][hidden]
};
struct BitDiff {
  size_t n = 0, off = 0;
  int ulps = 0;  // the largest difference in bf16 steps
  double worst = 0;  // the largest difference over max(|a|, the row's rms)
};
BitDiff bit_diff(const std::vector<uint16_t> &a, const std::vector<uint16_t> &b, size_t row) {
  const auto ord = [](uint16_t v) { return v & 0x8000 ? -static_cast<int>(v & 0x7FFF) : static_cast<int>(v); };
  BitDiff d;
  d.n = a.size();
  for (size_t r0 = 0; r0 < a.size(); r0 += row) {
    if (std::equal(a.begin() + static_cast<std::ptrdiff_t>(r0), a.begin() + static_cast<std::ptrdiff_t>(r0 + row), b.begin() + static_cast<std::ptrdiff_t>(r0))) continue;
    double ss = 0;
    for (size_t i = r0; i < r0 + row; ++i) ss += static_cast<double>(k::bf16_value(a[i])) * k::bf16_value(a[i]);
    const double rms = std::sqrt(ss / static_cast<double>(row));
    for (size_t i = r0; i < r0 + row; ++i)
      if (a[i] != b[i]) {
        ++d.off;
        d.ulps = std::max(d.ulps, std::abs(ord(a[i]) - ord(b[i])));
        const double x = k::bf16_value(a[i]), y = k::bf16_value(b[i]);
        d.worst = std::max(d.worst, std::fabs(x - y) / std::max({std::fabs(x), rms, 1e-30}));
      }
  }
  return d;
}
// 300 rows, each a scaled copy of one of x's rows (a scale keeps the route), so that some experts get several full
// blocks and others a few rows; the first 5, 45, 70 and all of them. Each kernel pair runs twice, with the same bits.
// The two pairs round alike but for a few values in a million: 1 step in at most 10 of 4.9 million on a B70 (FP8; g32
// must be equal: its block kernels multiply h in the written order).
void test_rows_blocks(xenithium::Fabric &f, Bank &b, const std::vector<float> &x) {
  constexpr int kRows = 300;
  const int H = b.H, base = static_cast<int>(x.size()) / H;
  std::vector<float> xs(static_cast<size_t>(kRows) * H);
  for (int r = 0; r < kRows; ++r) {
    const int from = r < base ? r : r < 230 ? 0 : r < 270 ? 1 : r % base;
    for (int i = 0; i < H; ++i) xs[static_cast<size_t>(r) * H + i] = x[static_cast<size_t>(from) * H + i] * (1.f + static_cast<float>(r) / 256.f);
  }
  const auto xb = bf_bits_of(xs);
  for (const int cards : {1, 2})
    for (int c = 0; c < cards; ++c) {
      Dev d = make_dev(f, b, cards, c, xb, kRows);
      if (!k::moe_rows_fp8_blk_shape(d.s)) throw std::runtime_error("test_rows_blocks: shape");
      const size_t I = static_cast<size_t>(d.s.inter_local());
      k::MoeRowsScratch rb = d.rs;
      const auto z = k::moe_rows_sizes(d.s, kRows, b.router_n);
      rb.blk = static_cast<int32_t *>(f.alloc(0, z.blk * 4));
      rb.blk_n = static_cast<int32_t *>(f.alloc(0, 64));
      d.mem.push_back(rb.blk), d.mem.push_back(rb.blk_n);
      k::MoeRowsWire rw;
      rw.split = true, rw.rows_max = kRows;
      for (const int M : {5, 45, 70, kRows}) {
        const auto run = [&](const k::MoeRowsScratch &sc) {
          k::moe_rows(*d.q, d.s, M, d.x, d.w, sc, cards > 1 ? &rw : nullptr, 0, d.out, false);
          d.q->wait_and_throw();
          const size_t A = static_cast<size_t>(M) * b.K;
          const auto slot = read_back<int32_t>(*d.q, sc.slot, A);
          const auto h = read16(*d.q, sc.h, A * I), y = read16(*d.q, sc.y, A * H);
          RowsHy o{std::vector<uint16_t>(A * I), std::vector<uint16_t>(A * H)};
          for (size_t a = 0; a < A; ++a) {
            const size_t p = static_cast<size_t>(slot[a]);
            std::copy_n(h.begin() + static_cast<std::ptrdiff_t>(p * I), I, o.h.begin() + static_cast<std::ptrdiff_t>(a * I));
            std::copy_n(y.begin() + static_cast<std::ptrdiff_t>(p * H), H, o.y.begin() + static_cast<std::ptrdiff_t>(a * H));
          }
          return o;
        };
        const RowsHy s0 = run(d.rs), s1 = run(d.rs), b0 = run(rb), b1 = run(rb);
        const int nb = read_back<int32_t>(*d.q, rb.blk_n, 1)[0];
        const auto bl = read_back<int32_t>(*d.q, rb.blk, static_cast<size_t>(nb) * 4);
        int most = 0;
        for (int i = 0; i < nb; ++i) most = std::max(most, bl[static_cast<size_t>(i) * 4 + 2]);
        const BitDiff h = bit_diff(s0.h, b0.h, I), y = bit_diff(s0.y, b0.y, static_cast<size_t>(H));
        const size_t again = bit_diff(s0.h, s1.h, I).off + bit_diff(s0.y, s1.y, static_cast<size_t>(H)).off;
        const size_t bagain = bit_diff(b0.h, b1.h, I).off + bit_diff(b0.y, b1.y, static_cast<size_t>(H)).off;
        char what[500];
        std::snprintf(what, sizeof what,
                      "%s rows TP%d card %d m %d: %d blocks of up to %d rows vs the segment kernels: h %zu of %zu differ (%d ulps, %.1e), y %zu of %zu "
                      "(%d ulps, %.1e); run to run: segments %zu, blocks %zu",
                      b.name.c_str(), cards, c, M, nb, most, h.off, h.n, h.ulps, h.worst, y.off, y.n, y.ulps, y.worst, again, bagain);
        const auto close = [&b](const BitDiff &d) { return b.g32 || b.fp4 ? d.off == 0 : d.ulps <= 1 && d.off * 10000 <= d.n; };
        expect(close(h) && close(y) && again == 0 && bagain == 0, what);
      }
      free_dev(f, d);
    }
}

// ---- W8A8: the int8 experts under moe_rows' a8 (int8 activations) --------------------------------------------------
// One card, and a TP2 half in split mode: every segment's h against i8_gate_up_a8_ref, its y against i8_down_a8_ref
// fed the device's h. The references' sums are integers, so only sigmoid and a quantisation tie can differ: the block
// bound applies. One card also prints how far out moves from the W8A16 call's (information for the A / B on the cards).
void test_rows_a8(xenithium::Fabric &f, Bank &b, const std::vector<float> &x, int M) {
  const int R = static_cast<int>(x.size()) / b.H, H = b.H;
  const auto xb = bf_bits_of(x);
  char what[500];
  for (const auto &[cards, card] : std::vector<std::pair<int, int>>{{1, 0}, {2, 1}}) {
    Dev d = make_dev(f, b, cards, card, xb, R);
    const k::MoeShape &s = d.s;
    const int IC = s.inter_local();
    const k::I8ExpertLayout lay = layout_of(b, s.span());
    k::MoeRowsWire rw;
    rw.split = true, rw.rows_max = R;
    const k::MoeRowsWire *wire = cards > 1 ? &rw : nullptr;
    k::moe_rows(*d.q, s, M, d.x, d.w, d.rs, wire, 0, d.out, false);
    d.q->wait_and_throw();
    const auto out16 = bf_floats(read16(*d.q, d.out, static_cast<size_t>(M) * H));
    // The quantiser's own launch first (gate_up leaves the bf16 h the references read), then the gate_up that
    // quantises (MoeShape::w8a8_fused, the default): the same hq, hs, y and out, each buffer poisoned in between.
    const int NH = IC / 64;
    const size_t hq_n = d.h_rows * IC, hs_n = d.h_rows * NH, y_n = d.h_rows * H;
    k::MoeShape su = s;
    su.w8a8_fused = false;
    k::moe_rows(*d.q, su, M, d.x, d.w, d.rs, wire, 0, d.out, true);
    d.q->wait_and_throw();
    const int segs = read_back<int32_t>(*d.q, d.rs.seg_n, 1)[0];
    const auto seg = read_back<int32_t>(*d.q, d.rs.seg, static_cast<size_t>(segs) * 4);
    const auto row = read_back<int32_t>(*d.q, d.rs.row, d.h_rows);
    const auto h = bf_floats(read16(*d.q, d.rs.h, d.h_rows * IC));
    const auto y = bf_floats(read16(*d.q, d.rs.y, d.h_rows * H));
    const auto hq_u = read_back<int8_t>(*d.q, d.rs.hq, hq_n);
    const auto hs_u = read_back<uint32_t>(*d.q, d.rs.hs, hs_n);
    const auto y_u = read16(*d.q, d.rs.y, y_n);
    const size_t picks = static_cast<size_t>(M) * b.K;
    const auto slot_u = read_back<int32_t>(*d.q, d.rs.slot, picks);
    // the call's result: out (bf16) on one card, the card's fp32 part in split mode
    auto result = [&]() { return read_back<uint8_t>(*d.q, cards == 1 ? static_cast<const void *>(d.out) : d.rs.part, static_cast<size_t>(M) * H * (cards == 1 ? 2 : 4)); };
    const auto out_u = result();
    d.q->memset(d.rs.hq, kPoison, hq_n).wait(), d.q->memset(d.rs.hs, kPoison, hs_n * 4).wait(), d.q->memset(d.rs.y, kPoison, y_n * 2).wait();
    k::moe_rows(*d.q, s, M, d.x, d.w, d.rs, wire, 0, d.out, true);
    d.q->wait_and_throw();
    const auto hq_f = read_back<int8_t>(*d.q, d.rs.hq, hq_n);
    const auto hs_f = read_back<uint32_t>(*d.q, d.rs.hs, hs_n);
    const auto y_f = read16(*d.q, d.rs.y, y_n);
    const auto out_f = result();
    const auto slot_f = read_back<int32_t>(*d.q, d.rs.slot, picks);
    // each (row, expert) at its own list position in the two calls: an expert's list order changes from call to call
    size_t q_off = 0, s_off = 0, y_off = 0, zero_groups = 0, moved = 0;
    const size_t list_rows = picks;
    for (size_t p = 0; p < picks; ++p) {
      const size_t pu = static_cast<size_t>(slot_u[p]), pf = static_cast<size_t>(slot_f[p]);
      moved += pu != pf;
      q_off += !std::equal(hq_f.begin() + static_cast<std::ptrdiff_t>(pf * IC), hq_f.begin() + static_cast<std::ptrdiff_t>((pf + 1) * IC),
                           hq_u.begin() + static_cast<std::ptrdiff_t>(pu * IC));
      y_off += !std::equal(y_f.begin() + static_cast<std::ptrdiff_t>(pf * H), y_f.begin() + static_cast<std::ptrdiff_t>((pf + 1) * H),
                           y_u.begin() + static_cast<std::ptrdiff_t>(pu * H));
      for (int g = 0; g < NH; ++g) s_off += hs_f[pf * NH + g] != hs_u[pu * NH + g], zero_groups += hs_u[pu * NH + g] == 0u;
    }
    Bound bh, by;
    for (int i = 0; i < segs; ++i) {
      const int e = seg[static_cast<size_t>(i) * 4], p0 = seg[static_cast<size_t>(i) * 4 + 1], n = seg[static_cast<size_t>(i) * 4 + 2];
      std::vector<float> xs(static_cast<size_t>(n) * H);
      for (int j = 0; j < n; ++j)
        std::copy_n(x.begin() + static_cast<std::ptrdiff_t>(row[static_cast<size_t>(p0 + j)]) * H, H, xs.begin() + static_cast<std::ptrdiff_t>(j) * H);
      const k::I8GateUpRef gr = k::i8_gate_up_a8_ref(lay, b.src.at(e).view8(), xs.data(), n);
      const k::I8DownRef yr = k::i8_down_a8_ref(lay, b.src.at(e).view8(), h.data() + static_cast<size_t>(p0) * IC, n);
      bh.add_rows(h.data() + static_cast<size_t>(p0) * IC, as_double(gr.h).data(), gr.h.size(), static_cast<size_t>(IC));
      by.add_rows(y.data() + static_cast<size_t>(p0) * H, as_double(yr.y).data(), yr.y.size(), static_cast<size_t>(H));
    }
    const std::string tag = b.name + " rows W8A8 " + (cards == 1 ? std::string("TP1") : "TP2 card " + std::to_string(card)) + " m " + std::to_string(M);
    std::snprintf(what, sizeof what,
                  "%s (%d segments): gate_up with the h quantiser == the quantiser's launch: %zu / %zu list rows differ in hq, %zu in y, %zu scales differ "
                  "(%zu zero groups, %zu rows moved in the lists), out %s",
                  tag.c_str(), segs, q_off, list_rows, y_off, s_off, zero_groups, moved, out_f == out_u ? "equal" : "DIFFERS");
    expect(list_rows > 0 && q_off == 0 && y_off == 0 && s_off == 0 && out_f == out_u, what);
    std::snprintf(what, sizeof what, "%s (%d segments): h vs i8_gate_up_a8_ref %s", tag.c_str(), segs, bh.text().c_str());
    expect(segs > 0 && bh.ok(), what);
    std::snprintf(what, sizeof what, "%s: y vs i8_down_a8_ref from the device's h %s", tag.c_str(), by.text().c_str());
    expect(by.ok(), what);
    if (cards == 1) {
      const auto out8 = bf_floats(read16(*d.q, d.out, static_cast<size_t>(M) * H));
      double e2 = 0, r2 = 0;
      for (size_t i = 0; i < out8.size(); ++i) e2 += (out8[i] - out16[i]) * (out8[i] - out16[i]), r2 += out16[i] * out16[i];
      std::printf("[INFO] %s: out moves %.4f (relative L2) from the W8A16 call's\n", tag.c_str(), std::sqrt(e2 / std::max(r2, 1e-300)));
    }
    free_dev(f, d);
  }
}

// ---- row-count gate: a token's routed h and y part do not depend on what shares its launch ---------------------------
// Decode steps of every row count up to 64 (a step's rows are tokens 0 .. rows - 1; k split 8, and k split 1 at the
// shapes' edges), the edges again with the shared slot by its own launches, and moe_rows calls of 1 - 37 rows, on
// real-valued data: every (token, expert) h row and y part against the first launch that computed it. FP8's
// k order follows the k split (fp8_gate_up_ref), so its launches compare within one k split and within moe_rows; the
// int8 experts have one order, so all their launches compare together. y compares within decode (fp32) and within
// moe_rows (bf16). The step's out rows are printed, not gated: the shared expert and the combine are not this file's.
void test_row_invariance(xenithium::Fabric &f, Bank &b, const std::vector<float> &x) {
  const int R = static_cast<int>(x.size()) / b.H, H = b.H, I = b.I, K = b.K;
  Dev d = make_dev(f, b, 1, 0, bf_bits_of(x), R, false, {}, k::kStepRows64);
  const int HW = std::max(d.s.inter, d.s.shared_inter);
  struct Seen {
    std::vector<uint16_t> h;
    std::map<int, std::vector<uint32_t>> y;  // by kind: 0 decode (fp32 bits), 1 moe_rows (bf16 bits)
  };
  std::map<std::tuple<int, int, int>, Seen> seen;  // (order class, token, expert)
  size_t again = 0, h_off = 0, y_off = 0;
  auto note = [&](int cls, int kind, int tok, int e, const uint16_t *h, std::vector<uint32_t> y) {
    Seen &sn = seen[{cls, tok, e}];
    if (sn.h.empty()) sn.h.assign(h, h + I);
    else ++again, h_off += !std::equal(h, h + I, sn.h.begin());
    const auto [it, fresh] = sn.y.try_emplace(kind, std::move(y));
    if (!fresh) y_off += it->second != y;
  };
  std::map<std::pair<int, int>, std::vector<uint16_t>> out0;  // (k split, token) -> its out row
  size_t out_again = 0, out_off = 0;
  const std::vector<int> edges{1, 2, 4, 8, 13, 32, 33, 63, 64};
  std::vector<int> all(static_cast<size_t>(k::kStepRows64));
  std::iota(all.begin(), all.end(), 1);
  struct Form {
    int ks;
    bool fused;
    const std::vector<int> &rows;
  };
  for (const Form fm : {Form{1, true, edges}, Form{8, true, all}, Form{8, false, edges}})
    for (const int rows : fm.rows) {
      if (rows > R) continue;
      const int M = k::row_shape(rows), ks = fm.ks;
      k::MoeShape s = d.s;
      s.w8_fused = fm.fused;
      k::moe_decode(*d.q, s, rows, d.x, d.w, d.sc, nullptr, 0, d.out, ks, 0);
      d.q->wait_and_throw();
      k::MoeRoute rt;
      d.q->memcpy(&rt, d.sc.route, sizeof rt).wait();
      const auto hb = read16(*d.q, d.sc.h, k::moe_h_elems(s));
      const auto yb = read_back<uint32_t>(*d.q, d.sc.partial, k::moe_partial_elems(s));
      const auto ob = read16(*d.q, d.out, static_cast<size_t>(rows) * H);
      for (int u = 0; u < rt.count; ++u)
        for (int r = 0; r < rows; ++r)
          if (slot_has(rt, u, r)) {
            const size_t at = entry_of(rt, M, K, u, r);
            note(b.i8 ? 0 : ks, 0, r, rt.expert[u], hb.data() + at * HW, {yb.begin() + static_cast<std::ptrdiff_t>(at * H), yb.begin() + static_cast<std::ptrdiff_t>((at + 1) * H)});
          }
      if (!fm.fused) continue;  // out: the fused form's rows among themselves (test_decode counts the two forms' difference)
      for (int r = 0; r < rows; ++r) {
        const std::vector<uint16_t> o(ob.begin() + static_cast<std::ptrdiff_t>(r) * H, ob.begin() + static_cast<std::ptrdiff_t>(r + 1) * H);
        const auto [it, fresh] = out0.try_emplace({ks, r}, o);
        if (!fresh) ++out_again, out_off += it->second != o;
      }
    }
  const k::MoeShape &s = d.s;
  for (const int M : {1, 8, std::min(R, 37)}) {
    k::moe_rows(*d.q, s, M, d.x, d.w, d.rs, nullptr, 0, d.out, false);
    d.q->wait_and_throw();
    const int segs = read_back<int32_t>(*d.q, d.rs.seg_n, 1)[0];
    const auto seg = read_back<int32_t>(*d.q, d.rs.seg, static_cast<size_t>(segs) * 4);
    const auto row = read_back<int32_t>(*d.q, d.rs.row, d.h_rows);
    const auto hb = read16(*d.q, d.rs.h, d.h_rows * I);
    const auto yb = read16(*d.q, d.rs.y, d.h_rows * H);
    for (int i = 0; i < segs; ++i)
      for (int j = 0; j < seg[static_cast<size_t>(i) * 4 + 2]; ++j) {
        const size_t pos = static_cast<size_t>(seg[static_cast<size_t>(i) * 4 + 1] + j);
        note(b.i8 ? 0 : -1, 1, row[pos], seg[static_cast<size_t>(i) * 4], hb.data() + pos * I,
             {yb.begin() + static_cast<std::ptrdiff_t>(pos * H), yb.begin() + static_cast<std::ptrdiff_t>((pos + 1) * H)});
      }
  }
  free_dev(f, d);
  char what[500];
  std::snprintf(what, sizeof what, "%s row-count gate: %zu (token, expert) rows computed again in another step or call; %zu h rows and %zu y rows changed bits",
                b.name.c_str(), again, h_off, y_off);
  expect(again > 0 && h_off == 0 && y_off == 0, what);
  std::printf("[INFO] %s row-count gate: %zu of %zu decode out rows changed bits with the step's row count\n", b.name.c_str(), out_off, out_again);
}

std::vector<float> make_x(int H, int rows, uint32_t seed) {
  std::mt19937 rng(seed);
  std::normal_distribution<float> nd(0.f, 1.f);
  std::vector<float> x(static_cast<size_t>(rows) * H);
  for (auto &v : x) v = k::bf16_value(k::bf16_bits(nd(rng)));
  return x;
}
// The experts the first `rows` rows route to (the reference's routing), loaded into the bank.
void load_routed(Bank &b, const std::vector<float> &x, int rows) {
  k::MoeShape s{b.H, b.I, b.E, b.K, b.SI, 1, 0};
  k::MoeRefOut o;
  k::moe_route_ref(s, rows, x.data(), b.ref, o);
  std::set<int> want(o.ids.begin(), o.ids.end());
  for (const int e : want) b.ensure(e);
  std::printf("[INFO] %s: %zu experts routed by %d rows\n", b.name.c_str(), want.size(), rows);
}

// The host packer's layout and bytes against the definition, element by element (a few experts, both cards).
void test_pack(Bank &b) {
  const xenithium::util::CardSpans halves = k::moe_even_spans(b.I, 2);
  const k::Fp8ExpertLayout l2 = k::fp8_expert_layout(b.H, b.I, halves[0]);  // card 1's sections sit at the same offsets: the halves are alike
  bool ok = l2.stride % 1024 == 0 && l2.dn_codes == static_cast<size_t>(b.H) * b.I && l2.gu_scales == l2.dn_codes + static_cast<size_t>(b.H) * b.I / 2;
  std::vector<uint8_t> blob(l2.stride);
  const auto &[e, src] = *b.src.begin();
  for (int c = 0; c < 2 && ok; ++c) {
    k::fp8_pack_expert(k::fp8_expert_layout(b.H, b.I, halves[c]), src.view(), blob.data());
    const int IC = b.I / 2, TI = IC / 16, T = b.H / 16;
    for (int n = 0; n < IC && ok; n += 37)
      for (int kk = 0; kk < b.H; kk += 13) {
        const int t = n / 16, lane = n % 16, g = kk / 128, j = (kk % 128) / 16, kin = kk % 16;
        const size_t in = static_cast<size_t>(j) * 256 + (kin / 2) * 32 + lane * 2 + (kin & 1);
        ok &= blob[l2.gu_codes + (static_cast<size_t>(g) * 2 * TI + t) * 2048 + in] == src.g[static_cast<size_t>(c * IC + n) * b.H + kk];
        ok &= blob[l2.gu_codes + (static_cast<size_t>(g) * 2 * TI + TI + t) * 2048 + in] == src.u[static_cast<size_t>(c * IC + n) * b.H + kk];
      }
    for (int n = 0; n < b.H && ok; n += 41)
      for (int kk = 0; kk < IC; kk += 7) {
        const int t = n / 16, lane = n % 16, g = kk / 128, j = (kk % 128) / 16, kin = kk % 16;
        const size_t in = static_cast<size_t>(j) * 256 + (kin / 2) * 32 + lane * 2 + (kin & 1);
        ok &= blob[l2.dn_codes + (static_cast<size_t>(g) * T + t) * 2048 + in] == src.d[static_cast<size_t>(n) * b.I + c * IC + kk];
      }
    const auto *gs = reinterpret_cast<const float *>(blob.data() + l2.gu_scales);
    const auto *ds = reinterpret_cast<const float *>(blob.data() + l2.dn_scales);
    ok &= gs[3 * 4 + 1] == src.gs[static_cast<size_t>(c * 2 + 1) * 16 + 3] && gs[5 * 4 + 2 + 0] == src.us[static_cast<size_t>(c * 2) * 16 + 5];
    ok &= ds[1 * 16 + 9] == src.ds[static_cast<size_t>(9) * 4 + c * 2 + 1];
  }
  expect(ok, b.name + " packer: TP2 blob bytes and scales where the layout says (expert " + std::to_string(e) + ", both cards)");
}

void run_bank(xenithium::Fabric &f, Bank &b, int R, const std::vector<int> &dec, const std::vector<int> &rows_m, uint32_t seed) {
  const auto x = make_x(b.H, R, seed);
  load_routed(b, x, R);
  if (!b.i8 && !b.g32 && !b.fp4) test_pack(b);  // the other packers have host gates
  const bool rows_only = std::getenv("XEN_FP8_ROWS_ONLY") != nullptr;  // the prompt kernels' checks alone
  if (!rows_only) test_decode(f, b, x, dec);
  for (const int M : rows_m) test_rows(f, b, x, M);
  if (b.i8)
    for (const int M : rows_m) test_rows_a8(f, b, x, M);
  if (!b.i8) test_rows_blocks(f, b, x);
  if (!rows_only) test_row_invariance(f, b, x);
}

}  // namespace

int main() {
  try {
    const auto loader = xenithium::l0::Loader::open();
    xenithium::Fabric f(loader, std::vector<size_t>{0});
    {
      auto b = exact_bank(31u, DownData::window_dense);
      exact_kernel_gates(f, *b, DownData::window_dense, true);
    }
    {
      auto b = exact_bank(32u, DownData::all_codes_one_hot);
      exact_kernel_gates(f, *b, DownData::all_codes_one_hot, false);
    }
    {
      auto b = synthetic_bank(17u);
      run_bank(f, *b, 64, {1, 3, 4, 5, 8, 12, 16, 24, 32, 33, 63, 64}, {1, 8, 37}, 501u);
    }
    {
      auto b = exact_i8_bank(33u, false);
      exact_kernel_gates(f, *b, DownData::window_dense, true);
    }
    {
      auto b = synthetic_i8_bank(18u);
      run_bank(f, *b, 64, {1, 3, 4, 5, 8, 12, 16, 24, 32, 33, 63, 64}, {1, 8, 37}, 502u);
    }
    {
      auto b = exact_i8_bank(34u, true);
      exact_kernel_gates(f, *b, DownData::window_dense, true);
    }
    {
      auto b = synthetic_g32_bank(19u);
      run_bank(f, *b, 64, {1, 3, 4, 5, 8, 12, 16, 24, 32, 33, 63, 64}, {1, 8, 37}, 503u);
    }
    {
      auto b = exact_fp4_bank(35u);
      exact_kernel_gates(f, *b, DownData::window_dense, true);
    }
    {
      auto b = synthetic_fp4_bank(20u);
      run_bank(f, *b, 64, {1, 3, 4, 5, 8, 12, 16, 24, 32, 33, 63, 64}, {1, 8, 37}, 504u);
    }
    const char *env = std::getenv("XEN_FP8_CKPT");
    const char *home = std::getenv("HOME");
    const std::string dir = env ? env : std::string(home ? home : "") + "/models/qwen4-35b-a3b-fp8";
    if (std::getenv("XEN_FP8_SKIP_REAL") || !std::ifstream(dir + "/config.json").good()) {
      std::printf("[SKIP] real rows: XEN_FP8_SKIP_REAL set, or no checkpoint at %s\n", dir.c_str());
    } else {
      auto rd = std::make_shared<Reader>(dir);
      const char *pl = std::getenv("XEN_FP8_PREFIXES");
      std::string list = pl ? pl : "model.language_model.layers.20.mlp.,mtp.layers.0.mlp.";
      uint32_t seed = 900u;
      for (size_t at = 0; at < list.size();) {
        const size_t comma = list.find(',', at);
        const std::string mlp = list.substr(at, comma == std::string::npos ? std::string::npos : comma - at);
        at = comma == std::string::npos ? list.size() : comma + 1;
        auto b = real_bank(rd, mlp);
        run_bank(f, *b, 16, {1, 4, 8, 16}, {16}, seed++);
      }
    }
  } catch (const std::exception &e) {
    std::printf("[FAIL] exception: %s\n", e.what());
    return 1;
  }
  std::printf("%s: %d failure(s)\n", g_failures ? "FAILED" : "OK", g_failures);
  return g_failures ? 1 : 0;
}
