// Xenithium · gate moe-i8-host: the signed int8 routed experts' host side (kernels/moe/i8_experts.hpp, format "w8r1").
// Host only:
//   the quantiser   scale = max|row| / 127, codes round-to-nearest-even in [-127, 127], a zero row -> scale 0;
//   the TP blob     Qwen4-35B-A3B's size on two cards (1,583,104 bytes per card and expert, 15.10 GiB per card for its
//                   10,240 experts), every code and scale of both cards' blobs at the byte the layout names;
//   W8A16           the kernels' reference (i8_gate_up_ref, i8_down_ref) against a double reference on the fp32 weights
//                   the codes were quantised from;
//   W8A8            the int8-activation reference (i8_gate_up_a8_ref, i8_down_a8_ref) against W8A16 on a multi-row tile;
//   the decode grid the 8-bit decode launches' plain code (w8_step.hpp, also the FP8 experts'): the rows of a slot from
//                   its two mask words (rows 0-63), the grid at every shape, each 8-row block of a slot computed once;
//   the weight blocks  a routed slot of up to 8 rows streams its weights past L2, so each block must have one reader, and
//                   each prefetch must name the block read next; the walk over int8 and FP8 blobs is the references' bits;
//   W8A8 gate_up    the launch's items (a8_item): a work-group of the quantising form is one 64-column scale group of
//                   one (segment, half); its rule (a 16-column maximum per item, their maximum per group) gives the
//                   quantiser launch's codes and scales (i8_quantize_act), zero groups and ties included.
// The device kernels are held to these references by xenithium-test-moe-fp8 (GPU).
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "xenithium/kernels/moe/fp8_experts.hpp"
#include "xenithium/kernels/moe/i8_experts.hpp"
#include "xenithium/kernels/moe/w8_step.hpp"
#include "xenithium/kernels/pack.hpp"

namespace k = xenithium::kernels;

namespace {

int g_failures = 0;
void expect(bool ok, const std::string &what) {
  std::printf("[%s] %s\n", ok ? "PASS" : "FAIL", what.c_str());
  if (!ok) ++g_failures;
}

// One expert: fp32 weights (checkpoint orientation) and their int8 codes and scales.
struct Expert {
  int H, I;
  std::vector<float> wg, wu, wd;  // gate, up [I][H]; down [H][I]
  std::vector<int8_t> g, u, d;
  std::vector<float> gs, us, ds;
  k::I8ExpertSrc view() const { return {g.data(), u.data(), d.data(), gs.data(), us.data(), ds.data()}; }
};

Expert make_expert(int H, int I, uint32_t seed) {
  Expert e{H, I, {}, {}, {}, {}, {}, {}, {}, {}, {}};
  std::mt19937 rng(seed);
  std::normal_distribution<float> nd(0.f, 0.02f);
  const size_t n = static_cast<size_t>(H) * I;
  e.wg.resize(n), e.wu.resize(n), e.wd.resize(n);
  for (auto *w : {&e.wg, &e.wu, &e.wd})
    for (auto &v : *w) v = nd(rng);
  e.g.resize(n), e.u.resize(n), e.d.resize(n);
  e.gs.resize(static_cast<size_t>(I)), e.us.resize(static_cast<size_t>(I)), e.ds.resize(static_cast<size_t>(H));
  k::i8_quantize_rows(e.wg.data(), I, H, e.g.data(), e.gs.data());
  k::i8_quantize_rows(e.wu.data(), I, H, e.u.data(), e.us.data());
  k::i8_quantize_rows(e.wd.data(), H, I, e.d.data(), e.ds.data());
  return e;
}

std::vector<float> bf16_rows(int rows, int cols, uint32_t seed) {
  std::mt19937 rng(seed);
  std::normal_distribution<float> nd(0.f, 1.f);
  std::vector<float> x(static_cast<size_t>(rows) * cols);
  for (auto &v : x) v = k::bf16_value(k::bf16_bits(nd(rng)));
  return x;
}

double rel_l2(const std::vector<float> &got, const std::vector<double> &ref) {
  double e2 = 0, r2 = 0;
  for (size_t i = 0; i < ref.size(); ++i) e2 += (got[i] - ref[i]) * (got[i] - ref[i]), r2 += ref[i] * ref[i];
  return std::sqrt(e2 / std::max(r2, 1e-300));
}
std::vector<double> as_double(const std::vector<float> &v) { return {v.begin(), v.end()}; }

void test_quantiser() {
  const int rows = 4, cols = 6;
  // row 0: its largest magnitude is negative; row 1: ties at half a step; row 2: all zero; row 3: one value
  const std::vector<float> w = {0.5f, -1.27f, 0.01f,  0.f, 1.f,  -0.004f,
                                127.f, 0.5f,  1.5f,  2.5f, -0.5f, -1.5f,
                                0.f,  0.f,   0.f,   0.f,  0.f,  0.f,
                                0.f,  0.f,   3e-5f, 0.f,  0.f,  0.f};
  std::vector<int8_t> c(static_cast<size_t>(rows) * cols);
  std::vector<float> s(static_cast<size_t>(rows));
  double ref2 = 0;
  const double err2 = k::i8_quantize_rows(w.data(), rows, cols, c.data(), s.data(), &ref2);
  expect(s[0] == 1.27f / 127.0f && s[1] == 1.f && s[2] == 0.f && s[3] == 3e-5f / 127.0f, "quantiser: scale = max|row| / 127, 0 for a zero row");
  expect(c[1] == -127 && c[6] == 127 && c[20] == 127, "quantiser: the row's largest magnitude is code +-127");
  expect(c[7] == 0 && c[8] == 2 && c[9] == 2 && c[10] == 0 && c[11] == -2, "quantiser: ties round to the even code");
  bool zero = true, bounded = true;
  double sum2 = 0, e2 = 0;
  for (int r = 0; r < rows; ++r)
    for (int i = 0; i < cols; ++i) {
      const size_t at = static_cast<size_t>(r) * cols + i;
      if (r == 2) zero &= c[at] == 0;
      const double d = static_cast<double>(c[at]) * s[static_cast<size_t>(r)] - w[at];
      bounded &= c[at] >= -127 && std::fabs(d) <= 0.5 * s[static_cast<size_t>(r)] * (1 + 1e-6);
      sum2 += static_cast<double>(w[at]) * w[at], e2 += d * d;
    }
  expect(zero, "quantiser: a zero row has zero codes");
  expect(bounded, "quantiser: codes in [-127, 127], each value within half a step");
  expect(std::fabs(err2 - e2) <= 1e-12 * sum2 && std::fabs(ref2 - sum2) <= 1e-12 * sum2, "quantiser: returns the squared error and the squared norm");
}

// A code's byte in its 2048-byte block, the header's rule: call j = k / 16, byte (kin / 2) * 32 + lane * 2 + (kin & 1).
size_t in_block(int kk, int lane) {
  const int j = (kk % 128) / 16, kin = kk % 16;
  return static_cast<size_t>(j) * 256 + static_cast<size_t>(kin / 2) * 32 + static_cast<size_t>(lane) * 2 + static_cast<size_t>(kin & 1);
}

void test_layout_and_pack() {
  constexpr int kQ4Hidden = 2048, kQ4Inter = 512, kQ4Layers = 40, kQ4Experts = 256;
  const k::I8ExpertLayout q4 = k::i8_expert_layout(kQ4Hidden, kQ4Inter, {.start = 0, .len = kQ4Inter / 2});
  const double gib = static_cast<double>(q4.stride) * kQ4Layers * kQ4Experts / (1ull << 30);
  char what[200];
  std::snprintf(what, sizeof what, "layout: Qwen4-35B-A3B on two cards is %zu bytes per card and expert (want 1583104), %.2f GiB per card (want 15.10)",
                q4.stride, gib);
  expect(q4.stride == 1583104 && q4.bytes == q4.stride && std::fabs(gib - 15.10) < 0.005, what);
  bool refused = false;
  try {
    k::i8_expert_layout(2560, 640, {.start = 0, .len = 160});  // 160 columns per card
  } catch (const std::invalid_argument &) {
    refused = true;
  }
  expect(refused, "layout: a card slice that is not whole 128-column blocks is refused");

  const int H = 256, I = 512;
  const Expert e = make_expert(H, I, 7u);
  const k::I8ExpertLayout l = k::i8_expert_layout(H, I, {.start = 0, .len = I / 2});  // card 1's sections sit at the same offsets
  const int IC = I / 2, TI = IC / 16, T = H / 16;
  bool ok = l.stride % 1024 == 0;
  std::vector<uint8_t> blob(l.stride, 0xAA);
  for (int c = 0; c < 2; ++c) {
    k::i8_pack_expert(k::i8_expert_layout(H, I, {.start = c * IC, .len = IC}), e.view(), blob.data());
    for (int n = 0; n < IC; ++n)
      for (int kk = 0; kk < H; ++kk) {
        const size_t blk = static_cast<size_t>(kk / 128) * 2 * TI + static_cast<size_t>(n / 16), at = static_cast<size_t>(c * IC + n) * H + kk;
        ok &= static_cast<int8_t>(blob[l.gu_codes + blk * 2048 + in_block(kk, n % 16)]) == e.g[at];
        ok &= static_cast<int8_t>(blob[l.gu_codes + (blk + TI) * 2048 + in_block(kk, n % 16)]) == e.u[at];
      }
    for (int n = 0; n < H; ++n)
      for (int kk = 0; kk < IC; ++kk) {
        const size_t blk = static_cast<size_t>(kk / 128) * T + static_cast<size_t>(n / 16);
        ok &= static_cast<int8_t>(blob[l.dn_codes + blk * 2048 + in_block(kk, n % 16)]) == e.d[static_cast<size_t>(n) * I + c * IC + kk];
      }
    const auto *gus = reinterpret_cast<const float *>(blob.data() + l.gu_scales);
    const auto *dns = reinterpret_cast<const float *>(blob.data() + l.dn_scales);
    for (int n = 0; n < IC; ++n) ok &= gus[n] == e.gs[static_cast<size_t>(c * IC + n)] && gus[IC + n] == e.us[static_cast<size_t>(c * IC + n)];
    for (int n = 0; n < H; ++n) ok &= dns[n] == e.ds[static_cast<size_t>(n)];
    for (size_t i = l.bytes; i < l.stride; ++i) ok &= blob[i] == 0;
  }
  expect(ok, "packer: both cards' blobs hold every code and scale where the layout says, the padding zero");
}

// W8A16 against the fp32 weights, and W8A8 against W8A16, on `rows` rows of one expert on two cards.
void test_references() {
  const int H = 512, I = 256, rows = 8;
  const Expert e = make_expert(H, I, 11u);
  const int IC = I / 2;
  const std::vector<float> x = bf16_rows(rows, H, 12u);
  double worst_h = 0, worst_y = 0, worst_h8 = 0, worst_y8 = 0;
  for (int c = 0; c < 2; ++c) {
    const k::I8ExpertLayout l = k::i8_expert_layout(H, I, {.start = c * IC, .len = IC});
    // the double reference on the fp32 weights, with the kernels' rounding points (g, u, h in bf16)
    std::vector<double> h_ref(static_cast<size_t>(rows) * IC), y_ref(static_cast<size_t>(rows) * H);
    std::vector<float> h_fp(h_ref.size());
    for (int r = 0; r < rows; ++r) {
      for (int n = 0; n < IC; ++n) {
        double g = 0, u = 0;
        for (int kk = 0; kk < H; ++kk) {
          const size_t at = static_cast<size_t>(c * IC + n) * H + kk;
          g += static_cast<double>(x[static_cast<size_t>(r) * H + kk]) * e.wg[at], u += static_cast<double>(x[static_cast<size_t>(r) * H + kk]) * e.wu[at];
        }
        const float gb = k::bf16_value(k::bf16_bits(static_cast<float>(g))), ub = k::bf16_value(k::bf16_bits(static_cast<float>(u)));
        h_fp[static_cast<size_t>(r) * IC + n] = k::bf16_value(k::bf16_bits(gb / (1.f + std::exp(-gb)) * ub));
        h_ref[static_cast<size_t>(r) * IC + n] = h_fp[static_cast<size_t>(r) * IC + n];
      }
      for (int n = 0; n < H; ++n) {
        double y = 0;
        for (int kk = 0; kk < IC; ++kk) y += static_cast<double>(h_fp[static_cast<size_t>(r) * IC + kk]) * e.wd[static_cast<size_t>(n) * I + c * IC + kk];
        y_ref[static_cast<size_t>(r) * H + n] = y;
      }
    }
    const k::I8GateUpRef gu = k::i8_gate_up_ref(l, e.view(), x.data(), rows);
    const k::I8DownRef dn = k::i8_down_ref(l, e.view(), h_fp.data(), rows, false);
    worst_h = std::max(worst_h, rel_l2(gu.h, h_ref));
    worst_y = std::max(worst_y, rel_l2(dn.y, y_ref));
    // W8A8 against W8A16: the same codes, int8 activations; down from the W8A16 h (y in bf16 on both)
    const k::I8GateUpRef gu8 = k::i8_gate_up_a8_ref(l, e.view(), x.data(), rows);
    const k::I8DownRef dn16 = k::i8_down_ref(l, e.view(), gu.h.data(), rows, true);
    const k::I8DownRef dn8 = k::i8_down_a8_ref(l, e.view(), gu.h.data(), rows);
    worst_h8 = std::max(worst_h8, rel_l2(gu8.h, as_double(gu.h)));
    worst_y8 = std::max(worst_y8, rel_l2(dn8.y, as_double(dn16.y)));
  }
  // Uniform rounding of a normal row to 127 steps of its maximum leaves about 1 % of its norm; int8 activations the same
  // again per 128 / 64 values. The bounds are twice the measured errors (h 0.0126, y 0.0069; W8A8 h 0.0109, y 0.0108).
  constexpr double kW8A16HBound = 0.025, kW8A16YBound = 0.014, kW8A8HBound = 0.022, kW8A8YBound = 0.022;
  char what[240];
  std::snprintf(what, sizeof what, "W8A16 reference vs the fp32 weights: h rel L2 %.4f (bound %.3f), y %.4f (bound %.3f)", worst_h, kW8A16HBound, worst_y,
                kW8A16YBound);
  expect(worst_h <= kW8A16HBound && worst_y <= kW8A16YBound, what);
  std::snprintf(what, sizeof what, "W8A8 reference vs W8A16 on %d rows: h rel L2 %.4f (bound %.3f), y %.4f (bound %.3f)", rows, worst_h8, kW8A8HBound,
                worst_y8, kW8A8YBound);
  expect(worst_h8 <= kW8A8HBound && worst_y8 <= kW8A8YBound, what);
  expect(worst_h > 0 && worst_h8 > 0 && worst_y8 > 0, "the references differ from what they are compared with (the comparisons are not of a value with itself)");
}
// The decode launches' rows and grid (w8_step.hpp).
void test_step_grid() {
  namespace w8 = k::w8;
  std::mt19937 rng(31u);
  // mask_rows: the M rows after `skip`, ascending over both words, the tail repeating the last row
  bool rows_ok = true;
  auto check_mask = [&](uint32_t lo, uint32_t hi) {
    std::vector<int> want;
    for (int r = 0; r < 64; ++r)
      if (((r < 32 ? lo >> r : hi >> (r - 32)) & 1u) != 0u) want.push_back(r);
    for (int skip = 0; skip < static_cast<int>(want.size()); skip += w8::kR) {
      auto same = [&]<int M>() {
        int got[M];
        w8::mask_rows<M>(lo, hi, skip, got);
        for (int i = 0; i < M; ++i) rows_ok &= got[i] == want[std::min<size_t>(static_cast<size_t>(skip + i), want.size() - 1)];
      };
      same.template operator()<1>(), same.template operator()<2>(), same.template operator()<4>(), same.template operator()<8>();
    }
  };
  for (int r : {0, 31, 32, 33, 63}) check_mask(r < 32 ? 1u << r : 0u, r < 32 ? 0u : 1u << (r - 32));  // one row, either word
  check_mask(0x80000000u, 0x1u), check_mask(~0u, ~0u), check_mask(~0u, 0u), check_mask(0u, ~0u), check_mask(0xffu, 0xff000000u);
  for (int i = 0; i < 2000; ++i) {
    uint32_t lo = rng(), hi = rng();
    if (i % 3 == 0) lo &= rng() & rng(), hi &= rng() & rng();  // sparse slots (a slot has 2 rows on average)
    if ((lo | hi) != 0u) check_mask(lo, hi);
  }
  expect(rows_ok, "decode grid: a slot's rows from its two mask words, rows 0-63, at every block and row tier");

  // step_grid: the shared slot's rows lead; a slot's blocks are the grid's rows (<= 32 rows) or its own loop (64 rows)
  bool grid_ok = true;
  for (int shape : {4, 8, 16, 32, 64})
    for (int step_rows = 1; step_rows <= shape; ++step_rows)
      for (const bool shared : {false, true}) {
        const int live = step_rows * 8;
        const w8::StepGrid g = w8::step_grid(shape, step_rows, live, shared);
        grid_ok &= g.wide == (shape == 64) && g.shared_rows == (shared ? (step_rows + 7) / 8 : 0) && g.rows0() == g.shared_rows + live * g.slot_rows;
        // every 8-row block of a slot with c rows is computed by one work-group row, as the kernels walk them
        for (int c = 1; c <= step_rows; ++c) {
          std::vector<int> seen(static_cast<size_t>((c + 7) / 8), 0);
          for (int v = 0; v < g.slot_rows; ++v)
            for (int b = v % g.slot_rows; b * w8::kR < c; b += g.slot_rows) ++seen[static_cast<size_t>(b)];
          for (int n : seen) grid_ok &= n == 1;
        }
      }
  expect(grid_ok, "decode grid: shapes 4-64, steps of 1-64 rows: the shared rows lead, each block of a slot is computed once");
  expect(w8::step_grid(64, 64, 256, true).rows0() == 8 + 256 && w8::step_grid(32, 32, 256, true).rows0() == 4 + 256 * 4,
         "decode grid: the 64-row shape launches one grid row per slot (264 with the shared slot's 8), the 32-row shape four");
}

// The 2048-byte blocks the decode items read and prefetch (w8_step.hpp).
void test_block_walk() {
  namespace w8 = k::w8;
  // An item's walk: every block inside the section, each one the block named "next" by the one before it, -1 at the end.
  struct Walk {
    std::vector<int> readers;
    ptrdiff_t want = -1;
    bool first = true, ok = true;
    explicit Walk(size_t blocks) : readers(blocks, 0) {}
    void begin() { first = true; }
    void read(ptrdiff_t b, ptrdiff_t next) {
      ok &= (first || b == want) && b >= 0 && b < static_cast<ptrdiff_t>(readers.size());
      if (ok) ++readers[static_cast<size_t>(b)];
      want = next, first = false;
    }
    void end() { ok &= first || want == -1; }
    bool once() const { return ok && std::all_of(readers.begin(), readers.end(), [](int n) { return n == 1; }); }
  };
  bool gu_ok = true, dn_ok = true;
  for (int G : {4, 8, 16, 20})
    for (int TI : {8, 16, 32})
      for (int KS : {1, 2, 4, 8}) {
        Walk w(static_cast<size_t>(G) * 2 * TI);
        for (int j = 0; j < TI; ++j)
          for (int part = 0; part < KS; ++part) {
            const int g1 = (part + 1) * G / KS;
            gu_ok &= k::i8_part_begin(G, (part + 1) * (k::kI8Parts / KS)) == g1;  // both formats cut k at the same groups
            w.begin();
            for (int g = part * G / KS; g < g1; ++g)
              for (int up = 0; up < 2; ++up) w.read(w8::gu_block(TI, j, g, up), w8::gu_next(TI, j, g, up, g1));
            w.end();
          }
        gu_ok &= w.once();
      }
  for (int T : {8, 16, 128, 160})
    for (int CB : {1, 2, 4})
      for (int TW : {1, 2}) {
        Walk w(static_cast<size_t>(CB) * T);
        for (int t0 = 0; t0 < T; t0 += TW) {
          w.begin();
          for (int g = 0; g < CB; ++g)
            for (int tw = 0; tw < TW; ++tw) w.read(w8::dn_block(T, t0 + tw, g), w8::dn_next(T, t0, TW, g, tw, CB));
          w.end();
        }
        dn_ok &= w.once();
      }
  expect(gu_ok, "decode gate_up: each block of a single-use slot has one reader at every k split, and each prefetch names the block read next");
  expect(dn_ok, "decode down: the same with one and with two output tiles per item");
  expect(w8::single_use(1) && w8::single_use(8) && !w8::single_use(9), "decode: a slot of up to 8 rows (one block) streams its weights, a larger one reads them through L2");
  // Qwen4-35B-A3B has 128 down tiles: one row's 8 slots keep an item per tile, a step of 64 slots and more pairs them.
  expect(w8::dn_item_tiles(8, 128) == 1 && w8::dn_item_tiles(63, 128) == 1 && w8::dn_item_tiles(64, 128) == 2 && w8::dn_item_tiles(256, 128) == 2,
         "decode down: two tiles per item only while the launch keeps two items per hardware thread of a card");
}

// The decode launches' arithmetic over a packed blob, addressed as the kernels address it, against the references bit for
// bit: integer activations, codes of a few bits and power-of-two scales, so that every sum is exact in fp32.
template <typename Value>
float block_dot(const uint8_t *blk, const float *a, int lane, Value value) {
  float s = 0.f;
  for (int kk = 0; kk < 128; ++kk) s += a[kk] * value(blk[in_block(kk, lane)]);
  return s;
}
std::vector<float> small_ints(int n, std::mt19937 &rng) {
  std::vector<float> v(static_cast<size_t>(n));
  for (auto &x : v) x = static_cast<float>(static_cast<int>(rng() % 9u) - 4);
  return v;
}
std::vector<float> pow2_scales(size_t n, std::mt19937 &rng) {
  std::vector<float> v(n);
  for (auto &s : v) s = std::ldexp(1.f, -static_cast<int>(rng() % 3u) - 6);
  return v;
}

void test_blob_walk() {
  namespace w8 = k::w8;
  constexpr int H = 1024, I = 512, rows = 3, cards = 2, IC = I / cards, TI = IC / 16, T = H / 16, G = H / 128, CB = IC / 128, HB = H / 128;
  constexpr size_t n = static_cast<size_t>(H) * I;
  std::mt19937 rng(53u);
  const std::vector<float> x = small_ints(rows * H, rng), h = small_ints(rows * IC, rng);

  std::vector<int8_t> ig(n), iu(n), id(n);
  for (auto *w : {&ig, &iu, &id})
    for (auto &c : *w) c = static_cast<int8_t>(static_cast<int>(rng() % 255u) - 127);
  const std::vector<float> igs = pow2_scales(I, rng), ius = pow2_scales(I, rng), ids = pow2_scales(H, rng);
  const k::I8ExpertSrc isrc{ig.data(), iu.data(), id.data(), igs.data(), ius.data(), ids.data()};

  std::vector<uint8_t> fg(n), fu(n), fd(n);  // e4m3, exponents -2 .. 2
  for (auto *w : {&fg, &fu, &fd})
    for (auto &c : *w) c = static_cast<uint8_t>((rng() % 2u) << 7 | (5u + rng() % 5u) << 3 | rng() % 8u);
  const size_t blocks = static_cast<size_t>(I / 128) * HB;
  const std::vector<float> fgs = pow2_scales(blocks, rng), fus = pow2_scales(blocks, rng), fds = pow2_scales(blocks, rng);
  const k::Fp8ExpertSrc fsrc{fg.data(), fu.data(), fd.data(), fgs.data(), fus.data(), fds.data()};

  const auto i8 = [](uint8_t c) { return static_cast<float>(static_cast<int8_t>(c)); };
  const auto fp8 = [](uint8_t c) { return k::e4m3_value(c); };
  bool i8_ok = true, fp8_ok = true, exact = true;
  for (int card = 0; card < cards; ++card) {
    const k::I8ExpertLayout il = k::i8_expert_layout(H, I, {.start = card * IC, .len = IC});
    const k::Fp8ExpertLayout fl = k::fp8_expert_layout(H, I, {.start = card * IC, .len = IC});
    std::vector<uint8_t> ib(il.stride), fb(fl.stride);
    k::i8_pack_expert(il, isrc, ib.data());
    k::fp8_pack_expert(fl, fsrc, fb.data());
    const auto *igu = reinterpret_cast<const float *>(ib.data() + il.gu_scales), *idn = reinterpret_cast<const float *>(ib.data() + il.dn_scales);
    const auto *fgu = reinterpret_cast<const float *>(fb.data() + fl.gu_scales), *fdn = reinterpret_cast<const float *>(fb.data() + fl.dn_scales);
    const k::I8GateUpRef iref = k::i8_gate_up_ref(il, isrc, x.data(), rows);
    const k::I8DownRef idref = k::i8_down_ref(il, isrc, h.data(), rows, false);
    const k::Fp8DownRef fdref = k::fp8_down_ref(fl, fsrc, h.data(), rows, false);
    exact &= iref.order_free && idref.order_free && fdref.order_free;
    for (int KS : {1, 2, 4, 8}) {
      const k::Fp8GateUpRef fref = k::fp8_gate_up_ref(fl, fsrc, x.data(), rows, KS);
      exact &= fref.order_free;
      for (int r = 0; r < rows; ++r)
        for (int c = 0; c < IC; ++c) {
          const int j = c / 16, lane = c % 16, cb = c / 128;
          float is[2] = {0.f, 0.f}, fs[2] = {0.f, 0.f};
          for (int part = 0; part < KS; ++part)
            for (int g = part * G / KS; g < (part + 1) * G / KS; ++g)
              for (int up = 0; up < 2; ++up) {
                const size_t at = static_cast<size_t>(w8::gu_block(TI, j, g, up)) * k::kFp8TileBytes;
                const float *a = x.data() + static_cast<size_t>(r) * H + g * 128;
                is[up] += block_dot(ib.data() + il.gu_codes + at, a, lane, i8);
                fs[up] += block_dot(fb.data() + fl.gu_codes + at, a, lane, fp8) * fgu[g * 2 * CB + up * CB + cb];
              }
          const size_t o = static_cast<size_t>(r) * IC + c;
          i8_ok &= is[0] * igu[c] == iref.g[o] && is[1] * igu[IC + c] == iref.u[o];
          fp8_ok &= fs[0] == fref.g[o] && fs[1] == fref.u[o];
        }
    }
    for (int TW : {1, 2})
      for (int r = 0; r < rows; ++r)
        for (int t0 = 0; t0 < T; t0 += TW)
          for (int tw = 0; tw < TW; ++tw)
            for (int lane = 0; lane < 16; ++lane) {
              const int c = (t0 + tw) * 16 + lane, cb = t0 * 16 / 128;  // the item's first tile names the FP8 scale block
              float is = 0.f, fs = 0.f;
              for (int g = 0; g < CB; ++g) {
                const size_t at = static_cast<size_t>(w8::dn_block(T, t0 + tw, g)) * k::kFp8TileBytes;
                const float *a = h.data() + static_cast<size_t>(r) * IC + g * 128;
                is += block_dot(ib.data() + il.dn_codes + at, a, lane, i8);
                fs += block_dot(fb.data() + fl.dn_codes + at, a, lane, fp8) * fdn[g * HB + cb];
              }
              const size_t o = static_cast<size_t>(r) * H + c;
              i8_ok &= is * idn[c] == idref.y[o];
              fp8_ok &= fs == fdref.y[o];
            }
  }
  expect(exact, "blob walk: every sum is exact in any order (the comparisons below are bit for bit)");
  expect(i8_ok, "blob walk, int8: gate, up (k splits 1-8) and down (1 and 2 tiles per item) at the kernels' block numbers are the reference's bits");
  expect(fp8_ok, "blob walk, FP8: the same");
}

// The W8A8 gate_up's items and the quantising form's rule.
void test_a8_quant() {
  namespace w8 = k::w8;
  bool items_ok = true;
  for (int TI : {8, 16, 32}) {
    const int segs = 3;
    std::vector<int> seen(static_cast<size_t>(segs) * 2 * TI, 0);
    for (size_t gid = 0; gid < seen.size(); ++gid) {
      const w8::A8Item it = w8::a8_item(gid, TI), first = w8::a8_item(gid / w8::kA8QuantTiles * w8::kA8QuantTiles, TI);
      items_ok &= it.seg == first.seg && it.half == first.half && it.tile / w8::kA8QuantTiles == first.tile / w8::kA8QuantTiles &&
                  it.tile == first.tile + static_cast<int>(gid % w8::kA8QuantTiles);
      ++seen[(static_cast<size_t>(it.seg) * 2 + it.half) * TI + it.tile];
    }
    for (int n : seen) items_ok &= n == 1;
  }
  expect(items_ok, "W8A8 gate_up: a work-group of four items is one 64-column group of one (segment, half); every tile once");

  // The rule: an item has 16 columns of a row; the group's maximum is the maximum of its four items' maxima.
  const int rows = 6, cols = 256, G = k::kI8HGroup, T = w8::kW;
  std::vector<float> h = bf16_rows(rows, cols, 41u);
  for (int i = 0; i < G; ++i) h[static_cast<size_t>(1) * cols + G + i] = 0.f;  // row 1, group 1: zeros
  for (int i = 0; i < G; ++i) h[static_cast<size_t>(2) * cols + i] = i == 37 ? -127.f : 0.5f * static_cast<float>(i % 9);  // ties (inv = 1)
  for (int g = 0; g < 4; ++g) h[static_cast<size_t>(3) * cols + g * G + g * T + 5] = 50.f;  // the maximum in each of the four items
  std::vector<int8_t> want(h.size()), got(h.size());
  std::vector<float> want_s(static_cast<size_t>(rows) * (cols / G)), got_s(want_s.size(), -1.f);
  k::i8_quantize_act(h.data(), rows, cols, G, want.data(), want_s.data());
  for (int r = 0; r < rows; ++r)
    for (int g = 0; g < cols / G; ++g) {
      float am[w8::kA8QuantTiles], amax = 0.f;
      for (int t = 0; t < w8::kA8QuantTiles; ++t) {
        am[t] = 0.f;
        for (int i = 0; i < T; ++i) am[t] = std::max(am[t], std::fabs(h[static_cast<size_t>(r) * cols + g * G + t * T + i]));
      }
      for (float a : am) amax = std::max(amax, a);
      const float inv = amax > 0.f ? 127.f / amax : 0.f;
      for (int i = 0; i < G; ++i)
        got[static_cast<size_t>(r) * cols + g * G + i] =
            static_cast<int8_t>(std::clamp(std::nearbyint(h[static_cast<size_t>(r) * cols + g * G + i] * inv), -127.f, 127.f));
      got_s[static_cast<size_t>(r) * (cols / G) + g] = amax > 0.f ? amax / 127.f : 0.f;
    }
  expect(got == want && got_s == want_s, "W8A8 gate_up: the per-item maxima give the quantiser's codes and scales");
  const int8_t *t2 = want.data() + static_cast<size_t>(2) * cols;
  expect(want_s[static_cast<size_t>(1) * (cols / G) + 1] == 0.f && want[static_cast<size_t>(1) * cols + G + 3] == 0 && t2[1] == 0 && t2[3] == 2 && t2[5] == 2 &&
             t2[7] == 4 && t2[37] == -127,
         "W8A8 gate_up: a zero group has scale 0 and codes 0; ties round to the even code");
}

}  // namespace

int main() {
  test_quantiser();
  test_layout_and_pack();
  test_references();
  test_step_grid();
  test_block_walk();
  test_blob_walk();
  test_a8_quant();
  std::printf("%s: %d failure(s)\n", g_failures ? "FAILED" : "OK", g_failures);
  return g_failures ? 1 : 0;
}
