// Inkling 2 Mini's host reference (kernels/moe/inkling2_ref.hpp): the native NVFP4 and Q8_0 blocks at hand-indexed
// nibbles and scales, SiTU, Basalt's clip, the short convolutions, relative attention with a sink, the router's tie
// break, the 48-visit walk, and a tiny random model whose rows do not depend on the call that carries them (single
// rows, verify windows, one prompt chunk) and that rolls back by position. Host only.
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#include "xenithium/arch/inkling2/walk.hpp"
#include "xenithium/kernels/attention/inkling2_split.hpp"
#include "xenithium/kernels/moe/inkling2_ref.hpp"

using namespace xenithium::kernels;
namespace walkns = xenithium::arch::inkling2;

namespace {

int failures = 0;

void check(bool ok, const char *what) {
  if (!ok) {
    std::printf("[FAIL] %s\n", what);
    ++failures;
  }
}
void near(double got, double want, double tol, const char *what) {
  if (!(std::fabs(got - want) <= tol)) {
    std::printf("[FAIL] %s: got %.9g, want %.9g\n", what, got, want);
    ++failures;
  }
}

void test_graph_attention_splits() {
  // A graph recorded at position 0 runs across split boundaries, wraps the sliding window, then reuses
  // earlier positions after a partial acceptance. The split order for each row must match eager T=1.
  for (bool global : {false, true}) {
    for (int piece_keys : {kI2DecodePieceKeys, kI2AttnSplitKeys}) {
      const int grid = i2_attn_split(16640, 1024, global, piece_keys).count;
      for (int pos : {0, 29, 30, 508, 510, 1019, 16378, 16379, 1021, 509}) {
        for (int r = 0; r < 8; ++r) {
          const int end = pos + r + 1;
          const int first = global ? 0 : std::max(0, end - 1024);
          const auto row = i2_attn_split(end, 1024, global, piece_keys);
          check(row.count <= grid && row.count == std::min(32, (end - first + piece_keys - 1) / piece_keys),
                "replay has enough pieces for actual position");
          check(row.begin(0) == first && row.end == end, "replay excludes future and expired keys");
          check(row.begin(row.count - 1) < end && row.begin(row.count) >= end, "every active piece covers live keys");
        }
      }
    }
  }
}

void test_formats() {
  const float mag[16] = {0.f, 0.5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f, -0.f, -0.5f, -1.f, -1.5f, -2.f, -3.f, -4.f, -6.f};
  for (int c = 0; c < 16; ++c) check(i2_e2m1(static_cast<uint8_t>(c)) == mag[c], "E2M1 code value");
  check(std::signbit(i2_e2m1(8)), "E2M1 code 8 is -0");
  check(i2_ue4m3(0x00) == 0.f, "E4M3 0x00 = 0");
  check(i2_ue4m3(0x01) == 0x1p-9f, "E4M3 0x01 = 2^-9 (subnormal)");
  check(i2_ue4m3(0x08) == 0x1p-6f, "E4M3 0x08 = 2^-6 (the least normal)");
  check(i2_ue4m3(0x30) == 0.5f, "E4M3 0x30 = 0.5");
  check(i2_ue4m3(0x38) == 1.f, "E4M3 0x38 = 1");
  check(i2_ue4m3(0x3C) == 1.5f, "E4M3 0x3C = 1.5");
  check(i2_ue4m3(0x40) == 2.f, "E4M3 0x40 = 2");
  check(i2_ue4m3(0x7E) == 448.f, "E4M3 0x7E = 448 (the largest)");
  check(i2_fp16(0x3C00) == 1.f && i2_fp16(0xC000) == -2.f && i2_fp16(0x0001) == 0x1p-24f, "FP16 to float");
  check(i2_to_fp16(1.f) == 0x3C00 && i2_to_fp16(0.1f) == 0x2E66 && i2_to_fp16(65504.f) == 0x7BFF && i2_to_fp16(0x1p-24f) == 0x0001 &&
            i2_to_fp16(0x1p-25f) == 0x0000 && i2_to_fp16(65520.f) == 0x7C00 && i2_to_fp16(-2.f) == 0xC000,
        "float to FP16 (round to nearest even)");
  check(i2_bf16(0x3FC0) == 1.5f, "BF16 0x3FC0 = 1.5");
}

// One 64-value block: scales 1, 2, 0, 0.5 for the four groups of 16; five code bytes set, the rest zero.
void test_nvfp4() {
  uint8_t block[36] = {};
  block[0] = 0x38, block[1] = 0x40, block[2] = 0x00, block[3] = 0x30;
  block[4 + 0] = 0x21;       // group 0, j 0: coordinate 0 = code 1 (0.5), coordinate 8 = code 2 (1)
  block[4 + 7] = 0xF7;       // group 0, j 7: coordinate 7 = code 7 (6), coordinate 15 = code 15 (-6)
  block[4 + 8 + 3] = 0x9D;   // group 1, j 3: coordinate 19 = code 13 (-3), coordinate 27 = code 9 (-0.5); scale 2
  block[4 + 16 + 0] = 0x77;  // group 2, j 0: coordinates 32 and 40 = code 7 (6); scale 0
  block[4 + 24 + 5] = 0x4E;  // group 3, j 5: coordinate 53 = code 14 (-4), coordinate 61 = code 4 (2); scale 0.5
  float want[64] = {};
  want[0] = 0.5f, want[8] = 1.f, want[7] = 6.f, want[15] = -6.f, want[19] = -6.f, want[27] = -1.f, want[53] = -2.f, want[61] = 1.f;
  float got[64];
  i2_nvfp4_decode_row(block, 64, got);
  for (int i = 0; i < 64; ++i) check(got[i] == want[i], "NVFP4 block decode, coordinate by coordinate");
  check(i2_nvfp4_row_bytes(2304) == 1296 && i2_nvfp4_row_bytes(1152) == 648, "NVFP4 row bytes");

  // y = outer x (row . x): two rows (the block, then the block with the first scale doubled), x[i] = i + 1
  uint8_t rows[72];
  std::memcpy(rows, block, 36);
  std::memcpy(rows + 36, block, 36);
  rows[36] = 0x40;
  float x[64], y[2];
  for (int i = 0; i < 64; ++i) x[i] = static_cast<float>(i + 1);
  i2_nvfp4_gemv(rows, 2, 64, 0.25f, x, y);
  // 0.5*1 + 1*9 + 6*8 - 6*16 - 6*20 - 1*28 - 2*54 + 1*62 = -232.5; group 0 alone = -38.5
  near(y[0], 0.25 * -232.5, 0, "NVFP4 product with the outer scale");
  near(y[1], 0.25 * (-232.5 - 38.5), 0, "NVFP4 product, a doubled group scale");

  const I2ExpertLayout l40 = i2_expert_layout(kI2TypeNvfp4, kI2TypeNvfp4, 2304, 1152), l8 = i2_expert_layout(kI2TypeQ8_0, kI2TypeQ8_0, 2304, 1152);
  check(l40.bytes == 4478992 && l40.tail_off == l40.bytes - 16 && l40.up_off == 1152u * 1296u && l40.down_off == 2u * 1152u * 1296u,
        "NVFP4 expert blob layout");
  check(l8.bytes == 8460288 && l8.tail_off == l8.bytes, "Q8_0 expert blob layout");
}

void test_q8_0() {
  uint8_t block[34] = {};
  block[0] = 0x00, block[1] = 0x38;  // FP16 0x3800 = 0.5
  block[2 + 0] = 127, block[2 + 1] = 0x80, block[2 + 31] = 0xFF;
  float got[32];
  i2_q8_0_decode_row(block, 32, got);
  for (int i = 0; i < 32; ++i) check(got[i] == (i == 0 ? 63.5f : i == 1 ? -64.f : i == 31 ? -0.5f : 0.f), "Q8_0 block decode");
  float x[32], y[1];
  for (int i = 0; i < 32; ++i) x[i] = static_cast<float>(i + 1);
  i2_q8_0_gemv(block, 1, 32, x, y);
  near(y[0], 63.5 - 128.0 - 16.0, 0, "Q8_0 product");
  check(i2_q8_0_row_bytes(2304) == 2448, "Q8_0 row bytes");

  float w[64] = {};
  w[32] = 2.54f, w[33] = -1.27f, w[34] = 0.01f;  // block 0 all zero; block 1: d = 2.54 / 127
  uint8_t q[68];
  std::memset(q, 0xAA, sizeof q);
  i2_q8_0_quantize_row(w, 64, q);
  bool zero = true;
  for (int i = 0; i < 34; ++i) zero = zero && q[i] == 0;
  check(zero, "Q8_0 quantiser: a zero block stores zeros");
  uint16_t d;
  std::memcpy(&d, q + 34, 2);
  check(d == 0x251F, "Q8_0 quantiser: the FP16 scale");
  check(static_cast<int8_t>(q[36]) == 127 && static_cast<int8_t>(q[37]) == -64 && static_cast<int8_t>(q[38]) == 1 && q[39] == 0,
        "Q8_0 quantiser: codes, halves away from zero");
}

void test_situ_clip_softcap() {
  near(i2_situ(1.f, 2.f), 1.4293511315552199, 2e-6, "SiTU(1, 2)");
  near(i2_situ(-3.f, -40.f), 2.776295519113946, 4e-6, "SiTU(-3, -40)");
  near(i2_situ(0.f, 7.f), 0.0, 0, "SiTU(0, u) = 0");
  near(i2_situ(100.f, 1000.f), 100.0, 1e-4, "SiTU saturates at 4 x 25");
  near(i2_situ(2.f, 3.f, 1e9f, 1e9f), 2.0 * 3.0 / (1.0 + std::exp(-2.0)), 1e-5, "SiTU without caps = g sigmoid(g) u");

  float z[2] = {3.f, 4.f};
  i2_clip(z, 2, 10.f);
  check(z[0] == 3.f && z[1] == 4.f, "clip below the threshold keeps z");
  i2_clip(z, 2, 2.5f);
  near(z[0], 3.0 * 2.5 / (5.0 + 1e-6), 1e-6, "clip above the threshold");
  near(z[1], 4.0 * 2.5 / (5.0 + 1e-6), 1e-6, "clip above the threshold");

  float r[4] = {1.f, -1.f, 1.f, -1.f}, wn[4] = {2.f, 2.f, 0.5f, 1.f}, o[4];
  i2_norm(r, wn, 4, 1e-6f, o);
  near(o[0], 2.0 / std::sqrt(1.0 + 1e-6), 1e-6, "weighted RMS norm");
  near(o[2], 0.5 / std::sqrt(1.0 + 1e-6), 1e-6, "weighted RMS norm");

  float l[3] = {0.f, 30.f, -3000.f};
  i2_softcap(l, 3, 30.f);
  near(l[0], 0.0, 0, "softcap(0)");
  near(l[1], 30.0 * std::tanh(1.0), 1e-5, "softcap(30)");
  near(l[2], -30.0, 1e-5, "softcap saturates");
}

// C(x)[p, c] = (x[p, c] + sum_j (w[c, 3 - j] + a[p, g, j]) x[p - j, c]) / s over positions 0 .. 4, by direct indexing.
void test_shortconv() {
  const int C = 4, HD = 2, P = 5;
  const float x[P][C] = {{1.f, -2.f, 0.5f, 3.f}, {0.25f, 1.f, -1.f, 2.f}, {-3.f, 0.5f, 2.f, 1.f}, {2.f, 2.f, -0.5f, -1.f}, {1.5f, -1.f, 1.f, 0.f}};
  const float w[C][4] = {{0.1f, -0.2f, 0.3f, 0.4f}, {-0.5f, 0.25f, 0.f, 1.f}, {0.7f, 0.1f, -0.3f, 0.2f}, {0.f, 0.f, 1.f, -1.f}};
  const float a[P][2][4] = {{{0.1f, 0.2f, 0.3f, 0.4f}, {-0.1f, 0.f, 0.1f, 0.2f}},
                            {{0.5f, -0.5f, 0.25f, 0.f}, {1.f, 0.f, 0.f, -1.f}},
                            {{0.f, 0.f, 0.f, 0.f}, {0.3f, 0.3f, 0.3f, 0.3f}},
                            {{-1.f, 0.5f, 0.f, 0.25f}, {0.2f, -0.2f, 0.2f, -0.2f}},
                            {{0.05f, 0.1f, 0.15f, 0.2f}, {0.f, 1.f, 0.f, 1.f}}};
  for (int dynamic = 0; dynamic < 2; ++dynamic)
    for (int p = 0; p < P; ++p) {
      const float *hist[kI2Conv];
      for (int j = 0; j < kI2Conv; ++j) hist[j] = p - j >= 0 ? x[p - j] : nullptr;
      float y[C];
      i2_shortconv(hist, &w[0][0], dynamic ? &a[p][0][0] : nullptr, C, HD, y);
      for (int c = 0; c < C; ++c) {
        double acc = x[p][c];
        for (int j = 0; j < 4; ++j) {
          const double xin = p - j >= 0 ? x[p - j][c] : 0.0;
          acc += (static_cast<double>(w[c][3 - j]) + (dynamic ? a[p][c / HD][j] : 0.0)) * xin;
        }
        near(y[c], acc / (dynamic ? 3.0 : std::sqrt(5.0)), 2e-6, dynamic ? "dynamic short convolution" : "fixed short convolution");
      }
    }
}

// One query head, one key/value head of 2, two keys. q . k0 / sqrt(2) = ln 3, q . k1 = 0; table = [ln 2, ln 4];
// sink = ln 2. Weights at position 1: key 0 (distance 1) = 3 x 4 = 12, key 1 (distance 0) = 2, sink 2.
void test_attention() {
  const float ln2 = std::log(2.f), ln3 = std::log(3.f);
  const float q[2] = {std::sqrt(2.f) * ln3, 0.f}, r[1] = {1.f}, sink[1] = {ln2}, table[2] = {ln2, 2.f * ln2};
  uint16_t k[4] = {i2_to_fp16(1.f), i2_to_fp16(0.f), i2_to_fp16(0.f), i2_to_fp16(1.f)};
  uint16_t v[4] = {i2_to_fp16(2.f), i2_to_fp16(4.f), i2_to_fp16(-2.f), i2_to_fp16(8.f)};
  I2AttnRow a;
  a.q = q, a.r = r, a.sink = sink, a.rel_table = table, a.k_cache = k, a.v_cache = v, a.cap = 2, a.pos = 1;
  a.Hq = 1, a.Hkv = 1, a.D = 2, a.R = 1, a.rel = 2;
  float out[2];
  i2_attention_row(a, out);
  near(out[0], (12.0 * 2 + 2.0 * -2) / 16.0, 2e-6, "attention with a sink");
  near(out[1], (12.0 * 4 + 2.0 * 8) / 16.0, 2e-6, "attention with a sink");
  const float gate[2] = {0.f, 40.f};
  a.gate = gate;
  i2_attention_row(a, out);
  near(out[0], 1.25 * 0.5, 2e-6, "the sigmoid output gate");
  near(out[1], 4.0, 2e-6, "the sigmoid output gate");
  a.gate = nullptr;
  a.rel = 1;  // distance 1 is outside the table: key 0 weighs 3
  i2_attention_row(a, out);
  near(out[0], (3.0 * 2 + 2.0 * -2) / 7.0, 2e-6, "no relative bias beyond the table");
  near(out[1], 4.0, 2e-6, "no relative bias beyond the table");
  a.rel = 2;
  a.window = 1;  // key 1 only: 2 of 4
  i2_attention_row(a, out);
  near(out[0], -1.0, 2e-6, "the window drops key 0");
  near(out[1], 4.0, 2e-6, "the window drops key 0");
  a.window = 0;
  a.pos = 0;  // position 0: key 0 at distance 0 = 3 x 2 = 6, sink 2
  i2_attention_row(a, out);
  near(out[0], 6.0 * 2 / 8.0, 2e-6, "causal: position 0 reads key 0 only");
  near(out[1], 6.0 * 4 / 8.0, 2e-6, "causal: position 0 reads key 0 only");
}

void test_router() {
  // s = [0.5, 0.5, sigmoid(2), 0.5]; the bias pushes expert 2 below the others
  const float router[4] = {0.f, 0.f, 1.f, 0.f}, x[1] = {2.f};
  float bias[4] = {0.f, 0.f, -1.f, 0.f};
  int32_t ids[2];
  float w[2];
  i2_route(x, router, bias, 4, 1, 2, 8.f, ids, w);
  check(ids[0] == 0 && ids[1] == 1, "router: a tie goes to the lower id");
  near(w[0], 4.0, 1e-6, "router: w = 8 s / sum");
  near(w[1], 4.0, 1e-6, "router: w = 8 s / sum");
  bias[3] = 0.25f, bias[2] = 0.f;
  i2_route(x, router, bias, 4, 1, 2, 8.f, ids, w);
  const double s2 = 1.0 / (1.0 + std::exp(-2.0));
  check(ids[0] == 2 && ids[1] == 3, "router: ranked by s + bias");
  near(w[0], 8.0 * s2 / (s2 + 0.5), 2e-6, "router: the weights use the unbiased scores");
  near(w[1], 8.0 * 0.5 / (s2 + 0.5), 2e-6, "router: the weights use the unbiased scores");
}

void test_mix_controller() {
  // two states of 4: RMS(a) = a (unit RMS), RMS(b) = b / 2
  const float a[4] = {1.f, -1.f, 1.f, -1.f}, b[4] = {2.f, 2.f, 2.f, 2.f}, q[4] = {2.f, 0.f, 0.f, 0.f};
  const float *st[2] = {a, b};
  float out[4];
  i2_mix(st, 2, q, 4, 0.f, out);
  // scores: 2 x 1 / 2 = 1 and 2 x 1 / 2 = 1: equal weights of the normed states
  near(out[0], 0.5 * 1 + 0.5 * 1, 1e-6, "mix of two states");
  near(out[1], 0.5 * -1 + 0.5 * 1, 1e-6, "mix of two states");
  const float q2[4] = {2.f * std::log(3.f), 0.f, 0.f, 0.f}, a2[4] = {1.f, 1.f, 1.f, 1.f}, b2[4] = {-3.f, 3.f, 3.f, -3.f};
  const float *st2[2] = {a2, b2};
  i2_mix(st2, 2, q2, 4, 0.f, out);
  // scores ln 3 and -ln 3: weights 0.9 and 0.1; RMS(b2) = b2 / 3
  near(out[0], 0.9 - 0.1, 1e-6, "mix: softmax of the scores");
  near(out[1], 0.9 + 0.1, 1e-6, "mix: softmax of the scores");
  i2_mix(st2, 2, nullptr, 4, 0.f, out);
  check(out[0] == -3.f && out[3] == -3.f, "mix without a query = the last state");

  // E 2, rank 1: a = down . [RMS(d); RMS(m)]
  const float d[2] = {3.f, -3.f}, m[2] = {0.f, 2.f}, down[4] = {1.f, 0.f, 0.f, 1.f}, gain[2] = {1.f, 0.f}, forget[2] = {0.f, -1.f};
  float o[2];
  i2_controller(d, m, down, gain, forget, 2, 1, 0.f, o);
  const double av = 1.0 + std::sqrt(2.0);  // RMS(d)[0] = 1, RMS(m)[1] = 2 / sqrt(2)
  near(o[0], 3.0 + std::tanh(av) * 0.0, 1e-6, "controller, channel 0");
  near(o[1], (1.0 - std::tanh(-av)) * -3.0 + 0.0 * 2.0, 1e-5, "controller, channel 1");
}

// A product large enough for the thread pool: the same bits on 1 and 4 threads, and each row against a plain double sum.
void test_pool() {
  const int rows = 700, cols = 512;
  std::mt19937 rng(3);
  std::normal_distribution<float> dist(0.f, 1.f);
  std::vector<float> row(cols), x(cols), y1(rows), y4(rows);
  std::vector<uint8_t> w(static_cast<size_t>(rows) * i2_q8_0_row_bytes(cols));
  for (float &v : x) v = dist(rng);
  for (int r = 0; r < rows; ++r) {
    for (float &v : row) v = dist(rng);
    i2_q8_0_quantize_row(row.data(), cols, w.data() + static_cast<size_t>(r) * i2_q8_0_row_bytes(cols));
  }
  i2_set_threads(1);
  i2_q8_0_gemv(w.data(), rows, cols, x.data(), y1.data());
  i2_set_threads(4);
  i2_q8_0_gemv(w.data(), rows, cols, x.data(), y4.data());
  i2_set_threads(0);
  check(!std::memcmp(y1.data(), y4.data(), y1.size() * 4), "a product has the same bits on 1 and 4 threads");
  for (int r : {0, 349, 699}) {
    i2_q8_0_decode_row(w.data() + static_cast<size_t>(r) * i2_q8_0_row_bytes(cols), cols, row.data());
    double ref = 0;
    for (int c = 0; c < cols; ++c) ref += static_cast<double>(row[c]) * x[c];
    near(y4[r], ref, 1e-3, "a pooled product's row");
  }
}

void test_walk() {
  const std::vector<walkns::Visit> w = walkns::walk();
  check(w.size() == 48, "48 visits");
  if (w.size() != 48) return;
  std::vector<int> seen(48, 0);
  for (int i = 0; i < 48; ++i) {
    const int layer = i < 6 ? i : i < 42 ? 6 + (i - 6) % 12 : i - 24, pass = i < 6 || i >= 42 ? 0 : (i - 6) / 12;
    const int slot = i < 18 ? i : i < 42 ? i + 6 : i - 24;  // pass 1: 24 .. 35, pass 2: 36 .. 47, coda: 18 .. 23
    const walkns::Visit &v = w[static_cast<size_t>(i)];
    check(v.visit == i && v.layer == layer && v.pass == pass && v.slot == slot, "visit order, layer, pass and cache slot");
    check(v.core == (layer >= 6 && layer < 18 ? layer - 6 : -1), "core index");
    check(v.global == (layer == 5 || layer == 11 || layer == 17 || layer == 23), "global layers");
    check(v.boundary == (layer == 0 || layer == 6 || layer == 12 || layer == 18), "block boundaries");
    check(v.messages == (pass > 0), "messages on the repeated passes");
    if (v.slot >= 0 && v.slot < 48) ++seen[static_cast<size_t>(v.slot)];
  }
  for (int s = 0; s < 48; ++s) check(seen[static_cast<size_t>(s)] == 1, "every cache slot is used once");
  check(walkns::walk_slots() == 48, "48 cache slots");
  check(w[5].layer == 5 && w[5].pass == 0 && w[23].layer == 11 && w[23].pass == 1 && w[41].layer == 17 && w[41].pass == 2 &&
            walkns::kTapVisits[0] == 5 && walkns::kTapVisits[1] == 23 && walkns::kTapVisits[2] == 41,
        "the tap visits");
}

// A tiny random model on the real walk: 24 layers, NVFP4 experts in layers 0-19 and Q8_0 in 20-23.
struct Tiny {
  RefDims d;
  RefWeights w;
  std::vector<std::vector<float>> f32;
  std::vector<std::vector<uint8_t>> bytes;
  std::vector<uint16_t> embd;
  std::mt19937 rng{7};

  const float *f(size_t n, float sd, float mean = 0.f) {
    std::normal_distribution<float> dist(mean, sd);
    f32.emplace_back(n);
    for (float &v : f32.back()) v = dist(rng);
    return f32.back().data();
  }
  const uint8_t *q8(int rows, int cols, float sd) {
    std::normal_distribution<float> dist(0.f, sd);
    bytes.emplace_back(static_cast<size_t>(rows) * i2_q8_0_row_bytes(cols));
    std::vector<float> row(static_cast<size_t>(cols));
    for (int r = 0; r < rows; ++r) {
      for (float &v : row) v = dist(rng);
      i2_q8_0_quantize_row(row.data(), cols, bytes.back().data() + static_cast<size_t>(r) * i2_q8_0_row_bytes(cols));
    }
    return bytes.back().data();
  }
  const uint8_t *experts(int type) {
    const I2ExpertLayout l = i2_expert_layout(type, type, d.E, d.F);
    bytes.emplace_back(static_cast<size_t>(d.experts) * l.bytes);
    std::vector<uint8_t> &b = bytes.back();
    if (type == kI2TypeNvfp4) {
      for (int e = 0; e < d.experts; ++e) {
        uint8_t *p = b.data() + static_cast<size_t>(e) * l.bytes;
        for (size_t blk = 0; blk < l.tail_off / 36; ++blk) {
          for (int s = 0; s < 4; ++s) p[blk * 36 + s] = static_cast<uint8_t>(0x20 + rng() % 16);  // scales 0.125 .. 0.47
          for (int i = 4; i < 36; ++i) p[blk * 36 + i] = static_cast<uint8_t>(rng());
        }
        const float tail[4] = {0.3f, 0.2f, 0.25f, 0.f};
        std::memcpy(p + l.tail_off, tail, 16);
      }
    } else {
      std::normal_distribution<float> dist(0.f, 0.15f);
      std::vector<float> row(static_cast<size_t>(std::max(d.E, d.F)));
      for (int e = 0; e < d.experts; ++e) {
        uint8_t *p = b.data() + static_cast<size_t>(e) * l.bytes;
        for (int r = 0; r < 2 * d.F; ++r) {
          for (int c = 0; c < d.E; ++c) row[c] = dist(rng);
          i2_q8_0_quantize_row(row.data(), d.E, p + static_cast<size_t>(r) * l.gu_row);
        }
        for (int r = 0; r < d.E; ++r) {
          for (int c = 0; c < d.F; ++c) row[c] = dist(rng);
          i2_q8_0_quantize_row(row.data(), d.F, p + l.down_off + static_cast<size_t>(r) * l.d_row);
        }
      }
    }
    return b.data();
  }

  Tiny() {
    d.E = 64, d.Hq = 6, d.Hkv = 2, d.D = 16, d.R = 4, d.F = 64, d.experts = 16, d.topk = 4, d.vocab = 40;
    d.rel = 8, d.window = 8, d.ring_margin = 8, d.rank = 4;
    d.log_floor = 4.f;  // tau moves within the test's positions
    const int E = d.E, QD = d.Hq * d.D, KV = d.Hkv * d.D;
    embd.resize(static_cast<size_t>(d.vocab) * E);
    for (uint16_t &b : embd) b = static_cast<uint16_t>(0x3E00 + rng() % 0x200) | static_cast<uint16_t>((rng() & 1) << 15);  // +-[0.125, 2)
    w.token_embd = embd.data();
    w.token_embd_norm = f(E, 0.2f, 1.f);
    w.output_norm = f(E, 0.2f, 1.f);
    w.output_query = f(E, 0.5f);
    w.head = q8(d.vocab, E, 0.6f);
    w.layers.resize(static_cast<size_t>(d.layers));
    for (int l = 0; l < d.layers; ++l) {
      RefLayerWeights &L = w.layers[static_cast<size_t>(l)];
      L.global = l % 6 == 5;
      if (l > 0) L.attn_query = f(static_cast<size_t>(L.global ? 3 : 1) * E, 0.5f);
      for (int s = 0; s < 3; ++s) L.attn_norm[s] = s == 0 || L.global ? f(E, 0.2f, 1.f) : L.attn_norm[0];
      L.wq = q8(QD, E, 0.3f), L.wrel = q8(d.Hq * d.R, E, 0.3f), L.wgate = q8(QD, E, 0.2f), L.wsink = q8(d.Hq, E, 0.2f);
      L.wk = q8(KV, E, 0.3f), L.wv = q8(KV, E, 0.3f), L.wo = q8(E, QD, 0.2f);
      if (L.global) L.wk_taps = q8(d.Hkv * 4, E, 0.05f), L.wv_taps = q8(d.Hkv * 4, E, 0.05f);
      L.q_clip = f(QD, 0.2f, 1.f), L.rel_clip = f(static_cast<size_t>(d.Hq) * d.R, 0.2f, 1.f);
      L.rel_table = f(static_cast<size_t>(d.R) * d.rel, 0.3f);
      L.k_conv = f(static_cast<size_t>(KV) * 4, 0.3f), L.v_conv = f(static_cast<size_t>(KV) * 4, 0.3f);
      L.attn_post_conv = f(static_cast<size_t>(E) * 4, 0.3f), L.ffn_post_conv = f(static_cast<size_t>(E) * 4, 0.3f);
      L.ffn_query = f(E, 0.5f), L.ffn_norm = f(E, 0.2f, 1.f);
      L.router = f(static_cast<size_t>(d.experts) * E, 0.2f), L.router_bias = f(d.experts, 0.05f);
      if (l >= d.core_begin && l < d.core_end) {
        L.msg_query = f(static_cast<size_t>(4) * E, 0.5f);
        for (int s = 0; s < 4; ++s) {
          L.ctrl_down[s] = f(static_cast<size_t>(d.rank) * 2 * E, 0.1f);
          L.ctrl_gain[s] = f(static_cast<size_t>(E) * d.rank, 0.3f);
          L.ctrl_forget[s] = f(static_cast<size_t>(E) * d.rank, 0.3f);
        }
      }
      L.gu_type = L.d_type = l < 20 ? kI2TypeNvfp4 : kI2TypeQ8_0;
      L.experts = experts(L.gu_type);
      L.blob_bytes = i2_expert_layout(L.gu_type, L.d_type, E, d.F).bytes;
    }
  }
};

// logits of ids[0 .. n) run in windows of T rows from a fresh model
std::vector<float> run(const Tiny &t, const std::vector<int32_t> &ids, int T) {
  RefModel m(t.d, t.w);
  const int n = static_cast<int>(ids.size());
  std::vector<float> logits(static_cast<size_t>(n) * t.d.vocab);
  for (int p = 0; p < n; p += T) {
    const int rows = std::min(T, n - p);
    m.forward(ids.data() + p, rows, p, &logits[static_cast<size_t>(p) * t.d.vocab], rows);
  }
  return logits;
}

bool same(const std::vector<float> &a, const std::vector<float> &b) { return a.size() == b.size() && !std::memcmp(a.data(), b.data(), a.size() * 4); }

// The verify path of blueshift-inkling2-quality --parity: a prompt chunk of `pre` rows, then windows of T rows. Each
// window first runs with wrong ids after its first row (a rejected draft), then again with the true ids at the same
// position. The logits of the second runs.
std::vector<float> run_rejected(const Tiny &t, const std::vector<int32_t> &ids, int pre, int T) {
  RefModel m(t.d, t.w);
  const int n = static_cast<int>(ids.size()), V = t.d.vocab;
  std::vector<float> logits(static_cast<size_t>(n) * V);
  m.forward(ids.data(), pre, 0, logits.data(), pre);
  std::vector<int32_t> wrong(static_cast<size_t>(T));
  for (int p = pre; p < n; p += T) {
    const int rows = std::min(T, n - p);
    wrong[0] = ids[static_cast<size_t>(p)];
    for (int i = 1; i < rows; ++i) wrong[static_cast<size_t>(i)] = (ids[static_cast<size_t>(p + i)] + 5 * i) % V;
    m.forward(wrong.data(), rows, p, &logits[static_cast<size_t>(p) * V], rows);
    m.forward(ids.data() + p, rows, p, &logits[static_cast<size_t>(p) * V], rows);
  }
  return logits;
}

// A rejected verify window leaves no state behind: the window KV ring (16 cells), the relative table (8) and the
// convolution histories (16 slots) are crossed twice, with windows that start at every offset of the ring.
void test_rejected_windows() {
  Tiny t;
  const int n = 45, V = t.d.vocab;
  std::vector<int32_t> ids(static_cast<size_t>(n));
  for (int i = 0; i < n; ++i) ids[static_cast<size_t>(i)] = static_cast<int32_t>((i * 11 + 5) % V);
  const std::vector<float> one = run(t, ids, 1);
  check(same(one, run_rejected(t, ids, 5, 8)), "verify windows of 8 after a rejected draft == single rows, bit for bit");
  check(same(one, run_rejected(t, ids, 3, 7)), "verify windows of 7 after a rejected draft == single rows, bit for bit");
  check(same(one, run_rejected(t, ids, 1, 2)), "verify windows of 2 after a rejected draft == single rows, bit for bit");
}

void test_model() {
  Tiny t;
  const int n = 28, V = t.d.vocab;  // past the window ring's 16 cells, the relative table and the convolution histories
  std::vector<int32_t> ids(static_cast<size_t>(n));
  for (int i = 0; i < n; ++i) ids[static_cast<size_t>(i)] = static_cast<int32_t>((i * 7 + 3) % V);
  ids[20] = ids[4];  // one token at two positions

  // Bit for bit: forward runs a call's rows one after the other with every state indexed by position, so a row's
  // arithmetic is the same whatever the call's row count.
  const std::vector<float> one = run(t, ids, 1);
  check(same(one, run(t, ids, 4)), "windows of 4 rows == single rows, bit for bit");
  check(same(one, run(t, ids, 8)), "windows of 8 rows == single rows, bit for bit");
  check(same(one, run(t, ids, n)), "one prompt chunk == single rows, bit for bit");

  bool finite = true, capped = true;
  for (float v : one) finite = finite && std::isfinite(v), capped = capped && std::fabs(v) <= 30.f;
  check(finite && capped, "the logits are finite and inside the softcap");
  double spread = 0, moved = 0;
  for (int c = 0; c < V; ++c) {
    spread = std::max(spread, std::fabs(static_cast<double>(one[static_cast<size_t>(4) * V + c]) - one[static_cast<size_t>(4) * V]));
    moved = std::max(moved, std::fabs(static_cast<double>(one[static_cast<size_t>(4) * V + c]) - one[static_cast<size_t>(20) * V + c]));
  }
  check(spread > 1e-3, "a row's logits differ over the vocabulary");
  check(moved > 1e-4, "the same token at another position gives other logits (the caches are read)");

  // n_out: the last rows only
  {
    RefModel m(t.d, t.w);
    std::vector<float> last(static_cast<size_t>(2) * V);
    m.forward(ids.data(), 6, 0, last.data(), 2);
    check(!std::memcmp(last.data(), &one[static_cast<size_t>(4) * V], last.size() * 4), "n_out = the last rows' logits");
  }

  // The taps against the per-visit dump: the input of visit 5 / 23 / 41 is the output of the visit before it.
  {
    RefModel m(t.d, t.w);
    RefTaps taps;
    taps.dump_visits = true;
    std::vector<float> l(static_cast<size_t>(3) * V);
    m.forward(ids.data(), 3, 0, l.data(), 3, &taps);
    const size_t E = static_cast<size_t>(t.d.E);
    check(taps.visit_in[0].size() == 3 * E && taps.final_norm.size() == 3 * E && taps.visit_out.size() == 3 * 48 * E &&
              taps.route_ids.size() == 3u * 48u * static_cast<size_t>(t.d.topk),
          "tap sizes");
    check(!std::memcmp(&taps.visit_in[0][2 * E], &taps.visit_out[(2 * 48 + 4) * E], E * 4), "tap 0 = the input of visit 5");
    check(!std::memcmp(&taps.visit_in[2][2 * E], &taps.visit_out[(2 * 48 + 40) * E], E * 4), "tap 2 = the input of visit 41");
    // visit 23 (layer 11, pass 1) follows visit 22 in the same pass
    check(!std::memcmp(&taps.visit_in[1][1 * E], &taps.visit_out[(1 * 48 + 22) * E], E * 4), "tap 1 = the input of visit 23");
    // the repeated passes restart from the prelude with messages: their outputs differ from the first pass's
    check(std::memcmp(&taps.visit_out[(0 * 48 + 6) * E], &taps.visit_out[(0 * 48 + 18) * E], E * 4) != 0, "pass 1 differs from pass 0 (messages)");
    bool ids_ok = true;
    for (int32_t e : taps.route_ids) ids_ok = ids_ok && e >= 0 && e < t.d.experts;
    check(ids_ok, "router ids are experts");
    check(same(l, std::vector<float>(one.begin(), one.begin() + 3 * V)), "the taps do not change the logits");
  }

  // Rollback: 20 committed rows, 8 speculative rows, then other rows from position 23 == a fresh run of the final ids.
  {
    std::vector<int32_t> alt(ids);
    for (int i = 23; i < n; ++i) alt[static_cast<size_t>(i)] = static_cast<int32_t>((i * 5 + 11) % V);
    RefModel m(t.d, t.w);
    std::vector<float> scratch(static_cast<size_t>(n) * V), got(static_cast<size_t>(n - 23) * V);
    m.forward(ids.data(), 20, 0, scratch.data(), 20);
    m.forward(ids.data() + 20, 8, 20, scratch.data(), 8);
    m.forward(alt.data() + 23, n - 23, 23, got.data(), n - 23);
    const std::vector<float> fresh = run(t, alt, 1);
    check(!std::memcmp(got.data(), &fresh[static_cast<size_t>(23) * V], got.size() * 4), "rollback to position 23 == a fresh run, bit for bit");
    // and near the start: 8 rows, then other ids from row 3
    std::vector<int32_t> alt2(ids.begin(), ids.begin() + 8);
    for (int i = 3; i < 8; ++i) alt2[static_cast<size_t>(i)] = static_cast<int32_t>((i * 3 + 1) % V);
    m.reset();
    m.forward(ids.data(), 8, 0, scratch.data(), 8);
    std::vector<float> got2(static_cast<size_t>(5) * V);
    m.forward(alt2.data() + 3, 5, 3, got2.data(), 5);
    const std::vector<float> fresh2 = run(t, alt2, 1);
    check(!std::memcmp(got2.data(), &fresh2[static_cast<size_t>(3) * V], got2.size() * 4), "rollback to position 3 (after reset) == a fresh run, bit for bit");
  }
}

}  // namespace

int main() {
  test_graph_attention_splits();
  test_rejected_windows();
  test_formats();
  test_nvfp4();
  test_q8_0();
  test_situ_clip_softcap();
  test_shortconv();
  test_attention();
  test_router();
  test_mix_controller();
  test_pool();
  test_walk();
  test_model();
  if (failures) {
    std::printf("%d check(s) failed\n", failures);
    return 1;
  }
  std::printf("inkling2 reference: all checks passed\n");
  return 0;
}
