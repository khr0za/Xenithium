// Xenithium · gate moe-iq-ds-host: the IQ expert host reference with DeepSeek-V4.1-Flash's experts.
// Written for this engine. Host only, on real DeepSeek experts (raw GGUF bytes and gguf-py values made by the extractor
// extract_iq_ds.py; folder $XEN_DS_IQ_DATA). hidden 5120, inter 2304: a card's 1,152 columns are
// 4.5 super-blocks, so a card's part of a down row is 5 whole super-blocks (card 0: 0..4, card 1: 4..8). Checks:
//   1. iq_dequant_row == gguf-py's dequantize, bit for bit in fp32 (iq1_m, iq2_xxs, iq2_xs; 2 experts of layers 0, 10,
//      23 and 39).
//   2. moe_iq_ref gives the same y bits for the card blobs (iq_tp_layout, 5 down blocks from dn_first) and for the GGUF
//      bytes in place (dn_stride = 9 blocks), rows 1, 4 and 32, act_clamp 10.
//   3. moe_iq_ref against a plain computation (full fp32 matrices from whole GGUF rows, double sums, the same bf16
//      rounding points): rel L2 and max-norm relative difference <= 1e-6.
// The layout, packed IQ1_S and grouped decode tests always run. The remaining checks need external data.
// --golden-moe: moe_iq_ref against llama.cpp (a golden dump of all layers): for layers 0, 10, 23, 39 and
//   the 32 golden tokens, sum over the 6 golden experts of w x moe_iq_ref(x) (x = ffn_norm-L, ids = ffn_moe_topk-L,
//   w = ffn_moe_weights_scaled-L) vs ffn_moe_out-L: rel L2 <= 2e-2 (llama.cpp rounds the activations to Q8_K). Experts:
//   $XEN_DS_IQ_GOLDEN_DATA (extract_iq_ds.py --golden --no-ref), golden set: $XEN_DS_GOLDEN.
//   Info (no check): the same sum with llama.cpp's rounding (x and h to Q8_K: int8 in blocks of 256, fp32 g, u, h).
#include <algorithm>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "xenithium/kernels/moe/iq_compact.hpp"
#include "xenithium/kernels/moe/moe_cpu.hpp"
#include "xenithium/kernels/moe/moe_iq.hpp"
#include "xenithium/kernels/rows.hpp"
#include "../src/kernels/moe/iq_decode_pass.hpp"
#include "../src/kernels/moe/moe_iq_dec.hpp"
#include "../src/kernels/moe/moe_iq_rows_int8.hpp"

namespace k = xenithium::kernels;

namespace {

int g_checks = 0, g_failures = 0;
#define CHECK(cond, ...)                                \
  do {                                                  \
    ++g_checks;                                         \
    if (!(cond)) {                                      \
      ++g_failures;                                     \
      std::printf("[FAIL] %s:%d: ", __FILE__, __LINE__); \
      std::printf(__VA_ARGS__);                         \
      std::printf("\n");                                \
    }                                                   \
  } while (0)

constexpr int H = 5120, I = 2304, Ic = I / 2, GB = H / 256, DB = I / 256, kXRows = 32;
constexpr uint32_t kMagic = 0x45514958;  // "XIQE"
constexpr int kHdrBytes = 128;
// Rows of the .ref file (extract_iq_ds.py): gate 0-63, gate 1152-1215, up 0-63 (k = 5120); down 0-63, 5056-5119 (k = 2304).
const int kGateRef[2][2] = {{0, 64}, {1152, 1216}}, kUpRef[1][2] = {{0, 64}}, kDownRef[2][2] = {{0, 64}, {5056, 5120}};
// Both sides of check 3 use the same rounding points and double sums in the same k order (the zero h values of the
// copied middle block add exact zeros). The expected difference is 0. 1e-6 leaves room for a 1-ulp fp32 flip of y.
constexpr double kPlainBound = 1e-6;

// Signed dot operands for one 32-value group. The synthetic blocks all have fp16 d = 0.5.
float decode_group(k::IqType t, const uint8_t *raw, int g, int8_t *w) {
  if (t == k::IqType::iq1_s) {
    uint16_t qh;
    std::memcpy(&qh, raw + 34 + 2 * g, 2);
    const uint32_t bias = k::iqk::iq1s_bias(uint32_t{qh});
    for (int l = 0; l < 4; ++l) {
      const uint16_t index = k::iqk::iq1s_index<uint16_t>(raw[2 + 4 * g + l], qh, 3 * l);
      uint32_t packed[2];
      k::iqk::iq1s_unpack(k::iq::iq1s_grid_gpu[index], bias, packed[0], packed[1]);
      std::memcpy(w + 8 * l, packed, 8);
    }
    return (2 * ((qh >> 12) & 7) + 1) * (0.125f * 0.5f);
  }
  const uint8_t *q = raw + 2 + 8 * g;
  uint32_t aux;
  std::memcpy(&aux, q + 4, 4);
  for (int l = 0; l < 4; ++l) {
    const uint64_t grid = k::iq::iq2xxs_grid[q[l]];
    const unsigned s = (aux >> (7 * l)) & 127u;
    const unsigned signs = s | (__builtin_parity(s) << 7);
    for (int j = 0; j < 8; ++j) w[8 * l + j] = ((signs >> j) & 1u ? -1 : 1) * int((grid >> (8 * j)) & 255);
  }
  return (0.5f + (aux >> 28)) * (0.25f * 0.5f);
}

// Compare the packed GPU grid and arithmetic against the llama.cpp scalar
// decoder (iq_dequant_row, signed byte grid). Cover every index with each
// scale and delta sign. Permute index bits so adjacent lanes have distinct qh.
void check_iq1s() {
  float max_diff = 0.f;
  int bad = 0;
  for (int code = 0; code < 16; ++code) {
    for (int b = 0; b < 64; ++b) {
      uint8_t raw[50] = {0, 0x38};  // fp16 d = 0.5
      float actual[256], ref[256];
      for (int g = 0; g < 8; ++g) {
        uint16_t qh = ((code + g) & 15) << 12;
        for (int l = 0; l < 4; ++l) {
          const int index = ((32 * b + 4 * g + l) * 769) & 2047;
          raw[2 + 4 * g + l] = static_cast<uint8_t>(index);
          qh |= (index >> 8) << (3 * l);
        }
        std::memcpy(raw + 34 + 2 * g, &qh, 2);
        int8_t w[32];
        const float scale = decode_group(k::IqType::iq1_s, raw, g, w);
        for (int j = 0; j < 32; ++j) actual[32 * g + j] = scale * w[j];
      }
      k::iq_dequant_row(k::IqType::iq1_s, raw, ref, 256);
      bad += std::memcmp(actual, ref, sizeof ref) != 0;
      for (int j = 0; j < 256; ++j) max_diff = std::max(max_diff, std::abs(actual[j] - ref[j]));
    }
  }
  std::printf("DecIq1s vs llama.cpp reference: 1024 blocks, max_abs_diff=%g\n", max_diff);
  CHECK(!bad, "IQ1_S: %d blocks differ in fp32 bits", bad);

  // Each card's gate columns and its two padding regions must partition
  // the down window. TP8 uses exactly three full 96-column tiles.
  for (int cards : {2, 4, 8}) {
    const auto layout = k::iq_tp_layout(H, I, cards, k::IqType::iq1_s, k::IqType::iq1_s);
    const int width = I / cards;
    const int threads = k::iqk::iq_gate_threads(width);
    const int tile_width = threads * 8;
    CHECK(threads == (cards == 8 ? 12 : 16), "TP%d gate work-group size", cards);
    // The last four rows of a TP8 tile also need all three K32 records.
    for (int items : {threads, 2 * threads}) {
      std::vector<int> hits(16 * (width / 32));
      for (int tile = 0; tile < width; tile += tile_width) {
        const int groups = std::min(tile_width, width - tile) / 32;
        for (int j = 0; j < items; ++j)
          for (int i = j; i < 16 * groups; i += items)
            ++hits.at((i % 16) * (width / 32) + tile / 32 + i / 16);
      }
      CHECK(std::all_of(hits.begin(), hits.end(), [](int n) { return n == 1; }),
            "TP%d gate writes each K32 record once with %d items", cards, items);
    }
    CHECK(layout.dn_row_bytes() == (cards == 2 ? 250 : cards == 4 ? 150 : 100), "TP%d IQ1_S down stride", cards);
    for (int c = 0; c < cards; ++c) {
      const int first = layout.h_off(c);
      CHECK(k::iqk::iq_dp_window_ok(layout, c) && 256 * layout.dn_first(c) + first == c * width, "TP%d card %d gate window", cards, c);
      std::vector<int> writes(layout.dn_k() / 32);
      for (int z = 0; z < width; z += 32) ++writes.at((first + z) / 32);
      for (int z = 0; z < layout.h_pad; z += 32) ++writes.at(k::iqk::iq_pad_column(z, first, width) / 32);
      CHECK(std::all_of(writes.begin(), writes.end(), [](int n) { return n == 1; }), "TP%d card %d h coverage", cards, c);
    }
  }
}

bool read_file(const std::string &path, std::vector<uint8_t> &out) {
  FILE *f = std::fopen(path.c_str(), "rb");
  if (!f) return false;
  std::fseek(f, 0, SEEK_END);
  const long n = std::ftell(f);
  std::fseek(f, 0, SEEK_SET);
  out.resize(n > 0 ? static_cast<size_t>(n) : 0);
  const bool ok = n > 0 && std::fread(out.data(), 1, out.size(), f) == out.size();
  std::fclose(f);
  return ok;
}

float bf16_round(float f) {
  uint32_t u;
  std::memcpy(&u, &f, 4);
  u += 0x7fffu + ((u >> 16) & 1u);
  u &= 0xffff0000u;
  std::memcpy(&f, &u, 4);
  return f;
}

const char *type_name(k::IqType t) {
  switch (t) {
    case k::IqType::iq1_s: return "iq1_s";
    case k::IqType::iq2_xxs: return "iq2_xxs";
    case k::IqType::iq2_xs: return "iq2_xs";
    case k::IqType::iq1_m: return "iq1_m";
    case k::IqType::iq3_xxs: return "iq3_xxs";
    case k::IqType::iq3_s: return "iq3_s";
    case k::IqType::iq4_xs: return "iq4_xs";
    case k::IqType::q3_k: return "q3_k";
    case k::IqType::q4_k: return "q4_k";
    case k::IqType::q6_k: return "q6_k";
    case k::IqType::mxfp4: return "mxfp4";
    default: return "?";
  }
}

// One tile of gate, up or down. Compare the grouped signed dots to scalar
// dequantisation per token. Dyadic scales and double sums make this exact.
void check_decode_tile(const k::IqBlobLayout &l, const char *name, int card, std::mt19937 &rng) {
  constexpr int cols = 16;
  const bool down = card >= 0;
  const auto t = down ? l.dn : l.gu;
  const int K = down ? l.dn_k() : l.hidden, stride = down ? l.dn_row_bytes() : l.gu_row_bytes();
  const int first = down ? l.h_off(card) : 0, width = down ? l.inter_c() : K;
  const int bs = k::iq_block_bytes(t);
  std::vector<uint8_t> raw(cols * stride);
  for (auto &byte : raw) byte = static_cast<uint8_t>(rng());
  for (int b = 0; b < cols * stride; b += bs) raw[b] = 0, raw[b + 1] = 0x38;
  std::vector<int8_t> a(kXRows * K, 0);
  for (int r = 0; r < kXRows; ++r)
    for (int j = first; j < first + width; ++j) a[r * K + j] = static_cast<int>(rng() % 255) - 127;
  auto scale = [](int r, int g) { return ((7 * r + g) % 13 + 1) / 32.; };
  double ref[kXRows][cols] = {};
  std::vector<float> weights(K), d(cols * K / 32);
  std::vector<int8_t> packed(cols * K);
  for (int c = 0; c < cols; ++c) {
    k::iq_dequant_row(t, raw.data() + c * stride, weights.data(), K);
    for (int r = 0; r < kXRows; ++r)
      for (int j = first; j < first + width; ++j) ref[r][c] += weights[j] * a[r * K + j] * scale(r, j / 32);
    for (int g = 0; g < K / 32; ++g) {
      int8_t w[32];
      d[g * cols + c] = decode_group(t, raw.data() + c * stride + g / 8 * bs, g % 8, w);
      for (int word = 0; word < 8; ++word) {
        const int off = g * 32 * cols + 4 * k::iqk::iq_dpas_index(c, word);
        std::memcpy(packed.data() + off, w + 4 * word, 4);
      }
    }
  }

  for (int rows = 1; rows <= kXRows; ++rows) {
    const uint32_t all = UINT32_MAX >> (32 - rows);
    // One expert shared by every row, one sparse expert, and a singleton.
    for (uint32_t mask : {all, all & 0xa52b6d95u, 1u << (rows - 1)}) {
      std::vector<int> expected;
      for (int r = 0; r < rows; ++r)
        if (mask & (1u << r)) expected.push_back(r);
      const int n = static_cast<int>(expected.size());
      uint32_t mm = mask;
      int p0 = 0, passes = 0;
      bool ok = true;
      auto pass = [&]<int MR>() {
        const int live = std::min(n - p0, 4);
        if (MR < live || MR / 2 >= live) return false;
        int idx[MR];
        k::iqk::iq_next_rows(mm, idx);
        for (int m = 0; m < MR; ++m)
          if (idx[m] != expected[std::min(p0 + m, n - 1)]) return false;
        for (int c = 0; c < cols; ++c) {
          double sum[MR] = {};
          for (int g = 0; g < K / 32; ++g) {
            // DPAS B has eight rows of 16 dwords, four signed bytes per dword.
            for (int m = 0; m < MR; ++m) {
              int dot = 0;
              for (int j = 0; j < 32; ++j)
                dot += packed[4 * ((g * 8 + j / 4) * cols + c) + j % 4] * a[idx[m] * K + g * 32 + j];
              sum[m] += dot * (d[g * cols + c] * scale(idx[m], g));
            }
          }
          for (int m = 0; m < MR && p0 + m < n; ++m)
            if (sum[m] != ref[expected[p0 + m]][c]) return false;
        }
        p0 += MR;
        ++passes;
        return true;
      };
      while (ok && p0 < n) {
        switch (k::iqk::iq_decode_width(n - p0)) {
          case 1: ok = pass.operator()<1>(); break;
          case 2: ok = pass.operator()<2>(); break;
          case 4: ok = pass.operator()<4>(); break;
          default: ok = false;
        }
      }
      CHECK(ok && !mm && passes == (n + 3) / 4, "TP%d NB%d %s %s card %d rows %d mask %08x", l.cards, l.dn_nb(), type_name(t), name, card, rows, mask);
    }
  }
}

void check_decode() {
  std::mt19937 rng(1234);
  for (const auto t : {k::IqType::iq1_s, k::IqType::iq2_xxs}) {
    for (int cards : {4, 8}) {
      const auto l = k::iq_tp_layout(H, I, cards, t, t);
      check_decode_tile(l, "gate", -1, rng);
      check_decode_tile(l, "up", -1, rng);
      for (int card = 0; card < cards; ++card) check_decode_tile(l, "down", card, rng);
      if (cards == 8) check_decode_tile(k::iq_tp_layout(H, 2048, cards, t, t), "down", 0, rng);
      std::printf("TP%d %s grouped gate/up/down vs scalar, R=1..32\n", cards, type_name(t));
    }
  }
}

void check_paired_dispatch() {
  using namespace k::iqk;
  using T = k::IqType;
  static_assert(kPairedGateSlm == 22528 && kPairedDownSlm == 8960);
  static_assert(kPairedGateSlm <= 32 * 1024 && kPairedDownSlm <= 32 * 1024);
  static_assert(iq_route_prequant(k::row_shape(8), T::iq3_xxs));
  static_assert(!iq_route_prequant(k::row_shape(8), T::iq4_xs));
  static_assert(!iq_route_prequant(k::row_shape(9), T::iq3_xxs));
  static_assert(!iq_route_prequant(k::row_shape(16), T::iq3_xxs));
  static_assert(!iq_route_prequant(k::row_shape(32), T::mxfp4));
  constexpr T types[] = {T::iq3_xxs, T::iq3_s, T::q3_k, T::iq4_xs, T::q4_k, T::q6_k, T::mxfp4};
  for (int cards : {4, 8}) {
    for (T gu : types) {
      for (T dn : types) {
        const bool extra = gu == T::iq4_xs || dn == T::iq4_xs || gu == T::q6_k || dn == T::q6_k;
        for (int rows = 1; rows <= 33; ++rows) {
          const bool paired = (rows >= 9 && rows <= 32) || (extra && rows >= 2 && rows <= 8);
          CHECK(iq_paired_shape(cards, rows, gu, dn) == paired,
                "TP%d R=%d %s/%s paired dispatch", cards, rows, type_name(gu), type_name(dn));
        }
      }
    }
  }
  CHECK(!iq_paired_shape(2, 16, T::iq3_s, T::mxfp4) && !iq_paired_shape(8, 16, T::iq1_s, T::iq3_s) &&
        !iq_paired_shape(4, 24, T::iq4_xs, T::iq1_s), "unsupported layouts must retain the fallback");
}

// Keep the same FP32 boundaries for DP4A and DPAS. Q4_K applies its
// minimum correction after the dot FMA, even when the two terms cancel.
float decode_dot(k::IqType type, int dot, float sw, float dy, float acc, float minimum, int sum) {
  const float scale = std::fma(sw, dy, -0.f);
  const float added = std::fma(static_cast<float>(dot), scale, acc);
  return type == k::IqType::q4_k ? std::fma(-minimum, sum * dy, added) : added;
}

// Fixed cancellation cases for 3865ae4e. The only nonzero activation
// codes are 127 and 54. Splitting the FMA loses the residual entirely.
void check_decode_rounding() {
  using namespace k::iqk;
  using T = k::IqType;
  float x[32] = {1.25f, 0.53125f}, dy, sw;
  int8_t q[32], w[32];
  iq_quant32_host(x, false, q, dy);
  CHECK(q[0] == 127 && q[1] == 54, "K32 activation fixture");
  auto check = [&](T t, float minimum, uint32_t prior, uint32_t fp32, uint32_t bf16) {
    const int dot = q[0] * w[0] + q[1] * w[1];
    const float v = decode_dot(t, dot, sw, dy, std::bit_cast<float>(prior), minimum, q[0] + q[1]);
    CHECK(std::bit_cast<uint32_t>(v) == fp32 && std::bit_cast<uint32_t>(bf16_round(v)) == bf16,
          "%s K32 rounding gave %08x, expected %08x", type_name(t), std::bit_cast<uint32_t>(v), fp32);
  };
  uint8_t iq[98] = {0x1f, 0x21};
  iq[69] = 0xa0;  // ls = 10. Grid zero gives two codes of 4.
  iq_chunk_decode_iq3xxs_host(iq, 0, 0, w, sw);
  check(T::iq3_xxs, 0.f, 0xbebf965eu, 0xb24c0000u, 0xb24c0000u);
  uint8_t fields[12] = {21, 0, 0, 0, 19};
  uint32_t sc, mn;
  iq_q4k_fields(fields, 0, sc, mn);
  sw = sc * iq_fp16_to_fp32_host(0x211f);
  w[0] = w[1] = 3;
  check(T::q4_k, mn * iq_fp16_to_fp32_host(0x1a13), 0xbf8fb0c6u, 0xbdcd9a4au, 0xbdce0000u);
  uint8_t mx[17] = {124, 3, 3};
  iq_chunk_decode_mxfp4_host(mx, sizeof(mx), false, 0, 0, 0, w, sw);
  check(T::mxfp4, 0.f, 0xbeab060cu, 0x30d80000u, 0x30d80000u);
}

// One column of a 512-wide gate/up split or the complete down shard. Expert
// zero gets every row, one gets the two end rows and the rest get one row.
// Each K32 group has one full-scale code. The other codes and dyadic scales
// keep the scalar FP64 dot exact in FP32. Non-dyadic routing weights
// exercise the ordered FP32 combine.
void check_small_decode() {
  using namespace k::iqk;
  using T = k::IqType;
  constexpr int topk = 6, max_rows = k::kStepRows32;
  std::mt19937 rng(15003);
  for (auto t : {T::iq3_xxs, T::iq3_s, T::q3_k, T::iq4_xs, T::q4_k, T::q6_k, T::mxfp4}) {
    // Bound the larger IQ4_XS and Q6_K integer products by 4096 * 158 * 18 per shard.
    const bool large = t == T::iq4_xs || t == T::q6_k;
    for (int cards : {4, 8}) {
      const auto l = k::iq_tp_layout(H, I, cards, t, t);
      for (bool down : {false, true}) {
        const int K = down ? l.dn_k() : 512, first = down ? l.h_off(cards - 1) : 0;
        const int end = down ? first + l.inter_c() : K;
        const int stride = K / k::iq_native_weights(t) * k::iq_native_bytes(t);
        std::vector<uint8_t> raw(stride);
        std::vector<float> weight(K), input(max_rows * K), scale(max_rows * K / 32);
        std::vector<int8_t> x(max_rows * K);
        for (int r = 0; r < max_rows; ++r) {
          for (int j = 0; j < K; j += 32) {
            const int at = r * K + j;
            const float d = (large ? 1 : 1 + ((r + j / 32) & 1)) / 32.f;
            const int limit = large ? 1 : 3;
            for (int i = 0; i < 32; ++i) input[at + i] = (static_cast<int>(rng() % (2 * limit + 1)) - limit) * d;
            input[at] = (r & 1 ? -127.f : 127.f) * d;
            iq_quant32_host(input.data() + at, t == T::iq4_xs, x.data() + at, scale[at / 32]);
          }
        }
        for (int rows : {2, 3, 4, 5, 6, 7, 8, 9, 12, 15, 16, 17, 24, 31, 32}) {
          const int pitch = k::row_shape(rows), shared_slot = pitch * topk;
          const bool direct = rows <= 8 && !iq_paired_shape(cards, rows, t, t);
          int slot[max_rows][topk], count = 2;
          uint32_t mask[max_rows * topk] = {};
          for (int r = 0; r < rows; ++r) {
            slot[r][0] = 0;
            slot[r][1] = r == 0 || r == rows - 1 ? 1 : count++;
            for (int j = 2; j < topk; ++j) slot[r][j] = count++;
            for (int u : slot[r]) mask[u] |= 1u << r;
          }
          std::vector<float> ref((shared_slot + 1) * pitch, -123456.f), got = ref;
          float picks[8][topk] = {};
          bool ok = count <= shared_slot;
          // One column of shared down. The last work-group must skip
          // every padded row, including the fourth window at R=25..31.
          if (!direct) {
            for (int r = 0; r < rows; ++r) ref[shared_slot * pitch + r] = (r - 3) / 11.f;
            for (int window = 0; window < (rows + 7) / 8; ++window) {
              for (int lane = 0; lane < 8; ++lane) {
                const int r = window * 8 + lane;
                if (r < rows) got[pitch * topk * pitch + r] = (r - 3) / 11.f;
              }
            }
          }
          for (int u = 0; u < count; ++u) {
            for (auto &v : raw) v = static_cast<uint8_t>(rng());
            for (int b = 0; b < stride; b += k::iq_native_bytes(t)) {
              if (t == T::mxfp4) raw[b] = static_cast<uint8_t>(123 + rng() % 4);
              else {
                const int d = b + (t == T::q3_k ? 108 : t == T::q6_k ? k::iq::kQ6kD : 0);
                raw[d] = 0, raw[d + 1] = 0x38;
                if (t == T::q4_k) raw[b + 2] = 0, raw[b + 3] = 0x34;
              }
            }
            k::iq_dequant_row(t, raw.data(), weight.data(), K);
            for (int r = 0; r < rows; ++r) {
              if (!(mask[u] & (1u << r))) continue;
              double dot = 0;
              for (int j = first; j < end; ++j) dot += double(weight[j]) * input[r * K + j];
              ref[u * pitch + r] = static_cast<float>(dot);
            }
            uint32_t lo = mask[u], hi = 0;
            auto pass = [&]<int MR>() {
              const int left = __builtin_popcount(lo), live = std::min(MR, left);
              int idx[MR];
              if (direct) iq_next_rows(lo, idx);
              else iq_next_rows64(lo, hi, idx);
              ok &= !hi && MR / 2 < live && __builtin_popcount(lo) == left - live;
              float acc[MR][8] = {};
              for (int g = first / 32; g < end / 32; ++g) {
                const int sb = g / 8, jc = g % 8;
                int8_t w[32];
                float sw = 0.f, sw1 = 0.f, minimum = 0.f;
                if (t == T::iq3_xxs) iq_chunk_decode_iq3xxs_host(raw.data(), sb, jc, w, sw);
                else if (t == T::iq3_s) iq_chunk_decode_iq3s_host(raw.data(), stride, false, sb, jc, w, sw);
                else if (t == T::q3_k) iq_chunk_decode_q3k_host(raw.data(), stride, false, sb, jc, w, sw, sw1);
                else if (t == T::mxfp4) iq_chunk_decode_mxfp4_host(raw.data(), stride, false, 0, sb, jc, w, sw);
                else if (t == T::iq4_xs) {
                  const uint8_t *p = raw.data() + sb * k::iq_block_bytes(t);
                  uint32_t header[2];
                  std::memcpy(header, p, sizeof(header));
                  sw = (static_cast<int>(iq4xs_scale_code(header[0], header[1], jc)) - 32) * 0.5f;
                  for (int j = 0; j < 32; ++j) {
                    const int pair = p[k::iq::kIq4xsQs + 16 * jc + j / 2];
                    w[j] = k::iq::kvalues_iq4nl[(pair >> (4 * (j & 1))) & 15];
                  }
                } else if (t == T::q6_k) {
                  const uint8_t *p = raw.data() + sb * k::iq_block_bytes(t);
                  sw = 0.5f * static_cast<int8_t>(p[k::iq::kQ6kScales + 2 * jc]);
                  sw1 = 0.5f * static_cast<int8_t>(p[k::iq::kQ6kScales + 2 * jc + 1]);
                  for (int j = 0; j < 32; j += 4) {
                    uint32_t ql, qh;
                    std::memcpy(&ql, p + k::iq::kQ6kQl + 64 * (jc / 4) + 32 * (jc & 1) + j, 4);
                    std::memcpy(&qh, p + k::iq::kQ6kQh + 32 * (jc / 4) + j, 4);
                    const uint32_t word = iq_q6k_codes(ql, qh, jc);
                    std::memcpy(w + j, &word, 4);
                  }
                } else {
                  const uint8_t *p = raw.data() + sb * k::iq_block_bytes(t);
                  uint32_t sc, mn;
                  iq_q4k_fields(p + k::iq::kQ4kScales, jc, sc, mn);
                  sw = 0.5f * sc, minimum = 0.25f * mn;
                  for (int j = 0; j < 32; j += 4) {
                    uint32_t word;
                    std::memcpy(&word, p + k::iq::kQ4kQs + 32 * (jc / 2) + j, 4);
                    word = iq_q4k_codes(word, jc);
                    std::memcpy(w + j, &word, 4);
                  }
                }
                for (int m = 0; m < MR; ++m) {
                  const int r = idx[m];
                  int dot[2] = {}, sum = 0;
                  for (int j = 0; j < 32; ++j) {
                    const int a = x[r * K + g * 32 + j];
                    dot[j / 16] += a * w[j];
                    sum += a;
                  }
                  const float d = scale[r * (K / 32) + g];
                  if (t == T::q3_k || t == T::q6_k) acc[m][jc] += dot[0] * (sw * d) + dot[1] * (sw1 * d);
                  else acc[m][jc] = decode_dot(t, dot[0] + dot[1], sw, d, acc[m][jc], minimum, sum);
                }
              }
              for (int m = 0; m < MR; ++m) {
                if (m >= live) {
                  ok &= idx[m] == idx[live - 1];
                  continue;
                }
                auto &a = acc[m];
                const int r = idx[m];
                const float v = ((a[0] + a[4]) + (a[2] + a[6])) + ((a[1] + a[5]) + (a[3] + a[7]));
                got[u * pitch + r] = v;
                // Wide decode writes partials for combine_terms instead of SLM picks.
                if (!direct) continue;
                int rank = 0;
                for (int other : slot[r]) rank += other < u;
                if (rank < topk) picks[r][rank] = v;
                else ok = false;
              }
            };
            for (int pass_id = 0; lo && pass_id < max_rows / 8; ++pass_id) {
              switch (iq_decode_width_mr(__builtin_popcount(lo))) {
                case 1: pass.operator()<1>(); break;
                case 2: pass.operator()<2>(); break;
                case 4: pass.operator()<4>(); break;
                case 8: pass.operator()<8>(); break;
                default: ok = false; lo = 0;
              }
            }
            ok &= !lo;
          }
          ok &= std::memcmp(ref.data(), got.data(), ref.size() * sizeof(float)) == 0;
          for (int r = 0; r < rows; ++r) {
            float a = 0.f, b = 0.f;
            // Reference combine_terms fetches four slots at a time. The
            // fused reduction reads one slot at a time in the same order.
            for (int base = 0; base < topk; base += 4)
              for (int j = base; j < std::min(base + 4, topk); ++j)
                a = std::fma(ref[slot[r][j] * pitch + r], (j + 1) / 21.f, a);
            for (int j = 0; j < topk; ++j) {
              const float v = direct ? picks[r][j] : got[slot[r][j] * pitch + r];
              b = std::fma(v, (j + 1) / 21.f, b);
            }
            a += (r - 3) / 11.f;
            b += direct ? (r - 3) / 11.f : got[shared_slot * pitch + r];
            const float ab = bf16_round(a), bb = bf16_round(b);
            ok &= std::memcmp(&a, &b, sizeof(a)) == 0 && std::memcmp(&ab, &bb, sizeof(ab)) == 0;
          }
          CHECK(ok, "TP%d %s %s R=%d grouped partials and weighted output differ", cards, type_name(t), down ? "down" : "gate/up", rows);
        }
      }
    }
  }
}

// Check the list partition, SLM budget and legacy padded records used as a reference below.
void check_p5c_moe_rows_int8() {
  // 1. Hot-expert partition [0, hot_rows) into 256-row entries + [hot_rows, count) into blk_rows blocks.
  {
    bool part_ok = true;
    for (int blk_rows : {32, 64}) {
      for (int count = 0; count <= 1024; ++count) {
        const int nh = k::iqk::iq_hot_blocks(count);
        const int hot_rows = std::min(count, nh * k::iqk::kInt8HotBlkRows);
        const int rem = count - hot_rows;
        const int nb = (rem + blk_rows - 1) / blk_rows;
        if (count < k::iqk::kInt8HotThreshold) part_ok &= (nh == 0);
        else part_ok &= (nh >= 1 && nh * k::iqk::kInt8HotThreshold <= count);
        int covered = 0;
        for (int j = 0; j < nh; ++j) {
          const int p0 = j * k::iqk::kInt8HotBlkRows;
          const int n = std::min(k::iqk::kInt8HotBlkRows, count - p0);
          part_ok &= (p0 == covered && n >= k::iqk::kInt8HotThreshold && n <= k::iqk::kInt8HotBlkRows);
          covered += n;
        }
        part_ok &= (covered == hot_rows);
        for (int j = 0; j < nb; ++j) {
          const int p0 = hot_rows + j * blk_rows;
          const int n = std::min(blk_rows, rem - j * blk_rows);
          part_ok &= (p0 == covered && n >= 1 && n <= blk_rows);
          covered += n;
        }
        part_ok &= (covered == count);
      }
    }
    CHECK(part_ok && k::iqk::iq_hot_blocks(64) == 0 && k::iqk::iq_hot_blocks(65) == 1,
          "persistent list starts at row 65 and covers each position once");
  }

  // 2. The persistent projection uses one SLM buffer. Smaller tiles use two.
  {
    constexpr uint32_t kTabMax = 8192u;
    bool slm_ok = true;
    for (int nt : {1, 2, 4, 8, 16}) {
      const uint32_t buf = static_cast<uint32_t>(nt * (nt == 16 ? k::iqk::kInt8WideTileStride : k::iqk::kInt8SbTileStride));
      const uint32_t raw = kTabMax + (nt >= 8 ? 1u : 2u) * buf;
      const uint32_t slm = raw < 4096u ? 4096u : raw;
      slm_ok &= slm <= 65536u && (nt > 1 || slm < 32768u);
    }
    CHECK(slm_ok, "SLM capacity for NT=1,2,4,8,16 and at least two small groups per 64 KiB");
  }

  // 3. Fused SwiGLU -> INT8 + scale 64-byte sc.h record round-trip, pad-column zero preservation, and r>=n zeroing.
  {
    std::mt19937 rng(50200);
    std::normal_distribution<float> nd(0.f, 1.5f);
    bool rec_ok = true;
    for (int cards : {2, 4, 8}) {
      for (bool dn_il : {false, true}) {
        const auto dn_t = dn_il ? k::IqType::iq4_xs : k::IqType::iq2_xxs;
        const auto l = k::iq_tp_layout(H, I, cards, k::IqType::iq1_s, dn_t);
        const int dn_k = l.dn_k(), inter_c = l.inter_c();
        constexpr int kLiveRows = 5, kTileRows = 16;  // sparse expert with 11 empty rows (r >= n)
        for (int card = 0; card < cards; ++card) {
          const int hoff = l.h_off(card);
          // Backing sc.h buffer: kLiveRows x dn_k bf16 elements = kLiveRows x (dn_k / 2) u32 words, sentinel-filled.
          std::vector<uint32_t> hbuf(static_cast<size_t>(kLiveRows) * (dn_k / 2), 0xdeadbeefu);
          std::vector<float> src_h(static_cast<size_t>(kLiveRows) * inter_c);
          for (float &v : src_h) v = bf16_round(nd(rng));

          // Mirror gate_up fused epilogue: tiles writing 64-byte records at hoff + tile_col0 + g * 32,
          // and tile 0 zeroing pad columns iq_pad_column(z, hoff, inter_c).
          const int width = k::iqk::iq_gate_threads(inter_c) * 8;
          const int tiles = (inter_c + width - 1) / width;
          for (int tile = 0; tile < tiles; ++tile) {
            const int tile_col0 = tile * width;
            const int tile_groups = std::min(width, inter_c - tile_col0) / 32;
            for (int r = 0; r < kLiveRows; ++r) {
              uint32_t *dst_row = hbuf.data() + (static_cast<size_t>(r) * dn_k + hoff + tile_col0) / 2;
              for (int g = 0; g < tile_groups; ++g) {
                int8_t q[32];
                float d = 0.f;
                k::iqk::iq_quant32_host(src_h.data() + static_cast<size_t>(r) * inter_c + tile_col0 + g * 32, dn_il, q, d);
                uint32_t rec[k::iqk::kInt8HRecordU32];
                k::iqk::iq_h_record_pack_host(q, d, rec);
                std::memcpy(dst_row + static_cast<size_t>(g) * k::iqk::kInt8HRecordU32, rec, k::iqk::kInt8HRecordBytes);
              }
            }
            if (l.h_pad > 0 && tile == 0) {
              for (int r = 0; r < kLiveRows; ++r)
                for (int z = 0; z < l.h_pad; z += 32) {
                  const int col = k::iqk::iq_pad_column(z, hoff, inter_c);
                  std::memset(hbuf.data() + (static_cast<size_t>(r) * dn_k + col) / 2, 0, k::iqk::kInt8HRecordBytes);
                }
            }
          }

          // Verify all pad columns are exact zero (required by test_moe_iq_ds.cpp).
          for (int r = 0; r < kLiveRows; ++r) {
            for (int z = 0; z < l.h_pad; z += 32) {
              const int col = k::iqk::iq_pad_column(z, hoff, inter_c);
              const uint32_t *p = hbuf.data() + (static_cast<size_t>(r) * dn_k + col) / 2;
              for (int w = 0; w < k::iqk::kInt8HRecordU32; ++w) rec_ok &= (p[w] == 0u);
            }
          }

          // Mirror down iq_dp_stage over every SB and every row 0..15 (checking live unpack + r>=n zeroing).
          const int k_lo = l.h_pad > 0 ? hoff : 0, k_hi = k_lo + inter_c;
          for (int sb = 0; sb < l.dn_nb(); ++sb) {
            const auto ch = k::iqk::iq_sb_live_chunks(sb, k_lo, k_hi);
            if (!ch.any()) continue;
            for (int r = 0; r < kTileRows; ++r) {
              for (int jc = ch.lo; jc < ch.hi; ++jc) {
                int8_t got_q[32] = {};
                float got_d = 0.f;
                if (r < kLiveRows) {
                  const uint32_t *src_rec = hbuf.data() + (static_cast<size_t>(r) * dn_k + sb * 256 + jc * 32) / 2;
                  k::iqk::iq_h_record_unpack_host(src_rec, got_q, got_d);
                  int8_t ref_q[32];
                  float ref_d = 0.f;
                  const int col_local = sb * 256 + jc * 32 - hoff;
                  k::iqk::iq_quant32_host(src_h.data() + static_cast<size_t>(r) * inter_c + col_local, dn_il, ref_q, ref_d);
                  rec_ok &= (std::memcmp(got_q, ref_q, 32) == 0 && std::memcmp(&got_d, &ref_d, 4) == 0);
                } else {
                  for (int i = 0; i < 32; ++i) rec_ok &= (got_q[i] == 0);
                  rec_ok &= (got_d == 0.f);
                }
              }
            }
          }
        }
      }
    }
    CHECK(rec_ok, "Fused SwiGLU->INT8+scale 64B sc.h record bit-exact round-trip (TP2/4/8, IL=false/true), pad & r>=n zeroing");
  }
}

// P9 host parity: direct per-chunk decoders for MXFP4 (native + P8-B packed), Q3_K (native + compact),
// IQ3_S (native + compact), and IQ3_XXS match iq_dequant_row bit-for-bit across GATE_UP and TP4/TP8 DOWN.
void check_p9_direct_chunk_decoders() {
  std::mt19937 rng(90200);
  auto rand_fp16 = [&]() -> uint16_t {
    static constexpr uint16_t kVals[] = {0x3800u, 0x3c00u, 0x3400u, 0xbc00u, 0x3000u, 0x4000u, 0x3a00u, 0xb800u};
    return kVals[rng() % 8];
  };

  // 1. MXFP4 native & P8-B E8M0 packed (GATE_UP 160 blocks + TP8 9 blocks + TP4 18 blocks, palette & raw panels).
  {
    bool ok = true;
    for (int blocks : {160, 9, 18}) {
      constexpr int kRows = 64;  // 2 full 32-row panels: panel 0 uses <= 4 scales (palette), panel 1 uses > 4 (raw)
      const uint32_t row_bytes = static_cast<uint32_t>(blocks * 17);
      std::vector<uint8_t> native(static_cast<size_t>(kRows) * row_bytes);
      static constexpr uint8_t kPal[4] = {120, 123, 126, 129};
      for (int r = 0; r < kRows; ++r) {
        for (int b = 0; b < blocks; ++b) {
          uint8_t *p = native.data() + static_cast<size_t>(r) * row_bytes + static_cast<size_t>(b) * 17u;
          p[0] = r < 32 ? kPal[(r + b) % 4] : static_cast<uint8_t>((r + b) % 10 == 0 ? (b % 2) : (118 + (r + b) % 12));
          for (int i = 1; i < 17; ++i) p[i] = static_cast<uint8_t>(rng());
        }
      }
      const size_t need = k::mxgpu::measure(native.data(), row_bytes, kRows, blocks);
      std::vector<uint8_t> packed(need, 0);
      k::mxgpu::pack(native.data(), row_bytes, kRows, blocks, packed.data(), packed.size());

      const int nb = (blocks + 7) / 8;
      const int k_hi = blocks * 32;
      std::vector<float> ref(static_cast<size_t>(k_hi));
      for (int r = 0; r < kRows; ++r) {
        k::iq_dequant_row(k::IqType::mxfp4, native.data() + static_cast<size_t>(r) * row_bytes, ref.data(), k_hi);
        for (int sb = 0; sb < nb; ++sb) {
          const auto ch = k::iqk::iq_sb_live_chunks(sb, 0, k_hi);
          for (int jc = ch.lo; jc < ch.hi; ++jc) {
            for (bool is_packed : {false, true}) {
              int8_t w[32];
              float sw = 0.f;
              k::iqk::iq_chunk_decode_mxfp4_host(is_packed ? packed.data() : native.data(), row_bytes, is_packed, r, sb, jc, w, sw);
              float got[32];
              for (int i = 0; i < 32; ++i) got[i] = static_cast<float>(w[i]) * sw;
              const int off = (sb * 8 + jc) * 32;
              ok &= (std::memcmp(got, ref.data() + off, sizeof(got)) == 0);
            }
          }
        }
      }
    }
    CHECK(ok, "P9 MXFP4 direct per-chunk decoder: 0-bit drift vs iq_dequant_row (native & P8-B palette/raw, GU & TP4/TP8 DOWN)");
  }

  // 2. Q3_K and IQ3_S native (110 B) + compact DOWN (TP8 132 B, TP4 260 B) across all cards & live chunks.
  {
    bool ok_q3k = true, ok_iq3s = true;
    for (k::IqType t : {k::IqType::q3_k, k::IqType::iq3_s}) {
      bool &ok = (t == k::IqType::q3_k) ? ok_q3k : ok_iq3s;
      for (int cards : {4, 8}) {
        const auto l = k::iq_tp_layout(H, I, cards, t, t, true);
        const int nb = l.dn_nb();
        const int dn_k = l.dn_k();
        std::vector<uint8_t> nat_row(static_cast<size_t>(nb) * 110u);
        std::vector<uint8_t> cmp_row(static_cast<size_t>(l.device_dn_row_bytes()), 0);
        std::vector<float> ref(static_cast<size_t>(dn_k));
        for (int card = 0; card < cards; ++card) {
          for (auto &byte : nat_row) byte = static_cast<uint8_t>(rng());
          for (int b = 0; b < nb; ++b) {
            const uint16_t d = rand_fp16();
            std::memcpy(nat_row.data() + static_cast<size_t>(b) * 110u + (t == k::IqType::q3_k ? 108u : 0u), &d, 2);
          }
          k::iq_pack_down_row(l, card, nat_row.data(), cmp_row.data());
          k::iq_dequant_row(t, nat_row.data(), ref.data(), dn_k);
          const int k_lo = l.h_off(card), k_hi = k_lo + l.inter_c();
          for (int sb = 0; sb < nb; ++sb) {
            const auto ch = k::iqk::iq_sb_live_chunks(sb, k_lo, k_hi);
            for (int jc = ch.lo; jc < ch.hi; ++jc) {
              const int off = (sb * 8 + jc) * 32;
              for (bool compact : {false, true}) {
                const uint8_t *src = compact ? cmp_row.data() : nat_row.data();
                const uint32_t stride = compact ? static_cast<uint32_t>(l.device_dn_row_bytes())
                                                : static_cast<uint32_t>(l.dn_row_bytes());
                int8_t w[32];
                float got[32];
                if (t == k::IqType::q3_k) {
                  float sw0 = 0.f, sw1 = 0.f;
                  k::iqk::iq_chunk_decode_q3k_host(src, stride, compact, sb, jc, w, sw0, sw1);
                  for (int i = 0; i < 16; ++i) got[i] = static_cast<float>(w[i]) * sw0;
                  for (int i = 16; i < 32; ++i) got[i] = static_cast<float>(w[i]) * sw1;
                } else {
                  float sw = 0.f;
                  k::iqk::iq_chunk_decode_iq3s_host(src, stride, compact, sb, jc, w, sw);
                  for (int i = 0; i < 32; ++i) got[i] = static_cast<float>(w[i]) * sw;
                }
                ok &= (std::memcmp(got, ref.data() + off, sizeof(got)) == 0);
              }
            }
          }
        }
      }
    }
    CHECK(ok_q3k, "P9 Q3_K direct per-chunk decoder: 0-bit drift vs iq_dequant_row (native 110B & compact TP4/TP8 DOWN)");
    CHECK(ok_iq3s, "P9 IQ3_S direct per-chunk decoder: 0-bit drift vs iq_dequant_row (native 110B & compact TP4/TP8 DOWN)");
  }

  // 3. IQ3_XXS direct per-chunk decoder (98 B super-blocks) across GATE_UP & TP8 DOWN live chunks.
  {
    bool ok = true;
    constexpr int kBlocks = 4;
    std::vector<uint8_t> nat_row(static_cast<size_t>(kBlocks) * 98u);
    for (auto &byte : nat_row) byte = static_cast<uint8_t>(rng());
    for (int b = 0; b < kBlocks; ++b) {
      const uint16_t d = rand_fp16();
      std::memcpy(nat_row.data() + static_cast<size_t>(b) * 98u, &d, 2);
    }
    std::vector<float> ref(static_cast<size_t>(kBlocks) * 256u);
    k::iq_dequant_row(k::IqType::iq3_xxs, nat_row.data(), ref.data(), kBlocks * 256);
    for (int sb = 0; sb < kBlocks; ++sb) {
      for (int jc = 0; jc < 8; ++jc) {
        int8_t w[32];
        float sw = 0.f;
        k::iqk::iq_chunk_decode_iq3xxs_host(nat_row.data(), sb, jc, w, sw);
        float got[32];
        for (int i = 0; i < 32; ++i) got[i] = static_cast<float>(w[i]) * sw;
        ok &= (std::memcmp(got, ref.data() + (sb * 8 + jc) * 32, sizeof(got)) == 0);
      }
    }
    CHECK(ok, "P9 IQ3_XXS direct per-chunk decoder: 0-bit drift vs iq_dequant_row across all chunks");
  }
}

// Compare all scale fields and nibble pairs against the scalar GGUF decoder.
// Match the K32 lane order with the activation packer used by IQ4_XS.
void check_direct_iq4xs() {
  using namespace k::iqk;
  float x[32];
  for (int j = 0; j < 32; ++j) x[j] = static_cast<float>(4 * j + 3);
  int8_t q[32];
  float dx;
  iq_quant32_host(x, true, q, dx);
  bool exact = dx == 1.f;
  for (int it = 0; it < 256; ++it) {
    uint8_t raw[136] = {};
    const uint16_t d = it & 1 ? 0xb934u : 0x37f3u;
    std::memcpy(raw, &d, sizeof(d));
    for (int g = 0; g < 8; ++g) {
      const int code = (it + 7 * g) & 63;
      raw[k::iq::kIq4xsScalesH + g / 4] |= (code >> 4) << (2 * (g % 4));
      raw[k::iq::kIq4xsScalesL + g / 2] |= (code & 15) << (4 * (g % 2));
      for (int i = 0; i < 16; ++i)
        raw[k::iq::kIq4xsQs + 16 * g + i] = static_cast<uint8_t>(it + 13 * g + 3 * i);
    }
    float ref[256];
    k::iq_dequant_row(k::IqType::iq4_xs, raw, ref, 256);
    uint32_t header[2];
    std::memcpy(header, raw, sizeof(header));
    for (int g = 0; g < 8; ++g) {
      const float scale = (static_cast<float>(iq4xs_scale_code(header[0], header[1], g)) - 32.f) *
                          iq_fp16_to_fp32_host(static_cast<uint16_t>(header[0]));
      for (int j = 0; j < 32; ++j) {
        const auto pair = raw[k::iq::kIq4xsQs + 16 * g + j / 2];
        const float result = scale * k::iq::kvalues_iq4nl[(pair >> (4 * (j % 2))) & 15];
        const int lane = j / 2 + 16 * (j % 2);
        exact &= q[j] == x[lane] && std::memcmp(&result, ref + 32 * g + lane, sizeof(float)) == 0;
      }
    }
  }
  CHECK(exact, "direct IQ4_XS scales, signed codes and activation pair order match GGUF");
}

// Exercise the paired kernel's dword operations against the independent GGUF decoder.
void check_prefill_k_decoders() {
  using namespace k::iqk;
  std::mt19937 rng(11003);
  auto load = [](const uint8_t *p) {
    uint32_t v;
    std::memcpy(&v, p, sizeof(v));
    return v;
  };
  for (auto type : {k::IqType::q4_k, k::IqType::q6_k}) {
    bool exact = true;
    for (int it = 0; it < 128; ++it) {
      uint8_t raw[210];
      for (auto &v : raw) v = it < 2 ? (it ? 255 : 0) : static_cast<uint8_t>(rng());
      const bool q4 = type == k::IqType::q4_k;
      const uint16_t half = 0x3800u, quarter = 0x3400u;
      std::memcpy(raw + (q4 ? k::iq::kQ4kD : k::iq::kQ6kD), &half, 2);
      if (q4) std::memcpy(raw + k::iq::kQ4kDmin, &quarter, 2);
      float ref[256], got[256];
      k::iq_dequant_row(type, raw, ref, 256);
      for (int g = 0; g < 8; ++g) {
        uint32_t sc = 0, mn = 0;
        if (q4) iq_q4k_fields(raw + k::iq::kQ4kScales, g, sc, mn);
        for (int j = 0; j < 32; j += 4) {
          const uint32_t codes = q4
              ? iq_q4k_codes(load(raw + k::iq::kQ4kQs + 32 * (g / 2) + j), g)
              : iq_q6k_codes(load(raw + k::iq::kQ6kQl + 64 * (g / 4) + 32 * (g & 1) + j),
                             load(raw + k::iq::kQ6kQh + 32 * (g / 4) + j), g);
          int8_t w[4];
          std::memcpy(w, &codes, sizeof(w));
          const auto s = static_cast<int8_t>(raw[k::iq::kQ6kScales + 2 * g + j / 16]);
          for (int l = 0; l < 4; ++l)
            got[32 * g + j + l] = q4 ? 0.5f * sc * w[l] - 0.25f * mn : 0.5f * s * w[l];
        }
      }
      exact &= std::memcmp(got, ref, sizeof(got)) == 0;
    }
    CHECK(exact, "paired K32 decoder type %d matches all GGUF weights", static_cast<int>(type));
  }
}

// Compare the shared VNNI4 B tile against two independent scalar dots. Source
// rows repeat across experts and a short final tile must contribute zero.
void check_prefill_prequant() {
  using namespace k::iqk;
  static_assert(kIqXWords == 72);
  constexpr int rows = 7, groups = H / 32, live = 13;
  std::mt19937 rng(11001);
  std::vector<float> x(rows * H);
  for (float &v : x) v = bf16_round((static_cast<int>(rng() % 1025) - 512) * 0.03125f);
  // All zero and exact half-integer ties with a unit scale.
  std::fill_n(x.data(), 32, 0.f);
  x[32] = 127.f;
  for (int j = 1; j < 32; ++j) x[32 + j] = j - 16.5f;

  for (bool il : {false, true}) {
    std::vector<uint32_t> packed(rows * GB * kIqXWords + 1, 0xdeadbeefu);
    for (int r = 0; r < rows; ++r) {
      for (int sb = 0; sb < GB; ++sb) {
        uint32_t *dst = packed.data() + iq_prequant_offset(r, GB, sb);
        for (int jc = 0; jc < 8; ++jc) {
          int8_t q[32];
          float d;
          iq_quant32_host(x.data() + r * H + sb * 256 + jc * 32, il, q, d);
          std::memcpy(dst + jc * 8, q, sizeof(q));
          std::memcpy(dst + 64 + jc, &d, sizeof(d));
        }
      }
    }
    bool exact = packed.back() == 0xdeadbeefu;
    float got[2][128] = {}, ref[2][128] = {};
    for (int g = 0; g < groups; ++g) {
      uint8_t b[512] = {};
      float scales[16] = {};
      for (int r = 0; r < live; ++r) {
        const int src = (5 * r + 3) % rows;
        const int jc = g % 8;
        const auto off = iq_prequant_offset(src, GB, g / 8);
        exact &= off == static_cast<size_t>(src * GB + g / 8) * 72;
        const uint32_t *sb = packed.data() + off;
        std::memcpy(&scales[r], sb + 64 + jc, sizeof(float));
        for (int j = 0; j < 8; ++j) std::memcpy(b + iq_vnni4_byte_off(r, j), sb + jc * 8 + j, 4);
      }
      for (int half = 0; half < 2; ++half) {
        int8_t w[8 * 32];
        for (auto &v : w) v = static_cast<int8_t>(static_cast<int>(rng() % 31) - 15);
        int32_t dot[128];
        iq_dpas_s8_host(w, b, dot);
        for (int r = 0; r < 16; ++r) {
          int8_t q[32] = {};
          float d = 0.f;
          if (r < live) {
            const int src = (5 * r + 3) % rows;
            iq_quant32_host(x.data() + src * H + g * 32, false, q, d);
          }
          exact &= std::memcmp(&d, &scales[r], sizeof(d)) == 0;
          for (int m = 0; m < 8; ++m) {
            int32_t sum = 0;
            for (int j = 0; j < 32; ++j) sum += w[m * 32 + j] * q[il ? j / 2 + (j % 2) * 16 : j];
            const int idx = m * 16 + r;
            exact &= sum == dot[idx];
            got[half][idx] += static_cast<float>(dot[idx]) * scales[r];
            ref[half][idx] += static_cast<float>(sum) * d;
          }
        }
      }
    }
    CHECK(exact && std::memcmp(got, ref, sizeof(got)) == 0, "paired K32 dots and FP32 accumulation, interleave=%d", il);
  }
}

// One weight chunk serves all 16-row tiles in the block. Compare the
// staged VNNI4 path with independent row dots in the original K order.
void check_prefill_strips() {
  using namespace k::iqk;
  constexpr int groups = 8;
  std::mt19937 rng(14004);
  int8_t w[groups][8 * 32];
  for (auto &chunk : w)
    for (auto &v : chunk) v = static_cast<int8_t>(static_cast<int>(rng() % 255) - 127);

  for (int count : {1, 16, 17, 32, 33, 64, 65, 96, 128, 129, 160, 256, 300, 321, 512}) {
    const int blocks = iq_hot_blocks(count);
    const int hot = std::min(count, blocks * kInt8HotBlkRows);
    std::vector<int8_t> x(count * 256);
    for (auto &v : x) v = static_cast<int8_t>(static_cast<int>(rng() % 255) - 127);
    std::vector<float> got(count * 8), ref(count * 8);
    bool exact = true;
    int loads = 0;
    for (int first = 0; first < count;) {
      const int n = std::min(first < hot ? kInt8HotBlkRows : 64, count - first);
      const int nt = iq_dp_nt_for_rows(n);
      exact &= nt == (n <= 16 ? 1 : n <= 32 ? 2 : n <= 64 ? 4 : n <= 128 ? 8 : 16);
      if (!exact) break;
      // NT=16 stages the super-block in two halves of four chunks.
      const bool wide = nt == 16;
      const int stride = wide ? kInt8WideTileStride : kInt8SbTileStride;
      const int chunks = wide ? kInt8WideChunks : kInt8ChunksPerSb;
      std::vector<uint8_t> slm(nt * stride);
      const int items = iq_gate_threads(I / 8) * (wide ? 4 : nt == 8 ? 2 : 1);
      for (int g = 0; g < groups; ++g) {
        const int base = g / chunks * chunks;
        if (g == base) {
          for (int j = 0; j < items; ++j) {
            for (int r = j; r < n; r += items) {
              for (int kq = 0; kq < chunks * 8; ++kq) {
                const size_t off = wide ? static_cast<size_t>(r / 16) * stride + r % 16 * 4 + kq * 64 : iq_vnni4_byte_off(r, kq);
                std::memcpy(slm.data() + off, x.data() + (first + r) * 256 + (base * 8 + kq) * 4, 4);
              }
            }
          }
        }
        ++loads;
        const float sw = (g - 3.5f) / 41.f;
        for (int t = 0; t * 16 < n; ++t) {
          int32_t dot[128];
          iq_dpas_s8_host(w[g], slm.data() + t * stride + (g - base) * kInt8TileBytes, dot);
          for (int j = 0; j < 16 && t * 16 + j < n; ++j) {
            const int r = first + t * 16 + j;
            for (int m = 0; m < 8; ++m) {
              int32_t scalar = 0;
              for (int i = 0; i < 32; ++i) scalar += x[r * 256 + g * 32 + i] * w[g][m * 32 + i];
              const int at = r * 8 + m;
              got[at] = std::fma(static_cast<float>(dot[m * 16 + j]), sw, got[at]);
              ref[at] = std::fma(static_cast<float>(scalar), sw, ref[at]);
            }
          }
        }
      }
      first += n;
    }
    CHECK(exact && loads == groups * ((count + 255) / 256) &&
              std::memcmp(got.data(), ref.data(), count * 8 * sizeof(float)) == 0,
          "persistent K32 reuse and adaptive tiles for M=%d", count);

    // A single routed expert can bypass sc.y only after BF16 rounding.
    bool same = true;
    for (size_t i = 0; i < got.size(); ++i) {
      const float weight = 0.376123f;
      const float prior = (i & 1) ? -17.1234f : 0.f;
      uint32_t bits;
      std::memcpy(&bits, &ref[i], sizeof(bits));
      const uint32_t tail = bits & 65535u;
      uint16_t staged = static_cast<uint16_t>(bits >> 16);
      if (tail > 32768u || (tail == 32768u && (staged & 1))) ++staged;
      bits = static_cast<uint32_t>(staged) << 16;
      float v;
      std::memcpy(&v, &bits, sizeof(v));
      const float via_y = v * weight + prior;
      const float direct = bf16_round(got[i]) * weight + prior;
      same &= std::memcmp(&via_y, &direct, sizeof(float)) == 0;
    }
    CHECK(same, "singleton direct down preserves staged BF16 and FP32 prior for M=%d", count);
  }
}

// Model the handoff between MoE and the next layer without SYCL. AG
// writes 128 columns per rank. Each mHC group then reads 160 columns.
void check_deferred_moe() {
  constexpr int H = 5120;
  // Two mHC work buffers, 16 bytes per row of previous pre-weights,
  // 256 bytes of partial sums and a separate cache line for the flag.
  constexpr int work = H * sizeof(float), capacity = k::kStepRows32;
  constexpr int sums = work + 16 * capacity, slm = sums + 256 + 64;
  static_assert(slm == 21312 && sums % 64 == 0 && slm <= 32 * 1024);
  int transitions = 0;
  for (int l = 0; l < 40; ++l)
    transitions += l + 1 < 40 && l + 1 != 1 && l + 1 != 15;
  CHECK(transitions == 37, "skip the final layer and both Engram entries");
  std::mt19937 rng(1737);
  for (int cards : {4, 8}) {
    for (int rows = cards == 4 ? 1 : 2; rows <= capacity; ++rows) {
      const int n = rows * H;
      std::vector<float> src(cards * n), ref(n), block(n);
      std::vector<int> visits(n);
      for (float &x : src) x = static_cast<float>(static_cast<int>(rng() % 65536) - 32768) / 16384.f;
      if (rows == 1) {
        src[0] = 1.003f;
        src[n] = -1.f;
        src[2 * n] = src[3 * n] = 0.f;
      }
      auto value = [&](int rank, int i) {
        const float x = src[rank * n + i];
        return rows == 1 ? x : bf16_round(x);
      };
      auto sum = [&](int first, int owner, int i) {
        auto term = [&](int peer) { return value(first + (owner ^ peer), i); };
        return bf16_round((term(0) + term(1)) + (term(2) + term(3)));
      };
      for (int i = 0; i < n; ++i) {
        ref[i] = sum(0, 0, i);
        if (cards == 8) ref[i] = bf16_round(ref[i] + sum(4, 0, i));
      }
      if (cards == 8) {
        for (int owner = 0; owner < 4; ++owner)
          for (int at = 0; at < n / 4; ++at) {
            const int i = (at / 128 * 4 + owner) * 128 + at % 128;
            block[i] = bf16_round(sum(0, owner, i) + sum(4, owner, i));
            ++visits[i];
          }
      } else {
        for (int item = 0; item < 320; ++item)
          for (int tile = item; tile < rows * 40; tile += 320)
            for (int lane = 0; lane < 128; ++lane) {
              const int i = tile * 128 + lane;
              block[i] = sum(0, tile & 3, i);
              ++visits[i];
            }
        if (rows == 1) CHECK(block[0] != 0.f, "TP4 single row keeps the FP32 hop 1 input");
      }
      bool exact = true;
      for (int row = 0; row < rows; ++row)
        for (int group = 0; group < 32; ++group)
          for (int col = 0; col < 160; ++col) {
            const int i = row * H + group * 160 + col;
            exact &= visits[i] == 1 && std::memcmp(&ref[i], &block[i], sizeof(float)) == 0;
          }
      CHECK(exact, "TP%d R=%d deferred MoE preserves every wire value and visits every mHC column once", cards, rows);
    }
  }
}

void check_cpu_masks() {
  static_assert(k::kMoeCpuRows == 64 && k::kMoeCpuMax == 6 * k::kMoeCpuRows);
  alignas(64) k::MoeCpuMail mail{};
  mail.rows = 32;
  mail.mask[0] = 0x80000001u;
  mail.mask_hi[0] = UINT32_MAX;
  CHECK(mail.pitch() == 32 && mail.row_mask(0) == 0x80000001u, "32-row request ignores stale high bits");
  for (int rows = 33; rows <= 64; ++rows) {
    mail.rows = rows;
    mail.n = rows * 6;
    mail.blob[0] = 0x123456789abcdef0ull;
    // Six distinct experts per row fills all 384 slots at 64 rows.
    for (int i = 0; i < mail.n; ++i) {
      const int r = i / 6;
      const uint32_t bit = uint32_t{1} << (r % 32);
      mail.mask[i] = r < 32 ? bit : 0;
      mail.mask_hi[i] = r < 32 ? 0 : bit;
    }
    bool ok = mail.blob[0] == 0x123456789abcdef0ull;
    uint64_t all = 0;
    for (int i = 0; i < mail.n; ++i) {
      const uint64_t mask = mail.row_mask(i);
      ok &= mask == (uint64_t{1} << (i / 6));
      all |= mask;
    }
    mail.mask[0] = static_cast<uint32_t>(all);
    mail.mask_hi[0] = static_cast<uint32_t>(all >> 32);
    CHECK(ok && mail.pitch() == 64 && all == (UINT64_MAX >> (64 - rows)) && mail.row_mask(0) == all,
          "%d rows pack each pick and the shared expert without overflow", rows);
    mail.mask_hi[0] = UINT32_MAX;
    CHECK(mail.row_mask(0) == all, "%d rows ignore inactive high bits", rows);
  }
}

void check_cpu_jobs() {
  constexpr int hidden = 256, inter = 256, cards = 8, ic = inter / cards, rows = 64;
  constexpr int tiles = hidden / 16, total = rows * tiles;
  constexpr auto isa = k::MoeCpuIsa::none;
  constexpr float clamp = 10.f;
  const auto l = k::iq_tp_layout(hidden, inter, cards, k::IqType::mxfp4, k::IqType::mxfp4);
  std::mt19937 rng(16003);
  std::vector<uint8_t> blob(l.bytes);
  for (auto &v : blob) v = static_cast<uint8_t>(rng());
  for (size_t i = 0; i < blob.size(); i += 17) blob[i] = static_cast<uint8_t>(120 + rng() % 4);
  auto view = k::iq_view(l, blob.data());
  std::vector<uint16_t> x(rows * hidden), h(rows * ic);
  for (auto &v : x) v = static_cast<uint16_t>((0x3e00u + rng() % 256) | (rng() & 0x8000u));
  std::vector<float> ref(rows * hidden), got(ref.size());
  const uint16_t *xr[rows], *hr[rows];
  uint16_t *hg[rows];
  float *yr[rows];
  for (int r = 0; r < rows; ++r) {
    xr[r] = x.data() + r * hidden;
    hr[r] = hg[r] = h.data() + r * ic;
    yr[r] = ref.data() + r * hidden;
  }
  k::moe_cpu_iq_gate_up_rows(isa, l, view, clamp, xr, rows, 0, ic / 16, hg);
  auto down = [&](int job) {
    const int r = job / tiles, t = job % tiles;
    k::moe_cpu_iq_down_rows(isa, l, view, hr + r, 1, t, t + 1, yr + r);
  };
  for (int j = 0; j < total; ++j) down(j);
  CHECK(std::any_of(ref.begin(), ref.end(), [](float v) { return v != 0.f; }), "MXFP4 reference has nonzero output");
  for (int r = 0; r < rows; ++r) yr[r] = got.data() + r * hidden;

  // Simulate up to 96 workers. Finish each wave of claims in reverse order.
  for (int workers = 1; workers <= 96; ++workers) {
    std::atomic<int> next{0};
    std::vector<k::RowRange> wave(workers);
    std::fill(got.begin(), got.end(), -12345.f);
    int done = 0;
    bool ok = true;
    while (done < total && ok) {
      const int before = done;
      for (auto &jobs : wave) {
        jobs = k::moe_cpu_claim_jobs(next, total, workers);
        const int left = total - done;
        const int count = left >= 8 * workers ? 4 : left >= 4 * workers ? 2 : left > 0 ? 1 : 0;
        ok &= jobs.lo == done && jobs.hi == done + count;
        done += count;
      }
      if (!ok || done == before) break;
      for (auto w = wave.rbegin(); w != wave.rend(); ++w)
        for (int j = w->lo; j < w->hi; ++j) down(j);
    }
    CHECK(ok && done == total && k::moe_cpu_claim_jobs(next, total, workers).rows() == 0 &&
              std::memcmp(ref.data(), got.data(), ref.size() * sizeof(float)) == 0,
          "chunked MXFP4 down matches single jobs for %d workers", workers);
  }

  // Include sparse picks on both sides of the word boundary and the final row.
  k::MoeCpuShape shape;
  shape.hidden = hidden;
  shape.inter_c = ic;
  shape.cards = cards;
  shape.card = cards - 1;
  shape.iq = &l;
  shape.act_clamp = clamp;
  shape.resolve_ctx = &view;
  shape.resolve = [](void *p, uint64_t, int) { return *static_cast<const k::IqExpertView *>(p); };
  k::MoeCpuOptions opts;
  opts.isa = isa;
  opts.threads = 3;
  alignas(64) k::MoeCpuMail mail{};
  const uint64_t handles[] = {0, 1, 2};
  std::vector<float> actual(3 * rows * hidden), expected(actual.size());
  // Exercise the actual chunked scheduler even on scalar-only test hosts.
  const char *old_fast = std::getenv("XEN_MOE_CPU_FAST");
  const bool had_fast = old_fast != nullptr;
  const std::string saved_fast = had_fast ? old_fast : "";
  setenv("XEN_MOE_CPU_FAST", "1", 1);
  k::MoeCpuPool pool(shape, opts, &mail, x.data(), actual.data());
  if (had_fast) setenv("XEN_MOE_CPU_FAST", saved_fast.c_str(), 1);
  else unsetenv("XEN_MOE_CPU_FAST");
  uint64_t picks = 0;
  for (int nr = 33; nr <= rows; ++nr) {
    const uint64_t last = uint64_t{1} << (nr - 1);
    const uint64_t masks[] = {nr == rows ? UINT64_MAX : 1, 0x180000001ull | last, last};
    std::fill(actual.begin(), actual.end(), -12345.f);
    expected = actual;
    for (int e = 0; e < 3; ++e)
      for (int r = 0; r < nr; ++r)
        if ((masks[e] >> r) & 1) {
          std::copy_n(ref.data() + r * hidden, hidden, expected.data() + (e * rows + r) * hidden);
          ++picks;
        }
    pool.run_once(3, nr, masks, handles);
    CHECK(mail.req == mail.done && pool.row_picks() == picks &&
              std::memcmp(actual.data(), expected.data(), actual.size() * sizeof(float)) == 0,
          "MXFP4 pool preserves 64-row pitch, each pick and untouched rows for %d rows", nr);
  }
  const uint32_t legacy[] = {1u, 0x80000000u};
  pool.run_once(2, 32, legacy, handles);
  CHECK(mail.pitch() == 32 && pool.row_picks() == picks + 2 &&
            std::memcmp(actual.data() + 63 * hidden, ref.data() + 31 * hidden, hidden * sizeof(float)) == 0,
        "legacy request after a wide request uses 32-row pitch");

  // A short final chunk still uses the 64-row GPU stride. Its first
  // activation is a copy of row 63, distinct from the first chunk's row 0.
  k::MoeCpuMail chunks[2]{};
  for (auto &chunk : chunks) {
    chunk.n = 1;
    chunk.row_pitch = rows;
    chunk.mask[0] = 1u;
    chunk.blob[0] = handles[0];
  }
  chunks[0].rows = rows;
  chunks[0].mask_hi[0] = 0x80000001u;
  chunks[1].rows = 1;
  auto gx = x;
  gx.insert(gx.end(), x.end() - hidden, x.end());
  k::MoeCpuGroup group;
  group.chunks = 2;
  group.mail = chunks;
  group.x = gx.data();
  pool.run_group(group, 5000);
  pool.serve_group(&group);
  const uint64_t mixed = (uint64_t{1} << 63) | (uint64_t{1} << 32) | 1;
  const uint64_t first = 1;
  std::fill(actual.begin(), actual.end(), -12345.f);
  pool.run_once(1, rows, &mixed, handles);
  bool same = group.experts() == 1 && group.pairs() == 4;
  for (int r : {0, 32, 63})
    same &= std::memcmp(actual.data() + r * hidden, ref.data() + r * hidden, hidden * sizeof(float)) == 0;
  pool.run_once(1, 1, &first, handles);
  CHECK(same && mail.pitch() == 64 && pool.group_missed() == 0 &&
            std::memcmp(actual.data(), ref.data() + 63 * hidden, hidden * sizeof(float)) == 0,
        "group replay keeps both mask words and the short final chunk's pitch");
  pool.serve_group(&group);
  pool.run_once(1, rows, &first, handles);
  pool.serve_group(nullptr);
  CHECK(pool.group_missed() == 1, "a change to the upper word invalidates group replay");

  const uint32_t req = mail.req;
  auto rejected = [&](int n, int nr, uint64_t mask) {
    uint64_t invalid[k::kMoeCpuMax + 1] = {mask}, ids[k::kMoeCpuMax + 1] = {};
    try {
      pool.run_once(n, nr, invalid, ids);
    } catch (const std::invalid_argument &) {
      return mail.req == req;
    }
    return false;
  };
  CHECK(rejected(-1, 64, 1) && rejected(385, 64, 1), "reject invalid expert counts before submission");
  CHECK(rejected(1, 0, 1) && rejected(1, 65, 1), "reject invalid row counts before submission");
  CHECK(rejected(1, 32, uint64_t{1} << 32) && rejected(1, 63, uint64_t{1} << 63),
        "reject picks beyond the last row before submission");
}

void check_wide_down_dispatch() {
  using T = k::IqType;
  for (int cards : {4, 8}) {
    for (T t : {T::iq3_xxs, T::iq3_s, T::q3_k}) {
      const auto l = k::iq_tp_layout(H, I, cards, t, t, true);
      CHECK(!k::iqk::iq_compact_down(t, l.dn_row_bytes()) &&
                k::iqk::iq_compact_down(t, l.device_dn_row_bytes()) == (t != T::iq3_xxs),
            "TP%d %s wide down should gather K32 only for compact IQ3_S and Q3_K", cards, type_name(t));
    }
  }
}

void check_compact_down_records() {
  using namespace k::iqk;
  static_assert(kInt8CompactWords * sizeof(uint32_t) == 36);
  constexpr int rows = 5;
  std::mt19937 rng(11002);
  for (int cards : {2, 4, 8}) {
    for (auto type : {k::IqType::q3_k, k::IqType::iq3_s, k::IqType::iq3_xxs, k::IqType::mxfp4,
                      k::IqType::q4_k, k::IqType::q6_k, k::IqType::iq4_xs}) {
      const auto l = k::iq_tp_layout(H, I, cards, k::IqType::iq3_xxs, type);
      const int groups = l.inter_c() / 32;
      std::vector<uint32_t> packed(rows * groups * kInt8CompactWords + kInt8HRecordU32, 0xdeadbeefu);
      std::vector<uint32_t> legacy(rows * groups * kInt8HRecordU32);
      for (int r = 0; r < rows; ++r) {
        for (int g = 0; g < groups; ++g) {
          float h[32], d;
          for (float &v : h) v = bf16_round((static_cast<int>(rng() % 257) - 128) * 0.125f);
          int8_t q[32];
          iq_quant32_host(h, type == k::IqType::iq4_xs, q, d);
          iq_compact_pack_host(q, d, packed.data() + iq_compact_offset(r, groups, g));
          iq_h_record_pack_host(q, d, legacy.data() + (r * groups + g) * kInt8HRecordU32);
        }
      }
      for (int card = 0; card < cards; ++card) {
        bool exact = packed[rows * groups * kInt8CompactWords] == 0xdeadbeefu;
        exact &= iq_compact_pitch_bf16(l.inter_c()) * 2 == groups * 36;
        const int lo = l.h_off(card);
        int seen = 0;
        for (int sb = 0; sb < l.dn_tiles(); ++sb) {
          const auto ch = iq_sb_live_chunks(sb, lo, lo + l.inter_c());
          for (int jc = ch.lo; jc < ch.hi; ++jc, ++seen) {
            const int g = sb * 8 + jc - lo / 32;
            if (g != seen || g >= groups) {
              exact = false;
              continue;
            }
            for (int r = 0; r < rows; ++r) {
              const auto off = iq_compact_offset(r, groups, g);
              exact &= off == static_cast<size_t>(r * groups + seen) * 9;
              exact &= std::memcmp(packed.data() + off, legacy.data() + (r * groups + seen) * kInt8HRecordU32, 36) == 0;
            }
          }
        }
        CHECK(exact && seen == groups, "compact down K32 records, TP%d card %d type %d", cards, card, static_cast<int>(type));
      }
    }
  }
}

struct Expert {
  int layer = 0, expert = 0;
  k::IqType gu = k::IqType::none, dn = k::IqType::none;
  std::vector<uint8_t> raw;  // header + gate | up | down (the GGUF bytes of this expert)
  std::vector<float> ref;    // gguf-py values
  uint64_t gate_bytes = 0, down_bytes = 0, off[3] = {0, 0, 0};
  const uint8_t *G() const { return raw.data() + off[0]; }
  const uint8_t *U() const { return raw.data() + off[1]; }
  const uint8_t *D() const { return raw.data() + off[2]; }
  int gbs() const { return k::iq_block_bytes(gu); }
  int dbs() const { return k::iq_block_bytes(dn); }
};

bool load_expert(const std::string &dir, int layer, int e, Expert &x, bool need_ref = true) {
  char stem[64];
  std::snprintf(stem, sizeof stem, "/L%02d_e%03d", layer, e);
  if (!read_file(dir + stem + ".xiq", x.raw)) return false;
  std::vector<uint8_t> rb;
  if (need_ref && !read_file(dir + stem + ".ref", rb)) return false;
  uint32_t h32[14];
  uint64_t h64[9];
  if (x.raw.size() < kHdrBytes) return false;
  std::memcpy(h32, x.raw.data(), sizeof h32);
  std::memcpy(h64, x.raw.data() + 56, sizeof h64);
  CHECK(h32[0] == kMagic && h32[1] == 1 && static_cast<int>(h32[2]) == layer && static_cast<int>(h32[3]) == e && h32[10] == H && h32[11] == I &&
            h32[12] == kHdrBytes,
        "%s.xiq: header", stem + 1);
  x.layer = layer, x.expert = e;
  x.gu = static_cast<k::IqType>(h32[6]);
  x.dn = static_cast<k::IqType>(h32[7]);
  x.gate_bytes = h64[0], x.down_bytes = h64[2];
  for (int i = 0; i < 3; ++i) x.off[i] = h64[3 + i];
  CHECK(static_cast<int>(h32[8]) == x.gbs() && static_cast<int>(h32[9]) == x.dbs(), "%s.xiq: block bytes", stem + 1);
  CHECK(x.gate_bytes == static_cast<uint64_t>(I) * GB * x.gbs() && h64[1] == x.gate_bytes && x.down_bytes == static_cast<uint64_t>(H) * DB * x.dbs() &&
            x.off[2] + x.down_bytes == x.raw.size(),
        "%s.xiq: sizes", stem + 1);
  if (!need_ref) return x.off[2] + x.down_bytes == x.raw.size();
  const size_t nref = (128 + 64) * static_cast<size_t>(H) + 128 * static_cast<size_t>(I);
  CHECK(rb.size() == nref * 4, "%s.ref: %zu bytes, want %zu", stem + 1, rb.size(), nref * 4);
  if (rb.size() != nref * 4 || x.off[2] + x.down_bytes != x.raw.size()) return false;
  x.ref.resize(nref);
  std::memcpy(x.ref.data(), rb.data(), rb.size());
  return true;
}

// 1. iq_dequant_row against gguf-py: returns the count of rows that differ.
int check_dequant(const Expert &e, int &rows_checked) {
  const size_t gr = static_cast<size_t>(GB) * e.gbs(), dr = static_cast<size_t>(DB) * e.dbs();
  std::vector<float> buf(H);
  const float *ref = e.ref.data();
  int bad = 0;
  auto one = [&](k::IqType t, const uint8_t *src, int n, const char *what, int row) {
    k::iq_dequant_row(t, src, buf.data(), n);
    ++rows_checked;
    if (std::memcmp(buf.data(), ref, static_cast<size_t>(n) * 4) != 0) {
      if (bad++ < 3) {
        int j = 0;
        while (j < n && std::memcmp(&buf[j], &ref[j], 4) == 0) ++j;
        std::printf("  L%d e%d %s row %d (%s): first difference at k %d: %.9g vs gguf-py %.9g\n", e.layer, e.expert, what, row, type_name(t), j, buf[j],
                    ref[j]);
      }
    }
    ref += n;
  };
  for (auto &rg : kGateRef)
    for (int r = rg[0]; r < rg[1]; ++r) one(e.gu, e.G() + r * gr, H, "gate", r);
  for (auto &rg : kUpRef)
    for (int r = rg[0]; r < rg[1]; ++r) one(e.gu, e.U() + r * gr, H, "up", r);
  for (auto &rg : kDownRef)
    for (int r = rg[0]; r < rg[1]; ++r) one(e.dn, e.D() + r * dr, I, "down", r);
  return bad;
}

// The card blob of card c: gate and up rows c x 1152 .. + 1151, and of every down row the 5 blocks from dn_first(c).
std::vector<uint8_t> card_blob(const Expert &e, const k::IqBlobLayout &l, int c) {
  std::vector<uint8_t> b(l.stride, 0);
  const size_t gub = static_cast<size_t>(Ic) * l.gu_row_bytes();
  std::memcpy(b.data() + l.gate, e.G() + static_cast<size_t>(c) * Ic * GB * e.gbs(), gub);
  std::memcpy(b.data() + l.up, e.U() + static_cast<size_t>(c) * Ic * GB * e.gbs(), gub);
  for (int n = 0; n < H; ++n)
    std::memcpy(b.data() + l.down + static_cast<size_t>(n) * l.dn_row_bytes(), e.D() + (static_cast<size_t>(n) * DB + l.dn_first(c)) * e.dbs(),
                l.dn_row_bytes());
  return b;
}

// The GGUF bytes in place.
k::IqExpertView gguf_view(const Expert &e, const k::IqBlobLayout &l, int c) {
  k::IqExpertView v;
  v.gate = e.G() + static_cast<size_t>(c) * Ic * GB * e.gbs();
  v.up = e.U() + static_cast<size_t>(c) * Ic * GB * e.gbs();
  v.down = e.D() + static_cast<size_t>(l.dn_first(c)) * e.dbs();
  v.dn_stride = static_cast<uint32_t>(DB * e.dbs());
  return v;
}

// 3. the plain computation: full matrices from whole GGUF rows (gate / up 20 blocks, down 9 blocks).
struct Plain {
  std::vector<float> wg, wu, wd;  // [I][H], [I][H], [H][I]
  explicit Plain(const Expert &e) : wg(static_cast<size_t>(I) * H), wu(wg.size()), wd(static_cast<size_t>(H) * I) {
    for (int r = 0; r < I; ++r) {
      k::iq_dequant_row(e.gu, e.G() + static_cast<size_t>(r) * GB * e.gbs(), wg.data() + static_cast<size_t>(r) * H, H);
      k::iq_dequant_row(e.gu, e.U() + static_cast<size_t>(r) * GB * e.gbs(), wu.data() + static_cast<size_t>(r) * H, H);
    }
    for (int n = 0; n < H; ++n) k::iq_dequant_row(e.dn, e.D() + static_cast<size_t>(n) * DB * e.dbs(), wd.data() + static_cast<size_t>(n) * I, I);
  }
  std::vector<float> run(float c, int rows, const float *x) const {
    std::vector<float> y(static_cast<size_t>(rows) * H), xb(H), h(I);
    for (int r = 0; r < rows; ++r) {
      for (int kk = 0; kk < H; ++kk) xb[kk] = bf16_round(x[static_cast<size_t>(r) * H + kk]);
      for (int i = 0; i < I; ++i) {
        double ag = 0, au = 0;
        for (int kk = 0; kk < H; ++kk) ag += static_cast<double>(xb[kk]) * wg[static_cast<size_t>(i) * H + kk];
        for (int kk = 0; kk < H; ++kk) au += static_cast<double>(xb[kk]) * wu[static_cast<size_t>(i) * H + kk];
        double g = bf16_round(static_cast<float>(ag)), u = bf16_round(static_cast<float>(au));
        if (c > 0) {
          g = std::min<double>(g, c);
          u = std::max<double>(-c, std::min<double>(u, c));
        }
        h[i] = bf16_round(static_cast<float>(g * (1.0 / (1.0 + std::exp(-g))) * u));
      }
      for (int n = 0; n < H; ++n) {
        double a = 0;
        for (int i = 0; i < I; ++i) a += static_cast<double>(h[i]) * wd[static_cast<size_t>(n) * I + i];
        y[static_cast<size_t>(r) * H + n] = static_cast<float>(a);
      }
    }
    return y;
  }
};

void rel_diff(const std::vector<float> &a, const std::vector<float> &ref, double &l2, double &mx) {
  double num = 0, den = 0, dmax = 0, rmax = 0;
  for (size_t i = 0; i < ref.size(); ++i) {
    const double d = static_cast<double>(a[i]) - ref[i];
    num += d * d, den += static_cast<double>(ref[i]) * ref[i];
    dmax = std::max(dmax, std::fabs(d)), rmax = std::max(rmax, std::fabs(static_cast<double>(ref[i])));
  }
  l2 = den > 0 ? std::sqrt(num / den) : std::sqrt(num);
  mx = rmax > 0 ? dmax / rmax : dmax;
}

// ggml's quantize_row_q8_K rounding of n values (blocks of 256): d = max / -127 (max: the value of largest |v|).
// Derived from ggml (llama.cpp), MIT License, Copyright (c) 2023-2024 The ggml authors.
void round_q8k(float *v, int n) {
  for (int b = 0; b < n; b += 256) {
    float amax = 0.f, mx = 0.f;
    for (int i = 0; i < 256; ++i)
      if (std::fabs(v[b + i]) > amax) amax = std::fabs(v[b + i]), mx = v[b + i];
    if (amax == 0.f) continue;
    const float is = -127.f / mx;
    for (int i = 0; i < 256; ++i) v[b + i] = std::min(127.f, std::nearbyint(is * v[b + i])) / is;
  }
}

// One whole expert (GGUF rows) with llama.cpp's rounding: x, h to Q8_K; fp32 sums; swiglu_limited at c.
void q8k_expert(const Expert &e, float c, int n, const float *x, float *y) {
  std::vector<float> wg(static_cast<size_t>(I) * H), wu(wg.size()), wd(static_cast<size_t>(H) * I), xq(H), h(I);
  for (int r = 0; r < I; ++r) {
    k::iq_dequant_row(e.gu, e.G() + static_cast<size_t>(r) * GB * e.gbs(), wg.data() + static_cast<size_t>(r) * H, H);
    k::iq_dequant_row(e.gu, e.U() + static_cast<size_t>(r) * GB * e.gbs(), wu.data() + static_cast<size_t>(r) * H, H);
  }
  for (int m = 0; m < H; ++m) k::iq_dequant_row(e.dn, e.D() + static_cast<size_t>(m) * DB * e.dbs(), wd.data() + static_cast<size_t>(m) * I, I);
  for (int r = 0; r < n; ++r) {
    std::copy_n(x + static_cast<size_t>(r) * H, H, xq.data());
    round_q8k(xq.data(), H);
    for (int i = 0; i < I; ++i) {
      float g = 0.f, u = 0.f;
      const float *pg = wg.data() + static_cast<size_t>(i) * H, *pu = wu.data() + static_cast<size_t>(i) * H;
      for (int kk = 0; kk < H; ++kk) g += xq[kk] * pg[kk], u += xq[kk] * pu[kk];
      g = std::min(g, c), u = std::max(-c, std::min(u, c));
      h[i] = g / (1.f + std::exp(-g)) * u;
    }
    round_q8k(h.data(), I);
    for (int m = 0; m < H; ++m) {
      float a = 0.f;
      const float *pd = wd.data() + static_cast<size_t>(m) * I;
      for (int i = 0; i < I; ++i) a += h[i] * pd[i];
      y[static_cast<size_t>(r) * H + m] = a;
    }
  }
}

bool read_f32(const std::string &path, std::vector<float> &v, size_t n) {
  std::vector<uint8_t> b;
  if (!read_file(path, b) || b.size() != n * 4) return false;
  v.resize(n);
  std::memcpy(v.data(), b.data(), b.size());
  return true;
}

int run_golden_moe() {
  const char *eg = std::getenv("XEN_DS_GOLDEN"), *ee = std::getenv("XEN_DS_IQ_GOLDEN_DATA");
  if (!eg || !*eg || !ee || !*ee) {
    std::printf("[SKIP] golden-moe: set XEN_DS_GOLDEN (golden folder) and XEN_DS_IQ_GOLDEN_DATA (its experts)\n");
    return 0;
  }
  const std::string gd = eg, ed = ee;
  constexpr int T = 32, K = 6;
  constexpr double kGoldenBound = 2e-2;
  bool any = false;
  for (int L : {0, 10, 23, 39}) {
    std::vector<float> x, wts, ref;
    std::vector<uint8_t> idb;
    const std::string sfx = "-" + std::to_string(L);
    if (!read_f32(gd + "/ffn_norm" + sfx + ".f32", x, static_cast<size_t>(T) * H) || !read_f32(gd + "/ffn_moe_weights_scaled" + sfx + ".f32", wts, T * K) ||
        !read_f32(gd + "/ffn_moe_out" + sfx + ".f32", ref, static_cast<size_t>(T) * H) || !read_file(gd + "/ffn_moe_topk" + sfx + ".i32", idb) ||
        idb.size() != T * K * 4) {
      std::printf("[SKIP] golden-moe layer %d: no golden data in %s\n", L, gd.c_str());
      continue;
    }
    std::vector<int32_t> ids(T * K);
    std::memcpy(ids.data(), idb.data(), idb.size());
    std::map<int, std::vector<std::pair<int, float>>> use;  // expert -> (token, weight)
    for (int t = 0; t < T; ++t)
      for (int j = 0; j < K; ++j) use[ids[t * K + j]].push_back({t, wts[t * K + j]});
    std::vector<double> y(static_cast<size_t>(T) * H, 0.0), y8(y.size(), 0.0);
    int missing = 0;
    k::IqType gu = k::IqType::none, dn = k::IqType::none;
    for (const auto &[e, tw] : use) {
      Expert ex;
      if (!load_expert(ed, L, e, ex, false)) {
        ++missing;
        continue;
      }
      gu = ex.gu, dn = ex.dn;
      const auto l = k::iq_tp_layout(H, I, 2, ex.gu, ex.dn);
      const int n = static_cast<int>(tw.size());
      std::vector<float> xg(static_cast<size_t>(n) * H), yg(static_cast<size_t>(n) * H);
      for (int i = 0; i < n; ++i) std::copy_n(x.data() + static_cast<size_t>(tw[i].first) * H, H, xg.data() + static_cast<size_t>(i) * H);
      k::moe_iq_ref(l, gguf_view(ex, l, 0), gguf_view(ex, l, 1), 10.f, n, xg.data(), yg.data());
      for (int i = 0; i < n; ++i)
        for (int c = 0; c < H; ++c) y[static_cast<size_t>(tw[i].first) * H + c] += static_cast<double>(tw[i].second) * yg[static_cast<size_t>(i) * H + c];
      q8k_expert(ex, 10.f, n, xg.data(), yg.data());
      for (int i = 0; i < n; ++i)
        for (int c = 0; c < H; ++c) y8[static_cast<size_t>(tw[i].first) * H + c] += static_cast<double>(tw[i].second) * yg[static_cast<size_t>(i) * H + c];
    }
    if (missing) {
      std::printf("[SKIP] golden-moe layer %d: %d of %zu experts are not in %s (extract_iq_ds.py --golden)\n", L, missing, use.size(), ed.c_str());
      continue;
    }
    any = true;
    double num = 0, den = 0, worst = 0;
    int worst_t = 0;
    for (int t = 0; t < T; ++t) {
      double nt = 0, dt = 0;
      for (int c = 0; c < H; ++c) {
        const double d = y[static_cast<size_t>(t) * H + c] - ref[static_cast<size_t>(t) * H + c];
        nt += d * d, dt += static_cast<double>(ref[static_cast<size_t>(t) * H + c]) * ref[static_cast<size_t>(t) * H + c];
      }
      num += nt, den += dt;
      const double rt = dt > 0 ? std::sqrt(nt / dt) : std::sqrt(nt);
      if (rt > worst) worst = rt, worst_t = t;
    }
    const double rel = den > 0 ? std::sqrt(num / den) : std::sqrt(num);
    double n8 = 0;
    for (size_t i = 0; i < y8.size(); ++i) n8 += (y8[i] - ref[i]) * (y8[i] - ref[i]);
    const double rel8 = den > 0 ? std::sqrt(n8 / den) : std::sqrt(n8);
    CHECK(rel <= kGoldenBound && std::isfinite(rel), "golden-moe L%d: rel L2 %.3g > %.0e", L, rel, kGoldenBound);
    std::printf("golden-moe layer %2d (%s / %s, %zu experts): sum of w x moe_iq_ref vs llama.cpp ffn_moe_out, %d tokens: rel L2 %.3g "
                "(worst token %d: %.3g); with llama.cpp's Q8_K rounding (info): rel L2 %.3g\n",
                L, type_name(gu), type_name(dn), use.size(), T, rel, worst_t, worst, rel8);
  }
  if (!any) std::printf("[SKIP] golden-moe: no layer had its data\n");
  std::printf("%s: %d checks, %d failures\n", g_failures ? "FAIL" : "PASS", g_checks, g_failures);
  return g_failures ? 1 : 0;
}

}  // namespace

int main(int argc, char **argv) {
  if (argc > 1 && std::string(argv[1]) == "--golden-moe") return run_golden_moe();
  check_iq1s();
  check_decode();
  check_paired_dispatch();
  check_decode_rounding();
  check_small_decode();
  check_p5c_moe_rows_int8();
  check_p9_direct_chunk_decoders();
  check_direct_iq4xs();
  check_prefill_k_decoders();
  check_prefill_prequant();
  check_prefill_strips();
  check_deferred_moe();
  check_cpu_masks();
  check_cpu_jobs();
  check_wide_down_dispatch();
  check_compact_down_records();
  // the TP2 layouts of the three DeepSeek expert types (no data needed)
  {
    const auto m = k::iq_tp_layout(H, I, 2, k::IqType::iq1_m, k::IqType::iq1_m);
    const auto x = k::iq_tp_layout(H, I, 2, k::IqType::iq2_xxs, k::IqType::iq2_xxs);
    const auto s = k::iq_tp_layout(H, I, 2, k::IqType::iq2_xs, k::IqType::iq2_xs);
    CHECK(m.dn_nb() == 5 && m.h_pad == 128 && m.dn_k() == 1280 && m.dn_first(0) == 0 && m.dn_first(1) == 4, "iq1_m: 5 down blocks from 0 and 4, h_pad 128");
    CHECK(m.up == 1290240 && m.bytes - m.down == 1433600 && m.bytes == 4014080, "layout iq1_m");
    CHECK(x.up == 1520640 && x.bytes - x.down == 1689600, "layout iq2_xxs");
    CHECK(s.up == 1704960 && s.bytes - s.down == 1894400, "layout iq2_xs");
    const auto g = k::iq_tp_layout(6144, 2048, 2, k::IqType::iq2_xxs, k::IqType::iq3_xxs);
    CHECK(g.dn_blocks == 0 && g.h_pad == 0 && g.dn_nb() == 4 && g.dn_first(1) == 4, "GLM layout keeps dn_blocks 0, h_pad 0");
  }

  const char *env = std::getenv("XEN_DS_IQ_DATA");
  if (!env || !*env) {
    std::printf("[SKIP] moe-iq-ds-host: set XEN_DS_IQ_DATA to the DeepSeek IQ test data (made with extract_iq_ds.py)\n");
    std::printf("%s: %d checks, %d failures\n", g_failures ? "FAIL" : "PASS", g_checks, g_failures);
    return g_failures ? 1 : 0;
  }
  const std::string dir = env;
  const int layers[4] = {0, 10, 23, 39}, experts[2] = {0, 200};
  std::map<int, std::vector<float>> xs;  // layer -> x [32][5120]
  std::vector<Expert> ex;
  for (int L : layers) {
    char nm[32];
    std::snprintf(nm, sizeof nm, "/L%02d.x", L);
    std::vector<uint8_t> xb;
    if (!read_file(dir + nm, xb)) continue;
    CHECK(xb.size() == static_cast<size_t>(kXRows) * H * 4, "%s: %zu bytes", nm + 1, xb.size());
    if (xb.size() != static_cast<size_t>(kXRows) * H * 4) continue;
    xs[L].resize(static_cast<size_t>(kXRows) * H);
    std::memcpy(xs[L].data(), xb.data(), xb.size());
    for (int e : experts) {
      Expert x;
      if (load_expert(dir, L, e, x)) ex.push_back(std::move(x));
    }
  }
  if (ex.empty()) {
    std::printf("[SKIP] moe-iq-ds-host: no DeepSeek IQ test data in %s (make it with extract_iq_ds.py; set XEN_DS_IQ_DATA)\n", dir.c_str());
    std::printf("%s: %d checks, %d failures\n", g_failures ? "FAIL" : "PASS", g_checks, g_failures);
    return g_failures ? 1 : 0;
  }
  std::printf("data: %s, %zu experts\n", dir.c_str(), ex.size());

  // 1. dequantisers vs gguf-py
  {
    std::map<std::string, int> per_type;
    for (const Expert &e : ex) {
      int rows = 0;
      const int bad = check_dequant(e, rows);
      CHECK(bad == 0, "L%d e%d: %d of %d rows differ from gguf-py", e.layer, e.expert, bad, rows);
      std::printf("dequant L%02d e%03d (%s, %s): %d rows, %d differ from gguf-py\n", e.layer, e.expert, type_name(e.gu), type_name(e.dn), rows, bad);
      ++per_type[type_name(e.gu)];
      ++per_type[type_name(e.dn)];
    }
    CHECK(per_type["iq1_m"] && per_type["iq2_xxs"] && per_type["iq2_xs"], "all 3 types are covered");
  }

  // 2. card blob == GGUF in place, bit for bit
  for (const Expert &e : ex) {
    const auto l = k::iq_tp_layout(H, I, 2, e.gu, e.dn);
    const auto b0 = card_blob(e, l, 0), b1 = card_blob(e, l, 1);
    const k::IqExpertView vb0 = k::iq_view(l, b0.data()), vb1 = k::iq_view(l, b1.data());
    const k::IqExpertView vg0 = gguf_view(e, l, 0), vg1 = gguf_view(e, l, 1);
    const std::vector<float> &x = xs[e.layer];
    for (int rows : {1, 4, 32}) {
      if (rows == 32 && e.expert != experts[0]) continue;  // 32 rows on one expert of each layer (run time)
      std::vector<float> yb(static_cast<size_t>(rows) * H, -1.f), yg(yb.size(), -2.f);
      k::moe_iq_ref(l, vb0, vb1, 10.f, rows, x.data(), yb.data());
      k::moe_iq_ref(l, vg0, vg1, 10.f, rows, x.data(), yg.data());
      const bool same = std::memcmp(yb.data(), yg.data(), yb.size() * 4) == 0;
      double ss = 0;
      for (float v : yb) ss += static_cast<double>(v) * v;
      CHECK(same && ss > 0, "L%d e%d rows %d: card blob y == GGUF in place y (bits), y != 0", e.layer, e.expert, rows);
      std::printf("blob vs gguf L%02d e%03d rows %2d: %s (rms y %.4g)\n", e.layer, e.expert, rows, same ? "bit-equal" : "DIFFERENT",
                  std::sqrt(ss / yb.size()));
    }
  }

  // 3. against the plain computation
  for (const Expert &e : ex) {
    if (e.expert != experts[0]) continue;
    const auto l = k::iq_tp_layout(H, I, 2, e.gu, e.dn);
    const Plain p(e);
    constexpr int R = 4;
    const std::vector<float> &x = xs[e.layer];
    double l2 = 0, mx = 0;
    std::vector<float> y(static_cast<size_t>(R) * H);
    const auto yp = p.run(10.f, R, x.data());
    k::moe_iq_ref(l, gguf_view(e, l, 0), gguf_view(e, l, 1), 10.f, R, x.data(), y.data());
    rel_diff(y, yp, l2, mx);
    CHECK(l2 <= kPlainBound && mx <= kPlainBound, "L%d e%d: ref vs plain rel L2 %.3g, max %.3g > %.0e", e.layer, e.expert, l2, mx, kPlainBound);
    std::printf("ref vs plain L%02d e%03d rows %d, c 10: rel L2 %.3g, max-norm rel %.3g\n", e.layer, e.expert, R, l2, mx);
  }

  std::printf("%s: %d checks, %d failures\n", g_failures ? "FAIL" : "PASS", g_checks, g_failures);
  return g_failures ? 1 : 0;
}
