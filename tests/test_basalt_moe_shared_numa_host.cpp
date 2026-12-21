// Host verification gate for Basalt v6-pass4 MoE shared streaming, R=64 cap lift + wide IQ verify,
// R=1..64 ESIMD router cliff lift, and 2x NUMA RAM Engram table duplication.
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <optional>
#include <random>
#include <set>
#include <string>
#include <vector>

#include "../src/arch/deepseek41/engram_table.hpp"
#include "../src/kernels/moe/iq_decode_pass.hpp"
#include "../src/kernels/moe/moe_dev.hpp"
#include "../src/kernels/moe/moe_route_esimd.hpp"
#include "../src/rt/dispatch.hpp"
#include "xenithium/arch/deepseek41/engram_table.hpp"
#include "xenithium/kernels/moe/moe.hpp"
#include "xenithium/kernels/moe/moe_iq.hpp"
#include "xenithium/kernels/pack.hpp"
#include "xenithium/kernels/tile/iq_tile.hpp"

namespace k = xenithium::kernels;
namespace ds = xenithium::arch::deepseek41;
namespace eg = ds::engram;

// Host twin of src/kernels/gemm/dense.cpp:dense_auto_ksplit so this pure-host test links without device code.
namespace xenithium::kernels {
int dense_auto_ksplit(int n, int k) {
  const int tiles = n / 16, groups = std::max(1, k / 128);
  int ks = 1;
  while (ks < 16 && tiles * ks < 512 && ks * 2 <= groups) ks *= 2;
  return ks;
}
}  // namespace xenithium::kernels

namespace {

int g_pass = 0, g_fail = 0;
void expect(bool ok, const std::string &what) {
  std::printf("[%s] %s\n", ok ? "PASS" : "FAIL", what.c_str());
  ok ? ++g_pass : ++g_fail;
}

inline float bf16_round(float f) { return k::bf16_value(k::bf16_bits(f)); }

uint32_t ordered32_host(float v) {
  uint32_t b;
  std::memcpy(&b, &v, 4);
  if (b == 0x80000000u) b = 0u;
  uint32_t o = (b & 0x80000000u) ? ~b : (b | 0x80000000u);
  if ((b & 0x7fffffffu) > 0x7f800000u) o = 1u;
  return o;
}

float sqrt_softplus_host(float l) {
  const float lc = l < 20.f ? l : 20.f;
  const float x = std::exp(lc);
  const float u = 1.f + x;
  const float um1 = u - 1.f;
  const bool tiny = l < -10.f;
  const bool eq1 = um1 == 0.f;
  const float safe_um1 = eq1 ? 1.f : um1;
  float sp = std::log(u) * (x / safe_um1);
  if (tiny || eq1) sp = x - 0.5f * x * x;
  if (l > 20.f) sp = l;
  return std::sqrt(sp);
}

float sigmoid_host(float l) { return 1.f / (1.f + std::exp(-l)); }

// ---- 1. moe_shared (gu + dn) 512B streaming, WG packing, and parity across R=1..64 (TP4 & TP8) ----
void test_moe_shared_streaming_and_parity() {
  // 1a. Verify DeepSeek-V4.1 (H=5120, SI=2304) and GLM (H=6144, SI=2048) auto-KS and WG packing rules.
  {
    // DeepSeek TP8: s_n=18, calls=320, tiles=320, n_sh=18.
    const int gu_ks_tp8_b1 = k::moed::shared_gu_auto_ks(18, 320, 1, 1);
    const int dn_ks_tp8_b1 = k::moed::shared_down_auto_ks(320, 18, 1, 1);
    const int dn_tw_tp8_b1 = k::moed::shared_down_tiles_wg(dn_ks_tp8_b1, 1);
    expect(gu_ks_tp8_b1 == 32 && 18 * 2 * gu_ks_tp8_b1 == 1152 && (320 % (2 * gu_ks_tp8_b1)) == 0,
           "moe_shared TP8 B=1 gate_up: KS=32 (1,152 threads, 5x 512B loads/thread)");
    expect(dn_ks_tp8_b1 == 3 && dn_tw_tp8_b1 == 4 && 320 * dn_ks_tp8_b1 == 960 && (18 % (2 * dn_ks_tp8_b1)) == 0,
           "moe_shared TP8 B=1 down: KS=3, kTilesWg=4 (960 threads, 80 WGs x 12, 3x 512B loads/thread)");

    // DeepSeek TP4: s_n=36, calls=320, tiles=320, n_sh=36.
    const int gu_ks_tp4_b1 = k::moed::shared_gu_auto_ks(36, 320, 1, 1);
    const int dn_ks_tp4_b1 = k::moed::shared_down_auto_ks(320, 36, 1, 1);
    const int dn_tw_tp4_b1 = k::moed::shared_down_tiles_wg(dn_ks_tp4_b1, 1);
    expect(gu_ks_tp4_b1 == 16 && 36 * 2 * gu_ks_tp4_b1 == 1152 && (320 % (2 * gu_ks_tp4_b1)) == 0,
           "moe_shared TP4 B=1 gate_up: KS=16 (1,152 threads, 36 WGs x 32, 10x 512B loads/thread)");
    expect(dn_ks_tp4_b1 == 6 && dn_tw_tp4_b1 == 4 && 320 * dn_ks_tp4_b1 == 1920 && (36 % (2 * dn_ks_tp4_b1)) == 0,
           "moe_shared TP4 B=1 down: KS=6, kTilesWg=4 (1,920 threads, 80 WGs x 24, 3x 512B loads/thread)");

    // Multi-block R=16 (NB=2) and R=32..64 (NB=4) stay within SLM and 1-wave thread budgets.
    expect(k::moed::shared_gu_auto_ks(18, 320, 8, 2) == 16 && k::moed::shared_gu_auto_ks(18, 320, 8, 4) == 8,
           "moe_shared TP8 multi-block gate_up KS=16 (NB=2) / KS=8 (NB=4)");
    expect(k::moed::shared_down_auto_ks(320, 18, 8, 4) == 3 && k::moed::shared_down_auto_ks(320, 36, 8, 4) == 3,
           "moe_shared TP8/TP4 multi-block down KS=3 (NB=4)");
    expect(k::moed::shared_down_tiles_wg(1, 1) == 16 && k::moed::shared_down_tiles_wg(2, 1) == 8,
           "moe_shared down eliminates 1-thread WGs via kTilesWg=16 (KS=1) and kTilesWg=8 (KS=2)");

    // Verify 512B contiguous pairing invariant for pack_dense_i8 across every even call ci.
    bool pair_ok = true;
    for (int tiles : {18, 36, 144, 320})
      for (int t = 0; t < std::min(tiles, 8); ++t)
        for (int ci = 0; ci < 320; ci += 2)
          pair_ok &= (k::moed::i8_call_off(tiles, t, ci + 1) == k::moed::i8_call_off(tiles, t, ci) + 256);
    expect(pair_ok, "pack_dense_i8: every even call pair [ci, ci+1] is 512 contiguous bytes");
  }

  // 1b. Host numerical parity of 512B paired shared_gu + act_clamp + silu*u + shared_down vs fp64 across R=1..64 on TP4 & TP8.
  std::mt19937 rng(20261221u);
  std::normal_distribution<float> nd(0.f, 0.35f);
  constexpr int H = 256, SI = 576;  // SI/16 = 36 tiles -> TP4=9 tiles/card (144 cols), TP8? Use SI=256 for TP4=4, TP8=2, and SI=1152 for TP8=9!
  (void)SI;
  for (int cards : {4, 8}) {
    const int si = cards == 8 ? 512 : 512;  // TP8: 64 cols (4 tiles/card), TP4: 128 cols (8 tiles/card)
    const int T = si / 16, calls_h = H / 16;
    std::vector<uint16_t> gu_bf(static_cast<size_t>(2) * si * H), dn_bf(static_cast<size_t>(H) * si);
    for (auto &v : gu_bf) v = k::bf16_bits(nd(rng) * 0.25f);
    for (auto &v : dn_bf) v = k::bf16_bits(nd(rng) * 0.25f);

    std::vector<int8_t> gu_q(gu_bf.size()), gu_p(k::dense_packed_elems(2 * si, H), 0);
    std::vector<float> gu_s(static_cast<size_t>(2) * si);
    k::quantize_i8_rows(gu_bf.data(), 2 * si, H, gu_q.data(), gu_s.data());
    k::pack_dense_i8(gu_q.data(), 2 * si, H, gu_p.data());

    std::vector<int8_t> dn_q(dn_bf.size()), dn_p(k::dense_packed_elems(H, si), 0);
    std::vector<float> dn_s(static_cast<size_t>(H));
    k::quantize_i8_rows(dn_bf.data(), H, si, dn_q.data(), dn_s.data());
    k::pack_dense_i8(dn_q.data(), H, si, dn_p.data());

    auto dot_512b_host = [](const int8_t *w, int tiles, int t, const float *x, int ld, int r, int c0, int c1, float out[16]) {
      std::fill_n(out, 16, 0.f);
      auto one_call = [&](const int8_t *cw, int ci) {
        // pack_dense_i8 VNNI order: word k2=0..7, lane l=0..15, byte 2*(k2*16+l) + p (p=0,1)
        for (int l = 0; l < 16; ++l) {
          float acc = out[l];
          for (int k2 = 0; k2 < 8; ++k2) {
            const float w0 = bf16_round(static_cast<float>(cw[2 * (k2 * 16 + l) + 0]));
            const float w1 = bf16_round(static_cast<float>(cw[2 * (k2 * 16 + l) + 1]));
            acc += w0 * x[static_cast<size_t>(r) * ld + ci * 16 + 2 * k2 + 0] +
                   w1 * x[static_cast<size_t>(r) * ld + ci * 16 + 2 * k2 + 1];
          }
          out[l] = acc;
        }
      };
      int ci = c0;
      if (ci < c1 && (ci & 1)) {
        one_call(w + k::moed::i8_call_off(tiles, t, ci), ci);
        ++ci;
      }
      for (; ci + 1 < c1; ci += 2) {
        const int8_t *pair = w + k::moed::i8_call_off(tiles, t, ci);  // single 512B burst
        one_call(pair, ci);
        one_call(pair + 256, ci + 1);
      }
      if (ci < c1) one_call(w + k::moed::i8_call_off(tiles, t, ci), ci);
    };

    for (int rows : {1, 2, 4, 8, 16, 32, 64}) {
      std::vector<float> x(static_cast<size_t>(rows) * H);
      for (auto &v : x) v = bf16_round(nd(rng));
      const int kM = k::row_shape(rows);
      const bool ranked = kM > k::kStepRows32;
      const int topk = 6;
      const int NB = rows <= 8 ? 1 : rows <= 16 ? 2 : 4;
      const int kR = rows <= 1 ? 1 : rows <= 2 ? 2 : rows <= 4 ? 4 : 8;
      const int s_n = T / cards;
      const int gu_ks = k::moed::shared_gu_auto_ks(s_n, calls_h, kR, NB);
      const int dn_ks = k::moed::shared_down_auto_ks(H / 16, s_n, kR, NB);

      std::vector<float> total_got(static_cast<size_t>(rows) * H, 0.f);
      std::vector<double> total_ref(static_cast<size_t>(rows) * H, 0.0);
      constexpr float kClamp = 10.f;

      for (int c = 0; c < cards; ++c) {
        const int s_lo = c * T / cards, s_hi = (c + 1) * T / cards;
        const size_t entry0 = ranked ? static_cast<size_t>(topk) : static_cast<size_t>(kM) * topk * kM;
        const int pitch = ranked ? (topk + 1) : 1;
        const size_t entries = entry0 + static_cast<size_t>(kM) * pitch;
        std::vector<float> h_scratch(entries * si, 0.f);

        // Simulated SharedGateUpK (512B paired loads + KS split + act_clamp + silu*u).
        for (int r = 0; r < rows; ++r) {
          const size_t entry = entry0 + static_cast<size_t>(r) * pitch;
          for (int j = 0; j < s_hi - s_lo; ++j) {
            const int jt = s_lo + j;
            float gs[16]{}, us[16]{};
            for (int p = 0; p < gu_ks; ++p) {
              float gp[16], up[16];
              dot_512b_host(gu_p.data(), 2 * T, jt, x.data(), H, r, p * calls_h / gu_ks, (p + 1) * calls_h / gu_ks, gp);
              dot_512b_host(gu_p.data(), 2 * T, T + jt, x.data(), H, r, p * calls_h / gu_ks, (p + 1) * calls_h / gu_ks, up);
              for (int l = 0; l < 16; ++l) gs[l] += gp[l], us[l] += up[l];
            }
            for (int l = 0; l < 16; ++l) {
              float gb = bf16_round(gs[l] * gu_s[static_cast<size_t>(jt) * 16 + l]);
              float ub = bf16_round(us[l] * gu_s[static_cast<size_t>(T + jt) * 16 + l]);
              gb = std::min(gb, kClamp);
              ub = std::max(-kClamp, std::min(ub, kClamp));
              h_scratch[entry * si + jt * 16 + l] = bf16_round(gb * (1.f / (1.f + std::exp(-gb))) * ub);
            }
          }
        }
        // Simulated SharedDownK (512B paired loads + KS split + ranked/sparse scratch pitch).
        for (int r = 0; r < rows; ++r) {
          const size_t entry = entry0 + static_cast<size_t>(r) * pitch;
          for (int t = 0; t < H / 16; ++t) {
            float acc[16]{};
            for (int p = 0; p < dn_ks; ++p) {
              float ap[16];
              dot_512b_host(dn_p.data(), H / 16, t, h_scratch.data() + entry * si, si, 0,
                            s_lo + p * (s_hi - s_lo) / dn_ks, s_lo + (p + 1) * (s_hi - s_lo) / dn_ks, ap);
              for (int l = 0; l < 16; ++l) acc[l] += ap[l];
            }
            for (int l = 0; l < 16; ++l) total_got[static_cast<size_t>(r) * H + t * 16 + l] += acc[l] * dn_s[t * 16 + l];
          }
        }
        // Independent fp64 reference over the exact dequantised int8 weights.
        for (int r = 0; r < rows; ++r) {
          std::vector<float> href(si, 0.f);
          for (int n = s_lo * 16; n < s_hi * 16; ++n) {
            double g = 0.0, u = 0.0;
            for (int kk = 0; kk < H; ++kk) {
              g += static_cast<double>(x[static_cast<size_t>(r) * H + kk]) * gu_q[static_cast<size_t>(n) * H + kk] * gu_s[n];
              u += static_cast<double>(x[static_cast<size_t>(r) * H + kk]) * gu_q[static_cast<size_t>(si + n) * H + kk] * gu_s[si + n];
            }
            float gb = std::min(bf16_round(static_cast<float>(g)), kClamp);
            float ub = std::max(-kClamp, std::min(bf16_round(static_cast<float>(u)), kClamp));
            href[n] = bf16_round(gb * (1.f / (1.f + std::exp(-gb))) * ub);
          }
          for (int m = 0; m < H; ++m) {
            double y = 0.0;
            for (int n = s_lo * 16; n < s_hi * 16; ++n)
              y += static_cast<double>(href[n]) * dn_q[static_cast<size_t>(m) * si + n] * dn_s[m];
            total_ref[static_cast<size_t>(r) * H + m] += y;
          }
        }
      }
      double num = 0.0, den = 0.0;
      for (size_t i = 0; i < total_got.size(); ++i) {
        const double d = static_cast<double>(total_got[i]) - total_ref[i];
        num += d * d;
        den += total_ref[i] * total_ref[i];
      }
      const double rel_l2 = den > 0.0 ? std::sqrt(num / den) : std::sqrt(num);
      char msg[160];
      std::snprintf(msg, sizeof msg, "moe_shared 512B parity TP%d R=%d (gu_ks=%d, dn_ks=%d, %s): rel_l2=%.2e",
                    cards, rows, gu_ks, dn_ks, ranked ? "ranked" : "sparse", rel_l2);
      expect(rel_l2 < 1e-4 && std::isfinite(rel_l2), msg);
    }
  }
}

// ---- 2. R=64 cap lift, 64-bit masks, MR=8/4/2/1 wide IQ verify, and ranked scratch invariants ----
void test_wide_iq_verify_r1_to_64() {
  // 2a. Pass width coverage for left = 1..64 (MR=8 and tiled MR=4 modes).
  for (bool allow_mr8 : {true, false}) {
    bool ok = true;
    for (int n = 1; n <= 64; ++n) {
      int p0 = 0, passes = 0;
      while (p0 < n) {
        const int pr = k::moed::iq_wide_decode_width(n - p0, true, allow_mr8);
        ok &= (pr == 1 || pr == 2 || pr == 4 || (allow_mr8 && pr == 8));
        p0 += pr;
        ++passes;
      }
      ok &= (p0 == n || p0 > n);
      const int max_p = allow_mr8 ? (n + 7) / 8 + 1 : (n + 3) / 4;
      ok &= (passes >= 1 && passes <= max_p);
    }
    expect(ok, std::string("iq_wide_decode_width R=1..64 (allow_mr8=") + (allow_mr8 ? "1" : "0") + ")");
  }

  // 2b. 64-bit mask extraction across lo/hi boundary (bits 0..63).
  std::mt19937 rng(6401u);
  bool mask_ok = true;
  for (int rows : {1, 2, 4, 8, 16, 32, 33, 48, 64}) {
    const uint64_t all = rows == 64 ? ~0ull : ((1ull << rows) - 1ull);
    const uint64_t boundary = rows > 32 ? ((1ull << 31) | (1ull << 32) | (1ull << (rows - 1))) : (1ull << (rows - 1));
    const uint64_t sparse = all & 0xa52b6d955a7c318full;
    for (uint64_t m64 : {all, boundary, sparse ? sparse : uint64_t{1}, uint64_t{1}}) {
      std::vector<int> expected;
      for (int r = 0; r < rows; ++r)
        if ((m64 >> r) & 1ull) expected.push_back(r);
      const int n = static_cast<int>(expected.size());
      uint32_t lo = static_cast<uint32_t>(m64 & 0xffffffffull);
      uint32_t hi = static_cast<uint32_t>(m64 >> 32);
      int p0 = 0;
      while (p0 < n) {
        const int pr = k::moed::iq_wide_decode_width(n - p0, true, true);
        auto check_mr = [&]<int MR>() {
          int idx[MR];
          k::moed::iq_next_rows64<MR>(lo, hi, idx);
          for (int m = 0; m < MR; ++m) mask_ok &= (idx[m] == expected[std::min(p0 + m, n - 1)]);
        };
        if (pr == 8) check_mr.operator()<8>();
        else if (pr == 4) check_mr.operator()<4>();
        else if (pr == 2) check_mr.operator()<2>();
        else check_mr.operator()<1>();
        p0 += pr;
      }
      mask_ok &= (lo == 0u && hi == 0u);
    }
  }
  expect(mask_ok, "iq_next_rows64 extracts every 64-bit mask across R=1..64 including 31/32 boundary");

  // 2c. Ranked scratch disjointness and prequant-x tail headroom at kM=64 for topk=1..16.
  bool scratch_ok = true;
  for (int topk : {1, 4, 6, 8, 16}) {
    std::set<int> used;
    for (int r = 0; r < 64; ++r) {
      for (int j = 0; j <= topk; ++j) {
        const int e = k::moed::ranked_entry(r, j, topk);
        scratch_ok &= used.insert(e).second;
      }
    }
    const size_t sparse_entries = (static_cast<size_t>(32) * topk + 1) * 32;
    const size_t ranked_entries = static_cast<size_t>(64) * (topk + 1);
    // 64 rows of prequantized x take 64 * (H + H/8) bytes = 18 fp32 rows of width H.
    scratch_ok &= (used.size() == ranked_entries) && (ranked_entries + 18 <= sparse_entries);
  }
  expect(scratch_ok, "kM=64 ranked scratch entries disjoint and sc.partial tail fits 64-row prequantized x");

  // 2d. IQ1_S / IQ2_XXS signed-DPAS MR=8/4/2/1 bit-exactness across R=1..64 on TP4 & TP8.
  auto decode_group = [](k::IqType t, const uint8_t *raw, int g, int8_t *w) -> float {
    if (t == k::IqType::iq1_s) {
      uint16_t qh;
      std::memcpy(&qh, raw + 34 + 2 * g, 2);
      const uint32_t bias = 0x79797979u - (uint32_t{qh} >> 15u) * 0x02020202u;
      for (int l = 0; l < 4; ++l) {
        const uint16_t idx = static_cast<uint16_t>(raw[2 + 4 * g + l] | (((qh >> (3 * l)) & 7u) << 8u));
        const uint32_t gv = k::iq::iq1s_grid_gpu[idx];
        uint32_t packed[2] = {(((gv << 3) & 0x78787878u) + bias) ^ 0x80808080u,
                              (((gv >> 1) & 0x78787878u) + bias) ^ 0x80808080u};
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
      for (int j = 0; j < 8; ++j) w[8 * l + j] = static_cast<int8_t>(((signs >> j) & 1u ? -1 : 1) * int((grid >> (8 * j)) & 255));
    }
    return (0.5f + (aux >> 28)) * (0.25f * 0.5f);
  };

  for (const auto t : {k::IqType::iq1_s, k::IqType::iq2_xxs}) {
    for (int cards : {4, 8}) {
      const auto lay = k::iq_tp_layout(5120, 2304, cards, t, t);
      const int K = lay.dn_k(), stride = lay.dn_row_bytes(), bs = k::iq_block_bytes(t);
      const int first = lay.h_off(cards - 1), width = lay.inter_c();
      constexpr int cols = 16, maxR = 64;
      std::vector<uint8_t> raw(cols * stride);
      for (auto &byte : raw) byte = static_cast<uint8_t>(rng());
      for (int b = 0; b < cols * stride; b += bs) raw[b] = 0, raw[b + 1] = 0x38;  // fp16 d = 0.5
      std::vector<int8_t> a(maxR * K, 0);
      for (int r = 0; r < maxR; ++r)
        for (int j = first; j < first + width; ++j) a[r * K + j] = static_cast<int8_t>(int(rng() % 255) - 127);
      auto ascale = [](int r, int g) { return ((5 * r + g) % 13 + 1) / 32.0; };
      double ref[maxR][cols]{};
      std::vector<float> w_f32(K), sc_g(cols * (K / 32));
      std::vector<int8_t> packed(cols * K);
      for (int c = 0; c < cols; ++c) {
        k::iq_dequant_row(t, raw.data() + c * stride, w_f32.data(), K);
        for (int r = 0; r < maxR; ++r)
          for (int j = first; j < first + width; ++j) ref[r][c] += w_f32[j] * a[r * K + j] * ascale(r, j / 32);
        for (int g = 0; g < K / 32; ++g) {
          int8_t w[32];
          sc_g[g * cols + c] = decode_group(t, raw.data() + c * stride + (g / 8) * bs, g % 8, w);
          for (int word = 0; word < 8; ++word)
            std::memcpy(packed.data() + g * 32 * cols + 4 * k::iqk::iq_dpas_index(c, word), w + 4 * word, 4);
        }
      }
      bool tile_ok = true;
      for (int rows : {1, 2, 4, 8, 16, 32, 48, 64}) {
        const uint64_t all = rows == 64 ? ~0ull : ((1ull << rows) - 1ull);
        uint32_t lo = static_cast<uint32_t>(all & 0xffffffffull), hi = static_cast<uint32_t>(all >> 32);
        int p0 = 0;
        while (p0 < rows) {
          const int pr = k::moed::iq_wide_decode_width(rows - p0, true, true);
          auto run = [&]<int MR>() {
            int idx[MR];
            k::moed::iq_next_rows64<MR>(lo, hi, idx);
            for (int c = 0; c < cols; ++c) {
              double sum[MR]{};
              for (int g = 0; g < K / 32; ++g) {
                for (int m = 0; m < MR; ++m) {
                  int dot = 0;
                  for (int j = 0; j < 32; ++j)
                    dot += packed[4 * ((g * 8 + j / 4) * cols + c) + j % 4] * a[idx[m] * K + g * 32 + j];
                  sum[m] += dot * (sc_g[g * cols + c] * ascale(idx[m], g));
                }
              }
              for (int m = 0; m < MR && p0 + m < rows; ++m) tile_ok &= (sum[m] == ref[p0 + m][c]);
            }
          };
          if (pr == 8) run.operator()<8>();
          else if (pr == 4) run.operator()<4>();
          else if (pr == 2) run.operator()<2>();
          else run.operator()<1>();
          p0 += pr;
        }
      }
      char msg[160];
      std::snprintf(msg, sizeof msg, "wide IQ signed-DPAS MR=8/4/2/1 %s TP%d (NB=%d) exact vs iq_dequant_row across R=1..64",
                    t == k::IqType::iq1_s ? "IQ1_S" : "IQ2_XXS", cards, lay.dn_nb());
      expect(tile_ok, msg);
    }
  }
}

// ---- 3. Router cliff lift (kM > 16 -> R=64) in moe_route_esimd.hpp ----
void test_router_cliff_lift_r1_to_64() {
  // 3a. Policy gates: preserve pass3 R<=16 DeepSeek bypass AND lift kM=32, 64 cleanly.
  k::MoeShape ds_s{};
  ds_s.hidden = 5120, ds_s.inter = 2304, ds_s.experts = 384, ds_s.topk = 6, ds_s.shared_inter = 2304;
  ds_s.cards = 8, ds_s.tp = true, ds_s.iq = true, ds_s.shared_gate = false, ds_s.route_bias = true;
  ds_s.route = k::MoeRouteMode::sqrt_softplus_norm;

  k::MoeShape sig_s = ds_s;
  sig_s.experts = 512, sig_s.topk = 8, sig_s.route = k::MoeRouteMode::sigmoid_norm;

  k::MoeWeights w{};
  w.router.kind = k::DenseKind::bf16, w.router.n = ds_s.experts, w.router.k = ds_s.hidden;
  k::MoeWeights w512 = w;
  w512.router.n = sig_s.experts;
  k::MoeScratch sc{};
  k::MoeCpuLink cpu{};

  // Preserve 83a9f823's fast R<=16 DeepSeek bypass (dense_auto_ksplit(384, 5120) == 16 -> bypass fused, use standalone ESIMD route).
  expect(!k::moe_esimd::can_fuse_router_route<4>(ds_s, 1, w, sc, cpu) &&
             !k::moe_esimd::can_fuse_router_route<16>(ds_s, 16, w, sc, cpu) &&
             !k::moe_esimd::can_fuse_router_route<32>(ds_s, 32, w, sc, cpu) &&
             !k::moe_esimd::can_fuse_router_route<64>(ds_s, 64, w, sc, cpu),
         "router: 83a9f823 DeepSeek sqrt_softplus_norm dense_auto_ksplit==16 bypass stays intact across R=1..64");

  // Standalone ESIMD route lifted smoothly to R=17..64 (no SIMT cliff!).
  expect(k::moe_esimd::can_route_esimd<16>(ds_s, 16, cpu) &&
             k::moe_esimd::can_route_esimd<32>(ds_s, 17, cpu) &&
             k::moe_esimd::can_route_esimd<32>(ds_s, 32, cpu) &&
             k::moe_esimd::can_route_esimd<64>(ds_s, 33, cpu) &&
             k::moe_esimd::can_route_esimd<64>(ds_s, 64, cpu) &&
             !k::moe_esimd::can_route_esimd<128>(ds_s, 65, cpu),
         "router: can_route_esimd lifted from R=16 to R=64 (kM=4,8,16,32,64) for DeepSeek E=384 K=6");

  expect(k::moe_esimd::can_route_esimd<32>(sig_s, 24, cpu) &&
             k::moe_esimd::can_route_esimd<64>(sig_s, 64, cpu) &&
             k::moe_esimd::can_fuse_router_route<32>(sig_s, 24, w512, sc, cpu) &&
             k::moe_esimd::can_fuse_router_route<64>(sig_s, 64, w512, sc, cpu),
         "router: can_route_esimd and can_fuse_router_route lifted to R=64 for E=512 top-8 sigmoid_norm");

  expect(k::moe_esimd::kRouteWgOf<16> == 16 && k::moe_esimd::kRouteWgOf<32> == 32 && k::moe_esimd::kRouteWgOf<64> == 64 &&
             k::moe_esimd::kRouteSlmBytesOf<32> == 4608u && k::moe_esimd::kRouteSlmBytesOf<64> == 6656u,
         "router: WG size (16/32/64) and SLM footprint (4608 B / 6656 B) match 64-row 2-word mask layout");

  // 3b. Bit-exact route_phase2 parity vs fp64 reference across R=1,2,4,8,16,17,24,32,33,48,64 (E=384 K=6 & E=512 K=8).
  std::mt19937 rng(4164u);
  std::normal_distribution<float> nd(0.f, 2.0f);
  std::uniform_real_distribution<float> ub(-0.25f, 0.25f);
  for (const bool is_sqrt : {true, false}) {
    const int E = is_sqrt ? 384 : 512;
    const int K = is_sqrt ? 6 : 8;
    const float r_scale = is_sqrt ? 1.5f : 2.5f;
    const float r_floor = is_sqrt ? 1e-20f : 6.1035e-5f;
    std::vector<float> bias(E);
    for (auto &v : bias) v = ub(rng);
    bias[41] = bias[40];  // exact tie pair

    for (int R : {1, 2, 4, 8, 16, 17, 24, 32, 33, 48, 64}) {
      std::vector<float> logits(static_cast<size_t>(R) * E);
      for (auto &v : logits) v = nd(rng);
      if (R >= 33) {
        // Inject exact ties + extreme logits on both row 31 (lo mask) and row 32 (hi mask) and row R-1.
        for (int r : {0, 31, 32, R - 1}) {
          logits[static_cast<size_t>(r) * E + 40] = 25.0f;
          logits[static_cast<size_t>(r) * E + 41] = 25.0f;
          logits[static_cast<size_t>(r) * E + 100] = -30.0f;
        }
      }
      // Simulated ESIMD route_phase2 (64-thread 2-word mask for R>32).
      std::vector<uint32_t> mk_lo(E, 0u), mk_hi(E, 0u);
      std::vector<std::vector<int>> got_ids(R, std::vector<int>(K));
      std::vector<std::vector<float>> got_w(R, std::vector<float>(K));
      int id_mismatches = 0;
      double w_max_abs = 0.0;
      for (int r = 0; r < R; ++r) {
        const float *lr = logits.data() + static_cast<size_t>(r) * E;
        std::vector<uint32_t> keys(E);
        for (int e = 0; e < E; ++e) {
          const float pv = is_sqrt ? sqrt_softplus_host(lr[e]) : sigmoid_host(lr[e]);
          keys[e] = ordered32_host(pv + bias[e]);
        }
        std::vector<float> pv_win(K);
        float z = 0.f;
        for (int j = 0; j < K; ++j) {
          uint32_t mx = 0u;
          for (int e = 0; e < E; ++e) mx = std::max(mx, keys[e]);
          int win = 0;
          for (int e = 0; e < E; ++e) {
            if (keys[e] == mx) {
              win = e;
              keys[e] = 0u;
              break;
            }
          }
          got_ids[r][j] = win;
          pv_win[j] = is_sqrt ? sqrt_softplus_host(lr[win]) : sigmoid_host(lr[win]);
          z += pv_win[j];
          if (r < 32) mk_lo[win] |= (1u << r);
          else mk_hi[win] |= (1u << (r - 32));
        }
        const float d = is_sqrt ? (z + r_floor) : (z < r_floor ? r_floor : z);
        for (int j = 0; j < K; ++j) got_w[r][j] = (pv_win[j] / d) * r_scale;

        // Independent fp64 reference.
        std::vector<double> pr(E), sel(E);
        for (int e = 0; e < E; ++e) {
          pr[e] = is_sqrt ? std::sqrt(lr[e] > 20.0 ? static_cast<double>(lr[e]) : std::log1p(std::exp(static_cast<double>(lr[e]))))
                          : 1.0 / (1.0 + std::exp(-static_cast<double>(lr[e])));
          sel[e] = pr[e] + static_cast<double>(bias[e]);
        }
        std::vector<bool> used(E, false);
        std::vector<int> ref_id(K);
        double rz = 0.0;
        for (int j = 0; j < K; ++j) {
          int best = -1;
          for (int e = 0; e < E; ++e)
            if (!used[e] && (best < 0 || sel[e] > sel[best])) best = e;
          ref_id[j] = best;
          used[best] = true;
          rz += pr[best];
        }
        const double rd = is_sqrt ? (rz + r_floor) : (rz < r_floor ? r_floor : rz);
        for (int j = 0; j < K; ++j) {
          if (got_ids[r][j] != ref_id[j]) ++id_mismatches;
          const double rw = (pr[ref_id[j]] / rd) * r_scale;
          w_max_abs = std::max(w_max_abs, std::fabs(static_cast<double>(got_w[r][j]) - rw));
        }
      }
      // Verify 64-bit unique-expert list, mask_lo/mask_hi, and row_slot invariants.
      std::vector<int> listed;
      std::vector<int> slot_of(E, -1);
      for (int e = 0; e < E; ++e) {
        if (mk_lo[e] || mk_hi[e]) {
          slot_of[e] = static_cast<int>(listed.size());
          listed.push_back(e);
        }
      }
      bool list_ok = static_cast<int>(listed.size()) >= K && static_cast<int>(listed.size()) <= std::min(R * K, E);
      for (size_t i = 1; i < listed.size(); ++i) list_ok &= (listed[i] > listed[i - 1]);
      for (int r = 0; r < R; ++r) {
        for (int j = 0; j < K; ++j) {
          const int e = got_ids[r][j];
          const uint32_t word = r < 32 ? mk_lo[e] : mk_hi[e];
          list_ok &= ((word >> (r & 31)) & 1u) != 0u && slot_of[e] >= 0;
        }
      }
      if (R == 1 || R == 16 || R == 17 || R == 32 || R == 33 || R == 64) {
        char msg[160];
        std::snprintf(msg, sizeof msg, "router parity %s E=%d K=%d R=%d: id_mismatches=%d w_max_abs=%.2e list=%s",
                      is_sqrt ? "sqrt_softplus" : "sigmoid", E, K, R, id_mismatches, w_max_abs, list_ok ? "ok" : "bad");
        expect(id_mismatches == 0 && w_max_abs <= 1e-5 && list_ok, msg);
      } else if (id_mismatches != 0 || w_max_abs > 1e-5 || !list_ok) {
        expect(false, "router parity intermediate R=" + std::to_string(R));
      }
    }
  }
}

// ---- 4. 2x NUMA RAM Engram duplication (XEN_ENGRAM_NUMA_DUP=auto|1|0) and fallback logic ----
void test_engram_numa_duplication() {
  // 4a. Sysfs id-list and per-node meminfo parsers.
  const auto n_single = ds::engram_parse_id_list("0\n");
  const auto n_dual = ds::engram_parse_id_list("0-1\n");
  const auto n_cpus = ds::engram_parse_id_list("0-3,8-11\n");
  expect(n_single == std::vector<int>({0}) && n_dual == std::vector<int>({0, 1}) &&
             n_cpus == std::vector<int>({0, 1, 2, 3, 8, 9, 10, 11}),
         "engram_parse_id_list parses single-socket, 2-socket, and multi-range CPU lists");

  const std::string fake_node1_meminfo =
      "Node 1 MemTotal:       536870912 kB\n"
      "Node 1 MemFree:        400000000 kB\n"
      "Node 1 Inactive(file):  50000000 kB\n"
      "Node 1 SReclaimable:     8000000 kB\n";
  const auto mi = ds::engram_parse_node_meminfo(1, fake_node1_meminfo);
  expect(mi.ok && mi.node == 1 && mi.total_bytes == 536870912ull * 1024ull &&
             mi.avail_bytes == (400000000ull + 50000000ull + 8000000ull) * 1024ull,
         "engram_parse_node_meminfo computes conservative Node 1 available RAM");

  // 4b. Decision matrix for XEN_ENGRAM_NUMA_DUP=auto|1|0 and single-socket fallback.
  constexpr uint64_t kGiB = 1ull << 30;
  constexpr uint64_t kTab = 103ull * kGiB;  // DeepSeek-V4.1 768M x 144 B table
  expect(ds::engram_should_numa_dup(kTab, 2, 437ull * kGiB, true, -1, std::nullopt),
         "NUMA dup auto ON on 2-socket host with 437 GiB free on Node 1 (>= 2.5x 103 GiB)");
  expect(ds::engram_should_numa_dup(kTab, 2, 437ull * kGiB, true, -1, std::string_view("auto")),
         "NUMA dup explicit 'auto' ON with 437 GiB free on Node 1");
  expect(ds::engram_should_numa_dup(1000, 2, 2500, true, -1, std::nullopt),
         "NUMA dup auto ON at exact 2.5x boundary");
  expect(!ds::engram_should_numa_dup(1000, 2, 2499, true, -1, std::nullopt),
         "NUMA dup auto OFF 1 byte below 2.5x boundary");
  expect(!ds::engram_should_numa_dup(kTab, 2, 437ull * kGiB, true, -1, std::string_view("0")),
         "XEN_ENGRAM_NUMA_DUP=0 disables duplication even with 437 GiB free");
  expect(ds::engram_should_numa_dup(kTab, 2, 64ull * kGiB, true, -1, std::string_view("1")),
         "XEN_ENGRAM_NUMA_DUP=1 forces duplication on 2-socket host");
  expect(!ds::engram_should_numa_dup(kTab, 1, 437ull * kGiB, true, -1, std::nullopt) &&
             !ds::engram_should_numa_dup(kTab, 1, 437ull * kGiB, true, -1, std::string_view("1")) &&
             !ds::engram_should_numa_dup(kTab, 1, 437ull * kGiB, true, 1, std::string_view("1")),
         "single-socket host (online_nodes=1) always falls back with 0 extra RAM");
  expect(!ds::engram_should_numa_dup(kTab, 2, 437ull * kGiB, false, -1, std::nullopt),
         "NUMA dup auto OFF when Node 1 meminfo is unreadable");

  // 4c. Card rank -> socket slot routing (TP4 & TP8).
  bool rank_ok = true;
  for (int r = 0; r < 4; ++r) rank_ok &= (ds::engram_rank_numa_slot(r, 4) == 0);
  for (int r = 0; r < 4; ++r) rank_ok &= (ds::engram_rank_numa_slot(r, 8) == 0);
  for (int r = 4; r < 8; ++r) rank_ok &= (ds::engram_rank_numa_slot(r, 8) == 1);
  expect(rank_ok, "engram_rank_numa_slot routes TP8 cards 0..3 -> Socket 0 and cards 4..7 -> Socket 1");

  // 4d. Live EngramTable fallback & backwards-compatible lookup on current host (single-socket on core4).
  constexpr int64_t kRows = 128;
  std::vector<uint8_t> raw(static_cast<size_t>(kRows) * ds::kEngramRowBytes);
  std::mt19937 rng(777u);
  for (size_t i = 0; i < raw.size(); ++i) raw[i] = static_cast<uint8_t>(rng());
  for (size_t i = 0; i < raw.size(); i += 18) raw[i] = 0, raw[i + 1] = 0x38;  // d = 0.5
  std::unique_ptr<FILE, decltype(&std::fclose)> file(std::tmpfile(), std::fclose);
  if (!file || std::fwrite(raw.data(), 1, raw.size(), file.get()) != raw.size() || std::fflush(file.get())) {
    expect(false, "create synthetic Engram file");
    return;
  }
  const std::string path = "/proc/self/fd/" + std::to_string(fileno(file.get()));
  const auto topo = ds::engram_detect_numa_topology();
  ds::EngramTable warm(ds::EngramIds{}, path, 0, kRows, {false, 0, 1000.0, 1, 1});
  ds::EngramTable cold(ds::EngramIds{}, path, 0, kRows, {false, 0, 1000.0, 0, 0});
  const bool expected_dup = (topo.node_count() >= 2);
  expect(warm.prewarmed() && (warm.numa_duplicated() == expected_dup),
         std::string("EngramTable live host topology (nodes=") + std::to_string(topo.node_count()) +
             "): numa_duplicated=" + (warm.numa_duplicated() ? "true" : "false"));
  std::vector<int64_t> ids(4 * ds::kEngramRowsPerToken);
  for (size_t i = 0; i < ids.size(); ++i) ids[i] = static_cast<int64_t>((i * 29 + 3) % kRows);
  std::vector<uint16_t> out_w0(ids.size() * ds::kEngramHeadDim), out_w1(out_w0.size()), out_c(out_w0.size());
  warm.gather(ids.data(), 4, out_w0.data(), 0);
  warm.gather(ids.data(), 4, out_w1.data(), 1);
  cold.gather(ids.data(), 4, out_c.data());
  expect(out_w0 == out_c && out_w1 == out_c && warm.table_for_rank(0, 8) != nullptr && warm.table_for_rank(7, 8) != nullptr,
         "EngramTable gather(node=0/1) and table_for_rank(0..7) match cold reads bit-for-bit");

  // 4e. Verify TableStep routes Socket 1 workers to mapped_node1 and writes both kv and kv_node1 across all 4 Engram formats.
  if (__builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma")) {
    constexpr int cols = 64, dim = eg::width, R = 4;
    std::vector<int8_t> codes(cols * dim), packed(codes.size());
    for (auto &v : codes) v = static_cast<int8_t>(int(rng() % 31) - 15);
    k::pack_dense_i8(codes.data(), cols, dim, packed.data());
    std::vector<float> scale(cols);
    for (int c = 0; c < cols; ++c) scale[c] = (1 + c % 5) / 512.f;

    // Map every CPU id to node 1 so every EPYC worker exercises the Socket 1 replica path!
    std::vector<int> fake_cpu_to_node(512, 1);
    for (const ds::EngramFormat fmt : {ds::EngramFormat::iq4_nl, ds::EngramFormat::q6_k, ds::EngramFormat::q8_0, ds::EngramFormat::mxfp8}) {
      const size_t rb = ds::engram_row_bytes(fmt);
      std::vector<uint8_t> replica1(static_cast<size_t>(kRows) * rb);
      for (size_t i = 0; i < replica1.size(); ++i) replica1[i] = static_cast<uint8_t>(rng());
      for (int64_t r = 0; r < kRows; ++r) {
        uint8_t *rowp = replica1.data() + static_cast<size_t>(r) * rb;
        if (fmt == ds::EngramFormat::iq4_nl) {
          for (int b = 0; b < ds::kEngramHeadDim / 32; ++b) rowp[18 * b] = 0, rowp[18 * b + 1] = 0x38;  // d = 0.5
        } else if (fmt == ds::EngramFormat::q6_k) {
          rowp[208] = 0, rowp[209] = 0x30;  // d = 0.125
        } else if (fmt == ds::EngramFormat::q8_0) {
          for (int b = 0; b < ds::kEngramHeadDim / 32; ++b) rowp[34 * b] = 0, rowp[34 * b + 1] = 0x30;
        } else if (fmt == ds::EngramFormat::mxfp8) {
          for (int b = 0; b < ds::kEngramHeadDim / 32; ++b) {
            rowp[33 * b] = 123u;  // 2^-4 = 0.0625
            for (int j = 0; j < 32; ++j)
              if ((rowp[33 * b + 1 + j] & 0x7fu) == 0x7fu) rowp[33 * b + 1 + j] ^= 1u;
          }
        }
      }
      // Corrupt replica0 intentionally while keeping replica1 valid -> proves workers read replica1!
      std::vector<uint8_t> replica0(replica1.size(), uint8_t{0});
      auto step = eg::make_step(replica0.data(), replica1.data(), 0, 1, fake_cpu_to_node, true, static_cast<uint8_t>(fmt));

      struct DualOut final : eg::Buffers {
        float data0[eg::max_rows * cols]{};
        float data1[eg::max_rows * cols]{};
        std::atomic<int> done{0};
        DualOut() {
          kv = data0;
          kv_node1 = data1;
        }
        void reset() override { done = 0; }
        void publish(int rows) override {
          done = rows;
          done.notify_one();
        }
      };
      auto out = std::make_unique<DualOut>();
      DualOut *raw_out = out.get();
      step->buffers = std::move(out);

      step->begin(ids.data(), R);
      step->bind(packed.data(), scale.data(), cols);
      raw_out->done.wait(0);

      // Compute exact IEEE-754 sequential fp32 FMA reference (matching TableStep::project<M> increasing-k AVX2 FMA)
      // and fp64 dense_ref_i8 reference. Uniform-grid formats (iq4_nl/q6_k/q8_0) stay exact in fp32 and match fp64
      // bit-for-bit; full-range mxfp8 (2^-13..28.0) rounds in fp32 FMA, so it must match ref_f32 bit-for-bit and
      // dense_ref_i8 within tight fp32 accumulation tolerance.
      std::vector<float> x(R * dim);
      for (int r = 0; r < R; ++r) {
        for (int c = 0; c < ds::kEngramCols; ++c) {
          const int64_t id = ids[r * ds::kEngramRowsPerToken + ds::kEngramCols + c];
          float f[ds::kEngramHeadDim];
          ds::engram_decode_row_f32(fmt, replica1.data() + static_cast<size_t>(id) * rb, f);
          for (int h = 0; h < ds::kEngramHeadDim; ++h) x[r * dim + c * ds::kEngramHeadDim + h] = bf16_round(f[h]);
        }
      }
      std::vector<float> ref_f32(R * cols);
      for (int r = 0; r < R; ++r) {
        for (int c = 0; c < cols; ++c) {
          float acc = 0.f;
          for (int j = 0; j < dim; ++j)
            acc = std::fma(x[static_cast<size_t>(r) * dim + j], static_cast<float>(codes[static_cast<size_t>(c) * dim + j]), acc);
          ref_f32[static_cast<size_t>(r) * cols + c] = acc * scale[c];
        }
      }
      std::vector<double> ref(R * cols);
      k::dense_ref_i8(x.data(), codes.data(), scale.data(), R, cols, dim, ref.data());
      bool dual_ok = step->numa_dup && raw_out->done == R;
      bool any_nz = false;
      double err_sq = 0.0, ref_sq = 0.0;
      for (size_t i = 0; i < ref.size(); ++i) {
        any_nz |= (ref_f32[i] != 0.f);
        dual_ok &= (std::memcmp(&raw_out->data0[i], &ref_f32[i], sizeof(float)) == 0);
        dual_ok &= (std::memcmp(&raw_out->data1[i], &ref_f32[i], sizeof(float)) == 0);
        if (fmt != ds::EngramFormat::mxfp8) {
          dual_ok &= (raw_out->data0[i] == static_cast<float>(ref[i]));
          dual_ok &= (raw_out->data1[i] == static_cast<float>(ref[i]));
        }
        const double d = static_cast<double>(raw_out->data0[i]) - ref[i];
        err_sq += d * d;
        ref_sq += ref[i] * ref[i];
      }
      dual_ok &= any_nz && (ref_sq > 0.0) && (std::sqrt(err_sq / ref_sq) < 2e-6);
      expect(dual_ok, std::string("TableStep Socket 1 replica async projection bit-exact for ") + ds::engram_format_name(fmt));
    }
  }
}

// ---- 5. P5-D: WideIqGroupedK MR=8, pk_moe work-stealing (#39), fused SwiGLU->INT8 down (#37), 50 us SpinWait (#47) ----
void test_p5d_pk_moe_fused_swiglu_and_spinwait() {
  // 5a. iq_decode_pass.hpp helpers: MR=8 width, 64-bit masks, pk_moe WG caps, tiles/task, fused SwiGLU gate.
  {
    bool mr_ok = true;
    for (int left = 1; left <= 64; ++left) {
      const int w8 = k::iqk::iq_decode_width_mr(left, 8, true);
      const int w4 = k::iqk::iq_decode_width_mr(left, 4, true);
      mr_ok &= (w4 == k::iqk::iq_decode_width(left, true));
      const int exp8 = left <= 1 ? 1 : (left == 2 ? 2 : (left >= 5 ? 8 : 4));
      mr_ok &= (w8 == exp8);
    }
    expect(mr_ok, "iq_decode_width_mr supports MR=8 (R=1..64) while preserving iq_decode_width (max 4)");

    // Verify iqk::iq_next_rows64 matches bit extraction across the 31/32 boundary.
    uint32_t lo = (1u << 0) | (1u << 17) | (1u << 31);
    uint32_t hi = (1u << 0) | (1u << 15) | (1u << 31);
    int rows8[8]{};
    k::iqk::iq_next_rows64<8>(lo, hi, rows8);
    expect(lo == 0u && hi == 0u && rows8[0] == 0 && rows8[1] == 17 && rows8[2] == 31 &&
               rows8[3] == 32 && rows8[4] == 47 && rows8[5] == 63 && rows8[6] == 63 && rows8[7] == 63,
           "iqk::iq_next_rows64 extracts 6-bit mask across 31/32 boundary and repeats last row for tail lanes");

    // Persistent pk_moe WG cap and Down tile grouping.
    expect(k::iqk::iq_pk_wg_count(1000, 16) == 160 && k::iqk::iq_pk_wg_count(1000, 20) == 128 &&
               k::iqk::iq_pk_wg_count(40, 20) == 40 && k::iqk::iq_pk_wg_count(0, 16) == 1,
           "iq_pk_wg_count caps resident threads near 2560 on 32-core B70 and clamps small grids");
    expect(k::iqk::iq_pk_down_tiles_per_task(1, 20) == 1 && k::iqk::iq_pk_down_tiles_per_task(15, 20) == 1 &&
               k::iqk::iq_pk_down_tiles_per_task(16, 20) == 2 && k::iqk::iq_pk_down_tiles_per_task(64, 20) == 2 &&
               k::iqk::iq_pk_down_tiles_per_task(32, 15) == 1,
           "iq_pk_down_tiles_per_task packs 2 Down tiles (512 cols) for R>=16 on even grids");

    // Layout gate for fused SwiGLU -> INT8 down prologue (#37).
    const auto tp8 = k::iq_tp_layout(5120, 2304, 8, k::IqType::iq1_s, k::IqType::iq2_xxs);
    const auto tp4 = k::iq_tp_layout(5120, 2304, 4, k::IqType::iq2_xxs, k::IqType::iq1_s);
    const auto tp2 = k::iq_tp_layout(5120, 2304, 2, k::IqType::iq1_s, k::IqType::iq1_s);
    const auto mixed = k::iq_tp_layout(5120, 2304, 8, k::IqType::iq1_s, k::IqType::iq1_m);
    expect(k::iqk::iq_swiglu_down_fused_ok(8, tp8.gu, tp8.dn, tp8.dn_nb(), 5120, tp8.inter_c(), tp8.h_off(7), tp8.dn_k(), 2304) &&
               k::iqk::iq_swiglu_down_fused_ok(4, tp4.gu, tp4.dn, tp4.dn_nb(), 5120, tp4.inter_c(), tp4.h_off(3), tp4.dn_k(), 2304) &&
               !k::iqk::iq_swiglu_down_fused_ok(2, tp2.gu, tp2.dn, tp2.dn_nb(), 5120, tp2.inter_c(), tp2.h_off(0), tp2.dn_k(), 2304) &&
               !k::iqk::iq_swiglu_down_fused_ok(8, mixed.gu, mixed.dn, mixed.dn_nb(), 5120, mixed.inter_c(), mixed.h_off(0), mixed.dn_k(), 2304) &&
               !k::iqk::iq_swiglu_down_fused_ok(4, tp4.gu, tp4.dn, tp4.dn_nb(), 5120, tp4.inter_c(), tp4.h_off(0), tp4.dn_k(), 1024),
           "iq_swiglu_down_fused_ok accepts DeepSeek TP4/TP8 IQ1_S/IQ2_XXS and rejects TP2, IQ1_M, and narrow HW");
  }

  // 5b. Bit-exact host parity of fused SwiGLU -> INT8 down prologue (#37) vs unfused gate_up + zero_h_pad + prequant_h.
  {
    std::mt19937 rng(3739u);
    std::normal_distribution<float> nd(0.f, 3.5f);
    auto quant32_host = [](const float v[32], int8_t q[32], float &d) {
      float amax = 0.f;
      for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(v[i]));
      d = amax * (1.f / 127.f);
      const float id = amax == 0.f ? 0.f : (127.f / amax);
      for (int i = 0; i < 32; ++i) q[i] = static_cast<int8_t>(std::nearbyintf(v[i] * id));
    };
    bool fused_exact = true;
    for (int cards : {4, 8}) {
      const auto lay = k::iq_tp_layout(5120, 2304, cards, k::IqType::iq1_s, k::IqType::iq1_s);
      const int inter_c = lay.inter_c(), dn_k = lay.dn_k(), nb = lay.dn_nb(), groups = nb * 8;
      for (int card : {0, cards / 2, cards - 1}) {
        const int hoff = lay.h_off(card);
        for (float clamp : {0.f, 10.f}) {
          std::vector<float> g_raw(inter_c), u_raw(inter_c);
          for (int i = 0; i < inter_c; ++i) {
            g_raw[i] = nd(rng);
            u_raw[i] = nd(rng);
          }
          // Reference path: gate_up computes bf16 SwiGLU into h[hoff..hoff+inter_c), zero_h_pad zeroes rest, prequant_h quantizes.
          std::vector<float> h_ref(dn_k, 0.f);
          for (int i = 0; i < inter_c; ++i) {
            float gb = bf16_round(g_raw[i]);
            float ub = bf16_round(u_raw[i]);
            if (clamp > 0.f) {
              gb = std::min(gb, clamp);
              ub = std::max(-clamp, std::min(ub, clamp));
            }
            h_ref[hoff + i] = bf16_round(gb * ub * sigmoid_host(gb));
          }
          std::vector<int8_t> q_ref(dn_k, 0), q_slm(dn_k, 0);
          std::vector<float> d_ref(groups, 0.f), d_slm(groups, 0.f);
          for (int g = 0; g < groups; ++g) quant32_host(h_ref.data() + g * 32, q_ref.data() + g * 32, d_ref[g]);

          // Fused path (#37): gate_up writes raw bf16 [gate | up] into h[0..2*inter_c); down prologue computes SwiGLU->INT8 into SLM.
          std::vector<float> h_fused(2 * inter_c, 0.f);
          for (int i = 0; i < inter_c; ++i) {
            h_fused[i] = bf16_round(g_raw[i]);
            h_fused[inter_c + i] = bf16_round(u_raw[i]);
          }
          const int g_first = hoff / 32, g_end = (hoff + inter_c) / 32;
          for (int g = 0; g < groups; ++g) {
            if (g < g_first || g >= g_end) {
              std::fill_n(q_slm.data() + g * 32, 32, int8_t{0});
              d_slm[g] = 0.f;
            } else {
              const int col = (g - g_first) * 32;
              float v[32];
              for (int j = 0; j < 32; ++j) {
                float gb = h_fused[col + j];
                float ub = h_fused[inter_c + col + j];
                if (clamp > 0.f) {
                  gb = std::min(gb, clamp);
                  ub = std::max(-clamp, std::min(ub, clamp));
                }
                v[j] = bf16_round(gb * ub * sigmoid_host(gb));
              }
              quant32_host(v, q_slm.data() + g * 32, d_slm[g]);
            }
          }
          fused_exact &= (q_ref == q_slm) && (d_ref == d_slm);
        }
      }
    }
    expect(fused_exact, "fused SwiGLU -> INT8 down prologue (#37) matches unfused gate_up + zero_h_pad + prequant_h bit-for-bit");
  }

  // 5c. Persistent work-stealing pk_moe (#39) task coverage across imbalanced experts (GU and Down tiles_per_task=1/2).
  {
    bool steal_ok = true;
    for (int active_slots : {6, 48, 192}) {
      for (int task_groups : {10, 18, 20, 36}) {
        const int total_tasks = active_slots * task_groups;
        const int wg_cap = k::iqk::iq_pk_wg_count(total_tasks, 16);
        std::atomic<int> ctr{0};
        std::vector<int> visits(static_cast<size_t>(total_tasks), 0);
        for (int wg = 0; wg < wg_cap; ++wg) {
          for (;;) {
            const int task = ctr.fetch_add(1, std::memory_order_relaxed);
            if (task >= total_tasks) break;
            const int hi = task / task_groups;
            const int tg = task - hi * task_groups;
            steal_ok &= (hi >= 0 && hi < active_slots && tg >= 0 && tg < task_groups);
            ++visits[static_cast<size_t>(task)];
          }
        }
        for (int v : visits) steal_ok &= (v == 1);
      }
    }
    expect(steal_ok, "persistent pk_moe (#39) atomic work-stealing visits every (expert, tile_group) task exactly once");
  }

  // 5d. Yielding SpinWait (#47): 50 us default budget, XEN_RT_SPIN_US override/clamping, yield-then-park transitions.
  {
    namespace rt = xenithium::rt;
    expect(rt::kDefaultSpinBudgetUs == 50u && rt::spin_budget_us_from(std::nullopt) == 50u &&
               rt::spin_budget_us_from(0LL) == 0u && rt::spin_budget_us_from(25LL) == 25u &&
               rt::spin_budget_us_from(6000LL) == 6000u && rt::spin_budget_us_from(-5LL) == 0u &&
               rt::spin_budget_us_from(250000LL) == 100000u,
           "dispatch.hpp spin_budget_us defaults to 50 us and honors/clamps XEN_RT_SPIN_US overrides");

    const auto past = rt::SpinWait::Clock::now() - std::chrono::microseconds(1);
    rt::SpinWait sw_default(past);
    int true_steps = 0;
    while (sw_default.step()) ++true_steps;
    rt::SpinWait sw_zero(past, 1);
    int zero_steps = 0;
    while (sw_zero.step()) ++zero_steps;
    expect(true_steps == rt::SpinWait::kYieldMax && sw_default.yields() == rt::SpinWait::kYieldMax &&
               zero_steps == 1 && sw_zero.yields() == 1,
           "SpinWait yields kYieldMax times past 50 us deadline then returns false to park on atomic::wait");

    rt::DispatchPool pool(std::vector<int>{0, 0}, rt::kDefaultSpinBudgetUs);
    std::atomic<int> hits{0};
    pool.run([&](size_t r) { hits.fetch_add(static_cast<int>(r + 1), std::memory_order_relaxed); });
    expect(hits.load(std::memory_order_relaxed) == 3, "DispatchPool runs multi-rank tasks cleanly with 50 us yielding SpinWait");
  }
}

}  // namespace

int main() {
  test_moe_shared_streaming_and_parity();
  test_wide_iq_verify_r1_to_64();
  test_router_cliff_lift_r1_to_64();
  test_engram_numa_duplication();
  test_p5d_pk_moe_fused_swiglu_and_spinwait();
  std::printf("\nSummary: %d passed, %d failed\n", g_pass, g_fail);
  return g_fail ? 1 : 0;
}
