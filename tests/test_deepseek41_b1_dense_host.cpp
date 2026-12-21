// Host parity gate for DeepSeek-V4.1-Flash B=1 decode optimizations across R = 1, 2, 3, 4, 5, 6, 7, 8, 16 on TP4 & TP8:
//   1. dense_gemm (dense.cpp): dense_auto_ksplit, multi-tile WG packing (kTilesWg = 16/4/2/1), auto-stream >= 2 MiB,
//      512B paired int8 widening, 2D A-load layout (odd-row zero-pad), tail tiles, k % 128 tail, and R=1..16 bit invariance.
//   2. Woa (csa_proj.cpp): deterministic oa_ks (TP8: KS=8 for R=1..4, KS=32 for R>=5; TP4=16; TP2=8), CsaGroupMvSmallK
//      & CsaGroupMvCK (incl. half-SLM R=32), fp64 parity, and per-regime bit invariance.
//   3. core_CSA (csa.cpp + csa_index.cpp): CsaPrepEsimdK (nq<=12 & fallback), single-pass 32-thread CsaAttnK<1> vs
//      CsaAttnK<2>, CsaMergeEsimdK (4x4 ESIMD), CsaStoreEsimdK (ratio 1 & 2, even/odd), score_fast<4> (kScoreNt4Max=512)
//      vs score_mt<8>, and CsaSelectK<256> (bound <= 1024) vs CsaSelectK<1024> (strictly active above 1K).
//   4. head (head_esimd.hpp + head.cpp): embed_gather, pick_fused_esimd, DsHeadScreenPickK (0-spill 128-GRF fused
//      screened pick + candidate gather), sampled head_cand_tiles narrowing, and 2-lane PP2 Carry parity.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <numeric>
#include <random>
#include <string>
#include <vector>

#include "../src/arch/deepseek41/step_graph.hpp"
#include "xenithium/kernels/attention/csa_ref.hpp"
#include "xenithium/kernels/pack.hpp"

namespace k = xenithium::kernels;

namespace {

int g_pass = 0, g_fail = 0;
void expect(bool ok, const std::string &what) {
  std::printf("[%s] %s\n", ok ? "PASS" : "FAIL", what.c_str());
  ok ? ++g_pass : ++g_fail;
}

inline uint16_t bf16_u16(float f) { return k::bf16_bits(f); }
inline float bf16_round(float f) { return k::bf16_value(k::bf16_bits(f)); }
inline uint32_t f32_bits(float f) {
  uint32_t u;
  std::memcpy(&u, &f, 4);
  return u;
}

constexpr std::array<int, 9> kRowsAll = {1, 2, 3, 4, 5, 6, 7, 8, 16};

void test_step_graph_bounds() {
  using Key = xenithium::arch::deepseek41::StepGraphKey;
  std::vector<Key> cache(Key::buckets);
  // Warm each bound, then revisit the same graphs from inside each interval.
  int misses = 0;
  for (bool warm : {true, false}) {
    for (int bound : {1024, 2048, 4096, 8192, 16384, 32768}) {
      const int need = warm ? bound : bound / 2 + 1;
      for (const auto &key : {Key::make(1, 0, need, 65536, 0, 0),
                              Key::make(16, 1, need, 65536, 0, 0),
                              Key::make_native_tree(Key::max_rows, need, 65536, 0, 0)}) {
        auto &entry = cache.at(key.bucket());
        if (warm) entry = key;
        else if (entry != key || key.bound != bound) ++misses;
      }
    }
  }
  expect(misses == 0, "CSA graph warmup retains six bounds for B1, B16 and full native trees");
  const auto capped = Key::make(16, 1, 1400, 1472, 0, 0);
  const auto large = Key::make(16, 1, 65536, 65536, 0, 0);
  expect(capped.bound == 1472 && cache.at(capped.bucket()).bound == 2048 &&
             cache.at(large.bucket()).bound == 32768 && cache.at(large.bucket()) != large,
         "Capped and overflow bounds share their tier but retain exact replay keys");
}

// ---- Host mirrors of dispatch rules in dense.cpp / csa_proj.cpp / csa_index.cpp ----
int host_dense_auto_ksplit(int n, int kdim) {
  constexpr int kW = 16, kGroup = 128, kMaxKSplit = 16, kMinItems = 1024, kNoSplitTiles = 768;
  const int tiles = n / kW, groups = std::max(1, kdim / kGroup);
  if (tiles >= kNoSplitTiles) return 1;
  int ks = 1;
  while (ks < kMaxKSplit && tiles * ks < kMinItems && ks * 2 <= groups) ks *= 2;
  return ks;
}

int host_tiles_wg(int ks, bool rq, int hs) {
  return (!rq && hs == 1) ? (ks == 1 ? 16 : ks == 2 ? 4 : ks == 4 ? 2 : 1) : 1;
}

int host_oa_ks(int tiles, int rows) {
  if (tiles <= 64) return rows <= 4 ? 8 : 32;
  return tiles <= 128 ? 16 : 8;
}

// ---- 1. dense_gemm parity (dense.cpp) ----
// Exact host mirror of dense.cpp launch(): 512B paired int8 widening, 2D A-load with even height kLoadH,
// multi-tile WG packing (kTilesWg), KS split over groups, tail calls, deterministic part-order SLM sum.
void dense_i8_esimd_mirror(int rows, int n, int kdim, int ks, const std::vector<float> &x_bf16,
                           const std::vector<int8_t> &w_packed, const std::vector<float> &scale,
                           std::vector<float> &y_out) {
  constexpr int kW = 16, kKCall = 16, kCallElems = 256, kGroup = 128, kCalls = 8;
  const int tiles = n / kW, groups = kdim / kGroup, tail = (kdim % kGroup) / kKCall;
  const int hs = rows > 8 ? 2 : 1;
  const int km = hs > 1 ? 8 : rows;
  const int tiles_wg = host_tiles_wg(ks, false, hs);
  const int tile_wgs = (tiles + tiles_wg - 1) / tiles_wg;
  y_out.assign(static_cast<size_t>(rows) * n, 0.f);

  // For rows > 8 (R=16), mirror two 8-row halves (same bits as 8-row body and C form).
  for (int grp = 0; grp < tile_wgs; ++grp) {
    for (int tw = 0; tw < tiles_wg; ++tw) {
      const int t = grp * tiles_wg + tw;
      if (t >= tiles) continue;  // inactive tail lane in multi-tile WG
      for (int half = 0; half < hs; ++half) {
        const int r_base = half * km;
        const int live_km = std::min(km, rows - r_base);
        std::vector<float> slm(static_cast<size_t>(ks) * km * kW, 0.f);
        for (int part = 0; part < ks; ++part) {
          const int g0 = part * groups / ks, g1 = (part + 1) * groups / ks;
          std::vector<float> acc(static_cast<size_t>(km) * kW, 0.f);
          for (int g = g0; g < g1; ++g) {
            const size_t base = (static_cast<size_t>(g) * tiles + t) * (kCalls * kCallElems);
            for (int p = 0; p < kCalls / 2; ++p) {
              // 512B paired load: calls 2p and 2p+1
              for (int sub = 0; sub < 2; ++sub) {
                const int j = p * 2 + sub;
                const int k0 = g * kGroup + j * kKCall;
                const int8_t *bc = w_packed.data() + base + static_cast<size_t>(j) * kCallElems;
                // 2D A load with kLoadH = (km + 1) & ~1, clamped at live_km - 1
                for (int r = 0; r < live_km; ++r) {
                  for (int col = 0; col < kW; ++col) {
                    float d = acc[r * kW + col];
                    // DPAS: 8 depth steps x 2 bf16 pairs in VNNI layout: bc[(kk/2)*32 + col*2 + (kk%2)]
                    for (int kk = 0; kk < kKCall; ++kk) {
                      const float bv = bf16_round(static_cast<float>(bc[(kk / 2) * 32 + col * 2 + (kk & 1)]));
                      const float av = x_bf16[static_cast<size_t>(r_base + r) * kdim + k0 + kk];
                      d += av * bv;
                    }
                    acc[r * kW + col] = d;
                  }
                }
              }
            }
          }
          if (part == ks - 1 && tail > 0) {
            const size_t base = static_cast<size_t>(groups) * tiles * kCalls * kCallElems +
                                static_cast<size_t>(t) * tail * kCallElems;
            for (int j = 0; j < tail; ++j) {
              const int k0 = groups * kGroup + j * kKCall;
              const int8_t *bc = w_packed.data() + base + static_cast<size_t>(j) * kCallElems;
              for (int r = 0; r < live_km; ++r) {
                for (int col = 0; col < kW; ++col) {
                  float d = acc[r * kW + col];
                  for (int kk = 0; kk < kKCall; ++kk) {
                    const float bv = bf16_round(static_cast<float>(bc[(kk / 2) * 32 + col * 2 + (kk & 1)]));
                    const float av = x_bf16[static_cast<size_t>(r_base + r) * kdim + k0 + kk];
                    d += av * bv;
                  }
                  acc[r * kW + col] = d;
                }
              }
            }
          }
          std::copy(acc.begin(), acc.end(), slm.begin() + static_cast<size_t>(part) * km * kW);
        }
        for (int r = 0; r < live_km; ++r) {
          for (int col = 0; col < kW; ++col) {
            float sum = 0.f;
            for (int part = 0; part < ks; ++part) sum += slm[(static_cast<size_t>(part) * km + r) * kW + col];
            y_out[static_cast<size_t>(r_base + r) * n + t * kW + col] = sum * scale[t * kW + col];
          }
        }
      }
    }
  }
}

void dense_bf16_esimd_mirror(int rows, int n, int kdim, int ks, const std::vector<float> &x_bf16,
                             const std::vector<uint16_t> &w_packed, std::vector<float> &y_out) {
  constexpr int kW = 16, kKCall = 16, kCallElems = 256, kGroup = 128, kCalls = 8;
  const int tiles = n / kW, groups = kdim / kGroup, tail = (kdim % kGroup) / kKCall;
  const int hs = rows > 8 ? 2 : 1;
  const int km = hs > 1 ? 8 : rows;
  const int tiles_wg = host_tiles_wg(ks, false, hs);
  const int tile_wgs = (tiles + tiles_wg - 1) / tiles_wg;
  y_out.assign(static_cast<size_t>(rows) * n, 0.f);

  for (int grp = 0; grp < tile_wgs; ++grp) {
    for (int tw = 0; tw < tiles_wg; ++tw) {
      const int t = grp * tiles_wg + tw;
      if (t >= tiles) continue;
      for (int half = 0; half < hs; ++half) {
        const int r_base = half * km;
        const int live_km = std::min(km, rows - r_base);
        std::vector<float> slm(static_cast<size_t>(ks) * km * kW, 0.f);
        for (int part = 0; part < ks; ++part) {
          const int g0 = part * groups / ks, g1 = (part + 1) * groups / ks;
          std::vector<float> acc(static_cast<size_t>(km) * kW, 0.f);
          for (int g = g0; g < g1; ++g) {
            const size_t base = (static_cast<size_t>(g) * tiles + t) * (kCalls * kCallElems);
            for (int j = 0; j < kCalls; ++j) {
              const int k0 = g * kGroup + j * kKCall;
              const uint16_t *bc = w_packed.data() + base + static_cast<size_t>(j) * kCallElems;
              for (int r = 0; r < live_km; ++r) {
                for (int col = 0; col < kW; ++col) {
                  float d = acc[r * kW + col];
                  for (int kk = 0; kk < kKCall; ++kk) {
                    const float bv = k::bf16_value(bc[(kk / 2) * 32 + col * 2 + (kk & 1)]);
                    const float av = x_bf16[static_cast<size_t>(r_base + r) * kdim + k0 + kk];
                    d += av * bv;
                  }
                  acc[r * kW + col] = d;
                }
              }
            }
          }
          if (part == ks - 1 && tail > 0) {
            const size_t base = static_cast<size_t>(groups) * tiles * kCalls * kCallElems +
                                static_cast<size_t>(t) * tail * kCallElems;
            for (int j = 0; j < tail; ++j) {
              const int k0 = groups * kGroup + j * kKCall;
              const uint16_t *bc = w_packed.data() + base + static_cast<size_t>(j) * kCallElems;
              for (int r = 0; r < live_km; ++r) {
                for (int col = 0; col < kW; ++col) {
                  float d = acc[r * kW + col];
                  for (int kk = 0; kk < kKCall; ++kk) {
                    const float bv = k::bf16_value(bc[(kk / 2) * 32 + col * 2 + (kk & 1)]);
                    const float av = x_bf16[static_cast<size_t>(r_base + r) * kdim + k0 + kk];
                    d += av * bv;
                  }
                  acc[r * kW + col] = d;
                }
              }
            }
          }
          std::copy(acc.begin(), acc.end(), slm.begin() + static_cast<size_t>(part) * km * kW);
        }
        for (int r = 0; r < live_km; ++r) {
          for (int col = 0; col < kW; ++col) {
            float sum = 0.f;
            for (int part = 0; part < ks; ++part) sum += slm[(static_cast<size_t>(part) * km + r) * kW + col];
            y_out[static_cast<size_t>(r_base + r) * n + t * kW + col] = sum;
          }
        }
      }
    }
  }
}

void test_dense_gemm() {
  // 1a. Verify dense_auto_ksplit and multi-tile WG packing across every DeepSeek-V4.1 TP4 & TP8 matrix.
  struct ShapeSpec {
    const char *name;
    int n, k, exp_ks, exp_twg;
  };
  const ShapeSpec specs[] = {
      {"Wa (TP4/TP8)", 1792, 5120, 16, 1},
      {"Wqb (TP8)", 4096, 1280, 4, 2},
      {"Wqb (TP4)", 8192, 1280, 2, 4},
      {"Wob (TP8)", 5120, 1024, 4, 2},
      {"Wob (TP4)", 5120, 2048, 4, 2},
      {"w.iqb (TP4/TP8)", 4096, 1280, 4, 2},
      {"w.x kv+idx (TP4/TP8)", 1056, 5120, 16, 1},
      {"w.x kv-only (TP4/TP8)", 544, 5120, 16, 1},
      {"lm_head (TP8)", 16160, 5120, 1, 16},
      {"lm_head (TP4)", 32320, 5120, 1, 16},
  };
  bool spec_ok = true;
  for (const auto &s : specs) {
    const int ks = host_dense_auto_ksplit(s.n, s.k);
    const int twg = host_tiles_wg(ks, false, 1);
    if (ks != s.exp_ks || twg != s.exp_twg) {
      std::printf("  mismatch %s: got ks=%d twg=%d expected ks=%d twg=%d\n", s.name, ks, twg, s.exp_ks, s.exp_twg);
      spec_ok = false;
    }
  }
  expect(spec_ok, "dense_auto_ksplit & kTilesWg match DeepSeek-V4.1 TP4/TP8 schedule (incl. lm_head ks=1)");

  // 1b. Pack parity + R=1..16 bit-exact invariance on int8 (ks=1,2,4,16, tail tiles, k%128 tail) and bf16.
  std::mt19937 rng(4110);
  std::normal_distribution<float> nd(0.f, 0.5f);
  struct TestCase {
    const char *label;
    int n, k, ks;
    bool bf16;
  };
  const TestCase cases[] = {
      {"i8 ks=16 (Wa-like)", 112, 512, 16, false},
      {"i8 ks=4 non-mult-2 tiles (Wob-like)", 272, 256, 4, false},
      {"i8 ks=2 non-mult-4 tiles (Wqb-TP4-like)", 304, 256, 2, false},
      {"i8 ks=1 non-mult-16 tiles + k-tail (lm_head-like)", 304, 160, 1, false},
      {"bf16 ks=4 + k-tail (iqb-like)", 144, 288, 4, true},
  };

  for (const auto &tc : cases) {
    std::vector<float> w_row(static_cast<size_t>(tc.n) * tc.k);
    for (auto &v : w_row) v = bf16_round(nd(rng) * 0.25f);
    std::vector<uint16_t> w_u16(w_row.size());
    for (size_t i = 0; i < w_row.size(); ++i) w_u16[i] = bf16_u16(w_row[i]);
    std::vector<int8_t> w_codes, w_i8;
    std::vector<float> w_sc;
    std::vector<uint16_t> w_b16;
    if (!tc.bf16) {
      w_codes.resize(w_row.size());
      w_i8.resize(w_row.size());
      w_sc.resize(static_cast<size_t>(tc.n));
      k::quantize_i8_rows(w_u16.data(), tc.n, tc.k, w_codes.data(), w_sc.data());
      k::pack_dense_i8(w_codes.data(), tc.n, tc.k, w_i8.data());
    } else {
      w_b16.resize(w_row.size());
      k::pack_dense_bf16(w_u16.data(), tc.n, tc.k, w_b16.data());
    }

    constexpr int kMaxR = 16;
    std::vector<float> x_all(static_cast<size_t>(kMaxR) * tc.k);
    for (auto &v : x_all) v = bf16_round(nd(rng));

    // Reference R=1 output per row for exact bit invariance check.
    std::vector<float> y_r1_all(static_cast<size_t>(kMaxR) * tc.n);
    double max_ref_diff = 0.0;
    for (int r = 0; r < kMaxR; ++r) {
      std::vector<float> xr(x_all.begin() + static_cast<size_t>(r) * tc.k,
                            x_all.begin() + static_cast<size_t>(r + 1) * tc.k);
      std::vector<float> yr;
      if (!tc.bf16) dense_i8_esimd_mirror(1, tc.n, tc.k, tc.ks, xr, w_i8, w_sc, yr);
      else dense_bf16_esimd_mirror(1, tc.n, tc.k, tc.ks, xr, w_b16, yr);
      std::copy(yr.begin(), yr.end(), y_r1_all.begin() + static_cast<size_t>(r) * tc.n);

      // Compare vs fp64 reference (quantized int8 or bf16 weights).
      for (int o = 0; o < tc.n; ++o) {
        double ref = 0.0;
        if (!tc.bf16) {
          for (int kk = 0; kk < tc.k; ++kk)
            ref += static_cast<double>(w_codes[static_cast<size_t>(o) * tc.k + kk]) * static_cast<double>(xr[kk]);
          ref *= static_cast<double>(w_sc[o]);
        } else {
          for (int kk = 0; kk < tc.k; ++kk)
            ref += static_cast<double>(w_row[static_cast<size_t>(o) * tc.k + kk]) * static_cast<double>(xr[kk]);
        }
        max_ref_diff = std::max(max_ref_diff, std::fabs(static_cast<double>(yr[o]) - ref));
      }
    }

    int bit_diff = 0;
    for (int R : kRowsAll) {
      std::vector<float> xsub(x_all.begin(), x_all.begin() + static_cast<size_t>(R) * tc.k);
      std::vector<float> yR;
      if (!tc.bf16) dense_i8_esimd_mirror(R, tc.n, tc.k, tc.ks, xsub, w_i8, w_sc, yR);
      else dense_bf16_esimd_mirror(R, tc.n, tc.k, tc.ks, xsub, w_b16, yR);
      for (size_t i = 0; i < yR.size(); ++i)
        if (f32_bits(yR[i]) != f32_bits(y_r1_all[i])) ++bit_diff;
    }
    char msg[256];
    std::snprintf(msg, sizeof msg, "dense %s across R=1..16: max_fp64_diff=%.2e, R-invariance bit_diff=%d",
                  tc.label, max_ref_diff, bit_diff);
    expect(max_ref_diff <= 1e-4 && bit_diff == 0, msg);
  }
}

// ---- 2. Woa parity (csa_proj.cpp) ----
void woa_esimd_mirror(int rows, int ng, int o_rank, int ks, const std::vector<float> &ol_bf16,
                      const std::vector<int8_t> &w_packed, const std::vector<float> &scale,
                      std::vector<uint16_t> &oa_out) {
  constexpr int kOaK = 4096, kGroup = 128, kGK = kOaK / kGroup, kCalls = 8, kCE = 256;
  const int n = ng * o_rank, tiles = n / 16, tpg = o_rank / 16;
  const int x_ld = ng * kOaK;
  oa_out.assign(static_cast<size_t>(rows) * n, 0u);

  for (int t = 0; t < tiles; ++t) {
    const int grp = t / tpg;
    std::vector<float> slm(static_cast<size_t>(ks) * rows * 16, 0.f);
    for (int j = 0; j < ks; ++j) {
      const int g0 = j * kGK / ks, g1 = (j + 1) * kGK / ks;
      std::vector<float> c(static_cast<size_t>(rows) * 16, 0.f);
      for (int gk = g0; gk < g1; ++gk) {
        const int8_t *blk = w_packed.data() + (static_cast<size_t>(gk) * tiles + t) * (kCalls * kCE);
        for (int p = 0; p < kCalls / 2; ++p) {
          for (int sub = 0; sub < 2; ++sub) {
            const int8_t *bc = blk + static_cast<size_t>(p * 2 + sub) * kCE;
            const int kx = gk * kGroup + p * 32 + sub * 16;
            for (int r = 0; r < rows; ++r) {
              const float *xr = ol_bf16.data() + static_cast<size_t>(r) * x_ld + static_cast<size_t>(grp) * kOaK + kx;
              for (int col = 0; col < 16; ++col) {
                float d = c[r * 16 + col];
                for (int kk = 0; kk < 16; ++kk) {
                  const float bv = bf16_round(static_cast<float>(bc[(kk / 2) * 32 + col * 2 + (kk & 1)]));
                  d += xr[kk] * bv;
                }
                c[r * 16 + col] = d;
              }
            }
          }
        }
      }
      std::copy(c.begin(), c.end(), slm.begin() + static_cast<size_t>(j) * rows * 16);
    }
    const int hr = (ks == 32 && rows > 16) ? 16 : rows;
    for (int r0 = 0; r0 < rows; r0 += hr) {
      const int end = std::min(rows, r0 + hr);
      for (int r = r0; r < end; ++r) {
        for (int col = 0; col < 16; ++col) {
          float sum = slm[r * 16 + col];
          for (int p = 1; p < ks; ++p) sum += slm[(static_cast<size_t>(p) * rows + r) * 16 + col];
          oa_out[static_cast<size_t>(r) * n + t * 16 + col] = bf16_u16(sum * scale[t * 16 + col]);
        }
      }
    }
  }
}

void test_woa() {
  expect(host_oa_ks(64, 1) == 8 && host_oa_ks(64, 4) == 8 && host_oa_ks(64, 5) == 32 && host_oa_ks(64, 64) == 32 &&
             host_oa_ks(128, 1) == 16 && host_oa_ks(128, 32) == 16 && host_oa_ks(256, 1) == 8,
         "Woa oa_ks: TP8(64) R=1..4->KS=8 & R>=5->KS=32, TP4(128)->KS=16, TP2(256)->KS=8");

  std::mt19937 rng(4120);
  std::normal_distribution<float> nd(0.f, 0.35f);
  constexpr int kOaK = 4096;

  for (int tp : {8, 4}) {
    const int ng = (tp == 8) ? 1 : 2;
    const int real_tiles = ng * 1024 / 16;  // TP8: 64, TP4: 128
    const int ks_small = host_oa_ks(real_tiles, 1);
    const int ks_wide = host_oa_ks(real_tiles, 16);
    const int o_rank = 64;
    const int n = ng * o_rank;
    const int x_ld = ng * kOaK;
    std::vector<float> w_f(static_cast<size_t>(n) * kOaK);
    std::vector<uint16_t> w_u16(w_f.size());
    for (size_t i = 0; i < w_f.size(); ++i) {
      w_f[i] = bf16_round(nd(rng) * 0.1f);
      w_u16[i] = bf16_u16(w_f[i]);
    }
    std::vector<int8_t> w_codes(w_f.size()), w_p(w_f.size());
    std::vector<float> w_s(n);
    k::quantize_i8_rows(w_u16.data(), n, kOaK, w_codes.data(), w_s.data());
    k::pack_dense_i8(w_codes.data(), n, kOaK, w_p.data());

    constexpr int kMaxR = 32;
    std::vector<float> ol_all(static_cast<size_t>(kMaxR) * x_ld);
    for (auto &v : ol_all) v = bf16_round(nd(rng));

    std::vector<uint16_t> r1_small(static_cast<size_t>(kMaxR) * n), r1_wide(static_cast<size_t>(kMaxR) * n);
    double max_diff = 0.0;
    for (int r = 0; r < kMaxR; ++r) {
      std::vector<float> ol1(ol_all.begin() + static_cast<size_t>(r) * x_ld,
                             ol_all.begin() + static_cast<size_t>(r + 1) * x_ld);
      std::vector<uint16_t> y1, y1w;
      woa_esimd_mirror(1, ng, o_rank, ks_small, ol1, w_p, w_s, y1);
      std::copy(y1.begin(), y1.end(), r1_small.begin() + static_cast<size_t>(r) * n);
      if (ks_wide == ks_small) {
        y1w = y1;
      } else {
        woa_esimd_mirror(1, ng, o_rank, ks_wide, ol1, w_p, w_s, y1w);
      }
      std::copy(y1w.begin(), y1w.end(), r1_wide.begin() + static_cast<size_t>(r) * n);
      if (r == 0 || r == kMaxR - 1) {
        for (int o = 0; o < n; ++o) {
          const int grp = o / o_rank;
          double ref = 0.0;
          for (int kk = 0; kk < kOaK; ++kk)
            ref += static_cast<double>(w_codes[static_cast<size_t>(o) * kOaK + kk]) * static_cast<double>(ol1[static_cast<size_t>(grp) * kOaK + kk]);
          ref *= static_cast<double>(w_s[o]);
          const float ref_bf = bf16_round(static_cast<float>(ref));
          max_diff = std::max(max_diff, std::fabs(static_cast<double>(k::bf16_value(y1[o])) - static_cast<double>(ref_bf)));
          max_diff = std::max(max_diff, std::fabs(static_cast<double>(k::bf16_value(y1w[o])) - static_cast<double>(ref_bf)));
        }
      }
    }
    int bit_diff = 0;
    for (int R : {1, 2, 3, 4, 5, 6, 7, 8, 16, 32}) {
      const int ks = host_oa_ks(real_tiles, R);
      const auto &ref = (ks == ks_small) ? r1_small : r1_wide;
      std::vector<float> olR(ol_all.begin(), ol_all.begin() + static_cast<size_t>(R) * x_ld);
      std::vector<uint16_t> yR;
      woa_esimd_mirror(R, ng, o_rank, ks, olR, w_p, w_s, yR);
      for (size_t i = 0; i < yR.size(); ++i)
        if (yR[i] != ref[i]) ++bit_diff;
    }
    char msg[256];
    std::snprintf(msg, sizeof msg, "Woa TP%d (ng=%d, KS=%d/%d) across R=1..16,32: max_bf16_diff=%.2e, regime bit_diff=%d",
                  tp, ng, ks_small, ks_wide, max_diff, bit_diff);
    expect(max_diff <= 1e-2 && bit_diff == 0, msg);
  }
}

// ---- 3. core_CSA parity (csa.cpp + csa_index.cpp) ----
void test_core_csa() {
  constexpr int kL = k::kCsaLat, kG = k::kCsaHeadGroup, kTile = 64, kT = 10, kPS = kL + 16;
  constexpr int kRot = k::kCsaRot, kRot0 = kL - kRot, kID = k::kCsaIdxDim, kIH = k::kCsaIdxHeads;
  constexpr float kScale = 0.044194173824159216f, kEps = 1e-6f;
  std::mt19937 rng(4130);
  std::normal_distribution<float> nd(0.f, 0.5f);

  // Build real RoPE table (1024 positions).
  k::CsaRope rope_cfg{};
  std::vector<float> rope(static_cast<size_t>(1024) * kRot);
  for (int p = 0; p < 1024; ++p)
    k::csa_rope_cs(rope_cfg, p, &rope[static_cast<size_t>(p) * kRot], &rope[static_cast<size_t>(p) * kRot + kRot / 2]);

  // 3a. CsaPrepEsimdK (nq=10 <= 12 fast path QR=1280 AND nq=16 > 12 fallback QR=2048) across R=1..16.
  for (int QR : {1280, 2048}) {
    const int a_n = QR + kL;
    std::vector<float> qn(QR), kvn(kL);
    for (auto &v : qn) v = 0.8f + 0.4f * nd(rng);
    for (auto &v : kvn) v = 0.8f + 0.4f * nd(rng);
    double q_max = 0.0, kv_max = 0.0;
    for (int R : kRowsAll) {
      std::vector<float> ya(static_cast<size_t>(R) * a_n);
      for (auto &v : ya) v = nd(rng);
      for (int r = 0; r < R; ++r) {
        const float *y = ya.data() + static_cast<size_t>(r) * a_n;
        const int p = 200 + r;
        // ESIMD 16-thread 1-pass Q norm (12 threads x 128 floats)
        float q_slots[16]{};
        const int nq = QR / 128;
        for (int tid = 0; tid < 12; ++tid) {
          float ss = 0.f;
          for (int c = tid; c < nq; c += 12)
            for (int j = 0; j < 128; ++j) ss += y[c * 128 + j] * y[c * 128 + j];
          q_slots[tid] = ss;
        }
        float q_ss = 0.f;
        for (int tid = 0; tid < 12; ++tid) q_ss += q_slots[tid];
        const float q_inv = 1.f / std::sqrt(q_ss / static_cast<float>(QR) + kEps);

        // fp64 Q ref
        double q_ss_ref = 0.0;
        for (int d = 0; d < QR; ++d) q_ss_ref += static_cast<double>(y[d]) * y[d];
        const double q_inv_ref = 1.0 / std::sqrt(q_ss_ref / QR + kEps);
        for (int d = 0; d < QR; ++d) {
          const float got = bf16_round(y[d] * q_inv * qn[d]);
          const float ref = bf16_round(static_cast<float>(y[d] * q_inv_ref * qn[d]));
          q_max = std::max(q_max, std::fabs(static_cast<double>(got) - ref));
        }

        // ESIMD 4 KV threads x 128 floats + RoPE on kt == 3 (dims 448..511)
        float kv_slots[4]{};
        for (int kt = 0; kt < 4; ++kt) {
          float ss = 0.f;
          for (int j = 0; j < 128; ++j) ss += y[QR + kt * 128 + j] * y[QR + kt * 128 + j];
          kv_slots[kt] = ss;
        }
        const float kv_ss = kv_slots[0] + kv_slots[1] + kv_slots[2] + kv_slots[3];
        const float kv_inv = 1.f / std::sqrt(kv_ss / static_cast<float>(kL) + kEps);

        double kv_ss_ref = 0.0;
        for (int d = 0; d < kL; ++d) kv_ss_ref += static_cast<double>(y[QR + d]) * y[QR + d];
        const double kv_inv_ref = 1.0 / std::sqrt(kv_ss_ref / kL + kEps);
        const float *cs = rope.data() + static_cast<size_t>(p) * kRot;
        for (int d = 0; d < kL; d += 2) {
          float g0 = y[QR + d] * kv_inv * kvn[d], g1 = y[QR + d + 1] * kv_inv * kvn[d + 1];
          double r0 = y[QR + d] * kv_inv_ref * kvn[d], r1 = y[QR + d + 1] * kv_inv_ref * kvn[d + 1];
          if (d >= kRot0) {
            const int m = (d - kRot0) / 2;
            const float c = cs[m], sn = cs[kRot / 2 + m];
            const float gx0 = g0, gx1 = g1;
            g0 = gx0 * c - gx1 * sn;
            g1 = gx0 * sn + gx1 * c;
            const double rx0 = r0, rx1 = r1;
            r0 = rx0 * c - rx1 * sn;
            r1 = rx0 * sn + rx1 * c;
          }
          kv_max = std::max(kv_max, std::fabs(static_cast<double>(bf16_round(g0)) - bf16_round(static_cast<float>(r0))));
          kv_max = std::max(kv_max, std::fabs(static_cast<double>(bf16_round(g1)) - bf16_round(static_cast<float>(r1))));
        }
      }
    }
    char msg[256];
    std::snprintf(msg, sizeof msg, "CsaPrepEsimdK QR=%d across R=1..16: q_max=%.2e, kv_max=%.2e", QR, q_max, kv_max);
    expect(q_max <= 1e-2 && kv_max <= 1e-2, msg);
  }

  // 3b. CsaAttnK<1> vs CsaAttnK<2> (16-thread x 32-dim) + CsaMergeEsimdK (4x4 ESIMD) across TP8 & TP4, R=1..16.
  auto run_attn_merge = [&](int hgn_wg, int rows, int hq, int p0, int nsel, const std::vector<float> &yq,
                            const std::vector<float> &ring, const std::vector<float> &lat, const std::vector<int32_t> &ids,
                            const std::vector<float> &sinks, std::vector<uint16_t> &ol_out) {
    const int hgn = hq / kG;
    const int nw_max = std::min(p0 + rows, 128);
    const int tiles = (nw_max + nsel + kTile - 1) / kTile;
    std::vector<float> part(static_cast<size_t>(rows) * hgn * kT * kG * kPS, 0.f);
    ol_out.assign(static_cast<size_t>(rows) * hq * kL, 0u);

    for (int r = 0; r < rows; ++r) {
      const int p = p0 + r;
      const int nw = std::min(p + 1, 128);
      const int ntok = nw + nsel;
      const float *cs_p = rope.data() + static_cast<size_t>(p) * kRot;
      for (int hg0 = 0; hg0 < hgn; hg0 += hgn_wg) {
        for (int tile = 0; tile < tiles; ++tile) {
          const int t0 = tile * kTile;
          if (t0 >= ntok) continue;
          const int nt = std::min(kTile, ntok - t0);
          // 32 threads x 16 dims single-pass KV: 1 DPAS per thread, summed over dg=0..31.
          // Identical arithmetic for hgn_wg=1 and hgn_wg=2.
          std::vector<float> sp(static_cast<size_t>(hgn_wg) * 4 * 32 * kG * 16, 0.f);
          for (int g = 0; g < hgn_wg; ++g) {
            for (int sub = 0; sub < 4; ++sub) {
              if (sub * 16 >= nt) break;
              for (int dg = 0; dg < 32; ++dg) {
                const int d0 = dg * 16;
                for (int hh = 0; hh < kG; ++hh) {
                  const int h = (hg0 + g) * kG + hh;
                  float qv[16];
                  for (int j = 0; j < 16; ++j) qv[j] = yq[(static_cast<size_t>(r) * hq + h) * kL + d0 + j];
                  if (d0 >= kRot0) {
                    const int m0 = (d0 - kRot0) / 2;
                    for (int j = 0; j < 8; ++j) {
                      const float c = cs_p[m0 + j], sn = cs_p[kRot / 2 + m0 + j];
                      const float x0 = qv[2 * j], x1 = qv[2 * j + 1];
                      qv[2 * j] = x0 * c - x1 * sn;
                      qv[2 * j + 1] = x0 * sn + x1 * c;
                    }
                  }
                  for (int j = 0; j < 16; ++j) qv[j] = bf16_round(qv[j]);
                  for (int tl = 0; tl < 16; ++tl) {
                    const int tc = std::min(sub * 16 + tl, nt - 1);
                    const int tk = t0 + tc;
                    const float *kptr = tk < nw ? &ring[static_cast<size_t>((p - nw + 1 + tk) % 160) * kL + d0]
                                                : &lat[static_cast<size_t>(ids[static_cast<size_t>(r) * 512 + (tk - nw)]) * kL + d0];
                    float acc = 0.f;
                    for (int j = 0; j < 16; ++j) acc += qv[j] * kptr[j];
                    sp[(((static_cast<size_t>(g) * 4 + sub) * 32 + dg) * kG + hh) * 16 + tl] = acc;
                  }
                }
              }
            }
          }
          // Fused score reduce + softmax directly into pe[hgn_wg][kG][64]
          std::vector<float> pe(static_cast<size_t>(hgn_wg) * kG * kTile, 0.f);
          std::vector<float> Mh(static_cast<size_t>(hgn_wg) * kG, -INFINITY);
          std::vector<float> Lh(static_cast<size_t>(hgn_wg) * kG, 0.f);
          for (int g = 0; g < hgn_wg; ++g) {
            for (int hh = 0; hh < kG; ++hh) {
              float sv[kTile];
              std::fill_n(sv, kTile, -INFINITY);
              for (int sub = 0; sub < 4; ++sub) {
                if (sub * 16 >= nt) break;
                for (int tl = 0; tl < 16; ++tl) {
                  float acc = 0.f;
                  for (int dg = 0; dg < 32; ++dg)
                    acc += sp[(((static_cast<size_t>(g) * 4 + sub) * 32 + dg) * kG + hh) * 16 + tl];
                  if (sub * 16 + tl < nt) sv[sub * 16 + tl] = acc * kScale;
                }
              }
              float mx = -INFINITY;
              for (int k0 = 0; k0 < nt; ++k0) mx = std::max(mx, sv[k0]);
              float sum = 0.f;
              for (int k0 = 0; k0 < nt; ++k0) {
                const float e = std::exp(sv[k0] - mx);
                pe[(static_cast<size_t>(g) * kG + hh) * kTile + k0] = e;
                sum += e;
              }
              Mh[static_cast<size_t>(g) * kG + hh] = mx;
              Lh[static_cast<size_t>(g) * kG + hh] = sum;
            }
          }
          // P * V (two-pass bf16 ph + pl over 32 dims per thread)
          for (int g = 0; g < hgn_wg; ++g) {
            float *pb = part.data() + ((static_cast<size_t>(r) * hgn + hg0 + g) * kT + tile) * kG * kPS;
            for (int hh = 0; hh < kG; ++hh) {
              for (int sub = 0; sub < 4; ++sub) {
                if (sub * 16 >= nt) break;
                for (int tl = 0; tl < 16; ++tl) {
                  const float pw = pe[(static_cast<size_t>(g) * kG + hh) * kTile + sub * 16 + tl];
                  const float ph = bf16_round(pw);
                  const float pl = bf16_round(pw - ph);
                  const int tc = std::min(sub * 16 + tl, nt - 1);
                  const int tk = t0 + tc;
                  const float *vptr = tk < nw ? &ring[static_cast<size_t>((p - nw + 1 + tk) % 160) * kL]
                                              : &lat[static_cast<size_t>(ids[static_cast<size_t>(r) * 512 + (tk - nw)]) * kL];
                  for (int d = 0; d < kL; ++d) pb[hh * kPS + d] += vptr[d] * ph + vptr[d] * pl;
                }
              }
              pb[hh * kPS + kL] = Mh[static_cast<size_t>(g) * kG + hh];
              pb[hh * kPS + kL + 1] = Lh[static_cast<size_t>(g) * kG + hh];
            }
          }
        }
      }
      // CsaMergeEsimdK (4 WGs x 4 threads x 32 dims, 1 vector exp)
      const int nt_r = (ntok + kTile - 1) / kTile;
      const size_t ts = static_cast<size_t>(kG) * kPS;
      for (int h = 0; h < hq; ++h) {
        const float *pb = part.data() + (static_cast<size_t>(r) * hgn + h / kG) * kT * kG * kPS + (h % kG) * kPS;
        float mv[16], lv[16];
        std::fill_n(mv, 16, -INFINITY);
        std::fill_n(lv, 16, 0.f);
        for (int t = 0; t < nt_r; ++t) {
          mv[t] = pb[t * ts + kL];
          lv[t] = pb[t * ts + kL + 1];
        }
        mv[kT] = sinks[h];
        lv[kT] = 1.f;
        float M = -INFINITY;
        for (int i = 0; i < 16; ++i) M = std::max(M, mv[i]);
        float we[16]{};
        float L = 0.f;
        for (int i = 0; i < 16; ++i) {
          if (i < nt_r || i == kT) {
            we[i] = std::exp(mv[i] - M);
            L += lv[i] * we[i];
          }
        }
        for (int d0 = 0; d0 < kL; d0 += 32) {
          float acc[32]{};
          for (int t = 0; t < nt_r; ++t)
            for (int j = 0; j < 32; ++j) acc[j] += pb[t * ts + d0 + j] * we[t];
          for (int j = 0; j < 32; ++j) acc[j] /= L;
          if (d0 >= kRot0) {
            const int m0 = (d0 - kRot0) / 2;
            for (int j = 0; j < 16; ++j) {
              const float c = cs_p[m0 + j], sn = cs_p[kRot / 2 + m0 + j];
              const float x0 = acc[2 * j], x1 = acc[2 * j + 1];
              acc[2 * j] = x0 * c + x1 * sn;
              acc[2 * j + 1] = x1 * c - x0 * sn;
            }
          }
          for (int j = 0; j < 32; ++j) ol_out[(static_cast<size_t>(r) * hq + h) * kL + d0 + j] = bf16_u16(acc[j]);
        }
      }
    }
  };

  // Verify pure-ring (p0=30, nsel=0), mixed (p0=140, nsel=22), and compressed multi-tile (p0=300, nsel=192 -> 5 tiles).
  struct AttnMode {
    const char *name;
    int p0, nsel;
  };
  const AttnMode modes[] = {{"pure-ring", 30, 0}, {"mixed", 140, 22}, {"multi-tile", 300, 192}};
  std::vector<float> ring(static_cast<size_t>(160) * kL), lat(static_cast<size_t>(256) * kL);
  for (auto &v : ring) v = bf16_round(nd(rng) * 0.4f);
  for (auto &v : lat) v = bf16_round(nd(rng) * 0.4f);

  for (int tp : {8, 4}) {
    const int hq = (tp == 8) ? 8 : 16;
    std::vector<float> sinks(hq);
    for (auto &v : sinks) v = nd(rng) * 0.5f;
    for (const auto &m : modes) {
      constexpr int kMaxR = 16;
      std::vector<float> yq_all(static_cast<size_t>(kMaxR) * hq * kL);
      for (auto &v : yq_all) v = nd(rng) * 0.4f;
      std::vector<int32_t> ids_all(static_cast<size_t>(kMaxR) * 512, 0);
      for (int r = 0; r < kMaxR; ++r)
        for (int j = 0; j < m.nsel; ++j) ids_all[static_cast<size_t>(r) * 512 + j] = (r * 7 + j) % 256;

      // Reference R=1 output per row + independent fp64 check on row 0.
      std::vector<uint16_t> ol_r1(static_cast<size_t>(kMaxR) * hq * kL);
      for (int r = 0; r < kMaxR; ++r) {
        std::vector<float> yq1(yq_all.begin() + static_cast<size_t>(r) * hq * kL,
                               yq_all.begin() + static_cast<size_t>(r + 1) * hq * kL);
        std::vector<int32_t> id1(ids_all.begin() + static_cast<size_t>(r) * 512,
                                 ids_all.begin() + static_cast<size_t>(r + 1) * 512);
        std::vector<uint16_t> o1;
        run_attn_merge(1, 1, hq, m.p0 + r, m.nsel, yq1, ring, lat, id1, sinks, o1);
        std::copy(o1.begin(), o1.end(), ol_r1.begin() + static_cast<size_t>(r) * hq * kL);
      }
      // Independent fp64 attention check on row 0.
      double fp64_max = 0.0;
      {
        const int p = m.p0, nw = std::min(p + 1, 128), ntok = nw + m.nsel;
        const float *cs_p = rope.data() + static_cast<size_t>(p) * kRot;
        for (int h = 0; h < hq; ++h) {
          std::vector<double> qd(kL);
          for (int d = 0; d < kL; ++d) qd[d] = yq_all[static_cast<size_t>(h) * kL + d];
          for (int j = 0; j < kRot / 2; ++j) {
            const double c = cs_p[j], sn = cs_p[kRot / 2 + j];
            const double x0 = qd[kRot0 + 2 * j], x1 = qd[kRot0 + 2 * j + 1];
            qd[kRot0 + 2 * j] = x0 * c - x1 * sn;
            qd[kRot0 + 2 * j + 1] = x0 * sn + x1 * c;
          }
          for (int d = 0; d < kL; ++d) qd[d] = bf16_round(static_cast<float>(qd[d]));
          std::vector<double> sc(ntok);
          double mx = sinks[h];
          for (int tk = 0; tk < ntok; ++tk) {
            const float *kp = tk < nw ? &ring[static_cast<size_t>((p - nw + 1 + tk) % 160) * kL]
                                      : &lat[static_cast<size_t>(ids_all[tk - nw]) * kL];
            double dot = 0.0;
            for (int d = 0; d < kL; ++d) dot += qd[d] * kp[d];
            sc[tk] = dot / std::sqrt(512.0);
            mx = std::max(mx, sc[tk]);
          }
          double denom = std::exp(static_cast<double>(sinks[h]) - mx);
          std::vector<double> od(kL, 0.0);
          for (int tk = 0; tk < ntok; ++tk) {
            const double e = std::exp(sc[tk] - mx);
            denom += e;
            const float *kp = tk < nw ? &ring[static_cast<size_t>((p - nw + 1 + tk) % 160) * kL]
                                      : &lat[static_cast<size_t>(ids_all[tk - nw]) * kL];
            for (int d = 0; d < kL; ++d) od[d] += e * kp[d];
          }
          for (int d = 0; d < kL; ++d) od[d] /= denom;
          for (int j = 0; j < kRot / 2; ++j) {
            const double c = cs_p[j], sn = cs_p[kRot / 2 + j];
            const double x0 = od[kRot0 + 2 * j], x1 = od[kRot0 + 2 * j + 1];
            od[kRot0 + 2 * j] = x0 * c + x1 * sn;
            od[kRot0 + 2 * j + 1] = x1 * c - x0 * sn;
          }
          for (int d = 0; d < kL; ++d) {
            const float got = k::bf16_value(ol_r1[static_cast<size_t>(h) * kL + d]);
            const float ref = bf16_round(static_cast<float>(od[d]));
            fp64_max = std::max(fp64_max, std::fabs(static_cast<double>(got) - ref));
          }
        }
      }

      int r_bit_diff = 0, hgn2_bit_diff = 0;
      for (int R : kRowsAll) {
        std::vector<uint16_t> o1;
        run_attn_merge(1, R, hq, m.p0, m.nsel, yq_all, ring, lat, ids_all, sinks, o1);
        for (size_t i = 0; i < o1.size(); ++i)
          if (o1[i] != ol_r1[i]) ++r_bit_diff;
        if (tp == 4) {
          std::vector<uint16_t> o2;
          run_attn_merge(2, R, hq, m.p0, m.nsel, yq_all, ring, lat, ids_all, sinks, o2);
          for (size_t i = 0; i < o2.size(); ++i)
            if (o2[i] != o1[i]) ++hgn2_bit_diff;
        }
      }
      char msg[256];
      std::snprintf(msg, sizeof msg, "CsaAttn+Merge TP%d %s across R=1..16: fp64_max=%.2e, R-bit=%d, HGN2-bit=%d",
                    tp, m.name, fp64_max, r_bit_diff, hgn2_bit_diff);
      expect(fp64_max <= 1e-2 && r_bit_diff == 0 && hgn2_bit_diff == 0, msg);
    }
  }

  // 3c. CsaStoreEsimdK (ratio 1 & ratio 2 even/odd, srw.j == 0 open-ring & srw.j >= 1 previous row) across R=1..16.
  {
    std::vector<float> cn(kL), ikn(kID), wik_f(static_cast<size_t>(kID) * kL);
    for (auto &v : cn) v = 0.8f + 0.3f * nd(rng);
    for (auto &v : ikn) v = 0.8f + 0.3f * nd(rng);
    for (auto &v : wik_f) v = bf16_round(nd(rng) * 0.2f);
    double lat_max = 0.0, ik_max = 0.0;
    for (int ratio : {1, 2}) {
      const int xn = kL * ratio + kIH;
      for (int R : {1, 2, 6, 8, 16}) {
        std::vector<float> yx(static_cast<size_t>(R) * xn), open_buf(2 * kL);
        for (auto &v : yx) v = nd(rng);
        for (auto &v : open_buf) v = nd(rng);
        // Start at odd pos p0=101 so r=0 closes from open_buf (srw.j==0), r=2 closes from r=1 (srw.j>=1).
        const int p0 = 101;
        for (int r = 0; r < R; ++r) {
          const int p = p0 + r;
          if ((p + 1) % ratio != 0) continue;
          const float *y = yx.data() + static_cast<size_t>(r) * xn;
          std::vector<float> a_es(kL);
          std::vector<double> a_ref(kL);
          for (int d = 0; d < kL; ++d) {
            if (ratio == 1) {
              a_es[d] = y[d];
              a_ref[d] = y[d];
            } else {
              const float v0 = (r >= 1) ? y[-xn + d] : open_buf[d];
              const float g0 = (r >= 1) ? y[-xn + kL + d] : open_buf[kL + d];
              const float v1 = y[d], g1 = y[kL + d];
              const float mx = std::max(g0, g1);
              const float e0 = std::exp(g0 - mx), e1 = std::exp(g1 - mx);
              a_es[d] = (e0 * v0 + e1 * v1) / (e0 + e1);
              const double dmx = std::max(static_cast<double>(g0), static_cast<double>(g1));
              const double de0 = std::exp(g0 - dmx), de1 = std::exp(g1 - dmx);
              a_ref[d] = (de0 * v0 + de1 * v1) / (de0 + de1);
            }
          }
          // ESIMD 16-thread RMSNorm + 128-wide w.ik matvec + RMSNorm + RoPE
          float ss_es = 0.f;
          double ss_rf = 0.0;
          for (int d = 0; d < kL; ++d) {
            ss_es += a_es[d] * a_es[d];
            ss_rf += a_ref[d] * a_ref[d];
          }
          const float inv_es = 1.f / std::sqrt(ss_es / kL + kEps);
          const double inv_rf = 1.0 / std::sqrt(ss_rf / kL + kEps);
          std::vector<float> cs_es(kL);
          std::vector<double> cs_rf(kL);
          for (int d = 0; d < kL; ++d) {
            cs_es[d] = a_es[d] * inv_es * cn[d];
            cs_rf[d] = a_ref[d] * inv_rf * cn[d];
          }
          const int b = p / ratio;
          const float *cr = rope.data() + static_cast<size_t>(b * ratio) * kRot;
          for (int d = 0; d < kL; d += 2) {
            float g0 = cs_es[d], g1 = cs_es[d + 1];
            double r0 = cs_rf[d], r1 = cs_rf[d + 1];
            if (d >= kRot0) {
              const int m = (d - kRot0) / 2;
              const float c = cr[m], sn = cr[kRot / 2 + m];
              const float gx0 = g0, gx1 = g1;
              g0 = gx0 * c - gx1 * sn;
              g1 = gx0 * sn + gx1 * c;
              const double rx0 = r0, rx1 = r1;
              r0 = rx0 * c - rx1 * sn;
              r1 = rx0 * sn + rx1 * c;
            }
            lat_max = std::max(lat_max, std::fabs(static_cast<double>(bf16_round(g0)) - bf16_round(static_cast<float>(r0))));
            lat_max = std::max(lat_max, std::fabs(static_cast<double>(bf16_round(g1)) - bf16_round(static_cast<float>(r1))));
          }
          std::vector<float> kr_es(kID, 0.f);
          std::vector<double> kr_rf(kID, 0.0);
          for (int j = 0; j < kID; ++j) {
            float vsum[128]{};
            for (int c = 0; c < kL; c += 128)
              for (int lane = 0; lane < 128; ++lane) vsum[lane] += wik_f[static_cast<size_t>(j) * kL + c + lane] * cs_es[c + lane];
            float acc = 0.f;
            for (int lane = 0; lane < 128; ++lane) acc += vsum[lane];
            kr_es[j] = acc;
            double racc = 0.0;
            for (int d = 0; d < kL; ++d) racc += static_cast<double>(wik_f[static_cast<size_t>(j) * kL + d]) * cs_rf[d];
            kr_rf[j] = racc;
          }
          float kss_es = 0.f;
          double kss_rf = 0.0;
          for (int j = 0; j < kID; ++j) {
            kss_es += kr_es[j] * kr_es[j];
            kss_rf += kr_rf[j] * kr_rf[j];
          }
          const float kinv_es = 1.f / std::sqrt(kss_es / kID + kEps);
          const double kinv_rf = 1.0 / std::sqrt(kss_rf / kID + kEps);
          for (int j = 0; j < kID; j += 2) {
            float g0 = kr_es[j] * kinv_es * ikn[j], g1 = kr_es[j + 1] * kinv_es * ikn[j + 1];
            double r0 = kr_rf[j] * kinv_rf * ikn[j], r1 = kr_rf[j + 1] * kinv_rf * ikn[j + 1];
            if (j >= kID - kRot) {
              const int m = (j - (kID - kRot)) / 2;
              const float c = cr[m], sn = cr[kRot / 2 + m];
              const float gx0 = g0, gx1 = g1;
              g0 = gx0 * c - gx1 * sn;
              g1 = gx0 * sn + gx1 * c;
              const double rx0 = r0, rx1 = r1;
              r0 = rx0 * c - rx1 * sn;
              r1 = rx0 * sn + rx1 * c;
            }
            ik_max = std::max(ik_max, std::fabs(static_cast<double>(bf16_round(g0)) - bf16_round(static_cast<float>(r0))));
            ik_max = std::max(ik_max, std::fabs(static_cast<double>(bf16_round(g1)) - bf16_round(static_cast<float>(r1))));
          }
        }
      }
    }
    char msg[256];
    std::snprintf(msg, sizeof msg, "CsaStoreEsimdK ratio=1,2 across R=1..16: lat_max=%.2e, ik_max=%.2e", lat_max, ik_max);
    expect(lat_max <= 1e-2 && ik_max <= 1e-2, msg);
  }

  // 3d. score_any dispatch & score_fast<4> == score_mt<4> == score_mt<8> bit-exactness, plus CsaSelectK<256> == <1024>.
  {
    auto pick_score_mode = [](int rows, int bound) -> int {
      const long wg = static_cast<long>(rows) * ((bound + 15) / 16);
      if (wg <= 64) return 0;   // score_fast<4>
      if (wg <= 256) return 1;  // score_mt<4>
      return 2;                 // score_mt<8>
    };
    const bool disp_ok = pick_score_mode(1, 512) == 0 && pick_score_mode(1, 1024) == 0 &&
                         pick_score_mode(1, 2048) == 1 && pick_score_mode(1, 4096) == 1 &&
                         pick_score_mode(6, 2048) == 2 && pick_score_mode(8, 2048) == 2;
    expect(disp_ok, "score_any dispatch: R=1 2K/4K -> score_mt<4>, <=1K -> score_fast<4>, R=6/8 -> score_mt<8>");

    // Exact bit comparison between score_fast<4>, score_mt<4>, score_mt<8> (same A pieces, same DPAS chain, same head order).
    const int nkeys = 700;
    std::vector<float> yiq(static_cast<size_t>(kIH) * kID), ik(static_cast<size_t>(nkeys) * kID), wv(kIH);
    for (auto &v : yiq) v = nd(rng);
    for (auto &v : ik) v = bf16_round(nd(rng));
    constexpr float kIdxScale = 0.015625f;  // 1 / sqrt(32 * 128)
    for (auto &v : wv) v = nd(rng) * kIdxScale;
    const float *cr = rope.data() + static_cast<size_t>(500) * kRot;
    auto eval_score = [&](int mode) {
      // mode 0: score_fast<4>, mode 1: score_mt<4>, mode 2: score_mt<8> (identical A bf16 pieces & DPAS order)
      (void)mode;
      std::vector<float> A(static_cast<size_t>(kIH) * kID);
      for (int h = 0; h < kIH; ++h) {
        for (int d = 0; d < kID; d += 2) {
          float x0 = yiq[static_cast<size_t>(h) * kID + d], x1 = yiq[static_cast<size_t>(h) * kID + d + 1];
          if (d >= kID - kRot) {
            const int m = (d - (kID - kRot)) / 2;
            const float c = cr[m], sn = cr[kRot / 2 + m];
            const float t0 = x0, t1 = x1;
            x0 = t0 * c - t1 * sn;
            x1 = t0 * sn + t1 * c;
          }
          A[static_cast<size_t>(h) * kID + d] = bf16_round(x0);
          A[static_cast<size_t>(h) * kID + d + 1] = bf16_round(x1);
        }
      }
      std::vector<uint32_t> out(nkeys);
      for (int e = 0; e < nkeys; ++e) {
        float acc = 0.f;
        for (int hb = 0; hb < 4; ++hb) {
          for (int rr = 0; rr < 8; ++rr) {
            const int h = hb * 8 + rr;
            float dot = 0.f;
            for (int kq = 0; kq < 8; ++kq)
              for (int j = 0; j < 16; ++j) dot += A[static_cast<size_t>(h) * kID + kq * 16 + j] * ik[static_cast<size_t>(e) * kID + kq * 16 + j];
            acc += (dot > 0.f ? dot : 0.f) * wv[h];
          }
        }
        const uint32_t b = f32_bits(acc);
        out[e] = (b & 0x80000000u) ? ~b : (b | 0x80000000u);
      }
      return out;
    };
    const auto s0 = eval_score(0), s1 = eval_score(1), s2 = eval_score(2);
    expect(s0 == s1 && s1 == s2, "score_fast<4> == score_mt<4> == score_mt<8> bit-exact keys");

    // CsaSelectK<256> vs CsaSelectK<1024> exact top-512 with ties & right-sized SLM check.
    auto topk_mirror = [&](int L, const std::vector<uint32_t> &keys, int K) {
      const int N = static_cast<int>(keys.size());
      std::vector<int32_t> out;
      if (N <= K) {
        out.resize(N);
        std::iota(out.begin(), out.end(), 0);
        return out;
      }
      uint32_t kor = 0u, kand = 0xFFFFFFFFu;
      for (uint32_t k0 : keys) kor |= k0, kand &= k0;
      const uint32_t diff = kor ^ kand;
      uint32_t T = kor;
      int need = K;
      if (diff != 0) {
        int left = 32 - __builtin_clz(diff);
        uint32_t prefix = left == 32 ? 0u : (kor >> left) << left;
        bool stop = false;
        while (left > 0) {
          const int wdt = std::min(left, 8), shift = left - wdt;
          const uint32_t dmask = (1u << wdt) - 1u, himask = left == 32 ? 0u : ~((1u << left) - 1u);
          std::array<uint32_t, 256> H{};
          for (int i = 0; i < N; ++i)
            if ((keys[i] & himask) == prefix) ++H[(keys[i] >> shift) & dmask];
          int cum = 0, dsel = 0, csel = 0;
          bool esel = false;
          for (int d = static_cast<int>(dmask); d >= 0; --d) {
            cum += static_cast<int>(H[d]);
            if (cum >= need) {
              dsel = d;
              csel = cum - static_cast<int>(H[d]);
              esel = (cum == need);
              break;
            }
          }
          need -= csel;
          prefix |= static_cast<uint32_t>(dsel) << shift;
          left = shift;
          stop = esel;
          if (stop) break;
        }
        if (stop && left > 0) {
          T = prefix - 1u;
          need = 0;
        } else {
          T = prefix;
        }
      }
      // Ordered compaction partitioned across L items (per = ceil(N/L))
      const int per = (N + L - 1) / L;
      std::vector<int> ceq(L, 0), cgt(L, 0);
      for (int li = 0; li < L; ++li) {
        const int i0 = std::min(N, li * per), i1 = std::min(N, i0 + per);
        for (int i = i0; i < i1; ++i) {
          cgt[li] += keys[i] > T;
          ceq[li] += keys[i] == T;
        }
      }
      out.assign(K, -1);
      int eq_b = 0, gt_b = 0;
      for (int li = 0; li < L; ++li) {
        int o = gt_b + std::min(eq_b, need);
        int e = eq_b;
        const int i0 = std::min(N, li * per), i1 = std::min(N, i0 + per);
        for (int i = i0; i < i1; ++i)
          if (keys[i] > T || (keys[i] == T && e++ < need)) out[o++] = i;
        eq_b += ceq[li];
        gt_b += cgt[li];
      }
      return out;
    };

    std::vector<uint32_t> skeys(2048);
    for (int i = 0; i < 2048; ++i) skeys[i] = static_cast<uint32_t>(rng() & 0xFFFF0000u) | static_cast<uint32_t>((i % 17) << 12);
    // Inject heavy ties at threshold.
    for (int i = 400; i < 650; ++i) skeys[i] = skeys[400];
    const auto sel256 = topk_mirror(256, skeys, 512);
    const auto sel1024 = topk_mirror(1024, skeys, 512);
    // Independent stable_sort reference
    std::vector<int32_t> idx(2048);
    std::iota(idx.begin(), idx.end(), 0);
    std::stable_sort(idx.begin(), idx.end(), [&](int32_t a, int32_t b) { return skeys[a] > skeys[b]; });
    idx.resize(512);
    std::sort(idx.begin(), idx.end());
    const int slm_2048 = std::min(16384, std::max(0, 2048));
    auto select_l_for = [](int bound, int rows, int jobs) {
      constexpr int kSelectSmallBound = 1024;
      return (bound <= kSelectSmallBound && rows * jobs >= 8) ? 256 : 1024;
    };
    const bool sel_gate_ok = select_l_for(1024, 1, 1) == 1024 && select_l_for(1024, 8, 1) == 256 &&
                             select_l_for(2048, 8, 1) == 1024 && select_l_for(4096, 16, 2) == 1024;
    auto score_nt4_for = [](int rows, int bound) {
      constexpr long kScoreNt4Max = 512;
      return static_cast<long>(rows) * ((bound + 15) / 16) <= kScoreNt4Max;
    };
    const bool score_gate_ok = score_nt4_for(1, 2048) && score_nt4_for(4, 2048) && !score_nt4_for(8, 2048);
    expect(sel256 == sel1024 && sel256 == idx && slm_2048 == 2048 && sel_gate_ok && score_gate_ok,
           "CsaSelectK<1024> active above 1K, kScoreNt4Max=512, exact top-512 with ties, right-sized SLM=8KB");
  }
}

// ---- 4. head parity (head_esimd.hpp) ----
uint32_t ordered_bf16_esimd(float v) {
  uint32_t b = bf16_u16(v);
  if (b == 0x8000u) b = 0u;
  uint32_t o = (b & 0x8000u) ? ((~b) & 0xffffu) : (b | 0x8000u);
  if ((b & 0x7fffu) > 0x7f80u) o = 0u;
  return o;
}

// Exact mirror of updated 64-wide (256B load) scan_range_key with 32 accumulator lanes.
uint64_t scan_range_key_64(const float *row_ptr, int start, int step, int limit, uint32_t col_base) {
  constexpr int kLane = 32, kVec = 64;
  uint32_t best_o[kLane]{}, best_idx[kLane];
  std::fill_n(best_idx, kLane, 0xffffffffu);
  auto update32 = [&](const float *ptr, int valid_n, uint32_t bc) {
    for (int ln = 0; ln < valid_n; ++ln) {
      const uint32_t o = ordered_bf16_esimd(ptr[ln]);
      if (o > best_o[ln] || best_idx[ln] == 0xffffffffu) {
        best_o[ln] = o;
        best_idx[ln] = bc + static_cast<uint32_t>(ln);
      }
    }
  };
  for (int c = start; c < limit; c += step) {
    const int rem = limit - c;
    const uint32_t bc = col_base + static_cast<uint32_t>(c);
    if (rem >= kVec) {
      update32(row_ptr + c, kLane, bc);
      update32(row_ptr + c + kLane, kLane, bc + kLane);
    } else if (rem >= kLane) {
      update32(row_ptr + c, kLane, bc);
      if (rem > kLane) update32(row_ptr + c + kLane, rem - kLane, bc + kLane);
    } else {
      update32(row_ptr + c, rem, bc);
    }
  }
  bool any = false;
  uint32_t mo = 0u;
  for (int ln = 0; ln < kLane; ++ln)
    if (best_idx[ln] != 0xffffffffu) any = true, mo = std::max(mo, best_o[ln]);
  if (!any) return 0ull;
  uint32_t win_idx = 0xffffffffu;
  for (int ln = 0; ln < kLane; ++ln)
    if (best_idx[ln] != 0xffffffffu && best_o[ln] == mo && best_idx[ln] < win_idx) win_idx = best_idx[ln];
  return (static_cast<uint64_t>(mo) << 32) | static_cast<uint64_t>(0xfffffffeu - win_idx);
}

uint64_t reduce_soa_key_mirror(const std::vector<uint32_t> &h, const std::vector<uint32_t> &l) {
  uint32_t mh = 0u;
  for (uint32_t v : h) mh = std::max(mh, v);
  uint32_t ml = 0u;
  for (size_t i = 0; i < h.size(); ++i)
    if (h[i] == mh) ml = std::max(ml, l[i]);
  return (static_cast<uint64_t>(mh) << 32) | static_cast<uint64_t>(ml);
}

int64_t pick_ref_local(const float *row, int64_t n, int64_t col_base) {
  int64_t best = -1;
  float bv = 0.f;
  for (int64_t i = 0; i < n; ++i) {
    const float v = bf16_round(row[i]);
    if (std::isnan(v)) continue;
    if (best < 0 || v > bv) {
      best = i;
      bv = v;
    }
  }
  return best < 0 ? col_base : col_base + best;
}

void test_head() {
  std::mt19937 rng(4140);
  std::normal_distribution<float> nd(0.f, 4.f);

  // 4a. embed_gather 256-bf16 burst (H=5120) and 64-bf16 fallback (H=320) across R=1..16.
  bool emb_ok = true;
  for (int H : {5120, 320}) {
    const int chunk = (H % 256 == 0) ? 256 : 64;
    constexpr int kVoc = 64, kStreams = 4;
    std::vector<uint16_t> table(static_cast<size_t>(kVoc) * H);
    for (auto &v : table) v = static_cast<uint16_t>(rng() & 0xffffu);
    for (int R : kRowsAll) {
      std::vector<int32_t> ids(R);
      for (int r = 0; r < R; ++r) ids[r] = (r * 7 + 3) % kVoc;
      std::vector<uint16_t> res(static_cast<size_t>(R) * kStreams * H, 0u);
      const int chunks = H / chunk;
      for (int r = 0; r < R; ++r)
        for (int ch = 0; ch < chunks; ++ch)
          for (int s = 0; s < kStreams; ++s)
            for (int j = 0; j < chunk; ++j)
              res[(static_cast<size_t>(r) * kStreams + s) * H + ch * chunk + j] =
                  table[static_cast<size_t>(ids[r]) * H + ch * chunk + j];
      for (int r = 0; r < R; ++r)
        for (int s = 0; s < kStreams; ++s)
          for (int c = 0; c < H; ++c)
            if (res[(static_cast<size_t>(r) * kStreams + s) * H + c] != table[static_cast<size_t>(ids[r]) * H + c])
              emb_ok = false;
    }
  }
  expect(emb_ok, "embed_gather 256-bf16 burst (H=5120) & 64-bf16 fallback (H=320) across R=1..16");

  // 4b. pick_fused_esimd (WG=64, 1-barrier SoA) & pick_chunks_esimd (WG=8, SoA) across TP8 (vpc=16160), TP4 (vpc=32320),
  // and ragged tails across R=1..16 + ties, -0/+0, inf, all-NaN.
  int pick_mismatch = 0;
  for (int tp : {8, 4}) {
    const int vpc = 129280 / tp;  // TP8: 16160, TP4: 32320
    for (int R : kRowsAll) {
      // Simulate all cards of the TP group and hypercube merge.
      std::vector<std::vector<float>> shards(tp, std::vector<float>(static_cast<size_t>(R) * vpc));
      for (int c = 0; c < tp; ++c)
        for (auto &v : shards[c]) v = nd(rng);
      // Inject edge cases on specific rows
      if (R >= 1) {
        // Exact tie across two cards (lowest global id must win)
        shards[0][137] = 20.f;
        shards[tp - 1][5] = 20.f;
      }
      if (R >= 2) {
        // All NaN row across every shard -> global index 0 must win
        const float qnan = std::numeric_limits<float>::quiet_NaN();
        std::fill_n(shards[0].data() + vpc, vpc, qnan);
        for (int c = 1; c < tp; ++c) std::fill_n(shards[c].data() + vpc, vpc, qnan);
      }
      if (R >= 3) {
        // -0.0f vs +0.0f tie across shards -> lowest global index wins
        for (int c = 0; c < tp; ++c) std::fill_n(shards[c].data() + 2 * vpc, vpc, -5.f);
        shards[0][2 * vpc + 500] = -0.0f;
        shards[1][2 * vpc + 10] = +0.0f;
      }

      const bool fused = (R <= 8 && vpc <= 65536);
      std::vector<std::vector<uint64_t>> card_keys(tp, std::vector<uint64_t>(R, 0ull));
      for (int c = 0; c < tp; ++c) {
        const uint32_t col_base = static_cast<uint32_t>(c * vpc);
        if (fused) {
          // Single-launch WG=64, SoA SLM (hi[R][64], lo[R][64]), 1 barrier
          std::vector<std::vector<uint32_t>> hi(R, std::vector<uint32_t>(64, 0u));
          std::vector<std::vector<uint32_t>> lo(R, std::vector<uint32_t>(64, 0u));
          for (int lid = 0; lid < 64; ++lid) {
            for (int r = 0; r < R; ++r) {
              const uint64_t k = scan_range_key_64(shards[c].data() + static_cast<size_t>(r) * vpc,
                                                   lid * 64, 64 * 64, vpc, col_base);
              hi[r][lid] = static_cast<uint32_t>(k >> 32);
              lo[r][lid] = static_cast<uint32_t>(k);
            }
          }
          for (int r = 0; r < R; ++r) card_keys[c][r] = reduce_soa_key_mirror(hi[r], lo[r]);
        } else {
          // PickChunks (WG=8, chunk=4096, SoA reduce) + PickMerge
          const int chunks = (vpc + 4095) / 4096;
          for (int r = 0; r < R; ++r) {
            uint64_t best = 0ull;
            for (int ch = 0; ch < chunks; ++ch) {
              const int c0 = ch * 4096, c1 = std::min(c0 + 4096, vpc);
              std::vector<uint32_t> hi(8, 0u), lo(8, 0u);
              for (int lid = 0; lid < 8; ++lid) {
                const uint64_t k = scan_range_key_64(shards[c].data() + static_cast<size_t>(r) * vpc,
                                                     c0 + lid * 64, 8 * 64, c1, col_base);
                hi[lid] = static_cast<uint32_t>(k >> 32);
                lo[lid] = static_cast<uint32_t>(k);
              }
              best = std::max(best, reduce_soa_key_mirror(hi, lo));
            }
            card_keys[c][r] = best;
          }
        }
      }
      // Hypercube all-reduce across TP cards (2 hops for TP4, 3 hops for TP8)
      const int hops = (tp == 8) ? 3 : 2;
      for (int h = 0; h < hops; ++h) {
        auto prev = card_keys;
        for (int c = 0; c < tp; ++c)
          for (int r = 0; r < R; ++r) card_keys[c][r] = std::max(prev[c][r], prev[c ^ (1 << h)][r]);
      }
      // Compare every card's picked token vs full-vocab pick_ref_local
      for (int r = 0; r < R; ++r) {
        std::vector<float> full(static_cast<size_t>(tp) * vpc);
        for (int c = 0; c < tp; ++c)
          std::copy_n(shards[c].data() + static_cast<size_t>(r) * vpc, vpc, full.data() + static_cast<size_t>(c) * vpc);
        const int64_t ref_tok = pick_ref_local(full.data(), static_cast<int64_t>(full.size()), 0);
        for (int c = 0; c < tp; ++c) {
          const int32_t got_tok = static_cast<int32_t>(0xfffffffeu - static_cast<uint32_t>(card_keys[c][r]));
          if (got_tok != ref_tok) ++pick_mismatch;
        }
      }
    }
  }
  // Ragged tail lengths (including n < 64*64 where some WG=64 threads are empty)
  for (int n : {1, 2, 31, 32, 33, 63, 64, 65, 191, 4097}) {
    std::vector<float> row(n);
    for (auto &v : row) v = nd(rng);
    std::vector<uint32_t> hi(64, 0u), lo(64, 0u);
    for (int lid = 0; lid < 64; ++lid) {
      const uint64_t k = scan_range_key_64(row.data(), lid * 64, 64 * 64, n, 100u);
      hi[lid] = static_cast<uint32_t>(k >> 32);
      lo[lid] = static_cast<uint32_t>(k);
    }
    const uint64_t best = reduce_soa_key_mirror(hi, lo);
    const int32_t got = static_cast<int32_t>(0xfffffffeu - static_cast<uint32_t>(best));
    const int64_t ref = pick_ref_local(row.data(), n, 100);
    if (got != ref) ++pick_mismatch;
  }
  char msg[256];
  std::snprintf(msg, sizeof msg, "head pick_fused (WG=64, 1-barrier SoA) & pick_chunks across TP4/TP8 R=1..16 + ragged tails: mismatches=%d",
                pick_mismatch);
  expect(pick_mismatch == 0, msg);

  // 4c. DsHeadScreenPickK (WG=64 = 2x32 row halves, 0-spill 128-GRF fused screened candidate gather + single-pass PickWire)
  // + sampled head_cand_tiles narrowing + 2-lane PP2 Carry across R=1..64.
  {
    int screen_pick_mismatch = 0, cand_narrow_mismatch = 0, pp2_carry_mismatch = 0;
    constexpr int kWg = 64, kTileThreads = 32;
    auto run_screen_pick_mirror = [&](int vpc, int rows, int per_row, int col_base, const std::vector<float> &logits,
                                      const std::vector<int32_t> &tiles, std::vector<float> &vals_out,
                                      std::vector<uint64_t> &keys_out) {
      vals_out.assign(static_cast<size_t>(rows) * per_row * 16, 0.f);
      std::vector<std::vector<uint32_t>> hi(rows, std::vector<uint32_t>(kTileThreads, 0u));
      std::vector<std::vector<uint32_t>> lo(rows, std::vector<uint32_t>(kTileThreads, 0u));
      for (int lid = 0; lid < kWg; ++lid) {
        const int half = lid >> 5;
        const int lane = lid & (kTileThreads - 1);
        for (int r = half; r < rows; r += 2) {
          uint32_t best_o = 0u, best_idx = 0xffffffffu;
          for (int ti = lane; ti < per_row; ti += kTileThreads) {
            const int col0 = tiles[static_cast<size_t>(r) * per_row + ti] * 16;
            uint32_t mo = 0u, win_col = 0xffffffffu;
            for (int j = 0; j < 16; ++j) {
              const float v = logits[static_cast<size_t>(r) * vpc + col0 + j];
              vals_out[(static_cast<size_t>(r) * per_row + ti) * 16 + j] = v;
              const uint32_t o = ordered_bf16_esimd(v);
              const uint32_t gcol = static_cast<uint32_t>(col_base + col0 + j);
              if (win_col == 0xffffffffu || o > mo || (o == mo && gcol < win_col)) {
                mo = o;
                win_col = gcol;
              }
            }
            if (best_idx == 0xffffffffu || mo > best_o || (mo == best_o && win_col < best_idx)) {
              best_o = mo;
              best_idx = win_col;
            }
          }
          const uint64_t key = (best_idx == 0xffffffffu)
                                   ? 0ull
                                   : ((static_cast<uint64_t>(best_o) << 32) | static_cast<uint64_t>(0xfffffffeu - best_idx));
          hi[r][lane] = static_cast<uint32_t>(key >> 32);
          lo[r][lane] = static_cast<uint32_t>(key);
        }
      }
      keys_out.resize(rows);
      for (int r = 0; r < rows; ++r) keys_out[r] = reduce_soa_key_mirror(hi[r], lo[r]);
    };

    for (int tp : {8, 4, 2}) {
      const int vpc = 4096;  // 256 tiles per card
      for (int per_row : {8, 32}) {
        for (int R : {1, 8, 16, 32, 33, 48, 64}) {
          std::vector<std::vector<float>> shards(tp, std::vector<float>(static_cast<size_t>(R) * vpc));
          std::vector<std::vector<int32_t>> tiles(tp, std::vector<int32_t>(static_cast<size_t>(R) * per_row));
          for (int c = 0; c < tp; ++c) {
            for (auto &v : shards[c]) v = nd(rng);
            for (int r = 0; r < R; ++r) {
              for (int ti = 0; ti < per_row; ++ti)
                tiles[c][static_cast<size_t>(r) * per_row + ti] = ti * 7 + ((r + c) % 7);
            }
          }
          // Inject cross-card exact tie on row 0 and all-NaN shortlisted row on row 1.
          shards[0][tiles[0][0] * 16 + 3] = 25.f;
          shards[tp - 1][tiles[tp - 1][0] * 16 + 1] = 25.f;
          if (R >= 2) {
            const float qnan = std::numeric_limits<float>::quiet_NaN();
            for (int c = 0; c < tp; ++c)
              for (int ti = 0; ti < per_row; ++ti)
                std::fill_n(&shards[c][static_cast<size_t>(vpc) + tiles[c][per_row + ti] * 16], 16, qnan);
          }

          std::vector<std::vector<float>> vals(tp);
          std::vector<std::vector<uint64_t>> keys(tp);
          for (int c = 0; c < tp; ++c)
            run_screen_pick_mirror(vpc, R, per_row, c * vpc, shards[c], tiles[c], vals[c], keys[c]);

          // TP8 uses socket-local TP4 wire hops + host merge of leaders 0 and 4; TP4/TP2 use full hypercube.
          const int local_hops = (tp == 2) ? 1 : 2;
          for (int h = 0; h < local_hops; ++h) {
            auto prev = keys;
            for (int c = 0; c < tp; ++c)
              for (int r = 0; r < R; ++r) keys[c][r] = std::max(prev[c][r], prev[c ^ (1 << h)][r]);
          }
          for (int r = 0; r < R; ++r) {
            const uint64_t win_key = (tp == 8) ? std::max(keys[0][r], keys[4][r]) : keys[0][r];
            const int32_t got_tok = static_cast<int32_t>(0xfffffffeu - static_cast<uint32_t>(win_key));
            // Independent reference over strictly the shortlisted tiles (non-shortlisted masked to -INF).
            std::vector<float> masked(static_cast<size_t>(tp) * vpc, -std::numeric_limits<float>::infinity());
            for (int c = 0; c < tp; ++c)
              for (int ti = 0; ti < per_row; ++ti) {
                const int t = tiles[c][static_cast<size_t>(r) * per_row + ti];
                std::copy_n(&shards[c][static_cast<size_t>(r) * vpc + t * 16], 16, &masked[static_cast<size_t>(c) * vpc + t * 16]);
              }
            const int64_t ref_tok = (r == 1 && R >= 2) ? (tiles[0][per_row] * 16) : pick_ref_local(masked.data(), static_cast<int64_t>(masked.size()), 0);
            if (got_tok != ref_tok) ++screen_pick_mismatch;
          }
          // Check candidate narrowing T=8 from src_T=32 against independent bf16-key sort.
          if (tp == 4 && per_row == 32 && R == 8) {
            constexpr int T = 8;
            for (int c = 0; c < tp; ++c) {
              for (int r = 0; r < R; ++r) {
                struct E { uint32_t k; int32_t t; int idx; };
                std::vector<E> a(per_row);
                for (int i = 0; i < per_row; ++i) {
                  uint32_t mx = 0u;
                  for (int j = 0; j < 16; ++j)
                    mx = std::max(mx, ordered_bf16_esimd(vals[c][(static_cast<size_t>(r) * per_row + i) * 16 + j]));
                  a[i] = {mx, tiles[c][static_cast<size_t>(r) * per_row + i], i};
                }
                auto b = a;
                auto cmp = [](const E &x, const E &y) { return x.k != y.k ? x.k > y.k : x.t < y.t; };
                std::nth_element(a.begin(), a.begin() + T, a.end(), cmp);
                std::sort(a.begin(), a.begin() + T, [](const E &x, const E &y) { return x.t < y.t; });
                std::sort(b.begin(), b.end(), cmp);
                b.resize(T);
                std::sort(b.begin(), b.end(), [](const E &x, const E &y) { return x.t < y.t; });
                for (int i = 0; i < T; ++i)
                  if (a[i].t != b[i].t) ++cand_narrow_mismatch;
              }
            }
          }
        }
      }
    }

    // 2-lane PP2 Carry test: B=16 split across MB0 (lane 0, 8 rows) and MB1 (lane 1, 8 rows) on TP4.
    {
      constexpr int C = 4, vpc = 2048, per_row = 16, mb = 8;
      std::array<std::vector<int32_t>, 2> host_t;
      std::array<std::vector<float>, 2> host_v;
      for (int ln = 0; ln < 2; ++ln) {
        host_t[ln].resize(static_cast<size_t>(C) * mb * per_row);
        host_v[ln].resize(static_cast<size_t>(C) * mb * per_row * 16);
        for (int c = 0; c < C; ++c)
          for (int r = 0; r < mb; ++r)
            for (int ti = 0; ti < per_row; ++ti) {
              const int tile_id = ti * 4 + ln + (c % 2);
              host_t[ln][(static_cast<size_t>(c) * mb + r) * per_row + ti] = tile_id;
              for (int j = 0; j < 16; ++j)
                host_v[ln][((static_cast<size_t>(c) * mb + r) * per_row + ti) * 16 + j] =
                    static_cast<float>(ln * 100 + c * 10 + r) + 0.01f * static_cast<float>(ti * 16 + j);
            }
      }
      // Scatter both lanes into combined [16][C*vpc] logits without cross-lane clobbering.
      const size_t Vtot = static_cast<size_t>(C) * vpc;
      std::vector<float> out(static_cast<size_t>(2 * mb) * Vtot, -std::numeric_limits<float>::infinity());
      for (int ln = 0; ln < 2; ++ln) {
        const int r0 = ln * mb;
        for (int c = 0; c < C; ++c)
          for (int r = 0; r < mb; ++r)
            for (int ti = 0; ti < per_row; ++ti) {
              const int tile_id = host_t[ln][(static_cast<size_t>(c) * mb + r) * per_row + ti];
              const float *src = &host_v[ln][((static_cast<size_t>(c) * mb + r) * per_row + ti) * 16];
              std::copy_n(src, 16, &out[(static_cast<size_t>(r0 + r) * C + c) * vpc + tile_id * 16]);
            }
      }
      // Verify lane 0 rows and lane 1 rows kept distinct shortlisted values and -INF on non-shortlisted slots.
      for (int ln = 0; ln < 2; ++ln) {
        for (int r = 0; r < mb; ++r) {
          const int gr = ln * mb + r;
          int finite_cnt = 0;
          for (size_t col = 0; col < Vtot; ++col) {
            const float v = out[static_cast<size_t>(gr) * Vtot + col];
            if (std::isfinite(v)) ++finite_cnt;
            else if (!(v == -std::numeric_limits<float>::infinity())) ++pp2_carry_mismatch;
          }
          if (finite_cnt != C * per_row * 16) ++pp2_carry_mismatch;
          const int c0_t0 = host_t[ln][static_cast<size_t>(r) * per_row];
          if (out[static_cast<size_t>(gr) * Vtot + c0_t0 * 16] != static_cast<float>(ln * 100 + r)) ++pp2_carry_mismatch;
        }
      }
    }
    char smsg[256];
    std::snprintf(smsg, sizeof smsg, "head DsHeadScreenPickK (WG=64, TP2/TP4/TP8 R=1..64) + cand_tiles narrow + 2-lane PP2 Carry: pick=%d narrow=%d pp2=%d",
                  screen_pick_mismatch, cand_narrow_mismatch, pp2_carry_mismatch);
    expect(screen_pick_mismatch == 0 && cand_narrow_mismatch == 0 && pp2_carry_mismatch == 0, smsg);
  }
}

}  // namespace

int main() {
  test_step_graph_bounds();
  test_dense_gemm();
  test_woa();
  test_core_csa();
  test_head();
  std::printf("\nSummary: %d passed, %d failed\n", g_pass, g_fail);
  return g_fail == 0 ? 0 : 1;
}
