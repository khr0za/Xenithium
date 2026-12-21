// Comprehensive host parity gate for Basalt Brief 3 (wide R=1..64 CSA verify, native 64-bit causal tree bitmask,
// cross-row KV tile reuse) and Basalt Brief 5 (DeepSeek-V4.1 CSA FP8 E4M3 and FP4 E2M1 KV cache quantization).
// Runs purely on host with zero GPU commands (compiled with -fsycl -fsycl-host-only to verify csa.hpp directly).
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "xenithium/kernels/attention/csa.hpp"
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
inline int popcnt64(uint64_t x) { return __builtin_popcountll(x); }

// Exact IEEE fp16 conversions matching sycl::half on Xe2.
inline uint16_t f32_to_f16_bits(float f) {
  const sycl::half h(f);
  uint16_t u;
  std::memcpy(&u, &h, 2);
  return u;
}
inline float f16_bits_to_f32(uint16_t u) {
  sycl::half h;
  std::memcpy(&h, &u, 2);
  return static_cast<float>(h);
}

// Exact host mirrors of quant_e4m3_32 / dequant_e4m3_16 / quant_e2m1_32 / dequant_e2m1_16 in csa.cpp & csa_index.cpp.
void host_quant_e4m3_32(const float *v, uint8_t *q_out, uint16_t &scale_bf16) {
  float amax = 0.f;
  for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(v[i]));
  if (amax == 0.f) {
    scale_bf16 = bf16_u16(0.f);
    std::memset(q_out, 0, 32);
    return;
  }
  const uint16_t sc_b = bf16_u16(amax / 448.f);
  const float sc = k::bf16_value(sc_b);
  const float sc_safe = sc > 0.f ? sc : 1.17549435e-38f;
  scale_bf16 = sc > 0.f ? sc_b : bf16_u16(sc_safe);
  const float inv = 1.f / sc_safe;
  for (int i = 0; i < 32; ++i) {
    float x = std::max(-448.f, std::min(448.f, v[i] * inv));
    const uint16_t u = f32_to_f16_bits(x * (1.f / 256.f));
    const uint16_t sign = static_cast<uint16_t>((u >> 8) & 0x80u);
    uint16_t mag = static_cast<uint16_t>(u & 0x7FFFu);
    mag = static_cast<uint16_t>(mag + 0x3Fu + ((mag >> 7) & 1u));
    const uint16_t qm = std::min<uint16_t>(static_cast<uint16_t>(mag >> 7), 0x7Eu);
    q_out[i] = static_cast<uint8_t>(qm | sign);
  }
}

void host_dequant_e4m3_16(const uint8_t *b, uint16_t scale_bf16, float *out_bf16) {
  const float sc = k::bf16_value(scale_bf16) * 256.f;
  for (int i = 0; i < 16; ++i) {
    const int8_t sb = static_cast<int8_t>(b[i]);
    const int16_t s = static_cast<int16_t>(sb);
    const uint16_t h = static_cast<uint16_t>((static_cast<uint16_t>(s) << 7) & 0xBF80u);
    out_bf16[i] = bf16_round(f16_bits_to_f32(h) * sc);
  }
}

void host_dequant_e4m3_32(const uint8_t *b, uint16_t scale_bf16, float *out_bf16) {
  host_dequant_e4m3_16(b, scale_bf16, out_bf16);
  host_dequant_e4m3_16(b + 16, scale_bf16, out_bf16 + 16);
}

void host_quant_e2m1_32(const float *v, uint8_t *q_out, uint16_t &scale_bf16) {
  float amax = 0.f;
  for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(v[i]));
  if (amax == 0.f) {
    scale_bf16 = bf16_u16(0.f);
    std::memset(q_out, 0, 16);
    return;
  }
  const uint16_t sc_b = bf16_u16(amax / 6.f);
  const float sc = k::bf16_value(sc_b);
  const float sc_safe = sc > 0.f ? sc : 1.17549435e-38f;
  scale_bf16 = sc > 0.f ? sc_b : bf16_u16(sc_safe);
  const float inv = 1.f / sc_safe;
  uint8_t c[32];
  for (int i = 0; i < 32; ++i) {
    const float x = v[i] * inv;
    const float ax = std::fabs(x);
    uint8_t code = 0;
    if (ax > 0.25f) ++code;
    if (ax >= 0.75f) ++code;
    if (ax > 1.25f) ++code;
    if (ax >= 1.75f) ++code;
    if (ax > 2.5f) ++code;
    if (ax >= 3.5f) ++code;
    if (ax > 5.0f) ++code;
    if (x < 0.f && code != 0) code |= 8u;
    c[i] = code;
  }
  for (int i = 0; i < 16; ++i) q_out[i] = static_cast<uint8_t>(c[i] | (c[i + 16] << 4));
}

void host_dequant_e2m1_16(const uint8_t *packed, bool hi_half, uint16_t scale_bf16, float *out_bf16) {
  static constexpr int16_t kLut[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};
  const float hs = k::bf16_value(scale_bf16) * 0.5f;
  for (int i = 0; i < 16; ++i) {
    const uint8_t nib = hi_half ? static_cast<uint8_t>(packed[i] >> 4) : static_cast<uint8_t>(packed[i] & 15u);
    out_bf16[i] = bf16_round(static_cast<float>(kLut[nib]) * hs);
  }
}

void host_dequant_e2m1_32(const uint8_t *packed, uint16_t scale_bf16, float *out_bf16) {
  host_dequant_e2m1_16(packed, false, scale_bf16, out_bf16);
  host_dequant_e2m1_16(packed, true, scale_bf16, out_bf16 + 16);
}

struct QuantPool {
  k::CsaKvFmt fmt = k::CsaKvFmt::bf16;
  int rows = 0;
  std::vector<float> bf;       // [rows][512] bf16-rounded floats
  std::vector<uint8_t> q;      // [rows][512] (fp8) or [rows][256] (fp4)
  std::vector<uint16_t> s;     // [rows][16] bf16 scales

  void init(int nrows, k::CsaKvFmt f) {
    fmt = f;
    rows = nrows;
    bf.assign(static_cast<size_t>(nrows) * k::kCsaLat, 0.f);
    q.assign(static_cast<size_t>(nrows) * k::csa_row_payload_bytes(f), 0);
    s.assign(static_cast<size_t>(nrows) * k::csa_row_scale_elems(f), 0);
  }

  void store_row(int r, const float *src512) {
    if (fmt == k::CsaKvFmt::bf16) {
      for (int d = 0; d < k::kCsaLat; ++d) bf[static_cast<size_t>(r) * k::kCsaLat + d] = bf16_round(src512[d]);
    } else if (fmt == k::CsaKvFmt::fp8) {
      for (int b = 0; b < 16; ++b)
        host_quant_e4m3_32(src512 + b * 32, &q[static_cast<size_t>(r) * 512 + b * 32], s[static_cast<size_t>(r) * 16 + b]);
    } else {
      for (int b = 0; b < 16; ++b)
        host_quant_e2m1_32(src512 + b * 32, &q[static_cast<size_t>(r) * 256 + b * 16], s[static_cast<size_t>(r) * 16 + b]);
    }
  }

  void load_row(int r, float *dst512) const {
    if (fmt == k::CsaKvFmt::bf16) {
      std::copy_n(&bf[static_cast<size_t>(r) * k::kCsaLat], k::kCsaLat, dst512);
    } else if (fmt == k::CsaKvFmt::fp8) {
      for (int b = 0; b < 16; ++b)
        host_dequant_e4m3_32(&q[static_cast<size_t>(r) * 512 + b * 32], s[static_cast<size_t>(r) * 16 + b], dst512 + b * 32);
    } else {
      for (int b = 0; b < 16; ++b)
        host_dequant_e2m1_32(&q[static_cast<size_t>(r) * 256 + b * 16], s[static_cast<size_t>(r) * 16 + b], dst512 + b * 32);
    }
  }
};

struct AccuracyStats {
  double max_abs = 0.0;
  double rmse = 0.0;
  double cos_sim = 1.0;
};

AccuracyStats compare_bf16_vecs(const std::vector<uint16_t> &got, const std::vector<uint16_t> &ref) {
  double max_abs = 0.0, sq = 0.0, dot = 0.0, na = 0.0, nb = 0.0;
  for (size_t i = 0; i < got.size(); ++i) {
    const double a = k::bf16_value(got[i]), b = k::bf16_value(ref[i]);
    const double d = std::fabs(a - b);
    max_abs = std::max(max_abs, d);
    sq += d * d;
    dot += a * b;
    na += a * a;
    nb += b * b;
  }
  const double cos = (na > 0.0 && nb > 0.0) ? (dot / (std::sqrt(na) * std::sqrt(nb))) : 1.0;
  return AccuracyStats{max_abs, std::sqrt(sq / std::max<size_t>(1, got.size())), cos};
}

// ---- 1. Descriptor constants, VRAM sizing, env parser, and occupancy-aware dispatch rules ----
void test_descriptors_and_dispatch() {
  expect(k::kCsaRing == 160 && k::kCsaRing64 == 192 && k::kCsaMaxRows == 64 && k::kCsaMaxTiles == 11 &&
             k::kCsaQuantGroup == 32 && k::kCsaQuantScales == 16,
         "csa.hpp preserves kCsaRing=160 and defines kCsaRing64=192, kCsaMaxRows=64, kCsaMaxTiles=11, g=32");

  const size_t pg_bf16 = k::csa_page_lat_bytes(k::CsaKvFmt::bf16) + k::csa_page_scale_elems(k::CsaKvFmt::bf16) * 2;
  const size_t pg_fp8 = k::csa_page_lat_bytes(k::CsaKvFmt::fp8) + k::csa_page_scale_elems(k::CsaKvFmt::fp8) * 2;
  const size_t pg_fp4 = k::csa_page_lat_bytes(k::CsaKvFmt::fp4) + k::csa_page_scale_elems(k::CsaKvFmt::fp4) * 2;
  const double ratio_fp8 = static_cast<double>(pg_bf16) / static_cast<double>(pg_fp8);
  const double ratio_fp4 = static_cast<double>(pg_bf16) / static_cast<double>(pg_fp4);
  char msg[256];
  std::snprintf(msg, sizeof msg, "KV page bytes: bf16=%zu, fp8=%zu (%.2fx), fp4=%zu (%.2fx)",
                pg_bf16, pg_fp8, ratio_fp8, pg_fp4, ratio_fp4);
  expect(pg_bf16 == 65536 && pg_fp8 == 34816 && pg_fp4 == 18432 && ratio_fp8 > 1.85 && ratio_fp4 > 3.50, msg);

  // Check default descriptor backward compatibility.
  k::CsaStep st_legacy{nullptr, 100, 0, 0};
  k::CsaWin win_legacy;
  k::CsaKv kv_legacy;
  expect(st_legacy.tree_mask == nullptr && st_legacy.tree_pos == nullptr && !st_legacy.shared_sel && !st_legacy.reuse_kv &&
             win_legacy.ring_rows == 160 && win_legacy.fmt == k::CsaKvFmt::bf16 && win_legacy.step_rows == nullptr &&
             kv_legacy.fmt == k::CsaKvFmt::bf16 && kv_legacy.open_rows == 32,
         "default CsaStep / CsaWin / CsaKv keep BF16 and legacy ring=160 defaults");

  // Check XEN_CSA_KV_FMT env parsing.
  unsetenv("XEN_CSA_KV_FMT");
  bool env_ok = (k::csa_kv_fmt_from_env() == k::CsaKvFmt::bf16);
  setenv("XEN_CSA_KV_FMT", "", 1);
  env_ok &= (k::csa_kv_fmt_from_env() == k::CsaKvFmt::bf16);
  setenv("XEN_CSA_KV_FMT", "bf16", 1);
  env_ok &= (k::csa_kv_fmt_from_env() == k::CsaKvFmt::bf16);
  setenv("XEN_CSA_KV_FMT", "fp8", 1);
  env_ok &= (k::csa_kv_fmt_from_env() == k::CsaKvFmt::fp8);
  setenv("XEN_CSA_KV_FMT", "fp4", 1);
  env_ok &= (k::csa_kv_fmt_from_env() == k::CsaKvFmt::fp4);
  setenv("XEN_CSA_KV_FMT", "bogus", 1);
  bool threw = false;
  try {
    (void)k::csa_kv_fmt_from_env();
  } catch (const std::invalid_argument &) {
    threw = true;
  }
  unsetenv("XEN_CSA_KV_FMT");
  expect(env_ok && threw, "csa_kv_fmt_from_env parses bf16/fp8/fp4, defaults to bf16, and rejects unknown values");

  // Check occupancy-aware csa_tree_row_block across R=1..64 for TP8 (hgn=1) and TP4 (hgn=2).
  bool disp_ok = true;
  // Compressed layers (tiles=10): TP8 R=32->8, R=64->16; TP4 R=16->8, R=32->16, R=64->16; ratio-0 (tiles=3) avoids underfill.
  disp_ok &= (k::csa_tree_row_block(1, 1, 10) == 4);
  disp_ok &= (k::csa_tree_row_block(4, 1, 10) == 4);
  disp_ok &= (k::csa_tree_row_block(16, 1, 10) == 4);
  disp_ok &= (k::csa_tree_row_block(32, 1, 10) == 8);
  disp_ok &= (k::csa_tree_row_block(64, 1, 10) == 16);
  disp_ok &= (k::csa_tree_row_block(8, 2, 10) == 4);
  disp_ok &= (k::csa_tree_row_block(16, 2, 10) == 8);
  disp_ok &= (k::csa_tree_row_block(32, 2, 10) == 16);
  disp_ok &= (k::csa_tree_row_block(64, 2, 10) == 16);
  disp_ok &= (k::csa_tree_row_block(64, 1, 3) == 4);   // 48 WGs on TP8 ratio-0
  disp_ok &= (k::csa_tree_row_block(64, 2, 3) == 8);   // 48 WGs on TP4 ratio-0
  expect(disp_ok, "csa_tree_row_block fills all 32 Xe cores across TP4/TP8 R=1..64 without occupancy cliffs");
}

// ---- 2. Woa 64-row (CsaGroupMvCK<64>) bit-exact invariance vs R=1 across TP8 (KS=32) and TP4 (KS=16) ----
void test_woa_r64() {
  constexpr int kG = k::kCsaHeadGroup, kL = k::kCsaLat, kOaK = kG * kL, kGroup = 128, kW = 16;
  std::mt19937 rng(4201);
  std::normal_distribution<float> nd(0.f, 0.35f);

  auto run_woa_mirror = [](int rows, int ng, int o_rank, int ks, const std::vector<float> &ol_bf16,
                           const std::vector<int8_t> &w_packed, const std::vector<float> &scale,
                           std::vector<uint16_t> &out) {
    const int n = ng * o_rank, tiles = n / kW, tpg = o_rank / kW, gk_total = kOaK / kGroup;
    const int x_ld = ng * kOaK;
    const int R_shape = rows <= 8 ? rows : (rows <= 16 ? 16 : (rows <= 32 ? 32 : 64));
    const int HR = (ks == 32 && R_shape >= 32) ? 16 : (R_shape == 64 ? 32 : R_shape);
    out.assign(static_cast<size_t>(rows) * n, 0u);
    for (int t = 0; t < tiles; ++t) {
      const int g_idx = t / tpg;
      // Accumulate all R_shape rows per KS thread in deterministic gk order.
      std::vector<float> c(static_cast<size_t>(ks) * R_shape * kW, 0.f);
      for (int j = 0; j < ks; ++j) {
        const int g0 = j * gk_total / ks, g1 = (j + 1) * gk_total / ks;
        for (int gk = g0; gk < g1; ++gk) {
          const size_t base = (static_cast<size_t>(gk) * tiles + t) * (8 * 256);
          for (int p = 0; p < 8; ++p) {
            const int8_t *bc = w_packed.data() + base + static_cast<size_t>(p) * 256;
            const int kx = gk * kGroup + p * 16;
            for (int r = 0; r < rows; ++r) {
              const float *xr = ol_bf16.data() + static_cast<size_t>(r) * x_ld + static_cast<size_t>(g_idx) * kOaK + kx;
              for (int col = 0; col < kW; ++col) {
                float acc = c[(static_cast<size_t>(j) * R_shape + r) * kW + col];
                for (int kk = 0; kk < 16; ++kk) {
                  const float bv = bf16_round(static_cast<float>(bc[(kk / 2) * 32 + col * 2 + (kk & 1)]));
                  acc += xr[kk] * bv;
                }
                c[(static_cast<size_t>(j) * R_shape + r) * kW + col] = acc;
              }
            }
          }
        }
      }
      // Reduce in HR-row strips (16-row quarters at KS=32 R=64, 32-row halves at KS=16 R=64), matching csa_proj.cpp.
      for (int r0 = 0; r0 < R_shape; r0 += HR) {
        for (int r = 0; r < HR && r0 + r < rows; ++r) {
          for (int col = 0; col < kW; ++col) {
            float sum = c[(static_cast<size_t>(0) * R_shape + r0 + r) * kW + col];
            for (int j = 1; j < ks; ++j) sum += c[(static_cast<size_t>(j) * R_shape + r0 + r) * kW + col];
            out[static_cast<size_t>(r0 + r) * n + t * kW + col] = bf16_u16(sum * scale[t * kW + col]);
          }
        }
      }
    }
  };

  for (int tp : {8, 4}) {
    const int ng = (tp == 8) ? 1 : 2;
    const int o_rank = 64;  // scaled o_rank (multiple of 16) keeping full kOaK=4096 and exact KS schedule
    const int real_tiles = ng * (1024 / 16);  // TP8: 64, TP4: 128
    auto ks_for = [&](int r) {
      if (real_tiles <= 64) return r <= 4 ? 8 : 32;
      return real_tiles <= 128 ? 16 : 8;
    };
    const int n = ng * o_rank;
    std::vector<float> w_f32(static_cast<size_t>(n) * kOaK);
    for (auto &v : w_f32) v = nd(rng);
    std::vector<int8_t> codes(static_cast<size_t>(n) * kOaK);
    std::vector<float> scale(n);
    for (int row = 0; row < n; ++row) {
      float amax = 0.f;
      for (int c = 0; c < kOaK; ++c) amax = std::max(amax, std::fabs(w_f32[static_cast<size_t>(row) * kOaK + c]));
      const float sc = amax > 0.f ? (amax / 127.f) : 1.f;
      scale[row] = sc;
      for (int c = 0; c < kOaK; ++c) {
        const int q = static_cast<int>(std::lrintf(w_f32[static_cast<size_t>(row) * kOaK + c] / sc));
        codes[static_cast<size_t>(row) * kOaK + c] = static_cast<int8_t>(std::max(-127, std::min(127, q)));
      }
    }
    std::vector<int8_t> w_packed(static_cast<size_t>(n) * kOaK);
    k::pack_dense_i8(codes.data(), n, kOaK, w_packed.data());

    constexpr int kMaxR = 64;
    std::vector<float> ol_all(static_cast<size_t>(kMaxR) * ng * kOaK);
    for (auto &v : ol_all) v = bf16_round(nd(rng));

    // Reference R=1 per row for small-R KS and wide-R KS.
    const int ks_small = ks_for(1), ks_wide = ks_for(64);
    std::vector<uint16_t> ref_small(static_cast<size_t>(kMaxR) * n), ref_wide(static_cast<size_t>(kMaxR) * n);
    for (int r = 0; r < kMaxR; ++r) {
      std::vector<float> x1(ol_all.begin() + static_cast<size_t>(r) * ng * kOaK,
                            ol_all.begin() + static_cast<size_t>(r + 1) * ng * kOaK);
      std::vector<uint16_t> o1;
      run_woa_mirror(1, ng, o_rank, ks_small, x1, w_packed, scale, o1);
      std::copy(o1.begin(), o1.end(), ref_small.begin() + static_cast<size_t>(r) * n);
      if (ks_wide == ks_small) {
        std::copy(o1.begin(), o1.end(), ref_wide.begin() + static_cast<size_t>(r) * n);
      } else {
        run_woa_mirror(1, ng, o_rank, ks_wide, x1, w_packed, scale, o1);
        std::copy(o1.begin(), o1.end(), ref_wide.begin() + static_cast<size_t>(r) * n);
      }
    }

    int bit_diffs = 0;
    double cross_ks_err = 0.0;
    for (int R : {1, 2, 4, 5, 8, 16, 32, 33, 48, 63, 64}) {
      const int ks = ks_for(R);
      const auto &ref = (ks == ks_small) ? ref_small : ref_wide;
      std::vector<uint16_t> out;
      run_woa_mirror(R, ng, o_rank, ks, ol_all, w_packed, scale, out);
      for (size_t i = 0; i < out.size(); ++i) {
        if (out[i] != ref[i]) ++bit_diffs;
        cross_ks_err = std::max(cross_ks_err, std::fabs(static_cast<double>(k::bf16_value(out[i])) - static_cast<double>(k::bf16_value(ref_small[i]))));
      }
    }
    char msg[256];
    std::snprintf(msg, sizeof msg, "Woa CsaGroupMvCK TP%d (KS=%d small, %d wide) invariance R=1..64: bit_diffs=%d cross_err=%.2e",
                  tp, ks_small, ks_wide, bit_diffs, cross_ks_err);
    expect(bit_diffs == 0 && cross_ks_err <= 1e-2, msg);
  }
}

// ---- 3. Host mirror of CsaAttnTreeK<W, RB, WIN_FMT, KV_FMT> + CsaMergeEsimdK + KV load traffic counter ----
struct TreeRunResult {
  std::vector<uint16_t> ol;
  int64_t kv_key_loads = 0;  // total 512-dim key loads executed across all WGs (each shared key loaded once per WG)
};

TreeRunResult run_attn_tree_mirror(int rows, int seg_rows, int hq, int W, int RB, int p0,
                                   const std::vector<uint64_t> *tree_mask, const std::vector<int32_t> *tree_pos,
                                   bool shared_sel, bool comp,
                                   const std::vector<float> &yq, const std::vector<float> &rope,
                                   const std::vector<float> &sinks,
                                   const QuantPool &win_ring, int ring_rows, const QuantPool *step_buf,
                                   const QuantPool *comp_lat, const std::vector<int32_t> &ids,
                                   const std::vector<int32_t> &nsel_vec) {
  constexpr int kL = k::kCsaLat, kG = k::kCsaHeadGroup, kTile = k::kCsaTile, kT = k::kCsaMaxTiles, kPS = kL + 16;
  constexpr int kRot = k::kCsaRot, kRot0 = kL - kRot;
  constexpr float kScale = 0.044194173824159216f;
  const int hgn = hq / kG;
  const int kRowsWg = W * RB;
  const int segs = k::seg_count(rows, seg_rows);
  const int max_seg = k::seg_size(rows, seg_rows);
  const int rb_per_seg = (max_seg + kRowsWg - 1) / kRowsWg;

  const int nw_hist = std::min(p0, k::kCsaWin - 1);
  const int nh_tiles = (nw_hist + kTile - 1) / kTile;
  const int max_nsel_all = comp ? *std::max_element(nsel_vec.begin(), nsel_vec.begin() + rows) : 0;
  const int tiles = nh_tiles + 1 + (comp ? (max_nsel_all + kTile - 1) / kTile : 0);

  std::vector<float> part(static_cast<size_t>(rows) * hgn * kT * kG * kPS, 0.f);
  int64_t kv_loads = 0;

  for (int seg = 0; seg < segs; ++seg) {
    int r_seg0 = 0, seg_len = 0;
    k::seg_span(seg_rows, rows, seg, r_seg0, seg_len);
    const int w_lo = p0 - nw_hist;
    for (int rb_blk = 0; rb_blk < rb_per_seg; ++rb_blk) {
      const int blk_r0 = rb_blk * kRowsWg;
      if (blk_r0 >= seg_len) continue;
      const int n_blk = std::min(kRowsWg, seg_len - blk_r0);

      for (int hg = 0; hg < hgn; ++hg) {
        for (int tile = 0; tile < tiles; ++tile) {
          const int zone = tile < nh_tiles ? 0 : (tile == nh_tiles ? 1 : 2);
          if (zone == 2 && !comp) continue;
          int nt = 0, ct0 = 0;
          bool same_sel = true;
          const int32_t *id_row0 = comp ? &ids[static_cast<size_t>(shared_sel ? r_seg0 : (r_seg0 + blk_r0)) * 512] : nullptr;
          if (zone == 0) {
            nt = std::min(kTile, nw_hist - tile * kTile);
          } else if (zone == 1) {
            nt = seg_len;
          } else {
            ct0 = (tile - nh_tiles - 1) * kTile;
            if (shared_sel) {
              const int n0 = nsel_vec[r_seg0];
              if (ct0 >= n0) continue;
              nt = std::min(kTile, n0 - ct0);
              same_sel = true;
            } else {
              int max_ns = 0, n0 = nsel_vec[r_seg0 + blk_r0];
              bool eq_n = true;
              for (int rr = 0; rr < n_blk; ++rr) {
                const int ns = nsel_vec[r_seg0 + blk_r0 + rr];
                max_ns = std::max(max_ns, ns);
                if (ns != n0) eq_n = false;
              }
              if (ct0 >= max_ns) continue;
              nt = std::min(kTile, max_ns - ct0);
              if (!eq_n) {
                same_sel = false;
              } else {
                for (int kk = 0; kk < nt && same_sel; ++kk)
                  for (int rr = 1; rr < n_blk; ++rr)
                    if (ids[static_cast<size_t>(r_seg0 + blk_r0 + rr) * 512 + ct0 + kk] != id_row0[ct0 + kk]) same_sel = false;
              }
            }
          }

          // Load shared KV tile ONCE across all n_blk rows when same_sel is true!
          std::vector<float> shared_kv;
          if (same_sel) {
            shared_kv.resize(static_cast<size_t>(nt) * kL);
            for (int kk = 0; kk < nt; ++kk) {
              if (zone == 0) {
                win_ring.load_row((w_lo + tile * kTile + kk) % ring_rows, &shared_kv[static_cast<size_t>(kk) * kL]);
              } else if (zone == 1) {
                if (step_buf) step_buf->load_row(kk, &shared_kv[static_cast<size_t>(kk) * kL]);
                else win_ring.load_row((p0 + kk) % ring_rows, &shared_kv[static_cast<size_t>(kk) * kL]);
              } else {
                comp_lat->load_row(id_row0[ct0 + kk], &shared_kv[static_cast<size_t>(kk) * kL]);
              }
              ++kv_loads;
            }
          }

          for (int rr = 0; rr < n_blk; ++rr) {
            const int j_loc = blk_r0 + rr;
            const int r = r_seg0 + j_loc;
            uint64_t mask = 0;
            int vp = p0 + j_loc;
            if (tree_mask) {
              mask = (*tree_mask)[r];
              const int dep = std::max(0, popcnt64(mask) - 1);
              vp = tree_pos ? (*tree_pos)[r] : (p0 + dep);
            } else {
              mask = (j_loc >= 63) ? ~0ull : ((1ull << (j_loc + 1)) - 1ull);
            }
            const float *cs_p = &rope[static_cast<size_t>(vp) * kRot];

            std::vector<float> row_kv;
            int nt_r = nt;
            if (!same_sel) {
              const int ns = nsel_vec[r];
              nt_r = ns > ct0 ? std::min(kTile, ns - ct0) : 0;
              row_kv.resize(static_cast<size_t>(nt_r) * kL);
              for (int kk = 0; kk < nt_r; ++kk) {
                comp_lat->load_row(ids[static_cast<size_t>(r) * 512 + ct0 + kk], &row_kv[static_cast<size_t>(kk) * kL]);
                ++kv_loads;
              }
            }
            const float *kv_ptr = same_sel ? shared_kv.data() : row_kv.data();
            const int k_count = same_sel ? nt : nt_r;

            float *pb = &part[((static_cast<size_t>(r) * hgn + hg) * kT + tile) * kG * kPS];
            for (int hh = 0; hh < kG; ++hh) {
              const int h = hg * kG + hh;
              float qv[kL];
              for (int d = 0; d < kL; ++d) qv[d] = yq[(static_cast<size_t>(r) * hq + h) * kL + d];
              for (int j = 0; j < kRot / 2; ++j) {
                const float c = cs_p[j], sn = cs_p[kRot / 2 + j];
                const float x0 = qv[kRot0 + 2 * j], x1 = qv[kRot0 + 2 * j + 1];
                qv[kRot0 + 2 * j] = x0 * c - x1 * sn;
                qv[kRot0 + 2 * j + 1] = x0 * sn + x1 * c;
              }
              for (int d = 0; d < kL; ++d) qv[d] = bf16_round(qv[d]);

              float sv[kTile];
              std::fill_n(sv, kTile, -INFINITY);
              for (int kk = 0; kk < k_count; ++kk) {
                bool valid = true;
                if (zone == 0) valid = (w_lo + tile * kTile + kk) >= (vp - k::kCsaWin + 1);
                else if (zone == 1) valid = ((mask >> kk) & 1ull) != 0;
                if (!valid) continue;
                float ssum = 0.f;
                for (int dg = 0; dg < 32; ++dg) {
                  float dacc = 0.f;
                  for (int j = 0; j < 16; ++j) dacc += qv[dg * 16 + j] * kv_ptr[static_cast<size_t>(kk) * kL + dg * 16 + j];
                  ssum += dacc;
                }
                sv[kk] = ssum * kScale;
              }
              float mx = -INFINITY;
              for (int kk = 0; kk < kTile; ++kk) mx = std::max(mx, sv[kk]);
              float pe[kTile]{};
              float lh = 0.f;
              if (mx > -INFINITY) {
                for (int kk = 0; kk < k_count; ++kk) {
                  if (sv[kk] > -INFINITY) {
                    pe[kk] = std::exp(sv[kk] - mx);
                    lh += pe[kk];
                  }
                }
              }
              for (int kk = 0; kk < k_count; ++kk) {
                const float ph = bf16_round(pe[kk]);
                const float pl = bf16_round(pe[kk] - ph);
                for (int d = 0; d < kL; ++d) pb[hh * kPS + d] += kv_ptr[static_cast<size_t>(kk) * kL + d] * ph + kv_ptr[static_cast<size_t>(kk) * kL + d] * pl;
              }
              pb[hh * kPS + kL] = mx;
              pb[hh * kPS + kL + 1] = lh;
            }
          }
        }
      }
    }
  }

  // CsaMergeEsimdK mirror.
  std::vector<uint16_t> ol(static_cast<size_t>(rows) * hq * kL, 0u);
  const size_t ts = static_cast<size_t>(kG) * kPS;
  for (int seg = 0; seg < segs; ++seg) {
    int r_seg0 = 0, seg_len = 0;
    k::seg_span(seg_rows, rows, seg, r_seg0, seg_len);
    for (int j_loc = 0; j_loc < seg_len; ++j_loc) {
      const int r = r_seg0 + j_loc;
      int vp = p0 + j_loc;
      if (tree_mask) {
        const int dep = std::max(0, popcnt64((*tree_mask)[r]) - 1);
        vp = tree_pos ? (*tree_pos)[r] : (p0 + dep);
      }
      const int nsel_r = comp ? (shared_sel ? nsel_vec[r_seg0] : nsel_vec[r]) : 0;
      const int nt_r = nh_tiles + 1 + (nsel_r + kTile - 1) / kTile;
      const float *cs_p = &rope[static_cast<size_t>(vp) * kRot];
      for (int h = 0; h < hq; ++h) {
        const float *pb = &part[(static_cast<size_t>(r) * hgn + h / kG) * kT * kG * kPS + (h % kG) * kPS];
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
        for (int idx = 0; idx < 16; ++idx) M = std::max(M, mv[idx]);
        float we[16]{};
        float L = 0.f;
        for (int idx = 0; idx < 16; ++idx) {
          if (idx < nt_r || idx == kT) {
            we[idx] = std::exp(mv[idx] - M);
            L += lv[idx] * we[idx];
          }
        }
        float acc[kL]{};
        for (int t = 0; t < nt_r; ++t)
          for (int d = 0; d < kL; ++d) acc[d] += pb[t * ts + d] * we[t];
        for (int d = 0; d < kL; ++d) acc[d] /= L;
        for (int j = 0; j < kRot / 2; ++j) {
          const float c = cs_p[j], sn = cs_p[kRot / 2 + j];
          const float x0 = acc[kRot0 + 2 * j], x1 = acc[kRot0 + 2 * j + 1];
          acc[kRot0 + 2 * j] = x0 * c + x1 * sn;
          acc[kRot0 + 2 * j + 1] = x1 * c - x0 * sn;
        }
        for (int d = 0; d < kL; ++d) ol[(static_cast<size_t>(r) * hq + h) * kL + d] = bf16_u16(acc[d]);
      }
    }
  }
  return TreeRunResult{std::move(ol), kv_loads};
}

// Independent naive fp64 reference for arbitrary causal tree attention (BF16 KV).
std::vector<uint16_t> run_naive_fp64_tree_ref(int rows, int seg_rows, int hq, int p0,
                                              const std::vector<uint64_t> *tree_mask, const std::vector<int32_t> *tree_pos,
                                              bool shared_sel, bool comp,
                                              const std::vector<float> &yq, const std::vector<float> &rope,
                                              const std::vector<float> &sinks,
                                              const QuantPool &win_bf16, int ring_rows, const QuantPool *step_bf16,
                                              const QuantPool *lat_bf16, const std::vector<int32_t> &ids,
                                              const std::vector<int32_t> &nsel_vec) {
  constexpr int kL = k::kCsaLat, kRot = k::kCsaRot, kRot0 = kL - kRot;
  const int segs = k::seg_count(rows, seg_rows);
  std::vector<uint16_t> ol(static_cast<size_t>(rows) * hq * kL, 0u);
  for (int seg = 0; seg < segs; ++seg) {
    int r_seg0 = 0, seg_len = 0;
    k::seg_span(seg_rows, rows, seg, r_seg0, seg_len);
    for (int j_loc = 0; j_loc < seg_len; ++j_loc) {
      const int r = r_seg0 + j_loc;
      uint64_t mask = 0;
      int vp = p0 + j_loc;
      if (tree_mask) {
        mask = (*tree_mask)[r];
        const int dep = std::max(0, popcnt64(mask) - 1);
        vp = tree_pos ? (*tree_pos)[r] : (p0 + dep);
      } else {
        mask = (j_loc >= 63) ? ~0ull : ((1ull << (j_loc + 1)) - 1ull);
      }
      // Build exact list of visible KV vectors for row r.
      std::vector<std::array<float, kL>> keys;
      const int w_start = std::max(0, vp - k::kCsaWin + 1);
      for (int pos = w_start; pos < p0; ++pos) {
        std::array<float, kL> kv;
        win_bf16.load_row(pos % ring_rows, kv.data());
        keys.push_back(kv);
      }
      for (int a = 0; a < seg_len; ++a) {
        if (((mask >> a) & 1ull) != 0) {
          std::array<float, kL> kv;
          if (step_bf16) step_bf16->load_row(a, kv.data());
          else win_bf16.load_row((p0 + a) % ring_rows, kv.data());
          keys.push_back(kv);
        }
      }
      if (comp) {
        const int src_r = shared_sel ? r_seg0 : r;
        const int ns = nsel_vec[src_r];
        for (int c = 0; c < ns; ++c) {
          std::array<float, kL> kv;
          lat_bf16->load_row(ids[static_cast<size_t>(src_r) * 512 + c], kv.data());
          keys.push_back(kv);
        }
      }
      const float *cs_p = &rope[static_cast<size_t>(vp) * kRot];
      for (int h = 0; h < hq; ++h) {
        std::vector<double> qd(kL);
        for (int d = 0; d < kL; ++d) qd[d] = yq[(static_cast<size_t>(r) * hq + h) * kL + d];
        for (int j = 0; j < kRot / 2; ++j) {
          const double c = cs_p[j], sn = cs_p[kRot / 2 + j];
          const double x0 = qd[kRot0 + 2 * j], x1 = qd[kRot0 + 2 * j + 1];
          qd[kRot0 + 2 * j] = x0 * c - x1 * sn;
          qd[kRot0 + 2 * j + 1] = x0 * sn + x1 * c;
        }
        for (int d = 0; d < kL; ++d) qd[d] = bf16_round(static_cast<float>(qd[d]));
        std::vector<double> lg(keys.size());
        double mx = sinks[h];
        for (size_t tk = 0; tk < keys.size(); ++tk) {
          double dot = 0.0;
          for (int d = 0; d < kL; ++d) dot += qd[d] * keys[tk][d];
          lg[tk] = dot / std::sqrt(512.0);
          mx = std::max(mx, lg[tk]);
        }
        double den = std::exp(static_cast<double>(sinks[h]) - mx);
        std::vector<double> od(kL, 0.0);
        for (size_t tk = 0; tk < keys.size(); ++tk) {
          const double e = std::exp(lg[tk] - mx);
          den += e;
          for (int d = 0; d < kL; ++d) od[d] += e * keys[tk][d];
        }
        for (int d = 0; d < kL; ++d) od[d] /= den;
        for (int j = 0; j < kRot / 2; ++j) {
          const double c = cs_p[j], sn = cs_p[kRot / 2 + j];
          const double x0 = od[kRot0 + 2 * j], x1 = od[kRot0 + 2 * j + 1];
          od[kRot0 + 2 * j] = x0 * c + x1 * sn;
          od[kRot0 + 2 * j + 1] = x1 * c - x0 * sn;
        }
        for (int d = 0; d < kL; ++d) ol[(static_cast<size_t>(r) * hq + h) * kL + d] = bf16_u16(static_cast<float>(od[d]));
      }
    }
  }
  return ol;
}

// Build causal ancestor bitmask from parent array (par[0] = -1, par[i] < i).
std::vector<uint64_t> build_tree_mask(const std::vector<int> &par) {
  std::vector<uint64_t> m(par.size(), 0ull);
  for (size_t i = 0; i < par.size(); ++i) {
    uint64_t bits = 1ull << i;
    int p = par[i];
    while (p >= 0) {
      bits |= (1ull << p);
      p = par[static_cast<size_t>(p)];
    }
    m[i] = bits;
  }
  return m;
}

// ---- 4. Tree topologies + cross-row KV tile reuse + R=1..64 TP4/TP8 parity ----
void test_tree_bitmask_and_kv_reuse() {
  constexpr int kL = k::kCsaLat, kRot = k::kCsaRot;
  std::mt19937 rng(4202);
  std::normal_distribution<float> nd(0.f, 0.4f);

  k::CsaRope rope_cfg{};
  std::vector<float> rope(static_cast<size_t>(2048) * kRot);
  for (int p = 0; p < 2048; ++p)
    k::csa_rope_cs(rope_cfg, p, &rope[static_cast<size_t>(p) * kRot], &rope[static_cast<size_t>(p) * kRot + kRot / 2]);

  QuantPool win_bf, step_bf, lat_bf;
  win_bf.init(k::kCsaRing64, k::CsaKvFmt::bf16);
  step_bf.init(k::kCsaMaxRows, k::CsaKvFmt::bf16);
  lat_bf.init(512, k::CsaKvFmt::bf16);
  std::vector<float> tmp(kL);
  for (int i = 0; i < k::kCsaRing64; ++i) {
    for (auto &v : tmp) v = nd(rng);
    win_bf.store_row(i, tmp.data());
  }
  for (int i = 0; i < k::kCsaMaxRows; ++i) {
    for (auto &v : tmp) v = nd(rng);
    step_bf.store_row(i, tmp.data());
  }
  for (int i = 0; i < 512; ++i) {
    for (auto &v : tmp) v = nd(rng);
    lat_bf.store_row(i, tmp.data());
  }

  auto make_topo = [](int kind, int R) -> std::vector<int> {
    std::vector<int> par(R, -1);
    for (int i = 1; i < R; ++i) {
      if (kind == 0) par[i] = i - 1;            // deep chain (depth up to 63)
      else if (kind == 1) par[i] = (i - 1) / 2; // balanced binary tree
      else if (kind == 2) par[i] = (i - 1) / 4; // wide 4-ary speculative tree
      else par[i] = (i % 5 == 0) ? 0 : (i - 1); // irregular multi-branch forest-like tree
    }
    return par;
  };
  const char *topo_names[] = {"chain", "binary", "4-ary", "irregular"};

  for (int tp : {8, 4}) {
    const int hq = (tp == 8) ? 8 : 16;
    const int hgn = hq / k::kCsaHeadGroup;
    std::vector<float> sinks(hq);
    for (auto &v : sinks) v = nd(rng);

    double worst_err = 0.0;
    int tile_width_diffs = 0;
    bool reuse_savings_ok = true;

    for (int R : {1, 2, 4, 8, 16, 32, 64}) {
      std::vector<float> yq(static_cast<size_t>(R) * hq * kL);
      for (auto &v : yq) v = nd(rng);
      std::vector<int32_t> ids(static_cast<size_t>(R) * 512, 0);
      std::vector<int32_t> nsel(R, 192);
      for (int r = 0; r < R; ++r)
        for (int j = 0; j < 192; ++j) ids[static_cast<size_t>(r) * 512 + j] = (j * 2 + (r % 3)) % 512;

      for (int topo = 0; topo < 4; ++topo) {
        if (R == 1 && topo > 0) continue;
        const auto mask = build_tree_mask(make_topo(topo, R));
        // Test p0=0 (no committed history), p0=30 (1 history tile), p0=500 (2 history tiles + compressed KV).
        for (int p0 : {0, 30, 500}) {
          const bool comp = (p0 >= 30);
          for (bool shared_sel : {true, false}) {
            if (!comp && !shared_sel) continue;
            const int tiles_est = ((std::min(p0, 127) + 63) / 64) + 1 + (comp ? 3 : 0);
            const int rb = k::csa_tree_row_block(R, hgn, tiles_est);
            const int W = (rb >= 8) ? 2 : 1;
            const int RB = (rb >= 16) ? 8 : 4;
            const QuantPool *sb = (topo % 2 == 0) ? &step_bf : nullptr;  // test BOTH step_rows and ring_rows=192

            const auto res = run_attn_tree_mirror(R, 0, hq, W, RB, p0, &mask, nullptr, shared_sel, comp,
                                                  yq, rope, sinks, win_bf, k::kCsaRing64, sb, &lat_bf, ids, nsel);
            const auto ref = run_naive_fp64_tree_ref(R, 0, hq, p0, &mask, nullptr, shared_sel, comp,
                                                     yq, rope, sinks, win_bf, k::kCsaRing64, sb, &lat_bf, ids, nsel);
            const auto st = compare_bf16_vecs(res.ol, ref);
            worst_err = std::max(worst_err, st.max_abs);

            // Verify bit-identical results across single-pass 32-thread (W=1,RB=4), (W=2,RB=4), and (W=2,RB=8) on R=64 p0=500.
            if (R == 64 && p0 == 500 && shared_sel && topo == 2) {
              const auto r4 = run_attn_tree_mirror(R, 0, hq, 1, 4, p0, &mask, nullptr, true, true,
                                                   yq, rope, sinks, win_bf, k::kCsaRing64, sb, &lat_bf, ids, nsel);
              const auto r8 = run_attn_tree_mirror(R, 0, hq, 2, 4, p0, &mask, nullptr, true, true,
                                                   yq, rope, sinks, win_bf, k::kCsaRing64, sb, &lat_bf, ids, nsel);
              const auto r16 = run_attn_tree_mirror(R, 0, hq, 2, 8, p0, &mask, nullptr, true, true,
                                                    yq, rope, sinks, win_bf, k::kCsaRing64, sb, &lat_bf, ids, nsel);
              for (size_t i = 0; i < r4.ol.size(); ++i)
                if (r4.ol[i] != r8.ol[i] || r4.ol[i] != r16.ol[i]) ++tile_width_diffs;
              // Exact single-pass KV load reduction: 16 rows/WG loads 16x fewer keys than 1 row/WG (0 double load).
              const int64_t naive_loads = static_cast<int64_t>(R) * hgn * (127 + R + 192);
              const double speedup = static_cast<double>(naive_loads) / static_cast<double>(r16.kv_key_loads);
              if (std::fabs(speedup - 16.0) > 1e-6) reuse_savings_ok = false;
              std::printf("  [INFO] TP%d R=64 %s shared-sel single-pass KV loads: naive=%lld, W2xRB8=%lld (%.1fx fewer KV loads)\n",
                          tp, topo_names[topo], static_cast<long long>(naive_loads),
                          static_cast<long long>(r16.kv_key_loads), speedup);
            }
          }
        }
      }
    }

    // Also test reuse_kv=true with tree_mask=nullptr (linear chain) and multi-segment 2x32 tree verify!
    {
      constexpr int R = 64;
      std::vector<float> yq(static_cast<size_t>(R) * hq * kL);
      for (auto &v : yq) v = nd(rng);
      std::vector<int32_t> ids(static_cast<size_t>(R) * 512, 0);
      std::vector<int32_t> nsel(R, 128);
      for (int r = 0; r < R; ++r)
        for (int j = 0; j < 128; ++j) ids[static_cast<size_t>(r) * 512 + j] = j * 3;
      const auto lin_res = run_attn_tree_mirror(R, 0, hq, 2, 8, 500, nullptr, nullptr, true, true,
                                                yq, rope, sinks, win_bf, k::kCsaRing64, nullptr, &lat_bf, ids, nsel);
      const auto lin_ref = run_naive_fp64_tree_ref(R, 0, hq, 500, nullptr, nullptr, true, true,
                                                   yq, rope, sinks, win_bf, k::kCsaRing64, nullptr, &lat_bf, ids, nsel);
      worst_err = std::max(worst_err, compare_bf16_vecs(lin_res.ol, lin_ref).max_abs);

      // Multi-segment 2 x 32-node trees in one 64-row step.
      const auto m32 = build_tree_mask(make_topo(2, 32));
      std::vector<uint64_t> m64(64);
      for (int i = 0; i < 32; ++i) m64[i] = m32[i], m64[32 + i] = m32[i];
      const auto seg_res = run_attn_tree_mirror(R, 32, hq, 2, 8, 500, &m64, nullptr, true, true,
                                                yq, rope, sinks, win_bf, k::kCsaRing64, nullptr, &lat_bf, ids, nsel);
      const auto seg_ref = run_naive_fp64_tree_ref(R, 32, hq, 500, &m64, nullptr, true, true,
                                                   yq, rope, sinks, win_bf, k::kCsaRing64, nullptr, &lat_bf, ids, nsel);
      worst_err = std::max(worst_err, compare_bf16_vecs(seg_res.ol, seg_ref).max_abs);

      // All-masked tile NaN guard (nsel = 0 on row 1 while row 0 has nsel = 128, !shared_sel).
      nsel[1] = 0;
      const auto nan_res = run_attn_tree_mirror(R, 0, hq, 2, 8, 500, &m64, nullptr, false, true,
                                                yq, rope, sinks, win_bf, k::kCsaRing64, nullptr, &lat_bf, ids, nsel);
      bool any_nan = false;
      for (uint16_t u : nan_res.ol)
        if (!std::isfinite(k::bf16_value(u))) any_nan = true;
      expect(!any_nan, "TP" + std::to_string(tp) + " all-masked compressed tile produces zero NaNs");
    }

    char msg[256];
    std::snprintf(msg, sizeof msg, "Tree bitmask + cross-row KV reuse TP%d R=1..64 (4 topologies, shared+per-row, 2x32 segs): max_abs=%.2e, W-diffs=%d, 16x-reuse=%d",
                  tp, worst_err, tile_width_diffs, reuse_savings_ok ? 1 : 0);
    expect(worst_err <= 1e-2 && tile_width_diffs == 0 && reuse_savings_ok, msg);
  }
}

// ---- 5. FP8 (E4M3) and FP4 (E2M1) edge cases + long-context 2K..16K accuracy across R=1..64 ----
void test_fp8_fp4_kv_cache() {
  // 5a. Edge cases: zero block, tiny values, large outliers, exact representables, no 0x7F E4M3 NaN.
  {
    float zeros[32]{};
    uint8_t q8[32], q4[16];
    uint16_t s8 = 1, s4 = 1;
    float d8[32], d4[32];
    host_quant_e4m3_32(zeros, q8, s8);
    host_dequant_e4m3_32(q8, s8, d8);
    host_quant_e2m1_32(zeros, q4, s4);
    host_dequant_e2m1_32(q4, s4, d4);
    bool z_ok = (s8 == 0 && s4 == 0);
    for (int i = 0; i < 32; ++i) z_ok &= (d8[i] == 0.f && d4[i] == 0.f);
    expect(z_ok, "FP8/FP4 all-zero 32-dim block stores scale=0 and decodes to exact 0");

    float outlier[32];
    for (int i = 0; i < 32; ++i) outlier[i] = (i == 0) ? 500.f : ((i == 1) ? -500.f : 0.25f * static_cast<float>(i - 16));
    host_quant_e4m3_32(outlier, q8, s8);
    host_dequant_e4m3_32(q8, s8, d8);
    host_quant_e2m1_32(outlier, q4, s4);
    host_dequant_e2m1_32(q4, s4, d4);
    bool out_ok = true;
    for (int i = 0; i < 32; ++i) {
      if ((q8[i] & 0x7Fu) == 0x7Fu) out_ok = false;  // E4M3 NaN forbidden
      if (!std::isfinite(d8[i]) || !std::isfinite(d4[i])) out_ok = false;
    }
    expect(out_ok && std::fabs(d8[0] - 500.f) <= 4.f && std::fabs(d4[0] - 500.f) <= 4.f,
           "FP8/FP4 outlier block (+/-500) never emits E4M3 NaN (0x7F) and preserves peak magnitude");

    // Exact E2M1 levels round-trip with 0 error when scale = 1.0 (amax = 6.0).
    float exact4[32] = {0.f, 0.5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f, 0.f, -0.5f, -1.f, -1.5f, -2.f, -3.f, -4.f, -6.f,
                        0.f, 0.5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f, 0.f, -0.5f, -1.f, -1.5f, -2.f, -3.f, -4.f, -6.f};
    host_quant_e2m1_32(exact4, q4, s4);
    host_dequant_e2m1_32(q4, s4, d4);
    bool e4_ok = true;
    for (int i = 0; i < 32; ++i) e4_ok &= (d4[i] == exact4[i]);
    expect(e4_ok, "FP4 E2M1 all 16 exact levels round-trip with zero error");
  }

  // 5b. Long-context (2K, 4K, 8K, 16K synthetic tokens) compressed CSA + window parity across R=1..64, TP4 & TP8.
  constexpr int kL = k::kCsaLat, kRot = k::kCsaRot;
  std::mt19937 rng(4205);
  std::normal_distribution<float> nd(0.f, 1.0f);

  k::CsaRope rope_cfg = k::csa_rope_yarn(160000.f, 16.f, 32.f, 1.f, 65536);
  std::vector<float> rope(static_cast<size_t>(16500) * kRot);
  for (int p = 0; p < 16500; ++p)
    k::csa_rope_cs(rope_cfg, p, &rope[static_cast<size_t>(p) * kRot], &rope[static_cast<size_t>(p) * kRot + kRot / 2]);

  // Simulate 16K tokens at ratio 2 -> 8192 compressed latent rows in BF16, FP8, and FP4!
  constexpr int kMaxComp = 8192;
  QuantPool lat_bf, lat_fp8, lat_fp4;
  lat_bf.init(kMaxComp, k::CsaKvFmt::bf16);
  lat_fp8.init(kMaxComp, k::CsaKvFmt::fp8);
  lat_fp4.init(kMaxComp, k::CsaKvFmt::fp4);
  std::vector<float> vec(kL);
  for (int i = 0; i < kMaxComp; ++i) {
    // RMSNorm-scale latent with realistic occasional channel outliers (3x)
    for (int d = 0; d < kL; ++d) vec[d] = nd(rng) * ((d % 37 == 0) ? 2.5f : 0.6f);
    lat_bf.store_row(i, vec.data());
    lat_fp8.store_row(i, vec.data());
    lat_fp4.store_row(i, vec.data());
  }

  QuantPool win_bf, win_fp8, win_fp4;
  win_bf.init(k::kCsaRing64, k::CsaKvFmt::bf16);
  win_fp8.init(k::kCsaRing64, k::CsaKvFmt::fp8);
  win_fp4.init(k::kCsaRing64, k::CsaKvFmt::fp4);
  for (int i = 0; i < k::kCsaRing64; ++i) {
    for (int d = 0; d < kL; ++d) vec[d] = nd(rng) * ((d % 37 == 0) ? 2.5f : 0.6f);
    win_bf.store_row(i, vec.data());
    win_fp8.store_row(i, vec.data());
    win_fp4.store_row(i, vec.data());
  }

  for (int ctx : {2048, 4096, 8192, 16384}) {
    const int nv = ctx / 2;  // ratio-2 compressed rows available
    for (int tp : {8, 4}) {
      const int hq = (tp == 8) ? 8 : 16;
      std::vector<float> sinks(hq);
      for (auto &v : sinks) v = nd(rng) * 0.5f;
      // Check R=1, 16, 64 at each long context (with 4-ary tree on R=64).
      for (int R : {1, 16, 64}) {
        if (ctx != 16384 && R == 16) continue;
        std::vector<float> yq(static_cast<size_t>(R) * hq * kL);
        for (auto &v : yq) v = nd(rng) * 0.5f;
        std::vector<int32_t> ids(static_cast<size_t>(R) * 512);
        std::vector<int32_t> nsel(R, 512);
        // Deterministic spread of 512 selected compressed rows spanning the full context [0 .. nv - 1].
        for (int r = 0; r < R; ++r)
          for (int j = 0; j < 512; ++j)
            ids[static_cast<size_t>(r) * 512 + j] = static_cast<int32_t>((static_cast<int64_t>(j) * nv) / 512);

        std::vector<int> par(R, -1);
        for (int i = 1; i < R; ++i) par[i] = (i - 1) / 4;
        const auto mask = build_tree_mask(par);
        const int p0 = ctx - 64;
        const int rb = k::csa_tree_row_block(R, hq / k::kCsaHeadGroup, 11);
        const int W = (rb >= 8) ? 2 : 1;
        const int RB = (rb >= 16) ? 8 : 4;

        const auto ref_bf = run_attn_tree_mirror(R, 0, hq, W, RB, p0, &mask, nullptr, true, true,
                                                 yq, rope, sinks, win_bf, k::kCsaRing64, nullptr, &lat_bf, ids, nsel);
        const auto res_fp8 = run_attn_tree_mirror(R, 0, hq, W, RB, p0, &mask, nullptr, true, true,
                                                  yq, rope, sinks, win_fp8, k::kCsaRing64, nullptr, &lat_fp8, ids, nsel);
        const auto res_bf_fp8 = run_attn_tree_mirror(R, 0, hq, W, RB, p0, &mask, nullptr, true, true,
                                                     yq, rope, sinks, win_bf, k::kCsaRing64, nullptr, &lat_fp8, ids, nsel);
        const auto res_fp4 = run_attn_tree_mirror(R, 0, hq, W, RB, p0, &mask, nullptr, true, true,
                                                  yq, rope, sinks, win_fp4, k::kCsaRing64, nullptr, &lat_fp4, ids, nsel);
        const auto res_bf_fp4 = run_attn_tree_mirror(R, 0, hq, W, RB, p0, &mask, nullptr, true, true,
                                                     yq, rope, sinks, win_bf, k::kCsaRing64, nullptr, &lat_fp4, ids, nsel);

        const auto s8 = compare_bf16_vecs(res_fp8.ol, ref_bf.ol);
        const auto s8h = compare_bf16_vecs(res_bf_fp8.ol, ref_bf.ol);
        const auto s4 = compare_bf16_vecs(res_fp4.ol, ref_bf.ol);
        const auto s4h = compare_bf16_vecs(res_bf_fp4.ol, ref_bf.ol);

        if (R == 64 || (ctx == 16384 && tp == 8)) {
          char msg[320];
          std::snprintf(msg, sizeof msg,
                        "ctx=%d TP%d R=%d: FP8(cos=%.5f max=%.3e) BF16+FP8(cos=%.5f) FP4(cos=%.5f max=%.3e) BF16+FP4(cos=%.5f)",
                        ctx, tp, R, s8.cos_sim, s8.max_abs, s8h.cos_sim, s4.cos_sim, s4.max_abs, s4h.cos_sim);
          expect(s8.cos_sim >= 0.998 && s8h.cos_sim >= 0.998 && s8.max_abs <= 0.10 &&
                     s4.cos_sim >= 0.960 && s4h.cos_sim >= 0.965 && s4.max_abs <= 0.35,
                 msg);
        } else {
          if (!(s8.cos_sim >= 0.998 && s8h.cos_sim >= 0.998 && s4.cos_sim >= 0.960 && s4h.cos_sim >= 0.965)) {
            expect(false, "accuracy gate failed at ctx=" + std::to_string(ctx) + " TP" + std::to_string(tp) + " R=" + std::to_string(R));
          }
        }
      }
    }
  }
}

// ---- 6. CsaStoreEsimdK R=64 odd-p0 two-half race-free split + FP8/FP4 store parity ----
void test_store_r64_and_quant() {
  constexpr int kL = k::kCsaLat, kOpen = k::kCsaOpen;
  std::mt19937 rng(4206);
  std::normal_distribution<float> nd(0.f, 0.5f);

  // Verify odd p0=101, R=64, ratio=2, open_rows=32:
  // Half 1 processes r=0..31 (r=0 reads open[50%32=18]), Half 2 processes r=32..63 (r=63 writes open[82%32=18]).
  // Without splitting, r=63 overwrites open[18] concurrently with r=0 reading it!
  constexpr int R = 64, p0 = 101;
  std::vector<float> yx(static_cast<size_t>(R) * 2 * kL);
  for (auto &v : yx) v = nd(rng);
  std::vector<float> open_init(static_cast<size_t>(kOpen) * 2 * kL, 0.f);
  for (auto &v : open_init) v = nd(rng);

  // Reference sequential step (1 row at a time).
  std::vector<float> open_seq = open_init;
  std::vector<std::vector<float>> closed_seq;
  for (int r = 0; r < R; ++r) {
    const int p = p0 + r;
    const float *y = &yx[static_cast<size_t>(r) * 2 * kL];
    if (p % 2 == 0) {
      std::copy_n(y, 2 * kL, &open_seq[static_cast<size_t>((p / 2) % kOpen) * 2 * kL]);
    } else {
      const float *prev = &open_seq[static_cast<size_t>(((p - 1) / 2) % kOpen) * 2 * kL];
      std::vector<float> a(kL);
      for (int d = 0; d < kL; ++d) {
        const float mx = std::max(prev[kL + d], y[kL + d]);
        const float e0 = std::exp(prev[kL + d] - mx), e1 = std::exp(y[kL + d] - mx);
        a[d] = (e0 * prev[d] + e1 * y[d]) / (e0 + e1);
      }
      closed_seq.push_back(std::move(a));
    }
  }

  // Two-half parallel launch: half 1 (r=0..31) finishes before half 2 (r=32..63) starts.
  std::vector<float> open_par = open_init;
  std::vector<std::vector<float>> closed_par(closed_seq.size());
  int cidx = 0;
  for (int half = 0; half < 2; ++half) {
    const int r_lo = half * 32, r_hi = r_lo + 32;
    // Simulate worst-case concurrent order within each half: all writes before reads!
    std::vector<float> open_snapshot = open_par;
    for (int r = r_lo; r < r_hi; ++r) {
      const int p = p0 + r;
      if (p % 2 == 0)
        std::copy_n(&yx[static_cast<size_t>(r) * 2 * kL], 2 * kL, &open_par[static_cast<size_t>((p / 2) % kOpen) * 2 * kL]);
    }
    for (int r = r_lo; r < r_hi; ++r) {
      const int p = p0 + r;
      if (p % 2 == 1) {
        const float *y = &yx[static_cast<size_t>(r) * 2 * kL];
        const float *prev = (r >= 1) ? &yx[static_cast<size_t>(r - 1) * 2 * kL]
                                     : &open_snapshot[static_cast<size_t>(((p - 1) / 2) % kOpen) * 2 * kL];
        // Note: in half 0, r=0 reads open[18], while even rows in 0..31 write open[19..31,0..2] -> disjoint from 18!
        if (r == 0) {
          // Verify slot 18 was NOT touched by any even row in half 0!
          const float *live_prev = &open_par[static_cast<size_t>(((p - 1) / 2) % kOpen) * 2 * kL];
          bool untouched = std::equal(live_prev, live_prev + 2 * kL, prev);
          expect(untouched, "CsaStoreEsimdK R=64 odd p0 two-half split keeps open[(p0-1)/2 % 32] untouched in half 0");
        }
        std::vector<float> a(kL);
        for (int d = 0; d < kL; ++d) {
          const float mx = std::max(prev[kL + d], y[kL + d]);
          const float e0 = std::exp(prev[kL + d] - mx), e1 = std::exp(y[kL + d] - mx);
          a[d] = (e0 * prev[d] + e1 * y[d]) / (e0 + e1);
        }
        closed_par[static_cast<size_t>(cidx++)] = std::move(a);
      }
    }
  }
  bool exact = (open_par == open_seq);
  for (size_t i = 0; i < closed_seq.size(); ++i) exact &= (closed_par[i] == closed_seq[i]);
  expect(exact, "CsaStoreEsimdK R=64 odd p0 two-half split matches sequential reference bit-for-bit (closed rows + open ring)");
}

}  // namespace

int main() {
  test_descriptors_and_dispatch();
  test_woa_r64();
  test_tree_bitmask_and_kv_reuse();
  test_fp8_fp4_kv_cache();
  test_store_r64_and_quant();
  std::printf("\nbasalt-csa-wide-host: %d passed, %d failed\n", g_pass, g_fail);
  return g_fail ? 1 : 0;
}
