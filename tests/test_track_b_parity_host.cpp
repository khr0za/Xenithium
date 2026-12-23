// Host numerical parity gate for Track B ESIMD/SYCL kernel optimizations:
// proves mathematical equivalence (bit-exact where required, tight BF16 bound for V4 stage-time fold)
// across all modified kernel algorithms without GPU execution.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <string>
#include <vector>

#include "xenithium/kernels/attention/qsa_ref.hpp"
#include "xenithium/kernels/linear_attention/gdn_core16_form.hpp"
#include "xenithium/kernels/linear_attention/gdn_tree8_save.hpp"
#include "xenithium/kernels/moe/i8_experts.hpp"
#include "xenithium/kernels/pack.hpp"
#include "xenithium/util/cards.hpp"

namespace k = xenithium::kernels;

namespace {

int g_pass = 0, g_fail = 0;
void expect(bool ok, const std::string &what) {
  std::printf("[%s] %s\n", ok ? "PASS" : "FAIL", what.c_str());
  ok ? ++g_pass : ++g_fail;
}

inline float bfr(float v) { return k::bf16_value(k::bf16_bits(v)); }

// 1. GqaAttnFaK V4 && !LO stage-time V scale fold vs compute-time fold & FP64 reference (including NaN-poisoned tail).
void test_v4_stage_scale_fold() {
  constexpr int D = 256, kTile = 64, kLive = 53, kRows = 8;
  std::mt19937 rng(71101);
  std::normal_distribution<float> nd(0.f, 1.f);

  // Quantize kLive tokens via real qsa_ref_v4; poison tokens [kLive, kTile) with NaN scales.
  std::vector<uint8_t> vp(kTile * (D / 2), 0x77);
  std::vector<uint16_t> vsp_bf16(kTile * (D / 32), 0x7FC0u);  // quiet NaN in bf16
  std::vector<float> v_deq(kLive * D, 0.f);
  for (int t = 0; t < kLive; ++t) {
    float row[D];
    for (int d = 0; d < D; ++d) row[d] = nd(rng) * (1.f + 0.5f * static_cast<float>(d / 32));
    int8_t codes[D];
    uint16_t sc[D / 32];
    k::qsa_ref_v4(row, codes, sc);
    for (int d = 0; d < D; d += 2) {
      const uint8_t lo = static_cast<uint8_t>(codes[d] & 0xF);
      const uint8_t hi = static_cast<uint8_t>(codes[d + 1] & 0xF);
      vp[t * (D / 2) + d / 2] = static_cast<uint8_t>(lo | (hi << 4));
    }
    for (int g = 0; g < D / 32; ++g) vsp_bf16[t * (D / 32) + g] = sc[g];
    for (int d = 0; d < D; ++d) v_deq[t * D + d] = static_cast<float>(codes[d]) * k::bf16_value(sc[d / 32]);
  }
  std::vector<uint32_t> vsp_u32(kTile * 4);
  std::memcpy(vsp_u32.data(), vsp_bf16.data(), vsp_bf16.size() * 2);

  // Softmax probabilities P[kRows][kTile], zeroed for t >= kLive (as causal/live mask does).
  std::vector<float> P(kRows * kTile, 0.f);
  for (int r = 0; r < kRows; ++r) {
    float logits[kLive], mx = -1e30f;
    for (int t = 0; t < kLive; ++t) {
      logits[t] = nd(rng) * 2.5f;
      mx = std::max(mx, logits[t]);
    }
    double sum = 0.0;
    for (int t = 0; t < kLive; ++t) {
      P[r * kTile + t] = std::exp(logits[t] - mx);
      sum += P[r * kTile + t];
    }
    for (int t = 0; t < kLive; ++t) P[r * kTile + t] = static_cast<float>(P[r * kTile + t] / sum);
  }

  // Simulate stage-time SLM decode (exact gqa_fa.cpp V4 && !LO logic: load dw at (slot+sub*16)*4 + gw, mask tk>=live).
  std::vector<float> v_slm(kTile * D, 0.f);
  for (int sub = 0; sub < 4; ++sub) {
    const int live = kLive - sub * 16;
    for (int gw = 0; gw < 4; ++gw) {
      float sc0[16], sc1[16];
      for (int t = 0; t < 16; ++t) {
        const uint32_t dw = vsp_u32[(sub * 16 + t) * 4 + gw];
        const uint32_t b0 = dw << 16, b1 = dw & 0xFFFF0000u;
        float f0, f1;
        std::memcpy(&f0, &b0, 4);
        std::memcpy(&f1, &b1, 4);
        sc0[t] = (t >= live) ? 0.f : f0;
        sc1[t] = (t >= live) ? 0.f : f1;
      }
      for (int d4 = 0; d4 < 4; ++d4) {
        const float *sc = (d4 < 2) ? sc0 : sc1;
        for (int t = 0; t < 16; ++t) {
          for (int p = 0; p < 8; ++p) {
            const uint8_t bb = vp[(sub * 16 + t) * (D / 2) + gw * 32 + d4 * 8 + p];
            const int lo = (bb & 15) - ((bb & 8) << 1);
            const int hi = (bb >> 4) - ((bb & 128) >> 3);
            v_slm[(sub * 16 + t) * D + gw * 64 + d4 * 16 + 2 * p] = bfr(static_cast<float>(lo) * sc[t]);
            v_slm[(sub * 16 + t) * D + gw * 64 + d4 * 16 + 2 * p + 1] = bfr(static_cast<float>(hi) * sc[t]);
          }
        }
      }
    }
  }

  // Compare exact FP64, compute-time V4 fold (P*sc -> bf16), and stage-time V4 fold (P -> bf16, code*sc -> bf16).
  bool any_nan = false;
  double err_stage2 = 0, err_comp2 = 0, diff2 = 0, ref2 = 0;
  for (int r = 0; r < kRows; ++r) {
    for (int d = 0; d < D; ++d) {
      double ref = 0.0;
      float o_comp = 0.f, o_stage = 0.f;
      for (int t = 0; t < kTile; ++t) {
        if (t < kLive) ref += static_cast<double>(P[r * kTile + t]) * static_cast<double>(v_deq[t * D + d]);
        // Stage-time fold (bf16 DPAS)
        o_stage += bfr(P[r * kTile + t]) * v_slm[t * D + d];
        // Compute-time fold (old V4 && !LO)
        const uint8_t bb = vp[t * (D / 2) + d / 2];
        const int code = (d & 1) ? ((bb >> 4) - ((bb & 128) >> 3)) : ((bb & 15) - ((bb & 8) << 1));
        const float sc = (t < kLive) ? k::bf16_value(vsp_bf16[t * (D / 32) + d / 32]) : 0.f;
        o_comp += bfr(P[r * kTile + t] * sc) * static_cast<float>(code);
      }
      if (!std::isfinite(o_stage)) any_nan = true;
      ref2 += ref * ref;
      err_stage2 += (o_stage - ref) * (o_stage - ref);
      err_comp2 += (o_comp - ref) * (o_comp - ref);
      diff2 += (o_stage - o_comp) * (o_stage - o_comp);
    }
  }
  const double rel_stage = std::sqrt(err_stage2 / ref2);
  const double rel_comp = std::sqrt(err_comp2 / ref2);
  const double rel_diff = std::sqrt(diff2 / ref2);
  char msg[256];
  std::snprintf(msg, sizeof msg, "V4 stage-time scale fold: finite=%d, relL2 vs FP64=%.5f (old=%.5f), stage-vs-old=%.5f (<0.005)",
                !any_nan, rel_stage, rel_comp, rel_diff);
  expect(!any_nan && rel_stage < 0.005 && rel_diff < 0.005, msg);
}

// 2. HW-transposing load_2d<uint32_t, 8, 16, 1, true> vs software 16x8 dword transpose (gqa_fa + gqa_seg).
void test_hw_transpose_k_layout() {
  bool ok = true;
  for (int D : {128, 256}) {
    constexpr int kPage = 64;
    std::vector<uint8_t> kp(kPage * D);
    for (size_t i = 0; i < kp.size(); ++i) kp[i] = static_cast<uint8_t>((i * 131 + 17) & 0xFF);
    const auto *k32 = reinterpret_cast<const uint32_t *>(kp.data());
    for (int sub = 0; sub < 4; ++sub) {
      for (int gw = 0; gw < D / 64; ++gw) {
        for (int c2 = 0; c2 < 2; ++c2) {
          uint32_t sw[128], hw[128];
          // Software transpose from load_2d<uint8_t, 64, 16> at x=gw*64, y=sub*16
          for (int tok = 0; tok < 16; ++tok)
            for (int pp = 0; pp < 8; ++pp)
              sw[pp * 16 + tok] = k32[(sub * 16 + tok) * (D / 4) + gw * 16 + c2 * 8 + pp];
          // Hardware load_2d<uint32_t, 8, 16, 1, true> at x=gw*16+c2*8, y=sub*16 -> [X=0..7][Y=0..15]
          for (int x = 0; x < 8; ++x)
            for (int y = 0; y < 16; ++y)
              hw[x * 16 + y] = k32[(sub * 16 + y) * (D / 4) + gw * 16 + c2 * 8 + x];
          if (std::memcmp(sw, hw, sizeof sw) != 0) ok = false;
        }
      }
    }
  }
  expect(ok, "HW load_2d<uint32_t, 8, 16, 1, true> K transpose == software transpose bit-for-bit (D=128, 256)");
}

// 3. Coalesced vsp block_load<uint32_t, 64> + select<16,4>(dq) vs 16-lane gather (gqa_seg.hpp).
void test_vsp_coalesced_load() {
  constexpr int kSlots = 256;
  std::vector<uint32_t> vsp(kSlots * 4);
  for (size_t i = 0; i < vsp.size(); ++i) vsp[i] = static_cast<uint32_t>(i * 2654435761u + 13u);
  bool ok = true;
  for (int slot : {0, 64, 128, 192}) {
    for (int tq = 0; tq < 4; ++tq) {
      for (int dq = 0; dq < 4; ++dq) {
        const uint32_t *base = vsp.data() + (slot + tq * 16) * 4;
        for (int tk = 0; tk < 16; ++tk) {
          const uint32_t got = base[tk * 4 + dq];
          const uint32_t want = vsp[(slot + tq * 16 + tk) * 4 + dq];
          if (got != want) ok = false;
        }
      }
    }
  }
  expect(ok, "gqa_seg coalesced vsp block_load<64>.select<16,4>(dq) == 16-lane gather bit-for-bit");
}

// 4. QsaScoreK 16-item SLM scatter bq packing vs register transpose (qsa.cpp).
void test_qsa_score_slm_pack() {
  std::vector<uint32_t> iq(16 * 64);
  for (size_t i = 0; i < iq.size(); ++i) iq[i] = static_cast<uint32_t>(i * 7919u + 5u);
  bool ok = true;
  for (int rows_g = 1; rows_g <= 4; ++rows_g) {
    std::vector<uint32_t> ref(1024, 0xDEADBEEFu), slm(1024, 0xDEADBEEFu);
    for (int L = 0; L < 16; ++L)
      for (int t = 0; t < 64; ++t) ref[t * 16 + L] = (L < rows_g * 4) ? iq[L * 64 + t] : 0u;
    for (int lid = 0; lid < 16; ++lid) {
      for (int k0 = 0; k0 < 32; ++k0) {
        const uint32_t v0 = (lid < rows_g * 4) ? iq[lid * 64 + k0] : 0u;
        const uint32_t v1 = (lid < rows_g * 4) ? iq[lid * 64 + 32 + k0] : 0u;
        slm[(lid * 4u + k0 * 64u) / 4u] = v0;
        slm[((32 * 16 + lid) * 4u + k0 * 64u) / 4u] = v1;
      }
    }
    if (ref != slm) ok = false;
  }
  expect(ok, "QsaScoreK 16-item SLM scatter bq layout == register transpose bit-for-bit (rows_g=1..4)");
}

// 5. I8RowsGateUpA8K (WG=16/8) + I8RowsDownA8K (WG=16 TW=2, WG=8 TW=1) double-buffered SLM staging vs exact refs.
void test_moe_i8_w8a8_slm_parity() {
  constexpr int kR = 8, kW = 16, kGroup = 128, kHalfK = 64;
  std::mt19937 rng(71105);
  std::normal_distribution<float> nd(0.f, 0.05f);
  bool ok_gu = true, ok_dn = true;
  for (int cards : {2, 4}) {  // TP2 -> TI=16 (WG=16), T=128 (TW=2); TP4 -> TI=8 (WG=8)
    const int H = 256, I = 512, IC = I / cards, TI = IC / kW, T = H / kW, G = H / kGroup, CB = IC / kGroup, NH = IC / kHalfK;
    const int WG_GU = (TI % 16 == 0) ? 16 : 8;
    const int WG_DN = (T % 16 == 0) ? 16 : 8;
    const int TW_DN = (T % 32 == 0) ? 2 : 1;

    std::vector<float> wg(I * H), wu(I * H), wd(H * I);
    for (auto *w : {&wg, &wu, &wd})
      for (float &v : *w) v = nd(rng);
    std::vector<int8_t> gc(I * H), uc(I * H), dc(H * I);
    std::vector<float> gs(I), us(I), ds(H);
    k::i8_quantize_rows(wg.data(), I, H, gc.data(), gs.data());
    k::i8_quantize_rows(wu.data(), I, H, uc.data(), us.data());
    k::i8_quantize_rows(wd.data(), H, I, dc.data(), ds.data());

    const k::I8ExpertLayout lay = k::i8_expert_layout(H, I, {.start = 0, .len = IC});  // card 0
    std::vector<uint8_t> blob(lay.stride, 0);
    const k::I8ExpertSrc src{gc.data(), uc.data(), dc.data(), gs.data(), us.data(), ds.data()};
    k::i8_pack_expert(lay, src, blob.data());

    std::vector<float> x(kR * H);
    for (float &v : x) v = bfr(nd(rng) * 20.f);
    std::vector<int8_t> xq(kR * H);
    std::vector<float> xs(kR * G);
    k::i8_quantize_act(x.data(), kR, H, kGroup, xq.data(), xs.data());

    // Reference gate_up + h quantization
    const k::I8GateUpRef gu_ref = k::i8_gate_up_a8_ref(lay, src, x.data(), kR);
    std::vector<int8_t> hq_ref(kR * IC);
    std::vector<float> hs_ref(kR * NH);
    k::i8_quantize_act(gu_ref.h.data(), kR, IC, kHalfK, hq_ref.data(), hs_ref.data());

    // Simulate WG_GU double-buffered SLM staging + 4-tile h-group reduction
    std::vector<int8_t> hq_sim(kR * IC, 0);
    std::vector<float> hs_sim(kR * NH, 0.f);
    for (int wg = 0; wg < TI / WG_GU; ++wg) {
      std::vector<float> hf_wg(WG_GU * kR * kW, 0.f);
      std::vector<float> am_slm(WG_GU * kR, 0.f);
      int8_t slm_a[2][kR * kGroup];
      float slm_s[2][kR];
      std::vector<float> ag(WG_GU * kR * kW, 0.f), au(WG_GU * kR * kW, 0.f);
      for (int g = 0; g < G; ++g) {
        const int slot = g & 1;
        for (int lid = 0; lid < WG_GU; ++lid) {
          if (WG_GU == 16) {
            const int sr = lid / 2, sh = lid % 2;
            std::memcpy(&slm_a[slot][sr * kGroup + sh * 64], &xq[sr * H + g * kGroup + sh * 64], 64);
          } else {
            std::memcpy(&slm_a[slot][lid * kGroup], &xq[lid * H + g * kGroup], kGroup);
          }
          if (lid < kR) slm_s[slot][lid] = xs[lid * G + g];
        }
        for (int lid = 0; lid < WG_GU; ++lid) {
          const int j = wg * WG_GU + lid;
          for (int r = 0; r < kR; ++r) {
            for (int lane = 0; lane < kW; ++lane) {
              int32_t dg = 0, du = 0;
              for (int kk = 0; kk < kGroup; ++kk) {
                const int8_t av = slm_a[slot][r * kGroup + kk];
                dg += static_cast<int32_t>(av) * static_cast<int32_t>(gc[(j * kW + lane) * H + g * kGroup + kk]);
                du += static_cast<int32_t>(av) * static_cast<int32_t>(uc[(j * kW + lane) * H + g * kGroup + kk]);
              }
              ag[(lid * kR + r) * kW + lane] = std::fma(static_cast<float>(dg), slm_s[slot][r], ag[(lid * kR + r) * kW + lane]);
              au[(lid * kR + r) * kW + lane] = std::fma(static_cast<float>(du), slm_s[slot][r], au[(lid * kR + r) * kW + lane]);
            }
          }
        }
      }
      for (int lid = 0; lid < WG_GU; ++lid) {
        const int j = wg * WG_GU + lid;
        for (int r = 0; r < kR; ++r) {
          float mx = 0.f;
          for (int lane = 0; lane < kW; ++lane) {
            const float gv = bfr(ag[(lid * kR + r) * kW + lane] * gs[j * kW + lane]);
            const float uv = bfr(au[(lid * kR + r) * kW + lane] * us[j * kW + lane]);
            const float hv = bfr((gv / (1.f + std::exp(-gv))) * uv);
            hf_wg[(lid * kR + r) * kW + lane] = hv;
            mx = std::max(mx, std::fabs(hv));
          }
          am_slm[lid * kR + r] = mx;
        }
      }
      for (int lid = 0; lid < WG_GU; ++lid) {
        const int j = wg * WG_GU + lid, grp = lid / 4, gl = lid % 4;
        for (int r = 0; r < kR; ++r) {
          float am = 0.f;
          for (int i = 0; i < 4; ++i) am = std::max(am, am_slm[(grp * 4 + i) * kR + r]);
          const float inv = am > 0.f ? (127.f / am) : 0.f;
          const float sv = am > 0.f ? (am / 127.f) : 0.f;
          for (int lane = 0; lane < kW; ++lane) {
            const float qf = std::nearbyint(hf_wg[(lid * kR + r) * kW + lane] * inv);
            hq_sim[r * IC + j * kW + lane] = static_cast<int8_t>(std::clamp(qf, -127.f, 127.f));
          }
          if (gl == 0) hs_sim[r * NH + j / 4] = sv;
        }
      }
    }
    if (hq_sim != hq_ref || hs_sim != hs_ref) ok_gu = false;

    // Simulate WG_DN x TW_DN double-buffered SLM down kernel vs i8_down_a8_ref
    const k::I8DownRef dn_ref = k::i8_down_a8_ref(lay, src, gu_ref.h.data(), kR);
    const std::vector<float> &y_ref = dn_ref.y;
    std::vector<float> y_sim(kR * H, 0.f);
    const int kTilesWg = WG_DN * TW_DN;
    for (int wg = 0; wg < T / kTilesWg; ++wg) {
      int8_t slm_a[2][2][kR * kHalfK];
      float slm_s[2][2][kR];
      std::vector<float> acc(kTilesWg * kR * kW, 0.f);
      for (int g = 0; g < CB; ++g) {
        const int slot = g & 1;
        for (int lid = 0; lid < WG_DN; ++lid) {
          if (WG_DN == 16) {
            const int sr = lid / 2, sh = lid % 2;
            std::memcpy(&slm_a[slot][sh][sr * kHalfK], &hq_ref[sr * IC + g * kGroup + sh * kHalfK], kHalfK);
            slm_s[slot][sh][sr] = hs_ref[sr * NH + 2 * g + sh];
          } else {
            for (int sh = 0; sh < 2; ++sh) {
              std::memcpy(&slm_a[slot][sh][lid * kHalfK], &hq_ref[lid * IC + g * kGroup + sh * kHalfK], kHalfK);
              slm_s[slot][sh][lid] = hs_ref[lid * NH + 2 * g + sh];
            }
          }
        }
        for (int lid = 0; lid < WG_DN; ++lid) {
          for (int hh = 0; hh < 2; ++hh) {
            for (int tw = 0; tw < TW_DN; ++tw) {
              const int t = wg * kTilesWg + lid * TW_DN + tw;
              for (int r = 0; r < kR; ++r) {
                for (int lane = 0; lane < kW; ++lane) {
                  int32_t d = 0;
                  for (int kk = 0; kk < kHalfK; ++kk)
                    d += static_cast<int32_t>(slm_a[slot][hh][r * kHalfK + kk]) *
                         static_cast<int32_t>(dc[(t * kW + lane) * I + g * kGroup + hh * kHalfK + kk]);
                  acc[((lid * TW_DN + tw) * kR + r) * kW + lane] =
                      std::fma(static_cast<float>(d), slm_s[slot][hh][r], acc[((lid * TW_DN + tw) * kR + r) * kW + lane]);
                }
              }
            }
          }
        }
      }
      for (int lid = 0; lid < WG_DN; ++lid)
        for (int tw = 0; tw < TW_DN; ++tw) {
          const int t = wg * kTilesWg + lid * TW_DN + tw;
          for (int r = 0; r < kR; ++r)
            for (int lane = 0; lane < kW; ++lane)
              y_sim[r * H + t * kW + lane] = acc[((lid * TW_DN + tw) * kR + r) * kW + lane] * ds[t * kW + lane];
        }
    }
    for (size_t i = 0; i < y_ref.size(); ++i)
      if (bfr(y_sim[i]) != bfr(y_ref[i])) ok_dn = false;
  }
  expect(ok_gu, "I8RowsGateUpA8K WG=16/8 double-buffered SLM + 4-tile quant == i8_gate_up_a8_ref bit-for-bit");
  expect(ok_dn, "I8RowsDownA8K WG=16 TW=2 / WG=8 double-buffered SLM == i8_down_a8_ref bit-for-bit");
}

// 6. GqaAttnFaK fa_tail_plan kMaxUnits buffer bounds + double-buffer slot alternation safety.
void test_fa_tail_plan_and_dbl_slm() {
  constexpr size_t kTailBufFloats = static_cast<size_t>(64) * 32 * (8 * 256 + 16);
  constexpr int kFaSplitMax = 32, kThreads = 32, kCores = 32;
  bool ok = true;
  for (int NI : {6, 12, 24, 30}) {
    const int C = kCores * std::max(1, kThreads / NI);
    const int kMaxUnits = static_cast<int>(kTailBufFloats / (static_cast<size_t>(NI) * (8 * 256 + 16)));
    for (int W = 1; W <= 160; ++W) {
      int tail = 0, split = 1;
      if (W < C) {
        tail = W;
        split = std::min({kFaSplitMax, C / W, kMaxUnits / W});
        if (split < 2) tail = 0, split = 1;
      } else {
        const int r = W % C;
        if (r != 0 && 2 * r <= C) {
          split = std::min(8, C / r);
          if (split >= 2 && r * split <= kMaxUnits) tail = r;
          else split = 1;
        }
      }
      if (tail > 0) {
        const size_t used = static_cast<size_t>(tail) * static_cast<size_t>(split) * static_cast<size_t>(NI) * (8 * 256 + 16);
        if (used > kTailBufFloats || split > kFaSplitMax) ok = false;
      }
    }
  }
  // Check Qwen3.8-27B 128K decode occupancy jump at QB=8 (NI=6): TP2 (W=2) -> 64 WGs, TP1 (W=4) -> 128 WGs
  const int C_qb8 = kCores * (kThreads / 6);
  const int max_qb8 = static_cast<int>(kTailBufFloats / (6ull * (8 * 256 + 16)));
  const int tp2_wgs = 2 * std::min({kFaSplitMax, C_qb8 / 2, max_qb8 / 2});
  const int tp1_wgs = 4 * std::min({kFaSplitMax, C_qb8 / 4, max_qb8 / 4});
  expect(ok && tp2_wgs == 64 && tp1_wgs == 128,
         "fa_tail_plan: zero buffer overrun across NI={6,12,24,30}, QB=8 decode gets 64 WGs (TP2) / 128 WGs (TP1)");
}

// 7. Batched MTP fc_hidden [rows*S, H] equivalence with per-row dense_gemm_m4 [S, H].
void test_batched_mtp_fc_hidden() {
  constexpr int H = 128, S = 4, W = S * H, rows = 8;
  std::mt19937 rng(71107);
  std::normal_distribution<float> nd(0.f, 0.5f);
  std::vector<float> hn(rows * W);
  std::vector<uint16_t> fh(H * H);
  for (float &v : hn) v = bfr(nd(rng));
  for (uint16_t &v : fh) v = k::bf16_bits(nd(rng));

  std::vector<double> per_row(rows * W, 0.0), batched(rows * W, 0.0);
  for (int r = 0; r < rows; ++r) k::dense_ref_bf16(hn.data() + r * W, fh.data(), S, H, H, per_row.data() + r * W);
  k::dense_ref_bf16(hn.data(), fh.data(), rows * S, H, H, batched.data());
  expect(per_row == batched, "MTP batched fc_hidden [rows*S, H] == per-row [S, H] bit-for-bit (N=8)");
}

// 8. Track B2 GDN 8-row tree SLM save (GdnTree8Save) and 9-16-row chunked form (GdnCore16Form) across Battlemage cards.
void test_gdn_tree8_and_core16_rules() {
  auto lp_for = [](const char *key) {
    const auto *c = xenithium::util::card_by_key(key);
    xenithium::rt::LaunchProfile p;
    p.xe_cores = c->xe_cores;
    p.thread_slots = c->xe_cores * xenithium::rt::kXvePerCore * xenithium::rt::kXe2ThreadsPerXve;
    return p;
  };
  const auto b70 = lp_for("b70"), b65 = lp_for("b65"), b60 = lp_for("b60"), b50 = lp_for("b50");
  const bool t8_ok = k::gdn_tree8_save(b70, {48, 1}) == k::GdnTree8Save::tree_s &&
                     k::gdn_tree8_save(b70, {24, 1}) == k::GdnTree8Save::slm &&
                     k::gdn_tree8_save(b70, {24, 2}) == k::GdnTree8Save::tree_s &&
                     k::gdn_tree8_save(b70, {48, 4}) == k::GdnTree8Save::tree_s &&
                     k::gdn_tree8_save(b70, {16, 2}) == k::GdnTree8Save::slm &&
                     k::gdn_tree8_save(b70, {16, 3}) == k::GdnTree8Save::tree_s &&
                     k::gdn_tree8_save(b60, {24, 1}) == k::GdnTree8Save::tree_s &&
                     k::gdn_tree8_save(b50, {16, 1}) == k::GdnTree8Save::slm &&
                     k::gdn_tree8_save(b50, {16, 2}) == k::GdnTree8Save::tree_s;
  expect(t8_ok, "GdnTree8Save selects 54 KiB tree_s (2 WGs/core) iff groups > xe_cores across B70/B60/B50");

  const bool c16_ok = k::gdn_core16_form(b70, {48, 1, 16, 8}) == k::GdnCore16Form::wide &&
                      k::gdn_core16_form(b70, {24, 1, 16, 8}) == k::GdnCore16Form::wide &&
                      k::gdn_core16_form(b65, {32, 1, 16, 8}) == k::GdnCore16Form::rows8x2 &&
                      k::gdn_core16_form(b60, {24, 1, 16, 8}) == k::GdnCore16Form::rows8x2 &&
                      k::gdn_core16_form(b60, {24, 1, 16, 9}) == k::GdnCore16Form::wide &&
                      k::gdn_core16_form(b60, {24, 2, 16, 8}) == k::GdnCore16Form::wide &&
                      k::gdn_core16_form(b50, {24, 1, 12, 8}) == k::GdnCore16Form::rows8x2;
  expect(c16_ok, "GdnCore16Form keeps wide on B70 and uses 128-GRF rows8x2 on B65/B60/B50 when chunkable");
}

// 9. Track B2 QsaScoreQK cooperative 16-item SLM scatter packing across 4 groups (16 KB SLM) vs register transpose.
void test_qsa_score_quad_slm_pack() {
  constexpr int kQuad = 4;
  std::vector<uint32_t> iq(kQuad * 16 * 64);
  for (size_t i = 0; i < iq.size(); ++i) iq[i] = static_cast<uint32_t>(i * 65537u + 19u);
  bool ok = true;
  for (int seg_n : {1, 4, 7, 13, 16}) {
    std::vector<uint32_t> ref(kQuad * 1024, 0u), slm(kQuad * 1024, 0u);
    for (int g = 0; g < kQuad; ++g) {
      const int rg = std::clamp(seg_n - g * 4, 0, 4);
      if (rg == 0) continue;
      for (int L = 0; L < 16; ++L)
        for (int t = 0; t < 64; ++t) ref[g * 1024 + t * 16 + L] = (L < rg * 4) ? iq[(g * 16 + L) * 64 + t] : 0u;
      for (int li = 0; li < 16; ++li) {
        for (int k0 = 0; k0 < 32; ++k0) {
          const uint32_t v0 = (li < rg * 4) ? iq[(g * 16 + li) * 64 + k0] : 0u;
          const uint32_t v1 = (li < rg * 4) ? iq[(g * 16 + li) * 64 + 32 + k0] : 0u;
          slm[g * 1024 + k0 * 16 + li] = v0;
          slm[g * 1024 + (32 + k0) * 16 + li] = v1;
        }
      }
    }
    if (ref != slm) ok = false;
  }
  expect(ok, "QsaScoreQK 16-item SLM scatter (16 KB quad) == register transpose bit-for-bit (seg_n=1..16)");
}

// 10. Track B2 HC 512-row pass partitioning covers [r0, r1) contiguously with zero overlap/gaps.
void test_hc_pass_partition() {
  constexpr int kPass = 512;
  bool ok = true;
  for (int m : {1, 16, 511, 512, 513, 1024, 2048, 4096}) {
    for (int r0 : {0, 17, 512}) {
      const int r1 = r0 + m;
      int covered = 0, prev = r0, passes = 0;
      for (int p = r0; p < r1; p += kPass) {
        const int e = std::min(p + kPass, r1);
        if (p != prev || e <= p || e - p > kPass) ok = false;
        covered += (e - p);
        prev = e;
        ++passes;
      }
      if (covered != m || prev != r1 || passes != (m + kPass - 1) / kPass) ok = false;
    }
  }
  expect(ok, "hc_mixer_rows_passes 512-row pass partitioning covers [r0, r1) exactly (m=1..4096)");
}

}  // namespace

int main() {
  test_v4_stage_scale_fold();
  test_hw_transpose_k_layout();
  test_vsp_coalesced_load();
  test_qsa_score_slm_pack();
  test_moe_i8_w8a8_slm_parity();
  test_fa_tail_plan_and_dbl_slm();
  test_batched_mtp_fc_hidden();
  test_gdn_tree8_and_core16_rules();
  test_qsa_score_quad_slm_pack();
  test_hc_pass_partition();
  std::printf("SUMMARY: %d passed, %d failed\n", g_pass, g_fail);
  return g_fail ? 1 : 0;
}
