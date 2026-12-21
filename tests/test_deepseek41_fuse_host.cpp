// Host parity gate for DeepSeek-V4.1-Flash fused ESIMD micro-kernels across B = 1, 4, 6, 16:
//   1. moe_route (sqrt_softplus_norm, E=384, K=6, H=5120): DPAS-split router GEMV, vectorized
//      sqrt_softplus_v, ordered32_v, lowest-id tie-break, rank-order weights, and MoeRoute struct
//      vs independent fp64 / llama.cpp reference.
//   2. head (embed_gather 64-bf16 burst, mhc_collapse single-pass ESIMD norm, greedy_pick ESIMD
//      ordered_bf16_v + scan_range_key fused & chunked + TP4/TP8 wire merge) vs fp64 / pick_ref.
//   3. engram_add (single-pass fused sk/sx/dot ESIMD gate, H=5120, S=4) vs fp64 engram_ref_add.
//   4. mHC (ESIMD mhc_pre, mhc_post_pre, mhc_post, mhc_collapse, H=5120, lag_pre=true, Sinkhorn-20,
//      single-pass cached vs uncached bit-exactness) vs fp64 mhc_pre_ref / mhc_post_ref / mhc_collapse_ref.
#include "../src/arch/deepseek41/engram_table.hpp"
#include "xenithium/arch/deepseek41/engram_table.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <future>
#include <limits>
#include <numeric>
#include <random>
#include <string>
#include <vector>

#include "xenithium/kernels/attention/csa_ref.hpp"
#include "xenithium/kernels/embed/engram_ref.hpp"
#include "xenithium/kernels/pack.hpp"
#include "xenithium/kernels/residual/mhc_ref.hpp"

namespace k = xenithium::kernels;

namespace {

int g_pass = 0, g_fail = 0;
void expect(bool ok, const std::string &what) {
  std::printf("[%s] %s\n", ok ? "PASS" : "FAIL", what.c_str());
  ok ? ++g_pass : ++g_fail;
}

inline uint16_t bf16_u16(float f) { return k::bf16_bits(f); }
inline float bf16_round(float f) { return k::bf16_value(k::bf16_bits(f)); }

// ---- Host mirrors of the exact ESIMD arithmetic in moe_route_esimd.hpp / head_esimd.hpp / mhc_esimd.hpp / engram.cpp ----

uint32_t ordered32_esimd(float v) {
  uint32_t b;
  std::memcpy(&b, &v, 4);
  if (b == 0x80000000u) b = 0u;
  uint32_t o = (b & 0x80000000u) ? ~b : (b | 0x80000000u);
  if ((b & 0x7fffffffu) > 0x7f800000u) o = 1u;
  return o;
}

float sqrt_softplus_esimd(float l) {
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

uint32_t ordered_bf16_esimd(float v) {
  uint32_t b = bf16_u16(v);
  if (b == 0x8000u) b = 0u;
  uint32_t o = (b & 0x8000u) ? ((~b) & 0xffffu) : (b | 0x8000u);
  if ((b & 0x7fffu) > 0x7f80u) o = 0u;
  return o;
}

uint64_t scan_range_key_esimd(const float *row_ptr, int start, int step, int limit, uint32_t col_base) {
  constexpr int kVec = 32;
  uint32_t best_o[kVec]{}, best_idx[kVec];
  std::fill_n(best_idx, kVec, 0xffffffffu);
  for (int c = start; c < limit; c += step) {
    const int rem = limit - c;
    for (int ln = 0; ln < kVec; ++ln) {
      if (ln >= rem) continue;
      const uint32_t o = ordered_bf16_esimd(row_ptr[c + ln]);
      if (o > best_o[ln] || best_idx[ln] == 0xffffffffu) {
        best_o[ln] = o;
        best_idx[ln] = col_base + static_cast<uint32_t>(c + ln);
      }
    }
  }
  bool any = false;
  uint32_t mo = 0u;
  for (int ln = 0; ln < kVec; ++ln) {
    if (best_idx[ln] != 0xffffffffu) {
      any = true;
      if (best_o[ln] > mo) mo = best_o[ln];
    }
  }
  if (!any) return 0ull;
  uint32_t win_idx = 0xffffffffu;
  for (int ln = 0; ln < kVec; ++ln)
    if (best_idx[ln] != 0xffffffffu && best_o[ln] == mo && best_idx[ln] < win_idx) win_idx = best_idx[ln];
  return (static_cast<uint64_t>(mo) << 32) | static_cast<uint64_t>(0xfffffffeu - win_idx);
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

void sinkhorn16_esimd(std::array<float, 16> &c, int iters, float eps) {
  auto norm_d = [&] {
    for (int d = 0; d < 4; ++d) {
      const float sum = eps + c[d] + c[d + 4] + c[d + 8] + c[d + 12];
      const float inv = 1.f / sum;
      for (int s = 0; s < 4; ++s) c[d + 4 * s] *= inv;
    }
  };
  auto norm_s = [&] {
    for (int s = 0; s < 4; ++s) {
      const float sum = eps + c[4 * s] + c[4 * s + 1] + c[4 * s + 2] + c[4 * s + 3];
      const float inv = 1.f / sum;
      for (int d = 0; d < 4; ++d) c[d + 4 * s] *= inv;
    }
  };
  for (int s = 0; s < 4; ++s) {
    float mx = std::max({c[4 * s], c[4 * s + 1], c[4 * s + 2], c[4 * s + 3]});
    float esum = 0.f;
    for (int d = 0; d < 4; ++d) {
      c[d + 4 * s] = std::exp(c[d + 4 * s] - mx);
      esum += c[d + 4 * s];
    }
    const float einv = 1.f / esum;
    for (int d = 0; d < 4; ++d) c[d + 4 * s] = c[d + 4 * s] * einv + eps;
  }
  norm_d();
  for (int i = 1; i < iters; ++i) {
    norm_s();
    norm_d();
  }
}

// ---- 1. moe_route parity (E=384, K=6, H=5120, B=1,4,6,16) ----
void test_moe_route() {
  // 1a. sqrt_softplus_v over [-80, +30] including extreme -30 and >20.
  double sp_max_abs = 0.0, sp_max_rel = 0.0;
  for (int i = -800; i <= 300; ++i) {
    const float l = static_cast<float>(i) * 0.1f;
    const float got = sqrt_softplus_esimd(l);
    const double ref = std::sqrt(l > 20.0 ? static_cast<double>(l) : std::log1p(std::exp(static_cast<double>(l))));
    const double ad = std::fabs(static_cast<double>(got) - ref);
    const double rd = ad / std::max(ref, 1e-30);
    sp_max_abs = std::max(sp_max_abs, ad);
    sp_max_rel = std::max(sp_max_rel, rd);
  }
  char msg[256];
  std::snprintf(msg, sizeof msg, "moe_route sqrt_softplus_v [-80,+30]: max_abs_diff=%.2e, max_rel_diff=%.2e (<= 1e-6)",
                sp_max_abs, sp_max_rel);
  expect(sp_max_rel <= 1e-6 && sp_max_abs <= 1e-5, msg);

  // 1b. Fused DPAS k-split=16 router GEMV + sqrt_softplus + bias + top-6 + MoeRoute struct across B=1..32.
  constexpr int H = 5120, E = 384, K = 6, KS = 16, kGroup = 128, kGroups = H / kGroup, kTiles = E / 16;
  constexpr float kScale = 1.5f, kFloor = 1e-20f;
  std::mt19937 rng(4101);
  std::normal_distribution<float> nd(0.f, 1.f);
  std::uniform_real_distribution<float> ub(-0.25f, 0.25f);

  std::vector<float> rw(static_cast<size_t>(E) * H);
  for (auto &v : rw) v = bf16_round(nd(rng) * 0.02f);
  std::vector<float> bias(E);
  for (auto &v : bias) v = ub(rng);
  // Inject exact tie pairs to verify lowest-id tiebreaker.
  bias[41] = bias[40];
  bias[121] = bias[120];
  for (int h = 0; h < H; ++h) {
    rw[41 * H + h] = rw[40 * H + h];
    rw[121 * H + h] = rw[120 * H + h];
  }

  for (int B = 1; B <= 32; ++B) {
    std::vector<float> x(static_cast<size_t>(B) * H);
    for (auto &v : x) v = bf16_round(nd(rng) * 0.5f);

    // Phase 1: exact KS=16 k-split GEMV order (matches FusedRouterRouteK) vs fp64 ref.
    std::vector<float> logits_f(static_cast<size_t>(B) * E, 0.f);
    double logit_max_abs = 0.0;
    for (int t = 0; t < kTiles; ++t) {
      std::vector<float> slm(static_cast<size_t>(KS) * B * 16, 0.f);
      for (int p = 0; p < KS; ++p) {
        const int g0 = p * kGroups / KS, g1 = (p + 1) * kGroups / KS;
        for (int g = g0; g < g1; ++g) {
          for (int r = 0; r < B; ++r) {
            for (int lane = 0; lane < 16; ++lane) {
              float acc = slm[(p * B + r) * 16 + lane];
              const int e = t * 16 + lane;
              for (int k0 = 0; k0 < kGroup; ++k0) acc += rw[static_cast<size_t>(e) * H + g * kGroup + k0] * x[static_cast<size_t>(r) * H + g * kGroup + k0];
              slm[(p * B + r) * 16 + lane] = acc;
            }
          }
        }
      }
      for (int r = 0; r < B; ++r) {
        for (int lane = 0; lane < 16; ++lane) {
          float sum = 0.f;
          for (int p = 0; p < KS; ++p) sum += slm[(p * B + r) * 16 + lane];
          logits_f[static_cast<size_t>(r) * E + t * 16 + lane] = sum;
        }
      }
    }
    // The standalone dense launch processes one row at a time per accumulator.
    // Check every split boundary on the last live row of each dispatch shape.
    bool same = true;
    for (int e = 0; e < E; ++e) {
      float sum = 0;
      for (int p = 0; p < KS; ++p) {
        float partial = 0;
        for (int h = p * kGroups / KS * kGroup; h < (p + 1) * kGroups / KS * kGroup; ++h)
          partial += x[(B - 1) * H + h] * rw[e * H + h];
        sum += partial;
      }
      same &= std::memcmp(&sum, &logits_f[(B - 1) * E + e], sizeof(float)) == 0;
    }
    // Check GEMV parity vs fp64 on row 0 and last row; also inject extreme-logit row at r == B - 1 if B >= 4.
    for (int r : {0, B - 1}) {
      for (int e = 0; e < E; ++e) {
        double ref = 0.0;
        for (int h = 0; h < H; ++h) ref += static_cast<double>(rw[static_cast<size_t>(e) * H + h]) * x[static_cast<size_t>(r) * H + h];
        logit_max_abs = std::max(logit_max_abs, std::fabs(static_cast<double>(logits_f[static_cast<size_t>(r) * E + e]) - ref));
      }
    }
    if (B >= 4) {
      // Force exact tie on (40,41) and extreme logits (+25 and -30) on row 1 & 2.
      for (int e = 0; e < E; ++e) logits_f[1 * E + e] = -30.f;
      logits_f[1 * E + 40] = logits_f[1 * E + 41] = 25.f;
      logits_f[1 * E + 120] = logits_f[1 * E + 121] = 24.5f;
      logits_f[2 * E + 17] = -30.f;
      for (int e = 0; e < E; ++e) logits_f[2 * E + e] = -30.f;
      logits_f[2 * E + 5] = -29.5f;
    }

    // Phase 2: ESIMD top-6 + unique expert list vs independent llama.cpp reference on the same logits.
    int id_mismatch = 0;
    double w_max_abs = 0.0;
    std::vector<uint32_t> mk(E, 0u);
    std::vector<std::array<int, K>> got_ids(B), ref_ids(B);
    std::vector<std::array<float, K>> got_w(B), ref_w(B);
    for (int r = 0; r < B; ++r) {
      const float *lr = logits_f.data() + static_cast<size_t>(r) * E;
      // ESIMD Phase 2
      uint32_t keys[E];
      for (int e = 0; e < E; ++e) keys[e] = ordered32_esimd(sqrt_softplus_esimd(lr[e]) + bias[e]);
      float pv[K], z = 0.f;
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
        pv[j] = sqrt_softplus_esimd(lr[win]);
        z += pv[j];
        mk[win] |= (1u << r);
      }
      const float d = z + kFloor;
      for (int j = 0; j < K; ++j) got_w[r][j] = (pv[j] / d) * kScale;

      // Standalone top-k by descending fp32 score with the lower ID first.
      std::array<int, E> order;
      std::array<float, E> scores;
      for (int e = 0; e < E; ++e) {
        order[e] = e;
        scores[e] = sqrt_softplus_esimd(lr[e]) + bias[e];
      }
      std::partial_sort(order.begin(), order.begin() + K, order.end(), [&](int a, int b) {
        return scores[a] == scores[b] ? a < b : scores[a] > scores[b];
      });
      float total = 0;
      for (int j = 0; j < K; ++j) total += sqrt_softplus_esimd(lr[order[j]]);
      for (int j = 0; j < K; ++j) {
        const float weight = sqrt_softplus_esimd(lr[order[j]]) / (total + kFloor) * kScale;
        same &= order[j] == got_ids[r][j] && std::memcmp(&weight, &got_w[r][j], sizeof(float)) == 0;
      }

      // Independent llama.cpp fp64 reference
      std::vector<double> pr(E), sel(E);
      for (int e = 0; e < E; ++e) {
        pr[e] = std::sqrt(lr[e] > 20.0 ? static_cast<double>(lr[e]) : std::log1p(std::exp(static_cast<double>(lr[e]))));
        sel[e] = pr[e] + static_cast<double>(bias[e]);
      }
      std::vector<bool> used(E, false);
      double rsum = 0.0;
      for (int j = 0; j < K; ++j) {
        int best = -1;
        for (int e = 0; e < E; ++e)
          if (!used[e] && (best < 0 || sel[e] > sel[best])) best = e;
        ref_ids[r][j] = best;
        used[best] = true;
        rsum += pr[best];
      }
      const double rd = rsum + static_cast<double>(kFloor);
      for (int j = 0; j < K; ++j) {
        ref_w[r][j] = static_cast<float>((pr[ref_ids[r][j]] / rd) * static_cast<double>(kScale));
        if (got_ids[r][j] != ref_ids[r][j]) ++id_mismatch;
        w_max_abs = std::max(w_max_abs, std::fabs(static_cast<double>(got_w[r][j]) - static_cast<double>(ref_w[r][j])));
      }
    }
    // Verify unique-expert list invariants (ascending expert id, row_slot matches slot of expert).
    std::vector<int> listed;
    std::vector<int> slot_of(E, -1);
    for (int e = 0; e < E; ++e) {
      if (mk[e]) {
        slot_of[e] = static_cast<int>(listed.size());
        listed.push_back(e);
      }
    }
    bool list_ok = static_cast<int>(listed.size()) >= K && static_cast<int>(listed.size()) <= B * K;
    for (size_t i = 1; i < listed.size(); ++i) list_ok &= listed[i] > listed[i - 1];
    for (int r = 0; r < B; ++r) {
      std::array<int, K> rslots{};
      for (int j = 0; j < K; ++j) {
        int rank = 0;
        for (int k2 = 0; k2 < K; ++k2) rank += got_ids[r][k2] < got_ids[r][j] ? 1 : 0;
        rslots[rank] = slot_of[got_ids[r][j]];
      }
      for (int j = 1; j < K; ++j) list_ok &= rslots[j] > rslots[j - 1];
    }
    std::snprintf(msg, sizeof msg,
                  "moe_route B=%d (E=384, K=6, H=5120): dense bits=%s, top-6 id mismatches=%d, weight max_abs_diff=%.2e, logit max_abs_diff=%.2e, list=%s",
                  B, same ? "equal" : "different", id_mismatch, w_max_abs, logit_max_abs, list_ok ? "ok" : "bad");
    expect(same && id_mismatch == 0 && w_max_abs <= 1e-5 && logit_max_abs <= 1e-4 && list_ok, msg);
  }
}

namespace ds = xenithium::arch::deepseek41;
namespace eg = ds::engram;

void test_engram_projection() {
  // Two 128-k groups catch an incorrect stride at the first group boundary.
  constexpr int n = eg::outputs, kdim = 256;
  std::mt19937 gen(141);
  std::vector<int8_t> codes(n * kdim), packed(codes.size());
  for (auto &v : codes) v = static_cast<int>(gen() % 255) - 127;
  k::pack_dense_i8(codes.data(), n, kdim, packed.data());
  bool ok = true;
  for (int base : {0, 4}) {
    int next = 0;
    for (int rank = base; rank < base + 4; ++rank) {
      ok &= eg::shard_begin(rank) == next;
      for (int c = next; c < next + eg::shard_cols; c += 16)
        for (int i = 0; i < kdim; i += 16) {
          const auto *p = packed.data() + eg::pair_offset(n, c, i);
          for (int lane = 0; lane < 16; ++lane)
            for (int j = 0; j < 16; ++j)
              ok &= p[j / 2 * 32 + lane * 2 + j % 2] == codes[(c + lane) * kdim + i + j];
        }
      next += eg::shard_cols;
    }
    ok &= next == n;
  }
  expect(ok, "L1 each quad covers the full dense matrix in DPAS order");

  constexpr int cols = 64, dim = eg::width;
  struct Output final : eg::Buffers {
    float data[eg::max_rows * cols];
    std::atomic<int> done{0};
    Output() { kv = data; }
    void reset() override { done = 0; }
    void publish(int rows) override {
      done = rows;
      done.notify_one();
    }
  };
  // Exact fp32 products and partials let us compare every bit with dense_ref_i8.
  std::vector<uint8_t> table(97 * ds::kEngramRowBytes);
  for (auto &v : table) v = gen();
  for (size_t i = 0; i < table.size(); i += 18) {
    const _Float16 d = 1.f / 128;
    std::memcpy(table.data() + i, &d, 2);
  }
  std::unique_ptr<FILE, decltype(&std::fclose)> file(std::tmpfile(), std::fclose);
  if (!file || std::fwrite(table.data(), 1, table.size(), file.get()) != table.size() || std::fflush(file.get())) {
    expect(false, "write synthetic Engram rows");
    return;
  }
  if (!__builtin_cpu_supports("avx2") || !__builtin_cpu_supports("fma")) {
    std::puts("SKIP L14 CPU projection requires AVX2 and FMA");
    return;
  }
  ds::EngramIds hash;
  hash.layers = {1, 14};
  const auto path = "/proc/self/fd/" + std::to_string(fileno(file.get()));
  ds::EngramTable warm(hash, path, 0, 97, {false, 1u << 16, 1000., 1});
  setenv("XEN_ENGRAM_CPU_ASYNC", "1", 1);
  for (int i = 0; i < cols * dim; ++i) codes[i] = static_cast<int>(gen() % 31) - 15;
  k::pack_dense_i8(codes.data(), cols, dim, packed.data());
  std::vector<float> scale(cols);
  for (int c = 0; c < cols; ++c) scale[c] = (1 + c % 7) / 1024.f;
  uint64_t generation = 0;
  for (int rows : {1, 4, 6, 8, 16, 24, 32, 3, 6, 1}) {
    std::vector<int64_t> ids(rows * ds::kEngramRowsPerToken);
    for (auto &id : ids) id = gen() % 97;
    std::vector<uint16_t> gathered(rows * 2 * dim);
    auto gather = [&] {
      warm.gather(ids.data(), rows, gathered.data());
      return eg::current.lock();
    };
    auto step = rows == 24 ? std::async(std::launch::async, gather).get() : gather();
    if (!step || !step->cpu || step->rows != rows || step->generation != ++generation) {
      expect(false, "table starts CPU projection for the active step");
      return;
    }
    if (!step->buffers) {
      step->buffers = std::make_unique<Output>();
      step->bind(packed.data(), scale.data(), cols);
    }
    auto &output = static_cast<Output &>(*step->buffers);
    std::vector<float> x(rows * dim);
    for (int r = 0; r < rows; ++r)
      for (int j = 0; j < dim; ++j) x[r * dim + j] = k::bf16_value(gathered[(2 * r + 1) * dim + j]);
    std::vector<double> ref(rows * cols);
    k::dense_ref_i8(x.data(), codes.data(), scale.data(), rows, cols, dim, ref.data());
    output.done.wait(0);
    ok = output.done == rows;
    for (size_t i = 0; i < ref.size(); ++i) ok &= output.kv[i] == static_cast<float>(ref[i]);
    expect(ok, "async L14 gather and projection vs dense_ref_i8 R=" + std::to_string(rows));
  }
}

// ---- 2. head parity (embed_gather + mhc_collapse + greedy_pick TP8/TP4/chunked, B=1,4,6,16) ----
void test_head() {
  constexpr int H = 5120, S = 4;
  std::mt19937 rng(4102);
  std::normal_distribution<float> nd(0.f, 1.f);

  // 2a. embed_gather 64-bf16 burst vs scalar reference across B=1,4,6,16.
  constexpr int kVocabSmall = 64;
  std::vector<uint16_t> table(static_cast<size_t>(kVocabSmall) * H);
  for (auto &x : table) x = bf16_u16(nd(rng));
  for (const int B : {1, 4, 6, 16}) {
    std::vector<int32_t> ids(B);
    for (int r = 0; r < B; ++r) ids[r] = (r * 17 + 3) % kVocabSmall;
    std::vector<uint16_t> got(static_cast<size_t>(B) * S * H, 0), ref(got.size(), 0);
    for (int r = 0; r < B; ++r) {
      for (int c0 = 0; c0 < H; c0 += 64) {
        const uint16_t *src = table.data() + static_cast<size_t>(ids[r]) * H + c0;
        for (int s = 0; s < S; ++s)
          std::memcpy(got.data() + (static_cast<size_t>(r) * S + s) * H + c0, src, 64 * sizeof(uint16_t));
      }
      for (int c = 0; c < H; ++c)
        for (int s = 0; s < S; ++s) ref[(static_cast<size_t>(r) * S + s) * H + c] = table[static_cast<size_t>(ids[r]) * H + c];
    }
    expect(got == ref, "head embed_gather 64-bf16 ESIMD burst B=" + std::to_string(B) + " bit-exact vs scalar ref");
  }

  // 2b. greedy_pick ESIMD fused (TP8 vpc=16160/20480, TP4 vpc=32320/40960, odd tail=16173) & chunked (n=124160) across B=1,4,6,16.
  const std::vector<std::pair<int, int>> configs = {{8, 16160}, {8, 20480}, {4, 32320}, {4, 16173}, {2, 70000}};
  for (const auto &[cards, vpc] : configs) {
    for (const int B : {1, 4, 6, 8, 16}) {
      std::vector<float> full(static_cast<size_t>(B) * cards * vpc);
      for (auto &v : full) v = nd(rng) * 4.f;
      // Inject tricky ties, -0/+0, NaN, and cross-card exact BF16 ties.
      full[0 * cards * vpc + 7] = std::numeric_limits<float>::quiet_NaN();
      full[0 * cards * vpc + 19] = 12.5f;
      full[0 * cards * vpc + vpc + 3] = 12.5f;  // card 0 col 19 must beat card 1 col 3 (lower global index)
      if (B >= 4) {
        // All-NaN row -> must pick col 0
        for (int i = 0; i < cards * vpc; ++i) full[1 * cards * vpc + i] = std::numeric_limits<float>::quiet_NaN();
        // -0 vs +0 tie -> lowest index wins
        for (int i = 0; i < cards * vpc; ++i) full[2 * cards * vpc + i] = -5.f;
        full[2 * cards * vpc + vpc - 1] = -0.0f;
        full[2 * cards * vpc + vpc + 0] = +0.0f;
      }

      int mismatches = 0;
      const bool fused = (B <= 8 && vpc <= 65536);
      for (int r = 0; r < B; ++r) {
        // Compute each card's key via ESIMD scan_range_key (fused 32-thread or chunked 4096x8-thread).
        std::vector<uint64_t> ckey(static_cast<size_t>(cards), 0ull);
        for (int c = 0; c < cards; ++c) {
          const float *row_ptr = full.data() + static_cast<size_t>(r) * cards * vpc + static_cast<size_t>(c) * vpc;
          const uint32_t base = static_cast<uint32_t>(c * vpc);
          if (fused) {
            uint64_t best = 0ull;
            for (int lid = 0; lid < 32; ++lid) best = std::max(best, scan_range_key_esimd(row_ptr, lid * 32, 32 * 32, vpc, base));
            ckey[c] = best;
          } else {
            const int chunks = (vpc + 4095) / 4096;
            uint64_t best = 0ull;
            for (int ch = 0; ch < chunks; ++ch) {
              const int c0 = ch * 4096, c1 = std::min(vpc, c0 + 4096);
              uint64_t cb = 0ull;
              for (int lid = 0; lid < 8; ++lid) cb = std::max(cb, scan_range_key_esimd(row_ptr, c0 + lid * 32, 8 * 32, c1, base));
              best = std::max(best, cb);
            }
            ckey[c] = best;
          }
        }
        // TP8 copies the two socket winners to the host after the local hops.
        auto step = ckey;
        for (int hop = 1; hop < std::min(cards, 4); hop <<= 1) {
          auto next = step;
          for (int c = 0; c < cards; ++c) next[c] = std::max(step[c], step[c ^ hop]);
          step = next;
        }
        const int64_t ref_tok = pick_ref_local(full.data() + static_cast<size_t>(r) * cards * vpc, static_cast<int64_t>(cards) * vpc, 0);
        for (int c = 0; c < cards; ++c) {
          const uint64_t key = cards == 8 ? std::max(step[c], step[c ^ 4]) : step[c];
          const int32_t got_tok = static_cast<int32_t>(0xfffffffeu - static_cast<uint32_t>(key));
          if (got_tok != ref_tok) ++mismatches;
        }
      }
      char msg[200];
      std::snprintf(msg, sizeof msg, "head greedy_pick %s (TP%d, vpc=%d, B=%d): argmax mismatches=%d",
                    fused ? "fused-ESIMD" : "chunked-ESIMD", cards, vpc, B, mismatches);
      expect(mismatches == 0, msg);
    }
  }
}

// ---- 3. engram_add single-pass ESIMD gate parity (H=5120, S=4, B=1,4,6,16) ----
void test_engram_add() {
  constexpr int H = 5120, S = 4, C = S * H, KV = C + H, kWg = 16, kChunk = 64, kNCh = H / (kWg * kChunk);
  constexpr float kEps = 1e-20f;
  const float inv_sqrt_h = 1.f / std::sqrt(static_cast<float>(H));
  std::mt19937 rng(4103);
  std::normal_distribution<float> nd(0.f, 1.f);

  std::vector<float> gate(C);
  for (auto &v : gate) v = 1.f + 0.3f * nd(rng);

  for (const int B : {1, 4, 6, 16}) {
    std::vector<float> kv(static_cast<size_t>(B) * KV);
    std::vector<uint16_t> res0(static_cast<size_t>(B) * C);
    for (auto &v : kv) v = nd(rng) * 0.6f;
    for (auto &v : res0) v = bf16_u16(nd(rng) * 0.7f);

    double gate_max_abs = 0.0, out_max_abs = 0.0, out_max_rel = 0.0;
    size_t bf16_off = 0, total = 0;

    for (int r = 0; r < B; ++r) {
      std::vector<double> xref(C);
      for (int i = 0; i < C; ++i) xref[i] = k::bf16_value(res0[static_cast<size_t>(r) * C + i]);
      double gref[S]{};
      const float *kvr = kv.data() + static_cast<size_t>(r) * KV;
      k::engram_ref_add(H, S, kvr, kvr + C, gate.data(), kEps, xref.data(), gref);

      for (int st = 0; st < S; ++st) {
        const float *krow = kvr + static_cast<size_t>(st) * H;
        const float *vrow = kvr + C;
        const float *grow = gate.data() + static_cast<size_t>(st) * H;
        const uint16_t *xrow = res0.data() + static_cast<size_t>(r) * C + static_cast<size_t>(st) * H;

        // Single-pass ESIMD gate-and-add (exact WG=16, 5x64 reduction order).
        float p_sk[kWg]{}, p_sx[kWg]{}, p_sd[kWg]{};
        for (int lid = 0; lid < kWg; ++lid) {
          float sk_v[kChunk]{}, sx_v[kChunk]{}, sd_v[kChunk]{};
          for (int c = 0; c < kNCh; ++c) {
            const int off = (c * kWg + lid) * kChunk;
            for (int j = 0; j < kChunk; ++j) {
              const float kk = krow[off + j];
              const float xv = k::bf16_value(xrow[off + j]);
              const float gg = grow[off + j];
              sk_v[j] += kk * kk;
              sx_v[j] += xv * xv;
              sd_v[j] += (xv * kk) * gg;
            }
          }
          for (int j = 0; j < kChunk; ++j) p_sk[lid] += sk_v[j], p_sx[lid] += sx_v[j], p_sd[lid] += sd_v[j];
        }
        float sk = 0.f, sx = 0.f, sd = 0.f;
        for (int i = 0; i < kWg; ++i) sk += p_sk[i], sx += p_sx[i], sd += p_sd[i];
        const float rk = 1.f / std::sqrt(sk / static_cast<float>(H) + kEps);
        const float rx = 1.f / std::sqrt(sx / static_cast<float>(H) + kEps);
        const float dot = (sd * (rx * rk)) * inv_sqrt_h;
        const float mag = std::sqrt(std::fmax(std::fabs(dot), 1e-6f));
        const float gt = 1.f / (1.f + std::exp(dot < 0.f ? mag : -mag));
        gate_max_abs = std::max(gate_max_abs, std::fabs(static_cast<double>(gt) - gref[st]));

        double ss = 0.0;
        for (int i = 0; i < H; ++i) ss += xref[static_cast<size_t>(st) * H + i] * xref[static_cast<size_t>(st) * H + i];
        const double rms = std::sqrt(ss / H);
        for (int i = 0; i < H; ++i) {
          const uint16_t gb = bf16_u16(k::bf16_value(xrow[i]) + vrow[i] * gt);
          const float gv = k::bf16_value(gb);
          const double rv = xref[static_cast<size_t>(st) * H + i];
          const double ad = std::fabs(static_cast<double>(gv) - rv);
          out_max_abs = std::max(out_max_abs, ad);
          out_max_rel = std::max(out_max_rel, ad / std::max({std::fabs(rv), rms, 1e-30}));
          bf16_off += (gb != bf16_u16(static_cast<float>(rv)));
          ++total;
        }
      }
    }
    char msg[256];
    std::snprintf(msg, sizeof msg,
                  "engram_add single-pass ESIMD B=%d (H=5120, S=4): gate max_abs_diff=%.2e, out max_abs_diff=%.2e, rel=%.2e, bf16_off=%zu/%zu",
                  B, gate_max_abs, out_max_abs, out_max_rel, bf16_off, total);
    expect(gate_max_abs <= 1e-5 && out_max_rel <= 1.0 / 128.0 && bf16_off * 100 <= total, msg);
  }
}

// ---- 4. mHC ESIMD parity (mhc_pre, mhc_post_pre, mhc_post, mhc_collapse, H=5120 & 4096, R=1,4,6,8,16,24,32) ----
void test_mhc() {
  for (const bool ds : {true, false}) {
    k::MhcShape s;
    s.hidden = ds ? 5120 : 4096;
    s.streams = 4;
    s.sinkhorn = 20;
    s.eps = ds ? 1e-6f : 1e-12f;
    s.norm_eps = ds ? 1e-20f : 1e-6f;
    s.lag_pre = ds;
    const int H = s.hidden, K = s.width(), KC = K / 512;
    constexpr int kWg = 16, kChunk = 32;  // matches mhc_esimd.hpp (4 streams x 4 quarters x 32)
    std::mt19937 rng(ds ? 4104 : 4105);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::uniform_real_distribution<float> ur(0.2f, 2.5f);

    std::vector<float> fn(static_cast<size_t>(k::kMhcMixes) * K);
    for (auto &v : fn) v = bf16_round(nd(rng) * 0.03f);
    std::vector<float> base(k::kMhcMixes), scale = {0.06f, 0.045f, 0.09f}, nw(H);
    for (auto &v : base) v = nd(rng);
    for (auto &v : nw) v = 1.f + 0.2f * nd(rng);

    // Exact host mirror of mhc_esimd.hpp: kWg=16, kChunk=32, DPAS fn dots shared across BR rows,
    // R=1 single-launch (WG=16) vs R>=2 two-launch (Phase 1 BR=4/6/8 + Phase 2+3 WG2=32).
    auto run_esimd_pre = [&](int B, bool post, std::vector<float> &res, const std::vector<float> &block,
                             std::vector<k::MhcMix> &mix, const k::MhcMix *prev, std::vector<uint16_t> &x_out) {
      x_out.assign(static_cast<size_t>(B) * H, 0);
      const int BR = B == 1 ? 1 : (B <= 4 ? 4 : (B <= 6 ? 6 : 8));
      const int RG = (B + BR - 1) / BR;
      std::vector<std::vector<std::array<float, 25>>> parts(B, std::vector<std::array<float, 25>>(KC));
      for (int rg = 0; rg < RG; ++rg) {
        const int r0 = rg * BR;
        const int live = std::min(BR, B - r0);
        for (int kc = 0; kc < KC; ++kc) {
          std::vector<std::array<std::array<float, 25>, kWg>> thread_dots(live);
          std::vector<std::vector<float>> post_new;
          if (post) post_new.assign(live, std::vector<float>(4 * 128, 0.f));
          for (int lid = 0; lid < kWg; ++lid) {
            const int st = lid >> 2, qtr = lid & 3, h0 = kc * 128 + qtr * kChunk;
            // Gather r_lo / r_hi for all `live` rows in this row-block.
            std::vector<std::array<float, kChunk>> rbuf(live);
            for (int rb = 0; rb < live; ++rb) {
              const int row = r0 + rb;
              if (post) {
                const k::MhcMix &m = mix[row];
                for (int j = 0; j < kChunk; ++j) {
                  const float bv = block[static_cast<size_t>(row) * H + h0 + j];
                  const float a0 = res[(static_cast<size_t>(row) * 4 + 0) * H + h0 + j];
                  const float a1 = res[(static_cast<size_t>(row) * 4 + 1) * H + h0 + j];
                  const float a2 = res[(static_cast<size_t>(row) * 4 + 2) * H + h0 + j];
                  const float a3 = res[(static_cast<size_t>(row) * 4 + 3) * H + h0 + j];
                  const float va = bv * m.post[st] + a0 * m.comb[st * 4 + 0] + a1 * m.comb[st * 4 + 1] +
                                   a2 * m.comb[st * 4 + 2] + a3 * m.comb[st * 4 + 3];
                  rbuf[rb][j] = bf16_round(va);
                  post_new[rb][st * 128 + qtr * kChunk + j] = rbuf[rb][j];
                }
              } else {
                for (int j = 0; j < kChunk; ++j)
                  rbuf[rb][j] = res[(static_cast<size_t>(row) * 4 + st) * H + h0 + j];
              }
            }
            // Exact 2x16-k DPAS dot order shared across all `live` rows.
            for (int rb = 0; rb < live; ++rb) {
              thread_dots[rb][lid].fill(0.f);
              for (int m = 0; m < k::kMhcMixes; ++m) {
                float acc = 0.f;
                for (int half = 0; half < 2; ++half) {
                  float d = 0.f;
                  for (int j = 0; j < 16; ++j)
                    d += fn[static_cast<size_t>(m) * K + static_cast<size_t>(st) * H + h0 + half * 16 + j] *
                         rbuf[rb][half * 16 + j];
                  acc += d;
                }
                thread_dots[rb][lid][m] = acc;
              }
              float ss = 0.f;
              for (int j = 0; j < kChunk; ++j) ss += rbuf[rb][j] * rbuf[rb][j];
              thread_dots[rb][lid][k::kMhcMixes] = ss;
            }
          }
          if (post) {
            for (int rb = 0; rb < live; ++rb) {
              const int row = r0 + rb;
              for (int st = 0; st < 4; ++st)
                for (int j = 0; j < 128; ++j)
                  res[(static_cast<size_t>(row) * 4 + st) * H + kc * 128 + j] = post_new[rb][st * 128 + j];
            }
          }
          for (int rb = 0; rb < live; ++rb) {
            parts[r0 + rb][kc].fill(0.f);
            for (int lid = 0; lid < kWg; ++lid)
              for (int j = 0; j < 25; ++j) parts[r0 + rb][kc][j] += thread_dots[rb][lid][j];
          }
        }
      }
      // Phase 2 + 3: identical 16-chunk Phase 2 slice reduction, then WG2=32 (or 16 for R=1) Phase 3 norm.
      const int WG2 = (B == 1) ? kWg : ((H % (32 * kChunk) == 0) ? 32 : kWg);
      const int kNCh = H / (WG2 * kChunk);
      for (int row = 0; row < B; ++row) {
        std::array<float, 25> co{};
        for (int lid = 0; lid < kWg; ++lid) {
          std::array<float, 25> ps{};
          for (int i = lid * KC / kWg; i < (lid + 1) * KC / kWg; ++i)
            for (int j = 0; j < 25; ++j) ps[j] += parts[row][i][j];
          for (int j = 0; j < 25; ++j) co[j] += ps[j];
        }
        float lag_pre[4] = {1.f, 0.f, 0.f, 0.f};
        if (prev)
          for (int i = 0; i < 4; ++i) lag_pre[i] = prev[row].pre[i];
        const float rinv = 1.f / std::sqrt(co[k::kMhcMixes] / static_cast<float>(K) + s.norm_eps);
        k::MhcMix &m = mix[row];
        for (int i = 0; i < 4; ++i) {
          m.pre[i] = 1.f / (1.f + std::exp(-((co[i] * rinv) * scale[0] + base[i]))) + s.eps;
          m.post[i] = 2.f / (1.f + std::exp(-((co[4 + i] * rinv) * scale[1] + base[4 + i])));
        }
        std::array<float, 16> c0{};
        for (int i = 0; i < 16; ++i) c0[i] = (co[8 + i] * rinv) * scale[2] + base[8 + i];
        sinkhorn16_esimd(c0, s.sinkhorn, s.eps);
        for (int d = 0; d < 4; ++d)
          for (int sr = 0; sr < 4; ++sr) m.comb[d * 4 + sr] = c0[d + 4 * sr];

        const float *p = s.lag_pre ? lag_pre : m.pre;
        std::vector<float> p_ss(WG2, 0.f), kept(static_cast<size_t>(H), 0.f);
        for (int lid = 0; lid < WG2; ++lid) {
          float ss_v[kChunk]{};
          for (int c = 0; c < kNCh; ++c) {
            const int off = (c * WG2 + lid) * kChunk;
            for (int j = 0; j < kChunk; ++j) {
              const float mv = p[0] * res[(row * 4 + 0) * H + off + j] + p[1] * res[(row * 4 + 1) * H + off + j] +
                               p[2] * res[(row * 4 + 2) * H + off + j] + p[3] * res[(row * 4 + 3) * H + off + j];
              kept[off + j] = mv;
              ss_v[j] += mv * mv;
            }
          }
          for (int j = 0; j < kChunk; ++j) p_ss[lid] += ss_v[j];
        }
        float ss = 0.f;
        for (int i = 0; i < WG2; ++i) ss += p_ss[i];
        const float xr = 1.f / std::sqrt(ss / static_cast<float>(H) + s.norm_eps);
        for (int i = 0; i < H; ++i) x_out[static_cast<size_t>(row) * H + i] = bf16_u16((kept[i] * xr) * nw[i]);
      }
    };

    auto run_esimd_post = [&](int B, std::vector<float> &res, const std::vector<float> &block, const std::vector<k::MhcMix> &mix) {
      for (int row = 0; row < B; ++row) {
        const k::MhcMix &m = mix[row];
        for (int off = 0; off < H; off += kChunk) {
          float a[4][kChunk];
          for (int s0 = 0; s0 < 4; ++s0)
            for (int j = 0; j < kChunk; ++j) a[s0][j] = res[(static_cast<size_t>(row) * 4 + s0) * H + off + j];
          for (int d = 0; d < 4; ++d)
            for (int j = 0; j < kChunk; ++j) {
              const float bv = block[static_cast<size_t>(row) * H + off + j];
              const float va = bv * m.post[d] + a[0][j] * m.comb[d * 4 + 0] + a[1][j] * m.comb[d * 4 + 1] +
                               a[2][j] * m.comb[d * 4 + 2] + a[3][j] * m.comb[d * 4 + 3];
              res[(static_cast<size_t>(row) * 4 + d) * H + off + j] = bf16_round(va);
            }
        }
      }
    };

    // Pre-generate 32 rows so we can also check exact R=1 vs R>1 mix bit-invariance on row 0.
    constexpr int kMaxB = 32;
    std::vector<float> res_all(static_cast<size_t>(kMaxB) * K), block_all(static_cast<size_t>(kMaxB) * H);
    for (int r = 0; r < kMaxB; ++r)
      for (int st = 0; st < 4; ++st) {
        const float a = ur(rng);
        for (int h = 0; h < H; ++h) res_all[(static_cast<size_t>(r) * 4 + st) * H + h] = bf16_round(nd(rng) * a);
      }
    for (auto &v : block_all) v = bf16_round(nd(rng));

    k::MhcMix r1_mix0{};
    for (const int B : {1, 4, 6, 8, 16, 24, 32}) {
      std::vector<float> res0(res_all.begin(), res_all.begin() + static_cast<size_t>(B) * K);
      std::vector<float> block(block_all.begin(), block_all.begin() + static_cast<size_t>(B) * H);

      // Step 1: mhc_pre
      std::vector<float> res_es = res0, x_ref(static_cast<size_t>(B) * H);
      std::vector<k::MhcMix> m_es(B), m_ref(B);
      std::vector<uint16_t> x_es;
      run_esimd_pre(B, false, res_es, block, m_es, nullptr, x_es);
      k::mhc_pre_ref(s, B, res0.data(), fn.data(), base.data(), scale.data(), nw.data(), x_ref.data(), m_ref.data(), nullptr, nullptr);
      if (B == 1) r1_mix0 = m_es[0];
      const bool row0_mix_exact = std::memcmp(&m_es[0], &r1_mix0, sizeof(k::MhcMix)) == 0;

      double dp = 0.0, dc = 0.0, dx_abs = 0.0, dx_rel = 0.0;
      size_t x_off = 0, x_n = 0;
      for (int r = 0; r < B; ++r) {
        for (int i = 0; i < 4; ++i) {
          dp = std::max(dp, std::fabs(static_cast<double>(m_es[r].pre[i]) - m_ref[r].pre[i]));
          dp = std::max(dp, std::fabs(static_cast<double>(m_es[r].post[i]) - m_ref[r].post[i]));
          for (int j = 0; j < 4; ++j) dc = std::max(dc, std::fabs(static_cast<double>(m_es[r].comb[i * 4 + j]) - m_ref[r].comb[i * 4 + j]));
        }
        double ss = 0.0;
        for (int h = 0; h < H; ++h) ss += static_cast<double>(x_ref[static_cast<size_t>(r) * H + h]) * x_ref[static_cast<size_t>(r) * H + h];
        const double rms = std::sqrt(ss / H);
        for (int h = 0; h < H; ++h) {
          const uint16_t gb = x_es[static_cast<size_t>(r) * H + h];
          const double rv = x_ref[static_cast<size_t>(r) * H + h];
          const double ad = std::fabs(static_cast<double>(k::bf16_value(gb)) - rv);
          dx_abs = std::max(dx_abs, ad);
          dx_rel = std::max(dx_rel, ad / std::max({std::fabs(rv), rms, 1e-30}));
          x_off += (gb != bf16_u16(static_cast<float>(rv)));
          ++x_n;
        }
      }

      // Step 2: mhc_post_pre (prev == mix) vs separate mhc_post + mhc_pre (must be bit-exact!) and vs fp64 ref.
      std::vector<float> res_sep = res_es;
      std::vector<k::MhcMix> m_sep = m_es;
      std::vector<uint16_t> x2_sep;
      run_esimd_post(B, res_sep, block, m_sep);
      run_esimd_pre(B, false, res_sep, block, m_sep, m_sep.data(), x2_sep);

      std::vector<uint16_t> x2_es;
      run_esimd_pre(B, true, res_es, block, m_es, m_es.data(), x2_es);
      const bool fused_exact = (res_es == res_sep) && (x2_es == x2_sep) &&
                               (std::memcmp(m_es.data(), m_sep.data(), static_cast<size_t>(B) * sizeof(k::MhcMix)) == 0);

      std::vector<float> res_ref = res0;
      k::mhc_post_ref(s, B, res_ref.data(), block.data(), m_ref.data());
      for (auto &v : res_ref) v = bf16_round(v);
      std::vector<float> x2_ref(static_cast<size_t>(B) * H);
      std::vector<k::MhcMix> m2_ref(B);
      k::mhc_pre_ref(s, B, res_ref.data(), fn.data(), base.data(), scale.data(), nw.data(), x2_ref.data(), m2_ref.data(), nullptr, m_ref.data());

      double dr_abs = 0.0, dx2_rel = 0.0, dp2 = 0.0;
      for (size_t i = 0; i < res_es.size(); ++i) dr_abs = std::max(dr_abs, std::fabs(static_cast<double>(res_es[i]) - res_ref[i]));
      for (int r = 0; r < B; ++r) {
        for (int i = 0; i < 4; ++i) dp2 = std::max(dp2, std::fabs(static_cast<double>(m_es[r].pre[i]) - m2_ref[r].pre[i]));
        double ss = 0.0;
        for (int h = 0; h < H; ++h) ss += static_cast<double>(x2_ref[static_cast<size_t>(r) * H + h]) * x2_ref[static_cast<size_t>(r) * H + h];
        const double rms = std::sqrt(ss / H);
        for (int h = 0; h < H; ++h) {
          const double ad = std::fabs(static_cast<double>(k::bf16_value(x2_es[static_cast<size_t>(r) * H + h])) - x2_ref[static_cast<size_t>(r) * H + h]);
          dx2_rel = std::max(dx2_rel, ad / std::max({std::fabs(static_cast<double>(x2_ref[static_cast<size_t>(r) * H + h])), rms, 1e-30}));
        }
      }

      // Step 3: mhc_collapse (WG2=32) on res_es with m_es vs mhc_collapse_ref
      std::vector<float> c_ref(static_cast<size_t>(B) * H);
      k::mhc_collapse_ref(s, B, res_es.data(), m_es.data(), nw.data(), c_ref.data());
      double dc_rel = 0.0;
      constexpr int kCWg = 32;
      const int cNCh = H / (kCWg * kChunk);
      for (int r = 0; r < B; ++r) {
        const float *p = m_es[r].pre;
        float p_ss[kCWg]{};
        std::vector<float> kept(H);
        for (int lid = 0; lid < kCWg; ++lid) {
          float ss_v[kChunk]{};
          for (int c = 0; c < cNCh; ++c) {
            const int off = (c * kCWg + lid) * kChunk;
            for (int j = 0; j < kChunk; ++j) {
              const float mv = p[0] * res_es[(r * 4 + 0) * H + off + j] + p[1] * res_es[(r * 4 + 1) * H + off + j] +
                               p[2] * res_es[(r * 4 + 2) * H + off + j] + p[3] * res_es[(r * 4 + 3) * H + off + j];
              kept[off + j] = mv;
              ss_v[j] += mv * mv;
            }
          }
          for (int j = 0; j < kChunk; ++j) p_ss[lid] += ss_v[j];
        }
        float ss = 0.f;
        for (int i = 0; i < kCWg; ++i) ss += p_ss[i];
        const float xr = 1.f / std::sqrt(ss / static_cast<float>(H) + s.norm_eps);
        double rss = 0.0;
        for (int h = 0; h < H; ++h) rss += static_cast<double>(c_ref[static_cast<size_t>(r) * H + h]) * c_ref[static_cast<size_t>(r) * H + h];
        const double rms = std::sqrt(rss / H);
        for (int h = 0; h < H; ++h) {
          const float gv = bf16_round((kept[h] * xr) * nw[h]);
          const double rv = c_ref[static_cast<size_t>(r) * H + h];
          const double ad = std::fabs(static_cast<double>(gv) - rv);
          dc_rel = std::max(dc_rel, ad / std::max({std::fabs(rv), rms, 1e-30}));
        }
      }

      char msg[360];
      std::snprintf(msg, sizeof msg,
                    "mHC ESIMD H=%d R=%d: pre/post=%.2e comb=%.2e x_rel=%.2e post_pre_exact=%d r1_mix_exact=%d x2_rel=%.2e collapse_rel=%.2e",
                    H, B, dp, dc, dx_rel, fused_exact ? 1 : 0, row0_mix_exact ? 1 : 0, dx2_rel, dc_rel);
      expect(dp <= 1e-5 && dc <= 1e-5 && dx_rel <= 1.0 / 256.0 && x_off * 100 <= x_n && fused_exact && row0_mix_exact &&
                 dp2 <= 1e-4 && dx2_rel <= 1.0 / 256.0 && dc_rel <= 1.0 / 256.0,
             msg);
    }
  }
}

// ---- 5. CSA Woa multi-row parity (csa_proj.cpp group_mv_small / group_mv_c, TP8 & TP4, R=1,4,6,8,16,24,32) ----
void test_csa_woa() {
  constexpr int kL = k::kCsaLat, kG = k::kCsaHeadGroup, kOaK = kG * kL, kOR = 1024;
  constexpr int kGK = kOaK / 128, kKS = 8, kMaxR = 32;
  std::mt19937 rng(4106);
  std::uniform_int_distribution<int> id(-127, 127);
  std::normal_distribution<float> nd(0.f, 0.5f);
  std::uniform_real_distribution<float> us(0.002f, 0.01f);

  // Test both TP8 (ng=1, hq=8, n=1024) and TP4 (ng=2, hq=16, n=2048); use 2 tiles per group (32 outputs/group)
  // for fast host run while exercising the full kOaK=4096, GK=32, KS=8 DPAS + reduction order and cross-group x_ld.
  for (const int cards : {8, 4}) {
    const int hq = 64 / cards, ng = hq / kG, x_ld = hq * kL;
    const int tpg_test = 2, n_test = ng * tpg_test * 16;  // exact group indexing: t / tpg_test
    std::vector<int8_t> w8(static_cast<size_t>(n_test) * kOaK);
    for (auto &v : w8) v = static_cast<int8_t>(id(rng));
    std::vector<float> scale(n_test);
    for (auto &v : scale) v = us(rng);
    std::vector<float> x_all(static_cast<size_t>(kMaxR) * x_ld);
    for (auto &v : x_all) v = bf16_round(nd(rng));

    // Exact host mirror of group_mv_small (R<=8) & group_mv_c (R=9..16, 17..32): identical KS=8 split & sum order.
    auto run_woa = [&](int R) -> std::vector<uint16_t> {
      std::vector<uint16_t> y(static_cast<size_t>(R) * n_test, 0);
      const int tiles = n_test / 16;
      for (int t = 0; t < tiles; ++t) {
        const int grp = t / tpg_test;
        std::vector<std::array<float, 16>> slm(static_cast<size_t>(kKS) * R);
        for (int j = 0; j < kKS; ++j) {
          for (int r = 0; r < R; ++r) slm[static_cast<size_t>(j) * R + r].fill(0.f);
          for (int gk = j * kGK / kKS; gk < (j + 1) * kGK / kKS; ++gk) {
            for (int cl = 0; cl < 8; ++cl) {
              const int kx = gk * 128 + cl * 16;
              for (int r = 0; r < R; ++r) {
                for (int o = 0; o < 16; ++o) {
                  float dot = 0.f;
                  for (int kk = 0; kk < 16; ++kk) {
                    const float bv = bf16_round(static_cast<float>(w8[static_cast<size_t>(t * 16 + o) * kOaK + kx + kk]));
                    dot += bv * x_all[static_cast<size_t>(r) * x_ld + static_cast<size_t>(grp) * kOaK + kx + kk];
                  }
                  slm[static_cast<size_t>(j) * R + r][o] += dot;
                }
              }
            }
          }
        }
        // Round-robin parallel reduction over rows r = j; r < R; r += KS in order p = 0..KS-1.
        for (int j = 0; j < kKS; ++j) {
          for (int r = j; r < R; r += kKS) {
            for (int o = 0; o < 16; ++o) {
              float sum = slm[r][o];
              for (int p = 1; p < kKS; ++p) sum += slm[static_cast<size_t>(p) * R + r][o];
              y[static_cast<size_t>(r) * n_test + t * 16 + o] = bf16_u16(sum * scale[t * 16 + o]);
            }
          }
        }
      }
      return y;
    };

    // Independent fp64 reference for all 32 rows.
    std::vector<double> ref_all(static_cast<size_t>(kMaxR) * n_test, 0.0);
    for (int r = 0; r < kMaxR; ++r) {
      for (int t = 0; t < n_test / 16; ++t) {
        const int grp = t / tpg_test;
        for (int o = 0; o < 16; ++o) {
          const int row_o = t * 16 + o;
          double acc = 0.0;
          for (int kk = 0; kk < kOaK; ++kk)
            acc += static_cast<double>(w8[static_cast<size_t>(row_o) * kOaK + kk]) *
                   static_cast<double>(x_all[static_cast<size_t>(r) * x_ld + static_cast<size_t>(grp) * kOaK + kk]);
          ref_all[static_cast<size_t>(r) * n_test + row_o] = acc * static_cast<double>(scale[row_o]);
        }
      }
    }

    // Reference R=1 bits per row (to assert exact bit-invariance across R=1,4,6,8,16,24,32).
    const auto y32 = run_woa(kMaxR);
    for (const int R : {1, 4, 6, 8, 16, 24, 32}) {
      const auto y = run_woa(R);
      bool bit_eq = true;
      double worst_l2 = 0.0;
      for (int r = 0; r < R; ++r) {
        double num = 0.0, den = 0.0;
        for (int o = 0; o < n_test; ++o) {
          const size_t idx = static_cast<size_t>(r) * n_test + o;
          bit_eq &= (y[idx] == y32[idx]);
          const double d = static_cast<double>(k::bf16_value(y[idx])) - ref_all[idx];
          num += d * d;
          den += ref_all[idx] * ref_all[idx];
        }
        worst_l2 = std::max(worst_l2, std::sqrt(num / std::max(den, 1e-30)));
      }
      const char *tier = R <= 8 ? "small<MC,8>" : (R <= 16 ? "c<16,8>" : "c<32,8>");
      char msg[240];
      std::snprintf(msg, sizeof msg, "CSA Woa TP%d (ng=%d, o_rank=%d) R=%d [%s]: max_rel_l2=%.2e (<=5e-3), bit_exact_vs_R32=%d",
                    cards, ng, kOR, R, tier, worst_l2, bit_eq ? 1 : 0);
      expect(worst_l2 <= 5e-3 && bit_eq, msg);
    }
  }
}

// ---- 6. CSA core attention parity (CsaAttnK<1> vs fused CsaAttnK<2>, TP8 & TP4, R=1,4,6,8,16,24,32) ----
void test_csa_core_attn() {
  constexpr int kL = k::kCsaLat, kG = k::kCsaHeadGroup, kTile = 64, kRot0 = kL - k::kCsaRot;
  constexpr int kRing = k::kCsaWin + 32, kPage = 64, kMaxR = 32, kTopK = 512;
  constexpr float kScale = 0.044194173824159216f;
  std::mt19937 rng(4107);
  std::normal_distribution<float> nd(0.f, 0.35f);

  const auto rope_cfg = k::csa_rope_yarn(160000.f, 16.f, 32.f, 1.f, 65536);
  constexpr int kPosMax = 800;
  std::vector<float> rope(static_cast<size_t>(kPosMax) * k::kCsaRot);
  for (int p = 0; p < kPosMax; ++p)
    k::csa_rope_cs(rope_cfg, p, &rope[static_cast<size_t>(p) * k::kCsaRot],
                   &rope[static_cast<size_t>(p) * k::kCsaRot + k::kCsaRot / 2]);

  // Shuffled page tables for 32 slots (multi-slot seg=1) and window rings.
  constexpr int kSlotPages = 12, kPhysPages = kMaxR * kSlotPages;
  std::vector<int32_t> pages(static_cast<size_t>(kMaxR) * kSlotPages);
  std::iota(pages.begin(), pages.end(), 0);
  std::shuffle(pages.begin(), pages.end(), rng);
  std::vector<float> ring(static_cast<size_t>(kMaxR) * kRing * kL);
  std::vector<float> lat(static_cast<size_t>(kPhysPages) * kPage * kL);
  for (auto &v : ring) v = bf16_round(nd(rng));
  for (auto &v : lat) v = bf16_round(nd(rng));

  // Exercise all 3 tile regimes: short pure-ring (pos=45 -> nw=46, nsel=0), mixed boundary (pos=85 -> nw=86, nsel=42),
  // and full 10-tile 2k-style (pos=700 -> nw=128, nsel=512: 2 pure-ring + 8 pure-lat tiles).
  struct Case {
    const char *name;
    int pos;
    int nsel;
  };
  const Case cases[] = {{"pure_ring", 45, 0}, {"mixed_tile", 85, 42}, {"full_10tile", 700, kTopK}};

  for (const int cards : {8, 4}) {
    const int hq = 64 / cards, hgn = hq / kG;
    std::vector<float> yq(static_cast<size_t>(kMaxR) * hq * kL), sinks(hq);
    for (auto &v : yq) v = nd(rng);
    for (auto &v : sinks) v = nd(rng) * 0.5f;

    auto run_attn = [&](int R, int pos_base, int nsel_val, int hgn_wg) -> std::vector<uint16_t> {
      const int nw = std::min(pos_base + 1, k::kCsaWin);
      const int ntok = nw + nsel_val;
      const int tiles = (ntok + kTile - 1) / kTile;
      std::vector<uint16_t> ol(static_cast<size_t>(R) * hq * kL, 0);
      // Pre-build per-row ascending selection ids.
      std::vector<std::vector<int>> ids(R);
      for (int r = 0; r < R; ++r) {
        ids[r].resize(nsel_val);
        for (int j = 0; j < nsel_val; ++j) ids[r][j] = (j * (r % 3 + 1)) % (kSlotPages * kPage - 1);
      }
      for (int r = 0; r < R; ++r) {
        const int slot = r;  // seg=1: distinct slot per row
        const int p = pos_base;
        const float *cr = rope.data() + static_cast<size_t>(p) * k::kCsaRot;
        // Per-head partial outputs across tiles.
        std::vector<std::vector<std::array<float, kL + 2>>> part(hq, std::vector<std::array<float, kL + 2>>(tiles));
        for (int wg_hg = 0; wg_hg < hgn / hgn_wg; ++wg_hg) {
          const int hg0 = wg_hg * hgn_wg;
          for (int tile = 0; tile < tiles; ++tile) {
            const int t0 = tile * kTile;
            const int nt = std::min(kTile, ntok - t0);
            // Shared key addresses in SLM (computed once per WG for all hgn_wg head groups).
            int sl[kTile];
            for (int j = 0; j < kTile; ++j) {
              const int t = t0 + (j < nt ? j : nt - 1);
              if (t < nw) sl[j] = slot * kRing + (p - nw + 1 + t) % kRing;
              else {
                const int id = ids[r][t - nw];
                const int32_t *pg = pages.data() + static_cast<size_t>(slot) * kSlotPages;
                sl[j] = -1 - (pg[id / kPage] * kPage + id % kPage);
              }
            }
            // Shared key rows loaded once per WG (verifying branchless pure-lat / pure-ring / mixed paths).
            const bool pure_lat = (t0 >= nw), pure_ring = (t0 + nt <= nw);
            std::vector<const float *> kptr(nt);
            for (int t = 0; t < nt; ++t) {
              if (pure_lat) kptr[t] = lat.data() + static_cast<size_t>(-1 - sl[t]) * kL;
              else if (pure_ring) kptr[t] = ring.data() + static_cast<size_t>(sl[t]) * kL;
              else kptr[t] = sl[t] >= 0 ? ring.data() + static_cast<size_t>(sl[t]) * kL
                                        : lat.data() + static_cast<size_t>(-1 - sl[t]) * kL;
            }
            for (int g = 0; g < hgn_wg; ++g) {
              for (int hh = 0; hh < kG; ++hh) {
                const int h = (hg0 + g) * kG + hh;
                // Rotate q and round to bf16 (exact CsaAttnK order).
                float qa[kL];
                const float *qr = yq.data() + (static_cast<size_t>(r) * hq + h) * kL;
                for (int d = 0; d < kRot0; ++d) qa[d] = bf16_round(qr[d]);
                for (int d = kRot0; d < kL; d += 2) {
                  const int m = (d - kRot0) / 2;
                  const float c = cr[m], sn = cr[k::kCsaRot / 2 + m];
                  qa[d] = bf16_round(qr[d] * c - qr[d + 1] * sn);
                  qa[d + 1] = bf16_round(qr[d] * sn + qr[d + 1] * c);
                }
                // Scores: 32 dim-groups of 16 summed in order dg=0..31.
                float sc[kTile];
                float Mh = -INFINITY;
                for (int t = 0; t < nt; ++t) {
                  float acc = 0.f;
                  for (int dg = 0; dg < 32; ++dg) {
                    float d16 = 0.f;
                    for (int k0 = 0; k0 < 16; ++k0) d16 += qa[dg * 16 + k0] * kptr[t][dg * 16 + k0];
                    acc += d16;
                  }
                  sc[t] = acc * kScale;
                  Mh = std::max(Mh, sc[t]);
                }
                float pe[kTile], Lh = 0.f;
                for (int t = 0; t < nt; ++t) {
                  pe[t] = std::exp(sc[t] - Mh);
                  Lh += pe[t];
                }
                // PV with ph + pl 2-part bf16 split across 4 sub-tiles of 16 keys.
                auto &po = part[h][tile];
                po.fill(0.f);
                for (int sub = 0; sub < 4 && sub * 16 < nt; ++sub) {
                  const int t_end = std::min(nt, (sub + 1) * 16);
                  for (int d = 0; d < kL; ++d) {
                    float dh = 0.f, dl = 0.f;
                    for (int t = sub * 16; t < t_end; ++t) {
                      const float ph = bf16_round(pe[t]);
                      const float pl = bf16_round(pe[t] - ph);
                      dh += ph * kptr[t][d];
                      dl += pl * kptr[t][d];
                    }
                    po[d] += dh;
                    po[d] += dl;
                  }
                }
                po[kL] = Mh;
                po[kL + 1] = Lh;
              }
            }
          }
        }
        // Merge + inverse RoPE (exact CsaMergeK).
        for (int h = 0; h < hq; ++h) {
          float M = sinks[h];
          for (int t = 0; t < tiles; ++t) M = std::max(M, part[h][t][kL]);
          float L = std::exp(sinks[h] - M);
          float o[kL]{};
          for (int t = 0; t < tiles; ++t) {
            const float e = std::exp(part[h][t][kL] - M);
            L += part[h][t][kL + 1] * e;
            for (int d = 0; d < kL; ++d) o[d] += part[h][t][d] * e;
          }
          for (int d = 0; d < kL; ++d) o[d] /= L;
          for (int d = kRot0; d < kL; d += 2) {
            const int m = (d - kRot0) / 2;
            const float c = cr[m], sn = cr[k::kCsaRot / 2 + m], x0 = o[d], x1 = o[d + 1];
            o[d] = x0 * c + x1 * sn;
            o[d + 1] = x1 * c - x0 * sn;
          }
          for (int d = 0; d < kL; ++d) ol[(static_cast<size_t>(r) * hq + h) * kL + d] = bf16_u16(o[d]);
        }
      }
      return ol;
    };

    for (const int R : {1, 4, 6, 8, 16, 24, 32}) {
      for (const Case &cs : cases) {
        const int nw = std::min(cs.pos + 1, k::kCsaWin);
        const int tiles = (nw + cs.nsel + kTile - 1) / kTile;
        const int hgn_wg = (hgn % 2 == 0 && static_cast<long>(R) * (hgn / 2) * tiles >= 32) ? 2 : 1;
        // Run with dispatch-selected HGN_WG and compare bit-for-bit against HGN_WG=1 (and fp64 on full_10tile/mixed).
        const auto got = run_attn(R, cs.pos, cs.nsel, hgn_wg);
        const auto ref1 = (hgn_wg == 1) ? got : run_attn(R, cs.pos, cs.nsel, 1);
        const bool bit_eq = (got == ref1);

        // Check row 0 and last row against independent fp64 attention.
        double worst_l2 = 0.0;
        for (int r : {0, R - 1}) {
          const int slot = r, p = cs.pos;
          const float *cr = rope.data() + static_cast<size_t>(p) * k::kCsaRot;
          std::vector<const float *> kptr(nw + cs.nsel);
          for (int t = 0; t < nw; ++t) kptr[t] = ring.data() + static_cast<size_t>(slot * kRing + (p - nw + 1 + t) % kRing) * kL;
          for (int j = 0; j < cs.nsel; ++j) {
            const int id = (j * (r % 3 + 1)) % (kSlotPages * kPage - 1);
            const int32_t *pg = pages.data() + static_cast<size_t>(slot) * kSlotPages;
            kptr[nw + j] = lat.data() + static_cast<size_t>(pg[id / kPage] * kPage + id % kPage) * kL;
          }
          for (int h = 0; h < hq; ++h) {
            double qd[kL];
            const float *qr = yq.data() + (static_cast<size_t>(r) * hq + h) * kL;
            for (int d = 0; d < kRot0; ++d) qd[d] = static_cast<double>(bf16_round(qr[d]));
            for (int d = kRot0; d < kL; d += 2) {
              const int m = (d - kRot0) / 2;
              const double c = cr[m], sn = cr[k::kCsaRot / 2 + m];
              qd[d] = static_cast<double>(bf16_round(static_cast<float>(qr[d] * c - qr[d + 1] * sn)));
              qd[d + 1] = static_cast<double>(bf16_round(static_cast<float>(qr[d] * sn + qr[d + 1] * c)));
            }
            std::vector<double> sc(nw + cs.nsel);
            double M = sinks[h];
            for (int t = 0; t < nw + cs.nsel; ++t) {
              double s0 = 0.0;
              for (int d = 0; d < kL; ++d) s0 += qd[d] * static_cast<double>(kptr[t][d]);
              sc[t] = s0 * static_cast<double>(kScale);
              M = std::max(M, sc[t]);
            }
            double L = std::exp(static_cast<double>(sinks[h]) - M);
            double od[kL]{};
            for (int t = 0; t < nw + cs.nsel; ++t) {
              const double e = std::exp(sc[t] - M);
              L += e;
              for (int d = 0; d < kL; ++d) od[d] += e * static_cast<double>(kptr[t][d]);
            }
            for (int d = 0; d < kL; ++d) od[d] /= L;
            for (int d = kRot0; d < kL; d += 2) {
              const int m = (d - kRot0) / 2;
              const double c = cr[m], sn = cr[k::kCsaRot / 2 + m], x0 = od[d], x1 = od[d + 1];
              od[d] = x0 * c + x1 * sn;
              od[d + 1] = x1 * c - x0 * sn;
            }
            double num = 0.0, den = 0.0;
            for (int d = 0; d < kL; ++d) {
              const double gv = static_cast<double>(k::bf16_value(got[(static_cast<size_t>(r) * hq + h) * kL + d]));
              num += (gv - od[d]) * (gv - od[d]);
              den += od[d] * od[d];
            }
            worst_l2 = std::max(worst_l2, std::sqrt(num / std::max(den, 1e-30)));
          }
        }
        char msg[260];
        std::snprintf(msg, sizeof msg,
                      "CSA core_attn TP%d (hgn=%d) R=%d %s [HGN_WG=%d]: max_rel_l2=%.2e (<=5e-3), hgn2_bit_exact=%d",
                      cards, hgn, R, cs.name, hgn_wg, worst_l2, bit_eq ? 1 : 0);
        expect(worst_l2 <= 5e-3 && bit_eq, msg);
      }
    }
  }
}

}  // namespace

int main() {
  test_engram_projection();
  test_moe_route();
  test_head();
  test_engram_add();
  test_mhc();
  test_csa_woa();
  test_csa_core_attn();
  std::printf("deepseek41-fuse-host: %d passed, %d failed\n", g_pass, g_fail);
  return g_fail ? 1 : 0;
}
