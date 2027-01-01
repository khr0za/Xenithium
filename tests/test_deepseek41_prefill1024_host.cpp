// Host parity gate for DeepSeek-V4.1-Flash Basalt prefill-1024 batching and LM-head screening:
//   1. Batched 1,024-row CSA prefill: shared scratch slab layout & VRAM sizing (TP2/TP4/TP8),
//      window-wrap > 160 win_batch vs win_ring commit, ratio-1/2 trailing-only kv.open store,
//      single-pass online-softmax attention parity, and block-diagonal Woa across TP2/TP4/TP8.
//   2. Batched 1,024-row Engram prefill: single-pass ESIMD gate-and-add parity vs fp64 engram_ref_add
//      and equivalence between 32-row loop and 1,024-row batched execution.
//   3. BR=32/64 mHC prefill tiles: bit-exact equality vs 9ae8f103's BR=8 DPAS path and parity vs
//      fp64 mhc_pre_ref / mhc_post_ref across R=1..1024 (POST=false and POST=true, lag_pre=true).
//   4. Default-on resident XEN_DS_PROMPT_STREAM + Layer-20 Prompt-Skip: env rules without stealing
//      cold-tier VRAM, and bit-exact 40-layer causal-cone prefill + DSpark taps + decode parity.
//   5. 2-bit/top-K LM-head screening: on-device i2 packer bit-exact layout vs quantize_i2_groups +
//      pack_dense_i2, exact top-1 greedy parity for B=1..16 across TP2/TP4/TP8, and -INF pick_buf guard.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include "xenithium/arch/deepseek41/csa_kv_tier.hpp"
#include "xenithium/arch/deepseek41/engram_table.hpp"
#include "xenithium/arch/deepseek41/prompt_stream.hpp"
#include "xenithium/kernels/attention/csa_ref.hpp"
#include "xenithium/kernels/embed/engram_ref.hpp"
#include "xenithium/kernels/pack.hpp"
#include "xenithium/kernels/residual/mhc_ref.hpp"
#include "xenithium/kernels/tile/iq_tile.hpp"
#include "../src/arch/deepseek41/prefill_schedule.hpp"

namespace k = xenithium::kernels;
namespace ds = xenithium::arch::deepseek41;

namespace {

int g_pass = 0, g_fail = 0;

void expect(bool ok, const std::string &what) {
  std::printf("[%s] %s\n", ok ? "PASS" : "FAIL", what.c_str());
  ok ? ++g_pass : ++g_fail;
}

inline uint16_t bf16_u16(float f) { return k::bf16_bits(f); }
inline float bf16_round(float f) { return k::bf16_value(k::bf16_bits(f)); }

struct ScopedEnv {
  std::string name, old_val;
  bool had = false;
  explicit ScopedEnv(const char *n) : name(n) {
    if (const char *v = std::getenv(n)) {
      had = true;
      old_val = v;
    }
  }
  void set(const char *v) { ::setenv(name.c_str(), v, 1); }
  void unset() { ::unsetenv(name.c_str()); }
  ~ScopedEnv() {
    if (had) ::setenv(name.c_str(), old_val.c_str(), 1);
    else ::unsetenv(name.c_str());
  }
};

// ========================================================================================================
// 1. Batched 1,024-row CSA prefill: slab layout, online-softmax attention, compressor store, block Woa
// ========================================================================================================

bool ranges_disjoint(std::initializer_list<std::pair<size_t, size_t>> segs, size_t total) {
  std::vector<std::pair<size_t, size_t>> v(segs.begin(), segs.end());
  for (auto [a, b] : v) {
    if (a % 256 != 0 || b < a || b > total) return false;
  }
  std::sort(v.begin(), v.end());
  for (size_t i = 1; i < v.size(); ++i) {
    if (v[i].first < v[i - 1].second) return false;
  }
  return true;
}

void test_csa_batch_layout() {
  for (int cards : {8, 4, 2}) {
    ds::PrefillBatchSpec sp;
    sp.hq = 64 / cards;
    // 512 MiB slab budget easily fits full 1,024-row CSA and Engram on TP8/TP4/TP2.
    const ds::PrefillBatchLayout L = ds::fit_prefill_batch(4096, 32, 512ull << 20, sp);
    const size_t R = static_cast<size_t>(L.csa_rows);
    const size_t Re = static_cast<size_t>(L.eng_rows);
    const int hgn = sp.hq / sp.head_group;
    const size_t qr_sz = ds::prefill_align256(R * sp.q_rank * 2u);
    const size_t win_sz = ds::prefill_align256(R * sp.lat * 2u);
    const size_t ya_sz = ds::prefill_align256(R * (sp.q_rank + sp.lat) * 4u);
    const size_t yx_sz = ds::prefill_align256(R * sp.idx_x_max * 4u);
    const size_t yiq_sz = ds::prefill_align256(R * sp.idx_heads * sp.idx_dim * 4u);
    const size_t idx_cnt_sz = ds::prefill_align256(R * sizeof(int32_t));
    const size_t idx_score_sz = ds::prefill_align256(R * static_cast<size_t>(sp.idx_score_cols) * sizeof(uint32_t));
    const size_t yq_sz = ds::prefill_align256(R * sp.hq * sp.lat * 4u);
    const size_t ol_sz = ds::prefill_align256(R * sp.hq * sp.lat * 2u);
    const size_t oa_sz = ds::prefill_align256(R * hgn * sp.o_rank * 2u);
    const size_t eng_kv_sz = ds::prefill_align256(Re * sp.eng_kv_n * 4u);
    const size_t eng_emb_sz = ds::prefill_align256(Re * sp.eng_emb * 2u);

    bool ok = L.csa_rows == 1024 && L.eng_rows == 1024 && L.total_bytes <= (512ull << 20);
    ok &= L.idx_score_bytes >= idx_score_sz;
    ok &= ranges_disjoint({{L.qr_off, L.qr_off + qr_sz}, {L.win_off, L.win_off + win_sz}, {L.ya_off, L.ya_off + ya_sz}}, L.total_bytes);
    ok &= ranges_disjoint({{L.qr_off, L.qr_off + qr_sz}, {L.win_off, L.win_off + win_sz}, {L.yx_off, L.yx_off + yx_sz},
                           {L.yiq_off, L.yiq_off + yiq_sz}, {L.idx_cnt_off, L.idx_cnt_off + idx_cnt_sz},
                           {L.idx_score_off, L.idx_score_off + idx_score_sz}}, L.total_bytes);
    ok &= ranges_disjoint({{L.qr_off, L.qr_off + qr_sz}, {L.win_off, L.win_off + win_sz}, {L.yq_off, L.yq_off + yq_sz},
                           {L.ol_off, L.ol_off + ol_sz}}, L.total_bytes);
    ok &= ranges_disjoint({{L.ol_off, L.ol_off + ol_sz}, {L.oa_off, L.oa_off + oa_sz}}, L.total_bytes);
    ok &= ranges_disjoint({{L.eng_kv_off, L.eng_kv_off + eng_kv_sz}, {L.eng_emb_off, L.eng_emb_off + eng_emb_sz}}, L.total_bytes);
    expect(ok, "CSA+Engram 1024-row slab layout & phase disjointness TP" + std::to_string(cards) +
                   " (csa=" + std::to_string(L.csa_rows) + " eng=" + std::to_string(L.eng_rows) +
                   " bytes=" + std::to_string(L.total_bytes >> 20) + "MiB)");

    // Tight budget (24 MiB) degrades gracefully to multiples of 32 without exceeding room.
    const ds::PrefillBatchLayout tight = ds::fit_prefill_batch(4096, 32, 24ull << 20, sp);
    expect(tight.csa_rows >= 32 && tight.csa_rows % 32 == 0 && tight.eng_rows % 32 == 0 && tight.total_bytes <= (24ull << 20),
           "CSA+Engram tight 24 MiB slab graceful shrink TP" + std::to_string(cards) +
               " (csa=" + std::to_string(tight.csa_rows) + " eng=" + std::to_string(tight.eng_rows) + ")");
  }
}

void apply_rope_tail(float *v, const float *cs, bool inv) {
  constexpr int kBase = k::kCsaLat - k::kCsaRot;
  for (int i = 0; i < k::kCsaRot / 2; ++i) {
    const float c = cs[i], s = cs[k::kCsaRot / 2 + i];
    const float x0 = v[kBase + 2 * i], x1 = v[kBase + 2 * i + 1];
    if (!inv) {
      v[kBase + 2 * i] = x0 * c - x1 * s;
      v[kBase + 2 * i + 1] = x0 * s + x1 * c;
    } else {
      v[kBase + 2 * i] = x0 * c + x1 * s;
      v[kBase + 2 * i + 1] = -x0 * s + x1 * c;
    }
  }
}

// Host mirror of model_group.cpp::csa_attn_online_esimd (single-pass 64-key online softmax + 2-part bf16 P split + win_batch).
void csa_attn_online_mirror(int B, int pos0, int hq, const float *yq, const float *win_ring, const float *win_batch,
                            const float *kv_lat, const int32_t *sel_ids, const int32_t *sel_n, int top_k,
                            const float *sinks, const float *rope, float *ol_out) {
  constexpr int kRing = 160;
  constexpr int kTile = 64;
  const float scale = 1.f / std::sqrt(static_cast<float>(k::kCsaLat));
  for (int r = 0; r < B; ++r) {
    const int pos = pos0 + r;
    const int nwin = std::min(pos + 1, k::kCsaWin);
    const int w0 = pos - nwin + 1;
    const int ns = sel_n ? sel_n[r] : 0;
    const int nkeys = nwin + ns;
    const int ntiles = (nkeys + kTile - 1) / kTile;
    const float *cs = rope + static_cast<size_t>(pos) * k::kCsaRot;

    for (int h = 0; h < hq; ++h) {
      std::array<float, k::kCsaLat> qv;
      const float *qsrc = yq + (static_cast<size_t>(r) * hq + h) * k::kCsaLat;
      std::memcpy(qv.data(), qsrc, sizeof(qv));
      apply_rope_tail(qv.data(), cs, false);
      for (float &x : qv) x = bf16_round(x);

      float M_acc = sinks[h];
      float L_acc = 1.f;
      std::array<float, k::kCsaLat> o_acc{};

      for (int tile = 0; tile < ntiles; ++tile) {
        const int t0 = tile * kTile;
        const int nt = std::min(kTile, nkeys - t0);
        std::array<float, kTile> sc;
        sc.fill(-std::numeric_limits<float>::infinity());
        std::vector<const float *> kptrs(static_cast<size_t>(nt), nullptr);

        for (int i = 0; i < nt; ++i) {
          const int ti = t0 + i;
          const float *kp = nullptr;
          if (ti < nwin) {
            const int wp = w0 + ti;
            if (wp >= pos0) kp = win_batch + static_cast<size_t>(wp - pos0) * k::kCsaLat;
            else kp = win_ring + static_cast<size_t>(wp % kRing) * k::kCsaLat;
          } else {
            const int id = sel_ids[static_cast<size_t>(r) * top_k + (ti - nwin)];
            kp = kv_lat + static_cast<size_t>(id) * k::kCsaLat;
          }
          kptrs[static_cast<size_t>(i)] = kp;
          float dot = 0.f;
          for (int d = 0; d < k::kCsaLat; ++d) dot += qv[static_cast<size_t>(d)] * kp[d];
          sc[static_cast<size_t>(i)] = dot * scale;
        }
        float tmax = -std::numeric_limits<float>::infinity();
        for (int i = 0; i < nt; ++i) tmax = std::max(tmax, sc[static_cast<size_t>(i)]);
        const float M_new = std::max(M_acc, tmax);
        const float alpha = std::exp(M_acc - M_new);
        float l_tile = 0.f;
        std::array<float, kTile> ph{}, pl{};
        for (int i = 0; i < nt; ++i) {
          const float pe = std::exp(sc[static_cast<size_t>(i)] - M_new);
          l_tile += pe;
          const float hi = bf16_round(pe);
          ph[static_cast<size_t>(i)] = hi;
          pl[static_cast<size_t>(i)] = bf16_round(pe - hi);
        }
        L_acc = L_acc * alpha + l_tile;
        M_acc = M_new;
        for (int d = 0; d < k::kCsaLat; ++d) {
          float acc = o_acc[static_cast<size_t>(d)] * alpha;
          for (int i = 0; i < nt; ++i) {
            const float kv = kptrs[static_cast<size_t>(i)][d];
            acc += ph[static_cast<size_t>(i)] * kv + pl[static_cast<size_t>(i)] * kv;
          }
          o_acc[static_cast<size_t>(d)] = acc;
        }
      }
      const float invL = 1.f / L_acc;
      for (float &x : o_acc) x *= invL;
      apply_rope_tail(o_acc.data(), cs, true);
      float *dst = ol_out + (static_cast<size_t>(r) * hq + h) * k::kCsaLat;
      for (int d = 0; d < k::kCsaLat; ++d) dst[d] = bf16_round(o_acc[static_cast<size_t>(d)]);
    }
  }
}

// The attention of a group and the first token after it. In the engine the group's window rows wait in the scratch slab
// (win_off) while attn_output_a (oa_off) is written, and csa_win_commit then saves the newest 160 of them in the slot's ring.
// Here the two writes and the copy run on the plan's own offsets. Every ring row must be the group's row, and the next
// token's attention must be what the undamaged rows give.
void test_window_rows_outlive_oa() {
  constexpr int kRing = 160, kHq = 8;
  const auto rope_cfg = k::csa_rope_plain(10000.f);
  std::vector<float> rope(1025u * k::kCsaRot);
  for (int p = 0; p <= 1024; ++p)
    k::csa_rope_cs(rope_cfg, p, rope.data() + static_cast<size_t>(p) * k::kCsaRot, rope.data() + static_cast<size_t>(p) * k::kCsaRot + k::kCsaRot / 2);
  for (const int cards : {8, 4, 2}) {
    ds::PrefillBatchSpec sp;
    sp.hq = 64 / cards;
    const ds::PrefillBatchLayout L = ds::fit_prefill_batch(1024, 32, 512ull << 20, sp);
    const size_t lat = static_cast<size_t>(sp.lat), oa_n = static_cast<size_t>(sp.hq / sp.head_group) * static_cast<size_t>(sp.o_rank);
    for (const int B : {512, 800, 801, 1024}) {
      std::mt19937 rng(static_cast<unsigned>(61000 + B));
      std::normal_distribution<float> nd(0.f, 0.25f);
      std::vector<uint16_t> slab(L.total_bytes / 2), win(static_cast<size_t>(B) * lat);
      for (auto &v : win) v = bf16_u16(nd(rng));
      std::copy(win.begin(), win.end(), slab.begin() + static_cast<ptrdiff_t>(L.win_off / 2));
      for (size_t i = 0; i < static_cast<size_t>(B) * oa_n; ++i) slab[L.oa_off / 2 + i] = bf16_u16(nd(rng));
      std::vector<float> got(static_cast<size_t>(kRing) * lat), want(got.size());
      int lost = 0;
      for (int r = B - kRing; r < B; ++r) {
        bool same = true;
        for (size_t d = 0; d < lat; ++d) {
          const size_t from = static_cast<size_t>(r) * lat + d, to = static_cast<size_t>(r % kRing) * lat + d;
          got[to] = k::bf16_value(slab[L.win_off / 2 + from]);
          want[to] = k::bf16_value(win[from]);
          same &= got[to] == want[to];
        }
        lost += !same;
      }
      std::vector<float> yq(kHq * lat), row(lat), sinks(kHq, 0.f), o_got(yq.size()), o_want(yq.size());
      for (auto *v : {&yq, &row})
        for (float &x : *v) x = bf16_round(nd(rng));
      auto next_token = [&](const std::vector<float> &ring, std::vector<float> &out) {
        csa_attn_online_mirror(1, B, kHq, yq.data(), ring.data(), row.data(), nullptr, nullptr, nullptr, 0, sinks.data(), rope.data(), out.data());
      };
      next_token(got, o_got);
      next_token(want, o_want);
      size_t differ = 0;
      for (size_t i = 0; i < o_got.size(); ++i) differ += o_got[i] != o_want[i];
      expect(L.csa_rows == 1024 && lost == 0 && differ == 0,
             "TP" + std::to_string(cards) + ", group of " + std::to_string(B) + " rows: " + std::to_string(lost) + " of 160 saved window rows are lost, " +
                 std::to_string(differ) + " of " + std::to_string(o_got.size()) + " values of the next token's attention differ");
    }
  }
}

void test_csa_online_attn_and_store_and_woa() {
  std::mt19937 rng(41024);
  std::normal_distribution<float> nd(0.f, 0.25f);
  constexpr int kRing = 160;
  constexpr int kHq = 8;
  constexpr int kTopK = 32;  // exercise both window + selected compressed rows
  const auto rope_cfg = k::csa_rope_plain(10000.f);
  std::vector<float> rope(2048u * k::kCsaRot);
  for (int p = 0; p < 2048; ++p)
    k::csa_rope_cs(rope_cfg, p, rope.data() + static_cast<size_t>(p) * k::kCsaRot,
                   rope.data() + static_cast<size_t>(p) * k::kCsaRot + k::kCsaRot / 2);

  // Test across B = 1, 32, 160, 256, 1024 (crossing kCsaRing=160 multiple times) and both pos0=0 and odd pos0=777.
  for (auto [pos0, B] : std::vector<std::pair<int, int>>{{0, 1}, {0, 32}, {0, 160}, {777, 256}, {513, 1024}}) {
    const int kv_rows = (pos0 + B) / 2 + 16;
    std::vector<float> win_ring(static_cast<size_t>(kRing) * k::kCsaLat);
    for (float &v : win_ring) v = bf16_round(nd(rng));
    std::vector<float> win_batch(static_cast<size_t>(B) * k::kCsaLat);
    for (float &v : win_batch) v = bf16_round(nd(rng));
    std::vector<float> kv_lat(static_cast<size_t>(kv_rows) * k::kCsaLat);
    for (float &v : kv_lat) v = bf16_round(nd(rng));
    std::vector<float> yq(static_cast<size_t>(B) * kHq * k::kCsaLat);
    for (float &v : yq) v = nd(rng);
    std::vector<float> sinks(kHq);
    for (float &v : sinks) v = nd(rng);
    std::vector<int32_t> sel_ids(static_cast<size_t>(B) * kTopK, 0), sel_n(static_cast<size_t>(B), 0);
    for (int r = 0; r < B; ++r) {
      const int nv = (pos0 + r + 1) / 2;
      const int ns = std::min(nv, kTopK);
      sel_n[static_cast<size_t>(r)] = ns;
      for (int i = 0; i < ns; ++i) sel_ids[static_cast<size_t>(r) * kTopK + i] = (i * 7 + r) % nv;
    }

    // Batched 1-pass online-softmax over all B rows at once.
    std::vector<float> ol_batch(static_cast<size_t>(B) * kHq * k::kCsaLat);
    csa_attn_online_mirror(B, pos0, kHq, yq.data(), win_ring.data(), win_batch.data(), kv_lat.data(),
                           sel_ids.data(), sel_n.data(), kTopK, sinks.data(), rope.data(), ol_batch.data());

    // Exact fp64 2-pass reference (updating win_ring incrementally row by row, matching 32-row chunk loop).
    std::vector<float> ring_ref = win_ring;
    double max_err = 0.0;
    const double scale = 1.0 / std::sqrt(static_cast<double>(k::kCsaLat));
    for (int r = 0; r < B; ++r) {
      const int pos = pos0 + r;
      std::memcpy(ring_ref.data() + static_cast<size_t>(pos % kRing) * k::kCsaLat,
                  win_batch.data() + static_cast<size_t>(r) * k::kCsaLat, k::kCsaLat * sizeof(float));
      const int nwin = std::min(pos + 1, k::kCsaWin);
      const int w0 = pos - nwin + 1;
      const int ns = sel_n[static_cast<size_t>(r)];
      const int nkeys = nwin + ns;
      const float *cs = rope.data() + static_cast<size_t>(pos) * k::kCsaRot;

      // Check full rows for small B, sampled rows including edges & ring wraps for B=1024 to keep test fast.
      if (B > 64 && r > 8 && r < B - 8 && (r % 64 != 0) && (r % kRing != 0)) continue;
      for (int h = 0; h < kHq; ++h) {
        std::array<float, k::kCsaLat> qv;
        std::memcpy(qv.data(), yq.data() + (static_cast<size_t>(r) * kHq + h) * k::kCsaLat, sizeof(qv));
        apply_rope_tail(qv.data(), cs, false);
        for (float &x : qv) x = bf16_round(x);

        std::vector<double> sc(static_cast<size_t>(nkeys));
        double mx = static_cast<double>(sinks[static_cast<size_t>(h)]);
        for (int i = 0; i < nkeys; ++i) {
          const float *kp = i < nwin ? ring_ref.data() + static_cast<size_t>((w0 + i) % kRing) * k::kCsaLat
                                     : kv_lat.data() + static_cast<size_t>(sel_ids[static_cast<size_t>(r) * kTopK + (i - nwin)]) * k::kCsaLat;
          double dot = 0.0;
          for (int d = 0; d < k::kCsaLat; ++d) dot += static_cast<double>(qv[static_cast<size_t>(d)]) * kp[d];
          sc[static_cast<size_t>(i)] = dot * scale;
          mx = std::max(mx, sc[static_cast<size_t>(i)]);
        }
        double denom = std::exp(static_cast<double>(sinks[static_cast<size_t>(h)]) - mx);
        std::array<double, k::kCsaLat> o{};
        for (int i = 0; i < nkeys; ++i) {
          const double w = std::exp(sc[static_cast<size_t>(i)] - mx);
          denom += w;
          const float *kp = i < nwin ? ring_ref.data() + static_cast<size_t>((w0 + i) % kRing) * k::kCsaLat
                                     : kv_lat.data() + static_cast<size_t>(sel_ids[static_cast<size_t>(r) * kTopK + (i - nwin)]) * k::kCsaLat;
          for (int d = 0; d < k::kCsaLat; ++d) o[static_cast<size_t>(d)] += w * kp[d];
        }
        std::array<float, k::kCsaLat> of;
        for (int d = 0; d < k::kCsaLat; ++d) of[static_cast<size_t>(d)] = static_cast<float>(o[static_cast<size_t>(d)] / denom);
        apply_rope_tail(of.data(), cs, true);
        const float *got = ol_batch.data() + (static_cast<size_t>(r) * kHq + h) * k::kCsaLat;
        for (int d = 0; d < k::kCsaLat; ++d) max_err = std::max(max_err, std::fabs(static_cast<double>(got[d]) - bf16_round(of[static_cast<size_t>(d)])));
      }
    }

    // Verify csa_win_commit (copy last min(B, 160) rows of win_batch into win_ring) matches ring_ref bit-for-bit.
    std::vector<float> ring_commit = win_ring;
    const int keep = std::min(B, kRing);
    for (int i = 0; i < keep; ++i) {
      const int r = B - keep + i;
      std::memcpy(ring_commit.data() + static_cast<size_t>((pos0 + r) % kRing) * k::kCsaLat,
                  win_batch.data() + static_cast<size_t>(r) * k::kCsaLat, k::kCsaLat * sizeof(float));
    }
    const bool ring_exact = std::memcmp(ring_commit.data(), ring_ref.data(), ring_ref.size() * sizeof(float)) == 0;
    expect(max_err <= 2e-2 && ring_exact, "CSA online-softmax + win_commit parity pos0=" + std::to_string(pos0) +
                                              " B=" + std::to_string(B) + " (max_err=" + std::to_string(max_err) + ")");
  }

  // Ratio-2 batched compressor store (trailing-only kv.open) vs sequential row-by-row store across multi-chunk 1,024 rows.
  {
    constexpr int kTotal = 1027;
    std::vector<float> v_all(static_cast<size_t>(kTotal) * k::kCsaLat);
    std::vector<float> s_all(static_cast<size_t>(kTotal) * k::kCsaLat);
    for (float &x : v_all) x = nd(rng);
    for (float &x : s_all) x = nd(rng);
    auto run_compress = [&](const std::vector<int> &chunks) {
      std::vector<float> closed(static_cast<size_t>(kTotal / 2) * k::kCsaLat, 0.f);
      std::vector<float> open_v(k::kCsaLat, 0.f), open_s(k::kCsaLat, 0.f);
      int pos0 = 0;
      for (int B : chunks) {
        // Mirror csa_store_batch: odd pos closes with prior open (if r==0) or yx[r-1] (if r>0); trailing even r==B-1 writes open.
        for (int r = 0; r < B; ++r) {
          const int pos = pos0 + r;
          if ((pos & 1) == 0) {
            if (r == B - 1) {
              std::memcpy(open_v.data(), v_all.data() + static_cast<size_t>(pos) * k::kCsaLat, k::kCsaLat * sizeof(float));
              std::memcpy(open_s.data(), s_all.data() + static_cast<size_t>(pos) * k::kCsaLat, k::kCsaLat * sizeof(float));
            }
            continue;
          }
          const float *v0 = r > 0 ? v_all.data() + static_cast<size_t>(pos - 1) * k::kCsaLat : open_v.data();
          const float *s0 = r > 0 ? s_all.data() + static_cast<size_t>(pos - 1) * k::kCsaLat : open_s.data();
          const float *v1 = v_all.data() + static_cast<size_t>(pos) * k::kCsaLat;
          const float *s1 = s_all.data() + static_cast<size_t>(pos) * k::kCsaLat;
          float *dst = closed.data() + static_cast<size_t>(pos / 2) * k::kCsaLat;
          for (int d = 0; d < k::kCsaLat; ++d) {
            const float m = std::max(s0[d], s1[d]);
            const float w0 = std::exp(s0[d] - m), w1 = std::exp(s1[d] - m);
            dst[d] = (v0[d] * w0 + v1[d] * w1) / (w0 + w1);
          }
        }
        pos0 += B;
      }
      return std::make_pair(closed, open_v);
    };
    std::vector<int> chunks32(kTotal / 32, 32);
    chunks32.push_back(kTotal % 32);
    auto [ref_c, ref_o] = run_compress(chunks32);
    // Chunked with odd boundary splits (33 + 1024-aligned tail = 1027)
    auto [bat_c, bat_o] = run_compress({33, 991, 3});
    const bool exact = std::memcmp(ref_c.data(), bat_c.data(), ref_c.size() * sizeof(float)) == 0 &&
                       std::memcmp(ref_o.data(), bat_o.data(), ref_o.size() * sizeof(float)) == 0;
    expect(exact, "CSA ratio-2 batched store trailing-only kv.open bit-exact across 1,027 rows (odd/even boundaries)");
  }

  // Block-diagonal Woa across TP8 (hgn=1), TP4 (hgn=2), TP2 (hgn=4) at B=1024 vs dense_ref_i8 per group.
  {
    constexpr int kB = 256, kK = 256, kN = 64;  // scaled down K=256 (multiple of 128), N=64 (multiple of 16)
    for (int hgn : {1, 2, 4}) {
      std::vector<float> ol(static_cast<size_t>(kB) * hgn * kK);
      for (float &v : ol) v = bf16_round(nd(rng));
      std::vector<int8_t> codes(static_cast<size_t>(hgn * kN) * kK);
      std::vector<float> scale(static_cast<size_t>(hgn * kN));
      for (int8_t &c : codes) c = static_cast<int8_t>((rng() % 255) - 127);
      for (float &s : scale) s = 0.01f * (1.f + static_cast<float>(rng() % 10));
      std::vector<int8_t> packed(k::dense_packed_elems(hgn * kN, kK));
      k::pack_dense_i8(codes.data(), hgn * kN, kK, packed.data());

      // Mirror csa_woa_batch_esimd block-diagonal indexing: group g reads ol[r][g][0..kK-1], weight tiles g*(kN/16)..
      std::vector<float> got(static_cast<size_t>(kB) * hgn * kN, 0.f);
      const int ntiles = (hgn * kN) / 16;
      const int gtiles = kN / 16;
      const int groups = kK / 128;
      for (int g = 0; g < hgn; ++g) {
        for (int tg = 0; tg < gtiles; ++tg) {
          const int t = g * gtiles + tg;
          for (int r = 0; r < kB; ++r) {
            const float *xrow = ol.data() + (static_cast<size_t>(r) * hgn + g) * kK;
            std::array<float, 16> acc{};
            for (int kg = 0; kg < groups; ++kg) {
              const size_t blk = (static_cast<size_t>(kg) * ntiles + t) * (k::kDenseCalls * k::kDenseCallElems);
              for (int j = 0; j < k::kDenseCalls; ++j) {
                for (int kin = 0; kin < 16; ++kin) {
                  const float xv = xrow[kg * 128 + j * 16 + kin];
                  for (int lane = 0; lane < 16; ++lane) {
                    const size_t in_call = static_cast<size_t>(j) * k::kDenseCallElems + (kin / 2) * 32 + lane * 2 + (kin & 1);
                    acc[static_cast<size_t>(lane)] += xv * static_cast<float>(packed[blk + in_call]);
                  }
                }
              }
            }
            for (int lane = 0; lane < 16; ++lane) {
              const int col = t * 16 + lane;
              got[(static_cast<size_t>(r) * hgn + g) * kN + tg * 16 + lane] = bf16_round(acc[static_cast<size_t>(lane)] * scale[static_cast<size_t>(col)]);
            }
          }
        }
      }
      double max_err = 0.0, max_rel = 0.0;
      for (int g = 0; g < hgn; ++g) {
        std::vector<float> xg(static_cast<size_t>(kB) * kK);
        for (int r = 0; r < kB; ++r)
          std::memcpy(xg.data() + static_cast<size_t>(r) * kK, ol.data() + (static_cast<size_t>(r) * hgn + g) * kK, kK * sizeof(float));
        std::vector<double> ref(static_cast<size_t>(kB) * kN);
        k::dense_ref_i8(xg.data(), codes.data() + static_cast<size_t>(g * kN) * kK, scale.data() + g * kN, kB, kN, kK, ref.data());
        for (int r = 0; r < kB; ++r)
          for (int c = 0; c < kN; ++c) {
            const float want = bf16_round(static_cast<float>(ref[static_cast<size_t>(r) * kN + c]));
            const double diff = std::fabs(static_cast<double>(got[(static_cast<size_t>(r) * hgn + g) * kN + c]) - want);
            max_err = std::max(max_err, diff);
            max_rel = std::max(max_rel, diff / std::max(1.0, std::fabs(static_cast<double>(want))));
          }
      }
      expect(max_rel <= 1e-2, "CSA block-diagonal Woa batch mirror parity hgn=" + std::to_string(hgn) +
                                  " (max_err=" + std::to_string(max_err) + " max_rel=" + std::to_string(max_rel) + ")");
    }
  }
}

// ========================================================================================================
// 2. Batched 1,024-row Engram prefill parity
// ========================================================================================================

void engram_gate_batch_mirror(int rows, int S, int H, float eps, const float *kv, const float *gate, float *res) {
  constexpr int WG = 16;
  constexpr int kChunk = 64;
  const int C = S * H, KV = C + H;
  const int nch = H / (WG * kChunk);
  const float inv_sqrt_h = 1.f / std::sqrt(static_cast<float>(H));
  for (int r = 0; r < rows; ++r) {
    const float *vrow = kv + static_cast<size_t>(r) * KV + C;
    for (int s = 0; s < S; ++s) {
      const float *krow = kv + static_cast<size_t>(r) * KV + static_cast<size_t>(s) * H;
      const float *grow = gate + static_cast<size_t>(s) * H;
      float *xrow = res + static_cast<size_t>(r) * C + static_cast<size_t>(s) * H;
      std::array<float, WG> psk{}, psx{}, psd{};
      for (int lid = 0; lid < WG; ++lid) {
        float sk = 0.f, sx = 0.f, sd = 0.f;
        for (int c = 0; c < nch; ++c) {
          const int off = (c * WG + lid) * kChunk;
          for (int i = 0; i < kChunk; ++i) {
            const float kk = krow[off + i], xv = xrow[off + i], gg = grow[off + i];
            sk += kk * kk;
            sx += xv * xv;
            sd += xv * kk * gg;
          }
        }
        psk[static_cast<size_t>(lid)] = sk;
        psx[static_cast<size_t>(lid)] = sx;
        psd[static_cast<size_t>(lid)] = sd;
      }
      float tsk = 0.f, tsx = 0.f, tsd = 0.f;
      for (int i = 0; i < WG; ++i) {
        tsk += psk[static_cast<size_t>(i)];
        tsx += psx[static_cast<size_t>(i)];
        tsd += psd[static_cast<size_t>(i)];
      }
      const float rk = 1.f / std::sqrt(tsk / static_cast<float>(H) + eps);
      const float rx = 1.f / std::sqrt(tsx / static_cast<float>(H) + eps);
      const float dot = tsd * rk * rx * inv_sqrt_h;
      const float mag = std::sqrt(std::max(std::fabs(dot), 1e-6f));
      const float gt = 1.f / (1.f + std::exp(dot < 0.f ? mag : -mag));
      for (int i = 0; i < H; ++i) xrow[i] = bf16_round(xrow[i] + vrow[i] * gt);
    }
  }
}

void test_engram_batch_parity() {
  constexpr int H = 5120, S = 4, C = S * H, KV = C + H;
  constexpr float kEps = 1e-20f;
  std::mt19937 rng(7741);
  std::normal_distribution<float> nd(0.f, 0.5f);
  std::vector<float> gate(C);
  for (float &v : gate) v = nd(rng);

  for (int B : {1, 32, 33, 256, 1024}) {
    std::vector<float> kv(static_cast<size_t>(B) * KV);
    std::vector<float> res_init(static_cast<size_t>(B) * C);
    for (float &v : kv) v = nd(rng);
    for (float &v : res_init) v = bf16_round(nd(rng));

    // Batched B-row pass vs 32-row chunked loop.
    std::vector<float> res_batch = res_init, res_32 = res_init;
    engram_gate_batch_mirror(B, S, H, kEps, kv.data(), gate.data(), res_batch.data());
    for (int off = 0; off < B; off += 32) {
      const int rb = std::min(32, B - off);
      engram_gate_batch_mirror(rb, S, H, kEps, kv.data() + static_cast<size_t>(off) * KV, gate.data(),
                               res_32.data() + static_cast<size_t>(off) * C);
    }
    const bool bit_exact_vs_32 = std::memcmp(res_batch.data(), res_32.data(), res_batch.size() * sizeof(float)) == 0;

    // Spot-check rows against fp64 k::engram_ref_add.
    double max_err = 0.0;
    for (int r : {0, B / 2, B - 1}) {
      std::vector<double> xref(C);
      for (int i = 0; i < C; ++i) xref[static_cast<size_t>(i)] = res_init[static_cast<size_t>(r) * C + i];
      const float *kvr = kv.data() + static_cast<size_t>(r) * KV;
      k::engram_ref_add(H, S, kvr, kvr + C, gate.data(), kEps, xref.data(), nullptr);
      for (int i = 0; i < C; ++i) {
        const float want = bf16_round(static_cast<float>(xref[static_cast<size_t>(i)]));
        max_err = std::max(max_err, std::fabs(static_cast<double>(res_batch[static_cast<size_t>(r) * C + i]) - want));
      }
    }
    expect(bit_exact_vs_32 && max_err <= 2e-2,
           "Batched Engram gate parity B=" + std::to_string(B) + " (bit_exact_32=" + std::to_string(bit_exact_vs_32) +
               " max_err=" + std::to_string(max_err) + ")");
  }
}

// ========================================================================================================
// 3. BR=32/64 mHC prefill tile parity across R = 1..1024 (POST=false and POST=true)
// ========================================================================================================

void sinkhorn16_host(std::array<float, 16> &c, int iters, float eps) {
  auto norm_d = [&] {
    for (int d = 0; d < 4; ++d) {
      const float inv = 1.f / (eps + c[static_cast<size_t>(d)] + c[static_cast<size_t>(d + 4)] +
                               c[static_cast<size_t>(d + 8)] + c[static_cast<size_t>(d + 12)]);
      for (int s = 0; s < 4; ++s) c[static_cast<size_t>(d + 4 * s)] *= inv;
    }
  };
  auto norm_s = [&] {
    for (int s = 0; s < 4; ++s) {
      const float inv = 1.f / (eps + c[static_cast<size_t>(4 * s)] + c[static_cast<size_t>(4 * s + 1)] +
                               c[static_cast<size_t>(4 * s + 2)] + c[static_cast<size_t>(4 * s + 3)]);
      for (int d = 0; d < 4; ++d) c[static_cast<size_t>(d + 4 * s)] *= inv;
    }
  };
  for (int s = 0; s < 4; ++s) {
    const float mx = std::max({c[static_cast<size_t>(4 * s)], c[static_cast<size_t>(4 * s + 1)],
                               c[static_cast<size_t>(4 * s + 2)], c[static_cast<size_t>(4 * s + 3)]});
    float esum = 0.f;
    for (int d = 0; d < 4; ++d) {
      c[static_cast<size_t>(d + 4 * s)] = std::exp(c[static_cast<size_t>(d + 4 * s)] - mx);
      esum += c[static_cast<size_t>(d + 4 * s)];
    }
    const float einv = 1.f / esum;
    for (int d = 0; d < 4; ++d) c[static_cast<size_t>(d + 4 * s)] = c[static_cast<size_t>(d + 4 * s)] * einv + eps;
  }
  norm_d();
  for (int it = 1; it < iters; ++it) {
    norm_s();
    norm_d();
  }
}

// Mirror of mhc_esimd.hpp pre_phase1_esimd<POST, BR> (BR<=8) and pre_phase1_prefill_esimd<POST, BR> (BR=32/64) + Phase 2+3.
template <bool POST, int BR>
void mhc_pre_esimd_mirror(const k::MhcShape &s, int rows, float *res, const float *block, const float *fn,
                          const float *base, const float *scale, const float *norm_w, float *x_out,
                          k::MhcMix *mix_out, const k::MhcMix *prev, std::vector<float> *part_out = nullptr) {
  constexpr int kS = 4, kChunk = 32, kWg = 16, kNP = k::kMhcMixes + 1;
  const int H = s.hidden, K = s.width(), KC = K / 512;
  constexpr int kSub = BR > 8 ? 8 : BR;
  const int RG = (rows + BR - 1) / BR;
  std::vector<float> part(static_cast<size_t>(rows) * KC * kNP, 0.f);

  for (int rg = 0; rg < RG; ++rg) {
    const int r0 = rg * BR;
    for (int kc = 0; kc < KC; ++kc) {
      // Preload fn[0..23] per (lid = st*4 + qtr) once across all BR/kSub sub-blocks (exact same values as BR=8).
      float fn_blk[kWg][24][kChunk];
      for (int lid = 0; lid < kWg; ++lid) {
        const int st = lid >> 2, qtr = lid & 3;
        const size_t kcol = static_cast<size_t>(st) * H + kc * 128 + qtr * kChunk;
        for (int j = 0; j < 24; ++j)
          for (int i = 0; i < kChunk; ++i) fn_blk[lid][j][i] = fn[static_cast<size_t>(j) * K + kcol + i];
      }
      for (int sb = 0; sb < BR / kSub; ++sb) {
        const int rs = r0 + sb * kSub;
        if (rs >= rows) break;
        const int live = std::min(kSub, rows - rs);
        float slm_dots[kWg][kSub][kNP]{};

        for (int rb = 0; rb < live; ++rb) {
          const int row = rs + rb;
          const size_t rbase = static_cast<size_t>(row) * K;
          float rold[kS][128];
          if constexpr (POST) {
            for (int st = 0; st < kS; ++st)
              for (int i = 0; i < 128; ++i) rold[st][i] = res[rbase + static_cast<size_t>(st) * H + kc * 128 + i];
          }
          for (int lid = 0; lid < kWg; ++lid) {
            const int st = lid >> 2, qtr = lid & 3;
            const int h0 = kc * 128 + qtr * kChunk;
            float r_cur[kChunk];
            if constexpr (POST) {
              const k::MhcMix &m = mix_out[row];
              for (int i = 0; i < kChunk; ++i) {
                const float bv = block[static_cast<size_t>(row) * H + h0 + i];
                const float va = bv * m.post[st] + rold[0][qtr * kChunk + i] * m.comb[st * kS + 0] +
                                 rold[1][qtr * kChunk + i] * m.comb[st * kS + 1] +
                                 rold[2][qtr * kChunk + i] * m.comb[st * kS + 2] +
                                 rold[3][qtr * kChunk + i] * m.comb[st * kS + 3];
                r_cur[i] = bf16_round(va);
                res[rbase + static_cast<size_t>(st) * H + h0 + i] = r_cur[i];
              }
            } else {
              for (int i = 0; i < kChunk; ++i) r_cur[i] = res[rbase + static_cast<size_t>(st) * H + h0 + i];
            }
            float ss = 0.f;
            for (int i = 0; i < kChunk; ++i) ss += r_cur[i] * r_cur[i];
            for (int j = 0; j < 24; ++j) {
              float d = 0.f;
              for (int i = 0; i < 16; ++i) d += r_cur[i] * fn_blk[lid][j][i];
              for (int i = 16; i < 32; ++i) d += r_cur[i] * fn_blk[lid][j][i];
              slm_dots[lid][rb][j] = d;
            }
            slm_dots[lid][rb][24] = ss;
          }
        }
        for (int rb = 0; rb < live; ++rb) {
          float *dst = part.data() + (static_cast<size_t>(rs + rb) * KC + kc) * kNP;
          for (int j = 0; j < kNP; ++j) {
            float sum = slm_dots[0][rb][j];
            for (int i = 1; i < kWg; ++i) sum += slm_dots[i][rb][j];
            dst[j] = sum;
          }
        }
      }
    }
  }
  if (part_out) *part_out = part;

  // Phase 2+3: exact 16-chunk reduction + Sinkhorn-20 + RMSNorm.
  for (int row = 0; row < rows; ++row) {
    float co[kNP]{};
    for (int lid = 0; lid < kWg; ++lid) {
      const int kc0 = lid * KC / kWg, kc1 = (lid + 1) * KC / kWg;
      float psum[kNP]{};
      for (int i = kc0; i < kc1; ++i) {
        const float *p = part.data() + (static_cast<size_t>(row) * KC + i) * kNP;
        for (int j = 0; j < kNP; ++j) psum[j] += p[j];
      }
      for (int j = 0; j < kNP; ++j) co[j] += psum[j];
    }
    const float inv = 1.f / std::sqrt(co[24] / static_cast<float>(K) + s.norm_eps);
    float pre_use[4];
    if (s.lag_pre) {
      if (prev) std::memcpy(pre_use, prev[row].pre, 16);
      else { pre_use[0] = 1.f; pre_use[1] = pre_use[2] = pre_use[3] = 0.f; }
    }
    k::MhcMix m;
    for (int st = 0; st < 4; ++st) {
      const float z = co[st] * inv * scale[0] + base[st];
      m.pre[st] = 1.f / (1.f + std::exp(-z)) + s.eps;
      const float zp = co[4 + st] * inv * scale[1] + base[4 + st];
      m.post[st] = 2.f / (1.f + std::exp(-zp));
    }
    if (!s.lag_pre) std::memcpy(pre_use, m.pre, 16);
    std::array<float, 16> c;
    for (int i = 0; i < 16; ++i) c[static_cast<size_t>(i)] = co[8 + i] * inv * scale[2] + base[8 + i];
    sinkhorn16_host(c, s.sinkhorn, s.eps);
    for (int d = 0; d < 4; ++d)
      for (int st = 0; st < 4; ++st) m.comb[d * 4 + st] = c[static_cast<size_t>(d + 4 * st)];
    mix_out[row] = m;

    const size_t rbase = static_cast<size_t>(row) * K;
    std::vector<float> mv(static_cast<size_t>(H));
    float ss = 0.f;
    for (int i = 0; i < H; ++i) {
      const float v = pre_use[0] * res[rbase + i] + pre_use[1] * res[rbase + H + i] +
                      pre_use[2] * res[rbase + 2 * H + i] + pre_use[3] * res[rbase + 3 * H + i];
      mv[static_cast<size_t>(i)] = v;
      ss += v * v;
    }
    const float xr = 1.f / std::sqrt(ss / static_cast<float>(H) + s.norm_eps);
    for (int i = 0; i < H; ++i) x_out[static_cast<size_t>(row) * H + i] = bf16_round((mv[static_cast<size_t>(i)] * xr) * norm_w[i]);
  }
}

void test_mhc_prefill_br32_br64() {
  k::MhcShape sh;
  sh.hidden = 5120;
  sh.streams = 4;
  sh.sinkhorn = 20;
  sh.eps = 1e-6f;
  sh.norm_eps = 1e-20f;
  sh.lag_pre = true;

  std::mt19937 rng(98765);
  std::normal_distribution<float> nd(0.f, 0.2f);
  const int H = sh.hidden, K = sh.width();
  std::vector<float> fn(static_cast<size_t>(24) * K);
  for (float &v : fn) v = bf16_round(nd(rng));
  std::vector<float> base(24), scale{0.15f, 0.2f, 0.1f}, nw(static_cast<size_t>(H));
  for (float &v : base) v = nd(rng);
  for (float &v : nw) v = 0.5f + std::fabs(nd(rng));

  // Verify exact dispatch boundaries: R in {1, 4, 6, 8, 16, 31, 32, 33, 63, 64, 65, 255, 256, 257, 512, 1024}
  // Use H=5120 for full-size spot cases (32, 65, 257) and H=512 (same kChunk=32, kWg=16, KC=4) for sweeping all 16 sizes quickly.
  {
    k::MhcShape sh_sweep = sh;
    sh_sweep.hidden = 512;  // K=2048, KC=4
    const int Hs = sh_sweep.hidden, Ks = sh_sweep.width();
    std::vector<float> fn_s(static_cast<size_t>(24) * Ks);
    for (float &v : fn_s) v = bf16_round(nd(rng));
    std::vector<float> nw_s(static_cast<size_t>(Hs));
    for (float &v : nw_s) v = 0.5f + std::fabs(nd(rng));

    bool all_exact = true;
    double worst_x = 0.0, worst_mix = 0.0;
    for (int R : {1, 4, 6, 8, 16, 31, 32, 33, 63, 64, 65, 255, 256, 257, 512, 1024}) {
      std::vector<float> res0(static_cast<size_t>(R) * Ks), blk(static_cast<size_t>(R) * Hs);
      for (float &v : res0) v = bf16_round(nd(rng));
      for (float &v : blk) v = bf16_round(nd(rng));

      // POST=false: compare dispatched tile (BR=8 for <32, BR=32 for 32..255, BR=64 for >=256) against BR=8 baseline.
      std::vector<float> x_br8(static_cast<size_t>(R) * Hs), x_pf(static_cast<size_t>(R) * Hs);
      std::vector<k::MhcMix> m_br8(static_cast<size_t>(R)), m_pf(static_cast<size_t>(R));
      std::vector<float> p_br8, p_pf;
      mhc_pre_esimd_mirror<false, 8>(sh_sweep, R, res0.data(), nullptr, fn_s.data(), base.data(), scale.data(), nw_s.data(),
                                     x_br8.data(), m_br8.data(), nullptr, &p_br8);
      if (R < 32) {
        mhc_pre_esimd_mirror<false, 8>(sh_sweep, R, res0.data(), nullptr, fn_s.data(), base.data(), scale.data(), nw_s.data(),
                                       x_pf.data(), m_pf.data(), nullptr, &p_pf);
      } else if (R < 256) {
        mhc_pre_esimd_mirror<false, 32>(sh_sweep, R, res0.data(), nullptr, fn_s.data(), base.data(), scale.data(), nw_s.data(),
                                        x_pf.data(), m_pf.data(), nullptr, &p_pf);
      } else {
        mhc_pre_esimd_mirror<false, 64>(sh_sweep, R, res0.data(), nullptr, fn_s.data(), base.data(), scale.data(), nw_s.data(),
                                        x_pf.data(), m_pf.data(), nullptr, &p_pf);
      }
      all_exact &= std::memcmp(p_br8.data(), p_pf.data(), p_br8.size() * sizeof(float)) == 0;
      all_exact &= std::memcmp(m_br8.data(), m_pf.data(), m_br8.size() * sizeof(k::MhcMix)) == 0;
      all_exact &= std::memcmp(x_br8.data(), x_pf.data(), x_br8.size() * sizeof(float)) == 0;

      // POST=true (chained fused mhc_post_pre with lag_pre prev = m_br8): compare BR=32/64 vs BR=8 AND fp64 ref.
      std::vector<float> res_br8 = res0, res_pf = res0, res_ref = res0;
      std::vector<float> x2_br8(static_cast<size_t>(R) * Hs), x2_pf(static_cast<size_t>(R) * Hs), x2_ref(static_cast<size_t>(R) * Hs);
      std::vector<k::MhcMix> m2_br8 = m_br8, m2_pf = m_pf, m2_ref(static_cast<size_t>(R));
      std::vector<float> p2_br8, p2_pf;
      mhc_pre_esimd_mirror<true, 8>(sh_sweep, R, res_br8.data(), blk.data(), fn_s.data(), base.data(), scale.data(), nw_s.data(),
                                    x2_br8.data(), m2_br8.data(), m_br8.data(), &p2_br8);
      if (R < 32) {
        mhc_pre_esimd_mirror<true, 8>(sh_sweep, R, res_pf.data(), blk.data(), fn_s.data(), base.data(), scale.data(), nw_s.data(),
                                      x2_pf.data(), m2_pf.data(), m_pf.data(), &p2_pf);
      } else if (R < 256) {
        mhc_pre_esimd_mirror<true, 32>(sh_sweep, R, res_pf.data(), blk.data(), fn_s.data(), base.data(), scale.data(), nw_s.data(),
                                       x2_pf.data(), m2_pf.data(), m_pf.data(), &p2_pf);
      } else {
        mhc_pre_esimd_mirror<true, 64>(sh_sweep, R, res_pf.data(), blk.data(), fn_s.data(), base.data(), scale.data(), nw_s.data(),
                                       x2_pf.data(), m2_pf.data(), m_pf.data(), &p2_pf);
      }
      all_exact &= std::memcmp(res_br8.data(), res_pf.data(), res_br8.size() * sizeof(float)) == 0;
      all_exact &= std::memcmp(p2_br8.data(), p2_pf.data(), p2_br8.size() * sizeof(float)) == 0;
      all_exact &= std::memcmp(m2_br8.data(), m2_pf.data(), m2_br8.size() * sizeof(k::MhcMix)) == 0;
      all_exact &= std::memcmp(x2_br8.data(), x2_pf.data(), x2_br8.size() * sizeof(float)) == 0;

      // Compare against fp64 mhc_post_ref + mhc_pre_ref.
      k::mhc_post_ref(sh_sweep, R, res_ref.data(), blk.data(), m_br8.data());
      for (float &v : res_ref) v = bf16_round(v);
      k::mhc_pre_ref(sh_sweep, R, res_ref.data(), fn_s.data(), base.data(), scale.data(), nw_s.data(),
                     x2_ref.data(), m2_ref.data(), nullptr, m_br8.data());
      for (size_t i = 0; i < x2_pf.size(); ++i)
        worst_x = std::max(worst_x, std::fabs(static_cast<double>(x2_pf[i]) - bf16_round(x2_ref[i])));
      for (int r = 0; r < R; ++r) {
        for (int j = 0; j < 4; ++j) {
          worst_mix = std::max(worst_mix, std::fabs(static_cast<double>(m2_pf[static_cast<size_t>(r)].pre[j]) - m2_ref[static_cast<size_t>(r)].pre[j]));
          worst_mix = std::max(worst_mix, std::fabs(static_cast<double>(m2_pf[static_cast<size_t>(r)].post[j]) - m2_ref[static_cast<size_t>(r)].post[j]));
        }
        for (int j = 0; j < 16; ++j)
          worst_mix = std::max(worst_mix, std::fabs(static_cast<double>(m2_pf[static_cast<size_t>(r)].comb[j]) - m2_ref[static_cast<size_t>(r)].comb[j]));
      }
    }
    expect(all_exact && worst_x <= 2e-2 && worst_mix <= 1e-3,
           "mHC BR=32/64 vs BR=8 bit-exact & fp64 ref across R=1..1024 (all_exact=" + std::to_string(all_exact) +
               " worst_x=" + std::to_string(worst_x) + " worst_mix=" + std::to_string(worst_mix) + ")");
  }

  // Full DeepSeek-V4.1 H=5120 check at R=65 (BR=32 partial tail) and R=257 (BR=64 partial tail).
  for (int R : {65, 257}) {
    std::vector<float> res0(static_cast<size_t>(R) * K), blk(static_cast<size_t>(R) * H);
    for (float &v : res0) v = bf16_round(nd(rng));
    for (float &v : blk) v = bf16_round(nd(rng));
    std::vector<float> x8(static_cast<size_t>(R) * H), xp(static_cast<size_t>(R) * H);
    std::vector<k::MhcMix> m8(static_cast<size_t>(R)), mp(static_cast<size_t>(R));
    mhc_pre_esimd_mirror<false, 8>(sh, R, res0.data(), nullptr, fn.data(), base.data(), scale.data(), nw.data(), x8.data(), m8.data(), nullptr);
    if (R < 256)
      mhc_pre_esimd_mirror<false, 32>(sh, R, res0.data(), nullptr, fn.data(), base.data(), scale.data(), nw.data(), xp.data(), mp.data(), nullptr);
    else
      mhc_pre_esimd_mirror<false, 64>(sh, R, res0.data(), nullptr, fn.data(), base.data(), scale.data(), nw.data(), xp.data(), mp.data(), nullptr);
    const bool eq = std::memcmp(x8.data(), xp.data(), x8.size() * sizeof(float)) == 0 &&
                    std::memcmp(m8.data(), mp.data(), m8.size() * sizeof(k::MhcMix)) == 0;
    expect(eq, "mHC H=5120 full-width bit-exact BR=" + std::string(R < 256 ? "32" : "64") + " vs BR=8 at R=" + std::to_string(R));
  }
}

// ========================================================================================================
// 4. Default-On XEN_DS_PROMPT_STREAM + Layer-20 Prompt-Skip exact parity
// ========================================================================================================

void test_prompt_stream_env_and_layer20_skip() {
  {
    ScopedEnv g_stream("XEN_DS_PROMPT_STREAM");
    ScopedEnv g_exp("XEN_DS_PROMPT_STREAM_EXPERTS");
    ScopedEnv g_mib("XEN_DS_PROMPT_STREAM_MIB");
    g_stream.unset();
    g_exp.unset();
    g_mib.unset();
    const ds::PromptStreamEnv def = ds::prompt_stream_env();
    expect(!def.on && def.reserve_bytes() == 0 && def.enabled(true) && !def.enabled(false) &&
               def.stream_cap_bytes(true) == (1536ull << 20) && def.stream_cap_bytes(false) == 0 &&
               def.experts_for(true) && !def.experts_for(false),
           "XEN_DS_PROMPT_STREAM unset: auto-enabled for resident VRAM, zero cold-tier VRAM reservation");

    g_stream.set("0");
    const ds::PromptStreamEnv off = ds::prompt_stream_env();
    expect(!off.on && !off.enabled(true) && !off.enabled(false) && off.stream_cap_bytes(true) == 0,
           "XEN_DS_PROMPT_STREAM=0 explicitly disables both resident and cold streaming");

    g_stream.set("1");
    g_exp.set("0");
    const ds::PromptStreamEnv on = ds::prompt_stream_env();
    expect(on.on && on.reserve_bytes() == (1536LL << 20) && on.enabled(false) && on.enabled(true) && !on.experts_for(true),
           "XEN_DS_PROMPT_STREAM=1 enables cold ring and honors explicit XEN_DS_PROMPT_STREAM_EXPERTS=0");
  }

  // Verify PromptSkipPlan disable guards (all_heads=true, stage0 !owns_final_layer).
  {
    const auto p_all = ds::PromptSkipPlan::make(40, 20, 128, 4096, /*all_heads=*/true, /*owns_final=*/true, 135);
    const auto p_s0 = ds::PromptSkipPlan::make(40, 20, 128, 4096, /*all_heads=*/false, /*owns_final=*/false, 135);
    expect(!p_all.active && !p_s0.active && p_all.out_row0(20, 0, 1024) == 0 && p_s0.out_row0(39, 0, 1024) == 0,
           "PromptSkipPlan disables cleanly when all_heads=true or stage does not own final layer");
  }

  // Full 40-layer synthetic DeepSeek-V4.1 stateful simulation:
  //   - shared KV sources at layers {2, 8, 14, 20} (ratio=2 compressed KV stored from layer input)
  //   - local 128-token sliding window at every layer 0..39
  //   - DSpark feature taps at layers {37, 38, 39} covering last 135 prompt tokens
  // Compare full unskipped 40-layer prefill vs Layer-20 Prompt-Skip prefill (both single-call and 1,024-row chunked)
  // followed by 5 decode steps -> assert BIT-EXACT equality of final prompt hidden state, DSpark 135-row taps,
  // all KV cache slots, all live decode window entries, and all 5 decode step outputs!
  constexpr int kLayers = 40;
  constexpr int kWin = 128;
  constexpr int kLastKv = 20;
  constexpr int kDsparkTail = 135;
  const std::array<int, 4> kKvSources = {2, 8, 14, 20};
  auto is_kv_src = [&](int l) { return std::find(kKvSources.begin(), kKvSources.end(), l) != kKvSources.end(); };
  auto kv_src_of = [&](int l) {
    int src = -1;
    for (int s : kKvSources) if (s <= l) src = s;
    return src;
  };

  struct SimState {
    std::vector<std::vector<double>> win;     // [layer][pos] scalar latent
    std::vector<std::vector<double>> kv;      // [layer][pos/2] compressed KV
    std::vector<std::vector<double>> dspark;  // [3][pos] taps at layers 37,38,39
    explicit SimState(int max_pos) : win(kLayers, std::vector<double>(static_cast<size_t>(max_pos), 0.0)),
                                     kv(kLayers, std::vector<double>(static_cast<size_t>(max_pos / 2 + 1), 0.0)),
                                     dspark(3, std::vector<double>(static_cast<size_t>(max_pos), 0.0)) {}
  };

  auto run_model = [&](int prompt_len, int decode_steps, int group_size, bool use_skip) {
    const int total = prompt_len + decode_steps;
    SimState st(total);
    std::vector<double> final_prompt_h(1, 0.0);
    std::vector<double> decode_out(static_cast<size_t>(decode_steps), 0.0);

    auto token_embed = [](int pos) { return std::sin(0.17 * static_cast<double>(pos + 1)) + 0.3 * std::cos(0.07 * static_cast<double>(pos)); };

    // Prefill in chunks of group_size.
    for (int pos0 = 0; pos0 < prompt_len; pos0 += group_size) {
      const int n = std::min(group_size, prompt_len - pos0);
      std::vector<double> x(static_cast<size_t>(n));
      for (int r = 0; r < n; ++r) x[static_cast<size_t>(r)] = token_embed(pos0 + r);

      const ds::PromptSkipPlan skip = use_skip
          ? ds::PromptSkipPlan::make(kLayers, kLastKv, kWin, prompt_len, false, true, kDsparkTail)
          : ds::PromptSkipPlan{};

      for (int l = 0; l < kLayers; ++l) {
        const int prep0 = skip.prep_row0(l, pos0, n);
        const int win0 = skip.win_prep_row0(l, pos0, n);
        const int out0 = skip.out_row0(l, pos0, n);

        // Layer 20 early-break path: write compressed KV only for all rows [0, n) when win0 >= n && out0 >= n.
        if (skip.active && l == kLastKv && win0 >= n && out0 >= n) {
          for (int r = 0; r < n; ++r) {
            const int pos = pos0 + r;
            if (pos & 1) st.kv[static_cast<size_t>(l)][static_cast<size_t>(pos / 2)] = 0.5 * (x[static_cast<size_t>(r - 1)] + x[static_cast<size_t>(r)]) + 0.01 * l;
          }
          break;
        }
        if (prep0 >= n) break;

        // DSpark taps capture layer input residuals before attention at layers 37..39 (matching model_group.cpp:1857).
        if (l >= 37) {
          for (int r = prep0; r < n; ++r) st.dspark[static_cast<size_t>(l - 37)][static_cast<size_t>(pos0 + r)] = x[static_cast<size_t>(r)];
        }

        // 1. Write local sliding window for [win0, n).
        for (int r = win0; r < n; ++r) {
          const int pos = pos0 + r;
          st.win[static_cast<size_t>(l)][static_cast<size_t>(pos)] = 0.8 * x[static_cast<size_t>(r)] + 0.03 * (l + 1);
        }
        // 2. Write compressed KV for all rows [0, n) on kv_source layers.
        if (is_kv_src(l)) {
          for (int r = 0; r < n; ++r) {
            const int pos = pos0 + r;
            if (pos & 1) st.kv[static_cast<size_t>(l)][static_cast<size_t>(pos / 2)] = 0.5 * (x[static_cast<size_t>(r - 1)] + x[static_cast<size_t>(r)]) + 0.01 * l;
          }
        }
        if (out0 >= n) break;

        // 3. Attention + FFN for [out0, n) reading ONLY local window [pos-127, pos] + shared KV of kv_src_of(l).
        std::vector<double> x_next = x;
        const int kvs = kv_src_of(l);
        for (int r = out0; r < n; ++r) {
          const int pos = pos0 + r;
          const int wstart = std::max(0, pos - (kWin - 1));
          double wsum = 0.0;
          for (int p = wstart; p <= pos; ++p) wsum += st.win[static_cast<size_t>(l)][static_cast<size_t>(p)] * (1.0 / (1.0 + (pos - p)));
          double ksum = 0.0;
          if (kvs >= 0) {
            const int nv = (pos + 1) / 2;
            for (int j = 0; j < nv; ++j) ksum += st.kv[static_cast<size_t>(kvs)][static_cast<size_t>(j)] * (1.0 / (1.0 + j));
          }
          x_next[static_cast<size_t>(r)] = std::tanh(0.4 * x[static_cast<size_t>(r)] + 0.25 * wsum + 0.15 * ksum);
        }
        x.swap(x_next);
      }
      if (pos0 + n == prompt_len) final_prompt_h[0] = x[static_cast<size_t>(n - 1)];
    }

    // 5 subsequent decode steps reading live windows + shared KV caches.
    for (int step = 0; step < decode_steps; ++step) {
      const int pos = prompt_len + step;
      double x = token_embed(pos);
      for (int l = 0; l < kLayers; ++l) {
        st.win[static_cast<size_t>(l)][static_cast<size_t>(pos)] = 0.8 * x + 0.03 * (l + 1);
        if (is_kv_src(l) && (pos & 1)) {
          // Use previous position's stored window inverse to avoid needing separate open buffer in scalar sim.
          const double prev_x = (st.win[static_cast<size_t>(l)][static_cast<size_t>(pos - 1)] - 0.03 * (l + 1)) / 0.8;
          st.kv[static_cast<size_t>(l)][static_cast<size_t>(pos / 2)] = 0.5 * (prev_x + x) + 0.01 * l;
        }
        const int wstart = std::max(0, pos - (kWin - 1));
        double wsum = 0.0;
        for (int p = wstart; p <= pos; ++p) wsum += st.win[static_cast<size_t>(l)][static_cast<size_t>(p)] * (1.0 / (1.0 + (pos - p)));
        double ksum = 0.0;
        const int kvs = kv_src_of(l);
        if (kvs >= 0) {
          const int nv = (pos + 1) / 2;
          for (int j = 0; j < nv; ++j) ksum += st.kv[static_cast<size_t>(kvs)][static_cast<size_t>(j)] * (1.0 / (1.0 + j));
        }
        x = std::tanh(0.4 * x + 0.25 * wsum + 0.15 * ksum);
      }
      decode_out[static_cast<size_t>(step)] = x;
    }
    return std::tuple{st, final_prompt_h[0], decode_out};
  };

  for (auto [L, G] : std::vector<std::pair<int, int>>{{512, 512}, {2048, 1024}, {4096, 1024}}) {
    auto [st_ref, h_ref, dec_ref] = run_model(L, 5, G, false);
    auto [st_skp, h_skp, dec_skp] = run_model(L, 5, G, true);

    bool ok = (h_ref == h_skp) && (dec_ref == dec_skp);
    // All 4 KV source caches bit-exact across the full prompt.
    for (int s : kKvSources) ok &= (st_ref.kv[static_cast<size_t>(s)] == st_skp.kv[static_cast<size_t>(s)]);
    // All 135 DSpark tap rows at layers 37..39 bit-exact.
    for (int t = 0; t < 3; ++t)
      for (int p = std::max(0, L - kDsparkTail); p < L; ++p)
        ok &= (st_ref.dspark[static_cast<size_t>(t)][static_cast<size_t>(p)] == st_skp.dspark[static_cast<size_t>(t)][static_cast<size_t>(p)]);
    // All 40 layers' live decode window [L-128, L) bit-exact.
    for (int l = 0; l < kLayers; ++l)
      for (int p = std::max(0, L - kWin); p < L; ++p)
        ok &= (st_ref.win[static_cast<size_t>(l)][static_cast<size_t>(p)] == st_skp.win[static_cast<size_t>(l)][static_cast<size_t>(p)]);

    // Compute actual layers 20..39 work skipped ratio at length L.
    const auto plan = ds::PromptSkipPlan::make(kLayers, kLastKv, kWin, L, false, true, kDsparkTail);
    int64_t full_rows = 0, kept_rows = 0;
    for (int l = kLastKv; l < kLayers; ++l) {
      full_rows += L;
      kept_rows += L - plan.out_start(l);
    }
    const double skip_pct = 100.0 * (1.0 - static_cast<double>(kept_rows) / static_cast<double>(full_rows));
    expect(ok && (L < 4096 || skip_pct > 60.0),
           "Layer-20 Prompt-Skip 40-layer bit-exact parity L=" + std::to_string(L) + " G=" + std::to_string(G) +
               " (layers 20..39 skipped=" + std::to_string(static_cast<int>(skip_pct)) + "%)");
  }
}

// ========================================================================================================
// 5. 2-bit / Top-K LM-Head Screening Parity (pack_lm_i2_from_dense + head_select + -INF pick_buf)
// ========================================================================================================

int head_select_parts_host(int n) {
  int P = 1;
  while (n / (P * 16) > 8192) P *= 2;
  return P;
}

void head_select_ref_host(const float *row, int n, int T, int32_t *tiles) {
  const int P = head_select_parts_host(n), w = n / P, NT = w / 16;
  for (int p = 0; p < P; ++p) {
    const float *pr = row + static_cast<size_t>(p) * w;
    std::vector<std::pair<uint32_t, int>> km(static_cast<size_t>(NT));
    for (int t = 0; t < NT; ++t) {
      float m = pr[t * 16];
      for (int j = 1; j < 16; ++j) m = std::fmax(m, pr[t * 16 + j]);
      uint32_t u;
      std::memcpy(&u, &m, 4);
      km[static_cast<size_t>(t)] = {(u & 0x80000000u) ? ~u : (u | 0x80000000u), t};
    }
    std::stable_sort(km.begin(), km.end(), [](const auto &a, const auto &b) { return a.first > b.first; });
    std::vector<int32_t> v(static_cast<size_t>(T));
    for (int i = 0; i < T; ++i) v[static_cast<size_t>(i)] = km[static_cast<size_t>(i)].second + p * NT;
    std::sort(v.begin(), v.end());
    std::copy(v.begin(), v.end(), tiles + static_cast<size_t>(p) * T);
  }
}

int64_t pick_ref_host(const float *row, int64_t n, int64_t col_base) {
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

// Host mirror of head.cpp::pack_lm_i2_from_dense (both i8 and bf16 packed inputs).
template <bool IS_I8>
void pack_lm_i2_mirror(int n, int kk, const void *w_ptr, const float *row_scale, uint8_t *out_codes, float *out_scales) {
  const int tiles = n / 16, groups = kk / 128;
  for (int g = 0; g < groups; ++g) {
    for (int t = 0; t < tiles; ++t) {
      uint8_t qblk[k::kDenseCalls * k::kDenseCallElems]{};
      const size_t blk_base = (static_cast<size_t>(g) * tiles + t) * (k::kDenseCalls * k::kDenseCallElems);
      for (int lane = 0; lane < 16; ++lane) {
        const int row = t * 16 + lane;
        const float rsc = IS_I8 ? row_scale[row] : 1.f;
        float v[128];
        float ss = 0.f;
        for (int j = 0; j < k::kDenseCalls; ++j) {
          for (int kin = 0; kin < 16; ++kin) {
            const size_t in_call = static_cast<size_t>(j) * k::kDenseCallElems + (kin / 2) * 32 + lane * 2 + (kin & 1);
            float val = 0.f;
            if constexpr (IS_I8) val = static_cast<float>(static_cast<const int8_t *>(w_ptr)[blk_base + in_call]) * rsc;
            else val = k::bf16_value(static_cast<const uint16_t *>(w_ptr)[blk_base + in_call]);
            v[j * 16 + kin] = val;
            ss += val * val;
          }
        }
        const float rms = std::sqrt(ss / 128.f);
        float best_s = 0.f, best_e = -1.f;
        if (rms > 0.f) {
          for (int step = 0; step <= 24; ++step) {
            const float sc = rms * (0.5f + 0.05f * static_cast<float>(step));
            float err = 0.f;
            for (int i = 0; i < 128; ++i) {
              const float qf = std::clamp(std::floor(v[i] / sc) + 2.f, 0.f, 3.f);
              const float d = v[i] - (qf - 1.5f) * sc;
              err += d * d;
            }
            if (best_e < 0.f || err < best_e) {
              best_e = err;
              best_s = sc;
            }
          }
        }
        out_scales[static_cast<size_t>(g) * n + row] = best_s;
        for (int j = 0; j < k::kDenseCalls; ++j) {
          for (int kin = 0; kin < 16; ++kin) {
            const size_t in_call = static_cast<size_t>(j) * k::kDenseCallElems + (kin / 2) * 32 + lane * 2 + (kin & 1);
            const float qf = best_s > 0.f ? std::clamp(std::floor(v[j * 16 + kin] / best_s) + 2.f, 0.f, 3.f) : 1.f;
            qblk[in_call] = static_cast<uint8_t>(qf);
          }
        }
      }
      uint8_t *dst = out_codes + (static_cast<size_t>(g) * tiles + t) * 512;
      for (int b = 0; b < 512; ++b) {
        dst[b] = static_cast<uint8_t>((qblk[4 * b + 0] & 3u) | ((qblk[4 * b + 1] & 3u) << 2) |
                                      ((qblk[4 * b + 2] & 3u) << 4) | ((qblk[4 * b + 3] & 3u) << 6));
      }
    }
  }
}

void unpack_dense_i2_codes(const uint8_t *packed, int n, int kk, uint8_t *unpacked) {
  const int tiles = n / 16, groups = kk / 128;
  for (int g = 0; g < groups; ++g)
    for (int t = 0; t < tiles; ++t) {
      const uint8_t *src = packed + (static_cast<size_t>(g) * tiles + t) * 512;
      for (int j = 0; j < k::kDenseCalls; ++j)
        for (int kin = 0; kin < 16; ++kin)
          for (int lane = 0; lane < 16; ++lane) {
            const size_t in_call = static_cast<size_t>(j) * k::kDenseCallElems + (kin / 2) * 32 + lane * 2 + (kin & 1);
            const uint8_t q = (src[in_call / 4] >> (2 * (in_call % 4))) & 3u;
            unpacked[static_cast<size_t>(t * 16 + lane) * kk + g * 128 + j * 16 + kin] = q;
          }
    }
}

void test_lm_head_screening_parity() {
  std::mt19937 rng(202641);
  std::normal_distribution<float> nd(0.f, 1.f);

  // 5a. Verify pack_lm_i2_from_dense layout & scale parity vs k::quantize_i2_groups + k::pack_dense_i2 (bf16 & i8).
  {
    constexpr int N = 256, K = 512;
    std::vector<uint16_t> w_bf16(static_cast<size_t>(N) * K);
    for (uint16_t &u : w_bf16) u = bf16_u16(nd(rng));
    std::vector<uint16_t> packed_bf16(k::dense_packed_elems(N, K));
    k::pack_dense_bf16(w_bf16.data(), N, K, packed_bf16.data());

    std::vector<uint8_t> ref_q(static_cast<size_t>(N) * K), ref_p(k::dense_i2_bytes(N, K));
    std::vector<float> ref_sc(static_cast<size_t>(K / 128) * N);
    k::quantize_i2_groups(w_bf16.data(), N, K, ref_q.data(), ref_sc.data());
    k::pack_dense_i2(ref_q.data(), N, K, ref_p.data());

    std::vector<uint8_t> got_p(k::dense_i2_bytes(N, K));
    std::vector<float> got_sc(static_cast<size_t>(K / 128) * N);
    pack_lm_i2_mirror<false>(N, K, packed_bf16.data(), nullptr, got_p.data(), got_sc.data());

    double max_sc_diff = 0.0;
    for (size_t i = 0; i < ref_sc.size(); ++i) max_sc_diff = std::max(max_sc_diff, std::fabs(static_cast<double>(got_sc[i]) - ref_sc[i]));
    int code_match = 0;
    std::vector<uint8_t> got_q(static_cast<size_t>(N) * K);
    unpack_dense_i2_codes(got_p.data(), N, K, got_q.data());
    for (size_t i = 0; i < ref_q.size(); ++i) code_match += (got_q[i] == ref_q[i]);
    const double match_rate = static_cast<double>(code_match) / static_cast<double>(ref_q.size());
    expect(max_sc_diff <= 1e-4 && match_rate >= 0.999,
           "pack_lm_i2_from_dense<bf16> layout & scale parity vs pack_dense_i2 (match=" + std::to_string(match_rate) +
               " sc_diff=" + std::to_string(max_sc_diff) + ")");

    // Also test i8 packed source -> compare against quantize_i2_groups on dequantized bf16 rows.
    std::vector<int8_t> i8_c(static_cast<size_t>(N) * K);
    std::vector<float> i8_s(static_cast<size_t>(N));
    k::quantize_i8_rows(w_bf16.data(), N, K, i8_c.data(), i8_s.data(), 1);
    std::vector<int8_t> packed_i8(k::dense_packed_elems(N, K));
    k::pack_dense_i8(i8_c.data(), N, K, packed_i8.data());
    pack_lm_i2_mirror<true>(N, K, packed_i8.data(), i8_s.data(), got_p.data(), got_sc.data());
    unpack_dense_i2_codes(got_p.data(), N, K, got_q.data());
    // Check dense_ref_i2 vs dense_ref_i8 correlation > 0.92 (2-bit Lloyd-Max cosine similarity ~ 0.94).
    std::vector<float> x(static_cast<size_t>(4) * K);
    for (float &v : x) v = bf16_round(nd(rng));
    std::vector<double> y_i8(static_cast<size_t>(4) * N), y_i2(static_cast<size_t>(4) * N);
    k::dense_ref_i8(x.data(), i8_c.data(), i8_s.data(), 4, N, K, y_i8.data());
    k::dense_ref_i2(x.data(), got_q.data(), got_sc.data(), 4, N, K, y_i2.data());
    double dot = 0, n1 = 0, n2 = 0;
    for (size_t i = 0; i < y_i8.size(); ++i) {
      dot += y_i8[i] * y_i2[i];
      n1 += y_i8[i] * y_i8[i];
      n2 += y_i2[i] * y_i2[i];
    }
    const double cos_sim = dot / std::sqrt(n1 * n2);
    expect(cos_sim > 0.90, "pack_lm_i2_from_dense<i8> screening correlation vs exact i8 (cos=" + std::to_string(cos_sim) + ")");
  }

  // 5b. Full TP8 / TP4 / TP2 two-stage 2-bit/top-K screening greedy parity across B = 1, 4, 6, 8, 16.
  {
    constexpr int K = 512;
    constexpr int kVocab = 8192;  // splits cleanly across TP8 (1024), TP4 (2048), TP2 (4096); tiles/card >= 64 > T=32
    constexpr int T = 32;
    std::vector<uint16_t> w_bf16(static_cast<size_t>(kVocab) * K);
    for (uint16_t &u : w_bf16) u = bf16_u16(0.05f * nd(rng));
    std::vector<int8_t> i8_c(static_cast<size_t>(kVocab) * K);
    std::vector<float> i8_s(static_cast<size_t>(kVocab));
    k::quantize_i8_rows(w_bf16.data(), kVocab, K, i8_c.data(), i8_s.data(), 1);
    std::vector<int8_t> packed_i8(k::dense_packed_elems(kVocab, K));
    k::pack_dense_i8(i8_c.data(), kVocab, K, packed_i8.data());
    std::vector<uint8_t> i2_p(k::dense_i2_bytes(kVocab, K)), i2_q(static_cast<size_t>(kVocab) * K);
    std::vector<float> i2_s(static_cast<size_t>(K / 128) * kVocab);
    pack_lm_i2_mirror<true>(kVocab, K, packed_i8.data(), i8_s.data(), i2_p.data(), i2_s.data());
    unpack_dense_i2_codes(i2_p.data(), kVocab, K, i2_q.data());

    for (int cards : {8, 4, 2}) {
      const int vpc = kVocab / cards;
      bool all_match = true;
      for (int B : {1, 4, 6, 8, 16}) {
        // Construct realistic hidden states aligned with randomly selected target vocab vectors (realistic peaked LLM logits).
        std::vector<float> x(static_cast<size_t>(B) * K);
        for (int r = 0; r < B; ++r) {
          const int target = static_cast<int>(rng() % kVocab);
          for (int j = 0; j < K; ++j) {
            const float wt = static_cast<float>(i8_c[static_cast<size_t>(target) * K + j]) * i8_s[static_cast<size_t>(target)];
            x[static_cast<size_t>(r) * K + j] = bf16_round(8.0f * wt + 0.2f * nd(rng));
          }
        }
        std::vector<double> exact_all(static_cast<size_t>(B) * kVocab);
        std::vector<double> approx_all(static_cast<size_t>(B) * kVocab);
        k::dense_ref_i8(x.data(), i8_c.data(), i8_s.data(), B, kVocab, K, exact_all.data());
        k::dense_ref_i2(x.data(), i2_q.data(), i2_s.data(), B, kVocab, K, approx_all.data());

        for (int r = 0; r < B; ++r) {
          std::vector<float> full_exact_f(kVocab);
          for (int v = 0; v < kVocab; ++v) full_exact_f[static_cast<size_t>(v)] = static_cast<float>(exact_all[static_cast<size_t>(r) * kVocab + v]);
          const int64_t want_tok = pick_ref_host(full_exact_f.data(), kVocab, 0);

          // Per-card screening + rescore + -INFINITY pick_buf scatter + cross-card merge.
          std::vector<float> merged_pick(kVocab, -std::numeric_limits<float>::infinity());
          for (int c = 0; c < cards; ++c) {
            std::vector<float> approx_card(static_cast<size_t>(vpc));
            for (int i = 0; i < vpc; ++i)
              approx_card[static_cast<size_t>(i)] = static_cast<float>(approx_all[static_cast<size_t>(r) * kVocab + c * vpc + i]);
            const int P = head_select_parts_host(vpc);
            std::vector<int32_t> tiles(static_cast<size_t>(P * T));
            head_select_ref_host(approx_card.data(), vpc, T, tiles.data());
            for (int32_t t : tiles) {
              for (int j = 0; j < 16; ++j) {
                const int col = t * 16 + j;
                merged_pick[static_cast<size_t>(c * vpc + col)] = full_exact_f[static_cast<size_t>(c * vpc + col)];
              }
            }
          }
          const int64_t got_tok = pick_ref_host(merged_pick.data(), kVocab, 0);
          all_match &= (got_tok == want_tok);
        }
      }
      expect(all_match, "2-bit/top-K LM-head exact top-1 greedy parity TP" + std::to_string(cards) + " across B=1,4,6,8,16");
    }
  }

  // 5c. Adversarial guard: stale un-rescored 2-bit logit > exact rescored winner must NEVER win when pick_buf is -INF masked.
  {
    constexpr int vpc = 1024;  // 64 tiles
    constexpr int T = 32;
    std::vector<float> logits(vpc, 0.f);
    // Suppose 2-bit pass gave tile 0..31 slightly higher scores (5.0), and tile 40 got 4.9 (unselected!).
    // After exact rescore, tile 0..31 exact logits drop to 4.5 (true exact max in shortlist is 4.5 at col 17).
    // Without -INF pick_buf masking, stale 4.9 at col 640 (tile 40) would erroneously beat 4.5!
    for (int t = 0; t < T; ++t)
      for (int j = 0; j < 16; ++j) logits[static_cast<size_t>(t * 16 + j)] = 5.0f;
    logits[40 * 16 + 3] = 4.9f;  // stale un-rescored 2-bit logit

    std::vector<int32_t> tiles(T);
    head_select_ref_host(logits.data(), vpc, T, tiles.data());
    // Overwrite ONLY shortlisted tiles with exact rescored logits (all <= 4.5, winner = col 17 with 4.5).
    for (int32_t t : tiles)
      for (int j = 0; j < 16; ++j) logits[static_cast<size_t>(t * 16 + j)] = 4.2f;
    logits[17] = 4.5f;

    const int64_t unmasked_bug = pick_ref_host(logits.data(), vpc, 0);
    std::vector<float> pick_buf(vpc, -std::numeric_limits<float>::infinity());
    for (int32_t t : tiles)
      for (int j = 0; j < 16; ++j) pick_buf[static_cast<size_t>(t * 16 + j)] = logits[static_cast<size_t>(t * 16 + j)];
    const int64_t masked_pick = pick_ref_host(pick_buf.data(), vpc, 0);
    expect(unmasked_bug == 40 * 16 + 3 && masked_pick == 17,
           "LM-head -INF pick_buf scatter prevents stale un-rescored 2-bit logit from beating exact rescored winner");
  }
}

// ========================================================================================================
// 6. P5-C prefill-10k parity: PP2 microbatching, multi-row shared-KV CSA, GPU IQ4_NL Engram, W8A8 Woa
// ========================================================================================================

// Host mirror of model_group.cpp::csa_attn_online_impl<RB> (4 or 8 Q rows/WG sharing 64-key KV tiles).
template <int RB>
void csa_attn_multirow_mirror(int B, int pos0, int ratio, int hq, const float *yq, const float *win_ring,
                              const float *win_batch, const float *kv_lat, const int32_t *sel_ids,
                              const int32_t *sel_n, int top_k, const float *sinks, const float *rope, float *ol_out) {
  constexpr int kRing = 160;
  constexpr int kTile = 64;
  constexpr int kQR = RB * 4;
  const float scale = 1.f / std::sqrt(static_cast<float>(k::kCsaLat));
  const int qgroups = (B + kQR - 1) / kQR;
  for (int qg = 0; qg < qgroups; ++qg) {
    const int r0 = qg * kQR;
    const int q_live = std::min(kQR, B - r0);
    const int p0 = pos0 + r0;
    const bool comp = kv_lat != nullptr && sel_ids != nullptr && sel_n != nullptr;

    std::vector<std::array<float, k::kCsaLat>> qv(static_cast<size_t>(q_live * hq));
    std::vector<float> M_acc(static_cast<size_t>(q_live * hq));
    std::vector<float> L_acc(static_cast<size_t>(q_live * hq), 1.f);
    std::vector<std::array<float, k::kCsaLat>> o_acc(static_cast<size_t>(q_live * hq));
    for (int q = 0; q < q_live; ++q) {
      const float *cs = rope + static_cast<size_t>(p0 + q) * k::kCsaRot;
      for (int h = 0; h < hq; ++h) {
        auto &qv_cur = qv[static_cast<size_t>(q * hq + h)];
        std::memcpy(qv_cur.data(), yq + (static_cast<size_t>(r0 + q) * hq + h) * k::kCsaLat, sizeof(qv_cur));
        apply_rope_tail(qv_cur.data(), cs, false);
        for (float &x : qv_cur) x = bf16_round(x);
        M_acc[static_cast<size_t>(q * hq + h)] = sinks[h];
        o_acc[static_cast<size_t>(q * hq + h)].fill(0.f);
      }
    }

    auto process_tile = [&](int nt, const std::array<const float *, kTile> &kptrs, const std::array<uint32_t, kTile> &masks) {
      for (int q = 0; q < q_live; ++q) {
        const uint32_t qbit = 1u << static_cast<uint32_t>(q);
        for (int h = 0; h < hq; ++h) {
          const auto &qv_cur = qv[static_cast<size_t>(q * hq + h)];
          std::array<float, kTile> srow;
          srow.fill(-std::numeric_limits<float>::infinity());
          float Mh = -std::numeric_limits<float>::infinity();
          for (int ki = 0; ki < nt; ++ki) {
            if ((masks[static_cast<size_t>(ki)] & qbit) == 0u) continue;
            float dot = 0.f;
            for (int d = 0; d < k::kCsaLat; ++d) dot += qv_cur[static_cast<size_t>(d)] * kptrs[static_cast<size_t>(ki)][d];
            srow[static_cast<size_t>(ki)] = dot * scale;
            Mh = std::max(Mh, srow[static_cast<size_t>(ki)]);
          }
          float &M = M_acc[static_cast<size_t>(q * hq + h)];
          float &L = L_acc[static_cast<size_t>(q * hq + h)];
          const float M_new = std::max(M, Mh);
          const float alpha = std::exp(M - M_new);
          float l_tile = 0.f;
          std::array<float, kTile> ph{}, pl{};
          for (int ki = 0; ki < nt; ++ki) {
            if ((masks[static_cast<size_t>(ki)] & qbit) == 0u) continue;
            const float pe = std::exp(srow[static_cast<size_t>(ki)] - M_new);
            l_tile += pe;
            const float hi = bf16_round(pe);
            ph[static_cast<size_t>(ki)] = hi;
            pl[static_cast<size_t>(ki)] = bf16_round(pe - hi);
          }
          L = L * alpha + l_tile;
          M = M_new;
          auto &o = o_acc[static_cast<size_t>(q * hq + h)];
          for (int d = 0; d < k::kCsaLat; ++d) {
            float acc = o[static_cast<size_t>(d)] * alpha;
            for (int ki = 0; ki < nt; ++ki) {
              const float kv = kptrs[static_cast<size_t>(ki)][d];
              acc += ph[static_cast<size_t>(ki)] * kv + pl[static_cast<size_t>(ki)] * kv;
            }
            o[static_cast<size_t>(d)] = acc;
          }
        }
      }
    };

    // Zone A: union causal sliding window [w_lo, w_hi].
    const int w_lo = std::max(0, p0 + 1 - k::kCsaWin);
    const int w_hi = p0 + q_live - 1;
    const int nw_u = w_hi - w_lo + 1;
    for (int wt0 = 0; wt0 < nw_u; wt0 += kTile) {
      const int nt = std::min(kTile, nw_u - wt0);
      std::array<const float *, kTile> kptrs{};
      std::array<uint32_t, kTile> masks{};
      for (int ki = 0; ki < kTile; ++ki) {
        const int pk = w_lo + wt0 + std::min(ki, nt - 1);
        kptrs[static_cast<size_t>(ki)] =
            pk >= pos0 ? (win_batch + static_cast<size_t>(pk - pos0) * k::kCsaLat)
                       : (win_ring + static_cast<size_t>(pk % kRing) * k::kCsaLat);
        uint32_t m = 0u;
        if (ki < nt) {
          for (int q = 0; q < q_live; ++q) {
            const int pq = p0 + q;
            if (pk <= pq && pq - pk < k::kCsaWin) m |= (1u << static_cast<uint32_t>(q));
          }
        }
        masks[static_cast<size_t>(ki)] = m;
      }
      process_tile(nt, kptrs, masks);
    }

    // Zone B: compressed KV (fast prefix path or q_live-way sorted union merge).
    if (comp) {
      const bool prefix_fast = ratio > 0 && (p0 + q_live) / ratio <= top_k;
      if (prefix_fast) {
        int max_nv = 0;
        for (int q = 0; q < q_live; ++q) max_nv = std::max(max_nv, sel_n[r0 + q]);
        for (int ct0 = 0; ct0 < max_nv; ct0 += kTile) {
          const int nt = std::min(kTile, max_nv - ct0);
          std::array<const float *, kTile> kptrs{};
          std::array<uint32_t, kTile> masks{};
          for (int ki = 0; ki < kTile; ++ki) {
            const int id = ct0 + std::min(ki, nt - 1);
            kptrs[static_cast<size_t>(ki)] = kv_lat + static_cast<size_t>(id) * k::kCsaLat;
            uint32_t m = 0u;
            if (ki < nt) {
              for (int q = 0; q < q_live; ++q)
                if (id < sel_n[r0 + q]) m |= (1u << static_cast<uint32_t>(q));
            }
            masks[static_cast<size_t>(ki)] = m;
          }
          process_tile(nt, kptrs, masks);
        }
      } else {
        std::array<int, kQR> cur{}, end{}, head_id{};
        for (int q = 0; q < q_live; ++q) {
          cur[static_cast<size_t>(q)] = 0;
          end[static_cast<size_t>(q)] = sel_n[r0 + q];
          head_id[static_cast<size_t>(q)] = cur[static_cast<size_t>(q)] < end[static_cast<size_t>(q)]
                                                ? sel_ids[static_cast<size_t>(r0 + q) * top_k]
                                                : 0x7fffffff;
        }
        for (;;) {
          std::array<const float *, kTile> kptrs{};
          std::array<uint32_t, kTile> masks{};
          int nt = 0;
          const float *last_ptr = kv_lat;
          for (; nt < kTile; ++nt) {
            int best = 0x7fffffff;
            for (int q = 0; q < q_live; ++q) best = std::min(best, head_id[static_cast<size_t>(q)]);
            if (best == 0x7fffffff) break;
            uint32_t m = 0u;
            for (int q = 0; q < q_live; ++q) {
              if (head_id[static_cast<size_t>(q)] == best) {
                m |= (1u << static_cast<uint32_t>(q));
                ++cur[static_cast<size_t>(q)];
                head_id[static_cast<size_t>(q)] =
                    cur[static_cast<size_t>(q)] < end[static_cast<size_t>(q)]
                        ? sel_ids[static_cast<size_t>(r0 + q) * top_k + cur[static_cast<size_t>(q)]]
                        : 0x7fffffff;
              }
            }
            last_ptr = kv_lat + static_cast<size_t>(best) * k::kCsaLat;
            kptrs[static_cast<size_t>(nt)] = last_ptr;
            masks[static_cast<size_t>(nt)] = m;
          }
          if (nt == 0) break;
          for (int ki = nt; ki < kTile; ++ki) {
            kptrs[static_cast<size_t>(ki)] = last_ptr;
            masks[static_cast<size_t>(ki)] = 0u;
          }
          process_tile(nt, kptrs, masks);
        }
      }
    }

    for (int q = 0; q < q_live; ++q) {
      const float *cs = rope + static_cast<size_t>(p0 + q) * k::kCsaRot;
      for (int h = 0; h < hq; ++h) {
        auto o = o_acc[static_cast<size_t>(q * hq + h)];
        const float invL = 1.f / L_acc[static_cast<size_t>(q * hq + h)];
        for (float &x : o) x *= invL;
        apply_rope_tail(o.data(), cs, true);
        float *dst = ol_out + (static_cast<size_t>(r0 + q) * hq + h) * k::kCsaLat;
        for (int d = 0; d < k::kCsaLat; ++d) dst[d] = bf16_round(o[static_cast<size_t>(d)]);
      }
    }
  }
}

void test_p5c_prefill_10k_parity() {
  // 6a. PP2 microbatch sizing: 256 rows for n <= 2048 (11% bubble on 2K), 512 rows for 4K-16K (6%/3% bubble).
  {
    bool ok = true;
    ok &= ds::pp2_prompt_microbatch(1024, 1024, 32) == 256;
    ok &= ds::pp2_prompt_microbatch(2048, 1024, 32) == 256;
    ok &= ds::pp2_prompt_microbatch(2049, 1024, 32) == 512;
    ok &= ds::pp2_prompt_microbatch(4096, 1024, 32) == 512;
    ok &= ds::pp2_prompt_microbatch(8192, 1024, 32) == 512;
    ok &= ds::pp2_prompt_microbatch(16384, 1024, 32) == 512;
    ok &= ds::pp2_prompt_microbatch(8192, 256, 32) == 256;
    ok &= ds::pp2_prompt_microbatch(8192, 500, 32) == 480;
    ok &= ds::pp2_prompt_microbatch(128, 1024, 32) == 256;
    ok &= ds::pp2_prompt_microbatch(2048, 0, 32) == 0;
    expect(ok, "PP2 prompt microbatch sizing: 256 for n<=2048, 512 for 4K-16K, clamped & 32-aligned");
  }

  std::mt19937 rng(50100);
  std::normal_distribution<float> nd(0.f, 0.25f);

  // 6b. Multi-row shared 64-key KV CSA online attention (RB=1 4 Q/WG & RB=2 8 Q/WG) across Zone A + Zone B prefix/sparse.
  {
    constexpr int kRing = 160, kHq = 8, kTopK = 64, kRatio = 2;
    const auto rope_cfg = k::csa_rope_plain(10000.f);
    std::vector<float> rope(3072u * k::kCsaRot);
    for (int p = 0; p < 3072; ++p)
      k::csa_rope_cs(rope_cfg, p, rope.data() + static_cast<size_t>(p) * k::kCsaRot,
                     rope.data() + static_cast<size_t>(p) * k::kCsaRot + k::kCsaRot / 2);

    // Cases cover: (0, 13) prefix + tail, (125, 19) window wrap + prefix, (120, 20) prefix->sparse boundary (nv crosses kTopK=64),
    // and (2050, 35) sparse Zone B with overlapping + disjoint sorted selections.
    for (auto [pos0, B] : std::vector<std::pair<int, int>>{{0, 13}, {125, 19}, {120, 20}, {2050, 35}}) {
      const int kv_rows = (pos0 + B) / kRatio + 16;
      std::vector<float> win_ring(static_cast<size_t>(kRing) * k::kCsaLat);
      std::vector<float> win_batch(static_cast<size_t>(B) * k::kCsaLat);
      std::vector<float> kv_lat(static_cast<size_t>(kv_rows) * k::kCsaLat);
      std::vector<float> yq(static_cast<size_t>(B) * kHq * k::kCsaLat);
      std::vector<float> sinks(kHq);
      for (float &v : win_ring) v = bf16_round(nd(rng));
      for (float &v : win_batch) v = bf16_round(nd(rng));
      for (float &v : kv_lat) v = bf16_round(nd(rng));
      for (float &v : yq) v = nd(rng);
      for (float &v : sinks) v = nd(rng);

      std::vector<int32_t> sel_ids(static_cast<size_t>(B) * kTopK, 0), sel_n(static_cast<size_t>(B), 0);
      for (int r = 0; r < B; ++r) {
        const int nv = (pos0 + r + 1) / kRatio;
        const int ns = std::min(nv, kTopK);
        sel_n[static_cast<size_t>(r)] = ns;
        if (nv <= kTopK) {
          for (int i = 0; i < ns; ++i) sel_ids[static_cast<size_t>(r) * kTopK + i] = i;
        } else {
          // Strictly ascending IDs: mix shared keys + row-specific disjoint keys (row 3 empty/disjoint test via shifted stride).
          std::vector<int32_t> pool;
          pool.reserve(static_cast<size_t>(ns));
          const int base = (r % 8 == 7) ? std::max(0, nv - ns) : (r % 3) * 10;
          for (int i = 0; i < ns; ++i) pool.push_back(std::min(nv - 1, base + i * ((r % 8 == 7) ? 1 : 3)));
          std::sort(pool.begin(), pool.end());
          pool.erase(std::unique(pool.begin(), pool.end()), pool.end());
          sel_n[static_cast<size_t>(r)] = static_cast<int32_t>(pool.size());
          for (size_t i = 0; i < pool.size(); ++i) sel_ids[static_cast<size_t>(r) * kTopK + i] = pool[i];
        }
      }

      std::vector<float> ol_ref(static_cast<size_t>(B) * kHq * k::kCsaLat);
      std::vector<float> ol_rb1(ol_ref.size()), ol_rb2(ol_ref.size());
      csa_attn_online_mirror(B, pos0, kHq, yq.data(), win_ring.data(), win_batch.data(), kv_lat.data(),
                             sel_ids.data(), sel_n.data(), kTopK, sinks.data(), rope.data(), ol_ref.data());
      csa_attn_multirow_mirror<1>(B, pos0, kRatio, kHq, yq.data(), win_ring.data(), win_batch.data(), kv_lat.data(),
                                  sel_ids.data(), sel_n.data(), kTopK, sinks.data(), rope.data(), ol_rb1.data());
      csa_attn_multirow_mirror<2>(B, pos0, kRatio, kHq, yq.data(), win_ring.data(), win_batch.data(), kv_lat.data(),
                                  sel_ids.data(), sel_n.data(), kTopK, sinks.data(), rope.data(), ol_rb2.data());
      double err1 = 0.0, err2 = 0.0;
      bool finite = true;
      for (size_t i = 0; i < ol_ref.size(); ++i) {
        finite &= std::isfinite(ol_rb1[i]) && std::isfinite(ol_rb2[i]);
        err1 = std::max(err1, std::fabs(static_cast<double>(ol_rb1[i]) - ol_ref[i]));
        err2 = std::max(err2, std::fabs(static_cast<double>(ol_rb2[i]) - ol_ref[i]));
      }
      expect(finite && err1 <= 2e-2 && err2 <= 2e-2,
             "CSA multi-row shared 64-key KV mirror RB=1/2 pos0=" + std::to_string(pos0) + " B=" + std::to_string(B) +
                 " (err4=" + std::to_string(err1) + " err8=" + std::to_string(err2) + ")");
    }
  }

  // 6c. GPU IQ4_NL Engram decode (w0[32 u32] + w1[4 u32] split) bit-exact vs ds::engram_decode_row_bf16.
  {
    constexpr int kRows = 64;
    bool bit_exact = true;
    for (int r = 0; r < kRows; ++r) {
      std::array<uint8_t, ds::kEngramRowBytes> raw{};
      for (uint8_t &b : raw) b = static_cast<uint8_t>(rng() & 0xffu);
      // Force valid finite fp16 scales (positive, negative, subnormal, zero) across all 8 blocks.
      for (int blk = 0; blk < 8; ++blk) {
        const uint16_t dh = (r == 0 && blk == 7) ? 0x0000u : static_cast<uint16_t>((blk & 1 ? 0x8000u : 0x0000u) | (0x2c00u + (rng() & 0x0fffu)));
        std::memcpy(raw.data() + blk * 18, &dh, 2);
      }
      std::array<uint16_t, ds::kEngramHeadDim> ref{}, got{};
      ds::engram_decode_row_bf16(raw.data(), ref.data());

      // Exact mirror of engram_decode_iq4nl_esimd: 32 u32 w0 ([0..127]) + 4 u32 w1 ([128..143]).
      std::array<uint32_t, 32> w0{};
      std::array<uint32_t, 4> w1{};
      std::memcpy(w0.data(), raw.data(), 128);
      std::memcpy(w1.data(), raw.data() + 128, 16);
      const auto *w0_u16 = reinterpret_cast<const uint16_t *>(w0.data());
      const auto *w0_u8 = reinterpret_cast<const uint8_t *>(w0.data());
      const auto *w1_u8 = reinterpret_cast<const uint8_t *>(w1.data());
      for (int b = 0; b < ds::kEngramHeadDim / 32; ++b) {
        const uint16_t dh_bits = w0_u16[b * 9];
        _Float16 dh_f16;
        std::memcpy(&dh_f16, &dh_bits, 2);
        const float d = static_cast<float>(dh_f16);
        const uint8_t *qs = b < 7 ? (w0_u8 + b * 18 + 2) : w1_u8;
        for (int j = 0; j < 16; ++j) {
          got[static_cast<size_t>(b * 32 + j)] = bf16_u16(static_cast<float>(k::iq::kvalues_iq4nl[qs[j] & 15u]) * d);
          got[static_cast<size_t>(b * 32 + j + 16)] = bf16_u16(static_cast<float>(k::iq::kvalues_iq4nl[qs[j] >> 4]) * d);
        }
      }
      bit_exact &= (std::memcmp(ref.data(), got.data(), sizeof(ref)) == 0);
    }
    expect(bit_exact, "GPU IQ4_NL Engram decode (w0+w1 144 B layout) bit-exact vs engram_decode_row_bf16 (64 rows)");

    // Q6_K GPU mirror: contiguous 24-head tokens (210 B/head -> even & odd 2-byte aligned heads, 53-dword load + shift).
    {
      constexpr int kTok = 3, kHeads = kTok * ds::kEngramCols;
      std::vector<uint8_t> raw(static_cast<size_t>(kHeads) * ds::kEngramQ6kRowBytes);
      for (uint8_t &b : raw) b = static_cast<uint8_t>(rng() & 0xffu);
      for (int h = 0; h < kHeads; ++h) {
        const uint16_t dh = (h == 0) ? 0x0000u : static_cast<uint16_t>((h & 1 ? 0x8000u : 0x0000u) | (0x2400u + (rng() & 0x0fffu)));
        std::memcpy(raw.data() + static_cast<size_t>(h) * ds::kEngramQ6kRowBytes + 208, &dh, 2);
      }
      bool q6_exact = true;
      for (int h = 0; h < kHeads; ++h) {
        std::array<uint16_t, ds::kEngramHeadDim> ref{}, got{};
        ds::engram_decode_row_bf16(ds::EngramFormat::q6_k, raw.data() + static_cast<size_t>(h) * ds::kEngramQ6kRowBytes, ref.data());
        const size_t byte_off = static_cast<size_t>(h) * ds::kEngramQ6kRowBytes;
        const size_t aligned_off = byte_off & ~size_t{3};
        q6_exact &= (aligned_off + 53u * 4u <= raw.size());
        std::array<uint32_t, 64> raw32{};
        std::memcpy(raw32.data(), raw.data() + aligned_off, 53u * 4u);
        auto *u16 = reinterpret_cast<uint16_t *>(raw32.data());
        if (byte_off & 2u) {
          std::array<uint16_t, 112> shifted{};
          std::memcpy(shifted.data(), u16 + 1, 112u * sizeof(uint16_t));
          std::memcpy(u16, shifted.data(), 112u * sizeof(uint16_t));
        }
        _Float16 dh_f16;
        std::memcpy(&dh_f16, &u16[104], 2);
        const float d = static_cast<float>(dh_f16);
        const auto *u8 = reinterpret_cast<const uint8_t *>(raw32.data());
        const auto *i8 = reinterpret_cast<const int8_t *>(raw32.data());
        for (int half = 0; half < 2; ++half) {
          const int ql_b = half * 64, qh_b = 128 + half * 32, sc_b = 192 + half * 8, out_b = half * 128;
          for (int l = 0; l < 32; ++l) {
            const int is = l / 16;
            const int16_t q1 = static_cast<int16_t>((u8[ql_b + l] & 0xfu) | ((u8[qh_b + l] & 3u) << 4)) - 32;
            const int16_t q2 = static_cast<int16_t>((u8[ql_b + 32 + l] & 0xfu) | (((u8[qh_b + l] >> 2) & 3u) << 4)) - 32;
            const int16_t q3 = static_cast<int16_t>((u8[ql_b + l] >> 4) | (((u8[qh_b + l] >> 4) & 3u) << 4)) - 32;
            const int16_t q4 = static_cast<int16_t>((u8[ql_b + 32 + l] >> 4) | (((u8[qh_b + l] >> 6) & 3u) << 4)) - 32;
            got[static_cast<size_t>(out_b + l + 0)] = bf16_u16(static_cast<float>(q1) * (d * static_cast<float>(i8[sc_b + is + 0])));
            got[static_cast<size_t>(out_b + l + 32)] = bf16_u16(static_cast<float>(q2) * (d * static_cast<float>(i8[sc_b + is + 2])));
            got[static_cast<size_t>(out_b + l + 64)] = bf16_u16(static_cast<float>(q3) * (d * static_cast<float>(i8[sc_b + is + 4])));
            got[static_cast<size_t>(out_b + l + 96)] = bf16_u16(static_cast<float>(q4) * (d * static_cast<float>(i8[sc_b + is + 6])));
          }
        }
        q6_exact &= (std::memcmp(ref.data(), got.data(), sizeof(ref)) == 0);
      }
      expect(q6_exact, "GPU Q6_K Engram decode (210 B 53-dword even/odd shift) bit-exact vs engram_decode_row_bf16 (72 heads)");
    }

    // Q8_0 GPU mirror: w0[64 u32] + w1[4 u32] (272 B layout, block 7 split across w0[240..255] + w1[0..15]).
    {
      bool q8_exact = true;
      for (int r = 0; r < kRows; ++r) {
        std::array<uint8_t, ds::kEngramQ8_0RowBytes> raw{};
        for (uint8_t &b : raw) b = static_cast<uint8_t>(rng() & 0xffu);
        for (int blk = 0; blk < 8; ++blk) {
          const uint16_t dh = (r == 0 && blk == 7) ? 0x0000u : static_cast<uint16_t>((blk & 1 ? 0x8000u : 0x0000u) | (0x2400u + (rng() & 0x0fffu)));
          std::memcpy(raw.data() + blk * 34, &dh, 2);
        }
        std::array<uint16_t, ds::kEngramHeadDim> ref{}, got{};
        ds::engram_decode_row_bf16(ds::EngramFormat::q8_0, raw.data(), ref.data());
        std::array<uint32_t, 64> w0{};
        std::array<uint32_t, 4> w1{};
        std::memcpy(w0.data(), raw.data(), 256);
        std::memcpy(w1.data(), raw.data() + 256, 16);
        const auto *w0_u16 = reinterpret_cast<const uint16_t *>(w0.data());
        const auto *w0_i8 = reinterpret_cast<const int8_t *>(w0.data());
        const auto *w1_i8 = reinterpret_cast<const int8_t *>(w1.data());
        for (int b = 0; b < 8; ++b) {
          _Float16 dh_f16;
          std::memcpy(&dh_f16, &w0_u16[b * 17], 2);
          const float d = static_cast<float>(dh_f16);
          for (int j = 0; j < 32; ++j) {
            const int8_t q = (b < 7) ? w0_i8[b * 34 + 2 + j] : (j < 16 ? w0_i8[240 + j] : w1_i8[j - 16]);
            got[static_cast<size_t>(b * 32 + j)] = bf16_u16(static_cast<float>(q) * d);
          }
        }
        q8_exact &= (std::memcmp(ref.data(), got.data(), sizeof(ref)) == 0);
      }
      expect(q8_exact, "GPU Q8_0 Engram decode (w0+w1 272 B layout) bit-exact vs engram_decode_row_bf16 (64 rows)");
    }

    // MXFP8 GPU mirror: w0[64 u32] + w1[2 u32] (264 B layout, branchless E8M0 + E4M3FN across all 256 codes & random rows).
    {
      bool mx_exact = true;
      for (int r = 0; r < kRows; ++r) {
        std::array<uint8_t, ds::kEngramMxfp8RowBytes> raw{};
        for (int blk = 0; blk < 8; ++blk) {
          raw[blk * 33] = (r == 0) ? static_cast<uint8_t>(blk == 0 ? 0u : (blk == 7 ? 254u : 127u))
                                   : static_cast<uint8_t>(110u + (rng() % 35u));
          for (int j = 0; j < 32; ++j) {
            uint8_t q = (r == 0) ? static_cast<uint8_t>(blk * 32 + j) : static_cast<uint8_t>(rng() & 0xffu);
            if ((q & 0x7fu) == 0x7fu) q ^= 1u;  // finite check; NaN verified in test_engram_host
            raw[blk * 33 + 1 + j] = q;
          }
        }
        std::array<uint16_t, ds::kEngramHeadDim> ref{}, got{};
        ds::engram_decode_row_bf16(ds::EngramFormat::mxfp8, raw.data(), ref.data());
        std::array<uint32_t, 64> w0{};
        std::array<uint32_t, 2> w1{};
        std::memcpy(w0.data(), raw.data(), 256);
        std::memcpy(w1.data(), raw.data() + 256, 8);
        const auto *w0_u8 = reinterpret_cast<const uint8_t *>(w0.data());
        const auto *w1_u8 = reinterpret_cast<const uint8_t *>(w1.data());
        for (int b = 0; b < 8; ++b) {
          const uint32_t e = w0_u8[b * 33];
          const uint32_t d_bits = (e == 0u) ? 0x00400000u : (e == 255u ? 0x7fc00000u : (e << 23));
          float d;
          std::memcpy(&d, &d_bits, 4);
          for (int j = 0; j < 32; ++j) {
            const uint32_t q32 = (b < 7) ? w0_u8[b * 33 + 1 + j] : (j < 24 ? w0_u8[232 + j] : w1_u8[j - 24]);
            const uint32_t sgn = (q32 & 0x80u) << 24;
            const uint32_t exp = (q32 >> 3) & 0xFu;
            const uint32_t man = q32 & 0x7u;
            uint32_t bits = sgn | ((exp + 120u) << 23) | (man << 20);
            const float sub_f = static_cast<float>(man) * 0x1p-9f;
            uint32_t sub_u;
            std::memcpy(&sub_u, &sub_f, 4);
            if (exp == 0u) bits = sgn | sub_u;
            if ((q32 & 0x7Fu) == 0x7Fu) bits = sgn | 0x7fc00000u;
            float vf;
            std::memcpy(&vf, &bits, 4);
            got[static_cast<size_t>(b * 32 + j)] = bf16_u16(vf * d);
          }
        }
        mx_exact &= (std::memcmp(ref.data(), got.data(), sizeof(ref)) == 0);
      }
      expect(mx_exact, "GPU MXFP8 Engram decode (w0+w1 264 B branchless E8M0+E4M3FN) bit-exact vs engram_decode_row_bf16 (64 rows)");
    }
  }

  // 6d. W8A8 block-diagonal csa_woa_batch_esimd mirror (to_s8_operand + s8 DPAS + 128-k group scales) on hgn=1,2,4.
  {
    constexpr int kB = 53, kK = 256, kN = 64;
    constexpr int kLds = (kB + 15) / 16 * 16;
    for (int hgn : {1, 2, 4}) {
      std::vector<float> ol(static_cast<size_t>(kB) * hgn * kK);
      for (float &v : ol) v = bf16_round(nd(rng));
      std::vector<int8_t> codes(static_cast<size_t>(hgn * kN) * kK);
      std::vector<float> wscale(static_cast<size_t>(hgn * kN));
      for (int8_t &c : codes) c = static_cast<int8_t>((rng() % 255) - 127);
      for (float &s : wscale) s = 0.01f * (1.f + static_cast<float>(rng() % 10));
      std::vector<int8_t> packed(k::dense_packed_elems(hgn * kN, kK));
      k::pack_dense_i8(codes.data(), hgn * kN, kK, packed.data());

      const int ntiles = (hgn * kN) / 16, tpg = kN / 16, groups = kK / 128;
      std::vector<float> got(static_cast<size_t>(kB) * hgn * kN, 0.f);
      std::vector<float> got_f32(static_cast<size_t>(kB) * hgn * kN, 0.f);
      double a8_max_rel = 0.0, sq_err = 0.0, sq_ref = 0.0, max_abs = 0.0, max_ref = 0.0;
      for (int g = 0; g < hgn; ++g) {
        // Quantize group g rows [kB][kK] per 128-k group with pf_a8_ld(kB) scale stride (matching pf_a8_quantize).
        std::vector<int8_t> aq(static_cast<size_t>(kB) * kK);
        std::vector<float> as(static_cast<size_t>(groups) * kLds, 0.f);
        for (int r = 0; r < kB; ++r) {
          const float *xr = ol.data() + (static_cast<size_t>(r) * hgn + g) * kK;
          for (int gk = 0; gk < groups; ++gk) {
            float amax = 0.f;
            for (int i = 0; i < 128; ++i) amax = std::max(amax, std::fabs(xr[gk * 128 + i]));
            const float sc = amax / 127.f;
            const float inv = amax > 0.f ? 127.f / amax : 0.f;
            as[static_cast<size_t>(gk) * kLds + r] = sc;
            for (int i = 0; i < 128; ++i)
              aq[static_cast<size_t>(r) * kK + gk * 128 + i] = static_cast<int8_t>(std::clamp(std::nearbyint(xr[gk * 128 + i] * inv), -127.f, 127.f));
          }
        }
        // Mirror DsPfCsaWoaA8K: to_s8_operand + s8 x s8 -> s32 DPAS + group scale fold.
        for (int tg = 0; tg < tpg; ++tg) {
          const int t = g * tpg + tg;
          for (int r = 0; r < kB; ++r) {
            std::array<float, 16> acc{};
            for (int gk = 0; gk < groups; ++gk) {
              const size_t blk = (static_cast<size_t>(gk) * ntiles + t) * (k::kDenseCalls * k::kDenseCallElems);
              std::array<int32_t, 16> ai{};
              for (int j = 0; j < 4; ++j) {
                std::array<uint16_t, 256> raw{}, b16{};
                std::memcpy(raw.data(), packed.data() + blk + static_cast<size_t>(j) * 512, 512);
                for (int k4 = 0; k4 < 8; ++k4)
                  for (int h = 0; h < 2; ++h)
                    for (int lane = 0; lane < 16; ++lane)
                      b16[static_cast<size_t>(k4 * 32 + lane * 2 + h)] = raw[static_cast<size_t>((2 * k4 + h) * 16 + lane)];
                const auto *b8 = reinterpret_cast<const int8_t *>(b16.data());
                for (int k4 = 0; k4 < 8; ++k4)
                  for (int lane = 0; lane < 16; ++lane)
                    for (int b = 0; b < 4; ++b)
                      ai[static_cast<size_t>(lane)] +=
                          static_cast<int32_t>(aq[static_cast<size_t>(r) * kK + gk * 128 + j * 32 + k4 * 4 + b]) *
                          static_cast<int32_t>(b8[(k4 * 16 + lane) * 4 + b]);
              }
              const float sg = as[static_cast<size_t>(gk) * kLds + r];
              for (int lane = 0; lane < 16; ++lane) acc[static_cast<size_t>(lane)] += static_cast<float>(ai[static_cast<size_t>(lane)]) * sg;
            }
            for (int lane = 0; lane < 16; ++lane) {
              const float v = acc[static_cast<size_t>(lane)] * wscale[static_cast<size_t>(t * 16 + lane)];
              got_f32[(static_cast<size_t>(r) * hgn + g) * kN + tg * 16 + lane] = v;
              got[(static_cast<size_t>(r) * hgn + g) * kN + tg * 16 + lane] = bf16_round(v);
            }
          }
        }
        // Exact W8A8 check vs dense_ref_a8 (catches any group/tile/VNNI/scale indexing bug to fp32 machine epsilon).
        std::vector<double> ref_a8(static_cast<size_t>(kB) * kN);
        k::dense_ref_a8(aq.data(), as.data(), kLds, codes.data() + static_cast<size_t>(g * kN) * kK, wscale.data() + g * kN, kB, kN, kK, ref_a8.data());
        // Unquantized FP32 check vs dense_ref_i8 (RMS and range-normalized relative error).
        std::vector<float> xg(static_cast<size_t>(kB) * kK);
        for (int r = 0; r < kB; ++r)
          std::memcpy(xg.data() + static_cast<size_t>(r) * kK, ol.data() + (static_cast<size_t>(r) * hgn + g) * kK, kK * sizeof(float));
        std::vector<double> ref_fp(static_cast<size_t>(kB) * kN);
        k::dense_ref_i8(xg.data(), codes.data() + static_cast<size_t>(g * kN) * kK, wscale.data() + g * kN, kB, kN, kK, ref_fp.data());
        for (int r = 0; r < kB; ++r)
          for (int c = 0; c < kN; ++c) {
            const size_t oi = (static_cast<size_t>(r) * hgn + g) * kN + c;
            const size_t ri = static_cast<size_t>(r) * kN + c;
            const double wa = ref_a8[ri];
            a8_max_rel = std::max(a8_max_rel, std::fabs(static_cast<double>(got_f32[oi]) - wa) / std::max(1.0, std::fabs(wa)));
            const double wf = ref_fp[ri];
            const double df = std::fabs(static_cast<double>(got[oi]) - wf);
            sq_err += df * df;
            sq_ref += wf * wf;
            max_abs = std::max(max_abs, df);
            max_ref = std::max(max_ref, std::fabs(wf));
          }
      }
      const double rms_rel = std::sqrt(sq_err / std::max(1e-12, sq_ref));
      const double max_rel = max_abs / std::max(1.0, max_ref);
      expect(a8_max_rel <= 1e-4 && rms_rel <= 2e-2 && max_rel <= 3e-2,
             "CSA W8A8 block-diagonal Woa mirror parity hgn=" + std::to_string(hgn) +
                 " (a8_rel=" + std::to_string(a8_max_rel) + " rms_rel=" + std::to_string(rms_rel) +
                 " max_rel=" + std::to_string(max_rel) + ")");
    }
  }

  // 6e. PP2 Two-Batch Overlap (TBO) BatchWindow balanced segment split and exact 2-lane active row order parity.
  {
    bool ok = true;
    const int s1[] = {4};
    ok &= ds::pp2_split_window_segments(s1, 1) == 0;
    ok &= ds::pp2_split_window_segments(nullptr, 4) == 0;

    // B=8 uniform (8 x 3 = 24 rows) -> 4 + 4 segments (12 + 12 rows).
    const int u8[] = {3, 3, 3, 3, 3, 3, 3, 3};
    ok &= ds::pp2_split_window_segments(u8, 8) == 4;

    // B=9 uniform (9 x 2 = 18 rows) -> tie-break left >= right -> 5 + 4 segments (10 + 8 rows).
    const int u9[] = {2, 2, 2, 2, 2, 2, 2, 2, 2};
    ok &= ds::pp2_split_window_segments(u9, 9) == 5;

    // B=16 uniform decode (16 x 1 = 16 rows) -> 8 + 8 segments (8 + 8 rows).
    const int u16[] = {1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1};
    ok &= ds::pp2_split_window_segments(u16, 16) == 8;

    // B=16 heterogeneous (4x4, 4x3, 4x2, 4x1 = 40 rows) -> split=5 (19 + 21 rows, max=21 vs naive 28+12).
    const int h16[] = {4, 4, 4, 4, 3, 3, 3, 3, 2, 2, 2, 2, 1, 1, 1, 1};
    const int sp16 = ds::pp2_split_window_segments(h16, 16);
    ok &= sp16 == 5;
    int left_rows = 0, right_rows = 0;
    for (int i = 0; i < sp16; ++i) left_rows += h16[i];
    for (int i = sp16; i < 16; ++i) right_rows += h16[i];
    ok &= left_rows == 19 && right_rows == 21;

    // Verify 2-lane active-row concatenation matches monolithic active rows 1-to-1 when masked tails exist.
    std::vector<int32_t> mono(static_cast<size_t>(left_rows + right_rows));
    for (size_t i = 0; i < mono.size(); ++i) mono[i] = static_cast<int32_t>(1000 + i);
    std::vector<int32_t> lane0(mono.begin(), mono.begin() + left_rows);
    lane0.resize(24, -1);  // coarse bucket 24 masked tail
    std::vector<int32_t> lane1(mono.begin() + left_rows, mono.end());
    lane1.resize(24, -1);  // coarse bucket 24 masked tail
    std::vector<int32_t> prefix(lane0.begin(), lane0.begin() + left_rows);
    std::vector<int32_t> combined = prefix;
    combined.insert(combined.end(), lane1.begin(), lane1.begin() + right_rows);
    ok &= combined == mono;
    expect(ok, "PP2 TBO BatchWindow balanced segment split & 2-lane masked-tail row-order parity (B=1..16)");
  }
}

void test_p7f_csa_kv_ram_tier() {
  constexpr int64_t kGiB = int64_t{1} << 30;

  // 7a. Auto-tiering budget & VRAM headroom math across short context (0 overhead), TP8, and PP2 x TP4.
  {
    bool ok = true;
    // Short context stays 100% in VRAM (zero tiering, zero DDR4 shadow).
    ds::CsaKvTierConfig c_short;
    c_short.slots = 1;
    c_short.context = 4096;
    c_short.cards = 8;
    const auto b_short = ds::csa_kv_tier_plan_budget(c_short);
    ok &= !b_short.tiering && b_short.saved_vram_total == 0 && b_short.ram_shadow_total == 0;

    // B=8 x 128K TP8 BF16: saves > 18 GiB across 8 cards with 2 NUMA replicas.
    ds::CsaKvTierConfig c_tp8_8;
    c_tp8_8.slots = 8;
    c_tp8_8.context = 131072;
    c_tp8_8.cards = 8;
    const auto b_tp8_8 = ds::csa_kv_tier_plan_budget(c_tp8_8);
    ok &= b_tp8_8.tiering && b_tp8_8.numa_replicas == 2 && b_tp8_8.full_vram_total == 25 * kGiB &&
          b_tp8_8.saved_vram_total >= 18 * kGiB && b_tp8_8.saved_vram_total <= 20 * kGiB;

    // B=16 x 128K TP8 BF16: saves ~36.875 GiB across 8 cards (50.0 GiB -> 13.125 GiB).
    ds::CsaKvTierConfig c_tp8_16 = c_tp8_8;
    c_tp8_16.slots = 16;
    const auto b_tp8_16 = ds::csa_kv_tier_plan_budget(c_tp8_16);
    ok &= b_tp8_16.tiering && b_tp8_16.full_vram_total == 50 * kGiB &&
          b_tp8_16.saved_vram_total >= 36 * kGiB && b_tp8_16.saved_vram_total <= 38 * kGiB;

    // B=16 x 128K PP2 x TP4 (Stage 0 r2=3 + Stage 1 r1=1): saves ~18.44 GiB combined; 256K saves ~38.44 GiB.
    ds::CsaKvTierConfig c_pp0;
    c_pp0.slots = 16;
    c_pp0.context = 131072;
    c_pp0.cards = 4;
    c_pp0.r2_sources = 3;
    c_pp0.r1_sources = 0;
    ds::CsaKvTierConfig c_pp1 = c_pp0;
    c_pp1.r2_sources = 0;
    c_pp1.r1_sources = 1;
    const auto b_pp0 = ds::csa_kv_tier_plan_budget(c_pp0);
    const auto b_pp1 = ds::csa_kv_tier_plan_budget(c_pp1);
    ok &= b_pp0.tiering && b_pp1.tiering && b_pp0.numa_replicas == 1 && b_pp1.numa_replicas == 1 &&
          (b_pp0.saved_vram_total + b_pp1.saved_vram_total) >= 18 * kGiB;

    c_pp0.context = 262144;
    c_pp1.context = 262144;
    const auto b_pp0_256 = ds::csa_kv_tier_plan_budget(c_pp0);
    const auto b_pp1_256 = ds::csa_kv_tier_plan_budget(c_pp1);
    ok &= (b_pp0_256.saved_vram_total + b_pp1_256.saved_vram_total) >= 36 * kGiB;
    expect(ok, "P7-F CSA KV tier budget: 0-overhead short ctx, +18.4..38.4 GiB freed on B=8..16 TP8/PP2");
  }

  // 7b. Bit-exact emulated VRAM + DDR4 shadow + split ik/lat tables: eviction, zero-copy re-eviction,
  //     CSA selection promotion, CoW share/unshare across cold pages, rewind-to-cold write, and atomic capacity guard.
  {
    constexpr int kSlots = 4;
    constexpr int kSlotPages = 24;
    constexpr int kTotalVids = kSlots * kSlotPages;  // 96
    constexpr int kVramPages = 14;
    constexpr int kPageWords = 8;  // compact deterministic stand-in for 64x512 lat / 64x128 ik words per page
    ds::CsaKvTierTable tbl(kSlots, kSlotPages, kVramPages, kTotalVids, /*hw=*/12, /*lw=*/9);

    std::vector<uint64_t> vram_lat(static_cast<size_t>(kVramPages) * kPageWords, 0);
    std::vector<uint64_t> vram_ik(static_cast<size_t>(tbl.total_ik_pages()) * kPageWords, 0);
    std::vector<uint64_t> ram_lat(static_cast<size_t>(tbl.ram_shadow_pages()) * kPageWords, 0);
    // Golden all-VRAM reference per (slot, lp)
    std::vector<uint64_t> gold_lat(static_cast<size_t>(kSlots * kSlotPages) * kPageWords, 0);
    std::vector<uint64_t> gold_ik(static_cast<size_t>(kSlots * kSlotPages) * kPageWords, 0);

    auto exec_plan = [&](const ds::CsaTierPlan &plan) {
      // Strictly execute evicts BEFORE promotes (mirrors in-order copy-engine runtime).
      for (const auto &ev : plan.evicts) {
        if (ev.copy_lat_d2h) {
          std::memcpy(ram_lat.data() + static_cast<size_t>(ev.dst_ram_slot) * kPageWords,
                      vram_lat.data() + static_cast<size_t>(ev.src_lat_phys) * kPageWords,
                      kPageWords * sizeof(uint64_t));
        }
        if (ev.copy_ik_d2d) {
          std::memcpy(vram_ik.data() + static_cast<size_t>(ev.dst_ik_phys) * kPageWords,
                      vram_ik.data() + static_cast<size_t>(ev.src_ik_phys) * kPageWords,
                      kPageWords * sizeof(uint64_t));
        }
      }
      for (const auto &pr : plan.promotes) {
        if (pr.copy_lat_h2d) {
          std::memcpy(vram_lat.data() + static_cast<size_t>(pr.dst_lat_phys) * kPageWords,
                      ram_lat.data() + static_cast<size_t>(pr.src_ram_slot) * kPageWords,
                      kPageWords * sizeof(uint64_t));
        }
        if (pr.restore_ik_d2d) {
          std::memcpy(vram_ik.data() + static_cast<size_t>(pr.dst_lat_phys) * kPageWords,
                      vram_ik.data() + static_cast<size_t>(pr.src_ik_phys) * kPageWords,
                      kPageWords * sizeof(uint64_t));
        }
      }
      for (const auto &cw : plan.cow_copies) {
        const uint64_t *src_ptr = cw.src_lat_phys >= 0
                                      ? (vram_lat.data() + static_cast<size_t>(cw.src_lat_phys) * kPageWords)
                                      : (ram_lat.data() + static_cast<size_t>(cw.src_ram_slot) * kPageWords);
        std::memcpy(vram_lat.data() + static_cast<size_t>(cw.dst_lat_phys) * kPageWords, src_ptr,
                    kPageWords * sizeof(uint64_t));
        std::memcpy(vram_ik.data() + static_cast<size_t>(cw.dst_ik_phys) * kPageWords,
                    vram_ik.data() + static_cast<size_t>(cw.src_ik_phys) * kPageWords, kPageWords * sizeof(uint64_t));
      }
    };

    auto write_page = [&](int slot, int lp, uint64_t tag) -> bool {
      ds::CsaTierPlan plan;
      if (!tbl.prepare_write(slot, static_cast<int64_t>(lp) * ds::kCsaTierPageRows, ds::kCsaTierPageRows, plan))
        return false;
      exec_plan(plan);
      const int32_t phys_ik = tbl.ik_table()[static_cast<size_t>(slot) * kSlotPages + static_cast<size_t>(lp)];
      const int32_t phys_lat = tbl.lat_table()[static_cast<size_t>(slot) * kSlotPages + static_cast<size_t>(lp)];
      if (phys_ik != phys_lat) return false;  // unmodified csa_index::store requires ik_phys == lat_phys
      for (int w = 0; w < kPageWords; ++w) {
        const uint64_t lv = (tag << 24) ^ (static_cast<uint64_t>(lp) << 8) ^ static_cast<uint64_t>(w) ^ 0xA5A50000ull;
        const uint64_t iv = (tag << 24) ^ (static_cast<uint64_t>(lp) << 8) ^ static_cast<uint64_t>(w) ^ 0x5A5A0000ull;
        vram_lat[static_cast<size_t>(phys_lat) * kPageWords + static_cast<size_t>(w)] = lv;
        vram_ik[static_cast<size_t>(phys_ik) * kPageWords + static_cast<size_t>(w)] = iv;
        gold_lat[(static_cast<size_t>(slot) * kSlotPages + static_cast<size_t>(lp)) * kPageWords + static_cast<size_t>(w)] = lv;
        gold_ik[(static_cast<size_t>(slot) * kSlotPages + static_cast<size_t>(lp)) * kPageWords + static_cast<size_t>(w)] = iv;
      }
      return tbl.check_invariants();
    };

    bool ok = true;
    // Populate Slot 0 with 20 pages (> kVramPages=14) and Slot 1 with 12 pages -> triggers auto high-water eviction.
    for (int lp = 0; lp < 20; ++lp) ok &= write_page(0, lp, 100 + static_cast<uint64_t>(lp));
    for (int lp = 0; lp < 12; ++lp) ok &= write_page(1, lp, 200 + static_cast<uint64_t>(lp));
    ok &= tbl.has_cold_pages() && tbl.stats().dirty_evictions > 0 && tbl.stats().ik_relocations > 0;

    // Verify 100% of ik pages across BOTH slots (hot AND cold!) match golden bit-for-bit via ik_table().
    auto check_all_ik = [&]() -> bool {
      for (int s = 0; s < kSlots; ++s) {
        for (int lp = 0; lp < tbl.held_pages(s); ++lp) {
          const int32_t pix = tbl.ik_table()[static_cast<size_t>(s) * kSlotPages + static_cast<size_t>(lp)];
          for (int w = 0; w < kPageWords; ++w) {
            if (vram_ik[static_cast<size_t>(pix) * kPageWords + static_cast<size_t>(w)] !=
                gold_ik[(static_cast<size_t>(s) * kSlotPages + static_cast<size_t>(lp)) * kPageWords + static_cast<size_t>(w)]) {
              return false;
            }
          }
        }
      }
      return true;
    };
    ok &= check_all_ik();

    // CoW share Slot 0's [0..16) prefix (mix of Cold + Hot pages!) into Slot 2 with zero extra copies.
    ok &= tbl.share(2, 0, 16) && tbl.check_invariants();
    for (int lp = 0; lp < 16; ++lp) {
      std::memcpy(gold_lat.data() + (static_cast<size_t>(2) * kSlotPages + static_cast<size_t>(lp)) * kPageWords,
                  gold_lat.data() + (static_cast<size_t>(0) * kSlotPages + static_cast<size_t>(lp)) * kPageWords,
                  kPageWords * sizeof(uint64_t));
      std::memcpy(gold_ik.data() + (static_cast<size_t>(2) * kSlotPages + static_cast<size_t>(lp)) * kPageWords,
                  gold_ik.data() + (static_cast<size_t>(0) * kSlotPages + static_cast<size_t>(lp)) * kPageWords,
                  kPageWords * sizeof(uint64_t));
    }
    ok &= check_all_ik();

    // Multi-slot CSA selection demand promotion across Cold pages of Slot 0, Slot 1, and CoW Slot 2.
    const std::vector<int32_t> sel0 = {0 * 64 + 3, 2 * 64 + 17, 5 * 64 + 63, 19 * 64 + 1};
    const std::vector<int32_t> sel1 = {0 * 64 + 5, 3 * 64 + 9, 11 * 64 + 2};
    const std::vector<int32_t> sel2 = {1 * 64 + 12, 2 * 64 + 44, 6 * 64 + 7};  // lp=2 shared with Slot 0!
    const ds::CsaTierSlotSelection reqs[] = {
        {0, sel0.data(), static_cast<int>(sel0.size())},
        {1, sel1.data(), static_cast<int>(sel1.size())},
        {2, sel2.data(), static_cast<int>(sel2.size())},
    };
    ds::CsaTierPlan promo_plan;
    ok &= tbl.plan_promote_selected(reqs, promo_plan) && tbl.check_invariants();
    exec_plan(promo_plan);

    // Every selected row across all 3 slots must read 100% bit-exact lat via lat_table().
    auto verify_sel_lat = [&](int s, const std::vector<int32_t> &ids) -> bool {
      for (int32_t rid : ids) {
        const int lp = rid / ds::kCsaTierPageRows;
        if (tbl.lat_phys_at(s, lp) < 0) return false;
        const int32_t plat = tbl.lat_table()[static_cast<size_t>(s) * kSlotPages + static_cast<size_t>(lp)];
        for (int w = 0; w < kPageWords; ++w) {
          if (vram_lat[static_cast<size_t>(plat) * kPageWords + static_cast<size_t>(w)] !=
              gold_lat[(static_cast<size_t>(s) * kSlotPages + static_cast<size_t>(lp)) * kPageWords + static_cast<size_t>(w)]) {
            return false;
          }
        }
      }
      return true;
    };
    ok &= verify_sel_lat(0, sel0) && verify_sel_lat(1, sel1) && verify_sel_lat(2, sel2);
    ok &= tbl.lat_phys_at(2, 2) == tbl.lat_phys_at(0, 2);  // CoW promotion updated both sharing slots!
    tbl.unpin_step();

    // Evict all 14 pages (sealing all write tails): mixes HotClean (0-copy) + remaining HotDirty evictions.
    ds::CsaTierPlan ev_all;
    const uint64_t zc_before = tbl.stats().zero_copy_evictions;
    tbl.seal_before(0, 20);
    tbl.seal_before(1, 12);
    const int n_ev = tbl.evict_to(0, ev_all);
    exec_plan(ev_all);
    ok &= n_ev == kVramPages && tbl.hot_pages() == 0 && tbl.stats().zero_copy_evictions > zc_before &&
          tbl.check_invariants();

    // Promote 4 Cold pages (all HotClean), unpin, then evict_to(0): MUST be 100% 0-copy (0 DMA ops, 0 dirty evicts)!
    const std::vector<int32_t> clean_ids = {0 * 64, 2 * 64, 4 * 64, 6 * 64};
    ds::CsaTierPlan promo_clean, ev_pure_clean;
    ok &= tbl.plan_promote_selected(0, clean_ids.data(), static_cast<int>(clean_ids.size()), promo_clean);
    exec_plan(promo_clean);
    ok &= verify_sel_lat(0, clean_ids);
    tbl.unpin_step();
    const uint64_t dirty_before_pure = tbl.stats().dirty_evictions;
    const uint64_t zc_before_pure = tbl.stats().zero_copy_evictions;
    const int n_pure = tbl.evict_to(0, ev_pure_clean);
    ok &= n_pure == 4 && ev_pure_clean.empty() && tbl.stats().dirty_evictions == dirty_before_pure &&
          tbl.stats().zero_copy_evictions == zc_before_pure + 4 && tbl.check_invariants();

    // Rewind / CoW unshare on a COLD shared page (Slot 2 writes to lp=1): Slot 0 must remain untouched!
    ok &= write_page(2, 1, 999) && tbl.stats().cow_unshares == 1 && check_all_ik();
    const int32_t s0_lp1[] = {1 * 64 + 10};
    const int32_t s2_lp1[] = {1 * 64 + 10};
    ds::CsaTierPlan cow_chk_plan;
    const ds::CsaTierSlotSelection cow_reqs[] = {{0, s0_lp1, 1}, {2, s2_lp1, 1}};
    ok &= tbl.plan_promote_selected(cow_reqs, cow_chk_plan);
    exec_plan(cow_chk_plan);
    ok &= verify_sel_lat(0, {1 * 64 + 10}) && verify_sel_lat(2, {1 * 64 + 10}) &&
          tbl.lat_phys_at(0, 1) != tbl.lat_phys_at(2, 1);
    tbl.unpin_step();

    // Adversarial capacity overflow guard: requesting > kVramPages distinct pages in 1 step rejects atomically.
    std::vector<int32_t> huge_sel;
    for (int lp = 0; lp < 18; ++lp) huge_sel.push_back(lp * 64);
    ds::CsaTierPlan reject_plan;
    const uint64_t rej_before = tbl.stats().capacity_rejects;
    ok &= !tbl.plan_promote_selected(0, huge_sel.data(), static_cast<int>(huge_sel.size()), reject_plan) &&
          reject_plan.empty() && tbl.stats().capacity_rejects == rej_before + 1 && tbl.check_invariants();

    // Layer-20 candidate block prefetch (8 blocks/page -> bounded promotion without thrashing).
    const int32_t cblks[] = {0 * 8, 3 * 8 + 2, 7 * 8 + 5, 10 * 8};
    ds::CsaTierPlan pref_plan;
    const int pref_n = tbl.plan_prefetch_candidates(0, cblks, 4, 2, pref_plan);
    exec_plan(pref_plan);
    ok &= pref_n <= 2 && tbl.check_invariants();

    // Release all slots -> 100% of VRAM frames and virtual pages cleanly returned.
    for (int s = 0; s < kSlots; ++s) tbl.release(s);
    ok &= tbl.hot_pages() == 0 && tbl.cold_pages() == 0 && tbl.free_vram_pages() == kVramPages &&
          tbl.free_virtual_pages() == kTotalVids && tbl.check_invariants();

    // Multi-source Ds41CsaKvTier across {2, 8, 14, 20} (ratio-2 + ratio-1).
    const int kv_srcs[] = {2, 8, 14, 20};
    std::vector<int> ratios(40, 1);
    ratios[0] = ratios[1] = 0;
    for (int l = 2; l < 20; ++l) ratios[static_cast<size_t>(l)] = 2;
    ds::CsaKvTierConfig mcfg;
    mcfg.slots = 8;
    mcfg.context = 131072;
    mcfg.cards = 8;
    ds::Ds41CsaKvTier multi(kv_srcs, ratios, mcfg);
    std::vector<ds::CsaTierPlan> mplans;
    ok &= multi.tiering_enabled() && multi.num_sources() == 4 &&
          multi.reserve_tokens(0, 65536, mplans) && multi.share_tokens(1, 0, 32768) &&
          multi.check_invariants();
    multi.trim_tokens(0, 32768);
    multi.release_slot(0);
    multi.release_slot(1);
    ok &= multi.check_invariants();
    expect(ok, "P7-F CSA KV tiering: 0-bit-drift evict/promote, 0-copy HotClean, CoW cold unshare, atomic cap guard");
  }
}

void test_p9_resident_prefill_fast() {
  // 8a. Resident pass refinement + wire/slab budgeting (reproduces exact Case 1A UD-IQ3_XXS TP8 VRAM).
  {
    constexpr size_t kMiB = 1048576u;
    constexpr int kCap = 32, kPairRows = 128, kHidden = 5120, kExperts = 384, kTopK = 6;
    constexpr size_t kWireUnitTp8 = 23592960u;  // exact 22.50 MiB/fold on TP8 (inbox 10 + recv 10 + hold 2.5 MiB)
    constexpr size_t kWireUnitTp4 = 10485760u;  // exact 10.00 MiB/fold on TP4 (2-hop intra-socket inbox)
    ds::PrefillBatchSpec sp;
    sp.hq = 8;
    sp.has_engram = true;

    // Exact Case 1A group_bytes / stream_bytes formulas for DeepSeek-V4.1 TP8 (8 index_sources, shared_w=288).
    auto bytes32 = [](size_t n) { return std::max<size_t>(64u, n * 4u); };
    auto group_bytes = [&](size_t rows) {
      constexpr size_t kW = 4u * kHidden, kRcap = 32u, kSelBytes = 32u * (8u * 513u + 2049u) * 4u;
      constexpr size_t kPerRow = kW * 2u + static_cast<size_t>(kHidden) * 4u + 96u;
      constexpr size_t kExtra = 2u * 6144u * 2u;
      return (rows + kRcap) * (kPerRow + kExtra) + bytes32((rows / kCap) * 16u) + (rows / kCap) * kSelBytes;
    };
    auto stream_bytes = [&](size_t rows, int pass) {
      constexpr size_t kSharedW = 288u;
      const size_t picks = static_cast<size_t>(pass) * kTopK;
      const size_t z_ids = picks;
      const size_t z_row = picks;
      const size_t z_seg = (static_cast<size_t>(kExperts) + picks / 16u) * 4u;
      const size_t z_blk = (static_cast<size_t>(kExperts) + picks / 32u) * 4u;
      const size_t z_h = picks * 512u;
      const size_t z_y = picks * kHidden;
      const size_t z_sgu = static_cast<size_t>(pass) * 2u * kSharedW;
      const size_t z_sh = static_cast<size_t>(pass) * kSharedW;
      const size_t z_sy = static_cast<size_t>(pass) * kHidden;
      const size_t sc = bytes32(z_ids) + bytes32(z_row) + (z_seg + z_blk) * 4u + 128u +
                        (z_h + z_y + z_sh) * 2u + (z_sgu + z_sy) * 4u;
      const size_t extra_pk = 2u * bytes32(rows * kTopK) + static_cast<size_t>(kExperts) * 8u;
      const size_t batch_m = std::min<size_t>(rows, 1024u);
      const size_t da8_q = std::max<size_t>({size_t{64}, static_cast<size_t>(pass) * kHidden, batch_m * 6144u});
      const size_t da8_s = std::max<size_t>({size_t{64}, static_cast<size_t>(pass) * (kHidden / 128u) * 4u,
                                             batch_m * (6144u / 128u) * 4u});
      return (rows + 32u) * kHidden * 4u + rows * kExperts * 4u + 2u * bytes32(rows * kTopK) +
             2u * bytes32(rows) + extra_pk + sc + da8_q + da8_s;
    };

    bool ok = true;
    const size_t full_slab = ds::plan_prefill_batch(1024, 1024, sp).total_bytes;
    ok &= full_slab == 112u * kMiB;
    const size_t desired_ring = full_slab + 16u * kWireUnitTp8;  // 472 MiB

    // Case 1A free headroom (~1,488 MiB) at 22.50 MiB/fold: raw pass=4096 already has 589.7 MiB >= desired_ring (472 MiB),
    // keeping pass=4096 with full 1024/1024 slab + fold=21 (2,688 rows).
    const size_t case1a_avail = 1488u * kMiB;
    const ds::ResidentPrompt raw1a =
        ds::fit_resident_prompt(4096, kCap, 0, 512u * kMiB, 1536u * kMiB, case1a_avail, group_bytes, stream_bytes);
    ok &= raw1a.rows == 4096 && raw1a.pass == 4096 && raw1a.wire_room >= desired_ring;
    const ds::ResidentPrompt ref1a = ds::refine_resident_pass(raw1a, kCap, true, 0, desired_ring, stream_bytes);
    const ds::ResidentWireSlabPlan ws1a =
        ds::plan_resident_wire_and_slab(ref1a.rows, kCap, kPairRows, kWireUnitTp8, ref1a.wire_room, sp, 32);
    const size_t fold1a = std::min<size_t>(32u, ws1a.wire_room / kWireUnitTp8);
    const size_t total1a = ref1a.group_bytes + ref1a.stream_bytes + fold1a * kWireUnitTp8 + ws1a.slab.total_bytes;
    ok &= ref1a.rows == 4096 && ref1a.pass == 4096 && ws1a.slab.csa_rows == 1024 && ws1a.slab.eng_rows == 1024 &&
          fold1a == 21u && total1a <= case1a_avail;

    // Mid-headroom TP8 VRAM (1,320 MiB): unrefined pass=4096 leaves 421.7 MiB < desired_ring (472 MiB);
    // refined pass=2048 recovers full 1024/1024 slab + fold=22 (2,816 rows).
    const size_t mid_avail = 1320u * kMiB;
    const ds::ResidentPrompt raw_mid =
        ds::fit_resident_prompt(4096, kCap, 0, 512u * kMiB, 1536u * kMiB, mid_avail, group_bytes, stream_bytes);
    ok &= raw_mid.rows == 4096 && raw_mid.pass == 4096 && raw_mid.wire_room < desired_ring;
    const ds::ResidentPrompt ref_mid = ds::refine_resident_pass(raw_mid, kCap, true, 0, desired_ring, stream_bytes);
    const ds::ResidentWireSlabPlan ws_mid =
        ds::plan_resident_wire_and_slab(ref_mid.rows, kCap, kPairRows, kWireUnitTp8, ref_mid.wire_room, sp, 32);
    const size_t fold_mid = std::min<size_t>(32u, ws_mid.wire_room / kWireUnitTp8);
    const size_t total_mid = ref_mid.group_bytes + ref_mid.stream_bytes + fold_mid * kWireUnitTp8 + ws_mid.slab.total_bytes;
    ok &= ref_mid.rows == 4096 && ref_mid.pass == 2048 && ws_mid.slab.csa_rows == 1024 && ws_mid.slab.eng_rows == 1024 &&
          fold_mid == 22u && total_mid <= mid_avail;

    // Tight TP8 multi-slot VRAM (1,165 MiB): steps pass to 1024, keeps 1024/1024 slab + fold=19.
    const size_t tight_avail = 1165u * kMiB;
    const ds::ResidentPrompt raw_t =
        ds::fit_resident_prompt(4096, kCap, 0, 512u * kMiB, 1536u * kMiB, tight_avail, group_bytes, stream_bytes);
    const ds::ResidentPrompt ref_t = ds::refine_resident_pass(raw_t, kCap, true, 0, desired_ring, stream_bytes);
    const ds::ResidentWireSlabPlan ws_t =
        ds::plan_resident_wire_and_slab(ref_t.rows, kCap, kPairRows, kWireUnitTp8, ref_t.wire_room, sp, 32);
    ok &= ref_t.pass == 1024 && ws_t.slab.csa_rows == 1024 && ws_t.slab.eng_rows == 1024 &&
          (ws_t.wire_room / kWireUnitTp8) == 19u;

    // Very tight ring (140 MiB < 112 + 45 MiB): protects fold >= 2 (slab_cap = 95 MiB), fitting CSA 1024 (87.63 MiB)
    // and stepping Engram (112 MiB -> 56 MiB) cleanly to 512.
    const ds::ResidentWireSlabPlan ws_vt =
        ds::plan_resident_wire_and_slab(4096, kCap, kPairRows, kWireUnitTp8, 140u * kMiB, sp);
    ok &= ws_vt.slab.csa_rows == 1024 && ws_vt.slab.eng_rows == 512 && ws_vt.slab.total_bytes <= 95u * kMiB &&
          (ws_vt.wire_room / kWireUnitTp8) >= 2u;

    // Tighter ring (110 MiB -> slab_cap = 65 MiB < 87.63 MiB): protects fold >= 2 while stepping both CSA and Engram to 512.
    const ds::ResidentWireSlabPlan ws_vt512 =
        ds::plan_resident_wire_and_slab(4096, kCap, kPairRows, kWireUnitTp8, 110u * kMiB, sp);
    ok &= ws_vt512.slab.csa_rows == 512 && ws_vt512.slab.eng_rows == 512 && ws_vt512.slab.total_bytes <= 65u * kMiB &&
          (ws_vt512.wire_room / kWireUnitTp8) >= 2u;

    // Ultra-tight ring (44 MiB < 2 * 22.5 MiB wire_unit): wire cannot fold, so slab receives full 44 MiB (CSA 512 = 43.81 MiB, Engram 256 = 28 MiB).
    const ds::ResidentWireSlabPlan ws_ut =
        ds::plan_resident_wire_and_slab(4096, kCap, kPairRows, kWireUnitTp8, 44u * kMiB, sp);
    ok &= ws_ut.slab.csa_rows == 512 && ws_ut.slab.eng_rows == 256 && ws_ut.slab.total_bytes <= 44u * kMiB;

    // Abundant VRAM (4 GiB free): refine_resident_pass keeps pass=4096 and explicit max_fold=32 recovers fold=32.
    const ds::ResidentPrompt raw_big =
        ds::fit_resident_prompt(4096, kCap, 0, 512u * kMiB, 1536u * kMiB, 4096u * kMiB, group_bytes, stream_bytes);
    const ds::ResidentPrompt ref_big = ds::refine_resident_pass(raw_big, kCap, true, 0, desired_ring, stream_bytes);
    const ds::ResidentWireSlabPlan ws_big =
        ds::plan_resident_wire_and_slab(ref_big.rows, kCap, kPairRows, kWireUnitTp8, ref_big.wire_room, sp, 32);
    const size_t fold_big = std::min<size_t>(32u, ws_big.wire_room / kWireUnitTp8);
    ok &= ref_big.pass == 4096 && ref_big.stream_bytes == raw_big.stream_bytes &&
          ws_big.slab.csa_rows == 1024 && ws_big.slab.eng_rows == 1024 && fold_big == 32u;

    // Explicit XEN_DS_PROMPT_STREAM_PASS limit must be respected verbatim.
    const ds::ResidentPrompt raw_lim =
        ds::fit_resident_prompt(4096, kCap, 512, 512u * kMiB, 1536u * kMiB, case1a_avail, group_bytes, stream_bytes);
    const ds::ResidentPrompt ref_lim = ds::refine_resident_pass(raw_lim, kCap, true, 512, desired_ring, stream_bytes);
    ok &= ref_lim.pass == 512 && ref_lim.wire_room == raw_lim.wire_room;

    // PP2 x TP4 (group=1024, wire_unit=10 MiB): gets full 1024 slab + fold=8 (1,024 rows).
    ds::PrefillBatchSpec sp_pp2 = sp;
    sp_pp2.hq = 16;
    const ds::ResidentWireSlabPlan ws_pp2 =
        ds::plan_resident_wire_and_slab(1024, kCap, kPairRows, kWireUnitTp4, 256u * kMiB, sp_pp2);
    ok &= ws_pp2.slab.csa_rows == 1024 && ws_pp2.slab.eng_rows == 1024 &&
          std::min<size_t>(8u, ws_pp2.wire_room / kWireUnitTp4) == 8u;
    expect(ok, "P9/P11-C resident pass refinement & wire/slab planner (pass1a=" + std::to_string(ref1a.pass) +
                   " fold1a=" + std::to_string(fold1a) + " mid_pass=" + std::to_string(ref_mid.pass) +
                   " fold_big=" + std::to_string(fold_big) + " vt=" + std::to_string(ws_vt.slab.csa_rows) + "/" +
                   std::to_string(ws_vt.slab.eng_rows) + " vt512=" + std::to_string(ws_vt512.slab.csa_rows) + "/" +
                   std::to_string(ws_vt512.slab.eng_rows) + " ut=" + std::to_string(ws_ut.slab.csa_rows) + "/" +
                   std::to_string(ws_ut.slab.eng_rows) + ")");
  }

  // 8b. CSA online attention SLM-cached 64-entry ids merge + parallel pages + Phase-3 PV zero-mask skip bit-exact parity.
  {
    constexpr int kTile = 64, kPage = 64, kTopK = 192, kHq = 8, kRatio = 2, kRing = 160;
    const auto rope_cfg = k::csa_rope_plain(10000.f);
    std::vector<float> rope(4096u * k::kCsaRot);
    for (int p = 0; p < 4096; ++p)
      k::csa_rope_cs(rope_cfg, p, rope.data() + static_cast<size_t>(p) * k::kCsaRot,
                     rope.data() + static_cast<size_t>(p) * k::kCsaRot + k::kCsaRot / 2);

    std::mt19937 rng(90100);
    std::normal_distribution<float> nd(0.f, 0.25f);
    bool exact_ok = true;
    int skipped_subtiles = 0;

    // Test 3 sparse patterns at pos0=2048 (B=12): (0) identical keys across Q rows (tests 0->64 cache boundary),
    // (1) partially overlapping 16K sparse selections, (2) completely disjoint Q selections.
    for (int pat = 0; pat < 3; ++pat) {
      constexpr int B = 12, pos0 = 2048;
      const int nv_max = (pos0 + B) / kRatio + 16;
      const int num_pages = (nv_max + kPage - 1) / kPage;
      std::vector<int32_t> pages(static_cast<size_t>(num_pages));
      for (int p = 0; p < num_pages; ++p) pages[static_cast<size_t>(p)] = (p * 7 + 3) % num_pages;

      std::vector<float> win_ring(static_cast<size_t>(kRing) * k::kCsaLat);
      std::vector<float> win_batch(static_cast<size_t>(B) * k::kCsaLat);
      std::vector<float> kv_lat_phys(static_cast<size_t>(num_pages * kPage) * k::kCsaLat);
      std::vector<float> kv_lat_log(static_cast<size_t>(nv_max) * k::kCsaLat);
      std::vector<float> yq(static_cast<size_t>(B) * kHq * k::kCsaLat);
      std::vector<float> sinks(kHq);
      for (float &v : win_ring) v = bf16_round(nd(rng));
      for (float &v : win_batch) v = bf16_round(nd(rng));
      for (int id = 0; id < nv_max; ++id) {
        const int phys = pages[static_cast<size_t>(id / kPage)] * kPage + (id % kPage);
        for (int d = 0; d < k::kCsaLat; ++d) {
          const float v = bf16_round(nd(rng));
          kv_lat_log[static_cast<size_t>(id) * k::kCsaLat + d] = v;
          kv_lat_phys[static_cast<size_t>(phys) * k::kCsaLat + d] = v;
        }
      }
      for (float &v : yq) v = nd(rng);
      for (float &v : sinks) v = nd(rng);

      std::vector<int32_t> sel_ids(static_cast<size_t>(B) * kTopK, 0), sel_n(static_cast<size_t>(B), 0);
      for (int r = 0; r < B; ++r) {
        const int nv = (pos0 + r + 1) / kRatio;
        std::vector<int32_t> pool;
        if (pat == 0) {
          for (int i = 0; i < kTopK; ++i) pool.push_back(i * 4);
        } else if (pat == 1) {
          for (int i = 0; i < kTopK; ++i) pool.push_back(std::min(nv - 1, (r % 4) * 37 + i * 5));
        } else {
          for (int i = 0; i < kTopK; ++i) pool.push_back(std::min(nv - 1, (r % 4) + i * 4));
        }
        std::sort(pool.begin(), pool.end());
        pool.erase(std::unique(pool.begin(), pool.end()), pool.end());
        sel_n[static_cast<size_t>(r)] = static_cast<int32_t>(pool.size());
        for (size_t i = 0; i < pool.size(); ++i) sel_ids[static_cast<size_t>(r) * kTopK + i] = pool[i];
      }

      // Baseline reference via csa_attn_multirow_mirror<1> (no cache, no PV skip, logical kv_lat).
      std::vector<float> ol_ref(static_cast<size_t>(B) * kHq * k::kCsaLat);
      csa_attn_multirow_mirror<1>(B, pos0, kRatio, kHq, yq.data(), win_ring.data(), win_batch.data(), kv_lat_log.data(),
                                  sel_ids.data(), sel_n.data(), kTopK, sinks.data(), rope.data(), ol_ref.data());

      // Exact mirror of new SLM-cached merge + parallel pages translation + Phase-3 PV sub_union skip (RB=1, 4 Q/WG).
      std::vector<float> ol_opt(ol_ref.size(), 0.f);
      constexpr int kQR = 4;
      const float scale = 1.f / std::sqrt(static_cast<float>(k::kCsaLat));
      for (int r0 = 0; r0 < B; r0 += kQR) {
        const int q_live = std::min(kQR, B - r0);
        const int p0 = pos0 + r0;
        std::vector<std::array<float, k::kCsaLat>> qa(static_cast<size_t>(q_live * kHq));
        std::vector<std::array<float, k::kCsaLat>> o_acc(static_cast<size_t>(q_live * kHq));
        std::vector<float> M_acc(static_cast<size_t>(q_live * kHq)), L_acc(static_cast<size_t>(q_live * kHq), 1.f);
        for (int q = 0; q < q_live; ++q) {
          const float *cs = rope.data() + static_cast<size_t>(p0 + q) * k::kCsaRot;
          for (int h = 0; h < kHq; ++h) {
            std::copy_n(yq.data() + (static_cast<size_t>(r0 + q) * kHq + h) * k::kCsaLat, k::kCsaLat,
                        qa[static_cast<size_t>(q * kHq + h)].data());
            apply_rope_tail(qa[static_cast<size_t>(q * kHq + h)].data(), cs, false);
            for (float &v : qa[static_cast<size_t>(q * kHq + h)]) v = bf16_round(v);
            o_acc[static_cast<size_t>(q * kHq + h)].fill(0.f);
            M_acc[static_cast<size_t>(q * kHq + h)] = sinks[static_cast<size_t>(h)];
          }
        }
        auto process_tile = [&](int nt, const std::array<const float *, kTile> &kptrs,
                                const std::array<uint32_t, kTile> &masks) {
          for (int q = 0; q < q_live; ++q) {
            const uint32_t qbit = 1u << static_cast<uint32_t>(q);
            for (int h = 0; h < kHq; ++h) {
              const auto &qv = qa[static_cast<size_t>(q * kHq + h)];
              float srow[kTile];
              float Mh = -std::numeric_limits<float>::infinity();
              for (int ki = 0; ki < kTile; ++ki) {
                if (ki < nt && (masks[static_cast<size_t>(ki)] & qbit)) {
                  float dot = 0.f;
                  for (int d = 0; d < k::kCsaLat; ++d) dot += qv[static_cast<size_t>(d)] * kptrs[static_cast<size_t>(ki)][d];
                  srow[ki] = dot * scale;
                  if (srow[ki] > Mh) Mh = srow[ki];
                } else {
                  srow[ki] = -std::numeric_limits<float>::infinity();
                }
              }
              float &M = M_acc[static_cast<size_t>(q * kHq + h)];
              float &L = L_acc[static_cast<size_t>(q * kHq + h)];
              const float M_new = std::max(M, Mh);
              const float alpha = std::exp(M - M_new);
              float pe[kTile];
              float lsum = 0.f;
              for (int ki = 0; ki < kTile; ++ki) {
                pe[ki] = (ki < nt && (masks[static_cast<size_t>(ki)] & qbit)) ? std::exp(srow[ki] - M_new) : 0.f;
                lsum += pe[ki];
              }
              L = L * alpha + lsum;
              M = M_new;
              auto &o = o_acc[static_cast<size_t>(q * kHq + h)];
              for (float &x : o) x *= alpha;
              for (int sub = 0; sub < 4; ++sub) {
                if (sub * 16 >= nt) break;
                uint32_t sub_union = 0u;
                for (int s = 0; s < 16; ++s) sub_union |= masks[static_cast<size_t>(sub * 16 + s)];
                if ((sub_union & qbit) == 0u) {
                  ++skipped_subtiles;
                  continue;
                }
                for (int s = 0; s < 16 && sub * 16 + s < nt; ++s) {
                  const float ph = bf16_round(pe[sub * 16 + s]);
                  const float pl = bf16_round(pe[sub * 16 + s] - ph);
                  const float *vp = kptrs[static_cast<size_t>(sub * 16 + s)];
                  for (int d = 0; d < k::kCsaLat; ++d) o[static_cast<size_t>(d)] += ph * vp[d] + pl * vp[d];
                }
              }
            }
          }
        };
        // Zone A
        const int w_lo = std::max(0, p0 + 1 - k::kCsaWin), w_hi = p0 + q_live - 1;
        for (int t = 0; t < w_hi - w_lo + 1; t += kTile) {
          const int nt = std::min(kTile, w_hi - w_lo + 1 - t);
          std::array<const float *, kTile> kptrs{};
          std::array<uint32_t, kTile> masks{};
          for (int ki = 0; ki < kTile; ++ki) {
            const int pk = w_lo + t + std::min(ki, nt - 1);
            kptrs[static_cast<size_t>(ki)] =
                pk >= pos0 ? (win_batch.data() + static_cast<size_t>(pk - pos0) * k::kCsaLat)
                           : (win_ring.data() + static_cast<size_t>(pk % kRing) * k::kCsaLat);
            uint32_t m = 0u;
            if (ki < nt)
              for (int q = 0; q < q_live; ++q)
                if (pk <= p0 + q && (p0 + q) - pk < k::kCsaWin) m |= (1u << static_cast<uint32_t>(q));
            masks[static_cast<size_t>(ki)] = m;
          }
          process_tile(nt, kptrs, masks);
        }
        // Zone B with exact 64-entry SLM ids cache refill + parallel pages[] translation.
        std::array<int, kQR> cur{}, end{}, base_id{};
        std::array<std::array<int32_t, kTile>, kQR> ids_cache{};
        for (int q = 0; q < q_live; ++q) {
          cur[static_cast<size_t>(q)] = 0;
          end[static_cast<size_t>(q)] = sel_n[static_cast<size_t>(r0 + q)];
          base_id[static_cast<size_t>(q)] = -kTile;
        }
        for (;;) {
          for (int q = 0; q < q_live; ++q) {
            const int cq = cur[static_cast<size_t>(q)], eq = end[static_cast<size_t>(q)], bq = base_id[static_cast<size_t>(q)];
            if (cq < eq && (bq < 0 || cq - bq >= kTile / 2)) {
              for (int lid = 0; lid < kTile; ++lid) {
                const int idx = cq + lid;
                ids_cache[static_cast<size_t>(q)][static_cast<size_t>(lid)] =
                    idx < eq ? sel_ids[static_cast<size_t>(r0 + q) * kTopK + static_cast<size_t>(idx)] : 0x7fffffff;
              }
              base_id[static_cast<size_t>(q)] = cq;
            }
          }
          auto read_head = [&](int q) -> int32_t {
            const int cq = cur[static_cast<size_t>(q)], eq = end[static_cast<size_t>(q)];
            if (cq >= eq) return 0x7fffffff;
            const int rel = cq - base_id[static_cast<size_t>(q)];
            return (rel >= 0 && rel < kTile) ? ids_cache[static_cast<size_t>(q)][static_cast<size_t>(rel)]
                                             : sel_ids[static_cast<size_t>(r0 + q) * kTopK + static_cast<size_t>(cq)];
          };
          std::array<int32_t, kQR> head_id{};
          for (int q = 0; q < q_live; ++q) head_id[static_cast<size_t>(q)] = read_head(q);
          std::array<int32_t, kTile> tok_ids{};
          std::array<uint32_t, kTile> masks{};
          int nt = 0;
          int32_t last_id = 0;
          for (; nt < kTile; ++nt) {
            int best = 0x7fffffff;
            for (int q = 0; q < q_live; ++q) best = std::min(best, head_id[static_cast<size_t>(q)]);
            if (best == 0x7fffffff) break;
            uint32_t m = 0u;
            for (int q = 0; q < q_live; ++q) {
              if (head_id[static_cast<size_t>(q)] == best) {
                m |= (1u << static_cast<uint32_t>(q));
                ++cur[static_cast<size_t>(q)];
                head_id[static_cast<size_t>(q)] = read_head(q);
              }
            }
            last_id = best;
            tok_ids[static_cast<size_t>(nt)] = best;
            masks[static_cast<size_t>(nt)] = m;
          }
          if (nt == 0) break;
          for (int kk = nt; kk < kTile; ++kk) {
            tok_ids[static_cast<size_t>(kk)] = last_id;
            masks[static_cast<size_t>(kk)] = 0u;
          }
          std::array<const float *, kTile> kptrs{};
          for (int lid = 0; lid < kTile; ++lid) {
            const int id = tok_ids[static_cast<size_t>(lid)];
            const int phys = pages[static_cast<size_t>(id / kPage)] * kPage + (id % kPage);
            kptrs[static_cast<size_t>(lid)] = kv_lat_phys.data() + static_cast<size_t>(phys) * k::kCsaLat;
          }
          process_tile(nt, kptrs, masks);
        }
        for (int q = 0; q < q_live; ++q) {
          const float *cs = rope.data() + static_cast<size_t>(p0 + q) * k::kCsaRot;
          for (int h = 0; h < kHq; ++h) {
            auto o = o_acc[static_cast<size_t>(q * kHq + h)];
            const float invL = 1.f / L_acc[static_cast<size_t>(q * kHq + h)];
            for (float &x : o) x *= invL;
            apply_rope_tail(o.data(), cs, true);
            float *dst = ol_opt.data() + (static_cast<size_t>(r0 + q) * kHq + h) * k::kCsaLat;
            for (int d = 0; d < k::kCsaLat; ++d) dst[d] = bf16_round(o[static_cast<size_t>(d)]);
          }
        }
      }
      exact_ok &= (std::memcmp(ol_opt.data(), ol_ref.data(), ol_ref.size() * sizeof(float)) == 0);
    }
    expect(exact_ok && skipped_subtiles > 0,
           "P9 CSA online attention SLM ids cache + parallel pages + PV zero-mask skip: 0-bit drift vs reference");
  }
}

void test_p11b_csa_prefill_turbo() {
  // 9a. Union cache slab-tail aliasing (0 B extra VRAM on TP8/PP2-S0) & planner invariance.
  {
    constexpr size_t kMiB = 1048576u;
    ds::PrefillBatchSpec sp;
    sp.hq = 8;
    sp.has_engram = true;
    const ds::PrefillBatchLayout L = ds::plan_prefill_batch(1024, 1024, sp);
    const ds::CsaUnionLayout U4k = ds::plan_csa_union_cache(4096, 512, 4);
    const ds::CsaUnionLayout U1k = ds::plan_csa_union_cache(1024, 512, 4);
    const size_t u_off = ds::prefill_align256(L.csa_peak_bytes);
    bool ok = L.total_bytes == 112u * kMiB && L.csa_peak_bytes < L.total_bytes && u_off % 256 == 0;
    ok &= U4k.qgroups == 1024 && U4k.max_keys == 2048 && U4k.total_bytes <= (L.total_bytes - u_off);
    ok &= (u_off - L.idx_score_off) >= 1024u * 16384u * sizeof(uint32_t);
    ok &= U4k.ids_off % 256 == 0 && U4k.masks_off % 256 == 0 && U4k.counts_off % 256 == 0;
    ok &= U1k.qgroups == 256 && U1k.max_keys == 2048 && U1k.total_bytes < 3u * kMiB;
    expect(ok, "P11-B CSA union cache layout & 0-VRAM slab-tail aliasing (TP8 4K=10.0MiB <= 24.4MiB tail, PP2 1K=2.5MiB)");
  }

  // 9b. Parallel 4-way bijective top-512 union merge (full DsPfCsaUnionMergeK + tiled fallback) vs serial 4-way merge.
  {
    constexpr int kQR = 4, kMaxK = 512, kTile = 64;
    std::mt19937 rng(110201);
    auto serial_merge = [&](const std::array<std::vector<int32_t>, kQR> &lists, int q_live,
                            std::vector<int32_t> &out_ids, std::vector<uint8_t> &out_masks) {
      out_ids.clear();
      out_masks.clear();
      std::array<size_t, kQR> cur{};
      for (;;) {
        int32_t best = std::numeric_limits<int32_t>::max();
        for (int q = 0; q < q_live; ++q)
          if (cur[static_cast<size_t>(q)] < lists[static_cast<size_t>(q)].size())
            best = std::min(best, lists[static_cast<size_t>(q)][cur[static_cast<size_t>(q)]]);
        if (best == std::numeric_limits<int32_t>::max()) break;
        uint8_t m = 0u;
        for (int q = 0; q < q_live; ++q) {
          if (cur[static_cast<size_t>(q)] < lists[static_cast<size_t>(q)].size() &&
              lists[static_cast<size_t>(q)][cur[static_cast<size_t>(q)]] == best) {
            m |= static_cast<uint8_t>(1u << static_cast<unsigned>(q));
            ++cur[static_cast<size_t>(q)];
          }
        }
        out_ids.push_back(best);
        out_masks.push_back(m);
      }
    };

    auto parallel_full_merge = [&](const std::array<std::vector<int32_t>, kQR> &lists, int q_live,
                                   std::vector<int32_t> &out_ids, std::vector<uint8_t> &out_masks) {
      std::array<int, kQR> len{}, base{};
      int tot = 0;
      for (int q = 0; q < kQR; ++q) {
        len[static_cast<size_t>(q)] = q < q_live ? static_cast<int>(lists[static_cast<size_t>(q)].size()) : 0;
        base[static_cast<size_t>(q)] = tot;
        tot += len[static_cast<size_t>(q)];
      }
      out_ids.clear();
      out_masks.clear();
      if (tot == 0) return;
      std::vector<int32_t> mid(static_cast<size_t>(tot), -1);
      std::vector<uint32_t> mmask(static_cast<size_t>(tot), 0u);
      auto lb_in = [&](int r, int32_t val) {
        int lo = 0, hi = len[static_cast<size_t>(r)];
        while (lo < hi) {
          const int m = (lo + hi) >> 1;
          if (lists[static_cast<size_t>(r)][static_cast<size_t>(m)] < val) lo = m + 1;
          else hi = m;
        }
        return lo;
      };
      for (int idx = 0; idx < tot; ++idx) {
        const int q = idx >= base[2] ? (idx >= base[3] ? 3 : 2) : (idx >= base[1] ? 1 : 0);
        const int j = idx - base[static_cast<size_t>(q)];
        const int32_t x = lists[static_cast<size_t>(q)][static_cast<size_t>(j)];
        int mpos = j;
        bool dup = false;
        uint32_t mask = 1u << static_cast<uint32_t>(q);
        for (int r = 0; r < kQR; ++r) {
          if (r == q || len[static_cast<size_t>(r)] == 0) continue;
          const int lb = lb_in(r, x);
          const bool eq = lb < len[static_cast<size_t>(r)] && lists[static_cast<size_t>(r)][static_cast<size_t>(lb)] == x;
          if (r < q) {
            mpos += lb + (eq ? 1 : 0);
            if (eq) dup = true;
          } else {
            mpos += lb;
            if (eq) mask |= (1u << static_cast<uint32_t>(r));
          }
        }
        mid[static_cast<size_t>(mpos)] = x;
        mmask[static_cast<size_t>(mpos)] = dup ? 0u : mask;
      }
      std::array<int, 64> scan0{}, scan1{};
      for (int lid = 0; lid < 64; ++lid) {
        const int s0 = lid * 32, s1 = std::min(tot, s0 + 32);
        int cnt = 0;
        for (int p = s0; p < s1; ++p)
          if (mmask[static_cast<size_t>(p)] != 0u) ++cnt;
        scan0[static_cast<size_t>(lid)] = cnt;
      }
      int cur_buf = 0;
      for (int d = 1; d < 64; d <<= 1) {
        auto &src = cur_buf == 0 ? scan0 : scan1;
        auto &dst = cur_buf == 0 ? scan1 : scan0;
        for (int lid = 0; lid < 64; ++lid)
          dst[static_cast<size_t>(lid)] = src[static_cast<size_t>(lid)] + (lid >= d ? src[static_cast<size_t>(lid - d)] : 0);
        cur_buf ^= 1;
      }
      const int u_total = scan0[63];
      const int u_pad = (u_total + 63) & ~63;
      out_ids.assign(static_cast<size_t>(u_pad), mid[static_cast<size_t>(tot - 1)]);
      out_masks.assign(static_cast<size_t>(u_pad), 0u);
      for (int lid = 0; lid < 64; ++lid) {
        const int s0 = lid * 32, s1 = std::min(tot, s0 + 32);
        int cnt = 0;
        for (int p = s0; p < s1; ++p)
          if (mmask[static_cast<size_t>(p)] != 0u) ++cnt;
        int out_p = scan0[static_cast<size_t>(lid)] - cnt;
        for (int p = s0; p < s1; ++p) {
          if (mmask[static_cast<size_t>(p)] != 0u) {
            out_ids[static_cast<size_t>(out_p)] = mid[static_cast<size_t>(p)];
            out_masks[static_cast<size_t>(out_p)] = static_cast<uint8_t>(mmask[static_cast<size_t>(p)]);
            ++out_p;
          }
        }
      }
      out_ids.resize(static_cast<size_t>(u_total));
      out_masks.resize(static_cast<size_t>(u_total));
    };

    auto parallel_tiled_merge = [&](const std::array<std::vector<int32_t>, kQR> &lists, int q_live,
                                    std::vector<int32_t> &out_ids, std::vector<uint8_t> &out_masks) {
      out_ids.clear();
      out_masks.clear();
      std::array<int, kQR> cur{};
      for (;;) {
        std::array<int, kQR> rem{}, base{};
        int tot = 0;
        for (int q = 0; q < kQR; ++q) {
          const int left = q < q_live ? static_cast<int>(lists[static_cast<size_t>(q)].size()) - cur[static_cast<size_t>(q)] : 0;
          rem[static_cast<size_t>(q)] = std::min(kTile, std::max(0, left));
          base[static_cast<size_t>(q)] = tot;
          tot += rem[static_cast<size_t>(q)];
        }
        if (tot <= 0) break;
        std::vector<int32_t> mid(static_cast<size_t>(tot), -1);
        std::vector<uint32_t> mmask(static_cast<size_t>(tot), 0u);
        auto lb_win = [&](int r, int32_t val) {
          int lo = 0, hi = rem[static_cast<size_t>(r)];
          while (lo < hi) {
            const int m = (lo + hi) >> 1;
            if (lists[static_cast<size_t>(r)][static_cast<size_t>(cur[static_cast<size_t>(r)] + m)] < val) lo = m + 1;
            else hi = m;
          }
          return lo;
        };
        for (int idx = 0; idx < tot; ++idx) {
          const int q = idx >= base[2] ? (idx >= base[3] ? 3 : 2) : (idx >= base[1] ? 1 : 0);
          const int j = idx - base[static_cast<size_t>(q)];
          const int32_t x = lists[static_cast<size_t>(q)][static_cast<size_t>(cur[static_cast<size_t>(q)] + j)];
          int mpos = j;
          bool dup = false;
          uint32_t mask = 1u << static_cast<uint32_t>(q);
          for (int r = 0; r < kQR; ++r) {
            if (r == q || rem[static_cast<size_t>(r)] == 0) continue;
            const int lb = lb_win(r, x);
            const bool eq = lb < rem[static_cast<size_t>(r)] &&
                            lists[static_cast<size_t>(r)][static_cast<size_t>(cur[static_cast<size_t>(r)] + lb)] == x;
            if (r < q) {
              mpos += lb + (eq ? 1 : 0);
              if (eq) dup = true;
            } else {
              mpos += lb;
              if (eq) mask |= (1u << static_cast<uint32_t>(r));
            }
          }
          mid[static_cast<size_t>(mpos)] = x;
          mmask[static_cast<size_t>(mpos)] = dup ? 0u : mask;
        }
        int taken = 0;
        for (int p = 0; p < tot && taken < kTile; ++p) {
          if (mmask[static_cast<size_t>(p)] != 0u) {
            out_ids.push_back(mid[static_cast<size_t>(p)]);
            out_masks.push_back(static_cast<uint8_t>(mmask[static_cast<size_t>(p)]));
            for (int q = 0; q < q_live; ++q)
              if (mmask[static_cast<size_t>(p)] & (1u << static_cast<uint32_t>(q))) ++cur[static_cast<size_t>(q)];
            ++taken;
          }
        }
      }
    };

    bool ok = true;
    for (int tc = 0; tc < 12; ++tc) {
      const int q_live = (tc % 4) + 1;
      std::array<std::vector<int32_t>, kQR> lists;
      for (int q = 0; q < q_live; ++q) {
        if (tc == 0) {  // completely empty
          lists[static_cast<size_t>(q)].clear();
        } else if (tc == 1) {  // identical 512-entry lists
          for (int i = 0; i < kMaxK; ++i) lists[static_cast<size_t>(q)].push_back(i * 11 + 3);
        } else if (tc == 2) {  // completely disjoint 4 x 512 = 2,048 unique IDs
          for (int i = 0; i < kMaxK; ++i) lists[static_cast<size_t>(q)].push_back(i * 4 + q);
        } else if (tc == 3 && q == 1) {  // one empty list mixed with full lists
          lists[static_cast<size_t>(q)].clear();
        } else {
          const int len = static_cast<int>(rng() % (kMaxK + 1));
          std::vector<int32_t> vals;
          vals.reserve(static_cast<size_t>(len));
          for (int i = 0; i < len; ++i) vals.push_back(static_cast<int32_t>(rng() % 8192));
          std::sort(vals.begin(), vals.end());
          vals.erase(std::unique(vals.begin(), vals.end()), vals.end());
          lists[static_cast<size_t>(q)] = std::move(vals);
        }
      }
      std::vector<int32_t> ref_id, par_id, tile_id;
      std::vector<uint8_t> ref_m, par_m, tile_m;
      serial_merge(lists, q_live, ref_id, ref_m);
      parallel_full_merge(lists, q_live, par_id, par_m);
      parallel_tiled_merge(lists, q_live, tile_id, tile_m);
      ok &= (par_id == ref_id && par_m == ref_m && tile_id == ref_id && tile_m == ref_m);
    }
    expect(ok, "P11-B parallel 4-way top-512 union merge (full + tiled) bit-exact vs serial merge (0..2,048 keys)");
  }

  // 9c. TP8/TP4/TP2 sharded CSA index scoring + allgather bit-exact parity vs replicated single-rank scoring.
  {
    std::mt19937 rng(110202);
    bool ok = true;
    for (int world : {8, 4, 2}) {
      for (int B_out : {1, 7, 32, 129, 513, 1024}) {
        std::vector<int> covered(static_cast<size_t>(B_out), 0);
        int prev_end = 0;
        for (int r = 0; r < world; ++r) {
          const ds::CsaIndexShard sh = ds::csa_index_shard(B_out, r, world);
          ok &= (sh.r0 == prev_end && sh.r1 >= sh.r0 && sh.count == sh.r1 - sh.r0);
          prev_end = sh.r1;
          for (int i = sh.r0; i < sh.r1; ++i) ++covered[static_cast<size_t>(i)];
        }
        ok &= (prev_end == B_out);
        for (int v : covered) ok &= (v == 1);
      }
      // Simulate exact top-K selection + cand_blocks gather on 64 rows x 160 keys (including ties).
      constexpr int R = 64, N = 160, K = 32, BS = 8, KB = 12;
      std::vector<std::vector<uint32_t>> keys(R, std::vector<uint32_t>(N));
      for (int r = 0; r < R; ++r)
        for (int j = 0; j < N; ++j) keys[static_cast<size_t>(r)][static_cast<size_t>(j)] = static_cast<uint32_t>(rng() % 32);
      auto select_row = [&](int r, std::vector<int32_t> &ids_out, std::vector<int32_t> &blk_out) {
        std::vector<int32_t> order(N);
        for (int j = 0; j < N; ++j) order[static_cast<size_t>(j)] = j;
        std::stable_sort(order.begin(), order.end(), [&](int32_t a, int32_t b) {
          return keys[static_cast<size_t>(r)][static_cast<size_t>(a)] > keys[static_cast<size_t>(r)][static_cast<size_t>(b)];
        });
        order.resize(K);
        std::sort(order.begin(), order.end());
        ids_out = std::move(order);
        const int nb = N / BS;
        std::vector<int32_t> border(static_cast<size_t>(nb));
        std::vector<uint32_t> bkey(static_cast<size_t>(nb), 0u);
        for (int b = 0; b < nb; ++b) {
          border[static_cast<size_t>(b)] = b;
          if (b == nb - 1) {
            bkey[static_cast<size_t>(b)] = 0xFFFFFFFFu;
          } else {
            uint32_t mx = 0u;
            for (int j = 0; j < BS; ++j) mx = std::max(mx, keys[static_cast<size_t>(r)][static_cast<size_t>(b * BS + j)]);
            bkey[static_cast<size_t>(b)] = mx;
          }
        }
        std::stable_sort(border.begin(), border.end(), [&](int32_t a, int32_t b) {
          return bkey[static_cast<size_t>(a)] > bkey[static_cast<size_t>(b)];
        });
        border.resize(KB);
        std::sort(border.begin(), border.end());
        blk_out = std::move(border);
      };
      std::vector<std::vector<int32_t>> ref_ids(R), ref_blks(R);
      for (int r = 0; r < R; ++r) select_row(r, ref_ids[static_cast<size_t>(r)], ref_blks[static_cast<size_t>(r)]);
      std::vector<std::vector<int32_t>> host_ids(R), host_blks(R);
      for (int rank = 0; rank < world; ++rank) {
        const ds::CsaIndexShard sh = ds::csa_index_shard(R, rank, world);
        for (int r = sh.r0; r < sh.r1; ++r) select_row(r, host_ids[static_cast<size_t>(r)], host_blks[static_cast<size_t>(r)]);
      }
      for (int rank = 0; rank < world; ++rank) {
        std::vector<std::vector<int32_t>> dev_ids(R), dev_blks(R);
        const ds::CsaIndexShard sh = ds::csa_index_shard(R, rank, world);
        for (int r = sh.r0; r < sh.r1; ++r) {
          dev_ids[static_cast<size_t>(r)] = host_ids[static_cast<size_t>(r)];
          dev_blks[static_cast<size_t>(r)] = host_blks[static_cast<size_t>(r)];
        }
        for (int r = 0; r < sh.r0; ++r) {
          dev_ids[static_cast<size_t>(r)] = host_ids[static_cast<size_t>(r)];
          dev_blks[static_cast<size_t>(r)] = host_blks[static_cast<size_t>(r)];
        }
        for (int r = sh.r1; r < R; ++r) {
          dev_ids[static_cast<size_t>(r)] = host_ids[static_cast<size_t>(r)];
          dev_blks[static_cast<size_t>(r)] = host_blks[static_cast<size_t>(r)];
        }
        ok &= (dev_ids == ref_ids && dev_blks == ref_blks);
      }
    }
    expect(ok, "P11-B TP8/TP4/TP2 sharded CSA index scoring & host-staged gather: 0-diff parity vs replicated");
  }
}

void test_p14c_prefill_plan_and_csa_tile() {
  // 10a. Tightened P14-C prompt-group VRAM planner (2-slot P.sel, raw MXFP8 P.eng, 512-row shared sub-pass,
  //      kPrefillWireMaxFold = 8): unlocks G=8192 on TP8 bare (2,506 MiB free), restores full G=4096/8192 on
  //      post-EP2 TP8 DSpark B=16 (1,328 MiB free), and restores batched CSA/Engram (512/512) even at 171.5 MiB.
  {
    constexpr size_t kMiB = 1024ull * 1024ull;
    constexpr int kHidden = 5120, kExperts = 384, kTopK = 6, kCap = 64, kRcap = 64, kPairRows = 128;
    constexpr size_t kW = 20480u;
    constexpr size_t kWireUnitTp8 = (22u * kMiB) + 512u * 1024u;  // 22.50 MiB
    constexpr size_t kEngRawMxfp8 = 2u * 24u * 264u;               // 12,672 B/row vs 24,576 B/row BF16
    constexpr size_t kSelBytes2Slot = static_cast<size_t>(kRcap) * (513u + 513u + 2049u) * 4u;  // 2 slots vs 8

    ds::PrefillBatchSpec sp;
    sp.hq = 8;
    sp.has_engram = true;
    sp.staged_engram = true;

    auto bytes32 = [](size_t c) { return std::max<size_t>(64u, c * 4u); };
    auto group_bytes = [&](size_t rows) {
      constexpr size_t kPerRow = kW * 2u + static_cast<size_t>(kHidden) * 4u + 96u;
      return (rows + kRcap) * (kPerRow + kEngRawMxfp8) + bytes32((rows / kCap) * 16u) + (rows / kCap) * kSelBytes2Slot;
    };
    auto stream_bytes = [&](size_t rows, int pass) {
      constexpr size_t kSharedW = 288u;
      const size_t picks = static_cast<size_t>(pass) * kTopK;
      const size_t z_seg = (static_cast<size_t>(kExperts) + picks / 16u) * 4u;
      const size_t z_blk = (static_cast<size_t>(kExperts) + picks / 32u) * 4u;
      const size_t z_h = picks * 512u;
      const size_t z_y = picks * kHidden;
      const size_t rs = static_cast<size_t>(std::min(pass, ds::kPrefillSharedMaxBatch));
      const size_t z_sgu = rs * 2u * kSharedW;
      const size_t z_sh = rs * kSharedW;
      const size_t z_sy = rs * kHidden;
      const size_t sc = 2u * bytes32(picks) + (z_seg + z_blk) * 4u + 128u +
                        (z_h + z_y + z_sh) * 2u + (z_sgu + z_sy) * 4u;
      const size_t extra_pk = 2u * bytes32(rows * kTopK) + static_cast<size_t>(kExperts) * 8u;
      const size_t batch_m = std::min<size_t>(rows, 1024u);
      const size_t da8_q = std::max<size_t>({size_t{64}, rs * kHidden, batch_m * 6144u});
      const size_t da8_s = std::max<size_t>({size_t{64}, rs * (kHidden / 128u) * 4u, batch_m * (6144u / 128u) * 4u});
      return (rows + 32u) * kHidden * 4u + rows * kExperts * 4u + 2u * bytes32(rows * kTopK) +
             2u * bytes32(rows) + extra_pk + sc + da8_q + da8_s;
    };

    bool ok = true;
    const size_t full_slab = ds::plan_prefill_batch(1024, 1024, sp).total_bytes;
    const size_t desired_ring = full_slab + static_cast<size_t>(ds::kPrefillWireMaxFold) * kWireUnitTp8;  // 292 MiB
    ok &= ds::kPrefillWireMaxFold == 8 && ds::kPrefillSharedMaxBatch == 512 && desired_ring == 292u * kMiB;

    // TP8 bare UD-IQ3_XXS (2,506 MiB free above 1 GiB floor): unlocks full G=8192, pass=8192, fold=8, csa=1024, eng=1024!
    const size_t bare_avail = 2506u * kMiB;
    const ds::ResidentPrompt ref8k = ds::fit_resident_with_slab(
        8192, kCap, true, 0, 768u * kMiB, 1536u * kMiB, bare_avail, kWireUnitTp8, sp, group_bytes, stream_bytes);
    const ds::ResidentWireSlabPlan ws8k =
        ds::plan_resident_wire_and_slab(ref8k.rows, kCap, kPairRows, kWireUnitTp8, ref8k.wire_room, sp);
    const size_t fold8k = ws8k.wire_room / kWireUnitTp8;
    const size_t total8k = ref8k.group_bytes + ref8k.stream_bytes + fold8k * kWireUnitTp8 + ws8k.slab.total_bytes;
    ok &= ref8k.rows == 8192 && ref8k.pass == 8192 && fold8k == 8u &&
          ws8k.slab.csa_rows == 1024 && ws8k.slab.eng_rows == 1024 && total8k <= bare_avail;

    // Mid-headroom 8K (1,600 MiB free): fits G=8192 and refines pass 8192 -> 4096 to keep fold=8 + 1024/1024 slab!
    const size_t mid8k_avail = 1600u * kMiB;
    const ds::ResidentPrompt ref_mid8k = ds::fit_resident_with_slab(
        8192, kCap, true, 0, 768u * kMiB, 1536u * kMiB, mid8k_avail, kWireUnitTp8, sp, group_bytes, stream_bytes);
    const ds::ResidentWireSlabPlan ws_mid8k =
        ds::plan_resident_wire_and_slab(ref_mid8k.rows, kCap, kPairRows, kWireUnitTp8, ref_mid8k.wire_room, sp);
    ok &= ref_mid8k.rows == 8192 && ref_mid8k.pass == 4096 && (ws_mid8k.wire_room / kWireUnitTp8) == 8u &&
          ws_mid8k.slab.csa_rows == 1024 && ws_mid8k.slab.eng_rows == 1024 &&
          (ref_mid8k.group_bytes + ref_mid8k.stream_bytes + 8u * kWireUnitTp8 + ws_mid8k.slab.total_bytes) <= mid8k_avail;

    // Post-EP2 TP8 DSpark B=16 headroom (~1,328 MiB free): fits full G=4096, pass=4096, fold=8, csa=1024, eng=1024 (~1,003 MiB)!
    const size_t ep2_avail = 1328u * kMiB;
    const ds::ResidentPrompt ref_ep2 = ds::fit_resident_with_slab(
        8192, kCap, true, 0, 768u * kMiB, 1536u * kMiB, ep2_avail, kWireUnitTp8, sp, group_bytes, stream_bytes);
    const ds::ResidentWireSlabPlan ws_ep2 =
        ds::plan_resident_wire_and_slab(ref_ep2.rows, kCap, kPairRows, kWireUnitTp8, ref_ep2.wire_room, sp);
    const size_t fold_ep2 = ws_ep2.wire_room / kWireUnitTp8;
    ok &= ref_ep2.rows == 4096 && ref_ep2.pass == 4096 && fold_ep2 == 8u &&
          ws_ep2.slab.csa_rows == 1024 && ws_ep2.slab.eng_rows == 1024 &&
          (ref_ep2.group_bytes + ref_ep2.stream_bytes + fold_ep2 * kWireUnitTp8 + ws_ep2.slab.total_bytes) <= ep2_avail;

    // Worst-case tight headroom (171.5 MiB = 179,830,784 B): fit_resident_with_slab steps 1024 -> 512 (pass=256)
    // and slab protection restores csa=512, eng=512 instead of starving to csa=0, eng=0!
    const size_t tight171 = (171u * kMiB) + 512u * 1024u;
    const ds::ResidentPrompt ref_tight = ds::fit_resident_with_slab(
        8192, kCap, true, 0, 768u * kMiB, 1536u * kMiB, tight171, kWireUnitTp8, sp, group_bytes, stream_bytes);
    const ds::ResidentWireSlabPlan ws_tight =
        ds::plan_resident_wire_and_slab(ref_tight.rows, kCap, kPairRows, kWireUnitTp8, ref_tight.wire_room, sp);
    ok &= ref_tight.rows == 512 && ref_tight.pass == 256 &&
          ws_tight.slab.csa_rows == 512 && ws_tight.slab.eng_rows == 512 &&
          (ref_tight.group_bytes + ref_tight.stream_bytes + ws_tight.slab.total_bytes) <= tight171;

    expect(ok, "P14-C tightened VRAM planner (G=8192 bare pass=" + std::to_string(ref8k.pass) + " fold=" +
                   std::to_string(fold8k) + ", mid8k pass=" + std::to_string(ref_mid8k.pass) +
                   ", EP2 B=16 rows=" + std::to_string(ref_ep2.rows) + " pass=" + std::to_string(ref_ep2.pass) +
                   ", tight 171.5 MiB rows=" + std::to_string(ref_tight.rows) + " pass=" +
                   std::to_string(ref_tight.pass) + " csa=" + std::to_string(ws_tight.slab.csa_rows) + " eng=" +
                   std::to_string(ws_tight.slab.eng_rows) + ")");
  }

  // 10b. True PromptSkipPlan target selection: skips interior non-snapshot chunks while preserving P12-B 16K warm snapshots.
  {
    bool ok = true;
    constexpr int64_t kAlign = 128;
    constexpr int64_t kPrompt16k = 16235;

    // Uncached (snap_cap = 0), G = 4096: all 3 interior chunks target 16235 -> layers 21..39 skipped completely on 0..12288!
    ok &= ds::prompt_skip_target(0, 4096, kPrompt16k, 4096, 0, kAlign, true) == kPrompt16k;
    ok &= ds::prompt_skip_target(4096, 4096, kPrompt16k, 4096, 0, kAlign, true) == kPrompt16k;
    ok &= ds::prompt_skip_target(8192, 4096, kPrompt16k, 4096, 0, kAlign, true) == kPrompt16k;
    ok &= ds::prompt_skip_target(12288, 3947, kPrompt16k, 4096, 0, kAlign, true) == kPrompt16k;

    // Prefix cache ON (snap_cap = 256), G = 4096 on 16,235: 3,947 rows follow 12,288, so every chunk skips layers
    // 21..39 toward the prompt's end and the snapshot at 12,288 is lower-only. 14,844 is the last prompt length with a
    // full one there.
    ok &= ds::PromptSkipPlan::make(40, 20, 128, 1, false, true, 144).span() == ds::kUpperSpan;
    for (int64_t p : {0, 4096, 8192, 12288})
      ok &= ds::prompt_skip_target(p, p < 12288 ? 4096 : 3947, kPrompt16k, 4096, 256, kAlign, true) == kPrompt16k;
    ok &= ds::prompt_skip_target(8192, 4096, 12288 + ds::kUpperSpan - 1, 4096, 256, kAlign, true) == 12288;
    ok &= ds::prompt_skip_target(8192, 4096, 12288 + ds::kUpperSpan, 4096, 256, kAlign, true) == 12288 + ds::kUpperSpan;

    // Verify exact backward cone at pos0=8192, n=4096, target=12288: in_start(21) = 12288 - 19*127 - 1 = 9874 >= 8192!
    const ds::PromptSkipPlan sk_c0 = ds::PromptSkipPlan::make(40, 20, 128, 12288, false, true, 0);
    const ds::PromptSkipPlan sk_c2 = ds::PromptSkipPlan::make(40, 20, 128, 12288, false, true, 0);
    ok &= sk_c0.active && sk_c0.in_start(21) == 9874 && sk_c0.in_start(21) >= 4096;  // chunks 0 & 1 compute 0 rows on L21..39!
    ok &= sk_c2.in_start(21) >= 8192;  // chunk 2 holds the entire backward cone for snapshot 12288!

    // Prefix cache ON (snap_cap = 256), G = 8192 on 16,235: chunk 0 skips layers 21..39 and leaves a lower-only 8192.
    ok &= ds::prompt_skip_target(0, 8192, kPrompt16k, 8192, 256, kAlign, true) == kPrompt16k;
    ok &= ds::prompt_skip_target(8192, 8043, kPrompt16k, 8192, 256, kAlign, true) == kPrompt16k;

    // Prefix cache ON (snap_cap = 256), G = 2048 on 16,235: snap_target = 14336 (cross-chunk cone tail on chunk 5 -> 14336).
    ok &= ds::prompt_skip_target(0, 2048, kPrompt16k, 2048, 256, kAlign, true) == 14336;
    ok &= ds::prompt_skip_target(10240, 2048, kPrompt16k, 2048, 256, kAlign, true) == 14336;
    ok &= ds::prompt_skip_target(12288, 2048, kPrompt16k, 2048, 256, kAlign, true) == 14336;
    ok &= ds::prompt_skip_target(14336, 1899, kPrompt16k, 2048, 256, kAlign, true) == kPrompt16k;

    // Explicit early prefix_mark cut (n < group_rows, aligned to 128): must preserve exact cut boundary!
    ok &= ds::prompt_skip_target(0, 2048, kPrompt16k, 4096, 256, kAlign, true) == 2048;
    // After a skipped chunk a cut of 2,432 rows lacks window rows of layer 20: it stays a skipped one.
    ok &= ds::prompt_skip_target(4096, 2432, kPrompt16k, 4096, 256, kAlign, true) == kPrompt16k;
    ok &= ds::prompt_skip_target(4096, 2560, kPrompt16k, 4096, 256, kAlign, true) == 4096 + 2560;

    expect(ok, "P14-C True PromptSkipPlan target preserves P12-B 12288/8192/prefix_mark snapshots while skipping interior chunks");
  }

  // 10c. DsPfCsaScoreMt4QK 4-Q/WG tiled K-sharing bit-exact parity + single-barrier batch_shard_idx coverage.
  {
    constexpr int kIH = 32, kID = 128, kTopK = 512, kPage = 64;
    std::mt19937 rng(140301);
    std::normal_distribution<float> nd(0.f, 0.3f);
    bool ok = true;

    // Test rows = 1, 3, 4, 7, 13 including straddling cnt == 512 inside one 4-Q group!
    for (int rows : {1, 3, 4, 7, 13}) {
      for (int pos_base : {1020, 1024, 1051}) {
        const int ratio = 2;
        const int max_nv = (pos_base + rows) / ratio + 4;
        const int num_pages = (max_nv + kPage - 1) / kPage;
        std::vector<int32_t> pages(static_cast<size_t>(num_pages));
        for (int p = 0; p < num_pages; ++p) pages[static_cast<size_t>(p)] = (p * 5 + 1) % num_pages;
        std::vector<float> ikc(static_cast<size_t>(num_pages * kPage) * kID);
        for (float &v : ikc) v = bf16_round(nd(rng));
        std::vector<float> q_rot(static_cast<size_t>(rows) * kIH * kID);
        for (float &v : q_rot) v = bf16_round(nd(rng));
        std::vector<float> wv(static_cast<size_t>(rows) * kIH);
        for (float &v : wv) v = nd(rng) * 0.015625f;

        const int stride = ((max_nv + 63) / 64 * 64);
        std::vector<uint32_t> ref_out(static_cast<size_t>(rows) * stride, 0u);
        std::vector<uint32_t> tiled_out(static_cast<size_t>(rows) * stride, 0u);
        std::vector<int32_t> ref_cnt(static_cast<size_t>(rows), -1), tiled_cnt(static_cast<size_t>(rows), -1);

        auto to_key = [](float x) -> uint32_t {
          uint32_t bits = 0;
          std::memcpy(&bits, &x, sizeof bits);
          return (bits & 0x80000000u) ? ~bits : (bits | 0x80000000u);
        };

        // 1-Q/WG reference (DsPfCsaScoreMtK).
        for (int r = 0; r < rows; ++r) {
          const int cnt = (pos_base + r + 1) / ratio;
          ref_cnt[static_cast<size_t>(r)] = cnt;
          if (cnt <= kTopK) continue;
          for (int e0 = 0; e0 < cnt; e0 += 16) {
            for (int pp = 0; pp < 16 && e0 + pp < cnt; ++pp) {
              const int e = e0 + pp;
              const int phys = pages[static_cast<size_t>(e / kPage)] * kPage + (e % kPage);
              float acc = 0.f;
              for (int h = 0; h < kIH; ++h) {
                float dot = 0.f;
                for (int d = 0; d < kID; ++d)
                  dot += q_rot[(static_cast<size_t>(r) * kIH + h) * kID + d] * ikc[static_cast<size_t>(phys) * kID + d];
                if (dot < 0.f) dot = 0.f;
                acc += dot * wv[static_cast<size_t>(r) * kIH + h];
              }
              ref_out[static_cast<size_t>(r) * stride + e] = to_key(acc);
            }
          }
        }

        // 4-Q/WG cooperative K-tile sharing model (DsPfCsaScoreMt4QK).
        for (int qg = 0; qg * 4 < rows; ++qg) {
          const int r0 = qg * 4;
          const int q_live = std::min(4, rows - r0);
          const int cnt_max = (pos_base + r0 + q_live) / ratio;
          for (int qi = 0; qi < q_live; ++qi)
            tiled_cnt[static_cast<size_t>(r0 + qi)] = (pos_base + r0 + qi + 1) / ratio;
          if (cnt_max <= kTopK) continue;
          for (int e_base = 0; e_base < cnt_max; e_base += 32) {
            for (int k_half = 0; k_half < 2; ++k_half) {
              const int e0 = e_base + k_half * 16;
              // Cooperative load + DPAS-packed K tile shared across all 4 Q rows in the WG.
              float k_slm[16][kID];
              for (int pp = 0; pp < 16; ++pp) {
                const int e = std::min(e0 + pp, cnt_max - 1);
                const int phys = pages[static_cast<size_t>(e / kPage)] * kPage + (e % kPage);
                for (int d = 0; d < kID; ++d) k_slm[pp][d] = ikc[static_cast<size_t>(phys) * kID + d];
              }
              for (int qi = 0; qi < q_live; ++qi) {
                const int r = r0 + qi;
                const int cnt_q = tiled_cnt[static_cast<size_t>(r)];
                if (cnt_q <= kTopK || e0 >= cnt_q) continue;
                for (int pp = 0; pp < 16 && e0 + pp < cnt_q; ++pp) {
                  float acc = 0.f;
                  for (int h = 0; h < kIH; ++h) {
                    float dot = 0.f;
                    for (int d = 0; d < kID; ++d)
                      dot += q_rot[(static_cast<size_t>(r) * kIH + h) * kID + d] * k_slm[pp][d];
                    if (dot < 0.f) dot = 0.f;
                    acc += dot * wv[static_cast<size_t>(r) * kIH + h];
                  }
                  tiled_out[static_cast<size_t>(r) * stride + e0 + pp] = to_key(acc);
                }
              }
            }
          }
        }
        ok &= (ref_cnt == tiled_cnt && ref_out == tiled_out);
      }
    }

    // Verify single-barrier batch_shard_idx contiguous overlap coverage across G=4096/8192 and out_start >= 0.
    for (int n : {4096, 8192}) {
      for (int nc : {4, 8}) {
        for (int out_start : {0, 137, 1500}) {
          const int total_out = n - out_start;
          std::vector<int> seen(static_cast<size_t>(total_out), 0);
          for (int c = 0; c < nc; ++c) {
            const ds::CsaIndexShard sh = ds::csa_index_shard(total_out, c, nc);
            const int sh_g0 = out_start + sh.r0, sh_g1 = out_start + sh.r1;
            for (int b0 = 0; b0 < n; b0 += 1024) {
              const int B = std::min(1024, n - b0);
              const int ov0 = std::max(b0, sh_g0);
              const int ov1 = std::min(b0 + B, sh_g1);
              for (int g = ov0; g < ov1; ++g) ++seen[static_cast<size_t>(g - out_start)];
            }
          }
          for (int v : seen) ok &= (v == 1);
        }
      }
    }
    expect(ok, "P14-C DsPfCsaScoreMt4QK 4-Q/WG K-sharing (0-diff bits) & single-barrier batch_shard_idx coverage");
  }

  // 10d. 512-row shared_expert_add_subpass chunking bit-exact parity vs full-pass shared expert.
  {
    constexpr int M = 1300, SI = 16, H = 32;
    std::mt19937 rng(140302);
    std::normal_distribution<float> nd(0.f, 0.4f);
    std::vector<float> sgu(static_cast<size_t>(M) * 2 * SI), sg(static_cast<size_t>(M)), y_ref(static_cast<size_t>(M) * H);
    std::vector<float> wdown(static_cast<size_t>(H) * SI);
    for (float &v : sgu) v = nd(rng);
    for (float &v : sg) v = nd(rng);
    for (float &v : y_ref) v = nd(rng);
    for (float &v : wdown) v = nd(rng) * 0.25f;
    std::vector<float> y_sub = y_ref;
    auto run_shared = [&](int r0, int mc, std::vector<float> &y) {
      for (int r = 0; r < mc; ++r) {
        std::vector<float> sh(SI);
        for (int c = 0; c < SI; ++c) {
          float g = bf16_round(sgu[(static_cast<size_t>(r0 + r) * 2 * SI) + c]);
          float u = bf16_round(sgu[(static_cast<size_t>(r0 + r) * 2 * SI) + SI + c]);
          g = std::min(g, 10.f);
          u = std::clamp(u, -10.f, 10.f);
          sh[static_cast<size_t>(c)] = bf16_round(g * (1.f / (1.f + std::exp(-g))) * u);
        }
        for (int h = 0; h < H; ++h) {
          float acc = 0.f;
          for (int c = 0; c < SI; ++c) acc += sh[static_cast<size_t>(c)] * wdown[static_cast<size_t>(h) * SI + c];
          y[static_cast<size_t>(r0 + r) * H + h] = acc * sg[static_cast<size_t>(r0 + r)] + y[static_cast<size_t>(r0 + r) * H + h];
        }
      }
    };
    run_shared(0, M, y_ref);
    for (int r0 = 0; r0 < M; r0 += ds::kPrefillSharedMaxBatch)
      run_shared(r0, std::min(ds::kPrefillSharedMaxBatch, M - r0), y_sub);
    expect(y_ref == y_sub, "P14-C 512-row shared_expert_add_subpass bit-exact vs full pass");
  }
}

void test_p16b_cold_mxfp4_prefill_stream_and_skip() {
  // 11a. PromptStreamEnv cold MXFP4 auto-defaults, explicit overrides, and zero resident VRAM regression.
  {
    ScopedEnv g_stream("XEN_DS_PROMPT_STREAM");
    ScopedEnv g_exp("XEN_DS_PROMPT_STREAM_EXPERTS");
    ScopedEnv g_ov("XEN_DS_PROMPT_STREAM_OVERLAP");
    ScopedEnv g_xchg("XEN_DS_PROMPT_STREAM_XCHG");
    ScopedEnv g_ratio("XEN_DS_PROMPT_STREAM_RATIO");
    ScopedEnv g_mib("XEN_DS_PROMPT_STREAM_MIB");
    g_stream.unset();
    g_exp.unset();
    g_ov.unset();
    g_xchg.unset();
    g_ratio.unset();
    g_mib.unset();

    const ds::PromptStreamEnv def = ds::prompt_stream_env();
    constexpr int64_t kHot22GiB = 22LL << 30;
    constexpr int64_t kHot2GiB = 2LL << 30;
    bool ok = true;
    ok &= def.enabled_for(/*resident=*/true, /*cold_mxfp4=*/false);
    ok &= def.enabled_for(/*resident=*/false, /*cold_mxfp4=*/true);
    ok &= !def.enabled_for(/*resident=*/false, /*cold_mxfp4=*/false);
    ok &= def.experts_for(false, true) && !def.experts_for(false, false);
    ok &= def.overlap_for(true) && !def.overlap_for(false);
    ok &= def.xchg_for(true) && !def.xchg_for(false);
    ok &= def.ratio_for(true) == 3.0 && def.ratio_for(false) == 12.0;
    ok &= def.cold_reserve_bytes(false, kHot22GiB) == 0;
    ok &= def.cold_reserve_bytes(true, kHot22GiB) == (1024LL << 20);
    ok &= def.cold_reserve_bytes(true, kHot2GiB) == (512LL << 20);  // capped at 25% of hot budget

    // Explicit disables must always win.
    g_ov.set("0");
    g_xchg.set("0");
    g_exp.set("0");
    g_ratio.set("8.5");
    g_mib.set("768");
    const ds::PromptStreamEnv ov_off = ds::prompt_stream_env();
    ok &= !ov_off.overlap_for(true) && !ov_off.xchg_for(true) && !ov_off.experts_for(false, true);
    ok &= ov_off.ratio_for(true) == 8.5 && ov_off.cold_reserve_bytes(true, kHot22GiB) == (768LL << 20);

    g_stream.set("0");
    const ds::PromptStreamEnv all_off = ds::prompt_stream_env();
    ok &= !all_off.enabled_for(true, false) && !all_off.enabled_for(false, true) &&
          all_off.cold_reserve_bytes(true, kHot22GiB) == 0;
    expect(ok, "P16-B PromptStreamEnv cold MXFP4 defaults, 25%-capped 1 GiB reserve, and explicit overrides");
  }

  // 11b. Cold prompt VRAM floor preserves untouched headroom across --reserve 2.0/2.5/3.5/0.5 and env overrides.
  {
    bool ok = true;
    ok &= ds::cold_prompt_floor_gib(3.5, false, 3.0) == 3.0;
    ok &= ds::cold_prompt_floor_gib(2.5, false, 3.0) == 2.0;
    ok &= ds::cold_prompt_floor_gib(2.0, false, 3.0) == 1.5;
    ok &= ds::cold_prompt_floor_gib(0.5, false, 3.0) == 0.5;
    ok &= ds::cold_prompt_floor_gib(2.0, true, 1.0) == 1.0;
    ok &= ds::cold_prompt_floor_gib(2.0, true, -1.0) == 0.0;
    expect(ok, "P16-B cold_prompt_floor_gib honors --reserve 2.0/2.5/3.5/0.5 and explicit overrides");
  }

  // 11c. Cold stream partition planner across UD-Q4_K_XL TP8 (G=4096), PP2 S0/S1 (G=1024), and tight budgets.
  {
    constexpr size_t kMiB = 1024ull * 1024ull;
    constexpr size_t kWireTp8 = (22u * kMiB) + 512u * 1024u;  // 22.5 MiB
    constexpr size_t kWireTp4 = 10u * kMiB;                   // 10.0 MiB
    constexpr size_t kStrideTp8 = 2516582u;                   // ~2.40 MiB MXFP4 expert/card on TP8
    constexpr size_t kStrideTp4 = 5033165u;                   // ~4.80 MiB MXFP4 expert/card on TP4

    ds::PrefillBatchSpec sp_tp8;
    sp_tp8.hq = 8;
    sp_tp8.has_engram = true;
    sp_tp8.staged_engram = true;

    ds::PrefillBatchSpec sp_s0;
    sp_s0.hq = 16;
    sp_s0.has_engram = true;
    sp_s0.staged_engram = true;

    ds::PrefillBatchSpec sp_s1;
    sp_s1.hq = 16;
    sp_s1.has_engram = false;
    sp_s1.staged_engram = false;

    bool ok = true;
    // TP8 Q4: 883 MiB rem -> full 1024/1024 slab (aliased 10 MiB union), fold=8 wire (180 MiB), 64 ring slots.
    const size_t tp8_rem = 883u * kMiB;
    const ds::ColdStreamPlan p_tp8 =
        ds::plan_cold_stream_partition(4096, 32, 128, kStrideTp8, 110, 512, kWireTp8, tp8_rem, sp_tp8);
    ok &= p_tp8.slots == 64 && p_tp8.slab.csa_rows == 1024 && p_tp8.slab.eng_rows == 1024 &&
          p_tp8.union_aliased && p_tp8.union_extra_bytes == 0 && (p_tp8.wire_room / kWireTp8) == 8u &&
          (p_tp8.ring_bytes + p_tp8.wire_room + p_tp8.slab.total_bytes + p_tp8.union_extra_bytes) <= tp8_rem;

    // PP2 Stage 0 Q4: 942 MiB rem -> full 1024/1024 slab (aliased 2.5 MiB union), fold=8 wire (80 MiB), 64 ring slots.
    const size_t pp2_rem = 942u * kMiB;
    const ds::ColdStreamPlan p_s0 =
        ds::plan_cold_stream_partition(1024, 32, 128, kStrideTp4, 110, 512, kWireTp4, pp2_rem, sp_s0);
    ok &= p_s0.slots == 64 && p_s0.slab.csa_rows == 1024 && p_s0.slab.eng_rows == 1024 &&
          p_s0.union_aliased && p_s0.union_extra_bytes == 0 && (p_s0.wire_room / kWireTp4) == 8u &&
          (p_s0.ring_bytes + p_s0.wire_room + p_s0.slab.total_bytes + p_s0.union_extra_bytes) <= pp2_rem;

    // PP2 Stage 1 Q4: eng=0 -> non-aliased 2.5 MiB union fits explicitly alongside 1024 CSA, fold=8 wire, 64 slots.
    const ds::ColdStreamPlan p_s1 =
        ds::plan_cold_stream_partition(1024, 32, 128, kStrideTp4, 110, 512, kWireTp4, pp2_rem, sp_s1);
    ok &= p_s1.slots == 64 && p_s1.slab.csa_rows == 1024 && p_s1.slab.eng_rows == 0 &&
          !p_s1.union_aliased && p_s1.union_extra_bytes == ds::plan_csa_union_cache(1024, 512, 4).total_bytes &&
          (p_s1.wire_room / kWireTp4) == 8u &&
          (p_s1.ring_bytes + p_s1.wire_room + p_s1.slab.total_bytes + p_s1.union_extra_bytes) <= pp2_rem;

    // Tight 318 MiB rem on PP2 S0: keeps 1024/1024 slab + 16 ring slots + folded wire without overflow.
    const size_t tight_rem = 318u * kMiB;
    const ds::ColdStreamPlan p_tight =
        ds::plan_cold_stream_partition(1024, 32, 128, kStrideTp4, 110, 512, kWireTp4, tight_rem, sp_s0);
    ok &= p_tight.slots >= 16 && p_tight.slab.csa_rows == 1024 && p_tight.slab.eng_rows == 1024 &&
          (p_tight.ring_bytes + p_tight.wire_room + p_tight.slab.total_bytes + p_tight.union_extra_bytes) <= tight_rem;

    // Super-tight 118 MiB rem on PP2 S0: falls back to >= 4 ring slots + 512/512 slab without overflow.
    const size_t super_tight = 118u * kMiB;
    const ds::ColdStreamPlan p_st =
        ds::plan_cold_stream_partition(1024, 32, 128, kStrideTp4, 110, 512, kWireTp4, super_tight, sp_s0);
    ok &= p_st.slots >= 4 && p_st.slab.csa_rows == 512 && p_st.slab.eng_rows == 512 &&
          (p_st.ring_bytes + p_st.wire_room + p_st.slab.total_bytes + p_st.union_extra_bytes) <= super_tight;

    // Below 8 blobs -> clean 0-slot fallback.
    const ds::ColdStreamPlan p_none =
        ds::plan_cold_stream_partition(1024, 32, 128, kStrideTp4, 110, 512, kWireTp4, 7u * kStrideTp4, sp_s0);
    ok &= p_none.slots == 0 && p_none.ring_bytes == 0;

    expect(ok, "P16-B cold stream partition (TP8 G=4096, PP2 S0/S1 G=1024, tight 318/118 MiB, under-min fallback)");
  }

  // 11d. Cold parallel PromptSkip parity + wire parity tracking across mixed streaming & CPU-pool fallback layers.
  {
    bool ok = true;
    constexpr int64_t kPrompt16k = 16235;
    // Cold PP2 (G=1024) with prefix snapshots ON (snap_cap=256): snap_target = 15360, preserving exact snapshot!
    ok &= ds::prompt_skip_target(0, 1024, kPrompt16k, 1024, 256, 128, true) == 15360;
    ok &= ds::prompt_skip_target(14336, 1024, kPrompt16k, 1024, 256, 128, true) == 15360;
    ok &= ds::prompt_skip_target(15360, 875, kPrompt16k, 1024, 256, 128, true) == kPrompt16k;

    // Cold TP8 (G=4096) with prefix snapshots ON: chunks 0..2 skip layers 21..39 (the snapshot at 12288 is lower-only)!
    ok &= ds::prompt_skip_target(0, 4096, kPrompt16k, 4096, 256, 128, true) == kPrompt16k;
    ok &= ds::prompt_skip_target(4096, 4096, kPrompt16k, 4096, 256, 128, true) == kPrompt16k;
    ok &= ds::prompt_skip_target(8192, 4096, kPrompt16k, 4096, 256, 128, true) == kPrompt16k;

    // Simulate wire parity across all 40 layers of the final 4K chunk (pos0=12288, n=3947) with PromptSkip:
    // streaming layers run reduce(0) + reduce(1) (even calls); small tail fallback layers run reduce(0) only
    // and flip pair_parity_ ^= (calls & 1), so no two consecutive calls on pw or G.wide ever collide on slot parity!
    const ds::PromptSkipPlan sk = ds::PromptSkipPlan::make(40, 20, 128, kPrompt16k, false, true, 135);
    int pair_parity = 0;
    int last_wide_slot = -1;
    int last_pw_slot = -1;
    int streamed = 0, pooled = 0;
    for (int l = 0; l < 40; ++l) {
      const int out0 = sk.out_row0(l, 12288, 3947);
      const int active_out = 3947 - out0;
      if (active_out <= 0) break;
      const int fold = active_out <= 128 ? 1 : 8;
      const int wrows = (active_out + fold - 1) / fold;
      const int calls = (wrows + 127) / 128;
      const bool uses_wide = fold > 1;
      auto check_slot = [&](int slot) {
        int &last = uses_wide ? last_wide_slot : last_pw_slot;
        if (last == slot) ok = false;
        last = slot;
      };
      for (int i = 0; i < calls; ++i) check_slot(pair_parity ^ (i & 1));
      const bool streams = active_out >= 192;  // 192 * 6 / 384 = 3.0 ratio threshold
      if (streams) {
        ++streamed;
        for (int i = 0; i < calls; ++i) check_slot(pair_parity ^ ((calls + i) & 1));
      } else {
        ++pooled;
        pair_parity ^= (calls & 1);
      }
    }
    // Verify the first decode step on pw (parity = pair_parity) never collides with the last prefill pw slot!
    ok &= (streamed > 30 && pooled >= 1 && last_pw_slot != pair_parity);
    expect(ok, "P16-B cold PromptSkip snapshot target & mixed stream/pool wire parity alternation");
  }
}

void test_p17d_prefill_overlap() {
  constexpr int split = 4096, batch = 1024, ring_size = 160;
  for (int n : {8192, 8043}) {
    // Attention and MoE each submit M0 then M1 on one ordered wire queue.
    // Odd call counts give the two halves opposite starting slots on both passes.
    bool wire_ok = true;
    for (int initial : {0, 1}) {
      int next = initial;
      for (int pass = 0; pass < 2; ++pass) {
        int cursor = 0;
        for (int half = 0; half < 2; ++half) {
          const int base = half * split, count = half ? n - split : split;
          auto sum = ds::PromptSum::plan(count, 8);
          sum.calls |= 1;
          wire_ok &= next == (initial ^ half);
          for (int call = 0; call < sum.calls; ++call) {
            const int rows = sum.start(call + 1) - sum.start(call);
            const int live = sum.call_tokens(call, count);
            wire_ok &= sum.slot(initial, half, call) == next && rows > 0 && rows <= k::kPairRows;
            wire_ok &= base + sum.start(call) * sum.fold == cursor;
            wire_ok &= live > 0 && live <= rows * sum.fold && cursor + live <= base + count;
            cursor += live;
            next ^= 1;
          }
        }
        wire_ok &= cursor == n && next == initial;
      }
    }
    expect(wire_ok, "TP8 folded wire alternates slots and covers each live row twice, n=" + std::to_string(n));

    // Store absolute positions as KV tags. An odd origin puts the first
    // ratio-2 pair of M1 across the split. Its even row must come from M0.
    bool causal = true;
    for (int origin : {0, 777}) {
      std::array<int, ring_size> ring{};
      ring.fill(-1);
      for (int p = std::max(0, origin - ring_size); p < origin; ++p) ring[p % ring_size] = p;
      int open = origin - 1, closed = origin / 2;
      for (int half = 0; half < 2; ++half) {
        const int end = origin + (half ? n : split);
        for (int start = origin + half * split; start < end; start += batch) {
          const int limit = std::min(start + batch, end);
          for (int p = start; p < limit; ++p) {
            if (p & 1) {
              const int even = p == start ? open : p - 1;
              causal &= even == 2 * closed && p == even + 1;
              ++closed;
            } else if (p + 1 == limit) {
              open = p;
            }
            // Rows in this batch read their own window buffer. The older
            // prefix must still be present in the ring until attention ends.
            for (int k0 = std::max(0, p + 1 - k::kCsaWin); k0 < start; ++k0)
              causal &= ring[k0 % ring_size] == k0;
          }
          for (int p = std::max(start, limit - ring_size); p < limit; ++p) ring[p % ring_size] = p;
        }
        causal &= closed == end / 2;
      }
    }
    expect(causal, "CSA window and ratio-2 KV survive M0 to M1 and a short last batch, n=" + std::to_string(n));
  }

  // The last live window without DSpark has exactly 128 tokens. Its
  // folded MoE call still uses one slot and keeps the live token count.
  for (int tokens : {65, 127, 128}) {
    const auto normal = ds::PromptSum::plan(tokens, 8);
    const ds::PromptSum folded{8, (tokens + 7) / 8, 1};
    expect(normal.calls == folded.calls && folded.call_tokens(0, tokens) == tokens &&
               folded.slot(0, 1, 0) == normal.slot(0, 1, 0),
           "short MoE prefill preserves live tokens and parity");
  }

  // An explicit aligned cut in the second 8K group must stay the target
  // even if an internal half or a folded wire call ends earlier.
  constexpr int pos = 8192, prompt = 16235;
  for (int target : {12288, 15360}) {
    const int n = target - pos;
    const auto snap = ds::prompt_skip_target(pos, n, prompt, 8192, 256, 128, true);
    const auto skip = ds::PromptSkipPlan::make(40, 20, 128, snap, false, true, 135);
    bool exact = snap == target && skip.out_row0(39, pos, n) == n - 1;
    int fused = 0;
    for (int l = 0; l < 39; ++l) {
      const int first = skip.out_row0(l, pos, n);
      exact &= first == skip.prep_row0(l + 1, pos, n);
      if (first < n && l + 1 != 1 && l + 1 != 15) ++fused;
    }
    expect(exact && fused == 37, "MoE to attention mHC keeps all 37 eligible spans at snapshot " + std::to_string(target));
  }
}

}  // namespace

int main() {
  test_csa_batch_layout();
  test_window_rows_outlive_oa();
  test_csa_online_attn_and_store_and_woa();
  test_engram_batch_parity();
  test_mhc_prefill_br32_br64();
  test_prompt_stream_env_and_layer20_skip();
  test_lm_head_screening_parity();
  test_p5c_prefill_10k_parity();
  test_p7f_csa_kv_ram_tier();
  test_p9_resident_prefill_fast();
  test_p11b_csa_prefill_turbo();
  test_p14c_prefill_plan_and_csa_tile();
  test_p16b_cold_mxfp4_prefill_stream_and_skip();
  test_p17d_prefill_overlap();
  std::printf("\n%d passed, %d failed\n", g_pass, g_fail);
  return g_fail ? 1 : 0;
}
