// Changed by khr0za.
// Host-only gate for QSA (precise floating point, like the code under test): YaRN correction
// bounds, the rotary table, the int8 KV codes.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <numeric>
#include <random>
#include <string>
#include <vector>

#include "xenithium/kernels/pack.hpp"
#include "xenithium/kernels/attention/qsa_parts.hpp"
#include "xenithium/kernels/attention/qsa_ref.hpp"
#include "xenithium/kernels/attention/qsa_shape.hpp"
#include "xenithium/kernels/attention/trained_qsa_pages.hpp"

namespace {
namespace k = xenithium::kernels;
int g_failures = 0;
void expect(bool ok, const std::string &what) {
  std::printf("[%s] %s\n", ok ? "PASS" : "FAIL", what.c_str());
  if (!ok) ++g_failures;
}
float bfr(float v) { return k::bf16_value(k::bf16_bits(v)); }

void test_host() {
  {
    bool ok = true;
    const int dims[3] = {64, 128, 256}, lo[3] = {14, 28, 56}, hi[3] = {22, 43, 85};
    for (int i = 0; i < 3; ++i) {
      const auto b = k::qsa_yarn_bounds(dims[i], 1e7, 262144, 32, 1);
      ok &= b.low == lo[i] && b.high == hi[i];
    }
    expect(ok, "YaRN correction bounds at factor 2, theta 1e7, 262,144 trained: 14/22, 28/43, 56/85 (rotary 64 / 128 / 256)");
  }
  {
    const auto t = k::qsa_rope_table(300000, 64, 1e7, k::QsaYarn{});
    bool ok = true;
    for (int64_t p : {0LL, 1LL, 777LL, 262143LL, 299999LL})
      for (int i = 0; i < 32; ++i) {
        const float inv = 1.0f / std::pow(1e7f, static_cast<float>(2 * i) / 64.f);
        const float ang = static_cast<float>(p) * inv;
        ok &= t[p * 64 + i] == k::bf16_bits(static_cast<float>(std::cos(static_cast<double>(ang))));
        ok &= t[p * 64 + 32 + i] == k::bf16_bits(static_cast<float>(std::sin(static_cast<double>(ang))));
      }
    k::QsaYarn y2;
    y2.factor = 2;
    const auto t2 = k::qsa_rope_table(4, 64, 1e7, y2);
    const auto b = k::qsa_yarn_bounds(64, 1e7, 262144, 32, 1);
    const float mscale = static_cast<float>(1 + 0.1 * std::log(2.0));
    ok &= t2[0] == k::bf16_bits(mscale);  // cos(0) = attention factor
    for (int i = 0; i < 32; ++i) {
      const float pf = std::pow(1e7f, static_cast<float>(2 * i) / 64.f);
      const float want = i < b.low ? 1.0f / pf : (i > b.high ? 1.0f / (2.f * pf) : -1.f);
      if (want < 0) continue;
      ok &= t2[64 + i] == k::bf16_bits(static_cast<float>(std::cos(static_cast<double>(1.f * want))) * mscale);
    }
    expect(ok, "rotary table: factor 1 == the plain fp32-angle formula; YaRN 2: cos(0) = 1 + 0.1 ln 2, pairs below / above the ramp keep / halve");
  }
  {
    // The load's automatic factor for a max context (qsa_yarn_for): 1 up to the trained positions, past them the
    // smallest factor in steps of 0.01 reaching it; whole factors exact, so their tables equal the integer rule's.
    struct Case {
      int64_t ctx, trained;
      double factor;
    };
    const Case cs[] = {{64, 262144, 1.0},        {262144, 262144, 1.0},    {262208, 262144, 1.01},  {333000, 262144, 1.28},
                       {524288, 262144, 2.0},    {524352, 262144, 2.01},   {1048576, 262144, 4.0},  {1048576, 524288, 2.0},
                       {600000, 524288, 1.15}};
    bool ok = true;
    for (const Case &c : cs) {
      const k::QsaYarn y = k::qsa_yarn_for(c.ctx, c.trained);
      const bool hit = y.factor == c.factor && y.orig == c.trained && y.attn_factor == 0;
      const bool reaches = static_cast<double>(c.trained) * y.factor >= static_cast<double>(c.ctx);
      const bool smallest = y.factor == 1.0 || static_cast<double>(c.trained) * (y.factor - 0.01) < static_cast<double>(c.ctx);
      if (!(hit && reaches && smallest))
        std::printf("  qsa_yarn_for(%lld, %lld) = %.6f (want %.2f)\n", static_cast<long long>(c.ctx), static_cast<long long>(c.trained), y.factor, c.factor);
      ok &= hit && reaches && smallest;
    }
    k::QsaYarn whole;  // the integer rule: factor ceil(context / trained), orig 262,144
    whole.factor = 4;
    ok &= k::qsa_rope_table(4096, 64, 1e7, k::qsa_yarn_for(1048576, 262144)) == k::qsa_rope_table(4096, 64, 1e7, whole);
    ok &= k::qsa_rope_table(4096, 64, 1e7, k::qsa_yarn_for(262144, 262144)) == k::qsa_rope_table(4096, 64, 1e7, k::QsaYarn{});
    expect(ok, "YaRN auto factor: 1 to the trained positions, then the smallest 0.01 step reaching the context (333,000 -> 1.28); "
               "whole factors give the integer rule's table, factor 1 the plain table");
  }
  {
    // int8 KV codes: the amax element at +-127, every code the nearest multiple of the scale, an
    // all-zero row = 0 codes / 0 scale.
    std::mt19937 rng(9);
    std::normal_distribution<float> nd(0.f, 3.f);
    bool ok = true;
    double e8 = 0, ss = 0;
    for (int rep = 0; rep < 200 && ok; ++rep) {
      std::vector<float> x(256);
      const float sc = std::ldexp(1.f, rep % 40 - 20);
      for (auto &v : x) v = bfr(nd(rng) * sc);
      std::vector<int8_t> c(256);
      float s;
      k::qsa_ref_i8(x.data(), 256, c.data(), &s);
      int top = 0;
      for (int i = 0; i < 256; ++i) {
        const double q = static_cast<double>(c[i]) * s;
        // nearest up to the rounding of 127 / amax vs amax / 127 (a tie can go either way)
        ok &= c[i] >= -127 && c[i] <= 127 && std::fabs(q - x[i]) <= 0.5 * s * (1 + 1e-4);
        top = std::max(top, std::abs(static_cast<int>(c[i])));
        e8 += (q - x[i]) * (q - x[i]);
        ss += static_cast<double>(x[i]) * x[i];
      }
      ok &= top == 127;
    }
    std::vector<float> z(256, 0.f);
    std::vector<int8_t> cz(256, 1);
    float sz = 1.f;
    k::qsa_ref_i8(z.data(), 256, cz.data(), &sz);
    ok &= sz == 0.f && std::all_of(cz.begin(), cz.end(), [](int8_t v) { return v == 0; });
    char what[200];
    std::snprintf(what, sizeof what, "int8 KV codes: amax at +-127, every code the nearest, zero row = 0 (relative RMS error %.2e)",
                  std::sqrt(e8 / ss));
    expect(ok, what);
  }
  {
    // int8-v4 codes of centred V rows (QsaWeights::v_mean): the codes of x - mean; an all-zero mean changes nothing; on
    // rows that share an offset four times their spread, the centred codes are the closer ones.
    std::mt19937 rng(12);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> mean(256), zero(256, 0.f);
    for (auto &v : mean) v = 4.f * nd(rng);
    bool same = true;
    double err[2] = {0, 0};  // squared error of the restored rows: plain, centred
    for (int rep = 0; rep < 100; ++rep) {
      std::vector<float> x(256), less(256);
      for (int i = 0; i < 256; ++i) x[i] = bfr(mean[i] + nd(rng)), less[i] = x[i] - mean[i];
      std::vector<int8_t> c[4];
      uint16_t sc[4][k::kQsaV4Scales];
      for (auto &v : c) v.resize(256);
      k::qsa_ref_v4(x.data(), c[0].data(), sc[0]);
      k::qsa_ref_v4(x.data(), c[1].data(), sc[1], mean.data());
      k::qsa_ref_v4(less.data(), c[2].data(), sc[2]);
      k::qsa_ref_v4(x.data(), c[3].data(), sc[3], zero.data());
      same &= c[1] == c[2] && std::equal(sc[1], sc[1] + k::kQsaV4Scales, sc[2]);
      same &= c[0] == c[3] && std::equal(sc[0], sc[0] + k::kQsaV4Scales, sc[3]);
      for (int way = 0; way < 2; ++way) {
        std::vector<float> back(256);
        for (int i = 0; i < 256; ++i) back[i] = static_cast<float>(c[way][i]) * k::bf16_value(sc[way][i / k::kQsaV4Group]);
        k::qsa_ref_vrot(back.data(), 256);
        for (int i = 0; i < 256; ++i) {
          const double e = static_cast<double>(back[i]) + (way ? mean[i] : 0.f) - x[i];
          err[way] += e * e;
        }
      }
    }
    char what[240];
    std::snprintf(what, sizeof what, "int8-v4 codes of centred V rows: the codes of x - mean, a zero mean changes nothing; RMS error centred / plain %.2f",
                  std::sqrt(err[1] / err[0]));
    expect(same && err[1] < 0.25 * err[0], what);
  }
}

void test_trained_pages() {
  std::vector<int32_t> ids(k::kTrainedQsaTopBlocks);
  std::iota(ids.begin(), ids.end(), 0);
  int32_t entries[k::kTrainedQsaPages]{};
  expect(k::trained_qsa_pack_row(2047, ids.data(), 512, entries) == 0 &&
         k::trained_qsa_pack_row(2048, ids.data(), 512, entries) == 0,
         "trained page pack: all-visible prefix and first partial block stay dense");

  // 512 selected blocks end on page 31; the current block on page 33 is
  // mandatory even though the intermediate page wasn't selected.
  const int pos = 33 * k::kQsaPage + 4;
  const int n = k::trained_qsa_pack_row(pos, ids.data(), 512, entries);
  const uint32_t last = k::trained_qsa_mask(entries[32]);
  expect(n == 33 && k::trained_qsa_page(entries[31]) == 31 && k::trained_qsa_mask(entries[31]) == 0xffffu &&
         k::trained_qsa_page(entries[32]) == 33 && last == 2 &&
         !k::trained_qsa_keeps(last, 3) && k::trained_qsa_keeps(last, 4) && !k::trained_qsa_keeps(last, 8),
         "trained page pack: ordered logical pages include the current block without adding skipped blocks");

  int32_t physical[34]{};
  physical[33] = 7;
  expect(k::trained_qsa_page_base(physical, k::trained_qsa_page(entries[32]), 3, 1) == (7 * 3 + 1) * k::kQsaPage,
         "trained page walk uses the slot's nonidentity physical page table");
  ids.back() = (pos + 1) / k::kQsaCompress;
  const bool rejects_future = k::trained_qsa_pack_row(pos, ids.data(), 512, entries) == -1;
  ids.back() = ids[510];
  expect(rejects_future && k::trained_qsa_pack_row(pos, ids.data(), 512, entries) == -1,
         "trained page pack rejects future and duplicate blocks");
}

// The packed plan is shared by the decode handoff and the XMX prefill mask
// path. Test mixed dense/sparse rows and per-head fallback without a GPU.
void test_trained_plan_regressions() {
  std::vector<int32_t> first(512); std::iota(first.begin(), first.end(), 0);
  std::vector<int32_t> with_own=first; with_own.back()=528;
  int32_t a[k::kTrainedQsaPages]{}, b[k::kTrainedQsaPages]{};
  const int n0=k::trained_qsa_pack_row(2115,first.data(),512,a);
  const int n1=k::trained_qsa_pack_row(2115,with_own.data(),512,b);
  expect(n0==33 && n1==33 && k::trained_qsa_page(a[32])==33 && k::trained_qsa_mask(a[32])==1 &&
         k::trained_qsa_page(b[32])==33 && k::trained_qsa_mask(b[32])==1,
         "trained plan: current block appears exactly once whether selected or appended");

  auto reversed=first; std::reverse(reversed.begin(),reversed.end());
  const std::vector<k::TrainedQsaRow> mixed={{2047,first},{2115,reversed}};
  const auto plan=k::trained_qsa_plan(mixed,4);
  bool ok=plan.sparse() && plan.counts.size()==8 && plan.entries.size()==2*k::kTrainedQsaPages;
  if(ok) {
    for(int h=0;h<4;++h) ok &= plan.counts[h]==0 && plan.counts[4+h]==n0;
    ok &= std::all_of(plan.entries.begin(),plan.entries.begin()+k::kTrainedQsaPages,[](int x){return x==0;});
    ok &= std::equal(a,a+n0,plan.entries.begin()+k::kTrainedQsaPages);
  }
  expect(ok,"trained plan: mixed dense/sparse rows retain per-head dense fallback and sort unsorted input");
  const std::vector<k::TrainedQsaRow> all_dense={{2047,first}};
  const auto dense=k::trained_qsa_plan(all_dense,1);
  expect(!dense.sparse() && dense.counts.empty(),"trained plan: all-visible rows use stock dense dispatch");

  bool duplicate=false, future=false, missing=false, bad_heads=false;
  auto rejects=[&](const std::vector<int32_t> &v){try { const std::vector<k::TrainedQsaRow> rows={{2115,v}}; (void)k::trained_qsa_plan(rows,1); return false; } catch(const std::invalid_argument&) { return true; }};
  auto bad=first; bad.back()=bad[510]; duplicate=rejects(bad);
  bad=first; bad.back()=529; future=rejects(bad);
  bad=first; bad.pop_back(); missing=rejects(bad);
  try { (void)k::trained_qsa_plan(mixed,0); } catch(const std::invalid_argument&) { bad_heads=true; }
  expect(duplicate && future && missing && bad_heads,"trained plan: duplicate, future, incomplete and invalid head count rejected");

  int32_t pages[34]{}; pages[0]=19; pages[33]=7;
  expect(k::trained_qsa_page_base(pages,0,4,3)==(19*4+3)*k::kQsaPage &&
         k::trained_qsa_page_base(pages,33,4,3)==(7*4+3)*k::kQsaPage,
         "trained plan: separated logical pages use nonidentity slot mapping for every KV head");
}

}  // namespace

// qsa_rows in two calls per card (the prefill's owner selection): every card's select is submitted before any card's
// rest, whose wait for the other cards' rows the caller queues first. One pass (select and rest card by card) made
// cards 0-2 of four time out in that wait.
void test_rows_call_order() {
  for (int cards = 1; cards <= 4; ++cards) {
    k::QsaRowsCall calls[8];
    int n = k::qsa_rows_call_order(cards, true, calls);
    bool ok = n == 2 * cards;
    for (int i = 0; ok && i < n; ++i) ok = calls[i].card == i % cards && calls[i].part == (i < cards ? k::QsaRowsPart::select : k::QsaRowsPart::rest);
    expect(ok, "qsa_rows call order, " + std::to_string(cards) + " card(s), owner selection: select on every card, then rest on every card");
    n = k::qsa_rows_call_order(cards, false, calls);
    ok = n == cards;
    for (int i = 0; ok && i < n; ++i) ok = calls[i].card == i && calls[i].part == k::QsaRowsPart::all;
    expect(ok, "qsa_rows call order, " + std::to_string(cards) + " card(s), no owner selection: one whole call per card");
  }
}

// The shapes the integer-XMX prefill attention serves (qsa_shape.hpp: the server's refusal, qsa_rows' check and the
// kernel's instance ask the same rule) and its q codes' size.
void test_pf_xmx_shapes() {
  auto shape = [](int q_heads, int kv_heads, int cards, k::QsaKv kv, k::QsaKvSplit split = k::QsaKvSplit::heads, int card = 0) {
    k::QsaShape s;
    s.q_heads = q_heads, s.kv_heads = kv_heads, s.cards = cards, s.card = card, s.kv = kv, s.split = split;
    return s;
  };
  const k::QsaKv v4 = k::QsaKv::i8v4;
  const k::QsaShape q4_1 = shape(16, 2, 1, v4), q4_2 = shape(16, 2, 2, v4), fn_4 = shape(24, 2, 4, v4);
  expect(k::qsa_pf_xmx_fits(q4_1) && q4_1.lgrp() == 8 && q4_1.hkv() == 2 && k::qsa_pf_xmx_fits(q4_2) && q4_2.lgrp() == 8 && q4_2.hkv() == 1 &&
             !k::qsa_pf_xmx_fits(shape(16, 2, 4, v4)),
         "xmx prefill shapes, 16 q / 2 kv heads (Qwen4-35B-A3B), int8-v4 KV: one card (2 kv heads x 8) and two cards (1 x 8) fit, four cards (1 x 4) do not");
  {
    bool ok = true;
    for (int card = 0; card < 4; ++card) {
      const k::QsaShape s = shape(24, 2, 4, v4, k::QsaKvSplit::heads, card);
      ok &= k::qsa_pf_xmx_fits(s) && s.lgrp() == 6 && s.hkv() == 1 && s.attn_grp() == 6 && s.attn_hq() == 6;
      const k::QsaShape t = shape(24, 2, 4, v4, k::QsaKvSplit::tokens, card);
      ok &= k::qsa_pf_xmx_fits(t) && t.hkv() == 1 && t.attn_grp() == k::kQsaPfXmxSplitGroup;
    }
    ok &= k::qsa_pf_xmx_fits(shape(24, 2, 1, v4)) && k::qsa_pf_xmx_fits(shape(24, 2, 2, v4));
    ok &= !k::qsa_pf_xmx_fits(shape(16, 2, 4, v4, k::QsaKvSplit::tokens));
    expect(ok, "xmx prefill shapes, 24 q / 2 kv heads (Flash-Next), int8-v4 KV: each of four cards fits at 6 q heads of one kv head, "
               "or at its 12 with the split by tokens; one / two cards fit at 12 per kv head; the split by tokens at 8 does not");
  }
  expect(k::qsa_pf_xmx_fits(shape(12, 2, 1, v4)), "xmx prefill shapes, 12 q / 2 kv heads on one card (2 kv heads x 6: the GPU gate's g6), int8-v4 KV: fits");
  {
    bool ok = true;
    for (const k::QsaKv kv : {k::QsaKv::i8, k::QsaKv::bf16})
      for (const k::QsaShape &s : {shape(16, 2, 1, kv), shape(24, 2, 4, kv)}) ok &= k::qsa_pf_xmx_fits(s) == (kv == k::QsaKv::i8);
    expect(ok, "xmx prefill shapes: int8 KV fits at 8 and at 6 q heads per kv head, bf16 KV does not");
  }
  expect(k::qsa_pf_xmx_qcode_row_bytes(8) == 6208 && k::qsa_pf_xmx_qcode_bytes(fn_4, 192) == 897024u && k::qsa_pf_xmx_qcode_bytes(q4_1, 192) == 2383872u &&
             k::qsa_part_slots(k::kQsaPfTiles) == 5,
         "xmx prefill q codes: 6,208 bytes per (row, kv head) at 8 heads, 4,672 at 6 (192 rows: 897,024 on a four-card Flash-Next card, "
         "2,383,872 on one Qwen4 card); 5 partial slots per (row, kv head)");
}

int main() {
  test_host();
  test_pf_xmx_shapes();
  test_rows_call_order();
  test_trained_pages();
  test_trained_plan_regressions();
  if (g_failures) {
    std::printf("FAILED: %d failure(s)\n", g_failures);
    return 1;
  }
  std::printf("OK: 0 failure(s)\n");
  return 0;
}
