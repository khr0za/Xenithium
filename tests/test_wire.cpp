// The two-card sums' bits on both cards for every row count and slot width.
// The four-card forms (test_quad: the mailbox; test_quad_split: the split sum; test_quad_sum_norm: a pending owner sum
// taken into the HC mixer's combine + norm) when four cards are visible.
// pair_reduce (1-8 rows) and pair_reduce_rows (9-63 rows) on the fp32 and bf16 wires, n 2,560 / 5,120 / 1,152 (the
// widths pair_cols picks, including a halved one), several calls back to back alternating the parity with new data each
// call: out == the host's bf16(p0 + p1) (fp32 wire) or bf16(bf16(p0) + bf16(p1)) (bf16 wire) on both cards, no timeout.
// test_pair_sum_norm (two cards, and four when visible): a decode sum taken into the HC mixer's combine + norm.
#include <algorithm>
#include <barrier>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <future>
#include <memory>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include <sycl/sycl.hpp>

#include "xenithium/kernels/attention/csa_index.hpp"
#include "xenithium/kernels/comm/wire.hpp"
#include "xenithium/kernels/pack.hpp"
#include "xenithium/kernels/residual/hc.hpp"
#include "xenithium/kernels/residual/mhc.hpp"
#include "xenithium/rt/fabric.hpp"
#include "xenithium/util/env.hpp"

namespace k = xenithium::kernels;
using bf16 = sycl::ext::oneapi::bfloat16;

static int g_checks = 0, g_fail = 0;
static void expect(bool ok, const std::string &what) {
  ++g_checks;
  if (!ok) ++g_fail;
  std::printf("[%s] %s\n", ok ? "PASS" : "FAIL", what.c_str());
}
static uint16_t bits(bf16 v) {
  uint16_t b;
  std::memcpy(&b, &v, 2);
  return b;
}

// The four-card wires (WireQuad) on cards 0-3. Every card must write bf16((p0 + p1) + (p2 + p3))
// (fp32 wire) or bf16((bf16 p0 + bf16 p1) + (bf16 p2 + bf16 p3)) (bf16 wire): the host sums in that order through
// volatile temporaries (no reassociation). pair_reduce at 1-16 rows, pair_reduce_rows at 17-63, three calls each with the
// parity alternating; the int8 wire is refused.
static void test_quad(const xenithium::l0::Loader &loader) {
  constexpr int kC = 4, kRowsMax = 64, kNMax = 5120, kCalls = 3;
  xenithium::Fabric f(loader, {0, 1, 2, 3}, false);
  float *part[kC];
  bf16 *out[kC];
  uint32_t *err[kC];
  k::WireQuad dq, rq;  // the decode and the rows inboxes
  for (int c = 0; c < kC; ++c) {
    auto &q = f.compute(c);
    part[c] = static_cast<float *>(f.alloc(c, size_t(kRowsMax) * kNMax * 4));
    out[c] = static_cast<bf16 *>(f.alloc(c, size_t(kRowsMax) * kNMax * 2));
    err[c] = static_cast<uint32_t *>(f.alloc(c, 4096));
    q.memset(err[c], 0, 64).wait();
    dq.inbox[c] = static_cast<uint32_t *>(f.alloc_mailbox(c, k::pair_wire_words(kNMax, kC) * 4));
    k::pair_wire_init(q, kNMax, dq.inbox[c], kC).wait();
    rq.inbox[c] = static_cast<uint32_t *>(f.alloc_mailbox(c, k::pair_rows_wire_words(kRowsMax, kNMax, kC) * 4));
    k::pair_rows_wire_init(q, kRowsMax, kNMax, rq.inbox[c], kC).wait();
  }
  std::mt19937 rng(11);
  std::normal_distribution<float> nd(0.f, 1.f);
  int parity = 0;
  for (const bool b16 : {false, true})
    for (const int n : {2560, 5120, 1152})
      for (const int rows : {1, 2, 3, 4, 5, 8, 9, 12, 16, 17, 24, 32, 40, 48, 63, 64}) {
        size_t bad = 0, differ = 0;
        for (int call = 0; call < kCalls; ++call) {
          std::vector<float> h[kC];
          for (int c = 0; c < kC; ++c) {
            h[c].resize(size_t(rows) * n);
            for (auto &v : h[c]) v = nd(rng) * (call + 1);
            f.compute(c).memcpy(part[c], h[c].data(), h[c].size() * 4).wait();
          }
          for (int c = 0; c < kC; ++c) {
            if (rows <= k::kPairRows) {
              k::PairWire w{nullptr, nullptr, err[c], 2800000000ull, b16};
              w.quad = dq, w.quad.card = c;
              k::pair_reduce(f.compute(c), rows, n, part[c], &w, parity, out[c]);
            } else {
              k::PairRowsWire w;
              w.error = err[c], w.rows_max = kRowsMax, w.n_max = kNMax, w.bf16 = b16;
              w.quad = rq, w.quad.card = c;
              k::pair_reduce_rows(f.compute(c), rows, n, part[c], &w, parity, out[c]);
            }
          }
          parity ^= 1;
          std::vector<uint16_t> got[kC];
          for (int c = 0; c < kC; ++c) {
            got[c].resize(size_t(rows) * n);
            f.compute(c).memcpy(got[c].data(), out[c], got[c].size() * 2).wait();
          }
          for (size_t e = 0; e < got[0].size(); ++e) {
            float v[kC];
            for (int c = 0; c < kC; ++c) v[c] = b16 ? static_cast<float>(bf16(h[c][e])) : h[c][e];
            volatile float lo = v[0] + v[1], hi = v[2] + v[3];
            volatile float sum = lo + hi;
            for (int c = 0; c < kC; ++c) bad += bits(bf16(static_cast<float>(sum))) != got[c][e], differ += got[c][e] != got[0][e];
          }
        }
        uint32_t e = 0;
        for (int c = 0; c < kC; ++c) {
          uint32_t x = 0;
          f.compute(c).memcpy(&x, err[c], 4).wait();
          e |= x;
        }
        expect(bad == 0 && differ == 0 && e == 0, std::string(rows <= k::kPairRows ? "pair_reduce" : "pair_reduce_rows") + " four cards, " + (b16 ? "bf16" : "fp32") +
                                                      " wire, n " + std::to_string(n) + ", " + std::to_string(rows) + " rows, " + std::to_string(kCalls) +
                                                      " calls: every card == host (p0 + p1) + (p2 + p3)" + (bad ? " (" + std::to_string(bad) + " differ)" : "") +
                                                      (differ ? " (cards disagree in " + std::to_string(differ) + ")" : "") + (e ? " TIMEOUT" : ""));
      }
  bool refused = false;
  try {
    k::PairWire w{nullptr, nullptr, err[0], 2800000000ull, true};
    w.i8 = true;
    w.quad = dq, w.quad.card = 0;
    k::pair_reduce(f.compute(0), 1, 2560, part[0], &w, 0, out[0]);
  } catch (const std::invalid_argument &) {
    refused = true;
  }
  expect(refused, "pair_reduce four cards: the int8 wire is refused");
  for (int c = 0; c < kC; ++c) {
    f.release(dq.inbox[c]), f.release(rq.inbox[c]);
    f.release(part[c]), f.release(out[c]), f.release(err[c]);
  }
}

// The split four-card sum (PairSplit:cards 4): card c owns rows [m c / 4, m (c + 1) / 4), the
// others' rows arrive by copies, the owner's rows go back by copies. Every card must hold the four-card mailbox's bits:
// bf16((p0 + p1) + (p2 + p3)) (bf16 wire: bf16 operands), with add bf16(p x scale + that sum) (fused or not: either
// rounding accepted). Two paths: pair_split_rows (copies on the compute queue) and the producers' form (pair_split_send
// on a side queue, pair_split_finish without the rows' wait, then pair_split_wait)., a third path: the
// sum left with its owner (SplitRows:owner: a card's other rows of out stay as they were), then pair_split_share of out
// + pair_split_wait: every card holds every row again.
static void test_quad_split(const xenithium::l0::Loader &loader, bool host_flags = false) {
  constexpr int kC = 4, kNMax = 2560, kCalls = 2;
  constexpr uint32_t kUnread = 0xffffffffu;
  const int rows_max = host_flags ? 24 : 1040;
  xenithium::Fabric f(loader, {0, 1, 2, 3}, false);
  float *part[kC], *addp[kC], *adds[kC];
  bf16 *out[kC];
  k::PairSplit sp[kC];
  std::vector<sycl::queue> side;
  for (int c = 0; c < kC; ++c) side.emplace_back(f.card_context(c), f.device(c), xenithium::Fabric::queue_props(false));
  for (int c = 0; c < kC; ++c) {
    auto &q = f.compute(c);
    part[c] = static_cast<float *>(f.alloc(c, size_t(rows_max) * kNMax * 4));
    addp[c] = static_cast<float *>(f.alloc(c, size_t(rows_max) * kNMax * 4));
    adds[c] = static_cast<float *>(f.alloc(c, size_t(rows_max) * 4));
    out[c] = static_cast<bf16 *>(f.alloc(c, size_t(rows_max) * kNMax * 2));
    k::PairSplit &s = sp[c];
    s.cards = kC, s.card = c, s.rows_max = rows_max, s.n_max = kNMax;
    s.recv = static_cast<float *>(f.alloc(c, k::pair_split_recv_elems(rows_max, kNMax, kC) * 4));
    s.flags = static_cast<uint32_t *>(f.alloc_mailbox(c, k::kPairSplitFlagBytes, host_flags));
    q.memset(s.flags, 0, k::kPairSplitFlagBytes).wait();
    if (host_flags) {
      s.flush_scratch = static_cast<uint32_t *>(f.alloc_host(64));
      *s.flush_scratch = kUnread;
    }
    s.error = static_cast<uint32_t *>(f.alloc(c, 4096));
    q.memset(s.error, 0, 64).wait();
    s.stage = static_cast<bf16 *>(f.alloc(c, k::pair_split_stage_elems(rows_max, kNMax, kC) * 2));
    auto *tab = static_cast<uint32_t *>(f.alloc(c, k::kPairSplitSeqTabBytes));
    k::pair_split_seq_tab_init(q, tab).wait();
    s.seq_tab = tab;
  }
  if (host_flags) f.mail_seal();
  for (int c = 0; c < kC; ++c)
    for (int d = 0; d < kC; ++d) sp[c].recv_of[d] = sp[d].recv, sp[c].flags_of[d] = sp[d].flags;
  std::mt19937 rng(17);
  std::normal_distribution<float> nd(0.f, 1.f);
  uint32_t seq = 0;
  struct Mode {
    bool b16, add;
    const char *name;
  };
  for (const Mode md : {Mode{false, false, "fp32"}, Mode{true, false, "bf16"}, Mode{false, true, "fp32 + add"}})
    for (const int n : {2560, 1152})
      for (const int rows : {24, 61, 256, 1031})
        for (const int path : {0, 1, 2}) {  // pair_split_rows; send + finish + wait; send + finish (owner) + share + wait
          if (host_flags && (n != 2560 || rows != 24)) continue;
          const bool producers = path >= 1, owner = path == 2;
          if (md.b16 && n % 256) continue;  // the bf16 wire takes n % 256 == 0
          constexpr uint16_t kPoison = 0x7fc1;  // what the rows no copy may touch hold before an owner-only sum
          size_t bad = 0, differ = 0, touched = 0;
          for (int call = 0; call < kCalls; ++call) {
            std::vector<float> h[kC], ap[kC], as[kC];
            for (int c = 0; c < kC; ++c) {
              h[c].resize(size_t(rows) * n);
              for (auto &v : h[c]) v = nd(rng) * (call + 1);
              f.compute(c).memcpy(part[c], h[c].data(), h[c].size() * 4).wait();
            }
            // the add term is the same on every card (each card's own copy of the shared expert)
            ap[0].resize(size_t(rows) * n), as[0].resize(size_t(rows));
            for (auto &v : ap[0]) v = nd(rng);
            for (auto &v : as[0]) v = nd(rng);
            for (int c = 0; c < kC; ++c) {
              f.compute(c).memcpy(addp[c], ap[0].data(), ap[0].size() * 4).wait();
              f.compute(c).memcpy(adds[c], as[0].data(), as[0].size() * 4).wait();
            }
            seq = k::pair_split_next_seq(seq);
            sycl::queue *qs[kC], *sd[kC];
            const float *pp[kC];
            bf16 *oo[kC];
            k::PairSplit ss[kC];
            k::PairSplitAdd ad[kC];
            for (int c = 0; c < kC; ++c) {
              qs[c] = &f.compute(c), sd[c] = &side[static_cast<size_t>(c)], pp[c] = part[c], oo[c] = out[c];
              ss[c] = sp[c], ss[c].bf16 = md.b16;
              ad[c] = k::PairSplitAdd{addp[c], adds[c]};
            }
            if (!producers) {
              k::pair_split_rows(qs, rows, n, pp, oo, ss, seq, md.add ? ad : nullptr);
            } else if (!owner) {
              for (int c = 0; c < kC; ++c) k::pair_split_send(*qs[c], sd[c], c, rows, n, pp[c], ss[c], seq);
              k::pair_split_finish(qs, sd, rows, n, pp, oo, ss, seq, md.add ? ad : nullptr, k::SplitRows::deferred);
              for (int c = 0; c < kC; ++c) k::pair_split_wait(*qs[c], ss[c], seq);
            } else {
              const std::vector<uint16_t> poison(size_t(rows) * n, kPoison);
              for (int c = 0; c < kC; ++c) f.compute(c).memcpy(out[c], poison.data(), poison.size() * 2).wait();
              for (int c = 0; c < kC; ++c) k::pair_split_send(*qs[c], sd[c], c, rows, n, pp[c], ss[c], seq);
              k::pair_split_finish(qs, sd, rows, n, pp, oo, ss, seq, md.add ? ad : nullptr, k::SplitRows::owner);
              for (int c = 0; c < kC; ++c) {  // the owner's rows only: every other row is still the poison
                f.compute(c).wait_and_throw();
                side[static_cast<size_t>(c)].wait_and_throw();
                std::vector<uint16_t> now(poison.size());
                f.compute(c).memcpy(now.data(), out[c], now.size() * 2).wait();
                int lo = 0, hi = 0;
                k::pair_split_owner_rows(c, rows, &lo, &hi, kC);
                for (int r = 0; r < rows; ++r) {
                  if (r >= lo && r < hi) continue;
                  for (int e = 0; e < n; ++e) touched += now[size_t(r) * n + e] != kPoison;
                }
              }
              seq = k::pair_split_next_seq(seq);
              void *shared[kC];
              for (int c = 0; c < kC; ++c) shared[c] = out[c];
              const k::SplitShare sets[] = {{shared, size_t(n) * 2}};
              for (int c = 0; c < kC; ++c) k::pair_split_share(*qs[c], sd[c], c, rows, sets, ss[c], seq);
              for (int c = 0; c < kC; ++c) k::pair_split_wait(*qs[c], ss[c], seq);
            }
            std::vector<uint16_t> got[kC];
            for (int c = 0; c < kC; ++c) {
              f.compute(c).wait_and_throw();
              got[c].resize(size_t(rows) * n);
              f.compute(c).memcpy(got[c].data(), out[c], got[c].size() * 2).wait();
            }
            for (size_t e = 0; e < got[0].size(); ++e) {
              float v[kC];
              for (int c = 0; c < kC; ++c) v[c] = md.b16 ? static_cast<float>(bf16(h[c][e])) : h[c][e];
              volatile float lo = v[0] + v[1], hi = v[2] + v[3];
              volatile float sum = lo + hi;
              uint16_t want = bits(bf16(static_cast<float>(sum))), want2 = want;
              if (md.add) {
                const float pv = ap[0][e], sc = as[0][e / static_cast<size_t>(n)];
                volatile float prod = pv * sc;
                volatile float unfused = prod + sum;
                want = bits(bf16(static_cast<float>(unfused)));
                want2 = bits(bf16(std::fma(pv, sc, static_cast<float>(sum))));
              }
              for (int c = 0; c < kC; ++c) bad += got[c][e] != want && got[c][e] != want2, differ += got[c][e] != got[0][e];
            }
          }
          uint32_t e = 0;
          for (int c = 0; c < kC; ++c) {
            uint32_t x = 0;
            f.compute(c).memcpy(&x, sp[c].error, 4).wait();
            e |= x;
          }
          static const char *const kPaths[] = {"pair_split_rows", "send + finish + wait, side queues", "send + finish (owner rows) + share + wait"};
          expect(bad == 0 && differ == 0 && touched == 0 && e == 0, std::string(host_flags ? "host flags: " : "") + "pair_split four cards (" + kPaths[path] +
                                                        "), " + md.name + ", n " + std::to_string(n) + ", " + std::to_string(rows) + " rows, " + std::to_string(kCalls) +
                                                        " calls: every card == host (p0 + p1) + (p2 + p3)" + (bad ? " (" + std::to_string(bad) + " differ)" : "") +
                                                        (differ ? " (cards disagree in " + std::to_string(differ) + ")" : "") +
                                                        (touched ? " (an owner-only sum wrote " + std::to_string(touched) + " words of other owners' rows)" : "") +
                                                        (e ? " TIMEOUT" : ""));
        }
  for (int c = 0; c < kC; ++c) {
    f.compute(c).wait();
    side[static_cast<size_t>(c)].wait();
  }
  if (host_flags) {
    f.mail_restore();
    const bool flush = xenithium::util::env_unless_zero("XEN_SPLIT_FLUSH");
    for (const auto &s : sp) {
      expect((*s.flush_scratch != kUnread) == flush, "host flags: split-copy readback follows XEN_SPLIT_FLUSH");
      expect(std::all_of(s.flags, s.flags + k::kPairSplitFlagBytes / sizeof(*s.flags), [](uint32_t x) { return x == 0; }),
             "host flags: restore the sealed flag lines");
    }
  }
}

// A pending four-card owner sum taken into the HC mixer's first launch (hc_sum_combine_norm) against the two-step form
// it replaces (pair_split_finish with SplitRows::owner, then hc_combine_norm_fast on the card's own rows): on every
// card the sum's own rows, the combined residual and the normalised streams byte-equal, the other rows of the sum
// untouched (a sentinel), no timeout. The fp32, bf16 and fp32 + shared-term sums; owner row counts equal and unequal.
// The last card's partials leave only after the other cards' consumers are queued, so their in-kernel waits spin.
static void test_quad_sum_norm(const xenithium::l0::Loader &loader) {
  constexpr int kC = 4, kRowsMax = 1040, kH = 2560, kS = 4, kW = kS * kH, kLora = 352, kInjCol = 320;
  const k::HcShape hs{kS, kH, kInjCol, 1e-6f};
  xenithium::Fabric f(loader, {0, 1, 2, 3}, false);
  float *part[kC], *addp[kC], *adds[kC], *inj[kC];
  bf16 *out[kC], *res[kC], *xn[kC], *normw[kC];
  k::PairSplit sp[kC];
  std::vector<sycl::queue> side;
  for (int c = 0; c < kC; ++c) side.emplace_back(f.card_context(c), f.device(c), xenithium::Fabric::queue_props(false));
  for (int c = 0; c < kC; ++c) {
    auto &q = f.compute(c);
    part[c] = static_cast<float *>(f.alloc(c, size_t(kRowsMax) * kH * 4));
    addp[c] = static_cast<float *>(f.alloc(c, size_t(kRowsMax) * kH * 4));
    adds[c] = static_cast<float *>(f.alloc(c, size_t(kRowsMax) * 4));
    inj[c] = static_cast<float *>(f.alloc(c, size_t(kRowsMax) * kLora * 4));
    out[c] = static_cast<bf16 *>(f.alloc(c, size_t(kRowsMax) * kH * 2));
    res[c] = static_cast<bf16 *>(f.alloc(c, size_t(kRowsMax) * kW * 2));
    xn[c] = static_cast<bf16 *>(f.alloc(c, size_t(kRowsMax) * kW * 2));
    normw[c] = static_cast<bf16 *>(f.alloc(c, size_t(kW) * 2));
    k::PairSplit &s = sp[c];
    s.cards = kC, s.card = c, s.rows_max = kRowsMax, s.n_max = kH;
    s.recv = static_cast<float *>(f.alloc(c, k::pair_split_recv_elems(kRowsMax, kH, kC) * 4));
    s.flags = static_cast<uint32_t *>(f.alloc_mailbox(c, k::kPairSplitFlagBytes));
    q.memset(s.flags, 0, k::kPairSplitFlagBytes).wait();
    s.error = static_cast<uint32_t *>(f.alloc(c, 4096));
    q.memset(s.error, 0, 64).wait();
    s.stage = static_cast<bf16 *>(f.alloc(c, k::pair_split_stage_elems(kRowsMax, kH, kC) * 2));
    auto *tab = static_cast<uint32_t *>(f.alloc(c, k::kPairSplitSeqTabBytes));
    k::pair_split_seq_tab_init(q, tab).wait();
    s.seq_tab = tab;
  }
  for (int c = 0; c < kC; ++c)
    for (int d = 0; d < kC; ++d) sp[c].recv_of[d] = sp[d].recv, sp[c].flags_of[d] = sp[d].flags;
  std::mt19937 rng(29);
  std::normal_distribution<float> nd(0.f, 1.f);
  auto bf16_bits = [&](size_t n, float scale) {
    std::vector<bf16> v(n);
    for (auto &x : v) x = bf16(nd(rng) * scale);
    return v;
  };
  {
    const std::vector<bf16> w = bf16_bits(kW, 0.3f);
    for (int c = 0; c < kC; ++c) f.compute(c).memcpy(normw[c], w.data(), w.size() * 2).wait();
  }
  uint32_t seq = 0;
  struct Mode {
    bool b16, add;
    const char *name;
  };
  constexpr uint16_t kPoison = 0x7fc1;
  for (const Mode md : {Mode{false, false, "fp32"}, Mode{true, false, "bf16"}, Mode{false, true, "fp32 + add"}})
    for (const int rows : {64, 61, 256, 1031}) {
      size_t differ = 0, touched = 0;
      // the same inputs through both forms; per card: the sum's rows, res and xn of the own rows
      std::vector<uint16_t> got[2][kC][3];
      std::vector<float> h[kC], ap(size_t(rows) * kH), as(static_cast<size_t>(rows)), lg(size_t(rows) * kLora);
      for (int c = 0; c < kC; ++c) {
        h[c].resize(size_t(rows) * kH);
        for (auto &v : h[c]) v = nd(rng);
      }
      for (auto &v : ap) v = nd(rng);
      for (auto &v : as) v = nd(rng);
      for (auto &v : lg) v = nd(rng) * 2.f;
      const std::vector<bf16> r0 = bf16_bits(size_t(rows) * kW, 1.f);
      for (int form = 0; form < 2; ++form) {
        const std::vector<uint16_t> poison(size_t(rows) * kH, kPoison);
        for (int c = 0; c < kC; ++c) {
          auto &q = f.compute(c);
          q.memcpy(part[c], h[c].data(), h[c].size() * 4).wait();
          q.memcpy(addp[c], ap.data(), ap.size() * 4).wait();
          q.memcpy(adds[c], as.data(), as.size() * 4).wait();
          q.memcpy(inj[c], lg.data(), lg.size() * 4).wait();
          q.memcpy(res[c], r0.data(), r0.size() * 2).wait();
          q.memcpy(out[c], poison.data(), poison.size() * 2).wait();
        }
        seq = k::pair_split_next_seq(seq);
        sycl::queue *qs[kC], *sd[kC];
        const float *pp[kC];
        bf16 *oo[kC];
        k::PairSplit ss[kC];
        k::PairSplitAdd ad[kC];
        for (int c = 0; c < kC; ++c) {
          qs[c] = &f.compute(c), sd[c] = &side[static_cast<size_t>(c)], pp[c] = part[c], oo[c] = out[c];
          ss[c] = sp[c], ss[c].bf16 = md.b16;
          ad[c] = k::PairSplitAdd{addp[c], adds[c]};
        }
        // the card's own rows of res / inj / xn, at its first own row
        auto at_own = [&](int c, int *own_rows) {
          int lo = 0, hi = 0;
          k::pair_split_owner_rows(c, rows, &lo, &hi, kC);
          *own_rows = hi - lo;
          return lo;
        };
        if (form == 0) {
          for (int c = 0; c < kC; ++c) k::pair_split_send(*qs[c], sd[c], c, rows, kH, pp[c], ss[c], seq);
          k::pair_split_finish(qs, sd, rows, kH, pp, oo, ss, seq, md.add ? ad : nullptr, k::SplitRows::owner);
          for (int c = 0; c < kC; ++c) {
            int n_own = 0;
            const size_t lo = static_cast<size_t>(at_own(c, &n_own));
            k::hc_combine_norm_fast(*qs[c], hs, n_own, res[c] + lo * kW, out[c] + lo * kH, inj[c] + lo * kLora, kLora, kInjCol, normw[c], xn[c] + lo * kW);
          }
        } else {
          auto consumer = [&](int c) {
            int n_own = 0;
            const size_t lo = static_cast<size_t>(at_own(c, &n_own));
            const k::QuadOwnerSum os = k::pair_split_owner_sum(rows, kH, pp[c], oo[c], ss[c], seq, md.add ? &ad[c] : nullptr);
            k::hc_sum_combine_norm(*qs[c], hs, os, res[c] + lo * kW, inj[c] + lo * kLora, kLora, kInjCol, normw[c], xn[c] + lo * kW);
          };
          // the last card's partials leave after the other cards' consumers are queued: their waits spin in the kernel
          for (int c = 0; c < kC - 1; ++c) k::pair_split_send(*qs[c], sd[c], c, rows, kH, pp[c], ss[c], seq);
          for (int c = 0; c < kC - 1; ++c) consumer(c);
          k::pair_split_send(*qs[kC - 1], sd[kC - 1], kC - 1, rows, kH, pp[kC - 1], ss[kC - 1], seq);
          consumer(kC - 1);
        }
        for (int c = 0; c < kC; ++c) {
          f.compute(c).wait_and_throw();
          side[static_cast<size_t>(c)].wait_and_throw();
          int lo = 0, hi = 0;
          k::pair_split_owner_rows(c, rows, &lo, &hi, kC);
          std::vector<uint16_t> o(size_t(rows) * kH), r(size_t(hi - lo) * kW), x(size_t(hi - lo) * kW);
          f.compute(c).memcpy(o.data(), out[c], o.size() * 2).wait();
          f.compute(c).memcpy(r.data(), res[c] + size_t(lo) * kW, r.size() * 2).wait();
          f.compute(c).memcpy(x.data(), xn[c] + size_t(lo) * kW, x.size() * 2).wait();
          for (int rr = 0; rr < rows; ++rr) {
            if (rr >= lo && rr < hi) continue;
            for (int e = 0; e < kH; ++e) touched += o[size_t(rr) * kH + e] != kPoison;
          }
          got[form][c][0] = std::move(o), got[form][c][1] = std::move(r), got[form][c][2] = std::move(x);
        }
      }
      for (int c = 0; c < kC; ++c)
        for (int t = 0; t < 3; ++t)
          for (size_t e = 0; e < got[0][c][t].size(); ++e) differ += got[0][c][t][e] != got[1][c][t][e];
      uint32_t e = 0;
      for (int c = 0; c < kC; ++c) {
        uint32_t x = 0;
        f.compute(c).memcpy(&x, sp[c].error, 4).wait();
        e |= x;
      }
      expect(differ == 0 && touched == 0 && e == 0, std::string("hc_sum_combine_norm four cards, ") + md.name + ", " + std::to_string(rows) +
                                                        " rows: the sum's rows, res and xn == pair_split_finish (owner) + hc_combine_norm_fast" +
                                                        (differ ? " (" + std::to_string(differ) + " words differ)" : "") +
                                                        (touched ? " (" + std::to_string(touched) + " words of other owners' rows written)" : "") + (e ? " TIMEOUT" : ""));
    }
  for (int c = 0; c < kC; ++c) {
    f.compute(c).wait();
    side[static_cast<size_t>(c)].wait();
  }
}

// A decode mailbox sum taken into the HC mixer's first launch (hc_pair_sum_combine_norm) against the two launches it
// replaces (pair_reduce, then hc_combine_norm_fast) on `nc` cards (2: the pair wire, 4: the quad wire; fp32 words), 4
// streams of 2,048 and of 2,560, every row count of a step (the three message widths pair_cols picks): on every card
// the sum's rows, the combined residual and the normalised streams byte-equal, no timeout. Each row count runs calls
// back to back with new data; a call is three runs on alternating parities: the two launches, the fused launch on every
// card, and one card fused with its peers on pair_reduce (the two forms share the wire).
static void test_pair_sum_norm(const xenithium::l0::Loader &loader, int nc) {
  constexpr int kCMax = 4, kNMax = 2560, kS = 4, kLora = 352, kInjCol = 320, kCalls = 2;
  constexpr uint16_t kPoison = 0x7fc1;
  std::vector<size_t> ranks(static_cast<size_t>(nc));
  std::iota(ranks.begin(), ranks.end(), size_t(0));
  xenithium::Fabric f(loader, ranks, false);
  float *part[kCMax], *inj[kCMax];
  bf16 *out[kCMax], *res[kCMax], *xn[kCMax], *normw[kCMax];
  uint32_t *err[kCMax], *inbox[kCMax];
  for (int c = 0; c < nc; ++c) {
    auto &q = f.compute(c);
    part[c] = static_cast<float *>(f.alloc(c, size_t(k::kPairRows) * kNMax * 4));
    inj[c] = static_cast<float *>(f.alloc(c, size_t(k::kPairRows) * kLora * 4));
    out[c] = static_cast<bf16 *>(f.alloc(c, size_t(k::kPairRows) * kNMax * 2));
    res[c] = static_cast<bf16 *>(f.alloc(c, size_t(k::kPairRows) * kS * kNMax * 2));
    xn[c] = static_cast<bf16 *>(f.alloc(c, size_t(k::kPairRows) * kS * kNMax * 2));
    normw[c] = static_cast<bf16 *>(f.alloc(c, size_t(kS) * kNMax * 2));
    err[c] = static_cast<uint32_t *>(f.alloc(c, 4096));
    q.memset(err[c], 0, 64).wait();
    inbox[c] = static_cast<uint32_t *>(f.alloc_mailbox(c, k::pair_wire_words(kNMax, nc) * 4));
    k::pair_wire_init(q, kNMax, inbox[c], nc).wait();
  }
  auto wire_of = [&](int c) {
    k::PairWire w;
    w.error = err[c];
    if (nc == 2) {
      w.inbox = inbox[c], w.peer_inbox = inbox[1 - c];
    } else {
      for (int d = 0; d < nc; ++d) w.quad.inbox[d] = inbox[d];
      w.quad.card = c;
    }
    return w;
  };
  std::mt19937 rng(31);
  std::normal_distribution<float> nd(0.f, 1.f);
  int parity = 0;
  for (const int H : {2048, 2560}) {
    const k::HcShape hs{kS, H, kInjCol, 1e-6f};
    const size_t W = size_t(kS) * H;
    {
      std::vector<bf16> w(W);
      for (auto &x : w) x = bf16(nd(rng) * 0.3f);
      for (int c = 0; c < nc; ++c) f.compute(c).memcpy(normw[c], w.data(), w.size() * 2).wait();
    }
    size_t differ[2] = {}, runs = 0;  // words that differ from the two launches': all cards fused, one card fused
    int first_bad = 0;
    auto report = [&](int rows_lo, int rows_hi) {
      uint32_t e = 0;
      for (int c = 0; c < nc; ++c) {
        uint32_t x = 0;
        f.compute(c).memcpy(&x, err[c], 4).wait();
        e |= x;
      }
      expect(differ[0] == 0 && differ[1] == 0 && e == 0,
             "hc_pair_sum_combine_norm " + std::to_string(nc) + " cards, hidden " + std::to_string(H) + ", " + std::to_string(rows_lo) + "-" + std::to_string(rows_hi) +
                 " rows (" + std::to_string(k::pair_cols(rows_lo, H, false)) + " columns per message), " + std::to_string(runs) +
                 " runs: the sum, res and xn == pair_reduce + hc_combine_norm_fast" +
                 (differ[0] ? " (every card fused: " + std::to_string(differ[0]) + " words differ, first at " + std::to_string(first_bad) + " rows)" : "") +
                 (differ[1] ? " (one card fused: " + std::to_string(differ[1]) + " words differ, first at " + std::to_string(first_bad) + " rows)" : "") +
                 (e ? " TIMEOUT" : ""));
      differ[0] = differ[1] = runs = 0, first_bad = 0;
    };
    for (int rows = 1; rows <= k::kPairRows; ++rows) {
      for (int call = 0; call < kCalls; ++call) {
        std::vector<float> h[kCMax], lg(size_t(rows) * kLora);
        for (int c = 0; c < nc; ++c) {
          h[c].resize(size_t(rows) * H);
          for (auto &v : h[c]) v = nd(rng) * (call + 1);
        }
        for (auto &v : lg) v = nd(rng) * 2.f;
        std::vector<bf16> r0(size_t(rows) * W);
        for (auto &x : r0) x = bf16(nd(rng));
        const std::vector<uint16_t> poison(size_t(rows) * H, kPoison);
        const int mixed = (rows + call) % nc;  // the third run's fused card
        std::vector<uint16_t> got[3][kCMax][3];  // per run and card: the sum's rows, res, xn
        for (int form = 0; form < 3; ++form) {
          for (int c = 0; c < nc; ++c) {
            auto &q = f.compute(c);
            q.memcpy(part[c], h[c].data(), h[c].size() * 4).wait();
            q.memcpy(inj[c], lg.data(), lg.size() * 4).wait();
            q.memcpy(res[c], r0.data(), r0.size() * 2).wait();
            q.memcpy(out[c], poison.data(), poison.size() * 2).wait();
          }
          for (int c = 0; c < nc; ++c) {
            auto &q = f.compute(c);
            const k::PairWire w = wire_of(c);
            if (form == 0 || (form == 2 && c != mixed)) {
              k::pair_reduce(q, rows, H, part[c], &w, parity, out[c]);
              k::hc_combine_norm_fast(q, hs, rows, res[c], out[c], inj[c], kLora, kInjCol, normw[c], xn[c]);
            } else {
              k::hc_pair_sum_combine_norm(q, hs, k::PairSum{rows, H, part[c], &w, parity, out[c]}, res[c], inj[c], kLora, kInjCol, normw[c], xn[c]);
            }
          }
          parity ^= 1;
          for (int c = 0; c < nc; ++c) {
            auto &q = f.compute(c);
            q.wait_and_throw();
            std::vector<uint16_t> o(size_t(rows) * H), r(size_t(rows) * W), x(size_t(rows) * W);
            q.memcpy(o.data(), out[c], o.size() * 2).wait();
            q.memcpy(r.data(), res[c], r.size() * 2).wait();
            q.memcpy(x.data(), xn[c], x.size() * 2).wait();
            got[form][c][0] = std::move(o), got[form][c][1] = std::move(r), got[form][c][2] = std::move(x);
          }
        }
        for (int form = 1; form < 3; ++form) {
          size_t d = 0;
          for (int c = 0; c < nc; ++c)
            for (int t = 0; t < 3; ++t)
              for (size_t e = 0; e < got[0][c][t].size(); ++e) d += got[0][c][t][e] != got[form][c][t][e];
          if (d && !first_bad) first_bad = rows;
          differ[form - 1] += d;
        }
        runs += 3;
      }
      if (rows == k::kPairRows || k::pair_cols(rows + 1, H, false) != k::pair_cols(rows, H, false)) {
        int lo = rows;
        while (lo > 1 && k::pair_cols(lo - 1, H, false) == k::pair_cols(rows, H, false)) --lo;
        report(lo, rows);
      }
    }
  }
  bool refused = false;
  try {  // the bf16 wire keeps pair_reduce
    k::PairWire w = wire_of(0);
    w.bf16 = true;
    const k::HcShape hs{kS, 2560, kInjCol, 1e-6f};
    k::hc_pair_sum_combine_norm(f.compute(0), hs, k::PairSum{1, 2560, part[0], &w, 0, out[0]}, res[0], inj[0], kLora, kInjCol, normw[0], xn[0]);
  } catch (const std::invalid_argument &) {
    refused = true;
  }
  expect(refused, "hc_pair_sum_combine_norm " + std::to_string(nc) + " cards: the bf16 wire is refused");
  for (int c = 0; c < nc; ++c) f.compute(c).wait();
}

// A decode step's rows by owner. pair_reduce on an owner wire: card c's own rows (owner_rows) of out ==
// the four-card mailbox's bits, bf16((p0 + p1) + (p2 + p3)); its other rows stay as they were (a sentinel). owner_share
// of out: every card then holds every owner's rows. Calls back to back with new data, the parity alternating, then all
// on one parity (as the model's once-a-step mailboxes use it); row counts with unequal owners (5, 9, 30); n 2,560 and
// 10,240 (the widest items), 1,152 (the share's narrowest) and 1,088 (the sum's narrowest; no share: n % 128). Row
// counts under kOwnerMinRows, the bf16 / int8 wires and an incomplete mailbox are refused.
// The copy path (OwnerSumCopy / OwnerCopy on the same wires): the same checks from kOwnerShareCopyMinRows rows (12;
// the sums from kOwnerCopyMinRows, 24) up to kPairRows, where the shares and sums go by peer copies (the widths it does
// not take fall back to the mailbox) and the reading launch waits for the flags itself, and below them (11 rows; the
// sums at 12-23), where the mailbox still runs with the copy path armed.
static void test_owner(const xenithium::l0::Loader &loader) {
  constexpr int kC = 4, kNMax = 10240, kCalls = 3;
  constexpr uint16_t kSentinel = 0x1234;
  xenithium::Fabric f(loader, {0, 1, 2, 3}, false);
  float *part[kC];
  bf16 *out[kC];
  uint32_t *err[kC];
  k::OwnerMail sum_mail, share_mail;
  // the copy path's memory: per use every card's flag lines (mailbox memory) and count line, the sum's receive buffers
  k::OwnerFlags sum_flags[kC], share_flags[kC];
  float *recv[kC];
  std::vector<void *> copy_mem;
  auto zeroed = [&](int c, size_t bytes, bool mailbox) {
    bytes = std::max<size_t>(bytes, 4096);
    void *p = mailbox ? f.alloc_mailbox(c, bytes) : f.alloc(c, bytes);
    f.compute(c).memset(p, 0, bytes).wait();
    copy_mem.push_back(p);
    return p;
  };
  for (k::OwnerFlags *use : {sum_flags, share_flags}) {
    std::array<uint32_t *, kC> lines{};
    for (int c = 0; c < kC; ++c) lines[static_cast<size_t>(c)] = static_cast<uint32_t *>(zeroed(c, k::kOwnerCopyLineBytes, true));
    for (int c = 0; c < kC; ++c) use[c].lines = lines, use[c].count = static_cast<uint32_t *>(zeroed(c, k::kOwnerCopyCountBytes, false));
  }
  for (int c = 0; c < kC; ++c) recv[c] = static_cast<float *>(zeroed(c, k::owner_sum_copy_elems(kNMax) * 4, false));
  bool copy = false;  // the wires below carry the copy path
  for (int c = 0; c < kC; ++c) {
    auto &q = f.compute(c);
    part[c] = static_cast<float *>(f.alloc(c, size_t(k::kPairRows) * kNMax * 4));
    out[c] = static_cast<bf16 *>(f.alloc(c, size_t(k::kPairRows) * kNMax * 2));
    err[c] = static_cast<uint32_t *>(f.alloc(c, 4096));
    q.memset(err[c], 0, 64).wait();
    sum_mail.inbox[c] = static_cast<uint32_t *>(f.alloc_mailbox(c, k::owner_sum_words(kNMax) * 4));
    k::owner_mail_init(q, sum_mail.inbox[c], k::owner_sum_words(kNMax)).wait();
    share_mail.inbox[c] = static_cast<uint32_t *>(f.alloc_mailbox(c, k::owner_share_words(kNMax) * 4));
    k::owner_mail_init(q, share_mail.inbox[c], k::owner_share_words(kNMax)).wait();
  }
  // The copy path's targets readied on every peer, as the model readies them (Fabric::ready_for_peer_copies; without it
  // the first copy into each waits out the owner's spin limit). Readying keeps a buffer's contents.
  bool kept = true;
  for (int c = 0; c < kC; ++c) {
    constexpr size_t kPatternWords = 256;
    std::vector<uint16_t> pattern(kPatternWords), back(kPatternWords);
    for (size_t i = 0; i < kPatternWords; ++i) pattern[i] = static_cast<uint16_t>(0x3c00 + 97 * c + i);
    f.compute(c).memcpy(out[c], pattern.data(), kPatternWords * 2).wait();
    f.ready_for_peer_copies(c, out[c]);
    f.ready_for_peer_copies(c, recv[c]);
    f.compute(c).memcpy(back.data(), out[c], kPatternWords * 2).wait();
    kept = kept && back == pattern;
  }
  expect(kept, "ready_for_peer_copies: every card's buffer keeps its contents");
  auto sum_wire = [&](int c) {
    k::PairWire w;
    w.error = err[c];
    w.owner = sum_mail, w.owner.card = c;
    if (copy) {
      w.copy.flags = sum_flags[c];
      for (int d = 0; d < kC; ++d) w.copy.recv[static_cast<size_t>(d)] = recv[d];
    }
    return w;
  };
  auto share_of = [&](int c) {
    k::OwnerShare s;
    s.mail = share_mail, s.mail.card = c;
    s.error = err[c];
    if (copy) {
      s.copy.flags = share_flags[c];
      for (int d = 0; d < kC; ++d) s.copy.buf[static_cast<size_t>(d)] = out[d];
    }
    return s;
  };
  bool inverse = true;  // owner_rows and row_owner agree for every row count
  for (int rows = k::kOwnerMinRows; rows <= k::kPairRows; ++rows)
    for (int c = 0; c < kC; ++c) {
      const k::RowRange own = k::owner_rows(c, rows);
      inverse = inverse && own.rows() >= 1 && own.rows() <= k::kOwnerRowsMax;
      for (int r = own.lo; r < own.hi; ++r) inverse = inverse && k::row_owner(r, rows) == c;
    }
  expect(inverse, "owner_rows / row_owner: every card owns 1.." + std::to_string(k::kOwnerRowsMax) + " rows of 4.." + std::to_string(k::kPairRows) +
                      ", and each row's owner is the card whose range holds it");
  std::mt19937 rng(23);
  std::normal_distribution<float> nd(0.f, 1.f);
  int parity = 0;
  for (const bool with_copy : {false, true})
  for (const bool same_parity : {false, true})
    for (const int n : {2560, 10240, 1152, 1088})
      for (const int rows : {4, 5, 8, 9, 11, 12, 16, 17, 23, 24, 30, 32, 33, 47, 48, 63, 64}) {
        // armed: the mailbox still runs below the copy thresholds (11; the sums at 12 .. 23), the copies from them
        if (with_copy ? rows < 11 : rows > 32 || rows == 11 || rows == 12 || rows == 23 || rows == 24) continue;
        copy = with_copy;
        size_t bad_sum = 0, touched = 0, bad_share = 0;
        for (int call = 0; call < kCalls; ++call) {
          std::vector<float> h[kC];
          const std::vector<uint16_t> sentinel(size_t(rows) * n, kSentinel);
          for (int c = 0; c < kC; ++c) {
            h[c].resize(size_t(rows) * n);
            for (auto &v : h[c]) v = nd(rng) * (call + 1);
            f.compute(c).memcpy(part[c], h[c].data(), h[c].size() * 4).wait();
            f.compute(c).memcpy(out[c], sentinel.data(), sentinel.size() * 2).wait();
          }
          const int p = same_parity ? 0 : parity;
          for (int c = 0; c < kC; ++c) {
            const k::PairWire w = sum_wire(c);
            k::pair_reduce(f.compute(c), rows, n, part[c], &w, p, out[c]);
          }
          std::vector<uint16_t> summed[kC], shared[kC];
          for (int c = 0; c < kC; ++c) {
            summed[c].resize(size_t(rows) * n);
            f.compute(c).memcpy(summed[c].data(), out[c], summed[c].size() * 2).wait();
          }
          if (n % 128 == 0) {
            for (int c = 0; c < kC; ++c) k::owner_share(f.compute(c), rows, n, out[c], share_of(c), p);
            for (int c = 0; c < kC; ++c) {
              shared[c].resize(size_t(rows) * n);
              f.compute(c).memcpy(shared[c].data(), out[c], shared[c].size() * 2).wait();
            }
          }
          parity ^= 1;
          for (int r = 0; r < rows; ++r)
            for (int x = 0; x < n; ++x) {
              const size_t e = size_t(r) * n + x;
              volatile float lo = h[0][e] + h[1][e], hi = h[2][e] + h[3][e];
              volatile float sum = lo + hi;
              const uint16_t want = bits(bf16(static_cast<float>(sum)));
              for (int c = 0; c < kC; ++c) {
                if (k::row_owner(r, rows) == c) bad_sum += summed[c][e] != want;
                else touched += summed[c][e] != kSentinel;
                if (!shared[c].empty()) bad_share += shared[c][e] != want;
              }
            }
        }
        uint32_t e = 0;
        for (int c = 0; c < kC; ++c) {
          uint32_t x = 0;
          f.compute(c).memcpy(&x, err[c], 4).wait();
          f.compute(c).memset(err[c], 0, 4).wait();  // per check: one timed-out wait must not fail every check after it
          e |= x;
        }
        expect(bad_sum == 0 && touched == 0 && bad_share == 0 && e == 0,
               std::string(with_copy ? "copy path armed: " : "") + "owner sum" + (n % 128 == 0 ? " + owner_share" : "") + ", n " + std::to_string(n) + ", " + std::to_string(rows) + " rows, " +
                   std::to_string(kCalls) + " calls" + (same_parity ? " on one parity" : "") +
                   ": own rows == host (p0 + p1) + (p2 + p3), other rows untouched" + (n % 128 == 0 ? ", every row on every card after the share" : "") +
                   (bad_sum ? " (" + std::to_string(bad_sum) + " sum elements differ)" : "") + (touched ? " (" + std::to_string(touched) + " foreign elements written)" : "") +
                   (bad_share ? " (" + std::to_string(bad_share) + " shared elements differ)" : "") + (e ? " TIMEOUT" : ""));
      }
  auto refuses = [&](auto &&call) {
    try {
      call();
    } catch (const std::invalid_argument &) {
      return true;
    }
    return false;
  };
  expect(refuses([&] {
           const k::PairWire w = sum_wire(0);
           k::pair_reduce(f.compute(0), k::kOwnerMinRows - 1, 2560, part[0], &w, 0, out[0]);
         }) && refuses([&] { k::owner_share(f.compute(0), k::kOwnerMinRows - 1, 2560, out[0], share_of(0), 0); }),
         "owner sum / owner_share: fewer rows than cards are refused");
  expect(refuses([&] {
           k::PairWire w = sum_wire(0);
           w.bf16 = true;
           k::pair_reduce(f.compute(0), 8, 2560, part[0], &w, 0, out[0]);
         }) && refuses([&] {
           k::PairWire w = sum_wire(0);
           w.i8 = true;
           k::pair_reduce(f.compute(0), 8, 2560, part[0], &w, 0, out[0]);
         }),
         "owner sum: the bf16 and the int8 wire are refused");
  expect(refuses([&] {
           k::PairWire w = sum_wire(0);
           w.owner.inbox[2] = nullptr;
           k::pair_reduce(f.compute(0), 8, 2560, part[0], &w, 0, out[0]);
         }) && refuses([&] {
           k::OwnerShare s = share_of(0);
           s.mail.inbox[3] = nullptr;
           k::owner_share(f.compute(0), 8, 2560, out[0], s, 0);
         }),
         "owner sum / owner_share: a mailbox without every card's inbox is refused");
  copy = true;
  expect(refuses([&] {
           k::PairWire w = sum_wire(0);
           w.copy.recv[1] = nullptr;
           k::pair_reduce(f.compute(0), 64, 2560, part[0], &w, 0, out[0]);
         }) && refuses([&] {
           k::OwnerShare s = share_of(0);
           s.copy.buf[0] = out[1];
           k::owner_share(f.compute(0), 64, 2560, out[0], s, 0);
         }) && refuses([&] {
           k::OwnerShare s = share_of(0);
           s.copy.flags.lines[2] = nullptr;
           k::owner_share(f.compute(0), 64, 2560, out[0], s, 0);
         }),
         "copy path: a missing receive buffer or flag line, or another buffer named for this card, is refused");
  for (int c = 0; c < kC; ++c) f.compute(c).wait();
  for (void *p : copy_mem) f.release(p);
  for (int c = 0; c < kC; ++c) {
    f.compute(c).wait();
    f.release(sum_mail.inbox[c]), f.release(share_mail.inbox[c]);
    f.release(part[c]), f.release(out[c]), f.release(err[c]);
  }
}

// Fused multi-card pair_reduce_mhc_post_pre hardware gate (4 cards TP4 and 8 cards TP8, XEN_MHC_CACHE=1 VNNI weights):
// covers R=1, 4, 8, 9, 12, 16, 24, 32, 48, 64 at H=5120 (KC=40) and R=8, 12, 16, 32 at H=4096 (KC=32), exercising
// OctDmaRsAgMhcPostPreMpkK (SMALL and WIDE), OctCeAgMhcPostPreMpkK (CE decode), and QuadReduceMhcPostPreMpkK, with
// both prev=null and prev=mix aliasing, against unfused pair_reduce and fp64 host mhc_post_ref + mhc_pre_ref.
static void test_mhc_mpk(const xenithium::l0::Loader &loader, int nc) {
  constexpr int kCMax = 8, kNMax = 5120, kRowsCap = 64, kCalls = 2;
  std::printf("[RUN] test_mhc_mpk %d cards: setup\n", nc);
  std::vector<size_t> ranks(static_cast<size_t>(nc));
  std::iota(ranks.begin(), ranks.end(), size_t(0));
  xenithium::Fabric f(loader, ranks, false);
  k::mhc_cache_set(true);

  struct BoundCmp {
    double scaled = 0, lim = 1.0 / 256.0;
    size_t off = 0, n = 0;
    void add_row(const uint16_t *dev, const float *ref, int len) {
      double ss = 0;
      for (int i = 0; i < len; ++i) ss += static_cast<double>(ref[i]) * ref[i];
      const double rms = std::sqrt(ss / len);
      for (int i = 0; i < len; ++i) {
        const float d = k::bf16_value(dev[i]);
        ++n;
        off += dev[i] != k::bf16_bits(ref[i]);
        scaled = std::max(scaled, std::fabs(d - ref[i]) / std::max({std::fabs(static_cast<double>(ref[i])), rms, 1e-30}));
      }
    }
    bool ok() const { return scaled <= lim && off * 100 <= n; }
    std::string text() const {
      char b[128];
      std::snprintf(b, sizeof b, "worst %.2e, %zu/%zu off", scaled, off, n);
      return b;
    }
  };

  std::vector<void *> mem;
  std::vector<ze_ipc_mem_handle_t> intra_ipc;
  float *part[kCMax]{}, *base_d[kCMax]{}, *scale_d[kCMax]{}, *norm_d[kCMax]{};
  bf16 *out[kCMax]{}, *out_ref[kCMax]{}, *res_d[kCMax]{}, *x_d[kCMax]{};
  bf16 *fn_d[2][kCMax]{};
  k::MhcMix *mix_d[kCMax]{};
  k::MhcScratch sc[kCMax]{};
  uint32_t *err[kCMax]{};
  k::WireQuad wq{};
  wq.cards = nc;
  std::array<float *, k::kWireOctMax> dma_hold{};
  std::array<uint32_t *, k::kWireOctMax> dma_sent{};

  k::MhcShape s_max;
  s_max.hidden = kNMax;
  s_max.rows_cap = kRowsCap;
  const size_t inbox_bytes = k::pair_wire_words(kNMax, nc) * sizeof(uint32_t);
  const size_t dma_buf_bytes = k::oct_dma_buf_elems(kNMax) * sizeof(float);
  const size_t dma_hold_bytes = 2ull * static_cast<size_t>(k::kPairRows) * static_cast<size_t>(kNMax) * sizeof(float);

  for (int c = 0; c < nc; ++c) {
    auto &q = f.compute(static_cast<size_t>(c));
    auto dalloc = [&](size_t bytes, bool zero = false) {
      void *p = f.alloc(static_cast<size_t>(c), std::max<size_t>(64, bytes));
      mem.push_back(p);
      if (zero) q.memset(p, 0, std::max<size_t>(64, bytes));
      return p;
    };
    part[c] = static_cast<float *>(dalloc(static_cast<size_t>(kRowsCap) * kNMax * sizeof(float)));
    out[c] = static_cast<bf16 *>(dalloc(static_cast<size_t>(kRowsCap) * kNMax * sizeof(bf16)));
    out_ref[c] = static_cast<bf16 *>(dalloc(static_cast<size_t>(kRowsCap) * kNMax * sizeof(bf16)));
    res_d[c] = static_cast<bf16 *>(dalloc(static_cast<size_t>(kRowsCap) * 4u * kNMax * sizeof(bf16)));
    x_d[c] = static_cast<bf16 *>(dalloc(static_cast<size_t>(kRowsCap) * kNMax * sizeof(bf16)));
    mix_d[c] = static_cast<k::MhcMix *>(dalloc(static_cast<size_t>(kRowsCap) * sizeof(k::MhcMix)));
    fn_d[0][c] = static_cast<bf16 *>(dalloc(static_cast<size_t>(k::kMhcMixes) * 4u * 5120u * sizeof(bf16)));
    fn_d[1][c] = static_cast<bf16 *>(dalloc(static_cast<size_t>(k::kMhcMixes) * 4u * 4096u * sizeof(bf16)));
    base_d[c] = static_cast<float *>(dalloc(static_cast<size_t>(k::kMhcMixes) * sizeof(float)));
    scale_d[c] = static_cast<float *>(dalloc(4u * sizeof(float)));
    norm_d[c] = static_cast<float *>(dalloc(static_cast<size_t>(kNMax) * sizeof(float)));
    sc[c].part = static_cast<float *>(dalloc(k::mhc_part_floats(s_max) * sizeof(float)));
    sc[c].count = static_cast<uint32_t *>(dalloc(k::mhc_count_words(s_max) * sizeof(uint32_t), true));
    err[c] = static_cast<uint32_t *>(dalloc(4096, true));
    if (nc == 4) {
      wq.inbox[static_cast<size_t>(c)] = static_cast<uint32_t *>(f.alloc_mailbox(static_cast<size_t>(c), inbox_bytes, false));
      mem.push_back(wq.inbox[static_cast<size_t>(c)]);
    } else {
      void *ib = f.alloc(static_cast<size_t>(c), inbox_bytes);
      mem.push_back(ib);
      const int sock = (c / 4) * 4;
      for (int o = sock; o < sock + 4; ++o) {
        if (o == c) continue;
        if (zeContextMakeMemoryResident(f.ze_context(), f.ze_device(static_cast<size_t>(o)), ib, inbox_bytes) !=
            ZE_RESULT_SUCCESS)
          throw std::runtime_error("test_mhc_mpk: zeContextMakeMemoryResident failed");
      }
      ze_ipc_mem_handle_t h{};
      if (zeMemGetIpcHandle(f.ze_context(), ib, &h) != ZE_RESULT_SUCCESS)
        throw std::runtime_error("test_mhc_mpk: zeMemGetIpcHandle failed");
      intra_ipc.push_back(h);
      wq.inbox[static_cast<size_t>(c)] = static_cast<uint32_t *>(ib);
      wq.dma.buf[static_cast<size_t>(c)] = static_cast<float *>(dalloc(dma_buf_bytes, true));
      void *fl = f.alloc_host(static_cast<size_t>(c), k::kOctDmaFlagBytes);
      mem.push_back(fl);
      std::memset(fl, 0, k::kOctDmaFlagBytes);
      wq.dma.flags[static_cast<size_t>(c)] = static_cast<uint32_t *>(fl);
      dma_hold[static_cast<size_t>(c)] = static_cast<float *>(dalloc(dma_hold_bytes, true));
      dma_sent[static_cast<size_t>(c)] = static_cast<uint32_t *>(dalloc(k::kOctDmaFlagBytes, true));
    }
    q.wait();
  }
  if (nc == 8) {
    for (int c = 0; c < nc; ++c) {
      const int p = c ^ 4;
      void *tmp = f.alloc(static_cast<size_t>(c), 64);
      auto &q = f.compute(static_cast<size_t>(c));
      q.memcpy(tmp, wq.dma.buf[static_cast<size_t>(p)], 64).wait();
      q.memcpy(wq.dma.buf[static_cast<size_t>(p)], tmp, 64).wait();
      f.release(tmp);
    }
  }

  std::mt19937 rng(nc == 8 ? 818u : 418u);
  std::normal_distribution<float> n01(0.f, 1.f);
  std::uniform_real_distribution<float> u(0.2f, 2.5f);
  int parity = 0;

  const int h_list[2] = {5120, 4096};
  for (int hi = 0; hi < 2; ++hi) {
    const int H = h_list[hi];
    const int K = 4 * H;
    for (int c = 0; c < nc; ++c)
      k::pair_wire_init(f.compute(static_cast<size_t>(c)), kNMax, wq.inbox[static_cast<size_t>(c)], nc).wait();

    std::vector<uint16_t> fn_h(static_cast<size_t>(k::kMhcMixes) * K);
    std::vector<float> fn_f(fn_h.size());
    for (size_t i = 0; i < fn_h.size(); ++i) fn_f[i] = k::bf16_value(fn_h[i] = k::bf16_bits(n01(rng) * 0.03f));
    std::vector<float> base_h(k::kMhcMixes), scale_h = {0.06f, 0.045f, 0.09f}, nw_h(static_cast<size_t>(H));
    for (auto &b : base_h) b = n01(rng);
    for (auto &w : nw_h) w = 1.f + 0.2f * n01(rng);
    for (int c = 0; c < nc; ++c) {
      auto &q = f.compute(static_cast<size_t>(c));
      q.memcpy(fn_d[hi][c], fn_h.data(), fn_h.size() * sizeof(uint16_t));
      q.memcpy(base_d[c], base_h.data(), base_h.size() * sizeof(float));
      q.memcpy(scale_d[c], scale_h.data(), scale_h.size() * sizeof(float));
      q.memcpy(norm_d[c], nw_h.data(), nw_h.size() * sizeof(float));
      q.wait();
    }

    k::MhcShape s;
    s.hidden = H;
    s.rows_cap = kRowsCap;
    s.eps = 1e-6f;
    s.norm_eps = 1e-20f;
    s.lag_pre = true;

    const std::vector<int> row_cases =
        (H == 5120) ? std::vector<int>{1, 4, 8, 9, 12, 16, 24, 32, 48, 64} : std::vector<int>{8, 12, 16, 32};
    for (const int rows : row_cases) {
      auto wire_of = [&](int c) {
        k::PairWire w;
        w.error = err[c];
        w.wait_cycles = 2800000000ull;
        w.quad = wq;
        w.quad.card = c;
        if (nc == 8) {
          w.quad.dma.n_max = H;
          w.quad.dma.hold = dma_hold[static_cast<size_t>(c)];
          w.quad.dma.sent = dma_sent[static_cast<size_t>(c)];
        }
        return w;
      };
      const k::PairWire w0 = wire_of(0);
      const bool supported = k::oct_dma_mhc_post_pre_supported(&w0, s, rows, norm_d[0]);

      size_t blk_diff = 0, card_diff = 0, count_nz = 0;
      double dp = 0, dc = 0;
      BoundCmp cres, cx;
      for (int call = 0; call < kCalls; ++call) {
        std::vector<float> h_part[kCMax];
        for (int c = 0; c < nc; ++c) {
          h_part[c].resize(static_cast<size_t>(rows) * H);
          for (auto &v : h_part[c]) v = n01(rng) * (0.5f * (call + 1));
          f.compute(static_cast<size_t>(c)).memcpy(part[c], h_part[c].data(), h_part[c].size() * sizeof(float)).wait();
        }
        std::vector<uint16_t> h_res(static_cast<size_t>(rows) * K);
        std::vector<float> h_resf(h_res.size());
        for (int r = 0; r < rows; ++r)
          for (int st = 0; st < 4; ++st) {
            const float a = u(rng);
            for (int col = 0; col < H; ++col) {
              const size_t idx = (static_cast<size_t>(r) * 4u + static_cast<size_t>(st)) * H + col;
              h_resf[idx] = k::bf16_value(h_res[idx] = k::bf16_bits(n01(rng) * a));
            }
          }
        std::vector<float> dummy_x(static_cast<size_t>(rows) * H);
        std::vector<k::MhcMix> h_mix0(static_cast<size_t>(rows));
        k::mhc_pre_ref(s, rows, h_resf.data(), fn_f.data(), base_h.data(), scale_h.data(), nw_h.data(), dummy_x.data(),
                       h_mix0.data());

        // Reference unfused pair_reduce for bit-exact block_out check. Four cards: XEN_WIRE_HOP1_BF16=1 rounds the fused
        // call's operands only, so the reference asks for the bf16 wire.
        std::printf("[RUN] pair_reduce %d cards, H=%d, rows=%d, call %d\n", nc, H, rows, call);
        for (int c = 0; c < nc; ++c) {
          k::PairWire w = wire_of(c);
          w.bf16 = nc == 4 && xenithium::util::env_is_one("XEN_WIRE_HOP1_BF16");
          k::pair_reduce(f.compute(static_cast<size_t>(c)), rows, H, part[c], &w, parity, out_ref[c]);
        }
        parity ^= 1;
        std::vector<uint16_t> ref_blk(static_cast<size_t>(rows) * H);
        for (int c = 0; c < nc; ++c) f.compute(static_cast<size_t>(c)).wait_and_throw();
        f.compute(0).memcpy(ref_blk.data(), out_ref[0], ref_blk.size() * sizeof(uint16_t)).wait();

        for (int c = 0; c < nc; ++c) {
          auto &q = f.compute(static_cast<size_t>(c));
          q.memcpy(res_d[c], h_res.data(), h_res.size() * sizeof(uint16_t));
          q.memcpy(mix_d[c], h_mix0.data(), h_mix0.size() * sizeof(k::MhcMix));
          q.wait();
        }
        std::printf("[RUN] pair_reduce_mhc_post_pre %d cards, H=%d, rows=%d, call %d\n", nc, H, rows, call);
        for (int c = 0; c < nc; ++c) {
          const k::PairWire w = wire_of(c);
          const k::MhcWeights mw{fn_d[hi][c], base_d[c], scale_d[c]};
          const k::MhcMix *prev_ptr = (call == 0) ? nullptr : mix_d[c];
          k::pair_reduce_mhc_post_pre(f.compute(static_cast<size_t>(c)), rows, H, part[c], w, parity, out[c], s,
                                      res_d[c], mw, sc[c], norm_d[c], x_d[c], mix_d[c], prev_ptr);
        }
        parity ^= 1;

        std::vector<uint16_t> got_blk[kCMax], got_res[kCMax], got_x[kCMax];
        std::vector<k::MhcMix> got_mix[kCMax];
        for (int c = 0; c < nc; ++c) {
          auto &q = f.compute(static_cast<size_t>(c));
          q.wait_and_throw();
          got_blk[c].resize(static_cast<size_t>(rows) * H);
          got_res[c].resize(static_cast<size_t>(rows) * K);
          got_x[c].resize(static_cast<size_t>(rows) * H);
          got_mix[c].resize(static_cast<size_t>(rows));
          q.memcpy(got_blk[c].data(), out[c], got_blk[c].size() * sizeof(uint16_t));
          q.memcpy(got_res[c].data(), res_d[c], got_res[c].size() * sizeof(uint16_t));
          q.memcpy(got_x[c].data(), x_d[c], got_x[c].size() * sizeof(uint16_t));
          q.memcpy(got_mix[c].data(), mix_d[c], got_mix[c].size() * sizeof(k::MhcMix));
          q.wait();
        }
        std::vector<uint32_t> cnt(static_cast<size_t>(kRowsCap), 0u);
        f.compute(0).memcpy(cnt.data(), sc[0].count, cnt.size() * sizeof(uint32_t)).wait();
        for (uint32_t v : cnt) count_nz += (v != 0u);

        for (size_t i = 0; i < ref_blk.size(); ++i) blk_diff += (got_blk[0][i] != ref_blk[i]);
        for (int c = 1; c < nc; ++c) {
          if (got_blk[c] != got_blk[0]) ++card_diff;
          if (got_res[c] != got_res[0]) ++card_diff;
          if (got_x[c] != got_x[0]) ++card_diff;
          if (std::memcmp(got_mix[c].data(), got_mix[0].data(), got_mix[0].size() * sizeof(k::MhcMix)) != 0)
            ++card_diff;
        }

        std::vector<float> blkf(ref_blk.size());
        for (size_t i = 0; i < ref_blk.size(); ++i) blkf[i] = k::bf16_value(got_blk[0][i]);
        std::vector<float> after = h_resf;
        k::mhc_post_ref(s, rows, after.data(), blkf.data(), h_mix0.data());
        for (int r = 0; r < rows * 4; ++r)
          cres.add_row(got_res[0].data() + static_cast<size_t>(r) * H, after.data() + static_cast<size_t>(r) * H, H);
        // Teacher-force mhc_pre_ref with the verified device bf16 post output (matching test_mhc.cpp).
        std::vector<float> post_dev(got_res[0].size());
        for (size_t i = 0; i < got_res[0].size(); ++i) post_dev[i] = k::bf16_value(got_res[0][i]);
        std::vector<float> ref_x(static_cast<size_t>(rows) * H);
        std::vector<k::MhcMix> ref_mix(static_cast<size_t>(rows));
        k::mhc_pre_ref(s, rows, post_dev.data(), fn_f.data(), base_h.data(), scale_h.data(), nw_h.data(),
                       ref_x.data(), ref_mix.data(), nullptr, call == 0 ? nullptr : h_mix0.data());
        for (int r = 0; r < rows; ++r) {
          cx.add_row(got_x[0].data() + static_cast<size_t>(r) * H, ref_x.data() + static_cast<size_t>(r) * H, H);
          for (int i = 0; i < 4; ++i) {
            dp = std::max(dp, static_cast<double>(std::fabs(got_mix[0][r].post[i] - ref_mix[r].post[i])));
            dp = std::max(dp, static_cast<double>(std::fabs(got_mix[0][r].pre[i] - ref_mix[r].pre[i])));
            for (int j = 0; j < 4; ++j)
              dc = std::max(dc, static_cast<double>(std::fabs(got_mix[0][r].comb[i * 4 + j] - ref_mix[r].comb[i * 4 + j])));
          }
        }
      }
      uint32_t e = 0;
      for (int c = 0; c < nc; ++c) {
        uint32_t x = 0;
        f.compute(static_cast<size_t>(c)).memcpy(&x, err[c], sizeof(uint32_t)).wait();
        f.compute(static_cast<size_t>(c)).memset(err[c], 0, sizeof(uint32_t)).wait();
        e |= x;
      }
      char msg[320];
      std::snprintf(msg, sizeof msg,
                    "pair_reduce_mhc_post_pre %d cards, H=%d, rows=%d (%s), %d calls: sup=%d blk=%zu cards=%zu cnt=%zu dp=%.2e dc=%.2e res(%s) x(%s)%s",
                    nc, H, rows, rows <= 8 ? "SMALL" : "WIDE", kCalls, supported ? 1 : 0, blk_diff, card_diff, count_nz,
                    dp, dc, cres.text().c_str(), cx.text().c_str(), e ? " TIMEOUT" : "");
      // Above 32 rows a decode step asks for the fused call only if kWideRsMaxTokens allows it. The call itself must work.
      expect((supported || rows > 32) && blk_diff == 0 && card_diff == 0 && count_nz == 0 && dp <= 1e-5 && dc <= 1e-5 && cres.ok() &&
                 cx.ok() && e == 0,
             msg);
    }
  }

  f.drain();
  for (const auto &h : intra_ipc) (void)zeMemPutIpcHandle(f.ze_context(), h);
  for (void *p : mem) f.release(p);
}

// The sharded index selection (csa_index_gather): each card writes its own rows, then every card must hold every row.
static void test_index_gather(const xenithium::l0::Loader &loader, int nc) {
  constexpr int kRows = 37, kTop = 512, kBlocks = 24;
  std::vector<size_t> ranks(static_cast<size_t>(nc));
  std::iota(ranks.begin(), ranks.end(), size_t(0));
  xenithium::Fabric f(loader, ranks, false);
  constexpr int kWords = kRows * (kTop + 1 + kBlocks + 1);
  const auto sel_at = [](int32_t *p) {
    return k::CsaSel{p, p + kRows * kTop, p + kRows * (kTop + 1), p + kRows * (kTop + 1 + kBlocks)};
  };
  k::CsaIndexGather g;
  g.cards = nc, g.top_k = kTop, g.cand_blocks = kBlocks;
  std::vector<int32_t *> dev(static_cast<size_t>(nc));
  for (int c = 0; c < nc; ++c) {
    dev[c] = static_cast<int32_t *>(f.alloc(static_cast<size_t>(c), kWords * sizeof(int32_t)));
    g.sel[c] = sel_at(dev[c]);
    g.first[c + 1] = kRows * (c + 1) / nc;
  }
  auto *host = static_cast<int32_t *>(f.alloc_host(kWords * sizeof(int32_t)));
  g.host = sel_at(host);
  std::vector<int32_t> want(kWords);
  std::iota(want.begin(), want.end(), 1);
  for (int c = 0; c < nc; ++c) {
    std::vector<int32_t> own(kWords, -1);
    const auto keep = [&](int at, int width) {
      for (int i = at + g.first[c] * width; i < at + g.first[c + 1] * width; ++i) own[i] = want[i];
    };
    keep(0, kTop), keep(kRows * kTop, 1), keep(kRows * (kTop + 1), kBlocks), keep(kRows * (kTop + 1 + kBlocks), 1);
    f.compute(static_cast<size_t>(c)).memcpy(dev[c], own.data(), kWords * sizeof(int32_t)).wait();
  }
  for (int c = 0; c < nc; ++c) g.card = c, k::csa_index_gather_stage(f.compute(static_cast<size_t>(c)), g);
  for (int c = 0; c < nc; ++c) f.compute(static_cast<size_t>(c)).wait();
  for (int c = 0; c < nc; ++c) g.card = c, k::csa_index_gather(f.compute(static_cast<size_t>(c)), g);
  size_t bad = 0;
  for (int c = 0; c < nc; ++c) {
    std::vector<int32_t> got(kWords);
    f.compute(static_cast<size_t>(c)).memcpy(got.data(), dev[c], kWords * sizeof(int32_t)).wait();
    for (int i = 0; i < kWords; ++i) bad += got[i] != want[i];
  }
  expect(bad == 0, "csa_index_gather, " + std::to_string(nc) + " cards: every card holds every row" +
                       (bad ? " (" + std::to_string(bad) + " words differ)" : ""));
  for (int c = 0; c < nc; ++c) f.release(dev[c]);
  f.release(host);
}

// The eight-card decode sum at rows 9..64, after a serial prewarm. The third hop rounds each socket's sum to bf16, or to
// int8 with one scale per row (XEN_WIRE_HOP3_INT8=1): every card must hold the same bits, near the fp32 sum.
static void test_oct_rows(const xenithium::l0::Loader &loader) {
  constexpr int kC = 8, kNMax = 5120, kRowsMax = k::kPairRows, kCalls = 3;
  xenithium::Fabric f(loader, {0, 1, 2, 3, 4, 5, 6, 7}, false);
  const size_t inbox_bytes = k::pair_wire_words(kNMax, kC) * sizeof(uint32_t);
  const size_t row_bytes = static_cast<size_t>(kRowsMax) * kNMax * sizeof(float);
  float *part[kC], *hold[kC];
  bf16 *out[kC];
  uint32_t *err[kC], *sent[kC];
  std::vector<ze_ipc_mem_handle_t> ipc;
  std::vector<void *> mem;
  k::WireQuad wq;
  wq.cards = kC;
  for (int c = 0; c < kC; ++c) {
    auto &q = f.compute(c);
    const auto zeroed = [&](size_t bytes) {
      mem.push_back(f.alloc(c, bytes));
      q.memset(mem.back(), 0, bytes).wait();
      return mem.back();
    };
    part[c] = static_cast<float *>(zeroed(row_bytes));
    out[c] = static_cast<bf16 *>(zeroed(row_bytes / 2));
    hold[c] = static_cast<float *>(zeroed(2 * row_bytes));
    sent[c] = static_cast<uint32_t *>(zeroed(k::kOctDmaFlagBytes));
    err[c] = static_cast<uint32_t *>(zeroed(4096));
    wq.dma.buf[c] = static_cast<float *>(zeroed(k::oct_dma_buf_elems(kNMax) * sizeof(float)));
    wq.inbox[c] = static_cast<uint32_t *>(zeroed(inbox_bytes));
    for (int o = c & ~3; o < (c & ~3) + 4; ++o)
      if (o != c && zeContextMakeMemoryResident(f.ze_context(), f.ze_device(o), wq.inbox[c], inbox_bytes) != ZE_RESULT_SUCCESS)
        throw std::runtime_error("test_oct_rows: zeContextMakeMemoryResident failed");
    if (zeMemGetIpcHandle(f.ze_context(), wq.inbox[c], &ipc.emplace_back()) != ZE_RESULT_SUCCESS)
      throw std::runtime_error("test_oct_rows: zeMemGetIpcHandle failed");
    k::pair_wire_init(q, kNMax, wq.inbox[c], kC).wait();
    wq.dma.flags[c] = static_cast<uint32_t *>(f.alloc_host(c, k::kOctDmaFlagBytes));
    std::memset(wq.dma.flags[c], 0, k::kOctDmaFlagBytes);
    mem.push_back(wq.dma.flags[c]);
  }
  for (int c = 0; c < kC; ++c) {  // map the other socket's DMA buffers while the queues are idle
    void *line = f.alloc(c, 64);
    f.compute(c).memcpy(line, wq.dma.buf[c ^ 4], 64).wait();
    f.compute(c).memcpy(wq.dma.buf[c ^ 4], line, 64).wait();
    f.release(line);
  }
  const auto wire_of = [&](int c, int n) {
    k::PairWire w;
    w.error = err[c], w.wait_cycles = 2800000000ull;
    w.quad = wq, w.quad.card = c;
    w.quad.dma.n_max = n, w.quad.dma.hold = hold[c], w.quad.dma.sent = sent[c];
    return w;
  };
  int warm = 0;
  for (int c = 0; c < kC; ++c) warm += k::prewarm_quad_ce(f.compute(c), wire_of(c, kNMax).quad);
  expect(warm == kC, "prewarm_quad_ce: " + std::to_string(warm) + " of 8 cards have the copy-engine path");

  std::mt19937 rng(1919);
  std::normal_distribution<float> nd(0.f, 1.f);
  int parity = 0;
  for (const int n : {5120, 4096}) {
    for (int c = 0; c < kC; ++c) k::pair_wire_init(f.compute(c), kNMax, wq.inbox[c], kC).wait();
    for (const int rows : {9, 16, 24, 32, 33, 48, 51, 52, 64}) {
      size_t differ = 0, over = 0;
      for (int call = 0; call < kCalls; ++call) {
        std::vector<float> h[kC];
        for (int c = 0; c < kC; ++c) {
          h[c].resize(size_t(rows) * n);
          for (auto &v : h[c]) v = nd(rng) * (call + 1);
          f.compute(c).memcpy(part[c], h[c].data(), h[c].size() * sizeof(float)).wait();
        }
        for (int c = 0; c < kC; ++c) {
          const k::PairWire w = wire_of(c, n);
          k::pair_reduce(f.compute(c), rows, n, part[c], &w, parity, out[c]);
        }
        parity ^= 1;
        std::vector<uint16_t> got[kC];
        for (int c = 0; c < kC; ++c) {
          got[c].resize(size_t(rows) * n);
          f.compute(c).memcpy(got[c].data(), out[c], got[c].size() * 2).wait();
        }
        for (int r = 0; r < rows; ++r) {
          float s[2] = {0.f, 0.f}, top[2] = {0.f, 0.f};
          const auto sums = [&](int e) {
            for (int k0 = 0; k0 < 2; ++k0) {
              const size_t at = size_t(r) * n + e;
              s[k0] = (h[4 * k0][at] + h[4 * k0 + 1][at]) + (h[4 * k0 + 2][at] + h[4 * k0 + 3][at]);
            }
          };
          for (int e = 0; e < n; ++e) sums(e), top[0] = std::max(top[0], std::fabs(s[0])), top[1] = std::max(top[1], std::fabs(s[1]));
          const float lim = (top[0] + top[1]) / 100.f;  // half an int8 step per socket and the bf16 roundings
          for (int e = 0; e < n; ++e) {
            sums(e);
            const size_t at = size_t(r) * n + e;
            over += !(std::fabs(k::bf16_value(got[0][at]) - (s[0] + s[1])) <= lim);
            for (int c = 1; c < kC; ++c) differ += got[c][at] != got[0][at];
          }
        }
      }
      uint32_t e = 0;
      for (int c = 0; c < kC; ++c) {
        uint32_t x = 0;
        f.compute(c).memcpy(&x, err[c], 4).wait();
        e |= x;
      }
      expect(differ == 0 && over == 0 && e == 0, "pair_reduce eight cards, n " + std::to_string(n) + ", " + std::to_string(rows) + " rows, " +
                                                     std::to_string(kCalls) + " calls: every card equal, near the fp32 sum" +
                                                     (differ ? " (cards disagree in " + std::to_string(differ) + ")" : "") +
                                                     (over ? " (" + std::to_string(over) + " over the bound)" : "") + (e ? " TIMEOUT" : ""));
    }
  }
  f.drain();
  for (const auto &hnd : ipc) (void)zeMemPutIpcHandle(f.ze_context(), hnd);
  for (void *p : mem) f.release(p);
}

// Eight-card folded prefill sum (token_width=5120, 128 full rows, then 125 rows with a short last row) after a quad CE
// prewarm. Fold 8 (n=40960) runs four slices. Fold 16 runs eight, which use each slot of the four-slot ring twice.
static void test_oct_prefill_folded(const xenithium::l0::Loader &loader, int fold) {
  constexpr int kC = 8, kTokenWidth = 5120, kRowsMax = k::kPairRows, kCalls = 2;
  const int kN = kTokenWidth * fold;
  xenithium::Fabric f(loader, {0, 1, 2, 3, 4, 5, 6, 7}, false);
  const size_t inbox_bytes = k::pair_wire_words(kN, kC) * sizeof(uint32_t);
  const size_t row_bytes = static_cast<size_t>(kRowsMax) * kN * sizeof(float);
  float *part[kC], *hold[kC];
  bf16 *out[kC];
  uint32_t *err[kC], *sent[kC];
  std::vector<ze_ipc_mem_handle_t> ipc;
  std::vector<void *> mem;
  k::WireQuad wq;
  wq.cards = kC;
  for (int c = 0; c < kC; ++c) {
    auto &q = f.compute(c);
    const auto zeroed = [&](size_t bytes) {
      mem.push_back(f.alloc(c, bytes));
      q.memset(mem.back(), 0, bytes).wait();
      return mem.back();
    };
    part[c] = static_cast<float *>(zeroed(row_bytes));
    out[c] = static_cast<bf16 *>(zeroed(row_bytes / 2));
    hold[c] = static_cast<float *>(zeroed(2 * row_bytes));
    sent[c] = static_cast<uint32_t *>(zeroed(k::kOctDmaFlagBytes));
    err[c] = static_cast<uint32_t *>(zeroed(4096));
    wq.dma.buf[c] = static_cast<float *>(zeroed(k::oct_dma_buf_elems(kN) * sizeof(float)));
    wq.inbox[c] = static_cast<uint32_t *>(zeroed(inbox_bytes));
    for (int o = c & ~3; o < (c & ~3) + 4; ++o)
      if (o != c && zeContextMakeMemoryResident(f.ze_context(), f.ze_device(o), wq.inbox[c], inbox_bytes) != ZE_RESULT_SUCCESS)
        throw std::runtime_error("test_oct_prefill_folded: zeContextMakeMemoryResident failed");
    if (zeMemGetIpcHandle(f.ze_context(), wq.inbox[c], &ipc.emplace_back()) != ZE_RESULT_SUCCESS)
      throw std::runtime_error("test_oct_prefill_folded: zeMemGetIpcHandle failed");
    k::pair_wire_init(q, kN, wq.inbox[c], kC).wait();
    wq.dma.flags[c] = static_cast<uint32_t *>(f.alloc_host(c, k::kOctDmaFlagBytes));
    std::memset(wq.dma.flags[c], 0, k::kOctDmaFlagBytes);
    mem.push_back(wq.dma.flags[c]);
  }
  const auto wire_of = [&](int c, int live_tokens) {
    k::PairWire w;
    w.error = err[c], w.wait_cycles = 2800000000ull;
    w.quad = wq, w.quad.card = c;
    w.quad.dma.n_max = kN, w.quad.dma.token_width = kTokenWidth, w.quad.dma.live_tokens = live_tokens;
    w.quad.dma.hold = hold[c], w.quad.dma.sent = sent[c];
    return w;
  };
  int warm = 0;
  for (int c = 0; c < kC; ++c) warm += k::prewarm_quad_ce(f.compute(c), wire_of(c, 0).quad);
  expect(warm == kC, "prewarm_quad_ce folded (n " + std::to_string(kN) + "): " + std::to_string(warm) + " of 8 cards have the copy-engine path");

  std::mt19937 rng(2020);
  std::normal_distribution<float> nd(0.f, 1.f);
  int parity = 0;
  struct Shape { int rows, live_tokens; };
  for (const Shape sh : {Shape{128, 0}, Shape{125, 125 * fold - 7}}) {
    const int active_tok = sh.live_tokens > 0 ? sh.live_tokens : sh.rows * fold;
    size_t differ = 0, over = 0;
    for (int call = 0; call < kCalls; ++call) {
      std::vector<float> h[kC];
      for (int c = 0; c < kC; ++c) {
        h[c].resize(static_cast<size_t>(sh.rows) * kN);
        for (auto &v : h[c]) v = nd(rng) * (call + 1);
        f.compute(c).memcpy(part[c], h[c].data(), h[c].size() * sizeof(float)).wait();
      }
      for (int c = 0; c < kC; ++c) {
        const k::PairWire w = wire_of(c, sh.live_tokens);
        k::pair_reduce(f.compute(c), sh.rows, kN, part[c], &w, parity, out[c]);
      }
      parity ^= 1;
      std::vector<uint16_t> got[kC];
      for (int c = 0; c < kC; ++c) {
        got[c].resize(static_cast<size_t>(active_tok) * kTokenWidth);
        f.compute(c).memcpy(got[c].data(), out[c], got[c].size() * 2).wait();
      }
      for (int tok = 0; tok < active_tok; ++tok) {
        float s[2] = {0.f, 0.f}, top[2] = {0.f, 0.f};
        const auto sums = [&](int e) {
          for (int k0 = 0; k0 < 2; ++k0) {
            const size_t at = static_cast<size_t>(tok) * kTokenWidth + e;
            s[k0] = (h[4 * k0][at] + h[4 * k0 + 1][at]) + (h[4 * k0 + 2][at] + h[4 * k0 + 3][at]);
          }
        };
        for (int e = 0; e < kTokenWidth; ++e) sums(e), top[0] = std::max(top[0], std::fabs(s[0])), top[1] = std::max(top[1], std::fabs(s[1]));
        const float lim = (top[0] + top[1]) / 100.f;
        for (int e = 0; e < kTokenWidth; ++e) {
          sums(e);
          const size_t at = static_cast<size_t>(tok) * kTokenWidth + e;
          over += !(std::fabs(k::bf16_value(got[0][at]) - (s[0] + s[1])) <= lim);
          for (int c = 1; c < kC; ++c) differ += got[c][at] != got[0][at];
        }
      }
    }
    uint32_t e = 0;
    for (int c = 0; c < kC; ++c) {
      uint32_t x = 0;
      f.compute(c).memcpy(&x, err[c], 4).wait();
      e |= x;
    }
    expect(differ == 0 && over == 0 && e == 0,
           "pair_reduce folded eight cards, n " + std::to_string(kN) + ", " + std::to_string(sh.rows) + " rows (" +
               std::to_string(active_tok) + " tokens), " + std::to_string(kCalls) +
               " calls: every card equal, near the fp32 sum" +
               (differ ? " (cards disagree in " + std::to_string(differ) + ")" : "") +
               (over ? " (" + std::to_string(over) + " over the bound)" : "") + (e ? " TIMEOUT" : ""));
  }
  f.drain();
  for (const auto &hnd : ipc) (void)zeMemPutIpcHandle(f.ze_context(), hnd);
  for (void *p : mem) f.release(p);
}

// Cheap device noise in [-1, 1): one value per (seed, index).
static float noise(uint32_t seed, size_t i) {
  uint32_t h = (static_cast<uint32_t>(i) + seed * 0x9e3779b9u) * 0x85ebca6bu;
  h ^= h >> 13;
  h *= 0xc2b2ae35u;
  h ^= h >> 16;
  return static_cast<float>(static_cast<int32_t>(h)) * 0x1p-31f;
}

// Folded eight-card sums as a long prompt submits them: one host thread per card, kCalls sums back to back with
// alternating parity, no host wait before the end. Opt-in (--folded-ce-stress), because the copy-engine ring is a
// suspect in a host reboot. Each mode runs on the shader ring first. The copy-engine ring must give the same bits.
// two_queues: the sums run on a second queue, as in a prompt group of more than 4,224 rows. Every kGatherEvery sums, the
// compute queue exchanges a CSA selection of 4,096 rows. It waits for the sum queue first. The model does not: a sum of
// the other half can still run beside its exchange. A pass here does not cover that overlap.
static void test_folded_ce_stress(const xenithium::l0::Loader &loader, int fold, bool two_queues) {
  constexpr int kC = 8, kH = 5120, kCalls = 84, kParts = 3, kGateRows = 7;
  constexpr int kGatherEvery = 8, kSelRows = 4096, kTop = 512, kSelWords = kSelRows * (kTop + 1);
  constexpr const char *kModes[] = {"pair_reduce then mhc_post_pre", "pair_reduce_mhc_post_pre",
                                    "pair_reduce_mhc_post_pre with 7-row sums on the step wire"};
  const int n = kH * fold, cap = k::kPairRows * fold;
  std::vector<int> token_counts;
  for (const int t : {1024, 993, 2017, 4096})
    if (t <= cap) token_counts.push_back(t);
  xenithium::Fabric f(loader, {0, 1, 2, 3, 4, 5, 6, 7}, false);
  k::mhc_cache_set(true);

  k::MhcShape s;
  s.hidden = kH, s.rows_cap = cap, s.eps = 1e-6f, s.norm_eps = 1e-20f, s.lag_pre = true;
  const size_t res_elems = static_cast<size_t>(cap) * 4 * kH, x_elems = static_cast<size_t>(cap) * kH;
  const size_t gate_elems = static_cast<size_t>(kGateRows) * kH;
  struct Card {
    float *part[kParts], *gate_part, *norm;
    bf16 *out, *res, *x, *gate;
    k::MhcMix *mix;
    k::MhcWeights weights;
    k::MhcScratch scratch;
    k::PairWire wide, step;
  } cards[kC];
  std::vector<void *> mem;
  std::vector<ze_ipc_mem_handle_t> ipc;
  const auto zeroed = [&](int c, size_t bytes) {
    mem.push_back(f.alloc(c, bytes));
    f.compute(c).memset(mem.back(), 0, bytes).wait();
    return mem.back();
  };

  std::mt19937 rng(2217);
  std::normal_distribution<float> nd(0.f, 1.f);
  std::vector<bf16> fn(static_cast<size_t>(k::kMhcMixes) * 4 * kH);
  std::vector<float> base(k::kMhcMixes), norm(kH);
  const float scale[3] = {0.06f, 0.045f, 0.09f};
  for (auto &v : fn) v = nd(rng) * 0.03f;
  for (auto &v : base) v = nd(rng);
  for (auto &v : norm) v = 1.f + 0.2f * nd(rng);

  k::WireQuad wide, step;  // the prompt wire and the step wire: own inboxes and buffers, shared flags, counters, error word
  wide.cards = step.cards = kC;
  for (int c = 0; c < kC; ++c) {
    auto &q = f.compute(c);
    const auto upload = [&](const void *src, size_t bytes) {
      mem.push_back(f.alloc(c, bytes));
      q.memcpy(mem.back(), src, bytes).wait();
      return mem.back();
    };
    Card &b = cards[c];
    for (int i = 0; i < kParts; ++i) {
      float *p = b.part[i] = static_cast<float *>(zeroed(c, x_elems * sizeof(float)));
      const uint32_t seed = static_cast<uint32_t>(1 + c * kParts + i);
      q.parallel_for(sycl::range<1>(x_elems), [=](sycl::id<1> e) { p[e[0]] = noise(seed, e[0]); }).wait();
    }
    float *gp = b.gate_part = static_cast<float *>(zeroed(c, gate_elems * sizeof(float)));
    const uint32_t gate_seed = static_cast<uint32_t>(100 + c);
    q.parallel_for(sycl::range<1>(gate_elems), [=](sycl::id<1> e) { gp[e[0]] = noise(gate_seed, e[0]); }).wait();
    b.out = static_cast<bf16 *>(zeroed(c, x_elems * sizeof(bf16)));
    b.res = static_cast<bf16 *>(zeroed(c, res_elems * sizeof(bf16)));
    b.x = static_cast<bf16 *>(zeroed(c, x_elems * sizeof(bf16)));
    b.gate = static_cast<bf16 *>(zeroed(c, gate_elems * sizeof(bf16)));
    b.mix = static_cast<k::MhcMix *>(zeroed(c, static_cast<size_t>(cap) * sizeof(k::MhcMix)));
    b.norm = static_cast<float *>(upload(norm.data(), norm.size() * sizeof(float)));
    // 16 MiB, like the model's weight blocks: mhc packs the weights of a smaller allocation again on every call.
    auto *fn_d = static_cast<bf16 *>(zeroed(c, size_t(16) << 20));
    q.memcpy(fn_d, fn.data(), fn.size() * sizeof(bf16)).wait();
    b.weights = {fn_d, static_cast<float *>(upload(base.data(), base.size() * sizeof(float))),
                 static_cast<float *>(upload(scale, sizeof scale))};
    b.scratch.part = static_cast<float *>(zeroed(c, k::mhc_part_floats(s) * sizeof(float)));
    b.scratch.count = static_cast<uint32_t *>(zeroed(c, k::mhc_count_words(s) * sizeof(uint32_t)));
    b.wide.error = b.step.error = static_cast<uint32_t *>(zeroed(c, 4096));
    b.wide.wait_cycles = b.step.wait_cycles = 2800000000ull;
    auto *flags = static_cast<uint32_t *>(f.alloc_host(c, k::kOctDmaFlagBytes));
    std::memset(flags, 0, k::kOctDmaFlagBytes);
    mem.push_back(flags);
    for (auto [w, n_max] : {std::pair{&wide, n}, std::pair{&step, kH}}) {
      const size_t bytes = k::pair_wire_words(n_max, kC) * sizeof(uint32_t);
      w->inbox[c] = static_cast<uint32_t *>(zeroed(c, bytes));
      for (int o = c & ~3; o < (c & ~3) + 4; ++o)
        if (o != c && zeContextMakeMemoryResident(f.ze_context(), f.ze_device(o), w->inbox[c], bytes) != ZE_RESULT_SUCCESS)
          throw std::runtime_error("test_folded_ce_stress: zeContextMakeMemoryResident failed");
      if (zeMemGetIpcHandle(f.ze_context(), w->inbox[c], &ipc.emplace_back()) != ZE_RESULT_SUCCESS)
        throw std::runtime_error("test_folded_ce_stress: zeMemGetIpcHandle failed");
      k::pair_wire_init(q, n_max, w->inbox[c], kC).wait();
      w->dma.buf[c] = static_cast<float *>(zeroed(c, k::oct_dma_buf_elems(n_max) * sizeof(float)));
      w->dma.flags[c] = flags;
      w->dma.n_max = n_max;
    }
  }
  wide.dma.token_width = kH;
  std::unique_ptr<sycl::queue> side[kC];
  k::CsaIndexGather gather;
  if (two_queues) {
    gather.cards = kC, gather.top_k = kTop;
    const auto sel_at = [](void *p) {
      auto *ids = static_cast<int32_t *>(p);
      return k::CsaSel{ids, ids + kSelRows * kTop, nullptr, nullptr};
    };
    for (int c = 0; c < kC; ++c) {
      side[c] = std::make_unique<sycl::queue>(f.card_context(c), f.device(c), xenithium::Fabric::queue_props(false));
      gather.first[c + 1] = kSelRows * (c + 1) / kC;
      gather.sel[c] = sel_at(zeroed(c, kSelWords * sizeof(int32_t)));
      for (int o = c & ~3; o < (c & ~3) + 4; ++o)
        if (o != c && zeContextMakeMemoryResident(f.ze_context(), f.ze_device(o), gather.sel[c].ids,
                                                  kSelWords * sizeof(int32_t)) != ZE_RESULT_SUCCESS)
          throw std::runtime_error("test_folded_ce_stress: zeContextMakeMemoryResident failed");
    }
    mem.push_back(f.alloc_host(kSelWords * sizeof(int32_t)));
    std::memset(mem.back(), 0, kSelWords * sizeof(int32_t));
    gather.host = sel_at(mem.back());
    // The first copy maps the peer's buffer. Run it card by card on idle queues, as the model does at init.
    for (const bool stage : {true, false})
      for (int c = 0; c < kC; ++c) {
        gather.card = c;
        if (stage) k::csa_index_gather_stage(f.compute(c), gather);
        else k::csa_index_gather(f.compute(c), gather);
        f.compute(c).wait();
      }
  }
  int warm = 0;
  for (int c = 0; c < kC; ++c) {
    Card &b = cards[c];
    auto *sent = static_cast<uint32_t *>(zeroed(c, k::kOctDmaFlagBytes));
    b.wide.quad = wide, b.step.quad = step;
    for (k::PairWire *w : {&b.wide, &b.step}) {
      w->quad.card = c, w->quad.dma.sent = sent;
      w->quad.dma.hold = static_cast<float *>(zeroed(c, static_cast<size_t>(k::kPairRows) * w->quad.dma.n_max * sizeof(float)));
      warm += k::prewarm_quad_ce(f.compute(c), w->quad);
    }
  }
  bool fused = true;
  for (const int t : token_counts) {
    k::PairWire w = cards[0].wide;
    w.quad.dma.live_tokens = t;
    fused = fused && k::oct_dma_mhc_post_pre_supported(&w, s, (t + fold - 1) / fold, cards[0].norm);
  }
  expect(warm == 2 * kC && fused, "folded stress set-up, fold " + std::to_string(fold) + ": " + std::to_string(warm) +
                                      " of 16 copy-engine paths, fused sums " + (fused ? "on" : "off"));

  // Every word of the selection differs from the other words and from the exchange before.
  const auto sel_word = [](int exchange, int i) { return exchange * kSelWords + i; };
  std::barrier<> all_cards(kC);
  const auto exchange_selection = [&](int c, int exchange) {
    auto &q = f.compute(c);
    k::CsaIndexGather g = gather;
    g.card = c;
    q.ext_oneapi_submit_barrier({side[c]->ext_oneapi_submit_barrier()});
    int32_t *ids = g.sel[c].ids, *count = g.sel[c].n;
    const int lo = g.first[c], own_rows = g.first[c + 1] - lo;
    q.parallel_for(sycl::range<1>(static_cast<size_t>(own_rows) * kTop), [=](sycl::id<1> e) {
      const int i = lo * kTop + static_cast<int>(e[0]);
      ids[i] = sel_word(exchange, i);
    });
    q.parallel_for(sycl::range<1>(static_cast<size_t>(own_rows)), [=](sycl::id<1> e) {
      const int r = lo + static_cast<int>(e[0]);
      count[r] = sel_word(exchange, kSelRows * kTop + r);
    });
    k::csa_index_gather_stage(q, g);
    q.wait();
    all_cards.arrive_and_wait();
    side[c]->ext_oneapi_submit_barrier({k::csa_index_gather(q, g)});
  };
  const auto run_card = [&](int c, int mode) {
    auto &q = two_queues ? *side[c] : f.compute(c);
    const Card &b = cards[c];
    bf16 *res = b.res;
    q.parallel_for(sycl::range<1>(res_elems), [=](sycl::id<1> e) { res[e[0]] = noise(200u, e[0]); });
    q.memset(b.gate, 0, gate_elems * sizeof(bf16));
    k::mhc_pre(q, s, cap, b.res, b.weights, b.scratch, b.norm, b.x, b.mix);
    for (int call = 0; call < kCalls; ++call) {
      const int tokens = token_counts[static_cast<size_t>(call) % token_counts.size()];
      const int rows = (tokens + fold - 1) / fold, parity = call & 1;
      const float *part = b.part[call % kParts];
      if (two_queues && call > 0 && call % kGatherEvery == 0) exchange_selection(c, call / kGatherEvery);
      k::PairWire w = b.wide;
      w.quad.dma.live_tokens = tokens;
      if (mode == 2 && call % 7 == 1) k::pair_reduce(q, kGateRows, kH, b.gate_part, &b.step, parity, b.gate);
      if (mode == 0) {
        k::pair_reduce(q, rows, n, part, &w, parity, b.out);
        k::mhc_post_pre(q, s, tokens, b.res, b.out, b.weights, b.scratch, b.norm, b.x, b.mix, b.mix);
      } else {
        k::pair_reduce_mhc_post_pre(q, rows, n, part, w, parity, b.out, s, b.res, b.weights, b.scratch, b.norm, b.x, b.mix,
                                    b.mix);
      }
    }
  };

  int tokens_per_run = 0;
  for (int call = 0; call < kCalls; ++call) tokens_per_run += token_counts[static_cast<size_t>(call) % token_counts.size()];
  // Every call updates res, so the final res depends on the sum of every call.
  std::vector<uint16_t> want[std::size(kModes)], got(res_elems + x_elems + gate_elems);
  std::vector<int32_t> sel(two_queues ? kSelWords : 0);
  for (const bool ce : {false, true})
    for (int mode = 0; mode < static_cast<int>(std::size(kModes)); ++mode) {
      const std::string name = std::string(ce ? "copy-engine" : "shader") + " ring, fold " + std::to_string(fold) +
                               (two_queues ? ", two queues, " : ", ") + std::to_string(kCalls) + " calls: " + kModes[mode];
      std::printf("[RUN] %s\n", name.c_str());
      k::prefill_ce_set(ce);
      const auto t0 = std::chrono::steady_clock::now();
      std::vector<std::future<void>> submits;
      for (int c = 0; c < kC; ++c)
        submits.push_back(std::async(std::launch::async, [&, c] {
          try {
            run_card(c, mode);
          } catch (const std::exception &e) {  // the other cards would wait for this one
            std::printf("[FAIL] %s: card %d: %s\n", name.c_str(), c, e.what());
            std::_Exit(1);
          }
        }));
      for (auto &t : submits) t.get();
      for (int c = 0; c < kC; ++c) {
        if (two_queues) side[c]->wait_and_throw();
        f.compute(c).wait_and_throw();
      }
      const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
      std::printf("[TIME] %s: %.2f us per token (sum and mHC)\n", name.c_str(), us / tokens_per_run);
      size_t differ = 0, not_finite = 0;
      uint32_t timeouts = 0;
      for (int c = 0; c < kC; ++c) {
        auto &q = f.compute(c);
        q.memcpy(got.data(), cards[c].res, res_elems * sizeof(bf16));
        q.memcpy(got.data() + res_elems, cards[c].x, x_elems * sizeof(bf16));
        q.memcpy(got.data() + res_elems + x_elems, cards[c].gate, gate_elems * sizeof(bf16));
        uint32_t e = 0;
        q.memcpy(&e, cards[c].wide.error, sizeof e).wait();
        timeouts += e != 0;
        if (!ce && c == 0) want[mode] = got;
        for (size_t i = 0; i < got.size(); ++i) {
          differ += got[i] != want[mode][i];
          not_finite += (got[i] & 0x7f80u) == 0x7f80u;
        }
        if (two_queues) {
          q.memcpy(sel.data(), gather.sel[c].ids, kSelWords * sizeof(int32_t)).wait();
          for (int i = 0; i < kSelWords; ++i) differ += sel[i] != sel_word((kCalls - 1) / kGatherEvery, i);
        }
      }
      const bool ok = differ == 0 && not_finite == 0 && timeouts == 0;
      expect(ok, name + (ok ? "" : ": " + std::to_string(differ) + " words differ, " + std::to_string(not_finite) +
                                       " not finite, " + std::to_string(timeouts) + " cards timed out"));
      // After a timeout the copy engines can still hold copies of these buffers. Do not free the buffers under them.
      if (!ok) std::_Exit(1);
    }
  k::prefill_ce_set(false);
  f.drain();
  for (const auto &h : ipc) (void)zeMemPutIpcHandle(f.ze_context(), h);
  for (void *p : mem) f.release(p);
}

int main(int argc, char **argv) {
  std::setvbuf(stdout, nullptr, _IOLBF, 0);  // a crash or a timeout keeps the last [RUN] line
  for (const char *name : {"XEN_WIRE_HOP1_BF16", "XEN_WIRE_HOP3_INT8", "XEN_WIRE_HOP3_BF16", "XEN_WIRE_RS_HOP3_AG", "XEN_PREFILL_CE"}) {
    const char *v = std::getenv(name);
    std::printf("[ENV] %s=%s\n", name, v ? v : "(unset)");
  }
  const auto loader = xenithium::l0::Loader::open();
  // --folded-ce-stress [8 | 8-2q | 16 | 32], alone: it can take the host down. The model uses fold 8. Folds 8 and 16
  // passed once on one queue, 32 rebooted the host.
  if (argc > 1 && std::strcmp(argv[1], "--folded-ce-stress") == 0) {
    const std::string arg = argc > 2 ? argv[2] : "8";
    if (arg != "8" && arg != "8-2q" && arg != "16" && arg != "32") {
      std::printf("--folded-ce-stress: expected 8, 8-2q, 16 or 32, got %s\n", arg.c_str());
      return 2;
    }
    test_folded_ce_stress(loader, std::atoi(arg.c_str()), arg == "8-2q");
    std::printf("wire: %d checks, %d failed\n", g_checks, g_fail);
    return g_fail ? 1 : 0;
  }
  xenithium::Fabric f(loader, {0, 1}, false);
  constexpr int kRowsMax = 64, kNMax = 5120, kCalls = 3;
  float *part[2];
  bf16 *out[2];
  uint32_t *inbox[2], *rinbox[2], *err[2];
  for (int c = 0; c < 2; ++c) {
    auto &q = f.compute(c);
    part[c] = static_cast<float *>(f.alloc(c, size_t(kRowsMax) * kNMax * 4));
    out[c] = static_cast<bf16 *>(f.alloc(c, size_t(kRowsMax) * kNMax * 2));
    err[c] = static_cast<uint32_t *>(f.alloc(c, 64));
    q.memset(err[c], 0, 64).wait();
    inbox[c] = static_cast<uint32_t *>(f.alloc_mailbox(c, k::pair_wire_words(kNMax) * 4));
    k::pair_wire_init(q, kNMax, inbox[c]).wait();
    rinbox[c] = static_cast<uint32_t *>(f.alloc_mailbox(c, k::pair_rows_wire_words(kRowsMax, kNMax) * 4));
    k::pair_rows_wire_init(q, kRowsMax, kNMax, rinbox[c]).wait();
  }
  std::mt19937 rng(7);
  std::normal_distribution<float> nd(0.f, 1.f);
  int parity = 0;
  for (const bool b16 : {false, true})
    for (const int n : {2560, 5120, 1152})
      for (const int rows : {1, 2, 3, 4, 5, 6, 7, 8, 9, 12, 16, 23, 40, 63}) {
        size_t bad = 0;
        for (int call = 0; call < kCalls; ++call) {
          std::vector<float> h[2];
          for (int c = 0; c < 2; ++c) {
            h[c].resize(size_t(rows) * n);
            for (auto &v : h[c]) v = nd(rng) * (call + 1);
            f.compute(c).memcpy(part[c], h[c].data(), h[c].size() * 4).wait();
          }
          for (int c = 0; c < 2; ++c) {
            if (rows <= k::kPairRows) {  // the decode wire: up to a step's rows
              k::PairWire w{inbox[c], inbox[1 - c], err[c], 2800000000ull, b16};
              k::pair_reduce(f.compute(c), rows, n, part[c], &w, parity, out[c]);
            } else {
              k::PairRowsWire w;
              w.inbox = rinbox[c], w.peer_inbox = rinbox[1 - c], w.error = err[c], w.rows_max = kRowsMax, w.n_max = kNMax, w.bf16 = b16;
              k::pair_reduce_rows(f.compute(c), rows, n, part[c], &w, parity, out[c]);
            }
          }
          parity ^= 1;
          for (int c = 0; c < 2; ++c) {
            std::vector<uint16_t> got(size_t(rows) * n);
            f.compute(c).memcpy(got.data(), out[c], got.size() * 2).wait();
            for (size_t e = 0; e < got.size(); ++e) {
              const float a = b16 ? static_cast<float>(bf16(h[0][e])) : h[0][e], b = b16 ? static_cast<float>(bf16(h[1][e])) : h[1][e];
              bad += bits(bf16(a + b)) != got[e];
            }
          }
        }
        uint32_t e[2];
        for (int c = 0; c < 2; ++c) f.compute(c).memcpy(&e[c], err[c], 4).wait();
        expect(bad == 0 && e[0] == 0 && e[1] == 0, std::string(rows <= k::kPairRows ? "pair_reduce" : "pair_reduce_rows") + " " + (b16 ? "bf16" : "fp32") + " wire, n " +
                                                       std::to_string(n) + ", " + std::to_string(rows) + " rows (" + std::to_string(k::pair_cols(rows, n, b16)) +
                                                       " columns per item), " + std::to_string(kCalls) + " calls: both cards == host" +
                                                       (bad ? " (" + std::to_string(bad) + " differ)" : "") + (e[0] | e[1] ? " TIMEOUT" : ""));
      }
  // The int8 wire (PairWire:i8, pair_reduce at 1-32 rows). Both cards write the same bits; an
  // element is the sum of the two partials each rounded to 8-bit codes of its 32-column group (scale s = bf16(absmax /
  // 127)): |out - (p0 + p1)| <= (s0 + s1) / 2 + the bf16 rounding of the sum; the sum of two all-zero groups is 0; an
  // outlier column does not disturb another group.
  for (const int n : {2560, 5120, 1152})
    for (const int rows : {1, 2, 5, 8, 9, 16, 20, 32}) {
      size_t differ = 0, over = 0;
      double se = 0, sv = 0;
      for (int call = 0; call < kCalls; ++call) {
        std::vector<float> h[2];
        for (int c = 0; c < 2; ++c) {
          h[c].resize(size_t(rows) * n);
          for (auto &v : h[c]) v = nd(rng) * (call + 1);
          for (size_t e = 0; e < h[c].size(); e += 97) h[c][e] *= 40.f;  // outlier columns
          for (int e = 0; e < 64 && call == 1; ++e) h[c][size_t(64) + e] = 0.f;  // two all-zero groups (both cards)
          f.compute(c).memcpy(part[c], h[c].data(), h[c].size() * 4).wait();
        }
        for (int c = 0; c < 2; ++c) {
          k::PairWire w{inbox[c], inbox[1 - c], err[c], 2800000000ull, true};
          w.i8 = true;
          k::pair_reduce(f.compute(c), rows, n, part[c], &w, parity, out[c]);
        }
        parity ^= 1;
        std::vector<uint16_t> got[2];
        for (int c = 0; c < 2; ++c) {
          got[c].resize(size_t(rows) * n);
          f.compute(c).memcpy(got[c].data(), out[c], got[c].size() * 2).wait();
        }
        for (size_t g0 = 0; g0 < got[0].size(); g0 += 32) {
          float s[2];
          for (int c = 0; c < 2; ++c) {
            float mx = 0;
            for (int i = 0; i < 32; ++i) mx = std::max(mx, std::fabs(h[c][g0 + i]));
            s[c] = static_cast<float>(bf16(mx * (1.f / 127.f)));
          }
          for (int i = 0; i < 32; ++i) {
            differ += got[0][g0 + i] != got[1][g0 + i];
            bf16 o;
            std::memcpy(&o, &got[0][g0 + i], 2);
            const double ex = static_cast<double>(h[0][g0 + i]) + h[1][g0 + i], d = std::fabs(static_cast<double>(static_cast<float>(o)) - ex);
            over += !(d <= 0.5 * (static_cast<double>(s[0]) + s[1]) * 1.02 + std::fabs(ex) / 128.0 + 1e-30);
            se += d * d, sv += ex * ex;
          }
        }
      }
      uint32_t e[2];
      for (int c = 0; c < 2; ++c) f.compute(c).memcpy(&e[c], err[c], 4).wait();
      char rel[32];
      std::snprintf(rel, sizeof rel, "%.4f", std::sqrt(se / sv));
      expect(differ == 0 && over == 0 && e[0] == 0 && e[1] == 0, "pair_reduce int8 wire, n " + std::to_string(n) + ", " + std::to_string(rows) + " rows (" +
                                                                    std::to_string(k::pair_cols_i8(rows, n)) + " columns per item), " + std::to_string(kCalls) +
                                                                    " calls: both cards equal, every element within its groups' half steps (rel rms err " + rel + ")" +
                                                                    (differ ? " (" + std::to_string(differ) + " words differ between the cards)" : "") +
                                                                    (over ? " (" + std::to_string(over) + " over the bound)" : "") + (e[0] | e[1] ? " TIMEOUT" : ""));
    }
  test_pair_sum_norm(loader, 2);
  if (loader.size() >= 4) test_quad(loader), test_quad_split(loader), test_quad_sum_norm(loader), test_pair_sum_norm(loader, 4), test_owner(loader);
  if (loader.size() >= 4) test_quad_split(loader, true);
  if (loader.size() >= 4) test_mhc_mpk(loader, 4);
  if (loader.size() >= 8) test_mhc_mpk(loader, 8);
  else std::printf("[SKIP] eight-card pair_reduce_mhc_post_pre: %zu card(s) visible\n", loader.size());
  if (loader.size() >= 4) test_index_gather(loader, 4);
  if (loader.size() >= 8) test_index_gather(loader, 8), test_oct_rows(loader), test_oct_prefill_folded(loader, 8), test_oct_prefill_folded(loader, 16);  // last: they prewarm the copy engines
  if (loader.size() < 4) std::printf("[SKIP] four-card wires: %zu card(s) visible\n", loader.size());
  std::printf("wire: %d checks, %d failed\n", g_checks, g_fail);
  return g_fail ? 1 : 0;
}
