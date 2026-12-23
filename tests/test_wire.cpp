// Changed by khr0za.
// The two-card sums' bits on both cards for every row count and slot width.
// The four-card forms (test_quad: the mailbox; test_quad_split: the split sum; test_quad_sum_norm: a pending owner sum
// taken into the HC mixer's combine + norm) when four cards are visible.
// pair_reduce (1-8 rows) and pair_reduce_rows (9-63 rows) on the fp32 and bf16 wires, n 2,560 / 5,120 / 1,152 (the
// widths pair_cols picks, including a halved one), several calls back to back alternating the parity with new data each
// call: out == the host's bf16(p0 + p1) (fp32 wire) or bf16(bf16(p0) + bf16(p1)) (bf16 wire) on both cards, no timeout.
// test_pair_sum_norm (two cards, and four when visible): a decode sum taken into the HC mixer's combine + norm.
// The split two-card sum with its rows divided by the cards' weights (test_pair_split_by_card): the halves' bits.
#include <algorithm>
#include <array>
#include <barrier>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>

#include "xenithium/kernels/attention/csa_index.hpp"
#include "xenithium/kernels/comm/wire.hpp"
#include "xenithium/kernels/comm/xgmi_keepalive.hpp"
#include "xenithium/kernels/gemm/pf_dense.hpp"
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
                const k::RowRange own = k::pair_split_owner_rows(ss[c], c, rows);
                for (int r = 0; r < rows; ++r) {
                  if (r >= own.lo && r < own.hi) continue;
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
          const k::RowRange own = k::pair_split_owner_rows(ss[c], c, rows);
          *own_rows = own.rows();
          return own.lo;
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
          const k::RowRange own = k::pair_split_owner_rows(ss[c], c, rows);
          const int lo = own.lo, hi = own.hi;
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
    if (nc == 8 && hi == 0) {
      int warm = 0;
      for (int c = 0; c < nc; ++c) {
        k::WireQuad own = wq;
        own.card = c;
        own.dma.n_max = kNMax;
        own.dma.hold = dma_hold[static_cast<size_t>(c)];
        own.dma.sent = dma_sent[static_cast<size_t>(c)];
        warm += k::prewarm_quad_ce(f.compute(static_cast<size_t>(c)), own);
      }
      expect(warm == nc, "test_mhc_mpk prewarm_quad_ce: " + std::to_string(warm) + " of 8 cards have the copy-engine path");
    }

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
        (H == 5120) ? std::vector<int>{1, 4, 8, 9, 12, 16, 24, 32, 48, 52, 64} : std::vector<int>{8, 12, 16, 32};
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
      const bool supported = k::oct_dma_mhc_post_pre_supported(&w0, s, rows, norm_d[0], true);
      // Eight cards from 52 rows: the fused call runs mhc_post_pre's own kernel, so every bit must be the same.
      const bool same_kernel = nc == 8 && H == 5120 && rows > 51;

      size_t split_diff = 0, blk_diff = 0, card_diff = 0, count_nz = 0;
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

        if (same_kernel) {
          for (int c = 0; c < nc; ++c) {
            auto &q = f.compute(static_cast<size_t>(c));
            q.memcpy(res_d[c], h_res.data(), h_res.size() * sizeof(uint16_t));
            q.memcpy(mix_d[c], h_mix0.data(), h_mix0.size() * sizeof(k::MhcMix));
            k::mhc_post_pre(q, s, rows, res_d[c], out_ref[c], k::MhcWeights{fn_d[hi][c], base_d[c], scale_d[c]}, sc[c],
                            norm_d[c], x_d[c], mix_d[c], call == 0 ? nullptr : mix_d[c]);
            std::vector<uint16_t> res1(got_res[c].size()), x1(got_x[c].size());
            std::vector<k::MhcMix> mix1(got_mix[c].size());
            q.memcpy(res1.data(), res_d[c], res1.size() * sizeof(uint16_t));
            q.memcpy(x1.data(), x_d[c], x1.size() * sizeof(uint16_t));
            q.memcpy(mix1.data(), mix_d[c], mix1.size() * sizeof(k::MhcMix));
            q.wait_and_throw();
            split_diff += (res1 != got_res[c]) + (x1 != got_x[c]) +
                          (std::memcmp(mix1.data(), got_mix[c].data(), mix1.size() * sizeof(k::MhcMix)) != 0);
          }
        }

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
                    "pair_reduce_mhc_post_pre %d cards, H=%d, rows=%d (%s), %d calls: sup=%d split=%zu blk=%zu cards=%zu cnt=%zu dp=%.2e dc=%.2e res(%s) x(%s)%s",
                    nc, H, rows, rows <= 8 ? "SMALL" : "WIDE", kCalls, supported ? 1 : 0, split_diff, blk_diff, card_diff,
                    count_nz,
                    dp, dc, cres.text().c_str(), cx.text().c_str(), e ? " TIMEOUT" : "");
      // Four cards above 32 rows: a step asks for the fused call only if kWideRsMaxTokens allows it. The call must work.
      expect((supported || (nc == 4 && rows > 32)) && split_diff == 0 && blk_diff == 0 && card_diff == 0 && count_nz == 0 && dp <= 1e-5 && dc <= 1e-5 && cres.ok() &&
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
  // The default wire is fp32 in the socket and bf16 between the sockets, so the host has the exact bits.
  const bool exact = !xenithium::util::env_is_one("XEN_WIRE_HOP1_BF16") && !xenithium::util::env_is_one("XEN_WIRE_HOP3_INT8") &&
                     xenithium::util::env_unless_zero("XEN_WIRE_HOP3_BF16");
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
    size_t differ = 0, over = 0, inexact = 0;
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
            const volatile float lo = h[4 * k0][at] + h[4 * k0 + 1][at], hi = h[4 * k0 + 2][at] + h[4 * k0 + 3][at];
            s[k0] = lo + hi;
          }
        };
        for (int e = 0; e < kTokenWidth; ++e) sums(e), top[0] = std::max(top[0], std::fabs(s[0])), top[1] = std::max(top[1], std::fabs(s[1]));
        const float lim = (top[0] + top[1]) / 100.f;
        for (int e = 0; e < kTokenWidth; ++e) {
          sums(e);
          const size_t at = static_cast<size_t>(tok) * kTokenWidth + e;
          over += !(std::fabs(k::bf16_value(got[0][at]) - (s[0] + s[1])) <= lim);
          inexact += exact && got[0][at] != bits(bf16(static_cast<float>(bf16(s[0])) + static_cast<float>(bf16(s[1]))));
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
    expect(differ == 0 && over == 0 && inexact == 0 && e == 0,
           "pair_reduce folded eight cards, n " + std::to_string(kN) + ", " + std::to_string(sh.rows) + " rows (" +
               std::to_string(active_tok) + " tokens), " + std::to_string(kCalls) +
               " calls: every card equal, " + (exact ? "every bit == host" : "near the fp32 sum") +
               (differ ? " (cards disagree in " + std::to_string(differ) + ")" : "") +
               (over ? " (" + std::to_string(over) + " over the bound)" : "") +
               (inexact ? " (" + std::to_string(inexact) + " words != host)" : "") + (e ? " TIMEOUT" : ""));
  }
  f.drain();
  for (const auto &hnd : ipc) (void)zeMemPutIpcHandle(f.ze_context(), hnd);
  for (void *p : mem) f.release(p);
}

// Fused eight-card sums as a 2,017-row prompt submits them (fold 8, 1,024 then 993 tokens, four sums a layer, 40 layers),
// timed by hop: [WIREHOP] lines on stderr, four for each layer. Opt-in (--shader-hop-profile). Shader ring only: no
// same-socket copy-engine command runs, not even the prewarm. ring (--prefill-ring-test): three runs back to back.
static void test_shader_hop_profile(const xenithium::l0::Loader &loader, bool ring = false) {
  constexpr int kC = 8, kH = 5120, kFold = 8, kN = kH * kFold, kCap = k::kPairRows * kFold, kCalls = 160;
  constexpr int kTokens[2] = {1024, 993};
  constexpr size_t kElems = static_cast<size_t>(kCap) * kH, kResElems = 4 * kElems;
  xenithium::Fabric f(loader, {0, 1, 2, 3, 4, 5, 6, 7}, true);
  k::mhc_cache_set(true);
  k::MhcShape s;
  s.hidden = kH, s.rows_cap = kCap, s.eps = 1e-6f, s.norm_eps = 1e-20f, s.lag_pre = true;

  std::mt19937 rng(2317);
  std::normal_distribution<float> nd(0.f, 1.f);
  std::vector<float> h(kElems), base(k::kMhcMixes), norm(kH);
  std::vector<bf16> h_res(kResElems), fn(static_cast<size_t>(k::kMhcMixes) * 4 * kH);
  const float scale[3] = {0.06f, 0.045f, 0.09f};
  for (auto &v : h_res) v = nd(rng);
  for (auto &v : fn) v = nd(rng) * 0.03f;
  for (auto &v : base) v = nd(rng);
  for (auto &v : norm) v = 1.f + 0.2f * nd(rng);

  struct Card {
    float *part, *norm;
    bf16 *out, *res, *x;
    k::MhcMix *mix;
    k::MhcWeights weights;
    k::MhcScratch scratch;
    k::PairWire wire;
  } cards[kC];
  std::vector<void *> mem;
  k::WireQuad quad;
  quad.cards = kC, quad.dma.n_max = kN, quad.dma.token_width = kH;
  for (int c = 0; c < kC; ++c) {
    auto &q = f.compute(c);
    const auto zeroed = [&](size_t bytes) {
      mem.push_back(f.alloc(c, bytes));
      q.memset(mem.back(), 0, bytes).wait();
      return mem.back();
    };
    const auto upload = [&](const void *src, size_t bytes, size_t alloc_bytes = 0) {
      void *p = zeroed(std::max(bytes, alloc_bytes));
      q.memcpy(p, src, bytes).wait();
      return p;
    };
    Card &b = cards[c];
    for (auto &v : h) v = nd(rng);
    b.part = static_cast<float *>(upload(h.data(), kElems * sizeof(float)));
    b.norm = static_cast<float *>(upload(norm.data(), kH * sizeof(float)));
    b.out = static_cast<bf16 *>(zeroed(kElems * sizeof(bf16)));
    b.res = static_cast<bf16 *>(upload(h_res.data(), kResElems * sizeof(bf16)));
    b.x = static_cast<bf16 *>(zeroed(kElems * sizeof(bf16)));
    b.mix = static_cast<k::MhcMix *>(zeroed(kCap * sizeof(k::MhcMix)));
    // 16 MiB, like the model's weight blocks: mhc packs the weights of a smaller allocation again on every call.
    b.weights = {static_cast<bf16 *>(upload(fn.data(), fn.size() * sizeof(bf16), size_t(16) << 20)),
                 static_cast<float *>(upload(base.data(), base.size() * sizeof(float))),
                 static_cast<float *>(upload(scale, sizeof scale))};
    b.scratch.part = static_cast<float *>(zeroed(k::mhc_part_floats(s) * sizeof(float)));
    b.scratch.count = static_cast<uint32_t *>(zeroed(k::mhc_count_words(s) * sizeof(uint32_t)));
    b.wire.error = static_cast<uint32_t *>(zeroed(4096));
    b.wire.wait_cycles = 2800000000ull;
    b.wire.quad.dma.hold = static_cast<float *>(zeroed(static_cast<size_t>(k::kPairRows) * kN * sizeof(float)));
    b.wire.quad.dma.sent = static_cast<uint32_t *>(zeroed(k::kOctDmaFlagBytes));
    const size_t inbox_bytes = k::pair_wire_words(kN, kC) * sizeof(uint32_t);
    quad.inbox[c] = static_cast<uint32_t *>(zeroed(inbox_bytes));
    for (int o = c & ~3; o < (c & ~3) + 4; ++o)
      if (o != c && zeContextMakeMemoryResident(f.ze_context(), f.ze_device(o), quad.inbox[c], inbox_bytes) != ZE_RESULT_SUCCESS)
        throw std::runtime_error("test_shader_hop_profile: zeContextMakeMemoryResident failed");
    k::pair_wire_init(q, kN, quad.inbox[c], kC).wait();
    quad.dma.buf[c] = static_cast<float *>(zeroed(k::oct_dma_buf_elems(kN) * sizeof(float)));
    quad.dma.flags[c] = static_cast<uint32_t *>(f.alloc_host(c, k::kOctDmaFlagBytes));
    std::memset(quad.dma.flags[c], 0, k::kOctDmaFlagBytes);
    mem.push_back(quad.dma.flags[c]);
  }
  bool fused = true;
  for (int c = 0; c < kC; ++c) {
    k::PairWire &w = cards[c].wire;
    auto *hold = w.quad.dma.hold;
    auto *sent = w.quad.dma.sent;
    w.quad = quad, w.quad.card = c, w.quad.dma.hold = hold, w.quad.dma.sent = sent;
    for (const int t : kTokens) {
      w.quad.dma.live_tokens = t;
      fused = fused && k::oct_dma_mhc_post_pre_supported(&w, s, (t + kFold - 1) / kFold, cards[c].norm);
    }
  }
  expect(fused, "shader hop profile set-up: fused eight-card sums supported");
  if (!fused) return;

  // Hop 3 is slow while the link between the CPUs is narrow (xgmi_keepalive.hpp). On a host that fixes the link's width the
  // runs without host reads are fast too. The others compare the paces of the reads, 1,000 being no pause at all.
  constexpr double kPace = k::XgmiKeepalive::kPaceGbps;
  struct Run {
    bool drain;
    double pace_gbps;  // 0: no host reads
  };
  std::vector<Run> runs{{false, 0.0}, {true, 0.0}, {true, 1.5}, {true, kPace},
                        {true, 6.0}, {true, 1000.0}, {false, kPace}, {true, 0.0}};
  if (ring) runs.assign(3, {false, 0.0});
  for (const auto [drain, pace] : runs) {
    char reads_name[64] = "";
    if (pace > 0.0) std::snprintf(reads_name, sizeof reads_name, ", host reads at %.1f GB/s each way", pace);
    const std::string name = "shader ring, fold 8, 160 fused sums, " +
                             std::string(drain ? "queues emptied every 4 sums" : "back to back") + reads_name;
    std::this_thread::sleep_for(std::chrono::seconds(1));  // start cool, and let the last [WIREHOP] lines out
    std::printf("[RUN] %s\n", name.c_str());
    std::optional<k::XgmiKeepalive> reads;
    if (pace > 0.0) expect(reads.emplace(pace).ready(), "host reads: threads and memory on both sockets");
    for (int c = 0; c < kC; ++c) {
      const Card &b = cards[c];
      k::mhc_pre(f.compute(c), s, kCap, b.res, b.weights, b.scratch, b.norm, b.x, b.mix);
    }
    f.drain();
    if (reads) reads->start();
    const auto start = std::chrono::steady_clock::now();
    const auto submit = [&](int c, int lo, int hi) {
      const Card &b = cards[c];
      for (int call = lo; call < hi; ++call) {
        const int tokens = kTokens[call & 1];
        k::PairWire w = b.wire;
        w.quad.dma.live_tokens = tokens;
        k::pair_reduce_mhc_post_pre(f.compute(c), (tokens + kFold - 1) / kFold, kN, b.part, w, call & 1, b.out, s, b.res,
                                    b.weights, b.scratch, b.norm, b.x, b.mix, b.mix);
      }
    };
    const int step = drain ? 4 : kCalls;
    for (int lo = 0; lo < kCalls; lo += step) {
      {
        std::vector<std::jthread> threads;
        for (int c = 0; c < kC; ++c) threads.emplace_back([&, c] { submit(c, lo, lo + step); });
      }
      f.drain();
    }
    const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count();
    std::printf("[TIME] %s: %.2f us per token (sum and mHC)\n", name.c_str(), us / (kCalls / 2 * (kTokens[0] + kTokens[1])));
    if (reads) {
      reads->stop();
      std::printf("[READS] socket 1 to 0 %.1f GB/s, socket 0 to 1 %.1f GB/s, the link was narrow again %d times\n",
                  static_cast<double>(reads->bytes_to(0)) * 1e-3 / us, static_cast<double>(reads->bytes_to(1)) * 1e-3 / us,
                  reads->narrowed());
      reads.reset();
    }

    size_t differ = 0, not_finite = 0;
    int timeouts = 0;
    std::vector<uint16_t> want(kElems), got(kElems);
    for (int c = 0; c < kC; ++c) {
      uint32_t e = 0;
      f.compute(c).memcpy(got.data(), cards[c].out, kElems * sizeof(bf16));
      f.compute(c).memcpy(&e, cards[c].wire.error, sizeof e).wait();
      timeouts += e != 0;
      if (c == 0) want = got;
      for (size_t i = 0; i < kElems; ++i) {
        differ += got[i] != want[i];
        not_finite += (got[i] & 0x7f80u) == 0x7f80u;
      }
    }
    expect(differ == 0 && not_finite == 0 && timeouts == 0,
           name + ": every card equal (" + std::to_string(differ) + " words differ, " + std::to_string(not_finite) +
               " not finite, " + std::to_string(timeouts) + " cards timed out)");
  }
  for (void *p : mem) f.release(p);
}

// Eight-card sums whose values change in every call, back to back as a prompt submits them (opt-in: --late-copy-test). The
// other ring tests send equal values in each call, so they cannot see a peer that reads the rows of an earlier call: hop 3's
// flag is in host memory, its data in VRAM. Call i adds 8 cards x (1 + i % 31), a whole number that BF16 holds exactly. Each
// card counts its wrong words on the card, with no host wait between the calls.
static void test_late_copy(const xenithium::l0::Loader &loader) {
  constexpr int kC = 8, kH = 5120, kFold = 8, kN = kH * kFold, kCalls = 640;
  constexpr size_t kElems = static_cast<size_t>(k::kPairRows) * kN;
  xenithium::Fabric f(loader, {0, 1, 2, 3, 4, 5, 6, 7}, false);
  std::vector<void *> mem;
  float *part[kC];
  bf16 *out[kC];
  uint32_t *wrong[kC];  // [kCalls]
  k::PairWire wire[kC];
  k::WireQuad quad;
  quad.cards = kC, quad.dma.n_max = kN, quad.dma.token_width = kH;
  for (int c = 0; c < kC; ++c) {
    auto &q = f.compute(c);
    const auto zeroed = [&](size_t bytes) {
      mem.push_back(f.alloc(c, bytes));
      q.memset(mem.back(), 0, bytes).wait();
      return mem.back();
    };
    part[c] = static_cast<float *>(zeroed(kElems * sizeof(float)));
    out[c] = static_cast<bf16 *>(zeroed(kElems * sizeof(bf16)));
    wrong[c] = static_cast<uint32_t *>(zeroed(kCalls * sizeof(uint32_t)));
    wire[c].error = static_cast<uint32_t *>(zeroed(4096));
    wire[c].wait_cycles = 2800000000ull;
    wire[c].quad.dma.hold = static_cast<float *>(zeroed(kElems * sizeof(float)));
    wire[c].quad.dma.sent = static_cast<uint32_t *>(zeroed(k::kOctDmaFlagBytes));
    const size_t inbox_bytes = k::pair_wire_words(kN, kC) * sizeof(uint32_t);
    quad.inbox[c] = static_cast<uint32_t *>(zeroed(inbox_bytes));
    for (int o = c & ~3; o < (c & ~3) + 4; ++o)
      if (o != c && zeContextMakeMemoryResident(f.ze_context(), f.ze_device(o), quad.inbox[c], inbox_bytes) != ZE_RESULT_SUCCESS)
        throw std::runtime_error("test_late_copy: zeContextMakeMemoryResident failed");
    k::pair_wire_init(q, kN, quad.inbox[c], kC).wait();
    quad.dma.buf[c] = static_cast<float *>(zeroed(k::oct_dma_buf_elems(kN) * sizeof(float)));
    quad.dma.flags[c] = static_cast<uint32_t *>(f.alloc_host(c, k::kOctDmaFlagBytes));
    std::memset(quad.dma.flags[c], 0, k::kOctDmaFlagBytes);
    mem.push_back(quad.dma.flags[c]);
  }
  for (int c = 0; c < kC; ++c) {
    auto *hold = wire[c].quad.dma.hold;
    auto *sent = wire[c].quad.dma.sent;
    wire[c].quad = quad, wire[c].quad.card = c, wire[c].quad.dma.hold = hold, wire[c].quad.dma.sent = sent;
  }
  for (const int tokens : {485, 1024}) {
    const int rows = (tokens + kFold - 1) / kFold;
    const size_t live = static_cast<size_t>(tokens) * kH;
    for (int c = 0; c < kC; ++c) f.compute(c).memset(wrong[c], 0, kCalls * sizeof(uint32_t)).wait();
    {
      std::vector<std::jthread> threads;
      for (int c = 0; c < kC; ++c)
        threads.emplace_back([&, c] {
          auto &q = f.compute(c);
          for (int call = 0; call < kCalls; ++call) {
            const float value = static_cast<float>(1 + call % 31), sum = value * kC;
            float *p = part[c];
            const bf16 *o = out[c];
            uint32_t *count = wrong[c] + call;
            q.parallel_for(sycl::range<1>(live), [=](sycl::id<1> i) { p[i] = value; });
            k::PairWire w = wire[c];
            w.quad.dma.live_tokens = tokens;
            k::pair_reduce(q, rows, kN, p, &w, call & 1, out[c]);
            q.parallel_for(sycl::range<1>(live), [=](sycl::id<1> i) {
              if (static_cast<float>(o[i]) != sum)
                sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::device>(*count).fetch_add(1u);
            });
          }
        });
    }
    f.drain();
    size_t words = 0, calls = 0;
    int timeouts = 0;
    for (int c = 0; c < kC; ++c) {
      std::vector<uint32_t> n(kCalls);
      uint32_t e = 0;
      f.compute(c).memcpy(n.data(), wrong[c], kCalls * sizeof(uint32_t));
      f.compute(c).memcpy(&e, wire[c].error, sizeof e).wait();
      timeouts += e != 0;
      for (int i = 0; i < kCalls; ++i)
        if (n[i]) {
          if (++calls <= 8) std::printf("[LATE] card %d, call %d: %u wrong words\n", c, i, n[i]);
          words += n[i];
        }
    }
    expect(words == 0 && timeouts == 0, "eight-card sums with new values in each call, " + std::to_string(tokens) + " tokens, " +
                                            std::to_string(kCalls) + " calls: " + std::to_string(words) + " wrong words in " +
                                            std::to_string(calls) + " sums, " + std::to_string(timeouts) + " cards timed out");
  }
  for (void *p : mem) f.release(p);
}

// The BF16 attention gather against pair_reduce, on real dense launches (opt-in: --bf16-attn-gather-test). Every card
// has an int8 matrix [5,120][1,024] and bf16 rows of 1,024 values.
//   standard  pf_dense on every row, then pair_reduce at fold 8
//   gather    socket_row_scatter, pf_dense with each of the socket's four matrices on the card's own rows, then
//             pair_reduce_row_owner
// Both write the same bits on every card. The two sums take turns on one inbox with no host wait between them, as a
// prompt's attention and MoE sums do. Shader ring only: no same-socket copy-engine command runs, not even the prewarm.
// Then pair_reduce_row_owner_mhc against its two parts, bit for bit, and the time of every form.
static void test_attn_gather(const xenithium::l0::Loader &loader) {
  constexpr int kC = 8, kR = k::kWireCardsMax, kH = 5120, kO = 1024, kFold = 8, kN = kH * kFold;
  constexpr int kCap = k::kPairRows * kFold, kRowsMax = 4 * kCap, kTimed = 160;
  constexpr size_t kOutElems = static_cast<size_t>(kRowsMax) * kH, kSrcElems = static_cast<size_t>(kRowsMax) * kO;
  xenithium::Fabric f(loader, {0, 1, 2, 3, 4, 5, 6, 7}, false);

  std::mt19937 rng(1024);
  std::normal_distribution<float> nd(0.f, 1.f);
  std::vector<bf16> h_src[kC];
  std::vector<int8_t> h_codes[kC];  // packed
  std::vector<float> h_scale[kC];
  for (int c = 0; c < kC; ++c) {
    h_src[c].resize(kSrcElems);
    for (auto &v : h_src[c]) v = nd(rng);
    std::vector<int8_t> codes(static_cast<size_t>(kH) * kO);
    for (auto &v : codes) v = static_cast<int8_t>(static_cast<int>(rng() % 255) - 127);
    h_codes[c].resize(k::dense_packed_elems(kH, kO));
    k::pack_dense_i8(codes.data(), kH, kO, h_codes[c].data());
    h_scale[c].resize(kH);
    for (auto &v : h_scale[c]) v = 0.001f * (1.f + static_cast<float>(rng() % 1000) / 1000.f);
  }

  struct Card {
    bf16 *src, *own_src, *want, *got;  // own_src: the scatter's output
    float *part, *own_part;            // the standard partial, and the four of the card's own rows
    k::DenseWeights ob[kR];            // the socket's matrices, by rank
    k::OwnerMail mail;
    k::PairWire wire;
  } cards[kC];
  std::vector<void *> mem;
  std::vector<ze_ipc_mem_handle_t> ipc;
  k::WireQuad quad;
  quad.cards = kC, quad.dma.n_max = kN, quad.dma.token_width = kH;
  std::array<uint32_t *, kC> scatter_inbox{};
  const size_t scatter_words = k::socket_row_scatter_words(kCap, kO);
  for (int c = 0; c < kC; ++c) {
    auto &q = f.compute(c);
    const auto zeroed = [&](size_t bytes) {
      mem.push_back(f.alloc(c, bytes));
      q.memset(mem.back(), 0, bytes).wait();
      return mem.back();
    };
    const auto upload = [&](const void *src, size_t bytes) {
      void *p = zeroed(bytes);
      q.memcpy(p, src, bytes).wait();
      return p;
    };
    const auto inbox = [&](size_t words) {  // as the model's: the socket's other cards may write it, and it is exported
      void *p = zeroed(words * sizeof(uint32_t));
      for (int o = c & ~3; o < (c & ~3) + kR; ++o)
        if (o != c && zeContextMakeMemoryResident(f.ze_context(), f.ze_device(o), p, words * sizeof(uint32_t)) != ZE_RESULT_SUCCESS)
          throw std::runtime_error("test_attn_gather: zeContextMakeMemoryResident failed");
      if (zeMemGetIpcHandle(f.ze_context(), p, &ipc.emplace_back()) != ZE_RESULT_SUCCESS)
        throw std::runtime_error("test_attn_gather: zeMemGetIpcHandle failed");
      return static_cast<uint32_t *>(p);
    };
    Card &b = cards[c];
    b.src = static_cast<bf16 *>(upload(h_src[c].data(), kSrcElems * sizeof(bf16)));
    b.own_src = static_cast<bf16 *>(zeroed(static_cast<size_t>(kCap) * kO * sizeof(bf16)));
    b.want = static_cast<bf16 *>(zeroed(kOutElems * sizeof(bf16)));
    b.got = static_cast<bf16 *>(zeroed(kOutElems * sizeof(bf16)));
    b.part = static_cast<float *>(zeroed(static_cast<size_t>(kCap) * kH * sizeof(float)));
    b.own_part = static_cast<float *>(zeroed(static_cast<size_t>(kCap) * kH * sizeof(float)));
    for (int r = 0; r < kR; ++r) {
      const int o = (c & ~3) + r;
      k::DenseWeights &w = b.ob[r];
      w.kind = k::DenseKind::i8, w.n = kH, w.k = kO;
      w.w = upload(h_codes[o].data(), h_codes[o].size());
      w.scale = static_cast<const float *>(upload(h_scale[o].data(), kH * sizeof(float)));
    }
    b.wire.error = static_cast<uint32_t *>(zeroed(4096));
    b.wire.wait_cycles = 2800000000ull;
    b.wire.quad.dma.hold = static_cast<float *>(zeroed(static_cast<size_t>(k::kPairRows) * kN * sizeof(float)));
    b.wire.quad.dma.sent = static_cast<uint32_t *>(zeroed(k::kOctDmaFlagBytes));
    scatter_inbox[c] = inbox(scatter_words);
    k::owner_mail_init(q, scatter_inbox[c], scatter_words).wait();
    quad.inbox[c] = inbox(k::pair_wire_words(kN, kC));
    k::pair_wire_init(q, kN, quad.inbox[c], kC).wait();
    quad.dma.buf[c] = static_cast<float *>(zeroed(k::oct_dma_buf_elems(kN) * sizeof(float)));
    quad.dma.flags[c] = static_cast<uint32_t *>(f.alloc_host(c, k::kOctDmaFlagBytes));
    std::memset(quad.dma.flags[c], 0, k::kOctDmaFlagBytes);
    mem.push_back(quad.dma.flags[c]);
  }
  for (int c = 0; c < kC; ++c) {
    Card &b = cards[c];
    auto *hold = b.wire.quad.dma.hold;
    auto *sent = b.wire.quad.dma.sent;
    b.wire.quad = quad, b.wire.quad.card = c, b.wire.quad.dma.hold = hold, b.wire.quad.dma.sent = sent;
    b.mail.card = c & 3;
    for (int r = 0; r < kR; ++r) b.mail.inbox[r] = scatter_inbox[(c & ~3) + r];
    void *line = f.alloc(c, 64);  // map the other socket's DMA buffer while the queues are idle
    f.compute(c).memcpy(line, quad.dma.buf[c ^ 4], 64).wait();
    f.compute(c).memcpy(quad.dma.buf[c ^ 4], line, 64).wait();
    f.release(line);
  }

  // The launches of one card for rows [r0, r0 + rows), at most one fold-8 call. dense = false: the wire alone.
  const auto wire_of = [&](int c, int rows) {
    k::PairWire w = cards[c].wire;
    w.quad.dma.live_tokens = rows;
    return w;
  };
  const auto standard = [&](int c, int r0, int rows, int parity, bool dense) {
    const Card &b = cards[c];
    auto &q = f.compute(c);
    if (dense) k::pf_dense(q, rows, b.ob[c & 3], b.src + static_cast<size_t>(r0) * kO, kO, k::PfOut{b.part, nullptr, kH});
    const k::PairWire w = wire_of(c, rows);
    k::pair_reduce(q, (rows + kFold - 1) / kFold, kN, b.part, &w, parity, b.want + static_cast<size_t>(r0) * kH);
  };
  const auto own_rows = [&](int c, int r0, int rows, int mail_parity, bool dense) {
    const Card &b = cards[c];
    auto &q = f.compute(c);
    const size_t own = static_cast<size_t>((rows + kR - 1) / kR);
    k::socket_row_scatter(q, rows, kO, b.src + static_cast<size_t>(r0) * kO, b.mail, mail_parity, b.wire.error, b.wire.wait_cycles, b.own_src);
    for (int r = 0; dense && r < kR; ++r)
      k::pf_dense(q, static_cast<int>(own), b.ob[r], b.own_src + r * own * kO, kO, k::PfOut{b.own_part + r * own * kH, nullptr, kH});
  };
  const auto row_sum = [&](int c, int r0, int rows, int parity, bf16 *out) {
    k::pair_reduce_row_owner(f.compute(c), (rows + kFold - 1) / kFold, kN, cards[c].own_part, wire_of(c, rows), parity, out + static_cast<size_t>(r0) * kH);
  };
  const auto gather = [&](int c, int r0, int rows, int mail_parity, int parity, bool dense) {
    own_rows(c, r0, rows, mail_parity, dense);
    row_sum(c, r0, rows, parity, cards[c].got);
  };
  const auto timeouts = [&] {
    int n = 0;
    for (int c = 0; c < kC; ++c) {
      uint32_t e = 0;
      f.compute(c).memcpy(&e, cards[c].wire.error, sizeof e).wait();
      n += e != 0;
    }
    return n;
  };

  int mail_parity = 0;
  std::vector<uint16_t> want(kOutElems), got(kOutElems), own_src(static_cast<size_t>(kCap) * kO);
  for (const int rows : {1024, 4096, 993, 897, 120, 1})  // a prompt's first and last CSA batches can have any row count
    for (const int first : {0, 1}) {  // the parity of the gather's sums
      std::printf("[RUN] BF16 attention gather, %d rows, parity %d\n", rows, first);
      for (int c = 0; c < kC; ++c)
        for (bf16 *p : {cards[c].want, cards[c].got}) f.compute(c).memset(p, 0, kOutElems * sizeof(bf16)).wait();
      int r0 = 0, n = 0;
      for (; r0 < rows; r0 += n) {
        n = std::min(rows - r0, kCap);
        for (int c = 0; c < kC; ++c) gather(c, r0, n, mail_parity, first, true), standard(c, r0, n, first ^ 1, true);
        mail_parity ^= 1;
      }
      f.drain();
      size_t moved = 0, differ = 0, empty = 0;
      const int last0 = r0 - n, own = (n + kR - 1) / kR;  // own_src holds the last call's rows
      for (int c = 0; c < kC; ++c) {
        auto &q = f.compute(c);
        q.memcpy(own_src.data(), cards[c].own_src, static_cast<size_t>(kR) * own * kO * sizeof(bf16));
        q.memcpy(want.data(), cards[c].want, static_cast<size_t>(rows) * kH * sizeof(bf16));
        q.memcpy(got.data(), cards[c].got, static_cast<size_t>(rows) * kH * sizeof(bf16)).wait();
        for (int r = 0; r < kR; ++r)
          for (int i = 0; i < own; ++i) {
            const int row = (c & 3) * own + i;
            for (int e = 0; e < kO; ++e) {
              const uint16_t sent = row < n ? bits(h_src[(c & ~3) + r][static_cast<size_t>(last0 + row) * kO + e]) : 0;
              moved += own_src[(static_cast<size_t>(r) * own + i) * kO + e] != sent;
            }
          }
        for (size_t i = 0; i < static_cast<size_t>(rows) * kH; ++i) differ += got[i] != want[i], empty += (want[i] & 0x7fffu) == 0;
      }
      const int late = timeouts();
      const std::string name = "BF16 attention gather, " + std::to_string(rows) + " rows, parity " + std::to_string(first);
      expect(moved == 0, name + ": every card holds its rows of the socket's four sources (" + std::to_string(moved) + " words differ)");
      expect(differ == 0 && empty < static_cast<size_t>(rows) * kH / 10 && late == 0,
             name + ": every word on eight cards == pair_reduce (" + std::to_string(differ) + " words differ, " + std::to_string(empty) +
                 " zero, " + std::to_string(late) + " cards timed out)");
      if (late) return;  // the mailboxes may hold words of a call that failed
    }

  // pair_reduce_row_owner_mhc against pair_reduce_row_owner and one mhc_post_pre over all rows, both from res0 and mix0.
  // Side 0 is the two launches, side 1 the fused call.
  struct Mixer {
    bf16 *res0, *res[2], *x[2];
    k::MhcMix *mix0, *mix[2];
    float *norm;
    k::MhcWeights w;
    k::MhcScratch sc;
  } mixers[kC];
  k::MhcShape shape;
  shape.hidden = kH, shape.rows_cap = kRowsMax, shape.eps = 1e-6f, shape.norm_eps = 1e-20f, shape.lag_pre = true;
  const size_t kResElems = kOutElems * k::kMhcStreams;
  {
    std::vector<bf16> h_fn(static_cast<size_t>(k::kMhcMixes) * k::kMhcStreams * kH), h_res(kResElems);
    for (auto &v : h_fn) v = 0.03f * nd(rng);
    std::vector<bf16> some(1000003);  // a prime: no two rows are the same
    for (auto &v : some) v = nd(rng);
    for (size_t i = 0; i < kResElems; ++i) h_res[i] = some[i % some.size()];
    std::vector<float> h_base(k::kMhcMixes), h_scale{0.06f, 0.045f, 0.09f}, h_norm(kH);
    for (auto &v : h_base) v = nd(rng);
    for (auto &v : h_norm) v = 1.f + 0.2f * nd(rng);
    for (int c = 0; c < kC; ++c) {
      auto &q = f.compute(c);
      const auto room = [&](size_t bytes) {
        mem.push_back(f.alloc(c, bytes));
        q.memset(mem.back(), 0, bytes).wait();
        return mem.back();
      };
      const auto upload = [&](const auto &v) {
        void *p = room(v.size() * sizeof(v[0]));
        q.memcpy(p, v.data(), v.size() * sizeof(v[0])).wait();
        return p;
      };
      Mixer &m = mixers[c];
      m.res0 = static_cast<bf16 *>(upload(h_res));
      m.mix0 = static_cast<k::MhcMix *>(room(kRowsMax * sizeof(k::MhcMix)));
      for (int side = 0; side < 2; ++side) {
        m.res[side] = static_cast<bf16 *>(room(kResElems * sizeof(bf16)));
        m.x[side] = static_cast<bf16 *>(room(kOutElems * sizeof(bf16)));
        m.mix[side] = static_cast<k::MhcMix *>(room(kRowsMax * sizeof(k::MhcMix)));
      }
      m.norm = static_cast<float *>(upload(h_norm));
      m.w = k::MhcWeights{static_cast<const bf16 *>(upload(h_fn)), static_cast<const float *>(upload(h_base)), static_cast<const float *>(upload(h_scale))};
      m.sc.part = static_cast<float *>(room(k::mhc_part_floats(shape) * sizeof(float)));
      m.sc.count = static_cast<uint32_t *>(room(k::mhc_count_words(shape) * sizeof(uint32_t)));
      k::mhc_pre(q, shape, kRowsMax, m.res0, m.w, m.sc, m.norm, m.x[0], m.mix0);
      q.wait_and_throw();
    }
  }
  const auto fused_sum = [&](int c, int r0, int rows, int parity) {
    const Card &b = cards[c];
    const Mixer &m = mixers[c];
    const size_t at = static_cast<size_t>(r0) * kH;
    k::pair_reduce_row_owner_mhc(f.compute(c), (rows + kFold - 1) / kFold, kN, b.own_part, wire_of(c, rows), parity, b.got + at, shape,
                                 m.res[1] + at * k::kMhcStreams, m.w, m.sc, m.norm, m.x[1] + at, m.mix[1] + r0, m.mix[1] + r0);
  };
  const auto mix_all = [&](int c, int rows) {
    const Mixer &m = mixers[c];
    k::mhc_post_pre(f.compute(c), shape, rows, m.res[0], cards[c].want, m.w, m.sc, m.norm, m.x[0], m.mix[0], m.mix[0]);
  };
  for (const int rows : {1024, 4096, 993, 120, 1054})  // 1054: a last call of 30 rows, two of them padded to 32
    for (const int first : {0, 1}) {
      std::printf("[RUN] pair_reduce_row_owner_mhc, %d rows, parity %d\n", rows, first ^ 1);
      for (int c = 0; c < kC; ++c) {
        const Mixer &m = mixers[c];
        for (int side = 0; side < 2; ++side) {
          f.compute(c).memcpy(m.res[side], m.res0, kResElems * sizeof(bf16));
          f.compute(c).memcpy(m.mix[side], m.mix0, kRowsMax * sizeof(k::MhcMix));
          f.compute(c).memset(m.x[side], 0, kOutElems * sizeof(bf16));
        }
      }
      f.drain();
      for (int r0 = 0, n = 0; r0 < rows; r0 += n) {
        n = std::min(rows - r0, kCap);
        for (int c = 0; c < kC; ++c) own_rows(c, r0, n, mail_parity, true), row_sum(c, r0, n, first, cards[c].want), fused_sum(c, r0, n, first ^ 1);
        mail_parity ^= 1;
      }
      for (int c = 0; c < kC; ++c) mix_all(c, rows);
      f.drain();
      size_t block = 0, res = 0, x = 0, mix = 0;  // cards with a difference
      std::vector<uint8_t> a, b;
      for (int c = 0; c < kC; ++c) {
        const auto differs = [&](const void *p, const void *r, size_t bytes) {
          a.resize(bytes), b.resize(bytes);
          f.compute(c).memcpy(a.data(), p, bytes);
          f.compute(c).memcpy(b.data(), r, bytes).wait();
          return a != b;
        };
        const Mixer &m = mixers[c];
        const size_t row_bytes = static_cast<size_t>(rows) * kH * sizeof(bf16);
        block += differs(cards[c].want, cards[c].got, row_bytes);
        res += differs(m.res[0], m.res[1], k::kMhcStreams * row_bytes);
        x += differs(m.x[0], m.x[1], row_bytes);
        mix += differs(m.mix[0], m.mix[1], static_cast<size_t>(rows) * sizeof(k::MhcMix));
      }
      const int late = timeouts();
      expect(block + res + x + mix == 0 && late == 0,
             "pair_reduce_row_owner_mhc, " + std::to_string(rows) + " rows, parity " + std::to_string(first ^ 1) +
                 ": every bit == pair_reduce_row_owner + mhc_post_pre (cards that differ: block " + std::to_string(block) + ", res " +
                 std::to_string(res) + ", x " + std::to_string(x) + ", mix " + std::to_string(mix) + ", timed out " + std::to_string(late) + ")");
      if (late) return;
    }

  // The wire alone, on the partials left above: the dense work is the same for all. The last two forms add the mixer.
  for (int round = 1; round <= 2; ++round)
    for (const int form : {0, 1, 2, 3}) {
      constexpr const char *kForms[] = {"standard pair_reduce", "scatter + pair_reduce_row_owner",
                                        "scatter + pair_reduce_row_owner + mhc_post_pre", "scatter + pair_reduce_row_owner_mhc"};
      const auto start = std::chrono::steady_clock::now();
      {
        std::vector<std::jthread> threads;
        for (int c = 0; c < kC; ++c)
          threads.emplace_back([&, c] {
            for (int i = 0; i < kTimed; ++i) {
              if (form == 0) {
                standard(c, 0, kCap, i & 1, false);
                continue;
              }
              own_rows(c, 0, kCap, i & 1, false);
              if (form == 3) fused_sum(c, 0, kCap, i & 1);
              else row_sum(c, 0, kCap, i & 1, cards[c].want);
              if (form == 2) mix_all(c, kCap);
            }
          });
      }
      f.drain();
      const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count();
      std::printf("[TIME] round %d, %s, %d calls of %d rows: %.2f us per token\n", round,
                  kForms[form], kTimed, kCap, us / kTimed / kCap);
    }
  const int late = timeouts();
  expect(late == 0, "BF16 attention gather, timed calls: " + std::to_string(late) + " cards timed out");
  for (const auto &h : ipc) (void)zeMemPutIpcHandle(f.ze_context(), h);
  for (void *p : mem) f.release(p);
}

// One launch of the bandwidth probe: each item stores `slots` messages of W words to one card, or in turn to three.
template <int W, bool Stream>
struct BwStoreK {
  uint32_t *to0, *to1, *to2;  // this sender's region on each receiver, to1 and to2 null with one receiver
  int slots;
  size_t stride;  // words between messages
  uint32_t seed;

  void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
    namespace esimd = sycl::ext::intel::esimd;
    constexpr auto kL1 = Stream ? esimd::cache_hint::streaming : esimd::cache_hint::uncached;
    constexpr auto props = esimd::properties{esimd::cache_hint_L1<kL1>, esimd::cache_hint_L2<esimd::cache_hint::uncached>,
                                             esimd::alignment<64>};
    const int first = static_cast<int>(it.get_global_id(0)) * slots;
    for (int s = first; s < first + slots; ++s) {
      const esimd::simd<uint32_t, W> words(seed + static_cast<uint32_t>(s) * static_cast<uint32_t>(W), 1u);
      const size_t at = static_cast<size_t>(s) * stride;
      esimd::block_store<uint32_t, W>(to0 + at, words, props);
      if (to1 != nullptr) {
        esimd::block_store<uint32_t, W>(to1 + at, words, props);
        esimd::block_store<uint32_t, W>(to2 + at, words, props);
      }
    }
  }
};

// The rate of writes between the cards of socket 0 (opt-in: --same-socket-bw-probe). The fabric holds cards 0-3 only, so
// nothing crosses the sockets. Shader stores by default. With copy_engine the same links on the copy engines, last: a
// ring with same-socket copies on all four cards has rebooted the host (PCI SERR).
// Round 0 checks every word that arrives. Rounds 1-3 are for the rates, from the host's clock.
static void test_same_socket_bw(const xenithium::l0::Loader &loader, bool copy_engine) {
  constexpr int kC = 4, kRounds = 4;
  constexpr size_t kBoxWords = size_t(4) << 20, kRegion = kBoxWords / kC, kRunBytes = size_t(512) << 20;
  using Links = std::array<std::array<int, 3>, kC>;  // [card]: the cards it writes to, -1 for none
  constexpr Links kOneWay{{{1, -1, -1}, {-1, -1, -1}, {-1, -1, -1}, {-1, -1, -1}}};
  constexpr Links kPair{{{1, -1, -1}, {0, -1, -1}, {-1, -1, -1}, {-1, -1, -1}}};
  constexpr Links kTwoPairs{{{1, -1, -1}, {0, -1, -1}, {3, -1, -1}, {2, -1, -1}}};
  constexpr Links kRing{{{1, -1, -1}, {2, -1, -1}, {3, -1, -1}, {0, -1, -1}}};
  constexpr Links kFanOut{{{3, 2, 1}, {-1, -1, -1}, {-1, -1, -1}, {-1, -1, -1}}};
  constexpr Links kFanIn{{{-1, -1, -1}, {0, -1, -1}, {0, -1, -1}, {0, -1, -1}}};
  constexpr Links kAll{{{3, 2, 1}, {2, 3, 0}, {1, 0, 3}, {0, 1, 2}}};  // hop 1's order: card ^ 3, ^ 2, ^ 1
  constexpr Links kRotated{{{1, 2, 3}, {2, 3, 0}, {3, 0, 1}, {0, 1, 2}}};  // card + 1, + 2, + 3
  constexpr Links kTwoSenders{{{3, 2, 1}, {2, 3, 0}, {-1, -1, -1}, {-1, -1, -1}}};

  xenithium::Fabric f(loader, {0, 1, 2, 3}, false);
  uint32_t *box[kC];
  for (int c = 0; c < kC; ++c) box[c] = static_cast<uint32_t *>(f.alloc_mailbox(c, kBoxWords * 4));
  std::vector<uint32_t> host(kBoxWords);
  const auto seed = [](int card) { return static_cast<uint32_t>(card + 1) << 24; };

  // send(card) writes `bytes` and returns when the card's queue is empty. The cards start together.
  const auto run = [&](int round, const char *name, const Links &links, const auto &bytes, const auto &send) {
    std::vector<int> senders;
    for (int c = 0; c < kC; ++c)
      if (links[c][0] >= 0) senders.push_back(c);
    std::array<double, kC> gbps{}, ms{};
    std::barrier<> start(static_cast<std::ptrdiff_t>(senders.size()));
    {
      std::vector<std::jthread> threads;
      for (const int c : senders)
        threads.emplace_back([&, c] {
          start.arrive_and_wait();
          const auto t0 = std::chrono::steady_clock::now();
          send(c);
          ms[c] = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
          gbps[c] = static_cast<double>(bytes(c)) * 1e-6 / ms[c];
        });
    }
    std::printf("[BW] round %d, %s: %.1f %.1f %.1f %.1f GB/s out of cards 0-3, the last card ended after %.0f ms\n",
                round, name, gbps[0], gbps[1], gbps[2], gbps[3], *std::max_element(ms.begin(), ms.end()));
  };
  const auto clear = [&] {
    for (int c = 0; c < kC; ++c) f.compute(c).memset(box[c], 0, kBoxWords * 4).wait();
  };
  // `count` messages of `words` words, `stride` apart, from each sender at first(card)
  const auto check = [&](const char *name, const Links &links, size_t words, size_t count, size_t stride, const auto &first) {
    size_t wrong = 0;
    for (int d = 0; d < kC; ++d) {
      f.compute(d).memcpy(host.data(), box[d], kBoxWords * 4).wait();
      for (int c = 0; c < kC; ++c) {
        if (std::find(links[c].begin(), links[c].end(), d) == links[c].end()) continue;
        for (size_t m = 0; m < count; ++m)
          for (size_t w = 0; w < words; ++w)
            wrong += host[first(c) + m * stride + w] != seed(c) + static_cast<uint32_t>(m * words + w);
      }
    }
    expect(wrong == 0, std::string("same-socket probe, ") + name + ": " + std::to_string(wrong) + " words wrong");
  };

  struct Arm {
    const char *name;
    Links links;
    int bytes, items, slots;    // a message, the items of a launch, the messages of an item to each receiver
    size_t stride = 0;          // bytes between messages, the senders' messages in between. 0: a region for each sender
    bool stream = false, in_turn = false;  // L1 streaming hint, one launch for each receiver
  };
  const Arm arms[] = {
      // links: 512 B messages, 3.9 MB launches
      {"links, card 0 to 1", kOneWay, 512, 2560, 3},
      {"links, cards 0 and 1 both ways", kPair, 512, 2560, 3},
      {"links, pairs 0-1 and 2-3 both ways", kTwoPairs, 512, 2560, 3},
      {"links, ring 0-1-2-3-0", kRing, 512, 2560, 3},
      {"links, card 0 to 1, 2 and 3", kFanOut, 512, 2560, 1},
      {"links, cards 1, 2 and 3 to 0", kFanIn, 512, 2560, 3},
      // all four cards to their three peers
      {"hop1_rs before the packing: 512 B at 2 KB, 2560 items", kAll, 512, 2560, 1, 2048},
      {"add_ag_send before the packing: 256 B at 2 KB, 2560 items", kAll, 256, 2560, 1, 2048},
      {"packed 512 B, 2560 items", kAll, 512, 2560, 1},
      {"packed 256 B, 2560 items", kAll, 256, 2560, 2},
      {"packed 128 B, 2560 items", kAll, 128, 2560, 4},
      {"packed 64 B, 2560 items", kAll, 64, 2560, 8},
      {"packed 512 B, L1 streaming, 2560 items", kAll, 512, 2560, 1, 0, true},
      {"packed 512 B, 1280 items", kAll, 512, 1280, 2},
      {"packed 512 B, 320 items", kAll, 512, 320, 8},
      {"packed 512 B, 160 items", kAll, 512, 160, 16},
      {"packed 512 B, 80 items (hop1_rs)", kAll, 512, 80, 32},
      {"packed 512 B, 80 items, 2 MB launches (add_ag_send)", kAll, 512, 80, 16},
      {"packed 512 B, 40 items", kAll, 512, 40, 64},
      {"packed 512 B, 2560 items, one launch for each peer", kAll, 512, 2560, 1, 0, false, true},
      {"packed 512 B, 15 KB launches", kAll, 512, 10, 1},
      {"packed 512 B, 61 KB launches", kAll, 512, 40, 1},
      {"packed 512 B, 246 KB launches", kAll, 512, 160, 1},
      {"packed 512 B, 983 KB launches", kAll, 512, 640, 1},
      // L1 streaming: can all four cards have the fast rate together, or does one pair wait for the other?
      {"L1 streaming, card 0 to 1", kOneWay, 512, 2560, 3, 0, true},
      {"L1 streaming, cards 0 and 1 both ways", kPair, 512, 2560, 3, 0, true},
      {"L1 streaming, only cards 0 and 1 send, 2560 items", kTwoSenders, 512, 2560, 1, 0, true},
      {"L1 streaming, 640 items", kAll, 512, 640, 4, 0, true},
      {"L1 streaming, 320 items", kAll, 512, 320, 8, 0, true},
      {"L1 streaming, 160 items", kAll, 512, 160, 16, 0, true},
      {"L1 streaming, 80 items", kAll, 512, 80, 32, 0, true},
      {"L1 streaming, 2560 items, one launch for each peer", kAll, 512, 2560, 1, 0, true, true},
      {"L1 streaming, 80 items, one launch for each peer", kAll, 512, 80, 32, 0, true, true},
      {"L1 streaming, 2560 items, one launch for each peer, rotated", kRotated, 512, 2560, 1, 0, true, true},
      {"L1 streaming, 80 items, one launch for each peer, rotated", kRotated, 512, 80, 32, 0, true, true},
  };
  const auto store = [](sycl::queue &q, const Arm &a, uint32_t *to0, uint32_t *to1, uint32_t *to2, size_t stride, uint32_t first) {
    const sycl::nd_range<1> range(static_cast<size_t>(a.items), 10);  // hop 1's work-group
    const auto launch = [&]<int W, bool Stream>() {
      return q.parallel_for(range, BwStoreK<W, Stream>{to0, to1, to2, a.slots, stride, first});
    };
    if (a.stream) return launch.template operator()<128, true>();
    if (a.bytes == 512) return launch.template operator()<128, false>();
    if (a.bytes == 256) return launch.template operator()<64, false>();
    if (a.bytes == 128) return launch.template operator()<32, false>();
    return launch.template operator()<16, false>();
  };
  for (int round = 0; round < kRounds; ++round)
    for (const Arm &a : arms) {
      const size_t words = static_cast<size_t>(a.bytes) / 4, count = static_cast<size_t>(a.items) * a.slots;
      const size_t stride = a.stride ? a.stride / 4 : words;
      const auto first = [&](int c) { return static_cast<size_t>(c) * (a.stride ? words : kRegion); };
      const auto launch_bytes = [&](int c) { return count * a.bytes * (a.links[c][1] >= 0 ? 3 : 1); };
      const auto launches = [&](int c) { return std::min<size_t>(2000, kRunBytes / launch_bytes(c)); };
      if (round == 0) clear();
      double quarter_ms[kC][4] = {};  // a card's time at each quarter of its launches: two pairs in turn show here
      run(round, a.name, a.links, [&](int c) { return launches(c) * launch_bytes(c); }, [&](int c) {
        auto &q = f.compute(c);
        uint32_t *to[3];
        for (int i = 0; i < 3; ++i) to[i] = a.links[c][i] < 0 ? nullptr : box[a.links[c][i]] + first(c);
        const auto t0 = std::chrono::steady_clock::now();
        sycl::event quarter[4];
        for (size_t n = 0, all = launches(c); n < all; ++n) {
          sycl::event &last = quarter[n * 4 / all];
          if (!a.in_turn) last = store(q, a, to[0], to[1], to[2], stride, seed(c));
          else for (uint32_t *one : to) last = store(q, a, one, nullptr, nullptr, stride, seed(c));
        }
        for (int i = 0; a.stream && i < 4; ++i) {
          quarter[i].wait();
          quarter_ms[c][i] = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        }
        q.wait();
      });
      for (int c = 0; a.stream && c < kC; ++c)
        if (a.links[c][0] >= 0)
          std::printf("[BW]   card %d ended its quarters after %.0f %.0f %.0f %.0f ms\n", c, quarter_ms[c][0], quarter_ms[c][1],
                      quarter_ms[c][2], quarter_ms[c][3]);
      if (round == 0) check(a.name, a.links, words, count, stride, first);
    }

  if (copy_engine) {
    uint32_t *src[kC];
    for (int c = 0; c < kC; ++c) {
      src[c] = static_cast<uint32_t *>(f.alloc(c, kRegion * 4));
      std::iota(host.begin(), host.begin() + kRegion, seed(c));
      f.compute(c).memcpy(src[c], host.data(), kRegion * 4).wait();
      f.ready_for_peer_copies(c, box[c]);
    }
    const std::pair<const char *, Links> links[] = {{"card 0 to 1", kOneWay}, {"cards 0 and 1 both ways", kPair},
                                                    {"ring 0-1-2-3-0", kRing}, {"every card to its three peers", kAll}};
    for (int round = 0; round < kRounds; ++round)
      for (const auto &[label, to] : links)
        for (const size_t kib : {256, 1024, 4096}) {
          const std::string name = std::string("copy engine, ") + label + ", " + std::to_string(kib) + " KiB copies";
          const auto first = [&](int c) { return static_cast<size_t>(c) * kRegion; };
          if (round == 0) clear();
          std::printf("[RUN] %s\n", name.c_str());
          run(round, name.c_str(), to, [&](int) { return kRunBytes; }, [&, &to = to](int c) {
            std::vector<xenithium::l0::Queue::CopyOp> ops;
            for (size_t n = 0; n < kRunBytes / (kib << 10); ++n)
              ops.push_back({box[to[c][to[c][1] < 0 ? 0 : n % 3]] + first(c), src[c], kib << 10});
            f.copy(c).copy_batch(ops);
          });
          if (round == 0) check(name.c_str(), to, kib << 8, 1, 0, first);
        }
    for (uint32_t *p : src) f.release(p);
  }
  for (uint32_t *p : box) f.release(p);
}

// The split two-card sum with its rows divided by the cards' weights (PairSplit::rows). Which card finishes a row moves
// no bit: for every division, a pair of cards 89,600 : 48,000 either way round and one held at the least share (a
// quarter), each card's out must equal the halves' out on the same partials, on both cards, and the host's bf16(p0 + p1)
// (fp32 wire) or bf16(bf16(p0) + bf16(p1)) (bf16 wire). The three paths of the four-card test: pair_split_rows; the
// producers' form (send on a side queue, finish without the rows' wait, wait); the sum left with its owner (the other
// card's rows of out untouched), then the owners' share. recv and stage are allocated at the sizes the split gives.
static void test_pair_split_by_card(const xenithium::l0::Loader &loader) {
  namespace rt = xenithium::rt;
  constexpr int kC = 2, kRowsMax = 1040, kNMax = 2560, kCalls = 2, kSplits = 4;
  // the halves first (the reference), then the divisions by weight
  const rt::PairRows splits[kSplits] = {rt::PairRows{}, rt::PairRows{.weight = {89600, 48000}}, rt::PairRows{.weight = {48000, 89600}},
                                        rt::PairRows{.weight = {9, 1}}};
  xenithium::Fabric f(loader, {0, 1}, false);
  float *part[kC], *addp[kC], *adds[kC];
  bf16 *out[kC];
  uint32_t *err[kC];
  k::PairSplit sp[kSplits][kC];
  std::vector<void *> owned[kC];
  std::vector<sycl::queue> side;
  for (int c = 0; c < kC; ++c) side.emplace_back(f.card_context(c), f.device(c), xenithium::Fabric::queue_props(false));
  bool sized = true;
  for (int c = 0; c < kC; ++c) {
    auto &q = f.compute(c);
    auto alloc = [&](size_t bytes) {
      void *p = f.alloc(c, bytes);
      owned[c].push_back(p);
      return p;
    };
    part[c] = static_cast<float *>(alloc(size_t(kRowsMax) * kNMax * 4));
    addp[c] = static_cast<float *>(alloc(size_t(kRowsMax) * kNMax * 4));
    adds[c] = static_cast<float *>(alloc(size_t(kRowsMax) * 4));
    out[c] = static_cast<bf16 *>(alloc(size_t(kRowsMax) * kNMax * 2));
    err[c] = static_cast<uint32_t *>(alloc(4096));
    q.memset(err[c], 0, 64).wait();
    auto *tab = static_cast<uint32_t *>(alloc(k::kPairSplitSeqTabBytes));
    k::pair_split_seq_tab_init(q, tab).wait();
    for (int v = 0; v < kSplits; ++v) {
      k::PairSplit &s = sp[v][c];
      s.rows = splits[v];
      s.rows_max = kRowsMax, s.n_max = kNMax;
      const size_t recv = k::pair_split_recv_elems(kRowsMax, kNMax, kC, c, s.rows), stage = k::pair_split_stage_elems(kRowsMax, kNMax, kC, c, s.rows);
      // the halves hold the larger half on either card; any other division exactly the card's own / the peer's rows
      const size_t own_rows = s.rows.even() ? (kRowsMax + 1) / 2 : s.rows.most(c, kRowsMax), peer_rows = s.rows.even() ? own_rows : s.rows.most(1 - c, kRowsMax);
      sized = sized && recv == own_rows * kNMax && stage == peer_rows * kNMax && (s.rows.even() || own_rows + peer_rows == kRowsMax);
      s.recv = static_cast<float *>(alloc(recv * 4));
      s.stage = static_cast<bf16 *>(alloc(stage * 2));
      s.flags = static_cast<uint32_t *>(f.alloc_mailbox(c, k::kPairSplitFlagBytes));
      owned[c].push_back(s.flags);
      q.memset(s.flags, 0, k::kPairSplitFlagBytes).wait();
      s.error = err[c];
      s.seq_tab = tab;
    }
  }
  for (int v = 0; v < kSplits; ++v)
    for (int c = 0; c < kC; ++c) sp[v][c].peer_recv = sp[v][1 - c].recv, sp[v][c].peer_flags = sp[v][1 - c].flags;
  const k::RowRange least = k::pair_split_owner_rows(sp[3][1], 1, kRowsMax), b70 = k::pair_split_owner_rows(sp[1][0], 0, 4 * 256);
  expect(sized && least.rows() == kRowsMax / rt::kPairRowsLeastPart && b70.lo == 0 && b70.hi == 667 && k::pair_split_recv_elems(kRowsMax, kNMax) == size_t(kRowsMax / 2) * kNMax,
         "pair split by card: recv holds the card's most own rows and stage the peer's (the halves: the larger half on either card); 9 : 1 leaves card 1 a "
         "quarter; 89,600 : 48,000 gives card 0 667 of 1,024 rows");
  {
    k::PairSplit unlike[kC] = {sp[1][0], sp[0][1]}, four = sp[1][0];
    sycl::queue *qs[kC] = {&f.compute(0), &f.compute(1)};
    const float *pp[kC] = {part[0], part[1]};
    bf16 *oo[kC] = {out[0], out[1]};
    four.cards = k::kWireCardsMax;
    for (int d = 0; d < k::kWireCardsMax; ++d) four.recv_of[d] = four.recv, four.flags_of[d] = four.flags;
    bool refused_unlike = false, refused_four = false;
    try {
      k::pair_split_finish(qs, nullptr, 24, kNMax, pp, oo, unlike, 1);
    } catch (const std::invalid_argument &) {
      refused_unlike = true;
    }
    try {
      k::pair_split_send(*qs[0], nullptr, 0, 24, kNMax, part[0], four, 1);
    } catch (const std::invalid_argument &) {
      refused_four = true;
    }
    expect(refused_unlike && refused_four, "pair split by card: two cards that divide the rows differently are refused, and four cards with anything but equal quarters");
  }
  std::mt19937 rng(43);
  std::normal_distribution<float> nd(0.f, 1.f);
  uint32_t seq[kSplits] = {};
  struct Mode {
    bool b16, add;
    const char *name;
  };
  for (const Mode md : {Mode{false, false, "fp32"}, Mode{true, false, "bf16"}, Mode{false, true, "fp32 + add"}})
    for (const int n : {2560, 1152})
      for (const int rows : {24, 61, 256, 1031})
        for (const int path : {0, 1, 2}) {  // pair_split_rows; send + finish + wait; send + finish (owner) + share + wait
          if (md.b16 && n % 256) continue;  // the bf16 wire takes n % 256 == 0
          constexpr uint16_t kPoison = 0x7fc1;  // what the rows no copy may touch hold before an owner-only sum
          size_t off_host = 0, off_halves = 0, cards_differ = 0, touched = 0;
          for (int call = 0; call < kCalls; ++call) {
            std::vector<float> h[kC], ap(size_t(rows) * n), as(static_cast<size_t>(rows));
            for (int c = 0; c < kC; ++c) {
              h[c].resize(size_t(rows) * n);
              for (auto &v : h[c]) v = nd(rng) * (call + 1);
              f.compute(c).memcpy(part[c], h[c].data(), h[c].size() * 4).wait();
            }
            for (auto &v : ap) v = nd(rng);
            for (auto &v : as) v = nd(rng);
            for (int c = 0; c < kC; ++c) {  // the add term is the same on both cards (each card's own copy)
              f.compute(c).memcpy(addp[c], ap.data(), ap.size() * 4).wait();
              f.compute(c).memcpy(adds[c], as.data(), as.size() * 4).wait();
            }
            std::vector<uint16_t> halves;
            for (int v = 0; v < kSplits; ++v) {
              seq[v] = k::pair_split_next_seq(seq[v]);
              sycl::queue *qs[kC], *sd[kC];
              const float *pp[kC];
              bf16 *oo[kC];
              k::PairSplit ss[kC];
              k::PairSplitAdd ad[kC];
              for (int c = 0; c < kC; ++c) {
                qs[c] = &f.compute(c), sd[c] = &side[static_cast<size_t>(c)], pp[c] = part[c], oo[c] = out[c];
                ss[c] = sp[v][c], ss[c].bf16 = md.b16;
                ad[c] = k::PairSplitAdd{addp[c], adds[c]};
              }
              if (path == 0) {
                k::pair_split_rows(qs, rows, n, pp, oo, ss, seq[v], md.add ? ad : nullptr);
              } else if (path == 1) {
                for (int c = 0; c < kC; ++c) k::pair_split_send(*qs[c], sd[c], c, rows, n, pp[c], ss[c], seq[v]);
                k::pair_split_finish(qs, sd, rows, n, pp, oo, ss, seq[v], md.add ? ad : nullptr, k::SplitRows::deferred);
                for (int c = 0; c < kC; ++c) k::pair_split_wait(*qs[c], ss[c], seq[v]);
              } else {
                const std::vector<uint16_t> poison(size_t(rows) * n, kPoison);
                for (int c = 0; c < kC; ++c) f.compute(c).memcpy(out[c], poison.data(), poison.size() * 2).wait();
                for (int c = 0; c < kC; ++c) k::pair_split_send(*qs[c], sd[c], c, rows, n, pp[c], ss[c], seq[v]);
                k::pair_split_finish(qs, sd, rows, n, pp, oo, ss, seq[v], md.add ? ad : nullptr, k::SplitRows::owner);
                for (int c = 0; c < kC; ++c) {  // the owner's rows only: the peer's rows are still the poison
                  f.compute(c).wait_and_throw();
                  side[static_cast<size_t>(c)].wait_and_throw();
                  std::vector<uint16_t> now(poison.size());
                  f.compute(c).memcpy(now.data(), out[c], now.size() * 2).wait();
                  const k::RowRange own = k::pair_split_owner_rows(ss[c], c, rows);
                  for (int r = 0; r < rows; ++r) {
                    if (r >= own.lo && r < own.hi) continue;
                    for (int e = 0; e < n; ++e) touched += now[size_t(r) * n + e] != kPoison;
                  }
                }
                seq[v] = k::pair_split_next_seq(seq[v]);
                void *shared[kC] = {out[0], out[1]};
                const k::SplitShare sets[] = {{shared, size_t(n) * 2}};
                for (int c = 0; c < kC; ++c) k::pair_split_share(*qs[c], sd[c], c, rows, sets, ss[c], seq[v]);
                for (int c = 0; c < kC; ++c) k::pair_split_wait(*qs[c], ss[c], seq[v]);
              }
              std::vector<uint16_t> got[kC];
              for (int c = 0; c < kC; ++c) {
                f.compute(c).wait_and_throw();
                side[static_cast<size_t>(c)].wait_and_throw();
                got[c].resize(size_t(rows) * n);
                f.compute(c).memcpy(got[c].data(), out[c], got[c].size() * 2).wait();
              }
              if (v == 0) halves = got[0];
              for (size_t e = 0; e < got[0].size(); ++e) {
                cards_differ += got[0][e] != got[1][e];
                off_halves += got[0][e] != halves[e];
                if (md.add) continue;  // (the add term may be fused or not: only the halves' bits are the reference)
                const float a = md.b16 ? static_cast<float>(bf16(h[0][e])) : h[0][e], b = md.b16 ? static_cast<float>(bf16(h[1][e])) : h[1][e];
                off_host += bits(bf16(a + b)) != got[0][e];
              }
            }
          }
          uint32_t e[kC];
          for (int c = 0; c < kC; ++c) f.compute(c).memcpy(&e[c], err[c], 4).wait();
          static const char *const kPaths[] = {"pair_split_rows", "send + finish + wait, side queues", "send + finish (owner rows) + share + wait"};
          expect(off_host == 0 && off_halves == 0 && cards_differ == 0 && touched == 0 && e[0] == 0 && e[1] == 0,
                 std::string("pair split by card, ") + md.name + ", n " + std::to_string(n) + ", " + std::to_string(rows) + " rows, " + kPaths[path] + ", " +
                     std::to_string(kSplits) + " divisions x " + std::to_string(kCalls) + " calls: every division == the halves == the host, both cards alike" +
                     (off_host ? " (" + std::to_string(off_host) + " off the host)" : "") + (off_halves ? " (" + std::to_string(off_halves) + " off the halves)" : "") +
                     (cards_differ ? " (" + std::to_string(cards_differ) + " differ between the cards)" : "") +
                     (touched ? " (" + std::to_string(touched) + " words written outside an owner's rows)" : "") + (e[0] | e[1] ? " TIMEOUT" : ""));
        }
  for (int c = 0; c < kC; ++c) {
    f.compute(c).wait();
    for (void *p : owned[c]) f.release(p);
  }
}

int main(int argc, char **argv) {
  std::setvbuf(stdout, nullptr, _IOLBF, 0);  // a crash or a timeout keeps the last [RUN] line
  constexpr const char *kWireEnv[] = {"XEN_WIRE_HOP1_BF16", "XEN_WIRE_HOP3_INT8", "XEN_WIRE_HOP3_BF16", "XEN_WIRE_RS_HOP3_AG"};
  for (const char *name : kWireEnv) {
    const char *v = std::getenv(name);
    std::printf("[ENV] %s=%s\n", name, v ? v : "(unset)");
  }
  const auto loader = xenithium::l0::Loader::open();
  if (argc > 1) {
    const bool hops = std::strcmp(argv[1], "--shader-hop-profile") == 0, gather = std::strcmp(argv[1], "--bf16-attn-gather-test") == 0;
    const bool ring = std::strcmp(argv[1], "--prefill-ring-test") == 0, bw = std::strcmp(argv[1], "--same-socket-bw-probe") == 0;
    const bool copy_engine = bw && argc > 2 && std::strcmp(argv[2], "--copy-engine") == 0;
    const bool late = std::strcmp(argv[1], "--late-copy-test") == 0;
    if ((!hops && !gather && !ring && !bw && !late) || (argc > 2 && !copy_engine) || loader.size() < 8) {
      std::printf("usage: xenithium-test-wire [--shader-hop-profile | --prefill-ring-test | --bf16-attn-gather-test |\n"
                  "                            --late-copy-test |\n"
                  "                            --same-socket-bw-probe [--copy-engine]], the options need eight cards\n");
      return 2;
    }
    if (late) {
      test_late_copy(loader);
    } else if (bw) {
      test_same_socket_bw(loader, copy_engine);
    } else if (hops) {
      setenv("XEN_PF_PROFILE", "1", 1);
      test_shader_hop_profile(loader);
    } else if (ring) {
      setenv("XEN_PF_PROFILE", "1", 1);
      test_shader_hop_profile(loader, true);
      test_oct_prefill_folded(loader, 8), test_oct_prefill_folded(loader, 16);  // last: they prewarm the copy engines
    } else {
      for (const char *name : kWireEnv) unsetenv(name);  // the gather has the bits of the default wire: fp32 hop 1, bf16 hop 3
      test_attn_gather(loader);
    }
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
  test_pair_split_by_card(loader);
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
