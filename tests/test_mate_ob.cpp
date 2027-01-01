// The attention exchange by rows (deepseek41 CsaSet::mate_ob): a card runs its socket's four attn_output_b slices
// (int8, [5120][1024]) on a quarter of the rows in place of its own slice on all rows. That is lossless only if pf_dense
// (W8A8, one activation scale per row and 128-k group) gives a row the same fp32 bits in both calls, so every word is
// compared here, before any sum or rounding.
//   card 0:    1,024 rows vs 4 x 256, 128 vs 4 x 32 (the direct body), 500 vs 4 x 125, 36 vs 4 x 9 and 4 vs 4 x 1, for
//              four slices. pf_dense_slices (the four slices in one launch) vs four pf_dense calls
//   4 cards:   CsaSet::join_cards's whole matrices on each card, and kernels::socket_row_gather (XEN_DS_ATTN_OWN_ROWS)
//   8 cards:   CsaSet::copy_mate_ob's bytes on the first 2 of 3 layers (it copies as many as fit), then each card's quarter with the copies vs the owners' full calls
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <memory>
#include <random>
#include <string>
#include <vector>

#include <sycl/sycl.hpp>

#include "../src/arch/deepseek41/layers.hpp"
#include "xenithium/kernels/comm/wire.hpp"
#include "xenithium/kernels/gemm/pf_dense.hpp"
#include "xenithium/kernels/pack.hpp"
#include "xenithium/rt/fabric.hpp"
#include "xenithium/rt/l0.hpp"

namespace k = xenithium::kernels;
namespace ds = xenithium::arch::deepseek41;
using bf16 = sycl::ext::oneapi::bfloat16;

namespace {

constexpr int kN = 5120, kK = 1024, kRows = 1024, kRanks = 4;
constexpr size_t kCodes = static_cast<size_t>(kN) * kK;
// NaN words no result can hold, one per side: an element that both calls leave unwritten still differs.
constexpr uint32_t kPoisonFull = 0x7fc00a01u, kPoisonPart = 0x7fc00b02u;

int g_failures = 0;
void expect(bool ok, const std::string &what) {
  std::printf("[%s] %s\n", ok ? "PASS" : "FAIL", what.c_str());
  std::fflush(stdout);
  if (!ok) ++g_failures;
}

struct HostSlice {
  std::vector<int8_t> packed;
  std::vector<float> scale;
};
HostSlice make_slice(unsigned seed) {
  std::mt19937 rng(seed);
  std::vector<int8_t> codes(kCodes);
  for (auto &v : codes) v = static_cast<int8_t>(static_cast<int>(rng() % 255) - 127);
  HostSlice s;
  s.packed.resize(kCodes);
  s.scale.resize(kN);
  k::pack_dense_i8(codes.data(), kN, kK, s.packed.data());
  std::uniform_real_distribution<float> uni(0.5f, 2.f);
  for (auto &v : s.scale) v = 1e-3f * uni(rng);
  return s;
}

// Real-valued rows whose 128-k groups differ by up to 2^11 in size, so the fp32 fold over the groups rounds. Row 2 is zero.
std::vector<bf16> make_rows(unsigned seed) {
  std::mt19937 rng(seed);
  std::uniform_real_distribution<float> uni(-1.f, 1.f);
  std::vector<bf16> x(static_cast<size_t>(kRows) * kK);
  for (int r = 0; r < kRows; ++r)
    for (int g = 0; g < kK / 128; ++g) {
      const float size = r == 2 ? 0.f : std::ldexp(1.f, static_cast<int>(rng() % 12) - 6);
      for (int i = 0; i < 128; ++i) x[static_cast<size_t>(r) * kK + static_cast<size_t>(g * 128 + i)] = bf16(size * uni(rng));
    }
  return x;
}

class Card {
 public:
  Card(xenithium::Fabric &fab, size_t rank) : fab_(fab), rank_(rank), q_(fab.compute(rank)) {
    x_ = static_cast<bf16 *>(alloc(static_cast<size_t>(kRows) * kK * sizeof(bf16)));
    y_ = static_cast<float *>(alloc(static_cast<size_t>(kRows) * kN * sizeof(float)));
    a8_.q = static_cast<int8_t *>(alloc(static_cast<size_t>(kRows) * kK));
    a8_.s = static_cast<float *>(alloc(k::pf_a8_scales(kRows, kK) * sizeof(float)));
  }
  Card(const Card &) = delete;
  Card &operator=(const Card &) = delete;
  ~Card() {
    for (void *p : mem_) fab_.release(p);
  }

  k::DenseWeights upload(const HostSlice &s) {
    k::DenseWeights w;
    auto *codes = static_cast<int8_t *>(alloc(kCodes));
    auto *scale = static_cast<float *>(alloc(static_cast<size_t>(kN) * sizeof(float)));
    q_.memcpy(codes, s.packed.data(), kCodes);
    q_.memcpy(scale, s.scale.data(), static_cast<size_t>(kN) * sizeof(float)).wait_and_throw();
    w.w = codes;
    w.scale = scale;
    w.kind = k::DenseKind::i8;
    w.n = kN;
    w.k = kK;
    return w;
  }

  // Rows first .. first + rows - 1 of x as one pf_dense call: the fp32 words. nt as pf_dense_tiles (0 = pf_dense itself).
  std::vector<uint32_t> run(const k::DenseWeights &w, const std::vector<bf16> &x, int first, int rows, uint32_t poison, int nt = 0) {
    const size_t words = static_cast<size_t>(rows) * kN;
    std::vector<uint32_t> out(words);
    q_.memcpy(x_, x.data() + static_cast<size_t>(first) * kK, static_cast<size_t>(rows) * kK * sizeof(bf16));
    q_.fill(reinterpret_cast<uint32_t *>(y_), poison, words).wait_and_throw();
    const k::PfOut to{y_, nullptr, kN};
    if (nt)
      k::pf_dense_tiles(q_, rows, w, x_, kK, to, nt, &a8_).wait_and_throw();
    else
      k::pf_dense(q_, rows, w, x_, kK, to, &a8_).wait_and_throw();
    q_.memcpy(out.data(), y_, words * 4).wait_and_throw();
    return out;
  }

  // The first 4 x rows rows of x as one pf_dense_slices call: rows [s rows, (s + 1) rows) through ws[s].
  std::vector<uint32_t> run_slices(const std::array<k::DenseWeights, k::kPfSlices> &ws, const std::vector<bf16> &x, int rows, uint32_t poison) {
    const size_t all = static_cast<size_t>(k::kPfSlices * rows), words = all * kN;
    std::vector<uint32_t> out(words);
    q_.memcpy(x_, x.data(), all * kK * sizeof(bf16));
    q_.fill(reinterpret_cast<uint32_t *>(y_), poison, words).wait_and_throw();
    k::pf_dense_slices(q_, rows, ws, x_, kK, k::PfOut{y_, nullptr, kN}, a8_).wait_and_throw();
    q_.memcpy(out.data(), y_, words * 4).wait_and_throw();
    return out;
  }

  bool holds(const k::DenseWeights &w, const HostSlice &s) {
    std::vector<int8_t> codes(kCodes);
    std::vector<float> scale(kN);
    q_.memcpy(codes.data(), w.w, kCodes);
    q_.memcpy(scale.data(), w.scale, static_cast<size_t>(kN) * sizeof(float)).wait_and_throw();
    return codes == s.packed && std::memcmp(scale.data(), s.scale.data(), static_cast<size_t>(kN) * sizeof(float)) == 0;
  }

 private:
  void *alloc(size_t bytes) {
    mem_.push_back(fab_.alloc(rank_, bytes));
    return mem_.back();
  }
  xenithium::Fabric &fab_;
  size_t rank_;
  sycl::queue &q_;
  bf16 *x_ = nullptr;
  float *y_ = nullptr;
  k::PfA8 a8_;
  std::vector<void *> mem_;
};

// The words of `part` that differ from the full call's rows from `first` on. Prints the first one.
size_t differing(const std::vector<uint32_t> &part, const std::vector<uint32_t> &full, int first) {
  const uint32_t *want = full.data() + static_cast<size_t>(first) * kN;
  size_t bad = 0;
  for (size_t i = 0; i < part.size(); ++i)
    if (part[i] != want[i] && bad++ == 0)
      std::printf("  row %zu column %zu: 0x%08x, the full call 0x%08x\n", static_cast<size_t>(first) + i / kN, i % kN, part[i], want[i]);
  return bad;
}

void row_split(Card &card) {
  for (int r = 0; r < kRanks; ++r) {
    const k::DenseWeights w = card.upload(make_slice(4100u + static_cast<unsigned>(r)));
    const std::vector<bf16> x = make_rows(4200u + static_cast<unsigned>(r));
    for (const int rows : {1024, 128, 500, 36, 4}) {
      const int part = rows / 4;
      const auto full = card.run(w, x, 0, rows, kPoisonFull);
      size_t bad = 0;
      for (int p = 0; p < 4; ++p) bad += differing(card.run(w, x, p * part, part, kPoisonPart), full, p * part);
      expect(bad == 0, "slice " + std::to_string(r) + ": pf_dense on " + std::to_string(rows) + " rows == 4 x " + std::to_string(part) + " rows, " +
                           std::to_string(bad) + " of " + std::to_string(full.size()) + " words differ");
      if (part == 32) {  // both bodies by name, whatever pf_dense picks at 32 rows
        const size_t direct = differing(card.run(w, x, 0, part, kPoisonPart, -1), full, 0);
        const size_t slm = differing(card.run(w, x, 0, part, kPoisonPart, 4), full, 0);
        expect(direct == 0 && slm == 0, "slice " + std::to_string(r) + ": 32 rows on the direct body and on the 4-tile body == the 128-row call");
      }
    }
  }
}

// One launch for four slices (256, 128 and 48 rows each) and the four-call path (125 and 32 rows) == four pf_dense calls.
void one_launch(Card &card) {
  std::array<k::DenseWeights, k::kPfSlices> ws;
  for (size_t r = 0; r < ws.size(); ++r) ws[r] = card.upload(make_slice(4300u + static_cast<unsigned>(r)));
  const std::vector<bf16> x = make_rows(4400u);
  for (const int rows : {256, 128, 48, 125, 32}) {
    const auto all = card.run_slices(ws, x, rows, kPoisonFull);
    size_t bad = 0;
    for (int r = 0; r < k::kPfSlices; ++r)
      bad += differing(card.run(ws[static_cast<size_t>(r)], x, r * rows, rows, kPoisonPart), all, r * rows);
    expect(bad == 0, "pf_dense_slices on 4 x " + std::to_string(rows) + " rows == 4 pf_dense calls, " + std::to_string(bad) + " of " +
                         std::to_string(all.size()) + " words differ");
  }
}

void mate_copies(xenithium::Fabric &fab, std::vector<std::unique_ptr<Card>> &cards) {
  constexpr size_t L = 2, kSetLayers = 3;
  std::vector<void *> mem;
  const ds::SetAlloc alloc = [&](int c, size_t bytes) {
    mem.push_back(fab.alloc(static_cast<size_t>(c), bytes));
    return mem.back();
  };
  ds::CsaSet set;
  set.cards = static_cast<int>(cards.size());
  set.w.assign(cards.size(), std::vector<k::CsaWeights>(kSetLayers));
  std::vector<std::vector<HostSlice>> slices(cards.size());
  for (size_t c = 0; c < cards.size(); ++c)
    for (size_t l = 0; l < kSetLayers; ++l) {
      slices[c].push_back(make_slice(static_cast<unsigned>(5000 + 10 * c + l)));
      set.w[c][l].ob = cards[c]->upload(slices[c][l]);
    }
  set.copy_mate_ob(fab, static_cast<int>(L), alloc);
  bool prefix = set.mate_ob.size() == cards.size();
  for (const auto &card : set.mate_ob) prefix &= card.size() == L;
  expect(prefix, "8 cards: slices for layers 0 and 1 of 3, none for layer 2");

  std::vector<std::vector<bf16>> x;
  for (size_t c = 0; c < cards.size(); ++c) x.push_back(make_rows(static_cast<unsigned>(6000 + c)));
  constexpr int part = kRows / kRanks;
  for (size_t l = 0; l < L; ++l) {
    std::vector<std::vector<uint32_t>> full;  // each card's own slice on its own attn_output_a rows, as the live path runs it
    for (size_t o = 0; o < cards.size(); ++o) full.push_back(cards[o]->run(set.w[o][l].ob, x[o], 0, kRows, kPoisonFull));
    size_t bytes_bad = 0, own_bad = 0, words_bad = 0;
    for (size_t c = 0; c < cards.size(); ++c)
      for (size_t r = 0; r < kRanks; ++r) {
        const size_t o = c / kRanks * kRanks + r;
        const k::DenseWeights &w = set.mate_ob[c][l][r];
        if ((w.w == set.w[o][l].ob.w) != (o == c)) ++own_bad;
        if (!cards[c]->holds(w, slices[o][l])) ++bytes_bad;
        const int first = static_cast<int>(c % kRanks) * part;
        words_bad += differing(cards[c]->run(w, x[o], first, part, kPoisonPart), full[o], first);
      }
    const std::string at = "layer " + std::to_string(l) + ", 8 cards: ";
    expect(own_bad == 0 && bytes_bad == 0, at + "every mate slice is a copy with the owner's codes and scales, the own slice is not copied");
    expect(words_bad == 0, at + "each card's 256 rows of its socket's four slices == the owners' 1,024-row calls, " + std::to_string(words_bad) + " words differ");
  }
  fab.drain();
  for (void *p : mem) fab.release(p);
}

// The whole matrices of a TP4 set: on every card the bytes of the matrix packed at once.
void whole_matrices(xenithium::Fabric &fab) {
  constexpr size_t S = 4;
  struct Shape {
    k::DenseWeights k::CsaWeights::*of;
    int n, k;
    bool by_rows;
    const char *name;
  };
  const std::array<Shape, 3> shapes{{{&k::CsaWeights::qb, 8192, 1280, true, "attn_q_b"}, {&k::CsaWeights::oa, 2048, 4096, true, "attn_output_a"},
                                     {&k::CsaWeights::ob, 5120, 2048, false, "attn_output_b"}}};
  std::vector<void *> mem;
  const ds::SetAlloc alloc = [&](int c, size_t bytes) {
    mem.push_back(fab.alloc(static_cast<size_t>(c), bytes));
    return mem.back();
  };
  ds::CsaSet set;
  set.cards = static_cast<int>(S);
  set.w.assign(S, std::vector<k::CsaWeights>(2));  // layer 0 stays split
  std::vector<std::vector<int8_t>> want;
  std::vector<std::vector<float>> want_scale;
  for (const Shape &s : shapes) {
    const size_t N = s.by_rows ? S * s.n : s.n, K = s.by_rows ? s.k : S * s.k, n = static_cast<size_t>(s.n), kk = static_cast<size_t>(s.k);
    std::mt19937 rng(7000u + static_cast<unsigned>(want.size()));
    std::vector<int8_t> all(N * K), part(n * kk), packed(n * kk);
    for (auto &v : all) v = static_cast<int8_t>(static_cast<int>(rng() % 255) - 127);
    want.emplace_back(N * K);
    k::pack_dense_i8(all.data(), static_cast<int>(N), static_cast<int>(K), want.back().data());
    want_scale.emplace_back(N);
    for (size_t i = 0; i < N; ++i) want_scale.back()[i] = 1e-3f * static_cast<float>(i + 1);
    for (size_t c = 0; c < S; ++c) {
      const size_t row0 = s.by_rows ? c * n : 0, col0 = s.by_rows ? 0 : c * kk;
      for (size_t r = 0; r < n; ++r) std::memcpy(part.data() + r * kk, all.data() + (row0 + r) * K + col0, kk);
      k::pack_dense_i8(part.data(), s.n, s.k, packed.data());
      auto *codes = static_cast<int8_t *>(alloc(static_cast<int>(c), n * kk));
      auto *scale = static_cast<float *>(alloc(static_cast<int>(c), n * sizeof(float)));
      fab.compute(c).memcpy(codes, packed.data(), n * kk);
      fab.compute(c).memcpy(scale, want_scale.back().data() + row0, n * sizeof(float)).wait_and_throw();
      k::DenseWeights &w = set.w[c][1].*s.of;
      w.w = codes, w.scale = scale, w.kind = k::DenseKind::i8, w.n = s.n, w.k = s.k;
    }
  }
  set.join_cards(fab, {1}, alloc);
  for (size_t i = 0; i < shapes.size(); ++i) {
    bool ok = true;
    for (size_t c = 0; c < S; ++c) {
      const k::DenseWeights &w = set.whole[c][1].*shapes[i].of;
      std::vector<int8_t> codes(want[i].size());
      std::vector<float> scale(want_scale[i].size());
      fab.compute(c).memcpy(codes.data(), w.w, codes.size());
      fab.compute(c).memcpy(scale.data(), w.scale, scale.size() * sizeof(float)).wait_and_throw();
      ok &= codes == want[i] && scale == want_scale[i] && static_cast<size_t>(w.n) * static_cast<size_t>(w.k) == codes.size();
    }
    expect(ok && !set.whole[0][0].qb.w, std::string("4 cards: each card holds the whole ") + shapes[i].name);
  }
  fab.drain();
  for (void *p : mem) fab.release(p);
}

// Every card ends with every row, over calls of changing size on alternating slots, and no row past the end changes.
void row_gather(xenithium::Fabric &fab) {
  constexpr int S = k::kWireCardsMax, kOwn = 256;
  const size_t words = k::socket_row_gather_words(kOwn, kN), elems = static_cast<size_t>(S * kOwn) * kN;
  std::array<uint32_t *, S> inbox{};
  std::array<bf16 *, S> buf{};
  std::array<uint32_t *, S> error{};
  for (size_t c = 0; c < S; ++c) {
    inbox[c] = static_cast<uint32_t *>(fab.alloc_mailbox(c, words * sizeof(uint32_t), false));
    buf[c] = static_cast<bf16 *>(fab.alloc(c, elems * sizeof(bf16)));
    error[c] = static_cast<uint32_t *>(fab.alloc(c, 64));
    k::owner_mail_init(fab.compute(c), inbox[c], words).wait();
    fab.compute(c).memset(error[c], 0, 64).wait();
  }
  fab.drain();
  int slot = 0;
  for (const int rows : {1024, 870, 1024, 256, 3, 1000}) {
    const int own = rows == 3 ? 16 : std::min(kOwn, (rows + 63) / 64 * 16);
    std::vector<uint16_t> want(elems);
    std::mt19937 rng(8000u + static_cast<unsigned>(rows));
    for (auto &v : want) v = static_cast<uint16_t>(rng() & 0xbfffu);  // finite: a mailbox word changes one NaN pattern
    const std::vector<uint16_t> blank(elems, 0x1234);
    for (size_t c = 0; c < S; ++c) {
      const int lo = std::min(rows, static_cast<int>(c) * own), hi = std::min(rows, lo + own);
      fab.compute(c).memcpy(buf[c], blank.data(), elems * sizeof(bf16)).wait();
      if (hi > lo) fab.compute(c).memcpy(buf[c] + static_cast<size_t>(lo) * kN, want.data() + static_cast<size_t>(lo) * kN, static_cast<size_t>(hi - lo) * kN * sizeof(bf16)).wait();
    }
    for (size_t c = 0; c < S; ++c)
      k::socket_row_gather(fab.compute(c), rows, own, kN, buf[c], k::OwnerMail{static_cast<int>(c), inbox}, slot, error[c], k::step_wait_ticks());
    slot ^= 1;
    size_t bad = 0;
    uint32_t err = 0;
    for (size_t c = 0; c < S; ++c) {
      std::vector<uint16_t> got(elems);
      uint32_t e = 0;
      fab.compute(c).memcpy(got.data(), buf[c], elems * sizeof(bf16));
      fab.compute(c).memcpy(&e, error[c], 4).wait_and_throw();
      err |= e;
      for (size_t i = 0; i < elems; ++i) bad += got[i] != (i < static_cast<size_t>(rows) * kN ? want[i] : blank[i]);
    }
    expect(bad == 0 && err == 0, "4 cards: the gather of " + std::to_string(rows) + " rows, " + std::to_string(bad) + " values differ, wire error " + std::to_string(err));
  }
  fab.drain();
  for (size_t c = 0; c < S; ++c)
    for (void *p : {static_cast<void *>(inbox[c]), static_cast<void *>(buf[c]), static_cast<void *>(error[c])}) fab.release(p);
}

int run() {
  const auto loader = xenithium::l0::Loader::open();
  if (loader.size() == 0) {
    expect(false, "level zero device present");
    return 1;
  }
  const size_t count = loader.size() >= 8 ? 8 : 1;
  std::vector<size_t> ranks(count);
  for (size_t i = 0; i < count; ++i) ranks[i] = i;
  xenithium::Fabric fab(loader, ranks, false);
  std::vector<std::unique_ptr<Card>> cards;
  for (size_t c = 0; c < count; ++c) cards.push_back(std::make_unique<Card>(fab, c));
  row_split(*cards[0]);
  one_launch(*cards[0]);
  if (loader.size() >= 4) {
    xenithium::Fabric four(loader, {0, 1, 2, 3}, false);
    whole_matrices(four);
    row_gather(four);
  }
  if (count == 8)
    mate_copies(fab, cards);
  else
    std::printf("[SKIP] the mate copies need 8 cards, %zu present\n", loader.size());
  return g_failures ? 1 : 0;
}

}  // namespace

int main() {
  int rc = 1;
  try {
    rc = run();
  } catch (const std::exception &e) {
    std::printf("[FAIL] exception: %s\n", e.what());
  }
  std::printf("%s: %d failure(s)\n", rc ? "FAILED" : "OK", g_failures);
  return rc;
}
