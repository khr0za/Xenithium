// Gate for the CSA attention core on the device (kernels/attention/csa.hpp: csa_prep + csa_decode).
// The device weights: Wa = [attn_q_a | attn_kv], attn_q_b, attn_output_a and attn_output_b int8 per row (attn_output_b:
// each card quantises its own k slice). The compressed rows and the selections are csa_index's: here they
// come from the host (check 1) or from llama.cpp (check 2) and fill the device's CsaKv (bf16) and CsaSel. The device
// computes the window rows itself.
// Check 1: against the host reference csa_ref_step on the 6-layer test model (layers 0, 2, 3, 20, 24, 25 of
// DeepSeek-V4.1-Flash, F32 attention weights) with llama.cpp's block inputs (attn_norm) of its golden prompt. The
// reference runs on the dequantised int8 values and the bf16 x. Context N: the first checked row is at position N - 1.
// N = 64 (window not full), 700 (ratio-1 layers select 512 of their rows), 1600 (every compressed layer selects, the
// candidate blocks restrict layers 4 and 5). Per layer and context: csa_prep fills the window from position N - 129 in
// 32-row steps, then steps of 1, 4 and 32 rows at N - 1:
//   out     per-row relative L2 <= 2e-2 against the reference (the error against llama.cpp's attn_out is printed)
//   window  the step's window rows and qr against the reference: <= 2 bf16 ulps, or <= 2^-8 x the row's rms
// Check 2: against llama.cpp on the real model (the attn3k golden set: layers 2, 8, 14, 20, 24, the quantised GGUF weights
// dequantised, then int8 per row). Compressed rows: llama.cpp's comp_latent of the kv source, roped here. Selections:
// llama.cpp's idx_top_k. Rows 99 .. 130, 1499 .. 1530 (32-row steps) and 3000 .. 3007 (an 8-row step). Per stage,
// each from llama.cpp's own inputs (so one stage's error does not hide in the next):
//   prep    the device qr and window rows against the host with the same int8 weights: <= 2 bf16 ulps, or <= 2^-8 x
//           the row's rms. Against llama.cpp's qr_norm and kv: printed (llama.cpp quantises x to 8 bits in its Q8_0
//           products: up to 8e-2 from the exact GGUF product at layer 14)
//   core    llama.cpp's qr_norm and kv (as bf16) put into sc.qr and the window, then csa_decode: out per-row rel L2
//           <= 5e-2 against llama.cpp's attn_out
//   e2e     the device's own qr and window: out against attn_out (printed only)
// Check 3: csa_pf_attn_groups (csa_pf_attn.hpp, the prefill attention of 4-row groups) on synthetic rows, no input files:
// 16 heads, 16 rows at positions with a dense prefix, a mixed launch, and top-512 selections with merged key lists. The
// window rows come from the ring and from the batch. Per (row, head): relative L2 <= 4e-3 against the host in fp64.
// XEN_CSA_CARDS = 1: one card with all 64 heads. 2 (default): two cards with 32 heads each and the pair wire; both
// cards' out must be bit-identical.
//   XEN_CSA_CHECKS  "123" (default): the checks to run; "b": the time bench (one card, XEN_CSA_CARDS=1)
//   XEN_CSA_DRY=1   the host part alone (no device)
//   XEN_CSA_GGUF    the test GGUF (scripts/ds41_mini_gguf.py)
//   XEN_CSA_GOLDEN  check 1's golden folder (llama.cpp dumps with INDEX.json)
//   XEN_CSA_REAL    the real GGUF (its first shard)
//   XEN_CSA_ATTN3K  check 2's golden folder
// A check whose inputs are not set or not found prints [SKIP]; the bench needs XEN_CSA_REAL.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "xenithium/kernels/attention/csa.hpp"
#include "xenithium/kernels/attention/csa_index.hpp"
#include "xenithium/kernels/attention/csa_pf_attn.hpp"
#include "xenithium/kernels/attention/csa_ref.hpp"
#include "xenithium/kernels/comm/wire.hpp"
#include "xenithium/kernels/pack.hpp"
#include "xenithium/kernels/rows.hpp"
#include "xenithium/model/gguf.hpp"
#include "xenithium/rt/fabric.hpp"

namespace {
namespace k = xenithium::kernels;
using bf16 = sycl::ext::oneapi::bfloat16;
using xenithium::model::GgufModel;

constexpr int kD = k::kCsaLat;
constexpr int kR = k::kStepRows32;
constexpr int kContexts[] = {64, 700, 1600};
constexpr int kTmax = 1600 + kR - 1;  // positions the reference runs
constexpr int kPoolRows = 4096;       // compressed rows per kv source on the card (pages of 64, shuffled)
constexpr double kOutRel = 2e-2;
constexpr int kUlps = 2;
constexpr int kRealLayers[] = {2, 8, 14, 20, 24};
constexpr int kRealTokens = 3008;
constexpr double kCoreRel = 5e-2;

int g_failures = 0;
int g_parity = 0;
void expect(bool ok, const std::string &what) {
  std::printf("[%s] %s\n", ok ? "PASS" : "FAIL", what.c_str());
  std::fflush(stdout);
  if (!ok) ++g_failures;
}
template <typename... A>
std::string fmt(const char *f, A... a) {
  char b[512];
  std::snprintf(b, sizeof b, f, a...);
  return b;
}
float bfr(float v) { return k::bf16_value(k::bf16_bits(v)); }
int ord16(uint16_t b) { return (b & 0x8000) ? -static_cast<int>(b & 0x7fff) : static_cast<int>(b); }
template <typename T>
std::vector<T> rd(sycl::queue &q, const T *p, size_t n) {
  std::vector<T> v(n);
  q.memcpy(v.data(), p, n * sizeof(T)).wait();
  return v;
}
std::vector<uint16_t> rd16(sycl::queue &q, const bf16 *p, size_t n) { return rd(q, reinterpret_cast<const uint16_t *>(p), n); }
double rel_l2(const float *a, const float *b, int n) {
  double se = 0, ss = 0;
  for (int i = 0; i < n; ++i) {
    se += (static_cast<double>(a[i]) - b[i]) * (static_cast<double>(a[i]) - b[i]);
    ss += static_cast<double>(b[i]) * b[i];
  }
  return std::sqrt(se / std::max(ss, 1e-300));
}
double rel_l2_bf(const uint16_t *a, const float *b, int n) {
  std::vector<float> v(n);
  for (int i = 0; i < n; ++i) v[i] = k::bf16_value(a[i]);
  return rel_l2(v.data(), b, n);
}

// ---------------------------------------------------------------- model
struct Model {
  k::CsaShape s;
  std::vector<k::CsaRefWeights> w;
  std::vector<std::vector<float>> bufs;
  float *add(size_t n) {
    bufs.emplace_back(n);
    return bufs.back().data();
  }
};

// only = -1: every layer's weights. only >= 0: that layer's attention-core weights alone. -2: the shape alone.
Model load_model(const GgufModel &g, int only = -1) {
  Model m;
  k::CsaShape &s = m.s;
  const std::string a = "deepseek41.";
  s.hidden = static_cast<int>(g.get_int(a + "embedding_length"));
  s.heads = static_cast<int>(g.get_int(a + "attention.head_count"));
  s.q_rank = static_cast<int>(g.get_int(a + "attention.q_lora_rank"));
  s.groups = static_cast<int>(g.get_int(a + "attention.output_group_count"));
  s.o_rank = static_cast<int>(g.get_int(a + "attention.output_lora_rank"));
  s.top_k = static_cast<int>(g.get_int(a + "attention.indexer.top_k"));
  s.cand_src = static_cast<int>(g.get_int(a + "attention.indexer.candidate_source_layer", -1));
  s.cand_blocks = static_cast<int>(g.get_int(a + "attention.indexer.candidate_top_k_blocks", 0));
  s.cand_block = static_cast<int>(g.get_int(a + "attention.indexer.candidate_block_size", 0));
  s.eps = static_cast<float>(g.get_num(a + "attention.layer_norm_rms_epsilon"));
  s.rope_plain = k::csa_rope_plain(static_cast<float>(g.get_num(a + "rope.freq_base")));
  s.rope_comp = k::csa_rope_yarn(static_cast<float>(g.get_num(a + "attention.compress_rope_freq_base")),
                                 static_cast<float>(g.get_num(a + "rope.scaling.factor")),
                                 static_cast<float>(g.get_num(a + "rope.scaling.yarn_beta_fast")),
                                 static_cast<float>(g.get_num(a + "rope.scaling.yarn_beta_slow")),
                                 static_cast<int>(g.get_int(a + "rope.scaling.original_context_length")));
  auto ints = [&](const std::string &key) {
    std::vector<int> v;
    for (int64_t x : g.get_ints(a + key)) v.push_back(static_cast<int>(x));
    return v;
  };
  s.layers = k::csa_layers(ints("attention.compress_ratios"), ints("attention.kv_source_layers"), ints("attention.indexer.source_layers"));
  auto load = [&](const std::string &name) -> const float * {
    const auto *t = g.find(name);
    if (!t) return nullptr;
    float *p = m.add(static_cast<size_t>(t->numel()));
    g.read_rows_f32(*t, 0, t->rows(), p);
    return p;
  };
  m.w.resize(s.layers.size());
  for (size_t l = 0; l < s.layers.size(); ++l) {
    if (only != -1 && static_cast<int>(l) != only) continue;
    const std::string b = "blk." + std::to_string(l) + ".";
    k::CsaRefWeights &w = m.w[l];
    w.q_a = load(b + "attn_q_a.weight");
    w.q_norm = load(b + "attn_q_a_norm.weight");
    w.q_b = load(b + "attn_q_b.weight");
    w.kv = load(b + "attn_kv.weight");
    w.kv_norm = load(b + "attn_kv_a_norm.weight");
    w.sinks = load(b + "attn_sinks.weight");
    w.o_a = load(b + "attn_output_a.weight");
    w.o_b = load(b + "attn_output_b.weight");
    if (only >= 0) continue;
    w.c_kv = load(b + "attn_compressor_kv.weight");
    w.c_gate = load(b + "attn_compressor_gate.weight");
    w.c_norm = load(b + "attn_compressor_norm.weight");
    w.ik = load(b + "indexer.attn_k.weight");
    w.ik_norm = load(b + "indexer.k_norm.weight");
    w.iq_b = load(b + "indexer.attn_q_b.weight");
    w.proj = load(b + "indexer.proj.weight");
  }
  return m;
}

// The first `rows` rows of a golden regular file [tokens][n] (4-byte elements).
template <typename T>
std::vector<T> read_rows(const std::string &path, int rows, int n) {
  std::vector<T> v(static_cast<size_t>(rows) * n);
  std::ifstream in(path, std::ios::binary);
  in.read(reinterpret_cast<char *>(v.data()), static_cast<std::streamsize>(v.size() * sizeof(T)));
  if (!in) throw std::runtime_error("cannot read " + std::to_string(rows) + " rows from " + path);
  return v;
}

// Rows of w [n][kk] to int8 codes and one scale per row (of the bf16 values); w gets the dequantised values.
void quant_rows(float *w, int n, int kk, int8_t *codes, float *scale) {
  const size_t nk = static_cast<size_t>(n) * kk;
  std::vector<uint16_t> b(nk);
  for (size_t i = 0; i < nk; ++i) b[i] = k::bf16_bits(w[i]);
  k::quantize_i8_rows(b.data(), n, kk, codes, scale, 1);
  for (int r = 0; r < n; ++r)
    for (int j = 0; j < kk; ++j) w[static_cast<size_t>(r) * kk + j] = codes[static_cast<size_t>(r) * kk + j] * scale[r];
}

// The int8 matrices of one layer for every card. quantise() also changes the model's fp32 values to the dequantised ones.
struct Codes {
  std::vector<int8_t> a, qb, oa;  // a [q_rank + 512][H], qb [heads x 512][q_rank], oa [groups x o_rank][4096]
  std::vector<float> a_s, qb_s, oa_s;
  std::vector<std::vector<int8_t>> ob;  // per card: [H][ob_k]
  std::vector<std::vector<float>> ob_s;
};
Codes quantise(const k::CsaShape &s, k::CsaRefWeights &w, int cards) {
  Codes c;
  const int H = s.hidden, QR = s.q_rank, NQ = s.heads * kD, NO = s.groups * s.o_rank, OK = k::kCsaHeadGroup * kD;
  auto *q_a = const_cast<float *>(w.q_a), *kv = const_cast<float *>(w.kv), *q_b = const_cast<float *>(w.q_b);
  auto *o_a = const_cast<float *>(w.o_a), *o_b = const_cast<float *>(w.o_b);
  c.a.resize(static_cast<size_t>(QR + kD) * H);
  c.a_s.resize(QR + kD);
  quant_rows(q_a, QR, H, c.a.data(), c.a_s.data());
  quant_rows(kv, kD, H, c.a.data() + static_cast<size_t>(QR) * H, c.a_s.data() + QR);
  c.qb.resize(static_cast<size_t>(NQ) * QR);
  c.qb_s.resize(NQ);
  quant_rows(q_b, NQ, QR, c.qb.data(), c.qb_s.data());
  c.oa.resize(static_cast<size_t>(NO) * OK);
  c.oa_s.resize(NO);
  quant_rows(o_a, NO, OK, c.oa.data(), c.oa_s.data());
  const int ok = NO / cards;
  for (int cd = 0; cd < cards; ++cd) {
    std::vector<float> sl(static_cast<size_t>(H) * ok);
    for (int n = 0; n < H; ++n) std::memcpy(&sl[static_cast<size_t>(n) * ok], o_b + static_cast<size_t>(n) * NO + static_cast<size_t>(cd) * ok, ok * 4ull);
    c.ob.emplace_back(sl.size());
    c.ob_s.emplace_back(H);
    quant_rows(sl.data(), H, ok, c.ob.back().data(), c.ob_s.back().data());
    for (int n = 0; n < H; ++n) std::memcpy(o_b + static_cast<size_t>(n) * NO + static_cast<size_t>(cd) * ok, &sl[static_cast<size_t>(n) * ok], ok * 4ull);
  }
  return c;
}

// ---------------------------------------------------------------- cards
struct Card {
  sycl::queue *q = nullptr;
  k::CsaTp tp;
  k::CsaWin win;
  k::CsaScratch sc;
  k::CsaSel sel;
  k::PairWire wire;
  std::vector<k::CsaKv> kv;  // per layer (kv sources only)
  float *rope_plain = nullptr, *rope_comp = nullptr;
  int rope_n = 0;
  bf16 *x = nullptr, *out = nullptr;
  int32_t *pos = nullptr;
  std::vector<void *> mem;
};
void *dev(xenithium::Fabric &f, int c, size_t bytes, std::vector<void *> &mem) {
  void *p = f.alloc(c, std::max<size_t>(bytes, 64));
  mem.push_back(p);
  return p;
}
template <typename T>
T *upn(xenithium::Fabric &f, int c, const T *v, size_t n, std::vector<void *> &mem) {
  auto *p = static_cast<T *>(dev(f, c, n * sizeof(T), mem));
  f.compute(c).memcpy(p, v, n * sizeof(T)).wait();
  return p;
}
k::DenseWeights dense_i8(xenithium::Fabric &f, int c, const int8_t *codes, const float *scale, int n, int kk, std::vector<void *> &mem) {
  std::vector<int8_t> packed(k::dense_packed_elems(n, kk));
  k::pack_dense_i8(codes, n, kk, packed.data());
  return k::DenseWeights{upn(f, c, packed.data(), packed.size(), mem), upn(f, c, scale, static_cast<size_t>(n), mem), k::DenseKind::i8, n, kk};
}

// rope_n: the positions of the rope tables.
Card make_card(xenithium::Fabric &f, int c, int cards, const k::CsaShape &s, int rope_n) {
  Card d;
  d.q = &f.compute(c);
  d.tp.cards = cards;
  d.tp.card = c;
  auto &m = d.mem;
  const int hq = d.tp.hq(s), ng = hq / k::kCsaHeadGroup;
  const size_t R = kR;
  d.win.rows = static_cast<bf16 *>(dev(f, c, k::csa_win_elems() * 2, m));
  d.q->memset(d.win.rows, 0xA5, k::csa_win_elems() * 2).wait();
  d.sc.ya = static_cast<float *>(dev(f, c, R * (s.q_rank + kD) * 4, m));
  d.sc.qr = static_cast<bf16 *>(dev(f, c, R * s.q_rank * 2, m));
  d.sc.yq = static_cast<float *>(dev(f, c, R * hq * kD * 4, m));
  d.sc.part = static_cast<float *>(dev(f, c, k::csa_part_floats(s, d.tp, kR) * 4, m));
  d.sc.ol = static_cast<bf16 *>(dev(f, c, R * hq * kD * 2, m));
  d.sc.oa = static_cast<bf16 *>(dev(f, c, R * ng * s.o_rank * 2, m));
  d.sc.partial = static_cast<float *>(dev(f, c, R * s.hidden * 4, m));
  d.sel.ids = static_cast<int32_t *>(dev(f, c, R * s.top_k * 4, m));
  d.sel.n = static_cast<int32_t *>(dev(f, c, R * 4, m));
  const auto rp = k::csa_rope_table(s.rope_plain, rope_n), rc = k::csa_rope_table(s.rope_comp, rope_n);
  d.rope_plain = upn(f, c, rp.data(), rp.size(), m);
  d.rope_comp = upn(f, c, rc.data(), rc.size(), m);
  d.rope_n = rope_n;
  d.x = static_cast<bf16 *>(dev(f, c, R * s.hidden * 2, m));
  d.q->memset(d.x, 0, R * s.hidden * 2).wait();
  d.out = static_cast<bf16 *>(dev(f, c, R * s.hidden * 2, m));
  d.pos = static_cast<int32_t *>(dev(f, c, 64, m));
  d.kv.resize(s.layers.size());
  if (cards > 1) {
    d.wire.inbox = static_cast<uint32_t *>(f.alloc_mailbox(c, k::pair_wire_words(s.hidden, cards) * 4));
    m.push_back(d.wire.inbox);
    d.wire.error = static_cast<uint32_t *>(dev(f, c, 4096, m));
    k::pair_wire_init(*d.q, s.hidden, d.wire.inbox, cards).wait();
    d.q->memset(d.wire.error, 0, 4).wait();
  }
  return d;
}
std::vector<Card> make_cards(xenithium::Fabric &f, int cards, const k::CsaShape &s, int rope_n) {
  std::vector<Card> cs;
  for (int c = 0; c < cards; ++c) cs.push_back(make_card(f, c, cards, s, rope_n));
  if (cards == 2) {
    cs[0].wire.peer_inbox = cs[1].wire.inbox;
    cs[1].wire.peer_inbox = cs[0].wire.inbox;
  }
  return cs;
}
void release_cards(xenithium::Fabric &f, std::vector<Card> &cs) {
  for (size_t c = 0; c < cs.size(); ++c) {
    if (cs.size() > 1) {
      const auto e = rd(*cs[c].q, cs[c].wire.error, 1);
      expect(e[0] == 0, fmt("card %zu: wire error word 0 (got %u)", c, e[0]));
    }
    for (void *p : cs[c].mem) f.release(p);
  }
  cs.clear();
}

// Compressed rows rows[i][0 .. 512) (stride floats apart, already roped) of kv source `l` as bf16 into a page pool of
// twice the logical pages, by a shuffled page table. Unused rows keep the poison.
void upload_kv(xenithium::Fabric &f, int c, Card &d, int l, const float *rows, int n_rows, size_t stride) {
  const int lp = kPoolRows / k::kCsaPage, pp = 2 * lp;
  if (n_rows > kPoolRows) throw std::runtime_error("upload_kv: more rows than the test pool");
  std::vector<int32_t> all(pp);
  std::iota(all.begin(), all.end(), 0);
  std::shuffle(all.begin(), all.end(), std::mt19937(91 + l));
  const std::vector<int32_t> pages(all.begin(), all.begin() + lp);
  std::vector<uint16_t> lat(static_cast<size_t>(pp) * k::csa_page_lat_elems(), 0xA5A5);
  for (int i = 0; i < n_rows; ++i) {
    const size_t row = static_cast<size_t>(pages[i / k::kCsaPage]) * k::kCsaPage + i % k::kCsaPage;
    for (int j = 0; j < kD; ++j) lat[row * kD + j] = k::bf16_bits(rows[static_cast<size_t>(i) * stride + j]);
  }
  k::CsaKv kv;
  kv.lat = reinterpret_cast<bf16 *>(upn(f, c, lat.data(), lat.size(), d.mem));
  kv.pages = upn(f, c, pages.data(), pages.size(), d.mem);
  kv.max_rows = kPoolRows;
  d.kv[l] = kv;
}

struct LayerDev {
  k::CsaWeights w;
  std::vector<void *> mem;
};
LayerDev upload_layer(xenithium::Fabric &f, int c, const Card &d, const k::CsaShape &s, int l, const k::CsaRefWeights &rw, const Codes &cd) {
  LayerDev L;
  auto &m = L.mem;
  const int hq = d.tp.hq(s), ng = hq / k::kCsaHeadGroup, QR = s.q_rank, OK = k::kCsaHeadGroup * kD;
  L.w.a = dense_i8(f, c, cd.a.data(), cd.a_s.data(), QR + kD, s.hidden, m);
  L.w.qb = dense_i8(f, c, cd.qb.data() + static_cast<size_t>(c) * hq * kD * QR, cd.qb_s.data() + static_cast<size_t>(c) * hq * kD, hq * kD, QR, m);
  L.w.oa = dense_i8(f, c, cd.oa.data() + static_cast<size_t>(c) * ng * s.o_rank * OK, cd.oa_s.data() + static_cast<size_t>(c) * ng * s.o_rank,
                    ng * s.o_rank, OK, m);
  L.w.ob = dense_i8(f, c, cd.ob[c].data(), cd.ob_s[c].data(), s.hidden, ng * s.o_rank, m);
  L.w.q_norm = upn(f, c, rw.q_norm, static_cast<size_t>(QR), m);
  L.w.kv_norm = upn(f, c, rw.kv_norm, static_cast<size_t>(kD), m);
  L.w.sinks = upn(f, c, rw.sinks, static_cast<size_t>(s.heads), m);
  L.w.rope = s.layers[l].ratio ? d.rope_comp : d.rope_plain;
  L.w.rope_positions = d.rope_n;
  return L;
}
std::vector<LayerDev> upload_layers(xenithium::Fabric &f, const std::vector<Card> &cs, const k::CsaShape &s, int l, const k::CsaRefWeights &rw,
                                    const Codes &cd) {
  std::vector<LayerDev> lw;
  for (size_t c = 0; c < cs.size(); ++c) lw.push_back(upload_layer(f, static_cast<int>(c), cs[c], s, l, rw, cd));
  return lw;
}
void release_layers(xenithium::Fabric &f, std::vector<LayerDev> &lw) {
  for (auto &L : lw)
    for (void *p : L.mem) f.release(p);
  lw.clear();
}

// csa_prep of `rows` rows at position p0 of layer l on every card (x: [positions][hidden] fp32, rounded to bf16 here).
void prep_step(std::vector<Card> &cs, const std::vector<LayerDev> &lw, const k::CsaShape &s, int l, const std::vector<float> &x, int p0, int rows) {
  std::vector<uint16_t> xb(static_cast<size_t>(rows) * s.hidden);
  for (size_t i = 0; i < xb.size(); ++i) xb[i] = k::bf16_bits(x[static_cast<size_t>(p0) * s.hidden + i]);
  for (size_t c = 0; c < cs.size(); ++c) {
    auto &d = cs[c];
    d.q->memcpy(d.x, xb.data(), xb.size() * 2);
    d.q->memcpy(d.pos, &p0, 4);
    k::csa_prep(*d.q, s, d.tp, l, rows, d.x, lw[c].w, d.win, k::CsaStep{d.pos, p0 + rows, 0, 0}, d.sc);
  }
  for (auto &d : cs) d.q->wait_and_throw();
}
// csa_decode of `rows` rows at p0 (after prep_step); ids_at[p]: the attended compressed rows of position p. Each card
// submits before any card waits (the wire). Returns each card's out.
std::vector<std::vector<uint16_t>> decode_step(std::vector<Card> &cs, const std::vector<LayerDev> &lw, const k::CsaShape &s, int l, int p0, int rows,
                                               const std::vector<std::vector<int>> &ids_at) {
  const k::CsaLayer &L = s.layers[l];
  std::vector<int32_t> ids(static_cast<size_t>(rows) * s.top_k, 0), n(rows, 0);
  if (L.ratio)
    for (int j = 0; j < rows; ++j) {
      const auto &v = ids_at[p0 + j];
      if (static_cast<int>(v.size()) > s.top_k) throw std::runtime_error("decode_step: more ids than top_k");
      n[j] = static_cast<int>(v.size());
      std::copy(v.begin(), v.end(), ids.begin() + static_cast<size_t>(j) * s.top_k);
    }
  for (size_t c = 0; c < cs.size(); ++c) {
    auto &d = cs[c];
    d.q->memcpy(d.pos, &p0, 4);
    d.q->memcpy(d.sel.ids, ids.data(), ids.size() * 4);
    d.q->memcpy(d.sel.n, n.data(), n.size() * 4);
    const k::CsaKv *kv = L.ratio ? &d.kv[L.kv_src] : nullptr;
    const k::CsaSel *sel = L.ratio ? &d.sel : nullptr;
    k::csa_decode(*d.q, s, d.tp, l, rows, lw[c].w, d.win, kv, sel, k::CsaStep{d.pos, p0 + rows, 0, 0}, d.sc, cs.size() > 1 ? &d.wire : nullptr,
                  g_parity & 1, d.out);
  }
  ++g_parity;
  for (auto &d : cs) d.q->wait_and_throw();
  std::vector<std::vector<uint16_t>> outs;
  for (auto &d : cs) outs.push_back(rd16(*d.q, d.out, static_cast<size_t>(rows) * s.hidden));
  return outs;
}

struct UlpCmp {
  size_t n = 0, bad = 0;
  int worst = 0;
  void add_row(const uint16_t *dv, const float *ref, int len) {
    double ss = 0;
    for (int i = 0; i < len; ++i) ss += static_cast<double>(ref[i]) * ref[i];
    const double floor = std::ldexp(std::sqrt(ss / len), -8);
    for (int i = 0; i < len; ++i) {
      const int u = std::abs(ord16(dv[i]) - ord16(k::bf16_bits(ref[i])));
      ++n;
      worst = std::max(worst, u);
      if (u > kUlps && !(std::fabs(static_cast<double>(k::bf16_value(dv[i])) - ref[i]) <= floor)) ++bad;
    }
  }
};

// ---------------------------------------------------------------- check 1: against csa_ref on the test model
struct Rec {
  std::vector<float> out, kv, qr;
};
bool checked(int t) {
  for (int N : kContexts)
    if (t >= N - 1 && t < N - 1 + kR) return true;
  return false;
}

void check1(xenithium::Fabric *fp, int cards) {
  const char *ge = std::getenv("XEN_CSA_GGUF");
  const char *gd = std::getenv("XEN_CSA_GOLDEN");
  if (!ge || !*ge || !gd || !*gd) {
    std::printf("[SKIP] check 1: set XEN_CSA_GGUF (the test GGUF) and XEN_CSA_GOLDEN (its golden folder)\n");
    return;
  }
  const std::string gguf = ge, dir = gd;
  if (!std::ifstream(gguf) || !std::ifstream(dir + "/INDEX.json")) {
    std::printf("[SKIP] check 1: no %s or %s/INDEX.json\n", gguf.c_str(), dir.c_str());
    return;
  }
  const auto g = GgufModel::open(gguf);
  Model m = load_model(g);
  const k::CsaShape &s = m.s;
  const int NL = static_cast<int>(s.layers.size()), H = s.hidden;
  std::vector<Codes> codes;
  for (int l = 0; l < NL; ++l) codes.push_back(quantise(s, m.w[l], cards));
  std::vector<std::vector<float>> x(NL), ll(NL);
  for (int l = 0; l < NL; ++l) {
    x[l] = read_rows<float>(dir + "/attn_norm-" + std::to_string(l) + ".f32", kTmax, H);
    for (float &v : x[l]) v = bfr(v);
    ll[l] = read_rows<float>(dir + "/attn_out-" + std::to_string(l) + ".f32", kTmax, H);
  }
  std::printf("check 1: %s, %d layers, %d card(s), %d q heads per card, %d positions\n", gguf.c_str(), NL, cards, s.heads / cards, kTmax);

  // the reference over positions 0 .. kTmax - 1 (full steps at the checked rows)
  std::vector<std::vector<Rec>> rec(NL, std::vector<Rec>(kTmax));
  std::vector<std::vector<std::vector<int>>> ids_at(NL, std::vector<std::vector<int>>(kTmax));
  k::CsaRefSeq st(NL);
  std::vector<float> out(H);
  for (int t = 0; t < kTmax; ++t)
    for (int l = 0; l < NL; ++l) {
      const float *xt = &x[l][static_cast<size_t>(t) * H];
      k::CsaRefTrace tr;
      if (checked(t)) {
        k::csa_ref_step(s, l, m.w[l], xt, st, out.data(), &tr);
        rec[l][t] = Rec{out, tr.kv, tr.qr};
        ids_at[l][t] = tr.ids;
      } else {
        k::csa_ref_store(s, l, m.w[l], xt, st);
        k::csa_ref_select(s, l, m.w[l], xt, st);
      }
    }
  std::printf("  reference done\n");
  if (!fp) return;
  xenithium::Fabric &f = *fp;
  std::vector<Card> cs = make_cards(f, cards, s, kTmax);
  for (int l = 0; l < NL; ++l)
    if (s.layers[l].ratio && s.layers[l].kv_src == l)
      for (int c = 0; c < cards; ++c) upload_kv(f, c, cs[c], l, st.kv[l].rows.data(), st.kv[l].n_rows, k::kCsaRow);

  for (int l = 0; l < NL; ++l) {
    std::vector<LayerDev> lw = upload_layers(f, cs, s, l, m.w[l], codes[l]);
    for (const int N : kContexts) {
      const int P = N - 1;
      for (const int R : {1, 4, kR}) {
        for (int p0 = std::max(0, P - k::kCsaWin); p0 < P; p0 += kR) prep_step(cs, lw, s, l, x[l], p0, std::min(kR, P - p0));
        prep_step(cs, lw, s, l, x[l], P, R);
        const auto outs = decode_step(cs, lw, s, l, P, R, ids_at[l]);
        double worst = 0, worst_ll = 0;
        for (int j = 0; j < R; ++j) {
          worst = std::max(worst, rel_l2_bf(&outs[0][static_cast<size_t>(j) * H], rec[l][P + j].out.data(), H));
          worst_ll = std::max(worst_ll, rel_l2_bf(&outs[0][static_cast<size_t>(j) * H], &ll[l][static_cast<size_t>(P + j) * H], H));
        }
        expect(worst <= kOutRel, fmt("layer %d (ratio %d), context %d, %d row(s): out vs reference: max per-row rel L2 %.2e <= %.0e (vs llama.cpp %.2e)", l,
                                     s.layers[l].ratio, N, R, worst, kOutRel, worst_ll));
        if (cards > 1) expect(outs[0] == outs[1], fmt("layer %d, context %d, %d row(s): both cards' out bit-identical", l, N, R));
        if (R != kR) continue;
        for (size_t c = 0; c < cs.size(); ++c) {
          const auto ring = rd16(*cs[c].q, cs[c].win.rows, k::csa_win_elems());
          const auto qr = rd16(*cs[c].q, cs[c].sc.qr, static_cast<size_t>(kR) * s.q_rank);
          UlpCmp cw, cq;
          for (int j = 0; j < kR; ++j) {
            cw.add_row(&ring[static_cast<size_t>((P + j) % k::kCsaRing) * kD], rec[l][P + j].kv.data(), kD);
            cq.add_row(&qr[static_cast<size_t>(j) * s.q_rank], rec[l][P + j].qr.data(), s.q_rank);
          }
          expect(cw.bad == 0 && cq.bad == 0, fmt("layer %d, context %d, card %zu: window rows (worst %d ulps, %zu over) and qr (worst %d ulps, %zu over)", l,
                                                 N, c, cw.worst, cw.bad, cq.worst, cq.bad));
        }
      }
    }
    release_layers(f, lw);
  }
  release_cards(f, cs);
}

// ---------------------------------------------------------------- check 2: against llama.cpp on the real model
// One part of an irregular golden file: positions [pos0, pos0 + n_tokens), `bytes` at `offset`.
struct Part {
  long pos0 = 0, n_tokens = 0, offset = 0, bytes = 0;
};
// The parts[] of the entry `file` in INDEX.json (a small scan: the fields as the golden dump writes them).
std::vector<Part> index_parts(const std::string &json, const std::string &file) {
  std::vector<Part> v;
  const size_t a = json.find("\"file\": \"" + file + "\"");
  if (a == std::string::npos) throw std::runtime_error("INDEX.json: no entry " + file);
  const size_t e = json.find("\"name\"", a + 1);  // the next entry
  const size_t pa = json.find("\"parts\"", a);
  if (pa == std::string::npos || pa > e) return v;
  auto num = [&](size_t from, const char *key, size_t lim) -> long {
    const size_t q = json.find(std::string("\"") + key + "\"", from);
    if (q == std::string::npos || q > lim) throw std::runtime_error(std::string("INDEX.json: no ") + key + " in " + file);
    return std::strtol(json.c_str() + json.find(':', q) + 1, nullptr, 10);
  };
  size_t p = pa;
  while ((p = json.find("\"pos0\"", p + 1)) != std::string::npos && p < e) {
    const size_t lim = json.find('}', json.find("\"nbytes\"", p));
    v.push_back(Part{num(p, "pos0", lim), num(p, "n_tokens", lim), num(p, "offset", lim), num(p, "nbytes", lim)});
  }
  return v;
}

// The compressed rows of kv source `src` (llama.cpp's comp_latent: before the rope), roped with the comp table: row i
// stands for positions i ratio .., roped at position i ratio (csa_ref).
std::vector<float> real_rows(const std::string &dir, const std::string &json, const k::CsaShape &s, int src, int &n_rows) {
  const int R = s.layers[src].ratio;
  n_rows = kRealTokens / R;
  const std::string file = "comp_latent-" + std::to_string(src) + ".f32";
  std::vector<float> rows(static_cast<size_t>(n_rows) * kD);
  const auto parts = index_parts(json, file);
  if (parts.empty()) {
    rows = read_rows<float>(dir + "/" + file, n_rows * R, kD);  // ratio 1: one row per position
  } else {
    std::ifstream in(dir + "/" + file, std::ios::binary);
    int got = 0;
    for (const Part &pt : parts) {
      // the prompt part: rows of the blocks that closed in it; a decode part (1 token): the row of its block, valid only
      // when the token closes the block
      const long closes0 = pt.pos0, closes1 = pt.pos0 + pt.n_tokens;  // positions p with (p + 1) % R == 0 close row p / R
      const long n_in = pt.bytes / (kD * 4);
      for (long j = 0; j < n_in; ++j) {
        const long row = pt.n_tokens == 1 ? pt.pos0 / R : (closes0 + R - 1) / R + j;
        if (pt.n_tokens == 1 && (pt.pos0 + 1) % R) continue;
        if (row >= n_rows || (pt.n_tokens > 1 && (row + 1) * R > closes1)) continue;
        in.seekg(pt.offset + j * kD * 4);
        in.read(reinterpret_cast<char *>(&rows[static_cast<size_t>(row) * kD]), kD * 4);
        ++got;
      }
    }
    if (!in || got != n_rows) throw std::runtime_error(fmt("%s: %d of %d rows", file.c_str(), got, n_rows));
  }
  float c[k::kCsaRot / 2], sn[k::kCsaRot / 2];
  for (int i = 0; i < n_rows; ++i) {
    k::csa_rope_cs(s.rope_comp, i * R, c, sn);
    float *v = &rows[static_cast<size_t>(i) * kD + kD - k::kCsaRot];
    for (int j = 0; j < k::kCsaRot / 2; ++j) {
      const double x0 = v[2 * j], x1 = v[2 * j + 1];
      v[2 * j] = static_cast<float>(x0 * c[j] - x1 * sn[j]);
      v[2 * j + 1] = static_cast<float>(x0 * sn[j] + x1 * c[j]);
    }
  }
  return rows;
}

// Host rmsnorm(W x) * norm of row p (W [n][H], x rounded to bf16), in double; rope: the roped kv row (the last 64 dims
// rotated at p), else null.
std::vector<float> host_norm_row(const float *W, const float *norm, int n, const std::vector<float> &x, int p, int H, float eps, const k::CsaRope *rope) {
  std::vector<double> a(n);
  double ss = 0;
  for (int o = 0; o < n; ++o) {
    double acc = 0;
    const float *w = W + static_cast<size_t>(o) * H;
    for (int i = 0; i < H; ++i) acc += w[i] * static_cast<double>(bfr(x[static_cast<size_t>(p) * H + i]));
    a[o] = acc;
    ss += acc * acc;
  }
  const double inv = 1.0 / std::sqrt(ss / n + eps);
  std::vector<float> v(n);
  for (int o = 0; o < n; ++o) v[o] = static_cast<float>(a[o] * inv * norm[o]);
  if (rope) {
    float c[k::kCsaRot / 2], sn[k::kCsaRot / 2];
    k::csa_rope_cs(*rope, p, c, sn);
    float *r = v.data() + n - k::kCsaRot;
    for (int j = 0; j < k::kCsaRot / 2; ++j) {
      const double x0 = r[2 * j], x1 = r[2 * j + 1];
      r[2 * j] = static_cast<float>(x0 * c[j] - x1 * sn[j]);
      r[2 * j + 1] = static_cast<float>(x0 * sn[j] + x1 * c[j]);
    }
  }
  return v;
}

// Host qr (rmsnorm(W_qa x) * q_norm, in double) of rows p0 .. p0 + R - 1 against llama.cpp's qr_norm: max per-row rel L2.
double host_qr_err(const float *W, const float *qn, const std::vector<float> &x, bool round_x, const std::vector<float> &lqr, int p0, int R, int QR,
                   int H, float eps) {
  double worst = 0;
  std::vector<double> xv(H), a(QR);
  std::vector<float> q(QR);
  for (int j = 0; j < R; ++j) {
    for (int i = 0; i < H; ++i) {
      const float v = x[static_cast<size_t>(p0 + j) * H + i];
      xv[i] = round_x ? bfr(v) : v;
    }
    double ss = 0;
    for (int o = 0; o < QR; ++o) {
      double acc = 0;
      const float *w = W + static_cast<size_t>(o) * H;
      for (int i = 0; i < H; ++i) acc += w[i] * xv[i];
      a[o] = acc;
      ss += acc * acc;
    }
    const double inv = 1.0 / std::sqrt(ss / QR + eps);
    for (int o = 0; o < QR; ++o) q[o] = static_cast<float>(a[o] * inv * qn[o]);
    worst = std::max(worst, rel_l2(q.data(), &lqr[static_cast<size_t>(p0 + j) * QR], QR));
  }
  return worst;
}

void check2(xenithium::Fabric *fp, int cards) {
  const char *re = std::getenv("XEN_CSA_REAL");
  const char *ae = std::getenv("XEN_CSA_ATTN3K");
  if (!re || !*re || !ae || !*ae) {
    std::printf("[SKIP] check 2: set XEN_CSA_REAL (the real GGUF) and XEN_CSA_ATTN3K (its golden folder)\n");
    return;
  }
  const std::string gguf = re, dir = ae;
  std::ifstream ji(dir + "/INDEX.json");
  if (!std::ifstream(gguf) || !ji) {
    std::printf("[SKIP] check 2: no %s or %s/INDEX.json\n", gguf.c_str(), dir.c_str());
    return;
  }
  const std::string json((std::istreambuf_iterator<char>(ji)), std::istreambuf_iterator<char>());
  const auto g = GgufModel::open(gguf);
  const k::CsaShape s = load_model(g, -2).s;
  const int H = s.hidden, QR = s.q_rank;
  std::printf("check 2: %s, layers 2 8 14 20 24, %d card(s)%s\n", gguf.c_str(), cards, fp ? "" : ", host part only");
  std::vector<Card> cs;
  if (fp) cs = make_cards(*fp, cards, s, kRealTokens);
  std::vector<int> uploaded;
  struct Ctx {
    int P, R;
  };
  const Ctx ctxs[] = {{99, kR}, {1499, kR}, {3000, 8}};
  for (const int l : kRealLayers) {
    const k::CsaLayer &L = s.layers[l];
    Model m = load_model(g, l);
    const std::vector<float> qa0(m.w[l].q_a, m.w[l].q_a + static_cast<size_t>(QR) * H);  // the GGUF values (before int8)
    const Codes cd = quantise(s, m.w[l], cards);
    const std::string ls = std::to_string(l);
    std::vector<float> x = read_rows<float>(dir + "/attn_norm-" + ls + ".f32", kRealTokens, H);
    const auto ll = read_rows<float>(dir + "/attn_out-" + ls + ".f32", kRealTokens, H);
    const auto lqr = read_rows<float>(dir + "/qr_norm-" + ls + ".f32", kRealTokens, QR);
    for (const int p0 : {99, 1499})  // where the prep stage differs from llama.cpp: the weights or x's rounding (host, information)
      std::printf("  layer %d rows %d..%d: host qr vs llama.cpp: GGUF W + fp32 x %.2e, GGUF W + bf16 x %.2e, int8 W + bf16 x %.2e\n", l, p0, p0 + kR - 1,
                  host_qr_err(qa0.data(), m.w[l].q_norm, x, false, lqr, p0, kR, QR, H, s.eps),
                  host_qr_err(qa0.data(), m.w[l].q_norm, x, true, lqr, p0, kR, QR, H, s.eps),
                  host_qr_err(m.w[l].q_a, m.w[l].q_norm, x, true, lqr, p0, kR, QR, H, s.eps));
    const auto lkv = read_rows<float>(dir + "/kv-" + ls + ".f32", kRealTokens, kD);
    std::vector<std::vector<int>> ids_at(kRealTokens);
    if (L.ratio) {
      const auto top = read_rows<int32_t>(dir + "/idx_top_k-" + ls + ".i32", kRealTokens, s.top_k);
      for (int p = 0; p < kRealTokens; ++p) {
        const int nv = (p + 1) / L.ratio;
        for (int j = 0; j < s.top_k; ++j) {
          const int id = top[static_cast<size_t>(p) * s.top_k + j];
          if (id >= 0 && id < nv) ids_at[p].push_back(id);
        }
        std::sort(ids_at[p].begin(), ids_at[p].end());
        ids_at[p].erase(std::unique(ids_at[p].begin(), ids_at[p].end()), ids_at[p].end());
      }
      if (std::find(uploaded.begin(), uploaded.end(), L.kv_src) == uploaded.end()) {
        int n_rows = 0;
        const auto rows = real_rows(dir, json, s, L.kv_src, n_rows);
        std::printf("  layer %d: kv source %d, %d compressed rows, %zu selected at row 3007\n", l, L.kv_src, n_rows, ids_at[3007].size());
        for (int c = 0; c < cards && fp; ++c) upload_kv(*fp, c, cs[c], L.kv_src, rows.data(), n_rows, kD);
        uploaded.push_back(L.kv_src);
      }
    }
    if (!fp) continue;
    xenithium::Fabric &f = *fp;
    std::vector<LayerDev> lw = upload_layers(f, cs, s, l, m.w[l], cd);
    for (const Ctx &cx : ctxs) {
      const int P = cx.P, R = cx.R;
      for (int p0 = std::max(0, P - k::kCsaWin); p0 < P; p0 += kR) prep_step(cs, lw, s, l, x, p0, std::min(kR, P - p0));
      prep_step(cs, lw, s, l, x, P, R);
      // prep stage: the device's qr and window rows against the host with the same int8 weights (gate; llama.cpp quantises
      // x to 8 bits per 32 values in its Q8_0 products, so its qr_norm and kv differ by up to 8e-2 even from the exact
      // GGUF product: printed)
      {
        const auto ring = rd16(*cs[0].q, cs[0].win.rows, k::csa_win_elems());
        const auto qr = rd16(*cs[0].q, cs[0].sc.qr, static_cast<size_t>(R) * QR);
        double wq = 0, wk = 0;
        UlpCmp cq, cw;
        for (int j = 0; j < R; ++j) {
          const uint16_t *dq = &qr[static_cast<size_t>(j) * QR], *dk = &ring[static_cast<size_t>((P + j) % k::kCsaRing) * kD];
          cq.add_row(dq, host_norm_row(m.w[l].q_a, m.w[l].q_norm, QR, x, P + j, H, s.eps, nullptr).data(), QR);
          cw.add_row(dk, host_norm_row(m.w[l].kv, m.w[l].kv_norm, kD, x, P + j, H, s.eps, L.ratio ? &s.rope_comp : &s.rope_plain).data(), kD);
          wq = std::max(wq, rel_l2_bf(dq, &lqr[static_cast<size_t>(P + j) * QR], QR));
          wk = std::max(wk, rel_l2_bf(dk, &lkv[static_cast<size_t>(P + j) * kD], kD));
        }
        expect(cq.bad == 0 && cw.bad == 0, fmt("layer %d (ratio %d), rows %d..%d: prep vs host int8: qr (worst %d ulps, %zu over), window rows (worst %d ulps, "
                                               "%zu over); vs llama.cpp (printed): qr %.2e, window rows %.2e",
                                               l, L.ratio, P, P + R - 1, cq.worst, cq.bad, cw.worst, cw.bad, wq, wk));
      }
      // e2e: the device's own qr and window
      const auto e2e = decode_step(cs, lw, s, l, P, R, ids_at);
      // core: llama.cpp's qr_norm and kv rows put into sc.qr and the window
      {
        std::vector<uint16_t> qb(static_cast<size_t>(R) * QR);
        for (size_t i = 0; i < qb.size(); ++i) qb[i] = k::bf16_bits(lqr[static_cast<size_t>(P) * QR + i]);
        std::vector<uint16_t> ring(k::csa_win_elems(), 0xA5A5);
        for (int p = std::max(0, P + R - k::kCsaRing); p < P + R; ++p)
          for (int j = 0; j < kD; ++j) ring[static_cast<size_t>(p % k::kCsaRing) * kD + j] = k::bf16_bits(lkv[static_cast<size_t>(p) * kD + j]);
        for (auto &d : cs) {
          d.q->memcpy(d.sc.qr, qb.data(), qb.size() * 2);
          d.q->memcpy(d.win.rows, ring.data(), ring.size() * 2);
          d.q->wait_and_throw();
        }
      }
      const auto core = decode_step(cs, lw, s, l, P, R, ids_at);
      double wc = 0, we = 0;
      for (int j = 0; j < R; ++j) {
        wc = std::max(wc, rel_l2_bf(&core[0][static_cast<size_t>(j) * H], &ll[static_cast<size_t>(P + j) * H], H));
        we = std::max(we, rel_l2_bf(&e2e[0][static_cast<size_t>(j) * H], &ll[static_cast<size_t>(P + j) * H], H));
      }
      expect(wc <= kCoreRel, fmt("layer %d (ratio %d), rows %d..%d (%zu selected at the last): core out vs llama.cpp: %.2e <= %.0e (e2e %.2e)", l, L.ratio,
                                 P, P + R - 1, ids_at[P + R - 1].size(), wc, kCoreRel, we));
      if (cards > 1) expect(core[0] == core[1] && e2e[0] == e2e[1], fmt("layer %d, rows %d..: both cards' out bit-identical", l, P));
    }
    release_layers(f, lw);
  }
  if (fp) release_cards(*fp, cs);
}

// ---------------------------------------------------------------- bench: the time limits (XEN_CSA_CHECKS with "b", 1 card)
// The real model's shape (XEN_CSA_REAL's header) with one card's part at TP2 on one device: 32 q heads, 4 output groups,
// the k slice of attn_output_b. The one-card pair_reduce (fp32 -> bf16) stands for the two-card sum (as bench_mla).
// Random weights (the times do not depend on the values): int8 attention matrices, bf16 index weights. One
// row at position N - 1 (context N = 4,096 and 70,000) with a full window and every compressed row of the context in the
// caches:
//   layer 10  ratio 2, no source (kv and selection of layer 8: 512 random rows of N / 2): csa_prep + csa_decode
//   layer 20  ratio 1, kv, index and candidate source: csa_prep + csa_index + csa_decode
// Per layer and context: 20 warm-up calls, then 200 timed calls. Limits (one Arc Pro B70 at a 200 W cap), context 4,096:
// the wall time per call <= 220 us (layer 10), <= 270 us (layer 20). Check 3 (time part): layer 10 at 70,000 <= its time
// at 4,096 x 1.1 + 5 us (no growth at a layer that is no source). Printed: the median device span, the median of each
// kernel.
double ev_us(const sycl::event &e, double &start) {
  try {
    const auto a = e.get_profiling_info<sycl::info::event_profiling::command_start>();
    const auto b = e.get_profiling_info<sycl::info::event_profiling::command_end>();
    if (a == 0 && b == 0) return -1;
    start = static_cast<double>(a) * 1e-3;
    return static_cast<double>(b - a) * 1e-3;
  } catch (const std::exception &) {
    return -1;  // a launch that did not run
  }
}
double median(std::vector<double> v) {
  if (v.empty()) return -1;
  std::sort(v.begin(), v.end());
  return v[v.size() / 2];
}

void bench(xenithium::Fabric &f) {
  const char *re = std::getenv("XEN_CSA_REAL");
  if (!re || !*re) {
    std::printf("[SKIP] bench: set XEN_CSA_REAL (the real GGUF)\n");
    return;
  }
  const std::string gguf = re;
  const auto g = GgufModel::open(gguf);
  k::CsaShape s = load_model(g, -2).s;
  s.heads /= 2;  // one card's part at TP2
  s.groups /= 2;
  constexpr int kMaxN = 70000, kWarm = 20, kReps = 200;
  constexpr int kIH = k::kCsaIdxHeads, kID = k::kCsaIdxDim;
  const int H = s.hidden, QR = s.q_rank, NL = static_cast<int>(s.layers.size());
  const int ng = s.groups, OK = k::kCsaHeadGroup * kD;
  std::printf("bench: %s, hidden %d, q_rank %d, %d q heads, %d groups x %d (one card at TP2), 1 row\n", gguf.c_str(), H, QR, s.heads, ng,
              s.o_rank);
  Card d = make_card(f, 0, 1, s, kMaxN + kR);
  auto &m = d.mem;
  std::mt19937 rng(77);
  std::normal_distribution<float> nd(0.f, 1.f);
  auto i8 = [&](int n, int kk) {
    std::vector<int8_t> c(static_cast<size_t>(n) * kk);
    std::uniform_int_distribution<int> u(-127, 127);
    for (auto &v : c) v = static_cast<int8_t>(u(rng));
    const std::vector<float> sc(n, 1.f / (127.f * std::sqrt(static_cast<float>(kk))));
    return dense_i8(f, 0, c.data(), sc.data(), n, kk, m);
  };
  auto bits = [&](size_t n, float sd) {
    std::vector<uint16_t> b(n);
    for (auto &v : b) v = k::bf16_bits(sd * nd(rng));
    return b;
  };
  auto bf = [&](int n, int kk) {
    const auto b = bits(static_cast<size_t>(n) * kk, 1.f / std::sqrt(static_cast<float>(kk)));
    std::vector<uint16_t> packed(k::dense_packed_elems(n, kk));
    k::pack_dense_bf16(b.data(), n, kk, packed.data());
    return k::DenseWeights{upn(f, 0, packed.data(), packed.size(), m), nullptr, k::DenseKind::bf16, n, kk};
  };
  const std::vector<float> ones(std::max(QR, kD), 1.f), zeros(s.heads, 0.f);
  k::CsaWeights w;
  w.a = i8(QR + kD, H);
  w.qb = i8(s.heads * kD, QR);
  w.oa = i8(ng * s.o_rank, OK);
  w.ob = i8(H, ng * s.o_rank);
  w.q_norm = upn(f, 0, ones.data(), static_cast<size_t>(QR), m);
  w.kv_norm = upn(f, 0, ones.data(), static_cast<size_t>(kD), m);
  w.sinks = upn(f, 0, zeros.data(), zeros.size(), m);
  w.rope = d.rope_comp;
  w.rope_positions = d.rope_n;
  const size_t wbytes = static_cast<size_t>(QR + kD) * H + static_cast<size_t>(s.heads) * kD * QR + static_cast<size_t>(ng) * s.o_rank * OK +
                        static_cast<size_t>(H) * ng * s.o_rank;
  {
    const auto x = bits(static_cast<size_t>(kR) * H, 1.f), win = bits(k::csa_win_elems(), 1.f);
    d.q->memcpy(d.x, x.data(), x.size() * 2);
    d.q->memcpy(d.win.rows, win.data(), win.size() * 2).wait();
  }
  // the caches of the kv sources 8 and 20: kMaxN / ratio rows (+ 1 page), pages shuffled into a pool of twice that
  std::vector<k::CsaKv> kvs(NL);
  for (const int l : {8, 20}) {
    const int lp = kMaxN / s.layers[l].ratio / k::kCsaPage + 1, pp = 2 * lp;
    std::vector<int32_t> all(pp);
    std::iota(all.begin(), all.end(), 0);
    std::shuffle(all.begin(), all.end(), rng);
    const std::vector<int32_t> pages(all.begin(), all.begin() + lp);
    const auto lat = bits(static_cast<size_t>(pp) * k::csa_page_lat_elems(), 1.f), ik = bits(static_cast<size_t>(pp) * k::csa_page_ik_elems(), 1.f);
    k::CsaKv &kv = kvs[l];
    kv.lat = reinterpret_cast<bf16 *>(upn(f, 0, lat.data(), lat.size(), m));
    kv.ik = reinterpret_cast<bf16 *>(upn(f, 0, ik.data(), ik.size(), m));
    kv.pages = upn(f, 0, pages.data(), pages.size(), m);
    kv.max_rows = lp * k::kCsaPage;
    if (s.layers[l].ratio == 2) {
      const size_t of = static_cast<size_t>(k::kCsaOpen) * 2 * kD;
      kv.open = static_cast<float *>(dev(f, 0, of * 4, m));
      d.q->memset(kv.open, 0, of * 4).wait();
    }
  }
  std::vector<k::CsaSel> sels(NL);
  sels[8] = d.sel;
  // csa_index's weights and scratch for layer 20
  k::CsaIndexWeights iw;
  iw.x = bf(k::csa_index_x_rows(s, 20), H);
  iw.iqb = bf(kIH * kID, QR);
  const auto ikw = bits(static_cast<size_t>(kID) * kD, 1.f / std::sqrt(static_cast<float>(kD)));
  iw.ik = reinterpret_cast<const bf16 *>(upn(f, 0, ikw.data(), ikw.size(), m));
  iw.c_norm = upn(f, 0, ones.data(), static_cast<size_t>(kD), m);
  iw.ik_norm = upn(f, 0, ones.data(), static_cast<size_t>(kID), m);
  iw.rope = d.rope_comp;
  iw.rope_positions = d.rope_n;
  const size_t ibytes = static_cast<size_t>(k::csa_index_x_rows(s, 20)) * H * 2 + static_cast<size_t>(kIH) * kID * QR * 2;
  {
    k::CsaSel &se = sels[20];
    se.ids = static_cast<int32_t *>(dev(f, 0, static_cast<size_t>(kR) * s.top_k * 4, m));
    se.n = static_cast<int32_t *>(dev(f, 0, kR * 4, m));
    se.blocks = static_cast<int32_t *>(dev(f, 0, static_cast<size_t>(kR) * s.cand_blocks * 4, m));
    se.nblocks = static_cast<int32_t *>(dev(f, 0, kR * 4, m));
  }
  k::CsaIndexScratch isc;
  isc.yx = static_cast<float *>(dev(f, 0, static_cast<size_t>(kR) * 1056 * 4, m));
  isc.yiq = static_cast<float *>(dev(f, 0, static_cast<size_t>(kR) * kIH * kID * 4, m));
  isc.score_stride = k::csa_score_stride(kvs[20].max_rows);
  isc.score = static_cast<uint32_t *>(dev(f, 0, static_cast<size_t>(kR) * isc.score_stride * 4, m));
  isc.cnt = static_cast<int32_t *>(dev(f, 0, kR * 4, m));
  isc.cand_key = static_cast<uint32_t *>(dev(f, 0, static_cast<size_t>(kR) * 16 * 512 * 4, m));
  isc.cand_id = static_cast<int32_t *>(dev(f, 0, static_cast<size_t>(kR) * 16 * 512 * 4, m));
  isc.cand_n = static_cast<int32_t *>(dev(f, 0, kR * 16 * 4, m));

  struct Ev {
    k::CsaEvents p, c;
    k::CsaIndexEvents i;
  };
  using EP = sycl::event k::CsaEvents::*;
  using EI = sycl::event k::CsaIndexEvents::*;
  const std::pair<const char *, EP> pst[] = {{"a", &k::CsaEvents::a}, {"prep", &k::CsaEvents::prep}};
  const std::pair<const char *, EI> ist[] = {{"ix.x", &k::CsaIndexEvents::x},           {"ix.store", &k::CsaIndexEvents::store},
                                             {"ix.iqb", &k::CsaIndexEvents::iqb},       {"ix.score", &k::CsaIndexEvents::score},
                                             {"ix.select", &k::CsaIndexEvents::select}, {"ix.chunked", &k::CsaIndexEvents::chunked}};
  const std::pair<const char *, EP> cst[] = {{"qb", &k::CsaEvents::qb}, {"attn", &k::CsaEvents::attn}, {"merge", &k::CsaEvents::merge},
                                             {"oa", &k::CsaEvents::oa}, {"ob", &k::CsaEvents::ob},     {"reduce", &k::CsaEvents::reduce}};
  double wall10_4k = 0;
  for (const int N : {4096, kMaxN}) {
    const int P = N - 1;
    const k::CsaStep st{d.pos, P + 1, 0, 0};
    {  // layer 8's selection for layer 10: 512 random rows of the N / 2 visible, ascending
      std::vector<int32_t> ids(N / 2);
      std::iota(ids.begin(), ids.end(), 0);
      std::shuffle(ids.begin(), ids.end(), rng);
      ids.resize(s.top_k);
      std::sort(ids.begin(), ids.end());
      const int32_t n = s.top_k;
      d.q->memcpy(sels[8].ids, ids.data(), ids.size() * 4);
      d.q->memcpy(sels[8].n, &n, 4);
      d.q->memcpy(d.pos, &P, 4).wait();
    }
    for (const int l : {10, 20}) {
      const k::CsaLayer &L = s.layers[l];
      const bool idx = k::csa_index_x_rows(s, l) > 0;
      auto run = [&] {
        Ev e;
        e.p = k::csa_prep(*d.q, s, d.tp, l, 1, d.x, w, d.win, st, d.sc);
        if (idx) e.i = k::csa_index(*d.q, s, l, 1, d.x, d.sc.qr, iw, kvs.data(), sels.data(), st, isc);
        e.c = k::csa_decode(*d.q, s, d.tp, l, 1, w, d.win, &kvs[L.kv_src], &sels[L.topk_src], st, d.sc, nullptr, 0, d.out);
        return e;
      };
      for (int i = 0; i < kWarm; ++i) run();
      d.q->wait_and_throw();
      std::vector<Ev> ev(kReps);
      const auto t0 = std::chrono::steady_clock::now();
      for (int i = 0; i < kReps; ++i) ev[i] = run();
      d.q->wait_and_throw();
      const double wall = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / kReps;
      std::vector<std::string> names;
      std::vector<std::vector<double>> per(std::size(pst) + std::size(ist) + std::size(cst));
      std::vector<double> span;
      for (int i = 0; i < kReps; ++i) {
        std::vector<sycl::event> es;
        for (const auto &x : pst) es.push_back(ev[i].p.*(x.second));
        for (const auto &x : ist) es.push_back(ev[i].i.*(x.second));
        for (const auto &x : cst) es.push_back(ev[i].c.*(x.second));
        double lo = 1e300, hi = -1e300;
        for (size_t j = 0; j < es.size(); ++j) {
          double start = 0;
          const double us = ev_us(es[j], start);
          if (us < 0) continue;
          per[j].push_back(us);
          lo = std::min(lo, start);
          hi = std::max(hi, start + us);
        }
        if (hi > lo) span.push_back(hi - lo);
      }
      for (const auto &x : pst) names.push_back(x.first);
      for (const auto &x : ist) names.push_back(x.first);
      for (const auto &x : cst) names.push_back(x.first);
      std::string line;
      for (size_t j = 0; j < per.size(); ++j) {
        const double md = median(per[j]);
        if (md >= 0) line += fmt(" %s %.1f", names[j].c_str(), md);
      }
      const int sel_rows = std::min(s.top_k, (P + 1) / L.ratio);
      const size_t cbytes = static_cast<size_t>(k::kCsaWin + sel_rows) * kD * 2 + (idx ? static_cast<size_t>((P + 1) / L.ratio) * kID * 2 : 0);
      const size_t bytes = wbytes + (idx ? ibytes : 0) + cbytes;
      const double limit = l == 10 ? 220 : 270;
      const char *role = idx ? ", kv + index + candidate source, csa_index included" : ", no source";
      std::printf("  context %d, layer %d: %.1f us per call (wall); device span median %.1f us; bytes per call %.2f MB (590 GB/s floor %.1f us); kernel "
                  "medians (us):%s\n", N, l, wall, median(span), bytes / 1e6, bytes / 590e9 * 1e6, line.c_str());
      if (N == 4096) {
        expect(wall <= limit, fmt("time: layer %d (ratio %d%s), context %d, 1 row: %.1f us per call (wall, %d calls) <= %.0f us", l, L.ratio, role, N,
                                  wall, kReps, limit));
        if (l == 10) wall10_4k = wall;
      } else if (l == 10) {
        expect(wall <= wall10_4k * 1.1 + 5, fmt("check 3: layer 10 (no source), context %d: %.1f us per call <= %.1f us (its time at 4,096 x 1.1 + 5)", N,
                                                wall, wall10_4k * 1.1 + 5));
      }
    }
  }
  for (void *p : d.mem) f.release(p);
}


// ---------------------------------------------------------------- check 3: the prefill attention of 4-row groups
void check3(xenithium::Fabric &f) {
  constexpr int kHq = 16, kRowsN = 16, kTop = 512, kGr = k::kCsaPfGroupRows, kList = kGr * kTop, kPg = 64, kKeys = kPg * k::kCsaPage;
  constexpr int kRing = k::kCsaRing, kSlot = 1, kCard = 1, kOld = 24, kPos = 2 * kKeys, kRot0 = kD - k::kCsaRot;
  auto &q = f.compute(0);
  std::vector<void *> mem;
  std::mt19937 rng(7);
  std::normal_distribution<float> nd(0.f, 1.f);
  k::CsaShape s;
  s.top_k = kTop;
  const auto rope = k::csa_rope_table(k::csa_rope_plain(10000.f), kPos);
  const auto normal = [&](size_t n, float scale) {
    std::vector<float> v(n);
    for (float &x : v) x = bfr(nd(rng) * scale);
    return v;
  };
  const auto to_bf = [](const std::vector<float> &v) {
    std::vector<uint16_t> b(v.size());
    for (size_t i = 0; i < v.size(); ++i) b[i] = k::bf16_bits(v[i]);
    return b;
  };
  const auto keys = normal(static_cast<size_t>(kKeys) * kD, 1.f);  // logical compressed rows
  const auto sinks = normal(static_cast<size_t>(2) * kHq, 2.f);
  std::vector<int32_t> pages(2 * kPg, 0);
  std::iota(pages.begin() + kPg, pages.end(), 0);
  std::shuffle(pages.begin() + kPg, pages.end(), rng);
  std::vector<float> phys(keys.size());
  for (int i = 0; i < kKeys; ++i)
    std::copy_n(&keys[static_cast<size_t>(i) * kD], kD,
                &phys[(static_cast<size_t>(pages[kSlot * kPg + i / k::kCsaPage]) * k::kCsaPage + i % k::kCsaPage) * kD]);
  const auto phys_b = to_bf(phys);
  k::CsaKv kv;
  kv.lat = reinterpret_cast<bf16 *>(upn(f, 0, phys_b.data(), phys_b.size(), mem));
  kv.pages = upn(f, 0, pages.data(), pages.size(), mem);
  kv.max_rows = kKeys;
  kv.slot_pages = kPg;
  k::CsaWeights w;
  w.sinks = upn(f, 0, sinks.data(), sinks.size(), mem);
  w.rope = upn(f, 0, rope.data(), rope.size(), mem);
  auto *ol = static_cast<bf16 *>(dev(f, 0, static_cast<size_t>(kRowsN) * kHq * kD * sizeof(bf16), mem));

  struct Case {
    int pos, ratio;
  };
  for (const Case c : {Case{100, 2}, Case{1012, 2}, Case{3001, 2}, Case{4000, 1}}) {
    const int pos_batch = c.pos - kOld;
    const auto win = normal(static_cast<size_t>(c.pos + kRowsN) * kD, 1.f);  // window rows by position
    const auto win_b = to_bf(win);
    std::vector<uint16_t> ring(static_cast<size_t>(2) * kRing * kD, 0x7fc0);  // NaN: a row that no query may read
    for (int p = std::max(0, pos_batch - kRing); p < pos_batch; ++p)
      std::copy_n(&win_b[static_cast<size_t>(p) * kD], kD, &ring[(static_cast<size_t>(kSlot) * kRing + p % kRing) * kD]);
    const auto yq = normal(static_cast<size_t>(kRowsN) * kHq * kD, 3.f);
    // Selections: every visible key, or 512 of a pool of 900 that the rows share.
    std::vector<std::vector<int32_t>> sel(kRowsN);
    std::vector<int32_t> pool((c.pos + 1) / c.ratio), n(kRowsN);
    std::iota(pool.begin(), pool.end(), 0);
    std::shuffle(pool.begin(), pool.end(), rng);
    if (pool.size() > 900) pool.resize(900);
    for (int r = 0; r < kRowsN; ++r) {
      const int nv = (c.pos + r + 1) / c.ratio;
      if (nv <= kTop) {
        sel[r].resize(nv);
        std::iota(sel[r].begin(), sel[r].end(), 0);
      } else {
        std::shuffle(pool.begin(), pool.end(), rng);
        sel[r].assign(pool.begin(), pool.begin() + std::min<int>(kTop, static_cast<int>(pool.size())));
        std::sort(sel[r].begin(), sel[r].end());
      }
      n[r] = static_cast<int32_t>(sel[r].size());
    }
    constexpr int kFirst = 3;  // the launch's first list
    std::vector<int32_t> u_ids(static_cast<size_t>(kFirst + kRowsN / kGr) * kList, 0), u_n(kFirst + kRowsN / kGr, 0);
    std::vector<uint8_t> u_mask(u_ids.size(), 0);
    for (int g = 0; g < kRowsN / kGr; ++g) {
      std::vector<uint8_t> m(kKeys, 0);
      for (int r = 0; r < kGr; ++r)
        for (int32_t id : sel[g * kGr + r]) m[id] |= static_cast<uint8_t>(1 << r);
      const size_t at = static_cast<size_t>(kFirst + g) * kList;
      int cnt = 0;
      for (int id = 0; id < kKeys; ++id)
        if (m[id]) {
          u_ids[at + cnt] = id;
          u_mask[at + cnt++] = m[id];
        }
      for (int t = cnt; t % 64; ++t) u_ids[at + t] = u_ids[at + cnt - 1];
      u_n[kFirst + g] = cnt;
    }
    std::vector<void *> tmp;
    k::CsaPfGroups g;
    g.hq = kHq;
    g.card = kCard;
    g.ratio = c.ratio;
    g.rows = kRowsN;
    g.pos_out = c.pos;
    g.pos_batch = pos_batch;
    g.slot = kSlot;
    g.ring_rows = kRing;
    g.win_ring = reinterpret_cast<const bf16 *>(upn(f, 0, ring.data(), ring.size(), tmp));
    g.win_batch = reinterpret_cast<const bf16 *>(upn(f, 0, &win_b[static_cast<size_t>(pos_batch) * kD], static_cast<size_t>(kOld + kRowsN) * kD, tmp));
    g.yq = upn(f, 0, yq.data(), yq.size(), tmp);
    g.ol = ol;
    g.sel_n = upn(f, 0, n.data(), n.size(), tmp);
    g.u_ids = upn(f, 0, u_ids.data(), u_ids.size(), tmp);
    g.u_masks = upn(f, 0, u_mask.data(), u_mask.size(), tmp);
    g.u_counts = upn(f, 0, u_n.data(), u_n.size(), tmp);
    g.u_max_keys = kList;
    g.first_union = kFirst;
    k::csa_pf_attn_groups(q, s, w, kv, g).wait_and_throw();
    const auto got = rd16(q, ol, static_cast<size_t>(kRowsN) * kHq * kD);
    double worst = 0;
    for (int r = 0; r < kRowsN; ++r) {
      const int p = c.pos + r;
      const float *cs = &rope[static_cast<size_t>(p) * k::kCsaRot];
      std::vector<const float *> ks;
      for (int t = std::max(0, p + 1 - k::kCsaWin); t <= p; ++t) ks.push_back(&win[static_cast<size_t>(t) * kD]);
      for (int32_t id : sel[r]) ks.push_back(&keys[static_cast<size_t>(id) * kD]);
      for (int h = 0; h < kHq; ++h) {
        std::vector<float> qv(&yq[(static_cast<size_t>(r) * kHq + h) * kD], &yq[(static_cast<size_t>(r) * kHq + h) * kD] + kD);
        for (int m = 0; m < k::kCsaRot / 2; ++m) {
          const float a = qv[kRot0 + 2 * m], b = qv[kRot0 + 2 * m + 1], co = cs[m], si = cs[k::kCsaRot / 2 + m];
          qv[kRot0 + 2 * m] = a * co - b * si;
          qv[kRot0 + 2 * m + 1] = a * si + b * co;
        }
        for (float &x : qv) x = bfr(x);
        std::vector<double> sc(ks.size()), o(kD, 0.0);
        const double sink = sinks[kCard * kHq + h];
        double mx = sink;
        for (size_t t = 0; t < ks.size(); ++t) {
          double d = 0;
          for (int i = 0; i < kD; ++i) d += static_cast<double>(qv[i]) * ks[t][i];
          sc[t] = d / std::sqrt(512.0);
          mx = std::max(mx, sc[t]);
        }
        double den = std::exp(sink - mx);
        for (size_t t = 0; t < ks.size(); ++t) {
          const double e = std::exp(sc[t] - mx);
          den += e;
          for (int i = 0; i < kD; ++i) o[i] += e * ks[t][i];
        }
        std::vector<float> want(kD);
        for (int i = 0; i < kD; ++i) want[i] = static_cast<float>(o[i] / den);
        for (int m = 0; m < k::kCsaRot / 2; ++m) {
          const float a = want[kRot0 + 2 * m], b = want[kRot0 + 2 * m + 1], co = cs[m], si = cs[k::kCsaRot / 2 + m];
          want[kRot0 + 2 * m] = a * co + b * si;
          want[kRot0 + 2 * m + 1] = b * co - a * si;
        }
        const double e = rel_l2_bf(&got[(static_cast<size_t>(r) * kHq + h) * kD], want.data(), kD);
        worst = std::isfinite(e) ? std::max(worst, e) : INFINITY;
      }
    }
    expect(worst <= 4e-3, fmt("prefill groups at position %d, ratio %d: worst relative L2 %.2e (limit 4e-3)", c.pos, c.ratio, worst));
    for (void *p : tmp) f.release(p);
  }
  for (void *p : mem) f.release(p);
}
}  // namespace

int main() {
  try {
    const char *ce = std::getenv("XEN_CSA_CARDS");
    const int cards = ce && *ce ? std::atoi(ce) : 2;
    if (cards != 1 && cards != 2) throw std::runtime_error("XEN_CSA_CARDS must be 1 or 2");
    const char *ke = std::getenv("XEN_CSA_CHECKS");
    const std::string checks = ke && *ke ? ke : "123";
    const char *de = std::getenv("XEN_CSA_DRY");
    if (de && *de == '1') {  // the host part alone (no device is opened): the reference, the golden files
      if (checks.find('1') != std::string::npos) check1(nullptr, cards);
      if (checks.find('2') != std::string::npos) check2(nullptr, cards);
    } else {
      const auto loader = xenithium::l0::Loader::open();
      if (loader.size() < static_cast<size_t>(cards)) throw std::runtime_error(fmt("XEN_CSA_CARDS = %d, but %zu card(s) are visible", cards, loader.size()));
      xenithium::Fabric f(loader, cards == 2 ? std::vector<size_t>{0, 1} : std::vector<size_t>{0});
      if (checks.find('1') != std::string::npos) check1(&f, cards);
      if (checks.find('2') != std::string::npos) check2(&f, cards);
      if (checks.find('3') != std::string::npos) check3(f);
      if (checks.find('b') != std::string::npos) {
        if (cards != 1) throw std::runtime_error("the bench (XEN_CSA_CHECKS b) runs on one card: XEN_CSA_CARDS=1");
        bench(f);
      }
    }
  } catch (const std::exception &e) {
    std::printf("[FAIL] exception: %s\n", e.what());
    ++g_failures;
  }
  if (g_failures) {
    std::printf("FAILED: %d failure(s)\n", g_failures);
    return 1;
  }
  std::printf("OK: 0 failure(s)\n");
  return 0;
}
