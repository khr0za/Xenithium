// Gate for the DeepSeek-V4.1 CSA index on the device (kernels/attention/csa_index.hpp: compressor, indexer,
// selection) against csa_ref with bf16_points. The compressor and indexer weights are bf16 on the device; the
// reference uses the same bf16 values. qr is the reference's (csa_prep is tested by test_csa).
//   golden  the 6-layer test model (scripts/ds41_mini_gguf.py: layers 0, 2, 3, 20, 24, 25, candidate_top_k_blocks 96)
//           with llama.cpp's attn_norm dumps as the block inputs (bf16), positions 0 .. T - 1 in steps of 32, 1, 7, 32,
//           3, 32, 2 rows (odd starts: the open block across steps)
//   long    synthetic index keys of 70,000 positions (real widths, cand_blocks 2048), 4 rows: the chunked select (more
//           than 16,384 rows), the candidate blocks and the selection inside them; plus the time at 4,096 positions
// Checks:
//   cache   every stored latent and index key within 2 bf16 ulps of the reference, or 2^-8 of the row's rms
//   select  device ids vs the reference ids: >= 99 % equal, and each row in one set only within 1e-4 (relative) of the
//           512th reference score; the candidate blocks likewise against the reference blocks' scores
//   cards   XEN_CSA_CARDS=1 (default), 2, 4 or 8. TP4/8 also check distributed selection against replicated scores.
//   XEN_CSA_CARD: with one card, the loader's device index (default 0).
//   XEN_CSA_LONG=N: the long test at N positions only (more than 262,144: the select past the chunk lists).
//   XEN_CSA_GGUF, XEN_CSA_GOLDEN as test_csa_host (unset: the golden test prints [SKIP]). XEN_CSA_TOKENS: only the
//   first N positions of the golden test.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <fstream>
#include <iterator>
#include <memory>
#include <numeric>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "xenithium/kernels/attention/csa_index.hpp"
#include "xenithium/kernels/attention/csa_ref.hpp"
#include "xenithium/kernels/pack.hpp"
#include "xenithium/model/gguf.hpp"
#include "xenithium/rt/fabric.hpp"
#include "xenithium/util/json.hpp"

namespace {
namespace k = xenithium::kernels;
using bf16 = sycl::ext::oneapi::bfloat16;

constexpr int kR = k::kCsaMaxRows;
constexpr int kLat = k::kCsaLat, kID = k::kCsaIdxDim, kIH = k::kCsaIdxHeads, kRow = k::kCsaRow;
constexpr int kUlps = 2;
constexpr double kTieRel = 1e-4;
constexpr double kScoreRel = 2e-2;  // device scores vs csa_ref, relative rms per row (bf16 index keys: rounding flips)

int g_failures = 0;
void expect(bool ok, const std::string &what) {
  std::printf("[%s] %s\n", ok ? "PASS" : "FAIL", what.c_str());
  std::fflush(stdout);
  if (!ok) ++g_failures;
}
template <typename... A>
std::string fmt(const char *f, A... a) {
  char b[640];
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

// ---------------------------------------------------------------- model
// The reference views and their owned fp32 buffers; the compressor and indexer matrices hold bf16 values.
struct Model {
  k::CsaShape s;
  std::vector<k::CsaRefWeights> w;
  std::vector<std::vector<float>> bufs;
  float *add(size_t n) {
    bufs.emplace_back(n);
    return bufs.back().data();
  }
  float *bf(size_t n) {  // a buffer the caller fills, rounded to bf16 by round_all()
    float *p = add(n);
    to_round.push_back({p, n});
    return p;
  }
  std::vector<std::pair<float *, size_t>> to_round;
  void round_all() {
    for (auto &[p, n] : to_round)
      for (size_t i = 0; i < n; ++i) p[i] = bfr(p[i]);
  }
};

struct Dump {
  struct Part {
    int64_t pos0 = 0, n = 0;
    size_t off = 0, bytes = 0;
  };
  std::vector<char> data;
  std::vector<Part> parts;
  const float *row(int64_t t) const {
    for (const Part &p : parts)
      if (t >= p.pos0 && t < p.pos0 + p.n) return reinterpret_cast<const float *>(data.data() + p.off) + (t - p.pos0) * static_cast<int64_t>(p.bytes / 4 / p.n);
    return nullptr;
  }
};
Dump load_dump(const xenithium::json::Value &index, const std::string &dir, const std::string &name, int layer) {
  Dump d;
  const auto *files = index.get_array("files");
  if (!files) return d;
  for (const auto &f : files->arr) {
    const auto *n = f.get_string("name");
    const auto *l = f.get("layer");
    const auto *occ = f.get("occurrence");
    if (!n || *n != name || !l || static_cast<int>(l->num) != layer || (occ && occ->num != 0)) continue;
    std::ifstream in(dir + "/" + *f.get_string("file"), std::ios::binary);
    d.data.assign(std::istreambuf_iterator<char>(in), {});
    const auto *reg = f.get("regular");
    if (reg && reg->b) {
      d.parts.push_back({0, static_cast<int64_t>(f.get_array("shape")->arr[0].num), 0, d.data.size()});
    } else if (const auto *parts = f.get_array("parts")) {
      for (const auto &p : parts->arr) {
        if (p.get("token_axis")->num < 0) continue;
        d.parts.push_back({static_cast<int64_t>(p.get("pos0")->num), static_cast<int64_t>(p.get("n_tokens")->num),
                           static_cast<size_t>(p.get("offset")->num), static_cast<size_t>(p.get("nbytes")->num)});
      }
    }
    break;
  }
  return d;
}

// The tensors csa_ref_store / csa_ref_select read, from the test GGUF.
Model load_model(const xenithium::model::GgufModel &g) {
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
  auto load = [&](const std::string &name, bool round) -> const float * {
    const auto *t = g.find(name);
    if (!t) return nullptr;
    float *p = round ? m.bf(static_cast<size_t>(t->numel())) : m.add(static_cast<size_t>(t->numel()));
    g.read_rows_f32(*t, 0, t->rows(), p);
    return p;
  };
  for (size_t l = 0; l < s.layers.size(); ++l) {
    const std::string b = "blk." + std::to_string(l) + ".";
    k::CsaRefWeights w;
    w.q_a = load(b + "attn_q_a.weight", false);
    w.q_norm = load(b + "attn_q_a_norm.weight", false);
    w.kv = load(b + "attn_kv.weight", false);
    w.kv_norm = load(b + "attn_kv_a_norm.weight", false);
    w.c_kv = load(b + "attn_compressor_kv.weight", true);
    w.c_gate = load(b + "attn_compressor_gate.weight", true);
    w.c_norm = load(b + "attn_compressor_norm.weight", false);
    w.ik = load(b + "indexer.attn_k.weight", true);
    w.ik_norm = load(b + "indexer.k_norm.weight", false);
    w.iq_b = load(b + "indexer.attn_q_b.weight", true);
    w.proj = load(b + "indexer.proj.weight", true);
    m.w.push_back(w);
  }
  m.round_all();
  return m;
}

std::vector<float> rope_table(const k::CsaRope &r, int n) {
  std::vector<float> t(static_cast<size_t>(n) * k::kCsaRot);
  for (int p = 0; p < n; ++p) k::csa_rope_cs(r, p, &t[static_cast<size_t>(p) * k::kCsaRot], &t[static_cast<size_t>(p) * k::kCsaRot + k::kCsaRot / 2]);
  return t;
}
std::vector<uint16_t> bits(const float *v, size_t n) {
  std::vector<uint16_t> b(n);
  for (size_t i = 0; i < n; ++i) b[i] = k::bf16_bits(v[i]);
  return b;
}

// ---------------------------------------------------------------- one card
struct Card {
  sycl::queue *q = nullptr;
  std::vector<k::CsaIndexWeights> w;
  std::vector<k::CsaKv> kv;
  std::vector<k::CsaSel> sel;
  std::vector<std::vector<int32_t>> pages;  // host copies of the page tables
  std::vector<int> pool_pages;
  k::CsaIndexScratch sc;
  bf16 *x = nullptr, *qr = nullptr;  // [layers][32][hidden], [layers][32][q_rank]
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
k::DenseWeights dense_bf16(xenithium::Fabric &f, int c, const std::vector<uint16_t> &b, int n, int kk, std::vector<void *> &mem) {
  std::vector<uint16_t> packed(k::dense_packed_elems(n, kk));
  k::pack_dense_bf16(b.data(), n, kk, packed.data());
  return k::DenseWeights{upn(f, c, packed.data(), packed.size(), mem), nullptr, k::DenseKind::bf16, n, kk};
}

// cap_pos: positions the caches hold. Page tables: a random map into a pool of twice the logical pages.
Card make_card(xenithium::Fabric &f, int c, const Model &m, int cap_pos) {
  Card d;
  d.q = &f.compute(c);
  const k::CsaShape &s = m.s;
  const int NL = static_cast<int>(s.layers.size()), H = s.hidden;
  auto &mem = d.mem;
  const std::vector<float> rope = rope_table(s.rope_comp, cap_pos);
  const float *rope_d = upn(f, c, rope.data(), rope.size(), mem);
  d.w.resize(NL);
  d.kv.resize(NL);
  d.sel.resize(NL);
  d.pages.resize(NL);
  d.pool_pages.assign(NL, 0);
  int max_rows = 64;
  for (int l = 0; l < NL; ++l) {
    const k::CsaLayer &L = s.layers[l];
    const k::CsaRefWeights &rw = m.w[l];
    k::CsaIndexWeights &w = d.w[l];
    w.rope = rope_d;
    w.rope_positions = cap_pos;
    const int xn = k::csa_index_x_rows(s, l);
    if (xn == 0) continue;
    std::vector<uint16_t> xw;
    auto app = [&](const float *t, int rows) {
      const auto b = bits(t, static_cast<size_t>(rows) * H);
      xw.insert(xw.end(), b.begin(), b.end());
    };
    if (L.kv_src == l) {
      app(rw.c_kv, kLat);
      if (L.ratio == 2) app(rw.c_gate, kLat);
      const auto ikb = bits(rw.ik, static_cast<size_t>(kID) * kLat);
      w.ik = reinterpret_cast<const bf16 *>(upn(f, c, ikb.data(), ikb.size(), mem));
      w.c_norm = upn(f, c, rw.c_norm, kLat, mem);
      w.ik_norm = upn(f, c, rw.ik_norm, kID, mem);
      const int rows = (cap_pos / L.ratio + k::kCsaPage - 1) / k::kCsaPage * k::kCsaPage, lp = rows / k::kCsaPage;
      max_rows = std::max(max_rows, rows);
      d.pool_pages[l] = 2 * lp;
      std::vector<int32_t> all(d.pool_pages[l]);
      std::iota(all.begin(), all.end(), 0);
      std::shuffle(all.begin(), all.end(), std::mt19937(91 + l));
      d.pages[l].assign(all.begin(), all.begin() + lp);
      const size_t P = d.pool_pages[l];
      k::CsaKv &kv = d.kv[l];
      kv.lat = static_cast<bf16 *>(dev(f, c, P * k::kCsaPage * kLat * 2, mem));
      kv.ik = static_cast<bf16 *>(dev(f, c, P * k::kCsaPage * kID * 2, mem));
      d.q->memset(kv.lat, 0xA5, P * k::kCsaPage * kLat * 2);
      d.q->memset(kv.ik, 0xA5, P * k::kCsaPage * kID * 2);
      if (L.ratio == 2) {
        const size_t of = static_cast<size_t>(k::kCsaOpen) * 2 * kLat;
        kv.open = static_cast<float *>(dev(f, c, of * 4, mem));
        d.q->memset(kv.open, 0xFF, of * 4);
      }
      kv.pages = upn(f, c, d.pages[l].data(), d.pages[l].size(), mem);
      kv.max_rows = rows;
      kv.slot_pages = 0;
    }
    if (L.topk_src == l) {
      app(rw.proj, kIH);
      const auto qb = bits(rw.iq_b, static_cast<size_t>(kIH) * kID * s.q_rank);
      w.iqb = dense_bf16(f, c, qb, kIH * kID, s.q_rank, mem);
      k::CsaSel &se = d.sel[l];
      se.ids = static_cast<int32_t *>(dev(f, c, static_cast<size_t>(kR) * k::kCsaTopK * 4, mem));
      d.q->memset(se.ids, 0xff, static_cast<size_t>(kR) * k::kCsaTopK * 4);  // compare unused slots across cards too
      se.n = static_cast<int32_t *>(dev(f, c, kR * 4, mem));
      if (l == s.cand_src) {
        se.blocks = static_cast<int32_t *>(dev(f, c, static_cast<size_t>(kR) * s.cand_blocks * 4, mem));
        d.q->memset(se.blocks, 0xff, static_cast<size_t>(kR) * s.cand_blocks * 4);
        se.nblocks = static_cast<int32_t *>(dev(f, c, kR * 4, mem));
      }
    }
    w.x = dense_bf16(f, c, xw, xn, H, mem);
  }
  auto &sc = d.sc;
  sc.yx = static_cast<float *>(dev(f, c, static_cast<size_t>(kR) * 1056 * 4, mem));
  sc.yiq = static_cast<float *>(dev(f, c, static_cast<size_t>(kR) * kIH * kID * 4, mem));
  sc.score_stride = k::csa_score_stride(max_rows);
  sc.score = static_cast<uint32_t *>(dev(f, c, static_cast<size_t>(kR) * sc.score_stride * 4, mem));
  sc.cnt = static_cast<int32_t *>(dev(f, c, kR * 4, mem));
  sc.cand_key = static_cast<uint32_t *>(dev(f, c, static_cast<size_t>(kR) * 16 * 512 * 4, mem));
  sc.cand_id = static_cast<int32_t *>(dev(f, c, static_cast<size_t>(kR) * 16 * 512 * 4, mem));
  sc.cand_n = static_cast<int32_t *>(dev(f, c, kR * 16 * 4, mem));
  d.x = static_cast<bf16 *>(dev(f, c, static_cast<size_t>(NL) * kR * H * 2, mem));
  d.qr = static_cast<bf16 *>(dev(f, c, static_cast<size_t>(NL) * kR * s.q_rank * 2, mem));
  d.pos = static_cast<int32_t *>(dev(f, c, 64, mem));
  d.q->memset(d.x, 0, static_cast<size_t>(NL) * kR * H * 2).wait();
  return d;
}

// One step of `rows` rows at p0 on every card: x and qr of every layer, then csa_index layer by layer.
// after(l): called once every card has finished layer l (the scratch still holds layer l's scores).
void run_step(std::vector<Card> &cs, const Model &m, int p0, int rows, const std::vector<uint16_t> &xb, const std::vector<uint16_t> &qb,
              const std::function<void(int)> &after = {}) {
  const int NL = static_cast<int>(m.s.layers.size());
  for (auto &d : cs) {
    d.q->memcpy(d.x, xb.data(), xb.size() * 2);
    d.q->memcpy(d.qr, qb.data(), qb.size() * 2);
    d.q->memcpy(d.pos, &p0, 4);
  }
  for (int l = 0; l < NL; ++l) {
    for (auto &d : cs) {
      const k::CsaStep st{d.pos, p0 + rows, 0, 0};
      auto sc = d.sc;
      sc.keep_scores = true;  // judge() compares every score to the host reference
      k::csa_index(*d.q, m.s, l, rows, d.x + static_cast<size_t>(l) * kR * m.s.hidden, d.qr + static_cast<size_t>(l) * kR * m.s.q_rank, d.w[l],
                   d.kv.data(), d.sel.data(), st, sc);
    }
    if (after) {
      for (auto &d : cs) d.q->wait_and_throw();
      after(l);
    }
  }
  for (auto &d : cs) d.q->wait_and_throw();
}

// ---------------------------------------------------------------- checks
struct SelAcc {
  int64_t sets = 0, exact = 0, ids = 0, eq = 0, diff = 0, near = 0, bad_rows = 0, knock = 0;
  double worst = 0;
  // got: device ids (ascending); ref: reference ids; score: the reference scores (by id); tol: the row's measured score
  // difference (device vs reference), absolute. An id in one set only is a near-tie when its reference score is within
  // 2 tol + 1e-4 |kth| of the 512th reference score kth: the measured difference explains the swap. ties = false (a
  // candidate user whose candidate blocks differ from the reference's): a difference only counts as a knock-on set.
  void add(const int32_t *got, int n, const std::vector<int> &ref, const std::vector<float> &score, int nv, double tol = 0, bool ties = true) {
    ++sets;
    std::vector<int> dv(got, got + n);
    bool ok = n == static_cast<int>(ref.size());
    for (int i = 0; ok && i < n; ++i) ok = dv[i] >= 0 && dv[i] < nv && (i == 0 || dv[i - 1] < dv[i]);
    if (!ok) {
      if (bad_rows < 5) std::printf("  bad selection: n %d (want %zu), nv %d\n", n, ref.size(), nv);
      ++bad_rows;
      return;
    }
    std::vector<int> both, d;
    std::set_intersection(dv.begin(), dv.end(), ref.begin(), ref.end(), std::back_inserter(both));
    ids += n;
    eq += static_cast<int64_t>(both.size());
    if (both.size() == ref.size()) {
      ++exact;
      return;
    }
    if (!ties) {
      ++knock;
      return;
    }
    if (score.size() < static_cast<size_t>(nv)) {  // no reference scores to judge the difference by
      if (bad_rows < 5) std::printf("  selection differs and no reference scores (nv %d)\n", nv);
      ++bad_rows;
      return;
    }
    float kth = INFINITY;
    for (int r : ref) kth = std::min(kth, score[r]);
    std::set_symmetric_difference(dv.begin(), dv.end(), ref.begin(), ref.end(), std::back_inserter(d));
    const double ak = std::max(1e-30, std::fabs(static_cast<double>(kth)));
    for (int r : d) {
      const double gap = std::fabs(static_cast<double>(score[r]) - kth);
      ++diff;
      near += gap <= 2 * tol + kTieRel * ak;
      worst = std::max(worst, gap / ak);
    }
  }
  bool pass() const {
    return sets > 0 && bad_rows == 0 && (ids == 0 || static_cast<double>(eq) / ids >= 0.99) && near == diff && knock * 100 <= sets;
  }
  std::string text() const {
    return fmt("%lld sets (%lld exact), %lld of %lld ids equal (%.4f %%), %lld in one set only, %lld of them near-ties (worst gap %.2e of the "
               "512th score), %lld knock-on sets, %lld bad sets",
               static_cast<long long>(sets), static_cast<long long>(exact), static_cast<long long>(eq), static_cast<long long>(ids),
               ids ? 100.0 * eq / ids : 100.0, static_cast<long long>(diff), static_cast<long long>(near), worst, static_cast<long long>(knock),
               static_cast<long long>(bad_rows));
  }
};

// The reference's selection of one (row, layer).
struct RefSel {
  std::vector<int> ids, blocks;
  std::vector<float> score, bscore;
  int nv = 0;
};

// An order key of the score kernel back to the float.
float key_float(uint32_t k) {
  const uint32_t b = (k & 0x80000000u) ? (k ^ 0x80000000u) : ~k;
  float f;
  std::memcpy(&f, &b, 4);
  return f;
}
// The exact top-k of keys (ties: lowest index), ascending indices; every index when there are k or fewer.
std::vector<int> topk_keys(const std::vector<uint32_t> &key, int k) {
  std::vector<int> idx(key.size());
  std::iota(idx.begin(), idx.end(), 0);
  if (static_cast<int>(idx.size()) > k) {
    std::partial_sort(idx.begin(), idx.begin() + k, idx.end(), [&](int a, int b) { return key[a] != key[b] ? key[a] > key[b] : a < b; });
    idx.resize(k);
  }
  std::sort(idx.begin(), idx.end());
  return idx;
}

// The sums of one index layer over a test.
struct LayerAcc {
  SelAcc ids, blocks;
  int64_t sets = 0, topk_bad = 0, btopk_bad = 0, scored = 0;
  double worst_rel = 0, worst_abs = 0;
  bool pass() const { return sets > 0 && topk_bad == 0 && btopk_bad == 0 && worst_rel <= kScoreRel && ids.pass() && (blocks.sets == 0 || blocks.pass()); }
};

// One index layer l of one step, right after its csa_index (sc.score still holds this layer's scores). ref[r]: the
// reference of row r at layer l; cref[r]: at the candidate source (candidate users). Checks:
//   exact   the device's ids (and blocks) are the exact top-k of the device's own scores, bit for bit
//   scores  the device's scores vs the reference's: relative rms per row <= kScoreRel
//   ref     the device's ids (and blocks) vs the reference's (SelAcc, near-ties within the row's measured difference)
//   cards   every card's ids, n, blocks bit-identical with card 0's
void judge(std::vector<Card> &cs, const k::CsaShape &s, int l, int rows, const std::vector<const RefSel *> &ref, const std::vector<const RefSel *> &cref,
           LayerAcc &a, int64_t &card_diff) {
  const bool csrc = l == s.cand_src, cuse = s.cand_src >= 0 && l > s.cand_src;
  const int KB = s.cand_blocks, T = k::kCsaTopK, stride = cs[0].sc.score_stride;
  std::vector<std::vector<int32_t>> ids, n, blk, nb;
  for (auto &d : cs) {
    ids.push_back(rd(*d.q, d.sel[l].ids, static_cast<size_t>(rows) * T));
    n.push_back(rd(*d.q, d.sel[l].n, rows));
    if (csrc) {
      blk.push_back(rd(*d.q, d.sel[l].blocks, static_cast<size_t>(rows) * KB));
      nb.push_back(rd(*d.q, d.sel[l].nblocks, rows));
    }
  }
  for (size_t c = 1; c < cs.size(); ++c) card_diff += ids[c] != ids[0] || n[c] != n[0] || (csrc && (blk[c] != blk[0] || nb[c] != nb[0]));
  const auto cnt = rd(*cs[0].q, cs[0].sc.cnt, rows);
  const auto keys = rd(*cs[0].q, cs[0].sc.score, static_cast<size_t>(rows) * stride);
  // the score kernel runs (and writes cnt) only when a row of the step sees more than 512 rows
  int max_nv = 0;
  for (int r = 0; r < rows; ++r) max_nv = std::max(max_nv, ref[r]->nv);
  const bool launched = max_nv > T;
  std::vector<int32_t> cb, cnb;
  if (cuse) {
    cb = rd(*cs[0].q, cs[0].sel[s.cand_src].blocks, static_cast<size_t>(rows) * KB);
    cnb = rd(*cs[0].q, cs[0].sel[s.cand_src].nblocks, rows);
  }
  for (int r = 0; r < rows; ++r) {
    const RefSel &rs = *ref[r];
    const int nv = rs.nv;
    std::vector<int> idmap;  // scored entry -> row id
    if (cuse) {
      for (int i = 0; i < cnb[r]; ++i) {
        const int b = cb[static_cast<size_t>(r) * KB + i];
        for (int j = b * k::kCsaBlock; j < std::min(nv, (b + 1) * k::kCsaBlock); ++j) idmap.push_back(j);
      }
    } else {
      idmap.resize(nv);
      std::iota(idmap.begin(), idmap.end(), 0);
    }
    const int C = static_cast<int>(idmap.size());
    const bool scored = C > T;
    std::vector<uint32_t> kk(C, 0u);
    double err = 0, num = 0, den = 0;
    if (scored) {
      ++a.scored;
      for (int e = 0; e < C; ++e) {
        kk[e] = keys[static_cast<size_t>(r) * stride + e];
        const double rv = rs.score[idmap[e]], dd = key_float(kk[e]) - rv;
        err = std::max(err, std::fabs(dd));
        num += dd * dd;
        den += rv * rv;
      }
      a.worst_rel = std::max(a.worst_rel, den > 0 ? std::sqrt(num / den) : std::sqrt(num));
      a.worst_abs = std::max(a.worst_abs, err);
    }
    ++a.sets;
    std::vector<int32_t> want;
    for (int e : topk_keys(kk, T)) want.push_back(idmap[e]);
    const int32_t *got = &ids[0][static_cast<size_t>(r) * T];
    if ((launched && cnt[r] != C) || n[0][r] != static_cast<int>(want.size()) || !std::equal(want.begin(), want.end(), got)) {
      if (a.topk_bad < 3) std::printf("  layer %d nv %d: device ids are not the top-k of the device scores (cnt %d / %d, n %d / %zu)\n", l, nv, cnt[r], C, n[0][r], want.size());
      ++a.topk_bad;
    }
    const bool same_cand = !cuse || std::vector<int>(cb.begin() + static_cast<size_t>(r) * KB, cb.begin() + static_cast<size_t>(r) * KB + cnb[r]) == cref[r]->blocks;
    a.ids.add(got, n[0][r], rs.ids, rs.score, nv, err, same_cand);
    if (csrc && nv > 0) {
      const int nbk = (nv + k::kCsaBlock - 1) / k::kCsaBlock;
      std::vector<uint32_t> bk(nbk, 0u);
      if (nbk > KB)
        for (int b = 0; b < nbk; ++b) {
          if (b == nbk - 1) {
            bk[b] = 0xFFFFFFFFu;
            continue;
          }
          for (int j = 0; j < k::kCsaBlock; ++j) bk[b] = std::max(bk[b], kk[b * k::kCsaBlock + j]);
        }
      const auto wb = topk_keys(bk, KB);
      const int32_t *gb = &blk[0][static_cast<size_t>(r) * KB];
      if (nb[0][r] != static_cast<int>(wb.size()) || !std::equal(wb.begin(), wb.end(), gb)) {
        if (a.btopk_bad < 3) std::printf("  layer %d nv %d: device blocks are not the top blocks of the device scores\n", l, nv);
        ++a.btopk_bad;
      }
      a.blocks.add(gb, nb[0][r], rs.blocks, rs.bscore, nbk, err);
    }
  }
}
std::string layer_text(const LayerAcc &a) {
  return fmt("%lld sets, %lld scored: exact top-k of the device scores: %lld ids / %lld blocks wrong; scores vs csa_ref: worst row rel rms "
             "%.2e (bound %.0e), worst abs %.2e; ids vs csa_ref: %s",
             static_cast<long long>(a.sets), static_cast<long long>(a.scored), static_cast<long long>(a.topk_bad), static_cast<long long>(a.btopk_bad),
             a.worst_rel, kScoreRel, a.worst_abs, a.ids.text().c_str());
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

// The cache rows 0 .. n_rows - 1 of every kv source vs the reference rows; with 2 cards also bit-identical.
void check_cache_rows(std::vector<Card> &cs, const Model &m, const k::CsaRefSeq &st, int p0, const char *what);
void check_cache(std::vector<Card> &cs, const Model &m, const k::CsaRefSeq &st, const char *what) { check_cache_rows(cs, m, st, 0, what); }
// The rows that positions p0 .. closed (rows p0 / ratio .. n_rows - 1).
void check_cache_rows(std::vector<Card> &cs, const Model &m, const k::CsaRefSeq &st, int p0, const char *what) {
  const k::CsaShape &s = m.s;
  for (int l = 0; l < static_cast<int>(s.layers.size()); ++l) {
    if (s.layers[l].ratio == 0 || s.layers[l].kv_src != l) continue;
    const int n = st.kv[l].n_rows, i0 = p0 / s.layers[l].ratio;
    std::vector<std::vector<uint16_t>> rows(cs.size());  // [n][640] per card
    for (size_t c = 0; c < cs.size(); ++c) {
      auto &d = cs[c];
      const size_t P = d.pool_pages[l];
      const auto lat = rd(*d.q, reinterpret_cast<const uint16_t *>(d.kv[l].lat), P * k::kCsaPage * kLat);
      const auto ik = rd(*d.q, reinterpret_cast<const uint16_t *>(d.kv[l].ik), P * k::kCsaPage * kID);
      rows[c].resize(static_cast<size_t>(n) * kRow);
      for (int i = 0; i < n; ++i) {
        const size_t pr = static_cast<size_t>(d.pages[l][i / k::kCsaPage]) * k::kCsaPage + i % k::kCsaPage;
        std::copy_n(&lat[pr * kLat], kLat, &rows[c][static_cast<size_t>(i) * kRow]);
        std::copy_n(&ik[pr * kID], kID, &rows[c][static_cast<size_t>(i) * kRow + kLat]);
      }
    }
    UlpCmp cl, ck;
    for (int i = i0; i < n; ++i) {
      cl.add_row(&rows[0][static_cast<size_t>(i) * kRow], &st.kv[l].rows[static_cast<size_t>(i) * kRow], kLat);
      ck.add_row(&rows[0][static_cast<size_t>(i) * kRow + kLat], &st.kv[l].rows[static_cast<size_t>(i) * kRow + kLat], kID);
    }
    expect(n > i0 && cl.bad == 0 && ck.bad == 0,
           fmt("%s layer %d: %d compressed rows: latents worst %d ulp(s), %zu of %zu over the bound; index keys worst %d ulp(s), %zu of %zu over", what,
               l, n - i0, cl.worst, cl.bad, cl.n, ck.worst, ck.bad, ck.n));
    for (size_t c = 1; c < cs.size(); ++c) expect(rows[c] == rows[0], fmt("%s layer %d: card %zu's cache rows equal card 0's", what, l, c));
  }
}

// ---------------------------------------------------------------- golden test
void test_golden(std::vector<Card> &cs, const Model &m, const xenithium::json::Value &index, const std::string &dir, int T) {
  const k::CsaShape &s = m.s;
  const int NL = static_cast<int>(s.layers.size()), H = s.hidden, QR = s.q_rank;
  std::vector<Dump> xd(NL);
  for (int l = 0; l < NL; ++l) xd[l] = load_dump(index, dir, "attn_norm", l);
  k::CsaRefOpts opt;
  opt.bf16_points = true;
  k::CsaRefSeq st(NL);
  std::vector<LayerAcc> acc(NL);
  int64_t card_diff = 0;
  const int cycle[] = {32, 1, 7, 32, 3, 32, 2};
  std::vector<uint16_t> xb(static_cast<size_t>(NL) * kR * H), qb(static_cast<size_t>(NL) * kR * QR);
  std::vector<float> xf(H);
  std::vector<RefSel> ref(static_cast<size_t>(kR) * NL);  // the reference's selection of each (row, layer) of a step
  int steps = 0;
  for (int p0 = 0; p0 < T; ++steps) {
    const int rows = std::min(cycle[steps % 7], T - p0);
    for (int r = 0; r < rows; ++r) {
      const int p = p0 + r;
      for (int l = 0; l < NL; ++l) {
        const float *xr = xd[l].row(p);
        if (!xr) throw std::runtime_error(fmt("no attn_norm dump for layer %d position %d", l, p));
        uint16_t *xbr = &xb[(static_cast<size_t>(l) * kR + r) * H];
        for (int i = 0; i < H; ++i) {
          xbr[i] = k::bf16_bits(xr[i]);
          xf[i] = k::bf16_value(xbr[i]);
        }
        k::CsaRefTrace tr;
        k::csa_ref_store(s, l, m.w[l], xf.data(), st, &tr, opt);
        k::csa_ref_select(s, l, m.w[l], xf.data(), st, &tr, opt);
        const k::CsaLayer &L = s.layers[l];
        if (L.ratio == 0 || L.topk_src != l) continue;
        const auto qrb = bits(tr.qr.data(), QR);
        std::copy(qrb.begin(), qrb.end(), &qb[(static_cast<size_t>(l) * kR + r) * QR]);
        RefSel &rs = ref[static_cast<size_t>(r) * NL + l];
        rs.ids = st.sel[l].ids;
        rs.blocks = st.sel[l].blocks;
        rs.score = tr.score;
        rs.bscore = tr.bscore;
        rs.nv = (p + 1) / L.ratio;
      }
    }
    run_step(cs, m, p0, rows, xb, qb, [&](int l) {
      if (s.layers[l].ratio == 0 || s.layers[l].topk_src != l) return;
      std::vector<const RefSel *> rr(rows), cr(rows);
      for (int r = 0; r < rows; ++r) {
        rr[r] = &ref[static_cast<size_t>(r) * NL + l];
        cr[r] = s.cand_src >= 0 ? &ref[static_cast<size_t>(r) * NL + s.cand_src] : nullptr;
      }
      judge(cs, s, l, rows, rr, cr, acc[l], card_diff);
    });
    p0 += rows;
  }
  std::printf("  golden: %d positions in %d steps, %d layers\n", T, steps, NL);
  check_cache(cs, m, st, "golden");
  for (int l = 0; l < NL; ++l) {
    if (s.layers[l].ratio == 0 || s.layers[l].topk_src != l) continue;
    expect(acc[l].pass(), fmt("golden layer %d (ratio %d%s): %s", l, s.layers[l].ratio,
                              l == s.cand_src ? ", candidate source" : s.cand_src >= 0 && l > s.cand_src ? ", in the candidates" : "",
                              layer_text(acc[l]).c_str()));
    if (l == s.cand_src) std::printf("  golden layer %d: candidate blocks vs csa_ref: %s\n", l, acc[l].blocks.text().c_str());
  }
  if (cs.size() > 1) expect(card_diff == 0, fmt("golden: both cards' selections bit-identical (%lld differ)", static_cast<long long>(card_diff)));
}

// ---------------------------------------------------------------- long contexts (synthetic)
void check_index_plan() {
  for (int cards : {4, 8}) {
    bool ok = true;
    for (int rows = 1; rows <= 16; ++rows)
      for (int bound : {32, 512, 513, 2048, 2049, 4096, 4097, 8192, 8193, 16384}) {
        const bool local = rows < cards && bound <= (cards == 8 ? 8192 : 4096);
        for (int c = 0; c < cards; ++c) {
          const auto plan = k::csa_index_plan(rows, bound, c, cards);
          const bool split = !local && rows >= 4;
          const int first = split ? rows * (c % 4) / 4 : 0;
          const int end = split ? rows * (c % 4 + 1) / 4 : rows;
          ok &= plan.size == (local ? 1 : 4) && plan.rank == (local ? 0 : c % 4) &&
                plan.by_row == split && plan.first == first && plan.rows == end - first;
        }
      }
    expect(ok, fmt("TP%d small contexts replicate and each socket covers all query rows", cards));
  }
}

// Layer 4 reads the layer 3 cache without changing it. Keep the same visible
// rows across bounds to compare a direct list, a merge and a head split.
void check_segmented_index(xenithium::Fabric &f, std::vector<Card> &cs, k::CsaShape s) {
  constexpr int R = 16, T = k::kCsaTopK, Q = kIH * kID;
  s.cand_src = -1;
  std::vector<int32_t> rec(R * k::kSegRec);
  for (int r = 0; r < R; ++r) rec[r * k::kSegRec + k::kSegPos] = 2047 - r * 23;
  rec[2 * k::kSegRec + k::kSegSlot] = -1;
  rec[3 * k::kSegRec + k::kSegPos] = 30;
  std::mt19937 rng(1571);
  std::vector<int8_t> packed(k::dense_packed_elems(Q, s.q_rank));
  for (auto &v : packed) v = static_cast<int8_t>(int(rng() % 255) - 127);
  std::vector<float> scale(Q);
  for (int j = 0; j < Q; ++j) scale[j] = (1.f + j % 13) / 17003.f;
  for (int c = 0; c < static_cast<int>(cs.size()); ++c) {
    auto &d = cs[c];
    d.pos = upn(f, c, rec.data(), rec.size(), d.mem);
    d.w[4].iqb = {upn(f, c, packed.data(), packed.size(), d.mem), upn(f, c, scale.data(), scale.size(), d.mem),
                  k::DenseKind::i8, Q, s.q_rank};
  }
  auto run = [&](Card &d, int rows, int bound, k::CsaIndexScratch sc) {
    d.q->memset(d.sel[4].n, 0xff, rows * sizeof(int32_t));
    d.q->memset(d.sel[4].ids, 0xff, rows * T * sizeof(int32_t));
    k::csa_index(*d.q, s, 4, rows, d.x, d.qr, d.w[4], d.kv.data(), d.sel.data(), {d.pos, bound, k::kSegRec, 1}, sc);
  };
  auto &ref = cs.front();
  auto sc = ref.sc;
  sc.tp = {};
  sc.keep_scores = true;
  run(ref, R, 2048, sc);
  const auto ids = rd(*ref.q, ref.sel[4].ids, R * T);
  const auto n = rd(*ref.q, ref.sel[4].n, R);
  const auto keys = rd(*ref.q, sc.score, R * sc.score_stride);
  for (int r = 0; r < R; ++r)
    if (n[r] != (r == 2 ? 0 : r == 3 ? 31 : T)) throw std::runtime_error("CSA segmented reference count mismatch");
  for (int i = 0; i < T; ++i)
    if (ids[T + i] != i) throw std::runtime_error("CSA segmented ties must keep the lowest IDs");
  sc.keep_scores = false;
  sc.yiq = nullptr;  // the fused projection needs no FP32 round trip
  sc.cand_id = nullptr;
  ref.q->memset(sc.score, 0xff, keys.size() * sizeof(uint32_t));
  run(ref, 7, 2048, sc);
  const auto got_keys = rd(*ref.q, sc.score, 7 * sc.score_stride);
  bool exact = true;
  for (int r = 0; r < 7; ++r) {
    if (n[r] < T) continue;
    const int i = r * sc.score_stride, count = rec[r * k::kSegRec + k::kSegPos] + 1;
    exact &= std::equal(keys.begin() + i, keys.begin() + i + count, got_keys.begin() + i);
  }
  expect(exact, "Fused INT8 projection and RoPE preserve each segmented score key");

  // Restrict peer residency to the same four ranks as the shader writes.
  // The subgroup owns the IPC handles until every rank finishes its reads.
  std::vector<std::shared_ptr<void>> inboxes;
  std::vector<k::CsaIndexScratch> scratch;
  for (const auto &d : cs) {
    scratch.push_back(d.sc);
    scratch.back().yiq = nullptr;
  }
  for (size_t first = 0; first + 4 <= cs.size(); first += 4) {
    bool peer = true;
    for (size_t src = first; src < first + 4; ++src)
      for (size_t dst = first; dst < first + 4; ++dst)
        if (src != dst && !f.can_access(src, dst)) peer = false;
    if (!peer) continue;  // retain the shared host mailbox
    auto group = std::make_shared<xenithium::Fabric>(f, first, 4);
    const size_t bytes = k::csa_index_mail_bytes(4) / 4;
    for (int i = 0; i < 4; ++i) {
      auto *p = static_cast<uint32_t *>(group->alloc_mailbox(i, bytes, false));
      inboxes.emplace_back(p, [group](void *ptr) { group->release(ptr); });
      group->compute(i).memset(p, 0xff, bytes).wait_and_throw();
      for (int j = 0; j < 4; ++j) {
        auto &tp = scratch[first + j].tp;
        tp.host_mailbox = false;
        tp.mail = nullptr;
        tp.inbox[i] = p;
      }
    }
  }
  std::printf("  CSA segmented INT8 uses %zu device inboxes on %zu cards\n", inboxes.size(), cs.size());
  bool all_match = true;
  for (int rows = 1; rows <= R; ++rows) {
    for (int bound : {2048, 2049, 8193}) {
      if (rows > 4 && bound != 2048) continue;
      const bool single_list = rows == 1 && bound == 2048;
      if (single_list) ref.q->memset(ref.sc.cand_id, 0xff, T * sizeof(int32_t));
      for (size_t c = 0; c < cs.size(); ++c) run(cs[c], rows, bound, scratch[c]);
      for (auto &d : cs) d.q->wait_and_throw();
      if (single_list) {
        const auto unused = rd(*ref.q, ref.sc.cand_id, T);
        expect(std::all_of(unused.begin(), unused.end(), [](int32_t id) { return id == -1; }),
               "One 2048-row group writes final IDs without an intermediate list");
      }
      for (auto &d : cs) {
        if (d.sc.tp.error && rd(*d.q, d.sc.tp.error, 1)[0]) throw std::runtime_error("CSA index mailbox timeout");
        const auto got = rd(*d.q, d.sel[4].ids, rows * T);
        const auto count = rd(*d.q, d.sel[4].n, rows);
        bool same = std::equal(count.begin(), count.end(), n.begin());
        for (int r = 0; r < rows && same; ++r)
          same = std::equal(got.begin() + r * T, got.begin() + r * T + n[r], ids.begin() + r * T);
        if (!same) std::printf("  CSA segmented INT8 mismatch at R=%d bound=%d rank=%d\n", rows, bound, d.sc.tp.rank);
        all_match &= same;
      }
    }
  }
  expect(all_match, "Segmented INT8 IDs and counts match the full scorer on every card for R=1..16");
}

// Reuse the synthetic layer 3 cache. Each layer 4 query sees a different sorted list
// of 2,048 noncontiguous blocks. The newest block can be short. Row 1 ties all scores.
void check_fused(xenithium::Fabric &f, std::vector<Card> &cs, const k::CsaShape &s, int N) {
  constexpr int T = k::kCsaTopK, B = k::kCsaBlock, KB = k::kCsaMaxCandBlocks, chunk = 2048;
  const int p = N - kR, cards = static_cast<int>(cs.size());
  std::vector<int32_t> blocks(kR * KB), nb(kR, KB);
  std::mt19937 rng(984);
  std::normal_distribution<float> nd;
  std::vector<uint16_t> x(kR * s.hidden), qr(kR * s.q_rank);
  for (auto &v : x) v = k::bf16_bits(nd(rng));
  for (auto &v : qr) v = k::bf16_bits(nd(rng));
  std::fill_n(qr.begin() + s.q_rank, s.q_rank, 0);
  for (int r = 0; r < kR; ++r) {
    for (int b = 0; b < KB - 1; ++b) blocks[r * KB + b] = 3 * b + r;
    blocks[r * KB + KB - 1] = (p + r) / B;
  }
  for (auto &d : cs) {
    d.q->memcpy(d.pos, &p, sizeof(p));
    d.q->memcpy(d.x, x.data(), x.size() * 2);
    d.q->memcpy(d.qr, qr.data(), qr.size() * 2);
    d.q->memcpy(d.sel[3].blocks, blocks.data(), blocks.size() * 4);
    d.q->memcpy(d.sel[3].nblocks, nb.data(), nb.size() * 4);
  }
  auto run = [&](Card &d, int rows, bool reference) {
    auto sc = d.sc;
    sc.keep_scores = reference;
    if (!reference) sc.yiq = nullptr;
    k::csa_index(*d.q, s, 4, rows, d.x, d.qr, d.w[4], d.kv.data(), d.sel.data(), {d.pos, p + rows, 0, 0}, sc);
  };
  auto &ref = cs.front();
  run(ref, kR, true);
  const auto ids = rd(*ref.q, ref.sel[4].ids, kR * T);
  const auto n = rd(*ref.q, ref.sel[4].n, kR);
  const auto scores = rd(*ref.q, ref.sc.score, kR * ref.sc.score_stride);
  const auto cnt = rd(*ref.q, ref.sc.cnt, kR);
  // Isolate preparation and scoring before the local selector or TP
  // exchange runs. Without a candidate ID buffer the prepared scorer
  // emits every key. Poison the old scores so skipped writes cannot pass.
  {
    auto sc = ref.sc;
    sc.cand_id = nullptr;
    ref.q->memset(sc.score, 0xff, scores.size() * sizeof(uint32_t));
    k::csa_index(*ref.q, s, 4, kR, ref.x, ref.qr, ref.w[4], ref.kv.data(), ref.sel.data(), {ref.pos, N, 0, 0}, sc);
    const auto prepared = rd(*ref.q, sc.score, scores.size());
    bool same = true;
    for (int r = 0; r < kR && same; ++r) {
      const int begin = r * sc.score_stride;
      for (int j = 0; j < cnt[r]; ++j) {
        if (scores[begin + j] == prepared[begin + j]) continue;
        std::printf("  prepared row %d candidate %d: key %08x expected %08x\n", r, j, prepared[begin + j], scores[begin + j]);
        same = false;
        break;
      }
    }
    expect(same, "prepared scores match the replicated scorer bit for bit");
  }
  std::vector<int32_t> local_id(kR * 16 * T);
  std::vector<uint32_t> local_key(local_id.size());
  for (int r = 0; r < kR; ++r) {
    if (cnt[r] != (KB - 1) * B + (p + r) % B + 1 || n[r] != T) throw std::runtime_error("CSA reference candidate count mismatch");
    for (int begin = 0; begin < cnt[r]; begin += chunk) {
      const auto first = scores.begin() + r * ref.sc.score_stride + begin;
      int at = (r * 16 + begin / chunk) * T;
      for (int j : topk_keys(std::vector<uint32_t>(first, first + std::min(chunk, cnt[r] - begin)), T)) {
        const int e = begin + j;
        local_key[at] = first[j];
        local_id[at++] = blocks[r * KB + e / B] * B + e % B;
      }
    }
  }
  for (int i = 0; i < T; ++i)
    if (ids[T + i] != blocks[KB + i / B] * B + i % B) throw std::runtime_error("CSA tied scores must select the lowest row IDs");
  const bool distributed = cards == 4 || cards == 8;
  if (distributed) {
    const size_t bytes = k::csa_index_mail_bytes(cards);
    auto *mail = static_cast<uint32_t *>(f.alloc_mailbox(0, bytes, true));
    std::memset(mail, 0xff, bytes);
    ref.mem.push_back(mail);
    for (int c = 0; c < cards; ++c) {
      auto *error = static_cast<uint32_t *>(dev(f, c, 64, cs[c].mem));
      cs[c].q->memset(error, 0, 64);
      cs[c].sc.tp = {c, cards, mail, error};
    }
  }
  for (int rows : {1, 16, 64}) {
    for (auto &d : cs) {
      d.q->memset(d.sel[4].ids, 0xff, rows * T * 4);
      d.q->memset(d.sel[4].n, 0xff, rows * 4);
      // Poison the lists on each run. Only the first eight ID lists
      // per row are writable, even when all 2,048 tile scores tie.
      d.q->memset(d.sc.cand_id, 0xff, rows * 16 * T * sizeof(int32_t));
      run(d, rows, false);
    }
    for (auto &d : cs) d.q->wait_and_throw();
    for (int c = 0; c < cards; ++c) {
      auto &d = cs[c];
      if (distributed && rd(*d.q, d.sc.tp.error, 1)[0]) throw std::runtime_error("CSA index mailbox timeout");
      const auto got = rd(*d.q, d.sel[4].ids, rows * T);
      const auto count = rd(*d.q, d.sel[4].n, rows);
      const auto mismatch = std::mismatch(got.begin(), got.end(), ids.begin());
      if (mismatch.first != got.end()) {
        const int at = static_cast<int>(mismatch.first - got.begin());
        std::printf("  fused row %d output %d: id %d expected %d, count %d expected %d\n", at / T, at % T,
                    *mismatch.first, *mismatch.second, count[at / T], n[at / T]);
      }
      expect(std::equal(got.begin(), got.end(), ids.begin()) && std::equal(count.begin(), count.end(), n.begin()),
             fmt("fused R=%d card %d: top-512 IDs and counts match exactly", rows, c));
      const auto keys = rd(*d.q, d.sc.cand_key, rows * 16 * T);
      const auto idx = rd(*d.q, d.sc.cand_id, rows * 16 * T);
      const auto plan = k::csa_index_plan(rows, KB * B, d.sc.tp.rank, d.sc.tp.size);
      bool exact = true, bounded = true;
      for (int r = plan.first; r < plan.first + plan.rows; ++r) {
        const int i = r * 16 * T, end = i + KB * B / chunk * T;
        bounded &= std::all_of(idx.begin() + end, idx.begin() + i + 16 * T, [](int32_t id) { return id == -1; });
        for (int j = i; j < end; ++j) {
          if (keys[j] == local_key[j] && idx[j] == local_id[j]) continue;
          if (exact)
            std::printf("  fused row %d tile %d winner %d: key %08x id %d expected %08x id %d\n", r, (j - i) / T, j % T,
                        keys[j], idx[j], local_key[j], local_id[j]);
          exact = false;
          break;
        }
      }
      expect(exact, fmt("fused R=%d card %d: all local score keys and logical IDs match exactly", rows, c));
      expect(bounded, fmt("fused R=%d card %d: unused candidate ID lists remain untouched", rows, c));
    }
  }
  check_segmented_index(f, cs, s);
}

// Roles of the test model's layers (0, 2, 2, 1, 1, 1; kv sources 1, 3; index sources 1, 3, 4; candidate source 3) with the
// real widths and 2,048 candidate blocks. The compressed rows before P = N - 4 hold random index keys (written into the
// cache and the reference directly; latents unused here). Then one step of 4 rows at P .. N - 1 runs the real path on
// the device (compressor, indexer, selection) and in csa_ref; x and the weights random, bf16.
void test_long(xenithium::Fabric &f, int cards, int N, int reps) {
  Model m;
  k::CsaShape &s = m.s;
  s.cand_src = 3;
  s.cand_blocks = 2048;
  s.eps = 1e-6f;
  s.rope_plain = k::csa_rope_plain(10000.f);
  s.rope_comp = k::csa_rope_yarn(160000.f, 16.f, 32.f, 1.f, 65536);
  s.layers = k::csa_layers({0, 2, 2, 1, 1, 1}, {1, 3}, {1, 3, 4});
  const int H = s.hidden, QR = s.q_rank, NL = 6, R = 4, P = N - R, KB = s.cand_blocks;
  std::mt19937 rng(4242 + N);
  std::normal_distribution<float> nd(0.f, 1.f);
  auto fill = [&](size_t n, float sd, float mean = 0.f) {
    float *p = m.bf(n);
    for (size_t i = 0; i < n; ++i) p[i] = mean + sd * nd(rng);
    return p;
  };
  const float sh = 1.f / std::sqrt(static_cast<float>(H));
  for (int l = 0; l < NL; ++l) {
    const k::CsaLayer &L = s.layers[l];
    k::CsaRefWeights w;
    w.q_a = fill(static_cast<size_t>(QR) * H, sh);
    w.q_norm = fill(QR, 0.1f, 1.f);
    w.kv = fill(static_cast<size_t>(kLat) * H, sh);
    w.kv_norm = fill(kLat, 0.1f, 1.f);
    if (L.ratio && L.kv_src == l) {
      w.c_kv = fill(static_cast<size_t>(kLat) * H, sh);
      if (L.ratio == 2) w.c_gate = fill(static_cast<size_t>(kLat) * H, sh);
      w.c_norm = fill(kLat, 0.1f, 1.f);
      w.ik = fill(static_cast<size_t>(kID) * kLat, 1.f / std::sqrt(static_cast<float>(kLat)));
      w.ik_norm = fill(kID, 0.1f, 1.f);
    }
    if (L.ratio && L.topk_src == l) {
      w.iq_b = fill(static_cast<size_t>(kIH) * kID * QR, 1.f / std::sqrt(static_cast<float>(QR)));
      w.proj = fill(static_cast<size_t>(kIH) * H, sh);
    }
    m.w.push_back(w);
  }
  m.round_all();
  std::vector<Card> cs;
  for (int c = 0; c < cards; ++c) cs.push_back(make_card(f, c, m, N));
  // the state before P: compressed rows 0 .. P / ratio - 1 with random index keys (bf16 values), the windows at P
  k::CsaRefSeq st(NL);
  for (int l = 0; l < NL; ++l) st.win[l].n = P;
  for (int l : {1, 3}) {
    const int nrows = P / s.layers[l].ratio;
    st.kv[l].rows.assign(static_cast<size_t>(nrows) * kRow, 0.f);
    for (int i = 0; i < nrows; ++i)
      for (int d = 0; d < kID; ++d) st.kv[l].rows[static_cast<size_t>(i) * kRow + kLat + d] = bfr(nd(rng));
    st.kv[l].n_rows = nrows;
    for (auto &d : cs) {
      std::vector<uint16_t> ik(static_cast<size_t>(d.pool_pages[l]) * k::kCsaPage * kID, 0);
      for (int i = 0; i < nrows; ++i) {
        const size_t pr = static_cast<size_t>(d.pages[l][i / k::kCsaPage]) * k::kCsaPage + i % k::kCsaPage;
        for (int dd = 0; dd < kID; ++dd) ik[pr * kID + dd] = k::bf16_bits(st.kv[l].rows[static_cast<size_t>(i) * kRow + kLat + dd]);
      }
      d.q->memcpy(d.kv[l].ik, ik.data(), ik.size() * 2).wait();
    }
    if (s.layers[l].ratio == 2 && P % 2) {  // odd P: position P - 1 left its value and gate logits in the open pair
      std::vector<float> o(2 * kLat);
      for (float &v : o) v = nd(rng);
      st.kv[l].open_v.assign(o.begin(), o.begin() + kLat), st.kv[l].open_v.resize(2 * kLat, 0.f);
      st.kv[l].open_s.assign(o.begin() + kLat, o.end()), st.kv[l].open_s.resize(2 * kLat, 0.f);
      for (auto &d : cs) d.q->memcpy(d.kv[l].open + static_cast<size_t>((P - 1) / 2 % k::kCsaOpen) * 2 * kLat, o.data(), o.size() * 4).wait();
    }
  }
  std::vector<uint16_t> xb(static_cast<size_t>(NL) * kR * H, 0), qb(static_cast<size_t>(NL) * kR * QR, 0);
  std::vector<RefSel> ref(static_cast<size_t>(R) * NL);
  k::CsaRefOpts opt;
  opt.bf16_points = true;
  std::vector<float> xf(H);
  for (int r = 0; r < R; ++r) {
    for (int i = 0; i < H; ++i) xf[i] = bfr(nd(rng));
    for (int l = 0; l < NL; ++l) {
      for (int i = 0; i < H; ++i) xb[(static_cast<size_t>(l) * kR + r) * H + i] = k::bf16_bits(xf[i]);
      k::CsaRefTrace tr;
      k::csa_ref_store(s, l, m.w[l], xf.data(), st, &tr, opt);
      k::csa_ref_select(s, l, m.w[l], xf.data(), st, &tr, opt);
      if (s.layers[l].ratio == 0 || s.layers[l].topk_src != l) continue;
      const auto qrb = bits(tr.qr.data(), QR);
      std::copy(qrb.begin(), qrb.end(), &qb[(static_cast<size_t>(l) * kR + r) * QR]);
      ref[static_cast<size_t>(r) * NL + l] = {st.sel[l].ids, st.sel[l].blocks, tr.score, tr.bscore, (P + r + 1) / s.layers[l].ratio};
    }
  }
  std::vector<LayerAcc> acc(NL);
  int64_t card_diff = 0, outside = 0;
  run_step(cs, m, P, R, xb, qb, [&](int l) {
    if (s.layers[l].ratio == 0 || s.layers[l].topk_src != l) return;
    std::vector<const RefSel *> rr(R), cr(R);
    for (int r = 0; r < R; ++r) rr[r] = &ref[static_cast<size_t>(r) * NL + l], cr[r] = &ref[static_cast<size_t>(r) * NL + 3];
    judge(cs, s, l, R, rr, cr, acc[l], card_diff);
    if (l == 4) {  // every selected row inside the candidate source's device blocks (this step's)
      const auto ids = rd(*cs[0].q, cs[0].sel[4].ids, static_cast<size_t>(R) * k::kCsaTopK);
      const auto n = rd(*cs[0].q, cs[0].sel[4].n, R);
      const auto bl = rd(*cs[0].q, cs[0].sel[3].blocks, static_cast<size_t>(R) * KB);
      const auto nbk = rd(*cs[0].q, cs[0].sel[3].nblocks, R);
      for (int r = 0; r < R; ++r)
        for (int i = 0; i < n[r]; ++i)
          outside += !std::binary_search(bl.begin() + static_cast<size_t>(r) * KB, bl.begin() + static_cast<size_t>(r) * KB + nbk[r],
                                         ids[static_cast<size_t>(r) * k::kCsaTopK + i] / k::kCsaBlock);
    }
  });
  check_cache_rows(cs, m, st, P, fmt("long %d", N).c_str());
  for (int l : {1, 3, 4}) {
    expect(acc[l].pass(), fmt("long %d, layer %d (%s): %s", N, l, l == 1 ? "ratio 2" : l == 3 ? "candidate source" : "in the candidates",
                              layer_text(acc[l]).c_str()));
    if (l == 3) std::printf("  long %d, layer 3: candidate blocks vs csa_ref: %s\n", N, acc[l].blocks.text().c_str());
  }
  expect(outside == 0, fmt("long %d, layer 4: every selected row inside the candidate blocks (%lld outside)", N, static_cast<long long>(outside)));
  if (cards > 1) expect(card_diff == 0, fmt("long %d: both cards' selections bit-identical (%lld differ)", N, static_cast<long long>(card_diff)));
  // time of one 1-row csa_index at position P on the last card, wall time
  // over `reps` calls (it rewrites the same values) and the device time of each kernel
  Card &d = cs.back();
  d.q->memcpy(d.pos, &P, 4).wait();
  const k::CsaStep stp{d.pos, P + 1, 0, 0};
  // device time of one event in us (0 for an event that did not run)
  auto dur = [](const sycl::event &e) {
    try {
      namespace P = sycl::info::event_profiling;
      return (e.get_profiling_info<P::command_end>() - e.get_profiling_info<P::command_start>()) * 1e-3;
    } catch (...) {
      return 0.0;
    }
  };
  for (int l : {1, 3, 4}) {
    std::vector<k::CsaIndexEvents> ev;
    auto run = [&] {
      return k::csa_index(*d.q, s, l, 1, d.x + static_cast<size_t>(l) * kR * H, d.qr + static_cast<size_t>(l) * kR * QR, d.w[l], d.kv.data(), d.sel.data(),
                          stp, d.sc);
    };
    run();
    d.q->wait();
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < reps; ++i) ev.push_back(run());
    d.q->wait();
    const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / reps;
    double t[8] = {};
    for (const auto &e : ev) {
      t[0] += dur(e.x), t[1] += dur(e.store), t[2] += dur(e.iqb), t[3] += dur(e.prepare);
      t[4] += dur(e.score), t[5] += dur(e.select), t[6] += dur(e.chunked);
      t[7] += e.span_ms(dur);
    }
    for (double &v : t) v /= reps;
    std::printf("  time: context %d, layer %d (%s), 1 row: %.1f us per csa_index (wall); device: x GEMM %.1f, store %.1f, iqb GEMM %.1f, "
                "prepare %.1f, score %.1f, select %.1f, chunked select %.1f = %.1f us\n",
                N, l, l == 1 ? "ratio 2, kv + index source" : l == 3 ? "ratio 1, kv + candidate source (model layer 20)" : "index source in the candidates", us,
                t[0], t[1], t[2], t[3], t[4], t[5], t[6], t[7]);
  }
  if (N > 3 * KB * k::kCsaBlock + kR) check_fused(f, cs, s, N);
  for (auto &c : cs)
    for (void *p : c.mem) f.release(p);
}

}  // namespace

int main() {
  try {
    check_index_plan();
    const char *ce = std::getenv("XEN_CSA_CARDS");
    const int cards = ce && *ce ? std::atoi(ce) : 1;
    if (cards != 1 && cards != 2 && cards != 4 && cards != 8) throw std::runtime_error("XEN_CSA_CARDS must be 1, 2, 4 or 8");
    const auto loader = xenithium::l0::Loader::open();
    if (loader.size() < static_cast<size_t>(cards)) throw std::runtime_error(fmt("XEN_CSA_CARDS = %d, but %zu card(s) are visible", cards, loader.size()));
    const char *ke = std::getenv("XEN_CSA_CARD");  // one card: the loader's device index
    const size_t card = ke && *ke ? static_cast<size_t>(std::atoi(ke)) : 0;
    if (cards == 1 && card >= loader.size()) throw std::runtime_error("XEN_CSA_CARD out of range");
    std::vector<size_t> ranks(cards);
    std::iota(ranks.begin(), ranks.end(), cards == 1 ? card : size_t{0});
    xenithium::Fabric f(loader, ranks);
    std::printf("csa_index: %d card(s)%s\n", cards, cards == 1 ? fmt(", device %zu", card).c_str() : "");

    const char *ge = std::getenv("XEN_CSA_GGUF");
    const char *gd = std::getenv("XEN_CSA_GOLDEN");
    const std::string gguf = ge ? ge : "", dir = gd ? gd : "";
    std::ifstream ji(dir + "/INDEX.json");
    if (gguf.empty() || dir.empty()) {
      std::printf("[SKIP] golden: set XEN_CSA_GGUF (the test GGUF) and XEN_CSA_GOLDEN (its golden folder)\n");
    } else if (!ji || !std::ifstream(gguf)) {
      std::printf("[SKIP] golden: no %s/INDEX.json or %s\n", dir.c_str(), gguf.c_str());
    } else {
      std::stringstream ss;
      ss << ji.rdbuf();
      xenithium::json::Value index;
      std::string err;
      if (!xenithium::json::parse(ss.str(), index, &err)) throw std::runtime_error("INDEX.json: " + err);
      const auto g = xenithium::model::GgufModel::open(gguf);
      const Model m = load_model(g);
      const Dump x0 = load_dump(index, dir, "attn_norm", 0);
      int T = x0.parts.empty() ? 0 : static_cast<int>(x0.parts.back().pos0 + x0.parts.back().n);
      if (const char *te = std::getenv("XEN_CSA_TOKENS"); te && *te) T = std::min(T, std::atoi(te));
      std::vector<Card> cs;
      for (int c = 0; c < cards; ++c) cs.push_back(make_card(f, c, m, T));
      test_golden(cs, m, index, dir, T);
      for (auto &d : cs)
        for (void *p : d.mem) f.release(p);
    }
    if (const char *le = std::getenv("XEN_CSA_LONG"); le && *le) {
      test_long(f, cards, std::atoi(le), 20);
    } else {
      test_long(f, cards, 70000, 50);
      test_long(f, cards, 4096, 200);
    }
  } catch (const std::exception &e) {
    std::printf("[FAIL] exception: %s\n", e.what());
    ++g_failures;
  }
  std::printf("%s (%d failures)\n", g_failures ? "FAILED" : "ALL PASSED", g_failures);
  return g_failures ? 1 : 0;
}
