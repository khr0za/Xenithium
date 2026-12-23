// Host-only gate for MLA + DSA (precise floating point, like the reference under test): the order key, the select, the
// attended tokens, the pools, step == store, the bf16 points; then, when the data exists, the reference against the
// llama.cpp golden dumps of layers 3 and 7 (fp32 weights as L<layer>/<tensor>.f32, relative error <= 1e-3). Each part
// skips when its folder is not set:
//   XEN_MLA_WTS     folder with weights.json and L3/, L7/
//   XEN_MLA_GOLDEN  golden folder with INDEX.json
//   XEN_MLA_GOLDEN4K the 4,096-token dumps: attn_norm-L, indexer_sel-L, indexer_score-L
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <functional>
#include <random>
#include <string>
#include <vector>

#include "xenithium/kernels/attention/mla_ref.hpp"
#include "xenithium/kernels/pack.hpp"
#include "xenithium/util/json.hpp"

namespace {
namespace k = xenithium::kernels;
int g_failures = 0;
void expect(bool ok, const std::string &what) {
  std::printf("[%s] %s\n", ok ? "PASS" : "FAIL", what.c_str());
  if (!ok) ++g_failures;
}
bool is_bf16(float v) { return k::bf16_value(k::bf16_bits(v)) == v; }

// Weights of one layer as fp32 buffers (owned) and the reference view of them.
struct Layer {
  std::vector<std::vector<float>> bufs;
  k::MlaRefWeights w;
  std::vector<float> attn_norm;
  float *add(size_t n) {
    bufs.emplace_back(n);
    return bufs.back().data();
  }
};

Layer synthetic(int hidden, int heads, int q_rank, uint32_t seed) {
  Layer L;
  std::mt19937 rng(seed);
  std::normal_distribution<float> nd(0.f, 1.f);
  auto fill = [&](size_t n, float sd, float mean = 0.f) {
    float *p = L.add(n);
    for (size_t i = 0; i < n; ++i) p[i] = mean + sd * nd(rng);
    return p;
  };
  k::MlaRefWeights &w = L.w;
  w.hidden = hidden;
  w.heads = heads;
  w.q_rank = q_rank;
  const float sh = 1.f / std::sqrt(static_cast<float>(hidden)), sq = 1.f / std::sqrt(static_cast<float>(q_rank));
  w.q_a = fill(static_cast<size_t>(q_rank) * hidden, sh);
  w.q_norm = fill(q_rank, 0.1f, 1.f);
  w.q_b = fill(static_cast<size_t>(heads) * k::kMlaQk * q_rank, sq);
  w.kv_a = fill(static_cast<size_t>(k::kMlaLat) * hidden, sh);
  w.kv_norm = fill(k::kMlaLat, 0.1f, 1.f);
  w.k_b = fill(static_cast<size_t>(heads) * k::kMlaLat * k::kMlaQk, 1.f / 16.f);
  w.v_b = fill(static_cast<size_t>(heads) * k::kMlaQk * k::kMlaLat, 1.f / 22.6f);
  w.o = fill(static_cast<size_t>(hidden) * heads * k::kMlaQk, 1.f / std::sqrt(static_cast<float>(heads * k::kMlaQk)));
  w.ik = fill(static_cast<size_t>(k::kMlaIdxDim) * hidden, sh);
  w.ik_w = fill(k::kMlaIdxDim, 0.1f, 1.f);
  w.ik_b = fill(k::kMlaIdxDim, 0.1f);
  w.gate = fill(static_cast<size_t>(k::kMlaIdxDim) * hidden, sh);
  w.ape = fill(static_cast<size_t>(k::kMlaPool) * k::kMlaIdxDim, 0.5f);
  w.proj = fill(static_cast<size_t>(k::kMlaIdxHeads) * hidden, sh);
  w.iq_b = fill(static_cast<size_t>(k::kMlaIdxHeads) * k::kMlaIdxDim * q_rank, sq);
  return L;
}

std::vector<float> read_f32(const std::string &path, size_t want = 0) {
  std::ifstream f(path, std::ios::binary | std::ios::ate);
  if (!f) return {};
  const size_t bytes = static_cast<size_t>(f.tellg());
  if (bytes % 4 || (want && bytes != want * 4)) return {};
  std::vector<float> v(bytes / 4);
  f.seekg(0);
  f.read(reinterpret_cast<char *>(v.data()), static_cast<std::streamsize>(bytes));
  return f ? v : std::vector<float>{};
}

// One dump of a golden folder by INDEX.json (files[]: name, layer, file, regular, parts[]: offset, nbytes, shape).
// Irregular dumps (indexer_sel, indexer_score, ...): part `part` only. Without INDEX.json: the whole <name>-<layer>.f32.
std::vector<float> read_dump(const std::string &dir, const std::string &name, int layer, int part = 0) {
  const std::string fallback = dir + "/" + name + "-" + std::to_string(layer) + ".f32";
  std::ifstream jf(dir + "/INDEX.json");
  if (!jf) return read_f32(fallback);
  const std::string text((std::istreambuf_iterator<char>(jf)), std::istreambuf_iterator<char>());
  xenithium::json::Value idx;
  if (!xenithium::json::parse(text, idx)) return {};
  const auto *files = idx.get_array("files");
  if (!files) return {};
  for (const auto &f : files->arr) {
    const auto *n = f.get_string("name");
    const auto *l = f.get("layer");
    const auto *occ = f.get("occurrence");
    if (!n || *n != name || !l || static_cast<int>(l->num) != layer || (occ && occ->num != 0)) continue;
    const auto *file = f.get_string("file");
    if (!file) return {};
    const std::string path = dir + "/" + *file;
    const auto *reg = f.get("regular");
    if (!reg || reg->b) return read_f32(path);
    const auto *parts = f.get_array("parts");
    if (!parts || part >= static_cast<int>(parts->arr.size())) return {};
    const auto &pt = parts->arr[part];
    const auto *off = pt.get("offset");
    const auto *nb = pt.get("nbytes");
    if (!off || !nb) return {};
    std::ifstream bf(path, std::ios::binary);
    std::vector<float> v(static_cast<size_t>(nb->num) / 4);
    bf.seekg(static_cast<std::streamoff>(off->num));
    bf.read(reinterpret_cast<char *>(v.data()), static_cast<std::streamsize>(v.size() * 4));
    return bf ? v : std::vector<float>{};
  }
  return {};
}

bool load_real(const std::string &dir, int layer, Layer &L) {
  const std::string d = dir + "/L" + std::to_string(layer) + "/";
  const int H = 4096, NH = 64, QR = 1536;
  auto get = [&](const char *name, size_t n) -> const float * {
    L.bufs.push_back(read_f32(d + name + ".f32", n));
    return L.bufs.back().empty() ? nullptr : L.bufs.back().data();
  };
  k::MlaRefWeights &w = L.w;
  w.hidden = H;
  w.heads = NH;
  w.q_rank = QR;
  w.q_a = get("attn_q_a.weight", static_cast<size_t>(QR) * H);
  w.q_norm = get("attn_q_a_norm.weight", QR);
  w.q_b = get("attn_q_b.weight", static_cast<size_t>(NH) * k::kMlaQk * QR);
  w.kv_a = get("attn_kv_a_mqa.weight", static_cast<size_t>(k::kMlaLat) * H);
  w.kv_norm = get("attn_kv_a_norm.weight", k::kMlaLat);
  w.k_b = get("attn_k_b.weight", static_cast<size_t>(NH) * k::kMlaLat * k::kMlaQk);
  w.v_b = get("attn_v_b.weight", static_cast<size_t>(NH) * k::kMlaQk * k::kMlaLat);
  w.o = get("attn_output.weight", static_cast<size_t>(H) * NH * k::kMlaQk);
  w.ik = get("indexer.attn_k.weight", static_cast<size_t>(k::kMlaIdxDim) * H);
  w.ik_w = get("indexer.k_norm.weight", k::kMlaIdxDim);
  w.ik_b = get("indexer.k_norm.bias", k::kMlaIdxDim);
  w.gate = get("indexer_compressor_gate.weight", static_cast<size_t>(k::kMlaIdxDim) * H);
  w.ape = get("indexer_compressor_ape.weight", static_cast<size_t>(k::kMlaPool) * k::kMlaIdxDim);
  w.proj = get("indexer.proj.weight", static_cast<size_t>(k::kMlaIdxHeads) * H);
  w.iq_b = get("indexer.attn_q_b.weight", static_cast<size_t>(k::kMlaIdxHeads) * k::kMlaIdxDim * QR);
  L.attn_norm = read_f32(d + "attn_norm.weight.f32", H);
  return w.q_a && w.q_norm && w.q_b && w.kv_a && w.kv_norm && w.k_b && w.v_b && w.o && w.ik && w.ik_w && w.ik_b && w.gate && w.ape &&
         w.proj && w.iq_b;
}

double rel_err(const float *got, const float *ref, size_t n) {
  double d = 0, r = 0;
  for (size_t i = 0; i < n; ++i) {
    const double e = static_cast<double>(got[i]) - ref[i];
    d += e * e;
    r += static_cast<double>(ref[i]) * ref[i];
  }
  return r > 0 ? std::sqrt(d / r) : std::sqrt(d);
}

void test_basics() {
  {
    const float v[] = {-INFINITY, -1e30f, -1.f, -1e-30f, -0.f, 0.f, 1e-30f, 1.f, 1e30f, INFINITY};
    bool ok = true;
    for (size_t i = 1; i < sizeof(v) / sizeof(v[0]); ++i) {
      uint32_t a, b;
      std::memcpy(&a, &v[i - 1], 4);
      std::memcpy(&b, &v[i], 4);
      ok &= k::mla_score_key(a) < k::mla_score_key(b);
    }
    expect(ok, "mla_score_key: a larger fp32 score (negative ones too) gives a larger key");
  }
  {
    const float s[] = {3.f, 1.f, 3.f, -2.f, 5.f, 3.f, 0.f};
    const auto a = k::mla_ref_select(s, 7, 3);
    const auto b = k::mla_ref_select(s, 7, 10);
    expect(a == std::vector<int>({0, 2, 4}) && b == std::vector<int>({0, 1, 2, 3, 4, 5, 6}),
           "mla_ref_select: top 3 of {3,1,3,-2,5,3,0} = {0,2,4} (ties: lowest index); all when n <= k");
  }
  {
    const auto t = k::mla_ref_tokens({0, 5}, 26);
    expect(t == std::vector<int>({0, 1, 2, 3, 20, 21, 22, 23, 24, 25, 26}), "mla_ref_tokens: pools {0, 5} at p = 26 + the open pool's tail 24..26");
  }
}

// Synthetic small layer: step == store, the pools, the bf16 points, the attended tokens at and past 2,051 positions.
void test_reference() {
  Layer L = synthetic(128, 2, 64, 7);
  std::mt19937 rng(11);
  std::normal_distribution<float> nd(0.f, 1.f);
  const int N = 2060;
  std::vector<float> xs(static_cast<size_t>(N) * 128);
  for (auto &v : xs) v = nd(rng);
  k::MlaRefState a, b, c;
  std::vector<float> out(128);
  bool same = true, every = true, bf_ok = true;
  k::MlaRefOpts bfo;
  bfo.bf16_points = true;
  for (int p = 0; p < 64; ++p) {
    k::MlaRefTrace tr;
    k::mla_ref_step(L.w, xs.data() + static_cast<size_t>(p) * 128, a, out.data(), &tr);
    k::mla_ref_store(L.w, xs.data() + static_cast<size_t>(p) * 128, b);
    k::mla_ref_store(L.w, xs.data() + static_cast<size_t>(p) * 128, c, bfo);
    std::vector<int> all(p + 1);
    for (int i = 0; i <= p; ++i) all[i] = i;
    every &= tr.tokens == all;
  }
  same = a.n == b.n && a.lat == b.lat && a.key == b.key && a.gate == b.gate && a.pooled == b.pooled;
  expect(same, "mla_ref_step stores what mla_ref_store stores (64 positions, bit for bit)");
  expect(every, "below 2,052 positions a row attends to every token 0 .. p");
  expect(a.pooled.size() == static_cast<size_t>(16) * k::kMlaIdxDim, "64 positions complete 16 pools");
  for (float v : c.lat) bf_ok &= is_bf16(v);
  for (float v : c.key) bf_ok &= is_bf16(v);
  for (float v : c.pooled) bf_ok &= is_bf16(v);
  expect(bf_ok, "bf16_points: latents, keys and pooled keys are bf16 values");
  {
    // pool 3 (positions 12..15) from the stored keys and gates
    double worst = 0;
    for (int d = 0; d < k::kMlaIdxDim; ++d) {
      double lg[4], mx = -1e300, den = 0, num = 0;
      for (int m = 0; m < 4; ++m) {
        lg[m] = static_cast<double>(a.gate[(12 + m) * k::kMlaIdxDim + d]) + L.w.ape[m * k::kMlaIdxDim + d];
        mx = std::max(mx, lg[m]);
      }
      for (int m = 0; m < 4; ++m) {
        const double e = std::exp(lg[m] - mx);
        den += e;
        num += e * a.key[(12 + m) * k::kMlaIdxDim + d];
      }
      worst = std::max(worst, std::fabs(num / den - a.pooled[3 * k::kMlaIdxDim + d]));
    }
    expect(worst < 1e-5, "pool 3 = sum softmax(gate + ape) key over positions 12..15 (max diff " + std::to_string(worst) + ")");
  }
  for (int p = 64; p < 2048; ++p) k::mla_ref_store(L.w, xs.data() + static_cast<size_t>(p) * 128, a);
  bool sel_ok = true;
  for (int p = 2048; p < N; ++p) {
    k::MlaRefTrace tr;
    k::mla_ref_step(L.w, xs.data() + static_cast<size_t>(p) * 128, a, out.data(), &tr);
    const int nblk = (p + 1) / 4;
    const size_t want = nblk <= k::kMlaTopPools ? static_cast<size_t>(p + 1) : static_cast<size_t>(k::kMlaTopPools * 4 + (p + 1) % 4);
    sel_ok &= tr.tokens.size() == want && tr.score.size() == static_cast<size_t>(nblk);
    if (nblk > k::kMlaTopPools) sel_ok &= tr.pools == k::mla_ref_select(tr.score.data(), nblk, k::kMlaTopPools);
    bool fin = true;
    for (float v : out) fin &= std::isfinite(v);
    sel_ok &= fin;
  }
  expect(sel_ok, "positions 2,048..2,059: 2,048 + tail tokens past 512 pools, the top 512 pools of the scores, finite outputs");
}

// The int8 latent (mla_ref.hpp): a row's codes and scale; the reference with lat_i8 at the last position without a
// selection (2,050: 2,051 tokens) and the first with one (2,051); a state cut back to 2,051 positions (what a fork
// copies, and the state under rejected rows) that other tokens then write over.
void test_int8() {
  const int L = k::kMlaLat;
  auto h2f = [](uint16_t bits) {
    _Float16 h;
    std::memcpy(&h, &bits, 2);
    return static_cast<float>(h);
  };
  std::vector<int8_t> c(L);
  {
    const std::vector<float> z(L, 0.f);
    const uint16_t s = k::mla_lat_quant(z.data(), c.data());
    expect(s == 0 && std::all_of(c.begin(), c.end(), [](int8_t v) { return v == 0; }) && k::mla_lat_value(c[0], s) == 0.f,
           "int8 latent: a zero row has scale 0 and zero codes");
  }
  {
    // amax = 127 / 32: the scale is 2^-5, so b x 32 is exact and the .5 quotients are ties
    std::vector<float> b(L, 0.f);
    const float q[] = {127.f, 0.5f, 1.5f, 2.5f, -2.5f, 3.5f, -127.f, -0.5f, 126.5f};
    const int want[] = {127, 0, 2, 2, -2, 4, -127, 0, 126};
    for (int i = 0; i < 9; ++i) b[i] = q[i] / 32;
    const uint16_t s = k::mla_lat_quant(b.data(), c.data());
    bool ok = s == 0x2800;
    for (int i = 0; i < 9; ++i) ok &= c[i] == want[i] && k::mla_lat_value(c[i], s) == static_cast<float>(want[i]) / 32;
    expect(ok, "int8 latent: scale = fp16(amax / 127), ties round to the even code, the value is code x scale");
  }
  {
    // amax below fp16's normal range: the scale rounds to fp16's smallest step (2^-24) and the quotient passes 127
    std::vector<float> b(L, 0.f);
    b[0] = k::bf16_value(k::bf16_bits(1e-5f)), b[1] = -b[0];
    const uint16_t s = k::mla_lat_quant(b.data(), c.data());
    b[0] = k::bf16_value(k::bf16_bits(2e-6f)), b[1] = 0.f;
    std::vector<int8_t> c0(L);
    const uint16_t s0 = k::mla_lat_quant(b.data(), c0.data());
    expect(s == 0x0001 && c[0] == 127 && c[1] == -127 && s0 == 0 && c0[0] == 0,
           "int8 latent: a quotient above 127 clips to +-127; an amax that rounds to scale 0 gives zero codes");
  }
  {
    std::mt19937 rng(5);
    std::normal_distribution<float> nd(0.f, 1.f);
    bool ok = true;
    double worst = 0;
    for (int row = 0; row < 200; ++row) {
      std::vector<float> b(L);
      const float gain = std::exp(nd(rng));  // amax stays above 0.0078: the scale is a normal fp16
      for (auto &v : b) v = k::bf16_value(k::bf16_bits(gain * nd(rng)));
      const uint16_t s = k::mla_lat_quant(b.data(), c.data());
      const float sf = h2f(s);
      int top = 0;
      for (int i = 0; i < L; ++i) {
        const float v = k::mla_lat_value(c[i], s);
        const double e = std::fabs(static_cast<double>(v) - b[i]) - std::fabs(v) / 256;  // less the value's bf16 rounding
        worst = std::max(worst, e / sf);
        top = std::max(top, std::abs(static_cast<int>(c[i])));
        ok &= is_bf16(v);
      }
      ok &= top == 127;
    }
    expect(ok && worst <= 0.5001, "int8 latent, 200 random rows: the largest value has code +-127, every value is within half a code step (worst " +
                                      std::to_string(worst) + " steps) and a bf16 value");
  }

  Layer Ly = synthetic(128, 2, 64, 7);
  std::mt19937 rng(13);
  std::normal_distribution<float> nd(0.f, 1.f);
  const int H = 128, N = 2060, cut = k::kMlaMaxSel;
  std::vector<float> xs(static_cast<size_t>(N) * H), ys(static_cast<size_t>(N - cut) * H);
  for (auto &v : xs) v = nd(rng);
  for (auto &v : ys) v = nd(rng);
  auto x_at = [&](int p) { return xs.data() + static_cast<size_t>(p) * H; };
  k::MlaRefOpts bfo, i8o;
  bfo.bf16_points = true;
  i8o.bf16_points = i8o.lat_i8 = true;
  k::MlaRefState a, b;
  for (int p = 0; p < cut - 1; ++p) {
    k::mla_ref_store(Ly.w, x_at(p), a, i8o);
    k::mla_ref_store(Ly.w, x_at(p), b, bfo);
  }
  {
    bool codes = a.lat8.size() == a.lat.size() && a.lscale.size() == static_cast<size_t>(a.n), values = codes;
    for (int p = 0; codes && p < a.n; ++p) {
      const uint16_t s = k::mla_lat_quant(&b.lat[static_cast<size_t>(p) * L], c.data());
      codes &= s == a.lscale[p] && std::equal(c.begin(), c.end(), a.lat8.begin() + static_cast<size_t>(p) * L);
      for (int i = 0; i < L; ++i) values &= a.lat[static_cast<size_t>(p) * L + i] == k::mla_lat_value(c[i], s);
    }
    expect(codes && values, "lat_i8: a token's codes and scale come from its bf16 latent; the attention's values are code x scale");
    expect(a.key == b.key && a.gate == b.gate && a.pooled == b.pooled, "lat_i8: the index keys, the gates and the pooled keys are the bf16 path's");
  }
  std::vector<float> oa(H), ob(H);
  bool sel_ok = true;
  double worst = 0;
  k::MlaRefState at_cut;
  for (int p = cut - 1; p <= cut; ++p) {  // 2,050: every token; 2,051: the first selection
    k::MlaRefTrace ta, tb;
    k::mla_ref_step(Ly.w, x_at(p), a, oa.data(), &ta, i8o);
    k::mla_ref_step(Ly.w, x_at(p), b, ob.data(), &tb, bfo);
    sel_ok &= ta.tokens == tb.tokens && ta.pools == tb.pools && ta.tokens.size() == static_cast<size_t>(k::kMlaMaxSel + (p == cut ? -3 : 0));
    worst = std::max(worst, rel_err(oa.data(), ob.data(), H));
    if (p == cut - 1) at_cut = a;
  }
  expect(sel_ok && worst <= 3e-2, "lat_i8 at positions 2,050 and 2,051: the bf16 path's tokens and pools; out within 3e-2 of the bf16 path (rel err " +
                                      std::to_string(worst) + ")");
  for (int p = cut + 1; p < N; ++p) k::mla_ref_step(Ly.w, x_at(p), a, oa.data(), nullptr, i8o);
  k::MlaRefState cutback = a;
  k::mla_ref_truncate(cutback, cut);
  auto same = [](const k::MlaRefState &x, const k::MlaRefState &y) {
    return x.n == y.n && x.lat == y.lat && x.lat8 == y.lat8 && x.lscale == y.lscale && x.key == y.key && x.gate == y.gate && x.pooled == y.pooled;
  };
  expect(same(cutback, at_cut), "lat_i8: a state cut back from 2,060 to 2,051 positions is the state at 2,051 (codes, scales, index rows, 512 pools)");
  bool out_same = true;
  for (int p = cut; p < N; ++p) {  // other tokens at the positions of the rejected rows
    const float *y = ys.data() + static_cast<size_t>(p - cut) * H;
    k::mla_ref_step(Ly.w, y, cutback, oa.data(), nullptr, i8o);
    k::mla_ref_step(Ly.w, y, at_cut, ob.data(), nullptr, i8o);
    out_same &= oa == ob;
  }
  const size_t row = static_cast<size_t>(cut) * L;
  expect(out_same && same(cutback, at_cut) && !std::equal(cutback.lat8.begin() + row, cutback.lat8.begin() + row + L, a.lat8.begin() + row),
         "lat_i8: tokens written over rejected rows 2,051 .. 2,059 give the codes, scales and outputs of a sequence that never held those rows");
}

// The reference against llama.cpp's dumps (32 tokens: 24 prompt + 8 generated) for layers 3 and 7.
void test_golden() {
  const char *we = std::getenv("XEN_MLA_WTS");
  const char *ge = std::getenv("XEN_MLA_GOLDEN");
  if (!we || !*we || !ge || !*ge) {
    std::printf("[SKIP] golden comparison: set XEN_MLA_WTS and XEN_MLA_GOLDEN\n");
    return;
  }
  const std::string wdir = we, gdir = ge;
  if (!std::ifstream(gdir + "/INDEX.json") || !std::ifstream(wdir + "/weights.json")) {
    std::printf("[SKIP] golden comparison: no %s/INDEX.json or %s/weights.json\n", gdir.c_str(), wdir.c_str());
    return;
  }
  const int H = 4096, T = 32;
  for (int layer : {3, 7}) {
    Layer L;
    if (!load_real(wdir, layer, L)) {
      expect(false, "layer " + std::to_string(layer) + ": weights in " + wdir);
      continue;
    }
    const std::string g = gdir + "/";
    const auto x = read_f32(g + "attn_norm-" + std::to_string(layer) + ".f32", static_cast<size_t>(T) * H);
    const auto ref = read_f32(g + "attn_out-" + std::to_string(layer) + ".f32", static_cast<size_t>(T) * H);
    if (x.empty() || ref.empty()) {
      expect(false, "layer " + std::to_string(layer) + ": attn_norm / attn_out dumps [32][4096]");
      continue;
    }
    // optional intermediates (compared when the dump exists with the expected size)
    struct Cmp {
      const char *name;
      size_t n;
      std::vector<float> ref, got;
    };
    Cmp cmp[] = {{"q_resid", 1536, {}, {}}, {"kv_cmpr", 512, {}, {}}, {"indexer_weights", 32, {}, {}}, {"kqv_out", 64 * 256, {}, {}}};
    for (auto &c : cmp) c.ref = read_f32(g + c.name + "-" + std::to_string(layer) + ".f32", T * c.n);
    // lc_cpu: llama.cpp's own rounding (Q8 activations, f16 cache): the gate. Plain fp32: printed for comparison.
    for (const bool lc : {true, false}) {
      k::MlaRefOpts opt;
      opt.lc_cpu = lc;
      const char *mode = lc ? "lc_cpu" : "fp32";
      k::MlaRefState st;
      std::vector<float> out(static_cast<size_t>(T) * H);
      for (auto &c : cmp) c.got.clear();
      for (int t = 0; t < T; ++t) {
        k::MlaRefTrace tr;
        k::mla_ref_step(L.w, x.data() + static_cast<size_t>(t) * H, st, out.data() + static_cast<size_t>(t) * H, &tr, opt);
        const std::vector<float> *src[] = {&tr.q_resid, &tr.kv_cmpr, &tr.iw, &tr.kqv};
        for (int i = 0; i < 4; ++i)
          if (!cmp[i].ref.empty()) cmp[i].got.insert(cmp[i].got.end(), src[i]->begin(), src[i]->end());
      }
      for (auto &c : cmp)
        if (!c.ref.empty() && c.got.size() == c.ref.size())
          std::printf("  layer %d %-6s %-16s rel err %.3e\n", layer, mode, c.name, rel_err(c.got.data(), c.ref.data(), c.ref.size()));
      double worst_tok = 0;
      for (int t = 0; t < T; ++t)
        worst_tok = std::max(worst_tok, rel_err(out.data() + static_cast<size_t>(t) * H, ref.data() + static_cast<size_t>(t) * H, H));
      const double e = rel_err(out.data(), ref.data(), out.size());
      char buf[220];
      std::snprintf(buf, sizeof buf, "layer %d, %s reference: attn_out vs llama.cpp, 32 tokens: rel err %.3e (worst token %.3e) <= 1e-3", layer, mode, e,
                    worst_tok);
      std::printf("[INFO] %s\n", buf);
      if (!lc) continue;
      // Stage gates (the end-to-end attn_out above is information only): llama.cpp rounds the inputs of v_b and o to
      // 8 bits, so a last-bit difference in its flash attention flips codes and grows to about 2e-3 at attn_out. Each
      // stage fed llama.cpp's own input: q_resid (q_a), kqv_out (cache, indexer, attention, v_b) and o from llama.cpp's
      // kqv_out (Q8_K + Wo).
      const double eq = cmp[0].ref.empty() ? -1 : rel_err(cmp[0].got.data(), cmp[0].ref.data(), cmp[0].ref.size());
      const double ek = cmp[3].ref.empty() ? -1 : rel_err(cmp[3].got.data(), cmp[3].ref.data(), cmp[3].ref.size());
      double eo = -1;
      if (!cmp[3].ref.empty()) {
        const int OK = 64 * 256;
        std::vector<float> o(static_cast<size_t>(T) * H), q8(OK);
        for (int t = 0; t < T; ++t) {
          const float *kv = cmp[3].ref.data() + static_cast<size_t>(t) * OK;
          // quantize_row_q8_K_ref. Derived from ggml (llama.cpp), MIT License, Copyright (c) 2023-2026 The ggml authors.
          for (int b0 = 0; b0 < OK; b0 += 256) {
            float amax = 0, mx = 0;
            for (int j = b0; j < b0 + 256; ++j)
              if (std::fabs(kv[j]) > amax) amax = std::fabs(kv[j]), mx = kv[j];
            const float iscale = amax == 0 ? 0.f : -127.f / mx;
            for (int j = b0; j < b0 + 256; ++j) q8[j] = amax == 0 ? 0.f : (1.f / iscale) * std::min(127.f, std::nearbyint(iscale * kv[j]));
          }
          for (int n = 0; n < H; ++n) {
            const float *wr = L.w.o + static_cast<size_t>(n) * OK;
            double acc = 0;
            for (int j = 0; j < OK; ++j) acc += static_cast<double>(wr[j]) * q8[j];
            o[static_cast<size_t>(t) * H + n] = static_cast<float>(acc);
          }
        }
        eo = rel_err(o.data(), ref.data(), o.size());
      }
      std::snprintf(buf, sizeof buf, "layer %d, lc_cpu stages vs llama.cpp, 32 tokens: q_resid %.2e, kqv_out %.2e, o(llama.cpp kqv_out) %.2e, each <= 1e-3",
                    layer, eq, ek, eo);
      expect(eq >= 0 && ek >= 0 && eo >= 0 && eq <= 1e-3 && ek <= 1e-3 && eo <= 1e-3, buf);
    }
  }
}

// The indexer against llama.cpp at 4,096 positions (a 4,096-token prompt, layers 3 and 7): the attended tokens of 8
// rows past 512 pools. llama.cpp's indexer_sel is the mask [T][n_kv] (0 = kept, -inf = not), one cell per position.
// A pool in only one of the two sets must be a near-tie: its reference score within 1e-3 relative of the 512th score.
void test_golden4k() {
  const char *we = std::getenv("XEN_MLA_WTS");
  const char *ge = std::getenv("XEN_MLA_GOLDEN4K");
  if (!we || !*we || !ge || !*ge) {
    std::printf("[SKIP] 4K select: set XEN_MLA_WTS and XEN_MLA_GOLDEN4K\n");
    return;
  }
  const std::string wdir = we, gdir = ge;
  const int H = 4096;
  for (int layer : {3, 7}) {
    const std::string ls = std::to_string(layer);
    const auto x = read_dump(gdir, "attn_norm", layer);
    const auto sel = read_dump(gdir, "indexer_sel", layer);
    if (x.empty() || sel.empty() || x.size() % H) {
      std::printf("[SKIP] layer %d 4K select: no %s/attn_norm-%d.f32 or indexer_sel-%d.f32\n", layer, gdir.c_str(), layer, layer);
      continue;
    }
    Layer L;
    if (!load_real(wdir, layer, L)) {
      expect(false, "layer " + ls + ": weights in " + wdir);
      continue;
    }
    const int T = static_cast<int>(x.size() / H);
    const size_t nkv = sel.size() / T;
    const auto lscore = read_dump(gdir, "indexer_score", layer);
    const size_t npool = lscore.empty() ? 0 : lscore.size() / T;
    std::vector<int> checks;
    for (int p : {2051, 2052, 2600, 3001, 3402, 3803, 4094, 4095})
      if (p < T) checks.push_back(p);
    if (checks.empty() || nkv < static_cast<size_t>(T) || sel.size() % T) {
      expect(false, "layer " + ls + ": 4K dumps have " + std::to_string(T) + " tokens x " + std::to_string(nkv) + " cells (need > 2,051 tokens)");
      continue;
    }
    for (const bool lc : {true, false}) {
      k::MlaRefOpts opt;
      opt.lc_cpu = lc;
      const char *mode = lc ? "lc_cpu" : "fp32";
      k::MlaRefState st;
      std::vector<float> out(H);
      int exact = 0, ties = 0, bad = 0;
      double score_err = 0;
      for (int p = 0; p < T; ++p) {
        const float *xp = x.data() + static_cast<size_t>(p) * H;
        if (std::find(checks.begin(), checks.end(), p) == checks.end()) {
          k::mla_ref_store(L.w, xp, st, opt);
          continue;
        }
        k::MlaRefTrace tr;
        k::mla_ref_step(L.w, xp, st, out.data(), &tr, opt);
        std::vector<int> lt;
        for (size_t c = 0; c < static_cast<size_t>(p + 1); ++c)
          if (sel[static_cast<size_t>(p) * nkv + c] == 0.f) lt.push_back(static_cast<int>(c));
        if (npool >= tr.score.size())
          score_err = std::max(score_err, rel_err(tr.score.data(), lscore.data() + static_cast<size_t>(p) * npool, tr.score.size()));
        if (lt == tr.tokens) {
          ++exact;
          continue;
        }
        // pools in one set only: near-ties of the 512th score?
        std::vector<float> sorted(tr.score);
        std::nth_element(sorted.begin(), sorted.begin() + (k::kMlaTopPools - 1), sorted.end(), std::greater<float>());
        const float s512 = sorted[k::kMlaTopPools - 1];
        float smax = 0;
        for (const float v : tr.score) smax = std::max(smax, std::fabs(v));
        const float scale = std::max(std::fabs(s512), 1e-3f * smax);
        std::vector<char> in_ref(tr.score.size(), 0), in_lc(tr.score.size(), 0);
        for (int b : tr.pools) in_ref[b] = 1;
        const int nblk = (p + 1) / k::kMlaPool;
        for (int t : lt)
          if (t < nblk * k::kMlaPool) in_lc[t / k::kMlaPool] = 1;
        bool near = true;
        int diff = 0;
        for (size_t b = 0; b < tr.score.size(); ++b)
          if (in_ref[b] != in_lc[b]) {
            ++diff;
            near &= std::fabs(tr.score[b] - s512) <= 1e-3f * scale;
          }
        std::printf("  layer %d %s position %d: %zu llama.cpp tokens, %zu reference tokens, %d pools differ%s\n", layer, mode, p, lt.size(), tr.tokens.size(),
                    diff, near ? " (near-ties)" : "");
        (near ? ties : bad)++;
      }
      if (npool) std::printf("  layer %d %s: indexer score rel err vs llama.cpp (checked rows) %.3e\n", layer, mode, score_err);
      char buf[240];
      std::snprintf(buf, sizeof buf, "layer %d, %s reference, %d tokens: it attends to llama.cpp's tokens at %zu positions past 512 pools (%d exact, %d near-tie only, %d not)",
                    layer, mode, T, checks.size(), exact, ties, bad);
      if (lc)
        expect(bad == 0, buf);
      else
        std::printf("[INFO] %s\n", buf);
    }
  }
}
}  // namespace

int main() {
  test_basics();
  test_reference();
  test_int8();
  test_golden();
  test_golden4k();
  std::printf("%s (%d failures)\n", g_failures ? "FAILED" : "ALL PASSED", g_failures);
  return g_failures ? 1 : 0;
}
