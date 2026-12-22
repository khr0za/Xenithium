// NemoChonk's prompt kernels (prefill_kernels.hpp) against the kernels decode and small prompts run: the same inputs,
// the sums in another order, so equal to rounding. Real shapes of one card of two and of four.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <random>
#include <vector>

#include "xenithium/arch/nemochonk/prefill_kernels.hpp"

namespace {
using namespace xenithium::arch::nemochonk;

sycl::queue q(sycl::gpu_selector_v, sycl::property::queue::in_order{});
std::mt19937 rng(3);
std::normal_distribution<float> normal;
int failures = 0;
std::vector<void *> held;

template <class T>
T *dev(size_t n) {
  T *p = sycl::aligned_alloc_device<T>(4096, n, q);
  q.memset(p, 0, n * sizeof(T)).wait();
  held.push_back(p);
  return p;
}
template <class T>
T *put(const std::vector<T> &v) {
  T *p = dev<T>(v.size());
  q.memcpy(p, v.data(), v.size() * sizeof(T)).wait();
  return p;
}
template <class T>
T *make(size_t n, const std::function<T()> &g) {
  std::vector<T> v(n);
  for (T &x : v) x = g();
  return put(v);
}
void release() {
  for (void *p : held) sycl::free(p, q);
  held.clear();
}

template <class T>
void near(const char *what, int rows, const T *want, const T *got, size_t n, double limit) {
  std::vector<T> a(n), b(n);
  q.memcpy(a.data(), want, n * sizeof(T)).wait();
  q.memcpy(b.data(), got, n * sizeof(T)).wait();
  double diff = 0, ref = 0;
  bool finite = true;
  for (size_t i = 0; i < n; ++i) {
    const double x = static_cast<float>(a[i]), y = static_cast<float>(b[i]);
    finite = finite && std::isfinite(x) && std::isfinite(y);
    diff += (x - y) * (x - y);
    ref += x * x;
  }
  const double rel = std::sqrt(diff / std::max(ref, 1e-30));
  const bool ok = finite && ref > 0 && rel <= limit;
  failures += !ok;
  std::printf("%s %s, %d rows: relative rms %.2e (limit %.0e)\n", ok ? "PASS" : "FAIL", what, rows, rel, limit);
}

void recurrence(int rows, int heads) {
  const int v = 64, width = heads * (128 + 3 * 128 + 3 * v);
  auto *qkv = make<bf16>(static_cast<size_t>(rows) * width, [] { return bf16(normal(rng)); });
  auto *decay = make<float>(static_cast<size_t>(rows) * decay_beta_cols(heads, 3), [] { return normal(rng); });
  auto *a_log = make<float>(heads, [] { return normal(rng) - 3.0f; }), *dt = make<float>(heads, [] { return normal(rng); });
  const size_t state = static_cast<size_t>(heads) * v * 128, out = static_cast<size_t>(rows) * heads * v;
  auto *s1 = make<float>(state, [] { return normal(rng); }), *s2 = dev<float>(state);
  q.memcpy(s2, s1, state * sizeof(float)).wait();
  auto *o1 = dev<bf16>(out), *o2 = dev<bf16>(out);
  gdp_recurrence_prefill(q, rows, heads, 128, v, 3, qkv, decay, a_log, dt, s1, o1).wait();
  gdp_recurrence_prefill(q, rows, heads, 128, v, 3, qkv, decay, a_log, dt, s2, o2, dev<float>(static_cast<size_t>(rows) * heads * 8)).wait();
  near("recurrence output", rows, o1, o2, out, 1e-3);
  near("recurrence state", rows, s1, s2, state, 1e-5);
  release();
}

void experts(int rows, int inter) {
  const int n = 32, topk = 10, latent = 768;
  std::vector<int32_t> ids(static_cast<size_t>(rows) * topk);
  std::vector<int32_t> all(n);
  for (int e = 0; e < n; ++e) all[static_cast<size_t>(e)] = e;
  for (int r = 0; r < rows; ++r) {
    std::shuffle(all.begin(), all.end(), rng);
    std::copy_n(all.begin(), topk, ids.begin() + r * topk);
    ids[static_cast<size_t>(r) * topk] = r % 3 ? ids[static_cast<size_t>(r) * topk] : 0;  // one popular expert
    for (int k = 1; k < topk; ++k)
      if (ids[static_cast<size_t>(r * topk + k)] == ids[static_cast<size_t>(r) * topk]) ids[static_cast<size_t>(r * topk + k)] = all[topk];
  }
  auto *d_ids = put(ids);
  auto *w = make<float>(ids.size(), [] { return std::abs(normal(rng)); });
  auto *z = make<bf16>(static_cast<size_t>(rows) * latent, [] { return bf16(normal(rng)); });
  const size_t codes = static_cast<size_t>(inter) * latent / 2, scales = static_cast<size_t>(inter) * latent / 32;
  auto *data = make<uint8_t>(codes * n * 2, [] { return static_cast<uint8_t>(rng()); });
  auto *scale = make<uint8_t>(scales * n * 2, [] { return static_cast<uint8_t>(117 + rng() % 5); });
  std::vector<const uint8_t *> at(static_cast<size_t>(n) * 4);
  for (size_t e = 0; e < static_cast<size_t>(n) * 2; ++e) at[e] = data + e * codes, at[2 * n + e] = scale + e * scales;
  auto **ptr = put(at);
  const auto *w1 = ptr, *w2 = ptr + n, *s1 = ptr + 2 * n, *s2 = ptr + 3 * n;
  auto *want = dev<float>(static_cast<size_t>(rows) * latent), *got = dev<float>(static_cast<size_t>(rows) * latent);
  auto *h = dev<bf16>(static_cast<size_t>(8) * topk * inter);
  for (int r = 0; r < rows; r += 8) {
    const int m = std::min(8, rows - r);
    moe_mxfp4_w1_act(q, m, topk, inter, latent, 6.0f, z + r * latent, d_ids + r * topk, w1, s1, h);
    moe_mxfp4_w2_accum(q, m, topk, inter, latent, h, d_ids + r * topk, w + r * topk, w2, s2, want + r * latent).wait();
  }
  const size_t tiles = static_cast<size_t>(moe_max_tiles(rows, topk, n));
  const int blocks = moe_max_blocks(rows, topk, n);
  MoeTileScratch ts;
  ts.num_tiles = dev<int32_t>(2);
  ts.tile_exp = dev<int32_t>(tiles), ts.tile_cnt = dev<int32_t>(tiles);
  ts.tile_r = dev<int32_t>(tiles * 8), ts.tile_k = dev<int32_t>(tiles * 8);
  ts.blocks = dev<int32_t>(static_cast<size_t>(blocks) * 4);
  ts.z_pack = dev<bf16>(tiles * 8 * latent), ts.h_pack = dev<bf16>(tiles * 8 * inter);
  ts.z_exp = dev<float>(static_cast<size_t>(rows) * topk * latent);
  moe_build_tiles(q, rows, topk, n, d_ids, ts);
  moe_pack_rows(q, static_cast<int>(tiles), latent, z, ts);
  moe_w1_rows(q, blocks, inter, latent, 6.0f, w1, s1, ts);
  moe_w2_rows(q, blocks, topk, inter, latent, w, w2, s2, ts);
  moe_sum_routes(q, rows, topk, latent, ts.z_exp, got).wait();
  near("routed experts", rows, want, got, static_cast<size_t>(rows) * latent, 1e-3);
  release();
}

void attention(int rows, int heads, bool selected) {
  const int len = 9001, dim = 256, topk = 2048, stride = heads * 256 + 640, first = selected ? len - rows : 700;
  auto code = [] { return static_cast<int8_t>(static_cast<int>(rng() % 255) - 127); };
  auto *k = make<int8_t>(static_cast<size_t>(len) * dim, code), *v = make<int8_t>(static_cast<size_t>(len) * dim, code);
  auto scale = [] { return 0.01f * (1 + std::abs(normal(rng))); };
  auto *ks = make<float>(len, scale), *vs = make<float>(len, scale);
  auto *query = make<float>(static_cast<size_t>(rows) * stride, [] { return 0.5f * normal(rng); });
  int32_t *sel = nullptr;
  if (selected) {
    std::vector<int32_t> s(static_cast<size_t>(rows) * topk);
    for (int r = 0; r < rows; ++r)
      for (int i = 0; i < topk; ++i) s[static_cast<size_t>(r) * topk + i] = static_cast<int32_t>(static_cast<int64_t>(i) * (first + r) / topk);
    sel = put(s);
  }
  const AttnRowsScratch sc{dev<bf16>(static_cast<size_t>(kAttnBatch) * 4096), dev<float>(static_cast<size_t>(kAttnBatch) * 16384),
                           dev<float>(static_cast<size_t>(kAttnBatch) * 512), dev<float>(static_cast<size_t>(kAttnBatch) * 64)};
  const size_t n = static_cast<size_t>(rows) * heads * dim;
  auto *o1 = dev<bf16>(n), *o2 = dev<bf16>(n);
  dsa_mqa_i8_prefill(q, rows, heads, dim, first, query, stride, k, ks, v, vs, sel, topk, o1).wait();
  dsa_mqa_i8_prefill(q, rows, heads, dim, first, query, stride, k, ks, v, vs, sel, topk, o2, &sc).wait();
  near(selected ? "attention over a selection" : "attention over the prefix", rows, o1, o2, n, 1e-3);
  release();
}

// The selection itself: the picks' scores are the row's best, up to the rounding of the two score kernels.
void index_rows(int rows, int len) {
  const int topk = 2048, first = len - rows, key_rows = (len + 15) / 16 * 16;
  auto *k = make<int8_t>(static_cast<size_t>(key_rows) * 128, [] { return static_cast<int8_t>(static_cast<int>(rng() % 255) - 127); });
  auto *ks = make<float>(key_rows, [] { return 0.01f * (1 + std::abs(normal(rng))); });
  auto *query = make<float>(static_cast<size_t>(rows) * 512, [] { return normal(rng); });
  auto *w = make<float>(static_cast<size_t>(rows) * 16, [] { return std::abs(normal(rng)); });
  auto *scores = dev<float>(static_cast<size_t>(rows) * key_rows);
  auto *work = dev<SelectionRow>(rows);
  auto *p1 = dev<int32_t>(static_cast<size_t>(rows) * topk), *p2 = dev<int32_t>(static_cast<size_t>(rows) * topk);
  dsa_indexer_topk_i8(q, rows, 4, 128, topk, first, query, w, 16, k, ks, scores, p1, work).wait();
  std::vector<float> s(static_cast<size_t>(rows) * len);
  q.memcpy(s.data(), scores, s.size() * sizeof(float)).wait();
  dsa_indexer_topk_i8(q, rows, 4, 128, topk, first, query, w, 16, k, ks, scores, p2, work, key_rows, dev<bf16>(static_cast<size_t>((rows + 3) / 4) * 2048)).wait();
  std::vector<int32_t> a(static_cast<size_t>(rows) * topk), b(a.size());
  q.memcpy(a.data(), p1, a.size() * 4).wait();
  q.memcpy(b.data(), p2, b.size() * 4).wait();
  bool ok = true;
  size_t other = 0;
  for (int r = 0; r < rows; ++r) {
    const int32_t *x = &a[static_cast<size_t>(r) * topk], *y = &b[static_cast<size_t>(r) * topk];
    const float *row = &s[static_cast<size_t>(r) * len];
    float least = row[x[0]];
    for (int i = 0; i < topk; ++i) least = std::min(least, row[x[i]]);
    for (int i = 0; i < topk && ok; ++i) {
      ok = y[i] >= 0 && y[i] <= first + r && (i == 0 || y[i] > y[i - 1]) && row[y[i]] >= least - 1e-4f * std::abs(least);
      other += !std::binary_search(x, x + topk, y[i]);
    }
  }
  failures += !ok;
  std::printf("%s index selection, %d rows over %d positions: %zu of %zu picks differ, all within rounding of the threshold\n", ok ? "PASS" : "FAIL", rows, len,
              other, a.size());
  release();
}
}  // namespace

int main() {
  for (int rows : {9, 100, 512}) {
    for (int cards : {2, 4}) {
      std::printf("one card of %d:\n", cards);
      recurrence(rows, 24 / cards);
      experts(rows, 4096 / cards);
      attention(rows, 16 / cards, true);
      attention(rows, 16 / cards, false);
    }
  }
  for (int len : {3001, 16384, 40009}) index_rows(17, len), index_rows(128, len);
  std::printf("nemochonk-prefill: %d failed\n", failures);
  return failures != 0;
}
