// CPU run (OpenCL CPU device, no GPU) of the real DeepSeek-V4.1 selection kernels at the context edges.
#include "SRC/src/kernels/attention/csa_index.cpp"
#include "xenithium/kernels/attention/qsa.hpp"
#include "xenithium/arch/deepseek41/model.hpp"
namespace xenithium::arch::deepseek41 {
namespace k = xenithium::kernels;
constexpr int kCsaBS = k::kCsaBlock, kCsaSelWg = 1024;
inline uint64_t csa_orand(uint32_t v) { return (static_cast<uint64_t>(v) << 32) | static_cast<uint64_t>(~v); }
class DsPfCsaSelectK;
#include "group_select.inc"
}
#include <cstdio>
#include <functional>
#include <random>
using namespace xenithium;
namespace k = xenithium::kernels;
int fails = 0;
// reference: the K largest keys, ties to the lowest index, ascending
std::vector<int> ref_top(const std::vector<uint32_t> &key, int K) {
  std::vector<int> id(key.size()); std::iota(id.begin(), id.end(), 0);
  if ((int)id.size() > K) { std::nth_element(id.begin(), id.begin() + K, id.end(), [&](int a, int b) { return key[a] != key[b] ? key[a] > key[b] : a < b; }); id.resize(K); std::sort(id.begin(), id.end()); }
  return id;
}
int main() {
  sycl::queue q(sycl::cpu_selector_v, sycl::property::queue::in_order{});
  std::printf("device: %s\n", q.get_device().get_info<sycl::info::device::name>().c_str());
  constexpr int R = 3, T = 512, KB = 2048;
  k::CsaShape s{}; s.top_k = T; s.cand_block = 8; s.cand_blocks = KB;
  k::Role ro; ro.ratio = 1; ro.kv = ro.idx = ro.cand_src = true;
  const int edges[] = {131073, 262079, 262080, 262081, 262136, 262137, 262144, 262145, 400000, 524223, 524224};
  const char *pat[] = {"random", "coarse ties", "all equal", "40K ties at the threshold"};
  auto A = [&](size_t n) { return sycl::malloc_shared<int32_t>(n, q); };
  for (int N : edges) for (int p = 0; p < 4; ++p) {
    const int stride = k::csa_score_stride(N);
    uint32_t *score = sycl::malloc_shared<uint32_t>(size_t(R) * stride, q);
    std::mt19937 rng(N * 7 + p);
    for (int r = 0; r < R; ++r) for (int i = 0; i < stride; ++i) {
      uint32_t v = p == 0 ? 0x80000000u | (rng() >> 3) : p == 1 ? 0x80000000u + rng() % 97 : 0x80000005u;
      if (p == 3) v = rng() % 1500 == 0 ? 0xC0000000u + rng() % 1000 : 0x80000005u;   // few above, the rest tie
      score[size_t(r) * stride + i] = v;
    }
    int32_t *pos = A(4), *cnt = A(R), *ids = A(R * T), *n = A(R), *blk = A(R * KB), *nb = A(R), *ids2 = A(R * T), *n2 = A(R), *blk2 = A(R * KB), *nb2 = A(R);
    pos[0] = N - R; pos[1] = 0;
    for (int r = 0; r < R; ++r) cnt[r] = N - R + r + 1;
    k::CsaIndexScratch sc; sc.score = score; sc.score_stride = stride; sc.cnt = cnt;
    k::CsaSel out; out.ids = ids; out.n = n; out.blocks = blk; out.nblocks = nb;
    k::CsaSel out2; out2.ids = ids2; out2.n = n2; out2.blocks = blk2; out2.nblocks = nb2;
    k::SegW sw{pos, 0, 0, nullptr, nullptr};
    k::select(q, s, ro, R, N, false, true, out, nullptr, sw, sc);
    arch::deepseek41::csa_select_sub(q, 1, R, N - R, false, true, KB, 0, out2, nullptr, sc);
    k::QsaScratch qs; qs.cand_key = sycl::malloc_shared<uint32_t>(R * 16 * T, q); qs.cand_id = A(R * 16 * T); qs.cand_n = A(R * 16); qs.sel = ids; qs.sel_n = n;
    std::string err;
    try { k::qsa_select(q, R, score, stride, cnt, N, qs); } catch (const std::exception &e) { err = e.what(); }
    q.wait_and_throw();
    bool okb = true, okb2 = true, okr = err.empty();
    for (int r = 0; r < R; ++r) {
      const int nv = cnt[r], nblk = (nv + 7) / 8;
      std::vector<uint32_t> kr(score + size_t(r) * stride, score + size_t(r) * stride + nv), kb(nblk);
      for (int b = 0; b < nblk; ++b) { uint32_t m = 0; for (int j = b * 8; j < std::min(nv, b * 8 + 8); ++j) m = std::max(m, kr[j]); kb[b] = b == nblk - 1 ? 0xFFFFFFFFu : m; }
      const auto er = ref_top(kr, T), eb = ref_top(kb, KB);
      auto same = [](const std::vector<int> &e, const int32_t *g, int c) { return c == (int)e.size() && std::equal(e.begin(), e.end(), g); };
      okb &= same(eb, blk + r * KB, nb[r]); okb2 &= same(eb, blk2 + r * KB, nb2[r]); okr = okr && same(er, ids + r * T, n[r]);
    }
    fails += !okb + !okb2 + !okr;
    std::printf("[%s] tokens %d, blocks %d, %s: decode blocks %s, prompt blocks %s, rows (%s) %s%s\n", okb && okb2 && okr ? "PASS" : "FAIL", N, (N + 7) / 8, pat[p],
                okb ? "ok" : "WRONG", okb2 ? "ok" : "WRONG", k::qsa_select_chunk(N) >= N ? "one group" : "chunks", okr ? "ok" : "WRONG ", err.c_str());
    for (void *x : {(void *)score, (void *)pos, (void *)cnt, (void *)ids, (void *)n, (void *)blk, (void *)nb, (void *)ids2, (void *)n2, (void *)blk2, (void *)nb2, (void *)qs.cand_key, (void *)qs.cand_id, (void *)qs.cand_n}) sycl::free(x, q);
  }
  std::printf("%s (%d wrong)\n", fails ? "FAILED" : "ALL PASSED", fails);
  return fails != 0;
}
