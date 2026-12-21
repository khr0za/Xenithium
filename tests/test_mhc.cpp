// Xenithium · gate for the GLM-5.3 mHC mixer (kernels/residual/mhc.hpp) against the fp64 host reference (mhc_ref.hpp)
// on the device's own inputs (bf16 streams and fn). Synthetic weights at the model's dims (hidden 4096); 1, 4, 32 and
// 300 rows, with and without the block-input norm.
//   post, comb: within 1e-5 of the reference
//   x (block input) and the streams after post: bf16 rounding only (within 2^-8 of max(|ref|, row rms), <= 1 % of the
//   values off the reference's bf16)
//   a second call with the same inputs: the same bits (the slice counter is left at zero)
//   mhc_post_pre == mhc_post then mhc_pre, bit for bit (streams, x, mix)
//   hidden 4096: the block-input norm with XEN_MHC_CACHE's kept first pass == with the second read, bit for bit; and
//   mhc_post_mean_norm (XEN_HEAD_FUSE) == mhc_post then mhc_mean_norm, bit for bit (streams, out)
// DeepSeek-V4.1 (MhcShape::lag_pre, hidden 5120, eps 1e-6, norm_eps 1e-20): the same, and
//   pre within 1e-5; first call prev = null (x = stream 0), second call prev = the mix buffer itself (x from the first
//   call's pre); mhc_collapse (the head) against mhc_collapse_ref on the device's mix
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "xenithium/kernels/pack.hpp"
#include "xenithium/kernels/residual/mhc.hpp"
#include "xenithium/rt/fabric.hpp"

namespace {
namespace k = xenithium::kernels;

int g_failures = 0;
void expect(bool ok, const std::string &what) {
  std::printf("[%s] %s\n", ok ? "PASS" : "FAIL", what.c_str());
  if (!ok) ++g_failures;
}

struct BoundCmp {
  double scaled = 0, lim = 0;
  size_t off = 0, n = 0;
  explicit BoundCmp(double l) : lim(l) {}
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
    std::snprintf(b, sizeof b, "worst %.2e of max(|ref|, rms), %zu / %zu off (%.3f %%)", scaled, off, n, 100.0 * off / std::max<size_t>(1, n));
    return b;
  }
};

template <typename T>
T *up(xenithium::Fabric &f, const std::vector<T> &v, std::vector<void *> &mem) {
  auto *p = static_cast<T *>(f.alloc(0, std::max<size_t>(64, v.size() * sizeof(T))));
  f.compute(0).memcpy(p, v.data(), v.size() * sizeof(T)).wait();
  mem.push_back(p);
  return p;
}
template <typename T>
std::vector<T> down(xenithium::Fabric &f, const T *p, size_t n) {
  std::vector<T> v(n);
  f.compute(0).memcpy(v.data(), p, n * sizeof(T)).wait();
  return v;
}

void run(xenithium::Fabric &f, int rows, bool norm, unsigned seed, bool ds) {
  k::MhcShape s;
  s.rows_cap = std::max(rows, 32);
  if (ds) s.hidden = 5120, s.eps = 1e-6f, s.norm_eps = 1e-20f, s.lag_pre = true;
  const int H = s.hidden, K = s.width();
  std::mt19937 rng(seed);
  std::normal_distribution<float> n01(0.f, 1.f);
  std::uniform_real_distribution<float> u(0.2f, 3.f);
  // fn: the trained matrices' size (rows of rms ~0.01-0.05) and scale / base near the trained ones, so the
  // coefficients are neither saturated nor flat
  std::vector<uint16_t> fn(static_cast<size_t>(k::kMhcMixes) * K);
  std::vector<float> fnf(fn.size());
  for (size_t i = 0; i < fn.size(); ++i) fnf[i] = k::bf16_value(fn[i] = k::bf16_bits(n01(rng) * 0.03f));
  std::vector<float> base(k::kMhcMixes), scale = {0.06f, 0.045f, 0.09f}, nw(H);
  for (auto &b : base) b = n01(rng);
  for (auto &w : nw) w = 1.f + 0.2f * n01(rng);
  std::vector<uint16_t> res(static_cast<size_t>(rows) * K), block(static_cast<size_t>(rows) * H);
  std::vector<float> resf(res.size()), blockf(block.size());
  for (int r = 0; r < rows; ++r)
    for (int st = 0; st < 4; ++st) {
      const float a = u(rng);
      for (int h = 0; h < H; ++h) {
        const size_t i = (static_cast<size_t>(r) * 4 + st) * H + h;
        resf[i] = k::bf16_value(res[i] = k::bf16_bits(n01(rng) * a));
      }
    }
  for (size_t i = 0; i < block.size(); ++i) blockf[i] = k::bf16_value(block[i] = k::bf16_bits(n01(rng)));

  std::vector<void *> mem;
  auto &q = f.compute(0);
  k::MhcWeights w{reinterpret_cast<const k::mhc_bf16 *>(up(f, fn, mem)), up(f, base, mem), up(f, scale, mem)};
  const float *nwd = norm ? up(f, nw, mem) : nullptr;
  k::MhcScratch sc{static_cast<float *>(f.alloc(0, k::mhc_part_floats(s) * 4)), static_cast<uint32_t *>(f.alloc(0, k::mhc_count_words(s) * 4))};
  mem.push_back(sc.part);
  mem.push_back(sc.count);
  q.memset(sc.count, 0, k::mhc_count_words(s) * 4).wait();
  auto *resd = reinterpret_cast<k::mhc_bf16 *>(up(f, res, mem));
  auto *blockd = reinterpret_cast<const k::mhc_bf16 *>(up(f, block, mem));
  auto *xd = static_cast<k::mhc_bf16 *>(f.alloc(0, static_cast<size_t>(rows) * H * 2));
  auto *mixd = static_cast<k::MhcMix *>(f.alloc(0, rows * sizeof(k::MhcMix)));
  mem.push_back(xd);
  mem.push_back(mixd);

  k::mhc_pre(q, s, rows, resd, w, sc, nwd, xd, mixd, nullptr).done.wait();
  const auto x1 = down(f, reinterpret_cast<const uint16_t *>(xd), static_cast<size_t>(rows) * H);
  const auto m1 = down(f, mixd, rows);
  k::mhc_pre(q, s, rows, resd, w, sc, nwd, xd, mixd, mixd).done.wait();  // lag: prev = the buffer it writes
  const auto x2 = down(f, reinterpret_cast<const uint16_t *>(xd), static_cast<size_t>(rows) * H);
  const auto m2 = down(f, mixd, rows);
  k::mhc_post(q, s, rows, resd, blockd, mixd).wait();
  const auto r1 = down(f, reinterpret_cast<const uint16_t *>(resd), res.size());

  std::vector<float> xr(static_cast<size_t>(rows) * H);
  std::vector<k::MhcMix> mr(rows);
  k::mhc_pre_ref(s, rows, resf.data(), fnf.data(), base.data(), scale.data(), norm ? nw.data() : nullptr, xr.data(), mr.data());
  double dp = 0, dc = 0;
  for (int r = 0; r < rows; ++r)
    for (int i = 0; i < 4; ++i) {
      dp = std::max(dp, static_cast<double>(std::fabs(m1[r].post[i] - mr[r].post[i])));
      dp = std::max(dp, static_cast<double>(std::fabs(m1[r].pre[i] - mr[r].pre[i])));
      for (int j = 0; j < 4; ++j) dc = std::max(dc, static_cast<double>(std::fabs(m1[r].comb[i * 4 + j] - mr[r].comb[i * 4 + j])));
    }
  BoundCmp cx(1.0 / 256);
  for (int r = 0; r < rows; ++r) cx.add_row(x1.data() + static_cast<size_t>(r) * H, xr.data() + static_cast<size_t>(r) * H, H);
  // post on the device's own coefficients (teacher-forced)
  std::vector<float> after = resf;
  k::mhc_post_ref(s, rows, after.data(), blockf.data(), m1.data());
  BoundCmp ca(1.0 / 256);
  for (int r = 0; r < rows * 4; ++r) ca.add_row(r1.data() + static_cast<size_t>(r) * H, after.data() + static_cast<size_t>(r) * H, H);

  char tag[64];
  std::snprintf(tag, sizeof tag, "%srows %d%s", ds ? "ds41 lag, hidden 5120, " : "", rows, norm ? ", norm" : "");
  char b[160];
  std::snprintf(b, sizeof b, "%s: pre and post max diff %.2e, comb max diff %.2e (<= 1e-5)", tag, dp, dc);
  expect(dp <= 1e-5 && dc <= 1e-5, b);
  expect(cx.ok(), std::string(tag) + ": x " + cx.text());
  expect(ca.ok(), std::string(tag) + ": streams after post " + ca.text());
  expect(std::memcmp(m1.data(), m2.data(), rows * sizeof(k::MhcMix)) == 0 && (ds || x1 == x2), std::string(tag) + ": second call, same mix bits");
  if (ds) {  // the second call's x: prev = the first call's mix (read before the call rewrote the buffer)
    std::vector<float> xr2(xr.size());
    std::vector<k::MhcMix> mr2(rows);
    k::mhc_pre_ref(s, rows, resf.data(), fnf.data(), base.data(), scale.data(), norm ? nw.data() : nullptr, xr2.data(), mr2.data(), nullptr, m1.data());
    BoundCmp c2(1.0 / 256);
    for (int r = 0; r < rows; ++r) c2.add_row(x2.data() + static_cast<size_t>(r) * H, xr2.data() + static_cast<size_t>(r) * H, H);
    expect(c2.ok(), std::string(tag) + ": x with prev = the mix buffer itself " + c2.text());
    // the head: collapse the streams after post with the device's mix
    auto *xc = static_cast<k::mhc_bf16 *>(f.alloc(0, static_cast<size_t>(rows) * H * 2));
    mem.push_back(xc);
    k::mhc_collapse(q, s, rows, resd, mixd, nwd, xc).wait();
    const auto xcv = down(f, reinterpret_cast<const uint16_t *>(xc), static_cast<size_t>(rows) * H);
    std::vector<float> r1f(r1.size()), xcr(xr.size());
    for (size_t i = 0; i < r1.size(); ++i) r1f[i] = k::bf16_value(r1[i]);
    k::mhc_collapse_ref(s, rows, r1f.data(), m2.data(), norm ? nw.data() : nullptr, xcr.data());
    BoundCmp cc(1.0 / 256);
    for (int r = 0; r < rows; ++r) cc.add_row(xcv.data() + static_cast<size_t>(r) * H, xcr.data() + static_cast<size_t>(r) * H, H);
    expect(cc.ok(), std::string(tag) + ": collapse " + cc.text());
  }

  // fused: from r1 (after post), run pre -> mix, then (post, pre) as two calls on one copy and as one call on another
  auto *res2 = reinterpret_cast<k::mhc_bf16 *>(up(f, r1, mem));
  k::mhc_pre(q, s, rows, resd, w, sc, nwd, xd, mixd, nullptr);
  k::mhc_post(q, s, rows, resd, blockd, mixd);
  k::mhc_pre(q, s, rows, resd, w, sc, nwd, xd, mixd, mixd).done.wait();
  const auto ra = down(f, reinterpret_cast<const uint16_t *>(resd), res.size());
  const auto xa = down(f, reinterpret_cast<const uint16_t *>(xd), static_cast<size_t>(rows) * H);
  const auto ma = down(f, mixd, rows);
  k::mhc_pre(q, s, rows, res2, w, sc, nwd, xd, mixd, nullptr);
  k::mhc_post_pre(q, s, rows, res2, blockd, w, sc, nwd, xd, mixd, mixd).done.wait();
  const auto rb = down(f, reinterpret_cast<const uint16_t *>(res2), res.size());
  const auto xb = down(f, reinterpret_cast<const uint16_t *>(xd), static_cast<size_t>(rows) * H);
  const auto mb = down(f, mixd, rows);
  expect(ra == rb && xa == xb && std::memcmp(ma.data(), mb.data(), rows * sizeof(k::MhcMix)) == 0,
         std::string(tag) + ": post_pre == post then pre, bit for bit");
  if (norm && !ds) {  // XEN_MHC_CACHE: the launches above kept the norm's first pass (unless the environment set 0)
    auto *res3 = reinterpret_cast<k::mhc_bf16 *>(up(f, r1, mem));
    k::mhc_cache_set(false);
    k::mhc_pre(q, s, rows, res3, w, sc, nwd, xd, mixd, nullptr);
    k::mhc_post_pre(q, s, rows, res3, blockd, w, sc, nwd, xd, mixd, mixd).done.wait();
    k::mhc_cache_set(true);
    expect(rb == down(f, reinterpret_cast<const uint16_t *>(res3), res.size()) &&
               xb == down(f, reinterpret_cast<const uint16_t *>(xd), static_cast<size_t>(rows) * H) &&
               std::memcmp(mb.data(), down(f, mixd, rows).data(), rows * sizeof(k::MhcMix)) == 0,
           std::string(tag) + ": the norm's second read (XEN_MHC_CACHE=0) == the kept first pass, bit for bit");
  }
  if (!ds) {  // XEN_HEAD_FUSE: the last post and the head's norm of the streams' mean, as two launches and as one
    auto *res4 = reinterpret_cast<k::mhc_bf16 *>(up(f, r1, mem)), *res5 = reinterpret_cast<k::mhc_bf16 *>(up(f, r1, mem));
    auto *o4 = static_cast<k::mhc_bf16 *>(f.alloc(0, static_cast<size_t>(rows) * H * 2)), *o5 = static_cast<k::mhc_bf16 *>(f.alloc(0, static_cast<size_t>(rows) * H * 2));
    mem.push_back(o4);
    mem.push_back(o5);
    const float *hw = up(f, nw, mem);
    k::mhc_post(q, s, rows, res4, blockd, mixd);
    k::mhc_mean_norm(q, rows, H, 4, res4, hw, s.norm_eps, o4);
    k::mhc_post_mean_norm(q, rows, H, 4, res5, blockd, mixd, hw, s.norm_eps, o5).wait();
    expect(down(f, reinterpret_cast<const uint16_t *>(res4), res.size()) == down(f, reinterpret_cast<const uint16_t *>(res5), res.size()) &&
               down(f, reinterpret_cast<const uint16_t *>(o4), static_cast<size_t>(rows) * H) ==
                   down(f, reinterpret_cast<const uint16_t *>(o5), static_cast<size_t>(rows) * H),
           std::string(tag) + ": post_mean_norm == post then mean_norm, bit for bit");
  }
  for (auto *p : mem) f.release(p);
}

}  // namespace

int main() {
  try {
    const auto loader = xenithium::l0::Loader::open();
    xenithium::Fabric f(loader, {0});
    unsigned seed = 1;
    for (bool ds : {false, true})
      for (int rows : {1, 4, 32, 48, 64, 300})
        for (bool norm : {false, true}) run(f, rows, norm, seed++, ds);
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
