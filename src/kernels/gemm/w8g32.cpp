#include "xenithium/kernels/gemm/w8g32.hpp"

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <mutex>
#include <stdexcept>
#include <string>
#include <string_view>

#include "w8g32_body.hpp"
#include "xenithium/util/env.hpp"

namespace xenithium::kernels {

template <int NT>
class W8G32Pf;

namespace {

template <int M, int CH, int HS>
sycl::event rows_ks(sycl::queue &q, const Job &J, int ks) {
  switch (ks) {
    case 16: return launch_rows<I8g32Src, M, CH, HS, 16>(q, J);
    case 8: return launch_rows<I8g32Src, M, CH, HS, 8>(q, J);
    case 4: return launch_rows<I8g32Src, M, CH, HS, 4>(q, J);
    case 2: return launch_rows<I8g32Src, M, CH, HS, 2>(q, J);
    default: return launch_rows<I8g32Src, M, CH, HS, 1>(q, J);
  }
}

sycl::event run_rows(sycl::queue &q, const Job &J, int ks) {
  if (J.m == 1) return rows_ks<1, 1, 1>(q, J, ks);
  if (J.m <= 4) return rows_ks<4, 1, 1>(q, J, ks);
  if (J.m <= 8) return rows_ks<8, 1, 1>(q, J, ks);
  return J.m <= 16 ? rows_ks<8, 2, 1>(q, J, ks) : rows_ks<8, 2, 2>(q, J, ks);
}

template <int M, int CH>
sycl::event glu_ks(sycl::queue &q, const Job &J, const float *tab, bf16 *h, int ks) {
  switch (ks) {
    case 16: return launch_glu<I8g32Src, M, CH, 16>(q, J, tab, h);
    case 8: return launch_glu<I8g32Src, M, CH, 8>(q, J, tab, h);
    case 4: return launch_glu<I8g32Src, M, CH, 4>(q, J, tab, h);
    case 2: return launch_glu<I8g32Src, M, CH, 2>(q, J, tab, h);
    default: return launch_glu<I8g32Src, M, CH, 1>(q, J, tab, h);
  }
}

sycl::event run_glu(sycl::queue &q, const Job &J, const float *tab, bf16 *h, int ks) {
  if (J.m == 1) return glu_ks<1, 1>(q, J, tab, h, ks);
  if (J.m <= 4) return glu_ks<4, 1>(q, J, tab, h, ks);
  if (J.m <= 8) return glu_ks<8, 1>(q, J, tab, h, ks);
  return glu_ks<8, 2>(q, J, tab, h, ks);
}

// ---- 33+ rows: the widened weights shared in SLM --------------------------------------------------------------
// pf_dense's SLM body for this kind: a work-group is 16 items x 16 rows on NT tiles; per 128-k group the items widen the
// tiles' codes into one of two SLM buffers, meet at one barrier, and run the rows. Registers of 128 (modeled, NT = 2):
// acc 32, sum 16, A 16, one SLM operand 8, scales 4 = 76.
template <int NT>
sycl::event launch_pf(sycl::queue &q, const Job &job, bool rows_first) {
  constexpr int kWg = 16, MB = 16, kAcc = MB * kW, kCallBytes = kCall * 2;
  const Job J = job;
  const int rbs = (J.m + kWg * MB - 1) / (kWg * MB), cbs = (J.tiles + NT - 1) / NT;
  return q.submit([&](sycl::handler &h) {
    h.parallel_for<W8G32Pf<NT>>(sycl::nd_range<1>(static_cast<size_t>(rbs) * cbs * kWg, kWg), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
      esimd::slm_init<2 * NT * kDenseCalls * kCallBytes>();
      const int gid = static_cast<int>(it.get_group(0)), lid = static_cast<int>(it.get_local_id(0));
      const int rb = rows_first ? gid / cbs : gid % rbs, cb = rows_first ? gid % cbs : gid / rbs;
      const int m0 = (rb * kWg + lid) * MB, t0 = cb * NT;
      esimd::simd<float, NT * kAcc> acc(0.f);
      for (int g = 0; g < J.full + (J.tail > 0 ? 1 : 0); ++g) {
        const int groups = g < J.full ? kGroup / kI8G32 : J.tail;
        const uint32_t buf = static_cast<uint32_t>((g & 1) * NT * kDenseCalls * kCallBytes);
        for (int u = lid; u < NT * kDenseCalls; u += kWg) {
          const int t = t0 + u / kDenseCalls, j = u % kDenseCalls;
          if (t >= J.tiles || j >= groups * 2) continue;
          esimd::slm_block_store<bf16, kCall>(buf + static_cast<uint32_t>(u * kCallBytes),
                                              widen(esimd::block_load<int8_t, kCall>(J.w + code_at(J, g, t, j / 2) + (j & 1) * kCall)));
        }
        esimd::barrier();
        if (m0 >= J.m) continue;
        for (int i = 0; i < groups; ++i) {
          esimd::simd<bf16, 2 * MB * kKCall> a = load_a<MB>(J, m0, g * kGroup + i * kI8G32);
#pragma unroll
          for (int tt = 0; tt < NT; ++tt) {
            if (t0 + tt >= J.tiles) continue;
            const uint32_t ops = buf + static_cast<uint32_t>((tt * kDenseCalls + i * 2) * kCallBytes);
            esimd::simd<float, kAcc> sum(0.f);
#pragma unroll
            for (int j = 0; j < 2; ++j)
              dpas_rows<MB>(sum, esimd::slm_block_load<bf16, kCall>(ops + static_cast<uint32_t>(j * kCallBytes)),
                            a.template select<MB * kKCall, 1>(j * MB * kKCall).read());
            const esimd::simd<bf16, kW> sb = esimd::block_load<bf16, kW>(J.scale + code_at(J, g, t0 + tt, i) / kI8G32);
            const esimd::simd<float, kW> s = sb;
            fold<MB>(acc, tt * kAcc, sum, s);
          }
        }
      }
#pragma unroll
      for (int tt = 0; tt < NT; ++tt)
#pragma unroll
        for (int r = 0; r < MB; ++r)
          if (t0 + tt < J.tiles && m0 + r < J.m) store_row(J, m0 + r, t0 + tt, acc.template select<kW, 1>(tt * kAcc + r * kW).read());
    });
  });
}

// w8g32_pf_set_a8's own activation scratch, by device: codes [m][k] and scales, grown on demand (prefill calls are
// host-ordered per card).
// XEN_W8_PF_A8 (off | row | group; unset or empty = off) sets the mode at its first use, w8g32_pf_set_a8 or _default_a8 after that.
W8PfA8 pf_a8_from_env() {
  const std::string v(util::env_text("XEN_W8_PF_A8").value_or(""));
  if (v.empty() || v == "off") return W8PfA8::off;
  if (v != "row" && v != "group") throw std::invalid_argument("XEN_W8_PF_A8: off, row or group, got " + v);
  std::fprintf(stderr, "w8g32: XEN_W8_PF_A8=%s: prefill calls of 33+ rows run on int8 activations\n", v.c_str());
  return v == "row" ? W8PfA8::row : W8PfA8::group;
}
std::atomic<W8PfA8> &pf_a8_mode() {
  static std::atomic<W8PfA8> mode{pf_a8_from_env()};
  return mode;
}
}  // namespace

PfA8 w8g32_own_a8(sycl::queue &q, int m, int k, bool row) {
  struct Buf {
    int8_t *q = nullptr;
    float *s = nullptr;
    size_t codes = 0, scales = 0;
  };
  static std::mutex mu;
  static std::map<size_t, Buf> bufs;
  const std::lock_guard<std::mutex> lk(mu);
  Buf &b = bufs[std::hash<sycl::device>{}(q.get_device())];
  const size_t codes = static_cast<size_t>(m) * k, scales = pf_a8_scales(m, k);
  if (b.codes < codes || b.scales < scales) {
    q.wait();
    if (b.q) sycl::free(b.q, q);
    if (b.s) sycl::free(b.s, q);
    b.codes = std::max(b.codes, codes), b.scales = std::max(b.scales, scales);
    b.q = sycl::aligned_alloc_device<int8_t>(4096, b.codes, q);
    b.s = sycl::aligned_alloc_device<float>(4096, b.scales, q);
    if (!b.q || !b.s) throw std::runtime_error("w8g32_pf: the int8 activation scratch");
    q.memset(b.s, 0, b.scales * 4);  // the pad rows' scales stay finite
  }
  return PfA8{.q = b.q, .s = b.s, .row = row};
}

namespace {
int split_of(const DenseWeights &w, int ksplit) {
  const int want = std::min({ksplit <= 0 ? dense_auto_ksplit(w.n, w.k) : ksplit, 16, w.k / kGroup});
  int ks = 1;
  while (ks * 2 <= want) ks *= 2;
  return ks;
}
}  // namespace

sycl::event w8g32_gemm_swiglu(sycl::queue &q, int rows, const bf16 *x, const DenseWeights &w, const float *silu_tab, bf16 *h, int ksplit) {
  if (rows < 1 || rows > kMaxShape) throw std::invalid_argument("w8g32_gemm_swiglu: rows 1..128");
  if (w.n % (2 * kW) || !silu_tab || !h) throw std::invalid_argument("w8g32_gemm_swiglu: n / table / h");
  const int ks = split_of(w, ksplit), n_half = w.n / 2;
  sycl::event done;
  for (int r = 0; r < rows; r += kStepRows32) {
    Job J = job_of(w, x + static_cast<size_t>(r) * w.k, w.k, std::min(rows - r, kStepRows32));
    J.ld = n_half;
    done = run_glu(q, J, silu_tab, h + static_cast<size_t>(r) * n_half, ks);
  }
  return done;
}

sycl::event w8g32_gemm(sycl::queue &q, int rows, const bf16 *x, const DenseWeights &w, float *y, int ksplit) {
  if (rows < 1 || rows > kMaxShape) throw std::invalid_argument("w8g32_gemm: rows 1..128");
  const int ks = split_of(w, ksplit);
  sycl::event done;
  for (int r = 0; r < rows; r += kStepRows32) {
    Job J = job_of(w, x + static_cast<size_t>(r) * w.k, w.k, std::min(rows - r, kStepRows32));
    J.f32 = y + static_cast<size_t>(r) * w.n;
    J.ld = w.n;
    done = run_rows(q, J, ks);
  }
  return done;
}

void w8g32_pf_set_a8(W8PfA8 mode) { pf_a8_mode() = mode; }
W8PfA8 w8g32_pf_a8() { return pf_a8_mode(); }
void w8g32_pf_default_a8(W8PfA8 mode) {
  if (!util::env_set("XEN_W8_PF_A8")) pf_a8_mode() = mode;
}
size_t w8g32_pf_a8_scratch_bytes(int m, int k) { return static_cast<size_t>(m) * static_cast<size_t>(k) + pf_a8_scales(m, k) * 4; }

sycl::event w8g32_pf(sycl::queue &q, int m, const DenseWeights &w, const bf16 *a, int lda, const PfOut &out, const PfA8 *a8) {
  if (m < 1 || lda < w.k || lda % 8) throw std::invalid_argument("w8g32_pf: bad m / lda");
  if (out.gate) throw std::invalid_argument("w8g32_pf: no PfOut::gate");
  Job J = job_of(w, a, lda, m);
  J.f32 = out.f32;
  J.b16 = out.b16;
  J.ld = out.ld > 0 ? out.ld : w.n;
  if (J.ld < w.n) throw std::invalid_argument("w8g32_pf: ld < n");
  // two tiles per work-group where that still gives the card's 2,048 threads a work-group of 16 items each
  const long long wgs2 = static_cast<long long>((J.tiles + 1) / 2) * ((m + 255) / 256);
  const W8PfA8 mode = pf_a8_mode();
  if (a8) a8 = a8->on();
  if ((a8 && (a8->ready || m > kStepRows32)) || (mode != W8PfA8::off && m > kStepRows32)) {
    const PfA8 d = a8 ? *a8 : w8g32_own_a8(q, m, w.k, mode == W8PfA8::row);
    if (!d.s) throw std::invalid_argument("w8g32_pf: a PfA8 without scales");
    if (!d.ready) pf_a8_quantize(q, m, a, lda, w.k, d);
    if (m >= kPfXlMinRows && J.tail == 0 && reinterpret_cast<uintptr_t>(d.q) % 64 == 0) return w8g32_pf_a8_xl(q, m, w, d, out);
    const bool rows_first = m > w.n;
    return wgs2 >= 128 ? launch_pf_a8<I8g32Src, 2>(q, J, d, rows_first) : launch_pf_a8<I8g32Src, 1>(q, J, d, rows_first);
  }
  if (m <= kStepRows32) return run_rows(q, J, 1);
  if (m >= kPfXlMinRows && J.tail == 0 && J.a2d) return w8g32_pf_xl(q, m, w, a, lda, out);
  const bool rows_first = 2ll * m > w.n;  // A (2 bytes) outweighs the codes: a row block's work-groups side by side
  return wgs2 >= 128 ? launch_pf<2>(q, J, rows_first) : launch_pf<1>(q, J, rows_first);
}

bool w8g32_pf_swiglu_fits(int m, const DenseWeights &w, const bf16 *a, int lda) {
  if (w.kind != DenseKind::i8g32 || m < kPfXlMinRows || w.n % (2 * kW)) return false;
  const Job J = job_of(w, a, lda, m);
  return J.tail == 0 && J.a2d;
}

sycl::event w8g32_pf_swiglu(sycl::queue &q, int m, const DenseWeights &w, const bf16 *a, int lda, const float *silu_tab, bf16 *h, int ldh) {
  if (!w8g32_pf_swiglu_fits(m, w, a, lda) || !silu_tab || !h || ldh < w.n / 2) throw std::invalid_argument("w8g32_pf_swiglu");
  const W8PfA8 mode = pf_a8_mode();
  if (mode == W8PfA8::off) return w8g32_pf_xl(q, m, w, a, lda, {.ld = ldh}, silu_tab, h);
  const PfA8 d = w8g32_own_a8(q, m, w.k, mode == W8PfA8::row);
  pf_a8_quantize(q, m, a, lda, w.k, d);
  return w8g32_pf_a8_xl(q, m, w, d, {.ld = ldh}, silu_tab, h);
}

}  // namespace xenithium::kernels
