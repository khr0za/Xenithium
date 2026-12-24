#include "xenithium/kernels/gemm/nvfp4.hpp"

#include <algorithm>
#include <stdexcept>

#include "nvfp4_body.hpp"
#include "xenithium/kernels/gemm/w8g32.hpp"

namespace xenithium::kernels {

template <int NT>
class Nvfp4Pf;

namespace {

// 17-32 rows: 32 = one item per tile and k part holds all rows (each weight expanded once), 16 = two items share the rows.
// Not measured yet: 32 needs about 108 of the 128 registers.
constexpr int kFp4ItemRows = 16;

template <int M, int CH, int HS>
sycl::event rows_ks(sycl::queue &q, const Fp4Job &J, int ks) {
  switch (ks) {
    case 16: return launch_rows<Fp4Src, M, CH, HS, 16>(q, J);
    case 8: return launch_rows<Fp4Src, M, CH, HS, 8>(q, J);
    case 4: return launch_rows<Fp4Src, M, CH, HS, 4>(q, J);
    case 2: return launch_rows<Fp4Src, M, CH, HS, 2>(q, J);
    default: return launch_rows<Fp4Src, M, CH, HS, 1>(q, J);
  }
}

sycl::event run_rows(sycl::queue &q, const Fp4Job &J, int ks) {
  if (J.m == 1) return rows_ks<1, 1, 1>(q, J, ks);
  if (J.m <= 4) return rows_ks<4, 1, 1>(q, J, ks);
  if (J.m <= 8) return rows_ks<8, 1, 1>(q, J, ks);
  if (J.m <= 16) return rows_ks<8, 2, 1>(q, J, ks);
  if constexpr (kFp4ItemRows == 32) return rows_ks<8, 4, 1>(q, J, ks);
  else return rows_ks<8, 2, 2>(q, J, ks);
}

template <int M, int CH>
sycl::event glu_ks(sycl::queue &q, const Fp4Job &J, const float *tab, bf16 *h, int ks) {
  switch (ks) {
    case 16: return launch_glu<Fp4Src, M, CH, 16>(q, J, tab, h);
    case 8: return launch_glu<Fp4Src, M, CH, 8>(q, J, tab, h);
    case 4: return launch_glu<Fp4Src, M, CH, 4>(q, J, tab, h);
    case 2: return launch_glu<Fp4Src, M, CH, 2>(q, J, tab, h);
    default: return launch_glu<Fp4Src, M, CH, 1>(q, J, tab, h);
  }
}

sycl::event run_glu(sycl::queue &q, const Fp4Job &J, const float *tab, bf16 *h, int ks) {
  if (J.m == 1) return glu_ks<1, 1>(q, J, tab, h, ks);
  if (J.m <= 4) return glu_ks<4, 1>(q, J, tab, h, ks);
  if (J.m <= 8) return glu_ks<8, 1>(q, J, tab, h, ks);
  if constexpr (kFp4ItemRows == 32)
    if (J.m > 16) return glu_ks<8, 4>(q, J, tab, h, ks);
  return glu_ks<8, 2>(q, J, tab, h, ks);
}

// 33+ rows on bf16 activations. A work-group is 16 items x 16 rows on NT tiles: per 128-k group the items expand the tiles'
// calls into one of two SLM buffers, meet at one barrier, and continue the rows' DPAS chains. Registers of 128 (modeled,
// NT = 2): acc 32, the open tile's sums 16, A 16, one SLM operand 8 = 72, or acc and the expansion's 18 before the barrier.
template <int NT>
sycl::event launch_pf(sycl::queue &q, const Fp4Job &job, bool rows_first) {
  constexpr int kWg = 16, MB = 16, kAcc = MB * kW, kCallBytes = kCall * 2;
  const Fp4Job J = job;
  const int rbs = (J.m + kWg * MB - 1) / (kWg * MB), cbs = (J.tiles + NT - 1) / NT;
  return q.submit([&](sycl::handler &h) {
    h.parallel_for<Nvfp4Pf<NT>>(sycl::nd_range<1>(static_cast<size_t>(rbs) * cbs * kWg, kWg), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
      esimd::slm_init<2 * NT * kFp4Calls * kCallBytes>();
      const int gid = static_cast<int>(it.get_group(0)), lid = static_cast<int>(it.get_local_id(0));
      const int rb = rows_first ? gid / cbs : gid % rbs, cb = rows_first ? gid % cbs : gid / rbs;
      const int m0 = (rb * kWg + lid) * MB, t0 = cb * NT;
      esimd::simd<float, NT * kAcc> acc(0.f);
      for (int g = 0; g < J.full; ++g) {
        const uint32_t buf = static_cast<uint32_t>((g & 1) * NT * kFp4Calls * kCallBytes);
        for (int u = lid; u < NT * kFp4Calls; u += kWg) {
          const int t = t0 + u / kFp4Calls, j = u % kFp4Calls;
          if (t >= J.tiles) continue;
          const esimd::simd<bf16, kCall> b = fp4t::expand_call(load_fp4<kFp4CallBytes>(J, codes_at(J, g, t, j)), fp4t::call_scales<kW>(load_fp4<kW>(J, scales_at(J, g, t, j))));
          esimd::slm_block_store<bf16, kCall>(buf + static_cast<uint32_t>(u * kCallBytes), b);
        }
        esimd::barrier();
        if (m0 >= J.m) continue;
        for (int i = 0; i < kFp4Calls / 2; ++i) {
          esimd::simd<bf16, 2 * MB * kKCall> a = fp4t::shift_a<2 * MB * kKCall>(load_a<MB>(J, m0, g * kGroup + 2 * i * kKCall));
#pragma unroll
          for (int tt = 0; tt < NT; ++tt) {
            if (t0 + tt >= J.tiles) continue;
            const uint32_t ops = buf + static_cast<uint32_t>((tt * kFp4Calls + i * 2) * kCallBytes);
            esimd::simd<float, kAcc> sum = acc.template select<kAcc, 1>(tt * kAcc).read();
#pragma unroll
            for (int j = 0; j < 2; ++j)
              dpas_rows<MB>(sum, esimd::slm_block_load<bf16, kCall>(ops + static_cast<uint32_t>(j * kCallBytes)), a.template select<MB * kKCall, 1>(j * MB * kKCall).read());
            acc.template select<kAcc, 1>(tt * kAcc) = sum;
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

}  // namespace

sycl::event nvfp4_gemm_swiglu(sycl::queue &q, int rows, const bf16 *x, const DenseWeights &w, const float *silu_tab, bf16 *h, int ksplit) {
  if (rows < 1 || rows > kMaxShape) throw std::invalid_argument("nvfp4_gemm_swiglu: rows 1..128");
  if (w.n % (2 * kW) || !silu_tab || !h) throw std::invalid_argument("nvfp4_gemm_swiglu: n / table / h");
  const int ks = split_of(w, ksplit), n_half = w.n / 2;
  sycl::event done;
  for (int r = 0; r < rows; r += kStepRows32) {
    Fp4Job J = fp4_job_of(w, x + static_cast<size_t>(r) * w.k, w.k, std::min(rows - r, kStepRows32));
    J.ld = n_half;
    done = run_glu(q, J, silu_tab, h + static_cast<size_t>(r) * n_half, ks);
  }
  return done;
}

sycl::event nvfp4_gemm(sycl::queue &q, int rows, const bf16 *x, const DenseWeights &w, float *y, int ksplit) {
  if (rows < 1 || rows > kMaxShape) throw std::invalid_argument("nvfp4_gemm: rows 1..128");
  const int ks = split_of(w, ksplit);
  sycl::event done;
  for (int r = 0; r < rows; r += kStepRows32) {
    Fp4Job J = fp4_job_of(w, x + static_cast<size_t>(r) * w.k, w.k, std::min(rows - r, kStepRows32));
    J.f32 = y + static_cast<size_t>(r) * w.n;
    J.ld = w.n;
    done = run_rows(q, J, ks);
  }
  return done;
}

sycl::event nvfp4_pf(sycl::queue &q, int m, const DenseWeights &w, const bf16 *a, int lda, const PfOut &out, const PfA8 *a8) {
  if (m < 1 || lda < w.k || lda % 8) throw std::invalid_argument("nvfp4_pf: bad m / lda");
  if (out.gate) throw std::invalid_argument("nvfp4_pf: no PfOut::gate");
  const W8PfA8 mode = w8g32_pf_a8();
  if (a8) a8 = a8->on();
  const bool int8 = (a8 && (a8->ready || m > kStepRows32)) || (mode != W8PfA8::off && m > kStepRows32);
  Fp4Job J = fp4_job_of(w, a, lda, m, int8);
  J.f32 = out.f32;
  J.b16 = out.b16;
  J.ld = out.ld > 0 ? out.ld : w.n;
  if (J.ld < w.n) throw std::invalid_argument("nvfp4_pf: ld < n");
  // two tiles per work-group where that still gives the card's 2,048 threads a work-group of 16 items each
  const long long wgs2 = static_cast<long long>((J.tiles + 1) / 2) * ((m + 255) / 256);
  if (int8) {
    const PfA8 d = a8 ? *a8 : w8g32_own_a8(q, m, w.k, mode == W8PfA8::row);
    if (!d.s) throw std::invalid_argument("nvfp4_pf: a PfA8 without scales");
    if (!d.ready) pf_a8_quantize(q, m, a, lda, w.k, d);
    if (m >= kPfXlMinRows && reinterpret_cast<uintptr_t>(d.q) % 64 == 0) return nvfp4_pf_a8_xl(q, m, w, d, out);
    const bool rows_first = 2ll * m > w.n;  // the activations' bytes against the codes'
    return wgs2 >= 128 ? launch_pf_a8<Fp4Src, 2>(q, J, d, rows_first) : launch_pf_a8<Fp4Src, 1>(q, J, d, rows_first);
  }
  if (m <= kStepRows32) return run_rows(q, J, 1);
  if (m >= kPfXlMinRows && J.a2d) return nvfp4_pf_xl(q, m, w, a, lda, out);
  const bool rows_first = 4ll * m > w.n;
  return wgs2 >= 128 ? launch_pf<2>(q, J, rows_first) : launch_pf<1>(q, J, rows_first);
}

bool nvfp4_pf_swiglu_fits(int m, const DenseWeights &w, const bf16 *a, int lda) {
  if (w.kind != DenseKind::nvfp4 || m < kPfXlMinRows || w.n % (2 * kW)) return false;
  return fp4_job_of(w, a, lda, m).a2d;
}

sycl::event nvfp4_pf_swiglu(sycl::queue &q, int m, const DenseWeights &w, const bf16 *a, int lda, const float *silu_tab, bf16 *h, int ldh) {
  if (!nvfp4_pf_swiglu_fits(m, w, a, lda) || !silu_tab || !h || ldh < w.n / 2) throw std::invalid_argument("nvfp4_pf_swiglu");
  const W8PfA8 mode = w8g32_pf_a8();
  if (mode == W8PfA8::off) return nvfp4_pf_xl(q, m, w, a, lda, {.ld = ldh}, silu_tab, h);
  const PfA8 d = w8g32_own_a8(q, m, w.k, mode == W8PfA8::row);
  pf_a8_quantize(q, m, a, lda, w.k, d);
  return nvfp4_pf_a8_xl(q, m, w, d, {.ld = ldh}, silu_tab, h);
}

}  // namespace xenithium::kernels
