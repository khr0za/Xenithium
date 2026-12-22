// Xenithium · SYCL kernels for Mistral 5 NemoChonk-Nano-95B-A7B-Preview.
#include "xenithium/arch/nemochonk/kernels.hpp"

#include <bit>
#include <cmath>
#include <functional>
#include <limits>
#include <sycl/ext/intel/esimd.hpp>

namespace xenithium::arch::nemochonk {
namespace {

LaunchLog *g_log = nullptr;

void note(const sycl::queue &q, Stage stage, const sycl::event &ev) {
  if (g_log && g_log->queue && *g_log->queue == q) g_log->launches.emplace_back(stage, ev);
}

namespace esimd = sycl::ext::intel::esimd;
namespace xmx = esimd::xmx;

constexpr auto kPastL2 = esimd::properties{
    esimd::cache_hint_L1<esimd::cache_hint::cached>,
    esimd::cache_hint_L2<esimd::cache_hint::uncached>,
    esimd::alignment<16>,
};

// Exact bit-level E2M1 nibble -> BF16 SIMD decode (zero LUT, pure 16-bit integer bit ops).
template <int N>
inline esimd::simd<bf16, N> e2m1_nibbles_to_bf16(esimd::simd<uint8_t, N> nib) SYCL_ESIMD_FUNCTION {
  esimd::simd<uint16_t, N> n16 = nib;
  esimd::simd<uint16_t, N> sign = (n16 & static_cast<uint16_t>(8)) << 12;
  esimd::simd<uint16_t, N> mag = n16 & static_cast<uint16_t>(7);
  esimd::simd<uint16_t, N> bits = (mag << 6) + static_cast<uint16_t>(0x3F00u);
  bits.merge(static_cast<uint16_t>(0x3F00u), mag == static_cast<uint16_t>(1));
  bits.merge(static_cast<uint16_t>(0x0000u), mag == static_cast<uint16_t>(0));
  bits |= sign;
  return bits.template bit_cast_view<bf16>().read();
}

// Unpack one 128-byte VNNI slice ([k_pair=8][lane=16]) -> 256 bf16 XMX DPAS B-operand.
inline esimd::simd<bf16, 256> mxfp4_vnni_call(esimd::simd<uint8_t, 128> bytes) SYCL_ESIMD_FUNCTION {
  esimd::simd<bf16, 256> b;
  b.select<128, 2>(0) = e2m1_nibbles_to_bf16<128>(bytes & static_cast<uint8_t>(0x0Fu));
  b.select<128, 2>(1) = e2m1_nibbles_to_bf16<128>(bytes >> static_cast<uint8_t>(4));
  return b;
}

inline esimd::simd<float, 16> e8m0_scales16(const uint8_t *s_ptr) SYCL_ESIMD_FUNCTION {
  const esimd::simd<uint8_t, 16> raw = esimd::block_load<uint8_t, 16>(s_ptr, kPastL2);
  esimd::simd<uint32_t, 16> bits = esimd::simd<uint32_t, 16>(raw) << 23;
  return bits.template bit_cast_view<float>().read();
}

inline esimd::simd<bf16, 16> esimd_clamped_relu2_v16(esimd::simd<float, 16> x, float clamp_scale) SYCL_ESIMD_FUNCTION {
  esimd::simd<float, 16> z = esimd::max<float>(x, 0.0f) / clamp_scale;
  esimd::simd<float, 16> e = esimd::exp(-2.0f * z);
  esimd::simd<float, 16> c = clamp_scale * ((1.0f - e) / (1.0f + e));
  esimd::simd<float, 16> r = esimd::simd<bf16, 16>(c);
  r.merge(0.0f, x <= 0.0f);
  return esimd::simd<bf16, 16>(r * r);
}

inline float clamped_relu2_val(float x, float clamp_scale) {
  const float c = clamp_scale * sycl::tanh(x / clamp_scale);
  const float r = static_cast<float>(static_cast<bf16>(c));
  const float pos = r > 0.0f ? r : 0.0f;
  return pos * pos;
}

inline float silu_f32(float x) {
  return x / (1.0f + sycl::exp(-x));
}

inline float softplus_f32(float x) {
  return x > 20.0f ? x : sycl::log1p(sycl::exp(x));
}

}  // namespace

void log_launches(LaunchLog *log) { g_log = log; }

sycl::event wide_read_rmsnorm(sycl::queue &q, int rows, int hidden, int streams,
                              const bf16 *R, const float *read_logit, const bf16 *weight, float eps,
                              bf16 *out) {
  // Fast ESIMD path: 16 threads/row, coalesced 128-byte block_load<bf16, 64>, 64-byte SLM reduction.
  if (streams <= 4 && (hidden % 1024) == 0 && (hidden / 1024) <= 4) {
    constexpr int kThr = 16;
    const int chunks = hidden / 1024;  // 3 for hidden=3072 -> 192 elems/thread
    return q.submit([&](sycl::handler &h) {
      h.parallel_for(sycl::nd_range<1>(static_cast<size_t>(rows) * kThr, kThr),
                     [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
                       esimd::slm_init<kThr * sizeof(float)>();
                       const int r = static_cast<int>(it.get_group(0));
                       const int tid = static_cast<int>(it.get_local_id(0));
                       esimd::simd<float, 4> rl(0.0f);
                       for (int s = 0; s < streams; ++s) rl[s] = read_logit[s];
                       esimd::simd<bf16, 4> sig_b = 1.0f / (esimd::simd<float, 4>(1.0f) + esimd::exp(-rl));
                       esimd::simd<float, 4> f = sig_b;

                       const bf16 *row_r = R + static_cast<size_t>(r) * streams * hidden;
                       esimd::simd<float, 64> xf[4];
                       esimd::simd<float, 64> ssq(0.0f);
                       const int base = tid * chunks * 64;
                       for (int c = 0; c < chunks; ++c) {
                         const int off = base + c * 64;
                         esimd::simd<float, 64> mix(0.0f);
                         for (int s = 0; s < streams; ++s) {
                           esimd::simd<bf16, 64> rv = esimd::block_load<bf16, 64>(row_r + static_cast<size_t>(s) * hidden + off);
                           mix += static_cast<float>(f[s]) * esimd::simd<float, 64>(rv);
                         }
                         esimd::simd<bf16, 64> xb = mix;
                         esimd::simd<float, 64> xv = xb;
                         xf[c] = xv;
                         ssq += xv * xv;
                       }
                       esimd::slm_scalar_store<float>(static_cast<uint32_t>(tid * sizeof(float)),
                                                      esimd::reduce<float>(ssq, std::plus<>()));
                       esimd::barrier();
                       const float sum_sq = esimd::reduce<float>(esimd::slm_block_load<float, kThr>(0), std::plus<>());
                       const float inv_rms = 1.0f / esimd::sqrt(esimd::simd<float, 1>(sum_sq / static_cast<float>(hidden) + eps))[0];
                       bf16 *dst = out + static_cast<size_t>(r) * hidden;
                       for (int c = 0; c < chunks; ++c) {
                         const int off = base + c * 64;
                         esimd::simd<bf16, 64> wv = esimd::block_load<bf16, 64>(weight + off);
                         esimd::simd<bf16, 64> ov = xf[c] * inv_rms * esimd::simd<float, 64>(wv);
                         esimd::block_store<bf16, 64>(dst + off, ov);
                       }
                     });
    });
  }
  constexpr int kWg = 256;
  constexpr int kMaxReg = 16;  // covers hidden <= 4096 (NemoChonk = 3072 -> 12 floats/lane, ZERO SLM!)
  if (hidden <= kWg * kMaxReg) {
    return q.submit([&](sycl::handler &h) {
      h.parallel_for(sycl::nd_range<1>(static_cast<size_t>(rows) * kWg, kWg),
                     [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                       const int r = static_cast<int>(it.get_group(0));
                       const int lid = static_cast<int>(it.get_local_id(0));
                       auto g = it.get_group();
                       float factors[4];
                       for (int s = 0; s < streams; ++s) {
                         const float sig = 1.0f / (1.0f + sycl::exp(-read_logit[s]));
                         factors[s] = static_cast<float>(static_cast<bf16>(sig));
                       }
                       const bf16 *row_r = R + static_cast<size_t>(r) * streams * hidden;
                       float xr[kMaxReg];
                       float sum_sq = 0.0f;
                       int j = 0;
                       for (int d = lid; d < hidden; d += kWg, ++j) {
                         float mix = 0.0f;
                         for (int s = 0; s < streams; ++s) {
                           mix += factors[s] * static_cast<float>(row_r[static_cast<size_t>(s) * hidden + d]);
                         }
                         const float xb = static_cast<float>(static_cast<bf16>(mix));
                         xr[j] = xb;
                         sum_sq += xb * xb;
                       }
                       sum_sq = sycl::reduce_over_group(g, sum_sq, sycl::plus<float>());
                       const float inv_rms = sycl::rsqrt(sum_sq / static_cast<float>(hidden) + eps);
                       bf16 *dst = out + static_cast<size_t>(r) * hidden;
                       j = 0;
                       for (int d = lid; d < hidden; d += kWg, ++j) {
                         dst[d] = static_cast<bf16>(xr[j] * inv_rms * static_cast<float>(weight[d]));
                       }
                     });
    });
  }
  return q.submit([&](sycl::handler &h) {
    sycl::local_accessor<float, 1> x_slm(static_cast<size_t>(hidden), h);
    h.parallel_for(sycl::nd_range<1>(static_cast<size_t>(rows) * kWg, kWg), [=](sycl::nd_item<1> it) {
      const int r = static_cast<int>(it.get_group(0));
      const int lid = static_cast<int>(it.get_local_id(0));
      auto g = it.get_group();
      float factors[4];
      for (int s = 0; s < streams; ++s) {
        const float sig = 1.0f / (1.0f + sycl::exp(-read_logit[s]));
        factors[s] = static_cast<float>(static_cast<bf16>(sig));
      }
      const bf16 *row_r = R + static_cast<size_t>(r) * streams * hidden;
      float sum_sq = 0.0f;
      for (int d = lid; d < hidden; d += kWg) {
        float mix = 0.0f;
        for (int s = 0; s < streams; ++s) {
          mix += factors[s] * static_cast<float>(row_r[static_cast<size_t>(s) * hidden + d]);
        }
        const float xb = static_cast<float>(static_cast<bf16>(mix));
        x_slm[d] = xb;
        sum_sq += xb * xb;
      }
      sum_sq = sycl::reduce_over_group(g, sum_sq, sycl::plus<float>());
      const float inv_rms = sycl::rsqrt(sum_sq / static_cast<float>(hidden) + eps);
      bf16 *dst = out + static_cast<size_t>(r) * hidden;
      for (int d = lid; d < hidden; d += kWg) {
        dst[d] = static_cast<bf16>(x_slm[d] * inv_rms * static_cast<float>(weight[d]));
      }
    });
  });
}

sycl::event wide_read_rmsnorm_pair(sycl::queue &q, int rows, int hidden, int streams,
                                   const bf16 *R,
                                   const float *read_logit_a, const bf16 *weight_a, bf16 *out_a,
                                   const float *read_logit_b, const bf16 *weight_b, bf16 *out_b,
                                   float eps) {
  // Fast ESIMD path: 16 threads/row, single R pass via coalesced 128-byte block_load<bf16, 64>, 1 barrier for both norms.
  if (streams <= 4 && (hidden % 1024) == 0 && (hidden / 1024) <= 4) {
    constexpr int kThr = 16;
    const int chunks = hidden / 1024;  // 3 for hidden=3072
    return q.submit([&](sycl::handler &h) {
      h.parallel_for(sycl::nd_range<1>(static_cast<size_t>(rows) * kThr, kThr),
                     [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
                       esimd::slm_init<2 * kThr * sizeof(float)>();
                       const int r = static_cast<int>(it.get_group(0));
                       const int tid = static_cast<int>(it.get_local_id(0));
                       esimd::simd<float, 4> rla(0.0f), rlb(0.0f);
                       for (int s = 0; s < streams; ++s) {
                         rla[s] = read_logit_a[s];
                         rlb[s] = read_logit_b[s];
                       }
                       esimd::simd<bf16, 4> siga = 1.0f / (esimd::simd<float, 4>(1.0f) + esimd::exp(-rla));
                       esimd::simd<bf16, 4> sigb = 1.0f / (esimd::simd<float, 4>(1.0f) + esimd::exp(-rlb));
                       esimd::simd<float, 4> fa = siga;
                       esimd::simd<float, 4> fb = sigb;

                       const bf16 *row_r = R + static_cast<size_t>(r) * streams * hidden;
                       esimd::simd<float, 64> xfa[4], xfb[4];
                       esimd::simd<float, 64> ssq_a(0.0f), ssq_b(0.0f);
                       const int base = tid * chunks * 64;
                       for (int c = 0; c < chunks; ++c) {
                         const int off = base + c * 64;
                         esimd::simd<float, 64> ma(0.0f), mb(0.0f);
                         for (int s = 0; s < streams; ++s) {
                           esimd::simd<float, 64> rv = esimd::block_load<bf16, 64>(row_r + static_cast<size_t>(s) * hidden + off);
                           ma += static_cast<float>(fa[s]) * rv;
                           mb += static_cast<float>(fb[s]) * rv;
                         }
                         esimd::simd<bf16, 64> xba = ma;
                         esimd::simd<bf16, 64> xbb = mb;
                         esimd::simd<float, 64> xva = xba;
                         esimd::simd<float, 64> xvb = xbb;
                         xfa[c] = xva;
                         xfb[c] = xvb;
                         ssq_a += xva * xva;
                         ssq_b += xvb * xvb;
                       }
                       esimd::slm_scalar_store<float>(static_cast<uint32_t>(tid * sizeof(float)),
                                                      esimd::reduce<float>(ssq_a, std::plus<>()));
                       esimd::slm_scalar_store<float>(static_cast<uint32_t>((kThr + tid) * sizeof(float)),
                                                      esimd::reduce<float>(ssq_b, std::plus<>()));
                       esimd::barrier();
                       const float sum_a = esimd::reduce<float>(esimd::slm_block_load<float, kThr>(0), std::plus<>());
                       const float sum_b = esimd::reduce<float>(esimd::slm_block_load<float, kThr>(kThr * sizeof(float)), std::plus<>());
                       const float inv_a = 1.0f / esimd::sqrt(esimd::simd<float, 1>(sum_a / static_cast<float>(hidden) + eps))[0];
                       const float inv_b = 1.0f / esimd::sqrt(esimd::simd<float, 1>(sum_b / static_cast<float>(hidden) + eps))[0];
                       bf16 *da = out_a + static_cast<size_t>(r) * hidden;
                       bf16 *db = out_b + static_cast<size_t>(r) * hidden;
                       for (int c = 0; c < chunks; ++c) {
                         const int off = base + c * 64;
                         esimd::simd<bf16, 64> wa = esimd::block_load<bf16, 64>(weight_a + off);
                         esimd::simd<bf16, 64> wb = esimd::block_load<bf16, 64>(weight_b + off);
                         esimd::simd<bf16, 64> oa = xfa[c] * inv_a * esimd::simd<float, 64>(wa);
                         esimd::simd<bf16, 64> ob = xfb[c] * inv_b * esimd::simd<float, 64>(wb);
                         esimd::block_store<bf16, 64>(da + off, oa);
                         esimd::block_store<bf16, 64>(db + off, ob);
                       }
                     });
    });
  }
  constexpr int kWg = 256;
  constexpr int kMaxReg = 16;  // covers hidden <= 4096 (NemoChonk = 3072 -> 12+12 floats/lane, ZERO SLM!)
  if (hidden <= kWg * kMaxReg) {
    return q.submit([&](sycl::handler &h) {
      h.parallel_for(sycl::nd_range<1>(static_cast<size_t>(rows) * kWg, kWg),
                     [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                       const int r = static_cast<int>(it.get_group(0));
                       const int lid = static_cast<int>(it.get_local_id(0));
                       auto g = it.get_group();
                       float fa[4], fb[4];
                       for (int s = 0; s < streams; ++s) {
                         fa[s] = static_cast<float>(static_cast<bf16>(1.0f / (1.0f + sycl::exp(-read_logit_a[s]))));
                         fb[s] = static_cast<float>(static_cast<bf16>(1.0f / (1.0f + sycl::exp(-read_logit_b[s]))));
                       }
                       const bf16 *row_r = R + static_cast<size_t>(r) * streams * hidden;
                       float xra[kMaxReg], xrb[kMaxReg];
                       float ssq_a = 0.0f, ssq_b = 0.0f;
                       int j = 0;
                       for (int d = lid; d < hidden; d += kWg, ++j) {
                         float ma = 0.0f, mb = 0.0f;
                         for (int s = 0; s < streams; ++s) {
                           const float rv = static_cast<float>(row_r[static_cast<size_t>(s) * hidden + d]);
                           ma += static_cast<float>(fa[s]) * rv;
                           mb += static_cast<float>(fb[s]) * rv;
                         }
                         const float xa = static_cast<float>(static_cast<bf16>(ma));
                         const float xb = static_cast<float>(static_cast<bf16>(mb));
                         xra[j] = xa;
                         xrb[j] = xb;
                         ssq_a += xa * xa;
                         ssq_b += xb * xb;
                       }
                       const float inv_a =
                           sycl::rsqrt(sycl::reduce_over_group(g, ssq_a, sycl::plus<float>()) / static_cast<float>(hidden) + eps);
                       const float inv_b =
                           sycl::rsqrt(sycl::reduce_over_group(g, ssq_b, sycl::plus<float>()) / static_cast<float>(hidden) + eps);
                       bf16 *da = out_a + static_cast<size_t>(r) * hidden;
                       bf16 *db = out_b + static_cast<size_t>(r) * hidden;
                       j = 0;
                       for (int d = lid; d < hidden; d += kWg, ++j) {
                         da[d] = static_cast<bf16>(xra[j] * inv_a * static_cast<float>(weight_a[d]));
                         db[d] = static_cast<bf16>(xrb[j] * inv_b * static_cast<float>(weight_b[d]));
                       }
                     });
    });
  }
  return q.submit([&](sycl::handler &h) {
    sycl::local_accessor<float, 1> xa_slm(static_cast<size_t>(hidden), h);
    sycl::local_accessor<float, 1> xb_slm(static_cast<size_t>(hidden), h);
    h.parallel_for(sycl::nd_range<1>(static_cast<size_t>(rows) * kWg, kWg), [=](sycl::nd_item<1> it) {
      const int r = static_cast<int>(it.get_group(0));
      const int lid = static_cast<int>(it.get_local_id(0));
      auto g = it.get_group();
      float fa[4], fb[4];
      for (int s = 0; s < streams; ++s) {
        fa[s] = static_cast<float>(static_cast<bf16>(1.0f / (1.0f + sycl::exp(-read_logit_a[s]))));
        fb[s] = static_cast<float>(static_cast<bf16>(1.0f / (1.0f + sycl::exp(-read_logit_b[s]))));
      }
      const bf16 *row_r = R + static_cast<size_t>(r) * streams * hidden;
      float ssq_a = 0.0f, ssq_b = 0.0f;
      for (int d = lid; d < hidden; d += kWg) {
        float ma = 0.0f, mb = 0.0f;
        for (int s = 0; s < streams; ++s) {
          const float rv = static_cast<float>(row_r[static_cast<size_t>(s) * hidden + d]);
          ma += fa[s] * rv;
          mb += fb[s] * rv;
        }
        const float xa = static_cast<float>(static_cast<bf16>(ma));
        const float xb = static_cast<float>(static_cast<bf16>(mb));
        xa_slm[d] = xa;
        xb_slm[d] = xb;
        ssq_a += xa * xa;
        ssq_b += xb * xb;
      }
      const float inv_a = sycl::rsqrt(sycl::reduce_over_group(g, ssq_a, sycl::plus<float>()) / static_cast<float>(hidden) + eps);
      const float inv_b = sycl::rsqrt(sycl::reduce_over_group(g, ssq_b, sycl::plus<float>()) / static_cast<float>(hidden) + eps);
      bf16 *da = out_a + static_cast<size_t>(r) * hidden;
      bf16 *db = out_b + static_cast<size_t>(r) * hidden;
      for (int d = lid; d < hidden; d += kWg) {
        da[d] = static_cast<bf16>(xa_slm[d] * inv_a * static_cast<float>(weight_a[d]));
        db[d] = static_cast<bf16>(xb_slm[d] * inv_b * static_cast<float>(weight_b[d]));
      }
    });
  });
}

sycl::event wide_write(sycl::queue &q, int rows, int hidden, int streams,
                       bf16 *R, const bf16 *update, const float *extra_f32,
                       const float *write_logit, const float *retention_logit, float max_forget) {
  const size_t total = static_cast<size_t>(rows) * hidden;
  return q.parallel_for(sycl::range<1>(total), [=](sycl::id<1> idx) {
    const size_t i = idx[0];
    const int r = static_cast<int>(i / static_cast<size_t>(hidden));
    const int d = static_cast<int>(i % static_cast<size_t>(hidden));
    float upd = static_cast<float>(update[i]);
    if (extra_f32) upd += static_cast<float>(static_cast<bf16>(extra_f32[i]));
    bf16 *row_r = R + static_cast<size_t>(r) * streams * hidden + d;
    for (int s = 0; s < streams; ++s) {
      const float w_s = 2.0f / (1.0f + sycl::exp(-write_logit[s]));
      const float ret_s = 1.0f - max_forget / (1.0f + sycl::exp(retention_logit[s]));
      const size_t off = static_cast<size_t>(s) * hidden;
      row_r[off] = static_cast<bf16>(static_cast<float>(row_r[off]) * ret_s + upd * w_s);
    }
  });
}

sycl::event clamped_relu2_f32_to_bf16(sycl::queue &q, size_t n, const float *in, bf16 *out, float clamp_scale) {
  return q.parallel_for(sycl::range<1>(n), [=](sycl::id<1> idx) {
    const size_t i = idx[0];
    out[i] = static_cast<bf16>(clamped_relu2_val(in[i], clamp_scale));
  });
}

sycl::event rmsnorm_bf16(sycl::queue &q, int rows, int dim, const bf16 *x, const bf16 *w, float eps, bf16 *out) {
  constexpr int kWg = 256;
  return q.submit([&](sycl::handler &h) {
    h.parallel_for(sycl::nd_range<1>(static_cast<size_t>(rows) * kWg, kWg), [=](sycl::nd_item<1> it) {
      const int r = static_cast<int>(it.get_group(0));
      const int lid = static_cast<int>(it.get_local_id(0));
      auto g = it.get_group();
      const bf16 *src = x + static_cast<size_t>(r) * dim;
      bf16 *dst = out + static_cast<size_t>(r) * dim;
      float sum_sq = 0.0f;
      for (int d = lid; d < dim; d += kWg) {
        const float v = static_cast<float>(src[d]);
        sum_sq += v * v;
      }
      sum_sq = sycl::reduce_over_group(g, sum_sq, sycl::plus<float>());
      const float inv = sycl::rsqrt(sum_sq / static_cast<float>(dim) + eps);
      for (int d = lid; d < dim; d += kWg) {
        dst[d] = static_cast<bf16>(static_cast<float>(src[d]) * inv * static_cast<float>(w[d]));
      }
    });
  });
}

sycl::event layernorm_bf16(sycl::queue &q, int rows, int dim, const bf16 *x, const bf16 *w, const bf16 *b, float eps, bf16 *out) {
  constexpr int kWg = 256;
  return q.submit([&](sycl::handler &h) {
    h.parallel_for(sycl::nd_range<1>(static_cast<size_t>(rows) * kWg, kWg), [=](sycl::nd_item<1> it) {
      const int r = static_cast<int>(it.get_group(0));
      const int lid = static_cast<int>(it.get_local_id(0));
      auto g = it.get_group();
      const bf16 *src = x + static_cast<size_t>(r) * dim;
      bf16 *dst = out + static_cast<size_t>(r) * dim;
      float sum = 0.0f;
      for (int d = lid; d < dim; d += kWg) sum += static_cast<float>(src[d]);
      const float mean = sycl::reduce_over_group(g, sum, sycl::plus<float>()) / static_cast<float>(dim);
      float var_sum = 0.0f;
      for (int d = lid; d < dim; d += kWg) {
        const float diff = static_cast<float>(src[d]) - mean;
        var_sum += diff * diff;
      }
      const float inv = sycl::rsqrt(sycl::reduce_over_group(g, var_sum, sycl::plus<float>()) / static_cast<float>(dim) + eps);
      for (int d = lid; d < dim; d += kWg) {
        const float norm = (static_cast<float>(src[d]) - mean) * inv;
        dst[d] = static_cast<bf16>(norm * static_cast<float>(w[d]) + static_cast<float>(b[d]));
      }
    });
  });
}

sycl::event layernorm_f32_to_bf16(sycl::queue &q, int rows, int dim, const float *x, int x_stride,
                                  const bf16 *w, const bf16 *b, float eps, bf16 *out) {
  constexpr int kWg = 128;
  return q.submit([&](sycl::handler &h) {
    h.parallel_for(sycl::nd_range<1>(static_cast<size_t>(rows) * kWg, kWg), [=](sycl::nd_item<1> it) {
      const int r = static_cast<int>(it.get_group(0));
      const int lid = static_cast<int>(it.get_local_id(0));
      auto g = it.get_group();
      const float *src = x + static_cast<size_t>(r) * x_stride;
      bf16 *dst = out + static_cast<size_t>(r) * dim;
      float sum = 0.0f;
      for (int d = lid; d < dim; d += kWg) sum += static_cast<float>(static_cast<bf16>(src[d]));
      const float mean = sycl::reduce_over_group(g, sum, sycl::plus<float>()) / static_cast<float>(dim);
      float var_sum = 0.0f;
      for (int d = lid; d < dim; d += kWg) {
        const float diff = static_cast<float>(static_cast<bf16>(src[d])) - mean;
        var_sum += diff * diff;
      }
      const float inv = sycl::rsqrt(sycl::reduce_over_group(g, var_sum, sycl::plus<float>()) / static_cast<float>(dim) + eps);
      for (int d = lid; d < dim; d += kWg) {
        const float norm = (static_cast<float>(static_cast<bf16>(src[d])) - mean) * inv;
        dst[d] = static_cast<bf16>(norm * static_cast<float>(w[d]) + static_cast<float>(b[d]));
      }
    });
  });
}

sycl::event wide_read_raw(sycl::queue &q, int rows, int hidden, int streams,
                          const bf16 *R, const float *read_logit, bf16 *out) {
  const size_t total = static_cast<size_t>(rows) * hidden;
  return q.parallel_for(sycl::range<1>(total), [=](sycl::id<1> idx) {
    const size_t i = idx[0];
    const int r = static_cast<int>(i / static_cast<size_t>(hidden));
    const int d = static_cast<int>(i % static_cast<size_t>(hidden));
    const bf16 *row_r = R + static_cast<size_t>(r) * streams * hidden + d;
    float mix = 0.0f;
    for (int s = 0; s < streams; ++s) {
      const float f = static_cast<float>(static_cast<bf16>(1.0f / (1.0f + sycl::exp(-read_logit[s]))));
      mix += f * static_cast<float>(row_r[static_cast<size_t>(s) * hidden]);
    }
    out[i] = static_cast<bf16>(mix);
  });
}

sycl::event residual_add_bf16(sycl::queue &q, size_t n, const bf16 *x, const bf16 *a, const float *extra_f32, bf16 *out) {
  return q.parallel_for(sycl::range<1>(n), [=](sycl::id<1> idx) {
    const size_t i = idx[0];
    float v = static_cast<float>(x[i]) + static_cast<float>(a[i]);
    if (extra_f32) v += static_cast<float>(static_cast<bf16>(extra_f32[i]));
    out[i] = static_cast<bf16>(v);
  });
}

sycl::event gather_rows_bf16(sycl::queue &q, int n_rows, int dim, const bf16 *src, const int32_t *src_rows, bf16 *dst) {
  return q.parallel_for(sycl::range<2>(static_cast<size_t>(n_rows), static_cast<size_t>(dim)), [=](sycl::id<2> idx) {
    const int r = static_cast<int>(idx[0]);
    const int d = static_cast<int>(idx[1]);
    const int sr = src_rows[r];
    dst[static_cast<size_t>(r) * dim + d] = src[static_cast<size_t>(sr) * dim + d];
  });
}

sycl::event f32_to_bf16(sycl::queue &q, size_t n, const float *in, bf16 *out) {
  return q.parallel_for(sycl::range<1>(n), [=](sycl::id<1> idx) {
    out[idx[0]] = static_cast<bf16>(in[idx[0]]);
  });
}

// ---- GDP Conv1D + SiLU -----------------------------------------------------------------------------

sycl::event gdp_conv1d_silu_prefill(sycl::queue &q, int rows, int total_ch, int in_stride,
                                    const float *qkv_in, const bf16 *conv_w,
                                    bf16 *conv_state_slot, bf16 *qkv_out) {
  if (rows >= 4) {
    // 2D parallel across (row, channel) for coalesced DRAM access, then update 3-tap tail state.
    const auto main = q.parallel_for(sycl::range<2>(static_cast<size_t>(rows), static_cast<size_t>(total_ch)), [=](sycl::id<2> idx) {
      const int t = static_cast<int>(idx[0]);
      const int ch = static_cast<int>(idx[1]);
      const bf16 *wt = conv_w + static_cast<size_t>(ch) * 4;
      auto tap = [&](int ti) -> float {
        if (ti < 0) return static_cast<float>(conv_state_slot[static_cast<size_t>(3 + ti) * total_ch + ch]);
        return static_cast<float>(static_cast<bf16>(qkv_in[static_cast<size_t>(ti) * in_stride + ch]));
      };
      const float acc = static_cast<float>(wt[0]) * tap(t - 3) + static_cast<float>(wt[1]) * tap(t - 2) +
                        static_cast<float>(wt[2]) * tap(t - 1) + static_cast<float>(wt[3]) * tap(t);
      qkv_out[static_cast<size_t>(t) * total_ch + ch] = static_cast<bf16>(silu_f32(acc));
    });
    note(q, Stage::conv, main);
    return q.parallel_for(sycl::range<1>(static_cast<size_t>(total_ch)), [=](sycl::id<1> idx) {
      const int ch = static_cast<int>(idx[0]);
      conv_state_slot[ch] = static_cast<bf16>(qkv_in[static_cast<size_t>(rows - 3) * in_stride + ch]);
      conv_state_slot[static_cast<size_t>(total_ch) + ch] =
          static_cast<bf16>(qkv_in[static_cast<size_t>(rows - 2) * in_stride + ch]);
      conv_state_slot[static_cast<size_t>(2) * total_ch + ch] =
          static_cast<bf16>(qkv_in[static_cast<size_t>(rows - 1) * in_stride + ch]);
    });
  }
  return q.parallel_for(sycl::range<1>(static_cast<size_t>(total_ch)), [=](sycl::id<1> idx) {
    const int ch = static_cast<int>(idx[0]);
    const bf16 *wt = conv_w + static_cast<size_t>(ch) * 4;
    const float w0 = static_cast<float>(wt[0]);
    const float w1 = static_cast<float>(wt[1]);
    const float w2 = static_cast<float>(wt[2]);
    const float w3 = static_cast<float>(wt[3]);
    float s0 = static_cast<float>(conv_state_slot[ch]);
    float s1 = static_cast<float>(conv_state_slot[static_cast<size_t>(total_ch) + ch]);
    float s2 = static_cast<float>(conv_state_slot[static_cast<size_t>(2) * total_ch + ch]);
    for (int t = 0; t < rows; ++t) {
      const float xt = static_cast<float>(static_cast<bf16>(qkv_in[static_cast<size_t>(t) * in_stride + ch]));
      const float acc = w0 * s0 + w1 * s1 + w2 * s2 + w3 * xt;
      qkv_out[static_cast<size_t>(t) * total_ch + ch] = static_cast<bf16>(silu_f32(acc));
      s0 = s1;
      s1 = s2;
      s2 = xt;
    }
    conv_state_slot[ch] = static_cast<bf16>(s0);
    conv_state_slot[static_cast<size_t>(total_ch) + ch] = static_cast<bf16>(s1);
    conv_state_slot[static_cast<size_t>(2) * total_ch + ch] = static_cast<bf16>(s2);
  });
}

sycl::event gdp_conv1d_silu_decode(sycl::queue &q, int batch, int total_ch, int in_stride, const int32_t *slot_ids,
                                   const float *qkv_in, const bf16 *conv_w,
                                   bf16 *conv_state_all, bf16 *qkv_out) {
  return q.parallel_for(sycl::range<2>(static_cast<size_t>(batch), static_cast<size_t>(total_ch)), [=](sycl::id<2> idx) {
    const int b = static_cast<int>(idx[0]);
    const int ch = static_cast<int>(idx[1]);
    const int slot = slot_ids[b];
    bf16 *st = conv_state_all + static_cast<size_t>(slot) * 3 * total_ch;
    const bf16 *wt = conv_w + static_cast<size_t>(ch) * 4;
    const float s0 = static_cast<float>(st[ch]);
    const float s1 = static_cast<float>(st[static_cast<size_t>(total_ch) + ch]);
    const float s2 = static_cast<float>(st[static_cast<size_t>(2) * total_ch + ch]);
    const float xt = static_cast<float>(static_cast<bf16>(qkv_in[static_cast<size_t>(b) * in_stride + ch]));
    const float acc = static_cast<float>(wt[0]) * s0 + static_cast<float>(wt[1]) * s1 +
                      static_cast<float>(wt[2]) * s2 + static_cast<float>(wt[3]) * xt;
    qkv_out[static_cast<size_t>(b) * total_ch + ch] = static_cast<bf16>(silu_f32(acc));
    st[ch] = static_cast<bf16>(s1);
    st[static_cast<size_t>(total_ch) + ch] = static_cast<bf16>(s2);
    st[static_cast<size_t>(2) * total_ch + ch] = static_cast<bf16>(xt);
  });
}

sycl::event gdp_conv1d_silu_verify(sycl::queue &q, int n_segs, int seg_rows, int total_ch, int in_stride,
                                   const int32_t *seg_slots, const float *qkv_in, const bf16 *conv_w,
                                   const bf16 *conv_state_all, bf16 *conv_snap_all, bf16 *qkv_out) {
  return q.parallel_for(sycl::range<2>(static_cast<size_t>(n_segs), static_cast<size_t>(total_ch)), [=](sycl::id<2> idx) {
    const int seg = static_cast<int>(idx[0]);
    const int ch = static_cast<int>(idx[1]);
    const int slot = seg_slots[seg];
    const bf16 *st = conv_state_all + static_cast<size_t>(slot) * 3 * total_ch;
    const bf16 *wt = conv_w + static_cast<size_t>(ch) * 4;
    const float w0 = static_cast<float>(wt[0]);
    const float w1 = static_cast<float>(wt[1]);
    const float w2 = static_cast<float>(wt[2]);
    const float w3 = static_cast<float>(wt[3]);
    float s0 = static_cast<float>(st[ch]);
    float s1 = static_cast<float>(st[static_cast<size_t>(total_ch) + ch]);
    float s2 = static_cast<float>(st[static_cast<size_t>(2) * total_ch + ch]);
    const int base_row = seg * seg_rows;
    for (int j = 0; j < seg_rows; ++j) {
      const int row = base_row + j;
      const float xt = static_cast<float>(static_cast<bf16>(qkv_in[static_cast<size_t>(row) * in_stride + ch]));
      const float acc = w0 * s0 + w1 * s1 + w2 * s2 + w3 * xt;
      qkv_out[static_cast<size_t>(row) * total_ch + ch] = static_cast<bf16>(silu_f32(acc));
      s0 = s1;
      s1 = s2;
      s2 = xt;
      bf16 *snap = conv_snap_all + static_cast<size_t>(row) * 3 * total_ch;
      snap[ch] = static_cast<bf16>(s0);
      snap[static_cast<size_t>(total_ch) + ch] = static_cast<bf16>(s1);
      snap[static_cast<size_t>(2) * total_ch + ch] = static_cast<bf16>(s2);
    }
  });
}

// ---- GDP Householder-3 Recurrence ------------------------------------------------------------------

sycl::event gdp_recurrence_prefill(sycl::queue &q, int rows, int local_heads, int k_dim, int v_dim, int n_hh,
                                   const bf16 *qkv_silu, const float *decay_beta,
                                   const float *a_log, const float *dt_bias,
                                   float *ssm_state_slot, bf16 *out) {
  const int q_ch = local_heads * k_dim;
  const int k_ch = local_heads * n_hh * k_dim;
  const int v_ch = local_heads * n_hh * v_dim;
  const int total_ch = q_ch + k_ch + v_ch;
  const int db_stride = local_heads * (1 + n_hh);
  const float q_scale = 1.0f / std::sqrt(static_cast<float>(k_dim));

  // Register-resident fast path (k_dim == 128, v_dim % 8 == 0):
  // 8 sub-groups of 16 lanes per work-group -> 8 v-rows per WG -> 12 * 8 = 96 WGs across 32 Xe-cores.
  // Each lane holds 8 floats of S[vi, lane*8 .. lane*8+7] purely in registers (zero SLM, zero WG barriers!).
  if (k_dim == 128 && (v_dim % 8) == 0) {
    constexpr int kSg = 16;
    constexpr int kVBlock = 8;
    constexpr int kWg = kSg * kVBlock;  // 128
    const int v_blocks = v_dim / kVBlock;
    const size_t n_wgs = static_cast<size_t>(local_heads) * v_blocks;
    return q.submit([&](sycl::handler &h) {
      h.parallel_for(sycl::nd_range<1>(n_wgs * kWg, kWg),
                     [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(kSg)]] {
                       const int wg = static_cast<int>(it.get_group(0));
                       const int hd = wg / v_blocks;
                       const int vb = wg % v_blocks;
                       auto sg = it.get_sub_group();
                       const int sg_id = static_cast<int>(sg.get_group_linear_id());
                       const int lane = static_cast<int>(sg.get_local_linear_id());
                       const int vi = vb * kVBlock + sg_id;
                       const int k_off = lane * 8;

                       float *s_ptr = ssm_state_slot + (static_cast<size_t>(hd) * v_dim + vi) * 128 + k_off;
                       const auto *s_v4 = reinterpret_cast<const sycl::float4 *>(s_ptr);
                       sycl::float4 s0 = s_v4[0];
                       sycl::float4 s1 = s_v4[1];

                       const float neg_exp_a = -sycl::exp(a_log[hd]);
                       const float dtb = dt_bias[hd];

                       for (int t = 0; t < rows; ++t) {
                         const bf16 *tok = qkv_silu + static_cast<size_t>(t) * total_ch;
                         const float *db = decay_beta + static_cast<size_t>(t) * db_stride;
                         const float dec_in = static_cast<float>(static_cast<bf16>(db[hd]));
                         const float decay = sycl::exp(neg_exp_a * softplus_f32(dec_in + dtb));
                         s0 *= decay;
                         s1 *= decay;

                         for (int p = 0; p < n_hh; ++p) {
                           const bf16 *kp = tok + q_ch + (static_cast<size_t>(hd) * n_hh + p) * 128 + k_off;
                           sycl::float4 k0(static_cast<float>(kp[0]), static_cast<float>(kp[1]),
                                           static_cast<float>(kp[2]), static_cast<float>(kp[3]));
                           sycl::float4 k1(static_cast<float>(kp[4]), static_cast<float>(kp[5]),
                                           static_cast<float>(kp[6]), static_cast<float>(kp[7]));
                           const float k2_loc = sycl::dot(k0, k0) + sycl::dot(k1, k1);
                           const float k2 = sycl::reduce_over_group(sg, k2_loc, sycl::plus<float>());
                           const float inv_k = sycl::rsqrt(k2 + 1e-6f);
                           k0 *= inv_k;
                           k1 *= inv_k;

                           const float vp_loc = sycl::dot(s0, k0) + sycl::dot(s1, k1);
                           const float v_pred = sycl::reduce_over_group(sg, vp_loc, sycl::plus<float>());
                           const bf16 *vp = tok + q_ch + k_ch + (static_cast<size_t>(hd) * n_hh + p) * v_dim;
                           const float beta_logit = static_cast<float>(static_cast<bf16>(db[local_heads + hd * n_hh + p]));
                           const float beta = 1.0f / (1.0f + sycl::exp(-beta_logit));
                           const float delta = beta * (static_cast<float>(vp[vi]) - v_pred);
                           s0 += delta * k0;
                           s1 += delta * k1;
                         }

                         const bf16 *qp = tok + static_cast<size_t>(hd) * 128 + k_off;
                         sycl::float4 q0(static_cast<float>(qp[0]), static_cast<float>(qp[1]),
                                         static_cast<float>(qp[2]), static_cast<float>(qp[3]));
                         sycl::float4 q1(static_cast<float>(qp[4]), static_cast<float>(qp[5]),
                                         static_cast<float>(qp[6]), static_cast<float>(qp[7]));
                         const float q2_loc = sycl::dot(q0, q0) + sycl::dot(q1, q1);
                         const float q2 = sycl::reduce_over_group(sg, q2_loc, sycl::plus<float>());
                         const float inv_q = sycl::rsqrt(q2 + 1e-6f) * q_scale;
                         const float o_loc = (sycl::dot(s0, q0) + sycl::dot(s1, q1)) * inv_q;
                         const float o_val = sycl::reduce_over_group(sg, o_loc, sycl::plus<float>());
                         if (lane == 0) {
                           out[(static_cast<size_t>(t) * local_heads + hd) * v_dim + vi] = static_cast<bf16>(o_val);
                         }
                       }

                       auto *s_out = reinterpret_cast<sycl::float4 *>(s_ptr);
                       s_out[0] = s0;
                       s_out[1] = s1;
                     });
    });
  }

  // Generic fallback for non-128 k_dim.
  return q.submit([&](sycl::handler &h) {
    sycl::local_accessor<float, 1> s_slm(static_cast<size_t>(v_dim) * k_dim, h);
    sycl::local_accessor<float, 1> kq_slm(static_cast<size_t>(k_dim), h);
    h.parallel_for(sycl::nd_range<1>(static_cast<size_t>(local_heads) * v_dim, static_cast<size_t>(v_dim)),
                   [=](sycl::nd_item<1> it) {
                     const int hd = static_cast<int>(it.get_group(0));
                     const int vi = static_cast<int>(it.get_local_id(0));
                     auto g = it.get_group();
                     float *s_glob = ssm_state_slot + static_cast<size_t>(hd) * v_dim * k_dim;
                     float *s_row = &s_slm[static_cast<size_t>(vi) * k_dim];
                     for (int ki = 0; ki < k_dim; ++ki) s_row[ki] = s_glob[static_cast<size_t>(vi) * k_dim + ki];
                     sycl::group_barrier(g);

                     const float neg_exp_a = -sycl::exp(a_log[hd]);
                     const float dtb = dt_bias[hd];

                     for (int t = 0; t < rows; ++t) {
                       const bf16 *tok = qkv_silu + static_cast<size_t>(t) * total_ch;
                       const float *db = decay_beta + static_cast<size_t>(t) * db_stride;
                       const float dec_in = static_cast<float>(static_cast<bf16>(db[hd]));
                       const float log_dec = neg_exp_a * softplus_f32(dec_in + dtb);
                       const float decay = sycl::exp(log_dec);
                       for (int ki = 0; ki < k_dim; ++ki) s_row[ki] *= decay;

                       for (int p = 0; p < n_hh; ++p) {
                         const bf16 *kp = tok + q_ch + (static_cast<size_t>(hd) * n_hh + p) * k_dim;
                         float k2 = 0.0f;
                         for (int ki = vi; ki < k_dim; ki += v_dim) {
                           const float kv = static_cast<float>(kp[ki]);
                           kq_slm[ki] = kv;
                           k2 += kv * kv;
                         }
                         k2 = sycl::reduce_over_group(g, k2, sycl::plus<float>());
                         const float inv_k = sycl::rsqrt(k2 + 1e-6f);
                         for (int ki = vi; ki < k_dim; ki += v_dim) kq_slm[ki] *= inv_k;
                         sycl::group_barrier(g);

                         float v_pred = 0.0f;
                         for (int ki = 0; ki < k_dim; ++ki) v_pred += s_row[ki] * kq_slm[ki];
                         const bf16 *vp = tok + q_ch + k_ch + (static_cast<size_t>(hd) * n_hh + p) * v_dim;
                         const float beta_logit = static_cast<float>(static_cast<bf16>(db[local_heads + hd * n_hh + p]));
                         const float beta = 1.0f / (1.0f + sycl::exp(-beta_logit));
                         const float delta = beta * (static_cast<float>(vp[vi]) - v_pred);
                         for (int ki = 0; ki < k_dim; ++ki) s_row[ki] += delta * kq_slm[ki];
                         sycl::group_barrier(g);
                       }

                       const bf16 *qp = tok + static_cast<size_t>(hd) * k_dim;
                       float q2 = 0.0f;
                       for (int ki = vi; ki < k_dim; ki += v_dim) {
                         const float qv = static_cast<float>(qp[ki]);
                         kq_slm[ki] = qv;
                         q2 += qv * qv;
                       }
                       q2 = sycl::reduce_over_group(g, q2, sycl::plus<float>());
                       const float inv_q = sycl::rsqrt(q2 + 1e-6f) * q_scale;
                       for (int ki = vi; ki < k_dim; ki += v_dim) kq_slm[ki] *= inv_q;
                       sycl::group_barrier(g);

                       float o_val = 0.0f;
                       for (int ki = 0; ki < k_dim; ++ki) o_val += s_row[ki] * kq_slm[ki];
                       out[(static_cast<size_t>(t) * local_heads + hd) * v_dim + vi] = static_cast<bf16>(o_val);
                       sycl::group_barrier(g);
                     }

                     for (int ki = 0; ki < k_dim; ++ki) s_glob[static_cast<size_t>(vi) * k_dim + ki] = s_row[ki];
                   });
  });
}

sycl::event gdp_recurrence_decode(sycl::queue &q, int batch, int local_heads, int k_dim, int v_dim, int n_hh,
                                  const int32_t *slot_ids, const bf16 *qkv_silu, const float *decay_beta,
                                  const float *a_log, const float *dt_bias,
                                  float *ssm_state_all, bf16 *out) {
  const int q_ch = local_heads * k_dim;
  const int k_ch = local_heads * n_hh * k_dim;
  const int v_ch = local_heads * n_hh * v_dim;
  const int total_ch = q_ch + k_ch + v_ch;
  const int db_stride = local_heads * (1 + n_hh);
  const float q_scale = 1.0f / std::sqrt(static_cast<float>(k_dim));
  const size_t slot_state_elems = static_cast<size_t>(local_heads) * v_dim * k_dim;

  // Register-resident fast path (k_dim == 128, v_dim % 8 == 0):
  // 96 work-groups (batch=1) or 384 (batch=4), zero SLM, zero WG barriers, coalesced float4 R/W.
  if (k_dim == 128 && (v_dim % 8) == 0) {
    constexpr int kSg = 16;
    constexpr int kVBlock = 8;
    constexpr int kWg = kSg * kVBlock;  // 128
    const int v_blocks = v_dim / kVBlock;
    const size_t n_wgs = static_cast<size_t>(batch) * local_heads * v_blocks;
    return q.submit([&](sycl::handler &h) {
      h.parallel_for(sycl::nd_range<1>(n_wgs * kWg, kWg),
                     [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(kSg)]] {
                       const int wg = static_cast<int>(it.get_group(0));
                       const int vb = wg % v_blocks;
                       const int bhd = wg / v_blocks;
                       const int b = bhd / local_heads;
                       const int hd = bhd % local_heads;
                       auto sg = it.get_sub_group();
                       const int sg_id = static_cast<int>(sg.get_group_linear_id());
                       const int lane = static_cast<int>(sg.get_local_linear_id());
                       const int vi = vb * kVBlock + sg_id;
                       const int k_off = lane * 8;

                       const int slot = slot_ids[b];
                       float *s_ptr = ssm_state_all + static_cast<size_t>(slot) * slot_state_elems +
                                      (static_cast<size_t>(hd) * v_dim + vi) * 128 + k_off;
                       const auto *s_v4 = reinterpret_cast<const sycl::float4 *>(s_ptr);
                       sycl::float4 s0 = s_v4[0];
                       sycl::float4 s1 = s_v4[1];

                       const bf16 *tok = qkv_silu + static_cast<size_t>(b) * total_ch;
                       const float *db = decay_beta + static_cast<size_t>(b) * db_stride;
                       const float dec_in = static_cast<float>(static_cast<bf16>(db[hd]));
                       const float decay = sycl::exp(-sycl::exp(a_log[hd]) * softplus_f32(dec_in + dt_bias[hd]));
                       s0 *= decay;
                       s1 *= decay;

                       for (int p = 0; p < n_hh; ++p) {
                         const bf16 *kp = tok + q_ch + (static_cast<size_t>(hd) * n_hh + p) * 128 + k_off;
                         sycl::float4 k0(static_cast<float>(kp[0]), static_cast<float>(kp[1]),
                                         static_cast<float>(kp[2]), static_cast<float>(kp[3]));
                         sycl::float4 k1(static_cast<float>(kp[4]), static_cast<float>(kp[5]),
                                         static_cast<float>(kp[6]), static_cast<float>(kp[7]));
                         const float k2_loc = sycl::dot(k0, k0) + sycl::dot(k1, k1);
                         const float k2 = sycl::reduce_over_group(sg, k2_loc, sycl::plus<float>());
                         const float inv_k = sycl::rsqrt(k2 + 1e-6f);
                         k0 *= inv_k;
                         k1 *= inv_k;

                         const float vp_loc = sycl::dot(s0, k0) + sycl::dot(s1, k1);
                         const float v_pred = sycl::reduce_over_group(sg, vp_loc, sycl::plus<float>());
                         const bf16 *vp = tok + q_ch + k_ch + (static_cast<size_t>(hd) * n_hh + p) * v_dim;
                         const float beta_logit = static_cast<float>(static_cast<bf16>(db[local_heads + hd * n_hh + p]));
                         const float beta = 1.0f / (1.0f + sycl::exp(-beta_logit));
                         const float delta = beta * (static_cast<float>(vp[vi]) - v_pred);
                         s0 += delta * k0;
                         s1 += delta * k1;
                       }

                       const bf16 *qp = tok + static_cast<size_t>(hd) * 128 + k_off;
                       sycl::float4 q0(static_cast<float>(qp[0]), static_cast<float>(qp[1]),
                                       static_cast<float>(qp[2]), static_cast<float>(qp[3]));
                       sycl::float4 q1(static_cast<float>(qp[4]), static_cast<float>(qp[5]),
                                       static_cast<float>(qp[6]), static_cast<float>(qp[7]));
                       const float q2_loc = sycl::dot(q0, q0) + sycl::dot(q1, q1);
                       const float q2 = sycl::reduce_over_group(sg, q2_loc, sycl::plus<float>());
                       const float inv_q = sycl::rsqrt(q2 + 1e-6f) * q_scale;
                       const float o_loc = (sycl::dot(s0, q0) + sycl::dot(s1, q1)) * inv_q;
                       const float o_val = sycl::reduce_over_group(sg, o_loc, sycl::plus<float>());
                       if (lane == 0) {
                         out[(static_cast<size_t>(b) * local_heads + hd) * v_dim + vi] = static_cast<bf16>(o_val);
                       }

                       auto *s_out = reinterpret_cast<sycl::float4 *>(s_ptr);
                       s_out[0] = s0;
                       s_out[1] = s1;
                     });
    });
  }

  return q.submit([&](sycl::handler &h) {
    sycl::local_accessor<float, 1> s_slm(static_cast<size_t>(v_dim) * k_dim, h);
    sycl::local_accessor<float, 1> kq_slm(static_cast<size_t>(k_dim), h);
    h.parallel_for(sycl::nd_range<1>(static_cast<size_t>(batch) * local_heads * v_dim, static_cast<size_t>(v_dim)),
                   [=](sycl::nd_item<1> it) {
                     const int wg = static_cast<int>(it.get_group(0));
                     const int b = wg / local_heads;
                     const int hd = wg % local_heads;
                     const int vi = static_cast<int>(it.get_local_id(0));
                     auto g = it.get_group();
                     const int slot = slot_ids[b];
                     float *s_glob = ssm_state_all + static_cast<size_t>(slot) * slot_state_elems +
                                     static_cast<size_t>(hd) * v_dim * k_dim;
                     float *s_row = &s_slm[static_cast<size_t>(vi) * k_dim];
                     for (int ki = 0; ki < k_dim; ++ki) s_row[ki] = s_glob[static_cast<size_t>(vi) * k_dim + ki];
                     sycl::group_barrier(g);

                     const bf16 *tok = qkv_silu + static_cast<size_t>(b) * total_ch;
                     const float *db = decay_beta + static_cast<size_t>(b) * db_stride;
                     const float dec_in = static_cast<float>(static_cast<bf16>(db[hd]));
                     const float decay = sycl::exp(-sycl::exp(a_log[hd]) * softplus_f32(dec_in + dt_bias[hd]));
                     for (int ki = 0; ki < k_dim; ++ki) s_row[ki] *= decay;

                     for (int p = 0; p < n_hh; ++p) {
                       const bf16 *kp = tok + q_ch + (static_cast<size_t>(hd) * n_hh + p) * k_dim;
                       float k2 = 0.0f;
                       for (int ki = vi; ki < k_dim; ki += v_dim) {
                         const float kv = static_cast<float>(kp[ki]);
                         kq_slm[ki] = kv;
                         k2 += kv * kv;
                       }
                       k2 = sycl::reduce_over_group(g, k2, sycl::plus<float>());
                       const float inv_k = sycl::rsqrt(k2 + 1e-6f);
                       for (int ki = vi; ki < k_dim; ki += v_dim) kq_slm[ki] *= inv_k;
                       sycl::group_barrier(g);

                       float v_pred = 0.0f;
                       for (int ki = 0; ki < k_dim; ++ki) v_pred += s_row[ki] * kq_slm[ki];
                       const bf16 *vp = tok + q_ch + k_ch + (static_cast<size_t>(hd) * n_hh + p) * v_dim;
                       const float beta_logit = static_cast<float>(static_cast<bf16>(db[local_heads + hd * n_hh + p]));
                       const float beta = 1.0f / (1.0f + sycl::exp(-beta_logit));
                       const float delta = beta * (static_cast<float>(vp[vi]) - v_pred);
                       for (int ki = 0; ki < k_dim; ++ki) s_row[ki] += delta * kq_slm[ki];
                       sycl::group_barrier(g);
                     }

                     const bf16 *qp = tok + static_cast<size_t>(hd) * k_dim;
                     float q2 = 0.0f;
                     for (int ki = vi; ki < k_dim; ki += v_dim) {
                       const float qv = static_cast<float>(qp[ki]);
                       kq_slm[ki] = qv;
                       q2 += qv * qv;
                     }
                     q2 = sycl::reduce_over_group(g, q2, sycl::plus<float>());
                     const float inv_q = sycl::rsqrt(q2 + 1e-6f) * q_scale;
                     for (int ki = vi; ki < k_dim; ki += v_dim) kq_slm[ki] *= inv_q;
                     sycl::group_barrier(g);

                     float o_val = 0.0f;
                     for (int ki = 0; ki < k_dim; ++ki) o_val += s_row[ki] * kq_slm[ki];
                     out[(static_cast<size_t>(b) * local_heads + hd) * v_dim + vi] = static_cast<bf16>(o_val);

                     for (int ki = 0; ki < k_dim; ++ki) s_glob[static_cast<size_t>(vi) * k_dim + ki] = s_row[ki];
                   });
  });
}

sycl::event gdp_recurrence_verify(sycl::queue &q, int n_segs, int seg_rows, int local_heads, int k_dim, int v_dim, int n_hh,
                                  const int32_t *seg_slots, const bf16 *qkv_silu, const float *decay_beta,
                                  const float *a_log, const float *dt_bias,
                                  const float *ssm_state_all, float *ssm_snap_all, bf16 *out) {
  const int q_ch = local_heads * k_dim;
  const int k_ch = local_heads * n_hh * k_dim;
  const int v_ch = local_heads * n_hh * v_dim;
  const int total_ch = q_ch + k_ch + v_ch;
  const int db_stride = local_heads * (1 + n_hh);
  const float q_scale = 1.0f / std::sqrt(static_cast<float>(k_dim));
  const size_t slot_state_elems = static_cast<size_t>(local_heads) * v_dim * k_dim;

  // Register-resident fast path (k_dim == 128, v_dim % 8 == 0): reads ssm_state read-only, writes per-row snapshots!
  if (k_dim == 128 && (v_dim % 8) == 0) {
    constexpr int kVPerWg = 8;
    constexpr int kSg = 16;
    constexpr int kWg = kVPerWg * kSg;  // 128
    const int v_blocks = v_dim / kVPerWg;
    const size_t n_wgs = static_cast<size_t>(n_segs) * local_heads * v_blocks;

    return q.submit([&](sycl::handler &h) {
      h.parallel_for(sycl::nd_range<1>(n_wgs * kWg, kWg),
                     [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(kSg)]] {
                       const int wg = static_cast<int>(it.get_group(0));
                       const int seg = wg / (local_heads * v_blocks);
                       const int rem = wg % (local_heads * v_blocks);
                       const int hd = rem / v_blocks;
                       const int vb = rem % v_blocks;
                       const int lid = static_cast<int>(it.get_local_id(0));
                       const int v_local = lid / kSg;
                       const int lane = lid % kSg;
                       const int vi = vb * kVPerWg + v_local;
                       const int k_off = lane * 8;
                       auto sg = it.get_sub_group();

                       const int slot = seg_slots[seg];
                       const size_t head_v_off = (static_cast<size_t>(hd) * v_dim + vi) * 128 + k_off;
                       const float *s_ptr = ssm_state_all + static_cast<size_t>(slot) * slot_state_elems + head_v_off;
                       const auto *s_in = reinterpret_cast<const sycl::float4 *>(s_ptr);
                       sycl::float4 s0 = s_in[0];
                       sycl::float4 s1 = s_in[1];

                       const float neg_exp_a = -sycl::exp(a_log[hd]);
                       const float dtb = dt_bias[hd];
                       const int base_row = seg * seg_rows;

                       for (int j = 0; j < seg_rows; ++j) {
                         const int row = base_row + j;
                         const bf16 *tok = qkv_silu + static_cast<size_t>(row) * total_ch;
                         const float *db = decay_beta + static_cast<size_t>(row) * db_stride;

                         const float dec_in = static_cast<float>(static_cast<bf16>(db[hd]));
                         const float decay = sycl::exp(neg_exp_a * softplus_f32(dec_in + dtb));
                         s0 *= decay;
                         s1 *= decay;

                         for (int p = 0; p < n_hh; ++p) {
                           const bf16 *kp = tok + q_ch + (static_cast<size_t>(hd) * n_hh + p) * 128 + k_off;
                           sycl::float4 k0(static_cast<float>(kp[0]), static_cast<float>(kp[1]),
                                           static_cast<float>(kp[2]), static_cast<float>(kp[3]));
                           sycl::float4 k1(static_cast<float>(kp[4]), static_cast<float>(kp[5]),
                                           static_cast<float>(kp[6]), static_cast<float>(kp[7]));
                           const float k2_loc = sycl::dot(k0, k0) + sycl::dot(k1, k1);
                           const float k2 = sycl::reduce_over_group(sg, k2_loc, sycl::plus<float>());
                           const float inv_k = sycl::rsqrt(k2 + 1e-6f);
                           k0 *= inv_k;
                           k1 *= inv_k;

                           const float vp_loc = sycl::dot(s0, k0) + sycl::dot(s1, k1);
                           const float v_pred = sycl::reduce_over_group(sg, vp_loc, sycl::plus<float>());
                           const bf16 *vp = tok + q_ch + k_ch + (static_cast<size_t>(hd) * n_hh + p) * v_dim;
                           const float beta_logit = static_cast<float>(static_cast<bf16>(db[local_heads + hd * n_hh + p]));
                           const float beta = 1.0f / (1.0f + sycl::exp(-beta_logit));
                           const float delta = beta * (static_cast<float>(vp[vi]) - v_pred);
                           s0 += delta * k0;
                           s1 += delta * k1;
                         }

                         const bf16 *qp = tok + static_cast<size_t>(hd) * 128 + k_off;
                         sycl::float4 q0(static_cast<float>(qp[0]), static_cast<float>(qp[1]),
                                         static_cast<float>(qp[2]), static_cast<float>(qp[3]));
                         sycl::float4 q1(static_cast<float>(qp[4]), static_cast<float>(qp[5]),
                                         static_cast<float>(qp[6]), static_cast<float>(qp[7]));
                         const float q2_loc = sycl::dot(q0, q0) + sycl::dot(q1, q1);
                         const float q2 = sycl::reduce_over_group(sg, q2_loc, sycl::plus<float>());
                         const float inv_q = sycl::rsqrt(q2 + 1e-6f) * q_scale;
                         const float o_loc = (sycl::dot(s0, q0) + sycl::dot(s1, q1)) * inv_q;
                         const float o_val = sycl::reduce_over_group(sg, o_loc, sycl::plus<float>());
                         if (lane == 0) {
                           out[(static_cast<size_t>(row) * local_heads + hd) * v_dim + vi] = static_cast<bf16>(o_val);
                         }

                         auto *snap_out = reinterpret_cast<sycl::float4 *>(
                             ssm_snap_all + static_cast<size_t>(row) * slot_state_elems + head_v_off);
                         snap_out[0] = s0;
                         snap_out[1] = s1;
                       }
                     });
    });
  }
  throw std::runtime_error("nemochonk: gdp_recurrence_verify requires k_dim==128 and v_dim%8==0");
}

sycl::event gdp_commit_all(sycl::queue &q, int n_linear, int n_segs, int seg_rows, int total_ch, size_t state_elems,
                           const int32_t *seg_slots, const int32_t *seg_keep,
                           const bf16 *const *conv_snap_ptrs, bf16 *const *conv_state_ptrs,
                           const float *const *ssm_snap_ptrs, float *const *ssm_state_ptrs) {
  // Launch 1: commit all n_linear conv_state buffers (3 * total_ch bf16 each).
  const size_t conv_elems = static_cast<size_t>(3) * total_ch;
  q.parallel_for(
      sycl::range<2>(static_cast<size_t>(n_linear) * static_cast<size_t>(n_segs), conv_elems),
      [=](sycl::id<2> idx) {
        const int ls = static_cast<int>(idx[0]);
        const int layer = ls / n_segs;
        const int seg = ls % n_segs;
        const size_t elem = idx[1];
        const int slot = seg_slots[seg];
        const int row = seg * seg_rows + seg_keep[seg] - 1;
        conv_state_ptrs[layer][static_cast<size_t>(slot) * conv_elems + elem] =
            conv_snap_ptrs[layer][static_cast<size_t>(row) * conv_elems + elem];
      });

  // Launch 2: commit all n_linear ssm_state buffers via coalesced float4 copies!
  const size_t ssm_v4 = state_elems / 4;
  return q.parallel_for(
      sycl::range<2>(static_cast<size_t>(n_linear) * static_cast<size_t>(n_segs), ssm_v4),
      [=](sycl::id<2> idx) {
        const int ls = static_cast<int>(idx[0]);
        const int layer = ls / n_segs;
        const int seg = ls % n_segs;
        const size_t v = idx[1];
        const int slot = seg_slots[seg];
        const int row = seg * seg_rows + seg_keep[seg] - 1;
        const auto *src = reinterpret_cast<const sycl::float4 *>(
            ssm_snap_ptrs[layer] + static_cast<size_t>(row) * state_elems);
        auto *dst = reinterpret_cast<sycl::float4 *>(
            ssm_state_ptrs[layer] + static_cast<size_t>(slot) * state_elems);
        dst[v] = src[v];
      });
}

sycl::event gdp_rms_norm_gated(sycl::queue &q, int rows, int local_heads, int v_dim,
                               const bf16 *o, const float *gate_f32, int gate_stride,
                               const bf16 *weight, float eps, bf16 *out) {
  return q.submit([&](sycl::handler &h) {
    h.parallel_for(sycl::nd_range<1>(static_cast<size_t>(rows) * local_heads * v_dim, static_cast<size_t>(v_dim)),
                   [=](sycl::nd_item<1> it) {
                     const int wg = static_cast<int>(it.get_group(0));
                     const int r = wg / local_heads;
                     const int hd = wg % local_heads;
                     const int vi = static_cast<int>(it.get_local_id(0));
                     auto g = it.get_group();
                     const size_t idx = (static_cast<size_t>(r) * local_heads + hd) * v_dim + vi;
                     const size_t g_idx = static_cast<size_t>(r) * gate_stride + static_cast<size_t>(hd) * v_dim + vi;
                     const float gv = static_cast<float>(static_cast<bf16>(gate_f32[g_idx]));
                     const float z = static_cast<float>(o[idx]) * silu_f32(gv);
                     const float ss = sycl::reduce_over_group(g, z * z, sycl::plus<float>());
                     const float inv = sycl::rsqrt(ss / static_cast<float>(v_dim) + eps);
                     out[idx] = static_cast<bf16>(z * inv * static_cast<float>(weight[static_cast<size_t>(hd) * v_dim + vi]));
                   });
  });
}

// ---- DSA Sparse MQA Attention ----------------------------------------------------------------------

sycl::event dsa_kv_write_prefill(sycl::queue &q, int rows, int head_dim, int64_t pos0,
                                 const float *k_f32, const float *v_f32, int kv_stride,
                                 bf16 *k_cache_slot, bf16 *v_cache_slot) {
  return q.parallel_for(sycl::range<2>(static_cast<size_t>(rows), static_cast<size_t>(head_dim)), [=](sycl::id<2> idx) {
    const int r = static_cast<int>(idx[0]);
    const int d = static_cast<int>(idx[1]);
    const size_t src = static_cast<size_t>(r) * kv_stride + d;
    const size_t dst = static_cast<size_t>(pos0 + r) * head_dim + d;
    k_cache_slot[dst] = static_cast<bf16>(k_f32[src]);
    v_cache_slot[dst] = static_cast<bf16>(v_f32[src]);
  });
}

sycl::event dsa_kv_write_decode(sycl::queue &q, int batch, int head_dim, int64_t cap,
                                const int32_t *slot_ids, const int64_t *positions,
                                const float *k_f32, const float *v_f32, int kv_stride,
                                bf16 *k_cache_all, bf16 *v_cache_all) {
  return q.parallel_for(sycl::range<2>(static_cast<size_t>(batch), static_cast<size_t>(head_dim)), [=](sycl::id<2> idx) {
    const int b = static_cast<int>(idx[0]);
    const int d = static_cast<int>(idx[1]);
    const int slot = slot_ids[b];
    const int64_t pos = positions[b];
    const size_t src = static_cast<size_t>(b) * kv_stride + d;
    const size_t dst = (static_cast<size_t>(slot) * static_cast<size_t>(cap) + static_cast<size_t>(pos)) * head_dim + d;
    k_cache_all[dst] = static_cast<bf16>(k_f32[src]);
    v_cache_all[dst] = static_cast<bf16>(v_f32[src]);
  });
}

inline int8_t quant_sym_i8(float v, float inv) {
  const int q = static_cast<int>(sycl::rint(v * inv));
  return static_cast<int8_t>(q < -127 ? -127 : (q > 127 ? 127 : q));
}

sycl::event dsa_kv_write_i8_prefill(sycl::queue &q, int rows, int head_dim, int64_t pos0,
                                    const float *k_f32, const float *v_f32, int kv_stride,
                                    int8_t *k_cache_slot, float *k_scale_slot,
                                    int8_t *v_cache_slot, float *v_scale_slot) {
  constexpr int kSg = 16;
  return q.submit([&](sycl::handler &h) {
    h.parallel_for(sycl::nd_range<1>(static_cast<size_t>(rows) * kSg, kSg),
                   [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(kSg)]] {
                     const int r = static_cast<int>(it.get_group(0));
                     const int lane = static_cast<int>(it.get_local_id(0));
                     auto sg = it.get_sub_group();
                     const float *ks = k_f32 + static_cast<size_t>(r) * kv_stride;
                     const float *vs = v_f32 + static_cast<size_t>(r) * kv_stride;
                     float kv[16], vv[16];
                     float km = 0.0f, vm = 0.0f;
                     int m = 0;
                     for (int d = lane; d < head_dim; d += kSg, ++m) {
                       const float kf = static_cast<float>(static_cast<bf16>(ks[d]));
                       const float vf = static_cast<float>(static_cast<bf16>(vs[d]));
                       kv[m] = kf;
                       vv[m] = vf;
                       km = sycl::fmax(km, sycl::fabs(kf));
                       vm = sycl::fmax(vm, sycl::fabs(vf));
                     }
                     km = sycl::reduce_over_group(sg, km, sycl::maximum<float>());
                     vm = sycl::reduce_over_group(sg, vm, sycl::maximum<float>());
                     const float k_sc = km > 0.0f ? (km / 127.0f) : 1.0f;
                     const float v_sc = vm > 0.0f ? (vm / 127.0f) : 1.0f;
                     const float k_inv = km > 0.0f ? (127.0f / km) : 0.0f;
                     const float v_inv = vm > 0.0f ? (127.0f / vm) : 0.0f;
                     const size_t pos = static_cast<size_t>(pos0 + r);
                     if (lane == 0) {
                       k_scale_slot[pos] = k_sc;
                       v_scale_slot[pos] = v_sc;
                     }
                     int8_t *kd = k_cache_slot + pos * head_dim;
                     int8_t *vd = v_cache_slot + pos * head_dim;
                     m = 0;
                     for (int d = lane; d < head_dim; d += kSg, ++m) {
                       kd[d] = quant_sym_i8(kv[m], k_inv);
                       vd[d] = quant_sym_i8(vv[m], v_inv);
                     }
                   });
  });
}

sycl::event dsa_kv_write_i8_decode(sycl::queue &q, int batch, int head_dim, int64_t cap,
                                   const int32_t *slot_ids, const int64_t *positions,
                                   const float *k_f32, const float *v_f32, int kv_stride,
                                   int8_t *k_cache_all, float *k_scale_all,
                                   int8_t *v_cache_all, float *v_scale_all) {
  constexpr int kSg = 16;
  return q.submit([&](sycl::handler &h) {
    h.parallel_for(sycl::nd_range<1>(static_cast<size_t>(batch) * kSg, kSg),
                   [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(kSg)]] {
                     const int b = static_cast<int>(it.get_group(0));
                     const int lane = static_cast<int>(it.get_local_id(0));
                     auto sg = it.get_sub_group();
                     const int slot = slot_ids[b];
                     const size_t sp = static_cast<size_t>(slot) * static_cast<size_t>(cap) + static_cast<size_t>(positions[b]);
                     const float *ks = k_f32 + static_cast<size_t>(b) * kv_stride;
                     const float *vs = v_f32 + static_cast<size_t>(b) * kv_stride;
                     float kv[16], vv[16];
                     float km = 0.0f, vm = 0.0f;
                     int m = 0;
                     for (int d = lane; d < head_dim; d += kSg, ++m) {
                       const float kf = static_cast<float>(static_cast<bf16>(ks[d]));
                       const float vf = static_cast<float>(static_cast<bf16>(vs[d]));
                       kv[m] = kf;
                       vv[m] = vf;
                       km = sycl::fmax(km, sycl::fabs(kf));
                       vm = sycl::fmax(vm, sycl::fabs(vf));
                     }
                     km = sycl::reduce_over_group(sg, km, sycl::maximum<float>());
                     vm = sycl::reduce_over_group(sg, vm, sycl::maximum<float>());
                     const float k_sc = km > 0.0f ? (km / 127.0f) : 1.0f;
                     const float v_sc = vm > 0.0f ? (vm / 127.0f) : 1.0f;
                     const float k_inv = km > 0.0f ? (127.0f / km) : 0.0f;
                     const float v_inv = vm > 0.0f ? (127.0f / vm) : 0.0f;
                     if (lane == 0) {
                       k_scale_all[sp] = k_sc;
                       v_scale_all[sp] = v_sc;
                     }
                     int8_t *kd = k_cache_all + sp * head_dim;
                     int8_t *vd = v_cache_all + sp * head_dim;
                     m = 0;
                     for (int d = lane; d < head_dim; d += kSg, ++m) {
                       kd[d] = quant_sym_i8(kv[m], k_inv);
                       vd[d] = quant_sym_i8(vv[m], v_inv);
                     }
                   });
  });
}

sycl::event dsa_idx_k_write_prefill(sycl::queue &q, int rows, int idx_dim, int64_t pos0,
                                    const bf16 *k_idx, bf16 *idx_k_cache_slot) {
  return q.parallel_for(sycl::range<2>(static_cast<size_t>(rows), static_cast<size_t>(idx_dim)), [=](sycl::id<2> idx) {
    const int r = static_cast<int>(idx[0]);
    const int d = static_cast<int>(idx[1]);
    idx_k_cache_slot[static_cast<size_t>(pos0 + r) * idx_dim + d] = k_idx[static_cast<size_t>(r) * idx_dim + d];
  });
}

sycl::event dsa_idx_k_write_decode(sycl::queue &q, int batch, int idx_dim, int64_t cap,
                                   const int32_t *slot_ids, const int64_t *positions,
                                   const bf16 *k_idx, bf16 *idx_k_cache_all) {
  return q.parallel_for(sycl::range<2>(static_cast<size_t>(batch), static_cast<size_t>(idx_dim)), [=](sycl::id<2> idx) {
    const int b = static_cast<int>(idx[0]);
    const int d = static_cast<int>(idx[1]);
    const int slot = slot_ids[b];
    const int64_t pos = positions[b];
    const size_t dst = (static_cast<size_t>(slot) * static_cast<size_t>(cap) + static_cast<size_t>(pos)) * idx_dim + d;
    idx_k_cache_all[dst] = k_idx[static_cast<size_t>(b) * idx_dim + d];
  });
}

sycl::event dsa_idx_k_write_i8_prefill(sycl::queue &q, int rows, int idx_dim, int64_t pos0,
                                       const bf16 *k_idx, int8_t *idx_k_cache_slot, float *idx_k_scale_slot) {
  constexpr int kSg = 16;
  return q.submit([&](sycl::handler &h) {
    h.parallel_for(sycl::nd_range<1>(static_cast<size_t>(rows) * kSg, kSg),
                   [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(kSg)]] {
                     const int r = static_cast<int>(it.get_group(0));
                     const int lane = static_cast<int>(it.get_local_id(0));
                     auto sg = it.get_sub_group();
                     const bf16 *src = k_idx + static_cast<size_t>(r) * idx_dim;
                     float kv[8];
                     float km = 0.0f;
                     int m = 0;
                     for (int d = lane; d < idx_dim; d += kSg, ++m) {
                       const float kf = static_cast<float>(src[d]);
                       kv[m] = kf;
                       km = sycl::fmax(km, sycl::fabs(kf));
                     }
                     km = sycl::reduce_over_group(sg, km, sycl::maximum<float>());
                     const float sc = km > 0.0f ? (km / 127.0f) : 1.0f;
                     const float inv = km > 0.0f ? (127.0f / km) : 0.0f;
                     const size_t pos = static_cast<size_t>(pos0 + r);
                     if (lane == 0) idx_k_scale_slot[pos] = sc;
                     int8_t *dst = idx_k_cache_slot + pos * idx_dim;
                     m = 0;
                     for (int d = lane; d < idx_dim; d += kSg, ++m) dst[d] = quant_sym_i8(kv[m], inv);
                   });
  });
}

sycl::event dsa_idx_k_write_i8_decode(sycl::queue &q, int batch, int idx_dim, int64_t cap,
                                      const int32_t *slot_ids, const int64_t *positions,
                                      const bf16 *k_idx, int8_t *idx_k_cache_all, float *idx_k_scale_all) {
  constexpr int kSg = 16;
  return q.submit([&](sycl::handler &h) {
    h.parallel_for(sycl::nd_range<1>(static_cast<size_t>(batch) * kSg, kSg),
                   [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(kSg)]] {
                     const int b = static_cast<int>(it.get_group(0));
                     const int lane = static_cast<int>(it.get_local_id(0));
                     auto sg = it.get_sub_group();
                     const int slot = slot_ids[b];
                     const size_t sp = static_cast<size_t>(slot) * static_cast<size_t>(cap) + static_cast<size_t>(positions[b]);
                     const bf16 *src = k_idx + static_cast<size_t>(b) * idx_dim;
                     float kv[8];
                     float km = 0.0f;
                     int m = 0;
                     for (int d = lane; d < idx_dim; d += kSg, ++m) {
                       const float kf = static_cast<float>(src[d]);
                       kv[m] = kf;
                       km = sycl::fmax(km, sycl::fabs(kf));
                     }
                     km = sycl::reduce_over_group(sg, km, sycl::maximum<float>());
                     const float sc = km > 0.0f ? (km / 127.0f) : 1.0f;
                     const float inv = km > 0.0f ? (127.0f / km) : 0.0f;
                     if (lane == 0) idx_k_scale_all[sp] = sc;
                     int8_t *dst = idx_k_cache_all + sp * idx_dim;
                     m = 0;
                     for (int d = lane; d < idx_dim; d += kSg, ++m) dst[d] = quant_sym_i8(kv[m], inv);
                   });
  });
}

namespace {

template <int kWg2>
inline void emit_topk(sycl::group<1> g, int lid, const float *sc, int len, int topk,
                      float lo, float hi, int32_t *out, int first, int total_written, int ties_needed, bool pad) {
  int32_t ties_written = 0;
  // Count strict winners and ties in separate halves of one scan. Four
  // consecutive tokens per lane keep ascending order across the whole tile.
  constexpr int width = 4;
  static_assert(width * kWg2 < 65536);
  for (int base = first; base < len && total_written < topk; base += width * kWg2) {
    const int start = base + width * lid;
    uint32_t flags[width];
    uint32_t sum = 0;
#pragma unroll
    for (int k = 0; k < width; ++k) {
      const int j = start + k;
      const float v = j < len ? sc[j] : -1e30f;
      flags[k] = j >= len ? 0u : (v > hi ? 65536u : static_cast<uint32_t>(v <= hi && v >= lo));
      sum += flags[k];
    }
    uint32_t rank = sycl::exclusive_scan_over_group(g, sum, sycl::plus<uint32_t>());
    const uint32_t counts = sycl::group_broadcast(g, rank + sum, sycl::id<1>(kWg2 - 1));
    const int remaining = ties_needed - ties_written;
#pragma unroll
    for (int k = 0; k < width; ++k) {
      const int prior_ties = static_cast<int>(rank & 65535u);
      const int out_pos = total_written + static_cast<int>(rank >> 16) + sycl::min(prior_ties, remaining);
      if ((flags[k] == 65536u || (flags[k] == 1u && prior_ties < remaining)) && out_pos < topk)
        out[out_pos] = start + k;
      rank += flags[k];
    }
    const int taken_ties = sycl::min(static_cast<int>(counts & 65535u), remaining);
    total_written += static_cast<int>(counts >> 16) + taken_ties;
    ties_written += taken_ties;
  }
  if (pad && total_written < topk) {
    for (int i = total_written + lid; i < topk; i += kWg2) out[i] = -1;
  }
}

template <int kWg2>
inline void compact_topk(sycl::group<1> g, int lid, const float *sc, int len, int topk,
                         float lo, float hi, int32_t *out) {
  // Deterministic compaction in ascending token-index order (lowest index breaks ties in [lo, hi]).
  int32_t l_above_final = 0;
  for (int j = lid; j < len; j += kWg2) {
    if (sc[j] > hi) ++l_above_final;
  }
  const int32_t n_above = sycl::reduce_over_group(g, l_above_final, sycl::plus<int32_t>());
  const int32_t ties_needed = (n_above < topk) ? (topk - n_above) : 0;

  emit_topk<kWg2>(g, lid, sc, len, topk, lo, hi, out, 0, 0, ties_needed, true);
}

// Long rows use multiple workgroups. Keep the seven threshold refinements
// identical to the short path, then assign each tile its stable output range.
sycl::event select_long(sycl::queue &q, int rows, int stride, const int64_t *positions,
                        int64_t pos0, const float *scores, int k, int *ids, SelectionRow *work) {
  constexpr int wg = 256;
  // Round each tile to a multiple of 1024 positions, with at most 256
  // tiles so the whole row's prefix scan fits in one group.
  const int tile = ((stride + wg * 1024 - 1) / (wg * 1024)) * 1024;
  const int tiles = (stride + tile - 1) / tile;
  const sycl::nd_range<1> grid(static_cast<size_t>(rows) * tiles * wg, wg);
  const sycl::nd_range<1> per_row(static_cast<size_t>(rows) * wg, wg);
  auto ev = q.parallel_for(grid, [=](sycl::nd_item<1> it) {
    const int b = it.get_group(0) / tiles, t = it.get_group(0) % tiles;
    const int len = (positions ? positions[b] : pos0 + b) + 1;
    float lo = 1e30f, hi = -1e30f;
    const int end = len <= k ? 0 : sycl::min(len, (t + 1) * tile);
    for (int j = t * tile + it.get_local_id(0); j < end; j += wg) {
      const float v = scores[static_cast<size_t>(b) * stride + j];
      lo = sycl::fmin(lo, v);
      hi = sycl::fmax(hi, v);
    }
    lo = sycl::reduce_over_group(it.get_group(), lo, sycl::minimum<float>());
    hi = sycl::reduce_over_group(it.get_group(), hi, sycl::maximum<float>());
    if (it.get_local_id(0) == 0) {
      work[b].minv[t] = lo;
      work[b].maxv[t] = hi;
    }
  });
  note(q, Stage::select, ev);
  ev = q.parallel_for(per_row, [=](sycl::nd_item<1> it) {
    const int lid = it.get_local_id(0);
    auto &s = work[it.get_group(0)];
    const float lo = sycl::reduce_over_group(it.get_group(), lid < tiles ? s.minv[lid] : 1e30f, sycl::minimum<float>());
    const float hi = sycl::reduce_over_group(it.get_group(), lid < tiles ? s.maxv[lid] : -1e30f, sycl::maximum<float>());
    if (lid < 17) s.bins[lid] = 0;
    if (lid == 0) {
      s.lo = lo;
      s.hi = hi;
    }
  });
  note(q, Stage::select, ev);
  // In-order queues separate rounds. Shard each local bin by lane and
  // publish at most one integer addition per nonempty bin per tile.
  for (int pass = 0; pass < 7; ++pass) {
    ev = q.submit([&](sycl::handler &h) {
      sycl::local_accessor<int, 1> hist(256, h);
      h.parallel_for(grid, [=](sycl::nd_item<1> it) {
        const int b = it.get_group(0) / tiles, t = it.get_group(0) % tiles;
        const int len = (positions ? positions[b] : pos0 + b) + 1;
        const int lid = it.get_local_id(0);
        auto &s = work[b];
        const float lo = s.lo, hi = s.hi;
        if (t * tile >= len || hi <= lo || len <= k) return;
        const float inv = 16.0f / (hi - lo);
        hist[lid] = 0;
        sycl::group_barrier(it.get_group());
        using Local = sycl::atomic_ref<int, sycl::memory_order::relaxed, sycl::memory_scope::work_group,
                                      sycl::access::address_space::local_space>;
        using Global = sycl::atomic_ref<int, sycl::memory_order::relaxed, sycl::memory_scope::device,
                                       sycl::access::address_space::global_space>;
        int above = 0;
        const int end = sycl::min(len, (t + 1) * tile);
        for (int j = t * tile + lid; j < end; j += wg) {
          const float v = scores[static_cast<size_t>(b) * stride + j];
          if (v > hi) ++above;
          else if (v >= lo) {
            const int bin = sycl::clamp(static_cast<int>((v - lo) * inv), 0, 15);
            Local(hist[bin * 16 + (lid & 15)]).fetch_add(1);
          }
        }
        above = sycl::reduce_over_group(it.get_group(), above, sycl::plus<int>());
        sycl::group_barrier(it.get_group());
        if (lid < 16) {
          int count = 0;
          for (int i = 0; i < 16; ++i) count += hist[lid * 16 + i];
          if (count) Global(s.bins[lid]).fetch_add(count);
        }
        if (lid == 0 && above) Global(s.bins[16]).fetch_add(above);
      });
    });
    note(q, Stage::select, ev);
    ev = q.parallel_for(sycl::range<1>(rows), [=](sycl::id<1> row) {
      auto &s = work[row[0]];
      int cum = s.bins[16];
      const float lo = s.lo, hi = s.hi, step = (hi - lo) * 0.0625f;
      for (int i = 15; i >= 0; --i) {
        cum += s.bins[i];
        if (cum >= k) {
          s.lo = lo + static_cast<float>(i) * step;
          s.hi = i == 15 ? hi : lo + static_cast<float>(i + 1) * step;
          break;
        }
      }
      for (int i = 0; i < 17; ++i) s.bins[i] = 0;
    });
    note(q, Stage::select, ev);
  }
  ev = q.parallel_for(grid, [=](sycl::nd_item<1> it) {
    const int b = it.get_group(0) / tiles, t = it.get_group(0) % tiles;
    const int len = (positions ? positions[b] : pos0 + b) + 1;
    auto &s = work[b];
    int above = 0, ties = 0;
    const int end = len <= k ? 0 : sycl::min(len, (t + 1) * tile);
    for (int j = t * tile + it.get_local_id(0); j < end; j += wg) {
      const float v = scores[static_cast<size_t>(b) * stride + j];
      above += v > s.hi;
      ties += v <= s.hi && v >= s.lo;
    }
    above = sycl::reduce_over_group(it.get_group(), above, sycl::plus<int>());
    ties = sycl::reduce_over_group(it.get_group(), ties, sycl::plus<int>());
    if (it.get_local_id(0) == 0) {
      s.above[t] = above;
      s.ties[t] = ties;
    }
  });
  note(q, Stage::select, ev);
  ev = q.parallel_for(per_row, [=](sycl::nd_item<1> it) {
    auto &s = work[it.get_group(0)];
    const int t = it.get_local_id(0);
    const int above = t < tiles ? s.above[t] : 0;
    const int ties = t < tiles ? s.ties[t] : 0;
    const auto g = it.get_group();
    // Reserve space for every strict winner first. The prefix of tie counts
    // assigns the remaining slots to the lowest positions, independent of WG order.
    const int budget = sycl::max(0, k - sycl::reduce_over_group(g, above, sycl::plus<int>()));
    const int a = sycl::exclusive_scan_over_group(g, above, sycl::plus<int>());
    const int z = sycl::exclusive_scan_over_group(g, ties, sycl::plus<int>());
    s.above[t] = a + sycl::min(z, budget);
    s.ties[t] = sycl::min(ties, sycl::max(0, budget - z));
  });
  note(q, Stage::select, ev);
  return q.parallel_for(grid, [=](sycl::nd_item<1> it) {
    const int b = it.get_group(0) / tiles, t = it.get_group(0) % tiles;
    const int len = (positions ? positions[b] : pos0 + b) + 1;
    const int lid = it.get_local_id(0);
    int *out = ids + static_cast<size_t>(b) * k;
    if (len <= k) {
      if (!positions && !t) for (int i = lid; i < k; i += wg) out[i] = i < len ? i : -1;
      return;
    }
    auto &s = work[b];
    const int start = s.above[t];
    if (start >= k || t * tile >= len) return;
    emit_topk<wg>(it.get_group(), lid, scores + static_cast<size_t>(b) * stride, sycl::min(len, (t + 1) * tile),
                  k, s.lo, s.hi, out, t * tile, start, s.ties[t], (t + 1) * tile >= len);
  });
}

// Decode rows can refer to different slots. In prefill, two adjacent rows
// use the same keys, so share each key load across both sets of four heads.
// The selector still applies each row's causal length independently.
template <int strip, bool IsInt8, int Queries = 1, typename KElem>
sycl::event score_native(sycl::queue &q, int rows, int64_t stride, int64_t pos0, int64_t cap,
                         const int32_t *slots, const int64_t *positions, int topk, const float *query,
                         const float *weights, int w_stride, float scale, const KElem *keys,
                         const float *scales, float *scores) {
  constexpr int groups = Queries == 2 ? 4 : 8;
  constexpr int lanes = 16;
  const size_t blocks = (stride + strip * groups - 1) / (strip * groups);
  return q.parallel_for(sycl::nd_range<2>(sycl::range<2>((rows + Queries - 1) / Queries, blocks * groups * lanes),
                                         sycl::range<2>(1, groups * lanes)),
      [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(16)]] {
    const int first = it.get_group(0) * Queries;
    const int last = sycl::min(first + Queries, rows) - 1;
    const int j0 = it.get_global_id(1) / lanes * strip;
    const int lane = it.get_local_id(1) % lanes;
    const int len = (positions ? positions[last] : pos0 + last) + 1;
    if (len <= topk || j0 >= len) return;
    const size_t base = slots ? static_cast<size_t>(slots[first]) * cap : 0;
    float qd[Queries][4][8], w[Queries][4];
#pragma unroll
    for (int a = 0; a < Queries; ++a) {
      const int r = sycl::min(first + a, last);
#pragma unroll
      for (int h = 0; h < 4; ++h) {
        w[a][h] = static_cast<float>(static_cast<bf16>(weights[r * w_stride + h])) * scale;
#pragma unroll
        for (int m = 0; m < 8; ++m)
          qd[a][h][m] = static_cast<float>(static_cast<bf16>(query[r * 512 + h * 128 + m * lanes + lane]));
      }
    }
    // Limit register pressure when holding two queries.
    constexpr int unroll = Queries == 2 ? 1 : 2;
#pragma unroll unroll
    for (int j = j0; j < j0 + strip; ++j) {
      if (j >= len) break;
      float dots[Queries][4] = {};
#pragma unroll
      for (int m = 0; m < 8; ++m) {
        const float v = static_cast<float>(keys[(base + j) * 128 + m * lanes + lane]);
#pragma unroll
        for (int a = 0; a < Queries; ++a)
#pragma unroll
          for (int h = 0; h < 4; ++h) dots[a][h] += qd[a][h][m] * v;
      }
#pragma unroll
      for (int a = 0; a < Queries; ++a) {
        float sum = 0.0f;
#pragma unroll
        for (int h = 0; h < 4; ++h) {
          const float dot = sycl::reduce_over_group(it.get_sub_group(), dots[a][h], sycl::plus<float>());
          if (dot > 0.0f) sum += w[a][h] * dot;
        }
        if constexpr (IsInt8) sum *= scales[base + j];
        if (!lane && first + a <= last) scores[static_cast<size_t>(first + a) * stride + j] = sum;
      }
    }
  });
}

// Both prompt and decode use the same score layout and tie policy. On decode
// the slot and actual length must be read on-device on every graph replay.
template <bool IsInt8, typename KElem>
sycl::event index_rows(sycl::queue &q, int rows, int heads, int dim, int topk, int64_t stride,
                       int64_t pos0, int64_t cap, const int32_t *slots, const int64_t *positions,
                       const float *query, const float *weights, int w_stride,
                       const KElem *keys, const float *scales, float *scores_scratch,
                       int32_t *topk_pos, SelectionRow *selection_work) {
  const float scale = 1.0f / std::sqrt(static_cast<float>(dim * heads));
  if (heads == 4 && dim == 128) {
    // Short strips expose enough parallel work for single-token decode.
    // Longer strips amortize the query loads over a large prompt.
    auto launch = [&]<int strip>() {
      note(q, Stage::score, score_native<strip, IsInt8>(q, rows, stride, pos0, cap, slots, positions, topk, query, weights,
                                                          w_stride, scale, keys, scales, scores_scratch));
    };
    if (IsInt8 && !positions && !slots && rows >= 16 && stride >= 16384) {
      note(q, Stage::score, score_native<64, IsInt8, 2>(q, rows, stride, pos0, cap, slots, positions, topk, query, weights,
                                                         w_stride, scale, keys, scales, scores_scratch));
    } else if (rows >= 16) launch.template operator()<64>();
    else if (stride <= 16384) launch.template operator()<8>();
    else if (stride <= 32768) launch.template operator()<16>();
    else launch.template operator()<32>();
  } else {
    // Non-native shapes retain the same BF16 rounding and lane reduction.
    constexpr int lanes = 16;
    const size_t blocks = (stride + 15) / 16;
    q.parallel_for(sycl::nd_range<2>(sycl::range<2>(rows, blocks * 256), sycl::range<2>(1, 256)),
        [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(16)]] {
      const int r = it.get_group(0);
      const int j = it.get_global_id(1) / lanes;
      const int lane = it.get_local_id(1) % lanes;
      const int len = (positions ? positions[r] : pos0 + r) + 1;
      if (len <= topk || j >= len) return;
      const size_t off = (slots ? static_cast<size_t>(slots[r]) * cap : 0) + j;
      float sum = 0.0f;
      for (int h = 0; h < heads; ++h) {
        float dot = 0.0f;
        for (int d = lane; d < dim; d += lanes)
          dot += static_cast<float>(static_cast<bf16>(query[(r * heads + h) * dim + d])) *
                 static_cast<float>(keys[off * dim + d]);
        dot = sycl::reduce_over_group(it.get_sub_group(), dot, sycl::plus<float>());
        const float w = static_cast<float>(static_cast<bf16>(weights[r * w_stride + h])) * scale;
        if (dot > 0.0f) sum += w * dot;
      }
      if constexpr (IsInt8) sum *= scales[off];
      if (!lane) scores_scratch[static_cast<size_t>(r) * stride + j] = sum;
    });
  }

  // A single workgroup wins for short inputs. For long inputs, spread the
  // histogram and compaction across tiles, including the single-row drafter.
  // Graph replay amortizes the extra launches. Eager single-row requests
  // need longer rows to recover their cost than large prefill batches.
  const bool replay = positions && q.ext_oneapi_get_state() == sycl::ext::oneapi::experimental::queue_state::recording;
  const int split_at = replay ? 8192 : (positions ? 131072 : 65536);
  if (selection_work && stride <= 1048576 && stride >= split_at)
    return select_long(q, rows, static_cast<int>(stride), positions, pos0, scores_scratch, topk, topk_pos, selection_work);

  // Stage 2: 7-pass 16-bin histogram threshold search (4x fewer passes) + deterministic ascending-order compaction.
  return q.submit([&](sycl::handler &h) {
    constexpr int kWg2 = 256;
    sycl::local_accessor<int32_t, 1> hist(16, h);
    sycl::local_accessor<int32_t, 1> above_cnt(1, h);
    sycl::local_accessor<float, 1> bounds(2, h);
    h.parallel_for(sycl::nd_range<1>(static_cast<size_t>(rows) * kWg2, kWg2), [=](sycl::nd_item<1> it) {
      const int r = static_cast<int>(it.get_group(0));
      const int lid = static_cast<int>(it.get_local_id(0));
      auto g = it.get_group();
      const int len = static_cast<int>((positions ? positions[r] : pos0 + r) + 1);
      const float *sc = scores_scratch + static_cast<size_t>(r) * static_cast<size_t>(stride);
      int32_t *out = topk_pos + static_cast<size_t>(r) * topk;
      if (len <= topk) {
        if (positions) return;
        for (int i = lid; i < topk; i += kWg2) out[i] = (i < len) ? i : -1;
        return;
      }
      float lo = 1e30f, hi = -1e30f;
      for (int j = lid; j < len; j += kWg2) {
        const float v = sc[j];
        lo = sycl::fmin(lo, v);
        hi = sycl::fmax(hi, v);
      }
      lo = sycl::reduce_over_group(g, lo, sycl::minimum<float>());
      hi = sycl::reduce_over_group(g, hi, sycl::maximum<float>());

      using LocalAtomic = sycl::atomic_ref<int32_t, sycl::memory_order::relaxed, sycl::memory_scope::work_group,
                                           sycl::access::address_space::local_space>;

      // 7 passes x 16 bins = 16^7 = 2^28 precision (matches 28-step binary search in 1/4 passes).
      for (int iter = 0; iter < 7; ++iter) {
        if (hi <= lo) break;
        if (lid < 16) hist[lid] = 0;
        if (lid == 0) above_cnt[0] = 0;
        sycl::group_barrier(g);

        const float span = hi - lo;
        const float inv_step = 16.0f / span;
        int32_t l_above = 0;
        for (int j = lid; j < len; j += kWg2) {
          const float v = sc[j];
          if (v > hi) {
            ++l_above;
          } else if (v >= lo) {
            int b = static_cast<int>((v - lo) * inv_step);
            if (b < 0) b = 0;
            if (b > 15) b = 15;
            LocalAtomic(hist[b]).fetch_add(1);
          }
        }
        if (l_above > 0) LocalAtomic(above_cnt[0]).fetch_add(l_above);
        sycl::group_barrier(g);

        if (lid == 0) {
          int cum = above_cnt[0];
          const float step = span * 0.0625f;
          float nlo = lo, nhi = hi;
          for (int b = 15; b >= 0; --b) {
            if (cum + hist[b] >= topk) {
              nlo = lo + static_cast<float>(b) * step;
              nhi = (b == 15) ? hi : (lo + static_cast<float>(b + 1) * step);
              break;
            }
            cum += hist[b];
          }
          bounds[0] = nlo;
          bounds[1] = nhi;
        }
        sycl::group_barrier(g);
        lo = bounds[0];
        hi = bounds[1];
      }

      compact_topk<kWg2>(g, lid, sc, len, topk, lo, hi, out);
    });
  });
}

template <bool IsInt8, typename KVElem>
sycl::event dsa_mqa_prefill_impl(sycl::queue &q, int rows, int local_q_heads, int head_dim, int64_t pos0,
                                 const float *q_f32, int q_stride,
                                 const KVElem *k_cache_slot, const float *k_scale_slot,
                                 const KVElem *v_cache_slot, const float *v_scale_slot,
                                 const int32_t *topk_pos, int topk, bf16 *out) {
  const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
  if (head_dim == 256) {
    // Fast zero-SLM, zero-barrier 16-lane sub-group kernel (16 elems/lane).
    constexpr int kSg = 16;
    return q.submit([&](sycl::handler &h) {
      h.parallel_for(sycl::nd_range<1>(static_cast<size_t>(rows) * local_q_heads * kSg, kSg),
                     [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(kSg)]] {
                       const int wg = static_cast<int>(it.get_group(0));
                       const int r = wg / local_q_heads;
                       const int hd = wg % local_q_heads;
                       const int lane = static_cast<int>(it.get_local_id(0));
                       auto sg = it.get_sub_group();
                       const float *q_ptr = q_f32 + static_cast<size_t>(r) * q_stride + static_cast<size_t>(hd) * 256;
                       float qd[16], acc[16];
#pragma unroll
                       for (int m = 0; m < 16; ++m) {
                         qd[m] = static_cast<float>(static_cast<bf16>(q_ptr[lane + m * kSg])) * scale;
                         acc[m] = 0.0f;
                       }
                       const int64_t seq_len = pos0 + r + 1;
                       const int n_kv = topk_pos ? topk : static_cast<int>(seq_len);
                       float m_val = -1e30f;
                       float l_val = 0.0f;
                       for (int i = 0; i < n_kv; ++i) {
                         const int j = topk_pos ? topk_pos[static_cast<size_t>(r) * topk + i] : i;
                         if (j < 0 || j >= seq_len) continue;
                         const KVElem *kj = k_cache_slot + static_cast<size_t>(j) * 256;
                         float dot = 0.0f;
#pragma unroll
                         for (int m = 0; m < 16; ++m) dot += qd[m] * static_cast<float>(kj[lane + m * kSg]);
                         float score = sycl::reduce_over_group(sg, dot, sycl::plus<float>());
                         if constexpr (IsInt8) score *= k_scale_slot[static_cast<size_t>(j)];
                         const float m_new = sycl::fmax(m_val, score);
                         const float alpha = sycl::exp(m_val - m_new);
                         const float p = sycl::exp(score - m_new);
                         l_val = l_val * alpha + p;
                         const float pv = IsInt8 ? (p * v_scale_slot[static_cast<size_t>(j)]) : p;
                         const KVElem *vj = v_cache_slot + static_cast<size_t>(j) * 256;
#pragma unroll
                         for (int m = 0; m < 16; ++m) {
                           acc[m] = acc[m] * alpha + pv * static_cast<float>(vj[lane + m * kSg]);
                         }
                         m_val = m_new;
                       }
                       const float inv_l = l_val > 0.0f ? (1.0f / l_val) : 0.0f;
                       bf16 *dst = out + (static_cast<size_t>(r) * local_q_heads + hd) * 256;
#pragma unroll
                       for (int m = 0; m < 16; ++m) dst[lane + m * kSg] = static_cast<bf16>(acc[m] * inv_l);
                     });
    });
  }
  return q.submit([&](sycl::handler &h) {
    h.parallel_for(sycl::nd_range<1>(static_cast<size_t>(rows) * local_q_heads * head_dim, static_cast<size_t>(head_dim)),
                   [=](sycl::nd_item<1> it) {
                     const int wg = static_cast<int>(it.get_group(0));
                     const int r = wg / local_q_heads;
                     const int hd = wg % local_q_heads;
                     const int d = static_cast<int>(it.get_local_id(0));
                     auto g = it.get_group();
                     const size_t q_in_off = static_cast<size_t>(r) * q_stride + static_cast<size_t>(hd) * head_dim + d;
                     const size_t q_out_off = (static_cast<size_t>(r) * local_q_heads + hd) * head_dim + d;
                     const float qd = static_cast<float>(static_cast<bf16>(q_f32[q_in_off])) * scale;
                     const int64_t seq_len = pos0 + r + 1;
                     const int n_kv = topk_pos ? topk : static_cast<int>(seq_len);
                     float m_val = -1e30f;
                     float l_val = 0.0f;
                     float acc = 0.0f;
                     for (int i = 0; i < n_kv; ++i) {
                       const int j = topk_pos ? topk_pos[static_cast<size_t>(r) * topk + i] : i;
                       if (j < 0 || j >= seq_len) continue;
                       const size_t kv_off = static_cast<size_t>(j) * head_dim + d;
                       const float kd = static_cast<float>(k_cache_slot[kv_off]);
                       float score = sycl::reduce_over_group(g, qd * kd, sycl::plus<float>());
                       if constexpr (IsInt8) score *= k_scale_slot[static_cast<size_t>(j)];
                       const float m_new = sycl::fmax(m_val, score);
                       const float alpha = sycl::exp(m_val - m_new);
                       const float p = sycl::exp(score - m_new);
                       l_val = l_val * alpha + p;
                       const float pv = IsInt8 ? (p * v_scale_slot[static_cast<size_t>(j)]) : p;
                       acc = acc * alpha + pv * static_cast<float>(v_cache_slot[kv_off]);
                       m_val = m_new;
                     }
                     out[q_out_off] = static_cast<bf16>(l_val > 0.0f ? acc / l_val : 0.0f);
                   });
  });
}

template <bool IsInt8, bool Staged = false, typename KVElem>
sycl::event dsa_mqa_decode_impl(sycl::queue &q, int batch, int local_q_heads, int head_dim, int64_t cap,
                                const int32_t *slot_ids, const int64_t *positions,
                                const float *q_f32, int q_stride,
                                const KVElem *k_cache_all, const float *k_scale_all,
                                const KVElem *v_cache_all, const float *v_scale_all,
                                const int32_t *topk_pos, int topk, bf16 *out, const MqaRow *work = nullptr) {
  const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
  if (head_dim == 256) {
    // 16-split FlashDecoding WG (256 threads/head = 16 sub-groups of 16, 1 single SLM merge barrier).
    constexpr int kSg = 16;
    constexpr int kSplits = 16;
    constexpr int kWg = kSg * kSplits;  // 256
    return q.submit([&](sycl::handler &h) {
      sycl::local_accessor<float, 1> slm_m(kSplits, h);
      sycl::local_accessor<float, 1> slm_l(kSplits, h);
      sycl::local_accessor<float, 1> slm_acc(static_cast<size_t>(kSplits) * 256, h);
      h.parallel_for(sycl::nd_range<1>(static_cast<size_t>(batch) * local_q_heads * kWg, kWg),
                     [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(kSg)]] {
                       const int wg = static_cast<int>(it.get_group(0));
                       const int b = wg / local_q_heads;
                       const int hd = wg % local_q_heads;
                       const int lid = static_cast<int>(it.get_local_id(0));
                       const int sp = lid / kSg;
                       const int lane = lid % kSg;
                       auto g = it.get_group();
                       auto sg = it.get_sub_group();

                       const int slot = slot_ids[b];
                       const int64_t seq_len = positions[b] + 1;
                       const size_t slot_base = static_cast<size_t>(slot) * static_cast<size_t>(cap);
                       const KVElem *kc = k_cache_all + slot_base * 256;
                       const KVElem *vc = v_cache_all + slot_base * 256;
                       const float *ks = IsInt8 ? (k_scale_all + slot_base) : nullptr;
                       const float *vs = IsInt8 ? (v_scale_all + slot_base) : nullptr;
                       const float *q_ptr = q_f32 + static_cast<size_t>(b) * q_stride + static_cast<size_t>(hd) * 256;
                       float qd[16], acc[16];
#pragma unroll
                       for (int m = 0; m < 16; ++m) {
                         qd[m] = static_cast<float>(static_cast<bf16>(q_ptr[lane + m * kSg])) * scale;
                         acc[m] = 0.0f;
                       }
                       const bool use_topk = (topk_pos != nullptr) && (seq_len > topk);
                       const int n_kv = use_topk ? topk : static_cast<int>(seq_len);
                       float m_val = -1e30f;
                       float l_val = 0.0f;
                       // Keep the online softmax order. Scaling here preserves the original
                       // rounding when the compiler fuses a multiply with the subtraction.
#pragma unroll 8
                       for (int i = sp; i < n_kv; i += kSplits) {
                         float score, value_scale;
                         sycl::vec<int8_t, 16> packed;
                         const KVElem *vj = nullptr;
                         if constexpr (Staged) {
                           const auto &row = work[static_cast<size_t>(b) * topk + i];
                           score = row.dot[hd] * row.key_scale;
                           value_scale = row.value_scale;
                           packed.load(lane, row.value);
                         } else {
                           const int j = use_topk ? topk_pos[static_cast<size_t>(b) * topk + i] : i;
                           if (j < 0 || j >= seq_len) continue;
                           const KVElem *kj = kc + static_cast<size_t>(j) * 256;
                           float dot = 0.0f;
#pragma unroll
                           for (int m = 0; m < 16; ++m) dot += qd[m] * static_cast<float>(kj[lane + m * kSg]);
                           score = sycl::reduce_over_group(sg, dot, sycl::plus<float>());
                           if constexpr (IsInt8) score *= ks[j];
                           value_scale = IsInt8 ? vs[j] : 1.0f;
                           vj = vc + static_cast<size_t>(j) * 256;
                         }
                         const float m_new = sycl::fmax(m_val, score);
                         const float alpha = sycl::exp(m_val - m_new);
                         const float p = sycl::exp(score - m_new);
                         l_val = l_val * alpha + p;
                         const float pv = p * value_scale;
#pragma unroll
                         for (int m = 0; m < 16; ++m) {
                           const float v = Staged ? static_cast<float>(packed[m]) : static_cast<float>(vj[lane + m * kSg]);
                           acc[m] = acc[m] * alpha + pv * v;
                         }
                         m_val = m_new;
                       }
                       if (lane == 0) {
                         slm_m[sp] = m_val;
                         slm_l[sp] = l_val;
                       }
#pragma unroll
                       for (int m = 0; m < 16; ++m) {
                         slm_acc[static_cast<size_t>(sp) * 256 + (Staged ? lane * 16 + m : lane + m * kSg)] = acc[m];
                       }
                       sycl::group_barrier(g);

                       // Parallel 256-thread merge across all 16 splits (thread lid owns dimension lid).
                       float m_tot = -1e30f;
                       for (int s = 0; s < kSplits; ++s) m_tot = sycl::fmax(m_tot, slm_m[s]);
                       float l_tot = 0.0f;
                       float acc_tot = 0.0f;
                       for (int s = 0; s < kSplits; ++s) {
                         const float ls = slm_l[s];
                         if (ls > 0.0f) {
                           const float w = sycl::exp(slm_m[s] - m_tot);
                           l_tot += ls * w;
                           acc_tot += slm_acc[static_cast<size_t>(s) * 256 + lid] * w;
                         }
                       }
                       out[(static_cast<size_t>(b) * local_q_heads + hd) * 256 + lid] =
                           static_cast<bf16>(l_tot > 0.0f ? (acc_tot / l_tot) : 0.0f);
                     });
    });
  }
  return q.submit([&](sycl::handler &h) {
    h.parallel_for(sycl::nd_range<1>(static_cast<size_t>(batch) * local_q_heads * head_dim, static_cast<size_t>(head_dim)),
                   [=](sycl::nd_item<1> it) {
                     const int wg = static_cast<int>(it.get_group(0));
                     const int b = wg / local_q_heads;
                     const int hd = wg % local_q_heads;
                     const int d = static_cast<int>(it.get_local_id(0));
                     auto g = it.get_group();
                     const int slot = slot_ids[b];
                     const int64_t seq_len = positions[b] + 1;
                     const size_t slot_base = static_cast<size_t>(slot) * static_cast<size_t>(cap);
                     const KVElem *kc = k_cache_all + slot_base * head_dim;
                     const KVElem *vc = v_cache_all + slot_base * head_dim;
                     const float *ks = IsInt8 ? (k_scale_all + slot_base) : nullptr;
                     const float *vs = IsInt8 ? (v_scale_all + slot_base) : nullptr;
                     const size_t q_in_off = static_cast<size_t>(b) * q_stride + static_cast<size_t>(hd) * head_dim + d;
                     const size_t q_out_off = (static_cast<size_t>(b) * local_q_heads + hd) * head_dim + d;
                     const float qd = static_cast<float>(static_cast<bf16>(q_f32[q_in_off])) * scale;
                     const bool use_topk = topk_pos != nullptr && seq_len > topk;
                     const int n_kv = use_topk ? topk : static_cast<int>(seq_len);
                     float m_val = -1e30f;
                     float l_val = 0.0f;
                     float acc = 0.0f;
                     for (int i = 0; i < n_kv; ++i) {
                       const int j = use_topk ? topk_pos[static_cast<size_t>(b) * topk + i] : i;
                       if (j < 0 || j >= seq_len) continue;
                       const size_t kv_off = static_cast<size_t>(j) * head_dim + d;
                       const float kd = static_cast<float>(kc[kv_off]);
                       float score = sycl::reduce_over_group(g, qd * kd, sycl::plus<float>());
                       if constexpr (IsInt8) score *= ks[static_cast<size_t>(j)];
                       const float m_new = sycl::fmax(m_val, score);
                       const float alpha = sycl::exp(m_val - m_new);
                       const float p = sycl::exp(score - m_new);
                       l_val = l_val * alpha + p;
                       const float pv = IsInt8 ? (p * vs[static_cast<size_t>(j)]) : p;
                       acc = acc * alpha + pv * static_cast<float>(vc[kv_off]);
                       m_val = m_new;
                     }
                     out[q_out_off] = static_cast<bf16>(l_val > 0.0f ? acc / l_val : 0.0f);
                   });
  });
}

}  // namespace

sycl::event dsa_indexer_topk(sycl::queue &q, int rows, int idx_heads, int idx_dim, int topk,
                             int64_t pos0, const float *q_idx, const float *w_idx, int w_stride,
                             const bf16 *idx_k_cache_slot, float *scores_scratch, int32_t *topk_pos, SelectionRow *selection_work) {
  return index_rows<false>(q, rows, idx_heads, idx_dim, topk, pos0 + rows, pos0, 0, nullptr, nullptr, q_idx, w_idx, w_stride,
                                      idx_k_cache_slot, nullptr, scores_scratch, topk_pos, selection_work);
}

sycl::event dsa_indexer_topk_i8(sycl::queue &q, int rows, int idx_heads, int idx_dim, int topk,
                                int64_t pos0, const float *q_idx, const float *w_idx, int w_stride,
                                const int8_t *idx_k_cache_slot, const float *idx_k_scale_slot,
                                float *scores_scratch, int32_t *topk_pos, SelectionRow *selection_work) {
  return index_rows<true>(q, rows, idx_heads, idx_dim, topk, pos0 + rows, pos0, 0, nullptr, nullptr, q_idx, w_idx, w_stride,
                                     idx_k_cache_slot, idx_k_scale_slot, scores_scratch, topk_pos, selection_work);
}

sycl::event dsa_indexer_topk_decode(sycl::queue &q, int batch, int idx_heads, int idx_dim, int topk,
                                    int64_t cap, int64_t grid_len,
                                    const int32_t *slot_ids, const int64_t *positions,
                                    const float *q_idx, const float *w_idx, int w_stride,
                                    const bf16 *idx_k_cache_all, float *scores_scratch, int32_t *topk_pos, SelectionRow *selection_work) {
  return index_rows<false>(q, batch, idx_heads, idx_dim, topk, grid_len, 0, cap, slot_ids, positions,
                                             q_idx, w_idx, w_stride, idx_k_cache_all, nullptr, scores_scratch, topk_pos, selection_work);
}

sycl::event dsa_indexer_topk_i8_decode(sycl::queue &q, int batch, int idx_heads, int idx_dim, int topk,
                                       int64_t cap, int64_t grid_len,
                                       const int32_t *slot_ids, const int64_t *positions,
                                       const float *q_idx, const float *w_idx, int w_stride,
                                       const int8_t *idx_k_cache_all, const float *idx_k_scale_all,
                                       float *scores_scratch, int32_t *topk_pos, SelectionRow *selection_work) {
  return index_rows<true>(q, batch, idx_heads, idx_dim, topk, grid_len, 0, cap, slot_ids, positions,
                                            q_idx, w_idx, w_stride, idx_k_cache_all, idx_k_scale_all, scores_scratch, topk_pos, selection_work);
}

sycl::event dsa_mqa_prefill(sycl::queue &q, int rows, int local_q_heads, int head_dim, int64_t pos0,
                            const float *q_f32, int q_stride, const bf16 *k_cache_slot, const bf16 *v_cache_slot,
                            const int32_t *topk_pos, int topk, bf16 *out) {
  return dsa_mqa_prefill_impl<false>(q, rows, local_q_heads, head_dim, pos0, q_f32, q_stride,
                                     k_cache_slot, nullptr, v_cache_slot, nullptr, topk_pos, topk, out);
}

sycl::event dsa_mqa_decode(sycl::queue &q, int batch, int local_q_heads, int head_dim, int64_t cap,
                           const int32_t *slot_ids, const int64_t *positions,
                           const float *q_f32, int q_stride, const bf16 *k_cache_all, const bf16 *v_cache_all,
                           const int32_t *topk_pos, int topk, bf16 *out) {
  return dsa_mqa_decode_impl<false>(q, batch, local_q_heads, head_dim, cap, slot_ids, positions, q_f32, q_stride,
                                    k_cache_all, nullptr, v_cache_all, nullptr, topk_pos, topk, out);
}

sycl::event dsa_mqa_i8_prefill(sycl::queue &q, int rows, int local_q_heads, int head_dim, int64_t pos0,
                               const float *q_f32, int q_stride,
                               const int8_t *k_cache_slot, const float *k_scale_slot,
                               const int8_t *v_cache_slot, const float *v_scale_slot,
                               const int32_t *topk_pos, int topk, bf16 *out) {
  return dsa_mqa_prefill_impl<true>(q, rows, local_q_heads, head_dim, pos0, q_f32, q_stride,
                                    k_cache_slot, k_scale_slot, v_cache_slot, v_scale_slot, topk_pos, topk, out);
}

sycl::event dsa_mqa_i8_decode(sycl::queue &q, int batch, int local_q_heads, int head_dim, int64_t cap,
                              const int32_t *slot_ids, const int64_t *positions,
                              const float *q_f32, int q_stride,
                              const int8_t *k_cache_all, const float *k_scale_all,
                              const int8_t *v_cache_all, const float *v_scale_all,
                              const int32_t *topk_pos, int topk, bf16 *out, MqaRow *work) {
  if (work && topk_pos && batch <= kMqaBatch && local_q_heads == 8 && head_dim == 256 && topk == 2048) {
    // A workgroup owns one selected position. Compute all eight dot products
    // in parallel, gather V once and leave the serial softmax a compact scan.
    q.parallel_for(sycl::nd_range<1>(static_cast<size_t>(batch) * topk * 128, 128),
                   [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
      const int r = it.get_group(0);
      const int hd = it.get_local_id(0) / 16, lane = it.get_local_id(0) % 16;
      const int b = r / topk, i = r % topk;
      const int64_t len = positions[b] + 1;
      if (i >= len) return;  // A shorter stream can share a sparse decode graph.
      const int j = len > topk ? topk_pos[r] : i;
      auto &row = work[r];
      if (j < 0 || j >= len) {
        if (!lane) row.dot[hd] = -std::numeric_limits<float>::infinity();
        if (!hd) {
          if (!lane) { row.key_scale = 1.0f; row.value_scale = 0.0f; }
          sycl::vec<int8_t, 16>(0).store(lane, row.value);
        }
        return;
      }
      const size_t src = static_cast<size_t>(slot_ids[b]) * cap + j;
      const float *qp = q_f32 + static_cast<size_t>(b) * q_stride + hd * 256;
      float dot = 0.0f;
#pragma unroll
      for (int m = 0; m < 16; ++m) {
        const int d = lane + m * 16;
        const float qd = static_cast<float>(static_cast<bf16>(qp[d])) * 0.0625f;
        dot += qd * static_cast<float>(k_cache_all[src * 256 + d]);
      }
      const float score = sycl::reduce_over_group(it.get_sub_group(), dot, sycl::plus<float>());
      if (!lane) row.dot[hd] = score;
      if (!hd) {
        if (!lane) {
          row.key_scale = k_scale_all[src];
          row.value_scale = v_scale_all[src];
        }
        sycl::vec<int8_t, 16> v;
        v.load(lane, v_cache_all + src * 256);
        v.store(lane, row.value);
      }
    });
    return dsa_mqa_decode_impl<true, true>(q, batch, local_q_heads, head_dim, cap, slot_ids, positions,
                                           q_f32, q_stride, k_cache_all, k_scale_all, v_cache_all, v_scale_all,
                                           topk_pos, topk, out, work);
  }
  return dsa_mqa_decode_impl<true>(q, batch, local_q_heads, head_dim, cap, slot_ids, positions, q_f32, q_stride,
                                   k_cache_all, k_scale_all, v_cache_all, v_scale_all, topk_pos, topk, out);
}

// ---- Latent Shortcut MoE (Sigmoid Routing + ESIMD MXFP4 W1/W2) -------------------------------------

sycl::event moe_route_sigmoid(sycl::queue &q, int rows, int num_experts, int topk, float routed_scale,
                              const float *logits, const float *bias,
                              int32_t *topk_ids, float *topk_weights,
                              const float *z_f32, bf16 *z_bf16, int latent) {
  // Parallel 256-thread (16 sub-groups of 16) top-k selection per row (+ optional fused z_in cast).
  constexpr int kSg = 16;
  constexpr int kWg = 256;
  constexpr int kNumSg = kWg / kSg;  // 16
  return q.submit([&](sycl::handler &h) {
    sycl::local_accessor<float, 1> sg_val(kNumSg, h);
    sycl::local_accessor<int32_t, 1> sg_idx(kNumSg, h);
    sycl::local_accessor<float, 1> sg_sc(kNumSg, h);
    sycl::local_accessor<int32_t, 1> win_e(1, h);
    sycl::local_accessor<float, 1> out_w(32, h);
    h.parallel_for(sycl::nd_range<1>(static_cast<size_t>(rows) * kWg, kWg),
                   [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(kSg)]] {
                     const int r = static_cast<int>(it.get_group(0));
                     const int lid = static_cast<int>(it.get_local_id(0));
                     auto g = it.get_group();
                     auto sg = it.get_sub_group();
                     const int sg_id = static_cast<int>(sg.get_group_linear_id());
                     const int lane = static_cast<int>(sg.get_local_linear_id());
                     const float *row_l = logits + static_cast<size_t>(r) * num_experts;

                     if (z_f32 && z_bf16) {
                       const float *zf = z_f32 + static_cast<size_t>(r) * latent;
                       bf16 *zb = z_bf16 + static_cast<size_t>(r) * latent;
                       for (int d = lid; d < latent; d += kWg) zb[d] = static_cast<bf16>(zf[d]);
                     }

                     // Each of 256 threads holds up to 4 experts in registers (covers num_experts <= 1024; NemoChonk = 512).
                     constexpr int kMaxPerThr = 4;
                     float sc_reg[kMaxPerThr];
                     float key_reg[kMaxPerThr];
                     int32_t id_reg[kMaxPerThr];
                     int n_mine = 0;
                     for (int e = lid; e < num_experts && n_mine < kMaxPerThr; e += kWg) {
                       const float sc = 1.0f / (1.0f + sycl::exp(-row_l[e]));
                       sc_reg[n_mine] = sc;
                       key_reg[n_mine] = sc + bias[e];
                       id_reg[n_mine] = e;
                       ++n_mine;
                     }

                     int32_t *ids = topk_ids + static_cast<size_t>(r) * topk;
                     float *wts = topk_weights + static_cast<size_t>(r) * topk;
                     float sum_w = 0.0f;

                     for (int k = 0; k < topk; ++k) {
                       float best_k = -1e30f;
                       int32_t best_e = num_experts;
                       float best_sc = 0.0f;
                       for (int j = 0; j < n_mine; ++j) {
                         if (key_reg[j] > best_k) {
                           best_k = key_reg[j];
                           best_e = id_reg[j];
                           best_sc = sc_reg[j];
                         }
                       }
                       const float smax = sycl::reduce_over_group(sg, best_k, sycl::maximum<float>());
                       const int32_t sidx = sycl::reduce_over_group(
                           sg, (best_k == smax) ? best_e : num_experts, sycl::minimum<int32_t>());
                       const float ssc = sycl::reduce_over_group(
                           sg, (best_e == sidx) ? best_sc : 0.0f, sycl::plus<float>());
                       if (lane == 0) {
                         sg_val[sg_id] = smax;
                         sg_idx[sg_id] = sidx;
                         sg_sc[sg_id] = ssc;
                       }
                       sycl::group_barrier(g);

                       if (sg_id == 0) {
                         const float v = sg_val[lane];
                         const int32_t ix = sg_idx[lane];
                         const float scv = sg_sc[lane];
                         const float gmax = sycl::reduce_over_group(sg, v, sycl::maximum<float>());
                         const int32_t gidx = sycl::reduce_over_group(
                             sg, (v == gmax) ? ix : num_experts, sycl::minimum<int32_t>());
                         const float gsc = sycl::reduce_over_group(
                             sg, (ix == gidx) ? scv : 0.0f, sycl::plus<float>());
                         if (lane == 0) {
                           win_e[0] = gidx;
                           ids[k] = gidx;
                           out_w[k] = gsc;
                           sum_w += gsc;
                         }
                       }
                       sycl::group_barrier(g);
                       const int32_t chosen = win_e[0];
                       for (int j = 0; j < n_mine; ++j) {
                         if (id_reg[j] == chosen) key_reg[j] = -1e30f;
                       }
                     }
                     if (lid == 0) {
                       const float inv = sum_w > 0.0f ? (routed_scale / sum_w) : 0.0f;
                       for (int k = 0; k < topk; ++k) wts[k] = out_w[k] * inv;
                     }
                   });
  });
}

sycl::event moe_build_tiles(sycl::queue &q, int rows, int topk, int num_experts,
                            const int32_t *topk_ids, const MoeTileScratch &ts) {
  constexpr int kWg = 256;
  const int total_pairs = rows * topk;
  int32_t *num_tiles_out = ts.num_tiles;
  int32_t *tile_exp = ts.tile_exp;
  int32_t *tile_cnt = ts.tile_cnt;
  int32_t *tile_r = ts.tile_r;
  int32_t *tile_k = ts.tile_k;

  return q.submit([&](sycl::handler &h) {
    sycl::local_accessor<int32_t, 1> counts(static_cast<size_t>(num_experts), h);
    sycl::local_accessor<int32_t, 1> tile_base(static_cast<size_t>(num_experts), h);
    sycl::local_accessor<int32_t, 1> write_pos(static_cast<size_t>(num_experts), h);
    h.parallel_for(sycl::nd_range<1>(kWg, kWg), [=](sycl::nd_item<1> it) {
      const int lid = static_cast<int>(it.get_local_id(0));
      auto g = it.get_group();

      for (int e = lid; e < num_experts; e += kWg) {
        counts[e] = 0;
        write_pos[e] = 0;
      }
      sycl::group_barrier(g);

      for (int i = lid; i < total_pairs; i += kWg) {
        const int e = topk_ids[i];
        sycl::atomic_ref<int32_t, sycl::memory_order::relaxed, sycl::memory_scope::work_group,
                         sycl::access::address_space::local_space>
            aref(counts[e]);
        aref.fetch_add(1);
      }
      sycl::group_barrier(g);

      if (lid == 0) {
        int32_t tcur = 0;
        for (int e = 0; e < num_experts; ++e) {
          tile_base[e] = tcur;
          const int32_t c = counts[e];
          if (c > 0) {
            const int32_t nt = (c + 7) >> 3;
            for (int lt = 0; lt < nt; ++lt) {
              const int32_t tid = tcur + lt;
              tile_exp[tid] = e;
              const int32_t rem = c - (lt << 3);
              tile_cnt[tid] = rem < 8 ? rem : 8;
            }
            tcur += nt;
          }
        }
        *num_tiles_out = tcur;
      }
      sycl::group_barrier(g);

      for (int i = lid; i < total_pairs; i += kWg) {
        const int e = topk_ids[i];
        sycl::atomic_ref<int32_t, sycl::memory_order::relaxed, sycl::memory_scope::work_group,
                         sycl::access::address_space::local_space>
            aref(write_pos[e]);
        const int32_t pos = aref.fetch_add(1);
        const int32_t tid = tile_base[e] + (pos >> 3);
        const int32_t slot = pos & 7;
        tile_r[tid * 8 + slot] = i / topk;
        tile_k[tid * 8 + slot] = i % topk;
      }
    });
  });
}

namespace {

template <int KS>
sycl::event launch_w1_decode_dpas(sycl::queue &q, int rows, int topk, int inter_local, int latent, float clamp_scale,
                                  const bf16 *z_in, const int32_t *topk_ids,
                                  const uint8_t *const *w1_data_ptrs, const uint8_t *const *w1_scale_ptrs,
                                  bf16 *h_out) {
  const int n_tiles = inter_local / 16;  // 128
  const int k_blks = latent / 32;        // 24
  const size_t total_tiles = static_cast<size_t>(rows) * topk * n_tiles;
  if constexpr (KS == 1) {
    // Smaller groups distribute the 128 W1 tiles per expert more evenly on B70.
    constexpr int kWg = 8;
    return q.submit([&](sycl::handler &h) {
      h.parallel_for(sycl::nd_range<1>(total_tiles, kWg), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
        const size_t gid = it.get_global_linear_id();
        const int t = static_cast<int>(gid % static_cast<size_t>(n_tiles));
        const size_t rk = gid / static_cast<size_t>(n_tiles);
        const int r = static_cast<int>(rk / static_cast<size_t>(topk));
        const int e = topk_ids[rk];

        const uint8_t *wd = w1_data_ptrs[e] + static_cast<size_t>(t) * k_blks * 256;
        const uint8_t *ws = w1_scale_ptrs[e] + static_cast<size_t>(t) * k_blks * 16;
        const bf16 *x_row = z_in + static_cast<size_t>(r) * latent;

        esimd::simd<float, 16> acc(0.0f);
#pragma unroll 2
        for (int blk = 0; blk < k_blks; ++blk) {
          if (blk + 1 < k_blks) {
            esimd::prefetch<uint32_t, 64>(
                reinterpret_cast<const uint32_t *>(wd + static_cast<size_t>(blk + 1) * 256), kPastL2);
          }
          esimd::simd<uint8_t, 256> raw = esimd::block_load<uint8_t, 256>(wd + static_cast<size_t>(blk) * 256, kPastL2);
          esimd::simd<bf16, 32> a32 = esimd::block_load<bf16, 32>(x_row + blk * 32);

          esimd::simd<float, 16> blk_acc(0.0f);
          blk_acc = xmx::dpas<8, 1, float, float, bf16, bf16>(
              blk_acc, mxfp4_vnni_call(raw.select<128, 1>(0).read()), a32.select<16, 1>(0).read());
          blk_acc = xmx::dpas<8, 1, float, float, bf16, bf16>(
              blk_acc, mxfp4_vnni_call(raw.select<128, 1>(128).read()), a32.select<16, 1>(16).read());
          acc += blk_acc * e8m0_scales16(ws + static_cast<size_t>(blk) * 16);
        }

        const esimd::simd<bf16, 16> out16 = esimd_clamped_relu2_v16(acc, clamp_scale);
        out16.copy_to(h_out + rk * inter_local + t * 16);
      });
    });
  } else {
    // KS=2: 2,560 threads at BS=1 (1.25 waves on B70 to hide DRAM latency), 128 B SLM per WG.
    return q.submit([&](sycl::handler &h) {
      h.parallel_for(sycl::nd_range<1>(total_tiles * KS, KS), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
        esimd::slm_init<KS * 16 * sizeof(float)>();
        const size_t gid = it.get_group(0);
        const int part = static_cast<int>(it.get_local_id(0));
        const int t = static_cast<int>(gid % static_cast<size_t>(n_tiles));
        const size_t rk = gid / static_cast<size_t>(n_tiles);
        const int r = static_cast<int>(rk / static_cast<size_t>(topk));
        const int e = topk_ids[rk];

        const uint8_t *wd = w1_data_ptrs[e] + static_cast<size_t>(t) * k_blks * 256;
        const uint8_t *ws = w1_scale_ptrs[e] + static_cast<size_t>(t) * k_blks * 16;
        const bf16 *x_row = z_in + static_cast<size_t>(r) * latent;

        const int b0 = part * k_blks / KS;
        const int b1 = (part + 1) * k_blks / KS;
        esimd::simd<float, 16> acc(0.0f);
        for (int blk = b0; blk < b1; ++blk) {
          if (blk + 1 < b1) {
            esimd::prefetch<uint32_t, 64>(
                reinterpret_cast<const uint32_t *>(wd + static_cast<size_t>(blk + 1) * 256), kPastL2);
          }
          esimd::simd<uint8_t, 256> raw = esimd::block_load<uint8_t, 256>(wd + static_cast<size_t>(blk) * 256, kPastL2);
          esimd::simd<bf16, 32> a32 = esimd::block_load<bf16, 32>(x_row + blk * 32);

          esimd::simd<float, 16> blk_acc(0.0f);
          blk_acc = xmx::dpas<8, 1, float, float, bf16, bf16>(
              blk_acc, mxfp4_vnni_call(raw.select<128, 1>(0).read()), a32.select<16, 1>(0).read());
          blk_acc = xmx::dpas<8, 1, float, float, bf16, bf16>(
              blk_acc, mxfp4_vnni_call(raw.select<128, 1>(128).read()), a32.select<16, 1>(16).read());
          acc += blk_acc * e8m0_scales16(ws + static_cast<size_t>(blk) * 16);
        }

        esimd::slm_block_store<float, 16>(static_cast<uint32_t>(part * 16 * sizeof(float)), acc);
        esimd::barrier();
        if (part == 0) {
          esimd::simd<float, 16> sum = acc;
#pragma unroll
          for (int p = 1; p < KS; ++p) {
            sum += esimd::slm_block_load<float, 16>(static_cast<uint32_t>(p * 16 * sizeof(float)));
          }
          const esimd::simd<bf16, 16> out16 = esimd_clamped_relu2_v16(sum, clamp_scale);
          out16.copy_to(h_out + rk * inter_local + t * 16);
        }
      });
    });
  }
}

template <int KS>
sycl::event launch_w2_decode_dpas(sycl::queue &q, int rows, int topk, int inter_local, int latent,
                                  const bf16 *h_in, const int32_t *topk_ids, const float *topk_weights,
                                  const uint8_t *const *w2_data_ptrs, const uint8_t *const *w2_scale_ptrs,
                                  float *z_part) {
  const int n_tiles = latent / 16;     // 48
  const int k_blks = inter_local / 32;  // 64
  const size_t n_wgs = static_cast<size_t>(rows) * n_tiles;
  const int wg_sz = topk * KS;  // 40 (BS=1), 20 (BS=2), 10 (BS=4)

  return q.submit([&](sycl::handler &h) {
    h.parallel_for(sycl::nd_range<1>(n_wgs * static_cast<size_t>(wg_sz), static_cast<size_t>(wg_sz)),
                   [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
                     esimd::slm_init<64 * 16 * sizeof(float)>();
                     const size_t wg = it.get_group(0);
                     const int lid = static_cast<int>(it.get_local_id(0));
                     const int k = lid / KS;
                     const int part = lid % KS;
                     const int t = static_cast<int>(wg % static_cast<size_t>(n_tiles));
                     const int r = static_cast<int>(wg / static_cast<size_t>(n_tiles));

                     const size_t rk = static_cast<size_t>(r) * topk + k;
                     const int e = topk_ids[rk];
                     const float wt = topk_weights[rk];

                     const uint8_t *wd = w2_data_ptrs[e] + static_cast<size_t>(t) * k_blks * 256;
                     const uint8_t *ws = w2_scale_ptrs[e] + static_cast<size_t>(t) * k_blks * 16;
                     const bf16 *h_row = h_in + rk * inter_local;

                     const int b0 = part * k_blks / KS;
                     const int b1 = (part + 1) * k_blks / KS;

                     esimd::simd<float, 16> acc(0.0f);
#pragma unroll 2
                     for (int blk = b0; blk < b1; ++blk) {
                       if (blk + 1 < b1) {
                         esimd::prefetch<uint32_t, 64>(
                             reinterpret_cast<const uint32_t *>(wd + static_cast<size_t>(blk + 1) * 256), kPastL2);
                       }
                       esimd::simd<uint8_t, 256> raw =
                           esimd::block_load<uint8_t, 256>(wd + static_cast<size_t>(blk) * 256, kPastL2);
                       esimd::simd<bf16, 32> a32 = esimd::block_load<bf16, 32>(h_row + blk * 32);

                       esimd::simd<float, 16> blk_acc(0.0f);
                       blk_acc = xmx::dpas<8, 1, float, float, bf16, bf16>(
                           blk_acc, mxfp4_vnni_call(raw.select<128, 1>(0).read()), a32.select<16, 1>(0).read());
                       blk_acc = xmx::dpas<8, 1, float, float, bf16, bf16>(
                           blk_acc, mxfp4_vnni_call(raw.select<128, 1>(128).read()), a32.select<16, 1>(16).read());
                       acc += blk_acc * e8m0_scales16(ws + static_cast<size_t>(blk) * 16);
                     }

                     esimd::slm_block_store<float, 16>(static_cast<uint32_t>(lid * 16 * sizeof(float)), acc * wt);
                     esimd::barrier();
                     // 2-stage parallel reduction: each expert k sums its KS parts, then thread 0 sums topk experts.
                     if constexpr (KS > 1) {
                       if (part == 0) {
                         esimd::simd<float, 16> ek = acc * wt;
#pragma unroll
                         for (int p = 1; p < KS; ++p) {
                           ek += esimd::slm_block_load<float, 16>(static_cast<uint32_t>((k * KS + p) * 16 * sizeof(float)));
                         }
                         esimd::slm_block_store<float, 16>(static_cast<uint32_t>(k * KS * 16 * sizeof(float)), ek);
                       }
                       esimd::barrier();
                     }
                     if (lid == 0) {
                       esimd::simd<float, 16> sum(0.0f);
                       for (int j = 0; j < topk; ++j) {
                         sum += esimd::slm_block_load<float, 16>(static_cast<uint32_t>(j * KS * 16 * sizeof(float)));
                       }
                       sum.copy_to(z_part + static_cast<size_t>(r) * latent + t * 16);
                     }
                   });
  });
}

}  // namespace

sycl::event moe_mxfp4_w1_act(sycl::queue &q, int rows, int topk, int inter_local, int latent, float clamp_scale,
                             const bf16 *z_in, const int32_t *topk_ids,
                             const uint8_t *const *w1_data_ptrs, const uint8_t *const *w1_scale_ptrs,
                             bf16 *h_out, const MoeTileScratch *ts, int num_experts) {
  const int n_tiles = inter_local / 16;  // 128
  const int k_blks = latent / 32;        // 24

  // Grouped-expert M=8 XMX DPAS prefill path: reads each active expert tile ONCE per <= 8 tokens.
  if (ts != nullptr && rows > 8) {
    const int max_tiles = std::min(num_experts, rows * topk) + (rows * topk) / 8;
    constexpr int kWg = 16;
    const int32_t *num_tiles = ts->num_tiles;
    const int32_t *tile_exp = ts->tile_exp;
    const int32_t *tile_cnt = ts->tile_cnt;
    const int32_t *tile_r = ts->tile_r;
    const int32_t *tile_k = ts->tile_k;

    return q.submit([&](sycl::handler &h) {
      h.parallel_for(
          sycl::nd_range<2>(sycl::range<2>(static_cast<size_t>(max_tiles), static_cast<size_t>(n_tiles)),
                            sycl::range<2>(1, kWg)),
          [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
            const int tid = static_cast<int>(it.get_group(0));
            if (tid >= *num_tiles) return;
            const int t = static_cast<int>(it.get_global_id(1));
            const int e = tile_exp[tid];
            const int cnt = tile_cnt[tid];

            int r_idx[8];
            int k_idx[8];
#pragma unroll
            for (int m = 0; m < 8; ++m) {
              const int mm = m < cnt ? m : (cnt - 1);
              r_idx[m] = tile_r[tid * 8 + mm];
              k_idx[m] = tile_k[tid * 8 + mm];
            }

            const uint8_t *wd = w1_data_ptrs[e] + static_cast<size_t>(t) * k_blks * 256;
            const uint8_t *ws = w1_scale_ptrs[e] + static_cast<size_t>(t) * k_blks * 16;

            esimd::simd<float, 8 * 16> acc(0.0f);
            for (int blk = 0; blk < k_blks; ++blk) {
              if (blk + 1 < k_blks) {
                esimd::prefetch<uint32_t, 64>(
                    reinterpret_cast<const uint32_t *>(wd + static_cast<size_t>(blk + 1) * 256), kPastL2);
              }
              esimd::simd<uint8_t, 256> raw =
                  esimd::block_load<uint8_t, 256>(wd + static_cast<size_t>(blk) * 256, kPastL2);

              esimd::simd<bf16, 8 * 16> a0, a1;
#pragma unroll
              for (int m = 0; m < 8; ++m) {
                esimd::simd<bf16, 32> x32 =
                    esimd::block_load<bf16, 32>(z_in + static_cast<size_t>(r_idx[m]) * latent + blk * 32);
                a0.select<16, 1>(m * 16) = x32.select<16, 1>(0);
                a1.select<16, 1>(m * 16) = x32.select<16, 1>(16);
              }

              esimd::simd<float, 8 * 16> blk_acc(0.0f);
              blk_acc = xmx::dpas<8, 8, float, float, bf16, bf16>(blk_acc, mxfp4_vnni_call(raw.select<128, 1>(0).read()), a0);
              blk_acc = xmx::dpas<8, 8, float, float, bf16, bf16>(blk_acc, mxfp4_vnni_call(raw.select<128, 1>(128).read()), a1);
              const esimd::simd<float, 16> sv = e8m0_scales16(ws + static_cast<size_t>(blk) * 16);
#pragma unroll
              for (int m = 0; m < 8; ++m) {
                acc.select<16, 1>(m * 16) += blk_acc.select<16, 1>(m * 16) * sv;
              }
            }

            for (int m = 0; m < cnt; ++m) {
              const esimd::simd<bf16, 16> out16 =
                  esimd_clamped_relu2_v16(acc.select<16, 1>(m * 16).read(), clamp_scale);
              const size_t out_off = (static_cast<size_t>(r_idx[m]) * topk + k_idx[m]) * inter_local + t * 16;
              out16.copy_to(h_out + out_off);
            }
          });
    });
  }

  // Decode M=1 XMX DPAS: KS=1 (zero SLM/barriers, 80 WGs x 16 threads at BS=1 = 0.68 ms; beats KS=2!).
  return launch_w1_decode_dpas<1>(q, rows, topk, inter_local, latent, clamp_scale, z_in, topk_ids,
                                  w1_data_ptrs, w1_scale_ptrs, h_out);
}

sycl::event moe_mxfp4_w2_accum(sycl::queue &q, int rows, int topk, int inter_local, int latent,
                               const bf16 *h_in, const int32_t *topk_ids, const float *topk_weights,
                               const uint8_t *const *w2_data_ptrs, const uint8_t *const *w2_scale_ptrs,
                               float *z_part, const MoeTileScratch *ts, int num_experts) {
  const int n_tiles = latent / 16;      // 48
  const int k_blks = inter_local / 32;  // 64

  // Grouped-expert M=8 XMX DPAS prefill path + deterministic k-order reduction.
  if (ts != nullptr && rows > 8) {
    const int max_tiles = std::min(num_experts, rows * topk) + (rows * topk) / 8;
    constexpr int kWg = 16;
    const int32_t *num_tiles = ts->num_tiles;
    const int32_t *tile_exp = ts->tile_exp;
    const int32_t *tile_cnt = ts->tile_cnt;
    const int32_t *tile_r = ts->tile_r;
    const int32_t *tile_k = ts->tile_k;
    float *z_exp = ts->z_exp;

    const auto experts = q.submit([&](sycl::handler &h) {
      h.parallel_for(
          sycl::nd_range<2>(sycl::range<2>(static_cast<size_t>(max_tiles), static_cast<size_t>(n_tiles)),
                            sycl::range<2>(1, kWg)),
          [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
            const int tid = static_cast<int>(it.get_group(0));
            if (tid >= *num_tiles) return;
            const int t = static_cast<int>(it.get_global_id(1));
            const int e = tile_exp[tid];
            const int cnt = tile_cnt[tid];

            size_t rk_idx[8];
            float wt_arr[8];
#pragma unroll
            for (int m = 0; m < 8; ++m) {
              const int mm = m < cnt ? m : (cnt - 1);
              const size_t rk = static_cast<size_t>(tile_r[tid * 8 + mm]) * topk + tile_k[tid * 8 + mm];
              rk_idx[m] = rk;
              wt_arr[m] = topk_weights[rk];
            }

            const uint8_t *wd = w2_data_ptrs[e] + static_cast<size_t>(t) * k_blks * 256;
            const uint8_t *ws = w2_scale_ptrs[e] + static_cast<size_t>(t) * k_blks * 16;

            esimd::simd<float, 8 * 16> acc(0.0f);
            for (int blk = 0; blk < k_blks; ++blk) {
              if (blk + 1 < k_blks) {
                esimd::prefetch<uint32_t, 64>(
                    reinterpret_cast<const uint32_t *>(wd + static_cast<size_t>(blk + 1) * 256), kPastL2);
              }
              esimd::simd<uint8_t, 256> raw =
                  esimd::block_load<uint8_t, 256>(wd + static_cast<size_t>(blk) * 256, kPastL2);

              esimd::simd<bf16, 8 * 16> a0, a1;
#pragma unroll
              for (int m = 0; m < 8; ++m) {
                esimd::simd<bf16, 32> h32 =
                    esimd::block_load<bf16, 32>(h_in + rk_idx[m] * inter_local + blk * 32);
                a0.select<16, 1>(m * 16) = h32.select<16, 1>(0);
                a1.select<16, 1>(m * 16) = h32.select<16, 1>(16);
              }

              esimd::simd<float, 8 * 16> blk_acc(0.0f);
              blk_acc = xmx::dpas<8, 8, float, float, bf16, bf16>(blk_acc, mxfp4_vnni_call(raw.select<128, 1>(0).read()), a0);
              blk_acc = xmx::dpas<8, 8, float, float, bf16, bf16>(blk_acc, mxfp4_vnni_call(raw.select<128, 1>(128).read()), a1);
              const esimd::simd<float, 16> sv = e8m0_scales16(ws + static_cast<size_t>(blk) * 16);
#pragma unroll
              for (int m = 0; m < 8; ++m) {
                acc.select<16, 1>(m * 16) += blk_acc.select<16, 1>(m * 16) * sv;
              }
            }

            for (int m = 0; m < cnt; ++m) {
              const esimd::simd<float, 16> out16 = acc.select<16, 1>(m * 16).read() * wt_arr[m];
              out16.copy_to(z_exp + rk_idx[m] * latent + t * 16);
            }
          });
    });
    note(q, Stage::experts, experts);

    return q.parallel_for(sycl::range<2>(static_cast<size_t>(rows), static_cast<size_t>(latent)),
                          [=](sycl::id<2> idx) {
                            const int r = static_cast<int>(idx[0]);
                            const int d = static_cast<int>(idx[1]);
                            float sum = 0.0f;
                            const size_t base = static_cast<size_t>(r) * topk;
                            for (int k = 0; k < topk; ++k) {
                              sum += z_exp[(base + k) * latent + d];
                            }
                            z_part[static_cast<size_t>(r) * latent + d] = sum;
                          });
  }

  // Decode M=1 XMX DPAS with adaptive kSplit (1,920 hardware threads for BS=1, BS=2, BS=4!).
  if (rows == 1 && topk * 4 <= 64) {
    return launch_w2_decode_dpas<4>(q, rows, topk, inter_local, latent, h_in, topk_ids, topk_weights,
                                    w2_data_ptrs, w2_scale_ptrs, z_part);
  }
  if (rows <= 2 && topk * 2 <= 64) {
    return launch_w2_decode_dpas<2>(q, rows, topk, inter_local, latent, h_in, topk_ids, topk_weights,
                                    w2_data_ptrs, w2_scale_ptrs, z_part);
  }
  return launch_w2_decode_dpas<1>(q, rows, topk, inter_local, latent, h_in, topk_ids, topk_weights,
                                  w2_data_ptrs, w2_scale_ptrs, z_part);
}

}  // namespace xenithium::arch::nemochonk
