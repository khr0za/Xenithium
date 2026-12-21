#include "xenithium/kernels/embed/engram.hpp"

#include <cmath>
#include <functional>
#include <stdexcept>

#include <sycl/ext/intel/esimd.hpp>

#include "xenithium/kernels/rows.hpp"

namespace xenithium::kernels {
namespace {

namespace esimd = sycl::ext::intel::esimd;

constexpr int kMaxPer = 16;  // H / items held in registers
constexpr int kEsimdChunk = 64;
constexpr int kEsimdMaxChunks16 = 5;  // 16 threads x 5 x 64 = 5120 (DeepSeek-V4.1)
constexpr int kEsimdMaxChunks8 = 10;  // 8 threads x 10 x 64 = 5120

// Items of the work-group (one per (row, stream)): H / 4 when it fits, else the widest split that does.
int gate_items(int H) {
  for (const int per : {4, 5, 2, 8, 10, 16, 1}) {
    const int items = H / per;
    if (H % per == 0 && items <= 1024 && items % 16 == 0) return items;
  }
  return 0;
}

class EngramGate;
template <int WG, int MAX_CH>
class EngramGateEsimdK;

// Single-pass vectorized ESIMD Engram gate-and-add: computes sk, sx, and raw dot = sum(x * k * gate) in one
// pass with one SLM barrier, exploiting rx * rk constancy across the stream, keeping x in GRFs for the store.
template <int WG, int MAX_CH>
sycl::event gate_esimd(sycl::queue &q, int rows, int S, int H, int C, int KV, float eps, float inv_sqrt_h,
                       const float *kv, const float *gate, engram_bf16 *res) {
  const int nchunks = H / (WG * kEsimdChunk);
  return q.submit([&](sycl::handler &h) {
    h.parallel_for<EngramGateEsimdK<WG, MAX_CH>>(
        sycl::nd_range<1>(static_cast<size_t>(rows) * S * WG, WG), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
          esimd::slm_init<WG * 4 * sizeof(float)>();
          const int g = static_cast<int>(it.get_group(0));
          const int row = g / S, st = g % S;
          const int lid = static_cast<int>(it.get_local_id(0));
          const float *krow = kv + static_cast<size_t>(row) * KV + static_cast<size_t>(st) * H;
          const float *vrow = kv + static_cast<size_t>(row) * KV + C;
          const float *grow = gate + static_cast<size_t>(st) * H;
          engram_bf16 *xrow = res + static_cast<size_t>(row) * C + static_cast<size_t>(st) * H;

          esimd::simd<float, kEsimdChunk> xx[MAX_CH];
          esimd::simd<float, kEsimdChunk> sk_v(0.f), sx_v(0.f), sd_v(0.f);
          for (int c = 0; c < nchunks; ++c) {
            const int off = (c * WG + lid) * kEsimdChunk;
            const esimd::simd<float, kEsimdChunk> kk = esimd::block_load<float, kEsimdChunk>(krow + off);
            const esimd::simd<float, kEsimdChunk> xv = esimd::block_load<engram_bf16, kEsimdChunk>(xrow + off);
            const esimd::simd<float, kEsimdChunk> gg = esimd::block_load<float, kEsimdChunk>(grow + off);
            xx[c] = xv;
            sk_v += kk * kk;
            sx_v += xv * xv;
            sd_v += (xv * kk) * gg;
          }
          esimd::simd<float, 4> part(0.f);
          part[0] = esimd::reduce<float>(sk_v, std::plus<>());
          part[1] = esimd::reduce<float>(sx_v, std::plus<>());
          part[2] = esimd::reduce<float>(sd_v, std::plus<>());
          esimd::slm_block_store<float, 4>(static_cast<uint32_t>(lid * 4 * sizeof(float)), part);
          esimd::barrier();

          esimd::simd<float, 4> tot = esimd::slm_block_load<float, 4>(0u);
#pragma unroll
          for (int i = 1; i < WG; ++i) tot += esimd::slm_block_load<float, 4>(static_cast<uint32_t>(i * 4 * sizeof(float)));
          const float rk = esimd::div_ieee(esimd::simd<float, 1>(1.f),
                                           esimd::sqrt_ieee(esimd::simd<float, 1>(tot[0] / static_cast<float>(H) + eps)))[0];
          const float rx = esimd::div_ieee(esimd::simd<float, 1>(1.f),
                                           esimd::sqrt_ieee(esimd::simd<float, 1>(tot[1] / static_cast<float>(H) + eps)))[0];
          const float dot = (tot[2] * (rx * rk)) * inv_sqrt_h;
          const float abs_dot = dot < 0.f ? -dot : dot;
          const float mag = esimd::sqrt_ieee(esimd::simd<float, 1>(abs_dot > 1e-6f ? abs_dot : 1e-6f))[0];
          const float gt = esimd::div_ieee(esimd::simd<float, 1>(1.f),
                                           esimd::simd<float, 1>(1.f) + esimd::exp(esimd::simd<float, 1>(dot < 0.f ? mag : -mag)))[0];

          for (int c = 0; c < nchunks; ++c) {
            const int off = (c * WG + lid) * kEsimdChunk;
            const esimd::simd<float, kEsimdChunk> vv = esimd::block_load<float, kEsimdChunk>(vrow + off);
            esimd::block_store<engram_bf16, kEsimdChunk>(xrow + off, esimd::simd<engram_bf16, kEsimdChunk>(xx[c] + vv * gt));
          }
        });
  });
}

}  // namespace

EngramEvents engram_add(sycl::queue &q, const EngramShape &s, int rows, const engram_bf16 *emb_host, const EngramWeights &w,
                        const EngramScratch &sc, engram_bf16 *res, int kv_ks) {
  const int S = s.streams, H = s.hidden, C = s.width(), KV = s.kv_n();
  if (rows < 1 || rows > kMaxRows) throw std::invalid_argument("engram_add: rows must be 1..kMaxRows");
  const int items = gate_items(H);
  if (!items) throw std::invalid_argument("engram_add: no work-group shape for this hidden size");
  if (!w.kv.valid() || w.kv.n != KV || w.kv.k != s.emb || !w.gate) throw std::invalid_argument("engram_add: weights do not match the shape");
  EngramEvents ev;
  if (emb_host) ev.up = q.memcpy(sc.emb, emb_host, static_cast<size_t>(rows) * s.emb * sizeof(engram_bf16));
  DenseWeights kv_w = w.kv;
  if (rows > 1 && rows <= 8) kv_w.l2 = DenseL2::stream;
  ev.kv = dense_gemm(q, rows, sc.emb, kv_w, sc.kv, kv_ks);
  const float eps = s.eps, inv_sqrt_h = 1.f / sycl::sqrt(static_cast<float>(H));
  const float *kv = sc.kv, *gate = w.gate;
  if (rows > 1 && H <= kEsimdMaxChunks16 * 16 * kEsimdChunk && (H % (16 * kEsimdChunk)) == 0) {
    ev.gate = gate_esimd<16, kEsimdMaxChunks16>(q, rows, S, H, C, KV, eps, inv_sqrt_h, kv, gate, res);
    return ev;
  }
  if (rows > 1 && H <= kEsimdMaxChunks8 * 8 * kEsimdChunk && (H % (8 * kEsimdChunk)) == 0) {
    ev.gate = gate_esimd<8, kEsimdMaxChunks8>(q, rows, S, H, C, KV, eps, inv_sqrt_h, kv, gate, res);
    return ev;
  }
  ev.gate = q.parallel_for<EngramGate>(sycl::nd_range<1>(static_cast<size_t>(rows) * S * items, items), [=](sycl::nd_item<1> it) {
    const int g = static_cast<int>(it.get_group(0)), row = g / S, st = g % S, lid = static_cast<int>(it.get_local_id(0));
    const int per = H / items;
    const float *krow = kv + static_cast<size_t>(row) * KV + static_cast<size_t>(st) * H;
    const float *vrow = kv + static_cast<size_t>(row) * KV + C;
    const float *grow = gate + static_cast<size_t>(st) * H;
    engram_bf16 *xrow = res + static_cast<size_t>(row) * C + static_cast<size_t>(st) * H;
    float kk[kMaxPer], xx[kMaxPer];
    float sk = 0.f, sx = 0.f;
#pragma unroll
    for (int j = 0; j < kMaxPer; ++j)
      if (j < per) {
        const int i = lid + j * items;
        kk[j] = krow[i];
        xx[j] = static_cast<float>(xrow[i]);
        sk += kk[j] * kk[j];
        sx += xx[j] * xx[j];
      }
    sk = sycl::reduce_over_group(it.get_group(), sk, sycl::plus<float>());
    sx = sycl::reduce_over_group(it.get_group(), sx, sycl::plus<float>());
    const float rk = sycl::rsqrt(sk / static_cast<float>(H) + eps), rx = sycl::rsqrt(sx / static_cast<float>(H) + eps);
    float dot = 0.f;
#pragma unroll
    for (int j = 0; j < kMaxPer; ++j)
      if (j < per) dot += (xx[j] * rx) * (kk[j] * rk) * grow[lid + j * items];
    dot = sycl::reduce_over_group(it.get_group(), dot, sycl::plus<float>()) * inv_sqrt_h;
    const float mag = sycl::sqrt(sycl::fmax(sycl::fabs(dot), 1e-6f));
    const float gt = 1.f / (1.f + sycl::exp(dot < 0.f ? mag : -mag));
#pragma unroll
    for (int j = 0; j < kMaxPer; ++j)
      if (j < per) {
        const int i = lid + j * items;
        xrow[i] = engram_bf16(xx[j] + vrow[i] * gt);
      }
  });
  return ev;
}

}  // namespace xenithium::kernels
