// The many-row bodies of the NVFP4 GEMMs at 256 registers (the XL library), on bf16 and on int8 activations.
#include "nvfp4_body.hpp"

namespace xenithium::kernels {

template <bool GLU>
class Nvfp4PfXl;

namespace {

// Per item: rows, tiles; items per work-group (they share the tiles' expanded weights). As w8g32_pf_xl.cpp's; not measured yet
// for these weights, whose expansion costs more than the int8 widening: more rows per work-group spread it wider.
constexpr int kRows = 32, kTiles = 4, kItems = 8;
constexpr int kBlockRows = kItems * kRows;
constexpr int kSuperRows = 512;  // rows whose activations stay in L2 while every column runs over them

// Per 128-k group the work-group expands its tiles' calls into one of two SLM buffers, meets at one barrier, and continues the
// rows' DPAS chains, as launch_pf. GLU: tiles 0, 1 are gate, 2, 3 the up tiles of the same columns. Registers of 256
// (modeled): acc 128, A 32 + 32 (loaded, shifted), operands 16 = 208.
template <bool GLU>
sycl::event launch(sycl::queue &q, const Fp4Job &job, const float *tab, bf16 *hout) {
  constexpr int kAcc = kRows * kW, kCallBytes = kCall * 2, kOut = GLU ? kTiles / 2 : kTiles;
  const Fp4Job J = job;
  const int out_tiles = GLU ? J.tiles / 2 : J.tiles;
  const int rbs = (J.m + kBlockRows - 1) / kBlockRows, cbs = (out_tiles + kOut - 1) / kOut;
  constexpr int kPer = kSuperRows / kBlockRows;
  return q.submit([&](sycl::handler &hd) {
    hd.parallel_for<Nvfp4PfXl<GLU>>(sycl::nd_range<1>(static_cast<size_t>(rbs) * cbs * kItems, kItems), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
      esimd::slm_init<2 * kTiles * kFp4Calls * kCallBytes>();
      const int gid = static_cast<int>(it.get_group(0)), lid = static_cast<int>(it.get_local_id(0));
      const int super = gid / (kPer * cbs), rest = gid - super * kPer * cbs, live = std::min(kPer, rbs - super * kPer);
      const int m0 = ((super * kPer + rest % live) * kItems + lid) * kRows, t0 = rest / live * kOut;
      const unsigned pitch = static_cast<unsigned>(J.lda * 2 - 1), last = static_cast<unsigned>(J.m - 1);
      // the matrix tile of the item's tile tt, or -1 past the matrix
      const auto tile = [&](int tt) SYCL_ESIMD_FUNCTION {
        const int t = t0 + tt % kOut;
        return t >= out_tiles ? -1 : tt < kOut ? t : t + out_tiles;
      };
      esimd::simd<float, kAcc> acc[kTiles];
#pragma unroll
      for (int tt = 0; tt < kTiles; ++tt) acc[tt] = 0.f;
      for (int g = 0; g < J.full; ++g) {
        const uint32_t buf = static_cast<uint32_t>((g & 1) * kTiles * kFp4Calls * kCallBytes);
        for (int u = lid; u < kTiles * kFp4Calls; u += kItems) {
          const int t = tile(u / kFp4Calls), j = u % kFp4Calls;
          if (t < 0) continue;
          const esimd::simd<bf16, kCall> b = fp4t::expand_call(load_fp4<kFp4CallBytes>(J, codes_at(J, g, t, j)), fp4t::call_scales<kW>(load_fp4<kW>(J, scales_at(J, g, t, j))));
          esimd::slm_block_store<bf16, kCall>(buf + static_cast<uint32_t>(u * kCallBytes), b);
        }
        esimd::barrier();
        if (m0 >= J.m) continue;
        for (int i = 0; i < kFp4Calls / 2; ++i) {
          esimd::simd<uint16_t, 2 * kRows * kKCall> raw = esimd::load_2d<uint16_t, kKCall, kRows, 2>(reinterpret_cast<const uint16_t *>(J.a), pitch, last, pitch,
                                                                                                  g * kGroup + 2 * i * kKCall, m0);
          esimd::simd<bf16, 2 * kRows * kKCall> a = fp4t::shift_a<2 * kRows * kKCall>(raw.template bit_cast_view<bf16>().read());
#pragma unroll
          for (int tt = 0; tt < kTiles; ++tt) {
            if (tile(tt) < 0) continue;
            const uint32_t ops = buf + static_cast<uint32_t>((tt * kFp4Calls + i * 2) * kCallBytes);
            const esimd::simd<bf16, kCall> b0 = esimd::slm_block_load<bf16, kCall>(ops), b1 = esimd::slm_block_load<bf16, kCall>(ops + kCallBytes);
#pragma unroll
            for (int c = 0; c < kRows / 8; ++c) {
              esimd::simd<float, 8 * kW> sum = acc[tt].template select<8 * kW, 1>(c * 8 * kW).read();
              sum = xmx::dpas<8, 8, float, float, bf16, bf16>(sum, b0, a.template select<8 * kKCall, 1>(c * 8 * kKCall).read());
              sum = xmx::dpas<8, 8, float, float, bf16, bf16>(sum, b1, a.template select<8 * kKCall, 1>((kRows + c * 8) * kKCall).read());
              acc[tt].template select<8 * kW, 1>(c * 8 * kW) = sum;
            }
          }
        }
      }
      store_rows<GLU, kRows, kTiles>(J, tab, hout, out_tiles, m0, t0, acc);
    });
  });
}

Fp4Job job_out(const DenseWeights &w, const bf16 *a, int lda, int m, const PfOut &out, bool glu, bool a8) {
  Fp4Job J = fp4_job_of(w, a, lda, m, a8);
  J.f32 = out.f32;
  J.b16 = out.b16;
  J.ld = out.ld > 0 ? out.ld : glu ? w.n / 2 : w.n;
  return J;
}

}  // namespace

sycl::event nvfp4_pf_xl(sycl::queue &q, int m, const DenseWeights &w, const bf16 *a, int lda, const PfOut &out, const float *tab, bf16 *h) {
  const Fp4Job J = job_out(w, a, lda, m, out, h != nullptr, false);
  if (!J.a2d) throw std::invalid_argument("nvfp4_pf_xl: rows for 2D loads");
  return h ? launch<true>(q, J, tab, h) : launch<false>(q, J, nullptr, nullptr);
}

sycl::event nvfp4_pf_a8_xl(sycl::queue &q, int m, const DenseWeights &w, const PfA8 &a8, const PfOut &out, const float *tab, bf16 *h) {
  const Fp4Job J = job_out(w, nullptr, w.k, m, out, h != nullptr, true);
  if (reinterpret_cast<uintptr_t>(a8.q) % 64) throw std::invalid_argument("nvfp4_pf_a8_xl: codes for 2D loads");
  return h ? launch_a8<Fp4Src, true>(q, J, a8, tab, h) : launch_a8<Fp4Src, false>(q, J, a8, nullptr, nullptr);
}

}  // namespace xenithium::kernels
