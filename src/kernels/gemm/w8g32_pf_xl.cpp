// The many-row body of the group-32 int8 GEMMs at 256 registers (the XL library). An item holds twice the rows and twice the
// tiles of launch_pf's (w8g32.cpp), so each activation row is read once per 64 columns, not once per 32, and a widened
// weight operand feeds four DPAS chains, not two.
#include "w8g32_body.hpp"

namespace xenithium::kernels {

template <bool GLU>
class W8G32PfXl;

namespace {

constexpr int kRows = 32, kTiles = 4, kItems = 8;  // per item: rows, tiles; items per work-group (they share the tiles' weights)
constexpr int kBlockRows = kItems * kRows;
constexpr int kSuperRows = 512;  // rows whose activations stay in L2 while every column runs over them

// Per 128-k group the work-group widens its tiles' codes into one of two SLM buffers, meets at one barrier, and runs the rows:
// per 32 k and tile, sum = two chained DPAS calls, acc = fma(sum, scale, acc), as launch_pf. GLU: tiles 0, 1 are gate, 2, 3 the
// up tiles of the same columns. Registers of 256 (modeled): acc 128, A 32, operands 16, sum 8, scales 2 = 186.
template <bool GLU>
sycl::event launch(sycl::queue &q, const Job &job, const float *tab, bf16 *hout) {
  constexpr int kAcc = kRows * kW, kCallBytes = kCall * 2, kOut = GLU ? kTiles / 2 : kTiles;
  const Job J = job;
  const int out_tiles = GLU ? J.tiles / 2 : J.tiles;
  const int rbs = (J.m + kBlockRows - 1) / kBlockRows, cbs = (out_tiles + kOut - 1) / kOut;
  constexpr int kPer = kSuperRows / kBlockRows;
  return q.submit([&](sycl::handler &hd) {
    hd.parallel_for<W8G32PfXl<GLU>>(sycl::nd_range<1>(static_cast<size_t>(rbs) * cbs * kItems, kItems), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
      esimd::slm_init<2 * kTiles * kDenseCalls * kCallBytes>();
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
        const uint32_t buf = static_cast<uint32_t>((g & 1) * kTiles * kDenseCalls * kCallBytes);
        for (int u = lid; u < kTiles * kDenseCalls; u += kItems) {
          const int t = tile(u / kDenseCalls), j = u % kDenseCalls;
          if (t < 0) continue;
          esimd::slm_block_store<bf16, kCall>(buf + static_cast<uint32_t>(u * kCallBytes),
                                              widen(esimd::block_load<int8_t, kCall>(J.w + code_at(J, g, t, j / 2) + (j & 1) * kCall)));
        }
        esimd::barrier();
        if (m0 >= J.m) continue;
        for (int i = 0; i < kGroup / kI8G32; ++i) {
          esimd::simd<uint16_t, 2 * kRows * kKCall> raw = esimd::load_2d<uint16_t, kKCall, kRows, 2>(reinterpret_cast<const uint16_t *>(J.a), pitch, last, pitch,
                                                                                                  g * kGroup + i * kI8G32, m0);
          auto a = raw.template bit_cast_view<bf16>();
#pragma unroll
          for (int tt = 0; tt < kTiles; ++tt) {
            const int t = tile(tt);
            if (t < 0) continue;
            const uint32_t ops = buf + static_cast<uint32_t>((tt * kDenseCalls + i * 2) * kCallBytes);
            const esimd::simd<bf16, kW> s16 = esimd::block_load<bf16, kW>(J.scale + code_at(J, g, t, i) / kI8G32);
            const esimd::simd<float, kW> s = s16;
            const esimd::simd<bf16, kCall> b0 = esimd::slm_block_load<bf16, kCall>(ops), b1 = esimd::slm_block_load<bf16, kCall>(ops + kCallBytes);
#pragma unroll
            for (int c = 0; c < kRows / 8; ++c) {
              esimd::simd<float, 8 * kW> sum(0.f);
              sum = xmx::dpas<8, 8, float, float, bf16, bf16>(sum, b0, a.template select<8 * kKCall, 1>(c * 8 * kKCall).read());
              sum = xmx::dpas<8, 8, float, float, bf16, bf16>(sum, b1, a.template select<8 * kKCall, 1>((kRows + c * 8) * kKCall).read());
              fold<8>(acc[tt], c * 8 * kW, sum, s);
            }
          }
        }
      }
#pragma unroll
      for (int r = 0; r < kRows; ++r) {
        if (m0 + r >= J.m) return;
#pragma unroll
        for (int tt = 0; tt < kOut; ++tt) {
          if (t0 + tt >= out_tiles) continue;
          esimd::simd<float, kW> v = acc[tt].template select<kW, 1>(r * kW);
          if constexpr (GLU) {  // launch_glu's epilogue
            esimd::simd<bf16, kW> gb = v;
            const esimd::simd<float, kW> uv = acc[tt + kOut].template select<kW, 1>(r * kW);
            const esimd::simd<bf16, kW> ub = uv;
            const esimd::simd<float, kW> u = ub;
            const esimd::simd<uint32_t, kW> off = esimd::simd<uint32_t, kW>(gb.template bit_cast_view<uint16_t>().read()) * 4u;
            const esimd::simd<float, kW> sg = esimd::gather<float, kW>(tab, off);
            const esimd::simd<bf16, kW> hv = sg * u;
            hv.copy_to(hout + static_cast<size_t>(m0 + r) * J.ld + static_cast<size_t>(t0 + tt) * kW);
          } else {
            store_row(J, m0 + r, t0 + tt, v);
          }
        }
      }
    });
  });
}

}  // namespace

sycl::event w8g32_pf_xl(sycl::queue &q, int m, const DenseWeights &w, const bf16 *a, int lda, const PfOut &out, const float *tab, bf16 *h) {
  Job J = job_of(w, a, lda, m);
  if (J.tail > 0 || !J.a2d) throw std::invalid_argument("w8g32_pf_xl: whole 128-k groups, rows for 2D loads");
  J.f32 = out.f32;
  J.b16 = out.b16;
  J.ld = out.ld > 0 ? out.ld : h ? w.n / 2 : w.n;
  return h ? launch<true>(q, J, tab, h) : launch<false>(q, J, nullptr, nullptr);
}

}  // namespace xenithium::kernels
