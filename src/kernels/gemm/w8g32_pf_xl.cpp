// The many-row bodies of the group-32 int8 GEMMs at 256 registers (the XL library), on bf16 and on int8 activations. An item
// holds four times the sums of launch_pf's and launch_pf_a8's (w8g32.cpp): each activation row is read once per 64 (bf16) or
// 128 (int8) columns, not once per 32.
#include "w8g32_body.hpp"
#include "xenithium/kernels/tile/dpas_int8.hpp"

namespace xenithium::kernels {

template <bool GLU>
class W8G32PfXl;
template <bool GLU>
class W8G32PfA8Xl;

namespace {

// Rows [m0, m0 + R) of output tiles [t0, t0 + NT) (GLU: gate tiles t0.., then the up tiles of the same columns) to the caller.
template <bool GLU, int R, int NT>
inline void store_rows(const Job &J, const float *tab, bf16 *hout, int out_tiles, int m0, int t0, esimd::simd<float, R * kW> (&acc)[NT]) SYCL_ESIMD_FUNCTION {
  constexpr int kOut = GLU ? NT / 2 : NT;
#pragma unroll
  for (int r = 0; r < R; ++r) {
    if (m0 + r >= J.m) return;
#pragma unroll
    for (int tt = 0; tt < kOut; ++tt) {
      if (t0 + tt >= out_tiles) continue;
      const esimd::simd<float, kW> v = acc[tt].template select<kW, 1>(r * kW);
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
}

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
      store_rows<GLU, kRows, kTiles>(J, tab, hout, out_tiles, m0, t0, acc);
    });
  });
}

// launch_pf_a8's arithmetic: per 128-k group and tile t = its four int32 sums x weight scales, acc = fma(t, activation scale,
// acc). A group's four activation operands stay in registers for all tiles of the item. Registers of 256 (modeled): acc 128,
// activations 32, t 16, sum 8, weight operand 8, scales 4 = 196.
template <bool GLU>
sycl::event launch_a8(sycl::queue &q, const Job &job, const PfA8 &a8, const float *tab, bf16 *hout) {
  constexpr int R = 16, NT = 8, WG = 16, kAcc = R * kW, kOps = kGroup / kI8G32, kOut = GLU ? NT / 2 : NT;
  const Job J = job;
  const int8_t *aq = a8.q;
  const float *as = a8.s;
  const int k = J.full * kGroup, lds = a8.row ? 0 : pf_a8_ld(J.m), out_tiles = GLU ? J.tiles / 2 : J.tiles;
  const int rbs = (J.m + WG * R - 1) / (WG * R), cbs = (out_tiles + kOut - 1) / kOut;
  return q.submit([&](sycl::handler &hd) {
    hd.parallel_for<W8G32PfA8Xl<GLU>>(sycl::nd_range<1>(static_cast<size_t>(rbs) * cbs * WG, WG), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
      esimd::slm_init<2 * NT * kOps * kPair>();
      const int gid = static_cast<int>(it.get_group(0)), lid = static_cast<int>(it.get_local_id(0));
      const int m0 = (gid % rbs * WG + lid) * R, t0 = gid / rbs * kOut;
      const unsigned aw = static_cast<unsigned>(k - 1), ah = static_cast<unsigned>(J.m - 1);
      const auto tile = [&](int tt) SYCL_ESIMD_FUNCTION {  // the matrix tile of the item's tile tt, or -1 past the matrix
        const int t = t0 + tt % kOut;
        return t >= out_tiles ? -1 : tt < kOut ? t : t + out_tiles;
      };
      esimd::simd<float, kAcc> acc[NT];
#pragma unroll
      for (int tt = 0; tt < NT; ++tt) acc[tt] = 0.f;
      for (int g = 0; g < J.full; ++g) {
        const uint32_t buf = static_cast<uint32_t>((g & 1) * NT * kOps * kPair);
#pragma unroll  // IGC 2026.2 crashes on the rolled loop in the GLU form
        for (int i = 0; i < NT * kOps / WG; ++i) {
          const int u = lid + i * WG, t = tile(u / kOps);
          if (t >= 0) esimd::slm_block_store<int8_t, kPair>(buf + static_cast<uint32_t>(u * kPair), s8_operand(load_codes(J, code_at(J, g, t, u % kOps))));
        }
        esimd::barrier();
        if (m0 >= J.m) continue;
        esimd::simd<uint32_t, R * 8> a[kOps];
#pragma unroll
        for (int i = 0; i < kOps; ++i) a[i] = esimd::load_2d<uint32_t, 8, R>(reinterpret_cast<const uint32_t *>(aq), aw, ah, aw, (g * kGroup + i * kI8G32) / 4, m0);
        const esimd::simd<float, R> sa = esimd::block_load<float, R>(as + static_cast<size_t>(g) * lds + m0);
#pragma unroll
        for (int tt = 0; tt < NT; ++tt) {
          const int mt = tile(tt);
          if (mt < 0) continue;
          const esimd::simd<bf16, kOps * kW> s16 = esimd::block_load<bf16, kOps * kW>(J.scale + code_at(J, g, mt, 0) / kI8G32);
          esimd::simd<float, kOps * kW> s = s16;
          esimd::simd<float, kW> off(0.f);
#pragma unroll
          for (int i = 0; i < kOps; ++i) off += s.template select<kW, 1>(i * kW);
          off *= -kMagic;
          esimd::simd<float, kAcc> t;
#pragma unroll
          for (int r = 0; r < R; ++r) t.template select<kW, 1>(r * kW) = off;
#pragma unroll
          for (int i = 0; i < kOps; ++i) {
            const esimd::simd<int8_t, kPair> b = esimd::slm_block_load<int8_t, kPair>(buf + static_cast<uint32_t>((tt * kOps + i) * kPair));
#pragma unroll
            for (int c = 0; c < R / 8; ++c) {
              esimd::simd<int32_t, 8 * kW> sum(kMagicBits);
              sum = dpas::accumulate<8>(sum, b, a[i].template bit_cast_view<int8_t>().template select<8 * kI8G32, 1>(c * 8 * kI8G32).read());
              fold<8>(t, c * 8 * kW, sum.template bit_cast_view<float>().read(), s.template select<kW, 1>(i * kW).read());
            }
          }
#pragma unroll
          for (int r = 0; r < R; ++r) {
            const esimd::simd<float, kW> x = t.template select<kW, 1>(r * kW), y = acc[tt].template select<kW, 1>(r * kW), sr(static_cast<float>(sa[r]));
            acc[tt].template select<kW, 1>(r * kW) = xesimd::fma(x, sr, y);
          }
        }
      }
      if (m0 < J.m) store_rows<GLU, R, NT>(J, tab, hout, out_tiles, m0, t0, acc);
    });
  });
}

Job job_out(const DenseWeights &w, const bf16 *a, int lda, int m, const PfOut &out, bool glu) {
  Job J = job_of(w, a, lda, m);
  J.f32 = out.f32;
  J.b16 = out.b16;
  J.ld = out.ld > 0 ? out.ld : glu ? w.n / 2 : w.n;
  return J;
}

}  // namespace

sycl::event w8g32_pf_xl(sycl::queue &q, int m, const DenseWeights &w, const bf16 *a, int lda, const PfOut &out, const float *tab, bf16 *h) {
  const Job J = job_out(w, a, lda, m, out, h != nullptr);
  if (J.tail > 0 || !J.a2d) throw std::invalid_argument("w8g32_pf_xl: whole 128-k groups, rows for 2D loads");
  return h ? launch<true>(q, J, tab, h) : launch<false>(q, J, nullptr, nullptr);
}

sycl::event w8g32_pf_a8_xl(sycl::queue &q, int m, const DenseWeights &w, const PfA8 &a8, const PfOut &out, const float *tab, bf16 *h) {
  const Job J = job_out(w, nullptr, w.k, m, out, h != nullptr);
  if (J.tail > 0 || reinterpret_cast<uintptr_t>(a8.q) % 64) throw std::invalid_argument("w8g32_pf_a8_xl: whole 128-k groups, codes for 2D loads");
  return h ? launch_a8<true>(q, J, a8, tab, h) : launch_a8<false>(q, J, a8, nullptr, nullptr);
}

}  // namespace xenithium::kernels
