// B-Line, built on Niluthon's Xenithium (Apache-2.0).
// 256-GRF (-doubleGRF) ESIMD XMX kernels for NemoChonk DSA prefill.
#include "xenithium/kernels/attention/nemo_dsa_xmx.hpp"

#include <sycl/ext/intel/esimd.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>

#include "attention/topk_wg.hpp"

namespace xenithium::kernels::nemo_dsa {
namespace {

namespace esimd = sycl::ext::intel::esimd;
namespace xmx = esimd::xmx;

constexpr int kDsaDim = 256;
constexpr int kIdxHeads = 4;
constexpr int kIdxDim = 128;
constexpr int kDsaTop = 2048;
constexpr int kDsaPartial = kDsaDim + 2;

template <class T, int N>
SYCL_ESIMD_FUNCTION inline esimd::simd<T, N> sld(uint32_t off) {
  constexpr int P = 256 / static_cast<int>(sizeof(T));
  if constexpr (N <= P) {
    return esimd::slm_block_load<T, N>(off);
  } else {
    esimd::simd<T, N> v;
#pragma unroll
    for (int k = 0; k < N / P; ++k)
      v.template select<P, 1>(k * P) = esimd::slm_block_load<T, P>(off + static_cast<uint32_t>(k * 256));
    return v;
  }
}

template <class T, int N>
SYCL_ESIMD_FUNCTION inline void sst(uint32_t off, esimd::simd<T, N> v) {
  constexpr int P = 256 / static_cast<int>(sizeof(T));
  if constexpr (N <= P) {
    esimd::slm_block_store<T, N>(off, v);
  } else {
#pragma unroll
    for (int k = 0; k < N / P; ++k)
      esimd::slm_block_store<T, P>(off + static_cast<uint32_t>(k * 256), v.template select<P, 1>(k * P));
  }
}

// Bit-exact vectorized match to tp_model.cpp fp8_e4m3_to_f32_dev
template <int N>
SYCL_ESIMD_FUNCTION inline esimd::simd<float, N> fp8_e4m3_to_f32_vec(esimd::simd<uint8_t, N> b) {
  esimd::simd<uint32_t, N> u(b);
  esimd::simd<uint32_t, N> sign = (u & 0x80u) << 24;
  esimd::simd<uint32_t, N> exp = (u >> 3) & 0x0Fu;
  esimd::simd<uint32_t, N> mant = u & 0x07u;
  esimd::simd<uint32_t, N> fbits = sign | ((exp + 120u) << 23) | (mant << 20);
  esimd::simd<float, N> res = fbits.template bit_cast_view<float>().read();
  esimd::simd<float, N> sub = esimd::simd<float, N>(mant) * (1.0f / 512.0f);
  esimd::simd<uint32_t, N> sub_bits = sub.template bit_cast_view<uint32_t>().read() | sign;
  res.merge(sub_bits.template bit_cast_view<float>().read(), exp == 0u);
  res.merge(esimd::simd<float, N>(0.0f), (exp == 15u) & (mant == 7u));
  return res;
}

template <bool Fp8> class NemoIdxXmxK;
class NemoSelectBmK;
template <int Kind> class NemoAttendXmxK;
template <int Kind> class NemoAttendRedK;

template <bool Fp8, class KeyT>
void launch_index_scores_xmx(sycl::queue &q, const float *query, const KeyT *keys, const float *weights,
                             uint32_t *ranks, uint32_t *block_max, int pos_imm, int rows, int stride, int bm_stride) {
  if (rows <= 0)
    return;
  constexpr int kQTile = 32;
  constexpr int kKBlock = 256;
  constexpr int kThreads = 8;
  const int max_tok = pos_imm + rows;
  const int n_qtiles = (rows + kQTile - 1) / kQTile;
  const int n_kblocks = (max_tok + kKBlock - 1) / kKBlock;
  const size_t n_wg = static_cast<size_t>(n_qtiles) * static_cast<size_t>(n_kblocks);

  q.parallel_for<NemoIdxXmxK<Fp8>>(
      sycl::nd_range<1>(n_wg * kThreads, kThreads), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
        // SLM: kSlmRaw = 16 keys x 128 bf16 (4096 B), kSlmVnni = 8 kb x 256 bf16 (4096 B)
        constexpr uint32_t kSlmRaw = 0;
        constexpr uint32_t kSlmVnni = 4096;
        esimd::slm_init<8192>();

        const int wg = static_cast<int>(it.get_group(0));
        const int tid = static_cast<int>(it.get_local_id(0));
        // L2 ordering: qtile INNER so concurrent WGs share the same 256-key block in L2
        const int kb_id = wg / n_qtiles;
        const int qt_id = wg % n_qtiles;
        const int r_tile0 = qt_id * kQTile;
        const int r_base = r_tile0 + tid * 4;
        const int t_blk = kb_id * kKBlock;
        const int qtile_end_r = (r_tile0 + kQTile < rows) ? (r_tile0 + kQTile) : rows;
        const int qtile_max_tok = pos_imm + qtile_end_r;

        // Early uniform exit if entire 256-key block is strictly causal-masked for all 32 query rows
        if (t_blk >= qtile_max_tok)
          return;

        // Load this thread's 4 query rows (16 vectors x 128 dims) once into hi/lo BF16 registers
        // (K_idx FP8 E4M3 is exact in BF16, so Q_hi + Q_lo gives FP32-grade scores and zero Top-2048 flips!)
        esimd::simd<bf16, 8 * 128> Q0h, Q0l, Q1h, Q1l;
        esimd::simd<float, 16> Wreg;
#pragma unroll
        for (int rr = 0; rr < 4; ++rr) {
          const int rc = (r_base + rr < rows) ? (r_base + rr) : (rows - 1);
          const float *wp = weights + static_cast<size_t>(rc) * kIdxHeads;
          Wreg.template select<4, 1>(rr * 4) = esimd::block_load<float, 4>(wp);
#pragma unroll
          for (int hh = 0; hh < kIdxHeads; ++hh) {
            const float *qp = query + (static_cast<size_t>(rc) * kIdxHeads + hh) * kIdxDim;
            esimd::simd<float, kIdxDim> qf = esimd::block_load<float, kIdxDim>(qp);
            esimd::simd<bf16, kIdxDim> qbh(qf);
            esimd::simd<bf16, kIdxDim> qbl(qf - esimd::simd<float, kIdxDim>(qbh));
#pragma unroll
            for (int kb = 0; kb < 8; ++kb) {
              if (rr < 2) {
                Q0h.template select<16, 1>(kb * 128 + (rr * kIdxHeads + hh) * 16) = qbh.template select<16, 1>(kb * 16);
                Q0l.template select<16, 1>(kb * 128 + (rr * kIdxHeads + hh) * 16) = qbl.template select<16, 1>(kb * 16);
              } else {
                Q1h.template select<16, 1>(kb * 128 + ((rr - 2) * kIdxHeads + hh) * 16) = qbh.template select<16, 1>(kb * 16);
                Q1l.template select<16, 1>(kb * 128 + ((rr - 2) * kIdxHeads + hh) * 16) = qbl.template select<16, 1>(kb * 16);
              }
            }
          }
        }

        esimd::simd<int32_t, 16> lane_i(0, 1);
        esimd::simd<uint32_t, 16> scatter_off(0u, 4u);

        for (int ks = 0; ks < 16; ++ks) {
          const int t0 = t_blk + ks * 16;
          if (t0 >= qtile_max_tok)
            break;  // uniform across all 8 threads (c691 safe)

          // Step 1: 8 threads load 16 keys (2 keys/thread), convert FP8/FP16 -> BF16, store to kSlmRaw
#pragma unroll
          for (int kk = 0; kk < 2; ++kk) {
            const int tk = t0 + tid * 2 + kk;
            esimd::simd<bf16, kIdxDim> kbv(bf16(0.f));
            if (tk < max_tok) {
              if constexpr (Fp8) {
                const auto raw = esimd::block_load<uint8_t, kIdxDim>(keys + static_cast<size_t>(tk) * kIdxDim);
                kbv = esimd::simd<bf16, kIdxDim>(fp8_e4m3_to_f32_vec<kIdxDim>(raw));
              } else {
                const auto raw = esimd::block_load<sycl::half, kIdxDim>(keys + static_cast<size_t>(tk) * kIdxDim);
                kbv = esimd::simd<bf16, kIdxDim>(esimd::simd<float, kIdxDim>(raw));
              }
            }
            sst<bf16, kIdxDim>(kSlmRaw + static_cast<uint32_t>((tid * 2 + kk) * kIdxDim * 2), kbv);
          }
          esimd::barrier();

          // Step 2: Thread tid transposes kb = tid (16 keys x 16 dims) into VNNI B-block [8 kp][16 keys] of u32
          {
            esimd::simd<uint32_t, 128> vnni;
#pragma unroll
            for (int n = 0; n < 16; ++n) {
              const auto row_u32 =
                  esimd::slm_block_load<uint32_t, 8>(kSlmRaw + static_cast<uint32_t>(n * 256 + tid * 32));
              vnni.template select<8, 16>(n) = row_u32;
            }
            sst<uint32_t, 128>(kSlmVnni + static_cast<uint32_t>(tid * 512), vnni);
          }
          esimd::barrier();

          // Step 3: XMX BF16 hi/lo DPAS (32 dpas<8,8> ops per thread -> FP32-grade indexer scores)
          esimd::simd<float, 128> acc0(0.f), acc1(0.f);
#pragma unroll
          for (int kb = 0; kb < 8; ++kb) {
            esimd::simd<bf16, 256> B = sld<bf16, 256>(kSlmVnni + static_cast<uint32_t>(kb * 512));
            acc0 = xmx::dpas<8, 8, float, float, bf16, bf16>(acc0, B, Q0h.template select<128, 1>(kb * 128).read());
            acc0 = xmx::dpas<8, 8, float, float, bf16, bf16>(acc0, B, Q0l.template select<128, 1>(kb * 128).read());
            acc1 = xmx::dpas<8, 8, float, float, bf16, bf16>(acc1, B, Q1h.template select<128, 1>(kb * 128).read());
            acc1 = xmx::dpas<8, 8, float, float, bf16, bf16>(acc1, B, Q1l.template select<128, 1>(kb * 128).read());
          }

          // Step 4: ReLU * weight reduction, sortable uint32 rank store, optional 16-key tile max
#pragma unroll
          for (int rr = 0; rr < 4; ++rr) {
            const int r = r_base + rr;
            if (r >= rows)
              continue;
            const int count = pos_imm + r + 1;
            if (t0 >= count)
              continue;
            const int base_off = (rr & 1) * 64;
            auto &A = (rr < 2) ? acc0 : acc1;
            esimd::simd<float, 16> s =
                esimd::max<float, 16>(A.template select<16, 1>(base_off + 0), 0.f) * float(Wreg[rr * 4 + 0]) +
                esimd::max<float, 16>(A.template select<16, 1>(base_off + 16), 0.f) * float(Wreg[rr * 4 + 1]) +
                esimd::max<float, 16>(A.template select<16, 1>(base_off + 32), 0.f) * float(Wreg[rr * 4 + 2]) +
                esimd::max<float, 16>(A.template select<16, 1>(base_off + 48), 0.f) * float(Wreg[rr * 4 + 3]);

            esimd::simd<uint32_t, 16> bits = s.template bit_cast_view<uint32_t>().read();
            bits.merge(esimd::simd<uint32_t, 16>(0u), s == 0.f);
            esimd::simd<uint32_t, 16> rank = bits ^ 0x80000000u;
            rank.merge(~bits, (bits >> 31) != 0u);

            uint32_t *dst = ranks + static_cast<size_t>(r) * stride + t0;
            if (t0 + 16 <= count) {
              esimd::block_store<uint32_t, 16>(dst, rank);
              if (block_max) {
                block_max[static_cast<size_t>(r) * bm_stride + (t0 >> 4)] = esimd::hmax<uint32_t, uint32_t, 16>(rank);
              }
            } else {
              const esimd::simd_mask<16> vm = (t0 + lane_i) < count;
              esimd::scatter<uint32_t, 16>(dst, scatter_off, rank, vm);
              if (block_max) {
                rank.merge(esimd::simd<uint32_t, 16>(0u), !vm);
                block_max[static_cast<size_t>(r) * bm_stride + (t0 >> 4)] = esimd::hmax<uint32_t, uint32_t, 16>(rank);
              }
            }
          }
          esimd::barrier();
        }
      });
}

// Helper: load one KV row (256 dims) into BF16 vector for Kind = 0 (fp16), 1 (int8_v4), 2 (int4)
template <int Kind, bool IsKey>
SYCL_ESIMD_FUNCTION inline esimd::simd<bf16, kDsaDim> load_kv_row_bf16(const KvView &kv, size_t tp) {
  if constexpr (Kind == 0) {
    const auto *ptr = static_cast<const sycl::half *>(IsKey ? kv.keys : kv.values) + tp * kDsaDim;
    return esimd::simd<bf16, kDsaDim>(esimd::simd<float, kDsaDim>(esimd::block_load<sycl::half, kDsaDim>(ptr)));
  } else if constexpr (Kind == 1) {
    if constexpr (IsKey) {
      const auto *ptr = static_cast<const int8_t *>(kv.keys) + tp * kDsaDim;
      const float sc = static_cast<const float *>(kv.ks)[tp];
      return esimd::simd<bf16, kDsaDim>(esimd::simd<float, kDsaDim>(esimd::block_load<int8_t, kDsaDim>(ptr)) * sc);
    } else {
      const auto *ptr = static_cast<const uint8_t *>(kv.values) + tp * 128;
      const auto *sc_ptr = static_cast<const bf16 *>(kv.vs) + tp * 8;
      esimd::simd<uint8_t, 128> raw = esimd::block_load<uint8_t, 128>(ptr);
      esimd::simd<int32_t, 128> lo = esimd::simd<int32_t, 128>((raw & uint8_t(15)) ^ uint8_t(8)) - 8;
      esimd::simd<int32_t, 128> hi = esimd::simd<int32_t, 128>(((raw >> 4) & uint8_t(15)) ^ uint8_t(8)) - 8;
      esimd::simd<float, kDsaDim> fv;
      fv.template select<128, 2>(0) = esimd::simd<float, 128>(lo);
      fv.template select<128, 2>(1) = esimd::simd<float, 128>(hi);
#pragma unroll
      for (int g = 0; g < 8; ++g)
        fv.template select<32, 1>(g * 32) *= float(sc_ptr[g]);
      return esimd::simd<bf16, kDsaDim>(fv);
    }
  } else {
    // Kind == 2: int4 (4 groups of 64 dims, bf16 scales)
    const auto *ptr = static_cast<const uint8_t *>(IsKey ? kv.keys : kv.values) + tp * 128;
    const auto *sc_ptr = static_cast<const bf16 *>(IsKey ? kv.ks : kv.vs) + tp * 4;
    esimd::simd<uint8_t, 128> raw = esimd::block_load<uint8_t, 128>(ptr);
    esimd::simd<int32_t, 128> lo = esimd::simd<int32_t, 128>((raw & uint8_t(15)) ^ uint8_t(8)) - 8;
    esimd::simd<int32_t, 128> hi = esimd::simd<int32_t, 128>(((raw >> 4) & uint8_t(15)) ^ uint8_t(8)) - 8;
    esimd::simd<float, kDsaDim> fv;
    fv.template select<128, 2>(0) = esimd::simd<float, 128>(lo);
    fv.template select<128, 2>(1) = esimd::simd<float, 128>(hi);
#pragma unroll
    for (int g = 0; g < 4; ++g)
      fv.template select<64, 1>(g * 64) *= float(sc_ptr[g]);
    return esimd::simd<bf16, kDsaDim>(fv);
  }
}

template <int Kind>
void launch_attend_xmx(sycl::queue &q, const float *query, KvView kv, const int32_t *selected, int pos_imm,
                       int lh, int rows, int nsplit, float *partials, bf16 *result_bf16) {
  constexpr int kNW = 4;
  constexpr int kDPT = kDsaDim / kNW;  // 64 dims per thread
  constexpr int kDB = kDPT / 16;      // 4 blocks of 16 dims per thread
  const int h_groups = (lh + 7) / 8;
  const size_t n_wg = static_cast<size_t>(rows) * static_cast<size_t>(h_groups) * static_cast<size_t>(nsplit);

  q.parallel_for<NemoAttendXmxK<Kind>>(
      sycl::nd_range<1>(n_wg * kNW, kNW), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
        // SLM: kSlmK (16 x 256 bf16 = 8192 B), kSlmV (16 x 256 bf16 = 8192 B), kSlmS (4 x 128 float = 2048 B)
        constexpr uint32_t kSlmK = 0;
        constexpr uint32_t kSlmV = 8192;
        constexpr uint32_t kSlmS = 16384;
        esimd::slm_init<18432>();

        const int wg = static_cast<int>(it.get_group(0));
        const int w = static_cast<int>(it.get_local_id(0));
        const int sp = wg % nsplit;
        const int rhg = wg / nsplit;
        const int hg = rhg % h_groups;
        const int row = rhg / h_groups;
        const int h0 = hg * 8;
        const int h_cnt = (lh - h0 < 8) ? (lh - h0) : 8;
        const int d0 = w * kDPT;

        const int count = selected ? kDsaTop : (pos_imm + row + 1);
        const int tiles_total = (count + 15) / 16;
        const int tile_beg = (sp * tiles_total) / nsplit;
        const int tile_end = ((sp + 1) * tiles_total) / nsplit;

        // Load Q[8 heads][64 dims] for this thread's dim slice -> [4 db][8 h][16 d] bf16
        esimd::simd<bf16, kDB * 128> Qs(bf16(0.f));
#pragma unroll
        for (int hh = 0; hh < 8; ++hh) {
          if (hh < h_cnt) {
            const float *qp = query + (static_cast<size_t>(row) * lh + h0 + hh) * kDsaDim + d0;
            esimd::simd<bf16, kDPT> qv(esimd::block_load<float, kDPT>(qp));
#pragma unroll
            for (int db = 0; db < kDB; ++db)
              Qs.template select<16, 1>(db * 128 + hh * 16) = qv.template select<16, 1>(db * 16);
          }
        }

        esimd::simd<float, kDB * 128> O(0.f);  // [4 db][8 h][16 d]
        esimd::simd<float, 8> m_state(-std::numeric_limits<float>::infinity());
        esimd::simd<float, 8> l_state(0.f);
        esimd::simd<int32_t, 16> lane_i(0, 1);
        const int32_t *sel_row = selected ? (selected + static_cast<size_t>(row) * (kDsaTop + 1)) : nullptr;

        for (int tl = tile_beg; tl < tile_end; ++tl) {
          const int t0 = tl * 16;
          const int n_valid = (count - t0 < 16) ? (count - t0) : 16;

          // 1. Cooperative K and V load: each of 4 threads loads 4 keys/values (full 256 dims) into SLM
#pragma unroll
          for (int kk = 0; kk < 4; ++kk) {
            const int tk = w * 4 + kk;
            esimd::simd<bf16, kDsaDim> kv_k(bf16(0.f)), kv_v(bf16(0.f));
            if (tk < n_valid) {
              const int p = sel_row ? sel_row[t0 + tk] : (t0 + tk);
              const size_t tp = kv.base_off + static_cast<size_t>(p);
              kv_k = load_kv_row_bf16<Kind, true>(kv, tp);
              kv_v = load_kv_row_bf16<Kind, false>(kv, tp);
            }
            sst<bf16, kDsaDim>(kSlmK + static_cast<uint32_t>(tk * 512), kv_k);
            sst<bf16, kDsaDim>(kSlmV + static_cast<uint32_t>(tk * 512), kv_v);
          }
          esimd::barrier();

          // 2. Q @ K^T partial dot product for this thread's 64-dim slice (4 DPAS ops)
          esimd::simd<float, 128> sp_acc(0.f);
#pragma unroll
          for (int db = 0; db < kDB; ++db) {
            esimd::simd<uint32_t, 128> k_vnni;
            const uint32_t col_byte = static_cast<uint32_t>((d0 + db * 16) * 2);
#pragma unroll
            for (int tk = 0; tk < 16; ++tk) {
              const auto row_u32 = esimd::slm_block_load<uint32_t, 8>(kSlmK + static_cast<uint32_t>(tk * 512) + col_byte);
              k_vnni.template select<8, 16>(tk) = row_u32;
            }
            esimd::simd<bf16, 256> B = k_vnni.template bit_cast_view<bf16>().read();
            sp_acc = xmx::dpas<8, 8, float, float, bf16, bf16>(sp_acc, B, Qs.template select<128, 1>(db * 128).read());
          }
          sst<float, 128>(kSlmS + static_cast<uint32_t>(w * 512), sp_acc);
          esimd::barrier();

          // 3. Sum 4 score partials + online softmax redundantly in registers (identical across all 4 threads)
          esimd::simd<float, 128> S =
              (sld<float, 128>(kSlmS + 0) + sld<float, 128>(kSlmS + 512) +
               sld<float, 128>(kSlmS + 1024) + sld<float, 128>(kSlmS + 1536)) * (1.0f / 16.0f);

          const esimd::simd_mask<16> vm = lane_i < n_valid;
          esimd::simd<bf16, 128> P_bf16(bf16(0.f));
#pragma unroll
          for (int hh = 0; hh < 8; ++hh) {
            esimd::simd<float, 16> sh = S.template select<16, 1>(hh * 16);
            sh.merge(esimd::simd<float, 16>(-std::numeric_limits<float>::infinity()), !vm);
            const float mt = esimd::hmax<float, float, 16>(sh);
            if (mt > -1e30f) {
              const float m_old = float(m_state[hh]);
              const float m_new = (m_old > mt) ? m_old : mt;
              const float alpha = (m_old > -1e30f) ? esimd::exp(esimd::simd<float, 1>(m_old - m_new))[0] : 0.f;
              esimd::simd<float, 16> p = esimd::exp(sh - m_new);
              p.merge(esimd::simd<float, 16>(0.f), !vm);
              const float l_tile = esimd::reduce<float>(p, std::plus<>{});
              m_state[hh] = m_new;
              l_state[hh] = float(l_state[hh]) * alpha + l_tile;
#pragma unroll
              for (int db = 0; db < kDB; ++db)
                O.template select<16, 1>(db * 128 + hh * 16) *= alpha;
              P_bf16.template select<16, 1>(hh * 16) = esimd::simd<bf16, 16>(p);
            }
          }

          // 4. Pack V[16 keys][64 dims] from SLM into 4 VNNI B-blocks and accumulate O += P @ V
          esimd::simd<bf16, kDB * 256> Vb;
          const uint32_t d0_byte = static_cast<uint32_t>(d0 * 2);
#pragma unroll
          for (int kp = 0; kp < 8; ++kp) {
            auto ve = esimd::slm_block_load<bf16, kDPT>(kSlmV + static_cast<uint32_t>((2 * kp) * 512) + d0_byte);
            auto vo = esimd::slm_block_load<bf16, kDPT>(kSlmV + static_cast<uint32_t>((2 * kp + 1) * 512) + d0_byte);
#pragma unroll
            for (int db = 0; db < kDB; ++db) {
              Vb.template select<16, 2>(db * 256 + kp * 32) = ve.template select<16, 1>(db * 16);
              Vb.template select<16, 2>(db * 256 + kp * 32 + 1) = vo.template select<16, 1>(db * 16);
            }
          }
#pragma unroll
          for (int db = 0; db < kDB; ++db) {
            O.template select<128, 1>(db * 128) =
                xmx::dpas<8, 8, float, float, bf16, bf16>(O.template select<128, 1>(db * 128).read(),
                                                          Vb.template select<256, 1>(db * 256).read(), P_bf16);
          }
          esimd::barrier();
        }

        // Epilogue: store normalized bf16 directly (nsplit == 1) or write partials (nsplit > 1)
#pragma unroll
        for (int hh = 0; hh < 8; ++hh) {
          if (hh >= h_cnt)
            break;
          esimd::simd<float, kDPT> oh;
#pragma unroll
          for (int db = 0; db < kDB; ++db)
            oh.template select<16, 1>(db * 16) = O.template select<16, 1>(db * 128 + hh * 16);
          const int head_idx = row * lh + h0 + hh;
          if (nsplit == 1) {
            const float inv_l = (float(l_state[hh]) > 0.f) ? (1.0f / float(l_state[hh])) : 0.f;
            esimd::block_store<bf16, kDPT>(result_bf16 + static_cast<size_t>(head_idx) * kDsaDim + d0,
                                           esimd::simd<bf16, kDPT>(oh * inv_l));
          } else {
            // All 4 threads (w=0..3) share this single 258-float slot: w writes dims [w*64..w*64+63], w==0 writes (m,l) at [256..257]
            float *part = partials + static_cast<size_t>(head_idx * nsplit + sp) * kDsaPartial;
            esimd::block_store<float, kDPT>(part + d0, oh);
            if (w == 0) {
              part[kDsaDim] = float(m_state[hh]);
              part[kDsaDim + 1] = float(l_state[hh]);
            }
          }
        }
      });

  if (nsplit == 1)
    return;

  q.parallel_for<NemoAttendRedK<Kind>>(sycl::range<1>(static_cast<size_t>(rows) * lh * kDsaDim), [=](sycl::id<1> id) {
    const size_t i = id[0];
    const float *p = partials + (i / kDsaDim) * static_cast<size_t>(nsplit) * kDsaPartial;
    float maximum = -std::numeric_limits<float>::infinity();
    for (int s = 0; s < nsplit; ++s)
      if (p[s * kDsaPartial + kDsaDim + 1] > 0.f)
        maximum = sycl::fmax(maximum, p[s * kDsaPartial + kDsaDim]);
    float sum = 0.f, denom = 0.f;
    for (int s = 0; s < nsplit; ++s, p += kDsaPartial) {
      if (p[kDsaDim + 1] > 0.f) {
        const float a = sycl::exp(p[kDsaDim] - maximum);
        sum += a * p[i % kDsaDim];
        denom += a * p[kDsaDim + 1];
      }
    }
    result_bf16[i] = bf16(denom > 0.f ? (sum / denom) : 0.f);
  });
}

}  // namespace

void index_scores_fp8_xmx(sycl::queue &q, const float *query, const uint8_t *keys, const float *weights,
                          uint32_t *ranks, uint32_t *block_max, int pos_imm, int rows, int stride, int bm_stride) {
  launch_index_scores_xmx<true>(q, query, keys, weights, ranks, block_max, pos_imm, rows, stride, bm_stride);
}

void index_scores_f16_xmx(sycl::queue &q, const float *query, const sycl::half *keys, const float *weights,
                          uint32_t *ranks, uint32_t *block_max, int pos_imm, int rows, int stride, int bm_stride) {
  launch_index_scores_xmx<false>(q, query, keys, weights, ranks, block_max, pos_imm, rows, stride, bm_stride);
}

void select_tokens_bm(sycl::queue &q, const uint32_t *ranks, const uint32_t *block_max, int32_t *selected,
                      int pos_imm, int rows, int stride, int bm_stride) {
  if (rows <= 0)
    return;
  namespace tk = xenithium::kernels::topk;
  constexpr int kMaxSurv = 4096;
  q.submit([&](sycl::handler &h) {
    sycl::local_accessor<uint32_t> hist(512, h);
    sycl::local_accessor<int32_t> scratch(8, h);
    sycl::local_accessor<int32_t> surv_tiles(kMaxSurv, h);
    h.parallel_for<NemoSelectBmK>(
        sycl::nd_range<1>(static_cast<size_t>(rows) * tk::kSelItems, tk::kSelItems), [=](sycl::nd_item<1> it) {
          const auto grp = it.get_group();
          const int li = static_cast<int>(it.get_local_id(0));
          const int L = tk::kSelItems;
          const int r = static_cast<int>(it.get_group_linear_id());
          const int count = pos_imm + r + 1;
          int32_t *dst = selected + static_cast<size_t>(r) * (kDsaTop + 1);
          const uint32_t *row_ranks = ranks + static_cast<size_t>(r) * stride;

          // Short context or no block_max: direct exact topk_wg
          if (!block_max || count <= 8192) {
            tk::topk_wg<true>(
                it, {&hist[0], &scratch[0]}, count, [](int) { return true; },
                [=](int i) { return row_ranks[i]; }, [](int i) { return i; }, kDsaTop, dst, dst + kDsaTop);
            return;
          }

          // Stage 1: Exact lower bound T_tile = kDsaTop-th largest 16-key tile maximum.
          // Any tile with block_max < T_tile is strictly below >= kDsaTop real keys and cannot enter Top-2048.
          const int n_tiles = (count + 15) >> 4;
          const uint32_t *bm_row = block_max + static_cast<size_t>(r) * bm_stride;
          uint32_t kmax = 0u, kmin = 0xFFFFFFFFu;
          for (int tl = li; tl < n_tiles; tl += L) {
            const uint32_t v = bm_row[tl];
            kmax = v > kmax ? v : kmax;
            kmin = v < kmin ? v : kmin;
          }
          kmax = sycl::reduce_over_group(grp, kmax, sycl::maximum<uint32_t>());
          kmin = sycl::reduce_over_group(grp, kmin, sycl::minimum<uint32_t>());
          uint32_t T_tile = kmax;
          const uint32_t diff = kmax ^ kmin;
          if (diff != 0u && n_tiles > kDsaTop) {
            int left = 32 - sycl::clz(diff);
            uint32_t prefix = left == 32 ? 0u : ((kmax >> left) << left);
            int need = kDsaTop;
            for (int i = li; i < 512; i += L)
              hist[i] = 0u;
            sycl::group_barrier(grp);
            int buf = 0;
            bool stop = false;
            while (left > 0) {
              const int wdt = left < 8 ? left : 8;
              const int shift = left - wdt;
              const uint32_t dmask = (1u << wdt) - 1u;
              const uint32_t himask = left == 32 ? 0u : ~((1u << left) - 1u);
              uint32_t *H = &hist[buf * 256];
              uint32_t *Hn = &hist[(buf ^ 1) * 256];
              int32_t *S = &scratch[buf * 4];
              for (int tl = li; tl < n_tiles; tl += L) {
                const uint32_t k = bm_row[tl];
                if ((k & himask) == prefix)
                  sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::work_group,
                                   sycl::access::address_space::local_space>(H[(k >> shift) & dmask])
                      .fetch_add(1u);
              }
              sycl::group_barrier(grp);
              const auto sg = it.get_sub_group();
              if (sg.get_group_linear_id() == 0) {
                tk::digit_from_top(sg, H, dmask, need, S);
              } else {
                for (int i = li - 32; i >= 0 && i < 256; i += L - 32)
                  Hn[i] = 0u;
              }
              sycl::group_barrier(grp);
              need -= S[1];
              prefix |= static_cast<uint32_t>(S[0]) << shift;
              left = shift;
              stop = S[2] != 0;
              buf ^= 1;
              if (stop)
                break;
            }
            T_tile = (stop && left > 0) ? (prefix - 1u) : prefix;
          } else if (n_tiles <= kDsaTop) {
            T_tile = 0u;
          }

          // Stage 2: Count & compact surviving tiles (bm_row[tl] >= T_tile) in order
          const int per = (n_tiles + L - 1) / L;
          const int t_beg = std::min(n_tiles, li * per);
          const int t_end = std::min(n_tiles, t_beg + per);
          int my_cnt = 0;
          for (int tl = t_beg; tl < t_end; ++tl)
            my_cnt += (bm_row[tl] >= T_tile) ? 1 : 0;
          const int off = sycl::exclusive_scan_over_group(grp, my_cnt, sycl::plus<int>());
          const int n_surv = sycl::reduce_over_group(grp, my_cnt, sycl::plus<int>());

          if (n_surv > 0 && n_surv <= kMaxSurv) {
            int o = off;
            for (int tl = t_beg; tl < t_end; ++tl)
              if (bm_row[tl] >= T_tile)
                surv_tiles[o++] = tl;
            sycl::group_barrier(grp);
            const int n_cand = n_surv * 16;
            tk::topk_wg<true>(
                it, {&hist[0], &scratch[0]}, n_cand,
                [=](int i) { return (surv_tiles[i >> 4] * 16 + (i & 15)) < count; },
                [=](int i) { return row_ranks[surv_tiles[i >> 4] * 16 + (i & 15)]; },
                [=](int i) { return surv_tiles[i >> 4] * 16 + (i & 15); }, kDsaTop, dst, dst + kDsaTop);
          } else {
            // Heavy tie at T_tile (> 4096 tiles): fallback to exact full scan filtered by bm_row
            tk::topk_wg<true>(
                it, {&hist[0], &scratch[0]}, count,
                [=](int i) { return bm_row[i >> 4] >= T_tile; },
                [=](int i) { return row_ranks[i]; }, [](int i) { return i; }, kDsaTop, dst, dst + kDsaTop);
          }
        });
  });
}

void attend_xmx_prefill(sycl::queue &q, const float *query, KvView kv, const int32_t *selected, int pos_imm,
                        int lh, int rows, int nsplit, float *partials, bf16 *result_bf16) {
  if (rows <= 0)
    return;
  if (nsplit < 1)
    nsplit = 1;
  switch (kv.kind) {
    case KvKind::fp16:
      launch_attend_xmx<0>(q, query, kv, selected, pos_imm, lh, rows, nsplit, partials, result_bf16);
      break;
    case KvKind::int8_v4:
      launch_attend_xmx<1>(q, query, kv, selected, pos_imm, lh, rows, nsplit, partials, result_bf16);
      break;
    case KvKind::int4:
      launch_attend_xmx<2>(q, query, kv, selected, pos_imm, lh, rows, nsplit, partials, result_bf16);
      break;
    default:
      throw std::invalid_argument("attend_xmx_prefill: invalid KvKind");
  }
}

}  // namespace xenithium::kernels::nemo_dsa
