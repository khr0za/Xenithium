// B-Line, built on Niluthon's Xenithium (Apache-2.0).
// 256-GRF (-doubleGRF) Chunk-16 WY-representation XMX BF16-DPAS scan for NemoChonk 32-layer GDP.
#include "xenithium/kernels/linear_attention/nemo_gdp_xmx.hpp"

#include <sycl/ext/intel/esimd.hpp>

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <stdexcept>

namespace xenithium::kernels::nemo_gdp {
namespace {

namespace esimd = sycl::ext::intel::esimd;
namespace xmx = esimd::xmx;

constexpr int kC = kChunk;     // 16 tokens/chunk
constexpr int kU = kSteps;     // 48 updates/chunk (3 x 16)
constexpr int kDk = kKeyDim;   // 128
constexpr int kDv = kValDim;   // 64
constexpr int kItems = 8;      // 8 ESIMD threads/WG (8 x 8 = 64 val rows)
constexpr int kVRows = 8;      // val rows per thread in scan

constexpr size_t kWkE = static_cast<size_t>(kU) * kDk;  // 6144 bf16
constexpr size_t kQgE = static_cast<size_t>(kC) * kDk;  // 2048 bf16
constexpr size_t kKtE = static_cast<size_t>(kU) * kDk;  // 6144 bf16
constexpr size_t kMtE = static_cast<size_t>(kC) * kU;   // 768 bf16
constexpr size_t kUvE = static_cast<size_t>(kDv) * kU;  // 3072 float

template <bool FastBf16> class NemoGdpPreK;
class NemoGdpScanK;
template <bool FastBf16> class NemoGdpScanParK;
class NemoGdpNormK;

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

SYCL_ESIMD_FUNCTION inline float exp1(float x) { return esimd::exp(esimd::simd<float, 1>(x))[0]; }
SYCL_ESIMD_FUNCTION inline float log1(float x) { return esimd::log(esimd::simd<float, 1>(x))[0]; }

template <int N>
SYCL_ESIMD_FUNCTION inline esimd::simd<float, N> sigmoid_v(esimd::simd<float, N> x) {
  return esimd::inv(esimd::simd<float, N>(1.f) + esimd::exp(-x));
}

// Store 16 rows of 128 floats (actually 6 rows for thread li: indices u0..u0+5) into SLM VNNI [cb 8][jb 3]
// Helper: write one row of 128 floats (split hi/lo bf16) into a row-major SLM buffer [48][128] bf16
}  // namespace

void gdp_chunk16_xmx(sycl::queue &q, int lh, int rows, const float *qkvg, const float *cout, const float *decay,
                     const float *beta, const float *norm, float *state, const GdpXmxScratch &sc, bf16 *result_bf16, float *res_scratch) {
  if (rows <= 0)
    return;
  if (lh <= 0 || !qkvg || !cout || !decay || !beta || !norm || !state || !result_bf16 ||
      !sc.wk || !sc.qg || !sc.kt || !sc.kt_lo || !sc.mt || !sc.uv || !sc.gcv)
    throw std::invalid_argument("gdp_chunk16_xmx: invalid arguments");

  const int q_w = lh * kDk;
  const int v_w = lh * kDv;
  const int v_off = (1 + kUpdates) * q_w;
  const int ch = v_off + kUpdates * v_w;
  const int stride_qkvg = ch + v_w;
  const int n_chunks = (rows + kC - 1) / kC;

  bf16 *wk = sc.wk;
  bf16 *qg = sc.qg;
  bf16 *kt = sc.kt;
  bf16 *ktl = sc.kt_lo;
  bf16 *mt = sc.mt;
  float *uv = sc.uv;
  float *gcv = sc.gcv;

  static const int gdp_fast_mode = []() {
    const char *e = std::getenv("XEN_NEMO_GDP_FAST_BF16");
    return e ? std::atoi(e) : 0;
  }();

  // ---- Kernel 1: NemoGdpPreK<FastBf16> (one WG of 8 ESIMD threads per (chunk, head)) ----
  auto launch_pre = [&]<bool FastBf16>() {
    q.parallel_for<NemoGdpPreK<FastBf16>>(
        sycl::nd_range<1>(static_cast<size_t>(n_chunks) * lh * kItems, kItems),
        [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
        // SLM layout (total = 48,128 B < 64 KB):
        // kKRawH / kKRawL: row-major K [48][128] bf16 hi & lo -> 12288 B each (24576 B)
        //   (reused as kKh / kKl VNNI [cb 8][jb 3] x 512 B = 12288 B each? Wait: let's keep K VNNI in place by
        //    writing K directly into VNNI OR using kLT/kV region for staging!)
        // Clean non-overlapping SLM regions:
        //   kKh  =     0 : K^T hi VNNI [cb 8][jb 3] x 512 B = 12288 B
        //   kKl  = 12288 : K^T lo VNNI [cb 8][jb 3] x 512 B = 12288 B
        //   kLT  = 24576 : L^T [48][48] float = 9216 B  (reused in phase 4 as kV = V^T [4 cb][3 lb] x 512 B = 6144 B)
        //   kTh  = 33792 : T^T hi VNNI [lb 3][ib 3] x 512 B = 4608 B
        //   kTl  = 38400 : T^T lo VNNI [lb 3][ib 3] x 512 B = 4608 B
        //   kKSt = 43008 : Staging scratch for row->VNNI (48 x 128 bf16? No, 16-col VNNI uses direct scatter,
        //                  or 4096 B for Q_g / M_QK staging!)
        constexpr uint32_t kKh = 0;
        constexpr uint32_t kKl = 12288;
        constexpr uint32_t kLT = 24576;
        constexpr uint32_t kV = 24576;
        constexpr uint32_t kTh = 33792;
        constexpr uint32_t kTl = 38400;
        constexpr uint32_t kMQ = 43008;  // M_QK [16][48] float = 3072 B
        constexpr uint32_t kSlmBytes = 46080;
        esimd::slm_init<kSlmBytes>();

        const int wg = static_cast<int>(it.get_group(0));
        const int li = static_cast<int>(it.get_local_id(0));
        const int chunk_id = wg / lh;
        const int h = wg % lh;
        const int base = chunk_id * kC;
        const size_t unit = static_cast<size_t>(chunk_id) * lh + h;

        // Cumulative log-decay g[0..15] and beta bv[0..47] (zero-padded for base+t >= rows)
        esimd::simd<float, kC> g;
        esimd::simd<float, kU> bv;
        float gacc = 0.f;
#pragma unroll
        for (int t = 0; t < kC; ++t) {
          const int r = base + t;
          if (r < rows) {
            const float d = decay[static_cast<size_t>(r) * lh + h];
            gacc += log1(d > 1e-30f ? d : 1e-30f);
            g[t] = gacc;
            bv[t * 3 + 0] = beta[(static_cast<size_t>(r) * 3 + 0) * lh + h];
            bv[t * 3 + 1] = beta[(static_cast<size_t>(r) * 3 + 1) * lh + h];
            bv[t * 3 + 2] = beta[(static_cast<size_t>(r) * 3 + 2) * lh + h];
          } else {
            g[t] = gacc;
            bv[t * 3 + 0] = 0.f;
            bv[t * 3 + 1] = 0.f;
            bv[t * 3 + 2] = 0.f;
          }
        }
        const float glast = float(g[kC - 1]);

        // Precompute g_u[48] = g[u / 3]
        esimd::simd<float, kU> gu;
#pragma unroll
        for (int t = 0; t < kC; ++t) {
          const float gt = float(g[t]);
          gu[t * 3 + 0] = gt;
          gu[t * 3 + 1] = gt;
          gu[t * 3 + 2] = gt;
        }

        // Thread li owns 2 tokens t0 = li*2, t1 = li*2 + 1 -> 6 K rows (u0..u0+5) and 2 Q rows
        const int t0 = li * 2;
        const int u0 = li * 6;
        esimd::simd<float, 6 * kDk> kr(0.f);
        esimd::simd<float, 2 * kDk> qr(0.f);
#pragma unroll
        for (int dt = 0; dt < 2; ++dt) {
          const int r = base + t0 + dt;
          if (r < rows) {
            const float *rc = cout + static_cast<size_t>(r) * ch + h * kDk;
            qr.template select<kDk, 1>(dt * kDk) = esimd::block_load<float, kDk>(rc);
#pragma unroll
            for (int u = 0; u < 3; ++u)
              kr.template select<kDk, 1>((dt * 3 + u) * kDk) = esimd::block_load<float, kDk>(rc + (1 + u) * q_w);
          }
        }

        // Phase 1A: Scatter K^T hi/lo into SLM VNNI [cb 8][jb 3] x 512 B
        // For each K row j = u0 + kk, jb = j / 16, col = j % 16, dword p = 0..63 -> cb = p / 8, kp = p % 8:
        // byte offset = ((cb * 3 + jb) * 128 + kp * 16 + col) * 4
        {
          esimd::simd<uint32_t, 64> p(0u, 1u);
          esimd::simd<uint32_t, 64> cb = p >> 3;
          esimd::simd<uint32_t, 64> kp = p & 7u;
#pragma unroll
          for (int kk = 0; kk < 6; ++kk) {
            const int j = u0 + kk;
            const uint32_t jb = static_cast<uint32_t>(j >> 4);
            const uint32_t col = static_cast<uint32_t>(j & 15);
            esimd::simd<uint32_t, 64> off = ((cb * 3u + jb) * 128u + kp * 16u + col) * 4u;
            esimd::simd<float, kDk> kf = kr.template select<kDk, 1>(kk * kDk);
            esimd::simd<bf16, kDk> kh(kf);
            esimd::simd<bf16, kDk> kl(kf - esimd::simd<float, kDk>(kh));
            esimd::simd<uint32_t, 64> fh = kh.template bit_cast_view<uint32_t>().read();
            esimd::simd<uint32_t, 64> fl = kl.template bit_cast_view<uint32_t>().read();
            esimd::slm_scatter<uint32_t, 32>(off.template select<32, 1>(0) + kKh, fh.template select<32, 1>(0));
            esimd::slm_scatter<uint32_t, 32>(off.template select<32, 1>(32) + kKh, fh.template select<32, 1>(32));
            esimd::slm_scatter<uint32_t, 32>(off.template select<32, 1>(0) + kKl, fl.template select<32, 1>(0));
            esimd::slm_scatter<uint32_t, 32>(off.template select<32, 1>(32) + kKl, fl.template select<32, 1>(32));
          }
        }

        // Phase 1B: Write Qg^T ([cb 8] x 512 B) and K_suf hi/lo ([cb 8][jb 3] x 512 B) to global scratch
        {
          // Qg^T: VNNI [cb 8][8 kp][16 t] of u32 -> element (cb, kp, t) at (cb * 128 + kp * 16 + t) * 4
          uint32_t *q32 = reinterpret_cast<uint32_t *>(qg + unit * kQgE);
          esimd::simd<uint32_t, 64> p(0u, 1u);
          esimd::simd<uint32_t, 64> cb = p >> 3;
          esimd::simd<uint32_t, 64> kp = p & 7u;
#pragma unroll
          for (int dt = 0; dt < 2; ++dt) {
            const uint32_t tt = static_cast<uint32_t>(t0 + dt);
            esimd::simd<float, kDk> qs = qr.template select<kDk, 1>(dt * kDk) * exp1(float(g[t0 + dt]));
            esimd::simd<bf16, kDk> qbh(qs);
            esimd::simd<uint32_t, 64> fq = qbh.template bit_cast_view<uint32_t>().read();
            esimd::simd<uint32_t, 64> qoff = (cb * 128u + kp * 16u + tt) * 4u;
            esimd::scatter<uint32_t, 32>(q32, qoff.template select<32, 1>(0), fq.template select<32, 1>(0));
            esimd::scatter<uint32_t, 32>(q32, qoff.template select<32, 1>(32), fq.template select<32, 1>(32));
          }

          // K_suf hi/lo: VNNI [cb 8][jb 3][8 jp][16 d][2 bf16]
          // Thread li owns 6 consecutive rows u0..u0+5 = 3 exact row pairs (2*pp, 2*pp+1) since u0 = li*6 is even!
          bf16 *kuh = kt + unit * kKtE;
          bf16 *kul = ktl + unit * kKtE;
#pragma unroll
          for (int pp = 0; pp < 3; ++pp) {
            const int j_even = u0 + 2 * pp;
            const int jb = j_even >> 4;
            const int jp = (j_even & 15) >> 1;
            esimd::simd<float, kDk> ks0 = kr.template select<kDk, 1>((2 * pp) * kDk) * exp1(glast - float(gu[j_even]));
            esimd::simd<float, kDk> ks1 = kr.template select<kDk, 1>((2 * pp + 1) * kDk) * exp1(glast - float(gu[j_even + 1]));
#pragma unroll
            for (int cbi = 0; cbi < 8; ++cbi) {
              esimd::simd<float, 32> pair_f;
              pair_f.template select<16, 2>(0) = ks0.template select<16, 1>(cbi * 16);
              pair_f.template select<16, 2>(1) = ks1.template select<16, 1>(cbi * 16);
              esimd::simd<bf16, 32> pair_h(pair_f);
              esimd::simd<bf16, 32> pair_l(pair_f - esimd::simd<float, 32>(pair_h));
              const size_t dst_off = static_cast<size_t>(cbi * 3 + jb) * 256 + static_cast<size_t>(jp) * 32;
              esimd::block_store<bf16, 32>(kuh + dst_off, pair_h);
              esimd::block_store<bf16, 32>(kul + dst_off, pair_l);
            }
          }
        }
        esimd::barrier();

        // Phase 2: Intra-chunk Gram [6 K rows; 2 Q rows] x K^T[128 x 48] via hi/lo XMX DPAS!
        {
          esimd::simd<float, 3 * 128> acc(0.f);  // [jb 3][8 rows (6 K, 2 Q)][16 j]
#pragma unroll
          for (int cb = 0; cb < 8; ++cb) {
            esimd::simd<float, 128> af;
#pragma unroll
            for (int kk = 0; kk < 6; ++kk)
              af.template select<16, 1>(kk * 16) = kr.template select<16, 1>(kk * kDk + cb * 16);
            af.template select<16, 1>(6 * 16) = qr.template select<16, 1>(0 * kDk + cb * 16);
            af.template select<16, 1>(7 * 16) = qr.template select<16, 1>(1 * kDk + cb * 16);
            esimd::simd<bf16, 128> ah(af);
            esimd::simd<bf16, 128> al(af - esimd::simd<float, 128>(ah));
#pragma unroll
            for (int jb = 0; jb < 3; ++jb) {
              const uint32_t off = static_cast<uint32_t>((cb * 3 + jb) * 512);
              esimd::simd<bf16, 256> bh = sld<bf16, 256>(kKh + off);
              esimd::simd<float, 128> a = acc.template select<128, 1>(jb * 128);
              a = xmx::dpas<8, 8, float, float, bf16, bf16>(a, bh, ah);
              if constexpr (!FastBf16) {
                esimd::simd<bf16, 256> bl = sld<bf16, 256>(kKl + off);
                a = xmx::dpas<8, 8, float, float, bf16, bf16>(a, bl, ah);
                a = xmx::dpas<8, 8, float, float, bf16, bf16>(a, bh, al);
              }
              acc.template select<128, 1>(jb * 128) = a;
            }
          }

          // Store L^T rows u0..u0+5 to SLM kLT[48][48]: row l stores L[i, l] = beta[i] * exp(gu[i] - gu[l]) * (k_l . k_i) for i > l
          esimd::simd<int32_t, kU> ii(0, 1);
#pragma unroll
          for (int kk = 0; kk < 6; ++kk) {
            const int l = u0 + kk;
            esimd::simd<float, kU> kkl;
#pragma unroll
            for (int jb = 0; jb < 3; ++jb)
              kkl.template select<16, 1>(jb * 16) = acc.template select<16, 1>(jb * 128 + kk * 16);
            esimd::simd<float, kU> dg = gu - float(gu[l]);
            dg.merge(0.f, dg > 0.f);
            esimd::simd<float, kU> lt_row = esimd::exp(dg) * bv * kkl;
            lt_row.merge(0.f, ii <= l);
            // Store 48 floats (192 bytes) = 32 + 16 floats
            esimd::slm_block_store<float, 32>(kLT + static_cast<uint32_t>(l * kU * 4), lt_row.template select<32, 1>(0));
            esimd::slm_block_store<float, 16>(kLT + static_cast<uint32_t>(l * kU * 4 + 128), lt_row.template select<16, 1>(32));
          }

          // Store M_QK rows t0, t0+1 to SLM kMQ[16][48]: M[t, j] = exp(g[t] - gu[j]) * (q_t . k_j) for j < 3*(t+1)
#pragma unroll
          for (int dt = 0; dt < 2; ++dt) {
            const int t = t0 + dt;
            esimd::simd<float, kU> qkt;
#pragma unroll
            for (int jb = 0; jb < 3; ++jb)
              qkt.template select<16, 1>(jb * 16) = acc.template select<16, 1>(jb * 128 + (6 + dt) * 16);
            esimd::simd<float, kU> dg = float(g[t]) - gu;
            dg.merge(0.f, dg > 0.f);
            esimd::simd<float, kU> mrow = esimd::exp(dg) * qkt;
            mrow.merge(0.f, ii >= (t + 1) * 3);
            esimd::slm_block_store<float, 32>(kMQ + static_cast<uint32_t>(t * kU * 4), mrow.template select<32, 1>(0));
            esimd::slm_block_store<float, 16>(kMQ + static_cast<uint32_t>(t * kU * 4 + 128), mrow.template select<16, 1>(32));
          }
        }
        esimd::barrier();

        // Pack M^T VNNI ([jb 3][8 jp][16 t][2 bf16]) to global mt (threads li=0..2 each pack 1 jb block!)
        if (li < 3) {
          const int jb = li;
          esimd::simd<float, 16 * 16> mblk;  // [t 16][j 16]
#pragma unroll
          for (int t = 0; t < 16; ++t) {
            mblk.template select<16, 1>(t * 16) =
                esimd::slm_block_load<float, 16>(kMQ + static_cast<uint32_t>((t * kU + jb * 16) * 4));
          }
          esimd::simd<bf16, 256> mv;
#pragma unroll
          for (int jp = 0; jp < 8; ++jp) {
#pragma unroll
            for (int t = 0; t < 16; ++t) {
              mv[jp * 32 + t * 2 + 0] = bf16(float(mblk[t * 16 + 2 * jp + 0]));
              mv[jp * 32 + t * 2 + 1] = bf16(float(mblk[t * 16 + 2 * jp + 1]));
            }
          }
          esimd::block_store<bf16, 128>(mt + unit * kMtE + jb * 256, mv.template select<128, 1>(0));
          esimd::block_store<bf16, 128>(mt + unit * kMtE + jb * 256 + 128, mv.template select<128, 1>(128));
        }

        // Phase 3: Triangular inversion T = (I + L)^{-1} in registers (thread li owns 6 rows u0..u0+5 of T^T)
        {
          esimd::simd<float, 6 * kU> x(0.f);
#pragma unroll
          for (int c = 0; c < 6; ++c)
            x[c * kU + u0 + c] = 1.f;
          for (int l = u0; l < kU; ++l) {
            esimd::simd<float, kU> tl;
            tl.template select<32, 1>(0) = esimd::slm_block_load<float, 32>(kLT + static_cast<uint32_t>(l * kU * 4));
            tl.template select<16, 1>(32) = esimd::slm_block_load<float, 16>(kLT + static_cast<uint32_t>(l * kU * 4 + 128));
#pragma unroll
            for (int c = 0; c < 6; ++c) {
              const float xl = float(x[c * kU + l]);
              x.template select<kU, 1>(c * kU) -= tl * xl;
            }
          }
          // Pack T^T hi/lo into SLM VNNI [lb 3][ib 3][8 lp][16 i][2 bf16]
          // Thread li owns 3 consecutive l-pairs (u0 + 2*pp, u0 + 2*pp + 1)
#pragma unroll
          for (int pp = 0; pp < 3; ++pp) {
            const int l_even = u0 + 2 * pp;
            const int lb = l_even >> 4;
            const int lp = (l_even & 15) >> 1;
#pragma unroll
            for (int ib = 0; ib < 3; ++ib) {
              esimd::simd<float, 32> pf;
              pf.template select<16, 2>(0) = x.template select<16, 1>((2 * pp) * kU + ib * 16);
              pf.template select<16, 2>(1) = x.template select<16, 1>((2 * pp + 1) * kU + ib * 16);
              esimd::simd<bf16, 32> ph(pf);
              esimd::simd<bf16, 32> pl(pf - esimd::simd<float, 32>(ph));
              const uint32_t off = static_cast<uint32_t>(((lb * 3 + ib) * 256 + lp * 32) * 2);
              esimd::slm_block_store<bf16, 32>(kTh + off, ph);
              esimd::slm_block_store<bf16, 32>(kTl + off, pl);
            }
          }
        }
        esimd::barrier();

        // Phase 4A: Load V^T into SLM kV ([cb 4][lb 3] x 512 B = 6144 B, reusing kLT region!)
        {
          esimd::simd<uint32_t, 32> p(0u, 1u);
          esimd::simd<uint32_t, 32> cb = p >> 3;
          esimd::simd<uint32_t, 32> kp = p & 7u;
#pragma unroll
          for (int dt = 0; dt < 2; ++dt) {
            const int r = base + t0 + dt;
#pragma unroll
            for (int u = 0; u < 3; ++u) {
              const int j = u0 + dt * 3 + u;
              const uint32_t jb = static_cast<uint32_t>(j >> 4);
              const uint32_t col = static_cast<uint32_t>(j & 15);
              esimd::simd<float, kDv> vf(0.f);
              if (r < rows) {
                vf = esimd::block_load<float, kDv>(cout + static_cast<size_t>(r) * ch + v_off + u * v_w + h * kDv);
              }
              esimd::simd<bf16, kDv> vb(vf);
              esimd::simd<uint32_t, 32> fv = vb.template bit_cast_view<uint32_t>().read();
              esimd::simd<uint32_t, 32> off = ((cb * 3u + jb) * 128u + kp * 16u + col) * 4u;
              esimd::slm_scatter<uint32_t, 32>(off + kV, fv);
            }
          }
        }
        esimd::barrier();

        // Phase 4B: Compute U_v^T = (V^T diag(beta)) @ T^T (8 v-dims per thread -> 64 total)
        //           and W_k^T = (K^T diag(beta*e^g)) @ T^T (16 k-dims per thread -> 128 total)
        {
          esimd::simd<float, kU> sw = bv * esimd::exp(gu);

          // 1. U_v^T for v-dims c0..c0+7 (c0 = li * 8)
          const int vc0 = li * 8, vcb = vc0 >> 4, vcq = vc0 & 15;
          esimd::simd<float, 3 * 128> au(0.f);
#pragma unroll
          for (int lb = 0; lb < 3; ++lb) {
            const uint32_t boff = static_cast<uint32_t>((vcb * 3 + lb) * 512);
            esimd::simd<bf16, 256> vb = sld<bf16, 256>(kV + boff);
            esimd::simd<float, 16> b16 = bv.template select<16, 1>(lb * 16);
            esimd::simd<float, 128> fu;
#pragma unroll
            for (int c = 0; c < 8; ++c) {
              const int cc = vcq + c, sel = (cc / 2) * 32 + (cc & 1);
              fu.template select<16, 1>(c * 16) = esimd::simd<float, 16>(vb.template select<16, 2>(sel)) * b16;
            }
            esimd::simd<bf16, 128> uh(fu);
            esimd::simd<bf16, 128> ul(fu - esimd::simd<float, 128>(uh));
#pragma unroll
            for (int ib = 0; ib < 3; ++ib) {
              const uint32_t toff = static_cast<uint32_t>((lb * 3 + ib) * 512);
              esimd::simd<bf16, 256> th = sld<bf16, 256>(kTh + toff);
              esimd::simd<float, 128> xa = au.template select<128, 1>(ib * 128);
              xa = xmx::dpas<8, 8, float, float, bf16, bf16>(xa, th, uh);
              if constexpr (!FastBf16) {
                esimd::simd<bf16, 256> tl = sld<bf16, 256>(kTl + toff);
                xa = xmx::dpas<8, 8, float, float, bf16, bf16>(xa, tl, uh);
                xa = xmx::dpas<8, 8, float, float, bf16, bf16>(xa, th, ul);
              }
              au.template select<128, 1>(ib * 128) = xa;
            }
          }
          float *uu = uv + unit * kUvE;
#pragma unroll
          for (int c = 0; c < 8; ++c) {
            esimd::simd<float, kU> row;
#pragma unroll
            for (int ib = 0; ib < 3; ++ib)
              row.template select<16, 1>(ib * 16) = au.template select<16, 1>(ib * 128 + c * 16);
            esimd::block_store<float, 32>(uu + (vc0 + c) * kU, row.template select<32, 1>(0));
            esimd::block_store<float, 16>(uu + (vc0 + c) * kU + 32, row.template select<16, 1>(32));
          }

          // 2. W_k^T for k-dims (cb = li, all 16 dims in two 8-dim halves!) -> VNNI blocks [ib 3][cb 8]
          const int kcb = li;
          bf16 *wu = wk + unit * kWkE;
#pragma unroll
          for (int half = 0; half < 2; ++half) {
            const int kcq = half * 8;
            esimd::simd<float, 3 * 128> aw(0.f);
#pragma unroll
            for (int lb = 0; lb < 3; ++lb) {
              const uint32_t boff = static_cast<uint32_t>((kcb * 3 + lb) * 512);
              esimd::simd<bf16, 256> khb = sld<bf16, 256>(kKh + boff);
              esimd::simd<bf16, 256> klb = sld<bf16, 256>(kKl + boff);
              esimd::simd<float, 16> w16 = sw.template select<16, 1>(lb * 16);
              esimd::simd<float, 128> fw;
#pragma unroll
              for (int c = 0; c < 8; ++c) {
                const int cc = kcq + c, sel = (cc / 2) * 32 + (cc & 1);
                fw.template select<16, 1>(c * 16) =
                    (esimd::simd<float, 16>(khb.template select<16, 2>(sel)) +
                     esimd::simd<float, 16>(klb.template select<16, 2>(sel))) * w16;
              }
              esimd::simd<bf16, 128> wh(fw);
              esimd::simd<bf16, 128> wl(fw - esimd::simd<float, 128>(wh));
#pragma unroll
              for (int ib = 0; ib < 3; ++ib) {
                const uint32_t toff = static_cast<uint32_t>((lb * 3 + ib) * 512);
                esimd::simd<bf16, 256> th = sld<bf16, 256>(kTh + toff);
                esimd::simd<float, 128> ya = aw.template select<128, 1>(ib * 128);
                ya = xmx::dpas<8, 8, float, float, bf16, bf16>(ya, th, wh);
                if constexpr (!FastBf16) {
                  esimd::simd<bf16, 256> tl = sld<bf16, 256>(kTl + toff);
                  ya = xmx::dpas<8, 8, float, float, bf16, bf16>(ya, tl, wh);
                  ya = xmx::dpas<8, 8, float, float, bf16, bf16>(ya, th, wl);
                }
                aw.template select<128, 1>(ib * 128) = ya;
              }
            }
#pragma unroll
            for (int ib = 0; ib < 3; ++ib) {
              esimd::simd<float, 128> ow;
#pragma unroll
              for (int pp = 0; pp < 4; ++pp) {
                ow.template select<16, 2>(pp * 32) = aw.template select<16, 1>(ib * 128 + (2 * pp) * 16);
                ow.template select<16, 2>(pp * 32 + 1) = aw.template select<16, 1>(ib * 128 + (2 * pp + 1) * 16);
              }
              // Each 256-bf16 VNNI block has two 128-bf16 halves: half=0 -> [0,128), half=1 -> [128,256)
              esimd::block_store<bf16, 128>(wu + (ib * 8 + kcb) * 256 + half * 128, esimd::simd<bf16, 128>(ow));
            }
          }
          if (li == 0)
            gcv[unit] = exp1(glast);
        }
      });
  };
  if (gdp_fast_mode >= 1)
    launch_pre.template operator()<true>();
  else
    launch_pre.template operator()<false>();

  // ---- Kernel 2 (v1.4.4): 256-GRF Zero-Spill Parallel (head, v_block, k_block) NemoGdpScanParK + NemoGdpNormK ----
  static const bool use_par_scan = []() {
    const char *e = std::getenv("XEN_NEMO_GDP_PAR");
    return !e || std::atoi(e) != 0;
  }();
  if (use_par_scan && res_scratch != nullptr) {
    constexpr int kVBlocks = kDv / kVRows;  // 8
    auto launch_scan_par = [&]<bool FastBf16>() {
      q.parallel_for<NemoGdpScanParK<FastBf16>>(
          sycl::nd_range<1>(static_cast<size_t>(lh) * kVBlocks * kItems, kItems),
          [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
          constexpr uint32_t kSlmYPart = 0;
          constexpr uint32_t kSlmXPart = 4096;
          constexpr uint32_t kSlmDh = 16384;
          constexpr uint32_t kSlmDl = 17152;
          constexpr uint32_t kSlmOut = 17920;
          esimd::slm_init<19968>();

          const int wg = static_cast<int>(it.get_group(0));
          const int h = wg / kVBlocks;
          const int vb = wg % kVBlocks;
          const int r0 = vb * kVRows;
          const int cb = static_cast<int>(it.get_local_id(0));

          float *Sp = state + (static_cast<size_t>(h) * kDv + r0) * kDk + cb * 16;
          esimd::simd<float, 128> Sa;
#pragma unroll
          for (int rr = 0; rr < kVRows; ++rr)
            Sa.template select<16, 1>(rr * 16) = esimd::block_load<float, 16>(Sp + rr * kDk);

          const esimd::simd<uint32_t, kC> t_scat = esimd::simd<uint32_t, kC>(0u, 8u) + static_cast<uint32_t>(cb);
          const esimd::simd<uint32_t, kC> t_scat_b = t_scat * 4u;

          for (int chunk_id = 0; chunk_id < n_chunks; ++chunk_id) {
            const int base = chunk_id * kC;
            const size_t unit = static_cast<size_t>(chunk_id) * lh + h;

            const esimd::simd<bf16, 128> ah(Sa);
            {
              const esimd::simd<bf16, 256> bq = esimd::block_load<bf16, 256>(qg + unit * kQgE + cb * 256);
              const esimd::simd<float, 128> yp = xmx::dpas<8, 8, float, float, bf16, bf16>(esimd::simd<float, 128>(0.f), bq, ah);
              sst<float, 128>(kSlmYPart + static_cast<uint32_t>(cb * 512), yp);
            }
#pragma unroll
            for (int ib = 0; ib < 3; ++ib) {
              const esimd::simd<bf16, 256> bw = esimd::block_load<bf16, 256>(wk + unit * kWkE + (ib * 8 + cb) * 256);
              const esimd::simd<float, 128> xp = xmx::dpas<8, 8, float, float, bf16, bf16>(esimd::simd<float, 128>(0.f), bw, ah);
              sst<float, 128>(kSlmXPart + static_cast<uint32_t>((ib * 8 + cb) * 512), xp);
            }
            esimd::barrier();

            if (cb == 0) {
              esimd::simd<float, 128> ysum = sld<float, 128>(kSlmYPart);
#pragma unroll
              for (int t = 1; t < 8; ++t)
                ysum += sld<float, 128>(kSlmYPart + static_cast<uint32_t>(t * 512));
              sst<float, 128>(kSlmOut, ysum);
            } else if (cb <= 3) {
              const int ib = cb - 1;
              esimd::simd<float, 128> xsum = sld<float, 128>(kSlmXPart + static_cast<uint32_t>(ib * 8 * 512));
#pragma unroll
              for (int t = 1; t < 8; ++t)
                xsum += sld<float, 128>(kSlmXPart + static_cast<uint32_t>((ib * 8 + t) * 512));
              const float *uu = uv + unit * kUvE + r0 * kU + ib * 16;
              esimd::simd<float, 128> df;
#pragma unroll
              for (int rr = 0; rr < kVRows; ++rr)
                df.template select<16, 1>(rr * 16) = esimd::block_load<float, 16>(uu + rr * kU);
              df -= xsum;
              const esimd::simd<bf16, 128> dh(df);
              const esimd::simd<bf16, 128> dl(df - esimd::simd<float, 128>(dh));
              sst<bf16, 128>(kSlmDh + static_cast<uint32_t>(ib * 256), dh);
              sst<bf16, 128>(kSlmDl + static_cast<uint32_t>(ib * 256), dl);
              const esimd::simd<bf16, 256> bm = esimd::block_load<bf16, 256>(mt + unit * kMtE + ib * 256);
              esimd::simd<float, 128> om(0.f);
              om = xmx::dpas<8, 8, float, float, bf16, bf16>(om, bm, dh);
              if constexpr (!FastBf16)
                om = xmx::dpas<8, 8, float, float, bf16, bf16>(om, bm, dl);
              sst<float, 128>(kSlmOut + static_cast<uint32_t>((ib + 1) * 512), om);
            }
            esimd::barrier();

            const float gc = gcv[unit];
            Sa *= gc;
#pragma unroll
            for (int jb = 0; jb < 3; ++jb) {
              const size_t koff = unit * kKtE + static_cast<size_t>(cb * 3 + jb) * 256;
              const esimd::simd<bf16, 256> kh = esimd::block_load<bf16, 256>(kt + koff);
              const esimd::simd<bf16, 128> dh = sld<bf16, 128>(kSlmDh + static_cast<uint32_t>(jb * 256));
              Sa = xmx::dpas<8, 8, float, float, bf16, bf16>(Sa, kh, dh);
              if constexpr (!FastBf16) {
                const esimd::simd<bf16, 256> kl = esimd::block_load<bf16, 256>(ktl + koff);
                const esimd::simd<bf16, 128> dl = sld<bf16, 128>(kSlmDl + static_cast<uint32_t>(jb * 256));
                Sa = xmx::dpas<8, 8, float, float, bf16, bf16>(Sa, kl, dh);
                Sa = xmx::dpas<8, 8, float, float, bf16, bf16>(Sa, kh, dl);
              }
            }

            {
              const uint32_t roff = static_cast<uint32_t>(cb * 64);
              const esimd::simd<float, 16> orow =
                  esimd::slm_block_load<float, 16>(kSlmOut + 0u + roff) +
                  esimd::slm_block_load<float, 16>(kSlmOut + 512u + roff) +
                  esimd::slm_block_load<float, 16>(kSlmOut + 1024u + roff) +
                  esimd::slm_block_load<float, 16>(kSlmOut + 1536u + roff);
              esimd::slm_scatter<float, 16>(kSlmYPart + t_scat_b, orow);
            }
            esimd::barrier();

#pragma unroll
            for (int dt = 0; dt < 2; ++dt) {
              const int t = cb * 2 + dt;
              const int r = base + t;
              if (r < rows) {
                const esimd::simd<float, 8> ov = esimd::slm_block_load<float, 8>(kSlmYPart + static_cast<uint32_t>(t * 32));
                const esimd::simd<float, 8> gv = esimd::block_load<float, 8>(
                    qkvg + static_cast<size_t>(r) * stride_qkvg + ch + h * kDv + r0);
                const esimd::simd<float, 8> gated = ov * (0.08838834764831845f * (gv * sigmoid_v(gv)));
                esimd::block_store<float, 8>(res_scratch + static_cast<size_t>(r) * v_w + h * kDv + r0, gated);
              }
            }
            if (chunk_id + 1 < n_chunks)
              esimd::barrier();
          }

#pragma unroll
          for (int rr = 0; rr < kVRows; ++rr)
            esimd::block_store<float, 16>(Sp + rr * kDk, Sa.template select<16, 1>(rr * 16));
        });
    };
    if (gdp_fast_mode >= 2)
      launch_scan_par.template operator()<true>();
    else
      launch_scan_par.template operator()<false>();

    const size_t total_rh = static_cast<size_t>(rows) * static_cast<size_t>(lh);
    constexpr size_t kNormWg = 64;
    const size_t norm_global = ((total_rh + kNormWg - 1) / kNormWg) * kNormWg;
    q.parallel_for<NemoGdpNormK>(
        sycl::nd_range<1>(norm_global, kNormWg), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
          const size_t idx = it.get_global_id(0);
          if (idx >= total_rh)
            return;
          const size_t h_idx = idx % static_cast<size_t>(lh);
          const esimd::simd<float, kDv> v = esimd::block_load<float, kDv>(res_scratch + idx * kDv);
          const esimd::simd<float, kDv> nw = esimd::block_load<float, kDv>(norm + h_idx * kDv);
          const float ss = esimd::reduce<float>(v * v, std::plus<>{});
          const float inv = esimd::rsqrt(esimd::simd<float, 1>(ss / float(kDv) + 1e-5f))[0];
          const esimd::simd<bf16, kDv> out_b(v * inv * nw);
          esimd::block_store<bf16, kDv>(result_bf16 + idx * kDv, out_b);
        });
    return;
  }

  // ---- Kernel 2: NemoGdpScanK (one WG of 8 ESIMD threads per head; each thread owns 8 value rows of S) ----
  q.parallel_for<NemoGdpScanK>(
      sycl::nd_range<1>(static_cast<size_t>(lh) * kItems, kItems),
      [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
        // SLM layout (total = 46,592 B < 64 KB):
        //   kSW  =     0 : Wk^T   24 blocks x 512 B = 12288 B
        //   kSQ  = 12288 : Qg^T    8 blocks x 512 B =  4096 B
        //   kSK  = 16384 : Kt hi  24 blocks x 512 B = 12288 B
        //   kSKL = 28672 : Kt lo  24 blocks x 512 B = 12288 B
        //   kSM  = 40960 : M^T     3 blocks x 512 B =  1536 B  (total 83 blocks = 42496 B)
        //   kSO  = 42496 : Gated output [16 tokens][64 val] float = 4096 B (for fused per-head RMSNorm!)
        constexpr uint32_t kSW = 0;
        constexpr uint32_t kSQ = 12288;
        constexpr uint32_t kSK = 16384;
        constexpr uint32_t kSKL = 28672;
        constexpr uint32_t kSM = 40960;
        constexpr uint32_t kSO = 42496;
        constexpr int kBlk = 83;
        esimd::slm_init<kSO + kC * kDv * 4>();

        const int h = static_cast<int>(it.get_group(0));
        const int li = static_cast<int>(it.get_local_id(0));
        const int r0 = li * kVRows;  // 0, 8, ..., 56

        // Load S[r0..r0+7][128] into registers as [8 cb][8 rows][16 dims]
        float *Sp = state + static_cast<size_t>(h * kDv + r0) * kDk;
        esimd::simd<float, kVRows * kDk> Sa;
#pragma unroll
        for (int rr = 0; rr < kVRows; ++rr) {
          esimd::simd<float, kDk> row = esimd::block_load<float, kDk>(Sp + rr * kDk);
#pragma unroll
          for (int cb = 0; cb < 8; ++cb)
            Sa.template select<16, 1>(cb * 128 + rr * 16) = row.template select<16, 1>(cb * 16);
        }

        // Load per-head RMSNorm weights [64] once
        esimd::simd<float, kDv> norm_w = esimd::block_load<float, kDv>(norm + h * kDv);

        for (int chunk_id = 0; chunk_id < n_chunks; ++chunk_id) {
          const int base = chunk_id * kC;
          const size_t unit = static_cast<size_t>(chunk_id) * lh + h;
          esimd::barrier();

          // Stage all 83 VNNI blocks into SLM cooperatively across 8 threads (10 or 11 blocks/thread)
          for (int b = li; b < kBlk; b += kItems) {
            const bf16 *src = b < 24   ? (wk + unit * kWkE + b * 256)
                              : b < 32 ? (qg + unit * kQgE + (b - 24) * 256)
                              : b < 56 ? (kt + unit * kKtE + (b - 32) * 256)
                              : b < 80 ? (ktl + unit * kKtE + (b - 56) * 256)
                                       : (mt + unit * kMtE + (b - 80) * 256);
            sst<bf16, 256>(static_cast<uint32_t>(b * 512), esimd::block_load<bf16, 256>(src));
          }

          // Load U_v^T [8 rows][48] for this thread
          esimd::simd<float, kVRows * kU> uvt;
          const float *uu = uv + unit * kUvE + r0 * kU;
#pragma unroll
          for (int rr = 0; rr < kVRows; ++rr) {
            uvt.template select<32, 1>(rr * kU) = esimd::block_load<float, 32>(uu + rr * kU);
            uvt.template select<16, 1>(rr * kU + 32) = esimd::block_load<float, 16>(uu + rr * kU + 32);
          }
          const float gc = gcv[unit];
          esimd::barrier();

          // 1. Y = S @ Q_g^T ([8 v][16 t]) and X = S @ W_k^T ([8 v][48 i]) -> Delta = U_v^T - X (split hi/lo)
          esimd::simd<float, 128> Y(0.f);
#pragma unroll
          for (int cb = 0; cb < 8; ++cb) {
            esimd::simd<bf16, 256> bq = sld<bf16, 256>(kSQ + static_cast<uint32_t>(cb * 512));
            esimd::simd<bf16, 128> ah(Sa.template select<128, 1>(cb * 128));
            Y = xmx::dpas<8, 8, float, float, bf16, bf16>(Y, bq, ah);
          }

          esimd::simd<bf16, 3 * 128> Dh, Dl;  // Delta hi/lo [3 ib][8 v][16 i]
#pragma unroll
          for (int ib = 0; ib < 3; ++ib) {
            esimd::simd<float, 128> X(0.f);
#pragma unroll
            for (int cb = 0; cb < 8; ++cb) {
              esimd::simd<bf16, 256> bw = sld<bf16, 256>(kSW + static_cast<uint32_t>((ib * 8 + cb) * 512));
              esimd::simd<bf16, 128> ah(Sa.template select<128, 1>(cb * 128));
              X = xmx::dpas<8, 8, float, float, bf16, bf16>(X, bw, ah);
            }
            esimd::simd<float, 128> df;
#pragma unroll
            for (int rr = 0; rr < kVRows; ++rr)
              df.template select<16, 1>(rr * 16) = uvt.template select<16, 1>(rr * kU + ib * 16);
            df -= X;
            esimd::simd<bf16, 128> dh(df);
            Dh.template select<128, 1>(ib * 128) = dh;
            Dl.template select<128, 1>(ib * 128) = esimd::simd<bf16, 128>(df - esimd::simd<float, 128>(dh));
          }

          // 2. O = Y + Delta @ M^T ([8 v][16 t]) via hi/lo DPAS
#pragma unroll
          for (int jb = 0; jb < 3; ++jb) {
            esimd::simd<bf16, 256> bm = sld<bf16, 256>(kSM + static_cast<uint32_t>(jb * 512));
            Y = xmx::dpas<8, 8, float, float, bf16, bf16>(Y, bm, Dh.template select<128, 1>(jb * 128).read());
            Y = xmx::dpas<8, 8, float, float, bf16, bf16>(Y, bm, Dl.template select<128, 1>(jb * 128).read());
          }

          // 3. State update: S = gc * S + Delta @ K_suf (hi/lo DPAS: hh + hl + lh)
#pragma unroll
          for (int cb = 0; cb < 8; ++cb) {
            esimd::simd<float, 128> s_blk = Sa.template select<128, 1>(cb * 128) * gc;
#pragma unroll
            for (int jb = 0; jb < 3; ++jb) {
              const uint32_t koff = static_cast<uint32_t>((cb * 3 + jb) * 512);
              esimd::simd<bf16, 256> kh = sld<bf16, 256>(kSK + koff);
              esimd::simd<bf16, 256> kl = sld<bf16, 256>(kSKL + koff);
              esimd::simd<bf16, 128> dh = Dh.template select<128, 1>(jb * 128);
              esimd::simd<bf16, 128> dl = Dl.template select<128, 1>(jb * 128);
              s_blk = xmx::dpas<8, 8, float, float, bf16, bf16>(s_blk, kh, dh);
              s_blk = xmx::dpas<8, 8, float, float, bf16, bf16>(s_blk, kl, dh);
              s_blk = xmx::dpas<8, 8, float, float, bf16, bf16>(s_blk, kh, dl);
            }
            Sa.template select<128, 1>(cb * 128) = s_blk;
          }

          // 4. Scale * SiLU(gate) -> write [16 t][8 v] to SLM kSO, barrier, then each thread norms 2 tokens [64 v] -> bf16!
#pragma unroll
          for (int t = 0; t < kC; ++t) {
            const int r = base + t;
            esimd::simd<float, kVRows> ov(0.f);
            if (r < rows) {
              esimd::simd<float, kVRows> gv =
                  esimd::block_load<float, kVRows>(qkvg + static_cast<size_t>(r) * stride_qkvg + ch + h * kDv + r0);
              esimd::simd<float, kVRows> gate = gv * sigmoid_v(gv);
#pragma unroll
              for (int rr = 0; rr < kVRows; ++rr)
                ov[rr] = float(Y[rr * kC + t]) * 0.08838834764831845f * float(gate[rr]);
            }
            esimd::slm_block_store<float, kVRows>(kSO + static_cast<uint32_t>((t * kDv + r0) * 4), ov);
          }
          esimd::barrier();

          // Thread li handles 2 tokens: t = li*2, li*2+1 -> full 64-dim per-head RMSNorm -> global result_bf16
#pragma unroll
          for (int dt = 0; dt < 2; ++dt) {
            const int t = li * 2 + dt;
            const int r = base + t;
            if (r < rows) {
              esimd::simd<float, kDv> v = esimd::slm_block_load<float, kDv>(kSO + static_cast<uint32_t>(t * kDv * 4));
              const float ss = esimd::reduce<float>(v * v, std::plus<>{});
              const float inv = esimd::rsqrt(esimd::simd<float, 1>(ss / float(kDv) + 1e-5f))[0];
              esimd::simd<bf16, kDv> out_b(v * inv * norm_w);
              esimd::block_store<bf16, kDv>(result_bf16 + static_cast<size_t>(r) * v_w + h * kDv, out_b);
            }
          }
        }

        // Write updated state back to global memory
#pragma unroll
        for (int rr = 0; rr < kVRows; ++rr) {
          esimd::simd<float, kDk> row;
#pragma unroll
          for (int cb = 0; cb < 8; ++cb)
            row.template select<16, 1>(cb * 16) = Sa.template select<16, 1>(cb * 128 + rr * 16);
          esimd::block_store<float, kDk>(Sp + rr * kDk, row);
        }
      });
}

}  // namespace xenithium::kernels::nemo_gdp
