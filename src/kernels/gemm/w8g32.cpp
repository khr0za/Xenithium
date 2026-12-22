#include "xenithium/kernels/gemm/w8g32.hpp"

#include <algorithm>
#include <stdexcept>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/experimental/esimd/math.hpp>

namespace xenithium::kernels {

template <int M, int CH, int HS, int KS>
class W8G32Rows;
template <int NT>
class W8G32Pf;

namespace {

namespace esimd = sycl::ext::intel::esimd;
namespace xesimd = sycl::ext::intel::experimental::esimd;
namespace xmx = esimd::xmx;
using bf16 = sycl::ext::oneapi::bfloat16;

constexpr int kW = 16;                       // columns per tile = DPAS exec width
constexpr int kKCall = 16;                   // k per bf16 DPAS call
constexpr int kCall = kDenseCallElems;       // 256 codes of one call
constexpr int kPair = 2 * kCall;             // the codes of one 32-k group and tile
constexpr int kGroup = 128;
constexpr int kBlock = kDenseCalls * kCall;  // the codes of one 128-k group and tile
constexpr size_t kStreamBytes = 2ull << 20;  // as dense.cpp: a 1-8-row call reads a matrix this large past L2
constexpr auto kStream = esimd::properties{esimd::cache_hint_L1<esimd::cache_hint::streaming>,
                                           esimd::cache_hint_L2<esimd::cache_hint::uncached>, esimd::alignment<16>};
constexpr auto kCached = esimd::properties{esimd::cache_hint_L1<esimd::cache_hint::cached>, esimd::cache_hint_L2<esimd::cache_hint::cached>};

struct Job {
  const int8_t *w = nullptr;
  const bf16 *scale = nullptr;
  int n = 0, tiles = 0, full = 0, tail = 0;  // full 128-k groups, then `tail` 32-k groups
  const bf16 *a = nullptr;
  int lda = 0, m = 0;
  float *f32 = nullptr;
  bf16 *b16 = nullptr;
  int ld = 0;
  bool a2d = false;     // `a` allows the 2D loads
  bool stream = false;  // weight loads past L2
};

// Where the codes and scales of 32-k group i of block (g, t) start; g == full is the tail.
inline size_t code_at(const Job &J, int g, int t, int i) SYCL_ESIMD_FUNCTION {
  if (g < J.full) return (static_cast<size_t>(g) * J.tiles + t) * kBlock + static_cast<size_t>(i) * kPair;
  return static_cast<size_t>(J.full) * J.tiles * kBlock + (static_cast<size_t>(t) * J.tail + i) * kPair;
}

inline esimd::simd<int8_t, kPair> load_codes(const Job &J, size_t at) SYCL_ESIMD_FUNCTION {
  if (J.stream) return esimd::block_load<int8_t, kPair>(J.w + at, kStream);
  return esimd::block_load<int8_t, kPair>(J.w + at);
}

inline esimd::simd<bf16, kCall> widen(esimd::simd<int8_t, kCall> c) SYCL_ESIMD_FUNCTION {
  esimd::simd<bf16, kCall> b;
  const esimd::simd<float, kCall / 2> lo = c.template select<kCall / 2, 1>(0);
  b.template select<kCall / 2, 1>(0) = lo;
  const esimd::simd<float, kCall / 2> hi = c.template select<kCall / 2, 1>(kCall / 2);
  b.template select<kCall / 2, 1>(kCall / 2) = hi;
  return b;
}

// Rows [m0, m0 + M) at k0..k0 + 31 as two [M][16] DPAS operands; rows past J.m are 0.
template <int M>
inline esimd::simd<bf16, 2 * M * kKCall> load_a(const Job &J, int m0, int k0) SYCL_ESIMD_FUNCTION {
  if constexpr (M > 1)
    if (J.a2d) {
      const unsigned pitch = static_cast<unsigned>(J.lda * 2 - 1);
      esimd::simd<uint16_t, 2 * M * kKCall> u =
          esimd::load_2d<uint16_t, kKCall, M, 2>(reinterpret_cast<const uint16_t *>(J.a), pitch, static_cast<unsigned>(J.m - 1), pitch, k0, m0);
      return u.template bit_cast_view<bf16>().read();
    }
  esimd::simd<uint16_t, 2 * M * kKCall> u(uint16_t{0});
#pragma unroll
  for (int r = 0; r < M; ++r)
    if (m0 + r < J.m) {
      esimd::simd<uint16_t, 32> v = esimd::block_load<uint16_t, 32>(reinterpret_cast<const uint16_t *>(J.a) + static_cast<size_t>(m0 + r) * J.lda + k0);
      u.template select<kKCall, 1>(r * kKCall) = v.template select<kKCall, 1>(0);
      u.template select<kKCall, 1>((M + r) * kKCall) = v.template select<kKCall, 1>(kKCall);
    }
  return u.template bit_cast_view<bf16>().read();
}

// sum (R rows) += one DPAS call per chain of up to 8 rows.
template <int R>
inline void dpas_rows(esimd::simd<float, R * kW> &sum, esimd::simd<bf16, kCall> b, esimd::simd<bf16, R * kKCall> a) SYCL_ESIMD_FUNCTION {
  constexpr int M = R < 8 ? R : 8;
#pragma unroll
  for (int c = 0; c < R / M; ++c) {
    esimd::simd<float, M * kW> s = sum.template select<M * kW, 1>(c * M * kW);
    sum.template select<M * kW, 1>(c * M * kW) =
        xmx::dpas<8, M, float, float, bf16, bf16>(s, b, a.template select<M * kKCall, 1>(c * M * kKCall).read());
  }
}

// acc[r] = fma(sum[r], s, acc[r]): one 32-k group folded into the rows' fp32 sums.
template <int R, int N>
inline void fold(esimd::simd<float, N> &acc, int at, esimd::simd<float, R * kW> sum, esimd::simd<float, kW> s) SYCL_ESIMD_FUNCTION {
#pragma unroll
  for (int r = 0; r < R; ++r) {
    const esimd::simd<float, kW> x = sum.template select<kW, 1>(r * kW), y = acc.template select<kW, 1>(at + r * kW);
    acc.template select<kW, 1>(at + r * kW) = xesimd::fma(x, s, y);
  }
}

inline void store_row(const Job &J, int row, int t, esimd::simd<float, kW> v) SYCL_ESIMD_FUNCTION {
  const size_t at = static_cast<size_t>(row) * J.ld + static_cast<size_t>(t) * kW;
  if (J.f32) v.copy_to(J.f32 + at);
  if (J.b16) {
    const esimd::simd<bf16, kW> b = v;
    b.copy_to(J.b16 + at);
  }
}

// ---- 1-32 rows: the weights straight into registers --------------------------------------------------------
// An item computes R = M x CH rows of one tile over its part of the 128-k groups (HS = 2: two items carry rows 0-15 and
// 16-31). Registers of 128 (modeled, R = 16): acc 16, sum 16, A 16, codes 8 + the next group's 8, one widened call 8 and
// its fp32 half 8, scales 2 = 82.
template <int M, int CH, int HS, int KS>
sycl::event launch_rows(sycl::queue &q, const Job &job) {
  constexpr int R = M * CH, kAcc = R * kW;
  constexpr int kTilesWg = std::max(1, 16 / (KS * HS)), kWgItems = kTilesWg * KS * HS;
  static_assert(kWgItems <= 32 && R <= 16);
  const Job J = job;
  const size_t wgs = static_cast<size_t>((J.tiles + kTilesWg - 1) / kTilesWg);
  return q.submit([&](sycl::handler &h) {
    h.parallel_for<W8G32Rows<M, CH, HS, KS>>(sycl::nd_range<1>(wgs * kWgItems, kWgItems), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
      if constexpr (KS > 1) esimd::slm_init<kWgItems * kAcc * sizeof(float)>();
      const int lid = static_cast<int>(it.get_local_id(0));
      const int part = lid % KS, half = lid / KS % HS, tw = lid / (KS * HS);
      const int t = static_cast<int>(it.get_group(0)) * kTilesWg + tw, m0 = half * R;
      const bool active = t < J.tiles && m0 < J.m;
      esimd::simd<float, kAcc> acc(0.f);
      if (active) {
        // 32-k groups [i0, i1): this part's full blocks, the last part also the tail
        constexpr int kPer = kGroup / kI8G32;
        const int i0 = part * J.full / KS * kPer, i1 = (part + 1) * J.full / KS * kPer + (part == KS - 1 ? J.tail : 0);
        esimd::simd<int8_t, kPair> c = load_codes(J, code_at(J, i0 / kPer, t, 0));
        for (int i = i0; i < i1; ++i) {
          const int g = i / kPer;
          if (!J.stream && i % kPer == 0 && g + 1 < J.full && i + kPer < i1) {
            const size_t next = code_at(J, g + 1, t, 0);
#pragma unroll
            for (int j = 0; j < kBlock / 256; ++j) esimd::prefetch<uint32_t, 64>(reinterpret_cast<const uint32_t *>(J.w + next) + j * 64, kCached);
            esimd::prefetch<uint32_t, 32>(reinterpret_cast<const uint32_t *>(J.scale + next / kI8G32), kCached);
          }
          // the next group's codes are on their way while this group computes
          esimd::simd<int8_t, kPair> cn;
          if (i + 1 < i1) cn = load_codes(J, code_at(J, (i + 1) / kPer, t, (i + 1) % kPer));
          const esimd::simd<bf16, kW> sb = esimd::block_load<bf16, kW>(J.scale + code_at(J, g, t, i % kPer) / kI8G32);
          esimd::simd<bf16, 2 * R * kKCall> a = load_a<R>(J, m0, i * kI8G32);
          esimd::simd<float, kAcc> sum(0.f);
#pragma unroll
          for (int j = 0; j < 2; ++j)
            dpas_rows<R>(sum, widen(c.template select<kCall, 1>(j * kCall).read()), a.template select<R * kKCall, 1>(j * R * kKCall).read());
          const esimd::simd<float, kW> s = sb;
          fold<R>(acc, 0, sum, s);
          c = cn;
        }
      }
      if constexpr (KS == 1) {
        if (!active) return;
#pragma unroll
        for (int r = 0; r < R; ++r)
          if (m0 + r < J.m) store_row(J, m0 + r, t, acc.template select<kW, 1>(r * kW).read());
      } else {
        const uint32_t slm = static_cast<uint32_t>((lid - part) * kAcc * sizeof(float));
#pragma unroll
        for (int r = 0; r < R; ++r)
          esimd::slm_block_store<float, kW>(slm + static_cast<uint32_t>((part * kAcc + r * kW) * sizeof(float)), acc.template select<kW, 1>(r * kW).read());
        esimd::barrier();
        if (!active) return;
        for (int r = part; r < R && m0 + r < J.m; r += KS) {
          esimd::simd<float, kW> v = esimd::slm_block_load<float, kW>(slm + static_cast<uint32_t>(r * kW * sizeof(float)));
#pragma unroll
          for (int p = 1; p < KS; ++p) v += esimd::slm_block_load<float, kW>(slm + static_cast<uint32_t>((p * kAcc + r * kW) * sizeof(float)));
          store_row(J, m0 + r, t, v);
        }
      }
    });
  });
}

template <int M, int CH, int HS>
sycl::event rows_ks(sycl::queue &q, const Job &J, int ks) {
  switch (ks) {
    case 16: return launch_rows<M, CH, HS, 16>(q, J);
    case 8: return launch_rows<M, CH, HS, 8>(q, J);
    case 4: return launch_rows<M, CH, HS, 4>(q, J);
    case 2: return launch_rows<M, CH, HS, 2>(q, J);
    default: return launch_rows<M, CH, HS, 1>(q, J);
  }
}

sycl::event run_rows(sycl::queue &q, const Job &J, int ks) {
  if (J.m == 1) return rows_ks<1, 1, 1>(q, J, ks);
  if (J.m <= 4) return rows_ks<4, 1, 1>(q, J, ks);
  if (J.m <= 8) return rows_ks<8, 1, 1>(q, J, ks);
  return J.m <= 16 ? rows_ks<8, 2, 1>(q, J, ks) : rows_ks<8, 2, 2>(q, J, ks);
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

Job job_of(const DenseWeights &w, const bf16 *a, int lda, int m) {
  if (!w.valid() || w.kind != DenseKind::i8g32) throw std::invalid_argument("w8g32: i8g32 weights");
  Job J;
  J.w = static_cast<const int8_t *>(w.w);
  J.scale = w.scale16;
  J.n = w.n;
  J.tiles = w.n / kW;
  J.full = w.k / kGroup;
  J.tail = w.k % kGroup / kI8G32;
  J.a = a;
  J.lda = lda;
  J.m = m;
  J.a2d = reinterpret_cast<uintptr_t>(a) % 64 == 0 && lda * 2 % 16 == 0;
  J.stream = m <= 8 && reinterpret_cast<uintptr_t>(w.w) % 16 == 0 && (w.l2 == DenseL2::stream || w.bytes() >= kStreamBytes);
  return J;
}

}  // namespace

sycl::event w8g32_gemm(sycl::queue &q, int rows, const bf16 *x, const DenseWeights &w, float *y, int ksplit) {
  if (rows < 1 || rows > kMaxShape) throw std::invalid_argument("w8g32_gemm: rows 1..128");
  const int want = std::min({ksplit <= 0 ? dense_auto_ksplit(w.n, w.k) : ksplit, 16, w.k / kGroup});
  int ks = 1;
  while (ks * 2 <= want) ks *= 2;
  sycl::event done;
  for (int r = 0; r < rows; r += kStepRows32) {
    Job J = job_of(w, x + static_cast<size_t>(r) * w.k, w.k, std::min(rows - r, kStepRows32));
    J.f32 = y + static_cast<size_t>(r) * w.n;
    J.ld = w.n;
    done = run_rows(q, J, ks);
  }
  return done;
}

sycl::event w8g32_pf(sycl::queue &q, int m, const DenseWeights &w, const bf16 *a, int lda, const PfOut &out) {
  if (m < 1 || lda < w.k || lda % 8) throw std::invalid_argument("w8g32_pf: bad m / lda");
  if (out.gate) throw std::invalid_argument("w8g32_pf: no PfOut::gate");
  Job J = job_of(w, a, lda, m);
  J.f32 = out.f32;
  J.b16 = out.b16;
  J.ld = out.ld > 0 ? out.ld : w.n;
  if (J.ld < w.n) throw std::invalid_argument("w8g32_pf: ld < n");
  if (m <= kStepRows32) return run_rows(q, J, 1);
  const bool rows_first = 2ll * m > w.n;  // A (2 bytes) outweighs the codes: a row block's work-groups side by side
  // two tiles per work-group where that still gives the card's 2,048 threads a work-group of 16 items each
  const long long wgs2 = static_cast<long long>((J.tiles + 1) / 2) * ((m + 255) / 256);
  return wgs2 >= 128 ? launch_pf<2>(q, J, rows_first) : launch_pf<1>(q, J, rows_first);
}

}  // namespace xenithium::kernels
