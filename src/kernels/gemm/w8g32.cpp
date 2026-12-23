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
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/experimental/esimd/math.hpp>

#include "xenithium/kernels/tile/dpas_int8.hpp"

namespace xenithium::kernels {

template <int M, int CH, int HS, int KS>
class W8G32Rows;
template <int M, int CH, int KS>
class W8G32Glu;
template <int NT>
class W8G32Pf;
template <int NT>
class W8G32PfA8;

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
// Part `part` of KS of the k chain: rows [m0, m0 + R) of tile t.
template <int R, int KS>
inline esimd::simd<float, R * kW> part_sums(const Job &J, int t, int m0, int part) SYCL_ESIMD_FUNCTION {
  esimd::simd<float, R * kW> acc(0.f);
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
    esimd::simd<float, R * kW> sum(0.f);
#pragma unroll
    for (int j = 0; j < 2; ++j)
      dpas_rows<R>(sum, widen(c.template select<kCall, 1>(j * kCall).read()), a.template select<R * kKCall, 1>(j * R * kKCall).read());
    const esimd::simd<float, kW> s = sb;
    fold<R>(acc, 0, sum, s);
    c = cn;
  }
  return acc;
}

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
      if (active) acc = part_sums<R, KS>(J, t, m0, part);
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

// ---- [gate | up] with swiglu in the epilogue, 1-32 rows ---------------------------------------------------------
// Work-group = kPairs gate / up tile pairs x 2 KS items: [0, KS) the k parts of gate tile t, [KS, 2 KS) those of up tile
// t + n_half / 16. Rows 16-31 are work-groups of their own (32 items at most). The parts add up as launch_rows adds them,
// then h = bf16(s(g) u) with g, u = bf16 of the sums and s(g) from kernels:swiglu_table by g's bits, as w4a16_gemm's
// glu_row_from_slm: h is swiglu's output bit for bit. Registers: launch_rows'.
template <int M, int CH, int KS>
sycl::event launch_glu(sycl::queue &q, const Job &job, const float *tab, bf16 *h) {
  constexpr int R = M * CH, kAcc = R * kW, kItems = 2 * KS, kPairs = std::max(1, 16 / kItems), kWgItems = kPairs * kItems;
  static_assert(kWgItems <= 32 && R <= 16);
  const Job J = job;
  const int htiles = J.tiles / 2, cols = (htiles + kPairs - 1) / kPairs, rbs = (J.m + R - 1) / R;
  return q.submit([&](sycl::handler &hd) {
    hd.parallel_for<W8G32Glu<M, CH, KS>>(sycl::nd_range<1>(static_cast<size_t>(cols) * rbs * kWgItems, kWgItems), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
      esimd::slm_init<kWgItems * kAcc * sizeof(float)>();
      const int gid = static_cast<int>(it.get_group(0)), lid = static_cast<int>(it.get_local_id(0));
      const int rb = gid >= cols ? 1 : 0, col = gid - rb * cols;  // at most two row blocks
      const int item = lid % kItems, part = item % KS, half = item / KS;
      const int t = col * kPairs + lid / kItems, m0 = rb * R;
      const bool active = t < htiles;
      if (active) {
        esimd::simd<float, kAcc> acc = part_sums<R, KS>(J, t + half * htiles, m0, part);
#pragma unroll
        for (int r = 0; r < R; ++r)
          esimd::slm_block_store<float, kW>(static_cast<uint32_t>((lid * kAcc + r * kW) * sizeof(float)), acc.template select<kW, 1>(r * kW).read());
      }
      esimd::barrier();
      if (!active) return;
      const auto sum_of = [&](int slot, int r) SYCL_ESIMD_FUNCTION {
        esimd::simd<float, kW> v = esimd::slm_block_load<float, kW>(static_cast<uint32_t>((slot * kAcc + r * kW) * sizeof(float)));
#pragma unroll
        for (int p = 1; p < KS; ++p) v += esimd::slm_block_load<float, kW>(static_cast<uint32_t>(((slot + p) * kAcc + r * kW) * sizeof(float)));
        return v;
      };
      const int slot = lid - item;
      for (int r = item; r < R && m0 + r < J.m; r += kItems) {
        esimd::simd<bf16, kW> gb = sum_of(slot, r);
        const esimd::simd<bf16, kW> ub = sum_of(slot + KS, r);
        const esimd::simd<float, kW> u = ub;
        const esimd::simd<uint32_t, kW> off = esimd::simd<uint32_t, kW>(gb.template bit_cast_view<uint16_t>().read()) * 4u;
        const esimd::simd<float, kW> sg = esimd::gather<float, kW>(tab, off);
        const esimd::simd<bf16, kW> hv = sg * u;
        hv.copy_to(h + static_cast<size_t>(m0 + r) * J.ld + static_cast<size_t>(t) * kW);
      }
    });
  });
}

template <int M, int CH>
sycl::event glu_ks(sycl::queue &q, const Job &J, const float *tab, bf16 *h, int ks) {
  switch (ks) {
    case 16: return launch_glu<M, CH, 16>(q, J, tab, h);
    case 8: return launch_glu<M, CH, 8>(q, J, tab, h);
    case 4: return launch_glu<M, CH, 4>(q, J, tab, h);
    case 2: return launch_glu<M, CH, 2>(q, J, tab, h);
    default: return launch_glu<M, CH, 1>(q, J, tab, h);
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

// ---- 33+ rows on int8 activations (PfA8) ------------------------------------------------------------------------------
// launch_pf's work-group with the codes as s8 operands in SLM and one s8 x s8 DPAS per 32 k. A row's int8 codes carry one
// fp32 scale per 128-k group (or one per row: PfA8::row). Per tile and 128-k group: t = sum over its 32-k groups of
// float(int32 sum) x weight scale, then acc = fma(t, activation scale, acc).
// The int32 sums reach fp32 without a convert (it would cost the fold as much again as the fma does): each DPAS starts at
// the bits of kMagic = 1.5 x 2^23, and |sum| <= 32 x 127 x 127 < 2^22, so its int32 result read as fp32 is kMagic + sum
// exactly; t starts at -kMagic x (the group's weight scales summed) and the fmas cancel it. What rounds is t near
// 4 kMagic x scale: at most 2 units of the int32 sum per fma, far under the activations' own rounding.
// Registers of 128 (modeled, NT = 2): acc 32, t 32, sum 8, A 8 + the next group's 8, one SLM operand 8, the next block's
// codes 8, scales 2 = 106.
constexpr float kMagic = 12582912.f;
constexpr int32_t kMagicBits = 0x4B400000;

// The two stored 16-k VNNI-2 blocks of a 32-k group as one VNNI-4 s8 operand (pf_dense.cpp's to_s8_operand_dw).
inline esimd::simd<int8_t, kPair> s8_operand(esimd::simd<int8_t, kPair> codes) SYCL_ESIMD_FUNCTION {
  esimd::simd<uint16_t, kPair / 2> raw = codes.template bit_cast_view<uint16_t>().read();
  esimd::simd<uint32_t, kPair / 4> out;
#pragma unroll
  for (int k4 = 0; k4 < 8; ++k4) {
    const esimd::simd<uint32_t, 16> lo = raw.template select<16, 1>(2 * k4 * 16);
    const esimd::simd<uint32_t, 16> hi = raw.template select<16, 1>((2 * k4 + 1) * 16);
    out.template select<16, 1>(k4 * 16) = lo | (hi << 16);
  }
  return out.template bit_cast_view<int8_t>().read();
}

template <int NT>
sycl::event launch_pf_a8(sycl::queue &q, const Job &job, const PfA8 &a8, bool rows_first) {
  constexpr int kWg = 16, MB = 16, kAcc = MB * kW, kOps = kGroup / kI8G32;
  static_assert(NT * kOps <= kWg, "one staged operand per item");
  const Job J = job;
  const int8_t *aq = a8.q;
  const float *as = a8.s;
  const int k = J.full * kGroup + J.tail * kI8G32, lds = a8.row ? 0 : pf_a8_ld(J.m);
  const int rbs = (J.m + kWg * MB - 1) / (kWg * MB), cbs = (J.tiles + NT - 1) / NT;
  return q.submit([&](sycl::handler &h) {
    h.parallel_for<W8G32PfA8<NT>>(sycl::nd_range<1>(static_cast<size_t>(rbs) * cbs * kWg, kWg), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
      esimd::slm_init<2 * NT * kOps * kPair>();
      const int gid = static_cast<int>(it.get_group(0)), lid = static_cast<int>(it.get_local_id(0));
      const int rb = rows_first ? gid / cbs : gid % rbs, cb = rows_first ? gid % cbs : gid / rbs;
      const int m0 = (rb * kWg + lid) * MB, t0 = cb * NT, blocks = J.full + (J.tail > 0 ? 1 : 0);
      const bool rows = m0 < J.m;
      const auto ops_of = [&](int g) SYCL_ESIMD_FUNCTION -> int { return g < J.full ? kOps : J.tail; };
      // this item stages operand lid % kOps of tile lid / kOps; a block's codes are on their way while the one before computes
      const int st = t0 + lid / kOps, so = lid % kOps;
      const auto stages = [&](int g) SYCL_ESIMD_FUNCTION -> bool { return lid < NT * kOps && st < J.tiles && g < blocks && so < ops_of(g); };
      const auto slm_at = [&](int g, int op) SYCL_ESIMD_FUNCTION -> uint32_t { return static_cast<uint32_t>(((g & 1) * NT * kOps + op) * kPair); };
      const unsigned aw = static_cast<unsigned>(k - 1), ah = static_cast<unsigned>(J.m - 1);
      const auto load_aq = [&](int k0) SYCL_ESIMD_FUNCTION { return esimd::load_2d<uint32_t, 8, MB>(reinterpret_cast<const uint32_t *>(aq), aw, ah, aw, k0 / 4, m0); };
      esimd::simd<float, NT * kAcc> acc(0.f);
      esimd::simd<int8_t, kPair> codes;
      if (stages(0)) esimd::slm_block_store<int8_t, kPair>(slm_at(0, lid), s8_operand(load_codes(J, code_at(J, 0, st, so))));
      if (stages(1)) codes = load_codes(J, code_at(J, 1, st, so));
      esimd::simd<uint32_t, MB * 8> a_next;
      if (rows) a_next = load_aq(0);
      for (int g = 0; g < blocks; ++g) {
        esimd::barrier();
        if (rows) {
          const int ops = ops_of(g);
          esimd::simd<float, NT * kAcc> t;
#pragma unroll
          for (int tt = 0; tt < NT; ++tt) {
            if (t0 + tt >= J.tiles) continue;
            esimd::simd<float, kW> off(0.f);
            for (int i = 0; i < ops; ++i) off += esimd::simd<float, kW>(esimd::block_load<bf16, kW>(J.scale + code_at(J, g, t0 + tt, i) / kI8G32));
            off *= -kMagic;
#pragma unroll
            for (int r = 0; r < MB; ++r) t.template select<kW, 1>(tt * kAcc + r * kW) = off;
          }
          for (int i = 0; i < ops; ++i) {
            esimd::simd<uint32_t, MB * 8> au = a_next;
            const int k1 = g * kGroup + (i + 1) * kI8G32;
            if (k1 < k) a_next = load_aq(k1);
            esimd::simd<int8_t, MB * kI8G32> a = au.template bit_cast_view<int8_t>().read();
#pragma unroll
            for (int tt = 0; tt < NT; ++tt) {
              if (t0 + tt >= J.tiles) continue;
              const esimd::simd<int8_t, kPair> b = esimd::slm_block_load<int8_t, kPair>(slm_at(g, tt * kOps + i));
              const esimd::simd<float, kW> s = esimd::block_load<bf16, kW>(J.scale + code_at(J, g, t0 + tt, i) / kI8G32);
#pragma unroll
              for (int c = 0; c < MB / 8; ++c) {
                esimd::simd<int32_t, 8 * kW> sum(kMagicBits);
                sum = dpas::accumulate<8>(sum, b, a.template select<8 * kI8G32, 1>(c * 8 * kI8G32).read());
                fold<8>(t, tt * kAcc + c * 8 * kW, sum.template bit_cast_view<float>().read(), s);
              }
            }
          }
          const esimd::simd<float, MB> sa = esimd::block_load<float, MB>(as + static_cast<size_t>(g) * lds + m0);
#pragma unroll
          for (int tt = 0; tt < NT; ++tt)
#pragma unroll
            for (int r = 0; r < MB; ++r) {
              const int at = tt * kAcc + r * kW;
              const esimd::simd<float, kW> x = t.template select<kW, 1>(at), y = acc.template select<kW, 1>(at), sr(static_cast<float>(sa[r]));
              acc.template select<kW, 1>(at) = xesimd::fma(x, sr, y);
            }
        }
        if (stages(g + 1)) {
          esimd::slm_block_store<int8_t, kPair>(slm_at(g + 1, lid), s8_operand(codes));
          if (stages(g + 2)) codes = load_codes(J, code_at(J, g + 2, st, so));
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
// XEN_W8_PF_A8 (off | row | group; unset or empty = off) sets the mode at its first use, w8g32_pf_set_a8 after that.
W8PfA8 pf_a8_from_env() {
  const char *e = std::getenv("XEN_W8_PF_A8");
  const std::string_view v = e ? e : "";
  if (v.empty() || v == "off") return W8PfA8::off;
  if (v != "row" && v != "group") throw std::invalid_argument("XEN_W8_PF_A8: off, row or group, got " + std::string(v));
  std::fprintf(stderr, "w8g32: XEN_W8_PF_A8=%s: prefill calls of 33+ rows run on int8 activations\n", e);
  return v == "row" ? W8PfA8::row : W8PfA8::group;
}
std::atomic<W8PfA8> &pf_a8_mode() {
  static std::atomic<W8PfA8> mode{pf_a8_from_env()};
  return mode;
}
PfA8 own_a8(sycl::queue &q, int m, int k, bool row) {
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
    const PfA8 d = a8 ? *a8 : own_a8(q, m, w.k, mode == W8PfA8::row);
    if (!d.s) throw std::invalid_argument("w8g32_pf: a PfA8 without scales");
    if (!d.ready) pf_a8_quantize(q, m, a, lda, w.k, d);
    const bool rows_first = m > w.n;
    return wgs2 >= 128 ? launch_pf_a8<2>(q, J, d, rows_first) : launch_pf_a8<1>(q, J, d, rows_first);
  }
  if (m <= kStepRows32) return run_rows(q, J, 1);
  const bool rows_first = 2ll * m > w.n;  // A (2 bytes) outweighs the codes: a row block's work-groups side by side
  return wgs2 >= 128 ? launch_pf<2>(q, J, rows_first) : launch_pf<1>(q, J, rows_first);
}

}  // namespace xenithium::kernels
