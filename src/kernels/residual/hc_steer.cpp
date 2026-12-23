// Xenithium · the steering kernels (ESIMD), hc_steer.hpp.
#include <stdexcept>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/experimental/esimd/math.hpp>

#include "xenithium/kernels/residual/hc_steer.hpp"

namespace xenithium::kernels {
namespace {

namespace esimd = sycl::ext::intel::esimd;
namespace xesimd = sycl::ext::intel::experimental::esimd;
using bf16 = hc_bf16;
using sycl::half;

constexpr int kParts = 8;    // work-items per (row, stream), as the mixers' norm
constexpr int kChunk = 64;   // values per load
constexpr int kStreams = 4;
constexpr int kSums = 16;    // fp32 partials of one item in a reduction

template <bool COMBINE, int PER>
class HcSteer;
template <bool COMBINE, int PER>
class HcSteerScore;
class HcSteerControl;
class HcSteerBias;

inline float f1(esimd::simd<float, 1> v) SYCL_ESIMD_FUNCTION { return v[0]; }
inline float sqrt1(float x) SYCL_ESIMD_FUNCTION { return f1(esimd::sqrt_ieee(esimd::simd<float, 1>(x))); }
inline float div1(float a, float b) SYCL_ESIMD_FUNCTION { return f1(esimd::div_ieee(esimd::simd<float, 1>(a), esimd::simd<float, 1>(b))); }
inline float min1(float a, float b) SYCL_ESIMD_FUNCTION { return a < b ? a : b; }
inline float max1(float a, float b) SYCL_ESIMD_FUNCTION { return a > b ? a : b; }

// The combine's scale of a stream's block: hc_fused.cpp's combine_scale, operation for operation.
inline float block_scale(const float *inj_row, int col, int st) SYCL_ESIMD_FUNCTION {
  const float l = static_cast<float>(bf16(inj_row[col + st]));
  const esimd::simd<float, 1> lv(l / static_cast<float>(kStreams));
  const esimd::simd<float, 1> sg = esimd::inv(esimd::simd<float, 1>(1.f) + esimd::exp(-lv));
  return 2.f * static_cast<float>(sg[0]);
}

// The item's PER values of a stream, with the pending block added when there is one (rounded as the mixers round it).
template <bool COMBINE, int PER>
inline esimd::simd<float, PER> stream_part(const bf16 *res, const bf16 *block, float m) SYCL_ESIMD_FUNCTION {
  esimd::simd<float, PER> out;
#pragma unroll
  for (int c = 0; c < PER; c += kChunk) {
    esimd::simd<float, kChunk> v = esimd::block_load<bf16, kChunk>(res + c);
    if constexpr (COMBINE) {
      const esimd::simd<float, kChunk> b = esimd::block_load<bf16, kChunk>(block + c);
      const esimd::simd<bf16, kChunk> r = b * m + v;
      v = r;
    }
    out.template select<kChunk, 1>(c) = v;
  }
  return out;
}
template <int PER>
inline void store_part(bf16 *res, esimd::simd<float, PER> v) SYCL_ESIMD_FUNCTION {
#pragma unroll
  for (int c = 0; c < PER; c += kChunk) {
    const esimd::simd<float, kChunk> x = v.template select<kChunk, 1>(c);
    esimd::block_store<bf16, kChunk>(res + c, esimd::simd<bf16, kChunk>(x));
  }
}
template <int PER>
inline esimd::simd<float, PER> half_part(const half *p) SYCL_ESIMD_FUNCTION {
  esimd::simd<float, PER> out;
#pragma unroll
  for (int c = 0; c < PER; c += kChunk) out.template select<kChunk, 1>(c) = esimd::simd<float, kChunk>(esimd::block_load<half, kChunk>(p + c));
  return out;
}
template <int PER>
inline float dot(esimd::simd<float, PER> a, esimd::simd<float, PER> b) SYCL_ESIMD_FUNCTION {
  esimd::simd<float, kChunk> acc(0.f);
#pragma unroll
  for (int c = 0; c < PER; c += kChunk) acc += a.template select<kChunk, 1>(c) * b.template select<kChunk, 1>(c);
  return esimd::reduce<float>(acc, std::plus<>());
}

// Sums over a (row, stream) work-group; every item gets them. Two SLM regions in turn: an item can store the next
// reduction's partials while a slower one still reads the last one's.
struct Reduce {
  int part, turn = 0;
  esimd::simd<float, kSums> operator()(const esimd::simd<float, kSums> &mine) SYCL_ESIMD_FUNCTION {
    const uint32_t at = static_cast<uint32_t>(turn) * kParts * kSums * 4;
    turn ^= 1;
    esimd::slm_block_store<float, kSums>(at + static_cast<uint32_t>(part) * kSums * 4, mine);
    esimd::barrier();
    esimd::simd<float, kSums> sum(0.f);
#pragma unroll
    for (int i = 0; i < kParts; ++i) sum += esimd::slm_block_load<float, kSums>(at + static_cast<uint32_t>(i) * kSums * 4);
    return sum;
  }
};

// h' = a h + b d
struct Mix {
  float a, b;
};
inline Mix kept_length(float hh, float hd, float dd, float f, float rho) SYCL_ESIMD_FUNCTION {
  const float uu = hh + f * (2.f * hd + f * dd);
  if (!(uu > 1e-24f)) return {1.f, 0.f};
  const float g = rho * sqrt1(div1(hh, uu));
  return {g, g * f};
}
// Modes 0-3 from |h|^2, h.d, |d|^2.
inline Mix move_of(int mode, int is_cos, float target, float rho, float hh, float hd, float dd) SYCL_ESIMD_FUNCTION {
  if (mode == static_cast<int>(SteerMode::additive)) return {rho, rho};
  if (!(hh > 1e-24f) || !(dd > 1e-24f)) return {rho, 0.f};
  if (mode == static_cast<int>(SteerMode::norm_preserving)) return kept_length(hh, hd, dd, 1.f, rho);
  const float hl = sqrt1(hh), dl = sqrt1(dd), p = div1(hd, dl);
  if (mode == static_cast<int>(SteerMode::clamped)) {
    const float f = min1(1.f, max1(0.f, div1((is_cos ? target * hl : target) - p, dl)));
    return f > 1e-12f ? kept_length(hh, hd, dd, f, rho) : Mix{rho, 0.f};
  }
  const float c0 = min1(1.f, max1(-1.f, div1(p, hl))), c1 = min1(1.f, max1(-1.f, is_cos ? target : div1(target, hl)));
  const float pp = hh - p * p;  // |h|^2 off d
  if (c0 >= c1 || !(pp > 1e-6f * hh)) return {rho, 0.f};
  const float th0 = f1(xesimd::acos(esimd::simd<float, 1>(c0))), th1 = f1(xesimd::acos(esimd::simd<float, 1>(c1)));
  const esimd::simd<float, 1> th(th0 - min1(1.f, dl) * (th0 - th1));
  const float a = rho * hl * div1(f1(esimd::sin(th)), sqrt1(pp));
  return {a, rho * hl * div1(f1(esimd::cos(th)), dl) - a * div1(hd, dd)};
}

template <bool COMBINE, int PER>
sycl::event steer(sycl::queue &q, int rows, bf16 *res, const SteerCombine &cb, const SteerLayer &l, const SteerRow *rowp, const float *alpha) {
  constexpr int H = PER * kParts;
  const bf16 *block = cb.block;
  const float *inj = cb.inj;
  const int inj_ld = cb.inj_ld, inj_col = cb.inj_col;
  const SteerLayer L = l;
  return q.parallel_for<HcSteer<COMBINE, PER>>(
      sycl::nd_range<2>({static_cast<size_t>(rows), static_cast<size_t>(kStreams) * kParts}, {1, kParts}), [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
        esimd::slm_init<2 * kParts * kSums * 4>();
        const int row = static_cast<int>(it.get_group(0)), st = static_cast<int>(it.get_group(1)), p = static_cast<int>(it.get_local_id(1));
        const size_t col = static_cast<size_t>(p) * PER;
        bf16 *at = res + (static_cast<size_t>(row) * kStreams + st) * H + col;
        esimd::simd<int32_t, 4> rw = esimd::block_load<int32_t, 4>(reinterpret_cast<const int32_t *>(rowp + row));
        const int expert = L.exp ? static_cast<int>(rw[0]) : -1;
        const float exp_scale = rw.template bit_cast_view<float>()[1];
        esimd::simd<float, kSteerMaxGates> al(0.f);
        if (L.gates > 0) al = esimd::block_load<float, kSteerMaxGates>(alpha + static_cast<size_t>(row) * kSteerMaxGates);
        const bool pushed = (esimd::abs(al) > 1e-7f).any();
        if constexpr (!COMBINE)
          if (expert < 0 && !pushed) return;
        const float m = COMBINE ? block_scale(inj + static_cast<size_t>(row) * inj_ld, inj_col, st) : 0.f;
        esimd::simd<float, PER> h = stream_part<COMBINE, PER>(at, COMBINE ? block + static_cast<size_t>(row) * H + col : nullptr, m);
        Reduce reduce{p};
        if (expert >= 0) {
          const size_t xs = static_cast<size_t>(expert) * kStreams + st;
          esimd::simd<int32_t, 16> ei = esimd::block_load<int32_t, 16>(reinterpret_cast<const int32_t *>(L.exp + xs));
          esimd::simd<float, 16> ef = ei.template bit_cast_view<float>();
          const int mode = ei[0], is_cos = ei[1];
          const float target = ef[4], rho = ef[5];
          float eff = exp_scale * ef[6];
          esimd::simd<float, kSums> mine(0.f);
          if (mode == static_cast<int>(SteerMode::low_rank)) {
            const half *vp = L.v + xs * L.rank * H + col, *up = L.u + xs * L.rank * H + col;
            eff *= target;
            mine[0] = dot<PER>(h, h);
            for (int r = 0; r < L.rank; ++r) mine[1 + r] = dot<PER>(h, half_part<PER>(vp + static_cast<size_t>(r) * H));
            esimd::simd<float, kSums> sum = reduce(mine);
            const float hh = sum[0];
            if (hh > 1e-12f) {
              const float inv = div1(1.f, sqrt1(hh));
              // z = max(0, tanh(cos + b)) = max(0, 1 - 2 / (e^(2x) + 1))
              const esimd::simd<float, kSteerMaxRank> x = sum.template select<kSteerMaxRank, 1>(1) * inv + ef.template select<kSteerMaxRank, 1>(8);
              const esimd::simd<float, kSteerMaxRank> z =
                  esimd::max(esimd::simd<float, kSteerMaxRank>(0.f), 1.f - 2.f * esimd::inv(esimd::exp(esimd::simd<float, kSteerMaxRank>(esimd::min(2.f * x, esimd::simd<float, kSteerMaxRank>(40.f)))) + 1.f));
              esimd::simd<float, PER> d(0.f);
              for (int r = 0; r < L.rank; ++r) d += half_part<PER>(up + static_cast<size_t>(r) * H) * static_cast<float>(z[r]);
              mine = 0.f;
              mine[0] = dot<PER>(d, d);
              mine[1] = dot<PER>(h, d);
              sum = reduce(mine);
              const float dd = sum[0];
              Mix x2{rho, 0.f};
              if (eff != 0.f && dd > 1e-12f) x2 = kept_length(hh, sum[1], dd, div1(eff * sqrt1(hh), max1(1.f, sqrt1(dd))), rho);
              h = h * x2.a + d * x2.b;
            }
          } else {
            const esimd::simd<float, PER> d = half_part<PER>(L.dir + xs * H + col) * eff;
            mine[0] = dot<PER>(h, h);
            mine[1] = dot<PER>(h, d);
            mine[2] = dot<PER>(d, d);
            const esimd::simd<float, kSums> sum = reduce(mine);
            const Mix x = move_of(mode, is_cos, target, rho, sum[0], sum[1], sum[2]);
            h = h * x.a + d * x.b;
          }
        }
        for (int g = 0; pushed && g < L.gates; ++g) {
          const float a = al[g];
          if (!(a > 1e-7f) && !(a < -1e-7f)) continue;
          const size_t gs = static_cast<size_t>(g) * kStreams + st;
          esimd::simd<int32_t, 8> ei = esimd::block_load<int32_t, 8>(reinterpret_cast<const int32_t *>(L.gate + gs));
          esimd::simd<float, 8> ef = ei.template bit_cast_view<float>();
          if (ei[2] == 0) continue;
          const esimd::simd<float, PER> d = half_part<PER>(L.gate_dir + gs * H + col) * (a * static_cast<float>(ef[6]));
          esimd::simd<float, kSums> mine(0.f);
          mine[0] = dot<PER>(h, h);
          mine[1] = dot<PER>(h, d);
          mine[2] = dot<PER>(d, d);
          const esimd::simd<float, kSums> sum = reduce(mine);
          const Mix x = move_of(ei[0], ei[1], ef[4], ef[5], sum[0], sum[1], sum[2]);
          h = h * x.a + d * x.b;
        }
        store_part<PER>(at, h);
      });
}

// One work-group per row: kStreams x kParts items with the norm's columns. Item 0 puts the sums together.
template <bool COMBINE, int PER>
sycl::event score(sycl::queue &q, int rows, bf16 *res, const SteerCombine &cb, const SteerGates &gt, SteerGateOut *out) {
  constexpr int H = PER * kParts, kItems = kStreams * kParts;
  constexpr uint32_t kRec = 16 * 4;  // a gate's partials of one item: |d|^2, then d.c per prototype
  const bf16 *block = cb.block;
  const float *inj = cb.inj;
  const int inj_ld = cb.inj_ld, inj_col = cb.inj_col;
  const SteerGates G = gt;
  return q.parallel_for<HcSteerScore<COMBINE, PER>>(
      sycl::nd_range<2>({static_cast<size_t>(rows), kItems}, {1, kItems}), [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
        esimd::slm_init<kItems * kSteerMaxGates * kRec>();
        const int row = static_cast<int>(it.get_group(0)), lid = static_cast<int>(it.get_local_id(1)), st = lid / kParts, p = lid % kParts;
        const size_t col = static_cast<size_t>(p) * PER, in_row = static_cast<size_t>(st) * H + col;
        bf16 *at = res + static_cast<size_t>(row) * kStreams * H + in_row;
        const float m = COMBINE ? block_scale(inj + static_cast<size_t>(row) * inj_ld, inj_col, st) : 0.f;
        esimd::simd<float, PER> h = stream_part<COMBINE, PER>(at, COMBINE ? block + static_cast<size_t>(row) * H + col : nullptr, m);
        if constexpr (COMBINE) store_part<PER>(at, h);
        for (int g = 0; g < G.gates; ++g) {
          if (!((G.mask >> g) & 1)) continue;
          const float *mu = G.mu + (G.mu_per_gate ? static_cast<size_t>(g) : 0) * kStreams * H + in_row;
          esimd::simd<float, PER> d;
#pragma unroll
          for (int c = 0; c < PER; c += kChunk) d.template select<kChunk, 1>(c) = h.template select<kChunk, 1>(c) - esimd::block_load<float, kChunk>(mu + c);
          esimd::simd<float, 16> mine(0.f);
          mine[0] = dot<PER>(d, d);
          for (int k = 0; k < G.protos; ++k) {
            const float *cp = G.c + (static_cast<size_t>(g) * G.protos + k) * kStreams * H + in_row;
            esimd::simd<float, kChunk> acc(0.f);
#pragma unroll
            for (int c = 0; c < PER; c += kChunk) acc += d.template select<kChunk, 1>(c) * esimd::block_load<float, kChunk>(cp + c);
            mine[1 + k] = esimd::reduce<float>(acc, std::plus<>());
          }
          esimd::slm_block_store<float, 16>(static_cast<uint32_t>(g * kItems + lid) * kRec, mine);
        }
        esimd::barrier();
        if (lid != 0) return;
        for (int g = 0; g < G.gates; ++g) {
          if (!((G.mask >> g) & 1)) continue;
          esimd::simd<float, 16> dots(0.f), n(0.f), cos(0.f);
          float all = 0.f, first = 0.f;
          for (int s = 0; s < kStreams; ++s) {
            esimd::simd<float, 16> sum(0.f);
#pragma unroll
            for (int i = 0; i < kParts; ++i) sum += esimd::slm_block_load<float, 16>(static_cast<uint32_t>(g * kItems + s * kParts + i) * kRec);
            const float ss = sum[0];
            all += ss;
            if (s == 0) first = ss;
            dots += sum;
            if (G.stream_mean && ss > 1e-12f) {
              const float inv = div1(1.f, sqrt1(ss));
              for (int k = 0; k < G.protos; ++k) {
                const float ok = esimd::block_load<float, 1>(G.c_ok + (static_cast<size_t>(g) * G.protos + k) * kStreams + s)[0];
                cos[k] = cos[k] + ok * min1(1.f, max1(-1.f, sum[1 + k] * inv));
                n[k] = n[k] + ok;
              }
            }
          }
          float best = -1e30f;
          if (G.stream_mean) {
            for (int k = 0; k < G.protos; ++k)
              if (n[k] > 0.f) best = max1(best, div1(cos[k], n[k]));
          } else {
            best = div1(dots[1], sqrt1(all + 1e-12f));
          }
          esimd::simd<float, 2> r;
          r[0] = best < -1e29f ? 0.f : best;
          r[1] = G.stream_mean ? first : all;
          esimd::block_store<float, 2>(reinterpret_cast<float *>(out + static_cast<size_t>(row) * kSteerMaxGates + g), r);
        }
      });
}

}  // namespace

bool hc_steer_supported(const HcShape &s) { return s.streams == kStreams && (s.hidden == 2048 || s.hidden == 2560); }

sycl::event hc_steer(sycl::queue &q, const HcShape &s, int rows, bf16 *res, const SteerCombine &c, const SteerLayer &l, const SteerRow *row,
                     const float *alpha) {
  if (!hc_steer_supported(s)) throw std::invalid_argument("hc_steer: 4 streams of hidden 2048 or 2560");
  if (s.hidden == 2048) return c.block ? steer<true, 256>(q, rows, res, c, l, row, alpha) : steer<false, 256>(q, rows, res, c, l, row, alpha);
  return c.block ? steer<true, 320>(q, rows, res, c, l, row, alpha) : steer<false, 320>(q, rows, res, c, l, row, alpha);
}

sycl::event hc_steer_score(sycl::queue &q, const HcShape &s, int rows, bf16 *res, const SteerCombine &c, const SteerGates &g, SteerGateOut *out) {
  if (!hc_steer_supported(s)) throw std::invalid_argument("hc_steer_score: 4 streams of hidden 2048 or 2560");
  if (s.hidden == 2048) return c.block ? score<true, 256>(q, rows, res, c, g, out) : score<false, 256>(q, rows, res, c, g, out);
  return c.block ? score<true, 320>(q, rows, res, c, g, out) : score<false, 320>(q, rows, res, c, g, out);
}

// One item walks the rows (a parent comes before its children) and the gates; their states stay in SLM.
sycl::event hc_steer_control(sycl::queue &q, int rows, const SteerGates &gt, const SteerRow *rowp, SteerGateOut *out, float *alpha) {
  if (rows < 1 || rows > kMaxRows) throw std::invalid_argument("hc_steer_control: 1..128 rows");
  const SteerGates G = gt;
  return q.parallel_for<HcSteerControl>(sycl::nd_range<1>(1, 1), [=](sycl::nd_item<1>) SYCL_ESIMD_KERNEL {
    constexpr int N = kSteerMaxGates;
    constexpr int kRowDw = sizeof(SteerRow) / 4;  // expert, exp_scale, gate_scale, phase, parent, I[8], e[8]
    static_assert(kRowDw == 5 + 2 * N);
    esimd::slm_init<kMaxRows * 2 * N * 4>();
    esimd::simd<float, 10 * N> cf(0.f);  // the gates' constants, field by field
    for (int g = 0; g < G.gates; ++g) {
      const esimd::simd<float, 10> one = esimd::block_load<float, 10>(reinterpret_cast<const float *>(G.cfg + g), esimd::properties{esimd::alignment<4>});
      cf.template select<10, N>(g) = one;
    }
    auto field = [&](int i) SYCL_ESIMD_FUNCTION { return esimd::simd<float, N>(cf.template select<N, 1>(i * N)); };
    const esimd::simd<float, N> lo = field(0), hi = field(1), gsc = field(2), sign = field(3), kp = field(5), ki = field(6), kd = field(7),
                                gamma = field(8), imax = field(9);
    const esimd::simd<int32_t, N> pmask = cf.template select<N, 1>(4 * N).template bit_cast_view<int32_t>();
    const esimd::simd<uint32_t, N> bit = esimd::simd<uint32_t, N>(1u) << esimd::simd<uint32_t, N>(0u, 1u);
    const esimd::simd_mask<N> here = (bit & G.mask) != 0u;
    const esimd::simd<float, N> zero(0.f), one(1.f);
    // hi == lo: a step at lo (a ramp of no width)
    const esimd::simd<float, N> width = hi - lo;
    esimd::simd<float, N> inv_width(0.f);
    inv_width.merge(esimd::inv(width), width > 0.f);
    for (int r = 0; r < rows; ++r) {
      esimd::simd<int32_t, kRowDw> w = esimd::block_load<int32_t, kRowDw>(reinterpret_cast<const int32_t *>(rowp + r), esimd::properties{esimd::alignment<4>});
      esimd::simd<float, kRowDw> wf = w.template bit_cast_view<float>();
      const int phase = w[3], parent = w[4];
      const float row_scale = wf[2];
      esimd::simd<float, N> I, e;
      if (parent < 0) {
        I = wf.template select<N, 1>(5);
        e = wf.template select<N, 1>(5 + N);
      } else {
        esimd::simd<float, 2 * N> up = esimd::slm_block_load<float, 2 * N>(static_cast<uint32_t>(parent) * 2 * N * 4);
        I = up.template select<N, 1>(0);
        e = up.template select<N, 1>(N);
      }
      float *rec = reinterpret_cast<float *>(out + static_cast<size_t>(r) * N);
      esimd::simd<float, 4 * N> o = esimd::block_load<float, 4 * N>(rec);
      const esimd::simd<float, N> v = esimd::simd<float, N>(o.template select<N, 4>(0)) * sign;
      esimd::simd<float, N> now = esimd::max(zero, esimd::min(one, esimd::simd<float, N>((v - lo) * inv_width)));
      esimd::simd<float, N> step(0.f);
      step.merge(one, v >= lo);
      now.merge(step, !(width > 0.f));
      esimd::simd_mask<N> seen = here;
      if (phase < 2 || phase > 4) seen = 0;
      else seen = here & ((pmask & (1 << (phase - 2))) != 0);
      const esimd::simd<float, N> u = esimd::max(zero, esimd::min(one, esimd::simd<float, N>(kp * now + ki * I + kd * (now - e))));
      esimd::simd<float, N> a(0.f);
      a.merge(u * gsc * row_scale, seen);
      I.merge(esimd::max(zero, esimd::min(imax, esimd::simd<float, N>(gamma * I + now))), seen);
      e.merge(now, seen);
      esimd::simd<float, 2 * N> state;
      state.template select<N, 1>(0) = I;
      state.template select<N, 1>(N) = e;
      esimd::slm_block_store<float, 2 * N>(static_cast<uint32_t>(r) * 2 * N * 4, state);
      esimd::simd<float, N> old_i = o.template select<N, 4>(2), old_e = o.template select<N, 4>(3);  // the gates of another layer keep theirs
      old_i.merge(I, here), old_e.merge(e, here);
      o.template select<N, 4>(2) = old_i;
      o.template select<N, 4>(3) = old_e;
      esimd::block_store<float, 4 * N>(rec, o);
      float *ap = alpha + static_cast<size_t>(r) * N;
      esimd::simd<float, N> al = esimd::block_load<float, N>(ap);
      al.merge(a, here);
      esimd::block_store<float, N>(ap, al);
    }
  });
}

sycl::event hc_steer_bias(sycl::queue &q, int rows, const SteerRowBias *bias, int vocab, float *logits, int ld) {
  return q.parallel_for<HcSteerBias>(sycl::range<1>(static_cast<size_t>(rows)), [=](sycl::id<1> r) {
    const SteerRowBias b = bias[r];
    if (b.token >= 0 && b.token < vocab) logits[r[0] * static_cast<size_t>(ld) + static_cast<size_t>(b.token)] += b.add;
  });
}

}  // namespace xenithium::kernels
