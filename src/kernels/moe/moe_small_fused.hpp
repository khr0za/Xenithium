#pragma once

// Included in iq_wide after the wide dot products. Keep the existing
// split tree, quantizer and DPAS repeat counts. Only the task boundaries
// and the location of the intermediate values change.
#include "moe_small_shared.hpp"

inline constexpr bool small_type(IqType t) {
  return iqk::stream_iq(t) || t == IqType::q4_k;
}

inline bool can_small_iq(const MoeShape &s, const MoeWeights &w, const MoeScratch &sc, int rows, int kM, int gu, int dn) {
  return s.iq && !s.w8() && rows >= 2 && rows <= 8 && (kM == 4 || kM == 8) && s.topk == 6 &&
         s.hidden == 5120 && s.inter == 2304 && s.shared_inter == 2304 && sc.partial &&
         small_type(w.iq.gu) && small_type(w.iq.dn) && can_b1_fused_iq(s, w, sc, gu, dn) &&
         util::env_unless_zero("XEN_IQ_GRID6") && util::env_unless_zero("XEN_IQ_ROW2") &&
         reinterpret_cast<uintptr_t>(w.shared_gu.w) % 16 == 0 &&
         reinterpret_cast<uintptr_t>(w.shared_down.w) % 16 == 0;
}

// Only the fields consumed by the two small launches. Keep the padded
// activation pitch distinct from the native down weight stride.
struct SmallArgs {
  const MoeRoute *rt;
  bf16 *h;
  float *partial;
  int H, HW, kM, nl, inter_c, hoff, padded;
  uint32_t row_bytes, gate_off, up_off, down_off;
  bool packed;
  float clamp, zero;
  Pq pq;
};

// One group covers both halves of a complete K32 activation. The ten
// K512 splits of each 16-column projection occupy consecutive items.
template <typename DEC, int MR>
inline void small_gate_rows(const SmallArgs &a, int u, uint32_t mask, int n, int tile, int lid, bool inspect) SYCL_ESIMD_FUNCTION {
#pragma clang fp reassociate(off)
  constexpr int LK = iqk::iq_lookup_mode<DEC, true>();
  constexpr int tab = DEC::kTableBytes;
  static_assert(tab <= 2048 && !DEC::kIL);
  const int split = lid % 10, col = tile * 32 + (lid / 10 % 2) * 16;
  const auto *blob = a.rt->blob[u] + (lid < 20 ? a.gate_off : a.up_off);
  int row[MR];
  iqk::iq_next_rows<MR>(mask, row);
  {
    size_t src[MR];
#pragma unroll
    for (int m = 0; m < MR; ++m) src[m] = row[m];
    auto ctx = iqk::iq_ctx<false>();
    const auto wp = iqk::iq_tile<DEC>(blob, col, a.row_bytes, 2 * split, a.packed);
    simd<float, MR * 16> sums;
    if constexpr (iqk::kStreamIq<DEC> && MR <= 2) {
      sums = iqk::iq_sparse_gate<DEC, LK, 2, MR>(wp, a.row_bytes, ctx, a.pq, src, split, a.zero);
    } else if constexpr (MR == 1) {
#pragma nounroll
      for (int half = 0; half < 2; ++half) {
        const auto sub = iqk::iq_tile<DEC>(blob, col + half * 8, a.row_bytes, 2 * split, a.packed);
        sums.template select<8, 1>(half * 8) =
            dp4a_rows_stream_pq<DEC, LK, 2, 2, 8, true>(sub, a.row_bytes, a.pq, src[0], split, a.zero, ctx);
      }
    } else {
      sums = dpas_rows<DEC, LK, 2, 2, MR>(wp, a.row_bytes, ctx, a.pq, src, split, a.zero);
    }
#pragma unroll
    for (int m = 0; m < MR; ++m)
      esimd::slm_block_store<float, 16>(tab + (lid * MR + m) * 64, sums.template select<16, 1>(16 * m).read());
  }
  esimd::barrier();
  if (lid >= n) return;
  // Select a live row without dynamically indexing the register array.
  uint32_t bits = a.rt->mask[u];
  for (int j = 0; j < lid; ++j) bits &= bits - 1;
  const int r = __builtin_ctz(bits);
  auto *hp = a.h + (u * a.kM + r) * a.HW;
  simd<float, 32> g(0.f), v(0.f);
#pragma nounroll
  for (int p = 0; p < 10; ++p) {
#pragma unroll
    for (int half = 0; half < 2; ++half) {
      const uint32_t at = tab + ((half * 10 + p) * MR + lid) * 64;
      g.template select<16, 1>(half * 16) += esimd::slm_block_load<float, 16>(at);
      v.template select<16, 1>(half * 16) += esimd::slm_block_load<float, 16>(at + 20 * MR * 64);
    }
  }
  const simd<bf16, 32> gate = g, up = v;
  if (inspect) {
    gate.copy_to(hp + tile * 32);
    up.copy_to(hp + a.inter_c + tile * 32);
  }
  // Match swiglu_k32, including both BF16 conversions. The input to
  // down is a padded PQ record at byte 4*inter_c in the old h row.
  simd<int32_t, 8> codes;
  simd<float, 1> scale;
  swiglu_k32_values<false>(gate, up, a.clamp, codes, scale);
  auto *dst = reinterpret_cast<int32_t *>(hp + 2 * a.inter_c);
  auto *scales = reinterpret_cast<float *>(dst + a.padded / 4);
  const int group = a.hoff / 32 + tile;
  esimd::block_store<int32_t, 8>(dst + group * 8, codes);
  scales[group] = scale[0];
  // At most seven vacant groups. Give each to a different live tile.
  const int pad = iqk::iq_pad_column(tile, a.hoff / 32, a.inter_c / 32);
  if (pad < a.padded / 32) {
    esimd::block_store<int32_t, 8>(dst + pad * 8, simd<int32_t, 8>(0));
    scales[pad] = 0.f;
  }
}

template <typename DEC>
sycl::event small_gate(sycl::queue &q, const SmallArgs &a, const SmallShared &sh, bool inspect) {
  constexpr int items = 40;
  constexpr int slm = 2048 + items * 8 * 64;
  const int tiles = a.inter_c / 32, groups = sh.tiles + a.nl * tiles;
  return q.parallel_for<SmallIqGateK<DEC>>(
      sycl::nd_range<1>(static_cast<size_t>(groups) * items, items), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
        esimd::slm_init<slm>();
        const int lid = static_cast<int>(it.get_local_id(0));
        const int task = static_cast<int>(it.get_group(0)) - sh.tiles;
        if (task < 0) {
          small_shared_gu(sh, task + sh.tiles, lid);
          return;
        }
        const int hi = task / tiles, tile = task % tiles;
        if (hi >= a.rt->hot_n) return;
        const int u = a.rt->hot[hi];
        const uint32_t mask = a.rt->mask[u];
        if (!mask) return;
        if constexpr (DEC::kTableBytes > 0) iqk::iq_slm_table<DEC>(lid, items);
        const int n = __builtin_popcount(mask);
        if (n == 1) small_gate_rows<DEC, 1>(a, u, mask, n, tile, lid, inspect);
        else if (n == 2) small_gate_rows<DEC, 2>(a, u, mask, n, tile, lid, inspect);
        else if (n <= 4) small_gate_rows<DEC, 4>(a, u, mask, n, tile, lid, inspect);
        else small_gate_rows<DEC, 8>(a, u, mask, n, tile, lid, inspect);
      });
}

// The down group owns all contributions for one 16-column output.
// SLM holds a 2 KiB IQ3 grid, six shared splits, then six picks per row.
inline constexpr uint32_t kSmallPicks = 2048 + 6 * 8 * 64;

template <typename DEC, int NB, int MR>
inline void small_down_rows(const SmallArgs &a, int u, uint32_t mask, int n, int col, bool reduce) SYCL_ESIMD_FUNCTION {
  constexpr int LK = iqk::iq_lookup_mode<DEC, false>();
  const auto *blob = a.rt->blob[u] + a.down_off;
  int row[MR];
  iqk::iq_next_rows<MR>(mask, row);
  size_t entry[MR];
#pragma unroll
  for (int m = 0; m < MR; ++m) entry[m] = u * a.kM + row[m];
  auto ctx = iqk::iq_ctx<false>();
  const int first = a.hoff / 32, count = a.inter_c / 32;
  simd<float, MR * 16> sums;
  if constexpr (MR == 1 || (MR == 2 && iqk::kStreamIq<DEC>)) {
    constexpr int R = iqk::kStreamIq<DEC> ? 8 : NB == 2 ? 4 : 2;
#pragma nounroll
    for (int sub = 0; sub < 16 / R; ++sub) {
      const auto wp = iqk::iq_tile<DEC>(blob, col + sub * R, a.row_bytes, 0, a.packed);
      simd<float, MR * R> v;
      if constexpr (iqk::kStreamIq<DEC> && DEC::kType != IqType::mxfp4) {
        if (DEC::kType == IqType::iq3_xxs || iqk::iq_compact_down<DEC>(a.row_bytes))
          v = down_3bit_live<DEC, LK, 2, NB, MR, 0, 0, true>(wp.p, a.row_bytes, first, count, a.zero, ctx, a.pq, entry);
        else
          v = dp4a_down_rows<DEC, LK, 2, NB, R, 0, 0, MR, true>(wp, a.row_bytes, a.zero, ctx, a.pq, entry);
      } else {
        v = dp4a_down_rows<DEC, LK, 2, NB, R, 0, 0, MR, true>(wp, a.row_bytes, a.zero, ctx, a.pq, entry);
      }
#pragma unroll
      for (int m = 0; m < MR; ++m) sums.template select<R, 1>(m * 16 + sub * R) = v.template select<R, 1>(m * R);
    }
  } else {
    const auto wp = iqk::iq_tile<DEC>(blob, col, a.row_bytes, 0, a.packed);
    sums = dpas_rows<DEC, LK, 2, NB, MR>(wp, a.row_bytes, ctx, a.pq, entry, 0, a.zero, first, first + count);
  }
#pragma unroll
  for (int m = 0; m < MR; ++m) {
    if (m >= n) break;
    const auto v = sums.template select<16, 1>(m * 16).read();
    if (reduce) {
      const int r = row[m], j = listed_rank(a.rt, u, r);
      esimd::slm_block_store<float, 16>(kSmallPicks + (r * 6 + j) * 64, v);
    } else {
      esimd::block_store<float, 16>(a.partial + entry[m] * a.H + col, v);
    }
  }
}

template <typename DEC, int NB>
sycl::event small_down(sycl::queue &q, const SmallArgs &a, const SmallShared &sh, bool direct) {
  constexpr int slm = kSmallPicks + 8 * 6 * 64;
  static_assert(slm == 8192 && DEC::kTableBytes <= 2048);
  const int items = sh.dks + a.nl;
  return q.parallel_for<SmallIqDownK<DEC, NB>>(
      sycl::nd_range<1>(static_cast<size_t>(a.H / 16) * items, static_cast<size_t>(items)),
      [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
#pragma clang fp reassociate(off)
        esimd::slm_init<slm>();
        const int lid = static_cast<int>(it.get_local_id(0)), tile = static_cast<int>(it.get_group(0));
        const int hi = lid - sh.dks, col = tile * 16;
        // A CPU request can change on each replay. Leave its late join
        // and the deferred mixer's full partials in their original layout.
        const bool reduce = small_local_sum(a.rt, direct);
        if constexpr (DEC::kTableBytes > 0) iqk::iq_slm_table<DEC>(lid, items);
        if (hi < 0) {
          small_shared_dn(sh, tile, lid);
        } else if (hi < a.rt->hot_n) {
          const int u = a.rt->hot[hi];
          const uint32_t mask = a.rt->mask[u];
          const int n = __builtin_popcount(mask);
          if (n == 1) small_down_rows<DEC, NB, 1>(a, u, mask, n, col, reduce);
          else if (n == 2) small_down_rows<DEC, NB, 2>(a, u, mask, n, col, reduce);
          else if (n > 2 && n <= 4) small_down_rows<DEC, NB, 4>(a, u, mask, n, col, reduce);
          else if (n > 4) small_down_rows<DEC, NB, 8>(a, u, mask, n, col, reduce);
        }
        esimd::barrier();
        if (lid >= sh.rows) return;
        const int r = lid;
        const auto shared = small_shared_sum(sh, tile, r);
        if (!reduce) {
          esimd::block_store<float, 16>(a.partial + (a.kM * 6 * a.kM + r) * a.H + col, shared);
          return;
        }
        // Exactly combine_terms order. A masked tail has no SLM slot.
        simd<float, 16> acc(0.f);
        for (int j = 0; j < a.rt->row_n[r]; ++j) {
          const int u = a.rt->row_slot[r][j];
          const float weight = a.rt->weight[r][u];
          if (weight != 0.f) {
            const auto v = esimd::slm_block_load<float, 16>(kSmallPicks + (r * 6 + j) * 64);
            acc = v * weight + acc;
          }
        }
        acc = shared * a.rt->shared_gate[r] + acc;
        esimd::block_store<float, 16>(a.partial + r * a.H + col, acc);
      });
}

// Quantized X lives in the shared FP32 output scratch until the end
// of gate/up. Neither down nor the wire can access it before then.
inline uint8_t *small_x(const MoeShape &s, int kM, const MoeScratch &sc) {
  return reinterpret_cast<uint8_t *>(sc.partial + static_cast<size_t>(kM) * s.topk * kM * s.hidden);
}

inline void dispatch_small_iq(sycl::queue &q, const MoeShape &s, int rows, int kM, const bf16 *x, const MoeWeights &w,
                              const MoeScratch &sc, bool direct, MoeEvents &events) {
  const auto &l = w.iq;
  const auto sh = small_shared_args(s, rows, kM, x, w, sc);
  SmallArgs a{};
  a.rt = sc.route;
  a.h = sc.h;
  a.partial = sc.partial;
  a.H = s.hidden;
  a.HW = s.inter;
  a.kM = kM;
  a.nl = rows * s.topk;
  a.inter_c = l.inter_c();
  a.hoff = l.h_off(s.card);
  a.padded = 256 * l.dn_tiles();
  a.clamp = s.act_clamp;
  a.zero = 0.f;  // Runtime zero for Q3_K product rounding.
  a.packed = l.mx_gu;
  a.gate_off = static_cast<uint32_t>(l.gate);
  a.up_off = static_cast<uint32_t>(l.up);
  a.row_bytes = static_cast<uint32_t>(l.gu_row_bytes());
  a.pq = Pq{small_x(s, kM, sc), static_cast<size_t>(s.hidden + s.hidden / 8), static_cast<uint32_t>(s.hidden)};
  events.gate_up = iqk::iq_dispatch(l.gu, [&]<typename DEC>() -> sycl::event {
    if constexpr (small_type(DEC::kType)) return small_gate<DEC>(q, a, sh, sc.pending != nullptr);
    throw std::invalid_argument("small IQ gate/up format");
  });
  a.packed = l.mx_dn;
  a.down_off = static_cast<uint32_t>(l.down);
  a.row_bytes = static_cast<uint32_t>(l.device_dn_row_bytes());
  a.pq = Pq{reinterpret_cast<const uint8_t *>(sc.h + 2 * a.inter_c), static_cast<size_t>(a.HW) * 2, static_cast<uint32_t>(a.padded)};
  events.down = iqk::iq_dispatch(l.dn, [&]<typename DEC>() -> sycl::event {
    if constexpr (small_type(DEC::kType))
      return l.dn_tiles() == 2 ? small_down<DEC, 2>(q, a, sh, direct) : small_down<DEC, 3>(q, a, sh, direct);
    throw std::invalid_argument("small IQ down format");
  });
}
