// Changed by khr0za.
// Xenithium · MoE decode block.
#include "xenithium/kernels/moe/moe.hpp"
#include "xenithium/kernels/moe/moe_fp8.hpp"
#include "xenithium/kernels/moe/moe_i8.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <type_traits>

#include <sycl/ext/intel/esimd.hpp>

#include "xenithium/kernels/comm/wire.hpp"
#include "comm/wire_hop3.hpp"
#include "moe/iq_decode_pass.hpp"
#include "moe/moe_iq_dec.hpp"
#include "moe/moe_iq_launch.hpp"
#include "moe/moe_mxfp4_dec.hpp"
#include "moe/moe_route_esimd.hpp"
#include "moe_dev.hpp"
#include "residual/hc_norm_esimd.hpp"
#include "residual/mhc_esimd.hpp"
#include "xenithium/kernels/tile/w4_tile.hpp"
#include "xenithium/kernels/tile/w4_widen.hpp"
#include "xenithium/kernels/tile/w4a8_tile.hpp"
#include "xenithium/kernels/tile/rot_quant.hpp"
#include "xenithium/util/env.hpp"

#include "xenithium/util/dec_ab.hpp"
namespace xenithium::kernels::upfp8 {
sycl::event moe_fp8_gate_up(sycl::queue &q, const MoeShape &s, int shape, int live, const moe_bf16 *x, const MoeWeights &w, const MoeScratch &sc, int ksplit);
sycl::event moe_fp8_down(sycl::queue &q, const MoeShape &s, int shape, int live, const MoeWeights &w, const MoeScratch &sc);
}  // namespace xenithium::kernels::upfp8

namespace xenithium::kernels {
template <typename DEC>
class SmallIqGateK;
template <typename DEC, int NB>
class SmallIqDownK;
template <typename DEC, int NB, bool GU>
class PairedIqK;

class MoeQuadSingleFp32K;

// Decode uses 32 groups of 160 columns for mHC at H=5120. Wire AG
// uses 40 stripes of 128 columns. Keep the original mHC reduction tree.
namespace moe_mhc {
namespace esimd = sycl::ext::intel::esimd;
using bf16 = moe_bf16;

// Keep the producer, consumer and SLM snapshot on the same wire limit. This file is valid for a limit of 32 or 64 rows.
inline constexpr int kDecodeRows = hop3::kWideRsMaxTokens;
static_assert(kDecodeRows <= kStepRows64 && kDecodeRows <= kPairRows);
// The same limit as hop3::kI8FusedMaxTokens (v6-pass21-wire-rocket): xenithium-test-wire lost the cards at 9 rows with
// the fused INT8 kernels. Above it, the scatter and the consumer use the separate INT8 launches.
inline constexpr int kI8FusedRows = 8;

inline hop3::Plan decode_plan(int rows, int n, int parity) {
  return {rows, n, n, parity & 1, hop3::policy().format(rows), n, true, rows};
}

// The scatter launches one waiting item per row and stripe. split_rs: more than kQuadSplitItems of them (above 51 rows
// at H=5120), where cards can wait for tiles that are not resident. The model's gate has the same limit.
inline bool striped_oct(const WireQuad &quad, int rows, int n) {
  return quad.cards == kWireOctMax && quad.dma.on() && n == 5120 && rows >= 2 &&
         rows <= kDecodeRows && quad.dma.n_max == n && hop3::policy().rs &&
         (!quad.dma.token_width || quad.dma.token_width == n) && !quad.dma.live_tokens &&
         !decode_plan(rows, n, 0).split_rs();
}

// The same functors and FP32 combine input as oct_intra_quad. Leave
// slot 2 ready for the copy engine. Only the consumer may start DMA.
template <int M, bool B16, class Input>
sycl::event scatter(sycl::queue &q, const PairWire &pw, const hop3::Plan &p, Input input) {
  const auto &quad = pw.quad;
  const auto &d = quad.dma;
  hop3::check_dma(q, quad);
  hop3::ce_clean_dirty_inbox(q, quad, pair_wire_words(p.n, quad.cards), pw.wait_cycles, pw.error);
  const auto qp = mail::intra_quad_peers(quad);
  const size_t slot = pair_slot_at(p.parity, 0, p.n, 0);
  const size_t stripes = p.width() / mail::kMailMsgWords;
  const size_t tokens = static_cast<size_t>(p.rows);
  const sycl::nd_range<2> grid({tokens, stripes}, {1, 1});
  float *send = p.send(d.buf[quad.card], d.hold);
  const uint32_t zero = static_cast<uint32_t>(p.rows < 0);
  if (p.format != hop3::Format::i8)
    return q.parallel_for(grid, hop3::OctReduceScatterK<M, true, B16, Input>{
        p, qp, slot, stripes, p.n, zero, pw.wait_cycles, pw.error, send, d.sent, nullptr, input});
  if (p.wide_rs_i8() && p.rows <= kI8FusedRows && hop3::wide_rs_i8_enabled(q))
    return q.parallel_for(grid, hop3::OctReduceScatterI8WideK<M, B16, Input>{
        qp, slot, stripes, p.n, p.rows, zero, pw.wait_cycles, pw.error, send, p.scales(send), p.scratch(d.buf[quad.card]), d.sent, input});
  return q.parallel_for(sycl::nd_range<2>({tokens, stripes}, {1, stripes}), hop3::OctReduceScatterI8K<M, B16, Input>{
      qp, slot, stripes, p.n, 0, zero, pw.wait_cycles, pw.error, send, p.scales(send), d.sent, input});
}

// Slot 0's host flag handshake follows the same epoch protocol as
// oct_notify_wait. A single elected WG touches host memory.
inline bool notify_wait(uint32_t *sent, uint32_t *peer_flag, const uint32_t *own_flag, uint64_t cycles) SYCL_ESIMD_FUNCTION {
  constexpr auto host = esimd::properties{esimd::cache_hint_L1<esimd::cache_hint::uncached>,
                                         esimd::cache_hint_L2<esimd::cache_hint::uncached>, esimd::alignment<64>};
  constexpr auto local = esimd::properties{esimd::cache_hint_L1<esimd::cache_hint::uncached>,
                                          esimd::cache_hint_L2<esimd::cache_hint::write_back>};
  const uint32_t want = static_cast<uint32_t>(esimd::block_load<uint32_t, 4>(sent)[0]);
  const esimd::simd<uint32_t, 1> off(0), value(want);
  const esimd::simd_mask<1> mask(1);
  const auto old = esimd::atomic_update<esimd::atomic_op::xchg, uint32_t, 1>(sent + hop3::kSlice0ClaimOff, off, value, mask);
  const bool winner = old[0] != want;
  if (winner) {
    esimd::fence<esimd::memory_kind::global, esimd::fence_flush_op::none, esimd::fence_scope::system>();
    esimd::block_store<uint32_t, 16>(peer_flag, esimd::simd<uint32_t, 16>(want), host);
  }
  const uint64_t start = esimd::rdtsc();
  do {
    if (winner) {
      if (hop3::ready(static_cast<uint32_t>(esimd::block_load<uint32_t, 16>(own_flag, host)[0]), want)) {
        esimd::atomic_update<esimd::atomic_op::xchg, uint32_t, 1>(sent + hop3::kSlice0DoneOff, off, value, mask);
        return true;
      }
      esimd::fence<esimd::memory_kind::global, esimd::fence_flush_op::none, esimd::fence_scope::system>();
    } else if (esimd::atomic_update<esimd::atomic_op::load, uint32_t, 1>(sent + hop3::kSlice0DoneOff, off, mask, local)[0] == want) {
      return true;
    }
    const uint64_t t = esimd::rdtsc();
    while (esimd::rdtsc() - t < (winner ? 64u : 32u)) {}
  } while (esimd::rdtsc() - start <= cycles);
  return false;
}

template <bool I8>
inline esimd::simd<float, 128> decode(const hop3::Plan &p, const float *buf, int r, size_t at, uint32_t zero) SYCL_ESIMD_FUNCTION {
  constexpr auto rd = esimd::properties{esimd::cache_hint_L1<esimd::cache_hint::uncached>,
                                       esimd::cache_hint_L2<esimd::cache_hint::cached>, esimd::alignment<128>};
  if constexpr (I8) {
    constexpr auto scalar = esimd::properties{esimd::cache_hint_L1<esimd::cache_hint::uncached>,
                                             esimd::cache_hint_L2<esimd::cache_hint::cached>, esimd::alignment<4>};
    const float scale = static_cast<float>(esimd::block_load<float, 1>(p.scales(buf) + r, scalar)[0]);
    auto words = esimd::block_load<uint32_t, 32>(reinterpret_cast<const uint32_t *>(buf) + at / 4, rd);
    const esimd::simd<float, 128> codes = words.template bit_cast_view<int8_t>().read();
    return mail::opaque<128>(codes * scale, zero);
  }
  if (p.format == hop3::Format::bf16)
    return mail::unpack_bf16<128>(esimd::block_load<uint32_t, 64>(reinterpret_cast<const uint32_t *>(buf) + at / 2, rd));
  return esimd::block_load<float, 128>(buf + at, rd);
}

template <bool Oct, bool Packed>
class MoeWirePostPreK;

template <bool Oct, bool Packed>
sycl::event finish(sycl::queue &q, const hop3::Plan &plan, const PairWire &pw, const float *input,
                   bf16 *block, const hop3::MhcPostPreArgs &a, const bf16 *fn_vnni) {
  using namespace mhc_esimd;
  const auto &d = pw.quad.dma;
  const int card = pw.quad.card;
  const auto qp = mail::intra_quad_peers(pw.quad);
  const uint64_t cycles = pw.wait_cycles;
  uint32_t *error = pw.error, *sent = d.sent;
  const uint32_t *own_flag = d.flags[card];
  uint32_t *peer_flag = d.flags[card ^ 4];
  const float *remote = nullptr;
  if constexpr (Oct) {
    // Peer payloads move only on the copy engine.
    q.memcpy(plan.receive(d.buf[card ^ 4]), input, plan.bytes());
    remote = plan.receive(d.buf[card]);
  }
  const int rows = plan.rows;
  const uint32_t zero = static_cast<uint32_t>(rows < 0);
  const MhcShape s = a.shape;
  const auto &w = a.weights;
  const auto &sc = a.scratch;
  const float *norm_w = a.norm_w;
  bf16 *res = a.res, *x = a.x;
  MhcMix *mix = a.mix;
  const MhcMix *prev = a.prev;
  constexpr int WG = kWg5120;  // 20
  constexpr int kQtr = WG / kS;  // 5
  constexpr int kKc = 32;
  static_assert(kKc * kQtr * kChunk == 5120);
  static_assert(mail::kMailMsgWords == 128 && kS == 4);
  constexpr int kSub = 8;
  constexpr int kQuadStripes = 5120 / mail::kMailMsgWords;
  constexpr int kOctStripes = kQuadStripes / kWireCardsMax;
  constexpr int kQuadBatch = kSub * kQuadStripes;
  // The same 320 items repeat until every row is done: one pass per 8 rows on TP4, one per 32 rows on TP8.
  // Each pass stays within the single-pass mailbox limit.
  static_assert(kQuadBatch % kOctStripes == 0 && kQuadBatch <= kKc * WG);
  static_assert(kQuadBatch <= mail::kQuadSplitItems);
  constexpr size_t kRowPartStride = 40 * kNP;
  constexpr size_t kRowSsOff = kKc * kNP;
  const int H = s.hidden, K = s.width(), iters = s.sinkhorn;
  const float eps = s.eps, neps = s.norm_eps;
  const float *base = w.base, *scale = w.scale;
  float *part = sc.part;
  uint32_t *count = sc.count;

  constexpr uint32_t kSlmWorkBytes = static_cast<uint32_t>(WG * kSub * 32 * sizeof(float));  // 20,480 B
  constexpr uint32_t kSlmPostHalf = static_cast<uint32_t>(kSub * WG * kChunk * sizeof(bf16)); // 10,240 B
  static_assert(kSlmPostHalf * 2u == kSlmWorkBytes, "MoE mHC double-buffered SLM layout");
  constexpr uint32_t kSlmRnewBase = kSlmPostHalf;
  // Only the prev.pre allocation grows. The DPAS tile stays at eight rows.
  constexpr uint32_t kSlmPrevPre = kSlmWorkBytes;
  constexpr uint32_t kSlmSsRow = kSlmPrevPre + kDecodeRows * kS * sizeof(float);
  constexpr uint32_t kSlmFlag = kSlmSsRow + 256u;
  constexpr uint32_t kSlmTotal = kSlmFlag + 64u;  // 21,312 B for 32 rows, 21,824 B for 64 rows
  static_assert(kSub * kQtr * sizeof(float) <= 256 && kDecodeRows * sizeof(float) <= 256);
  static_assert(kSlmTotal <= 21824 && kRowSsOff + kKc <= kRowPartStride);

  constexpr auto kPubPart = esimd::properties{esimd::cache_hint_L1<esimd::cache_hint::uncached>,
                                              esimd::cache_hint_L2<esimd::cache_hint::write_back>, esimd::alignment<4>};
  constexpr auto kRdPart = esimd::properties{esimd::cache_hint_L1<esimd::cache_hint::uncached>,
                                             esimd::cache_hint_L2<esimd::cache_hint::cached>, esimd::alignment<4>};

  return q.submit([&](sycl::handler &h) {
    h.parallel_for<MoeWirePostPreK<Oct, Packed>>(
        sycl::nd_range<1>(static_cast<size_t>(kKc) * WG, WG), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
          esimd::slm_init<kSlmTotal>();
          const int kc = static_cast<int>(it.get_group(0));
          const int lid = static_cast<int>(it.get_local_id(0));
          const int st = lid / kQtr, qtr = lid % kQtr;
          const int h0 = (kc * kQtr + qtr) * kChunk;
          const size_t kcol = static_cast<size_t>(st) * H + h0;

          const int item = kc * WG + lid;
          if constexpr (Oct) {
            if (lid == 0) {
              const bool ok = notify_wait(sent, peer_flag, own_flag, cycles);
              if (!ok) error[0] = 1u;
              esimd::slm_scalar_store<uint32_t>(kSlmFlag, ok ? 1u : 0u);
            }
            esimd::barrier();
            if (!esimd::slm_scalar_load<uint32_t>(kSlmFlag)) return;
            if (item < kQuadBatch) {
              for (int tile = item; tile < rows * kOctStripes; tile += kQuadBatch) {
                const size_t at = static_cast<size_t>(tile) * 128;
                const auto lo = decode<Packed>(plan, card < 4 ? input : remote, tile / kOctStripes, at, zero);
                const auto hi = decode<Packed>(plan, card < 4 ? remote : input, tile / kOctStripes, at, zero);
                hop3::gather(plan, qp, at, esimd::simd<bf16, 128>(lo + hi), cycles, error, block);
              }
            }
          } else {
            // At most 320 simultaneous stripes. R=1 uses FP32 hop 1,
            // matching the original MoE quad_sum even in BF16 wire mode.
            if (item < kQuadBatch) {
              for (int tile = item; tile < rows * kQuadStripes; tile += kQuadBatch) {
                const size_t offset = static_cast<size_t>(tile) * 128;
                const size_t at = pair_slot_at(plan.parity, 0, H, 0) + offset;
                const auto value = esimd::block_load<float, 128>(input + offset);
                const esimd::simd<bf16, 128> y = mail::striped_sum<Packed, true, 128>(
                    value, qp, at, pair_hop_words(H), cycles, error, zero);
                y.copy_to(block + offset);
              }
            }
          }
          // All 128-column stripes are visible before the 160-column mHC
          // groups read them. Use separate counters for the two barriers.
          if (!coop_arrive_wait(lid, kKc, count + 2, kSlmFlag, cycles)) {
            if (lid == 0) error[0] = 1u;
            return;
          }
          coop_depart_reset(lid, kKc, count + 2);
          // Snapshot prev[0..rows-1].pre into SLM before Phase 2A writes mix[] (safe when prev == mix).
          for (int r = lid; r < rows; r += WG) {
            esimd::simd<float, 4> pv(0.f);
            if (prev) {
#pragma unroll
              for (int i = 0; i < kS; ++i) pv[i] = prev[r].pre[i];
            } else {
              pv[0] = 1.f;
            }
            esimd::slm_block_store<float, 4>(kSlmPrevPre + static_cast<uint32_t>(r * 16), pv);
          }

          esimd::barrier();

#pragma unroll 1
          for (int rs = 0; rs < rows; rs += kSub) {
            if (rs > 0) esimd::barrier();
            const int live = rows - rs < kSub ? rows - rs : kSub;

            esimd::simd<bf16, kSub * 16> r_lo(bf16(0.f)), r_hi(bf16(0.f));
            esimd::simd<float, kSub> ss(0.f);
            for (int rb = 0; rb < live; ++rb) {
              const size_t rbase = static_cast<size_t>(rs + rb) * K;
              const esimd::simd<bf16, kChunk> rold =
                  esimd::block_load<bf16, kChunk>(res + rbase + static_cast<size_t>(st) * H + h0);
              esimd::slm_block_store<bf16, kChunk>(
                  static_cast<uint32_t>(((rb * kQtr + qtr) * kS + st) * kChunk * sizeof(bf16)), rold);
            }
            esimd::barrier();
            for (int rb = 0; rb < live; ++rb) {
              const int row = rs + rb;
              const size_t rbase = static_cast<size_t>(row) * K;
              const esimd::simd<float, kChunk> bv =
                  esimd::block_load<bf16, kChunk>(block + static_cast<size_t>(row) * H + h0, kRdPart);
              const MhcMix &m = mix[row];
              const uint32_t sbase = static_cast<uint32_t>((rb * kQtr + qtr) * kS * kChunk * sizeof(bf16));
              const esimd::simd<float, kChunk> a0 = esimd::slm_block_load<bf16, kChunk>(sbase + 0u * kChunk * sizeof(bf16));
              const esimd::simd<float, kChunk> a1 = esimd::slm_block_load<bf16, kChunk>(sbase + 1u * kChunk * sizeof(bf16));
              const esimd::simd<float, kChunk> a2 = esimd::slm_block_load<bf16, kChunk>(sbase + 2u * kChunk * sizeof(bf16));
              const esimd::simd<float, kChunk> a3 = esimd::slm_block_load<bf16, kChunk>(sbase + 3u * kChunk * sizeof(bf16));
              const esimd::simd<float, kChunk> va = bv * m.post[st] + a0 * m.comb[st * kS + 0] +
                                                    a1 * m.comb[st * kS + 1] + a2 * m.comb[st * kS + 2] +
                                                    a3 * m.comb[st * kS + 3];
              esimd::simd<bf16, kChunk> rb_v = va;
              esimd::block_store<bf16, kChunk>(res + rbase + static_cast<size_t>(st) * H + h0, rb_v);
              esimd::slm_block_store<bf16, kChunk>(
                  kSlmPostHalf + static_cast<uint32_t>(((rb * kQtr + qtr) * kS + st) * kChunk * sizeof(bf16)), rb_v);
              r_lo.template select<16, 1>(rb * 16) = rb_v.template select<16, 1>(0);
              r_hi.template select<16, 1>(rb * 16) = rb_v.template select<16, 1>(16);
              const esimd::simd<float, kChunk> rf = rb_v;
              ss[rb] = esimd::reduce<float>(rf * rf, std::plus<>());
            }
            esimd::barrier();

            // Sum the squares of the lagged mix before reusing the SLM region.
#pragma unroll
            for (int k = 0; k < 2; ++k) {
              const int rb = k * kS + st;
              if (rb < live) {
                const int row = rs + rb;
                const esimd::simd<float, 4> pv = esimd::slm_block_load<float, 4>(kSlmPrevPre + static_cast<uint32_t>(row * 16));
                const uint32_t sbase = kSlmRnewBase + static_cast<uint32_t>((rb * kQtr + qtr) * kS * kChunk * sizeof(bf16));
                const esimd::simd<float, kChunk> v0 = esimd::slm_block_load<bf16, kChunk>(sbase + 0u * kChunk * sizeof(bf16));
                const esimd::simd<float, kChunk> v1 = esimd::slm_block_load<bf16, kChunk>(sbase + 1u * kChunk * sizeof(bf16));
                const esimd::simd<float, kChunk> v2 = esimd::slm_block_load<bf16, kChunk>(sbase + 2u * kChunk * sizeof(bf16));
                const esimd::simd<float, kChunk> v3 = esimd::slm_block_load<bf16, kChunk>(sbase + 3u * kChunk * sizeof(bf16));
                const esimd::simd<float, kChunk> mv = static_cast<float>(pv[0]) * v0 + static_cast<float>(pv[1]) * v1 +
                                                          static_cast<float>(pv[2]) * v2 + static_cast<float>(pv[3]) * v3;
                esimd::slm_scalar_store<float>(kSlmSsRow + static_cast<uint32_t>((rb * kQtr + qtr) * 4),
                                               esimd::reduce<float>(mv * mv, std::plus<>()));
              }
            }

            esimd::simd<float, kSub * 16> c0(0.f), c1(0.f);
            dpas_fn_dots<kSub, true>(fn_vnni, K, kcol, r_lo, r_hi, c0, c1);

            esimd::barrier();
            for (int rb = 0; rb < live; ++rb) {
              esimd::simd<float, 32> my(0.f);
              my.template select<16, 1>(0) = c0.template select<16, 1>(rb * 16);
              my.template select<8, 1>(16) = c1.template select<8, 1>(rb * 16);
              my[kMhcMixes] = ss[rb];
              esimd::slm_block_store<float, 32>(static_cast<uint32_t>((lid * kSub + rb) * 32 * sizeof(float)), my);
            }
            esimd::barrier();

            if (lid < live) {
              esimd::simd<float, 32> sum =
                  esimd::slm_block_load<float, 32>(static_cast<uint32_t>(lid * 32 * sizeof(float)));
#pragma unroll
              for (int i = 1; i < WG; ++i)
                sum += esimd::slm_block_load<float, 32>(static_cast<uint32_t>((i * kSub + lid) * 32 * sizeof(float)));
              const size_t rpart = static_cast<size_t>(rs + lid) * kRowPartStride;
              store_part25(part + rpart + static_cast<size_t>(kc) * kNP, sum, kPubPart);
              float ss_r = 0.f;
#pragma unroll
              for (int q_i = 0; q_i < kQtr; ++q_i)
                ss_r += esimd::slm_scalar_load<float>(kSlmSsRow + static_cast<uint32_t>((lid * kQtr + q_i) * 4));
              esimd::block_store<float, 1>(part + rpart + kRowSsOff + kc, esimd::simd<float, 1>(ss_r), kPubPart);
            }
          }

          if (!coop_arrive_wait(lid, kKc, count, kSlmFlag, cycles)) {
            if (lid == 0) error[0] = 1u;
            return;
          }

          // Phase 2A: parallel Sinkhorn across all 32 WGs.
          for (int r = kc; r < rows; r += kKc) {
            const size_t rpart = static_cast<size_t>(r) * kRowPartStride;
            if (lid < kWg) {
              const esimd::simd<float, 32> p0 = load_part25(part + rpart + static_cast<size_t>(2 * lid) * kNP, kRdPart);
              const esimd::simd<float, 32> p1 = load_part25(part + rpart + static_cast<size_t>(2 * lid + 1) * kNP, kRdPart);
              esimd::slm_block_store<float, 32>(static_cast<uint32_t>(lid * 32 * sizeof(float)), p0 + p1);
            }
            esimd::barrier();
            if (lid == 0) {
              esimd::simd<float, 32> co = esimd::slm_block_load<float, 32>(0u);
#pragma unroll
              for (int i = 1; i < kWg; ++i)
                co += esimd::slm_block_load<float, 32>(static_cast<uint32_t>(i * 32 * sizeof(float)));
              (void)finish_mix_row(co, K, iters, false, eps, neps, base, scale, mix, nullptr, r);
            }
            if (r + kKc < rows) esimd::barrier();
          }

          // Phase 2B: all 32 WGs write normalized x in parallel from L1-resident res slices.
          for (int r = lid; r < rows; r += WG) {
            const esimd::simd<float, kKc> sv =
                esimd::block_load<float, kKc>(part + static_cast<size_t>(r) * kRowPartStride + kRowSsOff, kRdPart);
            const float ss_tot = esimd::reduce<float>(sv, std::plus<>());
            const float xr = static_cast<float>(esimd::div_ieee(esimd::simd<float, 1>(1.f),
                                             esimd::sqrt_ieee(esimd::simd<float, 1>(ss_tot / static_cast<float>(H) + neps)))[0]);
            esimd::slm_scalar_store<float>(kSlmSsRow + static_cast<uint32_t>(r * 4), xr);
          }
          esimd::barrier();
          const esimd::simd<float, kChunk> nw = esimd::block_load<float, kChunk>(norm_w + h0);
          for (int r = st; r < rows; r += kS) {
            const esimd::simd<float, 4> pv = esimd::slm_block_load<float, 4>(kSlmPrevPre + static_cast<uint32_t>(r * 16));
            const size_t rbase = static_cast<size_t>(r) * K + h0;
            const esimd::simd<float, kChunk> v0 = esimd::block_load<bf16, kChunk>(res + rbase);
            const esimd::simd<float, kChunk> v1 = esimd::block_load<bf16, kChunk>(res + rbase + H);
            const esimd::simd<float, kChunk> v2 = esimd::block_load<bf16, kChunk>(res + rbase + 2 * H);
            const esimd::simd<float, kChunk> v3 = esimd::block_load<bf16, kChunk>(res + rbase + 3 * H);
            const esimd::simd<float, kChunk> mv = static_cast<float>(pv[0]) * v0 + static_cast<float>(pv[1]) * v1 +
                                                          static_cast<float>(pv[2]) * v2 + static_cast<float>(pv[3]) * v3;
            const float xr = esimd::slm_scalar_load<float>(kSlmSsRow + static_cast<uint32_t>(r * 4));
            esimd::block_store<bf16, kChunk>(x + static_cast<size_t>(r) * H + h0,
                                             esimd::simd<bf16, kChunk>((mv * xr) * nw));
          }

          coop_depart_reset(lid, static_cast<uint32_t>(kKc), count);
        });
  });
}

}  // namespace moe_mhc

// Consumer for the deferred MoE projection. Keep the attention entry
// point separate: it still owns both phases of its reduce-scatter.
decltype(pair_reduce_mhc_post_pre) moe_reduce_mhc_post_pre;
sycl::event moe_reduce_mhc_post_pre(sycl::queue &q, int rows, int n, const float *part, const PairWire &wire, int parity,
                                    moe_bf16 *out, const MhcShape &s, moe_bf16 *res, const MhcWeights &w,
                                    const MhcScratch &sc, const float *norm_w, moe_bf16 *x, MhcMix *mix, const MhcMix *prev) {
  namespace esimd = sycl::ext::intel::esimd;
  const bool oct = moe_mhc::striped_oct(wire.quad, rows, n);
  const bool quad = wire.quad.cards == kWireCardsMax && n == 5120 && rows >= 1 && rows <= moe_mhc::kDecodeRows;
  if (!oct && !quad)
    return pair_reduce_mhc_post_pre(q, rows, n, part, wire, parity, out, s, res, w, sc, norm_w, x, mix, prev);
  const auto plan = moe_mhc::decode_plan(rows, n, parity);
  const auto &d = wire.quad.dma;
  if (!wire.inbox || !wire.error || !wire.quad.complete() || (!oct && !part) || !out || !sc.part || !sc.count ||
      !res || !x || !mix || !norm_w ||
      !w.fn || !w.base || !w.scale || s.hidden != n || !s.lag_pre || s.rows_cap < rows || s.streams != kMhcStreams)
    throw std::invalid_argument("moe_reduce_mhc_post_pre: invalid deferred projection");
  float *send = oct ? plan.send(d.buf[wire.quad.card], d.hold) : nullptr;
  const float *input = oct ? send : part;
  const bool i8_ok = !oct || plan.format != hop3::Format::i8 || rows <= moe_mhc::kI8FusedRows;
  const bool can_fuse = i8_ok && s.rows_cap >= 4 && mhc_esimd::cache_enabled() && mhc_esimd::has_32_xe_cores(q);
  const auto *fn = can_fuse ? mhc_esimd::cached_fn_vnni(q, s.width(), w.fn) : nullptr;
  const bool b16 = rows >= 2 && hop3::policy().quad_bf16(n);
  hop3::ce_clean_dirty_inbox(q, wire.quad, pair_wire_words(n, wire.quad.cards), wire.wait_cycles, wire.error);
  if (!fn) {
    if (oct) hop3::copy_add(q, plan, wire, send, out);
    else if (rows == 1) {
      const auto qp = mail::quad_peers(wire.quad);
      const auto wait = wire.wait_cycles;
      auto *err = wire.error;
      q.parallel_for<MoeQuadSingleFp32K>(sycl::nd_range<1>(80, 1), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
        const int c = static_cast<int>(it.get_global_id(0)) * 64;
        const auto v = esimd::block_load<float, 64>(input + c);
        const esimd::simd<moe_bf16, 64> y = mail::quad_sum<64>(v, qp, pair_slot_at(plan.parity, 0, 5120, c), pair_hop_words(5120),
                                                              kMoeMailEmpty, wait, err);
        y.copy_to(out + c);
      });
    } else pair_reduce(q, rows, n, input, &wire, parity, out);
    return mhc_post_pre(q, s, rows, res, out, w, sc, norm_w, x, mix, prev).done;
  }
  // From 12 rows the TP4 sum takes the attention sum's copy path. The MoE inboxes have their own receive buffers there.
  if (quad && rows >= hop3::kQuadCeMinRows && quad_ce_ready(q, wire.quad))
    return pair_reduce_mhc_post_pre(q, rows, n, part, wire, parity, out, s, res, w, sc, norm_w, x, mix, prev);
  const hop3::MhcPostPreArgs a{s, res, w, sc, norm_w, x, mix, prev};
  if (oct)
    return plan.format == hop3::Format::i8 ? moe_mhc::finish<true, true>(q, plan, wire, input, out, a, fn)
                                          : moe_mhc::finish<true, false>(q, plan, wire, input, out, a, fn);
  return b16 ? moe_mhc::finish<false, true>(q, plan, wire, input, out, a, fn)
             : moe_mhc::finish<false, false>(q, plan, wire, input, out, a, fn);
}

namespace {

namespace esimd = sycl::ext::intel::esimd;
namespace xmx = esimd::xmx;
using bf16 = moe_bf16;
using moed::i8_dot;
using moed::listed_rank;
using moed::ranked_entry;

// kM: the launch's row shape (rows.hpp: 4, 8 or 16), a template parameter of every row-dependent
// piece below. The 16-row shape's GEMM launches run two 8-row halves in each item (one load of each
// weight block, the 8-row body's DPAS chain per half: the same bits per row; two work-groups per tile read
// every tile twice) and the CPU path's fallback in two passes. Buffers inside one step (h, partial) are laid out by the
// shape; the routing record and the mailbox by the capacity kMoeRows, so steps of either shape can follow each other.
constexpr int kW = 16;  // columns per tile
constexpr int kKCall = 16;
constexpr int kGroup = 128;
constexpr int kCombineCols = 64;  // columns per combine work-item
// The four-card owner combine's item moves 128 columns (its partial, the peers' mailbox words and the output row). Each
// column keeps its sum, so no bit moves.
constexpr int kOwnerCombineCols = 128;
constexpr int kRouteLanes = 16;
// Prefetching the next
constexpr int kGateUpKSplit = 8;
constexpr int kDownKSplit = 2;  // (TP4's quarters: 1, moe_decode)

template <int M, int PER, bool CPU, bool FULL, bool SIG, bool SQRT>
class MoeRouteK;
template <int M, int KS, bool A8, int MC, bool OV>
class MoeGateUpK;
template <int M, int KS, bool A8, bool FH, int MC, int PK, int TW, bool OV>
class MoeDownK;
// How the combine's launch ends: the card's partial rounded (one card), the two-card exchange, the four-card two-hop
// sum, or the four-card owner sum (comm/wire.hpp, rows by owner: the card's own rows only).
// fp32: every row's sum to sc.acc, no exchange (the owner sum by copies follows); quad1: launch 1 of the four-card sum in
// three launches (combine_quad)
enum class CombineSum { local, pair, quad, owner, fp32, quad1 };
template <int M, CombineSum SUM>
class MoeCombineK;
class MoeQuadPairK;
class MoeQuadFinishK;

// XEN_MOE_CPU_JOIN (default 1; 0 = off): a step whose CPU link has no fallback and asks for the join
// (MoeCpuLink::no_fallback and ::join: GLM's full cold slab) runs no wait launch. Its combine joins the pool: an item whose row has pool rows waits for the request
// (cpu_wait's poll of the done word: the same request number, uncached loads, fences, bound and timeouts word) and
// reads each pool row from the pool's y where it reads the other slots' partials, in the same slot order with the same
// weights. The same sum: one launch fewer and no copy of the pool's rows into the partial. 0: the wait launch
// (cpu_wait) copies them, as before. A link with a fallback always takes the wait launch.
const bool g_cpu_join = util::env_int("XEN_MOE_CPU_JOIN").value_or(1) != 0;
inline bool cpu_join(const MoeCpuLink &l) { return l.mail != nullptr && l.no_fallback && l.join && g_cpu_join; }

// Order-preserving 16-bit image of bf16 bits: -0 -> +0, NaN -> lowest.
inline uint32_t ordered16(uint32_t b) {  // Selects only (the early return cost the route ~0.9 us per launch)
  b = b == 0x8000u ? 0u : b;
  const uint32_t o = (b & 0x8000u) ? (~b & 0xffffu) : (b | 0x8000u);
  return (b & 0x7fffu) > 0x7f80u ? 0u : o;
}
// Order-preserving 32-bit image of fp32 bits (MoeRouteMode::sigmoid_norm's keys): -0 -> +0, NaN -> 1 (below every
// number, -inf = 0x007fffff), so 0 is free for "taken" and for the padding past the experts.
inline uint32_t ordered32(uint32_t b) {
  b = b == 0x80000000u ? 0u : b;
  const uint32_t o = (b & 0x80000000u) ? ~b : (b | 0x80000000u);
  return (b & 0x7fffffffu) > 0x7f800000u ? 1u : o;
}
// The route's sigmoid (sigmoid_norm's p and the shared gate): one expression, so equal inputs give equal bits.
inline float route_sigmoid(float l) { return 1.f / (1.f + sycl::exp(-l)); }
// sqrt_softplus_norm's p (DeepSeek): sqrt(softplus(l)), softplus as ggml's (l > 20: l).
inline float route_sqrt_softplus(float l) { return sycl::sqrt(l > 20.f ? l : sycl::log1p(sycl::exp(l))); }
template <bool kSqrt>
inline float route_p(float l) {
  if constexpr (kSqrt) return route_sqrt_softplus(l);
  else return route_sigmoid(l);
}

// The route's selection key of expert e's logit: ordered16(bf16 bits) << 16 | (0xffff - e). Keys are unique, so one
// unsigned maximum is the larger bf16 value, then the lower expert id.
inline uint32_t route_key(float logit, int e) {
  return (ordered16(sycl::bit_cast<uint16_t>(bf16(logit))) << 16) | (0xffffu - static_cast<uint32_t>(e));
}
inline int route_key_expert(uint32_t key) { return static_cast<int>(0xffffu - (key & 0xffffu)); }
inline float route_key_value(uint32_t key) {  // the bf16 value back (ordered16's inverse on non-NaN values)
  const uint32_t o = key >> 16;
  const uint16_t vb = static_cast<uint16_t>((o & 0x8000u) ? (o ^ 0x8000u) : (~o & 0xffffu));
  return static_cast<float>(sycl::bit_cast<bf16>(vb));
}

// The largest of N keys as a tree (log2 N dependent steps; an in-order loop is N - 1). Exact in any order.
template <int N>
inline uint32_t tree_max(const uint32_t (&k)[N]) {
  static_assert((N & (N - 1)) == 0, "tree_max: a power of two");
  uint32_t t[N];
#pragma unroll
  for (int x = 0; x < N; ++x) t[x] = k[x];
#pragma unroll
  for (int w = N / 2; w >= 1; w /= 2)
#pragma unroll
    for (int x = 0; x < w; ++x) t[x] = t[x] > t[x + w] ? t[x] : t[x + w];
  return t[0];
}

// A bitmap's set bits below bit n (n < N x 32), and all of them.
template <int N>
inline int bits_below(const uint32_t (&w)[N], int n) {
  int c = 0;
#pragma unroll
  for (int k = 0; k < N; ++k) {
    const uint32_t keep = k < (n >> 5) ? ~0u : k == (n >> 5) ? (1u << (n & 31)) - 1u : 0u;
    c += static_cast<int>(sycl::popcount(w[k] & keep));
  }
  return c;
}
template <int N>
inline int bits_total(const uint32_t (&w)[N]) {
  int c = 0;
#pragma unroll
  for (int k = 0; k < N; ++k) c += static_cast<int>(sycl::popcount(w[k]));
  return c;
}

template <int N>
inline esimd::simd<float, N> sigmoid_v(esimd::simd<float, N> x) SYCL_ESIMD_FUNCTION {
  return esimd::inv(esimd::simd<float, N>(1.f) + esimd::exp(-x));
}
// MoeShape::act_clamp c > 0 (GLM 10): g = min(g, c), u = clamp(u, -c, c), on the bf16-rounded g and u, before
// silu(g) * u. c = 0: no change (a uniform branch; the h arithmetic after it is the same).
template <int N>
inline void act_clamp(esimd::simd<float, N> &g, esimd::simd<float, N> &u, float c) SYCL_ESIMD_FUNCTION {
  if (c > 0.f) {
    g = esimd::min(g, esimd::simd<float, N>(c));
    u = esimd::max(esimd::min(u, esimd::simd<float, N>(c)), esimd::simd<float, N>(-c));
  }
}

// The rows a slot computes, packed into dense kR-row blocks. At 16-32 rows a routed expert gets
// 1.5-2.1 rows on average, which sit in different 8-row quarters of the step: computing every quarter that holds one
// re-read x (the A operand) per quarter and stored every computed row. Packed, a routed slot computes ceil(n / kR)
// blocks of its own rows (one block for n <= kR) and stores only those n rows; every buffer keeps its per-row layout
// (h [slot][row], the partial [slot][row]), so the combine, the CPU path and the tests read them as before. Pack entry i
// = the i-th row of the slot's mask in ascending order; the last block's tail repeats the last routed row (computed,
// never stored). A DPAS row's sums do not depend on the other rows of its call, so a row's bits are the same in any
// block position (test-moe: 17-32-row steps == each row alone). The shared slot packs every row in order.
template <int kN>
struct RowPack {
  esimd::simd<int32_t, kN> row;  // one vector, not kN scalars: 32 scalar entries spilled the 32-row kernels
  int n = 0;  // rows stored: entries [0, n) of row
};
template <int kN>
inline RowPack<kN> pack_rows(uint32_t mask) SYCL_ESIMD_FUNCTION {
  RowPack<kN> p;
  int last = 0;
#pragma unroll
  for (int i = 0; i < kN; ++i) {
    const bool more = mask != 0u;
    last = more ? __builtin_ctz(mask) : last;
    p.row[i] = last;
    p.n += more ? 1 : 0;
    mask &= mask - 1u;  // 0 stays 0
  }
  return p;
}
// The 64-row shape's rows: lo = rows 0-31, hi = rows 32-63, in ascending row order as above. Two
// 32-bit words, not one 64-bit one: every item builds a pack, and 64-bit integer operations are emulated.
template <int kN>
inline RowPack<kN> pack_rows(uint32_t lo, uint32_t hi) SYCL_ESIMD_FUNCTION {
  RowPack<kN> p;
  int last = 0;
#pragma unroll
  for (int i = 0; i < kN; ++i) {
    const bool in_lo = lo != 0u, more = in_lo || hi != 0u;
    const int at = in_lo ? __builtin_ctz(lo) : 32 + __builtin_ctz(hi | 0x80000000u);  // (the guard bit: hi may be 0 when !more)
    last = more ? at : last;
    p.row[i] = last;
    p.n += more ? 1 : 0;
    lo &= lo - 1u;  // 0 stays 0
    hi &= in_lo ? hi : hi - 1u;  // hi's turn only once lo is empty
  }
  return p;
}
// A routed slot's rows as mask words: word w, bit r = row 32 w + r (MoeRoute::mask, then mask_hi). One word up to the
// 32-row shape, kM / 32 words above it.
template <int kM>
inline constexpr int kMaskWordsOf = kM > kStepRows32 ? kM / kMoeMaskBits : 1;
template <int kWords>
struct RowMask {
  uint32_t word[kWords];
};
// Slot u's mask from its first word (the caller's own load, issued beside the slot's blob pointer) and the record's
// further words.
template <int kWords>
inline RowMask<kWords> slot_mask(const MoeRoute *rt, int u, uint32_t first_word) SYCL_ESIMD_FUNCTION {
  RowMask<kWords> m;
  m.word[0] = first_word;
#pragma unroll
  for (int w = 1; w < kWords; ++w) m.word[w] = rt->mask_hi[w - 1][u];
  return m;
}
// (row_count, first_row and has_rows are plain scalar code: the route's SIMT kernel calls them too)
template <int kWords>
inline int row_count(const RowMask<kWords> &m) {
  int c = 0;
#pragma unroll
  for (int w = 0; w < kWords; ++w) c += __builtin_popcount(m.word[w]);
  return c;
}
// The lowest row of a mask (a mask with no row: 0), and whether it holds a row.
template <int kWords>
inline int first_row(const RowMask<kWords> &m) {
  int r = 0;
#pragma unroll
  for (int w = kWords - 1; w >= 0; --w) r = m.word[w] != 0u ? kMoeMaskBits * w + __builtin_ctz(m.word[w]) : r;
  return r;
}
template <int kWords>
inline bool has_rows(const RowMask<kWords> &m) {
  uint32_t any = 0u;
#pragma unroll
  for (int w = 0; w < kWords; ++w) any |= m.word[w];
  return any != 0u;
}
// The first kN rows of a mask, packed as above. One and two words keep their own forms; more words (the 128-row
// shape's four) take the next row from the lowest word that still holds one.
template <int kN, int kWords>
inline RowPack<kN> pack_rows(const RowMask<kWords> &m) SYCL_ESIMD_FUNCTION {
  if constexpr (kWords == 1) {
    return pack_rows<kN>(m.word[0]);
  } else if constexpr (kWords == 2) {
    return pack_rows<kN>(m.word[0], m.word[1]);
  } else {
    RowMask<kWords> left = m;
    RowPack<kN> p;
    int last = 0;
#pragma unroll
    for (int i = 0; i < kN; ++i) {
      const bool more = has_rows(left);
      last = more ? first_row(left) : last;
      p.row[i] = last;
      p.n += more ? 1 : 0;
      bool cleared = false;  // that row's bit: the lowest set bit of the lowest word that holds one
#pragma unroll
      for (int w = 0; w < kWords; ++w) {
        const bool here = !cleared && left.word[w] != 0u;
        left.word[w] &= here ? left.word[w] - 1u : ~0u;
        cleared = cleared || here;
      }
    }
    return p;
  }
}
// Pack entries [w kN, w kN + kN) of a wider pack: the w-th window of a slot's rows (64 rows = two 32-row windows).
template <int kN, int kAll>
inline RowPack<kN> pack_window(const RowPack<kAll> &all, int w) SYCL_ESIMD_FUNCTION {
  RowPack<kN> p;
  esimd::simd<int32_t, kAll> rows = all.row;  // (select needs a non-const vector)
  p.row = rows.template select<kN, 1>(w * kN);
  const int left = all.n - w * kN;
  p.n = left < 0 ? 0 : left > kN ? kN : left;
  return p;
}
// kN consecutive rows from `first` (the shared slot's rows of one window).
template <int kN>
inline RowPack<kN> row_run(int first) SYCL_ESIMD_FUNCTION {
  RowPack<kN> p;
  p.row = esimd::simd<int32_t, kN>(first, 1);
  p.n = kN;
  return p;
}
template <int kN>
inline RowPack<kN> all_rows() SYCL_ESIMD_FUNCTION {
  RowPack<kN> p;
#pragma unroll
  for (int i = 0; i < kN; ++i) p.row[i] = i;
  p.n = kN;
  return p;
}
// The blocks of kR packed rows that hold stored rows (bit b: pack entries [b kR, b kR + kR)).
template <int kR>
inline uint32_t pack_blocks(int n) SYCL_ESIMD_FUNCTION {
  return (1u << ((n + kR - 1) / kR)) - 1u;
}

// x rows (pack entries [at, at + kM)) -> the A operand of one 128-k group.
template <int kM, int kN>
inline esimd::simd<bf16, kM * kGroup> a_group(const bf16 *x, int ld, int k0, const RowPack<kN> &p, int at = 0) SYCL_ESIMD_FUNCTION {
  esimd::simd<bf16, kM * kGroup> a;
#pragma unroll
  for (int r = 0; r < kM; ++r) a.template select<kGroup, 1>(r * kGroup) = esimd::block_load<bf16, kGroup>(x + static_cast<size_t>(p.row[at + r]) * ld + k0);
  return a;
}
// x rows [kM][k] -> the A operand of one 128-k group (rows in order: the CPU path's fallback).
template <int kM>
inline esimd::simd<bf16, kM * kGroup> a_group(const bf16 *x, int ld, int k0) SYCL_ESIMD_FUNCTION {
  esimd::simd<bf16, kM * kGroup> a;
#pragma unroll
  for (int r = 0; r < kM; ++r) a.template select<kGroup, 1>(r * kGroup) = esimd::block_load<bf16, kGroup>(x + static_cast<size_t>(r) * ld + k0);
  return a;
}

// A k piece of a TP blob's down codes (moe_tp_layout): PK = 64, a half block (512 bytes = the first or second half of a
// 1024-byte block); PK = 32, a quarter block (256 bytes). Byte (kg/2)*16 +
// lane; PK / 16 bf16 DPAS calls give the piece's fp32 sum before its group's scale.
constexpr int kHalf = 64, kHalfBytes = kW4BlockBytes / 2, kQuarter = 32;
template <int PK>
inline constexpr int kPieceBytes = PK * kW4BlockBytes / kGroup;
template <int kM, int PK, int kN>
inline esimd::simd<bf16, kM * PK> a_piece(const bf16 *x, int ld, int k0, const RowPack<kN> &p) SYCL_ESIMD_FUNCTION {
  esimd::simd<bf16, kM * PK> a;
#pragma unroll
  for (int r = 0; r < kM; ++r) a.template select<PK, 1>(r * PK) = esimd::block_load<bf16, PK>(x + static_cast<size_t>(p.row[r]) * ld + k0);
  return a;
}
template <int kM, int PK = kHalf>
inline esimd::simd<float, kM * kW> piece_dot(esimd::simd<uint8_t, kPieceBytes<PK>> raw, esimd::simd<bf16, kM * PK> a) SYCL_ESIMD_FUNCTION {
  constexpr int kAcc = kM * kW;
  constexpr int kCB = w4::kCallBytes;  // 128
  esimd::simd<float, kAcc> gsum(0.f);
#pragma unroll
  for (int j = 0; j < PK / kKCall; ++j) {
    const esimd::simd<uint8_t, kCB> bytes = raw.template select<kCB, 1>(j * kCB);
    const esimd::simd<int16_t, kCB> lo = esimd::simd<int16_t, kCB>(bytes & 15) - kW4Zero;
    const esimd::simd<int16_t, kCB> hi = esimd::simd<int16_t, kCB>(bytes >> 4) - kW4Zero;
    esimd::simd<bf16, 2 * kCB> b;
    b.template select<kCB, 2>(0) = esimd::simd<float, kCB>(lo);
    b.template select<kCB, 2>(1) = esimd::simd<float, kCB>(hi);
    esimd::simd<bf16, kM * kKCall> at;
#pragma unroll
    for (int r = 0; r < kM; ++r) at.template select<kKCall, 1>(r * kKCall) = a.template select<kKCall, 1>(r * PK + j * kKCall);
    gsum = xmx::dpas<8, kM, float, float, bf16, bf16>(gsum, b, at);
  }
  return gsum;
}

// The 16-row shape's W4 x bf16 tiles. NC calls' B operands (q - 8 as bf16, VNNI: group_dot's /
// piece_dot's widening, call by call) from raw bytes, made once and shared by both 8-row halves; each half's DPAS chain
// then runs in group_dot's call order on its own sums: the same bits as the 8-row tile, one widening for 16 rows.
template <int NC, int NB>
inline esimd::simd<bf16, NC * 2 * w4::kCallBytes> b_calls(esimd::simd<uint8_t, NB> raw, int c0) SYCL_ESIMD_FUNCTION {
  constexpr int kCB = w4::kCallBytes;
  esimd::simd<bf16, NC * 2 * kCB> b;
#pragma unroll
  for (int c = 0; c < NC; ++c) {
    const esimd::simd<uint8_t, kCB> bytes = raw.template select<kCB, 1>((c0 + c) * kCB);
    const esimd::simd<int16_t, kCB> lo = esimd::simd<int16_t, kCB>(bytes & 15) - kW4Zero;
    const esimd::simd<int16_t, kCB> hi = esimd::simd<int16_t, kCB>(bytes >> 4) - kW4Zero;
    b.template select<kCB, 2>(c * 2 * kCB) = esimd::simd<float, kCB>(lo);
    b.template select<kCB, 2>(c * 2 * kCB + 1) = esimd::simd<float, kCB>(hi);
  }
  return b;
}
// b_calls on the gate|up codes, stored in the s4 order (tile/w4_widen.hpp): the same values per call.
template <int NC>
inline esimd::simd<bf16, NC * 2 * w4::kCallBytes> s4_calls(esimd::simd<uint8_t, kW4BlockBytes> raw, int c0) SYCL_ESIMD_FUNCTION {
  constexpr int kCB = w4::kCallBytes;
  esimd::simd<bf16, NC * 2 * kCB> b;
#pragma unroll
  for (int c = 0; c < NC; ++c) b.template select<2 * kCB, 1>(c * 2 * kCB) = w4::s4_call_codes(raw, c0 + c);
  return b;
}
// gsum [kHS][kR][16] += x rows (the pack's [kHS x kR] entries)[k0, k0 + NC x 16) * B, per block in call order (the
// blocks of hm only).
template <int kR, int kHS, int NC>
inline void dot_calls(esimd::simd<float, kHS * kR * kW> &gsum, esimd::simd<bf16, NC * 2 * w4::kCallBytes> b, const bf16 *x, int ld, int k0,
                      uint32_t hm, const RowPack<kHS * kR> &p) SYCL_ESIMD_FUNCTION {
  constexpr int kCB = w4::kCallBytes, kK = NC * kKCall;
#pragma unroll
  for (int hh = 0; hh < kHS; ++hh) {
    if (!((hm >> hh) & 1u)) continue;
    esimd::simd<bf16, kR * kK> a;
#pragma unroll
    for (int r = 0; r < kR; ++r) a.template select<kK, 1>(r * kK) = esimd::block_load<bf16, kK>(x + static_cast<size_t>(p.row[hh * kR + r]) * ld + k0);
    esimd::simd<float, kR * kW> gs = gsum.template select<kR * kW, 1>(hh * kR * kW);
#pragma unroll
    for (int c = 0; c < NC; ++c) {
      esimd::simd<bf16, kR * kKCall> at;
#pragma unroll
      for (int r = 0; r < kR; ++r) at.template select<kKCall, 1>(r * kKCall) = a.template select<kKCall, 1>(r * kK + c * kKCall);
      const esimd::simd<bf16, 2 * kCB> bc = b.template select<2 * kCB, 1>(c * 2 * kCB);
      gs = xmx::dpas<8, kR, float, float, bf16, bf16>(gs, bc, at);
    }
    gsum.template select<kR * kW, 1>(hh * kR * kW) = gs;
  }
}

// the 16- / 32-row shapes: 8-row blocks per item.
// The 64- and 128-row shapes: one body still computes at most four blocks (eight blocks of accumulators do not
// fit the registers), so a slot with more than 32 rows runs the four-block body once per 32-row window of its pack.
inline constexpr int kBodyBlocksMax = 4;
template <int MC>
inline constexpr int kBlockRows = MC > 8 ? 8 : MC;  // rows of one DPAS chain
template <int MC>
inline constexpr int kHalvesOf = MC > 8 ? std::min(MC / 8, kBodyBlocksMax) : 1;  // blocks one body computes
template <int MC>
inline constexpr int kWindowsOf = MC / (kHalvesOf<MC> * kBlockRows<MC>);  // packed-row windows of a slot (2 at 64 rows, 4 at 128)
// On the shapes above 32 rows a routed slot of 9-16 rows runs the two-block body (the 16-row shape's): with every
// multi-block slot in the window loop, gate_up + down cost more per layer than with this tier.
template <int MC>
inline constexpr bool kTwoBlockTier = kWindowsOf<MC> > 1;
// The first row of block hh of the shared slot's pack (its rows are consecutive): hh x 8 on the shapes of one window (a
// constant), the pack's entry on the wider shapes, whose later windows start at rows 32, 64 and 96.
template <int MC, int kN>
inline int block_row0(const RowPack<kN> &pk, int hh) SYCL_ESIMD_FUNCTION {
  if constexpr (kWindowsOf<MC> > 1) return pk.row[hh * kBlockRows<MC>];
  else return hh * kBlockRows<MC>;
}

// The h and partial scratch hold one row (max(inter, shared_inter) bf16 / hidden fp32) per entry. Up to 32 rows the
// entry of (slot u, row r) is u x kM + r at the launch's shape kM: [slot][row] (the CPU path, rot_quant and the A8 h
// use it). The shapes above 32 rows number them by (row, rank): entry r x (topk + 1) + j is row r's j-th listed slot
// (the route's row_slot, ascending), entry r x (topk + 1) + topk its shared slot. A [slot][row] 64-row scratch takes
// (64 topk + 1) x 64 entries, of which a step uses at most 64 (topk + 1); by rank the 64- and 128-row shapes fit in the
// 32-row shape's entries (moe_scratch_entries), which gives the cards' VRAM back to the KV pool. Every reader loads the
// same row from its entry, so the sums keep their bits.
template <int kM>
inline constexpr bool kRankedScratch = kM > kStepRows32;
// (ranked_entry and listed_rank: moe_dev.hpp)
// The entry of (slot u, row r) at the launch's shape kM (u == slots: the shared slot).
template <int kM>
inline int scratch_entry(const MoeRoute *rt, int u, int r, int slots, int topk) SYCL_ESIMD_FUNCTION {
  if constexpr (kRankedScratch<kM>) return ranked_entry(r, u == slots ? topk : listed_rank(rt, u, r), topk);
  else return u * kM + r;
}
// A slot's rows are addressed as entry_base(u) + row_entry(r): [slot][row] = the slot's block + the row, ranked = 0 + the
// row's entry. So the 1-32-row shapes keep their address arithmetic as it was.
template <int kM>
inline int entry_base(int u) SYCL_ESIMD_FUNCTION {
  if constexpr (kRankedScratch<kM>) return 0;
  else return u * kM;
}
template <int kM>
inline int row_entry(const MoeRoute *rt, int u, int r, int slots, int topk) SYCL_ESIMD_FUNCTION {
  if constexpr (kRankedScratch<kM>) return scratch_entry<kM>(rt, u, r, slots, topk);
  else return r;
}
// Entries from one row of the shared slot to the next (the shared slot holds every row, so its entries are evenly spaced).
template <int kM>
inline int shared_entry_pitch(int topk) {
  return kRankedScratch<kM> ? topk + 1 : 1;
}
// A pack's rows as row_entry values of slot u: the h / partial rows the pack names sit at (entry_base + entry) x width.
template <int kM, int kN>
inline RowPack<kN> entries_of(RowPack<kN> pk, const MoeRoute *rt, int u, int slots, int topk) SYCL_ESIMD_FUNCTION {
  if constexpr (kRankedScratch<kM>) {
#pragma unroll
    for (int i = 0; i < kN; ++i) pk.row[i] = scratch_entry<kM>(rt, u, pk.row[i], slots, topk);
  }
  return pk;
}

// ---- launch 2: route ----------------------------------------------------------------------------
// One work-group, one 16-lane sub-group per row. The launch is one chain of latencies (an item per hardware thread, no
// work to spread), so each phase keeps its dependent chain short and nothing waits on a global round trip it could
// have issued earlier:
// - lane l holds experts l, l + 16, l + 32, ... as keys (route_key: order-preserving bf16 value << 16 | 0xffff - id):
//   one load message reads 16 adjacent logits. Keys are unique, so a maximum is the larger value, then the lower id;
// - K passes: the lane's tree maximum, the sub-group maximum, the winner cleared; lane j keeps pass j's key;
// - the softmax over lanes < K: one sub-group sum, the same lanes in the same order whatever the layout;
// - the list is ascending expert id over this card's list range. Lane j of row r ORs bit r into the expert's row mask
//   and the expert's bit into a presence bitmap (SLM); after one barrier an expert's slot is the count of present
//   experts below it (bits_below), so every lane knows its slot without a work-group scan. The expert's first row
//   writes its list entry (id, blob, row mask, hits, the zeros of the rows not routed to it), every lane its own
//   weight and its row slot (its expert's rank among the row's listed experts, from the sub-group's other lanes);
// - the lane's expert's blob pointer and hit counter are read right after the selection, so their round trip runs
//   under the barriers. Hits (optional, device [experts]) += 1 per expert of the list: the decode reads the server's
//   hot-expert ranking counts. Each expert has one writer (its first row), so a plain add is race-free.
// Per-row rule for the CPU path: a row hands the layer's pool experts it routes to (cold[] == 2) to the host pool when
// it routes to at least cpu.min_cold of them (a sub-group sum over its top-k lanes), so a (row, expert) pair's unit is
// a function of that row alone. Experts with pool rows (a second bitmap) go to cpu_slot / cpu_blob / cpu_mask (the
// pool's rows) and the mailbox in list order (index = pool experts below it); an expert whose every row is the pool's
// gets a null blob[] entry (gate_up / down skip it), one that other rows need stays on the card (the wait launch
// overwrites only the pool's rows of its partial). Then x's rows to cpu.x and the request number (a device counter:
// unique per graph replay) to the mailbox after a system-scope release fence. A per-row rule keeps a sequence's bits
// from depending on its batch-mates' routes.
// The 128-row shape's 2,048 (row, lane) pairs do not fit one work-group (kRouteItemsMax), so its items carry two rows
// of their lane, one after the other in every phase: sub-group g holds rows g and g + 64. A row's selection, weights
// and list entries do not depend on which sub-group computes them or in which turn.
inline constexpr int kRouteItemsMax = 1024;  // the largest work-group the cards run
// One row's lane after the selection: its expert among the row's top-k (lanes >= K hold none) and where the card's
// list puts it.
struct RouteLane {
  int expert = 0;                // the lane's selected expert (global id)
  float weight = 0.f;            // its softmax weight over the row's top-k
  bool in = false;               // the row is live and the expert is on this card's list
  int el = 0;                    // its list entry (the expert id from the list's first)
  const uint8_t *blob = nullptr;  // its blob, from the card's table
  uint32_t hit = 0u;             // its hit counter as read
  int rank = 0;                  // among the row's listed experts (ascending id = ascending slot)
  bool pool = false;             // the CPU path: the expert is the host pool's
  int n_pool = 0;                // the CPU path: the row's pool experts
};
// kSig (MoeRouteMode::sigmoid_norm, GLM-5.3): lane keys = ordered32(p + bias[e]) in fp32, p = sigmoid(fp32 logit)
// (bias null: p alone). A pass takes the sub-group max of the keys, then the sub-group min of the expert ids at that
// key (the lowest id wins a tie; a lane's experts ascend, so its first match is its lowest). Lane j < K then reads
// its expert's logit again and computes p with the same expression; every lane sums the K p in rank order
// (select_from_group: the same order on every card); w = p / max(sum, route_floor) * route_scale.
// kSqrt (MoeRouteMode::sqrt_softplus_norm, DeepSeek-V4): the same with p = sqrt(softplus(fp32 logit)) and
// w = p / (sum + route_floor) * route_scale.
// shared_gate false: rt->shared_gate = 1 and column E is not read (the router has `experts` rows).
template <int kM, int PER, bool kCpu, bool kFull, bool kSig = false, bool kSqrt = false>
sycl::event route(sycl::queue &q, const MoeShape &s, int rows, const float *logits, int ld, const uint8_t *const *blobs, MoeRoute *rt,
                  uint32_t *hits = nullptr, const bf16 *xin = nullptr, const uint8_t *cold = nullptr, MoeCpuLink cpu = {},
                  const float *bias = nullptr) {
  static_assert(!kSig || !kFull, "moe route: sigmoid_norm takes the guarded key load");
  const int H = s.hidden;
  const bool sg_on = s.shared_gate;  // false: the shared expert's weight is 1
  const float r_scale = s.route_scale, r_floor = s.route_floor;
  const bool clamp_sum = s.clamp_route_sum;
  const int32_t *selected = kSqrt ? s.selected_experts : nullptr;
  const int E = s.experts, K = s.topk, card = s.card, cards = s.cards, per_ep = E / s.cards;
  const int l0 = s.tp ? 0 : card * per_ep, l1 = s.tp ? E : (card + 1) * per_ep;  // the list's experts
  const int T = s.shared_inter / kW;
  constexpr int kRowsPerItem = kM * kRouteLanes > kRouteItemsMax ? kM * kRouteLanes / kRouteItemsMax : 1;
  constexpr int kSubGroups = kM / kRowsPerItem;  // sub-group g holds rows g + j kSubGroups, j < kRowsPerItem
  constexpr int kItems = kSubGroups * kRouteLanes;
  // The shapes above 32 rows (kWide): an expert's rows are kMaskWords mask words (32 rows each). Each lane writes its
  // own weight into the record; the other shapes also write the zeros of a slot's unrouted rows (a wide record holds a
  // row's own slots only: the combine reads no others).
  const bool iq_hot = s.iq;  // MoeRoute::hot (uniform)
  constexpr bool kWide = kM > kStepRows32;
  constexpr int kMaskWords = kMaskWordsOf<kM>;
  static_assert(!kCpu || (kM <= kMoeCpuRows && kMaskWords <= 2), "moe route: CPU mailbox capacity");
  constexpr int kEntries = PER * kRouteLanes;  // the experts an instance can list (>= l1 - l0)
  constexpr int kPerItem = std::max(1, kEntries / kItems);  // table entries an item zeroes
  static_assert(kPerItem * kItems >= kEntries, "moe route: the items zero every table entry");
  constexpr int kBitWords = kEntries / 32;
  const bool join = kCpu && cpu_join(cpu);  // MoeRoute::join: the combine joins the pool (XEN_MOE_CPU_JOIN)
  return q.submit([&](sycl::handler &h) {
    sycl::local_accessor<uint32_t, 1> mask(sycl::range<1>(kEntries * kMaskWords), h);  // [expert][word]: its rows
    sycl::local_accessor<uint32_t, 1> present(sycl::range<1>(kBitWords), h);  // bit e: expert e is listed
    sycl::local_accessor<uint32_t, 1> cmask(sycl::range<1>(kCpu ? kEntries * kMaskWords : 1), h);  // the pool's rows per expert
    sycl::local_accessor<uint32_t, 1> pooled(sycl::range<1>(kCpu ? kBitWords : 1), h);  // bit e: expert e has pool rows
    sycl::local_accessor<uint32_t, 1> hotb(sycl::range<1>(kBitWords), h);  // bit e: the card computes expert e (MoeRoute::hot)
    h.parallel_for<MoeRouteK<kM, PER, kCpu, kFull, kSig, kSqrt>>(
        sycl::nd_range<1>(kItems, kItems), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(kRouteLanes)]] {
          const auto sg = it.get_sub_group();
          const int g = static_cast<int>(sg.get_group_linear_id());
          const int lane = static_cast<int>(sg.get_local_linear_id());
          const int i = static_cast<int>(it.get_local_linear_id());
#pragma unroll
          for (int x = 0; x < kPerItem; ++x) {
            const int e = i * kPerItem + x;
            if (e < l1 - l0) {
#pragma unroll
              for (int w = 0; w < kMaskWords; ++w) {
                mask[e * kMaskWords + w] = 0u;
                if constexpr (kCpu) cmask[e * kMaskWords + w] = 0u;
              }
            }
          }
          if (i < kBitWords) {
            present[i] = 0u;
            hotb[i] = 0u;
            if constexpr (kCpu) pooled[i] = 0u;
          }
          // the CPU path (uniform: every item reads the same words)
          const bool cpu_on = kCpu && cpu.mail != nullptr && rows >= cpu.min_rows && cpu.state[1] != 0u;
          // Row r's selection in this sub-group: the lane's expert and weight, and its place on the card's list.
          auto select = [&](int r) {
            RouteLane p;
            const float *lr = logits + static_cast<size_t>(r) * ld + lane;
            uint32_t key[PER];
            if constexpr (kSig) {  // fp32 keys p + bias (or p) in the 32-bit order; the ids stay implicit (x * kRouteLanes + lane)
#pragma unroll
              for (int x = 0; x < PER; ++x) {
                const int e = x * kRouteLanes + lane;
                const bool live = !selected && e < E;
                const float pe = route_p<kSqrt>(lr[live ? x * kRouteLanes : 0]);  // the fp32 logit, as llama.cpp
                const float kv = pe + (bias && live ? bias[e] : 0.f);  // + 0 without a bias: p >= +0, so the same bits
                key[x] = live ? ordered32(sycl::bit_cast<uint32_t>(kv)) : 0u;
              }
            } else {
#pragma unroll
              for (int x = 0; x < PER; ++x) {  // (kFull: every lane's PER keys exist; else a clamped load, then a select)
                const int e = x * kRouteLanes + lane;
                const bool live = kFull || e < E;
                key[x] = live ? route_key(lr[live ? x * kRouteLanes : 0], e) : 0u;
              }
            }
            // the shared expert's gate logit, read with the keys (shared_gate false: no gate row)
            const float gate_logit = sg_on ? logits[static_cast<size_t>(r) * ld + E] : 0.f;
            if constexpr (kSig) {
              constexpr int kNone = 0x7fffffff;
              int my_e = selected && r < rows && lane < K ? selected[static_cast<size_t>(r) * K + lane] : 0;
              for (int j = 0; !selected && j < K; ++j) {
                const uint32_t m = sycl::reduce_over_group(sg, tree_max(key), sycl::maximum<uint32_t>());
                int xi = PER;  // this lane's first expert at the key (its lowest id: a lane's ids ascend with x)
#pragma unroll
                for (int x = PER - 1; x >= 0; --x) xi = key[x] == m ? x : xi;
                const int win = sycl::reduce_over_group(sg, xi < PER ? xi * kRouteLanes + lane : kNone, sycl::minimum<int>());
#pragma unroll
                for (int x = 0; x < PER; ++x) key[x] = x * kRouteLanes + lane == win ? 0u : key[x];
                if (lane == j) my_e = win == kNone ? 0 : win;  // (kNone: topk > experts, refused by the callers)
              }
              p.expert = my_e;
              const float pv = lane < K ? route_p<kSqrt>(logits[static_cast<size_t>(r) * ld + my_e]) : 0.f;
              float z = 0.f;  // rank order on every lane: the same bits on every lane and card
              for (int k2 = 0; k2 < K; ++k2) z += sycl::select_from_group(sg, pv, k2);
              const float d = kSqrt && !clamp_sum ? z + r_floor : z < r_floor ? r_floor : z;
              p.weight = pv / d * r_scale;
            } else {
              uint32_t mine = 0u, top = 0u;  // lane j < K: the j-th largest key; top: the largest
              for (int j = 0; j < K; ++j) {
                const uint32_t m = sycl::reduce_over_group(sg, tree_max(key), sycl::maximum<uint32_t>());
#pragma unroll
                for (int x = 0; x < PER; ++x) key[x] = key[x] == m ? 0u : key[x];
                if (j == 0) top = m;
                if (lane == j) mine = m;
              }
              p.expert = lane < K ? route_key_expert(mine) : 0;
              const float my_v = lane < K ? route_key_value(mine) : 0.f;
              const float ex = lane < K ? sycl::exp(my_v - route_key_value(top)) : 0.f;
              const float z = sycl::reduce_over_group(sg, ex, sycl::plus<float>());
              p.weight = ex / z;
            }
            if (lane < K) {
              rt->ids[r][lane] = p.expert;
              rt->topw[r][lane] = p.weight;
            }
            if (lane == 0) rt->shared_gate[r] = sg_on ? 1.f / (1.f + sycl::exp(-static_cast<float>(bf16(gate_logit)))) : 1.f;
            // The list covers this card's experts (EP) or all of them (TP).
            p.in = lane < K && r < rows && p.expert >= l0 && p.expert < l1;
            p.el = p.in ? p.expert - l0 : 0;
            p.blob = p.in && blobs ? blobs[p.el] : nullptr;
            p.hit = p.in && hits ? hits[p.expert] : 0u;
            p.pool = cpu_on && p.in && cold[p.el] == 2;
            p.n_pool = cpu_on ? sycl::reduce_over_group(sg, p.pool ? 1 : 0, sycl::plus<int>()) : 0;  // this row's pool experts
            // The row's listed experts' count (its slot list: below, the combine's)
            const int n_in = sycl::reduce_over_group(sg, p.in ? 1 : 0, sycl::plus<int>());
            if (lane == 0) rt->row_n[r] = n_in;
            for (int k2 = 0; k2 < K; ++k2) {
              const int o = sycl::select_from_group(sg, p.in ? p.expert : -1, k2);
              p.rank += p.in && o >= 0 && o < p.expert ? 1 : 0;
            }
            return p;
          };
          RouteLane pick[kRowsPerItem];
#pragma unroll
          for (int j = 0; j < kRowsPerItem; ++j) pick[j] = select(g + j * kSubGroups);
          sycl::group_barrier(it.get_group());  // the tables zeroed
          auto atomic_or = [](uint32_t &word, uint32_t bit) {
            sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::work_group, sycl::access::address_space::local_space>(word)
                .fetch_or(bit);
          };
#pragma unroll
          for (int j = 0; j < kRowsPerItem; ++j) {
            const RouteLane &p = pick[j];
            if (!p.in) continue;
            const int r = g + j * kSubGroups;
            atomic_or(mask[p.el * kMaskWords + (kWide ? r / kMoeMaskBits : 0)], 1u << (kWide ? r % kMoeMaskBits : r));
            atomic_or(present[p.el >> 5], 1u << (p.el & 31));
            if constexpr (kCpu) {
              if (p.pool && p.n_pool >= cpu.min_cold) {
                atomic_or(cmask[p.el * kMaskWords + r / kMoeMaskBits], 1u << (r % kMoeMaskBits));
                atomic_or(pooled[p.el >> 5], 1u << (p.el & 31));
              }
            }
          }
          sycl::group_barrier(it.get_group());
          uint32_t listed[kBitWords];
#pragma unroll
          for (int w = 0; w < kBitWords; ++w) listed[w] = present[w];
          if (i == 0) {
            rt->count = bits_total(listed);
            rt->shared_lo = card * T / cards;
            rt->shared_hi = (card + 1) * T / cards;
          }
          int n_cpu = 0;
          uint32_t pool_bits[kCpu ? kBitWords : 1] = {};  // bit e: expert e has pool rows
          if constexpr (kCpu) {
#pragma unroll
            for (int w = 0; w < kBitWords; ++w) pool_bits[w] = cpu_on ? pooled[w] : 0u;
            n_cpu = sycl::min(bits_total(pool_bits), kMoeCpuMax);  // <= rows x topk <= kMoeCpuMax (setup checks)
          }
          int hot_el[kRowsPerItem], hot_slot[kRowsPerItem];  // the list entries this item wrote that kept a blob (else -1)
#pragma unroll
          for (int j = 0; j < kRowsPerItem; ++j) hot_el[j] = -1, hot_slot[j] = 0;
#pragma unroll
          for (int j = 0; j < kRowsPerItem; ++j) {
            const RouteLane &p = pick[j];
            if (!p.in) continue;
            const int r = g + j * kSubGroups;
            const int slot = bits_below(listed, p.el);
            rt->row_slot[r][p.rank] = static_cast<int16_t>(slot);
            rt->weight[r][slot] = p.weight;
            RowMask<kMaskWords> routed;  // the expert's rows
#pragma unroll
            for (int w = 0; w < kMaskWords; ++w) routed.word[w] = mask[p.el * kMaskWords + w];
            if (r != first_row(routed)) continue;  // the expert's first row writes its list entry
            const uint32_t mk = routed.word[0];
            const uint8_t *b = p.blob;
            if constexpr (kCpu) {
              // Use only 32-bit local atomics. An expert can first appear in rows 32..63.
              const uint32_t cm = cmask[p.el * kMaskWords];
              const uint32_t hi = kWide ? cmask[p.el * kMaskWords + 1] : 0u;
              const int cpu_index = (cm | hi) != 0u ? bits_below(pool_bits, p.el) : kMoeCpuMax;
              rt->join.at[slot] = static_cast<int16_t>(cpu_index < kMoeCpuMax ? cpu_index : -1);  // cpu_slot's reverse
              if (cpu_index < kMoeCpuMax) {
                rt->cpu_slot[cpu_index] = slot;
                rt->cpu_blob[cpu_index] = b;
                rt->cpu_mask[cpu_index] = cm;
                cpu.mail->mask[cpu_index] = cm;
                cpu.mail->blob[cpu_index] = reinterpret_cast<uint64_t>(b);
                bool all = cm == mk;
                if constexpr (kWide) {
                  cpu.mail->mask_hi[cpu_index] = hi;
                  all = all && hi == routed.word[1];
                }
                if (all) b = nullptr;  // the pool owns every row of this expert
              }
            }
            rt->expert[slot] = p.expert;
            rt->blob[slot] = b;
            rt->mask[slot] = mk;
            if (iq_hot && b != nullptr) {
              atomic_or(hotb[p.el >> 5], 1u << (p.el & 31));
              hot_el[j] = p.el, hot_slot[j] = slot;
            }
#pragma unroll
            for (int w = 1; w < kMaskWords; ++w) rt->mask_hi[w - 1][slot] = routed.word[w];
            if (hits) hits[p.expert] = p.hit + 1u;
            if constexpr (!kWide) {
#pragma unroll
              for (int rr = 0; rr < kM; ++rr)
                if (!((mk >> rr) & 1u)) rt->weight[rr][slot] = 0.f;
            }
          }
          if (iq_hot) {  // moe_iq's hot list: the slots that kept a blob, ascending (an entry's rank among them, as its slot's among the listed)
            sycl::group_barrier(it.get_group());
            uint32_t hot_bits[kBitWords];
#pragma unroll
            for (int w = 0; w < kBitWords; ++w) hot_bits[w] = hotb[w];
            if (i == 0) rt->hot_n = bits_total(hot_bits);
#pragma unroll
            for (int j = 0; j < kRowsPerItem; ++j)
              if (hot_el[j] >= 0) rt->hot[bits_below(hot_bits, hot_el[j])] = static_cast<int16_t>(hot_slot[j]);
          }
          n_cpu = sycl::min(n_cpu, kMoeCpuMax);
          if (cpu.mail && i == 0) {
            rt->cpu_n = n_cpu;
            // No request: still clear the list count, so a host reader of the mailbox (prefill_group) does not take an
            // earlier layer's list. Safe for the pool: it reads n only when it sees a new req, and serve() copies n,
            // mask and blob at its start (a late serve of a timed-out request then serves 0 experts).
            if (n_cpu == 0) cpu.mail->n = 0;
          }
          if (i == 0) {  // every route launch: the combine reads join.mail (null: no join in this step)
            rt->join.mail = join && n_cpu > 0 ? cpu.mail : nullptr;
            rt->join.y = cpu.y, rt->join.wait_cycles = cpu.wait_cycles;
            if (iq_hot) {
              rt->iq_gu_task = 0;
              rt->iq_dn_task = 0;
            }
          }
          if (kCpu && n_cpu > 0) {  // uniform: x's rows to the pool, then the request
            using v4 = sycl::vec<uint32_t, 4>;
            const int chunks = rows * (H / 8);  // 16-byte chunks of the bf16 rows
            const v4 *src = reinterpret_cast<const v4 *>(xin);
            v4 *dst = reinterpret_cast<v4 *>(cpu.x);
            for (int w = i; w < chunks; w += kItems) dst[w] = src[w];
            sycl::atomic_fence(sycl::memory_order::release, sycl::memory_scope::system);
            sycl::group_barrier(it.get_group());
            if (i == 0) {
              cpu.mail->n = n_cpu;
              cpu.mail->rows = rows;
              cpu.mail->row_pitch = kMoeCpuRows;
              const uint32_t c = cpu.state[0] + 1u;
              cpu.state[0] = c;
              rt->cpu_req = c;
              sycl::atomic_fence(sycl::memory_order::release, sycl::memory_scope::system);
              sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::system, sycl::access::address_space::global_space>(cpu.mail->req)
                  .store(c);
            }
          }
        });
  });
}

// The shared expert's work-groups lead the gate_up / down grids. The shared slot computes every
// row (int8 chains of a k part, 1-4 blocks) and, dispatched last, was the launch's tail. Work-group slot g: 0 = the shared slot
// (`slots`), then the routed slots in list order.
inline int slot_of_group(int g, int slots) { return g == 0 ? slots : g - 1; }

// The routed experts' weights are read once per step, so their loads stream
// past L1 and do not allocate in L2 (L1 streaming + L2 uncached), which keeps the 24 MiB L2 for what a step reuses.
// The hints change no bits.
template <int N>
inline esimd::simd<uint8_t, N> wload(const uint8_t *p) SYCL_ESIMD_FUNCTION {
  constexpr auto kStream = esimd::properties{esimd::cache_hint_L1<esimd::cache_hint::streaming>, esimd::cache_hint_L2<esimd::cache_hint::uncached>,
                                             esimd::alignment<64>};
  return esimd::block_load<uint8_t, N>(p, kStream);
}
inline esimd::simd<uint8_t, kW4BlockBytes> wload_block(const uint8_t *p) SYCL_ESIMD_FUNCTION {  // w4:load_block, streamed
  esimd::simd<uint8_t, kW4BlockBytes> raw;
  raw.template select<512, 1>(0) = wload<512>(p);
  raw.template select<512, 1>(512) = wload<512>(p + 512);
  return raw;
}

// ---- launch 3: gate_up -> h ---------------------------------------------------------------------
// A8 (MoeShape:a8): the routed experts read x as int8 (sc.xq, one scale per (row, 128-group)
// in sc.xs) on s8 x s4 DPAS; the shared expert keeps bf16 x.
// `live` routed slots launched (rows x topk of the step: the route record never lists more) beside the shared
// slot's work-groups (the grid's first: slot_of_group); a 1-row step launched kM x topk slots, 3 of 4 of them
// work-groups that only read the count and returned. -1 = all.
// MC rows computed (1-2 for a 1-2-row step; h keeps the kM layout, rows >= MC not written), bf16 x only.
// The operands of one gate_up launch, shared by its work-group bodies.
struct GateUpArgs {
  int H, I, SI, slots, topk, tiles, tiles_i, HW, G, sgu_tiles;
  int SW, w0;  // MoeShape::shared_w(), shared_w0(): shared tile jt is tile jt - w0 of the weights
  float clamp;  // MoeShape::act_clamp (0 = off)
  const MoeRoute *rt;
  bf16 *h;
  MoeBlobLayout lay;
  const int8_t *sgu;
  const float *sgu_scale;
  const uint8_t *xq;
  const float *xs;
  const bf16 *x, *xr;
};

// One gate_up work-group (slot u, tile j): its k parts' sums for NB packed blocks of KR rows (the shape's every block, or
// one), then h for the stored rows. A slot with one block runs the NB = 1 body - its registers are the
// 8-row body's, where the four-block 32-row body spills at 128 GRF. The body is a function over an operand struct,
// not a lambda in the kernel. KR: the rows of one DPAS chain, kBlockRows or (one block, bf16 x) a smaller row tier.
template <int kM, int KS, bool A8, int MC, int NB, int KR, int kN>
inline void gate_up_group(const GateUpArgs &a, int lid, int u, int j, const uint8_t *blob, const RowPack<kN> &pk) SYCL_ESIMD_FUNCTION {
  constexpr int kHS = kHalvesOf<MC>, kR = KR, kAcc = kR * kW;
  static_assert(KR == kBlockRows<MC> || (NB == 1 && !A8), "gate_up: a row tier on the one-block bf16 body only");
  static_assert(NB == 1 || NB == kHS || (NB == 2 && kTwoBlockTier<MC>), "gate_up: one block, a body's every block, or the two-block tier");
  const int proj = lid / KS, part = lid % KS;
  const bool shared = u == a.slots;
  const uint32_t hm = pack_blocks<kR>(pk.n);
  const int s_lo = a.rt->shared_lo;
  esimd::simd<float, NB * kAcc> acc(0.f);  // [block][kR][16]
  int col = j * kW;  // h column of this tile (the shared slot's: from its card's first tile)
  if (!shared) {
    const uint8_t *codes = blob + a.lay.gu_codes;
    const sycl::half *scales = reinterpret_cast<const sycl::half *>(blob + a.lay.gu_scales);
    const int nt = proj * a.tiles_i + j;
    for (int g = part * a.G / KS; g < (part + 1) * a.G / KS; ++g) {
      const auto raw = wload_block(codes + (static_cast<size_t>(g) * 2 * a.tiles_i + nt) * kW4BlockBytes);
      const esimd::simd<float, kW> scale = esimd::block_load<sycl::half, kW>(scales + static_cast<size_t>(g) * 2 * a.I + nt * kW);
      if constexpr (A8) {
        const auto b4 = raw;  // stored as s4 operands
#pragma unroll
        for (int hh = 0; hh < NB; ++hh) {
          if (!((hm >> hh) & 1u)) continue;  // a block with no packed rows
          esimd::simd<uint8_t, kR * kGroup> ah;
#pragma unroll
          for (int r = 0; r < kR; ++r)
            ah.template select<kGroup, 1>(r * kGroup) = esimd::block_load<uint8_t, kGroup>(a.xq + static_cast<size_t>(pk.row[hh * kR + r]) * a.H + g * kGroup);
          esimd::simd<int32_t, kAcc> gs = w4a8::dot_s8<kR, 4>(b4, ah);
          esimd::simd<float, kAcc> gf;
#pragma unroll
          for (int r = 0; r < kR; ++r) gf.template select<kW, 1>(r * kW) = esimd::simd<float, kW>(gs.template select<kW, 1>(r * kW)) * a.xs[pk.row[hh * kR + r] * a.G + g];
          esimd::simd<float, kAcc> ab = acc.template select<kAcc, 1>(hh * kAcc);
          w4::apply_scale<kR>(ab, gf, scale);
          acc.template select<kAcc, 1>(hh * kAcc) = ab;
        }
      } else if constexpr (NB == 1) {
        w4::apply_scale<kR>(acc, w4::s4_group_dot<kR>(raw, a_group<kR>(a.xr, a.H, g * kGroup, pk)), scale);  // routed: the rotated x under MoeShape:rot
      } else {  // Each call's B once for every block (two 64-k passes: fewer live registers)
        esimd::simd<float, NB * kAcc> gsum(0.f);
#pragma unroll
        for (int kk = 0; kk < 2; ++kk) dot_calls<kR, NB, 4>(gsum, s4_calls<4>(raw, kk * 4), a.xr, a.H, g * kGroup + kk * 4 * kKCall, hm, pk);
#pragma unroll
        for (int hh = 0; hh < NB; ++hh) {
          if (!((hm >> hh) & 1u)) continue;
          esimd::simd<float, kAcc> ab = acc.template select<kAcc, 1>(hh * kAcc);
          w4::apply_scale<kR>(ab, gsum.template select<kAcc, 1>(hh * kAcc), scale);
          acc.template select<kAcc, 1>(hh * kAcc) = ab;
        }
      }
    }
  } else if constexpr (KR == kBlockRows<MC>) {  // the shared slot (every row: never a row tier)
    const int jt = s_lo + j, nt = proj * (a.SW / kW) + jt - a.w0, calls = a.H / kKCall;
#pragma unroll
    for (int hh = 0; hh < NB; ++hh)
      acc.template select<kAcc, 1>(hh * kAcc) =
          i8_dot<kR>(a.sgu, a.sgu_tiles, nt, a.x + static_cast<size_t>(block_row0<MC>(pk, hh)) * a.H, a.H, part * calls / KS, (part + 1) * calls / KS);
    col = jt * kW;
    if (KS == 1) {
      const esimd::simd<float, kW> sc16 = esimd::block_load<float, kW>(a.sgu_scale + nt * kW);
#pragma unroll
      for (int r = 0; r < NB * kR; ++r) acc.template select<kW, 1>(r * kW) *= sc16;
    }
  }
#pragma unroll
  for (int hh = 0; hh < NB; ++hh) {
    if (!((hm >> hh) & 1u)) continue;
    esimd::slm_block_store<float, kAcc>(static_cast<uint32_t>((lid * NB + hh) * kAcc * sizeof(float)), acc.template select<kAcc, 1>(hh * kAcc));
  }
  esimd::barrier();
  if (lid != 0) return;
#pragma unroll
  for (int hh = 0; hh < NB; ++hh) {
    if (!((hm >> hh) & 1u)) continue;
    esimd::simd<float, kAcc> gs(0.f), us(0.f);
#pragma unroll
    for (int p = 0; p < KS; ++p) {
      gs += esimd::slm_block_load<float, kAcc>(static_cast<uint32_t>((p * NB + hh) * kAcc * sizeof(float)));
      us += esimd::slm_block_load<float, kAcc>(static_cast<uint32_t>(((KS + p) * NB + hh) * kAcc * sizeof(float)));
    }
    if (shared && KS > 1) {
      const int jt = s_lo + j - a.w0;
      const esimd::simd<float, kW> sg16 = esimd::block_load<float, kW>(a.sgu_scale + jt * kW);
      const esimd::simd<float, kW> su16 = esimd::block_load<float, kW>(a.sgu_scale + (a.SW / kW + jt) * kW);
#pragma unroll
      for (int r = 0; r < kR; ++r) {
        gs.template select<kW, 1>(r * kW) *= sg16;
        us.template select<kW, 1>(r * kW) *= su16;
      }
    }
    esimd::simd<float, kAcc> gb = esimd::simd<bf16, kAcc>(gs);
    esimd::simd<float, kAcc> ub = esimd::simd<bf16, kAcc>(us);
    act_clamp<kAcc>(gb, ub, a.clamp);  // routed and shared alike
    esimd::simd<bf16, kAcc> hv = gb * sigmoid_v<kAcc>(gb) * ub;
    bf16 *hp = a.h + static_cast<size_t>(entry_base<kM>(u)) * a.HW + col;
#pragma unroll
    for (int r = 0; r < kR; ++r) {
      if (hh * kR + r >= pk.n) continue;  // A block's tail (a repeated row) is not stored
      const esimd::simd<bf16, kW> row = hv.template select<kW, 1>(r * kW);
      row.copy_to(hp + static_cast<size_t>(row_entry<kM>(a.rt, u, pk.row[hh * kR + r], a.slots, a.topk)) * a.HW);
    }
  }
}

// The slots a gate_up / down launch covers. A step's unique experts are far fewer than its rows x topk on the 64-row
// shape (the probe's 16 x 4 routes: 253 of the 512 listed slots a layer), and every launched slot past the route's count
// is work-groups that only read the count and return (~42,000 threads a layer at 64 rows). So on that shape the main
// launches cover at most kSlotsPerRow slots a row of the step; the slots past that cap (a step whose rows route to
// unusually many experts) run in an overflow launch whose kOverflowRows work-group rows loop over them. Which launch
// computes a slot does not change its sums: the same bits. On the 32-row shape the cap read no faster (8 x 4 steps).
inline constexpr int kSlotsPerRow = 6;  // the 16 x 4 routes: 3.95 a row on average, 5.2 at the most (335 slots)
inline constexpr int kOverflowRows = 16;
struct SlotSplit {
  int main = 0;           // routed slots [0, main) in the main launches, beside the shared slot
  bool overflow = false;  // routed slots [main, count) in the overflow launches
};
inline SlotSplit split_slots(int live, int rows) {
  const int cap = std::min(live, kSlotsPerRow * rows);
  return {cap, cap < live};
}

// Row tiers: a routed slot of c <= 8 rows (one block) computes on the DPAS repeat count of its tier - 1, 2, 4 or 8 rows -
// not always 8: fewer x / h row loads (a 1-row slot loaded its one row eight times), a smaller SLM part sum and
// epilogue. A row's sums do not depend on the other rows of its DPAS call, so every row keeps its bits. On the 16 x 4
// routes 42 % of the slots have one row and 24 % two. bf16 operands only: the s8 x s4 DPAS changed bits at repeat
// counts 1-3. body: a generic lambda called as body.template operator()<rows of the tier>().
inline constexpr int kRowTierMax = 8;
template <typename Body>
inline void by_row_tier(int c, Body &&body) SYCL_ESIMD_FUNCTION {
  if (c <= 1) body.template operator()<1>();
  else if (c <= 2) body.template operator()<2>();
  else if (c <= 4) body.template operator()<4>();
  else body.template operator()<kRowTierMax>();
}

// OV: the overflow launch (split_slots): no shared slot; its kOverflowRows work-group rows loop over the routed slots
// [first, count). Otherwise the main launch: `live` routed slots and the shared one, a work-group row each.
template <int kM, int KS, bool A8, int MC = kM, bool OV = false>
sycl::event gate_up(sycl::queue &q, const MoeShape &s, const bf16 *x_in, const bf16 *xr_in, const MoeWeights &w, const MoeScratch &sc, int live = -1,
                    int first = 0) {
  static_assert(!A8 || MC == kM, "gate_up: fewer computed rows on the bf16 path only");
  // The 16-row shape = two 8-row halves in each item (kHS): one weight block load, the 8-row body's DPAS
  // chain per half on its rows (same bits per row). The halves ran as two work-groups before, which read every tile
  // twice. The 32-row shape = four blocks alike, packed rows.
  constexpr int kHS = kHalvesOf<MC>, kR = kBlockRows<MC>, kWin = kWindowsOf<MC>;
  constexpr int kWords = kMaskWordsOf<MC>;
  constexpr int kAcc = kR * kW;
  constexpr bool kRowTiers = kR == kRowTierMax && !A8;
  GateUpArgs a{};
  a.H = s.hidden, a.I = s.inter_local(), a.SI = s.shared_inter, a.slots = kM * s.topk, a.topk = s.topk;
  a.clamp = s.act_clamp;
  // A card's shared tiles come from the route record: a fixed 1/cards.
  const int tps_max = a.SI / kW / s.cards;
  a.tiles_i = a.I / kW, a.tiles = std::max(a.tiles_i, tps_max);
  a.SW = s.shared_w(), a.w0 = s.shared_w0();
  a.HW = std::max(s.inter, a.SI), a.G = a.H / kGroup, a.sgu_tiles = 2 * a.SW / kW;
  a.rt = sc.route, a.h = sc.h, a.lay = w.blob;
  a.sgu = static_cast<const int8_t *>(w.shared_gu.w), a.sgu_scale = w.shared_gu.scale;
  a.xq = reinterpret_cast<const uint8_t *>(sc.xq), a.xs = sc.xs, a.x = x_in, a.xr = xr_in;
  const int nl = live < 0 || live > a.slots ? a.slots : live, tiles = a.tiles;
  const size_t slot_rows = OV ? static_cast<size_t>(kOverflowRows) : static_cast<size_t>(nl + 1);
  return q.parallel_for<MoeGateUpK<kM, KS, A8, MC, OV>>(
      sycl::nd_range<2>({slot_rows, static_cast<size_t>(tiles) * 2 * KS}, {1, static_cast<size_t>(2 * KS)}), [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
        esimd::slm_init<2 * KS * kHS * kAcc * sizeof(float)>();
        // a grid of (slot, tile): the ids come from the launch, not from a division by the tile count in every item
        const int j = static_cast<int>(it.get_group(1));
        const int lid = static_cast<int>(it.get_local_id(1));
        const MoeRoute *rt = a.rt;
        // Slot u's work-group body. Every exit is uniform per work-group (the overflow loop's barriers rely on it).
        auto slot = [&](int u, int count) SYCL_ESIMD_FUNCTION {
          const bool shared = u == a.slots;
          // the shared columns, the blob pointer and the row mask are independent loads (one latency, not a chain).
          const int s_n = rt->shared_hi - rt->shared_lo;
          const uint8_t *blob = rt->blob[u < a.slots ? u : 0];
          const uint32_t mask_lo = rt->mask[u < a.slots ? u : 0];
          // A null blob = the host pool's expert (MoeCpuLink)
          if (shared ? j >= s_n : (u >= count || j >= a.tiles_i || !blob)) return;
          const RowMask<kWords> mask = slot_mask<kWords>(rt, u < a.slots ? u : 0, mask_lo);  // the wider shapes: rows 32 and up too
          auto pack = [&]<int kN>() SYCL_ESIMD_FUNCTION { return pack_rows<kN>(mask); };  // the slot's first kN rows
          // The body by the slot's row count (uniform per work-group); each packs only the entries it uses.
          // A routed slot with one block packs only that block's (tier's) entries. Every work-group of a
          // 32-row step used to build the 32-entry pack (a serial bit scan per item) to use 8 of them.
          const int c = shared ? MC : row_count(mask);
          if (!shared && c <= kR) {
            if constexpr (kRowTiers) {
              by_row_tier(c, [&]<int KR>() SYCL_ESIMD_FUNCTION { gate_up_group<kM, KS, A8, MC, 1, KR>(a, lid, u, j, blob, pack.template operator()<KR>()); });
            } else {
              gate_up_group<kM, KS, A8, MC, 1, kR>(a, lid, u, j, blob, pack.template operator()<kR>());
            }
            return;
          }
          if constexpr (kTwoBlockTier<MC>) {
            if (!shared && c <= 2 * kR) {
              gate_up_group<kM, KS, A8, MC, 2, kR>(a, lid, u, j, blob, pack.template operator()<2 * kR>());
              return;
            }
          }
          if constexpr (kWin > 1) {  // the wider shapes: the four-block body, once per 32-row window of the slot's rows
            if (!shared && c <= kHS * kR) {  // one window, outside the loop
              gate_up_group<kM, KS, A8, MC, kHS, kR>(a, lid, u, j, blob, pack.template operator()<kHS * kR>());
              return;
            }
            for (int w = 0; w * kHS * kR < c; ++w) {
              if (w > 0) esimd::barrier();  // item 0 has read the last window's sums: its SLM slots are free again
              const RowPack<kHS * kR> pk = shared ? row_run<kHS * kR>(w * kHS * kR) : pack_window<kHS * kR>(pack.template operator()<MC>(), w);
              gate_up_group<kM, KS, A8, MC, kHS, kR>(a, lid, u, j, blob, pk);
            }
          } else {
            const RowPack<kHS * kR> pk = shared ? all_rows<kHS * kR>() : pack.template operator()<kHS * kR>();
            if constexpr (kHS == 1) gate_up_group<kM, KS, A8, MC, 1, kR>(a, lid, u, j, blob, pk);
            else gate_up_group<kM, KS, A8, MC, kHS, kR>(a, lid, u, j, blob, pk);
          }
        };
        const int count = rt->count;
        if constexpr (OV) {
          for (int u = first + static_cast<int>(it.get_group(0)); u < count; u += kOverflowRows) {
            if (u >= first + kOverflowRows) esimd::barrier();  // item 0 has read the last slot's sums: SLM is free again
            slot(u, count);
          }
        } else {
          slot(slot_of_group(static_cast<int>(it.get_group(0)), a.slots), count);
        }
      });
}

// Gate_up on W4A8 with h's rotate + quantise in its epilogue. A work-group covers
// one 64-column group (4 tiles x gate|up x KS parts), so after the parts are summed the group's h is whole
// in SLM and kM items rotate (under rot) + quantise its rows straight into sc.hq / sc.hs (rot_quant.hpp:
// the bits of the separate launch). The routed slots write no bf16 h; the shared slot's tiles run exactly
// as in gate_up (bf16 h, its own scales). Per tile the sums are formed as in gate_up: the same bits.
template <int M, int KS, int MC>
class MoeGateUp8GK;
// MC: rows computed (1 for a 1-row step; the buffers keep the kM layout, rows >= MC untouched)
template <int kM, int KS, int MC = kM>
sycl::event gate_up8g(sycl::queue &q, const MoeShape &s, const bf16 *x_in, const MoeWeights &w, const MoeScratch &sc) {
  constexpr int kHS = kHalvesOf<MC>, kR = MC / kHS;  // 16 rows = two 8-row halves per item (gate_up); 32: four
  constexpr int kAcc = kR * kW, kT = kHalf / kW, kItems = kT * 2 * KS;  // 4 tiles per 64-group
  const int H = s.hidden, I = s.inter_local(), SI = s.shared_inter, slots = kM * s.topk;
  const int tps_max = SI / kW / s.cards;
  const int tiles_i = I / kW, tiles = std::max(tiles_i, tps_max), groups = (tiles + kT - 1) / kT;
  const int SW = s.shared_w(), w0 = s.shared_w0();  // shared tile jt is tile jt - w0 of the weights
  const int HW = std::max(s.inter, SI), G = H / kGroup, sgu_tiles = 2 * SW / kW, NH = I / kHalf;
  const MoeRoute *rt = sc.route;
  bf16 *hbuf = sc.h;
  int8_t *hq = sc.hq;
  float *hs = sc.hs;
  const bool rot = s.rot;
  const float clamp = s.act_clamp;
  const MoeBlobLayout lay = w.blob;
  const int8_t *sgu = static_cast<const int8_t *>(w.shared_gu.w);
  const float *sgu_scale = w.shared_gu.scale;
  const uint8_t *xq = reinterpret_cast<const uint8_t *>(sc.xq);
  const float *xs = sc.xs;
  return q.parallel_for<MoeGateUp8GK<kM, KS, MC>>(
      sycl::nd_range<1>(static_cast<size_t>(slots + 1) * groups * kItems, kItems), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
        constexpr uint32_t kHvAt = kItems * kHS * kAcc * sizeof(float);  // the group's h: [kT][kHS][kR][16] floats
        esimd::slm_init<kHvAt + kT * kHS * kAcc * sizeof(float)>();
        const int grp = static_cast<int>(it.get_group(0)), u = slot_of_group(grp / groups, slots), jg = grp % groups;
        const bf16 *x = x_in;
        const int lid = static_cast<int>(it.get_local_id(0)), tt = lid / (2 * KS), rem = lid % (2 * KS), proj = rem / KS, part = rem % KS;
        const int j = jg * kT + tt;
        const bool shared = u == slots;
        const int count = rt->count, s_lo = rt->shared_lo, s_hi = rt->shared_hi;
        const uint8_t *blob = rt->blob[u < slots ? u : 0];
        const RowPack<kHS * kR> pk = shared ? all_rows<kHS * kR>() : pack_rows<kHS * kR>(rt->mask[u < slots ? u : 0]);
        const uint32_t hm = pack_blocks<kR>(pk.n);  // The packed blocks to compute
        if (shared ? jg * kT >= s_hi - s_lo : (u >= count || jg * kT >= tiles_i || !blob)) return;  // uniform per work-group
        const bool active = shared ? j < s_hi - s_lo : j < tiles_i;  // the routed groups are always whole (I % 64 == 0)
        esimd::simd<float, kHS * kAcc> acc(0.f);  // [half][kR][16]
        if (active) {
          if (!shared) {
            const uint8_t *codes = blob + lay.gu_codes;
            const sycl::half *scales = reinterpret_cast<const sycl::half *>(blob + lay.gu_scales);
            const int nt = proj * tiles_i + j;
            for (int g = part * G / KS; g < (part + 1) * G / KS; ++g) {
              const auto raw = w4::load_block(codes + (static_cast<size_t>(g) * 2 * tiles_i + nt) * kW4BlockBytes);
              const esimd::simd<float, kW> scale = esimd::block_load<sycl::half, kW>(scales + static_cast<size_t>(g) * 2 * I + nt * kW);
              const auto b4 = raw;  // stored as s4 operands
#pragma unroll
              for (int hh = 0; hh < kHS; ++hh) {
                if (!((hm >> hh) & 1u)) continue;
                esimd::simd<uint8_t, kR * kGroup> ah;
#pragma unroll
                for (int r = 0; r < kR; ++r)
                  ah.template select<kGroup, 1>(r * kGroup) = esimd::block_load<uint8_t, kGroup>(xq + static_cast<size_t>(pk.row[hh * kR + r]) * H + g * kGroup);
                esimd::simd<int32_t, kAcc> gs = w4a8::dot_s8<kR, 4>(b4, ah);
                esimd::simd<float, kAcc> gf;
#pragma unroll
                for (int r = 0; r < kR; ++r) gf.template select<kW, 1>(r * kW) = esimd::simd<float, kW>(gs.template select<kW, 1>(r * kW)) * xs[pk.row[hh * kR + r] * G + g];
                esimd::simd<float, kAcc> a = acc.template select<kAcc, 1>(hh * kAcc);
                w4::apply_scale<kR>(a, gf, scale);
                acc.template select<kAcc, 1>(hh * kAcc) = a;
              }
            }
          } else {
            const int jt = s_lo + j - w0, nt = proj * (SW / kW) + jt, calls = H / kKCall;
#pragma unroll
            for (int hh = 0; hh < kHS; ++hh)
              acc.template select<kAcc, 1>(hh * kAcc) = i8_dot<kR>(sgu, sgu_tiles, nt, x + static_cast<size_t>(hh * kR) * H, H, part * calls / KS, (part + 1) * calls / KS);
            if (KS == 1) {
              const esimd::simd<float, kW> sc16 = esimd::block_load<float, kW>(sgu_scale + nt * kW);
#pragma unroll
              for (int r = 0; r < kHS * kR; ++r) acc.template select<kW, 1>(r * kW) *= sc16;
            }
          }
        }
#pragma unroll
        for (int hh = 0; hh < kHS; ++hh) {
          if (!((hm >> hh) & 1u)) continue;
          esimd::slm_block_store<float, kAcc>(static_cast<uint32_t>((lid * kHS + hh) * kAcc * sizeof(float)), acc.template select<kAcc, 1>(hh * kAcc));
        }
        esimd::barrier();
        if (rem == 0 && active) {  // one item per tile: gate_up's epilogue
#pragma unroll
          for (int hh = 0; hh < kHS; ++hh) {
            if (!((hm >> hh) & 1u)) continue;
            esimd::simd<float, kAcc> gs(0.f), us(0.f);
#pragma unroll
            for (int p = 0; p < KS; ++p) {
              gs += esimd::slm_block_load<float, kAcc>(static_cast<uint32_t>(((tt * 2 * KS + p) * kHS + hh) * kAcc * sizeof(float)));
              us += esimd::slm_block_load<float, kAcc>(static_cast<uint32_t>(((tt * 2 * KS + KS + p) * kHS + hh) * kAcc * sizeof(float)));
            }
            if (shared && KS > 1) {
              const int jt = s_lo + j - w0;
              const esimd::simd<float, kW> sg16 = esimd::block_load<float, kW>(sgu_scale + jt * kW);
              const esimd::simd<float, kW> su16 = esimd::block_load<float, kW>(sgu_scale + (SW / kW + jt) * kW);
#pragma unroll
              for (int r = 0; r < kR; ++r) {
                gs.template select<kW, 1>(r * kW) *= sg16;
                us.template select<kW, 1>(r * kW) *= su16;
              }
            }
            esimd::simd<float, kAcc> gb = esimd::simd<bf16, kAcc>(gs);
            esimd::simd<float, kAcc> ub = esimd::simd<bf16, kAcc>(us);
            act_clamp<kAcc>(gb, ub, clamp);
            esimd::simd<bf16, kAcc> hv = gb * sigmoid_v<kAcc>(gb) * ub;
            if (shared) {
              bf16 *hp = hbuf + (static_cast<size_t>(u) * kM + hh * kR) * HW + (s_lo + j) * kW;
#pragma unroll
              for (int r = 0; r < kR; ++r) {
                const esimd::simd<bf16, kW> row = hv.template select<kW, 1>(r * kW);
                row.copy_to(hp + static_cast<size_t>(r) * HW);
              }
            } else {
              esimd::slm_block_store<float, kAcc>(kHvAt + static_cast<uint32_t>((tt * kHS + hh) * kAcc * sizeof(float)), esimd::simd<float, kAcc>(hv));
            }
          }
        }
        if (shared) return;  // uniform per work-group
        esimd::barrier();
#pragma unroll
        for (int r = 0; r < MC; ++r) {  // one item per stored pack entry: the group's 64 h values of its row
          if (r % kItems != lid || r >= pk.n) continue;
          const int hh = r / kR, rr = r % kR;
          esimd::simd<float, kHalf> v;
#pragma unroll
          for (int t4 = 0; t4 < kT; ++t4)
            v.template select<kW, 1>(t4 * kW) = esimd::slm_block_load<float, kW>(kHvAt + static_cast<uint32_t>(((t4 * kHS + hh) * kAcc + rr * kW) * sizeof(float)));
          if (rot) rot_block<kHalf>(v);
          float sv;
          const esimd::simd<int8_t, kHalf> qb = quant_block<kHalf>(v, sv);
          const size_t row = static_cast<size_t>(u) * kM + pk.row[r];
          esimd::block_store<int8_t, kHalf>(hq + row * HW + jg * kHalf, qb);
          hs[row * NH + jg] = sv;
        }
      });
}

// ---- launch 4: down -> partial ------------------------------------------------------------------
// A8: the routed slots' h as int8 (sc.hq, laid out as h; one scale per (slot row, 64-k half)
// in sc.hs); tp only (checked by moe_decode). The shared slot keeps its bf16 h.
// PK: the tp blob's down piece (kHalf; kQuarter at TP4's 160 columns per card, moe_tp_piece). A8 runs on halves only.
// TW: output tiles per item of a routed slot with one packed block. TW = 2 (tp pieces, one k part):
// the work-group of an even tile computes its tile and the next one, the odd tile's work-group returns at once. A
// quarter piece is 256 bytes and a tile's five pieces lie 40 KB apart, so an item per tile streamed five 256-byte
// loads; two tiles' pieces are adjacent, so the pair reads 512 bytes per load and the slot's h rows once for both.
// Each tile's sums are formed exactly as before (the same pieces in the same order): the same bits. Micro on recorded
// routes (down per layer, us): 8 / 16 / 32 rows 29.95 / 49.13 / 85.67 -> 28.62 / 44.42 / 76.76; 1 row 5.73 -> 6.04
// so the caller picks it by the step's rows (kDownPairMinRows). Four tiles per item: 32 rows 75.7, 16 rows 45.6, 1 row
// 9.5: no better than two. With tile pairs an item's work-group is 16 items (16 tiles): ~260 empty slots a layer at 64
// rows were 41,600 one-item work-groups (micro: -2.3..-3.8 us a layer with 16-item groups); each item's tile is its own.
// OV: the overflow launch (gate_up).
template <int kM, int KS, bool A8, bool FH = false, int MC = kM, int PK = kHalf, int TW = 1, bool OV = false>
sycl::event down(sycl::queue &q, const MoeShape &s, const MoeWeights &w, const MoeScratch &sc, int live = -1, int first = 0) {  // live, first: as gate_up
  static_assert(PK == kHalf || !A8, "W4A8 down runs on 64-k half blocks");
  static_assert(TW == 1 || (TW == 2 && !A8 && KS == 1), "tile pairs: bf16 h, one k part");
  if (TW > 1 && (!s.tp || (s.hidden / kW) % 16 != 0))
    throw std::invalid_argument("moe down: tile pairs need the tp piece layout and a tile count that 16-tile work-groups divide");
  constexpr int kHS = kHalvesOf<MC>, kR = kBlockRows<MC>, kWin = kWindowsOf<MC>;  // 16 rows = two 8-row halves per item (gate_up); 32: four
  constexpr int kWords = kMaskWordsOf<MC>;
  constexpr int kAcc = kR * kW;
  const int H = s.hidden, I = s.inter_local(), SI = s.shared_inter, slots = kM * s.topk, topk = s.topk;
  const int tiles = H / kW, HW = std::max(s.inter, SI), G = I / kGroup, NH = I / kHalf;
  static_assert(!A8 || !kRankedScratch<kM>, "W4A8 down reads the [slot][row] h");
  const int w0 = s.shared_w0();  // the shared weights' first 16-column call
  const bool tp = s.tp;
  const int hg0 = s.card * NH;  // tp: this card's first global half block (A8)
  const int NP = I / PK, PG = kGroup / PK, pg0 = s.card * NP;  // tp: pieces per card, per 128-k group, this card's first
  const MoeRoute *rt = sc.route;
  const bf16 *hbuf = sc.h;
  float *part = sc.partial;
  const MoeBlobLayout lay = w.blob;
  const int8_t *sdn = static_cast<const int8_t *>(w.shared_down.w);
  const float *sdn_scale = w.shared_down.scale;
  const int sdn_calls = w.shared_down.k / kKCall;
  const bool round_y = s.down_bf16;
  const uint8_t *hq = reinterpret_cast<const uint8_t *>(sc.hq);
  const float *hs = sc.hs;
  const bool rot = s.rot;
  const int nl = live < 0 || live > slots ? slots : live;
  constexpr int kGroupTiles = TW > 1 ? 16 : 1;  // tiles (items) per work-group; with k parts (KS > 1) an item per part
  static_assert(kGroupTiles == 1 || KS == 1, "down: tile work-groups with one k part only");
  const size_t slot_rows = OV ? static_cast<size_t>(kOverflowRows) : static_cast<size_t>(nl + 1);
  return q.parallel_for<MoeDownK<kM, KS, A8, FH, MC, PK, TW, OV>>(
      sycl::nd_range<2>({slot_rows, static_cast<size_t>(tiles) * KS}, {1, static_cast<size_t>(kGroupTiles > 1 ? kGroupTiles : KS)}),
      [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
        if constexpr (KS > 1) esimd::slm_init<KS * kHS * kAcc * sizeof(float)>();
        // a grid of (slot, tile): the ids come from the launch, not from a division by the tile count in every item
        const int t = kGroupTiles > 1 ? static_cast<int>(it.get_group(1)) * kGroupTiles + static_cast<int>(it.get_local_id(1)) : static_cast<int>(it.get_group(1));
        const int pt = kGroupTiles > 1 ? 0 : static_cast<int>(it.get_local_id(1));
        const int count = rt->count;
        // Slot u's item body (with k parts: every exit uniform per work-group, as its barrier needs)
        auto slot = [&](int u) SYCL_ESIMD_FUNCTION {
        const bool shared = u == slots;
        const uint8_t *blob = rt->blob[u < slots ? u : 0];
        const RowMask<kWords> mask = slot_mask<kWords>(rt, u < slots ? u : 0, rt->mask[u < slots ? u : 0]);  // the wider shapes: rows 32 and up too
        auto pack = [&]<int kN>() SYCL_ESIMD_FUNCTION { return pack_rows<kN>(mask); };  // the slot's first kN rows
        const int c = shared ? MC : row_count(mask);  // the slot's rows
        const bool one_block = !shared && c <= kR;  // uniform per work-group
        if constexpr (TW > 1) {  // a one-block routed slot's odd tile belongs to its even neighbour's work-group (below)
          if (one_block && t % TW != 0) return;
        }
        if (!shared && (u >= count || !blob)) return;  // Null = the host pool's expert
        if constexpr (TW > 1) {
          if (one_block) {  // a routed slot with one block, at its pair's first tile; KR rows: its row tier
            auto pair = [&]<int KR>() SYCL_ESIMD_FUNCTION {
              constexpr int kAccR = KR * kW;
              const RowPack<KR> pk = entries_of<kM>(pack.template operator()<KR>(), rt, u, slots, topk);  // h / partial entries
              constexpr int kPB = kPieceBytes<PK>;
              const bf16 *hp = hbuf + static_cast<size_t>(entry_base<kM>(u)) * HW;
              const uint8_t *codes = blob + lay.dn_codes;
              const sycl::half *scales = reinterpret_cast<const sycl::half *>(blob + lay.dn_scales);
              esimd::simd<float, TW * kAccR> acc(0.f);  // [tile][KR][16]
              for (int g = 0; g < NP; ++g) {
                esimd::simd<uint8_t, TW * kPB> raw = wload<TW * kPB>(codes + (static_cast<size_t>(g) * tiles + t) * kPB);
                const int row = (pg0 + g) / PG - pg0 / PG;  // the piece's 128-k group, from this card's first
                esimd::simd<float, TW * kW> scale = esimd::block_load<sycl::half, TW * kW>(scales + static_cast<size_t>(row) * H + t * kW);
                const esimd::simd<bf16, KR * PK> a = a_piece<KR, PK>(hp, HW, g * PK, pk);
#pragma unroll
                for (int tt = 0; tt < TW; ++tt) {
                  esimd::simd<float, kAccR> at = acc.template select<kAccR, 1>(tt * kAccR);
                  const esimd::simd<uint8_t, kPB> piece = raw.template select<kPB, 1>(tt * kPB);
                  const esimd::simd<float, kW> piece_scale = scale.template select<kW, 1>(tt * kW);
                  w4::apply_scale<KR>(at, piece_dot<KR, PK>(piece, a), piece_scale);
                  acc.template select<kAccR, 1>(tt * kAccR) = at;
                }
              }
              if (round_y) acc = esimd::simd<bf16, TW * kAccR>(acc);  // y_e in bf16 (MoeShape:down_bf16)
#pragma unroll
              for (int tt = 0; tt < TW; ++tt) {
                float *pp = part + static_cast<size_t>(entry_base<kM>(u)) * H + (t + tt) * kW;
#pragma unroll
                for (int r = 0; r < KR; ++r) {
                  if (r >= pk.n) continue;  // the stored pack entries only
                  const esimd::simd<float, kW> out = acc.template select<kW, 1>((tt * KR + r) * kW);
                  out.copy_to(pp + static_cast<size_t>(pk.row[r]) * H);
                }
              }
            };
            if constexpr (kR == kRowTierMax) by_row_tier(c, pair);
            else pair.template operator()<kR>();
            return;
          }
        }
        // The group's body for NB computed blocks (as gate_up_group: the shape's every block, or one). A lambda in the
        // kernel: as a function over an operand struct (gate_up's form) the 1-item down groups ran +0.4 us each (micro).
        auto group = [&]<int NB, int kN>(const RowPack<kN> &pk) SYCL_ESIMD_FUNCTION {
        const uint32_t hm = pack_blocks<kR>(pk.n);  // The packed blocks to compute
        const RowPack<kN> ek = entries_of<kM>(pk, rt, u, slots, topk);  // pk's rows as row entries (ranked: the rows' entries)
        const bf16 *hp = hbuf + static_cast<size_t>(entry_base<kM>(u)) * HW;
        esimd::simd<float, NB * kAcc> acc(0.f);  // [half][kR][16]
        if (!shared) {
          const uint8_t *codes = blob + lay.dn_codes;
          const sycl::half *scales = reinterpret_cast<const sycl::half *>(blob + lay.dn_scales);
          if constexpr (A8) {  // tp: 64-k half blocks, h as int8 per (slot row, half)
            const uint8_t *hqp = hq + static_cast<size_t>(u) * kM * HW;
            const float *hsp = hs + static_cast<size_t>(u) * kM * NH;
            for (int g = pt * NH / KS; g < (pt + 1) * NH / KS; ++g) {
              const esimd::simd<uint8_t, kHalfBytes> raw = esimd::block_load<uint8_t, kHalfBytes>(codes + (static_cast<size_t>(g) * tiles + t) * kHalfBytes);
              const int row = (hg0 + g) / 2 - hg0 / 2;
              const esimd::simd<float, kW> scale = esimd::block_load<sycl::half, kW>(scales + static_cast<size_t>(row) * H + t * kW);
              const auto b2 = w4a8::to_s4<2>(raw);
#pragma unroll
              for (int hh = 0; hh < NB; ++hh) {
                if (!((hm >> hh) & 1u)) continue;
                esimd::simd<uint8_t, kR * kHalf> ah;
                esimd::simd<float, kR> sa;
                if constexpr (FH) {  // h's rotate + quantise here, on the bf16 h (rot_quant.hpp: the launch's bits)
#pragma unroll
                  for (int r = 0; r < kR; ++r) {
                    esimd::simd<float, kHalf> v = esimd::block_load<bf16, kHalf>(hp + static_cast<size_t>(pk.row[hh * kR + r]) * HW + g * kHalf);
                    if (rot) rot_block<kHalf>(v);
                    float sv;
                    esimd::simd<int8_t, kHalf> qb = quant_block<kHalf>(v, sv);
                    ah.template select<kHalf, 1>(r * kHalf) = qb.template bit_cast_view<uint8_t>();
                    sa[r] = sv;
                  }
                } else {
#pragma unroll
                  for (int r = 0; r < kR; ++r) {
                    ah.template select<kHalf, 1>(r * kHalf) = esimd::block_load<uint8_t, kHalf>(hqp + static_cast<size_t>(pk.row[hh * kR + r]) * HW + g * kHalf);
                    sa[r] = hsp[pk.row[hh * kR + r] * NH + g];
                  }
                }
                esimd::simd<int32_t, kAcc> gs = w4a8::dot_s8<kR, 2>(b2, ah);
                esimd::simd<float, kAcc> gf;
#pragma unroll
                for (int r = 0; r < kR; ++r) gf.template select<kW, 1>(r * kW) = esimd::simd<float, kW>(gs.template select<kW, 1>(r * kW)) * static_cast<float>(sa[r]);
                esimd::simd<float, kAcc> a = acc.template select<kAcc, 1>(hh * kAcc);
                w4::apply_scale<kR>(a, gf, scale);
                acc.template select<kAcc, 1>(hh * kAcc) = a;
              }
            }
          } else if (tp) {  // PK-k pieces (moe_tp_layout), each with its group's scale row
            constexpr int kPB = kPieceBytes<PK>;
            for (int g = pt * NP / KS; g < (pt + 1) * NP / KS; ++g) {
              const esimd::simd<uint8_t, kPB> raw = wload<kPB>(codes + (static_cast<size_t>(g) * tiles + t) * kPB);
              const int row = (pg0 + g) / PG - pg0 / PG;  // the piece's 128-k group, from this card's first
              const esimd::simd<float, kW> scale = esimd::block_load<sycl::half, kW>(scales + static_cast<size_t>(row) * H + t * kW);
              if constexpr (NB == 1) {
                w4::apply_scale<kR>(acc, piece_dot<kR, PK>(raw, a_piece<kR, PK>(hp, HW, g * PK, ek)), scale);
              } else {  // Each call's B once for every block
                esimd::simd<float, NB * kAcc> gsum(0.f);
                dot_calls<kR, NB, PK / kKCall>(gsum, b_calls<PK / kKCall>(raw, 0), hp, HW, g * PK, hm, ek);
#pragma unroll
                for (int hh = 0; hh < NB; ++hh) {
                  if (!((hm >> hh) & 1u)) continue;
                  esimd::simd<float, kAcc> a = acc.template select<kAcc, 1>(hh * kAcc);
                  w4::apply_scale<kR>(a, gsum.template select<kAcc, 1>(hh * kAcc), scale);
                  acc.template select<kAcc, 1>(hh * kAcc) = a;
                }
              }
            }
          } else {
            for (int g = pt * G / KS; g < (pt + 1) * G / KS; ++g) {
              const auto raw = wload_block(codes + (static_cast<size_t>(g) * tiles + t) * kW4BlockBytes);
              const esimd::simd<float, kW> scale = esimd::block_load<sycl::half, kW>(scales + static_cast<size_t>(g) * H + t * kW);
              if constexpr (NB == 1) {
                w4::apply_scale<kR>(acc, w4::group_dot<kR>(raw, a_group<kR>(hp, HW, g * kGroup, ek)), scale);
              } else {  // Each call's B once for every block
                esimd::simd<float, NB * kAcc> gsum(0.f);
#pragma unroll
                for (int kk = 0; kk < 2; ++kk) dot_calls<kR, NB, 4>(gsum, b_calls<4>(raw, kk * 4), hp, HW, g * kGroup + kk * 4 * kKCall, hm, ek);
#pragma unroll
                for (int hh = 0; hh < NB; ++hh) {
                  if (!((hm >> hh) & 1u)) continue;
                  esimd::simd<float, kAcc> a = acc.template select<kAcc, 1>(hh * kAcc);
                  w4::apply_scale<kR>(a, gsum.template select<kAcc, 1>(hh * kAcc), scale);
                  acc.template select<kAcc, 1>(hh * kAcc) = a;
                }
              }
            }
          }
        } else {
          // k calls (16 shared columns each): call ci of the weights reads h columns (w0 + ci) x 16
          const int s_lo = rt->shared_lo - w0, n_sh = rt->shared_hi - rt->shared_lo;
          const int pitch = shared_entry_pitch<kM>(topk) * HW;  // from one row's h to the next
#pragma unroll
          for (int hh = 0; hh < NB; ++hh)
            acc.template select<kAcc, 1>(hh * kAcc) = i8_dot<kR>(sdn, tiles, t, hp + static_cast<size_t>(block_row0<MC>(ek, hh)) * HW + w0 * kKCall, pitch, s_lo + pt * n_sh / KS,
                                                                 s_lo + (pt + 1) * n_sh / KS, sdn_calls);
        }
        if constexpr (KS > 1) {
#pragma unroll
          for (int hh = 0; hh < NB; ++hh) {
            if (!((hm >> hh) & 1u)) continue;
            esimd::slm_block_store<float, kAcc>(static_cast<uint32_t>((pt * NB + hh) * kAcc * sizeof(float)), acc.template select<kAcc, 1>(hh * kAcc));
          }
          esimd::barrier();
          if (pt != 0) return;
#pragma unroll
          for (int hh = 0; hh < NB; ++hh) {
            if (!((hm >> hh) & 1u)) continue;
            esimd::simd<float, kAcc> a(0.f);
#pragma unroll
            for (int p2 = 0; p2 < KS; ++p2) a += esimd::slm_block_load<float, kAcc>(static_cast<uint32_t>((p2 * NB + hh) * kAcc * sizeof(float)));
            acc.template select<kAcc, 1>(hh * kAcc) = a;
          }
        }
        if (shared) {
          const esimd::simd<float, kW> sc16 = esimd::block_load<float, kW>(sdn_scale + t * kW);
#pragma unroll
          for (int r = 0; r < NB * kR; ++r) acc.template select<kW, 1>(r * kW) *= sc16;
        } else if (round_y) {
          acc = esimd::simd<bf16, NB * kAcc>(acc);  // y_e in bf16 (MoeShape:down_bf16)
        }
        float *pp = part + static_cast<size_t>(entry_base<kM>(u)) * H + t * kW;
#pragma unroll
        for (int r = 0; r < NB * kR; ++r) {
          if (r >= pk.n) continue;  // The stored pack entries only (a block's tail repeats a row)
          const esimd::simd<float, kW> row = acc.template select<kW, 1>(r * kW);
          row.copy_to(pp + static_cast<size_t>(ek.row[r]) * H);
        }
        };
        // The body by the slot's row count, as gate_up.
        if (one_block) {  // Only the block's kR entries are packed
          group.template operator()<1>(pack.template operator()<kR>());
          return;
        }
        if constexpr (kTwoBlockTier<MC>) {
          if (!shared && c <= 2 * kR) {
            group.template operator()<2>(pack.template operator()<2 * kR>());
            return;
          }
        }
        if constexpr (kWin > 1) {  // , the wider shapes: the four-block body per 32-row window (a 17-32-row
                                   // slot's one window stays in the loop: its own call read +0.4 us per layer here)
          for (int w = 0; w * kHS * kR < c; ++w) {
            if constexpr (KS > 1) {
              if (w > 0) esimd::barrier();  // item 0 has read the last window's sums: its SLM slots are free again
            }
            const RowPack<kHS * kR> pk = shared                ? row_run<kHS * kR>(w * kHS * kR)
                                         : c <= kHS * kR       ? pack.template operator()<kHS * kR>()
                                                               : pack_window<kHS * kR>(pack.template operator()<MC>(), w);
            group.template operator()<kHS>(pk);
          }
        } else {
          const RowPack<kHS * kR> pk = shared ? all_rows<kHS * kR>() : pack.template operator()<kHS * kR>();
          if constexpr (kHS == 1) group.template operator()<1>(pk);
          else group.template operator()<kHS>(pk);
        }
        };
        if constexpr (OV) {
          for (int u = first + static_cast<int>(it.get_group(0)); u < count; u += kOverflowRows) {
            if constexpr (KS > 1) {
              if (u >= first + kOverflowRows) esimd::barrier();  // item 0 has read the last slot's sums: SLM is free again
            }
            slot(u);
          }
        } else {
          slot(slot_of_group(static_cast<int>(it.get_group(0)), slots));
        }
      });
}

// ---- the CPU path's wait launch ----------------------------------------------------------------------
// One work-group per pool expert (kMoeCpuMax groups; the ones past rt->cpu_n return). Item 0 polls the mailbox's done
// word with uncached loads (the only load that sees the host's store inside a recorded graph), bounded by
// cpu.wait_cycles; then the group copies the pool's y rows of its expert into the step's partial (uncached loads of
// host memory), so the combine runs unchanged. On a timeout the group computes the expert itself (gate_up into SLM, then
// down, the GPU path's tiles without its k split), clears the device's on word (state[1]: the next layers keep their
// cold experts) and raises the mailbox's timeouts word for the host.
template <int M>
class MoeCpuWaitK;
constexpr int kWaitItems = 16;
constexpr int kWaitHMax = 1024;  // inter_local columns the fallback's SLM h holds (MoeCpuLink::no_fallback: no limit)
template <int kM>
sycl::event cpu_wait(sycl::queue &q, const MoeShape &s, const bf16 *x, const MoeWeights &w, const MoeScratch &sc, MoeCpuLink cpu) {
  static_assert(!kRankedScratch<kM>, "the CPU path writes the [slot][row] partial");
  const int H = s.hidden, Ic = s.inter_local(), tic = Ic / kW, tiles = H / kW, NH = Ic / kHalf, G = H / kGroup, hg0 = s.card * NH;
  const MoeRoute *rt = sc.route;
  float *part = sc.partial;
  const MoeBlobLayout lay = w.blob;
  const float clamp = s.act_clamp;
  return q.parallel_for<MoeCpuWaitK<kM>>(
      sycl::nd_range<1>(static_cast<size_t>(kMoeCpuMax) * kWaitItems, kWaitItems), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
        constexpr uint32_t kHAt = 64;  // SLM: [0] the poll's verdict, [64...) h [kM][kWaitHMax] bf16
        esimd::slm_init<kHAt + kM * kWaitHMax * 2>();
        const int i = static_cast<int>(it.get_group(0)), tid = static_cast<int>(it.get_local_id(0));
        if (i >= rt->cpu_n) return;  // uniform per work-group
        const uint32_t req = rt->cpu_req;
        const int u = rt->cpu_slot[i];
        const uint32_t mk = rt->cpu_mask[i];  // The pool's rows (the card wrote the others)
        constexpr auto uc64 = esimd::properties{esimd::cache_hint_L1<esimd::cache_hint::uncached>, esimd::cache_hint_L2<esimd::cache_hint::uncached>,
                                                esimd::alignment<64>};
        constexpr auto uc256 = esimd::properties{esimd::cache_hint_L1<esimd::cache_hint::uncached>, esimd::cache_hint_L2<esimd::cache_hint::uncached>,
                                                 esimd::alignment<256>};
        if (tid == 0) {
          const uint32_t *dp = &cpu.mail->done;
          esimd::simd<uint32_t, 16> d = esimd::block_load<uint32_t, 16>(dp, uc64);
          bool ok = d[0] == req;
          if (!ok) {
            const uint64_t t0 = esimd::rdtsc();
            while (!ok) {
              esimd::fence<esimd::memory_kind::global, esimd::fence_flush_op::none, esimd::fence_scope::system>();
              d = esimd::block_load<uint32_t, 16>(dp, uc64);
              ok = d[0] == req;
              if (!ok && esimd::rdtsc() - t0 > cpu.wait_cycles) break;
            }
          }
          esimd::slm_block_store<uint32_t, 4>(0, esimd::simd<uint32_t, 4>(ok ? 1u : 0u));
          if (!ok) {
            if (!cpu.no_fallback) cpu.state[1] = 0u;  // the next layers keep their cold experts on the card
            esimd::block_store<uint32_t, 16>(&cpu.mail->timeouts, esimd::simd<uint32_t, 16>(1u), uc64);
          }
        }
        esimd::barrier();
        const bool ok = esimd::slm_block_load<uint32_t, 4>(0)[0] != 0u;
        if (!ok && cpu.no_fallback) return;
        float *pp = part + static_cast<size_t>(u) * kM * H;
        if (ok) {  // the pool's y rows -> the partial
#pragma unroll
          for (int r = 0; r < kM; ++r) {
            if (!((mk >> r) & 1u)) continue;
            const float *yr = cpu.y + (static_cast<size_t>(i) * kMoeCpuRows + r) * H;
            for (int c = tid * 64; c < H; c += kWaitItems * 64) {
              const esimd::simd<float, 64> v = esimd::block_load<float, 64>(yr + c, uc256);
              v.copy_to(pp + static_cast<size_t>(r) * H + c);
            }
          }
          return;
        }
        // timed out: this expert on the card
        const uint8_t *blob = rt->cpu_blob[i];
        const sycl::half *gsc = reinterpret_cast<const sycl::half *>(blob + lay.gu_scales);
        // The 16-row shape in two passes of 8 rows (kR: the 8-row body's bits)
        constexpr int kR = kM > 8 ? 8 : kM;
        for (int j = tid; j < tic; j += kWaitItems)
          for (int rb = 0; rb < kM; rb += kR) {
            esimd::simd<float, kR * kW> ag(0.f), au(0.f);
            for (int g = 0; g < G; ++g) {
              const auto a = a_group<kR>(x + static_cast<size_t>(rb) * H, H, g * kGroup);
              const auto rg = w4::load_block(blob + lay.gu_codes + (static_cast<size_t>(g) * 2 * tic + j) * kW4BlockBytes);
              const auto ru = w4::load_block(blob + lay.gu_codes + (static_cast<size_t>(g) * 2 * tic + tic + j) * kW4BlockBytes);
              const esimd::simd<float, kW> sg = esimd::block_load<sycl::half, kW>(gsc + static_cast<size_t>(g) * 2 * Ic + j * kW);
              const esimd::simd<float, kW> su = esimd::block_load<sycl::half, kW>(gsc + static_cast<size_t>(g) * 2 * Ic + Ic + j * kW);
              w4::apply_scale<kR>(ag, w4::s4_group_dot<kR>(rg, a), sg);
              w4::apply_scale<kR>(au, w4::s4_group_dot<kR>(ru, a), su);
            }
            esimd::simd<float, kR * kW> gb = esimd::simd<bf16, kR * kW>(ag);
            esimd::simd<float, kR * kW> ub = esimd::simd<bf16, kR * kW>(au);
            act_clamp<kR * kW>(gb, ub, clamp);
            esimd::simd<bf16, kR * kW> hv = gb * sigmoid_v<kR * kW>(gb) * ub;
#pragma unroll
            for (int r = 0; r < kR; ++r) {
              const esimd::simd<bf16, kW> hr = hv.template select<kW, 1>(r * kW);
              esimd::slm_block_store<bf16, kW>(kHAt + static_cast<uint32_t>(((rb + r) * kWaitHMax + j * kW) * 2), hr);
            }
          }
        esimd::barrier();
        const sycl::half *dsc = reinterpret_cast<const sycl::half *>(blob + lay.dn_scales);
        for (int t = tid; t < tiles; t += kWaitItems)
          for (int rb = 0; rb < kM; rb += kR) {
            esimd::simd<float, kR * kW> acc(0.f);
            for (int g = 0; g < NH; ++g) {
              const esimd::simd<uint8_t, kHalfBytes> raw = esimd::block_load<uint8_t, kHalfBytes>(blob + lay.dn_codes + (static_cast<size_t>(g) * tiles + t) * kHalfBytes);
              esimd::simd<bf16, kR * kHalf> a;
#pragma unroll
              for (int r = 0; r < kR; ++r)
                a.template select<kHalf, 1>(r * kHalf) = esimd::slm_block_load<bf16, kHalf>(kHAt + static_cast<uint32_t>(((rb + r) * kWaitHMax + g * kHalf) * 2));
              const int row = (hg0 + g) / 2 - hg0 / 2;
              const esimd::simd<float, kW> sc16 = esimd::block_load<sycl::half, kW>(dsc + static_cast<size_t>(row) * H + t * kW);
              w4::apply_scale<kR>(acc, piece_dot<kR>(raw, a), sc16);
            }
#pragma unroll
            for (int r = 0; r < kR; ++r) {
              if (!((mk >> (rb + r)) & 1u)) continue;  // Rows the card computed keep its bits
              const esimd::simd<float, kW> rowv = acc.template select<kW, 1>(r * kW);
              rowv.copy_to(pp + static_cast<size_t>(rb + r) * H + t * kW);
            }
          }
      });
}

// ---- the CPU path's join inside the combine (XEN_MOE_CPU_JOIN) ----------------------------------------
// cpu_wait's poll, for one combine item: uncached loads of the mailbox's done word until it holds the step's request
// number, a system fence before each further load, bounded by `cycles`. false: timed out, and the mailbox's timeouts
// word is raised for the host (the item then sums the partial's stale rows, as the no-fallback wait launch leaves them,
// and still completes its wire).
inline bool cpu_join_wait(MoeCpuMail *m, uint32_t req, uint64_t cycles) SYCL_ESIMD_FUNCTION {
  constexpr auto uc64 = esimd::properties{esimd::cache_hint_L1<esimd::cache_hint::uncached>, esimd::cache_hint_L2<esimd::cache_hint::uncached>,
                                          esimd::alignment<64>};
  const uint32_t *dp = &m->done;
  esimd::simd<uint32_t, 16> d = esimd::block_load<uint32_t, 16>(dp, uc64);
  bool ok = d[0] == req;
  if (!ok) {
    const uint64_t t0 = esimd::rdtsc();
    while (!ok) {
      esimd::fence<esimd::memory_kind::global, esimd::fence_flush_op::none, esimd::fence_scope::system>();
      d = esimd::block_load<uint32_t, 16>(dp, uc64);
      ok = d[0] == req;
      if (!ok && esimd::rdtsc() - t0 > cycles) break;
    }
  }
  if (!ok) esimd::block_store<uint32_t, 16>(&m->timeouts, esimd::simd<uint32_t, 16>(1u), uc64);
  return ok;
}
// N columns of one row of the pool's y (host memory): cpu_wait's uncached loads of 64 columns.
template <int N>
inline esimd::simd<float, N> cpu_join_row(const float *p) SYCL_ESIMD_FUNCTION {
  constexpr auto uc256 = esimd::properties{esimd::cache_hint_L1<esimd::cache_hint::uncached>, esimd::cache_hint_L2<esimd::cache_hint::uncached>,
                                           esimd::alignment<256>};
  esimd::simd<float, N> v;
#pragma unroll
  for (int k = 0; k < N; k += 64) v.template select<64, 1>(k) = esimd::block_load<float, 64>(p + k, uc256);
  return v;
}

// Wide IQ decode assigns every row of a cold slot to the pool. The slot's
// own upper mask is therefore also the CPU upper mask. A profiling or
// deferred combine needs these rows in ranked scratch. IQ handles cannot
// run the device fallback, so only the poll result needs SLM.
sycl::event cpu_wait_wide(sycl::queue &q, const MoeShape &s, const MoeScratch &sc, MoeCpuLink cpu) {
  const int H = s.hidden, topk = s.topk;
  const MoeRoute *rt = sc.route;
  float *part = sc.partial;
  return q.parallel_for<MoeCpuWaitK<kStepRows64>>(
      sycl::nd_range<1>(static_cast<size_t>(kMoeCpuMax) * kWaitItems, kWaitItems), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
        esimd::slm_init<64>();
        const int i = static_cast<int>(it.get_group(0)), tid = static_cast<int>(it.get_local_id(0));
        if (i >= rt->cpu_n) return;
        if (tid == 0) {
          const bool ok = cpu_join_wait(cpu.mail, rt->cpu_req, cpu.wait_cycles);
          esimd::slm_block_store<uint32_t, 4>(0, esimd::simd<uint32_t, 4>(ok ? 1u : 0u));
        }
        esimd::barrier();
        if (esimd::slm_block_load<uint32_t, 4>(0)[0] == 0u) return;
        const int u = rt->cpu_slot[i];
        for (int w = 0; w < kMaskWordsOf<kStepRows64>; ++w) {
          uint32_t bits = w ? rt->mask_hi[0][u] : rt->cpu_mask[i];
          for (; bits; bits &= bits - 1) {
            const int r = w * kMoeMaskBits + __builtin_ctz(bits);
            const int entry = ranked_entry(r, listed_rank(rt, u, r), topk);
            const float *yr = cpu.y + (static_cast<size_t>(i) * kMoeCpuRows + r) * H;
            for (int c = tid * 64; c < H; c += kWaitItems * 64) {
              const esimd::simd<float, 64> v = cpu_join_row<64>(yr + c);
              v.copy_to(part + static_cast<size_t>(entry) * H + c);
            }
          }
        }
      });
}

// ---- launch 5: combine (+ all-reduce) -----------------------------------------------------------
// A combine item's sum: columns [c0, c0 + COLS) of row r's weighted partials, the shared slot's last.
// The row's own slots (the route's list: ascending slot), its partials kBatch at a time: the batch loads go
// out before the accumulation, a short tail carries zero weight, so the sum is still in
// ascending slot order over the slots weighing the row (every slot of the step read, the others weighed 0 and
// skipped): the same terms in the same order, so the same bits).
// A joined item loads hot slots and reduces the hot prefix before polling.
// A row with no pool slots can enter the wire immediately. Moving the rest
// of a mixed row across its first cold slot would reassociate the sum.
template <int kM, int COLS, bool kJoin = false>
inline esimd::simd<float, COLS> combine_terms(const MoeRoute *rt, const float *part, int r, int c0, int H, int topk) SYCL_ESIMD_FUNCTION {
#pragma clang fp reassociate(off)
  constexpr int kBatch = COLS <= 64 ? 8 : 4;
  const int slots = kM * topk;
  const int n = rt->row_n[r];
  const int16_t *rs = &rt->row_slot[r][0];
  const float *wrow = &rt->weight[r][0];
  [[maybe_unused]] const float *jy = nullptr;
  [[maybe_unused]] bool polled = false;
  esimd::simd<float, COLS> acc(0.f);
  // the row's j-th listed term (slot u): [slot][row] at the launch's shape, or the ranked entry j (no list load)
  const float *pr = part + (kRankedScratch<kM> ? 0 : static_cast<size_t>(r) * H) + c0;
  auto term = [&](int j, int u) SYCL_ESIMD_FUNCTION {
    if constexpr (kRankedScratch<kM>) return pr + static_cast<size_t>(ranked_entry(r, j, topk)) * H;
    else return pr + static_cast<size_t>(u) * kM * H;
  };
  for (int k0 = 0; k0 < n; k0 += kBatch) {
    esimd::simd<float, COLS> pv[kBatch];
    float wv[kBatch];
    [[maybe_unused]] int pool[kBatch], first = kBatch;
#pragma unroll
    for (int j = 0; j < kBatch; ++j) {
      const int jj = k0 + j < n ? k0 + j : n - 1;
      const int u = rs[jj];
      if constexpr (kJoin) {
        const int ci = rt->join.mail && k0 + j < n ? rt->join.at[u] : -1;
        // Wide decode accepts only IQ with min_rows == min_cold == 1.
        // Each cold slot belongs wholly to the pool, including rows 32..63.
        if constexpr (kRankedScratch<kM>) pool[j] = ci;
        else pool[j] = ci >= 0 && ((rt->cpu_mask[ci] >> r) & 1u) ? ci : -1;
        if (pool[j] >= 0) {
          if (j < first) first = j;
        } else if (k0 + j < n) pv[j] = esimd::block_load<float, COLS>(term(jj, u));
      } else {
        pv[j] = esimd::block_load<float, COLS>(term(jj, u));
      }
      wv[j] = k0 + j < n ? wrow[u] : 0.f;
    }
    int start = 0;
    if constexpr (kJoin) {
      if (first < kBatch) {
#pragma unroll
        for (int j = 0; j < kBatch; ++j)
          if (j < first && wv[j] != 0.f) acc = pv[j] * wv[j] + acc;
        start = first;
        if (!polled) {
          if (cpu_join_wait(rt->join.mail, rt->cpu_req, rt->join.wait_cycles)) jy = rt->join.y;
          polled = true;
        }
#pragma unroll
        for (int j = 0; j < kBatch; ++j) {
          if (pool[j] < 0) continue;
          if (jy) pv[j] = cpu_join_row<COLS>(jy + (static_cast<size_t>(pool[j]) * kMoeCpuRows + r) * H + c0);
          else pv[j] = esimd::block_load<float, COLS>(term(k0 + j, rs[k0 + j]));  // timeout flagged for the host
        }
      }
    }
#pragma unroll
    for (int j = 0; j < kBatch; ++j)
      if (j >= start && wv[j] != 0.f) acc = pv[j] * wv[j] + acc;
  }
  {
    const float g = rt->shared_gate[r];
    const esimd::simd<float, COLS> p = esimd::block_load<float, COLS>(term(topk, slots));
    acc = p * g + acc;
  }
  return acc;
}

// The two-card end of a combine item: its fp32 sum to the peer's slot, the peer's from this card's, and their sum.
template <int COLS>
inline esimd::simd<float, COLS> combine_pair(esimd::simd<float, COLS> acc, uint32_t *peer_slot, uint32_t *slot, uint64_t wait_cycles,
                                             uint32_t *error) SYCL_ESIMD_FUNCTION {
  constexpr auto uc = esimd::properties{esimd::cache_hint_L1<esimd::cache_hint::uncached>,
                                        esimd::cache_hint_L2<esimd::cache_hint::uncached>, esimd::alignment<256>};
  esimd::simd<uint32_t, COLS> mine = acc.template bit_cast_view<uint32_t>();
  mine.merge(esimd::simd<uint32_t, COLS>(0x7fc00000u), mine == kMoeMailEmpty);
  esimd::block_store<uint32_t, COLS>(peer_slot, mine, uc);
  // No fence here: the words are their own flags, so nothing orders this store against
  // the load below (a system-scope fence at this point waited for the PCIe write).
  esimd::simd<uint32_t, COLS> got = esimd::block_load<uint32_t, COLS>(slot, uc);
  bool ok = !(got == kMoeMailEmpty).any();
  if (!ok) {
    const uint64_t t0 = esimd::rdtsc();
    while (!ok) {
      esimd::fence<esimd::memory_kind::global, esimd::fence_flush_op::none, esimd::fence_scope::system>();
      got = esimd::block_load<uint32_t, COLS>(slot, uc);
      ok = !(got == kMoeMailEmpty).any();
      if (!ok && esimd::rdtsc() - t0 > wait_cycles) break;
    }
  }
  if (!ok) {
    mail::mail_capture(error, slot, COLS, got[0], got[COLS - 1]);
    error[0] = 1u;
    got = 0x7fc00000u;
  }
  esimd::block_store<uint32_t, COLS>(slot, esimd::simd<uint32_t, COLS>(kMoeMailEmpty), uc);
  const esimd::simd<float, COLS> other = got.template bit_cast_view<float>();
  return acc + other;
}

static_assert(kMoeRows == kPairRows, "the combine's inbox is laid out as pair_reduce's (pair_slot_at, by capacity: shapes may alternate)");

inline bool small_local_sum(const MoeRoute *rt, bool direct) SYCL_ESIMD_FUNCTION {
  return direct && !rt->join.mail && rt->hot_n == rt->count;
}

// Small all-hot groups already produced an ordered FP32 sum. If this
// replay sent any rows to the CPU, use the original late join instead.
template <int kM, int COLS>
inline esimd::simd<float, COLS> combine_input(const MoeRoute *rt, const float *part, int r, int col, int H,
                                               int topk, bool direct) SYCL_ESIMD_FUNCTION {
  if constexpr (kM <= 8) {
    if (small_local_sum(rt, direct)) return esimd::block_load<float, COLS>(part + r * H + col);
  }
  return combine_terms<kM, COLS, kM <= kMoeCpuRows>(rt, part, r, col, H, topk);
}

template <int kM, CombineSum SUM>
sycl::event combine(sycl::queue &q, const MoeShape &s, int rows, const MoeScratch &sc, MoeWire wire, int parity, bf16 *out, bool direct = false) {
  constexpr int COLS = SUM == CombineSum::owner || SUM == CombineSum::fp32 ? kOwnerCombineCols : kCombineCols;  // the item's columns
  static_assert(kGroup % COLS == 0, "the combine's item columns divide a 128-column group");
  const int H = s.hidden, topk = s.topk, chunks = H / COLS;
  const MoeRoute *rt = sc.route;
  const float *part = sc.partial;
  const mail::QuadPeers qp = SUM == CombineSum::quad || SUM == CombineSum::quad1 ? mail::quad_peers(wire.quad) : mail::QuadPeers{};
  const size_t hop_words = pair_hop_words(H);  // (quad) hop 2's slot region after hop 1's
  const mail::OwnerBoxes boxes = SUM == CombineSum::owner ? mail::owner_boxes(wire.owner) : mail::OwnerBoxes{};
  const uint32_t opaque0 = static_cast<uint32_t>(rows < 0);  // 0: a kernel argument the compiler cannot know
  float *accbuf = sc.acc;
  float *hold = sc.partial + static_cast<size_t>(kM) * topk * kM * H;  // (quad1) the shared expert's rows, which the item read
  return q.parallel_for<MoeCombineK<kM, SUM>>(
      sycl::nd_range<2>({static_cast<size_t>(rows), static_cast<size_t>(chunks)}, {1, static_cast<size_t>(chunks % 8 == 0 ? 8 : 1)}),
      [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
        const int r = static_cast<int>(it.get_global_id(0)), c0 = static_cast<int>(it.get_global_id(1)) * COLS;  // a (row, chunk) grid
        // (kM <= kMoeCpuRows: the pool's join, XEN_MOE_CPU_JOIN, when the route asks for it)
        esimd::simd<float, COLS> acc = combine_input<kM, COLS>(rt, part, r, c0, H, topk, direct);
        if constexpr (SUM == CombineSum::fp32) {  // the row's fp32 sum as the mailbox would carry it
          acc.copy_to(accbuf + static_cast<size_t>(r) * H + c0);
          return;
        }
        if constexpr (SUM == CombineSum::quad1) {  // The item's sum kept where its shared operand was, and sent to the partner
          acc.copy_to(hold + static_cast<size_t>(r) * H + c0);
          const size_t at = pair_slot_at(parity, r, H, c0);
          mail::mail_send_words<COLS>(qp.partner + at, acc.template bit_cast_view<uint32_t>().read(), kMoeMailEmpty, mail::kNanWord);
          return;
        }
        if constexpr (SUM == CombineSum::owner) {  // The row's owner sums, the other cards send
          if (!mail::owner_sum<COLS>(acc, boxes, r, rows, H, c0, parity, kMoeMailEmpty, wire.wait_cycles, wire.error, opaque0)) return;
        } else if constexpr (SUM == CombineSum::quad) {  // Four cards, ((p0 + p1) + (p2 + p3)) on every card
          acc = mail::quad_sum<COLS>(acc, qp, pair_slot_at(parity, r, H, c0), hop_words, kMoeMailEmpty, wire.wait_cycles, wire.error);
        } else if constexpr (SUM == CombineSum::pair) {
          const size_t at = pair_slot_at(parity, r, H, c0);
          acc = combine_pair<COLS>(acc, wire.peer_inbox + at, wire.inbox + at, wire.wait_cycles, wire.error);
        }
        const esimd::simd<bf16, COLS> o = acc;
        o.copy_to(out + static_cast<size_t>(r) * H + c0);
      });
}

// ---- the combine inside the next mixer's combine + norm (moe_combine_norm) ----------------------
// One work-group per row: the mixer's 4 streams x 8 norm parts (comm/row_sum.hpp). Each item first runs the combine's
// item for its chunks of the row - combine_terms, then the same exchange on the same slots, so a peer card may run the
// combine - writes the rounded block to `out` and to SLM, and after a barrier runs the mixer's norm body with its block
// values from SLM (residual/hc_norm_esimd.hpp): the bits of the combine followed by hc_combine_norm_fast. A wait that
// times out sets the error word and carries NaN as the combine's, so its item still meets the barriers.
template <int kM, CombineSum SUM, int PER>
class MoeCombineNormK;

template <int kM, CombineSum SUM, int PER>
sycl::event combine_norm(sycl::queue &q, const MoeCombine &mc, float eps, bf16 *res, const float *inj, int inj_ld, int inj_col, const bf16 *norm_w,
                         bf16 *xn) {
  static_assert(!kRankedScratch<kM> && (SUM == CombineSum::pair || SUM == CombineSum::quad), "the [slot][row] partials, the mailbox sums");
  constexpr int COLS = kCombineCols, H = PER * hc_norm::kNormParts, kChunks = H / COLS;
  static_assert(H % COLS == 0 && COLS == hc_norm::kNormChunk, "whole chunks, a chunk an SLM store");
  const int topk = mc.topk, parity = mc.parity & 1;
  const MoeRoute *rt = mc.route;
  const float *part = mc.partial;
  bf16 *out = mc.out;
  uint32_t *inbox = mc.wire->inbox, *peer_inbox = mc.wire->peer_inbox, *error = mc.wire->error;
  const uint64_t wait_cycles = mc.wire->wait_cycles;
  const mail::QuadPeers qp = SUM == CombineSum::quad ? mail::quad_peers(mc.wire->quad) : mail::QuadPeers{};
  return q.parallel_for<MoeCombineNormK<kM, SUM, PER>>(
      sycl::nd_range<1>(static_cast<size_t>(mc.rows) * kRowSumItems, kRowSumItems), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
        esimd::slm_init<hc_norm::kSlmRowBytes<PER>>();
        const int r = static_cast<int>(it.get_group(0)), lid = static_cast<int>(it.get_local_id(0));
        for (int i = 0; i < row_sum_chunks(lid, kChunks); ++i) {
          const int c0 = row_sum_chunk(lid, i) * COLS;
          esimd::simd<float, COLS> acc = combine_terms<kM, COLS>(rt, part, r, c0, H, topk);
          const size_t at = pair_slot_at(parity, r, H, c0);
          if constexpr (SUM == CombineSum::quad) acc = mail::quad_sum<COLS>(acc, qp, at, pair_hop_words(H), kMoeMailEmpty, wait_cycles, error);
          else acc = combine_pair<COLS>(acc, peer_inbox + at, inbox + at, wait_cycles, error);
          const esimd::simd<bf16, COLS> o = acc;
          o.copy_to(out + static_cast<size_t>(r) * H + c0);
          esimd::slm_block_store<bf16, COLS>(static_cast<uint32_t>(c0 * sizeof(bf16)), o);
        }
        esimd::barrier();
        hc_norm::norm_from_slm<PER>(r, lid, res, inj, inj_ld, inj_col, norm_w, eps, xn);
      });
}

}  // namespace

MoeBlobLayout moe_tp_layout(int hidden, int inter, int cards, size_t *stride) {
  const size_t H = static_cast<size_t>(hidden), Ic = static_cast<size_t>(inter / cards);
  if (cards < 1 || inter % (kQuarter * cards) || hidden % kGroup)
    throw std::invalid_argument("moe_tp_layout: inter / cards must be a multiple of 32 (inter " + std::to_string(inter) + ", cards " + std::to_string(cards) + ")");
  MoeBlobLayout l;
  l.gu_codes = 0;
  l.dn_codes = H * 2 * Ic / 2;
  l.gu_scales = l.dn_codes + Ic * H / 2;
  l.dn_scales = l.gu_scales + (H / kGroup) * 2 * Ic * 2;
  // Down scales: one row per 128-k group the card's pieces touch (cards = 2: three rows each; 4: two).
  const size_t rows = static_cast<size_t>(moe_tp_scale_rows(inter, cards));
  const size_t bytes = l.dn_scales + rows * H * 2;
  if (stride) *stride = (bytes + 1023) / 1024 * 1024;  // 1 KiB: every block stays 1024-aligned
  return l;
}

void moe_split_tp(const MoeBlobLayout &fl, int hidden, int inter, int cards, int card, const uint8_t *full, const MoeBlobLayout &tl, uint8_t *out) {
  const int H = hidden, I = inter, Ic = inter / cards, G = H / kGroup, ti = I / kW, tic = Ic / kW, tiles = H / kW;
  const int PK = moe_tp_piece(Ic), NP = Ic / PK, PG = kGroup / PK;
  const size_t PB = static_cast<size_t>(PK) * kW4BlockBytes / kGroup;  // a piece's bytes
  // gate|up codes: per k group, this card's gate tiles then its up tiles (whole blocks: the s4 order is kept).
  for (int g = 0; g < G; ++g)
    for (int proj = 0; proj < 2; ++proj)
      std::memcpy(out + tl.gu_codes + (static_cast<size_t>(g) * 2 * tic + proj * tic) * kW4BlockBytes,
                  full + fl.gu_codes + (static_cast<size_t>(g) * 2 * ti + proj * ti + card * tic) * kW4BlockBytes, static_cast<size_t>(tic) * kW4BlockBytes);
  // gate|up scales: [g][2 I] -> [g][2 Ic].
  for (int g = 0; g < G; ++g)
    for (int proj = 0; proj < 2; ++proj)
      std::memcpy(out + tl.gu_scales + (static_cast<size_t>(g) * 2 * Ic + proj * Ic) * 2, full + fl.gu_scales + (static_cast<size_t>(g) * 2 * I + proj * I + card * Ic) * 2,
                  static_cast<size_t>(Ic) * 2);
  // down: local piece h = global piece card * NP + h = piece (gp % PG) of the full block gp / PG (contiguous bytes: a
  // block's k rows are in order, 16 bytes per k pair).
  const int g0 = card * NP / PG;  // first 128-k group this card touches
  for (int h = 0; h < NP; ++h) {
    const int gp = card * NP + h, g = gp / PG;
    const size_t off = static_cast<size_t>(gp % PG) * PB;
    for (int t = 0; t < tiles; ++t)
      std::memcpy(out + tl.dn_codes + (static_cast<size_t>(h) * tiles + t) * PB, full + fl.dn_codes + (static_cast<size_t>(g) * tiles + t) * kW4BlockBytes + off, PB);
  }
  // every scale row the layout holds is written (rows past the full expert's groups as zeros): callers rely on the split
  // writing every byte up to dn_scales + moe_tp_scale_rows x H x 2
  const int groups = I / kGroup;
  for (int r = 0; r < moe_tp_scale_rows(inter, cards); ++r) {
    uint8_t *dst = out + tl.dn_scales + static_cast<size_t>(r) * H * 2;
    if (g0 + r < groups) std::memcpy(dst, full + fl.dn_scales + static_cast<size_t>(g0 + r) * H * 2, static_cast<size_t>(H) * 2);
    else std::memset(dst, 0, static_cast<size_t>(H) * 2);
  }
}

namespace {
template <int kM>
sycl::event route_shape(sycl::queue &q, const MoeShape &s, int rows, const float *logits, int ld, const uint8_t *const *blobs, MoeRoute *rt,
                        uint32_t *hits = nullptr, const bf16 *xin = nullptr, const uint8_t *cold = nullptr, const MoeCpuLink &cpu = {},
                        const float *bias = nullptr) {
  if ((rows != 1 || s.route != MoeRouteMode::sqrt_softplus_norm || (s.aset_topp > 0.f && s.aset_topp < 1.f)) &&
      moe_esimd::can_route_esimd<kM>(s, rows, cpu))
    return moe_esimd::dispatch_route_esimd<kM>(q, s, rows, logits, ld, blobs, rt, hits, bias);
  // The CPU path and the key guards compiled only where needed; with the select-only ordered16 the 512-expert
  constexpr int kBig = kMoeMaxExperts / kRouteLanes;
  const bool full = s.experts == 32 * kRouteLanes || s.experts == kBig * kRouteLanes;
  auto go = [&](auto per, auto cpu_t, auto full_t) {
    return route<kM, decltype(per)::value, decltype(cpu_t)::value, decltype(full_t)::value>(q, s, rows, logits, ld, blobs, rt, hits, xin, cold, cpu);
  };
  using T = std::true_type;
  using F = std::false_type;
  using P32 = std::integral_constant<int, 32>;
  using PB = std::integral_constant<int, kBig>;
  if (s.route == MoeRouteMode::sqrt_softplus_norm) {  // as sigmoid_norm (DeepSeek's 384 experts: P32)
    const float *b = s.route_bias ? bias : nullptr;
    auto sig = [&](auto per, auto cpu_t) {
      return route<kM, decltype(per)::value, decltype(cpu_t)::value, false, true, true>(q, s, rows, logits, ld, blobs, rt, hits, xin, cold, cpu, b);
    };
    if constexpr (kM <= kMoeCpuRows) {
      if (cpu.mail) return s.experts <= 32 * kRouteLanes ? sig(P32{}, T{}) : sig(PB{}, T{});
    }
    return s.experts <= 32 * kRouteLanes ? sig(P32{}, F{}) : sig(PB{}, F{});
  }
  if (s.route == MoeRouteMode::sigmoid_norm) {  // the guarded key load only (GLM's 288 experts are not a full lane set)
    const float *b = s.route_bias ? bias : nullptr;
    auto sig = [&](auto per, auto cpu_t) {
      return route<kM, decltype(per)::value, decltype(cpu_t)::value, false, true>(q, s, rows, logits, ld, blobs, rt, hits, xin, cold, cpu, b);
    };
    if constexpr (kM <= kMoeCpuRows) {
      if (cpu.mail) return s.experts <= 32 * kRouteLanes ? sig(P32{}, T{}) : sig(PB{}, T{});
    }
    return s.experts <= 32 * kRouteLanes ? sig(P32{}, F{}) : sig(PB{}, F{});
  }
  if constexpr (kM <= kMoeCpuRows) {  // the CPU path's launches
    if (cpu.mail) {
      if (s.experts <= 32 * kRouteLanes) return full ? go(P32{}, T{}, T{}) : go(P32{}, T{}, F{});
      return full ? go(PB{}, T{}, T{}) : go(PB{}, T{}, F{});
    }
  }
  if (s.experts <= 32 * kRouteLanes) return full ? go(P32{}, F{}, T{}) : go(P32{}, F{}, F{});
  return full ? go(PB{}, F{}, T{}) : go(PB{}, F{}, F{});
}
}  // namespace

sycl::event moe_cpu_state_init(sycl::queue &q, uint32_t *state) {
  return q.single_task([=] {
    for (int i = 0; i < 16; ++i) state[i] = i == 1 ? 1u : 0u;
  });
}

namespace {
// The route fields of MoeShape, checked by moe_decode and moe_route. bias: MoeWeights::route_bias.
void check_route(const MoeShape &s, const float *bias, int ld, const char *who) {
  const std::string w = who;
  if (s.route != MoeRouteMode::softmax_topk && s.route != MoeRouteMode::sigmoid_norm && s.route != MoeRouteMode::sqrt_softplus_norm)
    throw std::invalid_argument(w + ": unknown MoeShape::route");
  if (s.route == MoeRouteMode::softmax_topk && (s.route_bias || s.route_scale != 1.f || s.route_floor != 0.f))
    throw std::invalid_argument(w + ": route_bias, route_scale and route_floor need MoeRouteMode::sigmoid_norm or sqrt_softplus_norm");
  if (s.route_bias && !bias) throw std::invalid_argument(w + ": MoeShape::route_bias needs MoeWeights::route_bias (device fp32 [experts])");
  if (!(s.route_floor >= 0.f) || !std::isfinite(s.route_scale)) throw std::invalid_argument(w + ": route_floor must be >= 0 and route_scale finite");
  if (s.topk < 1 || s.topk > kMoeMaxTopk || s.topk > s.experts || s.experts > kMoeMaxExperts || s.experts % 4)
    throw std::invalid_argument(w + ": topk 1..min(16, experts), experts a multiple of 4 up to 1024");
  if (ld < s.experts + (s.shared_gate ? 1 : 0) || ld % 4) throw std::invalid_argument(w + ": logits ld must be >= experts (+ 1 with the shared gate) and a multiple of 4");
}
}  // namespace

sycl::event moe_route(sycl::queue &q, const MoeShape &s, int rows, const float *logits, int ld, const uint8_t *const *blobs, MoeRoute *rt,
                      const float *route_bias) {
  if (rows < 1 || rows > kMoeRows) throw std::invalid_argument("moe_route: rows");
  if (s.route != MoeRouteMode::softmax_topk) check_route(s, route_bias, ld, "moe_route");  // (the softmax path: unchecked, as before)
  const float *b = route_bias;
  const int sh = row_shape(rows);
  if (sh == kMaxShape) return route_shape<kMaxShape>(q, s, rows, logits, ld, blobs, rt, nullptr, nullptr, nullptr, {}, b);  // 128 rows
  if (sh == kStepRows64) return route_shape<kStepRows64>(q, s, rows, logits, ld, blobs, rt, nullptr, nullptr, nullptr, {}, b);
  if (sh == 32) return route_shape<32>(q, s, rows, logits, ld, blobs, rt, nullptr, nullptr, nullptr, {}, b);
  return sh == 4   ? route_shape<4>(q, s, rows, logits, ld, blobs, rt, nullptr, nullptr, nullptr, {}, b)
         : sh == 8 ? route_shape<8>(q, s, rows, logits, ld, blobs, rt, nullptr, nullptr, nullptr, {}, b)
                   : route_shape<16>(q, s, rows, logits, ld, blobs, rt, nullptr, nullptr, nullptr, {}, b);
}

MoeEvents moe_route_group(sycl::queue &q, const MoeShape &s, int rows, const bf16 *x, const MoeWeights &w, const MoeScratch &sc, const MoeCpuLink &cpu) {
  if (rows < 1 || rows > kMoeCpuRows || rows > s.rows_cap) throw std::invalid_argument("moe_route_group: rows 1..64 (and MoeShape::rows_cap)");
  if (s.a8 || s.rot || !s.tp || !w.cold || !cpu.mail || !cpu.x || !cpu.state || rows * s.topk > kMoeCpuMax)
    throw std::invalid_argument("moe_route_group: bf16 x (no a8 / rot), tp, MoeWeights::cold, the link's mail / x / state, rows x topk <= kMoeCpuMax");
  if (w.router.n < s.experts + (s.shared_gate ? 1 : 0) || w.router.k != s.hidden || w.router.kind != DenseKind::bf16)
    throw std::invalid_argument("moe_route_group: router must be bf16 [experts (+ 1)][hidden]");
  check_route(s, w.route_bias, w.router.n, "moe_route_group");
  MoeEvents e;
  e.router = dense_gemm(q, rows, x, w.router, sc.logits);  // moe_decode's router (bf16 x)
  auto go = [&](auto m) {
    return route_shape<decltype(m)::value>(q, s, rows, sc.logits, w.router.n, w.blobs, sc.route, nullptr, x, w.cold, cpu, w.route_bias);
  };
  const int sh = row_shape(rows);
  e.route = sh == 4   ? go(std::integral_constant<int, 4>{})
            : sh == 8 ? go(std::integral_constant<int, 8>{})
            : sh == 16 ? go(std::integral_constant<int, 16>{})
            : sh == 32 ? go(std::integral_constant<int, 32>{})
                       : go(std::integral_constant<int, kStepRows64>{});
  return e;
}

// The h / partial entries (scratch_entry): [slot][row] blocks at the model's largest step up to 32 rows (MoeShape:rows_cap;
// a launch lays them out by its own shape), or a wider shape's ranked entries where those are more
namespace {
size_t moe_scratch_entries(const MoeShape &s) {
  const size_t sparse_rows = static_cast<size_t>(std::min(s.rows_cap, kStepRows32));
  const size_t sparse = (sparse_rows * static_cast<size_t>(s.topk) + 1) * sparse_rows;
  const size_t ranked = s.rows_cap > kStepRows32 ? static_cast<size_t>(row_shape(s.rows_cap)) * static_cast<size_t>(s.topk + 1) : 0;
  return std::max(sparse, ranked);
}
}  // namespace
size_t moe_h_elems(const MoeShape &s) { return moe_scratch_entries(s) * static_cast<size_t>(std::max(s.inter, s.shared_inter)); }
size_t moe_hs_elems(const MoeShape &s) { return static_cast<size_t>(s.slots()) * s.rows_cap * std::max(1, s.inter_local() / kHalf); }
size_t moe_partial_elems(const MoeShape &s) { return moe_scratch_entries(s) * static_cast<size_t>(s.hidden); }
size_t moe_wire_words(const MoeShape &s) { return 2ull * kMoeRows * s.hidden * wire_hops(s.cards); }

sycl::event moe_wire_init(sycl::queue &q, const MoeShape &s, uint32_t *inbox) { return q.fill(inbox, kMoeMailEmpty, moe_wire_words(s)); }

// ----: block Hadamard of bf16 rows ------------------------------------------------------------
namespace {
template <int N>
struct MoeHadamardK;
// One ESIMD thread per N-block, the whole block in registers, each butterfly stage two
// N/2-wide vector ops (was: one SYCL item per block, a serial loop over a private array: ~22 us per
// launch, 2.1 ms per decode step over 48 layers x 2 launches). The same butterflies (a + c, a - c on
// the same pairs, stage by stage) and the same final scale + bf16 rounding: bit-identical.
template <int N, int Hh>
inline void hadamard_stage(esimd::simd<float, N> &v) SYCL_ESIMD_FUNCTION {
  auto mv = v.template bit_cast_view<float, N / (2 * Hh), 2 * Hh>();
  const esimd::simd<float, N / 2> a = mv.template select<N / (2 * Hh), 1, Hh, 1>(0, 0);
  const esimd::simd<float, N / 2> c = mv.template select<N / (2 * Hh), 1, Hh, 1>(0, Hh);
  mv.template select<N / (2 * Hh), 1, Hh, 1>(0, 0) = a + c;
  mv.template select<N / (2 * Hh), 1, Hh, 1>(0, Hh) = a - c;
  if constexpr (2 * Hh < N) hadamard_stage<N, 2 * Hh>(v);
}
template <int N>
sycl::event hadamard_rows(sycl::queue &q, int rows, int cols, int ld, const bf16 *src, bf16 *dst) {
  const size_t nb = static_cast<size_t>(cols / N), items = static_cast<size_t>(rows) * nb;
  return q.parallel_for<MoeHadamardK<N>>(sycl::range<1>(items), [=](sycl::id<1> id) SYCL_ESIMD_KERNEL {
    const size_t r = id[0] / nb, b = id[0] % nb;
    const bf16 *sp = src + r * static_cast<size_t>(ld) + b * N;
    bf16 *dp = dst + r * static_cast<size_t>(ld) + b * N;
    esimd::simd<float, N> v = esimd::block_load<bf16, N>(sp);
    hadamard_stage<N, 1>(v);
    const float sc = N == 64 ? 0.125f : 0.08838834764831845f;  // 1 / sqrt(N)
    v *= sc;
    esimd::block_store<bf16, N>(dp, esimd::simd<bf16, N>(v));
  });
}
}  // namespace

sycl::event moe_hadamard_rows(sycl::queue &q, int rows, int cols, int ld, const bf16 *src, bf16 *dst, int n) {
  if (rows < 0 || cols % n || ld < cols) throw std::invalid_argument("moe_hadamard_rows: shape");
  if (n == 64) return hadamard_rows<64>(q, rows, cols, ld, src, dst);
  if (n == 128) return hadamard_rows<128>(q, rows, cols, ld, src, dst);
  throw std::invalid_argument("moe_hadamard_rows: n must be 64 or 128");
}

// ----: (rotate +) int8 quantise per N-block, the decode W4A8 activations -----------------
// One ESIMD thread per (row, N-block): ROT = bf16(H_N v) exactly as hadamard_rows (same butterflies,
// scale, bf16 rounding), then row_quant.hpp's rule on those bf16 values (s = amax / 127, q = rne(v x
// 127 / amax) clamped to +-127, an all-zero block q = 0, s = 0). The rotation block is the quant group
// (128 for x, 64 for h), so the vector stays in registers: one launch where W4A16 under rot had one.
// dst at stride ld (like src), scl [rows][cols / N].
namespace {
template <int N, bool ROT>
struct MoeRotQuantK;
template <int N, bool ROT>
sycl::event rot_quant_rows(sycl::queue &q, int rows, int cols, int ld, const bf16 *src, int8_t *dst, float *scl) {
  const size_t nb = static_cast<size_t>(cols / N), items = static_cast<size_t>(rows) * nb;
  return q.parallel_for<MoeRotQuantK<N, ROT>>(sycl::range<1>(items), [=](sycl::id<1> id) SYCL_ESIMD_KERNEL {
    rot_quant_item<N, ROT>(src, ld, dst, scl, id[0], nb);  // rot_quant.hpp
  });
}
template <int N>
sycl::event rot_quant(sycl::queue &q, bool rot, int rows, int cols, int ld, const bf16 *src, int8_t *dst, float *scl) {
  return rot ? rot_quant_rows<N, true>(q, rows, cols, ld, src, dst, scl) : rot_quant_rows<N, false>(q, rows, cols, ld, src, dst, scl);
}
}  // namespace
sycl::event moe_rot_quant_rows(sycl::queue &q, int rows, int cols, int ld, const bf16 *src, int8_t *dst, float *scl, int n, bool rot) {
  if (rows < 0 || cols % n || ld < cols) throw std::invalid_argument("moe_rot_quant_rows: shape");
  if (rows == 0) return sycl::event{};
  if (n == 64) return rot_quant<64>(q, rot, rows, cols, ld, src, dst, scl);
  if (n == 128) return rot_quant<128>(q, rot, rows, cols, ld, src, dst, scl);
  throw std::invalid_argument("moe_rot_quant_rows: n must be 64 or 128");
}
namespace {
template <int kM, bool A8, int MC = kM, bool OV = false>
sycl::event gate_up_ks(sycl::queue &q, const MoeShape &s, const bf16 *x, const bf16 *xr, const MoeWeights &w, const MoeScratch &sc, int ks, int live = -1,
                       int first = 0) {
  return ks >= 16  ? gate_up<kM, 16, A8, MC, OV>(q, s, x, xr, w, sc, live, first)  // for 1-row steps (A/B)
         : ks >= 8 ? gate_up<kM, 8, A8, MC, OV>(q, s, x, xr, w, sc, live, first)
         : ks >= 4 ? gate_up<kM, 4, A8, MC, OV>(q, s, x, xr, w, sc, live, first)
         : ks >= 2 ? gate_up<kM, 2, A8, MC, OV>(q, s, x, xr, w, sc, live, first)
                   : gate_up<kM, 1, A8, MC, OV>(q, s, x, xr, w, sc, live, first);
}
template <int kM, int MC = kM>
sycl::event gate_up8g_ks(sycl::queue &q, const MoeShape &s, const bf16 *x, const MoeWeights &w, const MoeScratch &sc, int ks) {
  return ks >= 8   ? gate_up8g<kM, 8, MC>(q, s, x, w, sc)
         : ks >= 4 ? gate_up8g<kM, 4, MC>(q, s, x, w, sc)
         : ks >= 2 ? gate_up8g<kM, 2, MC>(q, s, x, w, sc)
                   : gate_up8g<kM, 1, MC>(q, s, x, w, sc);
}
// A step of this many rows or more runs the quarter-piece down in tile pairs (down, TW = 2): the 16- and 32-row
// shapes. From 5 rows the 8-row shape reads the same as without this split, and a 1-row step loses.
constexpr int kDownPairMinRows = 9;

template <int kM, bool A8, bool FH = false, int MC = kM, bool OV = false>
sycl::event down_ks(sycl::queue &q, const MoeShape &s, const MoeWeights &w, const MoeScratch &sc, int dks, int live = -1, int rows = 0, int first = 0) {
  auto by_ks = [&](auto pk) {
    constexpr int PK = decltype(pk)::value;
    return dks >= 4   ? down<kM, 4, A8, FH, MC, PK, 1, OV>(q, s, w, sc, live, first)
           : dks >= 2 ? down<kM, 2, A8, FH, MC, PK, 1, OV>(q, s, w, sc, live, first)
                      : down<kM, 1, A8, FH, MC, PK, 1, OV>(q, s, w, sc, live, first);
  };
  if constexpr (!A8) {  // TP4's 160 columns per card come in 32-k quarter blocks
    if (s.tp && moe_tp_piece(s.inter_local()) == kQuarter) {
      if (dks < 2 && rows >= kDownPairMinRows) return down<kM, 1, A8, FH, MC, kQuarter, 2, OV>(q, s, w, sc, live, first);
      return by_ks(std::integral_constant<int, kQuarter>{});
    }
  }
  return by_ks(std::integral_constant<int, kHalf>{});
}
// gate_up / down over a 64-row step's routed slots (split_slots): the main launch, then the overflow launch when the cap
// leaves slots out. Returns the main launch's event.
template <int kM>
sycl::event gate_up_slots(sycl::queue &q, const MoeShape &s, const bf16 *x, const bf16 *xr, const MoeWeights &w, const MoeScratch &sc, int ks, int live,
                          const SlotSplit &split) {
  const sycl::event main = gate_up_ks<kM, false>(q, s, x, xr, w, sc, ks, split.main);
  if (split.overflow) gate_up_ks<kM, false, kM, true>(q, s, x, xr, w, sc, ks, live, split.main);
  return main;
}
template <int kM>
sycl::event down_slots(sycl::queue &q, const MoeShape &s, const MoeWeights &w, const MoeScratch &sc, int dks, int live, int rows, const SlotSplit &split) {
  const sycl::event main = down_ks<kM, false>(q, s, w, sc, dks, split.main, rows);
  if (split.overflow) down_ks<kM, false, false, kM, true>(q, s, w, sc, dks, live, rows, split.main);
  return main;
}
}  // namespace

namespace {
// Launches 2 and 3 of the four-card sum in three launches (mailbox_esimd.hpp). hold: [rows][H] fp32, each item's own sum
// from launch 1; launch 2 leaves the pair's sum there for launch 3. The slots and the additions are quad_sum's.
sycl::event combine_quad_rest(sycl::queue &q, int H, int rows, float *hold, const MoeWire &wire, int parity, bf16 *out) {
  constexpr int C = kCombineCols;
  const int chunks = H / C;
  const mail::QuadPeers qp = mail::quad_peers(wire.quad);
  const size_t hop_words = pair_hop_words(H);
  const uint64_t wait_cycles = wire.wait_cycles;
  uint32_t *error = wire.error;
  const sycl::nd_range<2> range({static_cast<size_t>(rows), static_cast<size_t>(chunks)}, {1, static_cast<size_t>(chunks % 8 == 0 ? 8 : 1)});
  q.parallel_for<MoeQuadPairK>(range, [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
    const int r = static_cast<int>(it.get_global_id(0)), c0 = static_cast<int>(it.get_global_id(1)) * C;
    const size_t at = pair_slot_at(parity, r, H, c0);
    float *h = hold + static_cast<size_t>(r) * H + c0;
    esimd::simd<uint32_t, C> got = mail::mail_take_words<C>(qp.own + at, kMoeMailEmpty, wait_cycles, error, mail::kNanWord);
    const esimd::simd<float, C> pair = esimd::block_load<float, C>(h) + esimd::simd<float, C>(got.template bit_cast_view<float>().read());
    pair.copy_to(h);
    mail::quad_send2<C>(pair, qp, at, hop_words, kMoeMailEmpty);
  });
  if (qp.hops == kOctHops) {
    q.parallel_for<class MoeOctQuadK>(range, [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
      const int r = static_cast<int>(it.get_global_id(0)), c0 = static_cast<int>(it.get_global_id(1)) * C;
      const size_t at = pair_slot_at(parity, r, H, c0);
      float *h = hold + static_cast<size_t>(r) * H + c0;
      const esimd::simd<float, C> pair = esimd::block_load<float, C>(h);
      const esimd::simd<float, C> quad = mail::quad_take2<C>(pair, qp, at, hop_words, kMoeMailEmpty, wait_cycles, error);
      quad.copy_to(h);
      mail::quad_send3<C>(quad, qp, at, hop_words, kMoeMailEmpty);
    });
    return q.parallel_for<class MoeOctFinishK>(range, [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
      const int r = static_cast<int>(it.get_global_id(0)), c0 = static_cast<int>(it.get_global_id(1)) * C;
      const size_t at = pair_slot_at(parity, r, H, c0);
      const esimd::simd<float, C> quad = esimd::block_load<float, C>(hold + static_cast<size_t>(r) * H + c0);
      const esimd::simd<bf16, C> o = mail::quad_take3<C>(quad, qp, at, hop_words, kMoeMailEmpty, wait_cycles, error);
      o.copy_to(out + static_cast<size_t>(r) * H + c0);
    });
  }
  return q.parallel_for<MoeQuadFinishK>(range, [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
    const int r = static_cast<int>(it.get_global_id(0)), c0 = static_cast<int>(it.get_global_id(1)) * C;
    const size_t at = pair_slot_at(parity, r, H, c0);
    const esimd::simd<float, C> pair = esimd::block_load<float, C>(hold + static_cast<size_t>(r) * H + c0);
    const esimd::simd<bf16, C> o = mail::quad_take2<C>(pair, qp, at, hop_words, kMoeMailEmpty, wait_cycles, error);
    o.copy_to(out + static_cast<size_t>(r) * H + c0);
  });
}
// The four-card combine: quad_sum's one launch, or the three launches from mail::quad_split's item count for a model with
// IQ experts (glm53, deepseek41: MoeShape::iq is the same on every card, so every card takes the same form) at the
// [slot][row] partial. The three keep each item's sum in the partial's shared-expert rows (the combine is their last
// reader in a step). The other models keep quad_sum's one launch.
template <int kM>
sycl::event combine_quad(sycl::queue &q, const MoeShape &s, int rows, const MoeScratch &sc, const MoeWire &wire, int parity, bf16 *out, bool direct = false) {
  if constexpr (!kRankedScratch<kM>) {
    if (s.iq && mail::quad_split(rows, static_cast<size_t>(rows) * (s.hidden / kCombineCols))) {
      combine<kM, CombineSum::quad1>(q, s, rows, sc, wire, parity, out, direct);
      return combine_quad_rest(q, s.hidden, rows, sc.partial + static_cast<size_t>(kM) * s.topk * kM * s.hidden, wire, parity, out);
    }
  }
  return combine<kM, CombineSum::quad>(q, s, rows, sc, wire, parity, out, direct);
}
// The combine with the step's sum: local (one card), the owner sum, the four-card or the two-card wire. Or no launch:
// the caller's next mixer runs it (MoeScratch::pending, moe_combine_norm).
template <int kM>
sycl::event combine_by_wire(sycl::queue &q, const MoeShape &s, int rows, const MoeScratch &sc, const MoeWire *wire, int parity, bf16 *out, bool direct = false) {
  if (sc.pending) {
    *sc.pending = MoeCombine{rows, s.hidden, s.topk, sc.route, sc.partial, wire, parity, out};
    return {};
  }
  if (!wire) return combine<kM, CombineSum::local>(q, s, rows, sc, MoeWire{}, 0, out, direct);
  if (wire->owner.on() && wire->copy.on() && sc.acc && rows >= kOwnerCopyMinRows) {  // the owner sum by copies
    combine<kM, CombineSum::fp32>(q, s, rows, sc, MoeWire{}, 0, out, direct);
    PairWire pw;
    pw.error = wire->error, pw.wait_cycles = wire->wait_cycles, pw.owner = wire->owner, pw.copy = wire->copy;
    return pair_reduce(q, rows, s.hidden, sc.acc, &pw, parity, out);
  }
  if (wire->owner.on()) return combine<kM, CombineSum::owner>(q, s, rows, sc, *wire, parity & 1, out, direct);
  const auto &quad = wire->quad;
  const bool oct = quad.on() && quad.cards == kWireOctMax && quad.dma.on() && s.hidden <= quad.dma.n_max;
  // The caller provides the idle attention projection buffer on TP4.
  // Reuse the existing defer bit: both forms have the same lifetime.
  const bool defer_quad_reduce = sc.defer_oct_reduce && quad.on() && quad.cards == kWireCardsMax;
  if (defer_quad_reduce) {
    if (rows > moe_mhc::kDecodeRows || s.hidden != 5120 || !wire->inbox || !quad.dma.hold)
      throw std::invalid_argument("moe_decode: invalid deferred TP4 projection");
    MoeScratch stage = sc;
    stage.acc = quad.dma.hold;
    return combine<kM, CombineSum::fp32>(q, s, rows, stage, MoeWire{}, 0, out, direct);
  }
  if (oct || (quad.on() && quad.cards == kWireCardsMax && hop3::policy().quad_bf16(s.hidden))) {
    PairWire pw;
    pw.error = wire->error, pw.wait_cycles = wire->wait_cycles, pw.quad = quad;
    if (hop3::use_stripes(rows, s.hidden) && (!oct || hop3::policy().rs)) {
      const int H = s.hidden, topk = s.topk;
      const auto *route = sc.route;
      const float *partial = sc.partial;
      auto input = [=](int r, int col) SYCL_ESIMD_FUNCTION {
        return combine_input<kM, mail::kMailMsgWords>(route, partial, r, col, H, topk, direct);
      };
      if (oct && sc.defer_oct_reduce) {
        if (!wire->inbox || !moe_mhc::striped_oct(quad, rows, H))
          throw std::invalid_argument("moe_decode: invalid deferred TP8 projection");
        const auto plan = moe_mhc::decode_plan(rows, H, parity);
        return hop3::policy().hop1_bf16 ? moe_mhc::scatter<kM, true>(q, pw, plan, input)
                                         : moe_mhc::scatter<kM, false>(q, pw, plan, input);
      }
      return hop3::oct_intra_quad<kM>(q, rows, H, pw, parity, out, input);
    }
    if (oct) {
      MoeScratch sc_dma = sc;
      sc_dma.acc = quad.dma.hold;
      const auto ev = combine<kM, CombineSum::fp32>(q, s, rows, sc_dma, MoeWire{}, 0, out, direct);
      if (sc.defer_oct_reduce) return ev;
      return pair_reduce(q, rows, s.hidden, sc_dma.acc, &pw, parity, out);
    }
  }
  // The copy path sends 0.56 of the butterfly's bytes and makes the same two additions.
  if (quad.on() && quad.cards == kWireCardsMax && sc.acc && s.hidden == 5120 && rows >= hop3::kQuadCeMinRows &&
      rows <= moe_mhc::kDecodeRows && quad_ce_ready(q, quad)) {
    combine<kM, CombineSum::fp32>(q, s, rows, sc, MoeWire{}, 0, out, direct);
    PairWire pw;
    pw.error = wire->error, pw.wait_cycles = wire->wait_cycles, pw.quad = quad;
    return pair_reduce(q, rows, s.hidden, sc.acc, &pw, parity, out);
  }
  if (wire->quad.on()) return combine_quad<kM>(q, s, rows, sc, *wire, parity & 1, out, direct);
  return combine<kM, CombineSum::pair>(q, s, rows, sc, *wire, parity & 1, out, direct);
}

// The profile's stamp after part n of moe_stamp_parts (MoeScratch::stamps).
inline void stamp_part(sycl::queue &q, const MoeScratch &sc, int n) {
  if (sc.stamps) stamp(q, sc.stamps + n);
}

// The 8-bit experts' gate_up and down (moe_fp8.hpp, moe_i8.hpp) over `live` routed slots. MoeShape::w8_fused: two
// launches, the shared slot's work-groups in front of the routed slots' (its k splits: this file's, ks at most 8).
// Otherwise four: the shared slot by this file's launches (no routed slot), the routed slots by their pair.
template <int kM>
void w8_experts(sycl::queue &q, const MoeShape &s, int rows, int live, const bf16 *x, const MoeWeights &w, const MoeScratch &sc, int ks, int dks,
                MoeEvents &e) {
  auto gate_up = [&](bool shared) {
    return s.i8() ? moe_i8_gate_up(q, s, kM, live, x, w, sc, ks, rows, shared) : moe_fp8_gate_up(q, s, kM, live, x, w, sc, ks, rows, shared);
  };
  auto down = [&](int shared_parts) {
    return s.i8() ? moe_i8_down(q, s, kM, live, w, sc, rows, shared_parts) : moe_fp8_down(q, s, kM, live, w, sc, rows, shared_parts);
  };
  int part = 2;  // after the router and the route
  if (util::dec_ab(4) && s.fp8() && kM <= kStepRows32) {
    e.gate_up = gate_up_ks<kM, false>(q, s, x, x, w, sc, ks, 0);
    e.w8_gate_up = upfp8::moe_fp8_gate_up(q, s, kM, live, x, w, sc, ks);
    stamp_part(q, sc, part++);
    e.down = down_ks<kM, false>(q, s, w, sc, dks, 0, rows);
    e.w8_down = upfp8::moe_fp8_down(q, s, kM, live, w, sc);
    stamp_part(q, sc, part++);
    return;
  }
  if (s.w8_fused) {
    e.gate_up = gate_up(true);
    stamp_part(q, sc, part++);
    e.down = down(dks >= 4 ? 4 : dks >= 2 ? 2 : 1);  // down_ks' parts
    stamp_part(q, sc, part++);
    return;
  }
  e.gate_up = gate_up_ks<kM, false>(q, s, x, x, w, sc, ks, 0);
  stamp_part(q, sc, part++);
  e.w8_gate_up = gate_up(false);
  stamp_part(q, sc, part++);
  e.down = down_ks<kM, false>(q, s, w, sc, dks, 0, rows);
  stamp_part(q, sc, part++);
  e.w8_down = down(0);
  stamp_part(q, sc, part++);
}

using iqk::quant_x_block;

// ---- dedicated moe_shared (gu + dn): 512B double-buffered streaming + multi-tile WG packing -----
template <int KS, int NB, int kR, bool STREAM>
class SharedGateUpK;
template <int KS, int kTilesWg, int NB, int kR, bool STREAM>
class SharedDownK;

template <int KS, int NB, int kR, bool STREAM>
sycl::event shared_gate_up_launch(sycl::queue &q, const MoeShape &s, int rows, int kM, const bf16 *x, const MoeWeights &w, const MoeScratch &sc,
                                  uint8_t *pq) {
  constexpr int kAcc = kR * kW;
  constexpr int kRowsBlk = NB * kR;
  constexpr uint32_t kSlmBase = static_cast<uint32_t>(2 * KS * NB * kAcc * sizeof(float));
  constexpr uint32_t kSlmTotal = (KS > 1 && kRowsBlk == 1) ? (kSlmBase + kW * sizeof(float)) : kSlmBase;
  const int H = s.hidden, SI = s.shared_inter, topk = s.topk, calls = H / kKCall;
  const int T = SI / kW, s_lo = s.card * T / s.cards, s_hi = (s.card + 1) * T / s.cards, s_n = s_hi - s_lo;
  const int SW = s.shared_w(), w0 = s.shared_w0(), sgu_tiles = 2 * SW / kW, HW = std::max(s.inter, SI);
  const float clamp = s.act_clamp;
  const int8_t *sgu = static_cast<const int8_t *>(w.shared_gu.w);
  const float *sgu_scale = w.shared_gu.scale;
  bf16 *hbuf = sc.h;
  const bool ranked = kM > kStepRows32;
  const size_t entry0 = ranked ? static_cast<size_t>(topk) : static_cast<size_t>(kM) * topk * kM;
  const int entry_pitch = ranked ? (topk + 1) : 1;
  const int n_win = ranked ? ((rows + kRowsBlk - 1) / kRowsBlk) : 1;
  // PQ groups and the shared expert only read x. The next launch
  // consumes the PQ records, before shared down reuses that scratch.
  const int blocks = H / iqk::kQK;
  // Two 32-row windows split the PQ blocks, so each block is written once.
  const int pq_groups = pq ? (rows * blocks + n_win * 2 * KS - 1) / (n_win * 2 * KS) : 0;
  return q.parallel_for<SharedGateUpK<KS, NB, kR, STREAM>>(
      sycl::nd_range<2>({static_cast<size_t>(n_win), static_cast<size_t>(pq_groups + s_n) * (2 * KS)}, {1, static_cast<size_t>(2 * KS)}),
      [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
        esimd::slm_init<kSlmTotal>();
        const int win = static_cast<int>(it.get_group(0));
        const int group = static_cast<int>(it.get_group(1));
        const int lid = static_cast<int>(it.get_local_id(1));
        if (group < pq_groups) {
          const int i = (win * pq_groups + group) * (2 * KS) + lid;
          if (i < rows * blocks) quant_x_block<false>(x, pq, H, i / blocks, i % blocks);
          return;
        }
        const int j = group - pq_groups;
        const int proj = lid / KS, part = lid % KS;
        const int row0 = win * kRowsBlk;
        const int jt = s_lo + j;
        const int nt = proj * (SW / kW) + jt - w0;
        const int c0 = part * calls / KS, c1 = (part + 1) * calls / KS;
        const bf16 *xp = x + static_cast<size_t>(row0) * H;
        esimd::simd<float, NB * kAcc> acc;
        if constexpr (NB == 1) acc = moed::i8_dot_stream<kR, STREAM>(sgu, sgu_tiles, nt, xp, H, c0, c1);
        else acc = moed::i8_dot_blocks<NB, kR, STREAM>(sgu, sgu_tiles, nt, xp, H, c0, c1);

        if constexpr (KS == 1) {
          if (proj == 0) {
#pragma unroll
            for (int rr = 0; rr < kRowsBlk; ++rr)
              esimd::slm_block_store<float, kW>(static_cast<uint32_t>(rr * kW * sizeof(float)), acc.template select<kW, 1>(rr * kW).read());
          }
          esimd::barrier();
          if (proj == 1) {
            const esimd::simd<float, kW> sg16 = esimd::block_load<float, kW>(sgu_scale + (jt - w0) * kW);
            const esimd::simd<float, kW> su16 = esimd::block_load<float, kW>(sgu_scale + (SW / kW + jt - w0) * kW);
#pragma unroll
            for (int rr = 0; rr < kRowsBlk; ++rr) {
              if (row0 + rr >= rows) break;
              esimd::simd<float, kW> gs = esimd::slm_block_load<float, kW>(static_cast<uint32_t>(rr * kW * sizeof(float))) * sg16;
              esimd::simd<float, kW> us = acc.template select<kW, 1>(rr * kW).read() * su16;
              esimd::simd<float, kW> gb = esimd::simd<bf16, kW>(gs);
              esimd::simd<float, kW> ub = esimd::simd<bf16, kW>(us);
              act_clamp<kW>(gb, ub, clamp);
              const esimd::simd<bf16, kW> hv = gb * sigmoid_v<kW>(gb) * ub;
              const size_t entry = entry0 + static_cast<size_t>(row0 + rr) * entry_pitch;
              hv.copy_to(hbuf + entry * HW + jt * kW);
            }
          }
          return;
        }

#pragma unroll
        for (int rr = 0; rr < kRowsBlk; ++rr)
          esimd::slm_block_store<float, kW>(static_cast<uint32_t>((lid * kRowsBlk + rr) * kW * sizeof(float)), acc.template select<kW, 1>(rr * kW).read());
        esimd::barrier();

        if constexpr (kRowsBlk == 1) {
          esimd::simd<float, kW> gs(0.f);
          if (lid == 0) {
#pragma unroll
            for (int p = 0; p < KS; ++p) gs += esimd::slm_block_load<float, kW>(static_cast<uint32_t>(p * kW * sizeof(float)));
          } else if (lid == 1) {
            esimd::simd<float, kW> us(0.f);
#pragma unroll
            for (int p = 0; p < KS; ++p) us += esimd::slm_block_load<float, kW>(static_cast<uint32_t>((KS + p) * kW * sizeof(float)));
            esimd::slm_block_store<float, kW>(kSlmBase, us);
          }
          esimd::barrier();
          if (lid != 0 || row0 >= rows) return;
          esimd::simd<float, kW> us = esimd::slm_block_load<float, kW>(kSlmBase);
          gs *= esimd::block_load<float, kW>(sgu_scale + (jt - w0) * kW);
          us *= esimd::block_load<float, kW>(sgu_scale + (SW / kW + jt - w0) * kW);
          esimd::simd<float, kW> gb = esimd::simd<bf16, kW>(gs);
          esimd::simd<float, kW> ub = esimd::simd<bf16, kW>(us);
          act_clamp<kW>(gb, ub, clamp);
          const esimd::simd<bf16, kW> hv = gb * sigmoid_v<kW>(gb) * ub;
          const size_t entry = entry0 + static_cast<size_t>(row0) * entry_pitch;
          hv.copy_to(hbuf + entry * HW + jt * kW);
        } else {
          if (lid >= kRowsBlk) return;
          const esimd::simd<float, kW> sg16 = esimd::block_load<float, kW>(sgu_scale + (jt - w0) * kW);
          const esimd::simd<float, kW> su16 = esimd::block_load<float, kW>(sgu_scale + (SW / kW + jt - w0) * kW);
          for (int rr = lid; rr < kRowsBlk; rr += 2 * KS) {
            if (row0 + rr >= rows) break;
            esimd::simd<float, kW> gs(0.f), us(0.f);
#pragma unroll
            for (int p = 0; p < KS; ++p) {
              gs += esimd::slm_block_load<float, kW>(static_cast<uint32_t>((p * kRowsBlk + rr) * kW * sizeof(float)));
              us += esimd::slm_block_load<float, kW>(static_cast<uint32_t>(((KS + p) * kRowsBlk + rr) * kW * sizeof(float)));
            }
            gs *= sg16;
            us *= su16;
            esimd::simd<float, kW> gb = esimd::simd<bf16, kW>(gs);
            esimd::simd<float, kW> ub = esimd::simd<bf16, kW>(us);
            act_clamp<kW>(gb, ub, clamp);
            const esimd::simd<bf16, kW> hv = gb * sigmoid_v<kW>(gb) * ub;
            const size_t entry = entry0 + static_cast<size_t>(row0 + rr) * entry_pitch;
            hv.copy_to(hbuf + entry * HW + jt * kW);
          }
        }
      });
}

template <int NB, int kR, bool STREAM>
sycl::event shared_gate_up_by_ks(sycl::queue &q, const MoeShape &s, int rows, int kM, const bf16 *x, const MoeWeights &w, const MoeScratch &sc,
                                 int ks, uint8_t *pq) {
  if constexpr (NB == 1 && kR <= 4) {
    if (ks >= 32) return shared_gate_up_launch<32, NB, kR, STREAM>(q, s, rows, kM, x, w, sc, pq);
  }
  if constexpr (NB <= 2) {
    if (ks >= 16) return shared_gate_up_launch<16, NB, kR, STREAM>(q, s, rows, kM, x, w, sc, pq);
  }
  if (ks >= 8) return shared_gate_up_launch<8, NB, kR, STREAM>(q, s, rows, kM, x, w, sc, pq);
  if (ks >= 4) return shared_gate_up_launch<4, NB, kR, STREAM>(q, s, rows, kM, x, w, sc, pq);
  if constexpr (NB == 1 && kR <= 4) {
    if (ks >= 2) return shared_gate_up_launch<2, NB, kR, STREAM>(q, s, rows, kM, x, w, sc, pq);
  }
  return shared_gate_up_launch<1, NB, kR, STREAM>(q, s, rows, kM, x, w, sc, pq);
}

sycl::event dispatch_shared_gate_up(sycl::queue &q, const MoeShape &s, int rows, int kM, const bf16 *x, const MoeWeights &w, const MoeScratch &sc,
                                    int gu_ksplit, uint8_t *pq = nullptr) {
  const int s_n = (s.shared_inter / kW) / s.cards, calls = s.hidden / kKCall;
  auto pick = [&](int kR, int NB) { return gu_ksplit > 0 ? gu_ksplit : moed::shared_gu_auto_ks(s_n, calls, kR, NB); };
  if (rows <= 1) return shared_gate_up_by_ks<1, 1, true>(q, s, rows, kM, x, w, sc, pick(1, 1), pq);
  if (rows <= 2) return shared_gate_up_by_ks<1, 2, true>(q, s, rows, kM, x, w, sc, pick(2, 1), pq);
  if (rows <= 4) return shared_gate_up_by_ks<1, 4, true>(q, s, rows, kM, x, w, sc, pick(4, 1), pq);
  if (rows <= 8) return shared_gate_up_by_ks<1, 8, true>(q, s, rows, kM, x, w, sc, pick(8, 1), pq);
  // i8_dot_blocks shares each weight load across both eight-row chains.
  if (rows <= 16 && reinterpret_cast<uintptr_t>(w.shared_gu.w) % 16 == 0)
    return shared_gate_up_by_ks<2, 8, true>(q, s, rows, kM, x, w, sc, pick(8, 2), pq);
  if (rows <= 16) return shared_gate_up_by_ks<2, 8, false>(q, s, rows, kM, x, w, sc, pick(8, 2), pq);
  return shared_gate_up_by_ks<4, 8, false>(q, s, rows, kM, x, w, sc, pick(8, 4), pq);
}

// Preserve both BF16 rounding points and the order of the fused down path.
template <bool IL>
inline void swiglu_k32_values(esimd::simd<float, 32> gb, esimd::simd<float, 32> ub, float clamp,
                              esimd::simd<int32_t, 8> &codes, esimd::simd<float, 1> &scale) SYCL_ESIMD_FUNCTION {
  act_clamp<32>(gb, ub, clamp);
  const esimd::simd<bf16, 32> hv = gb * ub * sigmoid_v<32>(gb);
  const esimd::simd<float, 32> v = hv;
  iqk::iq_quant_v<1, IL>(v, codes, scale);
}

template <bool IL>
inline void swiglu_k32(const bf16 *gate, int inter_c, float clamp, esimd::simd<int32_t, 8> &codes,
                       esimd::simd<float, 1> &scale) SYCL_ESIMD_FUNCTION {
  esimd::simd<float, 32> gb = esimd::block_load<bf16, 32>(gate);
  esimd::simd<float, 32> ub = esimd::block_load<bf16, 32>(gate + inter_c);
  swiglu_k32_values<IL>(gb, ub, clamp, codes, scale);
}

template <int KS, int kTilesWg, int NB, int kR, bool STREAM>
sycl::event shared_down_launch(sycl::queue &q, const MoeShape &s, int rows, int kM, const MoeWeights &w, const MoeScratch &sc, int prep_ic) {
  constexpr int kAcc = kR * kW;
  constexpr int kRowsBlk = NB * kR;
  constexpr int kWgItems = kTilesWg * KS;
  const int H = s.hidden, SI = s.shared_inter, topk = s.topk, tiles = H / kW, HW = std::max(s.inter, SI);
  const int T = SI / kW, s_lo_all = s.card * T / s.cards, n_sh = T / s.cards, w0 = s.shared_w0(), s_lo = s_lo_all - w0;
  const int8_t *sdn = static_cast<const int8_t *>(w.shared_down.w);
  const float *sdn_scale = w.shared_down.scale;
  const int sdn_calls = w.shared_down.k / kKCall;
  bf16 *hbuf = sc.h;
  const MoeRoute *rt = sc.route;
  const float clamp = s.act_clamp;
  // Pack consecutive picks together. Each pick has nine live groups
  // on TP8 or eighteen on TP4, independent of the shared K split.
  const int groups = prep_ic / 32;
  const int records = rows * topk * groups;
  const int prep_wgs = (records + kWgItems - 1) / kWgItems;
  float *part = sc.partial;
  const bool ranked = kM > kStepRows32;
  const size_t entry0 = ranked ? static_cast<size_t>(topk) : static_cast<size_t>(kM) * topk * kM;
  const int entry_pitch = ranked ? (topk + 1) : 1;
  const int h_stride = entry_pitch * HW;
  const int n_win = ranked ? ((rows + kRowsBlk - 1) / kRowsBlk) : 1;
  const int tile_wgs = (tiles + kTilesWg - 1) / kTilesWg;
  return q.parallel_for<SharedDownK<KS, kTilesWg, NB, kR, STREAM>>(
      sycl::nd_range<2>({static_cast<size_t>(n_win), static_cast<size_t>(tile_wgs + prep_wgs) * kWgItems}, {1, static_cast<size_t>(kWgItems)}),
      [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
        if constexpr (KS > 1) esimd::slm_init<kTilesWg * KS * kRowsBlk * kW * sizeof(float)>();
        const int win = static_cast<int>(it.get_group(0));
        const int grp = static_cast<int>(it.get_group(1));
        const int lid = static_cast<int>(it.get_local_id(1));
        // The shared projection and routed K32 preparation use disjoint h
        // entries. Schedule both after gate/up and before routed down.
        if (grp >= tile_wgs) {
          const int task = (grp - tile_wgs) * kWgItems + lid;
          if (task >= records) return;
          const int pick = groups == 9 ? task / 9 : groups == 18 ? task / 18 : task / groups;
          const int r = pick / topk, j = pick % topk, g = task - pick * groups;
          if (j >= rt->row_n[r]) return;
          const int u = rt->row_slot[r][j];
          if (!rt->blob[u] || !(rt->mask[u] & (1u << r))) return;
          bf16 *hp = hbuf + (static_cast<size_t>(u) * kM + r) * HW;
          esimd::simd<int32_t, 8> codes;
          esimd::simd<float, 1> scale;
          swiglu_k32<false>(hp + g * 32, prep_ic, clamp, codes, scale);
          // [gate BF16][up BF16][codes I8][scales FP32] fits in the
          // existing row: 5.125 bytes/column vs >= 8 on TP4/TP8.
          auto *pq = reinterpret_cast<int32_t *>(hp + 2 * prep_ic);
          esimd::block_store<int32_t, 8>(pq + g * 8, codes);
          reinterpret_cast<float *>(pq + prep_ic / 4)[g] = scale[0];
          return;
        }
        const int tw = kTilesWg > 1 ? lid / KS : 0;
        const int pt = KS > 1 ? lid % KS : 0;
        const int t = grp * kTilesWg + tw;
        const bool active = (kTilesWg == 1) || (t < tiles);
        if constexpr (KS == 1 && kTilesWg > 1) {
          if (!active) return;
        }
        const int row0 = win * kRowsBlk;
        const bf16 *hp = hbuf + (entry0 + static_cast<size_t>(row0) * entry_pitch) * HW + w0 * kKCall;
        const int c0 = s_lo + pt * n_sh / KS, c1 = s_lo + (pt + 1) * n_sh / KS;
        esimd::simd<float, NB * kAcc> acc(0.f);
        if (active) {
          if constexpr (NB == 1) acc = moed::i8_dot_stream<kR, STREAM>(sdn, tiles, t, hp, h_stride, c0, c1, sdn_calls);
          else acc = moed::i8_dot_blocks<NB, kR, STREAM>(sdn, tiles, t, hp, h_stride, c0, c1, sdn_calls);
        }
        if constexpr (KS == 1) {
          const esimd::simd<float, kW> sc16 = esimd::block_load<float, kW>(sdn_scale + t * kW);
#pragma unroll
          for (int rr = 0; rr < kRowsBlk; ++rr) {
            if (row0 + rr >= rows) break;
            const esimd::simd<float, kW> v = acc.template select<kW, 1>(rr * kW).read() * sc16;
            const size_t entry = entry0 + static_cast<size_t>(row0 + rr) * entry_pitch;
            v.copy_to(part + entry * H + t * kW);
          }
          return;
        }
        const uint32_t slm_tw = static_cast<uint32_t>(tw * KS * kRowsBlk * kW * sizeof(float));
        if (active) {
#pragma unroll
          for (int rr = 0; rr < kRowsBlk; ++rr)
            esimd::slm_block_store<float, kW>(slm_tw + static_cast<uint32_t>((pt * kRowsBlk + rr) * kW * sizeof(float)),
                                              acc.template select<kW, 1>(rr * kW).read());
        }
        esimd::barrier();
        if (!active || pt >= kRowsBlk) return;
        const esimd::simd<float, kW> sc16 = esimd::block_load<float, kW>(sdn_scale + t * kW);
        for (int rr = pt; rr < kRowsBlk; rr += KS) {
          if (row0 + rr >= rows) break;
          esimd::simd<float, kW> sum(0.f);
#pragma unroll
          for (int p = 0; p < KS; ++p)
            sum += esimd::slm_block_load<float, kW>(slm_tw + static_cast<uint32_t>((p * kRowsBlk + rr) * kW * sizeof(float)));
          sum *= sc16;
          const size_t entry = entry0 + static_cast<size_t>(row0 + rr) * entry_pitch;
          sum.copy_to(part + entry * H + t * kW);
        }
      });
}

template <int NB, int kR, bool STREAM>
sycl::event shared_down_by_ks(sycl::queue &q, const MoeShape &s, int rows, int kM, const MoeWeights &w, const MoeScratch &sc, int ks, int prep_ic) {
  if constexpr (NB == 1) {
    if constexpr (kR <= 4) {
      if (ks >= 8) return shared_down_launch<8, 2, NB, kR, STREAM>(q, s, rows, kM, w, sc, prep_ic);
    }
    if (ks >= 6) return shared_down_launch<6, 4, NB, kR, STREAM>(q, s, rows, kM, w, sc, prep_ic);
    if (ks >= 4) return shared_down_launch<4, 4, NB, kR, STREAM>(q, s, rows, kM, w, sc, prep_ic);
    if (ks >= 3) return shared_down_launch<3, 4, NB, kR, STREAM>(q, s, rows, kM, w, sc, prep_ic);
    if (ks >= 2) return shared_down_launch<2, 8, NB, kR, STREAM>(q, s, rows, kM, w, sc, prep_ic);
    return shared_down_launch<1, 16, NB, kR, STREAM>(q, s, rows, kM, w, sc, prep_ic);
  } else {
    if constexpr (NB == 2) {
      if (ks >= 4) return shared_down_launch<4, 1, NB, kR, STREAM>(q, s, rows, kM, w, sc, prep_ic);
    }
    // At 9..16 rows, pack the three-way split into 12-item groups.
    // Four independent tiles occupy 4 * 3 * 16 * 16 * 4 = 12 KiB.
    if (ks >= 3) return shared_down_launch<3, NB == 2 ? 4 : 1, NB, kR, STREAM>(q, s, rows, kM, w, sc, prep_ic);
    if (ks >= 2) return shared_down_launch<2, 1, NB, kR, STREAM>(q, s, rows, kM, w, sc, prep_ic);
    return shared_down_launch<1, 1, NB, kR, STREAM>(q, s, rows, kM, w, sc, prep_ic);
  }
}

sycl::event dispatch_shared_down(sycl::queue &q, const MoeShape &s, int rows, int kM, const MoeWeights &w, const MoeScratch &sc, int dn_ksplit, int prep_ic = 0) {
  const int tiles = s.hidden / kW, n_sh = (s.shared_inter / kW) / s.cards;
  auto pick = [&](int kR, int NB) { return dn_ksplit > 0 ? dn_ksplit : moed::shared_down_auto_ks(tiles, n_sh, kR, NB); };
  if (rows <= 1) return shared_down_by_ks<1, 1, true>(q, s, rows, kM, w, sc, pick(1, 1), prep_ic);
  if (rows <= 2) return shared_down_by_ks<1, 2, true>(q, s, rows, kM, w, sc, pick(2, 1), prep_ic);
  if (rows <= 4) return shared_down_by_ks<1, 4, true>(q, s, rows, kM, w, sc, pick(4, 1), prep_ic);
  if (rows <= 8) return shared_down_by_ks<1, 8, true>(q, s, rows, kM, w, sc, pick(8, 1), prep_ic);
  if (rows <= 16 && reinterpret_cast<uintptr_t>(w.shared_down.w) % 16 == 0)
    return shared_down_by_ks<2, 8, true>(q, s, rows, kM, w, sc, pick(8, 2), prep_ic);
  if (rows <= 16) return shared_down_by_ks<2, 8, false>(q, s, rows, kM, w, sc, pick(8, 2), prep_ic);
  return shared_down_by_ks<4, 8, false>(q, s, rows, kM, w, sc, pick(8, 4), prep_ic);
}

// ---- persistent B=1 fused MoE (IQ routed + shared) and wide R=2..64 IQ verify kernels ----------
namespace iq_wide {

using esimd::simd;

constexpr int kIqSMax = 16;
constexpr int kIqDnItems = 32;
constexpr int kMaxMr = 8;

template <int N>
inline simd<uint32_t, N> load_c(const uint32_t *p) SYCL_ESIMD_FUNCTION {
  constexpr int P = N >= 64 ? 64 : N >= 32 ? 32 : N >= 16 ? 16 : 8;
  static_assert(N % 8 == 0, "iq_wide::load_c: whole 8-dword blocks");
  simd<uint32_t, N> v;
  v.template select<P, 1>(0) = esimd::block_load<uint32_t, P>(p);
  if constexpr (N > P) v.template select<N - P, 1>(P) = load_c<N - P>(p + P);
  return v;
}

template <int N>
inline void store_u32(uint32_t *p, simd<uint32_t, N> v) SYCL_ESIMD_FUNCTION {
  constexpr int P = N >= 64 ? 64 : N >= 32 ? 32 : N >= 16 ? 16 : 8;
  static_assert(N % 8 == 0, "iq_wide::store_u32: whole 8-dword blocks");
  esimd::block_store<uint32_t, P>(p, v.template select<P, 1>(0).read());
  if constexpr (N > P) store_u32<N - P>(p + P, v.template select<N - P, 1>(P).read());
}

struct Pq {
  const uint8_t *base = nullptr;
  size_t rstride = 0;
  uint32_t doff = 0;
};

template <int NB>
inline void pq_load(const Pq &pq, size_t row, int sb0, simd<int32_t, NB * 64> &q, simd<float, NB * 8> &d) SYCL_ESIMD_FUNCTION {
  const uint8_t *rp = pq.base + row * pq.rstride;
  simd<uint32_t, NB * 64> qv = load_c<NB * 64>(reinterpret_cast<const uint32_t *>(rp + static_cast<size_t>(sb0) * iqk::kQK));
  simd<uint32_t, NB * 8> dv = load_c<NB * 8>(reinterpret_cast<const uint32_t *>(rp + pq.doff + static_cast<size_t>(sb0) * 32));
  q = qv.template bit_cast_view<int32_t>();
  d = dv.template bit_cast_view<float>();
}

template <typename DEC>
constexpr bool kHasMin = std::is_same_v<DEC, iqk::DecQ4k>;

template <int N>
inline simd<float, N * 8> group_sums(simd<int32_t, N * 64> &aq, simd<float, N * 8> &ad) SYCL_ESIMD_FUNCTION {
  simd<float, N * 8> s;
#pragma unroll
  for (int i = 0; i < N; ++i) {
    const simd<int32_t, 64> a = aq.template select<64, 1>(i * 64);
    simd<int32_t, 64> p = esimd::dp4a<int32_t, int32_t, int32_t, int32_t, 64>(simd<int32_t, 64>(0), simd<int32_t, 64>(0x01010101), a);
    simd<int32_t, 32> p2 = p.template select<32, 2>(0) + p.template select<32, 2>(1);
    simd<int32_t, 16> p4 = p2.template select<16, 2>(0) + p2.template select<16, 2>(1);
    const simd<int32_t, 8> p8 = p4.template select<8, 2>(0) + p4.template select<8, 2>(1);
    s.template select<8, 1>(i * 8) = simd<float, 8>(p8) * ad.template select<8, 1>(i * 8);
  }
  return s;
}

// One 256-weight block for each output row. Share the alignment and
// Q4_K minimum correction between singleton and wider passes.
template <typename DEC, int LK, int SG, int R, int MR, bool Stream = false>
inline void dp4a_block(iqk::IqTile wp, uint32_t row_bytes, simd<int32_t, MR * 64> &aq_b,
                       simd<float, MR * 8> &ad_b, iqk::IqCtx &ctx, simd<float, MR * R * 8> &acc, int sb, float zero) SYCL_ESIMD_FUNCTION {
#pragma clang fp reassociate(off)
  constexpr bool kNeedAlign2 = (DEC::BX % 4) != 0;
  constexpr int NW1 = (DEC::BX + 3) / 4;
  if constexpr (DEC::kType == IqType::q3_k || DEC::kType == IqType::iq3_s) {
    if (iqk::iq_compact_down<DEC>(row_bytes)) {
      const auto *rows = wp.p - sb * DEC::BX;
#pragma nounroll
      for (int r = 0; r < R; ++r) {
        simd<int32_t, 64> w;
        simd<float, DEC::NS> sc;
        iqk::iq_compact_weights<DEC, LK, SG>(rows + r * row_bytes, row_bytes, sb, ctx, w, sc);
        iqk::iq_dot<DEC, 1, R, MR>(w, sc, aq_b, ad_b, r, 0, zero, acc);
      }
      return;
    }
  }
  if constexpr (DEC::kType == IqType::mxfp4) {
    // R consecutive, R-aligned rows share a directory entry. Decode
    // straight from the panel instead of rebuilding 17-byte GGUF blocks.
    static_assert(mxgpu::kRows % R == 0);
    if (wp.packed) {
      auto panel = iqk::mx_panel(wp, row_bytes, sb);
      const uint32_t left = row_bytes / 17 - sb * 8;
#pragma nounroll
      for (int r = 0; r < R; ++r) {
        simd<uint32_t, 32> raw;
        simd<uint32_t, 8> exponents;
        iqk::mx_panel_load<false, Stream>(panel, left, raw, exponents);
        panel.first += panel.width;
        const auto w = iqk::mx_panel_weights(raw);
        iqk::iq_dot<DEC, 1, R, MR>(w, iqk::mx_half_scales(exponents), aq_b, ad_b, r, 0, zero, acc);
      }
      return;
    }
  }
  simd<float, MR * 8> asum_b;
  if constexpr (kHasMin<DEC>) asum_b = group_sums<MR>(aq_b, ad_b);
#pragma nounroll
  for (int r = 0; r < R; ++r) {
    uint32_t off2 = 0;
    simd<uint32_t, NW1> raw1;
    if constexpr (DEC::kType == IqType::mxfp4) {
      raw1 = iqk::iq_load_mx<1, Stream>(wp.p + static_cast<size_t>(r) * row_bytes, row_bytes - sb * 136);
    } else {
      const uint8_t *bp = wp.p + static_cast<size_t>(r) * row_bytes;
      if constexpr (kNeedAlign2) off2 = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(bp) & 2u);
      raw1 = iqk::iq_load<NW1, Stream>(reinterpret_cast<const uint32_t *>(bp - off2));
    }
    auto x8 = raw1.template bit_cast_view<uint8_t>();
    auto x16 = raw1.template bit_cast_view<uint16_t>();
    simd<int32_t, 64> w;
    simd<float, DEC::NS> sc;
    if constexpr (kNeedAlign2) {
      if (off2) DEC::template weights<LK, SG>(x8, x16, 2, ctx, w, sc);
      else DEC::template weights<LK, SG>(x8, x16, 0, ctx, w, sc);
    } else {
      DEC::template weights<LK, SG>(x8, x16, 0, ctx, w, sc);
    }
    iqk::iq_dot<DEC, 1, R, MR>(w, sc, aq_b, ad_b, r, 0, zero, acc);
    if constexpr (kHasMin<DEC>) {
      const simd<float, 8> mn = DEC::mins(x8, x16, 0);
#pragma unroll
      for (int m = 0; m < MR; ++m) {
        auto dst = acc.template select<8, 1>((m * R + r) * 8);
        dst = iqk::iq_mad<8>(-mn, asum_b.template select<8, 1>(m * 8).read(), dst.read());
      }
    }
  }
}

// Bit-reversed binary-tree reduction over 8 scale groups (identical order to b075a3be), parameterized by MR.
template <typename DEC, int LK, int SG, int NB, int MR>
inline simd<float, MR * 16> dpas_rows(iqk::IqTile wp, uint32_t stride, iqk::IqCtx &ctx, const Pq &pq,
                                      const size_t (&src_row)[MR], int s, float zero, int first = 0, int end = 0) SYCL_ESIMD_FUNCTION {
#pragma clang fp reassociate(off)
  constexpr int N = MR * 16;
  const simd<uint32_t, 16> offsets(0, stride);
  const auto panel = iqk::iq_tile_panel<DEC>(wp, stride, s * NB);
  iqk::iq_tile_prefetch<DEC, NB>(wp, panel, stride);
  simd<uint32_t, MR> row_at;
#pragma unroll
  for (int m = 0; m < MR; ++m) row_at[m] = static_cast<uint32_t>(src_row[m] * pq.rstride);
  simd<float, N> pair(0.f), quad(0.f), half(0.f), sum(0.f);
#pragma nounroll
  for (int i = 0; i < 8; ++i) {
    const int g = ((i & 1) << 2) | (i & 2) | (i >> 2);
    sum = zero;
#pragma nounroll
    for (int b = 0; b < NB; ++b) {
      const auto block = wp.block(b, DEC::BX);
      const int sb = s * NB + b, group = sb * 8 + g;
      if constexpr (iqk::kStreamIq<DEC>) {
        if (end && (group < first || group >= end)) continue;
      }
      if constexpr (DEC::kType == IqType::mxfp4) {
        if (static_cast<uint32_t>(group * 17) >= stride) continue;
      }
      simd<uint32_t, MR * 8> a;
#pragma unroll
      for (int m = 0; m < MR; ++m) {
        const uint8_t *rp = pq.base + src_row[m] * pq.rstride;
        a.template select<8, 1>(m * 8) = load_c<8>(reinterpret_cast<const uint32_t *>(rp + group * 32));
      }
      const auto *scales = reinterpret_cast<const float *>(pq.base + pq.doff);
      const simd<float, MR> dy = esimd::gather<float, MR, 1>(scales + group, row_at);
      iqk::iq_dpas_group<DEC, LK, SG, MR>(block, panel.block(b), offsets, g, stride, sb, ctx, a, dy, zero, sum);
    }
    if (!(i & 1)) {
      pair = sum;
    } else if (!(i & 2)) {
      quad = pair + sum;
    } else {
      sum = quad + (pair + sum);
      if (i == 3) half = sum;
    }
  }
  return half + sum;
}

// Signed-DPAS row accumulator reading quantized int8 activations & scales from SLM
// (populated by down_swiglu_quant_prologue). Bit-identical reduction order to dpas_rows.
template <typename DEC, int LK, int SG, int NB, int MR, uint32_t kSlmCodes, uint32_t kSlmScales>
inline simd<float, MR * 16> dpas_rows_slm(iqk::IqTile wp, uint32_t stride, iqk::IqCtx &ctx, int live_mr,
                                          int first, int count, float zero) SYCL_ESIMD_FUNCTION {
#pragma clang fp reassociate(off)
  constexpr int N = MR * 16;
  constexpr int kGroups = NB * 8;
  const simd<uint32_t, 16> offsets(0, stride);
  const auto panel = iqk::iq_tile_panel<DEC>(wp, stride, 0);
  iqk::iq_tile_prefetch<DEC, NB>(wp, panel, stride);
  // The slots past live_mr repeat the last live row.
  simd<uint32_t, MR> slot(0, 1);
  slot.merge(static_cast<uint32_t>(live_mr - 1), slot >= static_cast<uint32_t>(live_mr));
  const simd<uint32_t, MR> scale_at = kSlmScales + slot * static_cast<uint32_t>(kGroups * 4);
  simd<float, N> pair(0.f), quad(0.f), half(0.f), sum(0.f);
#pragma nounroll
  for (int i = 0; i < 8; ++i) {
    const int g = ((i & 1) << 2) | (i & 2) | (i >> 2);
    sum = zero;
#pragma nounroll
    for (int b = 0; b < NB; ++b) {
      const auto block = wp.block(b, DEC::BX);
      const int group = b * 8 + g;
      if constexpr (iqk::kStreamIq<DEC>) {
        if (group < first || group >= first + count) continue;
      }
      simd<uint32_t, MR * 8> a;
#pragma unroll
      for (int m = 0; m < MR; ++m) {
        const int mr = m < live_mr ? m : (live_mr - 1);
        const int slot_g = mr * kGroups + group;
        a.template select<8, 1>(m * 8) = esimd::slm_block_load<uint32_t, 8>(kSlmCodes + static_cast<uint32_t>(slot_g * 32));
      }
      const simd<uint32_t, MR> at = scale_at + static_cast<uint32_t>(group * 4);
      const simd<float, MR> dy = esimd::slm_gather<float, MR, 1>(at);
      iqk::iq_dpas_group<DEC, LK, SG, MR>(block, panel.block(b), offsets, g, stride, b, ctx, a, dy, zero, sum);
    }
    if (!(i & 1)) {
      pair = sum;
    } else if (!(i & 2)) {
      quad = pair + sum;
    } else {
      sum = quad + (pair + sum);
      if (i == 3) half = sum;
    }
  }
  return half + sum;
}

// Stage live K32 records in native group order. Only SLM has padding.
// B=1 and ranked passes still fuse the quantizer into this prologue.
template <bool IL, int NB, int MR, uint32_t kSlmCodes, uint32_t kSlmScales, bool Prepared = false>
inline void down_swiglu_quant_prologue(const bf16 *hbuf, int HW, int inter_c, int hoff, float clamp,
                                       const size_t (&entry)[MR], int live_mr, int lid, int items) SYCL_ESIMD_FUNCTION {
  constexpr int kGroups = NB * 8;
  const int g_first = hoff / 32;
  const int g_end = (hoff + inter_c) / 32;
  const int total_g = live_mr * kGroups;
  for (int idx = lid; idx < total_g; idx += items) {
    const int m = idx / kGroups;
    const int g = idx - m * kGroups;
    const uint32_t q_off = kSlmCodes + static_cast<uint32_t>((m * kGroups + g) * 32);
    const uint32_t d_off = kSlmScales + static_cast<uint32_t>((m * kGroups + g) * 4);
    if (g < g_first || g >= g_end) {
      esimd::slm_block_store<uint32_t, 8>(q_off, simd<uint32_t, 8>(0u));
      esimd::slm_scalar_store<float>(d_off, 0.f);
    } else {
      const int col = (g - g_first) * 32;
      const bf16 *hp = hbuf + entry[m] * HW;
      simd<int32_t, 8> qv;
      simd<float, 1> dv;
      if constexpr (Prepared) {
        // The producer already used the down decoder's lane order.
        const auto *pq = reinterpret_cast<const int32_t *>(hp + 2 * inter_c);
        qv = esimd::block_load<int32_t, 8>(pq + col / 4);
        dv[0] = reinterpret_cast<const float *>(pq + inter_c / 4)[g - g_first];
      } else {
        swiglu_k32<IL>(hp + col, inter_c, clamp, qv, dv);
      }
      esimd::slm_block_store<uint32_t, 8>(q_off, qv.template bit_cast_view<uint32_t>().read());
      esimd::slm_scalar_store<float>(d_off, dv[0]);
    }
  }
  esimd::barrier();
}

// The wide kernels load activations from the group tile. Small groups
// assign each record to one item, which reads directly from cached PQ.
// Feed the same K32 to eight output columns. Keep iq_dot's original
// integer tree, scale rounding, Q3_K half order and explicit FP32 FMA.
template <typename DEC, int NB, int MR, uint32_t Codes, uint32_t Scales, bool Global = false>
inline void down_k32_dot(simd<int32_t, 64> w, simd<float, DEC::NS> sc, int group, float zero,
                         simd<float, MR * 8> &sum,
                         const Pq &pq = {}, const size_t *entries = nullptr) SYCL_ESIMD_FUNCTION {
#pragma unroll
  for (int m = 0; m < MR; ++m) {
    const uint32_t slot = m * NB * 8 + group;
    simd<int32_t, 8> q;
    float scale;
    if constexpr (Global) {
      const auto *rp = pq.base + entries[m] * pq.rstride;
      q = esimd::block_load<int32_t, 8>(reinterpret_cast<const int32_t *>(rp) + group * 8);
      scale = reinterpret_cast<const float *>(rp + pq.doff)[group];
    } else {
      q = esimd::slm_block_load<int32_t, 8>(Codes + slot * 32);
      scale = esimd::slm_scalar_load<float>(Scales + slot * 4);
    }
    simd<int32_t, 64> aq;
#pragma unroll
    for (int j = 0; j < 8; ++j) aq.template select<8, 1>(j * 8) = q;
    simd<float, 8> ad(scale);
    auto dst = sum.template select<8, 1>(m * 8);
    simd<float, 8> v = dst.read();
    iqk::iq_dot<DEC, 1, 1, 1>(w, sc, aq, ad, 0, 0, zero, v);
    dst = v;
  }
}

// Visit the same eight reduction lanes as dpas_rows_slm, in bit-reversed
// order. The live interval can start inside the first native super-block.
// Keep just one decoded K32 across eight columns live at a time.
template <typename DEC, int LK, int SG, int NB, int MR, uint32_t Codes, uint32_t Scales, bool Global = false>
inline simd<float, MR * 8> down_3bit_live(const uint8_t *rows, uint32_t stride, int first, int count, float zero,
                                          iqk::IqCtx &ctx, const Pq &pq = {}, const size_t *entries = nullptr) SYCL_ESIMD_FUNCTION {
#pragma clang fp reassociate(off)
  static_assert(Global || DEC::kType == IqType::iq3_s || DEC::kType == IqType::q3_k,
                "Wide K32 gathers require a compact down format");
  constexpr bool kHeld = DEC::kType == IqType::q3_k && (NB == 2 || NB == 3);  // the two compact shapes
  iqk::Q3kDownRows<kHeld ? NB : 2> held;
  if constexpr (kHeld) held.load(rows);
  simd<float, MR * 8> pair(0.f), quad(0.f), half(0.f), sum(0.f);
#pragma nounroll
  for (int i = 0; i < 8; ++i) {
    const int g = ((i & 1) << 2) | (i & 2) | (i >> 2);
    sum = zero;
#pragma nounroll
    for (int b = 0; b < NB; ++b) {
      const int group = b * 8 + g, j = group - first;
      if (j < 0 || j >= count) continue;
      simd<int32_t, 64> w;
      simd<float, DEC::NS> sc;
      if constexpr (kHeld) held.group(b, j, w, sc);
      else iqk::iq_down_k32<DEC, LK, SG>(rows, stride, b, g, j, ctx, w, sc);
      down_k32_dot<DEC, NB, MR, Codes, Scales, Global>(w, sc, group, zero, sum, pq, entries);
    }
    if (!(i & 1)) pair = sum;
    else if (!(i & 2)) quad = pair + sum;
    else {
      sum = quad + (pair + sum);
      if (i == 3) half = sum;
    }
  }
  return half + sum;
}

// One K32 group g after the last full super-block, a lane per column.
template <typename DEC, int NB, int MR, uint32_t Codes, uint32_t Scales, bool Global>
inline void down_mx_tail_dot(simd<uint32_t, 32> raw, simd<uint32_t, 8> e, int g, float zero, simd<float, MR * 64> &acc,
                             const Pq &pq, const size_t *entries) SYCL_ESIMD_FUNCTION {
  simd<float, MR * 8> sum;
#pragma unroll
  for (int m = 0; m < MR; ++m) sum.template select<8, 1>(m * 8) = acc.template select<8, 8>(m * 64 + g);
  down_k32_dot<DEC, NB, MR, Codes, Scales, Global>(iqk::mx_panel_weights(raw), iqk::mx_half_scales(e), (NB - 1) * 8 + g, zero, sum, pq,
                                                   entries);
#pragma unroll
  for (int m = 0; m < MR; ++m) acc.template select<8, 8>(m * 64 + g) = sum.template select<8, 1>(m * 8);
}

// For native 9/18-block MX rows combine the last one/two K32 groups from
// eight columns into one/two full vectors. Only read live codes and
// exponents. The preceding full super-blocks retain their block loads.
template <typename DEC, int NB, int MR, uint32_t Codes, uint32_t Scales, bool Global = false>
inline void down_mx_tail(iqk::IqTile wp, uint32_t stride, float zero, simd<float, MR * 64> &acc,
                          const Pq &pq = {}, const size_t *entries = nullptr) SYCL_ESIMD_FUNCTION {
  static_assert(NB == 2 || NB == 3);
  constexpr int sb = NB - 1;
#pragma unroll
  for (int g = 0; g < NB - 1; ++g) {
    simd<uint32_t, 32> raw;
    const uint8_t *p = wp.p + 136 * sb + g * 17;
    simd<uint32_t, 8> e = esimd::gather<uint8_t, 8>(p, simd<uint32_t, 8>(0, stride));
    const simd<uint32_t, 32> lane(0, 1);
    const simd<uint32_t, 32> off = (lane >> 4) * stride + (lane & 15u);
#pragma unroll
    for (int j = 0; j < 4; ++j)
      raw.template bit_cast_view<uint8_t>().template select<32, 1>(32 * j) =
          esimd::gather<uint8_t, 32>(p + 1 + 2 * j * stride, off);
    down_mx_tail_dot<DEC, NB, MR, Codes, Scales, Global>(raw, e, g, zero, acc, pq, entries);
  }
}

// The activations of super-block b for each row of the pass.
template <int NB, int MR, uint32_t Codes, uint32_t Scales, bool Global>
inline void down_activations(int b, simd<int32_t, MR * 64> &aq, simd<float, MR * 8> &ad, const Pq &pq,
                             const size_t *entries) SYCL_ESIMD_FUNCTION {
#pragma unroll
  for (int m = 0; m < MR; ++m) {
    if constexpr (Global) {
      simd<int32_t, 64> q;
      simd<float, 8> d;
      pq_load<1>(pq, entries[m], b, q, d);
      aq.template select<64, 1>(m * 64) = q;
      ad.template select<8, 1>(m * 8) = d;
    } else {
      const auto block = static_cast<uint32_t>(m * NB + b);
      aq.template select<64, 1>(m * 64) = esimd::slm_block_load<int32_t, 64>(Codes + block * 256);
      ad.template select<8, 1>(m * 8) = esimd::slm_block_load<float, 8>(Scales + block * 32);
    }
  }
}

// Eight packed MXFP4 down rows of a TP8 (NB = 2) or TP4 (NB = 3) shard. In
// a panel their codes are contiguous, and so are their exponent indexes.
// Read all of them before the first dot, so the thread waits for DRAM once.
// One load per row makes it wait 8 times per super-block. The codes take 18
// GRFs at TP8 and 36 at TP4. The sums and their order are dp4a_block's.
template <typename DEC, int NB, int MR, uint32_t Codes, uint32_t Scales, bool Global>
inline void down_mx_panel(iqk::IqTile wp, uint32_t stride, float zero, simd<float, MR * 64> &acc, const Pq &pq,
                          const size_t *entries) SYCL_ESIMD_FUNCTION {
#pragma clang fp reassociate(off)
  static_assert(NB == 2 || NB == 3);
  constexpr int kWidth = 9 * (NB - 1), kGroups = 8 * kWidth, kRest = kGroups % 32;  // K32 groups per row, in eight rows
  const auto panel = iqk::mx_panel(wp, stride, 0);
  simd<uint32_t, 4 * kGroups> codes = iqk::iq_load_rows<4 * kGroups>(reinterpret_cast<const uint32_t *>(panel.codes) + 4 * panel.first);
  simd<uint8_t, kGroups> exponents;
#pragma unroll
  for (int i = 0; i + 32 <= kGroups; i += 32)
    exponents.template select<32, 1>(i) = simd<uint8_t, 32>(iqk::mx_scales<32>(panel, simd<uint32_t, 32>(panel.first + i, 1)));
  exponents.template select<kRest, 1>(kGroups - kRest) =
      simd<uint8_t, kRest>(iqk::mx_scales<kRest>(panel, simd<uint32_t, kRest>(panel.first + kGroups - kRest, 1)));
#pragma nounroll
  for (int b = 0; b < NB - 1; ++b) {
    simd<int32_t, MR * 64> aq_b;
    simd<float, MR * 8> ad_b;
    down_activations<NB, MR, Codes, Scales, Global>(b, aq_b, ad_b, pq, entries);
#pragma nounroll
    for (int r = 0; r < 8; ++r) {
      const simd<uint32_t, 32> raw = codes.template select<32, 1>(r * kWidth * 4 + b * 32);
      const simd<uint32_t, 8> e = simd<uint8_t, 8>(exponents.template select<8, 1>(r * kWidth + b * 8));
      iqk::iq_dot<DEC, 1, 8, MR>(iqk::mx_panel_weights(raw), iqk::mx_half_scales(e), aq_b, ad_b, r, 0, zero, acc);
    }
  }
#pragma unroll
  for (int g = 0; g < NB - 1; ++g) {
    simd<uint32_t, 32> raw;
#pragma unroll
    for (int r = 0; r < 8; ++r) raw.template select<4, 1>(4 * r) = codes.template select<4, 1>((r * kWidth + 8 * (NB - 1) + g) * 4);
    const simd<uint32_t, 8> e = simd<uint8_t, 8>(exponents.template select<8, kWidth>(8 * (NB - 1) + g));
    down_mx_tail_dot<DEC, NB, MR, Codes, Scales, Global>(raw, e, g, zero, acc, pq, entries);
  }
}

// A single decoded weight block feeds both live rows. Only one block
// of activations per row is resident, independent of the TP shard size.
template <typename DEC, int LK, int SG, int NB, int R, uint32_t kSlmCodes, uint32_t kSlmScales, int MR = 1, bool Global = false>
inline simd<float, MR * R> dp4a_down_rows(iqk::IqTile wp, uint32_t row_bytes, float zero, iqk::IqCtx &ctx,
                                          const Pq &pq = {}, const size_t *entries = nullptr) SYCL_ESIMD_FUNCTION {
#pragma clang fp reassociate(off)
  simd<float, MR * R * 8> acc(zero);
  constexpr bool mx = DEC::kType == IqType::mxfp4 && R == 8 && (NB == 2 || NB == 3);
  const bool tail = mx && row_bytes == 17 * 9 * (NB - 1);
  if constexpr (mx) {
    if (wp.packed) {
      down_mx_panel<DEC, NB, MR, kSlmCodes, kSlmScales, Global>(wp, row_bytes, zero, acc, pq, entries);
      return iqk::half_sum<MR * R, 2>(iqk::half_sum<MR * R, 4>(iqk::half_sum<MR * R, 8>(acc)));
    }
  }
#pragma nounroll
  for (int b = 0; b < NB - int(tail); ++b) {
    simd<int32_t, MR * 64> aq_b;
    simd<float, MR * 8> ad_b;
    down_activations<NB, MR, kSlmCodes, kSlmScales, Global>(b, aq_b, ad_b, pq, entries);
    dp4a_block<DEC, LK, SG, R, MR, Global && MR == 1>(wp.block(b, DEC::BX), row_bytes, aq_b, ad_b, ctx, acc, b, zero);
  }
  if constexpr (mx) {
    if (tail) down_mx_tail<DEC, NB, MR, kSlmCodes, kSlmScales, Global>(wp, row_bytes, zero, acc, pq, entries);
  }
  return iqk::half_sum<MR * R, 2>(iqk::half_sum<MR * R, 4>(iqk::half_sum<MR * R, 8>(acc)));
}

// Per-super-block streaming DP4A row accumulator reading pre-quantized row-0 activations from Pq.
template <typename DEC, int LK, int SG, int NB, int R, bool Stream = false>
inline simd<float, R> dp4a_rows_stream_pq(iqk::IqTile wp, uint32_t row_bytes, const Pq &pq, size_t src_row, int s_idx,
                                          float zero, iqk::IqCtx &ctx) SYCL_ESIMD_FUNCTION {
#pragma clang fp reassociate(off)
  simd<float, R * 8> acc(zero);
#pragma nounroll
  for (int b = 0; b < NB; ++b) {
    simd<int32_t, 64> aq_b;
    simd<float, 8> ad_b;
    pq_load<1>(pq, src_row, s_idx * NB + b, aq_b, ad_b);
    dp4a_block<DEC, LK, SG, R, 1, Stream>(wp.block(b, DEC::BX), row_bytes, aq_b, ad_b, ctx, acc, s_idx * NB + b, zero);
  }
  return iqk::half_sum<R, 2>(iqk::half_sum<R, 4>(iqk::half_sum<R, 8>(acc)));
}

// 1-super-block streaming DP4A for B1FusedGateUpK reusing register-resident quantized x across stolen tasks.
template <typename DEC, int LK, int SG>
inline simd<float, 8> b1_dp4a_stream2(iqk::IqTile wp, uint32_t row_bytes, int sb0, simd<int32_t, 64> &aq0, simd<float, 8> &ad0,
                                      simd<int32_t, 64> &aq1, simd<float, 8> &ad1, float zero,
                                      iqk::IqCtx &ctx) SYCL_ESIMD_FUNCTION {
#pragma clang fp reassociate(off)
  simd<float, 8 * 8> acc(zero);
#pragma nounroll
  for (int b = 0; b < 2; ++b) {
    simd<int32_t, 64> &aq_b = (b == 0) ? aq0 : aq1;
    simd<float, 8> &ad_b = (b == 0) ? ad0 : ad1;
    dp4a_block<DEC, LK, SG, 8, 1>(wp.block(b, DEC::BX), row_bytes, aq_b, ad_b, ctx, acc, sb0 + b, zero);
  }
  return iqk::half_sum<8, 2>(iqk::half_sum<8, 4>(iqk::half_sum<8, 8>(acc)));
}

inline void zero_h_pad(bf16 *hp, int h_pad, int pad_at, uint32_t pad64, uint32_t pad32) SYCL_ESIMD_FUNCTION {
  for (int z = 0; z < h_pad; z += 128) esimd::block_store<uint32_t, 64>(reinterpret_cast<uint32_t *>(hp + pad_at + z), simd<uint32_t, 64>(0u));
  for (uint32_t zm = pad64; zm; zm &= zm - 1u)
    esimd::block_store<uint32_t, 32>(reinterpret_cast<uint32_t *>(hp + __builtin_ctz(zm) * 64), simd<uint32_t, 32>(0u));
  for (uint32_t zm = pad32; zm; zm &= zm - 1u)
    esimd::block_store<uint32_t, 16>(reinterpret_cast<uint32_t *>(hp + __builtin_ctz(zm) * 32), simd<uint32_t, 16>(0u));
}

// ---- Persistent B=1 fused gate_up (IQ routed + shared, pk_moe #39, raw bf16 gate|up for #37) ----
template <typename DEC>
class B1FusedGateUpK;

template <typename DEC>
sycl::event b1_fused_gate_up(sycl::queue &q, const MoeShape &s, int kM, const bf16 *x, const MoeWeights &w, const MoeScratch &sc,
                             int live_r, bool use_steal_gu, bool split_moe) {
  constexpr int LK = iqk::iq_lookup_mode<DEC, true>(), SG = 2;
  constexpr int kTab = LK == 3 ? DEC::kTableBytes : 0;
  // The separate shared kernel can use 32 K partitions, even when the
  // routed kernel has only ten. Preserve those boundaries on the CPU path.
  constexpr uint32_t kSlmShared = static_cast<uint32_t>((2 * 32 + 1) * kW * sizeof(float));
  constexpr uint32_t kSlmRouted = static_cast<uint32_t>(kTab + 2 * kIqSMax * 8 * sizeof(float));
  constexpr uint32_t kSlmTask = ((kSlmRouted > kSlmShared ? kSlmRouted : kSlmShared) + 63u) & ~63u;
  constexpr uint32_t kSlmTotal = kSlmTask + 64u;
  static_assert(kSlmTotal <= 65536u, "b1_fused_gate_up exceeds Xe2 SLM capacity");

  const IqBlobLayout &l = w.iq;
  const int H = s.hidden, SI = s.shared_inter, HW = std::max(s.inter, SI), S = H / (2 * iqk::kQK), items = 2 * S;
  const int T = SI / kW, s_lo = s.card * T / s.cards, s_n = T / s.cards;
  const int SW = s.shared_w(), w0 = s.shared_w0(), sgu_tiles = 2 * SW / kW, calls = H / kKCall;
  const int shared_ks = split_moe ? moed::shared_gu_auto_ks(s_n, calls, 1) : S;
  const size_t shared_entry = static_cast<size_t>(kM) * s.topk * kM;
  const int inter_c = l.inter_c(), tiles_i = inter_c / 8;
  const uint32_t row_bytes = static_cast<uint32_t>(l.gu_row_bytes());
  const bool packed = l.mx_gu;
  const uint32_t gate_off = static_cast<uint32_t>(l.gate), up_off = static_cast<uint32_t>(l.up);
  const float clamp = s.act_clamp;
  float zero = 0.f;  // Not const: a kernel argument that the device compiler cannot fold (iq_q3_product).
  const MoeRoute *rt = sc.route;
  uint32_t *ctr_gu = use_steal_gu ? &sc.route->iq_gu_task : nullptr;
  bf16 *hbuf = sc.h;
  const int8_t *sgu = static_cast<const int8_t *>(w.shared_gu.w);
  const float *sgu_scale = w.shared_gu.scale;
  const int wg_cap = iqk::iq_pk_wg_count(std::max(s_n, live_r * tiles_i), items);

  return q.parallel_for<B1FusedGateUpK<DEC>>(
      sycl::nd_range<1>(static_cast<size_t>(wg_cap) * items, static_cast<size_t>(items)), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
        esimd::slm_init<kSlmTotal>();
        const int wg_id = static_cast<int>(it.get_group(0));
        const int lid = static_cast<int>(it.get_local_id(0));
        const int g = lid >= S ? 1 : 0, s_idx = lid - g * S;

        // Phase 1: Shared gate_up (512B double-buffered streaming, fused with routed launch).
        for (int sj = wg_id; sj < s_n; sj += wg_cap) {
          const int jt = s_lo + sj;
          const int nt = g * (SW / kW) + jt - w0;
          for (int p = s_idx; p < shared_ks; p += S) {
            const int c0 = p * calls / shared_ks, c1 = (p + 1) * calls / shared_ks;
            const simd<float, kW> acc = moed::i8_dot_stream<1, true>(sgu, sgu_tiles, nt, x, H, c0, c1);
            esimd::slm_block_store<float, kW>(static_cast<uint32_t>((g * shared_ks + p) * kW * sizeof(float)), acc);
          }
          esimd::barrier();
          simd<float, kW> gs(0.f);
          if (lid == 0) {
            for (int p = 0; p < shared_ks; ++p) gs += esimd::slm_block_load<float, kW>(static_cast<uint32_t>(p * kW * sizeof(float)));
          } else if (lid == 1) {
            simd<float, kW> us(0.f);
            for (int p = 0; p < shared_ks; ++p) us += esimd::slm_block_load<float, kW>(static_cast<uint32_t>((shared_ks + p) * kW * sizeof(float)));
            esimd::slm_block_store<float, kW>(static_cast<uint32_t>(2 * shared_ks * kW * sizeof(float)), us);
          }
          esimd::barrier();
          if (lid == 0) {
            simd<float, kW> us = esimd::slm_block_load<float, kW>(static_cast<uint32_t>(2 * shared_ks * kW * sizeof(float)));
            gs *= esimd::block_load<float, kW>(sgu_scale + (jt - w0) * kW);
            us *= esimd::block_load<float, kW>(sgu_scale + (SW / kW + jt - w0) * kW);
            simd<float, kW> gb = simd<bf16, kW>(gs);
            simd<float, kW> ub = simd<bf16, kW>(us);
            act_clamp<kW>(gb, ub, clamp);
            const simd<bf16, kW> hv = gb * sigmoid_v<kW>(gb) * ub;
            hv.copy_to(hbuf + shared_entry * HW + jt * kW);
          }
          esimd::barrier();
        }

        // Phase 2: Persistent work-stealing routed IQ gate_up (1-SB streaming, raw bf16 gate|up for #37).
        const int hot_n = rt->hot_n;
        const int total_tasks = hot_n * tiles_i;
        if (total_tasks <= 0) return;
        if constexpr (LK == 3) iqk::iq_slm_table<DEC>(lid, items);
        simd<int32_t, 64> aq0, aq1;
        simd<float, 8> ad0, ad1;
        iqk::iq_quant<1, DEC::kIL>(x + static_cast<size_t>(s_idx * 2) * iqk::kQK, aq0, ad0);
        iqk::iq_quant<1, DEC::kIL>(x + static_cast<size_t>(s_idx * 2 + 1) * iqk::kQK, aq1, ad1);
        iqk::IqCtx ctx = iqk::iq_ctx<DEC::kIL>();
        for (int iter = 0;; ++iter) {
          int task;
          if (ctr_gu) {
            if (iter > 0) esimd::barrier();
            if (lid == 0) {
              const auto old = esimd::atomic_update<esimd::atomic_op::inc, uint32_t, 1>(
                  ctr_gu, esimd::simd<uint32_t, 1>(0u), esimd::simd_mask<1>(1));
              esimd::slm_scalar_store<uint32_t>(kSlmTask, old[0]);
            }
            esimd::barrier();
            task = static_cast<int>(esimd::slm_scalar_load<uint32_t>(kSlmTask));
          } else {
            task = wg_id + iter * wg_cap;
          }
          if (task >= total_tasks) break;
          const int hi = task / tiles_i;
          const int j = task - hi * tiles_i;
          const int u = rt->hot[hi];
          if (u >= live_r) continue;
          const uint8_t *blob = rt->blob[u];
          if (!blob || rt->mask[u] == 0u) continue;
          const int sb0 = 2 * s_idx;
          const auto wp = iqk::iq_tile<DEC>(blob + (g ? up_off : gate_off), j * 8, row_bytes, sb0, packed);
          const simd<float, 8> sums = b1_dp4a_stream2<DEC, LK, SG>(wp, row_bytes, sb0, aq0, ad0, aq1, ad1, zero, ctx);
          esimd::slm_block_store<float, 8>(kTab + static_cast<uint32_t>(lid * 8 * sizeof(float)), sums);
          esimd::barrier();
          if (lid < 2) {
            const int proj_base = lid * S;
            const int dst_col = lid * inter_c + j * 8;
            simd<float, 8> red(0.f);
            for (int p = 0; p < S; ++p)
              red += esimd::slm_block_load<float, 8>(kTab + static_cast<uint32_t>((proj_base + p) * 8 * sizeof(float)));
            simd<bf16, 8> out_bf = red;
            bf16 *hp = hbuf + static_cast<size_t>(u) * kM * HW + dst_col;
            esimd::block_store<uint32_t, 4>(reinterpret_cast<uint32_t *>(hp), out_bf.template bit_cast_view<uint32_t>().read());
          }
          esimd::barrier();
        }
      });
}

// ---- Persistent B=1 fused down (IQ routed + shared, pk_moe #39, fused SwiGLU->INT8 prologue #37)
template <typename DEC, int NB, int R>
class B1FusedDownK;

template <typename DEC, int NB, int R>
sycl::event b1_fused_down(sycl::queue &q, const MoeShape &s, int kM, const MoeWeights &w, const MoeScratch &sc, int live_r, bool split_moe) {
  constexpr int LK = iqk::iq_lookup_mode<DEC, false>(), SG = 2;
  constexpr int kItems = 16;
  constexpr uint32_t kSlmTask = LK == 3 ? DEC::kTableBytes : 0u;
  constexpr uint32_t kSlmCodes = kSlmTask + 64u;
  constexpr uint32_t kSlmScales = kSlmCodes + static_cast<uint32_t>(NB * 256);
  constexpr uint32_t kSlmTotal = kSlmScales + static_cast<uint32_t>(NB * 32);
  static_assert(kSlmTotal <= 65536u, "b1_fused_down exceeds Xe2 SLM capacity");

  const IqBlobLayout &l = w.iq;
  const int H = s.hidden, SI = s.shared_inter, HW = std::max(s.inter, SI);
  const int tiles = H / kW, T = SI / kW, s_lo_all = s.card * T / s.cards, n_sh = T / s.cards, w0 = s.shared_w0(), s_lo = s_lo_all - w0;
  const int shared_ks = split_moe ? moed::shared_down_auto_ks(tiles, n_sh, 1) : 1;
  const size_t shared_entry = static_cast<size_t>(kM) * s.topk * kM;
  const int shared_wgs = (tiles + kItems - 1) / kItems;
  const int wg_tiles = H / (kItems * 16);  // 256 output columns per WG (16 cols per thread)
  const int wg_cap = iqk::iq_pk_wg_count(std::max(shared_wgs, live_r * wg_tiles), kItems);
  const int inter_c = l.inter_c(), hoff = l.h_off(s.card);
  const uint32_t row_bytes = static_cast<uint32_t>(l.device_dn_row_bytes()), down_off = static_cast<uint32_t>(l.down);
  const bool packed = l.mx_dn;
  const float clamp = s.act_clamp;
  float zero = 0.f;  // Not const: a kernel argument that the device compiler cannot fold (iq_q3_product).
  const MoeRoute *rt = sc.route;
  uint32_t *ctr_dn = &sc.route->iq_dn_task;
  const bf16 *hbuf = sc.h;
  float *part = sc.partial;
  const int8_t *sdn = static_cast<const int8_t *>(w.shared_down.w);
  const float *sdn_scale = w.shared_down.scale;
  const int sdn_calls = w.shared_down.k / kKCall;

  return q.parallel_for<B1FusedDownK<DEC, NB, R>>(
      sycl::nd_range<1>(static_cast<size_t>(wg_cap) * kItems, static_cast<size_t>(kItems)), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
        esimd::slm_init<kSlmTotal>();
        const int wg_id = static_cast<int>(it.get_group(0));
        const int lid = static_cast<int>(it.get_local_id(0));

        // Phase 1: Shared down (16 tiles/WG, 512B double-buffered streaming, 0 SLM).
        for (int swg = wg_id; swg < shared_wgs; swg += wg_cap) {
          const int t = swg * kItems + lid;
          if (t < tiles) {
            const bf16 *hp = hbuf + shared_entry * HW + w0 * kKCall;
            simd<float, kW> acc(0.f);
            for (int p = 0; p < shared_ks; ++p) {
              const int c0 = s_lo + p * n_sh / shared_ks, c1 = s_lo + (p + 1) * n_sh / shared_ks;
              const auto sub = moed::i8_dot_stream<1, true>(sdn, tiles, t, hp, HW, c0, c1, sdn_calls);
              if (shared_ks == 1) acc = sub;
              else acc += sub;
            }
            acc *= esimd::block_load<float, kW>(sdn_scale + t * kW);
            acc.copy_to(part + shared_entry * H + t * kW);
          }
        }
        esimd::barrier();

        // Phase 2: Persistent work-stealing routed IQ down with cooperative SwiGLU->INT8 SLM prologue (#37, #39).
        const int hot_n = rt->hot_n;
        const int total_tasks = hot_n * wg_tiles;
        if (total_tasks <= 0) return;
        if constexpr (LK == 3) iqk::iq_slm_table<DEC>(lid, kItems);
        iqk::IqCtx ctx = iqk::iq_ctx<DEC::kIL>();
        int cached_hi = -1;
        for (int iter = 0;; ++iter) {
          if (iter > 0) esimd::barrier();
          if (lid == 0) {
            const auto old = esimd::atomic_update<esimd::atomic_op::inc, uint32_t, 1>(
                ctr_dn, esimd::simd<uint32_t, 1>(0u), esimd::simd_mask<1>(1));
            esimd::slm_scalar_store<uint32_t>(kSlmTask, old[0]);
          }
          esimd::barrier();
          const int task = static_cast<int>(esimd::slm_scalar_load<uint32_t>(kSlmTask));
          if (task >= total_tasks) break;
          const int hi = task / wg_tiles;
          const int wg_tile = task - hi * wg_tiles;
          const int u = rt->hot[hi];
          if (u >= live_r) continue;
          const uint8_t *blob = rt->blob[u];
          if (!blob || rt->mask[u] == 0u) continue;
          const size_t hbase = static_cast<size_t>(u) * kM;
          if (hi != cached_hi) {
            const size_t entry1[1] = {hbase};
            down_swiglu_quant_prologue<DEC::kIL, NB, 1, kSlmCodes, kSlmScales>(hbuf, HW, inter_c, hoff, clamp, entry1, 1, lid, kItems);
            cached_hi = hi;
          }
          const int col0 = (wg_tile * kItems + lid) * 16;
          simd<float, 16> out16;
#pragma nounroll
          for (int sub = 0; sub < 16 / R; ++sub) {
            const auto wp = iqk::iq_tile<DEC>(blob + down_off, col0 + sub * R, row_bytes, 0, packed);
            out16.template select<R, 1>(sub * R) = dp4a_down_rows<DEC, LK, SG, NB, R, kSlmCodes, kSlmScales>(wp, row_bytes, zero, ctx);
          }
          esimd::block_store<float, 16>(part + hbase * H + col0, out16);
        }
      });
}

// The fused kernels store both raw projections before the down work-group
// quantizes the live interval. Only scratch uses whole compute tiles.
bool can_fuse_swiglu_down(const MoeShape &s, const IqBlobLayout &l) {
  if (!s.iq || !s.tp || s.rot || s.a8 || s.down_bf16) return false;
  if (!iq_block_bytes(l.gu) || !iq_block_bytes(l.dn)) return false;
  if ((l.cards != 4 && l.cards != 8) || (l.dn_tiles() != 2 && l.dn_tiles() != 3)) return false;
  if (s.hidden <= 0 || s.hidden % 512 || s.hidden / 512 > kIqSMax) return false;
  const int hoff = l.h_off(s.card), ic = l.inter_c();
  return ic > 0 && ic % 32 == 0 && hoff >= 0 && hoff % 32 == 0 && hoff + ic <= l.dn_k() &&
         2 * ic <= std::max(s.inter, s.shared_inter);
}

bool can_b1_fused_iq(const MoeShape &s, const MoeWeights &w, const MoeScratch &sc, int gu_ksplit, int dn_ksplit) {
  const IqBlobLayout &l = w.iq;
  if (!can_fuse_swiglu_down(s, l) || sc.stamps || gu_ksplit > 0 || dn_ksplit > 0) return false;
  if ((!l.h_pad && l.dn != IqType::mxfp4) || l.dn_tiles() != (l.cards == 8 ? 2 : 3)) return false;
  // Respect explicit IQ diagnostic overrides if any are set.
  if (const auto e = util::env_text("XEN_IQ_GU"); e && !e->empty()) return false;
  if (const auto e = util::env_text("XEN_IQ_DN"); e && !e->empty()) return false;
  if (!util::env_unless_zero("XEN_IQ_PREQ") || util::env_is_one("XEN_IQ_HPQ")) return false;
  return true;
}

sycl::event dispatch_b1_fused_gu(sycl::queue &q, const MoeShape &s, int kM, const bf16 *x, const MoeWeights &w, const MoeScratch &sc,
                                 int live_r, bool use_steal_gu, bool split_moe) {
  return iqk::iq_dispatch(w.iq.gu, [&]<typename DEC>() {
    return b1_fused_gate_up<DEC>(q, s, kM, x, w, sc, live_r, use_steal_gu, split_moe);
  });
}

sycl::event dispatch_b1_fused_dn(sycl::queue &q, const MoeShape &s, int kM, const MoeWeights &w, const MoeScratch &sc, int live_r, bool split_moe) {
  return iqk::iq_dispatch(w.iq.dn, [&]<typename DEC>() {
    return w.iq.dn_tiles() == 2 ? b1_fused_down<DEC, 2, 4>(q, s, kM, w, sc, live_r, split_moe)
                                : b1_fused_down<DEC, 3, 2>(q, s, kM, w, sc, live_r, split_moe);
  });
}

// ---- Wide R=1..64 IQ prequant & verify kernels (64-bit masks + ranked scratch at kM=64) ---------
template <bool IL, int NB>
class WideIqPreQuantXK;

template <bool IL, int NB = 2>
sycl::event prequant_x(sycl::queue &q, int rows, const bf16 *src, int H, uint8_t *dst) {
  const int items = H / (NB * iqk::kQK);
  return q.parallel_for<WideIqPreQuantXK<IL, NB>>(
      sycl::nd_range<2>({static_cast<size_t>(rows), static_cast<size_t>(items)}, {1, static_cast<size_t>(items)}),
      [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
        const int r = static_cast<int>(it.get_group(0));
        const int sb0 = static_cast<int>(it.get_local_id(1)) * NB;
#pragma nounroll
        for (int b = 0; b < NB; ++b) quant_x_block<IL>(src, dst, H, r, sb0 + b);
      });
}

template <bool IL, int NB, bool RANKED>
class WideIqPreQuantHK;

template <bool IL, int NB, bool RANKED>
sycl::event prequant_h(sycl::queue &q, const MoeRoute *rt, int nl, const bf16 *hbuf, int HW, int K, int kM, int topk, uint8_t *dst,
                       size_t rstride, uint32_t doff) {
  const int items = (K + NB * iqk::kQK - 1) / (NB * iqk::kQK);
  return q.parallel_for<WideIqPreQuantHK<IL, NB, RANKED>>(
      sycl::nd_range<2>({static_cast<size_t>(nl), static_cast<size_t>(items)}, {1, static_cast<size_t>(items)}),
      [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
        const int u = static_cast<int>(it.get_group(0));
        const int sb0 = static_cast<int>(it.get_local_id(1)) * NB;
        if (u >= rt->count || rt->blob[u] == nullptr) return;
        uint32_t lo = rt->mask[u];
        uint32_t hi = RANKED ? rt->mask_hi[0][u] : 0u;
        while (lo || hi) {
          const bool in_lo = lo != 0u;
          const int r = in_lo ? __builtin_ctz(lo) : 32 + __builtin_ctz(hi);
          if (in_lo) lo &= lo - 1u;
          else hi &= hi - 1u;
          const size_t entry = RANKED ? static_cast<size_t>(ranked_entry(r, listed_rank(rt, u, r), topk))
                                      : (static_cast<size_t>(u) * kM + r);
          uint8_t *rp = dst + entry * rstride;
#pragma nounroll
          for (int b = 0; b < NB; ++b) {
            const int sb = sb0 + b;
            simd<int32_t, 64> qv;
            simd<float, 8> dv;
            const bf16 *src = hbuf + entry * HW + static_cast<size_t>(sb) * iqk::kQK;
            if constexpr (!IL && NB == 1) iqk::iq_quant_mx(src, K - sb * iqk::kQK, qv, dv);
            else iqk::iq_quant<1, IL>(src, qv, dv);
            store_u32<64>(reinterpret_cast<uint32_t *>(rp + static_cast<size_t>(sb) * iqk::kQK), qv.template bit_cast_view<uint32_t>().read());
            store_u32<8>(reinterpret_cast<uint32_t *>(rp + doff + static_cast<size_t>(sb) * 32), dv.template bit_cast_view<uint32_t>().read());
          }
        }
      });
}

struct WideArgs {
  const MoeRoute *rt;
  const bf16 *x;
  bf16 *h;
  float *partial;
  uint32_t *work_ctr;
  int H, HW, kM, topk, S, G, nl, cap, row2, inter_c, tiles_per_task;
  int pairs;  // the step's (row, expert) picks when a task runs one pass, 0 when it runs all passes of its expert
  uint32_t row_bytes, gate_off, up_off, down_off;
  bool packed, inspect, down_il;
  float clamp, zero;
  Pq pq;
  int hoff, h_pad, pad_at;
  uint32_t pad64, pad32;
};

template <bool RANKED>
inline size_t wide_entry(const MoeRoute *rt, int u, int r, int kM, int topk) SYCL_ESIMD_FUNCTION {
  if constexpr (RANKED) return static_cast<size_t>(ranked_entry(r, listed_rank(rt, u, r), topk));
  else return static_cast<size_t>(u) * kM + r;
}

// The most passes that `slots` listed experts can need for `pairs` picks. An expert
// with n rows needs ceil(n / kMaxMr) passes, thus at most (n - 1) / kMaxMr after its
// first one. The bound does not decrease when slots increases.
inline constexpr int wide_pass_bound(int slots, int pairs) {
  return slots + (slots > 0 && pairs > slots ? (pairs - slots) / kMaxMr : 0);
}

// The passes that each of the experts h to h + 31 of MoeRoute::hot needs after its first one, 0 past the last expert.
template <bool RANKED>
inline simd<uint32_t, 32> wide_more_passes(const MoeRoute *rt, int slots, int h) SYCL_ESIMD_FUNCTION {
  const simd<int32_t, 32> lane(0, 1);
  auto raw = esimd::block_load<uint32_t, 16>(reinterpret_cast<const uint32_t *>(rt->hot + h));
  simd<uint32_t, 32> at = raw.template bit_cast_view<uint16_t>().read();
  const esimd::simd_mask<32> dead = lane >= slots - h;
  at.merge(0u, dead);
  at *= 4u;
  simd<uint32_t, 32> rows = esimd::cbit(esimd::gather<uint32_t, 32>(rt->mask, at));
  if constexpr (RANKED) rows += esimd::cbit(esimd::gather<uint32_t, 32>(rt->mask_hi[0], at));
  rows.merge(1u, dead | (rows == 0u));
  simd<uint32_t, 32> more = (rows - 1u) >> 3;
  return more;
}

// The passes of a launch are in list order, and the passes of an expert are next to each other: they run at the same
// time and share one DRAM read of its weights. This finds pass e: the expert's place in MoeRoute::hot * 16 + the pass
// number (0 to 7), or -1 past the last pass.
template <bool RANKED>
inline int wide_pass_at(const MoeRoute *rt, int slots, int e) SYCL_ESIMD_FUNCTION {
  static_assert(kMaxMr == 8 && kStepRows64 <= 8 * kMaxMr);
  const simd<int32_t, 32> lane(0, 1);
#pragma nounroll
  for (int h = 0; h < slots; h += 32) {
    simd<uint32_t, 32> sum = wide_more_passes<RANKED>(rt, slots, h);
    simd<uint32_t, 32> one(1u);
    one.merge(0u, lane >= slots - h);
    sum += one;
    // The running sum of the passes.
    sum.template select<31, 1>(1) += sum.template select<31, 1>(0).read();
    sum.template select<30, 1>(2) += sum.template select<30, 1>(0).read();
    sum.template select<28, 1>(4) += sum.template select<28, 1>(0).read();
    sum.template select<24, 1>(8) += sum.template select<24, 1>(0).read();
    sum.template select<16, 1>(16) += sum.template select<16, 1>(0).read();
    const int total = static_cast<int>(static_cast<uint32_t>(sum[31]));
    if (e < total) {
      const esimd::simd_mask<32> before = sum <= static_cast<uint32_t>(e);
      const int j = static_cast<int>(esimd::cbit(esimd::pack_mask(before)));
      sum.merge(0u, !before);
      const int first = static_cast<int>(esimd::hmax<uint32_t>(sum));
      return (h + j) * 16 + (e - first);
    }
    e -= total;
  }
  return -1;
}

// A group that takes many tasks keeps the other form of the same order in SLM: the place of the expert of every pass
// that is not a first one, ascending. Such a pass k is pass place + k + 1 of the launch.
inline constexpr int kListedPasses = 64;
inline constexpr uint32_t kPassListSlm = kListedPasses * 4;

template <bool RANKED>
inline void wide_list_passes(const MoeRoute *rt, int slots, uint32_t list) SYCL_ESIMD_FUNCTION {
  esimd::slm_block_store<uint32_t, 64>(list, simd<uint32_t, 64>(1u << 16));
  int k = 0;
#pragma nounroll
  for (int h = 0; h < slots; h += 32) {
    const simd<uint32_t, 32> more = wide_more_passes<RANKED>(rt, slots, h);
    uint32_t left = esimd::pack_mask(more != 0u);
    while (left) {
      const int j = __builtin_ctz(left);
      left &= left - 1u;
      const uint32_t passes = more[j];
      for (uint32_t i = 0; i < passes && k < kListedPasses; ++i, ++k)
        esimd::slm_scalar_store<uint32_t>(list + static_cast<uint32_t>(k * 4), static_cast<uint32_t>(h + j));
    }
  }
}

inline int wide_count_below(simd<uint32_t, 64> v, uint32_t limit) SYCL_ESIMD_FUNCTION {
  const esimd::simd_mask<32> lo = v.template select<32, 1>(0).read() < limit;
  const esimd::simd_mask<32> hi = v.template select<32, 1>(32).read() < limit;
  return static_cast<int>(esimd::cbit(esimd::pack_mask(lo))) + static_cast<int>(esimd::cbit(esimd::pack_mask(hi)));
}

// wide_pass_at from the list in SLM.
inline int wide_listed_pass(uint32_t list, int slots, int e) SYCL_ESIMD_FUNCTION {
  const simd<uint32_t, 64> place = esimd::slm_block_load<uint32_t, 64>(list);
  const simd<uint32_t, 64> order = place + simd<uint32_t, 64>(1u, 1u);
  const int before = wide_count_below(order, static_cast<uint32_t>(e) + 1u);
  if (before > 0) {
    const uint32_t at = place[before - 1];
    if (at + static_cast<uint32_t>(before) == static_cast<uint32_t>(e))
      return static_cast<int>(at) * 16 + before - wide_count_below(place, at);
  }
  return e - before < slots ? (e - before) * 16 : -1;
}

template <int R, int PR, bool FUSE_SWIGLU = false>
inline void wide_gu_store(const WideArgs &a, simd<float, PR * R> sums, const size_t (&dst_entry)[PR], int n, int p0, int lid,
                          int col_off, int tab, bool reuse_slm = true) SYCL_ESIMD_FUNCTION {
#pragma unroll
  for (int m = 0; m < PR; ++m)
    esimd::slm_block_store<float, R>(tab + static_cast<uint32_t>((lid * PR + m) * R * sizeof(float)), sums.template select<R, 1>(m * R).read());
  esimd::barrier();
  if constexpr (FUSE_SWIGLU) {
    if (lid < 2) {
      const int proj_base = lid * a.S;
      const int dst_col = lid * a.inter_c + col_off;
#pragma unroll
      for (int m = 0; m < PR; ++m) {
        if (p0 + m >= n) break;
        simd<float, R> red(0.f);
        for (int p = 0; p < a.S; ++p)
          red += esimd::slm_block_load<float, R>(tab + static_cast<uint32_t>(((proj_base + p) * PR + m) * R * sizeof(float)));
        simd<bf16, R> out_bf = red;
        bf16 *hp = a.h + dst_entry[m] * a.HW + dst_col;
        esimd::block_store<uint32_t, R / 2>(reinterpret_cast<uint32_t *>(hp), out_bf.template bit_cast_view<uint32_t>().read());
      }
    }
  } else {
    if (lid == 0) {
#pragma unroll
      for (int m = 0; m < PR; ++m) {
        if (p0 + m >= n) break;
        simd<float, R> gs(0.f), us(0.f);
        for (int p = 0; p < a.S; ++p) {
          gs += esimd::slm_block_load<float, R>(tab + static_cast<uint32_t>((p * PR + m) * R * sizeof(float)));
          us += esimd::slm_block_load<float, R>(tab + static_cast<uint32_t>(((a.S + p) * PR + m) * R * sizeof(float)));
        }
        simd<float, R> gb = simd<bf16, R>(gs), ub = simd<bf16, R>(us);
        act_clamp<R>(gb, ub, a.clamp);
        simd<bf16, R> hr = gb * ub * sigmoid_v<R>(gb);
        bf16 *hp = a.h + dst_entry[m] * a.HW;
        esimd::block_store<uint32_t, R / 2>(reinterpret_cast<uint32_t *>(hp + a.hoff + col_off), hr.template bit_cast_view<uint32_t>().read());
        if (col_off == 0) zero_h_pad(hp, a.h_pad, a.pad_at, a.pad64, a.pad32);
      }
    }
  }
  if (reuse_slm) esimd::barrier();
}

#include "moe_small_shared.hpp"

// The shared expert uses disjoint groups in the two routed launches.
// Keep the original K splits, but give each group just one eight-row
// DPAS chain. Adjacent groups read the same weights through the cache.
inline constexpr uint32_t kWideSharedGuSlm = 2 * 16 * 8 * kW * sizeof(float);
inline constexpr uint32_t kWideSharedDnSlm = 4 * 3 * 8 * kW * sizeof(float);

// Check the reduction specializations against the shared kernel policy.
// The four-row pitch permits twice as many gate splits as the eight-row pitch.
inline constexpr bool paired_splits_fit() {
  for (int cards : {4, 8}) {
    const int tiles = 2304 / kW / cards;
    for (int rows : {2, 4, 8, 16, 32}) {
      const int kr = rows < 8 ? rows : 8, nb = rows / kr;
      const int gu = moed::shared_gu_auto_ks(tiles, 5120 / kKCall, kr, nb);
      const int dn = moed::shared_down_auto_ks(5120 / kW, tiles, kr, nb);
      if (gu != 8 && gu != 16 && gu != 32) return false;
      if ((gu == 32 && rows > 4) || (gu == 8 && rows <= 4)) return false;
      if (dn != 3 && dn != 6) return false;
    }
  }
  return true;
}
static_assert(paired_splits_fit());

struct WideShared {
  SmallShared a;
  float *partial;
  int windows, gu_tasks, dn_tasks;
};

inline WideShared wide_shared_args(const MoeShape &s, int rows, int kM, const bf16 *x, const MoeWeights &w, const MoeScratch &sc) {
  auto a = small_shared_args(s, rows, kM, x, w, sc);
  if (rows > 8) {
    const int nb = rows <= 16 ? 2 : 4;
    a.gks = moed::shared_gu_auto_ks(a.tiles, a.hidden / kKCall, 8, nb);
    a.dks = moed::shared_down_auto_ks(a.hidden / kW, a.tiles, 8, nb);
  }
  const size_t entry = static_cast<size_t>(kM) * s.topk * kM;
  const int windows = (rows + 7) / 8;
  return {a, sc.partial + entry * s.hidden, windows, windows * a.tiles, windows * (s.hidden / kW / (12 / a.dks))};
}

inline void wide_shared_partial(const int8_t *w, int tiles, int t, const bf16 *x, int ld, int c0, int c1, int calls,
                                int rows, uint32_t base) SYCL_ESIMD_FUNCTION {
  if (rows <= 2) return small_shared_partial<2>(w, tiles, t, x, ld, c0, c1, calls, base);
  if (rows <= 4) return small_shared_partial<4>(w, tiles, t, x, ld, c0, c1, calls, base);
  auto acc = moed::i8_dot_blocks<1, 8, false>(w, tiles, t, x, ld, c0, c1, calls);
#pragma unroll
  for (int r = 0; r < 8; ++r)
    esimd::slm_block_store<float, kW>(base + r * 64, acc.template select<kW, 1>(r * kW).read());
}

inline void wide_shared_gu(const WideShared &sh, int task, int lid, int items) SYCL_ESIMD_FUNCTION {
  const auto &a = sh.a;
  const int row0 = (task % sh.windows) * 8;
  const int jt = a.first + task / sh.windows, local = jt - a.w0;
  const int calls = a.hidden / kKCall;
  const int pitch = a.rows <= 4 ? 4 : 8;
  for (int i = lid; i < 2 * a.gks; i += items) {
    const int p = i % a.gks, t = (i / a.gks) * a.width + local;
    const int c0 = p * calls / a.gks, c1 = (p + 1) * calls / a.gks;
    wide_shared_partial(a.gu, 2 * a.width, t, a.x + row0 * a.hidden, a.hidden, c0, c1, 0, a.rows, i * pitch * 64);
  }
  esimd::barrier();
  if (lid >= 8 || row0 + lid >= a.rows) return;
  simd<float, kW> gs(0.f), us(0.f);
  if (a.gks == 32) small_shared_reduce_gu<32>(4, lid, gs, us);
  else if (a.gks == 16) small_shared_reduce_gu<16>(pitch, lid, gs, us);
  else small_shared_reduce_gu<8>(8, lid, gs, us);
  gs *= esimd::block_load<float, kW>(a.gu_scale + local * kW);
  us *= esimd::block_load<float, kW>(a.gu_scale + (a.width + local) * kW);
  simd<float, kW> gb = simd<bf16, kW>(gs);
  simd<float, kW> ub = simd<bf16, kW>(us);
  act_clamp<kW>(gb, ub, a.clamp);
  const simd<bf16, kW> hv = gb * sigmoid_v<kW>(gb) * ub;
  hv.copy_to(a.h + (row0 + lid) * a.stride + jt * kW);
}

template <int KS>
inline simd<float, kW> wide_shared_reduce_dn(int tile, int row) SYCL_ESIMD_FUNCTION {
  simd<float, kW> sum(0.f);
#pragma unroll
  for (int p = 0; p < KS; ++p)
    sum += esimd::slm_block_load<float, kW>(((tile * KS + p) * 8 + row) * 64);
  return sum;
}

inline void wide_shared_dn(const WideShared &sh, int task, int lid, int items) SYCL_ESIMD_FUNCTION {
  const auto &a = sh.a;
  const int row0 = (task % sh.windows) * 8;
  const int tiles = 12 / a.dks, t0 = (task / sh.windows) * tiles;
  const bf16 *hp = a.h + row0 * a.stride + a.w0 * kKCall;
  // Twelve slots hold four three-way reductions or two six-way reductions.
  for (int i = lid; i < 12; i += items) {
    const int p = i % a.dks, t = t0 + i / a.dks;
    const int c0 = a.first - a.w0 + p * a.tiles / a.dks, c1 = a.first - a.w0 + (p + 1) * a.tiles / a.dks;
    wide_shared_partial(a.dn, a.hidden / kW, t, hp, a.stride, c0, c1, a.dn_calls, a.rows, i * 8 * 64);
  }
  esimd::barrier();
  for (int i = lid; i < tiles * 8; i += items) {
    const int tile = i / 8, row = i % 8;
    if (row0 + row >= a.rows) continue;
    auto sum = a.dks == 3 ? wide_shared_reduce_dn<3>(tile, row) : wide_shared_reduce_dn<6>(tile, row);
    const int col = (t0 + tile) * kW;
    sum *= esimd::block_load<float, kW>(a.dn_scale + col);
    sum.copy_to(sh.partial + (row0 + row) * a.hidden + col);
  }
}

// Gate and up of one 32-column tile are 40 tasks: two halves of ten K512
// splits each. A core has 64 threads, so 40 items leave 24 of them idle.
// Twenty items do both halves in turn, and three groups fit a core.
// 40 gives one half per item again. The SLM slots do not depend on it.
inline constexpr int kPairedGateItems = 20;
static_assert(kPairedGateItems == 20 || kPairedGateItems == 40);
inline constexpr int kPairedGateHalves = 40 / kPairedGateItems;
inline constexpr int paired_gate_slot(int lid, int turn) {
  constexpr int side = kPairedGateItems / 2;
  return lid / side * 20 + lid % side + turn * side;
}

template <int MR>
inline void paired_gu_store(simd<float, MR * 16> sums, int slot, uint32_t tab) SYCL_ESIMD_FUNCTION {
#pragma unroll
  for (int m = 0; m < MR; ++m)
    esimd::slm_block_store<float, 16>(tab + (slot * MR + m) * 64, sums.template select<16, 1>(16 * m).read());
}

// One item per live row reduces both halves in the original split
// order. Only the parity reader needs the BF16 projections.
template <int MR>
inline void paired_gu_reduce(const WideArgs &a, int u, uint32_t bits, int left, int lid, int tile, uint32_t tab) SYCL_ESIMD_FUNCTION {
#pragma clang fp reassociate(off)
  esimd::barrier();
  if (lid < MR && lid < left) {
    // Start at the first remaining row. This needs at most seven
    // bit clears and no dynamic indexing of the register array.
    for (int j = 0; j < lid; ++j) bits &= bits - 1;
    const int r = __builtin_ctz(bits);
    auto *hp = a.h + (u * a.kM + r) * a.HW;
    simd<float, 32> gs(0.f), us(0.f);
#pragma nounroll
    for (int p = 0; p < 10; ++p) {
#pragma unroll
      for (int half = 0; half < 2; ++half) {
        const uint32_t at = tab + ((half * 10 + p) * MR + lid) * 64;
        gs.template select<16, 1>(half * 16) += esimd::slm_block_load<float, 16>(at);
        us.template select<16, 1>(half * 16) += esimd::slm_block_load<float, 16>(at + 20 * MR * 64);
      }
    }
    const simd<bf16, 32> gate = gs, up = us;
    if (a.inspect) {
      gate.copy_to(hp + tile * 32);
      up.copy_to(hp + a.inter_c + tile * 32);
    }
    simd<int32_t, 8> codes;
    simd<float, 1> scale;
    swiglu_k32_values<false>(gate, up, a.clamp, codes, scale);
    if (a.down_il) {
      // IQ4_XS consumes pairs (0,16), (1,17), ... . Permute only
      // the final bytes so both lane orders use one quantizer.
      auto q = codes.template bit_cast_view<int8_t>().read();
      simd<int8_t, 32> pairs;
      pairs.template select<16, 2>(0) = q.template select<16, 1>(0);
      pairs.template select<16, 2>(1) = q.template select<16, 1>(16);
      codes = pairs.template bit_cast_view<int32_t>().read();
    }
    auto *dst = reinterpret_cast<int32_t *>(hp + 2 * a.inter_c);
    esimd::block_store<int32_t, 8>(dst + tile * 8, codes);
    reinterpret_cast<float *>(dst + a.inter_c / 4)[tile] = static_cast<float>(scale[0]);
  }
  // All items must finish reading the split sums before the next pass.
  if (left > MR) esimd::barrier();
}

// Wide grouped signed-XMX DPAS kernel (R=1..64, TP4/TP8, 64-bit masks, MR up to kMaxMr=8).
// Verification assigns each (expert, output tile) to one work-group.
// The larger ranked batches reuse work-groups across multiple tasks.
template <typename DEC, int NB, bool GU, bool RANKED, bool FUSE_SWIGLU>
class WideIqGroupedK;

template <typename DEC, int NB, bool GU, bool RANKED, bool FUSE_SWIGLU, bool PAIRED = false>
sycl::event wide_iq_grouped(sycl::queue &q, const WideArgs &a, int columns, const WideShared &sh = {}) {
  constexpr bool direct = !RANKED && FUSE_SWIGLU;
  static_assert(!PAIRED || (direct && iqk::iq_paired_type(DEC::kType)));
  // Ranked steps (33 to 64 rows) spread their picks over more experts, so
  // most experts serve one or two rows. They use the same sparse decode.
  constexpr bool sparse = FUSE_SWIGLU && iqk::kStreamIq<DEC>;
  constexpr int R_ONE = GU ? 8 : (NB == 2 ? 4 : 2);
  constexpr int LK = iqk::iq_lookup_mode<DEC, GU>(), SG = 2;
  constexpr int kTab = LK == 3 ? DEC::kTableBytes : 0;
  constexpr int kRed = GU ? (PAIRED ? 40 : 2 * kIqSMax) * kMaxMr * 16 * static_cast<int>(sizeof(float)) : 0;
  // One cooperative K32 load supplies 512 columns of sparse down.
  // Each item keeps the same 16 output columns and reduction order.
  constexpr int kDnItems = sparse && !GU ? 32 : 16;
  constexpr int gu_turns = PAIRED ? kPairedGateHalves : 1;
  constexpr uint32_t kSlmTask = kTab + kRed;
  constexpr uint32_t kSlmCodes = kSlmTask + (direct ? 0u : 64u + kPassListSlm);
  constexpr uint32_t kSlmScales = kSlmCodes + static_cast<uint32_t>(kMaxMr * NB * 256);
  constexpr uint32_t kRouted = !GU && FUSE_SWIGLU ? kSlmScales + kMaxMr * NB * 32 : kSlmCodes;
  constexpr uint32_t kShared = PAIRED ? (GU ? kWideSharedGuSlm : kWideSharedDnSlm) : 0;
  constexpr uint32_t kSlmTotal = std::max(kShared, kRouted);
  static_assert(!PAIRED || kSlmTotal <= (GU ? iqk::kPairedGateSlm : iqk::kPairedDownSlm));
  static_assert(kSlmTotal <= 65536u, "wide_iq_grouped exceeds Xe2 SLM capacity");

  const int items = GU ? (PAIRED ? kPairedGateItems : 2 * a.S) : kDnItems;
  const int wg_tiles = GU ? (columns / (PAIRED ? 32 : 16)) : (columns / (kDnItems * 16));
  const int shared_groups = PAIRED ? (GU ? sh.gu_tasks : sh.dn_tasks) : 0;
  const int fixed_tiles = !GU && a.tiles_per_task > 0 && wg_tiles % a.tiles_per_task == 0 ? a.tiles_per_task : 1;
  const int fixed_groups = wg_tiles / fixed_tiles;
  // H=5120 has ten 512-column tiles. Reuse the staged codes for
  // two or five tiles when at least 100 groups (3200 items) remain.
  // Graph replay can change hot_n. Bound each range at its last slot.
  constexpr int pair_at = 20, five_at = 50;
  const bool adapt = sparse && !GU && wg_tiles == 10;
  // A task is one pass of an expert on one tile group. In series in one
  // group, the 5 to 8 passes of a hot expert outlast the rest of the step.
  const auto passes = [&](int slots) { return wide_pass_bound(std::min(a.nl, slots), a.pairs); };
  const int max_tasks = adapt ? std::max({10 * passes(pair_at - 1), 5 * passes(five_at - 1), 2 * passes(a.nl)})
                              : passes(a.nl) * fixed_groups;
  const int wg_cap = direct ? max_tasks : iqk::iq_pk_wg_count(max_tasks, items);

  using Kernel = std::conditional_t<PAIRED, PairedIqK<DEC, NB, GU>, WideIqGroupedK<DEC, NB, GU, RANKED, FUSE_SWIGLU>>;
  return q.parallel_for<Kernel>(
      sycl::nd_range<1>(static_cast<size_t>(wg_cap + shared_groups) * items, static_cast<size_t>(items)),
      [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
        esimd::slm_init<kSlmTotal>();
        const int group = static_cast<int>(it.get_group(0));
        const int lid = static_cast<int>(it.get_local_id(0));
        if constexpr (PAIRED) {
          if (group < shared_groups) {
            if constexpr (GU) wide_shared_gu(sh, group, lid, items);
            else wide_shared_dn(sh, group, lid, items);
            return;
          }
        }
        const int wg_id = group - shared_groups;
        const int s_idx = GU ? (lid % (PAIRED ? 10 : a.S)) : 0;
        const int active_slots = a.cap > 0 ? (a.rt->hot_n < a.nl ? a.rt->hot_n : a.nl)
                                           : (a.rt->count < a.nl ? a.rt->count : a.nl);
        const int tiles_per_task = adapt ? (active_slots >= five_at ? 5 : active_slots >= pair_at ? 2 : 1) : fixed_tiles;
        const int task_groups = adapt ? (tiles_per_task == 5 ? 2 : tiles_per_task == 2 ? 5 : 10) : fixed_groups;
        const int total_tasks = wide_pass_bound(active_slots, a.pairs) * task_groups;
        // hot_n is produced on the device, including during graph replay.
        // Discard excess groups before staging the IQ3 lookup table.
        if (total_tasks <= 0 || (direct && wg_id >= total_tasks)) return;
        // Without spare tasks in the bound, no expert has a second pass.
        const bool more = total_tasks > active_slots * task_groups;
        int own = 0;
        if constexpr (direct) {
          own = wg_id / task_groups * 16;
          if (more) own = wide_pass_at<RANKED>(a.rt, active_slots, wg_id / task_groups);
          if (own < 0) return;
        }
        // Sparse down uses the K32 prologue's barrier for the LUT too.
        // The codes and scales begin at kTab, clear of the lookup table.
        if constexpr (LK == 3) iqk::iq_slm_table<DEC, GU || !sparse>(lid, items);
        iqk::IqCtx ctx = iqk::iq_ctx<DEC::kIL>();

        for (int iter = 0; !direct || iter == 0; ++iter) {
          // The expert's place in the list * 16 + its pass, and the tile group.
          int found, tg;
          if constexpr (direct) {
            found = own;
            tg = wg_id % task_groups;
          } else if (a.work_ctr) {
            if (iter == 0 && more && lid == 0) wide_list_passes<RANKED>(a.rt, active_slots, kSlmTask + 64);
            if (iter > 0 || more) esimd::barrier();
            if (lid == 0) {
              const auto old = esimd::atomic_update<esimd::atomic_op::inc, uint32_t, 1>(
                  a.work_ctr, esimd::simd<uint32_t, 1>(0u), esimd::simd_mask<1>(1));
              const int task = static_cast<int>(static_cast<uint32_t>(old[0]));
              int next = -1;
              if (task < total_tasks) {
                const int e = task / task_groups;
                next = more ? wide_listed_pass(kSlmTask + 64, active_slots, e) : e * 16;
                if (next >= 0) next = next * 256 + (task - e * task_groups);
              }
              esimd::slm_scalar_store<uint32_t>(kSlmTask, static_cast<uint32_t>(next));
            }
            esimd::barrier();
            found = static_cast<int>(esimd::slm_scalar_load<uint32_t>(kSlmTask));
            tg = found & 255;
            found >>= 8;
          } else {
            if constexpr (!GU && FUSE_SWIGLU) {
              if (iter > 0) esimd::barrier();
            }
            const int task = wg_id + iter * wg_cap;
            if (task >= total_tasks) break;
            const int e = task / task_groups;
            found = more ? wide_pass_at<RANKED>(a.rt, active_slots, e) : e * 16;
            tg = task - e * task_groups;
          }
          if (found < 0) break;
          const int hi = found >> 4, pass = found & 15;
          int u = hi;
          if (a.cap > 0) u = a.rt->hot[hi];
          if (u >= a.nl || u >= a.rt->count) continue;
          const uint8_t *blob = a.rt->blob[u];
          uint32_t m_lo = a.rt->mask[u];
          uint32_t m_hi = RANKED ? a.rt->mask_hi[0][u] : 0u;
          int n = __builtin_popcount(m_lo) + (RANKED ? __builtin_popcount(m_hi) : 0);
          if (!blob || n == 0) continue;
          const bool single = n == 1;
          if (a.pairs > 0) {
            // Keep the rows of this pass only. All passes before it are full.
#pragma nounroll
            for (int i = pass * kMaxMr; i > 0; --i) {
              if (m_lo) m_lo &= m_lo - 1u;
              else m_hi &= m_hi - 1u;
            }
            n -= pass * kMaxMr;
            if (n > kMaxMr) n = kMaxMr;
          }
          if constexpr (GU) blob += lid < (PAIRED ? kPairedGateItems / 2 : a.S) ? a.gate_off : a.up_off;
          else blob += a.down_off;

          if (!sparse && single) {
            const uint32_t pass_mask = m_lo;
            int idx[1];
            iqk::iq_next_rows64<1>(m_lo, m_hi, idx);
            const size_t entry = wide_entry<RANKED>(a.rt, u, idx[0], a.kM, a.topk);
            if constexpr (GU) {
              const size_t de[1] = {entry};
#pragma nounroll
              for (int turn = 0; turn < gu_turns; ++turn) {
                const int slot = PAIRED ? paired_gate_slot(lid, turn) : lid;
                const int gu_col = PAIRED ? tg * 32 + slot / 10 % 2 * 16 : tg * 16;
                // Keep the 8-column decode footprint, but publish both halves
                // to SLM together. Each column still sums K parts in order.
                simd<float, 16> sums;
#pragma nounroll
                for (int sub = 0; sub < 2; ++sub) {
                  const int col_off = gu_col + sub * 8;
                  const auto wp_sub = iqk::iq_tile<DEC>(blob, col_off, a.row_bytes, s_idx * NB, a.packed);
                  sums.template select<8, 1>(sub * 8) =
                      dp4a_rows_stream_pq<DEC, LK, SG, NB, 8>(wp_sub, a.row_bytes, a.pq, static_cast<size_t>(idx[0]), s_idx, a.zero, ctx);
                }
                if constexpr (PAIRED) paired_gu_store<1>(sums, slot, kTab);
                else wide_gu_store<16, 1, FUSE_SWIGLU>(a, sums, de, 1, 0, lid, gu_col, kTab, !direct);
              }
              if constexpr (PAIRED) paired_gu_reduce<1>(a, u, pass_mask, 1, lid, tg, kTab);
            } else {
              if constexpr (FUSE_SWIGLU) {
                const size_t e1[1] = {entry};
                down_swiglu_quant_prologue<DEC::kIL, NB, 1, kSlmCodes, kSlmScales, PAIRED>(
                    a.h, a.HW, a.inter_c, a.hoff, a.clamp, e1, 1, lid, kDnItems);
              }
              const int wg_tile0 = tg * tiles_per_task;
#pragma nounroll
              for (int tw = 0; tw < tiles_per_task; ++tw) {
                const int col0 = ((wg_tile0 + tw) * kDnItems + lid) * 16;
                simd<float, 16> out16;
#pragma nounroll
                for (int sub = 0; sub < 16 / R_ONE; ++sub) {
                  const auto wp_sub = iqk::iq_tile<DEC>(blob, col0 + sub * R_ONE, a.row_bytes, 0, a.packed);
                  if constexpr (FUSE_SWIGLU) {
                    out16.template select<R_ONE, 1>(sub * R_ONE) =
                        dp4a_down_rows<DEC, LK, SG, NB, R_ONE, kSlmCodes, kSlmScales>(wp_sub, a.row_bytes, a.zero, ctx);
                  } else {
                    out16.template select<R_ONE, 1>(sub * R_ONE) =
                        dp4a_rows_stream_pq<DEC, LK, SG, NB, R_ONE>(wp_sub, a.row_bytes, a.pq, entry, 0, a.zero, ctx);
                  }
                }
                esimd::block_store<float, 16>(a.partial + entry * a.H + col0, out16);
              }
            }
            continue;
          }

          auto run_pass = [&]<int MR>(int p0) SYCL_ESIMD_FUNCTION {
            const uint32_t pass_mask = m_lo;
            int idx[MR];
            iqk::iq_next_rows64<MR>(m_lo, m_hi, idx);
            size_t dst_e[MR], src_r[MR];
#pragma unroll
            for (int m = 0; m < MR; ++m) {
              dst_e[m] = wide_entry<RANKED>(a.rt, u, idx[m], a.kM, a.topk);
              src_r[m] = GU ? static_cast<size_t>(idx[m]) : dst_e[m];
            }
            const int live_mr = (n - p0) < MR ? (n - p0) : MR;
            if constexpr (GU) {
#pragma nounroll
              for (int turn = 0; turn < gu_turns; ++turn) {
                const int slot = PAIRED ? paired_gate_slot(lid, turn) : lid;
                const int gu_col = PAIRED ? tg * 32 + slot / 10 % 2 * 16 : tg * 16;
                const auto wp = iqk::iq_tile<DEC>(blob, gu_col, a.row_bytes, s_idx * NB, a.packed);
                simd<float, MR * 16> sums;
                if constexpr (FUSE_SWIGLU && MR <= iqk::kDotGateRows<DEC>) {
                  static_assert(NB == 2);
                  sums = iqk::iq_sparse_gate<DEC, LK, SG, MR>(wp, a.row_bytes, ctx, a.pq, src_r, s_idx, a.zero);
                } else {
                  sums = dpas_rows<DEC, LK, SG, NB, MR>(wp, a.row_bytes, ctx, a.pq, src_r, s_idx, a.zero);
                }
                if constexpr (PAIRED) paired_gu_store<MR>(sums, slot, kTab);
                else wide_gu_store<16, MR, FUSE_SWIGLU>(a, sums, dst_e, n, p0, lid, gu_col, kTab, !direct || p0 + MR < n);
              }
              if constexpr (PAIRED) paired_gu_reduce<MR>(a, u, pass_mask, n - p0, lid, tg, kTab);
            } else {
              if constexpr (FUSE_SWIGLU) {
                // Ranked steps have no launch that publishes K32 records.
                down_swiglu_quant_prologue<DEC::kIL, NB, MR, kSlmCodes, kSlmScales, (direct && sparse) || PAIRED>(
                    a.h, a.HW, a.inter_c, a.hoff, a.clamp, dst_e, live_mr, lid, kDnItems);
              }
              const int wg_tile0 = tg * tiles_per_task;
#pragma nounroll
              for (int tw = 0; tw < tiles_per_task; ++tw) {
                const int tile = (wg_tile0 + tw) * kDnItems + lid;
                const auto wp = iqk::iq_tile<DEC>(blob, tile * 16, a.row_bytes, 0, a.packed);
                simd<float, MR * 16> sums;
                if constexpr (sparse && MR <= 2) {
                  // Eight columns per decode instead of four (TP8) or
                  // two (TP4). Both halves stay inside one MX panel.
#pragma nounroll
                  for (int sub = 0; sub < 2; ++sub) {
                    auto half = wp;
                    if (half.packed) half.row += sub * 8;
                    else half.p += sub * 8 * a.row_bytes;
                    auto compute = [&]() SYCL_ESIMD_FUNCTION {
                      // Native IQ3_XXS loads each 98-byte block once, including its scale.
                      // Only compact weights need the live K32 gathers.
                      if constexpr (DEC::kType == IqType::iq3_s || DEC::kType == IqType::q3_k) {
                        if (iqk::iq_compact_down<DEC>(a.row_bytes))
                          return down_3bit_live<DEC, LK, SG, NB, MR, kSlmCodes, kSlmScales>(
                              half.p, a.row_bytes, a.hoff / 32, a.inter_c / 32, a.zero, ctx);
                      }
                      return dp4a_down_rows<DEC, LK, SG, NB, 8, kSlmCodes, kSlmScales, MR>(half, a.row_bytes, a.zero, ctx);
                    };
                    auto v = compute();
#pragma unroll
                    for (int m = 0; m < MR; ++m)
                      sums.template select<8, 1>(m * 16 + sub * 8) = v.template select<8, 1>(m * 8);
                  }
                } else if constexpr (FUSE_SWIGLU) {
                  sums = dpas_rows_slm<DEC, LK, SG, NB, MR, kSlmCodes, kSlmScales>(
                      wp, a.row_bytes, ctx, live_mr, a.hoff / 32, a.inter_c / 32, a.zero);
                } else {
                  sums = dpas_rows<DEC, LK, SG, NB, MR>(wp, a.row_bytes, ctx, a.pq, src_r, 0, a.zero);
                }
#pragma unroll
                for (int m = 0; m < MR; ++m) {
                  if (m >= live_mr) break;
                  esimd::block_store<float, 16>(a.partial + dst_e[m] * a.H + tile * 16, sums.template select<16, 1>(m * 16).read());
                }
              }
              if constexpr (FUSE_SWIGLU) {
                if (!direct || p0 + MR < n) esimd::barrier();
              }
            }
          };

          for (int p0 = 0; p0 < n;) {
            const int pr = iqk::iq_decode_width_mr(n - p0, kMaxMr, a.row2 != 0);
            if constexpr (kMaxMr >= 8) {
              if (pr == 8) { run_pass.template operator()<8>(p0); p0 += 8; continue; }
            }
            if (pr == 4) run_pass.template operator()<4>(p0);
            else if (pr == 2) run_pass.template operator()<2>(p0);
            else run_pass.template operator()<sparse ? 1 : iqk::kDpasTailRows<DEC>>(p0);
            p0 += pr;
          }
        }
      });
}

// Per-super-block streaming DP4A row accumulator for WideIqDp4aK: keeps only one super-block of
// weights and activations live at a time,
// while accumulating super-blocks b=0..NB-1 in the same order as the singleton path.
template <typename DEC, int LK, int SG, int NB, int R, int PR, bool GU>
inline simd<float, PR * R> dp4a_rows_stream(iqk::IqTile wp, const WideArgs &a, int s_idx, const size_t (&src_r)[PR],
                                            iqk::IqCtx &ctx) SYCL_ESIMD_FUNCTION {
#pragma clang fp reassociate(off)
  simd<float, PR * R * 8> acc(a.zero);
#pragma nounroll
  for (int b = 0; b < NB; ++b) {
    simd<int32_t, PR * 64> aq_b;
    simd<float, PR * 8> ad_b;
    const int sb = s_idx * NB + b;
#pragma unroll
    for (int m = 0; m < PR; ++m) {
      simd<int32_t, 64> qm;
      simd<float, 8> dm;
      if (a.pq.base) pq_load<1>(a.pq, src_r[m], sb, qm, dm);
      else if constexpr (GU) iqk::iq_quant<1, DEC::kIL>(a.x + src_r[m] * a.H + static_cast<size_t>(sb) * iqk::kQK, qm, dm);
      else if constexpr (DEC::kType == IqType::mxfp4)
        iqk::iq_quant_mx(a.h + src_r[m] * a.HW + sb * iqk::kQK, a.inter_c - sb * iqk::kQK, qm, dm);
      else iqk::iq_quant<1, DEC::kIL>(a.h + src_r[m] * a.HW + static_cast<size_t>(sb) * iqk::kQK, qm, dm);
      aq_b.template select<64, 1>(m * 64) = qm;
      ad_b.template select<8, 1>(m * 8) = dm;
    }
    dp4a_block<DEC, LK, SG, R, PR>(wp.block(b, DEC::BX), a.row_bytes, aq_b, ad_b, ctx, acc, sb, a.zero);
  }
  return iqk::half_sum<PR * R, 2>(iqk::half_sum<PR * R, 4>(iqk::half_sum<PR * R, 8>(acc)));
}

// Generic ranked-scratch dp4a wide IQ kernel (kM=64) covering all IQ types & TP2/4/8 down layouts.
template <typename DEC, int NB, int R, int MR, bool GU>
class WideIqDp4aK;

template <typename DEC, int NB, int R, int MR, bool GU>
sycl::event wide_iq_dp4a(sycl::queue &q, const WideArgs &a, int columns) {
  constexpr int LK = iqk::iq_lookup_mode<DEC, GU>(), SG = 2;
  constexpr int kTab = (LK == 3) ? DEC::kTableBytes : 0;
  constexpr int kRed = (GU ? 2 * kIqSMax : kIqDnItems) * MR * R * static_cast<int>(sizeof(float));

  const int items = GU ? (2 * a.S) : (a.G * a.S);
  const int tiles = GU ? (columns / R) : (a.H / (R * a.G));
  const int wg = a.cap > 0 ? a.cap : a.nl;

  return q.parallel_for<WideIqDp4aK<DEC, NB, R, MR, GU>>(
      sycl::nd_range<2>({static_cast<size_t>(wg), static_cast<size_t>(tiles) * items}, {1, static_cast<size_t>(items)}),
      [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
        esimd::slm_init<kTab + kRed>();
        const int g0 = static_cast<int>(it.get_group(0));
        const int j = static_cast<int>(it.get_group(1));
        const int lid = static_cast<int>(it.get_local_id(1));
        const int g_idx = GU ? (lid >= a.S ? 1 : 0) : (lid / a.S);
        const int s_idx = GU ? (lid - g_idx * a.S) : (lid - g_idx * a.S);
        const int n0 = GU ? (j * R) : ((j * a.G + g_idx) * R);
        iqk::IqCtx ctx = iqk::iq_ctx<DEC::kIL>();
        bool ready = false;
        for (int hi = g0; hi < a.nl; hi += wg) {
          int u = hi;
          if (a.cap > 0) {
            if (hi >= a.rt->hot_n) break;
            u = a.rt->hot[hi];
            if (u >= a.nl) break;
          }
          if (u >= a.rt->count) continue;
          const uint8_t *blob = a.rt->blob[u];
          uint32_t m_lo = a.rt->mask[u];
          uint32_t m_hi = a.rt->mask_hi[0][u];
          const int n = __builtin_popcount(m_lo) + __builtin_popcount(m_hi);
          if (!blob || n == 0) continue;
          if constexpr (LK == 3) {
            if (!ready) iqk::iq_slm_table<DEC>(lid, items);
            ready = true;
          }
          const uint32_t section = GU ? (g_idx ? a.up_off : a.gate_off) : a.down_off;
          const auto wp = iqk::iq_tile<DEC>(blob + section, n0, a.row_bytes, s_idx * NB, a.packed);

          auto run_pass = [&]<int PR>(int p0) SYCL_ESIMD_FUNCTION {
            int idx[PR];
            moed::iq_next_rows64<PR>(m_lo, m_hi, idx);
            size_t dst_e[PR], src_r[PR];
#pragma unroll
            for (int m = 0; m < PR; ++m) {
              dst_e[m] = wide_entry<true>(a.rt, u, idx[m], a.kM, a.topk);
              src_r[m] = GU ? static_cast<size_t>(idx[m]) : dst_e[m];
            }
            simd<float, PR * R> sums = dp4a_rows_stream<DEC, LK, SG, NB, R, PR, GU>(wp, a, s_idx, src_r, ctx);
            if constexpr (GU) {
              wide_gu_store<R, PR, false>(a, sums, dst_e, n, p0, lid, j * R, kTab);
            } else {
              if (a.S > 1) {
                esimd::slm_block_store<float, PR * R>(kTab + static_cast<uint32_t>(lid * PR * R * sizeof(float)), sums);
                esimd::barrier();
                if (s_idx == 0) {
                  for (int p = 1; p < a.S; ++p)
                    sums += esimd::slm_block_load<float, PR * R>(kTab + static_cast<uint32_t>((lid + p) * PR * R * sizeof(float)));
                }
              }
              if (s_idx == 0) {
#pragma unroll
                for (int m = 0; m < PR; ++m) {
                  if (p0 + m >= n) break;
                  esimd::block_store<float, R>(a.partial + dst_e[m] * a.H + n0, sums.template select<R, 1>(m * R).read());
                }
              }
              if (a.S > 1) esimd::barrier();
            }
          };

          for (int p0 = 0; p0 < n;) {
            if constexpr (MR > 1) {
              const int pr = iq_pass_rows_n(n - p0, MR, a.row2 != 0);
              if (pr == 1) run_pass.template operator()<1>(p0);
              else if (pr == 2) run_pass.template operator()<2>(p0);
              else if constexpr (MR > 2) run_pass.template operator()<MR>(p0);
              p0 += pr;
            } else {
              run_pass.template operator()<1>(p0);
              p0 += 1;
            }
          }
        }
      });
}

void wide_iq_check(const MoeShape &s, const MoeWeights &w, int kM) {
  const IqBlobLayout &l = w.iq;
  const int ic = l.inter_c(), ho = s.card >= 0 && s.card < l.cards ? l.h_off(s.card) : -1;
  const bool pad_ok = l.cards == 2 ? (l.dn_tiles() == 5 && l.h_pad % 128 == 0)
                    : l.cards == 4 ? (l.dn_tiles() == 3 && ic % 64 == 0 && ho >= 0 && ho % 64 == 0 && ho + ic <= l.dn_k())
                                   : (l.dn_tiles() == 2 && ic % 32 == 0 && ho >= 0 && ho % 32 == 0 && ho + ic <= l.dn_k());
  const bool k_ok = l.h_pad == 0 ? (ic % iq_native_weights(l.dn) == 0) : (ic % 16 == 0 && pad_ok && l.dn_k() == ic + l.h_pad && l.dn_k() <= std::max(s.inter, s.shared_inter));
  if (!s.iq || !s.tp || s.rot || s.a8 || s.down_bf16 || kM > kStepRows64 || l.hidden != s.hidden || l.inter != s.inter || l.cards != s.cards ||
      s.hidden % 512 || s.hidden / 512 > kIqSMax || !k_ok)
    throw std::invalid_argument("moe_iq wide: invalid IQ layout or shape for steps up to 64 rows");
}

bool can_wide_grouped_sub32(const MoeShape &s, const MoeWeights &w, int rows) {
  if (rows < 1 || rows > kStepRows32) return false;
  if (!can_fuse_swiglu_down(s, w.iq)) return false;
  if (const auto e = util::env_text("XEN_IQ_GU"); e && !e->empty()) return false;
  if (const auto e = util::env_text("XEN_IQ_DN"); e && !e->empty()) return false;
  if (!util::env_unless_zero("XEN_IQ_PREQ") || util::env_is_one("XEN_IQ_HPQ")) return false;
  return true;
}

template <int kM>
sycl::event wide_iq_gate_up(sycl::queue &q, const MoeShape &s, int rows, const bf16 *x, const MoeWeights &w, const MoeScratch &sc,
                            int live, bool pair_shared = false) {
  wide_iq_check(s, w, kM);
  constexpr bool kRanked = kM > kStepRows32;
  const IqBlobLayout &l = w.iq;
  WideArgs a{};
  a.rt = sc.route, a.x = x, a.h = sc.h, a.partial = sc.partial;
  a.H = s.hidden, a.HW = std::max(s.inter, s.shared_inter), a.kM = kM, a.topk = s.topk;
  a.S = s.hidden / (2 * iqk::kQK), a.G = 4, a.inter_c = l.inter_c(), a.tiles_per_task = 1;
  a.packed = l.mx_gu;
  a.row_bytes = static_cast<uint32_t>(l.gu_row_bytes()), a.gate_off = static_cast<uint32_t>(l.gate), a.up_off = static_cast<uint32_t>(l.up);
  a.clamp = s.act_clamp, a.zero = 0.f;
  a.hoff = l.h_off(s.card);
  if (l.cards == 2) {
    a.h_pad = l.h_pad, a.pad_at = s.card == 0 ? l.inter_c() : 0;
  } else if (l.h_pad > 0 && l.cards == 4) {
    for (int z = 0; z < l.dn_k(); z += 64)
      if (z < a.hoff || z >= a.hoff + l.inter_c()) a.pad64 |= 1u << (z / 64);
  } else if (l.h_pad > 0) {
    for (int z = 0; z < l.dn_k(); z += 32)
      if (z < a.hoff || z >= a.hoff + l.inter_c()) a.pad32 |= 1u << (z / 32);
  }
  const int slots = kM * s.topk, nl = live < 0 || live > slots ? slots : live;
  a.nl = nl, a.cap = util::env_unless_zero("XEN_IQ_GRID6") ? iq_grid_rows(nl, std::min(rows, kM)) : 0;
  a.pairs = a.cap > 0 ? std::min(rows, kM) * s.topk : 0;
  if (a.pairs > kListedPasses * kMaxMr) a.pairs = 0;
  a.row2 = util::env_unless_zero("XEN_IQ_ROW2") ? 1 : 0;

  if (util::env_unless_zero("XEN_IQ_PREQ") && sc.partial) {
    const size_t rec = static_cast<size_t>(s.hidden) + s.hidden / 8;
    // At kM=64 ranked scratch uses [0, 64*(topk+1)), leaving >= 928 fp32 rows at the tail of sc.partial.
    const size_t pq_off = kRanked ? (static_cast<size_t>(kM) * (s.topk + 1) * s.hidden)
                                  : (static_cast<size_t>(kM) * s.topk * kM * s.hidden);
    uint8_t *dst = reinterpret_cast<uint8_t *>(sc.partial + pq_off);
    a.pq = Pq{dst, rec, static_cast<uint32_t>(s.hidden)};
    a.work_ctr = &sc.route->iq_gu_task;
    if (pair_shared) dispatch_shared_gate_up(q, s, rows, kM, x, w, sc, 0, dst);
    else if (l.gu == IqType::iq4_xs) prequant_x<true, 2>(q, std::min(rows, kM), x, s.hidden, dst);
    else prequant_x<false, 2>(q, std::min(rows, kM), x, s.hidden, dst);
  }

  const bool fuse_swiglu = a.pq.base != nullptr && can_fuse_swiglu_down(s, l);
  return iqk::iq_dispatch(l.gu, [&]<typename DEC>() -> sycl::event {
    if (fuse_swiglu) return wide_iq_grouped<DEC, 2, true, kRanked, true>(q, a, l.inter_c());
    if constexpr (kRanked) {
      if (a.pq.base && (l.cards == 4 || l.cards == 8))
        return wide_iq_grouped<DEC, 2, true, true, false>(q, a, l.inter_c());
      constexpr int MR = DEC::BX >= 136 ? 2 : 4;
      return wide_iq_dp4a<DEC, 2, 8, MR, true>(q, a, l.inter_c());
    }
    throw std::invalid_argument("wide_iq_gate_up: unexpected dispatch");
  });
}

template <int kM>
sycl::event wide_iq_down(sycl::queue &q, const MoeShape &s, int rows, const MoeWeights &w, const MoeScratch &sc, int live) {
  wide_iq_check(s, w, kM);
  constexpr bool kRanked = kM > kStepRows32;
  const IqBlobLayout &l = w.iq;
  WideArgs a{};
  a.rt = sc.route, a.h = sc.h, a.partial = sc.partial;
  a.H = s.hidden, a.HW = std::max(s.inter, s.shared_inter), a.kM = kM, a.topk = s.topk;
  a.G = iq_dn_groups(l.inter_c(), l.h_pad, 0), a.inter_c = l.inter_c(), a.hoff = l.h_off(s.card);
  a.tiles_per_task = iqk::iq_pk_down_tiles_per_task(rows, s.hidden / 256);
  a.packed = l.mx_dn;
  a.row_bytes = static_cast<uint32_t>(l.device_dn_row_bytes()), a.down_off = static_cast<uint32_t>(l.down);
  a.clamp = s.act_clamp, a.zero = 0.f;
  const int slots = kM * s.topk, nl = live < 0 || live > slots ? slots : live;
  a.nl = nl, a.cap = util::env_unless_zero("XEN_IQ_GRID6") ? iq_grid_rows(nl, std::min(rows, kM)) : 0;
  a.pairs = a.cap > 0 ? std::min(rows, kM) * s.topk : 0;
  if (a.pairs > kListedPasses * kMaxMr) a.pairs = 0;
  a.row2 = util::env_unless_zero("XEN_IQ_ROW2") ? 1 : 0;

  const bool preq_on = util::env_unless_zero("XEN_IQ_PREQ");
  const bool fuse_swiglu = preq_on && sc.partial != nullptr && can_fuse_swiglu_down(s, l);
  const int dn_nb = l.dn_tiles();
  auto grouped = [&]<bool FUSE>() {
    a.S = 1;
    a.work_ctr = sc.partial ? &sc.route->iq_dn_task : nullptr;
    return iqk::iq_dispatch(l.dn, [&]<typename DEC>() {
      return dn_nb == 2 ? wide_iq_grouped<DEC, 2, false, kRanked, FUSE>(q, a, a.H)
                        : wide_iq_grouped<DEC, 3, false, kRanked, FUSE>(q, a, a.H);
    });
  };
  if (fuse_swiglu) return grouped.template operator()<true>();

  // The activation scratch record spans complete tiles, including a zero-filled tail.
  const size_t K = static_cast<size_t>(l.dn_tiles()) * 256, hrow = static_cast<size_t>(a.HW) * 2;
  const bool pq = preq_on && iq_h_pq_fits(static_cast<int>(K), a.HW);
  if (pq) {
    uint8_t *dst = reinterpret_cast<uint8_t *>(sc.h) + 2 * K;
    a.pq = Pq{dst, hrow, static_cast<uint32_t>(K)};
    const int k = l.dn_k();
    const uint32_t doff = static_cast<uint32_t>(K);
    if (l.dn == IqType::iq4_xs && k % (2 * iqk::kQK)) prequant_h<true, 1, kRanked>(q, sc.route, nl, sc.h, a.HW, k, kM, s.topk, dst, hrow, doff);
    else if (l.dn == IqType::iq4_xs) prequant_h<true, 2, kRanked>(q, sc.route, nl, sc.h, a.HW, k, kM, s.topk, dst, hrow, doff);
    else if (k % (2 * iqk::kQK)) prequant_h<false, 1, kRanked>(q, sc.route, nl, sc.h, a.HW, k, kM, s.topk, dst, hrow, doff);
    else prequant_h<false, 2, kRanked>(q, sc.route, nl, sc.h, a.HW, k, kM, s.topk, dst, hrow, doff);
  }

  if constexpr (kRanked) {
    if (a.pq.base && (l.cards == 4 || l.cards == 8) && (dn_nb == 2 || dn_nb == 3))
      return grouped.template operator()<false>();
    return iqk::iq_dispatch(l.dn, [&]<typename DEC>() {
      a.S = 1;
      if (dn_nb == 1) return wide_iq_dp4a<DEC, 1, 4, 4, false>(q, a, a.H);
      if (dn_nb == 3) return wide_iq_dp4a<DEC, 3, 2, 1, false>(q, a, a.H);
      if (dn_nb == 5) return wide_iq_dp4a<DEC, 5, 2, 1, false>(q, a, a.H);
      if (dn_nb % 2) throw std::invalid_argument("wide_iq_down: odd card rows need 1, 3 or 5 super-blocks");
      a.S = dn_nb / 2;
      return wide_iq_dp4a<DEC, 2, 4, 4, false>(q, a, a.H);
    });
  }
  throw std::invalid_argument("wide_iq_down: unexpected dispatch");
}

#include "moe_small_fused.hpp"

inline bool can_pair_iq(const MoeShape &s, const MoeWeights &w, const MoeScratch &sc, int rows, int kM, int gu, int dn) {
  return s.iq && !s.w8() && iqk::iq_paired_shape(s.cards, rows, w.iq.gu, w.iq.dn) &&
         kM <= kStepRows32 && rows <= kM && s.topk == 6 && s.hidden == 5120 && s.inter == 2304 &&
         s.shared_inter == 2304 && sc.partial && can_b1_fused_iq(s, w, sc, gu, dn) &&
         util::env_unless_zero("XEN_IQ_GRID6") && util::env_unless_zero("XEN_IQ_ROW2") &&
         reinterpret_cast<uintptr_t>(w.shared_gu.w) % 16 == 0 &&
         reinterpret_cast<uintptr_t>(w.shared_down.w) % 16 == 0;
}

// Pair shared and routed work without changing the partials contract.
// Both the ordinary combine and deferred mHC read the original slot order.
inline void dispatch_paired_iq(sycl::queue &q, const MoeShape &s, int rows, int kM, const bf16 *x, const MoeWeights &w,
                               const MoeScratch &sc, MoeEvents &events) {
  // TP4 is the largest local shard. Store two BF16 projections,
  // one byte per code and one FP32 scale per 32 codes in each h row.
  static_assert((2304 / 4) * 5 + (2304 / 4 / 32) * sizeof(float) <= 2304 * sizeof(bf16));
  const auto &l = w.iq;
  const auto sh = wide_shared_args(s, rows, kM, x, w, sc);
  WideArgs a{};
  a.rt = sc.route;
  a.h = sc.h;
  a.partial = sc.partial;
  a.H = s.hidden;
  a.HW = s.inter;
  a.kM = kM;
  a.topk = s.topk;
  a.nl = rows * s.topk;
  a.cap = iq_grid_rows(a.nl, rows);
  a.pairs = a.nl;
  a.row2 = 1;
  a.inter_c = l.inter_c();
  a.hoff = l.h_off(s.card);
  a.clamp = s.act_clamp;
  a.zero = 0.f;
  a.S = s.hidden / (2 * iqk::kQK);
  a.tiles_per_task = 1;
  a.packed = l.mx_gu;
  a.inspect = sc.pending != nullptr;
  a.down_il = l.dn == IqType::iq4_xs;
  a.gate_off = static_cast<uint32_t>(l.gate);
  a.up_off = static_cast<uint32_t>(l.up);
  a.row_bytes = static_cast<uint32_t>(l.gu_row_bytes());
  a.pq = Pq{small_x(s, kM, sc), static_cast<size_t>(s.hidden + s.hidden / 8), static_cast<uint32_t>(s.hidden)};
  events.gate_up = iqk::iq_dispatch(l.gu, [&]<typename DEC>() -> sycl::event {
    if constexpr (iqk::iq_paired_type(DEC::kType))
      return wide_iq_grouped<DEC, 2, true, false, true, true>(q, a, a.inter_c, sh);
    throw std::invalid_argument("paired IQ gate/up format");
  });
  a.S = 1;
  a.tiles_per_task = iqk::iq_pk_down_tiles_per_task(rows, s.hidden / 256);
  a.packed = l.mx_dn;
  a.down_off = static_cast<uint32_t>(l.down);
  a.row_bytes = static_cast<uint32_t>(l.device_dn_row_bytes());
  a.pq = {};
  events.down = iqk::iq_dispatch(l.dn, [&]<typename DEC>() -> sycl::event {
    if constexpr (iqk::iq_paired_type(DEC::kType))
      return l.dn_tiles() == 2 ? wide_iq_grouped<DEC, 2, false, false, true, true>(q, a, a.H, sh)
                               : wide_iq_grouped<DEC, 3, false, false, true, true>(q, a, a.H, sh);
    throw std::invalid_argument("paired IQ down format");
  });
}

}  // namespace iq_wide

template <int kM>
MoeEvents decode_shape(sycl::queue &q, const MoeShape &s, int rows, const bf16 *x, const MoeWeights &w, const MoeScratch &sc, const MoeWire *wire,
                       int parity, bf16 *out, int gu_ksplit, int dn_ksplit, const MoeCpuLink *cpu) {
  MoeEvents e;
  const bool fuse8 = s.a8 && s.a8_fuse;
  MoeCpuLink link = cpu ? *cpu : MoeCpuLink{};
  // Only the subgroup route publishes CPU requests. Join them directly in
  // combine, except when the profiler needs the wait event or a deferred
  // mixer consumes materialized partials.
  if (s.iq && link.mail && !sc.pending && !sc.stamps && !q.has_property<sycl::property::queue::enable_profiling>())
    link.join = true;
  if (sc.pending) link.join = false;
  const bool small = iq_wide::can_small_iq(s, w, sc, rows, kM, gu_ksplit, dn_ksplit) &&
                     !q.has_property<sycl::property::queue::enable_profiling>();
  const bool paired = iq_wide::can_pair_iq(s, w, sc, rows, kM, gu_ksplit, dn_ksplit) &&
                      !q.has_property<sycl::property::queue::enable_profiling>();
  const bool direct = small && !sc.pending && (!link.mail || cpu_join(link));
  bool prepared = false;
  if (small || paired) iq_wide::wide_iq_check(s, w, kM);
  // At one row the v3 GEMM and subgroup route beat the fused work groups on B70.
  const bool single_ds = rows == 1 && s.route == MoeRouteMode::sqrt_softplus_norm;
  if (!single_ds && !fuse8 && moe_esimd::can_fuse_router_route<kM>(s, rows, w, sc, link)) {
    e.router = moe_esimd::dispatch_fused<kM>(q, s, rows, x, w, sc);
  } else {
    if (fuse8) {  // x's rotate + quantise in the router's launch
      RotQuantJob j;
      j.src = x, j.dst = sc.xq, j.scl = sc.xs, j.rows = kM, j.cols = s.hidden, j.ld = s.hidden, j.rot = s.rot;
      e.router = dense_gemm_rq(q, rows, x, w.router, sc.logits, j);
    } else {
      DenseWeights rw = w.router;
      if (!single_ds && rows <= 8 && s.iq) rw.l2 = DenseL2::stream;
      e.router = dense_gemm(q, rows, x, rw, sc.logits);
    }
    stamp_part(q, sc, 0);
    if ((small || paired) && iqk::iq_route_prequant(kM, w.iq.gu) && moe_esimd::can_route_esimd<kM>(s, rows, link)) {
      e.route = moe_esimd::dispatch_route_esimd<kM>(q, s, rows, sc.logits, w.router.n, w.blobs, sc.route, sc.hits,
                                                   w.route_bias, x, iq_wide::small_x(s, kM, sc));
      prepared = true;
    } else {
      e.route = route_shape<kM>(q, s, rows, sc.logits, w.router.n, w.blobs, sc.route, sc.hits, x, w.cold, link, w.route_bias);
    }
    stamp_part(q, sc, 1);
  }
  const int ks = gu_ksplit > 0 ? gu_ksplit : kGateUpKSplit;
  // TP4's 160-column quarters read no faster with another split; gate_up ks 4 / 16 are no better than 8.
  const int dks = dn_ksplit > 0 ? dn_ksplit : s.tp && moe_tp_piece(s.inter_local()) == kQuarter ? 1 : kDownKSplit;
  const int HW = std::max(s.inter, s.shared_inter), hrows = kM * s.topk * kM;  // the routed slots x kM rows
  // A 1-2-row step runs the W4A8 gate_up / down at compute shape 2 (the h / partial layout keeps kM rows; rows >= 2
  // are not written), bit-identical to shape 8. Shape 1 (s8 x s4 DPAS repeat count 1, 2 and 3) changed row 0's bits,
  // unexplained, so it is not used. The 32-row shape's h epilogue would need 128 KiB of SLM at k split 8: h by its
  // own launch (rot_quant: the epilogue's bits).
  bool h8g = false;
  if constexpr (kM <= 16) {
    h8g = true;
    if (kM == 4 && fuse8 && s.a8_h_in_gate_up && rows <= 2) {
      e.gate_up = gate_up8g_ks<kM, 2>(q, s, x, w, sc, ks);
      stamp_part(q, sc, 2);
      e.down = down_ks<kM, true, false, 2>(q, s, w, sc, dks);
    } else if (fuse8 && s.a8_h_in_gate_up) {  // x in the router's launch, h in gate_up's epilogue: no extra launch
      e.gate_up = gate_up8g_ks<kM>(q, s, x, w, sc, ks);
      stamp_part(q, sc, 2);
      e.down = down_ks<kM, true>(q, s, w, sc, dks);
    } else {
      h8g = false;
    }
  }
  if (h8g) {
  } else if (fuse8) {  // x quantised by the router's launch; h by its own launch or inside down
    e.gate_up = gate_up_ks<kM, true>(q, s, x, x, w, sc, ks);
    if (s.a8_h_in_down && kM <= 16) {
      stamp_part(q, sc, 2);
      e.down = down_ks<kM, true, true>(q, s, w, sc, dks);
    } else {
      rot_quant<kHalf>(q, s.rot, hrows, s.inter_local(), HW, sc.h, sc.hq, sc.hs);
      stamp_part(q, sc, 2);
      e.down = down_ks<kM, true>(q, s, w, sc, dks);
    }
  } else if (s.a8) {  // x (rotated under rot) -> int8 per 128-group, all kM rows; h likewise per 64-group
    rot_quant<kGroup>(q, s.rot, kM, s.hidden, s.hidden, x, sc.xq, sc.xs);
    e.gate_up = gate_up_ks<kM, true>(q, s, x, x, w, sc, ks);
    rot_quant<kHalf>(q, s.rot, hrows, s.inter_local(), HW, sc.h, sc.hq, sc.hs);
    stamp_part(q, sc, 2);
    e.down = down_ks<kM, true>(q, s, w, sc, dks);
  } else if (s.w8()) {  // 8-bit experts: their own stamps
    w8_experts<kM>(q, s, rows, std::min(rows, kM) * s.topk, x, w, sc, ks, dks, e);
  } else {
    const bf16 *xr = x;
    if (s.rot) {  // the routed experts' input in the rotated basis
      moe_hadamard_rows(q, rows, s.hidden, s.hidden, x, sc.xr, kGroup);
      xr = sc.xr;
    }
    // The step's live slots only (rows x topk; a 1-row step used to launch 4 x topk), and a 1- / 2-row step
    // computes 1 / 2 rows (DPAS repeat count), bit-identical.
    // Both IQ fast paths skip null blobs and retain original slot indices for combine.
    const int live_r = std::min(rows, kM) * s.topk;
    if (s.iq) {
      if (rows == 1 && iq_wide::can_b1_fused_iq(s, w, sc, gu_ksplit, dn_ksplit)) {
        e.gate_up = iq_wide::dispatch_b1_fused_gu(q, s, kM, x, w, sc, live_r, single_ds, link.mail != nullptr);
        stamp_part(q, sc, 2);
        e.down = iq_wide::dispatch_b1_fused_dn(q, s, kM, w, sc, live_r, link.mail != nullptr);
      } else if (small || paired) {
        // Wide shapes, IQ4_XS and routers without quantization all use this launch.
        if (!prepared) {
          auto *pq = iq_wide::small_x(s, kM, sc);
          if (w.iq.gu == IqType::iq4_xs) iq_wide::prequant_x<true, 2>(q, rows, x, s.hidden, pq);
          else iq_wide::prequant_x<false, 2>(q, rows, x, s.hidden, pq);
        }
        if (paired) iq_wide::dispatch_paired_iq(q, s, rows, kM, x, w, sc, e);
        else iq_wide::dispatch_small_iq(q, s, rows, kM, x, w, sc, direct, e);
      } else {
        IqConfig iq_cfg;
        iq_cfg.hot = 1;  // the route launch above wrote MoeRoute::hot
        const bool use_wide_sub32 = iq_wide::can_wide_grouped_sub32(s, w, rows);
        // The shared expert and routed input quantization are independent.
        // Keep IQ4_XS's interleaved activations and the separate shared
        // gate/up event used by profiling queues.
        const bool pair_shared = use_wide_sub32 && rows > 1 && sc.partial && !sc.stamps && !gu_ksplit &&
                                 w.iq.gu != IqType::iq4_xs && !q.has_property<sycl::property::queue::enable_profiling>();
        if (use_wide_sub32) e.gate_up = iq_wide::wide_iq_gate_up<kM>(q, s, rows, x, w, sc, live_r, pair_shared);
        else moe_iq_gate_up(q, s, kM, rows, x, w, sc, live_r, iq_cfg);
        if (!pair_shared) e.gate_up = dispatch_shared_gate_up(q, s, rows, kM, x, w, sc, gu_ksplit);
        stamp_part(q, sc, 2);
        // Matches WideIqGroupedK's direct sparse specialization. Its SLM
        // prologue reads the records published by the shared-down launch.
        const bool prepare = use_wide_sub32 && sc.partial && iqk::stream_iq(w.iq.dn);
        if (prepare) dispatch_shared_down(q, s, rows, kM, w, sc, dn_ksplit, w.iq.inter_c());
        if (use_wide_sub32) e.down = iq_wide::wide_iq_down<kM>(q, s, rows, w, sc, live_r);
        else moe_iq_down(q, s, kM, rows, w, sc, live_r, iq_cfg);
        if (!prepare) e.down = dispatch_shared_down(q, s, rows, kM, w, sc, dn_ksplit);
      }
    } else {
      const int live = live_r;
      // 5-7 rows on the 8-row shape likewise
      const int mc = (kM == 4 && rows <= 2) || (kM == 8 && rows >= 5 && rows <= 7) ? rows : 0;
      bool done = false;
      if constexpr (kM == 4) {
        if (mc == 1) e.gate_up = gate_up_ks<4, false, 1>(q, s, x, xr, w, sc, ks, live), done = true;
        if (mc == 2) e.gate_up = gate_up_ks<4, false, 2>(q, s, x, xr, w, sc, ks, live), done = true;
      } else if constexpr (kM == 8) {
        if (mc == 5) e.gate_up = gate_up_ks<8, false, 5>(q, s, x, xr, w, sc, ks, live), done = true;
        if (mc == 6) e.gate_up = gate_up_ks<8, false, 6>(q, s, x, xr, w, sc, ks, live), done = true;
        if (mc == 7) e.gate_up = gate_up_ks<8, false, 7>(q, s, x, xr, w, sc, ks, live), done = true;
      }
      if (!done) e.gate_up = gate_up_ks<kM, false>(q, s, x, xr, w, sc, ks, live);
      if (s.rot)  // the routed slots' h, this card's inter_local columns ([slot][row][max(inter, shared_inter)])
        moe_hadamard_rows(q, hrows, s.inter_local(), HW, sc.h, sc.h, kHalf);
      stamp_part(q, sc, 2);
      done = false;
      if constexpr (kM == 4) {
        if (mc == 1) e.down = down_ks<4, false, false, 1>(q, s, w, sc, dks, live, rows), done = true;
        if (mc == 2) e.down = down_ks<4, false, false, 2>(q, s, w, sc, dks, live, rows), done = true;
      } else if constexpr (kM == 8) {
        if (mc == 5) e.down = down_ks<8, false, false, 5>(q, s, w, sc, dks, live, rows), done = true;
        if (mc == 6) e.down = down_ks<8, false, false, 6>(q, s, w, sc, dks, live, rows), done = true;
        if (mc == 7) e.down = down_ks<8, false, false, 7>(q, s, w, sc, dks, live, rows), done = true;
      }
      if (!done) e.down = down_ks<kM, false>(q, s, w, sc, dks, live, rows);
    }
    if (link.mail && !cpu_join(link)) e.cpu_wait = cpu_wait<kM>(q, s, x, w, sc, link);
  }
  if (!s.w8()) stamp_part(q, sc, 3);
  e.combine = combine_by_wire<kM>(q, s, rows, sc, wire, parity, out, direct);
  return e;
}

// A step of 33-64 rows on the 64-row shape, or of 65-128 rows on the 128-row shape (bf16 x; moe_decode has refused rot,
// a8 and the CPU path). The router runs as dense_gemm's launches; route, gate_up, down and the combine are one launch
// each over the step's unique experts, which is where a wide step saves against two of half its rows (202 against
// 2 x 148 unique experts per layer at 16 streams x 4 rows, recorded routes). gate_up and down launch the capped slot
// grid and an overflow launch each (split_slots); the 8-bit experts (the 64-row shape only) launch every listed slot.
template <int kM>
MoeEvents decode_wide(sycl::queue &q, const MoeShape &s, int rows, const bf16 *x, const MoeWeights &w, const MoeScratch &sc, const MoeWire *wire, int parity,
                      bf16 *out, int gu_ksplit, int dn_ksplit, const MoeCpuLink *cpu = nullptr) {
  static_assert(kM > kStepRows32, "decode_wide: the shapes above 32 rows");
  MoeEvents e;
  MoeCpuLink link = cpu ? *cpu : MoeCpuLink{};
  if (link.mail) link.join = !sc.pending && !sc.stamps && !q.has_property<sycl::property::queue::enable_profiling>();
  e.router = dense_gemm(q, rows, x, w.router, sc.logits);
  stamp_part(q, sc, 0);
  e.route = route_shape<kM>(q, s, rows, sc.logits, w.router.n, w.blobs, sc.route, sc.hits, x, w.cold, link, w.route_bias);
  stamp_part(q, sc, 1);
  const int ks = gu_ksplit > 0 ? gu_ksplit : kGateUpKSplit;
  const int dks = dn_ksplit > 0 ? dn_ksplit : s.tp && moe_tp_piece(s.inter_local()) == kQuarter ? 1 : kDownKSplit;
  const int live = std::min(rows * s.topk, s.per_card());  // the route lists no more slots than the card has experts
  if (s.iq) {
    if constexpr (kM == kStepRows64) {
      // The shared expert launch also quantizes x, as in decode_shape. IQ4_XS
      // needs interleaved records. Stamps and profiling need separate launches.
      const bool pair_shared = iq_wide::can_fuse_swiglu_down(s, w.iq) && sc.partial && !sc.stamps && gu_ksplit <= 0 &&
                               w.iq.gu != IqType::iq4_xs && util::env_unless_zero("XEN_IQ_PREQ") &&
                               !q.has_property<sycl::property::queue::enable_profiling>();
      e.gate_up = iq_wide::wide_iq_gate_up<kStepRows64>(q, s, rows, x, w, sc, live, pair_shared);
      if (!pair_shared) e.gate_up = dispatch_shared_gate_up(q, s, rows, kStepRows64, x, w, sc, gu_ksplit);
      stamp_part(q, sc, 2);
      iq_wide::wide_iq_down<kStepRows64>(q, s, rows, w, sc, live);
      e.down = dispatch_shared_down(q, s, rows, kStepRows64, w, sc, dn_ksplit);
      if (link.mail && !cpu_join(link)) e.cpu_wait = cpu_wait_wide(q, s, sc, link);
      stamp_part(q, sc, 3);
    } else {
      throw std::invalid_argument("moe_decode: iq wide steps support up to 64 rows");
    }
  } else if (s.w8()) {
    w8_experts<kM>(q, s, rows, live, x, w, sc, ks, dks, e);
  } else {
    const SlotSplit split = split_slots(live, rows);
    e.gate_up = gate_up_slots<kM>(q, s, x, x, w, sc, ks, live, split);
    stamp_part(q, sc, 2);
    e.down = down_slots<kM>(q, s, w, sc, dks, live, rows, split);
    stamp_part(q, sc, 3);
  }
  e.combine = combine_by_wire<kM>(q, s, rows, sc, wire, parity, out);
  return e;
}
}  // namespace

MoeEvents moe_decode(sycl::queue &q, const MoeShape &s, int rows, const bf16 *x, const MoeWeights &w, const MoeScratch &sc, const MoeWire *wire,
                     int parity, bf16 *out, int gu_ksplit, int dn_ksplit, const MoeCpuLink *cpu) {
  if (rows < 1 || rows > kMoeRows || rows > s.rows_cap)
    throw std::invalid_argument("moe_decode: " + std::to_string(rows) + " rows, the scratch holds steps of 1.." + std::to_string(std::min(s.rows_cap, kMoeRows)) +
                                " (MoeShape::rows_cap)");
  if (rows > kStepRows32 && (s.rot || s.a8 || (cpu && cpu->mail && (!s.iq || rows > kMoeCpuRows))))
    throw std::invalid_argument("moe_decode: above 32 rows use bf16 x only, CPU offload requires IQ and at most 64 rows");
  if (s.iq && (!s.tp || s.rot || s.a8 || s.down_bf16 || rows > kStepRows64 || w.iq.gu == IqType::none || w.iq.dn == IqType::none ||
               w.iq.hidden != s.hidden || w.iq.inter != s.inter || w.iq.cards != s.cards))
    throw std::invalid_argument("moe_decode: iq needs tp, no rot / a8 / down_bf16, steps of up to 64 rows and MoeWeights::iq of this shape");
  if (s.rot && !s.a8 && (!sc.xr || s.hidden % kGroup || s.inter_local() % kHalf)) throw std::invalid_argument("moe_decode: rot needs sc.xr and 128 / 64-aligned shapes");
  if (s.a8 && (!s.tp || !sc.xq || !sc.xs || !sc.hq || !sc.hs || s.hidden % kGroup || s.inter_local() % kHalf))
    throw std::invalid_argument("moe_decode: a8 needs tp, sc.xq / xs / hq / hs and 128 / 64-aligned shapes");
  if ((s.cards != 1 && s.cards != 2 && s.cards != kWireCardsMax && s.cards != kWireOctMax) || s.card < 0 || s.card >= s.cards || s.experts % s.cards ||
      s.experts > kMoeMaxExperts || s.topk < 1 || s.topk > kMoeMaxTopk || s.experts % 4)
    throw std::invalid_argument("moe_decode: shape");
  if ((s.cards == kWireCardsMax || s.cards == kWireOctMax) && !s.tp) throw std::invalid_argument("moe_decode: 4/8 cards run the expert TP layout only");
  if (s.hidden % kGroup || s.inter % kGroup || s.shared_inter % (kKCall * s.cards) || (s.shared_inter / kW) % s.cards ||
      s.hidden % kCombineCols)
    throw std::invalid_argument("moe_decode: hidden and inter must be multiples of 128 (shared inter split by 16-k calls)");
  // The router: [experts][hidden] + the shared gate's row E (MoeShape::shared_gate), padded to a multiple of 16 rows
  // (dense_gemm); the logits' row stride is router.n.
  if (w.router.n < s.experts + (s.shared_gate ? 1 : 0) || w.router.k != s.hidden || w.router.kind != DenseKind::bf16)
    throw std::invalid_argument(s.shared_gate ? "moe_decode: router must be bf16 [experts + 1][hidden] (row experts = the shared gate)"
                                              : "moe_decode: router must be bf16 [experts][hidden] (MoeShape::shared_gate false)");
  check_route(s, w.route_bias, w.router.n, "moe_decode");
  if (!(s.act_clamp >= 0.f) || std::isinf(s.act_clamp)) throw std::invalid_argument("moe_decode: act_clamp must be finite and >= 0 (0 = off)");
  if (w.shared_gu.kind != DenseKind::i8 || w.shared_gu.n != 2 * s.shared_w() || w.shared_gu.k != s.hidden ||
      w.shared_down.kind != DenseKind::i8 || w.shared_down.n != s.hidden || w.shared_down.k != s.shared_w())
    throw std::invalid_argument("moe_decode: shared expert must be int8 gate|up [2 si][hidden] and down [hidden][si] (si = MoeShape::shared_w())");
  if (s.shared_split && s.shared_w() % 32) throw std::invalid_argument("moe_decode: shared_split needs 32-column cards (shared_inter / cards)");
  if ((s.cards > 1) != (wire != nullptr)) throw std::invalid_argument("moe_decode: a wire is needed exactly with more than one card");
  if (wire && (wire->quad.on() != (s.cards == kWireCardsMax || s.cards == kWireOctMax) || (wire->quad.on() && !wire->quad.complete())))
    throw std::invalid_argument("moe_decode: four cards take the four-card wire (MoeWire::quad, every card's inbox), two cards the pair wire");
  // the owner mailbox holds kOwnerRowsMax rows per card, kPairRows / 4: the quad wire carries a step
  // above kPairRows rows until that capacity grows)
  if (wire && wire->owner.on() && rows > kPairRows)
    throw std::invalid_argument("moe_decode: an owner sum carries steps of up to " + std::to_string(kPairRows) + " rows, got " + std::to_string(rows));
  if (wire && wire->owner.on() && (s.cards != kWireCardsMax || !wire->owner.complete() || wire->owner.card != s.card || rows < kOwnerMinRows))
    throw std::invalid_argument("moe_decode: an owner sum (MoeWire::owner) needs four cards, this card's index, every card's inbox and 4+ rows");
  if (s.tp && s.inter % (kQuarter * s.cards))
    throw std::invalid_argument("moe_decode: tp needs inter a multiple of 32 x cards");
  if (cpu && cpu->mail &&
      (!s.tp || s.rot || s.a8 || !w.cold || !cpu->x || !cpu->y || !cpu->state || (!cpu->no_fallback && s.inter_local() > kWaitHMax) ||
       s.inter_local() % (s.iq ? kQuarter : kHalf) || s.hidden % 64 || rows * s.topk > kMoeCpuMax))
    throw std::invalid_argument("moe_decode: the CPU path needs tp, no rot / a8, MoeWeights::cold, the link's buffers, inter_local <= 1024 (unless "
                                "no_fallback) and rows x topk <= kMoeCpuMax");
  // A cold IQ expert's table entry is a store handle, not an address: no kernel may read it, so the pool takes every one.
  if (cpu && cpu->mail && s.iq && (!cpu->no_fallback || cpu->min_rows != 1 || cpu->min_cold != 1))
    throw std::invalid_argument("moe_decode: IQ experts with the CPU path need MoeCpuLink::no_fallback, min_rows 1 and min_cold 1");
  if (s.w8() && (!s.tp || s.rot || s.a8 || (cpu && cpu->mail) || rows > kStepRows64))
    throw std::invalid_argument("moe_decode: FP8 / int8 experts need tp, no rot / a8, no CPU path and steps of <= 64 rows");
  const int sh = row_shape(rows);
  if (sh == 4) return decode_shape<4>(q, s, rows, x, w, sc, wire, parity, out, gu_ksplit, dn_ksplit, cpu);
  if (sh == 8) return decode_shape<8>(q, s, rows, x, w, sc, wire, parity, out, gu_ksplit, dn_ksplit, cpu);
  if (sh == 16) return decode_shape<16>(q, s, rows, x, w, sc, wire, parity, out, gu_ksplit, dn_ksplit, cpu);
  if (sh == 32) return decode_shape<32>(q, s, rows, x, w, sc, wire, parity, out, gu_ksplit, dn_ksplit, cpu);
  if (sh == kStepRows64) return decode_wide<kStepRows64>(q, s, rows, x, w, sc, wire, parity, out, gu_ksplit, dn_ksplit, cpu);
  return decode_wide<kMaxShape>(q, s, rows, x, w, sc, wire, parity, out, gu_ksplit, dn_ksplit);  // 128 rows
}

namespace {
template <int kM, int PER>
sycl::event combine_norm_wire(sycl::queue &q, const MoeCombine &mc, float eps, bf16 *res, const float *inj, int inj_ld, int inj_col, const bf16 *norm_w,
                              bf16 *xn) {
  return mc.wire->quad.on() ? combine_norm<kM, CombineSum::quad, PER>(q, mc, eps, res, inj, inj_ld, inj_col, norm_w, xn)
                            : combine_norm<kM, CombineSum::pair, PER>(q, mc, eps, res, inj, inj_ld, inj_col, norm_w, xn);
}
// By the row shape of moe_decode's launches (the partials' [slot][row] layout).
template <int PER>
sycl::event combine_norm_shape(sycl::queue &q, const MoeCombine &mc, float eps, bf16 *res, const float *inj, int inj_ld, int inj_col, const bf16 *norm_w,
                               bf16 *xn) {
  const int sh = row_shape(mc.rows);
  if (sh == 4) return combine_norm_wire<4, PER>(q, mc, eps, res, inj, inj_ld, inj_col, norm_w, xn);
  if (sh == 8) return combine_norm_wire<8, PER>(q, mc, eps, res, inj, inj_ld, inj_col, norm_w, xn);
  if (sh == 16) return combine_norm_wire<16, PER>(q, mc, eps, res, inj, inj_ld, inj_col, norm_w, xn);
  return combine_norm_wire<32, PER>(q, mc, eps, res, inj, inj_ld, inj_col, norm_w, xn);
}
}  // namespace

bool moe_combine_norm_supported(const HcShape &hs, int rows, const MoeWire *wire) {
  return moe_sum_in_mixer(hs.streams, hs.hidden, rows, sum_wire(wire));
}

sycl::event moe_combine_norm(sycl::queue &q, const MoeCombine &mc, const HcShape &hs, bf16 *res, const float *inj, int inj_ld, int inj_col,
                             const bf16 *norm_w, bf16 *xn) {
  if (!moe_combine_norm_supported(hs, mc.rows, mc.wire) || mc.hidden != hs.hidden)
    throw std::invalid_argument("moe_combine_norm: 4 streams of 2048 or 2560, a step of <= 32 rows, the mailbox sum of two or four cards over hidden");
  if (!mc.route || !mc.partial || !mc.out || !mc.wire->error || mc.topk < 1 || mc.topk > kMoeMaxTopk || !inj || !res || !norm_w || !xn)
    throw std::invalid_argument("moe_combine_norm: the combine's route, partials, out and error word, the injection logits, res, the norm weights and xn");
  if (mc.wire->quad.on() ? !mc.wire->quad.complete() : !mc.wire->inbox || !mc.wire->peer_inbox)
    throw std::invalid_argument("moe_combine_norm: every card's inbox");
  return hs.hidden == 2560 ? combine_norm_shape<320>(q, mc, hs.eps, res, inj, inj_ld, inj_col, norm_w, xn)
                           : combine_norm_shape<256>(q, mc, hs.eps, res, inj, inj_ld, inj_col, norm_w, xn);
}

// ---- host reference -------------------------------------------------------------------------------
namespace {
float bf(float v) { return static_cast<float>(bf16(v)); }
}  // namespace

void moe_route_ref(const MoeShape &s, int rows, const float *x, const MoeRefWeights &w, MoeRefOut &o) {
  const int E = s.experts, H = s.hidden;
  std::vector<float> lg(static_cast<size_t>(rows) * E);
  for (int r = 0; r < rows; ++r)
    for (int e = 0; e < E; ++e) {
      double acc = 0;
      for (int k = 0; k < H; ++k) acc += static_cast<double>(x[static_cast<size_t>(r) * H + k]) * w.router[static_cast<size_t>(e) * H + k];
      lg[static_cast<size_t>(r) * E + e] = static_cast<float>(acc);  // fp32: sigmoid_norm uses it; softmax rounds to bf16 below
    }
  if (s.route_bias && w.route_bias.size() != static_cast<size_t>(E)) throw std::invalid_argument("moe_route_ref: MoeShape::route_bias needs MoeRefWeights::route_bias [experts]");
  moe_route_ref_logits(s, rows, lg.data(), E, s.route_bias ? w.route_bias.data() : nullptr, o);
}

void moe_route_ref_logits(const MoeShape &s, int rows, const float *logits, int ld, const float *route_bias, MoeRefOut &o) {
  const int E = s.experts, K = s.topk;
  if (s.route_bias && !route_bias) throw std::invalid_argument("moe_route_ref_logits: MoeShape::route_bias needs the bias");
  o.ids.assign(static_cast<size_t>(rows) * K, 0);
  o.topw.assign(static_cast<size_t>(rows) * K, 0.f);
  o.logits.assign(static_cast<size_t>(rows) * E, 0.f);
  for (int r = 0; r < rows; ++r) {
    for (int e = 0; e < E; ++e) o.logits[static_cast<size_t>(r) * E + e] = bf(logits[static_cast<size_t>(r) * ld + e]);
    const float *lr = &o.logits[static_cast<size_t>(r) * E];
    if (s.route == MoeRouteMode::sigmoid_norm || s.route == MoeRouteMode::sqrt_softplus_norm) {
      // p = sigmoid(fp32 logit), as llama.cpp; key = p + bias (fp32); the topk largest keys, ties to the lowest id (NaN
      // keys last); w = p / max(sum of the topk p in rank order, floor) * scale. (o.logits stays bf16: the softmax keys.)
      // sqrt_softplus_norm: p = sqrt(softplus(fp32 logit)) (ggml's softplus: l > 20 gives l), w = p / (sum + floor) * scale.
      const bool sq = s.route == MoeRouteMode::sqrt_softplus_norm;
      std::vector<float> p(E);
      std::vector<std::pair<float, int>> v(E);
      for (int e = 0; e < E; ++e) {
        const float l = logits[static_cast<size_t>(r) * ld + e];
        p[e] = sq ? std::sqrt(l > 20.f ? l : std::log1p(std::exp(l))) : 1.f / (1.f + std::exp(-l));
        const float kv = s.route_bias ? p[e] + route_bias[e] : p[e];
        v[e] = {kv == 0.f ? 0.f : kv, e};  // -0 == +0
      }
      std::stable_sort(v.begin(), v.end(), [](const auto &a, const auto &b) {
        const bool an = std::isnan(a.first), bn = std::isnan(b.first);
        if (an != bn) return bn;  // NaN last
        return a.first > b.first;
      });
      if (sq && s.selected_experts)
        for (int j = 0; j < K; ++j) v[j].second = s.selected_experts[static_cast<size_t>(r) * K + j];
      float z = 0.f;
      for (int j = 0; j < K; ++j) z += p[v[j].second];
      const float d = sq && !s.clamp_route_sum ? z + s.route_floor : z < s.route_floor ? s.route_floor : z;
      for (int j = 0; j < K; ++j) {
        o.ids[static_cast<size_t>(r) * K + j] = v[j].second;
        o.topw[static_cast<size_t>(r) * K + j] = p[v[j].second] / d * s.route_scale;
      }
      continue;
    }
    std::vector<std::pair<float, int>> v(E);
    for (int e = 0; e < E; ++e) {
      const float l = lr[e];
      v[e] = {l == 0.f ? 0.f : l, e};  // -0 == +0
    }
    std::stable_sort(v.begin(), v.end(), [](const auto &a, const auto &b) {
      const bool an = std::isnan(a.first), bn = std::isnan(b.first);
      if (an != bn) return bn;  // NaN last
      return a.first > b.first;
    });
    float z = 0.f;
    std::vector<float> ex(K);
    for (int j = 0; j < K; ++j) {
      ex[j] = std::exp(v[j].first - v[0].first);
      z += ex[j];
    }
    for (int j = 0; j < K; ++j) {
      o.ids[static_cast<size_t>(r) * K + j] = v[j].second;
      o.topw[static_cast<size_t>(r) * K + j] = ex[j] / z;
    }
  }
}

void moe_ref(const MoeShape &s, int rows, const float *x, const MoeRefWeights &w, MoeRefOut &o, const MoeRefH *force) {
  moe_route_ref(s, rows, x, w, o);
  o.h.clear();
  const int H = s.hidden, I = s.inter, SI = s.shared_inter, K = s.topk, C = s.cards, per = s.experts / s.cards;
  o.out.assign(static_cast<size_t>(rows) * H, 0.f);
  auto silu = [](float g) { return g / (1.f + std::exp(-g)); };
  // h from the bf16 g and u: MoeShape::act_clamp c > 0 clamps g to <= c and u to [-c, c] first
  const float cl = s.act_clamp;
  auto act = [&](float gb, float ub) {
    if (cl > 0.f) {
      gb = std::min(gb, cl);
      ub = std::min(std::max(ub, -cl), cl);
    }
    return bf(silu(gb) * ub);
  };
  if (s.shared_gate && w.shared_gate.size() != static_cast<size_t>(H)) throw std::invalid_argument("moe_ref: MoeShape::shared_gate needs MoeRefWeights::shared_gate [hidden]");
  // block Hadamard (host), bf16-rounded like the device
  auto hadamard_bf = [](float *v, int len, int n) {
    for (int b = 0; b < len; b += n) {
      float *p = v + b;
      for (int h = 1; h < n; h <<= 1)
        for (int i = 0; i < n; i += h << 1)
          for (int j = i; j < i + h; ++j) {
            const float a = p[j], c = p[j + h];
            p[j] = a + c, p[j + h] = a - c;
          }
      const float sc = n == 64 ? 0.125f : 0.08838834764831845f;
      for (int i = 0; i < n; ++i) p[i] = bf(p[i] * sc);
    }
  };
  for (int r = 0; r < rows; ++r) {
    const float *xr = x + static_cast<size_t>(r) * H;
    std::vector<float> xrot;
    const float *xe = xr;  // the routed experts' input
    if (s.rot) {
      xrot.assign(xr, xr + H);
      hadamard_bf(xrot.data(), H, 128);
      xe = xrot.data();
    }
    float sgate = 1.f;  // MoeShape::shared_gate false: weight 1
    if (s.shared_gate) {
      double sgl = 0;
      for (int k = 0; k < H; ++k) sgl += static_cast<double>(xr[k]) * w.shared_gate[k];
      sgate = 1.f / (1.f + std::exp(-bf(static_cast<float>(sgl))));
    }
    std::vector<float> total(H, 0.f);
    for (int c = 0; c < C; ++c) {
      std::vector<float> p(H, 0.f);
      // Routed: the device's list order, ascending expert id among this card's experts.
      std::vector<int> order;
      for (int rr = 0; rr < rows; ++rr)
        for (int j = 0; j < K; ++j) {
          const int e = o.ids[static_cast<size_t>(rr) * K + j];
          if ((s.tp || e / per == c) && std::find(order.begin(), order.end(), e) == order.end()) order.push_back(e);
        }
      std::sort(order.begin(), order.end());
      for (const int e : order) {
        int slot = -1;
        for (int j = 0; j < K; ++j)
          if (o.ids[static_cast<size_t>(r) * K + j] == e) slot = j;
        if (slot < 0) continue;
        const MoeRefExpert *ex = w.experts.at(e);
        if (!ex) throw std::runtime_error("moe_ref: expert not provided");
        std::vector<float> h(I);
        for (int n = 0; n < I; ++n) {
          double g = 0, u = 0;
          for (int k = 0; k < H; ++k) {
            g += static_cast<double>(xe[k]) * ex->gate[static_cast<size_t>(k) * I + n];
            u += static_cast<double>(xe[k]) * ex->up[static_cast<size_t>(k) * I + n];
          }
          const float gb = bf(static_cast<float>(g)), ub = bf(static_cast<float>(u));
          h[n] = act(gb, ub);
        }
        if (s.rot) hadamard_bf(h.data(), I, 64);  // 64-blocks: each card's TP slice is block-aligned
        o.h[{r, e}] = h;
        if (force) h = force->at({r, e});
        const float wv = o.topw[static_cast<size_t>(r) * K + slot];
        for (int n = 0; n < H; ++n) {
          double y = 0;
          const int k0 = s.tp ? c * I / C : 0, k1 = s.tp ? (c + 1) * I / C : I;  // tp: this card's k slice
          for (int k = k0; k < k1; ++k) y += static_cast<double>(h[k]) * ex->down[static_cast<size_t>(k) * H + n];
          const float yf = s.down_bf16 ? bf(static_cast<float>(y)) : static_cast<float>(y);
          p[n] = std::fma(yf, wv, p[n]);
        }
      }
      // Shared: this card's columns (a fixed 1/C, in 16-column tiles as the device's route).
      const int T = SI / 16, i0 = c * T / C * 16, i1 = (c + 1) * T / C * 16;
      std::vector<float> h(SI, 0.f);
      for (int n = i0; n < i1; ++n) {
        double g = 0, u = 0;
        for (int k = 0; k < H; ++k) {
          g += static_cast<double>(xr[k]) * w.s_gate[static_cast<size_t>(n) * H + k];
          u += static_cast<double>(xr[k]) * w.s_up[static_cast<size_t>(n) * H + k];
        }
        h[n] = act(bf(static_cast<float>(g)), bf(static_cast<float>(u)));
      }
      o.h[{r, -1 - c}] = h;
      if (force) h = force->at({r, -1 - c});
      for (int n = 0; n < H; ++n) {
        double y = 0;
        for (int k = i0; k < i1; ++k) y += static_cast<double>(h[k]) * w.s_down[static_cast<size_t>(n) * SI + k];
        p[n] = std::fma(static_cast<float>(y), sgate, p[n]);
      }
      for (int n = 0; n < H; ++n) total[n] += p[n];
    }
    for (int n = 0; n < H; ++n) o.out[static_cast<size_t>(r) * H + n] = bf(total[n]);
  }
}

}  // namespace xenithium:kernels
