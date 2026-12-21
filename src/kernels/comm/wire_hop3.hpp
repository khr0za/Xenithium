#pragma once

#include <cstddef>
#include <cstdint>

#include "mailbox_esimd.hpp"
#include "xenithium/util/env.hpp"

namespace xenithium::kernels::hop3 {

enum class Format { fp32, bf16, i8 };

struct Policy {
  bool int8 = util::env_is_one("XEN_WIRE_HOP3_INT8");
  int min_rows = util::env_int_or("XEN_WIRE_HOP3_INT8_MIN_ROWS", 3);
  Format fallback = util::env_unless_zero("XEN_WIRE_HOP3_BF16") ? Format::bf16 : Format::fp32;

  bool rs = util::env_unless_zero("XEN_WIRE_RS_HOP3_AG");
  bool hop1_bf16 = util::env_unless_zero("XEN_WIRE_HOP1_BF16");

  // Other widths can share an FP32 mailbox with the fused HC mixer.
  bool quad_bf16(int n) const { return (n == 4096 || n == 5120) && hop1_bf16; }
  Format format(int rows) const { return int8 && rows >= min_rows ? Format::i8 : fallback; }
};

constexpr float row_scale(float amax) { return amax > 0.f ? amax * (1.f / 127.f) : 1.f; }

// A peer may already have sent the next parity. Counts wrap together.
constexpr bool ready(uint32_t got, uint32_t want) { return static_cast<int32_t>(got - want) >= 0; }

struct Plan {
  int rows, n, n_max, parity;
  Format format;
  int token_width = n;
  bool rs = false;

  // A compact tile contains just one rank's 128 columns from each stripe.
  int width() const { return rs ? token_width / 4 : token_width; }
  size_t full_offset(size_t compact, int rank) const {
    constexpr size_t tile = mail::kMailMsgWords;
    return rs ? (compact / tile * 4 + rank) * tile + compact % tile : compact;
  }
  size_t elements() const { return static_cast<size_t>(rows) * n / (rs ? 4 : 1); }
  int tokens() const { return rows * (n / token_width); }
  uint32_t scale_index(uint32_t offset) const { return offset / width(); }
  int add_cols() const {
    if (rs) return mail::kMailMsgWords;
    const int width = format == Format::i8 ? token_width : n;
    if (rows == 1 && width % 256 == 0) return 256;
    return width % 128 == 0 ? 128 : 64;
  }
  bool split_rs() const { return rs && elements() / mail::kMailMsgWords > mail::kQuadSplitItems; }
  size_t add_wg() const { return rows == 1 ? 16 : 4; }
  size_t add_groups() const { return (elements() / add_cols() + add_wg() - 1) / add_wg(); }
  size_t bytes() const {
    if (format == Format::i8) return elements() + tokens() * sizeof(float);
    return elements() * (format == Format::bf16 ? sizeof(uint16_t) : sizeof(float));
  }
  size_t slot() const { return static_cast<size_t>(kPairRows) * n_max; }

  // A folded row can contain stale padding. No token shares its scale.
  template <typename Float>
  Float *scales(Float *payload) const { return payload + elements() / sizeof(float); }

  // OctDma allocates six FP32 slots. Slots 0 and 1 receive alternating copies.
  // Slot 2 holds packed sends. Slot 3 stages FP32 intra-quad sums for local INT8 quantisation.
  float *receive(float *buf) const { return buf + parity * slot(); }
  float *send(float *own_buf, float *quad) const { return format == Format::fp32 && !rs ? quad : own_buf + 2 * slot(); }
  float *scratch(float *own_buf) const { return own_buf + 3 * slot(); }

  // Both sockets must use the transmitted precision, including for the local operand.
  struct Inputs { const float *lo, *hi; };
  Inputs add_inputs(const float *send, const float *recv, int card) const {
    return card < 4 ? Inputs{send, recv} : Inputs{recv, send};
  }
};

namespace esimd = sycl::ext::intel::esimd;
using bf16 = sycl::ext::oneapi::bfloat16;

inline const Policy &policy() {
  static const Policy p;
  return p;
}

// Enable striped 4x RS+AG on both single-row/decode widths (4096, 5120) and
// folded prefill multiples (e.g. 32 x 5120 = 163,840). Grids above kQuadSplitItems
// run two-phase send/take launches so peers never deadlock waiting on unscheduled tiles.
inline bool use_stripes(int rows, int n, int token_width = 0) {
  const int tw = token_width > 0 ? token_width : n;
  return rows >= 1 && (tw == 4096 || tw == 5120) && n >= tw && n % tw == 0;
}

inline void gather_send(const Plan &plan, mail::QuadPeers qp, size_t at, esimd::simd<bf16, mail::kMailMsgWords> v,
                        bf16 *out) SYCL_ESIMD_FUNCTION {
  constexpr int N = mail::kMailMsgWords;
  const size_t base = pair_hop_words(plan.n) + pair_slot_at(plan.parity, 0, plan.n, 0);
  const size_t own = plan.full_offset(at, qp.rank);
  const auto words = mail::pack_bf16<N>(v);
#pragma unroll
  for (int d = 1; d <= 3; ++d)
    mail::mail_send<N / 2>(qp.peer(d) + base + own, words, kPairMailEmpty, mail::kNanPairWord);
  v.copy_to(out + own);
}

inline void gather_take_item(const Plan &plan, mail::QuadPeers qp, size_t at,
                             uint64_t wait_cycles, uint32_t *error, bf16 *out) SYCL_ESIMD_FUNCTION {
  constexpr int N = mail::kMailMsgWords;
  const size_t base = pair_hop_words(plan.n) + pair_slot_at(plan.parity, 0, plan.n, 0);
#pragma unroll
  for (int d = 1; d <= 3; ++d) {
    const size_t offset = plan.full_offset(at, qp.rank ^ d);
    const auto got = mail::mail_take<N / 2>(qp.own + base + offset, kPairMailEmpty, wait_cycles, error, mail::kNanPairWord);
    mail::unpack_bf16<N>(got).copy_to(out + offset);
  }
}

inline void gather(const Plan &plan, mail::QuadPeers qp, size_t at, esimd::simd<bf16, mail::kMailMsgWords> v,
                   uint64_t wait_cycles, uint32_t *error, bf16 *out) SYCL_ESIMD_FUNCTION {
  gather_send(plan, qp, at, v, out);
  gather_take_item(plan, qp, at, wait_cycles, error, out);
}

void check_dma(sycl::queue &q, const WireQuad &quad);
sycl::event quant_i8_rs(sycl::queue &q, const Plan &plan, const float *src, float *send, uint32_t *sent);
sycl::event gather_take(sycl::queue &q, const Plan &plan, mail::QuadPeers qp, uint64_t wait_cycles, uint32_t *error, bf16 *out);
sycl::event copy_add(sycl::queue &q, const Plan &plan, const PairWire &wire, float *send, bf16 *out);

template <int MoeRows>
class OctReduceScatterK;
template <int MoeRows>
class OctRsSendK;
template <int MoeRows>
class OctRsTakeK;

// Input produces one FP32 tile from a partial or directly from the expert rows.
// Only same-socket inboxes and local scratch/send buffers enter these kernels.
// P2P mailbox launches always use wg=1 (no SLM, no barriers) so tiles spread
// across all 32 Xe cores. INT8 runs a local L2 quantise pass before the DMA copy.
template <int MoeRows, typename Input>
sycl::event oct_intra_quad(sycl::queue &q, int rows, int n, const PairWire &wire, int parity, bf16 *out, Input input) {
  constexpr int N = mail::kMailMsgWords;
  const auto &quad = wire.quad;
  const auto &dma = quad.dma;
  const bool oct = quad.cards == kWireOctMax;
  if (oct) check_dma(q, quad);
  const int token_width = (oct && dma.token_width) ? dma.token_width : n;
  const int tokens = rows * (n / token_width);
  const Plan plan{rows, n, dma.n_max, parity & 1, oct ? policy().format(tokens) : Format::bf16, token_width, true};
  const mail::QuadPeers qp = mail::intra_quad_peers(quad);
  float *send = oct ? plan.send(dma.buf[quad.card], dma.hold) : nullptr;
  float *dst_buf = oct ? (plan.format == Format::i8 ? plan.scratch(dma.buf[quad.card]) : send) : nullptr;
  uint32_t *sent = dma.sent, *error = wire.error;
  const uint64_t wait_cycles = wire.wait_cycles;
  const uint32_t zero = static_cast<uint32_t>(rows < 0);
  const bool b16 = policy().hop1_bf16;
  const bool split = plan.split_rs();
  const size_t stripes = plan.width() / N;
  const size_t slot_base = pair_slot_at(plan.parity, 0, n, 0);
  const sycl::nd_range<2> range({static_cast<size_t>(tokens), stripes}, {1, 1});
  sycl::event event;
  if (split) {
    q.parallel_for<OctRsSendK<MoeRows>>(range, [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
      const int tok = static_cast<int>(it.get_global_id(0)), lane = static_cast<int>(it.get_global_id(1));
      const int col = lane * 4 * N;
      const mail::QuadTile tile{slot_base + static_cast<size_t>(tok) * token_width + col + qp.rank * N};
#pragma unroll 1
      for (int d = 3; d >= 1; --d) {
        auto v = mail::opaque<N>(input(tok, col + (qp.rank ^ d) * N), zero);
        uint32_t *dst = qp.peer(d) + tile.partial(qp.rank);
        if (b16) mail::mail_send<N / 2>(dst, mail::pack_bf16<N>(v), kPairMailEmpty, mail::kNanPairWord);
        else mail::mail_send<N>(dst, v.template bit_cast_view<uint32_t>().read(), kPairMailEmpty, mail::kNanWord);
      }
    });
    event = q.parallel_for<OctRsTakeK<MoeRows>>(range, [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
      const int tok = static_cast<int>(it.get_global_id(0)), lane = static_cast<int>(it.get_global_id(1));
      const int col = lane * 4 * N;
      const size_t at = (static_cast<size_t>(tok) * stripes + lane) * N;
      const mail::QuadTile tile{slot_base + static_cast<size_t>(tok) * token_width + col + qp.rank * N};
      const auto v = mail::opaque<N>(input(tok, col + qp.rank * N), zero);
      const auto sum = b16 ? mail::take_stripe<true>(v, qp, tile, wait_cycles, error, zero)
                           : mail::take_stripe<false>(v, qp, tile, wait_cycles, error, zero);
      if (!oct) {
        gather_send(plan, qp, at, sum, out);
        return;
      }
      if (plan.format == Format::bf16) {
        esimd::simd<bf16, N>(sum).copy_to(reinterpret_cast<bf16 *>(dst_buf) + at);
      } else {
        sum.copy_to(dst_buf + at);
      }
      if (plan.format != Format::i8 && at == 0) {
        auto epoch = esimd::block_load<uint32_t, 16>(sent);
        epoch += 1u;
        esimd::block_store<uint32_t, 16>(sent, epoch);
      }
    });
  } else {
    event = q.parallel_for<OctReduceScatterK<MoeRows>>(range, [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
      const int tok = static_cast<int>(it.get_global_id(0)), lane = static_cast<int>(it.get_global_id(1));
      const int col = lane * 4 * N;
      const size_t at = (static_cast<size_t>(tok) * stripes + lane) * N;
      const mail::QuadTile tile{slot_base + static_cast<size_t>(tok) * token_width + col + qp.rank * N};
      esimd::simd<float, N> v;
#pragma unroll 1
      for (int d = 3; d >= 0; --d) {
        v = mail::opaque<N>(input(tok, col + (qp.rank ^ d) * N), zero);
        if (d == 0) break;
        uint32_t *dst = qp.peer(d) + tile.partial(qp.rank);
        if (b16) mail::mail_send<N / 2>(dst, mail::pack_bf16<N>(v), kPairMailEmpty, mail::kNanPairWord);
        else mail::mail_send<N>(dst, v.template bit_cast_view<uint32_t>().read(), kPairMailEmpty, mail::kNanWord);
      }
      const auto sum = b16 ? mail::take_stripe<true>(v, qp, tile, wait_cycles, error, zero)
                           : mail::take_stripe<false>(v, qp, tile, wait_cycles, error, zero);
      if (!oct) {
        gather(plan, qp, at, sum, wait_cycles, error, out);
        return;
      }
      if (plan.format == Format::bf16) {
        esimd::simd<bf16, N>(sum).copy_to(reinterpret_cast<bf16 *>(dst_buf) + at);
      } else {
        sum.copy_to(dst_buf + at);
      }
      if (plan.format != Format::i8 && at == 0) {
        auto epoch = esimd::block_load<uint32_t, 16>(sent);
        epoch += 1u;
        esimd::block_store<uint32_t, 16>(sent, epoch);
      }
    });
  }
  if (!oct) return split ? gather_take(q, plan, qp, wait_cycles, error, out) : event;
  if (plan.format == Format::i8) quant_i8_rs(q, plan, dst_buf, send, sent);
  return copy_add(q, plan, wire, send, out);
}

}  // namespace xenithium::kernels::hop3
