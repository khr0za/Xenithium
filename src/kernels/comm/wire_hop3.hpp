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

  // OctDma allocates six FP32 slots. The first two receive alternating copies.
  // Pack in the third local slot so the MoE input may still occupy hold.
  float *receive(float *buf) const { return buf + parity * slot(); }
  float *send(float *own_buf, float *quad) const { return format == Format::fp32 && !rs ? quad : own_buf + 2 * slot(); }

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

// Each work-item sends the other three tiles before waiting for its own.
// Bound both waiting grids, including the gather after the copy.
inline bool use_stripes(int rows, int n) {
  return (n == 4096 || n == 5120) && static_cast<size_t>(rows) * (n / (4 * mail::kMailMsgWords)) <= mail::kQuadSplitItems;
}

inline void gather(const Plan &plan, mail::QuadPeers qp, size_t at, esimd::simd<bf16, mail::kMailMsgWords> v,
                   uint64_t wait_cycles, uint32_t *error, bf16 *out) SYCL_ESIMD_FUNCTION {
  constexpr int N = mail::kMailMsgWords;
  const size_t base = pair_hop_words(plan.n) + pair_slot_at(plan.parity, 0, plan.n, 0);
  const size_t own = plan.full_offset(at, qp.rank);
  const auto words = mail::pack_bf16<N>(v);
#pragma unroll
  for (int d = 1; d <= 3; ++d)
    mail::mail_send<N / 2>(qp.peer(d) + base + own, words, kPairMailEmpty, mail::kNanPairWord);
  v.copy_to(out + own);
#pragma unroll
  for (int d = 1; d <= 3; ++d) {
    const size_t offset = plan.full_offset(at, qp.rank ^ d);
    const auto got = mail::mail_take<N / 2>(qp.own + base + offset, kPairMailEmpty, wait_cycles, error, mail::kNanPairWord);
    mail::unpack_bf16<N>(got).copy_to(out + offset);
  }
}

void check_dma(sycl::queue &q, const WireQuad &quad);
sycl::event copy_add(sycl::queue &q, const Plan &plan, const PairWire &wire, float *send, bf16 *out);

template <int MoeRows>
class OctReduceScatterK;

// Input produces one FP32 tile from a partial or directly from the expert
// rows. Only local inboxes and the local send buffer enter this kernel.
template <int MoeRows, typename Input>
sycl::event oct_intra_quad(sycl::queue &q, int rows, int n, const PairWire &wire, int parity, bf16 *out, Input input) {
  constexpr int N = mail::kMailMsgWords;
  const auto &quad = wire.quad;
  const auto &dma = quad.dma;
  const bool oct = quad.cards == kWireOctMax;
  if (oct) check_dma(q, quad);
  const Plan plan{rows, n, dma.n_max, parity & 1, oct ? policy().format(rows) : Format::bf16, n, true};
  const mail::QuadPeers qp = mail::intra_quad_peers(quad);
  float *send = oct ? plan.send(dma.buf[quad.card], dma.hold) : nullptr;
  uint32_t *sent = dma.sent, *error = wire.error;
  const uint64_t wait_cycles = wire.wait_cycles;
  const uint32_t zero = static_cast<uint32_t>(rows < 0);
  const bool b16 = policy().hop1_bf16;
  const size_t stripes = plan.width() / N;
  const sycl::nd_range<2> range({static_cast<size_t>(rows), stripes}, {1, plan.format == Format::i8 ? stripes : 1});
  auto event = q.parallel_for<OctReduceScatterK<MoeRows>>(range, [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
    esimd::slm_init<16 * sizeof(float)>();
    const int r = static_cast<int>(it.get_global_id(0)), lane = static_cast<int>(it.get_global_id(1));
    const int col = lane * 4 * N;
    const size_t at = (r * stripes + lane) * N;
    const mail::QuadTile tile{pair_slot_at(plan.parity, r, n, col + qp.rank * N)};
    esimd::simd<float, N> v;
#pragma unroll 1
    for (int d = 3; d >= 0; --d) {
      v = mail::opaque<N>(input(r, col + (qp.rank ^ d) * N), zero);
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
    if (plan.format == Format::i8) {
      // Eight or ten lanes per token. Zero the unused SLM lanes.
      esimd::slm_scalar_store<float>(lane * sizeof(float), esimd::hmax<float>(esimd::abs(sum)));
      if (lane + stripes < 16) esimd::slm_scalar_store<float>((lane + stripes) * sizeof(float), 0.f);
      esimd::barrier();
      const float peak = esimd::hmax<float>(esimd::slm_block_load<float, 16>(0));
      if (lane == 0) plan.scales(send)[r] = row_scale(peak);
      const float inv = peak > 0.f ? esimd::div_ieee(esimd::simd<float, 1>(127.f), esimd::simd<float, 1>(peak))[0] : 0.f;
      const auto rounded = esimd::rnde<float, N>(sum * inv);
      const esimd::simd<int8_t, N> codes = esimd::max(esimd::min(rounded, 127.f), -127.f);
      codes.copy_to(reinterpret_cast<int8_t *>(send) + at);
    } else if (plan.format == Format::bf16) {
      esimd::simd<bf16, N>(sum).copy_to(reinterpret_cast<bf16 *>(send) + at);
    } else {
      sum.copy_to(send + at);
    }
    if (at == 0) {
      auto epoch = esimd::block_load<uint32_t, 16>(sent);
      epoch += 1u;
      esimd::block_store<uint32_t, 16>(sent, epoch);
    }
  });
  return oct ? copy_add(q, plan, wire, send, out) : event;
}

}  // namespace xenithium::kernels::hop3
