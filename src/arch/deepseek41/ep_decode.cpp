// Resident EP decode. The global top-k runs before the router filters its
// unique-slot list. No host read of the list, including during graph replay.
#include "moe.hpp"
#include "ep_down.hpp"
#include "ep_shared.hpp"
#include "../../kernels/moe/moe_iq_launch.hpp"
#include "xenithium/kernels/rows.hpp"

namespace xenithium::arch::deepseek41 {

namespace k = xenithium::kernels;
using bf16 = k::moe_bf16;

k::MoeEvents MoeSet::decode(sycl::queue &q, int card, int layer, int rows, const bf16 *x, const k::MoeScratch &sc,
                            const k::MoeWire &wire, int parity, bf16 *out, const k::MoeCpuLink *cpu) const {
  const auto s = shape_of(card);
  const auto &weights = w[card][layer];
  if (!layout.ep()) return k::moe_decode(q, s, rows, x, weights, sc, &wire, parity, out, 0, 0, cpu);

  k::MoeEvents ev;
  ev.router = k::dense_gemm(q, rows, x, weights.router, sc.logits);
  auto route = s;
  route.tp = false;
  route.cards = layout.groups();
  route.card = layout.group(card);
  ev.route = k::moe_route(q, route, rows, sc.logits, weights.router.n, weights.blobs + layout.first(card), sc.route, weights.route_bias);

  auto local = s;
  local.cards = layout.tp;
  local.card = layout.lane(card);
  const int pitch = k::row_shape(rows);
  const int live = std::min(rows * s.topk, layout.count());
  k::IqConfig iq;
  iq.hot = 1;
  ev.gate_up = k::moe_iq_gate_up(q, local, pitch, rows, x, weights, sc, live, iq);
  ev.down = layout.tp == 1 ? ep8_down(q, local, rows, weights, sc) : k::moe_iq_down(q, local, pitch, rows, weights, sc, live, iq);

  // The last scratch slot belongs to the shared expert, as in TP8.
  const size_t shared = static_cast<size_t>(pitch) * s.topk * pitch;
  auto *h = sc.h + shared * s.shared_inter;
  float *sum = sc.partial + shared * s.hidden;
  ev.shared_gu = ep_shared_gu(q, s, rows, x, weights, h);
  ev.shared_down = ep_shared_down(q, s, rows, h, weights, sum);
  const auto *rt = sc.route;
  const float *partial = sc.partial;
  const int H = s.hidden;
  q.parallel_for(sycl::range<1>(static_cast<size_t>(rows) * H), [=](sycl::id<1> id) {
    sum[id[0]] = ep_sum(*rt, id[0] / H, partial + id[0], static_cast<size_t>(pitch) * H, sum[id[0]]);
  });
  k::PairWire pw;
  pw.error = wire.error, pw.wait_cycles = wire.wait_cycles, pw.quad = wire.quad;
  ev.combine = k::pair_reduce(q, rows, H, sum, &pw, parity, out);
  return ev;
}

}  // namespace xenithium::arch::deepseek41
