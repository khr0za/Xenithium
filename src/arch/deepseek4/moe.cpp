#include "moe.hpp"

#include <stdexcept>
#include <string>

#include "xenithium/kernels/comm/wire.hpp"

namespace xenithium::arch::deepseek4 {

namespace k = xenithium::kernels;

MoeSet MoeSet::from(const load::DenseStore &dense, const Config &cfg, int cards) {
  MoeSet m;
  const MoeDims d = cfg.moe_dims();
  m.shape = k::MoeShape{d.hidden, d.inter, d.experts, d.topk, d.shared_inter, cards, 0};
  m.shape.tp = true;
  m.shape.shared_split = true;
  m.shape.rows_cap = k::kStepRows32;
  m.shape.route = k::MoeRouteMode::sqrt_softplus_norm;
  m.shape.route_scale = d.route_scale;
  m.shape.route_floor = d.route_floor;
  m.shape.clamp_route_sum = true;
  m.shape.route_bias = d.route_bias;
  m.shape.shared_gate = d.shared_gate;
  m.shape.act_clamp = d.act_clamp;
  m.shape.iq = true;
  m.w.resize(static_cast<size_t>(cards));
  for (int c = 0; c < cards; ++c)
    for (int s = 0; s < cfg.moe_layers(); ++s) {
      const int l = s;
      k::MoeWeights w;
      w.router = dense.at(c, block_name(l, "ffn_gate_inp.weight")).dense();
      if (!cfg.is_hash_layer(l)) {
        const auto &bias = dense.at(c, block_name(l, "exp_probs_b.bias"));
        if (bias.bytes != static_cast<size_t>(d.experts) * 4)
          throw std::runtime_error("deepseek4 moe: unexpected exp_probs_b size for layer " + std::to_string(l));
        w.route_bias = reinterpret_cast<const float *>(bias.ptr);
      }
      w.shared_gu = dense.at(c, block_name(l, "ffn_gate_shexp.weight")).dense();
      w.shared_down = dense.at(c, block_name(l, "ffn_down_shexp.weight")).dense();
      if (w.router.n != d.experts || w.router.kind != k::DenseKind::bf16 ||
          w.shared_gu.n != 2 * m.shape.shared_w() || w.shared_gu.k != d.hidden ||
          w.shared_down.n != d.hidden || w.shared_down.k != m.shape.shared_w())
        throw std::runtime_error("deepseek4 moe: unexpected shapes for layer " + std::to_string(l));
      m.w[static_cast<size_t>(c)].push_back(w);
    }
  return m;
}

void MoePrompt::init(const k::MoeShape &shape, int max_rows, const std::function<void *(size_t)> &alloc) {
  static_assert(k::kMoeRows == k::kPairRows && k::kMoeMailEmpty == k::kPairMailEmpty);
  if (max_rows < 1 || max_rows > k::kPairRows) throw std::invalid_argument("deepseek4 moe: invalid prompt capacity");
  capacity_ = max_rows;
  const auto z = k::moe_rows_sizes(shape, max_rows, shape.experts);
  auto ints = [&](size_t n) { return static_cast<int32_t *>(alloc(n * sizeof(int32_t))); };
  auto floats = [&](size_t n) { return static_cast<float *>(alloc(n * sizeof(float))); };
  auto bf16s = [&](size_t n) { return static_cast<k::moe_bf16 *>(alloc(n * sizeof(k::moe_bf16))); };
  sc_.logits = floats(z.logits);
  sc_.ids = ints(z.ids);
  sc_.topw = floats(z.ids);
  sc_.sg = floats(z.sg);
  sc_.slot = ints(z.ids);
  sc_.row = ints(z.row);
  sc_.seg = ints(z.seg);
  sc_.seg_n = ints(16);
  sc_.blk = ints(z.blk);
  sc_.blk_n = ints(16);
  sc_.h = bf16s(z.h);
  sc_.y = bf16s(z.y);
  sc_.sgu = floats(z.sgu);
  sc_.sh = bf16s(z.sh);
  sc_.sy = floats(z.sy);
  sc_.part = floats(z.sy);
}

void MoePrompt::run(sycl::queue &q, const k::MoeShape &shape, int rows, const k::moe_bf16 *x, const k::MoeWeights &w,
                    const k::PairWire *wire, int parity, k::moe_bf16 *out, k::MoeRoute *route) const {
  if (rows < 1 || rows > capacity_) throw std::invalid_argument("deepseek4 moe: prompt exceeds scratch capacity");
  // IDs stay on device, including token-selected hash layers. The block list groups up to 32
  // rows per expert for the native MXFP4 DPAS gate/up and down kernels.
  k::moe_rows_route(q, shape, 0, rows, x, w, sc_, false);
  if (route) {
    const int topk = shape.topk;
    const auto *ids = sc_.ids;
    q.parallel_for(sycl::range<1>(static_cast<size_t>(rows) * topk), [=](sycl::id<1> id) {
      route->ids[id[0] / topk][id[0] % topk] = ids[id[0]];
    });
  }
  // The shared expert is column-sharded. Add each rank's columns before the Hybrid TP8 sum.
  k::moe_rows_picks(q, shape, rows, rows, x, sc_.ids, sc_.topw, w, sc_, sc_.part, false, sc_.sg);
  k::pair_reduce(q, rows, shape.hidden, sc_.part, wire, parity, out);
}

}  // namespace xenithium::arch::deepseek4
