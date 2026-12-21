// The opt-in IQ decode path. ESIMD already selected, filtered and renormalized the rows.
// Split only those rows. Never pass a tagged store handle to an IQ projection kernel.
#pragma once

#include "xenithium/kernels/moe/hobbit_pack.hpp"
#include "xenithium/kernels/moe/moe.hpp"
#include "xenithium/kernels/moe/moe_offload.hpp"

namespace xenithium::kernels::splitmoe {

class PartitionK;

inline sycl::event partition(sycl::queue &q, int rows, int shape, int hidden, const moe_bf16 *x,
                             const MoeWeights &w, MoeRoute *rt, MoeCpuLink cpu, bool join, float threshold) {
  const auto blobs = w.blobs;
  const auto cold = w.cold;
  const auto shadows = shadow_active(w.hobbit != nullptr, threshold) ? w.hobbit : nullptr;
  // Each live slot has at least one retained row. moe_decode bounds rows * topk by kMoeCpuMax.
  constexpr int items = 512;
  static_assert(kMoeCpuMax <= items);
  return q.parallel_for<PartitionK>(sycl::nd_range<1>(items, items), [=](sycl::nd_item<1> it) {
    const int u = static_cast<int>(it.get_local_linear_id());
    const auto group = it.get_group();
    const bool live = u < rt->count;
    const int expert = live ? rt->expert[u] : 0;
    const bool pool = live && cold[expert] == 2;
    const bool cached = pool && shadows && shadows[expert];
    const auto masks = live ? split_slot(*rt, u, pool, cached, threshold) : DispatchMasks{};
    const int on_card = masks.gpu != 0u;
    const int on_cpu = masks.cpu != 0u;
    const int jobs = sycl::popcount(masks.proxy);
    const int hot = sycl::exclusive_scan_over_group(group, on_card, sycl::plus<int>());
    const int ci = sycl::exclusive_scan_over_group(group, on_cpu, sycl::plus<int>());
    const int start = sycl::exclusive_scan_over_group(group, jobs, sycl::plus<int>());
    const int total = sycl::group_broadcast(group, ci + on_cpu, items - 1);

    if (live) {
      const uint8_t *blob = blobs[expert];
      rt->blob[u] = pool ? nullptr : blob;
      rt->join.at[u] = static_cast<int16_t>(on_cpu ? ci : -1);
      if (on_card) rt->hot[hot] = static_cast<int16_t>(u);
      if (on_cpu) {
        rt->cpu_slot[ci] = u;
        rt->cpu_blob[ci] = blob;
        rt->cpu_mask[ci] = masks.cpu;
        cpu.mail->mask[ci] = masks.cpu;
        cpu.mail->blob[ci] = reinterpret_cast<uint64_t>(blob);
      }
      int at = start;
      for (uint32_t bits = masks.proxy; bits; bits &= bits - 1u)
        rt->proxies.entry[at++] = u * shape + __builtin_ctz(bits);
    }
    if (u == items - 1) {
      rt->hot_n = hot + on_card;
      rt->proxies.count = start + jobs;
      rt->cpu_n = total;
      rt->join.mail = join && total ? cpu.mail : nullptr;
      rt->join.y = cpu.y;
      rt->join.wait_cycles = cpu.wait_cycles;
    }
    // This is a decode mailbox. No request means no host traffic, even for a proxy-only layer.
    if (!total) return;
    using Vec = sycl::vec<uint32_t, 4>;
    const auto *from = reinterpret_cast<const Vec *>(x);
    auto *to = reinterpret_cast<Vec *>(cpu.x);
    for (int j = u; j < rows * (hidden / 8); j += items) to[j] = from[j];
    sycl::atomic_fence(sycl::memory_order::release, sycl::memory_scope::system);
    sycl::group_barrier(group);
    if (u == 0) {
      cpu.mail->n = total;
      cpu.mail->rows = rows;
      const uint32_t request = ++cpu.state[0];
      rt->cpu_req = request;
      sycl::atomic_fence(sycl::memory_order::release, sycl::memory_scope::system);
      sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::system,
                       sycl::access::address_space::global_space>(cpu.mail->req).store(request);
    }
  });
}

template <bool GateUp>
class HobbitProjectionK;

// One sub-group per output channel. A lane consumes one 32-column block at a time.
// Even a 288-column TP8 down row ends on a complete block.
inline float shadow_dot(sycl::sub_group sg, const uint8_t *row, const moe_bf16 *x, int blocks) {
  float sum = 0.f;
  for (int b = static_cast<int>(sg.get_local_linear_id()); b < blocks; b += 16) {
    const uint8_t *p = row + b * kHobbitBlockBytes;
    const uint16_t scale = static_cast<uint16_t>(p[0] + 256u * p[1]);
    float dot = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const uint8_t packed = p[2 + i];
#pragma unroll
      for (int t = 0; t < 4; ++t)
        dot += static_cast<float>(hobbit_level(packed, t)) * static_cast<float>(x[32 * b + 4 * i + t]);
    }
    sum += static_cast<float>(sycl::bit_cast<moe_bf16>(scale)) * dot;
  }
  return sycl::reduce_over_group(sg, sum, sycl::plus<float>());
}

// Fixed grids permit graph replay without a device-to-host count read. Both projections run
// after the normal IQ kernels release their scratch and before the CPU wait or fused join.
template <bool GateUp>
inline void project(sycl::queue &q, const MoeShape &s, int shape, const moe_bf16 *x, const MoeWeights &w, const MoeScratch &sc) {
  const int hidden = s.hidden, inter = s.inter_local(), stride = std::max(s.inter, s.shared_inter);
  const int width = GateUp ? inter : hidden;
  const size_t matrix = static_cast<size_t>(hidden / 32) * inter * kHobbitBlockBytes;
  const float clamp = s.act_clamp;
  const auto shadows = w.hobbit;
  const auto *rt = sc.route;
  auto *h = sc.h;
  auto *partial = sc.partial;
  constexpr int groups = 1024;
  q.parallel_for<HobbitProjectionK<GateUp>>(
      sycl::nd_range<1>(groups * 16, 128), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
        const auto sg = it.get_sub_group();
        const int first = static_cast<int>(it.get_group(0)) * 8 + static_cast<int>(sg.get_group_linear_id());
        const int n = rt->proxies.count * width;
        for (int job = first; job < n; job += groups) {
          const int entry = rt->proxies.entry[job / width];
          const int channel = job % width;
          const uint8_t *blob = shadows[rt->expert[entry / shape]];
          moe_bf16 *activation = h + static_cast<size_t>(entry) * stride;
          if constexpr (GateUp) {
            const auto *input = x + (entry % shape) * hidden;
            const auto *gate = blob + channel * (hidden / 32) * kHobbitBlockBytes;
            float g = static_cast<float>(moe_bf16(shadow_dot(sg, gate, input, hidden / 32)));
            float up = static_cast<float>(moe_bf16(shadow_dot(sg, gate + matrix, input, hidden / 32)));
            if (sg.leader()) {
              if (clamp > 0.f) {
                g = sycl::fmin(g, clamp);
                up = sycl::clamp(up, -clamp, clamp);
              }
              activation[channel] = moe_bf16(g / (1.f + sycl::exp(-g)) * up);
            }
          } else {
            const auto *down = blob + 2 * matrix + channel * (inter / 32) * kHobbitBlockBytes;
            const float out = shadow_dot(sg, down, activation, inter / 32);
            if (sg.leader()) partial[static_cast<size_t>(entry) * hidden + channel] = out;
          }
        }
      });
}

}  // namespace xenithium::kernels::splitmoe
