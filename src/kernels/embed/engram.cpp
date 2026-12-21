#include "xenithium/kernels/embed/engram.hpp"

#include "../../arch/deepseek41/engram_table.hpp"
#include "xenithium/rt/l0.hpp"

#include <atomic>
#include <sycl/ext/oneapi/backend/level_zero.hpp>
#include <cmath>
#include <functional>
#include <stdexcept>

#include <sycl/ext/intel/esimd.hpp>

#include "xenithium/kernels/rows.hpp"

namespace xenithium::kernels {
namespace {

namespace esimd = sycl::ext::intel::esimd;

constexpr int kMaxPer = 16;  // H / items held in registers
constexpr int kEsimdChunk = 64;
constexpr int kEsimdMaxChunks16 = 5;  // 16 threads x 5 x 64 = 5120 (DeepSeek-V4.1)
constexpr int kEsimdMaxChunks8 = 10;  // 8 threads x 10 x 64 = 5120

// Items of the work-group (one per (row, stream)): H / 4 when it fits, else the widest split that does.
int gate_items(int H) {
  for (const int per : {4, 5, 2, 8, 10, 16, 1}) {
    const int items = H / per;
    if (H % per == 0 && items <= 1024 && items % 16 == 0) return items;
  }
  return 0;
}

namespace eg = arch::deepseek41::engram;
constexpr size_t kKvCount = eg::max_rows * eg::outputs;

// A quad writes four disjoint output slices to one pinned allocation. No
// peer stores or reduction. Keep all 384 DPAS calls in the dense KS=1 order.
template <int M>
class EngramShard;
template <int M>
sycl::event project_shard(sycl::queue &q, int rows, int rank, const engram_bf16 *x, DenseWeights w, float *out,
                          const float *shared = nullptr, const uint32_t *mask = nullptr) {
  const int tiles = (shared ? eg::outputs : eg::shard_cols) / eg::tile;
  const int first = shared ? 0 : eg::shard_begin(rank);
  const auto *codes = static_cast<const int8_t *>(w.w);
  const float *scale = w.scale;
  return q.parallel_for<EngramShard<M>>(sycl::range<1>(((rows + M - 1) / M) * tiles), [=](sycl::id<1> id) SYCL_ESIMD_KERNEL {
    const int row = (static_cast<int>(id[0]) / tiles) * M;
    const int col = first + static_cast<int>(id[0]) % tiles * eg::tile;
    // On a missing or late peer, compute its columns locally. No launch
    // waits indefinitely for a peer that failed before queue submission.
    if (shared && (*mask & (1u << (col / eg::shard_cols)))) {
#pragma unroll
      for (int r = 0; r < M; ++r) {
        const int i = (row + r) * eg::outputs + col;
        if (row + r < rows) esimd::block_store<float, 16>(out + i, esimd::block_load<float, 16>(shared + i));
      }
      return;
    }
    esimd::simd<float, M * 16> acc(0.f);
    for (int k = 0; k < eg::width; k += 16) {
      esimd::simd<engram_bf16, M * 16> a;
#pragma unroll
      for (int r = 0; r < M; ++r)
        a.template select<16, 1>(r * 16) = esimd::block_load<engram_bf16, 16>(x + (row + r) * eg::width + k);
      const esimd::simd<float, 256> f = esimd::block_load<int8_t, 256>(codes + eg::pair_offset(eg::outputs, col, k));
      acc = esimd::xmx::dpas<8, M, float, float, engram_bf16, engram_bf16>(acc, esimd::simd<engram_bf16, 256>(f), a);
    }
    const auto sv = esimd::block_load<float, 16>(scale + col);
#pragma unroll
    for (int r = 0; r < M; ++r)
      if (row + r < rows)
        esimd::block_store<float, 16>(out + (row + r) * eg::outputs + col, acc.template select<16, 1>(r * 16).read() * sv);
  });
}

struct CardCopy {
  ze_device_handle_t dev;
  l0::Queue dma;
  float *dst = nullptr;
};

struct Staging final : eg::Buffers {
  l0::Context ctx;
  std::vector<CardCopy> cards;
  const void *pin = nullptr;
  float *quad_kv[2]{};
  uint32_t *ready;
  bool bound = false;
  std::exception_ptr failure;

  explicit Staging(ze_context_handle_t context) : ctx(l0::Context::borrow(context)) {
    ready = static_cast<uint32_t *>(ctx.alloc(4096, l0::MemKind::Host));
    reset();
  }
  ~Staging() override {
    for (auto &card : cards) {
      card.dma = {};  // settle even a partially submitted batch before freeing either endpoint
      ctx.free(card.dst);
    }
    for (auto *p : quad_kv) ctx.free(p);
    ctx.free(kv_node1);
    ctx.free(kv);
    ctx.free(ready);
  }
  void reset() override {
    if (failure) std::rethrow_exception(failure);
    std::fill_n(ready, 9, 0u);
  }

  void publish(int rows) override {
    try {
      for (size_t i = 0; i < cards.size(); ++i) {
        const float *src = (kv_node1 && i >= 4) ? kv_node1 : kv;
        cards[i].dma.copy(cards[i].dst, src, rows * eg::outputs * sizeof(float), false);
      }
      for (auto &card : cards) card.dma.wait();
    } catch (...) {
      failure = std::current_exception();
    }
    std::atomic_ref(ready[8]).store(failure ? 2u : 1u, std::memory_order_release);
  }

  void init(eg::Step &step, DenseWeights w) {
    if (!step.cpu) return;
    for (auto &card : cards) {
      const auto fam = l0::query_queue_families(card.dev);
      if (fam.copy < 0 || fam.copy == fam.compute) return;
      card.dma = l0::Queue(ctx.handle(), card.dev, fam.copy, "Engram L14");
      card.dst = static_cast<float *>(ctx.alloc(kKvCount * sizeof(float), l0::MemKind::Device, card.dev));
    }
    kv = static_cast<float *>(ctx.alloc(kKvCount * sizeof(float), l0::MemKind::Host));
    if (step.numa_dup) {
      (void)eg::bind_numa_node(kv, kKvCount * sizeof(float), step.numa_node0, MPOL_MF_MOVE);
      if (cards.size() > 4 && step.numa_node1 >= 0) {
        kv_node1 = static_cast<float *>(ctx.alloc(kKvCount * sizeof(float), l0::MemKind::Host));
        if (kv_node1) (void)eg::bind_numa_node(kv_node1, kKvCount * sizeof(float), step.numa_node1, MPOL_MF_MOVE);
      }
    }
    std::vector<int8_t> packed(eg::outputs * eg::width);
    std::vector<float> scale(eg::outputs);
    cards[0].dma.copy(packed.data(), w.w, packed.size(), true);
    cards[0].dma.copy(scale.data(), w.scale, scale.size() * sizeof(float), true);
    step.bind(packed.data(), scale.data(), eg::outputs);
  }
};

using Signal = sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::system,
                                sycl::access::address_space::global_space>;

// Only the model's [2][32][6144] pinned step is eligible. Grouped prefill
// can gather many chunks on another thread into a different allocation.
const float *step_kv(sycl::queue &q, int rows, const engram_bf16 *emb, DenseWeights w, EngramScratch sc, EngramEvents &ev) {
  const auto step = eg::current.lock();
  if (!step || step->generation != eg::generation || step->rows != rows) return nullptr;
  const auto ctx = sycl::get_native<sycl::backend::ext_oneapi_level_zero>(q.get_context());
  const auto dev = sycl::get_native<sycl::backend::ext_oneapi_level_zero>(q.get_device());
  void *base = nullptr;
  size_t bytes = 0;
  constexpr int stride = eg::max_rows * eg::width;
  if (zeMemGetAddressRange(ctx, emb, &base, &bytes) != ZE_RESULT_SUCCESS || bytes != 2 * stride * sizeof(*emb)) return nullptr;
  const bool first = base == emb;
  if (!first && static_cast<const engram_bf16 *>(base) + stride != emb) return nullptr;
  if (!step->buffers) step->buffers = std::make_unique<Staging>(ctx);
  auto &b = static_cast<Staging &>(*step->buffers);
  if (b.ctx.handle() != ctx || (b.pin && b.pin != base)) return nullptr;

  // submit_step visits cards in fabric order, including during graph capture.
  // Each group of four gets a separate allocation in the shared L0 context.
  int rank = 0;
  while (rank < static_cast<int>(b.cards.size()) && b.cards[rank].dev != dev) ++rank;
  if (rank == static_cast<int>(b.cards.size())) {
    if (!first || b.bound || rank >= 8) return nullptr;
    b.cards.push_back({dev, {}, nullptr});
  }
  uint32_t *ready = b.ready;
  if (first) {
    if (b.bound && b.cards.size() < 4) return nullptr;
    auto &out = b.quad_kv[rank / 4];
    if (!out) {
      out = static_cast<float *>(b.ctx.alloc(kKvCount * sizeof(float), l0::MemKind::Host));
      if (out && step->numa_dup) {
        const int target_node = (rank >= 4 && step->numa_node1 >= 0) ? step->numa_node1 : step->numa_node0;
        (void)eg::bind_numa_node(out, kKvCount * sizeof(float), target_node, MPOL_MF_MOVE);
      }
    }
    ev.up = q.memcpy(sc.emb, emb, rows * eg::width * sizeof(*emb));
    if (rows <= 4) project_shard<4>(q, rows, rank, sc.emb, w, out);
    else project_shard<8>(q, rows, rank, sc.emb, w, out);
    uint32_t *mask = ready + 16 + rank;
    q.single_task([=] {
      Signal(ready[rank]).store(1, sycl::memory_order::release);
      uint32_t arrived = 0;
      for (int poll = 0; poll < 128 && arrived != 15; ++poll)
        for (int j = 0; j < 4; ++j)
          if (Signal(ready[rank / 4 * 4 + j]).load(sycl::memory_order::acquire)) arrived |= 1u << j;
      *mask = arrived;
    });
    ev.kv = rows <= 4 ? project_shard<4>(q, rows, rank, sc.emb, w, sc.kv, out, mask)
                      : project_shard<8>(q, rows, rank, sc.emb, w, sc.kv, out, mask);
    return sc.kv;
  }

  if (!b.bound) {
    if (rank != 0) return nullptr;
    b.pin = base;
    b.init(*step, w);
    b.bound = true;
  }
  if (!b.kv) return nullptr;
  // The copy engines run independently of the recorded compute queues.
  // On a DMA failure consume the pinned result and report it at the next step.
  const float *dst = b.cards[rank].dst;
  const float *host = (b.kv_node1 && rank >= 4) ? b.kv_node1 : b.kv;
  float *kv = sc.kv;
  ev.kv = q.parallel_for(sycl::nd_range<1>(rows * eg::outputs / 8, 64), [=](sycl::nd_item<1> it) {
    uint32_t state = 0;
    if (it.get_local_linear_id() == 0)
      while (!state) state = Signal(ready[8]).load(sycl::memory_order::acquire);
    state = sycl::group_broadcast(it.get_group(), state, 0);
    const float *src = state == 1 ? dst : host;
    for (int i = 0; i < 8; ++i) {
      const size_t j = it.get_group(0) * 512 + it.get_local_linear_id() + i * 64;
      kv[j] = src[j];
    }
  });
  return kv;
}

class EngramGate;
template <int WG, int MAX_CH>
class EngramGateEsimdK;

// Single-pass vectorized ESIMD Engram gate-and-add: computes sk, sx, and raw dot = sum(x * k * gate) in one
// pass with one SLM barrier, exploiting rx * rk constancy across the stream, keeping x in GRFs for the store.
template <int WG, int MAX_CH>
sycl::event gate_esimd(sycl::queue &q, int rows, int S, int H, int C, int KV, float eps, float inv_sqrt_h,
                       const float *kv, const float *gate, engram_bf16 *res) {
  const int nchunks = H / (WG * kEsimdChunk);
  return q.submit([&](sycl::handler &h) {
    h.parallel_for<EngramGateEsimdK<WG, MAX_CH>>(
        sycl::nd_range<1>(static_cast<size_t>(rows) * S * WG, WG), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
          esimd::slm_init<WG * 4 * sizeof(float)>();
          const int g = static_cast<int>(it.get_group(0));
          const int row = g / S, st = g % S;
          const int lid = static_cast<int>(it.get_local_id(0));
          const float *krow = kv + static_cast<size_t>(row) * KV + static_cast<size_t>(st) * H;
          const float *vrow = kv + static_cast<size_t>(row) * KV + C;
          const float *grow = gate + static_cast<size_t>(st) * H;
          engram_bf16 *xrow = res + static_cast<size_t>(row) * C + static_cast<size_t>(st) * H;

          esimd::simd<float, kEsimdChunk> xx[MAX_CH];
          esimd::simd<float, kEsimdChunk> sk_v(0.f), sx_v(0.f), sd_v(0.f);
          for (int c = 0; c < nchunks; ++c) {
            const int off = (c * WG + lid) * kEsimdChunk;
            const esimd::simd<float, kEsimdChunk> kk = esimd::block_load<float, kEsimdChunk>(krow + off);
            const esimd::simd<float, kEsimdChunk> xv = esimd::block_load<engram_bf16, kEsimdChunk>(xrow + off);
            const esimd::simd<float, kEsimdChunk> gg = esimd::block_load<float, kEsimdChunk>(grow + off);
            xx[c] = xv;
            sk_v += kk * kk;
            sx_v += xv * xv;
            sd_v += (xv * kk) * gg;
          }
          esimd::simd<float, 4> part(0.f);
          part[0] = esimd::reduce<float>(sk_v, std::plus<>());
          part[1] = esimd::reduce<float>(sx_v, std::plus<>());
          part[2] = esimd::reduce<float>(sd_v, std::plus<>());
          esimd::slm_block_store<float, 4>(static_cast<uint32_t>(lid * 4 * sizeof(float)), part);
          esimd::barrier();

          esimd::simd<float, 4> tot = esimd::slm_block_load<float, 4>(0u);
#pragma unroll
          for (int i = 1; i < WG; ++i) tot += esimd::slm_block_load<float, 4>(static_cast<uint32_t>(i * 4 * sizeof(float)));
          const float rk = esimd::div_ieee(esimd::simd<float, 1>(1.f),
                                           esimd::sqrt_ieee(esimd::simd<float, 1>(tot[0] / static_cast<float>(H) + eps)))[0];
          const float rx = esimd::div_ieee(esimd::simd<float, 1>(1.f),
                                           esimd::sqrt_ieee(esimd::simd<float, 1>(tot[1] / static_cast<float>(H) + eps)))[0];
          const float dot = (tot[2] * (rx * rk)) * inv_sqrt_h;
          const float abs_dot = dot < 0.f ? -dot : dot;
          const float mag = esimd::sqrt_ieee(esimd::simd<float, 1>(abs_dot > 1e-6f ? abs_dot : 1e-6f))[0];
          const float gt = esimd::div_ieee(esimd::simd<float, 1>(1.f),
                                           esimd::simd<float, 1>(1.f) + esimd::exp(esimd::simd<float, 1>(dot < 0.f ? mag : -mag)))[0];

          for (int c = 0; c < nchunks; ++c) {
            const int off = (c * WG + lid) * kEsimdChunk;
            const esimd::simd<float, kEsimdChunk> vv = esimd::block_load<float, kEsimdChunk>(vrow + off);
            esimd::block_store<engram_bf16, kEsimdChunk>(xrow + off, esimd::simd<engram_bf16, kEsimdChunk>(xx[c] + vv * gt));
          }
        });
  });
}

}  // namespace

EngramEvents engram_add(sycl::queue &q, const EngramShape &s, int rows, const engram_bf16 *emb_host, const EngramWeights &w,
                        const EngramScratch &sc, engram_bf16 *res, int kv_ks) {
  const int S = s.streams, H = s.hidden, C = s.width(), KV = s.kv_n();
  if (rows < 1 || rows > kMaxRows) throw std::invalid_argument("engram_add: rows must be 1..kMaxRows");
  const int items = gate_items(H);
  if (!items) throw std::invalid_argument("engram_add: no work-group shape for this hidden size");
  if (!w.kv.valid() || w.kv.n != KV || w.kv.k != s.emb || !w.gate) throw std::invalid_argument("engram_add: weights do not match the shape");
  EngramEvents ev;
  const float *kv = nullptr;
  if (emb_host && rows <= eg::max_rows && KV == eg::outputs && s.emb == eg::width && w.kv.kind == DenseKind::i8 && kv_ks == 0)
    kv = step_kv(q, rows, emb_host, w.kv, sc, ev);
  if (!kv) {
    if (emb_host) ev.up = q.memcpy(sc.emb, emb_host, static_cast<size_t>(rows) * s.emb * sizeof(engram_bf16));
    DenseWeights kv_w = w.kv;
    if (rows > 1 && rows <= 8) kv_w.l2 = DenseL2::stream;
    ev.kv = dense_gemm(q, rows, sc.emb, kv_w, sc.kv, kv_ks);
    kv = sc.kv;
  }
  const float eps = s.eps, inv_sqrt_h = 1.f / sycl::sqrt(static_cast<float>(H));
  const float *gate = w.gate;
  if (rows > 1 && H <= kEsimdMaxChunks16 * 16 * kEsimdChunk && (H % (16 * kEsimdChunk)) == 0) {
    ev.gate = gate_esimd<16, kEsimdMaxChunks16>(q, rows, S, H, C, KV, eps, inv_sqrt_h, kv, gate, res);
    return ev;
  }
  if (rows > 1 && H <= kEsimdMaxChunks8 * 8 * kEsimdChunk && (H % (8 * kEsimdChunk)) == 0) {
    ev.gate = gate_esimd<8, kEsimdMaxChunks8>(q, rows, S, H, C, KV, eps, inv_sqrt_h, kv, gate, res);
    return ev;
  }
  ev.gate = q.parallel_for<EngramGate>(sycl::nd_range<1>(static_cast<size_t>(rows) * S * items, items), [=](sycl::nd_item<1> it) {
    const int g = static_cast<int>(it.get_group(0)), row = g / S, st = g % S, lid = static_cast<int>(it.get_local_id(0));
    const int per = H / items;
    const float *krow = kv + static_cast<size_t>(row) * KV + static_cast<size_t>(st) * H;
    const float *vrow = kv + static_cast<size_t>(row) * KV + C;
    const float *grow = gate + static_cast<size_t>(st) * H;
    engram_bf16 *xrow = res + static_cast<size_t>(row) * C + static_cast<size_t>(st) * H;
    float kk[kMaxPer], xx[kMaxPer];
    float sk = 0.f, sx = 0.f;
#pragma unroll
    for (int j = 0; j < kMaxPer; ++j)
      if (j < per) {
        const int i = lid + j * items;
        kk[j] = krow[i];
        xx[j] = static_cast<float>(xrow[i]);
        sk += kk[j] * kk[j];
        sx += xx[j] * xx[j];
      }
    sk = sycl::reduce_over_group(it.get_group(), sk, sycl::plus<float>());
    sx = sycl::reduce_over_group(it.get_group(), sx, sycl::plus<float>());
    const float rk = sycl::rsqrt(sk / static_cast<float>(H) + eps), rx = sycl::rsqrt(sx / static_cast<float>(H) + eps);
    float dot = 0.f;
#pragma unroll
    for (int j = 0; j < kMaxPer; ++j)
      if (j < per) dot += (xx[j] * rx) * (kk[j] * rk) * grow[lid + j * items];
    dot = sycl::reduce_over_group(it.get_group(), dot, sycl::plus<float>()) * inv_sqrt_h;
    const float mag = sycl::sqrt(sycl::fmax(sycl::fabs(dot), 1e-6f));
    const float gt = 1.f / (1.f + sycl::exp(dot < 0.f ? mag : -mag));
#pragma unroll
    for (int j = 0; j < kMaxPer; ++j)
      if (j < per) {
        const int i = lid + j * items;
        xrow[i] = engram_bf16(xx[j] + vrow[i] * gt);
      }
  });
  return ev;
}

}  // namespace xenithium::kernels
