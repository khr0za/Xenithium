// Xenithium · mHC residual mixer on the card (the math: mhc_ref.hpp).
#include "xenithium/kernels/residual/mhc.hpp"

#include <cstdlib>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <unordered_map>

#include <sycl/ext/oneapi/backend/level_zero.hpp>
#include <sycl/ext/oneapi/experimental/graph.hpp>

#include "residual/mhc_esimd.hpp"
#include "xenithium/rt/l0.hpp"
#include "xenithium/util/env.hpp"

namespace xenithium::kernels {
namespace {

// XEN_MHC_CACHE (default 1): the block-input norm keeps the mixed fp32 values of its first pass (the sum of squares)
// in registers for its second pass (the scaled store): one read of the 4 streams, not two. The same operations in the
// same order on the same values. hidden 4096 only (kCachePairs pairs per item). 0 = the second read.
bool g_cache = util::env_unless_zero("XEN_MHC_CACHE");

constexpr int S = kMhcStreams;
constexpr int NP = kMhcMixes + 1;          // a slice's partials: the 24 dots, then the sum of squares
constexpr int kPreItems = kMhcKChunk / 2;  // an item takes 2 adjacent k values
constexpr int kSg = 16;
constexpr int kSgs = kPreItems / kSg;
constexpr int kSlicePairs = kPreItems / S;  // h pairs of one slice
constexpr int kCachePairs = 8;              // XEN_MHC_CACHE: an item's pairs of the block input at hidden 4096

template <bool NORM, bool POST, int CACHE>
class MhcPre;
class MhcPost;
template <bool POST>
class MhcMeanNorm;
template <bool NORM>
class MhcCollapse;

inline float sigmoidf(float v) { return 1.f / (1.f + sycl::exp(-v)); }
inline float lo_bf16(uint32_t two) { return sycl::bit_cast<float>(two << 16); }
inline float hi_bf16(uint32_t two) { return sycl::bit_cast<float>(two & 0xffff0000u); }
inline uint32_t pack_bf16(float lo, float hi) {
  return static_cast<uint32_t>(sycl::bit_cast<uint16_t>(mhc_bf16(lo))) | static_cast<uint32_t>(sycl::bit_cast<uint16_t>(mhc_bf16(hi))) << 16;
}

// CACHE: 0, or the pairs an item keeps between the two passes of the block-input norm (hidden / 2 == CACHE * kPreItems).
template <bool NORM, bool POST, int CACHE = 0>
sycl::event pre_launch(sycl::queue &q, const MhcShape &s, int rows, mhc_bf16 *res, const mhc_bf16 *block, const MhcWeights &w, const MhcScratch &sc,
                       const float *norm_w, mhc_bf16 *x, MhcMix *mix, const MhcMix *prev) {
  const int H = s.hidden, K = s.width(), KC = mhc_kchunks(s), iters = s.sinkhorn;
  const bool lag = s.lag_pre;
  const float eps = s.eps, neps = s.norm_eps;
  const uint32_t *fn = reinterpret_cast<const uint32_t *>(w.fn);
  uint32_t *rs = reinterpret_cast<uint32_t *>(res);
  const uint32_t *bs = reinterpret_cast<const uint32_t *>(block);
  const float *base = w.base, *scale = w.scale;
  float *part = sc.part;
  uint32_t *count = sc.count;
  return q.submit([&](sycl::handler &h) {
    sycl::local_accessor<float, 1> red(sycl::range<1>(kSgs * NP), h);
    sycl::local_accessor<float, 1> co(sycl::range<1>(NP + S), h);  // the row's sums, then pre
    sycl::local_accessor<int, 1> last(sycl::range<1>(1), h);
    h.parallel_for<MhcPre<NORM, POST, CACHE>>(
        sycl::nd_range<2>({static_cast<size_t>(rows), static_cast<size_t>(KC) * kPreItems}, {1, kPreItems}),
        [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(kSg)]] {
          const auto g = it.get_group();
          const auto sg = it.get_sub_group();
          const int row = static_cast<int>(it.get_group(0)), kc = static_cast<int>(it.get_group(1)), lid = static_cast<int>(it.get_local_id(1));
          const int sgid = static_cast<int>(sg.get_group_linear_id()), lane = static_cast<int>(sg.get_local_linear_id());
          const int HP = H / 2;
          const size_t rrow = static_cast<size_t>(row) * K / 2;  // in pairs
          // slice kc = h pairs [kc * kSlicePairs, +kSlicePairs) of all 4 streams; this item: one pair of one stream
          const int st = lid / kSlicePairs, hp = kc * kSlicePairs + lid % kSlicePairs, kp = st * HP + hp;

          // ---- the slice: 24 dots and the sum of squares
          uint32_t rv;
          if constexpr (POST) {  // the previous block's post (mhc_post's arithmetic) on this pair of the 4 streams
            float a[S], b[S];
#pragma unroll
            for (int i = 0; i < S; ++i) {
              const uint32_t v = rs[rrow + i * HP + hp];
              a[i] = lo_bf16(v);
              b[i] = hi_bf16(v);
            }
            const uint32_t bv = bs[static_cast<size_t>(row) * HP + hp];
            const MhcMix &m = mix[row];  // read before this work-group counts in: the row's last work-group rewrites it
            float va = lo_bf16(bv) * m.post[st], vb = hi_bf16(bv) * m.post[st];
#pragma unroll
            for (int i = 0; i < S; ++i) {
              va = sycl::fma(m.comb[st * S + i], a[i], va);
              vb = sycl::fma(m.comb[st * S + i], b[i], vb);
            }
            rv = pack_bf16(va, vb);
            sycl::group_barrier(g);  // every item has read the old pair before any writes it
            rs[rrow + kp] = rv;
          } else {
            rv = rs[rrow + kp];
          }
          const float r0 = lo_bf16(rv), r1 = hi_bf16(rv);
          float acc[NP];
#pragma unroll
          for (int j = 0; j < kMhcMixes; ++j) {
            const uint32_t wv = fn[static_cast<size_t>(j) * (K / 2) + kp];
            acc[j] = sycl::fma(lo_bf16(wv), r0, hi_bf16(wv) * r1);
          }
          acc[kMhcMixes] = sycl::fma(r0, r0, r1 * r1);
#pragma unroll
          for (int j = 0; j < NP; ++j) {
            const float v = sycl::reduce_over_group(sg, acc[j], sycl::plus<float>());
            if (lane == 0) red[sgid * NP + j] = v;
          }
          sycl::group_barrier(g);
          float *mine = part + (static_cast<size_t>(row) * KC + kc) * NP;
          if (lid < NP) {
            float v = 0.f;
            for (int i = 0; i < kSgs; ++i) v += red[i * NP + lid];
            sycl::atomic_ref<float, sycl::memory_order::relaxed, sycl::memory_scope::device, sycl::access::address_space::global_space>(mine[lid])
                .store(v);
          }
          sycl::group_barrier(g, sycl::memory_scope::device);
          if (lid == 0) {
            sycl::atomic_ref<uint32_t, sycl::memory_order::acq_rel, sycl::memory_scope::device, sycl::access::address_space::global_space> c(
                count[row]);
            last[0] = c.fetch_add(1u) == static_cast<uint32_t>(KC - 1);
          }
          sycl::group_barrier(g);
          if (!last[0]) return;

          // ---- the row's last work-group: sum the slices in order
          sycl::atomic_fence(sycl::memory_order::acquire, sycl::memory_scope::device);
          if (lid < NP) {
            float v = 0.f;
            for (int i = 0; i < KC; ++i)
              v += sycl::atomic_ref<float, sycl::memory_order::relaxed, sycl::memory_scope::device, sycl::access::address_space::global_space>(
                       part[(static_cast<size_t>(row) * KC + i) * NP + lid])
                       .load();
            co[lid] = v;
          } else if (lag && lid < NP + S) {  // the block input's weights: prev's pre, read before mix is written (prev may be mix)
            co[lid] = prev ? prev[row].pre[lid - NP] : (lid == NP ? 1.f : 0.f);
          }
          if (lid == 0)
            sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::device, sycl::access::address_space::global_space>(count[row])
                .store(0u);
          sycl::group_barrier(g);

          // ---- coefficients: sub-group 0, lane l = llama.cpp's comb index d + 4 s
          if (sgid == 0) {
            const float rinv = sycl::rsqrt(co[kMhcMixes] / static_cast<float>(K) + neps);
            float c = sycl::fma(co[2 * S + lane] * rinv, scale[2], base[2 * S + lane]);
            auto sum_d = [&](float v) {  // over d, for this lane's s (lanes xor 1, 2)
              v += sycl::permute_group_by_xor(sg, v, 1);
              return v + sycl::permute_group_by_xor(sg, v, 2);
            };
            auto sum_s = [&](float v) {  // over s, for this lane's d (lanes xor 4, 8)
              v += sycl::permute_group_by_xor(sg, v, 4);
              return v + sycl::permute_group_by_xor(sg, v, 8);
            };
            float mx = sycl::fmax(c, sycl::permute_group_by_xor(sg, c, 1));
            mx = sycl::fmax(mx, sycl::permute_group_by_xor(sg, mx, 2));
            const float e = sycl::exp(c - mx);
            c = e * (1.f / sum_d(e)) + eps;
            c *= 1.f / (eps + sum_s(c));
            for (int i = 1; i < iters; ++i) {
              c *= 1.f / (eps + sum_d(c));
              c *= 1.f / (eps + sum_s(c));
            }
            MhcMix &m = mix[row];
            m.comb[(lane & 3) * S + (lane >> 2)] = c;
            if (lane < S) {
              const float p = sigmoidf(sycl::fma(co[lane] * rinv, scale[0], base[lane])) + eps;
              m.pre[lane] = p;
              if (!lag) co[NP + lane] = p;
            }
            else if (lane < 2 * S)
              m.post[lane - S] = 2.f * sigmoidf(sycl::fma(co[lane] * rinv, scale[1], base[lane]));
          }
          sycl::group_barrier(g);

          // ---- block input: x = sum of pre[s] * stream[s] (pairs of h), then the norm
          const float p0 = co[NP], p1 = co[NP + 1], p2 = co[NP + 2], p3 = co[NP + 3];
          uint32_t *xo = reinterpret_cast<uint32_t *>(x) + static_cast<size_t>(row) * HP;
          auto mixed = [&](int hp, float &a, float &b) {
            const uint32_t v0 = rs[rrow + hp], v1 = rs[rrow + HP + hp], v2 = rs[rrow + 2 * HP + hp], v3 = rs[rrow + 3 * HP + hp];
            a = sycl::fma(p3, lo_bf16(v3), sycl::fma(p2, lo_bf16(v2), sycl::fma(p1, lo_bf16(v1), p0 * lo_bf16(v0))));
            b = sycl::fma(p3, hi_bf16(v3), sycl::fma(p2, hi_bf16(v2), sycl::fma(p1, hi_bf16(v1), p0 * hi_bf16(v0))));
          };
          if constexpr (NORM && CACHE > 0) {
            float ss = 0.f, ca[CACHE], cb[CACHE];
#pragma unroll
            for (int i = 0; i < CACHE; ++i) {
              mixed(lid + i * kPreItems, ca[i], cb[i]);
              ss = sycl::fma(ca[i], ca[i], sycl::fma(cb[i], cb[i], ss));
            }
            ss = sycl::reduce_over_group(g, ss, sycl::plus<float>());
            const float xr = sycl::rsqrt(ss / static_cast<float>(H) + neps);
#pragma unroll
            for (int i = 0; i < CACHE; ++i) {
              const int hp = lid + i * kPreItems;
              xo[hp] = pack_bf16(ca[i] * xr * norm_w[2 * hp], cb[i] * xr * norm_w[2 * hp + 1]);
            }
          } else if constexpr (NORM) {
            float ss = 0.f;
            for (int hp = lid; hp < HP; hp += kPreItems) {
              float a, b;
              mixed(hp, a, b);
              ss = sycl::fma(a, a, sycl::fma(b, b, ss));
            }
            ss = sycl::reduce_over_group(g, ss, sycl::plus<float>());
            const float xr = sycl::rsqrt(ss / static_cast<float>(H) + neps);
            for (int hp = lid; hp < HP; hp += kPreItems) {
              float a, b;
              mixed(hp, a, b);
              xo[hp] = pack_bf16(a * xr * norm_w[2 * hp], b * xr * norm_w[2 * hp + 1]);
            }
          } else {
            for (int hp = lid; hp < HP; hp += kPreItems) {
              float a, b;
              mixed(hp, a, b);
              xo[hp] = pack_bf16(a, b);
            }
          }
        });
  });
}

void check(const MhcShape &s, int rows, const MhcWeights &w, const MhcScratch &sc) {
  if (s.streams != S || s.hidden % (2 * kSlicePairs) != 0) throw std::invalid_argument("mhc: shape");
  if (rows < 1 || rows > s.rows_cap) throw std::invalid_argument("mhc: rows");
  if (!w.fn || !w.base || !w.scale || !sc.part || !sc.count) throw std::invalid_argument("mhc: weights or scratch");
}
bool cached(const MhcShape &s) { return g_cache && s.hidden / 2 == kCachePairs * kPreItems; }

// out[r] = bf16(rmsnorm(m) x w), m = (((s0 + s1) + s2) + s3) x 0.25 (llama.cpp's hc mean), all in fp32. One work-group
// per row; the mean is computed again in the second pass instead of being kept.
// POST: mhc_post's arithmetic first, each item on its own elements of the 4 streams. The barrier keeps the norm's reads
// as loads of the stored streams, so the norm is the code of the launch without POST.
template <bool POST>
sycl::event mean_norm(sycl::queue &q, int rows, int hidden, int streams, mhc_bf16 *res, const mhc_bf16 *block, const MhcMix *mix, const float *w,
                      float eps, mhc_bf16 *out) {
  constexpr int kWg = 256;
  const float inv_s = 1.0f / static_cast<float>(streams);
  return q.parallel_for<MhcMeanNorm<POST>>(sycl::nd_range<1>(static_cast<size_t>(rows) * kWg, kWg), [=](sycl::nd_item<1> it) {
    const int r = static_cast<int>(it.get_group(0)), t = static_cast<int>(it.get_local_id(0));
    if constexpr (POST) {
      mhc_bf16 *st = res + static_cast<size_t>(r) * S * hidden;
      const mhc_bf16 *bl = block + static_cast<size_t>(r) * hidden;
      const MhcMix &m = mix[r];
      for (int i = t; i < hidden; i += kWg) {
        const float b0 = static_cast<float>(bl[i]);
        float a[S];
#pragma unroll
        for (int j = 0; j < S; ++j) a[j] = static_cast<float>(st[static_cast<size_t>(j) * hidden + i]);
#pragma unroll
        for (int d = 0; d < S; ++d) {
          float va = b0 * m.post[d];
#pragma unroll
          for (int j = 0; j < S; ++j) va = sycl::fma(m.comb[d * S + j], a[j], va);
          st[static_cast<size_t>(d) * hidden + i] = mhc_bf16(va);
        }
      }
      sycl::group_barrier(it.get_group());
    }
    const mhc_bf16 *row = res + static_cast<size_t>(r) * streams * hidden;
    auto mean = [&](int i) {
      float s = static_cast<float>(row[i]);
      for (int j = 1; j < streams; ++j) s += static_cast<float>(row[static_cast<size_t>(j) * hidden + i]);
      return s * inv_s;
    };
    float ss = 0.f;
    for (int i = t; i < hidden; i += kWg) {
      const float m = mean(i);
      ss += m * m;
    }
    ss = sycl::reduce_over_group(it.get_group(), ss, sycl::plus<float>());
    const float scale = sycl::rsqrt(ss / static_cast<float>(hidden) + eps);
    for (int i = t; i < hidden; i += kWg) out[static_cast<size_t>(r) * hidden + i] = mhc_bf16(mean(i) * scale * w[i]);
  });
}

template <bool NORM>
sycl::event collapse_launch(sycl::queue &q, const MhcShape &s, int rows, const mhc_bf16 *res, const MhcMix *prev, const float *norm_w, mhc_bf16 *x) {
  const int H = s.hidden, HP = H / 2;
  const float neps = s.norm_eps;
  const uint32_t *rs = reinterpret_cast<const uint32_t *>(res);
  uint32_t *xs = reinterpret_cast<uint32_t *>(x);
  return q.parallel_for<MhcCollapse<NORM>>(
      sycl::nd_range<2>({static_cast<size_t>(rows), static_cast<size_t>(kPreItems)}, {1, kPreItems}), [=](sycl::nd_item<2> it) {
        const int row = static_cast<int>(it.get_group(0)), lid = static_cast<int>(it.get_local_id(1));
        float p[S];
#pragma unroll
        for (int i = 0; i < S; ++i) p[i] = prev ? prev[row].pre[i] : (i == 0 ? 1.f : 0.f);
        const uint32_t *rr = rs + static_cast<size_t>(row) * S * HP;
        uint32_t *xo = xs + static_cast<size_t>(row) * HP;
        auto mixed = [&](int hp, float &a, float &b) {  // pre_launch's order of operations
          const uint32_t v0 = rr[hp], v1 = rr[HP + hp], v2 = rr[2 * HP + hp], v3 = rr[3 * HP + hp];
          a = sycl::fma(p[3], lo_bf16(v3), sycl::fma(p[2], lo_bf16(v2), sycl::fma(p[1], lo_bf16(v1), p[0] * lo_bf16(v0))));
          b = sycl::fma(p[3], hi_bf16(v3), sycl::fma(p[2], hi_bf16(v2), sycl::fma(p[1], hi_bf16(v1), p[0] * hi_bf16(v0))));
        };
        float xr = 1.f;
        if constexpr (NORM) {
          float ss = 0.f;
          for (int hp = lid; hp < HP; hp += kPreItems) {
            float a, b;
            mixed(hp, a, b);
            ss = sycl::fma(a, a, sycl::fma(b, b, ss));
          }
          ss = sycl::reduce_over_group(it.get_group(), ss, sycl::plus<float>());
          xr = sycl::rsqrt(ss / static_cast<float>(H) + neps);
        }
        for (int hp = lid; hp < HP; hp += kPreItems) {
          float a, b;
          mixed(hp, a, b);
          if constexpr (NORM)
            xo[hp] = pack_bf16(a * xr * norm_w[2 * hp], b * xr * norm_w[2 * hp + 1]);
          else
            xo[hp] = pack_bf16(a, b);
        }
      });
}

}  // namespace

namespace mhc_esimd {
namespace {

struct FnKey {
  ze_context_handle_t ctx;
  ze_device_handle_t dev;
  const void *fn;
  bool operator==(const FnKey &o) const = default;
};

struct FnKeyHash {
  size_t operator()(const FnKey &k) const noexcept {
    const uintptr_t a = reinterpret_cast<uintptr_t>(k.ctx);
    const uintptr_t b = reinterpret_cast<uintptr_t>(k.dev);
    const uintptr_t c = reinterpret_cast<uintptr_t>(k.fn);
    return (a * 11400714819323198485ull) ^ (b * 14029467366897019727ull) ^ (c >> 4);
  }
};

struct FnEntry {
  sycl::context sctx;
  uint64_t alloc_id = 0;
  size_t alloc_bytes = 0;
  uint64_t seq = 0;
  int K = 0;
  bf16 *vnni = nullptr;
  const sycl::queue *pack_owner = nullptr;
  sycl::event pack_ev{};
  bool pack_pending = false;
};

struct FnCache {
  std::mutex mu;
  std::unordered_map<FnKey, FnEntry, FnKeyHash> map;
  uint64_t next_seq = 1;
};

struct PackQueueKey {
  ze_context_handle_t ctx;
  ze_device_handle_t dev;
  bool operator==(const PackQueueKey &o) const = default;
};

struct PackQueueKeyHash {
  size_t operator()(const PackQueueKey &k) const noexcept {
    return (reinterpret_cast<uintptr_t>(k.ctx) * 11400714819323198485ull) ^
           (reinterpret_cast<uintptr_t>(k.dev) >> 4);
  }
};

struct PackQueueEntry {
  sycl::context sctx;
  sycl::queue *queue = nullptr;
};

struct PackQueueCache {
  std::mutex mu;
  std::unordered_map<PackQueueKey, PackQueueEntry, PackQueueKeyHash> map;
};

constexpr size_t kMaxFnCachePerCtx = 4096;
// Intel NEO UsmMemAllocPool sub-allocates small device USM chunks (<= 1 MiB) out of shared 2-4 MiB slabs
// where zeMemGetAllocProperties returns the slab's shared props.id. DenseStore allocates one >= 16 MiB
// VRAM block per (card, layer) that never enters the pool. Small standalone allocations repack async on q.
constexpr size_t kPoolSafeBackingBytes = 16ull * 1024 * 1024;

FnCache &fn_cache() {
  // Immortal singleton: avoids calling zeMemFree after Fabric destroys ze_context at process exit.
  static auto *cache = new FnCache();
  return *cache;
}

PackQueueCache &pack_queue_cache() {
  // Immortal singleton: avoids destroying SYCL queues after Fabric destroys ze_context at process exit.
  static auto *cache = new PackQueueCache();
  return *cache;
}

template <typename Q>
bool queue_is_recording(Q &q) {
  if constexpr (requires { q.ext_oneapi_get_state(); }) {
    return q.ext_oneapi_get_state() == sycl::ext::oneapi::experimental::queue_state::recording;
  } else {
    return false;
  }
}

bool event_complete(const sycl::event &ev) {
  return ev.get_info<sycl::info::event::command_execution_status>() == sycl::info::event_command_status::complete;
}

sycl::queue *cached_pack_queue(const sycl::context &sctx, const sycl::device &sdev, ze_context_handle_t zctx,
                               ze_device_handle_t zdev) {
  const PackQueueKey key{zctx, zdev};
  auto &cache = pack_queue_cache();
  std::lock_guard<std::mutex> lk(cache.mu);
  const auto it = cache.map.find(key);
  if (it != cache.map.end() && it->second.sctx == sctx) return it->second.queue;
  auto *pq = new sycl::queue(sctx, sdev, sycl::property_list{sycl::property::queue::in_order()});
  cache.map.insert_or_assign(key, PackQueueEntry{sctx, pq});
  return pq;
}

}  // namespace

bool cache_enabled() { return g_cache; }

bool has_32_xe_cores(sycl::queue &q) {
  if (q.get_device().get_backend() != sycl::backend::ext_oneapi_level_zero) return false;
  const auto zdev = sycl::get_native<sycl::backend::ext_oneapi_level_zero>(q.get_device());
  static std::mutex mu;
  static std::unordered_map<ze_device_handle_t, bool> cache;
  std::lock_guard<std::mutex> lk(mu);
  const auto it = cache.find(zdev);
  if (it != cache.end()) return it->second;
  ze_device_properties_t props{};
  props.stype = ZE_STRUCTURE_TYPE_DEVICE_PROPERTIES;
  bool ok = false;
  if (zeDeviceGetProperties(zdev, &props) == ZE_RESULT_SUCCESS) {
    const uint64_t xe_cores = static_cast<uint64_t>(props.numSlices) * props.numSubslicesPerSlice;
    const uint64_t threads_per_core = static_cast<uint64_t>(props.numEUsPerSubslice) * props.numThreadsPerEU;
    ok = xe_cores >= 32 && threads_per_core >= 32;
  }
  cache.emplace(zdev, ok);
  return ok;
}

const bf16 *cached_fn_vnni(sycl::queue &q, int K, const bf16 *fn) {
  if (!fn || K <= 0 || (K % kChunk) != 0) return nullptr;
  if (q.get_device().get_backend() != sycl::backend::ext_oneapi_level_zero) return nullptr;
  const sycl::context sctx = q.get_context();
  const auto zctx = sycl::get_native<sycl::backend::ext_oneapi_level_zero>(sctx);
  const auto zdev = sycl::get_native<sycl::backend::ext_oneapi_level_zero>(q.get_device());
  ze_memory_allocation_properties_t props{};
  props.stype = ZE_STRUCTURE_TYPE_MEMORY_ALLOCATION_PROPERTIES;
  if (zeMemGetAllocProperties(zctx, fn, &props, nullptr) != ZE_RESULT_SUCCESS || props.id == 0) return nullptr;
  void *alloc_base = nullptr;
  size_t alloc_bytes = 0;
  if (zeMemGetAddressRange(zctx, fn, &alloc_base, &alloc_bytes) != ZE_RESULT_SUCCESS || alloc_bytes == 0) return nullptr;

  const bool immutable_backing = alloc_bytes >= kPoolSafeBackingBytes;
  const bool recording = queue_is_recording(q);
  const FnKey key{zctx, zdev, fn};
  FnCache &cache = fn_cache();

  // Eager in-order path: never create a side queue or call .wait_and_throw() on the host thread,
  // which deadlocks single-threaded multi-card submission loops when another kernel on q waits on peers.
  if (!recording && q.is_in_order()) {
    sycl::event wait_ev{};
    bool need_barrier = false;
    bf16 *to_free = nullptr;
    bf16 *evict_free = nullptr;
    const bf16 *result = nullptr;
    {
      std::lock_guard<std::mutex> lk(cache.mu);
      const auto it = cache.map.find(key);
      if (it != cache.map.end() && it->second.sctx == sctx && it->second.alloc_id == props.id &&
          it->second.alloc_bytes == alloc_bytes && it->second.K == K) {
        FnEntry &e = it->second;
        if (immutable_backing) {
          if (e.pack_pending) {
            if (event_complete(e.pack_ev)) {
              e.pack_pending = false;
              e.pack_ev = {};
              e.pack_owner = nullptr;
            } else if (e.pack_owner != &q) {
              wait_ev = e.pack_ev;
              need_barrier = true;
            }
          }
          result = e.vnni;
        } else {
          // Small standalone USM allocation: reuse the cached VNNI buffer and repack asynchronously on q
          // so recycled UsmMemAllocPool addresses never read stale weights.
          try {
            if (e.pack_pending && e.pack_owner != &q && !event_complete(e.pack_ev))
              q.ext_oneapi_submit_barrier({e.pack_ev});
            e.pack_ev = pack_fn_vnni(q, K, fn, e.vnni);
            e.pack_owner = &q;
            e.pack_pending = true;
            e.seq = cache.next_seq++;
            result = e.vnni;
          } catch (...) {
            result = nullptr;
          }
        }
      } else {
        const size_t bytes = static_cast<size_t>(K / kChunk) * kVnniChunkElems * sizeof(bf16);
        ze_device_mem_alloc_desc_t desc{};
        desc.stype = ZE_STRUCTURE_TYPE_DEVICE_MEM_ALLOC_DESC;
        void *raw = nullptr;
        if (zeMemAllocDevice(zctx, &desc, bytes, 4096, zdev, &raw) != ZE_RESULT_SUCCESS || !raw) return nullptr;
        auto *packed = static_cast<bf16 *>(raw);
        sycl::event ev{};
        try {
          ev = pack_fn_vnni(q, K, fn, packed);
        } catch (...) {
          (void)zeMemFree(zctx, packed);
          return nullptr;
        }
        if (it != cache.map.end()) {
          if (it->second.sctx == sctx && (!it->second.pack_pending || event_complete(it->second.pack_ev)))
            to_free = it->second.vnni;
          it->second = FnEntry{sctx, props.id, alloc_bytes, cache.next_seq++, K, packed, &q, ev, true};
        } else {
          size_t ctx_count = 0;
          auto oldest = cache.map.end();
          for (auto cur = cache.map.begin(); cur != cache.map.end(); ++cur) {
            if (cur->first.ctx != zctx || cur->second.sctx != sctx) continue;
            ++ctx_count;
            if ((!cur->second.pack_pending || event_complete(cur->second.pack_ev)) &&
                (oldest == cache.map.end() || cur->second.seq < oldest->second.seq))
              oldest = cur;
          }
          if (ctx_count >= kMaxFnCachePerCtx && oldest != cache.map.end()) {
            evict_free = oldest->second.vnni;
            cache.map.erase(oldest);
          }
          cache.map.emplace(key, FnEntry{sctx, props.id, alloc_bytes, cache.next_seq++, K, packed, &q, ev, true});
        }
        result = packed;
      }
    }
    if (to_free) (void)zeMemFree(zctx, to_free);
    if (evict_free) (void)zeMemFree(zctx, evict_free);
    if (need_barrier) q.ext_oneapi_submit_barrier({wait_ev});
    return result;
  }

  // Recording or out-of-order path: never enqueue pack_fn_vnni into a SYCL command graph.
  {
    sycl::event wait_ev{};
    bool need_wait = false;
    const bf16 *hit = nullptr;
    {
      std::lock_guard<std::mutex> lk(cache.mu);
      const auto it = cache.map.find(key);
      if (it != cache.map.end() && (recording || immutable_backing) && it->second.sctx == sctx &&
          it->second.alloc_id == props.id && it->second.alloc_bytes == alloc_bytes && it->second.K == K) {
        hit = it->second.vnni;
        if (it->second.pack_pending) {
          if (event_complete(it->second.pack_ev)) {
            it->second.pack_pending = false;
            it->second.pack_ev = {};
            it->second.pack_owner = nullptr;
          } else {
            wait_ev = it->second.pack_ev;
            need_wait = true;
          }
        }
      }
    }
    if (hit) {
      if (need_wait) {
        wait_ev.wait_and_throw();
        std::lock_guard<std::mutex> lk(cache.mu);
        const auto it = cache.map.find(key);
        if (it != cache.map.end() && it->second.vnni == hit) {
          it->second.pack_pending = false;
          it->second.pack_ev = {};
          it->second.pack_owner = nullptr;
        }
      }
      return hit;
    }
  }

  // Cold miss while recording (queues are capturing, not spinning on wires) or on an out-of-order queue.
  const size_t bytes = static_cast<size_t>(K / kChunk) * kVnniChunkElems * sizeof(bf16);
  ze_device_mem_alloc_desc_t desc{};
  desc.stype = ZE_STRUCTURE_TYPE_DEVICE_MEM_ALLOC_DESC;
  void *raw = nullptr;
  if (zeMemAllocDevice(zctx, &desc, bytes, 4096, zdev, &raw) != ZE_RESULT_SUCCESS || !raw) return nullptr;
  auto *packed = static_cast<bf16 *>(raw);
  try {
    sycl::queue *pq = cached_pack_queue(sctx, q.get_device(), zctx, zdev);
    if (!pq) {
      (void)zeMemFree(zctx, packed);
      return nullptr;
    }
    pack_fn_vnni(*pq, K, fn, packed).wait_and_throw();
  } catch (...) {
    (void)zeMemFree(zctx, packed);
    return nullptr;
  }

  bf16 *to_free = nullptr;
  bf16 *evict_free = nullptr;
  const bf16 *result = packed;
  {
    std::lock_guard<std::mutex> lk(cache.mu);
    const auto it = cache.map.find(key);
    if (it != cache.map.end()) {
      if (it->second.sctx == sctx && it->second.alloc_id == props.id && it->second.alloc_bytes == alloc_bytes &&
          it->second.K == K) {
        result = it->second.vnni;
        to_free = packed;
      } else {
        if (it->second.sctx == sctx && (!it->second.pack_pending || event_complete(it->second.pack_ev)))
          to_free = it->second.vnni;
        it->second = FnEntry{sctx, props.id, alloc_bytes, cache.next_seq++, K, packed, nullptr, {}, false};
      }
    } else {
      size_t ctx_count = 0;
      auto oldest = cache.map.end();
      for (auto cur = cache.map.begin(); cur != cache.map.end(); ++cur) {
        if (cur->first.ctx != zctx || cur->second.sctx != sctx) continue;
        ++ctx_count;
        if ((!cur->second.pack_pending || event_complete(cur->second.pack_ev)) &&
            (oldest == cache.map.end() || cur->second.seq < oldest->second.seq))
          oldest = cur;
      }
      if (ctx_count >= kMaxFnCachePerCtx && oldest != cache.map.end()) {
        evict_free = oldest->second.vnni;
        cache.map.erase(oldest);
      }
      cache.map.emplace(key, FnEntry{sctx, props.id, alloc_bytes, cache.next_seq++, K, packed, nullptr, {}, false});
    }
  }
  if (to_free) (void)zeMemFree(zctx, to_free);
  if (evict_free) (void)zeMemFree(zctx, evict_free);
  return result;
}

}  // namespace mhc_esimd

void mhc_cache_set(bool on) { g_cache = on; }

MhcEvents mhc_pre(sycl::queue &q, const MhcShape &s, int rows, const mhc_bf16 *res, const MhcWeights &w, const MhcScratch &sc,
                  const float *norm_w, mhc_bf16 *x, MhcMix *mix, const MhcMix *prev) {
  check(s, rows, w, sc);
  auto *r = const_cast<mhc_bf16 *>(res);  // only POST writes it
  if (mhc_esimd::can_esimd_hidden(s)) {
    const mhc_bf16 *fn_vnni = mhc_esimd::cached_fn_vnni(q, s.width(), w.fn);
    if (!norm_w) return {mhc_esimd::pre_esimd<false, false, false>(q, s, rows, r, nullptr, w, sc, nullptr, x, mix, prev, fn_vnni)};
    return g_cache ? MhcEvents{mhc_esimd::pre_esimd<true, false, true>(q, s, rows, r, nullptr, w, sc, norm_w, x, mix, prev, fn_vnni)}
                   : MhcEvents{mhc_esimd::pre_esimd<true, false, false>(q, s, rows, r, nullptr, w, sc, norm_w, x, mix, prev, fn_vnni)};
  }
  if (norm_w && cached(s)) return {pre_launch<true, false, kCachePairs>(q, s, rows, r, nullptr, w, sc, norm_w, x, mix, prev)};
  return {norm_w ? pre_launch<true, false>(q, s, rows, r, nullptr, w, sc, norm_w, x, mix, prev)
                 : pre_launch<false, false>(q, s, rows, r, nullptr, w, sc, nullptr, x, mix, prev)};
}

MhcEvents mhc_post_pre(sycl::queue &q, const MhcShape &s, int rows, mhc_bf16 *res, const mhc_bf16 *block, const MhcWeights &w, const MhcScratch &sc,
                       const float *norm_w, mhc_bf16 *x, MhcMix *mix, const MhcMix *prev) {
  check(s, rows, w, sc);
  if (mhc_esimd::can_esimd_hidden(s)) {
    const mhc_bf16 *fn_vnni = mhc_esimd::cached_fn_vnni(q, s.width(), w.fn);
    if (!norm_w) return {mhc_esimd::pre_esimd<false, true, false>(q, s, rows, res, block, w, sc, nullptr, x, mix, prev, fn_vnni)};
    return g_cache ? MhcEvents{mhc_esimd::pre_esimd<true, true, true>(q, s, rows, res, block, w, sc, norm_w, x, mix, prev, fn_vnni)}
                   : MhcEvents{mhc_esimd::pre_esimd<true, true, false>(q, s, rows, res, block, w, sc, norm_w, x, mix, prev, fn_vnni)};
  }
  if (norm_w && cached(s)) return {pre_launch<true, true, kCachePairs>(q, s, rows, res, block, w, sc, norm_w, x, mix, prev)};
  return {norm_w ? pre_launch<true, true>(q, s, rows, res, block, w, sc, norm_w, x, mix, prev)
                 : pre_launch<false, true>(q, s, rows, res, block, w, sc, nullptr, x, mix, prev)};
}

sycl::event mhc_collapse(sycl::queue &q, const MhcShape &s, int rows, const mhc_bf16 *res, const MhcMix *prev, const float *norm_w, mhc_bf16 *x) {
  if (s.streams != S || s.hidden % 2 != 0 || rows < 1) throw std::invalid_argument("mhc_collapse: shape");
  if (mhc_esimd::can_esimd_hidden(s)) {
    if (!norm_w) return mhc_esimd::collapse_esimd<false, false>(q, s, rows, res, prev, nullptr, x);
    return g_cache ? mhc_esimd::collapse_esimd<true, true>(q, s, rows, res, prev, norm_w, x)
                   : mhc_esimd::collapse_esimd<true, false>(q, s, rows, res, prev, norm_w, x);
  }
  return norm_w ? collapse_launch<true>(q, s, rows, res, prev, norm_w, x) : collapse_launch<false>(q, s, rows, res, prev, nullptr, x);
}

sycl::event mhc_post(sycl::queue &q, const MhcShape &s, int rows, mhc_bf16 *res, const mhc_bf16 *block, const MhcMix *mix) {
  if (s.streams != S || s.hidden % 2 != 0) throw std::invalid_argument("mhc_post: shape");
  if (s.hidden % mhc_esimd::kChunk == 0) return mhc_esimd::post_esimd(q, s, rows, res, block, mix);
  const int HP = s.hidden / 2;
  uint32_t *rs = reinterpret_cast<uint32_t *>(res);
  const uint32_t *bs = reinterpret_cast<const uint32_t *>(block);
  return q.parallel_for<MhcPost>(sycl::range<2>(static_cast<size_t>(rows), static_cast<size_t>(HP)), [=](sycl::item<2> it) {
    const int row = static_cast<int>(it[0]), hp = static_cast<int>(it[1]);
    const MhcMix &m = mix[row];
    uint32_t *st = rs + static_cast<size_t>(row) * S * HP + hp;
    const uint32_t bv = bs[static_cast<size_t>(row) * HP + hp];
    const float b0 = lo_bf16(bv), b1 = hi_bf16(bv);
    float a[S], b[S];
#pragma unroll
    for (int i = 0; i < S; ++i) {
      const uint32_t v = st[static_cast<size_t>(i) * HP];
      a[i] = lo_bf16(v);
      b[i] = hi_bf16(v);
    }
#pragma unroll
    for (int d = 0; d < S; ++d) {
      float va = b0 * m.post[d], vb = b1 * m.post[d];
#pragma unroll
      for (int i = 0; i < S; ++i) {
        va = sycl::fma(m.comb[d * S + i], a[i], va);
        vb = sycl::fma(m.comb[d * S + i], b[i], vb);
      }
      st[static_cast<size_t>(d) * HP] = pack_bf16(va, vb);
    }
  });
}

sycl::event mhc_mean_norm(sycl::queue &q, int rows, int hidden, int streams, const mhc_bf16 *res, const float *norm_w, float eps, mhc_bf16 *out) {
  return mean_norm<false>(q, rows, hidden, streams, const_cast<mhc_bf16 *>(res), nullptr, nullptr, norm_w, eps, out);  // only POST writes res
}

sycl::event mhc_post_mean_norm(sycl::queue &q, int rows, int hidden, int streams, mhc_bf16 *res, const mhc_bf16 *block, const MhcMix *mix,
                               const float *norm_w, float eps, mhc_bf16 *out) {
  if (streams != S) throw std::invalid_argument("mhc_post_mean_norm: streams");
  return mean_norm<true>(q, rows, hidden, streams, res, block, mix, norm_w, eps, out);
}

}  // namespace xenithium::kernels
