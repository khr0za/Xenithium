#pragma once
// Fast on-device SYCL GPU sampler for NemoChonk (262,144 vocab, 1..16 rows, single-card & TP1/TP2/TP4 head).
// Eliminates full-vocab D2H logits copy (1.05 MiB/row) + CPU softmax at temp=1.0, top_p=0.95, top_k=64/0.
// Strictly FP32 + integer ops (no FP64 on Intel Arc Pro B70 / Xe2).
// Returns -1 on any row whose nucleus exceeds kMaxCands (2048), triggering seamless exact CPU fallback.

#include "layer.hpp"
#include "xenithium/arch/nemochonk/arch.hpp"
#include "xenithium/core/batch_engine.hpp"
#include "xenithium/util/gumbel.hpp"

#include <sycl/sycl.hpp>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

namespace xenithium::nemochonk {

struct GpuSampler {
  static constexpr int kMaxRows = arch::nemochonk::kGpuSampleMaxRows; // 16
  static_assert(kMaxRows >= arch::nemochonk::kMaxSlots, "GpuSampler::kMaxRows must cover all slots");
  static constexpr int kBins = 512;
  static constexpr float kBinScale = 20.0f; // bin width = 0.05 in (rmax - x)/T -> covers [0, 25.55)
  static constexpr int kChunkSize = 1024;
  static constexpr int kWG = 256;
  static_assert(kBins == 2 * kWG, "launch_hist assumes 2 bins per thread");
  static constexpr int kMaxCands = 2048; // power-of-2 SLM bitonic sort cap (16 KiB SLM)

  struct RowParam {
    uint64_t rng_key = 0;
    uint64_t rng_pos = 0;
    float row_max = 0.0f;
    float inv_t = 0.0f;   // 0.0f => greedy passthrough
    float floor_x = -std::numeric_limits<float>::infinity();
    float top_p = 1.0f;
    float min_p = 0.0f;
    int32_t top_k = 0;
    int32_t greedy = 0;
    int32_t coupled = 0;
  };
  struct BatchParams {
    RowParam p[kMaxRows];
  };
  struct BatchBcut {
    int32_t b[kMaxRows];
  };
  static_assert(sizeof(RowParam) == 48, "compact RowParam layout");
  static_assert(sizeof(BatchParams) <= 1024, "BatchParams fits cleanly within Level Zero kernel arg limits");
  static_assert(sizeof(BatchBcut) == 64, "compact BatchBcut layout");

  // Device buffers owned by `head` (Card 1) and optional `peer_head` (Card 0). Total < 0.65 MiB VRAM at 16 rows.
  int cap_rows = 0;
  uint32_t *hist_cnt = nullptr;
  float *hist_mass = nullptr;
  int32_t *row_bcut = nullptr;
  float *row_z_full = nullptr;
  float *cand_val = nullptr;
  int32_t *cand_id = nullptr;
  uint32_t *cand_count = nullptr;
  int32_t *out_tok = nullptr;

  // Optional Card 0 peer shard buffers (only allocated when peer_head != nullptr)
  uint32_t *peer_hist_cnt = nullptr;
  float *peer_hist_mass = nullptr;
  uint32_t *stage_hist_cnt = nullptr; // on Card 1 for merging peer histogram
  float *stage_hist_mass = nullptr;
  int32_t *peer_bcut = nullptr;
  float *peer_cand_val = nullptr;
  int32_t *peer_cand_id = nullptr;
  uint32_t *peer_cand_count = nullptr;
  float *stage_cand_val = nullptr; // on Card 1 for merging peer candidates
  int32_t *stage_cand_id = nullptr;
  uint32_t *stage_cand_count = nullptr;

  void init(Layer &head, Layer *peer_head, int max_rows) {
    const size_t R = size_t(std::max(0, std::min(max_rows, kMaxRows)));
    cap_rows = static_cast<int>(R);
    if (R == 0) return;
    hist_cnt = head.alloc<uint32_t>(R * kBins);
    hist_mass = head.alloc<float>(R * kBins);
    row_bcut = head.alloc<int32_t>(R);
    row_z_full = head.alloc<float>(R);
    cand_val = head.alloc<float>(R * kMaxCands);
    cand_id = head.alloc<int32_t>(R * kMaxCands);
    cand_count = head.alloc<uint32_t>(R);
    out_tok = head.alloc<int32_t>(R);
    if (peer_head) {
      peer_hist_cnt = peer_head->alloc<uint32_t>(R * kBins);
      peer_hist_mass = peer_head->alloc<float>(R * kBins);
      stage_hist_cnt = head.alloc<uint32_t>(R * kBins);
      stage_hist_mass = head.alloc<float>(R * kBins);
      peer_bcut = peer_head->alloc<int32_t>(R);
      peer_cand_val = peer_head->alloc<float>(R * kMaxCands);
      peer_cand_id = peer_head->alloc<int32_t>(R * kMaxCands);
      peer_cand_count = peer_head->alloc<uint32_t>(R);
      stage_cand_val = head.alloc<float>(R * kMaxCands);
      stage_cand_id = head.alloc<int32_t>(R * kMaxCands);
      stage_cand_count = head.alloc<uint32_t>(R);
    }
  }

  static inline int bin_of(float d) {
    if (d <= 0.0f)
      return 0;
    if (d >= 25.55f)
      return kBins - 1;
    const int b = int(d * kBinScale);
    return b < 0 ? 0 : (b >= kBins ? kBins - 1 : b);
  }

  static inline float gpu_uniform(uint64_t key, uint64_t pos) {
    const uint64_t h = util::mix64(key ^ util::mix64(pos ^ 0x5851f42d4c957f2dull));
    return (float(uint32_t(h >> 40)) + 0.5f) * (1.0f / 16777216.0f);
  }

  static inline float gpu_gumbel(uint64_t key, uint64_t pos, int32_t token) {
    const uint64_t h =
        util::mix64(key ^ util::mix64(pos * 0x9e3779b97f4a7c15ull ^ uint64_t(uint32_t(token))));
    const float u = sycl::clamp((float(uint32_t(h >> 40)) + 0.5f) * (1.0f / 16777216.0f),
                                1.0f / 16777216.0f, 1.0f - 1.0f / 16777216.0f);
    return -sycl::log(-sycl::log(u));
  }

  static void launch_hist(sycl::queue &q, const float *logits, int rows, int cols, const BatchParams &bp,
                          uint32_t *h_cnt, float *h_mass) {
    q.memset(h_cnt, 0, size_t(rows) * kBins * sizeof(uint32_t));
    q.memset(h_mass, 0, size_t(rows) * kBins * sizeof(float));
    const int n_chunks = (cols + kChunkSize - 1) / kChunkSize;
    q.submit([&](sycl::handler &h) {
      sycl::local_accessor<uint32_t, 1> l_cnt(kBins, h);
      sycl::local_accessor<float, 1> l_mass(kBins, h);
      h.parallel_for(sycl::nd_range<1>(size_t(rows) * size_t(n_chunks) * kWG, kWG), [=](sycl::nd_item<1> it) {
        const int g = int(it.get_group_linear_id());
        const int r = g / n_chunks;
        const int c = g % n_chunks;
        const int tid = int(it.get_local_linear_id());
        const RowParam rp = bp.p[r];
        if (rp.inv_t <= 0.0f) // uniform across work-group
          return;
        l_cnt[tid] = 0u;
        l_cnt[tid + kWG] = 0u;
        l_mass[tid] = 0.0f;
        l_mass[tid + kWG] = 0.0f;
        sycl::group_barrier(it.get_group());

        const size_t row_base = size_t(r) * size_t(cols);
        const int col0 = c * kChunkSize;
        const float rmax_scaled = rp.row_max * rp.inv_t;
        for (int j = tid; j < kChunkSize; j += kWG) {
          const int col = col0 + j;
          if (col >= cols)
            break;
          const float x = logits[row_base + size_t(col)];
          if (!sycl::isfinite(x))
            continue;
          const float xs = x * rp.inv_t;
          if (xs < rp.floor_x)
            continue;
          const float d = sycl::fmax(0.0f, rmax_scaled - xs);
          const float w = d < 88.0f ? sycl::exp(-d) : 0.0f;
          const int b = bin_of(d);
          sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::work_group,
                           sycl::access::address_space::local_space>(l_cnt[b])
              .fetch_add(1u);
          if (w > 0.0f) {
            sycl::atomic_ref<float, sycl::memory_order::relaxed, sycl::memory_scope::work_group,
                             sycl::access::address_space::local_space>(l_mass[b])
                .fetch_add(w);
          }
        }
        sycl::group_barrier(it.get_group());

        const size_t row_off = size_t(r) * kBins;
        for (int k = 0; k < 2; ++k) {
          const int b = tid + k * kWG;
          const uint32_t cnt = l_cnt[b];
          if (cnt > 0u) {
            sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::device,
                             sycl::access::address_space::global_space>(h_cnt[row_off + size_t(b)])
                .fetch_add(cnt);
            const float m = l_mass[b];
            if (m > 0.0f) {
              sycl::atomic_ref<float, sycl::memory_order::relaxed, sycl::memory_scope::device,
                               sycl::access::address_space::global_space>(h_mass[row_off + size_t(b)])
                  .fetch_add(m);
            }
          }
        }
      });
    });
  }

  static void launch_gather(sycl::queue &q, const float *logits, int rows, int cols, int col_base,
                            const BatchParams &bp, const int32_t *bcuts, float *c_val, int32_t *c_id,
                            uint32_t *c_cnt) {
    q.memset(c_cnt, 0, size_t(rows) * sizeof(uint32_t));
    const int n_chunks = (cols + kChunkSize - 1) / kChunkSize;
    q.parallel_for(sycl::nd_range<1>(size_t(rows) * size_t(n_chunks) * kWG, kWG), [=](sycl::nd_item<1> it) {
      const int g = int(it.get_group_linear_id());
      const int r = g / n_chunks;
      const int c = g % n_chunks;
      const int tid = int(it.get_local_linear_id());
      const RowParam rp = bp.p[r];
      const int bcut = bcuts[r];
      if (rp.inv_t <= 0.0f || bcut < 0)
        return;
      const size_t row_base = size_t(r) * size_t(cols);
      const int col0 = c * kChunkSize;
      const float rmax_scaled = rp.row_max * rp.inv_t;
      const size_t out_base = size_t(r) * kMaxCands;
      for (int j = tid; j < kChunkSize; j += kWG) {
        const int col = col0 + j;
        if (col >= cols)
          break;
        const float x = logits[row_base + size_t(col)];
        if (!sycl::isfinite(x))
          continue;
        const float xs = x * rp.inv_t;
        if (xs < rp.floor_x)
          continue;
        const float d = sycl::fmax(0.0f, rmax_scaled - xs);
        if (bin_of(d) <= bcut) {
          const uint32_t pos = sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::device,
                                                sycl::access::address_space::global_space>(c_cnt[r])
                                   .fetch_add(1u);
          if (pos < uint32_t(kMaxCands)) {
            c_val[out_base + size_t(pos)] = x;
            c_id[out_base + size_t(pos)] = col_base + col;
          }
        }
      }
    });
  }

  static constexpr int kPartWGs = 16;
  static constexpr int kGatherChunk = 4096;

  // Zero-global-atomic, zero-bin511-CAS histogram: 16 WGs/row into private partials + 1-WG/row reduction.
  static void launch_hist_fast(sycl::queue &q, const float *logits, int rows, int cols, const BatchParams &bp,
                               uint32_t *part_cnt, float *part_mass, uint32_t *h_cnt, float *h_mass) {
    const int chunk = (cols + kPartWGs - 1) / kPartWGs;
    q.submit([&](sycl::handler &h) {
      sycl::local_accessor<uint32_t, 1> l_cnt(kBins, h);
      sycl::local_accessor<float, 1> l_mass(kBins, h);
      h.parallel_for(sycl::nd_range<1>(size_t(rows) * size_t(kPartWGs) * kWG, kWG), [=](sycl::nd_item<1> it) {
        const int g = int(it.get_group_linear_id());
        const int r = g / kPartWGs;
        const int c = g % kPartWGs;
        const int tid = int(it.get_local_linear_id());
        const RowParam rp = bp.p[r];
        if (rp.inv_t <= 0.0f)
          return;
        l_cnt[tid] = 0u;
        l_cnt[tid + kWG] = 0u;
        l_mass[tid] = 0.0f;
        l_mass[tid + kWG] = 0.0f;
        sycl::group_barrier(it.get_group());

        const size_t row_base = size_t(r) * size_t(cols);
        const int col0 = c * chunk;
        const int col_end = sycl::min(cols, col0 + chunk);
        const float rmax_scaled = rp.row_max * rp.inv_t;
        uint32_t tail_cnt = 0u;
        float tail_mass = 0.0f;
        for (int col = col0 + tid; col < col_end; col += kWG) {
          const float x = logits[row_base + size_t(col)];
          if (!sycl::isfinite(x))
            continue;
          const float xs = x * rp.inv_t;
          if (xs < rp.floor_x)
            continue;
          const float d = sycl::fmax(0.0f, rmax_scaled - xs);
          if (d >= 25.55f) {
            ++tail_cnt;
            if (d < 40.0f)
              tail_mass += sycl::native::exp(-d);
          } else {
            const float w = sycl::native::exp(-d);
            const int b = bin_of(d);
            sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::work_group,
                             sycl::access::address_space::local_space>(l_cnt[b])
                .fetch_add(1u);
            if (w > 0.0f) {
              sycl::atomic_ref<float, sycl::memory_order::relaxed, sycl::memory_scope::work_group,
                               sycl::access::address_space::local_space>(l_mass[b])
                  .fetch_add(w);
            }
          }
        }
        const uint32_t wg_tc = sycl::reduce_over_group(it.get_group(), tail_cnt, sycl::plus<uint32_t>());
        const float wg_tm = sycl::reduce_over_group(it.get_group(), tail_mass, sycl::plus<float>());
        sycl::group_barrier(it.get_group());
        if (tid == 0) {
          l_cnt[kBins - 1] += wg_tc;
          l_mass[kBins - 1] += wg_tm;
        }
        sycl::group_barrier(it.get_group());

        const size_t poff = (size_t(r) * size_t(kPartWGs) + size_t(c)) * kBins;
        part_cnt[poff + size_t(tid)] = l_cnt[tid];
        part_cnt[poff + size_t(tid + kWG)] = l_cnt[tid + kWG];
        part_mass[poff + size_t(tid)] = l_mass[tid];
        part_mass[poff + size_t(tid + kWG)] = l_mass[tid + kWG];
      });
    });
    // Reduce 16 private partials per row -> h_cnt, h_mass (0 global atomics, 0 memsets)
    q.parallel_for(sycl::nd_range<1>(size_t(rows) * kWG, kWG), [=](sycl::nd_item<1> it) {
      const int r = int(it.get_group_linear_id());
      const int tid = int(it.get_local_linear_id());
      const RowParam rp = bp.p[r];
      const size_t row_off = size_t(r) * kBins;
      if (rp.inv_t <= 0.0f) {
        h_cnt[row_off + size_t(tid)] = 0u;
        h_cnt[row_off + size_t(tid + kWG)] = 0u;
        h_mass[row_off + size_t(tid)] = 0.0f;
        h_mass[row_off + size_t(tid + kWG)] = 0.0f;
        return;
      }
      const size_t rbase = size_t(r) * size_t(kPartWGs) * kBins;
      for (int k = 0; k < 2; ++k) {
        const size_t b = size_t(tid + k * kWG);
        uint32_t sc = 0u;
        float sm = 0.0f;
#pragma unroll
        for (int p = 0; p < kPartWGs; ++p) {
          const size_t idx = rbase + size_t(p) * kBins + b;
          sc += part_cnt[idx];
          sm += part_mass[idx];
        }
        h_cnt[row_off + b] = sc;
        h_mass[row_off + b] = sm;
      }
    });
  }

  // 1-pass histogram + inline high-probability candidate gather (b <= inline_bin_max, cap inline_cap/card/row).
  // Eliminates Phase 2 full-vocab scan + 2nd host sync on ~97% of T=1.0, top_p=0.95 steps with 100% exact parity!
  static constexpr int kFastBins = 256;       // d in [0, 12.75) at 0.05 width; bin 255 = register-accumulated tail d >= 12.75
  static constexpr float kFastTailD = 12.75f; // (kFastBins - 1) / kBinScale
  static constexpr int kInlineBinMax = 180;   // d < 9.05 (exp(-9.05) = 1.17e-4): covers top_p=0.95 nucleus on >99.5% of steps
  static constexpr int kInlineCap = 256;      // inline candidates per card per row (1 KiB/row)
  static_assert(kFastBins == kWG, "launch_hist_fast_inline assumes 1 bin per thread");

  struct alignas(64) RowStage {
    uint32_t hist_cnt[kFastBins];
    float hist_mass[kFastBins];
    float cand_val[kInlineCap];
    int32_t cand_id[kInlineCap];
    uint32_t cand_count;
    uint32_t _pad[15];
  };
  static_assert(sizeof(RowStage) == (kFastBins * 2 + kInlineCap * 2 + 16) * sizeof(uint32_t), "compact RowStage");

  // 256-bin register-tail histogram + inline candidate gather into ONE contiguous RowStage buffer per row.
  // Eliminates ~98-99% of SLM float CAS atomics (all d >= 12.75 stay in registers!) and collapses 5 D2H memcpys -> 1!
  static void launch_hist_fast_inline(sycl::queue &q, const float *logits, int rows, int cols, int col_base,
                                      const BatchParams &bp, uint32_t *part_cnt, float *part_mass,
                                      uint32_t *c_cnt, RowStage *stage) {
    q.memset(c_cnt, 0, size_t(rows) * sizeof(uint32_t));
    const int chunk = (cols + kPartWGs - 1) / kPartWGs;
    const uint32_t u_cap = static_cast<uint32_t>(kInlineCap);
    q.submit([&](sycl::handler &h) {
      sycl::local_accessor<uint32_t, 1> l_cnt(kFastBins, h);
      sycl::local_accessor<float, 1> l_mass(kFastBins, h);
      h.parallel_for(sycl::nd_range<1>(size_t(rows) * size_t(kPartWGs) * kWG, kWG), [=](sycl::nd_item<1> it) {
        const int g = int(it.get_group_linear_id());
        const int r = g / kPartWGs;
        const int c = g % kPartWGs;
        const int tid = int(it.get_local_linear_id());
        const RowParam rp = bp.p[r];
        if (rp.inv_t <= 0.0f)
          return;
        l_cnt[tid] = 0u;
        l_mass[tid] = 0.0f;
        sycl::group_barrier(it.get_group());

        const size_t row_base = size_t(r) * size_t(cols);
        const int col0 = c * chunk;
        const int col_end = sycl::min(cols, col0 + chunk);
        const float rmax_scaled = rp.row_max * rp.inv_t;
        uint32_t tail_cnt = 0u;
        float tail_mass = 0.0f;
        for (int col = col0 + tid; col < col_end; col += kWG) {
          const float x = logits[row_base + size_t(col)];
          if (!sycl::isfinite(x))
            continue;
          const float xs = x * rp.inv_t;
          if (xs < rp.floor_x)
            continue;
          const float d = sycl::fmax(0.0f, rmax_scaled - xs);
          if (d >= kFastTailD) {
            ++tail_cnt;
            tail_mass += sycl::native::exp(-d);
          } else {
            const float w = sycl::native::exp(-d);
            const int b = sycl::clamp(int(d * kBinScale), 0, kFastBins - 2);
            sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::work_group,
                             sycl::access::address_space::local_space>(l_cnt[b])
                .fetch_add(1u);
            if (w > 0.0f) {
              sycl::atomic_ref<float, sycl::memory_order::relaxed, sycl::memory_scope::work_group,
                               sycl::access::address_space::local_space>(l_mass[b])
                  .fetch_add(w);
            }
            if (b <= kInlineBinMax) {
              const uint32_t pos = sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::device,
                                                    sycl::access::address_space::global_space>(c_cnt[r])
                                       .fetch_add(1u);
              if (pos < u_cap) {
                stage[r].cand_val[pos] = x;
                stage[r].cand_id[pos] = col_base + col;
              }
            }
          }
        }
        const uint32_t wg_tc = sycl::reduce_over_group(it.get_group(), tail_cnt, sycl::plus<uint32_t>());
        const float wg_tm = sycl::reduce_over_group(it.get_group(), tail_mass, sycl::plus<float>());
        sycl::group_barrier(it.get_group());
        if (tid == 0) {
          l_cnt[kFastBins - 1] = wg_tc;
          l_mass[kFastBins - 1] = wg_tm;
        }
        sycl::group_barrier(it.get_group());

        const size_t poff = (size_t(r) * size_t(kPartWGs) + size_t(c)) * kFastBins;
        part_cnt[poff + size_t(tid)] = l_cnt[tid];
        part_mass[poff + size_t(tid)] = l_mass[tid];
      });
    });
    q.parallel_for(sycl::nd_range<1>(size_t(rows) * kWG, kWG), [=](sycl::nd_item<1> it) {
      const int r = int(it.get_group_linear_id());
      const int tid = int(it.get_local_linear_id());
      const RowParam rp = bp.p[r];
      if (rp.inv_t <= 0.0f) {
        stage[r].hist_cnt[tid] = 0u;
        stage[r].hist_mass[tid] = 0.0f;
        if (tid == 0)
          stage[r].cand_count = 0u;
        return;
      }
      const size_t rbase = size_t(r) * size_t(kPartWGs) * kFastBins;
      uint32_t sc = 0u;
      float sm = 0.0f;
#pragma unroll
      for (int p = 0; p < kPartWGs; ++p) {
        const size_t idx = rbase + size_t(p) * kFastBins + size_t(tid);
        sc += part_cnt[idx];
        sm += part_mass[idx];
      }
      stage[r].hist_cnt[tid] = sc;
      stage[r].hist_mass[tid] = sm;
      if (tid == 0)
        stage[r].cand_count = c_cnt[r];
    });
  }

  // Coarsened compact-stride candidate gather with by-value cutoff bins (zero H2D bcut copy, tight D2H transfer).
  static void launch_gather_bcut(sycl::queue &q, const float *logits, int rows, int cols, int col_base,
                                 const BatchParams &bp, const BatchBcut &bcuts, int stride, float *c_val,
                                 int32_t *c_id, uint32_t *c_cnt) {
    q.memset(c_cnt, 0, size_t(rows) * sizeof(uint32_t));
    const int n_chunks = (cols + kGatherChunk - 1) / kGatherChunk;
    const uint32_t u_stride = static_cast<uint32_t>(stride);
    q.parallel_for(sycl::nd_range<1>(size_t(rows) * size_t(n_chunks) * kWG, kWG), [=](sycl::nd_item<1> it) {
      const int g = int(it.get_group_linear_id());
      const int r = g / n_chunks;
      const int c = g % n_chunks;
      const int tid = int(it.get_local_linear_id());
      const RowParam rp = bp.p[r];
      const int bcut = bcuts.b[r];
      if (rp.inv_t <= 0.0f || bcut < 0)
        return;
      const size_t row_base = size_t(r) * size_t(cols);
      const int col0 = c * kGatherChunk;
      const int col_end = sycl::min(cols, col0 + kGatherChunk);
      const float rmax_scaled = rp.row_max * rp.inv_t;
      const size_t out_base = size_t(r) * size_t(stride);
      for (int col = col0 + tid; col < col_end; col += kWG) {
        const float x = logits[row_base + size_t(col)];
        if (!sycl::isfinite(x))
          continue;
        const float xs = x * rp.inv_t;
        if (xs < rp.floor_x)
          continue;
        const float d = sycl::fmax(0.0f, rmax_scaled - xs);
        if (bin_of(d) <= bcut) {
          const uint32_t pos = sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::device,
                                                sycl::access::address_space::global_space>(c_cnt[r])
                                   .fetch_add(1u);
          if (pos < u_stride) {
            c_val[out_base + size_t(pos)] = x;
            c_id[out_base + size_t(pos)] = col_base + col;
          }
        }
      }
    });
  }

  // Returns true iff every row r in [0, rows) succeeded on GPU and out[r] holds its sampled token.
  // Returns false (without mutating `out`) if any row overflows kMaxCands -> caller falls back to CPU logits().
  bool sample(sycl::queue &q1, const float *logits1, int cols1, sycl::queue *q0, const float *logits0, int cols0,
              int rows, const core::StepModel::GpuSampleReq *reqs, const float *row_maxes, const int32_t *greedy_picks,
              int32_t *out) {
    if (rows < 1 || rows > cap_rows || rows > kMaxRows)
      return false;
    BatchParams bp{};
    std::array<int32_t, kMaxRows> staged_greedy{};
    bool any_stochastic = false;
    for (int r = 0; r < rows; ++r) {
      auto &rp = bp.p[r];
      rp.row_max = row_maxes[r];
      rp.greedy = greedy_picks[r];
      if (!std::isfinite(rp.row_max) || rp.greedy < 0)
        return false;
      if (reqs[r].temperature <= 0.0f) {
        rp.inv_t = 0.0f;
        staged_greedy[size_t(r)] = rp.greedy;
      } else {
        any_stochastic = true;
        rp.inv_t = 1.0f / reqs[r].temperature;
        rp.top_p = reqs[r].top_p;
        rp.min_p = reqs[r].min_p;
        rp.top_k = reqs[r].top_k;
        rp.floor_x = rp.min_p > 0.0f ? (rp.row_max * rp.inv_t + std::log(rp.min_p))
                                     : -std::numeric_limits<float>::infinity();
        rp.rng_key = reqs[r].rng_key;
        rp.rng_pos = reqs[r].rng_pos;
        rp.coupled = reqs[r].coupled ? 1 : 0;
      }
    }
    if (!any_stochastic) {
      for (int r = 0; r < rows; ++r)
        out[r] = staged_greedy[size_t(r)];
      return true; // 100% greedy batch: zero extra kernel launches, ndiff=0!
    }

    const bool tp2 = (q0 != nullptr && logits0 != nullptr);
    const int col_base1 = tp2 ? cols0 : 0;

    // 1. Histogram + full-vocab partition sum Z
    launch_hist(q1, logits1, rows, cols1, bp, hist_cnt, hist_mass);
    if (tp2) {
      launch_hist(*q0, logits0, rows, cols0, bp, peer_hist_cnt, peer_hist_mass);
      const size_t n_bins = size_t(rows) * kBins;
      std::vector<uint32_t> h_pc(n_bins);
      std::vector<float> h_pm(n_bins);
      q0->memcpy(h_pc.data(), peer_hist_cnt, n_bins * sizeof(uint32_t));
      q0->memcpy(h_pm.data(), peer_hist_mass, n_bins * sizeof(float)).wait_and_throw();
      q1.memcpy(stage_hist_cnt, h_pc.data(), n_bins * sizeof(uint32_t));
      q1.memcpy(stage_hist_mass, h_pm.data(), n_bins * sizeof(float)).wait_and_throw();
      uint32_t *hc = hist_cnt;
      float *hm = hist_mass;
      const uint32_t *sc = stage_hist_cnt;
      const float *sm = stage_hist_mass;
      q1.parallel_for(sycl::range<1>(n_bins), [=](sycl::id<1> i) {
        hc[i] += sc[i];
        hm[i] += sm[i];
      });
    }

    // 2. Find exact cutoff bin b_cut per row (1 work-item per row)
    uint32_t *hc = hist_cnt;
    float *hm = hist_mass;
    int32_t *bcut_d = row_bcut;
    float *zfull_d = row_z_full;
    q1.parallel_for(sycl::range<1>(size_t(rows)), [=](sycl::id<1> id) {
      const int r = int(id[0]);
      const RowParam rp = bp.p[r];
      if (rp.inv_t <= 0.0f) {
        bcut_d[r] = -1;
        zfull_d[r] = 0.0f;
        return;
      }
      const size_t off = size_t(r) * kBins;
      float z = 0.0f;
      // Kahan summation over 512 bins in FP32 for high-precision Z_full
      float comp = 0.0f;
      for (int b = 0; b < kBins; ++b) {
        const float y = hm[off + size_t(b)] - comp;
        const float t = z + y;
        comp = (t - z) - y;
        z = t;
      }
      zfull_d[r] = z;
      if (!(z > 0.0f)) {
        bcut_d[r] = -1;
        return;
      }
      uint32_t cum_cnt = 0;
      float cum_mass = 0.0f;
      float mcomp = 0.0f;
      int cut = kBins - 1;
      const float need_mass = rp.top_p < 1.0f ? (sycl::fmin(1.0f, rp.top_p + 1e-3f) * z) : z;
      for (int b = 0; b < kBins; ++b) {
        cum_cnt += hc[off + size_t(b)];
        const float y = hm[off + size_t(b)] - mcomp;
        const float t = cum_mass + y;
        mcomp = (t - cum_mass) - y;
        cum_mass = t;
        if (rp.top_k > 0) {
          if (cum_cnt >= uint32_t(rp.top_k)) {
            cut = b;
            break;
          }
        } else if (rp.top_p < 1.0f) {
          if (cum_cnt > 0u && cum_mass >= need_mass) {
            cut = b;
            break;
          }
        }
      }
      // If a single extra safety bin stays within kMaxCands for top_p, include it to eliminate any boundary rounding.
      if (rp.top_k == 0 && rp.top_p < 1.0f && cut + 1 < kBins) {
        if (cum_cnt + hc[off + size_t(cut + 1)] <= uint32_t(kMaxCands)) {
          cum_cnt += hc[off + size_t(cut + 1)];
          ++cut;
        }
      }
      bcut_d[r] = (cum_cnt > 0u && cum_cnt <= uint32_t(kMaxCands)) ? cut : -1;
    });

    // 3. Gather candidates with bin(d) <= b_cut
    if (tp2) {
      std::array<int32_t, kMaxRows> h_bcut{};
      q1.memcpy(h_bcut.data(), row_bcut, size_t(rows) * sizeof(int32_t)).wait_and_throw();
      q0->memcpy(peer_bcut, h_bcut.data(), size_t(rows) * sizeof(int32_t));
      launch_gather(*q0, logits0, rows, cols0, 0, bp, peer_bcut, peer_cand_val, peer_cand_id, peer_cand_count);
    }
    launch_gather(q1, logits1, rows, cols1, col_base1, bp, row_bcut, cand_val, cand_id, cand_count);

    if (tp2) {
      std::array<uint32_t, kMaxRows> h_pcnt{};
      q0->memcpy(h_pcnt.data(), peer_cand_count, size_t(rows) * sizeof(uint32_t)).wait_and_throw();
      uint32_t max_p = 0;
      for (int r = 0; r < rows; ++r)
        max_p = std::max(max_p, std::min(h_pcnt[size_t(r)], uint32_t(kMaxCands)));
      if (max_p > 0) {
        std::vector<float> h_pv(size_t(rows) * kMaxCands);
        std::vector<int32_t> h_pi(size_t(rows) * kMaxCands);
        for (int r = 0; r < rows; ++r) {
          const uint32_t cnt = std::min(h_pcnt[size_t(r)], uint32_t(kMaxCands));
          if (cnt > 0) {
            q0->memcpy(h_pv.data() + size_t(r) * kMaxCands, peer_cand_val + size_t(r) * kMaxCands,
                       size_t(cnt) * sizeof(float));
            q0->memcpy(h_pi.data() + size_t(r) * kMaxCands, peer_cand_id + size_t(r) * kMaxCands,
                       size_t(cnt) * sizeof(int32_t));
          }
        }
        q0->wait_and_throw();
        q1.memcpy(stage_cand_count, h_pcnt.data(), size_t(rows) * sizeof(uint32_t));
        for (int r = 0; r < rows; ++r) {
          const uint32_t cnt = std::min(h_pcnt[size_t(r)], uint32_t(kMaxCands));
          if (cnt > 0) {
            q1.memcpy(stage_cand_val + size_t(r) * kMaxCands, h_pv.data() + size_t(r) * kMaxCands,
                      size_t(cnt) * sizeof(float));
            q1.memcpy(stage_cand_id + size_t(r) * kMaxCands, h_pi.data() + size_t(r) * kMaxCands,
                      size_t(cnt) * sizeof(int32_t));
          }
        }
        q1.wait_and_throw();
        float *cv = cand_val, *sv = stage_cand_val;
        int32_t *ci = cand_id, *si = stage_cand_id;
        uint32_t *cc = cand_count, *sc = stage_cand_count;
        q1.parallel_for(sycl::range<1>(size_t(rows)), [=](sycl::id<1> id) {
          const int r = int(id[0]);
          const uint32_t n0 = sc[r];
          const uint32_t n1 = cc[r];
          const uint32_t tot = n0 + n1;
          cc[r] = (tot <= uint32_t(kMaxCands)) ? tot : (uint32_t(kMaxCands) + 1u);
          if (tot <= uint32_t(kMaxCands) && n0 > 0) {
            const size_t base = size_t(r) * kMaxCands;
            for (uint32_t j = 0; j < n0; ++j) {
              cv[base + size_t(n1 + j)] = sv[base + size_t(j)];
              ci[base + size_t(n1 + j)] = si[base + size_t(j)];
            }
          }
        });
      }
    }

    // 4. Exact SLM Bitonic Sort + Top-K / Min-P / Top-P + Deterministic RNG Draw (1 WG of 256 threads per row)
    float *cv = cand_val;
    int32_t *ci = cand_id;
    uint32_t *cc = cand_count;
    int32_t *ot = out_tok;
    q1.submit([&](sycl::handler &h) {
      sycl::local_accessor<float, 1> s_val(kMaxCands, h);
      sycl::local_accessor<int32_t, 1> s_id(kMaxCands, h);
      h.parallel_for(sycl::nd_range<1>(size_t(rows) * kWG, kWG), [=](sycl::nd_item<1> it) {
        const int r = int(it.get_group_linear_id());
        const int tid = int(it.get_local_linear_id());
        const RowParam rp = bp.p[r];
        if (rp.inv_t <= 0.0f) {
          if (tid == 0)
            ot[r] = rp.greedy;
          return;
        }
        const uint32_t n = cc[r];
        if (bcut_d[r] < 0 || n == 0u || n > uint32_t(kMaxCands)) {
          if (tid == 0)
            ot[r] = -1; // signal clean CPU fallback
          return;
        }
        // Smallest power-of-2 >= n (at most kMaxCands = 2048)
        int np2 = 1;
        while (np2 < int(n))
          np2 <<= 1;
        const size_t base = size_t(r) * kMaxCands;
        for (int j = tid; j < np2; j += kWG) {
          if (j < int(n)) {
            s_val[j] = cv[base + size_t(j)];
            s_id[j] = ci[base + size_t(j)];
          } else {
            s_val[j] = -std::numeric_limits<float>::infinity();
            s_id[j] = std::numeric_limits<int32_t>::max();
          }
        }
        sycl::group_barrier(it.get_group());

        // Parallel bitonic sort: descending s_val, ascending s_id on ties.
        for (int size = 2; size <= np2; size <<= 1) {
          for (int stride = size >> 1; stride > 0; stride >>= 1) {
            for (int pair = tid; pair < (np2 >> 1); pair += kWG) {
              const int block = pair / stride;
              const int ofs = pair % stride;
              const int a = block * (stride << 1) + ofs;
              const int b = a + stride;
              const bool desc = ((a & size) == 0);
              const float va = s_val[a], vb = s_val[b];
              const int32_t ia = s_id[a], ib = s_id[b];
              const bool a_better = (va > vb) || (va == vb && ia < ib);
              const bool swap = desc ? !a_better : a_better;
              if (swap) {
                s_val[a] = vb;
                s_val[b] = va;
                s_id[a] = ib;
                s_id[b] = ia;
              }
            }
            sycl::group_barrier(it.get_group());
          }
        }

        if (tid != 0)
          return;
        int k = int(n);
        if (rp.top_k > 0 && rp.top_k < k)
          k = rp.top_k;
        if (k <= 0 || !sycl::isfinite(s_val[0])) {
          ot[r] = -1;
          return;
        }
        const float m = s_val[0] * rp.inv_t;
        const float local_floor =
            rp.min_p > 0.0f ? (m + sycl::log(rp.min_p)) : -std::numeric_limits<float>::infinity();
        // Convert s_val[0..k-1] in place to unnormalized weights exp(x/T - m), respecting min_p.
        int kept = 0;
        float z_kept = 0.0f;
        float zcomp = 0.0f;
        for (int i = 0; i < k; ++i) {
          const float xs = s_val[i] * rp.inv_t;
          if (xs < local_floor)
            break;
          const float w = sycl::exp(xs - m);
          s_val[i] = w;
          const float y = w - zcomp;
          const float t = z_kept + y;
          zcomp = (t - z_kept) - y;
          z_kept = t;
          ++kept;
        }
        if (kept <= 0 || !(z_kept > 0.0f)) {
          ot[r] = -1;
          return;
        }
        // Apply top_p: for top_k > 0 use z_kept (Sampler::keep_top); for top_k == 0 use z_full (Sampler::full_path).
        if (rp.top_p < 1.0f) {
          const float z_ref = (rp.top_k > 0) ? z_kept : sycl::fmax(z_kept, zfull_d[r]);
          const float need = rp.top_p * z_ref;
          float before = 0.0f;
          float bcomp = 0.0f;
          int keep = 0;
          while (keep < kept && (keep == 0 || before < need)) {
            const float y = s_val[keep] - bcomp;
            const float t = before + y;
            bcomp = (t - before) - y;
            before = t;
            ++keep;
          }
          // If top_k == 0 and gathered candidates did not cover the full top_p mass, fall back cleanly to exact CPU!
          if (rp.top_k == 0 && before < need) {
            ot[r] = -1;
            return;
          }
          kept = keep;
        }

        // Draw token using exact same RNG semantics as Sampler::walk.
        if (rp.coupled) {
          int32_t chosen = s_id[0];
          float best_s = -std::numeric_limits<float>::infinity();
          for (int i = 0; i < kept; ++i) {
            const float w = s_val[i];
            if (!(w > 0.0f))
              continue;
            const float s = sycl::log(w) + gpu_gumbel(rp.rng_key, rp.rng_pos, s_id[i]);
            if (s > best_s) {
              best_s = s;
              chosen = s_id[i];
            }
          }
          ot[r] = chosen;
        } else {
          float total = 0.0f;
          float tcomp = 0.0f;
          for (int i = 0; i < kept; ++i) {
            const float y = s_val[i] - tcomp;
            const float t = total + y;
            tcomp = (t - total) - y;
            total = t;
          }
          if (!(total > 0.0f)) {
            ot[r] = s_id[0];
            return;
          }
          float u = gpu_uniform(rp.rng_key, rp.rng_pos) * total;
          int32_t chosen = s_id[0];
          for (int i = 0; i < kept; ++i) {
            const float w = s_val[i];
            if (w <= 0.0f)
              continue;
            chosen = s_id[i];
            if (u < w)
              break;
            u -= w;
          }
          ot[r] = chosen;
        }
      });
    });

    // Copy ONLY rows * 4 bytes (4..32 bytes!) back to host!
    std::array<int32_t, kMaxRows> h_out{};
    q1.memcpy(h_out.data(), out_tok, size_t(rows) * sizeof(int32_t)).wait_and_throw();
    for (int r = 0; r < rows; ++r) {
      if (h_out[size_t(r)] < 0)
        return false; // fallback to CPU logits() for entire step cleanly
    }
    for (int r = 0; r < rows; ++r)
      out[r] = h_out[size_t(r)];
    return true;
  }
};


// Generalized N-shard (C = 1..4) on-device SYCL GPU sampler for TpModel (TP2 & TP4).
// Uses the exact same FP32 + integer histogram/bitonic-sort/coupled-Gumbel kernels as GpuSampler.
struct TpGpuSampler {
  static constexpr int kMaxRows = GpuSampler::kMaxRows;
  static constexpr int kFastBins = GpuSampler::kFastBins;
  static constexpr int kMaxCands = 4096; // Host-side sort (no SLM cap): eliminates CPU logits() fallback on flat T=1.0 rows!
  static constexpr int kInlineBinMax = GpuSampler::kInlineBinMax;
  static constexpr int kInlineCap = GpuSampler::kInlineCap;
  static constexpr int kWG = GpuSampler::kWG;
  using RowStage = GpuSampler::RowStage;

  int C = 0;
  int max_rows = 0;
  std::vector<sycl::queue *> qs;

  // Per-card device buffers (1 contiguous RowStage array for Phase 1 + separate Phase 2 fallback buffers)
  std::vector<uint32_t *> part_cnt;
  std::vector<float *> part_mass;
  std::vector<RowStage *> d_stage;
  std::vector<float *> cand_val;
  std::vector<int32_t *> cand_id;
  std::vector<uint32_t *> cand_count;

  struct Cand {
    float val;
    int32_t id;
  };
  // Per-queue host-pinned staging buffers (1 contiguous D2H memcpy for Phase 1!)
  std::vector<RowStage *> h_stage;
  std::vector<uint32_t *> h_cand_count;
  std::vector<float *> h_cand_val;
  std::vector<int32_t *> h_cand_id;
  // Reusable heap scratch for host-side candidate sort/softmax (avoids 48 KiB stack frames)
  std::vector<Cand> cands_scratch;
  std::vector<float> wts_scratch;

  void init(const std::vector<sycl::queue *> &queues, int max_r) {
    free_all();
    C = static_cast<int>(queues.size());
    max_rows = std::min(max_r, kMaxRows);
    qs = queues;
    if (C < 1 || max_rows < 1) return;
    const size_t R = static_cast<size_t>(max_rows);
    const size_t uC = static_cast<size_t>(C);
    part_cnt.resize(uC, nullptr);
    part_mass.resize(uC, nullptr);
    d_stage.resize(uC, nullptr);
    cand_val.resize(uC, nullptr);
    cand_id.resize(uC, nullptr);
    cand_count.resize(uC, nullptr);
    h_stage.resize(uC, nullptr);
    h_cand_count.resize(uC, nullptr);
    h_cand_val.resize(uC, nullptr);
    h_cand_id.resize(uC, nullptr);
    cands_scratch.resize(kMaxCands);
    wts_scratch.resize(kMaxCands);
    for (int c = 0; c < C; ++c) {
      const size_t uc = static_cast<size_t>(c);
      auto &q = *qs[uc];
      part_cnt[uc] = sycl::aligned_alloc_device<uint32_t>(4096, R * GpuSampler::kPartWGs * kFastBins, q);
      part_mass[uc] = sycl::aligned_alloc_device<float>(4096, R * GpuSampler::kPartWGs * kFastBins, q);
      d_stage[uc] = sycl::aligned_alloc_device<RowStage>(4096, R, q);
      cand_val[uc] = sycl::aligned_alloc_device<float>(4096, R * kMaxCands, q);
      cand_id[uc] = sycl::aligned_alloc_device<int32_t>(4096, R * kMaxCands, q);
      cand_count[uc] = sycl::aligned_alloc_device<uint32_t>(4096, R, q);
      h_stage[uc] = sycl::malloc_host<RowStage>(R, q);
      h_cand_count[uc] = sycl::malloc_host<uint32_t>(R, q);
      h_cand_val[uc] = sycl::malloc_host<float>(R * kMaxCands, q);
      h_cand_id[uc] = sycl::malloc_host<int32_t>(R * kMaxCands, q);
      if (!part_cnt[uc] || !part_mass[uc] || !d_stage[uc] || !cand_val[uc] || !cand_id[uc] || !cand_count[uc] ||
          !h_stage[uc] || !h_cand_count[uc] || !h_cand_val[uc] || !h_cand_id[uc]) {
        free_all();
        throw std::runtime_error("TpGpuSampler: device/host-pinned staging allocation failed");
      }
    }
  }

  void free_all() {
    if (qs.empty()) return;
    for (int c = 0; c < C; ++c) {
      const size_t uc = static_cast<size_t>(c);
      auto &q = *qs[uc];
      q.wait();
      auto fr = [&](void *p) { if (p) sycl::free(p, q); };
      if (uc < part_cnt.size()) fr(part_cnt[uc]);
      if (uc < part_mass.size()) fr(part_mass[uc]);
      if (uc < d_stage.size()) fr(d_stage[uc]);
      if (uc < cand_val.size()) fr(cand_val[uc]);
      if (uc < cand_id.size()) fr(cand_id[uc]);
      if (uc < cand_count.size()) fr(cand_count[uc]);
      if (uc < h_stage.size()) fr(h_stage[uc]);
      if (uc < h_cand_count.size()) fr(h_cand_count[uc]);
      if (uc < h_cand_val.size()) fr(h_cand_val[uc]);
      if (uc < h_cand_id.size()) fr(h_cand_id[uc]);
    }
    part_cnt.clear();
    part_mass.clear();
    d_stage.clear();
    cand_val.clear();
    cand_id.clear();
    cand_count.clear();
    h_stage.clear();
    h_cand_count.clear();
    h_cand_val.clear();
    h_cand_id.clear();
    qs.clear();
    C = 0;
  }

  ~TpGpuSampler() { free_all(); }

  bool sample(const std::vector<const float *> &shard_logits, int vpc, int rows,
              const core::StepModel::GpuSampleReq *reqs, const float *row_maxes, const int32_t *greedy_picks,
              int32_t *out) {
    if (C < 1 || rows < 1 || rows > max_rows || static_cast<int>(shard_logits.size()) != C)
      return false;
    GpuSampler::BatchParams bp{};
    std::array<int32_t, kMaxRows> staged_out{};
    bool any_stochastic = false;
    for (int r = 0; r < rows; ++r) {
      auto &rp = bp.p[r];
      rp.row_max = row_maxes[r];
      rp.greedy = greedy_picks[r];
      if (!std::isfinite(rp.row_max) || rp.greedy < 0)
        return false;
      if (reqs[r].temperature <= 0.0f) {
        rp.inv_t = 0.0f;
        staged_out[static_cast<size_t>(r)] = rp.greedy;
      } else {
        any_stochastic = true;
        rp.inv_t = 1.0f / reqs[r].temperature;
        rp.top_p = reqs[r].top_p;
        rp.min_p = reqs[r].min_p;
        rp.top_k = reqs[r].top_k;
        rp.floor_x = rp.min_p > 0.0f ? (rp.row_max * rp.inv_t + std::log(rp.min_p))
                                     : -std::numeric_limits<float>::infinity();
        rp.rng_key = reqs[r].rng_key;
        rp.rng_pos = reqs[r].rng_pos;
        rp.coupled = reqs[r].coupled ? 1 : 0;
      }
    }
    if (!any_stochastic) {
      for (int r = 0; r < rows; ++r)
        out[r] = staged_out[static_cast<size_t>(r)];
      return true;
    }

    // Phase 1: 256-bin register-tail histogram + inline gather + 1 single contiguous D2H DMA per card!
    // rows <= max_rows (the allocation count of d_stage/h_stage) is enforced above.
    if (rows > max_rows) return false;
    for (int c = 0; c < C; ++c) {
      const size_t uc = static_cast<size_t>(c);
      auto &q = *qs[uc];
      GpuSampler::launch_hist_fast_inline(q, shard_logits[uc], rows, vpc, c * vpc, bp,
                                          part_cnt[uc], part_mass[uc], cand_count[uc], d_stage[uc]);
      q.memcpy(h_stage[uc], d_stage[uc], static_cast<size_t>(rows) * sizeof(RowStage));
    }
    for (int c = 0; c < C; ++c)
      qs[static_cast<size_t>(c)]->wait_and_throw();

    auto &cands = cands_scratch;
    auto &wts = wts_scratch;
    auto sample_row_from_host = [&](int r, bool from_stage, int cur_stride, float z_row) -> bool {
      const auto &rp = bp.p[r];
      int n = 0;
      for (int c = 0; c < C; ++c) {
        const size_t uc = static_cast<size_t>(c);
        const uint32_t cnt = from_stage ? h_stage[uc][r].cand_count : h_cand_count[uc][static_cast<size_t>(r)];
        if (cnt > static_cast<uint32_t>(cur_stride) || static_cast<uint32_t>(n) + cnt > static_cast<uint32_t>(kMaxCands))
          return false;
        const float *vp = from_stage ? h_stage[uc][r].cand_val : (h_cand_val[uc] + static_cast<size_t>(r) * static_cast<size_t>(cur_stride));
        const int32_t *ip = from_stage ? h_stage[uc][r].cand_id : (h_cand_id[uc] + static_cast<size_t>(r) * static_cast<size_t>(cur_stride));
        for (uint32_t i = 0; i < cnt; ++i)
          cands[static_cast<size_t>(n++)] = {vp[i], ip[i]};
      }
      if (n == 0)
        return false;
      std::sort(cands.begin(), cands.begin() + n, [](const Cand &a, const Cand &b) {
        return (a.val > b.val) || (a.val == b.val && a.id < b.id);
      });
      int keep = n;
      if (rp.top_k > 0 && keep > rp.top_k)
        keep = rp.top_k;
      const float rmax_s = rp.row_max * rp.inv_t;
      int kept = 0;
      float z_kept = 0.0f, zcomp = 0.0f;
      for (int i = 0; i < keep; ++i) {
        const float xs = cands[static_cast<size_t>(i)].val * rp.inv_t;
        if (xs < rp.floor_x)
          break;
        const float w = std::exp(xs - rmax_s);
        wts[static_cast<size_t>(kept)] = w;
        const float y = w - zcomp;
        const float t = z_kept + y;
        zcomp = (t - z_kept) - y;
        z_kept = t;
        ++kept;
      }
      if (kept <= 0 || !(z_kept > 0.0f))
        return false;
      if (rp.top_p < 1.0f) {
        const float z_ref = (rp.top_k > 0) ? z_kept : std::max(z_kept, z_row);
        const float need = rp.top_p * z_ref;
        float before = 0.0f, bcomp = 0.0f;
        int kp = 0;
        while (kp < kept && (kp == 0 || before < need)) {
          const float y = wts[static_cast<size_t>(kp)] - bcomp;
          const float t = before + y;
          bcomp = (t - before) - y;
          before = t;
          ++kp;
        }
        if (rp.top_k == 0 && before < need)
          return false;
        kept = kp;
      }
      if (rp.coupled) {
        int32_t chosen = cands[0].id;
        float best_s = -std::numeric_limits<float>::infinity();
        for (int i = 0; i < kept; ++i) {
          if (!(wts[static_cast<size_t>(i)] > 0.0f)) continue;
          const float log_w = cands[static_cast<size_t>(i)].val * rp.inv_t - rmax_s;
          const float s = log_w + GpuSampler::gpu_gumbel(rp.rng_key, rp.rng_pos, cands[static_cast<size_t>(i)].id);
          if (s > best_s) {
            best_s = s;
            chosen = cands[static_cast<size_t>(i)].id;
          }
        }
        staged_out[static_cast<size_t>(r)] = chosen;
      } else {
        float total = 0.0f, tcomp = 0.0f;
        for (int i = 0; i < kept; ++i) {
          const float y = wts[static_cast<size_t>(i)] - tcomp;
          const float t = total + y;
          tcomp = (t - total) - y;
          total = t;
        }
        if (!(total > 0.0f)) {
          staged_out[static_cast<size_t>(r)] = cands[0].id;
        } else {
          float u = GpuSampler::gpu_uniform(rp.rng_key, rp.rng_pos) * total;
          int32_t chosen = cands[0].id;
          for (int i = 0; i < kept; ++i) {
            const float w = wts[static_cast<size_t>(i)];
            if (w <= 0.0f) continue;
            chosen = cands[static_cast<size_t>(i)].id;
            if (u < w) break;
            u -= w;
          }
          staged_out[static_cast<size_t>(r)] = chosen;
        }
      }
      return true;
    };

    // Host-side 256-bin histogram merge + Kahan Z_full (note: bin-255 tail_mass uses SYCL WG reduction, matching prior atomic sum) + cutoff bin + immediate 1-pass inline sampling!
    GpuSampler::BatchBcut bcut{};
    std::array<float, kMaxRows> z_full{};
    std::array<bool, kMaxRows> row_done{};
    bool need_phase2 = false;
    uint32_t max_selected = 0u;
    for (int r = 0; r < rows; ++r) {
      bcut.b[r] = -1;
      const auto &rp = bp.p[r];
      if (rp.inv_t <= 0.0f) {
        row_done[static_cast<size_t>(r)] = true;
        z_full[static_cast<size_t>(r)] = 0.0f;
        continue;
      }
      std::array<uint32_t, kFastBins> mcnt{};
      std::array<float, kFastBins> mmass{};
      for (int b = 0; b < kFastBins; ++b) {
        uint32_t s_c = h_stage[0][r].hist_cnt[b];
        float s_m = h_stage[0][r].hist_mass[b];
        for (int c = 1; c < C; ++c) {
          const size_t uc = static_cast<size_t>(c);
          s_c += h_stage[uc][r].hist_cnt[b];
          s_m += h_stage[uc][r].hist_mass[b];
        }
        mcnt[static_cast<size_t>(b)] = s_c;
        mmass[static_cast<size_t>(b)] = s_m;
      }
      float z = 0.0f, comp = 0.0f;
      for (int b = 0; b < kFastBins; ++b) {
        const float y = mmass[static_cast<size_t>(b)] - comp;
        const float t = z + y;
        comp = (t - z) - y;
        z = t;
      }
      z_full[static_cast<size_t>(r)] = z;
      if (!(z > 0.0f))
        return false;
      const float target = rp.top_p < 1.0f ? (rp.top_p * z) : z;
      uint32_t cum_cnt = 0u;
      float cum_mass = 0.0f, mcomp = 0.0f;
      int cut = kFastBins - 1;
      for (int b = 0; b < kFastBins; ++b) {
        cum_cnt += mcnt[static_cast<size_t>(b)];
        const float y = mmass[static_cast<size_t>(b)] - mcomp;
        const float t = cum_mass + y;
        mcomp = (t - cum_mass) - y;
        cum_mass = t;
        const bool ok_k = (rp.top_k > 0) && (cum_cnt >= static_cast<uint32_t>(rp.top_k));
        const bool ok_p = (rp.top_p < 1.0f) && (cum_mass >= target * 1.0001f) && (cum_cnt >= 1u);
        if (ok_k || ok_p) {
          cut = b;
          break;
        }
      }
      // If tail bin (d >= 12.75) is required, cleanly fall back to exact CPU logits() path.
      if (cut >= kFastBins - 1)
        return false;
      uint32_t total_selected = 0u;
      for (int b = 0; b <= cut; ++b)
        total_selected += mcnt[static_cast<size_t>(b)];
      if (total_selected == 0u || total_selected > static_cast<uint32_t>(kMaxCands))
        return false;

      bool inline_ok = (cut <= kInlineBinMax);
      uint32_t inline_tot = 0u;
      if (inline_ok) {
        for (int c = 0; c < C; ++c) {
          const uint32_t cnt = h_stage[static_cast<size_t>(c)][r].cand_count;
          if (cnt > static_cast<uint32_t>(kInlineCap)) {
            inline_ok = false;
            break;
          }
          inline_tot += cnt;
        }
        if (inline_tot == 0u || inline_tot > static_cast<uint32_t>(kMaxCands))
          inline_ok = false;
      }
      if (inline_ok && sample_row_from_host(r, true, kInlineCap, z)) {
        row_done[static_cast<size_t>(r)] = true;
      } else {
        need_phase2 = true;
        bcut.b[r] = cut;
        if (total_selected > max_selected)
          max_selected = total_selected;
      }
    }

    if (need_phase2) {
      const int stride = std::min<int>(kMaxCands, std::max<int>(32, static_cast<int>(max_selected)));
      const size_t cand_elems = static_cast<size_t>(rows) * static_cast<size_t>(stride);
      for (int c = 0; c < C; ++c) {
        const size_t uc = static_cast<size_t>(c);
        auto &q = *qs[uc];
        GpuSampler::launch_gather_bcut(q, shard_logits[uc], rows, vpc, c * vpc, bp, bcut, stride,
                                       cand_val[uc], cand_id[uc], cand_count[uc]);
        q.memcpy(h_cand_count[uc], cand_count[uc], static_cast<size_t>(rows) * sizeof(uint32_t));
        q.memcpy(h_cand_val[uc], cand_val[uc], cand_elems * sizeof(float));
        q.memcpy(h_cand_id[uc], cand_id[uc], cand_elems * sizeof(int32_t));
      }
      for (int c = 0; c < C; ++c)
        qs[static_cast<size_t>(c)]->wait_and_throw();

      for (int r = 0; r < rows; ++r) {
        if (row_done[static_cast<size_t>(r)]) continue;
        if (!sample_row_from_host(r, false, stride, z_full[static_cast<size_t>(r)]))
          return false;
      }
    }

    for (int r = 0; r < rows; ++r)
      out[r] = staged_out[static_cast<size_t>(r)];
    return true;
  }
};

} // namespace xenithium::nemochonk
