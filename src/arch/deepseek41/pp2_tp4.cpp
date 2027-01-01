#include "pp2_tp4.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <exception>
#include <mutex>
#include <optional>
#include <thread>
#include <utility>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/oneapi/backend/level_zero.hpp>

#include "csa_kv_tier_rt.hpp"
#include "dspark_schedule.hpp"
#include "head.hpp"
#include "model_internal.hpp"
#include "xenithium/arch/deepseek41/engram_table.hpp"
#include "xenithium/arch/deepseek41/prompt_stream.hpp"
#include "xenithium/kernels/comm/wait_bound.hpp"
#include "xenithium/model/config.hpp"
#include "xenithium/util/env.hpp"

namespace xenithium::arch::deepseek41 {

namespace pp2 {

// External-linkage SYCL/ESIMD kernel tag for Socket-1 HostUncached device-flag handoff sync.
// Polls one 64-byte-isolated HostUncached cache line written by Socket 0's Copy Engine
// (zero host event.wait_and_throw() stalls, zero cross-socket GPU shader writes, ~8 GRFs, 0 spills).
class Pp2HandoffWaitK;

inline void submit_handoff_flag_wait(sycl::queue &q, const uint32_t *flag_line, uint32_t want,
                                     uint64_t wait_cycles, uint32_t *err_word) {
  q.parallel_for<Pp2HandoffWaitK>(sycl::range<1>(1), [=](sycl::id<1>) SYCL_ESIMD_KERNEL {
    namespace esimd = sycl::ext::intel::esimd;
    constexpr auto kUc64 = esimd::properties{esimd::cache_hint_L1<esimd::cache_hint::uncached>,
                                             esimd::cache_hint_L2<esimd::cache_hint::uncached>,
                                             esimd::alignment<64>};
    uint32_t got = static_cast<uint32_t>(esimd::block_load<uint32_t, 16>(flag_line, kUc64)[0]);
    if (static_cast<int32_t>(got - want) < 0) {
      const uint64_t t0 = esimd::rdtsc();
      while (static_cast<int32_t>(got - want) < 0) {
        const uint64_t t1 = esimd::rdtsc();
        while (esimd::rdtsc() - t1 < 64u) {
        }
        esimd::fence<esimd::memory_kind::global, esimd::fence_flush_op::none, esimd::fence_scope::system>();
        got = static_cast<uint32_t>(esimd::block_load<uint32_t, 16>(flag_line, kUc64)[0]);
        if (static_cast<int32_t>(got - want) < 0 && esimd::rdtsc() - t0 > wait_cycles) {
          if (err_word) err_word[0] = 1u;
          break;
        }
      }
    }
    esimd::fence<esimd::memory_kind::global, esimd::fence_flush_op::none, esimd::fence_scope::system>();
  });
}

// Compact 64-entry row mapping passed by value to Socket-0 local forest gather kernels.
struct ForestRowMap64 {
  uint8_t idx[64]{};
  static ForestRowMap64 pack(const int *rows, int n) {
    ForestRowMap64 m{};
    for (int i = 0; i < n && i < 64; ++i) m.idx[i] = static_cast<uint8_t>(rows[i]);
    return m;
  }
};

struct ForestStepLayerDesc {
  uint8_t *dst_lat = nullptr;
  const uint8_t *src_lat = nullptr;
  uint16_t *dst_sc = nullptr;
  const uint16_t *src_sc = nullptr;
};

// External-linkage 0-spill Socket-0 ESIMD gather for SpecPP2-B1 forest step_rows -> win.step_rows (~10 GRFs, 0 spills).
template <kernels::CsaKvFmt FMT>
class Pp2ForestGatherStepK;

template <kernels::CsaKvFmt FMT>
inline void submit_forest_gather_step(sycl::queue &q, const ForestStepLayerDesc *descs, int num_layers,
                                      int slot, ForestRowMap64 map, int n) {
  constexpr int kWg = 8;
  constexpr uint32_t kRowBytes = static_cast<uint32_t>(kernels::csa_row_payload_bytes(FMT));
  constexpr uint32_t kRowWords = kRowBytes / 4u;
  constexpr uint32_t kWordsPerLane = kRowWords / kWg;
  static_assert(kRowBytes % (kWg * 4u) == 0, "CSA step row must divide evenly across 8 ESIMD lanes");
  q.parallel_for<Pp2ForestGatherStepK<FMT>>(
      sycl::nd_range<2>({static_cast<size_t>(num_layers), static_cast<size_t>(n) * kWg}, {1, kWg}),
      [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
        namespace esimd = sycl::ext::intel::esimd;
        const int li = static_cast<int>(it.get_group(0));
        const int j = static_cast<int>(it.get_group(1));
        const int lid = static_cast<int>(it.get_local_id(1));
        const ForestStepLayerDesc d = descs[li];
        const size_t src_row = static_cast<size_t>(slot) * kernels::kCsaMaxRows + static_cast<size_t>(map.idx[j]);
        const size_t dst_row = static_cast<size_t>(slot) * kernels::kCsaMaxRows + static_cast<size_t>(j);
        const uint32_t *sp = reinterpret_cast<const uint32_t *>(d.src_lat + src_row * kRowBytes);
        uint32_t *dp = reinterpret_cast<uint32_t *>(d.dst_lat + dst_row * kRowBytes);
        const esimd::simd<uint32_t, kWordsPerLane> v =
            esimd::block_load<uint32_t, kWordsPerLane>(sp + static_cast<size_t>(lid) * kWordsPerLane);
        esimd::block_store<uint32_t, kWordsPerLane>(dp + static_cast<size_t>(lid) * kWordsPerLane, v);
        if constexpr (FMT != kernels::CsaKvFmt::bf16) {
          if (lid == 0) {
            const esimd::simd<uint16_t, kernels::kCsaQuantScales> sc =
                esimd::block_load<uint16_t, kernels::kCsaQuantScales>(d.src_sc + src_row * kernels::kCsaQuantScales);
            esimd::block_store<uint16_t, kernels::kCsaQuantScales>(d.dst_sc + dst_row * kernels::kCsaQuantScales, sc);
          }
        }
      });
}

// External-linkage 0-spill Socket-0 ESIMD gather for SpecPP2-B1 forest tree_x -> K.tree_x (~10 GRFs, 0 spills).
class Pp2ForestGatherXK;

inline void submit_forest_gather_x(sycl::queue &q, sycl::ext::oneapi::bfloat16 *dst,
                                   const sycl::ext::oneapi::bfloat16 *src, int hidden, ForestRowMap64 map, int n) {
  constexpr int kWg = 16;
  constexpr int kWordsPerTid = 32;  // 128 B = 64 bf16 elements per thread
  const int chunks = hidden / (kWg * 64);
  if (chunks < 1 || (hidden % (kWg * 64)) != 0) {
    for (int j = 0; j < n; ++j)
      q.memcpy(dst + static_cast<size_t>(j) * hidden, src + static_cast<size_t>(map.idx[j]) * hidden,
               static_cast<size_t>(hidden) * sizeof(sycl::ext::oneapi::bfloat16));
    return;
  }
  q.parallel_for<Pp2ForestGatherXK>(
      sycl::nd_range<2>({static_cast<size_t>(n), static_cast<size_t>(chunks) * kWg}, {1, kWg}),
      [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
        namespace esimd = sycl::ext::intel::esimd;
        const int j = static_cast<int>(it.get_group(0));
        const int g = static_cast<int>(it.get_group(1));
        const int lid = static_cast<int>(it.get_local_id(1));
        const size_t w_off = (static_cast<size_t>(g) * kWg + static_cast<size_t>(lid)) * kWordsPerTid;
        const size_t row_words = static_cast<size_t>(hidden) / 2u;
        const uint32_t *sp = reinterpret_cast<const uint32_t *>(src) + static_cast<size_t>(map.idx[j]) * row_words + w_off;
        uint32_t *dp = reinterpret_cast<uint32_t *>(dst) + static_cast<size_t>(j) * row_words + w_off;
        const esimd::simd<uint32_t, kWordsPerTid> v = esimd::block_load<uint32_t, kWordsPerTid>(sp);
        esimd::block_store<uint32_t, kWordsPerTid>(dp, v);
      });
}

}  // namespace pp2

namespace {
struct PipelineSplitState {
  pp2::SplitPlan plan{};
  bool planned = false;
  std::optional<pp2::LayoutPlan> layout;  // the A, B, A layout
};

int64_t steady_now_ns() {
  return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

PipelineSplitState &pipeline_split_state() {
  static thread_local PipelineSplitState st{};
  return st;
}

Fabric &check_cards(Fabric &parent) {
  pp2::set_active_split_layer(pp2::split);
  pp2::pending_layout() = {};
  pipeline_split_state() = {};
  if (parent.size() != 2 * pp2::ranks) throw std::invalid_argument("deepseek41 PP2 needs eight cards");
  for (size_t r = 0; r < parent.size(); ++r)
    if (parent.rank_index(r) != r) throw std::invalid_argument("deepseek41 PP2 requires cards 0 through 7 in order");
  return parent;
}

pp2::SplitInput split_input(const l0::Loader &loader, Fabric &parent, const std::string &dir, const Config &cfg,
                            const ModelOptions &options, bool continuous) {
  const auto types = read_layer_types(dir, cfg.layers);
  const bool dspark = !options.dspark_path.empty();
  pp2::SplitInput in;
  card_dense_bytes_by_layer(cfg, pp2::ranks, options.dense_bytes, dspark,
                            in.layer_dense, in.lm_head_bytes, in.dspark_embed_bytes);
  if (dspark) in.dspark_embed_bytes = 0;
  if (util::env_is_one("XEN_DS_ATTN_OWN_ROWS"))
    for (const int l : own_row_layers(cfg)) in.layer_dense[static_cast<size_t>(l)] += static_cast<uint64_t>(own_row_bytes(cfg));
  in.layer_experts = card_expert_bytes_by_layer(cfg, types, pp2::ranks, true, true);
  in.dspark_runtime_bytes = dspark ? pp2::dspark_tp4_vram_bytes(options.slots, continuous, cfg.vocab) : 0;
  in.stage1_extra_bytes =
      options.slots > 1 ? static_cast<uint64_t>(kernels::kStepRows64) * static_cast<uint64_t>(cfg.vocab / pp2::ranks) * sizeof(float) : 0;
  in.slots = options.slots;
  in.context = options.context;
  in.kv_pool_tokens = options.kv_pool_tokens;
  // Step graphs replay at odd layer counts too. A one-slot server keeps the even splits it was measured with.
  in.even_only = options.step_graphs && options.slots == 1;

  uint64_t s0_free = 0, s1_free = 0;
  bool vram_ok = options.hot_bytes_per_card < 0;
  for (int c = 0; vram_ok && c < 2 * pp2::ranks; ++c) {
    const auto v = l0::vram_state(loader.info(parent.rank_index(static_cast<size_t>(c))));
    if (!v.ok) {
      vram_ok = false;
      break;
    }
    const uint64_t free_b = static_cast<uint64_t>(v.free);
    if (c < pp2::ranks) s0_free = c == 0 ? free_b : std::min(s0_free, free_b);
    else s1_free = c == pp2::ranks ? free_b : std::min(s1_free, free_b);
  }
  if (vram_ok) {
    const uint64_t reserve = static_cast<uint64_t>(std::max(0.0, options.reserve_gib) * 1073741824.0) + pp2::kStageFixedOverheadBytes;
    constexpr uint64_t kB1Stage1FreeMin = static_cast<uint64_t>(31.43 * 1073741824.0);
    constexpr uint64_t kB1Stage1ReserveCap = 512ull << 20;
    const uint64_t s1_reserve =
        (options.slots == 1 && s1_free > kB1Stage1FreeMin) ? std::min(reserve, kB1Stage1ReserveCap) : reserve;
    in.stage0_vram_budget = s0_free > reserve ? s0_free - reserve : 1;
    in.stage1_vram_budget = s1_free > s1_reserve ? s1_free - s1_reserve : 1;
  }
  return in;
}

pp2::LayoutSetting layout_setting() { return pp2::parse_layout(util::env_text("XEN_DS41_PP2_LAYERS")); }

ModelOptions encoder_options(const l0::Loader &loader, Fabric &parent, const std::string &dir,
                             ModelOptions options, bool continuous) {
  const Config cfg = Config::parse(model::ModelConfig::load(dir));
  if (const auto setting = layout_setting(); setting.on) {
    // An error here stops the load. The other layout would give the numbers of another test.
    const auto in = split_input(loader, parent, dir, cfg, options, false);
    const auto plan = setting.fixed ? pp2::evaluate_layout(cfg, in, *setting.fixed) : pp2::plan_layout(cfg, in);
    pipeline_split_state().layout = plan;
    pp2::pending_layout() = plan.layout;
  } else if (!options.layers) {
    try {
      const auto plan = pp2::plan_balanced_split(cfg, split_input(loader, parent, dir, cfg, options, continuous));
      pipeline_split_state() = {plan, true};
      pp2::set_active_split_layer(plan.split_layer);
    } catch (...) {
      pipeline_split_state() = {};
      pp2::set_active_split_layer(pp2::split);
    }
  }
  options.dspark_path.clear();
  return options;
}

struct Receiver {
  Head::bf16 *data[pp2::ranks];
  Head::bf16 *res(int r) { return data[r]; }
};

struct PageSpan {
  int32_t src_lat_pp = -1;
  int32_t src_ik_pp = -1;
  int32_t dst_lat_pp = -1;
  int32_t dst_ik_pp = -1;
  int off = 0;
  int run = 0;
};

// row: the slot's row of the host page table (Model::prefix_page_row). nullptr = the fixed layout.
void resolve_page_ids(const kernels::CsaKv &kv, const int32_t *row, CsaKvTierRuntime *tier,
                      int layer, int slot, int lp, int32_t &lat_pp, int32_t &ik_pp) {
  if (tier && tier->enabled()) {
    if (const auto *tsrc = tier->tier().find_source(layer)) {
      lat_pp = tsrc->table.lat_phys_at(slot, lp);
      ik_pp = tsrc->table.ik_phys_at(slot, lp);
      return;
    }
  }
  const int sp = kv.slot_pages > 0 ? kv.slot_pages : (kv.max_rows / kernels::kCsaPage);
  const int32_t pp = row ? row[lp] : static_cast<int32_t>(slot * sp + lp);
  lat_pp = pp;
  ik_pp = pp;
}

struct PageTableSnapshot {
  // Maps (layer, slot, lp) -> (src_lat_pp, src_ik_pp, dst_lat_pp, dst_ik_pp).
  // Pre-resolved on the main thread before overlap/prompt_pipeline starts so concurrent copy/send never touches compute(0).
  struct Entry {
    int layer = -1;
    int slot = -1;
    int lp = -1;
    int32_t src_lat_pp = -1;
    int32_t src_ik_pp = -1;
    int32_t dst_lat_pp = -1;
    int32_t dst_ik_pp = -1;
  };
  std::vector<Entry> entries;

  void add_range(const kernels::CsaKv &src_kv0, const int32_t *src_row, CsaKvTierRuntime *src_tier,
                 const kernels::CsaKv &dst_kv0, const int32_t *dst_row, CsaKvTierRuntime *dst_tier,
                 int layer, int slot, int64_t pos0, int count) {
    if (count <= 0) return;
    const int lp0 = static_cast<int>(pos0 / kernels::kCsaPage);
    const int lp1 = static_cast<int>((pos0 + count - 1) / kernels::kCsaPage);
    for (int lp = lp0; lp <= lp1; ++lp) {
      if (find(layer, slot, lp)) continue;
      Entry e{layer, slot, lp, -1, -1, -1, -1};
      resolve_page_ids(src_kv0, src_row, src_tier, layer, slot, lp, e.src_lat_pp, e.src_ik_pp);
      resolve_page_ids(dst_kv0, dst_row, dst_tier, layer, slot, lp, e.dst_lat_pp, e.dst_ik_pp);
      entries.push_back(e);
    }
  }

  const Entry *find(int layer, int slot, int lp) const {
    for (const Entry &e : entries)
      if (e.layer == layer && e.slot == slot && e.lp == lp) return &e;
    return nullptr;
  }

  void collect_spans(int layer, int slot, int64_t pos0, int count, std::vector<PageSpan> &out) const {
    int done = 0;
    while (done < count) {
      const int64_t r = pos0 + done;
      const int lp = static_cast<int>(r / kernels::kCsaPage);
      const int off = static_cast<int>(r % kernels::kCsaPage);
      const int run = std::min(count - done, kernels::kCsaPage - off);
      const Entry *e = find(layer, slot, lp);
      if (!e) throw std::logic_error("deepseek41 PP2 missing pre-resolved page mapping");
      out.push_back({e->src_lat_pp, e->src_ik_pp, e->dst_lat_pp, e->dst_ik_pp, off, run});
      done += run;
    }
  }
};

void enqueue_kv_spans(sycl::queue &q, const kernels::CsaKv &src_kv, const kernels::CsaKv &dst_kv,
                      const std::vector<PageSpan> &spans, sycl::event &last_ev) {
  namespace k = kernels;
  const size_t lat_row_bytes = k::csa_row_payload_bytes(src_kv.fmt);
  const size_t lat_s_elems = k::csa_row_scale_elems(src_kv.fmt);
  const size_t ik_row_elems = k::kCsaIdxDim;
  for (const PageSpan &ps : spans) {
    const size_t rows = static_cast<size_t>(ps.run);
    if (ps.src_lat_pp >= 0 && ps.dst_lat_pp >= 0) {
      const size_t s_row = static_cast<size_t>(ps.src_lat_pp) * k::kCsaPage + static_cast<size_t>(ps.off);
      const size_t d_row = static_cast<size_t>(ps.dst_lat_pp) * k::kCsaPage + static_cast<size_t>(ps.off);
      if (src_kv.fmt == k::CsaKvFmt::bf16) {
        last_ev = q.memcpy(dst_kv.lat + d_row * k::kCsaLat, src_kv.lat + s_row * k::kCsaLat, rows * lat_row_bytes);
      } else {
        q.memcpy(dst_kv.lat_q + d_row * lat_row_bytes, src_kv.lat_q + s_row * lat_row_bytes, rows * lat_row_bytes);
        last_ev = q.memcpy(dst_kv.lat_s + d_row * lat_s_elems, src_kv.lat_s + s_row * lat_s_elems, rows * lat_s_elems * 2);
      }
    }
    if (ps.src_ik_pp >= 0 && ps.dst_ik_pp >= 0) {
      const size_t s_row = static_cast<size_t>(ps.src_ik_pp) * k::kCsaPage + static_cast<size_t>(ps.off);
      const size_t d_row = static_cast<size_t>(ps.dst_ik_pp) * k::kCsaPage + static_cast<size_t>(ps.off);
      last_ev = q.memcpy(dst_kv.ik + d_row * ik_row_elems, src_kv.ik + s_row * ik_row_elems, rows * ik_row_elems * 2);
    }
  }
}

BatchWindow slice_batch_window(const BatchWindow &win, size_t seg_begin, size_t seg_end,
                               bool coarse_tail, int step_cap) {
  BatchWindow out;
  out.segments.reserve(seg_end - seg_begin);
  int active = 0;
  int64_t pos_need = 0;
  for (size_t si = seg_begin; si < seg_end; ++si) {
    const auto &src_seg = win.segments[si];
    const int local_seg = static_cast<int>(out.segments.size());
    out.segments.push_back({src_seg.slot, src_seg.seg_index, active, src_seg.rows, src_seg.pos0});
    for (int j = 0; j < src_seg.rows; ++j) {
      auto row = win.rows[static_cast<size_t>(src_seg.row_offset + j)];
      row.seg = local_seg;
      out.rows.push_back(row);
    }
    active += src_seg.rows;
    pos_need = std::max(pos_need, src_seg.pos0 + src_seg.rows);
  }
  out.active_rows = active;
  out.bucket_rows = coarse_tail ? coarse_step_bucket(active, step_cap) : active;
  if (out.bucket_rows > out.active_rows) {
    out.rows.resize(static_cast<size_t>(out.bucket_rows), BatchWindowRow{});
  }
  out.pos_need = std::max<int64_t>(pos_need, out.bucket_rows);
  return out;
}
BatchWindow build_carry_window(const pp2::Carry &carry) {
  BatchWindow out;
  out.segments.reserve(carry.mb0_slots.size());
  out.rows.reserve(static_cast<size_t>(carry.mb0_bucket_rows));
  int active = 0;
  int64_t pos_need = 0;
  for (size_t si = 0; si < carry.mb0_slots.size(); ++si) {
    const int slot = carry.mb0_slots[si];
    const int rows = carry.mb0_rows[si];
    const int64_t pos0 = carry.starts[si];
    out.segments.push_back({slot, static_cast<int>(si), active, rows, pos0});
    for (int j = 0; j < rows; ++j) {
      out.rows.push_back({slot, pos0 + j, carry.tokens[static_cast<size_t>(active + j)], static_cast<int>(si), j});
    }
    active += rows;
    pos_need = std::max(pos_need, pos0 + rows);
  }
  out.active_rows = active;
  out.bucket_rows = carry.mb0_bucket_rows;
  if (out.bucket_rows > out.active_rows) {
    out.rows.resize(static_cast<size_t>(out.bucket_rows), BatchWindowRow{});
  }
  out.pos_need = std::max<int64_t>(pos_need, out.bucket_rows);
  return out;
}

// The rows of one chunk of a prompt of n tokens (pipeline_groups). cold: an expert of a stage is on the CPU pool.
int prompt_chunk_rows(int n, int group_rows, int step_cap, bool cold) {
  return cold ? pp2_cold_prompt_microbatch(n, group_rows, step_cap) : pp2_prompt_microbatch(n, group_rows, step_cap);
}

}  // namespace

struct pp2::Handoff::Link {
  struct SelBuf {
    int32_t *ids = nullptr;
    int32_t *n = nullptr;
    int32_t *blocks = nullptr;
    int32_t *nblocks = nullptr;
  };

  // Persistent single-thread worker for low-latency async Stage 0 execution in 2-phase PP2 decode.
  struct Stage0Worker {
    std::mutex mu;
    std::condition_variable cv;
    std::thread th;
    std::function<void()> task;
    std::exception_ptr err;
    bool started = false;
    bool busy = false;
    bool stopping = false;

    void ensure_started() {
      if (started) return;
      started = true;
      th = std::thread([this] {
        for (;;) {
          std::function<void()> fn;
          {
            std::unique_lock<std::mutex> lk(mu);
            cv.wait(lk, [this] { return stopping || busy; });
            if (stopping && !busy) return;
            fn = std::move(task);
          }
          std::exception_ptr ep;
          try {
            if (fn) fn();
          } catch (...) {
            ep = std::current_exception();
          }
          {
            std::lock_guard<std::mutex> lk(mu);
            err = ep;
            busy = false;
          }
          cv.notify_all();
        }
      });
    }

    void start(std::function<void()> fn) {
      std::unique_lock<std::mutex> lk(mu);
      if (busy) throw std::logic_error("deepseek41 PP2 Stage 0 worker already busy");
      ensure_started();
      task = std::move(fn);
      err = nullptr;
      busy = true;
      lk.unlock();
      cv.notify_one();
    }

    void join() {
      std::unique_lock<std::mutex> lk(mu);
      if (!started) return;
      cv.wait(lk, [this] { return !busy; });
      std::exception_ptr ep = std::exchange(err, nullptr);
      lk.unlock();
      if (ep) std::rethrow_exception(ep);
    }

    void join_nothrow() noexcept {
      std::unique_lock<std::mutex> lk(mu);
      if (!started) return;
      cv.wait(lk, [this] { return !busy; });
      err = nullptr;
    }

    void stop() noexcept {
      {
        std::lock_guard<std::mutex> lk(mu);
        if (!started) return;
        stopping = true;
      }
      cv.notify_all();
      if (th.joinable()) th.join();
      started = false;
      stopping = false;
      busy = false;
      err = nullptr;
    }

    ~Stage0Worker() { stop(); }
  };

  struct TwoPhaseStage {
    int lane = 0;
    int seg_rows = 1;
    int rows = 0;
    bool deferred_copy = false;
    bool recorded = false;
    double ms = 0;  // the step's wall time (XEN_DEPTH_TRACE=1), read after the join
    std::vector<int> slots;
    std::vector<int32_t> tokens;
    BatchWindow window;                    // TwoPhaseCmd::window, empty without one
    std::vector<BatchWindowSegment> segs;  // each slot's rows, with or without a window
    Receiver dst_lane{};
    PageTableSnapshot kv_pages;
  };

  struct ForestGraphKey {
    int lane = 0;
    int rows = 0;
    int seg_rows = 0;
    int64_t bound = 0;
    int pair = 0;
    int moe = 0;
    bool operator==(const ForestGraphKey &) const = default;
  };

  struct ForestGraphEntry {
    ForestGraphKey key{};
    std::vector<sycl::ext::oneapi::experimental::command_graph<sycl::ext::oneapi::experimental::graph_state::executable>>
        exec;
    bool eager = false;
  };

  struct ForestScratch {
    bool ready = false;
    bool failed = false;
    int num_layers = 0;
    kernels::CsaKvFmt fmt = kernels::CsaKvFmt::bf16;
    std::array<std::vector<void *>, ranks> step_lat;
    std::array<std::vector<void *>, ranks> step_sc;
    std::array<std::vector<Head::bf16 *>, ranks> tree_x;
    std::array<pp2::ForestStepLayerDesc *, ranks> gather_descs{};
    std::vector<ForestGraphEntry> graphs;
  };

  Fabric &first;
  Fabric &second;
  Head &head;
  std::vector<sycl::queue> queues;
  int split_layer = pp2::split;
  pp2::CrossStageCsa cross;
  int idx_topk = 0;
  int cand_blocks = 0;
  std::array<std::array<std::vector<SelBuf>, ranks>, 2> src_lane_sel;
  std::array<std::array<std::vector<SelBuf>, ranks>, 2> lane_sel;
  int group_sel_rows = 0;
  std::array<std::vector<SelBuf>, ranks> next_group_sel;
  std::vector<void *> first_allocs;
  std::vector<void *> second_allocs;
  // 64-byte-isolated HostUncached device-flag sync buffers (Socket 0 source ring -> Socket 1 done lines).
  uint32_t *flag_src = nullptr;
  uint32_t *flag_done = nullptr;
  std::array<std::array<uint32_t, ranks>, 2> flag_seq{};
  std::array<std::array<uint32_t, ranks>, 2> inflight_seq{};
  Stage0Worker worker;
  TwoPhaseStage tp_stage;
  ForestScratch forest_sc;

  void *alloc_stage0(int r, size_t bytes) {
    void *p = first.alloc(static_cast<size_t>(r), std::max<size_t>(bytes, 64));
    first_allocs.push_back(p);
    return p;
  }

  void *alloc_stage1(int r, size_t bytes) {
    void *p = second.alloc(static_cast<size_t>(r), std::max<size_t>(bytes, 64));
    second_allocs.push_back(p);
    return p;
  }

  explicit Link(Fabric &first_fab, Fabric &second_fab, Head &sender, const Config &cfg, int split_l, pp2::CrossStageCsa crossed)
      : first(first_fab), second(second_fab), head(sender), split_layer(split_l),
        cross(std::move(crossed)), idx_topk(cfg.idx_topk), cand_blocks(cfg.cand_blocks) {
    for (int r = 0; r < ranks; ++r) {
      const auto family = l0::query_queue_families(first_fab.ze_device(r));
      if (family.copy < 0 || family.copy == family.compute)
        throw std::runtime_error("deepseek41 PP2 requires a dedicated copy engine");
      // Import an asynchronous copy-only list in the sender's card context.
      // A default SYCL queue can route device-to-device copies to compute.
      ze_command_queue_desc_t desc{};
      desc.stype = ZE_STRUCTURE_TYPE_COMMAND_QUEUE_DESC;
      desc.ordinal = family.copy;
      desc.flags = ZE_COMMAND_QUEUE_FLAG_IN_ORDER;
      desc.mode = ZE_COMMAND_QUEUE_MODE_ASYNCHRONOUS;
      ze_command_list_handle_t list{};
      l0::check(zeCommandListCreateImmediate(first_fab.ze_context(), first_fab.ze_device(r), &desc, &list),
                "PP2 copy engine");
      queues.push_back(sycl::make_queue<sycl::backend::ext_oneapi_level_zero>(
          {list, first_fab.device(r), sycl::ext::oneapi::level_zero::ownership::transfer, Fabric::queue_props(false)},
          first_fab.card_context(r)));
    }
    flag_src = static_cast<uint32_t *>(first.alloc_host(0, 4096, l0::MemKind::HostUncached));
    flag_done = static_cast<uint32_t *>(second.alloc_host(0, 4096, l0::MemKind::HostUncached));
    std::memset(flag_src, 0, 4096);
    std::memset(flag_done, 0, 4096);
    std::atomic_thread_fence(std::memory_order_seq_cst);
    if (!cross.sel_sources.empty()) {
      const size_t R = static_cast<size_t>(kernels::kStepRows64);
      for (int lane = 0; lane < 2; ++lane) {
        for (int r = 0; r < ranks; ++r) {
          lane_sel[lane][r].resize(cross.sel_sources.size());
          for (size_t si = 0; si < cross.sel_sources.size(); ++si) {
            SelBuf &sb = lane_sel[lane][r][si];
            sb.ids = static_cast<int32_t *>(alloc_stage1(r, R * static_cast<size_t>(idx_topk) * sizeof(int32_t)));
            sb.n = static_cast<int32_t *>(alloc_stage1(r, R * sizeof(int32_t)));
            if (cross.sel_sources[si] == cross.cand_src) {
              sb.blocks = static_cast<int32_t *>(alloc_stage1(r, R * static_cast<size_t>(cand_blocks) * sizeof(int32_t)));
              sb.nblocks = static_cast<int32_t *>(alloc_stage1(r, R * sizeof(int32_t)));
            }
          }
        }
      }
    }
  }

  // Lane 0 is the sender's own buffers.
  template <class Cards>
  void init_src_sel_of(const Cards &cards) {
    if (cross.sel_sources.empty()) return;
    std::array<std::vector<SelBuf>, ranks> lane0;
    for (size_t r = 0; r < lane0.size(); ++r)
      for (const int l : cross.sel_sources) {
        const auto &orig = cards[r]->sel[static_cast<size_t>(l)];
        lane0[r].push_back({orig.ids, orig.n, orig.blocks, orig.nblocks});
      }
    init_src_sel(lane0);
  }

  // Double-buffer Stage 0 crossed CSA selections across lanes 0 and 1 (640 KB/card on Socket 0)
  // so Copy Engine reading lane L never blocks Stage 0 writing lane L^1 under split > 20.
  void init_src_sel(const std::array<std::vector<SelBuf>, ranks> &lane0) {
    if (cross.sel_sources.empty()) return;
    const size_t R = static_cast<size_t>(kernels::kStepRows64);
    for (int r = 0; r < ranks; ++r) {
      src_lane_sel[0][r] = lane0[static_cast<size_t>(r)];
      src_lane_sel[1][r].resize(cross.sel_sources.size());
      for (size_t si = 0; si < cross.sel_sources.size(); ++si) {
        const int l = cross.sel_sources[si];
        SelBuf &sb1 = src_lane_sel[1][r][si];
        sb1.ids = static_cast<int32_t *>(alloc_stage0(r, R * static_cast<size_t>(idx_topk) * sizeof(int32_t)));
        sb1.n = static_cast<int32_t *>(alloc_stage0(r, R * sizeof(int32_t)));
        if (l == cross.cand_src) {
          sb1.blocks = static_cast<int32_t *>(alloc_stage0(r, R * static_cast<size_t>(cand_blocks) * sizeof(int32_t)));
          sb1.nblocks = static_cast<int32_t *>(alloc_stage0(r, R * sizeof(int32_t)));
        }
      }
    }
  }

  uint32_t enqueue_flag_signal(int lane, int r, sycl::event dep_ev) {
    const int ln = lane & 1;
    const uint32_t s = ++flag_seq[ln][static_cast<size_t>(r)];
    inflight_seq[ln][static_cast<size_t>(r)] = s;
    uint32_t *src_p = flag_src + pp2::flag_src_word_offset(ln, r, s);
    uint32_t *dst_p = flag_done + pp2::flag_done_word_offset(ln, r);
    __atomic_store_n(src_p, s, __ATOMIC_RELEASE);
    queues[static_cast<size_t>(r)].memcpy(dst_p, src_p, sizeof(uint32_t), dep_ev);
    return s;
  }

  void arm_device_flag_handoff(pp2::Handoff &h, int lane, std::array<uint32_t, ranks> seqs,
                               std::array<uint32_t *, ranks> err_words) {
    const int ln = lane & 1;
    h.set_pending(
        [this, ln, seqs, err_words] {
          const uint64_t wait_cycles = kernels::step_wait_ticks();
          for (int r = 0; r < ranks; ++r) {
            const uint32_t *line = flag_done + pp2::flag_done_word_offset(ln, r);
            pp2::submit_handoff_flag_wait(second.compute(static_cast<size_t>(r)), line,
                                          seqs[static_cast<size_t>(r)], wait_cycles,
                                          err_words[static_cast<size_t>(r)]);
          }
        },
        [this, ln] { wait_host_lane(ln); });
  }

  void wait_host_lane(int lane) {
    const int ln = lane & 1;
    for (int r = 0; r < ranks; ++r) {
      const uint32_t want = inflight_seq[ln][static_cast<size_t>(r)];
      if (want == 0) continue;
      const uint32_t *p = flag_done + pp2::flag_done_word_offset(ln, r);
      const uint32_t got = __atomic_load_n(p, __ATOMIC_ACQUIRE);
      if (!pp2::flag_ready(got, want)) queues[static_cast<size_t>(r)].wait_and_throw();
    }
  }

  ~Link() {
    worker.stop();
    for (auto &q : queues) q.wait();
    forest_sc.graphs.clear();
    if (flag_done) second.release(flag_done);
    if (flag_src) first.release(flag_src);
    for (void *p : first_allocs) first.release(p);
    for (void *p : second_allocs) second.release(p);
  }

  void ensure_group_sel(int rows) {
    if (cross.sel_sources.empty() || rows <= group_sel_rows) return;
    const size_t R = static_cast<size_t>(rows);
    for (int r = 0; r < ranks; ++r) {
      next_group_sel[r].resize(cross.sel_sources.size());
      for (size_t si = 0; si < cross.sel_sources.size(); ++si) {
        SelBuf &sb = next_group_sel[r][si];
        sb.ids = static_cast<int32_t *>(alloc_stage1(r, R * static_cast<size_t>(idx_topk) * sizeof(int32_t)));
        sb.n = static_cast<int32_t *>(alloc_stage1(r, R * sizeof(int32_t)));
        if (cross.sel_sources[si] == cross.cand_src) {
          sb.blocks = static_cast<int32_t *>(alloc_stage1(r, R * static_cast<size_t>(cand_blocks) * sizeof(int32_t)));
          sb.nblocks = static_cast<int32_t *>(alloc_stage1(r, R * sizeof(int32_t)));
        }
      }
    }
    group_sel_rows = rows;
  }

  void copy_sel_to_buf(sycl::queue &q, const kernels::CsaSel &src, const SelBuf &dst,
                       int layer, int rows, sycl::event &last_ev) const {
    const size_t r = static_cast<size_t>(rows);
    q.memcpy(dst.ids, src.ids, r * static_cast<size_t>(idx_topk) * sizeof(int32_t));
    last_ev = q.memcpy(dst.n, src.n, r * sizeof(int32_t));
    if (layer == cross.cand_src) {
      q.memcpy(dst.blocks, src.blocks, r * static_cast<size_t>(cand_blocks) * sizeof(int32_t));
      last_ev = q.memcpy(dst.nblocks, src.nblocks, r * sizeof(int32_t));
    }
  }

  void copy_sel_buf_to_buf(sycl::queue &q, const SelBuf &src, const SelBuf &dst,
                           int layer, int rows, sycl::event &last_ev) const {
    const size_t r = static_cast<size_t>(rows);
    q.memcpy(dst.ids, src.ids, r * static_cast<size_t>(idx_topk) * sizeof(int32_t));
    last_ev = q.memcpy(dst.n, src.n, r * sizeof(int32_t));
    if (layer == cross.cand_src) {
      q.memcpy(dst.blocks, src.blocks, r * static_cast<size_t>(cand_blocks) * sizeof(int32_t));
      last_ev = q.memcpy(dst.nblocks, src.nblocks, r * sizeof(int32_t));
    }
  }

  void copy_sel_row_to_row0(sycl::queue &q, const SelBuf &src, const SelBuf &dst,
                            int layer, int src_row, sycl::event &last_ev) const {
    const size_t sr = static_cast<size_t>(src_row);
    q.memcpy(dst.ids, src.ids + sr * static_cast<size_t>(idx_topk), static_cast<size_t>(idx_topk) * sizeof(int32_t));
    last_ev = q.memcpy(dst.n, src.n + sr, sizeof(int32_t));
    if (layer == cross.cand_src) {
      q.memcpy(dst.blocks, src.blocks + sr * static_cast<size_t>(cand_blocks),
               static_cast<size_t>(cand_blocks) * sizeof(int32_t));
      last_ev = q.memcpy(dst.nblocks, src.nblocks + sr, sizeof(int32_t));
    }
  }

  sycl::queue &queue(int r) { return queues[r]; }
  Head::bf16 *res(int r) { return head.res(r); }
};

Model::Pipeline::Pipeline(const l0::Loader &loader, Fabric &parent, const std::string &dir, ModelOptions options)
    : first(check_cards(parent), 0, pp2::ranks), second(parent, pp2::ranks, pp2::ranks),
      encoder(loader, first, dir,
              encoder_options(loader, parent, dir, options, util::env_unless_zero("XEN_DS41_PP2_CONTINUOUS")), true),
      continuous(util::env_unless_zero("XEN_DS41_PP2_CONTINUOUS")) {
  pp2::set_active_split_layer(pp2::split);
  pp2::pending_layout() = {};
  const auto planned = std::exchange(pipeline_split_state(), {});
  constexpr double kGiB = 1073741824.0;
  if (planned.layout) {
    const auto &p = *planned.layout;
    layout = p.layout;
    std::fprintf(stderr,
                 "deepseek41 PP2 layout A, B, A: cards 4-7 layers 0-%d and %d-%d, cards 0-3 layers %d-%d; prompt time %.1f/%.1f %%; "
                 "per card A %.2f GiB (over by %.2f), B %.2f GiB (over by %.2f)%s\n",
                 layout.first - 1, layout.end, pp2::layers - 1, layout.first, layout.end - 1, 100 * p.share_a, 100 * (1 - p.share_a),
                 static_cast<double>(p.a.total_bytes) / kGiB, static_cast<double>(p.a.overflow_bytes) / kGiB,
                 static_cast<double>(p.b.total_bytes) / kGiB, static_cast<double>(p.b.overflow_bytes) / kGiB,
                 continuous ? "; XEN_DS41_PP2_CONTINUOUS is not used" : "");
    continuous = false;
  } else {
    const int split_layer = encoder.cfg_.layer_end();
    handoff[0].link = handoff[1].link = std::make_shared<pp2::Handoff::Link>(
        first, second, *encoder.head_, encoder.cfg_, split_layer, pp2::cross_stage_csa(encoder.cfg_, split_layer));
    handoff[0].link->init_src_sel_of(encoder.cards_);
  }
  const int actual_split = handoff[0].split_layer();
  if (planned.planned) {
    std::fprintf(stderr,
                 "deepseek41 PP2 split plan: split=%d (active=%d, %s), stage0=%.2f GiB (ov %.2f), stage1=%.2f GiB (ov %.2f), cross_kv=%zu\n",
                 planned.plan.split_layer, actual_split, actual_split == planned.plan.split_layer ? "applied" : "default20",
                 static_cast<double>(planned.plan.stage0.total_bytes) / kGiB,
                 static_cast<double>(planned.plan.stage0.overflow_bytes) / kGiB,
                 static_cast<double>(planned.plan.stage1.total_bytes) / kGiB,
                 static_cast<double>(planned.plan.stage1.overflow_bytes) / kGiB,
                 handoff[0].link->cross.kv_sources.size());
  }
  const auto &stats = encoder.load_stats();
  std::fprintf(stderr, "deepseek41 PP2: cards 0-3 layers %d-%d, per card dense %llu hot %lld per slot %llu bytes, %lld cold experts, expert exchange %s\n",
               encoder.cfg_.first_layer, encoder.cfg_.layer_end() - 1,
               static_cast<unsigned long long>(stats.dense_bytes[0]), static_cast<long long>(stats.hot_bytes[0]),
               static_cast<unsigned long long>(stats.slot_bytes), static_cast<long long>(stats.cold_experts), stats.exchange.c_str());
}

void Model::Pipeline::link_groups(Model &a) {
  const Model &b = encoder;
  front[0].link = front[1].link = std::make_shared<pp2::Handoff::Link>(second, first, *a.head_, a.cfg_, pp2::split,
                                                                      pp2::cross_csa(a.cfg_, b.cfg_));
  handoff[0].link = handoff[1].link = std::make_shared<pp2::Handoff::Link>(first, second, *encoder.head_, b.cfg_, pp2::split,
                                                                          pp2::cross_csa(b.cfg_, a.cfg_));
  front[0].link->init_src_sel_of(a.cards_);
  handoff[0].link->init_src_sel_of(b.cards_);
}

void Model::Turn::swap() {
  if (m.part_ == Span::front) {
    std::swap(m.pos_, m.front_pos_);
    std::swap(m.graph_, m.front_graph_);
  } else if (m.group_) {
    for (int c = 0; c < m.nc_; ++c) {
      auto &p = m.group_->card[c];
      std::swap(p.res, p.back_res);
      std::swap(p.mix, p.back_mix);
    }
  }
}

EngramTable *Model::step_table() const {
  for (const int l : sets_->eng.layers)
    if (cfg_.owns_engram(l)) return table_.get();
  return nullptr;
}

void pp2::Handoff::drain() {
  if (link) {
    link->worker.join_nothrow();
    link->tp_stage.deferred_copy = false;
    for (auto &q : link->queues) q.wait();
  }
  pending_ = {};
  discard_ = {};
}

int pp2::Handoff::split_layer() const {
  return link ? link->split_layer : pp2::split;
}

void pp2::Handoff::copy_kv_runs(const std::array<std::vector<KvCopyRun>, ranks> &runs) {
  if (!link) return;
  std::array<sycl::event, ranks> done{};
  std::array<bool, ranks> any{};
  for (int r = 0; r < ranks; ++r) {
    auto &q = link->queue(r);
    for (const KvCopyRun &run : runs[static_cast<size_t>(r)]) {
      if (run.lat_bytes > 0) {
        done[static_cast<size_t>(r)] = q.memcpy(run.dst_lat, run.src_lat, run.lat_bytes);
        any[static_cast<size_t>(r)] = true;
      }
      if (run.sc_bytes > 0) {
        done[static_cast<size_t>(r)] = q.memcpy(run.dst_sc, run.src_sc, run.sc_bytes);
        any[static_cast<size_t>(r)] = true;
      }
      if (run.ik_bytes > 0) {
        done[static_cast<size_t>(r)] = q.memcpy(run.dst_ik, run.src_ik, run.ik_bytes);
        any[static_cast<size_t>(r)] = true;
      }
    }
  }
  for (int r = 0; r < ranks; ++r)
    if (any[static_cast<size_t>(r)]) done[static_cast<size_t>(r)].wait_and_throw();
}

void Model::preview_verify(int depth, float cutoff, std::vector<int> lengths, int width) {
  if (pp2::TwoPhaseCmd *cmd = std::exchange(pp2::two_phase_cmd_slot(), nullptr)) {
    cmd->handled = true;
    if (cmd->op == pp2::TwoPhaseOp::Query) {
      cmd->supported = (pp_ != nullptr && pp_->continuous && slots_ >= 4 && !opt_.host_attention && opt_.dump_dir.empty());
      cmd->step_cap = step_cap_;
      if (pp_ && pp_->handoff[0].link) {
        cmd->stage0_ms = pp_->handoff[0].link->tp_stage.ms;
        cmd->split = pp_->handoff[0].split_layer();
      }
      // Not with the KV tier: both stages would prepare its writes at the same time, for two slots.
      const auto tiered = [](const Model &m) { return m.kv_tier_ && m.kv_tier_->enabled(); };
      if (pp_ && group_rows_ && pp_->encoder.group_rows_ && opt_.dump_dir.empty() && !tiered(*this) && !tiered(pp_->encoder))
        cmd->prompt_rows = prompt_chunk_rows(1, std::min(group_rows_, pp_->encoder.group_rows_), step_cap_,
                                             cpu_on_ || pp_->encoder.cpu_on_);
      return;
    }
    if (!pp_) throw std::logic_error("deepseek41 PP2 2-phase command on non-PP2 model");
    auto &input = pp_->encoder;
    if (cmd->op == pp2::TwoPhaseOp::PromptMany) {
      const int chunk = prompt_chunk_rows(1, std::min(group_rows_, input.group_rows_), step_cap_, cpu_on_ || input.cpu_on_);
      uint32_t seen = 0;
      for (const auto &p : cmd->prompts) {
        if (p.slot < 0 || p.slot >= slots_ || (seen >> p.slot & 1u) || !p.tokens || p.n < 1 || p.n > chunk ||
            pos_[p.slot] + p.n > cap_ || input.pos_[p.slot] != pos_[p.slot])
          throw std::invalid_argument("deepseek41 PP2 prompts: invalid slot, length or position");
        seen |= 1u << p.slot;
      }
      if (cmd->prompts.empty()) return;
      // As in prompt(). Its PromptScope is not needed: run_group finds the same end for a prompt of one chunk.
      in_prompt_ = true;
      struct InPrompt {
        bool &on;
        ~InPrompt() { on = false; }
      } in_prompt{in_prompt_};
      if (experts_) experts_->scan(true);
      pp2::two_phase_cmd_slot() = cmd;  // pipeline_groups takes the prompts from it
      if (aba_) aba_groups(nullptr, 0, false, {}, 0);
      else pipeline_groups(nullptr, 0, false, {}, 0);
      return;
    }
    auto &link = *pp_->handoff[0].link;
    const bool has_cross = !link.cross.empty();
    const std::array<uint32_t *, pp2::ranks> err_words = [&]() {
      std::array<uint32_t *, pp2::ranks> ew{};
      for (int r = 0; r < pp2::ranks; ++r) ew[static_cast<size_t>(r)] = cards_[static_cast<size_t>(r)]->err;
      return ew;
    }();
    auto bind_src_sel_fn = [](Model *enc, pp2::Handoff::Link *lk, int lane) {
      if (lk->cross.sel_sources.empty() || lk->src_lane_sel[0][0].empty()) return;
      const int ln = lane & 1;
      for (int r = 0; r < pp2::ranks; ++r) {
        for (size_t si = 0; si < lk->cross.sel_sources.size(); ++si) {
          const int l = lk->cross.sel_sources[si];
          auto &sel = enc->cards_[static_cast<size_t>(r)]->sel[static_cast<size_t>(l)];
          const auto &sb = lk->src_lane_sel[ln][r][si];
          sel.ids = sb.ids;
          sel.n = sb.n;
          if (l == lk->cross.cand_src) {
            sel.blocks = sb.blocks;
            sel.nblocks = sb.nblocks;
          }
        }
      }
    };
    auto bind_dst_sel = [&](int lane) {
      if (link.cross.sel_sources.empty()) return;
      const int ln = lane & 1;
      for (int c = 0; c < nc_; ++c) {
        for (size_t si = 0; si < link.cross.sel_sources.size(); ++si) {
          const int l = link.cross.sel_sources[si];
          auto &dst_sel = cards_[static_cast<size_t>(c)]->sel[static_cast<size_t>(l)];
          const auto &sb = link.lane_sel[ln][c][si];
          dst_sel.ids = sb.ids;
          dst_sel.n = sb.n;
          if (l == link.cross.cand_src) {
            dst_sel.blocks = sb.blocks;
            dst_sel.nblocks = sb.nblocks;
          }
        }
      }
    };
    auto enqueue_tp_transfer_fn = [](Model *self, Model *enc, pp2::Handoff::Link *lk, bool cross_on,
                                     std::array<uint32_t *, pp2::ranks> ew,
                                     const pp2::Handoff::Link::TwoPhaseStage &st) {
      const int ln = st.lane & 1;
      enc->head_->lane = ln;
      auto &handoff = self->pp_->handoff[ln];
      std::vector<std::vector<PageSpan>> kv_spans;
      if (cross_on && !lk->cross.kv_sources.empty()) {
        kv_spans.resize(lk->cross.kv_sources.size());
        for (size_t ki = 0; ki < lk->cross.kv_sources.size(); ++ki) {
          const int l = lk->cross.kv_sources[ki];
          for (const auto &seg : st.segs) st.kv_pages.collect_spans(l, seg.slot, seg.pos0, seg.rows, kv_spans[ki]);
        }
      }
      std::array<uint32_t, pp2::ranks> seqs{};
      for (int r = 0; r < pp2::ranks; ++r) {
        auto &q = lk->queue(r);
        sycl::event ev = q.memcpy(st.dst_lane.data[r], lk->res(r), pp2::bytes(st.rows, self->cfg_.hidden));
        if (cross_on) {
          for (size_t ki = 0; ki < lk->cross.kv_sources.size(); ++ki) {
            const int l = lk->cross.kv_sources[ki];
            enqueue_kv_spans(q, enc->cards_[static_cast<size_t>(r)]->kv[static_cast<size_t>(l)],
                             self->cards_[static_cast<size_t>(r)]->kv[static_cast<size_t>(l)], kv_spans[ki], ev);
          }
          for (size_t si = 0; si < lk->cross.sel_sources.size(); ++si) {
            const int l = lk->cross.sel_sources[si];
            lk->copy_sel_buf_to_buf(q, lk->src_lane_sel[ln][r][si], lk->lane_sel[ln][r][si], l, st.rows, ev);
          }
        }
        seqs[static_cast<size_t>(r)] = lk->enqueue_flag_signal(ln, r, ev);
      }
      lk->arm_device_flag_handoff(handoff, ln, seqs, ew);
    };

    const auto check_window = [&](const BatchWindow &win) {
      bool ok = win.valid(slots_, cap_) && !win.empty() && win.bucket_rows <= step_cap_;
      for (const auto &seg : win.segments) ok = ok && seg.pos0 == pos_[seg.slot];
      for (const auto &row : win.rows) ok = ok && row.token >= 0 && row.token < cfg_.vocab;
      if (!ok) throw std::invalid_argument("deepseek41 PP2 2-phase invalid window");
    };
    if (cmd->op == pp2::TwoPhaseOp::Stage0Start) {
      const int ln = cmd->lane & 1;
      if (cmd->window) {
        check_window(*cmd->window);
      } else {
        if (cmd->count < 1 || cmd->seg_rows < 1 || cmd->rows != cmd->count * cmd->seg_rows || cmd->rows > step_cap_ ||
            !cmd->slots || !cmd->tokens)
          throw std::invalid_argument("deepseek41 PP2 2-phase Stage0Start invalid shape");
        for (int i = 0; i < cmd->rows; ++i)
          if (cmd->tokens[i] < 0 || cmd->tokens[i] >= cfg_.vocab)
            throw std::invalid_argument("deepseek41 PP2 token outside the vocabulary");
      }
      pp_->carry.clear_prediction();
      pp_->preview = {};
      link.wait_host_lane(ln);
      pp_->handoff[ln].discard_if_pending();
      Receiver dst_lane{};
      const int saved_lane = head_->lane;
      head_->lane = ln;
      for (int c = 0; c < nc_; ++c) dst_lane.data[c] = head_->res(c);
      head_->lane = saved_lane;
      auto &st = link.tp_stage;
      st.lane = ln;
      st.deferred_copy = false;
      st.recorded = false;
      st.segs.clear();
      if (cmd->window) {
        st.window = *cmd->window;
        st.rows = st.window.bucket_rows;
        st.segs = st.window.segments;
      } else {
        st.window = {};
        st.seg_rows = cmd->seg_rows;
        st.rows = cmd->rows;
        st.slots.assign(cmd->slots, cmd->slots + cmd->count);
        st.tokens.assign(cmd->tokens, cmd->tokens + cmd->rows);
        for (int i = 0; i < cmd->count; ++i) {
          const int s = cmd->slots[i];
          if (s < 0 || s >= slots_) throw std::invalid_argument("deepseek41 PP2 2-phase slot out of range");
          st.segs.push_back({s, i, i * st.seg_rows, st.seg_rows, pos_[s]});
        }
      }
      st.dst_lane = dst_lane;
      st.kv_pages.entries.clear();
      for (const auto &seg : st.segs)
        if (input.pos_[seg.slot] != pos_[seg.slot]) throw std::logic_error("deepseek41 PP2 2-phase stage position mismatch");
      if (has_cross) {
        for (const auto &seg : st.segs) {
          input.kv_tier_prepare_write(seg.slot, seg.pos0, seg.rows);
          kv_tier_prepare_write(seg.slot, seg.pos0, seg.rows);
        }
        for (const int l : link.cross.kv_sources) {
          const auto &src_kv0 = input.cards_[0]->kv[static_cast<size_t>(l)];
          const auto &dst_kv0 = cards_[0]->kv[static_cast<size_t>(l)];
          if (!dst_kv0.ik || (!dst_kv0.lat && !dst_kv0.lat_q))
            throw std::logic_error("deepseek41 PP2 Stage 1 missing crossed CSA KV cache for layer " + std::to_string(l));
          for (const auto &seg : st.segs)
            st.kv_pages.add_range(src_kv0, input.prefix_page_row(l, seg.slot), input.kv_tier_.get(),
                                  dst_kv0, prefix_page_row(l, seg.slot), kv_tier_.get(), l, seg.slot, seg.pos0, seg.rows);
        }
      }
      const bool defer_copy = cmd->defer_dst0_copy && (ln == 0);
      Model *self = this;
      Model *enc = &input;
      pp2::Handoff::Link *lk = &link;
      // Capture strictly by value (pointers/PODs outliving worker) so async execution holds zero stack refs.
      auto run_s0 = [self, enc, lk, has_cross, ln, defer_copy, err_words, bind_src_sel_fn, enqueue_tp_transfer_fn]() {
        static const bool timed = util::env_starts_with_one("XEN_DEPTH_TRACE");
        const auto t0 = timed ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        auto &st_ref = lk->tp_stage;
        enc->head_->lane = ln;
        bind_src_sel_fn(enc, lk, ln);
        enc->in_prompt_ = false;
        enc->recorded_ = false;
        if (!st_ref.window.empty()) enc->run_window(st_ref.window, true);
        else enc->run_step(st_ref.tokens.data(), st_ref.rows, st_ref.slots.data(), st_ref.seg_rows);
        st_ref.recorded = enc->recorded_;
        if (defer_copy) {
          st_ref.deferred_copy = true;
        } else {
          enqueue_tp_transfer_fn(self, enc, lk, has_cross, err_words, st_ref);
        }
        if (timed) st_ref.ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
      };
      if (cmd->async) {
        link.worker.start(std::move(run_s0));
      } else {
        run_s0();
        recorded_ |= st.recorded;
      }
      return;
    }

    if (cmd->op == pp2::TwoPhaseOp::Stage1Finish) {
      const int ln = cmd->lane & 1;
      if (cmd->window) check_window(*cmd->window);
      else if (cmd->count < 1 || cmd->seg_rows < 1 || cmd->rows != cmd->count * cmd->seg_rows || cmd->rows > step_cap_ ||
               !cmd->slots || !cmd->tokens)
        throw std::invalid_argument("deepseek41 PP2 2-phase Stage1Finish invalid shape");
      pp_->prefix.clear();
      head_->lane = ln;
      pp_->handoff[ln].consume();
      bind_dst_sel(ln);
      if (cmd->window) run_window(*cmd->window, true);
      else run_step(cmd->tokens, cmd->rows, cmd->slots, cmd->seg_rows, true);
      return;
    }

    if (cmd->op == pp2::TwoPhaseOp::Stage0Join) {
      link.worker.join();
      recorded_ |= link.tp_stage.recorded;
      if (link.tp_stage.deferred_copy) {
        link.tp_stage.deferred_copy = false;
        enqueue_tp_transfer_fn(this, &input, &link, has_cross, err_words, link.tp_stage);
      }
      return;
    }

    if (cmd->op == pp2::TwoPhaseOp::Drain) {
      link.worker.join_nothrow();
      link.tp_stage.deferred_copy = false;
      for (auto &h : pp_->handoff) h.discard_if_pending();
      bind_src_sel_fn(&input, &link, 0);
      drain();
      return;
    }
    return;
  }
  if (pp_ && pp_->continuous) pp_->preview = {depth, cutoff, std::move(lengths), width};
}

// ---- The A, B, A layout (pp2::Layout) -----------------------------------------------------------------------------------
// This model is group A. Each piece (a microbatch of a step, a chunk of a prompt) goes through three stages: group A's
// first part, group B, group A's second part. Two links carry the residual rows, the crossed KV rows and the crossed
// selections. Each group keeps the attention cache of its own layers, and a copy of the crossed compressed rows.

// Binds the crossed selection buffers of a lane to the model's per-layer pointers. A recorded graph holds its pointers,
// and its key holds the lane, so the buffers must depend on the lane only.
template <class Cards, class Bufs>
static void bind_crossed_sel(const pp2::CrossStageCsa &cross, Cards &cards, const Bufs &lane_bufs) {
  for (size_t r = 0; r < lane_bufs.size(); ++r)
    for (size_t si = 0; si < cross.sel_sources.size(); ++si) {
      const int l = cross.sel_sources[si];
      auto &sel = cards[r]->sel[static_cast<size_t>(l)];
      const auto &sb = lane_bufs[r][si];
      sel.ids = sb.ids, sel.n = sb.n;
      if (l == cross.cand_src) sel.blocks = sb.blocks, sel.nblocks = sb.nblocks;
    }
}

void Model::aba_step(const int32_t *tokens, int n, const int *slots, int seg_rows, bool prompt, bool all_heads,
                     const std::function<void(int, int)> &each, const BatchWindow *win) {
  Model &b = pp_->encoder;
  auto &to_b = *pp_->front[0].link, &to_a = *pp_->handoff[0].link;
  pp_->prefix.clear();
  pp_->carry = {};
  pp_->preview = {};
  for (auto *side : {pp_->front, pp_->handoff})
    for (int lane = 0; lane < 2; ++lane) side[lane].discard_if_pending();
  if (native_tree_.rows > 0) throw std::logic_error("deepseek41 PP2 layout A, B, A: no native draft trees");

  struct Piece {
    BatchWindow window;  // with segments of unequal rows, else empty
    int begin = 0, rows = 0, heads = 0;  // heads: the rows that a caller reads (a window can end in masked rows)
    std::vector<BatchWindowSegment> segs;
  };
  std::vector<Piece> pieces;
  const bool halves = cards_[0]->prefix_logits != nullptr;  // the first half's logits have a place
  if (win) {
    const size_t count = win->segments.size();
    size_t cut = count;
    if (count >= 2 && halves) {
      std::vector<int> rows;
      for (const auto &seg : win->segments) rows.push_back(seg.rows);
      cut = static_cast<size_t>(pp2_split_window_segments(rows.data(), static_cast<int>(count)));
    }
    for (size_t from = 0; from < count; from = from ? count : cut) {
      Piece p;
      p.window = slice_batch_window(*win, from, from ? count : cut, win->has_masked_tail(), step_cap_);
      p.begin = pieces.empty() ? 0 : pieces.back().heads;
      p.rows = p.window.bucket_rows, p.heads = p.window.active_rows, p.segs = p.window.segments;
      pieces.push_back(std::move(p));
    }
  } else {
    for (int i = 0; i < n; ++i)
      if (tokens[i] < 0 || tokens[i] >= cfg_.vocab) throw std::invalid_argument("deepseek41 PP2 token outside the vocabulary");
    const int cap = pp2::chunk_rows(n, seg_rows, step_cap_);
    for (int begin = 0; begin < n; begin += cap) {
      Piece p;
      p.begin = begin, p.rows = p.heads = std::min(cap, n - begin);
      if (seg_rows)
        for (int r = 0; r < p.rows; r += seg_rows) {
          const int slot = slots[(begin + r) / seg_rows];
          p.segs.push_back({slot, r / seg_rows, r, seg_rows, pos_[slot]});
        }
      else
        p.segs.push_back({slots[0], 0, 0, p.rows, pos_[slots[0]] + begin});
      pieces.push_back(std::move(p));
    }
  }
  const int count = static_cast<int>(pieces.size());
  const bool keep_first = count == 2 && halves && (win || seg_rows);

  // The addresses and the page numbers are read here, before the second thread starts.
  Receiver in_a[2], in_b[2];
  const auto fill = [](Model &m, Receiver (&in)[2]) {
    const int lane0 = m.head_->lane;
    for (int lane = 0; lane < 2; ++lane) {
      m.head_->lane = lane;
      for (int c = 0; c < pp2::ranks; ++c) in[lane].data[c] = m.head_->res(c);
    }
    m.head_->lane = lane0;
  };
  fill(*this, in_a);
  fill(b, in_b);
  PageTableSnapshot pages_b, pages_a;
  const auto resolve = [&](const pp2::CrossStageCsa &cross, Model &from, Model &to, PageTableSnapshot &pages) {
    for (const int l : cross.kv_sources)
      for (const auto &p : pieces)
        for (const auto &seg : p.segs) {
          const auto rows = pp2::closed_rows(seg.pos0, seg.rows, cfg_.ratios[static_cast<size_t>(l)]);
          pages.add_range(from.cards_[0]->kv[static_cast<size_t>(l)], from.prefix_page_row(l, seg.slot), nullptr,
                          to.cards_[0]->kv[static_cast<size_t>(l)], to.prefix_page_row(l, seg.slot), nullptr, l, seg.slot,
                          rows.row0, rows.count);
        }
  };
  resolve(to_b.cross, *this, b, pages_b);
  resolve(to_a.cross, b, *this, pages_a);

  const auto run = [&](Model &m, const Piece &p, bool project) {
    if (win) m.run_window(p.window, project);
    else m.run_step(tokens + p.begin, p.rows, slots + (seg_rows ? p.begin / seg_rows : 0), seg_rows, project);
  };
  const auto send = [&](pp2::Handoff::Link &link, pp2::Handoff &handoff, Model &from, Model &to, const Receiver &dst,
                        const PageTableSnapshot &pages, const Piece &p, int lane) {
    std::vector<std::vector<PageSpan>> spans(link.cross.kv_sources.size());
    for (size_t ki = 0; ki < spans.size(); ++ki) {
      const int l = link.cross.kv_sources[ki];
      for (const auto &seg : p.segs) {
        const auto rows = pp2::closed_rows(seg.pos0, seg.rows, cfg_.ratios[static_cast<size_t>(l)]);
        pages.collect_spans(l, seg.slot, rows.row0, rows.count, spans[ki]);
      }
    }
    std::array<uint32_t, pp2::ranks> seqs{};
    std::array<uint32_t *, pp2::ranks> err_words{};
    for (int r = 0; r < pp2::ranks; ++r) {
      const size_t rs = static_cast<size_t>(r);
      auto &q = link.queue(r);
      sycl::event ev = q.memcpy(dst.data[r], link.res(r), pp2::bytes(p.rows, cfg_.hidden));
      for (size_t ki = 0; ki < spans.size(); ++ki) {
        const size_t l = static_cast<size_t>(link.cross.kv_sources[ki]);
        enqueue_kv_spans(q, from.cards_[rs]->kv[l], to.cards_[rs]->kv[l], spans[ki], ev);
      }
      for (size_t si = 0; si < link.cross.sel_sources.size(); ++si)
        link.copy_sel_buf_to_buf(q, link.src_lane_sel[lane][rs][si], link.lane_sel[lane][rs][si], link.cross.sel_sources[si], p.rows, ev);
      seqs[rs] = link.enqueue_flag_signal(lane, r, ev);
      err_words[rs] = to.cards_[rs]->err;
    }
    link.arm_device_flag_handoff(handoff, lane, seqs, err_words);
  };

  std::copy(std::begin(pos_), std::end(pos_), std::begin(front_pos_));
  b.in_prompt_ = prompt;
  b.recorded_ = false;
  const auto first_part = [&](int t) {
    const int lane = t & 1;
    Turn turn(*this, Span::front);
    to_b.wait_host_lane(lane);
    head_->lane = lane;
    bind_crossed_sel(to_b.cross, cards_, to_b.src_lane_sel[lane]);
    run(*this, pieces[static_cast<size_t>(t)], true);
    send(to_b, pp_->front[lane], *this, b, in_b[lane], pages_b, pieces[static_cast<size_t>(t)], lane);
  };
  const auto group_b = [&](int t) {
    const int lane = t & 1;
    to_a.wait_host_lane(lane);
    b.head_->lane = lane;
    pp_->front[lane].consume();
    bind_crossed_sel(to_b.cross, b.cards_, to_b.lane_sel[lane]);
    bind_crossed_sel(to_a.cross, b.cards_, to_a.src_lane_sel[lane]);
    run(b, pieces[static_cast<size_t>(t)], true);
    send(to_a, pp_->handoff[lane], b, *this, in_a[lane], pages_a, pieces[static_cast<size_t>(t)], lane);
  };
  const auto second_part = [&](int t) {
    const int lane = t & 1;
    const Piece &p = pieces[static_cast<size_t>(t)];
    const bool project = all_heads || t == count - 1;
    {
      Turn turn(*this, Span::back);
      head_->lane = lane;
      pp_->handoff[lane].consume();
      bind_crossed_sel(to_a.cross, cards_, to_a.lane_sel[lane]);
      if (keep_first && t == 0) {
        // The graphs are keyed by the lane. Keep the output address stable when a host request joins a greedy batch.
        std::array<float *, pp2::ranks> prefix;
        for (int c = 0; c < nc_; ++c) prefix[static_cast<size_t>(c)] = cards_[static_cast<size_t>(c)]->prefix_logits;
        pp2::with_logits(*head_, prefix, [&] { run(*this, p, project); });
        pp_->prefix = head_->tokens(0, p.heads);
      } else {
        run(*this, p, project);
      }
    }
    if (each && project) each(p.begin, p.rows);
  };
  try {
    pp2::aba_beats(count, first_part, group_b, second_part, [](int) {});
  } catch (...) {
    b.in_prompt_ = false;
    drain();
    throw;
  }
  b.in_prompt_ = false;
  recorded_ |= b.recorded_;
}

// As pipeline_groups: one prompt, or the prompts of a TwoPhaseOp::PromptMany command.
void Model::aba_groups(const int32_t *tokens, int n, bool all_heads, const std::function<void(int, int)> &each, int slot) {
  const pp2::TwoPhaseCmd *many = std::exchange(pp2::two_phase_cmd_slot(), nullptr);
  const pp2::PromptSeg one{slot, tokens, n};
  const std::span<const pp2::PromptSeg> prompts = many ? many->prompts : std::span<const pp2::PromptSeg>(&one, 1);
  Model &b = pp_->encoder;
  auto &to_b = *pp_->front[0].link, &to_a = *pp_->handoff[0].link;
  pp_->prefix.clear();
  pp_->carry = {};
  pp_->preview = {};
  for (auto *side : {pp_->front, pp_->handoff})
    for (int lane = 0; lane < 2; ++lane) side[lane].discard_if_pending();

  int longest = 0;
  for (const auto &p : prompts) longest = std::max(longest, p.n);
  const int chunk = prompt_chunk_rows(longest, std::min(group_rows_, b.group_rows_), step_cap_, cpu_on_ || b.cpu_on_);
  struct Chunk {
    size_t prompt;
    int begin, rows;
    bool last;
    int64_t pos0, target;  // target: where the prompt ends for PromptSkipPlan
  };
  std::vector<Chunk> chunks;
  PageTableSnapshot pages_b, pages_a;
  const auto resolve = [&](const pp2::CrossStageCsa &cross, Model &from, Model &to, PageTableSnapshot &pages, const pp2::PromptSeg &p) {
    for (const int l : cross.kv_sources) {
      const auto rows = pp2::closed_rows(pos_[p.slot], p.n, cfg_.ratios[static_cast<size_t>(l)]);
      pages.add_range(from.cards_[0]->kv[static_cast<size_t>(l)], from.prefix_page_row(l, p.slot), nullptr,
                      to.cards_[0]->kv[static_cast<size_t>(l)], to.prefix_page_row(l, p.slot), nullptr, l, p.slot, rows.row0, rows.count);
    }
  };
  for (size_t i = 0; i < prompts.size(); ++i) {
    const auto &p = prompts[i];
    for (int at = 0; at < p.n; at += chunk) {
      const int rows = std::min(chunk, p.n - at);
      const bool last = at + rows == p.n;
      const int64_t pos0 = pos_[p.slot] + at;
      chunks.push_back({i, at, rows, last, pos0, group_target(p.slot, pos0, rows, last || all_heads)});
    }
    resolve(to_b.cross, *this, b, pages_b, p);
    resolve(to_a.cross, b, *this, pages_a, p);
  }
  // A group leaves out rows only when the other one leaves out the same ones.
  const int probe = std::min(chunk, 2 * step_cap_);
  group_skip_ = b.group_skip_ = group_mode(probe).batch_csa && b.group_mode(probe).batch_csa;

  const int Rcap = std::max(step_cap_, kernels::kStepRows32);
  const int max_sel_rows = std::min(group_->chunks, b.group_->chunks) * Rcap;
  to_b.ensure_group_sel(max_sel_rows);
  to_a.ensure_group_sel(max_sel_rows);
  const size_t res_row = static_cast<size_t>(cfg_.hc) * static_cast<size_t>(cfg_.hidden);
  // Copies the rows [row0, rows) of a chunk and its crossed state into the receiver's next_* buffers, and waits for it.
  // Returns the rows of the selections for take().
  const auto send = [&](pp2::Handoff::Link &link, Model &from, Model &to, const PageTableSnapshot &pages, const Chunk &ch, int row0) {
    const int sel_rows = row0 >= ch.rows || link.cross.sel_sources.empty()
                             ? 0
                             : std::min(max_sel_rows, std::max(ch.rows, ((ch.rows + step_cap_ - 1) / step_cap_) * Rcap));
    std::array<sycl::event, pp2::ranks> done;
    for (int c = 0; c < pp2::ranks; ++c) {
      const size_t cs = static_cast<size_t>(c);
      auto &q = link.queue(c);
      const auto &src = from.group_->card[c];
      const auto &dst = to.group_->card[c];
      done[cs] = from.fab_.compute(cs).ext_oneapi_submit_barrier();
      if (row0 < ch.rows) {
        const size_t rows = static_cast<size_t>(ch.rows - row0), at = static_cast<size_t>(row0);
        q.memcpy(dst.next_res + at * res_row, src.res + at * res_row, rows * res_row * sizeof(*src.res), done[cs]);
        done[cs] = q.memcpy(dst.next_mix + at, src.mix + at, rows * sizeof(*src.mix));
      } else if (!link.cross.kv_sources.empty()) {
        done[cs] = q.ext_oneapi_submit_barrier({done[cs]});
      }
      for (const int l : link.cross.kv_sources) {
        const auto rows = pp2::closed_rows(ch.pos0, ch.rows, cfg_.ratios[static_cast<size_t>(l)]);
        std::vector<PageSpan> spans;
        pages.collect_spans(l, prompts[ch.prompt].slot, rows.row0, rows.count, spans);
        enqueue_kv_spans(q, from.cards_[cs]->kv[static_cast<size_t>(l)], to.cards_[cs]->kv[static_cast<size_t>(l)], spans, done[cs]);
      }
      for (size_t si = 0; sel_rows > 0 && si < link.cross.sel_sources.size(); ++si) {
        const int l = link.cross.sel_sources[si];
        link.copy_sel_to_buf(q, src.sel[0][static_cast<size_t>(l)], link.next_group_sel[c][si], l, sel_rows, done[cs]);
      }
    }
    for (auto &e : done) e.wait_and_throw();
    if (from.cpu_on_) {
      for (int c = 0; c < from.nc_; ++c) from.cpu_pool_[c]->serve_group(nullptr);
      from.cpu_timeout_check();
    }
    return sel_rows;
  };
  // Between the beats: the received rows become the rows of the next chunk.
  std::vector<sycl::event> copied;
  const auto take = [&](pp2::Handoff::Link &link, Model &to, int sel_rows) {
    for (int c = 0; c < pp2::ranks; ++c) {
      auto &p = to.group_->card[c];
      auto &res = &to == this ? p.back_res : p.res;
      auto &mix = &to == this ? p.back_mix : p.mix;
      std::swap(res, p.next_res);
      std::swap(mix, p.next_mix);
      for (size_t si = 0; sel_rows > 0 && si < link.cross.sel_sources.size(); ++si) {
        const int l = link.cross.sel_sources[si];
        const auto &sel = p.sel[0][static_cast<size_t>(l)];
        if (!sel.ids || !sel.n || (l == link.cross.cand_src && !sel.blocks))
          throw std::logic_error("deepseek41 PP2 layout A, B, A: no buffer for the selection of layer " + std::to_string(l));
        link.copy_sel_buf_to_buf(to.fab_.compute(static_cast<size_t>(c)), link.next_group_sel[c][si],
                                 {sel.ids, sel.n, sel.blocks, sel.nblocks}, l, sel_rows, copied.emplace_back());
      }
    }
  };

  struct Reset {
    Model &a, &b;
    ~Reset() {
      a.group_end_ = b.group_end_ = -1;
      a.group_skip_ = b.group_skip_ = true;
    }
  } reset{*this, b};
  std::copy(std::begin(pos_), std::end(pos_), std::begin(front_pos_));
  const int count = static_cast<int>(chunks.size());
  int sel_b = 0, sel_a = 0;
  // The rows that group B handed back, by chunk. group_b writes an entry one beat before second_part reads it.
  std::vector<int> row0(chunks.size());
  const auto first_part = [&](int t) {
    const Chunk &ch = chunks[static_cast<size_t>(t)];
    Turn turn(*this, Span::front);
    group_end_ = ch.target;
    run_group(prompts[ch.prompt].tokens + ch.begin, ch.rows, all_heads, {}, prompts[ch.prompt].slot, false);
    sel_b = send(to_b, *this, b, pages_b, ch, 0);
  };
  const auto group_b = [&](int t) {
    const Chunk &ch = chunks[static_cast<size_t>(t)];
    b.group_end_ = ch.target;
    b.run_group(prompts[ch.prompt].tokens + ch.begin, ch.rows, all_heads, {}, prompts[ch.prompt].slot, ch.last || all_heads);
    row0[static_cast<size_t>(t)] = b.group_row0_;
    sel_a = send(to_a, b, *this, pages_a, ch, b.group_row0_);
  };
  const auto second_part = [&](int t) {
    const Chunk &ch = chunks[static_cast<size_t>(t)];
    Turn turn(*this, Span::back);
    group_end_ = ch.target;
    back_row0_ = row0[static_cast<size_t>(t)];
    run_group(prompts[ch.prompt].tokens + ch.begin, ch.rows, all_heads, [&](int i, int rows) {
      if (many) many->prompt(static_cast<int>(ch.prompt), rows);
      else if (each) each(ch.begin + i, rows);
    }, prompts[ch.prompt].slot, ch.last || all_heads);
  };
  try {
    pp2::aba_beats(count, first_part, group_b, second_part, [&](int t) {
      copied.clear();
      copied.reserve(static_cast<size_t>(pp2::ranks) * (to_b.cross.sel_sources.size() + to_a.cross.sel_sources.size()));
      if (t < count) take(to_b, b, sel_b);
      if (t >= 1 && t - 1 < count) take(to_a, *this, sel_a);
      for (auto &e : copied) e.wait_and_throw();
    });
    if (const auto bits = b.check_queues(false))
      throw std::runtime_error("deepseek41 PP2 group B wire error " + std::to_string(bits) + b.wire_captures());
  } catch (...) {
    drain();
    throw;
  }
}

// One prompt, or the prompts of a TwoPhaseOp::PromptMany command (the arguments are not used then). Each prompt runs the
// same run_group calls on both stages in either case. Only what the other stage does at that time differs.
void Model::pipeline_groups(const int32_t *tokens, int n, bool all_heads,
                            const std::function<void(int, int)> &each, int slot) {
  const pp2::TwoPhaseCmd *many = std::exchange(pp2::two_phase_cmd_slot(), nullptr);
  const pp2::PromptSeg one{slot, tokens, n};
  const std::span<const pp2::PromptSeg> prompts = many ? many->prompts : std::span<const pp2::PromptSeg>(&one, 1);
  std::vector<int> lengths;
  for (const auto &p : prompts) lengths.push_back(p.n);
  auto &input = pp_->encoder;
  auto &link = *pp_->handoff[0].link;
  const bool has_cross = !link.cross.empty();
  pp_->prefix.clear();
  pp_->carry = {};
  pp_->preview = {};
  for (auto &h : pp_->handoff) h.discard_if_pending();
  if (!link.cross.sel_sources.empty() && !link.src_lane_sel[0][0].empty()) {
    for (int r = 0; r < pp2::ranks; ++r) {
      for (size_t si = 0; si < link.cross.sel_sources.size(); ++si) {
        const int l = link.cross.sel_sources[si];
        auto &sel = input.cards_[static_cast<size_t>(r)]->sel[static_cast<size_t>(l)];
        const auto &sb = link.src_lane_sel[0][r][si];
        sel.ids = sb.ids;
        sel.n = sb.n;
        if (l == link.cross.cand_src) {
          sel.blocks = sb.blocks;
          sel.nblocks = sb.nblocks;
        }
      }
    }
  }
  const int microbatch = prompt_chunk_rows(*std::max_element(lengths.begin(), lengths.end()),
                                           std::min(group_rows_, input.group_rows_), step_cap_, cpu_on_ || input.cpu_on_);
  const int Rcap = std::max(step_cap_, kernels::kStepRows32);
  const int max_sel_rows = std::min(group_->chunks, input.group_->chunks) * Rcap;
  PageTableSnapshot kv_pages;
  if (has_cross) {
    for (const auto &p : prompts) {
      input.kv_tier_prepare_write(p.slot, pos_[p.slot], p.n);
      kv_tier_prepare_write(p.slot, pos_[p.slot], p.n);
    }
    link.ensure_group_sel(max_sel_rows);
    for (const int l : link.cross.kv_sources) {
      const auto &src_kv0 = input.cards_[0]->kv[static_cast<size_t>(l)];
      const auto &dst_kv0 = cards_[0]->kv[static_cast<size_t>(l)];
      if (!dst_kv0.ik || (!dst_kv0.lat && !dst_kv0.lat_q))
        throw std::logic_error("deepseek41 PP2 Stage 1 missing crossed CSA KV cache for layer " + std::to_string(l));
      for (const auto &p : prompts)
        kv_pages.add_range(src_kv0, input.prefix_page_row(l, p.slot), input.kv_tier_.get(),
                           dst_kv0, prefix_page_row(l, p.slot), kv_tier_.get(), l, p.slot, pos_[p.slot], p.n);
    }
  }
  int pending_sel_rows = 0;
  auto send = [&](size_t pi, pp2::Chunk b) {
    const pp2::PromptSeg &p = prompts[pi];
    input.run_group(p.tokens + b.begin, b.rows, false, {}, p.slot, false);
    const int64_t pos0 = input.pos_[p.slot] - b.rows;
    const int sel_rows =
        has_cross ? std::min(max_sel_rows, std::max(b.rows, ((b.rows + step_cap_ - 1) / step_cap_) * Rcap)) : 0;
    std::vector<std::vector<PageSpan>> kv_spans;
    if (has_cross) {
      kv_spans.resize(link.cross.kv_sources.size());
      for (size_t ki = 0; ki < link.cross.kv_sources.size(); ++ki) {
        kv_pages.collect_spans(link.cross.kv_sources[ki], p.slot, pos0, b.rows, kv_spans[ki]);
      }
    }
    // Separate padded allocations keep tail shapes out of the lagged mix.
    // Only the in-order sender queues see remote addresses (rank ^ 4).
    std::array<sycl::event, pp2::ranks> done;
    for (int c = 0; c < pp2::ranks; ++c) {
      auto &q = link.queue(c);
      const auto &src = input.group_->card[c];
      const auto &dst = group_->card[c];
      const auto ready = input.fab_.compute(c).ext_oneapi_submit_barrier();
      q.memcpy(dst.next_res, src.res, static_cast<size_t>(b.rows) * cfg_.hc * cfg_.hidden * sizeof(*src.res), ready);
      done[c] = q.memcpy(dst.next_mix, src.mix, b.rows * sizeof(*src.mix));
      if (has_cross) {
        for (size_t ki = 0; ki < link.cross.kv_sources.size(); ++ki) {
          const int l = link.cross.kv_sources[ki];
          enqueue_kv_spans(q, input.cards_[c]->kv[static_cast<size_t>(l)], cards_[c]->kv[static_cast<size_t>(l)],
                           kv_spans[ki], done[c]);
        }
        for (size_t si = 0; si < link.cross.sel_sources.size(); ++si) {
          const int l = link.cross.sel_sources[si];
          link.copy_sel_to_buf(q, src.sel[0][static_cast<size_t>(l)], link.next_group_sel[c][si], l, sel_rows, done[c]);
        }
      }
    }
    for (auto &e : done) e.wait_and_throw();
    if (input.cpu_on_) {
      for (int c = 0; c < input.nc_; ++c) input.cpu_pool_[c]->serve_group(nullptr);
      input.cpu_timeout_check();
    }
    pending_sel_rows = sel_rows;
  };
  auto swap = [&] {
    std::array<sycl::event, pp2::ranks> sel_ev{};
    for (int c = 0; c < pp2::ranks; ++c) {
      auto &p = group_->card[c];
      std::swap(p.res, p.next_res);
      std::swap(p.mix, p.next_mix);
      if (has_cross && pending_sel_rows > 0) {
        auto &q = fab_.compute(static_cast<size_t>(c));
        const size_t r = static_cast<size_t>(pending_sel_rows);
        for (size_t si = 0; si < link.cross.sel_sources.size(); ++si) {
          const int l = link.cross.sel_sources[si];
          const auto &sb = link.next_group_sel[c][si];
          const auto &dst_sel = p.sel[0][static_cast<size_t>(l)];
          if (!dst_sel.ids || !dst_sel.n)
            throw std::logic_error("deepseek41 PP2 Stage 1 missing crossed prompt CSA selection buffer for layer " + std::to_string(l));
          q.memcpy(dst_sel.ids, sb.ids, r * static_cast<size_t>(link.idx_topk) * sizeof(int32_t));
          sel_ev[c] = q.memcpy(dst_sel.n, sb.n, r * sizeof(int32_t));
          if (l == link.cross.cand_src) {
            q.memcpy(dst_sel.blocks, sb.blocks, r * static_cast<size_t>(link.cand_blocks) * sizeof(int32_t));
            sel_ev[c] = q.memcpy(dst_sel.nblocks, sb.nblocks, r * sizeof(int32_t));
          }
        }
      }
    }
    // Finish the fast local D2D copy before prompts_pipeline starts the next overlapping send() into next_group_sel.
    if (has_cross && pending_sel_rows > 0)
      for (auto &e : sel_ev) e.wait_and_throw();
  };
  auto consume = [&](size_t pi, pp2::Chunk b, bool last) {
    const pp2::PromptSeg &p = prompts[pi];
    run_group(p.tokens + b.begin, b.rows, all_heads, [&](int i, int rows) {
      if (many) many->prompt(static_cast<int>(pi), rows);
      else if (each) each(b.begin + i, rows);
    }, p.slot, last || all_heads);
  };
  try {
    pp2::prompts_pipeline(lengths, microbatch, send, swap, consume);
    if (const auto bits = input.check_queues(false))
      throw std::runtime_error("deepseek41 PP2 stage 0 wire error " + std::to_string(bits) + input.wire_captures());
  } catch (...) {
    drain();
    throw;
  }
}

void Model::pipeline_step(const int32_t *tokens, int n, const int *slots, int seg_rows, bool prompt,
                          bool all_heads, const std::function<void(int, int)> &each) {
  if (aba_) return aba_step(tokens, n, slots, seg_rows, prompt, all_heads, each, nullptr);
  auto &input = pp_->encoder;
  Receiver dst[2];
  for (int lane = 0; lane < 2; ++lane) {
    head_->lane = lane;
    for (int c = 0; c < nc_; ++c) dst[lane].data[c] = head_->res(c);
  }
  pp_->prefix.clear();
  for (int i = 0; i < n; ++i)
    if (tokens[i] < 0 || tokens[i] >= cfg_.vocab) throw std::invalid_argument("deepseek41 PP2 token outside the vocabulary");

  // Split independent slots in two, but keep verification chains intact. A long prompt alternates
  // the same two stage buffers. Each stage advances its own position only after its queues finish.
  const int cap = pp2::chunk_rows(n, seg_rows, step_cap_);
  const int count = seg_rows ? n / seg_rows : 1;
  const int mb0_count = seg_rows ? cap / seg_rows : 1;
  const bool has_cross = !pp_->handoff[0].link->cross.empty();
  const auto preview = std::exchange(pp_->preview, {});
  auto &carry = pp_->carry;
  if (prompt) carry = {};
  auto &link_shared = *pp_->handoff[0].link;
  auto stage1_err_words = [&]() {
    std::array<uint32_t *, pp2::ranks> ew{};
    for (int r = 0; r < pp2::ranks; ++r) ew[static_cast<size_t>(r)] = cards_[static_cast<size_t>(r)]->err;
    return ew;
  };
  auto bind_src_sel = [&](int lane) {
    if (link_shared.cross.sel_sources.empty() || link_shared.src_lane_sel[0][0].empty()) return;
    const int ln = lane & 1;
    for (int r = 0; r < pp2::ranks; ++r) {
      for (size_t si = 0; si < link_shared.cross.sel_sources.size(); ++si) {
        const int l = link_shared.cross.sel_sources[si];
        auto &sel = input.cards_[static_cast<size_t>(r)]->sel[static_cast<size_t>(l)];
        const auto &sb = link_shared.src_lane_sel[ln][r][si];
        sel.ids = sb.ids;
        sel.n = sb.n;
        if (l == link_shared.cross.cand_src) {
          sel.blocks = sb.blocks;
          sel.nblocks = sb.nblocks;
        }
      }
    }
  };

  // B=1 PP2 x TP4 Concurrent PEARL + Multi-Root Continuous SpecPP2-B1 Pipeline (100% lossless, KLD = 0.000000):
  //   - Beam / NativeTreeMask: Packs up to 3 high-probability exit roots (full-accept top-1/top-2 bonus, d-1 reject,
  //     d-2 reject) into uniform segments on Socket 0 while Socket 1 runs L20..39. Hits extract winning rows via
  //     local Socket-0 gather + Copy Engine Pp2HandoffWaitK (~0.04 ms) into Stage 1 lane 1 and chain step t+2!
  //   - Linear chains: Overlaps multi-cand P1 DSpark under Stage 0 and continuously chains P2 lookahead across
  //     alternating Socket-0 lanes (0/1) while Stage 1 runs on lane 1 (leaving lane 0 free for P1 DSpark).
  if (!prompt && pp_->continuous && count == 1 && n <= cap && head_->spark) {
    const int slot = slots[0];
    const int rlen = seg_rows ? seg_rows : n;
    const int64_t p0 = pos_[slot];
    const bool want_beam = head_->spark->beam_tree_enabled();
    const bool is_native_tree = native_tree_.rows > 0;
    const auto cur_sp = (slot >= 0 && slot < spark::markov_max_slots)
                            ? spark::active_slot_sample_params()[static_cast<size_t>(slot)]
                            : spark::MarkovSampleParams{};
    auto &pearl = carry.pearl;
    const bool forest_armed = pearl.forest_ready && pearl.forest.valid;
    const pp2::SpecForestPlan prev_forest = forest_armed ? pearl.forest : pp2::SpecForestPlan{};
    const pp2::SpecForestMatch forest_match =
        (want_beam && is_native_tree && forest_armed)
            ? pp2::match_spec_forest(prev_forest, slot, p0, tokens, native_tree_)
            : pp2::SpecForestMatch{};
    const bool p2_hit = !want_beam && !is_native_tree &&
                        pearl.matches_p2(slot, p0, tokens, n, /*is_window=*/false, seg_rows);
    const int prev_p2_lane = pearl.p2_lane & 1;
    carry.clear_prediction();
    for (auto &h : pp_->handoff) h.discard_if_pending();

    auto bind_lane_sel_b1 = [&](int lane) {
      auto &link = *pp_->handoff[lane].link;
      if (link.cross.sel_sources.empty()) return;
      for (int c = 0; c < nc_; ++c) {
        for (size_t si = 0; si < link.cross.sel_sources.size(); ++si) {
          const int l = link.cross.sel_sources[si];
          auto &dst_sel = cards_[static_cast<size_t>(c)]->sel[static_cast<size_t>(l)];
          const auto &sb = link.lane_sel[lane][c][si];
          dst_sel.ids = sb.ids;
          dst_sel.n = sb.n;
          if (l == link.cross.cand_src) {
            dst_sel.blocks = sb.blocks;
            dst_sel.nblocks = sb.nblocks;
          }
        }
      }
    };
    PageTableSnapshot kv_pages_b1;
    if (has_cross && !is_native_tree) {
      auto &link = *pp_->handoff[0].link;
      input.kv_tier_prepare_write(slot, p0, rlen);
      kv_tier_prepare_write(slot, p0, rlen);
      for (const int l : link.cross.kv_sources) {
        const auto &src_kv0 = input.cards_[0]->kv[static_cast<size_t>(l)];
        const auto &dst_kv0 = cards_[0]->kv[static_cast<size_t>(l)];
        if (!dst_kv0.ik || (!dst_kv0.lat && !dst_kv0.lat_q))
          throw std::logic_error("deepseek41 PP2 Stage 1 missing crossed CSA KV cache for layer " + std::to_string(l));
        kv_pages_b1.add_range(src_kv0, input.prefix_page_row(l, slot), input.kv_tier_.get(),
                              dst_kv0, prefix_page_row(l, slot), kv_tier_.get(), l, slot, p0, rlen);
      }
    }
    auto transfer_b1 = [&](int src_lane, int dst_lane) {
      input.head_->lane = src_lane;
      auto &handoff = pp_->handoff[src_lane];
      auto &link = *handoff.link;
      std::vector<std::vector<PageSpan>> kv_spans;
      if (!link.cross.empty() && !is_native_tree) {
        kv_spans.resize(link.cross.kv_sources.size());
        for (size_t ki = 0; ki < link.cross.kv_sources.size(); ++ki) {
          kv_pages_b1.collect_spans(link.cross.kv_sources[ki], slot, p0, rlen, kv_spans[ki]);
        }
      }
      std::array<uint32_t, pp2::ranks> seqs{};
      for (int r = 0; r < pp2::ranks; ++r) {
        auto &q = link.queue(r);
        sycl::event ev = q.memcpy(dst[dst_lane].res(r), link.res(r), pp2::bytes(n, cfg_.hidden));
        if (!link.cross.empty()) {
          if (!is_native_tree) {
            for (size_t ki = 0; ki < link.cross.kv_sources.size(); ++ki) {
              const int l = link.cross.kv_sources[ki];
              enqueue_kv_spans(q, input.cards_[r]->kv[static_cast<size_t>(l)], cards_[r]->kv[static_cast<size_t>(l)],
                               kv_spans[ki], ev);
            }
          }
          for (size_t si = 0; si < link.cross.sel_sources.size(); ++si) {
            const int l = link.cross.sel_sources[si];
            link.copy_sel_buf_to_buf(q, link.src_lane_sel[src_lane][r][si], link.lane_sel[dst_lane][r][si], l, n, ev);
          }
        }
        seqs[static_cast<size_t>(r)] = link.enqueue_flag_signal(src_lane, r, ev);
      }
      link.arm_device_flag_handoff(handoff, src_lane, seqs, stage1_err_words());
    };
    auto transfer_forest_hit = [&](int src_lane, int dst_lane, const pp2::SpecForestPlan &fplan,
                                   const pp2::SpecForestMatch &fmatch) {
      input.head_->lane = src_lane;
      auto &handoff = pp_->handoff[src_lane];
      auto &link = *handoff.link;
      const size_t H = static_cast<size_t>(cfg_.hidden);
      const size_t res_row_elems = static_cast<size_t>(kernels::kMhcStreams) * H;
      const size_t res_row_bytes = res_row_elems * sizeof(Head::bf16);
      const int root_row0 = fmatch.root_idx * fplan.seg_rows;
      std::array<uint32_t, pp2::ranks> seqs{};
      for (int r = 0; r < pp2::ranks; ++r) {
        auto &q = link.queue(r);
        Head::bf16 *src_res = link.res(r);
        Head::bf16 *dst_res = dst[dst_lane].res(r);
        const kernels::MhcMix *src_mix = pp2::mix(src_res, fplan.total_rows, cfg_.hidden);
        kernels::MhcMix *dst_mix = pp2::mix(dst_res, n, cfg_.hidden);
        sycl::event ev;
        if (fmatch.contiguous) {
          const size_t r0 = static_cast<size_t>(fmatch.forest_rows[0]);
          q.memcpy(dst_res, src_res + r0 * res_row_elems, static_cast<size_t>(n) * res_row_bytes);
          ev = q.memcpy(dst_mix, src_mix + r0, static_cast<size_t>(n) * sizeof(kernels::MhcMix));
        } else {
          for (int j = 0; j < n; ++j) {
            const size_t fr = static_cast<size_t>(fmatch.forest_rows[static_cast<size_t>(j)]);
            q.memcpy(dst_res + static_cast<size_t>(j) * res_row_elems, src_res + fr * res_row_elems, res_row_bytes);
            ev = q.memcpy(dst_mix + j, src_mix + fr, sizeof(kernels::MhcMix));
          }
        }
        if (!link.cross.empty()) {
          for (size_t si = 0; si < link.cross.sel_sources.size(); ++si) {
            const int l = link.cross.sel_sources[si];
            link.copy_sel_row_to_row0(q, link.src_lane_sel[src_lane][r][si], link.lane_sel[dst_lane][r][si], l,
                                      root_row0, ev);
          }
        }
        seqs[static_cast<size_t>(r)] = link.enqueue_flag_signal(src_lane, r, ev);
      }
      link.arm_device_flag_handoff(handoff, src_lane, seqs, stage1_err_words());
    };
    auto ensure_forest_scratch = [&]() -> bool {
      auto &fs = link_shared.forest_sc;
      if (fs.ready) return true;
      if (fs.failed || !input.opt_.tree || input.opt_.host_attention || !input.opt_.dump_dir.empty()) return false;
      const int l0 = input.cfg_.first_layer;
      const int l1 = input.cfg_.layer_end();
      const int n_layers = l1 - l0;
      if (n_layers < 1) return false;
      try {
        fs.num_layers = n_layers;
        fs.fmt = input.kv_fmt_;
        const size_t ns = static_cast<size_t>(input.slots_);
        const size_t lat_bytes = ns * kernels::csa_win_bytes(kernels::kCsaMaxRows, fs.fmt);
        const size_t sc_bytes = fs.fmt == kernels::CsaKvFmt::bf16
                                    ? 0u
                                    : ns * kernels::csa_win_scale_elems(kernels::kCsaMaxRows, fs.fmt) * 2u;
        const size_t tx_bytes =
            static_cast<size_t>(kernels::kStepRows64) * static_cast<size_t>(cfg_.hidden) * sizeof(Head::bf16);
        for (int c = 0; c < pp2::ranks; ++c) {
          fs.step_lat[static_cast<size_t>(c)].assign(static_cast<size_t>(n_layers), nullptr);
          fs.step_sc[static_cast<size_t>(c)].assign(static_cast<size_t>(n_layers), nullptr);
          fs.tree_x[static_cast<size_t>(c)].assign(static_cast<size_t>(l1), nullptr);
          std::vector<pp2::ForestStepLayerDesc> hdesc(static_cast<size_t>(n_layers));
          for (int i = 0; i < n_layers; ++i) {
            const int l = l0 + i;
            const auto &orig_w = input.cards_[static_cast<size_t>(c)]->win[static_cast<size_t>(l)];
            void *p_lat = link_shared.alloc_stage0(c, lat_bytes);
            fs.step_lat[static_cast<size_t>(c)][static_cast<size_t>(i)] = p_lat;
            auto &d = hdesc[static_cast<size_t>(i)];
            d.src_lat = static_cast<const uint8_t *>(p_lat);
            if (fs.fmt == kernels::CsaKvFmt::bf16) {
              if (!orig_w.step_rows) {
                fs.failed = true;
                return false;
              }
              d.dst_lat = reinterpret_cast<uint8_t *>(orig_w.step_rows);
            } else {
              if (!orig_w.step_qdata || !orig_w.step_qscale) {
                fs.failed = true;
                return false;
              }
              void *p_sc = link_shared.alloc_stage0(c, sc_bytes);
              fs.step_sc[static_cast<size_t>(c)][static_cast<size_t>(i)] = p_sc;
              d.dst_lat = orig_w.step_qdata;
              d.src_sc = static_cast<const uint16_t *>(p_sc);
              d.dst_sc = reinterpret_cast<uint16_t *>(orig_w.step_qscale);
            }
          }
          for (int l : input.cfg_.kv_sources) {
            if (!input.cfg_.owns(l)) continue;
            if (!input.cards_[static_cast<size_t>(c)]->tree_x[static_cast<size_t>(l)]) continue;
            fs.tree_x[static_cast<size_t>(c)][static_cast<size_t>(l)] =
                static_cast<Head::bf16 *>(link_shared.alloc_stage0(c, tx_bytes));
          }
          auto *ddesc = static_cast<pp2::ForestStepLayerDesc *>(
              link_shared.alloc_stage0(c, static_cast<size_t>(n_layers) * sizeof(pp2::ForestStepLayerDesc)));
          input.fab_.compute(static_cast<size_t>(c))
              .memcpy(ddesc, hdesc.data(), static_cast<size_t>(n_layers) * sizeof(pp2::ForestStepLayerDesc))
              .wait_and_throw();
          fs.gather_descs[static_cast<size_t>(c)] = ddesc;
        }
        fs.ready = true;
        return true;
      } catch (...) {
        fs.failed = true;
        return false;
      }
    };
    auto gather_forest_hit_stage0 = [&](const pp2::SpecForestMatch &fmatch) {
      const auto &fs = link_shared.forest_sc;
      const pp2::ForestRowMap64 rmap = pp2::ForestRowMap64::pack(fmatch.forest_rows.data(), n);
      for (int c = 0; c < pp2::ranks; ++c) {
        auto &q = input.fab_.compute(static_cast<size_t>(c));
        const auto *ddesc = fs.gather_descs[static_cast<size_t>(c)];
        if (fs.fmt == kernels::CsaKvFmt::bf16) {
          pp2::submit_forest_gather_step<kernels::CsaKvFmt::bf16>(q, ddesc, fs.num_layers, slot, rmap, n);
        } else if (fs.fmt == kernels::CsaKvFmt::fp8) {
          pp2::submit_forest_gather_step<kernels::CsaKvFmt::fp8>(q, ddesc, fs.num_layers, slot, rmap, n);
        } else {
          pp2::submit_forest_gather_step<kernels::CsaKvFmt::fp4>(q, ddesc, fs.num_layers, slot, rmap, n);
        }
        for (int l : input.cfg_.kv_sources) {
          if (!input.cfg_.owns(l)) continue;
          auto *dst_x = input.cards_[static_cast<size_t>(c)]->tree_x[static_cast<size_t>(l)];
          const auto *src_x = fs.tree_x[static_cast<size_t>(c)][static_cast<size_t>(l)];
          if (dst_x && src_x) pp2::submit_forest_gather_x(q, dst_x, src_x, cfg_.hidden, rmap, n);
        }
      }
      auto &seq = input.seq_[slot];
      seq.resize(static_cast<size_t>(p0));
      seq.insert(seq.end(), tokens, tokens + n);
      input.pos_[slot] = p0 + n;
    };
    auto run_forest_stage0 = [&](const pp2::SpecForestPlan &fplan, const int *spine_path, int sp_len,
                                 bool cur_is_tree, bool &out_rec) {
      const int flane = fplan.lane & 1;
      const int frows = fplan.total_rows;
      auto &fs = link_shared.forest_sc;
      const int l0 = input.cfg_.first_layer;
      const int l1 = input.cfg_.layer_end();
      link_shared.wait_host_lane(flane);
      const int64_t saved_pos = input.pos_[slot];
      std::vector<int32_t> saved_seq_suffix;
      bool has_seq_suffix = false;
      if (input.seq_[slot].size() >= static_cast<size_t>(p0)) {
        saved_seq_suffix.assign(input.seq_[slot].begin() + p0, input.seq_[slot].end());
        has_seq_suffix = true;
      }
      const NativeTreeMask saved_nt = input.native_tree_;
      std::array<std::vector<void *>, pp2::ranks> orig_lat, orig_sc;
      std::array<std::vector<Head::bf16 *>, pp2::ranks> orig_tx;
      bool swapped = false;
      auto restore_all = [&]() noexcept {
        if (swapped) {
          for (int c = 0; c < pp2::ranks; ++c) {
            for (int i = 0; i < fs.num_layers; ++i) {
              auto &w = input.cards_[static_cast<size_t>(c)]->win[static_cast<size_t>(l0 + i)];
              if (fs.fmt == kernels::CsaKvFmt::bf16) {
                w.step_rows = static_cast<kernels::csa_bf16 *>(orig_lat[static_cast<size_t>(c)][static_cast<size_t>(i)]);
              } else {
                w.step_qdata = static_cast<uint8_t *>(orig_lat[static_cast<size_t>(c)][static_cast<size_t>(i)]);
                w.step_qscale = static_cast<kernels::csa_bf16 *>(orig_sc[static_cast<size_t>(c)][static_cast<size_t>(i)]);
              }
            }
            for (int l : input.cfg_.kv_sources) {
              if (!input.cfg_.owns(l)) continue;
              if (orig_tx[static_cast<size_t>(c)][static_cast<size_t>(l)])
                input.cards_[static_cast<size_t>(c)]->tree_x[static_cast<size_t>(l)] =
                    orig_tx[static_cast<size_t>(c)][static_cast<size_t>(l)];
            }
          }
          swapped = false;
        }
        input.native_tree_ = saved_nt;
        if (has_seq_suffix) {
          auto &seq = input.seq_[slot];
          seq.resize(static_cast<size_t>(p0));
          seq.insert(seq.end(), saved_seq_suffix.begin(), saved_seq_suffix.end());
        }
        input.pos_[slot] = saved_pos;
      };
      try {
        // Speculatively populate Stage 0 win.rows and kv along step t's Beam-0 spine without mutating step_rows/tree_x.
        if (cur_is_tree && sp_len > 0) {
          input.commit_native_tree_stage(slot, p0, spine_path, sp_len, /*wait_cards=*/false, /*prepare_tier=*/false);
        }
        // Verify seq_[slot] covers every root's pos0 before computing per-root Engram hashes.
        for (int k = 0; k < fplan.root_count; ++k) {
          if (fplan.roots[static_cast<size_t>(k)].pos0 > static_cast<int64_t>(input.seq_[slot].size())) {
            restore_all();
            return;
          }
        }
        for (int c = 0; c < pp2::ranks; ++c) {
          orig_lat[static_cast<size_t>(c)].resize(static_cast<size_t>(fs.num_layers), nullptr);
          orig_sc[static_cast<size_t>(c)].resize(static_cast<size_t>(fs.num_layers), nullptr);
          orig_tx[static_cast<size_t>(c)].assign(static_cast<size_t>(l1), nullptr);
          for (int i = 0; i < fs.num_layers; ++i) {
            auto &w = input.cards_[static_cast<size_t>(c)]->win[static_cast<size_t>(l0 + i)];
            if (fs.fmt == kernels::CsaKvFmt::bf16) {
              orig_lat[static_cast<size_t>(c)][static_cast<size_t>(i)] = w.step_rows;
              w.step_rows = static_cast<kernels::csa_bf16 *>(fs.step_lat[static_cast<size_t>(c)][static_cast<size_t>(i)]);
            } else {
              orig_lat[static_cast<size_t>(c)][static_cast<size_t>(i)] = w.step_qdata;
              orig_sc[static_cast<size_t>(c)][static_cast<size_t>(i)] = w.step_qscale;
              w.step_qdata = static_cast<uint8_t *>(fs.step_lat[static_cast<size_t>(c)][static_cast<size_t>(i)]);
              w.step_qscale = static_cast<kernels::csa_bf16 *>(fs.step_sc[static_cast<size_t>(c)][static_cast<size_t>(i)]);
            }
          }
          for (int l : input.cfg_.kv_sources) {
            if (!input.cfg_.owns(l)) continue;
            auto *tx = fs.tree_x[static_cast<size_t>(c)][static_cast<size_t>(l)];
            if (tx && input.cards_[static_cast<size_t>(c)]->tree_x[static_cast<size_t>(l)]) {
              orig_tx[static_cast<size_t>(c)][static_cast<size_t>(l)] =
                  input.cards_[static_cast<size_t>(c)]->tree_x[static_cast<size_t>(l)];
              input.cards_[static_cast<size_t>(c)]->tree_x[static_cast<size_t>(l)] = tx;
            }
          }
        }
        swapped = true;

        input.head_->lane = flane;
        bind_src_sel(flane);
        input.in_prompt_ = false;
        input.head_->set_ids(fplan.tokens.data(), frows);
        for (int k = 0; k < fplan.root_count; ++k) {
          int32_t *rec = input.seg_pin_ + static_cast<size_t>(k) * kernels::kSegRec;
          for (int z = 0; z < kernels::kSegRec; ++z) rec[z] = 0;
          rec[kernels::kSegPos] = static_cast<int32_t>(fplan.roots[static_cast<size_t>(k)].pos0);
          rec[kernels::kSegSlot] = slot;
        }
        std::memcpy(input.tree_mask_pin_, fplan.tree_mask.data(), static_cast<size_t>(frows) * sizeof(uint64_t));
        std::memcpy(input.tree_pos_pin_, fplan.tree_pos.data(), static_cast<size_t>(frows) * sizeof(int32_t));
        input.native_tree_ = {};
        input.native_tree_.rows = frows;
        input.native_tree_.max_depth = fplan.max_depth;

        // Compute exact per-segment Engram IDs using each root's own pos0 history and local_parent chain.
        if (input.table_) {
          input.eng_ids_.resize(static_cast<size_t>(frows) * kEngramRowsPerToken);
          const auto &seq = input.seq_[slot];
          for (int k = 0; k < fplan.root_count; ++k) {
            const auto &rt = fplan.roots[static_cast<size_t>(k)];
            const int base = k * fplan.seg_rows;
            for (int j = 0; j < fplan.seg_rows; ++j) {
              const int r = base + j;
              int32_t rev[kEngramNgram]{}, ctx[kEngramNgram]{};
              int cnt = 0;
              for (int cur = j; cur >= 0 && cnt < kEngramNgram;
                   cur = static_cast<int>(fplan.local_parent[static_cast<size_t>(base + cur)]))
                rev[cnt++] = fplan.tokens[static_cast<size_t>(base + cur)];
              for (int64_t h = rt.pos0 - 1; h >= 0 && cnt < kEngramNgram; --h)
                rev[cnt++] = seq[static_cast<size_t>(h)];
              for (int idx = 0; idx < cnt; ++idx) ctx[idx] = rev[cnt - 1 - idx];
              input.table_->ids(ctx, cnt - 1, 1, input.eng_ids_.data() + static_cast<size_t>(r) * kEngramRowsPerToken);
            }
          }
          input.table_->start(input.eng_ids_.data(), frows);
          input.table_finish(frows, input.eng_pin_, kernels::kStepRows64);
        }

        const auto skey = StepGraphKey::make(frows, fplan.seg_rows, fplan.max_pos_need, input.cap_,
                                             input.pair_parity_, input.moe_parity_);
        const bool can_graph = input.opt_.step_graphs && !input.profiling_ && !input.part_prof_ && !input.hattn_ &&
                               input.opt_.dump_dir.empty() &&
                               !(input.kv_tier_ && input.kv_tier_->enabled());
        if (can_graph) {
          namespace sx = sycl::ext::oneapi::experimental;
          const pp2::Handoff::Link::ForestGraphKey gkey{flane, frows, fplan.seg_rows, skey.bound,
                                                        input.pair_parity_, input.moe_parity_};
          pp2::Handoff::Link::ForestGraphEntry *entry = nullptr;
          for (auto &e : fs.graphs) {
            if (e.key == gkey) {
              entry = &e;
              break;
            }
          }
          if (!entry) {
            if (fs.graphs.size() >= 16u) fs.graphs.erase(fs.graphs.begin());
            fs.graphs.push_back({gkey, {}, false});
            entry = &fs.graphs.back();
          }
          if (!entry->eager && entry->exec.empty()) {
            // Drain Stage 0 in-order queues before recording a fresh Level Zero command graph.
            input.fab_.wait_compute();
            out_rec = true;
            std::vector<sx::command_graph<sx::graph_state::modifiable>> rec_g;
            int active = 0;
            auto stop = [&] {
              while (active) rec_g[--active].end_recording();
            };
            try {
              for (int c = 0; c < pp2::ranks; ++c)
                rec_g.emplace_back(input.fab_.compute(static_cast<size_t>(c)).get_context(),
                                   input.fab_.compute(static_cast<size_t>(c)).get_device());
              for (int c = 0; c < pp2::ranks; ++c) {
                rec_g[static_cast<size_t>(c)].begin_recording(input.fab_.compute(static_cast<size_t>(c)));
                ++active;
              }
              input.submit_step(frows, skey.bound, fplan.seg_rows, /*pending=*/false, /*project=*/true);
              stop();
              input.pair_parity_ = gkey.pair;
              input.moe_parity_ = gkey.moe;
              for (auto &g : rec_g) entry->exec.push_back(g.finalize());
            } catch (const sycl::exception &) {
              stop();
              input.pair_parity_ = gkey.pair;
              input.moe_parity_ = gkey.moe;
              entry->exec.clear();
              if (util::env_is_one("XEN_STEP_GRAPHS")) throw;
              entry->eager = true;
            }
          }
          if (!entry->eager && !entry->exec.empty()) {
            input.fab_.replay(entry->exec);
          } else {
            input.submit_step(frows, fplan.max_pos_need, fplan.seg_rows, /*pending=*/false, /*project=*/true);
          }
        } else {
          input.submit_step(frows, fplan.max_pos_need, fplan.seg_rows, /*pending=*/false, /*project=*/true);
        }
        const uint32_t wbits = input.check_queues(true);
        input.cpu_timeout_check();
        if (wbits)
          throw std::runtime_error("deepseek41 PP2 forest Stage 0 wire timeout (" + std::to_string(wbits) + ")" +
                                   input.wire_captures());
      } catch (...) {
        restore_all();
        throw;
      }
      restore_all();
    };

    std::array<const kernels::PairWire *, 8> wires{};
    for (int c = 0; c < nc_; ++c) wires[static_cast<size_t>(c)] = &cards_[static_cast<size_t>(c)]->pw;
    input.in_prompt_ = false;
    try {
      if (want_beam) {
        NativeTreeMask eff_mask{};
        if (is_native_tree) {
          eff_mask = native_tree_;
        } else if (rlen >= 2 && rlen <= NativeTreeMask::kMaxNodes) {
          int8_t par[NativeTreeMask::kMaxNodes]{};
          par[0] = -1;
          for (int r = 1; r < rlen; ++r) par[r] = static_cast<int8_t>(r - 1);
          eff_mask = NativeTreeMask::from_parents(par, rlen);
        }
        int spine[NativeTreeMask::kMaxNodes]{};
        const int sp_len = eff_mask.rows > 0 ? pp2::extract_beam_spine(eff_mask, spine) : 0;
        const int max_span = is_native_tree ? (eff_mask.max_depth + 1) : rlen;
        const int base_depth = pearl.last_beam_depth > 0 ? pearl.last_beam_depth : draft_depth();
        const int d_pred = std::min({base_depth, draft_depth(),
                                     static_cast<int>(std::max<int64_t>(0, cap_ - p0 - max_span - 1))});
        const bool saved_match = (pearl.last_beam_slot == slot && pearl.last_beam_pos == p0 &&
                                  pearl.last_beam_anchor == tokens[0]);
        const bool gate_ok = pearl.gate.allow();
        pp2::PearlBeamPlan bplan{};
        if (rlen >= 2 && cur_sp.inv_temp == 0.f && d_pred > 0 && head_->spark->committed(slot) <= p0 &&
            p0 + max_span + d_pred <= 1048576 && gate_ok) {
          bplan = pp2::plan_beam_pearl(eff_mask, tokens, &pearl.last_beam_tree, saved_match, cfg_.vocab);
        }

        const bool allow_forest = cur_sp.inv_temp == 0.f && rlen >= 2 && !(input.kv_tier_ && input.kv_tier_->enabled()) &&
                                  gate_ok && ensure_forest_scratch();
        spark::MarkovBeamTree p1_tree{};
        bool have_p1_tree = false;
        int s1_lane = 0;
        int next_forest_lane = 1;

        if (forest_match.hit) {
          // Multi-Root SpecPP2-B1 HIT: extract winning subtree from Socket 0 forest lane into Stage 1 lane 1
          // (leaving Stage 1 lane 0 free for P1 DSpark!) and chain step t+2 on Socket 0 in lane^1!
          ++pearl.gate.p2_hits;
          ++pearl.forest_hits;
          if (forest_match.root_idx >= 0 && forest_match.root_idx < pp2::SpecForestPlan::kMaxRoots)
            ++pearl.forest_root_hits[static_cast<size_t>(forest_match.root_idx)];
          const int hit_lane = prev_forest.lane & 1;
          s1_lane = 1;
          next_forest_lane = hit_lane ^ 1;
          gather_forest_hit_stage0(forest_match);
          transfer_forest_hit(hit_lane, s1_lane, prev_forest, forest_match);

          // Launch P1 DSpark on Stage 1 lane 0 (disjoint from dst[1]!). DSparkGpu::submit commits step t's real
          // target features [committed..p0-1] before drafting, bounding feature lag strictly to 1 step while
          // enabling back-to-back continuous SpecPP2-B1 forest chaining (75-85% hit rate).
          if (bplan.valid && allow_forest) {
            head_->lane = 0;
            int64_t pos_p1[kMaxSlots]{};
            pos_p1[slot] = p0;
            recorded_ |= head_->spark->submit(*head_, wires, pos_p1, &slot, &bplan.submit_anchor, 1, d_pred);
            ++pearl.gate.launches;
            if (!head_->spark->beam_result(p1_tree, slot))
              throw std::runtime_error("DSpark wire timeout" + wire_captures());
            have_p1_tree = true;
          }
        } else {
          // Normal step or P2 miss (0 ms rollback cost): run P1 DSpark on Socket 1 under Socket-0 Stage 0.
          if (bplan.valid) {
            head_->lane = 0;
            int64_t pos_p1[kMaxSlots]{};
            pos_p1[slot] = p0;
            recorded_ |= head_->spark->submit(*head_, wires, pos_p1, &slot, &bplan.submit_anchor, 1, d_pred);
            ++pearl.gate.launches;
          }
          link_shared.wait_host_lane(0);
          input.head_->lane = 0;
          bind_src_sel(0);
          input.recorded_ = false;
          input.run_step(tokens, n, slots, seg_rows);
          recorded_ |= input.recorded_;
          if (bplan.valid) {
            if (!head_->spark->beam_result(p1_tree, slot))
              throw std::runtime_error("DSpark wire timeout" + wire_captures());
            have_p1_tree = true;
          }
          transfer_b1(0, 0);
          s1_lane = 0;
          next_forest_lane = 1;
        }

        if (have_p1_tree)
          pearl.arm_beam_ready(slot, p0 + bplan.leaf_depth + 1, bplan.leaf_row, bplan.direct_anchor, d_pred, p1_tree);

        pp2::SpecForestPlan next_forest{};
        if (allow_forest && (have_p1_tree || saved_match)) {
          next_forest = pp2::build_spec_forest(slot, p0, cap_, step_cap_, cfg_.vocab, eff_mask, tokens, bplan,
                                               have_p1_tree ? &p1_tree : nullptr, &pearl.last_beam_tree, saved_match,
                                               next_forest_lane);
        }

        const int consume_lane = forest_match.hit ? (prev_forest.lane & 1) : 0;
        auto run_s1_beam = [&] {
          pp_->handoff[consume_lane].consume();
          bind_lane_sel_b1(s1_lane);
          head_->lane = s1_lane;
          run_step(tokens, n, slots, seg_rows, true);
          if (each) each(0, n);
        };

        bool forest_ok = false;
        bool forest_rec = false;
        if (next_forest.valid) {
          ++pearl.gate.p2_launches;
          ++pearl.forest_launches;
          pp2::overlap(
              [&] {
                run_forest_stage0(next_forest, spine, sp_len, is_native_tree, forest_rec);
                forest_ok = true;
              },
              run_s1_beam);
          recorded_ |= forest_rec;
          if (forest_ok) pearl.arm_forest(std::move(next_forest));
        } else {
          run_s1_beam();
        }

        if (cur_sp.inv_temp == 0.f && rlen >= 1) {
          const auto picks = head_->tokens(0, n);
          int keep = 1;
          int last_node = 0;
          if (eff_mask.rows == n) {
            int path[NativeTreeMask::kMaxNodes]{};
            keep = pp2::greedy_tree_accept_path(eff_mask, tokens, picks.data(), path);
            if (keep >= 1) last_node = path[keep - 1];
          }
          pearl.observe_step(slot, keep, steady_now_ns());
          // Collapsed chain skips accept_tree_path's tree commit; resolve PEARL/forest hit here for draft_beam_tree.
          if (!is_native_tree && (pearl.beam_ready || pearl.forest_ready)) {
            const int32_t anchor = last_node < static_cast<int>(picks.size()) ? picks[static_cast<size_t>(last_node)] : -1;
            const bool hit_eos =
                cfg_.eos >= 0 && std::find(picks.begin(), picks.begin() + keep, cfg_.eos) != picks.begin() + keep;
            if (!hit_eos && anchor >= 0 && anchor < cfg_.vocab) {
              (void)pearl.resolve_beam_hit(slot, p0 + keep, last_node, anchor, /*min_nodes=*/4);
            } else {
              pearl.clear_beam_ready();
              pearl.clear_forest();
            }
          }
        }
        return;
      }

      // Linear B=1 PP2 PEARL (P1 concurrent Socket-1 multi-cand + continuous alternating-lane P2 lookahead).
      const int d_base = preview.depth > 0
                             ? preview.depth
                             : (pearl.last_lin_depth > 0 ? pearl.last_lin_depth : std::max(0, rlen - 1));
      const int d_pred = std::min(d_base, draft_depth());
      const float pred_cutoff = preview.depth > 0 ? preview.cutoff : 0.02f;

      std::vector<pp2::PearlCandidate> cands;
      std::vector<DraftRow> p1_rows;
      int s1_lane = 0;
      int consume_lane = 0;
      int next_p2_lane = 1;

      if (p2_hit) {
        // Linear P2 HIT: transfer pre-executed Stage-0 activations into Stage 1 lane 1 (disjoint from DSpark lane 0)
        // and continuously chain step t+2 in prev_p2_lane^1 under Stage 1!
        ++pearl.gate.p2_hits;
        pp2::commit_single_slot(input.pos_, input.seq_, slot, tokens, n);
        s1_lane = 1;
        consume_lane = prev_p2_lane;
        next_p2_lane = prev_p2_lane ^ 1;
        transfer_b1(consume_lane, s1_lane);
        if (cur_sp.inv_temp == 0.f && rlen >= 2 && d_pred > 0 &&
            head_->spark->committed(slot) <= p0 && p0 + rlen + d_pred < cap_ && p0 + rlen + d_pred <= 1048576 &&
            pearl.gate.allow()) {
          const bool last_match = (pearl.last_lin_slot == slot && pearl.last_lin_pos == p0 &&
                                   pearl.last_lin_anchor == tokens[0]);
          cands = pp2::build_linear_pearl_candidates(tokens, rlen, &pearl.last_lin_row, last_match, d_pred, cfg_.vocab,
                                                     head_->spark->committed(slot) == p0);
        }
        if (!cands.empty()) {
          head_->lane = 0;
          const int cc = static_cast<int>(cands.size());
          std::vector<int> cslots(static_cast<size_t>(cc), slot);
          std::vector<int32_t> canchors(static_cast<size_t>(cc));
          for (int i = 0; i < cc; ++i) canchors[static_cast<size_t>(i)] = cands[static_cast<size_t>(i)].anchor;
          int64_t pos_p1[kMaxSlots]{};
          pos_p1[slot] = p0;
          recorded_ |= head_->spark->submit(*head_, wires, pos_p1, cslots.data(), canchors.data(), cc, d_pred);
          ++pearl.gate.launches;
          p1_rows.resize(static_cast<size_t>(cc));
          if (!head_->spark->result(p1_rows.data(), cslots.data(), cc, d_pred))
            throw std::runtime_error("DSpark wire timeout" + wire_captures());
        }
      } else {
        if (cur_sp.inv_temp == 0.f && rlen >= 2 && d_pred > 0 &&
            head_->spark->committed(slot) <= p0 && p0 + rlen + d_pred < cap_ && p0 + rlen + d_pred <= 1048576 &&
            pearl.gate.allow()) {
          const bool last_match = (pearl.last_lin_slot == slot && pearl.last_lin_pos == p0 &&
                                   pearl.last_lin_anchor == tokens[0]);
          cands = pp2::build_linear_pearl_candidates(tokens, rlen, &pearl.last_lin_row, last_match, d_pred, cfg_.vocab,
                                                     head_->spark->committed(slot) == p0);
        }
        if (!cands.empty()) {
          head_->lane = 0;
          const int cc = static_cast<int>(cands.size());
          std::vector<int> cslots(static_cast<size_t>(cc), slot);
          std::vector<int32_t> canchors(static_cast<size_t>(cc));
          for (int i = 0; i < cc; ++i) canchors[static_cast<size_t>(i)] = cands[static_cast<size_t>(i)].anchor;
          int64_t pos_p1[kMaxSlots]{};
          pos_p1[slot] = p0;
          recorded_ |= head_->spark->submit(*head_, wires, pos_p1, cslots.data(), canchors.data(), cc, d_pred);
          ++pearl.gate.launches;
        }
        link_shared.wait_host_lane(0);
        input.head_->lane = 0;
        bind_src_sel(0);
        input.recorded_ = false;
        input.run_step(tokens, n, slots, seg_rows);
        recorded_ |= input.recorded_;
        if (!cands.empty()) {
          const int cc = static_cast<int>(cands.size());
          std::vector<int> cslots(static_cast<size_t>(cc), slot);
          p1_rows.resize(static_cast<size_t>(cc));
          if (!head_->spark->result(p1_rows.data(), cslots.data(), cc, d_pred))
            throw std::runtime_error("DSpark wire timeout" + wire_captures());
        }
        s1_lane = 0;
        consume_lane = 0;
        next_p2_lane = 1;
        transfer_b1(0, 0);
      }
      pp_->handoff[consume_lane].consume();
      bind_lane_sel_b1(s1_lane);

      std::vector<int32_t> p2_toks;
      int p2_seg = seg_rows;
      if (!cands.empty() && !p1_rows.empty() && !(input.kv_tier_ && input.kv_tier_->enabled())) {
        p2_toks = pp2::build_p2_tokens(cands[0], p1_rows[0], d_pred, pred_cutoff, cfg_.vocab);
        const int pn = static_cast<int>(p2_toks.size());
        p2_seg = seg_rows ? pn : 0;
        if (pn < 2 || pn > step_cap_ || p0 + rlen + pn > cap_ || (seg_rows > 0 && seg_rows != pn)) p2_toks.clear();
      }
      bool want_p2_keep = false;
      auto run_s1_and_decide = [&] {
        head_->lane = s1_lane;
        run_step(tokens, n, slots, seg_rows, true);
        if (each) each(0, n);
        if (cur_sp.inv_temp == 0.f && (rlen >= 2 || preview.depth > 0) && d_pred > 0) {
          const auto picks = head_->tokens(0, n);
          int keep = 1;
          while (keep < rlen && picks[static_cast<size_t>(keep - 1)] == tokens[keep]) ++keep;
          pearl.observe_step(slot, keep, steady_now_ns());
          const bool hit_eos =
              cfg_.eos >= 0 && std::find(picks.begin(), picks.begin() + keep, cfg_.eos) != picks.begin() + keep;
          const int64_t next_pos = pos_[slot] - rlen + keep;
          const int32_t anchor = picks[static_cast<size_t>(keep - 1)];
          if (!hit_eos && anchor >= 0 && anchor < cfg_.vocab && next_pos >= head_->spark->committed(slot) &&
              next_pos + d_pred < cap_ && next_pos + d_pred <= 1048576) {
            auto hit = pp2::match_linear_pearl_hit(cands, p1_rows, rlen, keep, anchor);
            if (hit.hit) {
              ++pearl.gate.hits;
              carry.arm_b1_pearl_lin(slot, anchor, next_pos, d_pred, std::move(hit.row));
              want_p2_keep = hit.full_p2;
            } else {
              int64_t next_positions[kMaxSlots]{};
              next_positions[slot] = next_pos;
              recorded_ |= head_->spark->submit(*head_, wires, next_positions, &slot, &anchor, 1, d_pred);
              carry.arm_b1_predraft(slot, anchor, next_pos, d_pred,
                                    [spark = head_->spark.get(), slot, d_pred](DraftRow &out) {
                                      return spark->result(&out, &slot, 1, d_pred);
                                    });
            }
          }
        }
      };
      if (!p2_toks.empty()) {
        ++pearl.gate.p2_launches;
        bool p2_ok = false;
        bool p2_enc_rec = false;
        pp2::overlap(
            [&] {
              link_shared.wait_host_lane(next_p2_lane);
              input.head_->lane = next_p2_lane;
              bind_src_sel(next_p2_lane);
              pp2::stage_single_slot(input.pos_, input.seq_, slot, p0 + rlen, [&] {
                input.recorded_ = false;
                input.run_step(p2_toks.data(), static_cast<int>(p2_toks.size()), &slot, p2_seg);
                p2_enc_rec = input.recorded_;
              });
              p2_ok = true;
            },
            run_s1_and_decide);
        recorded_ |= p2_enc_rec;
        if (p2_ok && want_p2_keep)
          pearl.arm_p2(slot, p0 + rlen, /*lane=*/next_p2_lane, /*is_window=*/false, p2_seg, std::move(p2_toks));
      } else {
        run_s1_and_decide();
      }
      return;
    } catch (...) {
      input.in_prompt_ = false;
      drain();
      throw;
    }
  }

  const int pred_width = draft_depth() ? preview.width : 1;
  const bool continuous = !prompt && pp_->continuous && count >= 2 &&
                          (!draft_depth() || (head_->spark && int(preview.lengths.size()) == count)) &&
                          (count + 1) / 2 * pred_width <= step_cap_;
  const bool had_step_carry = carry.mb0_staged && !carry.mb0_window;
  const bool same_mb0 = continuous && carry.same_mb0_step(slots, mb0_count, pos_, seg_rows);
  const bool primed = continuous && carry.matches_mb0(slots, mb0_count, pos_, tokens, seg_rows);
  const bool copy_primed = primed && carry.dst0_ready && !has_cross;
  if (continuous && had_step_carry) carry.observe_outcome(primed, same_mb0);
  if (primed) carry.commit(input.pos_, input.seq_);
  else {
    for (auto &h : pp_->handoff) h.discard_if_pending();
  }
  carry.clear_prediction();
  const bool allow_lookahead = continuous && !carry.should_skip_lookahead();
  bool encoder_recorded = false;
  bool staged_ok = false;
  bool dst0_ok = false;
  auto encode = [&](pp2::Chunk chunk) {
    const int ln = (chunk.begin / cap) & 1;
    link_shared.wait_host_lane(ln);
    input.head_->lane = ln;
    bind_src_sel(ln);
    input.recorded_ = false;
    input.run_step(tokens + chunk.begin, chunk.rows, slots + (seg_rows ? chunk.begin / seg_rows : 0), seg_rows);
    encoder_recorded |= input.recorded_;
  };
  auto bind_lane_sel = [&](int lane) {
    auto &link = *pp_->handoff[lane].link;
    if (link.cross.sel_sources.empty()) return;
    for (int c = 0; c < nc_; ++c) {
      for (size_t si = 0; si < link.cross.sel_sources.size(); ++si) {
        const int l = link.cross.sel_sources[si];
        auto &dst_sel = cards_[static_cast<size_t>(c)]->sel[static_cast<size_t>(l)];
        const auto &sb = link.lane_sel[lane][c][si];
        dst_sel.ids = sb.ids;
        dst_sel.n = sb.n;
        if (l == link.cross.cand_src) {
          dst_sel.blocks = sb.blocks;
          dst_sel.nblocks = sb.nblocks;
        }
      }
    }
  };
  PageTableSnapshot kv_pages;
  if (has_cross && native_tree_.rows == 0) {
    auto &link = *pp_->handoff[0].link;
    const int span_all = seg_rows ? seg_rows : n;
    for (int i = 0; i < count; ++i) {
      input.kv_tier_prepare_write(slots[i], pos_[slots[i]], span_all);
      kv_tier_prepare_write(slots[i], pos_[slots[i]], span_all);
    }
    for (const int l : link.cross.kv_sources) {
      const auto &src_kv0 = input.cards_[0]->kv[static_cast<size_t>(l)];
      const auto &dst_kv0 = cards_[0]->kv[static_cast<size_t>(l)];
      if (!dst_kv0.ik || (!dst_kv0.lat && !dst_kv0.lat_q))
        throw std::logic_error("deepseek41 PP2 Stage 1 missing crossed CSA KV cache for layer " + std::to_string(l));
      for (int i = 0; i < count; ++i) {
        kv_pages.add_range(src_kv0, input.prefix_page_row(l, slots[i]), input.kv_tier_.get(),
                           dst_kv0, prefix_page_row(l, slots[i]), kv_tier_.get(), l, slots[i], pos_[slots[i]], span_all);
      }
    }
  }
  auto copy = [&](pp2::Chunk chunk) {
    const int lane = (chunk.begin / cap) & 1;
    input.head_->lane = lane;
    auto &handoff = pp_->handoff[lane];
    auto &link = *handoff.link;
    std::vector<std::vector<PageSpan>> kv_spans;
    if (!link.cross.empty() && native_tree_.rows == 0) {
      const int *chunk_slots = slots + (seg_rows ? chunk.begin / seg_rows : 0);
      const int span = seg_rows ? seg_rows : chunk.rows;
      const int segs = chunk.rows / span;
      kv_spans.resize(link.cross.kv_sources.size());
      for (size_t ki = 0; ki < link.cross.kv_sources.size(); ++ki) {
        const int l = link.cross.kv_sources[ki];
        for (int i = 0; i < segs; ++i) {
          const int s = chunk_slots[i];
          const int64_t p0 = input.pos_[s] - span;
          kv_pages.collect_spans(l, s, p0, span, kv_spans[ki]);
        }
      }
    }
    std::array<uint32_t, pp2::ranks> seqs{};
    for (int r = 0; r < pp2::ranks; ++r) {
      auto &q = link.queue(r);
      sycl::event ev = q.memcpy(dst[lane].res(r), link.res(r), pp2::bytes(chunk.rows, cfg_.hidden));
      if (!link.cross.empty()) {
        if (native_tree_.rows == 0) {
          for (size_t ki = 0; ki < link.cross.kv_sources.size(); ++ki) {
            const int l = link.cross.kv_sources[ki];
            enqueue_kv_spans(q, input.cards_[r]->kv[static_cast<size_t>(l)], cards_[r]->kv[static_cast<size_t>(l)],
                             kv_spans[ki], ev);
          }
        }
        for (size_t si = 0; si < link.cross.sel_sources.size(); ++si) {
          const int l = link.cross.sel_sources[si];
          link.copy_sel_buf_to_buf(q, link.src_lane_sel[lane][r][si], link.lane_sel[lane][r][si], l, chunk.rows, ev);
        }
      }
      seqs[static_cast<size_t>(r)] = link.enqueue_flag_signal(lane, r, ev);
    }
    link.arm_device_flag_handoff(handoff, lane, seqs, stage1_err_words());
  };
  auto draft = [&](const auto &members, const auto &anchors, const auto &starts) {
    int64_t positions[kMaxSlots]{};
    for (size_t i = 0; i < members.size(); ++i) positions[members[i]] = starts[i];
    return gpu_draft(members, anchors, preview.depth, positions);
  };
  auto decode = [&](pp2::Chunk chunk, bool last) {
    head_->lane = (chunk.begin / cap) & 1;
    pp_->handoff[head_->lane].consume();
    bind_lane_sel(head_->lane);
    const bool project = all_heads || last;
    auto run = [&] {
      run_step(tokens + chunk.begin, chunk.rows, slots + (seg_rows ? chunk.begin / seg_rows : 0), seg_rows, project);
    };
    if (seg_rows && !last) {
      // Graphs are keyed by lane and segment width. Keep the output
      // address stable even when a host request joins a greedy batch.
      std::array<float *, pp2::ranks> prefix;
      for (int c = 0; c < nc_; ++c) prefix[c] = cards_[c]->prefix_logits;
      pp2::with_logits(*head_, prefix, run);
      pp_->prefix = head_->tokens(0, chunk.rows);
      if (allow_lookahead)
        carry.predict(slots, count, pos_, cap_, tokens, seg_rows, pp_->prefix, preview.lengths,
                      preview.depth, pred_width, preview.cutoff, cfg_.eos, draft);
    } else {
      run();
      // DSpark uses lane zero for scratch. Keep the next first half
      // on the sender until the second draft has finished.
      if (carry.width && preview.depth) {
        carry.predict(slots, count, pos_, cap_, tokens + chunk.begin, seg_rows, head_->tokens(0, chunk.rows),
                      preview.lengths, preview.depth, pred_width, preview.cutoff, cfg_.eos, draft, true);
      }
    }
    if (each && project) each(chunk.begin, chunk.rows);
  };
  const bool ce0_overlapped = !head_->spark && !has_cross;
  auto tail = [&] {
    link_shared.wait_host_lane(0);
    input.head_->lane = 0;
    bind_src_sel(0);
    carry.stage(input.pos_, input.seq_, [&](const auto *ids, int rows, const int *members, int width) {
      input.recorded_ = false;
      input.run_step(ids, rows, members, width);
      encoder_recorded |= input.recorded_;
    });
    staged_ok = true;
    if (ce0_overlapped) {
      auto &h0 = pp_->handoff[0];
      auto &lk = *h0.link;
      std::array<uint32_t, pp2::ranks> seqs{};
      const int carry_rows = static_cast<int>(carry.tokens.size());
      for (int r = 0; r < pp2::ranks; ++r) {
        auto &q = lk.queue(r);
        sycl::event ev = q.memcpy(dst[0].res(r), lk.res(r), pp2::bytes(carry_rows, cfg_.hidden));
        seqs[static_cast<size_t>(r)] = lk.enqueue_flag_signal(0, r, ev);
      }
      lk.arm_device_flag_handoff(h0, 0, seqs, stage1_err_words());
      dst0_ok = true;
    }
  };
  input.in_prompt_ = prompt;
  try {
    pp2::pipeline(n, cap, encode, copy, [&](pp2::Chunk chunk, auto next) {
      const bool last = chunk.begin + chunk.rows == n;
      if (!last || carry.has_step_plan()) pp2::overlap(next, [&] { decode(chunk, last); });
      else decode(chunk, last);
    }, primed, tail, copy_primed);
    if (carry.has_step_plan()) {
      carry.mb0_staged = staged_ok;
      carry.dst0_ready = dst0_ok;
    }
    recorded_ |= encoder_recorded;
  } catch (...) {
    input.in_prompt_ = false;
    drain();
    throw;
  }
  input.in_prompt_ = false;
}

void Model::pipeline_window(const BatchWindow &win) {
  if (aba_) return aba_step(nullptr, 0, nullptr, 0, false, true, {}, &win);
  auto &input = pp_->encoder;
  auto &link0 = *pp_->handoff[0].link;
  const bool has_cross = !link0.cross.empty();
  pp_->prefix.clear();
  const auto preview = std::exchange(pp_->preview, {});
  input.in_prompt_ = false;
  input.recorded_ = false;

  PageTableSnapshot kv_pages;
  if (has_cross) {
    for (const auto &seg : win.segments) {
      input.kv_tier_prepare_write(seg.slot, seg.pos0, seg.rows);
      kv_tier_prepare_write(seg.slot, seg.pos0, seg.rows);
    }
    for (const int l : link0.cross.kv_sources) {
      const auto &src_kv0 = input.cards_[0]->kv[static_cast<size_t>(l)];
      const auto &dst_kv0 = cards_[0]->kv[static_cast<size_t>(l)];
      if (!dst_kv0.ik || (!dst_kv0.lat && !dst_kv0.lat_q))
        throw std::logic_error("deepseek41 PP2 Stage 1 missing crossed CSA KV cache for layer " + std::to_string(l));
      for (const auto &seg : win.segments) {
        kv_pages.add_range(src_kv0, input.prefix_page_row(l, seg.slot), input.kv_tier_.get(),
                           dst_kv0, prefix_page_row(l, seg.slot), kv_tier_.get(), l, seg.slot, seg.pos0, seg.rows);
      }
    }
  }
  auto stage1_err_words = [&]() {
    std::array<uint32_t *, pp2::ranks> ew{};
    for (int r = 0; r < pp2::ranks; ++r) ew[static_cast<size_t>(r)] = cards_[static_cast<size_t>(r)]->err;
    return ew;
  };
  auto bind_src_sel = [&](int lane) {
    if (link0.cross.sel_sources.empty() || link0.src_lane_sel[0][0].empty()) return;
    const int ln = lane & 1;
    for (int r = 0; r < pp2::ranks; ++r) {
      for (size_t si = 0; si < link0.cross.sel_sources.size(); ++si) {
        const int l = link0.cross.sel_sources[si];
        auto &sel = input.cards_[static_cast<size_t>(r)]->sel[static_cast<size_t>(l)];
        const auto &sb = link0.src_lane_sel[ln][r][si];
        sel.ids = sb.ids;
        sel.n = sb.n;
        if (l == link0.cross.cand_src) {
          sel.blocks = sb.blocks;
          sel.nblocks = sb.nblocks;
        }
      }
    }
  };
  auto bind_lane_sel = [&](int lane) {
    auto &link = *pp_->handoff[lane].link;
    if (link.cross.sel_sources.empty()) return;
    for (int c = 0; c < nc_; ++c) {
      for (size_t si = 0; si < link.cross.sel_sources.size(); ++si) {
        const int l = link.cross.sel_sources[si];
        auto &dst_sel = cards_[static_cast<size_t>(c)]->sel[static_cast<size_t>(l)];
        const auto &sb = link.lane_sel[lane][c][si];
        dst_sel.ids = sb.ids;
        dst_sel.n = sb.n;
        if (l == link.cross.cand_src) {
          dst_sel.blocks = sb.blocks;
          dst_sel.nblocks = sb.nblocks;
        }
      }
    }
  };
  auto transfer_win = [&](int src_lane, int dst_sel_lane, Receiver &dst_lane, const BatchWindow &mb) {
    input.head_->lane = src_lane;
    auto &handoff = pp_->handoff[src_lane];
    auto &link = *handoff.link;
    std::vector<std::vector<PageSpan>> kv_spans;
    if (!link.cross.empty()) {
      kv_spans.resize(link.cross.kv_sources.size());
      for (size_t ki = 0; ki < link.cross.kv_sources.size(); ++ki) {
        const int l = link.cross.kv_sources[ki];
        for (const auto &seg : mb.segments) {
          kv_pages.collect_spans(l, seg.slot, seg.pos0, seg.rows, kv_spans[ki]);
        }
      }
    }
    std::array<uint32_t, pp2::ranks> seqs{};
    for (int r = 0; r < pp2::ranks; ++r) {
      auto &q = link.queue(r);
      sycl::event ev = q.memcpy(dst_lane.res(r), link.res(r), pp2::bytes(mb.bucket_rows, cfg_.hidden));
      if (!link.cross.empty()) {
        for (size_t ki = 0; ki < link.cross.kv_sources.size(); ++ki) {
          const int l = link.cross.kv_sources[ki];
          enqueue_kv_spans(q, input.cards_[r]->kv[static_cast<size_t>(l)], cards_[r]->kv[static_cast<size_t>(l)],
                           kv_spans[ki], ev);
        }
        for (size_t si = 0; si < link.cross.sel_sources.size(); ++si) {
          const int l = link.cross.sel_sources[si];
          link.copy_sel_buf_to_buf(q, link.src_lane_sel[src_lane][r][si], link.lane_sel[dst_sel_lane][r][si],
                                   l, mb.bucket_rows, ev);
        }
      }
      seqs[static_cast<size_t>(r)] = link.enqueue_flag_signal(src_lane, r, ev);
    }
    link.arm_device_flag_handoff(handoff, src_lane, seqs, stage1_err_words());
  };

  // Zero-bubble inter-step 1F-1B overlap over multi-slot BatchWindows (bare, coarse-bucket, and heterogeneous DSpark):
  //   Startup step 0:  S0(MB0_0) -> [S0(MB1_0) || S1(MB0_0)] -> [S0(MB0_1) || S1(MB1_0)]
  //   Steady step t>0:              [S0(MB1_t) || S1(MB0_t)] -> [S0(MB0_t+1) || S1(MB1_t)]
  if (win.segments.size() >= 2 && cards_[0]->prefix_logits != nullptr) {
    const int count = static_cast<int>(win.segments.size());
    std::vector<int> win_slots(static_cast<size_t>(count));
    std::vector<int> seg_counts(static_cast<size_t>(count));
    int max_seg_rows = 1;
    for (int i = 0; i < count; ++i) {
      win_slots[static_cast<size_t>(i)] = win.segments[static_cast<size_t>(i)].slot;
      seg_counts[static_cast<size_t>(i)] = win.segments[static_cast<size_t>(i)].rows;
      max_seg_rows = std::max(max_seg_rows, seg_counts[static_cast<size_t>(i)]);
    }
    const int split = pp2_split_window_segments(seg_counts.data(), count);
    const bool coarse_tail = win.has_masked_tail();
    const BatchWindow mb0 = slice_batch_window(win, 0, static_cast<size_t>(split), coarse_tail, step_cap_);
    const BatchWindow mb1 = slice_batch_window(win, static_cast<size_t>(split), win.segments.size(), coarse_tail, step_cap_);
    Receiver dst[2];
    for (int lane = 0; lane < 2; ++lane) {
      head_->lane = lane;
      for (int c = 0; c < nc_; ++c) dst[lane].data[c] = head_->res(c);
    }

    auto &carry = pp_->carry;
    const bool continuous = pp_->continuous && mb0.active_rows > 0 && mb1.active_rows > 0 &&
                            (!draft_depth() || head_->spark != nullptr);
    const bool had_win_carry = carry.mb0_staged && carry.mb0_window;
    const bool same_mb0 = continuous && carry.same_mb0_window(mb0);
    const bool primed = continuous && carry.matches_window(mb0);
    const bool copy_primed = primed && carry.dst0_ready && !has_cross;
    if (continuous && had_win_carry) carry.observe_outcome(primed, same_mb0);
    if (primed) carry.commit(input.pos_, input.seq_);
    else {
      for (auto &h : pp_->handoff) h.discard_if_pending();
    }
    carry.clear_prediction();
    const bool allow_lookahead = continuous && !carry.should_skip_lookahead();

    const int pred_depth = preview.depth > 0
                               ? std::min(preview.depth, draft_depth())
                               : (head_->spark && draft_depth() > 0 && max_seg_rows > 1
                                      ? std::min(draft_depth(), max_seg_rows - 1)
                                      : 0);
    const float pred_cutoff = preview.depth > 0 ? preview.cutoff : 0.02f;
    std::vector<int32_t> mb0_toks(static_cast<size_t>(mb0.active_rows));
    for (int r = 0; r < mb0.active_rows; ++r) mb0_toks[static_cast<size_t>(r)] = mb0.rows[static_cast<size_t>(r)].token;
    std::vector<int32_t> mb1_toks(static_cast<size_t>(mb1.active_rows));
    for (int r = 0; r < mb1.active_rows; ++r) mb1_toks[static_cast<size_t>(r)] = mb1.rows[static_cast<size_t>(r)].token;
    auto draft = [&](const auto &members, const auto &anchors, const auto &starts) {
      int64_t positions[kMaxSlots]{};
      for (size_t i = 0; i < members.size(); ++i) positions[members[i]] = starts[i];
      return gpu_draft(members, anchors, pred_depth, positions);
    };
    bool encoder_recorded = false;
    try {
      if (!primed) {
        link0.wait_host_lane(0);
        input.head_->lane = 0;
        bind_src_sel(0);
        input.recorded_ = false;
        input.run_window(mb0, true);
        encoder_recorded |= input.recorded_;
      }
      if (!copy_primed) transfer_win(0, 0, dst[0], mb0);

      // Span A: Stage 0 encodes & transfers MB1_t concurrently while Stage 1 decodes MB0_t (+ predicts MB0_{t+1}).
      pp2::overlap(
          [&] {
            link0.wait_host_lane(1);
            input.head_->lane = 1;
            bind_src_sel(1);
            input.recorded_ = false;
            input.run_window(mb1, true);
            encoder_recorded |= input.recorded_;
            transfer_win(1, 1, dst[1], mb1);
          },
          [&] {
            head_->lane = 0;
            pp_->handoff[0].consume();
            bind_lane_sel(0);
            std::array<float *, pp2::ranks> prefix;
            for (int c = 0; c < nc_; ++c) prefix[static_cast<size_t>(c)] = cards_[static_cast<size_t>(c)]->prefix_logits;
            pp2::with_logits(*head_, prefix, [&] { run_window(mb0, true); });
            pp_->prefix = head_->tokens(0, mb0.active_rows);
            if (allow_lookahead) {
              carry.predict_window(win_slots.data(), seg_counts.data(), count, split, pos_, cap_, mb0_toks.data(),
                                   pp_->prefix, pred_depth, coarse_tail, step_cap_, pred_cutoff, cfg_.eos, draft,
                                   coarse_step_bucket, false);
            }
          });

      // Span B: Stage 0 pre-encodes MB0_{t+1} concurrently while Stage 1 decodes MB1_t (+ predicts MB1_{t+1} drafts).
      if (carry.has_window_plan()) {
        const BatchWindow next_mb0 = build_carry_window(carry);
        const bool ce0_overlapped = !head_->spark && !has_cross;
        bool staged_ok = false;
        bool dst0_ok = false;
        pp2::overlap(
            [&] {
              link0.wait_host_lane(0);
              input.head_->lane = 0;
              bind_src_sel(0);
              carry.stage_window(input.pos_, input.seq_, [&] {
                input.recorded_ = false;
                input.run_window(next_mb0, true);
                encoder_recorded |= input.recorded_;
              });
              staged_ok = true;
              if (ce0_overlapped) {
                transfer_win(0, 0, dst[0], next_mb0);
                dst0_ok = true;
              }
            },
            [&] {
              head_->lane = 1;
              pp_->handoff[1].consume();
              bind_lane_sel(1);
              run_window(mb1, true);
              if (carry.draft_depth_used > 0) {
                const auto mb1_picks = head_->tokens(0, mb1.active_rows);
                carry.predict_window(win_slots.data(), seg_counts.data(), count, split, pos_, cap_, mb1_toks.data(),
                                     mb1_picks, carry.draft_depth_used, coarse_tail, step_cap_, pred_cutoff, cfg_.eos,
                                     draft, coarse_step_bucket, true);
              }
            });
        carry.mb0_staged = staged_ok;
        carry.dst0_ready = dst0_ok;
      } else {
        head_->lane = 1;
        pp_->handoff[1].consume();
        bind_lane_sel(1);
        run_window(mb1, true);
      }
      recorded_ |= encoder_recorded;
    } catch (...) {
      drain();
      throw;
    }
    return;
  }

  if (win.segments.size() == 1 && pp_->continuous && head_->spark && !head_->spark->beam_tree_enabled()) {
    const auto &seg = win.segments[0];
    const int slot = seg.slot;
    const int rlen = seg.rows;
    const int64_t p0 = pos_[slot];
    std::vector<int32_t> toks(static_cast<size_t>(rlen));
    for (int r = 0; r < rlen; ++r) toks[static_cast<size_t>(r)] = win.rows[static_cast<size_t>(r)].token;
    const auto cur_sp = (slot >= 0 && slot < spark::markov_max_slots)
                            ? spark::active_slot_sample_params()[static_cast<size_t>(slot)]
                            : spark::MarkovSampleParams{};
    auto &carry = pp_->carry;
    auto &pearl = carry.pearl;
    const bool p2_hit = !win.has_masked_tail() &&
                        pearl.matches_p2(slot, p0, toks.data(), rlen, /*is_window=*/true, /*seg_rows=*/1);
    const int prev_win_p2_lane = pearl.p2_lane & 1;
    carry.clear_prediction();
    for (auto &h : pp_->handoff) h.discard_if_pending();
    Receiver dst0;
    head_->lane = 0;
    for (int c = 0; c < nc_; ++c) dst0.data[c] = head_->res(c);
    std::array<const kernels::PairWire *, 8> wires{};
    for (int c = 0; c < nc_; ++c) wires[static_cast<size_t>(c)] = &cards_[static_cast<size_t>(c)]->pw;
    const int d_base = preview.depth > 0
                           ? preview.depth
                           : (pearl.last_lin_depth > 0 ? pearl.last_lin_depth : std::max(0, rlen - 1));
    const int d_pred = std::min(d_base, draft_depth());
    const float pred_cutoff = preview.depth > 0 ? preview.cutoff : 0.02f;
    try {
      if (p2_hit) {
        ++pearl.gate.p2_hits;
        pp2::commit_single_slot(input.pos_, input.seq_, slot, toks.data(), rlen);
        transfer_win(prev_win_p2_lane, 0, dst0, win);
        pp_->handoff[prev_win_p2_lane].consume();
        bind_lane_sel(0);
        head_->lane = 0;
        run_window(win, true);
        if (cur_sp.inv_temp == 0.f && (rlen >= 2 || preview.depth > 0) && d_pred > 0) {
          const auto picks = head_->tokens(0, rlen);
          int keep = 1;
          while (keep < rlen && picks[static_cast<size_t>(keep - 1)] == toks[static_cast<size_t>(keep)]) ++keep;
          pearl.observe_step(slot, keep, steady_now_ns());
          const bool hit_eos =
              cfg_.eos >= 0 && std::find(picks.begin(), picks.begin() + keep, cfg_.eos) != picks.begin() + keep;
          const int64_t next_pos = pos_[slot] - rlen + keep;
          const int32_t anchor = picks[static_cast<size_t>(keep - 1)];
          if (!hit_eos && anchor >= 0 && anchor < cfg_.vocab && next_pos >= head_->spark->committed(slot) &&
              next_pos + d_pred < cap_ && next_pos + d_pred <= 1048576) {
            int64_t next_positions[kMaxSlots]{};
            next_positions[slot] = next_pos;
            recorded_ |= head_->spark->submit(*head_, wires, next_positions, &slot, &anchor, 1, d_pred);
            carry.arm_b1_predraft(slot, anchor, next_pos, d_pred,
                                  [spark = head_->spark.get(), slot, d_pred](DraftRow &out) {
                                    return spark->result(&out, &slot, 1, d_pred);
                                  });
          }
        }
        return;
      }

      std::vector<pp2::PearlCandidate> cands;
      std::vector<DraftRow> p1_rows;
      if (cur_sp.inv_temp == 0.f && rlen >= 2 && d_pred > 0 && !pearl.current_step_from_pearl &&
          head_->spark->committed(slot) <= p0 && p0 + rlen + d_pred < cap_ && p0 + rlen + d_pred <= 1048576 &&
          pearl.gate.allow()) {
        const bool last_match = (pearl.last_lin_slot == slot && pearl.last_lin_pos == p0 &&
                                 pearl.last_lin_anchor == toks[0]);
        cands = pp2::build_linear_pearl_candidates(toks.data(), rlen, &pearl.last_lin_row, last_match, d_pred,
                                                   cfg_.vocab, head_->spark->committed(slot) == p0);
      }
      if (!cands.empty()) {
        const int cc = static_cast<int>(cands.size());
        std::vector<int> cslots(static_cast<size_t>(cc), slot);
        std::vector<int32_t> canchors(static_cast<size_t>(cc));
        for (int i = 0; i < cc; ++i) canchors[static_cast<size_t>(i)] = cands[static_cast<size_t>(i)].anchor;
        int64_t pos_p1[kMaxSlots]{};
        pos_p1[slot] = p0;
        recorded_ |= head_->spark->submit(*head_, wires, pos_p1, cslots.data(), canchors.data(), cc, d_pred);
        ++pearl.gate.launches;
      }
      link0.wait_host_lane(0);
      input.head_->lane = 0;
      bind_src_sel(0);
      input.recorded_ = false;
      input.run_window(win, true);
      recorded_ |= input.recorded_;
      if (!cands.empty()) {
        const int cc = static_cast<int>(cands.size());
        std::vector<int> cslots(static_cast<size_t>(cc), slot);
        p1_rows.resize(static_cast<size_t>(cc));
        if (!head_->spark->result(p1_rows.data(), cslots.data(), cc, d_pred))
          throw std::runtime_error("DSpark wire timeout" + wire_captures());
      }
      transfer_win(0, 0, dst0, win);
      pp_->handoff[0].consume();
      bind_lane_sel(0);

      std::vector<int32_t> p2_toks;
      if (!cands.empty() && !p1_rows.empty() && !win.has_masked_tail() && !(input.kv_tier_ && input.kv_tier_->enabled())) {
        p2_toks = pp2::build_p2_tokens(cands[0], p1_rows[0], d_pred, pred_cutoff, cfg_.vocab);
        const int pn = static_cast<int>(p2_toks.size());
        if (pn < 2 || pn > step_cap_ || p0 + rlen + pn > cap_) p2_toks.clear();
      }
      bool want_p2_keep = false;
      auto run_s1_and_decide = [&] {
        head_->lane = 0;
        run_window(win, true);
        if (cur_sp.inv_temp == 0.f && (rlen >= 2 || preview.depth > 0) && d_pred > 0) {
          const auto picks = head_->tokens(0, rlen);
          int keep = 1;
          while (keep < rlen && picks[static_cast<size_t>(keep - 1)] == toks[static_cast<size_t>(keep)]) ++keep;
          pearl.observe_step(slot, keep, steady_now_ns());
          const bool hit_eos =
              cfg_.eos >= 0 && std::find(picks.begin(), picks.begin() + keep, cfg_.eos) != picks.begin() + keep;
          const int64_t next_pos = pos_[slot] - rlen + keep;
          const int32_t anchor = picks[static_cast<size_t>(keep - 1)];
          if (!hit_eos && anchor >= 0 && anchor < cfg_.vocab && next_pos >= head_->spark->committed(slot) &&
              next_pos + d_pred < cap_ && next_pos + d_pred <= 1048576) {
            auto hit = pp2::match_linear_pearl_hit(cands, p1_rows, rlen, keep, anchor);
            if (hit.hit) {
              ++pearl.gate.hits;
              carry.arm_b1_pearl_lin(slot, anchor, next_pos, d_pred, std::move(hit.row));
              want_p2_keep = hit.full_p2;
            } else {
              int64_t next_positions[kMaxSlots]{};
              next_positions[slot] = next_pos;
              recorded_ |= head_->spark->submit(*head_, wires, next_positions, &slot, &anchor, 1, d_pred);
              carry.arm_b1_predraft(slot, anchor, next_pos, d_pred,
                                    [spark = head_->spark.get(), slot, d_pred](DraftRow &out) {
                                      return spark->result(&out, &slot, 1, d_pred);
                                    });
            }
          }
        }
      };
      if (!p2_toks.empty()) {
        BatchWindow next_win;
        const int pn = static_cast<int>(p2_toks.size());
        next_win.segments.push_back({slot, 0, 0, pn, p0 + rlen});
        next_win.rows.reserve(static_cast<size_t>(pn));
        for (int j = 0; j < pn; ++j) next_win.rows.push_back({slot, p0 + rlen + j, p2_toks[static_cast<size_t>(j)], 0, j});
        next_win.active_rows = pn;
        next_win.bucket_rows = pn;
        next_win.pos_need = std::max<int64_t>(p0 + rlen + pn, pn);
        ++pearl.gate.p2_launches;
        bool p2_ok = false;
        bool p2_enc_rec = false;
        pp2::overlap(
            [&] {
              link0.wait_host_lane(1);
              input.head_->lane = 1;
              bind_src_sel(1);
              pp2::stage_single_slot(input.pos_, input.seq_, slot, p0 + rlen, [&] {
                input.recorded_ = false;
                input.run_window(next_win, true);
                p2_enc_rec = input.recorded_;
              });
              p2_ok = true;
            },
            run_s1_and_decide);
        recorded_ |= p2_enc_rec;
        if (p2_ok && want_p2_keep)
          pearl.arm_p2(slot, p0 + rlen, /*lane=*/1, /*is_window=*/true, /*seg_rows=*/1, std::move(p2_toks));
      } else {
        run_s1_and_decide();
      }
      return;
    } catch (...) {
      drain();
      throw;
    }
  }

  pp_->carry.clear_prediction();
  for (auto &h : pp_->handoff) h.discard_if_pending();
  Receiver dst0;
  link0.wait_host_lane(0);
  input.head_->lane = 0;
  bind_src_sel(0);
  head_->lane = 0;
  for (int c = 0; c < nc_; ++c) dst0.data[c] = head_->res(c);
  try {
    input.run_window(win, true);
    transfer_win(0, 0, dst0, win);
    pp_->handoff[0].consume();
    bind_lane_sel(0);
    run_window(win, true);
    recorded_ |= input.recorded_;
  } catch (...) {
    drain();
    throw;
  }
}

}  // namespace xenithium::arch::deepseek41
