#include "xenithium/arch/deepseek41/model.hpp"
#include "xenithium/arch/deepseek41/prompt_stream.hpp"
#include "xenithium/arch/deepseek41/warm_hold.hpp"

#include <algorithm>
#include <bitset>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <thread>
#include <type_traits>

#include <unistd.h>

#include "attn_host.hpp"
#include "dspark_schedule.hpp"
#include "head.hpp"
#include "engram_table.hpp"
#include "model_internal.hpp"
#include "csa_kv_tier_rt.hpp"
#include "xenithium/arch/deepseek41/prefix_cache.hpp"
#include "step_graph.hpp"
#include "xenithium/arch/common/iq_expert_store.hpp"
#include "xenithium/arch/deepseek41/engram_table.hpp"
#include "xenithium/arch/deepseek41/dspark.hpp"
#include "xenithium/kernels/attention/csa_index.hpp"
#include "xenithium/kernels/comm/wait_bound.hpp"
#include "xenithium/kernels/rows.hpp"
#include "xenithium/load/dense_store.hpp"
#include "xenithium/model/arch.hpp"
#include "xenithium/model/config.hpp"
#include "xenithium/model/gguf.hpp"
#include "xenithium/model/route_counts.hpp"
#include "xenithium/rt/l0.hpp"
#include "xenithium/util/env.hpp"
#include "xenithium/util/host_mem.hpp"
#include "xenithium/util/json.hpp"

#include <map>
#include <mutex>
#include <unordered_map>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/oneapi/backend/level_zero.hpp>

namespace {
std::mutex g_intra_ipc_mu;
std::unordered_map<const void *, std::vector<ze_ipc_mem_handle_t>> g_intra_ipc;

void *alloc_intra_socket_mailbox(xenithium::Fabric &fab, const void *owner, int c, int nc, size_t bytes) {
  if (nc == 4) return fab.alloc_mailbox(static_cast<size_t>(c), bytes, false);
  if (nc != 8) return fab.alloc_mailbox(static_cast<size_t>(c), bytes, true);
  void *p = fab.alloc(static_cast<size_t>(c), bytes);
  ze_context_handle_t zctx = sycl::get_native<sycl::backend::ext_oneapi_level_zero>(fab.sycl_context());
  const int sock = (c / 4) * 4;
  for (int o = sock; o < sock + 4; ++o) {
    if (o == c) continue;
    if (zeContextMakeMemoryResident(zctx, fab.ze_device(static_cast<size_t>(o)), p, bytes) != ZE_RESULT_SUCCESS) {
      fab.release(p);
      throw std::runtime_error("tp8: zeContextMakeMemoryResident failed for intra-socket mailbox");
    }
  }
  ze_ipc_mem_handle_t h{};
  if (zeMemGetIpcHandle(zctx, p, &h) != ZE_RESULT_SUCCESS) {
    fab.release(p);
    throw std::runtime_error("tp8: zeMemGetIpcHandle failed for intra-socket mailbox");
  }
  std::lock_guard<std::mutex> lk(g_intra_ipc_mu);
  g_intra_ipc[owner].push_back(h);
  return p;
}

void release_intra_socket_ipc(xenithium::Fabric &fab, const void *owner) {
  std::vector<ze_ipc_mem_handle_t> hs;
  {
    std::lock_guard<std::mutex> lk(g_intra_ipc_mu);
    auto it = g_intra_ipc.find(owner);
    if (it != g_intra_ipc.end()) {
      hs = std::move(it->second);
      g_intra_ipc.erase(it);
    }
  }
  if (!hs.empty()) {
    ze_context_handle_t zctx = sycl::get_native<sycl::backend::ext_oneapi_level_zero>(fab.sycl_context());
    for (const auto &h : hs) (void)zeMemPutIpcHandle(zctx, h);
  }
}

void ready_hop3_peer_copies(xenithium::Fabric &fab, std::array<float *, 8> &pbuf, std::array<float *, 8> *mbuf = nullptr) {
  for (int c = 0; c < 8; ++c) fab.compute(static_cast<size_t>(c)).wait();
  for (int c = 0; c < 8; ++c) {
    const int p = c ^ 4;
    void *tmp = fab.alloc(static_cast<size_t>(c), 64);
    auto &q = fab.compute(static_cast<size_t>(c));
    q.memcpy(tmp, pbuf[static_cast<size_t>(p)], 64).wait();
    q.memcpy(pbuf[static_cast<size_t>(p)], tmp, 64).wait();
    if (mbuf) {
      q.memcpy(tmp, (*mbuf)[p], 64).wait();
      q.memcpy((*mbuf)[p], tmp, 64).wait();
    }
    fab.release(tmp);
  }
}
}  // namespace

namespace xenithium::kernels {
decltype(pair_reduce_mhc_post_pre) moe_reduce_mhc_post_pre;
}

namespace xenithium::arch::deepseek41 {

namespace k = xenithium::kernels;
namespace esimd = sycl::ext::intel::esimd;
using bf16 = sycl::ext::oneapi::bfloat16;

// External-linkage SYCL/ESIMD kernel tags and POD arguments for single-launch multi-layer native tree KV commit.
template <k::CsaKvFmt FMT>
struct DsNativeTreeWinGatherK;
struct DsNativeTreeRowGatherK;

struct NativeTreeWinLayerDesc {
  uint8_t *dst_lat = nullptr;
  const uint8_t *src_lat = nullptr;
  uint16_t *dst_sc = nullptr;
  const uint16_t *src_sc = nullptr;
  int32_t ring_rows = 0;
  int32_t pad = 0;
};
static_assert(sizeof(NativeTreeWinLayerDesc) == 40 && alignof(NativeTreeWinLayerDesc) == 8 &&
                  std::is_trivially_copyable_v<NativeTreeWinLayerDesc>,
              "NativeTreeWinLayerDesc host/device ABI mismatch");

// Scalar-register packed path[0..63] (64 bytes, 8 uint64_t words): avoids H2D copies, local-array allocas, and llvm.fshl.
struct NativeTreePath64 {
  uint64_t w0 = 0, w1 = 0, w2 = 0, w3 = 0, w4 = 0, w5 = 0, w6 = 0, w7 = 0;
  static NativeTreePath64 pack(const int *path, int n) {
    NativeTreePath64 p{};
    for (int j = 0; j < n && j < k::kCsaMaxRows; ++j) {
      const uint64_t bits = static_cast<uint64_t>(static_cast<uint8_t>(path[j])) << ((j & 7) * 8);
      uint64_t &dst = (j < 32)
                          ? ((j < 16) ? ((j < 8) ? p.w0 : p.w1) : ((j < 24) ? p.w2 : p.w3))
                          : ((j < 48) ? ((j < 40) ? p.w4 : p.w5) : ((j < 56) ? p.w6 : p.w7));
      dst |= bits;
    }
    return p;
  }
  uint32_t get(int j) const {
    const uint64_t w = (j < 32)
                           ? ((j < 16) ? ((j < 8) ? w0 : w1) : ((j < 24) ? w2 : w3))
                           : ((j < 48) ? ((j < 40) ? w4 : w5) : ((j < 56) ? w6 : w7));
    const uint32_t half = (j & 4) ? static_cast<uint32_t>(w >> 32) : static_cast<uint32_t>(w);
    return (half >> ((j & 3) * 8)) & 0xffu;
  }
};
static_assert(std::is_trivially_copyable_v<NativeTreePath64>, "NativeTreePath64 must be trivially copyable");

namespace {

double since_s(std::chrono::steady_clock::time_point t0) {
  return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}
double since_ms(std::chrono::steady_clock::time_point t0) { return since_s(t0) * 1e3; }

constexpr double kGiB = 1073741824.0;

std::string grouped(uint64_t v) {  // 172032 -> "172,032"
  std::string s = std::to_string(v);
  for (int i = static_cast<int>(s.size()) - 3; i > 0; i -= 3) s.insert(static_cast<size_t>(i), ",");
  return s;
}

// A launch's device span (ms); 0 for an event without profiling info (a part that did not launch).
double span_ms(const sycl::event &e) {
  try {
    namespace ep = sycl::info::event_profiling;
    const uint64_t s = e.get_profiling_info<ep::command_start>();
    const uint64_t t = e.get_profiling_info<ep::command_end>();
    return t > s ? static_cast<double>(t - s) * 1e-6 : 0.0;
  } catch (const sycl::exception &) {
    return 0;
  }
}

enum KprofCat : int {
  kKprofHead = 0,
  kKprofMhc = 1,
  kKprofEngram = 2,
  kKprofAttnSlot = 3,
  kKprofMoeSlot = 4,
  kKprofCats = 5,
};

struct KprofRun {
  std::vector<std::pair<int, sycl::event>> marks;
  std::vector<k::CsaEvents> csa_prep;
  std::vector<k::CsaIndexEvents> csa_idx;
  std::vector<k::CsaEvents> csa_dec;
  std::vector<k::MoeEvents> moe;
};

thread_local KprofRun *tl_kprof_run = nullptr;

struct KprofScope {
  KprofRun *prev = nullptr;
  explicit KprofScope(KprofRun *r) : prev(tl_kprof_run) { tl_kprof_run = r; }
  ~KprofScope() { tl_kprof_run = prev; }
};

struct KprofShapeKey {
  bool in_prompt = false;
  int rows = 0;
  int seg_rows = 0;
  bool native_tree = false;
  bool operator<(const KprofShapeKey &o) const {
    if (in_prompt != o.in_prompt) return in_prompt < o.in_prompt;
    if (rows != o.rows) return rows < o.rows;
    if (seg_rows != o.seg_rows) return seg_rows < o.seg_rows;
    return native_tree < o.native_tree;
  }
};

struct KprofShapeAcc {
  uint64_t total_steps = 0;
  uint64_t graph_steps = 0;
  double graph_wall_ms = 0.0;
  uint64_t prof_steps = 0;
  uint64_t last_printed_prof = 0;
  double prof_wall_ms = 0.0, gpu_span_ms = 0.0;
  double dense_ms = 0.0, head_ms = 0.0, csa_idx_ms = 0.0, csa_attn_ms = 0.0;
  double engram_ms = 0.0, moe_ms = 0.0, wire_ms = 0.0, mhc_ms = 0.0, host_other_ms = 0.0;
  uint64_t uniq_sum = 0, uniq_layers = 0;
  size_t uniq_max = 0;
};

struct KprofDsparkAcc {
  uint64_t calls = 0;
  double total_ms = 0.0;
  double last_ms = 0.0;
  int last_depth = 0;
  bool beam = false;
  bool async_active = false;
  std::chrono::steady_clock::time_point async_t0{};
  int async_depth = 0;
};

struct KprofState {
  int period = 8;
  std::string stage;
  std::map<KprofShapeKey, KprofShapeAcc> shapes;
  KprofDsparkAcc dspark;

  bool should_sample(const KprofShapeKey &key) {
    auto &a = shapes[key];
    ++a.total_steps;
    if (key.in_prompt) return a.total_steps == 1 || ((a.total_steps - 1) % static_cast<uint64_t>(period) == 0);
    // Step 1 warms/records the command graph cleanly; step 2 + every `period` steps captures GPU component timings.
    return a.total_steps == 2 || (a.total_steps > 2 && ((a.total_steps - 2) % static_cast<uint64_t>(period) == 0));
  }

  void observe_graph_step(const KprofShapeKey &key, double wall_ms) {
    auto &a = shapes[key];
    ++a.graph_steps;
    a.graph_wall_ms += wall_ms;
  }

  void observe_dspark(double ms, int depth, bool beam) {
    ++dspark.calls;
    dspark.total_ms += ms;
    dspark.last_ms = ms;
    dspark.last_depth = depth;
    dspark.beam = beam;
  }

  // `ids` is [MoE layer][row][topk]. Rows past `active` are window padding.
  void observe_unique_experts(const KprofShapeKey &key, const std::vector<int32_t> &ids, int rows, int active, int topk) {
    auto &a = shapes[key];
    const size_t stride = static_cast<size_t>(rows) * topk;
    for (size_t layer = 0; layer < ids.size(); layer += stride) {
      std::bitset<k::kMoeMaxExperts> seen;
      for (size_t i = 0; i < static_cast<size_t>(active) * topk; ++i) seen.set(static_cast<size_t>(ids[layer + i]));
      a.uniq_sum += seen.count();
      a.uniq_max = std::max(a.uniq_max, seen.count());
      ++a.uniq_layers;
    }
  }

  void print_shape(const KprofShapeKey &key, const KprofShapeAcc &a) const {
    if (a.prof_steps == 0) return;
    const double n = static_cast<double>(a.prof_steps);
    const double gwall = a.graph_steps ? a.graph_wall_ms / static_cast<double>(a.graph_steps) : 0.0;
    const double ds_ms = dspark.calls ? dspark.total_ms / static_cast<double>(dspark.calls) : 0.0;
    if (key.in_prompt) {
      std::fprintf(stderr,
                   "[KPROF] [PFPROF] deepseek41 prefill_step stage=%s R=%d seg=%d steps=%llu prof_wall=%.2fms gpu=%.2fms | "
                   "dense=%.2f (head=%.2f) csa_idx=%.2f csa_attn=%.2f engram=%.2f moe=%.2f wire=%.2f mhc=%.2f host_other=%.2f ms\n",
                   stage.c_str(), key.rows, key.seg_rows, static_cast<unsigned long long>(a.prof_steps),
                   a.prof_wall_ms / n, a.gpu_span_ms / n, a.dense_ms / n, a.head_ms / n, a.csa_idx_ms / n,
                   a.csa_attn_ms / n, a.engram_ms / n, a.moe_ms / n, a.wire_ms / n, a.mhc_ms / n, a.host_other_ms / n);
    } else {
      std::fprintf(stderr,
                   "[KPROF] deepseek41 decode stage=%s R=%d seg=%d tree=%d steps=%llu/%llu graph_wall=%.2fms prof_wall=%.2fms gpu=%.2fms | "
                   "dspark=%.2f dense=%.2f (head=%.2f) csa_idx=%.2f csa_attn=%.2f engram=%.2f moe=%.2f wire=%.2f mhc=%.2f host_other=%.2f ms "
                   "uniq=%.1f/%zu\n",
                   stage.c_str(), key.rows, key.seg_rows, key.native_tree ? 1 : 0,
                   static_cast<unsigned long long>(a.prof_steps), static_cast<unsigned long long>(a.total_steps),
                   gwall, a.prof_wall_ms / n, a.gpu_span_ms / n, ds_ms, a.dense_ms / n, a.head_ms / n,
                   a.csa_idx_ms / n, a.csa_attn_ms / n, a.engram_ms / n, a.moe_ms / n, a.wire_ms / n, a.mhc_ms / n,
                   a.host_other_ms / n,
                   a.uniq_layers ? static_cast<double>(a.uniq_sum) / static_cast<double>(a.uniq_layers) : 0.0, a.uniq_max);
    }
  }

  void observe_prof_step(const KprofShapeKey &key, const KprofRun &run, double wall_ms) {
    if (run.marks.size() < 2) return;
    namespace ep = sycl::info::event_profiling;
    double cat_ms[kKprofCats] = {};
    uint64_t first_ns = 0, prev_ns = 0, last_ns = 0;
    bool have_prev = false;
    for (size_t i = 0; i < run.marks.size(); ++i) {
      uint64_t cur_ns = 0;
      try {
        cur_ns = run.marks[i].second.get_profiling_info<ep::command_end>();
      } catch (const sycl::exception &) {
        continue;
      }
      if (!have_prev) {
        first_ns = cur_ns;
        have_prev = true;
      } else {
        const int cat = run.marks[i].first;
        if (cat >= 0 && cat < kKprofCats && cur_ns > prev_ns)
          cat_ms[cat] += static_cast<double>(cur_ns - prev_ns) * 1e-6;
      }
      prev_ns = cur_ns;
      last_ns = cur_ns;
    }
    const double gpu_span = (have_prev && last_ns > first_ns) ? static_cast<double>(last_ns - first_ns) * 1e-6 : 0.0;
    double dense_attn = 0.0, csa_attn = 0.0, csa_idx = 0.0, attn_wire = 0.0;
    for (const auto &e : run.csa_prep) {
      dense_attn += span_ms(e.a);
      csa_attn += span_ms(e.prep);
    }
    for (const auto &e : run.csa_idx) csa_idx += e.span_ms(span_ms);
    for (const auto &e : run.csa_dec) {
      dense_attn += span_ms(e.qb) + span_ms(e.oa) + span_ms(e.ob);
      csa_attn += span_ms(e.attn) + span_ms(e.merge);
      attn_wire += span_ms(e.reduce);
    }
    double moe_wire = 0.0;
    for (const auto &e : run.moe) moe_wire += span_ms(e.combine);
    const double moe_slot = cat_ms[kKprofMoeSlot];
    moe_wire = std::min(moe_wire, moe_slot);
    const double moe_ms = std::max(0.0, moe_slot - moe_wire);
    const double wire_ms = attn_wire + moe_wire;
    const double head_ms = cat_ms[kKprofHead];
    const double dense_ms = dense_attn + head_ms;
    const double mhc_ms = cat_ms[kKprofMhc];
    const double engram_ms = cat_ms[kKprofEngram];
    const double gpu_sum = dense_ms + csa_idx + csa_attn + engram_ms + moe_ms + wire_ms + mhc_ms;
    const double host_other = std::max(0.0, wall_ms - gpu_sum);

    auto &a = shapes[key];
    ++a.prof_steps;
    a.prof_wall_ms += wall_ms;
    a.gpu_span_ms += gpu_span;
    a.dense_ms += dense_ms;
    a.head_ms += head_ms;
    a.csa_idx_ms += csa_idx;
    a.csa_attn_ms += csa_attn;
    a.engram_ms += engram_ms;
    a.moe_ms += moe_ms;
    a.wire_ms += wire_ms;
    a.mhc_ms += mhc_ms;
    a.host_other_ms += host_other;
    if (a.prof_steps == 1 || (a.prof_steps - a.last_printed_prof) >= 4) {
      print_shape(key, a);
      a.last_printed_prof = a.prof_steps;
    }
  }

  void flush() {
    for (auto &[key, a] : shapes) {
      if (a.prof_steps > a.last_printed_prof) {
        print_shape(key, a);
        a.last_printed_prof = a.prof_steps;
      }
    }
    if (dspark.calls > 0) {
      std::fprintf(stderr,
                   "[KPROF] [DPROF] deepseek41 dspark stage=%s calls=%llu mean=%.2fms total=%.2fms last=%.2fms beam=%d depth=%d\n",
                   stage.c_str(), static_cast<unsigned long long>(dspark.calls),
                   dspark.total_ms / static_cast<double>(dspark.calls), dspark.total_ms, dspark.last_ms,
                   dspark.beam ? 1 : 0, dspark.last_depth);
    }
  }
};

std::mutex g_kprof_mu;
std::unordered_map<const Model *, std::unique_ptr<KprofState>> g_kprof_state;

KprofState *kprof_get(const Model *m) {
  std::lock_guard<std::mutex> lk(g_kprof_mu);
  const auto it = g_kprof_state.find(m);
  return it != g_kprof_state.end() ? it->second.get() : nullptr;
}

void kprof_init(const Model *m, std::string stage) {
  const int step_env = util::env_int_or("XEN_PROFILE_STEP", 0);
  if (!util::env_flag("XEN_PF_PROFILE") && step_env <= 0) return;
  auto st = std::make_unique<KprofState>();
  st->period = step_env >= 2 ? step_env : 8;
  st->stage = std::move(stage);
  std::lock_guard<std::mutex> lk(g_kprof_mu);
  g_kprof_state[m] = std::move(st);
}

void kprof_release(const Model *m) {
  std::unique_ptr<KprofState> st;
  {
    std::lock_guard<std::mutex> lk(g_kprof_mu);
    const auto it = g_kprof_state.find(m);
    if (it != g_kprof_state.end()) {
      st = std::move(it->second);
      g_kprof_state.erase(it);
    }
  }
  if (st) st->flush();
}

// Per-Model private state for single-launch ESIMD native-tree KV commit and overlapped async DSpark pre-drafting.
struct TreeCommitState {
  std::array<NativeTreeWinLayerDesc *, kMaxCards> win_descs{};
  int num_layers = 0;
  bool commit_pending = false;
  int last_beam_depth = 0;
  int last_linear_depth = 0;
  bool async_from_tree = false;
  bool async_is_beam = false;
  int32_t async_anchor = -1;
  int64_t async_pos = -1;
  spark::MarkovSampleParams async_sample{};
};

std::mutex g_tree_commit_mu;
std::unordered_map<const Model *, std::unique_ptr<TreeCommitState>> g_tree_commit_state;

TreeCommitState *tree_commit_get(const Model *m) {
  std::lock_guard<std::mutex> lk(g_tree_commit_mu);
  const auto it = g_tree_commit_state.find(m);
  return it != g_tree_commit_state.end() ? it->second.get() : nullptr;
}

TreeCommitState *tree_commit_get_or_init(const Model *m) {
  std::lock_guard<std::mutex> lk(g_tree_commit_mu);
  auto &slot = g_tree_commit_state[m];
  if (!slot) slot = std::make_unique<TreeCommitState>();
  return slot.get();
}

void tree_commit_release(const Model *m) {
  std::lock_guard<std::mutex> lk(g_tree_commit_mu);
  g_tree_commit_state.erase(m);
}

void drain_tree_commit_if_pending(const Model *m, Fabric &fab, int nc) {
  TreeCommitState *tcs = tree_commit_get(m);
  if (!tcs || !tcs->commit_pending) return;
  tcs->commit_pending = false;
  for (int c = 0; c < nc; ++c) fab.compute(static_cast<size_t>(c)).wait_and_throw();
}

// Single-launch ESIMD gather over all owned layers [first_layer, layer_end) and n accepted tree path rows.
// Also populates K.seg[0..11] directly on device so host seg_pin_ never races with overlapped steps.
// Peak register budget: <= 18 GRFs (Xe2 64B GRF) / <= 26 GRFs (Xe1 32B GRF), strictly <= 48 GRFs (0 B spill).
template <k::CsaKvFmt FMT>
sycl::event launch_native_tree_win_gather(sycl::queue &q, const NativeTreeWinLayerDesc *descs, int num_layers,
                                          int slot, uint32_t p0_u, NativeTreePath64 path_arg, int n, int32_t *seg) {
  static_assert(k::kSegRec == 12 && k::kSegPos == 0 && k::kSegSlot == 4, "K.seg layout");
  constexpr int kWg = 8;
  constexpr uint32_t kRowBytes = static_cast<uint32_t>(k::csa_row_payload_bytes(FMT));
  constexpr uint32_t kRowWords = kRowBytes / 4u;
  static_assert(kRowBytes % (kWg * 4u) == 0, "CSA window row must divide cleanly across 8 ESIMD lanes");
  constexpr int kWordsPerTid = static_cast<int>(kRowWords / kWg);
  constexpr int kScaleWords = k::kCsaQuantScales / 2;  // 16 bf16 scales = 8 uint32 = 32 bytes
  constexpr auto kAlign16 = esimd::properties{esimd::alignment<16>};
  return q.parallel_for<DsNativeTreeWinGatherK<FMT>>(
      sycl::nd_range<2>({static_cast<size_t>(num_layers), static_cast<size_t>(n) * kWg}, {1, kWg}),
      [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
        const int li = static_cast<int>(it.get_group(0));
        const int j = static_cast<int>(it.get_group(1));
        const int tid = static_cast<int>(it.get_local_id(1));
        if (li == 0 && j == 0 && tid == 0 && seg) {
          esimd::simd<int32_t, 8> s0(0);
          s0[k::kSegPos] = static_cast<int32_t>(p0_u);
          s0[k::kSegSlot] = slot;
          esimd::block_store<int32_t, 8>(seg, s0, kAlign16);
          const esimd::simd<int32_t, 4> s1(0);
          esimd::block_store<int32_t, 4>(seg + 8, s1, kAlign16);
        }
        const NativeTreeWinLayerDesc d = descs[li];
        if (!d.dst_lat || !d.src_lat || d.ring_rows <= 0) return;
        const uint32_t src_r = path_arg.get(j);
        const uint32_t rr = static_cast<uint32_t>(d.ring_rows);
        const uint32_t dst_ring = (p0_u + static_cast<uint32_t>(j)) % rr;
        const size_t src_idx = static_cast<size_t>(slot) * static_cast<size_t>(k::kCsaMaxRows) + static_cast<size_t>(src_r);
        const size_t dst_idx = static_cast<size_t>(slot) * static_cast<size_t>(rr) + static_cast<size_t>(dst_ring);
        const uint32_t *src_u32 =
            reinterpret_cast<const uint32_t *>(d.src_lat) + src_idx * kRowWords + static_cast<size_t>(tid) * kWordsPerTid;
        uint32_t *dst_u32 =
            reinterpret_cast<uint32_t *>(d.dst_lat) + dst_idx * kRowWords + static_cast<size_t>(tid) * kWordsPerTid;
        const esimd::simd<uint32_t, kWordsPerTid> v = esimd::block_load<uint32_t, kWordsPerTid>(src_u32, kAlign16);
        esimd::block_store<uint32_t, kWordsPerTid>(dst_u32, v, kAlign16);
        if constexpr (FMT != k::CsaKvFmt::bf16) {
          if (tid == 0 && d.dst_sc && d.src_sc) {
            const uint32_t *sc_src = reinterpret_cast<const uint32_t *>(d.src_sc) + src_idx * kScaleWords;
            uint32_t *sc_dst = reinterpret_cast<uint32_t *>(d.dst_sc) + dst_idx * kScaleWords;
            const esimd::simd<uint32_t, kScaleWords> sc = esimd::block_load<uint32_t, kScaleWords>(sc_src, kAlign16);
            esimd::block_store<uint32_t, kScaleWords>(sc_dst, sc, kAlign16);
          }
        }
      });
}

// Single-launch ESIMD row gather for non-contiguous tree_x[path[0..n-1]] -> K.x[0..n-1] before csa_index_store.
sycl::event launch_native_tree_row_gather(sycl::queue &q, bf16 *dst, const bf16 *src, int hidden,
                                          NativeTreePath64 path_arg, int n) {
  constexpr int kWg = 16;
  constexpr int kWordsPerTid = 32;  // 128 B = 64 bf16 elements per thread
  constexpr auto kAlign16 = esimd::properties{esimd::alignment<16>};
  const int row_words = hidden / 2;
  const int chunks = row_words / kWordsPerTid;
  const int padded_chunks = ((chunks + kWg - 1) / kWg) * kWg;
  uint32_t *dst_u32 = reinterpret_cast<uint32_t *>(dst);
  const uint32_t *src_u32 = reinterpret_cast<const uint32_t *>(src);
  return q.parallel_for<DsNativeTreeRowGatherK>(
      sycl::nd_range<2>({static_cast<size_t>(n), static_cast<size_t>(padded_chunks)}, {1, kWg}),
      [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
        const int chunk = static_cast<int>(it.get_global_id(1));
        if (chunk >= chunks) return;
        const int j = static_cast<int>(it.get_group(0));
        const uint32_t src_r = path_arg.get(j);
        const size_t off = static_cast<size_t>(chunk) * kWordsPerTid;
        const esimd::simd<uint32_t, kWordsPerTid> v =
            esimd::block_load<uint32_t, kWordsPerTid>(src_u32 + static_cast<size_t>(src_r) * row_words + off, kAlign16);
        esimd::block_store<uint32_t, kWordsPerTid>(dst_u32 + static_cast<size_t>(j) * row_words + off, v, kAlign16);
      });
}

// The CPU pool's view of a cold expert: the GGUF map through the store (MoeCpuShape::resolve).
// The card test of the server's pool-timeout recovery (XEN_DS_TEST_POOL_STALL_FILE, off by default): ms the next pool
// request sleeps before its first expert, once (the card's wait then times out, the late job ends after it).
std::atomic<int> g_test_stall_ms{0};

k::IqExpertView resolve_cold(void *ctx, uint64_t handle, int card) {
  if (g_test_stall_ms.load(std::memory_order_relaxed) != 0)
    if (const int ms = g_test_stall_ms.exchange(0)) std::this_thread::sleep_for(std::chrono::milliseconds(ms));
  return static_cast<const common::IqExpertStore *>(ctx)->resolve(handle, card);
}

// The same through the store's direct cache (MoeCpuShape::pin / unpin).
k::IqPin pin_cold(void *ctx, uint64_t handle, int card) {
  if (g_test_stall_ms.load(std::memory_order_relaxed) != 0)
    if (const int ms = g_test_stall_ms.exchange(0)) std::this_thread::sleep_for(std::chrono::milliseconds(ms));
  return static_cast<common::IqExpertStore *>(ctx)->pin(handle, card);
}
void unpin_cold(void *ctx, int slot) { static_cast<common::IqExpertStore *>(ctx)->unpin(slot); }
void advise_cold(void *ctx, const uint64_t *handles, int n) { static_cast<const common::IqExpertStore *>(ctx)->advise_cold(handles, n); }

float bf16_to_f32(uint16_t b) {
  const uint32_t u = static_cast<uint32_t>(b) << 16;
  float f;
  std::memcpy(&f, &u, 4);
  return f;
}
uint16_t f32_to_bf16(float f) {  // round to nearest even (no NaN in a block output)
  uint32_t u;
  std::memcpy(&u, &f, 4);
  return static_cast<uint16_t>((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

}  // namespace

namespace sx = sycl::ext::oneapi::experimental;
struct Model::StepGraph {
  struct Bucket {
    StepGraphKey key{};
    std::vector<sx::command_graph<sx::graph_state::executable>> prefix, exec;
    bool eager = false;
    bool head_screened = false;
    int head_tiles = 0;
    const float *logits_ptr = nullptr;
    std::array<std::vector<StepPart>, k::kWireCardsMax> parts;  // the stamps in the graph, by card
  };
  StepGraphKey current{};
  // The step profile (StepStamps): the replayed step's bucket, and the totals by rows since the last report.
  struct Profile {
    using Clock = std::chrono::steady_clock;
    struct Total {
      int steps = 0;
      double wall = 0;  // ms
      // Each card's clock rate: its cycles and the ms from the end of the step before to the end of each step.
      std::array<double, k::kWireCardsMax> gap_ticks{}, gap_ms{};
      std::array<std::array<double, static_cast<size_t>(StepPart::count)>, k::kWireCardsMax> ticks{};
    };
    const Bucket *step = nullptr;
    bool recorded = false;
    Clock::time_point start, end;
    std::array<uint64_t, k::kWireCardsMax> last{};  // each card's last stamp
    std::map<int, Total> totals;
  } profile;
  std::function<void()> before_engram;
  // A change of sampling mode changes the copies recorded for a screened lane.
  std::array<Bucket, 2 * Head::kLanes * StepGraphKey::buckets> cache;

  static void snapshot(Model &m, bool pick);
  static uint32_t finish(Model &m, bool pick);
  void read_stamps(Model &m, int period);
};

// XEN_PROFILE_STEP=N, PP2 x TP4 without XEN_PF_PROFILE: a report for every N steps of a row count (1: 64), 0: off.
static int step_stamp_period(const Fabric &fab, bool pp2) {
  const int n = pp2 && !fab.profiling() ? util::env_int_or("XEN_PROFILE_STEP", 0) : 0;
  return n == 1 ? 64 : std::max(0, n);
}

// The prompt and step wires share the in-order queue, error word and
// monotonic DMA counters. Wider inboxes need their own peer mappings.
// Like the step inboxes, they live until the IPC handles are released.
size_t Model::Group::setup_wire(Model &model, size_t room) {
  const int H = model.cfg_.hidden, cards = model.nc_;
  const size_t inbox = k::pair_wire_words(H, cards) * sizeof(uint32_t);
  const size_t recv = cards == 8 ? k::oct_dma_buf_elems(H) * sizeof(float) : 0;
  const size_t hold = cards == 8 ? static_cast<size_t>(k::kPairRows) * H * sizeof(float) : 0;
  const size_t unit = inbox + recv + hold;
  const int want = std::min(k::kStepRows32, (rows + k::kPairRows - 1) / k::kPairRows);
  if (want <= 1 || room < 2 * unit) return 0;
  fold = std::min<size_t>(want, room / unit);
  auto &fab = model.fab_;
  std::array<float *, 8> buffers{};
  for (int c = 0; c < cards; ++c) {
    auto &card = *model.cards_[c];
    auto &w = wide[c];
    w = card.pw;
    w.inbox = static_cast<uint32_t *>(alloc_intra_socket_mailbox(fab, &model, c, cards, fold * inbox));
    // TP4 exports belong to Fabric and can retire on a group fallback.
    // TP8 holds its own IPC handles until the model unloads.
    if (cards == 4) this->card[c].mem.push_back(w.inbox);
    else card.mem.push_back(w.inbox);
    k::pair_wire_init(fab.compute(c), fold * H, w.inbox, cards);
    if (cards == 4) continue;
    auto &dma = w.quad.dma;
    dma.n_max = fold * H;
    dma.token_width = H;
    dma.hold = static_cast<float *>(fab.alloc(c, fold * hold));
    card.mem.push_back(dma.hold);
    buffers[c] = static_cast<float *>(fab.alloc(c, fold * recv));
    card.mem.push_back(buffers[c]);
  }
  if (cards == 8)
    ready_hop3_peer_copies(fab, buffers);
  else
    fab.drain();  // Peer writers must see initialized inboxes on all four cards.
  for (int r = 0; r < cards; ++r) {
    if (cards == 8) wide[r].quad.dma.buf = buffers;
    for (int c = 0; c < cards; ++c) wide[r].quad.inbox[c] = wide[c].inbox;
  }
  if (cards == 4 || cards == 8)
    for (int c = 0; c < cards; ++c) k::prewarm_quad_ce(fab.compute(c), wide[c].quad);
  return fold * unit;
}

void Model::Group::setup_row_mail(Model &model, size_t words) {
  auto &fab = model.fab_;
  fab.drain();
  std::array<uint32_t *, kMaxCards> inbox{};
  for (int c = 0; c < model.nc_; ++c) {
    inbox[c] = static_cast<uint32_t *>(alloc_intra_socket_mailbox(fab, &model, c, model.nc_, words * sizeof(uint32_t)));
    // As setup_wire's: the TP8 IPC handles live until the model unloads.
    if (model.nc_ == 4) this->card[c].mem.push_back(inbox[c]);
    else model.cards_[c]->mem.push_back(inbox[c]);
    k::owner_mail_init(fab.compute(c), inbox[c], words).wait();
  }
  for (int c = 0; c < model.nc_; ++c) {
    row_mail[c].card = c % k::kWireCardsMax;
    for (int r = 0; r < k::kWireCardsMax; ++r) row_mail[c].inbox[r] = inbox[c - row_mail[c].card + r];
  }
}

// The A, B, A layout has no code for draft trees: a tree's commit would need the state of three parts of the layers.
static ModelOptions layout_options(ModelOptions opt) {
  if (!pp2::parse_layout(util::env_text("XEN_DS41_PP2_LAYERS")).on) return opt;
  if (!opt.pp2_tp4) throw std::invalid_argument("XEN_DS41_PP2_LAYERS needs XEN_DS41_PP2_TP4=1");
  if (std::exchange(opt.tree, false)) std::fprintf(stderr, "deepseek41 PP2 layout A, B, A: draft trees are off, the drafts are chains\n");
  return opt;
}

Model::Model(const l0::Loader &loader, Fabric &parent, const std::string &dir, const ModelOptions &opt)
    : Model(loader, parent, dir, layout_options(opt), false) {}

Model::Model(const l0::Loader &loader, Fabric &parent, const std::string &dir, const ModelOptions &opt, bool encoder)
    : wait_floor_(parent.size() == kMaxCards && !opt.pp2_tp4 ? 5000 : 500),
      pp_(opt.pp2_tp4 && !encoder ? std::make_unique<Pipeline>(loader, parent, dir, opt) : nullptr),
      fab_(pp_ ? pp_->second : parent), opt_(opt), ck_(model::Checkpoint::open(dir)) {
  Fabric &fab = fab_;
  const auto t_all = std::chrono::steady_clock::now();
  if (fab.size() != 2 && fab.size() != 4 && fab.size() != kMaxCards) throw std::runtime_error("deepseek41 model: runs on 2, 4, or 8 cards (TP2/TP4/TP8)");
  nc_ = static_cast<int>(fab.size());
  if (opt.step_rows_cap < 1 || opt.step_rows_cap > k::kStepRows64) throw std::invalid_argument("deepseek41 model: step_rows_cap 1..64");
  step_cap_ = opt.host_attention ? 1 : opt.step_rows_cap;  // csa_ref runs one position at a time through every layer
  if (opt.slots < 1 || opt.slots > kMaxSlots) throw std::invalid_argument("deepseek41 model: slots 1.." + std::to_string(kMaxSlots));
  if (opt.host_attention && opt.slots != 1) throw std::invalid_argument("deepseek41 model: the host attention holds one sequence (slots 1)");
  slots_ = opt.slots;
  if (opt.min_mem_avail_gib > 0) {  // the cold experts are read through the page cache: refuse a load that leaves it small
    const double avail = static_cast<double>(util::host_mem().available) / (1ull << 30);
    if (avail < opt.min_mem_avail_gib) {
      char b[320];
      std::snprintf(b, sizeof b,
                    "deepseek41 model: MemAvailable %.1f GiB is below %.1f GiB: the cold experts would be read from the drive at every step. "
                    "Free host memory or lower the bound (min_mem_avail_gib; server XEN_DS_MIN_MEM_GIB, probe --min-mem-gib; 0 = no check)",
                    avail, opt.min_mem_avail_gib);
      throw std::runtime_error(b);
    }
  }
  if (opt.moe_cpu.pct != 100 || opt.moe_cpu.min_cold != 1)
    throw std::invalid_argument("deepseek41 model: moe_cpu pct must be 100 and min_cold 1 (no kernel may read a cold expert)");
  const auto mc = model::ModelConfig::load(dir);
  cfg_ = Config::parse(mc);
  if (opt.pp2_tp4) {
    if (nc_ != pp2::ranks || opt.layers || opt.host_attention || !opt.dump_dir.empty())
      throw std::invalid_argument("deepseek41 PP2 requires two TP4 groups, full device attention and no dumps");
    const pp2::Layout layout = pp_ ? pp_->layout : pp2::pending_layout();
    aba_ = layout.on();
    if (aba_) pp2::select_group(cfg_, encoder ? pp2::Group::b : pp2::Group::a, layout);
    else pp2::select_stage(cfg_, encoder ? 0 : 1, pp_ ? pp_->handoff[0].split_layer() : pp2::active_split_layer());
  }
  const int full_layers = cfg_.layers;
  if (opt.layers > 0) cfg_ = cfg_.truncated(opt.layers);
  cap_ = std::max<int64_t>(k::kCsaPage, (opt.context + k::kCsaPage - 1) / k::kCsaPage * k::kCsaPage);
  // csa_index ranks at most kCsaMaxBlocks candidate blocks (a ratio-1 source would need cap_ / kCsaBlock of them)
  constexpr int64_t kMaxContext = int64_t{k::kCsaMaxBlocks} * k::kCsaBlock / k::kCsaPage * k::kCsaPage;
  if (cap_ > kMaxContext) throw std::invalid_argument("deepseek41 model: context too large (at most " + std::to_string(kMaxContext) + " tokens)");
  if (opt.kv_pool_tokens > 0) {
    if (opt.host_attention) throw std::invalid_argument("deepseek41 model: a KV pool needs the device attention");
    pool_cap_ = std::clamp((opt.kv_pool_tokens + kPrefixAlign - 1) / kPrefixAlign * kPrefixAlign,
                           (cap_ + kPrefixAlign - 1) / kPrefixAlign * kPrefixAlign,
                           slots_ * ((cap_ + kPrefixAlign - 1) / kPrefixAlign * kPrefixAlign));
  }
  const int H = cfg_.hidden, L = cfg_.layers, M = cfg_.moe_layers(), E = cfg_.experts;

  if (!opt.dspark_path.empty()) {
    if (step_cap_ < 2 || H != DSpark::width || cfg_.vocab != DSpark::vocab || L != 40 || cfg_.hc != 4)
      throw std::invalid_argument("DSpark requires the full DeepSeek 4.1 target and at least two step rows");
    if (!pp_ && (nc_ == 2 || util::env_is_one("XEN_DS_DSPARK_HOST"))) {
      if (slots_ > 1) throw std::invalid_argument("Batched DSpark requires GPU drafting on TP4 or TP8");
      dspark_ = std::make_unique<DSpark>(opt.dspark_path);
      features_ = static_cast<float *>(fab.alloc_host(DSpark::feature_rows * DSpark::taps * H * sizeof(float)));
      set_mem_.push_back(features_);
    }
  }

  // ---- dense weights, the head, the layer sets ----
  model::DeployParams p;
  p.cards = nc_;
  p.rows = step_cap_;
  p.context = cap_;
  p.seqs = 1;
  p.dense_bytes = opt.dense_bytes;
  p.drafter = !opt.dspark_path.empty();
  if (p.dense_bytes != 1 && p.dense_bytes != 2) throw std::invalid_argument("deepseek41 model: dense_bytes must be 1 or 2");
  auto plan = dense_plan(cfg_, ck_, p);
  const bool own_rows = util::env_is_one("XEN_DS_ATTN_OWN_ROWS");
  if (own_rows) {
    if (!opt.pp2_tp4 || opt.dense_bytes != 1) throw std::invalid_argument("XEN_DS_ATTN_OWN_ROWS needs XEN_DS41_PP2_TP4=1 and int8 dense weights");
    own_row_scales(cfg_, plan);
  }
  dense_ = std::make_unique<load::DenseStore>(fab);
  dense_->load(ck_, plan, opt.threads);
  ls_.dense_s = dense_->stats().total_s;
  for (int c = 0; c < nc_; ++c) ls_.dense_bytes[static_cast<size_t>(c)] = dense_->stats().card_alloc.at(static_cast<size_t>(c));
  head_ = std::make_unique<Head>(fab, *dense_, cfg_, p.drafter);
  head_->set_exact_flag(&in_prompt_);
  const SetAlloc set_alloc = [this](int c, size_t bytes) {
    void *ptr = fab_.alloc(static_cast<size_t>(c), bytes);
    set_mem_.push_back(ptr);
    return ptr;
  };
  if (!opt.dspark_path.empty() && !dspark_) {
    auto load_draft = [&] {
      head_->spark = std::make_unique<DSparkGpu>(fab, *head_, opt.dspark_path, opt.step_graphs && !profiling_, slots_);
    };
    if (pp_ && pp_->continuous && slots_ > 1) {
      // DSpark retains these pointers. Its second draft must leave both
      // target projections intact for a late host logits request.
      std::array<float *, pp2::ranks> logits;
      for (int c = 0; c < nc_; ++c)
        logits[c] = static_cast<float *>(set_alloc(c, Head::kRows * head_->vocab_per_card() * sizeof(float)));
      pp2::with_logits(*head_, logits, load_draft);
    } else {
      load_draft();
    }
  }
  if (fab_.profiling()) {
    kprof_init(this, opt_.pp2_tp4 ? (aba_ ? (pp_ ? "PP2-A" : "PP2-B") : cfg_.owns(cfg_.layers - 1) ? "PP2-S1" : "PP2-S0") : ("TP" + std::to_string(nc_)));
  }
  sets_ = std::make_unique<Sets>(Sets{MhcSet::from(*dense_, cfg_, nc_), CsaSet::from(fab, *dense_, cfg_, nc_, static_cast<int>(cap_), set_alloc),
                                      EngramSet::from(*dense_, cfg_, nc_), MoeSet::from(*dense_, cfg_, nc_)});
  Sets &S = *sets_;
  if (own_rows) {  // before the experts fill the free VRAM: a copy that comes later finds no room
    const std::vector<int> layers = own_row_layers(cfg_);
    const size_t bytes = S.csa.join_cards(fab, layers, set_alloc);
    std::fprintf(stderr, "deepseek41: XEN_DS_ATTN_OWN_ROWS: %zu layers hold all attention heads, %.1f MiB per card\n", layers.size(),
                 static_cast<double>(bytes) / 1048576.0);
  }
  if ((!pp_ || !S.eng.layers.empty()) && (static_cast<int>(S.eng.layers.size()) != kEngramLayers || S.eng.shape.emb != kEngramDim))
    throw std::runtime_error("deepseek41 model: the n-gram table serves 2 layers of 6,144 values (engram_table.hpp)");
  seg_pin_ = static_cast<int32_t *>(fab.alloc_host(4096));
  std::memset(seg_pin_, 0, 4096);
  if (opt.tree) {
    // The mask and positions share a pinned page with up to two page IDs per layer.
    static_assert(k::kCsaMaxRows <= k::kCsaPage);
    const size_t bytes = std::max<size_t>(4096, k::kCsaMaxRows * (sizeof(uint64_t) + sizeof(int32_t)) + 2 * L * sizeof(int32_t));
    tree_mask_pin_ = static_cast<uint64_t *>(fab.alloc_host(bytes));
    std::memset(tree_mask_pin_, 0, bytes);
    tree_pos_pin_ = reinterpret_cast<int32_t *>(tree_mask_pin_ + k::kCsaMaxRows);
  }
  const size_t R = static_cast<size_t>(k::kStepRows64);
  if (!S.eng.layers.empty()) {
    const size_t eng_bytes = static_cast<size_t>(kEngramLayers) * R * kEngramDim * 2;
    eng_pin_ = static_cast<uint16_t *>(fab.alloc_host(eng_bytes));
    std::memset(eng_pin_, 0, eng_bytes);
  }

  // ---- per card: step buffers, attention states and scratch, wires ----
  const auto &cs = S.csa.shape;
  kv_fmt_ = k::csa_kv_fmt_from_env();
  if (kv_fmt_ != k::CsaKvFmt::bf16 && !encoder) {
    std::fprintf(stderr, "deepseek41: XEN_CSA_KV_FMT=%s (ring_rows=%d, rows_cap=%d)\n",
                 kv_fmt_ == k::CsaKvFmt::fp8 ? "fp8" : "fp4", k::kCsaRing64, k::kCsaMaxRows);
  }
  CsaKvTierConfig tier_cfg;
  CsaKvTierBudget tier_budget;
  if (!opt.host_attention && cap_ >= kCsaTierPageRows) {
    int owned_r2 = 0, owned_r1 = 0;
    for (int l : cfg_.kv_sources) {
      if (!cfg_.needs_kv_cache(l)) continue;
      if (cfg_.ratios[static_cast<size_t>(l)] > 1) ++owned_r2;
      else ++owned_r1;
    }
    if (owned_r2 > 0 || owned_r1 > 0) {
      tier_cfg.slots = slots_;
      tier_cfg.context = cap_;
      tier_cfg.cards = nc_;
      tier_cfg.r2_sources = owned_r2;
      tier_cfg.r1_sources = owned_r1;
      tier_cfg.fmt = csa_tier_fmt_from_kernel(kv_fmt_);
      tier_cfg.vram_lat_budget_per_card = 0;  // auto: 0-overhead pass-through when full lat <= 1 GiB/card
      if (pool_cap_ == 0) tier_budget = csa_kv_tier_plan_budget(tier_cfg);
    }
  }
  int max_rows_all = k::kCsaPage;  // the most compressed rows of any kv source
  for (int l : cfg_.kv_sources) {
    if (!cfg_.needs_kv_cache(l)) continue;
    const int ratio = cfg_.ratios[static_cast<size_t>(l)];
    const int64_t rows = tier_budget.tiering
                             ? static_cast<int64_t>(ratio > 1 ? tier_budget.slot_pages_r2 : tier_budget.slot_pages_r1) * k::kCsaPage
                             : (cap_ / ratio + k::kCsaPage - 1) / k::kCsaPage * k::kCsaPage;
    max_rows_all = std::max(max_rows_all, static_cast<int>(rows));
  }
  // Native CsaStep::tree_mask uses zero shadow KV slots (compact step_rows buffer instead of full slot copies).
  const size_t P = static_cast<size_t>(max_rows_all / k::kCsaPage), NS = static_cast<size_t>(slots_);
  static_assert(k::kCsaRing == kSlotRing && k::kCsaPage == kSlotPage && k::kCsaOpen == kSlotOpen, "slot_state_bytes counts the kernels' state sizes");
  ls_.slot_bytes = static_cast<uint64_t>(slot_state_bytes(cfg_, cap_));
  // slot_state_bytes assumes a 32-row step. Device windows always allow 64.
  if (!opt.host_attention && kv_fmt_ == k::CsaKvFmt::bf16)
    ls_.slot_bytes += static_cast<uint64_t>(cfg_.owned_layers()) *
                      (k::kCsaRing64 - kSlotRing) * k::kCsaLat * sizeof(bf16);
  for (int c = 0; c < nc_; ++c) {
    auto card = std::make_unique<Card>();
    Card &K = *card;
    auto &q = fab.compute(static_cast<size_t>(c));
    auto dev = [&](size_t bytes) {
      bytes = std::max<size_t>(bytes, 64);
      void *ptr = fab.alloc(static_cast<size_t>(c), bytes);
      q.memset(ptr, 0, bytes);
      K.mem.push_back(ptr);
      return ptr;
    };
    K.x = static_cast<bf16 *>(dev(R * H * 2));
    K.y = static_cast<bf16 *>(dev(R * H * 2));
    if (!opt.pp2_tp4) K.mix = static_cast<k::MhcMix *>(dev(R * sizeof(k::MhcMix)));
    if (pp_ && slots_ > 1) K.prefix_logits = static_cast<float *>(dev(R * head_->vocab_per_card() * sizeof(float)));
    K.hsc.part = static_cast<float *>(dev(k::mhc_part_floats(S.mhc.shape) * 4));
    K.hsc.count = static_cast<uint32_t *>(dev(k::mhc_count_words(S.mhc.shape) * 4));  // zero (the kernel keeps it so)
    K.seg = static_cast<int32_t *>(dev(k::kSegRec * k::kMaxSegs * 4));
    K.err = head_->card(c).wire.error + 16;
    K.err_host = static_cast<uint32_t *>(fab.alloc_host(c, 3 * 64));
    K.mem.push_back(K.err_host);
    if (step_stamp_period(fab, opt.pp2_tp4)) {
      K.stamps.dev = static_cast<uint64_t *>(dev(StepStamps::kWords * 8));
      K.stamps.host = static_cast<uint64_t *>(fab.alloc_host(c, StepStamps::kWords * 8));
      K.mem.push_back(K.stamps.host);
    }
    K.pw.inbox = static_cast<uint32_t *>(alloc_intra_socket_mailbox(fab, this, c, nc_, k::pair_wire_words(H, nc_) * 4));
    K.mem.push_back(K.pw.inbox);
    K.pw.error = K.err;
    // CSA, for each slot: every layer's window ring, every kv source's compressed rows and open block. Slot s of a kv
    // source with pg pages has the physical pages s x pg .. s x pg + pg - 1, so one identity page table serves every
    // source (slot_pages = pg; one slot: 0, as before). Every index source's selection (the step's rows). Not made with
    // the host attention (it keeps its own states).
    K.win.resize(static_cast<size_t>(L));
    K.kv.resize(static_cast<size_t>(L));
    K.sel.resize(static_cast<size_t>(L));
    K.tree_x.assign(static_cast<size_t>(L), nullptr);
    if (!opt.host_attention) {
      const k::CsaTp tp = S.csa.tp_of(c);
      const int hq = tp.hq(cs);
      K.csc.ya = static_cast<float *>(dev(R * (cs.q_rank + k::kCsaLat) * 4));
      K.csc.qr = static_cast<bf16 *>(dev(R * cs.q_rank * 2));
      K.csc.yq = static_cast<float *>(dev(R * hq * k::kCsaLat * 4));
      K.csc.part = static_cast<float *>(dev(k::csa_part_floats(cs, tp, k::kStepRows64) * 4));
      K.csc.ol = static_cast<bf16 *>(dev(R * hq * k::kCsaLat * 2));
      K.csc.oa = static_cast<bf16 *>(dev(R * (hq / k::kCsaHeadGroup) * cs.o_rank * 2));
      K.csc.partial = static_cast<float *>(dev(R * H * 4));
      if (opt.tree) {
        K.tree_mask = static_cast<uint64_t *>(dev(k::kCsaMaxRows * sizeof(uint64_t)));
        K.tree_pos = static_cast<int32_t *>(dev(k::kCsaMaxRows * sizeof(int32_t)));
      }
      for (int l = cfg_.first_layer; l < cfg_.layer_end(); ++l) {
        if (!cfg_.owns(l)) continue;
        k::CsaWin &win = K.win[static_cast<size_t>(l)];
        win.ring_rows = k::kCsaRing64;
        win.fmt = kv_fmt_;
        if (kv_fmt_ == k::CsaKvFmt::bf16) {
          win.rows = static_cast<bf16 *>(dev(NS * k::csa_win_bytes(win.ring_rows, kv_fmt_)));
          if (opt.tree) win.step_rows = static_cast<bf16 *>(dev(NS * k::csa_win_bytes(k::kCsaMaxRows, kv_fmt_)));
        } else {
          win.qdata = static_cast<uint8_t *>(dev(NS * k::csa_win_bytes(win.ring_rows, kv_fmt_)));
          win.qscale = static_cast<bf16 *>(dev(NS * k::csa_win_scale_elems(win.ring_rows, kv_fmt_) * 2));
          if (opt.tree) {
            win.step_qdata = static_cast<uint8_t *>(dev(NS * k::csa_win_bytes(k::kCsaMaxRows, kv_fmt_)));
            win.step_qscale = static_cast<bf16 *>(dev(NS * k::csa_win_scale_elems(k::kCsaMaxRows, kv_fmt_) * 2));
          }
        }
      }
      if (opt.tree && cfg_.layer_end() > cfg_.first_layer) {
        const int n_layers = cfg_.layer_end() - cfg_.first_layer;
        std::vector<NativeTreeWinLayerDesc> hdesc(static_cast<size_t>(n_layers));
        for (int i = 0; i < n_layers; ++i) {
          const auto &win = K.win[static_cast<size_t>(cfg_.first_layer + i)];
          auto &d = hdesc[static_cast<size_t>(i)];
          d.ring_rows = win.ring_rows > 0 ? win.ring_rows : k::kCsaRing;
          if (win.fmt == k::CsaKvFmt::bf16) {
            d.dst_lat = reinterpret_cast<uint8_t *>(win.rows);
            d.src_lat = reinterpret_cast<const uint8_t *>(win.step_rows);
          } else {
            d.dst_lat = win.qdata;
            d.src_lat = win.step_qdata;
            d.dst_sc = reinterpret_cast<uint16_t *>(win.qscale);
            d.src_sc = reinterpret_cast<const uint16_t *>(win.step_qscale);
          }
        }
        auto *ddesc = static_cast<NativeTreeWinLayerDesc *>(dev(hdesc.size() * sizeof(NativeTreeWinLayerDesc)));
        q.memcpy(ddesc, hdesc.data(), hdesc.size() * sizeof(NativeTreeWinLayerDesc)).wait();
        TreeCommitState *tcs = tree_commit_get_or_init(this);
        tcs->win_descs[static_cast<size_t>(c)] = ddesc;
        tcs->num_layers = n_layers;
      }
      {
        std::vector<int32_t> ident(NS * P);
        // with a pool the prefix cache's tables replace this one; until then every slot maps to page 0
        for (size_t i = 0; i < ident.size(); ++i) ident[i] = pool_cap_ > 0 ? 0 : static_cast<int32_t>(i);
        K.pages = static_cast<int32_t *>(dev(ident.size() * 4));
        q.memcpy(K.pages, ident.data(), ident.size() * 4).wait();
      }
      for (int l : cfg_.kv_sources) {
        if (!cfg_.needs_kv_cache(l)) continue;
        const int ratio = cfg_.ratios[static_cast<size_t>(l)];
        const int64_t rows = tier_budget.tiering
                                 ? static_cast<int64_t>(ratio > 1 ? tier_budget.slot_pages_r2 : tier_budget.slot_pages_r1) * k::kCsaPage
                                 : (cap_ / ratio + k::kCsaPage - 1) / k::kCsaPage * k::kCsaPage;
        const size_t pg = static_cast<size_t>(rows / k::kCsaPage);
        const size_t lat_pgs = tier_budget.tiering
                                   ? static_cast<size_t>(ratio > 1 ? tier_budget.vram_lat_pages_r2 : tier_budget.vram_lat_pages_r1)
                               : pool_cap_ > 0 ? static_cast<size_t>(pool_cap_ / ratio / k::kCsaPage)
                                               : NS * pg;
        const size_t ik_pgs = tier_budget.tiering
                                  ? static_cast<size_t>(ratio > 1 ? tier_budget.total_ik_pages_r2 : tier_budget.total_ik_pages_r1)
                              : pool_cap_ > 0 ? static_cast<size_t>(pool_cap_ / ratio / k::kCsaPage)
                                              : NS * pg;
        k::CsaKv &kv = K.kv[static_cast<size_t>(l)];
        kv.fmt = kv_fmt_;
        if (kv_fmt_ == k::CsaKvFmt::bf16) {
          kv.lat = static_cast<bf16 *>(dev(lat_pgs * k::csa_page_lat_bytes(kv_fmt_)));
        } else {
          kv.lat_q = static_cast<uint8_t *>(dev(lat_pgs * k::csa_page_lat_bytes(kv_fmt_)));
          kv.lat_s = static_cast<bf16 *>(dev(lat_pgs * k::csa_page_scale_elems(kv_fmt_) * 2));
        }
        kv.ik = static_cast<bf16 *>(dev(ik_pgs * k::csa_page_ik_elems() * 2));
        if (ratio > 1) kv.open = static_cast<float *>(dev(NS * static_cast<size_t>(k::kCsaOpen) * 2 * k::kCsaLat * 4));
        kv.pages = K.pages;
        kv.max_rows = static_cast<int>(rows);
        kv.slot_pages = NS > 1 ? static_cast<int>(pg) : 0;
        if (opt.tree) K.tree_x[static_cast<size_t>(l)] = static_cast<bf16 *>(dev(R * H * 2));
      }
      for (int l : cfg_.index_sources) {
        if (!cfg_.needs_index_sel(l)) continue;
        k::CsaSel &sl = K.sel[static_cast<size_t>(l)];
        sl.ids = static_cast<int32_t *>(dev(R * cs.top_k * 4));
        sl.n = static_cast<int32_t *>(dev(R * 4));
        if (l == cs.cand_src) {
          sl.blocks = static_cast<int32_t *>(dev(R * cs.cand_blocks * 4));
          sl.nblocks = static_cast<int32_t *>(dev(R * 4));
        }
      }
      auto &is = K.isc;
      is.yx = static_cast<float *>(dev(R * 1056 * 4));
      is.yiq = static_cast<float *>(dev(R * k::kCsaIdxHeads * k::kCsaIdxDim * 4));
      is.score_stride = k::csa_score_stride(max_rows_all);
      is.score = static_cast<uint32_t *>(dev(R * static_cast<size_t>(is.score_stride) * 4));
      is.cnt = static_cast<int32_t *>(dev(R * 4));
      is.cand_key = static_cast<uint32_t *>(dev(R * 16 * 512 * 4));
      is.cand_id = static_cast<int32_t *>(dev(R * 16 * 512 * 4));
      is.cand_n = static_cast<int32_t *>(dev(R * 16 * 4));
    }
    // the n-gram add
    if (!S.eng.layers.empty()) K.esc.emb = static_cast<bf16 *>(dev(R * S.eng.shape.emb * 2));
    if (!S.eng.layers.empty()) K.esc.kv = static_cast<float *>(dev(R * S.eng.shape.kv_n() * 4));
    // MoE: one routing record per slot (route_ids and the dumps read them after the step)
    const auto msh = S.moe.shape_of(c);
    K.msc.logits = static_cast<float *>(dev(R * S.moe.w[static_cast<size_t>(c)][cfg_.first_layer].router.n * 4));
    K.msc.route = static_cast<k::MoeRoute *>(dev(sizeof(k::MoeRoute) * static_cast<size_t>(M)));
    K.msc.h = static_cast<bf16 *>(dev(k::moe_h_elems(msh) * 2));
    K.msc.partial = static_cast<float *>(dev(k::moe_partial_elems(msh) * 4));
    K.mw.inbox = static_cast<uint32_t *>(alloc_intra_socket_mailbox(fab, this, c, nc_, k::moe_wire_words(msh) * 4));
    K.mem.push_back(K.mw.inbox);
    K.mw.error = K.err + 16;
    // the first timed-out take's record of each wire (comm/wire.hpp): armed here, read with the error words
    q.memset(K.err, 0, 128);
    q.fill(K.err + k::kWireCapAt, k::kWireCapArmed, 1);
    q.fill(K.err + 16 + k::kWireCapAt, k::kWireCapArmed, 1);
    q.wait();
    cards_.push_back(std::move(card));
  }
  if (!opt_.host_attention && (nc_ == 4 || nc_ == 8)) {
    const size_t bytes = k::csa_index_mail_bytes(4) / 4;
    std::array<uint32_t *, 8> inbox{};
    for (int c = 0; c < nc_; ++c) {
      inbox[static_cast<size_t>(c)] =
          static_cast<uint32_t *>(alloc_intra_socket_mailbox(fab, this, c, nc_, bytes));
      cards_[static_cast<size_t>(c)]->mem.push_back(inbox[static_cast<size_t>(c)]);
      fab.compute(static_cast<size_t>(c)).memset(inbox[static_cast<size_t>(c)], 0xff, bytes).wait_and_throw();
    }
    for (int c = 0; c < nc_; ++c) {
      auto &tp = cards_[static_cast<size_t>(c)]->isc.tp;
      tp = {c, nc_, nullptr, cards_[static_cast<size_t>(c)]->err};
      tp.host_mailbox = false;
      for (int i = 0; i < 4; ++i) tp.inbox[i] = inbox[static_cast<size_t>((c / 4) * 4 + i)];
    }
  }
  if (tier_budget.tiering && aba_)
    throw std::invalid_argument("XEN_DS41_PP2_LAYERS has no code for KV pages in system RAM: use fewer slots, a smaller context or --kv-pool-tokens");
  if (aba_ && pp_) {
    pp_->link_groups(*this);
    pp_->encoder.feeds_drafter_ = head_->spark != nullptr;
  }
  if (tier_budget.tiering) {
    kv_tier_ = std::make_shared<CsaKvTierRuntime>(fab_, cfg_, kv_fmt_, nc_, slots_, cap_, cards_, tier_cfg);
    kv_tier_->attach_index_page_tables(cards_);
    if (!encoder) {
      std::fprintf(stderr, "deepseek41: CSA sparse KV tiering auto-enabled (saved %.2f GiB VRAM across %d cards, %.2f GiB DDR4 shadow)\n",
                   static_cast<double>(tier_budget.saved_vram_total) / kGiB, nc_,
                   static_cast<double>(tier_budget.ram_shadow_total) / kGiB);
    }
  }
  k::WireQuad pq, mq;  // TP4/TP8: multi-card recursive-doubling wires
  pq.cards = mq.cards = nc_;
  for (int c = 0; c < nc_ && (nc_ == 4 || nc_ == 8); ++c) pq.inbox[static_cast<size_t>(c)] = cards_[static_cast<size_t>(c)]->pw.inbox, mq.inbox[static_cast<size_t>(c)] = cards_[static_cast<size_t>(c)]->mw.inbox;
  std::array<float *, k::kWireOctMax> pw_hold{}, mw_hold{};
  std::array<uint32_t *, k::kWireOctMax> pw_sent{}, mw_sent{};
  if (nc_ == 8) {
    pq.dma.n_max = mq.dma.n_max = H;
    const size_t db = k::oct_dma_buf_elems(H) * sizeof(float), hb = 2ull * static_cast<size_t>(k::kPairRows) * static_cast<size_t>(H) * sizeof(float);
    for (int c = 0; c < nc_; ++c) {
      Card &K = *cards_[static_cast<size_t>(c)];
      auto &q = fab.compute(static_cast<size_t>(c));
      auto dalloc = [&](size_t bytes) {
        void *p = fab.alloc(static_cast<size_t>(c), bytes);
        K.mem.push_back(p);
        q.memset(p, 0, bytes);
        return p;
      };
      auto halloc = [&](size_t bytes) {
        void *p = fab.alloc_host(c, bytes);
        K.mem.push_back(p);
        std::memset(p, 0, bytes);
        return p;
      };
      pq.dma.buf[static_cast<size_t>(c)] = static_cast<float *>(dalloc(db));
      mq.dma.buf[static_cast<size_t>(c)] = static_cast<float *>(dalloc(db));
      pq.dma.flags[static_cast<size_t>(c)] = static_cast<uint32_t *>(halloc(k::kOctDmaFlagBytes));
      mq.dma.flags[static_cast<size_t>(c)] = static_cast<uint32_t *>(halloc(k::kOctDmaFlagBytes));
      pw_hold[static_cast<size_t>(c)] = static_cast<float *>(dalloc(hb));
      mw_hold[static_cast<size_t>(c)] = static_cast<float *>(dalloc(hb));
      pw_sent[static_cast<size_t>(c)] = static_cast<uint32_t *>(dalloc(k::kOctDmaFlagBytes));
      mw_sent[static_cast<size_t>(c)] = static_cast<uint32_t *>(dalloc(k::kOctDmaFlagBytes));
      q.wait();
    }
    ready_hop3_peer_copies(fab, pq.dma.buf, &mq.dma.buf);
  }
  for (int c = 0; c < nc_; ++c) {
    Card &K = *cards_[static_cast<size_t>(c)];
    auto &q = fab.compute(static_cast<size_t>(c));
    if (nc_ == 4 || nc_ == 8) {
      K.pw.quad = pq, K.mw.quad = mq;
      K.pw.quad.card = K.mw.quad.card = c;
      if (nc_ == 8) {
        K.pw.quad.dma.hold = pw_hold[static_cast<size_t>(c)], K.pw.quad.dma.sent = pw_sent[static_cast<size_t>(c)];
        K.mw.quad.dma.hold = mw_hold[static_cast<size_t>(c)], K.mw.quad.dma.sent = mw_sent[static_cast<size_t>(c)];
      } else if (opt.pp2_tp4) {
        K.mw.quad.dma.hold = K.csc.partial;
      }
    } else {
      K.pw.peer_inbox = cards_[static_cast<size_t>(c ^ 1)]->pw.inbox;
      K.mw.peer_inbox = cards_[static_cast<size_t>(c ^ 1)]->mw.inbox;
    }
    k::pair_wire_init(q, H, K.pw.inbox, nc_).wait();
    k::moe_wire_init(q, S.moe.shape_of(c), K.mw.inbox).wait();
  }
  if (nc_ == 4 || nc_ == 8) {
    for (int c = 0; c < nc_; ++c) {
      auto &q = fab.compute(static_cast<size_t>(c));
      k::prewarm_quad_ce(q, cards_[static_cast<size_t>(c)]->pw.quad);
      k::prewarm_quad_ce(q, cards_[static_cast<size_t>(c)]->mw.quad);
    }
  }

  // ---- the routed experts: hot ones in the VRAM that is left, cold ones in the GGUF page cache ----
  std::vector<double> rank;  // [MoE slot][expert] (every layer is a slot)
  {
    // A hot expert is on every card (TP), so the card with the least room after its reserve sets the hot budget.
    double free_now = -1, room_now = -1;
    for (int c = 0; c < nc_; ++c) {
      const auto v = l0::vram_state(loader.info(fab.rank_index(static_cast<size_t>(c))));
      if (!v.ok) {
        free_now = -1;
        break;
      }
      const double reserve = opt.reserve_gib * kGiB;
      free_now = free_now < 0 ? static_cast<double>(v.free) : std::min(free_now, static_cast<double>(v.free));
      room_now = room_now < 0 ? v.free - reserve : std::min(room_now, v.free - reserve);
    }
    if (free_now < 0 && opt.hot_bytes_per_card < 0) throw std::runtime_error("deepseek41 model: sysman free VRAM unavailable; set hot_bytes_per_card");
    int64_t hot = opt.hot_bytes_per_card;
    if (free_now >= 0) {
      ls_.free_after_dense_gib = free_now / kGiB;
      const int64_t room = std::max<int64_t>(0, static_cast<int64_t>(room_now));
      hot = hot < 0 ? room : std::min(hot, room);
    }
    {  // The prompt group's cold stream path (prompt_stream.hpp): reserve ring/scratch VRAM from the hot budget
      // only for explicit XEN_DS_PROMPT_STREAM=1 or auto cold MXFP4 loads (never evict experts on resident packs).
      const PromptStreamEnv pse = prompt_stream_env();
      const bool group_may = util::env_int("XEN_DS_PROMPT_GROUP").value_or(1) > 0 && !opt.host_attention && opt.dump_dir.empty();
      bool cold_mxfp4 = false;
      if (pse.auto_resident && group_may && hot >= 0 && (nc_ == 8 || opt.pp2_tp4)) {
        try {
          const auto types = read_layer_types(dir, full_layers);
          const auto per_layer = card_expert_bytes_by_layer(cfg_, types, nc_, true, true);
          uint64_t stage_bytes = 0;
          bool has_mxfp4 = false;
          for (int m = cfg_.first_layer; m < cfg_.layer_end(); ++m) {
            if (!cfg_.owns(m)) continue;
            stage_bytes += per_layer[static_cast<size_t>(m)];
            if (types[static_cast<size_t>(m)].gu == "mxfp4" || types[static_cast<size_t>(m)].dn == "mxfp4")
              has_mxfp4 = true;
          }
          cold_mxfp4 = has_mxfp4 && stage_bytes > static_cast<uint64_t>(hot);
        } catch (...) {
          cold_mxfp4 = false;
        }
      }
      const bool want_cold_stream = pse.on || (pse.auto_resident && cold_mxfp4);
      const bool xchg_ok = !opt.exchange.on || pse.xchg_for(cold_mxfp4);
      if (want_cold_stream && group_may && xchg_ok && hot >= 0 && (nc_ == 2 || nc_ == 8 || opt.pp2_tp4)) {
        stream_reserve_ = pse.cold_reserve_bytes(cold_mxfp4, hot);
        hot -= stream_reserve_;
      }
    }
    if (!opt.rank_file.empty()) rank = model::read_route_counts(opt.rank_file, full_layers, E);
    if (L < full_layers) {  // a truncated trunk: the store keeps every layer of XIQ.json; the first L layers rank first
      if (rank.empty()) rank.assign(static_cast<size_t>(full_layers) * E, 0.0);
      for (size_t i = 0; i < rank.size(); ++i) rank[i] = i < static_cast<size_t>(L) * E ? rank[i] + 1e12 : 0.0;
    }
    common::IqStoreConfig sc;
    sc.first_layer = 0, sc.layers = full_layers, sc.experts = E, sc.hidden = H, sc.inter = cfg_.moe_inter, sc.cards = nc_;
    experts_ = std::make_unique<common::IqExpertStore>(fab, sc);
    common::IqStoreOptions so;
    so.model_dir = dir;
    so.first_layer = cfg_.first_layer;
    so.end_layer = cfg_.end_layer;
    so.gap_first = cfg_.gap_first, so.gap_end = cfg_.gap_end;
    so.hot_bytes_per_card = hot;
    so.rank = rank.empty() ? nullptr : &rank;
    so.threads = opt.threads;
    so.populate = false;  // MADV_POPULATE_READ reads only about 1.3 GB/s; the warm read after load is faster
    so.warm_gib = opt.warm_gib;
    so.direct_lru = true;  // XEN_DIRECT_LRU and the cold experts' size decide (iq_expert_store.hpp)
    so.direct_full = util::env_unless_zero("XEN_DIRECT_FULL") && util::env_text("XEN_DIRECT_LRU") != "0";
    if (opt.exchange.on && opt.exchange.limit > 0) so.spares = common::ExpertExchange::spares_for(opt.exchange.limit, true);
    experts_->load(so);
    ls_.experts_s = experts_->stats().load_s;
    warm_hold_ms_ = so.warm_gib > 0 ? warm_hold_ms_env() : 0;
    if (warm_hold_ms_ > 0)
      std::fprintf(stderr, "deepseek41: XEN_DS_WARM_STOP_DECODE: each decode step pauses the warm read for %.0f ms\n", warm_hold_ms_);
    ls_.cold_bytes = experts_->stats().cold_bytes;
  }
  for (int m = cfg_.first_layer; m < cfg_.layer_end(); ++m) {
    if (!cfg_.owns(m)) continue;
    if (experts_->layout(m).inter_c() != S.moe.shape.inter_local())
      throw std::runtime_error("deepseek41 model: XIQ card blobs of slot " + std::to_string(m) + " do not split the inner size as the MoE shape does");
    ls_.hot_experts += experts_->hot_count(m);
  }
  ls_.cold_experts = static_cast<int64_t>(cfg_.owned_layers()) * E - ls_.hot_experts;
  for (int c = 0; c < nc_; ++c) {
    Card &K = *cards_[static_cast<size_t>(c)];
    auto &q = fab.compute(static_cast<size_t>(c));
    ls_.hot_bytes[static_cast<size_t>(c)] = experts_->hot_bytes(c);
    std::vector<const uint8_t *> t(static_cast<size_t>(M) * E);
    std::vector<uint8_t> cf(t.size(), 0);
    for (int m = cfg_.first_layer; m < cfg_.layer_end(); ++m)
      for (int e = 0; e < E && cfg_.owns(m); ++e) {
        const size_t i = static_cast<size_t>(m) * E + e;
        if (experts_->hot(m, e)) {
          t[i] = experts_->card_blob(m, e, c);
        } else {  // the pool's (flag 2): the route hands the handle to the pool, no kernel reads it
          t[i] = reinterpret_cast<const uint8_t *>(common::IqExpertStore::handle(m, e));
          cf[i] = 2;
        }
      }
    K.tab = static_cast<const uint8_t **>(fab.alloc(static_cast<size_t>(c), t.size() * 8));
    K.cold = static_cast<uint8_t *>(fab.alloc(static_cast<size_t>(c), std::max<size_t>(cf.size(), 4096)));
    K.mem.push_back(K.tab);
    K.mem.push_back(K.cold);
    q.memcpy(K.tab, t.data(), t.size() * 8);
    q.memcpy(K.cold, cf.data(), cf.size()).wait();
    for (int m = cfg_.first_layer; m < cfg_.layer_end(); ++m) {
      if (!cfg_.owns(m)) continue;
      k::MoeWeights &w = S.moe.w[static_cast<size_t>(c)][static_cast<size_t>(m)];
      w.blobs = K.tab + static_cast<size_t>(m) * E;
      w.cold = K.cold + static_cast<size_t>(m) * E;
      w.iq = experts_->layout(m);
    }
  }
  setup_moe_cpu();
  if (cpu_on_) step_cap_ = std::min(step_cap_, std::min(k::kMoeCpuRows, k::kMoeCpuMax / std::max(1, cfg_.topk)));
  // Align PP2 step_cap_ across Stage 0 and Stage 1 before either stage allocates prompt-group CSA selections.
  if (pp_) {
    const int aligned_cap = std::min(step_cap_, pp_->encoder.step_cap_);
    step_cap_ = aligned_cap;
    pp_->encoder.step_cap_ = aligned_cap;
  }
  if (opt.exchange.on) setup_exchange(rank);

  // ---- the n-gram table (direct reads / prewarm from standalone override or XIQ.json shard) and host attention ----
  if (!S.eng.layers.empty()) {
    EngramTable::Options table_opt;
    if (aba_) table_opt.numa_dup = 0;  // both groups open it: a copy per socket would take its bytes two times
    table_ = EngramTable::open_for_pack(dir, table_opt);
  }
  if (opt.host_attention) {
    hattn_ = std::make_unique<HostAttn>(ck_, cfg_, opt.threads);
    ls_.attention = "host (csa_ref, fp32 weights read at each layer's first use)";
  } else {
    ls_.attention = "device (csa_prep, csa_index, csa_decode)";
  }
  // Stage 0 defers setup_group until Stage 1 aligns step_cap_ across both sockets (supports both resident and cold PP2).
  if (pp_) {
    pp_->encoder.setup_group(loader);
    pp_->encoder.fab_.mail_seal();
    if (pp_->encoder.group_) setup_group(loader);
    group_rows_ = std::min(group_rows_, pp_->encoder.group_rows_);
    if (group_rows_) {
      ls_.prompt_group = "PP2 pipelined groups of up to " + std::to_string(group_rows_) + " rows, stage 1 " + ls_.prompt_group;
    } else {
      pp_->encoder.release_group();
      release_group();
      ls_.prompt_group = "PP2 pipelined steps";
    }
    const std::string gap = aba_ ? std::to_string(cfg_.gap_first - 1) + " and " + std::to_string(cfg_.gap_end) + "-" : "";
    std::fprintf(stderr, "deepseek41 PP2: cards 4-7 layers %d-%s%d, per card dense %llu hot %lld per slot %llu bytes, %lld cold experts\n",
                 cfg_.first_layer, gap.c_str(), cfg_.layer_end() - 1,
                 static_cast<unsigned long long>(ls_.dense_bytes[0]), static_cast<long long>(ls_.hot_bytes[0]),
                 static_cast<unsigned long long>(ls_.slot_bytes), static_cast<long long>(ls_.cold_experts));
  } else if (!opt.pp2_tp4) {
    setup_group(loader);
  }
  fab_.mail_seal();  // all peer inbox fills have completed
  ls_.total_s = since_s(t_all);
  for (int sl = 0; sl < slots_; ++sl) begin_sequence(sl);
}

void Model::drain() {
  async_draft_pending_ = false;
  async_draft_slots_.clear();
  async_draft_depth_ = 0;
  if (TreeCommitState *tcs = tree_commit_get(this)) {
    tcs->async_from_tree = false;
    tcs->async_is_beam = false;
    tcs->commit_pending = false;
  }
  if (KprofState *kp = fab_.profiling() ? kprof_get(this) : nullptr) kp->dspark.async_active = false;
  if (pp_) {
    pp_->carry = {};
    pp_->preview = {};
    pp_->encoder.drain();
    for (auto &handoff : pp_->handoff) handoff.drain();
    for (auto &handoff : pp_->front) handoff.drain();
  }
  if (head_) head_->reset_lanes();
  if (kv_tier_) kv_tier_->drain_nothrow();
  fab_.drain();
  // A submission failure can leave uploads without a dependent compute event.
  if (group_)
    for (auto &card : group_->card)
      if (card.eng_queue) card.eng_queue->wait();
}

Model::~Model() {
  drain();  // with the CPU pools alive: a kernel still on a card may wait for a pool's answer
  tree_commit_release(this);
  kprof_release(this);
  prefix_.reset();
  kv_tier_.reset();
  graph_.reset();
  front_graph_.reset();
  if (exchange_ && opt_.pp2_tp4 && !pp_)  // the server prints stage 1's line
    std::fprintf(stderr, "deepseek41 PP2 stage 0: expert exchange since load: %s\n", exchange_->stats_line().c_str());
  exchange_.reset();  // stops its worker and waits for its copies; it uses the store and the tables
  // the pools' threads end before the group goes: they read its mailboxes, x rows and pinned ring halves, and the host
  // buffers freed below
  for (auto &p : cpu_pool_) p.reset();
  release_group();
  experts_.reset();
  head_.reset();
  release_intra_socket_ipc(fab_, this);
  for (auto &card : cards_)
    for (void *ptr : card->mem) fab_.release(ptr);
  for (void *ptr : set_mem_) fab_.release(ptr);
  if (seg_pin_) fab_.release(seg_pin_);
  if (tree_mask_pin_) fab_.release(tree_mask_pin_);
  if (eng_pin_) fab_.release(eng_pin_);
}

// The live expert exchange: card 0 counts the reads of the decode steps (1 row, or one row of each of several sequences:
// submit gives them hits_), the exchange changes the cards' tables at step boundaries (run_step calls tick after the CPU
// timeout check).
void Model::setup_exchange(const std::vector<double> &rank) {
  if (!cpu_on_) {
    ls_.exchange = "off (every expert is in VRAM)";
    return;
  }
  const int M = cfg_.moe_layers(), E = cfg_.experts;
  const size_t n = static_cast<size_t>(M) * E;
  auto &q = fab_.compute(0);
  hits_ = static_cast<uint32_t *>(fab_.alloc(0, n * 4));
  cards_[0]->mem.push_back(hits_);
  q.memset(hits_, 0, n * 4).wait();
  common::ExchangeTables t;
  t.slots = M, t.experts = E, t.topk = cfg_.topk;
  t.first = cfg_.first_layer, t.end = cfg_.layer_end();  // every layer is a slot; a PP2 stage has its own part
  t.gap_first = cfg_.gap_first, t.gap_end = cfg_.gap_end;
  for (int c = 0; c < nc_; ++c) {
    t.tab.push_back(cards_[static_cast<size_t>(c)]->tab);
    t.cold.push_back(cards_[static_cast<size_t>(c)]->cold);
  }
  t.hits = hits_;
  t.rank = rank.empty() ? nullptr : &rank;
  common::ExchangeOptions o = opt_.exchange;
  // the worker on the first core after the pools (card c's pool takes cores c x threads and up)
  const int hw = static_cast<int>(std::max(1u, std::thread::hardware_concurrency()));
  const int threads = std::clamp(opt_.moe_cpu.threads, 1, 64), first_free = nc_ * threads;
  if (opt_.pp2_tp4) {
    // each stage has its own worker and scorer, on the stage's socket and inside the process's CPU mask
    if (o.worker_cpu < 0) o.worker_cpu = k::moe_cpu_helper_cpu(pp_ ? 1 : 0, threads);
  } else if (o.worker_cpu < 0 && first_free < hw) {
    o.worker_cpu = first_free;
  }
  exchange_ = std::make_unique<common::ExpertExchange>(fab_, *experts_, t, o);
  ls_.exchange = exchange_->setup_line();
}

void Model::setup_moe_cpu() {
  MoeCpuOptions o = opt_.moe_cpu;
  if (ls_.cold_experts == 0) {
    ls_.moe_cpu = "off (every expert is in VRAM)";
    return;
  }
  const std::string cold = std::to_string(ls_.cold_experts) + " cold experts";
  if (o.mode != "auto" && o.mode != "avx512" && o.mode != "avx2")
    throw std::invalid_argument("deepseek41 model: " + cold + " need the MoE CPU pool; moe_cpu mode must be auto, avx512 or avx2");
  if (cfg_.topk > k::kMoeCpuMax) throw std::runtime_error("deepseek41 model: top-k past the CPU pool's request size");
  const k::MoeCpuIsa isa = k::moe_cpu_detect(o.mode);
  const int asked = std::clamp(o.threads, 1, 64), threads = nc_ == 4 || nc_ == 8 ? k::moe_cpu_fit_threads(asked) : asked;
  if (threads != asked)
    std::fprintf(stderr, "deepseek41 model: MoE CPU pools: %d threads per card in place of %d (the cores in the CPU mask)\n", threads, asked);
  opt_.moe_cpu.threads = threads;  // setup_exchange reads it
  const int hw = static_cast<int>(std::max(1u, std::thread::hardware_concurrency()));
  if (const std::optional<long long> e = util::env_int("XEN_DS_CPU_TIMEOUT_MS"))  // debug: a cold page cache (first full-pack runs) reads the drive
    o.timeout_ms = static_cast<int>(std::clamp<long long>(*e, 1, 600000));  // empty: --moe-cpu-timeout-ms
  opt_.moe_cpu.timeout_ms = o.timeout_ms;  // the timeout message names the bound in force
  if (const std::optional<std::string_view> e = util::env_text("XEN_DS_TEST_POOL_STALL_FILE"); e && !e->empty())  // test only: Model::step's one-shot pool stall
    test_stall_file_ = std::string(*e);
  const bool batch_prefetch = util::env_unless_zero("XEN_COLD_BATCH_PREFETCH");  // 0: off, for A/B runs
  // moe_cpu.timeout_ms alone sets the bound (the step bound, XEN_STEP_WAIT_MS, does not cut it): a cold expert's first
  // read from the drive can take longer than a step's other waits
  const uint64_t cycles = k::wait_ticks_ms(static_cast<uint64_t>(std::max(1, o.timeout_ms)));
  const int M = cfg_.moe_layers(), H = cfg_.hidden;
  iq_lay_.clear();
  for (int m = 0; m < M; ++m) iq_lay_.push_back(experts_->layout(m));
  for (int c = 0; c < nc_; ++c) {
    Card &K = *cards_[static_cast<size_t>(c)];
    auto *mail = static_cast<k::MoeCpuMail *>(fab_.alloc_host(c, std::max<size_t>(4096, sizeof(k::MoeCpuMail))));
    std::memset(mail, 0, sizeof(k::MoeCpuMail));
    auto *xh = static_cast<bf16 *>(fab_.alloc_host(c, static_cast<size_t>(k::kMoeCpuRows) * H * 2));
    std::memset(static_cast<void *>(xh), 0, static_cast<size_t>(k::kMoeCpuRows) * H * 2);
    auto *yh = static_cast<float *>(fab_.alloc_host(c, static_cast<size_t>(k::kMoeCpuMax) * k::kMoeCpuRows * H * 4));
    auto *state = static_cast<uint32_t *>(fab_.alloc(static_cast<size_t>(c), 4096));
    K.mem.push_back(mail), K.mem.push_back(xh), K.mem.push_back(yh), K.mem.push_back(state);
    k::moe_cpu_state_init(fab_.compute(static_cast<size_t>(c)), state).wait();
    k::MoeCpuShape cs;
    cs.hidden = H, cs.span.len = iq_lay_[0].inter_c();
    cs.card = moe_global_card(c, pp_ != nullptr), cs.cards = nc_;
    cs.iq = iq_lay_.data();
    cs.resolve = &resolve_cold;
    cs.resolve_ctx = experts_.get();
    if (experts_->needs_pin()) cs.pin = &pin_cold, cs.unpin = &unpin_cold;  // moving cache (LRU or live exchange)
    else if (batch_prefetch) cs.advise = experts_->full() ? &common::IqExpertStore::advise_resident : &advise_cold,
                             cs.advise_ctx = experts_->full() ? experts_->cold_advice_context(c) : experts_.get();
    cs.act_clamp = sets_->moe.shape.act_clamp;
    k::MoeCpuOptions po;
    po.isa = isa, po.threads = threads, po.pct = 100, po.min_rows = 1, po.timeout_ms = o.timeout_ms;
    po.first_core = (cs.card + 1) * threads <= hw ? cs.card * threads : -1;
    cpu_pool_[c] = std::make_unique<k::MoeCpuPool>(cs, po, mail, reinterpret_cast<const uint16_t *>(xh), yh);
    k::MoeCpuLink &lk = cpu_link_[c];
    lk.mail = mail, lk.x = xh, lk.y = yh, lk.state = state;
    lk.min_rows = 1, lk.min_cold = 1, lk.wait_cycles = cycles, lk.no_fallback = true;
  }
  cpu_on_ = true;
  char b[320];
  std::snprintf(b, sizeof b, "on: %s, %d threads per card (%s), every cold expert (%lld), wait bound %llu ms = %llu GT ticks (the time at %.1f GHz; less at a higher GT clock)",
                k::moe_cpu_isa_name(isa), threads, nc_ * threads <= hw ? "pinned" : "unpinned", static_cast<long long>(ls_.cold_experts),
                static_cast<unsigned long long>(cycles / k::kGtTicksPerMsMin), static_cast<unsigned long long>(cycles), static_cast<double>(k::kGtTicksPerMsMin) / 1e6);
  ls_.moe_cpu = b;
  if (experts_->full()) ls_.moe_cpu += "; every cold expert in host memory (the store's full slab; XEN_DIRECT_FULL=0 turns it off)";
  else if (experts_->direct()) ls_.moe_cpu += "; cold experts in the direct cache (XEN_DIRECT_LRU=0 turns it off)";
  else ls_.moe_cpu += batch_prefetch ? "; cold batch prefetch on (XEN_COLD_BATCH_PREFETCH=0 turns it off, at most " +
                                      std::to_string(common::IqExpertStore::advise_cold_max()) + " experts per request)"
                                : std::string("; cold batch prefetch off (XEN_COLD_BATCH_PREFETCH=0)");
  if (!test_stall_file_.empty()) ls_.moe_cpu += "; TEST: a pool stall when " + test_stall_file_ + " exists";
}

// The attention states need no reset: a row reads only positions <= its own, all written in this sequence (csa.hpp).
void Model::begin_sequence(int slot) {
  if (slot < 0 || slot >= slots_) throw std::invalid_argument("deepseek41 model: slot " + std::to_string(slot) + " of " + std::to_string(slots_));
  drain_async_draft();
  for (int c = 0; c < nc_; ++c) fab_.compute(static_cast<size_t>(c)).wait();
  if (TreeCommitState *tcs = tree_commit_get(this)) {
    tcs->async_from_tree = false;
    tcs->async_is_beam = false;
    tcs->commit_pending = false;
  }
  async_draft_pending_ = false;
  async_draft_slots_.clear();
  async_draft_depth_ = 0;
  if (pp_) {
    pp_->carry = {};
    pp_->preview = {};
    pp_->encoder.begin_sequence(slot);
    pp_->prefix.clear();
  }
  if (head_) head_->reset_lanes();
  if (slot == native_tree_slot_) native_tree_slot_ = -1;
  if (hattn_) hattn_->reset();
  if (dspark_) dspark_->reset();
  if (head_->spark) head_->spark->reset(slot);
  if (kv_tier_ && kv_tier_->enabled()) {
    kv_tier_->tier().release_slot(slot);
    kv_tier_->upload_all_dirty_tables();
  }
  seq_[slot].clear();
  pos_[slot] = 0;
  prompt_end_[slot] = 0;
  prompt_skipped_[slot] = false;
  upper_from_[slot] = 0;
}

void Model::kv_tier_prepare_write(int slot, int64_t pos0, int64_t tokens) {
  if (!kv_tier_ || !kv_tier_->enabled() || slot < 0 || tokens <= 0) return;
  auto &tier = kv_tier_->tier();
  CsaTierPlan plan;
  for (size_t sidx = 0; sidx < tier.num_sources(); ++sidx) {
    auto &src = tier.source_at(sidx);
    const int64_t r0 = std::max<int64_t>(0, pos0) / src.ratio;
    const int64_t r1 = (pos0 + tokens - 1) / src.ratio;
    const int64_t nrows = r1 - r0 + 1;
    plan.clear();
    if (!src.table.prepare_write(slot, r0, nrows, plan))
      throw std::runtime_error("deepseek41: CSA KV tier prepare_write failed for slot " + std::to_string(slot));
    kv_tier_->execute_plan(sidx, plan, cards_);
  }
}

// The step's n-gram rows, on the host before the submission: ids from the last 4 tokens of the row's sequence, the 48
// rows per token from the cache or the drive, decoded to bf16, then split by table layer into the pinned buffer the
// engram_add launches copy from. The step submits the first layer while the reads run.
void Model::table_ids(const int32_t *tokens, int rows, int64_t pos, int slot, int row0) {
  std::vector<int32_t> &seq = seq_[slot];
  seq.resize(static_cast<size_t>(pos));  // the tokens of the steps so far
  seq.insert(seq.end(), tokens, tokens + rows);
  table_->ids(seq.data(), pos, rows, eng_ids_.data() + static_cast<size_t>(row0) * kEngramRowsPerToken);
}

void Model::table_finish(int rows, uint16_t *dst, int ld_rows) {
  eng_rows_.resize(static_cast<size_t>(rows) * kEngramLayers * kEngramDim);
  table_->finish(eng_rows_.data());
  const size_t E = static_cast<size_t>(kEngramDim), R = static_cast<size_t>(ld_rows);  // dst: [table layer][ld_rows][E]
  for (int i = 0; i < kEngramLayers; ++i)
    for (int r = 0; r < rows; ++r)
      std::memcpy(dst + (static_cast<size_t>(i) * R + r) * E, eng_rows_.data() + (static_cast<size_t>(r) * kEngramLayers + i) * E, E * 2);
}

void Model::table_rows(const int32_t *tokens, int rows, int64_t pos, uint16_t *dst, int ld_rows, int slot) {
  const auto t0 = std::chrono::steady_clock::now();
  eng_ids_.resize(static_cast<size_t>(rows) * kEngramRowsPerToken);
  table_ids(tokens, rows, pos, slot, 0);
  table_->start(eng_ids_.data(), rows);
  table_finish(rows, dst, ld_rows);
  t_.table += since_ms(t0);
}

void Model::step(const int32_t *tokens, int rows, int slot) {
  if (rows < 1 || rows > step_cap_) throw std::invalid_argument("deepseek41 model: rows 1.." + std::to_string(step_cap_));
  if (slot < 0 || slot >= slots_) throw std::invalid_argument("deepseek41 model: slot " + std::to_string(slot) + " of " + std::to_string(slots_));
  if (pos_[slot] + rows > cap_) throw std::runtime_error("deepseek41 model: the step passes the context (" + std::to_string(cap_) + " tokens)");
  if (pp_) return pipeline_step(tokens, rows, &slot, 0);
  run_step(tokens, rows, &slot, 0);
}

void Model::step_slots(const int *slot, const int32_t *tokens, int n) {
  if (n < 1 || n > slots_) throw std::invalid_argument("deepseek41 model: a step carries 1.." + std::to_string(slots_) + " sequences");
  if (n == 1) return step(tokens, 1, slot[0]);  // the 1-row step
  uint32_t seen = 0;
  for (int r = 0; r < n; ++r) {
    if (slot[r] < 0 || slot[r] >= slots_ || (seen >> slot[r] & 1u)) throw std::invalid_argument("deepseek41 model: a step's slots must be different slots of the model");
    seen |= 1u << slot[r];
    if (pos_[slot[r]] + 1 > cap_) throw std::runtime_error("deepseek41 model: the step passes the context (" + std::to_string(cap_) + " tokens)");
  }
  if (pp_) return pipeline_step(tokens, n, slot, 1);
  run_step(tokens, n, slot, 1);
}

int Model::verify_rows_cap(int width) const {
  return pp_ ? pp2::verify_rows_cap(step_cap_, width) : step_cap_;
}

void Model::verify_batch(const std::vector<int> &slots, const int32_t *tokens, int rows_per_slot) {
  const int max_rps = draft_depth()
                          ? std::max(1 + draft_depth() + (tree_enabled() ? 2 : 0),
                                     tree_enabled() ? spark::markov_tree_max_nodes : 0)
                          : std::min(step_cap_, 32);
  if (slots.empty() || slots.size() > size_t(slots_) || rows_per_slot < 1 ||
      rows_per_slot > max_rps || slots.size() * rows_per_slot > size_t(verify_rows_cap(rows_per_slot)))
    throw std::invalid_argument("DSpark: invalid verification batch");
  if (slots.size() == 1) return step(tokens, rows_per_slot, slots.front());
  uint32_t seen = 0;
  for (int slot : slots) {
    if (slot < 0 || slot >= slots_ || (seen & (1u << slot)) || pos_[slot] + rows_per_slot > cap_)
      throw std::invalid_argument("DSpark: duplicate slot or invalid verification range");
    seen |= 1u << slot;
  }
  const int rows = static_cast<int>(slots.size()) * rows_per_slot;
  if (pp_) return pipeline_step(tokens, rows, slots.data(), rows_per_slot);
  run_step(tokens, rows, slots.data(), rows_per_slot);
}

void Model::verify_window(const BatchWindow &win) {
  if (!win.valid(slots_, cap_) || win.empty() || win.bucket_rows > step_cap_)
    throw std::invalid_argument("DSpark: invalid verification window");
  for (const auto &seg : win.segments)
    if (seg.pos0 != pos_[seg.slot])
      throw std::invalid_argument("DSpark: verification window position mismatch");
  if (!win.has_masked_tail()) {
    int32_t toks[k::kStepRows64]{};
    for (int r = 0; r < win.active_rows; ++r) toks[r] = win.rows[static_cast<size_t>(r)].token;
    if (win.segments.size() == 1) return step(toks, win.active_rows, win.segments[0].slot);
    if (win.is_uniform()) {
      const int rps = win.segments[0].rows;
      const int max_rps = draft_depth()
                              ? std::max(1 + draft_depth() + (tree_enabled() ? 2 : 0),
                                         tree_enabled() ? spark::markov_tree_max_nodes : 0)
                              : std::min(step_cap_, 32);
      if (rps <= max_rps && win.active_rows <= verify_rows_cap(rps)) {
        std::vector<int> slots;
        slots.reserve(win.segments.size());
        for (const auto &seg : win.segments) slots.push_back(seg.slot);
        return verify_batch(slots, toks, rps);
      }
    }
  }
  if (pp_) return pipeline_window(win);
  run_window(win, true);
}

bool Model::beam_tree_enabled() const { return !aba_ && head_->spark && head_->spark->beam_tree_enabled(); }

spark::MarkovBeamTree Model::draft_beam_tree(int slot, int32_t anchor, int depth, int budget) {
  if (!beam_tree_enabled() || slot < 0 || slot >= slots_ || anchor < 0 || anchor >= cfg_.vocab || depth < 1) {
    drain_async_draft();
    throw std::invalid_argument("DSpark: invalid beam tree draft request");
  }
  depth = std::min({depth, draft_depth(), static_cast<int>(cap_ - pos_[slot] - 1)});
  spark::MarkovBeamTree tree{};
  if (depth <= 0) {
    drain_async_draft();
    tree.count = 1;
    tree.ids[0] = anchor;
    tree.parent[0] = -1;
    tree.step_prob[0] = 1.f;
    tree.cum_prob[0] = 1.f;
    NativeTreeMask::build_unchecked(tree.parent, 1, tree.mask);
    return tree;
  }
  TreeCommitState *tcs = tree_commit_get_or_init(this);
  tcs->last_beam_depth = depth;
  const auto cur_sp = (slot >= 0 && slot < spark::markov_max_slots)
                          ? spark::active_slot_sample_params()[static_cast<size_t>(slot)]
                          : spark::MarkovSampleParams{};
  KprofState *kp = fab_.profiling() ? kprof_get(this) : nullptr;
  bool hit = false;
  if (pp_ && cur_sp.inv_temp == 0.f && pp_->carry.pearl.take_beam_tree(slot, pos_[slot], anchor, tree)) {
    drain_async_draft();
    hit = true;
  } else if (async_draft_pending_ && tcs->async_from_tree && tcs->async_is_beam &&
             async_draft_slots_.size() == 1 && async_draft_slots_[0] == slot &&
             async_draft_depth_ == depth && tcs->async_anchor == anchor &&
             tcs->async_pos == pos_[slot] && cur_sp.inv_temp == 0.f &&
             tcs->async_sample.inv_temp == 0.f && cur_sp.conf_cutoff == tcs->async_sample.conf_cutoff) {
    async_draft_pending_ = false;
    async_draft_slots_.clear();
    async_draft_depth_ = 0;
    tcs->async_from_tree = false;
    tcs->async_is_beam = false;
    const bool ok = head_->spark->beam_result(tree, slot);
    if (kp && kp->dspark.async_active) {
      kp->observe_dspark(since_ms(kp->dspark.async_t0), kp->dspark.async_depth, true);
      kp->dspark.async_active = false;
    }
    if (!ok) throw std::runtime_error("DSpark wire timeout" + wire_captures());
    hit = true;
  }
  if (!hit) {
    drain_async_draft();
    std::array<const k::PairWire *, 8> wires{};
    for (int c = 0; c < nc_; ++c) wires[c] = &cards_[c]->pw;
    const auto t_ds = std::chrono::steady_clock::now();
    recorded_ |= head_->spark->submit(*head_, wires, pos_, &slot, &anchor, 1, depth);
    if (!head_->spark->beam_result(tree, slot))
      throw std::runtime_error("DSpark wire timeout" + wire_captures());
    if (kp) kp->observe_dspark(since_ms(t_ds), depth, true);
  }
  if (pp_ && pp_->continuous && cur_sp.inv_temp == 0.f)
    pp_->carry.pearl.save_beam_tree(slot, pos_[slot], anchor, depth, tree);
  const int lim = std::clamp(budget, 1, spark::markov_tree_max_nodes);
  if (tree.count > lim) {
    tree.count = lim;
    NativeTreeMask::build_unchecked(tree.parent, tree.count, tree.mask);
  }
  return tree;
}

void Model::commit_native_tree_stage(int slot, int64_t p0, const int *path, int n, bool wait_cards, bool prepare_tier) {
  kv_check_held(slot, p0, n);
  if (prepare_tier) kv_tier_prepare_write(slot, p0, n);
  const int H = cfg_.hidden;
  const int n_layers = cfg_.layer_end() - cfg_.first_layer;
  const NativeTreePath64 path_arg = NativeTreePath64::pack(path, n);
  const uint32_t p0_u = static_cast<uint32_t>(p0);
  bool contiguous = true;
  for (int j = 0; j < n; ++j) {
    if (path[j] != j) {
      contiguous = false;
      break;
    }
  }
  TreeCommitState *tcs = tree_commit_get(this);
  for (int c = 0; c < nc_; ++c) {
    auto &q = fab_.compute(static_cast<size_t>(c));
    Card &K = *cards_[static_cast<size_t>(c)];
    const NativeTreeWinLayerDesc *ddesc = (tcs && tcs->num_layers == n_layers) ? tcs->win_descs[static_cast<size_t>(c)] : nullptr;
    if (ddesc && n_layers > 0) {
      if (kv_fmt_ == k::CsaKvFmt::bf16) {
        launch_native_tree_win_gather<k::CsaKvFmt::bf16>(q, ddesc, n_layers, slot, p0_u, path_arg, n, K.seg);
      } else if (kv_fmt_ == k::CsaKvFmt::fp8) {
        launch_native_tree_win_gather<k::CsaKvFmt::fp8>(q, ddesc, n_layers, slot, p0_u, path_arg, n, K.seg);
      } else {
        launch_native_tree_win_gather<k::CsaKvFmt::fp4>(q, ddesc, n_layers, slot, p0_u, path_arg, n, K.seg);
      }
    } else {
      const size_t lat_row_bytes = k::csa_row_payload_bytes(kv_fmt_);
      const size_t scale_row_bytes = k::csa_row_scale_elems(kv_fmt_) * 2;
      seg_pin_[k::kSegPos] = static_cast<int32_t>(p0);
      seg_pin_[k::kSegSlot] = slot;
      for (int l = cfg_.first_layer; l < cfg_.layer_end(); ++l) {
        const auto &win = K.win[static_cast<size_t>(l)];
        const int rr = win.ring_rows > 0 ? win.ring_rows : k::kCsaRing;
        for (int j = 0; j < n; ++j) {
          const size_t src_idx = static_cast<size_t>(slot) * k::kCsaMaxRows + static_cast<size_t>(path[j]);
          const size_t dst_idx = static_cast<size_t>(slot) * static_cast<size_t>(rr) + static_cast<size_t>((p0 + j) % rr);
          if (win.fmt == k::CsaKvFmt::bf16) {
            q.memcpy(win.rows + dst_idx * k::kCsaLat, win.step_rows + src_idx * k::kCsaLat, lat_row_bytes);
          } else {
            q.memcpy(win.qdata + dst_idx * lat_row_bytes, win.step_qdata + src_idx * lat_row_bytes, lat_row_bytes);
            q.memcpy(win.qscale + dst_idx * k::kCsaQuantScales, win.step_qscale + src_idx * k::kCsaQuantScales, scale_row_bytes);
          }
        }
      }
      q.memcpy(K.seg, seg_pin_, k::kSegRec * 4);
    }
    k::CsaStep st;
    st.pos = K.seg;
    st.pos_bound = static_cast<int>(p0 + n);
    st.stride = k::kSegRec;
    st.seg_rows = 0;
    for (int l : cfg_.kv_sources) {
      if (!cfg_.owns(l)) continue;
      const bf16 *tx = K.tree_x[static_cast<size_t>(l)];
      if (!tx) continue;
      const bf16 *store_x = tx;
      if (!contiguous) {
        if ((H & 63) == 0) {
          launch_native_tree_row_gather(q, K.x, tx, H, path_arg, n);
        } else {
          for (int j = 0; j < n; ++j)
            q.memcpy(K.x + static_cast<size_t>(j) * H, tx + static_cast<size_t>(path[j]) * H, static_cast<size_t>(H) * 2);
        }
        store_x = K.x;
      }
      k::csa_index_store(q, sets_->csa.shape, l, n, store_x, sets_->csa.iw[static_cast<size_t>(c)][static_cast<size_t>(l)],
                         K.kv.data(), st, K.isc);
    }
  }
  if (wait_cards) {
    for (int c = 0; c < nc_; ++c) fab_.compute(static_cast<size_t>(c)).wait_and_throw();
    if (tcs) tcs->commit_pending = false;
  } else {
    tree_commit_get_or_init(this)->commit_pending = true;
  }
  if (!pp_) {
    auto &history = seq_[slot];
    for (int j = 0; j < n; ++j) history[static_cast<size_t>(p0 + j)] = history[static_cast<size_t>(p0 + path[j])];
    history.resize(static_cast<size_t>(p0 + n));
  }
  pos_[slot] = p0 + n;
}

void Model::verify_tree_mask(int slot, const int32_t *tokens, const NativeTreeMask &mask) {
  if (!tree_enabled() || !head_->spark || !tokens || slot < 0 || slot >= slots_ ||
      mask.rows < 1 || mask.rows > step_cap_ || mask.rows > k::kCsaMaxRows ||
      mask.max_depth < 0 || mask.max_depth >= mask.rows || pos_[slot] + mask.max_depth + 1 > cap_)
    throw std::invalid_argument("DSpark invalid native tree shape or position");
  native_tree_slot_ = slot;
  native_tree_pos0_ = pos_[slot];
  native_tree_pending_ = mask;
  if (mask.is_chain()) {
    native_tree_linear_ = true;
    step(tokens, mask.rows, slot);
    return;
  }
  native_tree_linear_ = false;
  auto stage_mask = [&](Model &stage) {
    stage.native_tree_ = mask;
    std::memcpy(stage.tree_mask_pin_, mask.tree_mask, static_cast<size_t>(mask.rows) * sizeof(uint64_t));
    for (int r = 0; r < mask.rows; ++r)
      stage.tree_pos_pin_[r] = static_cast<int32_t>(pos_[slot] + mask.depth[r]);
  };
  auto clear_native = [&] {
    native_tree_ = {};
    if (pp_) pp_->encoder.native_tree_ = {};
  };
  try {
    if (pp_) stage_mask(pp_->encoder);
    stage_mask(*this);
    if (pp_ && pp_->handoff[0].split_layer() > pp2::split && (prefix_ || pp_->encoder.prefix_)) {
      // The crossed sources use ratio 1. Snapshot the possible CoW pages
      // on the in-order queues. Verification already drains both stages.
      const int first = static_cast<int>(native_tree_pos0_ / k::kCsaPage);
      const int count = static_cast<int>((native_tree_pos0_ + mask.max_depth) / k::kCsaPage) - first + 1;
      const auto cross = pp2::cross_stage_csa(cfg_, pp_->handoff[0].split_layer());
      for (Model *stage : {&pp_->encoder, this}) {
        if (!stage->prefix_) continue;
        for (int l : cross.kv_sources) {
          if (stage->kv_tier_ && stage->kv_tier_->enabled() && stage->kv_tier_->tier().find_source(l)) continue;
          const auto &kv = stage->cards_[0]->kv[static_cast<size_t>(l)];
          const int sp = kv.slot_pages > 0 ? kv.slot_pages : kv.max_rows / k::kCsaPage;
          stage->fab_.compute(0).memcpy(stage->tree_pos_pin_ + k::kCsaMaxRows + 2 * l,
                                        kv.pages + slot * sp + first, count * sizeof(int32_t));
        }
      }
    }
    step(tokens, mask.rows, slot);
  } catch (...) {
    clear_native();
    native_tree_slot_ = -1;
    throw;
  }
  clear_native();
}

void Model::accept_tree_path(int slot, const int *path, int n) {
  if (slot != native_tree_slot_ || !path || n < 1 || n > native_tree_pending_.max_depth + 1 || path[0] != 0)
    throw std::invalid_argument("DSpark invalid accepted native tree path");
  for (int j = 1; j < n; ++j)
    if (path[j] <= path[j - 1] || path[j] >= native_tree_pending_.rows ||
        native_tree_pending_.parent[path[j]] != path[j - 1])
      throw std::invalid_argument("DSpark invalid native tree parent link");
  if (native_tree_linear_) {
    discard_suffix(native_tree_pending_.rows - n, slot);
    native_tree_slot_ = -1;
    native_tree_pending_ = {};
    return;
  }
  const int64_t p0 = native_tree_pos0_;
  const int64_t new_pos = p0 + n;
  const int pending_rows = native_tree_pending_.rows;
  native_tree_slot_ = -1;
  native_tree_pending_ = {};
  tree_rows_ = 0;
  tree_fork_ = 0;
  tree_fork2_ = 0;

  if (pp_) pp_->encoder.kv_tier_prepare_write(slot, p0, n);
  kv_tier_prepare_write(slot, p0, n);

  bool has_cross_kv = false;
  std::array<std::vector<pp2::Handoff::KvCopyRun>, pp2::ranks> runs;
  if (pp_ && pp_->handoff[0].split_layer() > pp2::split) {
    const auto cross = pp2::cross_stage_csa(cfg_, pp_->handoff[0].split_layer());
    if (!cross.kv_sources.empty()) {
      has_cross_kv = true;
      auto resolve_page = [&](Model &m, int l, int lp, int32_t &lat_pp, int32_t &ik_pp) {
        if (m.kv_tier_ && m.kv_tier_->enabled()) {
          if (const auto *tsrc = m.kv_tier_->tier().find_source(l)) {
            lat_pp = tsrc->table.lat_phys_at(slot, lp);
            ik_pp = tsrc->table.ik_phys_at(slot, lp);
            return;
          }
        }
        const k::CsaKv &kv0 = m.cards_[0]->kv[static_cast<size_t>(l)];
        const int sp = kv0.slot_pages > 0 ? kv0.slot_pages : (kv0.max_rows / k::kCsaPage);
        const int offset = lp - static_cast<int>(p0 / k::kCsaPage);
        lat_pp = ik_pp = m.prefix_ ? m.tree_pos_pin_[k::kCsaMaxRows + 2 * l + offset] : slot * sp + lp;
      };
      const size_t lat_row_bytes = k::csa_row_payload_bytes(kv_fmt_);
      const size_t lat_s_elems = k::csa_row_scale_elems(kv_fmt_);
      const size_t ik_row_elems = k::kCsaIdxDim;
      for (const int l : cross.kv_sources) {
        int done = 0;
        while (done < n) {
          const int64_t r = p0 + done;
          const int lp = static_cast<int>(r / k::kCsaPage);
          const int off = static_cast<int>(r % k::kCsaPage);
          const int run = std::min(n - done, k::kCsaPage - off);
          int32_t s_lat_pp = -1, s_ik_pp = -1, d_lat_pp = -1, d_ik_pp = -1;
          resolve_page(pp_->encoder, l, lp, s_lat_pp, s_ik_pp);
          resolve_page(*this, l, lp, d_lat_pp, d_ik_pp);
          const size_t rows = static_cast<size_t>(run);
          for (int c = 0; c < pp2::ranks; ++c) {
            const k::CsaKv &src_kv = pp_->encoder.cards_[static_cast<size_t>(c)]->kv[static_cast<size_t>(l)];
            const k::CsaKv &dst_kv = cards_[static_cast<size_t>(c)]->kv[static_cast<size_t>(l)];
            pp2::Handoff::KvCopyRun cr{};
            if (s_lat_pp >= 0 && d_lat_pp >= 0) {
              const size_t s_row = static_cast<size_t>(s_lat_pp) * k::kCsaPage + static_cast<size_t>(off);
              const size_t d_row = static_cast<size_t>(d_lat_pp) * k::kCsaPage + static_cast<size_t>(off);
              if (kv_fmt_ == k::CsaKvFmt::bf16) {
                cr.src_lat = src_kv.lat + s_row * k::kCsaLat;
                cr.dst_lat = dst_kv.lat + d_row * k::kCsaLat;
                cr.lat_bytes = rows * lat_row_bytes;
              } else {
                cr.src_lat = src_kv.lat_q + s_row * lat_row_bytes;
                cr.dst_lat = dst_kv.lat_q + d_row * lat_row_bytes;
                cr.lat_bytes = rows * lat_row_bytes;
                cr.src_sc = src_kv.lat_s + s_row * lat_s_elems;
                cr.dst_sc = dst_kv.lat_s + d_row * lat_s_elems;
                cr.sc_bytes = rows * lat_s_elems * 2;
              }
            }
            if (s_ik_pp >= 0 && d_ik_pp >= 0) {
              const size_t s_row = static_cast<size_t>(s_ik_pp) * k::kCsaPage + static_cast<size_t>(off);
              const size_t d_row = static_cast<size_t>(d_ik_pp) * k::kCsaPage + static_cast<size_t>(off);
              cr.src_ik = src_kv.ik + s_row * ik_row_elems;
              cr.dst_ik = dst_kv.ik + d_row * ik_row_elems;
              cr.ik_bytes = rows * ik_row_elems * 2;
            }
            runs[static_cast<size_t>(c)].push_back(cr);
          }
          done += run;
        }
      }
    }
  }

  // Launch Stage 0 KV compaction first (non-blocking) so it runs concurrently with Stage 1 DSpark + KV compaction.
  if (pp_) pp_->encoder.commit_native_tree_stage(slot, p0, path, n, /*wait_cards=*/false, /*prepare_tier=*/false);

  bool launched_predraft = false;
  try {
    if (head_->spark) {
      for (int j = 1; j < n; ++j)
        head_->spark->accept_leaf(slot, static_cast<int>(p0 + path[j]), static_cast<int>(p0 + j));
      if (head_->spark->committed(slot) > new_pos) head_->spark->reset(slot);

      TreeCommitState *tcs = tree_commit_get_or_init(this);
      const bool is_beam = beam_tree_enabled();
      const int d_pref = is_beam ? (tcs->last_beam_depth > 0 ? tcs->last_beam_depth : draft_depth())
                                 : (tcs->last_linear_depth > 0 ? tcs->last_linear_depth : draft_depth());
      const int pred_depth = std::min({d_pref, draft_depth(), static_cast<int>(cap_ - new_pos - 1)});
      const auto sp = (slot >= 0 && slot < spark::markov_max_slots)
                          ? spark::active_slot_sample_params()[static_cast<size_t>(slot)]
                          : spark::MarkovSampleParams{};
      bool pearl_beam_hit = false;
      if (pp_ && pp_->carry.pearl.beam_ready) {
        if (is_beam && sp.inv_temp == 0.f) {
          const std::vector<int32_t> picks = tokens(pending_rows);
          const int32_t pred_anchor =
              path[n - 1] < static_cast<int>(picks.size()) ? picks[static_cast<size_t>(path[n - 1])] : -1;
          if (pred_anchor >= 0 && pred_anchor < cfg_.vocab)
            pearl_beam_hit = pp_->carry.pearl.resolve_beam_hit(slot, new_pos, path[n - 1], pred_anchor, /*min_nodes=*/4);
          else
            pp_->carry.pearl.clear_beam_ready();
        } else {
          pp_->carry.pearl.clear_beam_ready();
        }
      }
      // Greedy-only overlap (inv_temp == 0): stochastic sample_pos advances in DSparkSchedule after accept_tree_path.
      if (!pearl_beam_hit && pred_depth > 0 && !(pp_ && pp_->carry.width > 0) && sp.inv_temp == 0.f &&
          head_->spark->committed(slot) <= new_pos && new_pos + pred_depth <= cap_ && new_pos + pred_depth <= 1048576) {
        const std::vector<int32_t> picks = tokens(pending_rows);
        const int32_t pred_anchor =
            path[n - 1] < static_cast<int>(picks.size()) ? picks[static_cast<size_t>(path[n - 1])] : -1;
        if (pred_anchor >= 0 && pred_anchor < cfg_.vocab) {
          drain_async_draft();
          int64_t slot_pos[kMaxSlots]{};
          slot_pos[slot] = new_pos;
          std::array<const k::PairWire *, 8> wires{};
          for (int c = 0; c < nc_; ++c) wires[static_cast<size_t>(c)] = &cards_[static_cast<size_t>(c)]->pw;
          KprofState *kp = fab_.profiling() ? kprof_get(this) : nullptr;
          if (kp) {
            kp->dspark.async_t0 = std::chrono::steady_clock::now();
            kp->dspark.async_depth = pred_depth;
            kp->dspark.async_active = true;
          }
          try {
            recorded_ |= head_->spark->submit(*head_, wires, slot_pos, &slot, &pred_anchor, 1, pred_depth);
          } catch (...) {
            if (kp) kp->dspark.async_active = false;
            throw;
          }
          async_draft_slots_ = {slot};
          async_draft_depth_ = pred_depth;
          async_draft_pending_ = true;
          tcs->async_from_tree = true;
          tcs->async_is_beam = is_beam;
          tcs->async_anchor = pred_anchor;
          tcs->async_pos = new_pos;
          tcs->async_sample = sp;
          launched_predraft = true;
        }
      }
    }

    commit_native_tree_stage(slot, p0, path, n, /*wait_cards=*/!launched_predraft, /*prepare_tier=*/false);

    if (pp_) {
      for (int c = 0; c < pp_->encoder.nc_; ++c) pp_->encoder.fab_.compute(static_cast<size_t>(c)).wait_and_throw();
      if (TreeCommitState *enc_tcs = tree_commit_get(&pp_->encoder)) enc_tcs->commit_pending = false;
      if (has_cross_kv) pp_->handoff[0].copy_kv_runs(runs);
    }
  } catch (...) {
    if (pp_) {
      for (int c = 0; c < pp_->encoder.nc_; ++c) pp_->encoder.fab_.compute(static_cast<size_t>(c)).wait();
      if (TreeCommitState *enc_tcs = tree_commit_get(&pp_->encoder)) enc_tcs->commit_pending = false;
    }
    throw;
  }
}

void Model::verify_tree(int slot, const int32_t *tokens, int rows, int parent, int parent2) {
  const int leaves = parent2 >= 0 ? 2 : 1;
  const int chain = rows - leaves;
  if (!tree_enabled() || !head_->spark || slot < 0 || slot >= slots_ || chain < 2 ||
      parent < 0 || parent >= chain - 1 || (parent2 >= 0 && (parent2 >= chain - 1 || parent2 == parent)) ||
      rows > draft_depth() + 1 + leaves || rows > step_cap_ || pos_[slot] + rows > cap_)
    throw std::invalid_argument("DSpark invalid tree shape or position");
  int8_t par[NativeTreeMask::kMaxNodes]{};
  par[0] = -1;
  for (int r = 1; r < chain; ++r) par[r] = static_cast<int8_t>(r - 1);
  par[chain] = static_cast<int8_t>(parent);
  if (parent2 >= 0) par[chain + 1] = static_cast<int8_t>(parent2);
  tree_rows_ = rows;
  tree_fork_ = parent + 1;
  tree_fork2_ = parent2 >= 0 ? parent2 + 1 : 0;
  verify_tree_mask(slot, tokens, NativeTreeMask::from_parents(par, rows));
}

void Model::accept_tree(int slot, int keep, int leaf) {
  const int leaves = tree_fork2_ ? 2 : 1;
  const int chain = tree_rows_ - leaves;
  if (slot != native_tree_slot_ || leaf < 0 || leaf > leaves || keep < 1 ||
      (leaf == 0 && keep > chain) || (leaf == 1 && keep != tree_fork_ + 1) || (leaf == 2 && keep != tree_fork2_ + 1))
    throw std::invalid_argument("DSpark invalid accepted tree path");
  int path[NativeTreeMask::kMaxNodes]{};
  const int prefix = leaf > 0 ? keep - 1 : keep;
  for (int j = 0; j < prefix; ++j) path[j] = j;
  if (leaf > 0) path[keep - 1] = chain + (leaf - 1);
  accept_tree_path(slot, path, keep);
}

// Recording or launch can fail before the first Engram layer. Reap
// outstanding reads before the next step can resize the miss buffers.
static void drain_table_reads(EngramTable *table) noexcept {
  if (!table || table->prewarmed()) return;
  try {
    table->reader().finish();
  } catch (...) {
    // Preserve the submission error.
  }
}

// A segment contains consecutive tokens of one slot. Zero denotes one sequence.
void Model::run_step(const int32_t *tokens, int rows, const int *slot, int seg_rows, bool project, const std::function<void()> &lookahead) {
  drain_async_draft();
  project = project || profiling_ || part_prof_ || !opt_.dump_dir.empty();
  if (!test_stall_file_.empty() && ::unlink(test_stall_file_.c_str()) == 0) {  // test only: this step's pool request stalls
    g_test_stall_ms.store(2 * opt_.moe_cpu.timeout_ms + 100);
    std::fprintf(stderr, "deepseek41 model: TEST: %s found: the next pool request sleeps %d ms\n", test_stall_file_.c_str(), 2 * opt_.moe_cpu.timeout_ms + 100);
  }
  for (int r = 0; r < rows; ++r)
    if (tokens[r] < 0 || tokens[r] >= cfg_.vocab) throw std::invalid_argument("deepseek41 model: token id outside the vocabulary");
  // A decode or speculative verification step: 1-row, multi-slot/verify (seg_rows != 0), or native tree.
  const bool decode = !in_prompt_ && (rows == 1 || seg_rows != 0 || native_tree_.rows > 0);
  if (experts_) experts_->scan(!decode || in_prompt_);  // the direct cache: a prompt's reads do not evict the decode experts
  if (warm_hold_ms_ > 0 && decode && !in_prompt_ && experts_) {  // pause the warm read (warm_hold.hpp)
    experts_->hold_warm(warm_hold_ms_);
    if (!warm_held_) {
      warm_held_ = true;
      const auto ws = experts_->stats();
      std::fprintf(stderr, "deepseek41: warm read paused at the first decode step (XEN_DS_WARM_STOP_DECODE): %.1f GB read, done %d\n",
                   static_cast<double>(ws.warm_bytes) * 1e-9, ws.warm_done ? 1 : 0);
    }
  }
  // begin_sequence or the previous step's check_queues already completed
  // the pinned reads. No second wait on each of the eight queues.
  if (embeds()) head_->set_ids(tokens, rows);
  t_ = StepTimes{};
  const int span = seg_rows ? seg_rows : rows;
  const int count = rows / span;
  const bool native_tree = native_tree_.rows > 0;
  if (!native_tree)  // a tree's rows go to the KV pages at its commit
    for (int i = 0; i < count; ++i) kv_check_held(slot[i], pos_[slot[i]], span);
  int64_t need = stage_segments(seg_pin_, pos_, slot, rows, seg_rows);
  if (native_tree) need = std::max<int64_t>(rows, pos_[*slot] + native_tree_.max_depth + 1);
  EngramTable *const table = step_table();
  if (table) {
    const auto id_start = std::chrono::steady_clock::now();
    eng_ids_.resize(static_cast<size_t>(rows) * kEngramRowsPerToken);
    for (int i = 0; i < count; ++i)
      table_ids(tokens + i * span, span, pos_[slot[i]], slot[i], i * span);
    if (native_tree) {
      // Hash every tree node along its exact ancestor path back into committed seq_[*slot].
      const auto &seq = seq_[*slot];
      const int64_t p0 = pos_[*slot];
      for (int r = 0; r < rows; ++r) {
        int32_t rev[kEngramNgram]{}, ctx[kEngramNgram]{};
        int k = 0;
        for (int cur = r; cur >= 0 && k < kEngramNgram; cur = native_tree_.parent[cur]) rev[k++] = tokens[cur];
        for (int64_t h = p0 - 1; h >= 0 && k < kEngramNgram; --h) rev[k++] = seq[static_cast<size_t>(h)];
        for (int i = 0; i < k; ++i) ctx[i] = rev[k - 1 - i];
        table_->ids(ctx, k - 1, 1, eng_ids_.data() + static_cast<size_t>(r) * kEngramRowsPerToken);
      }
    }
    t_.table += since_ms(id_start);
  }
  prun_.reset();
  const uint64_t pool0 = cpu_on_ && cpu_pool_[0] ? cpu_pool_[0]->row_picks() : 0;  // the pool is idle between steps
  KprofState *kp = (fab_.profiling() && !profiling_ && !part_prof_) ? kprof_get(this) : nullptr;
  const KprofShapeKey kkey{in_prompt_, rows, seg_rows, native_tree};
  const bool kprof_sample = kp && kp->should_sample(kkey);
  if (kprof_sample || profiling_ || part_prof_ || hattn_ || !opt_.dump_dir.empty() ||
      (!native_tree && kv_tier_ && kv_tier_->enabled())) {
    drain_tree_commit_if_pending(this, fab_, nc_);
  }
  const auto t1 = std::chrono::steady_clock::now();
  if (part_prof_) {
    prun_ = std::make_unique<PartRun>();
    part_mark(-1);
  }
  if (!native_tree && kv_tier_ && kv_tier_->enabled()) {
    for (int i = 0; i < count; ++i) kv_tier_prepare_write(slot[i], pos_[slot[i]], span);
  }
  KprofRun krun;
  copy_head_candidates = head_needs_candidates(spark::active_slot_sample_params(), count, [&](int i) { return slot[i]; });
  const bool replay = project && opt_.step_graphs && !in_prompt_ && rows <= StepGraphKey::max_rows &&
                      (native_tree || seg_rows < StepGraphKey::widths) &&
                      (nc_ == 8 || opt_.pp2_tp4 || (nc_ == 4 && head_->spark)) && cfg_.layers == 40 && !profiling_ &&
                      !part_prof_ && !kprof_sample && !hattn_ && opt_.dump_dir.empty() &&
                      !(kv_tier_ && kv_tier_->has_cold_pages());
  const bool was_recorded = recorded_;
  try {
    const auto read_start = std::chrono::steady_clock::now();
    if (table) table->start(eng_ids_.data(), rows);
    t_.table += since_ms(read_start);
    if (replay) {
      if (!graph_) graph_ = std::make_unique<StepGraph>();
      graph_->current = native_tree
                            ? StepGraphKey::make_native_tree(rows, need, cap_, pair_parity_, moe_parity_)
                            : StepGraphKey::make(rows, seg_rows, need, cap_, pair_parity_, moe_parity_);
      replay_one(need);
    } else if (kprof_sample) {
      KprofScope kscope(&krun);
      submit_step(rows, need, seg_rows, table != nullptr, project);
    } else {
      submit_step(rows, need, seg_rows, table != nullptr, project);
    }
  } catch (...) {
    drain_table_reads(table);
    prun_.reset();
    throw;
  }
  const auto t2 = std::chrono::steady_clock::now();
  if (lookahead) lookahead();
  const uint32_t wire_bits = replay ? StepGraph::finish(*this, true) : check_queues(project);
  if (TreeCommitState *tcs = tree_commit_get(this)) tcs->commit_pending = false;
  t_.submit = std::chrono::duration<double, std::milli>(t2 - t1).count();
  t_.wait = since_ms(t2);
  for (int i = 0; i < count; ++i) pos_[slot[i]] += span;
  cpu_timeout_check();
  if (wire_bits) throw std::runtime_error("deepseek41 model: a mailbox wait timed out (wire error bits " + std::to_string(wire_bits) + ")" + wire_captures());
  count_hits(rows, pool0, decode);
  if (exchange_ && part_ != Span::front) exchange_->tick(decode ? 1 : 0);  // after count_hits: a prompt step's picks count against this step's placement
  if (kprof_sample) {
    if (!pp_) {
      std::vector<int32_t> ids;
      route_ids(rows, ids);
      kp->observe_unique_experts(kkey, ids, rows, rows, cfg_.topk);
    }
    kp->observe_prof_step(kkey, krun, t_.table + t_.submit + t_.wait);
  } else if (kp && replay && !(recorded_ && !was_recorded)) {
    kp->observe_graph_step(kkey, t_.table + t_.submit + t_.wait);
  }
  if (prun_) {
    part_collect(rows);
    prun_.reset();
  }
  if (!opt_.dump_dir.empty()) {
    std::vector<float> lg;
    logits(rows, lg);
    dump_host("result_output", -1, lg.data(), lg.size());
    std::vector<int32_t> ids;  // ffn_moe_topk-L.i32: int32 [rows][topk] per layer, descending weight (llama.cpp's name)
    route_ids(rows, ids);
    const size_t per = static_cast<size_t>(rows) * cfg_.topk;
    for (int l = 0; l < cfg_.layers; ++l)
      if (const int m = cfg_.moe_slot(l); m >= 0)
        dump_host("ffn_moe_topk", l, reinterpret_cast<const float *>(ids.data() + static_cast<size_t>(m) * per), per, ".i32");
  }
}

// Zero-pad heterogeneous per-slot step with optional coarse-bucket slot=-1 masked tail rows.
void Model::run_window(const BatchWindow &win, bool project) {
  drain_async_draft();
  project = project || profiling_ || part_prof_ || !opt_.dump_dir.empty();
  if (!test_stall_file_.empty() && ::unlink(test_stall_file_.c_str()) == 0) {
    g_test_stall_ms.store(2 * opt_.moe_cpu.timeout_ms + 100);
    std::fprintf(stderr, "deepseek41 model: TEST: %s found: the next pool request sleeps %d ms\n",
                 test_stall_file_.c_str(), 2 * opt_.moe_cpu.timeout_ms + 100);
  }
  const int rows = win.bucket_rows;
  if (rows < 1 || rows > step_cap_)
    throw std::invalid_argument("deepseek41 model: window rows 1.." + std::to_string(step_cap_));
  int32_t toks[k::kStepRows64]{};
  for (int r = 0; r < rows; ++r) {
    toks[r] = win.rows[static_cast<size_t>(r)].token;
    if (toks[r] < 0 || toks[r] >= cfg_.vocab)
      throw std::invalid_argument("deepseek41 model: token id outside the vocabulary");
  }
  const bool decode = true;
  if (experts_) experts_->scan(!decode || in_prompt_);
  if (warm_hold_ms_ > 0 && decode && !in_prompt_ && experts_) {
    experts_->hold_warm(warm_hold_ms_);
    if (!warm_held_) {
      warm_held_ = true;
      const auto ws = experts_->stats();
      std::fprintf(stderr, "deepseek41: warm read paused at the first decode step (XEN_DS_WARM_STOP_DECODE): %.1f GB read, done %d\n",
                   static_cast<double>(ws.warm_bytes) * 1e-9, ws.warm_done ? 1 : 0);
    }
  }
  if (embeds()) head_->set_ids(toks, rows);
  t_ = StepTimes{};
  const int seg_rows = 1;
  for (const auto &seg : win.segments) kv_check_held(seg.slot, seg.pos0, seg.rows);
  const int64_t need = win.stage_row_records(seg_pin_, k::kSegRec);
  EngramTable *const table = step_table();
  if (table) {
    const auto id_start = std::chrono::steady_clock::now();
    eng_ids_.resize(static_cast<size_t>(rows) * kEngramRowsPerToken);
    for (const auto &seg : win.segments)
      table_ids(toks + seg.row_offset, seg.rows, seg.pos0, seg.slot, seg.row_offset);
    for (int r = win.active_rows; r < rows; ++r)
      std::memcpy(eng_ids_.data() + static_cast<size_t>(r) * kEngramRowsPerToken, eng_ids_.data(),
                  static_cast<size_t>(kEngramRowsPerToken) * sizeof(int64_t));
    t_.table += since_ms(id_start);
  }
  prun_.reset();
  const uint64_t pool0 = cpu_on_ && cpu_pool_[0] ? cpu_pool_[0]->row_picks() : 0;
  KprofState *kp = (fab_.profiling() && !profiling_ && !part_prof_) ? kprof_get(this) : nullptr;
  const KprofShapeKey kkey{false, rows, seg_rows, false};
  const bool kprof_sample = kp && kp->should_sample(kkey);
  if (kprof_sample || profiling_ || part_prof_ || hattn_ || !opt_.dump_dir.empty() ||
      (kv_tier_ && kv_tier_->enabled())) {
    drain_tree_commit_if_pending(this, fab_, nc_);
  }
  const auto t1 = std::chrono::steady_clock::now();
  if (part_prof_) {
    prun_ = std::make_unique<PartRun>();
    part_mark(-1);
  }
  if (kv_tier_ && kv_tier_->enabled()) {
    for (const auto &seg : win.segments) kv_tier_prepare_write(seg.slot, seg.pos0, seg.rows);
  }
  KprofRun krun;
  copy_head_candidates = head_needs_candidates(spark::active_slot_sample_params(), rows,
                                               [&](int i) { return win.rows[static_cast<size_t>(i)].slot; });
  const bool replay = project && opt_.step_graphs && !in_prompt_ && rows <= StepGraphKey::max_rows &&
                      seg_rows < StepGraphKey::widths &&
                      (nc_ == 8 || opt_.pp2_tp4 || (nc_ == 4 && head_->spark)) && cfg_.layers == 40 && !profiling_ &&
                      !part_prof_ && !kprof_sample && !hattn_ && opt_.dump_dir.empty() &&
                      !(kv_tier_ && kv_tier_->has_cold_pages());
  const bool was_recorded = recorded_;
  try {
    const auto read_start = std::chrono::steady_clock::now();
    if (table) table->start(eng_ids_.data(), rows);
    t_.table += since_ms(read_start);
    if (replay) {
      if (!graph_) graph_ = std::make_unique<StepGraph>();
      graph_->current = StepGraphKey::make(rows, seg_rows, need, cap_, pair_parity_, moe_parity_);
      replay_one(need);
    } else if (kprof_sample) {
      KprofScope kscope(&krun);
      submit_step(rows, need, seg_rows, table != nullptr, project);
    } else {
      submit_step(rows, need, seg_rows, table != nullptr, project);
    }
  } catch (...) {
    drain_table_reads(table);
    prun_.reset();
    throw;
  }
  const auto t2 = std::chrono::steady_clock::now();
  const uint32_t wire_bits = replay ? StepGraph::finish(*this, true) : check_queues(project);
  if (TreeCommitState *tcs = tree_commit_get(this)) tcs->commit_pending = false;
  t_.submit = std::chrono::duration<double, std::milli>(t2 - t1).count();
  t_.wait = since_ms(t2);
  win.commit_positions(pos_, slots_);
  cpu_timeout_check();
  if (wire_bits)
    throw std::runtime_error("deepseek41 model: a mailbox wait timed out (wire error bits " + std::to_string(wire_bits) + ")" + wire_captures());
  count_hits(rows, pool0, decode);
  if (exchange_ && part_ != Span::front) exchange_->tick(1);
  if (kprof_sample) {
    if (!pp_) {
      std::vector<int32_t> ids;
      route_ids(rows, ids);
      kp->observe_unique_experts(kkey, ids, rows, win.active_rows, cfg_.topk);
    }
    kp->observe_prof_step(kkey, krun, t_.table + t_.submit + t_.wait);
  } else if (kp && replay && !(recorded_ && !was_recorded)) {
    kp->observe_graph_step(kkey, t_.table + t_.submit + t_.wait);
  }
  if (prun_) {
    part_collect(rows);
    prun_.reset();
  }
  if (!opt_.dump_dir.empty()) {
    std::vector<float> lg;
    logits(rows, lg);
    dump_host("result_output", -1, lg.data(), lg.size());
    std::vector<int32_t> ids;
    route_ids(rows, ids);
    const size_t per = static_cast<size_t>(rows) * cfg_.topk;
    for (int l = 0; l < cfg_.layers; ++l)
      if (const int m = cfg_.moe_slot(l); m >= 0)
        dump_host("ffn_moe_topk", l, reinterpret_cast<const float *>(ids.data() + static_cast<size_t>(m) * per), per, ".i32");
  }
}

// Write the normalized input directly to its commit buffer. The FFN
// can reuse x immediately without overwriting any speculative rows.
static auto attention_input(auto &card, int layer, bool native_tree) {
  auto *saved = native_tree ? card.tree_x[static_cast<size_t>(layer)] : nullptr;
  return saved ? saved : card.x;
}

// Layer l's attention on x -> y, all cards. Device: csa_prep, csa_index (sources only), optional P7-F cold KV promote, csa_decode.
void Model::submit_attention(int l, int rows, int64_t bound, int seg_rows, bool defer_reduce) {
  if (hattn_) {
    host_attention(l);
    return;
  }
  const bool native_tree = native_tree_.rows > 0;
  const auto &cs = sets_->csa.shape;
  const auto &role = cs.layers[static_cast<size_t>(l)];
  const int cand = cs.cand_src;
  const bool reuse = role.ratio > 0 && cand >= 0 && role.topk_src > cand &&
                     cs.layers[cand].ratio == role.ratio && bound / role.ratio <= cs.top_k;
  const bool tier_on = kv_tier_ && kv_tier_->enabled() && role.ratio > 0;
  const bool need_promote = tier_on && cfg_.is_index_source(l) && !reuse && kv_tier_->has_cold_pages();
  if (need_promote) {
    for (int c = 0; c < nc_; ++c) {
      Card &K = *cards_[static_cast<size_t>(c)];
      K.submit_attention_prep_index(fab_.compute(c), cfg_, sets_->csa, c, l, rows, bound, attention_input(K, l, native_tree), K.seg, K.sel.data(), seg_rows,
                                    native_tree ? K.tree_mask : nullptr, native_tree ? K.tree_pos : nullptr);
    }
    const int promote_rows = (native_tree && seg_rows == 0) ? 1 : rows;
    if (!kv_tier_->promote_layer_from_device_sel(role.kv_src, role.topk_src, promote_rows, seg_pin_, seg_rows, cards_))
      throw std::runtime_error("deepseek41: CSA KV tier VRAM hot pool capacity exceeded for layer " + std::to_string(role.kv_src));
    for (int c = 0; c < nc_; ++c) {
      Card &K = *cards_[static_cast<size_t>(c)];
      const k::CsaKv dkv = kv_tier_->kv_for_decode(c, role.kv_src, K.kv[static_cast<size_t>(role.kv_src)]);
      K.submit_attention_decode(fab_.compute(c), cfg_, sets_->csa, c, l, rows, bound, K.y, K.seg, K.sel.data(), seg_rows,
                                pair_parity_, nullptr, native_tree ? K.tree_mask : nullptr, native_tree ? K.tree_pos : nullptr,
                                defer_reduce, &dkv);
    }
    kv_tier_->unpin_layer_step(role.kv_src);
  } else {
    for (int c = 0; c < nc_; ++c) {
      Card &K = *cards_[static_cast<size_t>(c)];
      const k::CsaKv dkv = tier_on ? kv_tier_->kv_for_decode(c, role.kv_src, K.kv[static_cast<size_t>(role.kv_src)]) : k::CsaKv{};
      K.submit_attention(fab_.compute(c), cfg_, sets_->csa, c, l, rows, bound, attention_input(K, l, native_tree), K.y, K.seg, K.sel.data(), seg_rows,
                         pair_parity_, nullptr, native_tree ? K.tree_mask : nullptr, native_tree ? K.tree_pos : nullptr,
                         defer_reduce, tier_on ? &dkv : nullptr);
    }
  }
  if (!defer_reduce) pair_parity_ ^= 1;
}

// Device attention on each card's x[c] -> y[c], segment records seg[c] (position and slot; seg_rows 1: one record per
// row), selections sel[c] ([layer]; the prompt group gives each chunk its own).
void Model::submit_attention(int l, int rows, int64_t bound, bf16 *const *x, bf16 *const *y, int32_t *const *seg, kernels::CsaSel *const *selc, int seg_rows) {
  const auto &role = sets_->csa.shape.layers[static_cast<size_t>(l)];
  const bool tier_on = kv_tier_ && kv_tier_->enabled() && role.ratio > 0;
  for (int c = 0; c < nc_; ++c) {
    const k::CsaKv dkv = tier_on ? kv_tier_->kv_for_decode(c, role.kv_src, cards_[c]->kv[static_cast<size_t>(role.kv_src)]) : k::CsaKv{};
    cards_[c]->submit_attention(fab_.compute(c), cfg_, sets_->csa, c, l, rows, bound, x[c], y[c], seg[c], selc[c], seg_rows, pair_parity_,
                                nullptr, nullptr, nullptr, false, tier_on ? &dkv : nullptr);
  }
  pair_parity_ ^= 1;
}

void Model::Card::submit_attention_prep_index(sycl::queue &q, const Config &cfg, const CsaSet &csa, int c, int l, int rows, int64_t bound,
                                              bf16 *input, int32_t *record, k::CsaSel *selections, int seg_rows,
                                              const uint64_t *tmask, const int32_t *tpos) {
  const auto &cs = csa.shape;
  const auto &role = cs.layers[static_cast<size_t>(l)];
  const int cand = cs.cand_src;
  const bool reuse = role.ratio > 0 && cand >= 0 && role.topk_src > cand &&
                     cs.layers[cand].ratio == role.ratio && bound / role.ratio <= cs.top_k;
  const bool source = cfg.is_kv_source(l) || (cfg.is_index_source(l) && !reuse);
  const size_t cc = static_cast<size_t>(c), ls = static_cast<size_t>(l);
  const k::CsaTp tp = csa.tp_of(c);
  k::CsaStep st;
  st.pos = record;
  st.pos_bound = static_cast<int>(bound);
  st.stride = k::kSegRec;
  st.seg_rows = seg_rows;
  if (tmask) {
    st.tree_mask = tmask;
    st.tree_pos = tpos;
    st.shared_sel = true;
  } else if ((seg_rows ? seg_rows : rows) >= 4) {
    st.reuse_kv = true;
  }
  const k::CsaWeights &w = csa.w[cc][ls];
  const k::CsaEvents ce = k::csa_prep(q, cs, tp, l, rows, input, w, win[ls], st, csc);
  if (tl_kprof_run && c == 0) tl_kprof_run->csa_prep.push_back(ce);
  stamps.add(q, StepPart::csa_prep);
  if (source) {
    const auto ie = k::csa_index(q, cs, l, rows, input, csc.qr, csa.iw[cc][ls], kv.data(), selections, st, isc);
    if (tl_kprof_run && c == 0) tl_kprof_run->csa_idx.push_back(ie);
    stamps.add(q, StepPart::csa_idx);
  }
}

void Model::Card::submit_attention_decode(sycl::queue &q, const Config &cfg, const CsaSet &csa, int c, int l, int rows, int64_t bound,
                                          bf16 *output, int32_t *record, k::CsaSel *selections, int seg_rows, int parity,
                                          float *partial, const uint64_t *tmask, const int32_t *tpos, bool defer_reduce,
                                          const k::CsaKv *decode_kv) {
  (void)cfg;
  const auto &cs = csa.shape;
  const auto &role = cs.layers[static_cast<size_t>(l)];
  const int cand = cs.cand_src;
  const bool reuse = role.ratio > 0 && cand >= 0 && role.topk_src > cand &&
                     cs.layers[cand].ratio == role.ratio && bound / role.ratio <= cs.top_k;
  const size_t cc = static_cast<size_t>(c), ls = static_cast<size_t>(l);
  const k::CsaTp tp = csa.tp_of(c);
  k::CsaStep st;
  st.pos = record;
  st.pos_bound = static_cast<int>(bound);
  st.stride = k::kSegRec;
  st.seg_rows = seg_rows;
  if (tmask) {
    st.tree_mask = tmask;
    st.tree_pos = tpos;
    st.shared_sel = true;
  } else if ((seg_rows ? seg_rows : rows) >= 4) {
    st.reuse_kv = true;
  }
  const k::CsaWeights &w = csa.w[cc][ls];
  const k::CsaKv *src_kv = role.ratio > 0 ? (decode_kv ? decode_kv : &kv[static_cast<size_t>(role.kv_src)]) : nullptr;
  const k::CsaSel *src_sel = role.ratio > 0 ? &selections[static_cast<size_t>(reuse ? cand : role.topk_src)] : nullptr;
  if (partial) {
    // Q and both output projections already hold only this card's heads. Slice
    // the replicated sinks too. The prompt sum reads the projection in fp32
    // and writes the only bf16 output before mHC reads it.
    auto local = w;
    local.sinks += c * csa.local.heads;
    auto scratch = csc;
    scratch.partial = partial;
    scratch.defer_sum = true;
    k::CsaTp local_tp{1, 0};
    local_tp.rows_cap = k::kStepRows64;
    const k::CsaEvents ce = k::csa_decode(q, csa.local, local_tp, l, rows, local, win[ls], src_kv, src_sel, st, scratch, nullptr, 0, output);
    if (tl_kprof_run && c == 0) tl_kprof_run->csa_dec.push_back(ce);
    return;
  }
  if (defer_reduce) {
    auto scratch = csc;
    scratch.defer_sum = true;
    const k::CsaEvents ce = k::csa_decode(q, cs, tp, l, rows, w, win[ls], src_kv, src_sel, st, scratch, nullptr, 0, output);
    if (tl_kprof_run && c == 0) tl_kprof_run->csa_dec.push_back(ce);
    return;
  }
  const k::CsaEvents ce = k::csa_decode(q, cs, tp, l, rows, w, win[ls], src_kv, src_sel, st, csc, &pw, parity, output);
  if (tl_kprof_run && c == 0) tl_kprof_run->csa_dec.push_back(ce);
}

void Model::Card::submit_attention(sycl::queue &q, const Config &cfg, const CsaSet &csa, int c, int l, int rows, int64_t bound,
                                   bf16 *input, bf16 *output, int32_t *record, k::CsaSel *selections, int seg_rows, int parity,
                                   float *partial, const uint64_t *tmask, const int32_t *tpos, bool defer_reduce,
                                   const k::CsaKv *decode_kv) {
  submit_attention_prep_index(q, cfg, csa, c, l, rows, bound, input, record, selections, seg_rows, tmask, tpos);
  submit_attention_decode(q, cfg, csa, c, l, rows, bound, output, record, selections, seg_rows, parity, partial, tmask, tpos,
                          defer_reduce, decode_kv);
  stamps.add(q, StepPart::csa_attn);
}

// The host reference on card 0's x (one row), its output to both cards' y.
void Model::host_attention(int l) {
  const int H = cfg_.hidden;
  for (int c = 0; c < nc_; ++c) fab_.compute(static_cast<size_t>(c)).wait_and_throw();
  std::vector<uint16_t> xb(static_cast<size_t>(H)), yb(static_cast<size_t>(H));
  std::vector<float> x(static_cast<size_t>(H)), y(static_cast<size_t>(H));
  fab_.compute(0).memcpy(xb.data(), cards_[0]->x, xb.size() * 2).wait();
  for (int i = 0; i < H; ++i) x[static_cast<size_t>(i)] = bf16_to_f32(xb[static_cast<size_t>(i)]);
  hattn_->step(l, x.data(), y.data());
  for (int i = 0; i < H; ++i) yb[static_cast<size_t>(i)] = f32_to_bf16(y[static_cast<size_t>(i)]);
  for (int c = 0; c < nc_; ++c) fab_.compute(static_cast<size_t>(c)).memcpy(cards_[static_cast<size_t>(c)]->y, yb.data(), yb.size() * 2).wait();
}

// One step on both cards. Both cards' launches of a block are queued before the next block's, so each card's mailbox
// waits find the partner's launch queued. One mix buffer per card carries the lagged chain: each pre reads the pre
// weights of the mix before it (prev = mix) and then writes its own.
void Model::submit_step(int rows, int64_t bound, int seg_rows, bool pending, bool project) {
  Sets &S = *sets_;
  const int L = cfg_.layer_end(), H = cfg_.hidden;
  const auto &hs = S.mhc.shape;
  const size_t R = static_cast<size_t>(k::kStepRows64);
  const bool dump = !opt_.dump_dir.empty();
  const bool native_tree = native_tree_.rows > 0;
  const int segs = seg_rows ? rows / seg_rows : 1;
  KprofRun *krun = tl_kprof_run;
  auto kmark = [&](int cat) {
    if (krun) krun->marks.emplace_back(cat, fab_.compute(0).ext_oneapi_submit_barrier());
  };
  if (krun) {
    krun->marks.reserve(static_cast<size_t>(L - cfg_.first_layer) * 5 + 8);
    kmark(-1);
  }
  auto stamp = [&](int c, StepPart p) { cards_[static_cast<size_t>(c)]->stamps.add(fab_.compute(static_cast<size_t>(c)), p); };
  auto stamp_all = [&](StepPart p) {
    for (int c = 0; c < nc_; ++c) stamp(c, p);
  };
  stamp_all(StepPart::start);
  for (int c = 0; c < nc_; ++c) {
    auto &q = fab_.compute(static_cast<size_t>(c));
    Card &K = *cards_[static_cast<size_t>(c)];
    q.memcpy(K.seg, seg_pin_, static_cast<size_t>(segs) * k::kSegRec * 4);
    if (native_tree) {
      q.memcpy(K.tree_mask, tree_mask_pin_, static_cast<size_t>(rows) * sizeof(uint64_t));
      q.memcpy(K.tree_pos, tree_pos_pin_, static_cast<size_t>(rows) * sizeof(int32_t));
    }
  }
  if (embeds()) head_->embed(rows);
  if (opt_.pp2_tp4)
    for (int c = 0; c < nc_; ++c) cards_[c]->mix = pp2::mix(head_->res(c), rows, H);
  if (prun_) part_mark(kPartHead);
  if (krun && embeds()) kmark(kKprofHead);
  stamp_all(StepPart::embed);
  if (dump) dump_dev("hc_init", -1, head_->res(0), static_cast<size_t>(rows) * hs.width(), true);
  auto make_moe_pw = [](const k::MoeWire &mw) {
    k::PairWire pw;
    pw.inbox = mw.inbox;
    pw.error = mw.error;
    pw.wait_cycles = mw.wait_cycles;
    pw.quad = mw.quad;
    return pw;
  };
  const bool fuse_hop3_mhc = !hattn_ && !dump && !prun_ && !krun && (nc_ == k::kWireOctMax || nc_ == k::kWireCardsMax);
  const bool can_fuse_attn_mhc =
      fuse_hop3_mhc && k::oct_dma_mhc_post_pre_supported(&cards_[0]->pw, hs, rows, S.mhc.ffn_norm[0][static_cast<size_t>(cfg_.first_layer)], true);
  const k::PairWire mpw0 = make_moe_pw(cards_[0]->mw);
  const bool can_fuse_moe_mhc =
      fuse_hop3_mhc && H == 5120 &&
      (nc_ == k::kWireOctMax || (nc_ == k::kWireCardsMax && opt_.pp2_tp4 && rows <= k::kStepRows64)) &&
      k::oct_dma_mhc_post_pre_supported(&mpw0, hs, rows, S.mhc.attn_norm[0][static_cast<size_t>(cfg_.first_layer)]);
  bool moe_deferred = false;
  for (int l = cfg_.first_layer; l < L; ++l) {
    const int ei = S.eng.index_of(l);
    if (ei >= 0 && graph_ && graph_->before_engram) {
      auto cut = std::move(graph_->before_engram);
      graph_->before_engram = {};
      cut();
      stamp_all(StepPart::engram_wait);
    }
    if (pending && (ei >= 0 || l == L - 1)) {
      const auto t0 = std::chrono::steady_clock::now();
      table_finish(rows, eng_pin_, k::kStepRows64);
      t_.table += since_ms(t0);
      pending = false;
    }
    if (moe_deferred) {
      const size_t ls = static_cast<size_t>(l);
      for (int c = 0; c < nc_; ++c) {
        auto &q = fab_.compute(static_cast<size_t>(c));
        Card &K = *cards_[static_cast<size_t>(c)];
        const size_t cs = static_cast<size_t>(c);
        const k::PairWire mpw = make_moe_pw(K.mw);
        k::moe_reduce_mhc_post_pre(q, rows, H, K.mw.quad.dma.hold, mpw, moe_parity_, K.y, hs, head_->res(c),
                                   S.mhc.attn[cs][ls], K.hsc, S.mhc.attn_norm[cs][ls], attention_input(K, l, native_tree), K.mix, K.mix);
      }
      moe_parity_ ^= 1;
      moe_deferred = false;
      stamp_all(StepPart::moe_sum_mhc);
      if (head_->spark && l >= DSpark::first_layer) {
        for (int c = 0; c < nc_; ++c)
          head_->spark->capture(c, l - DSpark::first_layer, rows, -1, cards_[static_cast<size_t>(c)]->seg, head_->res(c), seg_rows);
        stamp_all(StepPart::capture);
      }
    } else {
      for (int c = 0; c < nc_; ++c) {
        auto &q = fab_.compute(static_cast<size_t>(c));
        Card &K = *cards_[static_cast<size_t>(c)];
        bf16 *res = head_->res(c);
        const size_t cs = static_cast<size_t>(c), ls = static_cast<size_t>(l);
        bf16 *input = attention_input(K, l, native_tree);
        const k::MhcMix *prev = l == 0 ? nullptr : K.mix;  // layer 0: stream 0
        if (ei >= 0) {  // the previous layer's FFN post, the n-gram add, then this layer's attention pre
          const bool posted = l == cfg_.first_layer;  // layer 0, or the sender ran the post of the layer before
          if (!posted) k::mhc_post(q, hs, rows, res, K.y, K.mix);
          if (prun_ && c == 0) part_mark(kPartMhc);
          if (krun && c == 0 && !posted) kmark(kKprofMhc);
          if (!posted) stamp(c, StepPart::mhc);
          const auto *e = reinterpret_cast<const k::engram_bf16 *>(eng_pin_ + static_cast<size_t>(ei) * R * kEngramDim);
          k::engram_add(q, S.eng.shape, rows, e, S.eng.w[cs][static_cast<size_t>(ei)], K.esc, res);
          if (prun_ && c == 0) part_mark(kPartTable);
          if (krun && c == 0) kmark(kKprofEngram);
          stamp(c, StepPart::engram);
          k::mhc_pre(q, hs, rows, res, S.mhc.attn[cs][ls], K.hsc, S.mhc.attn_norm[cs][ls], input, K.mix, prev);
        } else if (l == cfg_.first_layer) {
          k::mhc_pre(q, hs, rows, res, S.mhc.attn[cs][ls], K.hsc, S.mhc.attn_norm[cs][ls], input, K.mix, prev);
        } else {  // the previous layer's FFN post, then this layer's attention pre
          k::mhc_post_pre(q, hs, rows, res, K.y, S.mhc.attn[cs][ls], K.hsc, S.mhc.attn_norm[cs][ls], input, K.mix, prev);
        }
        if (prun_ && c == 0) part_mark(kPartMhc);
        if (krun && c == 0) kmark(kKprofMhc);
        stamp(c, StepPart::mhc);
        if (head_->spark && l >= DSpark::first_layer) {
          head_->spark->capture(c, l - DSpark::first_layer, rows, -1, K.seg, res, seg_rows);
          stamp(c, StepPart::capture);
        }
      }
    }
    if (dspark_) capture(l, rows, -1, head_->res(0), seg_rows);
    if (dump) {
      if (l > 0 && ei < 0) dump_dev("l_out", l - 1, head_->res(0), static_cast<size_t>(rows) * hs.width(), true);
      if (ei >= 0) dump_dev("engram_out", l, head_->res(0), static_cast<size_t>(rows) * hs.width(), true);
      dump_dev("attn_norm", l, attention_input(*cards_[0], l, native_tree), static_cast<size_t>(rows) * H, true);
    }
    const bool fuse_attn_now = can_fuse_attn_mhc && S.mhc.ffn_norm[0][static_cast<size_t>(l)] != nullptr;
    submit_attention(l, rows, bound, seg_rows, fuse_attn_now);
    if (prun_) part_mark(kPartAttn);
    if (krun) kmark(kKprofAttnSlot);
    if (dump) dump_dev("attn_out", l, cards_[0]->y, static_cast<size_t>(rows) * H, true);
    if (fuse_attn_now) {
      const size_t ls = static_cast<size_t>(l);
      for (int c = 0; c < nc_; ++c) {
        auto &q = fab_.compute(static_cast<size_t>(c));
        Card &K = *cards_[static_cast<size_t>(c)];
        const size_t cs = static_cast<size_t>(c);
        k::pair_reduce_mhc_post_pre(q, rows, H, K.csc.partial, K.pw, pair_parity_, K.y, hs, head_->res(c),
                                    S.mhc.ffn[cs][ls], K.hsc, S.mhc.ffn_norm[cs][ls], K.x, K.mix, K.mix);
        stamp(c, StepPart::attn_sum_mhc);
      }
      pair_parity_ ^= 1;
    }
    const bool defer_moe_now =
        can_fuse_moe_mhc && (l + 1 < L) && (S.eng.index_of(l + 1) < 0) && S.mhc.attn_norm[0][static_cast<size_t>(l + 1)] != nullptr;
    const int m = cfg_.moe_slot(l);
    for (int c = 0; c < nc_; ++c) {
      auto &q = fab_.compute(static_cast<size_t>(c));
      Card &K = *cards_[static_cast<size_t>(c)];
      const size_t cs = static_cast<size_t>(c), ls = static_cast<size_t>(l);
      if (!fuse_attn_now) {
        k::mhc_post_pre(q, hs, rows, head_->res(c), K.y, S.mhc.ffn[cs][ls], K.hsc, S.mhc.ffn_norm[cs][ls], K.x, K.mix, K.mix);
        stamp(c, StepPart::mhc);
      }
      if (prun_ && c == 0) part_mark(kPartMhc);
      if (krun && c == 0) kmark(kKprofMhc);
      k::MoeScratch sc = K.msc;
      sc.route = K.msc.route + m;
      sc.defer_oct_reduce = defer_moe_now;
      if (nc_ == k::kWireCardsMax) sc.acc = K.mw.quad.dma.hold;  // the attention partial, idle until the next layer
      if (c == 0 && hits_ && !in_prompt_ && (rows == 1 || seg_rows || native_tree_.rows > 0))
        sc.hits = hits_ + static_cast<size_t>(m) * cfg_.experts;  // the exchange's reads
      k::MoeShape msh = S.moe.shape_of(c);
      if (in_prompt_) msh.spec_budget = 0;  // MoE-Spec applies only to decode / speculative verification
      const auto ev = k::moe_decode(q, msh, rows, K.x, S.moe.w[cs][static_cast<size_t>(m)], sc, &K.mw, moe_parity_, K.y, 0, 0,
                                    cpu_on_ ? &cpu_link_[c] : nullptr);
      stamp(c, defer_moe_now ? StepPart::moe : StepPart::moe_and_sum);
      if (prun_ && c == 0) {
        prun_->moe.push_back(ev);
        part_mark(kPartMoe);
      }
      if (krun && c == 0) {
        krun->moe.push_back(ev);
        kmark(kKprofMoeSlot);
      }
    }
    if (defer_moe_now) moe_deferred = true;
    else moe_parity_ ^= 1;
    if (dump) {
      dump_dev("ffn_norm", l, cards_[0]->x, static_cast<size_t>(rows) * H, true);
      dump_dev("ffn_out", l, cards_[0]->y, static_cast<size_t>(rows) * H, true);
    }
  }
  // The CSA stores and feature captures are complete. Intermediate prompt
  // chunks without logprobs need neither the final residual nor a vocab pick.
  if (!project) return;
  std::vector<const k::MhcMix *> prev(static_cast<size_t>(nc_));
  for (int c = 0; c < nc_; ++c) {
    Card &K = *cards_[static_cast<size_t>(c)];
    k::mhc_post(fab_.compute(static_cast<size_t>(c)), hs, rows, head_->res(c), K.y, K.mix);
    prev[static_cast<size_t>(c)] = K.mix;  // F_39
  }
  if (krun) kmark(kKprofMhc);
  stamp_all(StepPart::mhc);
  if (!cfg_.owns(cfg_.layers - 1)) return;
  if (prun_) part_mark(kPartMhc);
  if (dump) dump_dev("l_out", L - 1, head_->res(0), static_cast<size_t>(rows) * hs.width(), true);
  head_->final_norm(rows, hs, prev.data());
  if (dump) dump_dev("result_norm", -1, head_->card(0).out, static_cast<size_t>(rows) * H, true);
  head_->lm_pick(rows, in_prompt_ || dump);
  if (prun_) part_mark(kPartHead);
  if (krun) kmark(kKprofHead);
  stamp_all(StepPart::head);
}

// Every step starts at wire parity 0 (StepGraph::finish), also on a stage with an odd layer count. Keep one
// bound per shape so interleaved decode and verification can both replay.
void Model::replay_one(int64_t need) {
  const auto key = graph_->current;
  const bool table = step_table() != nullptr;
  const float *logits_ptr = cfg_.owns(cfg_.layers - 1) ? head_->card(0).logits : nullptr;
  const bool copy_candidates = logits_ptr && head_->will_screen(key.rows) && copy_head_candidates;
  const int lane = head_->lane + (copy_candidates ? Head::kLanes : 0);
  auto &bucket = graph_->cache[lane * StepGraphKey::buckets + key.bucket()];
  auto submit = [&](int64_t bound, bool pending) {
    struct Stamped {
      Model &m;
      ~Stamped() {
        for (int c = 0; c < m.nc_; ++c) m.cards_[c]->stamps.parts = nullptr;
      }
    } stamped{*this};
    if (cards_[0]->stamps.dev)
      for (int c = 0; c < nc_; ++c) bucket.parts[c].clear(), cards_[c]->stamps.parts = &bucket.parts[c];
    submit_step(key.rows, bound, key.seg_rows, pending);
    if (cards_[0]->stamps.dev)
      for (int c = 0; c < nc_; ++c) fab_.compute(c).memcpy(cards_[c]->stamps.host, cards_[c]->stamps.dev, bucket.parts[c].size() * 8);
    StepGraph::snapshot(*this, true);
  };
  auto &prof = graph_->profile;
  if (cards_[0]->stamps.dev) prof.step = &bucket, prof.recorded = false, prof.start = std::chrono::steady_clock::now();
  if (bucket.eager) return submit(need, table);
  if (bucket.key != key || bucket.logits_ptr != logits_ptr) {
    drain_tree_commit_if_pending(this, fab_, nc_);
    recorded_ = prof.recorded = true;
    bucket = {};
    std::vector<sx::command_graph<sx::graph_state::modifiable>> recording;
    int active = 0;
    auto stop = [&] {
      while (active) recording[--active].end_recording();
    };
    auto end = [&] {
      graph_->before_engram = {};
      stop();
      pair_parity_ = key.pair;
      moe_parity_ = key.moe;
    };
    auto begin = [&] {
      for (int c = 0; c < nc_; ++c)
        recording.emplace_back(fab_.compute(c).get_context(), fab_.compute(c).get_device());
      for (int c = 0; c < nc_; ++c) {
        recording[c].begin_recording(fab_.compute(c));
        ++active;
      }
    };
    try {
      begin();
      if (table && key.rows <= engram::overlap_rows) {
        // Keep wire parity across the cut. Restore it only after both parts.
        graph_->before_engram = [&] {
          stop();
          for (auto &g : recording) bucket.prefix.push_back(g.finalize());
          recording.clear();
          begin();
        };
      }
      submit(key.bound, false);
      end();
      for (auto &g : recording) bucket.exec.push_back(g.finalize());
      bucket.key = key;
      bucket.head_screened = head_->lane_screened(head_->lane);
      bucket.head_tiles = head_->lane_tiles_per_row(head_->lane);
      bucket.logits_ptr = logits_ptr;
      std::fprintf(stderr, "deepseek41: recorded TP%d graph, first layer %d, rows %d, segmented %d, CSA bound %lld\n",
                   nc_, cfg_.first_layer, key.rows, key.seg_rows, static_cast<long long>(key.bound));
    } catch (const sycl::exception &e) {
      end();
      bucket = {};
      if (util::env_is_one("XEN_STEP_GRAPHS")) throw;
      bucket.eager = true;
      std::fprintf(stderr, "deepseek41: using eager steps for rows %d, segmented %d (%s)\n", key.rows, key.seg_rows, e.what());
      return submit(need, table);
    } catch (...) {
      end();
      throw;
    }
  }
  // Never retry after a partial launch. A peer can already be waiting.
  engram::replay(table,
                 [&] { if (!bucket.prefix.empty()) fab_.replay(bucket.prefix); },
                 [&] {
                   const auto start = std::chrono::steady_clock::now();
                   try {
                     table_finish(key.rows, eng_pin_, k::kStepRows64);
                   } catch (...) {
                     if (!bucket.prefix.empty()) fab_.drain();
                     throw;
                   }
                   t_.table += since_ms(start);
                 },
                 [&] { fab_.replay(bucket.exec); });
  head_->note_lane_step(head_->lane, key.rows, bucket.head_screened, bucket.head_tiles);
}

void Model::capture(int layer, int rows, int pos, const bf16 *res, int seg_rows) {
  const int tap = layer - DSpark::first_layer;
  if (tap < 0 || tap >= DSpark::taps) return;
  // A replay's upper bound can exceed its live position. Grouped prefill
  // supplies an explicit position. Steps read the current device record.
  const int32_t *seg = cards_[0]->seg;
  float *dst = features_;
  constexpr int H = DSpark::width;
  fab_.compute(0).parallel_for(sycl::range<1>(rows * H), [=](sycl::id<1> id) {
    const int r = id[0] / H, j = id[0] % H;
    int p = pos + r;
    if (pos < 0) {
      const int s = seg_rows ? r / seg_rows : 0;
      const auto *record = seg + s * k::kSegRec;
      if (record[k::kSegSlot] < 0) return;  // masked tail row: never mutate feature ring
      p = record[k::kSegPos] + (r - s * seg_rows);
    }
    const auto *x = res + r * 4 * H + j;
    float sum = 0;
    for (int s = 0; s < 4; ++s) sum += static_cast<float>(x[s * H]);
    dst[((p % DSpark::feature_rows) * DSpark::taps + tap) * H + j] = sum * 0.25f;
  });
}

int Model::draft_depth() const { return (dspark_ || head_->spark) ? std::min(DSpark::max_depth, step_cap_ - 1) : 0; }

std::vector<int32_t> Model::draft(int32_t anchor, int depth) {
  return draft_batch({0}, {anchor}, depth).front().ids;
}

std::vector<DraftRow> Model::draft_batch(const std::vector<int> &slots, const std::vector<int32_t> &anchors, int depth) {
  if (!draft_depth() || slots.empty() || slots.size() != anchors.size() || slots.size() > size_t(slots_)) {
    drain_async_draft();
    throw std::invalid_argument("DSpark: invalid draft batch or no drafter");
  }
  uint32_t seen = 0;
  depth = std::min(depth, draft_depth());
  for (size_t i = 0; i < slots.size(); ++i) {
    const int slot = slots[i];
    if (slot < 0 || slot >= slots_ || (seen & (1u << slot)) || anchors[i] < 0 || anchors[i] >= cfg_.vocab) {
      drain_async_draft();
      throw std::invalid_argument("DSpark: invalid anchor or slot");
    }
    seen |= 1u << slot;
    depth = std::min(depth, static_cast<int>(cap_ - pos_[slot] - 1));
  }
  if (depth <= 0) {
    drain_async_draft();
    return std::vector<DraftRow>(slots.size());
  }
  if (head_->spark && slots.size() == 1) {
    TreeCommitState *tcs = tree_commit_get_or_init(this);
    tcs->last_linear_depth = depth;
    const int slot = slots[0];
    const auto cur_sp = (slot >= 0 && slot < spark::markov_max_slots)
                            ? spark::active_slot_sample_params()[static_cast<size_t>(slot)]
                            : spark::MarkovSampleParams{};
    if (async_draft_pending_ && tcs->async_from_tree && !tcs->async_is_beam &&
        async_draft_slots_ == slots && async_draft_depth_ == depth &&
        tcs->async_anchor == anchors[0] && tcs->async_pos == pos_[slot] &&
        cur_sp.inv_temp == 0.f && tcs->async_sample.inv_temp == 0.f &&
        cur_sp.conf_cutoff == tcs->async_sample.conf_cutoff) {
      async_draft_pending_ = false;
      async_draft_slots_.clear();
      async_draft_depth_ = 0;
      tcs->async_from_tree = false;
      tcs->async_is_beam = false;
      std::vector<DraftRow> result(1);
      KprofState *kp = fab_.profiling() ? kprof_get(this) : nullptr;
      const bool ok = head_->spark->result(result.data(), slots.data(), 1, depth);
      if (kp && kp->dspark.async_active) {
        kp->observe_dspark(since_ms(kp->dspark.async_t0), kp->dspark.async_depth, false);
        kp->dspark.async_active = false;
      }
      if (!ok) throw std::runtime_error("DSpark wire timeout" + wire_captures());
      return result;
    }
  }
  drain_async_draft();
  if (head_->spark) {
    if (pp_) {
      auto cached = pp_->carry.take_drafts(slots, anchors, depth, pos_);
      if (!cached.empty()) return cached;
    }
    auto out = gpu_draft(slots, anchors, depth, pos_);
    if (pp_ && slots.size() == 1 && !out.empty())
      pp_->carry.pearl.save_lin_draft(slots[0], pos_[slots[0]], anchors[0], depth, out[0]);
    return out;
  }
  const auto anchor = anchors.front();
  KprofState *kp = fab_.profiling() ? kprof_get(this) : nullptr;
  const auto t_ds = std::chrono::steady_clock::now();
  dspark_->commit(static_cast<int>(pos_[0]), features_);
  auto project = [&](const DSpark::Block &rows) {
    head_->project_draft(rows);
    std::vector<float> result;
    logits(static_cast<int>(rows.size()), result);
    return result;
  };
  auto draft = dspark_->draft(anchor, depth, head_->embedding(anchor), head_->embedding(DSpark::mask), project);
  if (kp) kp->observe_dspark(since_ms(t_ds), depth, false);
  std::vector<DraftRow> result(1);
  result.front() = {std::move(draft.ids), {}, std::move(draft.confidence)};
  return result;
}

std::vector<DraftRow> Model::gpu_draft(const std::vector<int> &slots, const std::vector<int32_t> &anchors,
                                       int depth, const int64_t *positions) {
  std::vector<DraftRow> result(slots.size());
  std::array<const k::PairWire *, 8> wires{};
  for (int c = 0; c < nc_; ++c) wires[c] = &cards_[c]->pw;
  KprofState *kp = fab_.profiling() ? kprof_get(this) : nullptr;
  const auto t_ds = std::chrono::steady_clock::now();
  const int width = spark::dspark_draft_rows / depth;
  for (int i = 0; i < static_cast<int>(slots.size());) {
    const int count = draft_span(nc_ == 8, slots.data() + i, static_cast<int>(slots.size()) - i, width);
    recorded_ |= head_->spark->submit(*head_, wires, positions, slots.data() + i, anchors.data() + i, count, depth);
    if (!head_->spark->result(result.data() + i, slots.data() + i, count, depth))
      throw std::runtime_error("DSpark wire timeout" + wire_captures());
    i += count;
  }
  if (kp) kp->observe_dspark(since_ms(t_ds), depth, false);
  return result;
}

void Model::drain_async_draft() {
  if (!async_draft_pending_) return;
  async_draft_pending_ = false;
  TreeCommitState *tcs = tree_commit_get(this);
  const bool is_beam = tcs && tcs->async_is_beam;
  if (tcs) {
    tcs->async_from_tree = false;
    tcs->async_is_beam = false;
  }
  if (!head_ || !head_->spark) {
    async_draft_slots_.clear();
    async_draft_depth_ = 0;
    return;
  }
  KprofState *kp = fab_.profiling() ? kprof_get(this) : nullptr;
  if (is_beam && !async_draft_slots_.empty()) {
    spark::MarkovBeamTree discard{};
    (void)head_->spark->beam_result(discard, async_draft_slots_[0]);
  } else {
    std::vector<DraftRow> discard(async_draft_slots_.size());
    (void)head_->spark->result(discard.data(), async_draft_slots_.data(),
                               static_cast<int>(async_draft_slots_.size()), async_draft_depth_);
  }
  if (kp && kp->dspark.async_active) {
    kp->observe_dspark(since_ms(kp->dspark.async_t0), kp->dspark.async_depth, is_beam);
    kp->dspark.async_active = false;
  }
  async_draft_slots_.clear();
  async_draft_depth_ = 0;
}

void Model::submit_draft_async(const std::vector<int> &slots, const std::vector<int32_t> &anchors,
                               const std::vector<int64_t> &positions, int depth) {
  drain_async_draft();
  if (!head_ || !head_->spark || !draft_depth()) return;
  if (pp_ && pp_->carry.width > 0) return;
  if (native_tree_slot_ >= 0 && !native_tree_linear_) return;
  if (nc_ == 4 && !head_->lane_screened(head_->lane)) return;
  depth = std::min(depth, draft_depth());
  if (depth <= 0 || slots.empty() || slots.size() != anchors.size() || slots.size() != positions.size() ||
      slots.size() > static_cast<size_t>(slots_))
    return;
  const int count = static_cast<int>(slots.size());
  const int width = spark::dspark_draft_rows / depth;
  if (draft_span(nc_ == 8, slots.data(), count, width) != count) return;
  uint32_t seen = 0;
  int64_t slot_pos[kMaxSlots]{};
  for (int i = 0; i < count; ++i) {
    const int slot = slots[static_cast<size_t>(i)];
    const int64_t end = positions[static_cast<size_t>(i)];
    if (slot < 0 || slot >= slots_ || (seen & (1u << slot)) || anchors[static_cast<size_t>(i)] < 0 ||
        anchors[static_cast<size_t>(i)] >= cfg_.vocab)
      return;
    if (end < head_->spark->committed(slot) || end + depth > cap_ || end + depth > 1048576) return;
    seen |= 1u << slot;
    slot_pos[slot] = end;
  }
  std::array<const k::PairWire *, 8> wires{};
  for (int c = 0; c < nc_; ++c) wires[static_cast<size_t>(c)] = &cards_[static_cast<size_t>(c)]->pw;
  KprofState *kp = fab_.profiling() ? kprof_get(this) : nullptr;
  if (kp) {
    kp->dspark.async_t0 = std::chrono::steady_clock::now();
    kp->dspark.async_depth = depth;
    kp->dspark.async_active = true;
  }
  try {
    recorded_ |= head_->spark->submit(*head_, wires, slot_pos, slots.data(), anchors.data(), count, depth);
  } catch (...) {
    if (kp) kp->dspark.async_active = false;
    throw;
  }
  if (TreeCommitState *tcs = tree_commit_get(this)) {
    tcs->async_from_tree = false;
    tcs->async_is_beam = false;
  }
  async_draft_slots_ = slots;
  async_draft_depth_ = depth;
  async_draft_pending_ = true;
}

std::vector<DraftRow> Model::take_draft_async(const std::vector<int> &slots, int depth) {
  if (!async_draft_pending_) return {};
  if (TreeCommitState *tcs = tree_commit_get(this); tcs && tcs->async_is_beam) {
    drain_async_draft();
    return {};
  }
  async_draft_pending_ = false;
  if (TreeCommitState *tcs = tree_commit_get(this)) {
    tcs->async_from_tree = false;
    tcs->async_is_beam = false;
  }
  if (!head_ || !head_->spark) {
    async_draft_slots_.clear();
    async_draft_depth_ = 0;
    return {};
  }
  const int count = static_cast<int>(async_draft_slots_.size());
  std::vector<DraftRow> result(static_cast<size_t>(count));
  KprofState *kp = fab_.profiling() ? kprof_get(this) : nullptr;
  const bool ok = head_->spark->result(result.data(), async_draft_slots_.data(), count, async_draft_depth_);
  if (kp && kp->dspark.async_active) {
    kp->observe_dspark(since_ms(kp->dspark.async_t0), kp->dspark.async_depth, false);
    kp->dspark.async_active = false;
  }
  const bool match = (slots == async_draft_slots_ && depth == async_draft_depth_);
  async_draft_slots_.clear();
  async_draft_depth_ = 0;
  if (!ok) throw std::runtime_error("DSpark wire timeout" + wire_captures());
  if (!match) return {};
  return result;
}

void Model::discard_suffix(int rows, int slot) {
  drain_async_draft();
  drain_tree_commit_if_pending(this, fab_, nc_);
  const int max_discard = draft_depth()
                              ? std::max(draft_depth() + 1 + (tree_enabled() ? 2 : 0),
                                         tree_enabled() ? spark::markov_tree_max_nodes : 0)
                              : std::min(step_cap_, 32);
  if (slot < 0 || slot >= slots_ || rows < 0 || rows > max_discard || rows > pos_[slot])
    throw std::invalid_argument("DSpark: invalid suffix");
  // CSA's window has 32 spare rows, and the compressor keeps 32 even
  // positions. A verify writes at most 32 rows, so no retained row is
  // overwritten. Future compressed rows are hidden by position until reuse.
  if (pp_) {
    if (rows > 0 && pp_->carry.pearl.p2_ready && pp_->carry.pearl.p2_slot == slot) pp_->carry.pearl.clear_p2();
    if (aba_) {
      for (Model *group : {this, &pp_->encoder}) {
        if (rows > group->pos_[slot] || group->pos_[slot] != pos_[slot]) throw std::logic_error("deepseek41 PP2 inconsistent verification positions");
      }
      for (Model *group : {&pp_->encoder, this}) {
        group->pos_[slot] -= rows;
        if (group->table_) group->seq_[slot].resize(static_cast<size_t>(group->pos_[slot]));
      }
    } else {
      pp2::rollback(rows, pp_->encoder.pos_[slot], pos_[slot], pp_->encoder.seq_[slot]);
    }
    // A length limit can shorten the predicted greedy prefix. Rebuild
    // that slot's draft ring from taps if the engine keeps it alive.
    if (head_ && head_->spark && head_->spark->committed(slot) > pos_[slot]) head_->spark->reset(slot);
    return;
  }
  pos_[slot] -= rows;
  seq_[slot].resize(static_cast<size_t>(pos_[slot]));
  if (head_ && head_->spark && head_->spark->committed(slot) > pos_[slot]) head_->spark->reset(slot);
}

// ---- reads after a step ----------------------------------------------------------------------------------------------

std::vector<int32_t> Model::tokens(int rows) {
  if (!pp_ || pp_->prefix.empty()) return head_->tokens(0, rows);
  const int count = std::min(rows, static_cast<int>(pp_->prefix.size()));
  auto result = head_->tokens(0, rows - count);
  result.insert(result.begin(), pp_->prefix.begin(), pp_->prefix.begin() + count);
  return result;
}

void Model::logits(int rows, std::vector<float> &out) {
  if (rows < 0 || rows > Head::kRows + (pp_ ? int(pp_->prefix.size()) : 0))
    throw std::invalid_argument("deepseek41 model logits: rows exceed the two head buffers");
  const int prefix = pp_ ? std::min(rows, static_cast<int>(pp_->prefix.size())) : 0;
  std::array<const float *, kMaxCards> prefix_dev{};
  if (prefix > 0)
    for (int c = 0; c < nc_; ++c) prefix_dev[static_cast<size_t>(c)] = cards_[static_cast<size_t>(c)]->prefix_logits;
  head_->read_logits(rows, prefix, prefix > 0 ? prefix_dev.data() : nullptr, out);
}

int Model::cand_tiles() const { return cfg_.owns(cfg_.layers - 1) ? head_->max_cand_tiles() : 0; }

int Model::logits_cands(int rows, int T, std::vector<int32_t> &ids, std::vector<float> &vals) {
  if (rows < 1 || rows > Head::kRows + (pp_ ? int(pp_->prefix.size()) : 0))
    throw std::invalid_argument("deepseek41 model logits_cands: rows exceed the two head buffers");
  const int prefix = pp_ ? std::min(rows, static_cast<int>(pp_->prefix.size())) : 0;
  if (prefix == 0) return head_->cand_tiles(rows, T, ids, vals);
  std::array<const float *, kMaxCards> prefix_dev{};
  for (int c = 0; c < nc_; ++c) prefix_dev[static_cast<size_t>(c)] = cards_[static_cast<size_t>(c)]->prefix_logits;
  return head_->cand_tiles_pp2(rows, prefix, prefix_dev.data(), T, ids, vals);
}

void Model::route_ids(int rows, std::vector<int32_t> &ids) {
  if (pp_) throw std::logic_error("deepseek41 PP2 does not support the route_ids probe");
  const int M = cfg_.moe_layers(), K = cfg_.topk, T = k::kMoeMaxTopk;
  std::vector<int32_t> raw(static_cast<size_t>(M) * rows * T);
  auto &q = fab_.compute(0);
  const auto *base = reinterpret_cast<const char *>(cards_[0]->msc.route);
  for (int m = 0; m < M; ++m)
    q.memcpy(raw.data() + static_cast<size_t>(m) * rows * T, base + static_cast<size_t>(m) * sizeof(k::MoeRoute) + offsetof(k::MoeRoute, ids),
             static_cast<size_t>(rows) * T * sizeof(int32_t));
  q.wait();
  ids.resize(static_cast<size_t>(M) * rows * K);
  for (int m = 0; m < M; ++m)
    for (int r = 0; r < rows; ++r)
      for (int j = 0; j < K; ++j) ids[(static_cast<size_t>(m) * rows + r) * K + j] = raw[(static_cast<size_t>(m) * rows + r) * T + j];
}

// ---- hit counts and the prompt-time split ------------------------------------------------------------------------------

void Model::count_hits(int rows, uint64_t pool0, bool decode) {
  // Every cold pick goes to the pool (no device fallback). Its count is
  // published before the done word on both prompt and decode requests.
  // Resident steps have no cold picks. Avoid M small readbacks plus q.wait().
  const uint64_t picks = static_cast<uint64_t>(cfg_.layer_end() - cfg_.first_layer) * cfg_.topk * rows;
  const uint64_t cold = cpu_on_ ? std::min(cpu_pool_[0]->row_picks() - pool0, picks) : 0;
  const uint64_t hot = picks - cold;
  const int step = part_ == Span::front ? 0 : 1;  // the two parts of group A are one step
  if (decode) {
    hit_.decode_steps += step;
    hit_.decode_picks += picks;
    hit_.decode_hot += hot;
  } else {
    hit_.prompt_steps += step;
    hit_.prompt_picks += picks;
    hit_.prompt_hot += hot;
  }
}

Model::HitStats Model::hit_delta(const HitStats &a, const HitStats &b) {
  HitStats d;
  d.decode_steps = a.decode_steps - b.decode_steps, d.decode_picks = a.decode_picks - b.decode_picks, d.decode_hot = a.decode_hot - b.decode_hot;
  d.prompt_steps = a.prompt_steps - b.prompt_steps, d.prompt_picks = a.prompt_picks - b.prompt_picks, d.prompt_hot = a.prompt_hot - b.prompt_hot;
  return d;
}

std::string Model::hit_line(const HitStats &h) {
  auto one = [](const char *name, uint64_t hot, uint64_t picks, uint64_t steps) {
    char b[192];
    if (picks == 0) std::snprintf(b, sizeof b, "%s - (no steps)", name);
    else
      std::snprintf(b, sizeof b, "%s %.1f %% (hot %s of %s picks, %s steps)", name, 100.0 * static_cast<double>(hot) / static_cast<double>(picks),
                    grouped(hot).c_str(), grouped(picks).c_str(), grouped(steps).c_str());
    return std::string(b);
  };
  return "hit rate " + one("decode", h.decode_hot, h.decode_picks, h.decode_steps) + ", " + one("prompt", h.prompt_hot, h.prompt_picks, h.prompt_steps);
}

const char *Model::part_name(int part) {
  static const char *const names[kParts] = {"routed MoE (+ shared expert, exchange)", "CSA attention (+ exchange)",
                                            "mHC (+ the attn and ffn norms)", "n-gram add", "head (embed, collapse, lm_head, pick)"};
  return part >= 0 && part < kParts ? names[part] : "?";
}

void Model::set_part_profile(bool on) {
  if (pp_) throw std::logic_error("deepseek41 PP2 does not support the set_part_profile probe");
  if (on && !fab_.profiling()) throw std::runtime_error("deepseek41 model: the prompt-time split needs a Fabric with queue profiling");
  part_prof_ = on;
}

void Model::part_mark(int part) { prun_->marks.emplace_back(part, fab_.compute(0).ext_oneapi_submit_barrier()); }

void Model::part_collect(int rows) {
  namespace ep = sycl::info::event_profiling;
  const auto &mk = prun_->marks;
  if (mk.size() < 2) return;
  std::vector<uint64_t> t(mk.size());
  for (size_t i = 0; i < mk.size(); ++i) t[i] = mk[i].second.get_profiling_info<ep::command_end>();
  PartProfile one;
  one.steps = 1;
  one.rows = rows;
  for (size_t i = 1; i < mk.size(); ++i) one.ms[mk[i].first] += static_cast<double>(static_cast<int64_t>(t[i] - t[i - 1])) * 1e-6;
  one.total = static_cast<double>(static_cast<int64_t>(t.back() - t.front())) * 1e-6;
  for (const auto &e : prun_->moe) {
    one.moe_route += span_ms(e.router) + span_ms(e.route);
    one.moe_shared += span_ms(e.gate_up) + span_ms(e.down);
    one.moe_cpu_wait += span_ms(e.cpu_wait);
    one.moe_combine += span_ms(e.combine);
  }
  auto add = [&](PartProfile &p) {
    p.steps += one.steps;
    p.rows += one.rows;
    for (int i = 0; i < kParts; ++i) p.ms[i] += one.ms[i];
    p.moe_route += one.moe_route, p.moe_shared += one.moe_shared, p.moe_cpu_wait += one.moe_cpu_wait, p.moe_combine += one.moe_combine;
    p.total += one.total;
  };
  add(prof_all_);
  if (rows == step_cap_) add(prof_full_);
}

bool Model::cards_agree() {
  const size_t nr = static_cast<size_t>(Head::kRows) * sets_->mhc.shape.width(), no = static_cast<size_t>(Head::kRows) * cfg_.hidden;
  std::vector<uint16_t> r[kMaxCards], o[kMaxCards];
  for (int c = 0; c < nc_; ++c) {
    r[c].resize(nr);
    o[c].resize(no);
    fab_.compute(static_cast<size_t>(c)).memcpy(r[c].data(), head_->res(c), nr * 2);
    fab_.compute(static_cast<size_t>(c)).memcpy(o[c].data(), head_->card(c).out, no * 2).wait();
  }
  for (int c = 1; c < nc_; ++c)
    if (r[c] != r[0] || o[c] != o[0]) return false;
  return true;
}

// Card c's first-failure records as text ("" = none): w = its 32 error words (pair wire at 0, MoE wire at 16), hw = the
// head's record. A slot is named by its word offset in the card's inbox of that wire; the MoE wire's layout is fixed
// (moe.cpp: [hop][parity][kMoeRows][hidden]), the pair wire's hop region and row shape are the kernel's (wire.cpp).
std::string Model::wire_capture_text(int c, const uint32_t *w, const uint32_t *hw) const {
  const Card &K = *cards_[static_cast<size_t>(c)];
  std::string d;
  auto one = [&](const char *wire, const uint32_t *r, const uint32_t *inbox, size_t words, bool moe) {
    if (r[0] != k::kWireCapDone) return;
    const uint64_t a = (static_cast<uint64_t>(r[2]) << 32) | r[1], b = reinterpret_cast<uint64_t>(inbox);
    char t[320];
    if (a < b || a >= b + words * 4) {
      std::snprintf(t, sizeof t, " [first failure, %s: slot 0x%llx outside this card's inbox, %u words, first word 0x%08x, last 0x%08x]", wire,
                    static_cast<unsigned long long>(a), r[3], r[4], r[5]);
    } else if (moe) {
      const size_t off = (a - b) / 4, H = static_cast<size_t>(cfg_.hidden), hop = 2 * k::kMoeRows * H;
      std::snprintf(t, sizeof t, " [first failure, %s: hop %zu, parity %zu, row %zu, column %zu (slot word %zu of %zu), %u words, first word 0x%08x, last 0x%08x]",
                    wire, off / hop + 1, off % hop / (k::kMoeRows * H), off % (k::kMoeRows * H) / H, off % H, off, words, r[3], r[4], r[5]);
    } else {
      std::snprintf(t, sizeof t, " [first failure, %s: slot word %zu of %zu, %u words, first word 0x%08x, last 0x%08x]", wire, static_cast<size_t>((a - b) / 4),
                    words, r[3], r[4], r[5]);
    }
    d += t;
  };
  one("pair wire", w + k::kWireCapAt, K.pw.inbox, k::pair_wire_words(cfg_.hidden, nc_), false);
  one("MoE wire", w + 16 + k::kWireCapAt, K.mw.inbox, k::moe_wire_words(sets_->moe.shape_of(c)), true);
  one("head pick", hw, head_->card(c).wire.inbox, k::kPickWireWords8, false);
  return d;
}

std::string Model::wire_captures() {
  std::string d;
  for (int c = 0; c < nc_; ++c) {
    uint32_t w[32] = {}, hw[k::kWireCapWords] = {};
    head_->wire_error(c, hw);
    fab_.compute(static_cast<size_t>(c)).memcpy(w, cards_[static_cast<size_t>(c)]->err, sizeof w).wait();
    if (const std::string t = wire_capture_text(c, w, hw); !t.empty()) d += " card " + std::to_string(fab_.rank_index(c)) + ":" + t;
  }
  return d;
}

// Enqueue all snapshots before the barrier. The in-order queues place each copy
// after its last wire operation. Only the head stage can change the pick error.
uint32_t Model::check_queues(bool pick) {
  StepGraph::snapshot(*this, pick);
  return StepGraph::finish(*this, pick);
}

void Model::StepGraph::snapshot(Model &m, bool pick) {
  const int first = pick ? 0 : 16;
  for (int c = 0; c < m.nc_; ++c)
    m.fab_.compute(c).memcpy(m.cards_[c]->err_host + first, m.head_->card(c).wire.error + first, (48 - first) * sizeof(uint32_t));
}

// Adds the finished step to the totals of its row count. The stamps count GPU cycles, whose rate follows the card's clock,
// so each card's rate comes from the host's time between the ends of two steps. The sum of the parts then checks step_ms.
// A card's count can start again at a lower value between two steps (seen in the windows with pauses between the steps).
// Such a pair gives no rate, and its unsigned difference made the rate of the whole window 2^64 cycles too high.
void Model::StepGraph::read_stamps(Model &m, int period) {
  const auto now = Profile::Clock::now();
  const Bucket &b = *std::exchange(profile.step, nullptr);
  const int cards = std::min<int>(m.nc_, k::kWireCardsMax);
  const double gap = std::chrono::duration<double, std::milli>(now - profile.end).count();
  auto &t = profile.totals[current.rows];
  bool use = !profile.recorded && gap < 500;  // a graph just recorded, or a pause before this step
  for (int c = 0; c < cards; ++c) {
    if (b.parts[c].empty()) return;
    const uint64_t *at = m.cards_[c]->stamps.host;
    use = use && std::is_sorted(at, at + b.parts[c].size());
  }
  for (int c = 0; c < cards; ++c) {
    const auto &parts = b.parts[c];
    const uint64_t *at = m.cards_[c]->stamps.host, last = at[parts.size() - 1];
    if (use) {
      if (at[0] > profile.last[c]) t.gap_ticks[c] += static_cast<double>(last - profile.last[c]), t.gap_ms[c] += gap;
      for (size_t i = 1; i < parts.size(); ++i)
        t.ticks[c][static_cast<size_t>(parts[i])] += static_cast<double>(at[i] - at[i - 1]);
    }
    profile.last[c] = last;
  }
  profile.end = now;
  if (!use) return;
  t.wall += std::chrono::duration<double, std::milli>(now - profile.start).count();
  if (++t.steps < period) return;
  for (int c = 0; c < cards; ++c)
    if (t.gap_ticks[c] <= 0) return;  // no rate yet: report after a later step
  static constexpr const char *names[] = {"start",        "embed",   "engram_wait", "engram",      "mhc",         "csa_prep", "csa_idx", "csa_attn",
                                          "attn_sum_mhc", "capture", "moe",         "moe_and_sum", "moe_sum_mhc", "head"};
  static_assert(std::size(names) == static_cast<size_t>(StepPart::count));
  auto ms = [&](int c, StepPart p) { return t.ticks[c][static_cast<size_t>(p)] * t.gap_ms[c] / t.gap_ticks[c] / t.steps; };
  std::string line, moe, sums, ghz;
  char s[64];
  auto add = [&](std::string &to, const char *f, auto... v) { std::snprintf(s, sizeof s, f, v...), to += s; };
  double sum = 0;
  for (size_t p = 1; p < std::size(names); ++p) {
    double mean = 0;
    for (int c = 0; c < cards; ++c) mean += ms(c, static_cast<StepPart>(p)) / cards;
    if (mean > 0) add(line, " %s=%.2f", names[p], mean);
    sum += mean;
  }
  for (int c = 0; c < cards; ++c) {
    const char *sep = c ? "/" : "";
    add(moe, "%s%.2f", sep, ms(c, StepPart::moe) + ms(c, StepPart::moe_and_sum));
    add(sums, "%s%.2f", sep, ms(c, StepPart::attn_sum_mhc) + ms(c, StepPart::moe_sum_mhc));
    add(ghz, "%s%.2f", sep, t.gap_ticks[c] / t.gap_ms[c] * 1e-6);
  }
  std::fprintf(stderr,
               "deepseek41: step profile, layers %d-%d, rows %d, %d steps: step_ms=%.2f parts_ms=%.2f |%s | by card: moe=%s sums_mhc=%s ghz=%s\n",
               m.cfg_.first_layer, m.cfg_.layer_end() - 1, current.rows, t.steps, t.wall / t.steps, sum, line.c_str(), moe.c_str(), sums.c_str(),
               ghz.c_str());
  t = {};
}

uint32_t Model::StepGraph::finish(Model &m, bool pick) {
  m.fab_.wait_compute();
  if (m.graph_ && m.graph_->profile.step) {
    static const int period = step_stamp_period(m.fab_, true);
    m.graph_->read_stamps(m, period);
  }
  // Every card of the stage is idle, so its mailboxes are empty and either parity is free. Start each step at parity 0.
  // A stage with an odd layer count then replays one graph per shape, as an even one does.
  m.pair_parity_ = m.moe_parity_ = 0;
  uint32_t e = 0;
  for (int c = 0; c < m.nc_; ++c) {
    const auto *w = m.cards_[c]->err_host;
    e |= (pick ? w[0] : 0) | w[16] | w[32];
  }
  return e;
}

uint32_t Model::wire_errors() { return check_queues(true) | (pp_ ? pp_->encoder.wire_errors() : 0u); }

double Model::gpu_span_ms() const {
  if (opt_.pp2_tp4 || !fab_.profiling()) return -1;
  try {
    const auto &e = head_->events(0);
    return static_cast<double>(e.pick.get_profiling_info<sycl::info::event_profiling::command_end>() -
                               e.embed.get_profiling_info<sycl::info::event_profiling::command_start>()) /
           1e6;
  } catch (const sycl::exception &) {
    return -1;
  }
}

Model::MoeCpuStats Model::moe_cpu_stats() const {
  MoeCpuStats st = pp_ ? pp_->encoder.moe_cpu_stats() : MoeCpuStats{};
  for (int c = 0; c < nc_; ++c) {
    if (!cpu_pool_[c]) continue;
    st.requests += cpu_pool_[c]->served();
    st.experts += cpu_pool_[c]->experts();
    st.slow += cpu_pool_[c]->slow();
    st.late += cpu_pool_[c]->late();
    st.busy_us += cpu_pool_[c]->busy_us();
    st.stolen += cpu_pool_[c]->stolen();
    st.steal = st.steal || cpu_pool_[c]->steal();
    st.max_us = std::max(st.max_us, cpu_pool_[c]->max_us());
    st.timeouts += __atomic_load_n(&cpu_link_[c].mail->timeouts, __ATOMIC_RELAXED);
  }
  st.timeouts += timeouts_cleared_;  // the words recover_after_pool_timeout cleared
  return st;
}

bool Model::expert_hot(int slot, int expert) const {
  return pp_ && !cfg_.owns(slot) ? pp_->encoder.expert_hot(slot, expert) : experts_->hot(slot, expert);
}

// The table's drive reads (each row a 4 KiB direct read; 8 KiB at a page border is not counted) and the expert store's
// background reads (the warm read and the prefetch).
uint64_t Model::background_read_bytes() const {
  uint64_t table = table_ ? static_cast<uint64_t>(table_->rows_read()) * 4096u : pp_->encoder.background_read_bytes();
  if (table_ && pp_ && aba_) table += pp_->encoder.background_read_bytes();  // each group reads its own n-gram layer
  if (!experts_) return table;
  const auto st = experts_->stats();
  return table + st.warm_bytes + st.prefetch_bytes;
}

common::IqDirectStats Model::direct_stats(bool take_max) const {
  return experts_ ? experts_->direct_stats(take_max) : common::IqDirectStats{};
}

bool Model::wait_warm(double max_s) const {
  const auto start = std::chrono::steady_clock::now();
  if (pp_ && !pp_->encoder.wait_warm(max_s)) return false;
  if (pp_) max_s = std::max(0., max_s - since_s(start));
  return !experts_ || experts_->wait_warm(max_s, "deepseek41");
}

Model::MoeOnlyTimes Model::moe_only(const uint16_t *x, int rows, uint16_t *out) {
  if (pp_) throw std::logic_error("deepseek41 PP2 does not support the moe_only probe");
  if (rows < 1 || rows > k::kStepRows64 || (cpu_on_ && (rows > k::kMoeCpuRows || rows * cfg_.topk > k::kMoeCpuMax)))
    throw std::invalid_argument("deepseek41 moe_only: rows out of range");
  if (!fab_.profiling()) throw std::runtime_error("deepseek41 moe_only: needs a fabric with profiling queues");
  Sets &S = *sets_;
  const int M = cfg_.moe_layers(), H = cfg_.hidden;
  const size_t slot = static_cast<size_t>(k::kStepRows64) * H, part = static_cast<size_t>(rows) * H;
  for (int c = 0; c < nc_; ++c) {
    Card &K = *cards_[static_cast<size_t>(c)];
    auto &q = fab_.compute(static_cast<size_t>(c));
    if (!K.bx) {
      for (bf16 **b : {&K.bx, &K.by}) {
        *b = static_cast<bf16 *>(fab_.alloc(static_cast<size_t>(c), M * slot * 2));
        K.mem.push_back(*b);
        q.memset(*b, 0, M * slot * 2);
      }
    }
    for (int m = 0; m < M; ++m) q.memcpy(K.bx + m * slot, x + m * part, part * 2);
    q.wait();
  }
  const uint64_t pool0 = cpu_on_ && cpu_pool_[0] ? cpu_pool_[0]->row_picks() : 0;
  std::vector<k::MoeEvents> ev(static_cast<size_t>(M));  // card 0's
  const auto t0 = std::chrono::steady_clock::now();
  for (int m = 0; m < M; ++m) {
    for (int c = 0; c < nc_; ++c) {
      Card &K = *cards_[static_cast<size_t>(c)];
      k::MoeScratch sc = K.msc;
      sc.route = K.msc.route + m;
      if (c == 0 && hits_ && rows == 1) sc.hits = hits_ + static_cast<size_t>(m) * cfg_.experts;  // the exchange's reads, as in a step
      const auto e = k::moe_decode(fab_.compute(static_cast<size_t>(c)), S.moe.shape_of(c), rows, K.bx + m * slot,
                                   S.moe.w[static_cast<size_t>(c)][static_cast<size_t>(m)], sc, &K.mw, moe_parity_, K.by + m * slot, 0, 0,
                                   cpu_on_ ? &cpu_link_[c] : nullptr);
      if (c == 0) ev[static_cast<size_t>(m)] = e;
    }
    moe_parity_ ^= 1;
  }
  for (int c = 0; c < nc_; ++c) fab_.compute(static_cast<size_t>(c)).wait_and_throw();
  MoeOnlyTimes t;
  t.wall_ms = since_ms(t0);
  namespace event_profiling = sycl::info::event_profiling;
  auto ns = [](const sycl::event &e, bool end) {
    return static_cast<double>(end ? e.get_profiling_info<event_profiling::command_end>() : e.get_profiling_info<event_profiling::command_start>());
  };
  t.span_ms = (ns(ev.back().combine, true) - ns(ev.front().router, false)) / 1e6;
  if (cpu_on_)
    for (const auto &e : ev) t.cpu_wait_ms += (ns(e.cpu_wait, true) - ns(e.cpu_wait, false)) / 1e6;
  cpu_timeout_check();
  if (const uint32_t e = wire_errors()) throw std::runtime_error("deepseek41 moe_only: a mailbox wait timed out (wire error bits " + std::to_string(e) + ")" + wire_captures());
  count_hits(rows, pool0, rows == 1);  // the probe's hit rate counts these picks
  if (exchange_) exchange_->tick(rows);  // the exchange learns from these steps as from decode steps
  if (out) {
    auto &q = fab_.compute(0);
    for (int m = 0; m < M; ++m) q.memcpy(out + m * part, cards_[0]->by + m * slot, part * 2);
    q.wait();
  }
  return t;
}

bool Model::recover_after_pool_timeout(int wait_ms) {
  try {
    for (int c = 0; c < nc_; ++c) fab_.compute(static_cast<size_t>(c)).wait_and_throw();
    if (wire_errors() != 0u) return false;
  } catch (...) {
    return false;
  }
  // A lookahead may leave a late request on either socket. Do not restore any
  // mailbox until every poller on both stages has finished its final request.
  std::vector<Model *> stages{this};
  if (pp_) stages.push_back(&pp_->encoder);
  bool timed_out = false;
  for (auto *stage : stages)
    for (int c = 0; c < stage->nc_ && stage->cpu_on_; ++c) {
      const auto *mail = stage->cpu_link_[c].mail;
      if (mail && __atomic_load_n(&mail->timeouts, __ATOMIC_ACQUIRE)) timed_out = true;
    }
  if (!timed_out) return false;
  const auto t0 = std::chrono::steady_clock::now();
  for (auto *stage : stages)
    for (int c = 0; c < stage->nc_ && stage->cpu_on_; ++c) {
      const auto *mail = stage->cpu_link_[c].mail;
      if (!stage->cpu_pool_[c] || !mail) continue;
      while (__atomic_load_n(&mail->done, __ATOMIC_ACQUIRE) != __atomic_load_n(&mail->req, __ATOMIC_ACQUIRE)) {
        if (since_ms(t0) > wait_ms) return false;
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
      }
    }
  for (auto *stage : stages) {
    for (int c = 0; c < stage->nc_ && stage->cpu_on_; ++c) {
      if (stage->cpu_pool_[c]) stage->cpu_pool_[c]->serve_group(nullptr);
      if (auto *mail = stage->cpu_link_[c].mail)
        stage->timeouts_cleared_ += __atomic_exchange_n(&mail->timeouts, 0u, __ATOMIC_ACQ_REL);
    }
    stage->fab_.mail_restore();
  }
  std::fprintf(stderr, "deepseek41 model: recovered from a CPU-pool timeout: the pools are idle after %.0f ms; a fresh sequence\n", since_ms(t0));
  for (int sl = 0; sl < slots_; ++sl) begin_sequence(sl);
  ++recoveries_;
  return true;
}

// no_fallback: a timed-out wait left a layer's cold experts out of its sum, so the model stops (after the step's wait).
void Model::cpu_timeout_check() const {
  for (int c = 0; c < nc_ && cpu_on_; ++c)
    if (__atomic_load_n(&cpu_link_[c].mail->timeouts, __ATOMIC_RELAXED) != 0u) {
      // the bound in force is the link's tick count; it lasts the stated ms at the lowest GT clock and less at a higher one
      const uint64_t ticks = cpu_link_[c].wait_cycles;
      throw std::runtime_error("deepseek41 model: card " + std::to_string(fab_.rank_index(c)) + " timed out waiting for the MoE CPU pool (bound " +
                               std::to_string(ticks / k::kGtTicksPerMsMin) + " ms = " + std::to_string(ticks) +
                               " GT ticks; less time at a GT clock above the lowest): the step's output is wrong");
    }
}

// ---- per-layer dumps (llama.cpp tensor names; card 0; the steps run eagerly) -------------------------------------------

void Model::dump_host(const std::string &name, int layer, const float *v, size_t n, const char *ext) {
  const std::string file = opt_.dump_dir + "/" + name + (layer >= 0 ? "-" + std::to_string(layer) : std::string()) + ext;
  const bool first = dumped_.insert(file).second;
  std::FILE *f = std::fopen(file.c_str(), first ? "wb" : "ab");
  if (!f) throw std::runtime_error("deepseek41 model: cannot write " + file);
  const size_t w = std::fwrite(v, 4, n, f);
  std::fclose(f);
  if (w != n) throw std::runtime_error("deepseek41 model: short write to " + file);
}

void Model::dump_dev(const std::string &name, int layer, const void *dev, size_t n, bool is_bf16) {
  for (int c = 0; c < nc_; ++c) fab_.compute(static_cast<size_t>(c)).wait_and_throw();
  auto &q = fab_.compute(0);
  std::vector<float> f(n);
  if (is_bf16) {
    std::vector<uint16_t> b(n);
    q.memcpy(b.data(), dev, n * 2).wait();
    for (size_t i = 0; i < n; ++i) f[i] = bf16_to_f32(b[i]);
  } else {
    q.memcpy(f.data(), dev, n * 4).wait();
  }
  dump_host(name, layer, f.data(), n);
}

}  // namespace xenithium::arch::deepseek41
