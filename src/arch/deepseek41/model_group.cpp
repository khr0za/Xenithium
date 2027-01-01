// Xenithium · deepseek41 Model: the prompt group pass (on by default; XEN_DS_PROMPT_GROUP=0 turns it off; model.hpp
// prefill_group), as glm53's (src/arch/glm53/model_group.cpp), with its stream path as an option (prompt_stream.hpp).
//
// Why: at up to 32 rows per step the CPU pool reads each cold expert for about 1 row, so a long prompt reads the cold
// weights again at each step and the cards wait for the pool. Layer-major over a group of chunks, the pool gets one
// request per layer with every chunk's rows (MoeCpuGroup): each cold expert is read once per group.
// Per layer: pass A (each chunk in order: mHC (with the n-gram add at the table layers), attention, mHC, then
// moe_route_group, which writes the chunk's cold list into its own mailbox and its x rows into the group's host x); one
// wait for both cards; both pools' group requests at the same time; pass B (each chunk's moe_decode, unchanged: its pool
// request is answered from the group's store). The CSA states advance chunk by chunk and each chunk keeps its own
// selections. With prompt streaming enabled, qualifying layers run the grouped bf16 DPAS kernels instead. Their
// rounding differs from the int8 activation path. Fully resident TP8 skips the CPU lists and routes the whole group.
#include <algorithm>
#include <bitset>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <functional>
#include <future>
#include <limits>
#include <memory>
#include <mutex>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <stop_token>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>

#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/oneapi/backend/level_zero.hpp>

#include "head.hpp"
#include "model_internal.hpp"
#include "csa_kv_tier_rt.hpp"
#include "prefill_schedule.hpp"
#include "xenithium/arch/deepseek41/dspark.hpp"
#include "xenithium/arch/deepseek41/engram_table.hpp"
#include "xenithium/arch/common/iq_expert_store.hpp"
#include "xenithium/arch/deepseek41/model.hpp"
#include "xenithium/arch/deepseek41/prefix_cache.hpp"
#include "xenithium/arch/deepseek41/prompt_stream.hpp"
#include "xenithium/kernels/attention/csa_index.hpp"
#include "xenithium/kernels/attention/csa_pf_attn.hpp"
#include "xenithium/kernels/attention/qsa.hpp"
#include "xenithium/kernels/comm/xgmi_keepalive.hpp"
#include "xenithium/kernels/gemm/pf_dense.hpp"
#include "xenithium/kernels/moe/moe_cpu.hpp"
#include "xenithium/kernels/moe/moe_rows.hpp"
#include "xenithium/kernels/rows.hpp"
#include "xenithium/kernels/tile/dpas_int8.hpp"
#include "xenithium/kernels/tile/iq_tile.hpp"
#include "xenithium/rt/l0.hpp"
#include "xenithium/util/env.hpp"

namespace xenithium::arch::deepseek41 {

namespace k = xenithium::kernels;
namespace esimd = sycl::ext::intel::esimd;
namespace xmx = esimd::xmx;
using bf16 = sycl::ext::oneapi::bfloat16;

class DsPfSharedSwigluK;
class DsPfSharedAddK;
class DsPfCsaScoreMt4QK;

namespace {
double ms_since(std::chrono::steady_clock::time_point t0) {
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}
int env_int(const char *name, int def) { return util::env_int_or(name, def); }
constexpr int kGroupWaitMs = 60000;  // the host's bound on one pool group request

constexpr int kPrefillHalf = 4096;
// The card has one compute engine, and each step of a folded sum runs or polls on it. A second queue then hides none of the
// wire, so a group runs on one queue. Set true when the wire's transfers and its waits both leave the compute engine.
constexpr bool kWireLeavesComputeEngine = false;
static_assert(RowGather::kRanks == k::kWireCardsMax && OwnRows::kRanks == k::kWireCardsMax);

// Keep consecutive wire calls on opposite receive slots. An odd number
// of calls per half starts M0 and M1 on opposite slots on both passes.
PromptSum half_sum(int tokens, int fold) {
  auto sum = PromptSum::plan(tokens, fold);
  sum.calls |= 1;
  return sum;
}

class CardCrew;

// Per-group batched CSA/Engram scratch state (owned by model_group.cpp without changing model_internal.hpp).
struct GroupBatchState {
  PrefillBatchLayout layout;
  uint8_t *slab[kMaxCards] = {};
  std::vector<k::CsaSel> sel_layer[kMaxCards];
  CsaUnionLayout union_layout{};
  uint8_t *union_buf[kMaxCards] = {};
  bool union_aliased = false;
  int32_t *idx_host_ids = nullptr;
  int32_t *idx_host_n = nullptr;
  int32_t *idx_host_blocks = nullptr;
  int32_t *idx_host_nblocks = nullptr;
  int stream_row0 = 0;
  CardCrew *crew = nullptr;     // stream_layer's submitters while the batched pass runs (null: one host thread)
  double stream_fill_wait = 0;  // the last stream_layer's host waits (ms): for the pools' fills,
  double stream_card_wait = 0;  // and for the cards (ring copies and the calls that hold a VRAM half)
  // The DMA ring shares send storage and epoch counters across parities.
  // Serialize wire launches here. Hop-3 owns the separate copy engine.
  std::unique_ptr<sycl::queue> wire_q[kMaxCards];
};

// Card c's part of the exchange of layer l's selection, group rows [g0, g0 + rows), sharded by csa_index_shard.
k::CsaIndexGather index_gather(const GroupBatchState &b, const k::CsaShape &cs, int cards, int c, size_t l, int g0,
                               int rows, bool cand_src) {
  k::CsaIndexGather g;
  g.card = c, g.cards = cards;
  for (int i = 0; i < cards; ++i) {
    const size_t at = static_cast<size_t>(i);
    g.first[at] = g0 + csa_index_shard(rows, i, cards).r0;
    g.sel[at] = b.sel_layer[i][l];
  }
  g.first[static_cast<size_t>(cards)] = g0 + rows;
  g.host.ids = b.idx_host_ids, g.host.n = b.idx_host_n;
  g.host.blocks = b.idx_host_blocks, g.host.nblocks = b.idx_host_nblocks;
  g.top_k = cs.top_k, g.cand_blocks = cand_src ? cs.cand_blocks : 0;
  return g;
}

// Reusable exception-safe host barrier across each_card() submitter threads for TP-sharded CSA index allgather.
class CardBarrier {
 public:
  explicit CardBarrier(int n) : n_(n) {}
  bool arrive_and_wait() {
    std::unique_lock<std::mutex> lk(mu_);
    if (aborted_) return false;
    const int gen = gen_;
    if (++arrived_ == n_) {
      arrived_ = 0;
      ++gen_;
      cv_.notify_all();
      return true;
    }
    cv_.wait(lk, [&] { return aborted_ || gen_ != gen; });
    return !aborted_;
  }
  void abort() {
    std::lock_guard<std::mutex> lk(mu_);
    aborted_ = true;
    cv_.notify_all();
  }

 private:
  std::mutex mu_;
  std::condition_variable cv_;
  int n_ = 1, arrived_ = 0, gen_ = 0;
  bool aborted_ = false;
};

// Holds an Engram layer's uploads until each card's queue reaches a marker. An upload (52 MB for 8,192 rows) fills the
// one copy engine of a B70, and the sums' Hop 3 needs the same engine: a sum that meets an upload stalls all eight cards.
class UploadGate {
 public:
  void mark(int c, sycl::event after) {
    {
      std::lock_guard<std::mutex> lk(mu_);
      after_[c] = std::move(after);
    }
    cv_.notify_all();
  }
  // A card without a marker uploads at once.
  void release() {
    {
      std::lock_guard<std::mutex> lk(mu_);
      open_ = true;
    }
    cv_.notify_all();
  }
  void wait(int c) {
    std::optional<sycl::event> after;
    {
      std::unique_lock<std::mutex> lk(mu_);
      cv_.wait(lk, [&] { return open_ || after_[c].has_value(); });
      after = after_[c];
    }
    if (after) after->wait();
  }

 private:
  std::mutex mu_;
  std::condition_variable cv_;
  std::optional<sycl::event> after_[kMaxCards];
  bool open_ = false;
};

// each_card() with submitter threads that stay parked between the layers of one prefill group.
// Card 0 stays on the caller. Every card joins before the first error by card number is rethrown.
class CardCrew {
 public:
  explicit CardCrew(int cards) : errors_(static_cast<size_t>(cards)) {
    for (int c = 1; c < cards; ++c)
      threads_.emplace_back([this, c](std::stop_token stop) { work(c, stop); });
  }
  void run(const std::function<void(int)> &fn) {
    {
      std::lock_guard<std::mutex> lk(mu_);
      fn_ = &fn;
      left_ = threads_.size();
      ++gen_;
    }
    go_.notify_all();
    call(0);
    std::unique_lock<std::mutex> lk(mu_);
    done_.wait(lk, [&] { return left_ == 0; });
    for (auto &e : errors_)
      if (e) std::rethrow_exception(e);
  }

 private:
  void call(int c) {
    try {
      (*fn_)(c);
    } catch (...) {
      errors_[static_cast<size_t>(c)] = std::current_exception();
    }
  }
  void work(int c, std::stop_token stop) {
    for (uint64_t seen = 0;;) {
      {
        std::unique_lock<std::mutex> lk(mu_);
        if (!go_.wait(lk, stop, [&] { return gen_ != seen; })) return;
        seen = gen_;
      }
      call(c);
      std::lock_guard<std::mutex> lk(mu_);
      if (--left_ == 0) done_.notify_one();
    }
  }

  std::mutex mu_;
  std::condition_variable_any go_;
  std::condition_variable done_;
  const std::function<void(int)> *fn_ = nullptr;
  std::vector<std::exception_ptr> errors_;
  size_t left_ = 0;
  uint64_t gen_ = 0;
  std::vector<std::jthread> threads_;  // last member: stops and joins before the state above goes away
};

std::mutex g_batch_mu;
std::unordered_map<const void *, GroupBatchState> g_batch_state;
std::unordered_map<const Model *, int64_t> g_prompt_end;
std::unordered_map<const Model *, std::array<int64_t, kMaxSlots>> g_skip_target;

int64_t get_skip_target(const Model *model, int slot) {
  std::lock_guard<std::mutex> lk(g_batch_mu);
  if (auto it = g_skip_target.find(model); it != g_skip_target.end()) return it->second[static_cast<size_t>(slot)];
  return 0;
}

void set_skip_target(const Model *model, int slot, int64_t target) {
  std::lock_guard<std::mutex> lk(g_batch_mu);
  g_skip_target[model][static_cast<size_t>(slot)] = target;
}

// Run the shared expert in bounded sub-passes so its scratch does not scale with pass_rows (91-182 MiB).
// Its own sgu/sh/sy hold kPrefillSharedMaxBatch = 512 rows (~11.4 MiB). The routed output sc.y (pass_rows x topk rows)
// is free here: the routed call before this one is done with it (in-order queue), and the next one writes it before it
// reads it. When 1,024 rows fit in it, the steps are twice as long: half the launches, and two column tiles per
// work-group read each activation row half as often. The A8 scratch holds 1,024 rows. A step of 2,048 rows also takes
// its own A8 scratch from sc.y.
// Bit-exact with moe_rows_picks for any step.
void shared_expert_add_subpass(sycl::queue &q, const k::MoeShape &s, int m, const bf16 *x,
                               const k::MoeWeights &w, const k::MoeRowsScratch &sc, int pass_rows,
                               const float *shared_gate, float *y) {
  if (!shared_gate || m <= 0 || s.shared_inter <= 0) return;
  const int SI = s.shared_w(), H = s.hidden;
  int step = kPrefillSharedMaxBatch;
  float *sgu = sc.sgu, *sy = sc.sy;
  bf16 *sh = sc.sh;
  const k::PfA8 *a8 = sc.da8.on();
  k::PfA8 a8_wide{};
  constexpr int kWide = std::min(kPrefillCsaMaxBatch, kPrefillEngramMaxBatch);
  for (const int wide : {2 * kWide, kWide}) {
    if (wide > kWide && (m <= kWide || !a8 || a8->row)) continue;
    auto line = [](size_t bytes) { return (bytes + 63) / 64 * 64; };
    const size_t rows = static_cast<size_t>(wide);
    const size_t gu_bytes = line(rows * 2 * static_cast<size_t>(SI) * sizeof(float));
    const size_t h_bytes = line(rows * static_cast<size_t>(SI) * sizeof(bf16));
    const size_t y_bytes = rows * static_cast<size_t>(H) * sizeof(float);
    const size_t room = static_cast<size_t>(pass_rows) * static_cast<size_t>(s.topk) * static_cast<size_t>(H) * sizeof(bf16);
    const size_t k_max = static_cast<size_t>(std::max(H, SI));
    const size_t q_bytes = wide > kWide ? line(rows * k_max) : 0;
    const size_t s_bytes = wide > kWide ? (k_max + 127) / 128 * static_cast<size_t>(k::pf_a8_ld(wide)) * sizeof(float) : 0;
    const size_t a8_off = gu_bytes + h_bytes + line(y_bytes);
    if (sc.y && m > step && (wide > kWide ? a8_off + q_bytes + s_bytes : gu_bytes + h_bytes + y_bytes) <= room) {
      auto *base = reinterpret_cast<uint8_t *>(sc.y);
      sgu = reinterpret_cast<float *>(base);
      sh = reinterpret_cast<bf16 *>(base + gu_bytes);
      sy = reinterpret_cast<float *>(base + gu_bytes + h_bytes);
      step = wide;
      if (wide > kWide) {
        a8_wide = k::PfA8{reinterpret_cast<int8_t *>(base + a8_off), reinterpret_cast<float *>(base + a8_off + q_bytes), false, false};
        a8 = &a8_wide;
      }
      break;
    }
  }
  int own_lo = 0, own_hi = s.shared_split ? m : 0;
  if (!s.shared_split) own_lo = m * s.card / s.cards, own_hi = m * (s.card + 1) / s.cards;
  const float clamp = s.act_clamp;
  for (int r0 = own_lo; r0 < own_hi; r0 += step) {
    const int mc = std::min(step, own_hi - r0);
    const bf16 *xs = x + static_cast<size_t>(r0) * H;
    k::pf_dense(q, mc, w.shared_gu, xs, H, k::PfOut{sgu, nullptr, 2 * SI}, a8);
    q.parallel_for<DsPfSharedSwigluK>(sycl::range<1>(static_cast<size_t>(mc) * SI), [=](sycl::id<1> id) {
      const size_t i = id[0];
      const int r = static_cast<int>(i / SI), cc = static_cast<int>(i % SI);
      float g = static_cast<float>(bf16(sgu[static_cast<size_t>(r) * 2 * SI + cc]));
      float u = static_cast<float>(bf16(sgu[static_cast<size_t>(r) * 2 * SI + SI + cc]));
      if (clamp > 0.f) {
        g = g < clamp ? g : clamp;
        u = u < clamp ? (u > -clamp ? u : -clamp) : clamp;
      }
      sh[static_cast<size_t>(r) * SI + cc] = bf16(g * (1.f / (1.f + sycl::exp(-g))) * u);
    });
    if (a8 && !a8->row && w.shared_down.kind == k::DenseKind::i8) {
      k::pf_dense(q, mc, w.shared_down, sh, SI, k::PfOut{y + static_cast<size_t>(r0) * H, nullptr, H, shared_gate + r0}, a8);
      continue;
    }
    k::pf_dense(q, mc, w.shared_down, sh, SI, k::PfOut{sy, nullptr, H}, a8);
    q.parallel_for<DsPfSharedAddK>(sycl::range<1>(static_cast<size_t>(mc) * H), [=](sycl::id<1> id) {
      const size_t i = id[0];
      const int r = r0 + static_cast<int>(i / H);
      float *o = y + static_cast<size_t>(r0) * H + i;
      *o = sy[i] * shared_gate[r] + *o;
    });
  }
  sc.mark_stage(k::MoeRowsStage::shared);
}

struct PromptScope {
  const Model *m;
  bool had = false;
  int64_t prev = 0;
  PromptScope(const Model *model, int64_t end_pos) : m(model) {
    std::lock_guard<std::mutex> lk(g_batch_mu);
    if (auto it = g_prompt_end.find(m); it != g_prompt_end.end()) {
      had = true;
      prev = it->second;
      it->second = end_pos;
    } else {
      g_prompt_end.emplace(m, end_pos);
    }
  }
  ~PromptScope() {
    std::lock_guard<std::mutex> lk(g_batch_mu);
    if (had) g_prompt_end[m] = prev;
    else g_prompt_end.erase(m);
  }
};

int64_t active_prompt_end(const Model *model, int64_t fallback) {
  std::lock_guard<std::mutex> lk(g_batch_mu);
  if (auto it = g_prompt_end.find(model); it != g_prompt_end.end()) return it->second;
  return fallback;
}

// ---- Batched Engram GPU raw decode (IQ4_NL, Q6_K, Q8_0, MXFP8) + gate-and-add kernels (up to 1,024 rows) ------------
constexpr int kEngChunk = 64;
constexpr int kEngMaxCh16 = 5;  // 16 * 5 * 64 = 5120
static_assert(static_cast<size_t>(kEngramCols) * kEngramMaxRowBytes <= static_cast<size_t>(kEngramDim) * 2,
              "raw quantized Engram rows must fit inside the BF16 staging buffer");

class DsPfEngramDecodeIq4nlK;
class DsPfEngramDecodeQ6kK;
class DsPfEngramDecodeQ8_0K;
class DsPfEngramDecodeMxfp8K;
template <int WG, int MAX_CH>
class DsPfEngramGateEsimdK;
class DsPfEngramGateSimtK;

// Decode [rows][24][144 B] raw IQ4_NL Engram rows directly on the GPU into [rows][6144] bf16.
// Bit-exact with engram_decode_row_bf16(EngramFormat::iq4_nl); ~9 GRFs/thread (0 spills).
void engram_decode_iq4nl_esimd(sycl::queue &q, int rows, const uint8_t *raw, bf16 *out) {
  if (rows <= 0) return;
  const size_t total_heads = static_cast<size_t>(rows) * kEngramCols;
  constexpr size_t kWg = 16;
  const size_t global = ((total_heads + kWg - 1) / kWg) * kWg;
  q.parallel_for<DsPfEngramDecodeIq4nlK>(sycl::nd_range<1>(global, kWg), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
    const size_t h = it.get_global_id(0);
    if (h >= total_heads) return;
    const uint32_t *src = reinterpret_cast<const uint32_t *>(raw + h * kEngramIq4nlRowBytes);
    esimd::simd<uint32_t, 32> w0 = esimd::block_load<uint32_t, 32>(src);
    esimd::simd<uint32_t, 4> w1 = esimd::block_load<uint32_t, 4>(src + 32);
    auto w0_u16 = w0.template bit_cast_view<uint16_t>();
    auto w0_u8 = w0.template bit_cast_view<uint8_t>();
    auto w1_u8 = w1.template bit_cast_view<uint8_t>();
    esimd::simd<int16_t, 16> lut;
#pragma unroll
    for (int i = 0; i < 16; ++i) lut[i] = static_cast<int16_t>(k::iq::kvalues_iq4nl[i]);
    bf16 *dst = out + h * kEngramHeadDim;
#pragma unroll
    for (int b = 0; b < kEngramHeadDim / 32; ++b) {
      const uint16_t dh_bits = static_cast<uint16_t>(w0_u16[b * 9]);
      const float d = static_cast<float>(sycl::bit_cast<sycl::half>(dh_bits));
      const int qs_off = b < 7 ? (b * 18 + 2) : 0;
      const esimd::simd<uint8_t, 16> qs = b < 7 ? esimd::simd<uint8_t, 16>(w0_u8.template select<16, 1>(qs_off))
                                                : esimd::simd<uint8_t, 16>(w1_u8);
      const esimd::simd<uint16_t, 16> q16 = qs;
      const esimd::simd<int16_t, 16> lo = lut.iselect(esimd::simd<uint16_t, 16>(q16 & static_cast<uint16_t>(15u)));
      const esimd::simd<int16_t, 16> hi = lut.iselect(esimd::simd<uint16_t, 16>(q16 >> 4));
      esimd::simd<bf16, 32> vb;
      vb.template select<16, 1>(0) = esimd::simd<float, 16>(lo) * d;
      vb.template select<16, 1>(16) = esimd::simd<float, 16>(hi) * d;
      esimd::block_store<bf16, 32>(dst + b * 32, vb);
    }
  });
}

// Decode [rows][24][210 B] raw Q6_K Engram rows directly on the GPU into [rows][6144] bf16.
// Uses 4-byte aligned 53-dword loads (zero out-of-bounds reads, since total_heads is a multiple of 24) and
// a 2-byte register shift for odd heads; bit-exact with engram_decode_row_bf16(EngramFormat::q6_k).
void engram_decode_q6k_esimd(sycl::queue &q, int rows, const uint8_t *raw, bf16 *out) {
  if (rows <= 0) return;
  const size_t total_heads = static_cast<size_t>(rows) * kEngramCols;
  constexpr size_t kWg = 16;
  const size_t global = ((total_heads + kWg - 1) / kWg) * kWg;
  q.parallel_for<DsPfEngramDecodeQ6kK>(sycl::nd_range<1>(global, kWg), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
    const size_t h = it.get_global_id(0);
    if (h >= total_heads) return;
    const size_t byte_off = h * kEngramQ6kRowBytes;
    const uint32_t *base = reinterpret_cast<const uint32_t *>(raw + (byte_off & ~size_t{3}));
    constexpr auto kAlign4 = esimd::properties{esimd::alignment<4>};
    esimd::simd<uint32_t, 64> raw32(0u);
    raw32.template select<32, 1>(0) = esimd::block_load<uint32_t, 32>(base, kAlign4);
    raw32.template select<16, 1>(32) = esimd::block_load<uint32_t, 16>(base + 32, kAlign4);
    raw32.template select<4, 1>(48) = esimd::block_load<uint32_t, 4>(base + 48, kAlign4);
    raw32[52] = base[52];
    auto u16 = raw32.template bit_cast_view<uint16_t>();
    if (byte_off & 2u) {
      const esimd::simd<uint16_t, 64> lo = u16.template select<64, 1>(1).read();
      const esimd::simd<uint16_t, 32> mi = u16.template select<32, 1>(65).read();
      const esimd::simd<uint16_t, 16> hi = u16.template select<16, 1>(97).read();
      u16.template select<64, 1>(0) = lo;
      u16.template select<32, 1>(64) = mi;
      u16.template select<16, 1>(96) = hi;
    }
    const uint16_t dh_bits = static_cast<uint16_t>(u16[104]);
    const float d = static_cast<float>(sycl::bit_cast<sycl::half>(dh_bits));
    auto u8 = raw32.template bit_cast_view<uint8_t>();
    auto i8 = raw32.template bit_cast_view<int8_t>();
    bf16 *dst = out + h * kEngramHeadDim;
#pragma unroll
    for (int half = 0; half < 2; ++half) {
      const int ql_b = half * 64;
      const int qh_b = 128 + half * 32;
      const int sc_b = 192 + half * 8;
      const int out_b = half * 128;
      const esimd::simd<uint16_t, 32> ql0 = u8.template select<32, 1>(ql_b).read();
      const esimd::simd<uint16_t, 32> ql1 = u8.template select<32, 1>(ql_b + 32).read();
      const esimd::simd<uint16_t, 32> qh = u8.template select<32, 1>(qh_b).read();
      esimd::simd<int16_t, 32> q1 =
          esimd::simd<int16_t, 32>((ql0 & static_cast<uint16_t>(0xFu)) | ((qh & static_cast<uint16_t>(3u)) << 4)) - static_cast<int16_t>(32);
      esimd::simd<int16_t, 32> q2 =
          esimd::simd<int16_t, 32>((ql1 & static_cast<uint16_t>(0xFu)) | (((qh >> 2) & static_cast<uint16_t>(3u)) << 4)) - static_cast<int16_t>(32);
      esimd::simd<int16_t, 32> q3 =
          esimd::simd<int16_t, 32>((ql0 >> 4) | (((qh >> 4) & static_cast<uint16_t>(3u)) << 4)) - static_cast<int16_t>(32);
      esimd::simd<int16_t, 32> q4 =
          esimd::simd<int16_t, 32>((ql1 >> 4) | (((qh >> 6) & static_cast<uint16_t>(3u)) << 4)) - static_cast<int16_t>(32);
      auto store32 = [dst, out_b](int off32, float ds0, float ds1, esimd::simd<int16_t, 32> qv) SYCL_ESIMD_FUNCTION {
        esimd::simd<bf16, 32> vb;
        vb.template select<16, 1>(0) = esimd::simd<float, 16>(qv.template select<16, 1>(0).read()) * ds0;
        vb.template select<16, 1>(16) = esimd::simd<float, 16>(qv.template select<16, 1>(16).read()) * ds1;
        esimd::block_store<bf16, 32>(dst + out_b + off32, vb);
      };
      store32(0, d * static_cast<float>(static_cast<int8_t>(i8[sc_b + 0])), d * static_cast<float>(static_cast<int8_t>(i8[sc_b + 1])), q1);
      store32(32, d * static_cast<float>(static_cast<int8_t>(i8[sc_b + 2])), d * static_cast<float>(static_cast<int8_t>(i8[sc_b + 3])), q2);
      store32(64, d * static_cast<float>(static_cast<int8_t>(i8[sc_b + 4])), d * static_cast<float>(static_cast<int8_t>(i8[sc_b + 5])), q3);
      store32(96, d * static_cast<float>(static_cast<int8_t>(i8[sc_b + 6])), d * static_cast<float>(static_cast<int8_t>(i8[sc_b + 7])), q4);
    }
  });
}

// Decode [rows][24][272 B] raw Q8_0 Engram rows directly on the GPU into [rows][6144] bf16.
// Bit-exact with engram_decode_row_bf16(EngramFormat::q8_0).
void engram_decode_q8_0_esimd(sycl::queue &q, int rows, const uint8_t *raw, bf16 *out) {
  if (rows <= 0) return;
  const size_t total_heads = static_cast<size_t>(rows) * kEngramCols;
  constexpr size_t kWg = 16;
  const size_t global = ((total_heads + kWg - 1) / kWg) * kWg;
  q.parallel_for<DsPfEngramDecodeQ8_0K>(sycl::nd_range<1>(global, kWg), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
    const size_t h = it.get_global_id(0);
    if (h >= total_heads) return;
    const uint32_t *src = reinterpret_cast<const uint32_t *>(raw + h * kEngramQ8_0RowBytes);
    esimd::simd<uint32_t, 64> w0;
    w0.template select<32, 1>(0) = esimd::block_load<uint32_t, 32>(src);
    w0.template select<32, 1>(32) = esimd::block_load<uint32_t, 32>(src + 32);
    esimd::simd<uint32_t, 4> w1 = esimd::block_load<uint32_t, 4>(src + 64);
    auto w0_u16 = w0.template bit_cast_view<uint16_t>();
    auto w0_i8 = w0.template bit_cast_view<int8_t>();
    auto w1_i8 = w1.template bit_cast_view<int8_t>();
    bf16 *dst = out + h * kEngramHeadDim;
#pragma unroll
    for (int b = 0; b < kEngramHeadDim / 32; ++b) {
      const uint16_t dh_bits = static_cast<uint16_t>(w0_u16[b * 17]);
      const float d = static_cast<float>(sycl::bit_cast<sycl::half>(dh_bits));
      esimd::simd<int8_t, 32> qs;
      if (b < 7) {
        qs = w0_i8.template select<32, 1>(b * 34 + 2).read();
      } else {
        qs.template select<16, 1>(0) = w0_i8.template select<16, 1>(240).read();
        qs.template select<16, 1>(16) = w1_i8.read();
      }
      esimd::block_store<bf16, 32>(dst + b * 32, esimd::simd<bf16, 32>(esimd::simd<float, 32>(qs) * d));
    }
  });
}

// Decode [rows][24][264 B] raw MXFP8 Engram rows directly on the GPU into [rows][6144] bf16.
// Bit-exact with engram_decode_row_bf16(EngramFormat::mxfp8) and lossless BF16 checkpoint rows.
void engram_decode_mxfp8_esimd(sycl::queue &q, int rows, const uint8_t *raw, bf16 *out) {
  if (rows <= 0) return;
  const size_t total_heads = static_cast<size_t>(rows) * kEngramCols;
  constexpr size_t kWg = 16;
  const size_t global = ((total_heads + kWg - 1) / kWg) * kWg;
  q.parallel_for<DsPfEngramDecodeMxfp8K>(sycl::nd_range<1>(global, kWg), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
    const size_t h = it.get_global_id(0);
    if (h >= total_heads) return;
    const uint32_t *src = reinterpret_cast<const uint32_t *>(raw + h * kEngramMxfp8RowBytes);
    constexpr auto kAlign8 = esimd::properties{esimd::alignment<8>};
    esimd::simd<uint32_t, 64> w0;
    w0.template select<32, 1>(0) = esimd::block_load<uint32_t, 32>(src, kAlign8);
    w0.template select<32, 1>(32) = esimd::block_load<uint32_t, 32>(src + 32, kAlign8);
    esimd::simd<uint32_t, 2> w1 = esimd::block_load<uint32_t, 2>(src + 64, kAlign8);
    auto w0_u8 = w0.template bit_cast_view<uint8_t>();
    auto w1_u8 = w1.template bit_cast_view<uint8_t>();
    bf16 *dst = out + h * kEngramHeadDim;
#pragma unroll
    for (int b = 0; b < kEngramHeadDim / 32; ++b) {
      const uint32_t e = static_cast<uint32_t>(w0_u8[b * 33]);
      const uint32_t d_bits = (e == 0u) ? 0x00400000u : (e == 255u ? 0x7fc00000u : (e << 23));
      const float d = sycl::bit_cast<float>(d_bits);
      esimd::simd<uint8_t, 32> qs;
      if (b < 7) {
        qs = w0_u8.template select<32, 1>(b * 33 + 1).read();
      } else {
        qs.template select<16, 1>(0) = w0_u8.template select<16, 1>(232).read();
        qs.template select<8, 1>(16) = w0_u8.template select<8, 1>(248).read();
        qs.template select<8, 1>(24) = w1_u8.read();
      }
      const esimd::simd<uint32_t, 32> q32 = qs;
      const esimd::simd<uint32_t, 32> sgn = (q32 & 0x80u) << 24;
      const esimd::simd<uint32_t, 32> exp = (q32 >> 3) & 0xFu;
      const esimd::simd<uint32_t, 32> man = q32 & 0x7u;
      esimd::simd<uint32_t, 32> bits = sgn | ((exp + 120u) << 23) | (man << 20);
      esimd::simd<float, 32> sub_f = esimd::simd<float, 32>(man) * 0x1p-9f;
      const esimd::simd<uint32_t, 32> sub_bits = sgn | sub_f.template bit_cast_view<uint32_t>().read();
      const esimd::simd<uint32_t, 32> nan_bits = sgn | 0x7fc00000u;
      bits.merge(sub_bits, exp == 0u);
      bits.merge(nan_bits, (q32 & 0x7Fu) == 0x7Fu);
      const esimd::simd<float, 32> vf = bits.template bit_cast_view<float>().read() * d;
      esimd::block_store<bf16, 32>(dst + b * 32, esimd::simd<bf16, 32>(vf));
    }
  });
}

void engram_decode_raw_esimd(sycl::queue &q, EngramFormat fmt, int rows, const uint8_t *raw, bf16 *out) {
  switch (fmt) {
    case EngramFormat::iq4_nl: engram_decode_iq4nl_esimd(q, rows, raw, out); return;
    case EngramFormat::q6_k: engram_decode_q6k_esimd(q, rows, raw, out); return;
    case EngramFormat::q8_0: engram_decode_q8_0_esimd(q, rows, raw, out); return;
    case EngramFormat::mxfp8: engram_decode_mxfp8_esimd(q, rows, raw, out); return;
  }
  throw std::invalid_argument("engram_decode_raw_esimd: unsupported Engram format");
}

template <int WG, int MAX_CH>
void engram_gate_batch_esimd(sycl::queue &q, int rows, int S, int H, int C, int KV, float eps, float inv_sqrt_h,
                             const float *kv, const float *gate, bf16 *res) {
  const int nchunks = H / (WG * kEngChunk);
  q.submit([&](sycl::handler &h) {
    h.parallel_for<DsPfEngramGateEsimdK<WG, MAX_CH>>(
        sycl::nd_range<1>(static_cast<size_t>(rows) * S * WG, WG), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
          esimd::slm_init<WG * 4 * sizeof(float)>();
          const int g = static_cast<int>(it.get_group(0));
          const int row = g / S, st = g % S;
          const int lid = static_cast<int>(it.get_local_id(0));
          const float *krow = kv + static_cast<size_t>(row) * KV + static_cast<size_t>(st) * H;
          const float *vrow = kv + static_cast<size_t>(row) * KV + C;
          const float *grow = gate + static_cast<size_t>(st) * H;
          bf16 *xrow = res + static_cast<size_t>(row) * C + static_cast<size_t>(st) * H;

          esimd::simd<float, kEngChunk> xx[MAX_CH];
          esimd::simd<float, kEngChunk> sk_v(0.f), sx_v(0.f), sd_v(0.f);
          for (int c = 0; c < nchunks; ++c) {
            const int off = (c * WG + lid) * kEngChunk;
            const esimd::simd<float, kEngChunk> kk = esimd::block_load<float, kEngChunk>(krow + off);
            const esimd::simd<float, kEngChunk> xv = esimd::block_load<bf16, kEngChunk>(xrow + off);
            const esimd::simd<float, kEngChunk> gg = esimd::block_load<float, kEngChunk>(grow + off);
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
            const int off = (c * WG + lid) * kEngChunk;
            const esimd::simd<float, kEngChunk> vv = esimd::block_load<float, kEngChunk>(vrow + off);
            esimd::block_store<bf16, kEngChunk>(xrow + off, esimd::simd<bf16, kEngChunk>(xx[c] + vv * gt));
          }
        });
  });
}

void engram_gate_batch(sycl::queue &q, const k::EngramShape &s, int rows, const float *kv, const float *gate, bf16 *res) {
  const int S = s.streams, H = s.hidden, C = s.width(), KV = s.kv_n();
  const float eps = s.eps, inv_sqrt_h = 1.f / std::sqrt(static_cast<float>(H));
  if (H <= kEngMaxCh16 * 16 * kEngChunk && (H % (16 * kEngChunk)) == 0) {
    engram_gate_batch_esimd<16, kEngMaxCh16>(q, rows, S, H, C, KV, eps, inv_sqrt_h, kv, gate, res);
    return;
  }
  constexpr int kWg = 256;
  q.parallel_for<DsPfEngramGateSimtK>(sycl::nd_range<1>(static_cast<size_t>(rows) * S * kWg, kWg), [=](sycl::nd_item<1> it) {
    const int g = static_cast<int>(it.get_group(0)), row = g / S, st = g % S, lid = static_cast<int>(it.get_local_id(0));
    const float *krow = kv + static_cast<size_t>(row) * KV + static_cast<size_t>(st) * H;
    const float *vrow = kv + static_cast<size_t>(row) * KV + C;
    const float *grow = gate + static_cast<size_t>(st) * H;
    bf16 *xrow = res + static_cast<size_t>(row) * C + static_cast<size_t>(st) * H;
    float sk = 0.f, sx = 0.f, sd = 0.f;
    for (int i = lid; i < H; i += kWg) {
      const float kk = krow[i], xv = static_cast<float>(xrow[i]);
      sk += kk * kk;
      sx += xv * xv;
      sd += xv * kk * grow[i];
    }
    sk = sycl::reduce_over_group(it.get_group(), sk, sycl::plus<float>());
    sx = sycl::reduce_over_group(it.get_group(), sx, sycl::plus<float>());
    sd = sycl::reduce_over_group(it.get_group(), sd, sycl::plus<float>());
    const float rk = sycl::rsqrt(sk / static_cast<float>(H) + eps), rx = sycl::rsqrt(sx / static_cast<float>(H) + eps);
    const float dot = sd * (rx * rk) * inv_sqrt_h;
    const float mag = sycl::sqrt(sycl::fmax(sycl::fabs(dot), 1e-6f));
    const float gt = 1.f / (1.f + sycl::exp(dot < 0.f ? mag : -mag));
    for (int i = lid; i < H; i += kWg) xrow[i] = bf16(static_cast<float>(xrow[i]) + vrow[i] * gt);
  });
}

// ---- Batched 1,024-row CSA prefill kernels (matching csa.cpp / csa_index.cpp / csa_proj.cpp semantics) ---------------
constexpr int kCsaL = k::kCsaLat;           // 512
constexpr int kCsaG = k::kCsaHeadGroup;     // 8
constexpr int kCsaID = k::kCsaIdxDim;       // 128
constexpr int kCsaIH = k::kCsaIdxHeads;     // 32
constexpr int kCsaBS = k::kCsaBlock;        // 8
constexpr int kCsaRot0 = kCsaL - k::kCsaRot;
constexpr int kCsaPrepWg = 128;
constexpr int kCsaStoreWg = 512;
constexpr int kCsaSelWg = 1024;
constexpr int kCsaDirectMax = 16384;
constexpr float kCsaAttnScale = 0.044194173824159216f;  // 1 / sqrt(512)

class DsPfCsaPrepK;
class DsPfCsaWinCommitK;
class DsPfCsaStoreK;
class DsPfCsaPrefixSelK;
class DsPfCsaScoreMtK;
class DsPfCsaSelectK;
class DsPfCsaUnionMergeK;
template <int RB>
class DsPfCsaAttnOnlineK;
class DsPfCsaWoaBatchK;
class DsPfCsaWoaA8K;

inline int csa_phys_row(const int32_t *pages, int row) { return pages[row / k::kCsaPage] * k::kCsaPage + row % k::kCsaPage; }
inline uint64_t csa_orand(uint32_t k) { return (static_cast<uint64_t>(k) << 32) | static_cast<uint64_t>(~k); }

void csa_prep_batch(sycl::queue &q, const k::CsaShape &s, int rows, int pos_base, const k::CsaWeights &w,
                    const float *ya, bf16 *qr, bf16 *win_batch) {
  const int QR = s.q_rank, a_n = QR + kCsaL;
  const float eps = s.eps;
  const float *qn = w.q_norm, *kvn = w.kv_norm, *rope = w.rope;
  q.parallel_for<DsPfCsaPrepK>(sycl::nd_range<2>({static_cast<size_t>(rows), 2 * kCsaPrepWg}, {1, kCsaPrepWg}),
                               [=](sycl::nd_item<2> it) {
    const int r = static_cast<int>(it.get_group(0)), u = static_cast<int>(it.get_group(1)), i = static_cast<int>(it.get_local_id(1));
    const auto g = it.get_group();
    const float *y = ya + static_cast<size_t>(r) * a_n;
    if (u == 0) {
      const int per = QR / kCsaPrepWg;
      float ss = 0.f;
      for (int j = 0; j < per; ++j) {
        const float v = y[i + j * kCsaPrepWg];
        ss += v * v;
      }
      ss = sycl::reduce_over_group(g, ss, sycl::plus<float>());
      const float inv = sycl::rsqrt(ss / QR + eps);
      for (int j = 0; j < per; ++j) {
        const int d = i + j * kCsaPrepWg;
        qr[static_cast<size_t>(r) * QR + d] = bf16(y[d] * inv * qn[d]);
      }
      return;
    }
    const int p = pos_base + r;
    float v[4], ss = 0.f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      v[j] = y[QR + 4 * i + j];
      ss += v[j] * v[j];
    }
    ss = sycl::reduce_over_group(g, ss, sycl::plus<float>());
    const float inv = sycl::rsqrt(ss / kCsaL + eps);
#pragma unroll
    for (int j = 0; j < 4; ++j) v[j] = v[j] * inv * kvn[4 * i + j];
    if (4 * i >= kCsaRot0) {
      const float *cs = rope + static_cast<size_t>(p) * k::kCsaRot;
      const int m = (4 * i - kCsaRot0) / 2;
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        const float c = cs[m + j], sn = cs[k::kCsaRot / 2 + m + j], x0 = v[2 * j], x1 = v[2 * j + 1];
        v[2 * j] = x0 * c - x1 * sn;
        v[2 * j + 1] = x0 * sn + x1 * c;
      }
    }
    bf16 *dst = win_batch + static_cast<size_t>(r) * kCsaL + 4 * i;
#pragma unroll
    for (int j = 0; j < 4; ++j) dst[j] = bf16(v[j]);
  });
}

void csa_win_commit(sycl::queue &q, int rows, int pos_base, int slot, int ring_rows, const bf16 *win_batch, bf16 *win_ring) {
  const int rr = ring_rows > 0 ? ring_rows : k::kCsaRing;
  const int keep = std::min(rows, rr);
  const int r0 = rows - keep;
  q.parallel_for<DsPfCsaWinCommitK>(sycl::nd_range<2>({static_cast<size_t>(keep), kCsaPrepWg}, {1, kCsaPrepWg}),
                                    [=](sycl::nd_item<2> it) {
    const int kr = static_cast<int>(it.get_group(0)), i = static_cast<int>(it.get_local_id(1));
    const int r = r0 + kr;
    const int p = pos_base + r;
    const bf16 *src = win_batch + static_cast<size_t>(r) * kCsaL + 4 * i;
    bf16 *dst = win_ring + (static_cast<size_t>(slot) * rr + p % rr) * kCsaL + 4 * i;
#pragma unroll
    for (int j = 0; j < 4; ++j) dst[j] = src[j];
  });
}

void csa_store_batch(sycl::queue &q, const k::CsaShape &s, int ratio, int rows, int pos_base, int slot,
                     const k::CsaIndexWeights &w, const k::CsaKv &kv, const float *yx) {
  const float *cn = w.c_norm, *ikn = w.ik_norm, *rope = w.rope;
  const uint32_t *wik = reinterpret_cast<const uint32_t *>(w.ik);
  bf16 *lat = kv.lat, *ikc = kv.ik;
  float *open = kv.open;
  const int32_t *pages = kv.pages + static_cast<size_t>(slot) * kv.slot_pages;
  const int xn = w.x.n, xg = ratio == 2 ? kCsaL : -1;
  const float eps = s.eps;
  q.submit([&](sycl::handler &h) {
    sycl::local_accessor<float, 1> cs(sycl::range<1>(kCsaL), h);
    sycl::local_accessor<float, 1> kr(sycl::range<1>(kCsaID), h);
    sycl::local_accessor<float, 1> ks(sycl::range<1>(kCsaID), h);
    h.parallel_for<DsPfCsaStoreK>(sycl::nd_range<1>(static_cast<size_t>(rows) * kCsaStoreWg, kCsaStoreWg),
                                  [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
      const int r = static_cast<int>(it.get_group(0)), i = static_cast<int>(it.get_local_id(0));
      const auto g = it.get_group();
      const auto sg = it.get_sub_group();
      const int p = pos_base + r;
      const float *y = yx + static_cast<size_t>(r) * xn;
      // Only a trailing unmatched even token needs the open ring for the next chunk/step.
      // All earlier even tokens in this batch are closed directly by row r + 1 from yx.
      if (ratio == 2 && p % 2 == 0 && r == rows - 1) {
        float *o = open + (static_cast<size_t>(slot) * k::kCsaOpen + (p / 2) % k::kCsaOpen) * (2 * kCsaL);
        o[i] = y[i];
        o[kCsaL + i] = y[xg + i];
      }
      if ((p + 1) % ratio) return;
      float a;
      if (ratio == 1) {
        a = y[i];
      } else {
        float v0, g0;
        if (r >= 1) {
          const float *y0 = y - xn;
          v0 = y0[i];
          g0 = y0[xg + i];
        } else {
          const float *o = open + (static_cast<size_t>(slot) * k::kCsaOpen + ((p - 1) / 2) % k::kCsaOpen) * (2 * kCsaL);
          v0 = o[i];
          g0 = o[kCsaL + i];
        }
        const float v1 = y[i], g1 = y[xg + i];
        const float mx = sycl::fmax(g0, g1);
        const float e0 = sycl::exp(g0 - mx), e1 = sycl::exp(g1 - mx);
        a = (e0 * v0 + e1 * v1) / (e0 + e1);
      }
      const float ss = sycl::reduce_over_group(g, a * a, sycl::plus<float>());
      cs[i] = a * sycl::rsqrt(ss / kCsaL + eps) * cn[i];
      sycl::group_barrier(g);
      const int sgi = static_cast<int>(sg.get_group_linear_id()), ln = static_cast<int>(sg.get_local_linear_id());
#pragma unroll
      for (int jj = 0; jj < kCsaID / (kCsaStoreWg / 16); ++jj) {
        const int j = sgi * (kCsaID / (kCsaStoreWg / 16)) + jj;
        const uint32_t *wr = wik + static_cast<size_t>(j) * (kCsaL / 2);
        float acc = 0.f;
#pragma unroll
        for (int t = 0; t < kCsaL / 32; ++t) {
          const int qd = ln + 16 * t;
          const uint32_t w2 = wr[qd];
          acc += sycl::bit_cast<float>(w2 << 16) * cs[2 * qd] + sycl::bit_cast<float>(w2 & 0xFFFF0000u) * cs[2 * qd + 1];
        }
        acc = sycl::reduce_over_group(sg, acc, sycl::plus<float>());
        if (ln == 0) kr[j] = acc;
      }
      sycl::group_barrier(g);
      const float kv0 = i < kCsaID ? kr[i] : 0.f;
      const float kss = sycl::reduce_over_group(g, kv0 * kv0, sycl::plus<float>());
      if (i < kCsaID) ks[i] = kv0 * sycl::rsqrt(kss / kCsaID + eps) * ikn[i];
      sycl::group_barrier(g);
      const int b = p / ratio;
      const float *cr = rope + static_cast<size_t>(b * ratio) * k::kCsaRot;
      const size_t pr = static_cast<size_t>(csa_phys_row(pages, b));
      auto roped = [&](const float *v, int d, int r0) {
        if (d < r0) return v[d];
        const int m = (d - r0) / 2;
        const float x0 = v[d & ~1], x1 = v[d | 1], c = cr[m], sn = cr[k::kCsaRot / 2 + m];
        return (d & 1) ? x0 * sn + x1 * c : x0 * c - x1 * sn;
      };
      lat[pr * kCsaL + i] = bf16(roped(&cs[0], i, kCsaL - k::kCsaRot));
      if (i < kCsaID) ikc[pr * kCsaID + i] = bf16(roped(&ks[0], i, kCsaID - k::kCsaRot));
    });
  });
}

void csa_prefix_sel(sycl::queue &q, int rows, int pos_base, int ratio, int top_k, bool cand_src, int cand_blocks,
                    int row_offset, const k::CsaSel &out) {
  int32_t *ids = out.ids + static_cast<size_t>(row_offset) * top_k;
  int32_t *nids = out.n + row_offset;
  int32_t *blk = cand_src ? out.blocks + static_cast<size_t>(row_offset) * cand_blocks : nullptr;
  int32_t *nblk = cand_src ? out.nblocks + row_offset : nullptr;
  constexpr int kWg = 256;
  q.parallel_for<DsPfCsaPrefixSelK>(sycl::nd_range<2>({static_cast<size_t>(rows), kWg}, {1, kWg}), [=](sycl::nd_item<2> it) {
    const int r = static_cast<int>(it.get_group(0)), i = static_cast<int>(it.get_local_id(1));
    const int nv = (pos_base + r + 1) / ratio;
    for (int j = i; j < nv; j += kWg) ids[static_cast<size_t>(r) * top_k + j] = j;
    if (i == 0) nids[r] = nv;
    if (blk) {
      const int nb = (nv + kCsaBS - 1) / kCsaBS;
      for (int b = i; b < nb; b += kWg) blk[static_cast<size_t>(r) * cand_blocks + b] = b;
      if (i == 0) nblk[r] = nb;
    }
  });
}

void csa_score_sub_esimd(sycl::queue &q, int ratio, int rows, int pos_base, int slot, int xn, int xw, int bound,
                         int cand_blocks, const float *yx, const float *yiq, const float *rope, const k::CsaKv &kv,
                         const k::CsaSel *cand, int cand_row_offset, const k::CsaIndexScratch &sc) {
  const bf16 *ikc = kv.ik;
  const int32_t *pages = kv.pages + static_cast<size_t>(slot) * kv.slot_pages;
  const int32_t *cblk = cand ? cand->blocks + static_cast<size_t>(cand_row_offset) * cand_blocks : nullptr;
  const int32_t *cnb = cand ? cand->nblocks + cand_row_offset : nullptr;
  uint32_t *out = sc.score;
  int32_t *cnt_out = sc.cnt;
  const int stride = sc.score_stride;
  const int nchunk = (bound + 15) / 16;

  // 4-Q/WG tiled path for full-key index layers (cblk == nullptr: L2, L8, L14, L20).
  // 8 ESIMD threads (2 key-tiles x 4 Q-rows) cooperatively load & pack 16-key ikc tiles in SLM once
  // across 4 Q rows (4x lower ikc bandwidth, 40 KiB SLM, ~64 peak GRFs / 0 spills, bit-exact vs 1-Q/WG).
  if (!cblk && rows >= 1) {
    constexpr int kQR = 4;
    constexpr int kW = 8;
    constexpr uint32_t kQRowBytes = 32u * 256u;     // 8,192 B per Q row
    constexpr uint32_t kQSlmBytes = kQR * kQRowBytes;  // 32,768 B
    constexpr uint32_t kKRawHalfBytes = 16u * 128u;    // 2,048 B (16 keys x 64 bf16)
    constexpr uint32_t kKRawBase = kQSlmBytes;         // 32,768 B
    constexpr uint32_t kKDpasHalfBytes = 4u * 512u;    // 2,048 B (4 j-slices x 128 u32)
    constexpr uint32_t kKDpasBase = kKRawBase + 2u * kKRawHalfBytes;  // 36,864 B
    constexpr uint32_t kTotalSlm = kKDpasBase + 2u * kKDpasHalfBytes; // 40,960 B
    const int qgroups = (rows + kQR - 1) / kQR;
    const long wg = static_cast<long>(qgroups) * ((nchunk + 1) / 2);
    const int MT = static_cast<int>(std::min<long>(16, std::max<long>(1, (wg + 2047) / 2048)));
    const int ngrp = (nchunk + 2 * MT - 1) / (2 * MT);
    q.parallel_for<DsPfCsaScoreMt4QK>(
        sycl::nd_range<2>({static_cast<size_t>(qgroups), static_cast<size_t>(ngrp) * kW}, {1, kW}),
        [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
          esimd::slm_init<kTotalSlm>();
          const int qg = static_cast<int>(it.get_group(0));
          const int g = static_cast<int>(it.get_group(1));
          const int t = static_cast<int>(it.get_local_id(1));
          const int k_half = t / kQR;
          const int q_idx = t % kQR;
          const int r0 = qg * kQR;
          const int q_live = rows - r0 > kQR ? kQR : (rows - r0);
          const int cnt_max = (pos_base + r0 + q_live) / ratio;
          const int r = r0 + q_idx;
          const int p = pos_base + r;
          const int cnt_q = q_idx < q_live ? (p + 1) / ratio : 0;
          if (g == 0 && k_half == 0 && q_idx < q_live) cnt_out[r] = cnt_q;
          if (cnt_max <= k::kCsaTopK || g * MT * 32 >= cnt_max) return;

          if (q_idx < q_live) {
            const float *qrow = yiq + static_cast<size_t>(r) * kCsaIH * kCsaID;
            const float *cr = rope + static_cast<size_t>(p) * k::kCsaRot;
            const uint32_t q_slm_base = static_cast<uint32_t>(q_idx) * kQRowBytes;
            const int hb_base = k_half * 2;
#pragma unroll
            for (int pi = 0; pi < 16; ++pi) {
              const int hb = hb_base + (pi / 8);
              const int kq = pi % 8;
              const int pc = hb * 8 + kq;
              const bool rot = kq >= (kCsaID - k::kCsaRot) / 16;
              esimd::simd<float, 8> rc(1.f), rs(0.f);
              if (rot) {
                const int m0 = kq * 8 - (kCsaID - k::kCsaRot) / 2;
                rc = esimd::block_load<float, 8>(cr + m0);
                rs = esimd::block_load<float, 8>(cr + k::kCsaRot / 2 + m0);
              }
              esimd::simd<bf16, 128> a;
#pragma unroll
              for (int rr = 0; rr < 8; ++rr) {
                esimd::simd<float, 16> v = esimd::block_load<float, 16>(qrow + (hb * 8 + rr) * kCsaID + kq * 16);
                if (rot) {
                  esimd::simd<float, 8> x0 = v.template select<8, 2>(0);
                  esimd::simd<float, 8> x1 = v.template select<8, 2>(1);
                  v.template select<8, 2>(0) = x0 * rc - x1 * rs;
                  v.template select<8, 2>(1) = x0 * rs + x1 * rc;
                }
                a.template select<16, 1>(rr * 16) = v;
              }
              esimd::simd<uint32_t, 64> au = a.template bit_cast_view<uint32_t>();
              esimd::slm_block_store<uint32_t, 64>(q_slm_base + static_cast<uint32_t>(pc * 256), au);
            }
          }
          esimd::barrier();

          esimd::simd<float, 32> wv(0.f);
          if (q_idx < q_live)
            wv = esimd::block_load<float, 32>(yx + static_cast<size_t>(r) * xn + xw) * k::kCsaIdxScale;
          const uint32_t q_slm_base = static_cast<uint32_t>(q_idx) * kQRowBytes;
          const uint32_t k_raw_half = kKRawBase + static_cast<uint32_t>(k_half) * kKRawHalfBytes;
          const uint32_t k_dpas_half = kKDpasBase + static_cast<uint32_t>(k_half) * kKDpasHalfBytes;

#pragma unroll 1
          for (int m = 0; m < MT; ++m) {
            const int e_base = (g * MT + m) * 32;
            if (e_base >= cnt_max) break;
            const int e0 = e_base + k_half * 16;
            uint32_t roff[4];
#pragma unroll
            for (int pp_loc = 0; pp_loc < 4; ++pp_loc) {
              int e = e0 + q_idx * 4 + pp_loc;
              e = e < cnt_max ? e : (cnt_max - 1);
              roff[pp_loc] = static_cast<uint32_t>(csa_phys_row(pages, e) * kCsaID);
            }
            esimd::simd<float, 512> c(0.f);
#pragma unroll 1
            for (int h = 0; h < 2; ++h) {
#pragma unroll
              for (int pp_loc = 0; pp_loc < 4; ++pp_loc) {
                esimd::simd<bf16, 64> kr = esimd::block_load<bf16, 64>(ikc + roff[pp_loc] + h * 64);
                esimd::simd<uint32_t, 32> kru = kr.template bit_cast_view<uint32_t>();
                esimd::slm_block_store<uint32_t, 32>(
                    k_raw_half + static_cast<uint32_t>((q_idx * 4 + pp_loc) * 128), kru);
              }
              esimd::barrier();
              {
                esimd::simd<uint32_t, 128> tmp;
                const uint32_t k_raw_j = k_raw_half + static_cast<uint32_t>(q_idx * 32);
#pragma unroll
                for (int pp = 0; pp < 16; ++pp) {
                  tmp.template select<8, 1>(pp * 8) =
                      esimd::slm_block_load<uint32_t, 8>(k_raw_j + static_cast<uint32_t>(pp * 128));
                }
                esimd::simd<uint32_t, 128> bd;
#pragma unroll
                for (int kpair = 0; kpair < 8; ++kpair) {
                  bd.template select<16, 1>(kpair * 16) = tmp.template select<16, 8>(kpair);
                }
                esimd::slm_block_store<uint32_t, 128>(k_dpas_half + static_cast<uint32_t>(q_idx * 512), bd);
              }
              esimd::barrier();
              if (q_idx < q_live && cnt_q > k::kCsaTopK && e0 < cnt_q) {
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                  const int kq = h * 4 + j;
                  esimd::simd<uint32_t, 128> bdk =
                      esimd::slm_block_load<uint32_t, 128>(k_dpas_half + static_cast<uint32_t>(j * 512));
                  const esimd::simd<bf16, 256> bk = bdk.template bit_cast_view<bf16>();
#pragma unroll
                  for (int hb = 0; hb < 4; ++hb) {
                    esimd::simd<uint32_t, 64> au =
                        esimd::slm_block_load<uint32_t, 64>(q_slm_base + static_cast<uint32_t>((hb * 8 + kq) * 256));
                    const esimd::simd<bf16, 128> aq = au.template bit_cast_view<bf16>();
                    esimd::simd<float, 128> cc = c.template select<128, 1>(hb * 128);
                    cc = xmx::dpas<8, 8, float, float, bf16, bf16>(cc, bk, aq);
                    c.template select<128, 1>(hb * 128) = cc;
                  }
                }
              }
              esimd::barrier();
            }
            if (q_idx < q_live && cnt_q > k::kCsaTopK && e0 < cnt_q) {
              esimd::simd<float, 16> acc(0.f);
#pragma unroll
              for (int hb = 0; hb < 4; ++hb) {
                esimd::simd<float, 128> cc = c.template select<128, 1>(hb * 128);
#pragma unroll
                for (int rr = 0; rr < 8; ++rr) {
                  esimd::simd<float, 16> v = cc.template select<16, 1>(rr * 16);
                  v.merge(esimd::simd<float, 16>(0.f), v < 0.f);
                  acc += v * static_cast<float>(wv[hb * 8 + rr]);
                }
              }
              const esimd::simd<uint32_t, 16> bits = acc.template bit_cast_view<uint32_t>();
              esimd::simd<uint32_t, 16> key = bits | 0x80000000u;
              key.merge(~bits, (bits & 0x80000000u) != 0u);
              const esimd::simd<uint32_t, 16> idx(0u, 1u);
              uint32_t *dst = out + static_cast<size_t>(r) * stride + e0;
              if (e0 + 16 <= cnt_q) esimd::block_store<uint32_t, 16>(dst, key);
              else esimd::scatter<uint32_t, 16>(dst, idx * 4u, key, idx < static_cast<uint32_t>(cnt_q - e0));
            }
          }
        });
    return;
  }

  constexpr int W = 8;
  constexpr int PPT = 32 / W;
  const long wg = static_cast<long>(rows) * nchunk;
  const int MT = static_cast<int>(std::min<long>(16, std::max<long>(1, (wg + 2047) / 2048)));
  const int ngrp = (nchunk + W * MT - 1) / (W * MT);
  q.parallel_for<DsPfCsaScoreMtK>(sycl::nd_range<2>({static_cast<size_t>(rows), static_cast<size_t>(ngrp) * W}, {1, W}),
                                  [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
    esimd::slm_init<32 * 256>();
    const int r = static_cast<int>(it.get_global_id(0)), g = static_cast<int>(it.get_group(1)), t = static_cast<int>(it.get_local_id(1));
    const int p = pos_base + r, nv = (p + 1) / ratio;
    const int32_t *bl = cblk ? cblk + static_cast<size_t>(r) * cand_blocks : nullptr;
    int cnt = nv;
    if (bl) {
      const int nb = cnb[r];
      cnt = nb ? kCsaBS * (nb - 1) + nv - kCsaBS * bl[nb - 1] : 0;
    }
    if (g == 0 && t == 0) cnt_out[r] = cnt;
    if (cnt <= k::kCsaTopK || g * W * MT * 16 >= cnt) return;
    const float *qrow = yiq + static_cast<size_t>(r) * kCsaIH * kCsaID;
    const float *cr = rope + static_cast<size_t>(p) * k::kCsaRot;
#pragma unroll
    for (int pi = 0; pi < PPT; ++pi) {
      const int pc = t * PPT + pi, hb = pc / 8, kq = pc % 8;
      const bool rot = kq >= (kCsaID - k::kCsaRot) / 16;
      esimd::simd<float, 8> rc(1.f), rs(0.f);
      if (rot) {
        const int m0 = kq * 8 - (kCsaID - k::kCsaRot) / 2;
        rc = esimd::block_load<float, 8>(cr + m0);
        rs = esimd::block_load<float, 8>(cr + k::kCsaRot / 2 + m0);
      }
      esimd::simd<bf16, 128> a;
#pragma unroll
      for (int rr = 0; rr < 8; ++rr) {
        esimd::simd<float, 16> v = esimd::block_load<float, 16>(qrow + (hb * 8 + rr) * kCsaID + kq * 16);
        if (rot) {
          const esimd::simd<float, 8> x0 = v.template select<8, 2>(0), x1 = v.template select<8, 2>(1);
          v.template select<8, 2>(0) = x0 * rc - x1 * rs;
          v.template select<8, 2>(1) = x0 * rs + x1 * rc;
        }
        a.template select<16, 1>(rr * 16) = v;
      }
      esimd::simd<uint32_t, 64> au = a.template bit_cast_view<uint32_t>();
      esimd::slm_block_store<uint32_t, 64>(static_cast<uint32_t>(pc * 256), au);
    }
    esimd::barrier();
    const esimd::simd<float, 32> wv = esimd::block_load<float, 32>(yx + static_cast<size_t>(r) * xn + xw) * k::kCsaIdxScale;
#pragma unroll 1
    for (int m = 0; m < MT; ++m) {
      const int e0 = ((g * MT + m) * W + t) * 16;
      if (e0 >= cnt) break;
      uint32_t roff[16];
#pragma unroll
      for (int pp = 0; pp < 16; ++pp) {
        int e = e0 + pp;
        e = e < cnt ? e : cnt - 1;
        const int row = bl ? bl[e / kCsaBS] * kCsaBS + e % kCsaBS : e;
        roff[pp] = static_cast<uint32_t>(csa_phys_row(pages, row) * kCsaID);
      }
      esimd::simd<float, 512> c(0.f);
#pragma unroll 1
      for (int h = 0; h < 2; ++h) {
        esimd::simd<bf16, 1024> kt;
#pragma unroll
        for (int pp = 0; pp < 16; ++pp) kt.template select<64, 1>(pp * 64) = esimd::block_load<bf16, 64>(ikc + roff[pp] + h * 64);
        esimd::simd<uint32_t, 512> kd = kt.template bit_cast_view<uint32_t>();
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const int kq = h * 4 + j;
          esimd::simd<uint32_t, 128> bd;
#pragma unroll
          for (int pp = 0; pp < 8; ++pp) bd.template select<16, 1>(pp * 16) = kd.template select<16, 32>(j * 8 + pp);
          const esimd::simd<bf16, 256> bk = bd.template bit_cast_view<bf16>();
#pragma unroll
          for (int hb = 0; hb < 4; ++hb) {
            esimd::simd<uint32_t, 64> au = esimd::slm_block_load<uint32_t, 64>(static_cast<uint32_t>((hb * 8 + kq) * 256));
            const esimd::simd<bf16, 128> a = au.template bit_cast_view<bf16>();
            esimd::simd<float, 128> cc = c.template select<128, 1>(hb * 128);
            cc = xmx::dpas<8, 8, float, float, bf16, bf16>(cc, bk, a);
            c.template select<128, 1>(hb * 128) = cc;
          }
        }
      }
      esimd::simd<float, 16> acc(0.f);
#pragma unroll
      for (int hb = 0; hb < 4; ++hb) {
        esimd::simd<float, 128> cc = c.template select<128, 1>(hb * 128);
#pragma unroll
        for (int rr = 0; rr < 8; ++rr) {
          esimd::simd<float, 16> v = cc.template select<16, 1>(rr * 16);
          v.merge(esimd::simd<float, 16>(0.f), v < 0.f);
          acc += v * static_cast<float>(wv[hb * 8 + rr]);
        }
      }
      const esimd::simd<uint32_t, 16> bits = acc.template bit_cast_view<uint32_t>();
      esimd::simd<uint32_t, 16> key = bits | 0x80000000u;
      key.merge(~bits, (bits & 0x80000000u) != 0u);
      const esimd::simd<uint32_t, 16> idx(0u, 1u);
      uint32_t *dst = out + static_cast<size_t>(r) * stride + e0;
      if (e0 + 16 <= cnt) esimd::block_store<uint32_t, 16>(dst, key);
      else esimd::scatter<uint32_t, 16>(dst, idx * 4u, key, idx < static_cast<uint32_t>(cnt - e0));
    }
  });
}

template <int L, class Key, class Id>
void csa_topk_f(sycl::nd_item<1> it, uint32_t *H3, int N, uint64_t v, Key key, Id id, int K, int32_t *out, int32_t *out_n) {
  const auto grp = it.get_group();
  const auto sg = it.get_sub_group();
  const int li = static_cast<int>(it.get_local_id(0));
  const bool all = N <= K;
  uint32_t T = 0;
  int need = 0;
  if (!all) {
    v = sycl::reduce_over_group(grp, v, sycl::bit_or<uint64_t>());
    const uint32_t kor = static_cast<uint32_t>(v >> 32), kand = ~static_cast<uint32_t>(v);
    const uint32_t diff = kor ^ kand;
    need = K;
    for (int i = li; i < 512; i += L) H3[i] = 0;
    sycl::group_barrier(grp);
    if (diff == 0) {
      T = kor;
    } else {
      int left = 32 - sycl::clz(diff);
      uint32_t prefix = left == 32 ? 0u : (kor >> left) << left;
      const int SG = static_cast<int>(sg.get_local_linear_range()), ln = static_cast<int>(sg.get_local_linear_id());
      bool stop = false;
      for (int p = 0; left > 0; ++p) {
        const int wdt = left < 8 ? left : 8, shift = left - wdt;
        const uint32_t dmask = (1u << wdt) - 1u;
        const uint32_t himask = left == 32 ? 0u : ~((1u << left) - 1u);
        uint32_t *H = H3 + (p % 3) * 256;
        using slm_add = sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::work_group, sycl::access::address_space::local_space>;
        for (int b0 = 0; b0 < N; b0 += L) {
          const int i = b0 + li;
          int d = -1;
          if (i < N) {
            const uint32_t k = key(i);
            if ((k & himask) == prefix) d = static_cast<int>((k >> shift) & dmask);
          }
#pragma unroll
          for (int rr = 0; rr < 2; ++rr) {
            const int ld = sycl::reduce_over_group(sg, d, sycl::maximum<int>());
            if (ld < 0) break;
            const bool mine = d == ld;
            const int c = sycl::reduce_over_group(sg, mine ? 1 : 0, sycl::plus<int>());
            if (ln == 0) slm_add(H[ld]).fetch_add(static_cast<uint32_t>(c));
            if (mine) d = -1;
          }
          if (d >= 0) slm_add(H[d]).fetch_add(1u);
        }
        sycl::group_barrier(grp);
        const int nbin = static_cast<int>(dmask) + 1;
        int base = 0, dsel = 0, csel = 0, esel = 0;
        for (int j0 = 0; j0 < nbin; j0 += SG) {
          const int dg = static_cast<int>(dmask) - (j0 + ln);
          const int h = dg >= 0 ? static_cast<int>(H[dg]) : 0;
          const int cum = base + sycl::inclusive_scan_over_group(sg, h, sycl::plus<int>());
          const int hl = sycl::reduce_over_group(sg, cum >= need && cum - h < need ? ln : SG, sycl::minimum<int>());
          if (hl < SG) {
            dsel = sycl::select_from_group(sg, dg, hl);
            csel = sycl::select_from_group(sg, cum - h, hl);
            esel = sycl::select_from_group(sg, cum == need ? 1 : 0, hl);
            break;
          }
          base = sycl::select_from_group(sg, cum, SG - 1);
        }
        uint32_t *Hc = H3 + ((p + 2) % 3) * 256;
        for (int i = li; i < 256; i += L) Hc[i] = 0;
        need -= csel;
        prefix |= static_cast<uint32_t>(dsel) << shift;
        left = shift;
        stop = esel != 0;
        if (stop) break;
      }
      if (stop && left > 0) {
        T = prefix - 1u;
        need = 0;
      } else {
        T = prefix;
      }
    }
  }
  const int per = (N + L - 1) / L, i0 = std::min(N, li * per), i1 = std::min(N, i0 + per);
  int ceq = 0, cgt = 0;
  for (int i = i0; i < i1; ++i) {
    if (all) {
      ++cgt;
      continue;
    }
    const uint32_t k = key(i);
    cgt += k > T;
    ceq += k == T;
  }
  const uint32_t packed =
      sycl::exclusive_scan_over_group(grp, (static_cast<uint32_t>(ceq) << 16) | static_cast<uint32_t>(cgt), sycl::plus<uint32_t>());
  const int eq_before = static_cast<int>(packed >> 16), gt_before = static_cast<int>(packed & 0xFFFFu);
  int o = gt_before + (eq_before < need ? eq_before : need);
  {
    int e = eq_before;
    for (int i = i0; i < i1; ++i) {
      bool take = all;
      if (!all) {
        const uint32_t k = key(i);
        take = k > T || (k == T && e++ < need);
      }
      if (take) out[o++] = id(i);
    }
  }
  if (li == 0) *out_n = all ? N : K;
}

void csa_select_sub(sycl::queue &q, int ratio, int rows, int pos_base, bool do_rows, bool do_blocks, int cand_blocks,
                    int row_offset, const k::CsaSel &out, const k::CsaSel *cand, const k::CsaIndexScratch &sc) {
  constexpr int L = kCsaSelWg;
  const uint32_t *keys0 = sc.score;
  const int32_t *cblk = cand ? cand->blocks + static_cast<size_t>(row_offset) * cand_blocks : nullptr;
  const int32_t *cnb = cand ? cand->nblocks + row_offset : nullptr;
  int32_t *ids = out.ids + static_cast<size_t>(row_offset) * k::kCsaTopK;
  int32_t *nids = out.n + row_offset;
  int32_t *blk = do_blocks ? out.blocks + static_cast<size_t>(row_offset) * cand_blocks : nullptr;
  int32_t *nblk = do_blocks ? out.nblocks + row_offset : nullptr;
  const int stride = sc.score_stride, KB = cand_blocks;
  const int jobs = (do_rows ? 1 : 0) + (do_blocks ? 1 : 0);
  const size_t lm = q.get_device().get_info<sycl::info::device::local_mem_size>();
  const int slm_keys = static_cast<int>(std::max(0L, std::min(16384L, (static_cast<long>(lm) - 8192) / 4)));
  q.submit([&](sycl::handler &h) {
    sycl::local_accessor<uint32_t, 1> hist(sycl::range<1>(768), h);
    sycl::local_accessor<uint32_t, 1> sk(sycl::range<1>(std::max(1, slm_keys)), h);
    h.parallel_for<DsPfCsaSelectK>(sycl::nd_range<1>(static_cast<size_t>(rows) * jobs * L, L), [=](sycl::nd_item<1> it) {
      const int g = static_cast<int>(it.get_group(0)), r = g / jobs, job = g % jobs, li = static_cast<int>(it.get_local_id(0));
      const bool rows_job = do_rows && job == 0;
      const int nv = (pos_base + r + 1) / ratio;
      const uint32_t *keys = keys0 + static_cast<size_t>(r) * stride;
      if (rows_job) {
        const int32_t *bl = cblk ? cblk + static_cast<size_t>(r) * KB : nullptr;
        int cnt = nv;
        if (bl) {
          const int nb = cnb[r];
          cnt = nb ? kCsaBS * (nb - 1) + nv - kCsaBS * bl[nb - 1] : 0;
        }
        const bool big = cnt > k::kCsaTopK, in_slm = big && cnt <= slm_keys;
        auto rkey = [&](int i) { return in_slm ? static_cast<uint32_t>(sk[i]) : big ? keys[i] : 0u; };
        auto rid = [&](int i) { return bl ? bl[i / kCsaBS] * kCsaBS + i % kCsaBS : i; };
        uint64_t v = 0;
        if (big)
          for (int i = li; i < cnt; i += L) {
            const uint32_t kv = keys[i];
            if (in_slm) sk[i] = kv;
            v |= csa_orand(kv);
          }
        csa_topk_f<L>(it, &hist[0], cnt, v, rkey, rid, k::kCsaTopK, ids + static_cast<size_t>(r) * k::kCsaTopK, nids + r);
      } else {
        const int nb = (nv + kCsaBS - 1) / kCsaBS;
        const bool big = nb > KB;
        auto bkey = [&](int b) {
          if (!big) return 0u;
          if (b == nb - 1) return 0xFFFFFFFFu;
          uint32_t kv = keys[b * kCsaBS];
#pragma unroll
          for (int j = 1; j < kCsaBS; ++j) kv = sycl::max(kv, keys[b * kCsaBS + j]);
          return kv;
        };
        const bool in_slm = big && nb <= slm_keys;
        auto skey = [&](int b) { return in_slm ? static_cast<uint32_t>(sk[b]) : bkey(b); };
        uint64_t v = 0;
        if (big)
          for (int b = li; b < nb; b += L) {
            const uint32_t kv = bkey(b);
            if (in_slm) sk[b] = kv;
            v |= csa_orand(kv);
          }
        csa_topk_f<L>(it, &hist[0], nb, v, skey, [](int b) { return b; }, KB, blk + static_cast<size_t>(r) * KB, nblk + r);
      }
    });
  });
}

// Parallel 64-thread ESIMD 4-way sorted top-512 union + 4-bit row-mask builder.
// Each WG merges 4 strictly-increasing top-512 lists using bijective binary-search multi-set ranking and
// 64-thread double-buffered Hillis-Steele compaction (24.56 KiB SLM, ~20 GRFs, 0 spills, bit-exact sorted IDs).
void csa_union_merge_esimd(sycl::queue &q, int top_k, int qg_start, int qg_count, int total_rows,
                           const k::CsaSel &sel, int32_t *out_ids, uint8_t *out_masks, int32_t *out_counts) {
  if (qg_count <= 0) return;
  constexpr int kWg = 64;
  constexpr int kQR = 4;
  constexpr int kMaxK = 512;
  constexpr int kMaxU = kQR * kMaxK;       // 2,048
  constexpr int kListsOff = 0;             // 4 x 512 int32s (8,192 B)
  constexpr int kMidOff = 2048;            // 2,048 int32s (8,192 B)
  constexpr int kMmaskOff = 4096;          // 2,048 uint32s (8,192 B)
  constexpr int kLenOff = 6144;            // 4 int32s (16 B)
  constexpr int kScan0Off = 6160;          // 64 int32s (256 B)
  constexpr int kScan1Off = 6224;          // 64 int32s (256 B)
  constexpr int kSlmBytes = (kScan1Off + kWg) * 4;  // 25,152 B (24.56 KiB <= 64 KiB)
  static_assert(kSlmBytes <= 65536, "csa_union_merge SLM exceeds 64 KiB");

  const int32_t *ids = sel.ids;
  const int32_t *nsel = sel.n;
  const int max_k = top_k < kMaxK ? top_k : kMaxK;
  q.parallel_for<DsPfCsaUnionMergeK>(
      sycl::nd_range<2>({static_cast<size_t>(qg_count), static_cast<size_t>(kWg)}, {1, static_cast<size_t>(kWg)}),
      [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
        esimd::slm_init<kSlmBytes>();
        const int qg = qg_start + static_cast<int>(it.get_group(0));
        const int lid = static_cast<int>(it.get_local_id(1));
        const int r0 = qg * kQR;
        const int q_live = total_rows - r0 < kQR ? total_rows - r0 : kQR;
        auto so = [](int f) SYCL_ESIMD_FUNCTION { return static_cast<uint32_t>(f * 4); };

        if (lid < kQR) {
          int lq = lid < q_live ? nsel[r0 + lid] : 0;
          if (lq < 0) lq = 0;
          if (lq > max_k) lq = max_k;
          esimd::slm_scalar_store<int32_t>(so(kLenOff + lid), lq);
        }
        esimd::barrier();

        int len[kQR], base[kQR];
        int tot = 0;
#pragma unroll
        for (int q = 0; q < kQR; ++q) {
          len[q] = esimd::slm_scalar_load<int32_t>(so(kLenOff + q));
          base[q] = tot;
          tot += len[q];
        }
        if (tot <= 0) {
          if (lid == 0) out_counts[qg] = 0;
          return;
        }

        // Cooperative coalesced load of up to 4 sorted lists into SLM (64 threads x 8 ints = 512 ints/list).
#pragma unroll
        for (int q = 0; q < kQR; ++q) {
          const int lq = len[q];
          const int j0 = lid * 8;
          if (j0 + 8 <= lq) {
            const esimd::simd<int32_t, 8> v = esimd::block_load<int32_t, 8>(ids + static_cast<size_t>(r0 + q) * top_k + j0);
            esimd::slm_block_store<int32_t, 8>(so(kListsOff + q * kMaxK + j0), v);
          } else if (j0 < lq) {
            for (int j = j0; j < lq; ++j)
              esimd::slm_scalar_store<int32_t>(so(kListsOff + q * kMaxK + j), ids[static_cast<size_t>(r0 + q) * top_k + j]);
          }
        }
        esimd::barrier();

        // Parallel bijective rank in total order (val, list_idx): every element writes a unique slot in [0, tot). A thread
        // ranks elements 32 lid .. 32 lid + 31 together: at most 10 SIMD32 halvings per other list of <= 512 ids.
        constexpr int kLanes = kMaxU / kWg;  // 32
        const int s0 = lid * kLanes;
        const esimd::simd<int32_t, kLanes> lane(0, 1);
        const esimd::simd_mask<kLanes> live = lane < tot - s0;
        if (s0 < tot) {
          const esimd::simd<int32_t, kLanes> idx = lane + s0;
          esimd::simd<int32_t, kLanes> lq(0), lb0(0);
#pragma unroll
          for (int r = 1; r < kQR; ++r) {
            const esimd::simd_mask<kLanes> in = idx >= base[r];
            lq.merge(esimd::simd<int32_t, kLanes>(r), in);
            lb0.merge(esimd::simd<int32_t, kLanes>(base[r]), in);
          }
          const esimd::simd<int32_t, kLanes> j = idx - lb0;
          const esimd::simd<uint32_t, kLanes> xo = (lq * kMaxK + j + kListsOff) * 4;
          const esimd::simd<int32_t, kLanes> x = esimd::slm_gather<int32_t, kLanes>(xo, live);
          esimd::simd<int32_t, kLanes> mpos = j;
          esimd::simd<uint32_t, kLanes> mask = esimd::simd<uint32_t, kLanes>(1u) << esimd::simd<uint32_t, kLanes>(lq);
          esimd::simd<uint32_t, kLanes> dup(0u);
#pragma unroll
          for (int r = 0; r < kQR; ++r) {
            if (len[r] == 0) continue;
            const esimd::simd_mask<kLanes> act = live & (lq != r);
            esimd::simd<int32_t, kLanes> lo(0), hi(len[r]);
#pragma unroll 1
            for (int step = 0; step < 10; ++step) {
              const esimd::simd_mask<kLanes> go = act & (lo < hi);
              if (!go.any()) break;
              const esimd::simd<int32_t, kLanes> mid = (lo + hi) >> 1;
              const esimd::simd<uint32_t, kLanes> mo = (mid + (kListsOff + r * kMaxK)) * 4;
              const esimd::simd<int32_t, kLanes> v = esimd::slm_gather<int32_t, kLanes>(mo, go);
              const esimd::simd_mask<kLanes> below = go & (v < x);
              const esimd::simd_mask<kLanes> above = go & (v >= x);
              lo.merge(mid + 1, below);
              hi.merge(mid, above);
            }
            const esimd::simd_mask<kLanes> inside = act & (lo < len[r]);
            const esimd::simd<uint32_t, kLanes> eo = (lo + (kListsOff + r * kMaxK)) * 4;
            const esimd::simd<int32_t, kLanes> v = esimd::slm_gather<int32_t, kLanes>(eo, inside);
            const esimd::simd_mask<kLanes> eq = inside & (v == x);
            const esimd::simd_mask<kLanes> eq_before = eq & (lq > r);
            const esimd::simd_mask<kLanes> eq_after = eq & (lq < r);
            mpos.merge(mpos + lo, act);
            mpos.merge(mpos + 1, eq_before);
            dup.merge(esimd::simd<uint32_t, kLanes>(1u), eq_before);
            mask.merge(mask | (1u << static_cast<uint32_t>(r)), eq_after);
          }
          mask.merge(esimd::simd<uint32_t, kLanes>(0u), dup != 0u);
          const esimd::simd<uint32_t, kLanes> io = (mpos + kMidOff) * 4;
          const esimd::simd<uint32_t, kLanes> ko = (mpos + kMmaskOff) * 4;
          esimd::slm_scatter<int32_t, kLanes>(io, x, live);
          esimd::slm_scatter<uint32_t, kLanes>(ko, mask, live);
        }
        esimd::barrier();

        // Parallel 64-thread prefix sum + stream compaction into global union cache.
        esimd::simd<uint32_t, kLanes> km = esimd::slm_block_load<uint32_t, kLanes>(so(kMmaskOff + s0));
        const esimd::simd_mask<kLanes> keep = live & (km != 0u);
        esimd::simd<int32_t, kLanes> ones(0);
        ones.merge(esimd::simd<int32_t, kLanes>(1), keep);
        const int my_cnt = esimd::reduce<int32_t>(ones, std::plus<>());
        esimd::slm_scalar_store<int32_t>(so(kScan0Off + lid), my_cnt);
        esimd::barrier();

        int cur_buf = 0;
#pragma unroll
        for (int d = 1; d < kWg; d <<= 1) {
          const int src_off = cur_buf == 0 ? kScan0Off : kScan1Off;
          const int dst_off = cur_buf == 0 ? kScan1Off : kScan0Off;
          int v = esimd::slm_scalar_load<int32_t>(so(src_off + lid));
          if (lid >= d) v += esimd::slm_scalar_load<int32_t>(so(src_off + lid - d));
          esimd::slm_scalar_store<int32_t>(so(dst_off + lid), v);
          esimd::barrier();
          cur_buf ^= 1;
        }

        const int u_total = esimd::slm_scalar_load<int32_t>(so(kScan0Off + (kWg - 1)));
        int out_p = esimd::slm_scalar_load<int32_t>(so(kScan0Off + lid)) - my_cnt;
        int32_t *dst_id = out_ids + static_cast<size_t>(qg) * kMaxU;
        uint8_t *dst_m = out_masks + static_cast<size_t>(qg) * kMaxU;
        if (my_cnt > 0) {
          // Prefix sum of the kept lanes, then one scatter of the ids.
          esimd::simd<int32_t, kLanes> to = ones, prev = to;
          to.template select<31, 1>(1) += prev.template select<31, 1>(0);
          prev = to;
          to.template select<30, 1>(2) += prev.template select<30, 1>(0);
          prev = to;
          to.template select<28, 1>(4) += prev.template select<28, 1>(0);
          prev = to;
          to.template select<24, 1>(8) += prev.template select<24, 1>(0);
          prev = to;
          to.template select<16, 1>(16) += prev.template select<16, 1>(0);
          const esimd::simd<uint32_t, kLanes> id_at = (to + (out_p - 1)) * 4;
          const esimd::simd<int32_t, kLanes> kid = esimd::slm_block_load<int32_t, kLanes>(so(kMidOff + s0));
          esimd::scatter<int32_t, kLanes>(dst_id, id_at, kid, keep);
#pragma unroll
          for (int l = 0; l < kLanes; ++l) {
            const uint32_t m = static_cast<uint32_t>(km[l]);
            if (m != 0u && s0 + l < tot) {
              dst_m[out_p] = static_cast<uint8_t>(m);
              ++out_p;
            }
          }
        }
        const int u_pad = (u_total + 63) & ~63;
        const int32_t last_id = esimd::slm_scalar_load<int32_t>(so(kMidOff + tot - 1));
        if (u_total + lid < u_pad) {
          dst_id[u_total + lid] = last_id;
          dst_m[u_total + lid] = 0u;
        }
        if (lid == 0) out_counts[qg] = u_total;
      });
}

// Multi-row single-pass online-softmax ESIMD CSA attention:
// 64 threads/WG (4 row-slots x 16 dim-slices of 32 dims) share each 64-key KV tile across RB*4 Q rows
// (RB=1 -> 4 Q rows/WG, RB=2 -> 8 Q rows/WG), retaining KV sub-tiles in registers across QK^T and split-BF16 PV
// (RB=1 retains all 4 sub-tiles in 16 GRFs -> ~78 GRFs peak, 0 KV reload; RB=2 retains 2 sub-tiles in 8 GRFs -> ~98 GRFs peak)
// while reading precomputed cross-layer unions (or running a 64-thread parallel merge fallback with 0 serial thread-0 loops).
template <int RB>
void csa_attn_online_impl(sycl::queue &q, const k::CsaShape &s, int hq, int card, bool comp, int ratio, int rows,
                          int pos_out_base, int pos_prep_base, int slot, int ring_rows, const k::CsaWeights &w, const bf16 *win_ring,
                          const bf16 *win_batch, const k::CsaKv *kv, const k::CsaSel *sel, int sel_row_offset,
                          const float *yq, bf16 *ol, const int32_t *u_ids = nullptr, const uint8_t *u_masks = nullptr,
                          const int32_t *u_counts = nullptr, int u_max_keys = 0, int u_qg_offset = 0) {
  static_assert(RB == 1 || RB == 2, "csa_attn_online_impl supports 4 (RB=1) or 8 (RB=2) Q rows/WG");
  const int rr = ring_rows > 0 ? ring_rows : k::kCsaRing;
  constexpr int kW = 4;              // Q row-slots per WG
  constexpr int kI = 16;             // dim-slices per row-slot (each owns 32 dims = 2 x 16)
  constexpr int kWg = kW * kI;       // 64 threads/WG
  constexpr int kQR = RB * kW;       // 4 or 8 Q rows/WG
  constexpr int kTile = k::kCsaTile; // 64 keys per shared KV tile
  constexpr int kSubs = kTile / 16;  // 4 sub-tiles of 16 keys
  constexpr int kRetainSubs = (RB == 1) ? kSubs : 0;  // 16 GRFs on RB=1 (100% KV retained), 0 GRFs on RB=2 (0-spill)
  static_assert(kRetainSubs == 0 || kRetainSubs == kSubs, "kRetainSubs must be 0 or kSubs");
  // SLM offsets in 4-byte float units (<= 51,200 B = 50 KiB <= 64 KiB):
  constexpr int kTokOff = 0;         // 64 int32s (256 B)
  constexpr int kMaskOff = 64;       // 64 uint32s (256 B): bit q set iff Q row q attends to key k
  constexpr int kAlphaOff = 128;     // <= 64 floats (256 B): alpha[q*8+h], reused for invL[q*8+h]
  constexpr int kMergeCurOff = 192;  // 8 int32s (32 B)
  constexpr int kMergeEndOff = 200;  // 8 int32s (32 B)
  constexpr int kKv0Off = 256;       // 16 slices x 16 keys x 16 bf16 = 2,048 floats (8,192 B)
  constexpr int kKv1Off = 2304;      // 16 slices x 16 keys x 16 bf16 = 2,048 floats (8,192 B)
  constexpr int kSpOff = 4352;       // 4 slots x 16 slices x 8 heads x 16 keys = 8,192 floats (32,768 B)
  constexpr int kPvOff = kSpOff;     // <= 8 rows x 8 heads x 64 keys = 4,096 floats (16,384 B, strictly after kSp)
  constexpr int kIdsCacheOff = kSpOff + kW * kI * kCsaG * 16;  // RB=1: 4 x 64 int32s (1 KiB); RB=2: 0
  constexpr int kIdsCacheInts = (RB == 1) ? (kQR * kTile) : 0;
  constexpr int kSlm = (kIdsCacheOff + kIdsCacheInts) * 4;
  static_assert(kSlm <= 65536, "csa_attn_online SLM exceeds 64 KiB");
  constexpr int32_t kBatchBit = 0x40000000;

  const int hgn = hq / kCsaG, top_k = s.top_k;
  const int qgroups = (rows + kQR - 1) / kQR;
  const bf16 *lat = comp ? kv->lat : nullptr;
  const int32_t *pages = comp ? kv->pages + static_cast<size_t>(slot) * kv->slot_pages : nullptr;
  const int32_t *ids = comp ? sel->ids + static_cast<size_t>(sel_row_offset) * top_k : nullptr;
  const int32_t *nsel_p = comp ? sel->n + sel_row_offset : nullptr;
  const float *sinks = w.sinks + static_cast<size_t>(card) * hq;
  const float *rope = w.rope;
  q.parallel_for<DsPfCsaAttnOnlineK<RB>>(
      sycl::nd_range<3>({static_cast<size_t>(qgroups), static_cast<size_t>(hgn), static_cast<size_t>(kWg)},
                        {1, 1, static_cast<size_t>(kWg)}),
      [=](sycl::nd_item<3> it) SYCL_ESIMD_KERNEL {
        esimd::slm_init<kSlm>();
        const int qg = static_cast<int>(it.get_group(0));
        const int hg = static_cast<int>(it.get_group(1));
        const int lid = static_cast<int>(it.get_local_id(2));
        const int w_id = lid >> 4;
        const int i = lid & 15;
        const int r0 = qg * kQR;
        const int q_live = rows - r0 < kQR ? rows - r0 : kQR;
        const int p0 = pos_out_base + r0;
        const bool rot = i * 32 >= kCsaRot0;
        auto so = [](int f) SYCL_ESIMD_FUNCTION { return static_cast<uint32_t>(f * 4); };

        // Load & apply RoPE to RB Q rows owned by (w_id, i): d0 = i*32..i*32+15, d1 = i*32+16..i*32+31.
        esimd::simd<bf16, kCsaG * 16> qa0[RB], qa1[RB];
#pragma unroll
        for (int rb = 0; rb < RB; ++rb) {
          qa0[rb] = esimd::simd<bf16, kCsaG * 16>(bf16(0.f));
          qa1[rb] = esimd::simd<bf16, kCsaG * 16>(bf16(0.f));
          const int q = rb * kW + w_id;
          if (q < q_live) {
            const int r = r0 + q;
            const int p = pos_out_base + r;
            esimd::simd<float, 8> rc0(1.f), rs0(0.f), rc1(1.f), rs1(0.f);
            if (rot) {
              const float *cs = rope + static_cast<size_t>(p) * k::kCsaRot + (i * 32 - kCsaRot0) / 2;
              rc0 = esimd::block_load<float, 8>(cs);
              rs0 = esimd::block_load<float, 8>(cs + k::kCsaRot / 2);
              rc1 = esimd::block_load<float, 8>(cs + 8);
              rs1 = esimd::block_load<float, 8>(cs + k::kCsaRot / 2 + 8);
            }
#pragma unroll
            for (int hh = 0; hh < kCsaG; ++hh) {
              const float *qsrc = yq + (static_cast<size_t>(r) * hq + hg * kCsaG + hh) * kCsaL + i * 32;
              esimd::simd<float, 16> qv0 = esimd::block_load<float, 16>(qsrc);
              esimd::simd<float, 16> qv1 = esimd::block_load<float, 16>(qsrc + 16);
              if (rot) {
                const esimd::simd<float, 8> a0 = qv0.template select<8, 2>(0), a1 = qv0.template select<8, 2>(1);
                qv0.template select<8, 2>(0) = a0 * rc0 - a1 * rs0;
                qv0.template select<8, 2>(1) = a0 * rs0 + a1 * rc0;
                const esimd::simd<float, 8> b0 = qv1.template select<8, 2>(0), b1 = qv1.template select<8, 2>(1);
                qv1.template select<8, 2>(0) = b0 * rc1 - b1 * rs1;
                qv1.template select<8, 2>(1) = b0 * rs1 + b1 * rc1;
              }
              qa0[rb].template select<16, 1>(hh * 16) = qv0;
              qa1[rb].template select<16, 1>(hh * 16) = qv1;
            }
          }
        }

        esimd::simd<float, 128> o0[RB], o1[RB];
        float M_acc[RB], L_acc[RB];
#pragma unroll
        for (int rb = 0; rb < RB; ++rb) {
          o0[rb] = esimd::simd<float, 128>(0.f);
          o1[rb] = esimd::simd<float, 128>(0.f);
          M_acc[rb] = i < kCsaG ? sinks[hg * kCsaG + i] : 0.f;
          L_acc[rb] = 1.f;
        }

        // Unified state machine over shared 64-key KV tiles:
        //   phase 0: Zone A union sliding window [w_lo, w_hi]
        //   phase 1: Zone B compressed KV (fast prefix, cached union, or 64-thread parallel 4-way merge)
        const int w_lo = p0 + 1 - k::kCsaWin > 0 ? p0 + 1 - k::kCsaWin : 0;
        const int w_hi = p0 + q_live - 1;
        const int nw_u = w_hi - w_lo + 1;
        const bool prefix_fast = comp && ratio > 0 && (p0 + q_live) / ratio <= top_k;
        [[maybe_unused]] bool use_union_cache = false;
        int phase = 0;
        int tile_pos = 0;
        int max_nv = 0;
        [[maybe_unused]] int u_total = 0;
        if (comp) {
          if constexpr (RB == 1) {
            use_union_cache = !prefix_fast && u_ids != nullptr;
            if (use_union_cache) u_total = u_counts[u_qg_offset + qg];
          }
          if (!use_union_cache) {
            if (lid < q_live) {
              if constexpr (RB == 1) esimd::slm_scalar_store<int32_t>(so(kMergeCurOff + lid), 0);
              esimd::slm_scalar_store<int32_t>(so(kMergeEndOff + lid), nsel_p[r0 + lid]);
            }
            esimd::barrier();
            if (prefix_fast) {
              for (int q = 0; q < q_live; ++q) {
                const int nv = esimd::slm_scalar_load<int32_t>(so(kMergeEndOff + q));
                if (nv > max_nv) max_nv = nv;
              }
            }
          }
        }

#pragma unroll 1
        for (;;) {
          int nt = 0;
          if (phase == 0) {
            if (tile_pos < nw_u) {
              nt = nw_u - tile_pos < kTile ? nw_u - tile_pos : kTile;
              const int k_clamped = lid < nt ? lid : nt - 1;
              const int pk = w_lo + tile_pos + k_clamped;
              const int32_t addr = pk >= pos_prep_base ? (kBatchBit | (pk - pos_prep_base)) : (slot * rr + pk % rr);
              esimd::slm_scalar_store<int32_t>(so(kTokOff + lid), addr);
              uint32_t m = 0u;
              if (lid < nt) {
                for (int q = 0; q < q_live; ++q) {
                  const int pq = p0 + q;
                  if (pk <= pq && pq - pk < k::kCsaWin) m |= (1u << static_cast<uint32_t>(q));
                }
              }
              esimd::slm_scalar_store<uint32_t>(so(kMaskOff + lid), m);
              tile_pos += kTile;
              esimd::barrier();
            } else {
              if (!comp) break;
              phase = 1;
              tile_pos = 0;
              continue;
            }
          } else if (prefix_fast) {
            if (tile_pos >= max_nv) break;
            nt = max_nv - tile_pos < kTile ? max_nv - tile_pos : kTile;
            const int k_clamped = lid < nt ? lid : nt - 1;
            const int id = tile_pos + k_clamped;
            const int32_t addr = -1 - (pages[id / k::kCsaPage] * k::kCsaPage + id % k::kCsaPage);
            esimd::slm_scalar_store<int32_t>(so(kTokOff + lid), addr);
            uint32_t m = 0u;
            if (lid < nt) {
              for (int q = 0; q < q_live; ++q) {
                if (id < esimd::slm_scalar_load<int32_t>(so(kMergeEndOff + q))) m |= (1u << static_cast<uint32_t>(q));
              }
            }
            esimd::slm_scalar_store<uint32_t>(so(kMaskOff + lid), m);
            tile_pos += kTile;
            esimd::barrier();
          } else if constexpr (RB == 1) {
            if (use_union_cache) {
              if (tile_pos >= u_total) break;
              nt = u_total - tile_pos < kTile ? u_total - tile_pos : kTile;
              const size_t u_off = static_cast<size_t>(u_qg_offset + qg) * static_cast<size_t>(u_max_keys) +
                                   static_cast<size_t>(tile_pos + lid);
              const int32_t id = u_ids[u_off];
              const uint32_t m = static_cast<uint32_t>(u_masks[u_off]);
              const int32_t addr = -1 - (pages[id / k::kCsaPage] * k::kCsaPage + id % k::kCsaPage);
              esimd::slm_scalar_store<int32_t>(so(kTokOff + lid), addr);
              esimd::slm_scalar_store<uint32_t>(so(kMaskOff + lid), m);
              tile_pos += kTile;
              esimd::barrier();
            } else {
              // Parallel 64-thread 4-way sorted merge over the next 64-entry window per Q row (0 serial thread-0 loops).
              // Uses kIdsCacheOff (4 x 64 int32s) and kSpOff (dead before Phase 1) as merge scratch.
              int cur[kQR], rem[kQR], base[kQR];
              int tot = 0;
#pragma unroll
              for (int q = 0; q < kQR; ++q) {
                if (q < q_live) {
                  cur[q] = esimd::slm_scalar_load<int32_t>(so(kMergeCurOff + q));
                  const int left = esimd::slm_scalar_load<int32_t>(so(kMergeEndOff + q)) - cur[q];
                  rem[q] = left > kTile ? kTile : (left > 0 ? left : 0);
                } else {
                  cur[q] = 0;
                  rem[q] = 0;
                }
                base[q] = tot;
                tot += rem[q];
              }
              if (tot <= 0) break;

#pragma unroll
              for (int q = 0; q < kQR; ++q) {
                if (lid < rem[q])
                  esimd::slm_scalar_store<int32_t>(so(kIdsCacheOff + q * kTile + lid),
                                                   ids[static_cast<size_t>(r0 + q) * top_k + cur[q] + lid]);
              }
              esimd::barrier();

              constexpr int kPmIdOff = kSpOff;            // 256 int32s
              constexpr int kPmMaskOff = kSpOff + 256;    // 256 uint32s
              constexpr int kPmScan0Off = kSpOff + 512;   // 64 int32s
              constexpr int kPmScan1Off = kSpOff + 576;   // 64 int32s
              auto slm_lb = [&](int r_list, int n_list, int32_t val) SYCL_ESIMD_FUNCTION {
                int lo = 0, hi = n_list;
                while (lo < hi) {
                  const int mid = (lo + hi) >> 1;
                  if (esimd::slm_scalar_load<int32_t>(so(kIdsCacheOff + r_list * kTile + mid)) < val) lo = mid + 1;
                  else hi = mid;
                }
                return lo;
              };

              for (int idx = lid; idx < tot; idx += kWg) {
                const int q = idx >= base[2] ? (idx >= base[3] ? 3 : 2) : (idx >= base[1] ? 1 : 0);
                const int bq = q == 0 ? base[0] : (q == 1 ? base[1] : (q == 2 ? base[2] : base[3]));
                const int j = idx - bq;
                const int32_t x = esimd::slm_scalar_load<int32_t>(so(kIdsCacheOff + q * kTile + j));
                int mpos = j;
                bool dup = false;
                uint32_t mask = 1u << static_cast<uint32_t>(q);
#pragma unroll
                for (int r = 0; r < kQR; ++r) {
                  if (r == q || rem[r] == 0) continue;
                  const int lb = slm_lb(r, rem[r], x);
                  const bool eq = lb < rem[r] && esimd::slm_scalar_load<int32_t>(so(kIdsCacheOff + r * kTile + lb)) == x;
                  if (r < q) {
                    mpos += lb + (eq ? 1 : 0);
                    if (eq) dup = true;
                  } else {
                    mpos += lb;
                    if (eq) mask |= (1u << static_cast<uint32_t>(r));
                  }
                }
                esimd::slm_scalar_store<int32_t>(so(kPmIdOff + mpos), x);
                esimd::slm_scalar_store<uint32_t>(so(kPmMaskOff + mpos), dup ? 0u : mask);
              }
              esimd::barrier();

              const int s0 = lid * 4;
              const int s1 = tot < s0 + 4 ? tot : s0 + 4;
              int my_cnt = 0;
              for (int p = s0; p < s1; ++p)
                if (esimd::slm_scalar_load<uint32_t>(so(kPmMaskOff + p)) != 0u) ++my_cnt;
              esimd::slm_scalar_store<int32_t>(so(kPmScan0Off + lid), my_cnt);
              esimd::barrier();

              int cur_buf = 0;
#pragma unroll
              for (int d = 1; d < kWg; d <<= 1) {
                const int src_off = cur_buf == 0 ? kPmScan0Off : kPmScan1Off;
                const int dst_off = cur_buf == 0 ? kPmScan1Off : kPmScan0Off;
                int v = esimd::slm_scalar_load<int32_t>(so(src_off + lid));
                if (lid >= d) v += esimd::slm_scalar_load<int32_t>(so(src_off + lid - d));
                esimd::slm_scalar_store<int32_t>(so(dst_off + lid), v);
                esimd::barrier();
                cur_buf ^= 1;
              }

              const int u_cnt = esimd::slm_scalar_load<int32_t>(so(kPmScan0Off + (kWg - 1)));
              nt = u_cnt < kTile ? u_cnt : kTile;
              if (nt <= 0) break;
              int out_p = esimd::slm_scalar_load<int32_t>(so(kPmScan0Off + lid)) - my_cnt;
              for (int p = s0; p < s1; ++p) {
                const uint32_t m = esimd::slm_scalar_load<uint32_t>(so(kPmMaskOff + p));
                if (m != 0u) {
                  if (out_p < kTile) {
                    esimd::slm_scalar_store<int32_t>(so(kTokOff + out_p), esimd::slm_scalar_load<int32_t>(so(kPmIdOff + p)));
                    esimd::slm_scalar_store<uint32_t>(so(kMaskOff + out_p), m);
                  }
                  ++out_p;
                }
              }
              esimd::barrier();

              const int32_t last_id = esimd::slm_scalar_load<int32_t>(so(kTokOff + nt - 1));
              if (lid >= nt) {
                esimd::slm_scalar_store<int32_t>(so(kTokOff + lid), last_id);
                esimd::slm_scalar_store<uint32_t>(so(kMaskOff + lid), 0u);
              }
              esimd::barrier();

              if (lid < q_live) {
                const esimd::simd<uint32_t, kTile> ms = esimd::slm_block_load<uint32_t, kTile>(so(kMaskOff));
                const esimd::simd<uint32_t, kTile> qbits = (ms >> static_cast<uint32_t>(lid)) & 1u;
                const int adv = static_cast<int>(esimd::reduce<uint32_t>(qbits, std::plus<>()));
                const int prev_cur = esimd::slm_scalar_load<int32_t>(so(kMergeCurOff + lid));
                esimd::slm_scalar_store<int32_t>(so(kMergeCurOff + lid), prev_cur + adv);
              }
              // Parallel 64-thread page-table translation for the merged logical key IDs.
              const int best_id = esimd::slm_scalar_load<int32_t>(so(kTokOff + lid));
              const int32_t addr = -1 - (pages[best_id / k::kCsaPage] * k::kCsaPage + best_id % k::kCsaPage);
              esimd::slm_scalar_store<int32_t>(so(kTokOff + lid), addr);
              esimd::barrier();
            }
          } else {
            break;
          }

          // Retain cooperatively loaded KV sub-tiles on RB=1 (16 GRFs, 0 Phase-3 reloads); RB=2 uses 0 GRFs to stay 0-spill.
          using KvHoldT = std::conditional_t<(kRetainSubs > 0), esimd::simd<bf16, 128>[kSubs], int>;
          [[maybe_unused]] KvHoldT kv_hold;

          // Phase 1 (QK^T) + Phase 2 (Online Softmax) in inner scope so sv[RB] is freed before Phase 3 (PV).
          {
            esimd::simd<float, kTile> sv[RB];
#pragma unroll
            for (int rb = 0; rb < RB; ++rb) sv[rb] = esimd::simd<float, kTile>(-INFINITY);

#pragma unroll
            for (int sub = 0; sub < kSubs; ++sub) {
              if (sub * 16 >= nt) break;
              // Cooperative 16-key x 512-dim KV load into kKv0 / kKv1 (64 threads x 4 keys x 32 bf16).
              const esimd::simd<int32_t, 4> sl4 = esimd::slm_block_load<int32_t, 4>(so(kTokOff + sub * 16 + w_id * 4));
#pragma unroll
              for (int tl = 0; tl < 4; ++tl) {
                const int a = sl4[tl];
                const bf16 *src = a < 0 ? (lat + static_cast<size_t>(-1 - a) * kCsaL)
                                        : (a & kBatchBit) ? (win_batch + static_cast<size_t>(a & ~kBatchBit) * kCsaL)
                                                          : (win_ring + static_cast<size_t>(a) * kCsaL);
                esimd::simd<bf16, 32> kv32 = esimd::block_load<bf16, 32>(src + i * 32);
                if constexpr (kRetainSubs > 0) kv_hold[sub].template select<32, 1>(tl * 32) = kv32;
                const int k_idx = w_id * 4 + tl;
                esimd::slm_block_store<bf16, 16>(so(kKv0Off + i * 128 + k_idx * 8), esimd::simd<bf16, 16>(kv32.template select<16, 1>(0)));
                esimd::slm_block_store<bf16, 16>(so(kKv1Off + i * 128 + k_idx * 8), esimd::simd<bf16, 16>(kv32.template select<16, 1>(16)));
              }
              esimd::barrier();

#pragma unroll
              for (int rb = 0; rb < RB; ++rb) {
                esimd::simd<float, 128> c8(0.f);
                {
                  esimd::simd<uint32_t, 128> bd;
                  {
                    esimd::simd<uint32_t, 64> kd0 = esimd::slm_block_load<uint32_t, 64>(so(kKv0Off + i * 128));
#pragma unroll
                    for (int pp = 0; pp < 8; ++pp) bd.template select<8, 1>(pp * 16) = kd0.template select<8, 8>(pp);
                  }
                  {
                    esimd::simd<uint32_t, 64> kd1 = esimd::slm_block_load<uint32_t, 64>(so(kKv0Off + i * 128 + 64));
#pragma unroll
                    for (int pp = 0; pp < 8; ++pp) bd.template select<8, 1>(pp * 16 + 8) = kd1.template select<8, 8>(pp);
                  }
                  c8 = xmx::dpas<8, 8, float, float, bf16, bf16>(c8, bd.template bit_cast_view<bf16>().read(), qa0[rb]);
                }
                {
                  esimd::simd<uint32_t, 128> bd;
                  {
                    esimd::simd<uint32_t, 64> kd0 = esimd::slm_block_load<uint32_t, 64>(so(kKv1Off + i * 128));
#pragma unroll
                    for (int pp = 0; pp < 8; ++pp) bd.template select<8, 1>(pp * 16) = kd0.template select<8, 8>(pp);
                  }
                  {
                    esimd::simd<uint32_t, 64> kd1 = esimd::slm_block_load<uint32_t, 64>(so(kKv1Off + i * 128 + 64));
#pragma unroll
                    for (int pp = 0; pp < 8; ++pp) bd.template select<8, 1>(pp * 16 + 8) = kd1.template select<8, 8>(pp);
                  }
                  c8 = xmx::dpas<8, 8, float, float, bf16, bf16>(c8, bd.template bit_cast_view<bf16>().read(), qa1[rb]);
                }
                const int sp_base = kSpOff + (w_id * kI + i) * 128;
                esimd::slm_block_store<float, 64>(so(sp_base), esimd::simd<float, 64>(c8.template select<64, 1>(0)));
                esimd::slm_block_store<float, 64>(so(sp_base + 64), esimd::simd<float, 64>(c8.template select<64, 1>(64)));
                esimd::barrier();
                if (i < kCsaG) {
                  esimd::simd<float, 16> acc(0.f);
#pragma unroll
                  for (int dg = 0; dg < kI; ++dg)
                    acc += esimd::slm_block_load<float, 16>(so(kSpOff + (w_id * kI + dg) * 128 + i * 16));
                  sv[rb].template select<16, 1>(sub * 16) = acc * kCsaAttnScale;
                }
                esimd::barrier();
              }
            }

            // Phase 2: per-(row, head) masked online softmax -> kPvOff + kAlphaOff (in-place on sv[rb]).
            if (i < kCsaG) {
              const esimd::simd<uint32_t, kTile> masks = esimd::slm_block_load<uint32_t, kTile>(so(kMaskOff));
#pragma unroll
              for (int rb = 0; rb < RB; ++rb) {
                const int q = rb * kW + w_id;
                if (q < q_live) {
                  const uint32_t qbit = 1u << static_cast<uint32_t>(q);
                  const esimd::simd_mask<kTile> invalid = (masks & qbit) == 0u;
                  sv[rb].merge(esimd::simd<float, kTile>(-INFINITY), invalid);
                  const float Mh = esimd::hmax<float>(sv[rb]);
                  const float M_new = M_acc[rb] > Mh ? M_acc[rb] : Mh;
                  const float alpha = esimd::exp(esimd::simd<float, 1>(M_acc[rb] - M_new))[0];
                  sv[rb] = esimd::exp(sv[rb] - M_new);
                  sv[rb].merge(esimd::simd<float, kTile>(0.f), invalid);
                  L_acc[rb] = L_acc[rb] * alpha + esimd::reduce<float>(sv[rb], std::plus<>());
                  M_acc[rb] = M_new;
                  esimd::slm_block_store<float, kTile>(so(kPvOff + (q * kCsaG + i) * kTile), sv[rb]);
                  esimd::slm_scalar_store<float>(so(kAlphaOff + q * kCsaG + i), alpha);
                }
              }
            }
            esimd::barrier();
          }

          // Phase 3: Rescale accumulators + 2-part BF16 split PV DPAS across RB Q rows.
#pragma unroll
          for (int rb = 0; rb < RB; ++rb) {
            const int q = rb * kW + w_id;
            if (q < q_live) {
              const esimd::simd<float, kCsaG> av = esimd::slm_block_load<float, kCsaG>(so(kAlphaOff + q * kCsaG));
#pragma unroll
              for (int hh = 0; hh < kCsaG; ++hh) {
                const float a = static_cast<float>(av[hh]);
                o0[rb].template select<16, 1>(hh * 16) *= a;
                o1[rb].template select<16, 1>(hh * 16) *= a;
              }
            }
          }

#pragma unroll
          for (int sub = 0; sub < kSubs; ++sub) {
            if (sub * 16 >= nt) break;
            esimd::simd<uint32_t, 16> sm16 = esimd::slm_block_load<uint32_t, 16>(so(kMaskOff + sub * 16));
            esimd::simd<uint32_t, 8> sm8 = sm16.template select<8, 1>(0) | sm16.template select<8, 1>(8);
            esimd::simd<uint32_t, 4> sm4 = sm8.template select<4, 1>(0) | sm8.template select<4, 1>(4);
            const uint32_t sub_union = (static_cast<uint32_t>(sm4[0]) | static_cast<uint32_t>(sm4[1])) |
                                       (static_cast<uint32_t>(sm4[2]) | static_cast<uint32_t>(sm4[3]));
            if (nt > 16) {
              if constexpr (kRetainSubs > 0) {
                // Refill SLM directly from register-held kv_hold (0 global KV reads in Phase 3).
#pragma unroll
                for (int tl = 0; tl < 4; ++tl) {
                  const int k_idx = w_id * 4 + tl;
                  esimd::slm_block_store<bf16, 16>(
                      so(kKv0Off + i * 128 + k_idx * 8),
                      esimd::simd<bf16, 16>(kv_hold[sub].template select<16, 1>(tl * 32)));
                  esimd::slm_block_store<bf16, 16>(
                      so(kKv1Off + i * 128 + k_idx * 8),
                      esimd::simd<bf16, 16>(kv_hold[sub].template select<16, 1>(tl * 32 + 16)));
                }
              } else {
                const esimd::simd<int32_t, 4> sl4 = esimd::slm_block_load<int32_t, 4>(so(kTokOff + sub * 16 + w_id * 4));
#pragma unroll
                for (int tl = 0; tl < 4; ++tl) {
                  const int a = sl4[tl];
                  const bf16 *src = a < 0 ? (lat + static_cast<size_t>(-1 - a) * kCsaL)
                                          : (a & kBatchBit) ? (win_batch + static_cast<size_t>(a & ~kBatchBit) * kCsaL)
                                                            : (win_ring + static_cast<size_t>(a) * kCsaL);
                  esimd::simd<bf16, 32> kv32 = esimd::block_load<bf16, 32>(src + i * 32);
                  const int k_idx = w_id * 4 + tl;
                  esimd::slm_block_store<bf16, 16>(so(kKv0Off + i * 128 + k_idx * 8), esimd::simd<bf16, 16>(kv32.template select<16, 1>(0)));
                  esimd::slm_block_store<bf16, 16>(so(kKv1Off + i * 128 + k_idx * 8), esimd::simd<bf16, 16>(kv32.template select<16, 1>(16)));
                }
              }
              esimd::barrier();
            }
#pragma unroll
            for (int half = 0; half < 2; ++half) {
              const int kv_off = half == 0 ? kKv0Off : kKv1Off;
              esimd::simd<bf16, 256> bv;
              {
                esimd::simd<uint32_t, 64> kd0 = esimd::slm_block_load<uint32_t, 64>(so(kv_off + i * 128));
                esimd::simd<bf16, 128> lt0 = kd0.template bit_cast_view<bf16>();
#pragma unroll
                for (int qq = 0; qq < 4; ++qq) {
                  bv.template select<16, 2>(qq * 32) = lt0.template select<16, 1>(2 * qq * 16);
                  bv.template select<16, 2>(qq * 32 + 1) = lt0.template select<16, 1>((2 * qq + 1) * 16);
                }
              }
              {
                esimd::simd<uint32_t, 64> kd1 = esimd::slm_block_load<uint32_t, 64>(so(kv_off + i * 128 + 64));
                esimd::simd<bf16, 128> lt1 = kd1.template bit_cast_view<bf16>();
#pragma unroll
                for (int qq = 0; qq < 4; ++qq) {
                  bv.template select<16, 2>((qq + 4) * 32) = lt1.template select<16, 1>(2 * qq * 16);
                  bv.template select<16, 2>((qq + 4) * 32 + 1) = lt1.template select<16, 1>((2 * qq + 1) * 16);
                }
              }
#pragma unroll
              for (int rb = 0; rb < RB; ++rb) {
                const int q = rb * kW + w_id;
                if (q < q_live && (sub_union & (1u << static_cast<uint32_t>(q))) != 0u) {
                  esimd::simd<bf16, 128> ph, pl;
#pragma unroll
                  for (int hh = 0; hh < kCsaG; ++hh) {
                    const esimd::simd<float, 16> p16 =
                        esimd::slm_block_load<float, 16>(so(kPvOff + (q * kCsaG + hh) * kTile + sub * 16));
                    const esimd::simd<bf16, 16> h16 = p16;
                    const esimd::simd<bf16, 16> l16 = p16 - esimd::simd<float, 16>(h16);
                    ph.template select<16, 1>(hh * 16) = h16;
                    pl.template select<16, 1>(hh * 16) = l16;
                  }
                  if (half == 0) {
                    o0[rb] = xmx::dpas<8, 8, float, float, bf16, bf16>(o0[rb], bv, ph);
                    o0[rb] = xmx::dpas<8, 8, float, float, bf16, bf16>(o0[rb], bv, pl);
                  } else {
                    o1[rb] = xmx::dpas<8, 8, float, float, bf16, bf16>(o1[rb], bv, ph);
                    o1[rb] = xmx::dpas<8, 8, float, float, bf16, bf16>(o1[rb], bv, pl);
                  }
                }
              }
            }
            if (nt > 16) esimd::barrier();
          }
          esimd::barrier();
        }

        // Epilogue: normalize by 1/L, apply inverse RoPE, and store 32 bf16 dims/head.
        if (i < kCsaG) {
#pragma unroll
          for (int rb = 0; rb < RB; ++rb) {
            const int q = rb * kW + w_id;
            if (q < q_live)
              esimd::slm_scalar_store<float>(so(kAlphaOff + q * kCsaG + i),
                                             esimd::div_ieee(esimd::simd<float, 1>(1.f), esimd::simd<float, 1>(L_acc[rb]))[0]);
          }
        }
        esimd::barrier();
#pragma unroll
        for (int rb = 0; rb < RB; ++rb) {
          const int q = rb * kW + w_id;
          if (q >= q_live) continue;
          const int r = r0 + q;
          const int p = pos_out_base + r;
          const esimd::simd<float, kCsaG> invL = esimd::slm_block_load<float, kCsaG>(so(kAlphaOff + q * kCsaG));
          esimd::simd<float, 8> rc0(1.f), rs0(0.f), rc1(1.f), rs1(0.f);
          if (rot) {
            const float *cs = rope + static_cast<size_t>(p) * k::kCsaRot + (i * 32 - kCsaRot0) / 2;
            rc0 = esimd::block_load<float, 8>(cs);
            rs0 = esimd::block_load<float, 8>(cs + k::kCsaRot / 2);
            rc1 = esimd::block_load<float, 8>(cs + 8);
            rs1 = esimd::block_load<float, 8>(cs + k::kCsaRot / 2 + 8);
          }
#pragma unroll
          for (int hh = 0; hh < kCsaG; ++hh) {
            const float inv = static_cast<float>(invL[hh]);
            esimd::simd<float, 16> ov0 = o0[rb].template select<16, 1>(hh * 16) * inv;
            esimd::simd<float, 16> ov1 = o1[rb].template select<16, 1>(hh * 16) * inv;
            if (rot) {
              const esimd::simd<float, 8> a0 = ov0.template select<8, 2>(0), a1 = ov0.template select<8, 2>(1);
              ov0.template select<8, 2>(0) = a0 * rc0 + a1 * rs0;
              ov0.template select<8, 2>(1) = a1 * rc0 - a0 * rs0;
              const esimd::simd<float, 8> b0 = ov1.template select<8, 2>(0), b1 = ov1.template select<8, 2>(1);
              ov1.template select<8, 2>(0) = b0 * rc1 + b1 * rs1;
              ov1.template select<8, 2>(1) = b1 * rc1 - b0 * rs1;
            }
            esimd::simd<bf16, 32> out32;
            out32.template select<16, 1>(0) = ov0;
            out32.template select<16, 1>(16) = ov1;
            esimd::block_store<bf16, 32>(ol + (static_cast<size_t>(r) * hq + hg * kCsaG + hh) * kCsaL + i * 32, out32);
          }
        }
      });
}

void csa_attn_online_esimd(sycl::queue &q, const k::CsaShape &s, int hq, int card, bool comp, int ratio, int rows,
                           int pos_out_base, int pos_prep_base, int slot, int ring_rows, const k::CsaWeights &w, const bf16 *win_ring,
                           const bf16 *win_batch, const k::CsaKv *kv, const k::CsaSel *sel, int sel_row_offset,
                           const float *yq, bf16 *ol, const int32_t *u_ids = nullptr, const uint8_t *u_masks = nullptr,
                           const int32_t *u_counts = nullptr, int u_max_keys = 0, int u_qg_offset = 0) {
  if (rows <= 0) return;
  // Whole 4-row groups with a cached union run in the 256-GRF kernel: the same math in the same order, less SLM traffic.
  if (comp && ratio > 0 && u_ids != nullptr && rows % k::kCsaPfGroupRows == 0) {
    k::CsaPfGroups g;
    g.hq = hq;
    g.card = card;
    g.ratio = ratio;
    g.rows = rows;
    g.pos_out = pos_out_base;
    g.pos_batch = pos_prep_base;
    g.slot = slot;
    g.ring_rows = ring_rows > 0 ? ring_rows : k::kCsaRing;
    g.win_ring = win_ring;
    g.win_batch = win_batch;
    g.yq = yq;
    g.ol = ol;
    g.sel_n = sel->n + sel_row_offset;
    g.u_ids = u_ids;
    g.u_masks = u_masks;
    g.u_counts = u_counts;
    g.u_max_keys = u_max_keys;
    g.first_union = u_qg_offset;
    k::csa_pf_attn_groups(q, s, w, *kv, g);
    return;
  }
  const int hgn = hq / kCsaG;
  // Use 8 Q rows/WG (RB=2) in the dense/prefix regime where all Q rows share identical keys; use 4 Q rows/WG (RB=1)
  // in the sparse Zone B regime to keep the merged key union compact, retain all 4 KV sub-tiles, and reuse cached unions.
  const bool prefix_regime = !comp || ratio <= 0 || (pos_out_base + rows) / ratio <= s.top_k;
  if (rows * hgn >= 256 && prefix_regime)
    csa_attn_online_impl<2>(q, s, hq, card, comp, ratio, rows, pos_out_base, pos_prep_base, slot, ring_rows, w, win_ring, win_batch, kv, sel, sel_row_offset, yq, ol);
  else
    csa_attn_online_impl<1>(q, s, hq, card, comp, ratio, rows, pos_out_base, pos_prep_base, slot, ring_rows, w, win_ring, win_batch, kv, sel, sel_row_offset, yq, ol,
                            u_ids, u_masks, u_counts, u_max_keys, u_qg_offset);
}

// Batched block-diagonal Woa projection for hgn > 1 (TP4/PP2 hgn=2, TP2 hgn=4):
// When W8A8 PfA8 scratch is provided on i8 weights, quantises each head group's 4,096-wide slice and runs
// s8 x s8 -> s32 XMX DPAS (2 KiB SLM, ~39 GRFs, 2x XMX rate vs BF16). Falls back to BF16 SLM path when !a8.
void csa_woa_batch_esimd(sycl::queue &q, int rows, const k::DenseWeights &w, int o_rank, const bf16 *ol, int x_ld, bf16 *oa,
                         const k::PfA8 *a8 = nullptr) {
  if (rows <= 0) return;
  constexpr int kOaK = kCsaG * kCsaL;      // 4096
  constexpr int kGK = kOaK / 128;          // 32
  constexpr int kCE = k::kDenseCallElems;  // 256
  constexpr int kWg = 16;                  // 16 threads x 8 rows = 128 rows per WG
  constexpr int kRowBlock = kWg * 8;
  const int tiles = w.n / 16, tpg = o_rank / 16, y_ld = w.n;
  const int rblocks = (rows + kRowBlock - 1) / kRowBlock;
  const int8_t *W8 = static_cast<const int8_t *>(w.w);
  const float *ws = w.scale;
  if (a8 && a8->q && a8->s && w.kind == k::DenseKind::i8) {
    constexpr int kOp8 = 2 * kCE;              // 512 B per s8 DPAS B operand
    constexpr int kOps8 = k::kDenseCalls / 2;  // 4 operands per 128-k group
    const int hgn = w.n / o_rank;
    const int lds = k::pf_a8_ld(rows);
    const bool a8_row = a8->row;
    const int8_t *aq = a8->q;
    const float *as = a8->s;
    for (int g = 0; g < hgn; ++g) {
      k::pf_a8_quantize(q, rows, ol + static_cast<size_t>(g) * kOaK, x_ld, kOaK, *a8);
      const int t_base = g * tpg;
      q.parallel_for<DsPfCsaWoaA8K>(
          sycl::nd_range<2>({static_cast<size_t>(rblocks), static_cast<size_t>(tpg) * kWg}, {1, kWg}),
          [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
            esimd::slm_init<kOps8 * kOp8>();  // 2,048 B
            const int rb = static_cast<int>(it.get_group(0));
            const int t = t_base + static_cast<int>(it.get_group(1));
            const int tid = static_cast<int>(it.get_local_id(1));
            const int r0 = rb * kRowBlock + tid * 8;
            const int live = rows - r0 > 8 ? 8 : (rows - r0 > 0 ? rows - r0 : 0);
            esimd::simd<float, 128> c(0.f);
#pragma unroll 1
            for (int gk = 0; gk < kGK; ++gk) {
              const int8_t *blk = W8 + (static_cast<size_t>(gk) * tiles + t) * (k::kDenseCalls * kCE);
              if (tid < kOps8) {
                esimd::simd<uint16_t, kOp8 / 2> raw =
                    esimd::block_load<uint16_t, kOp8 / 2>(reinterpret_cast<const uint16_t *>(blk + tid * kOp8));
                esimd::simd<uint16_t, kOp8 / 2> out;
#pragma unroll
                for (int k4 = 0; k4 < 8; ++k4)
#pragma unroll
                  for (int h = 0; h < 2; ++h)
                    out.template select<16, 2>(k4 * 32 + h) = raw.template select<16, 1>((2 * k4 + h) * 16);
                esimd::slm_block_store<uint16_t, kOp8 / 2>(static_cast<uint32_t>(tid * kOp8), out);
              }
              esimd::barrier();
              if (live > 0) {
                esimd::simd<int32_t, 128> ai(0);
#pragma unroll
                for (int j = 0; j < kOps8; ++j) {
                  const esimd::simd<int8_t, kOp8> b = esimd::slm_block_load<int8_t, kOp8>(static_cast<uint32_t>(j * kOp8));
                  const int kx = gk * 128 + j * 32;
                  esimd::simd<int8_t, 256> a(0);
#pragma unroll
                  for (int rr = 0; rr < 8; ++rr) {
                    if (rr < live) a.template select<32, 1>(rr * 32) = esimd::block_load<int8_t, 32>(aq + static_cast<size_t>(r0 + rr) * kOaK + kx);
                  }
                  ai = xenithium::dpas::accumulate<8>(ai, b, a);
                }
                const esimd::simd<float, 8> sg =
                    esimd::block_load<float, 8>(as + (a8_row ? size_t{0} : static_cast<size_t>(gk) * lds) + r0);
#pragma unroll
                for (int rr = 0; rr < 8; ++rr) {
                  if (rr < live)
                    c.template select<16, 1>(rr * 16) += esimd::simd<float, 16>(ai.template select<16, 1>(rr * 16)) * static_cast<float>(sg[rr]);
                }
              }
              esimd::barrier();
            }
            if (live > 0) {
              const esimd::simd<float, 16> sc = esimd::block_load<float, 16>(ws + t * 16);
#pragma unroll
              for (int rr = 0; rr < 8; ++rr) {
                if (rr < live) {
                  const esimd::simd<float, 16> v = c.template select<16, 1>(rr * 16) * sc;
                  esimd::block_store<bf16, 16>(oa + static_cast<size_t>(r0 + rr) * y_ld + t * 16, esimd::simd<bf16, 16>(v));
                }
              }
            }
          });
    }
    return;
  }
  q.parallel_for<DsPfCsaWoaBatchK>(
      sycl::nd_range<2>({static_cast<size_t>(rblocks), static_cast<size_t>(tiles) * kWg}, {1, kWg}),
      [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
        esimd::slm_init<k::kDenseCalls * kCE * sizeof(bf16)>();  // 4096 B
        const int rb = static_cast<int>(it.get_group(0));
        const int t = static_cast<int>(it.get_group(1));
        const int tid = static_cast<int>(it.get_local_id(1));
        const int r0 = rb * kRowBlock + tid * 8;
        const int live = rows - r0 > 8 ? 8 : (rows - r0 > 0 ? rows - r0 : 0);
        const bf16 *xg = ol + static_cast<size_t>(t / tpg) * kOaK;
        esimd::simd<float, 128> c(0.f);
#pragma unroll 1
        for (int gk = 0; gk < kGK; ++gk) {
          const int8_t *blk = W8 + (static_cast<size_t>(gk) * tiles + t) * (k::kDenseCalls * kCE);
          const esimd::simd<int8_t, 128> codes = esimd::block_load<int8_t, 128>(blk + tid * 128);
          const esimd::simd<float, 128> wf = codes;
          esimd::slm_block_store<bf16, 128>(static_cast<uint32_t>(tid * 128 * sizeof(bf16)), esimd::simd<bf16, 128>(wf));
          esimd::barrier();
          if (live > 0) {
#pragma unroll
            for (int cl = 0; cl < k::kDenseCalls; ++cl) {
              const esimd::simd<bf16, kCE> bk = esimd::slm_block_load<bf16, kCE>(static_cast<uint32_t>(cl * kCE * sizeof(bf16)));
              const int kx = gk * 128 + cl * 16;
              esimd::simd<bf16, 128> a(bf16(0.f));
#pragma unroll
              for (int rr = 0; rr < 8; ++rr) {
                if (rr < live) a.template select<16, 1>(rr * 16) = esimd::block_load<bf16, 16>(xg + static_cast<size_t>(r0 + rr) * x_ld + kx);
              }
              c = xmx::dpas<8, 8, float, float, bf16, bf16>(c, bk, a);
            }
          }
          esimd::barrier();
        }
        if (live > 0) {
          const esimd::simd<float, 16> sc = esimd::block_load<float, 16>(ws + t * 16);
#pragma unroll
          for (int rr = 0; rr < 8; ++rr) {
            if (rr < live) {
              const esimd::simd<float, 16> v = c.template select<16, 1>(rr * 16) * sc;
              esimd::block_store<bf16, 16>(oa + static_cast<size_t>(r0 + rr) * y_ld + t * 16, esimd::simd<bf16, 16>(v));
            }
          }
        }
      });
}

}  // namespace

void Model::setup_group(const l0::Loader &loader) {
  if (env_int("XEN_DS_PROMPT_GROUP", 1) <= 0) {  // the default is on (the DeepSeek prompt path); 0 = the step path
    ls_.prompt_group = "off (XEN_DS_PROMPT_GROUP=0)";
    return;
  }
  const PromptStreamEnv pse = prompt_stream_env();
  bool any_mxfp4 = false;
  for (int m = cfg_.first_layer; m < cfg_.layer_end(); ++m) {
    if (!cfg_.owns(m)) continue;
    const auto &ly = experts_->layout(m);
    if (ly.gu == k::IqType::mxfp4 || ly.dn == k::IqType::mxfp4) any_mxfp4 = true;
  }
  const bool cold_mxfp4 = cpu_on_ && any_mxfp4 && (nc_ == 8 || opt_.pp2_tp4);
  const bool resident_hw = !cpu_on_ && (nc_ == 8 || opt_.pp2_tp4);
  const bool stream_on = pse.enabled_for(resident_hw, cold_mxfp4);
  const bool resident = resident_hw && stream_on;
  const bool cold_stream_want = cpu_on_ && stream_on && stream_reserve_ > 0 && (!exchange_ || pse.xchg_for(cold_mxfp4));
  const bool use_experts = pse.experts_for(resident, cold_mxfp4);
  if (!cpu_on_ && !resident) {
    ls_.prompt_group = "off (no CPU pool: every expert is in VRAM)";
    return;
  }
  if (hattn_) {
    ls_.prompt_group = "off (host attention)";
    return;
  }
  if (!opt_.dump_dir.empty()) {
    ls_.prompt_group = "off (dumps run the step path)";
    return;
  }
  const int H = cfg_.hidden, L = cfg_.layers, cap = step_cap_;
  const auto &cs = sets_->csa.shape;
  const size_t W = sets_->mhc.shape.width(), Rcap = static_cast<size_t>(std::max(cap, k::kStepRows32));
  // Interval-color non-candidate CSA index sources into reusable slots (1 cur_sel + 1 dedicated cand_src on DS41,
  // cutting P.sel from 8 slots to 2: -48.1 MiB at G=4096, -96.2 MiB at G=8192).
  std::vector<int> sel_slot_of(static_cast<size_t>(L), -1);
  int non_cand_slots = 0;
  bool has_cand_sel = false;
  {
    std::vector<int> slot_end;
    for (int l : cfg_.index_sources) {
      if (!cfg_.needs_index_sel(l)) continue;
      if (l == cs.cand_src) {
        has_cand_sel = true;
        continue;
      }
      int last_use = l;
      for (int u = std::max(l, cfg_.first_layer); u < cfg_.layer_end(); ++u) {
        if (cs.layers[static_cast<size_t>(u)].topk_src == l) last_use = u;
      }
      int chosen = -1;
      for (size_t si = 0; si < slot_end.size(); ++si) {
        if (slot_end[si] < l) {
          chosen = static_cast<int>(si);
          slot_end[si] = last_use;
          break;
        }
      }
      if (chosen < 0) {
        chosen = static_cast<int>(slot_end.size());
        slot_end.push_back(last_use);
      }
      sel_slot_of[static_cast<size_t>(l)] = chosen;
    }
    non_cand_slots = static_cast<int>(slot_end.size());
  }
  const size_t sel_bytes =
      static_cast<size_t>(non_cand_slots) * Rcap * (cs.top_k + 1) * 4 +
      (has_cand_sel ? Rcap * (cs.top_k + 1 + cs.cand_blocks + 1) * 4 : 0);
  const size_t per_row = W * 2 + static_cast<size_t>(H) * 2 * 2 + sizeof(k::MhcMix);
  const int default_group_mib = (resident && !opt_.pp2_tp4) ? 768 : 512;
  size_t budget = static_cast<size_t>(std::max(1, env_int("XEN_DS_PROMPT_GROUP_MIB", default_group_mib))) << 20;
  const bool floor_explicit = util::env_set("XEN_DS_PROMPT_GROUP_FLOOR_GIB");
  const double explicit_floor = util::env_real_or("XEN_DS_PROMPT_GROUP_FLOOR_GIB", 3.0);
  const double floor_gib = cpu_on_ ? cold_prompt_floor_gib(opt_.reserve_gib, floor_explicit, explicit_floor)
                                   : std::max(0.0, explicit_floor);
  auto free_gib = [&](int c) {
    const auto v = l0::vram_state(loader.info(fab_.rank_index(static_cast<size_t>(c))));
    return v.ok ? static_cast<double>(v.free) / 1073741824.0 : -1.0;
  };
  double free_min = -1;
  for (int c = 0; c < nc_; ++c) {
    const double f = free_gib(c);
    if (f < 0) {
      free_min = -1;
      break;
    }
    free_min = c == 0 ? f : std::min(free_min, f);
  }
  std::string floor_note = "; free VRAM unknown (no sysman): no floor check";
  size_t available = 0;
  if (free_min >= 0) {
    const double room = (free_min - floor_gib) * 1073741824.0 - 64.0 * 1048576.0;
    char b[160];
    std::snprintf(b, sizeof b, "; free VRAM before it %.2f GiB (lowest card), floor %.2f GiB", free_min, floor_gib);
    floor_note = b;
    available = room > 0 ? static_cast<size_t>(room) : 0;
    if (available < budget) {
      budget = available;
      floor_note += ": budget cut";
    }
  }
  const int E = cfg_.experts, M = cfg_.moe_layers(), K = cfg_.topk;
  const auto moe_shape0 = sets_->moe.shape_of(0);
  auto buffers = [&](int rows) {
    k::MoeRowsSizes z = k::moe_rows_sizes(moe_shape0, rows, E);
    // Both resident and cold stream_layer run the shared expert in bounded sub-passes (<= kPrefillSharedMaxBatch = 512).
    const size_t Rs = static_cast<size_t>(std::min(rows, kPrefillSharedMaxBatch));
    z.sgu = Rs * 2u * static_cast<size_t>(moe_shape0.shared_w());
    z.sh = Rs * static_cast<size_t>(moe_shape0.shared_w());
    z.sy = Rs * static_cast<size_t>(moe_shape0.hidden);
    return z;
  };
  auto bytes32 = [](size_t count) { return std::max<size_t>(64, count * 4); };
  auto scratch = [&](const k::MoeRowsSizes &z) {
    return bytes32(z.ids) + bytes32(z.row) + (z.seg + z.blk) * 4 + 2 * 64 +
           (z.h + z.y + z.sh) * 2 + (z.sgu + z.sy) * 4;
  };
  auto extra_picks = [&](size_t rows) {
    return use_experts ? 2 * bytes32(rows * K) + static_cast<size_t>(E) * 8 : 0;
  };
  auto da8_q_bytes = [&](size_t rows, int pass) {
    const size_t batch_m = std::min<size_t>(rows, static_cast<size_t>(std::max(kPrefillCsaMaxBatch, kPrefillEngramMaxBatch)));
    const size_t batch_k = static_cast<size_t>(std::max(H, kEngramDim));
    const size_t shared_m = static_cast<size_t>(std::min(pass, kPrefillSharedMaxBatch));
    return std::max<size_t>({size_t{64}, shared_m * H, batch_m * batch_k});
  };
  auto da8_s_bytes = [&](size_t rows, int pass) {
    const int batch_m = static_cast<int>(std::min<size_t>(rows, static_cast<size_t>(std::max(kPrefillCsaMaxBatch, kPrefillEngramMaxBatch))));
    const int batch_k = std::max(H, kEngramDim);
    const int shared_m = std::min(pass, kPrefillSharedMaxBatch);
    return std::max<size_t>({size_t{64}, k::pf_a8_scales(shared_m, H) * 4u, k::pf_a8_scales(batch_m, batch_k) * 4u});
  };
  auto da8_bytes = [&](size_t rows, int pass) { return da8_q_bytes(rows, pass) + da8_s_bytes(rows, pass); };
  const int default_want = opt_.pp2_tp4 ? 1024 : (resident ? 8192 : 4096);
  const int want = std::max(cap, env_int("XEN_DS_PROMPT_GROUP_ROWS", default_want)) / cap * cap;
  const bool stage_eng = (resident || cold_stream_want) && table_ != nullptr;
  const bool raw_eng_stage = stage_eng && table_->prewarmed();
  const size_t eng_stage_row_bytes =
      raw_eng_stage ? static_cast<size_t>(kEngramLayers) * kEngramCols * table_->row_bytes()
                    : static_cast<size_t>(kEngramLayers) * kEngramDim * 2;
  int G = 0;
  ResidentPrompt plan;
  PrefillBatchSpec bspec;
  bspec.q_rank = cs.q_rank;
  bspec.lat = k::kCsaLat;
  bspec.hq = sets_->csa.tp_of(0).hq(cs);
  bspec.head_group = k::kCsaHeadGroup;
  bspec.o_rank = cs.o_rank;
  bspec.idx_x_max = 1056;
  bspec.idx_heads = k::kCsaIdxHeads;
  bspec.idx_dim = k::kCsaIdxDim;
  bspec.eng_kv_n = sets_->eng.shape.kv_n();
  bspec.eng_emb = sets_->eng.shape.emb;
  bspec.has_engram = !sets_->eng.layers.empty();
  bspec.staged_engram = stage_eng;
  const bool wire_eligible = (resident || cold_stream_want) && cap == k::row_shape(cap) && cap >= k::kStepRows32 &&
                             !profiling_ && !part_prof_ &&
                             !util::env_int_or("XEN_DS_GROUP_CHECK", 0) &&
                             !util::env_int_or("XEN_DS_PASSB_DRAIN", 0);
  const size_t wire_unit =
      wire_eligible ? k::pair_wire_words(H, nc_) * sizeof(uint32_t) +
                          (nc_ == 8 ? k::oct_dma_buf_elems(H) * sizeof(float) +
                                          static_cast<size_t>(k::kPairRows) * H * sizeof(float)
                                    : 0)
                    : 0;
  // S0 and TP8 stage both Engram tables (raw MXFP8/quantized bytes when prewarmed: -46.9 MiB at 4K, -93.8 MiB at 8K).
  // S1 receives the next residual and lagged mix while the current group uses the first pair.
  // In the A, B, A layout both groups receive, and group A also keeps the rows of its second part.
  const size_t pairs = aba_ ? (pp_ ? 2 : 1) : pp_ ? 1 : 0;
  const size_t extra = pairs * (W * 2 + sizeof(k::MhcMix)) + (stage_eng ? eng_stage_row_bytes : 0);
  auto group_bytes = [&](size_t rows) {
    return (rows + Rcap) * (per_row + extra) + bytes32(rows / cap * k::kSegRec) + rows / cap * sel_bytes +
           (cpu_on_ ? size_t{4096} : size_t{0});
  };
  if (resident) {
    auto stream_bytes = [&](size_t rows, int pass) {
      return (rows + Rcap) * H * 4 + rows * E * 4 + 2 * bytes32(rows * K) + 2 * bytes32(rows) +
             extra_picks(rows) + scratch(buffers(pass)) + da8_bytes(rows, pass);
    };
    const int limit = util::env_set("XEN_DS_PROMPT_STREAM_PASS") ? pse.pass_rows : 0;
    plan = fit_resident_with_slab(want, cap, use_experts, limit, budget, pse.stream_cap_bytes(resident_hw),
                                  available, wire_unit, bspec, group_bytes, stream_bytes);
    G = plan.rows;
  } else {
    size_t max_stride = 0;
    for (int m = cfg_.first_layer; m < cfg_.layer_end(); ++m)
      if (cfg_.owns(m)) max_stride = std::max(max_stride, experts_->layout(m).stride);
    const size_t tables = static_cast<size_t>(E) * 8 * ((E + 3) / 4);
    auto cold_stream_min = [&](size_t rows) {
      const int pr = std::min<int>(static_cast<int>(rows), pse.pass_rows);
      const size_t fixed = (rows + Rcap) * H * 4 + rows * K * 8 + rows * 4 + rows * 4 +
                           static_cast<size_t>(M) * E * 8 + extra_picks(rows) + tables + scratch(buffers(pr)) +
                           da8_bytes(rows, pr) + 128 + 64 * 64;
      const int min_b = cap > 0 ? (std::min<int>(static_cast<int>(rows), 512) / cap) * cap : 0;
      const size_t min_slab =
          min_b > 0 ? plan_prefill_batch(min_b, bspec.has_engram ? min_b : 0, bspec).total_bytes : size_t{0};
      return fixed + 8u * max_stride + min_slab;
    };
    int best_fit = 0;
    for (int cand = want; cand >= cap; cand -= cap) {
      const size_t gb = group_bytes(static_cast<size_t>(cand));
      if (gb <= budget) {
        best_fit = cand;
        break;
      }
    }
    G = best_fit;
    if (cold_stream_want && free_min >= 0 && G > cap && max_stride > 0) {
      const size_t gb = group_bytes(static_cast<size_t>(G));
      if (gb + cold_stream_min(static_cast<size_t>(G)) > available) {
        for (int cand = (G / 2 / cap) * cap; cand >= cap; cand = (cand / 2 / cap) * cap) {
          const size_t cgb = group_bytes(static_cast<size_t>(cand));
          if (cgb <= budget && cgb + cold_stream_min(static_cast<size_t>(cand)) <= available) {
            G = cand;
            break;
          }
        }
      }
    }
  }
  if (!G) {
    ls_.prompt_group = resident && free_min < 0 ? "off (resident scratch requires a free VRAM reading)"
                                               : "off (no room for a prompt group" + floor_note + ")";
    std::fprintf(stderr, "deepseek41: prompt group %s\n", ls_.prompt_group.c_str());
    return;
  }
  auto grp = std::make_unique<Group>();
  grp->rows = G, grp->chunks = G / cap;
  GroupBatchState batch_state;
  const size_t Rg = static_cast<size_t>(G), NC = static_cast<size_t>(grp->chunks);
  size_t dev_bytes = 0, pin_bytes = 0;
  for (int c = 0; c < nc_; ++c) {
    auto &q = fab_.compute(static_cast<size_t>(c));
    Group::PerCard &P = grp->card[c];
    auto dev = [&](size_t bytes) {
      bytes = std::max<size_t>(bytes, 64);
      void *p = fab_.alloc(static_cast<size_t>(c), bytes);
      q.memset(p, 0, bytes);  // rows past a chunk's live rows stay finite (the GEMMs' row shapes read them)
      P.mem.push_back(p);
      dev_bytes += c == 0 ? bytes : 0;
      return p;
    };
    auto pin = [&](size_t bytes) {
      void *p = fab_.alloc_host(static_cast<size_t>(c), bytes);
      std::memset(p, 0, bytes);
      P.mem.push_back(p);
      pin_bytes += c == 0 ? bytes : 0;
      return p;
    };
    // a chunk's buffers hold step_cap rows; keep Rcap rows of slack at the end for GEMM row shapes
    const size_t Rd = Rg + Rcap;
    P.res = static_cast<bf16 *>(dev(Rd * W * 2));
    P.x = static_cast<bf16 *>(dev(Rd * H * 2));
    P.y = static_cast<bf16 *>(dev(Rd * H * 2));
    P.mix = static_cast<k::MhcMix *>(dev(Rd * sizeof(k::MhcMix)));
    if (pairs > 0) {
      P.next_res = static_cast<bf16 *>(dev(Rd * W * 2));
      P.next_mix = static_cast<k::MhcMix *>(dev(Rd * sizeof(k::MhcMix)));
    }
    if (pairs > 1) {
      P.back_res = static_cast<bf16 *>(dev(Rd * W * 2));
      P.back_mix = static_cast<k::MhcMix *>(dev(Rd * sizeof(k::MhcMix)));
    }
    if (stage_eng) {
      P.eng = static_cast<bf16 *>(dev(Rd * eng_stage_row_bytes));
      const auto family = l0::query_queue_families(fab_.ze_device(static_cast<size_t>(c)));
      if (!profiling_ && !part_prof_ && family.copy >= 0 && family.copy != family.compute) {
        // Import an asynchronous Level Zero copy command list so L1/L14 Engram H2D DMA never steals compute slots.
        ze_command_queue_desc_t desc{};
        desc.stype = ZE_STRUCTURE_TYPE_COMMAND_QUEUE_DESC;
        desc.ordinal = static_cast<uint32_t>(family.copy);
        desc.flags = ZE_COMMAND_QUEUE_FLAG_IN_ORDER;
        desc.mode = ZE_COMMAND_QUEUE_MODE_ASYNCHRONOUS;
        ze_command_list_handle_t list{};
        l0::check(zeCommandListCreateImmediate(fab_.ze_context(), fab_.ze_device(static_cast<size_t>(c)), &desc, &list),
                  "Engram async copy engine");
        P.eng_queue = std::make_unique<sycl::queue>(
            sycl::make_queue<sycl::backend::ext_oneapi_level_zero>(
                {list, fab_.device(static_cast<size_t>(c)), sycl::ext::oneapi::level_zero::ownership::transfer,
                 Fabric::queue_props(false)},
                fab_.card_context(static_cast<size_t>(c))));
      } else {
        P.eng_queue = std::make_unique<sycl::queue>(fab_.card_context(c), fab_.device(c), Fabric::queue_props(fab_.profiling()));
      }
    }
    P.seg = static_cast<int32_t *>(dev(NC * k::kSegRec * 4));
    P.sel.assign(NC, std::vector<k::CsaSel>(static_cast<size_t>(L)));
    batch_state.sel_layer[c].assign(static_cast<size_t>(L), k::CsaSel{});
    // Allocate selections layer-major in compacted reusable slots (cur_sel + cand_src) so batched CSA reads
    // contiguous [G] arrays while P.sel[ch][l] keeps its exact per-chunk views with zero extra VRAM.
    int32_t *cursor = sel_bytes ? static_cast<int32_t *>(dev(NC * sel_bytes)) : nullptr;
    if (cursor && nc_ >= 4) {
      // The socket's other cards read this buffer (csa_index_gather). Make it resident there while the queues are idle.
      q.wait();
      const int sock = c & ~3;
      for (int o = sock; o < std::min(sock + 4, nc_); ++o)
        if (o != c)
          l0::check(zeContextMakeMemoryResident(fab_.ze_context(), fab_.ze_device(static_cast<size_t>(o)), cursor, NC * sel_bytes),
                    "CSA selection peer residency");
    }
    auto take = [&](size_t n) {
      int32_t *start = cursor;
      cursor += Rcap * n;
      return start;
    };
    std::vector<k::CsaSel> shared_sels(static_cast<size_t>(non_cand_slots));
    for (int si = 0; si < non_cand_slots; ++si) {
      shared_sels[static_cast<size_t>(si)].ids = take(NC * cs.top_k);
      shared_sels[static_cast<size_t>(si)].n = take(NC);
    }
    k::CsaSel cand_sel_buf{};
    if (has_cand_sel) {
      cand_sel_buf.ids = take(NC * cs.top_k);
      cand_sel_buf.n = take(NC);
      cand_sel_buf.blocks = take(NC * cs.cand_blocks);
      cand_sel_buf.nblocks = take(NC);
    }
    for (int l : cfg_.index_sources) {
      if (!cfg_.needs_index_sel(l)) continue;
      const k::CsaSel &src_buf = (l == cs.cand_src) ? cand_sel_buf : shared_sels[static_cast<size_t>(sel_slot_of[static_cast<size_t>(l)])];
      k::CsaSel &sl = batch_state.sel_layer[c][static_cast<size_t>(l)];
      sl = src_buf;
      for (size_t ch = 0; ch < NC; ++ch) {
        k::CsaSel &csel = P.sel[ch][static_cast<size_t>(l)];
        csel.ids = sl.ids + ch * Rcap * cs.top_k;
        csel.n = sl.n + ch * Rcap;
        if (l == cs.cand_src) {
          csel.blocks = sl.blocks + ch * Rcap * cs.cand_blocks;
          csel.nblocks = sl.nblocks + ch * Rcap;
        }
      }
    }
    if (cpu_on_) {
      P.state = static_cast<uint32_t *>(dev(4096));
      k::moe_cpu_state_init(q, P.state);
      P.mail = static_cast<k::MoeCpuMail *>(pin(NC * sizeof(k::MoeCpuMail)));
      P.xh = static_cast<bf16 *>(pin(NC * k::kMoeCpuRows * H * 2));
    }
    q.wait();
  }
  // The stream path (prompt_stream.hpp, default on for resident TP8/PP2 when free VRAM allows). Its VRAM: what the
  // load kept out of the hot set (stream_reserve_), or measured free VRAM for resident packs.
  std::string stream_note;
  if (stream_on) {
    stream_note = "; stream off (no VRAM was kept for it at load)";
    double fmin = -1;
    for (int c = 0; !resident && c < nc_; ++c) {
      const double f = free_gib(c);
      fmin = f < 0 ? -1 : c == 0 ? f : std::min(fmin, f);
      if (f < 0) break;
    }
    // With all experts resident the exchange turns itself off after placement.
    // No ring was reserved, but measured free space can still hold the scratch.
    size_t sbudget = resident ? plan.stream_bytes + plan.wire_room : static_cast<size_t>(stream_reserve_);
    if (fmin >= 0) {
      const double room = (fmin - floor_gib) * 1073741824.0 - 64.0 * 1048576.0;
      sbudget = room > 0 ? std::min(sbudget, static_cast<size_t>(room)) : 0;
    }
    bool supported = nc_ == 2;
    if (nc_ == 8 || opt_.pp2_tp4) {
      supported = cfg_.hidden == 5120 && cfg_.moe_inter == 2304 && cfg_.experts == 384 && util::env_text("XEN_IQ_ROWS") != "dp4a";
      auto has_gu_dpas = [](k::IqType t) {
        return t == k::IqType::iq1_s || t == k::IqType::iq1_m || t == k::IqType::iq2_xxs || t == k::IqType::iq2_xs ||
               t == k::IqType::iq2_s || t == k::IqType::iq3_xxs || t == k::IqType::iq3_s || t == k::IqType::iq4_xs ||
               t == k::IqType::q3_k || t == k::IqType::q4_k || t == k::IqType::mxfp4;
      };
      auto has_dn_dpas = [](k::IqType t) {
        return t == k::IqType::iq1_s || t == k::IqType::iq1_m || t == k::IqType::iq2_xxs || t == k::IqType::iq2_xs ||
               t == k::IqType::iq2_s || t == k::IqType::iq3_xxs || t == k::IqType::iq3_s || t == k::IqType::iq4_xs ||
               t == k::IqType::q3_k || t == k::IqType::q4_k || t == k::IqType::q6_k || t == k::IqType::mxfp4;
      };
      for (int m = cfg_.first_layer; m < cfg_.layer_end(); ++m) {
        if (!cfg_.owns(m)) continue;
        const auto &layout = experts_->layout(m);
        supported &= has_gu_dpas(layout.gu) && has_dn_dpas(layout.dn);
      }
    }
    if (!supported) {
      stream_note = "; stream off (unsupported IQ rows layout)";
    } else if (exchange_ && !pse.xchg_for(cold_mxfp4)) {
      stream_note = "; stream off (the live expert exchange is on; XEN_DS_PROMPT_STREAM_XCHG=1 keeps it on)";
    } else if (sbudget > 0) {
      for (int m = cfg_.first_layer; m < cfg_.layer_end(); ++m)
        if (cfg_.owns(m)) grp->stride = std::max(grp->stride, experts_->layout(m).stride);
      bool any_resident = resident;
      if (!any_resident && experts_)
        for (int l = cfg_.first_layer; l < cfg_.layer_end(); ++l)
          any_resident |= cfg_.owns(l) && experts_->layer_all_resident(l);
      const size_t router = any_resident ? Rg * E * 4 : 0;
      const int PR = resident ? plan.pass : std::min(G, pse.pass_rows);
      grp->ratio = resident ? pse.ratio : pse.ratio_for(cold_mxfp4);
      grp->pass_rows = PR;
      const auto z = buffers(PR);
      // At least four blobs per half. Budget the largest possible table count.
      const size_t tables = static_cast<size_t>(E) * 8 * ((E + 3) / 4);
      const size_t used = resident ? plan.stream_bytes :
          (Rg + Rcap) * H * 4 + router + Rg * K * 8 + Rg * 4 + Rg * 4 + static_cast<size_t>(M) * E * 8 +
          extra_picks(Rg) + tables + scratch(z) + da8_bytes(Rg, PR) + 128 + 64 * 64;
      const size_t ring = sbudget > used ? sbudget - used : 0;
      int max_cold_layer = 0;
      if (!resident) {
        for (int m = cfg_.first_layer; m < cfg_.layer_end(); ++m)
          if (cfg_.owns(m)) max_cold_layer = std::max(max_cold_layer, E - experts_->hot_count(m));
      }
      const ColdStreamPlan cplan =
          !resident ? plan_cold_stream_partition(G, cap, k::kPairRows, grp->stride, max_cold_layer, cs.top_k,
                                                 wire_unit, ring, bspec, kPrefillWireMaxFold,
                                                 std::min<int>(64, k::kMoeCpuMax))
                    : ColdStreamPlan{};
      const int slots = resident ? 0 : cplan.slots;
      if (!resident && slots < 4) {
        char b[200];
        std::snprintf(b, sizeof b, "; stream off (ring %.1f MiB < 8 blobs of %.2f MiB: raise XEN_DS_PROMPT_STREAM_MIB)", static_cast<double>(ring) / 1048576.0,
                      static_cast<double>(grp->stride) / 1048576.0);
        stream_note = b;
      } else {
        grp->stream = true, grp->slots = resident ? 1 : slots, grp->pieces_max = resident ? 0 : (E + slots - 1) / slots;
        grp->overlap = resident ? pse.overlap : pse.overlap_for(cold_mxfp4);
        grp->rehot = exchange_ != nullptr;
        const size_t dev0 = dev_bytes;
        for (int c = 0; c < nc_; ++c) {
          auto &q = fab_.compute(static_cast<size_t>(c));
          Group::PerCard &P = grp->card[c];
          Group::StreamCard &T = grp->st[c];
          auto dev = [&](size_t bytes) {
            bytes = std::max<size_t>(bytes, 64);
            void *p = fab_.alloc(static_cast<size_t>(c), bytes);
            P.mem.push_back(p);
            dev_bytes += c == 0 ? bytes : 0;
            return p;
          };
          auto pin = [&](size_t bytes) {
            void *p = fab_.alloc_host(static_cast<size_t>(c), bytes);
            P.mem.push_back(p);
            pin_bytes += c == 0 ? bytes : 0;
            return p;
          };
          T.yf = static_cast<float *>(dev((Rg + Rcap) * H * 4));
          q.memset(T.yf, 0, (Rg + Rcap) * H * 4);
          T.ids = static_cast<int32_t *>(dev(Rg * K * 4));
          T.topw = static_cast<float *>(dev(Rg * K * 4));
          T.sg = static_cast<float *>(dev(Rg * 4));
          // The mixer finishes before CSA or the routed experts write
          // their partials. Its per-row counters stay zero between calls.
          T.hsc.part = T.yf;
          T.hsc.count = static_cast<uint32_t *>(dev(Rg * 4));
          q.memset(T.hsc.count, 0, Rg * 4);
          k::MoeRowsScratch &r = T.rsc;
          if (any_resident) {
            r.logits = static_cast<float *>(dev(router));
            r.ids = T.ids, r.topw = T.topw, r.sg = T.sg;
          }
          r.slot = static_cast<int32_t *>(dev(z.ids * 4));
          r.row = static_cast<int32_t *>(dev(z.row * 4));
          r.seg = static_cast<int32_t *>(dev(z.seg * 4));
          r.seg_n = static_cast<int32_t *>(dev(64));
          r.blk = static_cast<int32_t *>(dev(z.blk * 4));
          r.blk_n = static_cast<int32_t *>(dev(64));
          if (use_experts) {
            r.pk_slot = static_cast<int32_t *>(dev(Rg * K * 4));
            r.pk_row = static_cast<int32_t *>(dev(Rg * K * 4));
            r.pk_eo = static_cast<int32_t *>(dev(static_cast<size_t>(E) * 8));
          }
          r.h = static_cast<bf16 *>(dev(z.h * 2));
          r.y = static_cast<bf16 *>(dev(z.y * 2));
          r.sgu = static_cast<float *>(dev(z.sgu * 4));
          r.sh = static_cast<bf16 *>(dev(z.sh * 2));
          r.sy = static_cast<float *>(dev(z.sy * 4));
          r.da8.q = static_cast<int8_t *>(dev(da8_q_bytes(Rg, PR)));
          r.da8.s = static_cast<float *>(dev(da8_s_bytes(Rg, PR)));
          if (resident) {
            T.hot = cards_[c]->tab;
            continue;
          }
          std::vector<const uint8_t *> hot(static_cast<size_t>(M) * E, nullptr);
          for (int m = cfg_.first_layer; m < cfg_.layer_end(); ++m)
            for (int e = 0; e < E && cfg_.owns(m); ++e)
              if (experts_->hot(m, e)) hot[static_cast<size_t>(m) * E + e] = experts_->card_blob(m, e, c);
          T.hot = static_cast<const uint8_t **>(dev(hot.size() * 8));
          q.memcpy(T.hot, hot.data(), hot.size() * 8).wait();
          const size_t tb = static_cast<size_t>(grp->pieces_max) * E * 8;
          T.tab = static_cast<const uint8_t **>(dev(tb));
          T.tab_host = static_cast<const uint8_t **>(pin(tb));
          for (int h = 0; h < 2; ++h) {
            T.vram[h] = static_cast<uint8_t *>(dev(static_cast<size_t>(slots) * grp->stride));
            T.pin[h] = static_cast<uint8_t *>(pin(static_cast<size_t>(slots) * grp->stride));
          }
          T.cold.reserve(static_cast<size_t>(E));
        }
        size_t wire_used = 0;
        const ResidentWireSlabPlan ws_plan =
            resident ? plan_resident_wire_and_slab(G, cap, k::kPairRows, wire_unit, ring, bspec) : ResidentWireSlabPlan{};
        const size_t want_wire_room = resident ? ws_plan.wire_room : cplan.wire_room;
        if (wire_eligible && want_wire_room > 0) {
          wire_used = grp->setup_wire(*this, want_wire_room);
          dev_bytes += wire_used;
        }
        const size_t slab_room = resident
                                     ? (ring > wire_used ? ring - wire_used : 0)
                                     : (ring > (wire_used + cplan.ring_bytes) ? ring - wire_used - cplan.ring_bytes : 0);
        batch_state.layout = fit_prefill_batch(G, cap, slab_room, bspec);
        if (batch_state.layout.total_bytes > 0) {
          for (int c = 0; c < nc_; ++c) {
            void *p = fab_.alloc(static_cast<size_t>(c), batch_state.layout.total_bytes);
            grp->card[c].mem.push_back(p);
            batch_state.slab[c] = static_cast<uint8_t *>(p);
          }
          dev_bytes += batch_state.layout.total_bytes;
          // Place the cross-layer 4-row CSA union cache in the unused slab tail [csa_peak_bytes .. total_bytes)
          // for 0 B extra VRAM on TP8/PP2-Stage0, or in spare ring headroom on eng_rows==0 stages (PP2-Stage1).
          const CsaUnionLayout u_lay = plan_csa_union_cache(G, cs.top_k, 4);
          if (u_lay.total_bytes > 0) {
            const size_t u_off = prefill_align256(batch_state.layout.csa_peak_bytes);
            if (batch_state.layout.total_bytes >= u_off + u_lay.total_bytes) {
              batch_state.union_layout = u_lay;
              batch_state.union_aliased = true;
              for (int c = 0; c < nc_; ++c) batch_state.union_buf[c] = batch_state.slab[c] + u_off;
              if (u_off > batch_state.layout.idx_score_off)
                batch_state.layout.idx_score_bytes =
                    std::min(batch_state.layout.idx_score_bytes, u_off - batch_state.layout.idx_score_off);
            } else if (slab_room >= batch_state.layout.total_bytes + u_lay.total_bytes) {
              batch_state.union_layout = u_lay;
              batch_state.union_aliased = false;
              for (int c = 0; c < nc_; ++c) {
                void *p = fab_.alloc(static_cast<size_t>(c), u_lay.total_bytes);
                grp->card[c].mem.push_back(p);
                batch_state.union_buf[c] = static_cast<uint8_t *>(p);
              }
              dev_bytes += u_lay.total_bytes;
            }
          }
          // Shared pinned host USM staging for TP-sharded CSA index scoring allgather (0 B VRAM, 0 cross-socket writes).
          if (nc_ > 1) {
            auto host_stage = [&](size_t bytes) {
              void *p = fab_.alloc_host(bytes);
              std::memset(p, 0, bytes);
              grp->card[0].mem.push_back(p);
              pin_bytes += bytes;
              return static_cast<int32_t *>(p);
            };
            batch_state.idx_host_ids = host_stage(Rg * static_cast<size_t>(cs.top_k) * sizeof(int32_t));
            batch_state.idx_host_n = host_stage(Rg * sizeof(int32_t));
            if (cs.cand_src >= 0 && cfg_.needs_index_sel(cs.cand_src)) {
              batch_state.idx_host_blocks = host_stage(Rg * static_cast<size_t>(cs.cand_blocks) * sizeof(int32_t));
              batch_state.idx_host_nblocks = host_stage(Rg * sizeof(int32_t));
            }
            // The first copy from a peer's buffer maps it and can wait for the owner's queue. Run one exchange of each
            // selection here, one card at a time on idle queues, before any submitter thread starts.
            for (int c = 0; c < nc_; ++c) fab_.compute(static_cast<size_t>(c)).wait();
            for (const int l : cfg_.index_sources) {
              const size_t ls = static_cast<size_t>(l);
              if (!cfg_.needs_index_sel(l) || !batch_state.sel_layer[0][ls].ids) continue;
              for (const bool stage : {true, false})
                for (int c = 0; c < nc_; ++c) {
                  auto &q = fab_.compute(static_cast<size_t>(c));
                  const auto g = index_gather(batch_state, cs, nc_, c, ls, 0, cap, l == cs.cand_src);
                  if (stage) k::csa_index_gather_stage(q, g);
                  else k::csa_index_gather(q, g);
                  q.wait();
                }
            }
          }
        }
        gst_.ring_bytes = 2 * static_cast<size_t>(slots) * grp->stride;
        char b[640];
        std::snprintf(b, sizeof b,
                      "; stream on: ring 2 x %d blobs of %.2f MiB per card (%.1f MiB; stream VRAM %.1f MiB of the %.2f GiB kept from the hot set), "
                      "pass %d rows (%s), csa batch %d, engram batch %d, reduction capacity %d rows, copies on the %s, "
                      "a layer streams when its cold pairs >= %.1f x its cold experts%s",
                      slots, static_cast<double>(grp->stride) / 1048576.0,
                      static_cast<double>(gst_.ring_bytes) / 1048576.0, static_cast<double>(dev_bytes - dev0) / 1048576.0,
                      static_cast<double>(stream_reserve_) / 1073741824.0, PR,
                      use_experts ? "expert passes" : "row passes", batch_state.layout.csa_rows,
                      batch_state.layout.eng_rows, grp->fold * k::kPairRows,
                      grp->overlap ? "copy engine (overlap)" : "compute queue", grp->ratio,
                      grp->rehot ? ", hot tables rebuilt at each group call (live exchange)" : "");
        stream_note = resident ? "; stream on (resident experts, grouped XMX), pass " + std::to_string(PR) +
                                 " rows, csa batch " + std::to_string(batch_state.layout.csa_rows) +
                                 ", engram batch " + std::to_string(batch_state.layout.eng_rows) +
                                 ", reduction capacity " + std::to_string(grp->fold * k::kPairRows) + " rows"
                               : b;
      }
    }
    char hb[160];
    std::snprintf(hb, sizeof hb, "; hot set %.2f / %.2f GiB per card", static_cast<double>(ls_.hot_bytes[0]) / 1073741824.0,
                  static_cast<double>(ls_.hot_bytes[nc_ > 1 ? 1 : 0]) / 1073741824.0);
    stream_note += hb;
  }
  if (resident && !grp->stream) {
    ls_.prompt_group = "off (resident experts)" + stream_note;
    group_ = std::move(grp);
    release_group();
    return;
  }
  if (embeds() || table_) {
    grp->ids = static_cast<int32_t *>(fab_.alloc_host(Rg * sizeof(int32_t)));
    pin_bytes += Rg * sizeof(int32_t);
    const size_t eng_bytes = Rg * eng_stage_row_bytes;
    grp->eng = static_cast<uint16_t *>(fab_.alloc_host(eng_bytes));
    std::memset(grp->eng, 0, eng_bytes);
    pin_bytes += eng_bytes;
  }
  const size_t seg_bytes = std::max<size_t>(4096, NC * k::kSegRec * 4);
  grp->seg_host = static_cast<int32_t *>(fab_.alloc_host(seg_bytes));
  std::memset(grp->seg_host, 0, seg_bytes);
  pin_bytes += seg_bytes;
  if (kWireLeavesComputeEngine && resident && nc_ == 8 && G > kPrefillHalf && grp->fold > 1 && batch_state.layout.csa_rows >= cap) {
    try {
      for (int c = 0; c < nc_; ++c)
        batch_state.wire_q[c] = std::make_unique<sycl::queue>(fab_.card_context(c), fab_.device(c), Fabric::queue_props(fab_.profiling()));
    } catch (const sycl::exception &) {
      // All ranks must use the same schedule.
      for (auto &side : batch_state.wire_q) side.reset();
    }
  }
  // The BF16 attention gather: the socket mates' attn_output_b slices for as many layers as the free VRAM holds, and the
  // row exchange's inboxes. Its sums keep the standard path's bits only with the BF16 third hop. Only the resident layers of
  // a group with cold experts run them.
  std::string gather_note;
  if (nc_ == 8 && grp->stream) {
    const bool exact = grp->fold == kPrefillWireMaxFold && batch_state.layout.csa_rows >= cap && kv_fmt_ == k::CsaKvFmt::bf16 &&
                       util::env_unless_zero("XEN_WIRE_HOP3_BF16");
    const int want = exact ? env_int("XEN_DS_ATTN_GATHER_LAYERS", cfg_.layer_end()) : 0;
    const int width = cfg_.o_width() / nc_, batch = batch_state.layout.csa_rows;
    MateObRoom room;
    room.cards = nc_, room.int8_dense = opt_.dense_bytes == 1;
    while (room.resident_layers < cfg_.layer_end() && (!cpu_on_ || experts_->layer_all_resident(room.resident_layers))) ++room.resident_layers;
    room.floor_bytes = static_cast<int64_t>(floor_gib * 1073741824.0);
    room.exchange_bytes = static_cast<int64_t>(k::socket_row_scatter_words(batch, width) * sizeof(uint32_t));
    double left = free_min;
    for (int c = 0; left >= 0 && c < nc_; ++c) left = std::min(left, free_gib(c));
    // The reading can miss buffers that no launch has touched yet: count the group's bytes against the first reading too.
    if (left >= 0)
      room.free_bytes = std::max<int64_t>(0, std::min(static_cast<int64_t>(left * 1073741824.0),
                                                      static_cast<int64_t>(free_min * 1073741824.0) - static_cast<int64_t>(dev_bytes)));
    const int layers = std::clamp(want, 0, mate_ob_layers(cfg_, room));
    size_t copies = 0;
    if (layers > 0) {
      grp->setup_row_mail(*this, k::socket_row_scatter_words(batch, width));
      sets_->csa.copy_mate_ob(fab_, layers, [&](int c, size_t bytes) {
        void *p = fab_.alloc(static_cast<size_t>(c), bytes);
        grp->card[c].mem.push_back(p);
        copies += c == 0 ? bytes : 0;
        return p;
      });
      copies += static_cast<size_t>(room.exchange_bytes);
      dev_bytes += copies;
    }
    char g[160];
    std::snprintf(g, sizeof g, "; bf16-attn-gather layers %d of %d (%.1f MiB per card, %.2f GiB free before it)", layers, cfg_.layer_end(),
                  static_cast<double>(copies) / 1048576.0, room.free_bytes < 0 ? -1.0 : static_cast<double>(room.free_bytes) / 1073741824.0);
    gather_note = g;
  }
  if (!sets_->csa.whole.empty()) {
    const int batch = batch_state.layout.csa_rows;
    // A quarter of a batch's rows with four times the heads fills the batch's scratch exactly.
    if (grp->stream && batch >= OwnRows::kMin && batch % (OwnRows::kRanks * OwnRows::kBlock) == 0 && kv_fmt_ == k::CsaKvFmt::bf16) {
      const size_t words = k::socket_row_gather_words(OwnRows{batch}.per(), H);
      grp->setup_row_mail(*this, words);
      dev_bytes += words * sizeof(uint32_t);
      const auto layers = std::ranges::count_if(sets_->csa.whole[0], [](const k::CsaWeights &w) { return w.qb.w != nullptr; });
      gather_note = "; own attention rows in " + std::to_string(layers) + " layers, groups of " + std::to_string(OwnRows::kMin) + " to " + std::to_string(batch) + " rows";
    } else {
      gather_note = "; own attention rows OFF (the group has no batched attention of a multiple of 64 rows)";
    }
  }
  gst_.dev_bytes = dev_bytes, gst_.pinned_bytes = pin_bytes;
  group_rows_ = G;
  {
    std::lock_guard<std::mutex> lk(g_batch_mu);
    g_batch_state[grp.get()] = std::move(batch_state);
  }
  group_ = std::move(grp);
  char b[256];
  std::snprintf(b, sizeof b, "on: %d rows (%d steps of %d), VRAM %zu bytes per card (group cap %.0f MiB), pinned host %zu bytes%s", G, G / cap, cap,
                dev_bytes, static_cast<double>(budget) / 1048576.0, pin_bytes, resident ? " shared" : " on card 0 including shared buffers");
  ls_.prompt_group = b + floor_note + stream_note + gather_note;
  std::fprintf(stderr, "deepseek41: prompt group %s\n", ls_.prompt_group.c_str());
}

void Model::release_group() {
  if (!group_) return;
  GroupBatchState retired;
  {
    std::lock_guard<std::mutex> lk(g_batch_mu);
    if (auto it = g_batch_state.find(group_.get()); it != g_batch_state.end()) {
      retired = std::move(it->second);
      g_batch_state.erase(it);
    }
    g_skip_target.erase(this);
  }
  for (int c = 0; c < nc_; ++c) fab_.compute(static_cast<size_t>(c)).wait();
  // A submission exception can leave the final wire event unjoined.
  for (auto &side : retired.wire_q) if (side) side->wait();
  for (auto &P : group_->card) {
    if (P.eng_queue) P.eng_queue->wait();
    for (void *p : P.mem) fab_.release(p);
  }
  sets_->csa.mate_ob.clear();  // the copies were in P.mem
  if (group_->seg_host) fab_.release(group_->seg_host);
  if (group_->ids) fab_.release(group_->ids);
  if (group_->eng) fab_.release(group_->eng);
  group_.reset();
  group_rows_ = 0;
}

// One MoE layer of the stream path (glm53's stream_layer, without FEW), after pass A (the queues are idle): per card, the
// hot experts' call (with the shared expert), then the cold experts in ring pieces: the pool fills the pinned half, the
// card copies it to its VRAM half and runs the piece's call. The pool fills piece k + 1 while the card copies and
// computes piece k. Host waits only, each bounded (kGroupWaitMs); no wait between the cards. In the batched pass each
// card's calls go out from its own submitter thread, so the last card does not start behind the launches of the others.
void Model::stream_layer(int m, int n) {
  Group &G = *group_;
  Sets &S = *sets_;
  const int E = cfg_.experts, slots = G.slots;
  const size_t stride = G.stride;
  int row0 = 0;
  CardCrew *crew = nullptr;
  double unused[2] = {}, *fill_wait = &unused[0], *card_wait = &unused[1];
  {
    std::lock_guard<std::mutex> lk(g_batch_mu);
    if (auto it = g_batch_state.find(&G); it != g_batch_state.end()) {
      GroupBatchState &b = it->second;
      row0 = b.stream_row0, crew = b.crew;
      fill_wait = &b.stream_fill_wait, card_wait = &b.stream_card_wait;
      *fill_wait = *card_wait = 0;
    }
  }
  const size_t row_off = static_cast<size_t>(row0) * static_cast<size_t>(cfg_.hidden);
  using clk = std::chrono::steady_clock;
  auto timed = [](double *ms, auto &&wait) {  // host thread only
    const auto t = clk::now();
    wait();
    *ms += std::chrono::duration<double, std::milli>(clk::now() - t).count();
  };
  auto cards = [&](const std::function<void(int)> &fn) {
    if (crew) return crew->run(fn);
    for (int c = 0; c < nc_; ++c) fn(c);
  };
  auto wait_ev = [&](sycl::event &e) {
    const auto end = clk::now() + std::chrono::milliseconds(kGroupWaitMs);
    while (e.get_info<sycl::info::event::command_execution_status>() != sycl::info::event_command_status::complete) {
      if (clk::now() > end) throw std::runtime_error("deepseek41 model: a prompt stream copy took longer than " + std::to_string(kGroupWaitMs) + " ms");
      std::this_thread::yield();
    }
  };
  int np[kMaxCards] = {}, most = 0;
  for (int c = 0; c < nc_; ++c) np[c] = (static_cast<int>(G.st[c].cold.size()) + slots - 1) / slots, most = std::max(most, np[c]);
  if (most > G.pieces_max) throw std::logic_error("deepseek41 model: prompt stream: more pieces than tables");
  auto piece_n = [&](int c, int k) { return std::min(slots, static_cast<int>(G.st[c].cold.size()) - k * slots); };
  auto start = [&](int c, int k) {
    Group::StreamCard &T = G.st[c];
    T.fill.n = piece_n(c, k), T.fill.handle = T.cold.data() + static_cast<size_t>(k) * slots, T.fill.ring = T.pin[k & 1], T.fill.stride = stride;
    cpu_pool_[static_cast<size_t>(c)]->start_fill(T.fill);
  };
  for (int c = 0; c < nc_; ++c)
    if (np[c] > 0) start(c, 0);
  cards([&](int c) {  // the hot experts and the shared expert, while the pools fill piece 0
    Group::StreamCard &T = G.st[c];
    auto &q = fab_.compute(static_cast<size_t>(c));
    const auto shape = S.moe.shape_of(c);
    k::MoeWeights w = S.moe.w[static_cast<size_t>(c)][static_cast<size_t>(m)];
    w.blobs = T.hot + static_cast<size_t>(m) * E, w.cold = nullptr;
    const bf16 *x_in = G.card[c].x + row_off;
    float *yf_out = T.yf + row_off;
    T.rsc.mark_stage(k::MoeRowsStage::other);  // the host's wait for pass A and the cold list
    k::moe_rows_picks(q, shape, n, std::min(n, G.pass_rows), x_in, T.ids, T.topw, w, T.rsc, yf_out, false, nullptr);
    shared_expert_add_subpass(q, shape, n, x_in, w, T.rsc, G.pass_rows, T.sg, yf_out);
  });
  // piece k's table (pinned host): each of its experts -> its blob in VRAM half k & 1
  auto piece_tab = [&](int c, int k) {
    Group::StreamCard &T = G.st[c];
    const int pn = piece_n(c, k), h = k & 1;
    const uint8_t **tab = T.tab_host + static_cast<size_t>(k) * E;
    std::fill(tab, tab + E, nullptr);
    for (int i = 0; i < pn; ++i) {
      const uint64_t hd = T.cold[static_cast<size_t>(k) * slots + i];
      const int e = static_cast<int>(hd & 0xffffffffu);
      if (static_cast<int>((hd >> 32) & 0x7fffffffu) != m || e < 0 || e >= E) throw std::logic_error("deepseek41 model: prompt stream: a handle of another layer");
      tab[e] = T.vram[h] + static_cast<size_t>(i) * stride;
    }
    return tab;
  };
  // piece k's call on the compute queue (after its table's copy)
  auto piece_call = [&](int c, int k, const uint8_t **tab) {
    Group::StreamCard &T = G.st[c];
    auto &q = fab_.compute(static_cast<size_t>(c));
    q.memcpy(T.tab + static_cast<size_t>(k) * E, tab, static_cast<size_t>(E) * 8);
    k::MoeWeights w = S.moe.w[static_cast<size_t>(c)][static_cast<size_t>(m)];
    w.blobs = T.tab + static_cast<size_t>(k) * E, w.cold = nullptr;
    T.rsc.mark_stage(k::MoeRowsStage::other);  // the piece's fill wait and copies
    k::moe_rows_picks(q, S.moe.shape_of(c), n, std::min(n, G.pass_rows), G.card[c].x + row_off, T.ids, T.topw, w,
                      T.rsc, T.yf + row_off, true);
    if (c == 0) gst_.streamed += static_cast<uint64_t>(piece_n(c, k)), gst_.stream_bytes += static_cast<uint64_t>(piece_n(c, k)) * stride;
  };
  if (G.overlap) {
    // The copies run on the card's copy engine. It has one command list: a new copy waits until the last one is done, so
    // the host checks that first (bounded). Piece k (ring half h = k & 1): its copy needs the pool's fill of k and the
    // call of piece k - 2 (that call read vram[h]); its call needs the copy, which the host sees done before the submit.
    auto wait_copy = [&](int c) {
      l0::Queue &cq = fab_.copy(static_cast<size_t>(c));
      const auto end = clk::now() + std::chrono::milliseconds(kGroupWaitMs);
      while (!cq.done()) {
        if (clk::now() > end) throw std::runtime_error("deepseek41 model: a prompt stream copy (copy engine) took longer than " + std::to_string(kGroupWaitMs) + " ms");
        std::this_thread::yield();
      }
    };
    for (int k = 0; k < most; ++k) {
      timed(fill_wait, [&] {
        for (int c = 0; c < nc_; ++c)
          if (k < np[c]) cpu_pool_[static_cast<size_t>(c)]->wait_fill(kGroupWaitMs);
      });
      for (int c = 0; c < nc_; ++c) {
        if (k >= np[c]) continue;
        Group::StreamCard &T = G.st[c];
        const int h = k & 1;
        timed(card_wait, [&] {
          wait_ev(T.cmp[h]);  // piece k - 2's call is done with vram[h]
          wait_copy(c);       // piece k - 1's copy is done: pin[h ^ 1] is free
        });
        fab_.copy(static_cast<size_t>(c)).copy(T.vram[h], T.pin[h], static_cast<size_t>(piece_n(c, k)) * stride, false);
        if (k + 1 < np[c]) start(c, k + 1);
      }
      timed(card_wait, [&] {
        for (int c = 0; c < nc_; ++c)
          if (k < np[c]) wait_copy(c);  // piece k is in vram[k & 1]
      });
      cards([&](int c) {
        if (k >= np[c]) return;
        piece_call(c, k, piece_tab(c, k));
        G.st[c].cmp[k & 1] = fab_.compute(static_cast<size_t>(c)).ext_oneapi_submit_barrier();
      });
    }
    return;
  }
  for (int k = 0; k < most; ++k) {
    timed(fill_wait, [&] {
      for (int c = 0; c < nc_; ++c)
        if (k < np[c]) cpu_pool_[static_cast<size_t>(c)]->wait_fill(kGroupWaitMs);
    });
    cards([&](int c) {
      if (k >= np[c]) return;
      Group::StreamCard &T = G.st[c];
      const int h = k & 1;
      const uint8_t **tab = piece_tab(c, k);
      T.dma[h] = fab_.compute(static_cast<size_t>(c)).memcpy(T.vram[h], T.pin[h], static_cast<size_t>(piece_n(c, k)) * stride);
      piece_call(c, k, tab);
    });
    for (int c = 0; c < nc_; ++c)
      if (k + 1 < np[c]) {
        timed(card_wait, [&] { wait_ev(G.st[c].dma[(k + 1) & 1]); });  // piece k - 1's copy out of that pinned half is done
        start(c, k + 1);
      }
  }
}

void Model::note_prompt(int slot, int64_t total, int64_t restored) {
  (void)restored;
  if (slot < 0 || slot >= slots_) return;
  const int64_t end = total > 0 ? std::min(total, cap_) : 0;
  prompt_end_[slot] = (end > pos_[slot]) ? end : 0;
  prompt_skipped_[slot] = false;
  set_skip_target(this, slot, 0);
  if (pp_) pp_->encoder.note_prompt(slot, total, restored);
}

void Model::prompt(const int32_t *tokens, int n, bool all_heads, const std::function<void(int, int)> &each, int slot) {
  if (n < 1) throw std::invalid_argument("deepseek41 model: prompt of 0 tokens");
  if (slot < 0 || slot >= slots_ || pos_[slot] + n > cap_) throw std::invalid_argument("deepseek41 model: invalid prompt slot or length");
  in_prompt_ = true;  // its 1-row steps are not decode steps (XEN_DS_WARM_STOP_DECODE)
  if (experts_) experts_->scan(true);  // the direct cache: the prompt's reads do not evict the decode experts
  struct InPrompt {
    Model &m;
    int slot;
    ~InPrompt() {
      m.in_prompt_ = false;
      if (m.prompt_end_[slot] > 0 && m.pos_[slot] >= m.prompt_end_[slot]) {
        m.prompt_end_[slot] = 0;
        m.prompt_skipped_[slot] = false;
        set_skip_target(&m, slot, 0);
      }
    }
  } in_prompt{*this, slot};
  const int64_t noted = prompt_end_[slot] > pos_[slot] ? prompt_end_[slot] : 0;
  const int64_t scope_end = prompt_skip_target(pos_[slot], n, noted, group_rows_, snap_capacity(), kPrefixAlign, true);
  PromptScope pscope(this, scope_end);
  if (aba_ && group_rows_) return aba_groups(tokens, n, all_heads, each, slot);
  if (pp_ && group_rows_) return pipeline_groups(tokens, n, all_heads, each, slot);
  if (pp_) return pipeline_step(tokens, n, &slot, false, true, all_heads, each);
  if (group_) {
    for (int i = 0; i < n; i += group_rows_) {
      const int g = std::min(group_rows_, n - i);
      const bool last = i + g >= n;
      run_group(tokens + i, g, all_heads, [&](int r, int rows) {
        if (each) each(i + r, rows);
      }, slot, last || all_heads);
    }
    return;
  }
  for (int i = 0; i < n; i += step_cap_) {
    const int rows = std::min(step_cap_, n - i);
    const bool project = all_heads || i + rows >= n;
    run_step(tokens + i, rows, &slot, 0, project);
    if (each && project) each(i, rows);
  }
}

void Model::prefill_group(const int32_t *tokens, int n, bool all_heads, const std::function<void(int, int)> &each, int slot) {
  if (!group_) throw std::logic_error("deepseek41 model: prefill_group without the prompt group pass");
  const int64_t pos_slot = (slot >= 0 && slot < slots_) ? pos_[slot] : 0;
  const int64_t noted = (slot >= 0 && slot < slots_ && prompt_end_[slot] > pos_slot) ? prompt_end_[slot] : 0;
  const int64_t scope_end = prompt_skip_target(pos_slot, n, noted, group_rows_, snap_capacity(), kPrefixAlign, true);
  PromptScope pscope(this, scope_end);
  if (pp_) {
    if (n < 1 || n > group_rows_) throw std::invalid_argument("deepseek41 PP2: invalid group length");
    return aba_ ? aba_groups(tokens, n, all_heads, each, slot) : pipeline_groups(tokens, n, all_heads, each, slot);
  }
  run_group(tokens, n, all_heads, each, slot, true);
}

// The passes of run_group for n rows. batch_csa: the parallel pass also batches the attention, so it can leave out rows.
Model::GroupMode Model::group_mode(int n) const {
  const Group &G = *group_;
  const int cap = step_cap_, NC = (n + cap - 1) / cap;
  GroupMode g;
  // Both resident packs and cold streaming packs (with G.stream + T.yf + T.hsc) use batched CSA,
  // batched Engram, PromptSkipPlan, and folded wire reductions; keep conservative checks for probe profiling.
  g.fast_hw = (opt_.pp2_tp4 || (nc_ == 8 && cards_[0]->pw.quad.dma.on())) && !profiling_ && !part_prof_;
  g.resident = !cpu_on_ && g.fast_hw;
  g.cold_fast = cpu_on_ && g.fast_hw && G.stream && G.st[0].yf != nullptr && G.st[0].hsc.count != nullptr;
  g.chk = env_int("XEN_DS_GROUP_CHECK", (g.resident || g.cold_fast) ? 0 : nc_ >= 4 ? 2 : 1);
  g.drain_b = g.chk > 1 || env_int("XEN_DS_PASSB_DRAIN", !(g.resident || g.cold_fast) && nc_ >= 4 ? 1 : 0) != 0;
  g.parallel = (g.resident || g.cold_fast) && NC > 1 && g.chk == 0 && !g.drain_b && cap == k::row_shape(cap) &&
               cap >= k::kStepRows32 && !(kv_tier_ && kv_tier_->has_cold_pages());
  std::lock_guard<std::mutex> lk(g_batch_mu);
  const auto it = g_batch_state.find(&G);
  g.batch_csa = g.parallel && kv_fmt_ == k::CsaKvFmt::bf16 && it != g_batch_state.end() && it->second.slab[0] &&
                it->second.layout.csa_rows >= cap;
  return g;
}

// The prompt end of run_group's PromptSkipPlan for a call of n rows at pos0. Both groups of the A, B, A layout take this
// model's answer: they must leave out the same rows.
int64_t Model::group_target(int slot, int64_t pos0, int n, bool project) const {
  const int64_t noted = prompt_end_[slot] > pos0 ? prompt_end_[slot] : 0;
  return active_prompt_end(this, prompt_skip_target(pos0, n, noted, group_rows_, snap_capacity(), kPrefixAlign, project));
}

void Model::run_group(const int32_t *tokens, int n, bool all_heads, const std::function<void(int, int)> &each,
                      int slot, bool project) {
  Group &G = *group_;
  if (n < 1 || n > G.rows) throw std::invalid_argument("deepseek41 model: prefill_group takes 1.." + std::to_string(G.rows) + " tokens");
  if (slot < 0 || slot >= slots_) throw std::invalid_argument("deepseek41 model: slot " + std::to_string(slot) + " of " + std::to_string(slots_));
  const int64_t pos0 = pos_[slot];  // the sequence's position at the call
  if (pos0 + n > cap_) throw std::runtime_error("deepseek41 model: the prompt passes the context (" + std::to_string(cap_) + " tokens)");
  for (int r = 0; r < n; ++r)
    if (tokens[r] < 0 || tokens[r] >= cfg_.vocab) throw std::invalid_argument("deepseek41 model: token id outside the vocabulary");
  kv_check_held(slot, pos0, n);
  kv_tier_prepare_write(slot, pos0, n);
  const k::ScopedXgmiKeepalive keepalive(nc_ == 8);
  const auto t_all = std::chrono::steady_clock::now();
  // With the live exchange (XEN_DS_PROMPT_STREAM_XCHG): each card's hot tables as the store places the experts now. The
  // exchange changes the store and the cards' tables only in tick(), at a decode step boundary, and prefill_group calls
  // no tick. (The exchange and the overlap mode also share Fabric::copy: wait_copy waits for a batch in flight.)
  if (G.stream && G.rehot) {
    const int E = cfg_.experts, M = cfg_.moe_layers();
    std::vector<const uint8_t *> hot(static_cast<size_t>(M) * E, nullptr);
    for (int c = 0; c < nc_; ++c) {
      for (int m = cfg_.first_layer; m < cfg_.layer_end(); ++m)  // one part of group A: the other part does the same
        for (int e = 0; e < E; ++e) hot[static_cast<size_t>(m) * E + e] = experts_->hot(m, e) ? experts_->card_blob(m, e, c) : nullptr;
      sycl::event ev = fab_.compute(static_cast<size_t>(c)).memcpy(G.st[c].hot, hot.data(), hot.size() * 8);
      const auto end = std::chrono::steady_clock::now() + std::chrono::milliseconds(kGroupWaitMs);
      while (ev.get_info<sycl::info::event::command_execution_status>() != sycl::info::event_command_status::complete) {
        if (std::chrono::steady_clock::now() > end) throw std::runtime_error("deepseek41 model: the hot table copy took longer than " + std::to_string(kGroupWaitMs) + " ms");
        std::this_thread::yield();
      }
    }
  }
  Sets &S = *sets_;
  auto hs = S.mhc.shape;
  const int L = cfg_.layer_end(), H = cfg_.hidden, cap = step_cap_, NC = (n + cap - 1) / cap;
  const size_t W = hs.width();
  const size_t eng_host_stride = static_cast<size_t>(G.rows) * kEngramDim;
  const size_t eng_dev_stride = static_cast<size_t>(G.rows + std::max(cap, k::kStepRows32)) * kEngramDim;
  const size_t eng_row_bytes = table_ ? table_->row_bytes() : kEngramRowBytes;
  const size_t eng_raw_tok_bytes = static_cast<size_t>(kEngramCols) * eng_row_bytes;
  const size_t eng_raw_host_stride = static_cast<size_t>(G.rows) * eng_raw_tok_bytes;
  const size_t eng_raw_dev_stride = static_cast<size_t>(G.rows + std::max(cap, k::kStepRows32)) * eng_raw_tok_bytes;
  auto rows_of = [&](int ch) { return std::min(cap, n - ch * cap); };
  auto res_of = [&](int c, int ch) { return G.card[c].res + static_cast<size_t>(ch) * cap * W; };
  auto x_of = [&](int c, int ch) { return G.card[c].x + static_cast<size_t>(ch) * cap * H; };
  auto y_of = [&](int c, int ch) { return G.card[c].y + static_cast<size_t>(ch) * cap * H; };
  auto mix_of = [&](int c, int ch) { return G.card[c].mix + static_cast<size_t>(ch) * cap; };
  t_ = StepTimes{};
  prun_.reset();
  enum PfProfCat : int {
    kPfDense = 0,
    kPfCsaIdx = 1,
    kPfCsaAttn = 2,
    kPfEngram = 3,
    kPfMoe = 4,
    kPfWire = 5,
    kPfMhc = 6,
    kPfHead = 7,
    kPfCats = 8,
  };
  const bool pf_prof = fab_.profiling() && !profiling_ && !part_prof_ &&
                       (util::env_flag("XEN_PF_PROFILE") || util::env_int_or("XEN_PROFILE_STEP", 0) > 0);
  constexpr int kPfMoeParts = static_cast<int>(k::MoeRowsStage::count);
  struct PfMark {
    int cat, layer, part;  // part: a MoeRowsStage of kPfMoe
    sycl::event end;
  };
  struct PfWireSpan {
    int layer;
    sycl::event start, end;
  };
  struct PfLayer {
    double ms[kPfCats] = {};
    double moe[kPfMoeParts] = {};  // ms[kPfMoe] by part
    double wire_busy = 0.0, idx_wait = 0.0, submit = 0.0;
    int rows = 0, unique = 0;
    bool pipelined = false;
    // A cold layer's stream path. cold, pieces and fill are card 0's. drain is the host's wait for pass A.
    int cold = 0, pieces = 0;
    double drain = 0.0, stream = 0.0, fill = 0.0, fill_wait = 0.0, card_wait = 0.0;
  };
  std::vector<PfMark> pf_marks;
  std::vector<PfWireSpan> pf_wire;
  std::vector<PfLayer> pf_layers;
  std::shared_ptr<int32_t> pf_ids;  // card 0's picks: [layer][group row][topk]
  const size_t pf_stride = static_cast<size_t>(n) * cfg_.topk;
  if (pf_prof) {
    const size_t layers = static_cast<size_t>(L - cfg_.first_layer);
    pf_marks.reserve(layers * 96 + 16);
    pf_wire.reserve(layers * 4);
    pf_layers.resize(static_cast<size_t>(L));
    pf_ids.reset(static_cast<int32_t *>(fab_.alloc_host(layers * pf_stride * sizeof(int32_t))), [this](int32_t *p) { fab_.release(p); });
  }
  int pf_layer = -1;
  auto pf_mark_at = [&](int cat, int layer, int part = static_cast<int>(k::MoeRowsStage::other)) {
    if (pf_prof) pf_marks.push_back({cat, layer, part, fab_.compute(0).ext_oneapi_submit_barrier()});
  };
  auto pf_mark = [&](int cat) { pf_mark_at(cat, pf_layer); };
  // Card 0's routed experts mark their own parts. The marks split kPfMoe, so the parts add up to it.
  const k::MoeRowsMark pf_moe_part = [&](k::MoeRowsStage s) { pf_mark_at(kPfMoe, pf_layer, static_cast<int>(s)); };
  struct PfMoeGuard {
    k::MoeRowsScratch &rsc;
    ~PfMoeGuard() { rsc.mark = nullptr; }
  } pf_moe_guard{G.st[0].rsc};
  if (pf_prof) G.st[0].rsc.mark = &pf_moe_part;
  // One pinned source per group, valid until the final head wait. The gather
  // writes directly to each card's residual while the host reads Engram rows.
  if (embeds()) std::memcpy(G.ids, tokens, static_cast<size_t>(n) * sizeof(int32_t));
  for (int ch = 0; ch < NC; ++ch) {
    G.seg_host[static_cast<size_t>(ch) * k::kSegRec + k::kSegPos] = static_cast<int32_t>(pos0 + ch * cap);
    G.seg_host[static_cast<size_t>(ch) * k::kSegRec + k::kSegSlot] = slot;
  }
  pf_mark(-1);
  for (int c = 0; c < nc_; ++c) {
    fab_.compute(c).memcpy(G.card[c].seg, G.seg_host, static_cast<size_t>(NC) * k::kSegRec * 4);
    if (embeds()) head_->embed_group(c, G.ids, n, G.card[c].res);
    if (c == 0 && embeds()) pf_mark(kPfHead);
    if (cpu_on_) G.pool[c].chunks = NC, G.pool[c].mail = G.card[c].mail, G.pool[c].x = reinterpret_cast<const uint16_t *>(G.card[c].xh);
  }
  // Taps use absolute positions without segment records, including on PP2 stage 1.
  if (head_->spark) head_->spark->prompt_slot(slot);
  sycl::event uploaded[kEngramLayers][kMaxCards];
  UploadGate upload_gate[kEngramLayers];
  // Engram layer ei uploads behind the routed experts of this layer, where the wire is idle.
  const int upload_first = S.eng.layers.empty() ? -1 : S.eng.layers[0] - 1;
  auto upload_layer = [upload_first](int ei) { return upload_first + ei; };
  const bool raw_gpu = G.card[0].eng != nullptr && step_table() && table_->prewarmed();
  const bool async_eng = n >= 16 || NC > 1;
  auto prepare_raw_layer = [&](int ei) {
    if (!cfg_.owns(S.eng.layers[ei])) return;
    uint8_t *dst_base = reinterpret_cast<uint8_t *>(G.eng) + static_cast<size_t>(ei) * eng_raw_host_stride;
    const int64_t *ids_base = eng_ids_.data();
    const int hw = static_cast<int>(std::thread::hardware_concurrency());
    const int nth = n >= 128 ? std::min({16, std::max(1, hw / 2), std::max(1, n / 64)}) : 1;
    auto copy_range = [&](int r_begin, int r_end) {
      const uint8_t *tbl = table_->table_for_current_cpu();
      for (int r = r_begin; r < r_end; ++r) {
        const int64_t *rids = ids_base + static_cast<size_t>(r) * kEngramRowsPerToken + static_cast<size_t>(ei) * kEngramCols;
        const int64_t *next_rids =
            (r + 1 < r_end) ? (ids_base + static_cast<size_t>(r + 1) * kEngramRowsPerToken + static_cast<size_t>(ei) * kEngramCols)
                            : nullptr;
        uint8_t *out_r = dst_base + static_cast<size_t>(r) * eng_raw_tok_bytes;
        for (int h = 0; h < kEngramCols; ++h) {
          const uint8_t *pf = nullptr;
          if (h + 4 < kEngramCols) pf = tbl + static_cast<size_t>(rids[h + 4]) * eng_row_bytes;
          else if (next_rids) pf = tbl + static_cast<size_t>(next_rids[h + 4 - kEngramCols]) * eng_row_bytes;
          if (pf) {
            __builtin_prefetch(pf, 0, 0);
            if (eng_row_bytes > 128) __builtin_prefetch(pf + 128, 0, 0);
          }
          std::memcpy(out_r + static_cast<size_t>(h) * eng_row_bytes,
                      tbl + static_cast<size_t>(rids[h]) * eng_row_bytes, eng_row_bytes);
        }
      }
    };
    if (nth > 1) {
      std::vector<std::thread> workers;
      workers.reserve(static_cast<size_t>(nth - 1));
      const int chunk = (n + nth - 1) / nth;
      for (int t = 1; t < nth; ++t) {
        const int rb = t * chunk, re = std::min(n, rb + chunk);
        if (rb < re) workers.emplace_back(copy_range, rb, re);
      }
      copy_range(0, std::min(n, chunk));
      for (auto &w : workers) w.join();
    } else {
      copy_range(0, n);
    }
    const size_t nbytes = static_cast<size_t>(n) * eng_raw_tok_bytes;
    for (int c = 0; c < nc_; ++c) {
      auto &p = G.card[c];
      uint8_t *dev_dst = reinterpret_cast<uint8_t *>(p.eng) + static_cast<size_t>(ei) * eng_raw_dev_stride;
      if (async_eng) upload_gate[ei].wait(c);
      uploaded[ei][c] = p.eng_queue->memcpy(dev_dst, dst_base, nbytes);
    }
  };
  std::promise<void> gather_l0_prom;
  std::future<void> gather_l0;
  std::future<void> gather_l1;
  struct GatherGuard {
    std::future<void> &f;
    UploadGate (&gates)[kEngramLayers];
    ~GatherGuard() {
      for (auto &g : gates) g.release();
      if (f.valid()) {
        try { f.get(); } catch (...) {}
      }
    }
  } gather_guard{gather_l1, upload_gate};
  if (raw_gpu) {
    // Overlap Engram ID lookup + split L1/L14 raw block gathers + copy-engine H2D DMA asynchronously behind
    // embed_group / Layer 0 (for L1) and Layers 1..13 (for L14).
    if (async_eng) {
      gather_l0 = gather_l0_prom.get_future();
      gather_l1 = std::async(std::launch::async, [&] {
        try {
          eng_ids_.resize(static_cast<size_t>(n) * kEngramRowsPerToken);
          table_ids(tokens, n, pos0, slot, 0);
          prepare_raw_layer(0);
        } catch (...) {
          gather_l0_prom.set_exception(std::current_exception());
          throw;
        }
        gather_l0_prom.set_value();
        prepare_raw_layer(1);
      });
    } else {
      eng_ids_.resize(static_cast<size_t>(n) * kEngramRowsPerToken);
      table_ids(tokens, n, pos0, slot, 0);
    }
  } else if (step_table()) {
    // Fallback for non-prewarmed or unstaged tables: gather BF16 via table_rows.
    gather_l1 = std::async(NC > 1 ? std::launch::async : std::launch::deferred, [&] {
      auto upload = [&](int ei, int first, int count) {
        if (!cfg_.owns(S.eng.layers[ei])) return;  // truncated trunks have no consumer to fence the copy
        const size_t off = static_cast<size_t>(first) * kEngramDim;
        for (int c = 0; c < nc_; ++c) {
          auto &p = G.card[c];
          uploaded[ei][c] = p.eng_queue->memcpy(p.eng + ei * eng_dev_stride + off, G.eng + ei * eng_host_stride + off,
                                                static_cast<size_t>(count) * kEngramDim * 2);
        }
      };
      const bool stage = G.card[0].eng != nullptr;
      const int batch = stage ? 128 : cap;
      for (int first = 0; first < n; first += batch) {
        const int count = std::min(batch, n - first);
        table_rows(tokens + first, count, pos0 + first, G.eng + static_cast<size_t>(first) * kEngramDim, G.rows, slot);
        if (stage) upload(0, first, count);
      }
      if (stage) upload(1, 0, n);
    });
  }
  uint64_t cold_pairs = 0;
  double ta = 0, tp = 0, tb = 0;
  const auto [fast_hw, resident, cold_fast, parallel, drain_b, batch_csa, chk] = group_mode(n);
  std::vector<uint8_t> resident_layer(static_cast<size_t>(L), 0u);
  for (int l = cfg_.first_layer; l < L; ++l) {
    const bool all_res = !cpu_on_ || (G.stream && G.st[0].rsc.logits != nullptr && experts_ &&
                                      experts_->layer_all_resident(l));
    resident_layer[static_cast<size_t>(l)] = (fast_hw && all_res) ? 1u : 0u;
  }
  bool serve_armed = false;
  GroupBatchState *bstate = nullptr;
  {
    std::lock_guard<std::mutex> lk(g_batch_mu);
    if (auto it = g_batch_state.find(&G); it != g_batch_state.end()) bstate = &it->second;
  }
  // Two queues per card leave no layer part with an idle wire.
  if (!parallel || nc_ != 8 || n < kPrefillHalf || (bstate && bstate->wire_q[0]))
    for (auto &g : upload_gate) g.release();
  int union_src[kMaxCards];
  std::vector<uint8_t> union_valid[kMaxCards];
  for (int c = 0; c < kMaxCards; ++c) {
    union_src[c] = -1;
    if (bstate && bstate->union_buf[c] && bstate->union_layout.qgroups > 0)
      union_valid[c].assign(static_cast<size_t>(bstate->union_layout.qgroups), 0u);
  }
  const int last_state_layer = cfg_.last_state_layer();
  const int64_t noted_end = prompt_end_[slot] > pos0 ? prompt_end_[slot] : 0;
  const int64_t fallback_end = prompt_skip_target(pos0, n, noted_end, G.rows, snap_capacity(), kPrefixAlign, project);
  const int64_t prompt_end = group_end_ >= 0 ? group_end_ : active_prompt_end(this, fallback_end);
  const int spark_tail = (head_->spark || dspark_ || feeds_drafter_) ? DSpark::feature_rows : 0;
  const PromptSkipPlan skip = PromptSkipPlan::make(
      cfg_.layers, last_state_layer, cfg_.window, prompt_end, all_heads,
      group_skip_ && (cfg_.owns(cfg_.layers - 1) || (aba_ && cfg_.owns(last_state_layer))), spark_tail);
  bool skip_used_parallel = false;
  // Each card writes its own entries. each_card joins before the next layer.
  bool input_ready[kMaxCards]{};
  std::optional<sycl::event> wire_tail[kMaxCards];
  // The wire queue's events that the main queue waits for, kept until the queues are idle. The waits then do not depend on
  // when the runtime uses a released event again.
  std::vector<sycl::event> waited[kMaxCards];
  int gather_flips = 0;  // 1: the layers with gathered attention sums made an odd number of wire calls
  if (parallel) {
    hs.rows_cap = n;
    if (k::mhc_part_floats(hs) > static_cast<size_t>(n) * H)
      throw std::logic_error("deepseek41: prompt mixer exceeds the FP32 partial buffer");
  }
  // (failure path only) The first chunk whose block output y holds a NaN on card c, -1 = none: a timed-out take gives
  // NaN words and a chunk reads no later chunk, so it is the chunk of the first failure.
  auto nan_chunk = [&](int c) {
    std::vector<uint16_t> yb(static_cast<size_t>(cap) * H);
    for (int ch = 0; ch < NC; ++ch) {
      const size_t nv = static_cast<size_t>(rows_of(ch)) * H;
      fab_.compute(static_cast<size_t>(c)).memcpy(yb.data(), y_of(c, ch), nv * 2).wait();
      for (size_t i = 0; i < nv; ++i)
        if ((yb[i] & 0x7f80u) == 0x7f80u && (yb[i] & 0x7fu)) return ch;
    }
    return -1;
  };
  auto wire_check = [&](const std::string &where) {
    std::string d;
    for (int c = 0; c < nc_; ++c) {
      const uint32_t *w = cards_[c]->err_host + 16;
      if (w[0] | w[16]) {
        uint32_t hw[k::kWireCapWords] = {};
        d += " card " + std::to_string(c) + ": pair wire " + std::to_string(w[0]) + ", MoE wire " + std::to_string(w[16]) +
             wire_capture_text(c, w, hw) + ", first chunk with a NaN in y " + std::to_string(nan_chunk(c)) + ";";
      }
    }
    if (d.empty()) return;
    for (int c = 0; c < nc_ && cpu_on_; ++c) cpu_pool_[c]->serve_group(nullptr);
    throw std::runtime_error("deepseek41 model: prompt group (" + std::to_string(n) + " rows, " + std::to_string(NC) + " chunks): a mailbox wait timed out in " + where + ":" + d);
  };
  auto finish_b = [&](int layer) {
    if (chk > 1) {
      if (check_queues(false)) wire_check("pass B of layer " + std::to_string(layer));
    } else if (drain_b) {
      head_->wait();
    }
  };
  std::optional<CardCrew> crew;
  if (parallel) crew.emplace(nc_);
  for (int l = cfg_.first_layer; l < L; ++l) {
    pf_layer = l;
    const int m = cfg_.moe_slot(l);
    const int ei = S.eng.index_of(l);
    for (int e = 0; e < kEngramLayers; ++e)
      if (l > upload_layer(e)) upload_gate[e].release();
    if (raw_gpu) {
      if (async_eng) {
        if (ei == 0 && gather_l0.valid()) gather_l0.get();
        else if ((ei == 1 || l == L - 1) && gather_l1.valid()) gather_l1.get();
      } else if (ei >= 0) {
        prepare_raw_layer(ei);
      }
    } else if (gather_l1.valid() && (ei >= 0 || l == L - 1)) {
      gather_l1.get();
    }
    const size_t ls = static_cast<size_t>(l);
    if (m < 0) throw std::logic_error("deepseek41 model: every layer is MoE (Config::moe_slot)");
    // pass A
    auto t0 = std::chrono::steady_clock::now();
    auto attention_input_range = [&](int c, int r0, int rows) {
      auto &q = fab_.compute(c);
      Card &K = *cards_[c];
      const auto &scratch = parallel ? G.st[c].hsc : K.hsc;
      const k::PfA8 *a8 = G.st[c].rsc.da8.on();
      bf16 *res = G.card[c].res + static_cast<size_t>(r0) * W;
      bf16 *x = G.card[c].x + static_cast<size_t>(r0) * H;
      bf16 *y = G.card[c].y + static_cast<size_t>(r0) * H;
      k::MhcMix *mix = G.card[c].mix + static_cast<size_t>(r0);
      const k::MhcMix *prev = l == 0 ? nullptr : mix;
      if (ei >= 0) {
        if (l > cfg_.first_layer) {  // the sender ran the post of the layer before the first one
          k::mhc_post(q, hs, rows, res, y, mix);
          if (c == 0) pf_mark(kPfMhc);
        }
        auto *staged = G.card[c].eng;
        if (staged && (r0 == 0 || parallel)) q.ext_oneapi_submit_barrier({uploaded[ei][c]});
        const bool can_batch_eng = parallel && bstate && bstate->slab[c] && bstate->layout.eng_rows >= cap && rows >= cap;
        if (can_batch_eng) {
          if (bstate->union_aliased) union_src[c] = -1;
          const int eb_cap = bstate->layout.eng_rows;
          float *kv_buf = reinterpret_cast<float *>(bstate->slab[c] + bstate->layout.eng_kv_off);
          bf16 *emb_buf = reinterpret_cast<bf16 *>(bstate->slab[c] + bstate->layout.eng_emb_off);
          const int KV = S.eng.shape.kv_n();
          const auto &ekv = S.eng.w[c][ei].kv;
          const float *gate_w = S.eng.w[c][ei].gate;
          auto table_rows = [&](size_t row_abs, int eb, bf16 *buf) -> const bf16 * {
            const size_t eoff = row_abs * kEngramDim;
            if (raw_gpu) {
              const uint8_t *raw_dev = reinterpret_cast<const uint8_t *>(staged) +
                                       static_cast<size_t>(ei) * eng_raw_dev_stride + row_abs * eng_raw_tok_bytes;
              engram_decode_raw_esimd(q, table_->format(), eb, raw_dev, buf);
              return buf;
            }
            if (staged) return staged + ei * eng_dev_stride + eoff;
            const auto *host = reinterpret_cast<const bf16 *>(G.eng + ei * eng_host_stride + eoff);
            q.memcpy(buf, host, static_cast<size_t>(eb) * kEngramDim * sizeof(bf16));
            return buf;
          };
          // Only the gates need the key columns (4/5 of the projection), and a row has one fp32 gate per stream. So
          // each TP8 card runs the full projection for its own eighth of the rows, the cards sum the gates, and each
          // card projects only the value columns for all rows. A gate crosses the bf16 sum as its 4 bytes: whole
          // numbers up to 255, zero on the 7 other cards, thus exact. The INT8 wire would round them.
          static const bool int8_wire = util::env_is_one("XEN_WIRE_HOP3_INT8");
          const int streams = S.eng.shape.streams, groups = ekv.k / 128;
          const int gate_rows = (rows * streams * 4 + H - 1) / H;
          const int own0 = rows * c / 8, own = rows * (c + 1) / 8 - own0;
          const int kb = std::max(1, eb_cap / 2);
          const size_t gsum_off = prefill_align256(static_cast<size_t>(gate_rows) * H * sizeof(float));
          const size_t work_off = gsum_off + prefill_align256(static_cast<size_t>(gate_rows) * H * sizeof(bf16));
          const size_t key_emb_off = work_off + prefill_align256(static_cast<size_t>(kb) * KV * sizeof(float));
          const size_t val_off = work_off + prefill_align256(static_cast<size_t>(H) * ekv.k);
          const size_t val_emb_off = val_off + prefill_align256(static_cast<size_t>(eb_cap) * H * sizeof(float));
          const size_t emb_row = static_cast<size_t>(kEngramDim) * sizeof(bf16);
          const bool split_gate =
              nc_ == 8 && !int8_wire && rows >= 1024 && gate_rows <= k::kPairRows && ekv.kind == k::DenseKind::i8 &&
              ekv.k == kEngramDim && ekv.k % 128 == 0 && H <= kEngMaxCh16 * 16 * kEngChunk && H % (16 * kEngChunk) == 0 &&
              std::max(key_emb_off + kb * emb_row, val_emb_off + eb_cap * emb_row) <=
                  bstate->layout.eng_emb_off + eb_cap * emb_row;
          if (split_gate) {
            uint8_t *slab = bstate->slab[c];
            float *gpart = reinterpret_cast<float *>(slab);
            bf16 *gsum = reinterpret_cast<bf16 *>(slab + gsum_off);
            float *key_kv = reinterpret_cast<float *>(slab + work_off);
            uint8_t *val_w = slab + work_off;
            float *val = reinterpret_cast<float *>(slab + val_off);
            const int hid = H, C = streams * H, nchunks = H / (16 * kEngChunk);
            const float eps = S.eng.shape.eps, inv_sqrt_h = 1.f / std::sqrt(static_cast<float>(H));
            q.memset(gpart, 0, static_cast<size_t>(gate_rows) * H * sizeof(float));
            for (int off_r = 0; off_r < own; off_r += kb) {
              const int eb = std::min(kb, own - off_r);
              const size_t row_abs = static_cast<size_t>(r0 + own0 + off_r);
              const bf16 *emb = table_rows(row_abs, eb, reinterpret_cast<bf16 *>(slab + key_emb_off));
              k::pf_dense(q, eb, ekv, emb, kEngramDim, k::PfOut{key_kv, nullptr, KV}, a8);
              const bf16 *xres = G.card[c].res + row_abs * W;
              float *gout = gpart + static_cast<size_t>(own0 + off_r) * streams * 4;
              // engram_gate_batch_esimd up to the gate, term for term.
              q.parallel_for(sycl::nd_range<1>(static_cast<size_t>(eb) * streams * 16, 16), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
                esimd::slm_init<16 * 4 * sizeof(float)>();
                const int g = static_cast<int>(it.get_group(0));
                const int row = g / streams, st = g % streams;
                const int lid = static_cast<int>(it.get_local_id(0));
                const float *krow = key_kv + static_cast<size_t>(row) * KV + static_cast<size_t>(st) * hid;
                const float *grow = gate_w + static_cast<size_t>(st) * hid;
                const bf16 *xrow = xres + static_cast<size_t>(row) * C + static_cast<size_t>(st) * hid;
                esimd::simd<float, kEngChunk> sk_v(0.f), sx_v(0.f), sd_v(0.f);
                for (int i = 0; i < nchunks; ++i) {
                  const int off = (i * 16 + lid) * kEngChunk;
                  const esimd::simd<float, kEngChunk> kk = esimd::block_load<float, kEngChunk>(krow + off);
                  const esimd::simd<float, kEngChunk> xv = esimd::block_load<bf16, kEngChunk>(xrow + off);
                  const esimd::simd<float, kEngChunk> gg = esimd::block_load<float, kEngChunk>(grow + off);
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
                if (lid != 0) return;
                esimd::simd<float, 4> tot = esimd::slm_block_load<float, 4>(0u);
#pragma unroll
                for (int i = 1; i < 16; ++i) tot += esimd::slm_block_load<float, 4>(static_cast<uint32_t>(i * 4 * sizeof(float)));
                const float rk = esimd::div_ieee(esimd::simd<float, 1>(1.f),
                                                 esimd::sqrt_ieee(esimd::simd<float, 1>(tot[0] / static_cast<float>(hid) + eps)))[0];
                const float rx = esimd::div_ieee(esimd::simd<float, 1>(1.f),
                                                 esimd::sqrt_ieee(esimd::simd<float, 1>(tot[1] / static_cast<float>(hid) + eps)))[0];
                const float dot = (tot[2] * (rx * rk)) * inv_sqrt_h;
                const float abs_dot = dot < 0.f ? -dot : dot;
                const float mag = esimd::sqrt_ieee(esimd::simd<float, 1>(abs_dot > 1e-6f ? abs_dot : 1e-6f))[0];
                esimd::simd<float, 1> gt = esimd::div_ieee(
                    esimd::simd<float, 1>(1.f),
                    esimd::simd<float, 1>(1.f) + esimd::exp(esimd::simd<float, 1>(dot < 0.f ? mag : -mag)));
                const esimd::simd<uint8_t, 4> bytes = gt.bit_cast_view<uint8_t>();
                const esimd::simd<uint32_t, 4> wide_bytes = bytes;
                const esimd::simd<float, 4> vals = wide_bytes;
                esimd::block_store<float, 4>(gout + static_cast<size_t>(g) * 4, vals);
              });
            }
            // The wide sums before and after this call keep it alone on the step wire, which shares their DMA counters.
            k::pair_reduce(q, gate_rows, H, gpart, &K.pw, pair_parity_, gsum);
            // The value columns end each 128-k group of the packed weights (pack.hpp). One dense matrix of them takes
            // the same GEMM: a column's bits do not depend on the columns beside it.
            const size_t span = static_cast<size_t>(H) * 128 / sizeof(uint64_t);
            const size_t pitch = static_cast<size_t>(KV) * 128 / sizeof(uint64_t);
            const auto *w_src = reinterpret_cast<const uint64_t *>(static_cast<const uint8_t *>(ekv.w) + static_cast<size_t>(C) * 128);
            auto *w_dst = reinterpret_cast<uint64_t *>(val_w);
            q.parallel_for(sycl::range<2>(static_cast<size_t>(groups), span),
                           [=](sycl::id<2> i) { w_dst[i[0] * span + i[1]] = w_src[i[0] * pitch + i[1]]; });
            k::DenseWeights vw = ekv;
            vw.w = val_w;
            vw.scale = ekv.scale + C;
            vw.n = H;
            for (int off_r = 0; off_r < rows; off_r += eb_cap) {
              const int eb = std::min(eb_cap, rows - off_r);
              const size_t row_abs = static_cast<size_t>(r0 + off_r);
              const bf16 *emb = table_rows(row_abs, eb, reinterpret_cast<bf16 *>(slab + val_emb_off));
              k::pf_dense(q, eb, vw, emb, kEngramDim, k::PfOut{val, nullptr, H}, a8);
              bf16 *xres = G.card[c].res + row_abs * W;
              const bf16 *gin = gsum + static_cast<size_t>(off_r) * streams * 4;
              const int cols = H / kEngChunk;
              q.parallel_for(sycl::range<1>(static_cast<size_t>(eb) * cols), [=](sycl::id<1> id) SYCL_ESIMD_KERNEL {
                const int item = static_cast<int>(id[0]), row = item / cols, off = item % cols * kEngChunk;
                const esimd::simd<float, kEngChunk> vv = esimd::block_load<float, kEngChunk>(val + static_cast<size_t>(row) * hid + off);
                for (int st = 0; st < streams; ++st) {
                  const esimd::simd<float, 4> vals = esimd::block_load<bf16, 4>(gin + (static_cast<size_t>(row) * streams + st) * 4);
                  const esimd::simd<uint32_t, 4> wide_bytes = vals;
                  esimd::simd<uint8_t, 4> bytes = wide_bytes;
                  const esimd::simd<float, 1> gt = bytes.bit_cast_view<float>();
                  bf16 *x = xres + static_cast<size_t>(row) * C + static_cast<size_t>(st) * hid + off;
                  const esimd::simd<float, kEngChunk> xx = esimd::block_load<bf16, kEngChunk>(x);
                  const float gf = static_cast<float>(gt[0]);
                  esimd::block_store<bf16, kEngChunk>(x, esimd::simd<bf16, kEngChunk>(xx + vv * gf));
                }
              });
            }
          } else {
            for (int off_r = 0; off_r < rows; off_r += eb_cap) {
              const int eb = std::min(eb_cap, rows - off_r);
              const size_t row_abs = static_cast<size_t>(r0 + off_r);
              const bf16 *emb_src = table_rows(row_abs, eb, emb_buf);
              k::pf_dense(q, eb, ekv, emb_src, kEngramDim, k::PfOut{kv_buf, nullptr, KV}, a8);
              engram_gate_batch(q, S.eng.shape, eb, kv_buf, gate_w, G.card[c].res + row_abs * W);
            }
          }
        } else {
          auto esc = K.esc;
          for (int off_r = 0; off_r < rows; off_r += cap) {
            const int cnt = std::min(cap, rows - off_r);
            const size_t row_abs = static_cast<size_t>(r0 + off_r);
            const size_t eoff = row_abs * kEngramDim;
            if (raw_gpu) {
              const uint8_t *raw_dev = reinterpret_cast<const uint8_t *>(staged) +
                                       static_cast<size_t>(ei) * eng_raw_dev_stride + row_abs * eng_raw_tok_bytes;
              engram_decode_raw_esimd(q, table_->format(), cnt, raw_dev, esc.emb);
            } else if (staged) {
              esc.emb = staged + ei * eng_dev_stride + eoff;
            }
            const auto *host = reinterpret_cast<const bf16 *>(G.eng + ei * eng_host_stride + eoff);
            k::engram_add(q, S.eng.shape, cnt, staged ? nullptr : host, S.eng.w[c][ei], esc,
                          G.card[c].res + row_abs * W);
          }
        }
        if (c == 0) pf_mark(kPfEngram);
      }
      if (l == cfg_.first_layer || ei >= 0)
        k::mhc_pre(q, hs, rows, res, S.mhc.attn[c][ls], scratch, S.mhc.attn_norm[c][ls], x, mix, prev);
      else
        k::mhc_post_pre(q, hs, rows, res, y, S.mhc.attn[c][ls], scratch, S.mhc.attn_norm[c][ls], x, mix, prev);
      if (c == 0) pf_mark(kPfMhc);
    };
    auto attention_input = [&](int c, int ch) {
      attention_input_range(c, ch * cap, parallel ? n : rows_of(ch));
    };
    auto attention = [&](int c, int ch, int parity, float *partial) {
      const int rows = rows_of(ch);
      const int64_t bound = pos0 + static_cast<int64_t>(ch) * cap + rows;
      auto &q = fab_.compute(c);
      Card &K = *cards_[c];
      bf16 *res = res_of(c, ch);
      if (head_->spark && l >= DSpark::first_layer)
        head_->spark->capture(c, l - DSpark::first_layer, rows, static_cast<int>(bound) - rows, nullptr, res);
      if (dspark_ && c == 0) capture(l, rows, static_cast<int>(bound) - rows, res);
      const auto &role = S.csa.shape.layers[ls];
      const bool tier_on = role.ratio > 0 && kv_tier_ && kv_tier_->enabled();
      const k::CsaKv dkv = tier_on ? kv_tier_->kv_for_decode(c, role.kv_src, K.kv[static_cast<size_t>(role.kv_src)]) : k::CsaKv{};
      K.submit_attention(q, cfg_, S.csa, c, l, rows, bound, x_of(c, ch), y_of(c, ch),
                         G.card[c].seg + static_cast<size_t>(ch) * k::kSegRec, G.card[c].sel[ch].data(), 0, parity, partial,
                         nullptr, nullptr, false, tier_on ? &dkv : nullptr);
    };
    auto batched_kv_store_only = [&](int c, int r0, int rows) {
      auto &q = fab_.compute(c);
      Card &K = *cards_[c];
      const auto &cs = S.csa.shape;
      const auto &role = cs.layers[ls];
      const auto &iw = S.csa.iw[c][ls];
      const int bcap = bstate->layout.csa_rows;
      const k::PfA8 *a8 = G.st[c].rsc.da8.on();
      float *yx_buf = reinterpret_cast<float *>(bstate->slab[c] + bstate->layout.yx_off);
      for (int off = 0; off < rows; off += bcap) {
        const int B = std::min(bcap, rows - off);
        const int g_row = r0 + off;
        const bf16 *x_in = G.card[c].x + static_cast<size_t>(g_row) * H;
        k::pf_dense(q, B, iw.x, x_in, H, k::PfOut{yx_buf, nullptr, iw.x.n}, a8);
        if (c == 0) pf_mark(kPfDense);
        csa_store_batch(q, cs, role.ratio, B, static_cast<int>(pos0 + g_row), slot, iw, K.kv[ls], yx_buf);
        if (c == 0) pf_mark(kPfCsaIdx);
      }
    };
    auto batched_csa_range = [&](int c, int prep_start, int out_start, float *yf_base, CardBarrier &idx_barrier,
                                 bool pipeline, bool own_rows, auto &&before_batch, auto &&gather_rows, auto &&after_batch) {
      auto &q = fab_.compute(c);
      auto drain_index = [&] {
        const auto start = std::chrono::steady_clock::now();
        q.wait();
        const bool ok = idx_barrier.arrive_and_wait();
        if (pf_prof && c == 0) pf_layers[ls].idx_wait += ms_since(start);
        return ok;
      };
      Card &K = *cards_[c];
      const auto &cs = S.csa.shape;
      const auto &role = cs.layers[ls];
      const auto &w = S.csa.w[c][ls];
      const k::PfA8 *a8 = G.st[c].rsc.da8.on();
      const int hq = S.csa.tp_of(c).hq(cs);
      const int QR = cs.q_rank;
      const bool comp = role.ratio > 0;
      const bool is_kv = cfg_.is_kv_source(l);
      const bool is_idx = cfg_.is_index_source(l);
      const int cand_l = cs.cand_src;
      const int bcap = bstate->layout.csa_rows;
      uint8_t *slab = bstate->slab[c];
      bf16 *qr_buf = reinterpret_cast<bf16 *>(slab + bstate->layout.qr_off);
      bf16 *win_buf = reinterpret_cast<bf16 *>(slab + bstate->layout.win_off);
      float *ya_buf = reinterpret_cast<float *>(slab + bstate->layout.ya_off);
      float *yx_buf = reinterpret_cast<float *>(slab + bstate->layout.yx_off);
      float *yiq_buf = reinterpret_cast<float *>(slab + bstate->layout.yiq_off);
      float *yq_buf = reinterpret_cast<float *>(slab + bstate->layout.yq_off);
      bf16 *ol_buf = reinterpret_cast<bf16 *>(slab + bstate->layout.ol_off);
      bf16 *oa_buf = reinterpret_cast<bf16 *>(slab + bstate->layout.oa_off);

      // The attention of B_out output rows with the `hq` heads of `w`. y_own null: FP32 partials of this card's heads. Else `w`
      // has all heads, and the finished rows go to y_own.
      auto attend = [&](const k::CsaWeights &w, int hq, int part, bf16 *y_own, int pos_base, int out_local0, int B_out, int g_out0,
                        int pos_out_base, bool reuse, const bf16 *qr_src, const bf16 *win_src, auto &&after_attention) {
        if (B_out > 0) {
          k::pf_dense(q, B_out, w.qb, qr_src + static_cast<size_t>(out_local0) * QR, QR,
                      k::PfOut{yq_buf, nullptr, hq * kCsaL}, a8);
          if (c == 0) pf_mark(kPfDense);
          const bool tier_on = comp && kv_tier_ && kv_tier_->enabled();
          const k::CsaKv dkv = tier_on ? kv_tier_->kv_for_decode(c, role.kv_src, K.kv[static_cast<size_t>(role.kv_src)]) : k::CsaKv{};
          const k::CsaKv *src_kv = comp ? (tier_on ? &dkv : &K.kv[static_cast<size_t>(role.kv_src)]) : nullptr;
          const int sel_src = reuse ? cand_l : role.topk_src;
          const k::CsaSel *src_sel = comp ? &bstate->sel_layer[c][static_cast<size_t>(sel_src)] : nullptr;
          const int ring_rows = K.win[ls].ring_rows > 0 ? K.win[ls].ring_rows : k::kCsaRing;
          const bool sparse_zone = comp && role.ratio > 0 && (pos_out_base + B_out) / role.ratio > cs.top_k;
          const bool can_union_cache = sparse_zone && cs.top_k == 512 && bstate->union_buf[c] != nullptr &&
                                       bstate->union_layout.qgroups > 0 && bstate->union_layout.max_keys == 4 * 512;
          if (can_union_cache) {
            if (union_src[c] != sel_src) {
              std::fill(union_valid[c].begin(), union_valid[c].end(), 0u);
              union_src[c] = sel_src;
            }
            const int lead = std::min(B_out, (4 - (g_out0 & 3)) & 3);
            const int align_start = g_out0 + lead;
            const int align_end = g_out0 + B_out;
            const int full_end = align_end & ~3;
            const int full_rows = full_end > align_start ? full_end - align_start : 0;
            if (full_rows > 0) {
              const auto &ul = bstate->union_layout;
              int32_t *u_ids = reinterpret_cast<int32_t *>(bstate->union_buf[c] + ul.ids_off);
              uint8_t *u_masks = bstate->union_buf[c] + ul.masks_off;
              int32_t *u_counts = reinterpret_cast<int32_t *>(bstate->union_buf[c] + ul.counts_off);
              const int qg0 = align_start / 4;
              const int qg1 = full_end / 4;
              // Build any uncached 4-row Q-groups in contiguous runs once per shared index source.
              for (int qg = qg0; qg < qg1;) {
                if (union_valid[c][static_cast<size_t>(qg)]) {
                  ++qg;
                  continue;
                }
                int run_end = qg + 1;
                while (run_end < qg1 && !union_valid[c][static_cast<size_t>(run_end)]) ++run_end;
                csa_union_merge_esimd(q, cs.top_k, qg, run_end - qg, run_end * 4, *src_sel, u_ids, u_masks, u_counts);
                for (int kq = qg; kq < run_end; ++kq) union_valid[c][static_cast<size_t>(kq)] = 1u;
                qg = run_end;
              }
              if (lead > 0) {
                csa_attn_online_esimd(q, cs, hq, part, comp, role.ratio, lead, pos_out_base, pos_base, slot, ring_rows, w,
                                      K.win[ls].rows, win_src, src_kv, src_sel, g_out0, yq_buf, ol_buf);
              }
              csa_attn_online_esimd(q, cs, hq, part, comp, role.ratio, full_rows, pos_out_base + lead, pos_base, slot,
                                    ring_rows, w, K.win[ls].rows, win_src, src_kv, src_sel, align_start,
                                    yq_buf + static_cast<size_t>(lead) * hq * kCsaL,
                                    ol_buf + static_cast<size_t>(lead) * hq * kCsaL,
                                    u_ids, u_masks, u_counts, ul.max_keys, qg0);
              const int tail = align_end - full_end;
              if (tail > 0) {
                const int tail_off = lead + full_rows;
                csa_attn_online_esimd(q, cs, hq, part, comp, role.ratio, tail, pos_out_base + tail_off, pos_base, slot,
                                      ring_rows, w, K.win[ls].rows, win_src, src_kv, src_sel, full_end,
                                      yq_buf + static_cast<size_t>(tail_off) * hq * kCsaL,
                                      ol_buf + static_cast<size_t>(tail_off) * hq * kCsaL);
              }
            } else {
              csa_attn_online_esimd(q, cs, hq, part, comp, role.ratio, B_out, pos_out_base, pos_base, slot, ring_rows, w,
                                    K.win[ls].rows, win_src, src_kv, src_sel, g_out0, yq_buf, ol_buf);
            }
          } else {
            csa_attn_online_esimd(q, cs, hq, part, comp, role.ratio, B_out, pos_out_base, pos_base, slot, ring_rows, w,
                                  K.win[ls].rows, win_src, src_kv, src_sel, g_out0, yq_buf, ol_buf);
          }
          if (c == 0) pf_mark(kPfCsaAttn);
          after_attention();
          if (hq == kCsaG) {
            k::pf_dense(q, B_out, w.oa, ol_buf, hq * kCsaL, k::PfOut{nullptr, oa_buf, w.oa.n}, a8);
          } else {
            csa_woa_batch_esimd(q, B_out, w.oa, cs.o_rank, ol_buf, hq * kCsaL, oa_buf, a8);
          }
          if (y_own) {
            k::pf_dense(q, B_out, w.ob, oa_buf, w.oa.n, k::PfOut{nullptr, y_own, H}, a8);
          } else if (const RowGather *own = gather_rows(g_out0, B_out, oa_buf, w.oa.n, ol_buf)) {
            // This card's rows of the four attn_output_a buffers of its socket, each through its card's slice.
            k::pf_dense_slices(q, own->own(), S.csa.mate_ob[static_cast<size_t>(c)][ls], ol_buf, w.oa.n,
                               k::PfOut{yf_base + static_cast<size_t>(own->part) * H, nullptr, H}, *a8);
          } else {
            k::pf_dense(q, B_out, w.ob, oa_buf, w.oa.n,
                        k::PfOut{yf_base + static_cast<size_t>(g_out0) * H, nullptr, H}, a8);
          }
          if (c == 0) pf_mark(kPfDense);
        }
      };
      auto run_csa_attn_out = [&](int b0, int B, int pos_base, int out_local0, int B_out, int g_out0, int pos_out_base,
                                  bool reuse, const bf16 *qr_src, const bf16 *win_src) {
        // Commit the newest window rows into the persistent slot ring after attention read old positions.
        bool committed = false;
        auto commit = [&] {
          if (!std::exchange(committed, true)) csa_win_commit(q, B, pos_base, slot, K.win[ls].ring_rows, win_src, K.win[ls].rows);
        };
        // A TP4 group's attn_output_a (4 KiB a row at slab offset 0) covers the window rows of a batch of more than about 800
        // rows (they start at 2.5 KiB a row). So commit them before it. The one-split PP2 keeps its old order, which saves
        // the covered rows: its results stay as they were. TP8 writes 2 KiB a row and has no overlap.
        auto before_oa = [&] {
          if (aba_ || own_rows) commit();
        };
        if (own_rows && B_out > 0) {
          const OwnRows rows{B_out};
          const int first = rows.first(c);
          bf16 *y = G.card[c].y + static_cast<size_t>(g_out0) * H;
          attend(S.csa.whole[c][ls], cs.heads, 0, y + static_cast<size_t>(first) * H, pos_base, out_local0 + first, rows.count(c),
                 g_out0 + first, pos_out_base + first, reuse, qr_src, win_src, before_oa);
          const auto &wire = cards_[c]->pw;
          k::socket_row_gather(q, B_out, rows.per(), H, y, G.row_mail[c], G.row_mail_slot, wire.error, wire.wait_cycles);
          if (c == 0) pf_mark(kPfWire);
        } else {
          attend(w, hq, c, nullptr, pos_base, out_local0, B_out, g_out0, pos_out_base, reuse, qr_src, win_src, before_oa);
        }
        commit();
        if (c == 0) pf_mark(kPfCsaAttn);
        after_batch(b0 + B);
      };

      // Score and select [idx_g0 .. idx_g0 + idx_rows) on this rank into out_sel.
      auto run_idx_score_select = [&](const k::CsaIndexWeights &iw, int idx_rows, int idx_pos0, int idx_g0,
                                      int sel_bound, bool is_cand_src, const float *yx_out, const bf16 *qr_in,
                                      const k::CsaSel &out_sel, const k::CsaSel *cand_sel) {
        k::pf_dense(q, idx_rows, iw.iqb, qr_in, QR, k::PfOut{yiq_buf, nullptr, kCsaIH * kCsaID}, a8);
        if (c == 0) pf_mark(kPfDense);
        const int xw = is_kv ? (role.ratio == 2 ? 2 * kCsaL : kCsaL) : 0;
        const bool chunked = sel_bound > kCsaDirectMax;
        const int dyn_stride = k::csa_score_stride(sel_bound);
        const size_t need_score_bytes = static_cast<size_t>(idx_rows) * static_cast<size_t>(dyn_stride) * sizeof(uint32_t);
        if (!chunked && bstate->layout.idx_score_bytes >= need_score_bytes) {
          k::CsaIndexScratch isc_batch = K.isc;
          isc_batch.cnt = reinterpret_cast<int32_t *>(slab + bstate->layout.idx_cnt_off);
          isc_batch.score = reinterpret_cast<uint32_t *>(slab + bstate->layout.idx_score_off);
          isc_batch.score_stride = dyn_stride;
          csa_score_sub_esimd(q, role.ratio, idx_rows, idx_pos0, slot, iw.x.n, xw, sel_bound, cs.cand_blocks,
                              yx_out, yiq_buf, iw.rope, K.kv[static_cast<size_t>(role.kv_src)], cand_sel, idx_g0, isc_batch);
          csa_select_sub(q, role.ratio, idx_rows, idx_pos0, true, is_cand_src, cs.cand_blocks,
                         idx_g0, out_sel, cand_sel, isc_batch);
        } else {
          for (int s0 = 0; s0 < idx_rows; s0 += k::kStepRows32) {
            const int sb = std::min(k::kStepRows32, idx_rows - s0);
            csa_score_sub_esimd(q, role.ratio, sb, idx_pos0 + s0, slot, iw.x.n, xw, sel_bound, cs.cand_blocks,
                                yx_out + static_cast<size_t>(s0) * iw.x.n,
                                yiq_buf + static_cast<size_t>(s0) * kCsaIH * kCsaID,
                                iw.rope, K.kv[static_cast<size_t>(role.kv_src)], cand_sel, idx_g0 + s0, K.isc);
            if (!chunked || is_cand_src) {
              csa_select_sub(q, role.ratio, sb, idx_pos0 + s0, !chunked, is_cand_src, cs.cand_blocks,
                             idx_g0 + s0, out_sel, cand_sel, K.isc);
            }
            if (chunked) {
              k::QsaScratch qs;
              qs.cand_key = K.isc.cand_key;
              qs.cand_id = K.isc.cand_id;
              qs.cand_n = K.isc.cand_n;
              qs.sel = out_sel.ids + static_cast<size_t>(idx_g0 + s0) * cs.top_k;
              qs.sel_n = out_sel.n + (idx_g0 + s0);
              k::qsa_select(q, sb, K.isc.score, K.isc.score_stride, K.isc.cnt, sel_bound, qs);
            }
          }
        }
      };

      // Multi-subbatch TP-sharded index layers: batch ALL 4K/8K rows through Phase I (Wa+prep into dead G.card[c].y,
      // KV store, and this rank's contiguous index shard + async D2H), then execute ONE single q.wait() + idx_barrier
      // per index layer instead of 4-8 per-1K drains, followed by Phase II (Wqb + online attention + Woa/Wob).
      const int total_prep = n - prep_start;
      const int total_out = std::max(0, n - out_start);
      const int64_t end_bound = pos0 + n;
      const bool reuse_all = comp && cand_l >= 0 && role.topk_src > cand_l &&
                             cs.layers[cand_l].ratio == role.ratio && end_bound / role.ratio <= cs.top_k;
      const bool is_cand_src = l == cand_l;
      const bool is_cand_use = cand_l >= 0 && cand_l < l;
      const bool scored_any = is_idx && !reuse_all && total_out > 0 && static_cast<int>(end_bound / role.ratio) > k::kCsaTopK;
      const bool can_reuse_y = total_prep > 0 && static_cast<size_t>(QR + kCsaL) <= static_cast<size_t>(H);
      const bool batch_shard_idx = scored_any && nc_ > 1 && total_out >= nc_ && total_prep > bcap && can_reuse_y &&
                                   bstate->idx_host_ids != nullptr && (!is_cand_src || bstate->idx_host_blocks != nullptr);

      auto shard_index_rows = [&](int first, int out_first, int end) {
        const auto &iw = S.csa.iw[c][ls];
        const k::CsaSel &out_sel = bstate->sel_layer[c][ls];
        const k::CsaSel *cand_sel = is_cand_use ? &bstate->sel_layer[c][static_cast<size_t>(cand_l)] : nullptr;
        const int out_rows = end - out_first;
        const CsaIndexShard sh_all = csa_index_shard(out_rows, c, nc_);
        const int sh_g0 = out_first + sh_all.r0;
        const int sh_g1 = out_first + sh_all.r1;
        // Keep each CSA batch inside its own y rows. The first wire AG
        // can overwrite y[0..4096) while attention still reads later batches.
        // QR + kCsaL = 1,792 bf16 per row fits in H = 5,120.
        auto batch_qr = [&](int b0) { return G.card[c].y + static_cast<size_t>(b0) * H; };
        const bool can_share_a8 = a8 && w.a.kind == k::DenseKind::i8 && iw.x.kind == k::DenseKind::i8;

        for (int b0 = first; b0 < end; b0 += bcap) {
          const int B = std::min(bcap, end - b0);
          const int pos_base = static_cast<int>(pos0 + b0);
          const bf16 *x_b = G.card[c].x + static_cast<size_t>(b0) * H;
          before_batch(b0);
          bf16 *qr_b = batch_qr(b0);
          bf16 *win_b = qr_b + static_cast<size_t>(B) * QR;
          const int ov0 = std::max(b0, sh_g0);
          const int ov1 = std::min(b0 + B, sh_g1);
          const int ov_rows = ov1 > ov0 ? (ov1 - ov0) : 0;
          const int ov_nv_bound = ov_rows > 0 ? static_cast<int>((pos0 + ov1) / role.ratio) : 0;
          const bool ov_scored = ov_rows > 0 && ov_nv_bound > k::kCsaTopK;
          const bool need_iwx_now = is_kv || ov_scored;
          k::PfA8 a8_row{};
          const bool shared_a8 = can_share_a8 && need_iwx_now;
          if (shared_a8) {
            a8_row = k::PfA8{a8->q, a8->s, true, false};
            k::pf_a8_quantize(q, B, x_b, H, H, a8_row);
            a8_row.ready = true;
          }
          k::pf_dense(q, B, w.a, x_b, H, k::PfOut{ya_buf, nullptr, QR + kCsaL}, shared_a8 ? &a8_row : a8);
          if (c == 0) pf_mark(kPfDense);
          csa_prep_batch(q, cs, B, pos_base, w, ya_buf, qr_b, win_b);
          if (c == 0) pf_mark(kPfCsaAttn);
          if (is_kv) {
            k::pf_dense(q, B, iw.x, x_b, H, k::PfOut{yx_buf, nullptr, iw.x.n}, shared_a8 ? &a8_row : a8);
            if (c == 0) pf_mark(kPfDense);
            csa_store_batch(q, cs, role.ratio, B, pos_base, slot, iw, K.kv[ls], yx_buf);
            if (c == 0) pf_mark(kPfCsaIdx);
          }
          if (ov_rows > 0) {
            const int ov_loc = ov0 - b0;
            const int ov_pos0 = static_cast<int>(pos0 + ov0);
            if (ov_scored) {
              if (!is_kv) {
                k::PfA8 a8_sub{};
                if (shared_a8) a8_sub = k::PfA8{a8->q + static_cast<size_t>(ov_loc) * H, a8->s + ov_loc, true, true};
                k::pf_dense(q, ov_rows, iw.x, x_b + static_cast<size_t>(ov_loc) * H, H,
                            k::PfOut{yx_buf, nullptr, iw.x.n}, shared_a8 ? &a8_sub : a8);
                if (c == 0) pf_mark(kPfDense);
              }
              const int sel_bound = is_cand_use ? std::min(ov_nv_bound, cs.cand_blocks * kCsaBS) : ov_nv_bound;
              const float *yx_out = is_kv ? (yx_buf + static_cast<size_t>(ov_loc) * iw.x.n) : yx_buf;
              run_idx_score_select(iw, ov_rows, ov_pos0, ov0, sel_bound, is_cand_src, yx_out,
                                   qr_b + static_cast<size_t>(ov_loc) * QR, out_sel, cand_sel);
            } else {
              csa_prefix_sel(q, ov_rows, ov_pos0, role.ratio, cs.top_k, is_cand_src, cs.cand_blocks, ov0, out_sel);
            }
            if (c == 0) pf_mark(kPfCsaIdx);
          }
        }
        // One drain and one copy-engine exchange for the whole row range. A socket's cards read each other's VRAM.
        const auto gather = index_gather(*bstate, cs, nc_, c, ls, out_first, out_rows, is_cand_src);
        if (pipeline) {
          // The drain below must also cover this card's wire queue. Its shader writes to the socket mates and the copies
          // of their selections must not run at the same time.
          q.ext_oneapi_submit_barrier({bstate->wire_q[c]->ext_oneapi_submit_barrier()});
          if (c == 0) pf_mark(kPfWire);
        }
        k::csa_index_gather_stage(q, gather);
        if (!drain_index()) return false;
        k::csa_index_gather(q, gather);
        if (c == 0) pf_mark(kPfCsaIdx);

        for (int b0 = first; b0 < end; b0 += bcap) {
          const int B = std::min(bcap, end - b0);
          const int pos_base = static_cast<int>(pos0 + b0);
          const int out_local0 = std::clamp(out_first - b0, 0, B);
          const int B_out = B - out_local0;
          const int g_out0 = b0 + out_local0;
          const int pos_out_base = static_cast<int>(pos0 + g_out0);
          const int64_t bound = pos0 + static_cast<int64_t>(b0) + B;
          const bool reuse = comp && cand_l >= 0 && role.topk_src > cand_l &&
                             cs.layers[cand_l].ratio == role.ratio && bound / role.ratio <= cs.top_k;
          const bf16 *qr_b = batch_qr(b0);
          const bf16 *win_b = qr_b + static_cast<size_t>(B) * QR;
          run_csa_attn_out(b0, B, pos_base, out_local0, B_out, g_out0, pos_out_base, reuse, qr_b, win_b);
        }
        return true;
      };
      if (batch_shard_idx) {
        // The first half must not wait for the previous layer's wire tail. That tail writes only the second half's rows.
        const int split = pipeline ? kPrefillHalf : n;
        if (shard_index_rows(prep_start, out_start, split) && pipeline) shard_index_rows(split, split, n);
        return;
      }

      for (int b0 = prep_start; b0 < n; b0 += bcap) {
        before_batch(b0);
        const int B = std::min(bcap, n - b0);
        const int pos_base = static_cast<int>(pos0 + b0);
        const int out_local0 = std::clamp(out_start - b0, 0, B);
        const int B_out = B - out_local0;
        const int g_out0 = b0 + out_local0;
        const int pos_out_base = static_cast<int>(pos0 + g_out0);
        const bf16 *x_b = G.card[c].x + static_cast<size_t>(b0) * H;

        // 1. Batched Wa projection (reusing prequantized PfA8 across Wa and iw.x when both run) + prep.
        const int64_t bound = pos0 + static_cast<int64_t>(b0) + B;
        const bool reuse = comp && cand_l >= 0 && role.topk_src > cand_l &&
                           cs.layers[cand_l].ratio == role.ratio && bound / role.ratio <= cs.top_k;
        const bool need_idx = is_idx && !reuse && B_out > 0;
        const int nv_bound = comp ? static_cast<int>(bound / role.ratio) : 0;
        const bool scored = need_idx && nv_bound > k::kCsaTopK;
        const bool need_iwx = is_kv || scored;
        const bool shared_a8 = need_iwx && a8 && w.a.kind == k::DenseKind::i8 && S.csa.iw[c][ls].x.kind == k::DenseKind::i8;
        k::PfA8 a8_row{};
        if (shared_a8) {
          a8_row = k::PfA8{a8->q, a8->s, true, false};
          k::pf_a8_quantize(q, B, x_b, H, H, a8_row);
          a8_row.ready = true;
        }
        k::pf_dense(q, B, w.a, x_b, H, k::PfOut{ya_buf, nullptr, QR + kCsaL}, shared_a8 ? &a8_row : a8);
        if (c == 0) pf_mark(kPfDense);
        csa_prep_batch(q, cs, B, pos_base, w, ya_buf, qr_buf, win_buf);
        if (c == 0) pf_mark(kPfCsaAttn);

        // 2. Batched compressor (kv source) and TP-sharded indexer (index source).
        if (is_kv || need_idx) {
          const auto &iw = S.csa.iw[c][ls];
          const bool shard_idx = scored && nc_ > 1 && B_out >= nc_ && bstate->idx_host_ids != nullptr &&
                                 (!is_cand_src || bstate->idx_host_blocks != nullptr);
          const CsaIndexShard sh = shard_idx ? csa_index_shard(B_out, c, nc_) : CsaIndexShard{0, B_out, B_out};
          if (is_kv) {
            k::pf_dense(q, B, iw.x, x_b, H, k::PfOut{yx_buf, nullptr, iw.x.n}, shared_a8 ? &a8_row : a8);
            if (c == 0) pf_mark(kPfDense);
            csa_store_batch(q, cs, role.ratio, B, pos_base, slot, iw, K.kv[ls], yx_buf);
            if (c == 0) pf_mark(kPfCsaIdx);
          } else if (scored) {
            const int x_loc = out_local0 + sh.r0;
            k::PfA8 a8_sub{};
            if (shared_a8) a8_sub = k::PfA8{a8->q + static_cast<size_t>(x_loc) * H, a8->s + x_loc, true, true};
            k::pf_dense(q, sh.count, iw.x, x_b + static_cast<size_t>(x_loc) * H, H,
                        k::PfOut{yx_buf, nullptr, iw.x.n}, shared_a8 ? &a8_sub : a8);
            if (c == 0) pf_mark(kPfDense);
          }
          if (need_idx) {
            const k::CsaSel &out_sel = bstate->sel_layer[c][ls];
            const k::CsaSel *cand_sel = is_cand_use ? &bstate->sel_layer[c][static_cast<size_t>(cand_l)] : nullptr;
            if (!scored) {
              csa_prefix_sel(q, B_out, pos_out_base, role.ratio, cs.top_k, is_cand_src, cs.cand_blocks, g_out0, out_sel);
              if (c == 0) pf_mark(kPfCsaIdx);
            } else {
              const int idx_rows = sh.count;
              const int idx_pos0 = pos_out_base + sh.r0;
              const int idx_g0 = g_out0 + sh.r0;
              const int sel_bound = is_cand_use ? std::min(nv_bound, cs.cand_blocks * kCsaBS) : nv_bound;
              const float *yx_out = is_kv ? (yx_buf + static_cast<size_t>(out_local0 + sh.r0) * iw.x.n) : yx_buf;
              run_idx_score_select(iw, idx_rows, idx_pos0, idx_g0, sel_bound, is_cand_src, yx_out,
                                   qr_buf + static_cast<size_t>(out_local0 + sh.r0) * QR, out_sel, cand_sel);
              if (shard_idx) {
                const auto gather = index_gather(*bstate, cs, nc_, c, ls, g_out0, B_out, is_cand_src);
                k::csa_index_gather_stage(q, gather);
                if (!drain_index()) return;
                k::csa_index_gather(q, gather);
              }
              if (c == 0) pf_mark(kPfCsaIdx);
            }
          }
        }

        // 3. Batched Wqb + online attention + Woa/Wob + win commit.
        run_csa_attn_out(b0, B, pos_base, out_local0, B_out, g_out0, pos_out_base, reuse, qr_buf, win_buf);
      }
    };
    auto ffn_mix = [&](sycl::queue &q, int c, int r0, int rows, const k::MhcScratch &scratch) {
      const size_t cs = static_cast<size_t>(c);
      return k::mhc_post_pre(q, hs, rows, G.card[c].res + static_cast<size_t>(r0) * W,
                             G.card[c].y + static_cast<size_t>(r0) * H, S.mhc.ffn[cs][ls], scratch,
                             S.mhc.ffn_norm[cs][ls], G.card[c].x + static_cast<size_t>(r0) * H,
                             G.card[c].mix + static_cast<size_t>(r0), G.card[c].mix + static_cast<size_t>(r0)).done;
    };
    auto ffn_input_range = [&](int c, int r0, int rows) {
      ffn_mix(fab_.compute(static_cast<size_t>(c)), c, r0, rows, parallel ? G.st[c].hsc : cards_[c]->hsc);
      if (c == 0) pf_mark(kPfMhc);
    };
    auto ffn_input = [&](int c, int ch) {
      const int rows = parallel ? n : rows_of(ch);
      ffn_input_range(c, ch * cap, rows);
      if (!cpu_on_ || resident_layer[ls]) return;
      const size_t cs = static_cast<size_t>(c);
      auto &q = fab_.compute(cs);
      Card &K = *cards_[cs];
      // In-order queue: the route and its optional picks finish before
      // the next chunk writes the record. Only mail and x outlive pass A.
      k::MoeScratch sc = K.msc;
      sc.hits = nullptr;
      k::MoeCpuLink lk = cpu_link_[c];
      lk.mail = G.card[c].mail + ch;
      lk.x = G.card[c].xh + static_cast<size_t>(ch) * k::kMoeCpuRows * H;
      lk.state = G.card[c].state;
      k::moe_route_group(q, S.moe.shape_of(c), rows, x_of(c, ch), S.moe.w[cs][static_cast<size_t>(m)], sc, lk);
      if (G.stream) {  // the chunk's picks for moe_rows_picks (rows [ch x cap, ...) of the group)
        Group::StreamCard &T = G.st[c];
        const size_t r0 = static_cast<size_t>(ch) * cap;
        k::moe_route_picks(q, S.moe.shape_of(c), sc.route, rows, T.ids + r0 * cfg_.topk, T.topw + r0 * cfg_.topk, T.sg + r0);
      }
    };
    if (parallel) {
      const bool can_batch_csa = batch_csa;
      const bool use_skip = skip.active && can_batch_csa;
      const int prep0 = use_skip ? skip.prep_row0(l, pos0, n) : 0;
      const int win0 = use_skip ? skip.win_prep_row0(l, pos0, n) : 0;
      const int out0 = use_skip ? skip.out_row0(l, pos0, n) : 0;
      if (use_skip) skip_used_parallel = true;
      if (prep0 >= n) break;
      if (part_ == Span::back && prep0 < back_row0_)
        throw std::logic_error("deepseek41 PP2 layout A, B, A: layer " + std::to_string(l) + " needs row " + std::to_string(prep0) +
                               ", and group B sent the rows from " + std::to_string(back_row0_));
      const int active_out = n - out0;
      const auto active_sum = active_out > 0 ? PromptSum::plan(active_out, G.fold) : PromptSum{1, 0, 0};
      const int active_chunks = active_out > 0 ? (active_out + cap - 1) / cap : 0;
      // Submit both passes on one thread per card. Batched CSA processes up to 1,024 rows per chunk without
      // 32-row weight reloads, shards index scoring across TP ranks, caches sorted 4-row unions across layers,
      // and Layer-20 Prompt-Skip trims trailing work outside the exact causal cone (resident and cold streaming).
      const int tail = n - kPrefillHalf;
      const PromptSum halves[] = {half_sum(kPrefillHalf, G.fold), half_sum(std::max(tail, 1), G.fold)};
      auto can_mix = [&](int c, const PromptSum &sum, int tokens, const float *norm) {
        auto wire = sum.fold > 1 ? G.wide[c] : cards_[c]->pw;
        auto shape = hs;
        if (sum.fold == 1) shape.rows_cap = S.mhc.shape.rows_cap;
        for (int i = 0; i < sum.calls; ++i) {
          if (sum.fold > 1) wire.quad.dma.live_tokens = sum.call_tokens(i, tokens);
          if (!k::oct_dma_mhc_post_pre_supported(&wire, shape, sum.start(i + 1) - sum.start(i), norm)) return false;
        }
        return sum.calls > 0;
      };
      const bool res_l = resident_layer[ls] != 0u;
      // Keep trimmed causal cones, cold mailboxes and unsplit shared experts
      // on the original schedule. Never split a CSA batch or change wire precision.
      bool pipeline = res_l && nc_ == 8 && can_batch_csa && bstate->wire_q[0] &&
                      prep0 == 0 && win0 == 0 && out0 == 0 && hs.lag_pre && G.fold > 1 &&
                      tail > k::kPairRows && tail <= kPrefillHalf && kPrefillHalf % bstate->layout.csa_rows == 0 &&
                      S.moe.shape_of(0).shared_split && !S.moe.shape_of(0).selected_experts &&
                      (G.pass_rows >= kPrefillHalf || (G.pass_rows > 0 && kPrefillHalf % G.pass_rows == 0)) &&
                      env_int("XEN_WIRE_HOP3_INT8_MIN_ROWS", 3) <= 64;
      auto fits_halves = [&](int c, const float *norm) {
        return can_mix(c, halves[0], kPrefillHalf, norm) && can_mix(c, halves[1], tail, norm);
      };
      for (int c = 0; pipeline && c < nc_; ++c)
        pipeline = fits_halves(c, S.mhc.ffn_norm[c][ls]);
      // A trimmed final window can be exactly 128 rows. Use one folded
      // call for its MoE output so the 65+ row mixer retains its prefill tree.
      auto moe_sum = active_sum;
      if (active_out >= 65 && active_out <= k::kPairRows && G.fold > 1)
        moe_sum = PromptSum{G.fold, (active_out + G.fold - 1) / G.fold, 1};
      bool fuse_next = res_l && nc_ == 8 && hs.lag_pre && moe_sum.fold > 1 && l + 1 < L &&
                       resident_layer[ls + 1] && S.eng.index_of(l + 1) < 0 &&
                       (!use_skip || skip.prep_row0(l + 1, pos0, n) == out0);
      for (int c = 0; fuse_next && c < nc_; ++c) {
        const auto *norm = S.mhc.attn_norm[c][ls + 1];
        fuse_next = norm && (pipeline ? fits_halves(c, norm) : can_mix(c, moe_sum, active_out, norm));
      }
      // The layers with the socket mates' attn_output_b slices move BF16 attn_output_a rows in place of FP32 partials.
      const int csa_start = (use_skip && l == last_state_layer) ? win0 : prep0;
      std::vector<RowGather> gathers;
      if (res_l && can_batch_csa && active_sum.fold > 1 && !S.csa.mate_ob.empty() && ls < S.csa.mate_ob[0].size() && G.st[0].rsc.da8.on())
        gathers = plan_row_gather(csa_start, out0, n, bstate->layout.csa_rows);
      // XEN_DS_ATTN_OWN_ROWS: each card runs all heads for its own rows of the group's single batch and sends the finished BF16
      // rows to its mates. The attention then has no sum.
      const bool own_rows = can_batch_csa && !S.csa.whole.empty() && S.csa.whole[0][ls].qb.w && G.row_mail[0].on() &&
                            active_out >= OwnRows::kMin && n - csa_start <= bstate->layout.csa_rows && G.st[0].rsc.da8.on();
      // Every sum of a layer takes the other slot than the one before it, and the MoE sums follow the attention's.
      const int attn_calls = own_rows           ? 0
                             : !gathers.empty() ? static_cast<int>(gathers.size())
                             : pipeline       ? halves[0].calls + halves[1].calls
                                              : active_sum.calls;
      const int moe_calls = pipeline ? halves[0].calls + halves[1].calls : fuse_next ? moe_sum.calls : active_sum.calls;
      const int moe_slot = pair_parity_ ^ (attn_calls & 1);
      if (pf_prof) pf_layers[ls].rows = active_out, pf_layers[ls].pipelined = pipeline;
      CardBarrier idx_barrier(nc_);
      crew->run([&](int c) {
        try {
        auto &q = fab_.compute(c);
        auto &T = G.st[c];
        auto reduce = [&](sycl::queue &queue, int pass, int base, int count, const PromptSum &sum,
                          int first_slot, bool fused) {
          auto wire = sum.fold > 1 ? G.wide[c] : cards_[c]->pw;
          auto hs_call = hs;
          if (sum.fold == 1) hs_call.rows_cap = S.mhc.shape.rows_cap;
          sycl::event done;
          for (int i = 0; i < sum.calls; ++i) {
            const int rows = sum.start(i + 1) - sum.start(i);
            const int r0 = base + sum.start(i) * sum.fold;
            const size_t off = static_cast<size_t>(r0) * H;
            const int parity = first_slot ^ (i & 1);
            if (sum.fold > 1) wire.quad.dma.live_tokens = sum.call_tokens(i, count);
            if (!fused) {
              done = k::pair_reduce(queue, rows, sum.fold * H, T.yf + off, &wire, parity, G.card[c].y + off);
              continue;
            }
            const k::MhcScratch sc = sum.fold > 1 ? k::MhcScratch{T.yf + off, T.hsc.count + r0} : cards_[c]->hsc;
            done = k::pair_reduce_mhc_post_pre(
                queue, rows, sum.fold * H, T.yf + off, wire, parity, G.card[c].y + off, hs_call,
                G.card[c].res + static_cast<size_t>(r0) * W, pass ? S.mhc.attn[c][ls + 1] : S.mhc.ffn[c][ls],
                sc, pass ? S.mhc.attn_norm[c][ls + 1] : S.mhc.ffn_norm[c][ls], G.card[c].x + off,
                G.card[c].mix + r0, G.card[c].mix + r0);
          }
          return done;
        };
        // The BF16 gather of one CSA batch: this card's rows from its socket, on the queue that runs the sums, so that one
        // card never has two waiting launches at a time. Null on a layer that keeps the standard sum.
        size_t gathered = 0;
        auto gather_rows = [&](int row, int rows, const bf16 *oa, int width, bf16 *own_rows) -> const RowGather * {
          if (gathers.empty()) return nullptr;
          const size_t i = gathered++;
          const RowGather &g = gathers.at(i);
          if (g.row != row || g.rows != rows) throw std::logic_error("deepseek41: the attention gather's calls do not match the CSA batches");
          if (c == 0) pf_mark(kPfDense);
          const auto &wire = G.wide[c];
          auto &queue = pipeline ? *bstate->wire_q[c] : q;
          sycl::event start;
          if (pipeline) start = queue.ext_oneapi_submit_barrier({q.ext_oneapi_submit_barrier()});
          const auto done = k::socket_row_scatter(queue, rows, width, oa, G.row_mail[c], G.row_mail_slot ^ static_cast<int>(i & 1),
                                                  wire.error, wire.wait_cycles, own_rows);
          if (pipeline) {
            if (pf_prof && c == 0) pf_wire.push_back({l, start, queue.ext_oneapi_submit_barrier()});
            waited[c].push_back(done);
            q.ext_oneapi_submit_barrier({done});
          }
          if (c == 0) pf_mark(kPfWire);
          return &g;
        };
        // The attention sums of the gathered calls in rows [base, base + count). A range of 65 rows or more also runs the
        // mixer in each call's last launch: the bits of one ffn_mix over the range. Empty: the caller runs ffn_mix.
        auto reduce_gathered = [&](sycl::queue &queue, int base, int count, const PromptSum &sum) {
          auto wire = G.wide[c];
          const auto *norm = S.mhc.ffn_norm[c][ls];
          const bool mix = count >= 65 && H == 5120 && hs.lag_pre && can_mix(c, sum, count, norm);
          std::optional<sycl::event> mixed;
          for (size_t i = 0; i < gathers.size(); ++i) {
            const RowGather &g = gathers[i];
            if (g.row < base || g.row >= base + count) continue;
            wire.quad.dma.live_tokens = g.rows;
            const int rows = (g.rows + G.fold - 1) / G.fold, parity = pair_parity_ ^ static_cast<int>(i & 1);
            const size_t off = static_cast<size_t>(g.row) * H;
            float *part = T.yf + static_cast<size_t>(g.part) * H;
            if (!mix) {
              k::pair_reduce_row_owner(queue, rows, G.fold * H, part, wire, parity, G.card[c].y + off);
              continue;
            }
            // Not T.hsc: its part is the start of T.yf, where a later call's partials can be.
            mixed = k::pair_reduce_row_owner_mhc(queue, rows, G.fold * H, part, wire, parity, G.card[c].y + off, hs,
                                                 G.card[c].res + static_cast<size_t>(g.row) * W, S.mhc.ffn[c][ls],
                                                 k::MhcScratch{part, T.hsc.count + g.row}, norm, G.card[c].x + off,
                                                 G.card[c].mix + g.row, G.card[c].mix + g.row);
          }
          return mixed;
        };
        // Serialize the shared send buffers and epochs on one wire queue.
        // Only the consuming half of the compute stream waits for each AG.
        auto launch_half = [&](int pass, int half) {
          auto &side = *bstate->wire_q[c];
          const int base = half * kPrefillHalf, count = half ? tail : kPrefillHalf;
          const auto start = side.ext_oneapi_submit_barrier({q.ext_oneapi_submit_barrier()});
          sycl::event done;
          if (pass == 0 && !gathers.empty()) {
            const auto mixed = reduce_gathered(side, base, count, halves[half]);
            done = mixed ? *mixed : ffn_mix(side, c, base, count, k::MhcScratch{T.yf + static_cast<size_t>(base) * H, T.hsc.count + base});
          } else {
            done = reduce(side, pass, base, count, halves[half], (pass ? moe_slot : pair_parity_) ^ half, pass == 0 || fuse_next);
          }
          waited[c].push_back(done);
          if (pf_prof && c == 0) pf_wire.push_back({l, start, side.ext_oneapi_submit_barrier()});
          // Charge q's stall behind this launch to the wire. Without this mark, the next compute mark takes it.
          if (c == 0) pf_mark(kPfWire);
          return done;
        };
        auto join_tail = [&](int from) {
          if (wire_tail[c]) {
            q.ext_oneapi_submit_barrier({*wire_tail[c]});
            wire_tail[c].reset();
            if (c == 0) pf_mark_at(kPfWire, from);
          }
        };
        if (!pipeline) join_tail(l - 1);
        if (!input_ready[c]) attention_input_range(c, prep0, n - prep0);
        input_ready[c] = false;
        auto tap = [&](int first, int rows) {
          const auto *res = G.card[c].res + static_cast<size_t>(first) * W;
          if (head_->spark && l >= DSpark::first_layer)
            head_->spark->capture(c, l - DSpark::first_layer, rows, static_cast<int>(pos0 + first), nullptr, res);
          if (dspark_ && c == 0 && l >= DSpark::first_layer)
            capture(l, rows, static_cast<int>(pos0 + first), res);
        };
        tap(prep0, wire_tail[c] ? kPrefillHalf : n - prep0);
        auto before_batch = [&](int first) {
          if (first == kPrefillHalf && wire_tail[c]) {
            join_tail(l - 1);
            tap(kPrefillHalf, tail);
          }
        };
        sycl::event attention0;
        auto after_batch = [&](int end) {
          if (pipeline && end == kPrefillHalf) attention0 = launch_half(0, 0);
        };
        if (use_skip && l == last_state_layer && win0 >= n && out0 >= n) {
          if (cfg_.is_kv_source(l)) batched_kv_store_only(c, 0, n);
          if (c == 0) ta += ms_since(t0);
          return;
        }
        if (can_batch_csa) {
          if (use_skip && l == last_state_layer && win0 > 0 && cfg_.is_kv_source(l))
            batched_kv_store_only(c, 0, win0);
          batched_csa_range(c, csa_start, out0, T.yf, idx_barrier, pipeline, own_rows, before_batch, gather_rows, after_batch);
        } else {
          for (int ch = 0; ch < NC; ++ch) attention(c, ch, 0, T.yf + static_cast<size_t>(ch) * cap * H);
        }
        if (active_out <= 0) {
          if (c == 0) ta += ms_since(t0);
          return;
        }
        sycl::event attention1;
        if (pipeline) {
          attention1 = launch_half(0, 1);
          q.ext_oneapi_submit_barrier({attention0});
          if (c == 0) pf_mark(kPfWire);
        } else {
          bool fused = !own_rows && gathers.empty() && can_mix(c, active_sum, active_out, S.mhc.ffn_norm[c][ls]);
          if (!own_rows && gathers.empty()) reduce(q, 0, out0, active_out, active_sum, pair_parity_, fused);
          else if (!own_rows) fused = reduce_gathered(q, out0, active_out, active_sum).has_value();
          if (c == 0) pf_mark(kPfWire);
          for (int e = 0; e < kEngramLayers; ++e)
            if (l == upload_layer(e)) upload_gate[e].mark(c, q.ext_oneapi_submit_barrier());
          if (!fused) ffn_input_range(c, out0, active_out);
        }
        const auto &w = S.moe.w[c][m];
        const auto shape = S.moe.shape_of(c);
        const bf16 *x_out = G.card[c].x + static_cast<size_t>(out0) * H;
        if (res_l) {
          auto moe_range = [&](int first, int rows) {
            const auto off = static_cast<size_t>(first) * H;
            const auto *x = G.card[c].x + off;
            k::moe_rows_route(q, shape, 0, rows, x, w, T.rsc, false);
            const auto start = std::chrono::steady_clock::now();
            k::moe_rows_picks(q, shape, rows, std::min(rows, G.pass_rows), x, T.ids, T.topw, w, T.rsc,
                              T.yf + off, false, nullptr);
            if (pf_prof && c == 0) {
              q.memcpy(pf_ids.get() + static_cast<size_t>(l - cfg_.first_layer) * pf_stride + static_cast<size_t>(first) * cfg_.topk,
                       T.ids, static_cast<size_t>(rows) * cfg_.topk * sizeof(int32_t));
              pf_mark(kPfMoe);
            }
            shared_expert_add_subpass(q, shape, rows, x, w, T.rsc, G.pass_rows, T.sg, T.yf + off);
            return start;
          };
          const auto stream = moe_range(out0, pipeline ? kPrefillHalf : active_out);
          sycl::event moe0;
          if (pipeline) {
            if (c == 0) pf_mark(kPfMoe);
            moe0 = launch_half(1, 0);
            q.ext_oneapi_submit_barrier({attention1});
            if (c == 0) pf_mark(kPfWire);
            moe_range(kPrefillHalf, tail);
          }
          if (c == 0) pf_mark(kPfMoe);
          const auto pass_b = std::chrono::steady_clock::now();
          if (pipeline) {
            wire_tail[c] = launch_half(1, 1);
            q.ext_oneapi_submit_barrier({moe0});
            // Next layer can prepare CSA for M0 while the last AG writes M1.
            if (!fuse_next) join_tail(l);
          } else {
            reduce(q, 1, out0, active_out, fuse_next ? moe_sum : active_sum, moe_slot, fuse_next);
          }
          input_ready[c] = fuse_next;
          if (c == 0) pf_mark(kPfWire);
          if (c == 0) {
            ta += std::chrono::duration<double, std::milli>(stream - t0).count();
            const double ms = std::chrono::duration<double, std::milli>(pass_b - stream).count();
            gst_.stream_ms += ms;
            tp += ms;
            tb += ms_since(pass_b);
          }
        } else {
          Card &K = *cards_[static_cast<size_t>(c)];
          k::MoeScratch sc = K.msc;
          sc.hits = nullptr;
          for (int ach = 0; ach < active_chunks; ++ach) {
            const int r_off = ach * cap;
            const int rows = std::min(cap, active_out - r_off);
            k::MoeCpuLink lk = cpu_link_[c];
            lk.mail = G.card[c].mail + ach;
            lk.x = G.card[c].xh + static_cast<size_t>(ach) * k::kMoeCpuRows * H;
            lk.state = G.card[c].state;
            k::moe_route_group(q, shape, rows, x_out + static_cast<size_t>(r_off) * H, w, sc, lk);
            k::moe_route_picks(q, shape, sc.route, rows, T.ids + static_cast<size_t>(r_off) * cfg_.topk,
                               T.topw + static_cast<size_t>(r_off) * cfg_.topk, T.sg + r_off);
          }
          if (c == 0) pf_mark_at(kPfMoe, pf_layer, static_cast<int>(k::MoeRowsStage::route));
        }
        } catch (...) {
          idx_barrier.abort();
          throw;
        }
      });
      if (pf_prof) pf_layers[ls].submit = ms_since(t0);
      G.row_mail_slot ^= static_cast<int>((own_rows ? 1 : gathers.size()) & 1);
      if (res_l) {
        const int next_slot = moe_slot ^ (moe_calls & 1);
        // Own rows: the slots go on from here. Group B's queues still run at the end of the pass, and StepGraph::finish sets
        // the parity of an idle stage.
        if (!own_rows) gather_flips ^= pair_parity_ ^ next_slot;
        pair_parity_ = next_slot;
        ++gst_.stream_layers;
        if (active_out <= 0) break;
        continue;
      }
      if (active_out <= 0) break;
      const auto drain0 = std::chrono::steady_clock::now();
      head_->wait();  // host needs the completed Pass A cold expert mailboxes
      if (pf_prof) pf_layers[ls].drain = ms_since(drain0);
      ta += ms_since(t0);
      t0 = std::chrono::steady_clock::now();
      uint64_t pairs0 = 0;
      {
        const k::MoeCpuMail *mails = G.card[0].mail;
        for (int ach = 0; ach < active_chunks; ++ach) {
          const k::MoeCpuMail &ml = mails[ach];
          const int nm = std::min<int>(std::max(ml.n, 0), k::kMoeCpuMax);
          for (int i = 0; i < nm; ++i)
            if (static_cast<int>((ml.blob[i] >> 32) & 0x7fffffffu) == m)
              pairs0 += static_cast<uint64_t>(__builtin_popcountll(ml.row_mask(i)));
        }
      }
      cold_pairs += pairs0;
      for (int c = 0; c < nc_; ++c) {
        auto &cold = G.st[c].cold;
        cold.clear();
        std::bitset<k::kMoeMaxExperts> seen;  // two handles of one layer differ only in the expert (the low 32 bits)
        for (int ach = 0; ach < active_chunks; ++ach) {
          const k::MoeCpuMail &ml = G.card[c].mail[ach];
          const int nm = std::min<int>(std::max(ml.n, 0), k::kMoeCpuMax);
          for (int i = 0; i < nm; ++i) {
            const uint64_t hd = ml.blob[i];
            if (static_cast<int>((hd >> 32) & 0x7fffffffu) != m) continue;
            const size_t e = static_cast<size_t>(hd & 0xffffffffu);
            if (e >= seen.size()) throw std::logic_error("deepseek41 model: prompt stream: a cold handle's expert is out of range");
            if (seen.test(e)) continue;
            seen.set(e);
            cold.push_back(hd);
          }
        }
      }
      if (((nc_ == 8 || opt_.pp2_tp4) && G.st[0].cold.empty()) ||
          (!G.st[0].cold.empty() && static_cast<double>(pairs0) >= G.ratio * static_cast<double>(G.st[0].cold.size()))) {
        const auto tsl = std::chrono::steady_clock::now();
        const double fill0 = pf_prof && cpu_on_ ? cpu_pool_[0]->fill_us() : 0.0;
        if (bstate) bstate->stream_row0 = out0, bstate->crew = &*crew;
        try {
          stream_layer(m, active_out);
        } catch (...) {
          if (bstate) bstate->stream_row0 = 0, bstate->crew = nullptr;
          throw;
        }
        if (bstate) bstate->stream_row0 = 0, bstate->crew = nullptr;
        pf_mark(kPfMoe);
        gst_.stream_ms += ms_since(tsl);
        if (pf_prof) {
          auto &p = pf_layers[ls];
          p.cold = static_cast<int>(G.st[0].cold.size()), p.pieces = (p.cold + G.slots - 1) / std::max(1, G.slots);
          p.stream = ms_since(tsl);
          if (cpu_on_) p.fill = (cpu_pool_[0]->fill_us() - fill0) * 1e-3;
          if (bstate) p.fill_wait = bstate->stream_fill_wait, p.card_wait = bstate->stream_card_wait;
        }
        tp += ms_since(t0);
        t0 = std::chrono::steady_clock::now();
        crew->run([&](int c) {
          auto &q = fab_.compute(c);
          auto &T = G.st[c];
          auto wire = active_sum.fold > 1 ? G.wide[c] : cards_[c]->pw;
          const int width = active_sum.fold * H;
          float *src_base = T.yf + static_cast<size_t>(out0) * H;
          bf16 *dst_base = G.card[c].y + static_cast<size_t>(out0) * H;
          for (int i = 0; i < active_sum.calls; ++i) {
            const size_t off = static_cast<size_t>(active_sum.start(i)) * width;
            const int parity = moe_slot ^ (i & 1);
            if (active_sum.fold > 1) wire.quad.dma.live_tokens = active_sum.call_tokens(i, active_out);
            k::pair_reduce(q, active_sum.start(i + 1) - active_sum.start(i), width, src_base + off, &wire, parity, dst_base + off);
          }
        });
        pair_parity_ = moe_slot ^ (active_sum.calls & 1);
        pf_mark(kPfWire);
        tb += ms_since(t0);
        ++gst_.stream_layers;
        continue;
      }
      ++gst_.pool_layers;
      for (int c = 0; c < nc_; ++c) G.pool[c].chunks = active_chunks;
      each_card(nc_, [&](int c) { cpu_pool_[c]->run_group(G.pool[c], kGroupWaitMs); });
      for (int c = 0; c < nc_; ++c) cpu_pool_[c]->serve_group(&G.pool[c]);
      serve_armed = true;
      tp += ms_since(t0);
      t0 = std::chrono::steady_clock::now();
      for (int ach = 0; ach < active_chunks; ++ach) {
        const int r_off = ach * cap;
        const int rows = std::min(cap, active_out - r_off);
        const size_t abs_off = static_cast<size_t>(out0 + r_off) * H;
        for (int c = 0; c < nc_; ++c) {
          auto &q = fab_.compute(static_cast<size_t>(c));
          Card &K = *cards_[static_cast<size_t>(c)];
          k::MoeScratch sc = K.msc;
          sc.route = K.msc.route + m;
          sc.hits = nullptr;
          k::moe_decode(q, S.moe.shape_of(c), rows, G.card[c].x + abs_off,
                        S.moe.w[static_cast<size_t>(c)][static_cast<size_t>(m)], sc, &K.mw, moe_parity_,
                        G.card[c].y + abs_off, 0, 0, &cpu_link_[c]);
        }
        moe_parity_ ^= 1;
      }
      pf_mark(kPfMoe);
      // Drain Pass B and disarm serve_group before the next layer or Stage 0 exit can overwrite G.pool or start_fill.
      head_->wait();
      for (int c = 0; c < nc_; ++c) cpu_pool_[c]->serve_group(nullptr);
      serve_armed = false;
      cpu_timeout_check();
      pair_parity_ = moe_slot;  // only the attention used the pair wire
      tb += ms_since(t0);
      continue;
    }
    const auto &cs = S.csa.shape;
    const auto &role = cs.layers[ls];
    const int cand = cs.cand_src;
    const bool tier_on = role.ratio > 0 && kv_tier_ && kv_tier_->enabled();
    if (tier_on && kv_tier_->has_cold_pages()) {
      for (int ch = 0; ch < NC; ++ch) {
        const int rows = rows_of(ch);
        const int64_t bound = pos0 + static_cast<int64_t>(ch) * cap + rows;
        const bool reuse = cand >= 0 && role.topk_src > cand &&
                           cs.layers[cand].ratio == role.ratio && bound / role.ratio <= cs.top_k;
        const int sel_l = reuse ? cand : role.topk_src;
        for (int c = 0; c < nc_; ++c) {
          attention_input(c, ch);
          Card &K = *cards_[c];
          if (head_->spark && l >= DSpark::first_layer)
            head_->spark->capture(c, l - DSpark::first_layer, rows, static_cast<int>(bound) - rows, nullptr, res_of(c, ch));
          if (dspark_ && c == 0) capture(l, rows, static_cast<int>(bound) - rows, res_of(c, ch));
          K.submit_attention_prep_index(fab_.compute(c), cfg_, S.csa, c, l, rows, bound, x_of(c, ch),
                                        G.card[c].seg + static_cast<size_t>(ch) * k::kSegRec, G.card[c].sel[ch].data(), 0);
          if (c == 0) pf_mark(kPfCsaIdx);
        }
        if (!kv_tier_->promote_layer_from_device_sel(role.kv_src, sel_l, rows,
                                                     G.seg_host + static_cast<size_t>(ch) * k::kSegRec, 0, cards_,
                                                     &G.card[0].sel[ch][static_cast<size_t>(sel_l)]))
          throw std::runtime_error("deepseek41: CSA KV tier VRAM hot pool capacity exceeded for layer " + std::to_string(role.kv_src));
        for (int c = 0; c < nc_; ++c) {
          Card &K = *cards_[c];
          const k::CsaKv dkv = kv_tier_->kv_for_decode(c, role.kv_src, K.kv[static_cast<size_t>(role.kv_src)]);
          K.submit_attention_decode(fab_.compute(c), cfg_, S.csa, c, l, rows, bound, y_of(c, ch),
                                    G.card[c].seg + static_cast<size_t>(ch) * k::kSegRec, G.card[c].sel[ch].data(), 0,
                                    pair_parity_, nullptr, nullptr, nullptr, false, &dkv);
          if (c == 0) pf_mark(kPfCsaAttn);
          ffn_input(c, ch);
        }
        kv_tier_->unpin_layer_step(role.kv_src);
        pair_parity_ ^= 1;
      }
    } else {
      pair_parity_ = prefill_chunks(nc_, NC, pair_parity_, [&](int c, int ch, int parity) {
        attention_input(c, ch);
        attention(c, ch, parity, nullptr);
        if (c == 0) pf_mark(kPfCsaAttn);
        ffn_input(c, ch);
      });
    }
    const bool layer_res = !cpu_on_ || resident_layer[ls];
    if (layer_res) {
      for (int c = 0; c < nc_; ++c)
        k::moe_rows_route(fab_.compute(c), S.moe.shape_of(c), 0, n, G.card[c].x, S.moe.w[c][m], G.st[c].rsc, false);
      pf_mark(kPfMoe);
    }
    if (chk > 0) {
      if (check_queues(false)) wire_check("pass A of layer " + std::to_string(l));
    } else if (!layer_res) {
      head_->wait();  // the host needs the completed cold lists
    }
    ta += ms_since(t0);
    t0 = std::chrono::steady_clock::now();
    // card 0's cold pairs of this layer. A mailbox entry counts only when its layer bits are m (as in glm53): a chunk
    // with no cold picks may keep an older list where the route launch does not clear it.
    uint64_t pairs0 = 0;
    if (!layer_res) {
      const k::MoeCpuMail *mails = G.card[0].mail;
      for (int ch = 0; ch < NC; ++ch) {
        const k::MoeCpuMail &ml = mails[ch];
        const int nm = std::min<int>(std::max(ml.n, 0), k::kMoeCpuMax);
        for (int i = 0; i < nm; ++i)
          if (static_cast<int>((ml.blob[i] >> 32) & 0x7fffffffu) == m)
            pairs0 += static_cast<uint64_t>(__builtin_popcountll(ml.row_mask(i)));
      }
    }
    cold_pairs += pairs0;
    if (G.stream) {
      // each card's cold experts of this layer (first-seen order, the layer guard as above); card 0's counts choose the
      // path for both cards (the cards route the same rows the same way; each card streams its own list)
      for (int c = 0; c < nc_ && cpu_on_; ++c) {
        auto &cold = G.st[c].cold;
        cold.clear();
        if (layer_res) continue;
        for (int ch = 0; ch < NC; ++ch) {
          const k::MoeCpuMail &ml = G.card[c].mail[ch];
          const int nm = std::min<int>(std::max(ml.n, 0), k::kMoeCpuMax);
          for (int i = 0; i < nm; ++i)
            if (static_cast<int>((ml.blob[i] >> 32) & 0x7fffffffu) == m && std::find(cold.begin(), cold.end(), ml.blob[i]) == cold.end()) cold.push_back(ml.blob[i]);
        }
      }
      if (layer_res || ((nc_ == 8 || opt_.pp2_tp4) && G.st[0].cold.empty()) ||
          (!G.st[0].cold.empty() && static_cast<double>(pairs0) >= G.ratio * static_cast<double>(G.st[0].cold.size()))) {
        const auto tsl = std::chrono::steady_clock::now();
        stream_layer(m, n);
        pf_mark(kPfMoe);
        gst_.stream_ms += ms_since(tsl);
        tp += ms_since(t0);
        t0 = std::chrono::steady_clock::now();
        pair_parity_ = prefill_chunks(nc_, NC, pair_parity_, [&](int c, int ch, int parity) {
          const size_t off = static_cast<size_t>(ch) * cap * H;
          k::pair_reduce(fab_.compute(c), rows_of(ch), H, G.st[c].yf + off,
                         &cards_[c]->pw, parity, G.card[c].y + off);
        });
        pf_mark(kPfWire);
        finish_b(l);
        tb += ms_since(t0);
        ++gst_.stream_layers;
        continue;
      }
      ++gst_.pool_layers;
    }
    for (int c = 0; c < nc_; ++c) G.pool[c].chunks = NC;
    each_card(nc_, [&](int c) { cpu_pool_[c]->run_group(G.pool[c], kGroupWaitMs); });
    for (int c = 0; c < nc_; ++c) cpu_pool_[c]->serve_group(&G.pool[c]);  // pass A is done: no request is in flight
    serve_armed = true;
    tp += ms_since(t0);
    // pass B
    t0 = std::chrono::steady_clock::now();
    for (int ch = 0; ch < NC; ++ch) {
      const int rows = rows_of(ch);
      for (int c = 0; c < nc_; ++c) {
        auto &q = fab_.compute(static_cast<size_t>(c));
        Card &K = *cards_[static_cast<size_t>(c)];
        k::MoeScratch sc = K.msc;
        sc.route = K.msc.route + m;
        sc.hits = nullptr;
        k::moe_decode(q, S.moe.shape_of(c), rows, x_of(c, ch), S.moe.w[static_cast<size_t>(c)][static_cast<size_t>(m)], sc, &K.mw, moe_parity_,
                      y_of(c, ch), 0, 0, &cpu_link_[c]);
      }
      moe_parity_ ^= 1;
    }
    pf_mark(kPfMoe);
    finish_b(l);
    if (chk > 1 || drain_b) {
      for (int c = 0; c < nc_; ++c) cpu_pool_[c]->serve_group(nullptr);
      serve_armed = false;
      cpu_timeout_check();
    }
    tb += ms_since(t0);
  }
  // the head: the last chunk (all_heads: every chunk), after the last layer's FFN post (as submit_step)
  const auto th = std::chrono::steady_clock::now();
  const bool interior_chunk = noted_end > 0 && pos0 + n < noted_end;
  const bool skip_head = !project || (!all_heads && skip_used_parallel && (pos0 + n < prompt_end || interior_chunk));
  if (!cfg_.owns(cfg_.layers - 1)) {
    // Stage 0 hands off every row after F19. Its queued peer copies
    // fence these writes before the next group reuses the pinned inputs.
    // Group B of the A, B, A layout hands off only the rows that the layers after it read.
    hs.rows_cap = n;
    const int row0 = skip_used_parallel ? skip.prep_row0(L, pos0, n) : 0;
    for (int c = 0; c < nc_ && row0 < n; ++c)
      k::mhc_post(fab_.compute(c), hs, n - row0, G.card[c].res + static_cast<size_t>(row0) * W,
                  G.card[c].y + static_cast<size_t>(row0) * H, G.card[c].mix + row0);
    group_row0_ = row0;
    pf_mark(kPfMhc);
    if (serve_armed) {
      if (check_queues(false)) wire_check("stage 0 prompt group");
      for (int c = 0; c < nc_ && cpu_on_; ++c) cpu_pool_[c]->serve_group(nullptr);
      serve_armed = false;
      cpu_timeout_check();
    }
  } else if (skip_head) {
    // No vocab or pick for an interior group or Prompt-Skip interior chunk. Retire its input buffers.
    if (check_queues(false)) wire_check("intermediate prompt group");
    for (int c = 0; c < nc_ && cpu_on_; ++c) cpu_pool_[c]->serve_group(nullptr);
    cpu_timeout_check();
  } else if (!all_heads && skip_used_parallel) {
    // Layer-20 Prompt-Skip computed the final layer's attention and FFN for the final token (row n - 1) only.
    const size_t last_r = static_cast<size_t>(n - 1);
    std::vector<const k::MhcMix *> prev(static_cast<size_t>(nc_));
    for (int c = 0; c < nc_; ++c) {
      auto &q = fab_.compute(static_cast<size_t>(c));
      q.memcpy(head_->res(c), G.card[c].res + last_r * W, W * 2);
      k::mhc_post(q, hs, 1, head_->res(c), G.card[c].y + last_r * H, G.card[c].mix + last_r);
      prev[static_cast<size_t>(c)] = G.card[c].mix + last_r;  // F_39
    }
    pf_mark(kPfMhc);
    head_->final_norm(1, hs, prev.data());
    head_->lm_pick(1, true);
    pf_mark(kPfHead);
    const uint32_t e = check_queues(true);
    for (int c = 0; c < nc_ && cpu_on_; ++c) cpu_pool_[c]->serve_group(nullptr);
    cpu_timeout_check();
    if (e) throw std::runtime_error("deepseek41 model: a mailbox wait timed out (wire error bits " + std::to_string(e) + ")" + wire_captures());
    if (each) each(n - 1, 1);
  } else {
    for (int ch = all_heads ? 0 : NC - 1; ch < NC; ++ch) {
      const int rows = rows_of(ch);
      std::vector<const k::MhcMix *> prev(static_cast<size_t>(nc_));
      for (int c = 0; c < nc_; ++c) {
        auto &q = fab_.compute(static_cast<size_t>(c));
        q.memcpy(head_->res(c), res_of(c, ch), static_cast<size_t>(rows) * W * 2);
        k::mhc_post(q, hs, rows, head_->res(c), y_of(c, ch), mix_of(c, ch));
        prev[static_cast<size_t>(c)] = mix_of(c, ch);  // F_39
      }
      pf_mark(kPfMhc);
      head_->final_norm(rows, hs, prev.data());
      head_->lm_pick(rows, true);
      pf_mark(kPfHead);
      if (ch != NC - 1) head_->wait();
      if (ch == NC - 1) {  // the checks of a step, once per call
        const uint32_t e = check_queues(true);
        for (int c = 0; c < nc_ && cpu_on_; ++c) cpu_pool_[c]->serve_group(nullptr);
        cpu_timeout_check();
        if (e) throw std::runtime_error("deepseek41 model: a mailbox wait timed out (wire error bits " + std::to_string(e) + ")" + wire_captures());
      }
      if (each) each(ch * cap, rows);
    }
  }
  // The queues are idle, so every wire slot is empty. A step graph is keyed by the parity that its step starts with: give
  // back the one from before this pass, as the standard sums do.
  pair_parity_ ^= gather_flips;
  const bool was_skipped = prompt_skipped_[slot];
  const int64_t prev_skip_target = get_skip_target(this, slot);
  pos_[slot] += n;
  if (part_ == Span::front) {
    // The slot's prompt state belongs to the second part, which runs these rows later.
  } else if (skip_used_parallel && pos_[slot] < prompt_end) {
    prompt_skipped_[slot] = true;
    set_skip_target(this, slot, prompt_end);
  } else if (pos_[slot] >= prompt_end) {
    // Only mark the slot's 40-layer state snapshot-ready when every upper-layer cone row for prompt_end
    // was computed (either no prior chunk skipped, prior chunk targeted this same prompt_end, or the full
    // backward cone lies inside [pos0, pos_[slot])).
    const bool cone_complete = !was_skipped || prev_skip_target == prompt_end || !skip.active ||
                               skip.in_start(last_state_layer + 1) >= pos0;
    if (cone_complete) {
      prompt_skipped_[slot] = false;
      set_skip_target(this, slot, 0);
    }
  }
  if (part_ != Span::front && prompt_end_[slot] > 0 && pos_[slot] >= prompt_end_[slot]) {
    prompt_end_[slot] = 0;
    prompt_skipped_[slot] = false;
    set_skip_target(this, slot, 0);
  }
  // hit counts: the group's own (every pick of a pass A list is cold)
  const uint64_t picks = static_cast<uint64_t>(n) * cfg_.topk * (L - cfg_.first_layer);
  hit_.prompt_steps += static_cast<uint64_t>(NC);
  hit_.prompt_picks += picks;
  hit_.prompt_hot += picks - std::min(picks, cold_pairs);
  const double wall_ms = ms_since(t_all);
  if (part_ != Span::front) gst_.calls += 1, gst_.chunks += NC;  // the two parts of group A are one call
  gst_.pass_a_ms += ta, gst_.pool_ms += tp, gst_.pass_b_ms += tb, gst_.head_ms += ms_since(th), gst_.total_ms += wall_ms;
  gst_.cold_pairs += cold_pairs;
  if (pf_prof && pf_marks.size() >= 2) {
    pf_marks.back().end.wait_and_throw();
    namespace ep = sycl::info::event_profiling;
    double ms[kPfCats] = {};
    uint64_t prev_ns = 0, first_ns = 0, last_ns = 0;
    bool have_prev = false;
    for (size_t i = 0; i < pf_marks.size(); ++i) {
      uint64_t cur_ns = 0;
      try {
        cur_ns = pf_marks[i].end.get_profiling_info<ep::command_end>();
      } catch (const sycl::exception &) {
        continue;
      }
      if (!have_prev) {
        first_ns = cur_ns;
        have_prev = true;
      } else {
        const auto &mark = pf_marks[i];
        if (mark.cat >= 0 && cur_ns > prev_ns) {
          const double span = static_cast<double>(cur_ns - prev_ns) * 1e-6;
          ms[mark.cat] += span;
          if (mark.layer >= 0) {
            auto &p = pf_layers[static_cast<size_t>(mark.layer)];
            p.ms[mark.cat] += span;
            if (mark.cat == kPfMoe) p.moe[mark.part] += span;
          }
        }
      }
      prev_ns = cur_ns;
      last_ns = cur_ns;
    }
    const double gpu_span = (have_prev && last_ns > first_ns) ? static_cast<double>(last_ns - first_ns) * 1e-6 : 0.0;
    const double dense_ms = ms[kPfDense] + ms[kPfHead];
    const double gpu_sum = dense_ms + ms[kPfCsaIdx] + ms[kPfCsaAttn] + ms[kPfEngram] + ms[kPfMoe] + ms[kPfWire] + ms[kPfMhc];
    const double host_other = std::max(0.0, wall_ms - gpu_sum);
    const std::string stage = aba_            ? (!pp_ ? "PP2-B" : part_ == Span::front ? "PP2-A1" : "PP2-A2")
                              : opt_.pp2_tp4 ? (cfg_.owns(cfg_.layers - 1) ? "PP2-S1" : "PP2-S0")
                                             : ("TP" + std::to_string(nc_));
    std::fprintf(stderr,
                 "[KPROF] [PFPROF] deepseek41 prefill stage=%s pos0=%lld rows=%d parallel=%d wall=%.2fms gpu=%.2fms | "
                 "dense=%.2f (head=%.2f) csa_idx=%.2f csa_attn=%.2f engram=%.2f moe=%.2f wire=%.2f mhc=%.2f host_other=%.2f ms\n",
                 stage.c_str(), static_cast<long long>(pos0), n, parallel ? 1 : 0, wall_ms, gpu_span, dense_ms,
                 ms[kPfHead], ms[kPfCsaIdx], ms[kPfCsaAttn], ms[kPfEngram], ms[kPfMoe], ms[kPfWire], ms[kPfMhc], host_other);
    for (const auto &w : pf_wire)
      pf_layers[static_cast<size_t>(w.layer)].wire_busy +=
          static_cast<double>(w.end.get_profiling_info<ep::command_end>() - w.start.get_profiling_info<ep::command_end>()) * 1e-6;
    for (int l = cfg_.first_layer; l < L; ++l) {
      auto &p = pf_layers[static_cast<size_t>(l)];
      if (p.rows <= 0) continue;
      if (!cpu_on_) {
        std::bitset<k::kMoeMaxExperts> seen;
        const int32_t *ids = pf_ids.get() + static_cast<size_t>(l - cfg_.first_layer) * pf_stride;
        for (size_t i = static_cast<size_t>(n - p.rows) * cfg_.topk; i < pf_stride; ++i) seen.set(static_cast<size_t>(ids[i]));
        p.unique = static_cast<int>(seen.count());
      }
      const double wire = p.ms[kPfWire], busy = p.pipelined ? p.wire_busy : wire;
      const double compute = std::accumulate(std::begin(p.ms), std::end(p.ms), 0.0) - wire;
      auto moe_ms = [&](k::MoeRowsStage s) { return p.moe[static_cast<int>(s)]; };
      std::fprintf(stderr,
                   "[KPROF] [PFLAYER] deepseek41 prefill stage=%s pos0=%lld layer=%d rows=%d pipe=%d uniq=%d | "
                   "gpu=%.2f compute=%.2f wire_wait=%.2f wire_busy=%.2f hide=%.3f idx_wait=%.2f submit=%.2f | "
                   "dense=%.2f csa_idx=%.2f csa_attn=%.2f engram=%.2f moe=%.2f mhc=%.2f | "
                   "moe: route=%.2f group_prequant=%.2f gate_up=%.2f down=%.2f combine=%.2f shared=%.2f other=%.2f | "
                   "cold=%d pieces=%d drain=%.2f stream=%.2f fill=%.2f fill_wait=%.2f card_wait=%.2f ms\n",
                   stage.c_str(), static_cast<long long>(pos0), l, p.rows, p.pipelined ? 1 : 0, p.unique, compute + wire, compute,
                   wire, busy, busy > 0.0 ? 1.0 - wire / busy : 0.0, p.idx_wait, p.submit, p.ms[kPfDense], p.ms[kPfCsaIdx],
                   p.ms[kPfCsaAttn], p.ms[kPfEngram], p.ms[kPfMoe], p.ms[kPfMhc], moe_ms(k::MoeRowsStage::route),
                   moe_ms(k::MoeRowsStage::group_prequant), moe_ms(k::MoeRowsStage::gate_up), moe_ms(k::MoeRowsStage::down),
                   moe_ms(k::MoeRowsStage::combine), moe_ms(k::MoeRowsStage::shared), moe_ms(k::MoeRowsStage::other), p.cold,
                   p.pieces, p.drain, p.stream, p.fill,
                   p.fill_wait, p.card_wait);
    }
  }
  if (!cpu_on_) return;
  gst_.served = cpu_pool_[0]->group_served(), gst_.missed = cpu_pool_[0]->group_missed();
  gst_.store_bytes = G.pool[0].bytes();
  if (G.stream) gst_.fill_ms = cpu_pool_[0]->fill_us() * 1e-3;
}

}  // namespace xenithium::arch::deepseek41
