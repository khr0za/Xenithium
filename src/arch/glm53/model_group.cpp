// Xenithium · glm53 Model: the prompt group pass (XEN_PROMPT_GROUP, model.hpp prefill_group).
//
// Why: at 32 rows per step the CPU pool reads each cold expert for about 1.2 rows, so a long prompt reads about 1.9 TB
// of cold weights (about half of the prompt time waits for the pool). Layer-major over a group of chunks, the pool gets
// one request per layer with every chunk's rows (MoeCpuGroup): each cold expert is read once per group.
// Per layer: pass A (each chunk in order: mHC, attention, mHC, then the dense FFN or moe_route_group, which writes the
// chunk's cold list into its own mailbox and its x rows into the group's host x); one wait for both cards; both pools'
// group requests at the same time; pass B (each chunk's moe_decode, unchanged: its pool request is answered from the
// group's store). The MLA caches and KDA states advance chunk by chunk, as in the step path, and every kernel gets the
// step path's inputs, so the bits are the step path's.
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <stdexcept>
#include <string>
#include <thread>

#include "head.hpp"
#include "xenithium/arch/common/iq_expert_store.hpp"
#include "xenithium/rt/l0.hpp"
#include "model_internal.hpp"
#include "prompt_group_memory.hpp"
#include "xenithium/arch/glm53/model.hpp"
#include "xenithium/kernels/moe/moe_cpu.hpp"
#include "xenithium/kernels/moe/moe_pairs.hpp"
#include "xenithium/kernels/rows.hpp"
#include "xenithium/util/env.hpp"

namespace xenithium::arch::glm53 {

namespace k = xenithium::kernels;
using bf16 = sycl::ext::oneapi::bfloat16;

namespace {
double ms_since(std::chrono::steady_clock::time_point t0) {
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}
int env_int(const char *name, int def) { return util::env_int_or(name, def); }
constexpr int kGroupWaitMs = 60000;  // the host's bound on one pool group request (a long prompt's layer takes about 0.5 s)
}  // namespace

// The pools' group requests at the same time: fn(c) for each card c that want(c) names, cards 1.. on their own threads and
// card 0 on the caller's. Every thread ends before the first error is thrown again.
template <class Want, class Fn>
void each_pool(int nc, Want want, Fn fn) {
  std::exception_ptr err[kMaxCards];
  std::thread t[kMaxCards];
  for (int c = 1; c < nc; ++c)
    if (want(c))
      t[c] = std::thread([&, c] {
        try {
          fn(c);
        } catch (...) {
          err[c] = std::current_exception();
        }
      });
  try {
    if (want(0)) fn(0);
  } catch (...) {
    err[0] = std::current_exception();
  }
  for (int c = 1; c < nc; ++c)
    if (t[c].joinable()) t[c].join();
  for (int c = 0; c < nc; ++c)
    if (err[c]) std::rethrow_exception(err[c]);
}

void Model::setup_group(const l0::Loader &loader) {
  const int want = env_int("XEN_PROMPT_GROUP", opt_.prompt_group.rows);
  if (want <= 0) {
    ls_.prompt_group = "off";
    return;
  }
  // Every expert in VRAM (no CPU pool): the group runs the stream path's hot call only (moe_rows_picks on the hot tables:
  // each expert decoded about once per pass, not once per row). XEN_PROMPT_GROUP_HOT=0: the step path.
  const bool hot_only = !cpu_on_;
  if (hot_only && env_int("XEN_PROMPT_GROUP_HOT", 1) == 0) {
    ls_.prompt_group = "off (no CPU pool: every expert is in VRAM; XEN_PROMPT_GROUP_HOT=0)";
    return;
  }
  const int H = cfg_.hidden, cap = step_cap_;
  const size_t W = sets_->mhc.shape.width();
  const size_t chunk_bytes = prompt_chunk_bytes(cap, H, W);
  const int budget_mib = std::max(1, env_int("XEN_PROMPT_GROUP_MIB", kDefaultPromptGroupMiB));
  size_t budget = static_cast<size_t>(budget_mib) << 20;
  // The floor: each card keeps XEN_PROMPT_GROUP_FLOOR_GIB (3.0) of VRAM free after the group buffers and the ring (room
  // for the driver and other users of the card). The budget is cut to the free VRAM now less the floor less 64 MiB for the allocation rounding.
  const double floor_gib = util::env_real_or("XEN_PROMPT_GROUP_FLOOR_GIB", 3.0);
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
  if (free_min >= 0) {
    const double room = (free_min - floor_gib) * 1073741824.0 - 64.0 * 1048576.0;
    char b[160];
    std::snprintf(b, sizeof b, "; free VRAM before it %.2f GiB (lowest card), floor %.2f GiB", free_min, floor_gib);
    floor_note = b;
    if (room < static_cast<double>(budget)) {
      budget = room > 0 ? static_cast<size_t>(room) : 0;
      floor_note += ": budget cut";
    }
  }
  if (budget < kPromptGroupStateBytes + chunk_bytes) {
    ls_.prompt_group = "off (no VRAM room for one step above the floor" + floor_note + ")";
    std::fprintf(stderr, "glm53: prompt group %s\n", ls_.prompt_group.c_str());
    return;
  }
  const int fit = static_cast<int>((budget - kPromptGroupStateBytes) / chunk_bytes) * cap;
  const int G = std::min(want / cap * cap < cap ? cap : want / cap * cap, fit);
  if (G < cap) {
    ls_.prompt_group = "off (XEN_PROMPT_GROUP_MIB too small for one step)";
    return;
  }
  auto grp = std::make_unique<Group>();
  grp->rows = G, grp->chunks = G / cap;
  const size_t R = static_cast<size_t>(G), NC = static_cast<size_t>(grp->chunks);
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
      void *p = fab_.alloc_host(bytes);
      std::memset(p, 0, bytes);
      P.mem.push_back(p);
      pin_bytes += c == 0 ? bytes : 0;
      return p;
    };
    P.res = static_cast<bf16 *>(dev(R * W * 2));
    P.x = static_cast<bf16 *>(dev(R * H * 2));
    P.y = static_cast<bf16 *>(dev(R * H * 2));
    P.mix = static_cast<k::MhcMix *>(dev(R * sizeof(k::MhcMix)));
    P.seg = static_cast<int32_t *>(dev(NC * k::kSegRec * 4));
    P.state = static_cast<uint32_t *>(dev(kPromptGroupStateBytes));
    k::moe_cpu_state_init(q, P.state);
    P.mail = static_cast<k::MoeCpuMail *>(pin(NC * sizeof(k::MoeCpuMail)));
    P.xh = static_cast<bf16 *>(pin(NC * k::kMoeCpuRows * H * 2));  // chunk c at rows [c x kMoeCpuRows, ...) (MoeCpuGroup::x)
    q.wait();
  }
  // The stream path: what is left of the budget after the group buffers and the stream's own buffers is the ring.
  // The stream path builds each MoE slot's hot table once, here: with the live expert exchange on (hot sets change), off.
  const bool xchg_stream = env_int("XEN_PROMPT_STREAM_XCHG", opt_.prompt_group.stream_xchg ? 1 : 0) != 0;
  std::string stream_note = opt_.exchange.on && !xchg_stream ? "stream off (the live expert exchange is on; XEN_PROMPT_STREAM_XCHG=1 keeps it on)" : "stream off (XEN_PROMPT_STREAM=0)";
  if (hot_only || (env_int("XEN_PROMPT_STREAM", 1) != 0 && (!opt_.exchange.on || xchg_stream))) {
    const int E = cfg_.experts, M = cfg_.moe_layers(), K = cfg_.topk;
    const int PR = std::max(32, env_int("XEN_PROMPT_STREAM_PASS", 512));
    grp->ratio = util::env_real_or("XEN_PROMPT_STREAM_RATIO", 12.0);
    grp->pass_rows = PR;
    for (int m = 0; m < M; ++m) grp->stride = std::max(grp->stride, experts_->layout(m).stride);
    const auto z = k::moe_rows_sizes(sets_->moe.shape_of(0), PR, sets_->moe.w[0][0].router.n);
    const size_t scratch = (z.ids + z.row + z.seg + z.blk) * 4 + 128 + (z.h + z.y + z.sh) * 2 + (z.sgu + z.sy) * 4;
    // XEN_PROMPT_STREAM_EXPERTS=1: moe_rows_picks' expert passes (one sort of the call's picks; each expert decoded about once
    // per call): 3 more index arrays per card, sized for the group's rows. 0 (the model's default; the server's is 1): row passes.
    const bool xp = env_int("XEN_PROMPT_STREAM_EXPERTS", opt_.prompt_group.stream_experts ? 1 : 0) != 0;
    const size_t fixed = prompt_stream_fixed_bytes(R, H, E, M, K, scratch, xp);
    const size_t used = dev_bytes + fixed;
    const size_t ring = budget > used ? budget - used : 0;
    // Keep the measured ring depth for the default group. A custom group size or budget can use the available room.
    const int limit = want == kDefaultPromptGroupRows && budget_mib == kDefaultPromptGroupMiB ? kDefaultPromptRingSlots : k::kMoeCpuMax;
    const int slots = hot_only ? 0 : prompt_ring_slots(ring, E, grp->stride, limit);
    if (!hot_only && slots < 4) {
      char b[160];
      std::snprintf(b, sizeof b, "stream off (ring %.1f MiB < 8 blobs of %.2f MiB: lower XEN_PROMPT_GROUP)", static_cast<double>(ring) / 1048576.0,
                    static_cast<double>(grp->stride) / 1048576.0);
      stream_note = b;
    } else {
      grp->stream = true, grp->hot_only = hot_only, grp->slots = slots, grp->pieces_max = hot_only ? 0 : (E + slots - 1) / slots;
      grp->overlap = !hot_only && env_int("XEN_PROMPT_STREAM_OVERLAP", opt_.prompt_group.stream_overlap ? 1 : 0) != 0;
      grp->rehot = !hot_only && opt_.exchange.on;
      grp->few = hot_only ? 0 : std::max(0, env_int("XEN_PROMPT_STREAM_FEW", opt_.prompt_group.stream_few));
      if (grp->few > 0) {  // the outputs and the lists fit in ring half 1 (VRAM)
        const size_t per = static_cast<size_t>(H) * 4 + 12;
        grp->few_cap = static_cast<int>(std::min<size_t>(static_cast<size_t>(std::max(1, env_int("XEN_PROMPT_STREAM_FEW_PAIRS", 1024))),
                                                         (static_cast<size_t>(slots) * grp->stride - 4) / per));
      }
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
          void *p = fab_.alloc_host(bytes);
          P.mem.push_back(p);
          pin_bytes += c == 0 ? bytes : 0;
          return p;
        };
        T.yf = static_cast<float *>(dev(R * H * 4));
        T.ids = static_cast<int32_t *>(dev(R * K * 4));
        T.topw = static_cast<float *>(dev(R * K * 4));
        T.sg = static_cast<float *>(dev(R * 4));
        k::MoeRowsScratch &r = T.rsc;
        r.slot = static_cast<int32_t *>(dev(z.ids * 4));
        r.row = static_cast<int32_t *>(dev(z.row * 4));
        r.seg = static_cast<int32_t *>(dev(z.seg * 4));
        r.seg_n = static_cast<int32_t *>(dev(64));
        r.blk = static_cast<int32_t *>(dev(z.blk * 4));
        r.blk_n = static_cast<int32_t *>(dev(64));
        if (xp) {
          r.pk_slot = static_cast<int32_t *>(dev(R * K * 4));
          r.pk_row = static_cast<int32_t *>(dev(R * K * 4));
          r.pk_eo = static_cast<int32_t *>(dev(static_cast<size_t>(E) * 8));
        }
        r.h = static_cast<bf16 *>(dev(z.h * 2));
        r.y = static_cast<bf16 *>(dev(z.y * 2));
        r.sgu = static_cast<float *>(dev(z.sgu * 4));
        r.sh = static_cast<bf16 *>(dev(z.sh * 2));
        r.sy = static_cast<float *>(dev(z.sy * 4));
        std::vector<const uint8_t *> hot(static_cast<size_t>(M) * E, nullptr);
        for (int m = 0; m < M; ++m)
          for (int e = 0; e < E; ++e)
            if (experts_->hot(m, e)) hot[static_cast<size_t>(m) * E + e] = experts_->card_blob(m, e, c);
        T.hot = static_cast<const uint8_t **>(dev(hot.size() * 8));
        q.memcpy(T.hot, hot.data(), hot.size() * 8).wait();
        if (hot_only) continue;  // no cold expert: no piece tables, no ring
        const size_t tb = static_cast<size_t>(grp->pieces_max) * E * 8;
        T.tab = static_cast<const uint8_t **>(dev(tb));
        T.tab_host = static_cast<const uint8_t **>(pin(tb));
        for (int h = 0; h < 2; ++h) {
          T.vram[h] = static_cast<uint8_t *>(dev(static_cast<size_t>(slots) * grp->stride));
          T.pin[h] = static_cast<uint8_t *>(pin(static_cast<size_t>(slots) * grp->stride));
        }
        T.cold.reserve(static_cast<size_t>(E));
        if (grp->few > 0) T.few_pin = static_cast<uint8_t *>(pin(static_cast<size_t>(grp->few_cap) * (static_cast<size_t>(H) * 4 + 12) + 4));
      }
      char fw[160] = "";
      if (grp->few > 0) std::snprintf(fw, sizeof fw, ", cold experts with < %d pairs on the pool (at most %d pairs)", grp->few, grp->few_cap);
      if (grp->rehot) std::snprintf(fw + std::strlen(fw), sizeof fw - std::strlen(fw), ", hot tables rebuilt at each group prompt (live exchange)");
      char b[460];
      if (hot_only)
        std::snprintf(b, sizeof b, "every expert in VRAM: each MoE layer runs the group's rows on the hot tables, pass %d rows (%s), no pool, no ring", PR, xp ? "expert passes" : "row passes");
      else
        std::snprintf(b, sizeof b, "stream on: ring 2 x %d blobs of %.2f MiB per card, pass %d rows (%s), copies on the %s, a layer streams when its cold pairs >= %.1f x its cold experts%s", slots,
                      static_cast<double>(grp->stride) / 1048576.0, PR, xp ? "expert passes" : "row passes", grp->overlap ? "copy engine (overlap)" : "compute queue", grp->ratio, fw);
      stream_note = b;
    }
  }
  grp->seg_host = static_cast<int32_t *>(fab_.alloc_host(std::max<size_t>(4096, NC * k::kSegRec * 4)));
  std::memset(grp->seg_host, 0, std::max<size_t>(4096, NC * k::kSegRec * 4));
  gst_.dev_bytes = dev_bytes, gst_.pinned_bytes = pin_bytes;
  group_rows_ = G;
  group_ = std::move(grp);
  char b[256];
  std::snprintf(b, sizeof b, "on: %d rows (%d steps of %d; asked %d), VRAM %.1f MiB per card (budget %.0f MiB), pinned host %.1f MiB per card; ", G, G / cap,
                cap, want, static_cast<double>(dev_bytes) / 1048576.0, static_cast<double>(budget) / 1048576.0, static_cast<double>(pin_bytes) / 1048576.0);
  ls_.prompt_group = b + stream_note + floor_note;
  {
    std::string after = "; VRAM free after it:";
    for (int c = 0; c < nc_; ++c) {
      char f[48];
      std::snprintf(f, sizeof f, " card %d %.2f GiB", c, free_gib(c));
      after += f;
    }
    ls_.prompt_group += after;
  }
  std::fprintf(stderr, "glm53: prompt group %s\n", ls_.prompt_group.c_str());
}

void Model::release_group() {
  if (!group_) return;
  for (auto &P : group_->card)
    for (void *p : P.mem) fab_.release(p);
  if (group_->seg_host) fab_.release(group_->seg_host);
  group_.reset();
}

// One MoE layer of the stream path, after pass A (the queues are idle): per card, the hot experts' call (with the shared
// expert), then the cold experts in ring pieces: the pool fills the pinned half, the card copies it to its VRAM half and
// runs the piece's call. The pool fills piece k + 1 while the card copies and computes piece k. Host waits only, each
// bounded (kGroupWaitMs); no wait between the cards.
void Model::stream_layer(int m, int n) {
  Group &G = *group_;
  Sets &S = *sets_;
  const int E = cfg_.experts, slots = G.slots;
  const size_t stride = G.stride;
  using clk = std::chrono::steady_clock;
  auto wait_ev = [&](sycl::event &e) {
    const auto end = clk::now() + std::chrono::milliseconds(kGroupWaitMs);
    while (e.get_info<sycl::info::event::command_execution_status>() != sycl::info::event_command_status::complete) {
      if (clk::now() > end) throw std::runtime_error("glm53 model: a prompt stream copy took longer than " + std::to_string(kGroupWaitMs) + " ms");
      std::this_thread::yield();
    }
  };
  int np[kMaxCards] = {}, most = 0;
  for (int c = 0; c < nc_ && slots > 0; ++c)  // hot_only: no ring (slots 0), no piece
    np[c] = (static_cast<int>(G.st[c].cold.size()) + slots - 1) / slots, most = std::max(most, np[c]);
  if (most > G.pieces_max) throw std::logic_error("glm53 model: prompt stream: more pieces than tables");
  auto piece_n = [&](int c, int k) { return std::min(slots, static_cast<int>(G.st[c].cold.size()) - k * slots); };
  auto start = [&](int c, int k) {
    Group::StreamCard &T = G.st[c];
    T.fill.n = piece_n(c, k), T.fill.handle = T.cold.data() + static_cast<size_t>(k) * slots, T.fill.ring = T.pin[k & 1], T.fill.stride = stride;
    cpu_pool_[static_cast<size_t>(c)]->start_fill(T.fill);
  };
  for (int c = 0; c < nc_; ++c)
    if (np[c] > 0) start(c, 0);
  for (int c = 0; c < nc_; ++c) {  // the hot experts and the shared expert, while the pools fill piece 0
    Group::StreamCard &T = G.st[c];
    k::MoeWeights w = S.moe.w[static_cast<size_t>(c)][static_cast<size_t>(m)];
    w.blobs = T.hot + static_cast<size_t>(m) * E, w.cold = nullptr;
    const auto ev = k::moe_rows_picks(fab_.compute(static_cast<size_t>(c)), S.moe.shape_of(c), n, G.pass_rows, G.card[c].x, T.ids, T.topw, w, T.rsc, T.yf, false, T.sg);
    if (prun_ && c == 0) {
      prun_->moe.push_back(ev);
      part_mark(kPartMoe);
    }
    if (T.few_n > 0) {  // XEN_PROMPT_STREAM_FEW: the pool's outputs (few_split) -> ring half 1 -> added to the partial
      auto &q = fab_.compute(static_cast<size_t>(c));
      const size_t cp = static_cast<size_t>(G.few_cap), H = static_cast<size_t>(cfg_.hidden);
      q.memcpy(T.vram[1], T.few_pin, static_cast<size_t>(T.few_n) * H * 4);
      q.memcpy(T.vram[1] + cp * H * 4, T.few_pin + cp * H * 4, (3 * cp + 1) * 4);
      const auto *li = reinterpret_cast<const int32_t *>(T.vram[1] + cp * H * 4);  // pe, urow, uoff
      k::moe_pairs_add(q, T.few_u, cfg_.hidden, cfg_.topk, li + cp, li + 2 * cp, li, reinterpret_cast<const float *>(T.vram[1]), T.ids, T.topw, T.yf);
      T.cmp[1] = q.ext_oneapi_submit_barrier();  // overlap: piece 1's copy into ring half 1 waits for it
      T.few_n = T.few_u = 0;
    }
  }
  // piece k's table (pinned host): each of its experts -> its blob in VRAM half k & 1
  auto piece_tab = [&](int c, int k) {
    Group::StreamCard &T = G.st[c];
    const int pn = piece_n(c, k), h = k & 1;
    const uint8_t **tab = T.tab_host + static_cast<size_t>(k) * E;
    std::fill(tab, tab + E, nullptr);
    for (int i = 0; i < pn; ++i) {
      const uint64_t hd = T.cold[static_cast<size_t>(k) * slots + i];
      const int e = static_cast<int>(hd & 0xffffffffu);
      if (static_cast<int>((hd >> 32) & 0x7fffffffu) != m || e < 0 || e >= E) throw std::logic_error("glm53 model: prompt stream: a handle of another layer");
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
    const auto ev = k::moe_rows_picks(q, S.moe.shape_of(c), n, G.pass_rows, G.card[c].x, T.ids, T.topw, w, T.rsc, T.yf, true);
    if (prun_ && c == 0) {
      prun_->moe.push_back(ev);
      part_mark(kPartMoe);
    }
    if (c == 0) gst_.streamed += static_cast<uint64_t>(piece_n(c, k)), gst_.stream_bytes += static_cast<uint64_t>(piece_n(c, k)) * stride;
  };
  if (G.overlap) {
    // The copies run on the card's copy engine. It has one command list: a new copy waits until the last one is done, so
    // the host checks that first (bounded). Piece k (ring half h = k & 1): its copy needs the pool's fill of k and the
    // call of piece k - 2 (that call read vram[h]); its call needs the copy, which the host sees done before the submit.
    // So piece k's call runs while piece k + 1's copy runs, and the pool fills piece k + 1 while piece k's copy runs.
    auto wait_copy = [&](int c) {
      l0::Queue &cq = fab_.copy(static_cast<size_t>(c));
      const auto end = clk::now() + std::chrono::milliseconds(kGroupWaitMs);
      while (!cq.done()) {
        if (clk::now() > end) throw std::runtime_error("glm53 model: a prompt stream copy (copy engine) took longer than " + std::to_string(kGroupWaitMs) + " ms");
        std::this_thread::yield();
      }
    };
    for (int k = 0; k < most; ++k) {
      for (int c = 0; c < nc_; ++c)
        if (k < np[c]) cpu_pool_[static_cast<size_t>(c)]->wait_fill(kGroupWaitMs);
      for (int c = 0; c < nc_; ++c) {
        if (k >= np[c]) continue;
        Group::StreamCard &T = G.st[c];
        const int h = k & 1;
        wait_ev(T.cmp[h]);  // piece k - 2's call is done with vram[h]
        wait_copy(c);       // piece k - 1's copy is done: pin[h ^ 1] is free
        fab_.copy(static_cast<size_t>(c)).copy(T.vram[h], T.pin[h], static_cast<size_t>(piece_n(c, k)) * stride, false);
        if (k + 1 < np[c]) start(c, k + 1);
      }
      for (int c = 0; c < nc_; ++c) {
        if (k >= np[c]) continue;
        const uint8_t **tab = piece_tab(c, k);
        wait_copy(c);  // piece k is in vram[k & 1]
        piece_call(c, k, tab);
        G.st[c].cmp[k & 1] = fab_.compute(static_cast<size_t>(c)).ext_oneapi_submit_barrier();
      }
    }
    return;
  }
  for (int k = 0; k < most; ++k) {
    for (int c = 0; c < nc_; ++c)
      if (k < np[c]) cpu_pool_[static_cast<size_t>(c)]->wait_fill(kGroupWaitMs);
    for (int c = 0; c < nc_; ++c) {
      if (k >= np[c]) continue;
      Group::StreamCard &T = G.st[c];
      const int h = k & 1;
      const uint8_t **tab = piece_tab(c, k);
      T.dma[h] = fab_.compute(static_cast<size_t>(c)).memcpy(T.vram[h], T.pin[h], static_cast<size_t>(piece_n(c, k)) * stride);
      piece_call(c, k, tab);
    }
    for (int c = 0; c < nc_; ++c)
      if (k + 1 < np[c]) {
        wait_ev(G.st[c].dma[(k + 1) & 1]);  // piece k - 1's copy out of that pinned half is done
        start(c, k + 1);
      }
  }
}

// XEN_PROMPT_STREAM_FEW: per card, the cold experts with fewer than G.few pairs (fewest first, at most few_cap pairs in
// all) leave the stream list. The pool computes them: run_group on the chunks' mailboxes, cut down to those experts (pass
// A is done, the card does not read them again in this layer). Their outputs go to few_pin, sorted by group row, then
// expert id; stream_layer copies them to the card and adds them after the hot experts' call.
void Model::few_split(int m, int chunks, int cap, const std::vector<std::pair<uint64_t, int>> *pe) {
  Group &G = *group_;
  const size_t H = static_cast<size_t>(cfg_.hidden);
  const auto t0 = std::chrono::steady_clock::now();
  std::vector<uint64_t> few[kMaxCards];
  bool any = false;
  for (int c = 0; c < nc_; ++c) {
    Group::StreamCard &T = G.st[c];
    T.few_n = T.few_u = 0;
    std::vector<std::pair<int, uint64_t>> v;  // (pairs, handle)
    for (const auto &p : pe[c])
      if (p.second > 0 && p.second < G.few) v.emplace_back(p.second, p.first);
    std::stable_sort(v.begin(), v.end(), [](const auto &a, const auto &b) { return a.first < b.first; });
    int tot = 0;
    for (const auto &x : v) {
      if (tot + x.first > G.few_cap) break;
      tot += x.first, few[c].push_back(x.second);
    }
    if (few[c].empty()) continue;
    any = true;
    auto is_few = [&](uint64_t h) { return std::find(few[c].begin(), few[c].end(), h) != few[c].end(); };
    for (int ch = 0; ch < chunks; ++ch) {
      k::MoeCpuMail &ml = G.card[c].mail[ch];
      const int nm = std::min<int>(std::max(ml.n, 0), k::kMoeCpuMax);
      int j = 0;
      for (int i = 0; i < nm; ++i)
        if (is_few(ml.blob[i])) ml.mask[j] = ml.mask[i], ml.mask_hi[j] = ml.mask_hi[i], ml.blob[j] = ml.blob[i], ++j;
      ml.n = j;
    }
    T.cold.erase(std::remove_if(T.cold.begin(), T.cold.end(), is_few), T.cold.end());
    if (c == 0) gst_.few_pool_experts += few[c].size(), gst_.few_pool_pairs += static_cast<uint64_t>(tot);
  }
  if (!any) return;
  each_pool(nc_, [&](int c) { return !few[c].empty(); }, [&](int c) { cpu_pool_[c]->run_group(G.pool[c], kGroupWaitMs); });
  struct Pair {
    int row, e, a;
  };
  std::vector<Pair> L;
  for (int c = 0; c < nc_; ++c) {
    if (few[c].empty()) continue;
    Group::StreamCard &T = G.st[c];
    const k::MoeCpuGroup &g = G.pool[c];
    L.clear();
    for (int x = 0; x < g.experts(); ++x) {
      const uint64_t hd = g.handle[static_cast<size_t>(x)];
      const int e = static_cast<int>(hd & 0xffffffffu);
      if (static_cast<int>((hd >> 32) & 0x7fffffffu) != m || e < 0 || e >= cfg_.experts) throw std::logic_error("glm53 model: prompt few-row experts: a handle of another layer");
      for (int a = g.pair0[static_cast<size_t>(x)]; a < g.pair0[static_cast<size_t>(x) + 1]; ++a) {
        const size_t idx = static_cast<size_t>(g.xr[static_cast<size_t>(a)] - g.x) / H;  // chunk ch's row r at ch x kMoeCpuRows + r
        L.push_back({static_cast<int>(idx / k::kMoeCpuRows) * cap + static_cast<int>(idx % k::kMoeCpuRows), e, a});
      }
    }
    if (static_cast<int>(L.size()) > G.few_cap) throw std::logic_error("glm53 model: prompt few-row experts: more pairs than the cap");
    std::sort(L.begin(), L.end(), [](const Pair &a, const Pair &b) { return a.row != b.row ? a.row < b.row : a.e < b.e; });
    const size_t cp = static_cast<size_t>(G.few_cap);
    float *v = reinterpret_cast<float *>(T.few_pin);
    int32_t *li = reinterpret_cast<int32_t *>(T.few_pin + cp * H * 4), *urow = li + cp, *uoff = li + 2 * cp;
    int u = 0;
    for (size_t p = 0; p < L.size(); ++p) {
      std::memcpy(v + p * H, g.yr[static_cast<size_t>(L[p].a)], H * 4);
      li[p] = L[p].e;
      if (p == 0 || L[p].row != L[p - 1].row) urow[u] = L[p].row, uoff[u] = static_cast<int32_t>(p), ++u;
    }
    uoff[u] = static_cast<int32_t>(L.size());
    T.few_n = static_cast<int>(L.size()), T.few_u = u;
  }
  gst_.few_pool_ms += ms_since(t0);
}

void Model::prefill_group(const int32_t *tokens, int n, bool all_heads, const std::function<void(int, int)> &each, int slot) {
  if (!group_) throw std::logic_error("glm53 model: prefill_group without XEN_PROMPT_GROUP");
  Group &G = *group_;
  if (n < 1 || n > G.rows) throw std::invalid_argument("glm53 model: prefill_group takes 1.." + std::to_string(G.rows) + " tokens");
  if (slot < 0 || slot >= slots_) throw std::invalid_argument("glm53 model: slot " + std::to_string(slot) + " of " + std::to_string(slots_));
  if (pos_[slot] + n > cap_) throw std::runtime_error("glm53 model: the prompt passes the context (" + std::to_string(cap_) + " tokens)");
  for (int r = 0; r < n; ++r)
    if (tokens[r] < 0 || tokens[r] >= cfg_.vocab) throw std::invalid_argument("glm53 model: token id outside the vocabulary");
  mtp_before(slot, tokens[0]);
  const auto t_all = std::chrono::steady_clock::now();
  // The live exchange: each card's hot tables as the store places the experts now. This needs two facts of today's code:
  // the exchange changes the store and the cards' tables only in tick(), at a decode step boundary, and prefill_group
  // calls no tick. (The exchange and the overlap mode also share Fabric::copy: wait_copy waits for a batch in flight.)
  if (G.stream && G.rehot) {
    const int E = cfg_.experts, M = cfg_.moe_layers();
    std::vector<const uint8_t *> hot(static_cast<size_t>(M) * E);
    for (int c = 0; c < nc_; ++c) {
      for (int m = 0; m < M; ++m)
        for (int e = 0; e < E; ++e) hot[static_cast<size_t>(m) * E + e] = experts_->hot(m, e) ? experts_->card_blob(m, e, c) : nullptr;
      sycl::event ev = fab_.compute(static_cast<size_t>(c)).memcpy(G.st[c].hot, hot.data(), hot.size() * 8);
      const auto end = std::chrono::steady_clock::now() + std::chrono::milliseconds(kGroupWaitMs);
      while (ev.get_info<sycl::info::event::command_execution_status>() != sycl::info::event_command_status::complete) {
        if (std::chrono::steady_clock::now() > end) throw std::runtime_error("glm53 model: the hot table copy took longer than " + std::to_string(kGroupWaitMs) + " ms");
        std::this_thread::yield();
      }
    }
  }
  Sets &S = *sets_;
  const auto &hs = S.mhc.shape;
  const int L = cfg_.layers, H = cfg_.hidden, cap = step_cap_, NC = (n + cap - 1) / cap;
  const size_t W = hs.width();
  auto rows_of = [&](int ch) { return std::min(cap, n - ch * cap); };
  auto res_of = [&](int c, int ch) { return G.card[c].res + static_cast<size_t>(ch) * cap * W; };
  auto x_of = [&](int c, int ch) { return G.card[c].x + static_cast<size_t>(ch) * cap * H; };
  auto y_of = [&](int c, int ch) { return G.card[c].y + static_cast<size_t>(ch) * cap * H; };
  auto mix_of = [&](int c, int ch) { return G.card[c].mix + static_cast<size_t>(ch) * cap; };
  t_ = StepTimes{};
  prun_.reset();
  if (part_prof_) {
    prun_ = std::make_unique<PartRun>();
    part_mark(-1);
  }
  // The chunks' position records and embeddings (set_ids waits for the queues: the ids' pinned buffer is read at run time)
  for (int ch = 0; ch < NC; ++ch) {  // each chunk's record: its first position, the sequence's state slot
    G.seg_host[static_cast<size_t>(ch) * k::kSegRec + k::kSegPos] = static_cast<int32_t>(pos_[slot] + ch * cap);
    G.seg_host[static_cast<size_t>(ch) * k::kSegRec + k::kSegSlot] = slot;
  }
  for (int c = 0; c < nc_; ++c)
    fab_.compute(static_cast<size_t>(c)).memcpy(G.card[c].seg, G.seg_host, static_cast<size_t>(NC) * k::kSegRec * 4);
  for (int ch = 0; ch < NC; ++ch) {
    const int rows = rows_of(ch);
    head_->set_ids(tokens + static_cast<size_t>(ch) * cap, rows);
    head_->embed(rows);
    for (int c = 0; c < nc_; ++c) fab_.compute(static_cast<size_t>(c)).memcpy(res_of(c, ch), head_->res(c), static_cast<size_t>(rows) * W * 2);
  }
  if (prun_) part_mark(kPartRest);
  for (int c = 0; c < nc_; ++c) {
    G.pool[c].chunks = NC, G.pool[c].mail = G.card[c].mail, G.pool[c].x = reinterpret_cast<const uint16_t *>(G.card[c].xh);
  }
  uint64_t cold_pairs = 0;
  double ta = 0, tp = 0, tb = 0;
  for (int l = 0; l < L; ++l) {
    const int m = cfg_.moe_slot(l);
    const size_t ls = static_cast<size_t>(l);
    // pass A
    auto t0 = std::chrono::steady_clock::now();
    for (int ch = 0; ch < NC; ++ch) {
      const int rows = rows_of(ch);
      const int64_t bound = bound_bucket(pos_[slot] + static_cast<int64_t>(ch) * cap + rows);
      for (int c = 0; c < nc_; ++c) {
        auto &q = fab_.compute(static_cast<size_t>(c));
        Card &K = *cards_[static_cast<size_t>(c)];
        const size_t cs = static_cast<size_t>(c);
        if (l == 0)
          k::mhc_pre(q, hs, rows, res_of(c, ch), S.mhc.attn[cs][ls], K.hsc, S.mhc.attn_norm[cs][ls], x_of(c, ch), mix_of(c, ch));
        else
          k::mhc_post_pre(q, hs, rows, res_of(c, ch), y_of(c, ch), S.mhc.attn[cs][ls], K.hsc, S.mhc.attn_norm[cs][ls], x_of(c, ch), mix_of(c, ch));
        if (prun_ && c == 0) part_mark(kPartMhc);
        if (cfg_.is_mla(l)) {
          k::MlaStep st;
          st.pos = G.card[c].seg + static_cast<size_t>(ch) * k::kSegRec;
          st.pos_bound = static_cast<int>(bound);
          st.stride = k::kSegRec;
          st.seg_rows = 0;
          k::mla_decode(q, S.mla.shape_of(c), rows, x_of(c, ch), S.mla.w[cs][ls], K.lc[ls], st, K.lsc, &K.pw, pair_parity_, y_of(c, ch));
        } else {
          k::kda_decode(q, S.kda.shape_of(c), rows, x_of(c, ch), S.kda.w[cs][ls], K.kst[ls], K.ksc, &K.pw, pair_parity_, y_of(c, ch),
                        k::KdaSegs{G.card[c].seg + static_cast<size_t>(ch) * k::kSegRec, k::kSegRec, 0});
        }
        if (prun_ && c == 0) part_mark(cfg_.is_mla(l) ? kPartMla : kPartKda);
      }
      pair_parity_ ^= 1;
      for (int c = 0; c < nc_; ++c) {
        auto &q = fab_.compute(static_cast<size_t>(c));
        Card &K = *cards_[static_cast<size_t>(c)];
        const size_t cs = static_cast<size_t>(c);
        k::mhc_post_pre(q, hs, rows, res_of(c, ch), y_of(c, ch), S.mhc.ffn[cs][ls], K.hsc, S.mhc.ffn_norm[cs][ls], x_of(c, ch), mix_of(c, ch));
        if (prun_ && c == 0) part_mark(kPartMhc);
        if (m < 0) {
          ffn_decode(q, rows, x_of(c, ch), S.ffn.w[cs][ls], S.ffn.inter_c, S.ffn.act_clamp, K.fsc, &K.pw, pair_parity_, y_of(c, ch));
          if (prun_ && c == 0) part_mark(kPartDenseFfn);
        } else {
          k::MoeScratch sc = K.msc;
          // The in-order queue extracts the picks before the next chunk overwrites the layer's record.
          // The CPU pool keeps only its own mail and x for each chunk.
          sc.route = K.route(m);
          sc.hits = nullptr;
          k::MoeCpuLink lk = cpu_link_[c];
          lk.mail = G.card[c].mail + ch;
          lk.x = G.card[c].xh + static_cast<size_t>(ch) * k::kMoeCpuRows * H;
          lk.state = G.card[c].state;
          const auto ev = k::moe_route_group(q, S.moe.shape_of(c), rows, x_of(c, ch), S.moe.w[cs][static_cast<size_t>(m)], sc, lk);
          if (G.stream) {  // the chunk's picks for moe_rows_picks (rows [ch x cap, ...) of the group)
            Group::StreamCard &T = G.st[c];
            const size_t r0 = static_cast<size_t>(ch) * cap;
            k::moe_route_picks(q, S.moe.shape_of(c), sc.route, rows, T.ids + r0 * cfg_.topk, T.topw + r0 * cfg_.topk, T.sg + r0);
          }
          if (prun_ && c == 0) {
            prun_->moe.push_back(ev);
            part_mark(kPartMoe);
          }
        }
      }
      if (m < 0) pair_parity_ ^= 1;
    }
    if (m < 0) {
      ta += ms_since(t0);
      continue;
    }
    // one wait for both cards (their waits are bounded on the card), then both pools' group requests
    for (int c = 0; c < nc_; ++c) fab_.compute(static_cast<size_t>(c)).wait_and_throw();
    ta += ms_since(t0);
    t0 = std::chrono::steady_clock::now();
    // The layer's cold experts and pairs from the chunks' mailboxes. Card 0's counts choose the path for both cards (the
    // cards route the same rows the same way; each card streams its own list).
    uint64_t pairs0 = 0;
    std::vector<std::pair<uint64_t, int>> pe[kMaxCards];  // stream path: each card's cold experts (first-seen order) and their pairs
    for (int c = 0; c < nc_; ++c) {
      if (G.stream) G.st[c].cold.clear();
      for (int ch = 0; ch < NC; ++ch) {
        const k::MoeCpuMail &ml = G.card[c].mail[ch];
        const int nm = std::min<int>(std::max(ml.n, 0), k::kMoeCpuMax);
        for (int i = 0; i < nm; ++i) {
          const int pc = __builtin_popcountll(ml.row_mask(i));
          const bool here = static_cast<int>((ml.blob[i] >> 32) & 0x7fffffffu) == m;
          if (c == 0 && here) pairs0 += static_cast<uint64_t>(pc);
          // A chunk with no cold picks has n = 0 (moe_route_group clears it), so every handle here is of this layer; the
          // layer check only guards the stream path's list.
          if (G.stream && here) {
            auto it = std::find_if(pe[c].begin(), pe[c].end(), [&](const auto &p) { return p.first == ml.blob[i]; });
            if (it == pe[c].end()) pe[c].emplace_back(ml.blob[i], pc);
            else it->second += pc;
          }
        }
      }
      if (G.stream)
        for (const auto &p : pe[c]) G.st[c].cold.push_back(p.first);
    }
    const auto &pe0 = pe[0];
    cold_pairs += pairs0;
    if (G.hot_only || (G.stream && !G.st[0].cold.empty() && static_cast<double>(pairs0) >= G.ratio * static_cast<double>(G.st[0].cold.size()))) {
      for (const auto &p : pe0) {
        const int b = p.second < 4 ? 0 : p.second < 8 ? 1 : p.second < 16 ? 2 : p.second < 32 ? 3 : 4;
        ++gst_.few_experts[b], gst_.few_pairs[b] += static_cast<uint64_t>(p.second);
      }
      const auto tsl = std::chrono::steady_clock::now();
      if (G.few > 0) few_split(m, NC, cap, pe);
      stream_layer(m, n);
      gst_.stream_ms += ms_since(tsl);
      tp += ms_since(t0);
      t0 = std::chrono::steady_clock::now();
      for (int ch = 0; ch < NC; ++ch) {  // pass B: the two cards' partials -> the block output (bf16)
        const int rows = rows_of(ch);
        for (int c = 0; c < nc_; ++c) {
          auto &q = fab_.compute(static_cast<size_t>(c));
          k::pair_reduce(q, rows, H, G.st[c].yf + static_cast<size_t>(ch) * cap * H, &cards_[static_cast<size_t>(c)]->pw, pair_parity_, y_of(c, ch));
          if (prun_ && c == 0) part_mark(kPartMoe);
        }
        pair_parity_ ^= 1;
      }
      tb += ms_since(t0);
      ++gst_.stream_layers;
      continue;
    }
    ++gst_.pool_layers;
    each_pool(nc_, [](int) { return true; }, [&](int c) { cpu_pool_[c]->run_group(G.pool[c], kGroupWaitMs); });
    for (int c = 0; c < nc_; ++c) cpu_pool_[c]->serve_group(&G.pool[c]);  // pass A is done: no request is in flight
    tp += ms_since(t0);
    // pass B
    t0 = std::chrono::steady_clock::now();
    for (int ch = 0; ch < NC; ++ch) {
      const int rows = rows_of(ch);
      for (int c = 0; c < nc_; ++c) {
        auto &q = fab_.compute(static_cast<size_t>(c));
        Card &K = *cards_[static_cast<size_t>(c)];
        k::MoeScratch sc = K.msc;
        sc.route = K.route(m);
        const auto ev = k::moe_decode(q, S.moe.shape_of(c), rows, x_of(c, ch), S.moe.w[static_cast<size_t>(c)][static_cast<size_t>(m)], sc, &K.mw,
                                      moe_parity_, y_of(c, ch), 0, 0, &cpu_link_[c]);
        if (prun_ && c == 0) {
          prun_->moe.push_back(ev);
          part_mark(kPartMoe);
        }
      }
      moe_parity_ ^= 1;
    }
    tb += ms_since(t0);
  }
  // the head: the last chunk (all_heads: every chunk), after the last layer's FFN post. The MTP drafter, when it follows
  // this sequence, takes every chunk's normed hidden: the earlier chunks then run the norm (no lm_head unless all_heads)
  // and the drafter's passes, the last chunk's passes run late as a step's do (model.hpp).
  const auto th = std::chrono::steady_clock::now();
  const bool mtp = mtp_follows(slot);
  for (int ch = all_heads || mtp ? 0 : NC - 1; ch < NC; ++ch) {
    const int rows = rows_of(ch);
    const bool pick = all_heads || ch == NC - 1;
    for (int c = 0; c < nc_; ++c) {
      auto &q = fab_.compute(static_cast<size_t>(c));
      q.memcpy(head_->res(c), res_of(c, ch), static_cast<size_t>(rows) * W * 2);
      k::mhc_post(q, hs, rows, head_->res(c), y_of(c, ch), mix_of(c, ch));
    }
    if (prun_) part_mark(kPartMhc);
    head_->final_norm(rows);
    if (pick) head_->lm_pick(rows);
    if (prun_) part_mark(kPartRest);
    head_->wait();
    if (ch == NC - 1) {  // the checks of a step, once per call
      for (int c = 0; c < nc_ && cpu_on_; ++c) cpu_pool_[c]->serve_group(nullptr);
      cpu_timeout_check();
      if (const uint32_t e = wire_errors()) throw std::runtime_error("glm53 model: a mailbox wait timed out (wire error bits " + std::to_string(e) + ")" + wire_captures(pos_[slot], n));
    }
    if (pick && each) each(ch * cap, rows);
    mtp_after(slot, pos_[slot] + static_cast<int64_t>(ch) * cap, tokens + static_cast<size_t>(ch) * cap, rows);
    if (mtp && ch < NC - 1) mtp_feed(slot, tokens[static_cast<size_t>(ch + 1) * cap]);
  }
  pos_[slot] += n;
  if (prun_) {
    part_collect(n);
    prun_.reset();
  }
  // hit counts: the group's own (every pick of a pass A list is cold)
  const uint64_t picks = static_cast<uint64_t>(n) * cfg_.topk * cfg_.moe_layers();
  hit_.prompt_steps += static_cast<uint64_t>(NC);
  hit_.prompt_picks += picks;
  hit_.prompt_hot += picks - std::min(picks, cold_pairs);
  gst_.calls += 1, gst_.chunks += NC;
  gst_.pass_a_ms += ta, gst_.pool_ms += tp, gst_.pass_b_ms += tb, gst_.head_ms += ms_since(th), gst_.total_ms += ms_since(t_all);
  gst_.cold_pairs += cold_pairs;
  if (cpu_on_) {
    gst_.served = cpu_pool_[0]->group_served(), gst_.missed = cpu_pool_[0]->group_missed();
    gst_.store_bytes = G.pool[0].bytes();
    gst_.fill_ms = cpu_pool_[0]->fill_us() * 1e-3;
  }
}

}  // namespace xenithium::arch::glm53
