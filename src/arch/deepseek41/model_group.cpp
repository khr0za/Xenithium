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
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <future>
#include <stdexcept>
#include <string>
#include <thread>

#include "head.hpp"
#include "model_internal.hpp"
#include "prefill_schedule.hpp"
#include "xenithium/arch/deepseek41/dspark.hpp"
#include "xenithium/arch/deepseek41/engram_table.hpp"
#include "xenithium/arch/common/iq_expert_store.hpp"
#include "xenithium/arch/deepseek41/model.hpp"
#include "xenithium/arch/deepseek41/prompt_stream.hpp"
#include "xenithium/kernels/moe/moe_cpu.hpp"
#include "xenithium/kernels/moe/moe_rows.hpp"
#include "xenithium/kernels/rows.hpp"
#include "xenithium/rt/l0.hpp"
#include "xenithium/util/env.hpp"

namespace xenithium::arch::deepseek41 {

namespace k = xenithium::kernels;
using bf16 = sycl::ext::oneapi::bfloat16;

namespace {
double ms_since(std::chrono::steady_clock::time_point t0) {
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}
int env_int(const char *name, int def) { return util::env_int_or(name, def); }
constexpr int kGroupWaitMs = 60000;  // the host's bound on one pool group request

}  // namespace

void Model::setup_group(const l0::Loader &loader) {
  if (env_int("XEN_DS_PROMPT_GROUP", 1) <= 0) {  // the default is on (the DeepSeek prompt path); 0 = the step path
    ls_.prompt_group = "off (XEN_DS_PROMPT_GROUP=0)";
    return;
  }
  const PromptStreamEnv pse = prompt_stream_env();
  const bool resident = !cpu_on_ && (nc_ == 8 || opt_.pp2_tp4) && pse.on;
  if (opt_.pp2_tp4 && !resident) {
    ls_.prompt_group = "PP2 step pipeline";
    return;
  }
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
  const size_t W = sets_->mhc.shape.width(), R32 = static_cast<size_t>(k::kStepRows32);
  size_t sel_bytes = 0;  // one chunk's selections
  for (int l : cfg_.index_sources)
    if (cfg_.owns(l)) sel_bytes += R32 * (cs.top_k + 1) * 4 + (l == cs.cand_src ? R32 * (cs.cand_blocks + 1) * 4 : 0);
  const size_t per_row = W * 2 + static_cast<size_t>(H) * 2 * 2 + sizeof(k::MhcMix);
  const size_t per_chunk = k::kSegRec * 4 + sel_bytes + 64 * 8;  // + the allocations' rounding
  size_t budget = static_cast<size_t>(std::max(1, env_int("XEN_DS_PROMPT_GROUP_MIB", 512))) << 20;
  const double floor_gib = std::max(0.0, util::env_real_or("XEN_DS_PROMPT_GROUP_FLOOR_GIB", 3.0));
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
  auto buffers = [&](int rows) { return k::moe_rows_sizes(sets_->moe.shape_of(0), rows, E); };
  auto bytes32 = [](size_t count) { return std::max<size_t>(64, count * 4); };
  auto scratch = [&](const k::MoeRowsSizes &z) {
    return bytes32(z.ids) + bytes32(z.row) + (z.seg + z.blk) * 4 + 2 * 64 +
           (z.h + z.y + z.sh) * 2 + (z.sgu + z.sy) * 4;
  };
  auto extra_picks = [&](size_t rows) {
    return pse.experts ? 2 * bytes32(rows * K) + static_cast<size_t>(E) * 8 : 0;
  };
  const int want = std::max(cap, env_int("XEN_DS_PROMPT_GROUP_ROWS", opt_.pp2_tp4 ? 1024 : 4096)) / cap * cap;
  int G = 0;
  ResidentPrompt plan;
  if (resident) {
    // S0 and TP8 stage both Engram tables. S1 receives the next residual
    // and lagged mix while the current group uses the first pair.
    const size_t extra = pp_ ? W * 2 + sizeof(k::MhcMix) : kEngramLayers * kEngramDim * 2;
    auto group_bytes = [&](size_t rows) {
      return (rows + R32) * (per_row + extra) + bytes32(rows / cap * k::kSegRec) + rows / cap * sel_bytes;
    };
    auto stream_bytes = [&](size_t rows, int pass) {
      return (rows + R32) * H * 4 + rows * E * 4 + 2 * bytes32(rows * K) + 2 * bytes32(rows) +
             extra_picks(rows) + scratch(buffers(pass));
    };
    const int limit = util::env_set("XEN_DS_PROMPT_STREAM_PASS") ? pse.pass_rows : 0;
    plan = fit_resident_prompt(want, cap, limit, budget, pse.reserve_bytes(), available, group_bytes, stream_bytes);
    G = plan.rows;
  } else {
    const size_t one = per_row * cap + per_chunk;
    if (budget >= 4096 + one) G = std::min<size_t>(want, (budget - 4096) / one * cap);
  }
  if (!G) {
    ls_.prompt_group = resident && free_min < 0 ? "off (resident scratch requires a free VRAM reading)"
                                               : "off (no room for a prompt group" + floor_note + ")";
    std::fprintf(stderr, "deepseek41: prompt group %s\n", ls_.prompt_group.c_str());
    return;
  }
  auto grp = std::make_unique<Group>();
  grp->rows = G, grp->chunks = G / cap;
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
      void *p = fab_.alloc_host(bytes);
      std::memset(p, 0, bytes);
      P.mem.push_back(p);
      pin_bytes += c == 0 ? bytes : 0;
      return p;
    };
    // a chunk's buffers hold step_cap rows; the kernels' row shapes read up to 32 rows: 32 rows of slack at the end
    const size_t Rd = Rg + R32;
    P.res = static_cast<bf16 *>(dev(Rd * W * 2));
    P.x = static_cast<bf16 *>(dev(Rd * H * 2));
    P.y = static_cast<bf16 *>(dev(Rd * H * 2));
    P.mix = static_cast<k::MhcMix *>(dev(Rd * sizeof(k::MhcMix)));
    if (pp_) {
      P.next_res = static_cast<bf16 *>(dev(Rd * W * 2));
      P.next_mix = static_cast<k::MhcMix *>(dev(Rd * sizeof(k::MhcMix)));
    } else if (resident) {
      P.eng = static_cast<bf16 *>(dev(Rd * kEngramLayers * kEngramDim * 2));
      P.eng_queue = std::make_unique<sycl::queue>(fab_.card_context(c), fab_.device(c), Fabric::queue_props(fab_.profiling()));
    }
    P.seg = static_cast<int32_t *>(dev(NC * k::kSegRec * 4));
    P.sel.assign(NC, std::vector<k::CsaSel>(static_cast<size_t>(L)));
    // A single allocation keeps driver rounding independent of the chunk count.
    int32_t *cursor = sel_bytes ? static_cast<int32_t *>(dev(NC * sel_bytes)) : nullptr;
    auto take = [&](size_t n) {
      int32_t *start = cursor;
      cursor += R32 * n;
      return start;
    };
    for (size_t ch = 0; ch < NC; ++ch)
      for (int l : cfg_.index_sources) {
        if (!cfg_.owns(l)) continue;
        k::CsaSel &sl = P.sel[ch][static_cast<size_t>(l)];
        sl.ids = take(cs.top_k);
        sl.n = take(1);
        if (l == cs.cand_src) {
          sl.blocks = take(cs.cand_blocks);
          sl.nblocks = take(1);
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
  // The stream path (glm53's; prompt_stream.hpp, default off). Its VRAM: what the load kept out of the hot set
  // (stream_reserve_), cut to the room above the floor that is left after the group's buffers. The ring is what is left
  // after the stream's own buffers.
  std::string stream_note;
  if (pse.on) {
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
      for (int m = cfg_.first_layer; m < cfg_.layer_end(); ++m) {
        const auto &layout = experts_->layout(m);
        auto has_dpas = [](k::IqType t) { return t == k::IqType::iq1_s || t == k::IqType::iq2_xxs; };
        supported &= has_dpas(layout.gu) && has_dpas(layout.dn);
      }
    }
    if (!supported) {
      stream_note = "; stream off (unsupported IQ rows layout)";
    } else if (exchange_ && !pse.xchg) {
      stream_note = "; stream off (the live expert exchange is on; XEN_DS_PROMPT_STREAM_XCHG=1 keeps it on)";
    } else if (sbudget > 0) {
      for (int m = cfg_.first_layer; m < cfg_.layer_end(); ++m)
        grp->stride = std::max(grp->stride, experts_->layout(m).stride);
      const size_t router = resident ? Rg * E * 4 : 0;
      const int PR = resident ? plan.pass : pse.pass_rows;
      grp->ratio = pse.ratio, grp->pass_rows = PR;
      const auto z = buffers(PR);
      // At least four blobs per half. Budget the largest possible table count.
      const size_t tables = static_cast<size_t>(E) * 8 * ((E + 3) / 4);
      const size_t used = resident ? plan.stream_bytes :
          (Rg + R32) * H * 4 + Rg * K * 8 + Rg * 4 + static_cast<size_t>(M) * E * 8 +
          extra_picks(Rg) + tables + scratch(z) + 128 + 64 * 64;
      const size_t ring = sbudget > used ? sbudget - used : 0;
      const int slots = !resident && grp->stride ? static_cast<int>(std::min<size_t>(ring / (2 * grp->stride), k::kMoeCpuMax)) : 0;
      if (!resident && slots < 4) {
        char b[200];
        std::snprintf(b, sizeof b, "; stream off (ring %.1f MiB < 8 blobs of %.2f MiB: raise XEN_DS_PROMPT_STREAM_MIB)", static_cast<double>(ring) / 1048576.0,
                      static_cast<double>(grp->stride) / 1048576.0);
        stream_note = b;
      } else {
        grp->stream = true, grp->slots = resident ? 1 : slots, grp->pieces_max = resident ? 0 : (E + slots - 1) / slots;
        grp->overlap = pse.overlap;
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
            void *p = fab_.alloc_host(bytes);
            P.mem.push_back(p);
            pin_bytes += c == 0 ? bytes : 0;
            return p;
          };
          T.yf = static_cast<float *>(dev((Rg + R32) * H * 4));
          q.memset(T.yf, 0, (Rg + R32) * H * 4);
          T.ids = static_cast<int32_t *>(dev(Rg * K * 4));
          T.topw = static_cast<float *>(dev(Rg * K * 4));
          T.sg = static_cast<float *>(dev(Rg * 4));
          k::MoeRowsScratch &r = T.rsc;
          if (resident) {
            // The mixer finishes before CSA or the routed experts write
            // their partials. Its per-row counters stay zero between calls.
            T.hsc.part = T.yf;
            T.hsc.count = static_cast<uint32_t *>(dev(Rg * 4));
            q.memset(T.hsc.count, 0, Rg * 4);
            r.logits = static_cast<float *>(dev(router));
            r.ids = T.ids, r.topw = T.topw, r.sg = T.sg;
          }
          r.slot = static_cast<int32_t *>(dev(z.ids * 4));
          r.row = static_cast<int32_t *>(dev(z.row * 4));
          r.seg = static_cast<int32_t *>(dev(z.seg * 4));
          r.seg_n = static_cast<int32_t *>(dev(64));
          r.blk = static_cast<int32_t *>(dev(z.blk * 4));
          r.blk_n = static_cast<int32_t *>(dev(64));
          if (pse.experts) {
            r.pk_slot = static_cast<int32_t *>(dev(Rg * K * 4));
            r.pk_row = static_cast<int32_t *>(dev(Rg * K * 4));
            r.pk_eo = static_cast<int32_t *>(dev(static_cast<size_t>(E) * 8));
          }
          r.h = static_cast<bf16 *>(dev(z.h * 2));
          r.y = static_cast<bf16 *>(dev(z.y * 2));
          r.sgu = static_cast<float *>(dev(z.sgu * 4));
          r.sh = static_cast<bf16 *>(dev(z.sh * 2));
          r.sy = static_cast<float *>(dev(z.sy * 4));
          if (resident) {
            T.hot = cards_[c]->tab;
            continue;
          }
          std::vector<const uint8_t *> hot(static_cast<size_t>(M) * E, nullptr);
          for (int m = 0; m < M; ++m)
            for (int e = 0; e < E; ++e)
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
        if (resident && cap == k::row_shape(cap) && !fab_.profiling() && !util::env_int_or("XEN_DS_GROUP_CHECK", 0) &&
            !util::env_int_or("XEN_DS_PASSB_DRAIN", 0))
          dev_bytes += grp->setup_wire(*this, ring);
        gst_.ring_bytes = 2 * static_cast<size_t>(slots) * grp->stride;
        char b[520];
        std::snprintf(b, sizeof b, "; stream on: ring 2 x %d blobs of %.2f MiB per card (%.1f MiB; stream VRAM %.1f MiB of the %.2f GiB kept from the hot set), pass %d rows (%s), copies on the %s, "
                      "a layer streams when its cold pairs >= %.1f x its cold experts%s", slots, static_cast<double>(grp->stride) / 1048576.0,
                      static_cast<double>(gst_.ring_bytes) / 1048576.0, static_cast<double>(dev_bytes - dev0) / 1048576.0, static_cast<double>(stream_reserve_) / 1073741824.0, PR,
                      pse.experts ? "expert passes" : "row passes", grp->overlap ? "copy engine (overlap)" : "compute queue", grp->ratio,
                      grp->rehot ? ", hot tables rebuilt at each group call (live exchange)" : "");
        stream_note = resident ? "; stream on (resident experts, grouped XMX), pass " + std::to_string(PR) + " rows, reduction capacity " +
                                 std::to_string(grp->fold * k::kPairRows) + " rows" : b;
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
  if (!pp_) {
    grp->ids = static_cast<int32_t *>(fab_.alloc_host(Rg * sizeof(int32_t)));
    pin_bytes += Rg * sizeof(int32_t);
    const size_t eng_bytes = Rg * kEngramLayers * kEngramDim * 2;
    grp->eng = static_cast<uint16_t *>(fab_.alloc_host(eng_bytes));
    std::memset(grp->eng, 0, eng_bytes);
    pin_bytes += eng_bytes;
  }
  const size_t seg_bytes = std::max<size_t>(4096, NC * k::kSegRec * 4);
  grp->seg_host = static_cast<int32_t *>(fab_.alloc_host(seg_bytes));
  std::memset(grp->seg_host, 0, seg_bytes);
  pin_bytes += seg_bytes;
  gst_.dev_bytes = dev_bytes, gst_.pinned_bytes = pin_bytes;
  group_rows_ = G;
  group_ = std::move(grp);
  char b[256];
  std::snprintf(b, sizeof b, "on: %d rows (%d steps of %d), VRAM %zu bytes per card (group cap %.0f MiB), pinned host %zu bytes%s", G, G / cap, cap,
                dev_bytes, static_cast<double>(budget) / 1048576.0, pin_bytes, resident ? " shared" : " on card 0 including shared buffers");
  ls_.prompt_group = b + floor_note + stream_note;
  std::fprintf(stderr, "deepseek41: prompt group %s\n", ls_.prompt_group.c_str());
}

void Model::release_group() {
  if (!group_) return;
  for (int c = 0; c < nc_; ++c) fab_.compute(static_cast<size_t>(c)).wait();
  for (auto &P : group_->card) {
    if (P.eng_queue) P.eng_queue->wait();
    for (void *p : P.mem) fab_.release(p);
  }
  if (group_->seg_host) fab_.release(group_->seg_host);
  if (group_->ids) fab_.release(group_->ids);
  if (group_->eng) fab_.release(group_->eng);
  group_.reset();
  group_rows_ = 0;
}

// One MoE layer of the stream path (glm53's stream_layer, without FEW), after pass A (the queues are idle): per card, the
// hot experts' call (with the shared expert), then the cold experts in ring pieces: the pool fills the pinned half, the
// card copies it to its VRAM half and runs the piece's call. The pool fills piece k + 1 while the card copies and
// computes piece k. Host waits only, each bounded (kGroupWaitMs); no wait between the cards.
void Model::stream_layer(int m, int n) {
  Group &G = *group_;
  Sets &S = *sets_;
  const int E = cfg_.experts, slots = G.slots;
  const size_t stride = G.stride;
  using clk = std::chrono::steady_clock;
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
  for (int c = 0; c < nc_; ++c) {  // the hot experts and the shared expert, while the pools fill piece 0
    Group::StreamCard &T = G.st[c];
    k::MoeWeights w = S.moe.w[static_cast<size_t>(c)][static_cast<size_t>(m)];
    w.blobs = T.hot + static_cast<size_t>(m) * E, w.cold = nullptr;
    k::moe_rows_picks(fab_.compute(static_cast<size_t>(c)), S.moe.shape_of(c), n, std::min(n, G.pass_rows), G.card[c].x, T.ids, T.topw, w, T.rsc, T.yf, false, T.sg);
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
    k::moe_rows_picks(q, S.moe.shape_of(c), n, std::min(n, G.pass_rows), G.card[c].x, T.ids, T.topw, w, T.rsc, T.yf, true);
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

void Model::prompt(const int32_t *tokens, int n, bool all_heads, const std::function<void(int, int)> &each, int slot) {
  if (n < 1) throw std::invalid_argument("deepseek41 model: prompt of 0 tokens");
  if (slot < 0 || slot >= slots_ || pos_[slot] + n > cap_) throw std::invalid_argument("deepseek41 model: invalid prompt slot or length");
  in_prompt_ = true;  // its 1-row steps are not decode steps (XEN_DS_WARM_STOP_DECODE)
  if (experts_) experts_->scan(true);  // the direct cache: the prompt's reads do not evict the decode experts
  struct InPrompt {
    bool &f;
    ~InPrompt() { f = false; }
  } in_prompt{in_prompt_};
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
  if (pp_) {
    if (n < 1 || n > group_rows_) throw std::invalid_argument("deepseek41 PP2: invalid group length");
    return pipeline_groups(tokens, n, all_heads, each, slot);
  }
  run_group(tokens, n, all_heads, each, slot, true);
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
  const auto t_all = std::chrono::steady_clock::now();
  // With the live exchange (XEN_DS_PROMPT_STREAM_XCHG): each card's hot tables as the store places the experts now. The
  // exchange changes the store and the cards' tables only in tick(), at a decode step boundary, and prefill_group calls
  // no tick. (The exchange and the overlap mode also share Fabric::copy: wait_copy waits for a batch in flight.)
  if (G.stream && G.rehot) {
    const int E = cfg_.experts, M = cfg_.moe_layers();
    std::vector<const uint8_t *> hot(static_cast<size_t>(M) * E);
    for (int c = 0; c < nc_; ++c) {
      for (int m = 0; m < M; ++m)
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
  const size_t eng_dev_stride = static_cast<size_t>(G.rows + k::kStepRows32) * kEngramDim;
  auto rows_of = [&](int ch) { return std::min(cap, n - ch * cap); };
  auto res_of = [&](int c, int ch) { return G.card[c].res + static_cast<size_t>(ch) * cap * W; };
  auto x_of = [&](int c, int ch) { return G.card[c].x + static_cast<size_t>(ch) * cap * H; };
  auto y_of = [&](int c, int ch) { return G.card[c].y + static_cast<size_t>(ch) * cap * H; };
  auto mix_of = [&](int c, int ch) { return G.card[c].mix + static_cast<size_t>(ch) * cap; };
  t_ = StepTimes{};
  prun_.reset();
  // One pinned source per group, valid until the final head wait. The gather
  // writes directly to each card's residual while the host reads Engram rows.
  if (!pp_) std::memcpy(G.ids, tokens, static_cast<size_t>(n) * sizeof(int32_t));
  for (int ch = 0; ch < NC; ++ch) {
    G.seg_host[static_cast<size_t>(ch) * k::kSegRec + k::kSegPos] = static_cast<int32_t>(pos0 + ch * cap);
    G.seg_host[static_cast<size_t>(ch) * k::kSegRec + k::kSegSlot] = slot;
  }
  for (int c = 0; c < nc_; ++c) {
    fab_.compute(c).memcpy(G.card[c].seg, G.seg_host, static_cast<size_t>(NC) * k::kSegRec * 4);
    if (!pp_) head_->embed_group(c, G.ids, n, G.card[c].res);
    if (cpu_on_) G.pool[c].chunks = NC, G.pool[c].mail = G.card[c].mail, G.pool[c].x = reinterpret_cast<const uint16_t *>(G.card[c].xh);
  }
  // Taps use absolute positions without segment records, including on PP2 stage 1.
  if (head_->spark) head_->spark->prompt_slot(slot);
  sycl::event uploaded[kEngramLayers][kMaxCards];
  std::future<void> gather;
  if (!pp_) {
    // One reader owns the cache and sequence. Send layer 1 as its rows arrive,
    // then send layer 14 to a separate buffer behind it on each in-order queue.
    gather = std::async(NC > 1 ? std::launch::async : std::launch::deferred, [&] {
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
  // Only cold placements need the host to consume per-layer mailboxes.
  // Keep the conservative checks for profiling and non-hybrid TP8.
  const bool resident = !cpu_on_ && (opt_.pp2_tp4 || (nc_ == 8 && cards_[0]->pw.quad.dma.on())) &&
                        !profiling_ && !fab_.profiling() && !part_prof_;
  const int chk = env_int("XEN_DS_GROUP_CHECK", resident ? 0 : nc_ >= 4 ? 2 : 1);
  const bool drain_b = chk > 1 || env_int("XEN_DS_PASSB_DRAIN", !resident && nc_ >= 4 ? 1 : 0) != 0;
  const bool parallel = resident && NC > 1 && chk == 0 && !drain_b && cap == k::row_shape(cap);
  const auto sum = PromptSum::plan(n, G.fold);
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
  for (int l = cfg_.first_layer; l < L; ++l) {
    const int m = cfg_.moe_slot(l);
    const int ei = S.eng.index_of(l);
    if (gather.valid() && (ei >= 0 || l == L - 1)) gather.get();
    const size_t ls = static_cast<size_t>(l);
    if (m < 0) throw std::logic_error("deepseek41 model: every layer is MoE (Config::moe_slot)");
    // pass A
    auto t0 = std::chrono::steady_clock::now();
    auto attention_input = [&](int c, int ch) {
      const int rows = parallel ? n : rows_of(ch);
      auto &q = fab_.compute(c);
      Card &K = *cards_[c];
      const auto &scratch = parallel ? G.st[c].hsc : K.hsc;
      bf16 *res = res_of(c, ch);
      k::MhcMix *mix = mix_of(c, ch);
      const k::MhcMix *prev = l == 0 ? nullptr : mix;
      if (ei >= 0) {
        if (l > 0) k::mhc_post(q, hs, rows, res, y_of(c, ch), mix);
        auto esc = K.esc;
        auto *staged = G.card[c].eng;
        if (staged && ch == 0) q.ext_oneapi_submit_barrier({uploaded[ei][c]});
        for (int i = ch; i < (parallel ? NC : ch + 1); ++i) {
          const size_t off = static_cast<size_t>(i) * cap * kEngramDim;
          if (staged) esc.emb = staged + ei * eng_dev_stride + off;
          const auto *host = reinterpret_cast<const bf16 *>(G.eng + ei * eng_host_stride + off);
          k::engram_add(q, S.eng.shape, rows_of(i), staged ? nullptr : host, S.eng.w[c][ei], esc, res_of(c, i));
        }
      }
      if (l == cfg_.first_layer || ei >= 0)
        k::mhc_pre(q, hs, rows, res, S.mhc.attn[c][ls], scratch, S.mhc.attn_norm[c][ls], x_of(c, ch), mix, prev);
      else
        k::mhc_post_pre(q, hs, rows, res, y_of(c, ch), S.mhc.attn[c][ls], scratch, S.mhc.attn_norm[c][ls], x_of(c, ch), mix, prev);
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
      K.submit_attention(q, cfg_, S.csa, c, l, rows, bound, x_of(c, ch), y_of(c, ch),
                         G.card[c].seg + static_cast<size_t>(ch) * k::kSegRec, G.card[c].sel[ch].data(), 0, parity, partial);
    };
    auto ffn_input = [&](int c, int ch) {
      const int rows = parallel ? n : rows_of(ch);
      const size_t cs = static_cast<size_t>(c);
      auto &q = fab_.compute(cs);
      Card &K = *cards_[cs];
      const auto &scratch = parallel ? G.st[c].hsc : K.hsc;
      k::mhc_post_pre(q, hs, rows, res_of(c, ch), y_of(c, ch), S.mhc.ffn[cs][ls], scratch, S.mhc.ffn_norm[cs][ls],
                      x_of(c, ch), mix_of(c, ch), mix_of(c, ch));
      if (!cpu_on_) return;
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
      // Submit both passes on one thread per card. In-order queues keep the
      // 32-row CSA window intact and let attention and MoE reuse yf. The two
      // sums consume an even number of slots, leaving pair_parity_ unchanged.
      each_card(nc_, [&](int c) {
        auto &q = fab_.compute(c);
        auto &T = G.st[c];
        auto reduce = [&](int pass) {
          const auto &wire = sum.fold > 1 ? G.wide[c] : cards_[c]->pw;
          const int width = sum.fold * H;
          for (int i = 0; i < sum.calls; ++i) {
            const size_t off = static_cast<size_t>(sum.start(i)) * width;
            const int parity = sum.slot(pair_parity_, pass, i);
            k::pair_reduce(q, sum.start(i + 1) - sum.start(i), width, T.yf + off, &wire, parity, G.card[c].y + off);
          }
        };
        attention_input(c, 0);
        for (int ch = 0; ch < NC; ++ch) attention(c, ch, 0, T.yf + static_cast<size_t>(ch) * cap * H);
        reduce(0);
        ffn_input(c, 0);
        const auto &w = S.moe.w[c][m];
        const auto shape = S.moe.shape_of(c);
        k::moe_rows_route(q, shape, 0, n, G.card[c].x, w, T.rsc, false);
        const auto stream = std::chrono::steady_clock::now();
        k::moe_rows_picks(q, shape, n, std::min(n, G.pass_rows), G.card[c].x, T.ids, T.topw, w, T.rsc, T.yf, false, T.sg);
        const auto pass_b = std::chrono::steady_clock::now();
        reduce(1);
        if (c == 0) {
          ta += std::chrono::duration<double, std::milli>(stream - t0).count();
          const double ms = std::chrono::duration<double, std::milli>(pass_b - stream).count();
          gst_.stream_ms += ms;
          tp += ms;
          tb += ms_since(pass_b);
        }
      });
      ++gst_.stream_layers;
      continue;
    }
    pair_parity_ = prefill_chunks(nc_, NC, pair_parity_, [&](int c, int ch, int parity) {
      attention_input(c, ch);
      attention(c, ch, parity, nullptr);
      ffn_input(c, ch);
    });
    if (!cpu_on_) {
      for (int c = 0; c < nc_; ++c)
        k::moe_rows_route(fab_.compute(c), S.moe.shape_of(c), 0, n, G.card[c].x, S.moe.w[c][m], G.st[c].rsc, false);
    }
    if (chk > 0) {
      if (check_queues(false)) wire_check("pass A of layer " + std::to_string(l));
    } else if (cpu_on_) {
      head_->wait();  // the host needs the completed cold lists
    }
    ta += ms_since(t0);
    t0 = std::chrono::steady_clock::now();
    // card 0's cold pairs of this layer. A mailbox entry counts only when its layer bits are m (as in glm53): a chunk
    // with no cold picks may keep an older list where the route launch does not clear it.
    uint64_t pairs0 = 0;
    if (cpu_on_) {
      const k::MoeCpuMail *mails = G.card[0].mail;
      for (int ch = 0; ch < NC; ++ch) {
        const k::MoeCpuMail &ml = mails[ch];
        const int nm = std::min<int>(std::max(ml.n, 0), k::kMoeCpuMax);
        for (int i = 0; i < nm; ++i)
          if (static_cast<int>((ml.blob[i] >> 32) & 0x7fffffffu) == m) pairs0 += static_cast<uint64_t>(__builtin_popcount(ml.mask[i]));
      }
    }
    cold_pairs += pairs0;
    if (G.stream) {
      // each card's cold experts of this layer (first-seen order, the layer guard as above); card 0's counts choose the
      // path for both cards (the cards route the same rows the same way; each card streams its own list)
      for (int c = 0; c < nc_ && cpu_on_; ++c) {
        auto &cold = G.st[c].cold;
        cold.clear();
        for (int ch = 0; ch < NC; ++ch) {
          const k::MoeCpuMail &ml = G.card[c].mail[ch];
          const int nm = std::min<int>(std::max(ml.n, 0), k::kMoeCpuMax);
          for (int i = 0; i < nm; ++i)
            if (static_cast<int>((ml.blob[i] >> 32) & 0x7fffffffu) == m && std::find(cold.begin(), cold.end(), ml.blob[i]) == cold.end()) cold.push_back(ml.blob[i]);
        }
      }
      if (!cpu_on_ || (nc_ == 8 && G.st[0].cold.empty()) ||
          (!G.st[0].cold.empty() && static_cast<double>(pairs0) >= G.ratio * static_cast<double>(G.st[0].cold.size()))) {
        const auto tsl = std::chrono::steady_clock::now();
        stream_layer(m, n);
        gst_.stream_ms += ms_since(tsl);
        tp += ms_since(t0);
        t0 = std::chrono::steady_clock::now();
        pair_parity_ = prefill_chunks(nc_, NC, pair_parity_, [&](int c, int ch, int parity) {
          const size_t off = static_cast<size_t>(ch) * cap * H;
          k::pair_reduce(fab_.compute(c), rows_of(ch), H, G.st[c].yf + off,
                         &cards_[c]->pw, parity, G.card[c].y + off);
        });
        finish_b(l);
        tb += ms_since(t0);
        ++gst_.stream_layers;
        continue;
      }
      ++gst_.pool_layers;
    }
    each_card(nc_, [&](int c) { cpu_pool_[c]->run_group(G.pool[c], kGroupWaitMs); });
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
        sc.route = K.msc.route + m;
        sc.hits = nullptr;
        k::moe_decode(q, S.moe.shape_of(c), rows, x_of(c, ch), S.moe.w[static_cast<size_t>(c)][static_cast<size_t>(m)], sc, &K.mw, moe_parity_,
                      y_of(c, ch), 0, 0, &cpu_link_[c]);
      }
      moe_parity_ ^= 1;
    }
    finish_b(l);
    tb += ms_since(t0);
  }
  // the head: the last chunk (all_heads: every chunk), after the last layer's FFN post (as submit_step)
  const auto th = std::chrono::steady_clock::now();
  if (!cfg_.owns(cfg_.layers - 1)) {
    // Stage 0 hands off every row after F19. Its queued peer copies
    // fence these writes before the next group reuses the pinned inputs.
    hs.rows_cap = n;
    for (int c = 0; c < nc_; ++c)
      k::mhc_post(fab_.compute(c), hs, n, res_of(c, 0), y_of(c, 0), mix_of(c, 0));
  } else if (!project) {
    // No vocab or pick for an interior group. Retire its input buffers.
    if (check_queues(false)) wire_check("intermediate prompt group");
    for (int c = 0; c < nc_ && cpu_on_; ++c) cpu_pool_[c]->serve_group(nullptr);
    cpu_timeout_check();
  }
  for (int ch = all_heads ? 0 : NC - 1; project && ch < NC; ++ch) {
    const int rows = rows_of(ch);
    std::vector<const k::MhcMix *> prev(static_cast<size_t>(nc_));
    for (int c = 0; c < nc_; ++c) {
      auto &q = fab_.compute(static_cast<size_t>(c));
      q.memcpy(head_->res(c), res_of(c, ch), static_cast<size_t>(rows) * W * 2);
      k::mhc_post(q, hs, rows, head_->res(c), y_of(c, ch), mix_of(c, ch));
      prev[static_cast<size_t>(c)] = mix_of(c, ch);  // F_39
    }
    head_->final_norm(rows, hs, prev.data());
    head_->lm_pick(rows);
    if (ch != NC - 1) head_->wait();
    if (ch == NC - 1) {  // the checks of a step, once per call
      const uint32_t e = check_queues(true);
      for (int c = 0; c < nc_ && cpu_on_; ++c) cpu_pool_[c]->serve_group(nullptr);
      cpu_timeout_check();
      if (e) throw std::runtime_error("deepseek41 model: a mailbox wait timed out (wire error bits " + std::to_string(e) + ")" + wire_captures());
    }
    if (each) each(ch * cap, rows);
  }
  pos_[slot] += n;
  // hit counts: the group's own (every pick of a pass A list is cold)
  const uint64_t picks = static_cast<uint64_t>(n) * cfg_.topk * (L - cfg_.first_layer);
  hit_.prompt_steps += static_cast<uint64_t>(NC);
  hit_.prompt_picks += picks;
  hit_.prompt_hot += picks - std::min(picks, cold_pairs);
  gst_.calls += 1, gst_.chunks += NC;
  gst_.pass_a_ms += ta, gst_.pool_ms += tp, gst_.pass_b_ms += tb, gst_.head_ms += ms_since(th), gst_.total_ms += ms_since(t_all);
  gst_.cold_pairs += cold_pairs;
  if (!cpu_on_) return;
  gst_.served = cpu_pool_[0]->group_served(), gst_.missed = cpu_pool_[0]->group_missed();
  gst_.store_bytes = G.pool[0].bytes();
  if (G.stream) gst_.fill_ms = cpu_pool_[0]->fill_us() * 1e-3;
}

}  // namespace xenithium::arch::deepseek41
