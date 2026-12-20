#include "xenithium/arch/glm53/model.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <thread>
#include <tuple>

#include <unistd.h>

#include "head.hpp"
#include "model_internal.hpp"
#include "xenithium/arch/common/iq_expert_store.hpp"
#include "xenithium/arch/glm53/mtp_drafter.hpp"
#include "xenithium/kernels/comm/wait_bound.hpp"
#include "xenithium/kernels/rows.hpp"
#include "xenithium/load/dense_store.hpp"
#include "xenithium/model/arch.hpp"
#include "xenithium/model/config.hpp"
#include "xenithium/model/route_counts.hpp"
#include "xenithium/rt/l0.hpp"
#include "xenithium/util/env.hpp"
#include "xenithium/util/host_mem.hpp"

#include <mutex>
#include <unordered_map>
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

void ready_hop3_peer_copies(xenithium::Fabric &fab, std::array<float *, 8> &pbuf, std::array<float *, 8> &mbuf) {
  for (int c = 0; c < 8; ++c) fab.compute(static_cast<size_t>(c)).wait();
  for (int c = 0; c < 8; ++c) {
    const int p = c ^ 4;
    void *tmp = fab.alloc(static_cast<size_t>(c), 64);
    auto &q = fab.compute(static_cast<size_t>(c));
    q.memcpy(tmp, pbuf[static_cast<size_t>(p)], 64).wait();
    q.memcpy(pbuf[static_cast<size_t>(p)], tmp, 64).wait();
    q.memcpy(tmp, mbuf[static_cast<size_t>(p)], 64).wait();
    q.memcpy(mbuf[static_cast<size_t>(p)], tmp, 64).wait();
    fab.release(tmp);
  }
}
}  // namespace

namespace xenithium::arch::glm53 {

namespace k = xenithium::kernels;
using bf16 = sycl::ext::oneapi::bfloat16;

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
    return static_cast<double>(static_cast<int64_t>(e.get_profiling_info<ep::command_end>() - e.get_profiling_info<ep::command_start>())) * 1e-6;
  } catch (const sycl::exception &) {
    return 0;
  }
}

// The card test of the server's pool-timeout recovery (XEN_GLM_TEST_POOL_STALL_FILE, off by default): ms the next pool
// request sleeps before its first expert, once (the card's wait then times out, the late job ends after it).
std::atomic<int> g_test_stall_ms{0};

constexpr size_t kMlaRingElems = 16 * 256;  // one slot's ring of one MLA layer (MlaCache::ring), bf16
constexpr int kPrefixSnapsMax = 256;        // prefix-cache snapshots the model holds at most

// The CPU pool's view of a cold expert: the GGUF map through the store (MoeCpuShape::resolve).
k::IqExpertView resolve_cold(void *ctx, uint64_t handle, int card) {
  if (g_test_stall_ms.load(std::memory_order_relaxed) != 0)
    if (const int ms = g_test_stall_ms.exchange(0)) std::this_thread::sleep_for(std::chrono::milliseconds(ms));
  return static_cast<const common::IqExpertStore *>(ctx)->resolve(handle, card);
}

// The same through the store's direct cache (MoeCpuShape::pin / unpin): the full slab, or the cache of slots.
k::IqPin pin_cold(void *ctx, uint64_t handle, int card) {
  if (g_test_stall_ms.load(std::memory_order_relaxed) != 0)
    if (const int ms = g_test_stall_ms.exchange(0)) std::this_thread::sleep_for(std::chrono::milliseconds(ms));
  return static_cast<common::IqExpertStore *>(ctx)->pin(handle, card);
}
void unpin_cold(void *ctx, int slot) { static_cast<common::IqExpertStore *>(ctx)->unpin(slot); }

// Starts the store's cold pre-warm: the cold experts' GGUF ranges go to the page cache on a thread of the store, inside
// MemAvailable - kIqPrewarmKeep. XEN_PRELOAD_COLD = 0: never. 1 (any other value): up to the bound, best rank first,
// also when only a part of the cold experts fits. Unset or empty: only when all the cold experts fit the bound.
void start_cold_prewarm(common::IqExpertStore &st, uint64_t cold) {
  const std::optional<std::string_view> v = util::env_text("XEN_PRELOAD_COLD");
  const bool whole_only = !v || v->empty();
  if (cold == 0) return;
  if (!whole_only && *v == "0") {
    std::fprintf(stderr, "glm53: cold pre-warm: off (XEN_PRELOAD_COLD=0)\n");
    return;
  }
  const uint64_t bound = common::IqExpertStore::cold_prewarm_bound();
  const uint64_t planned = st.start_cold_prewarm(bound, whole_only, "glm53");
  std::fprintf(stderr, "glm53: cold pre-warm: cold experts %.2f GiB, bound %.2f GiB (min of MemAvailable - %.0f GiB and cgroup room - 4 GiB), planned %.2f GiB, mode %s\n",
               static_cast<double>(cold) / kGiB, static_cast<double>(bound) / kGiB, static_cast<double>(common::kIqPrewarmKeep) / kGiB,
               static_cast<double>(planned) / kGiB, whole_only ? "all or nothing (XEN_PRELOAD_COLD unset)" : "up to the bound (XEN_PRELOAD_COLD=1)");
}

}  // namespace

Model::Model(const l0::Loader &loader, Fabric &fab, const std::string &dir, const ModelOptions &opt)
    : fab_(fab), opt_(opt), ck_(model::Checkpoint::open(dir)) {
  const auto t_all = std::chrono::steady_clock::now();
  if (fab.size() != 2 && fab.size() != 4 && fab.size() != static_cast<size_t>(kMaxCards)) throw std::runtime_error("glm53 model: runs on 2, 4, or 8 cards (TP2/TP4/TP8)");
  nc_ = static_cast<int>(fab.size());
  if (opt.step_rows_cap < 1 || opt.step_rows_cap > k::kStepRows32) throw std::invalid_argument("glm53 model: step_rows_cap 1..32");
  step_cap_ = opt.step_rows_cap;
  if (util::env_is_one("XEN_MTP_PROFILE")) mprof_.on = true;
  if (const char *e = util::env_value("XEN_PROFILE_STEP")) {
    if (!fab.profiling()) {
      std::fprintf(stderr, "glm53 step profile: off: XEN_PROFILE_STEP needs a Fabric with queue profiling\n");
    } else {
      sprof_ = std::make_unique<StepProf>();
      if (const int n = std::atoi(e); n >= 2) sprof_->period = n;
      std::fprintf(stderr,
                   "glm53 step profile: on (XEN_PROFILE_STEP): 1 decode step in %d is a profiled step. COST: a profiled step runs as single "
                   "launches with a barrier after each part on each card, not as a graph replay: it is slower than the other steps, and its "
                   "parts hold the host's submit gaps (each block's host line gives both wall times). The other steps run as before, on "
                   "queues with profiling on. One block of lines for each %d profiled steps; ms per profiled step. The draft pass and KDA "
                   "recovery times come from XEN_MTP_PROFILE=1 (it waits for each recovery)\n",
                   sprof_->period, StepProf::kBlock);
    }
  }
  if (opt.slots < 1 || opt.slots > kMaxSlots || opt.slots > k::kStepRows32) throw std::invalid_argument("glm53 model: slots 1.." + std::to_string(kMaxSlots));
  slots_ = opt.slots;
  std::fill(std::begin(spec_run_), std::end(spec_run_), -1);
  if (opt.spec_rows != 0 && (opt.spec_rows < 2 || opt.spec_rows > std::min(kSpecRowsMax, step_cap_)))
    throw std::invalid_argument("glm53 model: spec_rows 0 or 2.." + std::to_string(std::min(kSpecRowsMax, step_cap_)));
  // a cold expert has no copy a card can read: the pool computes every one a row routes to
  if (opt.moe_cpu.pct != 100 || opt.moe_cpu.min_cold != 1)
    throw std::invalid_argument("glm53 model: moe_cpu pct must be 100 and min_cold 1 (no kernel may read a cold expert)");
  const auto mc = model::ModelConfig::load(dir);
  const auto arch = model::open_arch(mc);
  cfg_ = Config::parse(mc);
  cap_ = std::max<int64_t>(k::kMlaPage, (opt.context + k::kMlaPage - 1) / k::kMlaPage * k::kMlaPage);
  if (cap_ > (int64_t{1} << 30)) throw std::invalid_argument("glm53 model: context too large");
  graphs_on_ = opt.graphs && opt.dump_dir.empty();
  const int H = cfg_.hidden, L = cfg_.layers, M = cfg_.moe_layers(), E = cfg_.experts;

  // ---- dense weights, the head, the layer sets ----
  model::DeployParams p;
  p.cards = nc_;
  p.rows = step_cap_;
  p.context = cap_;
  p.seqs = 1;
  const auto plan = arch->dense_plan(ck_, p);
  dense_ = std::make_unique<load::DenseStore>(fab);
  dense_->load(ck_, plan, opt.threads);
  ls_.dense_s = dense_->stats().total_s;
  for (int c = 0; c < nc_; ++c) ls_.dense_bytes[static_cast<size_t>(c)] = dense_->stats().card_alloc.at(static_cast<size_t>(c));
  head_ = std::make_unique<Head>(fab, *dense_, cfg_);
  const SetAlloc set_alloc = [this](int c, size_t bytes) {
    void *ptr = fab_.alloc(static_cast<size_t>(c), bytes);
    set_mem_.push_back(ptr);
    return ptr;
  };
  sets_ = std::make_unique<Sets>(Sets{MhcSet::from(*dense_, cfg_, nc_), KdaSet::from(fab, *dense_, cfg_, nc_, set_alloc),
                                      MlaSet::from(*dense_, cfg_, nc_), FfnSet::from(*dense_, cfg_, nc_), MoeSet::from(*dense_, cfg_, nc_)});
  Sets &S = *sets_;
  seg_pin_ = static_cast<int32_t *>(fab.alloc_host(4096));
  std::memset(seg_pin_, 0, 4096);

  // Batched drafting (model.hpp): a KDA copy and a drafter state per slot, and each KDA layer's projection rows for the
  // largest verify step of several sequences.
  batch_on_ = slots_ > 1 && opt.spec_rows > 1 && opt.mtp_batch_depth != 0 && (!opt.mtp_dir.empty() || opt.test_draft);
  {
    int keep = std::max(1, opt.spec_rows);
    for (int n = 2; n <= slots_; ++n) keep = std::max(keep, n * (1 + batch_depth(n)));
    keep_rows_ = k::row_shape(keep);
  }

  // ---- per card: step buffers, states, MLA caches, scratch, wires ----
  const size_t R = static_cast<size_t>(k::kStepRows32);
  const size_t P = static_cast<size_t>(cap_ / k::kMlaPage);  // MLA pages per slot
  const size_t NS = static_cast<size_t>(slots_);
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
    K.mix = static_cast<k::MhcMix *>(dev(R * sizeof(k::MhcMix)));
    K.hsc.part = static_cast<float *>(dev(k::mhc_part_floats(S.mhc.shape) * 4));
    K.hsc.count = static_cast<uint32_t *>(dev(k::mhc_count_words(S.mhc.shape) * 4));  // zero (the kernel keeps it so)
    K.seg = static_cast<int32_t *>(dev(k::kSegRec * kMaxSlots * 4));
    K.err = static_cast<uint32_t *>(dev(256));
    K.pw.inbox = static_cast<uint32_t *>(alloc_intra_socket_mailbox(fab, this, c, nc_, k::pair_wire_words(H, nc_) * 4));
    K.mem.push_back(K.pw.inbox);
    K.pw.error = K.err;
    // KDA
    const auto ksh = S.kda.shape_of(c);
    K.ksc.proj = static_cast<float *>(dev(R * ksh.qkv_n() * 4));
    K.ksc.lr = static_cast<float *>(dev(R * ksh.lr_n() * 4));
    K.ksc.core = static_cast<bf16 *>(dev(R * ksh.width() * 2));
    K.ksc.partial = static_cast<float *>(dev(R * H * 4));
    K.kst.resize(static_cast<size_t>(L));
    for (int l : S.kda.layers) {
      K.kst[static_cast<size_t>(l)].S = static_cast<float *>(dev(NS * k::kda_S_elems(ksh) * 4));
      K.kst[static_cast<size_t>(l)].win = static_cast<float *>(dev(NS * k::kda_win_elems(ksh) * 4));
    }
    if (opt.spec_rows > 0) {
      K.snap = static_cast<float *>(dev((batch_on_ ? NS : 1) * S.kda.layers.size() * (k::kda_S_elems(ksh) + k::kda_win_elems(ksh)) * 4));
      const size_t kr = S.kda.layers.size() * static_cast<size_t>(keep_rows_);
      K.kproj = static_cast<float *>(dev(kr * ksh.qkv_n() * 4));
      K.klr = static_cast<float *>(dev(kr * ksh.lr_n() * 4));
    }
    // MLA: every token of each slot's context in every layer's cache; slot s owns pages [s P, s P + P) (with one slot:
    // the identity page table)
    const auto lsh = S.mla.shape_of(c);
    {
      std::vector<int32_t> ident(NS * P);
      for (size_t i = 0; i < NS * P; ++i) ident[i] = static_cast<int32_t>(i);
      K.pages = static_cast<int32_t *>(dev(NS * P * 4));
      q.memcpy(K.pages, ident.data(), NS * P * 4).wait();
    }
    K.lc.resize(static_cast<size_t>(L));
    for (int l : S.mla.layers) {
      k::MlaCache &mc_ = K.lc[static_cast<size_t>(l)];
      k::mla_alloc_latent(mc_, NS * P, k::mla_int8(), dev);
      mc_.kc = static_cast<bf16 *>(dev(NS * P * k::mla_page_kc_elems() * 2));
      mc_.ring = static_cast<bf16 *>(dev(NS * kMlaRingElems * 2));
      mc_.pages = K.pages;
      mc_.max_tokens = static_cast<int>(cap_);
      mc_.slot_pages = slots_ > 1 ? static_cast<int>(P) : 0;
    }
    auto &ls = K.lsc;
    ls.ya = static_cast<float *>(dev(R * lsh.a_n() * 4));
    ls.yi = static_cast<float *>(dev(R * lsh.ia_n() * 4));
    ls.qr = static_cast<bf16 *>(dev(R * lsh.q_rank * 2));
    ls.yq = static_cast<float *>(dev(R * lsh.q_n() * 4));
    ls.yiq = static_cast<float *>(dev(R * lsh.iq_n() * 4));
    ls.qabs = static_cast<bf16 *>(dev(R * lsh.hq() * lsh.latent * 2));
    ls.kg = static_cast<bf16 *>(dev(R * 2 * lsh.idx_dim * 2));
    ls.iw = static_cast<float *>(dev(R * lsh.idx_heads * 4));
    ls.nblk = static_cast<int32_t *>(dev(R * 4));
    ls.score = static_cast<uint32_t *>(dev(k::mla_score_words(static_cast<int>(cap_), k::kStepRows32) * 4));
    ls.cand_key = static_cast<uint32_t *>(dev(R * 16 * 512 * 4));
    ls.cand_id = static_cast<int32_t *>(dev(R * 16 * 512 * 4));
    ls.cand_n = static_cast<int32_t *>(dev(R * 16 * 4));
    ls.sel = static_cast<int32_t *>(dev(R * 512 * 4));
    ls.sel_n = static_cast<int32_t *>(dev(R * 4));
    ls.part = static_cast<float *>(dev(k::mla_part_floats(lsh, k::kStepRows32) * 4));
    ls.ol = static_cast<bf16 *>(dev(R * lsh.hq() * lsh.latent * 2));
    ls.attn = static_cast<bf16 *>(dev(R * lsh.o_k() * 2));
    ls.partial = static_cast<float *>(dev(R * H * 4));
    // dense FFN
    K.fsc.gu = static_cast<float *>(dev(R * 2 * S.ffn.inter_c * 4));
    K.fsc.h = static_cast<bf16 *>(dev(R * S.ffn.inter_c * 2));
    K.fsc.partial = static_cast<float *>(dev(R * H * 4));
    // Only route_ids needs records after the layer. It reads card 0.
    const auto msh = S.moe.shape_of(c);
    K.msc.logits = static_cast<float *>(dev(R * S.moe.w[static_cast<size_t>(c)][0].router.n * 4));
    K.retain_layer_routes = c == 0 && (opt.retain_layer_routes || mprof_.on);
    const int routes = K.retain_layer_routes ? M : 1;
    K.msc.route = static_cast<k::MoeRoute *>(dev(sizeof(k::MoeRoute) * static_cast<size_t>(routes)));
    K.msc.h = static_cast<bf16 *>(dev(k::moe_h_elems(msh) * 2));
    K.msc.partial = static_cast<float *>(dev(k::moe_partial_elems(msh) * 4));
    K.mw.inbox = static_cast<uint32_t *>(alloc_intra_socket_mailbox(fab, this, c, nc_, k::moe_wire_words(msh) * 4));
    K.mem.push_back(K.mw.inbox);
    K.mw.error = K.err + 16;
    // the first timed-out take's record of each wire (comm/wire.hpp): armed here (dev zeroed the words between), read
    // only after an error word was seen (wire_captures)
    q.fill(K.err + k::kWireCapAt, k::kWireCapArmed, 1);
    q.fill(K.err + 16 + k::kWireCapAt, k::kWireCapArmed, 1);
    q.wait();
    cards_.push_back(std::move(card));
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
        void *p = fab.alloc_host(bytes);
        K.mem.push_back(p);
        std::memset(p, 0, bytes);
        return p;
      };
      const bool hop3_host = util::env_is_one("XEN_TP8_HOP3_HOST");
      pq.dma.buf[static_cast<size_t>(c)] = static_cast<float *>(hop3_host ? halloc(db) : dalloc(db));
      mq.dma.buf[static_cast<size_t>(c)] = static_cast<float *>(hop3_host ? halloc(db) : dalloc(db));
      pq.dma.flags[static_cast<size_t>(c)] = static_cast<uint32_t *>(halloc(k::kOctDmaFlagBytes));
      mq.dma.flags[static_cast<size_t>(c)] = static_cast<uint32_t *>(halloc(k::kOctDmaFlagBytes));
      pw_hold[static_cast<size_t>(c)] = static_cast<float *>(dalloc(hb));
      mw_hold[static_cast<size_t>(c)] = static_cast<float *>(dalloc(hb));
      pw_sent[static_cast<size_t>(c)] = static_cast<uint32_t *>(dalloc(k::kOctDmaFlagBytes));
      mw_sent[static_cast<size_t>(c)] = static_cast<uint32_t *>(dalloc(k::kOctDmaFlagBytes));
      q.wait();
    }
    if (!util::env_is_one("XEN_TP8_HOP3_HOST")) ready_hop3_peer_copies(fab, pq.dma.buf, mq.dma.buf);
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
      }
    } else {
      K.pw.peer_inbox = cards_[static_cast<size_t>(c ^ 1)]->pw.inbox;
      K.mw.peer_inbox = cards_[static_cast<size_t>(c ^ 1)]->mw.inbox;
    }
    k::pair_wire_init(q, H, K.pw.inbox, nc_).wait();
    k::moe_wire_init(q, S.moe.shape_of(c), K.mw.inbox).wait();
  }

  // ---- the MTP drafter: before the hot experts, which take the VRAM that is left ----
  if (!opt.mtp_dir.empty()) {
    MtpDrafterOptions mo;
    mo.context = static_cast<int>(cap_);
    mo.threads = opt.threads;
    mo.states = batch_on_ ? slots_ : 1;
    mtp_ = std::make_unique<GlmMtpDrafter>(fab, *dense_, *head_, cfg_, opt.mtp_dir, mo);
    track_ = std::make_unique<MtpTrack<GlmMtpDrafter>>(*mtp_, slots_, !batch_on_);
    for (int c = 0; c < nc_; ++c) ls_.mtp_bytes[static_cast<size_t>(c)] = mtp_->vram_bytes(c);
  }

  // ---- the routed experts: hot ones in the VRAM that is left, cold ones in the GGUF page cache ----
  std::vector<double> rank;  // [MoE slot][expert]
  {
    double free_now = -1;
    for (int c = 0; c < nc_; ++c) {
      const auto v = l0::vram_state(loader.info(fab.rank_index(static_cast<size_t>(c))));
      if (!v.ok) {
        free_now = -1;
        break;
      }
      free_now = free_now < 0 ? static_cast<double>(v.free) : std::min(free_now, static_cast<double>(v.free));
    }
    if (free_now < 0 && opt.hot_bytes_per_card < 0) throw std::runtime_error("glm53 model: sysman free VRAM unavailable; set hot_bytes_per_card");
    int64_t hot = opt.hot_bytes_per_card;
    if (free_now >= 0) {
      ls_.free_after_dense_gib = free_now / kGiB;
      const int64_t room = std::max<int64_t>(0, static_cast<int64_t>(free_now - opt.reserve_gib * kGiB));
      hot = hot < 0 ? room : std::min(hot, room);
    }
    if (!opt.rank_file.empty()) {
      const auto all = model::read_route_counts(opt.rank_file, L, E);
      rank.assign(all.begin() + static_cast<std::ptrdiff_t>(cfg_.dense_layers) * E, all.end());
    }
    common::IqStoreConfig sc;
    sc.first_layer = cfg_.dense_layers, sc.layers = M, sc.experts = E, sc.hidden = H, sc.inter = cfg_.moe_inter, sc.cards = nc_;
    experts_ = std::make_unique<common::IqExpertStore>(fab, sc);
    common::IqStoreOptions so;
    so.model_dir = dir;
    so.hot_bytes_per_card = hot;
    ls_.hot_budget = hot;
    so.rank = rank.empty() ? nullptr : &rank;
    so.threads = opt.threads;
    if (opt.exchange.on && opt.exchange.limit > 0) so.spares = common::ExpertExchange::spares_for(opt.exchange.limit);
    // The cold experts in host memory, read with O_DIRECT: the store's full slab when they all fit, else its cache of
    // slots (iq_expert_store.hpp). XEN_DIRECT_FULL=0: the page cache, as before (populate at load, then the pre-warm).
    if (util::env_unless_zero("XEN_DIRECT_FULL"))
      so.populate = false, so.direct_lru = so.direct_full = true;
    // The prefix cache's snapshots are pinned host memory beside the cold experts' slab, allocated at each id's first
    // use, after this load. Their most bytes are known here (the layer sets and the drafter exist): the store leaves them.
    so.host_reserve_bytes = snap_host_max();
    experts_->load(so);
    ls_.experts_s = experts_->stats().load_s;
    ls_.cold_bytes = experts_->stats().cold_bytes;
  }
  for (int m = 0; m < M; ++m) {
    if (experts_->layout(m).inter_c() != S.moe.shape.inter_local())
      throw std::runtime_error("glm53 model: XIQ card blobs of slot " + std::to_string(m) + " do not split the inner size as the MoE shape does");
    ls_.hot_experts += experts_->hot_count(m);
  }
  ls_.cold_experts = static_cast<int64_t>(M) * E - ls_.hot_experts;
  for (int c = 0; c < nc_; ++c) {
    Card &K = *cards_[static_cast<size_t>(c)];
    auto &q = fab.compute(static_cast<size_t>(c));
    ls_.hot_bytes[static_cast<size_t>(c)] = experts_->hot_bytes(c);
    std::vector<const uint8_t *> t(static_cast<size_t>(M) * E);
    std::vector<uint8_t> cf(t.size(), 0);
    for (int m = 0; m < M; ++m)
      for (int e = 0; e < E; ++e) {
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
    for (int m = 0; m < M; ++m) {
      k::MoeWeights &w = S.moe.w[static_cast<size_t>(c)][static_cast<size_t>(m)];
      w.blobs = K.tab + static_cast<size_t>(m) * E;
      w.cold = K.cold + static_cast<size_t>(m) * E;
      w.iq = experts_->layout(m);
    }
  }
  setup_moe_cpu();
  if (opt.exchange.on) setup_exchange(rank);
  setup_group(loader);  // after the exchange: the group budget sees the final free VRAM
  {  // each card's VRAM after the whole load (sysman; the used figure counts every process on the card)
    std::string v = "glm53: VRAM after the load:";
    for (int c = 0; c < nc_; ++c) {
      const auto st = l0::vram_state(loader.info(fab.rank_index(static_cast<size_t>(c))));
      char b[96];
      if (st.ok)
        std::snprintf(b, sizeof b, " card %d used %.2f GiB free %.2f GiB of %.2f GiB;", c, static_cast<double>(st.size - st.free) / kGiB,
                      static_cast<double>(st.free) / kGiB, static_cast<double>(st.size) / kGiB);
      else
        std::snprintf(b, sizeof b, " card %d unknown (no sysman);", c);
      v += b;
    }
    std::fprintf(stderr, "%s\n", v.c_str());
  }
  // after every host allocation of the load: its bound is MemAvailable now. Not with the direct cache: the page cache
  // then holds no cold expert
  if (!experts_->direct()) start_cold_prewarm(*experts_, ls_.cold_bytes);
  if (opt.snap_gib > 0) {
    double one = 0;
    for (int c = 0; c < nc_; ++c) one += static_cast<double>(snap_bytes(c));
    psnap_.resize(static_cast<size_t>(std::min(util::snap_capacity(opt.snap_gib, one), kPrefixSnapsMax)));
  }
  fab_.mail_seal();  // all peer inbox fills have completed
  ls_.total_s = since_s(t_all);
  begin_sequence();
}

void Model::drain() { fab_.drain(); }

Model::~Model() {
  experts_->stop_cold_prewarm();  // the store's thread; it uses nothing of the model
  drain();
  mtp_profile_print();
  mtp_.reset();  // it reads the head and the dense store
  exchange_.reset();  // stops its worker and waits for its copies; it uses the store and the tables
  for (auto &p : cpu_pool_) p.reset();  // the pools read the host buffers freed below
  release_group();
  graphs_.reset();
  experts_.reset();
  head_.reset();
  release_intra_socket_ipc(fab_, this);
  for (auto &card : cards_)
    for (void *ptr : card->mem) fab_.release(ptr);
  for (void *ptr : set_mem_) fab_.release(ptr);
  if (seg_pin_) fab_.release(seg_pin_);
  for (const PrefixSnap &s : psnap_)  // (drain: no copy into them runs)
    for (void *ptr : s.host)
      if (ptr) fab_.release(ptr);
}

void Model::setup_moe_cpu() {
  const auto &o = opt_.moe_cpu;
  if (ls_.cold_experts == 0) {
    ls_.moe_cpu = "off (every expert is in VRAM)";
    return;
  }
  const std::string cold = std::to_string(ls_.cold_experts) + " cold experts";
  if (o.mode != "auto" && o.mode != "avx512" && o.mode != "avx2")
    throw std::invalid_argument("glm53 model: " + cold + " need the MoE CPU pool; moe_cpu mode must be auto, avx512 or avx2");
  if (k::kMoeCpuRows * cfg_.topk > k::kMoeCpuMax) throw std::runtime_error("glm53 model: top-k past the CPU pool's request size");
  // isa none runs the scalar IQ code, which gives the same bits (moe_cpu.hpp)
  const k::MoeCpuIsa isa = k::moe_cpu_detect(o.mode);
  const int threads = std::clamp(o.threads, 1, 64);
  const int hw = static_cast<int>(std::max(1u, std::thread::hardware_concurrency()));
  if (const std::optional<std::string_view> e = util::env_text("XEN_GLM_TEST_POOL_STALL_FILE"); e && !e->empty())  // test only: Model::step's one-shot pool stall
    test_stall_file_ = std::string(*e);
  // moe_cpu.timeout_ms alone sets the bound (the step bound, XEN_STEP_WAIT_MS, does not cut it): a cold expert's first
  // read from the drive can take longer than a step's other waits
  const uint64_t cycles = k::wait_ticks_ms(static_cast<uint64_t>(std::max(1, o.timeout_ms)));
  const int M = cfg_.moe_layers(), H = cfg_.hidden;
  iq_lay_.clear();
  for (int m = 0; m < M; ++m) iq_lay_.push_back(experts_->layout(m));
  for (int c = 0; c < nc_; ++c) {
    Card &K = *cards_[static_cast<size_t>(c)];
    auto *mail = static_cast<k::MoeCpuMail *>(fab_.alloc_host(std::max<size_t>(4096, sizeof(k::MoeCpuMail))));
    std::memset(mail, 0, sizeof(k::MoeCpuMail));
    auto *xh = static_cast<bf16 *>(fab_.alloc_host(static_cast<size_t>(k::kMoeCpuRows) * H * 2));
    std::memset(static_cast<void *>(xh), 0, static_cast<size_t>(k::kMoeCpuRows) * H * 2);
    auto *yh = static_cast<float *>(fab_.alloc_host(static_cast<size_t>(k::kMoeCpuMax) * k::kMoeCpuRows * H * 4));
    auto *state = static_cast<uint32_t *>(fab_.alloc(static_cast<size_t>(c), 4096));
    K.mem.push_back(mail), K.mem.push_back(xh), K.mem.push_back(yh), K.mem.push_back(state);
    k::moe_cpu_state_init(fab_.compute(static_cast<size_t>(c)), state).wait();
    k::MoeCpuShape cs;
    cs.hidden = H, cs.inter_c = iq_lay_[0].inter_c(), cs.card = c, cs.cards = nc_;
    cs.iq = iq_lay_.data();
    cs.resolve = &resolve_cold;
    cs.resolve_ctx = experts_.get();
    if (experts_->direct()) cs.pin = &pin_cold, cs.unpin = &unpin_cold;
    cs.act_clamp = sets_->moe.shape.act_clamp;
    k::MoeCpuOptions po;
    po.isa = isa, po.threads = threads, po.pct = 100, po.min_rows = 1, po.timeout_ms = o.timeout_ms;
    po.first_core = (c + 1) * threads <= hw ? c * threads : -1;
    cpu_pool_[c] = std::make_unique<k::MoeCpuPool>(cs, po, mail, reinterpret_cast<const uint16_t *>(xh), yh);
    k::MoeCpuLink &lk = cpu_link_[c];
    lk.mail = mail, lk.x = xh, lk.y = yh, lk.state = state;
    lk.min_rows = 1, lk.min_cold = 1, lk.wait_cycles = cycles, lk.no_fallback = true;
    lk.join = true;  // the combine joins the pool's rows: no wait launch (XEN_MOE_CPU_JOIN)
  }
  cpu_on_ = true;
  char b[320];
  std::snprintf(b, sizeof b, "on: %s, %d threads per card (%s), every cold expert (%lld), wait bound %llu ms = %llu GT ticks (the time at %.1f GHz; less at a higher GT clock)",
                k::moe_cpu_isa_name(isa), threads, nc_ * threads <= hw ? "pinned" : "unpinned", static_cast<long long>(ls_.cold_experts),
                static_cast<unsigned long long>(cycles / k::kGtTicksPerMsMin), static_cast<unsigned long long>(cycles), static_cast<double>(k::kGtTicksPerMsMin) / 1e6);
  ls_.moe_cpu = b;
  if (experts_->full()) ls_.moe_cpu += "; every cold expert in host memory (the store's full slab; XEN_DIRECT_FULL=0 turns it off)";
  else if (experts_->direct()) ls_.moe_cpu += "; cold experts in the direct cache (the full slab did not fit; XEN_DIRECT_FULL=0 turns both off)";
  if (!test_stall_file_.empty()) ls_.moe_cpu += "; TEST: a pool stall when " + test_stall_file_ + " exists";
}

// The live expert exchange: card 0 counts the reads of the decode steps (submit_step gives them hits_: decode_reads; an
// expert counts once per step), the exchange changes both cards' tables at step boundaries (run_step calls tick).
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
  for (int c = 0; c < nc_; ++c) {
    t.tab.push_back(cards_[static_cast<size_t>(c)]->tab);
    t.cold.push_back(cards_[static_cast<size_t>(c)]->cold);
  }
  t.hits = hits_;
  t.rank = rank.empty() ? nullptr : &rank;
  common::ExchangeOptions o = opt_.exchange;
  // The copy of the read counters at a step boundary is not waited (exchange.hpp). XEN_XCHG_ASYNC_TICK=0: the waited copy.
  if (util::env_unless_zero("XEN_XCHG_ASYNC_TICK")) o.async_tick = true;
  // the worker on the first core after the pools (card c's pool takes cores c x threads and up)
  const int hw = static_cast<int>(std::max(1u, std::thread::hardware_concurrency()));
  const int first_free = nc_ * std::clamp(opt_.moe_cpu.threads, 1, 64);
  if (o.worker_cpu < 0 && first_free < hw) o.worker_cpu = first_free;
  exchange_ = std::make_unique<common::ExpertExchange>(fab_, *experts_, t, o);
  ls_.exchange = exchange_->setup_line();
}

void Model::begin_sequence(int slot) {
  if (slot < 0 || slot >= slots_) throw std::invalid_argument("glm53 model: slot " + std::to_string(slot) + " of " + std::to_string(slots_));
  mtp_profile_print();
  for (int c = 0; c < nc_; ++c) {
    auto &q = fab_.compute(static_cast<size_t>(c));
    const Card &K = *cards_[static_cast<size_t>(c)];
    for (int l : sets_->kda.layers) k::kda_state_reset(q, sets_->kda.shape_of(c), K.kst[static_cast<size_t>(l)], slot);
    q.wait();
  }
  pos_[slot] = 0;
  slot_replaced(slot);
}

void Model::slot_replaced(int slot) {
  spec_run_[slot] = -1;
  if (track_) track_->drop(slot);
}

// ---- the prefix cache's snapshots (model.hpp) ----------------------------------------------------------------------------

size_t Model::snap_trunk_bytes(int card) const {
  const auto sh = sets_->kda.shape_of(card);
  return sets_->kda.layers.size() * (k::kda_S_elems(sh) + k::kda_win_elems(sh)) * 4 + sets_->mla.layers.size() * kMlaRingElems * 2;
}

size_t Model::snap_bytes(int card) const { return snap_trunk_bytes(card) + (mtp_ ? mtp_->snap_bytes() : 0); }

// ModelOptions::snap_gib's whole snapshots (at most kPrefixSnapsMax). The store's real count is this or less
// (util::snap_capacity at the end of the load: the host RAM free then).
size_t Model::snap_host_max() const {
  if (opt_.snap_gib <= 0) return 0;
  size_t one = 0;
  for (int c = 0; c < nc_; ++c) one += snap_bytes(c);
  return std::min(static_cast<size_t>(opt_.snap_gib * kGiB / static_cast<double>(one)), static_cast<size_t>(kPrefixSnapsMax)) * one;
}

bool Model::snap_live(int slot) const {
  return !psnap_.empty() && slot >= 0 && slot < slots_ && pos_[slot] > 0 && (!track_ || track_->open(slot, pos_[slot]));
}

void Model::snap_copy(int slot, int id, bool save) {
  const size_t s = static_cast<size_t>(slot);
  for (int c = 0; c < nc_; ++c) {
    auto &q = fab_.compute(static_cast<size_t>(c));
    const Card &K = *cards_[static_cast<size_t>(c)];
    const auto sh = sets_->kda.shape_of(c);
    const size_t ns = k::kda_S_elems(sh), nw = k::kda_win_elems(sh);
    char *host = static_cast<char *>(psnap_[static_cast<size_t>(id)].host[c]);
    const auto copy = [&](void *dev, size_t bytes) {
      if (save) q.memcpy(host, dev, bytes);
      else q.memcpy(dev, host, bytes);
      host += bytes;
    };
    for (int l : sets_->kda.layers) {
      const k::KdaState &st = K.kst[static_cast<size_t>(l)];
      copy(st.S + s * ns, ns * 4);
      copy(st.win + s * nw, nw * 4);
    }
    for (int l : sets_->mla.layers) copy(K.lc[static_cast<size_t>(l)].ring + s * kMlaRingElems, kMlaRingElems * 2);
  }
}

int Model::snap_save(int slot) {
  if (slot < 0 || slot >= slots_) throw std::invalid_argument("glm53 model: slot " + std::to_string(slot) + " of " + std::to_string(slots_));
  const auto it = std::find_if(psnap_.begin(), psnap_.end(), [](const PrefixSnap &p) { return !p.used; });
  if (it == psnap_.end()) return -1;
  for (int c = 0; c < nc_; ++c)
    if (!it->host[c]) it->host[c] = fab_.alloc_host(snap_bytes(c));
  it->pos = pos_[slot];
  it->used = true;
  const int id = static_cast<int>(it - psnap_.begin());
  snap_copy(slot, id, true);
  it->mtp = {};
  if (track_) {  // the drafter at the boundary: the passes of the rows before the last one, then its ring and kept row
    const auto t0 = std::chrono::steady_clock::now();
    const uint64_t c0 = track_->calls();
    it->mtp = track_->save(slot, pos_[slot]);
    mtp_count(c0, since_ms(t0));
    if (it->mtp.on) {
      const int st = track_->state(slot);
      it->mtp_ring = mtp_->cursor(st);
      for (int c = 0; c < nc_; ++c) mtp_->snap_copy(st, c, static_cast<char *>(it->host[c]) + snap_trunk_bytes(c), true);
    }
  }
  return id;
}

void Model::snap_restore(int slot, int id) { snap_fork(slot, slot, id); }

void Model::snap_fork(int dst, int src, int id) {
  if (dst < 0 || dst >= slots_ || src < 0 || src >= slots_) throw std::invalid_argument("glm53 model: a snapshot's slots are slots of the model");
  if (id < 0 || id >= snap_capacity() || !psnap_[static_cast<size_t>(id)].used) throw std::invalid_argument("glm53 model: snapshot " + std::to_string(id) + " is not held");
  const int64_t pos = psnap_[static_cast<size_t>(id)].pos;
  if (dst != src) {  // the pages that hold positions [0, pos): slot s owns the physical pages [s P, s P + P) of each layer
    const size_t P = static_cast<size_t>(cap_ / k::kMlaPage), n = static_cast<size_t>((pos + k::kMlaPage - 1) / k::kMlaPage);
    for (int c = 0; c < nc_; ++c) {
      auto &q = fab_.compute(static_cast<size_t>(c));
      for (int l : sets_->mla.layers)
        k::mla_copy_pages(q, cards_[static_cast<size_t>(c)]->lc[static_cast<size_t>(l)], static_cast<size_t>(dst) * P, static_cast<size_t>(src) * P, n);
    }
  }
  snap_copy(dst, id, false);
  pos_[dst] = pos;
  slot_replaced(dst);
  const PrefixSnap &sn = psnap_[static_cast<size_t>(id)];
  if (track_ && track_->load(dst, src, sn.mtp)) {  // the drafter's rows below its cursor, its ring, kept row and cursor
    const int sd = track_->state(dst);
    mtp_->fork(sd, track_->state(src), sn.mtp.fed);
    for (int c = 0; c < nc_; ++c) mtp_->snap_copy(sd, c, static_cast<char *>(sn.host[c]) + snap_trunk_bytes(c), false);
    MtpCursor cur = sn.mtp_ring;
    cur.pos = sn.mtp.fed;
    mtp_->set_cursor(sd, cur);
  }
}

void Model::snap_free(int id) {
  if (id >= 0 && id < snap_capacity()) psnap_[static_cast<size_t>(id)].used = false;  // its buffers stay for the id's next use
}

// XEN_KDA_INLINE_SAVE (default 1): the KDA cores keep a verify step's snapshot themselves (k::KdaSnap), without copy
// commands. spec_save only arms the slot. A step of a verify step's shape (kda_keep) hands each KDA layer's core the
// snapshot, and the core writes each segment's state to its slot's copy as it first loads it: two copy commands per
// KDA layer and card less for each armed slot. spec_recover's cores load the snapshot and store the live state after
// the kept rows: two copy commands per KDA layer and card less for each recovered slot. The snapshot and the recovered
// states hold the bits that the copies give. A step of that shape without a spec_save writes the snapshot too, and
// nothing reads it (run_step leaves the slots' spec_run_ at -1). With one snapshot (no batched drafting) such a step
// has one segment, so the one copy gets one state.
// 0: spec_save copies the states to the snapshot, spec_recover copies them back and then runs the cores.
static bool kda_inline_save() {
  static const bool on = util::env_unless_zero("XEN_KDA_INLINE_SAVE");
  return on;
}

// kept 0 (spec_save, XEN_KDA_INLINE_SAVE=0 only): the slot's KDA states to each card's snapshot. kept >= 1
// (spec_recover): the snapshot back, then each KDA layer's core again on the first `kept` rows of the projections the
// verify step left in Card::kproj / klr; with the inline save no copy back, the cores load the snapshot themselves.
// Launched on the cards' in-order queues, not waited for: the next step's launches run after them. With step graphs on,
// a card's launches (two copies per KDA layer, and the cores) are one recorded graph per slot and `kept`: one launch.
void Model::spec_copy(int slot, int kept) {
  namespace sx = sycl::ext::oneapi::experimental;
  // the slot's segment of the verify step: its record and its first row of the projections (one sequence: 0, 0)
  const int seg = kept > 0 ? spec_seg_[slot] : 0, row0 = kept > 0 ? seg * spec_run_[slot] : 0;
  const int place = seg * k::kStepRows32 + row0;  // the graph's key (row0 < kStepRows32)
  const bool graph = graphs_on_ && !profiling_ && !part_prof_ && !spec_eager_;
  if (graph) {
    if (!graphs_) graphs_ = std::make_unique<Graphs>();
    if (const auto it = graphs_->spec.find({slot, kept, place}); it != graphs_->spec.end()) {
      for (int c = 0; c < nc_; ++c) fab_.compute(static_cast<size_t>(c)).ext_oneapi_graph(it->second[static_cast<size_t>(c)]);
      return;
    }
  }
  std::vector<sx::command_graph<sx::graph_state::modifiable>> g;
  for (int c = 0; c < nc_ && graph; ++c) {
    g.emplace_back(fab_.compute(static_cast<size_t>(c)).get_context(), fab_.compute(static_cast<size_t>(c)).get_device());
    g.back().begin_recording(fab_.compute(static_cast<size_t>(c)));
  }
  const auto &layers = sets_->kda.layers;
  for (int c = 0; c < nc_; ++c) {
    auto &q = fab_.compute(static_cast<size_t>(c));
    const Card &K = *cards_[static_cast<size_t>(c)];
    const auto sh = sets_->kda.shape_of(c);
    const size_t ns = k::kda_S_elems(sh), nw = k::kda_win_elems(sh);
    float *snap = K.snap + (batch_on_ ? static_cast<size_t>(slot) : 0) * layers.size() * (ns + nw);  // batched: a copy per slot
    const bool inl = kda_inline_save();
    for (int l : layers) {
      if (inl) break;  // no copy commands: the replay's cores load the snapshot
      const k::KdaState &st = K.kst[static_cast<size_t>(l)];
      float *S = st.S + static_cast<size_t>(slot) * ns, *win = st.win + static_cast<size_t>(slot) * nw;
      if (kept > 0) {
        q.memcpy(S, snap, ns * 4);
        q.memcpy(win, snap + ns, nw * 4);
      } else {
        q.memcpy(snap, S, ns * 4);
        q.memcpy(snap + ns, win, nw * 4);
      }
      snap += ns + nw;
    }
    // K.seg still holds the verify step's records (the segment's: its slot): no step ran since (spec_recover checks it)
    for (size_t i = 0; i < layers.size() && kept > 0; ++i) {
      const size_t l = static_cast<size_t>(layers[i]), at = i * static_cast<size_t>(keep_rows_) + static_cast<size_t>(row0);
      k::KdaScratch ks = K.ksc;
      ks.proj = K.kproj + at * sh.qkv_n(), ks.lr = K.klr + at * sh.lr_n();
      k::KdaSnap from;  // inline: layer i's copies of the slots' states (the verify step's cores wrote them)
      if (inl) from = k::KdaSnap{K.snap + i * (ns + nw), K.snap + i * (ns + nw) + ns, batch_on_ ? layers.size() * (ns + nw) : 0};
      k::kda_replay(q, sh, kept, sets_->kda.w[static_cast<size_t>(c)][l], K.kst[l], ks, k::KdaSegs{K.seg + static_cast<size_t>(seg) * k::kSegRec, k::kSegRec, 0}, from);
    }
  }
  if (!graph) return;
  for (auto &one : g) one.end_recording();
  std::vector<Graphs::Exec> exec;
  try {
    for (auto &one : g) exec.push_back(one.finalize());
  } catch (const std::exception &x) {
    std::fprintf(stderr, "glm53: spec copy graph finalize: %s; the copies run without a graph from here\n", x.what());
    spec_eager_ = true;
    return spec_copy(slot, kept);
  }
  for (int c = 0; c < nc_; ++c) fab_.compute(static_cast<size_t>(c)).ext_oneapi_graph(exec[static_cast<size_t>(c)]);
  graphs_->spec.emplace(std::make_tuple(slot, kept, place), std::move(exec));
}

void Model::spec_save(int slot) {
  if (opt_.spec_rows < 1) throw std::logic_error("glm53 model: spec_save without ModelOptions::spec_rows");
  if (slot < 0 || slot >= slots_) throw std::invalid_argument("glm53 model: slot " + std::to_string(slot) + " of " + std::to_string(slots_));
  if (!kda_inline_save()) spec_copy(slot, 0);  // inline: the verify step's KDA cores write the snapshot (submit_step)
  if (!batch_on_) std::fill(std::begin(spec_run_), std::end(spec_run_), -1);  // one copy
  spec_pos_[slot] = pos_[slot];
  spec_run_[slot] = 0;
}

// The verify step (the one step since spec_save, with the saved slot's rows) keeps the slot's first `kept` rows. The KDA
// states become, bit for bit, the states after a step of the kept rows alone: the snapshot, then each layer's core on the
// rows' own projections (k::kda_replay; a row's projections do not depend on the rows after it). Nothing else of the
// step runs again: the MLA caches hold the kept rows' entries (model.hpp: a later row rewrites the others by position),
// and the first `kept` rows of the slot's segment of the head's `out`, picks and logits are the kept rows'.
void Model::spec_recover(int slot, int kept) {
  const int run = slot >= 0 && slot < slots_ ? spec_run_[slot] : -1;
  if (run < 2 || pos_[slot] != spec_pos_[slot] + run)
    throw std::logic_error("glm53 model: spec_recover without a verify step after a spec_save of slot " + std::to_string(slot));
  if (kept < 1 || kept >= run) throw std::invalid_argument("glm53 model: spec_recover keeps 1.." + std::to_string(run - 1) + " rows, not " + std::to_string(kept));
  const auto t0 = mprof_.on ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
  spec_copy(slot, kept);
  pos_[slot] = spec_pos_[slot] + kept;
  spec_run_[slot] = -1;
  if (track_) track_->recover(slot, kept);  // the drafter's passes read the kept rows of the head
  if (mprof_.on) {
    for (int c = 0; c < nc_; ++c) fab_.compute(static_cast<size_t>(c)).wait_and_throw();
    mprof_.recover_ms += since_ms(t0);
    ++mprof_.recovers;
    mprof_.recover_rows += static_cast<uint64_t>(kept);
  }
}

// XEN_MTP_PROFILE=1: the sequence's speculative step parts, one line, then the counts start again.
void Model::mtp_profile_print() {
  const MtpProf p = mprof_;
  mprof_ = MtpProf{};
  mprof_.on = p.on;
  if (!p.on || p.verifies == 0) return;
  const auto per = [](double v, uint64_t n) { return n ? v / static_cast<double>(n) : 0.0; };
  std::fprintf(stderr,
               "glm53 mtp profile: %llu verify steps, %.2f rows and %.3f ms each; %llu KDA recoveries, %.2f rows kept and %.3f ms each; "
               "%llu drafter calls, %.3f ms each; MoE experts with one live row: %.1f%% of %llu\n",
               static_cast<unsigned long long>(p.verifies), per(static_cast<double>(p.verify_rows), p.verifies), per(p.verify_ms, p.verifies),
               static_cast<unsigned long long>(p.recovers), per(static_cast<double>(p.recover_rows), p.recovers), per(p.recover_ms, p.recovers),
               static_cast<unsigned long long>(p.drafts), per(p.draft_ms, p.drafts), 100.0 * per(static_cast<double>(p.experts_one), p.experts),
               static_cast<unsigned long long>(p.experts));
}

// A verify step's routed experts (card 0's route records): how many have one live row.
void Model::mtp_profile_routes(int rows) {
  route_ids(rows, ids_host_);
  const size_t n = static_cast<size_t>(rows) * static_cast<size_t>(cfg_.topk);
  for (int m = 0; m < cfg_.moe_layers(); ++m) {
    const int32_t *id = ids_host_.data() + static_cast<size_t>(m) * n;
    for (size_t i = 0; i < n; ++i) {
      const auto same = std::count(id, id + n, id[i]);
      if (std::find(id, id + i, id[i]) != id + i) continue;  // counted at its first place
      ++mprof_.experts;
      mprof_.experts_one += same == 1;
    }
  }
}

// ---- the MTP drafter's bookkeeping (model.hpp) ---------------------------------------------------------------------------

// XEN_MTP_PROFILE: the drafter calls a tracker call made (each ends with its own wait) and their time.
void Model::mtp_count(uint64_t calls0, double ms) {
  if (!mprof_.on || track_->calls() == calls0) return;
  mprof_.draft_ms += ms;
  mprof_.drafts += track_->calls() - calls0;
}

// Before rows of the slot's sequence run: the passes of its rows that wait, `next` = the first new row's token.
void Model::mtp_before(int slot, int32_t next) {
  if (!track_) return;
  const auto t0 = std::chrono::steady_clock::now();
  const uint64_t c0 = track_->calls();
  track_->before(&slot, &next, 1);
  mtp_count(c0, since_ms(t0));
}

// The head's `out` now holds `rows` rows of the slot's sequence from `pos`. A sequence that starts takes its drafter state.
void Model::mtp_after(int slot, int64_t pos, const int32_t *tokens, int rows) {
  if (track_) track_->after(&slot, &pos, tokens, 1, rows);
}

void Model::mtp_feed(int slot, int32_t next) {
  const auto t0 = std::chrono::steady_clock::now();
  const uint64_t c0 = track_->calls();
  track_->feed(slot, next);
  mtp_count(c0, since_ms(t0));
}

bool Model::mtp_follows(int slot) const { return track_ && (pos_[slot] == 0 || track_->on(slot)); }

int Model::batch_depth(int sequences) const {
  if (!batch_on_ || sequences < 2) return 0;
  int d = std::min(opt_.spec_rows - 1, kBatchDepthMax);
  if (opt_.mtp_batch_depth > 0) d = std::min(d, opt_.mtp_batch_depth);
  return std::max(0, std::min(d, step_cap_ / sequences - 1));
}

int64_t Model::mtp_slot_bytes(int card) const {
  if (!batch_on_) return 0;
  const auto sh = sets_->kda.shape_of(card);
  return static_cast<int64_t>(sets_->kda.layers.size() * (k::kda_S_elems(sh) + k::kda_win_elems(sh)) * 4) + (mtp_ ? mtp_->state_bytes(card) : 0);
}

std::vector<int32_t> Model::draft(int slot, int row, int32_t next, int depth) { return std::move(draft_slots(&slot, &row, &next, &depth, 1)[0]); }

std::vector<std::vector<int32_t>> Model::draft_slots(const int *slot, const int *row, const int32_t *next, const int *depth, int n) {
  std::vector<std::vector<int32_t>> out(static_cast<size_t>(n));
  std::vector<uint8_t> want(static_cast<size_t>(n), 0);
  int d = opt_.spec_rows - 1;  // the one depth of the sequences that draft
  bool any = false;
  for (int g = 0; g < n; ++g) {
    if (slot[g] < 0 || slot[g] >= slots_) throw std::invalid_argument("glm53 model: slot " + std::to_string(slot[g]) + " of " + std::to_string(slots_));
    int dg = std::min(depth[g], opt_.spec_rows - 1);
    if (dg < 1) continue;
    if (opt_.test_draft) {
      out[static_cast<size_t>(g)].assign(static_cast<size_t>(dg), next[g]);
      continue;
    }
    dg = static_cast<int>(std::min<int64_t>(dg, cap_ - pos_[slot[g]] - 1));  // the verify step (the token + the drafts) ends inside the context
    if (dg < 1) continue;
    want[static_cast<size_t>(g)] = 1, d = std::min(d, dg), any = true;
  }
  if (!track_ || !any) return out;
  const auto t0 = std::chrono::steady_clock::now();
  const uint64_t c0 = track_->calls();
  out = track_->draft(slot, row, next, want.data(), n, d);
  mtp_count(c0, since_ms(t0));
  return out;
}

void Model::step(const int32_t *tokens, int rows, int slot) {
  if (rows < 1 || rows > step_cap_) throw std::invalid_argument("glm53 model: rows 1.." + std::to_string(step_cap_));
  if (slot < 0 || slot >= slots_) throw std::invalid_argument("glm53 model: slot " + std::to_string(slot) + " of " + std::to_string(slots_));
  if (pos_[slot] + rows > cap_) throw std::runtime_error("glm53 model: the step passes the context (" + std::to_string(cap_) + " tokens)");
  mtp_before(slot, tokens[0]);
  if (mprof_.on && spec_run_[slot] == 0 && rows > 1) {  // a verify step
    const auto t0 = std::chrono::steady_clock::now();
    run_step(tokens, rows, &slot, 0);
    mprof_.verify_ms += since_ms(t0);
    ++mprof_.verifies;
    mprof_.verify_rows += static_cast<uint64_t>(rows);
    mtp_profile_routes(rows);
  } else {
    run_step(tokens, rows, &slot, 0);
  }
  mtp_after(slot, pos_[slot] - rows, tokens, rows);
}

void Model::step_slots(const int *slot, const int32_t *tokens, int n) { step_segs(slot, tokens, n, 1); }

void Model::step_segs(const int *slot, const int32_t *tokens, int n, int seg_rows) {
  if (n < 1 || n > slots_) throw std::invalid_argument("glm53 model: a step carries 1.." + std::to_string(slots_) + " sequences");
  if (seg_rows < 1 || n * seg_rows > step_cap_ || (seg_rows > 1 && n > 1 && (!batch_on_ || seg_rows > 1 + batch_depth(n))))  // the KDA projection rows: keep_rows_
    throw std::invalid_argument("glm53 model: a step of " + std::to_string(n) + " sequences x " + std::to_string(seg_rows) + " rows");
  if (n == 1) return step(tokens, seg_rows, slot[0]);  // the one-sequence step (its graph, the exchange's read counts)
  uint32_t seen = 0;
  int32_t first[kMaxSlots];
  int64_t pos0[kMaxSlots];
  for (int g = 0; g < n; ++g) {
    if (slot[g] < 0 || slot[g] >= slots_ || (seen >> slot[g] & 1u)) throw std::invalid_argument("glm53 model: a step's slots must be different slots of the model");
    seen |= 1u << slot[g];
    if (pos_[slot[g]] + seg_rows > cap_) throw std::runtime_error("glm53 model: the step passes the context (" + std::to_string(cap_) + " tokens)");
    first[g] = tokens[static_cast<size_t>(g) * seg_rows], pos0[g] = pos_[slot[g]];
  }
  if (track_) {  // the waiting passes of every sequence, before the step writes the head
    const auto t0 = std::chrono::steady_clock::now();
    const uint64_t c0 = track_->calls();
    track_->before(slot, first, n);
    mtp_count(c0, since_ms(t0));
  }
  const int rows = n * seg_rows;
  if (mprof_.on && seg_rows > 1) {  // a verify step
    const auto t0 = std::chrono::steady_clock::now();
    run_step(tokens, rows, slot, seg_rows);
    mprof_.verify_ms += since_ms(t0);
    ++mprof_.verifies;
    mprof_.verify_rows += static_cast<uint64_t>(rows);
    mtp_profile_routes(rows);
  } else {
    run_step(tokens, rows, slot, seg_rows);
  }
  if (track_) track_->after(slot, pos0, tokens, n, seg_rows);
}

// slot: seg_rows 0 = the one sequence of the rows; seg_rows 1.. = the sequence of each segment of that many rows.
void Model::run_step(const int32_t *tokens, int rows, const int *slot, int seg_rows) {
  if (!test_stall_file_.empty() && ::unlink(test_stall_file_.c_str()) == 0) {  // test only: this step's pool request stalls
    g_test_stall_ms.store(2 * opt_.moe_cpu.timeout_ms + 100);
    std::fprintf(stderr, "glm53 model: TEST: %s found: the next pool request sleeps %d ms\n", test_stall_file_.c_str(), 2 * opt_.moe_cpu.timeout_ms + 100);
  }
  for (int r = 0; r < rows; ++r)
    if (tokens[r] < 0 || tokens[r] >= cfg_.vocab) throw std::invalid_argument("glm53 model: token id outside the vocabulary");
  head_->set_ids(tokens, rows);  // (waits for the queues)
  int64_t need = 0;  // the highest position of the step + 1
  const int segs = seg_rows ? rows / seg_rows : 1, per = seg_rows ? seg_rows : rows;
  for (int g = 0; g < segs; ++g) {  // one record per segment: its position and its state slot
    int32_t *rec = seg_pin_ + static_cast<size_t>(g) * k::kSegRec;
    rec[k::kSegPos] = static_cast<int32_t>(pos_[slot[g]]);
    rec[k::kSegSlot] = slot[g];
    need = std::max(need, pos_[slot[g]] + per);
  }
  const bool sp = sprof_ && step_prof_begin(rows, seg_rows);  // before t_ starts again: it reads the last step's times
  t_ = StepTimes{};
  prun_.reset();
  const uint64_t pool0 = cpu_on_ && cpu_pool_[0] ? cpu_pool_[0]->row_picks() : 0;  // the pool is idle between steps
  const auto t1 = std::chrono::steady_clock::now();
  if (graphs_on_ && !profiling_ && !part_prof_ && !sp) {
    t_.replayed = true;
    run_graph(rows, need, seg_rows);
  } else {
    if (part_prof_ || sp) {
      prun_ = std::make_unique<PartRun>();
      if (sp) prun_->more.resize(static_cast<size_t>(nc_) - 1);
      part_mark(-1);
    }
    try {
      submit_step(rows, bound_bucket(need), seg_rows);
    } catch (...) {
      prun_.reset();
      throw;
    }
  }
  const auto t2 = std::chrono::steady_clock::now();
  head_->wait();
  t_.submit = std::chrono::duration<double, std::milli>(t2 - t1).count() - t_.record;
  t_.wait = since_ms(t2);
  for (int g = 0; g < segs; ++g) pos_[slot[g]] += per;
  // the first step with a saved slot's rows since its spec_save is its verify step; any other step ends the chance to
  // recover (the cards hold one step's projections and records)
  const bool keep = kda_keep(rows, seg_rows);
  for (int s = 0; s < slots_; ++s) {
    const int g = static_cast<int>(std::find(slot, slot + segs, s) - slot);
    spec_run_[s] = keep && g < segs && spec_run_[s] == 0 ? per : -1;
    spec_seg_[s] = g < segs ? g : 0;
  }
  cpu_timeout_check();
  if (const uint32_t e = wire_errors())
    throw std::runtime_error("glm53 model: a mailbox wait timed out (wire error bits " + std::to_string(e) + ")" + wire_captures(seg_pin_[k::kSegPos], rows));
  // A verify step's shape (ModelOptions::spec_rows; a prompt's last step of that few rows too) and a step of several
  // sequences (seg_rows) are decode steps for the counts and the exchange: with drafts or several requests no step has
  // one row, and the exchange follows the steps whose reads it gets (submit_step: decode_reads).
  const bool decode = decode_reads(rows, seg_rows);
  count_hits(rows, pool0, decode);
  if (exchange_) exchange_->tick(decode ? 1 : rows);  // after count_hits: a prompt step's picks count against this step's placement
  if (prun_) {
    if (part_prof_) part_collect(rows);
    if (sp) step_prof_collect();
    prun_.reset();
  }
  if (!opt_.dump_dir.empty()) {
    std::vector<float> lg;
    logits(rows, lg);
    dump_host("result_output", -1, lg.data(), lg.size());
  }
}

// One step on every card, every launch queued, no wait (the dumps excepted). Both cards' launches of a block are queued
// before the next block's, so each card's mailbox waits find the partner's launch queued.
void Model::submit_step(int rows, int64_t bound, int seg_rows) {
  Sets &S = *sets_;
  const int L = cfg_.layers;
  const auto &hs = S.mhc.shape;
  for (int c = 0; c < nc_; ++c)  // the segment records (recorded in a graph: the replay copies the pinned words again)
    fab_.compute(static_cast<size_t>(c)).memcpy(cards_[static_cast<size_t>(c)]->seg, seg_pin_, static_cast<size_t>(seg_rows ? rows / seg_rows : 1) * k::kSegRec * 4);
  head_->embed(rows);
  if (prun_) part_mark(kPartRest);
  const bool keep = kda_keep(rows, seg_rows);  // a verify step's shape
  int kd = 0;  // KDA layers before layer l
  for (int l = 0; l < L; ++l) {
    for (int c = 0; c < nc_; ++c) {
      auto &q = fab_.compute(static_cast<size_t>(c));
      Card &K = *cards_[static_cast<size_t>(c)];
      bf16 *res = head_->res(c);
      const size_t cs = static_cast<size_t>(c), ls = static_cast<size_t>(l);
      if (l == 0)
        k::mhc_pre(q, hs, rows, res, S.mhc.attn[cs][ls], K.hsc, S.mhc.attn_norm[cs][ls], K.x, K.mix);
      else  // the previous layer's FFN post, then this layer's attention pre
        k::mhc_post_pre(q, hs, rows, res, K.y, S.mhc.attn[cs][ls], K.hsc, S.mhc.attn_norm[cs][ls], K.x, K.mix);
      if (prun_) part_mark(kPartMhc, c);
      if (cfg_.is_mla(l)) {
        k::MlaStep st;
        st.pos = K.seg;
        st.pos_bound = static_cast<int>(bound);
        st.stride = k::kSegRec;
        st.seg_rows = seg_rows;
        const auto ev = k::mla_decode(q, S.mla.shape_of(c), rows, K.x, S.mla.w[cs][ls], K.lc[ls], st, K.lsc, &K.pw, pair_parity_, K.y);
        if (prun_) part_mark(kPartMla, c, &ev.reduce);
      } else {
        const auto ksh = S.kda.shape_of(c);
        k::KdaScratch ks = K.ksc;
        if (keep) {  // this layer's own projection rows: spec_recover reads them
          const size_t at = static_cast<size_t>(kd) * static_cast<size_t>(keep_rows_);
          ks.proj = K.kproj + at * ksh.qkv_n(), ks.lr = K.klr + at * ksh.lr_n();
        }
        k::KdaSnap save;  // XEN_KDA_INLINE_SAVE: the core writes each segment's state before the step to its slot's snapshot
        if (keep && kda_inline_save()) {
          const size_t ns = k::kda_S_elems(ksh), one = ns + k::kda_win_elems(ksh);
          save = k::KdaSnap{K.snap + static_cast<size_t>(kd) * one, K.snap + static_cast<size_t>(kd) * one + ns, batch_on_ ? S.kda.layers.size() * one : 0};
        }
        const auto ev =
            k::kda_decode(q, ksh, rows, K.x, S.kda.w[cs][ls], K.kst[ls], ks, &K.pw, pair_parity_, K.y, k::KdaSegs{K.seg, k::kSegRec, seg_rows}, save);
        if (prun_) part_mark(kPartKda, c, &ev.reduce);
      }
    }
    if (!cfg_.is_mla(l)) ++kd;
    pair_parity_ ^= 1;
    if (!opt_.dump_dir.empty()) dump_attn(l, rows);
    const int m = cfg_.moe_slot(l);
    for (int c = 0; c < nc_; ++c) {
      auto &q = fab_.compute(static_cast<size_t>(c));
      Card &K = *cards_[static_cast<size_t>(c)];
      const size_t cs = static_cast<size_t>(c), ls = static_cast<size_t>(l);
      k::mhc_post_pre(q, hs, rows, head_->res(c), K.y, S.mhc.ffn[cs][ls], K.hsc, S.mhc.ffn_norm[cs][ls], K.x, K.mix);
      if (prun_) part_mark(kPartMhc, c);
      if (m < 0) {
        const sycl::event ev = ffn_decode(q, rows, K.x, S.ffn.w[cs][ls], S.ffn.inter_c, S.ffn.act_clamp, K.fsc, &K.pw, pair_parity_, K.y);
        if (prun_) part_mark(kPartDenseFfn, c, &ev);
      } else {
        k::MoeScratch sc = K.msc;
        sc.route = K.route(m);
        if (c == 0 && hits_ && decode_reads(rows, seg_rows)) sc.hits = hits_ + static_cast<size_t>(m) * cfg_.experts;  // the exchange's reads
        const auto ev = k::moe_decode(q, S.moe.shape_of(c), rows, K.x, S.moe.w[cs][static_cast<size_t>(m)], sc, &K.mw, moe_parity_, K.y, 0, 0,
                                      cpu_on_ ? &cpu_link_[c] : nullptr);
        if (prun_) part_mark(kPartMoe, c, nullptr, &ev);
      }
    }
    if (m < 0) pair_parity_ ^= 1;
    else moe_parity_ ^= 1;
    if (!opt_.dump_dir.empty()) dump_ffn(l, rows);
  }
  // XEN_HEAD_FUSE: one launch for the last mhc_post and the head's norm. The profile's mHC part and the l_out dump keep two.
  const bool head_fuse = head_->fuse() && !prun_ && opt_.dump_dir.empty();
  for (int c = 0; c < nc_; ++c) {
    if (head_fuse) head_->post_norm(c, rows, cards_[static_cast<size_t>(c)]->y, cards_[static_cast<size_t>(c)]->mix);
    else k::mhc_post(fab_.compute(static_cast<size_t>(c)), hs, rows, head_->res(c), cards_[static_cast<size_t>(c)]->y, cards_[static_cast<size_t>(c)]->mix);
  }
  if (prun_) part_mark(kPartMhc);
  if (!opt_.dump_dir.empty())
    dump_dev("l_out", L - 1, head_->res(0), static_cast<size_t>(rows) * hs.width(), true);
  if (!head_fuse) head_->final_norm(rows);
  head_->lm_pick(rows);
  if (prun_) part_mark(kPartRest);
}

// ---- step graphs ------------------------------------------------------------------------------------------------------
// One recorded graph per card per key. What a step changes lives in device words (the position record, the token ids'
// pinned buffer, the wires' and the pick's counters), so a graph replays at any position. Host values baked in at
// record time make the key: rows, the two wire parities at the step's start, and the MLA bound (the select runs only
// past 2,051 positions; the score grid follows the bound). A bound is a bucket >= every row's position + 1; the kernels
// read the true positions on the card, so a bucket changes no result.

int64_t Model::bound_bucket(int64_t need) const {
  if (need <= k::kMlaMaxSel) return std::min<int64_t>(k::kMlaMaxSel, cap_);
  const int64_t b = need <= 65536 ? 65536 : (need + 65535) / 65536 * 65536;
  return std::min(b, cap_);
}

// A verify step's shape: its KDA layers keep their projection rows for spec_recover.
bool Model::kda_keep(int rows, int seg_rows) const { return seg_rows == 0 ? rows > 1 && rows <= opt_.spec_rows : seg_rows > 1; }

// The key's rows: a step of seg_rows rows per sequence is another graph than a step of that many rows of one.
static int graph_rows(int rows, int seg_rows) { return rows + 1000 * seg_rows; }

void Model::record_step_graph(int rows, int64_t bound, int seg_rows) {
  namespace sx = sycl::ext::oneapi::experimental;
  const auto t0 = std::chrono::steady_clock::now();
  const auto key = std::make_tuple(graph_rows(rows, seg_rows), pair_parity_, moe_parity_, bound);
  prun_.reset();  // no profiling marks in a graph
  std::vector<sx::command_graph<sx::graph_state::modifiable>> g;
  for (int c = 0; c < nc_; ++c) g.emplace_back(fab_.compute(static_cast<size_t>(c)).get_context(), fab_.compute(static_cast<size_t>(c)).get_device());
  const int pp = pair_parity_, mp = moe_parity_;
  for (int c = 0; c < nc_; ++c) g[static_cast<size_t>(c)].begin_recording(fab_.compute(static_cast<size_t>(c)));
  try {
    submit_step(rows, bound, seg_rows);
  } catch (...) {
    for (int c = 0; c < nc_; ++c) g[static_cast<size_t>(c)].end_recording();
    pair_parity_ = pp, moe_parity_ = mp;
    throw;
  }
  for (int c = 0; c < nc_; ++c) g[static_cast<size_t>(c)].end_recording();
  Graphs::Entry e;
  e.end_pair = pair_parity_;
  e.end_moe = moe_parity_;
  pair_parity_ = pp, moe_parity_ = mp;
  try {
    for (int c = 0; c < nc_; ++c) e.exec.push_back(g[static_cast<size_t>(c)].finalize());
  } catch (const std::exception &x) {
    throw GraphRecordError(std::string("glm53 model: step graph finalize: ") + x.what());
  }
  graphs_->map.emplace(key, std::move(e));
  ++graphs_n_;
  t_.record = since_ms(t0);
}

// Recording runs nothing and changes no host state but the parities, which record_step_graph puts back.
int Model::record_graph(int rows, int64_t need) {
  if (!graphs_on_ || profiling_ || part_prof_) return 0;
  if (rows < 1 || rows > step_cap_) throw std::invalid_argument("glm53 model: rows 1.." + std::to_string(step_cap_));
  if (!graphs_) graphs_ = std::make_unique<Graphs>();
  const int64_t bound = bound_bucket(std::clamp<int64_t>(need, 1, cap_));
  if (graphs_->map.count(std::make_tuple(rows, pair_parity_, moe_parity_, bound))) return 0;
  try {
    record_step_graph(rows, bound);
  } catch (const GraphRecordError &x) {
    std::fprintf(stderr, "glm53: %s; this shape records on its first use\n", x.what());
    return 0;
  }
  return 1;
}

void Model::run_graph(int rows, int64_t need, int seg_rows) {
  if (!graphs_) graphs_ = std::make_unique<Graphs>();
  const int64_t bound = bound_bucket(need);
  const auto key = std::make_tuple(graph_rows(rows, seg_rows), pair_parity_, moe_parity_, bound);
  auto it = graphs_->map.find(key);
  if (it == graphs_->map.end()) {
    try {
      record_step_graph(rows, bound, seg_rows);
    } catch (const GraphRecordError &x) {
      if (graphs_eager_++ == 0) std::fprintf(stderr, "glm53: %s; steps without a graph from here for this shape\n", x.what());
      t_.replayed = false;
      submit_step(rows, bound, seg_rows);
      return;
    }
    it = graphs_->map.find(key);
  }
  // both cards' graphs in flight together: the mailbox waits inside them pair up across the cards
  for (int c = 0; c < nc_; ++c) fab_.compute(static_cast<size_t>(c)).ext_oneapi_graph(it->second.exec[static_cast<size_t>(c)]);
  pair_parity_ = it->second.end_pair;
  moe_parity_ = it->second.end_moe;
}

// ---- reads after a step ----------------------------------------------------------------------------------------------

std::vector<int32_t> Model::tokens(int rows) { return head_->tokens(0, rows); }

void Model::logits(int rows, std::vector<float> &out) {
  if (rows < 0 || rows > Head::kRows) throw std::invalid_argument("glm53 model logits: rows 0..32");
  const size_t V = static_cast<size_t>(head_->vocab_per_card());
  std::vector<float> part(static_cast<size_t>(rows) * V);
  out.resize(static_cast<size_t>(rows) * nc_ * V);
  for (int c = 0; c < nc_; ++c) {
    fab_.compute(static_cast<size_t>(c)).memcpy(part.data(), head_->card(c).logits, part.size() * 4).wait();
    for (int r = 0; r < rows; ++r)
      std::copy_n(part.data() + static_cast<size_t>(r) * V, V, out.data() + (static_cast<size_t>(r) * nc_ + c) * V);
  }
}

void Model::route_ids(int rows, std::vector<int32_t> &ids) {
  if (!cards_[0]->retain_layer_routes) throw std::logic_error("glm53: per-layer route records are disabled");
  const int M = cfg_.moe_layers(), K = cfg_.topk, T = k::kMoeMaxTopk;
  // only the ids field of each layer's route record (rows x kMoeMaxTopk ints), not the whole records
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
  const int M = cfg_.moe_layers(), K = cfg_.topk;
  const uint64_t picks = static_cast<uint64_t>(M) * K * rows;
  if (ls_.cold_experts == 0) {  // every expert is in VRAM: every pick is hot, no read from the card
    (decode ? hit_.decode_steps : hit_.prompt_steps) += 1;
    (decode ? hit_.decode_picks : hit_.prompt_picks) += picks;
    (decode ? hit_.decode_hot : hit_.prompt_hot) += picks;
    return;
  }
  // Cold experts run on the pool only (setup_moe_cpu: every cold expert, every row, no fallback), and card 0's route
  // sends the pool each cold expert of a layer with its rows' mask. The pool adds the masks' bits before the request's
  // done word (MoeCpuPool::row_picks), and the step is complete: the difference is the step's cold picks, exact. No read
  // from the card.
  const uint64_t hot = picks - std::min(cpu_pool_[0]->row_picks() - pool0, picks);
  if (decode) {
    ++hit_.decode_steps;
    hit_.decode_picks += picks;
    hit_.decode_hot += hot;
  } else {
    ++hit_.prompt_steps;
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
  // each block's card exchange runs inside its own launches, so it is in that block's part; the attention and FFN norms
  // run inside the mHC launches
  static const char *const names[kParts] = {"routed MoE",          "dense FFN (layers 0-2, + exchange)", "MLA attention (+ exchange)",
                                            "KDA attention (+ exchange)", "mHC (+ the attn and ffn norms)", "rest (embed, final norm, head, pick)"};
  return part >= 0 && part < kParts ? names[part] : "?";
}

void Model::set_part_profile(bool on) {
  if (on && !fab_.profiling()) throw std::runtime_error("glm53 model: the prompt-time split needs a Fabric with queue profiling");
  part_prof_ = on;
}

void Model::part_mark(int part, int c, const sycl::event *wire, const k::MoeEvents *moe) {
  for (int i = std::max(c, 0); i < (c < 0 ? nc_ : c + 1); ++i) {
    PartRun *r = i == 0 ? prun_.get() : static_cast<size_t>(i) <= prun_->more.size() ? &prun_->more[static_cast<size_t>(i) - 1] : nullptr;
    if (!r) continue;
    r->marks.emplace_back(part, fab_.compute(static_cast<size_t>(i)).ext_oneapi_submit_barrier());
    if (wire) r->wire.emplace_back(part, *wire);
    if (moe) r->moe.push_back(*moe);
  }
}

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

// XEN_PROFILE_STEP, at each step's start: the last step's host time when it was a decode step without marks, then: is
// this step a profiled one?
bool Model::step_prof_begin(int rows, int seg_rows) {
  StepProf &p = *sprof_;
  if (p.plain_last) p.plain_wall += t_.submit + t_.wait, ++p.plain;
  p.plain_last = false;
  if (!decode_reads(rows, seg_rows)) return false;
  const bool now = ++p.decode_steps % p.period == 0;
  p.plain_last = !now;
  for (int c = 0; now && c < nc_; ++c) p.busy0[c] = cpu_pool_[c] ? cpu_pool_[c]->busy_us() : 0.0;
  return now;
}

// The profiled step is complete on every card: its parts per card, and after kBlock steps the lines. A card's cold
// MoE ready time is its pool's request time in the step (request seen to results ready). The card with the most time
// of its own (total - wire: a wire launch waits for the other cards) is the one that the others wait for.
void Model::step_prof_collect() {
  namespace ep = sycl::info::event_profiling;
  StepProf &p = *sprof_;
  int slowest = 0;
  double own_max = -1;
  for (int c = 0; c < nc_; ++c) {
    const PartRun &r = c == 0 ? *prun_ : prun_->more[static_cast<size_t>(c) - 1];
    double ms[kParts] = {}, wire[kParts] = {}, wait = 0;
    uint64_t t0 = 0, last = 0;
    for (size_t i = 0; i < r.marks.size(); ++i) {
      const uint64_t t = r.marks[i].second.get_profiling_info<ep::command_end>();
      if (i == 0) t0 = t;
      else ms[r.marks[i].first] += static_cast<double>(static_cast<int64_t>(t - last)) * 1e-6;
      last = t;
    }
    for (const auto &w : r.wire) wire[w.first] += span_ms(w.second);
    for (const auto &e : r.moe) wait += span_ms(e.cpu_wait), wire[kPartMoe] += span_ms(e.combine);
    const double total = static_cast<double>(static_cast<int64_t>(last - t0)) * 1e-6;
    const double wires = wire[kPartKda] + wire[kPartMla] + wire[kPartDenseFfn] + wire[kPartMoe];
    StepProf::CardSum &s = p.card[c];
    s.kda += ms[kPartKda] - wire[kPartKda], s.mla += ms[kPartMla] - wire[kPartMla];
    s.hot += ms[kPartMoe] - wire[kPartMoe] - wait, s.wait += wait, s.wire += wires;
    s.cold += cpu_pool_[c] ? (cpu_pool_[c]->busy_us() - p.busy0[c]) * 1e-3 : 0.0;
    s.other += ms[kPartDenseFfn] - wire[kPartDenseFfn] + ms[kPartMhc] + ms[kPartRest];
    s.total += total, s.total_max = std::max(s.total_max, total);
    if (total - wires > own_max) own_max = total - wires, slowest = c;
  }
  ++p.card[slowest].slowest;
  p.wall += t_.submit + t_.wait;
  if (mprof_.on) {  // XEN_MTP_PROFILE's counts start again at each sequence: the calls after a sequence's last look are not seen
    if (mprof_.drafts < p.m_drafts || mprof_.recovers < p.m_recovers) p.m_drafts = p.m_recovers = 0, p.m_draft_ms = p.m_recover_ms = 0;
    p.drafts += mprof_.drafts - p.m_drafts, p.draft_ms += mprof_.draft_ms - p.m_draft_ms;
    p.recovers += mprof_.recovers - p.m_recovers, p.recover_ms += mprof_.recover_ms - p.m_recover_ms;
    p.m_drafts = mprof_.drafts, p.m_recovers = mprof_.recovers, p.m_draft_ms = mprof_.draft_ms, p.m_recover_ms = mprof_.recover_ms;
  }
  if (++p.steps < StepProf::kBlock) return;
  const double n = p.steps;
  slowest = 0;
  for (int c = 0; c < nc_; ++c) {
    const StepProf::CardSum &s = p.card[c];
    if (s.slowest > p.card[slowest].slowest) slowest = c;
    std::fprintf(stderr,
                 "glm53 step profile: card %d: dense KDA %.2f, dense MLA %.2f, hot MoE (GPU) %.2f, cold MoE ready (CPU pool) %.2f, wait for the "
                 "CPU results + combine %.2f, wire reduction %.2f, other %.2f; total %.2f mean, %.2f max; slowest card in %d of %d%s\n",
                 c, s.kda / n, s.mla / n, s.hot / n, s.cold / n, s.wait / n, s.wire / n, s.other / n, s.total / n, s.total_max, s.slowest, p.steps,
                 // XEN_MOE_CPU_JOIN: no wait launch ran, the combine waited for the pool itself, and its time is a wire time
                 cpu_pool_[c] && s.wait == 0 ? "; the combine joined the CPU pool: its wait for the CPU results is in the wire reduction" : "");
  }
  char x[160] = "exchange off", m[160] = "draft pass and KDA recovery not timed (XEN_MTP_PROFILE=1)";
  if (exchange_) {
    const auto &st = exchange_->stats();
    const double ds = static_cast<double>(std::max<int64_t>(1, st.steps - p.xchg_steps));
    std::snprintf(x, sizeof x, "exchange %.3f ms per decode step on the engine thread, %.3f on the scorer thread", (st.tick_ms - p.xchg_tick) / ds,
                  (st.score_ms - p.xchg_score) / ds);
    p.xchg_tick = st.tick_ms, p.xchg_score = st.score_ms, p.xchg_steps = st.steps;
  }
  if (mprof_.on)
    std::snprintf(m, sizeof m, "draft pass %.3f ms x %llu, KDA recovery %.3f ms x %llu", p.drafts ? p.draft_ms / static_cast<double>(p.drafts) : 0.0,
                  static_cast<unsigned long long>(p.drafts), p.recovers ? p.recover_ms / static_cast<double>(p.recovers) : 0.0,
                  static_cast<unsigned long long>(p.recovers));
  std::fprintf(stderr, "glm53 step profile: host: slowest card %d; profiled step %.2f ms wall, the other %lld decode steps %.2f ms; %s; %s\n", slowest,
               p.wall / n, static_cast<long long>(p.plain), p.plain ? p.plain_wall / static_cast<double>(p.plain) : 0.0, x, m);
  for (int c = 0; c < nc_; ++c) p.card[c] = StepProf::CardSum{};
  p.steps = 0, p.wall = 0, p.plain = 0, p.plain_wall = 0;
  p.drafts = p.recovers = 0, p.draft_ms = p.recover_ms = 0;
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
  one("head pick", hw, head_->card(c).wire.inbox, 1024, false);
  return d;
}

std::string Model::wire_captures(int64_t pos, int rows) {
  std::string d;
  for (int c = 0; c < nc_; ++c) {
    uint32_t w[32] = {}, hw[k::kWireCapWords] = {};
    head_->wire_error(c, hw);
    fab_.compute(static_cast<size_t>(c)).memcpy(w, cards_[static_cast<size_t>(c)]->err, sizeof w).wait();
    if (const std::string t = wire_capture_text(c, w, hw); !t.empty()) d += " card " + std::to_string(c) + ":" + t;
  }
  if (d.empty()) return d;
  if (rows > 0) d = " step: " + (pos >= 0 ? "position " + std::to_string(pos) + ", " : std::string()) + std::to_string(rows) + " rows;" + d;
  std::fprintf(stderr, "glm53 model: wire capture:%s\n", d.c_str());
  return d;
}

uint32_t Model::wire_errors() {
  uint32_t e = 0;
  for (int c = 0; c < nc_; ++c) {
    e |= head_->wire_error(c);
    uint32_t w[32] = {};
    fab_.compute(static_cast<size_t>(c)).memcpy(w, cards_[static_cast<size_t>(c)]->err, sizeof w).wait();
    e |= w[0] | w[16];
  }
  return e;
}

double Model::gpu_span_ms() const {
  if (t_.replayed || !fab_.profiling()) return -1;
  const auto &e = head_->events(0);
  return static_cast<double>(e.pick.get_profiling_info<sycl::info::event_profiling::command_end>() -
                             e.embed.get_profiling_info<sycl::info::event_profiling::command_start>()) /
         1e6;
}

Model::MoeCpuStats Model::moe_cpu_stats() const {
  MoeCpuStats st;
  for (int c = 0; c < nc_; ++c) {
    if (!cpu_pool_[c]) continue;
    st.requests += cpu_pool_[c]->served();
    st.experts += cpu_pool_[c]->experts();
    st.busy_us += cpu_pool_[c]->busy_us();
    st.max_us = std::max(st.max_us, cpu_pool_[c]->max_us());
    st.timeouts += __atomic_load_n(&cpu_link_[c].mail->timeouts, __ATOMIC_RELAXED);
  }
  st.timeouts += timeouts_cleared_;  // the words recover_after_pool_timeout cleared
  return st;
}

bool Model::expert_hot(int slot, int expert) const { return experts_->hot(slot, expert); }

Model::MoeOnlyTimes Model::moe_only(const uint16_t *x, int rows, uint16_t *out) {
  if (rows < 1 || rows > step_cap_) throw std::invalid_argument("glm53 moe_only: rows 1.." + std::to_string(step_cap_));
  if (!fab_.profiling()) throw std::runtime_error("glm53 moe_only: needs a fabric with profiling queues");
  Sets &S = *sets_;
  const int M = cfg_.moe_layers(), H = cfg_.hidden;
  const size_t slot = static_cast<size_t>(k::kStepRows32) * H, part = static_cast<size_t>(rows) * H;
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
  std::vector<k::MoeEvents> ev(static_cast<size_t>(M));  // card 0's
  const auto t0 = std::chrono::steady_clock::now();
  for (int m = 0; m < M; ++m) {
    for (int c = 0; c < nc_; ++c) {
      Card &K = *cards_[static_cast<size_t>(c)];
      k::MoeScratch sc = K.msc;
      sc.route = K.route(m);
      if (c == 0 && hits_ && rows == 1) sc.hits = hits_ + static_cast<size_t>(m) * cfg_.experts;  // the exchange's reads
      const auto e = k::moe_decode(fab_.compute(static_cast<size_t>(c)), S.moe.shape_of(c), rows, K.bx + m * slot, S.moe.w[static_cast<size_t>(c)][static_cast<size_t>(m)],
                                   sc, &K.mw, moe_parity_, K.by + m * slot, 0, 0, cpu_on_ ? &cpu_link_[c] : nullptr);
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
    for (const auto &e : ev) t.cpu_wait_ms += span_ms(e.cpu_wait);  // 0 when the combine joins the pool (no wait launch)
  cpu_timeout_check();
  if (const uint32_t e = wire_errors()) throw std::runtime_error("glm53 moe_only: a mailbox wait timed out (wire error bits " + std::to_string(e) + ")" + wire_captures(-1, rows));
  if (exchange_) exchange_->tick(rows);  // a step boundary: both cards are done and no CPU pool request is active
  if (out) {
    auto &q = fab_.compute(0);
    for (int m = 0; m < M; ++m) q.memcpy(out + m * part, cards_[0]->by + m * slot, part * 2);
    q.wait();
  }
  return t;
}

bool Model::wait_warm(double max_s) const { return !experts_ || experts_->wait_warm(max_s, "glm53"); }

bool Model::recover_after_pool_timeout(int wait_ms) {
  try {
    for (int c = 0; c < nc_; ++c) fab_.compute(static_cast<size_t>(c)).wait_and_throw();
    if (wire_errors() != 0u) return false;
  } catch (...) {
    return false;
  }
  bool timed_out = false;  // only the mailbox's timeout is recovered: any other error stops the model
  for (int c = 0; c < nc_ && cpu_on_; ++c)
    timed_out = timed_out || (cpu_link_[c].mail && __atomic_load_n(&cpu_link_[c].mail->timeouts, __ATOMIC_ACQUIRE) != 0u);
  if (!timed_out) return false;
  const auto t0 = std::chrono::steady_clock::now();
  for (int c = 0; c < nc_ && cpu_on_; ++c) {
    k::MoeCpuMail *mail = cpu_link_[c].mail;
    if (!cpu_pool_[c] || !mail) continue;
    // the cards are idle, so req is the last request; the poller serves the newest req and then writes done = req
    while (__atomic_load_n(&mail->done, __ATOMIC_ACQUIRE) != __atomic_load_n(&mail->req, __ATOMIC_ACQUIRE)) {
      if (since_ms(t0) > wait_ms) return false;
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
  }
  for (int c = 0; c < nc_ && cpu_on_; ++c) {
    if (cpu_pool_[c]) cpu_pool_[c]->serve_group(nullptr);  // a group call that threw before its end left it set
    if (cpu_link_[c].mail) timeouts_cleared_ += __atomic_exchange_n(&cpu_link_[c].mail->timeouts, 0u, __ATOMIC_ACQ_REL);
  }
  fab_.mail_restore();
  std::fprintf(stderr, "glm53 model: recovered from a CPU-pool timeout: the pools are idle after %.0f ms; a fresh sequence\n", since_ms(t0));
  for (int sl = 0; sl < slots_; ++sl) begin_sequence(sl);
  ++recoveries_;
  return true;
}

// no_fallback: a timed-out wait left a layer's cold experts out of its sum, so the model stops (after the step's wait).
void Model::cpu_timeout_check() const {
  for (int c = 0; c < nc_ && cpu_on_; ++c)
    if (__atomic_load_n(&cpu_link_[c].mail->timeouts, __ATOMIC_RELAXED) != 0u) {
      // the pool's own numbers tell a slow request (page reads of cold experts, a slow kernel) from a request not served
      const MoeCpuStats st = moe_cpu_stats();
      char b[160];
      std::snprintf(b, sizeof b, "; the pools served %llu requests (%llu experts), mean %.1f ms, longest %.1f ms", static_cast<unsigned long long>(st.requests),
                    static_cast<unsigned long long>(st.experts), st.requests ? st.busy_us / 1e3 / static_cast<double>(st.requests) : 0.0, st.max_us / 1e3);
      // the bound in force is the link's tick count; it lasts the stated ms at the lowest GT clock and less at a higher one
      const uint64_t ticks = cpu_link_[c].wait_cycles;
      throw std::runtime_error("glm53 model: card " + std::to_string(c) + " timed out waiting for the MoE CPU pool (bound " +
                               std::to_string(ticks / k::kGtTicksPerMsMin) + " ms = " + std::to_string(ticks) +
                               " GT ticks; less time at a GT clock above the lowest): the step's output is wrong" + b);
    }
}

// ---- dumps (dump_dir; llama.cpp tensor names; card 0; eager steps only) ---------------------------------------------

void Model::dump_host(const std::string &name, int layer, const float *v, size_t n) {
  const std::string file = opt_.dump_dir + "/" + name + (layer >= 0 ? "-" + std::to_string(layer) : std::string()) + ".f32";
  const bool first = dumped_.insert(file).second;
  std::FILE *f = std::fopen(file.c_str(), first ? "wb" : "ab");
  if (!f) throw std::runtime_error("glm53 model: cannot write " + file);
  const size_t w = std::fwrite(v, 4, n, f);
  std::fclose(f);
  if (w != n) throw std::runtime_error("glm53 model: short write to " + file);
}

void Model::dump_dev(const std::string &name, int layer, const void *dev, size_t n, bool is_bf16) {
  auto &q = fab_.compute(0);
  q.wait_and_throw();
  std::vector<float> f(n);
  if (is_bf16) {
    std::vector<uint16_t> b(n);
    q.memcpy(b.data(), dev, n * 2).wait();
    for (size_t i = 0; i < n; ++i) {
      const uint32_t u = static_cast<uint32_t>(b[i]) << 16;
      std::memcpy(&f[i], &u, 4);
    }
  } else {
    q.memcpy(f.data(), dev, n * 4).wait();
  }
  dump_host(name, layer, f.data(), n);
}

// After layer l's attention: the streams after layer l - 1 (its FFN post ran in this layer's pre launch), the attention
// input and its output.
void Model::dump_attn(int l, int rows) {
  const Card &K = *cards_[0];
  const size_t n = static_cast<size_t>(rows) * cfg_.hidden;
  if (l > 0) dump_dev("l_out", l - 1, head_->res(0), static_cast<size_t>(rows) * sets_->mhc.shape.width(), true);
  dump_dev("attn_norm", l, K.x, n, true);
  dump_dev(cfg_.is_mla(l) ? "attn_out" : "kda_out", l, K.y, n, true);
}

void Model::dump_ffn(int l, int rows) {
  const Card &K = *cards_[0];
  const size_t n = static_cast<size_t>(rows) * cfg_.hidden;
  dump_dev("ffn_norm", l, K.x, n, true);
  dump_dev("ffn_out", l, K.y, n, true);
  const int m = cfg_.moe_slot(l);
  if (m < 0) return;
  auto rec = std::make_unique<k::MoeRoute>();
  fab_.compute(0).memcpy(rec.get(), K.route(m), sizeof(k::MoeRoute)).wait();
  const int T = cfg_.topk;
  std::vector<float> ids(static_cast<size_t>(rows) * T), w(ids.size());
  for (int r = 0; r < rows; ++r)
    for (int j = 0; j < T; ++j) {
      ids[static_cast<size_t>(r) * T + j] = static_cast<float>(rec->ids[r][j]);
      w[static_cast<size_t>(r) * T + j] = rec->topw[r][j];
    }
  dump_host("ffn_moe_topk", l, ids.data(), ids.size());
  dump_host("ffn_moe_weights_scaled", l, w.data(), w.size());
}

}  // namespace xenithium::arch::glm53
