#include "xenithium/arch/deepseek4/model.hpp"

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <thread>

#include "attn_host.hpp"
#include "head.hpp"
#include "model_internal.hpp"
#include "xenithium/arch/common/iq_expert_store.hpp"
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
std::mutex g_ds4_intra_ipc_mu;
std::unordered_map<const void *, std::vector<ze_ipc_mem_handle_t>> g_ds4_intra_ipc;

void *ds4_alloc_intra_socket_mailbox(xenithium::Fabric &fab, const void *owner, int c, int nc, size_t bytes) {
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
  std::lock_guard<std::mutex> lk(g_ds4_intra_ipc_mu);
  g_ds4_intra_ipc[owner].push_back(h);
  return p;
}

void ds4_release_intra_socket_ipc(xenithium::Fabric &fab, const void *owner) {
  std::vector<ze_ipc_mem_handle_t> hs;
  {
    std::lock_guard<std::mutex> lk(g_ds4_intra_ipc_mu);
    auto it = g_ds4_intra_ipc.find(owner);
    if (it != g_ds4_intra_ipc.end()) {
      hs = std::move(it->second);
      g_ds4_intra_ipc.erase(it);
    }
  }
  if (!hs.empty()) {
    ze_context_handle_t zctx = sycl::get_native<sycl::backend::ext_oneapi_level_zero>(fab.sycl_context());
    for (const auto &h : hs) (void)zeMemPutIpcHandle(zctx, h);
  }
}

void ds4_ready_hop3_peer_copies(xenithium::Fabric &fab, std::array<float *, 8> &pbuf, std::array<float *, 8> &mbuf) {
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

namespace xenithium::arch::deepseek4 {

namespace k = xenithium::kernels;
using bf16 = sycl::ext::oneapi::bfloat16;

namespace {

double since_s(std::chrono::steady_clock::time_point t0) {
  return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}
double since_ms(std::chrono::steady_clock::time_point t0) { return since_s(t0) * 1e3; }

constexpr double kGiB = 1073741824.0;

std::string grouped(uint64_t v) {
  std::string s = std::to_string(v);
  for (int i = static_cast<int>(s.size()) - 3; i > 0; i -= 3) s.insert(static_cast<size_t>(i), ",");
  return s;
}

k::IqExpertView resolve_cold(void *ctx, uint64_t handle, int card) {
  return static_cast<const common::IqExpertStore *>(ctx)->resolve(handle, card);
}
k::IqPin pin_cold(void *ctx, uint64_t handle, int card) { return static_cast<common::IqExpertStore *>(ctx)->pin(handle, card); }
void unpin_cold(void *ctx, int slot) { static_cast<common::IqExpertStore *>(ctx)->unpin(slot); }
void advise_cold(void *ctx, const uint64_t *handles, int n) { static_cast<const common::IqExpertStore *>(ctx)->advise_cold(handles, n); }

float bf16_to_f32(uint16_t b) {
  const uint32_t u = static_cast<uint32_t>(b) << 16;
  float f;
  std::memcpy(&f, &u, 4);
  return f;
}

uint16_t f32_to_bf16(float f) {
  uint32_t u;
  std::memcpy(&u, &f, 4);
  return static_cast<uint16_t>((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

}  // namespace

Model::Model(const l0::Loader &loader, Fabric &fab, const std::string &dir, const ModelOptions &opt)
    : fab_(fab), opt_(opt), ck_(model::Checkpoint::open(dir)) {
  const auto t_all = std::chrono::steady_clock::now();
  if (fab.size() != 2 && fab.size() != 4 && fab.size() != kMaxCards) throw std::runtime_error("deepseek4 model: runs on 2, 4, or 8 cards (TP2/TP4/TP8)");
  nc_ = static_cast<int>(fab.size());
  if (opt.step_rows_cap != step_cap_) throw std::invalid_argument("deepseek4 model: one token per step");
  if (opt.slots != 1) throw std::invalid_argument("deepseek4 model: this model holds 1 sequence (slots=1)");
  slots_ = opt.slots;
  if (opt.min_mem_avail_gib > 0) {
    const double avail = static_cast<double>(util::host_mem().available) / (1ull << 30);
    if (avail < opt.min_mem_avail_gib) {
      char b[256];
      std::snprintf(b, sizeof b, "deepseek4 model: MemAvailable %.1f GiB is below %.1f GiB (XEN_DS4_MIN_MEM_GIB=0 disables)", avail, opt.min_mem_avail_gib);
      throw std::runtime_error(b);
    }
  }
  if (opt.moe_cpu.pct != 100 || opt.moe_cpu.min_cold != 1)
    throw std::invalid_argument("deepseek4 model: moe_cpu pct must be 100 and min_cold 1");

  const auto mc = model::ModelConfig::load(dir);
  cfg_ = Config::parse(mc);
  const int full_layers = cfg_.layers;
  read_layer_types(dir, full_layers);
  if (opt.layers != 0) cfg_ = cfg_.truncated(opt.layers);
  if (opt.context < 1 || opt.context > cfg_.max_position_embeddings)
    throw std::invalid_argument("deepseek4 model: context outside the trained range");
  cap_ = opt.context;
  const int64_t cache_capacity = (cap_ + kSlotPage - 1) / kSlotPage * kSlotPage;
  const int H = cfg_.hidden, M = cfg_.moe_layers(), E = cfg_.experts;

  model::DeployParams p;
  p.cards = nc_;
  p.rows = step_cap_;
  p.context = cap_;
  p.seqs = 1;
  p.dense_bytes = opt.dense_bytes;
  const auto plan = dense_plan(cfg_, ck_, p);
  dense_ = std::make_unique<load::DenseStore>(fab);
  dense_->load(ck_, plan, opt.threads);
  ls_.dense_s = dense_->stats().total_s;
  for (int c = 0; c < nc_; ++c) ls_.dense_bytes[static_cast<size_t>(c)] = dense_->stats().card_alloc.at(static_cast<size_t>(c));
  sets_ = std::make_unique<Sets>(Sets{MhcSet::from(*dense_, cfg_, nc_), HashRouteSet::from(*dense_, cfg_), MoeSet::from(*dense_, cfg_, nc_)});
  Sets &S = *sets_;
  head_ = std::make_unique<Head>(fab, *dense_, cfg_);

  // Per-card step buffers and wires
  const size_t R = static_cast<size_t>(k::kStepRows32);
  ls_.slot_bytes = static_cast<uint64_t>(slot_state_bytes(cfg_, cache_capacity));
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
    if (!opt.host_attention) K.d_attn = std::make_unique<DeviceAttn>(q, *dense_, cfg_, nc_, c, static_cast<int>(cache_capacity), dev);
    K.err = static_cast<uint32_t *>(dev(256));
    K.hsc.part = static_cast<float *>(dev(k::mhc_part_floats(S.mhc.shape) * 4));
    K.hsc.count = static_cast<uint32_t *>(dev(k::mhc_count_words(S.mhc.shape) * 4));
    K.pw.inbox = static_cast<uint32_t *>(ds4_alloc_intra_socket_mailbox(fab, this, c, nc_, k::pair_wire_words(H, nc_) * 4));
    K.mem.push_back(K.pw.inbox);
    K.pw.error = K.err;
    const auto msh = S.moe.shape_of(c);
    K.msc.logits = static_cast<float *>(dev(R * S.moe.w[static_cast<size_t>(c)][0].router.n * 4));
    K.msc.route = static_cast<k::MoeRoute *>(dev(sizeof(k::MoeRoute) * static_cast<size_t>(M)));
    K.msc.h = static_cast<bf16 *>(dev(k::moe_h_elems(msh) * 2));
    K.msc.partial = static_cast<float *>(dev(k::moe_partial_elems(msh) * 4));
    K.mw.inbox = static_cast<uint32_t *>(ds4_alloc_intra_socket_mailbox(fab, this, c, nc_, k::moe_wire_words(msh) * 4));
    K.mem.push_back(K.mw.inbox);
    K.mw.error = K.err + 16;
    q.fill(K.err + k::kWireCapAt, k::kWireCapArmed, 1);
    q.fill(K.err + 16 + k::kWireCapAt, k::kWireCapArmed, 1);
    q.wait_and_throw();
    cards_.push_back(std::move(card));
  }

  k::WireQuad pq, mq;  // TP4/TP8: multi-card recursive-doubling wires
  pq.cards = mq.cards = nc_;
  for (size_t c = 0; c < cards_.size(); ++c) {
    pq.inbox[c] = cards_[c]->pw.inbox;
    mq.inbox[c] = cards_[c]->mw.inbox;
  }
  std::array<float *, k::kWireOctMax> pw_hold{}, mw_hold{};
  std::array<uint32_t *, k::kWireOctMax> pw_sent{}, mw_sent{};
  const bool use_dma = nc_ == k::kWireOctMax && step_cap_ >= k::oct_dma_min_rows();
  if (use_dma) {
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
    if (!util::env_is_one("XEN_TP8_HOP3_HOST")) ds4_ready_hop3_peer_copies(fab, pq.dma.buf, mq.dma.buf);
  }
  for (int c = 0; c < nc_; ++c) {
    Card &K = *cards_[static_cast<size_t>(c)];
    auto &q = fab.compute(static_cast<size_t>(c));
    if (nc_ == 4 || nc_ == 8) {
      K.pw.quad = pq, K.mw.quad = mq;
      K.pw.quad.card = K.mw.quad.card = c;
      if (use_dma) {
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

  // Routed experts (hot in VRAM, cold via IqExpertStore + MoeCpuPool)
  std::vector<double> rank;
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
    if (free_now < 0 && opt.hot_bytes_per_card < 0) throw std::runtime_error("deepseek4 model: sysman free VRAM unavailable; set hot_bytes_per_card");
    int64_t hot = opt.hot_bytes_per_card;
    if (free_now >= 0) {
      ls_.free_after_dense_gib = free_now / kGiB;
      const int64_t room = std::max<int64_t>(0, static_cast<int64_t>(free_now - opt.reserve_gib * kGiB));
      hot = hot < 0 ? room : std::min(hot, room);
    }
    if (!opt.rank_file.empty()) rank = model::read_route_counts(opt.rank_file, full_layers, E);
    if (M < full_layers) {  // a truncated trunk: the store keeps every layer of XIQ.json; the first M layers rank first
      if (rank.empty()) rank.assign(static_cast<size_t>(full_layers) * E, 0.0);
      for (size_t i = 0; i < rank.size(); ++i) rank[i] = i < static_cast<size_t>(M) * E ? rank[i] + 1e12 : 0.0;
    }
    common::IqStoreConfig sc;
    sc.first_layer = 0, sc.layers = full_layers, sc.experts = E, sc.hidden = H, sc.inter = cfg_.moe_inter, sc.cards = nc_;
    experts_ = std::make_unique<common::IqExpertStore>(fab, sc);
    common::IqStoreOptions so;
    so.model_dir = dir;
    so.hot_bytes_per_card = hot;
    so.rank = rank.empty() ? nullptr : &rank;
    so.threads = opt.threads;
    so.populate = false;
    so.warm_gib = opt.warm_gib;
    so.direct_lru = true;
    if (opt.exchange.on && opt.exchange.limit > 0) so.spares = common::ExpertExchange::spares_for(opt.exchange.limit);
    experts_->load(so);
    ls_.experts_s = experts_->stats().load_s;
    ls_.cold_bytes = experts_->stats().cold_bytes;
  }
  for (int m = 0; m < M; ++m) {
    if (experts_->layout(m).inter_c() != S.moe.shape.inter_local())
      throw std::runtime_error("deepseek4 model: XIQ card blobs do not match MoE inter_local");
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
        } else {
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

  if (opt.host_attention) {
    hattn_ = std::make_unique<HostAttn>(ck_, cfg_, opt.threads);
    ls_.attention = "host (fp32 reference)";
  } else {
    ls_.attention = "device (SWA / CSA-4 + LID / HCA-128)";
  }
  fab_.mail_seal();
  ls_.total_s = since_s(t_all);
  for (int sl = 0; sl < slots_; ++sl) begin_sequence(sl);
}

void Model::drain() { fab_.drain(); }

Model::~Model() {
  drain();
  exchange_.reset();
  for (auto &p : cpu_pool_) p.reset();
  experts_.reset();
  head_.reset();
  ds4_release_intra_socket_ipc(fab_, this);
  for (auto &card : cards_)
    for (void *ptr : card->mem) fab_.release(ptr);
}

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
  const int hw = static_cast<int>(std::max(1u, std::thread::hardware_concurrency()));
  const int first_free = nc_ * std::clamp(opt_.moe_cpu.threads, 1, 64);
  if (o.worker_cpu < 0 && first_free < hw) o.worker_cpu = first_free;
  exchange_ = std::make_unique<common::ExpertExchange>(fab_, *experts_, t, o);
  ls_.exchange = exchange_->setup_line();
}

void Model::setup_moe_cpu() {
  MoeCpuOptions o = opt_.moe_cpu;
  if (ls_.cold_experts == 0) {
    ls_.moe_cpu = "off (every expert is in VRAM)";
    return;
  }
  if (o.mode != "auto" && o.mode != "avx512" && o.mode != "avx2")
    throw std::invalid_argument("deepseek4 model: moe_cpu mode must be auto, avx512 or avx2");
  if (k::kMoeCpuRows * cfg_.topk > k::kMoeCpuMax) throw std::runtime_error("deepseek4 model: top-k exceeds CPU pool capacity");
  const k::MoeCpuIsa isa = k::moe_cpu_detect(o.mode);
  const int threads = std::clamp(o.threads, 1, 64);
  const int hw = static_cast<int>(std::max(1u, std::thread::hardware_concurrency()));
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
    else cs.advise = &advise_cold, cs.advise_ctx = experts_.get();
    cs.act_clamp = sets_->moe.shape.act_clamp;
    k::MoeCpuOptions po;
    po.isa = isa, po.threads = threads, po.pct = 100, po.min_rows = 1, po.timeout_ms = o.timeout_ms;
    po.first_core = (c + 1) * threads <= hw ? c * threads : -1;
    cpu_pool_[c] = std::make_unique<k::MoeCpuPool>(cs, po, mail, reinterpret_cast<const uint16_t *>(xh), yh);
    k::MoeCpuLink &lk = cpu_link_[c];
    lk.mail = mail, lk.x = xh, lk.y = yh, lk.state = state;
    lk.min_rows = 1, lk.min_cold = 1, lk.wait_cycles = cycles, lk.no_fallback = true;
  }
  cpu_on_ = true;
  ls_.moe_cpu = std::string("on: ") + k::moe_cpu_isa_name(isa) + ", " + std::to_string(threads) + " threads per card";
}

void Model::begin_sequence(int slot) {
  if (slot < 0 || slot >= slots_) throw std::invalid_argument("deepseek4 model: slot out of range");
  for (int c = 0; c < nc_; ++c) fab_.compute(static_cast<size_t>(c)).wait();
  if (hattn_) hattn_->reset();
  pos_[slot] = 0;
}

void Model::step(const int32_t *tokens, int rows, int slot) {
  if (rows < 1 || rows > step_cap_) throw std::invalid_argument("deepseek4 model: rows 1.." + std::to_string(step_cap_));
  if (slot < 0 || slot >= slots_) throw std::invalid_argument("deepseek4 model: slot out of range");
  if (pos_[slot] + rows > cap_) throw std::runtime_error("deepseek4 model: step passes context (" + std::to_string(cap_) + ")");
  if (!tokens || tokens[0] < 0 || tokens[0] >= cfg_.vocab) throw std::invalid_argument("deepseek4 model: token id outside vocabulary");
  experts_->scan(in_prompt_);
  head_->set_ids(tokens, rows);
  const uint64_t pool0 = cpu_on_ ? cpu_pool_[0]->row_picks() : 0;
  const auto t1 = std::chrono::steady_clock::now();
  submit_step(rows, static_cast<int>(pos_[slot]), tokens[0]);
  const auto t2 = std::chrono::steady_clock::now();
  head_->wait();
  t_.submit = std::chrono::duration<double, std::milli>(t2 - t1).count();
  t_.wait = since_ms(t2);
  cpu_timeout_check();
  if (const uint32_t e = wire_errors()) throw std::runtime_error("deepseek4 model: wire timeout (" + std::to_string(e) + ")" + wire_captures());
  pos_[slot] += rows;
  count_hits(rows, pool0, !in_prompt_);
  if (exchange_) exchange_->tick(rows);
}

void Model::step_slots(const int *slot, const int32_t *tokens, int n) {
  if (n != 1 || !slot) throw std::invalid_argument("deepseek4 model: a decode step needs one slot");
  step(tokens, 1, slot[0]);
}

void Model::prompt(const int32_t *tokens, int n, bool all_heads, const std::function<void(int, int)> &each, int slot) {
  if (slot < 0 || slot >= slots_) throw std::invalid_argument("deepseek4 model: slot out of range");
  if (!tokens || n < 1 || n > cap_ - pos_[slot]) throw std::invalid_argument("deepseek4 model: prompt outside context");
  in_prompt_ = true;
  try {
    for (int i = 0; i < n; i += step_cap_) {
      const int rows = std::min(step_cap_, n - i);
      step(tokens + i, rows, slot);
      if (each && (all_heads || i + rows >= n)) each(i, rows);
    }
  } catch (...) {
    in_prompt_ = false;
    throw;
  }
  in_prompt_ = false;
}

void Model::submit_attention(int l, int pos) {
  if (hattn_) {
    host_attention(l);
    return;
  }
  for (size_t c = 0; c < cards_.size(); ++c) {
    Card &card = *cards_[c];
    card.d_attn->step(fab_.compute(c), l, pos, card.x, card.y, &card.pw, pair_parity_);
  }
  pair_parity_ ^= 1;
}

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

void Model::submit_step(int rows, int pos, int32_t token) {
  Sets &S = *sets_;
  const int L = cfg_.layers;
  const auto &hs = S.mhc.shape;  // lag_pre = false (standard DeepSeek-V4 mHC)
  head_->embed(rows);
  for (int l = 0; l < L; ++l) {
    for (int c = 0; c < nc_; ++c) {
      auto &q = fab_.compute(static_cast<size_t>(c));
      Card &K = *cards_[static_cast<size_t>(c)];
      const size_t cs = static_cast<size_t>(c), ls = static_cast<size_t>(l);
      if (l == 0) k::mhc_pre(q, hs, rows, head_->res(c), S.mhc.attn[cs][ls], K.hsc, S.mhc.attn_norm[cs][ls], K.x, K.mix);
      else k::mhc_post_pre(q, hs, rows, head_->res(c), K.y, S.mhc.attn[cs][ls], K.hsc, S.mhc.attn_norm[cs][ls], K.x, K.mix);
    }
    submit_attention(l, pos);
    const int m = cfg_.moe_slot(l);
    for (int c = 0; c < nc_; ++c) {
      auto &q = fab_.compute(static_cast<size_t>(c));
      Card &K = *cards_[static_cast<size_t>(c)];
      const size_t cs = static_cast<size_t>(c), ls = static_cast<size_t>(l);
      k::mhc_post_pre(q, hs, rows, head_->res(c), K.y, S.mhc.ffn[cs][ls], K.hsc, S.mhc.ffn_norm[cs][ls], K.x, K.mix);
      k::MoeScratch sc = K.msc;
      sc.route = K.msc.route + m;
      if (c == 0 && hits_ && !in_prompt_) sc.hits = hits_ + static_cast<size_t>(m) * cfg_.experts;
      auto shape = S.moe.shape_of(c);
      if (cfg_.is_hash_layer(l)) {
        shape.route_bias = false;
        shape.selected_experts = S.hash.tid2eid[ls] + static_cast<size_t>(token) * cfg_.topk;
      }
      k::moe_decode(q, shape, rows, K.x, S.moe.w[cs][static_cast<size_t>(m)], sc, &K.mw, moe_parity_, K.y, 0, 0,
                    cpu_on_ ? &cpu_link_[c] : nullptr);
    }
    moe_parity_ ^= 1;
  }
  for (int c = 0; c < nc_; ++c) {
    Card &K = *cards_[static_cast<size_t>(c)];
    k::mhc_post(fab_.compute(static_cast<size_t>(c)), hs, rows, head_->res(c), K.y, K.mix);
  }
  head_->final_norm(rows, hs);
  head_->lm_pick(rows);
}

std::vector<int32_t> Model::tokens(int rows) { return head_->tokens(0, rows); }

void Model::logits(int rows, std::vector<float> &out) {
  if (rows != 1) throw std::invalid_argument("deepseek4 model: logits requires one row");
  const size_t V = static_cast<size_t>(head_->vocab_per_card());
  out.resize(static_cast<size_t>(cfg_.vocab));
  for (int c = 0; c < nc_; ++c) {
    const size_t rank = static_cast<size_t>(c);
    fab_.compute(rank).memcpy(out.data() + rank * V, head_->card(c).logits, V * sizeof(float));
  }
  head_->wait();
}

void Model::route_ids(int rows, std::vector<int32_t> &ids) {
  if (rows != 1) throw std::invalid_argument("deepseek4 model: route_ids requires one row");
  const size_t M = cfg_.moe_layers(), K = cfg_.topk;
  auto &q = fab_.compute(0);
  ids.resize(M * K);
  for (size_t m = 0; m < M; ++m)
    q.memcpy(ids.data() + m * K, cards_[0]->msc.route[m].ids[0], K * sizeof(int32_t));
  q.wait_and_throw();
}

void Model::count_hits(int rows, uint64_t pool0, bool decode) {
  const int M = cfg_.moe_layers(), K = cfg_.topk;
  const uint64_t picks = static_cast<uint64_t>(M) * K * rows;
  const uint64_t cold = cpu_on_ ? std::min(cpu_pool_[0]->row_picks() - pool0, picks) : 0;
  const uint64_t hot = picks - cold;
  if (decode) ++hit_.decode_steps, hit_.decode_picks += picks, hit_.decode_hot += hot;
  else ++hit_.prompt_steps, hit_.prompt_picks += picks, hit_.prompt_hot += hot;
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

bool Model::cards_agree() {
  const size_t n = static_cast<size_t>(cfg_.hidden) * 2;
  std::vector<uint8_t> a(n), b(n);
  fab_.compute(0).memcpy(a.data(), head_->card(0).out, n).wait();
  for (int c = 1; c < nc_; ++c) {
    fab_.compute(static_cast<size_t>(c)).memcpy(b.data(), head_->card(c).out, n).wait();
    if (a != b) return false;
  }
  return true;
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
    if (const std::string t = wire_capture_text(c, w, hw); !t.empty()) d += " card " + std::to_string(c) + ":" + t;
  }
  return d;
}

double Model::gpu_span_ms() const {
  if (!fab_.profiling()) return -1;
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
    if (cpu_link_[c].mail) timeouts_cleared_ += __atomic_exchange_n(&cpu_link_[c].mail->timeouts, 0u, __ATOMIC_ACQ_REL);
  }
  fab_.mail_restore();
  std::fprintf(stderr, "deepseek4 model: recovered from a CPU-pool timeout: the pools are idle after %.0f ms; a fresh sequence\n", since_ms(t0));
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
      throw std::runtime_error("deepseek4 model: card " + std::to_string(c) + " timed out waiting for the MoE CPU pool (bound " +
                               std::to_string(ticks / k::kGtTicksPerMsMin) + " ms = " + std::to_string(ticks) +
                               " GT ticks; less time at a GT clock above the lowest): the step's output is wrong");
    }
}

bool Model::expert_hot(int slot, int expert) const { return experts_ && experts_->hot(slot, expert); }
bool Model::wait_warm(double max_s) const { return !experts_ || experts_->wait_warm(max_s, "deepseek4"); }
uint64_t Model::background_read_bytes() const {
  const auto st = experts_->stats();
  return st.warm_bytes + st.prefetch_bytes;
}
common::IqDirectStats Model::direct_stats(bool take_max) const { return experts_ ? experts_->direct_stats(take_max) : common::IqDirectStats{}; }

}  // namespace xenithium::arch::deepseek4
