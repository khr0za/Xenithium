#include "xenithium/arch/glm_dsa/model.hpp"

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <thread>

#include "attn.hpp"
#include "ffn.hpp"
#include "layers.hpp"
#include "lm_head.hpp"
#include "moe_set.hpp"
#include "xenithium/kernels/comm/wait_bound.hpp"
#include "xenithium/kernels/comm/wire.hpp"
#include "xenithium/kernels/rows.hpp"
#include "xenithium/load/dense_store.hpp"
#include "xenithium/model/config.hpp"
#include "xenithium/model/route_counts.hpp"
#include "xenithium/rt/l0.hpp"
#include "xenithium/util/env.hpp"
#include "xenithium/util/host_mem.hpp"

namespace xenithium::arch::glm_dsa {

namespace k = xenithium::kernels;
using bf16 = sycl::ext::oneapi::bfloat16;

namespace {

constexpr double kGiB = 1073741824.0;
constexpr int kPageAlign = 64;

double since_s(std::chrono::steady_clock::time_point t0) {
  return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}
double since_ms(std::chrono::steady_clock::time_point t0) { return since_s(t0) * 1e3; }

std::string grouped(uint64_t v) {
  std::string s = std::to_string(v);
  for (int i = static_cast<int>(s.size()) - 3; i > 0; i -= 3) s.insert(static_cast<size_t>(i), ",");
  return s;
}

k::IqExpertView resolve_cold(void *ctx, uint64_t handle, int card) {
  return static_cast<const common::IqExpertStore *>(ctx)->resolve(handle, card);
}
k::IqPin pin_cold(void *ctx, uint64_t handle, int card) {
  return static_cast<common::IqExpertStore *>(ctx)->pin(handle, card);
}
void unpin_cold(void *ctx, int slot) { static_cast<common::IqExpertStore *>(ctx)->unpin(slot); }
void advise_cold(void *ctx, const uint64_t *handles, int n) {
  static_cast<const common::IqExpertStore *>(ctx)->advise_cold(handles, n);
}

}  // namespace

struct Model::Sets {
  NormSet norm;
  MlaDsaSet mla;
  FfnSet ffn;
  MoeSet moe;
};

struct Model::Card {
  std::vector<void *> mem;
  bf16 *x = nullptr;
  bf16 *y = nullptr;
  int32_t *seg = nullptr;
  uint32_t *err = nullptr;
  k::PairWire pw;
  k::MoeWire mw;
  MlaDsaScratch asc;
  std::vector<MlaDsaCache> caches;  // [layer]
  FfnScratch fsc;
  k::MoeScratch msc;
  const uint8_t **tab = nullptr;
  uint8_t *cold = nullptr;
};

Model::Model(const l0::Loader &loader, Fabric &fab, const std::string &dir, const ModelOptions &opt)
    : fab_(fab), opt_(opt), ck_(model::Checkpoint::open(dir)) {
  const auto t_all = std::chrono::steady_clock::now();
  if (fab.size() != 2 && fab.size() != 4 && fab.size() != kMaxCards)
    throw std::runtime_error("glm_dsa model: runs on 2, 4, or 8 cards (TP2/TP4/TP8)");
  nc_ = static_cast<int>(fab.size());
  if (opt.step_rows_cap < 1 || opt.step_rows_cap > k::kStepRows32)
    throw std::invalid_argument("glm_dsa model: step_rows_cap 1..32");
  step_cap_ = opt.step_rows_cap;
  if (opt.slots < 1 || opt.slots > kMaxSlots)
    throw std::invalid_argument("glm_dsa model: slots 1.." + std::to_string(kMaxSlots));
  slots_ = opt.slots;
  if (opt.min_mem_avail_gib > 0) {
    const double avail = static_cast<double>(util::host_mem().available) / kGiB;
    if (avail < opt.min_mem_avail_gib)
      throw std::runtime_error("glm_dsa model: MemAvailable " + std::to_string(avail) + " GiB < " +
                               std::to_string(opt.min_mem_avail_gib) + " GiB");
  }
  if (opt.moe_cpu.pct != 100 || opt.moe_cpu.min_cold != 1)
    throw std::invalid_argument("glm_dsa model: moe_cpu pct must be 100 and min_cold 1");

  const auto mc = model::ModelConfig::load(dir);
  cfg_ = Config::parse(mc);
  const int full_moe = cfg_.moe_layers();
  if (opt.layers > 0) cfg_ = cfg_.truncated(opt.layers);
  cap_ = std::max<int64_t>(kPageAlign, (opt.context + kPageAlign - 1) / kPageAlign * kPageAlign);

  const int H = cfg_.hidden, L = cfg_.layers, M = cfg_.moe_layers(), E = cfg_.experts;
  model::DeployParams p;
  p.cards = nc_;
  p.rows = step_cap_;
  p.context = cap_;
  p.seqs = slots_;
  p.dense_bytes = opt.dense_bytes;
  if (p.dense_bytes != 1 && p.dense_bytes != 2) throw std::invalid_argument("glm_dsa model: dense_bytes must be 1 or 2");
  const auto plan = dense_plan(cfg_, ck_, p);
  dense_ = std::make_unique<load::DenseStore>(fab);
  dense_->load(ck_, plan, opt.threads);
  ls_.dense_s = dense_->stats().total_s;
  for (int c = 0; c < nc_; ++c) ls_.dense_bytes[static_cast<size_t>(c)] = dense_->stats().card_alloc.at(static_cast<size_t>(c));

  head_ = std::make_unique<LmHead>(fab, *dense_, cfg_);
  const SetAlloc set_alloc = [this](int c, size_t bytes) {
    void *ptr = fab_.alloc(static_cast<size_t>(c), bytes);
    set_mem_.push_back(ptr);
    return ptr;
  };
  sets_ = std::make_unique<Sets>(Sets{NormSet::from(*dense_, cfg_, nc_),
                                      MlaDsaSet::from(fab, *dense_, cfg_, nc_, set_alloc),
                                      FfnSet::from(*dense_, cfg_, nc_),
                                      MoeSet::from(*dense_, cfg_, nc_)});
  Sets &S = *sets_;
  seg_pin_ = static_cast<int32_t *>(fab.alloc_host(4096));
  std::memset(seg_pin_, 0, 4096);

  const size_t R = static_cast<size_t>(k::kStepRows32);
  const size_t NS = static_cast<size_t>(slots_);
  ls_.slot_bytes = static_cast<uint64_t>(slot_state_bytes(cfg_, cap_));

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
    K.seg = static_cast<int32_t *>(dev(k::kSegRec * kMaxSlots * 4));
    K.err = static_cast<uint32_t *>(dev(256));
    K.pw.inbox = static_cast<uint32_t *>(fab.alloc_mailbox(static_cast<size_t>(c), k::pair_wire_words(H, nc_) * 4, true));
    K.mem.push_back(K.pw.inbox);
    K.pw.error = K.err;

    // MLA + DSA scratch and per-layer caches
    const MlaDsaDims &ad = S.mla.dims;
    const int hq = S.mla.hq();
    const int KVA = ad.latent + ad.rope_dims;
    K.asc.ya = static_cast<float *>(dev(R * static_cast<size_t>(ad.q_rank + KVA) * 4));
    K.asc.qr = static_cast<bf16 *>(dev(R * static_cast<size_t>(ad.q_rank) * 2));
    K.asc.yq = static_cast<float *>(dev(R * static_cast<size_t>(hq * ad.qk_dim) * 4));
    K.asc.qabs = static_cast<bf16 *>(dev(R * static_cast<size_t>(hq * KVA) * 2));
    K.asc.ol = static_cast<bf16 *>(dev(R * static_cast<size_t>(hq * ad.latent) * 2));
    K.asc.attn = static_cast<bf16 *>(dev(R * static_cast<size_t>(hq * ad.v_dim) * 2));
    K.asc.partial = static_cast<float *>(dev(R * static_cast<size_t>(H) * 4));
    K.asc.yikp = static_cast<float *>(dev(R * static_cast<size_t>(ad.idx_dim + ad.idx_heads) * 4));
    K.asc.yiq = static_cast<float *>(dev(R * static_cast<size_t>(ad.idx_heads * ad.idx_dim) * 4));
    K.asc.iq_rot = static_cast<bf16 *>(dev(R * static_cast<size_t>(ad.idx_heads * ad.idx_dim) * 2));
    K.asc.iw = static_cast<float *>(dev(R * static_cast<size_t>(ad.idx_heads) * 4));
    K.asc.idx_scores = static_cast<float *>(dev(R * static_cast<size_t>(cap_) * 4));
    K.asc.sel = static_cast<int32_t *>(dev(R * static_cast<size_t>(ad.idx_topk) * 4));
    K.asc.sel_n = static_cast<int32_t *>(dev(R * 4));

    K.caches.resize(static_cast<size_t>(L));
    for (int l = 0; l < L; ++l) {
      K.caches[static_cast<size_t>(l)].max_tokens = static_cast<int>(cap_);
      K.caches[static_cast<size_t>(l)].kv = static_cast<bf16 *>(dev(NS * static_cast<size_t>(cap_) * static_cast<size_t>(KVA) * 2));
      if (cfg_.is_indexer_full(l))
        K.caches[static_cast<size_t>(l)].ik =
            static_cast<bf16 *>(dev(NS * static_cast<size_t>(cap_) * static_cast<size_t>(ad.idx_dim) * 2));
    }

    // Dense FFN scratch (layers 0..dense_layers-1)
    if (cfg_.dense_layers > 0) {
      K.fsc.gu = static_cast<float *>(dev(R * static_cast<size_t>(2 * S.ffn.inter_c) * 4));
      K.fsc.h = static_cast<bf16 *>(dev(R * static_cast<size_t>(S.ffn.inter_c) * 2));
      K.fsc.partial = static_cast<float *>(dev(R * static_cast<size_t>(H) * 4));
    }

    // MoE scratch and wire
    if (M > 0) {
      const auto msh = S.moe.shape_of(c);
      K.msc.logits = static_cast<float *>(dev(R * static_cast<size_t>(S.moe.w[static_cast<size_t>(c)][0].router.n) * 4));
      K.msc.route = static_cast<k::MoeRoute *>(dev(sizeof(k::MoeRoute) * static_cast<size_t>(M)));
      K.msc.h = static_cast<bf16 *>(dev(k::moe_h_elems(msh) * 2));
      K.msc.partial = static_cast<float *>(dev(k::moe_partial_elems(msh) * 4));
      K.mw.inbox = static_cast<uint32_t *>(fab.alloc_mailbox(static_cast<size_t>(c), k::moe_wire_words(msh) * 4, true));
      K.mem.push_back(K.mw.inbox);
      K.mw.error = K.err + 16;
    }

    q.memset(K.err, 0, 256);
    q.fill(K.err + k::kWireCapAt, k::kWireCapArmed, 1);
    q.fill(K.err + 16 + k::kWireCapAt, k::kWireCapArmed, 1);
    q.wait();
    cards_.push_back(std::move(card));
  }

  // TP2 / TP4 / TP8 wire setup (mirrors deepseek41/model.cpp, including OctDma for TP8)
  k::WireQuad pq, mq;
  pq.cards = mq.cards = nc_;
  for (int c = 0; c < nc_ && (nc_ == 4 || nc_ == 8); ++c) {
    pq.inbox[static_cast<size_t>(c)] = cards_[static_cast<size_t>(c)]->pw.inbox;
    if (M > 0) mq.inbox[static_cast<size_t>(c)] = cards_[static_cast<size_t>(c)]->mw.inbox;
  }
  std::array<float *, k::kWireOctMax> pw_hold{}, mw_hold{};
  std::array<uint32_t *, k::kWireOctMax> pw_sent{}, mw_sent{};
  if (nc_ == 8) {
    pq.dma.n_max = mq.dma.n_max = H;
    const size_t db = k::oct_dma_buf_elems(H) * sizeof(float);
    const size_t hb = 2ull * static_cast<size_t>(k::kPairRows) * static_cast<size_t>(H) * sizeof(float);
    for (int c = 0; c < nc_; ++c) {
      Card &K = *cards_[static_cast<size_t>(c)];
      auto &q = fab.compute(static_cast<size_t>(c));
      auto dalloc = [&](size_t bytes) {
        void *ptr = fab.alloc(static_cast<size_t>(c), bytes);
        K.mem.push_back(ptr);
        q.memset(ptr, 0, bytes);
        return ptr;
      };
      auto halloc = [&](size_t bytes) {
        void *ptr = fab.alloc_host(bytes);
        K.mem.push_back(ptr);
        std::memset(ptr, 0, bytes);
        return ptr;
      };
      pq.dma.buf[static_cast<size_t>(c)] = static_cast<float *>(halloc(db));
      pq.dma.flags[static_cast<size_t>(c)] = static_cast<uint32_t *>(halloc(k::kOctDmaFlagBytes));
      pw_hold[static_cast<size_t>(c)] = static_cast<float *>(dalloc(hb));
      pw_sent[static_cast<size_t>(c)] = static_cast<uint32_t *>(dalloc(k::kOctDmaFlagBytes));
      if (M > 0) {
        mq.dma.buf[static_cast<size_t>(c)] = static_cast<float *>(halloc(db));
        mq.dma.flags[static_cast<size_t>(c)] = static_cast<uint32_t *>(halloc(k::kOctDmaFlagBytes));
        mw_hold[static_cast<size_t>(c)] = static_cast<float *>(dalloc(hb));
        mw_sent[static_cast<size_t>(c)] = static_cast<uint32_t *>(dalloc(k::kOctDmaFlagBytes));
      }
      q.wait();
    }
  }
  for (int c = 0; c < nc_; ++c) {
    Card &K = *cards_[static_cast<size_t>(c)];
    auto &q = fab.compute(static_cast<size_t>(c));
    if (nc_ == 4 || nc_ == 8) {
      K.pw.quad = pq;
      K.pw.quad.card = c;
      if (nc_ == 8) K.pw.quad.dma.hold = pw_hold[static_cast<size_t>(c)], K.pw.quad.dma.sent = pw_sent[static_cast<size_t>(c)];
      if (M > 0) {
        K.mw.quad = mq;
        K.mw.quad.card = c;
        if (nc_ == 8) K.mw.quad.dma.hold = mw_hold[static_cast<size_t>(c)], K.mw.quad.dma.sent = mw_sent[static_cast<size_t>(c)];
      }
    } else {
      K.pw.peer_inbox = cards_[static_cast<size_t>(c ^ 1)]->pw.inbox;
      if (M > 0) K.mw.peer_inbox = cards_[static_cast<size_t>(c ^ 1)]->mw.inbox;
    }
    k::pair_wire_init(q, H, K.pw.inbox, nc_).wait();
    if (M > 0) k::moe_wire_init(q, S.moe.shape_of(c), K.mw.inbox).wait();
  }

  // ---- XIQ routed experts ----
  std::vector<double> rank;
  if (M > 0) {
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
    if (free_now < 0 && opt.hot_bytes_per_card < 0)
      throw std::runtime_error("glm_dsa model: sysman free VRAM unavailable; set hot_bytes_per_card");
    int64_t hot = opt.hot_bytes_per_card;
    if (free_now >= 0) {
      ls_.free_after_dense_gib = free_now / kGiB;
      const int64_t room = std::max<int64_t>(0, static_cast<int64_t>(room_now));
      hot = hot < 0 ? room : std::min(hot, room);
    }
    if (!opt.rank_file.empty()) rank = model::read_route_counts(opt.rank_file, full_moe, E);
    if (M < full_moe) {
      if (rank.empty()) rank.assign(static_cast<size_t>(full_moe) * E, 0.0);
      for (size_t i = 0; i < rank.size(); ++i) rank[i] = i < static_cast<size_t>(M) * E ? rank[i] + 1e12 : 0.0;
    }
    common::IqStoreConfig sc;
    sc.first_layer = cfg_.dense_layers;
    sc.layers = full_moe;
    sc.experts = E;
    sc.hidden = H;
    sc.inter = cfg_.moe_inter;
    sc.cards = nc_;
    experts_ = std::make_unique<common::IqExpertStore>(fab, sc);
    common::IqStoreOptions so;
    so.model_dir = dir;
    so.hot_bytes_per_card = hot;
    so.rank = rank.empty() ? nullptr : &rank;
    so.threads = opt.threads;
    so.populate = false;
    so.warm_gib = opt.warm_gib;
    so.direct_lru = true;
    so.direct_full = true;
    if (opt.exchange.on && opt.exchange.limit > 0) so.spares = common::ExpertExchange::spares_for(opt.exchange.limit);
    experts_->load(so);
    ls_.experts_s = experts_->stats().load_s;
    ls_.cold_bytes = experts_->stats().cold_bytes;

    for (int m = 0; m < M; ++m) {
      if (experts_->layout(m).inter_c() != S.moe.shape.inter_local())
        throw std::runtime_error("glm_dsa model: XIQ slot " + std::to_string(m) + " inter_c mismatch");
      ls_.hot_experts += experts_->hot_count(m);
    }
    ls_.cold_experts = static_cast<int64_t>(M) * E - ls_.hot_experts;
    for (int c = 0; c < nc_; ++c) {
      Card &K = *cards_[static_cast<size_t>(c)];
      auto &q = fab.compute(static_cast<size_t>(c));
      ls_.hot_bytes[static_cast<size_t>(c)] = experts_->hot_bytes(c);
      std::vector<const uint8_t *> t(static_cast<size_t>(M) * E);
      std::vector<uint8_t> cf(t.size(), 0);
      for (int m = 0; m < M; ++m) {
        for (int e = 0; e < E; ++e) {
          const size_t i = static_cast<size_t>(m) * E + e;
          if (experts_->hot(m, e)) {
            t[i] = experts_->card_blob(m, e, c);
          } else {
            t[i] = reinterpret_cast<const uint8_t *>(common::IqExpertStore::handle(m, e));
            cf[i] = 2;
          }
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
  } else {
    ls_.moe_cpu = "off (no MoE layers)";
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
  for (auto &card : cards_)
    for (void *ptr : card->mem) fab_.release(ptr);
  for (void *ptr : set_mem_) fab_.release(ptr);
  if (seg_pin_) fab_.release(seg_pin_);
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
    throw std::invalid_argument("glm_dsa model: moe_cpu mode must be auto, avx512, or avx2");
  if (k::kMoeCpuRows * cfg_.topk > k::kMoeCpuMax)
    throw std::runtime_error("glm_dsa model: top-k exceeds CPU pool request size");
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
  char b[256];
  std::snprintf(b, sizeof b, "on: %s, %d threads/card, %lld cold experts, timeout %d ms",
                k::moe_cpu_isa_name(isa), threads, static_cast<long long>(ls_.cold_experts), o.timeout_ms);
  ls_.moe_cpu = b;
}

void Model::begin_sequence(int slot) {
  if (slot < 0 || slot >= slots_)
    throw std::invalid_argument("glm_dsa model: slot " + std::to_string(slot) + " of " + std::to_string(slots_));
  for (int c = 0; c < nc_; ++c) fab_.compute(static_cast<size_t>(c)).wait();
  pos_[slot] = 0;
}

void Model::step(const int32_t *tokens, int rows, int slot) {
  if (rows < 1 || rows > step_cap_) throw std::invalid_argument("glm_dsa model: rows 1.." + std::to_string(step_cap_));
  if (slot < 0 || slot >= slots_) throw std::invalid_argument("glm_dsa model: invalid slot");
  if (pos_[slot] + rows > cap_) throw std::runtime_error("glm_dsa model: step exceeds context " + std::to_string(cap_));
  run_step(tokens, rows, &slot, 0);
}

void Model::step_slots(const int *slot, const int32_t *tokens, int n) {
  if (n < 1 || n > slots_) throw std::invalid_argument("glm_dsa model: invalid batch slot count");
  if (n == 1) return step(tokens, 1, slot[0]);
  uint32_t seen = 0;
  for (int r = 0; r < n; ++r) {
    if (slot[r] < 0 || slot[r] >= slots_ || (seen >> slot[r] & 1u))
      throw std::invalid_argument("glm_dsa model: duplicate or invalid slot");
    seen |= 1u << slot[r];
    if (pos_[slot[r]] + 1 > cap_) throw std::runtime_error("glm_dsa model: step exceeds context");
  }
  run_step(tokens, n, slot, 1);
}

void Model::prompt(const int32_t *tokens, int n, bool all_heads, const std::function<void(int, int)> &each, int slot) {
  if (n < 1) throw std::invalid_argument("glm_dsa model: empty prompt");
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

void Model::run_step(const int32_t *tokens, int rows, const int *slot, int seg_rows) {
  for (int r = 0; r < rows; ++r)
    if (tokens[r] < 0 || tokens[r] >= cfg_.vocab) throw std::invalid_argument("glm_dsa model: token id outside vocab");
  const bool decode = rows == 1 || seg_rows != 0;
  if (experts_) experts_->scan(!decode || in_prompt_);
  head_->set_ids(tokens, rows);
  t_ = StepTimes{};
  int64_t need = 0;
  if (seg_rows) {
    for (int r = 0; r < rows; ++r) {
      int32_t *rec = seg_pin_ + static_cast<size_t>(r) * k::kSegRec;
      rec[k::kSegPos] = static_cast<int32_t>(pos_[slot[r]]);
      rec[k::kSegSlot] = slot[r];
      need = std::max(need, pos_[slot[r]] + 1);
    }
    need = std::max<int64_t>(need, rows);
  } else {
    seg_pin_[k::kSegPos] = static_cast<int32_t>(pos_[slot[0]]);
    seg_pin_[k::kSegSlot] = slot[0];
    need = pos_[slot[0]] + rows;
  }
  const uint64_t pool0 = cpu_on_ && cpu_pool_[0] ? cpu_pool_[0]->row_picks() : 0;
  const auto t1 = std::chrono::steady_clock::now();
  submit_step(rows, need, seg_rows);
  const auto t2 = std::chrono::steady_clock::now();
  head_->wait();
  t_.submit = std::chrono::duration<double, std::milli>(t2 - t1).count();
  t_.wait = since_ms(t2);
  if (seg_rows)
    for (int r = 0; r < rows; ++r) ++pos_[slot[r]];
  else
    pos_[slot[0]] += rows;
  cpu_timeout_check();
  if (const uint32_t e = wire_errors())
    throw std::runtime_error("glm_dsa model: mailbox wait timed out (wire error bits " + std::to_string(e) + ")");
  if (cfg_.moe_layers() > 0) count_hits(rows, pool0, decode);
  if (exchange_) exchange_->tick(decode ? 1 : rows);
}

void Model::submit_step(int rows, int64_t bound, int seg_rows) {
  Sets &S = *sets_;
  const int L = cfg_.layers, H = cfg_.hidden;
  const float eps = S.norm.eps;
  for (int c = 0; c < nc_; ++c)
    fab_.compute(static_cast<size_t>(c))
        .memcpy(cards_[static_cast<size_t>(c)]->seg, seg_pin_,
                static_cast<size_t>(seg_rows ? rows : 1) * k::kSegRec * 4);
  head_->embed(rows);

  for (int l = 0; l < L; ++l) {
    // 1. Pre-attention RMSNorm (with previous layer's FFN residual add fused when l > 0)
    for (int c = 0; c < nc_; ++c) {
      auto &q = fab_.compute(static_cast<size_t>(c));
      Card &K = *cards_[static_cast<size_t>(c)];
      rms_norm_f32(q, rows, H, head_->res(c), l > 0 ? K.y : nullptr,
                   S.norm.attn[static_cast<size_t>(c)][static_cast<size_t>(l)], eps, K.x);
    }

    // 2. MLA + DSA attention (TP all-reduce inside)
    for (int c = 0; c < nc_; ++c) {
      auto &q = fab_.compute(static_cast<size_t>(c));
      Card &K = *cards_[static_cast<size_t>(c)];
      MlaDsaStep st;
      st.seg = K.seg;
      st.pos_bound = static_cast<int>(bound);
      st.stride = k::kSegRec;
      st.seg_rows = seg_rows;
      mla_dsa_decode(q, S.mla.dims, S.mla.hq(), rows, K.x,
                     S.mla.w[static_cast<size_t>(c)][static_cast<size_t>(l)], S.mla.inv_freq[static_cast<size_t>(c)],
                     S.mla.hadamard[static_cast<size_t>(c)], K.caches[static_cast<size_t>(l)], st, K.asc, &K.pw,
                     pair_parity_, K.y);
    }
    pair_parity_ ^= 1;

    // 3. Residual add + pre-FFN RMSNorm
    for (int c = 0; c < nc_; ++c) {
      auto &q = fab_.compute(static_cast<size_t>(c));
      Card &K = *cards_[static_cast<size_t>(c)];
      rms_norm_f32(q, rows, H, head_->res(c), K.y, S.norm.ffn[static_cast<size_t>(c)][static_cast<size_t>(l)], eps, K.x);
    }

    // 4. Dense SwiGLU (layers 0..2) or MoE + shared expert (layers 3..77)
    const int m = cfg_.moe_slot(l);
    if (m < 0) {
      for (int c = 0; c < nc_; ++c) {
        auto &q = fab_.compute(static_cast<size_t>(c));
        Card &K = *cards_[static_cast<size_t>(c)];
        ffn_decode(q, rows, K.x, S.ffn.w[static_cast<size_t>(c)][static_cast<size_t>(l)], S.ffn.inter_c, K.fsc, &K.pw,
                   pair_parity_, K.y);
      }
      pair_parity_ ^= 1;
    } else {
      for (int c = 0; c < nc_; ++c) {
        auto &q = fab_.compute(static_cast<size_t>(c));
        Card &K = *cards_[static_cast<size_t>(c)];
        k::MoeScratch sc = K.msc;
        sc.route = K.msc.route + m;
        if (c == 0 && hits_ && (rows == 1 || seg_rows)) sc.hits = hits_ + static_cast<size_t>(m) * cfg_.experts;
        k::moe_decode(q, S.moe.shape_of(c), rows, K.x, S.moe.w[static_cast<size_t>(c)][static_cast<size_t>(m)], sc,
                      &K.mw, moe_parity_, K.y, 0, 0, cpu_on_ ? &cpu_link_[c] : nullptr);
      }
      moe_parity_ ^= 1;
    }
  }

  // Final residual add + output RMSNorm + vocab-parallel LM head + greedy pick
  for (int c = 0; c < nc_; ++c)
    residual_add(fab_.compute(static_cast<size_t>(c)), rows, H, head_->res(c), cards_[static_cast<size_t>(c)]->y);
  head_->final_norm(rows, eps);
  head_->lm_pick(rows);
}

std::vector<int32_t> Model::tokens(int rows) { return head_->tokens(0, rows); }

void Model::logits(int rows, std::vector<float> &out) {
  if (rows < 0 || rows > LmHead::kRows) throw std::invalid_argument("glm_dsa model logits: rows 0..32");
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
  const int M = cfg_.moe_layers(), K = cfg_.topk, T = k::kMoeMaxTopk;
  if (M == 0) {
    ids.clear();
    return;
  }
  std::vector<int32_t> raw(static_cast<size_t>(M) * rows * T);
  auto &q = fab_.compute(0);
  const auto *base = reinterpret_cast<const char *>(cards_[0]->msc.route);
  for (int m = 0; m < M; ++m)
    q.memcpy(raw.data() + static_cast<size_t>(m) * rows * T,
             base + static_cast<size_t>(m) * sizeof(k::MoeRoute) + offsetof(k::MoeRoute, ids),
             static_cast<size_t>(rows) * T * sizeof(int32_t));
  q.wait();
  ids.resize(static_cast<size_t>(M) * rows * K);
  for (int m = 0; m < M; ++m)
    for (int r = 0; r < rows; ++r)
      for (int j = 0; j < K; ++j)
        ids[(static_cast<size_t>(m) * rows + r) * K + j] = raw[(static_cast<size_t>(m) * rows + r) * T + j];
}

void Model::count_hits(int rows, uint64_t pool0, bool decode) {
  const int M = cfg_.moe_layers(), K = cfg_.topk, E = cfg_.experts;
  const uint64_t picks = static_cast<uint64_t>(M) * K * rows;
  if (decode && cpu_on_ && cpu_pool_[0]) {
    const uint64_t cold = std::min(cpu_pool_[0]->row_picks() - pool0, picks);
    ++hit_.decode_steps;
    hit_.decode_picks += picks;
    hit_.decode_hot += picks - cold;
    return;
  }
  route_ids(rows, ids_host_);
  uint64_t hot = 0;
  for (int m = 0; m < M; ++m)
    for (size_t i = 0; i < static_cast<size_t>(rows) * K; ++i) {
      const int e = ids_host_[static_cast<size_t>(m) * rows * K + i];
      hot += e >= 0 && e < E && experts_->hot(m, e);
    }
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
  d.decode_steps = a.decode_steps - b.decode_steps;
  d.decode_picks = a.decode_picks - b.decode_picks;
  d.decode_hot = a.decode_hot - b.decode_hot;
  d.prompt_steps = a.prompt_steps - b.prompt_steps;
  d.prompt_picks = a.prompt_picks - b.prompt_picks;
  d.prompt_hot = a.prompt_hot - b.prompt_hot;
  return d;
}

std::string Model::hit_line(const HitStats &h) {
  auto one = [](const char *name, uint64_t hot, uint64_t picks, uint64_t steps) {
    char b[192];
    if (picks == 0) std::snprintf(b, sizeof b, "%s - (no steps)", name);
    else
      std::snprintf(b, sizeof b, "%s %.1f %% (hot %s of %s picks, %s steps)", name,
                    100.0 * static_cast<double>(hot) / static_cast<double>(picks), grouped(hot).c_str(),
                    grouped(picks).c_str(), grouped(steps).c_str());
    return std::string(b);
  };
  return "hit rate " + one("decode", h.decode_hot, h.decode_picks, h.decode_steps) + ", " +
         one("prompt", h.prompt_hot, h.prompt_picks, h.prompt_steps);
}

bool Model::cards_agree() {
  const size_t n = static_cast<size_t>(LmHead::kRows) * cfg_.hidden;
  std::vector<uint16_t> r[kMaxCards], o[kMaxCards];
  for (int c = 0; c < nc_; ++c) {
    r[c].resize(n);
    o[c].resize(n);
    fab_.compute(static_cast<size_t>(c)).memcpy(r[c].data(), head_->res(c), n * 2);
    fab_.compute(static_cast<size_t>(c)).memcpy(o[c].data(), head_->card(c).out, n * 2).wait();
  }
  for (int c = 1; c < nc_; ++c)
    if (r[c] != r[0] || o[c] != o[0]) return false;
  return true;
}

uint32_t Model::wire_errors() {
  uint32_t bits = 0;
  for (int c = 0; c < nc_; ++c) {
    uint32_t w[32] = {};
    fab_.compute(static_cast<size_t>(c)).memcpy(w, cards_[static_cast<size_t>(c)]->err, sizeof w).wait();
    bits |= w[0] | w[16] | head_->wire_error(c);
  }
  return bits;
}

Model::MoeCpuStats Model::moe_cpu_stats() const {
  MoeCpuStats s;
  for (int c = 0; c < nc_; ++c) {
    if (!cpu_pool_[c]) continue;
    s.requests += cpu_pool_[c]->served();
    s.experts += cpu_pool_[c]->experts();
    s.slow += cpu_pool_[c]->slow();
    s.late += cpu_pool_[c]->late();
    s.stolen += cpu_pool_[c]->stolen();
    s.steal = s.steal || cpu_pool_[c]->steal();
    s.busy_us += cpu_pool_[c]->busy_us();
    s.max_us = std::max(s.max_us, cpu_pool_[c]->max_us());
    s.timeouts += __atomic_load_n(&cpu_link_[c].mail->timeouts, __ATOMIC_RELAXED);
  }
  s.timeouts += timeouts_cleared_;
  return s;
}

void Model::cpu_timeout_check() const {
  for (int c = 0; c < nc_ && cpu_on_; ++c) {
    if (__atomic_load_n(&cpu_link_[c].mail->timeouts, __ATOMIC_RELAXED) != 0u) {
      const uint64_t ticks = cpu_link_[c].wait_cycles;
      throw std::runtime_error("glm_dsa model: MoE CPU pool timeout on card " + std::to_string(c) +
                               " (bound " + std::to_string(ticks / k::kGtTicksPerMsMin) + " ms)");
    }
  }
}

bool Model::recover_after_pool_timeout(int wait_ms) {
  try {
    for (int c = 0; c < nc_; ++c) fab_.compute(static_cast<size_t>(c)).wait_and_throw();
    if (wire_errors() != 0u) return false;
  } catch (...) {
    return false;
  }
  bool timed_out = false;
  for (int c = 0; c < nc_ && cpu_on_; ++c)
    timed_out = timed_out || (cpu_link_[c].mail && __atomic_load_n(&cpu_link_[c].mail->timeouts, __ATOMIC_ACQUIRE) != 0u);
  if (!timed_out) return false;
  const auto t0 = std::chrono::steady_clock::now();
  for (int c = 0; c < nc_ && cpu_on_; ++c) {
    k::MoeCpuMail *mail = cpu_link_[c].mail;
    if (!cpu_pool_[c] || !mail) continue;
    while (__atomic_load_n(&mail->done, __ATOMIC_ACQUIRE) != __atomic_load_n(&mail->req, __ATOMIC_ACQUIRE)) {
      if (since_ms(t0) > wait_ms) return false;
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
  }
  for (int c = 0; c < nc_ && cpu_on_; ++c)
    if (cpu_link_[c].mail) timeouts_cleared_ += __atomic_exchange_n(&cpu_link_[c].mail->timeouts, 0u, __ATOMIC_ACQ_REL);
  fab_.mail_restore();
  for (int sl = 0; sl < slots_; ++sl) begin_sequence(sl);
  ++recoveries_;
  return true;
}

bool Model::expert_hot(int slot, int expert) const { return experts_ && experts_->hot(slot, expert); }
bool Model::wait_warm(double max_s) const { return !experts_ || experts_->wait_warm(max_s, "glm_dsa"); }
uint64_t Model::background_read_bytes() const { return experts_ ? experts_->stats().warm_bytes : 0; }
common::IqDirectStats Model::direct_stats(bool take_max) const {
  return experts_ ? experts_->direct_stats(take_max) : common::IqDirectStats{};
}

}  // namespace xenithium::arch::glm_dsa
