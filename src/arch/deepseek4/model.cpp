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
  if (!opt.host_attention) {
    // TODO(deepseek4-device-attn): implement device kernels for per-head Q RMSNorm, overlap CSA-4+LID (64 heads), and HCA-128.
    throw std::runtime_error("deepseek4 model: device CSA-4/HCA-128 attention kernels are not implemented yet; use host_attention=true");
  }
  if (opt.step_rows_cap < 1 || opt.step_rows_cap > k::kStepRows32) throw std::invalid_argument("deepseek4 model: step_rows_cap 1..32");
  step_cap_ = 1;  // host_attention processes one position at a time
  if (opt.slots != 1) throw std::invalid_argument("deepseek4 model: host_attention holds 1 sequence (slots=1)");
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
  if (opt.layers > 0) cfg_ = cfg_.truncated(opt.layers);
  cap_ = std::max<int64_t>(kSlotPage, (opt.context + kSlotPage - 1) / kSlotPage * kSlotPage);
  const int H = cfg_.hidden, M = cfg_.moe_layers(), E = cfg_.experts;

  model::DeployParams p;
  p.cards = nc_;
  p.rows = step_cap_;
  p.context = cap_;
  p.seqs = 1;
  p.dense_bytes = opt.dense_bytes;
  if (p.dense_bytes != 1 && p.dense_bytes != 2) throw std::invalid_argument("deepseek4 model: dense_bytes must be 1 or 2");
  const auto plan = dense_plan(cfg_, ck_, p);
  dense_ = std::make_unique<load::DenseStore>(fab);
  dense_->load(ck_, plan, opt.threads);
  ls_.dense_s = dense_->stats().total_s;
  for (int c = 0; c < nc_; ++c) ls_.dense_bytes[static_cast<size_t>(c)] = dense_->stats().card_alloc.at(static_cast<size_t>(c));
  head_ = std::make_unique<Head>(fab, *dense_, cfg_);

  // Per-card step buffers, zero_bias for hash layers, and wires
  const size_t R = static_cast<size_t>(k::kStepRows32);
  ls_.slot_bytes = static_cast<uint64_t>(slot_state_bytes(cfg_, cap_));
  std::vector<const float *> zero_bias(static_cast<size_t>(nc_), nullptr);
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
    K.seg = static_cast<int32_t *>(dev(k::kSegRec * kMaxSlots * 4));
    K.err = static_cast<uint32_t *>(dev(256));
    K.zero_bias = static_cast<float *>(dev(static_cast<size_t>(E) * 4));
    zero_bias[static_cast<size_t>(c)] = K.zero_bias;
    q.wait();
    cards_.push_back(std::move(card));
  }

  sets_ = std::make_unique<Sets>(Sets{MhcSet::from(*dense_, cfg_, nc_), HashRouteSet::from(ck_, cfg_), MoeSet::from(*dense_, cfg_, nc_, zero_bias)});
  Sets &S = *sets_;
  seg_pin_ = static_cast<int32_t *>(fab.alloc_host(4096));
  std::memset(seg_pin_, 0, 4096);

  for (int c = 0; c < nc_; ++c) {
    Card &K = *cards_[static_cast<size_t>(c)];
    auto &q = fab.compute(static_cast<size_t>(c));
    auto dev = [&](size_t bytes) {
      bytes = std::max<size_t>(bytes, 64);
      void *ptr = fab.alloc(static_cast<size_t>(c), bytes);
      q.memset(ptr, 0, bytes);
      K.mem.push_back(ptr);
      return ptr;
    };
    K.hsc.part = static_cast<float *>(dev(k::mhc_part_floats(S.mhc.shape) * 4));
    K.hsc.count = static_cast<uint32_t *>(dev(k::mhc_count_words(S.mhc.shape) * 4));
    K.pw.inbox = static_cast<uint32_t *>(fab.alloc_mailbox(static_cast<size_t>(c), k::pair_wire_words(H, nc_) * 4, true));
    K.mem.push_back(K.pw.inbox);
    K.pw.error = K.err;
    const auto msh = S.moe.shape_of(c);
    K.msc.logits = static_cast<float *>(dev(R * S.moe.w[static_cast<size_t>(c)][0].router.n * 4));
    K.msc.route = static_cast<k::MoeRoute *>(dev(sizeof(k::MoeRoute) * static_cast<size_t>(M)));
    K.msc.h = static_cast<bf16 *>(dev(k::moe_h_elems(msh) * 2));
    K.msc.partial = static_cast<float *>(dev(k::moe_partial_elems(msh) * 4));
    K.mw.inbox = static_cast<uint32_t *>(fab.alloc_mailbox(static_cast<size_t>(c), k::moe_wire_words(msh) * 4, true));
    K.mem.push_back(K.mw.inbox);
    K.mw.error = K.err + 16;
    q.memset(K.err, 0, 256);
    q.fill(K.err + k::kWireCapAt, k::kWireCapArmed, 1);
    q.fill(K.err + 16 + k::kWireCapAt, k::kWireCapArmed, 1);
    q.wait();
  }

  k::WireQuad pq, mq;
  pq.cards = mq.cards = nc_;
  for (int c = 0; c < nc_ && (nc_ == 4 || nc_ == 8); ++c) {
    pq.inbox[static_cast<size_t>(c)] = cards_[static_cast<size_t>(c)]->pw.inbox;
    mq.inbox[static_cast<size_t>(c)] = cards_[static_cast<size_t>(c)]->mw.inbox;
  }
  for (int c = 0; c < nc_; ++c) {
    Card &K = *cards_[static_cast<size_t>(c)];
    auto &q = fab.compute(static_cast<size_t>(c));
    if (nc_ == 4 || nc_ == 8) {
      K.pw.quad = pq, K.mw.quad = mq;
      K.pw.quad.card = K.mw.quad.card = c;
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
    if (free_now < 0 && opt.hot_bytes_per_card < 0) throw std::runtime_error("deepseek4 model: sysman free VRAM unavailable; set hot_bytes_per_card");
    int64_t hot = opt.hot_bytes_per_card;
    if (free_now >= 0) {
      ls_.free_after_dense_gib = free_now / kGiB;
      const int64_t room = std::max<int64_t>(0, static_cast<int64_t>(room_now));
      hot = hot < 0 ? room : std::min(hot, room);
    }
    if (!opt.rank_file.empty()) rank = model::read_route_counts(opt.rank_file, full_layers, E);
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

  hattn_ = std::make_unique<HostAttn>(ck_, cfg_, opt.threads);
  ls_.attention = "host (DeepSeek-V4 fp32 reference: SWA / CSA-4+LID / HCA-128)";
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
    throw std::invalid_argument("deepseek4 model: moe_cpu mode must be auto, avx512 or avx2");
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
  run_step(tokens, rows, &slot, 0);
}

void Model::step_slots(const int *slot, const int32_t *tokens, int n) {
  if (n != 1) throw std::invalid_argument("deepseek4 model: host_attention supports 1 slot per step");
  step(tokens, 1, slot[0]);
}

void Model::prompt(const int32_t *tokens, int n, bool all_heads, const std::function<void(int, int)> &each, int slot) {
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
    if (tokens[r] < 0 || tokens[r] >= cfg_.vocab) throw std::invalid_argument("deepseek4 model: token id outside vocabulary");
  const bool decode = rows == 1 || seg_rows != 0;
  if (experts_) experts_->scan(!decode || in_prompt_);
  head_->set_ids(tokens, rows);
  t_ = StepTimes{};
  seg_pin_[k::kSegPos] = static_cast<int32_t>(pos_[slot[0]]);
  seg_pin_[k::kSegSlot] = slot[0];
  const int64_t need = pos_[slot[0]] + rows;
  const uint64_t pool0 = cpu_on_ && cpu_pool_[0] ? cpu_pool_[0]->row_picks() : 0;
  const auto t1 = std::chrono::steady_clock::now();
  submit_step(rows, need, seg_rows);
  const auto t2 = std::chrono::steady_clock::now();
  head_->wait();
  t_.submit = std::chrono::duration<double, std::milli>(t2 - t1).count();
  t_.wait = since_ms(t2);
  pos_[slot[0]] += rows;
  cpu_timeout_check();
  if (const uint32_t e = wire_errors()) throw std::runtime_error("deepseek4 model: wire timeout (" + std::to_string(e) + ")" + wire_captures());
  count_hits(rows, pool0, decode);
  if (exchange_) exchange_->tick(decode ? 1 : rows);
}

void Model::submit_attention(int l, int rows, int64_t bound, int seg_rows) {
  (void)rows;
  (void)bound;
  (void)seg_rows;
  host_attention(l);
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

void Model::submit_step(int rows, int64_t bound, int seg_rows) {
  Sets &S = *sets_;
  const int L = cfg_.layers;
  const auto &hs = S.mhc.shape;  // lag_pre = false (standard DeepSeek-V4 mHC)
  for (int c = 0; c < nc_; ++c)
    fab_.compute(static_cast<size_t>(c)).memcpy(cards_[static_cast<size_t>(c)]->seg, seg_pin_, k::kSegRec * 4);
  head_->embed(rows);
  for (int l = 0; l < L; ++l) {
    for (int c = 0; c < nc_; ++c) {
      auto &q = fab_.compute(static_cast<size_t>(c));
      Card &K = *cards_[static_cast<size_t>(c)];
      const size_t cs = static_cast<size_t>(c), ls = static_cast<size_t>(l);
      if (l == 0) k::mhc_pre(q, hs, rows, head_->res(c), S.mhc.attn[cs][ls], K.hsc, S.mhc.attn_norm[cs][ls], K.x, K.mix);
      else k::mhc_post_pre(q, hs, rows, head_->res(c), K.y, S.mhc.attn[cs][ls], K.hsc, S.mhc.attn_norm[cs][ls], K.x, K.mix);
    }
    submit_attention(l, rows, bound, seg_rows);
    const int m = cfg_.moe_slot(l);
    for (int c = 0; c < nc_; ++c) {
      auto &q = fab_.compute(static_cast<size_t>(c));
      Card &K = *cards_[static_cast<size_t>(c)];
      const size_t cs = static_cast<size_t>(c), ls = static_cast<size_t>(l);
      k::mhc_post_pre(q, hs, rows, head_->res(c), K.y, S.mhc.ffn[cs][ls], K.hsc, S.mhc.ffn_norm[cs][ls], K.x, K.mix);
      k::MoeScratch sc = K.msc;
      sc.route = K.msc.route + m;
      if (c == 0 && hits_ && (rows == 1 || seg_rows)) sc.hits = hits_ + static_cast<size_t>(m) * cfg_.experts;
      // TODO(deepseek4-hash-route): for l < cfg_.hash_layers, pass selected_experts = S.hash.tid2eid[l][token_id]
      // into moe_decode so layers 0..2 route by token hash instead of top-k over router logits.
      k::moe_decode(q, S.moe.shape_of(c), rows, K.x, S.moe.w[cs][static_cast<size_t>(m)], sc, &K.mw, moe_parity_, K.y, 0, 0,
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
  if (rows < 0 || rows > Head::kRows) throw std::invalid_argument("deepseek4 model logits: rows 0..32");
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
  (void)c;
  (void)w;
  (void)hw;
  return "";
}

std::string Model::wire_captures() { return ""; }

double Model::gpu_span_ms() const { return -1.0; }

Model::MoeCpuStats Model::moe_cpu_stats() const {
  MoeCpuStats s;
  for (int c = 0; c < nc_; ++c) {
    if (!cpu_pool_[c]) continue;
    const auto st = cpu_pool_[c]->stats();
    s.requests += st.requests;
    s.experts += st.experts;
    s.timeouts += st.timeouts;
    s.slow += st.slow;
    s.late += st.late;
    s.stolen += st.stolen;
    s.steal = s.steal || st.steal;
    s.busy_us += st.busy_us;
    s.max_us = std::max(s.max_us, st.max_us);
  }
  return s;
}

void Model::cpu_timeout_check() const {
  if (!cpu_on_) return;
  uint64_t t = 0;
  for (int c = 0; c < nc_; ++c)
    if (cpu_link_[c].mail) t += cpu_link_[c].mail->timeouts.load(std::memory_order_relaxed);
  if (t > timeouts_cleared_) throw std::runtime_error("deepseek4 model: MoE CPU pool timed out");
}

bool Model::recover_after_pool_timeout(int wait_ms) {
  if (!cpu_on_) return false;
  try {
    drain();
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(wait_ms);
    for (int c = 0; c < nc_; ++c) {
      while (cpu_link_[c].mail && cpu_link_[c].mail->done.load(std::memory_order_acquire) != cpu_link_[c].mail->req.load(std::memory_order_relaxed)) {
        if (std::chrono::steady_clock::now() >= deadline) return false;
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
      }
    }
    uint64_t t = 0;
    for (int c = 0; c < nc_; ++c)
      if (cpu_link_[c].mail) t += cpu_link_[c].mail->timeouts.load(std::memory_order_relaxed);
    timeouts_cleared_ = t;
    ++recoveries_;
    for (int sl = 0; sl < slots_; ++sl) begin_sequence(sl);
    return true;
  } catch (...) {
    return false;
  }
}

bool Model::expert_hot(int slot, int expert) const { return experts_ && experts_->hot(slot, expert); }
bool Model::wait_warm(double max_s) const { return !experts_ || experts_->wait_warm(max_s); }
uint64_t Model::background_read_bytes() const { return experts_ ? experts_->background_read_bytes() : 0; }
common::IqDirectStats Model::direct_stats(bool take_max) const { return experts_ ? experts_->direct_stats(take_max) : common::IqDirectStats{}; }

void Model::dump_dev(const std::string &, int, const void *, size_t, bool) {}
void Model::dump_host(const std::string &, int, const float *, size_t, const char *) {}

}  // namespace xenithium::arch::deepseek4
