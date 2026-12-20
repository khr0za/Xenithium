#include "xenithium/arch/glm_dsa/model.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>

#include "attn.hpp"
#include "ffn.hpp"
#include "layers.hpp"
#include "lm_head.hpp"
#include "moe_set.hpp"
#include "step.hpp"
#include "xenithium/load/dense_layout.hpp"
#include "xenithium/kernels/comm/wait_bound.hpp"
#include "xenithium/kernels/comm/wire.hpp"
#include "xenithium/kernels/rows.hpp"
#include "xenithium/load/dense_store.hpp"
#include "xenithium/model/config.hpp"
#include "xenithium/rt/l0.hpp"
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

}  // namespace

namespace sx = sycl::ext::oneapi::experimental;

struct Model::Graphs {
  struct Entry {
    std::vector<sx::command_graph<sx::graph_state::executable>> exec;
    int end_pair = 0, end_moe = 0;
  };
  int64_t bound = 0;
  Entry entries[2][2];
};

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
  uint32_t *status = nullptr;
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
  if (!std::isfinite(opt.reserve_gib) || opt.reserve_gib < 0)
    throw std::invalid_argument("glm_dsa model: invalid VRAM reserve");

  const auto mc = model::ModelConfig::load(dir);
  cfg_ = Config::parse(mc);
  const int full_moe = cfg_.moe_layers();
  if (opt.layers > 0) cfg_ = cfg_.truncated(opt.layers);
  if (opt.context < 1 || opt.context > cfg_.max_position_embeddings)
    throw std::invalid_argument("glm_dsa model: context outside the checkpoint range");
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
  // Check the full slot allocation before touching VRAM. The generic server
  // context can exceed a B70's entire memory even with no weights loaded.
  ls_.slot_bytes = static_cast<uint64_t>(slot_state_bytes(cfg_, cap_));
  const auto required = expert_bytes_per_card(cfg_, dir, nc_);
  const auto dense_bytes = load::dense_card_bytes(ck_, plan, nc_);
  if (opt.hot_bytes_per_card >= 0 && required > opt.hot_bytes_per_card)
    throw std::runtime_error("glm_dsa: XEN_HOT_GIB must cover all active experts");
  for (int c = 0; c < nc_; ++c) {
    const auto v = l0::vram_state(loader.info(fab.rank_index(c)));
    if (!v.ok && M && opt.hot_bytes_per_card < 0)
      throw std::runtime_error("glm_dsa: no free VRAM reading. Set XEN_HOT_GIB to the expert budget per rank.");
    const auto bytes = dense_bytes[c] + required + slots_ * ls_.slot_bytes;
    if (v.ok && bytes + opt.reserve_gib * kGiB > v.free)
      throw std::runtime_error("glm_dsa: rank " + std::to_string(c) + " needs at least " +
                               std::to_string(bytes / kGiB + opt.reserve_gib) +
                               " GiB for weights, caches and reserve. Reduce --context or --slots.");
  }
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
    K.status = static_cast<uint32_t *>(fab.alloc_host(4096));
    std::memset(K.status, 0, 4096);
    K.mem.push_back(K.status);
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
    K.asc.part = static_cast<float *>(dev(mla_dsa_part_floats(R, hq) * sizeof(float)));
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
      K.msc.route = static_cast<k::MoeRoute *>(dev(sizeof(k::MoeRoute)));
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
    // Recheck after scratch, mailbox and allocation overhead on each rank.
    ls_.free_after_dense_gib = -1;
    for (int c = 0; c < nc_; ++c) {
      const auto v = l0::vram_state(loader.info(fab.rank_index(c)));
      if (!v.ok) {
        if (opt.hot_bytes_per_card < 0) throw std::runtime_error("glm_dsa: lost free VRAM reading");
        continue;
      }
      const double free = v.free / kGiB;
      if (ls_.free_after_dense_gib < 0 || free < ls_.free_after_dense_gib) ls_.free_after_dense_gib = free;
      if (required / kGiB + opt.reserve_gib > free)
        throw std::runtime_error("glm_dsa: insufficient VRAM for all experts. Reduce --context or --slots.");
    }
    if (M < full_moe) {
      // The store reads the full manifest. Only the active prefix gets VRAM.
      rank.resize(static_cast<size_t>(full_moe) * E);
      std::fill_n(rank.begin(), static_cast<size_t>(M) * E, 1.0);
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
    so.hot_bytes_per_card = required;
    so.rank = rank.empty() ? nullptr : &rank;
    so.threads = opt.threads;
    so.populate = false;
    experts_->load(so);
    ls_.experts_s = experts_->stats().load_s;
    ls_.cold_bytes = experts_->stats().cold_bytes;

    for (int m = 0; m < M; ++m) {
      if (experts_->layout(m).inter_c() != S.moe.shape.inter_local())
        throw std::runtime_error("glm_dsa model: XIQ slot " + std::to_string(m) + " inter_c mismatch");
      ls_.hot_experts += experts_->hot_count(m);
    }
    if (ls_.hot_experts != static_cast<int64_t>(M) * E)
      throw std::runtime_error("glm_dsa: incomplete device expert placement");
    for (int c = 0; c < nc_; ++c) {
      Card &K = *cards_[static_cast<size_t>(c)];
      auto &q = fab.compute(static_cast<size_t>(c));
      ls_.hot_bytes[static_cast<size_t>(c)] = experts_->hot_bytes(c);
      std::vector<const uint8_t *> t(static_cast<size_t>(M) * E);
      for (int m = 0; m < M; ++m)
        for (int e = 0; e < E; ++e)
          t[static_cast<size_t>(m) * E + e] = experts_->card_blob(m, e, c);
      const size_t bytes = t.size() * sizeof(t[0]);
      K.tab = static_cast<const uint8_t **>(fab.alloc(static_cast<size_t>(c), bytes));
      K.mem.push_back(K.tab);
      q.memcpy(K.tab, t.data(), bytes).wait();
      for (int m = 0; m < M; ++m) {
        k::MoeWeights &w = S.moe.w[static_cast<size_t>(c)][static_cast<size_t>(m)];
        w.blobs = K.tab + static_cast<size_t>(m) * E;
        w.iq = experts_->layout(m);
      }
    }
  }

  fab_.mail_seal();
  ls_.total_s = since_s(t_all);
}

void Model::drain() { fab_.drain(); }

Model::~Model() {
  drain();
  graphs_.reset();
  experts_.reset();
  head_.reset();
  for (auto &card : cards_)
    for (void *ptr : card->mem) fab_.release(ptr);
  for (void *ptr : set_mem_) fab_.release(ptr);
  if (seg_pin_) fab_.release(seg_pin_);
}

void Model::begin_sequence(int slot) {
  if (slot < 0 || slot >= slots_)
    throw std::invalid_argument("glm_dsa model: slot " + std::to_string(slot) + " of " + std::to_string(slots_));
  pos_[slot] = 0;
}

void Model::step(const int32_t *tokens, int rows, int slot) {
  run_step(tokens, rows, &slot, 0);
}

void Model::step_slots(const int *slot, const int32_t *tokens, int n) {
  if (n < 1 || n > slots_) throw std::invalid_argument("glm_dsa model: invalid batch slot count");
  run_step(tokens, n, slot, n > 1 ? 1 : 0);
}

void Model::prompt(const int32_t *tokens, int n, bool all_heads, const std::function<void(int, int)> &each, int slot) {
  if (slot < 0 || slot >= slots_ || n < 1 || pos_[slot] + n > cap_)
    throw std::invalid_argument("glm_dsa model: invalid prompt slot or length");
  for (int i = 0; i < n; i += step_cap_) {
    const int rows = std::min(step_cap_, n - i);
    const bool output = all_heads || i + rows >= n;
    run_step(tokens + i, rows, &slot, 0, output);
    if (each && output) each(i, rows);
  }
}

void Model::run_step(const int32_t *tokens, int rows, const int *slot, int seg_rows, bool output) {
  if (rows < 1 || rows > step_cap_) throw std::invalid_argument("glm_dsa model: invalid step size");
  const int64_t need = prepare_segments(seg_pin_, pos_, slots_, cap_, slot, rows, seg_rows != 0);
  for (int r = 0; r < rows; ++r)
    if (tokens[r] < 0 || tokens[r] >= cfg_.vocab) throw std::invalid_argument("glm_dsa model: token id outside vocab");
  const bool decode = rows == 1 || seg_rows != 0;
  head_->set_ids(tokens, rows);
  t_ = StepTimes{};
  const auto t1 = std::chrono::steady_clock::now();
  if (opt_.graphs && rows == 1 && output) run_graph(need);
  else submit_step(rows, need, seg_rows, output);
  const auto t2 = std::chrono::steady_clock::now();
  head_->wait();
  t_.submit = std::chrono::duration<double, std::milli>(t2 - t1).count();
  t_.wait = since_ms(t2);
  if (const uint32_t e = wire_errors())
    throw std::runtime_error("glm_dsa model: mailbox wait timed out (wire error bits " + std::to_string(e) + ")");
  if (seg_rows)
    for (int r = 0; r < rows; ++r) ++pos_[slot[r]];
  else
    pos_[slot[0]] += rows;
  const uint64_t picks = static_cast<uint64_t>(cfg_.moe_layers()) * cfg_.topk * rows;
  if (decode) {
    ++hit_.decode_steps;
    hit_.decode_picks += picks;
    hit_.decode_hot += picks;
  } else {
    ++hit_.prompt_steps;
    hit_.prompt_picks += picks;
    hit_.prompt_hot += picks;
  }
}

// Only the score grid and wire parities vary on the host. Each replay reads the
// new slot, position and token from stable pinned buffers. Keep one bucket at a time.
void Model::run_graph(int64_t need) {
  int64_t bound = cfg_.idx_topk;
  while (bound < need) bound *= 2;
  bound = std::min(bound, cap_);
  if (!graphs_ || graphs_->bound != bound) {
    graphs_ = std::make_unique<Graphs>();
    graphs_->bound = bound;
  }
  const int pp = pair_parity_, mp = moe_parity_;
  auto &entry = graphs_->entries[pp][mp];
  if (entry.exec.empty()) {
    std::vector<sx::command_graph<sx::graph_state::modifiable>> recording;
    int active = 0;
    try {
      // A device without the graph extension can reject construction itself.
      recording.reserve(nc_);
      for (int c = 0; c < nc_; ++c) {
        auto &q = fab_.compute(c);
        recording.emplace_back(q.get_context(), q.get_device());
      }
      for (; active < nc_; ++active) recording[active].begin_recording(fab_.compute(active));
      submit_step(1, bound);
      entry.end_pair = pair_parity_;
      entry.end_moe = moe_parity_;
      pair_parity_ = pp;
      moe_parity_ = mp;
      while (active) recording[--active].end_recording();
      for (auto &g : recording) entry.exec.push_back(g.finalize());
    } catch (const sycl::exception &e) {
      while (active) recording[--active].end_recording();
      pair_parity_ = pp;
      moe_parity_ = mp;
      graphs_.reset();
      opt_.graphs = false;
      std::fprintf(stderr, "glm_dsa: graph recording failed (%s), using direct SYCL submission\n", e.what());
      return submit_step(1, need);
    } catch (...) {
      pair_parity_ = pp;
      moe_parity_ = mp;
      while (active) recording[--active].end_recording();
      throw;
    }
  }
  for (int c = 0; c < nc_; ++c) fab_.compute(c).ext_oneapi_graph(entry.exec[c]);
  pair_parity_ = entry.end_pair;
  moe_parity_ = entry.end_moe;
}

void Model::submit_step(int rows, int64_t bound, int seg_rows, bool output) {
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
        k::moe_decode(q, S.moe.shape_of(c), rows, K.x, S.moe.w[static_cast<size_t>(c)][static_cast<size_t>(m)], K.msc,
                      &K.mw, moe_parity_, K.y);
      }
      moe_parity_ ^= 1;
    }
  }

  // Intermediate prefill chunks need only the KV and index caches.
  if (output) {
    for (int c = 0; c < nc_; ++c)
      residual_add(fab_.compute(c), rows, H, head_->res(c), cards_[c]->y);
    head_->final_norm(rows, eps);
    head_->lm_pick(rows);
  }
  // Collect all error words before the one step fence, including on graph replay.
  for (int c = 0; c < nc_; ++c) {
    const Card &card = *cards_[c];
    auto &q = fab_.compute(c);
    q.memcpy(card.status, card.err, 17 * sizeof(uint32_t));
    q.memcpy(card.status + 17, head_->card(c).wire.error, sizeof(uint32_t));
  }
}

std::vector<int32_t> Model::tokens(int rows) { return head_->tokens(rows); }

void Model::logits(int rows, std::vector<float> &out) {
  if (rows < 0 || rows > LmHead::kRows) throw std::invalid_argument("glm_dsa model logits: rows 0..32");
  const size_t V = static_cast<size_t>(head_->vocab_per_card());
  out.resize(static_cast<size_t>(rows) * nc_ * V);
  for (int c = 0; c < nc_; ++c) {
    auto &q = fab_.compute(c);
    for (int r = 0; r < rows; ++r)
      q.memcpy(out.data() + (static_cast<size_t>(r) * nc_ + c) * V, head_->card(c).logits + r * V, V * sizeof(float));
  }
  head_->wait();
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

uint32_t Model::wire_errors() const {
  uint32_t bits = 0;
  for (const auto &card : cards_) bits |= card->status[0] | card->status[16] | card->status[17];
  return bits;
}

}  // namespace xenithium::arch::glm_dsa
