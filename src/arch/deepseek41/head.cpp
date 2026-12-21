#include "head.hpp"
#include "xenithium/util/env.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_map>

#include "xenithium/kernels/comm/wire.hpp"  // kWireCapAt

namespace xenithium::arch::deepseek41 {

namespace k = xenithium::kernels;

namespace {

struct HeadScreenCard {
  k::DenseWeights lm2;
  void *codes = nullptr;
  float *scales = nullptr;
  void *sel_scratch = nullptr;
  int32_t *tiles = nullptr;
  float *pick_buf = nullptr;
};

struct HeadScreenState {
  bool enabled = false;
  int tiles_per_part = 0;
  int parts = 1;
  int max_rows = 16;
  std::vector<HeadScreenCard> cards;
};

std::mutex g_head_screen_mu;
std::unordered_map<const Head *, HeadScreenState> g_head_screen;

template <k::DenseKind KIND>
class DsHeadPackI2K;
class DsHeadScatterTilesK;

// Build a bit-exact DenseKind::i2 screening copy directly on device from the packed i8/bf16 lm_head slice
// (matching pack.cpp::quantize_i2_groups + pack_dense_i2). One 16-item work-group per (128-k group, 16-row tile).
template <k::DenseKind KIND>
sycl::event pack_lm_i2_from_dense(sycl::queue &q, const k::DenseWeights &src, uint8_t *out_codes, float *out_scales) {
  const int n = src.n, kk = src.k, tiles = n / 16, groups = kk / 128;
  const void *w_ptr = src.w;
  const float *row_scale = src.scale;
  return q.submit([&](sycl::handler &h) {
    sycl::local_accessor<float, 1> v_slm(sycl::range<1>(16 * 128), h);
    sycl::local_accessor<uint8_t, 1> qblk(sycl::range<1>(k::kDenseCalls * k::kDenseCallElems), h);
    h.parallel_for<DsHeadPackI2K<KIND>>(
        sycl::nd_range<2>({static_cast<size_t>(groups), static_cast<size_t>(tiles) * 16}, {1, 16}),
        [=](sycl::nd_item<2> it) {
          const int g = static_cast<int>(it.get_group(0));
          const int t = static_cast<int>(it.get_group(1));
          const int lane = static_cast<int>(it.get_local_id(1));
          const int row = t * 16 + lane;
          const size_t blk_base = (static_cast<size_t>(g) * tiles + t) * (k::kDenseCalls * k::kDenseCallElems);
          const float rsc = KIND == k::DenseKind::i8 ? row_scale[row] : 1.f;
          const int vbase = lane * 128;
          float ss = 0.f;
          for (int j = 0; j < k::kDenseCalls; ++j) {
            for (int kin = 0; kin < 16; ++kin) {
              const size_t in_call = static_cast<size_t>(j) * k::kDenseCallElems + (kin / 2) * 32 + lane * 2 + (kin & 1);
              float val = 0.f;
              if constexpr (KIND == k::DenseKind::i8) {
                val = static_cast<float>(static_cast<const int8_t *>(w_ptr)[blk_base + in_call]) * rsc;
              } else {
                val = static_cast<float>(static_cast<const Head::bf16 *>(w_ptr)[blk_base + in_call]);
              }
              v_slm[vbase + j * 16 + kin] = val;
              ss += val * val;
            }
          }
          const float rms = sycl::sqrt(ss / 128.f);
          float best_s = 0.f;
          float best_e = -1.f;
          if (rms > 0.f) {
            for (int step = 0; step <= 24; ++step) {
              const float sc = rms * (0.5f + 0.05f * static_cast<float>(step));
              float err = 0.f;
              for (int i = 0; i < 128; ++i) {
                const float vi = v_slm[vbase + i];
                const float qf = sycl::clamp(sycl::floor(vi / sc) + 2.f, 0.f, 3.f);
                const float d = vi - (qf - 1.5f) * sc;
                err += d * d;
              }
              if (best_e < 0.f || err < best_e) {
                best_e = err;
                best_s = sc;
              }
            }
          }
          out_scales[static_cast<size_t>(g) * n + row] = best_s;
          for (int j = 0; j < k::kDenseCalls; ++j) {
            for (int kin = 0; kin < 16; ++kin) {
              const size_t in_call = static_cast<size_t>(j) * k::kDenseCallElems + (kin / 2) * 32 + lane * 2 + (kin & 1);
              const float qf = best_s > 0.f ? sycl::clamp(sycl::floor(v_slm[vbase + j * 16 + kin] / best_s) + 2.f, 0.f, 3.f) : 1.f;
              qblk[in_call] = static_cast<uint8_t>(qf);
            }
          }
          sycl::group_barrier(it.get_group());
          uint8_t *dst = out_codes + (static_cast<size_t>(g) * tiles + t) * 512;
          for (int m = 0; m < 32; ++m) {
            const int b = lane * 32 + m;
            dst[b] = static_cast<uint8_t>((qblk[4 * b + 0] & 3u) | ((qblk[4 * b + 1] & 3u) << 2) |
                                          ((qblk[4 * b + 2] & 3u) << 4) | ((qblk[4 * b + 3] & 3u) << 6));
          }
        });
  });
}

// Copy only the shortlisted exact-rescored tiles from K.logits into pick_buf (pre-filled with -INFINITY) so
// greedy_pick compares strictly exact rescored logits and never selects an un-rescored 2-bit approximate score.
sycl::event scatter_screened_tiles(sycl::queue &q, int rows, int vpc, const int32_t *tiles, int per_row,
                                   const float *logits, float *pick_buf) {
  const size_t total = static_cast<size_t>(rows) * per_row * 16;
  return q.parallel_for<DsHeadScatterTilesK>(sycl::range<1>(total), [=](sycl::id<1> id) {
    const size_t idx = id[0];
    const size_t rt = idx / 16;
    const int j = static_cast<int>(idx % 16);
    const int r = static_cast<int>(rt / static_cast<size_t>(per_row));
    const int col = tiles[rt] * 16 + j;
    pick_buf[static_cast<size_t>(r) * vpc + col] = logits[static_cast<size_t>(r) * vpc + col];
  });
}

}  // namespace

Head::Head(Fabric &fab, const load::DenseStore &dense, const Config &cfg, bool drafter)
    : fab_(fab), hidden_(cfg.hidden), streams_(cfg.hc) {
  const int C = static_cast<int>(fab.size());
  if (C != 2 && C != 4 && C != 8) throw std::runtime_error("deepseek41 head: runs on 2, 4, or 8 cards");
  if (cfg.vocab % (16 * C)) throw std::runtime_error("deepseek41 head: vocab does not split into 16-row tiles per card");
  vpc_ = static_cast<int>(cfg.vocab / C);
  const bool project = cfg.owns(cfg.layers - 1);
  const bool pipeline = cfg.first_layer || cfg.end_layer;
  const size_t H = static_cast<size_t>(hidden_), R = static_cast<size_t>(kRows);
  // The handoff places the lagged FFN mix immediately after the live residual rows.
  const size_t res_bytes = (pipeline ? 2 : 1) * R * (streams_ * H * sizeof(bf16) + (pipeline ? sizeof(k::MhcMix) : 0));
  if (pipeline) lane_stride_ = res_bytes / 2 / sizeof(bf16);
  cards_.resize(static_cast<size_t>(C));
  ev_.resize(static_cast<size_t>(C));
  for (int c = 0; c < C; ++c) {
    if (cfg.owns(0) || drafter) {
      const auto &emb = dense.at(c, "token_embd.weight");
      if (emb.bytes != static_cast<size_t>(cfg.vocab) * H * 2)
        throw std::runtime_error("deepseek41 head: token_embd must be bf16 [vocab][hidden]");
      embed_.push_back(reinterpret_cast<const bf16 *>(emb.ptr));
    }

    Card &K = cards_[static_cast<size_t>(c)];
    auto dev = [&](size_t bytes) { return fab.alloc(static_cast<size_t>(c), std::max<size_t>(bytes, 4096)); };
    K.res = static_cast<bf16 *>(dev(res_bytes));
    K.wire.error = static_cast<uint32_t *>(dev(3 * 64));  // pick, attention and MoE captures, one cache line each
    if (!project) continue;
    const auto &norm = dense.at(c, "output_norm.weight");
    if (norm.bytes != H * 4) throw std::runtime_error("deepseek41 head: output_norm must be fp32 [hidden]");
    norm_.push_back(reinterpret_cast<const float *>(norm.ptr));
    lm_.push_back(dense.at(c, "output.weight").dense());
    if (lm_.back().n != vpc_ || lm_.back().k != hidden_) throw std::runtime_error("deepseek41 head: output.weight must hold vocab / cards rows per card");
    K.out = static_cast<bf16 *>(dev(R * H * 2));
    K.logits = static_cast<float *>(dev(R * vpc_ * 4));
    K.tokens = static_cast<int32_t *>(dev(k::kPickMaxRows * 4));
    const size_t scratch = k::pick_scratch_bytes(vpc_);
    const bool leader = C == 8 && c % 4 == 0;
    K.scratch = dev(scratch + (leader ? R * sizeof(uint64_t) : 0));
    if (leader) K.wire.winning_keys = reinterpret_cast<uint64_t *>(static_cast<char *>(K.scratch) + scratch);
    K.wire.inbox = static_cast<uint32_t *>(fab.alloc_mailbox(static_cast<size_t>(c), 8192, !pipeline));
    K.wire.step = static_cast<int32_t *>(dev(4));
  }
  ids_host_ = static_cast<int32_t *>(fab.alloc_host(4096));
  static_assert(2 * kRows * (sizeof(int32_t) + sizeof(uint64_t)) <= 4096);
  if (C == 8) socket_keys_ = reinterpret_cast<uint64_t *>(ids_host_ + 2 * kRows);
  std::memset(ids_host_, 0, 4096);
  static_assert(k::kPickWireWords8 * 4 <= 8192, "the pick inbox holds all three hops' regions");
  const std::vector<uint32_t> empty(2048, k::kMailEmpty);
  for (int c = 0; c < C; ++c) {
    Card &K = cards_[static_cast<size_t>(c)];
    auto &q = fab.compute(static_cast<size_t>(c));
    // Rows past a step's live rows are read by the GEMMs (row_shape): zero them once, so they stay finite.
    q.memset(K.res, 0, res_bytes);
    q.memset(K.wire.error, 0, 64);
    q.fill(K.wire.error + k::kWireCapAt, k::kWireCapArmed, 1);  // the first timed-out pick's record (comm/wire.hpp)
    if (!project) {
      q.wait();
      continue;
    }
    q.memset(K.out, 0, R * H * 2);
    K.wire.peer_inbox = cards_[static_cast<size_t>(c ^ 1)].wire.inbox;
    if (C >= 4) K.wire.peer2_inbox = cards_[static_cast<size_t>(c ^ 2)].wire.inbox;  // the second hop
    q.memcpy(K.wire.inbox, empty.data(), 8192);
    q.memset(K.wire.step, 0, 4);
    q.wait();
  }
  if (project && hidden_ % 128 == 0 && !lm_.empty() && lm_[0].valid() &&
      (lm_[0].kind == k::DenseKind::i8 || lm_[0].kind == k::DenseKind::bf16) &&
      k::dense_auto_ksplit(vpc_, hidden_) == 1) {
    const int parts = k::head_select_parts(vpc_);
    const int part_tiles = (vpc_ / parts) / 16;
    const int part_supers = (part_tiles + 15) / 16;
    const int T = std::min(k::kHeadTilesMax, part_supers);
    if (T >= 1 && T * parts * 16 < vpc_ / 2) {
      HeadScreenState st;
      st.enabled = true;
      st.tiles_per_part = T;
      st.parts = parts;
      st.max_rows = lm_[0].kind == k::DenseKind::bf16 ? kRows : 16;
      st.cards.resize(static_cast<size_t>(C));
      const size_t code_bytes = k::dense_i2_bytes(vpc_, hidden_);
      const size_t scale_bytes = static_cast<size_t>(hidden_ / 128) * static_cast<size_t>(vpc_) * sizeof(float);
      const size_t sel_bytes = k::head_select_scratch_bytes(vpc_);
      const size_t tile_bytes = R * static_cast<size_t>(T * parts) * sizeof(int32_t);
      const size_t pick_bytes = R * static_cast<size_t>(vpc_) * sizeof(float);
      for (int c = 0; c < C; ++c) {
        auto &q = fab.compute(static_cast<size_t>(c));
        HeadScreenCard &sc = st.cards[static_cast<size_t>(c)];
        auto dev = [&](size_t bytes) { return fab.alloc(static_cast<size_t>(c), std::max<size_t>(bytes, 4096)); };
        sc.codes = dev(code_bytes);
        sc.scales = static_cast<float *>(dev(scale_bytes));
        sc.sel_scratch = dev(sel_bytes);
        sc.tiles = static_cast<int32_t *>(dev(tile_bytes));
        sc.pick_buf = static_cast<float *>(dev(pick_bytes));
        sc.lm2.w = sc.codes;
        sc.lm2.scale = sc.scales;
        sc.lm2.kind = k::DenseKind::i2;
        sc.lm2.n = vpc_;
        sc.lm2.k = hidden_;
        if (lm_[static_cast<size_t>(c)].kind == k::DenseKind::i8)
          pack_lm_i2_from_dense<k::DenseKind::i8>(q, lm_[static_cast<size_t>(c)], static_cast<uint8_t *>(sc.codes), sc.scales);
        else
          pack_lm_i2_from_dense<k::DenseKind::bf16>(q, lm_[static_cast<size_t>(c)], static_cast<uint8_t *>(sc.codes), sc.scales);
      }
      for (int c = 0; c < C; ++c) fab.compute(static_cast<size_t>(c)).wait();
      std::lock_guard<std::mutex> lk(g_head_screen_mu);
      g_head_screen.emplace(this, std::move(st));
    }
  }
}

Head::~Head() {
  for (size_t c = 0; c < cards_.size(); ++c) fab_.compute(c).wait();
  spark.reset();  // the draft graphs reference the target buffers below
  HeadScreenState st;
  {
    std::lock_guard<std::mutex> lk(g_head_screen_mu);
    if (auto it = g_head_screen.find(this); it != g_head_screen.end()) {
      st = std::move(it->second);
      g_head_screen.erase(it);
    }
  }
  for (HeadScreenCard &sc : st.cards)
    for (void *p : {sc.codes, (void *)sc.scales, sc.sel_scratch, (void *)sc.tiles, (void *)sc.pick_buf})
      if (p) fab_.release(p);
  for (Card &K : cards_)
    for (void *p : {(void *)K.res, (void *)K.out, (void *)K.logits, (void *)K.tokens, K.scratch, (void *)K.wire.inbox, (void *)K.wire.step, (void *)K.wire.error})
      if (p) fab_.release(p);
  if (ids_host_) fab_.release(ids_host_);
}

void Head::set_ids(const int32_t *ids, int rows) {
  if (rows < 1 || rows > kRows) throw std::invalid_argument("deepseek41 head: rows");
  std::memcpy(ids_host_, ids, static_cast<size_t>(rows) * 4);
}

void Head::embed(int rows) {
  for (size_t c = 0; c < cards_.size(); ++c)
    ev_[c].embed = k::embed_gather(fab_.compute(c), embed_[c], ids_host_, rows, hidden_, streams_, res(c));
}

void Head::embed_group(int c, const int32_t *ids, int rows, bf16 *res) {
  ev_[c].embed = k::embed_gather(fab_.compute(c), embed_[c], ids, rows, hidden_, streams_, res);
}

void Head::final_norm(int rows, const kernels::MhcShape &shape, const kernels::MhcMix *const *prev) {
  for (size_t c = 0; c < cards_.size(); ++c) ev_[c].norm = k::mhc_collapse(fab_.compute(c), shape, rows, res(c), prev[c], norm_[c], cards_[c].out);
}

std::vector<float> Head::embedding(int id) const {
  const bf16 *row = embed_.front() + static_cast<size_t>(id) * hidden_;
  return std::vector<float>(row, row + hidden_);
}

void Head::project_draft(const std::vector<std::vector<float>> &rows) {
  // Called after the engine consumed all target logits. Keep the host source
  // alive until all vocabulary shards have read it.
  std::vector<bf16> x;
  x.reserve(rows.size() * hidden_);
  for (const auto &r : rows)
    for (float v : r) x.emplace_back(v);
  try {
    for (size_t c = 0; c < cards_.size(); ++c) {
      auto &q = fab_.compute(c);
      q.memcpy(cards_[c].out, x.data(), x.size() * sizeof(bf16));
      k::dense_gemm(q, static_cast<int>(rows.size()), cards_[c].out, lm_[c], cards_[c].logits);
    }
    wait();
  } catch (...) {
    for (size_t c = 0; c < cards_.size(); ++c) fab_.compute(c).wait();
    throw;
  }
}

void Head::lm_pick(int rows) {
  const HeadScreenState *screen = nullptr;
  {
    std::lock_guard<std::mutex> lk(g_head_screen_mu);
    if (auto it = g_head_screen.find(this); it != g_head_screen.end() && it->second.enabled && rows <= it->second.max_rows)
      screen = &it->second;
  }
  if (screen) {
    const int T = screen->tiles_per_part;
    const int per_row = T * screen->parts;
    for (size_t c = 0; c < cards_.size(); ++c) {
      auto &q = fab_.compute(c);
      const HeadScreenCard &sc = screen->cards[c];
      k::dense_gemm(q, rows, cards_[c].out, sc.lm2, cards_[c].logits);
      k::head_select_tiles(q, cards_[c].logits, vpc_, rows, vpc_, T, sc.sel_scratch, sc.tiles);
      ev_[c].lm = k::dense_gemm_tiles(q, rows, cards_[c].out, lm_[c], cards_[c].logits, sc.tiles, per_row);
      q.fill(sc.pick_buf, -std::numeric_limits<float>::infinity(), static_cast<size_t>(rows) * vpc_);
      scatter_screened_tiles(q, rows, vpc_, sc.tiles, per_row, cards_[c].logits, sc.pick_buf);
    }
    for (size_t c = 0; c < cards_.size(); ++c)
      ev_[c].pick = k::greedy_pick(fab_.compute(c), screen->cards[c].pick_buf, vpc_, rows, vpc_, static_cast<int>(c) * vpc_,
                                   cards_[c].scratch, &cards_[c].wire, cards_[c].tokens, &ev_[c].chunks);
  } else {
    for (size_t c = 0; c < cards_.size(); ++c) ev_[c].lm = k::dense_gemm(fab_.compute(c), rows, cards_[c].out, lm_[c], cards_[c].logits);
    for (size_t c = 0; c < cards_.size(); ++c)
      ev_[c].pick = k::greedy_pick(fab_.compute(c), cards_[c].logits, vpc_, rows, vpc_, static_cast<int>(c) * vpc_, cards_[c].scratch, &cards_[c].wire,
                                   cards_[c].tokens, &ev_[c].chunks);
  }
  // Keep both ESIMD hops local. Copy the two TP4 winners inside the
  // recorded queues and compare them after the existing wire barrier.
  if (socket_keys_) {
    for (int s = 0; s < 2; ++s)
      fab_.compute(4 * s).memcpy(socket_keys_ + s * kRows, cards_[4 * s].wire.winning_keys, rows * sizeof(uint64_t));
    return;
  }
  // Put the result in a separate range of the pinned ID page. This copy
  // runs inside replay and completes with the wire check.
  fab_.compute(0).memcpy(ids_host_ + kRows, cards_[0].tokens, static_cast<size_t>(rows) * sizeof(int32_t));
}

void Head::wait() {
  for (size_t c = 0; c < cards_.size(); ++c) fab_.compute(c).wait_and_throw();
}

std::vector<int32_t> Head::tokens(int card, int rows) {
  if (socket_keys_) {
    std::vector<int32_t> result(rows);
    for (int r = 0; r < rows; ++r) {
      const auto key = std::max(socket_keys_[r], socket_keys_[kRows + r]);
      result[r] = static_cast<int32_t>(0xfffffffeu - static_cast<uint32_t>(key));
    }
    return result;
  }
  if (card == 0) return {ids_host_ + kRows, ids_host_ + kRows + rows};
  std::vector<int32_t> t(static_cast<size_t>(rows));
  fab_.compute(static_cast<size_t>(card)).memcpy(t.data(), cards_[static_cast<size_t>(card)].tokens, t.size() * 4).wait();
  return t;
}

uint32_t Head::wire_error(int c, uint32_t *capture) {
  uint32_t w[16] = {};
  fab_.compute(static_cast<size_t>(c)).memcpy(w, cards_[static_cast<size_t>(c)].wire.error, sizeof w).wait();
  if (capture) std::memcpy(capture, w + k::kWireCapAt, k::kWireCapWords * 4);
  return w[0];
}

}  // namespace xenithium::arch::deepseek41
