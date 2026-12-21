#include "head.hpp"
#include "engram_table.hpp"
#include "xenithium/util/env.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>

#include <sycl/ext/intel/esimd.hpp>

#include "../../kernels/comm/mailbox_esimd.hpp"
#include "xenithium/kernels/comm/wire.hpp"  // kWireCapAt
#include "xenithium/kernels/pack.hpp"       // bf16_round_floats

namespace xenithium::arch::deepseek41 {

namespace k = xenithium::kernels;
namespace esimd = sycl::ext::intel::esimd;

namespace {

template <k::DenseKind KIND>
class DsHeadPackI2K;
template <bool WIRE>
class DsHeadScreenPickK;

inline uint16_t f32_to_bf16_u16_host(float f) {
  uint32_t u = 0;
  std::memcpy(&u, &f, 4);
  if ((u & 0x7fffffffu) > 0x7f800000u) return static_cast<uint16_t>((u >> 16) | 0x0040u);
  u += 0x7fffu + ((u >> 16) & 1u);
  return static_cast<uint16_t>(u >> 16);
}

inline uint32_t ordered_bf16_host(float v) {
  uint32_t b = f32_to_bf16_u16_host(v);
  if ((b & 0x7fffu) > 0x7f80u) return 0u;
  if (b == 0x8000u) b = 0u;
  return (b & 0x8000u) ? ((~b) & 0xffffu) : (b | 0x8000u);
}

// Vectorized order-preserving 16-bit bf16 key matching kernels/head/head_esimd.hpp bit-for-bit:
// -0 -> +0, NaN -> 0 (lowest), finite/inf mapped monotonically to [1, 65535].
template <int N>
inline esimd::simd<uint32_t, N> ordered_bf16_v(esimd::simd<float, N> v) SYCL_ESIMD_FUNCTION {
  esimd::simd<Head::bf16, N> h = v;
  esimd::simd<uint32_t, N> b = h.template bit_cast_view<uint16_t>().read();
  b.merge(esimd::simd<uint32_t, N>(0u), b == 0x8000u);
  esimd::simd<uint32_t, N> o = b | 0x8000u;
  o.merge((~b) & 0xffffu, (b & 0x8000u) != 0u);
  o.merge(esimd::simd<uint32_t, N>(0u), (b & 0x7fffu) > 0x7f80u);
  return o;
}

// Single-launch 0-spill 128-GRF ESIMD fused screened candidate gather + exact greedy pick + PickWire hops.
// Reads ONLY the per_row exact rescored tiles (e.g. 32 tiles = 512 logits/row instead of 62,080), packs their exact
// fp32 values into vals_out for tiny pinned D2H carry, and runs exact bf16-rounded argmax with lowest-global-col tie-break.
// Uses 64 ESIMD threads (2x 32-thread row halves) so rows 1..64 gather 2x faster and execute PickWire hops in a single pass.
// Peak register budget: ~16 GRFs at 128 GRF (0 spills); SLM: 16 KB (2 * 64 rows * 32 tile-lanes * 4 B).
template <bool WIRE>
sycl::event screen_pick_esimd(sycl::queue &q, const float *logits, int vpc, int rows, const int32_t *tiles, int per_row,
                              int col_base, float *vals_out, k::PickWire w, int32_t *tokens) {
  constexpr int kWg = 64;
  constexpr int kTileThreads = 32;
  static_assert(kWg == Head::kRows && kWg == 2 * kTileThreads);
  constexpr uint32_t kRowBytes = static_cast<uint32_t>(kTileThreads) * sizeof(uint32_t);
  constexpr uint32_t kLoBase = static_cast<uint32_t>(Head::kRows) * kRowBytes;
  return q.parallel_for<DsHeadScreenPickK<WIRE>>(
      sycl::nd_range<1>(kWg, kWg), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
        esimd::slm_init<2 * Head::kRows * kTileThreads * sizeof(uint32_t)>();
        const int lid = static_cast<int>(it.get_local_id(0));
        const int half = lid >> 5;
        const int lane = lid & (kTileThreads - 1);
        const uint32_t loff = static_cast<uint32_t>(lane) * sizeof(uint32_t);
        const esimd::simd<uint32_t, 16> lane16(0u, 1u);
        for (int r = half; r < rows; r += 2) {
          uint32_t best_o = 0u;
          uint32_t best_idx = 0xffffffffu;
          const float *row_lg = logits + static_cast<size_t>(r) * vpc;
          const int32_t *row_ti = tiles + static_cast<size_t>(r) * per_row;
          float *row_vo = vals_out + static_cast<size_t>(r) * static_cast<size_t>(per_row) * 16u;
          for (int ti = lane; ti < per_row; ti += kTileThreads) {
            const int col0 = row_ti[ti] * 16;
            const esimd::simd<float, 16> v = esimd::block_load<float, 16>(row_lg + col0);
            esimd::block_store<float, 16>(row_vo + ti * 16, v);
            const esimd::simd<uint32_t, 16> o = ordered_bf16_v<16>(v);
            const uint32_t mo = esimd::hmax<uint32_t>(o);
            esimd::simd<uint32_t, 16> cand_col(0xffffffffu);
            cand_col.merge(lane16 + (static_cast<uint32_t>(col_base) + static_cast<uint32_t>(col0)), o == mo);
            const uint32_t win_col = esimd::hmin<uint32_t>(cand_col);
            if (best_idx == 0xffffffffu || mo > best_o || (mo == best_o && win_col < best_idx)) {
              best_o = mo;
              best_idx = win_col;
            }
          }
          const uint64_t key = (best_idx == 0xffffffffu)
                                   ? 0ull
                                   : ((static_cast<uint64_t>(best_o) << 32) | static_cast<uint64_t>(0xfffffffeu - best_idx));
          const uint32_t roff = static_cast<uint32_t>(r) * kRowBytes + loff;
          esimd::slm_scatter<uint32_t, 1>(esimd::simd<uint32_t, 1>(roff),
                                          esimd::simd<uint32_t, 1>(static_cast<uint32_t>(key >> 32)));
          esimd::slm_scatter<uint32_t, 1>(esimd::simd<uint32_t, 1>(kLoBase + roff),
                                          esimd::simd<uint32_t, 1>(static_cast<uint32_t>(key)));
        }
        esimd::barrier();
        int parity = 0;
        if constexpr (WIRE) parity = w.step[0] & 1;
        if (lid < rows) {
          const int r = lid;
          const uint32_t rbase = static_cast<uint32_t>(r) * kRowBytes;
          const esimd::simd<uint32_t, kTileThreads> hi = esimd::slm_block_load<uint32_t, kTileThreads>(rbase);
          esimd::simd<uint32_t, kTileThreads> lo = esimd::slm_block_load<uint32_t, kTileThreads>(kLoBase + rbase);
          const uint32_t mh = esimd::hmax<uint32_t>(hi);
          lo.merge(esimd::simd<uint32_t, kTileThreads>(0u), hi != mh);
          const uint32_t ml = esimd::hmax<uint32_t>(lo);
          uint64_t best = (static_cast<uint64_t>(mh) << 32) | static_cast<uint64_t>(ml);
          if constexpr (WIRE) {
            constexpr auto uc = esimd::properties{esimd::cache_hint_L1<esimd::cache_hint::uncached>,
                                                  esimd::cache_hint_L2<esimd::cache_hint::uncached>, esimd::alignment<8>};
            auto hop = [&](uint32_t *peer, size_t region) SYCL_ESIMD_FUNCTION {
              const size_t slot = region + (static_cast<size_t>(parity) * k::kPickMaxRows + r) * 2;
              esimd::simd<uint32_t, 2> mine;
              mine[0] = static_cast<uint32_t>(best >> 32);
              mine[1] = static_cast<uint32_t>(best);
              esimd::block_store<uint32_t, 2>(peer + slot, mine, uc);
              esimd::fence<esimd::memory_kind::global, esimd::fence_flush_op::none, esimd::fence_scope::system>();
              esimd::simd<uint32_t, 2> got = esimd::block_load<uint32_t, 2>(w.inbox + slot, uc);
              bool ok = got[0] != k::kMailEmpty && got[1] != k::kMailEmpty;
              if (!ok) {
                const uint64_t t0 = esimd::rdtsc();
                while (!ok) {
                  esimd::fence<esimd::memory_kind::global, esimd::fence_flush_op::none, esimd::fence_scope::system>();
                  got = esimd::block_load<uint32_t, 2>(w.inbox + slot, uc);
                  ok = got[0] != k::kMailEmpty && got[1] != k::kMailEmpty;
                  if (!ok && esimd::rdtsc() - t0 > w.wait_cycles) break;
                }
              }
              if (ok) {
                const uint64_t other = (static_cast<uint64_t>(static_cast<uint32_t>(got[0])) << 32) | static_cast<uint32_t>(got[1]);
                best = other > best ? other : best;
                esimd::block_store<uint32_t, 2>(w.inbox + slot, esimd::simd<uint32_t, 2>(k::kMailEmpty), uc);
              } else {
                k::mail::mail_capture(w.error, w.inbox + slot, 2, got[0], got[1]);
                w.error[0] = 1u;
              }
            };
            hop(w.peer_inbox, 0);
            if (w.peer2_inbox) hop(w.peer2_inbox, k::kPickWireWords);
            if (w.peer3_inbox) hop(w.peer3_inbox, 2 * k::kPickWireWords);
            if (w.winning_keys) w.winning_keys[r] = best;
          }
          tokens[r] = static_cast<int32_t>(0xfffffffeu - static_cast<uint32_t>(best));
        }
        if constexpr (WIRE) {
          esimd::barrier();
          if (lid == 0) w.step[0] = w.step[0] + 1;
        }
      });
}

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

}  // namespace

Head::Head(Fabric &fab, const load::DenseStore &dense, const Config &cfg, bool drafter)
    : fab_(fab), hidden_(cfg.hidden), streams_(cfg.hc), vocab_(cfg.vocab), stage1_host_embed_(!cfg.owns(0) && drafter) {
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
  if (stage1_host_embed_) {
    embed_stage_host_ = static_cast<bf16 *>(fab.alloc_host(R * H * sizeof(bf16)));
    std::memset(embed_stage_host_, 0, R * H * sizeof(bf16));
  }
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
  if (project) {
    cand_.parts = k::head_select_parts(vpc_);
    const int part_tiles = (vpc_ / cand_.parts) / 16;
    const int part_supers = (part_tiles + 15) / 16;
    cand_.max_t = std::min(k::kHeadTilesMax, part_supers);
    cand_.max_per_row = k::kHeadTilesMax * cand_.parts;
    cand_.cards.resize(static_cast<size_t>(C));
    const size_t sel_bytes = k::head_select_scratch_bytes(vpc_);
    const size_t tile_bytes = R * static_cast<size_t>(cand_.max_per_row) * sizeof(int32_t);
    const size_t val_bytes = R * static_cast<size_t>(cand_.max_per_row) * 16u * sizeof(float);
    for (int c = 0; c < C; ++c) {
      CandCard &cc = cand_.cards[static_cast<size_t>(c)];
      auto dev = [&](size_t bytes) { return fab.alloc(static_cast<size_t>(c), std::max<size_t>(bytes, 4096)); };
      cc.sel_scratch = dev(sel_bytes);
      for (int ln = 0; ln < kLanes; ++ln) {
        cc.tiles[static_cast<size_t>(ln)] = static_cast<int32_t *>(dev(tile_bytes));
        cc.vals[static_cast<size_t>(ln)] = static_cast<float *>(dev(val_bytes));
      }
    }
    const size_t host_t_bytes = static_cast<size_t>(kLanes) * static_cast<size_t>(C) * tile_bytes;
    const size_t host_v_bytes = static_cast<size_t>(kLanes) * static_cast<size_t>(C) * val_bytes;
    cand_.host_tiles = static_cast<int32_t *>(fab.alloc_host(std::max<size_t>(host_t_bytes, 4096)));
    cand_.host_vals = static_cast<float *>(fab.alloc_host(std::max<size_t>(host_v_bytes, 4096)));
    std::memset(cand_.host_tiles, 0, host_t_bytes);
    std::memset(cand_.host_vals, 0, host_v_bytes);
  }
  bool want_screen = true;
  if (const auto lm_env = util::env_text("XEN_LM_HEAD"); lm_env && !lm_env->empty()) {
    if (*lm_env == "int8" || *lm_env == "bf16" || *lm_env == "full") want_screen = false;
  }
  if (project && want_screen && hidden_ % 128 == 0 && !lm_.empty() && lm_[0].valid() &&
      (lm_[0].kind == k::DenseKind::i8 || lm_[0].kind == k::DenseKind::bf16) &&
      k::dense_auto_ksplit(vpc_, hidden_) == 1) {
    const int parts = cand_.parts;
    const int part_tiles = (vpc_ / parts) / 16;
    const int part_supers = (part_tiles + 15) / 16;
    const int max_t = std::min(k::kHeadTilesMax, part_supers);
    int T = max_t;
    if (const auto t_env = util::env_int("XEN_LM_HEAD_TILES"))
      T = static_cast<int>(std::clamp<long long>(*t_env, 1, max_t));
    if (T >= 1 && T * parts * 16 < vpc_ / 2) {
      screen_.enabled = true;
      screen_.tiles_per_part = T;
      screen_.parts = parts;
      // Lift screened 2-bit + exact rescored-tile LM head to R <= 64 for both INT8 and BF16,
      // eliminating the 33 MB full-vocab D2H logits copy on R=17..64 wide trees and B=16 batches.
      screen_.max_rows = kRows;
      screen_.cards.resize(static_cast<size_t>(C));
      const size_t code_bytes = k::dense_i2_bytes(vpc_, hidden_);
      const size_t scale_bytes = static_cast<size_t>(hidden_ / 128) * static_cast<size_t>(vpc_) * sizeof(float);
      for (int c = 0; c < C; ++c) {
        auto &q = fab.compute(static_cast<size_t>(c));
        ScreenCard &sc = screen_.cards[static_cast<size_t>(c)];
        auto dev = [&](size_t bytes) { return fab.alloc(static_cast<size_t>(c), std::max<size_t>(bytes, 4096)); };
        sc.codes = dev(code_bytes);
        sc.scales = static_cast<float *>(dev(scale_bytes));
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
    }
  }
}

Head::~Head() {
  for (size_t c = 0; c < cards_.size(); ++c) fab_.compute(c).wait();
  spark.reset();  // the draft graphs reference the target buffers below
  for (ScreenCard &sc : screen_.cards)
    for (void *p : {sc.codes, static_cast<void *>(sc.scales)})
      if (p) fab_.release(p);
  for (CandCard &cc : cand_.cards) {
    if (cc.sel_scratch) fab_.release(cc.sel_scratch);
    for (int ln = 0; ln < kLanes; ++ln) {
      if (cc.tiles[static_cast<size_t>(ln)]) fab_.release(cc.tiles[static_cast<size_t>(ln)]);
      if (cc.vals[static_cast<size_t>(ln)]) fab_.release(cc.vals[static_cast<size_t>(ln)]);
    }
  }
  if (cand_.host_tiles) fab_.release(cand_.host_tiles);
  if (cand_.host_vals) fab_.release(cand_.host_vals);
  if (full_host_) fab_.release(full_host_);
  for (Card &K : cards_)
    for (void *p : {(void *)K.res, (void *)K.out, (void *)K.logits, (void *)K.tokens, K.scratch, (void *)K.wire.inbox, (void *)K.wire.step, (void *)K.wire.error})
      if (p) fab_.release(p);
  if (embed_stage_host_) fab_.release(embed_stage_host_);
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

void Head::gather_stage1_embed(const int32_t *ids, int rows) const {
  if (!stage1_host_embed_ || !embed_stage_host_ || embed_.empty())
    throw std::logic_error("deepseek41 head: Stage 1 host embedding staging is not active");
  if (rows < 1 || rows > kRows)
    throw std::invalid_argument("deepseek41 head: Stage 1 embed gather rows out of range");
  static_assert(sizeof(bf16) == sizeof(uint16_t));
  gather_stage1_embed_rows(reinterpret_cast<const uint16_t *>(embed_.front()), vocab_, hidden_, ids, rows,
                           reinterpret_cast<uint16_t *>(embed_stage_host_));
}

void Head::project_draft(const std::vector<std::vector<float>> &rows) {
  // Called after the engine consumed all target logits. Keep the host source
  // alive until all vocabulary shards have read it.
  reset_lanes();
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

int32_t *Head::cand_host_tiles(int ln, size_t c) const {
  const size_t stride = static_cast<size_t>(kRows) * static_cast<size_t>(cand_.max_per_row);
  return cand_.host_tiles + (static_cast<size_t>(ln & 1) * cards_.size() + c) * stride;
}

float *Head::cand_host_vals(int ln, size_t c) const {
  const size_t stride = static_cast<size_t>(kRows) * static_cast<size_t>(cand_.max_per_row) * 16u;
  return cand_.host_vals + (static_cast<size_t>(ln & 1) * cards_.size() + c) * stride;
}

bool Head::will_screen(int rows, bool exact_full) const {
  if (exact_full || !screen_.enabled || rows < 1 || rows > screen_.max_rows) return false;
  if (exact_flag_ && *exact_flag_) return false;
  return true;
}

// A negative first tile marks a device-only lane. Keep the full screened
// row stride even if the host requests a smaller top-k or fewer rows.
static void copy_screened(Fabric &fab, const auto &cand, int ln, int32_t *tiles, float *vals, bool on_demand) {
  if (on_demand && tiles[0] >= 0) return;
  const size_t stride = static_cast<size_t>(Head::kRows) * cand.max_per_row;
  const size_t count = static_cast<size_t>(cand.lane_rows[ln]) * cand.lane_tiles[ln];
  for (size_t c = 0; c < cand.cards.size(); ++c) {
    auto &q = fab.compute(c);
    q.memcpy(tiles + c * stride, cand.cards[c].tiles[ln], count * sizeof(int32_t));
    q.memcpy(vals + c * stride * 16, cand.cards[c].vals[ln], count * 16 * sizeof(float));
  }
  if (on_demand) fab.wait_compute();
}

void Head::note_lane_step(int ln, int rows, bool screened, int tiles_per_row) {
  const size_t idx = static_cast<size_t>(ln & 1);
  cand_.lane_screened[idx] = screened;
  cand_.lane_rows[idx] = screened ? rows : 0;
  cand_.lane_tiles[idx] = screened ? tiles_per_row : 0;
  if (screened && !copy_head_candidates) cand_host_tiles(ln, 0)[0] = -1;
}

void Head::reset_lanes() {
  cand_.lane_screened.fill(false);
  cand_.lane_rows.fill(0);
  cand_.lane_tiles.fill(0);
}

void Head::lm_pick(int rows, bool exact_full) {
  if (rows < 1 || rows > kRows) throw std::invalid_argument("deepseek41 head: lm_pick rows");
  const int ln = lane & 1;
  if (will_screen(rows, exact_full)) {
    const int T = screen_.tiles_per_part;
    const int per_row = T * screen_.parts;
    for (size_t c = 0; c < cards_.size(); ++c) {
      auto &q = fab_.compute(c);
      const ScreenCard &sc = screen_.cards[c];
      const CandCard &cc = cand_.cards[c];
      k::dense_gemm(q, rows, cards_[c].out, sc.lm2, cards_[c].logits);
      ev_[c].chunks = k::head_select_tiles(q, cards_[c].logits, vpc_, rows, vpc_, T, cc.sel_scratch, cc.tiles[static_cast<size_t>(ln)]);
      ev_[c].lm = k::dense_gemm_tiles(q, rows, cards_[c].out, lm_[c], cards_[c].logits, cc.tiles[static_cast<size_t>(ln)], per_row);
    }
    for (size_t c = 0; c < cards_.size(); ++c) {
      const CandCard &cc = cand_.cards[c];
      ev_[c].pick = screen_pick_esimd<true>(fab_.compute(c), cards_[c].logits, vpc_, rows, cc.tiles[static_cast<size_t>(ln)], per_row,
                                            static_cast<int>(c) * vpc_, cc.vals[static_cast<size_t>(ln)], cards_[c].wire, cards_[c].tokens);
    }
    note_lane_step(ln, rows, true, per_row);
    if (copy_head_candidates)
      copy_screened(fab_, cand_, ln, cand_host_tiles(ln, 0), cand_host_vals(ln, 0), false);
  } else {
    for (size_t c = 0; c < cards_.size(); ++c) ev_[c].lm = k::dense_gemm(fab_.compute(c), rows, cards_[c].out, lm_[c], cards_[c].logits);
    for (size_t c = 0; c < cards_.size(); ++c)
      ev_[c].pick = k::greedy_pick(fab_.compute(c), cards_[c].logits, vpc_, rows, vpc_, static_cast<int>(c) * vpc_, cards_[c].scratch, &cards_[c].wire,
                                   cards_[c].tokens, &ev_[c].chunks);
    note_lane_step(ln, rows, false, 0);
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

void Head::read_dev_parallel(int dst_r0, int n_rows, const float *const *dev_ptrs, std::vector<float> &out) {
  const size_t C = cards_.size(), V = static_cast<size_t>(vpc_);
  if (!full_host_) full_host_ = static_cast<float *>(fab_.alloc_host(C * static_cast<size_t>(kRows) * V * sizeof(float)));
  for (size_t c = 0; c < C; ++c)
    fab_.compute(c).memcpy(full_host_ + c * static_cast<size_t>(kRows) * V, dev_ptrs[c], static_cast<size_t>(n_rows) * V * sizeof(float));
  fab_.wait_compute();
  for (int r = 0; r < n_rows; ++r)
    for (size_t c = 0; c < C; ++c)
      std::memcpy(out.data() + (static_cast<size_t>(dst_r0 + r) * C + c) * V,
                  full_host_ + (c * static_cast<size_t>(kRows) + static_cast<size_t>(r)) * V, V * sizeof(float));
}

void Head::read_logits(int rows, int prefix_rows, const float *const *prefix_dev, std::vector<float> &out) {
  if (rows < 0 || prefix_rows < 0 || prefix_rows > rows) throw std::invalid_argument("deepseek41 head read_logits: bad row range");
  const int suffix_rows = rows - prefix_rows;
  if (prefix_rows > kRows || suffix_rows > kRows) throw std::invalid_argument("deepseek41 head read_logits: rows exceed lane buffer");
  const size_t C = cards_.size(), V = static_cast<size_t>(vpc_), Vtot = C * V;
  out.resize(static_cast<size_t>(rows) * Vtot);
  if (rows == 0) return;
  auto scatter_lane = [&](int ln, int dst_r0, int n_rows) {
    copy_screened(fab_, cand_, ln, cand_host_tiles(ln, 0), cand_host_vals(ln, 0), true);
    const int per_row = cand_.lane_tiles[static_cast<size_t>(ln & 1)];
    std::fill_n(out.data() + static_cast<size_t>(dst_r0) * Vtot, static_cast<size_t>(n_rows) * Vtot,
                -std::numeric_limits<float>::infinity());
    for (size_t c = 0; c < C; ++c) {
      const int32_t *ht = cand_host_tiles(ln, c);
      const float *hv = cand_host_vals(ln, c);
      for (int r = 0; r < n_rows; ++r) {
        float *dst = out.data() + (static_cast<size_t>(dst_r0 + r) * C + c) * V;
        const int32_t *rt = ht + static_cast<size_t>(r) * static_cast<size_t>(per_row);
        const float *rv = hv + static_cast<size_t>(r) * static_cast<size_t>(per_row) * 16u;
        for (int ti = 0; ti < per_row; ++ti)
          std::memcpy(dst + static_cast<size_t>(rt[ti]) * 16u, rv + static_cast<size_t>(ti) * 16u, 16u * sizeof(float));
      }
    }
  };
  if (prefix_rows > 0) {
    if (cand_.lane_screened[0] && cand_.lane_rows[0] >= prefix_rows && cand_.lane_tiles[0] > 0) {
      scatter_lane(0, 0, prefix_rows);
    } else {
      if (!prefix_dev) throw std::invalid_argument("deepseek41 head read_logits: missing prefix device pointers");
      read_dev_parallel(0, prefix_rows, prefix_dev, out);
    }
  }
  if (suffix_rows > 0) {
    const int suf_ln = lane & 1;
    if (cand_.lane_screened[static_cast<size_t>(suf_ln)] && cand_.lane_rows[static_cast<size_t>(suf_ln)] >= suffix_rows &&
        cand_.lane_tiles[static_cast<size_t>(suf_ln)] > 0) {
      scatter_lane(suf_ln, prefix_rows, suffix_rows);
    } else {
      std::array<const float *, 8> dev_ptrs{};
      for (size_t c = 0; c < C; ++c) dev_ptrs[c] = cards_[c].logits;
      read_dev_parallel(prefix_rows, suffix_rows, dev_ptrs.data(), out);
    }
  }
}

int Head::cand_tiles_into(int ln, int rows, int T, const float *const *dev_logits, int dst_r0,
                          std::vector<int32_t> &ids, std::vector<float> &vals) {
  if (rows < 1 || rows > kRows || T < 1 || T > k::kHeadTilesMax) throw std::invalid_argument("deepseek41 head cand_tiles: shape");
  const size_t C = cards_.size();
  const int P = cand_.parts, PT = P * T;
  const int n = static_cast<int>(C) * PT * 16;
  const int use_ln = ln & 1;
  const bool fast_pinned = cand_.lane_screened[static_cast<size_t>(use_ln)] &&
                           cand_.lane_rows[static_cast<size_t>(use_ln)] >= rows &&
                           cand_.lane_tiles[static_cast<size_t>(use_ln)] >= PT &&
                           screen_.enabled && T <= screen_.tiles_per_part;
  if (fast_pinned) {
    copy_screened(fab_, cand_, use_ln, cand_host_tiles(use_ln, 0), cand_host_vals(use_ln, 0), true);
    const int src_T = screen_.tiles_per_part;
    const int src_PT = P * src_T;
    for (size_t c = 0; c < C; ++c) {
      const int32_t *ht = cand_host_tiles(use_ln, c);
      const float *hv = cand_host_vals(use_ln, c);
      for (int r = 0; r < rows; ++r) {
        const size_t o = static_cast<size_t>(dst_r0 + r) * static_cast<size_t>(n) + c * static_cast<size_t>(PT) * 16u;
        const int32_t *rt = ht + static_cast<size_t>(r) * static_cast<size_t>(src_PT);
        const float *rv = hv + static_cast<size_t>(r) * static_cast<size_t>(src_PT) * 16u;
        if (T == src_T) {
          k::bf16_round_floats(rv, vals.data() + o, static_cast<size_t>(PT) * 16u);
          for (int i = 0; i < PT; ++i) {
            const int32_t base = static_cast<int32_t>(c) * vpc_ + rt[i] * 16;
            for (int j = 0; j < 16; ++j) ids[o + static_cast<size_t>(i) * 16u + static_cast<size_t>(j)] = base + j;
          }
        } else {
          struct Entry {
            uint32_t key;
            int32_t tile;
            int idx;
          };
          std::array<Entry, k::kHeadTilesMax> buf{};
          for (int p = 0; p < P; ++p) {
            for (int i = 0; i < src_T; ++i) {
              const int idx = p * src_T + i;
              uint32_t mx = 0u;
              const float *tv = rv + static_cast<size_t>(idx) * 16u;
              for (int j = 0; j < 16; ++j) mx = std::max(mx, ordered_bf16_host(tv[j]));
              buf[static_cast<size_t>(i)] = {mx, rt[idx], idx};
            }
            auto by_key = [](const Entry &a, const Entry &b) {
              return a.key != b.key ? a.key > b.key : a.tile < b.tile;
            };
            std::nth_element(buf.begin(), buf.begin() + T, buf.begin() + src_T, by_key);
            std::sort(buf.begin(), buf.begin() + T, [](const Entry &a, const Entry &b) { return a.tile < b.tile; });
            for (int i = 0; i < T; ++i) {
              const size_t dst_off = o + static_cast<size_t>(p * T + i) * 16u;
              k::bf16_round_floats(rv + static_cast<size_t>(buf[static_cast<size_t>(i)].idx) * 16u, vals.data() + dst_off, 16u);
              const int32_t base = static_cast<int32_t>(c) * vpc_ + buf[static_cast<size_t>(i)].tile * 16;
              for (int j = 0; j < 16; ++j) ids[dst_off + static_cast<size_t>(j)] = base + j;
            }
          }
        }
      }
    }
    return n;
  }
  const size_t tile_bytes = static_cast<size_t>(rows) * static_cast<size_t>(PT) * sizeof(int32_t);
  const size_t val_bytes = static_cast<size_t>(rows) * static_cast<size_t>(PT) * 16u * sizeof(float);
  for (size_t c = 0; c < C; ++c) {
    auto &q = fab_.compute(c);
    const CandCard &cc = cand_.cards[c];
    const float *src = dev_logits ? dev_logits[c] : cards_[c].logits;
    k::head_cand_tiles(q, src, vpc_, rows, vpc_, T, cc.sel_scratch, cc.tiles[static_cast<size_t>(use_ln)], cc.vals[static_cast<size_t>(use_ln)]);
    q.memcpy(cand_host_tiles(use_ln, c), cc.tiles[static_cast<size_t>(use_ln)], tile_bytes);
    q.memcpy(cand_host_vals(use_ln, c), cc.vals[static_cast<size_t>(use_ln)], val_bytes);
  }
  fab_.wait_compute();
  for (size_t c = 0; c < C; ++c) {
    const int32_t *ht = cand_host_tiles(use_ln, c);
    const float *hv = cand_host_vals(use_ln, c);
    for (int r = 0; r < rows; ++r) {
      const size_t o = static_cast<size_t>(dst_r0 + r) * static_cast<size_t>(n) + c * static_cast<size_t>(PT) * 16u;
      k::bf16_round_floats(hv + static_cast<size_t>(r) * static_cast<size_t>(PT) * 16u, vals.data() + o, static_cast<size_t>(PT) * 16u);
      for (int i = 0; i < PT; ++i) {
        const int32_t base = static_cast<int32_t>(c) * vpc_ + ht[static_cast<size_t>(r) * static_cast<size_t>(PT) + static_cast<size_t>(i)] * 16;
        for (int j = 0; j < 16; ++j) ids[o + static_cast<size_t>(i) * 16u + static_cast<size_t>(j)] = base + j;
      }
    }
  }
  return n;
}

int Head::cand_tiles(int rows, int T, std::vector<int32_t> &ids, std::vector<float> &vals,
                     const float *const *dev_logits, int ln) {
  if (rows < 1 || rows > kRows || T < 1 || T > k::kHeadTilesMax) throw std::invalid_argument("deepseek41 head cand_tiles: shape");
  const int n = static_cast<int>(cards_.size()) * cand_.parts * T * 16;
  ids.resize(static_cast<size_t>(rows) * static_cast<size_t>(n));
  vals.resize(ids.size());
  return cand_tiles_into(ln >= 0 ? ln : lane, rows, T, dev_logits, 0, ids, vals);
}

int Head::cand_tiles_pp2(int rows, int prefix_rows, const float *const *prefix_dev, int T,
                         std::vector<int32_t> &ids, std::vector<float> &vals) {
  if (rows < 1 || prefix_rows < 0 || prefix_rows > rows || T < 1 || T > k::kHeadTilesMax)
    throw std::invalid_argument("deepseek41 head cand_tiles_pp2: shape");
  const int suffix_rows = rows - prefix_rows;
  if (prefix_rows > kRows || suffix_rows > kRows) throw std::invalid_argument("deepseek41 head cand_tiles_pp2: rows exceed lane buffer");
  const int n = static_cast<int>(cards_.size()) * cand_.parts * T * 16;
  ids.resize(static_cast<size_t>(rows) * static_cast<size_t>(n));
  vals.resize(ids.size());
  if (prefix_rows > 0) cand_tiles_into(0, prefix_rows, T, prefix_dev, 0, ids, vals);
  if (suffix_rows > 0) cand_tiles_into(lane, suffix_rows, T, nullptr, prefix_rows, ids, vals);
  return n;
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
