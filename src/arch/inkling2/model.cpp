// The Inkling 2 Mini target model on one card: weights from the pack, per-visit state, the 48-visit step.
//
// DeviceModel::forward is the device twin of kernels::RefModel::forward_row (kernels/moe/inkling2_ref.cpp): the same
// order of operations, on T rows at a time. A difference between the two backends is located with
// `blueshift-inkling2-quality --compare-host`.
//
// Decode and verify replay the in-order queue's graph for that row count and output layout.
#include "xenithium/arch/inkling2/model.hpp"

#include <algorithm>
#include <array>
#include <condition_variable>
#include <functional>
#include <mutex>
#include <cstdio>
#include <cstring>
#include <map>
#include <memory>
#include <optional>
#include <tuple>
#include <utility>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include <sycl/ext/intel/esimd.hpp>
#include <sycl/sycl.hpp>

#include "weights.hpp"
#include "xenithium/kernels/inkling2_trace.hpp"
#include "xenithium/arch/inkling2/walk.hpp"
#include "xenithium/kernels/attention/inkling2.hpp"
#include "xenithium/kernels/comm/wait_bound.hpp"
#include "xenithium/kernels/gemm/block_scaled.hpp"
#include "xenithium/kernels/head/inkling2.hpp"
#include "xenithium/kernels/moe/inkling2.hpp"
#include "xenithium/kernels/residual/inkling2.hpp"
#include "xenithium/kernels/tile/inkling2.hpp"
#include "xenithium/rt/device.hpp"
#include "xenithium/rt/fabric.hpp"

namespace xenithium::arch::inkling2 {
namespace {

namespace sx = sycl::ext::oneapi::experimental;
namespace esimd = sycl::ext::intel::esimd;

using kernels::RefDims;
using kernels::RefLayerWeights;

void check_call(const Model &m, int T, int64_t pos, int n_out) {
  if (T < 1 || T > m.max_rows()) throw std::runtime_error("inkling2: forward takes 1 .. " + std::to_string(m.max_rows()) + " rows, not " + std::to_string(T));
  if (n_out < 0 || n_out > T) throw std::runtime_error("inkling2: forward gives at most T rows of logits");
  if (pos < 0 || pos + T > m.context())
    throw std::runtime_error("inkling2: positions " + std::to_string(pos) + " .. " + std::to_string(pos + T - 1) + " are outside the context of " +
                             std::to_string(m.context()));
}

// ---- the host reference backend --------------------------------------------------------------------------------------
class HostModel final : public Model {
 public:
  HostModel(const std::string &path, const ModelOptions &opt) : opt_(opt), pack_(model::BasaltFile::open(path)) {
    kernels::i2_set_threads(opt.host_threads);
    w_ = bind_weights(pack_, opt.host_threads);
    w_->dims.ring_margin = std::max(w_->dims.ring_margin, opt.max_rows);
    ref_ = std::make_unique<kernels::RefModel>(w_->dims, w_->ref);
  }
  int vocab() const override { return w_->dims.vocab; }
  int32_t eos() const override { return static_cast<int32_t>(pack_.eos()); }
  int32_t pad() const override { return static_cast<int32_t>(pack_.pad()); }
  int context() const override { return opt_.context; }
  int max_rows() const override { return opt_.max_rows; }
  const model::BasaltFile &pack() const override { return pack_; }
  void reset() override { ref_->reset(); }
  void forward(const int32_t *ids, int T, int64_t pos, float *logits, int n_out, Taps *taps) override {
    check_call(*this, T, pos, n_out);
    ref_->forward(ids, T, pos, logits, n_out, taps ? &taps_ : nullptr);
    if (taps) *taps = {taps_.visit_in[0].data(), taps_.visit_in[1].data(), taps_.visit_in[2].data(), taps_.final_norm.data(), T};
  }
  void drain() override {}

 private:
  ModelOptions opt_;
  model::BasaltFile pack_;
  std::unique_ptr<BoundWeights> w_;
  std::unique_ptr<kernels::RefModel> ref_;
  kernels::RefTaps taps_;
};

// ---- TP2: the all-reduce over host-USM mailboxes ---------------------------------------------------------------------
// Each rank has one inbox in pinned host USM (Fabric::alloc_mailbox(r, bytes, true): no device export, no dma-buf).
// An inbox holds 2 parities. A parity: kTp2Groups epoch flags of 64 bytes, max_rows x E FP16 values (prompt calls), then
// 8 x E 32-bit words (T <= 8 calls).
// T <= 8: one word per value, FP16 bits | 16-bit tag << 16. A thread stores its words into the PEER's inbox, polls its
// OWN inbox until every word of its block holds this exchange's tag, adds, then stores zeros over the words it read.
// So a word that the peer has not written for this exchange is always 0, never an old tag (a 16-bit tag repeats),
// and the tag (never 0) only has to differ from 0. One PCIe round trip: the data comes with the tag.
// Prompt calls (T > 8): one sum runs 1..16 work-groups of 16 threads. A work-group stores its share of this rank's partial as FP16 into the PEER's inbox,
// fences at system scope, then one thread stores the group's 64-bit epoch flag. The same group of the peer polls that
// flag in its OWN inbox, reads the FP16 share and writes FP32(own FP16) + FP32(peer FP16). Both ranks add the same two
// FP16-rounded values, so both get the same bits (FP32 addition commutes). epoch = step << 8 | k: `step` is a device
// word that one launch increments at the start of each forward call, k = 2 x visit (+1 after the MoE, k < 256). A
// replayed graph keeps k and reads the step word, so the epochs stay unique; step never goes back (also not on reset).
// Parity = k & 1: a rank writes parity p of exchange k + 2 only after it read the peer's exchange k + 1, which the peer
// sent after it had read exchange k.
// The inboxes are stored and polled L1/L2-uncached with plain block loads and a system fence per poll, as the two-card
// mailbox of the other models (kernels/comm/mailbox_esimd.hpp); no other path polls host USM through SYCL atomics.
// A wait past the step or prompt bound (kernels/comm/wait_bound.hpp; Tp2Model sets the floor defaults: at most 500 ms,
// below xe's 640 ms preempt timeout) sets the error word; a sum that finds the error word set only pushes. So a lost
// exchange ends the call quickly and run() throws, instead of a GPU spin that outlives the process.
struct Tp2Mail {
  int rank = 0;
  uint64_t *own = nullptr, *peer = nullptr;  // host USM inboxes
  uint32_t *step = nullptr, *error = nullptr;  // device words of this rank
  size_t parity_words = 0;                     // tp2_parity_words()
  size_t step_words = 0;                       // offset of the T <= 8 words in a parity, in 64-bit words
};
constexpr auto kTp2Uc = esimd::properties{esimd::cache_hint_L1<esimd::cache_hint::uncached>, esimd::cache_hint_L2<esimd::cache_hint::uncached>,
                                          esimd::alignment<64>};
constexpr int kTp2Block = 32;      // FP16 values per load and store (64 bytes)
constexpr int kTp2Wg = 16;         // threads per work-group: one epoch flag each
constexpr int kTp2Groups = 16;     // work-groups of the widest sum: few enough to be resident on both cards
constexpr int kTp2GroupBlocks = 64;  // blocks per work-group before the sum takes one more group
constexpr size_t kTp2FlagWords = kTp2Groups * 8;  // one 64-byte flag line per work-group
constexpr float kTp2HalfMax = 65504.f;

size_t tp2_step_words(int max_rows, int E) { return kTp2FlagWords + static_cast<size_t>(max_rows) * static_cast<size_t>(E) / 4; }
size_t tp2_parity_words(int max_rows, int E) { return tp2_step_words(max_rows, E) + 8 * static_cast<size_t>(E) / 2; }
constexpr int kTp2StepBlock = 16;     // T <= 8: 32-bit words per load and store (64 bytes)
constexpr int kTp2StepThreads = 256;  // T <= 8: at most one launch's threads

class I2Tp2TickK;
class I2Tp2SumK;
class I2Tp2StepSumK;
class I2Tp2KeysK;

void tp2_tick(sycl::queue &q, const Tp2Mail &m) {
  uint32_t *step = m.step;
  q.single_task<I2Tp2TickK>([=] { *step += 1u; });
}

// T <= 8: tp2_sum with tagged FP16 words.
void tp2_step_sum(sycl::queue &q, const Tp2Mail &m, int T, int E, float *part, uint32_t k) {
  const size_t n = static_cast<size_t>(T) * static_cast<size_t>(E), blocks = n / kTp2StepBlock;
  const size_t threads = std::min<size_t>(blocks, kTp2StepThreads);
  uint32_t *const own = reinterpret_cast<uint32_t *>(m.own + (k & 1u) * m.parity_words + m.step_words);
  uint32_t *const peer = reinterpret_cast<uint32_t *>(m.peer + (k & 1u) * m.parity_words + m.step_words);
  const uint32_t *step = m.step;
  uint32_t *error = m.error;
  const uint64_t wait = kernels::step_wait_ticks();
  q.parallel_for<I2Tp2StepSumK>(sycl::range<1>(threads), [=](sycl::id<1> id) SYCL_ESIMD_KERNEL {
    const uint32_t tag = (((*step & 0xFFu) << 8 | k) % 0xFFFFu + 1u) << 16;  // 1..0xFFFF in the high half
    for (size_t b = id[0]; b < blocks; b += threads) {
      esimd::simd<float, kTp2StepBlock> mine = esimd::block_load<float, kTp2StepBlock>(part + b * kTp2StepBlock);
      esimd::simd<sycl::half, kTp2StepBlock> h = esimd::max(esimd::min(mine, kTp2HalfMax), -kTp2HalfMax);
      const esimd::simd<uint32_t, kTp2StepBlock> words = esimd::simd<uint32_t, kTp2StepBlock>(h.template bit_cast_view<uint16_t>().read()) | tag;
      esimd::block_store<uint32_t, kTp2StepBlock>(peer + b * kTp2StepBlock, words, kTp2Uc);
    }
    bool late = error[0] != 0u;  // an earlier sum of this call timed out: push, do not wait again
    const uint64_t t0 = esimd::rdtsc();
    for (size_t b = id[0]; b < blocks; b += threads) {
      esimd::simd<uint32_t, kTp2StepBlock> got = esimd::block_load<uint32_t, kTp2StepBlock>(own + b * kTp2StepBlock, kTp2Uc);
      while (!late && ((got & 0xFFFF0000u) != tag).any()) {
        if (esimd::rdtsc() - t0 > wait) {
          error[0] = 1u;
          late = true;
          break;
        }
        esimd::fence<esimd::memory_kind::global, esimd::fence_flush_op::none, esimd::fence_scope::system>();
        got = esimd::block_load<uint32_t, kTp2StepBlock>(own + b * kTp2StepBlock, kTp2Uc);
      }
      esimd::simd<float, kTp2StepBlock> mine = esimd::block_load<float, kTp2StepBlock>(part + b * kTp2StepBlock);
      const esimd::simd<sycl::half, kTp2StepBlock> h = esimd::max(esimd::min(mine, kTp2HalfMax), -kTp2HalfMax);
      esimd::simd<uint16_t, kTp2StepBlock> bits = got & 0xFFFFu;
      const esimd::simd<float, kTp2StepBlock> a = h, t = bits.template bit_cast_view<sycl::half>().read();
      esimd::block_store<float, kTp2StepBlock>(part + b * kTp2StepBlock, a + t);  // the same FP16 inputs on both ranks: the same bits
      esimd::block_store<uint32_t, kTp2StepBlock>(own + b * kTp2StepBlock, esimd::simd<uint32_t, kTp2StepBlock>(0u), kTp2Uc);
    }
    // The zeros land before this rank's next exchange, which the peer must read before it writes this parity again.
    esimd::fence<esimd::memory_kind::global, esimd::fence_flush_op::none, esimd::fence_scope::system>();
  });
}

// part FP32 [T][E]: this rank's partial on entry, the rank sum of the FP16-rounded partials on exit.
void tp2_sum(sycl::queue &q, const Tp2Mail &m, int T, int E, float *part, uint32_t k) {
  const size_t n = static_cast<size_t>(T) * static_cast<size_t>(E), blocks = n / kTp2Block;
  if (n % kTp2Block) throw std::runtime_error("inkling2: the TP2 sum takes rows of a multiple of 32 values");
  if (k > 255u) throw std::runtime_error("inkling2: the TP2 sum takes at most 256 exchanges per forward call");
  if (T <= 8) return tp2_step_sum(q, m, T, E, part, k);
  const size_t groups = std::clamp<size_t>((blocks + kTp2GroupBlocks - 1) / kTp2GroupBlocks, 1, kTp2Groups);
  const size_t per_group = (blocks + groups - 1) / groups;
  uint64_t *const own = m.own + (k & 1u) * m.parity_words, *const peer = m.peer + (k & 1u) * m.parity_words;
  const uint32_t *step = m.step;
  uint32_t *error = m.error;
  const uint64_t wait = T <= 8 ? kernels::step_wait_ticks() : kernels::prompt_wait_ticks();
  q.parallel_for<I2Tp2SumK>(sycl::nd_range<1>(groups * kTp2Wg, kTp2Wg), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
    const size_t g = it.get_group(0), j = it.get_local_id(0);
    const size_t b0 = g * per_group, b1 = std::min(blocks, b0 + per_group);
    const uint64_t epoch = static_cast<uint64_t>(*step) << 8 | k;
    uint32_t *const out = reinterpret_cast<uint32_t *>(peer + kTp2FlagWords);
    for (size_t b = b0 + j; b < b1; b += kTp2Wg) {
      esimd::simd<float, kTp2Block> mine = esimd::block_load<float, kTp2Block>(part + b * kTp2Block);
      esimd::simd<sycl::half, kTp2Block> h = esimd::max(esimd::min(mine, kTp2HalfMax), -kTp2HalfMax);
      esimd::block_store<uint32_t, kTp2Block / 2>(out + b * (kTp2Block / 2), h.template bit_cast_view<uint32_t>().read(), kTp2Uc);
    }
    esimd::fence<esimd::memory_kind::global, esimd::fence_flush_op::none, esimd::fence_scope::system>();
    esimd::barrier();
    if (j == 0) esimd::block_store<uint64_t, 8>(peer + g * 8, esimd::simd<uint64_t, 8>(epoch), kTp2Uc);

    bool late = error[0] != 0u;  // an earlier sum of this call timed out: push, do not wait again
    const uint64_t t0 = esimd::rdtsc();
    esimd::simd<uint64_t, 8> flag = esimd::block_load<uint64_t, 8>(own + g * 8, kTp2Uc);
    while (!late && flag[0] != epoch) {
      if (esimd::rdtsc() - t0 > wait) {
        error[0] = 1u;
        late = true;
        break;
      }
      esimd::fence<esimd::memory_kind::global, esimd::fence_flush_op::none, esimd::fence_scope::system>();
      flag = esimd::block_load<uint64_t, 8>(own + g * 8, kTp2Uc);
    }
    esimd::fence<esimd::memory_kind::global, esimd::fence_flush_op::none, esimd::fence_scope::system>();
    const uint32_t *const in = reinterpret_cast<const uint32_t *>(own + kTp2FlagWords);
    for (size_t b = b0 + j; b < b1; b += kTp2Wg) {
      esimd::simd<uint32_t, kTp2Block / 2> got = esimd::block_load<uint32_t, kTp2Block / 2>(in + b * (kTp2Block / 2), kTp2Uc);
      esimd::simd<float, kTp2Block> mine = esimd::block_load<float, kTp2Block>(part + b * kTp2Block);
      const esimd::simd<sycl::half, kTp2Block> h = esimd::max(esimd::min(mine, kTp2HalfMax), -kTp2HalfMax);
      const esimd::simd<float, kTp2Block> a = h, t = got.template bit_cast_view<sycl::half>().read();
      esimd::block_store<float, kTp2Block>(part + b * kTp2Block, a + t);  // the same FP16 inputs on both ranks: the same bits
    }
  });
}

// keys[t] = the best pick key of row t over the head's tiles (i2_head_pick_key: the larger logit, then the lower id).
void tp2_best_keys(sycl::queue &q, int T, int tiles, const uint64_t *tile_winners, uint64_t *keys) {
  q.parallel_for<I2Tp2KeysK>(sycl::range<1>(static_cast<size_t>(T)), [=](sycl::id<1> t) {
    uint64_t best = 0;
    for (int i = 0; i < tiles; ++i) best = sycl::max(best, tile_winners[t[0] * static_cast<size_t>(tiles) + i]);
    keys[t[0]] = best;
  });
}

// ---- the device backend ----------------------------------------------------------------------------------------------
// One physical layer's weights on the card.
struct LayerDev {
  bool global = false;
  int type = 0;                    // the experts' type: kI2PackNvfp4 or kI2PackQ8
  const uint8_t *wq = nullptr;     // packed Q8_0 [Hq D + Hq R + Hq D + Hq][E]: Q | R | gate | sink
  const uint8_t *wk = nullptr;     // packed Q8_0 [Hkv D (+ Hkv 4 on a global layer)][E]: K | dynamic taps
  const uint8_t *wv = nullptr;
  const uint8_t *wo = nullptr;     // packed Q8_0 [E][Hq D]
  const uint8_t *experts = nullptr;
  size_t expert_stride = 0;
  const float *attn_query = nullptr, *attn_norm[3] = {}, *q_clip = nullptr, *rel_clip = nullptr, *rel_table = nullptr;
  const float *k_conv = nullptr, *v_conv = nullptr, *attn_post_conv = nullptr, *ffn_post_conv = nullptr;
  const float *ffn_query = nullptr, *ffn_norm = nullptr, *router = nullptr, *router_bias = nullptr;
  const float *ctrl_down[kernels::kI2Streams] = {}, *ctrl_gain[kernels::kI2Streams] = {}, *ctrl_forget[kernels::kI2Streams] = {};
};

// One cache slot's state on the card.
struct SlotDev {
  sycl::half *k = nullptr, *v = nullptr;  // FP16 [cells][Hkv][D]
  int cells = 0;                          // window: window + max_rows (a ring); global: the context
  float *hist_k = nullptr, *hist_v = nullptr, *hist_a = nullptr, *hist_m = nullptr;  // raw rings [16][C]
};

// Both TP2 ranks pass this gate after their host work (graph recording and finalize) and before their first launch of
// a forward call. So a rank's mailbox wait only covers GPU work that the peer has already submitted, never the peer's
// host work, a lagging thread or the host work between calls (KLD scoring).
class Tp2Gate {
 public:
  void arrive_and_wait() {
    std::unique_lock<std::mutex> lock(mu_);
    if (broken_) throw std::runtime_error("inkling2: the other TP2 rank failed before its launches");
    const uint64_t gen = gen_;
    if (++count_ == 2) {
      count_ = 0;
      ++gen_;
      cv_.notify_all();
      return;
    }
    cv_.wait(lock, [&] { return gen_ != gen || broken_; });
    if (gen_ == gen) throw std::runtime_error("inkling2: the other TP2 rank failed before its launches");
  }
  // A rank that throws: the peer stops at the gate instead of launching exchanges that nobody answers.
  void abandon() {
    std::lock_guard<std::mutex> lock(mu_);
    broken_ = true;
    cv_.notify_all();
  }
  // Before each call (both ranks idle).
  void reopen() {
    std::lock_guard<std::mutex> lock(mu_);
    broken_ = false;
    count_ = 0;
  }

 private:
  std::mutex mu_;
  std::condition_variable cv_;
  int count_ = 0;
  uint64_t gen_ = 0;
  bool broken_ = false;
};

// A TP2 rank: the fabric over both cards, this rank's index, its mailboxes and the ranks' launch gate.
struct RankOf {
  Fabric *fab = nullptr;
  Tp2Mail mail{};
  int tp = 1;
  Tp2Gate *gate = nullptr;
};

class DeviceModel final : public Model {
 public:
  // One card (tp = 1): the model opens the pack and its card.
  DeviceModel(const std::string &path, const ModelOptions &opt)
      : DeviceModel(std::make_shared<model::BasaltFile>(model::BasaltFile::open(path)), nullptr, opt, RankOf{}) {}
  // A TP2 rank: shares the pack and the bound weights with the other rank. The caller frees the host copies
  // (release_host_weights) after both ranks loaded.
  DeviceModel(std::shared_ptr<model::BasaltFile> pack, std::shared_ptr<BoundWeights> w, const ModelOptions &opt, RankOf rank)
      : opt_(opt), pack_(std::move(pack)), rank_(rank) {
    if (opt.max_rows < 8 || opt.max_rows > 512) throw std::runtime_error("inkling2: max_rows takes 8 .. 512");
    if (!rank_.fab) {
      loader_.emplace(l0::Loader::open());
      dev_.emplace(Device::open(*loader_, static_cast<size_t>(opt.card)));
    }
    w_ = w ? std::move(w) : std::shared_ptr<BoundWeights>(bind_weights(*pack_));
    d_ = w_->dims;
    check_kernel_constants();
    const int r = rank_.mail.rank, tp = rank_.tp;
    if (d_.Hq % tp || d_.Hkv % tp || d_.F % (64 * tp) || d_.vocab % tp) throw std::runtime_error("inkling2: the model does not split in " + std::to_string(tp));
    hq_ = d_.Hq / tp, hkv_ = d_.Hkv / tp, f_ = d_.F / tp, v_ = d_.vocab / tp;
    h0_ = r * hq_, g0_ = r * hkv_, f0_ = r * f_, v0_ = r * v_;
    visits_ = walk(d_.layers, d_.core_begin, d_.core_end, d_.passes, d_.block);
    try {
      kernels::I2KernelTrace trace(opt_.trace_kernels, 0, 0);
      kernels::i2_trace_queue(queue(), "upload_weights");
      upload_weights();
      kernels::i2_trace_queue(queue(), "alloc_state");
      alloc_state();
      if (opt_.dspark && rank_.mail.rank == 0) head_rows_ = upload(w_->head_q8.data(), w_->head_q8.size());
    } catch (...) {
      release();
      throw;
    }
    if (rank_.tp == 1) release_host_weights(*w_, opt_.dspark);
    if (rank_.fab)
      std::fprintf(stderr, "inkling2: TP2 rank %d: %.2f GiB of device memory (q heads %d.., kv heads %d.., expert rows %d.., vocab %d..)\n",
                   rank_.mail.rank, static_cast<double>(device_bytes_) / (1ull << 30), h0_, g0_, f0_, v0_);
    reset();
  }
  // The host copies that only the upload needs: the widened controllers, and the head's Q8_0 rows unless DSpark reads them.
  static void release_host_weights(BoundWeights &w, bool dspark) {
    std::vector<std::vector<float>>().swap(w.widened);
    if (!dspark) std::vector<uint8_t>().swap(w.head_q8);
  }
  ~DeviceModel() override {
    // forward and reset surface execution errors. Preserve them if destruction follows a device loss.
    try { drain(); } catch (const sycl::exception &e) {
      std::fprintf(stderr, "inkling2: final queue drain: %s\n", e.what());
    }
    graphs_.clear();
    release();
  }

  int vocab() const override { return d_.vocab; }
  int32_t eos() const override { return static_cast<int32_t>(pack_->eos()); }
  int32_t pad() const override { return static_cast<int32_t>(pack_->pad()); }
  int context() const override { return opt_.context; }
  int max_rows() const override { return opt_.max_rows; }
  const model::BasaltFile &pack() const override { return *pack_; }

  // Positions index all state and a row before position 0 reads as zero, so an empty sequence needs no cleared cache.
  void reset() override { drain(); }

  bool step_recorded() const override { return recorded_; }
  void drain() override { queue().wait_and_throw(); }
  sycl::queue &queue() { return rank_.fab ? rank_.fab->compute(static_cast<size_t>(rank_.mail.rank)) : dev_->compute(); }

  // TP2: one rank's share of a forward call (Tp2Model runs both ranks at once). Leaves this rank's vocabulary rows:
  // logits [n_out][vocab / 2] (want_logits) or the best pick key of each row (keys), on the host after the call.
  void forward_rank(const int32_t *ids, int T, int64_t pos, int n_out, bool want_logits, Taps *taps);
  const float *rank_logits() const { return logits_; }  // on the card
  const float *rank_host_logits() const { return host_logits_.data(); }
  const uint64_t *rank_keys() const { return host_keys_.data(); }
  int vocab0() const { return v0_; }
  int vocab_rows() const { return v_; }
  uint32_t mail_error() {
    uint32_t e = 0;
    queue().memcpy(&e, rank_.mail.error, sizeof e).wait_and_throw();
    return e;
  }
  DraftShare draft_share() override {
    if (!head_rows_) throw std::runtime_error("inkling2: open the model with ModelOptions::dspark for the DSpark drafter");
    return {&queue(), head_rows_, w_->head_q8.data(), reinterpret_cast<const uint16_t *>(embd_), embd_norm_, visit_taps_[0],
            static_cast<int64_t>(opt_.max_rows) * d_.E};
  }

  void forward(const int32_t *ids, int T, int64_t pos, float *logits, int n_out, Taps *taps) override;
  void submit_forward(const int32_t *ids, int T, int64_t pos, int n_out, bool taps);
  void finish_forward(int T, Taps *taps);

 private:
  void forward_retained(const int32_t *ids, int T, int64_t pos, int n_out, Taps *taps) override {
    forward(ids, T, pos, nullptr, n_out, taps);
  }
  void read_picks(int rows, int32_t *ids) override {
    std::copy_n(host_picks_.data(), rows, ids);
  }
  void read_logits(int rows, float *out) override {
    queue().memcpy(out, logits_, static_cast<size_t>(rows) * d_.vocab * sizeof(float)).wait_and_throw();
    mask_pad(out, rows);
  }

  // The kernels fix these constants. A pack with other values needs kernel changes, not a silent mismatch.
  void check_kernel_constants() const {
    const bool ok = d_.expert_scale == static_cast<float>(d_.topk) && d_.gate_cap == 4.f && d_.up_cap == 25.f && d_.logit_cap == 30.f &&
                    d_.qk_clip == kernels::kI2QkClip && d_.rel_clip == kernels::kI2RelClip && d_.log_floor == 8192.f && d_.log_alpha == 0.1f &&
                    d_.eps == kernels::kI2RmsEps && d_.rank == 64 && d_.layers / d_.block + 1 <= kernels::kI2MixMaxStates;
    if (!ok)
      throw std::runtime_error(pack_->path() + ": the pack's softcaps, clips, expert weight scale or epsilon differ from the constants of the "
                                              "device kernels (4, 25, 30, 22.62741661, 8, scale = expert_used_count, 1e-6)");
  }

  template <typename T>
  T *alloc(size_t count) {
    T *p = rank_.fab ? static_cast<T *>(rank_.fab->alloc(static_cast<size_t>(rank_.mail.rank), count * sizeof(T))) : dev_->alloc<T>(count, l0::MemKind::Device);
    if (!p) throw std::runtime_error("inkling2: out of device memory (" + std::to_string(count * sizeof(T) >> 20) + " MiB more)");
    allocs_.push_back(p);
    device_bytes_ += count * sizeof(T);
    return p;
  }
  template <typename T>
  const T *upload(const T *host, size_t count) {
    T *p = alloc<T>(count);
    queue().memcpy(p, host, count * sizeof(T)).wait_and_throw();
    return p;
  }
  const float *up(const float *host, int64_t count) { return host ? upload(host, static_cast<size_t>(count)) : nullptr; }
  float *rows(int64_t cols) { return alloc<float>(static_cast<size_t>(opt_.max_rows) * static_cast<size_t>(cols)); }
  void release() {
    for (void *p : allocs_) {
      try {
        if (rank_.fab) rank_.fab->release(p);
        else dev_->release(p);
      } catch (const std::exception &e) {
        std::fprintf(stderr, "inkling2: freeing device allocation: %s\n", e.what());
      }
    }
    allocs_.clear();
  }

  // Native Q8_0 tensors of `cols` columns, one after the other, as one packed matrix.
  // c0, n_cols: the column range packed (a TP2 rank's O columns); n_cols = 0: all `cols`.
  const uint8_t *upload_q8(std::initializer_list<std::pair<const uint8_t *, int64_t>> parts, int cols, int c0 = 0, int n_cols = 0) {
    if (!n_cols) n_cols = cols;
    const size_t rb = kernels::i2_q8_packed_row_bytes(cols);
    std::vector<const uint8_t *> all_rows;
    for (const auto &[data, count] : parts) {
      if (data) for (int64_t r = 0; r < count; ++r) all_rows.push_back(data + static_cast<size_t>(r) * rb);
    }
    const size_t tiles = (all_rows.size() + 15) / 16, tile_bytes = static_cast<size_t>(n_cols / 64) * kernels::i2_dpas_block_bytes(kernels::kI2PackQ8);
    std::vector<uint8_t> host(tiles * tile_bytes);
    for (size_t t = 0; t < tiles; ++t) {
      const uint8_t *rows[16];
      for (size_t j = 0; j < 16; ++j) rows[j] = all_rows[std::min(t * 16 + j, all_rows.size() - 1)];
      kernels::i2_pack_dpas_tile(kernels::kI2PackQ8, rows, c0, n_cols, host.data() + t * tile_bytes);
    }
    return upload(host.data(), host.size());
  }

  const uint8_t *upload_experts(const RefLayerWeights &lw, size_t stride) {
    std::vector<uint8_t> host(static_cast<size_t>(d_.experts) * stride);
    const int n = static_cast<int>(std::max(1u, std::min(16u, std::thread::hardware_concurrency())));
    std::vector<std::thread> pool;
    for (int t = 0; t < n; ++t)
      pool.emplace_back([&, t] {
        for (int e = t; e < d_.experts; e += n)
          kernels::i2_expert_dpas_pack(lw.gu_type, lw.experts + static_cast<size_t>(e) * lw.blob_bytes, d_.F, d_.E, host.data() + static_cast<size_t>(e) * stride, f0_, f0_ + f_);
      });
    for (std::thread &t : pool) t.join();
    return upload(host.data(), host.size());
  }

  // A rank loads its query heads [h0_, h0_ + hq_) and KV heads [g0_, g0_ + hkv_) (rows of Q / R / gate / sink / K / V and
  // the taps, columns of O), expert rows [f0_, f0_ + f_) and vocabulary rows [v0_, v0_ + v_). The rest is replicated.
  void upload_weights() {
    const int64_t E = d_.E, QD = int64_t{hq_} * d_.D, QR = int64_t{hq_} * d_.R, KV = int64_t{hkv_} * d_.D, TAPS = int64_t{hkv_} * kernels::kI2Conv;
    const size_t rbE = kernels::i2_q8_packed_row_bytes(d_.E);
    const auto at = [rbE](const uint8_t *m, int64_t row) { return m ? m + static_cast<size_t>(row) * rbE : nullptr; };
    const auto from = [](const float *a, int64_t i) { return a ? a + i : nullptr; };
    const kernels::RefWeights &r = w_->ref;
    embd_ = reinterpret_cast<const kernels::I2Bf16 *>(upload(r.token_embd, static_cast<size_t>(d_.vocab) * static_cast<size_t>(E)));
    embd_norm_ = up(r.token_embd_norm, E);
    out_norm_ = up(r.output_norm, E);
    out_query_ = up(r.output_query, E);
    {
      std::vector<uint8_t> tiled(kernels::i2_head_tile_bytes(v_, d_.E));
      kernels::i2_head_pack(r.head + static_cast<size_t>(v0_) * rbE, v_, d_.E, tiled.data());
      head_ = upload(tiled.data(), tiled.size());
    }
    const size_t stream_weights = static_cast<size_t>(kernels::kI2Streams) * E;
    msg_queries_ = alloc<float>(static_cast<size_t>(d_.core_end - d_.core_begin) * stream_weights);
    layers_.resize(static_cast<size_t>(d_.layers));
    for (int l = 0; l < d_.layers; ++l) {
      const RefLayerWeights &s = r.layers[static_cast<size_t>(l)];
      LayerDev &L = layers_[static_cast<size_t>(l)];
      if (s.gu_type != s.d_type) throw std::runtime_error(pack_->path() + ": layer " + std::to_string(l) + " mixes two expert types");
      L.global = s.global;
      L.type = s.gu_type;
      L.wq = upload_q8({{at(s.wq, h0_ * d_.D), QD}, {at(s.wrel, h0_ * d_.R), QR}, {at(s.wgate, h0_ * d_.D), QD}, {at(s.wsink, h0_), hq_}}, d_.E);
      L.wk = upload_q8({{at(s.wk, g0_ * d_.D), KV}, {at(s.wk_taps, g0_ * kernels::kI2Conv), TAPS}}, d_.E);
      L.wv = upload_q8({{at(s.wv, g0_ * d_.D), KV}, {at(s.wv_taps, g0_ * kernels::kI2Conv), TAPS}}, d_.E);
      L.wo = upload_q8({{s.wo, E}}, d_.Hq * d_.D, h0_ * d_.D, static_cast<int>(QD));
      L.attn_query = up(s.attn_query, (s.global ? 3 : 1) * E);
      for (int j = 0; j < 3; ++j) L.attn_norm[j] = !s.global && j > 0 ? L.attn_norm[0] : up(s.attn_norm[j], E);
      L.q_clip = up(from(s.q_clip, h0_ * d_.D), QD);
      L.rel_clip = up(from(s.rel_clip, h0_ * d_.R), QR);
      L.rel_table = up(s.rel_table, int64_t{d_.R} * d_.rel);
      L.k_conv = up(from(s.k_conv, g0_ * d_.D * kernels::kI2Conv), KV * kernels::kI2Conv);
      L.v_conv = up(from(s.v_conv, g0_ * d_.D * kernels::kI2Conv), KV * kernels::kI2Conv);
      L.attn_post_conv = up(s.attn_post_conv, E * kernels::kI2Conv);
      L.ffn_post_conv = up(s.ffn_post_conv, E * kernels::kI2Conv);
      L.ffn_query = up(s.ffn_query, E);
      L.ffn_norm = up(s.ffn_norm, E);
      L.router = up(s.router, int64_t{d_.experts} * E);
      L.router_bias = up(s.router_bias, d_.experts);
      if (s.msg_query)
        queue().memcpy(msg_queries_ + static_cast<size_t>(l - d_.core_begin) * stream_weights, s.msg_query, stream_weights * sizeof(float)).wait_and_throw();
      for (int k = 0; k < kernels::kI2Streams; ++k) {
        L.ctrl_down[k] = up(s.ctrl_down[k], int64_t{d_.rank} * 2 * E);
        L.ctrl_gain[k] = up(s.ctrl_gain[k], E * d_.rank);
        L.ctrl_forget[k] = up(s.ctrl_forget[k], E * d_.rank);
      }
      L.expert_stride = kernels::i2_expert_packed_bytes(L.type, f_, d_.E);
      L.experts = upload_experts(s, L.expert_stride);
    }
  }

  void alloc_state() {
    const int64_t E = d_.E, QD = int64_t{d_.Hq} * d_.D, KV = int64_t{hkv_} * d_.D;
    slots_.resize(static_cast<size_t>(walk_slots(d_.layers, d_.core_begin, d_.core_end, d_.passes)));
    for (const Visit &v : visits_) {
      SlotDev &s = slots_[static_cast<size_t>(v.slot)];
      s.cells = layers_[static_cast<size_t>(v.layer)].global ? opt_.context : d_.window + opt_.max_rows;
      s.k = alloc<sycl::half>(static_cast<size_t>(s.cells) * static_cast<size_t>(KV));
      s.v = alloc<sycl::half>(static_cast<size_t>(s.cells) * static_cast<size_t>(KV));
      s.hist_k = alloc<float>(static_cast<size_t>(kernels::kI2ConvSlots) * static_cast<size_t>(KV));
      s.hist_v = alloc<float>(static_cast<size_t>(kernels::kI2ConvSlots) * static_cast<size_t>(KV));
      s.hist_a = alloc<float>(static_cast<size_t>(kernels::kI2ConvSlots) * static_cast<size_t>(E));
      s.hist_m = alloc<float>(static_cast<size_t>(kernels::kI2ConvSlots) * static_cast<size_t>(E));
    }
    const int R = opt_.max_rows, core = d_.core_end - d_.core_begin;
    step_input_ = alloc<int32_t>(1 + static_cast<size_t>(R));  // absolute position followed by token ids
    ids_ = step_input_ + 1;
    mix_scratch_ = alloc<float>(kernels::i2_wide_mix_scratch_floats(R));
    h_[0] = rows(E), h_[1] = rows(E), prelude_ = rows(E);
    blocks_.resize(static_cast<size_t>(d_.layers / d_.block));
    for (float *&b : blocks_) b = rows(E);
    msgs_ = rows(core * kernels::kI2Streams * E);
    for (int j = 0; j < 3; ++j) mix_[j] = rows(E), xin_[j] = rows(E);
    kernels::I2AttnShape sh;
    qproj_ = rows(sh.q_cols()), kproj_ = rows(sh.kv_cols()), vproj_ = rows(sh.kv_cols());
    qout_ = rows(QD), rout_ = rows(int64_t{d_.Hq} * d_.R), att_ = rows(QD);
    oraw_ = rows(E), res_ = rows(E), x_ = rows(E), msum_ = rows(E);
    route_ids_ = alloc<int32_t>(static_cast<size_t>(R) * static_cast<size_t>(d_.topk));
    route_w_ = alloc<float>(static_cast<size_t>(R) * static_cast<size_t>(d_.topk));
    expert_scratch_ = alloc<float>(kernels::i2_experts_device_scratch_floats(R, d_.topk, d_.F, E, d_.experts));
    sh.global = true, sh.ring = opt_.context;
    size_t attn = kernels::i2_attn_scratch_floats(sh, R);
    sh.global = false, sh.ring = d_.window + opt_.max_rows;
    attn = std::max(attn, kernels::i2_attn_scratch_floats(sh, R));
    attn_scratch_ = alloc<float>(attn);
    host_picks_.resize(static_cast<size_t>(R));
    tile_winners_ = alloc<uint64_t>(static_cast<size_t>(R) * ((d_.vocab + kernels::kI2HeadTile - 1) / kernels::kI2HeadTile));
    device_pick_ = alloc<int32_t>(static_cast<size_t>(R));
    if (rank_.fab) {
      device_keys_ = alloc<uint64_t>(static_cast<size_t>(R));
      host_keys_.resize(static_cast<size_t>(R));
    }
    logits_ = alloc<float>(static_cast<size_t>(R) * static_cast<size_t>(d_.vocab));
    // the taps of visits 5, 23, 41 and the head input, one after the other: DSpark commits them from the card
    float *const taps = alloc<float>(4 * static_cast<size_t>(R) * static_cast<size_t>(E));
    for (int k = 0; k < 3; ++k) visit_taps_[k] = taps + static_cast<size_t>(k) * R * E;
    xfin_ = taps + static_cast<size_t>(3) * R * E;
    for (std::vector<float> &t : taps_) t.resize(static_cast<size_t>(R) * static_cast<size_t>(E));
  }

  kernels::I2NextAttention attention_inputs(const Visit &v, const float *h, int nb, int T) const;

  // One visit of T rows: reads h, writes out. `nb`: the finished blocks before the visit; a boundary visit adds one.
  void run_visit(const Visit &v, int T, int64_t pos, const int *device_pos, const float *h, float *out, int &nb);

  using Graph = sx::command_graph<sx::graph_state::executable>;
  bool recorded_ = false;
  std::map<std::tuple<int, int, bool>, Graph> graphs_;  // (input rows, output rows, return taps)
  void submit_step(int T, int64_t pos, const int *device_pos, int n_out, bool taps);
  Graph &step_graph(int T, int n_out, bool taps);

  ModelOptions opt_;
  std::shared_ptr<model::BasaltFile> pack_;
  RankOf rank_;
  std::optional<l0::Loader> loader_;  // tp = 1 only: TP2 ranks use the fabric's context
  std::optional<Device> dev_;
  std::shared_ptr<BoundWeights> w_;
  RefDims d_;
  int hq_ = 0, hkv_ = 0, f_ = 0, v_ = 0;  // this rank's query heads, KV heads, expert rows and vocabulary rows
  int h0_ = 0, g0_ = 0, f0_ = 0, v0_ = 0;  // and the first of each
  size_t device_bytes_ = 0;
  uint64_t *device_keys_ = nullptr;  // TP2: the best pick key of each output row
  std::vector<uint64_t> host_keys_;
  std::vector<float> host_logits_;  // TP2 forward_rank with logits: [n_out][v_]
  std::vector<Visit> visits_;
  std::vector<void *> allocs_;

  const kernels::I2Bf16 *embd_ = nullptr;
  const float *embd_norm_ = nullptr, *out_norm_ = nullptr, *out_query_ = nullptr;
  const uint8_t *head_ = nullptr;
  const uint8_t *head_rows_ = nullptr;  // ModelOptions::dspark: the head's Q8_0 rows [vocab][E] as the drafter reads them
  std::vector<LayerDev> layers_;
  std::vector<SlotDev> slots_;

  // the step's rows, [max_rows][cols] each
  int32_t *ids_ = nullptr, *route_ids_ = nullptr;
  float *h_[2] = {}, *prelude_ = nullptr, *mix_[3] = {}, *xin_[3] = {};
  std::vector<float *> blocks_;  // the finished blocks, RMS-normalized
  float *msg_queries_ = nullptr, *msgs_ = nullptr;  // queries [core, stream, E], messages [core, stream, max_rows, E]
  float *message(int core, int stream) const {
    return msgs_ + (static_cast<size_t>(core) * kernels::kI2Streams + stream) * opt_.max_rows * d_.E;
  }
  float *qproj_ = nullptr, *kproj_ = nullptr, *vproj_ = nullptr, *qout_ = nullptr, *rout_ = nullptr, *att_ = nullptr;
  float *oraw_ = nullptr, *res_ = nullptr, *x_ = nullptr, *msum_ = nullptr, *xfin_ = nullptr;
  float *route_w_ = nullptr, *expert_scratch_ = nullptr, *attn_scratch_ = nullptr;
  std::vector<int32_t> host_picks_;
  uint64_t *tile_winners_ = nullptr;
  int32_t *device_pick_ = nullptr;
  float *logits_ = nullptr;
  int32_t *step_input_ = nullptr;
  float *mix_scratch_ = nullptr;  // the wide mix, controller and router kernels
  float *visit_taps_[3] = {};
  std::vector<float> taps_[4];  // host: visit 5, 23, 41 inputs, the head input
};

kernels::I2NextAttention DeviceModel::attention_inputs(const Visit &v, const float *h, int nb, int T) const {
  const auto &layer = layers_[v.layer];
  kernels::I2NextAttention a{};
  a.queries = layer.attn_query;
  a.global = layer.global;
  a.n_states = nb + 1;
  for (int i = 0; i < nb; ++i) a.states[i] = blocks_[i];
  a.states[nb] = h;
  a.save_last = v.boundary ? blocks_[nb] : nullptr;
  a.scratch = mix_scratch_;
  for (int k = 0; k < 3; ++k) {
    if (v.messages) {
      a.streams[k] = {message(v.core, k), layer.ctrl_down[k], layer.ctrl_gain[k], layer.ctrl_forget[k],
                      T >= 16 ? layer.attn_norm[k] : nullptr, xin_[k]};
    } else {
      a.streams[k].output = mix_[layer.global ? k : 0];
    }
  }
  return a;
}

void DeviceModel::run_visit(const Visit &v, int T, int64_t pos, const int *device_pos, const float *h, float *out, int &nb) {
  sycl::queue &q = queue();
  const LayerDev &L = layers_[static_cast<size_t>(v.layer)];
  SlotDev &S = slots_[static_cast<size_t>(v.slot)];
  const int E = d_.E, QD = hq_ * d_.D;
  const int n_in = L.global ? 3 : 1;
  const bool tp2 = rank_.tp > 1;
  const uint32_t xk = 2u * static_cast<uint32_t>(v.visit);  // this visit's two TP2 exchanges: xk, xk + 1

  // The attention's inputs. The current state's RMS joins the finished blocks after the attention of a boundary visit.
  const auto inputs = attention_inputs(v, h, nb, T);
  const float *x_in[3] = {h, h, h};
  kernels::i2_profile_stage("attn-res mix");
  if (L.attn_query) {
    float *outputs[3];
    for (int k = 0; k < 3; ++k) x_in[k] = outputs[k] = inputs.streams[k].output;
    if (T <= 8 || v.messages)
      kernels::i2_next_attention(q, T, inputs);
    else
      kernels::i2_mix(q, T, E, n_in, L.attn_query, inputs.states, inputs.n_states, outputs, true, inputs.save_last);
  } else if (inputs.save_last) {
    kernels::i2_rms(q, T, h, E, inputs.save_last);
  }
  // the projections, the convolutions and clips, the cache, the attention
  kernels::I2AttnShape sh;
  sh.Hq = hq_, sh.Hkv = hkv_, sh.D = d_.D, sh.R = d_.R, sh.rel = d_.rel, sh.window = d_.window;
  sh.global = L.global, sh.ring = S.cells;
  sh.device_pos = device_pos;
  const int kv_rows = hkv_ * d_.D + (L.global ? hkv_ * kernels::kI2Conv : 0);
  kernels::i2_profile_stage("norm+QKV+gate+sink proj");
  if (T < 16) {
    kernels::i2_norm_qkv(q, T, {x_in[0], L.attn_norm[0], L.wq, qproj_, sh.q_cols(), sh.q_cols()},
                          {x_in[1], L.attn_norm[1], L.wk, kproj_, kv_rows, sh.kv_cols()},
                          {x_in[2], L.attn_norm[2], L.wv, vproj_, kv_rows, sh.kv_cols()});
  } else {
    const int norm_rows = v.messages ? 3 : n_in;
    if (!v.messages)
      for (int j = 0; j < norm_rows; ++j) kernels::i2_norm(q, T, E, x_in[j], L.attn_norm[j], xin_[j]);
    kernels::i2_q8_projection(q, T, xin_[0], E, L.wq, sh.q_cols(), qproj_, sh.q_cols());
    kernels::i2_q8_projection(q, T, xin_[norm_rows == 1 ? 0 : 1], E, L.wk, kv_rows, kproj_, sh.kv_cols());
    kernels::i2_q8_projection(q, T, xin_[norm_rows == 1 ? 0 : 2], E, L.wv, kv_rows, vproj_, sh.kv_cols());
  }
  kernels::i2_profile_stage("shortconv+relpos attn");
  if (T <= 8) {
    kernels::i2_attn_decode(q, sh, T, pos, qproj_, kproj_, vproj_, L.q_clip, L.rel_clip, L.k_conv, L.v_conv,
                           S.hist_k, S.hist_v, S.k, S.v, L.rel_table, att_);
  } else {
    kernels::i2_attn_prep(q, sh, T, pos, qproj_, kproj_, vproj_, L.q_clip, L.rel_clip, L.k_conv, L.v_conv, S.hist_k, S.hist_v, S.k, S.v, qout_, rout_);
    kernels::i2_attn(q, sh, T, pos, qout_, rout_, qproj_, L.rel_table, S.k, S.v, att_, attn_scratch_);
  }
  if (v.boundary) ++nb;
  kernels::I2FfnRoute ffn{};
  for (int i = 0; i < nb; ++i) ffn.states.rows[i] = blocks_[static_cast<size_t>(i)];
  ffn.states.rows[nb] = res_;
  ffn.n_states = nb + 1;
  ffn.query = L.ffn_query;
  if (v.messages) {
    ffn.stream.message = message(v.core, 3);
    ffn.stream.down = L.ctrl_down[3], ffn.stream.gain = L.ctrl_gain[3], ffn.stream.forget = L.ctrl_forget[3];
  }
  ffn.stream.norm = L.ffn_norm, ffn.stream.output = x_;
  ffn.router = L.router, ffn.bias = L.router_bias, ffn.ids = route_ids_, ffn.weights = route_w_;
  ffn.scratch = mix_scratch_;
  kernels::i2_profile_stage("O+postconv+resmix");
  if (T <= 8 && !tp2) {
    kernels::I2ConvEpilogue conv{static_cast<int>(pos), device_pos, E, L.attn_post_conv, S.hist_a, v.boundary ? nullptr : h};
    kernels::i2_q8_output(q, T, att_, QD, L.wo, conv, res_);
  } else {
    kernels::i2_q8_projection(q, T, att_, QD, L.wo, E, oraw_, E);
    if (tp2) tp2_sum(q, rank_.mail, T, E, oraw_, xk);  // O partials: rank0 + rank1
    kernels::i2_conv_update(q, T, pos, device_pos, E, oraw_, L.attn_post_conv, S.hist_a, v.boundary ? nullptr : h, res_);
  }

  kernels::i2_profile_stage("router");
  kernels::i2_ffn_route(q, T, ffn);
  kernels::i2_profile_stage(L.type == kernels::kI2PackNvfp4 ? "NVFP4 MoE (L0-19)" : "Q8_0 MoE (L20-23)");

  kernels::I2ConvEpilogue ffn_post{static_cast<int>(pos), device_pos, E, L.ffn_post_conv, S.hist_m, res_};
  const bool fused = T <= 8 && !tp2;
  kernels::i2_experts_tiled(q, T, x_, route_ids_, route_w_, L.experts, L.expert_stride, L.type, E, f_, d_.topk,
                            fused ? out : msum_, expert_scratch_, d_.experts, fused ? ffn_post : kernels::I2ConvEpilogue{});
  if (tp2) tp2_sum(q, rank_.mail, T, E, msum_, xk + 1);  // expert partials: rank0 + rank1
  if (!fused) kernels::i2_conv_update(q, T, pos, device_pos, E, msum_, L.ffn_post_conv, S.hist_m, res_, out);
}

void DeviceModel::submit_step(int T, int64_t pos, const int *device_pos, int n_out, bool taps) {
  sycl::queue &q = queue();
  const int E = d_.E, mid_layer = d_.core_begin + d_.block, core = d_.core_end - d_.core_begin;
  const size_t row_bytes = static_cast<size_t>(T) * static_cast<size_t>(E) * sizeof(float);

  int cur = 0, nb = 0, pre_nb = 0, mid_block = 0;
  if (rank_.tp > 1) tp2_tick(q, rank_.mail);
  kernels::i2_profile_stage("embed");
  kernels::i2_embed(q, T, ids_, embd_, embd_norm_, E, h_[cur]);
  for (const Visit &v : visits_) {
    if (auto *trace = kernels::I2KernelTrace::current) trace->visit = v.visit;
    if (v.layer == d_.core_begin) {
      if (v.pass == 0) {  // every pass starts from the prelude's output and its blocks
        q.memcpy(prelude_, h_[cur], row_bytes);
        pre_nb = nb;
      } else {
        kernels::i2_profile_stage("loop pass mix+copy");
        // All four queries of each core layer read the same bank before the next pass overwrites it.
        const float *const bank[2] = {blocks_[static_cast<size_t>(mid_block)], h_[cur]};
        kernels::i2_mix(q, T, E, core * kernels::kI2Streams, msg_queries_, bank, 2, &msgs_, true, nullptr, nullptr,
                        static_cast<size_t>(opt_.max_rows) * E);
        q.memcpy(h_[cur], prelude_, row_bytes);
        nb = pre_nb;
      }
    }
    if (v.layer == mid_layer) mid_block = nb;  // this boundary visit puts RMS(its input) in blocks_[nb]
    if (taps)
      for (int k = 0; k < 3; ++k)
        if (v.visit == kTapVisits[k]) q.memcpy(visit_taps_[k], h_[cur], row_bytes);
    run_visit(v, T, pos, device_pos, h_[cur], h_[cur ^ 1], nb);
    cur ^= 1;
  }

  if (auto *trace = kernels::I2KernelTrace::current) trace->visit = -1;
  if (n_out == 0 && !taps) return;
  // the head
  const float *states[kernels::kI2MixMaxStates];
  for (int i = 0; i < nb; ++i) states[i] = blocks_[static_cast<size_t>(i)];
  states[nb] = h_[cur];
  float *const head_out[1] = {xfin_};
  kernels::i2_profile_stage("head mix+norm");
  kernels::i2_mix(q, T, E, 1, out_query_, states, nb + 1, head_out, true, nullptr, out_norm_);
  if (n_out > 0) {
    kernels::i2_profile_stage("Q8_0 LM head");
    const int tiles = (v_ + kernels::kI2HeadTile - 1) / kernels::kI2HeadTile;
    kernels::i2_head_tiled(q, n_out, xfin_ + static_cast<size_t>(T - n_out) * static_cast<size_t>(E), head_, v_, E, logits_,
                           v0_, pad(), tile_winners_);
    if (rank_.tp > 1) tp2_best_keys(q, n_out, tiles, tile_winners_, device_keys_);
    else kernels::i2_head_merge(q, n_out, tiles, tile_winners_, device_pick_);
  }
}

DeviceModel::Graph &DeviceModel::step_graph(int T, int n_out, bool taps) {
  const auto key = std::make_tuple(T, n_out, taps);
  const auto cached = graphs_.find(key);
  if (cached != graphs_.end()) return cached->second;

  sycl::queue &q = queue();
  sx::command_graph<sx::graph_state::modifiable> recording(q.get_context(), q.get_device());
  kernels::I2Profile *const profile = std::exchange(kernels::I2Profile::current, nullptr);  // no barriers in a graph
  recording.begin_recording(q);
  try {
    submit_step(T, 0, step_input_, n_out, taps);
  } catch (...) {
    recording.end_recording();
    kernels::I2Profile::current = profile;
    throw;
  }
  recording.end_recording();
  kernels::I2Profile::current = profile;
  auto result = graphs_.emplace(key, recording.finalize());
  recorded_ = true;
  const auto nodes = recording.get_nodes();
  const auto kernels = std::count_if(nodes.begin(), nodes.end(), [](const auto &n) { return n.get_type() == sx::node_type::kernel; });
  std::fprintf(stderr, "inkling2: recorded T=%d, outputs=%d, taps=%d: %lld kernels, %zu nodes per replay\n",
               T, n_out, static_cast<int>(taps), static_cast<long long>(kernels), nodes.size());
  return result.first->second;
}

// The step's launches for T rows (a recorded graph for T <= 8), no output copies.
void DeviceModel::submit_forward(const int32_t *ids, int T, int64_t pos, int n_out, bool taps) {
  check_call(*this, T, pos, n_out);
  for (int r = 0; r < T; ++r)
    if (ids[r] < 0 || ids[r] >= d_.vocab) throw std::runtime_error("inkling2: token id " + std::to_string(ids[r]) + " is outside the vocabulary");
  sycl::queue &q = queue();
  recorded_ = false;
  constexpr int max_graph_rows = 8;
  std::array<int32_t, 1 + max_graph_rows> input;
  if (opt_.graph && !opt_.trace_kernels && T <= max_graph_rows) {
    auto &graph = step_graph(T, n_out, taps);
    if (rank_.gate) rank_.gate->arrive_and_wait();
    kernels::i2_profile_stage("graph");
    kernels::i2_trace_queue(q, "replay (whole step)");
    input[0] = static_cast<int32_t>(pos);
    std::copy_n(ids, T, input.data() + 1);
    q.memcpy(step_input_, input.data(), (1 + static_cast<size_t>(T)) * sizeof(int32_t));
    q.ext_oneapi_graph(graph);
  } else {
    if (rank_.gate) rank_.gate->arrive_and_wait();
    kernels::i2_profile_stage("io");
    kernels::i2_trace_queue(q, "copy token IDs").memcpy(ids_, ids, static_cast<size_t>(T) * sizeof(int32_t));
    submit_step(T, pos, nullptr, n_out, taps);
  }
  kernels::i2_profile_stage("io");
  kernels::i2_trace_queue(q, "copy outputs");
  if (taps) {
    const size_t bytes = static_cast<size_t>(T) * static_cast<size_t>(d_.E) * sizeof(float);
    for (int k = 0; k < 3; ++k) q.memcpy(taps_[k].data(), visit_taps_[k], bytes);
    q.memcpy(taps_[3].data(), xfin_, bytes);
  }
}

void DeviceModel::finish_forward(int T, Taps *taps) {
  sycl::queue &q = queue();
  auto *const profile = kernels::I2Profile::current;
  if (profile) profile->mark(q, nullptr);
  q.wait_and_throw();
  if (profile) profile->collect();
  if (taps) *taps = {taps_[0].data(), taps_[1].data(), taps_[2].data(), taps_[3].data(), T};
}

void DeviceModel::forward(const int32_t *ids, int T, int64_t pos, float *logits, int n_out, Taps *taps) {
  kernels::I2KernelTrace trace(opt_.trace_kernels, T, pos);
  submit_forward(ids, T, pos, n_out, taps != nullptr);
  sycl::queue &q = queue();
  if (n_out > 0) {
    if (logits) q.memcpy(logits, logits_, static_cast<size_t>(n_out) * static_cast<size_t>(d_.vocab) * sizeof(float));
    else q.memcpy(host_picks_.data(), device_pick_, static_cast<size_t>(n_out) * sizeof(int32_t));
  }
  finish_forward(T, taps);
}

void DeviceModel::forward_rank(const int32_t *ids, int T, int64_t pos, int n_out, bool want_logits, Taps *taps) {
  submit_forward(ids, T, pos, n_out, taps != nullptr);
  sycl::queue &q = queue();
  if (n_out > 0) {
    if (want_logits) {
      host_logits_.resize(static_cast<size_t>(n_out) * static_cast<size_t>(v_));
      q.memcpy(host_logits_.data(), logits_, host_logits_.size() * sizeof(float));
    } else {
      q.memcpy(host_keys_.data(), device_keys_, static_cast<size_t>(n_out) * sizeof(uint64_t));
    }
  }
  finish_forward(T, taps);
}

// ---- TP2: both ranks in one process -----------------------------------------------------------------------------------
// Rank 0 runs on the calling thread, rank 1 on a worker thread: their exchanges wait for each other on the cards, so the
// two queues must run at the same time. Both ranks replay their own graphs (the mailbox launches are graph nodes).
// Greedy picks: each rank gives the best pick key of each row of its vocabulary half (8 bytes); the host takes the
// larger, which is the TP1 pick (larger logit, then the lower id). Logits: each rank's half goes to its columns.
// DSpark: the drafter shares rank 0's queue and taps (the hidden state is the same on both ranks after each sum), and
// its draft IDs reach rank 1 with the next forward call's token IDs.
class Tp2Model final : public Model {
 public:
  Tp2Model(const std::string &path, const ModelOptions &opt) : opt_(opt), loader_(l0::Loader::open()) {
    std::vector<int> cards = opt.cards.empty() ? std::vector<int>{0, 1} : opt.cards;
    if (cards.size() != 2 || cards[0] == cards[1]) throw std::runtime_error("inkling2: --tp 2 takes two different cards");
    fab_ = std::make_unique<Fabric>(loader_, std::vector<size_t>{static_cast<size_t>(cards[0]), static_cast<size_t>(cards[1])}, true);  // profiling queues, as the TP1 device (--profile)
    auto pack = std::make_shared<model::BasaltFile>(model::BasaltFile::open(path));
    std::shared_ptr<BoundWeights> w(bind_weights(*pack));
    kernels::wait_floor_defaults();  // mailbox waits of at most 500 ms: below xe's 640 ms preempt timeout (Card A drives a display)
    const size_t parity_words = tp2_parity_words(opt.max_rows, w->dims.E);
    uint64_t *inbox[2];
    for (size_t r = 0; r < 2; ++r) {
      inbox[r] = static_cast<uint64_t *>(fab_->alloc_mailbox(r, 2 * parity_words * sizeof(uint64_t), true));
      std::memset(inbox[r], 0, 2 * parity_words * sizeof(uint64_t));
      words_[r] = static_cast<uint32_t *>(fab_->alloc(r, 2 * sizeof(uint32_t)));
      fab_->compute(r).memset(words_[r], 0, 2 * sizeof(uint32_t)).wait_and_throw();
    }
    for (int r = 0; r < 2; ++r) {
      RankOf of{fab_.get(), {r, inbox[r], inbox[r ^ 1], words_[r], words_[r] + 1, parity_words, tp2_step_words(opt.max_rows, w->dims.E)}, 2, &gate_};
      ranks_[r] = std::make_unique<DeviceModel>(pack, w, opt, of);
    }
    DeviceModel::release_host_weights(*w, opt.dspark);
    worker_ = std::thread([this] { work(); });
  }
  ~Tp2Model() override {
    {
      std::lock_guard<std::mutex> lock(mu_);
      stop_ = true;
    }
    cv_.notify_all();
    worker_.join();
    try { drain(); } catch (const std::exception &e) {
      std::fprintf(stderr, "inkling2: final TP2 drain: %s\n", e.what());
    }
    ranks_[0].reset(), ranks_[1].reset();
    for (uint32_t *p : words_) if (p) fab_->release(p);
  }

  int vocab() const override { return ranks_[0]->vocab(); }
  int32_t eos() const override { return ranks_[0]->eos(); }
  int32_t pad() const override { return ranks_[0]->pad(); }
  int context() const override { return opt_.context; }
  int max_rows() const override { return opt_.max_rows; }
  const model::BasaltFile &pack() const override { return ranks_[0]->pack(); }
  void reset() override {
    drain();
    for (auto &r : ranks_)
      if (r->mail_error()) throw std::runtime_error("inkling2: a TP2 mailbox wait timed out (the ranks lost step)");
  }
  bool step_recorded() const override { return ranks_[0]->step_recorded(); }
  void drain() override {
    for (auto &r : ranks_) if (r) r->drain();
  }
  DraftShare draft_share() override { return ranks_[0]->draft_share(); }

  void forward(const int32_t *ids, int T, int64_t pos, float *logits, int n_out, Taps *taps) override {
    run(ids, T, pos, n_out, logits != nullptr, taps);
    if (n_out > 0 && logits) gather_logits(n_out, logits);
    else if (n_out > 0) pick(n_out);
  }
  void forward_retained(const int32_t *ids, int T, int64_t pos, int n_out, Taps *taps) override {
    run(ids, T, pos, n_out, false, taps);
    if (n_out > 0) pick(n_out);
  }
  void read_picks(int rows, int32_t *ids) override { std::copy_n(picks_.data(), rows, ids); }
  // Sampling after a retained step: the full rows. The ranks still hold their halves of the last step's logits on the card.
  void read_logits(int rows, float *out) override {
    for (int r = 0; r < 2; ++r) {
      DeviceModel &m = *ranks_[r];
      for (int t = 0; t < rows; ++t)
        m.queue().memcpy(out + static_cast<size_t>(t) * vocab() + m.vocab0(), m.rank_logits() + static_cast<size_t>(t) * m.vocab_rows(),
                         static_cast<size_t>(m.vocab_rows()) * sizeof(float));
      m.queue().wait_and_throw();
    }
    mask_pad(out, rows);
  }

 private:
  // Rank 1's thread: one job at a time, from run().
  void work() {
    std::unique_lock<std::mutex> lock(mu_);
    for (;;) {
      cv_.wait(lock, [this] { return stop_ || job_; });
      if (stop_) return;
      std::function<void()> job = std::move(job_);
      job_ = nullptr;
      lock.unlock();
      std::exception_ptr failed;
      try {
        job();
      } catch (...) {
        failed = std::current_exception();
      }
      lock.lock();
      failed1_ = failed;
      done_ = true;
      cv_.notify_all();
    }
  }
  void run(const int32_t *ids, int T, int64_t pos, int n_out, bool want_logits, Taps *taps) {
    gate_.reopen();  // before rank 1 can wake: both ranks are idle here
    {
      std::lock_guard<std::mutex> lock(mu_);
      job_ = [=, this] {
        try {
          ranks_[1]->forward_rank(ids, T, pos, n_out, want_logits, nullptr);
        } catch (...) {
          gate_.abandon();
          throw;
        }
      };
      done_ = false;
    }
    cv_.notify_all();
    std::exception_ptr failed0;
    try {
      ranks_[0]->forward_rank(ids, T, pos, n_out, want_logits, taps);
    } catch (...) {
      gate_.abandon();
      failed0 = std::current_exception();
    }
    std::exception_ptr failed1;
    {
      std::unique_lock<std::mutex> lock(mu_);
      cv_.wait(lock, [this] { return done_; });
      failed1 = failed1_;
    }
    if (failed0) std::rethrow_exception(failed0);
    if (failed1) std::rethrow_exception(failed1);
    for (auto &r : ranks_)
      if (r->mail_error()) throw std::runtime_error("inkling2: a TP2 mailbox wait timed out (the ranks lost step)");
  }
  void pick(int n_out) {
    picks_.resize(static_cast<size_t>(n_out));
    for (int t = 0; t < n_out; ++t)
      picks_[t] = static_cast<int32_t>(~static_cast<uint32_t>(std::max(ranks_[0]->rank_keys()[t], ranks_[1]->rank_keys()[t])));
  }
  void gather_logits(int n_out, float *logits) {
    for (const auto &r : ranks_)
      for (int t = 0; t < n_out; ++t)
        std::copy_n(r->rank_host_logits() + static_cast<size_t>(t) * r->vocab_rows(), r->vocab_rows(),
                    logits + static_cast<size_t>(t) * vocab() + r->vocab0());
  }

  ModelOptions opt_;
  l0::Loader loader_;
  std::unique_ptr<Fabric> fab_;
  Tp2Gate gate_;
  std::unique_ptr<DeviceModel> ranks_[2];
  uint32_t *words_[2] = {};
  std::vector<int32_t> picks_;
  std::thread worker_;  // rank 1
  std::mutex mu_;
  std::condition_variable cv_;
  std::function<void()> job_;
  bool done_ = false, stop_ = false;
  std::exception_ptr failed1_;
};

}  // namespace

std::unique_ptr<Model> Model::open(const std::string &basalt_path, const ModelOptions &opt) {
  if (opt.context < 1024) throw std::runtime_error("inkling2: the context takes 1,024 positions or more");
  if (opt.host_reference) return std::make_unique<HostModel>(basalt_path, opt);
  if (opt.tp == 2) return std::make_unique<Tp2Model>(basalt_path, opt);
  if (opt.tp != 1) throw std::runtime_error("inkling2: --tp takes 1 or 2");
  return std::make_unique<DeviceModel>(basalt_path, opt);
}

}  // namespace xenithium::arch::inkling2
