// Xenithium · the live expert exchange beside the MoE CPU path: see arch/common/exchange.hpp.
#include "xenithium/arch/common/exchange.hpp"

#include <pthread.h>
#include <sched.h>
#include <sys/mman.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <thread>

#include <sycl/sycl.hpp>

#include "xenithium/arch/common/iq_expert_store.hpp"
#include "xenithium/rt/fabric.hpp"

namespace xenithium::arch::common {

namespace {

using clk = std::chrono::steady_clock;
double ms_since(clk::time_point t0) { return std::chrono::duration<double, std::milli>(clk::now() - t0).count(); }

constexpr double kGiB = 1073741824.0;
constexpr uint8_t kColdFlag = 2;  // MoeWeights::cold: the CPU pool computes it

struct Span {
  uintptr_t lo, hi;  // page-aligned start, end
};

// The GGUF bytes of an expert, all cards: its gate rows, up rows and down rows (three ranges in the map).
std::array<Span, 3> gguf_spans(const IqExpertStore &s, int m, int e) {
  static const uintptr_t page = static_cast<uintptr_t>(::sysconf(_SC_PAGESIZE));
  const auto &l = s.layout(m);
  const auto v = s.cold_view(m, e, 0);
  const size_t gu = static_cast<size_t>(l.inter) * static_cast<size_t>(l.gu_row_bytes());
  const size_t dn = static_cast<size_t>(l.hidden) * v.dn_stride;
  const auto span = [](const uint8_t *p, size_t n) {
    const auto a = reinterpret_cast<uintptr_t>(p);
    return Span{a & ~(page - 1), a + n};
  };
  return {span(v.gate, gu), span(v.up, gu), span(v.down, dn)};
}

void pin_thread(int cpu) {  // the calling thread
  cpu_set_t set;
  CPU_ZERO(&set);
  CPU_SET(cpu, &set);
  pthread_setaffinity_np(pthread_self(), sizeof set, &set);
}

bool event_done(const sycl::event &e) {
  return e.get_info<sycl::info::event::command_execution_status>() == sycl::info::event_command_status::complete;
}

}  // namespace

// async_tick. ev[b] is the last copy into buf[b]. The engine thread writes ev[b] for the buffer that the scorer fills;
// the scorer's thread reads the event of its job's buffer. These are never the same buffer (exchange_score.hpp).
struct ExpertExchange::Counters {
  uint32_t *buf[2] = {nullptr, nullptr};
  sycl::event ev[2];
};

ExpertExchange::ExpertExchange(Fabric &fab, IqExpertStore &store, const ExchangeTables &t, const ExchangeOptions &o)
    : fab_(fab), store_(store), t_(t), o_(o), M_(t.slots), E_(t.experts), C_(store.cards()) {
  if (o.limit < 0 || o.limit > kMaxLimit) throw std::invalid_argument("expert exchange: limit 0.." + std::to_string(kMaxLimit));
  if (M_ < 1 || E_ < 1 || t.topk < 1) throw std::invalid_argument("expert exchange: slots, experts and topk must be > 0");
  if (static_cast<int>(t.tab.size()) != C_ || static_cast<int>(t.cold.size()) != C_ || !t.hits)
    throw std::invalid_argument("expert exchange: a table and a cold-flag array for each card, and the read counters");
  if (t_.end == 0) t_.end = M_;
  if (t_.first < 0 || t_.first >= t_.end || t_.end > M_) throw std::invalid_argument("expert exchange: bad slot range");
  if (store.host_mode()) throw std::invalid_argument("expert exchange: the store is in host mode");
  if (o.read_ms < 0) throw std::invalid_argument("expert exchange: read_ms >= 0");
  if (o.test_random < 0 || o.test_random > o.limit) throw std::invalid_argument("expert exchange: test_random 0..limit");
  const size_t n = static_cast<size_t>(M_) * static_cast<size_t>(E_);
  std::vector<uint8_t> hot(n, 0);
  // Slots of another stage have no blob here: they stay cold, get no reads and are never chosen.
  for (int m = t_.first; m < t_.end; ++m) {
    if (!t_.mine(m)) continue;
    max_stride_ = std::max(max_stride_, store.layout(m).stride);
    for (int e = 0; e < E_; ++e) hot[idx(m, e)] = store.hot(m, e) ? 1 : 0;
  }
  if (o.limit > 0 && store.spares_free() < spares_for(o.limit)) throw std::invalid_argument("expert exchange: the store has fewer spare blobs than spares_for(limit)");
  // two batches hold spares at a time, and a slot takes the blobs of its own size: the size with the fewest decides
  wide_ = o.limit;
  if (o.limit > 0 && !o.sync && o.test_random == 0) {
    int spares = 2 * kMaxBatch;
    for (int m = t_.first; m < t_.end; ++m)
      if (t_.mine(m)) spares = std::min(spares, store.spares_free(static_cast<int64_t>(store.layout(m).stride)));
    wide_ = std::max(o.limit, spares / 2);
  }
  std::vector<uint32_t> seen(n);
  fab.compute(0).memcpy(seen.data(), t.hits, n * 4).wait();
  ExchangeScoreOptions so;
  so.limit = wide_, so.half_life = o.half_life, so.prior_reads = o.prior_tokens * t.topk;
  so.test_random = o.test_random, so.seed = o.seed;
  // the scorer on the CPU after the worker's when there is one: a gather or back_fill batch then does not delay a score
  const int hw = static_cast<int>(std::thread::hardware_concurrency());
  so.async = !o.sync, so.cpu = o.worker_cpu >= 0 && o.worker_cpu + 1 < hw ? o.worker_cpu + 1 : o.worker_cpu;
  mate_cpu_ = so.cpu != o.worker_cpu ? so.cpu : -1;
  score_ = std::make_unique<ExchangeScorer>(M_, E_, std::move(hot), t.rank, so, seen.data());
  if (o.async_tick && !o.sync) {
    dma_ = std::make_unique<Counters>();
    for (auto &b : dma_->buf) {
      b = static_cast<uint32_t *>(fab.alloc_host(n * 4));
      std::memset(b, 0, n * 4);
    }
    Counters *d = dma_.get();
    score_->use_buffers(d->buf[0], d->buf[1], [d](int b) { return event_done(d->ev[b]); });
  }
  if (o.limit > 0) {
    for (Batch &b : batch_)
      for (int i = 0; i < (store.full() ? 2 : 1) * wide_ * C_; ++i) {
        void *p = fab.alloc_host(max_stride_);
        staging_mem_.push_back(p);
        b.staging.push_back(static_cast<uint8_t *>(p));
      }
    if (!o.sync) worker_ = std::thread([this] { worker_main(); });
  }
  on_ = true;
}

ExpertExchange::~ExpertExchange() {
  if (worker_.joinable()) {
    {
      std::lock_guard<std::mutex> lk(mu_);
      stop_ = true;
    }
    cv_.notify_all();
    worker_.join();
  }
  if (dma_) {
    // the scorer's thread reads the buffers, and a copy may still write to them: stop the one, poll the other
    score_.reset();
    const auto t0 = clk::now();
    auto done = [&] { return event_done(dma_->ev[0]) && event_done(dma_->ev[1]); };
    while (!done() && ms_since(t0) < o_.sync_wait_ms) std::this_thread::sleep_for(std::chrono::microseconds(200));
    if (done()) {
      for (uint32_t *b : dma_->buf) fab_.release(b);
    } else {
      std::fprintf(stderr, "expert exchange: the read counters' copy is not done after %d ms at exit; its pinned buffers are not freed\n", o_.sync_wait_ms);
    }
  }
  // a copy may still write from the staging: free it only when every copy queue is done
  const auto t0 = clk::now();
  while (!copies_done() && ms_since(t0) < o_.sync_wait_ms) std::this_thread::sleep_for(std::chrono::microseconds(200));
  if (!copies_done()) {
    std::fprintf(stderr, "expert exchange: copies not done after %d ms at exit; the pinned staging is not freed\n", o_.sync_wait_ms);
    return;
  }
  for (void *p : staging_mem_) fab_.release(p);
}

// ---- the stages ------------------------------------------------------------------------------------------------------

void ExpertExchange::tick(int rows) {
  if (!on_) return;
  const auto t0 = clk::now();
  // The reads of the step that just ran (card 0's counters; decode steps only) belong to the placement of that step:
  // the snapshot comes before this boundary's finish stage. One copy and no scan here: the scorer counts them.
  if (rows == 1 && dma_) {
    uint32_t *dst = score_->begin_snapshot(true);  // no wait: the queue is in order, the scorer's thread sees the event
    dma_->ev[score_->fill()] = fab_.compute(0).memcpy(dst, t_.hits, score_->counters() * 4);
  } else if (rows == 1) {
    fab_.compute(0).memcpy(score_->begin_snapshot(), t_.hits, score_->counters() * 4).wait();
  }
  if (o_.sync) {
    score_->submit();  // inline
    choose();
    if (work_) {
      run_worker_job(*work_);
      Batch *b = work_;
      work_ = nullptr;
      st_.worker_ms += b->worker_ms, st_.prefetch_ms += b->prefetch_ms;
      if (start_copies(*b)) {
        const auto tc = clk::now();
        while (!copies_done()) {
          if (ms_since(tc) > o_.sync_wait_ms) {
            copy_ = b;
            turn_off("copies not done after " + std::to_string(o_.sync_wait_ms) + " ms (sync mode)");
            st_.tick_ms += ms_since(t0);
            return;
          }
          std::this_thread::sleep_for(std::chrono::microseconds(50));
        }
        if (store_.full()) fill_back(*b), st_.worker_ms += b->worker_ms;
        finish(*b);
      }
    }
  } else {
    // 1. finish: the copy stage's batch, when its copies are done on all cards (full slab: the worker then writes the
    //    leaving experts' bytes into their extents, and the finish is one boundary later)
    if (copy_ && copy_->backing) {
      if (!back_done_.load(std::memory_order_acquire)) {
        ++st_.late_worker;
      } else if (may_finish()) {
        st_.worker_ms += copy_->worker_ms;
        finish(*copy_);
        copy_ = nullptr;
      }
    } else if (copy_) {
      if (copies_done() && store_.full()) {
        copy_->backing = true;
        back_done_.store(false, std::memory_order_release);
        {
          std::lock_guard<std::mutex> lk(mu_);
          back_ = copy_;
        }
        cv_.notify_one();
      } else if (copies_done()) {
        if (may_finish()) {
          finish(*copy_);
          copy_ = nullptr;
        }
      } else {
        ++st_.late_copy;
        if (++copy_->age > o_.late_limit) {
          turn_off("copies not done after " + std::to_string(o_.late_limit) + " boundaries");
          st_.tick_ms += ms_since(t0);
          return;
        }
      }
    }
    // 2. copy: the worker's batch, when the worker is done and the copy stage is free
    if (work_ && job_done_.load(std::memory_order_acquire)) {
      if (!copy_) {
        Batch *b = work_;
        work_ = nullptr;
        st_.worker_ms += b->worker_ms, st_.prefetch_ms += b->prefetch_ms;
        if (start_copies(*b)) copy_ = b;
      }
    } else if (work_) {
      ++st_.late_worker;
    }
    // 3. choose: the scorer's result of the last snapshot, when it is there: a new batch for the worker
    choose();
    // 4. score: the snapshot to the scorer, with the masks that stages 1-3 left
    score_->submit();
  }
  st_.tick_ms += ms_since(t0);
}

// A finish publishes a new placement, and the scorer then needs the counters of the snapshot that it fills, unless
// stages 3 and 4 of this boundary give that snapshot to the scorer. False: the counters are in flight and the snapshot
// waits, so the finish waits one boundary (the tables did not change: each step stays correct).
bool ExpertExchange::may_finish() {
  if (score_->can_publish()) return true;
  ++st_.late_counters;
  return false;
}

void ExpertExchange::read_score_stats() {
  const auto &s = score_->stats();
  st_.steps = s.steps, st_.picks = s.picks, st_.hot_picks = s.hot_picks;
  st_.late_score = s.late, st_.rebased = s.rebased, st_.stale = s.stale, st_.score_ms = s.ms;
}

void ExpertExchange::settle() {
  score_->settle(o_.sync_wait_ms);
  read_score_stats();
}

// The scorer's result, when it has one: the exchanges of its round (the round also decays the scores, so the scorer
// runs it for every snapshot). While the worker is still busy they are rejected: no new batch this step.
void ExpertExchange::choose() {
  const int64_t steps0 = score_->stats().steps;
  const uint64_t picks0 = score_->stats().picks;
  if (!score_->take(chosen_)) return;
  read_score_stats();
  if (chosen_.empty()) return;
  if (work_) {
    for (const auto &w : chosen_) score_->reject(w);
    return;
  }
  // The result has the largest gains first. The ones over the batch size of this step go back to the policy.
  const auto most = static_cast<size_t>(admit(o_.limit, wide_, st_.picks - picks0, st_.steps - steps0, t_.owned(), t_.topk));
  for (; chosen_.size() > most; chosen_.pop_back(), ++st_.held) score_->reject(chosen_.back());
  Batch *b = &batch_[0] == copy_ ? &batch_[1] : &batch_[0];
  b->moves.clear();
  b->drops.clear();
  b->age = 0;
  b->worker_ms = b->prefetch_ms = 0;
  for (const auto &w : chosen_) {
    Move x;
    static_cast<ExchangeScorer::Swap &>(x) = w;
    x.to.assign(static_cast<size_t>(C_), nullptr);
    if (!store_.spare_take(x.m, x.to.data())) {
      score_->reject(w);
      ++st_.dropped;
      continue;
    }
    x.stage.assign(static_cast<size_t>(C_), nullptr);
    for (int c = 0; c < C_; ++c) x.stage[static_cast<size_t>(c)] = b->staging[b->moves.size() * static_cast<size_t>(C_) + static_cast<size_t>(c)];
    score_->accept(w);
    forget_pages(x.m, x.out);  // its pages are needed again: never drop them
    b->moves.push_back(std::move(x));
  }
  if (b->moves.empty()) return;
  b->drops.swap(pending_drops_);
  work_ = b;
  if (o_.sync) return;  // tick runs the job inline
  job_done_.store(false, std::memory_order_release);
  {
    std::lock_guard<std::mutex> lk(mu_);
    job_ = b;
  }
  cv_.notify_one();
}

// The GGUF pages of the expert not in the page cache (mincore), and MADV_WILLNEED for each 128 KiB piece that has
// one. One MADV_WILLNEED call reads at most max(read_ahead_kb, max_sectors_kb) of its range (the kernel caps it, often
// at 128 KiB on NVMe: one 3 MiB call then reads 32 of 768 pages), so the pieces are of that size, and their reads all
// run at once. A piece's read can be lost (the drive's queue is full): the next call gives it again. 30 MiB in 12 ranges
// are all in the cache 6-8 ms after the first call.
int64_t ExpertExchange::read_pages(int m, int e) {
  static const uintptr_t page = static_cast<uintptr_t>(::sysconf(_SC_PAGESIZE));
  constexpr uintptr_t kPiece = 128 * 1024;
  int64_t out = 0;
  for (const Span &r : gguf_spans(store_, m, e)) {
    const size_t n = (r.hi - r.lo + page - 1) / page;
    resident_.resize(std::max(resident_.size(), n));
    if (::mincore(reinterpret_cast<void *>(r.lo), r.hi - r.lo, resident_.data()) != 0) return static_cast<int64_t>(n);
    for (uintptr_t a = r.lo; a < r.hi; a += kPiece) {
      const size_t i0 = (a - r.lo) / page, i1 = std::min(n, i0 + kPiece / page);
      int64_t miss = 0;
      for (size_t i = i0; i < i1; ++i) miss += (resident_[i] & 1) ? 0 : 1;
      if (miss > 0) ::madvise(reinterpret_cast<void *>(a), std::min(kPiece, r.hi - a), MADV_WILLNEED);
      out += miss;
    }
  }
  return out;
}

// Worker thread (inline in sync mode): drop the pages over the cache limit; get the pages of both experts of each
// exchange into the page cache (the reads of all exchanges at once, so the drive gets large requests), or skip the
// exchange at the time bound; map the leaving experts' pages; cut the entering experts' card blobs into the staging.
// Only store calls that read the manifest and the map.
void ExpertExchange::run_worker_job(Batch &b) {
  const auto t0 = clk::now();
  if (store_.direct()) {
    // The store's direct cache holds the cold experts, and the page cache holds none: no page drop, no read through the
    // map. The entering expert comes from the cache or from an O_DIRECT read; the leaving one is read into the cache
    // (full slab: the entering one is always in the slab, and the leaving one comes back from VRAM, start_copies).
    std::atomic<size_t> next{0};
    auto gather = [&] {
      for (size_t i; (i = next.fetch_add(1)) < b.moves.size();) {
        Move &x = b.moves[i];
        x.cold = false;
        x.ok = store_.gather_cards(x.m, x.in, x.stage.data());
        if (x.ok && !store_.full()) store_.prefetch(x.m, x.out);
      }
    };
    // Every entering expert is in memory (mirror, full slab): the scorer's CPU, almost idle, cuts half of them. One
    // thread needs 64 ms for 8 experts on 4 cards, more than a decode step, and the next batch waits for it.
    std::thread mate;
    if (!o_.sync && mate_cpu_ >= 0 && b.moves.size() > 1 && (store_.mirror() || store_.full()))
      mate = std::thread([&] {
        pin_thread(mate_cpu_);
        gather();
      });
    gather();
    if (mate.joinable()) mate.join();
    b.prefetch_ms = 0;
    b.worker_ms = ms_since(t0);
    return;
  }
  for (const auto &[m, e] : b.drops) store_.drop(m, e);
  const auto tp = clk::now();
  bool waiting = false;
  for (Move &x : b.moves) {
    x.cold = read_pages(x.m, x.out) + read_pages(x.m, x.in) > 0;
    waiting = waiting || x.cold;
  }
  const double bound = o_.sync ? o_.sync_wait_ms : o_.read_ms;
  while (waiting && ms_since(tp) < bound) {
    std::this_thread::sleep_for(std::chrono::microseconds(500));
    waiting = false;
    for (Move &x : b.moves) {
      if (x.cold) x.cold = read_pages(x.m, x.out) + read_pages(x.m, x.in) > 0;
      waiting = waiting || x.cold;
    }
  }
  b.prefetch_ms = ms_since(tp);
  for (Move &x : b.moves) {
    x.ok = !x.cold && store_.prefetch(x.m, x.out);
    if (!x.ok) continue;
    for (int c = 0; c < C_; ++c) store_.gather(x.m, x.in, c, x.stage[static_cast<size_t>(c)]);
  }
  b.worker_ms = ms_since(t0);
}

// Worker thread (inline in sync mode), full slab: the copies are done, so the staging holds the leaving experts' card
// blobs as they are in VRAM. They go into the experts' extents as GGUF bytes.
void ExpertExchange::fill_back(Batch &b) {
  const auto t0 = clk::now();
  for (const Move &x : b.moves) store_.back_fill(x.m, x.out, x.extent, x.back.data());
  b.worker_ms = ms_since(t0);
}

void ExpertExchange::worker_main() {
  if (o_.worker_cpu >= 0) pin_thread(o_.worker_cpu);
  for (;;) {
    Batch *b = nullptr, *back = nullptr;
    {
      std::unique_lock<std::mutex> lk(mu_);
      cv_.wait(lk, [this] { return stop_ || job_ != nullptr || back_ != nullptr; });
      if (stop_) return;
      if (back_ != nullptr) back = back_, back_ = nullptr;  // first: a finish waits for it
      else b = job_, job_ = nullptr;
    }
    if (back != nullptr) {
      fill_back(*back);
      back_done_.store(true, std::memory_order_release);
      continue;
    }
    run_worker_job(*b);
    job_done_.store(true, std::memory_order_release);
  }
}

bool ExpertExchange::start_copies(Batch &b) {
  std::vector<Move> keep;
  for (Move &x : b.moves) {
    // full slab: a spare extent for the leaving expert (none free of pins: no exchange), and the staging of its card blobs
    if (x.ok && store_.full() && (x.extent = store_.back_take(x.m)) < 0) x.ok = false;
    if (x.ok) {
      for (int c = 0; c < C_ && store_.full(); ++c)
        x.back.push_back(b.staging[(static_cast<size_t>(wide_) + keep.size()) * static_cast<size_t>(C_) + static_cast<size_t>(c)]);
      keep.push_back(std::move(x));
      continue;
    }
    st_.skipped_cold += x.cold ? 1 : 0;
    drop_move(x);
  }
  b.moves.swap(keep);
  if (b.moves.empty()) return false;
  for (int c = 0; c < C_; ++c) {
    std::vector<l0::Queue::CopyOp> ops;
    for (const Move &x : b.moves) {
      ops.push_back({x.to[static_cast<size_t>(c)], x.stage[static_cast<size_t>(c)], store_.layout(x.m).stride});
      if (x.extent >= 0)  // the leaving expert is hot until finish: its card blob, VRAM -> staging
        ops.push_back({x.back[static_cast<size_t>(c)], store_.card_blob(x.m, x.out, c), store_.layout(x.m).stride});
    }
    fab_.copy(static_cast<size_t>(c)).copy_batch(ops, false);
  }
  b.age = 0;
  b.backing = false;
  return true;
}

bool ExpertExchange::copies_done() {
  for (int c = 0; c < C_; ++c)
    if (!fab_.copy(static_cast<size_t>(c)).done()) return false;
  return true;
}

// The copies are done on all cards: the tables change on every card's compute queue (before the next step), the store
// follows, the leaving experts' blobs become spares. No step runs now, and the last step that read those blobs is done.
void ExpertExchange::finish(Batch &b) {
  std::vector<std::array<Entry, 2 * kMaxBatch>> ent(static_cast<size_t>(C_));
  int n = 0;
  std::vector<uint8_t *> old(static_cast<size_t>(C_));
  for (const Move &x : b.moves) {
    store_.relocate(x.m, x.in, x.to.data(), true);
    for (int c = 0; c < C_; ++c) old[static_cast<size_t>(c)] = const_cast<uint8_t *>(store_.card_blob(x.m, x.out, c));
    store_.relocate(x.m, x.out, nullptr, false, x.extent);
    store_.spare_put(x.m, old.data());
    const auto hin = static_cast<uint32_t>(idx(x.m, x.in)), hout = static_cast<uint32_t>(idx(x.m, x.out));
    for (int c = 0; c < C_; ++c) {
      auto &ec = ent[static_cast<size_t>(c)];
      ec[static_cast<size_t>(n)] = {hin, 0u, x.to[static_cast<size_t>(c)]};
      ec[static_cast<size_t>(n) + 1] = {hout, kColdFlag, reinterpret_cast<const uint8_t *>(IqExpertStore::handle(x.m, x.out))};
    }
    n += 2;
    score_->published(x);
    // the entering expert's pages (read by the gather) are not needed now; the leaving expert's are
    cache_.emplace_back(x.m, x.in);
    cache_bytes_ += static_cast<int64_t>(store_.layout(x.m).bytes) * C_;
  }
  for (int c = 0; c < C_; ++c) {
    const uint8_t **tab = t_.tab[static_cast<size_t>(c)];
    uint8_t *cold = t_.cold[static_cast<size_t>(c)];
    const std::array<Entry, 2 * kMaxBatch> e = ent[static_cast<size_t>(c)];
    fab_.compute(static_cast<size_t>(c)).parallel_for(sycl::range<1>(static_cast<size_t>(n)), [=](sycl::id<1> i) {
      tab[e[i].idx] = e[i].ptr;
      cold[e[i].idx] = static_cast<uint8_t>(e[i].flag);
    });
  }
  st_.exchanges += static_cast<int64_t>(b.moves.size());
  ++st_.batches;
  const int64_t limit = static_cast<int64_t>(o_.cache_gib * kGiB);
  while (limit > 0 && cache_bytes_ > limit && !cache_.empty()) {
    const auto [m, e] = cache_.front();
    cache_.pop_front();
    cache_bytes_ -= static_cast<int64_t>(store_.layout(m).bytes) * C_;
    pending_drops_.emplace_back(m, e);
    ++st_.page_drops;
  }
  b.moves.clear();
}

// A chosen exchange that cannot be made: the policy, the target and the masks as before; the spare back.
void ExpertExchange::drop_move(const Move &x) {
  score_->dropped(x);
  store_.spare_put(x.m, x.to.data());
  ++st_.dropped;
}

// An expert that leaves VRAM: its pages must stay in the cache, so it leaves the drop lists.
void ExpertExchange::forget_pages(int m, int e) {
  const auto me = std::make_pair(m, e);
  const auto it = std::find(cache_.begin(), cache_.end(), me);
  if (it != cache_.end()) {
    cache_.erase(it);
    cache_bytes_ -= static_cast<int64_t>(store_.layout(m).bytes) * C_;
  }
  pending_drops_.erase(std::remove(pending_drops_.begin(), pending_drops_.end(), me), pending_drops_.end());
}

// The tables did not change for a batch that is not finished, so they stay valid. The batches in flight are left as
// they are (their spares are not given back).
void ExpertExchange::turn_off(const std::string &why) {
  on_ = false;
  off_reason_ = why;
  std::fprintf(stderr, "expert exchange: off: %s\n", why.c_str());
}

// ---- reports ---------------------------------------------------------------------------------------------------------

std::string ExpertExchange::setup_line() const {
  char b[768];
  if (o_.limit == 0) {
    std::snprintf(b, sizeof b, "on, count only (limit 0): the hit rate of the decode steps, no exchange; counted %s", o_.sync ? "inline" : "on the scorer thread");
    return b;
  }
  std::snprintf(b, sizeof b,
                "on: limit %d per 1-row step (at most %d for a step with more reads), %s, %d spare blobs for each blob size per card (store), staging %.0f MB pinned, half-life %.0f steps, "
                "prior %.0f reads per slot, page cache for experts in VRAM %s, page reads bound %d ms per batch, scoring %s, worker %s",
                o_.limit, wide_, o_.test_random ? ("TEST: " + std::to_string(o_.test_random) + " random exchanges per step").c_str() : "policy model::Placement",
                2 * wide_, static_cast<double>(staging_mem_.size() * max_stride_) / 1e6, o_.half_life, o_.prior_tokens * t_.topk,
                o_.cache_gib > 0 ? (std::to_string(o_.cache_gib).substr(0, 4) + " GiB").c_str() : "no limit", o_.sync ? o_.sync_wait_ms : o_.read_ms,
                o_.sync ? "inline" : dma_ ? "on its own thread (an exchange is in the tables 3 steps after its reads; the read counters' copy is not waited)"
                                          : "on its own thread (an exchange is in the tables 3 steps after its reads)",
                o_.sync ? "inline (SYNC mode: an exchange is in the tables at the next step)" : (o_.worker_cpu >= 0 ? ("on CPU " + std::to_string(o_.worker_cpu)).c_str() : "not pinned"));
  return b;
}

std::string ExpertExchange::stats_line() const {
  char b[1024];
  const auto &s = st_;
  const double slot_steps = s.steps ? static_cast<double>(s.steps) * t_.owned() : 1.0;
  std::snprintf(b, sizeof b,
                "hit rate %.4f (%llu of %llu picks hot, %lld decode steps; per slot and step %.2f unique experts, %.2f cold); %lld exchanges in %lld batches, %lld over the batch size, %lld dropped (%lld: pages not in the cache "
                "in %d ms); late: worker %lld, copies %lld, counters %lld boundaries; page drops %lld; host %.3f ms per step, worker %.2f ms per batch (wait for "
                "the page cache %.2f), scorer %.3f ms per step off the step path (%lld snapshots waited; %lld results re-based on a newer placement, %lld of their exchanges "
                "dropped)%s%s",
                s.hit_rate(), static_cast<unsigned long long>(s.hot_picks), static_cast<unsigned long long>(s.picks), static_cast<long long>(s.steps),
                static_cast<double>(s.picks) / slot_steps, static_cast<double>(s.picks - s.hot_picks) / slot_steps,
                static_cast<long long>(s.exchanges), static_cast<long long>(s.batches), static_cast<long long>(s.held), static_cast<long long>(s.dropped),
                static_cast<long long>(s.skipped_cold), o_.sync ? o_.sync_wait_ms : o_.read_ms, static_cast<long long>(s.late_worker),
                static_cast<long long>(s.late_copy), static_cast<long long>(s.late_counters), static_cast<long long>(s.page_drops), s.steps ? s.tick_ms / static_cast<double>(s.steps) : 0.0,
                s.batches ? s.worker_ms / static_cast<double>(s.batches) : 0.0, s.batches ? s.prefetch_ms / static_cast<double>(s.batches) : 0.0,
                s.steps ? s.score_ms / static_cast<double>(s.steps) : 0.0, static_cast<long long>(s.late_score), static_cast<long long>(s.rebased),
                static_cast<long long>(s.stale),
                on_ ? "" : "; OFF: ", on_ ? "" : off_reason_.c_str());
  return store_.full() ? std::string(b) + "; " + store_.full_line() : std::string(b);
}

int64_t ExpertExchange::check_tables() {
  const size_t n = static_cast<size_t>(M_) * static_cast<size_t>(E_);
  int64_t bad = 0;
  std::vector<const uint8_t *> tab(n);
  std::vector<uint8_t> cold(n);
  for (int c = 0; c < C_; ++c) {
    auto &q = fab_.compute(static_cast<size_t>(c));
    q.memcpy(tab.data(), t_.tab[static_cast<size_t>(c)], n * sizeof(void *));
    q.memcpy(cold.data(), t_.cold[static_cast<size_t>(c)], n).wait();
    for (int m = t_.first; m < t_.end; ++m)
      for (int e = 0; e < E_ && t_.mine(m); ++e) {
        const size_t i = idx(m, e);
        const bool ok = store_.hot(m, e) ? tab[i] == store_.card_blob(m, e, c) && cold[i] == 0
                                         : tab[i] == reinterpret_cast<const uint8_t *>(IqExpertStore::handle(m, e)) && cold[i] == kColdFlag;
        bad += ok ? 0 : 1;
      }
  }
  return bad;
}

}  // namespace xenithium::arch::common
