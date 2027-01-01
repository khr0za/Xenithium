// Xenithium · the live expert exchange beside the MoE CPU path.
//
// During decode, experts move between the cold set of an IqExpertStore (the GGUF map: the MoE CPU pool computes them)
// and its hot set (card blobs in VRAM), so that the hot set follows the traffic. Only the entering expert moves: the
// bytes of a cold expert are always in the map, so the leaving expert needs no copy.
//
// Model-neutral: the caller gives the slot and expert counts, top-k, the device tables (MoeWeights::blobs and ::cold,
// cold flag 2 = the CPU pool's) and the read counters (MoeScratch::hits). The store gives the blob sizes.
//
// One batch (at most `limit` exchanges, at most one in a slot) goes through four stages, one step boundary apart:
//   boundary k    score: the engine thread copies the read counters of step k into the scorer's buffer (one copy, no
//                 scan) and gives the snapshot to the scorer thread (ExchangeScorer, exchange_score.hpp). That thread
//                 counts the reads and runs the policy (model::Placement::add_counts and round) while step k+1 runs.
//   boundary k+1  choose: the scorer's result gives the exchanges; each takes a spare blob on each card (spare_take).
//                 The worker thread then asks the kernel to read the GGUF pages of both experts of each exchange
//                 (MADV_WILLNEED) and polls mincore() until they are in the page cache, for at most
//                 ExchangeOptions::read_ms. An exchange whose pages are not in the cache by then is skipped
//                 (Placement::undo with the next scoring job: a later round can choose it again, and the kernel
//                 continues the reads). For the others it maps the leaving expert's pages (prefetch: the CPU pool
//                 reads it next) and cuts the card blobs of the entering expert into pinned staging (gather).
//   boundary k+2  copy: when the worker is done, one copy_batch on the copy queue of each card. No wait.
//   boundary k+3  finish: when the copies are done on all cards, one table launch on the compute queue of each card
//                 (in order: it runs before step k+4), relocate in the store, the old blobs back to the spares.
// So an exchange chosen from the reads of step k is in the tables from step k+4 (a delay of 3; it was 2 while the
// engine thread scored, at 0.95-1.02 ms of each GLM decode step). A late stage stays where it is and the stages behind
// it wait. The tables did not change, so each step stays correct. A step without read counters adds no reads. The
// batches in flight continue.
//
// BATCH SIZE. A counted step can hold the rows of a full decode batch (B=16 with drafts: 16 to 64 rows). The counters
// add 1 for each expert that the step reads, whatever the number of rows, so an expert has one exchange at most. Such
// a step reads more experts of each slot than the top-k of one row, and `limit` exchanges per step then follow the
// traffic slowly. The batch grows with the reads (admit): `limit` for a 1-row step, in proportion above it, at most
// half of the store's spare blobs. A store with spares_for(limit) blobs keeps batches of `limit`. A store with
// spares_for(limit, true) blobs permits the larger ones.
//
// The store's full slab (IqExpertStore::full, glm53: every cold expert is in host memory). The exchange then reads
// nothing from the drive. The entering expert's card blobs come from its extent of the slab. The leaving expert's bytes
// come back from VRAM: the copy stage takes a spare extent (back_take; none free of pins: the exchange is dropped) and
// its copy batch also copies the leaving expert's card blobs from VRAM to pinned staging. When the copies are done,
// the worker writes that staging into the extent (back_fill), one more boundary. Then finish runs as above and makes
// the extent the leaving expert's place. So the leaving expert is in host memory before the tables change, and an
// exchange chosen from the reads of step k is in the tables from step k+5.
//
// Why each step is correct: a table entry points to a blob only after its copy is done on all cards. A
// copy writes only to a spare blob. A blob becomes a spare at a boundary, after the last step that read it. Both cards
// change their tables at the same boundary. The CPU pool reads only the map, which never changes.
//
// THREADS. The constructor, tick(), settle(), check_tables() and the destructor run on the engine thread, at a step
// boundary: the step before is complete on all cards and no CPU pool request is active (the thread rule of
// IqExpertStore). The worker thread calls only IqExpertStore::prefetch, gather, gather_cards, back_fill and drop. The
// scorer thread calls nothing of the store and nothing of the cards: it reads the snapshot and the placement copies of
// its job only (IqExpertStore::hot is the engine thread's).
//
// No GPU-side wait: the copies are polled with l0::Queue::done(). The sync mode and the destructor poll with a time
// bound (ExchangeOptions::sync_wait_ms).
//
// THE READ COUNTERS' COPY (ExchangeOptions::async_tick). tick() copied the counters (GLM: 48 KB) with a wait. With
// async_tick it starts the copy on card 0's compute queue into one of two pinned buffers and does not wait. The queue
// is in order, so the copy reads the counters of step k before a kernel of step k+1 changes them, and it is done when
// step k+1 is. Each buffer has its completion event and the scorer's tag (step, placement generation). The scorer's
// thread starts the job when the copy is done, so the stages keep their boundaries. A finish (it publishes a new
// placement) waits one boundary when the scorer needs counters that are still in flight
// (ExchangeScorer::can_publish; ExchangeStats::late_counters). The destructor stops the scorer and polls the events
// before it frees the buffers.
#pragma once

#include <array>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "xenithium/arch/common/exchange_score.hpp"

namespace xenithium {
class Fabric;
}

namespace xenithium::arch::common {

class IqExpertStore;

struct ExchangeOptions {
  bool on = false;
  int limit = 2;               // exchanges in one batch of a 1-row step, 0..8 (a step with more reads: ExpertExchange::
                               // admit). 0 = count only: the hit rate, no exchange, no spare blob
  double half_life = 64;       // score half-life in decode steps (PlacementOptions::per_step)
  double prior_tokens = 64;    // the ranking's weight at the start: prior_tokens x topk reads per slot
  double cache_gib = 4;        // page cache that the exchange keeps for experts in VRAM; 0 = no limit
  bool sync = false;           // test: the four stages in one boundary, each one waits (the scoring runs inline). The
                               // placement then depends on the tokens only (an exchange chosen after step k is in the
                               // tables from step k+1)
  int test_random = 0;         // test: in place of the policy, this many exchanges per decode step, at random among
                               // the experts that the step read (enter: a cold one; leave: a hot one of the same slot)
  uint64_t seed = 1;           // test_random
  int late_limit = 64;         // copies not done after this many boundaries: the exchange turns itself off
  int sync_wait_ms = 2000;     // host wait bound for the copies (sync mode, destructor) and for the page reads (sync mode)
  int read_ms = 25;            // worker: wait bound for the page reads of one batch (no sync mode). Keep it under one
                               // decode step, or the copy stage waits for the worker
  int worker_cpu = -1;         // CPU of the worker thread; the scorer thread takes the next one; -1 = not pinned
  bool async_tick = false;     // the read counters' copy is not waited (two pinned buffers). Not in sync mode. glm53
                               // sets it (XEN_XCHG_ASYNC_TICK=0: the waited copy)
};

// What the exchange changes and reads on the cards.
struct ExchangeTables {
  int slots = 0, experts = 0, topk = 0;
  int first = 0, end = 0;             // the store's slots are [first, end) of them (a PP2 stage); end 0 = slots
  int gap_first = 0, gap_end = 0;     // less these, which another stage has (IqStoreOptions::gap_first)
  bool mine(int m) const { return first <= m && m < end && (m < gap_first || m >= gap_end); }
  int owned() const { return end - first - (gap_end - gap_first); }
  std::vector<const uint8_t **> tab;  // [card] device [slots][experts]: hot = the card blob, cold = IqExpertStore::handle
  std::vector<uint8_t *> cold;        // [card] device [slots][experts]: 0 = hot, 2 = cold (the CPU pool's)
  uint32_t *hits = nullptr;           // card 0, device [slots][experts]: += 1 for each decode step that reads the expert,
                                      // whatever its rows (MoeScratch::hits; the model gives it to decode steps only)
  const std::vector<double> *rank = nullptr;  // [slots][experts]: the ranking of the hot set at load, or null
};

// steps, picks and hot_picks come from the scorer's results: without sync mode they are one decode step behind until
// ExpertExchange::settle.
struct ExchangeStats {
  int64_t steps = 0;                  // decode steps counted
  uint64_t picks = 0, hot_picks = 0;  // their picks (each expert once per step), and the picks of hot experts
  int64_t batches = 0, exchanges = 0; // done: in the tables of all cards
  int64_t held = 0;                   // the policy's exchanges over the batch size of their step (admit): not made
  int64_t dropped = 0;                // chosen, not done: no spare blob, pages not in the cache, or a failed prefetch
  int64_t skipped_cold = 0;           // of dropped: the pages were not in the page cache within read_ms
  int64_t late_worker = 0;            // boundaries where the copy stage waited for the worker
  int64_t late_copy = 0;              // boundaries where the finish stage waited for the copies
  int64_t page_drops = 0;             // experts in VRAM whose pages the worker dropped (cache_gib)
  int64_t late_score = 0;             // boundaries where a snapshot waited for the scorer
  int64_t late_counters = 0;          // async_tick: boundaries where the finish stage waited for the counters' copy
  int64_t rebased = 0, stale = 0;     // scorer results of an older placement generation; their exchanges dropped
  double tick_ms = 0;                 // engine thread, all ticks
  double worker_ms = 0, prefetch_ms = 0;  // worker thread: all its work, and the page reads part (wait + prefetch)
  double score_ms = 0;                // scorer thread, all jobs
  double hit_rate() const { return picks ? static_cast<double>(hot_picks) / static_cast<double>(picks) : 0.0; }
};

class ExpertExchange {
 public:
  static constexpr int kMaxLimit = 8;   // ExchangeOptions::limit
  static constexpr int kMaxBatch = 16;  // exchanges in one batch, whatever the reads of its step
  // Spare blobs for each blob size that IqStoreOptions::spares must give for `limit`: two batches hold spares at a time.
  // `wide`: enough for the larger batches of steps with many rows.
  static constexpr int spares_for(int limit, bool wide = false) {
    return 2 * (wide && limit > 0 ? (4 * limit < kMaxBatch ? 4 * limit : kMaxBatch) : limit);
  }
  // The exchanges to make after `steps` counted steps with `picks` reads (each expert once per step) over `slots`
  // slots: `limit` when a step reads top-k experts of each slot (1 row), in proportion above it, at most `most`.
  static constexpr int admit(int limit, int most, uint64_t picks, int64_t steps, int slots, int topk) {
    if (steps < 1 || slots < 1 || topk < 1 || most <= limit) return limit;
    const uint64_t one_row = static_cast<uint64_t>(steps) * static_cast<uint64_t>(slots) * static_cast<uint64_t>(topk);
    const uint64_t n = static_cast<uint64_t>(limit) * picks / one_row;
    return n <= static_cast<uint64_t>(limit) ? limit : n < static_cast<uint64_t>(most) ? static_cast<int>(n) : most;
  }

  // The store is loaded (with spares_for(o.limit) spares) and the tables hold its placement. Throws on a bad option.
  ExpertExchange(Fabric &fab, IqExpertStore &store, const ExchangeTables &t, const ExchangeOptions &o);
  ExpertExchange(const ExpertExchange &) = delete;
  ExpertExchange &operator=(const ExpertExchange &) = delete;
  // Stops the worker and the scorer and polls the copies (bound sync_wait_ms) before it frees the pinned memory.
  ~ExpertExchange();

  // At each step boundary, after the step of `rows` rows is complete on all cards.
  void tick(int rows);
  // The end of a run: the reads that the scorer still holds go to stats() (bound sync_wait_ms).
  void settle();

  bool on() const { return on_; }
  const std::string &off_reason() const { return off_reason_; }  // empty while on
  const ExchangeStats &stats() const { return st_; }
  std::string setup_line() const;  // "on: limit 2, ..." for the load log
  std::string stats_line() const;  // "hit rate 74.1 % (...), 1,020 exchanges, ..."
  // Reads the tables back from every card and compares them with the store's placement (hot: card_blob and flag 0;
  // cold: handle and flag 2). Returns the wrong entries (0 = all agree).
  int64_t check_tables();

 private:
  struct Move : ExchangeScorer::Swap {
    std::vector<uint8_t *> to;      // [card] the spare blob
    std::vector<uint8_t *> stage;   // [card] the pinned staging
    std::vector<uint8_t *> back;    // [card] full slab: the pinned staging of the leaving expert's card blobs
    int extent = -1;                // full slab: the leaving expert's extent (IqExpertStore::back_take)
    bool ok = true;                 // false: the pages were not in the cache in time, or the prefetch failed
    bool cold = false;              // the pages were not in the cache in time
  };
  struct Batch {
    std::vector<Move> moves;
    std::vector<std::pair<int, int>> drops;  // (slot, expert): pages to drop first (cache_gib)
    std::vector<uint8_t *> staging;          // wide_ x cards blobs of the largest stride (full slab: twice, the second
                                             // half for the leaving experts)
    bool backing = false;                    // full slab: the copies are done and the worker has the batch (fill_back)
    int age = 0;                             // boundaries in the copy stage
    double worker_ms = 0, prefetch_ms = 0;   // the worker's time on this batch
  };
  struct Entry {  // one table entry for the launch (by value: no host buffer to keep)
    uint32_t idx, flag;
    const uint8_t *ptr;
  };

  size_t idx(int m, int e) const { return static_cast<size_t>(m) * static_cast<size_t>(E_) + static_cast<size_t>(e); }
  struct Counters;  // async_tick: the two pinned buffers and their events
  bool may_finish();
  void choose();
  void read_score_stats();
  void run_worker_job(Batch &b);  // page reads + gather (worker thread; inline in sync mode)
  void fill_back(Batch &b);       // full slab: the leaving experts' staging -> their extents (the same thread)
  int64_t read_pages(int m, int e);  // GGUF pages of the expert not in the page cache; asks the kernel to read them
  bool start_copies(Batch &b);    // false: nothing left to copy
  bool copies_done();
  void finish(Batch &b);
  void drop_move(const Move &mv);
  void forget_pages(int m, int e);
  void turn_off(const std::string &why);
  void worker_main();

  Fabric &fab_;
  IqExpertStore &store_;
  ExchangeTables t_;
  ExchangeOptions o_;
  int M_ = 0, E_ = 0, C_ = 0;
  size_t max_stride_ = 0;
  int wide_ = 0;  // the largest batch: o_.limit, or more when the store has the spares (admit)
  bool on_ = false;
  std::string off_reason_;
  ExchangeStats st_;

  std::unique_ptr<Counters> dma_;          // null: the waited copy. Before score_: the scorer's thread reads it
  std::unique_ptr<ExchangeScorer> score_;  // the read counts, the policy, the target placement and its masks
  std::vector<ExchangeScorer::Swap> chosen_;  // the scorer's last result (choose)

  std::array<Batch, 2> batch_;            // the worker's and the copy stage's (they swap)
  Batch *work_ = nullptr;                 // in the worker stage (given to the worker), or null
  Batch *copy_ = nullptr;                 // in the copy stage, or null
  std::vector<void *> staging_mem_;

  std::vector<unsigned char> resident_;    // mincore buffer (worker thread)
  std::deque<std::pair<int, int>> cache_; // experts that entered VRAM, oldest first: their pages may be in the cache
  int64_t cache_bytes_ = 0;
  std::vector<std::pair<int, int>> pending_drops_;  // popped from cache_, for the next batch

  int mate_cpu_ = -1;  // the scorer's CPU, when it is not the worker's: a second gather thread (run_worker_job)
  std::thread worker_;
  std::mutex mu_;
  std::condition_variable cv_;
  Batch *job_ = nullptr;                  // given to the worker, not started
  std::atomic<bool> job_done_{false};
  Batch *back_ = nullptr;                 // full slab: given to the worker for fill_back, not started
  std::atomic<bool> back_done_{false};
  bool stop_ = false;
};

}  // namespace xenithium::arch::common
