// Xenithium · the expert exchange's scoring, off the step path (arch/common/exchange.hpp). Host only: no card, no store.
//
// Why: counting a step's reads and scoring the placement scans every (slot, expert) counter (GLM: 12,096) two times
// and sorts each slot. On the engine thread that was 0.95-1.02 ms of every decode step (measured with GLM UD-IQ4_XS).
//
// The engine thread copies the cards' read counters into the scorer's buffer (begin_snapshot: no scan) and gives the
// snapshot to the scorer (submit). The scorer's thread makes one job of it: the reads since the last snapshot go to the
// hit statistics and to the policy (model::Placement::add_counts), and the policy's round gives the exchanges. The
// engine thread takes the result at a later step boundary (take) and starts the exchanges (accept), or not (reject).
//
// PLACEMENT GENERATION. The scorer keeps the engine's view of the placement: the target (hot now + entries in flight -
// exits in flight), the masks of the exchanges in flight, and the placement that the cards' tables hold. accept,
// published and dropped change it, and each change is one generation. A job carries copies of what it reads (the
// placement of its step for the hit rate, the masks for the round) and the generation of those copies. take() compares
// that generation with the current one. When they differ, the result is re-based: each of its exchanges is checked
// against the current target and masks, and one that does not hold is dropped (the policy's flags go back with the
// next job). So an exchange computed against an older placement is never applied as it is.
//
// THREADS. Every public function runs on the engine thread. The scorer's thread reads only its job (the snapshot's
// buffer and the copies) and owns the policy, the counters of the last snapshot and the random generator. With
// ExchangeScoreOptions::async false, submit() runs the job inline (the exchange's sync mode: the result depends on the
// counters only).
//
// A COPY THAT IS NOT WAITED (use_buffers, begin_snapshot(true)). The caller owns the two snapshot buffers (pinned
// memory) and starts the copy of the counters into the buffer of begin_snapshot(true) without a wait. Each buffer has
// a tag: the 1-row step and the placement generation of its last copy, and "in flight" until the copy is seen done
// (the caller's `landed` test). Three rules keep every result the same as with a waited copy:
//   - the scorer's thread starts a job only after the copy into the job's buffer is done;
//   - published() needs the counters of the snapshot being filled when that snapshot waits for the scorer (it then
//     gets one more step). While they are in flight, can_publish() is false and the caller publishes one boundary
//     later. When the snapshot goes to the scorer at this boundary, published() needs no counter;
//   - a buffer is written again only as the snapshot being filled: never while a job reads it.
#pragma once

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <random>
#include <thread>
#include <vector>

namespace xenithium::model {
class Placement;
}

namespace xenithium::arch::common {

struct ExchangeScoreOptions {
  int limit = 2;           // exchanges in one result at most, one in a slot; 0 = count only
  double half_life = 64;   // score half-life in jobs (model::PlacementOptions::per_step)
  double prior_reads = 0;  // the ranking's weight at the start, reads per slot
  int test_random = 0;     // > 0: no policy; this many exchanges per job, at random among the experts that the step read
  uint64_t seed = 1;       // test_random
  bool async = true;       // false: submit() scores inline
  int cpu = -1;            // CPU of the scorer's thread; -1 = not pinned
};

class ExchangeScorer {
 public:
  struct Swap {
    int m = 0, in = 0, out = 0;  // slot, entering expert, leaving expert
    double gain = 0;             // model::Placement::Swap::gain
  };
  struct Stats {
    int64_t steps = 0;                  // 1-row steps of the results taken
    uint64_t picks = 0, hot_picks = 0;  // their reads, and the reads of experts that the cards' tables held at the step
    int64_t jobs = 0;                   // results taken
    int64_t late = 0;                   // submit() calls that found the scorer at work: the snapshot waited
    int64_t rebased = 0;                // results of an older placement generation
    int64_t stale = 0;                  // their exchanges that did not hold against the current placement (dropped)
    double ms = 0;                      // the scorer's time, all jobs
  };
  struct SnapTag {
    uint64_t step = 0;    // the 1-row step of the buffer's last copy, counted from 1; 0 = no copy
    uint64_t gen = 0;     // the placement generation at that step
    bool flying = false;  // the copy was started without a wait and is not seen done
  };

  // hot: [slots][experts] flags, the placement at the start. prior: [slots][experts] counts (the ranking), or null.
  // counters: [slots][experts] the read counters now (the first snapshot counts from them), or null = all 0.
  ExchangeScorer(int slots, int experts, std::vector<uint8_t> hot, const std::vector<double> *prior, const ExchangeScoreOptions &o,
                 const uint32_t *counters = nullptr);
  ExchangeScorer(const ExchangeScorer &) = delete;
  ExchangeScorer &operator=(const ExchangeScorer &) = delete;
  ~ExchangeScorer();

  size_t counters() const { return target_.size(); }  // slots x experts
  // Before the first begin_snapshot: the caller's two buffers ([slots][experts] each, all 0) take the place of the
  // scorer's, and landed(b) says if the last copy that the caller started into buffer b is done. landed runs on the
  // engine thread for the buffer being filled, and on the scorer's thread for the buffer of its job.
  void use_buffers(uint32_t *b0, uint32_t *b1, std::function<bool(int)> landed);
  // After a 1-row step, before the published() calls of its boundary: the buffer ([slots][experts]) that the caller
  // now fills with the read counters. The snapshot belongs to the placement as it is at this call. A snapshot that
  // still waits for the scorer is written again, with one more step; the reads of each of its steps still count
  // against the placement of that step (stats().hot_picks stays exact).
  // in_flight (use_buffers only): the caller starts the copy into the buffer and does not wait for it.
  uint32_t *begin_snapshot(bool in_flight = false);
  int fill() const { return fill_; }                    // the buffer of the last begin_snapshot, until submit() takes it
  const SnapTag &tag(int b) const { return tag_[b]; }
  // Before the published() calls of a boundary. False: the counters of the snapshot being filled are in flight and
  // the snapshot waits for the scorer, so a publication now would lose the reads' placement: publish at a later
  // boundary. True with a copy in flight means that the take() and submit() of this boundary give the snapshot to the
  // scorer (no job is with it, or its result is ready): the caller must call both after its published() calls.
  bool can_publish();
  // After the boundary's accept / reject / published / dropped calls: the snapshot goes to the scorer with the masks as
  // they are now. Nothing happens without a snapshot, or while the result of the last job is not taken.
  void submit();
  // The result of the last job, when the scorer is done with it: its reads go to stats(), `out` gets its exchanges
  // (re-based when the placement generation changed). The caller accepts or rejects each of them before any other
  // placement change. False: no result is ready (`out` is empty).
  bool take(std::vector<Swap> &out);
  void accept(const Swap &w);     // the caller starts the exchange
  void reject(const Swap &w);     // the caller does not start it
  void published(const Swap &w);  // an accepted exchange is in the cards' tables
  void dropped(const Swap &w);    // an accepted exchange was not made
  // The end of a run: waits at most wait_ms for the job in flight, scores a snapshot that waits, and takes the reads
  // of both into stats(). Their exchanges are rejected.
  void settle(int wait_ms);

  const Stats &stats() const { return st_; }
  uint64_t generation() const { return gen_; }
  bool target(int m, int e) const { return target_[idx(m, e)] != 0; }
  std::thread::id scored_on() const { return scored_on_; }  // the thread of the last job taken (tests)

 private:
  struct Fix {
    uint32_t i, count;  // an expert whose placement changed between two steps of one snapshot; its counter then
    bool was_hot;
  };
  struct Job {
    const uint32_t *counts = nullptr;         // the snapshot
    int buf = 0;                              // its buffer
    bool flying = false;                      // its copy was in flight at submit: the job starts when it is done
    const std::vector<uint8_t> *hot = nullptr;  // the cards' placement at the snapshot's step
    std::vector<uint8_t> target, no_enter, no_leave;  // copies at submit (target: test_random only)
    std::vector<Swap> undo;                   // exchanges of earlier results that were not made
    std::vector<Fix> fix;
    int steps = 0;
    uint64_t gen = 0;
    std::vector<Swap> swaps;                  // the result
    uint64_t picks = 0, hot_picks = 0;
    double ms = 0;
    std::thread::id thread;
  };
  size_t idx(int m, int e) const { return static_cast<size_t>(m) * static_cast<size_t>(E_) + static_cast<size_t>(e); }
  bool holds(const Swap &w) const;
  bool wait_landed(const Job &j);
  void score(Job &j);
  void choose_random(Job &j);
  void thread_main();

  ExchangeScoreOptions o_;
  int M_ = 0, E_ = 0;
  // the engine thread's
  std::vector<uint8_t> target_, no_enter_, no_leave_, placed_;
  uint64_t gen_ = 0;
  std::vector<Swap> undo_;            // for the next job
  std::vector<uint32_t> counts_[2];   // the snapshot being filled (fill_) and the one of the job in flight
  uint32_t *buf_[2] = {nullptr, nullptr};  // counts_, or the caller's (use_buffers)
  SnapTag tag_[2];
  std::function<bool(int)> landed_;   // use_buffers
  uint64_t snap_no_ = 0;              // begin_snapshot calls
  std::vector<uint8_t> hot_[2];       // placed_ at each snapshot
  int fill_ = 0, snap_steps_ = 0;     // snap_steps_ > 0: counts_[fill_] holds a snapshot of that many steps
  std::vector<Fix> fix_, new_fix_;    // of the snapshot being filled; of the published() calls since its last step
  bool busy_ = false;                 // a job is with the scorer, or its result is not taken
  Stats st_;
  std::thread::id scored_on_;
  Job job_;                           // the engine thread's while !busy_ or done_; else the scorer's
  // the scorer's
  std::unique_ptr<model::Placement> pl_;  // null: count only or test_random
  std::vector<uint32_t> seen_, last_;     // the counters at the last snapshot; the reads of the last job
  std::vector<double> delta_;
  std::mt19937_64 rng_;

  std::thread thread_;
  std::mutex mu_;
  std::condition_variable cv_;
  bool go_ = false, stop_ = false;
  std::atomic<bool> done_{false};
  std::atomic<bool> quit_{false};     // the destructor: a job that waits for its copy stops
};

}  // namespace xenithium::arch::common
