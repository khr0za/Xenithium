// Changed by khr0za.
// Xenithium · the decode MoE's optional CPU path for cold experts. Host code only (xenithium_pack).
// Why: a cold expert lives in pinned host RAM and the card reads it over PCIe, while the host's own cores can read
// that RAM at the same time. With the path on, the decode route launch hands part of each layer's cold
// experts (MoeCpuOptions:pct) to a per-card host thread pool: it writes the step's activation rows and the experts'
// blobs and row masks into a mailbox in host memory and bumps a request number; the card runs the hot and the other
// cold experts meanwhile; a wait launch before the combine polls the pool's done word with uncached loads (the only GPU
// load that sees a host store inside a recorded graph) and copies the pool's y rows into the step's partials. On a
// timeout the wait launch computes those experts itself (same tiles as the GPU path) and switches the path off.
// Numerics: the pool computes each expert at the GPU path's rounding points (per 128-k group sum, x fp16 scale, the
// gate_up k-split parts summed in order, g / u / h bf16, the down parts summed in order, y fp32) but its in-group
// summation order is not the DPAS order and silu uses libm's expf: not bit-equal to the GPU path. A numerics change,
// off by default; which experts take the CPU path depends on the placement.
// Batch invariance: which unit computes a (row, expert) pair depends on that row's own routing only, never on
// the step's other rows: a fixed set of each layer's cold experts is the pool's (MoeWeights:cold == 2, chosen at load),
// and a row hands its pool experts over when it routes to at least MoeCpuLink:min_cold of them; an expert other rows
// need on the card stays on the card for those rows too (the wait launch writes only the pool's rows). A sequence's
// tokens are then the same alone and in any batch.
// ISAs: AVX-512 BF16 (vdpbf16ps on the blob's (k, k+1) nibble pairs through a 16-entry vpermw table) or AVX2 + FMA
// (fp32 FMAs). The library is built for generic x86-64; only these functions carry the ISA (target attributes), and
// they run only after detect said the CPU has it.
#pragma once

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <memory>
#include <mutex>
#include <cstddef>
#include <cstdint>
#include <string>
#include <thread>
#include <vector>

#include "xenithium/kernels/moe/moe_iq.hpp"  // IqBlobLayout, IqExpertView (the IQ path)
#include "xenithium/kernels/rows.hpp"  // RowRange, kStepRows32, kStepRows64
#include "xenithium/util/card_spans.hpp"


namespace xenithium::kernels {

enum class MoeCpuIsa { none = 0, avx2 = 1, avx512bf16 = 2 };
// The best ISA this CPU runs (cpuid); `want`: "auto" (the best), "avx512", "avx2" (that one or none).
MoeCpuIsa moe_cpu_detect(const std::string &want = "auto");
const char *moe_cpu_isa_name(MoeCpuIsa isa);
// Four pools on each of two sockets: `threads` for each pool, or fewer when the CPU mask of this process (taskset) has
// fewer cores. Without this limit the pools would take cores outside the mask. Another topology: `threads`.
int moe_cpu_fit_threads(int threads);
// A CPU of `socket` for a helper thread, with the next CPU free too: a core that the four pools do not use, else the
// second thread of one of their cores. Only CPUs in the mask. -1: none.
int moe_cpu_helper_cpu(int socket, int threads);

// Leave several single-job claims per worker for the uneven tail.
inline constexpr int moe_cpu_job_chunk(int remaining, int workers) {
  return remaining >= 8 * workers ? 4 : remaining >= 4 * workers ? 2 : 1;
}

inline RowRange moe_cpu_claim_jobs(std::atomic<int> &next, int total, int workers) {
  // A stale estimate can change the chunk size. Only fetch_add assigns jobs.
  const int remaining = total - next.load(std::memory_order_relaxed);
  if (remaining <= 0) return {total, total};
  const int count = moe_cpu_job_chunk(remaining, workers);
  const int first = next.fetch_add(count, std::memory_order_relaxed);
  if (first >= total) return {total, total};
  return {first, first + count < total ? first + count : total};
}

// A DeepSeek step can select six distinct experts per row.
inline constexpr int kMoeCpuRows = kStepRows64;
inline constexpr int kMoeCpuMax = 384;
static_assert(kMoeCpuRows == 64 && kMoeCpuMax == 6 * kMoeCpuRows);

inline constexpr uint64_t moe_cpu_mask(uint32_t lo, uint32_t hi) {
  return uint64_t{lo} | (uint64_t{hi} << 32);
}
inline constexpr uint64_t moe_cpu_valid_mask(int rows) {
  return rows >= kMoeCpuRows ? ~uint64_t{0} : rows <= 0 ? 0 : (uint64_t{1} << rows) - 1;
}

// The card publishes x and the expert list before req. The pool publishes
// y before done. Keep each polled word on its own cache line.
struct MoeCpuMail {
  uint32_t req;  // request number (a device counter: unique across graph replays)
  uint32_t pad0[15];
  uint32_t done;  // = req once y holds the request's rows
  uint32_t pad1[15];
  uint32_t timeouts;  // set by the card when a wait timed out (it computed those experts itself; the path is off)
  uint32_t pad3[15];
  int32_t n;  // CPU experts in this request
  int32_t rows;  // rows of the step (x rows [0, rows))
  int32_t row_pitch;  // GPU requests use 64. Legacy host callers supply 32-row buffers.
  int32_t pad2[13];
  uint32_t mask[kMoeCpuMax];  // per expert, rows 0..31
  uint64_t blob[kMoeCpuMax];  // per expert: its blob (pinned host)
  uint32_t mask_hi[kMoeCpuMax];  // rows 32..63, written only for wide requests

  int pitch() const { return row_pitch == kMoeCpuRows || rows > kStepRows32 ? kMoeCpuRows : kStepRows32; }
  uint64_t row_mask(int i) const {
    return moe_cpu_mask(mask[i], rows > kStepRows32 ? mask_hi[i] : 0u) & moe_cpu_valid_mask(rows);
  }
};
static_assert(offsetof(MoeCpuMail, done) == 64 && offsetof(MoeCpuMail, timeouts) == 128);
static_assert(offsetof(MoeCpuMail, mask) == 256 && sizeof(MoeCpuMail) == 256 + 16 * kMoeCpuMax);

// One card's blob shape (MoeShape:tp, per-card blobs) as the pool sees it.
struct MoeCpuShape {
  int hidden = 0;
  util::CardSpan span{};  // this card's span of the experts' intermediate columns (tp_blob.hpp): its h columns, whole 64-k halves
                          // (IQ: only span.len is read, the layouts place the card's part)
  int card = 0, cards = 1;  // IQ, the workers' cores and the reports: the global card, the cards that share an expert
  int gu_ks = 8, dn_ks = 2;  // the GPU path's k splits (the parts are summed in the same order)
  size_t gu_codes = 0, dn_codes = 0, gu_scales = 0, dn_scales = 0;  // MoeBlobLayout's offsets (moe_tp_layout of the span)
  // GGUF IQ experts (GLM): table [MoE slots] of layouts; null = the int4 path above. MoeCpuMail:blob[i] then holds a
  // handle (IqExpertStore:handle: bit 63 set, MoE slot in bits 32-62, expert in bits 0-31) and the pool asks `resolve`
  // for the bytes of this card's part. span.len = the layouts' inter_c().
  const IqBlobLayout *iq = nullptr;
  IqExpertView (*resolve)(void *ctx, uint64_t handle, int card) = nullptr;
  void *resolve_ctx = nullptr;
  // IQ, optional (null = off): called once with each decode request's handles, on the pool's thread just after its
  // workers start. It must not wait: the request's done word follows it (deepseek41: IqExpertStore::advise_cold hands
  // the list to the store's advise thread, a batch read-ahead before the workers' page faults reach the drive).
  void (*advise)(void *ctx, const uint64_t *handles, int n) = nullptr;
  void *advise_ctx = nullptr;
  // IQ, optional (null = resolve gives every view): a cache holds the cold experts (IqExpertStore's direct cache). `pin`
  // (ctx = resolve_ctx) gives the view and starts the read of an expert that the cache does not hold; it does not wait.
  // The pool pins every expert of a request before its workers start, the workers take the experts that are ready
  // first and wait for IqPin::ready before they read another one, and the pool gives each slot back (unpin) when the
  // request is done.
  IqPin (*pin)(void *ctx, uint64_t handle, int card) = nullptr;
  void (*unpin)(void *ctx, int slot) = nullptr;
  float act_clamp = 0.0f;  // h = silu(min(g, c)) clamp(u, -c, c); 0 = no clamp
};

// The expert math on one blob, for the rows set in `mask` (bit r -> x row r, y row r), with inter_c = span.len:
// gate_up tiles [t0, t1) of inter_c / 16: h[r][16 t + c] = bf16(silu(bf16 g) bf16 u), h row stride inter_c
// down tiles [t0, t1) of hidden / 16: y[r][16 t + c] (fp32), y row stride ldy
// x, h: bf16 bits. isa none = the scalar code (tests; same summation order as avx2).
void moe_cpu_gate_up(MoeCpuIsa isa, const MoeCpuShape &s, const uint8_t *blob, const uint16_t *x, int ldx, uint64_t mask, int t0, int t1, uint16_t *h);
void moe_cpu_down(MoeCpuIsa isa, const MoeCpuShape &s, const uint8_t *blob, const uint16_t *h, uint64_t mask, int t0, int t1, float *y, int ldy);

// The same jobs on one card's part of a GGUF IQ expert (moe_cpu_iq.cpp; types iq1_m, iq2_xxs, iq2_xs, iq2_s, iq3_xxs, iq3_s,
// iq4_xs, q6_k, q4_k, q3_k, mxfp4). Use native GGUF rows for CPU down, even when the device blob is compact.
// gate_up tiles [t0, t1) of inter_c / 16: h[r][16 t + c] = bf16(silu(min(g, c)) clamp(u, -c, c)), g and u bf16, row stride l.dn_k()
//   (with h_pad, the caller passes h + card x h_pad, and the other dn_k() - inter_c values of each row stay 0)
// down tiles [t0, t1) of hidden / 16: y[r][16 t + c] (fp32, this card's k part: dn_nb() native blocks), row stride ldy
// The dots take x and h as bf16 (no quantisation): the weights are exact bf16 integers, d x sub-scale an exact fp32 factor
// for each 16 weights, the sums fp32 (vdpbf16ps lanes). AVX2+FMA covers MXFP4, IQ3_XXS, IQ3_S and Q3_K.
// AVX-512 BF16 also needs VBMI. Unsupported combinations use the scalar lane model.
void moe_cpu_iq_gate_up(MoeCpuIsa isa, const IqBlobLayout &l, const IqExpertView &v, float act_clamp, const uint16_t *x, int ldx, uint32_t mask,
                        int t0, int t1, uint16_t *h);
void moe_cpu_iq_down(MoeCpuIsa isa, const IqBlobLayout &l, const IqExpertView &v, const uint16_t *h, uint32_t mask, int t0, int t1, float *y,
                     int ldy);

inline constexpr int kMoeCpuLateUs = 100000;  // MoeCpuPool::late counts the requests that took longer (a card waits past 100 ms)

// Row-list forms (any row count; the prompt group): x row xr[i] -> h row hr[i] -> y row yr[i]. A row's sums do not depend
// on the other rows, so these give the mask forms' bits. pf: the fast schedule's prefetch (IQ only; same sums).
void moe_cpu_gate_up_rows(MoeCpuIsa isa, const MoeCpuShape &s, const uint8_t *blob, const uint16_t *const *xr, int nr, int t0, int t1,
                          uint16_t *const *hr);
void moe_cpu_down_rows(MoeCpuIsa isa, const MoeCpuShape &s, const uint8_t *blob, const uint16_t *const *hr, int nr, int t0, int t1,
                       float *const *yr);
void moe_cpu_iq_gate_up_rows(MoeCpuIsa isa, const IqBlobLayout &l, const IqExpertView &v, float act_clamp, const uint16_t *const *xr, int nr,
                             int t0, int t1, uint16_t *const *hr, bool pf = false);
void moe_cpu_iq_down_rows(MoeCpuIsa isa, const IqBlobLayout &l, const IqExpertView &v, const uint16_t *const *hr, int nr, int t0, int t1,
                          float *const *yr, bool pf = false);

// The prompt group (XEN_PROMPT_GROUP): a prompt call runs layer by layer over a group of chunks (steps of up to
// kMoeCpuRows rows). For each chunk, the card's route launch writes the chunk's expert list into the chunk's own
// mailbox (mail[c]; no pool polls it) and the chunk's x rows into x (chunk c at rows [c x kMoeCpuRows, ...)).
// MoeCpuPool::run_group then computes each listed expert ONCE, with all its rows of all chunks, into the y store: a cold
// expert's weights are read once per group, not once per chunk. With serve_group on, the pool answers the card's
// requests for the same chunks (the same lists again, chunk 0 first) from the store; a request that does not match the
// next chunk's list is computed as before. Same bits as the per-chunk requests (the row-list forms).
struct MoeCpuGroup {
  int chunks = 0;  // set by the caller
  const MoeCpuMail *mail = nullptr;  // [chunks], host memory the card writes
  const uint16_t *x = nullptr;  // [chunks x kMoeCpuRows][hidden] bf16, host memory the card writes
  // The plan and the store (run_group fills them; the memory stays for the next layer)
  std::vector<uint64_t> handle;  // the group's experts (the mailbox words), in first-seen order
  std::vector<int> pair0;  // [experts + 1]: expert e's pairs (rows) are [pair0[e], pair0[e + 1])
  std::vector<const uint16_t *> xr;  // [pairs] the pair's x row
  std::vector<uint16_t *> hr;  // [pairs] its h row (in h): the down input (IQ: dn_k values)
  std::vector<uint16_t *> hg;  // [pairs] where gate_up writes it: hr + card x h_pad (DeepSeek), else hr
  std::vector<float *> yr;  // [pairs] its y row (in y)
  std::vector<int> chunk0;  // [chunks + 1]: chunk c's (slot, row) pairs in the mailbox's order are [chunk0[c], chunk0[c + 1])
  std::vector<int> at;  // [pairs, chunk order] -> the pair's row in the store
  std::vector<float> y;  // [pairs][hidden] fp32: the store
  std::vector<uint16_t> h;  // [pairs][inter_c] bf16
  std::vector<const IqBlobLayout *> lay;  // [experts] (IQ)
  std::vector<IqExpertView> view;  // [experts] (IQ)
  std::vector<const std::atomic<int> *> ready;  // [experts] (IQ, MoeCpuShape::pin): IqPin::ready
  std::vector<int> pin_slot, ord;  // [experts] IqPin::slot; the job order (the experts that were ready first)
  std::unique_ptr<std::atomic<int>[]> left;  // [experts] gate_up jobs not yet done
  int left_cap = 0;
  int experts() const { return static_cast<int>(handle.size()); }
  int pairs() const { return static_cast<int>(xr.size()); }
  size_t bytes() const {  // the host memory the plan and store hold now
    return y.capacity() * 4 + h.capacity() * 2 + (xr.capacity() + hr.capacity() + yr.capacity()) * 8 + at.capacity() * 4;
  }
};

// A prompt group's stream fill (IQ path): the pool's threads write the card blob (IqBlobLayout, this card's part) of each
// listed expert into ring slot i (at i x stride, pinned host), from the store's view (MoeCpuShape::resolve). The card then
// copies the ring into VRAM and computes the experts there (moe_rows_picks). Padding between sections is not written.
struct MoeCpuFill {
  int n = 0;  // experts (at most kMoeCpuMax)
  const uint64_t *handle = nullptr;  // [n] the mailbox words (IqExpertStore handles)
  uint8_t *ring = nullptr;
  size_t stride = 0;  // >= every listed expert's IqBlobLayout::bytes
};

inline constexpr int kMoeCpuSlowUs = 3000;  // MoeCpuPool::slow counts the requests that took longer

struct MoeCpuOptions {
  MoeCpuIsa isa = MoeCpuIsa::none;
  int threads = 8;  // per card, the poller included
  int first_core = -1;  // -1 unpinned. Default TP8 AVX2 groups can be spread over two NUMA nodes (moe_cpu.cpp).
  int pct = 70;  // percent of a layer's cold experts in the pool's set (informational: the set is MoeWeights:cold)
  int min_rows = 1;  // steps with fewer rows keep every cold expert on the card
  int timeout_ms = 500;  // the card's wait bound per layer before it computes the experts itself
  int spin_us = 20000;  // the pool spins this long after a request before it naps (latency vs idle CPU)
  int stall_us = 0;  // tests: the pool sleeps this long per request (exercises the timeout path)
};

// A card's pool: `threads` threads; thread 0 polls the mailbox, all of them compute (gate_up jobs, a barrier, down
// jobs; jobs = (expert, 16-column tile) pairs taken from a shared counter). Host buffers (x, y, the mailbox) are given
// by the caller: pinned host USM the card reads and writes.
// Work stealing (env XEN_MOE_CPU_STEAL=1, default off; the default schedule only, not XEN_MOE_CPU_FAST): a pool thread
// that loses its core to another process while it holds a job holds up the phase, and so the step, until the scheduler
// gives the core back (many ms for a nice-10 thread against a nice-0 one). With the switch on, each job computes into the
// thread's own scratch and then claims the job (a CAS on the job's state, tagged with the request's generation); only the
// winner writes h / y and counts the job. A thread with no new job left recomputes a job that another thread took more
// than XEN_MOE_CPU_STEAL_US (30) us ago and has not finished. A thread that comes back after its request ended sees a
// new tag and drops its result; the poller does not wait for such threads before it reuses a request slot. Same tiles and
// sums: the same bits as the switch off. A busy core under thread 0 (the poller) is not covered.
class MoeCpuPool {
 public:
  MoeCpuPool(const MoeCpuShape &s, const MoeCpuOptions &o, MoeCpuMail *mail, const uint16_t *x, float *y);
  ~MoeCpuPool();
  MoeCpuPool(const MoeCpuPool &) = delete;
  MoeCpuPool &operator=(const MoeCpuPool &) = delete;

  uint64_t served() const { return served_.load(std::memory_order_relaxed); }
  uint64_t experts() const { return experts_.load(std::memory_order_relaxed); }
  // Rows of the served experts (the bits of their request masks): the picks the pool computed. Both counts move before
  // a request's done word: after a step is complete on the card, they hold all of the step's requests.
  uint64_t row_picks() const { return row_picks_.load(std::memory_order_relaxed); }
  double busy_us() const { return static_cast<double>(busy_ns_.load(std::memory_order_relaxed)) * 1e-3; }
  double max_us() const { return static_cast<double>(max_ns_.load(std::memory_order_relaxed)) * 1e-3; }  // the longest request
  uint64_t slow() const { return slow_.load(std::memory_order_relaxed); }
  uint64_t late() const { return late_.load(std::memory_order_relaxed); }  // requests above kMoeCpuLateUs
  // The longest request since the last call, and a reset: the step code calls it once for each step (a drive read of a
  // cold expert outside the page cache shows here).
  double take_step_max_us() { return static_cast<double>(step_max_ns_.exchange(0, std::memory_order_relaxed)) * 1e-3; }
  bool steal() const { return steal_; }  // XEN_MOE_CPU_STEAL=1 is in force
  uint64_t stolen() const { return stolen_.load(std::memory_order_relaxed); }  // jobs a helper finished first (work stealing)
  // The mask type selects the per-expert output pitch, even for a short step.
  void run_once(int n, int rows, const uint32_t *mask, const uint8_t *const *blob);
  void run_once(int n, int rows, const uint32_t *mask, const uint64_t *blob);  // the mailbox words as given (IQ: handles)
  void run_once(int n, int rows, const uint64_t *mask, const uint64_t *blob);  // 64-row buffers
  // The prompt group (MoeCpuGroup): plans g on the calling thread, then the pool's threads compute every expert of it
  // into g's store; waits at most timeout_ms, then throws (the pool leaves the group first: jobs are short).
  // Call it while no request of the card is in flight.
  void run_group(MoeCpuGroup &g, int timeout_ms);
  // Serve the card's next requests from g's store, chunk 0 first; null = off. Set it while no request is in flight.
  void serve_group(const MoeCpuGroup *g);
  // The stream fill (MoeCpuFill; IQ path only): start_fill returns at once (f must stay valid until wait_fill returns);
  // wait_fill waits at most timeout_ms, then throws (the pool skips the jobs left first). One fill at a time, and no
  // run_group meanwhile.
  void start_fill(const MoeCpuFill &f);
  void wait_fill(int timeout_ms);
  uint64_t fill_blobs() const { return fill_blobs_.load(std::memory_order_relaxed); }
  double fill_us() const { return static_cast<double>(fill_ns_.load(std::memory_order_relaxed)) * 1e-3; }  // the pool's fill time
  uint64_t group_runs() const { return group_runs_.load(std::memory_order_relaxed); }
  uint64_t group_pairs() const { return group_pairs_.load(std::memory_order_relaxed); }  // (row, expert) pairs computed in groups
  double group_us() const { return static_cast<double>(group_ns_.load(std::memory_order_relaxed)) * 1e-3; }
  uint64_t group_served() const { return group_served_.load(std::memory_order_relaxed); }  // requests answered from a store
  uint64_t group_missed() const { return group_missed_.load(std::memory_order_relaxed); }  // requests that did not match it

 private:
  // One request; two of them (by the generation's parity) so a worker that is still leaving request G - 1 never reads
  // a slot thread 0 is filling for G + 1 (`users` counts the workers inside a slot).
  struct Req {
    int n = 0;
    int gu_width = 16;  // output columns per tile. Native AVX2 can use 12 for a balanced TP8 gate.
    MoeCpuGroup *group = nullptr;  // a prompt group's compute (run_group): jobs over g's experts; left_dn counts its jobs
    const MoeCpuFill *fill = nullptr;  // a stream fill (start_fill): kFillJobs jobs per expert; left_dn counts them
    int y_pitch = kMoeCpuRows;
    uint64_t mask[kMoeCpuMax] = {};
    const uint8_t *blob[kMoeCpuMax] = {};
    const IqBlobLayout *lay[kMoeCpuMax] = {};  // IQ path: the expert's layout and this card's part (resolve)
    IqExpertView view[kMoeCpuMax] = {};
    const std::atomic<int> *ready[kMoeCpuMax] = {};  // MoeCpuShape::pin: IqPin::ready (null: in place)
    int pin_slot[kMoeCpuMax] = {};
    int ord[kMoeCpuMax] = {};  // job order -> expert: the experts that were ready at the pin first
    alignas(64) std::atomic<int> next_gu{0};
    alignas(64) std::atomic<int> next_dn{0};
    alignas(64) std::atomic<int> left_gu{0};
    alignas(64) std::atomic<int> left_dn{0};
    alignas(64) std::atomic<int> users{0};
    alignas(64) std::atomic<int> left_e[kMoeCpuMax];  // fast schedule: expert e's gate_up jobs not yet done
    // Work stealing: per job (gate_up jobs, then down jobs) the state (generation << 2 | 0 free, 1 taken, 2 done) and
    // the time it was taken (steady clock ns). Allocated only with the switch on.
    std::unique_ptr<std::atomic<uint32_t>[]> st;
    std::unique_ptr<std::atomic<int64_t>[]> ts;
  };
  void worker(int t);
  void wake_idle();
  void compute(Req &q, uint32_t g);
  void compute_fast(Req &q);  // per-expert gates for local AVX2 or XEN_MOE_CPU_FAST=1
  void compute_pinned(Req &q);  // MoeCpuShape::pin (not with work stealing): see moe_cpu.cpp
  void compute_steal(Req &q, uint32_t g);  // XEN_MOE_CPU_STEAL=1: see the class comment
  bool steal_job(Req &q, uint32_t g, int j);  // computes job j into scratch; true = this thread won the claim
  void serve(uint32_t r);  // thread 0: one request of the mailbox
  void run_request(int n, int rows, const uint64_t *mask, const uint64_t *blob, int pitch);
  void count_request(const uint64_t *mask, int n);  // thread 0: experts_ and row_picks_, before the request's done word
  // Thread 0: the views of n handles (pin when the shape has one, else resolve), and the job order.
  void views(const uint64_t *handle, int n, const IqBlobLayout **lay, IqExpertView *view, const std::atomic<int> **ready, int *slot, int *ord);
  void unpin(const int *slot, int n);
  // A worker, before it reads an expert: waits for the cache's read. false: the pool stops or `abort` is set.
  bool wait_ready(const std::atomic<int> *ready, const std::atomic<bool> *abort = nullptr) const;
  void compute_group(Req &q);
  void serve_group_compute(MoeCpuGroup &g);  // thread 0: one run_group
  void serve_fill(const MoeCpuFill &f);  // thread 0: one start_fill
  void fill(Req &q);
  bool serve_from_group(uint32_t r);  // thread 0: request r from the serve group's store (false: no match)
  void run(Req &q, uint32_t g) { q.fill ? fill(q) : q.group ? compute_group(q) : compute(q, g); }
  MoeCpuShape s_;
  MoeCpuOptions o_;
  MoeCpuMail *mail_;
  const uint16_t *x_;
  // Default DeepSeek AVX2 page-cache schedule. First touch on the
  // pinned poller, copy each live mailbox row once before publishing.
  std::unique_ptr<uint16_t[]> local_x_;
  float *y_;
  std::vector<std::thread> th_;
  std::vector<uint16_t> h_;  // [kMoeCpuMax][kMoeCpuRows][hs_]
  int hs_ = 0, hoff_ = 0;  // h row stride (IQ: IqBlobLayout::dn_k, else inter_c), this card's offset in a row (card x h_pad)
  Req req_[2];
  uint32_t seen0_ = 0;  // the mailbox's request number when the pool started
  bool fast_ = false;  // the fast schedule (env XEN_MOE_CPU_FAST=1; IQ path only)
  bool steal_ = false;  // work stealing (env XEN_MOE_CPU_STEAL=1; not with fast_)
  int64_t steal_ns_ = 30000;  // env XEN_MOE_CPU_STEAL_US: a job taken this long ago and not done may be recomputed
  std::atomic<uint64_t> stolen_{0};
  int gu_job_ = 1, dn_job_ = 4, lead_ = 2048;  // fast schedule: tiles per gate_up / down job, lead-in bytes per stream
  std::vector<int> pin_;  // env XEN_MOE_CPU_PIN<card> (a core list): thread t on pin_[t], threads = its size
  alignas(64) std::atomic<MoeCpuGroup *> group_job_{nullptr};  // run_group -> thread 0
  alignas(64) std::atomic<uint32_t> group_seq_{0}, group_done_{0};
  alignas(64) std::atomic<bool> group_abort_{false};
  alignas(64) std::atomic<const MoeCpuFill *> fill_job_{nullptr};  // start_fill -> thread 0
  alignas(64) std::atomic<uint32_t> fill_seq_{0}, fill_done_{0};
  std::chrono::steady_clock::time_point fill_t0_{};
  std::atomic<uint64_t> fill_blobs_{0}, fill_ns_{0};
  std::atomic<const MoeCpuGroup *> serve_g_{nullptr};
  std::atomic<int> serve_c_{0};  // the next chunk serve_g_ answers
  std::atomic<uint64_t> group_runs_{0}, group_pairs_{0}, group_ns_{0}, group_served_{0}, group_missed_{0};
  alignas(64) std::atomic<uint32_t> gen_{0};
  alignas(64) std::atomic<bool> stop_{false};
  alignas(64) std::atomic<int> parked_{0};
  std::mutex idle_mutex_;
  std::condition_variable idle_cv_;
  // Poller only. Keep the shutdown breakdown separate from served(),
  // which also counts requests answered by the prompt group's store.
  struct MailStats {
    uint64_t calls = 0, experts = 0, scalar = 0, slow = 0, ns = 0, max_ns = 0;
  };
  MailStats widths_[3];  // one row, two to four, more than four
  std::atomic<uint64_t> row_picks_{0};
  std::atomic<uint64_t> served_{0}, experts_{0}, busy_ns_{0}, max_ns_{0}, slow_{0}, late_{0}, step_max_ns_{0};
};

}  // namespace xenithium:kernels
