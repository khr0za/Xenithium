// Xenithium · DeepSeek-V4.1-Flash's serving backend (arch deepseek41): TP2, TP4 or TP8, 1..16 slots (serve.cpp).
//
// This header also holds the parts the host test drives without a card (tests/test_deepseek41_serve.cpp):
//   check_options   the server options this arch takes, and the refusals of the others
//   exchange_limit  the live expert exchange's switches (--expert-exchange, XEN_EXCHANGE_LIMIT)
//   StepAdapter     core::StepModel over the device model. Every row goes through the decode entries: a prefill call
//                   runs in steps of up to Model::step_rows_cap rows (32) of one sequence, a decode step carries one row
//                   of each sequence that decodes (Model::step_slots). Optional batched DSpark, no prefix cache, no KV pool (each
//                   slot owns a whole context). Greedy requests read the device picks. Sampling, penalties and logprobs
//                   read the logits on the host (core::Sampler).
// StepAdapter is a template, so that the test can use a fake model. M has these members, as deepseek41::Model has them:
//   int64_t capacity() const;  const Config &config() const (with .vocab);  int step_rows_cap() const;
//   void begin_sequence();  void step(const int32_t *tokens, int rows);
//   std::vector<int32_t> tokens(int rows);  void logits(int rows, std::vector<float> &out);   // [rows][vocab]
// A model of several sequences also has: int slots() const;  begin_sequence(int slot);  step(tokens, rows, slot);
//   void step_slots(const int *slot, const int32_t *tokens, int n);   // row r = slot[r]'s next token
// Optional: prompt(tokens, n, all_heads, each) handles grouped and eager prompts and skips unused projections.
// Optional: bool recover_after_pool_timeout(int wait_ms): after a call threw on a CPU-pool timeout, true = the model is
// idle and ready for a fresh sequence. The engine then ends the request with an error and the server goes on.
#pragma once

#include <algorithm>
#include <chrono>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <functional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "xenithium/arch/common/iq_expert_store.hpp"
#include "xenithium/arch/deepseek41/prefix_cache.hpp"
#include "../../../../src/arch/deepseek41/dspark_schedule.hpp"
#include "../../../../src/arch/deepseek41/pp2_tp4.hpp"
#include "xenithium/core/batch_engine.hpp"
#include "xenithium/core/step_model.hpp"
#include "xenithium/serve/backend.hpp"

namespace xenithium::arch::deepseek41 {

serve::BackendEntry serve_entry();

constexpr int kStepRowsDefault = 32;  // default step rows when --step-rows is unset
constexpr int kStepRowsCap = 64;      // maximum rows a decode/verify step may carry (R <= 64 CSA/MoE/mHC)
constexpr int kExchangeMaxLimit = 8;  // common::ExpertExchange::kMaxLimit
constexpr int kExchangeDefaultLimit = 2;
constexpr int kRecoverWaitMs = 10000;  // the most a recovery waits for the CPU pools' late jobs
constexpr int kServeMaxSlots = 16;     // deepseek41::kMaxSlots (serve.cpp asserts it)

// The settings that check_options passes on to the model.
struct ServeSettings {
  std::string dspark_path;
  int step_rows = kStepRowsDefault;
  int slots = 1;                 // --slots, at most kServeMaxSlots: sequences that decode in one step
  std::string moe_cpu = "auto";  // the cold experts need the pool: --moe-cpu off is taken as auto
};

// The hot-expert ranking the load reads: XEN_HOT_RANK_FILE (`env`; a ranking under test, e.g. a new capture of the
// probe's --save-rank-decode) in place of --hot-rank (the model's own file, which stays as it is).
inline std::string rank_file(const std::string &hot_rank, const char *env) { return env != nullptr && env[0] != '\0' ? std::string(env) : hot_rank; }

// The rule each refusal of this arch's serve code names (serve::OptionError).
inline const settings::Rule &option_rule() {
  static const settings::Rule r{.id = "deepseek41.options", .kind = settings::RuleKind::refuses, .why = "an option arch deepseek41 does not take",
                                .stage = settings::Stage::settings, .backend_checked = true};
  return r;
}

// Throws serve::OptionError for a setting this arch cannot honour.
inline ServeSettings check_options(const serve::Options &o) {
  if (o.hot > 0)
    throw serve::OptionError(option_rule(),"--hot " + std::to_string(o.hot) + ": arch deepseek41 takes no hot-expert count. The hot experts fill the free VRAM less --reserve GIB");
  if (!o.drafter_model.empty())
    throw serve::OptionError(option_rule(), "deepseek41 DSpark uses --mtp dspark or --mtp DIR");
  if (o.vision != 0) throw serve::OptionError(option_rule(),"--vision 1: arch deepseek41 has no vision tower");
  ServeSettings s;
  s.slots = std::clamp(o.slots, 1, kServeMaxSlots);
  // Preserve kStepRowsDefault (32) when --step-rows is unset on small/bare runs,
  // and unlock kStepRowsCap (64) automatically for multi-slot DSpark (B > 4).
  const int default_step_rows = (!o.mtp.empty() && s.slots > 4) ? kStepRowsCap : kStepRowsDefault;
  s.step_rows = o.step_rows_or(default_step_rows);
  if (s.step_rows < 1 || s.step_rows > kStepRowsCap)
    throw serve::OptionError(option_rule(),"--step-rows " + std::to_string(o.step_rows) + ": arch deepseek41 steps carry 1.." + std::to_string(kStepRowsCap) + " rows");
  if (!o.mtp.empty()) {
    if (s.step_rows < 2)
      throw serve::OptionError(option_rule(), "deepseek41 DSpark needs at least two step rows");
    const std::filesystem::path dir = o.mtp == "dspark" ? o.model_dir : o.mtp;
    if (std::filesystem::is_directory(dir)) {
      // Directory iteration order varies. Prefer the last filename so
      // the 1214 pack wins over 1017 if both sidecars are installed.
      for (const auto &entry : std::filesystem::directory_iterator(dir)) {
        const auto name = entry.path().filename().string();
        if (name.starts_with("dspark-") && name.ends_with(".gguf") && entry.is_regular_file())
          s.dspark_path = std::max(s.dspark_path, entry.path().string());
      }
    }
    if (s.dspark_path.empty())
      throw serve::OptionError(option_rule(), "deepseek41 DSpark needs a dspark-*.gguf file in " + dir.string());
  }
  // --moe-cpu-pct, --moe-cpu-min-cold and --moe-cpu-min-rows do not apply: no kernel reads a cold expert, so the CPU
  // pool computes every one.
  if (!o.moe_cpu_cores.empty())
    throw serve::OptionError(option_rule(),"--moe-cpu-cores: arch deepseek41 places its CPU pools itself (card c on cores c x --moe-cpu-threads and up)");
  if (!o.hot_rank.empty() && !std::filesystem::is_regular_file(o.hot_rank))
    throw serve::OptionError(option_rule(),"--hot-rank " + o.hot_rank + ": no such file. Arch deepseek41 reads the ranking at load and records none while serving");
  if (o.moe_cpu != "off") s.moe_cpu = o.moe_cpu;
  return s;
}

// The live expert exchange from --expert-exchange (on|off, XEN_EXPERT_EXCHANGE through start-server.sh) and the value of
// XEN_EXCHANGE_LIMIT (nullptr or "" = the default 2). -1 = off (--expert-exchange off or XEN_EXCHANGE_LIMIT=0). 1..8 =
// exchanges per step.
inline int exchange_limit(const std::string &expert_exchange, const char *limit_env) {
  if (expert_exchange == "off") return -1;
  if (expert_exchange != "on") throw serve::OptionError(option_rule(),"--expert-exchange " + expert_exchange + ": on or off");
  if (limit_env == nullptr || limit_env[0] == '\0') return kExchangeDefaultLimit;
  char *end = nullptr;
  const long n = std::strtol(limit_env, &end, 10);
  if (*end != '\0' || n < 0 || n > kExchangeMaxLimit)
    throw serve::OptionError(option_rule(),"XEN_EXCHANGE_LIMIT=" + std::string(limit_env) + ": 0.." + std::to_string(kExchangeMaxLimit) +
                             " exchanges per step (0 or --expert-exchange off = no exchange)");
  return n == 0 ? -1 : static_cast<int>(n);
}

// Host counters of this process: bytes read from the drive (all threads, /proc/self/io read_bytes),
// anonymous memory (/proc/self/status RssAnon) and the system's MemAvailable (/proc/meminfo). -1 when unreadable.
inline int64_t proc_field(const char *path, const char *key) {
  std::FILE *f = std::fopen(path, "r");
  if (!f) return -1;
  char line[256];
  int64_t v = -1;
  const size_t n = std::strlen(key);
  while (std::fgets(line, sizeof line, f))
    if (std::strncmp(line, key, n) == 0) {
      v = std::strtoll(line + n, nullptr, 10);
      break;
    }
  std::fclose(f);
  return v;
}
inline int64_t drive_read_bytes() { return proc_field("/proc/self/io", "read_bytes:"); }
inline int64_t anon_kib() { return proc_field("/proc/self/status", "RssAnon:"); }
inline int64_t mem_available_kib() { return proc_field("/proc/meminfo", "MemAvailable:"); }

// The expert store's direct cache between two counts (one request): the pins of the CPU pools (one for each card that asks
// for an expert), the O_DIRECT bytes read (prompt and decode steps, the exchange) and the drive's rate while a read ran.
// "direct cache: 9,216 pins: 8,900 RAM hits (96.6 %), 237 shared reads, 79 O_DIRECT misses, 0 overflow; O_DIRECT 1,813.2 MB
//  (3.5 MB for each of 512 decode tokens), 5,210 MB/s, longest read 9.8 ms; 612 of 2,684 slots free"
inline std::string direct_line(const common::IqDirectStats &now, const common::IqDirectStats &was, uint64_t decode_tokens) {
  const uint64_t hits = now.hits - was.hits, shared = now.shared - was.shared, misses = now.misses - was.misses, over = now.overflow - was.overflow;
  const uint64_t pins = hits + shared + misses + over;
  const double mb = static_cast<double>(now.read_bytes - was.read_bytes) / 1e6, busy = now.busy_s - was.busy_s;
  char b[400];
  std::snprintf(b, sizeof b,
                "direct cache: %llu pins: %llu RAM hits (%.1f %%), %llu shared reads, %llu O_DIRECT misses, %llu overflow; O_DIRECT %.1f MB (%.1f MB for "
                "each of %llu decode tokens), %.0f MB/s, longest read %.1f ms; %d of %d slots free",
                static_cast<unsigned long long>(pins), static_cast<unsigned long long>(hits),
                pins > 0 ? 100.0 * static_cast<double>(hits) / static_cast<double>(pins) : 0.0, static_cast<unsigned long long>(shared),
                static_cast<unsigned long long>(misses), static_cast<unsigned long long>(over), mb,
                decode_tokens > 0 ? mb / static_cast<double>(decode_tokens) : 0.0, static_cast<unsigned long long>(decode_tokens),
                busy > 0 ? mb / busy : 0.0, now.max_read_ms, now.free_slots, now.slots);
  return b;
}

// The decode steps (one row of each of `seqs` sequences) of one request or run: wall time and drive MB on the step path
// for each step. The drive MB of a step = the process's drive reads during the step less the reads the model does off
// the step path (background(): the n-gram table, the store prefetch, the exchange worker). Prompt steps (more rows of
// one sequence) count only in the MemAvailable low.
class StepMeter {
 public:
  using Clock = std::chrono::steady_clock;
  explicit StepMeter(std::function<uint64_t()> background = {}) : background_(std::move(background)) { reset(); }
  void reset() {
    ms_.clear(), mb_.clear();
    first_ = false;
    avail0_ = avail_min_ = mem_available_kib();
    n_ = 0, tokens_ = 0;
  }
  void before() {
    t0_ = Clock::now();
    r0_ = drive_read_bytes();
    b0_ = background_ ? background_() : 0;
  }
  // rows of `seqs` sequences: a decode step has one row of each (rows == seqs)
  void after(int rows, int seqs = 1) {
    const double ms = std::chrono::duration<double, std::milli>(Clock::now() - t0_).count();
    if (rows == seqs) {
      const int64_t r = drive_read_bytes();
      const uint64_t b = background_ ? background_() : 0;
      const double bytes = r < 0 || r0_ < 0 ? 0.0 : static_cast<double>(r - r0_) - static_cast<double>(b - b0_);
      if (!first_) first_ = true, w0_ = t0_;
      w1_ = Clock::now();
      ms_.push_back(ms);
      mb_.push_back(std::max(0.0, bytes) / 1e6 / rows);
      tokens_ += static_cast<uint64_t>(rows);
    }
    if (++n_ % 16 == 0) {
      const int64_t a = mem_available_kib();
      if (a >= 0 && (avail_min_ < 0 || a < avail_min_)) avail_min_ = a;
    }
  }
  size_t steps() const { return ms_.size(); }
  uint64_t tokens() const { return tokens_; }  // the decode steps' rows
  static double pct(std::vector<double> v, double p) {
    if (v.empty()) return 0;
    std::sort(v.begin(), v.end());
    return v[std::min(v.size() - 1, static_cast<size_t>(p * static_cast<double>(v.size() - 1) + 0.5))];
  }
  // The first tok/s is 1000 / the median step. "mean" is steps / the sum of the step times; "wall"
  // is steps / (end of the last decode step - start of the first): it also holds the host work between the steps. With
  // steps of several sequences every tok/s is times the mean rows per step (the tokens of all the sequences), and the
  // line names that mean after the step count: "decode 512 steps x 3.90 rows: ...".
  // "decode 512 steps: 23.10 tok/s (median 43.29 ms, p90 47.01 ms, longest 81.20 ms at step 17); mean 21.9 tok/s, wall
  //  21.5 tok/s; drive MB per decode
  //  token mean 17.1, p95 50.0, 301 steps with a drive read; anon 9.12 GiB; MemAvailable 84.1 GiB at the start, lowest 79.0 GiB"
  std::string line() const {
    double mean = 0;
    for (double v : mb_) mean += v;
    mean = mb_.empty() ? 0.0 : mean / static_cast<double>(mb_.size());
    size_t with = 0, longest = 0;
    for (size_t i = 0; i < ms_.size(); ++i) {
      with += mb_[i] > 0 ? 1 : 0;
      if (ms_[i] > ms_[longest]) longest = i;
    }
    const double med = pct(ms_, 0.5);
    double sum = 0;
    for (double v : ms_) sum += v;
    const double wall = first_ ? std::chrono::duration<double, std::milli>(w1_ - w0_).count() : 0.0;
    const double n = static_cast<double>(tokens_), per = ms_.empty() ? 1.0 : n / static_cast<double>(ms_.size());
    char rows[32] = "";
    if (tokens_ != ms_.size()) std::snprintf(rows, sizeof rows, " x %.2f rows", per);
    char b[680];
    std::snprintf(b, sizeof b,
                  "decode %zu steps%s: %.2f tok/s (median %.2f ms, p90 %.2f ms, longest %.2f ms at step %zu); mean %.2f tok/s, wall %.2f tok/s; drive MB per decode token mean %.1f, p95 %.1f, "
                  "%zu steps with a drive read; anon %.2f GiB; MemAvailable %.1f GiB at the start, lowest %.1f GiB",
                  ms_.size(), rows, med > 0 ? 1e3 * per / med : 0.0, med, pct(ms_, 0.9), ms_.empty() ? 0.0 : ms_[longest], longest,
                  sum > 0 ? 1e3 * n / sum : 0.0, wall > 0 ? 1e3 * n / wall : 0.0, mean, pct(mb_, 0.95), with,
                  static_cast<double>(anon_kib()) / 1048576.0, static_cast<double>(avail0_) / 1048576.0, static_cast<double>(avail_min_) / 1048576.0);
    return b;
  }

 private:
  std::function<uint64_t()> background_;
  std::vector<double> ms_, mb_;
  Clock::time_point t0_, w0_, w1_;
  bool first_ = false;
  int64_t r0_ = 0, avail0_ = -1, avail_min_ = -1;
  uint64_t b0_ = 0, n_ = 0, tokens_ = 0;  // tokens_: the decode steps' rows
};

// The default 100 ms fit drops to 64 tokens during mixed decode. Keep
// two PP2 groups together for overlap. Leave room for an absorbed tail
// (the engine can return up to twice the alignment minus one).
struct PromptCalls {
  int chunk, alignment;
};

// two_handoffs: the A, B, A layout. The pipeline is empty at each end of a call, which costs two of its beats, so a
// server for one sequence takes 16 groups in a call.
inline PromptCalls prompt_calls(const serve::Options &o, int cards, int slots, int rows, bool resident, bool pp2,
                                bool two_handoffs = false) {
  if (o.prefill_chunk > 0) return {o.prefill_chunk, 1};
  const int group = pp2 ? std::min(rows, 1024) : rows;
  const int chunk = std::max(512, pp2 ? std::max(rows, (two_handoffs && slots == 1 ? 16 : 4) * group) : rows);
  if (!resident || rows < 256 || (!pp2 && cards != 8) || slots < 2 || o.prefill_stall_ms != serve::Options{}.prefill_stall_ms)
    return {chunk, 1};
  const int align = pp2 ? 2 * group : std::min(1024, chunk / 2);
  return {chunk, chunk % align == 0 ? align : 1};
}

template <class M>
class StepAdapter final : public core::StepModel, public core::Pp2DecodePipeline {
 public:
  // prefill_chunk: the most prompt tokens one prefill call takes; rounded up to whole steps.
  StepAdapter(M &m, int prefill_chunk, DSparkOptions opt = {}, int alignment = 1)
      : m_(m), spark_(m, slots(), std::move(opt)), alignment_(alignment) {
    const int cap = std::max(1, m_.step_rows_cap());
    chunk_ = std::max(cap, (prefill_chunk + cap - 1) / cap * cap);
    pp2::TwoPhaseCmd qcmd{};
    qcmd.op = pp2::TwoPhaseOp::Query;
    if (pp2::dispatch_two_phase(m_, qcmd)) {
      merge_rows_ = std::min(qcmd.prompt_rows, chunk_);
      if (qcmd.supported) {
        pp2_2mb_ = true;
        pp2_mb_cap_ = qcmd.step_cap > 0 ? qcmd.step_cap : cap;
      }
    }
  }
  bool pp2_2mb_enabled() const override { return pp2_2mb_; }
  int pp2_mb_row_cap() const override { return pp2_mb_cap_ > 0 ? pp2_mb_cap_ : std::max(1, m_.step_rows_cap()); }
  void pp2_stage0_step_start(int lane, const std::vector<int> &slots, const int32_t *tokens,
                             bool async, bool defer_dst0_copy) override {
    if (!pp2_2mb_) throw std::logic_error("deepseek41 adapter: PP2 2-phase decode is not enabled");
    for (const int sl : slots) check_slot(sl);
    pp2::TwoPhaseCmd cmd{};
    cmd.op = pp2::TwoPhaseOp::Stage0Start;
    cmd.lane = lane & 1;
    cmd.slots = slots.data();
    cmd.count = static_cast<int>(slots.size());
    cmd.tokens = tokens;
    cmd.seg_rows = 1;
    cmd.rows = static_cast<int>(slots.size());
    cmd.async = async;
    cmd.defer_dst0_copy = defer_dst0_copy;
    if (!pp2::dispatch_two_phase(m_, cmd))
      throw std::logic_error("deepseek41 adapter: PP2 2-phase Stage0Start unhandled");
  }
  // width 0 (here and in pp2_stage1_verify_finish): each segment runs its own rows (unequal_classes()).
  void pp2_stage0_verify_start(int lane, const std::vector<SpecSeg> &segs, int width,
                               bool async, bool defer_dst0_copy) override {
    if (!pp2_2mb_) throw std::logic_error("deepseek41 adapter: PP2 2-phase decode is not enabled");
    if constexpr (kDraft) spark_.pp2_stage0_verify_start(lane, segs, width, async, defer_dst0_copy);
    else throw std::invalid_argument("DSpark is off");
  }
  void pp2_stage0_join(int lane) override {
    if (!pp2_2mb_) return;
    pp2::TwoPhaseCmd cmd{};
    cmd.op = pp2::TwoPhaseOp::Stage0Join;
    cmd.lane = lane & 1;
    if (!pp2::dispatch_two_phase(m_, cmd))
      throw std::logic_error("deepseek41 adapter: PP2 2-phase Stage0Join unhandled");
  }
  void pp2_stage1_step_finish(int lane, const std::vector<int> &slots, const int32_t *tokens) override {
    if (!pp2_2mb_) throw std::logic_error("deepseek41 adapter: PP2 2-phase decode is not enabled");
    const int n = static_cast<int>(slots.size());
    for (const int sl : slots) check_slot(sl);
    if (meter_) meter_->before();
    pp2::TwoPhaseCmd cmd{};
    cmd.op = pp2::TwoPhaseOp::Stage1Finish;
    cmd.lane = lane & 1;
    cmd.slots = slots.data();
    cmd.count = n;
    cmd.tokens = tokens;
    cmd.seg_rows = 1;
    cmd.rows = n;
    if (!pp2::dispatch_two_phase(m_, cmd))
      throw std::logic_error("deepseek41 adapter: PP2 2-phase Stage1Finish unhandled");
    if (meter_) meter_->after(n, n);
  }
  void pp2_stage1_verify_finish(int lane, const std::vector<SpecSeg> &segs, int width) override {
    if (!pp2_2mb_) throw std::logic_error("deepseek41 adapter: PP2 2-phase decode is not enabled");
    if constexpr (requires { m_.begin_verify(); }) m_.begin_verify();
    if (meter_) meter_->before();
    if constexpr (kDraft) spark_.pp2_stage1_verify_finish(lane, segs, width);
    else throw std::invalid_argument("DSpark is off");
  }
  void pp2_stage0_drain() override {
    if (!pp2_2mb_) return;
    pp2::TwoPhaseCmd cmd{};
    cmd.op = pp2::TwoPhaseOp::Drain;
    (void)pp2::dispatch_two_phase(m_, cmd);
  }
  StageInfo pp2_stage_info() const override {
    pp2::TwoPhaseCmd cmd{};
    cmd.op = pp2::TwoPhaseOp::Query;
    if (!pp2_2mb_ || !pp2::dispatch_two_phase(m_, cmd)) return {};
    return {cmd.stage0_ms, cmd.split};
  }
  bool pp2_auto_rows() const override { return !spark_.has_explicit_depths(); }
  int slots() const override {
    if constexpr (kMulti) return m_.slots();
    return 1;
  }
  int64_t capacity() const override { return m_.capacity(); }
  int64_t vocab() const override { return m_.config().vocab; }
  int max_rows() const override { return slots() * seg_rows_max(); }
  bool unequal_segments() const override { return spark_.limit() > 0; }
  bool unequal_classes() const override {
    return spark_.limit() > 0 && spark_.supports_verify_window() && spark_.varlen_het();
  }
  std::vector<RowClasses> conf_layouts(int sequences) const override {
    // Capability handshake for BatchEngine without altering StepModel's vtable:
    // enable arbitrary zero-pad per-slot BatchWindow (#49) only when M provides verify_window().
    if (sequences == 0 && spark_.limit() > 0 && spark_.supports_verify_window() && spark_.varlen_het())
      return {RowClasses{0, 0, 0}};
    if constexpr (kDraft) {
      if (sequences == -1 && spark_.limit() == 0 && m_.step_rows_cap() >= 2)
        return {RowClasses{std::min(m_.step_rows_cap(), 32), 0, 0}};
    }
    return {};
  }
  int layout_depth(int sequences) const override {
    if (sequences > 1 && spark_.limit() > 0 && !spark_.has_explicit_depths() &&
        draft_depth(sequences) > 0 && m_.step_rows_cap() > kStepRowsDefault)
      return std::min(spark_.window_depth(sequences), seg_rows_max() - 1);
    return draft_depth(sequences);
  }
  int step_rows_at(int sequences) const override {
    if (sequences < 1) return 0;
    const int d = draft_depth(sequences);
    const int rows = sequences * (1 + d);
    if (sequences == 1 && spark_.trees())
      return std::max(std::min(rows + spark_.tree_leaves(), seg_rows_max()), spark_.max_tree_nodes());
    // When 64-row steps are enabled (step_rows_cap > 32) without explicit depth overrides,
    // expose up to min(step_rows_cap, sequences * seg_rows_max) for multi-slot B=8/B=16 batches.
    if (sequences > 1 && spark_.limit() > 0 && !spark_.has_explicit_depths() && d > 0 &&
        m_.step_rows_cap() > kStepRowsDefault) {
      const int cap = std::min(m_.step_rows_cap(), sequences * seg_rows_max());
      return std::max(rows, cap);
    }
    return rows;
  }
  double spec_cost(int sequences, int rows) const override {
    if (spark_.limit() <= 0 || sequences < 1 || rows < 1) return 0.0;
    const int total = sequences * rows;
    const int eff = (spark_.coarse_buckets_enabled() && sequences > 1)
                        ? coarse_step_bucket(total, std::max(total, m_.step_rows_cap()))
                        : total;
    return spark_.cost_model().predict_ms(eff);
  }
  double spec_cost_rows(int sequences, int rows, bool drafting) const override {
    if (spark_.limit() <= 0 || sequences < 1 || rows < sequences) return 0.0;
    const int eff = (spark_.coarse_buckets_enabled() && sequences > 1)
                        ? coarse_step_bucket(rows, std::max(rows, m_.step_rows_cap()))
                        : rows;
    return spark_.cost_model().predict_ms(eff) + (drafting ? spark_.draft_ms_est() : 0.0);
  }
  const DSparkSchedule<M> &schedule() const { return spark_; }
  DSparkSchedule<M> &schedule() { return spark_; }
  int seg_rows_max() const override { return spark_.max_width(); }
  std::vector<int> draft_parents(int slot) const override { return spark_.parents(slot); }
  bool verifies_trees(std::span<const int> slots, std::span<const int>) const override {
    return slots.size() == 1 && spark_.trees();
  }
  bool supports_native_tree() const override { return spark_.native_trees(); }
  bool supports_sam_branch() const override { return spark_.trees(); }
  int wide_depth() const override { return spark_.trees() ? seg_rows_max() - 1 : 0; }
  int draft_depth(int sequences) const override { return spark_.depth(sequences); }
  // A step's rows, then the next step's: with PP2 x TP4, Stage 0 computes those ahead and writes their KV rows after a
  // full accept. A row without a page of its own goes to physical page 0, the first page of a prompt that every fork shares.
  int64_t kv_ahead(int depth) const override { return 2 * static_cast<int64_t>(std::max(1 + depth, seg_rows_max())); }
  std::vector<float> draft_probs(int slot) const override { return spark_.confidence(slot); }
  std::vector<int32_t> first_drafts(int slot, int32_t first, int depth, int sequences) override {
    check_slot(slot);
    if constexpr (kDraft) return spark_.first(slot, first, depth, sequences);
    return {};
  }
  void draft_sampling(int slot, uint64_t key, uint64_t pos, float inv_t) override {
    check_slot(slot);
    spark_.set_draft_sampling(slot, key, pos, inv_t);
    if constexpr (requires { m_.draft_sampling(slot, key, pos, inv_t); })
      m_.draft_sampling(slot, key, pos, inv_t);
  }
  void set_sampling(int slot, const SamplingConfig &cfg) {
    check_slot(slot);
    spark_.set_sampling(slot, cfg);
  }
  const SamplingConfig &sampling(int slot) const {
    check_slot(slot);
    return spark_.sampling(slot);
  }
  // Exact lossless Leviathan/Chen stochastic speculative verification for T > 0
  // (top-k / top-p / min-p) and bit-exact greedy at T <= 0 over chains or R=1..64 trees.
  TreeRejectionResult verify_rejection(const SpecSeg &seg, const float *draft_probs, uint64_t base_pos) {
    check_slot(seg.slot);
    if constexpr (kDraft) return spark_.verify_rejection(seg, draft_probs, spark_.sampling(seg.slot), base_pos);
    throw std::invalid_argument("DSpark is off");
  }
  TreeRejectionResult verify_rejection_cands(
      const SpecSeg &seg, int cand_t, const std::vector<std::vector<std::pair<int32_t, float>>> &draft_dists,
      uint64_t base_pos) {
    check_slot(seg.slot);
    if constexpr (kDraft)
      return spark_.verify_rejection_cands(seg, cand_t, draft_dists, spark_.sampling(seg.slot), base_pos);
    throw std::invalid_argument("DSpark is off");
  }
  bool step_recorded() const override {
    if constexpr (requires { m_.step_recorded(); }) return m_.step_recorded();
    return false;
  }
  void verify(const std::vector<SpecSeg> &segs) override {
    if constexpr (requires { m_.begin_verify(); }) m_.begin_verify();
    if (meter_) meter_->before();
    if constexpr (kDraft) spark_.verify(segs);
    else throw std::invalid_argument("DSpark is off");
  }
  std::vector<std::vector<int32_t>> accept(const std::vector<SpecAccept> &a) override {
    if constexpr (kDraft) {
      auto result = spark_.accept(a);
      if (meter_) {
        int kept = 0;
        for (const auto &p : a) kept += p.n;
        meter_->after(kept, kept);
      }
      return result;
    }
    return {};
  }
  int snap_align() const override { return snap_capacity() > 0 ? kPrefixAlign : alignment_; }
  bool prefix_strict() const override { return false; }
  // The chat template has no marker that the server finds, so its prompts carry no prefix_mark.
  bool snap_unmarked() const override { return snap_capacity() > 0; }
  int kv_page_tokens() const override { return kPrefixAlign; }
  int64_t kv_pool_tokens() const override {
    if constexpr (kKvPool) return m_.kv_pool_tokens();
    return 0;
  }
  int64_t kv_free_tokens() const override {
    if constexpr (kKvPool) return m_.kv_free_tokens();
    return 0;
  }
  bool kv_reserve(int slot, int64_t tokens) override {
    if constexpr (kKvPool) {
      check_slot(slot);
      return m_.kv_reserve(slot, tokens);
    }
    (void)slot, (void)tokens;
    return true;
  }
  void kv_release(int slot) override {
    if constexpr (kKvPool) {
      check_slot(slot);
      m_.kv_release(slot);
    }
    (void)slot;
  }
  void kv_trim(int slot, int64_t tokens) override {
    if constexpr (kKvPool) {
      check_slot(slot);
      m_.kv_trim(slot, tokens);
    }
    (void)slot, (void)tokens;
  }
  int64_t kv_held_tokens(int slot) const override {
    if constexpr (kKvPool) {
      check_slot(slot);
      return m_.kv_held_tokens(slot);
    }
    (void)slot;
    return 0;
  }
  bool kv_fork_shares() const override {
    if constexpr (kKvPool) return m_.kv_fork_shares();
    return false;
  }
  int snap_capacity() const override {
    if constexpr (kSnap) return m_.snap_capacity();
    return 0;
  }
  std::optional<uint64_t> snap_host_bytes() const override {
    if constexpr (requires { m_.snap_host_bytes(); }) {
      const uint64_t b = m_.snap_host_bytes();
      if (b > 0) return b;
    }
    return std::nullopt;
  }
  int snap_save(int slot) override {
    if constexpr (kSnap) {
      check_slot(slot);
      return m_.snap_save(slot);
    }
    (void)slot;
    return -1;
  }
  void snap_restore(int slot, int id) override {
    if constexpr (kSnap) {
      check_slot(slot);
      spark_.begin(slot);
      if (on_begin_) on_begin_();
      m_.snap_restore(slot, id);
    }
    (void)slot, (void)id;
  }
  void snap_fork(int dst, int src, int id) override {
    if constexpr (kSnap) {
      check_slot(dst), check_slot(src);
      spark_.begin(dst);
      m_.snap_fork(dst, src, id);
    }
    (void)dst, (void)src, (void)id;
  }
  void snap_free(int id) override {
    if constexpr (kSnap) m_.snap_free(id);
    (void)id;
  }
  bool snap_live(int slot) const override {
    if constexpr (kSnap) {
      check_slot(slot);
      return m_.snap_live(slot);
    }
    (void)slot;
    return false;
  }
  int64_t snap_prompt_min(int id) const override {
    if constexpr (requires { m_.snap_prompt_min(id); }) return m_.snap_prompt_min(id);
    (void)id;
    return 0;
  }
  void resume(int slot) override {
    check_slot(slot);
    spark_.begin(slot);
    if (on_begin_) on_begin_();
    if constexpr (requires { m_.resume_sequence(slot); }) m_.resume_sequence(slot);
  }
  int ram_prefix_capacity() const override {
    if constexpr (kRamPrefix) return m_.ram_prefix_capacity();
    return 0;
  }
  bool ram_prefix_save(int slot, int64_t pos, std::span<const int32_t> tokens) override {
    if constexpr (kRamPrefix) {
      check_slot(slot);
      return m_.ram_prefix_save(slot, pos, tokens);
    }
    (void)slot, (void)pos, (void)tokens;
    return false;
  }
  int ram_prefix_find(std::span<const int32_t> tokens, int64_t min_tokens, int64_t &pos) const override {
    if constexpr (kRamPrefix) return m_.ram_prefix_find(tokens, min_tokens, pos);
    (void)tokens, (void)min_tokens, (void)pos;
    return -1;
  }
  void ram_prefix_restore(int dst, int entry_id) override {
    if constexpr (kRamPrefix) {
      check_slot(dst);
      spark_.begin(dst);
      m_.ram_prefix_restore(dst, entry_id);
    }
    (void)dst, (void)entry_id;
  }
  int prefill_chunk() const override { return chunk_; }
  // Called at the start of each sequence, before the model's begin_sequence (the server's counts for each request).
  void on_begin(std::function<void()> f) { on_begin_ = std::move(f); }
  // Times every step (null = none).
  void meter(StepMeter *m) { meter_ = m; }
  void begin(int slot) override {
    check_slot(slot);
    spark_.begin(slot);
    if constexpr (kKvPool) m_.kv_release(slot);
    if (on_begin_) on_begin_();
    if constexpr (kMulti) m_.begin_sequence(slot);
    else m_.begin_sequence();
  }
  void note_prompt(int slot, int64_t total, int64_t restored) override {
    check_slot(slot);
    if constexpr (requires { m_.note_prompt(slot, total, restored); })
      m_.note_prompt(slot, total, restored);
  }
  void note_restored(int slot, const int32_t *tokens, int64_t n) override {
    check_slot(slot);
    spark_.prompt(slot, tokens, static_cast<int>(n));
    if constexpr (kStore) m_.note_restored(slot, tokens, n);
  }
  // The KV store (core/kv_store.hpp). Its cards are the pipeline's stages.
  std::optional<StoreShape> store_shape() const override {
    if constexpr (kStore) {
      if (!m_.store_ready()) return std::nullopt;
      StoreShape s{.layout = m_.store_layout(), .page_bytes = {}, .state_bytes = {}, .meta_bytes = m_.snap_meta_bytes()};
      for (int i = 0; i < m_.store_stages(); ++i) {
        s.page_bytes.push_back(m_.store_page_bytes(i));
        s.state_bytes.push_back(m_.store_state_bytes(i));
      }
      return s;
    }
    return std::nullopt;
  }
  std::vector<StoreRun> store_runs(int stage, int slot, int page0, int n) const override {
    if constexpr (kStore) return m_.store_runs(stage, slot, page0, n);
    return StepModel::store_runs(stage, slot, page0, n);
  }
  std::function<void()> store_fence(int slot) override {
    if constexpr (kStore) return m_.store_fence();
    return StepModel::store_fence(slot);
  }
  void store_read(int stage, const std::vector<StoreRun> &from, char *to) override {
    if constexpr (kStore) m_.store_read(stage, from, to);
  }
  void store_write(int stage, const std::vector<StoreRun> &to, const char *from) override {
    if constexpr (kStore) m_.store_write(stage, to, from);
  }
  StoreState store_state(int id) override {
    if constexpr (kStore) return m_.snap_bytes_of(id);
    return {};
  }
  StoreState store_state_new() override {
    if constexpr (kStore) return m_.snap_new();
    return {};
  }
  void store_state_meta(int id, const std::string &meta) override {
    if constexpr (kStore) m_.snap_set_meta(id, meta);
  }
  void prefill(int slot, const int32_t *tokens, int n, int32_t next) override {
    (void)next;
    run_prompt(slot, tokens, n, nullptr);
  }
  bool prompt_logprobs() const override { return true; }
  void prefill_rows(int slot, const int32_t *tokens, int n, int32_t next, const RowsFn &on_rows) override {
    (void)next;
    run_prompt(slot, tokens, n, &on_rows);
  }
  // Several short prompts in one call, PP2 only: stage 0 runs a prompt while stage 1 runs the one before it, as with the
  // chunks of one long prompt. Each prompt is one chunk and runs the group calls that it runs alone, so its KV, picks and
  // logits do not depend on the others. TP8 has no second stage to overlap, so it takes one prompt per call.
  int prefill_merge_max() const override { return merge_rows_ > 0 ? slots() : 1; }
  int prefill_merge_rows() const override { return slots() * merge_rows_; }
  bool prefill_mergeable(int slot, const int32_t *tokens, int n) const override {
    (void)slot, (void)tokens;
    return n >= 1 && n <= merge_rows_;
  }
  // Runs the whole call (prefill_advance has nothing left). The head holds one prompt's rows at a time, so each prompt's
  // pick and logits row are read as soon as it ends.
  void prefill_begin_many(const std::vector<PrefillSeg> &segs) override {
    std::vector<pp2::PromptSeg> prompts;
    int rows = 0;
    for (const auto &s : segs) {
      check_slot(s.slot);
      spark_.prompt(s.slot, s.tokens, s.n);
      prompts.push_back({s.slot, s.tokens, s.n});
      rows += s.n;
    }
    merged_.assign(segs.size(), {});
    merged_at_ = -1;
    pp2::TwoPhaseCmd cmd{};
    cmd.op = pp2::TwoPhaseOp::PromptMany;
    cmd.prompts = prompts;
    cmd.prompt = [&](int i, int head_rows) {
      last_ = head_rows - 1;
      auto &r = merged_[static_cast<size_t>(i)];
      r.slot = prompts[static_cast<size_t>(i)].slot;
      r.pick = m_.tokens(head_rows)[static_cast<size_t>(last_)];
      last_logits(r.logits);
    };
    if (meter_) meter_->before();
    if (!pp2::dispatch_two_phase(m_, cmd)) throw std::logic_error("deepseek41 adapter: PP2 PromptMany unhandled");
    if (meter_) meter_->after(rows);
  }
  void prefill_result(int slot) override {
    const auto it = std::find_if(merged_.begin(), merged_.end(), [&](const auto &r) { return r.slot == slot; });
    if (it == merged_.end()) throw std::logic_error("deepseek41 adapter: slot " + std::to_string(slot) + " had no prompt in the last merged call");
    merged_at_ = static_cast<int>(it - merged_.begin());
    spark_.prompt(slot, nullptr, 0);  // host_logits() marks this slot
  }
  int32_t prefill_pick() override {
    if (merged_at_ >= 0) return merged_[static_cast<size_t>(merged_at_)].pick;
    return m_.tokens(last_ + 1)[static_cast<size_t>(last_)];
  }
  void prefill_logits(std::vector<float> &row) override {
    spark_.host_logits();
    if (merged_at_ >= 0) row = merged_[static_cast<size_t>(merged_at_)].logits;
    else last_logits(row);
  }
  void step(const std::vector<int> &slots, const int32_t *tokens) override {
    if constexpr (kMulti) {  // one row of each sequence; the model refuses a slot named twice
      const int n = static_cast<int>(slots.size());
      for (const int sl : slots) check_slot(sl);
      if (meter_) meter_->before();
      m_.step_slots(slots.data(), tokens, n);
      if (meter_) meter_->after(n, n);
    } else {
      if (slots.size() != 1) throw std::invalid_argument("deepseek41 adapter: a decode step carries one sequence, not " + std::to_string(slots.size()));
      check_slot(slots[0]);
      model_step(tokens, 1, 0);
    }
  }
  void picks(int rows, int32_t *out) override {
    if (spark_.verified()) return spark_.picks(rows, out);
    const auto t = m_.tokens(rows);
    std::copy(t.begin(), t.begin() + rows, out);
  }
  void logits(int rows, std::vector<float> &out) override {
    if constexpr (kDraft) {
      if (spark_.verified()) return spark_.logits(rows, out);
    }
    m_.logits(rows, out);
  }
  int cand_tiles() const override {
    if constexpr (kCands) return m_.cand_tiles();
    return 0;
  }
  int logits_cands(int rows, int T, std::vector<int32_t> &ids, std::vector<float> &vals) override {
    if constexpr (kCands) {
      if constexpr (kDraft) {
        if (spark_.verified()) return spark_.logits_cands(rows, T, ids, vals);
      }
      return m_.logits_cands(rows, T, ids, vals);
    }
    (void)rows, (void)T, (void)ids, (void)vals;
    return 0;
  }
  // A CPU-pool timeout ends the request, not the server: the model waits for the pools' late jobs (they write only
  // before this returns) and drops the sequence; the engine ends the running request with Finish::error.
  bool recover(const std::exception &e) override {
    if constexpr (requires { m_.recover_after_pool_timeout(0); }) {
      if (!m_.recover_after_pool_timeout(kRecoverWaitMs)) return false;
      std::fprintf(stderr, "server: the request ends with an error, the server goes on: %s\n", e.what());
      return true;
    }
    (void)e;
    return false;
  }

 private:
  // The model holds several sequences (deepseek41::Model); a fake model with the one-sequence members holds one.
  static constexpr bool kDraft = requires(M &m) { m.draft_depth(); };
  static constexpr bool kMulti = requires(M &m, const int *sl, const int32_t *t) { m.step_slots(sl, t, 1); };
  static constexpr bool kCands = requires(M &m, std::vector<int32_t> &ids, std::vector<float> &vals) {
    { m.cand_tiles() } -> std::convertible_to<int>;
    { m.logits_cands(1, 1, ids, vals) } -> std::convertible_to<int>;
  };
  static constexpr bool kKvPool = requires(M &m) { m.kv_pool_tokens(); m.kv_reserve(0, 0); m.kv_release(0); };
  static constexpr bool kSnap = requires(M &m) { m.snap_capacity(); m.snap_save(0); m.snap_restore(0, 0); m.snap_fork(0, 0, 0); m.snap_free(0); };
  static constexpr bool kStore = requires(M &m) { m.store_ready(); };
  static constexpr bool kRamPrefix = requires(M &m, std::span<const int32_t> t, int64_t &p) {
    m.ram_prefix_capacity();
    m.ram_prefix_save(0, 0, t);
    m.ram_prefix_find(t, 0, p);
    m.ram_prefix_restore(0, 0);
  };
  void check_slot(int slot) const {
    if (slot < 0 || slot >= slots()) throw std::invalid_argument("deepseek41 adapter: slot " + std::to_string(slot) + " (the model holds " + std::to_string(slots()) + ")");
  }
  // The logits of head row last_.
  void last_logits(std::vector<float> &row) {
    m_.logits(last_ + 1, all_);
    const auto v = static_cast<size_t>(m_.config().vocab);
    row.assign(all_.begin() + static_cast<std::ptrdiff_t>(static_cast<size_t>(last_) * v),
               all_.begin() + static_cast<std::ptrdiff_t>(static_cast<size_t>(last_ + 1) * v));
  }
  // n prompt tokens after the sequence's position, in steps of up to step_rows_cap rows. on_rows (prompt logprobs) gets
  // each step's logits, rows counted from tokens[0].
  void run_prompt(int slot, const int32_t *tokens, int n, const RowsFn *on_rows) {
    check_slot(slot);
    if (n < 1 || n > chunk_) throw std::invalid_argument("deepseek41 adapter: a prefill call takes 1.." + std::to_string(chunk_) + " tokens, not " + std::to_string(n));
    merged_at_ = -1;
    spark_.prompt(slot, tokens, n);
    if constexpr (requires { m_.prompt_group_rows(); }) {
      const auto each = [&](int i, int rows) {
        last_ = rows - 1;
        if (on_rows) {
          m_.logits(rows, all_);
          (*on_rows)(i, rows, all_.data());
        }
      };
      if (meter_) meter_->before();
      if constexpr (kMulti) m_.prompt(tokens, n, on_rows != nullptr, each, slot);
      else m_.prompt(tokens, n, on_rows != nullptr, each);
      if (meter_) meter_->after(n);
      return;
    }
    const int cap = m_.step_rows_cap();
    for (int i = 0; i < n; i += cap) {
      const int rows = std::min(cap, n - i);
      model_step(tokens + i, rows, slot);
      last_ = rows - 1;
      if (on_rows) {
        m_.logits(rows, all_);
        (*on_rows)(i, rows, all_.data());
      }
    }
  }

  void model_step(const int32_t *tokens, int rows, int slot) {
    if (meter_) meter_->before();
    if constexpr (kMulti) m_.step(tokens, rows, slot);
    else m_.step(tokens, rows);
    if (meter_) meter_->after(rows);
  }

  M &m_;
  DSparkSchedule<M> spark_;
  StepMeter *meter_ = nullptr;
  int alignment_;
  int chunk_ = 0;
  int last_ = 0;            // row of the last prompt token in the last step of the last prefill call
  bool pp2_2mb_ = false;
  int pp2_mb_cap_ = 0;
  std::vector<float> all_;  // logits of one step [rows][vocab]
  int merge_rows_ = 0;      // the most tokens of a prompt that shares a prefill call, 0 = none does
  struct Merged {
    int slot = -1;
    int32_t pick = -1;
    std::vector<float> logits;  // [vocab]
  };
  std::vector<Merged> merged_;  // the first tokens of the last merged call
  int merged_at_ = -1;          // the one that prefill_pick and prefill_logits read, -1 = the last single prompt
  std::function<void()> on_begin_;
};

// The server's warm-up (serve.cpp start): be.warm_up(waves). A warm-up request that ended with an error is not fatal
// when the model recovered from a CPU-pool timeout during it (m.pool_recoveries() grew; a cold page cache can stall the
// first requests): logs it and returns -1. Any other error throws (the server stops).
template <class M>
double warm_up_or_recover(core::BatchEngine &be, M &m, const std::vector<std::vector<core::WarmRequest>> &waves) {
  const uint64_t r0 = m.pool_recoveries();
  try {
    return be.warm_up(waves);
  } catch (const std::exception &e) {
    if (m.pool_recoveries() == r0) throw;
    std::fprintf(stderr, "server: warm-up: %s; the model recovered, the server goes on\n", e.what());
    return -1;
  }
}

}  // namespace xenithium::arch::deepseek41
