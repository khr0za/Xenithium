// Changed by khr0za.
// The core's interface to everything above it (server/, tools).
//
// Threading contract: the engine owns its step loop on its own thread. Callers only
// submit, cancel and read stats; all of those are thread-safe and never block on a
// step. Results come back through EventSink::on_events, called from the engine
// thread once per step with every request's tokens for that step, so the server pays
// one wake-up per step, not one per token.
//
// Every submitted id receives exactly one event with finish != Finish::none (its
// last); after it the id is never mentioned again. cancel() of an id still running
// produces that final event with Finish::cancelled; cancel() of an unknown or
// finished id is a no-op.
#pragma once

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>


namespace xenithium::core {

// A token-level constraint on a request's output (structured output). The engine starts
// one per request from SamplingParams::constraint, asks it for the allowed tokens before every pick
// and feeds it every emitted token.
class TokenConstraint {
 public:
  virtual ~TokenConstraint() = default;
  // Bitset over the vocabulary (bit t of word t / 64) of the tokens allowed next; null = any token.
  virtual const uint64_t* allowed() = 0;
  virtual void accept(int32_t token) = 0;
};

// Immutable and shared by every request that uses it (the server caches compiled grammars).
class ConstraintSpec {
 public:
  virtual ~ConstraintSpec() = default;
  virtual std::unique_ptr<TokenConstraint> start() const = 0;
};

// Activation steering of a reply (a server started with --steering; ModelInfo::steering). Off: the reply is the plain
// model's.
struct SteerParams {
  bool on = false;
  std::string profile;  // one of the bundle's, empty = by the request's tools and effort
  bool tools = false;
  std::string effort;   // reasoning_effort, empty = not given
  std::optional<int32_t> think_open, think_close;  // the thinking block's tokens, when the tokenizer has them
  bool in_think = false;  // the prompt ends inside an open thinking block
};

struct SamplingParams {
  float temperature = 1.0f;  // 0 = greedy
  float top_p = 1.0f;
  int32_t top_k = 0;  // 0 = off
  float min_p = 0.0f;
  bool has_seed = false;
  uint64_t seed = 0;
  int32_t max_tokens = 16;
  bool ignore_eos = false;
  float repetition_penalty = 1.0f;
  float presence_penalty = 0.0f;
  float frequency_penalty = 0.0f;
  std::vector<int32_t> stop_token_ids;  // in addition to the model's EOS ids
  int32_t logprobs = -1;         // >= 0: each generated token's logprob + this many top alternatives
  int32_t prompt_logprobs = -1;  // >= 0: the prompt's logprobs (echo) + this many top alternatives
  std::unordered_map<int32_t, float> logit_bias;  // added to the logits before sampling (OpenAI logit_bias)
  std::shared_ptr<const ConstraintSpec> constraint;  // structured output: only allowed tokens are picked
  // Prefix cache: a prompt position worth a snapshot of the sequence state (the server sets it to
  // where a chat request's generation prompt starts: the conversation's next turn shares everything before it). -1 = none.
  int32_t prefix_mark = -1;
  // The chat this request belongs to (`session_id`; empty = none): the KV store lists, keeps and deletes by it. The cache
  // itself is found by the prompt's tokens.
  std::string session_id;
  bool agent = false;  // its `session_class` is "agent": at a limit the KV store deletes its chat before the others
  SteerParams steer;

  // Plain greedy decoding: the device's own picks, no logits leave the cards.
  bool greedy() const {
    return temperature <= 0.0f && repetition_penalty == 1.0f && presence_penalty == 0.0f &&
           frequency_penalty == 0.0f && logit_bias.empty() && !constraint;
  }
};


// Logprob of one token (natural log, over the full vocabulary after penalties and
// temperature) and the top alternatives, best first.
struct TokenLogprob {
  float logprob = 0.0f;
  int32_t rank = 0;  // 1 + the tokens with a larger logit
  std::vector<std::pair<int32_t, float>> top;
};

// `expired`: the request waited in the queue past the deadline (--queue-timeout) and was
// never admitted; it produced no output.
enum class Finish : uint8_t { none, stop, length, cancelled, error, expired };

const char* finish_name(Finish f);  // "stop", "length", ... ("" for none)

// Sampling defaults from a checkpoint's generation_config.json (temperature, top_p,
// top_k, min_p, repetition_penalty), applied to requests that do not set
// them. Missing file or keys leave `sp` unchanged; returns false only on a parse error.
bool load_generation_defaults(const std::string& model_dir, SamplingParams& sp, std::string& err);

// Who proposed the draft tokens a speculative step verified: the drafter (MTP, DFlash, ...) or the lookup over the
// request's own tokens (BatchConfig::lookup).
enum class DraftSource : uint8_t { drafter, lookup };

// Where a request's cached prompt tokens came from: a slot on the cards, or the KV store (core/kv_store.hpp).
enum class CacheSource : uint8_t { none, cards, ram, disk };
const char* cache_source_name(CacheSource s);  // "none", "cards", "ram", "disk"

// One request's output for one step. MTP depth 3 accepts at most 4 tokens per step;
// the inline array keeps the per-step path free of allocations.
struct Event {
  static constexpr int kMaxTokens = 16;  // a step's tokens for one request (a 16-row verify keeps up to 16)
  uint64_t id = 0;
  uint8_t n = 0;
  int32_t tokens[kMaxTokens] = {};
  Finish finish = Finish::none;
  // The last token is a stop token (an EOS or stop_token_ids): counted in the usage but not
  // part of the text.
  bool stop_token = false;
  std::string error;  // set with Finish::error
  // Only when the request asked for them (SamplingParams::logprobs / prompt_logprobs):
  std::vector<TokenLogprob> logprobs;         // one per token in `tokens`
  std::vector<TokenLogprob> prompt_logprobs;  // once, on the request's first event: one per prompt
                                              // token, [0] has NaN (nothing predicts it)
  // Once, on the request's first event: the prompt tokens its prefill continued from the
  // prefix cache instead of computing (0 on a cold start); -1 on every other event.
  int32_t cached_tokens = -1;
  CacheSource cache_source = CacheSource::none;  // with cached_tokens
  // Once, on the request's first event: seconds it waited for a slot (submit to admission); negative on every other.
  float queue_s = -1.0f;
  // A speculative step's verify: the draft tokens it checked for this request and how many it accepted. The accepted
  // drafts are the leading `min(accepted, n)` tokens, the rest are the model's own; 0 / 0 on a step without drafts.
  uint8_t drafted = 0;
  uint8_t accepted = 0;
  DraftSource draft_source = DraftSource::drafter;
};

class EventSink {
 public:
  virtual ~EventSink() = default;
  // Engine thread. Must not block: copy and hand off.
  virtual void on_events(const Event* events, size_t n) = 0;
};

// Seconds histogram with fixed bounds (Prometheus le buckets), cheap to copy with Stats.
template <const auto &Bounds>
struct BasicHistogram {
  static constexpr int kBounds = static_cast<int>(std::size(Bounds));
  static constexpr const auto &bounds = Bounds;
  uint64_t bucket[kBounds + 1] = {};  // per bucket (not cumulative); the last one is +Inf
  double sum = 0;
  uint64_t count = 0;
  void observe(double seconds) {
    int i = 0;
    while (i < kBounds && seconds > bounds[i]) ++i;
    ++bucket[i];
    sum += seconds;
    ++count;
  }
  void merge(const BasicHistogram &other) {
    for (int i = 0; i <= kBounds; ++i) bucket[i] += other.bucket[i];
    sum += other.sum;
    count += other.count;
  }
};

// Request latencies: a millisecond to minutes.
inline constexpr double kRequestSecondsBounds[] = {0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10, 30, 60, 300};
using Histogram = BasicHistogram<kRequestSecondsBounds>;
// Decode steps: a few milliseconds each, so the buckets are 1 ms apart up to 16 ms (where a step's percentiles are read
// from them) and wider past it.
inline constexpr double kStepSecondsBounds[] = {0.001, 0.002, 0.003, 0.004, 0.005, 0.006, 0.007, 0.008, 0.009, 0.010, 0.011,
                                                0.012, 0.013, 0.014, 0.015, 0.016, 0.018, 0.020, 0.025, 0.030, 0.040, 0.050,
                                                0.075, 0.100, 0.150, 0.250, 0.500, 1.0};
using StepHistogram = BasicHistogram<kStepSecondsBounds>;

// The step thread's wall time by what it did, in seconds: prefill calls, copying prefix-cache snapshots back into a
// slot (restore), decode steps with the loop's own bookkeeping (decode), and waiting for requests (idle). Every moment
// of the thread goes to exactly one of them, so they add up to its running time.
struct LoopSeconds {
  double prefill_s = 0, restore_s = 0, decode_s = 0, idle_s = 0;
};

// Splits a step thread's time into LoopSeconds. The step thread switches the phase as the loop moves on; whoever reads it
// (stats()) gets the open phase's time up to now. Not thread-safe: the engine guards it with its stats lock.
class LoopClock {
 public:
  using clock = std::chrono::steady_clock;
  enum class Phase : uint8_t { prefill, restore, decode, idle };

  // Charges the time since the last switch to the current phase and makes `next` current; returns the phase left.
  Phase switch_to(Phase next, clock::time_point now = clock::now());
  [[nodiscard]] LoopSeconds read(clock::time_point now = clock::now()) const;

 private:
  static void charge(LoopSeconds &to, Phase p, double seconds);
  LoopSeconds total_{};
  Phase phase_ = Phase::idle;
  clock::time_point since_ = clock::now();
};

// What a slot holds now, as the step thread last published it (Engine::slots).
enum class SlotState : uint8_t { prefill, decode };
struct SlotInfo {
  int32_t slot = -1;
  uint64_t request_id = 0;  // the caller's id (Engine::submit)
  SlotState state = SlotState::prefill;
  int64_t context_tokens = 0;    // positions on the slot: the prompt prefilled so far, then every generated token
  int64_t prompt_tokens = 0;     // the prompt's length
  int64_t prefilled_tokens = 0;  // of it on the slot now, the prefix-cache hit included
};

// A chat the engine can continue (GET /xenithium/v1/sessions).
struct SessionInfo {
  std::string id;          // empty: the unnamed chats' sum
  int64_t tokens = 0;      // of its longest branch
  uint64_t bytes = 0;      // on disk, files it shares with other chats included
  CacheSource level = CacheSource::none;  // the fastest level that holds its newest state
  int branches = 0;
  bool agent = false;      // an agent's chat (SamplingParams::agent)
  int64_t last_used_at_ms = 0, expires_at_ms = 0;  // Unix ms
};

// The KV store's counters (monotonic) and sizes.
struct KvStoreStats {
  bool on = false;
  uint64_t ram_bytes = 0, disk_bytes = 0, pending_bytes = 0;  // disk: this layout and the others of the folder; pending: not on disk yet
  uint64_t ram_limit = 0, disk_limit = 0;
  uint64_t chats = 0;
  uint64_t loads_ram = 0, loads_disk = 0, loads_failed = 0;
  uint64_t files_written = 0, bytes_written = 0, bytes_read = 0;
  uint64_t chats_expired = 0, chats_dropped = 0;  // past the days / for the disk limit
  uint64_t agent_chats_dropped = 0;               // of chats_dropped
  uint64_t bad_files = 0, write_errors = 0;
};

// Counters are monotonic; the server exports them as Prometheus metrics.
struct Stats {
  uint64_t steps = 0;
  uint64_t spec_drafts = 0;           // one per request per speculative step
  uint64_t spec_accepted_tokens = 0;  // accepted draft tokens (bonus token excluded)
  uint64_t spec_draft_tokens = 0;     // proposed draft tokens (depth per speculative step)
  // Accepted drafts by position: [i] counts steps that accepted
  // draft i, so [i] / [i - 1] is position i's conditional acceptance ([0] / spec_drafts).
  static constexpr int kSpecPositions = 8;
  uint64_t spec_accepted_at[kSpecPositions] = {};
  // Lookup drafting (BatchConfig::lookup): speculative steps whose drafts came from the requests' own tokens, and the
  // tokens of those drafts accepted (included in the spec_* counters above).
  uint64_t lookup_steps = 0, lookup_accepted_tokens = 0;
  uint64_t prompt_tokens = 0;
  uint64_t generation_tokens = 0;
  uint64_t requests_finished = 0;
  uint32_t running = 0;
  uint32_t waiting = 0;
  uint32_t slots = 0;  // requests that run at once; 0 = unlimited (nothing ever waits)
  // Shared KV pool (0 = none: every slot owns its context): tokens in the pool, tokens held by the
  // running requests' pages, and requests preempted to free pages (their KV dropped; they wait and recompute it).
  int64_t kv_pool_tokens = 0, kv_used_tokens = 0;
  // The KV that runs at full speed (StepModel::kv_full_speed_tokens): admission stays below it (BatchConfig::kv_admit_full_speed).
  int64_t kv_full_speed_tokens = 0;
  uint64_t preemptions = 0;
  uint64_t yarn_retiers = 0;  // of them, requests that grew past their YaRN tier (re-prefilled in the next)
  // Prefix cache: prompt tokens of the requests that could use it (queries) and the tokens they
  // continued from a cached state instead of prefilling (hits); requests continued by kind (in place from the slot's live
  // state, in place from a snapshot, a copy into another slot); snapshots held now.
  uint64_t prefix_queries = 0, prefix_hits = 0;
  uint64_t prefix_live = 0, prefix_restores = 0, prefix_forks = 0;
  uint64_t prefix_holds = 0;  // requests that waited for a running request's prefill of their common prefix
  uint32_t prefix_snapshots = 0;
  // The pinned host RAM those snapshots fill (snapshots x StepModel::snap_host_bytes); nullopt = the model does not
  // report its snapshots' bytes (no prefix cache, the stub engine).
  std::optional<uint64_t> prefix_host_bytes;
  // KV lending (qwen38): parked sequences dropped for the lent experts, by the park timeout / under reservation pressure
  uint64_t lend_park_drops = 0, lend_pressure_drops = 0;
  // Request timing, from submit(): time in the queue, admission to the first token
  // (prefill), submit to the first token (TTFT), submit to the last event.
  Histogram queue_time, prefill_time, ttft, e2e;
  // Every submitted request's last event by reason, indexed by Finish (queue cancels and
  // queue-deadline expiries included, so the sum is all requests that ended).
  static constexpr int kFinishKinds = 6;
  uint64_t finished_by[kFinishKinds] = {};
  LoopSeconds loop_s;           // since start (LoopClock)
  StepHistogram decode_step;    // each decode step's wall time (a speculative verify with its accept, or a plain step)
  KvStoreStats kv_store;
  uint64_t prompt_tokens_computed = 0;  // prompt rows the model prefilled: cached ones not, a recompute after a preemption again
};

struct ModelInfo {
  std::string name;  // served model name
  int32_t max_model_len = 0;
  SamplingParams default_sampling;  // generation_config.json defaults
  bool prompt_logprobs = true;      // the engine can return the prompt's logprobs (echo + logprobs)
  // The steering bundle's profile names (SamplingParams::steer); none: the model holds no bundle.
  std::optional<std::vector<std::string>> steering;
};

class Engine {
 public:
  virtual ~Engine() = default;
  virtual void start(EventSink* sink) = 0;  // spawns the step thread
  virtual void stop() = 0;                  // joins it; outstanding ids are dropped
  // `id` is caller-chosen and unique among live requests.
  virtual void submit(uint64_t id, std::vector<int32_t> prompt, const SamplingParams& params) = 0;
  virtual void cancel(uint64_t id) = 0;
  virtual Stats stats() const = 0;
  virtual const ModelInfo& model() const = 0;
  // The occupied slots as of the last step (copied under the engine's stats lock: the step thread publishes, the
  // caller never waits on a step). An engine that does not report slots returns none.
  virtual std::vector<SlotInfo> slots() const { return {}; }
  // The chats with a session_id that this engine can continue, the last used first; an entry with an empty id sums up the
  // unnamed ones. Reads memory only.
  virtual std::vector<SessionInfo> sessions() const { return {}; }
  // Forgets a session on every level (a request of it that runs now leaves nothing behind either); false: unknown.
  virtual bool delete_session(const std::string& id) { (void)id; return false; }
};

}  // namespace xenithium::core
