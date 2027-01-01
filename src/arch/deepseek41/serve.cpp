// Xenithium · DeepSeek-V4.1-Flash's serving backend (arch deepseek41): TP2, TP4 or TP8, --slots sequences at once (1..16, each
// with the whole --context; a decode step carries one row of each sequence that decodes).
// The hot experts fill the VRAM that the dense weights, the slots' states and --reserve leave. The MoE CPU pool computes every
// cold expert from the GGUF page cache (the cold tier). The live expert exchange is on by default (limit 2;
// XEN_EXCHANGE_LIMIT=0 or --expert-exchange off turns it off).
// Prompts run as prompt groups (model_group.cpp), or with XEN_DS_PROMPT_GROUP=0 through the decode entries in steps of up
// to 32 rows. Optional DSpark and graph replay for TP8 or PP2 × TP4. No prefix cache or vision. The warm-up runs two
// short requests.
// For each request the server logs: the hit rate, the decode steps (tok/s, median, p90, the longest step), the drive MB
// for each decode token, the exchange's copies and late boundaries, the CPU pool's counts, the anonymous memory and
// MemAvailable. A thread logs MemAvailable every 10 s.
#include "xenithium/arch/deepseek41/serve.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "xenithium/arch/common/exchange.hpp"
#include "xenithium/arch/deepseek41/model.hpp"
#include "xenithium/rt/fabric.hpp"
#include "xenithium/rt/l0.hpp"
#include "xenithium/util/env.hpp"

namespace xenithium::arch::deepseek41 {

namespace {

constexpr double kGiB = 1073741824.0;
static_assert(kServeMaxSlots == kMaxSlots, "serve.hpp's slot limit is the model's");

// A numeric env setting: `def` when unset or empty. Throws serve::OptionError when it is not a number in [lo, hi].
double checked_env_number(const char *name, double def, double lo, double hi, const char *what) {
  const std::optional<std::string_view> text = util::env_text(name);  // not util::env_value: "0" is a value here
  if (!text || text->empty()) return def;
  const char *v = text->data();  // the environment's NUL-terminated text
  char *end = nullptr;
  const double x = std::strtod(v, &end);
  if (end == v || *end != '\0' || !(x >= lo && x <= hi))
    throw serve::OptionError(option_rule(),std::string(name) + "=" + v + ": " + what);
  return x;
}

ModelOptions model_options(const serve::Options &o) {
  const ServeSettings s = check_options(o);
  ModelOptions mo;
  mo.context = o.context;
  mo.slots = s.slots;
  if (o.kv_pool_tokens > 0) {
    if (!o.prefix_cache || o.prefix_cache_gib <= 0)
      throw serve::OptionError(option_rule(), "--kv-pool-tokens: arch deepseek41 shares KV pages only with the prefix cache on");
    mo.kv_pool_tokens = o.kv_pool_tokens;
  }
  mo.step_rows_cap = s.step_rows;
  mo.dspark_path = s.dspark_path;
  mo.pp2_tp4 = util::env_is_one("XEN_DS41_PP2_TP4");
  const bool gpu_spark = !s.dspark_path.empty() && o.tp >= 4 && !util::env_is_one("XEN_DS_DSPARK_HOST");
  const int beam_env = util::env_int_or("XEN_DSPARK_BEAM_TREE", 0);
  const int beam_nodes = beam_env == 1 ? spark::markov_tree_max_nodes : (beam_env > 1 ? std::clamp(beam_env, 2, spark::markov_tree_max_nodes) : 0);
  mo.tree = (gpu_spark || (mo.pp2_tp4 && !s.dspark_path.empty())) &&
            (util::env_int_or("XEN_DRAFTER_TREE", o.drafter_tree) > 0 || beam_nodes > 0) &&
            util::env_int_or("XEN_DRAFTER_TREE_SEQS", o.drafter_tree_seqs) > 0;
  mo.step_graphs = o.graphs && ((mo.pp2_tp4 || gpu_spark) ? util::env_unless_zero("XEN_STEP_GRAPHS") : util::env_is_one("XEN_STEP_GRAPHS"));
  mo.hot_bytes_per_card = -1;  // the free VRAM after the rest, less reserve_gib
  // The server's --reserve default (0.25) is too small here: the prompt group's scratch is placed after the hot experts.
  // Unset, the model's default applies.
  if (o.reserve_gib != serve::Options{}.reserve_gib) mo.reserve_gib = o.reserve_gib;
  // The model refuses to load below this much MemAvailable (ModelOptions::min_mem_avail_gib, 60 GiB): the cold experts
  // are read through the page cache. XEN_DS_MIN_MEM_GIB lowers or raises the bound; 0 = no check.
  mo.min_mem_avail_gib = checked_env_number("XEN_DS_MIN_MEM_GIB", mo.min_mem_avail_gib, 0, 1e6, "GiB, 0 = no check");
  mo.rank_file = o.hot_rank;
  mo.moe_cpu.mode = s.moe_cpu;
  if (o.moe_cpu_threads != serve::Options{}.moe_cpu_threads || util::env_set("XEN_MOE_CPU_THREADS"))
    mo.moe_cpu.threads = o.moe_cpu_threads;
  mo.moe_cpu.timeout_ms = o.moe_cpu_timeout_ms;
  mo.threads = o.threads;
  const std::optional<std::string_view> limit_env = util::env_text("XEN_EXCHANGE_LIMIT");
  const int limit = exchange_limit(o.expert_exchange, limit_env ? limit_env->data() : nullptr);
  // PP2: each stage has its own exchange, with the host mirror only. Without it the pools must pin every cold expert,
  // and the fast AVX2 path is off.
  mo.exchange.on = limit >= 0 && (!mo.pp2_tp4 || util::env_is_one("XEN_DIRECT_MIRROR"));
  mo.exchange.limit = std::max(0, limit);
  mo.exchange.cache_gib = checked_env_number("XEN_EXCHANGE_CACHE_GIB", mo.exchange.cache_gib, 0, 1e6, "GiB, 0 = no limit");
  return mo;
}

// Wraps StepAdapter when XEN_LOOKUP=0 in bare mode (m.draft_depth() == 0) so BatchEngine's
// draftless lookup-only handshake (conf_layouts(-1)) stays off even if CLI --lookup stayed at default 4.
class BareLookupDisabledStepModel final : public core::StepModel {
 public:
  explicit BareLookupDisabledStepModel(std::unique_ptr<core::StepModel> inner) : inner_(std::move(inner)) {}
  int slots() const override { return inner_->slots(); }
  int64_t capacity() const override { return inner_->capacity(); }
  int64_t vocab() const override { return inner_->vocab(); }
  int max_rows() const override { return inner_->max_rows(); }
  int step_rows_at(int sequences) const override { return inner_->step_rows_at(sequences); }
  int seg_rows_max() const override { return inner_->seg_rows_max(); }
  int prefill_chunk() const override { return inner_->prefill_chunk(); }
  void begin(int slot) override { inner_->begin(slot); }
  bool recover(const std::exception &e) override { return inner_->recover(e); }
  void note_prompt(int slot, int64_t total, int64_t restored) override { inner_->note_prompt(slot, total, restored); }
  void note_restored(int slot, const int32_t *tokens, int64_t n) override { inner_->note_restored(slot, tokens, n); }
  void prefill(int slot, const int32_t *tokens, int n, int32_t next) override { inner_->prefill(slot, tokens, n, next); }
  bool prompt_logprobs() const override { return inner_->prompt_logprobs(); }
  void prefill_rows(int slot, const int32_t *tokens, int n, int32_t next, const RowsFn &on_rows) override {
    inner_->prefill_rows(slot, tokens, n, next, on_rows);
  }
  std::vector<int> draft_parents(int slot) const override { return inner_->draft_parents(slot); }
  bool verifies_trees(std::span<const int> slots, std::span<const int> rows) const override {
    return inner_->verifies_trees(slots, rows);
  }
  bool supports_native_tree() const override { return inner_->supports_native_tree(); }
  bool supports_sam_branch() const override { return inner_->supports_sam_branch(); }
  int draft_depth(int sequences) const override { return inner_->draft_depth(sequences); }
  int wide_depth() const override { return inner_->wide_depth(); }
  double spec_cost(int sequences, int rows) const override { return inner_->spec_cost(sequences, rows); }
  bool step_recorded() const override { return inner_->step_recorded(); }
  bool unequal_segments() const override { return inner_->unequal_segments(); }
  int layout_depth(int sequences) const override { return inner_->layout_depth(sequences); }
  double spec_cost_rows(int sequences, int rows, bool drafting) const override {
    return inner_->spec_cost_rows(sequences, rows, drafting);
  }
  bool unequal_classes() const override { return inner_->unequal_classes(); }
  std::vector<RowClasses> conf_layouts(int sequences) const override {
    if (sequences == -1) return {};
    return inner_->conf_layouts(sequences);
  }
  std::vector<float> draft_probs(int slot) const override { return inner_->draft_probs(slot); }
  int64_t kv_ahead(int depth) const override { return inner_->kv_ahead(depth); }
  std::vector<int32_t> first_drafts(int slot, int32_t first, int depth, int sequences) override {
    return inner_->first_drafts(slot, first, depth, sequences);
  }
  void draft_sampling(int slot, uint64_t key, uint64_t pos, float inv_t) override {
    inner_->draft_sampling(slot, key, pos, inv_t);
  }
  void verify(const std::vector<SpecSeg> &segs) override { inner_->verify(segs); }
  std::vector<std::vector<int32_t>> accept(const std::vector<SpecAccept> &a) override { return inner_->accept(a); }
  int32_t prefill_pick() override { return inner_->prefill_pick(); }
  void prefill_logits(std::vector<float> &row) override { inner_->prefill_logits(row); }
  void step(const std::vector<int> &slots, const int32_t *tokens) override { inner_->step(slots, tokens); }
  void picks(int rows, int32_t *out) override { inner_->picks(rows, out); }
  void logits(int rows, std::vector<float> &out) override { inner_->logits(rows, out); }
  int cand_tiles() const override { return inner_->cand_tiles(); }
  int logits_cands(int rows, int T, std::vector<int32_t> &ids, std::vector<float> &vals) override {
    return inner_->logits_cands(rows, T, ids, vals);
  }
  int64_t kv_pool_tokens() const override { return inner_->kv_pool_tokens(); }
  int64_t kv_free_tokens() const override { return inner_->kv_free_tokens(); }
  bool kv_reserve(int slot, int64_t tokens) override { return inner_->kv_reserve(slot, tokens); }
  void kv_release(int slot) override { inner_->kv_release(slot); }
  int snap_capacity() const override { return inner_->snap_capacity(); }
  std::optional<uint64_t> snap_host_bytes() const override { return inner_->snap_host_bytes(); }
  int snap_save(int slot) override { return inner_->snap_save(slot); }
  void snap_restore(int slot, int id) override { inner_->snap_restore(slot, id); }
  void snap_fork(int dst, int src, int id) override { inner_->snap_fork(dst, src, id); }
  void snap_free(int id) override { inner_->snap_free(id); }
  bool snap_live(int slot) const override { return inner_->snap_live(slot); }
  int64_t snap_prompt_min(int id) const override { return inner_->snap_prompt_min(id); }
  void resume(int slot) override { inner_->resume(slot); }
  void kv_trim(int slot, int64_t tokens) override { inner_->kv_trim(slot, tokens); }
  int64_t kv_held_tokens(int slot) const override { return inner_->kv_held_tokens(slot); }
  int kv_page_tokens() const override { return inner_->kv_page_tokens(); }
  int snap_align() const override { return inner_->snap_align(); }
  bool prefix_strict() const override { return inner_->prefix_strict(); }
  bool snap_unmarked() const override { return inner_->snap_unmarked(); }
  bool kv_fork_shares() const override { return inner_->kv_fork_shares(); }
  int ram_prefix_capacity() const override { return inner_->ram_prefix_capacity(); }
  bool ram_prefix_save(int slot, int64_t pos, std::span<const int32_t> tokens) override {
    return inner_->ram_prefix_save(slot, pos, tokens);
  }
  int ram_prefix_find(std::span<const int32_t> tokens, int64_t min_tokens, int64_t &pos) const override {
    return inner_->ram_prefix_find(tokens, min_tokens, pos);
  }
  void ram_prefix_restore(int dst, int entry_id) override { inner_->ram_prefix_restore(dst, entry_id); }
  std::optional<StoreShape> store_shape() const override { return inner_->store_shape(); }
  std::vector<StoreRun> store_runs(int card, int slot, int page0, int n) const override { return inner_->store_runs(card, slot, page0, n); }
  std::function<void()> store_fence(int slot) override { return inner_->store_fence(slot); }
  void store_read(int card, const std::vector<StoreRun> &from, char *to) override { inner_->store_read(card, from, to); }
  void store_write(int card, const std::vector<StoreRun> &to, const char *from) override { inner_->store_write(card, to, from); }
  StoreState store_state(int id) override { return inner_->store_state(id); }
  StoreState store_state_new() override { return inner_->store_state_new(); }
  void store_state_meta(int id, const std::string &meta) override { inner_->store_state_meta(id, meta); }

 private:
  std::unique_ptr<core::StepModel> inner_;
};

class Backend final : public serve::Backend {
 public:
  Backend(const serve::Options &o, const model::ModelConfig &cfg) : o_(o) {
    (void)cfg;  // the model reads config.json itself
    const std::optional<std::string_view> rank_text = util::env_text("XEN_HOT_RANK_FILE");  // unset, empty or "0": --hot-rank
    const char *rank_env = rank_text && !rank_text->empty() && *rank_text != "0" ? rank_text->data() : nullptr;
    o_.hot_rank = rank_file(o_.hot_rank, rank_env);  // before check_options: a file that does not exist is refused
    const bool rank_from_env = rank_env != nullptr && rank_env[0] != '\0';
    const ModelOptions mo = model_options(o_);
    step_graphs_ = mo.step_graphs;
    gpu_dspark_ = !mo.dspark_path.empty() && (mo.pp2_tp4 || (o_.tp >= 4 && !util::env_is_one("XEN_DS_DSPARK_HOST")));
    loader_ = std::make_unique<l0::Loader>(l0::Loader::open());
    const auto cards = serve::cards_for(*loader_, mo.pp2_tp4 ? 8 : o_.tp, o_.card, "deepseek41", false, true, true);  // TP2, TP4 or TP8
    // queue profiling only for XEN_PF_PROFILE (Model::gpu_span_ms on eager steps)
    fab_ = std::make_unique<Fabric>(*loader_, cards, util::env_flag("XEN_PF_PROFILE"));
    model_ = std::make_unique<Model>(*loader_, *fab_, o_.model_dir, mo);
    Model &m = *model_;
    const auto &ls = m.load_stats();
    std::string dense_gib, hot_gib;  // "4.81 / 4.81", one figure per card
    for (int c = 0; c < m.cards(); ++c) {
      char b[48];
      std::snprintf(b, sizeof b, "%s%.2f", c ? " / " : "", static_cast<double>(ls.dense_bytes[static_cast<size_t>(c)]) / kGiB);
      dense_gib += b;
      std::snprintf(b, sizeof b, "%s%.2f", c ? " / " : "", static_cast<double>(ls.hot_bytes[static_cast<size_t>(c)]) / kGiB);
      hot_gib += b;
    }
    std::fprintf(stderr,
                 "server: %s loaded in %.1f s (TP%d; dense %.1f s, experts %.1f s); %d slots x %lld tokens; dense %s GiB; hot experts %lld "
                 "(%s GiB), cold %lld (%.2f GiB, read from the GGUF page cache); free VRAM before the experts %.2f GiB, --reserve %.2f GiB\n",
                 m.two_handoffs() ? "PP2 group A" : mo.pp2_tp4 ? "PP2 stage 1" : "model", ls.total_s, m.cards(), ls.dense_s, ls.experts_s, m.slots(), static_cast<long long>(m.capacity()), dense_gib.c_str(),
                 static_cast<long long>(ls.hot_experts), hot_gib.c_str(), static_cast<long long>(ls.cold_experts),
                 static_cast<double>(ls.cold_bytes) / kGiB, ls.free_after_dense_gib, mo.reserve_gib);
    std::fprintf(stderr, "server: attention state of a sequence: %.2f MiB of VRAM per card; %d slots: %.2f MiB per card, taken before the hot experts\n",
                 static_cast<double>(ls.slot_bytes) / 1048576.0, m.slots(), static_cast<double>(ls.slot_bytes) * m.slots() / 1048576.0);
    if (o_.moe_cpu == "off" && m.moe_cpu_on())
      std::fprintf(stderr, "server: --moe-cpu off taken as auto: arch deepseek41 computes every cold expert on the CPU pool\n");
    std::fprintf(stderr, "server: MoE CPU path %s\n", ls.moe_cpu.c_str());
    std::fprintf(stderr, "server: expert exchange %s (%s)\n", ls.exchange.c_str(),
                 mo.pp2_tp4 && !mo.exchange.on ? "PP2 needs XEN_DIRECT_MIRROR=1 for it" : o_.expert_exchange == "off" ? "--expert-exchange off"
                 : !util::env_set("XEN_EXCHANGE_LIMIT") ? "the default limit 2; XEN_EXCHANGE_LIMIT=0 turns it off"
                                                    : "XEN_EXCHANGE_LIMIT");
    std::fprintf(stderr, "server: prompt group pass %s\n", ls.prompt_group.c_str());
    std::fprintf(stderr, "server: hot-expert ranking %s\n",
                 o_.hot_rank.empty() ? "none (--hot-rank empty): the default placement"
                                     : (o_.hot_rank + (rank_from_env ? " (XEN_HOT_RANK_FILE; read at load, not recorded)" : " (read at load, not recorded)")).c_str());
    std::fprintf(stderr, "server: after the load: anon %.2f GiB, MemAvailable %.1f GiB\n", static_cast<double>(anon_kib()) / 1048576.0,
                 static_cast<double>(mem_available_kib()) / 1048576.0);
    DSparkOptions spark;
    const int lookup_len = spark::resolve_lookup_len(util::env_int_or("XEN_LOOKUP", o_.lookup), o_.lookup);
    spark.lookup = lookup_len;
    if (m.draft_depth()) {
      const auto depths = util::env_text("XEN_DRAFT_DEPTHS").value_or(o_.draft_depths);
      if (!serve::parse_draft_depths(std::string(depths), spark.depths))
        throw serve::OptionError(option_rule(), "XEN_DRAFT_DEPTHS expects 1..16 comma-separated depths for active batch sizes 1..16");
      if (!spark.depths.empty() && !spark.depths.front() &&
          std::any_of(spark.depths.begin(), spark.depths.end(), [](int d) { return d > 0; }))
        throw serve::OptionError(option_rule(), "DSpark requires a positive first depth to enable speculative decoding");
      const int beam_env = util::env_int_or("XEN_DSPARK_BEAM_TREE", 0);
      const int beam_nodes = beam_env == 1 ? spark::markov_tree_max_nodes : (beam_env > 1 ? std::clamp(beam_env, 2, spark::markov_tree_max_nodes) : 0);
      spark.tree = std::max(util::env_int_or("XEN_DRAFTER_TREE", o_.drafter_tree), beam_nodes);
      spark.tree_seqs = util::env_int_or("XEN_DRAFTER_TREE_SEQS", o_.drafter_tree_seqs);
      if (spark.tree > 0 && spark.tree_seqs > 0)
        std::fprintf(stderr, "server: DeepSeek 4.1 DSpark verification: %s\n",
                     !m.tree_enabled() ? "chain"
                     : m.beam_tree_enabled() ? "native M=4 Markov beam tree at B=1"
                     : (spark.tree == 2 || spark.tree >= 8) ? "native Tree-8 (two alternate leaves) at B=1"
                                                            : "native Tree-7 (one alternate leaf) at B=1");
      std::fprintf(stderr, "server: DSpark sidecar %s\n", mo.dspark_path.c_str());
      spark.cutoff = static_cast<float>(checked_env_number("XEN_DRAFT_CONF_CUT", o_.drafter_cut, 0, 1, "probability in [0, 1]"));
      if (const auto vl = util::env_text("XEN_DSPARK_VARLEN"); vl && !vl->empty()) {
        spark.varlen = (*vl == "0") ? 0 : 1;
      } else if (spark.tree > 0 || m.slots() > 1 || m.step_rows_cap() > kStepRowsDefault) {
        spark.varlen = 1;
      }
      spark.coarse_buckets = spark.varlen == 0 ? 0 : -1;
    }
    if (o_.prefix_cache && o_.prefix_cache_gib > 0) m.enable_prefix_cache(o_.prefix_cache_gib);
    max_tree_nodes_ = spark.tree;
    const auto [chunk, align] = prompt_calls(o_, m.cards(), m.slots(), m.prompt_group_rows(), !ls.cold_experts, mo.pp2_tp4, m.two_handoffs());
    auto a = std::make_unique<StepAdapter<Model>>(m, chunk, std::move(spark), align);
    draft_depth_b1_ = a->draft_depth(1);
    if (m.draft_depth()) {
      const auto &sched = a->schedule();
      const bool win_on = sched.supports_verify_window() && sched.varlen_het();
      std::fprintf(stderr,
                   "server: DSpark scheduler: step_rows_cap=%d, U(R) MoE NNLS (E=%d, k=%d), zero-pad BatchWindow=%s, coarse tail buckets=%s\n",
                   m.step_rows_cap(), DraftCostNNLS::kDefaultExperts, DraftCostNNLS::kDefaultTopK,
                   win_on ? "on" : "off", sched.coarse_buckets_enabled() ? "on" : "off");
    }
    if (align > 1 && m.snap_capacity() == 0)
      std::fprintf(stderr, "server: grouped prefill during decode aligns to %d rows (set --prefill-chunk for latency control)\n", align);
    a->on_begin([this] { request_begin(); });
    meter_ = std::make_unique<StepMeter>([this] { return model_->background_read_bytes(); });
    a->meter(meter_.get());
    if (!m.draft_depth() && lookup_len == 0)
      adapter_ = std::make_unique<BareLookupDisabledStepModel>(std::move(a));
    else
      adapter_ = std::move(a);
    if (o_.slots != m.slots())
      std::fprintf(stderr, "server: --slots %d: arch deepseek41 holds 1..%d sequences, so %d slots (other requests wait in the queue)\n", o_.slots, kMaxSlots, m.slots());
    std::fprintf(stderr, "server: prompts run %s, %d tokens per prefill call (%s); a decode step carries one row of each decoding sequence (up to %d)\n",
                 m.prompt_group_rows() > 0 ? "as prompt groups" : ("on the decode kernels in steps of up to " + std::to_string(m.step_rows_cap()) + " rows").c_str(),
                 adapter_->prefill_chunk(),
                 o_.prefill_chunk > 0 ? "--prefill-chunk" : m.prompt_group_rows() > 0 ? "group default" : "the default 512",
                 m.slots());
    std::fprintf(stderr, "server: drafter %s, depth %d. %s\n", drafter().c_str(), adapter_->draft_depth(1),
                 m.kv_fork_shares() ? "KV pool shared (CoW KvPages)" : "KV fixed for each slot");
    serve::log_prefix_cache(m.snap_capacity(), static_cast<double>(m.snap_host_bytes()), 0.0, o_, true, 0);
    std::fprintf(stderr, "server: the counts of a request are logged when the next request starts and at exit (the engine has no end-of-request call); with several requests at once they are the counts of all of them between two starts\n");
    // --wait-warm S, else XEN_WAIT_WARM_S: the first request waits for the cold experts' warm read (at most S s)
    const char *ww = util::env_value("XEN_WAIT_WARM_S");
    const int wait_s = o_.wait_warm_s > 0 ? o_.wait_warm_s : ww != nullptr ? std::atoi(ww) : 0;
    if (wait_s > 0) m.wait_warm(wait_s);
    mem_thread_ = std::thread([this] { mem_log(); });
  }

  void drain() override {
    if (!model_) return;
    model_->store_close();
    model_->drain();
  }
  // The last request's counts, the wire error words (sticky, OR of both cards; 0 = none) and the CPU pool's counts.
  ~Backend() override {
    {
      std::lock_guard<std::mutex> lk(mu_);
      stop_ = true;
    }
    cv_.notify_all();
    if (mem_thread_.joinable()) mem_thread_.join();
    if (!model_) return;
    request_end();
    std::fprintf(stderr, "server: all requests: deepseek41: %s\n", Model::hit_line(model_->hit_stats()).c_str());
    if (auto *x = model_->exchange()) std::fprintf(stderr, "server: expert exchange since load: %s\n", x->stats_line().c_str());
    try {
      const auto cs = model_->moe_cpu_stats();
      std::fprintf(stderr, "server: wire errors at exit: %u (0 = no mailbox/wire timeout); MoE CPU pool: %llu requests, %llu experts, %llu slow, %llu timeouts, longest %.0f us\n",
                   model_->wire_errors(), static_cast<unsigned long long>(cs.requests), static_cast<unsigned long long>(cs.experts),
                   static_cast<unsigned long long>(cs.slow), static_cast<unsigned long long>(cs.timeouts), cs.max_us);
    } catch (...) {
      std::fprintf(stderr, "server: wire errors at exit: unknown (the read failed)\n");
    }
  }

  core::StepModel &step_model() override { return *adapter_; }
  std::vector<server::Device> devices() const override { return serve::devices_of(*loader_, *fab_); }
  std::string drafter() const override {
    if (!model_->draft_depth()) return "none";
    if (util::env_is_one("XEN_DS41_PP2_TP4")) return "dspark-tp4-socket1";
    if (model_->cards() == 2 || util::env_is_one("XEN_DS_DSPARK_HOST")) return "dspark-host";
    return "dspark-tp" + std::to_string(model_->cards());
  }
  int64_t vocab() const override { return model_->config().vocab; }
  double prefill_part_ms() const override { return measure_prefill_chunk_ms(); }
  std::vector<int32_t> stop_ids() const override {
    const auto &c = model_->config();
    std::vector<int32_t> ids;
    if (c.eos >= 0 && c.eos < c.vocab) ids.push_back(static_cast<int32_t>(c.eos));
    return ids;
  }

  void start(core::BatchEngine &be, const text::Tokenizer &tok, bool warmup) override {
    if (!warmup) return;
    Model &m = *model_;
    // Two short requests through the engine: greedy (a whole prompt step, then decode steps), and sampled with
    //    logprobs (the host logits path). The CPU pool and the first-use costs are paid before the first user request.
    const auto para = tok.encode("The river runs past the old mill, where the miller kept a ledger of every sack of grain that came in from the farms. ");
    std::vector<int32_t> text;
    while (!para.empty() && static_cast<int>(text.size()) < m.step_rows_cap()) text.insert(text.end(), para.begin(), para.end());
    text.resize(static_cast<size_t>(std::min<int64_t>(m.step_rows_cap(), m.capacity() / 2)));
    core::WarmRequest g;
    g.prompt = text;
    g.params.temperature = 0;
    g.params.max_tokens = 8;
    g.params.ignore_eos = true;
    core::WarmRequest s = g;
    s.params.temperature = 0.7f;
    s.params.top_p = 0.9f;
    s.params.has_seed = true;
    s.params.seed = 1;
    s.params.max_tokens = 4;
    s.params.logprobs = 2;
    warm_ = true;
    std::vector<std::vector<core::WarmRequest>> waves = {{g}, {s}};
    if (m.slots() > 1) waves.push_back(std::vector<core::WarmRequest>(static_cast<size_t>(m.slots()), g));  // the decode step of every slot
    const double ms = warm_up_or_recover(be, m, waves);  // a pool timeout in it: the model recovers, the server goes on
    request_end();
    if (ms >= 0.0) prewarm_step_graphs(m, text);
    warm_ = false;
    m.reset_hit_stats();  // the totals count the user requests only
    req_n_ = 0;
    std::fprintf(stderr, "server: warm-up took %.0f ms\n", ms);
  }

 private:
  struct Counts {
    Model::HitStats hit;
    Model::MoeCpuStats cpu;
    common::ExchangeStats xchg;
    common::IqDirectStats direct;
  };
  Counts counts() const {
    Counts c;
    c.hit = model_->hit_stats();
    c.cpu = model_->moe_cpu_stats();
    if (const auto *x = model_->exchange()) c.xchg = x->stats();
    c.direct = model_->direct_stats();
    return c;
  }
  // The counts of one request: from its begin to the next request's begin (or the exit).
  void request_begin() {
    request_end();
    req0_ = counts();
    model_->direct_stats(true);  // the longest read counts from here
    meter_->reset();
    req_open_ = true;
    ++req_n_;
  }
  void request_end() {
    if (!req_open_) return;
    req_open_ = false;
    (void)measure_prefill_chunk_ms();
    const Counts now = counts();
    const auto d = Model::hit_delta(now.hit, req0_.hit);
    if (d.decode_steps + d.prompt_steps == 0) return;
    const char *w = warm_ ? "warm-up " : "";
    std::fprintf(stderr, "server: %srequest %d: deepseek41: %s\n", w, req_n_, Model::hit_line(d).c_str());
    std::fprintf(stderr, "server: %srequest %d: %s\n", w, req_n_, meter_->line().c_str());
    if (now.direct.on)
      std::fprintf(stderr, "server: %srequest %d: %s\n", w, req_n_, direct_line(now.direct, req0_.direct, meter_->tokens()).c_str());
    const auto &c1 = now.cpu, &c0 = req0_.cpu;
    std::fprintf(stderr, "server: %srequest %d: MoE CPU pool: %llu requests, %llu experts, %llu slow, %llu timeouts\n", w, req_n_,
                 static_cast<unsigned long long>(c1.requests - c0.requests), static_cast<unsigned long long>(c1.experts - c0.experts),
                 static_cast<unsigned long long>(c1.slow - c0.slow), static_cast<unsigned long long>(c1.timeouts - c0.timeouts));
    if (model_->exchange()) {
      const auto &x1 = now.xchg, &x0 = req0_.xchg;
      const int64_t steps = x1.steps - x0.steps;
      std::fprintf(stderr, "server: %srequest %d: expert exchange: hit rate %.1f %% over %lld decode steps, %lld copies (%.2f for each step), %lld dropped (%lld not in "
                   "the page cache), late boundaries %lld (worker) + %lld (copies), %lld page drops\n", w, req_n_,
                   x1.picks > x0.picks ? 100.0 * static_cast<double>(x1.hot_picks - x0.hot_picks) / static_cast<double>(x1.picks - x0.picks) : 0.0,
                   static_cast<long long>(steps), static_cast<long long>(x1.exchanges - x0.exchanges),
                   steps > 0 ? static_cast<double>(x1.exchanges - x0.exchanges) / static_cast<double>(steps) : 0.0,
                   static_cast<long long>(x1.dropped - x0.dropped), static_cast<long long>(x1.skipped_cold - x0.skipped_cold),
                   static_cast<long long>(x1.late_worker - x0.late_worker), static_cast<long long>(x1.late_copy - x0.late_copy),
                   static_cast<long long>(x1.page_drops - x0.page_drops));
    }
  }
  // MemAvailable every 10 s: other processes can grow and take page cache from the cold experts.
  void mem_log() {
    std::unique_lock<std::mutex> lk(mu_);
    while (!cv_.wait_for(lk, std::chrono::seconds(10), [this] { return stop_; }))
      std::fprintf(stderr, "server: MemAvailable %.1f GiB, anon %.2f GiB\n", static_cast<double>(mem_available_kib()) / 1048576.0,
                   static_cast<double>(anon_kib()) / 1048576.0);
  }

  double measure_prefill_chunk_ms() const {
    std::lock_guard<std::mutex> lk(pf_ema_mu_);
    if (model_) {
      const auto &gs = model_->group_stats();
      if (gs.calls > last_pf_calls_ && gs.total_ms >= last_pf_total_ms_) {
        const double delta_ms = gs.total_ms - last_pf_total_ms_;
        const int delta_calls = gs.calls - last_pf_calls_;
        const double call_ms = delta_ms / static_cast<double>(delta_calls);
        if (call_ms > 0.0)
          pf_chunk_ema_ms_ = pf_chunk_ema_ms_ <= 0.0 ? call_ms : (0.75 * pf_chunk_ema_ms_ + 0.25 * call_ms);
        last_pf_calls_ = gs.calls;
        last_pf_total_ms_ = gs.total_ms;
      } else if (gs.calls == 0 && pf_chunk_ema_ms_ <= 0.0) {
        const auto &st = model_->times();
        const double step_ms = st.submit + st.wait;
        if (step_ms > 0.0) pf_chunk_ema_ms_ = step_ms;
      }
    }
    if (pf_chunk_ema_ms_ > 0.0) return pf_chunk_ema_ms_;
    return (model_ && model_->cards() >= 8) ? 25.0 : 35.0;
  }

  // The graphs of the batched verify at this CSA bound (slot 0 holds the prompt that gives it, the other slots are
  // empty): a burst of requests records them otherwise in its first steps, each a pause for every stream. First the
  // zero-pad windows (one graph per row bucket), then one depth for all slots (one graph per depth).
  int prewarm_batch_graphs(Model &m, const std::vector<int32_t> &unit, bool kv_shared, double budget_ms) {
    constexpr int kWide = 5;
    const int cap = m.step_rows_cap(), n = m.slots(), most = std::min(cap, adapter_->step_rows_at(n));
    std::vector<int32_t> toks(kWide);
    for (size_t i = 0; i < toks.size(); ++i) toks[i] = unit[i % unit.size()];
    std::vector<std::vector<int>> plans;  // rows of slot 0, 1, ...
    for (const int r : {16, 24, 32, 48, 64, 12, 8}) {
      std::vector<int> p{1};  // one row, then up to kWide each: never one depth for all
      for (int left = r - 1; left > 0; left -= kWide) p.push_back(std::min(left, kWide));
      if (r <= most && static_cast<int>(p.size()) <= n) plans.push_back(std::move(p));
    }
    for (int w = 2; w <= std::min(4, 1 + m.draft_depth()); ++w)
      if (n * w <= most) plans.emplace_back(static_cast<size_t>(n), w);
    const auto t0 = std::chrono::steady_clock::now();
    int recorded = 0;
    for (int s = 0; s < n; ++s) {
      spark::active_slot_sample_params()[static_cast<size_t>(s)] = {};
      if (s > 0) m.begin_sequence(s);
      if (s > 0 && kv_shared && !m.kv_reserve(s, kWide)) return 0;
    }
    for (const auto &p : plans) {
      if (std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() >= budget_ms) break;
      std::vector<core::StepModel::SpecSeg> segs;
      for (size_t s = 0; s < p.size(); ++s) segs.push_back({static_cast<int>(s), toks.data(), p[s]});
      const auto wins = pack_batch_windows(segs, [&](int s) { return m.position(s); }, n, m.capacity(), cap, true);
      m.begin_verify();
      m.verify_window(wins.front());
      if (m.step_recorded()) ++recorded;
      for (size_t s = 0; s < p.size(); ++s) m.discard_suffix(p[s], static_cast<int>(s));
    }
    return recorded;
  }

  // The same for PP2 x TP4, where the engine verifies two halves of the streams, one per lane, with two-phase commands.
  // This sends the same commands (verify_batch puts the logits of lane 0 elsewhere, so the engine would record its graphs
  // again). Slot 0 is in both halves: a half of empty slots only would get the smallest CSA bound.
  // With unequal_classes() the engine verifies two or more streams in a window step, whose graph depends on the row count
  // and not on each stream's share of it.
  int prewarm_pp2_graphs(Model &m, const std::vector<int32_t> &unit, bool kv_shared, double budget_ms) {
    const auto t0 = std::chrono::steady_clock::now();
    const int half = core::pp2_two_mb_first_half(m.slots());
    std::vector<int> slots;
    std::vector<int32_t> toks;
    int recorded = 0;
    for (int s = 0; s < half; ++s) {
      spark::active_slot_sample_params()[static_cast<size_t>(s)] = {};
      if (s > 0) m.begin_sequence(s);
      if (s > 0 && kv_shared && !m.kv_reserve(s, 1 + m.draft_depth())) return 0;
      slots.push_back(s);
    }
    for (int n = half; n >= 1; --n) {
      const int w = 1 + adapter_->draft_depth(std::min(2 * n, m.slots()));
      if (n * w > m.step_rows_cap()) continue;
      toks.resize(static_cast<size_t>(n * w));
      for (size_t i = 0; i < toks.size(); ++i) toks[i] = unit[i % unit.size()];
      for (int lane = 0; lane < 2; ++lane) {
        if (std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() >= budget_ms)
          return recorded;
        pp2::TwoPhaseCmd cmd{};
        cmd.lane = lane;
        cmd.slots = slots.data();
        cmd.count = n;
        cmd.tokens = toks.data();
        cmd.seg_rows = w;
        cmd.rows = n * w;
        std::vector<BatchWindow> wins;
        if (n > 1 && w > 1 && adapter_->unequal_classes()) {
          std::vector<core::StepModel::SpecSeg> segs;
          for (int s = 0; s < n; ++s) segs.push_back({s, toks.data() + s * w, w});
          wins = pack_batch_windows(segs, [&](int s) { return m.position(s); }, m.slots(), m.capacity(), n * w, false);
          cmd.window = &wins.front();
        }
        m.begin_verify();
        for (const auto op : {pp2::TwoPhaseOp::Stage0Start, pp2::TwoPhaseOp::Stage1Finish}) {
          cmd.op = op;
          (void)pp2::dispatch_two_phase(m, cmd);
        }
        if (m.step_recorded()) ++recorded;
        for (int s = 0; s < n; ++s) m.discard_suffix(w, s);
      }
    }
    return recorded;
  }

  void prewarm_step_graphs(Model &m, const std::vector<int32_t> &seed) {
    if (!step_graphs_ || m.config().layers != 40 || m.capacity() < 1024) return;
    const bool multi_bound = StepGraphKey::make(1, 0, 1024, 16384, 0, 0).bucket() !=
                             StepGraphKey::make(1, 0, 4096, 16384, 0, 0).bucket();
    const bool resident = m.load_stats().cold_experts == 0;
    const bool tree_on = m.tree_enabled() && gpu_dspark_ && m.draft_depth() > 0;
    const auto lin_rows = spark::prewarm_linear_rows(draft_depth_b1_, tree_on, max_tree_nodes_, m.step_rows_cap());
    const auto tree_rows = spark::prewarm_tree_rows(tree_on, max_tree_nodes_, m.step_rows_cap());
    const auto bounds = spark::prewarm_csa_bounds(m.capacity(), resident, multi_bound);
    if (bounds.empty() || (lin_rows.empty() && tree_rows.empty())) return;

    int max_r = 1;
    for (int r : lin_rows) max_r = std::max(max_r, r);
    for (int r : tree_rows) max_r = std::max(max_r, r);
    const int64_t vocab = m.config().vocab;
    std::vector<int32_t> unit;
    unit.reserve(seed.empty() ? 1u : seed.size());
    for (int32_t t : seed)
      if (t >= 0 && t < vocab) unit.push_back(t);
    if (unit.empty()) unit.push_back(1 < vocab ? 1 : 0);

    const bool kv_shared = m.kv_fork_shares() || m.kv_pool_tokens() > 0;
    struct Cleanup {
      Model &model;
      bool shared;
      std::mutex &pf_mu;
      int &pf_calls;
      double &pf_total;
      int used = 1;  // slots 0 .. used - 1
      ~Cleanup() {
        try {
          for (int s = 0; s < used; ++s) {
            model.begin_sequence(s);
            if (shared) model.kv_release(s);
          }
        } catch (...) {
        }
        spark::active_slot_sample_params()[0] = {};
        std::lock_guard<std::mutex> lk(pf_mu);
        const auto &gs = model.group_stats();
        pf_calls = gs.calls;
        pf_total = gs.total_ms;
      }
    } cleanup{m, kv_shared, pf_ema_mu_, last_pf_calls_, last_pf_total_ms_};

    const auto t0 = std::chrono::steady_clock::now();
    double batch_ms = 0;  // the batched graphs have a budget of their own
    auto elapsed_ms = [&] {
      return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() - batch_ms;
    };
    constexpr double kBudgetMs = 2600.0, kBatchBudgetMs = 1800.0, kPp2BudgetMs = 3000.0;
    const auto *pipe = dynamic_cast<const core::Pp2DecodePipeline *>(adapter_.get());
    const bool pp2_halves = pipe && pipe->pp2_2mb_enabled() && adapter_->draft_depth(m.slots()) > 0;
    const bool batched = m.slots() > 1 && adapter_->unequal_classes() && !util::env_is_one("XEN_DS41_PP2_TP4");
    int recorded = 0, recorded_batch = 0;
    std::string warmed_bounds;
    double pf_ms_per_tok = 0.0;
    const int pf_chunk = std::max(1, adapter_->prefill_chunk());
    std::vector<int32_t> prompt_buf;
    std::vector<int32_t> step_toks(static_cast<size_t>(max_r));
    for (int i = 0; i < max_r; ++i) step_toks[static_cast<size_t>(i)] = unit[static_cast<size_t>(i) % unit.size()];

    try {
      spark::active_slot_sample_params()[0] = {};
      m.begin_sequence(0);
      int64_t cur_pos = 0;
      for (const int64_t bound : bounds) {
        const int64_t target_pos = spark::prewarm_prompt_len_for_bound(bound, max_r, m.capacity());
        if (target_pos <= 0 || target_pos + max_r > m.capacity()) continue;
        if (cur_pos > 0) {
          const double el = elapsed_ms();
          const double est_pf = pf_ms_per_tok > 0.0 && target_pos > cur_pos
                                    ? pf_ms_per_tok * static_cast<double>(target_pos - cur_pos)
                                    : 0.0;
          if (el + est_pf >= kBudgetMs) break;
        }
        if (kv_shared && !m.kv_reserve(0, target_pos + 2 * max_r)) break;
        if (target_pos > cur_pos) {
          const int64_t delta = target_pos - cur_pos;
          const auto pf0 = std::chrono::steady_clock::now();
          int64_t rem = delta;
          while (rem > 0) {
            const int take = static_cast<int>(std::min<int64_t>(rem, pf_chunk));
            if (static_cast<int>(prompt_buf.size()) < take) {
              prompt_buf.resize(static_cast<size_t>(take));
              for (int i = 0; i < take; ++i)
                prompt_buf[static_cast<size_t>(i)] = unit[static_cast<size_t>(i) % unit.size()];
            }
            m.prompt(prompt_buf.data(), take, false, {}, 0);
            rem -= take;
          }
          const double pf_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - pf0).count();
          if (delta >= 512 && pf_ms > 0.0) pf_ms_per_tok = pf_ms / static_cast<double>(delta);
          cur_pos = m.position(0);
        }
        for (const int r : lin_rows) {
          if (elapsed_ms() >= kBudgetMs && recorded > 0) break;
          m.begin_verify();
          m.step(step_toks.data(), r, 0);
          if (m.step_recorded()) ++recorded;
          m.discard_suffix(r, 0);
        }
        for (const int r : tree_rows) {
          if (elapsed_ms() >= kBudgetMs && recorded > 0) break;
          const NativeTreeMask mask = spark::prewarm_tree_mask(r);
          m.begin_verify();
          m.verify_tree_mask(0, step_toks.data(), mask);
          if (m.step_recorded()) ++recorded;
          const int root_path[1] = {0};
          m.accept_tree_path(0, root_path, 1);
          m.discard_suffix(1, 0);
        }
        if ((batched || pp2_halves) && bound == 4096) {  // 2K-4K positions
          const double before = elapsed_ms();
          cleanup.used = m.slots();
          recorded_batch = pp2_halves ? prewarm_pp2_graphs(m, unit, kv_shared, kPp2BudgetMs)
                                      : prewarm_batch_graphs(m, unit, kv_shared, kBatchBudgetMs);
          batch_ms += elapsed_ms() - before;
        }
        if (!warmed_bounds.empty()) warmed_bounds += ", ";
        warmed_bounds += std::to_string(bound);
      }
      std::fprintf(stderr,
                   "server: StepGraph pre-warm recorded %d graph(s) in %.0f ms (bounds [%s], %zu linear + %zu tree buckets, multi-bound %s), %d batched in %.0f ms\n",
                   recorded, elapsed_ms(), warmed_bounds.c_str(), lin_rows.size(), tree_rows.size(),
                   multi_bound ? "on" : "off", recorded_batch, batch_ms);
    } catch (const std::exception &e) {
      m.recover_after_pool_timeout(kRecoverWaitMs);
      std::fprintf(stderr, "server: StepGraph pre-warm skipped after error (%s); server continues\n", e.what());
    }
  }

  serve::Options o_;
  bool step_graphs_ = false;
  bool gpu_dspark_ = false;
  int draft_depth_b1_ = 0;
  int max_tree_nodes_ = 0;
  std::unique_ptr<l0::Loader> loader_;
  std::unique_ptr<Fabric> fab_;
  std::unique_ptr<Model> model_;
  std::unique_ptr<StepMeter> meter_;
  std::unique_ptr<core::StepModel> adapter_;
  Counts req0_;  // the counts at the open request's begin
  int req_n_ = 0;
  bool req_open_ = false, warm_ = false;
  mutable std::mutex pf_ema_mu_;
  mutable int last_pf_calls_ = 0;
  mutable double last_pf_total_ms_ = 0.0;
  mutable double pf_chunk_ema_ms_ = 0.0;
  std::mutex mu_;
  std::condition_variable cv_;
  bool stop_ = false;
  std::thread mem_thread_;
};

}  // namespace

serve::BackendEntry serve_entry() {
  return {"deepseek41", {"deepseek41"},
          [](const serve::Options &o, const model::ModelConfig &cfg, std::string_view) -> std::unique_ptr<serve::Backend> { return std::make_unique<Backend>(o, cfg); },
          nullptr};
}

}  // namespace xenithium::arch::deepseek41
