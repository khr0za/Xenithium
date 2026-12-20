// Xenithium · GLM-5.3-Flash's serving backend (arch glm53): TP2 on cards 0 and 1 or TP4 on cards 0-3 (--tp 4), one
// sequence at a time. The hot experts fill the VRAM that the dense weights, the states and --reserve leave (at TP4 every
// expert of the UD-IQ2_XXS set fits); the MoE CPU pool computes every cold expert. Prompts run as prompt groups
// (model_group.cpp: layer by layer over up to 4,096 rows), or with XEN_PROMPT_GROUP=0 through the decode entries in
// steps of up to 32 rows (step_model.hpp).
// --mtp DIR: the MTP drafter (block 45 from the sidecar xenithium-glm53-mtp-pack wrote; mtp_drafter.hpp), --mtp-depth 1..3 drafts per verify step while one
// sequence decodes. With --slots 2.. every decoding sequence drafts (model.hpp: batched drafting): up to 2 drafts each, the
// engine picks 0, 1 or 2 per number of sequences from its step times; XEN_MTP_BATCH_DEPTH=1|2 fixes the depth, 0 turns
// batched drafting off (one row of each sequence, no drafts). The prefix cache (--prefix-cache, --prefix-cache-gib), with
// the drafter too. No vision. The warm-up records the main step graphs ahead and runs two short requests.
#include "xenithium/arch/glm53/serve.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

#include "prompt_group_memory.hpp"
#include "xenithium/arch/glm53/model.hpp"
#include "xenithium/arch/glm53/mtp_drafter.hpp"
#include "xenithium/arch/glm53/step_model.hpp"
#include "xenithium/rt/fabric.hpp"
#include "xenithium/rt/l0.hpp"
#include "xenithium/util/env.hpp"

namespace xenithium::arch::glm53 {

namespace {

// The rule each refusal of this arch's serve code names (serve::OptionError). glm53 has no settings profile yet
// (model::ArchEntry::settings is null: every setting applies), so no profile lists it.
const settings::Rule &option_rule() {
  static const settings::Rule r{.id = "glm53.options", .kind = settings::RuleKind::refuses, .why = "an option arch glm53 does not take",
                                .stage = settings::Stage::settings, .backend_checked = true};
  return r;
}

constexpr double kGiB = 1073741824.0;
// Prompt tokens per prefill call when --prefill-chunk is 0. With one slot no request decodes beside a prompt, so the
// size only sets how often the engine looks at cancels and new submits between calls (16 steps of 32 rows).
constexpr int kDefaultPrefillChunk = 512;

// A numeric env setting: `def` when unset or empty. Throws serve::OptionError when it is not a number in [lo, hi].
double checked_env_number(const char *name, double def, double lo, double hi, const char *what) {
  const std::optional<std::string_view> text = util::env_text(name);
  if (!text || text->empty()) return def;
  const char *v = text->data();  // the environment's NUL-terminated text
  char *end = nullptr;
  const double x = std::strtod(v, &end);
  if (end == v || *end != '\0' || !(x >= lo && x <= hi))
    throw serve::OptionError(option_rule(),std::string(name) + "=" + v + ": " + what);
  return x;
}

// The server's settings as the device model's options. Throws serve::OptionError for a setting this arch cannot honour.
ModelOptions model_options(const serve::Options &o) {
  if (o.hot > 0)
    throw serve::OptionError(option_rule(),"--hot " + std::to_string(o.hot) + ": arch glm53 takes no hot-expert count. The hot experts fill the free VRAM less --reserve GIB");
  if (!o.drafter_model.empty()) throw serve::OptionError(option_rule(),"--drafter-model: arch glm53 drafts with its own MTP block only (--mtp DIR, the sidecar of xenithium-glm53-mtp-pack)");
  if (o.vision != 0) throw serve::OptionError(option_rule(),"--vision 1: arch glm53 has no vision tower");
  const ModelOptions def{};
  const int rows = o.step_rows_or(def.step_rows_cap);
  if (rows < 1 || rows > def.step_rows_cap)
    throw serve::OptionError(option_rule(),"--step-rows " + std::to_string(o.step_rows) + ": arch glm53 steps carry 1.." + std::to_string(def.step_rows_cap) + " rows");
  // --moe-cpu-pct, --moe-cpu-min-cold and --moe-cpu-min-rows do not apply: no kernel reads a cold expert, so the CPU
  // pool computes every one.
  if (!o.moe_cpu_cores.empty())
    throw serve::OptionError(option_rule(),"--moe-cpu-cores: arch glm53 places its CPU pools itself (card c on cores c x --moe-cpu-threads and up)");
  if (!o.hot_rank.empty() && !std::filesystem::is_regular_file(o.hot_rank))
    throw serve::OptionError(option_rule(),"--hot-rank " + o.hot_rank + ": no such file. Arch glm53 reads the ranking at load and records none while serving");
  ModelOptions mo;
  mo.context = o.context;
  mo.step_rows_cap = rows;
  mo.hot_bytes_per_card = -1;  // the free VRAM after the rest, less reserve_gib
  // The server's --reserve default (0.25) is too small here: the prompt group's scratch is placed after the hot experts.
  // Unset, the model's default applies.
  if (o.reserve_gib != serve::Options{}.reserve_gib) mo.reserve_gib = o.reserve_gib;
  mo.rank_file = o.hot_rank;
  // the cold experts need the pool: off (the server's default) is taken as auto
  mo.moe_cpu.mode = o.moe_cpu == "off" ? "auto" : o.moe_cpu;
  mo.moe_cpu.threads = o.moe_cpu_threads;
  mo.moe_cpu.timeout_ms = o.moe_cpu_timeout_ms;
  mo.graphs = o.graphs;
  mo.threads = o.threads;
  // The live expert exchange, on at limit 4 unless XEN_EXCHANGE_LIMIT says otherwise (docs/server-env.md): on a long
  // decode, 2 copies a step give most of the gain and 4 a little more. --expert-exchange is qwen38's flag and the
  // launcher sets it, so this arch does not read it.
  mo.exchange.on = true;
  mo.exchange.limit = 4;
  if (const std::optional<std::string_view> v = util::env_text("XEN_EXCHANGE_LIMIT"); v && !v->empty()) {
    char *end = nullptr;
    const long n = std::strtol(v->data(), &end, 10);
    if (*end != '\0' || n < 0 || n > common::ExpertExchange::kMaxLimit)
      throw serve::OptionError(option_rule(),"XEN_EXCHANGE_LIMIT=" + std::string(*v) + ": 0.." + std::to_string(common::ExpertExchange::kMaxLimit) + " exchanges per step (unset or empty = 4, 0 = off)");
    mo.exchange.on = n > 0;
    mo.exchange.limit = static_cast<int>(n);
  }
  mo.exchange.cache_gib = checked_env_number("XEN_EXCHANGE_CACHE_GIB", mo.exchange.cache_gib, 0, 1e6, "GiB, 0 = no limit");
  // A fixed hot budget per card, whatever the free VRAM (docs/server-env.md).
  if (const double gib = checked_env_number("XEN_HOT_GIB", -1, 0, 1e6, "GiB of hot experts per card"); gib >= 0)
    mo.hot_bytes_per_card = static_cast<int64_t>(gib * kGiB);
  mo.exchange.read_ms = static_cast<int>(checked_env_number("XEN_EXCHANGE_READ_MS", mo.exchange.read_ms, 0, 60000, "ms, 0..60000"));
  // The prompt group pass, on by default in the server: on a long prompt it reaches the first token about 5x sooner than
  // the step path, with the same greedy picks. Each XEN_PROMPT_* env value overrides its field; XEN_PROMPT_GROUP=0 = off.
  // The probe keeps the model's defaults (all off): it is the measuring tool.
  mo.prompt_group.rows = kDefaultPromptGroupRows;
  mo.retain_layer_routes = false;
  mo.prompt_group.stream_experts = true;
  mo.prompt_group.stream_overlap = true;
  mo.prompt_group.stream_xchg = true;
  mo.prompt_group.stream_few = 0;
  mo.slots = std::clamp(o.slots, 1, kMaxSlots);  // --slots: sequences at once, each with the whole --context
  // --mtp DIR: the MTP drafter from the block-45 sidecar in DIR; `self` (the catalog's word) or `auto` = the folder mtp
  // in the model folder. One decoding sequence then verifies its token + --mtp-depth drafts per step.
  if (!o.mtp.empty()) {
    const std::filesystem::path dir = o.mtp == "self" || o.mtp == "auto" ? std::filesystem::path(o.model_dir) / "mtp" : std::filesystem::path(o.mtp);
    if (!std::filesystem::is_regular_file(dir / kMtpDenseFile) || !std::filesystem::is_regular_file(dir / kMtpExpertFile))
      throw serve::OptionError(option_rule(),"--mtp " + o.mtp + ": " + dir.string() + " is not an MTP sidecar (it needs " + kMtpDenseFile + " and " + kMtpExpertFile +
                               "). Make one from the model's GGUF folder: xenithium-glm53-mtp-pack --gguf DIR --out " + dir.string());
    const int most = std::min(kSpecRowsMax, rows) - 1;
    if (o.mtp_depth < 1 || o.mtp_depth > most)
      throw serve::OptionError(option_rule(),"--mtp-depth " + std::to_string(o.mtp_depth) + ": arch glm53 drafts 1.." + std::to_string(most) + " tokens per verify step");
    mo.mtp_dir = dir.string();
    mo.spec_rows = 1 + o.mtp_depth;
  }
  // Test only: speculative verify steps of 1 + N rows with the test drafter (Model::draft repeats the token): the
  // verify step and the rollback on the cards without the sidecar. Unset or empty = off.
  if (const std::optional<std::string_view> v = util::env_text("XEN_GLM_TEST_DRAFT"); v && !v->empty()) {
    if (!mo.mtp_dir.empty()) throw serve::OptionError(option_rule(),"XEN_GLM_TEST_DRAFT with --mtp: the test drafter takes the MTP drafter's place. Set one of them");
    char *end = nullptr;
    const long n = std::strtol(v->data(), &end, 10);
    if (*end != '\0' || n < 1 || n >= kSpecRowsMax || n >= rows)
      throw serve::OptionError(option_rule(),"XEN_GLM_TEST_DRAFT=" + std::string(*v) + ": 1.." + std::to_string(std::min(kSpecRowsMax, rows) - 1) + " drafts per verify step (unset or empty = off)");
    mo.spec_rows = 1 + static_cast<int>(n);
    mo.test_draft = true;
  }
  // Drafts per sequence while several decode: unset or empty = the engine picks 0..kBatchDepthMax; 1..kBatchDepthMax =
  // that many (fewer with --mtp-depth below it); 0 = none (one drafter state: the server before batched drafting).
  if (const std::optional<std::string_view> v = util::env_text("XEN_MTP_BATCH_DEPTH"); v && !v->empty()) {
    char *end = nullptr;
    const long n = std::strtol(v->data(), &end, 10);
    if (*end != '\0' || n < 0 || n > kBatchDepthMax)
      throw serve::OptionError(option_rule(),"XEN_MTP_BATCH_DEPTH=" + std::string(*v) + ": 0.." + std::to_string(kBatchDepthMax) + " drafts per sequence in a step of several (unset or empty = the engine picks)");
    mo.mtp_batch_depth = static_cast<int>(n);
  }
  mo.snap_gib = o.prefix_cache ? o.prefix_cache_gib : 0;  // the prefix cache's snapshots
  return mo;
}

class Backend final : public serve::Backend {
 public:
  Backend(const serve::Options &o, const model::ModelConfig &cfg) : o_(o) {
    (void)cfg;  // the model reads config.json itself
    const ModelOptions mo = model_options(o_);
    loader_ = std::make_unique<l0::Loader>(l0::Loader::open());
    const auto cards = serve::cards_for(*loader_, o_.tp, o_.card, "glm53", false, true, true);  // TP2, TP4 or TP8
    // queue profiling only for XEN_PF_PROFILE (Model::gpu_span_ms on eager steps) and XEN_PROFILE_STEP (the model's step profile)
    fab_ = std::make_unique<Fabric>(*loader_, cards, util::env_flag("XEN_PF_PROFILE") || util::env_flag("XEN_PROFILE_STEP"));
    model_ = std::make_unique<Model>(*loader_, *fab_, o_.model_dir, mo);
    const Model &m = *model_;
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
                 "server: model loaded in %.1f s (TP%d; dense %.1f s, experts %.1f s); %d slot(s) x %lld tokens; dense %s GiB; hot experts %lld "
                 "(%s GiB), cold %lld (%.2f GiB, read from the GGUF page cache); free VRAM before the experts %.2f GiB, --reserve %.2f GiB; hot budget %.3f GiB per card (hot experts + exchange spares); graphs %s\n",
                 ls.total_s, m.cards(), ls.dense_s, ls.experts_s, m.slots(), static_cast<long long>(m.capacity()), dense_gib.c_str(),
                 static_cast<long long>(ls.hot_experts), hot_gib.c_str(), static_cast<long long>(ls.cold_experts),
                 static_cast<double>(ls.cold_bytes) / kGiB, ls.free_after_dense_gib, mo.reserve_gib, static_cast<double>(ls.hot_budget) / kGiB, o_.graphs ? "on" : "off");
    if (o_.moe_cpu == "off" && m.moe_cpu_on())
      std::fprintf(stderr, "server: --moe-cpu off taken as auto: arch glm53 computes every cold expert on the CPU pool\n");
    std::fprintf(stderr, "server: MoE CPU path %s\n", ls.moe_cpu.c_str());
    std::fprintf(stderr, "server: expert exchange %s\n", ls.exchange.c_str());
    std::fprintf(stderr, "server: hot-expert ranking %s\n", o_.hot_rank.empty() ? "none (--hot-rank empty): the default placement" : (o_.hot_rank + " (read at load, not recorded)").c_str());
    // With the prompt group on, a prefill call of the group's rows runs as one group call (step_model.hpp): the default
    // chunk is the group's rows. A smaller --prefill-chunk runs the group in pieces of that size.
    const int g = m.prompt_group_rows();
    const int chunk = o_.prefill_chunk > 0 ? o_.prefill_chunk : std::max(kDefaultPrefillChunk, g);
    std::fprintf(stderr, "server: prompt group %s%s\n", ls.prompt_group.c_str(),
                 g > 0 && chunk < g ? (" (--prefill-chunk " + std::to_string(chunk) + " < the group's rows: groups of " + std::to_string(chunk) + ")").c_str() : "");
    adapter_ = make_step_model(*model_, chunk, [this] { request_begin(); });
    if (o_.slots != m.slots()) std::fprintf(stderr, "server: --slots %d: arch glm53 holds 1..%d sequences, so %d slots\n", o_.slots, kMaxSlots, m.slots());
    if (g == 0)
      std::fprintf(stderr, "server: prompts run on the decode kernels in steps of up to %d rows, %d tokens per prefill call; a decode step carries one row of each of up to %d sequences\n",
                   m.step_rows_cap(), adapter_->prefill_chunk(), m.slots());
    else
      std::fprintf(stderr, "server: a decode step carries one row of each of up to %d sequences\n", m.slots());
    if (m.mtp_on()) {
      std::string gib;  // one figure per card
      for (int c = 0; c < m.cards(); ++c) {
        char b[48];
        std::snprintf(b, sizeof b, "%s%.2f", c ? " / " : "", static_cast<double>(ls.mtp_bytes[static_cast<size_t>(c)]) / kGiB);
        gib += b;
      }
      std::fprintf(stderr, "server: MTP drafter: block 45 from %s (%s GiB, loaded before the hot experts); one decoding sequence verifies its token + %d drafts "
                           "per step; KV fixed for the slot\n", mo.mtp_dir.c_str(), gib.c_str(), m.spec_rows() - 1);
    } else if (m.spec_rows() > 1)
      std::fprintf(stderr, "server: TEST: XEN_GLM_TEST_DRAFT: one decoding sequence verifies its token + %d drafts per step (the test drafter repeats the token); "
                           "KV fixed for the slot\n", m.spec_rows() - 1);
    else
      std::fprintf(stderr, "server: speculative decoding off (no drafter); KV fixed for the slot\n");
    if (m.mtp_batched()) {
      std::string mib, depths;  // one figure per card; the most drafts per number of sequences
      for (int c = 0; c < m.cards(); ++c) mib += (c ? " / " : "") + std::to_string(m.mtp_slot_bytes(c) / (1 << 20));
      for (int n = 2; n <= m.slots(); ++n) depths += (n > 2 ? ", " : "") + std::to_string(n) + ": " + std::to_string(m.batch_depth(n));
      std::fprintf(stderr, "server: batched drafting: %d slots, each its own drafter cache and KDA copy (%s MiB per slot per card); drafts per sequence by decoding "
                           "sequences, at most {%s}; %s\n", m.slots(), mib.c_str(), depths.c_str(),
                   m.batch_depth_fixed() ? "fixed (XEN_MTP_BATCH_DEPTH)" : "the engine picks 0..that from its step times (XEN_MTP_BATCH_DEPTH=0|1|2 fixes it)");
    } else if (m.spec_rows() > 1 && m.slots() > 1) {
      std::fprintf(stderr, "server: batched drafting off (XEN_MTP_BATCH_DEPTH=0): with more decoding sequences, one row each and no drafts\n");
    }
    // every card holds the same state bytes; a request continues a cached prefix in place or as a copy of its MLA pages
    serve::log_prefix_cache(m.snap_capacity(), static_cast<double>(m.snap_bytes(0)), static_cast<double>(m.snap_bytes(1)), o_, true, m.cards() - 2);
    std::fprintf(stderr, "server: hot-expert hit rate per request: logged when the next request starts and at exit (the engine has no end-of-request call)\n");
    // --wait-warm S, else XEN_WAIT_WARM_S: the first request waits for the cold experts' warm read (at most S s)
    const char *ww = util::env_value("XEN_WAIT_WARM_S");
    const int wait_s = o_.wait_warm_s > 0 ? o_.wait_warm_s : ww != nullptr ? std::atoi(ww) : 0;
    if (wait_s > 0) m.wait_warm(wait_s);
    const auto &c = m.config();
    std::fprintf(stderr, "server: stop ids %lld (eos), %lld (eot), %lld (eom) beside the tokenizer's EOS; no BOS is added (the chat template writes [gMASK]<sop>)\n",
                 static_cast<long long>(c.eos), static_cast<long long>(c.eot), static_cast<long long>(c.eom));
  }

  void drain() override {
    if (model_) model_->drain();
  }
  // The wire error words (sticky, OR of both cards; 0 = none) and the CPU pool's counts, once at exit.
  ~Backend() override {
    if (!model_) return;
    request_end();
    std::fprintf(stderr, "server: all requests: glm53: %s\n", Model::hit_line(model_->hit_stats()).c_str());
    try {
      const auto cs = model_->moe_cpu_stats();
      const uint32_t we = model_->wire_errors();
      std::fprintf(stderr, "server: wire errors at exit: %u (0 = no mailbox/wire timeout); MoE CPU pool: %llu requests, %llu experts, %llu timeouts, longest %.0f us\n",
                   we, static_cast<unsigned long long>(cs.requests), static_cast<unsigned long long>(cs.experts),
                   static_cast<unsigned long long>(cs.timeouts), cs.max_us);
      if (we) model_->wire_captures(-1, 0);  // prints the cards' first-failure records (an error a drafter pass saw printed none)
    } catch (...) {
      std::fprintf(stderr, "server: wire errors at exit: unknown (the read failed)\n");
    }
  }

  core::StepModel &step_model() override { return *adapter_; }
  std::vector<server::Device> devices() const override { return serve::devices_of(*loader_, *fab_); }
  std::string drafter() const override { return model_->mtp_on() ? "mtp" : "none"; }  // GET /v1/models
  int64_t vocab() const override { return model_->config().vocab; }
  double prefill_part_ms() const override { return 0; }  // prompt calls never split (one slot, prefill_layers 0)
  std::vector<int32_t> stop_ids() const override {
    const auto &c = model_->config();
    std::vector<int32_t> ids;
    for (const int64_t id : {c.eos, c.eot, c.eom})
      if (id >= 0 && id < c.vocab) ids.push_back(static_cast<int32_t>(id));
    return ids;
  }

  void start(core::BatchEngine &be, const text::Tokenizer &tok, bool warmup) override {
    if (!warmup) return;
    Model &m = *model_;
    // 1. The step graphs of a whole prompt step and of a decode step, at both MLA bound buckets (positions up to 2,051,
    //    and the rest of the context), recorded without running. A prompt's last step of other rows records on first use.
    const int g0 = m.graphs_recorded();
    const double v0 = serve::vram_free_gib(*loader_, *fab_);
    const auto t0 = std::chrono::steady_clock::now();
    for (const int64_t need : {int64_t{1}, m.capacity()})
      for (const int rows : {m.step_rows_cap(), 4, 3, 2, 1})  // a whole prompt step, the verify steps, one row
        if (rows == m.step_rows_cap() || rows == 1 || rows <= m.spec_rows()) m.record_graph(rows, need);
    std::fprintf(stderr, "server: step graphs recorded ahead: %d in %.0f ms; VRAM free %.3f -> %.3f GiB\n", m.graphs_recorded() - g0,
                 std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count(), v0, serve::vram_free_gib(*loader_, *fab_));
    {  // per card, after the load (hot experts, the exchange's spares out of the hot budget, its tables) and the graphs
      std::string pc;
      for (size_t c = 0; c < fab_->size(); ++c) {
        const auto vs = l0::vram_state(loader_->info(fab_->rank_index(c)));
        char b[64];
        std::snprintf(b, sizeof b, "%scard %zu %.3f GiB", c ? ", " : "", c, vs.ok ? static_cast<double>(vs.free) / 1073741824.0 : -1.0);
        pc += b;
      }
      std::fprintf(stderr, "server: VRAM free per card after the load and the graphs: %s\n", pc.c_str());
    }
    // 2. Two short requests through the engine: greedy (a whole prompt step, then decode steps), and sampled with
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
    const int g1 = m.graphs_recorded();
    warm_ = true;
    const double ms = warm_up_or_recover(be, m, {{g}, {s}});  // a pool timeout in it: the model recovers, the server goes on
    request_end();
    warm_ = false;
    m.reset_hit_stats();  // the totals count the user requests only
    req_n_ = 0;
    std::fprintf(stderr, "server: warm-up took %.0f ms (step graphs recorded %d)\n", ms, m.graphs_recorded() - g1);
  }

 private:
  // The hit counts of one request: from its begin to the next request's begin (or the exit).
  void request_begin() {
    request_end();
    req0_ = model_->hit_stats();
    req_open_ = true;
    ++req_n_;
  }
  void request_end() {
    if (!req_open_) return;
    req_open_ = false;
    const auto d = Model::hit_delta(model_->hit_stats(), req0_);
    if (d.decode_steps + d.prompt_steps == 0) return;
    std::fprintf(stderr, "server: %srequest %d: glm53: %s\n", warm_ ? "warm-up " : "", req_n_, Model::hit_line(d).c_str());
    if (auto *x = model_->exchange()) std::fprintf(stderr, "server: expert exchange since load: %s\n", x->stats_line().c_str());
  }

  serve::Options o_;
  std::unique_ptr<l0::Loader> loader_;
  std::unique_ptr<Fabric> fab_;
  std::unique_ptr<Model> model_;
  std::unique_ptr<core::StepModel> adapter_;
  Model::HitStats req0_;  // the model's counts at the open request's begin
  int req_n_ = 0;
  bool req_open_ = false, warm_ = false;
};

}  // namespace

serve::BackendEntry serve_entry() {
  return {"glm53", {"glm53"},
          [](const serve::Options &o, const model::ModelConfig &cfg, std::string_view) -> std::unique_ptr<serve::Backend> { return std::make_unique<Backend>(o, cfg); },
          nullptr};
}

}  // namespace xenithium::arch::glm53
