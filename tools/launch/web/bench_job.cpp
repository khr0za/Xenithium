// Changed by khr0za.
// Xenithium · one benchmark run, the body of its job (bench_job.hpp).
#include "bench_job.hpp"

#include <unistd.h>

#include <ctime>
#include <stdexcept>
#include <vector>

#include "admin_token.hpp"
#include "bench_bands.hpp"
#include "bench_endpoint.hpp"
#include "bench_record.hpp"
#include "build_rev.hpp"
#include "clock.hpp"
#include "corpus.hpp"
#include "engine_facts.hpp"
#include "job_server.hpp"
#include "json_out.hpp"
#include "machine.hpp"
#include "runner.hpp"
#include "session.hpp"
#include "tariff.hpp"

namespace xenithium::launch::web {

namespace {

// The bench tool's default seed: request k samples with seed 1 + k, so a run repeats its draws on another build.
constexpr uint64_t kSeed = 1;
// What each document prompt asks: any question will do, since the reply runs to its fixed length.
constexpr std::string_view kDocumentQuestion = "\n\nExplain what the code above does, part by part.";
constexpr std::string_view kSuite = "console";
// The unit of work before the phases: the server made to serve as asked.
constexpr int kServerUnits = 1;

// The run's documents and the bench Session's prompts over them (views into `texts`, which must not move).
struct SpecPrompts {
  std::vector<std::string> texts{};
  std::vector<bench::ShortPrompt> prompts{};
};

SpecPrompts spec_prompts(const bench::Corpus &corpus, double chars_per_token, const DocumentPrompts &documents) {
  SpecPrompts out;
  out.texts.reserve(kSpecPromptCount);
  const auto chars = static_cast<size_t>(static_cast<double>(documents.prompt_tokens) * chars_per_token);
  for (int i = 0; i < kSpecPromptCount; ++i)
    out.texts.push_back(corpus.document(kSpecDocumentKind, chars, static_cast<size_t>(i)).text + std::string(kDocumentQuestion));
  for (const std::string &text : out.texts)
    out.prompts.push_back({.id = kSpecDocumentCategory, .category = kSpecDocumentCategory, .text = text, .max_tokens = static_cast<int>(documents.output_tokens)});
  return out;
}

// The short prompts of the run's notes: what decode, the sweep and arrivals send.
std::string prompts_note(const std::optional<DocumentPrompts> &documents) {
  if (!documents) return "the bench's own short prompts";
  return std::to_string(kSpecPromptCount) + " documents of " + std::to_string(documents->prompt_tokens) + " tokens, replies of " +
         std::to_string(documents->output_tokens) + " tokens";
}

// "decode passes=2; prefill depths=8000,32000 runs=1": the steps as `blueshift-bench --set` would write them.
std::string steps_note(const std::vector<BenchPhase> &phases) {
  std::string out;
  for (const BenchPhase &p : phases) {
    out += (out.empty() ? "" : "; ") + p.step.scenario;
    for (const auto &[key, value] : p.step.params.all()) out += " " + key + "=" + value;
  }
  return out;
}

std::string host_name() {
  char name[256] = {};
  return ::gethostname(name, sizeof(name) - 1) == 0 ? std::string(name) : std::string("unknown");
}

std::string timestamp_now() {
  const std::time_t now = std::time(nullptr);
  std::tm local{};
  ::localtime_r(&now, &local);
  char buf[32];
  std::strftime(buf, sizeof(buf), "%Y%m%d-%H%M%S", &local);
  return buf;
}

bench::RunInfo run_info(const ServedEndpoint &ep, const bench::Corpus &corpus, const BenchRunRequest &r, const std::vector<BenchPhase> &phases) {
  const bench::ModelInfo &m = ep.model;
  const bench::Capabilities &caps = ep.client.capabilities();
  const bench::CorpusSet *set = bench::find_corpus_set(r.bench.spec.corpus_id);
  return {.name = "console-run-" + std::to_string(r.run_id),
          .timestamp = timestamp_now(),
          .host = host_name(),
          .endpoint = ep.client.endpoint().url(),
          .engine = m.owned_by,
          .engine_build = m.build,
          .engine_oneapi = m.oneapi,
          .engine_drafter = m.drafter,
          .server_args = m.launch_args,
          .server_env = m.launch_env,
          .command = {},
          .model = m.id,
          .context_tokens = m.max_model_len,
          .kv_pool_tokens = caps.kv_pool_tokens,
          .tensor_parallel = m.tensor_parallel,
          .devices = m.devices,
          .machine = m.machine,
          .bench_machine = util::this_machine(),
          .suite = std::string(kSuite),
          .seed = kSeed,
          .sampling = {},
          .thinking = "default",
          .method = bench::kMethodVersion,
          .reply_length = "fixed",
          .corpus = r.bench.spec.corpus_id,
          .corpus_version = set ? set->version : bench::kCorpusVersion,
          .corpus_hash = corpus.hash(),
          .capabilities = caps,
          .notes = {{"console_run", std::to_string(r.run_id)},
                    {"bench_preset", r.bench.name},
                    {"settings_preset", r.preset ? r.preset->name : "saved settings"},
                    {"prompts", prompts_note(r.bench.spec.documents())},
                    {"steps", steps_note(phases)}}};
}

// The power cap of the card the server runs first on, as hwmon reports it; nullopt where it does not.
std::optional<int64_t> power_cap_of(const ServedFacts &served) {
  const json::Value machine = machine_info(build_rev());
  const json::Value *cards = machine.get_array("cards");
  if (!cards) return std::nullopt;
  for (const json::Value &card : cards->arr)
    if (!served.first_card_index || int_at(card, "index") == served.first_card_index) return int_at(card, "power_cap_w");
  return std::nullopt;
}

void log_scenario(const Job &job, const bench::ScenarioResult &s) {
  job.log(s.errors > 0 ? LogLevel::warn : LogLevel::info, s.title + ": " + std::to_string(s.requests) + " requests, " + std::to_string(s.errors) + " failed, " +
                                                              bench::format_number(s.seconds) + " s");
  if (!s.first_error.empty() && !job.cancel_asked()) job.log(LogLevel::warn, "first error: " + s.first_error);
}

std::string settings_named(const BenchRunRequest &r) { return r.preset ? r.preset->name : std::string("Current settings"); }

}  // namespace

void run_benchmark(Console &c, BenchRunStore &runs, const BenchRunRequest &r, Job &job, const ServerControl::Lease &lease) {
  const BenchSpec &spec = r.bench.spec;
  const std::vector<BenchPhase> phases = phases_of(spec);
  int total_units = kServerUnits;
  for (const BenchPhase &p : phases) total_units += p.units;
  PhaseMeter meter(job, total_units);
  job.log(LogLevel::info, "benchmark run " + std::to_string(r.run_id) + ": " + r.model_id + ", " + settings_named(r) + ", preset " + r.bench.name);

  JobServer server(c.server, lease);
  const ServerRestorer restorer(server, job, c.activity, "benchmark run " + std::to_string(r.run_id));
  meter.begin(r.preset ? "Starting the server with " + r.preset->name : std::string("Checking the server"), kServerUnits);
  const LaunchRequest launch{.model_id = r.model_id, .preset_name = r.preset ? r.preset->name : std::string(), .overrides = r.preset ? r.preset->values : Values{}};
  if (const std::optional<std::string> why = server.serve(launch)) throw std::runtime_error(r.model_id + " did not serve: " + *why);
  meter.unit_done();
  job.stop_if_cancelled();

  RunContext ctx{.id = r.run_id, .name = settings_named(r), .preset = r.preset ? std::optional<std::string>(r.preset->name) : std::nullopt, .model_id = r.model_id,
                 .bench_name = r.bench.name, .spec = spec};
  if (const std::optional<json::Value> status = engine_json(c.engine, "/xenithium/v1/status", client::kBench)) ctx.served = served_facts(*status);
  ctx.server_config = engine_json(c.engine, "/xenithium/v1/config", client::kBench);
  if (!ctx.server_config) job.log(LogLevel::warn, "the engine did not report its settings (/xenithium/v1/config): the run records none");
  ctx.power_cap_w = power_cap_of(ctx.served);

  std::string err;
  const std::optional<ServedEndpoint> ep = open_served_endpoint(c.engine.base_url(), admin_token(c.store), err);
  if (!ep) throw std::runtime_error("the engine did not take the benchmark's requests: " + err);
  const bench::Corpus corpus = bench::Corpus::from_embedded(spec.corpus_id);
  bench::SessionOptions options;
  options.seed = kSeed;
  options.context_tokens = ep->model.max_model_len;
  options.kv_pool_tokens = ep->client.capabilities().kv_pool_tokens;
  options.progress = meter.session_progress();
  options.reply_length = bench::ReplyLength::fixed;
  const std::optional<DocumentPrompts> documents = spec.documents();
  std::optional<SpecPrompts> prompts;  // the session's prompts view into it: it outlives the session
  if (documents) {
    bench::Session calibration(ep->client, corpus, options);
    prompts = spec_prompts(corpus, calibration.chars_per_token(kSpecDocumentKind), *documents);
    options.prompts = prompts->prompts;
  }
  bench::Session session(ep->client, corpus, options);

  const BandRecorder bands(c.events);
  bench::Run run{.info = run_info(*ep, corpus, r, phases), .scenarios = {}};
  double seconds = 0;
  for (const BenchPhase &phase : phases) {
    meter.begin(phase.name, phase.units);
    const bool decode = phase.step.scenario == "decode";
    const std::optional<StatsSnapshot> before = decode ? read_stats(c.engine, client::kBench) : std::nullopt;
    bench::Run part = bench::execute({.suite = std::string(kSuite), .steps = {phase.step}}, session, run.info, [&job](const bench::ScenarioResult &s) { log_scenario(job, s); });
    job.stop_if_cancelled();
    if (before)
      if (const std::optional<StatsSnapshot> after = read_stats(c.engine, client::kBench)) ctx.decode_span = stats_span(*before, *after);
    for (bench::ScenarioResult &s : part.scenarios) {
      s.started_s += seconds;
      run.scenarios.push_back(std::move(s));
    }
    seconds += part.info.seconds;
  }
  run.info.seconds = seconds;
  ctx.bands = bands.bands();
  ctx.price_per_kwh = c.store.get<PowerTariff>().price_at(unix_now_ms());
  runs.save(record_of_run(run, ctx));
  int failed = 0;
  for (const bench::ScenarioResult &s : run.scenarios) failed += s.errors;
  job.log(failed > 0 ? LogLevel::warn : LogLevel::ok,
          "benchmark run " + std::to_string(r.run_id) + " finished in " + bench::format_number(seconds) + " s, " + std::to_string(failed) + " failed request(s)");
  c.activity.note(failed > 0 ? ActivityLevel::warn : ActivityLevel::ok,
                  "Benchmark run " + std::to_string(r.run_id) + " finished" + (failed > 0 ? ", " + std::to_string(failed) + " requests failed" : std::string()));
}

}  // namespace xenithium::launch::web
