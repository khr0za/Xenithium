// Changed by khr0za.
// Xenithium · a benchmark run as the console keeps it (bench_record.hpp).
#include "bench_record.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <map>
#include <vector>

#include "api_error.hpp"
#include "clock.hpp"
#include "json_out.hpp"
#include "scenario.hpp"
#include "stats.hpp"
#include "xenithium/util/sha256.hpp"

namespace xenithium::launch::web {

namespace {

// The API's Run, with its fields in the order the API lists them.
constexpr std::string_view kSummaryKeys[] = {"id",     "name",          "preset",   "imported",       "file_name", "model", "corpus", "bench",
                                             "machine", "engine", "settings_hash", "settings", "finished_at_ms", "exact",     "results"};
// Hex digits of the settings' SHA-256 a run shows: enough to tell two settings apart at a glance.
constexpr size_t kSettingsHashDigits = 16;
constexpr double kMsPerSecond = 1000;
constexpr double kTtftShare = 0.95;  // ttft_p95_s
constexpr double kJoulesPerKwh = 3.6e6;
constexpr double kOutputTokensPerPrice = 1e6;  // an output price is per 1M tokens, as the power screens' are
constexpr int kPriceDigits = 6;  // as the power screens: a price per 1M tokens can sit well under a cent
// The prefix every server setting has: the run file's launch environment also lists other variables.
constexpr std::string_view kSettingPrefix = "XEN_";

const bench::ScenarioResult *scenario_of(const bench::Run &run, std::string_view id) {
  for (const bench::ScenarioResult &s : run.scenarios)
    if (s.id == id) return &s;
  return nullptr;
}

const bench::Metric *metric_of(const bench::Row &row, std::string_view name) {
  for (const bench::Metric &m : row.metrics)
    if (m.name == name) return &m;
  return nullptr;
}

std::vector<double> samples_of(const bench::ScenarioResult &s, std::string_view metric) {
  std::vector<double> out;
  for (const bench::Row &row : s.rows)
    if (const bench::Metric *m = metric_of(row, metric)) out.insert(out.end(), m->samples.begin(), m->samples.end());
  return out;
}

std::optional<double> median_of(const std::vector<double> &samples) {
  if (samples.empty()) return std::nullopt;
  return bench::summarize(samples).median;
}

std::optional<std::string> label_of(const bench::Row &row, std::string_view name) {
  for (const auto &[k, v] : row.labels)
    if (k == name) return v;
  return std::nullopt;
}

// One stream's decode rate: the run's headline mix where it has one (a run of blueshift-bench's own prompts), else the
// median over its decode requests (the console's documents, which no mix weighs).
std::optional<double> one_stream_tps(const bench::Run &run) {
  if (const double headline = bench::headline(run).decode_tps; headline > 0) return headline;
  const bench::ScenarioResult *decode = scenario_of(run, "decode");
  return decode ? median_of(samples_of(*decode, bench::metric::kDecode)) : std::nullopt;
}

json::Value rounded_or_null(const std::optional<double> &v, int digits) { return v ? jround(*v, digits) : jnull(); }

// Tokens the cards generated per joule over one stream's requests: the decode step's (its first mix row holds the
// power span), else the sweep's one-stream row. Empty without a power reading.
std::optional<double> one_stream_tokens_per_joule(const bench::Run &run) {
  if (const bench::ScenarioResult *decode = scenario_of(run, "decode"))
    if (const std::optional<double> tokens_per_joule = median_of(samples_of(*decode, bench::metric::kEfficiency))) return tokens_per_joule;
  if (const bench::ScenarioResult *sweep = scenario_of(run, "concurrency"))
    for (const bench::Row &row : sweep->rows)
      if (label_of(row, "streams") == "1")
        if (const bench::Metric *efficiency = metric_of(row, bench::metric::kEfficiency)) return median_of(efficiency->samples);
  return std::nullopt;
}

// The electricity price of 1M output tokens at one stream, in the tariff's currency: the cards' energy only (the
// bench meters the cards, not the host). Empty without a power reading or a price.
std::optional<double> energy_cost_per_1m_output(const bench::Run &run, const std::optional<double> &price_per_kwh) {
  const std::optional<double> tokens_per_joule = one_stream_tokens_per_joule(run);
  if (!price_per_kwh || !tokens_per_joule || *tokens_per_joule <= 0) return std::nullopt;
  return kOutputTokensPerPrice / *tokens_per_joule / kJoulesPerKwh * *price_per_kwh;
}

// results.streams: the sweep's rows - all streams together end to end (wall time, prompt reading included), the
// server's decode rate (its decode steps only, from its counters) and the median request's own rate - and one stream's
// decode rate from the decode step when the sweep did not measure one stream (no end-to-end figure then: null).
json::Value streams_of(const bench::Run &run) {
  struct Rates {
    std::optional<double> all_tok_s;
    double per_stream_tok_s = 0;
    std::optional<double> decode_tok_s;
  };
  const auto median = [](const bench::Metric *m) { return m && !m->samples.empty() ? std::optional(bench::summarize(m->samples).median) : std::nullopt; };
  std::map<int64_t, Rates> by_streams;
  if (const bench::ScenarioResult *sweep = scenario_of(run, "concurrency"))
    for (const bench::Row &row : sweep->rows) {
      const std::optional<std::string> streams = label_of(row, "streams");
      const std::optional<double> total = median(metric_of(row, bench::metric::kTotal));
      if (!streams || !total) continue;
      by_streams[std::atoll(streams->c_str())] = {.all_tok_s = total,
                                                  .per_stream_tok_s = median(metric_of(row, bench::metric::kDecode)).value_or(0),
                                                  .decode_tok_s = median(metric_of(row, bench::metric::kServerDecode))};
    }
  if (!by_streams.contains(1))
    if (const std::optional<double> tps = one_stream_tps(run); tps && *tps > 0) by_streams[1] = {.all_tok_s = std::nullopt, .per_stream_tok_s = *tps, .decode_tok_s = std::nullopt};
  json::Value out = jarr();
  for (const auto &[streams, r] : by_streams)
    out.push(jobj({{"streams", jint(streams)},
                   {"all_tok_s", rounded_or_null(r.all_tok_s, 1)},
                   {"per_stream_tok_s", jround(r.per_stream_tok_s, 1)},
                   {"decode_tok_s", rounded_or_null(r.decode_tok_s, 1)}}));
  return out;
}

// The Run's `results`. Tokens per step: the engine's own count over the decode phase (the stats endpoint) where it
// has one, else the tokens per streamed update the client saw (one update per step, as this engine streams).
json::Value results_of(const bench::Run &run, const RunContext &c) {
  const bench::ScenarioResult *decode = scenario_of(run, "decode");
  std::optional<double> tokens_per_step = c.decode_span.tokens_per_step;
  if (!tokens_per_step && decode) tokens_per_step = median_of(samples_of(*decode, bench::metric::kTokensPerUpdate));
  std::optional<double> ttft_p95_s;
  if (decode)
    if (std::vector<double> ttft = samples_of(*decode, bench::metric::kTtft); !ttft.empty()) {
      std::ranges::sort(ttft);
      ttft_p95_s = bench::percentile(ttft, kTtftShare) / kMsPerSecond;
    }
  return jobj({{"streams", streams_of(run)},
               {"tokens_per_step", rounded_or_null(tokens_per_step, 2)},
               {"accepted_per_step", rounded_or_null(c.decode_span.accepted_per_step, 2)},
               {"ttft_p95_s", rounded_or_null(ttft_p95_s, 3)},
               {"energy_cost_per_1m_output", rounded_or_null(energy_cost_per_1m_output(run, c.price_per_kwh), kPriceDigits)}});
}

json::Value settings_json(const Values &settings) {
  json::Value o = json::Value::object();
  for (const auto &[k, v] : settings) o.set(k, jstr(v));
  return o;
}

json::Value settings_hash_of(const Values &settings) {
  if (settings.empty()) return jnull();
  std::string text;
  for (const auto &[k, v] : settings) text += k + "=" + v + "\n";
  return jstr(util::sha256_hex(text).substr(0, kSettingsHashDigits));
}

// "20261116-200500" (local time, as the bench names runs) in Unix ms; nullopt for another form.
std::optional<int64_t> ms_of_timestamp(std::string_view ts) {
  constexpr size_t kTimestampChars = std::string_view("YYYYMMDD-HHMMSS").size();
  constexpr int kTmYearBase = 1900;
  constexpr int kTimestampFields = 6;  // year, month, day, hour, minute, second
  std::tm t{};
  if (ts.size() != kTimestampChars ||
      std::sscanf(std::string(ts).c_str(), "%4d%2d%2d-%2d%2d%2d", &t.tm_year, &t.tm_mon, &t.tm_mday, &t.tm_hour, &t.tm_min, &t.tm_sec) != kTimestampFields)
    return std::nullopt;
  t.tm_year -= kTmYearBase;
  t.tm_mon -= 1;  // tm months count from 0
  t.tm_isdst = -1;
  const std::time_t at = std::mktime(&t);
  return at < 0 ? std::nullopt : std::optional<int64_t>(static_cast<int64_t>(at) * static_cast<int64_t>(kMsPerSecond));
}

json::Value corpus_json(const std::string &id, const std::string &hash) {
  const CorpusOption *known = find_corpus(id);
  return jobj({{"id", jstr(id)}, {"name", jstr(known ? known->name : id)}, {"size", jstr("")}, {"hash", jstr(hash)}});
}

std::optional<std::string> weights_id_of(const std::optional<json::Value> &server_config) {
  const json::Value *model = server_config ? server_config->get_object("model") : nullptr;
  return model ? string_at(*model, "weights_id") : std::nullopt;
}

// A run file's settings: the config endpoint's where it carries server_config, else the XEN_ variables its server
// reported at launch.
Values settings_of_file(const bench::RunInfo &info, const std::optional<json::Value> &server_config) {
  if (server_config) return settings_of_config(*server_config);
  Values out;
  for (const auto &[k, v] : info.server_env)
    if (k.starts_with(kSettingPrefix)) out[k] = v;
  return out;
}

// The summary of a run file of blueshift-bench: what it says of the model, the cards and the engine.
void summarize_bench_file(json::Value &file, const bench::Run &run, std::string_view file_name) {
  const bench::RunInfo &i = run.info;
  std::optional<json::Value> server_config;
  if (const json::Value *sc = file.get_object("server_config")) server_config = *sc;
  const Values settings = settings_of_file(i, server_config);
  const int cards = !i.devices.empty() ? static_cast<int>(i.devices.size()) : i.tensor_parallel;
  std::optional<int64_t> cap_w;
  if (i.power && !i.power->cards.empty() && i.power->cards.front().cap_watts > 0) cap_w = static_cast<int64_t>(i.power->cards.front().cap_watts);
  const std::optional<int64_t> finished = ms_of_timestamp(i.timestamp);
  file.set("name", jstr(file_name));
  file.set("preset", jnull());
  file.set("model", jobj({{"id", jstr(i.model)}, {"weights_id", jstr_or_null(weights_id_of(server_config))}}));
  file.set("corpus", corpus_json(i.corpus, i.corpus_hash));
  file.set("bench", jnull());
  file.set("machine", jobj({{"cards", jint(cards)}, {"gpu", jstr(i.devices.empty() ? std::string() : card_model_name(i.devices.front().name))}, {"power_cap_w", jint_or_null(cap_w)}}));
  file.set("engine", jobj({{"version", jnull()}, {"commit", i.engine_build.empty() ? jnull() : jstr(i.engine_build)}}));
  file.set("settings_hash", settings_hash_of(settings));
  file.set("settings", settings_json(settings));
  file.set("finished_at_ms", jint_or_null(finished));
  file.set("exact", jbool(false));  // never claimed without the engine's word
  file.set("results", results_of(run, {}));
}

// A console export's summary, enough for the app: results.streams, model.id, machine, corpus.
bool has_summary(const json::Value &content) {
  const json::Value *results = content.get_object("results");
  const json::Value *model = content.get_object("model");
  return results && results->get_array("streams") && model && string_at(*model, "id") && content.get_object("machine") && content.get_object("corpus");
}

std::optional<bench::Run> bench_run_of(const json::Value &content) {
  if (string_at(content, "tool") != "xenithium-bench") return std::nullopt;
  std::string err;
  return bench::run_from_json(json::dump(content), err);
}

// The Run's `bench`: how it was measured. prompt_tokens and output_tokens are the documents' (null for the bench's
// own short prompts), repeats the simple form's (null for steps); `steps` lists every phase with its scenario's
// title and the parameters it set, for either form.
json::Value bench_json(const RunContext &c) {
  const std::optional<DocumentPrompts> documents = c.spec.documents();
  const auto *simple = std::get_if<SimpleForm>(&c.spec.form);
  return jobj({{"name", jstr(c.bench_name)},
               {"prompt_tokens", jint_or_null(documents ? std::optional<int64_t>(documents->prompt_tokens) : std::nullopt)},
               {"output_tokens", jint_or_null(documents ? std::optional<int64_t>(documents->output_tokens) : std::nullopt)},
               {"repeats", jint_or_null(simple ? std::optional<int64_t>(simple->repeats) : std::nullopt)},
               {"steps", phases_json(c.spec)}});
}

}  // namespace

json::Value record_of_run(const bench::Run &run, const RunContext &c) {
  json::Value file;
  if (!json::parse(bench::to_json(run), file) || !file.is_object()) throw std::runtime_error("the bench library wrote a run file that does not read back");
  const Values settings = c.server_config ? settings_of_config(*c.server_config) : Values{};
  const std::optional<std::string> weights_id = weights_id_of(c.server_config) ? weights_id_of(c.server_config) : c.served.weights_id;
  const int cards = c.served.cards > 0 ? c.served.cards : static_cast<int>(run.info.devices.size());
  std::string gpu = c.served.gpu.value_or(run.info.devices.empty() ? std::string() : card_model_name(run.info.devices.front().name));
  std::optional<std::string> commit = c.served.commit;
  if (!commit && !run.info.engine_build.empty()) commit = run.info.engine_build;
  const CorpusOption *corpus = find_corpus(c.spec.corpus_id);
  file.set("format", jstr(kBenchFormat));
  if (c.server_config) file.set("server_config", *c.server_config);
  file.set("id", jint(c.id));
  file.set("name", jstr(c.name));
  file.set("preset", jstr_or_null(c.preset));
  file.set("imported", jbool(false));
  file.set("file_name", jnull());
  file.set("model", jobj({{"id", jstr(c.model_id)}, {"weights_id", jstr_or_null(weights_id)}}));
  file.set("corpus", corpus_json(c.spec.corpus_id, corpus ? corpus->hash : run.info.corpus_hash));
  file.set("bench", bench_json(c));
  file.set("machine", jobj({{"cards", jint(cards)}, {"gpu", jstr(gpu)}, {"power_cap_w", jint_or_null(c.power_cap_w)}}));
  file.set("engine", jobj({{"version", jstr_or_null(c.served.version)}, {"commit", jstr_or_null(commit)}}));
  file.set("settings_hash", settings_hash_of(settings));
  file.set("settings", settings_json(settings));
  file.set("finished_at_ms", jint(unix_now_ms()));
  file.set("exact", jbool(c.served.exact.value_or(false)));
  file.set("results", results_of(run, c));
  file.set("bands", c.bands.is_array() ? c.bands : jarr());
  return file;
}

json::Value record_of_import(const json::Value &content, int64_t id, std::string_view file_name) {
  const std::string shown = file_name.empty() ? std::string("the file") : std::string(file_name);
  const auto not_a_result = [&] { return ApiError(status::kBadRequest, "invalid", shown + " is not a benchmark result. Choose a results.json."); };
  if (!content.is_object()) throw not_a_result();
  const std::optional<bench::Run> run = bench_run_of(content);
  const bool summarised = has_summary(content);
  if (!run && !summarised) throw not_a_result();
  json::Value file = content;
  if (!summarised) summarize_bench_file(file, *run, file_name);
  file.set("format", jstr(kBenchFormat));
  file.set("id", jint(id));
  file.set("imported", jbool(true));
  file.set("file_name", file_name.empty() ? jnull() : jstr(file_name));
  if (!string_at(file, "name")) file.set("name", jstr(shown));
  file.erase("bands");  // learned on the machine it ran on
  return file;
}

json::Value run_summary(const json::Value &record) {
  json::Value out = json::Value::object();
  for (const std::string_view key : kSummaryKeys) {
    const json::Value *v = record.get(key);
    out.set(key, v ? *v : jnull());
  }
  return out;
}

std::optional<bench::Run> measured_run(const json::Value &record) { return bench_run_of(record); }

}  // namespace xenithium::launch::web
