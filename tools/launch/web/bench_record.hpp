// Changed by khr0za.
// Xenithium · a benchmark run as the console keeps it (models/console/bench/runs/<id>/results.json): the bench library's
// run file (`blueshift-bench run`'s results.json: every sample, its "format" and, from a server that reports them,
// "server_config": the engine's config endpoint answer at the start of the run) with the console's members beside its own:
//   the API's Run summary (id, name, preset, imported, file_name, model, corpus, bench, machine, engine, settings_hash,
//   settings, finished_at_ms, exact, results), and "bands": the step-time bands learned while it ran.
// `blueshift-bench report`, `html` and `compare` read such a file as it is: they skip members they do not know. The
// export is the file itself; an import takes that, or a run file of `blueshift-bench` (with or without server_config),
// whose summary is then made from its own data.
#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>

#include "bench_spec.hpp"
#include "engine_facts.hpp"
#include "report.hpp"
#include "xenithium/util/json.hpp"

namespace xenithium::launch::web {

inline constexpr std::string_view kBenchFormat = bench::kRunFormat;

// What a run measured here knew beyond the bench library's Run.
struct RunContext {
  int64_t id = 0;
  std::string name{};  // the settings preset's name, or "Current settings"
  std::optional<std::string> preset{};  // the settings preset's name; nullopt = the saved settings
  std::string model_id{};
  std::string bench_name{};  // the benchmark preset's name
  BenchSpec spec{};
  std::optional<json::Value> server_config{};  // the config endpoint's answer; nullopt for an engine without it
  ServedFacts served{};  // the status endpoint
  std::optional<int64_t> power_cap_w{};  // the first card's, from hwmon
  StatsSpan decode_span{};  // the stats endpoint over the decode phase
  std::optional<double> price_per_kwh{};  // the tariff's price when the run ended; its energy cost is null without one
  json::Value bands{};  // [{streams, low_ratio, high_ratio}]
};

// The stored file of a run measured here.
[[nodiscard]] json::Value record_of_run(const bench::Run &run, const RunContext &c);
// The stored file of an imported results.json under `id`: a console export keeps its summary; a run file of
// blueshift-bench gets one made from its own data. ApiError 400 invalid when the content is neither.
[[nodiscard]] json::Value record_of_import(const json::Value &content, int64_t id, std::string_view file_name);
// The API's Run of a stored file.
[[nodiscard]] json::Value run_summary(const json::Value &record);
// The bench library's Run of a stored file; nullopt for an import that carried the summary without the measurements.
[[nodiscard]] std::optional<bench::Run> measured_run(const json::Value &record);

}  // namespace xenithium::launch::web
