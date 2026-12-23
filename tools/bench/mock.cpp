// Changed by khr0za.
// blueshift-bench mock_run: a synthetic run that fills the report's sections by hand, without a server, for the report
// gate (tests/test_bench.cpp). The `mock` command runs a full suite against the fake endpoint instead (mock_endpoint.hpp).
#include "mock.hpp"

namespace xenithium::bench {

Run mock_run(double decode_tps) {
  Run run;
  run.info = {.name = "t", .timestamp = "20261116-200000", .host = "h", .endpoint = "http://e/v1", .model = "m", .context_tokens = 524288, .suite = "quick", .seed = 7,
              .sampling = {}, .thinking = "off", .method = 1, .corpus = "generic", .corpus_version = 1, .corpus_hash = "abc", .capabilities = {.ignore_eos = true, .metrics = true},
              .notes = {{"XEN_SLOTS", "16"}}, .seconds = 12};
  ScenarioResult decode;
  decode.id = "decode", decode.title = "Decode", decode.requests = 4, decode.seconds = 3;
  Row code = Row::with_labels({{"category", "code"}});
  code.metric("decode", "tok/s", Better::higher).samples = {decode_tps, decode_tps * 1.01, decode_tps * 0.99};
  code.metric("TTFT", "ms", Better::lower).samples = {40, 41, 42, 900};
  code.flag("found").samples = {1, 0, 1};
  code.metric("tok/update", "", Better::higher).samples = {3.4};
  code.metric("update gap", "ms", Better::lower).samples = {19.2};
  code.notes = {"a note"};
  // the two mixes every decode run reports: the first one heads the decode figure
  Row benchmark_mix = Row::with_labels({{"category", "benchmark mix"}});
  benchmark_mix.metric("decode", "tok/s", Better::higher).samples = {decode_tps};
  Row agentic_mix = Row::with_labels({{"category", "agentic mix"}});
  agentic_mix.metric("decode", "tok/s", Better::higher).samples = {decode_tps * 0.8};
  decode.rows = {code, benchmark_mix, agentic_mix};
  decode.about = "What <decode> measures & why.";
  decode.charts = {{ChartKind::bars, "Decode rate", "category", {"decode"}, false}, {ChartKind::range, "TTFT", "category", {"TTFT"}, false},
                   {ChartKind::dots, "Found", "category", {"found"}, false}, {ChartKind::bars, "Not measured", "category", {"efficiency"}, false}};
  decode.completion_tokens = 900;
  decode.started_s = 1;
  decode.power = PowerUse{.seconds = 3, .joules = 1200, .watts_per_card = {210, 190}, .mean_mhz = 2300, .min_mhz = 1800};
  ScenarioResult prefill;
  prefill.id = "prefill", prefill.title = "Prefill", prefill.requests = 2, prefill.errors = 1, prefill.first_error = "HTTP 500: <oops>", prefill.seconds = 6;
  for (const char *depth : {"2,000", "32,000"}) {
    Row row = Row::with_labels({{"depth", depth}});
    row.metric("prefill", "tok/s", Better::higher).samples = {4000};
    prefill.rows.push_back(row);
  }
  prefill.started_s = 4;
  prefill.charts = {{ChartKind::line, "Prefill by depth", "depth", {"prefill"}, true}};
  run.scenarios = {decode, prefill};
  run.info.power = RunPower{{{"card0", 220}, {"card1", 220}}, 70, {{1, {200, 180}, 2300}, {2, {210, 190}, 2350}, {3, {215, 195}, 2200}}};
  return run;
}

}  // namespace xenithium::bench
