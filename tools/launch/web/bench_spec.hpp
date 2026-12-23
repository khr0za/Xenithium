// Changed by khr0za.
// Xenithium · what a benchmark measures (a benchmark preset's `spec`) and how it maps onto the bench library's
// scenarios (tools/bench). A spec has one of two forms:
//   - simple: decode at one stream always; the concurrency sweep when a stream count is above 1; prefill and decode
//     at depth when depths are given. The decode and sweep prompts are corpus documents of prompt_tokens with replies
//     of output_tokens (a fixed length where the engine takes ignore_eos), so two runs of one spec do the same work
//     whatever the model writes; decode at depth replies with output_tokens too.
//   - scenarios: the bench's scenarios in order, each with the parameters it changes (`steps`), as a suite of
//     `blueshift-bench` lists them. Its short prompts (decode, the concurrency sweep, arrivals) are the bench's own,
//     or corpus documents when the spec names prompt_tokens and output_tokens: a simple spec turned into steps keeps
//     its work exactly.
#pragma once

#include <cstdint>
#include <map>
#include <optional>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

#include "scenario.hpp"
#include "xenithium/util/json.hpp"

namespace xenithium::launch::web {

// The app's limits (dashboard/console/src/lib/logic/benchspec.ts readDraft): replies shorter than this measure the
// first token only; more streams than this is no machine's load; repeats past 20 only lengthen a run.
inline constexpr int64_t kMinOutputTokens = 16;
inline constexpr int64_t kMaxStreams = 1024;
inline constexpr int64_t kMaxRepeats = 20;
// Distinct documents the decode and sweep prompts cycle through: enough for a median per pass, as the bench's own
// decode scenario has seven or eight prompts per category.
inline constexpr int kSpecPromptCount = 8;
// The corpus kind the documents are cut from (the bench's prefill and decode at depth read it too), and the category
// the documents' requests are counted under.
inline constexpr std::string_view kSpecDocumentKind = "code";
inline constexpr std::string_view kSpecDocumentCategory = "document";

// The short prompts as corpus documents: kSpecPromptCount of prompt_tokens, each replied to with output_tokens.
struct DocumentPrompts {
  int64_t prompt_tokens = 0;
  int64_t output_tokens = 0;
};

struct SimpleForm {
  std::vector<int64_t> streams{};  // ascending, without repeats
  DocumentPrompts documents{};
  std::vector<int64_t> depths_tokens{};  // ascending, without repeats
  int64_t repeats = 1;
};

struct ScenarioForm {
  std::vector<bench::SuiteStep> steps{};  // at least one, each checked against its scenario (bench_steps.hpp)
  std::optional<DocumentPrompts> documents{};  // nullopt = the bench's own short prompts
};

struct BenchSpec {
  std::string corpus_id{};
  std::variant<SimpleForm, ScenarioForm> form{};
  // The documents the short prompts are cut from; nullopt when the run sends the bench's own.
  [[nodiscard]] std::optional<DocumentPrompts> documents() const;
  [[nodiscard]] json::Value to_json() const;
};

// The spec of a body; throws ApiError 400 `invalid` naming the field and what it takes. A body with `steps` is of the
// scenario form, else of the simple one (the form every spec had before steps).
[[nodiscard]] BenchSpec spec_from_json(const json::Value &v);
// Why the spec cannot run on a model whose longest request is max_context tokens (0 = not known); nullopt when it can.
[[nodiscard]] std::optional<std::string> spec_refusal(const BenchSpec &s, int64_t max_context);
// The most requests any phase of the spec has in flight at once: the settings must serve that many streams, or the
// rest wait in the queue and the result measures the queue.
[[nodiscard]] int64_t peak_streams(const BenchSpec &s);

// The corpora a run may read: the bench library's embedded sets.
struct CorpusOption {
  std::string id{};
  std::string name{};
  std::string hash{};
};
[[nodiscard]] const std::vector<CorpusOption> &bench_corpora();
[[nodiscard]] const CorpusOption *find_corpus(std::string_view id);

// One phase of a run: its name as the app shows it (benchspec.ts phases: a simple spec's fixed names, a step's
// scenario title), the scenario step and the units of work it reports (a pass, a stream count, a depth; a step).
struct BenchPhase {
  std::string name{};
  bench::SuiteStep step{};
  int units = 0;
};
[[nodiscard]] std::vector<BenchPhase> phases_of(const BenchSpec &s);
// The phases as the API lists them: [{scenario, params, title}] (the estimate's `steps`, a run's bench.steps).
[[nodiscard]] json::Value phases_json(const BenchSpec &s);

// What the estimate knows of a model's speed: its last run here, else cautious assumptions (assumed_speed).
struct ModelSpeed {
  double decode_tps = 0;  // one stream
  double prefill_tps = 0;
  // tok/s of all streams together over the server's decode steps (prompt reading left out: the estimate adds that
  // by prefill_tps), where measured. An end-to-end rate must not go here: it holds the prompt reading already.
  std::map<int64_t, double> decode_tps_by_streams{};
};
[[nodiscard]] ModelSpeed assumed_speed();

// Minutes the measurements take (the server's relaunches not included), at least 1, over the steps whose time has a
// model here (decode, concurrency, prefill, deep-decode); the other steps' scenarios are listed, once each, in run
// order, rather than guessed.
struct Estimate {
  int minutes = 1;
  double seconds = 0;  // before the round up to whole minutes
  std::vector<std::string> unestimated{};
};
[[nodiscard]] Estimate estimate_of(const BenchSpec &s, const ModelSpeed &speed);
[[nodiscard]] json::Value estimate_json(const Estimate &e);  // {minutes, unestimated}

}  // namespace xenithium::launch::web
