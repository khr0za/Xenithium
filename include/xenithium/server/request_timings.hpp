// Xenithium · a request's times as the server saw them, summed over its choices: the requests log's queue and
// first-token times, and the `timings` object of chat, completions and Responses answers (the shape llama-swap's
// activity table reads), both from one summary so they never disagree. Times are when the engine's events reached the
// server's loop thread; the hand-off is far shorter than a step, so no device clock is read.
#pragma once

#include <chrono>
#include <cstdint>
#include <optional>

#include "xenithium/util/json.hpp"

namespace xenithium::server {

// What the server saw of one request, all its choices together.
struct RequestClock {
  using time_point = std::chrono::steady_clock::time_point;
  time_point submitted{};
  std::optional<time_point> first_token;  // the earliest first token of any choice
  std::optional<time_point> last_token;   // the latest event with tokens of any choice
  std::optional<double> queue_s;          // the first choice's wait for a slot (submit to admission)
  int32_t prompt_tokens = 0;
  int32_t cached_tokens = 0;         // prompt tokens continued from the prefix cache, in [0, prompt_tokens]
  int64_t completion_tokens = 0;     // every choice's, as the usage counts them
  int32_t choices_with_tokens = 0;   // choices that produced a first token
  int64_t steps = 0;                 // engine steps that gave the request tokens
  int64_t drafted_tokens = 0;        // speculative verify: draft tokens checked (drafter and lookup)
  int64_t accepted_tokens = 0;       // of them, accepted
};

// The `timings` numbers. Rates are 0 where their time or count is 0 (a whole prompt from the cache, one token).
struct RequestTimings {
  struct Drafts {
    int64_t drafted_tokens = 0, accepted_tokens = 0;
  };
  int32_t cached_tokens = 0;           // cache_n: the usage's cached tokens
  int32_t computed_prompt_tokens = 0;  // prompt_n: prompt tokens the prefill computed (prompt - cached)
  // prompt_ms: admission to the first token. The slot wait is left out (it is in ttft_ms): it is not prompt work, and
  // a busy server would otherwise show a slow prefill. A preempted request's recompute stays in.
  double prompt_ms = 0;
  double prompt_tokens_per_s = 0;
  int64_t generated_tokens = 0;        // predicted_n: the usage's completion tokens
  double decode_ms = 0;                // predicted_ms: the first token to the last
  // predicted_per_second: the tokens after each choice's first over decode_ms (a first token belongs to the prompt).
  double decode_tokens_per_s = 0;
  double ttft_ms = 0;                  // submit to the first token, slot wait included
  std::optional<Drafts> drafts;        // only when speculative steps checked drafts
};

// nullopt before any first token (nothing was timed: an error or a cancel while waiting).
[[nodiscard]] std::optional<RequestTimings> timings_of(const RequestClock &clock);

// The `timings` object: cache_n, prompt_n, prompt_ms, prompt_per_second, predicted_n, predicted_ms,
// predicted_per_second, ttft_ms, and draft_n / draft_n_accepted when there were drafts.
[[nodiscard]] json::Value to_json(const RequestTimings &t);

}  // namespace xenithium::server
