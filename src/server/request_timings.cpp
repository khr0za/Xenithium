// Xenithium · a request's times and the `timings` object (request_timings.hpp).
#include "xenithium/server/request_timings.hpp"

#include <algorithm>

namespace xenithium::server {

namespace {

using ms = std::chrono::duration<double, std::milli>;
constexpr double kMsPerSecond = 1000.0;

// tokens per second over `span_ms`; 0 when either is not positive (no division by zero, never a negative rate)
double per_second(double tokens, double span_ms) { return tokens > 0 && span_ms > 0 ? tokens * kMsPerSecond / span_ms : 0.0; }

}  // namespace

std::optional<RequestTimings> timings_of(const RequestClock &clock) {
  if (!clock.first_token) return std::nullopt;
  RequestTimings t;
  t.cached_tokens = std::clamp(clock.cached_tokens, 0, clock.prompt_tokens);
  t.computed_prompt_tokens = clock.prompt_tokens - t.cached_tokens;
  t.ttft_ms = ms(*clock.first_token - clock.submitted).count();
  // The engine measures the slot wait on its own clock from its own submit, a little after the server's: never let
  // the difference make the prompt time negative.
  t.prompt_ms = std::max(0.0, t.ttft_ms - clock.queue_s.value_or(0.0) * kMsPerSecond);
  t.prompt_tokens_per_s = per_second(t.computed_prompt_tokens, t.prompt_ms);
  t.generated_tokens = clock.completion_tokens;
  t.decode_ms = clock.last_token ? std::max(0.0, ms(*clock.last_token - *clock.first_token).count()) : 0.0;
  t.decode_tokens_per_s = per_second(static_cast<double>(clock.completion_tokens - clock.choices_with_tokens), t.decode_ms);
  if (clock.drafted_tokens > 0) t.drafts = RequestTimings::Drafts{.drafted_tokens = clock.drafted_tokens, .accepted_tokens = clock.accepted_tokens};
  return t;
}

json::Value to_json(const RequestTimings &t) {
  json::Value v = json::Value::object();
  v.set("cache_n", json::Value::integer(t.cached_tokens));
  v.set("prompt_n", json::Value::integer(t.computed_prompt_tokens));
  v.set("prompt_ms", json::Value::real(t.prompt_ms));
  v.set("prompt_per_second", json::Value::real(t.prompt_tokens_per_s));
  v.set("predicted_n", json::Value::integer(t.generated_tokens));
  v.set("predicted_ms", json::Value::real(t.decode_ms));
  v.set("predicted_per_second", json::Value::real(t.decode_tokens_per_s));
  v.set("ttft_ms", json::Value::real(t.ttft_ms));
  if (t.drafts) {
    v.set("draft_n", json::Value::integer(t.drafts->drafted_tokens));
    v.set("draft_n_accepted", json::Value::integer(t.drafts->accepted_tokens));
  }
  return v;
}

}  // namespace xenithium::server
