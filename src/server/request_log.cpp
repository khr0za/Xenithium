// Changed by khr0za.
// Xenithium · the finished-requests log (request_log.hpp).
#include "xenithium/server/request_log.hpp"

#include <cstddef>

namespace xenithium::server {

namespace {

json::Value optional_int(const std::optional<int64_t> &v) { return v ? json::Value::integer(*v) : json::Value(); }

}  // namespace

json::Value to_json(const RequestRecord &r) {
  json::Value v = json::Value::object();
  v.set("id", json::Value::string(r.id));
  v.set("finished_at_ms", json::Value::integer(r.finished_at_ms));
  v.set("client", json::Value::string(r.client));
  v.set("prompt_tokens", json::Value::integer(r.prompt_tokens));
  v.set("cached_tokens", json::Value::integer(r.cached_tokens));
  v.set("cache_source", json::Value::string(r.cache_source));
  v.set("completion_tokens", json::Value::integer(r.completion_tokens));
  v.set("queue_ms", optional_int(r.queue_ms));
  v.set("ttft_ms", optional_int(r.ttft_ms));
  v.set("e2e_ms", json::Value::integer(r.e2e_ms));
  v.set("steps", json::Value::integer(r.steps));
  // tokens per engine step that gave the request tokens; null when no step did
  v.set("tokens_per_step", r.steps > 0 ? json::Value::real(static_cast<double>(r.completion_tokens) / static_cast<double>(r.steps)) : json::Value());
  v.set("finish", json::Value::string(r.finish));
  return v;
}

void RequestLog::add(RequestRecord r) {
  if (ring_.size() == kCapacity) ring_.pop_front();
  ring_.push_back(std::move(r));
}

std::vector<const RequestRecord *> RequestLog::since(int64_t since_ms, size_t limit) const {
  std::vector<const RequestRecord *> out;
  for (const RequestRecord &r : ring_)
    if (r.finished_at_ms > since_ms) out.push_back(&r);
  if (out.size() > limit) out.erase(out.begin(), out.end() - static_cast<std::ptrdiff_t>(limit));
  return out;
}

}  // namespace xenithium::server
