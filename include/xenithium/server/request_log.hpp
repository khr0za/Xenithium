// Changed by khr0za.
// Xenithium · the finished-requests log of GET /xenithium/v1/requests (and the events stream's `request` event): one
// record per finished request, the last kCapacity kept. Loop thread only.
#pragma once

#include <cstddef>
#include <cstdint>
#include <deque>
#include <optional>
#include <string>
#include <vector>

#include "xenithium/util/json.hpp"

namespace xenithium::server {

struct RequestRecord {
  std::string id;  // the response id (chatcmpl-..., cmpl-..., resp_...)
  int64_t finished_at_ms = 0;  // Unix ms
  std::string client;  // the API key's name, the admin-named client or the peer address
  int64_t prompt_tokens = 0, cached_tokens = 0, completion_tokens = 0;
  std::string cache_source = "none";  // where the cached tokens came from: core::cache_source_name
  std::optional<int64_t> queue_ms;  // submit to admission; nullopt when the engine never admitted it
  std::optional<int64_t> ttft_ms;   // submit to the first token (queue included); nullopt without a token
  int64_t e2e_ms = 0;               // submit to the last event
  int64_t steps = 0;                // engine steps that gave this request tokens (every choice's)
  std::string finish;               // "stop", "length", "abort" or "error"
};

[[nodiscard]] json::Value to_json(const RequestRecord &r);

class RequestLog {
 public:
  static constexpr size_t kCapacity = 1000;  // the console's per-request views read at most this many
  static constexpr size_t kDefaultLimit = 100;

  void add(RequestRecord r);
  // The records finished after `since_ms` (exclusive), oldest first, at most `limit` of the newest.
  [[nodiscard]] std::vector<const RequestRecord *> since(int64_t since_ms, size_t limit) const;
  [[nodiscard]] size_t size() const { return ring_.size(); }

 private:
  std::deque<RequestRecord> ring_;
};

}  // namespace xenithium::server
