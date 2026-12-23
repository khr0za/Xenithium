// Changed by khr0za.
// Xenithium · the bench library's client on the engine the console runs (tools/bench/client.hpp): its endpoint with the
// admin token as the bearer key (a server that requires API keys admits the token), the model it serves and what it
// accepts beyond the OpenAI fields, probed as `blueshift-bench run` probes them.
#pragma once

#include <optional>
#include <string>

#include "client.hpp"

namespace xenithium::launch::web {

struct ServedEndpoint {
  bench::Client client;
  bench::ModelInfo model;
};

// base_url: the engine's ("http://127.0.0.1:8000"). nullopt + err when it does not answer or lists no model.
[[nodiscard]] std::optional<ServedEndpoint> open_served_endpoint(const std::string &base_url, const std::string &admin_token, std::string &err);

}  // namespace xenithium::launch::web
