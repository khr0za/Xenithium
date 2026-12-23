// Changed by khr0za.
// Xenithium · the console's client of the running engine (engine_client.hpp).
#include "engine_client.hpp"

#include <cstdio>

#include "api_error.hpp"
#include "proc.hpp"

namespace xenithium::launch::web {

namespace {

// One server process at one port: another pid is another server, another port another listener.
bool same_server(const EngineEndpoint &a, const EngineEndpoint &b) { return a.pid == b.pid && a.port == b.port; }

}  // namespace

std::string client::chat_from(std::string_view peer_address, bool loopback) {
  return loopback ? std::string("chat@local") : "chat@" + std::string(peer_address);
}

json::Value EngineReply::json() const {
  json::Value v;
  return json::parse(body, v) ? v : json::Value();
}

EngineClient::EngineClient(std::function<std::string()> admin_token) : admin_token_(std::move(admin_token)) {}

void EngineClient::set_endpoint(std::optional<EngineEndpoint> e) {
  {
    std::lock_guard<std::mutex> g(refusal_->mu);
    if (refusal_->server && !(e && same_server(*refusal_->server, *e))) refusal_->server.reset();  // another server: try the token again
  }
  std::lock_guard<std::mutex> g(mu_);
  const bool same = endpoint_ && e && same_server(*endpoint_, *e);
  if (!same) listener_confirmed_ = false;
  endpoint_ = std::move(e);
}

bool EngineClient::token_may_go_to(const EngineEndpoint &e) const {
  {
    std::lock_guard<std::mutex> g(mu_);
    if (listener_confirmed_ && endpoint_ && same_server(*endpoint_, e)) return true;
  }
  if (!listens_on(e.pid, e.port)) return false;  // outside the lock: a /proc walk
  std::lock_guard<std::mutex> g(mu_);
  if (endpoint_ && same_server(*endpoint_, e)) listener_confirmed_ = true;
  return true;
}

bool EngineClient::token_refused_by(const EngineEndpoint &e) const {
  std::lock_guard<std::mutex> g(refusal_->mu);
  return refusal_->server && same_server(*refusal_->server, e);
}

void EngineClient::note_answer(TokenRefusal &refusal, const EngineEndpoint &e, int http_status) {
  if (http_status != status::kUnauthorized) return;  // the right admin token passes every gate of the server
  std::lock_guard<std::mutex> g(refusal.mu);
  if (refusal.server && same_server(*refusal.server, e)) return;
  refusal.server = e;
  std::fprintf(stderr,
               "blueshift-launch: the server on port %d (pid %d) refused the console's admin token: it was started with another one. "
               "The console calls it without a token until another server runs.\n",
               e.port, e.pid);
}

std::optional<EngineEndpoint> EngineClient::endpoint() const {
  std::lock_guard<std::mutex> g(mu_);
  return endpoint_;
}

std::string EngineClient::base_url() const {
  const std::optional<EngineEndpoint> e = endpoint();
  return e ? "http://" + e->host + ":" + std::to_string(e->port) : std::string();
}

std::unique_ptr<UpstreamCall> EngineClient::open(UpstreamRequest req, std::string_view client_name, std::string &error) const {
  const std::optional<EngineEndpoint> e = endpoint();
  if (!e) {
    error = "no server is running";
    return nullptr;
  }
  const std::string token = admin_token_ ? admin_token_() : std::string();
  const bool with_token = !token.empty() && !token_refused_by(*e) && token_may_go_to(*e);
  if (with_token) req.headers.emplace_back("Authorization", "Bearer " + token);
  req.headers.emplace_back("X-Xenithium-Client", std::string(client_name));
  auto c = std::make_unique<UpstreamCall>();
  if (with_token) c->on_head([refusal = refusal_, server = *e](int http_status) { note_answer(*refusal, server, http_status); });
  if (!c->open(e->host, e->port, req, kConnectTimeout)) {
    error = c->error();
    return nullptr;
  }
  return c;
}

EngineReply EngineClient::call(UpstreamRequest req, std::string_view client_name, std::chrono::milliseconds timeout) const {
  EngineReply r;
  const std::unique_ptr<UpstreamCall> c = open(std::move(req), client_name, r.error);
  if (!c) return r;
  if (!c->read_head(timeout)) {
    r.error = c->error();
    return r;
  }
  r.status = c->status();
  r.reachable = c->read_all(r.body, timeout);
  if (!r.reachable) r.error = c->error().empty() ? "the answer did not complete in time" : c->error();
  return r;
}

EngineReply EngineClient::get(std::string_view target, std::string_view client_name, std::chrono::milliseconds timeout) const {
  return call({.method = "GET", .target = std::string(target), .headers = {{"Accept", "application/json"}}, .body = {}}, client_name, timeout);
}

EngineReply EngineClient::post(std::string_view target, const json::Value &body, std::string_view client_name, std::chrono::milliseconds timeout) const {
  return call({.method = "POST", .target = std::string(target), .headers = {{"Content-Type", "application/json"}, {"Accept", "application/json"}}, .body = json::dump(body)},
              client_name, timeout);
}

}  // namespace xenithium::launch::web
