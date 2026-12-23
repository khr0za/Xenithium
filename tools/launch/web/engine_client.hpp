// Xenithium · the console's client of the running engine: every request it makes carries the admin token (when one is
// set) and X-Xenithium-Client, so the engine names it. The endpoint is the server
// ServerControl watches; with none, every call answers unreachable at once. The token goes only to the endpoint's own
// process, once it holds the listening socket on the endpoint's port (proc.hpp listens_on): while a launched server
// loads, its port is free, and a program that takes it then would receive the token with the console's first call.
// A server that answers the token with 401 (one started with another token, then adopted) is called without it
// until another server runs.
#pragma once

#include <chrono>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>

#include "upstream.hpp"
#include "xenithium/util/json.hpp"

namespace xenithium::launch::web {

// Client names the console's own requests carry.
namespace client {
constexpr std::string_view kConsole = "console";  // the backend's own reads (status, drain)
constexpr std::string_view kBench = "bench";
constexpr std::string_view kLab = "lab";
// Chat from a browser: chat@local on this machine, else chat@<the browser's address>.
[[nodiscard]] std::string chat_from(std::string_view peer_address, bool loopback);
}  // namespace client

struct EngineEndpoint {
  std::string host = "127.0.0.1";
  int port = 0;
  int pid = 0;  // the server process: another pid is another server (its history starts again)
};

struct EngineReply {
  bool reachable = false;  // false: no server, or it did not answer (error says why)
  int status = 0;
  std::string body{};
  std::string error{};
  // The body as JSON; null when it is not JSON.
  [[nodiscard]] json::Value json() const;
};

class EngineClient {
 public:
  // admin_token: the token the server was started with ("" = none; the engine then trusts loopback peers).
  explicit EngineClient(std::function<std::string()> admin_token);

  void set_endpoint(std::optional<EngineEndpoint> e);
  [[nodiscard]] std::optional<EngineEndpoint> endpoint() const;
  // "http://127.0.0.1:8000"; "" while no server runs.
  [[nodiscard]] std::string base_url() const;

  [[nodiscard]] EngineReply get(std::string_view target, std::string_view client_name = client::kConsole,
                                std::chrono::milliseconds timeout = kDefaultTimeout) const;
  [[nodiscard]] EngineReply post(std::string_view target, const json::Value &body, std::string_view client_name = client::kConsole,
                                 std::chrono::milliseconds timeout = kDefaultTimeout) const;
  // A request whose answer is read as it streams (the proxy, the event relay), with the token and the client name
  // added to its headers. nullptr when no server runs or it did not take the connection (error says why).
  [[nodiscard]] std::unique_ptr<UpstreamCall> open(UpstreamRequest req, std::string_view client_name, std::string &error) const;

  static constexpr std::chrono::milliseconds kDefaultTimeout{5000};
  static constexpr std::chrono::milliseconds kConnectTimeout{1000};

 private:
  [[nodiscard]] EngineReply call(UpstreamRequest req, std::string_view client_name, std::chrono::milliseconds timeout) const;
  // Whether `e`'s process listens on its port; a yes is kept until the endpoint changes (a listener stays).
  [[nodiscard]] bool token_may_go_to(const EngineEndpoint &e) const;

  // The server that answered the admin token with 401: it was started with another token (a server started by hand
  // and then adopted). Sending the token again only adds a wrong token against this machine's address in the server's
  // backoff, which makes every local client of it wait, so calls to that server go without one until another server
  // runs. Shared with the calls in flight, which report their answer's status (UpstreamCall::on_head).
  struct TokenRefusal {
    std::mutex mu;
    std::optional<EngineEndpoint> server;  // nullopt: no server refused it
  };
  [[nodiscard]] bool token_refused_by(const EngineEndpoint &e) const;
  static void note_answer(TokenRefusal &refusal, const EngineEndpoint &e, int status);

  std::function<std::string()> admin_token_;
  std::shared_ptr<TokenRefusal> refusal_ = std::make_shared<TokenRefusal>();
  mutable std::mutex mu_;
  std::optional<EngineEndpoint> endpoint_;
  mutable bool listener_confirmed_ = false;  // under mu_: endpoint_'s process was seen listening on its port
};

}  // namespace xenithium::launch::web
