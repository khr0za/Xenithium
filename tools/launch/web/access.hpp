// Xenithium · who may use the console. The console can launch and stop processes and its
// proxy adds the engine's admin token, so it guards itself:
//   - a console sign-in token, off by default on loopback. Where it is decided, first match wins:
//       1. the launcher's environment (XEN_CONSOLE_TOKEN, or XEN_CONSOLE_AUTH=off), exported in the shell: the Keys
//          screen shows it and cannot change it;
//       2. console.env (`--console-env FILE`, which scripts/console.sh passes): the same two lines, read at start; a
//          change on the Keys screen is written back into the file, so `scripts/console.sh token` prints the live one;
//       3. without a file (the launcher started by hand), the `access` section of console.json: a salted SHA-256.
//     Listening beyond loopback with nothing decided, the console refuses to start.
//   - a session cookie (HttpOnly, SameSite=Strict) after POST /api/session: EventSource cannot send headers.
//   - after 5 wrong tokens from one address, 1 s more for each next try, up to 30 s.
//   - every request but GET and HEAD carries X-Xenithium-Console: 1 (other origins cannot send it without CORS).
//   - a Host that is not a bound address, localhost or a name in XEN_CONSOLE_HOSTS gets 421 (DNS rebinding).
//   - with nothing decided about a token, a request a reverse proxy relayed (a forwarding header) gets 403: the
//     proxy would hand every client it lets in the rights of this machine.
#pragma once

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <map>
#include <mutex>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <vector>

#include "http_server.hpp"
#include "store.hpp"
#include "xenithium/util/failure_backoff.hpp"
#include "xenithium/util/json.hpp"
#include "xenithium/util/token_rules.hpp"

namespace xenithium::launch::web {

// Where the console listens: `--web ADDR` ("127.0.0.1:8800", "0.0.0.0:8800", "[::1]:8800", "localhost", ":9000").
struct Bind {
  std::string host = "127.0.0.1";
  int port = 8800;
  bool loopback = true;
  [[nodiscard]] std::string text() const;  // as the access body shows it: "127.0.0.1:8800"
};
inline constexpr std::string_view kDefaultBind = "127.0.0.1:8800";
// nullopt with `error` naming the value and the form it takes.
[[nodiscard]] std::optional<Bind> parse_bind(std::string_view addr, std::string &error);

// What the launcher's environment decides (read once, at start).
struct AccessEnvironment {
  std::optional<std::string> token{};  // XEN_CONSOLE_TOKEN
  std::optional<std::string> auth{};  // XEN_CONSOLE_AUTH: "off" is the only value it takes
  std::vector<std::string> hosts{};  // XEN_CONSOLE_HOSTS: names besides the bound address and localhost, comma separated
  [[nodiscard]] static AccessEnvironment from_process();
};

// console.env's two sign-in lines; an empty line counts as unset.
struct SignInLines {
  std::optional<std::string> token{};  // XEN_CONSOLE_TOKEN
  std::optional<std::string> auth{};  // XEN_CONSOLE_AUTH
  [[nodiscard]] static SignInLines read(const std::string &path);  // a missing file has neither
};

// The `access` section of console.json.
struct AccessRecord {
  static constexpr std::string_view kSection = "access";
  std::optional<std::string> auth{};  // "token" | "off"; nullopt = nobody decided
  std::string salt{};  // hex; the token is kept as sha256(salt + token)
  std::string sha256{};
  std::optional<int64_t> changed_at_ms{};
  [[nodiscard]] static AccessRecord from_json(const json::Value &v);
  [[nodiscard]] json::Value to_json() const;
};

// A token the console takes: util/token_rules.hpp (16 to 256 characters, no spaces), shared with the server's admin
// token.
using util::token_problem;

// How long sign-ins are kept, and how many (designated initialisers; the defaults are the console's).
struct SessionLimits {
  // A session ends this long after its sign-in, whatever the browser does meanwhile: a cookie copied off a machine
  // stops working within a week.
  std::chrono::seconds max_age{std::chrono::hours(24 * 7)};
  // Sessions held at once; a sign-in past it ends the oldest (a few browsers each sign in a few times).
  size_t max_sessions = 256;
  // Addresses whose wrong tokens are remembered for the backoff, each for `failure_memory` after its last one; past
  // the count the oldest is forgotten (many addresses, an IPv6 range, cannot grow the table without bound).
  size_t max_failing_addresses = 4096;
  std::chrono::seconds failure_memory{std::chrono::minutes(10)};
};

class AccessControl {
 public:
  static constexpr std::string_view kCookieName = "xen_console_session";
  // The backoff's own defaults: 5 free wrong tokens, then up to 30 s (util/failure_backoff.hpp).
  static constexpr int kFreeAttempts = util::BackoffLimits{}.free_attempts;
  static constexpr std::chrono::seconds kMaxBackoff = util::BackoffLimits{}.max_wait;

  // console_env: console.env's path ("" = no file: a token set on the screen goes to console.json as a hash).
  AccessControl(Bind bind, AccessEnvironment env, ConsoleStore &store, std::string console_env = {}, SessionLimits limits = {});

  // Why the console must not start with these settings; nullopt = it may.
  [[nodiscard]] std::optional<std::string> refusal() const;

  // The checks before any route. Throw ApiError: 421 (Host), 403 (a request a proxy relayed while nobody decided
  // about a sign-in token; a write without X-Xenithium-Console), 401 (no session while a token is required).
  void check_host(const http::Request &req) const;
  void check_relayed(const http::Request &req) const;
  void check_write_header(const http::Request &req) const;
  void check_session(const http::Request &req) const;

  // This machine's own browser or program: a loopback peer whose request no proxy relayed (a reverse proxy on this
  // machine relays everyone from loopback). Only it may set the first token or change keys while none is required.
  [[nodiscard]] static bool from_this_machine(const http::Request &req, const Peer &peer);

  [[nodiscard]] bool token_required() const;
  // The console listens on an address other computers reach (not 127.0.0.1 / ::1).
  [[nodiscard]] bool listens_beyond_this_machine() const { return !bind_.loopback; }
  [[nodiscard]] bool signed_in(const http::Request &req) const;

  // POST /api/session: the Set-Cookie value for a right token (or when no token is required). ApiError 401 for a
  // wrong one, 429 while its sender must wait (server::backoff_client: the peer's address, relayed apart on loopback).
  [[nodiscard]] std::string sign_in(std::string_view token, const http::Request &req, const Peer &peer);
  // DELETE /api/session: the Set-Cookie value that removes the cookie.
  [[nodiscard]] std::string sign_out(const http::Request &req);
  // What the access tables hold now: sessions, and addresses with wrong tokens remembered.
  struct Held {
    size_t sessions = 0;
    size_t failing_addresses = 0;
  };
  [[nodiscard]] Held held() const;
  // GET /api/access.
  [[nodiscard]] json::Value describe(const http::Request &req) const;
  // PUT /api/access: the new access; `cookie` gets a session for this browser when a token was set.
  [[nodiscard]] json::Value change(const json::Value &body, const http::Request &req, const Peer &peer, std::optional<std::string> &cookie);

 private:
  enum class Source { none, console, file, environment };
  struct Decision {
    std::optional<std::string> auth{};  // "token" | "off"; nullopt = nobody decided
    Source source = Source::none;
  };
  [[nodiscard]] Decision decision() const;
  [[nodiscard]] bool token_matches(std::string_view token) const;
  [[nodiscard]] std::optional<std::string> session_of(const http::Request &req) const;
  [[nodiscard]] std::string new_session_locked();
  // Under mu_: forgets sessions past their age and failures past their memory.
  void expire_locked(std::chrono::steady_clock::time_point now);
  [[nodiscard]] bool host_allowed(std::string_view host) const;
  [[nodiscard]] std::optional<std::string> file_refusal() const;
  // A change from the Keys screen (`token`: the new one; nullopt: no sign-in) into console.env, the token's one home
  // while there is one, or console.json.
  void write_file_decision(const std::optional<std::string> &token);
  void write_store_decision(const std::optional<std::string> &token);

  Bind bind_;
  AccessEnvironment env_;
  SessionLimits limits_;
  ConsoleStore &store_;
  std::string file_path_;
  // A token held in memory (the environment's, the file's) is compared through a hash too: constant time, one code path.
  std::string held_salt_;
  std::string env_hash_;
  std::set<std::string> local_addresses_;  // this machine's addresses, for a wildcard bind

  mutable std::mutex file_mu_;  // console.env's lines as last read or written
  SignInLines file_;
  std::string file_hash_;

  mutable std::mutex mu_;
  std::map<std::string, std::chrono::steady_clock::time_point> sessions_;  // session id -> its sign-in
  util::FailureBackoff failures_;  // wrong tokens by server::backoff_client
};

}  // namespace xenithium::launch::web
