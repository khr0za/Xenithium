// Changed by khr0za.
// Xenithium · who may use the console (access.hpp).
#include "access.hpp"

#include <arpa/inet.h>
#include <ifaddrs.h>
#include <netinet/in.h>

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <set>

#include "api_error.hpp"
#include "clock.hpp"
#include "json_out.hpp"
#include "router.hpp"
#include "secrets.hpp"
#include "settings.hpp"
#include "xenithium/server/local_caller.hpp"
#include "xenithium/settings/env_file.hpp"
#include "xenithium/util/env.hpp"
#include "xenithium/util/sha256.hpp"

namespace xenithium::launch::web {

namespace {

constexpr size_t kSaltBytes = 16;
constexpr size_t kSessionBytes = 32;
constexpr int kMaxPort = 65535;
// console.env's sign-in lines (config/console.example.env; scripts/console.sh reads the same two).
constexpr std::string_view kTokenKey = "XEN_CONSOLE_TOKEN";
constexpr std::string_view kAuthKey = "XEN_CONSOLE_AUTH";

std::string random_hex(size_t bytes) {
  static constexpr char kHex[] = "0123456789abcdef";
  std::string out;
  for (const unsigned char c : random_bytes(bytes)) out += {kHex[c >> 4], kHex[c & 15]};
  return out;
}

std::string hash_of(std::string_view salt, std::string_view token) { return util::sha256_hex(std::string(salt) + std::string(token)); }

std::string cookie_for(std::string_view session) {
  return std::string(AccessControl::kCookieName) + "=" + std::string(session) + "; Path=/; HttpOnly; SameSite=Strict";
}

// The host part of a Host header: "127.0.0.1:8800" -> "127.0.0.1", "[::1]:8800" -> "::1".
std::string host_part(std::string_view h) {
  if (h.starts_with('[')) {
    const size_t close = h.find(']');
    return std::string(h.substr(1, close == std::string_view::npos ? std::string_view::npos : close - 1));
  }
  const size_t colon = h.find(':');
  std::string out(h.substr(0, colon));
  std::transform(out.begin(), out.end(), out.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
  return out;
}

std::set<std::string> machine_addresses() {
  std::set<std::string> out;
  ifaddrs *list = nullptr;
  if (getifaddrs(&list) != 0) return out;
  for (const ifaddrs *a = list; a; a = a->ifa_next) {
    if (!a->ifa_addr) continue;
    char buf[INET6_ADDRSTRLEN] = {};
    if (a->ifa_addr->sa_family == AF_INET) inet_ntop(AF_INET, &reinterpret_cast<const sockaddr_in *>(a->ifa_addr)->sin_addr, buf, sizeof buf);
    else if (a->ifa_addr->sa_family == AF_INET6) inet_ntop(AF_INET6, &reinterpret_cast<const sockaddr_in6 *>(a->ifa_addr)->sin6_addr, buf, sizeof buf);
    if (buf[0]) out.insert(buf);
  }
  freeifaddrs(list);
  return out;
}

bool is_wildcard(std::string_view host) { return host == "0.0.0.0" || host == "::" || host.empty(); }

std::string trimmed(std::string_view s) {
  while (!s.empty() && (s.front() == ' ' || s.front() == '\t')) s.remove_prefix(1);
  while (!s.empty() && (s.back() == ' ' || s.back() == '\t')) s.remove_suffix(1);
  return std::string(s);
}

std::optional<std::string> non_empty(const settings::EnvValues &values, std::string_view key) {
  const auto it = values.find(std::string(key));
  if (it == values.end() || it->second.empty()) return std::nullopt;
  return it->second;
}

}  // namespace

std::string Bind::text() const { return (host.find(':') != std::string::npos ? "[" + host + "]" : host) + ":" + std::to_string(port); }

std::optional<Bind> parse_bind(std::string_view addr, std::string &error) {
  Bind b;
  std::string_view host = addr, port;
  if (addr.starts_with('[')) {
    const size_t close = addr.find(']');
    if (close == std::string_view::npos) {
      error = "--web " + std::string(addr) + ": an IPv6 address goes in brackets, [::1]:8800";
      return std::nullopt;
    }
    host = addr.substr(1, close - 1);
    if (close + 1 < addr.size() && addr[close + 1] == ':') port = addr.substr(close + 2);
  } else if (const size_t colon = addr.rfind(':'); colon != std::string_view::npos) {
    host = addr.substr(0, colon);
    port = addr.substr(colon + 1);
  }
  if (!host.empty()) b.host = host == "localhost" ? "127.0.0.1" : std::string(host);
  if (!port.empty()) {
    const int p = std::atoi(std::string(port).c_str());
    if (p <= 0 || p > kMaxPort || port.find_first_not_of("0123456789") != std::string_view::npos) {
      error = "--web " + std::string(addr) + ": the port must be a number from 1 to 65535 (127.0.0.1:8800)";
      return std::nullopt;
    }
    b.port = p;
  }
  b.loopback = is_loopback_address(b.host);
  return b;
}

AccessEnvironment AccessEnvironment::from_process() {
  AccessEnvironment e;
  if (const auto t = util::env_text("XEN_CONSOLE_TOKEN"); t && !t->empty()) e.token = std::string(*t);
  if (const auto a = util::env_text("XEN_CONSOLE_AUTH"); a && !a->empty()) e.auth = std::string(*a);
  const std::string hosts(util::env_text("XEN_CONSOLE_HOSTS").value_or(""));
  for (size_t at = 0; at <= hosts.size();) {
    const size_t comma = std::min(hosts.find(',', at), hosts.size());
    if (std::string h = trimmed(std::string_view(hosts).substr(at, comma - at)); !h.empty()) {
      std::transform(h.begin(), h.end(), h.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
      e.hosts.push_back(h);
    }
    at = comma + 1;
  }
  return e;
}

SignInLines SignInLines::read(const std::string &path) {
  if (path.empty()) return {};
  const settings::EnvValues v = settings::EnvFile::read(path).values();
  return {.token = non_empty(v, kTokenKey), .auth = non_empty(v, kAuthKey)};
}

AccessRecord AccessRecord::from_json(const json::Value &v) {
  AccessRecord r;
  if (!v.is_object()) return r;
  r.auth = string_at(v, "auth");
  r.salt = string_at(v, "salt").value_or("");
  r.sha256 = string_at(v, "sha256").value_or("");
  r.changed_at_ms = int_at(v, "changed_at_ms");
  return r;
}

json::Value AccessRecord::to_json() const {
  return jobj({{"auth", jstr_or_null(auth)}, {"salt", jstr(salt)}, {"sha256", jstr(sha256)}, {"changed_at_ms", jint_or_null(changed_at_ms)}});
}

AccessControl::AccessControl(Bind bind, AccessEnvironment env, ConsoleStore &store, std::string console_env, SessionLimits limits)
    : bind_(std::move(bind)),
      env_(std::move(env)),
      limits_(limits),
      store_(store),
      file_path_(std::move(console_env)),
      held_salt_(random_hex(kSaltBytes)),
      file_(SignInLines::read(file_path_)),
      failures_({.free_attempts = kFreeAttempts, .max_wait = kMaxBackoff, .memory = limits.failure_memory, .max_clients = limits.max_failing_addresses}) {
  if (env_.token) env_hash_ = hash_of(held_salt_, *env_.token);
  if (file_.token) file_hash_ = hash_of(held_salt_, *file_.token);
  if (is_wildcard(bind_.host)) local_addresses_ = machine_addresses();
}

AccessControl::Decision AccessControl::decision() const {
  if (env_.token) return {.auth = "token", .source = Source::environment};
  if (env_.auth == "off") return {.auth = "off", .source = Source::environment};
  {
    std::lock_guard<std::mutex> g(file_mu_);
    // Sign-in turned off keeps the file's token for later, unused (as scripts/console.sh reads the file).
    if (file_.auth == "off") return {.auth = "off", .source = Source::file};
    if (file_.token) return {.auth = "token", .source = Source::file};
  }
  const AccessRecord r = store_.get<AccessRecord>();
  if (r.auth == "off" || (r.auth == "token" && !r.sha256.empty())) return {.auth = r.auth, .source = Source::console};
  return {.auth = std::nullopt, .source = Source::none};
}

// What console.env holds that the console cannot use; only read when the environment does not decide over it.
std::optional<std::string> AccessControl::file_refusal() const {
  std::lock_guard<std::mutex> g(file_mu_);
  if (file_.auth && *file_.auth != "off")
    return std::string(kAuthKey) + "=" + *file_.auth + " in " + file_path_ + " is not a value the console takes: set it to off, or leave it empty.";
  if (file_.token && !file_.auth)
    if (const std::optional<std::string> p = token_problem(*file_.token)) return std::string(kTokenKey) + " in " + file_path_ + " cannot be used: " + *p;
  return std::nullopt;
}

std::optional<std::string> AccessControl::refusal() const {
  if (env_.auth && *env_.auth != "off")
    return "XEN_CONSOLE_AUTH=" + *env_.auth + " is not a value the console takes: set XEN_CONSOLE_AUTH=off to run it without a token, or unset it.";
  if (env_.auth && env_.token) return "XEN_CONSOLE_AUTH=off and XEN_CONSOLE_TOKEN are both set: unset one of them.";
  if (env_.token)
    if (const std::optional<std::string> p = token_problem(*env_.token)) return "XEN_CONSOLE_TOKEN cannot be used: " + *p;
  if (!env_.token && !env_.auth)
    if (std::optional<std::string> p = file_refusal()) return p;
  if (!bind_.loopback && !decision().auth)
    return "blueshift-launch --web " + bind_.text() +
           " listens beyond this machine, and nobody has decided about a console sign-in token. Set XEN_CONSOLE_TOKEN (16 to 256 characters) in "
           "config/console.env (scripts/console.sh start makes the file with one) or the environment, or XEN_CONSOLE_AUTH=off to leave the console "
           "open; or start it once on " +
           std::string(kDefaultBind) + " and set a token under Keys.";
  return std::nullopt;
}

bool AccessControl::token_required() const { return decision().auth == "token"; }

bool AccessControl::token_matches(std::string_view token) const {
  switch (decision().source) {
    case Source::environment:
      return util::equal_constant_time(hash_of(held_salt_, token), env_hash_);
    case Source::file: {
      std::lock_guard<std::mutex> g(file_mu_);
      return util::equal_constant_time(hash_of(held_salt_, token), file_hash_);
    }
    case Source::console: {
      const AccessRecord r = store_.get<AccessRecord>();
      return !r.sha256.empty() && util::equal_constant_time(hash_of(r.salt, token), r.sha256);
    }
    case Source::none:
      return false;
  }
  return false;
}

bool AccessControl::host_allowed(std::string_view host) const {
  const std::string h = host_part(host);
  if (h.empty()) return false;
  if (h == "localhost" || is_loopback_address(h)) return true;
  if (h == bind_.host) return true;
  if (is_wildcard(bind_.host) && local_addresses_.contains(h)) return true;
  return std::ranges::find(env_.hosts, h) != env_.hosts.end();
}

void AccessControl::check_host(const http::Request &req) const {
  const std::string *host = req.header("host");
  if (!host || !host_allowed(*host))
    throw ApiError(status::kMisdirected, "misdirected",
                   "The console does not answer to " + (host ? "\"" + *host + "\"" : std::string("a request without a Host")) +
                       ". Open it by its address, or add the name to XEN_CONSOLE_HOSTS in config/console.env and restart the console.");
}

void AccessControl::check_relayed(const http::Request &req) const {
  if (decision().auth) return;  // a token, or sign-in turned off on purpose: the operator decided who gets in
  if (const http::Header *relayed = server::proxy_header(req))
    throw ApiError(status::kForbidden, "relayed",
                   "This console has no sign-in token, and this request came through a proxy (it carries " + relayed->name +
                       "): everyone the proxy lets in would control the console. Set XEN_CONSOLE_TOKEN in config/console.env (16 to 256 characters) "
                       "and run scripts/console.sh restart, or set XEN_CONSOLE_AUTH=off there to leave it open on purpose.");
}

bool AccessControl::from_this_machine(const http::Request &req, const Peer &peer) { return peer.loopback && !server::proxy_header(req); }

void AccessControl::check_write_header(const http::Request &req) const {
  if (req.method == "GET" || req.method == "HEAD") return;
  const std::string *mark = req.header("x-xenithium-console");
  if (!mark || *mark != "1") throw ApiError(status::kForbidden, "forbidden", "This request did not come from the console.");
}

std::optional<std::string> AccessControl::session_of(const http::Request &req) const {
  const std::string *cookies = req.header("cookie");
  if (!cookies) return std::nullopt;
  const std::string key = std::string(kCookieName) + "=";
  for (std::string_view rest = *cookies; !rest.empty();) {
    const size_t semi = rest.find(';');
    const std::string item = trimmed(rest.substr(0, semi));
    if (item.starts_with(key)) return item.substr(key.size());
    if (semi == std::string_view::npos) break;
    rest.remove_prefix(semi + 1);
  }
  return std::nullopt;
}

bool AccessControl::signed_in(const http::Request &req) const {
  const std::optional<std::string> s = session_of(req);
  if (!s) return false;
  std::lock_guard<std::mutex> g(mu_);
  const auto it = sessions_.find(*s);
  return it != sessions_.end() && std::chrono::steady_clock::now() - it->second < limits_.max_age;
}

void AccessControl::check_session(const http::Request &req) const {
  if (token_required() && !signed_in(req)) throw ApiError(status::kUnauthorized, "unauthorized", "Sign in with the console sign-in token.");
}

std::string AccessControl::new_session_locked() {
  if (!sessions_.empty() && sessions_.size() >= limits_.max_sessions)
    sessions_.erase(std::ranges::min_element(sessions_, {}, [](const auto &s) { return s.second; }));  // the oldest
  const std::string s = random_hex(kSessionBytes);
  sessions_.emplace(s, std::chrono::steady_clock::now());
  return cookie_for(s);
}

AccessControl::Held AccessControl::held() const {
  std::lock_guard<std::mutex> g(mu_);
  return {.sessions = sessions_.size(), .failing_addresses = failures_.clients()};
}

void AccessControl::expire_locked(std::chrono::steady_clock::time_point now) {
  std::erase_if(sessions_, [&](const auto &s) { return now - s.second >= limits_.max_age; });
  failures_.expire(now);
}

std::string AccessControl::sign_in(std::string_view token, const http::Request &req, const Peer &peer) {
  const auto now = std::chrono::steady_clock::now();
  const std::string client = server::backoff_client(peer.address, peer.loopback, req);
  // One critical section from the backoff check to the count: parallel tries from one address all see each other.
  std::lock_guard<std::mutex> g(mu_);
  expire_locked(now);
  if (const auto left = failures_.wait_left(client, now))
    throw ApiError(status::kTooManyRequests, "too_many_attempts",
                   "Too many wrong tokens from this address. Wait " + std::to_string(util::wait_seconds(*left)) + " s, then try again.");
  if (!token_required()) return cookie_for(random_hex(kSessionBytes));  // nothing to check later: nothing kept
  if (!token_matches(token)) {
    failures_.note_failure(client, now);
    throw ApiError(status::kUnauthorized, "unauthorized", "That is not the console sign-in token. Check it and try again.");
  }
  failures_.forget(client);
  return new_session_locked();
}

std::string AccessControl::sign_out(const http::Request &req) {
  if (const std::optional<std::string> s = session_of(req)) {
    std::lock_guard<std::mutex> g(mu_);
    sessions_.erase(*s);
  }
  return std::string(kCookieName) + "=; Path=/; Max-Age=0; HttpOnly; SameSite=Strict";
}

json::Value AccessControl::describe(const http::Request &req) const {
  const Decision d = decision();
  const AccessRecord r = store_.get<AccessRecord>();
  std::optional<std::string> reason;
  if (env_.token || env_.auth)
    reason = std::string(env_.token ? kTokenKey : kAuthKey) +
             " is exported in the shell the console was started from, and wins over config/console.env and this screen. Unset it and run "
             "scripts/console.sh restart to decide here.";
  const bool token = d.auth == "token";
  const auto source_name = [](Source s) {
    switch (s) {
      case Source::environment:
        return "environment";
      case Source::file:
        return "file";
      case Source::console:
        return "console";
      case Source::none:
        return "default";
    }
    return "default";
  };
  return jobj({{"bind", jstr(bind_.text())},
               {"loopback_only", jbool(bind_.loopback)},
               {"auth", jstr(token ? "token" : "off")},
               {"source", jstr(source_name(d.source))},
               {"can_change", jbool(!reason)},
               {"cannot_change_reason", jstr_or_null(reason)},
               {"signed_in", jbool(token && signed_in(req))},
               {"token_file", file_path_.empty() ? jnull() : jstr(tilde(file_path_))},
               {"changed_at_ms", d.source == Source::console ? jint_or_null(r.changed_at_ms) : jnull()}});
}

void AccessControl::write_file_decision(const std::optional<std::string> &token) {
  settings::EnvFile f = settings::EnvFile::read(file_path_);
  if (token) {
    f.set(std::string(kTokenKey), *token);
    f.set(std::string(kAuthKey), "");
  } else {
    f.set(std::string(kAuthKey), "off");  // the token line stays for later, unused, as the script reads the file
  }
  try {
    write_private_file(file_path_, f.text());
  } catch (const std::runtime_error &e) {
    throw ApiError(status::kInternal, "write_failed", std::string(e.what()) + ". Check that the console may write it.");
  }
  std::lock_guard<std::mutex> g(file_mu_);
  if (token) {
    file_ = {.token = token, .auth = std::nullopt};
    file_hash_ = hash_of(held_salt_, *token);
  } else {
    file_.auth = "off";
  }
}

void AccessControl::write_store_decision(const std::optional<std::string> &token) {
  AccessRecord r;
  r.changed_at_ms = unix_now_ms();
  r.auth = token ? "token" : "off";
  if (token) {
    r.salt = random_hex(kSaltBytes);
    r.sha256 = hash_of(r.salt, *token);
  }
  store_.put(r);
}

json::Value AccessControl::change(const json::Value &body, const http::Request &req, const Peer &peer, std::optional<std::string> &cookie) {
  if (env_.token || env_.auth) throw ApiError(status::kForbidden, "forbidden", string_at(describe(req), "cannot_change_reason").value_or(""));
  // With no token, only this machine may set one: nobody on the network can lock the operator out.
  if (!token_required() && !from_this_machine(req, peer))
    throw ApiError(status::kForbidden, "forbidden", "Only this machine can change access while no sign-in token is set. Open the console on the machine itself.");
  const std::optional<std::string> auth = string_at(body, "auth");
  std::optional<std::string> token;
  if (auth == "off") {
    if (!bind_.loopback && !bool_at(body, "confirm_open").value_or(false))
      throw ApiError(status::kConflict, "confirm_needed", "The console listens on the network. Confirm to open it.");
  } else if (auth == "token") {
    token = string_at(body, "token").value_or("");
    if (const std::optional<std::string> p = token_problem(*token)) throw ApiError(status::kBadRequest, "invalid", *p);
    // scripts/console.sh drops the quotes around a value but reads none inside it.
    if (!file_path_.empty() && token->find_first_of("'\"") != std::string::npos)
      throw ApiError(status::kBadRequest, "invalid", "A token kept in console.env cannot hold quote marks. Leave them out, or generate one.");
  } else {
    throw ApiError(status::kBadRequest, "invalid", "auth must be \"token\" (with a token) or \"off\".");
  }
  if (file_path_.empty()) write_store_decision(token);
  else write_file_decision(token);
  {
    std::lock_guard<std::mutex> g(mu_);
    sessions_.clear();  // a new token ends every other session and keeps the browser that set it
    if (token) cookie = new_session_locked();
  }
  http::Request with_session = req;
  if (cookie) {
    // The answer describes the browser with its new session: the cookie it sent named a session just ended.
    std::erase_if(with_session.headers, [](const http::Header &h) { return h.name == "cookie"; });
    with_session.headers.push_back({.name = "cookie", .value = cookie->substr(0, cookie->find(';'))});
  }
  return describe(with_session);
}

}  // namespace xenithium::launch::web
