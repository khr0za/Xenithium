// Changed by khr0za.
// Host-only gate for the web console (tools/launch/web): the router, the access rules (loopback, token, the write
// header, Host, the backoff), the embedded app with its ETags, the engine proxy's allow-list and header handling, the
// engine event relay, and the server's state machine with a start script that runs a stub engine. The stub engine is
// this binary again (--stub-engine PORT): a few of the engine's endpoints, no model.
#include <arpa/inet.h>
#include <netinet/in.h>
#include <poll.h>
#include <signal.h>
#include <sys/prctl.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iterator>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#include "api_error.hpp"
#include "assets.hpp"
#include "clock.hpp"
#include "console.hpp"
#include "engine_relay.hpp"
#include "events.hpp"
#include "http_server.hpp"
#include "json_out.hpp"
#include "machine.hpp"
#include "proc.hpp"
#include "proxy.hpp"
#include "request_lines.hpp"
#include "router.hpp"
#include "secrets.hpp"
#include "socket_probe.hpp"
#include "sse.hpp"
#include "store.hpp"
#include "upstream.hpp"

using namespace xenithium;
using namespace xenithium::launch;
using namespace xenithium::launch::web;
namespace fs = std::filesystem;

namespace {

int g_failures = 0;
void expect(bool ok, const std::string &what) {
  std::printf("[%s] %s\n", ok ? "PASS" : "FAIL", what.c_str());
  std::fflush(stdout);
  if (!ok) ++g_failures;
}

// The admin token the console sends to the engine in these tests (the environment's wins over console.json).
constexpr const char *kAdminToken = "test-admin-token-0123456789";
constexpr std::chrono::milliseconds kPoll{50};

bool wait_for(const std::function<bool()> &done, std::chrono::seconds limit) {
  const auto end = std::chrono::steady_clock::now() + limit;
  while (std::chrono::steady_clock::now() < end) {
    if (done()) return true;
    std::this_thread::sleep_for(kPoll);
  }
  return done();
}

fs::path scratch_dir(const std::string &name) {
  const fs::path p = fs::temp_directory_path() / ("xenithium-test-console-" + std::to_string(getpid())) / name;
  fs::create_directories(p);
  return p;
}

void write_file(const fs::path &p, const std::string &text) {
  fs::create_directories(p.parent_path());
  std::ofstream(p) << text;
}

int free_port() {
  const int fd = socket(AF_INET, SOCK_STREAM, 0);
  sockaddr_in a{};
  a.sin_family = AF_INET;
  a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
  bind(fd, reinterpret_cast<sockaddr *>(&a), sizeof a);
  socklen_t n = sizeof a;
  getsockname(fd, reinterpret_cast<sockaddr *>(&a), &n);
  close(fd);
  return ntohs(a.sin_port);
}

// ---- an HTTP client for the tests

struct Reply {
  int status = 0;
  std::string body{};
  std::vector<std::pair<std::string, std::string>> headers{};
  [[nodiscard]] std::optional<std::string> header(std::string_view name) const {
    for (const auto &[k, v] : headers)
      if (k.size() == name.size() && std::equal(k.begin(), k.end(), name.begin(), [](char a, char b) { return std::tolower(a) == std::tolower(b); })) return v;
    return std::nullopt;
  }
  [[nodiscard]] json::Value json() const {
    json::Value v;
    return json::parse(body, v) ? v : json::Value{};
  }
  [[nodiscard]] std::string error_code() const {
    const json::Value v = json();
    const json::Value *e = v.is_object() ? v.get_object("error") : nullptr;
    return e ? string_at(*e, "code").value_or("") : "";
  }
};

Reply fetch(int port, std::string method, std::string target, std::vector<std::pair<std::string, std::string>> headers = {}, std::string body = {}) {
  if (method != "GET" && method != "HEAD") headers.emplace_back("X-Xenithium-Console", "1");
  UpstreamCall call;
  Reply r;
  if (!call.open("127.0.0.1", port, {.method = method, .target = target, .headers = headers, .body = body}, std::chrono::seconds(2))) return r;
  if (!call.read_head(std::chrono::seconds(10))) return r;
  r.status = call.status();
  r.headers = call.headers();
  call.read_all(r.body, std::chrono::seconds(10));
  return r;
}

// Raw bytes both ways, for what the client above cannot send (another Host, HEAD).
std::string raw_exchange(int port, const std::string &request) {
  const int fd = socket(AF_INET, SOCK_STREAM, 0);
  sockaddr_in a{};
  a.sin_family = AF_INET;
  a.sin_port = htons(static_cast<uint16_t>(port));
  a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
  std::string out;
  if (connect(fd, reinterpret_cast<sockaddr *>(&a), sizeof a) == 0 && send(fd, request.data(), request.size(), MSG_NOSIGNAL) > 0) {
    timeval tv{.tv_sec = 5, .tv_usec = 0};
    setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof tv);
    char buf[4096];
    for (ssize_t n; (n = recv(fd, buf, sizeof buf, 0)) > 0;) out.append(buf, static_cast<size_t>(n));
  }
  close(fd);
  return out;
}

// Reads a stream until `want` appears in it (or the limit passes); what came.
std::string read_stream_until(int port, const std::string &target, const std::string &want, std::chrono::seconds limit) {
  UpstreamCall call;
  std::string got;
  if (!call.open("127.0.0.1", port, {.method = "GET", .target = target, .headers = {}, .body = {}}, std::chrono::seconds(2))) return got;
  if (!call.read_head(std::chrono::seconds(5))) return got;
  const auto end = std::chrono::steady_clock::now() + limit;
  while (std::chrono::steady_clock::now() < end && got.find(want) == std::string::npos)
    if (const UpstreamCall::Read r = call.read_body(got, std::chrono::milliseconds(200)); r == UpstreamCall::Read::end || r == UpstreamCall::Read::failed) break;
  return got;
}

// ---- the stub engine: status, drain, the model list, the event stream, and a chat reply that echoes what it was sent

std::string echo_of(const http::Request &req) {
  json::Value headers = json::Value::object();
  for (const http::Header &h : req.headers) {
    std::string name = h.name;
    for (char &c : name) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    headers.set(name, jstr(h.value));
  }
  return json::dump(jobj({{"method", jstr(req.method)}, {"target", jstr(req.target)}, {"headers", headers}, {"body", jstr(req.body)}}));
}

void stub_events(Response &res, const std::atomic<bool> &stopping, bool end_after_state) {
  if (!res.begin_stream(status::kOk, "text/event-stream")) return;
  if (!res.write(sse_frame("state", R"({"state":"serving","since_ms":1})"))) return;
  while (!end_after_state && !stopping && !res.peer_closed()) {
    const int64_t now = unix_now_ms();
    const std::string tick = json::dump(jobj({{"t_ms", jint(now)},
                                              {"gen_tok_s", jnum(42)},
                                              {"queue", jobj({{"running", jint(1)}, {"waiting", jint(0)}})},
                                              {"loop_s", jobj({{"prefill", jnum(0.01)}, {"restore", jnum(0)}, {"decode", jnum(0.08)}, {"idle", jnum(0.01)}})}}));
    if (!res.write(sse_frame("tick", tick))) return;
    std::this_thread::sleep_for(std::chrono::milliseconds(100));
  }
  res.end();
}

void stub_chat(const http::Request &req, Response &res) {
  if (!res.begin_stream(status::kOk, "text/event-stream", {{"X-Xenithium-Request-Id", "req-stub-1"}, {"Set-Cookie", "engine=1"}})) return;
  res.write("data: " + echo_of(req) + "\n\n");
  for (int i = 0; i < 3; ++i) {
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
    res.write("data: {\"choices\":[{\"delta\":{\"content\":\"word" + std::to_string(i) + "\"}}]}\n\n");
  }
  res.write("data: [DONE]\n\n");
  res.end();
}

struct StubEngine {
  std::atomic<bool> stopping{false};
  std::atomic<bool> short_streams{false};  // each event stream ends after its first event
  std::atomic<int> requests{0};
  std::atomic<int> streams{0};
  std::mutex mu;
  std::vector<std::string> targets;

  void handle(const http::Request &req, const Peer &, Response &res) {
    ++requests;
    {
      std::lock_guard<std::mutex> g(mu);
      targets.push_back(req.method + " " + req.target);
    }
    if (req.path == "/xenithium/v1/status")
      res.send(status::kOk, "application/json", R"({"state":"serving","started_at_ms":1700000000000,"queue":{"running":0,"waiting":0}})");
    else if (req.path == "/v1/models")
      res.send(status::kOk, "application/json", R"({"object":"list","data":[{"id":"stub","weights_id":"w-stub"}]})");
    else if (req.path == "/xenithium/v1/drain")
      res.send(status::kAccepted, "application/json", "{}");
    else if (req.path == "/xenithium/v1/events") {
      ++streams;
      stub_events(res, stopping, short_streams);
    } else if (req.path == "/v1/chat/completions")
      stub_chat(req, res);
    else if (req.path == "/echo")
      res.send(status::kOk, "application/json", echo_of(req));
    else
      res.send(status::kNotFound, "application/json", R"({"error":{"message":"no such endpoint"}})");
  }
  [[nodiscard]] bool saw(std::string_view prefix) {
    std::lock_guard<std::mutex> g(mu);
    return std::ranges::any_of(targets, [prefix](const std::string &t) { return t.starts_with(prefix); });
  }
};

volatile sig_atomic_t g_stub_stop = 0;

// --stub-engine PORT: the engine a fake start script runs; serves until SIGTERM. It names itself as the server does
// (/proc/PID/comm "xenithium-serve"), so the launchers' search for a running server finds it.
int run_stub_engine(int port) {
  prctl(PR_SET_NAME, "xenithium-serve");
  struct sigaction sa {};
  sa.sa_handler = [](int) { g_stub_stop = 1; };
  sigaction(SIGTERM, &sa, nullptr);
  sigaction(SIGINT, &sa, nullptr);
  StubEngine stub;
  HttpServer http([&stub](const http::Request &q, const Peer &p, Response &r) { stub.handle(q, p, r); });
  http.start("127.0.0.1", port);
  std::printf("server: stub engine on 127.0.0.1:%d\n", http.port());
  std::fflush(stdout);
  while (!g_stub_stop) std::this_thread::sleep_for(kPoll);
  stub.stopping = true;
  http.stop();
  return 0;
}

// ---- the tests

void test_router() {
  Router router;
  router.add("GET", "/api/settings/{model_id}", [](Call &c) { reply_json(c.res, status::kOk, jobj({{"id", jstr(c.param("model_id"))}})); });
  router.add("GET", "/files/{path...}", [](Call &c) { reply_json(c.res, status::kOk, jobj({{"path", jstr(c.param("path"))}})); });
  router.add("GET", "/q", [](Call &c) { reply_json(c.res, status::kOk, jobj({{"q", jstr_or_null(c.query("q"))}})); });
  router.add("POST", "/fail", [](Call &) { throw ApiError(status::kConflict, "busy", "Busy now. Wait.", std::string("a detail")); });
  router.add("POST", "/body", [](Call &c) { reply_json(c.res, status::kOk, c.body()); });
  HttpServer http([&router](const http::Request &req, const Peer &peer, Response &res) {
    try {
      if (!router.dispatch(req, peer, res)) throw ApiError(status::kNotFound, "not_found", req.path + " is not an endpoint.");
    } catch (const ApiError &e) {
      if (!res.started()) reply_error(res, e);
    }
  });
  http.start("127.0.0.1", 0);
  const int port = http.port();

  expect(string_at(fetch(port, "GET", "/api/settings/qwen38-w4a16").json(), "id") == "qwen38-w4a16", "router: {model_id} is the segment");
  expect(string_at(fetch(port, "GET", "/api/settings/a%20b").json(), "id") == "a b", "router: a parameter is percent-decoded");
  expect(string_at(fetch(port, "GET", "/files/a/b/c.txt").json(), "path") == "a/b/c.txt", "router: {path...} takes the rest");
  expect(string_at(fetch(port, "GET", "/q?q=a+b%21").json(), "q") == "a b!", "router: a query value decodes + and %XX");
  const Reply missing = fetch(port, "GET", "/nope");
  expect(missing.status == status::kNotFound && missing.error_code() == "not_found", "router: no route -> 404 not_found");
  const Reply other = fetch(port, "GET", "/fail");
  expect(other.status == status::kMethodNotAllowed && other.header("Allow") == "POST" && other.error_code() == "method_not_allowed",
         "router: a path with routes for other methods -> 405 naming them");
  const Reply fail = fetch(port, "POST", "/fail");
  const json::Value fail_body = fail.json();
  const json::Value *err = fail_body.get_object("error");
  expect(fail.status == status::kConflict && err && string_at(*err, "code") == "busy" && string_at(*err, "message") == "Busy now. Wait." &&
             string_at(*err, "details") == "a detail",
         "router: an ApiError -> {\"error\":{\"code\",\"message\",\"details\"}} with its status");
  expect(fetch(port, "POST", "/body", {{"Content-Type", "application/json"}}, "[1,2]").status == status::kBadRequest, "router: a body that is not a JSON object -> 400");
  expect(fetch(port, "POST", "/body", {}, R"({"a":1})").body == R"({"a":1})", "router: a JSON object body reaches the route");
  const std::string head = raw_exchange(port, "HEAD /api/settings/x HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n");
  expect(head.starts_with("HTTP/1.1 200") && head.ends_with("\r\n\r\n"), "router: HEAD runs the GET route and sends the head only");
  const std::string two = raw_exchange(port, "GET /q?q=1 HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\nGET /q?q=2 HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n");
  expect(two.find("\"q\":\"1\"") != std::string::npos && two.find("\"q\":\"2\"") != std::string::npos, "http: keep-alive answers two requests on one connection");
  http.stop();

  expect(percent_decode("a%2Fb+c") == "a/b+c" && percent_decode("a+b", true) == "a b" && percent_decode("%zz") == "%zz", "percent_decode: + only in queries; a bad escape stays");
  expect(query_value("a=1&b=two&c", "b") == "two" && !query_value("a=1", "b") && query_value("c&a=1", "c") == "", "query_value: by name; a bare name is empty");
}

http::Request request(std::string method, std::string path, std::vector<http::Header> headers = {}) {
  http::Request r;
  r.method = std::move(method);
  r.target = path;
  r.path = std::move(path);
  r.headers = std::move(headers);
  return r;
}

// The request a browser signs in with (POST /api/session), direct: no proxy relayed it.
http::Request session_post() { return request("POST", "/api/session"); }

template <class F>
std::optional<ApiError> error_of(F &&f) {
  try {
    f();
  } catch (const ApiError &e) {
    return e;
  }
  return std::nullopt;
}

void test_access() {
  const fs::path dir = scratch_dir("access");
  std::string err;
  const Bind local = *parse_bind("127.0.0.1:8800", err);
  const Bind wide = *parse_bind("0.0.0.0:8800", err);
  expect(local.loopback && !wide.loopback && parse_bind("[::1]:9000", err)->loopback && !parse_bind("127.0.0.1:99999", err),
         "bind: loopback told apart; a port past 65535 refused");
  {
    ConsoleStore store((dir / "a.json").string());
    AccessControl open(local, {}, store);
    expect(!open.refusal() && !open.token_required(), "access: on loopback with nothing decided it starts without a token");
    AccessControl network(wide, {}, store);
    expect(network.refusal() && network.refusal()->find("XEN_CONSOLE_TOKEN") != std::string::npos, "access: beyond loopback with nothing decided it refuses to start, naming the fix");
    AccessControl decided(wide, {.token = std::nullopt, .auth = "off", .hosts = {}}, store);
    expect(!decided.refusal(), "access: XEN_CONSOLE_AUTH=off decides it");
    AccessControl wrong(local, {.token = std::nullopt, .auth = "no", .hosts = {}}, store);
    expect(wrong.refusal().has_value(), "access: XEN_CONSOLE_AUTH takes only off");
    AccessControl weak(local, {.token = "short", .auth = std::nullopt, .hosts = {}}, store);
    expect(weak.refusal().has_value(), "access: a weak XEN_CONSOLE_TOKEN is refused at start");
  }
  expect(token_problem("abc").has_value() && token_problem("aaaaaaaaaaaaaaaaaaaa").has_value() && token_problem(" abcdefghijklmnopq").has_value() &&
             !token_problem("Tr0ub4dor&3-horse-battery"),
         "token rules: 16+ characters, 6+ different ones, no edge spaces");

  ConsoleStore store((dir / "console.json").string());
  AccessControl ac(local, {.token = std::nullopt, .auth = std::nullopt, .hosts = {"box.lan"}}, store);
  // Header names as the parser gives them: lower case.
  const auto host = [&ac](const std::string &h) { return !error_of([&] { ac.check_host(request("GET", "/", {{.name = "host", .value = h}})); }); };
  const std::optional<ApiError> evil = error_of([&] { ac.check_host(request("GET", "/", {{.name = "host", .value = "evil.example:8800"}})); });
  expect(evil && evil->http_status() == status::kMisdirected, "access: an unknown Host -> 421 (DNS rebinding)");
  expect(host("127.0.0.1:8800") && host("localhost:8800") && host("box.lan:8800") && !host(""), "access: the bound address, localhost and XEN_CONSOLE_HOSTS pass");
  const std::optional<ApiError> csrf = error_of([&] { ac.check_write_header(request("POST", "/api/server/stop")); });
  expect(csrf && csrf->http_status() == status::kForbidden, "access: a POST without X-Xenithium-Console: 1 -> 403");
  expect(!error_of([&] { ac.check_write_header(request("POST", "/x", {{.name = "x-xenithium-console", .value = "1"}})); }) &&
             !error_of([&] { ac.check_write_header(request("GET", "/x")); }),
         "access: with the header, or a GET, it passes");

  const Peer here{.address = "127.0.0.1", .loopback = true};
  const Peer far{.address = "192.0.2.7", .loopback = false};
  std::optional<std::string> cookie;
  const std::optional<ApiError> remote = error_of([&] { (void)ac.change(jobj({{"auth", jstr("token")}, {"token", jstr("a-long-enough-token-1")}}), request("PUT", "/api/access"), far, cookie); });
  expect(remote && remote->http_status() == status::kForbidden, "access: while no token is set, only this machine may set one");
  const std::string token = "correct-horse-battery-9";
  const json::Value after = ac.change(jobj({{"auth", jstr("token")}, {"token", jstr(token)}}), request("PUT", "/api/access"), here, cookie);
  expect(cookie && cookie->find("HttpOnly") != std::string::npos && cookie->find("SameSite=Strict") != std::string::npos && ac.token_required() &&
             bool_at(after, "signed_in") == true,
         "access: setting a token keeps its browser signed in with an HttpOnly SameSite=Strict cookie");
  struct stat st {};
  std::ifstream f(store.path());
  const std::string text((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
  expect(stat(store.path().c_str(), &st) == 0 && (st.st_mode & 0777) == 0600 && text.find(token) == std::string::npos && text.find("sha256") != std::string::npos,
         "access: console.json is 0600 and holds a salted hash, not the token");
  const std::string session = cookie->substr(0, cookie->find(';'));
  const auto unauthorized = error_of([&] { ac.check_session(request("GET", "/api/server")); });
  expect(unauthorized && unauthorized->http_status() == status::kUnauthorized, "access: with a token, no session -> 401");
  expect(!error_of([&] { ac.check_session(request("GET", "/api/server", {{.name = "cookie", .value = "a=b; " + session}})); }), "access: the session cookie passes");

  for (int i = 0; i < AccessControl::kFreeAttempts; ++i) {
    const auto e = error_of([&] { (void)ac.sign_in("wrong-token-wrong-token", session_post(), far); });
    if (!e || e->http_status() != status::kUnauthorized) expect(false, "access: a wrong token -> 401");
  }
  const auto blocked = error_of([&] { (void)ac.sign_in(token, session_post(), far); });
  expect(blocked && blocked->http_status() == status::kTooManyRequests && blocked->code() == "too_many_attempts",
         "access: after 5 wrong tokens the next try waits, even with the right one");
  expect(!error_of([&] { (void)ac.sign_in(token, session_post(), here); }), "access: the backoff is per address");
  std::this_thread::sleep_for(std::chrono::milliseconds(1100));
  expect(!error_of([&] { (void)ac.sign_in(token, session_post(), far); }), "access: after the wait the right token signs in");
  const http::Request relayed = request("POST", "/api/session", {{.name = "x-forwarded-for", .value = "192.0.2.7"}});
  for (int i = 0; i < AccessControl::kFreeAttempts; ++i) (void)error_of([&] { (void)ac.sign_in("wrong-token-wrong-token", relayed, here); });
  const auto relayed_waits = error_of([&] { (void)ac.sign_in(token, relayed, here); });
  expect(relayed_waits && relayed_waits->http_status() == status::kTooManyRequests && !error_of([&] { (void)ac.sign_in(token, session_post(), here); }),
         "access: wrong tokens a proxy on this machine relayed make its clients wait, not this machine's direct callers");

  AccessControl env(local, {.token = "an-environment-token-42", .auth = std::nullopt, .hosts = {}}, store);
  const json::Value described = env.describe(request("GET", "/api/access"));
  expect(string_at(described, "source") == "environment" && bool_at(described, "can_change") == false, "access: XEN_CONSOLE_TOKEN wins over console.json and cannot be changed here");
  expect(!error_of([&] { (void)env.sign_in("an-environment-token-42", session_post(), here); }) && error_of([&] { (void)env.sign_in(token, session_post(), here); }),
         "access: the environment's token signs in, the saved one no more");
}

// Sign-ins the console holds (SessionLimits): with no token required a sign-in keeps nothing; past max_sessions the
// oldest ends; a session ends max_age after its sign-in; wrong tokens are remembered for failure_memory, for at most
// max_failing_addresses addresses.
void test_access_sessions() {
  const fs::path dir = scratch_dir("sessions");
  std::string err;
  const Bind local = *parse_bind("127.0.0.1:8800", err);
  const Peer here{.address = "127.0.0.1", .loopback = true};
  const std::string token = "k3Vq9TzL0pXw7HbN2sRf6YdJ1mCe5UaG8iOt4nBy0Q";
  const auto with_cookie = [](const std::string &set_cookie) { return request("GET", "/api/access", {{.name = "cookie", .value = set_cookie.substr(0, set_cookie.find(';'))}}); };
  {
    ConsoleStore store((dir / "open.json").string());
    AccessControl open(local, {}, store);
    for (int i = 0; i < 300; ++i) (void)open.sign_in("", session_post(), here);
    expect(open.held().sessions == 0, "access sessions: with no token required a sign-in keeps nothing (" + std::to_string(open.held().sessions) + " held)");
  }
  {
    ConsoleStore store((dir / "cap.json").string());
    AccessControl ac(local, {.token = token}, store, {}, {.max_sessions = 4});
    const std::string first = ac.sign_in(token, session_post(), here);
    for (int i = 0; i < 9; ++i) (void)ac.sign_in(token, session_post(), here);
    const std::string last = ac.sign_in(token, session_post(), here);
    expect(ac.held().sessions == 4 && !ac.signed_in(with_cookie(first)) && ac.signed_in(with_cookie(last)),
           "access sessions: past max_sessions the oldest sign-in ends (" + std::to_string(ac.held().sessions) + " held)");
  }
  {
    ConsoleStore store((dir / "age.json").string());
    AccessControl ac(local, {.token = token}, store, {}, {.max_age = std::chrono::seconds(1), .failure_memory = std::chrono::seconds(1)});
    const std::string cookie = ac.sign_in(token, session_post(), here);
    const bool fresh = ac.signed_in(with_cookie(cookie));
    for (int i = 0; i < 3; ++i) (void)error_of([&] { (void)ac.sign_in("wrong-token-wrong-token", session_post(), here); });
    const size_t failing = ac.held().failing_addresses;
    std::this_thread::sleep_for(std::chrono::milliseconds(1100));
    const bool aged = ac.signed_in(with_cookie(cookie));
    (void)ac.sign_in(token, session_post(), {.address = "192.0.2.9", .loopback = false});
    expect(fresh && failing == 1 && !aged && ac.held().sessions == 1 && ac.held().failing_addresses == 0,
           "access sessions: a session ends max_age after its sign-in; wrong tokens are forgotten after failure_memory");
  }
  {
    ConsoleStore store((dir / "many.json").string());
    AccessControl ac(local, {.token = token}, store, {}, {.max_failing_addresses = 8});
    for (int i = 0; i < 40; ++i) (void)error_of([&] { (void)ac.sign_in("wrong-token-wrong-token", session_post(), {.address = "192.0.2." + std::to_string(i), .loopback = false}); });
    expect(ac.held().failing_addresses == 8, "access sessions: wrong tokens from many addresses keep at most max_failing_addresses (" +
                                                  std::to_string(ac.held().failing_addresses) + ")");
  }
}

std::string read_text_file(const fs::path &p) {
  std::ifstream f(p);
  return {std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>()};
}

// The console's file writers make a temporary of their own for each write: a symlink planted at <file>.tmp is not
// followed, two writers of one file never share a temporary, none is left behind; private files are 0600.
void test_file_writes() {
  const fs::path dir = scratch_dir("writes");
  write_file(dir / "victim", "keep\n");
  for (const bool private_file : {false, true}) {
    const fs::path target = dir / (private_file ? "secret.json" : "plain.env");
    fs::create_symlink(dir / "victim", fs::path(target.string() + ".tmp"));
    std::string err;
    if (private_file) write_private_file(target.string(), "new\n");
    else (void)write_text_atomic(target.string(), "new\n", &err);
    expect(read_text_file(dir / "victim") == "keep\n" && !fs::is_symlink(target) && read_text_file(target) == "new\n",
           std::string("files: a symlink at <file>.tmp is not followed (") + (private_file ? "write_private_file" : "write_text_atomic") + ")");
  }
  const fs::perms secret_perms = fs::status(dir / "secret.json").permissions() & fs::perms::all;
  expect(secret_perms == (fs::perms::owner_read | fs::perms::owner_write), "files: a private file is 0600");

  constexpr int kWrites = 300;
  constexpr size_t kFileBytes = 4096;
  const fs::path shared = dir / "shared.env";
  std::atomic<int> failed{0};
  const auto writer = [&](char fill) {
    const std::string text(kFileBytes, fill);
    for (int i = 0; i < kWrites; ++i) {
      std::string err;
      if (!write_text_atomic(shared.string(), text, &err)) ++failed;
    }
  };
  std::thread a(writer, 'a'), b(writer, 'b');
  a.join();
  b.join();
  const std::string last = read_text_file(shared);
  const bool whole = last.size() == kFileBytes && (last == std::string(kFileBytes, 'a') || last == std::string(kFileBytes, 'b'));
  const auto leftovers = std::ranges::count_if(fs::directory_iterator(dir), [](const fs::directory_entry &e) {
    const std::string name = e.path().filename().string();
    return name.starts_with("shared.env") && name != "shared.env";
  });
  expect(failed == 0 && whole && leftovers == 0, "files: two writers of one file: every write lands whole, no temporary left (" +
                                                     std::to_string(failed.load()) + " failed, " + std::to_string(leftovers) + " left)");
}

// A reverse proxy on this machine relays every client from loopback. A relayed request is not "this machine": it may
// not set the first sign-in token. While nobody decided about a token it is refused outright (403 naming the fix);
// a decided console (a token, or sign-in turned off on purpose) takes it like any other.
void test_access_relayed() {
  const fs::path dir = scratch_dir("access-relayed");
  std::string err;
  const Bind local = *parse_bind("127.0.0.1:8800", err);
  const Peer here{.address = "127.0.0.1", .loopback = true};
  const Peer far{.address = "192.0.2.7", .loopback = false};
  const http::Request direct = request("PUT", "/api/access");
  const http::Request relayed = request("PUT", "/api/access", {{.name = "x-forwarded-for", .value = "192.0.2.7"}});
  expect(AccessControl::from_this_machine(direct, here) && !AccessControl::from_this_machine(relayed, here) && !AccessControl::from_this_machine(direct, far),
         "access relayed: this machine = a loopback peer whose request no proxy relayed");

  ConsoleStore store((dir / "console.json").string());
  AccessControl undecided(local, {}, store);
  const std::optional<ApiError> refused = error_of([&] { undecided.check_relayed(request("GET", "/", {{.name = "via", .value = "1.1 nginx"}})); });
  expect(refused && refused->http_status() == status::kForbidden && refused->code() == "relayed" && std::string(refused->what()).find("XEN_CONSOLE_TOKEN") != std::string::npos,
         "access relayed: no token decided, a relayed request gets 403 naming XEN_CONSOLE_TOKEN");
  expect(!error_of([&] { undecided.check_relayed(direct); }), "access relayed: a direct request from this machine passes");
  std::optional<std::string> cookie;
  const std::optional<ApiError> first = error_of([&] { (void)undecided.change(jobj({{"auth", jstr("token")}, {"token", jstr("a-long-enough-token-1")}}), relayed, here, cookie); });
  expect(first && first->http_status() == status::kForbidden && !undecided.token_required(), "access relayed: a relayed request cannot set the first token");

  AccessControl open(local, {.token = std::nullopt, .auth = "off", .hosts = {}}, store);
  AccessControl with_token(local, {.token = "an-environment-token-42", .auth = std::nullopt, .hosts = {}}, store);
  expect(!error_of([&] { open.check_relayed(relayed); }) && !error_of([&] { with_token.check_relayed(relayed); }),
         "access relayed: a console with sign-in decided (off on purpose, or a token) takes relayed requests");
}

// console.env (--console-env): the sign-in lines are read from the file, a change on the screen goes back into it with
// every other line kept, and only a value exported in the environment locks the screen.
void test_access_file() {
  const fs::path dir = scratch_dir("access-file");
  std::string err;
  const Bind local = *parse_bind("127.0.0.1:8800", err);
  const Bind wide = *parse_bind("0.0.0.0:8800", err);
  const Peer here{.address = "127.0.0.1", .loopback = true};
  const std::string first = "the-file-token-0123456";
  const fs::path file = dir / "config/console.env";
  write_file(file, "# where it listens\nXEN_CONSOLE_ADDR=0.0.0.0:8800\n# sign-in\nXEN_CONSOLE_TOKEN=" + first + "\nXEN_CONSOLE_AUTH=\n");

  ConsoleStore store((dir / "console.json").string());
  AccessControl ac(wide, {}, store, file.string());
  const json::Value d = ac.describe(request("GET", "/api/access"));
  expect(!ac.refusal() && ac.token_required() && string_at(d, "source") == "file" && bool_at(d, "can_change") == true &&
             string_at(d, "token_file").value_or("").ends_with("config/console.env"),
         "access file: the file's token decides, on the network too, and the screen may change it");
  expect(!error_of([&] { (void)ac.sign_in(first, session_post(), here); }), "access file: the file's token signs in");

  std::optional<std::string> cookie;
  const std::string second = "a-new-token-from-screen-7";
  // As a browser sends it: the cookie of the session it signed in with, which the change ends.
  const http::Request signed_in_put = request("PUT", "/api/access", {{.name = "cookie", .value = "xen_console_session=an-old-session"}});
  const json::Value after = ac.change(jobj({{"auth", jstr("token")}, {"token", jstr(second)}}), signed_in_put, here, cookie);
  const std::string text = read_text_file(file);
  struct stat st {};
  expect(cookie && bool_at(after, "signed_in") == true && text.find("XEN_CONSOLE_TOKEN=" + second + "\n") != std::string::npos &&
             text.find(first) == std::string::npos && text.find("# where it listens\nXEN_CONSOLE_ADDR=0.0.0.0:8800\n") == 0 &&
             stat(file.c_str(), &st) == 0 && (st.st_mode & 0777) == 0600,
         "access file: a new token is written over the old line, the other lines kept, the file 0600");
  expect(!error_of([&] { (void)ac.sign_in(second, session_post(), here); }) && error_of([&] { (void)ac.sign_in(first, session_post(), here); }) &&
             SignInLines::read(file.string()).token == second && read_text_file(store.path()).find("sha256") == std::string::npos,
         "access file: the new token signs in, the old one no more, and nothing went to console.json");
  const std::optional<ApiError> quoted = error_of([&] {
    (void)ac.change(jobj({{"auth", jstr("token")}, {"token", jstr("it's-a-quoted-token-1")}}), request("PUT", "/api/access"), here, cookie);
  });
  expect(quoted && quoted->http_status() == status::kBadRequest && SignInLines::read(file.string()).token == second,
         "access file: a token with a quote mark is refused, the file left as it was");

  (void)ac.change(jobj({{"auth", jstr("off")}, {"confirm_open", jbool(true)}}), request("PUT", "/api/access"), here, cookie);
  const SignInLines off = SignInLines::read(file.string());
  expect(!ac.token_required() && off.auth == "off" && off.token == second, "access file: sign-in turned off writes XEN_CONSOLE_AUTH=off and keeps the token");
  AccessControl reread(wide, {}, store, file.string());
  expect(!reread.refusal() && !reread.token_required(), "access file: the next start reads it off");

  AccessControl env(local, {.token = "an-environment-token-42", .auth = std::nullopt, .hosts = {}}, store, file.string());
  const json::Value locked = env.describe(request("GET", "/api/access"));
  expect(string_at(locked, "source") == "environment" && bool_at(locked, "can_change") == false &&
             string_at(locked, "cannot_change_reason").value_or("").find("exported in the shell") != std::string::npos,
         "access file: a token exported in the environment wins over the file and locks the screen, saying why");

  write_file(dir / "weak.env", "XEN_CONSOLE_TOKEN=short\n");
  AccessControl weak(local, {}, store, (dir / "weak.env").string());
  expect(weak.refusal() && weak.refusal()->find("weak.env") != std::string::npos, "access file: a weak token in the file is refused at start, naming the file");
  write_file(dir / "bad-auth.env", "XEN_CONSOLE_AUTH=no\n");
  AccessControl bad(local, {}, store, (dir / "bad-auth.env").string());
  expect(bad.refusal() && bad.refusal()->find("XEN_CONSOLE_AUTH=no") != std::string::npos, "access file: XEN_CONSOLE_AUTH takes only off there too");
}

// config/console.example.env is what scripts/console.sh's first start copies into config/console.env, writing a new
// random token into XEN_CONSOLE_TOKEN. Neither the shipped lines nor the made file may start a console that anyone on
// the network can use without that token.
void test_shipped_console_env() {
  const fs::path dir = scratch_dir("shipped-env");
  const std::string shipped = read_text_file(fs::path(XEN_SOURCE_DIR) / "config/console.example.env");
  constexpr std::string_view kAddrKey = "XEN_CONSOLE_ADDR=", kTokenKey = "XEN_CONSOLE_TOKEN=";
  std::string addr, made;
  bool token_line = false;
  for (size_t at = 0; at < shipped.size();) {
    const size_t eol = std::min(shipped.find('\n', at), shipped.size());
    std::string line = shipped.substr(at, eol - at);
    if (line.starts_with(kAddrKey)) addr = line.substr(kAddrKey.size());
    if (line.starts_with(kTokenKey)) line = std::string(kTokenKey) + "a-made-token-0123456789", token_line = true;  // as make_config does
    made += line + "\n";
    at = eol + 1;
  }
  std::string err;
  const std::optional<Bind> bind = parse_bind(addr, err);
  expect(bind && token_line, "shipped console.env: an address the console takes (" + addr + ") and a token line for the first start");
  if (!bind) return;
  write_file(dir / "shipped.env", shipped);
  write_file(dir / "made.env", made);
  ConsoleStore store((dir / "console.json").string());
  AccessControl as_shipped(*bind, {}, store, (dir / "shipped.env").string());
  expect(bind->loopback || as_shipped.refusal().has_value() || as_shipped.token_required(),
         "shipped console.env: its lines alone never open the console beyond this machine without a token");
  AccessControl first_start(*bind, {}, store, (dir / "made.env").string());
  expect(!first_start.refusal() && first_start.token_required(), "shipped console.env: the file the first start makes requires its token");
}

void test_assets_and_machine() {
  bool index = false, notices = false, etags = true;
  for (const Asset &a : assets()) {
    index |= a.path == "/index.html";
    notices |= a.path == "/THIRD-PARTY-NOTICES.txt";
    etags &= a.etag.size() == 34 && a.etag.front() == '"' && a.etag.back() == '"';
  }
  expect(index && etags, "embed: index.html is in, every file with a quoted SHA-256 ETag");
  expect(assets_are_placeholder() || notices, "embed: the app carries THIRD-PARTY-NOTICES.txt (the placeholder has no third-party code)");
  expect(find_asset("/") == find_asset("/index.html") && !find_asset("/serve"), "embed: / is index.html; routes live after the # and are not files");

  const EngineVersion tagged = engine_version_of("v0.9.0-5-g9e542a1-dirty");
  const EngineVersion bare = engine_version_of("9e542a1");
  expect(tagged.version == "0.9.0" && tagged.commit == "9e542a1" && bare.version == "9e542a1" && bare.commit == "9e542a1", "machine: the version and commit from git describe");
  const json::Value m = machine_info("v1.0.0", scratch_dir("drm").string());
  const json::Value *cards = m.get_array("cards");
  expect(cards && cards->arr.empty() && string_at(*m.get_object("engine"), "version") == "1.0.0" && int_at(m, "ram_gib").value_or(0) > 0,
         "machine: no cards in an empty sysfs tree; RAM and version reported");
}

void test_hub_and_history() {
  EventHub hub;
  const std::shared_ptr<Subscriber> s = hub.subscribe();
  hub.publish("activity", R"({"text":"x"})");
  const std::vector<std::string> frames = s->take(std::chrono::milliseconds(100));
  expect(frames.size() == 1 && frames[0] == "event: activity\ndata: {\"text\":\"x\"}\n\n", "events: publish reaches a subscriber as one SSE frame");
  std::string heard;
  {
    const EventHub::Subscription sub = hub.on_engine_event([&heard](std::string_view name, std::string_view) { heard = name; });
    hub.publish_engine("tick", "{}");
  }
  hub.publish_engine("request", "{}");
  const std::vector<std::string> relayed = s->take(std::chrono::milliseconds(100));
  expect(heard == "tick" && relayed.size() == 2 && relayed[0].starts_with("event: engine.tick\n"), "events: an engine event reaches modules and browsers as engine.<name>; a dropped listener hears no more");
  for (size_t i = 0; i <= Subscriber::kMaxQueuedFrames; ++i) hub.publish("log", "{}");
  expect(s->dropped(), "events: a subscriber that stops reading is dropped, not waited for");
  hub.unsubscribe(s);

  TickHistory h;
  const int64_t t0 = 1'700'000'000'000;
  for (int i = 0; i < 30; ++i)  // 15 s of ticks, two per second
    h.add_tick(jobj({{"t_ms", jint(t0 + i * 500)}, {"gen_tok_s", jnum(i < 10 ? 10 : 30)}, {"loop_s", jobj({{"decode", jnum(0.5)}})}}));
  const std::vector<json::Value> points = h.points(0);
  expect(points.size() == 3, "history: ticks thinned to one point per 5 s");
  const json::Value *loop = points.empty() ? nullptr : points[0].get_object("loop_s");
  expect(loop && number_at(*loop, "decode") == 5.0 && number_at(points[0], "gen_tok_s") == 10.0, "history: loop seconds summed, rates averaged");
  h.add_tick(jobj({{"t_ms", jint(t0 + TickHistory::kWindowMs + 10'000)}}));
  expect(h.points(0).size() == 2, "history: points older than 15 minutes leave");
}

// A log line per request: one when a tick first shows it, none while it keeps running, one when it ends; the lines'
// words; and the bytes a process has read (the load bar while a server reads its checkpoint).
void test_request_lines() {
  EventHub hub;
  LogBook log(hub, "");
  const json::Value slot = jobj({{"slot", jint(2)}, {"request_id", jstr("chatcmpl-7")}, {"state", jstr("prefill")}, {"tokens", jint(0)},
                                 {"prefill_total_tokens", jint(12288)}, {"client", jstr("alice")}});
  const std::string tick = json::dump(jobj({{"t_ms", jint(1)}, {"slots", jarr()}}));
  json::Value slots = jarr();
  slots.push(slot);
  const json::Value busy_tick = jobj({{"t_ms", jint(2)}, {"slots", slots}});
  const json::Value record = jobj({{"id", jstr("chatcmpl-7")}, {"client", jstr("alice")}, {"prompt_tokens", jint(12288)}, {"cached_tokens", jint(8192)},
                                   {"completion_tokens", jint(513)}, {"ttft_ms", jint(420)}, {"e2e_ms", jint(6420)}, {"tokens_per_step", jnum(2.6)},
                                   {"finish", jstr("stop")}});
  {
    RequestLines lines(hub, log);
    hub.publish_engine("tick", tick);
    hub.publish_engine("tick", json::dump(busy_tick));
    hub.publish_engine("tick", json::dump(busy_tick));
    hub.publish_engine("request", json::dump(record));
  }
  const std::vector<LogLine> kept = log.lines(10, std::nullopt);
  const bool two = kept.size() == 2 && kept[0].source == LogSource::requests && kept[1].level == LogLevel::ok;
  expect(two, "request lines: one line when a request starts, none while it runs on, one when it ends (" + std::to_string(kept.size()) + " lines)");
  expect(started_line(slot) == "request chatcmpl-7 on slot 2: reading a 12,288-token prompt (client alice)", "request lines: the start line: " + started_line(slot));
  expect(finished_line(record) ==
             "request chatcmpl-7 done (stop): 12,288 prompt tokens (8,192 from cache) + 513 generated; first token 0.42 s, 85.3 tok/s, "
             "2.6 tokens per step, 6.4 s in all (client alice)",
         "request lines: the end line: " + finished_line(record));
  expect(started_line(jobj({{"slot", jint(0)}})).empty(), "request lines: a slot without a request id gives no line");

  const std::optional<uint64_t> before = proc_read_bytes(getpid());
  std::ifstream self("/proc/self/exe", std::ios::binary);
  std::string bytes((std::istreambuf_iterator<char>(self)), std::istreambuf_iterator<char>());
  const std::optional<uint64_t> after = proc_read_bytes(getpid());
  expect(before && after && *after >= *before + bytes.size(), "proc: the bytes a process read grow by what it read (" + std::to_string(bytes.size()) + ")");
  expect(!proc_read_bytes(-1), "proc: no reading for a process that is not there");
}

ConsoleOptions options_in(const fs::path &dir) {
  ConsoleOptions o;
  o.paths = {.root = (dir / "root").string(),
             .models_dir = (dir / "models").string(),
             .model_envs_dir = (dir / "envs").string(),
             .state_dir = (dir / "root/build/launch").string(),
             .console_dir = (dir / "envs/console").string()};
  o.bind = Bind{.host = "127.0.0.1", .port = 0, .loopback = true};
  fs::create_directories(o.paths.state_dir);
  fs::create_directories(o.paths.models_dir);
  return o;
}

// What one client may hold of the console, served as xenithium-launch serves it (Console::serve_limits): a body past
// what its path takes is refused from the head (413), a request the session check refuses is answered before its body
// is read (401), a request that trickles in gets 408, and an address other than loopback gets at most half of the
// connections (503 past that).
void test_request_limits() {
  ConsoleOptions o = options_in(scratch_dir("limits"));
  o.environment.token = "k3Vq9TzL0pXw7HbN2sRf6YdJ1mCe5UaG8iOt4nBy0Q";
  Console c(std::move(o));
  ServeLimits limits = c.serve_limits();
  limits.request_receive = std::chrono::seconds(1);
  limits.max_connections = 4;
  HttpServer http([&c](const http::Request &q, const Peer &p, Response &r) { c.handle(q, p, r); }, std::move(limits));
  http.start("0.0.0.0", 0);
  const int port = http.port();
  constexpr uint32_t kLoopback = INADDR_LOOPBACK;
  auto first_answer = [&](const std::string &head) {
    const int fd = test::connect_ipv4(kLoopback, port);
    send(fd, head.data(), head.size(), MSG_NOSIGNAL);
    const std::string got = test::read_within(fd, 2000);
    close(fd);
    return got.substr(0, 12);
  };
  const std::string post = "Host: 127.0.0.1\r\nX-Xenithium-Console: 1\r\nContent-Type: application/json\r\n";
  const std::string big_session = first_answer("POST /api/session HTTP/1.1\r\n" + post + "Content-Length: 2000000\r\n\r\n{");
  expect(big_session == "HTTP/1.1 413", "limits: a 2 MB sign-in body is refused from its head (" + big_session + ")");
  const std::string keyless_import = first_answer("POST /api/bench/import HTTP/1.1\r\n" + post + "Content-Length: 10000000\r\n\r\n{");
  expect(keyless_import == "HTTP/1.1 401", "limits: an import without a session is refused before its body is read (" + keyless_import + ")");

  const int slow = test::connect_ipv4(kLoopback, port);
  const std::string start = "GET /api/catalogue HTTP/1.1\r\nHost: 127.0.0.1\r\n";
  send(slow, start.data(), start.size(), MSG_NOSIGNAL);
  std::string slow_answer;
  for (int i = 0; i < 16 && slow_answer.empty(); ++i) {
    send(slow, "X-Slow: 1\r\n", 11, MSG_NOSIGNAL);
    slow_answer = test::read_within(slow, 250);
  }
  close(slow);
  expect(slow_answer.starts_with("HTTP/1.1 408"), "limits: a request head that trickles in gets 408 (" + slow_answer.substr(0, 12) + ")");

  if (const uint32_t outside = test::outside_ipv4()) {
    const int a = test::connect_ipv4(outside, port), b = test::connect_ipv4(outside, port), third = test::connect_ipv4(outside, port);
    const std::string refused = test::read_within(third, 2000);
    expect(refused.starts_with("HTTP/1.1 503"), "limits: one address other than loopback holds at most half the connections (" + refused.substr(0, 12) + ")");
    close(a), close(b), close(third);
  }
  {
    // Idle kept-alive connections make room: at the cap, the one that has waited longest for a next request ends and
    // a new connection is served; connections still sending a request are never ended for it (the 503 above).
    const std::string ask = "GET /api/access HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n";
    std::vector<int> kept;
    std::string answers;
    for (size_t i = 0; i < 4; ++i) {
      kept.push_back(test::connect_ipv4(kLoopback, port));
      send(kept.back(), ask.data(), ask.size(), MSG_NOSIGNAL);
      answers += test::read_within(kept.back(), 1000).substr(0, 12) + " ";
      std::this_thread::sleep_for(std::chrono::milliseconds(150));  // distinct idle times: kept[0] waited longest
    }
    const int fresh = test::connect_ipv4(kLoopback, port);
    send(fresh, ask.data(), ask.size(), MSG_NOSIGNAL);
    const std::string served = test::read_within(fresh, 2000);
    char probe = 0;
    pollfd p{.fd = kept[0], .events = POLLIN, .revents = 0};
    const bool oldest_ended = ::poll(&p, 1, 2000) == 1 && ::recv(kept[0], &probe, 1, 0) == 0;
    expect(served.starts_with("HTTP/1.1 ") && !served.starts_with("HTTP/1.1 503") && oldest_ended,
           "limits: at the cap the longest-idle kept-alive connection ends and a new one is served (" + answers + "then '" + served.substr(0, 12) + "')");
    for (const int fd : kept) close(fd);
    close(fresh);
  }
  http.stop();
}

void test_static_and_proxy() {
  StubEngine stub;
  HttpServer engine([&stub](const http::Request &q, const Peer &p, Response &r) { stub.handle(q, p, r); });
  engine.start("127.0.0.1", 0);
  Console c(options_in(scratch_dir("proxy")));
  HttpServer http([&c](const http::Request &q, const Peer &p, Response &r) { c.handle(q, p, r); });
  http.start("127.0.0.1", 0);
  const int port = http.port();

  const Reply index = fetch(port, "GET", "/");
  const std::optional<std::string> etag = index.header("ETag");
  expect(index.status == status::kOk && index.body.find("<html") != std::string::npos && etag && index.header("Cache-Control") == "no-cache",
         "static: / is the app's index.html, revalidated by ETag");
  expect(index.header("Content-Security-Policy").value_or("").find("default-src 'self'") != std::string::npos, "static: no other origin is allowed");
  expect(fetch(port, "GET", "/", {{"If-None-Match", etag.value_or("")}}).status == status::kNotModified, "static: a matching If-None-Match -> 304");
  for (const Asset &a : assets())
    if (a.path.starts_with("/assets/")) {
      expect(fetch(port, "GET", std::string(a.path)).header("Cache-Control").value_or("").find("immutable") != std::string::npos, "static: hashed assets are kept for good");
      break;
    }
  if (!assets_are_placeholder()) expect(fetch(port, "GET", "/THIRD-PARTY-NOTICES.txt").status == status::kOk, "static: /THIRD-PARTY-NOTICES.txt is served as a file");
  expect(fetch(port, "GET", "/nope").status == status::kNotFound, "static: an unknown file -> 404");
  const std::string misdirected = raw_exchange(port, "GET / HTTP/1.1\r\nHost: evil.example\r\nConnection: close\r\n\r\n");
  expect(misdirected.starts_with("HTTP/1.1 421"), "static: a foreign Host -> 421 before anything is served");

  const Reply stopped = fetch(port, "GET", "/engine/v1/models");
  expect(stopped.status == status::kBadGateway && stopped.error_code() == "engine_unreachable", "proxy: with no server -> 502 engine_unreachable");
  const Reply catalogue = fetch(port, "GET", "/api/catalogue");
  expect(catalogue.status == status::kOk && catalogue.json().get_array("settings"), "modules: the settings module answers through the module list");
  expect(fetch(port, "GET", "/api/bands").json().get_array("bands"), "modules: /api/bands answers with no bands until benchmarks exist");

  c.engine.set_endpoint(EngineEndpoint{.host = "127.0.0.1", .port = engine.port(), .pid = getpid()});  // the stub engine listens in this process
  const Reply models = fetch(port, "GET", "/engine/v1/models");
  expect(models.status == status::kOk && models.body.find("w-stub") != std::string::npos, "proxy: GET /engine/v1/models is the engine's answer");
  const Reply chat = fetch(port, "POST", "/engine/v1/chat/completions",
                           {{"Authorization", "Bearer browser-secret"}, {"Cookie", "xen_console_session=abc"}, {"X-Xenithium-Client", "bench"}, {"Content-Type", "application/json"}},
                           R"({"stream":true})");
  json::Value echo;
  const size_t first = chat.body.find("data: ");
  const size_t end = chat.body.find("\n\n", first);
  const bool parsed = first != std::string::npos && json::parse(chat.body.substr(first + 6, end - first - 6), echo);
  const json::Value *sent = parsed ? echo.get_object("headers") : nullptr;
  expect(chat.status == status::kOk && sent && string_at(*sent, "authorization") == std::string("Bearer ") + kAdminToken && !string_at(*sent, "cookie") &&
             string_at(*sent, "x-xenithium-client") == "chat@local" && !string_at(*sent, "x-xenithium-console") && string_at(echo, "body") == R"({"stream":true})",
         "proxy: the browser's Authorization, Cookie and client name are replaced by the admin token and chat@local; the body passes");
  expect(chat.body.find("word2") != std::string::npos && chat.body.ends_with("data: [DONE]\n\n") && chat.header("X-Xenithium-Request-Id") == "req-stub-1" &&
             !chat.header("Set-Cookie"),
         "proxy: the streamed reply arrives whole, with the request id and without the engine's cookies");
  {
    // A server still loading does not listen yet: whatever holds its port then (here: this process's stub, while the
    // endpoint names the parent process) gets the call without the admin token.
    c.engine.set_endpoint(EngineEndpoint{.host = "127.0.0.1", .port = engine.port(), .pid = getppid()});
    const Reply squatted = fetch(port, "POST", "/engine/v1/chat/completions", {{"Authorization", "Bearer browser-token"}}, R"({"stream":true})");
    const size_t at = squatted.body.find("data: ");
    json::Value seen;
    const bool read = at != std::string::npos && json::parse(squatted.body.substr(at + 6, squatted.body.find("\n\n", at) - at - 6), seen);
    const json::Value *headers = read ? seen.get_object("headers") : nullptr;
    expect(headers && !string_at(*headers, "authorization") && string_at(*headers, "x-xenithium-client") == "chat@local",
           "proxy: the admin token goes only to the endpoint's own process listening on its port, not to another holder of the port");
    c.engine.set_endpoint(EngineEndpoint{.host = "127.0.0.1", .port = engine.port(), .pid = getpid()});
  }
  const int before = stub.requests;
  expect(fetch(port, "GET", "/engine/xenithium/v1/requests/abc/trace").status == status::kNotFound &&
             fetch(port, "GET", "/engine/xenithium/v1/requests/abc/trace/steps/1").status == status::kNotFound &&
             fetch(port, "GET", "/engine/xenithium/v1/events").status == status::kNotFound && fetch(port, "DELETE", "/engine/v1/models").status == status::kNotFound &&
             fetch(port, "GET", "/engine/echo").status == status::kNotFound && stub.requests == before,
         "proxy: the trace, the event stream, other methods and unlisted paths never reach the engine");
  expect(fetch(port, "POST", "/engine/v1/chat/completions", {}, "{}").status == status::kOk &&
             fetch(port, "POST", "/engine/xenithium/v1/drain").status == status::kAccepted,
         "proxy: listed POSTs are forwarded");
  const auto forwarded = forwarded_headers({{.name = "Host", .value = "x"}, {.name = "Accept", .value = "text/event-stream"}, {.name = "authorization", .value = "y"}});
  expect(forwarded.size() == 1 && forwarded[0].first == "Accept", "proxy: only end-to-end headers are forwarded");
  expect(client::chat_from("192.0.2.7", false) == "chat@192.0.2.7" && client::chat_from("127.0.0.1", true) == "chat@local", "proxy: the chat client is named by the browser's address");
  http.stop();
  engine.stop();
}

// A server started with another admin token, then adopted, answers the console's token with 401. The console then
// calls it without the token (each one more would count against this machine's address in the server's backoff and
// make its local clients wait) until another server runs. A streamed call (the event relay, the proxy) reports its
// 401 the same way as a plain one.
void test_refused_admin_token() {
  std::atomic<int> with_token{0}, without_token{0};
  const auto refusing = [&](const http::Request &q, const Peer &, Response &r) {
    if (q.header("authorization")) {
      ++with_token;
      r.send(status::kUnauthorized, "application/json", R"({"error":{"message":"not this server's admin token"}})");
    } else {
      ++without_token;
      r.send(status::kOk, "application/json", R"({"state":"serving"})");
    }
  };
  HttpServer first(refusing), second(refusing);
  first.start("127.0.0.1", 0);
  second.start("127.0.0.1", 0);
  EngineClient client([] { return std::string(kAdminToken); });
  client.set_endpoint(EngineEndpoint{.host = "127.0.0.1", .port = first.port(), .pid = getpid()});  // both listen in this process
  std::string error;
  const std::unique_ptr<UpstreamCall> stream =
      client.open({.method = "GET", .target = "/xenithium/v1/events", .headers = {}, .body = {}}, client::kConsole, error);
  const bool stream_refused = stream && stream->read_head(std::chrono::seconds(2)) && stream->status() == status::kUnauthorized;
  int served = 0;
  for (int i = 0; i < 3; ++i) served += client.get("/xenithium/v1/status").status == status::kOk;
  expect(stream_refused && served == 3 && with_token == 1 && without_token == 3,
         "engine client: after a 401 to its admin token the console calls that server without it (" + std::to_string(with_token) + " with, " +
             std::to_string(without_token) + " without)");
  client.set_endpoint(EngineEndpoint{.host = "127.0.0.1", .port = second.port(), .pid = getpid()});
  (void)client.get("/xenithium/v1/status");
  expect(with_token == 2, "engine client: another server gets the admin token again (" + std::to_string(with_token) + " calls carried it)");
  first.stop();
  second.stop();
}

void test_relay() {
  StubEngine stub;
  HttpServer engine([&stub](const http::Request &q, const Peer &p, Response &r) { stub.handle(q, p, r); });
  engine.start("127.0.0.1", 0);
  EventHub hub;
  ConsoleAlerts alerts(hub);
  EngineClient client([] { return std::string(kAdminToken); });
  EngineRelay relay(client, hub, alerts);
  const std::shared_ptr<Subscriber> s = hub.subscribe();
  std::atomic<int> ticks{0};
  const EventHub::Subscription listening = hub.on_engine_event([&ticks](std::string_view name, std::string_view) {
    if (name == "tick") ++ticks;
  });
  relay.start();
  client.set_endpoint(EngineEndpoint{.host = "127.0.0.1", .port = engine.port(), .pid = 7});
  std::string seen;
  wait_for(
      [&] {
        for (const std::string &f : s->take(std::chrono::milliseconds(50))) seen += f;
        return ticks >= 3 && seen.find("event: engine.tick") != std::string::npos;
      },
      std::chrono::seconds(10));
  expect(seen.find("event: engine.reset\ndata: {\"connected\":true}") != std::string::npos, "relay: engine.reset says the stream connected");
  expect(seen.find("event: engine.state") != std::string::npos && seen.find("event: engine.tick") != std::string::npos && ticks >= 3,
         "relay: the engine's events reach browsers (engine.<name>) and module listeners");
  expect(!relay.history().points(0).empty(), "relay: ticks fill the history");
  expect(stub.saw("GET /xenithium/v1/events?interval_ms=500"), "relay: one stream asked at the backend's interval");
  client.set_endpoint(std::nullopt);
  wait_for(
      [&] {
        for (const std::string &f : s->take(std::chrono::milliseconds(50))) seen += f;
        return seen.find("{\"connected\":false}") != std::string::npos;
      },
      std::chrono::seconds(5));
  expect(seen.find("event: engine.reset\ndata: {\"connected\":false}") != std::string::npos, "relay: a stopped server -> engine.reset connected false");

  // An engine that ends each stream after its first event is asked again after a wait that doubles, not in a tight
  // loop, and after kShortStreamsBeforeAlert such streams the console says to restart the server.
  expect(EngineRelay::retry_after_short_streams(1) == std::chrono::seconds(1) && EngineRelay::retry_after_short_streams(2) == std::chrono::seconds(2) &&
             EngineRelay::retry_after_short_streams(4) == std::chrono::seconds(8) && EngineRelay::retry_after_short_streams(6) == std::chrono::seconds(30) &&
             EngineRelay::retry_after_short_streams(1000) == std::chrono::seconds(30),
         "relay: the wait after short streams doubles from 1 s up to 30 s");
  const auto short_alert_active = [&alerts] {
    return std::ranges::any_of(alerts.active(), [](const ConsoleAlert &a) { return a.id == EngineRelay::kShortStreamsAlertId; });
  };
  stub.short_streams = true;
  const int streams_before = stub.streams;
  client.set_endpoint(EngineEndpoint{.host = "127.0.0.1", .port = engine.port(), .pid = 8});
  wait_for(short_alert_active, std::chrono::seconds(8));
  const int asked = stub.streams - streams_before;
  expect(short_alert_active() && asked == EngineRelay::kShortStreamsBeforeAlert,
         "relay: streams that end at once are retried after a growing wait, then raise the alert (" + std::to_string(asked) + " streams)");
  client.set_endpoint(std::nullopt);
  wait_for([&] { return !short_alert_active(); }, std::chrono::seconds(5));
  expect(!short_alert_active(), "relay: the short-stream alert clears when the server goes");
  relay.stop();
  stub.stopping = true;
  engine.stop();
}

// The console on a scratch repo whose start script runs this binary as the stub engine.
struct LifecycleRig {
  fs::path dir = scratch_dir("lifecycle");
  int engine_port = free_port();
  LifecycleRig() {
    write_file(dir / "root/scripts/start-server.sh",
               "# The console test's start script: the stub engine on the settings' port, or a start that fails.\n"
               "port=$(sed -n 's/^XEN_PORT=//p' \"$SERVE_ENV\")\n"
               "if [ \"${CONSOLE_TEST_FAIL:-}\" = 1 ]; then echo \"start-server: error: this start was asked to fail\"; exit 3; fi\n"
               "lines=$(grep -c '^XEN_ADMIN_TOKEN=\\|^XEN_PRESET_NAME=' \"$SERVE_ENV\")\n"
               "echo \"start-server: the stub engine on $port, preset '${XEN_PRESET_NAME:-}', admin token ${XEN_ADMIN_TOKEN:+set}, "
               "$lines file lines for them\"\n"
               "exec \"$CONSOLE_TEST_STUB\" --stub-engine \"$port\"\n");
    write_file(dir / "models/stubmodel/config.json", R"({"model_type":"console_test"})");
    // A settings file is the model's by its XEN_MODEL line.
    write_file(dir / "envs/stubmodel.env", "XEN_MODEL=" + (dir / "models/stubmodel").string() + "\nXEN_STUB=1\nXEN_HOST=127.0.0.1\nXEN_PORT=" + std::to_string(engine_port) + "\n");
  }
};

void test_lifecycle(const std::string &self) {
  if (!find_servers().empty()) {
    std::printf("[SKIP] lifecycle: a blueshift-server runs on this machine; the console would find it\n");
    return;
  }
  LifecycleRig rig;
  setenv("CONSOLE_TEST_STUB", self.c_str(), 1);
  Console c(options_in(rig.dir));
  HttpServer http([&c](const http::Request &q, const Peer &p, Response &r) { c.handle(q, p, r); });
  http.start("127.0.0.1", 0);
  const int port = http.port();
  c.start();
  const std::shared_ptr<Subscriber> events = c.events.subscribe();
  std::string frames;
  const auto collect = [&] {
    for (const std::string &f : events->take(std::chrono::milliseconds(20))) frames += f;
  };
  const auto state = [&c] { return std::string(name_of(c.server.state())); };

  const json::Value models = fetch(port, "GET", "/api/models").json();
  const json::Value *list = models.get_array("models");
  expect(list && list->arr.size() == 1 && string_at(list->arr[0], "id") == "stubmodel" && bool_at(list->arr[0], "servable") == false &&
             string_at(list->arr[0], "settings_file").value_or("").ends_with("envs/stubmodel.env"),
         "models: the models dir scanned, its settings file named, an unknown checkpoint not servable");
  expect(string_at(fetch(port, "GET", "/api/server").json(), "state") == "stopped", "server: stopped at first");
  expect(fetch(port, "POST", "/api/server/launch", {}, R"({"model_id":"missing"})").status == status::kNotFound, "server: launching an unknown model -> 404");

  const Reply launched = fetch(port, "POST", "/api/server/launch", {}, R"({"model_id":"stubmodel"})");
  if (launched.status != status::kAccepted) std::printf("  launch answered %d %s\n", launched.status, launched.body.c_str());
  expect(launched.status == status::kAccepted, "server: launch -> 202");
  const bool serving = wait_for([&] { return state() == "serving"; }, std::chrono::seconds(20));
  const json::Value info = c.server.info();
  expect(serving && string_at(info, "model_id") == "stubmodel" && int_at(info, "pid").value_or(0) > 0 &&
             string_at(info, "url") == "http://127.0.0.1:" + std::to_string(rig.engine_port),
         "server: loading -> serving from the engine's status; model, pid and URL reported");
  std::ifstream pidfile(rig.dir / "root/build/launch/server.pid");
  long pid_in_file = 0;
  int port_in_file = 0;
  pidfile >> pid_in_file >> port_in_file;
  expect(pid_in_file == int_at(info, "pid") && port_in_file == rig.engine_port, "server: server.pid records it for the terminal launcher");
  expect(fetch(port, "GET", "/engine/v1/models").body.find("w-stub") != std::string::npos, "server: the proxy reaches the launched engine");
  expect(wait_for([&] { return c.relay.connected(); }, std::chrono::seconds(10)), "server: the relay follows the launched engine's events");
  expect(fetch(port, "POST", "/api/server/launch", {}, R"({"model_id":"stubmodel"})").status == status::kConflict, "server: a second launch while one runs -> 409 busy");
  const std::string first_log = fetch(port, "GET", "/api/logs?limit=50").body;
  expect(first_log.find("admin token set") != std::string::npos, "server: the start script got XEN_ADMIN_TOKEN, and its output is in /api/logs");
  expect(first_log.find("0 file lines for them") != std::string::npos,
         "server: the launch settings file leaves out XEN_ADMIN_TOKEN and XEN_PRESET_NAME (a line there would win over the environment)");
  const json::Value models_serving = fetch(port, "GET", "/api/models").json();
  expect(string_at(models_serving.get_array("models")->arr[0], "weights_id") == "w-stub", "models: weights_id from the engine while it serves");

  {
    std::optional<ServerControl::Lease> lease = c.server.try_reserve("benchmark");
    expect(lease && !c.server.try_reserve("lab experiment"), "lease: one job holds the server at a time");
    const Reply busy = fetch(port, "POST", "/api/server/stop");
    expect(busy.status == status::kConflict && busy.error_code() == "busy", "lease: stop from the API while a job holds it -> 409 busy");
    expect(c.server.busy_reason() == "benchmark", "lease: the holder is named");
  }
  expect(c.server.try_reserve("benchmark").has_value(), "lease: released when the lease ends");

  const int64_t old_pid = int_at(c.server.info(), "pid").value_or(0);
  frames.clear();
  expect(fetch(port, "POST", "/api/server/restart", {}, R"({"drain_timeout_s":5})").status == status::kAccepted, "server: restart -> 202");
  const bool again = wait_for(
      [&] {
        collect();
        return state() == "serving" && int_at(c.server.info(), "pid").value_or(old_pid) != old_pid;
      },
      std::chrono::seconds(30));
  collect();
  expect(again, "server: restart drains, stops and serves again with a new process");
  expect(frames.find("\"state\":\"draining\"") != std::string::npos && frames.find("\"state\":\"serving\"") != std::string::npos, "events: server events follow the restart");
  expect(fs::exists(rig.dir / "root/build/launch/server.prev.log"), "server: the previous launch's log is kept");

  const pid_t serving_pid = static_cast<pid_t>(int_at(c.server.info(), "pid").value_or(-1));
  if (serving_pid > 0) kill(serving_pid, SIGKILL);  // never kill(0): that is this test's whole process group
  const bool ended = wait_for([&] { return state() == "stopped"; }, std::chrono::seconds(10));
  const json::Value crashed = c.server.info();
  const json::Value *error = crashed.get_object("error");
  bool alerted = false;
  for (const ConsoleAlert &a : c.alerts.active()) alerted |= a.code == "server_crashed";
  expect(ended && error && string_at(*error, "message").value_or("").find("Open the log") != std::string::npos && alerted,
         "server: a crash -> stopped with an error and the server_crashed alert");

  // A start that fails: the script exits at once and the watcher then reads its log. Wait for the error naming that
  // line, not for any error: the crash's error above stays while a launch is refused. Each launch's reply is checked
  // and printed when refused, so a refusal is named instead of failing the checks after it.
  setenv("CONSOLE_TEST_FAIL", "1", 1);
  const Reply failing = fetch(port, "POST", "/api/server/launch", {}, R"({"model_id":"stubmodel"})");
  if (failing.status != status::kAccepted) std::printf("  the failing launch answered %d %s\n", failing.status, failing.body.c_str());
  const auto failed_with_its_line = [&] {
    const json::Value info = c.server.info();
    const json::Value *why = info.get_object("error");
    return state() == "stopped" && why && string_at(*why, "log_line").value_or("").find("asked to fail") != std::string::npos;
  };
  expect(failing.status == status::kAccepted && wait_for(failed_with_its_line, std::chrono::seconds(30)),
         "server: a launch that fails -> stopped, its error carrying the log line");
  unsetenv("CONSOLE_TEST_FAIL");

  const Reply relaunch = fetch(port, "POST", "/api/server/launch", {}, R"({"model_id":"stubmodel"})");
  if (relaunch.status != status::kAccepted) std::printf("  the launch after it answered %d %s\n", relaunch.status, relaunch.body.c_str());
  const bool served = relaunch.status == status::kAccepted && wait_for([&] { return state() == "serving"; }, std::chrono::seconds(20));
  expect(served && fetch(port, "POST", "/api/server/stop").status == status::kAccepted && wait_for([&] { return state() == "stopped"; }, std::chrono::seconds(15)),
         "server: launch after a failed one -> serving; stop -> stopping -> stopped");
  expect(!c.server.info().get_object("error"), "server: a stop asked for is not an error");
  const std::string activity = fetch(port, "GET", "/api/activity").body;
  expect(activity.find("Server stopped") != std::string::npos && activity.find("Launched stubmodel") != std::string::npos, "activity: launches and stops are noted");
  const std::string stream = read_stream_until(port, "/api/events", "engine.reset", std::chrono::seconds(5));
  expect(stream.starts_with("event: server\n") && stream.find("event: engine.reset") != std::string::npos, "events: a new stream starts with the server and the engine connection");

  c.events.unsubscribe(events);
  c.stop();
  http.stop();
}

void test_adopt() {
  if (!find_servers().empty()) return;
  // A server another launcher started: the console finds it from server.pid and follows it without launching.
  LifecycleRig rig;
  pid_t pid = -1;
  {
    Console first(options_in(rig.dir));
    first.start();
    first.server.launch({.model_id = "stubmodel", .preset_name = {}, .overrides = {}});
    wait_for([&] { return first.server.state() == ServerState::serving; }, std::chrono::seconds(20));
    pid = static_cast<pid_t>(int_at(first.server.info(), "pid").value_or(-1));
    first.stop();
  }
  Console second(options_in(rig.dir));
  second.start();
  const bool adopted = wait_for([&] { return second.server.state() == ServerState::serving; }, std::chrono::seconds(10));
  expect(adopted && int_at(second.server.info(), "pid") == pid, "adopt: a server named by server.pid is found and followed");
  expect(second.activity.entries(5).size() > 0 && second.activity.entries(5)[0].text.find("Found the running server") != std::string::npos, "adopt: noted in the activity");
  second.server.stop();
  // Not the console's child here: it ends as a zombie of this test process until reaped.
  int st = 0;
  if (pid > 0) wait_for([&] { return waitpid(pid, &st, WNOHANG) == pid; }, std::chrono::seconds(15));
  expect(wait_for([&] { return second.server.state() == ServerState::stopped; }, std::chrono::seconds(10)), "adopt: stopping an adopted server works");
  second.stop();
}

}  // namespace

int main(int argc, char **argv) {
  if (argc == 3 && std::string(argv[1]) == "--stub-engine") return run_stub_engine(std::atoi(argv[2]));
  setenv("XEN_ADMIN_TOKEN", kAdminToken, 1);
  unsetenv("XEN_CONSOLE_TOKEN");
  unsetenv("XEN_CONSOLE_AUTH");
  char self[4096] = {};
  const ssize_t n = readlink("/proc/self/exe", self, sizeof self - 1);
  const std::string self_path = n > 0 ? std::string(self, static_cast<size_t>(n)) : std::string(argv[0]);

  test_router();
  test_access();
  test_access_sessions();
  test_file_writes();
  test_access_relayed();
  test_access_file();
  test_shipped_console_env();
  test_assets_and_machine();
  test_hub_and_history();
  test_request_lines();
  test_static_and_proxy();
  test_refused_admin_token();
  test_request_limits();
  test_relay();
  test_lifecycle(self_path);
  test_adopt();

  std::error_code ec;
  fs::remove_all(fs::temp_directory_path() / ("xenithium-test-console-" + std::to_string(getpid())), ec);
  std::printf("%s: %d failure(s)\n", g_failures ? "FAIL" : "PASS", g_failures);
  return g_failures ? 1 : 0;
}
