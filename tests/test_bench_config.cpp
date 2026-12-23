// Changed by khr0za.
// Host-only gate for the server settings a blueshift-bench run records (tools/bench/report.hpp): the read of the
// server's GET /xenithium/v1/config with the run's key, skipped quietly for an endpoint without it (404, another
// answer, nobody listening), and the run file's "format" and "server_config" with their round trip. The servers here
// are a stub on a loopback port and the bench library's own fake endpoint (which has no settings endpoint).
#include <atomic>
#include <cstdio>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>

#include "api_error.hpp"
#include "client.hpp"
#include "http_server.hpp"
#include "mock.hpp"
#include "mock_endpoint.hpp"
#include "report.hpp"
#include "xenithium/util/json.hpp"

using namespace xenithium;
using namespace xenithium::launch::web;

namespace {

int g_failures = 0;
void expect(bool ok, const std::string &what) {
  std::printf("[%s] %s\n", ok ? "PASS" : "FAIL", what.c_str());
  std::fflush(stdout);
  if (!ok) ++g_failures;
}

constexpr std::string_view kApiKey = "bench-config-test-key";
constexpr std::string_view kConfigBody =
    R"({"schema":"xenithium.config/1","model":{"id":"m","arch":"qwen38","weights_id":"w-1"},)"
    R"("settings":[{"key":"XEN_SLOTS","value":"16","source":"file","resolved":"16"}],"settings_file":"","preset":"","plan":null})";

// What the stub answers on GET /xenithium/v1/config.
enum class ConfigAnswer { config, other_schema, not_json, missing };

// A server that answers the settings endpoint as `answer` says and remembers the key it was sent.
struct ConfigStub {
  std::atomic<ConfigAnswer> answer{ConfigAnswer::config};
  std::mutex mu;
  std::string authorization{};
  HttpServer http{[this](const http::Request &req, const Peer &, Response &res) { handle(req, res); }};

  ConfigStub() { http.start("127.0.0.1", 0); }
  ~ConfigStub() { http.stop(); }
  ConfigStub(const ConfigStub &) = delete;
  ConfigStub &operator=(const ConfigStub &) = delete;

  void handle(const http::Request &req, Response &res) {
    if (req.path != "/xenithium/v1/config" || answer == ConfigAnswer::missing) {
      res.send(status::kNotFound, "application/json", R"({"error":{"message":"no such endpoint"}})");
      return;
    }
    {
      const std::lock_guard<std::mutex> g(mu);
      const std::string *auth = req.header("authorization");
      authorization = auth ? *auth : std::string();
    }
    if (answer == ConfigAnswer::other_schema) res.send(status::kOk, "application/json", R"({"schema":"someone.else/1","settings":[]})");
    else if (answer == ConfigAnswer::not_json) res.send(status::kOk, "text/html", "<html>a gateway page</html>");
    else res.send(status::kOk, "application/json", std::string(kConfigBody));
  }
  [[nodiscard]] std::string url() const { return "http://127.0.0.1:" + std::to_string(http.port()); }
  [[nodiscard]] std::string seen_authorization() {
    const std::lock_guard<std::mutex> g(mu);
    return authorization;
  }
};

bench::Client client_of(const std::string &url, std::string_view api_key = {}) {
  std::string err;
  std::optional<bench::Endpoint> endpoint = bench::parse_endpoint(url, err);
  if (!endpoint) throw std::runtime_error("the test's endpoint " + url + ": " + err);
  endpoint->api_key = std::string(api_key);
  constexpr double kTimeoutS = 5;
  return bench::Client(*endpoint, "m", bench::Capabilities{}, kTimeoutS);
}

void test_read_from_the_server() {
  ConfigStub stub;
  const std::optional<json::Value> config = bench::read_server_config(client_of(stub.url(), kApiKey));
  const json::Value *settings = config ? config->get_array("settings") : nullptr;
  expect(settings && settings->arr.size() == 1 && config->get_object("model"), "read: the server's answer is kept whole");
  expect(stub.seen_authorization() == "Bearer " + std::string(kApiKey), "read: the run's API key is sent");

  stub.answer = ConfigAnswer::missing;
  expect(!bench::read_server_config(client_of(stub.url())), "read: an endpoint without it (404) gives none");
  stub.answer = ConfigAnswer::other_schema;
  expect(!bench::read_server_config(client_of(stub.url())), "read: a JSON answer of another schema is not taken for it");
  stub.answer = ConfigAnswer::not_json;
  expect(!bench::read_server_config(client_of(stub.url())), "read: an answer that is not JSON gives none");

  bench::FakeEndpoint other;
  expect(!bench::read_server_config(client_of(other.url())), "read: the bench's fake endpoint (no settings endpoint) gives none");
  const std::string closed = stub.url();
  stub.http.stop();
  expect(!bench::read_server_config(client_of(closed)), "read: nobody listening gives none");
}

void test_run_file() {
  bench::Run run = bench::mock_run(150);
  json::Value config;
  (void)json::parse(kConfigBody, config);
  run.info.server_config = config;
  json::Value file;
  const bool parsed = json::parse(bench::to_json(run), file);
  const std::string *format = parsed ? file.get_string("format") : nullptr;
  const json::Value *written = parsed ? file.get_object("server_config") : nullptr;
  expect(format && *format == bench::kRunFormat, "file: the run file names its format (xenithium.bench/1)");
  expect(written && json::dump(*written) == json::dump(config), "file: server_config is the server's answer as it came");

  std::string err;
  const std::optional<bench::Run> back = bench::run_from_json(bench::to_json(run), err);
  expect(back && back->info.server_config && json::dump(*back->info.server_config) == json::dump(config), "file: server_config reads back");

  bench::Run plain = bench::mock_run(150);
  json::Value without;
  (void)json::parse(bench::to_json(plain), without);
  expect(!without.get("server_config") && without.get_string("format"), "file: a run against a server without it has no server_config");

  without.set("bands", json::Value::array());
  without.set("an_unknown_member", json::Value::string("from a later tool"));
  const std::optional<bench::Run> extended = bench::run_from_json(json::dump(without), err);
  expect(extended && !extended->info.server_config && extended->scenarios.size() == plain.scenarios.size(), "file: members a reader does not know are skipped");
}

}  // namespace

int main() {
  test_read_from_the_server();
  test_run_file();
  std::printf("%s: %d failure(s)\n", g_failures ? "FAIL" : "PASS", g_failures);
  return g_failures ? 1 : 0;
}
