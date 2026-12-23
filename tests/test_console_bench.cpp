// Changed by khr0za.
// Host-only gate for the web console's benchmarks and Lab modules (tools/launch/web): benchmark specs (simple, and
// steps of the bench's scenarios with their parameters) and presets, the options listing the scenarios and suites,
// the run file (xenithium.bench/1) with its export and import round trip, the step-time bands, and runs end to end
// against a stub engine that the console launches through a fake start script: a run of the current settings (on the
// server as it is), one of a settings preset (relaunched, then put back), the busy lease, a cancel, the report, and
// a Lab experiment whose candidate changes the output. The stub engine is this binary again (--stub-engine PORT FILE):
// the engine's status, config, stats and event stream, the model list and streamed chat replies, no model.
#include <arpa/inet.h>
#include <netinet/in.h>
#include <signal.h>
#include <sys/prctl.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <map>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include "api_error.hpp"
#include "bench_bands.hpp"
#include "bench_presets.hpp"
#include "bench_record.hpp"
#include "bench_runs.hpp"
#include "bench_spec.hpp"
#include "bench_steps.hpp"
#include "console.hpp"
#include "engine_facts.hpp"
#include "events.hpp"
#include "http_server.hpp"
#include "json_out.hpp"
#include "lab_experiment.hpp"
#include "mock.hpp"
#include "proc.hpp"
#include "sse.hpp"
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

constexpr std::chrono::milliseconds kPoll{50};
// The stub engine's limits: a 8,192-token document and its reply fit (the Lab's shortest context).
constexpr int kStubContextTokens = 16384;
constexpr int kStubKvPoolTokens = 40000;
constexpr int kStubTokensPerUpdate = 2;
// The stub engine's decode floor and median step: the bands learned are their ratio.
constexpr double kStubFloorMs = 8.0;
constexpr double kStubStepMs = 10.0;

bool wait_for(const std::function<bool()> &done, std::chrono::seconds limit) {
  const auto end = std::chrono::steady_clock::now() + limit;
  while (std::chrono::steady_clock::now() < end) {
    if (done()) return true;
    std::this_thread::sleep_for(kPoll);
  }
  return done();
}

fs::path scratch_dir(const std::string &name) {
  const fs::path p = fs::temp_directory_path() / ("xenithium-test-console-bench-" + std::to_string(getpid())) / name;
  fs::create_directories(p);
  return p;
}

void write_file(const fs::path &p, const std::string &text) {
  fs::create_directories(p.parent_path());
  std::ofstream(p) << text;
}

std::string read_file(const fs::path &p) {
  std::ifstream f(p);
  std::stringstream ss;
  ss << f.rdbuf();
  return ss.str();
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

struct Reply {
  int status = 0;
  std::string body{};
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

Reply fetch(int port, std::string method, std::string target, std::string body = {}) {
  std::vector<std::pair<std::string, std::string>> headers;
  if (method != "GET" && method != "HEAD") headers.emplace_back("X-Xenithium-Console", "1");
  if (!body.empty()) headers.emplace_back("Content-Type", "application/json");
  UpstreamCall call;
  Reply r;
  if (!call.open("127.0.0.1", port, {.method = method, .target = target, .headers = headers, .body = body}, std::chrono::seconds(2))) return r;
  if (!call.read_head(std::chrono::seconds(30))) return r;
  r.status = call.status();
  call.read_all(r.body, std::chrono::seconds(30));
  return r;
}

template <class F>
std::optional<ApiError> error_of(F &&f) {
  try {
    f();
  } catch (const ApiError &e) {
    return e;
  }
  return std::nullopt;
}

json::Value parsed(std::string_view text) {
  json::Value v;
  return json::parse(text, v) ? v : json::Value{};
}

// ---- the stub engine (a process of its own, started by the fake start script)

struct StubEngine {
  std::string settings_file;  // SERVE_ENV: the settings the console launched it with
  std::string altered_setting;  // CONSOLE_BENCH_TEST_ALTER: KEY=VALUE that changes some replies
  std::atomic<bool> stopping{false};
  std::atomic<int> in_flight{0};
  std::atomic<int> peak_since_tick{0};  // the most requests decoding at once since the last tick, as an interval reports
  std::atomic<int64_t> generated{0}, steps{0};
  std::atomic<int> update_delay_ms{0};

  // The XEN_ lines of the launch settings, as the config endpoint lists them.
  [[nodiscard]] std::vector<std::pair<std::string, std::string>> settings() const {
    std::vector<std::pair<std::string, std::string>> out;
    std::istringstream in(read_file(settings_file));
    for (std::string line; std::getline(in, line);) {
      const size_t eq = line.find('=');
      if (line.starts_with("XEN_") && eq != std::string::npos && eq + 1 < line.size()) out.emplace_back(line.substr(0, eq), line.substr(eq + 1));
    }
    return out;
  }
  [[nodiscard]] bool altered() const {
    if (altered_setting.empty()) return false;
    for (const auto &[k, v] : settings())
      if (k + "=" + v == altered_setting) return true;
    return false;
  }

  void handle(const http::Request &req, Response &res) {
    if (req.path == "/xenithium/v1/status") return status(res);
    if (req.path == "/xenithium/v1/config") return config(res);
    if (req.path == "/xenithium/v1/stats") return stats(res);
    if (req.path == "/xenithium/v1/events") return events(res);
    if (req.path == "/xenithium/v1/drain") return (void)res.send(status::kAccepted, "application/json", "{}");
    if (req.path == "/v1/models")
      return (void)res.send(status::kOk, "application/json",
                            R"({"object":"list","data":[{"id":"stubmodel","max_model_len":)" + std::to_string(kStubContextTokens) + R"(,"kv_pool_tokens":)" +
                                std::to_string(kStubKvPoolTokens) + "}]}");
    if (req.path == "/v1/chat/completions") return chat(req, res);
    res.send(status::kNotFound, "application/json", R"({"error":{"message":"no such endpoint"}})");
  }

  void status(Response &res) const {
    res.send(status::kOk, "application/json",
             json::dump(jobj({{"schema", jstr("xenithium.status/1")},
                              {"state", jstr("serving")},
                              {"started_at_ms", jint(1700000000000)},
                              {"version", jstr("0.0.0-test")},
                              {"commit", jstr("abc1234")},
                              {"model", jobj({{"id", jstr("stubmodel")}, {"weights_id", jstr("w-stub")}})},
                              {"cards", parsed(R"([{"index":0,"name":"Intel Arc Pro B70","pci":"0000:03:00.0","vram_gib":32}])")},
                              {"kv", jobj({{"pool_tokens", jint(altered() ? 2 * kStubKvPoolTokens : kStubKvPoolTokens)}})},
                              {"queue", jobj({{"running", jint(in_flight)}, {"waiting", jint(0)}})},
                              {"exact", jbool(true)}})));
  }

  void config(Response &res) const {
    json::Value list = jarr();
    for (const auto &[k, v] : settings()) list.push(jobj({{"key", jstr(k)}, {"value", jstr(v)}, {"source", jstr("file")}, {"resolved", jstr(v)}}));
    list.push(jobj({{"key", jstr("XEN_ADMIN_TOKEN")}, {"value", jnull()}, {"source", jstr("env")}, {"resolved", jnull()}}));
    res.send(status::kOk, "application/json",
             json::dump(jobj({{"schema", jstr("xenithium.config/1")}, {"model", jobj({{"id", jstr("stubmodel")}, {"weights_id", jstr("w-stub")}})}, {"settings", list}})));
  }

  void stats(Response &res) const {
    const int64_t n = steps;
    res.send(status::kOk, "application/json",
             json::dump(jobj({{"schema", jstr("xenithium.stats/1")},
                              {"counters", jobj({{"generation_tokens_total", jint(generated)},
                                                 {"spec_decode_num_drafts_total", jint(n)},
                                                 {"spec_decode_num_accepted_tokens_total", jint(n)}})},
                              {"histograms", jobj({{"step_seconds", jobj({{"sum_s", jnum(static_cast<double>(n) * kStubStepMs / 1000)}, {"count", jint(n)}})}})},
                              {"spec", jobj({{"positions", parsed(R"([{"position":1,"drafted":)" + std::to_string(n) + R"(,"accepted":)" + std::to_string(n) + "}]")}})}})));
  }

  void events(Response &res) {
    if (!res.begin_stream(status::kOk, "text/event-stream")) return;
    if (!res.write(sse_frame("state", R"({"state":"serving","idle":true})"))) return;
    while (!stopping && !res.peer_closed()) {
      const int running = std::max(in_flight.load(), peak_since_tick.exchange(0));
      const json::Value tick = jobj({{"t_ms", jint(1)},
                                     {"step_ms", running > 0 ? jobj({{"p50", jnum(kStubStepMs)}, {"p95", jnum(kStubStepMs)}}) : jnull()},
                                     {"decode_floor_ms", jnum(kStubFloorMs)},
                                     {"queue", jobj({{"running", jint(running)}, {"waiting", jint(0)}})}});
      if (!res.write(sse_frame("tick", json::dump(tick)))) return;
      std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }
    res.end();
  }

  // Streams max_tokens / 2 updates of two tokens each, then the usage. With the altered setting, every second prompt
  // (by its length) gets other words: a candidate that changes some of the output.
  void chat(const http::Request &req, Response &res) {
    const json::Value body = parsed(req.body);
    const int64_t max_tokens = std::max<int64_t>(int_at(body, "max_tokens").value_or(16), kStubTokensPerUpdate);
    const int64_t updates = max_tokens / kStubTokensPerUpdate;
    const bool other_words = altered() && req.body.size() % 2 == 1;
    const int now_in_flight = ++in_flight;
    for (int peak = peak_since_tick; peak < now_in_flight && !peak_since_tick.compare_exchange_weak(peak, now_in_flight);) {
    }
    if (res.begin_stream(status::kOk, "text/event-stream")) {
      res.write("data: {\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"content\":\"\"}}]}\n\n");
      for (int64_t i = 0; i < updates; ++i) {
        if (update_delay_ms > 0) std::this_thread::sleep_for(std::chrono::milliseconds(update_delay_ms));
        res.write(std::string("data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"") + (other_words ? "cd " : "ab ") + "\"}}]}\n\n");
      }
      res.write("data: {\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"length\"}]}\n\n");
      res.write("data: {\"choices\":[],\"usage\":{\"prompt_tokens\":" + std::to_string(req.body.size() / 4) + ",\"completion_tokens\":" +
                std::to_string(updates * kStubTokensPerUpdate) + "}}\n\n");
      res.write("data: [DONE]\n\n");
      res.end();
    }
    generated += updates * kStubTokensPerUpdate;
    steps += updates;
    --in_flight;
  }
};

volatile sig_atomic_t g_stub_stop = 0;

// --stub-engine PORT FILE: serves until SIGTERM, named as the server is (the launchers' search finds it).
int run_stub_engine(int port, const std::string &settings_file) {
  prctl(PR_SET_NAME, "xenithium-serve");
  struct sigaction sa {};
  sa.sa_handler = [](int) { g_stub_stop = 1; };
  sigaction(SIGTERM, &sa, nullptr);
  sigaction(SIGINT, &sa, nullptr);
  StubEngine stub;
  stub.settings_file = settings_file;
  if (const char *alter = std::getenv("CONSOLE_BENCH_TEST_ALTER")) stub.altered_setting = alter;
  if (const char *delay = std::getenv("CONSOLE_BENCH_TEST_DELAY_MS")) stub.update_delay_ms = std::atoi(delay);
  HttpServer http([&stub](const http::Request &q, const Peer &, Response &r) { stub.handle(q, r); });
  http.start("127.0.0.1", port);
  std::printf("server: stub engine on 127.0.0.1:%d\n", http.port());
  std::fflush(stdout);
  while (!g_stub_stop) std::this_thread::sleep_for(kPoll);
  stub.stopping = true;
  http.stop();
  return 0;
}

// ---- unit tests: no server

BenchSpec tiny_spec() {
  return {.corpus_id = "engine",
          .form = SimpleForm{.streams = {1, 2}, .documents = {.prompt_tokens = 64, .output_tokens = 16}, .depths_tokens = {1024}, .repeats = 1}};
}

SimpleForm &simple_of(BenchSpec &s) { return std::get<SimpleForm>(s.form); }

void test_spec_and_presets() {
  const BenchSpec s = spec_from_json(tiny_spec().to_json());
  const SimpleForm &read = std::get<SimpleForm>(s.form);
  expect(read.streams == std::vector<int64_t>{1, 2} && read.documents.prompt_tokens == 64 && read.depths_tokens == std::vector<int64_t>{1024},
         "spec: a spec reads back as written");
  json::Value short_reply = tiny_spec().to_json();
  short_reply.set("output_tokens", jint(8));
  const std::optional<ApiError> refused = error_of([&] { (void)spec_from_json(short_reply); });
  expect(refused && refused->http_status() == status::kBadRequest && std::string(refused->what()).find("at least 16") != std::string::npos,
         "spec: replies under 16 tokens are refused, saying why");
  json::Value unknown = tiny_spec().to_json();
  unknown.set("corpus_id", jstr("nope"));
  expect(error_of([&] { (void)spec_from_json(unknown); }).has_value(), "spec: an unknown corpus is refused");
  expect(spec_refusal(tiny_spec(), 512).has_value() && !spec_refusal(tiny_spec(), 0) && !spec_refusal(tiny_spec(), kStubContextTokens),
         "spec: refused for a model whose context is shorter than a depth; fine when it is not known");

  std::vector<std::string> names;
  for (const BenchPhase &p : phases_of(tiny_spec())) names.push_back(p.name);
  expect(names == std::vector<std::string>{"Decode", "Concurrency sweep", "Prefill by depth", "Decode at depth"}, "spec: phases follow the spec (the app's names)");
  BenchSpec one = tiny_spec();
  simple_of(one).streams = {1};
  simple_of(one).depths_tokens = {};
  expect(phases_of(one).size() == 1, "spec: one stream and no depths is decode alone");
  BenchSpec longer = tiny_spec();
  simple_of(longer).repeats = 5;
  ModelSpeed fast = assumed_speed();
  fast.decode_tps *= 10;
  fast.prefill_tps *= 10;
  const auto minutes = [](const BenchSpec &spec, const ModelSpeed &speed) { return estimate_of(spec, speed).minutes; };
  expect(minutes(longer, assumed_speed()) >= minutes(tiny_spec(), assumed_speed()) && minutes(longer, fast) <= minutes(longer, assumed_speed()) &&
             minutes(tiny_spec(), fast) >= 1 && estimate_of(tiny_spec(), assumed_speed()).unestimated.empty(),
         "estimate: more repeats take longer, a faster model less, never under a minute; a simple spec is estimated whole");
  expect(bench_corpora().size() >= 2 && find_corpus("engine") && !find_corpus("engine")->hash.empty(), "corpora: the embedded sets with their hashes");

  BenchPresetStore store(scratch_dir("presets").string());
  expect(store.all().size() == 2 && store.find("builtin:quick") && store.find("builtin:full"), "presets: quick and full are built in");
  const BenchPreset mine = store.create("Long agents", tiny_spec());
  expect(mine.id == "user:long-agents" && store.find(mine.id)->spec.documents()->output_tokens == 16, "presets: a new one is kept under its name");
  const std::optional<ApiError> taken = error_of([&] { (void)store.create("Long agents", tiny_spec()); });
  expect(taken && taken->code() == "exists", "presets: a name in use -> 409 exists");
  const std::optional<ApiError> builtin = error_of([&] { (void)store.update("builtin:quick", "Quick", tiny_spec()); });
  const std::optional<ApiError> builtin_gone = error_of([&] { store.remove("builtin:full"); });
  expect(builtin && builtin->code() == "read_only" && builtin_gone && builtin_gone->code() == "read_only", "presets: built-in ones are read only");
  (void)store.update(mine.id, "Long agents 2", one);
  expect(store.find(mine.id)->name == "Long agents 2" && std::get<SimpleForm>(store.find(mine.id)->spec.form).streams.size() == 1, "presets: an update keeps the id");
  const std::optional<ApiError> renamed_to_builtin = error_of([&] { (void)store.update(mine.id, "Quick", one); });
  expect(renamed_to_builtin && renamed_to_builtin->code() == "exists", "presets: names are unique over built-in ones too");
  store.remove(mine.id);
  expect(!store.find(mine.id) && store.all().size() == 2, "presets: a deleted one is gone");
}

// ---- the scenario form: steps of the bench's scenarios

json::Value steps_spec_json(std::string_view steps) { return parsed(R"({"corpus_id":"engine","steps":)" + std::string(steps) + "}"); }

std::string refusal_text(const json::Value &spec) {
  const std::optional<ApiError> e = error_of([&] { (void)spec_from_json(spec); });
  return e && e->http_status() == status::kBadRequest ? std::string(e->what()) : std::string("(accepted)");
}

bool has_text(const std::string &text, std::string_view part) { return text.find(part) != std::string::npos; }

void test_options_list_the_bench() {
  const json::Value scenarios = scenarios_json();
  const auto all = bench::all_scenarios();
  bool every = scenarios.arr.size() == all.size();
  for (size_t i = 0; every && i < all.size(); ++i) {
    const json::Value &s = scenarios.arr[i];
    const json::Value *params = s.get_array("params");
    every = string_at(s, "id") == all[i]->id() && string_at(s, "title") == all[i]->title() && string_at(s, "about") == all[i]->about() && params &&
            params->arr.size() == all[i]->params().size();
    for (size_t k = 0; every && k < all[i]->params().size(); ++k)
      every = string_at(params->arr[k], "key") == all[i]->params()[k].key && string_at(params->arr[k], "default") == all[i]->params()[k].fallback &&
              string_at(params->arr[k], "about") == all[i]->params()[k].about && string_at(params->arr[k], "form").has_value() &&
              bool_at(params->arr[k], "whole") == (form_of(all[i]->params()[k]) != ParamForm::text && all[i]->params()[k].kind == bench::ParamKind::whole);
  }
  expect(every, "options: every scenario of the bench with its title, about and every parameter (key, default, about, form, whole)");
  const json::Value suites = suites_json();
  bool suites_match = suites.arr.size() == bench::suites().size();
  for (size_t i = 0; suites_match && i < bench::suites().size(); ++i)
    suites_match = string_at(suites.arr[i], "id") == bench::suites()[i].id && suites.arr[i].get_array("steps")->arr.size() == bench::suites()[i].steps.size() &&
                   int_at(suites.arr[i], "minutes") == bench::suites()[i].minutes;
  expect(suites_match, "options: every suite with its steps and minutes");
  const bench::Scenario *decode = find_scenario("decode");
  const bench::Scenario *prefill = find_scenario("prefill");
  const bench::Scenario *agents = find_scenario("long-agents");
  expect(decode && prefill && agents && form_of(decode->params()[1]) == ParamForm::number && form_of(prefill->params()[0]) == ParamForm::numbers &&
             form_of(agents->params()[1]) == ParamForm::text,
         "options: a parameter's form follows its default (2: a number, 2000,8000: numbers, auto: text)");
  bool lengths_declared = true;
  for (const ContextLength &c : context_lengths()) {
    const bench::Scenario *s = find_scenario(c.scenario);
    const auto declared = [&](std::string_view key) { return key.empty() || (s && std::ranges::any_of(s->params(), [&](const bench::ParamSpec &p) { return p.key == key; })); };
    lengths_declared = lengths_declared && declared(c.key) && declared(c.added_key);
  }
  expect(lengths_declared, "refusal: every context-length parameter it reads is one its scenario declares");
  bool counts_declared = true;
  for (const StreamCount &c : stream_counts()) {
    const bench::Scenario *s = find_scenario(c.scenario);
    counts_declared = counts_declared && s && std::ranges::any_of(s->params(), [&](const bench::ParamSpec &p) { return p.key == c.key && form_of(p) != ParamForm::text; });
  }
  expect(counts_declared, "streams: every stream-count parameter it reads is a number its scenario declares");
}

void test_peak_streams() {
  const auto peak = [](std::string_view steps) { return peak_streams(spec_from_json(steps_spec_json(steps))); };
  expect(peak_streams(tiny_spec()) == 2, "streams: a simple spec's most streams is its largest stream count");
  expect(peak(R"([{"scenario":"decode"},{"scenario":"prefill"}])") == 1, "streams: scenarios that send one request at a time hold one");
  expect(peak(R"([{"scenario":"concurrency","params":{"levels":"1,8,16"}}])") == 16 && peak(R"([{"scenario":"concurrency"}])") == 16,
         "streams: the largest of a list, defaults included");
  expect(peak(R"([{"scenario":"late-arrival","params":{"streams":"4,8"}}])") == 9 && peak(R"([{"scenario":"mixed","params":{"short_streams":"3"}}])") == 4 &&
             peak(R"([{"scenario":"prefill-decode","params":{"decoders":"5"}}])") == 6,
         "streams: the request that runs beside the streams counts too");
  expect(peak(R"([{"scenario":"decode"},{"scenario":"chat-sessions","params":{"users":"4,32"}},{"scenario":"long-agents","params":{"agents":"2"}}])") == 32 &&
             peak(R"([{"scenario":"burst","params":{"requests":"12"}}])") == 12 && peak(R"([{"scenario":"arrivals"}])") == 1,
         "streams: the most over the steps; an open-loop rate holds no fixed number");
}

void test_scenario_steps() {
  const json::Value written =
      steps_spec_json(R"([{"scenario":"decode","params":{"passes":"1","categories":"code"}},{"scenario":"prefill","params":{"depths":"1024,4096"}},)"
                      R"({"scenario":"needle","params":{}},{"scenario":"decode","params":{"passes":3}}])");
  const BenchSpec spec = spec_from_json(written);
  const auto *form = std::get_if<ScenarioForm>(&spec.form);
  expect(form && form->steps.size() == 4 && !form->documents && form->steps[3].params.text("passes") == "3",
         "steps: a spec with steps reads as the scenario form; a number value is kept as written, the bench's own prompts without lengths");
  expect(json::dump(spec_from_json(spec.to_json()).to_json()) == json::dump(spec.to_json()) && !spec.to_json().get("prompt_tokens"), "steps: a steps spec round-trips");

  std::vector<std::string> names;
  for (const BenchPhase &p : phases_of(spec)) names.push_back(p.name + "/" + std::to_string(p.units));
  expect(names.size() == 4 && names[0] == std::string(find_scenario("decode")->title()) + "/1" && names[2] == std::string(find_scenario("needle")->title()) + "/1",
         "steps: one phase per step, named by its scenario's title");
  const Estimate e = estimate_of(spec, assumed_speed());
  expect(e.minutes >= 1 && e.unestimated == std::vector<std::string>{"needle"}, "estimate: decode and prefill have a model; needle is listed, once");

  const std::string unknown = refusal_text(steps_spec_json(R"([{"scenario":"nope"}])"));
  expect(has_text(unknown, "spec.steps[0].scenario \"nope\"") && has_text(unknown, "decode, concurrency, prefill"), "steps: an unknown scenario -> 400 naming it and listing the scenarios");
  const std::string key = refusal_text(steps_spec_json(R"([{"scenario":"prefill","params":{"depth":"8000"}}])"));
  expect(has_text(key, "prefill has no parameter \"depth\"") && has_text(key, "depths, kinds, runs, warmup, reply_tokens"),
         "steps: an unknown parameter -> 400 naming it and listing the scenario's");
  const std::string number = refusal_text(steps_spec_json(R"([{"scenario":"decode","params":{"passes":"two"}}])"));
  const std::string numbers = refusal_text(steps_spec_json(R"([{"scenario":"concurrency","params":{"levels":"1,x"}}])"));
  const std::string negative = refusal_text(steps_spec_json(R"([{"scenario":"decode","params":{"passes":"-1"}}])"));
  expect(has_text(number, "parameter passes") && has_text(number, "for example 2") && has_text(numbers, "parameter levels") && has_text(negative, "0 or more"),
         "steps: a value not of its parameter's form -> 400 naming the key and an example");
  const std::string fraction = refusal_text(steps_spec_json(R"([{"scenario":"decode","params":{"passes":"2.5"}}])"));
  const std::string fractions = refusal_text(steps_spec_json(R"([{"scenario":"prefill","params":{"depths":"1000,2.5"}}])"));
  const std::string fractional_depth = refusal_text(steps_spec_json(R"([{"scenario":"long-agents","params":{"depth":"2.5"}}])"));
  expect(has_text(fraction, "parameter passes: \"2.5\" is not a whole number") && has_text(fraction, "enter a whole number, for example 2") && has_text(fractions, "parameter depths") &&
             has_text(fractions, "whole numbers separated by commas") && has_text(fractional_depth, "parameter depth"),
         "steps: a fraction where the parameter counts things (passes, depths, an auto-or-number depth) -> 400 when saved, not when the run starts");
  expect(refusal_text(steps_spec_json(R"([{"scenario":"chat-sessions","params":{"think_s":"1.5","slo_pct":"99.5"}}])")) == "(accepted)" &&
             refusal_text(steps_spec_json(R"([{"scenario":"long-agents","params":{"depth":"auto","pool_pct":"62.5"}}])")) == "(accepted)",
         "steps: a rate, a duration or a percentage takes a fraction");
  const std::string checked = refusal_text(steps_spec_json(R"([{"scenario":"decode","params":{"weights":"nope:1"}}])"));
  expect(has_text(checked, "spec.steps[0] (decode): decode.weights"), "steps: the scenario's own check refuses a value -> 400 with its message");
  expect(has_text(refusal_text(steps_spec_json(R"([{"scenario":"decode","params":{"passes":""}}])")), "leave it out to use its default, 2") &&
             refusal_text(steps_spec_json(R"([{"scenario":"decode","params":{"categories":""}}])")) == "(accepted)",
         "steps: an empty value is refused where the default is not empty");
  json::Value both = steps_spec_json(R"([{"scenario":"decode"}])");
  both.set("streams", parsed("[1]"));
  json::Value half = steps_spec_json(R"([{"scenario":"decode"}])");
  half.set("prompt_tokens", jint(64));
  expect(has_text(refusal_text(both), "spec.steps replaces spec.streams") && has_text(refusal_text(half), "go together") &&
             has_text(refusal_text(steps_spec_json("[]")), "Add at least one scenario"),
         "steps: steps with the simple form's fields, half the document lengths or no step -> 400");

  // The simple form turned into steps (as the app's editor does) runs the same phases and takes the same time.
  BenchSpec as_steps{.corpus_id = "engine", .form = ScenarioForm{.steps = {}, .documents = tiny_spec().documents()}};
  for (const BenchPhase &p : phases_of(tiny_spec())) std::get<ScenarioForm>(as_steps.form).steps.push_back(p.step);
  const BenchSpec converted = spec_from_json(as_steps.to_json());
  bool same_steps = phases_of(converted).size() == phases_of(tiny_spec()).size();
  for (size_t i = 0; same_steps && i < phases_of(tiny_spec()).size(); ++i)
    same_steps = json::dump(step_to_json(phases_of(converted)[i].step)) == json::dump(step_to_json(phases_of(tiny_spec())[i].step));
  expect(same_steps && converted.documents() && converted.documents()->prompt_tokens == 64 &&
             estimate_of(converted, assumed_speed()).minutes == estimate_of(tiny_spec(), assumed_speed()).minutes,
         "steps: a simple spec as steps with its documents keeps its steps, prompts and estimate");

  // Context: a single length past it is refused; of a list, only when none fits; "auto" is never refused.
  const auto refusal = [](std::string_view steps, int64_t max_context) { return spec_refusal(spec_from_json(steps_spec_json(steps)), max_context); };
  const std::optional<std::string> mixed = refusal(R"([{"scenario":"mixed","params":{"depth":"20000"}}])", 16384);
  expect(mixed && has_text(*mixed, "mixed: depth 20,000 with reply_tokens 400 is more than this model supports (16,384)"), "refusal: a step's document past the context");
  expect(!refusal(R"([{"scenario":"prefill","params":{"depths":"1024,250000"}}])", 16384) && refusal(R"([{"scenario":"prefill","params":{"depths":"250000"}}])", 16384) &&
             !refusal(R"([{"scenario":"long-agents"}])", 16384) && !refusal(R"([{"scenario":"mixed"}])", 0),
         "refusal: a depth list only when none fits; auto and an unknown context never");

  // A preset file of the simple form, written before steps existed, reads and writes back byte for byte.
  const std::string old_spec = R"({"corpus_id":"engine","streams":[1,4],"prompt_tokens":2048,"output_tokens":256,"depths_tokens":[8192],"repeats":2})";
  const fs::path dir = scratch_dir("old-presets");
  write_file(dir / "old.json", R"({"format":"xenithium.bench-preset/1","name":"Old","spec":)" + old_spec + "}");
  BenchPresetStore store(dir.string());
  const std::optional<BenchPreset> old = store.find("user:old");
  expect(old && json::dump(old->spec.to_json()) == old_spec && std::holds_alternative<SimpleForm>(old->spec.form),
         "presets: an old simple preset loads unchanged and stays simple");
}

json::Value config_of(const std::map<std::string, std::string> &file_values) {
  json::Value list = jarr();
  for (const auto &[k, v] : file_values) list.push(jobj({{"key", jstr(k)}, {"value", jstr(v)}, {"source", jstr("file")}, {"resolved", jstr(v)}}));
  list.push(jobj({{"key", jstr("XEN_PORT")}, {"value", jstr("8000")}, {"source", jstr("default")}, {"resolved", jstr("8000")}}));
  return jobj({{"schema", jstr("xenithium.config/1")}, {"model", jobj({{"id", jstr("m")}, {"weights_id", jstr("w-1")}})}, {"settings", list}});
}

void test_record_import_export() {
  const bench::Run run = bench::mock_run(150);
  RunContext ctx;
  ctx.id = 7;
  ctx.name = "Current settings";
  ctx.model_id = "m";
  ctx.bench_name = "Quick";
  ctx.spec = tiny_spec();
  ctx.server_config = config_of({{"XEN_SLOTS", "8"}});
  ctx.served.exact = true;
  ctx.served.cards = 2;
  ctx.served.gpu = "Arc Pro B70";
  ctx.decode_span.accepted_per_step = 1.25;
  ctx.bands = parsed(R"([{"streams":1,"low_ratio":1.1,"high_ratio":1.3}])");
  const json::Value record = record_of_run(run, ctx);
  const json::Value summary = run_summary(record);
  const json::Value *results = summary.get_object("results");
  const json::Value *settings = summary.get_object("settings");
  const json::Value *streams = results ? results->get_array("streams") : nullptr;
  expect(string_at(record, "format") == kBenchFormat && string_at(record, "tool") == "xenithium-bench" && record.get_object("server_config"),
         "record: the bench library's run file plus format and server_config");
  expect(settings && string_at(*settings, "XEN_SLOTS") == "8" && !settings->get("XEN_PORT") && !settings->get("XEN_ADMIN_TOKEN"),
         "record: settings are the config endpoint's non-default ones");
  expect(streams && !streams->arr.empty() && number_at(*results, "accepted_per_step") == 1.25 && bool_at(summary, "exact") == true &&
             string_at(*summary.get_object("model"), "weights_id") == "w-1",
         "record: results, acceptance, exactness and the weights id from the engine");
  expect(measured_run(record).has_value(), "record: the stored file reads back as a bench run (report, compare)");

  BenchRunStore runs(scratch_dir("runs").string());
  const int64_t id = runs.reserve_id();
  json::Value own = record;
  own.set("id", jint(id));
  runs.save(own);
  expect(runs.summaries(std::nullopt).size() == 1 && runs.summaries(std::string("m")).size() == 1 && runs.summaries(std::string("other")).empty(),
         "store: runs listed, by model");
  const json::Value bands = runs.bands("m");
  expect(int_at(bands, "run_id") == id && bands.get_array("bands")->arr.size() == 1, "bands: from the newest run measured here");

  BenchRunStore speeds(scratch_dir("speeds").string());
  json::Value end_to_end = record;
  end_to_end.set("id", jint(speeds.reserve_id()));
  speeds.save(end_to_end);
  expect(speeds.speed_of("m").decode_tps_by_streams.empty(), "speed: an end-to-end rate is not a decode rate: a run without the server's decode rate teaches none");
  json::Value with_decode = record;
  with_decode.set("id", jint(speeds.reserve_id()));
  with_decode.set("results", jobj({{"streams", parsed(R"([{"streams":2,"all_tok_s":300,"per_stream_tok_s":180,"decode_tok_s":340}])")}}));
  speeds.save(with_decode);
  expect(speeds.speed_of("m").decode_tps_by_streams == std::map<int64_t, double>{{2, 340}}, "speed: a run's decode rate at each stream count, from its newest run");

  // The electricity price of 1M output tokens: 0.5 tokens per joule is 2,000,000 J = 0.5556 kWh, at 0.18 a kWh.
  bench::Run powered = run;
  for (bench::ScenarioResult &s : powered.scenarios)
    if (s.id == "decode" && !s.rows.empty()) s.rows.front().metric(std::string(bench::metric::kEfficiency), "tok/J", bench::Better::higher).samples = {0.5};
  RunContext priced = ctx;
  priced.price_per_kwh = 0.18;
  const auto energy_cost = [](const json::Value &file) { return number_at(*file.get_object("results"), "energy_cost_per_1m_output"); };
  const std::optional<double> cost = energy_cost(record_of_run(powered, priced));
  expect(cost && std::abs(*cost - 0.1) < 1e-6 && !energy_cost(record_of_run(powered, ctx)) && !energy_cost(record_of_run(run, priced)),
         "record: the energy cost of 1M output tokens from the power reading and the tariff's price; none without either");

  const json::Value exported = *runs.record(id);
  const json::Value back = runs.import(exported, "run-1.bench.json");
  const json::Value *back_results = back.get_object("results");
  expect(bool_at(back, "imported") == true && string_at(back, "file_name") == "run-1.bench.json" && int_at(back, "id") != id && back_results &&
             json::dump(*back_results) == json::dump(*results),
         "import: an export comes back as a new imported run with the same results");
  expect(int_at(runs.bands("m"), "run_id") == id, "bands: an imported run (another machine's) teaches none");

  std::string text = bench::to_json(run);
  const json::Value plain = runs.import(parsed(text), "results.json");
  const json::Value *plain_settings = plain.get_object("settings");
  expect(string_at(*plain.get_object("model"), "id") == "m" && plain.get("bench")->is_null() && bool_at(plain, "exact") == false && plain_settings &&
             plain_settings->obj.empty() && int_at(plain, "finished_at_ms").value_or(0) > 0,
         "import: a run file of blueshift-bench without server_config gets a summary from its own data");
  json::Value with_config = parsed(text);
  with_config.set("server_config", config_of({{"XEN_KV", "int8"}}));
  const json::Value configured = runs.import(with_config, "results.json");
  expect(string_at(*configured.get_object("settings"), "XEN_KV") == "int8" && string_at(*configured.get_object("model"), "weights_id") == "w-1",
         "import: ... and with server_config its settings and weights id");
  const std::optional<ApiError> junk = error_of([&] { (void)runs.import(parsed(R"({"hello":1})"), "notes.json"); });
  expect(junk && junk->http_status() == status::kBadRequest && std::string(junk->what()).find("notes.json") != std::string::npos, "import: anything else -> 400 naming the file");
  json::Value summary_only = run_summary(record);
  summary_only.set("format", jstr(kBenchFormat));
  const json::Value lean = runs.import(summary_only, "lean.json");
  expect(!measured_run(*runs.record(*int_at(lean, "id"))), "import: a summary without measurements is kept, without a report");
  expect(runs.summaries(std::nullopt).size() == 5, "store: every import is listed");
}

void test_band_recorder() {
  EventHub hub;
  BandRecorder bands(hub);
  for (int i = 0; i < 6; ++i) {
    hub.publish_engine("tick", R"({"step_ms":{"p50":10,"p95":12},"decode_floor_ms":8,"queue":{"running":4}})");
    hub.publish_engine("tick", R"({"step_ms":{"p50":12,"p95":12},"decode_floor_ms":8,"queue":{"running":1}})");
  }
  hub.publish_engine("tick", R"({"step_ms":null,"decode_floor_ms":8,"queue":{"running":0}})");
  hub.publish_engine("tick", R"({"step_ms":{"p50":30},"decode_floor_ms":null,"queue":{"running":16}})");
  const json::Value b = bands.bands();
  expect(b.arr.size() == 2 && int_at(b.arr[0], "streams") == 1 && number_at(b.arr[0], "low_ratio") == 1.5 && number_at(b.arr[1], "high_ratio") == 1.25,
         "bands: step over floor per stream count; ticks without steps or a floor teach nothing");

  // The engine's whole tick (docs/engine-endpoints.md) once it computes its floor: a fraction of a millisecond too.
  EventHub engine_hub;
  BandRecorder engine_bands(engine_hub);
  const std::string tick = R"({"schema":"xenithium.tick/1","t_ms":1795447800000,"interval_ms":500,"step_ms":{"p50":11.4,"p95":13.0},)"
                           R"("decode_floor_ms":8.9,"tokens_per_step":2.31,"gen_tok_s":1690.0,"loop_s":{"prefill":0.09,"restore":0.002,"decode":0.36,"idle":0.048},)"
                           R"("kv":{"pool_tokens":524288,"used_tokens":319812,"lent_tokens":null},"queue":{"running":9,"waiting":0,"limit":64},"slots":[]})";
  for (size_t i = 0; i < BandRecorder::kMinTicks; ++i) engine_hub.publish_engine("tick", tick);
  const json::Value real = engine_bands.bands();
  expect(real.arr.size() == 1 && int_at(real.arr[0], "streams") == 9 && number_at(real.arr[0], "low_ratio") == 1.28 && number_at(real.arr[0], "high_ratio") == 1.28,
         "bands: the engine's tick with a real floor fills the band of its stream count");
}

// ---- the Lab's dimensions

void test_lab_dimensions() {
  const Catalog catalog = library_catalog();
  for (const std::string_view arch : {std::string_view(), std::string_view("qwen38")}) {
    std::vector<std::string> keys;
    for (const LabDimension &d : lab_dimensions(catalog, arch)) keys.push_back(d.key);
    const auto offered = [&keys](std::string_view key) { return std::ranges::find(keys, key) != keys.end(); };
    expect(offered("XEN_KV") && !offered("XEN_EMU_CARD") && !offered("XEN_LAUNCH_PROFILE"),
           "lab: " + std::string(arch.empty() ? "an unknown arch" : arch) + " is offered the KV precision, never the settings that emulate other cards");
  }
}

// ---- end to end: the console, a fake start script, the stub engine

ConsoleOptions options_in(const fs::path &dir) {
  ConsoleOptions o;
  o.paths = {.root = (dir / "root").string(),
             .models_dir = (dir / "models").string(),
             .model_envs_dir = (dir / "envs").string(),
             .state_dir = (dir / "root/build/launch").string(),
             .console_dir = (dir / "envs/console").string()};
  o.bind = Bind{.host = "127.0.0.1", .port = 0, .loopback = true};
  fs::create_directories(o.paths.state_dir);
  return o;
}

struct Rig {
  fs::path dir = scratch_dir("e2e");
  int engine_port = free_port();
  Rig() {
    write_file(dir / "root/scripts/start-server.sh",
               "# The console bench test's start script: the stub engine on the settings' port.\n"
               "port=$(sed -n 's/^XEN_PORT=//p' \"$SERVE_ENV\")\n"
               "cp \"$SERVE_ENV\" \"$SERVE_ENV.served\"\n"
               "exec \"$CONSOLE_BENCH_TEST_STUB\" --stub-engine \"$port\" \"$SERVE_ENV.served\"\n");
    write_file(dir / "models/stubmodel/config.json", R"({"model_type":"console_test"})");
    write_file(dir / "envs/stubmodel.env", "XEN_MODEL=" + (dir / "models/stubmodel").string() + "\nXEN_STUB=1\nXEN_HOST=127.0.0.1\nXEN_PORT=" + std::to_string(engine_port) + "\n");
  }
};

// Collects a console's events until `want` is among them.
struct EventLog {
  Console &c;
  std::shared_ptr<Subscriber> sub = c.events.subscribe();
  std::string frames{};
  ~EventLog() { c.events.unsubscribe(sub); }
  bool wait_for_text(const std::string &want, std::chrono::seconds limit) {
    return wait_for(
        [&] {
          for (const std::string &f : sub->take(std::chrono::milliseconds(20))) frames += f;
          return frames.find(want) != std::string::npos;
        },
        limit);
  }
};

int64_t pid_of(Console &c) { return int_at(c.server.info(), "pid").value_or(0); }

void test_runs_end_to_end(const std::string &self) {
  if (!find_servers().empty()) {
    std::printf("[SKIP] end to end: a blueshift-server runs on this machine; the console would find it\n");
    return;
  }
  Rig rig;
  setenv("CONSOLE_BENCH_TEST_STUB", self.c_str(), 1);
  // Replies of a millisecond per update: requests overlap the engine's ticks, which the bands are learned from.
  setenv("CONSOLE_BENCH_TEST_DELAY_MS", "1", 1);
  Console c(options_in(rig.dir));
  HttpServer http([&c](const http::Request &q, const Peer &p, Response &r) { c.handle(q, p, r); });
  http.start("127.0.0.1", 0);
  const int port = http.port();
  c.start();
  const auto state = [&c] { return std::string(name_of(c.server.state())); };
  expect(fetch(port, "POST", "/api/server/launch", R"({"model_id":"stubmodel"})").status == status::kAccepted && wait_for([&] { return state() == "serving"; }, std::chrono::seconds(20)),
         "e2e: the stub engine serves");
  const int64_t first_pid = pid_of(c);

  const json::Value options = fetch(port, "GET", "/api/bench/options").json();
  expect(options.get_array("corpora") && options.get_array("corpora")->arr.size() >= 2 && options.get_array("scenarios") &&
             options.get_array("scenarios")->arr.size() == bench_scenarios().size() && options.get_array("suites") &&
             options.get_array("suites")->arr.size() == bench::suites().size(),
         "bench: GET /api/bench/options lists the corpora, the scenarios and the suites");
  const Reply created = fetch(port, "POST", "/api/bench/presets", json::dump(jobj({{"name", jstr("Tiny")}, {"spec", tiny_spec().to_json()}})));
  expect(created.status == status::kCreated && string_at(created.json(), "id") == "user:tiny" && int_at(created.json(), "minutes").value_or(0) >= 1, "bench: POST /api/bench/presets -> 201");
  expect(fetch(port, "DELETE", "/api/bench/presets/builtin:quick").error_code() == "read_only", "bench: a built-in preset cannot be deleted");
  const json::Value listed = fetch(port, "GET", "/api/bench/presets?model_id=stubmodel").json();
  expect(listed.get_array("presets") && listed.get_array("presets")->arr.size() == 3 && string_at(listed.get_array("presets")->arr[0], "id") == "builtin:quick",
         "bench: presets listed, built-in first, with minutes");
  expect(int_at(fetch(port, "POST", "/api/bench/estimate", json::dump(jobj({{"model_id", jstr("stubmodel")}, {"spec", tiny_spec().to_json()}}))).json(), "minutes").value_or(0) >= 1,
         "bench: POST /api/bench/estimate answers minutes");

  // A run of the current settings: on the server as it is.
  EventLog events{c};
  const Reply started = fetch(port, "POST", "/api/bench/runs", R"({"model_id":"stubmodel","preset_id":null,"bench_preset_id":"user:tiny"})");
  const int64_t run_id = int_at(started.json(), "run_id").value_or(0);
  expect(started.status == status::kAccepted && run_id == 1, "bench: POST /api/bench/runs -> 202 with the run id");
  const Reply launch_busy = fetch(port, "POST", "/api/server/stop", "{}");
  const Reply second = fetch(port, "POST", "/api/bench/runs", R"({"model_id":"stubmodel","bench_preset_id":"user:tiny"})");
  expect(launch_busy.status == status::kConflict && launch_busy.error_code() == "busy" && second.error_code() == "busy",
         "lease: while a run holds the server, a stop and a second run -> 409 busy");
  const bool done = events.wait_for_text(R"("run_id":1,"state":"done")", std::chrono::seconds(90));
  expect(done && events.frames.find(R"("phase":"Concurrency sweep")") != std::string::npos && events.frames.find(R"("phase":"Decode at depth")") != std::string::npos,
         "bench: progress events by phase, then done");
  const json::Value runs = fetch(port, "GET", "/api/bench/runs?model_id=stubmodel").json();
  const json::Value *list = runs.get_array("runs");
  const json::Value run = list && !list->arr.empty() ? list->arr[0] : json::Value();
  const json::Value *results = run.get_object("results");
  const json::Value *streams = results ? results->get_array("streams") : nullptr;
  expect(streams && streams->arr.size() == 2 && number_at(streams->arr[1], "all_tok_s").value_or(0) > 0 && number_at(*results, "tokens_per_step") == 2.0 &&
             number_at(*results, "accepted_per_step") == 1.0 && streams->arr[1].get("decode_tok_s") != nullptr &&
             number_at(*results, "ttft_p95_s").value_or(0) > 0,
         "bench: the run's tok/s at 1 and 2 streams (with the server's decode rate, null when it has no counters), tokens and drafts accepted per step from the engine's counters, the decode step's TTFT over its document prompts");
  expect(run.get_object("settings") && string_at(*run.get_object("settings"), "XEN_STUB") == "1" && int_at(*run.get_object("bench"), "prompt_tokens") == 64 &&
             bool_at(run, "exact") == true && string_at(*run.get_object("machine"), "gpu") == "Arc Pro B70" && string_at(run, "name") == "Current settings",
         "bench: settings from the config endpoint, the work, exactness and the cards recorded");
  expect(pid_of(c) == first_pid && state() == "serving", "bench: the current settings ran on the server as it was (no relaunch)");
  const std::string logs = fetch(port, "GET", "/api/logs?limit=500").body;
  expect(logs.find(R"("source":"bench")") != std::string::npos && logs.find("concurrency: 2 streams done") != std::string::npos, "bench: its lines are in the log");
  const json::Value bands = fetch(port, "GET", "/api/bands?model_id=stubmodel").json();
  const bool learned = int_at(bands, "run_id") == run_id && bands.get_array("bands") && !bands.get_array("bands")->arr.empty() &&
                       number_at(bands.get_array("bands")->arr[0], "low_ratio") == kStubStepMs / kStubFloorMs;
  expect(learned, "bands: learned from the run's ticks (step over the floor)");
  if (!learned) std::printf("  /api/bands answered %s\n", json::dump(bands).c_str());
  expect(fs::exists(rig.dir / "envs/console/bench/runs/1/results.json"), "bench: the run is kept under models/console/bench/runs/<id>/results.json");

  // Export, import, report.
  const Reply exported = fetch(port, "GET", "/api/bench/runs/1/export.json");
  const json::Value file = exported.json();
  expect(exported.status == status::kOk && string_at(file, "format") == "xenithium.bench/1" && file.get_object("server_config") && file.get_array("scenarios"),
         "export: xenithium.bench/1 with server_config and every scenario");
  const Reply imported = fetch(port, "POST", "/api/bench/import", json::dump(jobj({{"file_name", jstr("run-1.bench.json")}, {"content", file}})));
  expect(imported.status == status::kCreated && int_at(imported.json(), "id") == 2 && bool_at(imported.json(), "imported") == true &&
             json::dump(*imported.json().get_object("results")) == json::dump(*results),
         "import: the export comes back as run 2 with the same results");
  expect(fetch(port, "POST", "/api/bench/import", R"({"file_name":"x.json","content":{"a":1}})").status == status::kBadRequest, "import: not a result -> 400");
  const Reply report = fetch(port, "GET", "/api/bench/runs/1/report.html?against=2");
  expect(report.status == status::kOk && report.body.find("<html") != std::string::npos && report.body.find("Run 1 against run 2") != std::string::npos,
         "report: the bench library's page with the comparison");
  expect(fetch(port, "GET", "/api/bench/runs/99/report.html").status == status::kNotFound, "report: an unknown run -> 404");

  // A settings preset: relaunched with its settings, then put back.
  c.set_preset_source([](const std::string &model_id, const std::string &id) -> std::optional<PresetSettings> {
    if (model_id != "stubmodel" || id != "user:wide") return std::nullopt;
    return PresetSettings{.name = "Wide", .values = {{"XEN_SLOTS", "6"}}};  // the default is 4
  });
  expect(fetch(port, "POST", "/api/bench/runs", R"({"model_id":"stubmodel","preset_id":"user:missing","bench_preset_id":"user:tiny"})").status == status::kNotFound,
         "bench: an unknown settings preset -> 404 before the server is touched");
  const Reply preset_run = fetch(port, "POST", "/api/bench/runs", R"({"model_id":"stubmodel","preset_id":"user:wide","bench_preset_id":"user:tiny"})");
  const int64_t preset_run_id = int_at(preset_run.json(), "run_id").value_or(0);
  expect(preset_run.status == status::kAccepted && events.wait_for_text(R"("run_id":)" + std::to_string(preset_run_id) + R"(,"state":"done")", std::chrono::seconds(120)),
         "bench: a run of a settings preset finishes");
  const json::Value preset_runs = fetch(port, "GET", "/api/bench/runs?model_id=stubmodel").json();
  const json::Value newest = preset_runs.get_array("runs")->arr[0];
  expect(string_at(*newest.get_object("settings"), "XEN_SLOTS") == "6" && string_at(newest, "preset") == "Wide", "bench: it ran with the preset's settings (the config endpoint says so)");
  const bool put_back = wait_for([&] { return state() == "serving" && pid_of(c) != first_pid; }, std::chrono::seconds(20)) &&
                        read_file(rig.dir / "root/build/launch/launch.env.served").find("XEN_SLOTS=4") != std::string::npos;
  expect(put_back, "bench: the server was put back with the saved settings");
  if (!put_back) std::printf("  the console's log:\n%s\n", fetch(port, "GET", "/api/logs?limit=60").body.c_str());

  // Cancel: a long run stopped at its next step; nothing kept.
  BenchSpec slow = tiny_spec();
  simple_of(slow).repeats = 20;
  simple_of(slow).documents.output_tokens = 256;  // 128 updates of a millisecond: seconds of decode passes to cancel in
  simple_of(slow).depths_tokens = {};
  (void)fetch(port, "POST", "/api/bench/presets", json::dump(jobj({{"name", jstr("Slow")}, {"spec", slow.to_json()}})));
  const Reply long_run = fetch(port, "POST", "/api/bench/runs", R"({"model_id":"stubmodel","bench_preset_id":"user:slow"})");
  const int64_t long_id = int_at(long_run.json(), "run_id").value_or(0);
  events.wait_for_text(R"("run_id":)" + std::to_string(long_id) + R"(,"state":"running","phase":"Decode")", std::chrono::seconds(30));
  expect(fetch(port, "POST", "/api/bench/runs/" + std::to_string(long_id) + "/cancel", "{}").status == status::kAccepted, "cancel: -> 202");
  expect(events.wait_for_text(R"("run_id":)" + std::to_string(long_id) + R"(,"state":"cancelled")", std::chrono::seconds(60)), "cancel: the run ends cancelled");
  expect(fetch(port, "GET", "/api/bench/runs").json().get_array("runs")->arr.size() == 3 && !fs::exists(rig.dir / ("envs/console/bench/runs/" + std::to_string(long_id))),
         "cancel: nothing is kept of it");
  expect(fetch(port, "POST", "/api/bench/runs/" + std::to_string(long_id) + "/cancel", "{}").status == status::kNotFound, "cancel: a run that does not run -> 404");

  // A preset of chosen scenarios: one phase per step, the bench's own short prompts, the steps recorded.
  const json::Value steps_spec = steps_spec_json(R"([{"scenario":"decode","params":{"passes":"1","warmup":"0","categories":"code"}},)"
                                                 R"({"scenario":"deep-decode","params":{"depths":"1024","repeats":"0","reply_tokens":"16"}},{"scenario":"needle"}])");
  const json::Value estimated = fetch(port, "POST", "/api/bench/estimate", json::dump(jobj({{"model_id", jstr("stubmodel")}, {"spec", steps_spec}}))).json();
  expect(int_at(estimated, "minutes").value_or(0) >= 1 && estimated.get_array("unestimated") && estimated.get_array("unestimated")->arr.size() == 1 &&
             estimated.get_array("unestimated")->arr[0].str == "needle" && estimated.get("cannot_run") && estimated.get("cannot_run")->is_null() &&
             int_at(estimated, "peak_streams") == 1 && estimated.get_array("steps") && estimated.get_array("steps")->arr.size() == 3,
         "steps: POST /api/bench/estimate answers minutes, the scenarios not estimated, the steps and whether it runs on the model");
  json::Value without_needle = steps_spec;
  without_needle.get("steps")->arr.pop_back();
  const Reply steps_preset = fetch(port, "POST", "/api/bench/presets", json::dump(jobj({{"name", jstr("Chosen")}, {"spec", without_needle}})));
  expect(steps_preset.status == status::kCreated && steps_preset.json().get_object("spec")->get_array("steps"), "steps: a preset of steps is created");
  const Reply bad_step = fetch(port, "POST", "/api/bench/presets", json::dump(jobj({{"name", jstr("Bad")}, {"spec", steps_spec_json(R"([{"scenario":"decode","params":{"pases":"1"}}])")}})));
  expect(bad_step.status == status::kBadRequest && has_text(bad_step.body, "pases"), "steps: an unknown parameter -> 400 over HTTP");
  const Reply steps_run = fetch(port, "POST", "/api/bench/runs", R"({"model_id":"stubmodel","bench_preset_id":"user:chosen"})");
  const int64_t steps_id = int_at(steps_run.json(), "run_id").value_or(0);
  const bool steps_done = steps_run.status == status::kAccepted && events.wait_for_text(R"("run_id":)" + std::to_string(steps_id) + R"(,"state":"done")", std::chrono::seconds(120));
  expect(steps_done && has_text(events.frames, std::string(R"("phase":")") + std::string(find_scenario("deep-decode")->title()) + "\""),
         "steps: the run's phases are the steps, named by their scenarios' titles");
  const json::Value steps_runs = fetch(port, "GET", "/api/bench/runs?model_id=stubmodel").json();
  const json::Value *how = steps_runs.get_array("runs")->arr[0].get_object("bench");
  expect(how && how->get_array("steps") && how->get_array("steps")->arr.size() == 2 && how->get("prompt_tokens")->is_null() &&
             string_at(how->get_array("steps")->arr[1], "scenario") == "deep-decode",
         "steps: the run records its steps; prompt lengths are null for the bench's own prompts");

  // Lab: a candidate that changes some replies.
  const json::Value lab_options = fetch(port, "GET", "/api/lab/options?model_id=stubmodel").json();
  const json::Value *dims = lab_options.get_array("dimensions");
  const json::Value *kv = nullptr;
  if (dims)
    for (const json::Value &d : dims->arr)
      if (string_at(d, "key") == "XEN_KV") kv = &d;
  expect(kv && kv->get_array("values")->arr.size() >= 2 && lab_options.get_array("corpora"), "lab: options list the settings it varies (XEN_KV among them) and the corpora");
  if (kv) {
    const std::string v0 = kv->get_array("values")->arr[0].str;
    const std::string v1 = kv->get_array("values")->arr[1].str;
    expect(fetch(port, "POST", "/api/lab/experiments", json::dump(jobj({{"model_id", jstr("stubmodel")}, {"key", jstr("XEN_KV")}, {"baseline", jstr(v0)}, {"candidate", jstr(v0)}, {"corpus_id", jstr("engine")}})))
                   .status == status::kBadRequest,
           "lab: one value against itself -> 400");
    expect(fetch(port, "POST", "/api/lab/experiments", json::dump(jobj({{"model_id", jstr("stubmodel")}, {"key", jstr("XEN_MODEL")}, {"baseline", jstr("a")}, {"candidate", jstr("b")}, {"corpus_id", jstr("engine")}})))
                   .status == status::kBadRequest,
           "lab: a setting it does not vary -> 400");
    setenv("CONSOLE_BENCH_TEST_ALTER", ("XEN_KV=" + v1).c_str(), 1);
    const Reply lab = fetch(port, "POST", "/api/lab/experiments",
                            json::dump(jobj({{"model_id", jstr("stubmodel")}, {"key", jstr("XEN_KV")}, {"baseline", jstr(v0)}, {"candidate", jstr(v1)}, {"corpus_id", jstr("engine")}})));
    const std::string exp_id = string_at(lab.json(), "experiment_id").value_or("");
    expect(lab.status == status::kAccepted && exp_id == "exp-1", "lab: POST /api/lab/experiments -> 202 with its id");
    expect(fetch(port, "POST", "/api/server/launch", R"({"model_id":"stubmodel"})").error_code() == "busy", "lease: a launch during an experiment -> 409 busy");
    expect(events.wait_for_text(R"("experiment_id":"exp-1","state":"done")", std::chrono::seconds(120)), "lab: the experiment finishes");
    const json::Value exps = fetch(port, "GET", "/api/lab/experiments?model_id=stubmodel").json();
    const json::Value e = exps.get_array("experiments") && !exps.get_array("experiments")->arr.empty() ? exps.get_array("experiments")->arr[0] : json::Value();
    const json::Value *verdict = e.get_object("verdict");
    expect(verdict && string_at(*verdict, "exactness") == "over_limits" && string_at(*verdict, "title").value_or("").find("Output changed on") == 0 &&
               verdict->get_array("headline")->arr.size() == 4,
           "lab: a candidate that changes replies is said to change the output");
    expect(e.get_array("diverged") && !e.get_array("diverged")->arr.empty() && e.get_array("quality")->arr.size() == 2 && e.get_object("step") &&
               e.get_object("acceptance") && e.get_object("by_context"),
           "lab: the changed replies, the quality table, step, acceptance and speed by context");
    unsetenv("CONSOLE_BENCH_TEST_ALTER");
    const Reply same = fetch(port, "POST", "/api/lab/experiments",
                             json::dump(jobj({{"model_id", jstr("stubmodel")}, {"key", jstr("XEN_KV")}, {"baseline", jstr(v0)}, {"candidate", jstr(v1)}, {"corpus_id", jstr("engine")}})));
    expect(same.status == status::kAccepted && events.wait_for_text(R"("experiment_id":"exp-2","state":"done")", std::chrono::seconds(120)), "lab: a second experiment finishes");
    const json::Value exps2 = fetch(port, "GET", "/api/lab/experiments?model_id=stubmodel").json();
    const json::Value *v2 = exps2.get_array("experiments")->arr[0].get_object("verdict");
    expect(v2 && string_at(*v2, "exactness") == "identical" && int_at(*v2, "prompts_verified").value_or(0) > 0, "lab: identical replies are verified on every prompt");
    expect(fetch(port, "DELETE", "/api/lab/experiments/exp-1").status == status::kNoContent &&
               fetch(port, "GET", "/api/lab/experiments?model_id=stubmodel").json().get_array("experiments")->arr.size() == 1,
           "lab: DELETE removes an experiment");
  }
  expect(wait_for([&] { return state() == "serving"; }, std::chrono::seconds(20)), "lab: the server is put back afterwards");

  fetch(port, "POST", "/api/server/stop", "{}");
  wait_for([&] { return state() == "stopped"; }, std::chrono::seconds(15));
  c.stop();
  http.stop();
}

// A stats answer as the engine writes it: the counters, the decode step histogram and the listed draft positions.
json::Value stats_answer(int64_t generated, int64_t steps, int64_t drafts, int64_t accepted, const std::string &positions) {
  return jobj({{"schema", jstr("xenithium.stats/1")},
               {"counters", jobj({{"generation_tokens_total", jint(generated)},
                                  {"spec_decode_num_drafts_total", jint(drafts)},
                                  {"spec_decode_num_accepted_tokens_total", jint(accepted)}})},
               {"histograms", jobj({{"step_seconds", jobj({{"sum_s", jnum(static_cast<double>(steps) * kStubStepMs / 1000)}, {"count", jint(steps)}})}})},
               {"spec", jobj({{"positions", parsed(positions)}})}});
}

void test_stats_span() {
  // 1,000 steps of one stream: 2,650 tokens, 1,650 drafts accepted. The engine lists only two positions (the mean
  // row count of its drafts), which hold 1,000 of those acceptances: the deeper ones are in the totals only.
  const std::optional<StatsSnapshot> before = stats_snapshot(stats_answer(100, 40, 40, 50, R"([{"position":1,"drafted":40,"accepted":30},{"position":2,"drafted":40,"accepted":15}])"));
  const std::optional<StatsSnapshot> after =
      stats_snapshot(stats_answer(2750, 1040, 1040, 1700, R"([{"position":1,"drafted":1040,"accepted":730},{"position":2,"drafted":1040,"accepted":315}])"));
  const StatsSpan span = before && after ? stats_span(*before, *after) : StatsSpan{};
  expect(span.tokens_per_step && std::abs(*span.tokens_per_step - 2.65) < 1e-9 && span.accepted_per_step && std::abs(*span.accepted_per_step - 1.65) < 1e-9,
         "stats span: accepted drafts per step from the totals, so tokens per step is that plus the model's own token");
  expect(span.acceptance.size() == 2 && span.acceptance[0] && std::abs(*span.acceptance[0] - 0.7) < 1e-9 && span.acceptance[1] && std::abs(*span.acceptance[1] - 0.3) < 1e-9,
         "stats span: acceptance per listed position");
  const std::optional<StatsSnapshot> idle = stats_snapshot(stats_answer(2750, 1040, 1040, 1700, "[]"));
  expect(idle && !stats_span(*after, *idle).accepted_per_step && !stats_span(*after, *idle).tokens_per_step, "stats span: no step between two snapshots, nothing to say");
}

// A concurrency-only spec whose prompts and replies are the same size, so the estimate's seconds can be worked out.
BenchSpec sweep_spec() {
  return spec_from_json(parsed(R"({"corpus_id":"engine","prompt_tokens":1000,"output_tokens":100,"steps":)"
                               R"([{"scenario":"concurrency","params":{"levels":"1","requests":"10","warmup":"0"}}]})"));
}

void test_estimate_counts_prompt_reading_once() {
  constexpr double kSetupS = 15;  // the estimate's fixed set-up time
  ModelSpeed speed = assumed_speed();
  speed.decode_tps = 50;
  speed.prefill_tps = 1000;
  speed.decode_tps_by_streams = {{1, 80}};
  // 10 requests: each reads 1,000 prompt tokens at 1,000 tok/s and decodes 100 at 80 tok/s.
  expect(std::abs(estimate_of(sweep_spec(), speed).seconds - (kSetupS + 10 * (1.0 + 100.0 / 80))) < 1e-9,
         "estimate: a sweep level reads its prompts once and decodes at the measured decode rate");
  speed.prefill_tps = 2000;
  expect(std::abs(estimate_of(sweep_spec(), speed).seconds - (kSetupS + 10 * (0.5 + 100.0 / 80))) < 1e-9, "estimate: a faster prompt rate shortens the sweep by the prompt time, once");
  speed.decode_tps_by_streams.clear();
  expect(std::abs(estimate_of(sweep_spec(), speed).seconds - (kSetupS + 10 * (0.5 + 100.0 / 50))) < 1e-9,
         "estimate: without a measured decode rate one stream's rate stands in");
}

}  // namespace

int main(int argc, char **argv) {
  if (argc == 4 && std::string(argv[1]) == "--stub-engine") return run_stub_engine(std::atoi(argv[2]), argv[3]);
  setenv("XEN_ADMIN_TOKEN", "test-admin-token-0123456789", 1);
  unsetenv("XEN_CONSOLE_TOKEN");
  unsetenv("XEN_CONSOLE_AUTH");
  unsetenv("CONSOLE_BENCH_TEST_ALTER");
  char self[4096] = {};
  const ssize_t n = readlink("/proc/self/exe", self, sizeof self - 1);
  const std::string self_path = n > 0 ? std::string(self, static_cast<size_t>(n)) : std::string(argv[0]);

  test_spec_and_presets();
  test_options_list_the_bench();
  test_scenario_steps();
  test_peak_streams();
  test_stats_span();
  test_estimate_counts_prompt_reading_once();
  test_record_import_export();
  test_band_recorder();
  test_lab_dimensions();
  test_runs_end_to_end(self_path);

  std::error_code ec;
  fs::remove_all(fs::temp_directory_path() / ("xenithium-test-console-bench-" + std::to_string(getpid())), ec);
  std::printf("%s: %d failure(s)\n", g_failures ? "FAIL" : "PASS", g_failures);
  return g_failures ? 1 : 0;
}
