// Changed by khr0za.
#include "xenithium/server/server.hpp"

#include <arpa/inet.h>
#include <fcntl.h>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sys/epoll.h>
#include <sys/eventfd.h>
#include <sys/random.h>
#include <sys/resource.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cerrno>
#include <charconv>
#include <chrono>
#include <condition_variable>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <deque>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "xenithium/core/prefix_anchor.hpp"
#include "xenithium/server/alerts.hpp"
#include "xenithium/server/api_keys.hpp"
#include "xenithium/server/engine_api.hpp"
#include "xenithium/server/local_caller.hpp"
#include "xenithium/server/placeholder_literals.hpp"
#include "xenithium/server/request_log.hpp"
#include "xenithium/server/request_timings.hpp"
#include "xenithium/server/responses.hpp"
#include "xenithium/serve/served_name.hpp"
#include "xenithium/text/json_constraint.hpp"
#include "xenithium/util/env.hpp"
#include "xenithium/util/failure_backoff.hpp"
#include "xenithium/util/host_mem.hpp"
#include "xenithium/util/json.hpp"
#include "xenithium/util/sha256.hpp"

namespace xenithium::server {

using json::Value;

namespace {

constexpr size_t kMaxChoices = 128;  // OpenAI's `n` bound

// The console's endpoints (docs/engine-endpoints.md): the events stream's tick interval (asked values are clamped),
// its heartbeat, how many streams one server feeds; drain's deadline; a client name's length.
constexpr int kTickMinMs = 250, kTickMaxMs = 5000, kTickDefaultMs = 500;
constexpr auto kHeartbeat = std::chrono::seconds(15);
constexpr size_t kMaxEventsClients = 32;
// Of those, the streams only admins may open, so idle streams of anyone cannot take the console's live view.
constexpr size_t kAdminEventsClients = 4;
constexpr int kDrainDefaultS = 120, kDrainMinS = 1, kDrainMaxS = 3600;
constexpr size_t kClientNameMax = 64;
constexpr auto kAlertLookEvery = std::chrono::seconds(1);
constexpr int kLoopWaitMs = 1000;  // the loop's longest sleep (idle sweeps, timers)
// Descriptors the connection cap leaves to the rest of the server: the model's files while it loads, epoll and the
// eventfd, a video's memory file and the ffmpeg pipes.
constexpr rlim_t kReservedDescriptors = 64;
// How long accept rests after the process ran out of descriptors (EMFILE and friends) before it tries again: the
// listening socket stays readable meanwhile, and a level-triggered loop would spin on it.
constexpr auto kAcceptRetry = std::chrono::milliseconds(100);
// How long a connection closed after an answer keeps reading what its client still sends, so the client gets to read
// the answer before the socket goes (linger_close).
constexpr auto kLinger = std::chrono::seconds(2);
// A request body's limit on a server without media input. The default 256 MiB is for inline images and video; text
// alone fills a 262144-token context in about 1 MiB (2.4 MiB as JSON \u escapes of CJK), so 16 MiB leaves room for
// long tool lists and token-id prompts.
constexpr size_t kTextOnlyBodyBytes = size_t{16} << 20;
constexpr std::string_view kBearer = "Bearer ";
constexpr std::string_view kConsolePrefix = "/xenithium/v1/";
constexpr std::string_view kSessionPrefix = "sessions/";  // after it: DELETE's session id
constexpr size_t kSessionIdMaxChars = 128;

// A connection's peer: its address as text and whether it is this machine (127.0.0.0/8, ::1, ::ffff:127.x.x.x).
struct Peer {
  std::string address;
  bool loopback = false;
};

// Connections the server keeps at once: the configured cap, else what the descriptor limit leaves after
// kReservedDescriptors (half of a limit too small for that).
size_t connection_cap_of(int configured) {
  if (configured > 0) return static_cast<size_t>(configured);
  rlimit lim{};
  ::getrlimit(RLIMIT_NOFILE, &lim);
  constexpr rlim_t kUnlimited = rlim_t{1} << 20;  // RLIM_INFINITY: a cap the kernel's file table bounds anyway
  const rlim_t n = lim.rlim_cur == RLIM_INFINITY ? kUnlimited : lim.rlim_cur;
  return static_cast<size_t>(n > 2 * kReservedDescriptors ? n - kReservedDescriptors : n / 2);
}

Peer peer_of(const sockaddr_storage &ss) {
  char text[INET6_ADDRSTRLEN] = {};
  if (ss.ss_family == AF_INET) {
    const auto &a = reinterpret_cast<const sockaddr_in &>(ss);
    inet_ntop(AF_INET, &a.sin_addr, text, sizeof text);
    return {text, (ntohl(a.sin_addr.s_addr) >> 24) == 127};
  }
  if (ss.ss_family == AF_INET6) {
    const auto &a = reinterpret_cast<const sockaddr_in6 &>(ss);
    inet_ntop(AF_INET6, &a.sin6_addr, text, sizeof text);
    const bool mapped_loopback = IN6_IS_ADDR_V4MAPPED(&a.sin6_addr) && a.sin6_addr.s6_addr[12] == 127;
    return {text, IN6_IS_ADDR_LOOPBACK(&a.sin6_addr) || mapped_loopback};
  }
  return {};
}

// The token of `Authorization: Bearer TOKEN`; empty without one.
std::string_view bearer_of(const http::Request &req) {
  const std::string *h = req.header("authorization");
  if (!h || !std::string_view(*h).starts_with(kBearer)) return {};
  return std::string_view(*h).substr(kBearer.size());
}

// A name a client may give itself (X-Xenithium-Client): letters, digits and . _ @ : -, at most kClientNameMax.
bool valid_client_name(std::string_view s) {
  if (s.empty() || s.size() > kClientNameMax) return false;
  return std::all_of(s.begin(), s.end(), [](char ch) {
    return std::isalnum(static_cast<unsigned char>(ch)) || ch == '.' || ch == '_' || ch == '@' || ch == ':' || ch == '-';
  });
}

// The integer `key` of a query string ("since_ms=5&limit=10"): nullopt when absent; `bad` when it is not an integer.
std::optional<long long> query_int(std::string_view query, std::string_view key, bool &bad) {
  while (!query.empty()) {
    const size_t amp = query.find('&');
    const std::string_view pair = query.substr(0, amp);
    query = amp == std::string_view::npos ? std::string_view() : query.substr(amp + 1);
    const size_t eq = pair.find('=');
    if (pair.substr(0, eq) != key) continue;
    const std::string value(eq == std::string_view::npos ? std::string_view() : pair.substr(eq + 1));
    char *end = nullptr;
    errno = 0;
    const long long v = std::strtoll(value.c_str(), &end, 10);
    if (value.empty() || *end != '\0' || errno != 0) {
      bad = true;
      return std::nullopt;
    }
    return v;
  }
  return std::nullopt;
}

// A path part with its %XX escapes resolved; nullopt on a bad escape.
std::optional<std::string> percent_decode(std::string_view s) {
  std::string out;
  for (size_t i = 0; i < s.size(); ++i) {
    if (s[i] != '%') {
      out += s[i];
      continue;
    }
    unsigned v = 0;
    const char* const digits = s.data() + i + 1;
    if (i + 2 >= s.size() || std::from_chars(digits, digits + 2, v, 16).ptr != digits + 2) return std::nullopt;
    out += static_cast<char>(v);
    i += 2;
  }
  return out;
}

// `n` random hex digits from the kernel (getrandom). The ids name requests and tool calls; a seeded mt19937_64 can be
// reconstructed from 312 of its outputs, so ids drawn from one would let a client predict the next ones.
std::string random_hex(size_t n) {
  static constexpr std::string_view kHex = "0123456789abcdef";
  std::string bytes((n + 1) / 2, '\0');
  for (size_t got = 0; got < bytes.size();) {
    const ssize_t r = ::getrandom(bytes.data() + got, bytes.size() - got, 0);
    if (r < 0 && errno == EINTR) continue;
    if (r < 0) throw std::runtime_error(std::string("getrandom failed: ") + std::strerror(errno));
    got += static_cast<size_t>(r);
  }
  std::string s(n, '0');
  for (size_t i = 0; i < n; ++i) s[i] = kHex[(static_cast<unsigned char>(bytes[i / 2]) >> (i % 2 ? 4 : 0)) & 15];
  return s;
}

void append_int(std::string& out, long long v) {
  char b[24];
  const int n = std::snprintf(b, sizeof(b), "%lld", v);
  out.append(b, static_cast<size_t>(n));
}

// A request error in OpenAI's shape.
struct ApiError {
  int status;
  std::string message;
  std::string type;
  std::string param;
  std::optional<long long> retry_after_s{};  // sent as Retry-After (a 429 or 503 that says when to come back)
  ApiError(int s = 400, std::string m = {}, std::string t = "BadRequestError", std::string p = {})
      : status(s), message(std::move(m)), type(std::move(t)), param(std::move(p)) {}
};

std::string error_body(const ApiError& e) {
  std::string s = "{\"error\":{\"message\":";
  json::write_string(e.message, s);
  s += ",\"type\":";
  json::write_string(e.type, s);
  s += ",\"param\":";
  if (e.param.empty()) s += "null";
  else json::write_string(e.param, s);
  s += ",\"code\":";
  append_int(s, e.status);
  s += "}}";
  return s;
}

// ---- typed field readers: absent/null leaves `out` unchanged.

bool read_number(const Value& req, const char* key, double& out, ApiError& err) {
  const Value* v = req.get(key);
  if (!v || v->is_null()) return true;
  if (!v->is_number()) {
    err = {400, std::string(key) + " must be a number", "BadRequestError", key};
    return false;
  }
  out = v->num;
  return true;
}

bool read_int(const Value& req, const char* key, long long& out, bool& present, ApiError& err) {
  present = false;
  const Value* v = req.get(key);
  if (!v || v->is_null()) return true;
  if (!v->is_number() || v->num != std::floor(v->num) || std::fabs(v->num) > 9.0e15) {
    err = {400, std::string(key) + " must be an integer", "BadRequestError", key};
    return false;
  }
  out = static_cast<long long>(v->num);
  present = true;
  return true;
}

bool read_bool(const Value& req, const char* key, bool& out, ApiError& err) {
  const Value* v = req.get(key);
  if (!v || v->is_null()) return true;
  if (!v->is_bool()) {
    err = {400, std::string(key) + " must be a boolean", "BadRequestError", key};
    return false;
  }
  out = v->b;
  return true;
}

// `session_id` (an extension): the chat a request belongs to, 1 to 128 characters without control characters. A message
// about it never repeats it: ids stay out of the logs.
bool read_session_id(const Value& r, std::string& out, ApiError& err) {
  const Value* v = r.get("session_id");
  if (!v || v->is_null()) return true;
  bool ok = v->is_string();
  size_t chars = 0;
  if (ok)
    for (size_t i = 0; i < v->str.size(); ++i) {  // valid UTF-8 (the JSON parser refuses other bytes)
      const auto b = static_cast<unsigned char>(v->str[i]);
      const bool c1 = b == 0xC2 && static_cast<unsigned char>(v->str[i + 1]) < 0xA0;  // U+0080..U+009F
      if (b < 0x20 || b == 0x7F || c1) ok = false;
      if ((b & 0xC0) != 0x80) ++chars;
    }
  if (!ok || chars < 1 || chars > kSessionIdMaxChars) {
    err = {400, "session_id must be a string of 1 to " + std::to_string(kSessionIdMaxChars) + " characters without control characters", "BadRequestError", "session_id"};
    return false;
  }
  out = v->str;
  return true;
}

// `session_class` (an extension): "agent" = at a limit the KV store deletes this chat before those of the class "chat" (the
// default).
bool read_session_class(const Value& r, bool& agent, ApiError& err) {
  const Value* v = r.get("session_class");
  if (!v || v->is_null()) return true;
  agent = v->is_string() && v->str == "agent";
  if (agent || (v->is_string() && v->str == "chat")) return true;
  err = {400, "session_class must be \"chat\" or \"agent\"", "BadRequestError", "session_class"};
  return false;
}

// OpenAI `logit_bias`: {"<token id>": bias}, bias in [-100, 100].
bool read_logit_bias(const Value& r, int32_t vocab, std::unordered_map<int32_t, float>& out, ApiError& err) {
  const Value* v = r.get("logit_bias");
  if (!v || v->is_null()) return true;
  if (!v->is_object()) {
    err = {400, "logit_bias must be an object of token id to bias", "BadRequestError", "logit_bias"};
    return false;
  }
  for (const json::Member& m : v->obj) {
    char* end = nullptr;
    errno = 0;
    const long id = std::strtol(m.first.c_str(), &end, 10);
    if (m.first.empty() || *end != '\0' || errno != 0 || id < 0 || id >= static_cast<long>(vocab)) {
      err = {400,
             "logit_bias keys must be token ids in [0, " + std::to_string(vocab) + "): \"" + m.first + "\"",
             "BadRequestError",
             "logit_bias"};
      return false;
    }
    if (!m.second.is_number()) {
      err = {400, "logit_bias values must be numbers", "BadRequestError", "logit_bias"};
      return false;
    }
    if (m.second.num < -100.0 || m.second.num > 100.0) {
      err = {400, "logit_bias values must be in [-100, 100]", "BadRequestError", "logit_bias"};
      return false;
    }
    out[static_cast<int32_t>(id)] = static_cast<float>(m.second.num);
  }
  return true;
}

// `response_format` (OpenAI) and the guided_json / guided_choice extensions become a JSON schema
// the decoded text must follow.
bool parse_response_format(const Value& r, Value& schema, bool& have, bool& raw, ApiError& err) {
  have = false;
  raw = false;
  if (const Value* g = r.get("guided_json"); g && !g->is_null()) {
    if (g->is_object()) {
      schema = *g;
      have = true;
      return true;
    }
    if (g->is_string()) {
      Value parsed;
      std::string perr;
      if (!json::parse(g->str, parsed, &perr) || !parsed.is_object()) {
        err = {400, "guided_json must be a JSON schema object or its text: " + perr, "BadRequestError", "guided_json"};
        return false;
      }
      schema = parsed;
      have = true;
      return true;
    }
    err = {400, "guided_json must be a JSON schema object or its text", "BadRequestError", "guided_json"};
    return false;
  }
  if (const Value* g = r.get_array("guided_choice"); g) {
    for (const Value& c : g->arr)
      if (!c.is_string()) {
        err = {400, "guided_choice must be a list of strings", "BadRequestError", "guided_choice"};
        return false;
      }
    Value s = Value::object();
    s.set("type", Value::string("string"));
    s.set("enum", *g);
    schema = s;
    have = true;
    raw = true;  // guided_choice emits the choice text itself
    return true;
  }
  if (const Value* so = r.get_object("structured_outputs")) {
    if (const Value* j = so->get("json"); j && !j->is_null()) {
      Value pick = Value::object();
      pick.set("guided_json", *j);
      return parse_response_format(pick, schema, have, raw, err);
    }
    if (const Value* ch = so->get("choice"); ch && !ch->is_null()) {
      Value pick = Value::object();
      pick.set("guided_choice", *ch);
      return parse_response_format(pick, schema, have, raw, err);
    }
    err = {400, "structured_outputs supports json and choice only", "BadRequestError", "structured_outputs"};
    return false;
  }
  for (const char* k : {"guided_regex", "guided_grammar"})
    if (const Value* v = r.get(k); v && !v->is_null()) {
      err = {400, std::string(k) + " is not supported; use response_format or guided_json", "BadRequestError", k};
      return false;
    }
  const Value* rf = r.get("response_format");
  if (!rf || rf->is_null()) return true;
  if (!rf->is_object()) {
    err = {400, "response_format must be an object", "BadRequestError", "response_format"};
    return false;
  }
  const std::string* t = rf->get_string("type");
  if (!t) {
    err = {400, "response_format.type is required", "BadRequestError", "response_format"};
    return false;
  }
  if (*t == "text") return true;
  if (*t == "json_object") {
    Value s = Value::object();
    s.set("type", Value::string("object"));
    schema = s;
    have = true;
    return true;
  }
  if (*t == "json_schema") {
    const Value* js = rf->get_object("json_schema");
    if (!js) {
      err = {400, "response_format.json_schema is required when type is json_schema", "BadRequestError",
             "response_format"};
      return false;
    }
    const Value* s = js->get_object("schema");
    if (!s) {
      err = {400, "response_format.json_schema.schema is required", "BadRequestError", "response_format"};
      return false;
    }
    schema = *s;
    have = true;
    return true;
  }
  err = {400, "response_format.type must be text, json_object or json_schema", "BadRequestError", "response_format"};
  return false;
}

// tool_choice: "none" | "auto" | "required" | {"type":"function","function":{"name"...}}.
bool parse_tool_choice(const Value& r, std::string& mode, std::string& name, ApiError& err) {
  mode = "auto";
  name.clear();
  const Value* v = r.get("tool_choice");
  if (!v || v->is_null()) return true;
  if (v->is_string()) {
    if (v->str == "none" || v->str == "auto" || v->str == "required") {
      mode = v->str;
      return true;
    }
    err = {400, "tool_choice must be \"none\", \"auto\", \"required\" or a function object", "BadRequestError",
           "tool_choice"};
    return false;
  }
  if (v->is_object()) {
    const Value* f = v->get_object("function");
    const std::string* n = f ? f->get_string("name") : nullptr;
    if (!n || n->empty()) {
      err = {400, "tool_choice.function.name is required", "BadRequestError", "tool_choice"};
      return false;
    }
    mode = "function";
    name = *n;
    return true;
  }
  err = {400, "tool_choice must be \"none\", \"auto\", \"required\" or a function object", "BadRequestError",
         "tool_choice"};
  return false;
}

// "xenithium": {"trace": true} (a chat stream's chunks say how their tokens were made). Unknown fields inside are ignored.
bool read_trace(const Value& r, bool& trace, ApiError& err) {
  const Value* x = r.get("xenithium");
  if (!x || x->is_null()) return true;
  if (!x->is_object()) return err = {400, "xenithium must be an object: {\"trace\": true}", "BadRequestError", "xenithium"}, false;
  const Value* t = x->get("trace");
  if (!t || t->is_null()) return true;
  if (!t->is_bool())
    return err = {400, "xenithium.trace must be true or false (this server has no trace levels)", "BadRequestError", "xenithium"}, false;
  trace = t->b;
  return true;
}

}  // namespace

// =====================================================================================

struct Server::Impl final : core::EventSink {
  struct Gen;
  struct EventsClient;
  struct Prepared;
  using clock = std::chrono::steady_clock;

  struct Conn {
    int fd = -1;
    std::string in;
    std::string out;
    size_t out_off = 0;
    http::RequestParser parser;
    bool continue_sent = false;
    bool head_checked = false;  // the request now arriving passed refused_from_head (reset per request)
    bool bearer_judged = false;  // its bearer went through bearer_backoff (reset per request)
    // A closing answer was flushed: the write side is shut and what the client still sends is dropped until it closes
    // or this time passes (linger_close).
    std::optional<std::chrono::steady_clock::time_point> linger_until;
    bool epollout = false;
    bool close_after_flush = false;
    bool closed = false;
    bool dirty = false;
    bool preparing = false;  // a request is on a prepare thread: input waits, the Conn outlives a close
    Prepared* prep = nullptr;  // that request's job while preparing (it outlives the Conn's close: prepared())
    Gen* gen = nullptr;  // the request this connection is waiting on
    EventsClient* events = nullptr;  // the connection carries an events stream (GET /xenithium/v1/events) until it closes
    Peer peer;
    std::chrono::steady_clock::time_point last_activity = std::chrono::steady_clock::now();
    // Since when the request now arriving has been arriving (its first byte, or the end of the response before it);
    // nullopt while no request bytes wait. sweep_slow_requests holds it to Config::request_receive_s.
    std::optional<std::chrono::steady_clock::time_point> request_since;
    explicit Conn(http::Limits lim) : parser(lim) {}
  };

  // An events stream (GET /xenithium/v1/events): its interval, what it may see, and the counters of its last tick (each
  // tick reports what moved since).
  struct EventsClient {
    Conn* conn = nullptr;
    int interval_ms = kTickDefaultMs;
    bool admin = false;  // sees request ids, clients and the `request` events
    clock::time_point next_tick{}, last_write{}, last_tick{};
    core::Stats last;
  };

  struct ToolCall {
    std::string id, name, arguments;
  };

  // One choice (`n` of them per request): its own engine request and output state.
  struct Choice {
    uint64_t engine_id = 0;
    bool done = false;
    bool echo_sent = false;
    int32_t completion_tokens = 0;
    int32_t cached_tokens = -1;  // prompt tokens the engine continued from its prefix cache (-1: not known yet)
    core::CacheSource cache_source = core::CacheSource::none;  // with cached_tokens
    // For the requests log, the events stream and the answer's timings: engine steps that gave it tokens, when the
    // first and the latest came, the seconds it waited for a slot (negative: not known yet), and the draft tokens its
    // speculative steps checked and accepted.
    int32_t steps = 0;
    std::optional<std::chrono::steady_clock::time_point> t_first, t_last;
    float queue_s = -1.0f;
    int64_t drafted_tokens = 0, accepted_tokens = 0;
    const char* finish = "stop";
    text::Detokenizer detok;
    bool marks = false;  // the parser takes its markup as tokens (OutputParser::by_tokens)
    text::StopMatcher stop;
    std::unique_ptr<text::OutputParser> parser;
    // Accumulators.
    std::string text, reasoning, content;
    std::string raw;  // the generated text as fed to the parser (only under XEN_TOOL_PARSE_LOG)
    std::vector<ToolCall> calls;
    std::vector<std::string> stream_call_ids;
    // echo + logprobs.
    std::string echo_text;
    std::vector<int32_t> prompt_ids;
    size_t text_chars = 0;  // code points of the completion text so far (text_offset)
    bool token_ids = false;  // return_tokens_as_token_ids: logprob tokens as "token_id:N"
    std::string lp_tokens, lp_values, lp_top, lp_offsets;  // completions, comma-joined JSON items
    std::string lp_content;  // chat: comma-joined content entries
    explicit Choice(const text::Tokenizer& tok) : detok(tok, true) {}
  };

  struct Gen {
    uint64_t id = 0;
    Conn* conn = nullptr;  // nullptr once the client is gone
    bool chat = false;
    bool stream = false;
    bool include_usage = false;
    bool keep_alive = true;
    bool echo = false;  // completions echo
    int32_t prompt_tokens = 0;
    int top_n = -1;
    std::string rid;
    long long created = 0;
    std::string chunk_head;  // `data: {"id"...,"choices":[{"index":` up to the index
    std::vector<std::unique_ptr<Choice>> choices;
    Value tools;  // chat: the request's tools (the parsers read their schemas)
    bool tool_parse_log = false;  // XEN_TOOL_PARSE_LOG=1 and the request has tools the parser returns
    size_t remaining = 0;
    bool expired = false;  // a choice waited past the queue deadline: the answer is a 503
    // prompt_logprobs (an extension parameter): top alternatives per prompt
    // token (-1 = not asked), and its JSON list once the engine sent it (first choice's first event)
    int prompt_lp = -1;
    std::string prompt_lp_json;
    // tool_choice named (1) / required (2): the output JSON becomes the tool calls
    int forced = 0;
    std::string forced_name;
    bool parallel_calls = true;  // parallel_tool_calls: false keeps only the first call
    std::vector<int32_t> prompt_ids;
    std::vector<std::shared_ptr<void>> media;  // the prompt's images, held while the request lives
    // A /v1/responses request (served as chat, written back as Responses items / events)
    bool responses = false;
    responses::Meta meta;
    responses::Stream rstream;
    std::string pending_lp;  // streaming: logprob entries not yet attached to an output_text delta
    // The console's views: who sent it (requests log), when (submit), the most context it may use, and whether its
    // streamed chunks say how each token was made ("xenithium": {"trace": true}).
    std::string client;
    std::chrono::steady_clock::time_point t_submit{};
    int64_t context_limit_tokens = 0;
    bool trace = false;
    // The last time a chunk went to the client (a stream's head, a delta): a long silence gets an SSE comment.
    std::chrono::steady_clock::time_point last_write = std::chrono::steady_clock::now();
  };

  // A generation request between the loop and a prepare thread: the body in,
  // the parsed request (or the error to answer) out.
  struct Prepared {
    Conn* conn = nullptr;
    bool chat = false, ka = true;
    std::string body;
    bool ok = false;
    ApiError err;
    double prep_s = 0;
    int n = 1;
    bool stream = false, include_usage = false;
    std::vector<int32_t> prompt;
    std::string prompt_text;
    bool thinking = false, tools_on = false, no_tool_parse = false, parallel_calls = true;
    int forced = 0;
    std::string forced_name;
    Value tools_val;
    core::SamplingParams sp;
    std::vector<std::string> stops;
    bool echo = false, token_ids = false;
    int explicit_prompt_lp = -1;
    std::vector<std::shared_ptr<void>> media;  // image leases (MediaHook), moved into the Gen
    bool responses = false;  // POST /v1/responses
    Value resp_request;  // its original request (echoed in the response object)
    std::string client;  // who sent it (Impl::client_of)
    bool trace = false;  // "xenithium": {"trace": true}
    // The body names an image or video part (mentions_media): the job takes a media lane (prepare_loop).
    bool media_lane = false;
    // The client left while the job waited or ran (close_conn): prepare stops before its next image or video, so a
    // gone client's media work frees its lane at the part it is on.
    std::atomic<bool> abandoned{false};
  };

  Config cfg;
  core::Engine& engine;
  const text::Tokenizer& tok;
  const text::ChatFormat* chat_fmt;
  int listen_fd = -1;
  int epfd = -1;
  int wake_fd = -1;
  int bound_port = 0;
  std::atomic<bool> stopping{false};
  std::atomic<size_t> live{0};

  // Engine -> server handoff.
  std::mutex ev_mu;
  std::vector<core::Event> ev_pending;
  bool ev_signaled = false;

  std::chrono::steady_clock::time_point last_ka_sweep = std::chrono::steady_clock::now();
  std::unordered_set<Conn*> conns;
  // The connection cap (listen: Config::max_connections, or the descriptor limit less kReservedDescriptors), the
  // connections of each address other than loopback (at most half the cap each), and whether the listening socket is
  // watched: at the cap it is not until a connection closes; out of descriptors, not until accept_retry_at.
  size_t connection_cap = 0;
  std::unordered_map<std::string, size_t> conns_by_address;
  bool accepting = true;
  std::optional<clock::time_point> accept_retry_at;
  std::vector<Conn*> dirty;
  std::vector<Conn*> graveyard;
  std::unordered_map<uint64_t, std::unique_ptr<Gen>> gens;  // by group id
  std::unordered_map<uint64_t, std::pair<Gen*, size_t>> slots;  // engine id -> group, choice
  uint64_t next_id = 0;
  std::atomic<uint64_t> rejected{0};  // 429s: the queue was full

  std::string fingerprint;

  // Prepare threads: jobs in under prep_mu, results back under ev_mu with the engine's wake-up. Jobs with media (a
  // download, an image decode, a video through ffmpeg: seconds to minutes) run on at most media_lanes threads at
  // once, all but one, so a text request always finds a thread while slow media requests hold the others.
  std::vector<std::thread> prep_threads;
  std::mutex prep_mu;
  std::condition_variable prep_cv;
  std::deque<std::unique_ptr<Prepared>> prep_jobs;
  bool prep_stop = false;
  int media_lanes = 1;  // max(1, prepare_threads - 1)
  int media_running = 0;  // under prep_mu
  std::vector<std::unique_ptr<Prepared>> prep_done;  // under ev_mu

  // Sentinels for epoll_event.data.ptr.
  char listen_tag = 0, wake_tag = 0;

  // The console's endpoints (loop thread only): API keys, the finished-requests log, the events streams and their
  // alerts, the drain, and the xenithium object of the traced chunk being written (empty: none).
  ApiKeys keys;
  util::FailureBackoff bearer_failures;  // wrong admin tokens and API keys by backoff_client (bearer_backoff)
  RequestLog request_log;
  std::vector<std::unique_ptr<EventsClient>> events_clients;
  Alerts alerts;
  clock::time_point alerts_looked{};
  api::ServerState state = api::ServerState::serving;
  int64_t drain_deadline_ms = 0;
  bool drain_idle = false;
  int64_t started_at_ms = api::unix_ms();
  std::string trace_json;

  Impl(Config c, core::Engine& e, const text::Tokenizer& t, const text::ChatFormat* f)
      : cfg(std::move(c)), engine(e), tok(t), chat_fmt(f) {
    if (!cfg.media) cfg.limits.max_body_bytes = std::min(cfg.limits.max_body_bytes, kTextOnlyBodyBytes);
    fingerprint = "fp_" + random_hex(16);
    think_end = tok.token_id("</think>");
    think_begin = tok.token_id("<think>");
    if (think_begin < 0) think_begin = tok.token_id("[THINK]");
    if (think_end < 0) think_end = tok.token_id("[/THINK]");
    // special in Qwen4's vocabulary; Inkling 2's, Muse Glimmer's and NemoChonk's reply parts (their parsers split reasoning from content on them)
    for (const char* m : {"<think>", "</think>", "<tool_call>", "</tool_call>", "<|message_model|>", "<|content_thinking|>", "<|content_text|>",
                          "<|end_message|>", "<|start|>", "<|message|>", "<|eom|>", "[THINK]", "[/THINK]", "[TOOL_CALLS]", "[ARGS]", "[CALL_ID]"})
      if (const int32_t id = tok.token_id(m); id >= 0) {
        if (tok.is_special(id)) parser_markup.push_back(id);
        if (tok.encode(m) == std::vector<int32_t>{id}) mark_ids.push_back(id), marks.emplace_back(m);  // (special or not: NemoChonk's [THINK])
      }
    for (const int32_t id : tok.added_ids()) added_ids.insert(id);
    tool_call = tok.token_id("[TOOL_CALLS]"), tool_args = tok.token_id("[ARGS]");
    im_start = tok.token_id("<|im_start|>");
    if (im_start < 0) im_start = tok.token_id("<|assistant|>");  // role-marker templates (flint): the generation prompt's header
  }

  // Structured output: the vocabulary trie is built on first use; compiled grammars are
  // shared by schema text (and the token they start after), up to 64.
  std::shared_ptr<const text::ConstraintVocab> cvocab;
  std::unordered_map<std::string, std::shared_ptr<const core::ConstraintSpec>> specs;
  int32_t think_end = -1, think_begin = -1;
  int32_t tool_call = -1, tool_args = -1;  // [TOOL_CALLS]name[ARGS]{json}: the arguments follow the tool's schema
  std::unordered_set<int32_t> added_ids;  // the special and added tokens
  std::vector<int32_t> mark_ids;       // the markup's tokens and their text, for a parser that takes them as such
  std::vector<std::string> marks;      // (OutputParser::by_tokens)
  std::vector<int32_t> parser_markup;  // special tokens a chat output parser reads as text (Detokenizer::keep_special)
  int32_t im_start = -1;  // a chat prompt's last message header (<|im_start|>, flint: <|assistant|>) = the prefix cache's mark
  core::Histogram prepare_hist;  // loop thread only

  std::mutex spec_mu;  // cvocab and specs: the prepare threads share them
  core::PrefixAnchorCache prefix_anchors;  // byte-level BPE respelling for stable prefix-cache hits
  std::shared_ptr<const core::ConstraintSpec> constraint_for(const Value& schema, bool raw, int32_t start_after, std::string& err, bool any_order = false, int32_t opener = -1) {
    std::lock_guard<std::mutex> lk(spec_mu);
    if (!cvocab) {
      const int64_t v = cfg.vocab > 0 ? cfg.vocab : tok.vocab_size();
      cvocab = text::ConstraintVocab::build(tok, v, cfg.eos_ids);
    }
    std::string key = (raw ? "c" : any_order ? "a" : "s") + std::to_string(start_after) + (opener < 0 ? ":" : "o:") + json::dump(schema);
    if (const auto it = specs.find(key); it != specs.end()) return it->second;
    auto spec = text::compile_json_constraint(schema, raw, cvocab, start_after, err, any_order, opener);
    if (!spec) return nullptr;
    if (specs.size() >= 64) specs.clear();
    specs.emplace(std::move(key), spec);
    return spec;
  }

  // The constraint of a chat with tools (tool_calls_constraint). A schema that the grammar cannot express: any JSON object.
  std::shared_ptr<const core::ConstraintSpec> tool_constraint(const Value& tools) {
    std::string err;
    Value object = Value::object();
    object.set("type", Value::string("object"));
    const auto any = constraint_for(object, false, -1, err);
    text::ToolArgs specs_of;
    for (const Value& t : tools.arr) {
      const Value* f = t.get_object("function");
      const std::string* name = f ? f->get_string("name") : nullptr;
      const Value* params = f ? f->get_object("parameters") : nullptr;
      if (!name || !params) continue;
      auto spec = constraint_for(*params, false, -1, err, true);
      specs_of.emplace(*name, spec ? std::move(spec) : any);
    }
    return text::tool_calls_constraint(std::move(specs_of), any, cvocab, tool_call, tool_args);
  }

  ~Impl() override {
    stop_prepare();
    for (Conn* c : conns) {
      if (c->fd >= 0) ::close(c->fd);
      delete c;
    }
    for (Conn* c : graveyard) delete c;
    if (listen_fd >= 0) ::close(listen_fd);
    if (wake_fd >= 0) ::close(wake_fd);
    if (epfd >= 0) ::close(epfd);
  }

  // ------------------------------------------------------------------ setup

  bool listen(std::string& err) {
    if (!keys.open(cfg.api_keys_file, err)) return false;
    addrinfo hints{};
    hints.ai_family = AF_UNSPEC;
    hints.ai_socktype = SOCK_STREAM;
    hints.ai_flags = AI_PASSIVE | AI_NUMERICSERV;
    addrinfo* res = nullptr;
    const std::string port = std::to_string(cfg.port);
    if (int rc = getaddrinfo(cfg.host.empty() ? nullptr : cfg.host.c_str(), port.c_str(), &hints, &res); rc != 0) {
      err = std::string("getaddrinfo: ") + gai_strerror(rc);
      return false;
    }
    for (addrinfo* ai = res; ai; ai = ai->ai_next) {
      const int fd = ::socket(ai->ai_family, ai->ai_socktype | SOCK_NONBLOCK | SOCK_CLOEXEC, ai->ai_protocol);
      if (fd < 0) continue;
      const int one = 1;
      setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
      if (::bind(fd, ai->ai_addr, ai->ai_addrlen) == 0 && ::listen(fd, cfg.backlog) == 0) {
        listen_fd = fd;
        break;
      }
      err = std::string("bind/listen: ") + std::strerror(errno);
      ::close(fd);
    }
    freeaddrinfo(res);
    if (listen_fd < 0) {
      if (err.empty()) err = "no usable address";
      return false;
    }
    sockaddr_storage ss{};
    socklen_t len = sizeof(ss);
    getsockname(listen_fd, reinterpret_cast<sockaddr*>(&ss), &len);
    bound_port = ss.ss_family == AF_INET6 ? ntohs(reinterpret_cast<sockaddr_in6*>(&ss)->sin6_port)
                                          : ntohs(reinterpret_cast<sockaddr_in*>(&ss)->sin_port);

    epfd = epoll_create1(EPOLL_CLOEXEC);
    wake_fd = eventfd(0, EFD_NONBLOCK | EFD_CLOEXEC);
    if (epfd < 0 || wake_fd < 0) {
      err = std::string("epoll/eventfd: ") + std::strerror(errno);
      return false;
    }
    epoll_event ev{};
    ev.events = EPOLLIN;
    ev.data.ptr = &listen_tag;
    epoll_ctl(epfd, EPOLL_CTL_ADD, listen_fd, &ev);
    ev.data.ptr = &wake_tag;
    epoll_ctl(epfd, EPOLL_CTL_ADD, wake_fd, &ev);
    connection_cap = connection_cap_of(cfg.max_connections);
    if (cfg.max_queue == kMaxQueueAuto) {
      cfg.max_queue = queue_limit_of(cfg.max_queue, engine.stats().slots);
      std::fprintf(stderr, "server: at most %d requests wait for a slot (--max-queue auto: %d per slot, at least %d)\n", cfg.max_queue, kQueuedPerSlot,
                   kMinQueueAuto);
    }
    return true;
  }

  void wake() {
    const uint64_t one = 1;
    [[maybe_unused]] ssize_t r = ::write(wake_fd, &one, sizeof(one));
  }

  // Engine thread.
  void on_events(const core::Event* evs, size_t n) override {
    bool signal = false;
    {
      std::lock_guard<std::mutex> lk(ev_mu);
      ev_pending.insert(ev_pending.end(), evs, evs + n);
      if (!ev_signaled) {
        ev_signaled = true;
        signal = true;
      }
    }
    if (signal) wake();
  }

  // ------------------------------------------------------------------ loop

  void run() {
    media_lanes = std::max(1, cfg.prepare_threads - 1);
    for (int i = 0; i < cfg.prepare_threads; ++i) prep_threads.emplace_back([this] { prepare_loop(); });
    std::vector<epoll_event> events(256);
    std::vector<core::Event> batch;
    while (!stopping.load(std::memory_order_relaxed)) {
      const int n = epoll_wait(epfd, events.data(), static_cast<int>(events.size()), loop_wait_ms());
      if (n < 0) {
        if (errno == EINTR) continue;
        std::perror("epoll_wait");
        break;
      }
      for (int i = 0; i < n; ++i) {
        void* tag = events[i].data.ptr;
        const uint32_t e = events[i].events;
        if (tag == &listen_tag) {
          accept_all();
        } else if (tag == &wake_tag) {
          uint64_t v;
          [[maybe_unused]] ssize_t r = ::read(wake_fd, &v, sizeof(v));  // clear before taking the batch
          std::vector<std::unique_ptr<Prepared>> ready;
          {
            std::lock_guard<std::mutex> lk(ev_mu);
            batch.swap(ev_pending);
            ready.swap(prep_done);
            ev_signaled = false;
          }
          for (const core::Event& ev : batch) on_engine_event(ev);
          batch.clear();
          for (auto& p : ready) prepared(*p);
        } else {
          Conn* c = static_cast<Conn*>(tag);
          if (c->closed) continue;
          if (e & EPOLLIN) on_readable(c);
          if (!c->closed && (e & (EPOLLHUP | EPOLLERR))) close_conn(c);
          if (!c->closed && (e & EPOLLOUT)) mark_dirty(c);
        }
      }
      if (!events_clients.empty()) serve_events_streams(clock::now());
      if (state == api::ServerState::draining && !drain_idle) note_drain_idle();
      for (Conn* c : dirty) {
        c->dirty = false;
        if (!c->closed) flush(c);
      }
      dirty.clear();
      if (cfg.idle_timeout_s > 0) sweep_idle();
      if (cfg.request_receive_s > 0) sweep_slow_requests();
      sweep_lingering();
      if (cfg.sse_keepalive_ms > 0) sweep_keepalive();
      resume_accepting(clock::now());
      for (Conn* c : graveyard) delete c;
      graveyard.clear();
      live.store(gens.size(), std::memory_order_relaxed);
    }
    for (Conn* c : std::vector<Conn*>(conns.begin(), conns.end())) close_conn(c);
    stop_prepare();
    for (Conn* c : graveyard) delete c;
    graveyard.clear();
  }

  // Joins the prepare threads; connections still waiting on one are closed by now and deleted here.
  void stop_prepare() {
    {
      std::lock_guard<std::mutex> lk(prep_mu);
      prep_stop = true;
    }
    prep_cv.notify_all();
    for (auto& t : prep_threads) t.join();
    prep_threads.clear();
    std::vector<std::unique_ptr<Prepared>> left;
    for (auto& p : prep_jobs) left.push_back(std::move(p));
    prep_jobs.clear();
    {
      std::lock_guard<std::mutex> lk(ev_mu);
      for (auto& p : prep_done) left.push_back(std::move(p));
      prep_done.clear();
    }
    for (auto& p : left)
      if (p->conn && p->conn->closed) delete p->conn;
  }

  // Prepare thread.
  void prepare_loop() {
    while (true) {
      std::unique_ptr<Prepared> p;
      {
        std::unique_lock<std::mutex> lk(prep_mu);
        auto job = prep_jobs.end();
        prep_cv.wait(lk, [&] { return prep_stop || (job = next_runnable_job()) != prep_jobs.end(); });
        if (prep_stop) return;
        p = std::move(*job);
        prep_jobs.erase(job);
        if (p->media_lane) ++media_running;
      }
      const bool media_lane = p->media_lane;
      p->ok = prepare(*p);
      if (media_lane) {
        {
          std::lock_guard<std::mutex> lk(prep_mu);
          --media_running;
        }
        prep_cv.notify_all();  // a media job may have waited for this lane
      }
      bool signal = false;
      {
        std::lock_guard<std::mutex> lk(ev_mu);
        prep_done.push_back(std::move(p));
        if (!ev_signaled) signal = ev_signaled = true;
      }
      if (signal) wake();
    }
  }

  // Under prep_mu: the oldest job a thread may take now: any text job, a media job only while a media lane is free.
  std::deque<std::unique_ptr<Prepared>>::iterator next_runnable_job() {
    return std::ranges::find_if(prep_jobs, [&](const std::unique_ptr<Prepared>& j) { return !j->media_lane || media_running < media_lanes; });
  }

  // Whether a request body names an image or video part. Read on the loop thread before the body is parsed, so it
  // looks for the keys as written; prepare() refuses media whose keys were hidden behind JSON escapes.
  static bool mentions_media(std::string_view body) {
    return body.find("image_url") != std::string_view::npos || body.find("video_url") != std::string_view::npos;
  }

  void start_generation(Conn* c, http::Request& req, bool chat, bool responses = false) {
    auto p = std::make_unique<Prepared>();
    p->conn = c;
    p->chat = chat;
    p->responses = responses;
    p->ka = req.keep_alive;
    p->client = client_of(*c, req);
    p->media_lane = mentions_media(req.body);
    p->body = std::move(req.body);
    if (prep_threads.empty()) {  // prepare_threads 0 (or before run): inline on the loop thread
      p->ok = prepare(*p);
      if (p->ok) commit(c, *p);
      else send_error(c, p->err, p->ka);
      return;
    }
    c->preparing = true;
    c->prep = p.get();
    {
      std::lock_guard<std::mutex> lk(prep_mu);
      prep_jobs.push_back(std::move(p));
    }
    prep_cv.notify_one();
  }

  // Loop thread: a prepare thread finished a request.
  void prepared(Prepared& p) {
    Conn* c = p.conn;
    c->preparing = false;
    c->prep = nullptr;
    if (c->closed) {  // the client left meanwhile; close_conn left the Conn to us
      delete c;
      return;
    }
    if (p.ok) commit(c, p);
    else send_error(c, p.err, p.ka);
    if (!p.ka && !c->gen) c->close_after_flush = true;
    restart_request_clock(c);
    mark_dirty(c);
    process_input(c);  // a pipelined request may be waiting
  }

  void accept_all() {
    while (true) {
      if (conns.size() >= connection_cap) return stop_accepting(std::nullopt);  // resumed when one closes
      sockaddr_storage addr{};
      socklen_t addr_len = sizeof addr;
      const int fd = ::accept4(listen_fd, reinterpret_cast<sockaddr*>(&addr), &addr_len, SOCK_NONBLOCK | SOCK_CLOEXEC);
      if (fd < 0) {
        if (errno == EINTR) continue;
        if (errno == EMFILE || errno == ENFILE || errno == ENOBUFS || errno == ENOMEM) stop_accepting(clock::now() + kAcceptRetry);
        return;  // EAGAIN: nothing more to accept
      }
      Peer peer = peer_of(addr);
      const auto held = conns_by_address.find(peer.address);
      if (!peer.loopback && held != conns_by_address.end() && held->second >= std::max<size_t>(1, connection_cap / 2)) {
        ::close(fd);  // this address holds its share of the cap
        continue;
      }
      const int one = 1;
      setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
      Conn* c = new Conn(cfg.limits);
      c->fd = fd;
      c->peer = std::move(peer);
      epoll_event ev{};
      ev.events = EPOLLIN | EPOLLRDHUP;
      ev.data.ptr = c;
      if (epoll_ctl(epfd, EPOLL_CTL_ADD, fd, &ev) != 0) {
        ::close(fd);
        delete c;
        continue;
      }
      conns.insert(c);
      if (!c->peer.loopback) ++conns_by_address[c->peer.address];
    }
  }

  // Stops watching the listening socket (new clients wait in the kernel's accept queue): until `retry_at`, or with none
  // (the cap is reached) until a connection closes.
  void stop_accepting(std::optional<clock::time_point> retry_at) {
    accept_retry_at = retry_at;
    if (!accepting) return;
    epoll_ctl(epfd, EPOLL_CTL_DEL, listen_fd, nullptr);
    accepting = false;
  }

  // Loop thread, every turn: watches the listening socket again once there is room and the retry time has come.
  void resume_accepting(clock::time_point now) {
    if (accepting || conns.size() >= connection_cap || (accept_retry_at && now < *accept_retry_at)) return;
    epoll_event ev{};
    ev.events = EPOLLIN;
    ev.data.ptr = &listen_tag;
    epoll_ctl(epfd, EPOLL_CTL_ADD, listen_fd, &ev);
    accepting = true;
  }

  // The loop's longest sleep: kLoopWaitMs, or the keep-alive interval when that is shorter.
  int longest_loop_sleep_ms() const {
    return cfg.sse_keepalive_ms > 0 ? std::min(kLoopWaitMs, cfg.sse_keepalive_ms) : kLoopWaitMs;
  }

  // A streaming response that has sent nothing for `sse_keepalive_ms` (the prompt is still being
  // prefilled, or the request waits in the queue) gets an SSE comment line, so a client with a read
  // timeout keeps waiting instead of cancelling and resending. Every chunk is written whole into the
  // connection's buffer, so a comment always lands between two events, never inside one; a connection
  // that still has unsent output is skipped (the client is not waiting on us).
  void sweep_keepalive() {
    const auto now = std::chrono::steady_clock::now();
    const auto every = std::chrono::milliseconds(longest_loop_sleep_ms());
    if (now - last_ka_sweep < every) return;
    last_ka_sweep = now;
    const auto quiet = std::chrono::milliseconds(cfg.sse_keepalive_ms);
    for (auto& kv : gens) {
      Gen& g = *kv.second;
      Conn* c = g.conn;
      if (!g.stream || !c || c->closed || c->gen != &g) continue;
      if (c->out_off < c->out.size()) continue;
      if (now - g.last_write < quiet) continue;
      http::write_chunk(c->out, ": keep-alive\n\n");
      g.last_write = now;
      mark_dirty(c);
    }
  }

  // Close keep-alive connections that have been silent for `idle_timeout_s.
  void sweep_idle() {
    const auto now = std::chrono::steady_clock::now();
    std::vector<Conn*> dead;
    for (Conn* c : conns) {
      if (c->gen || c->preparing || c->events || !c->out.empty()) continue;  // a running, preparing, streaming or unflushed response keeps it
      const auto idle = std::chrono::duration_cast<std::chrono::seconds>(now - c->last_activity).count();
      if (idle >= cfg.idle_timeout_s) dead.push_back(c);
    }
    for (Conn* c : dead) close_conn(c);
  }

  // The connection's next request starts arriving now when bytes of it already wait, else with its first byte.
  void restart_request_clock(Conn* c) {
    c->request_since = c->in.empty() ? std::nullopt : std::optional<clock::time_point>(clock::now());
  }

  // Answers 408 and closes a connection whose request has been arriving for longer than request_receive_s plus a
  // second per min_receive_bytes_per_s of it: a head or body trickled in byte by byte would hold it forever.
  void sweep_slow_requests() {
    const auto now = clock::now();
    std::vector<Conn*> slow;
    for (Conn* c : conns) {
      if (!c->request_since || c->gen || c->preparing || c->events || c->close_after_flush) continue;
      const double per_byte_s = cfg.min_receive_bytes_per_s ? 1.0 / static_cast<double>(cfg.min_receive_bytes_per_s) : 0.0;
      const double allowed_s = cfg.request_receive_s + static_cast<double>(c->in.size()) * per_byte_s;
      if (std::chrono::duration<double>(now - *c->request_since).count() > allowed_s) slow.push_back(c);
    }
    for (Conn* c : slow) {
      send_error(c,
                 {408, "The request took too long to arrive: " + std::to_string(cfg.request_receive_s) + " s, and a second for each " +
                           std::to_string(cfg.min_receive_bytes_per_s) + " bytes of it.",
                  "RequestTimeoutError"},
                 false);
      c->close_after_flush = true;
      c->request_since.reset();
    }
  }

  // A lingering connection's input: read and dropped (budgeted per wake-up as on_readable is); closed at its end.
  void drop_input(Conn* c) {
    char scratch[64 * 1024];
    for (size_t budget = 4u << 20; budget > 0;) {
      const ssize_t r = ::recv(c->fd, scratch, sizeof scratch, 0);
      if (r > 0) {
        budget -= std::min(budget, static_cast<size_t>(r));
        continue;
      }
      if (r < 0 && errno == EINTR) continue;
      if (r < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) return;
      return close_conn(c);  // end of stream or an error: the client has read the answer and left
    }
  }

  void on_readable(Conn* c) {
    c->last_activity = std::chrono::steady_clock::now();
    if (c->linger_until) return drop_input(c);
    bool eof = false;
    size_t budget = 4u << 20;  // per wake-up, so one uploader cannot starve the rest
    while (budget > 0) {
      const size_t old = c->in.size();
      constexpr size_t kChunk = 64 * 1024;
      c->in.resize(old + kChunk);
      const ssize_t r = ::recv(c->fd, c->in.data() + old, kChunk, 0);
      if (r > 0) {
        c->in.resize(old + static_cast<size_t>(r));
        budget -= std::min(budget, static_cast<size_t>(r));
        if (static_cast<size_t>(r) < kChunk) break;
        continue;
      }
      c->in.resize(old);
      if (r == 0) eof = true;
      else if (errno == EINTR) continue;
      else if (errno != EAGAIN && errno != EWOULDBLOCK) eof = true;
      break;
    }
    // Input queued behind a running request is bounded too.
    if (c->in.size() > cfg.limits.max_body_bytes + cfg.limits.max_header_bytes) {
      close_conn(c);
      return;
    }
    if (!c->in.empty() && !c->request_since) c->request_since = c->last_activity;
    if (eof) {
      // A peer that closes (or half-closes) is treated as gone: its request is
      // cancelled so its KV is freed now.
      close_conn(c);
      return;
    }
    process_input(c);
  }

  void process_input(Conn* c) {
    while (!c->closed && !c->gen && !c->preparing && !c->events && !c->close_after_flush && !c->in.empty()) {
      const auto st = c->parser.feed(c->in);
      if (st == http::RequestParser::Status::need_more) {
        if (c->parser.head_done() && !c->head_checked) {
          c->head_checked = true;
          if (const std::optional<ApiError> refusal = refused_from_head(*c, c->parser.request())) {
            send_error(c, *refusal, false);  // the body is never read: the connection closes after the answer
            c->close_after_flush = true;
            return;
          }
        }
        if (c->parser.wants_continue() && !c->continue_sent) {
          c->out += "HTTP/1.1 100 Continue\r\n\r\n";
          c->continue_sent = true;
          mark_dirty(c);
        }
        return;
      }
      if (st == http::RequestParser::Status::error) {
        ApiError e{c->parser.error_status(), c->parser.error_message()};
        send_json(c, e.status, error_body(e), false);
        c->close_after_flush = true;
        return;
      }
      http::Request req = std::move(c->parser.request());
      c->in.erase(0, c->parser.consumed());
      c->parser.reset();
      c->continue_sent = false;
      c->head_checked = false;
      const bool ka = req.keep_alive;
      handle(c, req);
      c->bearer_judged = false;
      restart_request_clock(c);
      // an answer written right away (no generation running) to a Connection: close request
      // closes once it is flushed; a generation closes in response_done, an events stream when its client leaves
      if (!ka && !c->gen && !c->preparing && !c->events) c->close_after_flush = true;
    }
  }

  void mark_dirty(Conn* c) {
    if (!c->dirty) {
      c->dirty = true;
      dirty.push_back(c);
    }
  }

  void set_epollout(Conn* c, bool on) {
    if (c->epollout == on) return;
    epoll_event ev{};
    ev.events = EPOLLIN | EPOLLRDHUP | (on ? EPOLLOUT : 0u);
    ev.data.ptr = c;
    epoll_ctl(epfd, EPOLL_CTL_MOD, c->fd, &ev);
    c->epollout = on;
  }

  void flush(Conn* c) {
    while (c->out_off < c->out.size()) {
      const ssize_t w = ::send(c->fd, c->out.data() + c->out_off, c->out.size() - c->out_off, MSG_NOSIGNAL);
      if (w > 0) {
        c->out_off += static_cast<size_t>(w);
        continue;
      }
      if (w < 0 && errno == EINTR) continue;
      if (w < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) {
        if (c->out.size() - c->out_off > cfg.max_output_buffer) {
          close_conn(c);
          return;
        }
        set_epollout(c, true);
        return;
      }
      close_conn(c);
      return;
    }
    c->out.clear();
    c->out_off = 0;
    set_epollout(c, false);
    if (c->close_after_flush && !c->gen && !c->preparing && !c->linger_until) linger_close(c);
  }

  // After a closing answer is flushed: ends the write side (the client reads the answer, then end of stream) and drops
  // what the client still sends for up to kLinger. Closing at once with unread input sends a reset, which can destroy
  // the answer (a 401 or 413 sent from the head, a 408) before the client reads it.
  void linger_close(Conn* c) {
    ::shutdown(c->fd, SHUT_WR);
    c->in.clear();
    c->in.shrink_to_fit();
    c->linger_until = clock::now() + kLinger;
  }

  // Loop thread, every turn: closes the lingering connections whose time is up.
  void sweep_lingering() {
    const auto now = clock::now();
    std::vector<Conn*> done;
    for (Conn* c : conns)
      if (c->linger_until && now >= *c->linger_until) done.push_back(c);
    for (Conn* c : done) close_conn(c);
  }

  void close_conn(Conn* c) {
    if (c->closed) return;
    c->closed = true;
    if (Gen* g = c->gen) {
      g->conn = nullptr;
      for (auto& ch : g->choices)
        if (!ch->done) engine.cancel(ch->engine_id);
      c->gen = nullptr;
    }
    if (c->events) {
      std::erase_if(events_clients, [c](const std::unique_ptr<EventsClient>& e) { return e->conn == c; });
      c->events = nullptr;
    }
    if (c->prep) c->prep->abandoned = true;
    epoll_ctl(epfd, EPOLL_CTL_DEL, c->fd, nullptr);
    ::close(c->fd);
    c->fd = -1;
    conns.erase(c);
    if (!c->peer.loopback) {
      const auto it = conns_by_address.find(c->peer.address);
      if (it != conns_by_address.end() && --it->second == 0) conns_by_address.erase(it);
    }
    if (!c->preparing) graveyard.push_back(c);  // else deleted when its prepare thread is done
  }

  // Called when the connection's current response is complete.
  void response_done(Conn* c, bool keep_alive) {
    c->gen = nullptr;
    c->last_activity = std::chrono::steady_clock::now();
    if (!keep_alive) c->close_after_flush = true;
    restart_request_clock(c);
    mark_dirty(c);
    process_input(c);  // a pipelined request may be waiting
  }

  std::string cors() const {
    if (cfg.cors_origin.empty()) return {};
    return "Access-Control-Allow-Origin: " + cfg.cors_origin + "\r\n";
  }

  std::string cors_preflight() const {
    if (cfg.cors_origin.empty()) return {};
    return "Access-Control-Allow-Origin: " + cfg.cors_origin +
           "\r\nAccess-Control-Allow-Methods: GET, POST, DELETE, OPTIONS\r\n"
           "Access-Control-Allow-Headers: Authorization, Content-Type, OpenAI-Beta\r\n"
           "Access-Control-Max-Age: 86400\r\n";
  }

  void send_json(Conn* c, int status, const std::string& body, bool keep_alive, bool head_only = false) {
    http::write_head(c->out, status, "application/json", body.size(), keep_alive, cors());
    if (!head_only) c->out += body;
    mark_dirty(c);
  }

  void send_error(Conn* c, const ApiError& e, bool keep_alive) {
    if (!e.retry_after_s) return send_json(c, e.status, error_body(e), keep_alive);
    const std::string body = error_body(e);
    http::write_head(c->out, e.status, "application/json", body.size(), keep_alive, cors() + "Retry-After: " + std::to_string(*e.retry_after_s) + "\r\n");
    c->out += body;
    mark_dirty(c);
  }

  // ------------------------------------------------------------------ routes

  void handle(Conn* c, http::Request& req) {
    const bool ka = req.keep_alive;
    const std::string& p = req.path;
    const bool get = req.method == "GET";
    const bool head = req.method == "HEAD";
    const bool post = req.method == "POST";
    if (req.method == "OPTIONS") {  // CORS preflight: 204, no body
      http::write_head(c->out, 204, "", 0, ka, cors_preflight());
      mark_dirty(c);
      return;
    }
    if (!c->bearer_judged)
      if (std::optional<ApiError> refused = bearer_backoff(*c, req)) return send_error(c, *refused, ka);
    if (!keys_admit(*c, req)) return send_error(c, key_refusal(), ka);
    if (p.starts_with(kConsolePrefix)) return handle_console(c, req);
    if (p == "/v1/chat/completions" || p == "/v1/completions") {
      if (!post) return send_error(c, {405, "Method Not Allowed", "MethodNotAllowed"}, ka);
      if (refused_while_draining(c, ka)) return;
      return start_generation(c, req, p == "/v1/chat/completions");
    }
    if (p == "/v1/responses") {  // stateless Responses API over the chat path
      if (!post) return send_error(c, {405, "Method Not Allowed", "MethodNotAllowed"}, ka);
      if (refused_while_draining(c, ka)) return;
      return start_generation(c, req, true, true);
    }
    if (p.rfind("/v1/responses/", 0) == 0) {  // retrieve / cancel / delete: nothing is stored
      const std::string id = p.substr(std::strlen("/v1/responses/"));
      return send_error(c, {404, "Response with id '" + id.substr(0, id.find('/')) + "' not found.", "NotFoundError", "response_id"}, ka);
    }
    if (!get && !head) {
      if (p == "/health" || p == "/ping" || p == "/v1/models" || p == "/metrics" || p == "/version" ||
          p.rfind("/v1/models/", 0) == 0)
        return send_error(c, {405, "Method Not Allowed", "MethodNotAllowed"}, ka);
      return send_error(c, {404, "Not Found", "NotFoundError"}, ka);
    }
    if (p == "/health" || p == "/ping") {
      http::write_head(c->out, 200, "", 0, ka, cors());
      mark_dirty(c);
      return;
    }
    if (p == "/version") return send_json(c, 200, version_body(), ka, head);
    if (p == "/v1/models") return send_json(c, 200, models_body(), ka, head);
    if (p.rfind("/v1/models/", 0) == 0) {  // retrieve one model
      const std::string id = p.substr(std::strlen("/v1/models/"));
      if (!serve::names_model(id, engine.model().name))
        return send_error(c, {404, "The model `" + id + "` does not exist.", "NotFoundError", "model"}, ka);
      return send_json(c, 200, model_body(), ka, head);
    }
    if (p == "/metrics") {
      const std::string body = metrics_body();
      http::write_head(c->out, 200, "text/plain; version=0.0.4; charset=utf-8", body.size(), ka, cors());
      if (!head) c->out += body;
      mark_dirty(c);
      return;
    }
    send_error(c, {404, "Not Found", "NotFoundError"}, ka);
  }

  // ------------------------------------------------------------------ access

  // A request carrying the admin token (XEN_ADMIN_TOKEN) as its bearer.
  bool admin_token_ok(const http::Request& req) const {
    return !cfg.admin_token.empty() && util::equal_constant_time(bearer_of(req), cfg.admin_token);
  }
  // Admins (the requests log, sessions, drain, request ids in the events stream): the admin token, or a program of this machine
  // calling directly while loopback trust is on (local_caller.hpp: no proxy relayed it, no web page sent it).
  bool is_admin(const Conn& c, const http::Request& req) const {
    return admin_token_ok(req) || (cfg.loopback_admin && c.peer.loopback && !loopback_doubt(req));
  }
  // The 401 of an admin endpoint, saying why this caller is not an admin and how to become one.
  ApiError not_admin(const Conn& c, const http::Request& req) const {
    std::string text = "This endpoint is for admins: send Authorization: Bearer <the server's admin token (XEN_ADMIN_TOKEN)>";
    if (!cfg.loopback_admin) text += ". Programs on this machine need it too (XEN_LOOPBACK_ADMIN=0).";
    else if (!c.peer.loopback) text += ", or call it from a program on this machine.";
    else if (const std::optional<std::string> doubt = loopback_doubt(req)) text += ". This request came over loopback, but " + *doubt + ".";
    return {401, text, "AuthenticationError"};
  }

  // The OpenAI endpoints with keys required (XEN_API_KEYS_FILE, "require": true): an enabled key or the admin token.
  bool key_admits(const http::Request& req) {
    if (keys.mode() != KeysMode::required) return true;
    return admin_token_ok(req) || keys.name_of(bearer_of(req)).has_value();
  }
  // With keys required: the OpenAI endpoints take an enabled key or the admin token; /metrics and the status
  // endpoints (they show every setting, the model's folder and each slot's work) also take an admin, which a program
  // on this machine is. /health, /ping and /version stay open for probes.
  bool keys_admit(const Conn& c, const http::Request& req) {
    if (keys.mode() != KeysMode::required) return true;
    if (req.path.starts_with("/v1/")) return key_admits(req);
    if (is_status_path(req.path)) return key_admits(req) || is_admin(c, req);
    return true;
  }
  static bool is_status_path(std::string_view p) {
    if (p == "/metrics") return true;
    if (!p.starts_with(kConsolePrefix)) return false;
    const std::string_view route = p.substr(kConsolePrefix.size());
    return route == "status" || route == "config" || route == "stats" || route == "events";
  }
  static ApiError key_refusal() {
    return {401, "This server needs an API key: send Authorization: Bearer KEY with a key that is on in its keys file.", "AuthenticationError"};
  }

  // The answer to a request that its head alone refuses, before its body is read; nullopt = read on. A keyless
  // request while keys are required: its body could be 256 MiB the server has no use for. A wrong token, or an address
  // waiting out its wrong tokens: the same.
  std::optional<ApiError> refused_from_head(Conn& c, const http::Request& req) {
    c.bearer_judged = true;
    if (std::optional<ApiError> refused = bearer_backoff(c, req)) return refused;
    if (!keys_admit(c, req)) return key_refusal();
    return std::nullopt;
  }

  // Wrong bearer tokens where a bearer decides what a request may do: past the backoff's free tries, an address's
  // next tries wait (429 with Retry-After) and are not judged, so the admin token and the API keys cannot be guessed
  // at line rate (util/failure_backoff.hpp). A right token starts the address over; a wrong one that counts is
  // refused (401). Once per request, from its head.
  std::optional<ApiError> bearer_backoff(const Conn& c, const http::Request& req) {
    const std::string_view bearer = bearer_of(req);
    if (bearer.empty() || !bearer_decides(req)) return std::nullopt;
    const auto now = clock::now();
    if (bearer_failures.clients() > 0) bearer_failures.expire(now);
    const std::string client = backoff_client(c.peer.address, c.peer.loopback, req);
    if (const std::optional<clock::duration> left = bearer_failures.wait_left(client, now)) {
      const long long wait_s = util::wait_seconds(*left);
      ApiError e{429, "Too many wrong tokens from this address. Wait " + std::to_string(wait_s) + " s, then try again.", "TooManyRequestsError"};
      e.retry_after_s = wait_s;
      return e;
    }
    if (admin_token_ok(req) || keys.name_of(bearer).has_value()) bearer_failures.forget(client);
    else if (wrong_bearer_counts(c, req)) {
      bearer_failures.note_failure(client, now);
      return wrong_bearer_refusal();
    }
    return std::nullopt;
  }
  // A wrong bearer that counted is refused wherever it was sent. The events stream would otherwise serve it as a
  // caller without a token, and a client holding a stale token (a console that adopted a server started with another
  // one) would never learn it and keep adding wrong tokens against its address.
  static ApiError wrong_bearer_refusal() {
    return {401, "The bearer token is neither this server's admin token (XEN_ADMIN_TOKEN) nor an API key that is on. Send the right one, or no Authorization header where none is needed.",
            "AuthenticationError"};
  }
  // Whether a wrong bearer cost the request something: a key path with keys required refuses it (loopback callers
  // too); elsewhere only a caller that is not an admin without it. A program of this machine that sends a stale token
  // to the requests log still gets it, and its address must not start waiting for that.
  bool wrong_bearer_counts(const Conn& c, const http::Request& req) {
    if (keys.mode() == KeysMode::required && req.path.starts_with("/v1/")) return true;
    return !is_admin(c, req);
  }
  // Where a request's bearer decides: with keys required, every path keys_admit guards; always, the routes whose
  // answer depends on being an admin (requests, sessions, drain, events).
  bool bearer_decides(const http::Request& req) {
    if (keys.mode() == KeysMode::required && (req.path.starts_with("/v1/") || is_status_path(req.path))) return true;
    return is_admin_route(req.path);
  }
  static bool is_admin_route(std::string_view p) {
    if (!p.starts_with(kConsolePrefix)) return false;
    const std::string_view route = p.substr(kConsolePrefix.size());
    return route == "requests" || route == "sessions" || route.starts_with(kSessionPrefix) || route == "drain" || route == "events";
  }

  // Who sent a request (the requests log, the events stream): its API key's name; the name the admin gives it
  // (X-Xenithium-Client with the admin token: a loopback peer alone could take another program's name); its address.
  std::string client_of(const Conn& c, const http::Request& req) {
    if (std::optional<std::string> key = keys.name_of(bearer_of(req))) return *key;
    if (const std::string* named = req.header("x-xenithium-client"); named && admin_token_ok(req) && valid_client_name(*named)) return *named;
    return c.peer.address;
  }

  // ------------------------------------------------------------------ the console's endpoints

  api::ServerView view() { return {.cfg = cfg, .model = engine.model(), .state = state, .started_at_ms = started_at_ms, .keys = keys.mode()}; }

  // GET /xenithium/v1/{status,config,stats,events,requests,sessions}, POST /xenithium/v1/drain, DELETE /xenithium/v1/sessions/<id>.
  void handle_console(Conn* c, const http::Request& req) {
    const bool ka = req.keep_alive, head = req.method == "HEAD", get = head || req.method == "GET";
    const std::string_view route = std::string_view(req.path).substr(kConsolePrefix.size());
    const ApiError wrong_method{405, "Method Not Allowed", "MethodNotAllowed"};
    if (route == "drain") return req.method == "POST" ? drain(c, req) : send_error(c, wrong_method, ka);
    if (route.starts_with(kSessionPrefix)) return req.method == "DELETE" ? delete_session(c, req, route.substr(kSessionPrefix.size())) : send_error(c, wrong_method, ka);
    if (route != "status" && route != "config" && route != "stats" && route != "events" && route != "requests" && route != "sessions")
      return send_error(c, {404, "Not Found", "NotFoundError"}, ka);
    if (!get) return send_error(c, wrong_method, ka);
    if (route == "status") return send_json(c, 200, json::dump(api::status_body(view(), engine.stats(), api::unix_ms())), ka, head);
    if (route == "config") return send_json(c, 200, json::dump(api::config_body(view())), ka, head);
    if (route == "stats") return send_json(c, 200, json::dump(api::stats_body(view(), engine.stats(), api::unix_ms())), ka, head);
    if (route == "requests") return requests(c, req, head);
    if (route == "sessions") {
      if (!is_admin(*c, req)) return send_error(c, not_admin(*c, req), ka);
      return send_json(c, 200, json::dump(api::sessions_body(engine.sessions(), engine.stats().kv_store)), ka, head);
    }
    open_events_stream(c, req, head);
  }

  // GET /xenithium/v1/requests?since_ms=&limit= (admin): the finished requests after since_ms, oldest first.
  void requests(Conn* c, const http::Request& req, bool head) {
    const bool ka = req.keep_alive;
    if (!is_admin(*c, req)) return send_error(c, not_admin(*c, req), ka);
    bool bad = false;
    const std::optional<long long> since = query_int(req.query, "since_ms", bad);
    const std::optional<long long> limit = query_int(req.query, "limit", bad);
    if (bad || (limit && (*limit < 1 || *limit > static_cast<long long>(RequestLog::kCapacity))))
      return send_error(c, {400, "limit must be an integer in [1, " + std::to_string(RequestLog::kCapacity) + "] and since_ms a Unix time in ms", "BadRequestError", "limit"}, ka);
    Value list = Value::array();
    for (const RequestRecord* r : request_log.since(since.value_or(std::numeric_limits<long long>::min()), limit ? static_cast<size_t>(*limit) : RequestLog::kDefaultLimit))
      list.push(to_json(*r));
    Value body = Value::object();
    body.set("schema", Value::string("xenithium.requests/1"));
    body.set("requests", std::move(list));
    send_json(c, 200, json::dump(body), ka, head);
  }

  // DELETE /xenithium/v1/sessions/<id> (admin; the id percent-encoded): the engine forgets the chat's cache on every level.
  void delete_session(Conn* c, const http::Request& req, std::string_view encoded) {
    const bool ka = req.keep_alive;
    if (!is_admin(*c, req)) return send_error(c, not_admin(*c, req), ka);
    const std::optional<std::string> id = percent_decode(encoded);
    if (!id) return send_error(c, {400, "the session id in the path has a bad percent escape", "BadRequestError", "session_id"}, ka);
    if (id->empty() || !engine.delete_session(*id)) return send_error(c, {404, "This server holds no session with this id.", "NotFoundError", "session_id"}, ka);
    Value body = Value::object();
    body.set("schema", Value::string("xenithium.sessions/1"));
    body.set("deleted", Value::boolean(true));
    body.set("id", Value::string(*id));
    send_json(c, 200, json::dump(body), ka);
  }

  // POST /xenithium/v1/drain {"timeout_s": N} (admin): from now on new generation requests get 503 with Retry-After;
  // the running and waiting ones finish, and the events stream says when the server is idle. A second call answers
  // the same and keeps the first deadline. The server keeps answering everything else (the launcher restarts it).
  void drain(Conn* c, const http::Request& req) {
    const bool ka = req.keep_alive;
    if (!is_admin(*c, req)) return send_error(c, not_admin(*c, req), ka);
    long long timeout_s = kDrainDefaultS;
    if (!req.body.empty()) {
      Value body;
      if (!json::parse(req.body, body) || !body.is_object())
        return send_error(c, {400, "the drain body must be a JSON object: {\"timeout_s\": N}", "BadRequestError"}, ka);
      bool present = false;
      ApiError err;
      if (!read_int(body, "timeout_s", timeout_s, present, err)) return send_error(c, err, ka);
      if (timeout_s < kDrainMinS || timeout_s > kDrainMaxS)
        return send_error(c, {400, "timeout_s must be in [" + std::to_string(kDrainMinS) + ", " + std::to_string(kDrainMaxS) + "] seconds, not " + std::to_string(timeout_s),
                              "BadRequestError", "timeout_s"},
                          ka);
    }
    if (state != api::ServerState::draining) {
      state = api::ServerState::draining;
      drain_deadline_ms = api::unix_ms() + timeout_s * 1000;
      std::fprintf(stderr, "server: draining: new requests get 503 (deadline in %lld s)\n", timeout_s);
      broadcast("state", api::state_body(state, false, api::unix_ms()), false);
    }
    send_json(c, 202, json::dump(api::drain_body(state, engine.stats(), drain_deadline_ms)), ka);
  }

  // A generation request while draining: 503 with Retry-After (the seconds left of the drain, at least 1).
  bool refused_while_draining(Conn* c, bool ka) {
    if (state != api::ServerState::draining) return false;
    const long long left_s = std::max<long long>(1, (drain_deadline_ms - api::unix_ms() + 999) / 1000);
    const std::string body = error_body({503, "The server is draining for a restart and takes no new requests; retry after it is back.", "ServiceUnavailableError"});
    http::write_head(c->out, 503, "application/json", body.size(), ka, cors() + "Retry-After: " + std::to_string(left_s) + "\r\n");
    c->out += body;
    mark_dirty(c);
    return true;
  }

  // A draining server is idle once no request is left anywhere: none preparing, none in the server, none in the engine.
  void note_drain_idle() {
    if (!gens.empty() || std::any_of(conns.begin(), conns.end(), [](const Conn* c) { return c->preparing; })) return;
    const core::Stats st = engine.stats();
    if (st.running + st.waiting > 0) return;
    drain_idle = true;
    std::fprintf(stderr, "server: drained: no request left\n");
    broadcast("state", api::state_body(state, true, api::unix_ms()), false);
  }

  // GET /xenithium/v1/events?interval_ms=N: an SSE stream on this connection until the client leaves (state and the
  // active alerts first, then a tick per interval, alerts and finished requests as they happen, a comment line as a
  // heartbeat). Request ids, clients and `request` events only for admins.
  void open_events_stream(Conn* c, const http::Request& req, bool head) {
    const bool ka = req.keep_alive;
    const std::string headers = cors() + "Cache-Control: no-cache\r\n";
    if (head) {
      http::write_head(c->out, 200, "text/event-stream", 0, ka, headers);
      mark_dirty(c);
      return;
    }
    bool bad = false;
    const std::optional<long long> asked = query_int(req.query, "interval_ms", bad);
    if (bad) return send_error(c, {400, "interval_ms must be an integer (ms, " + std::to_string(kTickMinMs) + " to " + std::to_string(kTickMaxMs) + ")", "BadRequestError", "interval_ms"}, ka);
    const bool admin = is_admin(*c, req);
    if (const size_t places = admin ? kMaxEventsClients : kMaxEventsClients - kAdminEventsClients; events_clients.size() >= places)
      return send_error(c,
                        {503,
                         "This server feeds at most " + std::to_string(places) + " event streams" +
                             (admin ? "" : " to callers that are not admins (" + std::to_string(kAdminEventsClients) + " more are kept for admins)") +
                             "; close one and retry.",
                         "ServiceUnavailableError"},
                        ka);
    const auto now = clock::now();
    auto e = std::make_unique<EventsClient>();
    e->conn = c;
    e->interval_ms = static_cast<int>(std::clamp<long long>(asked.value_or(kTickDefaultMs), kTickMinMs, kTickMaxMs));
    e->admin = admin;
    e->last = engine.stats();
    e->last_tick = e->last_write = now;
    e->next_tick = now + std::chrono::milliseconds(e->interval_ms);
    c->events = e.get();
    http::write_chunked_head(c->out, 200, "text/event-stream", ka, headers);
    look_at_alerts(now);
    send_event(*e, "state", api::state_body(state, drain_idle, api::unix_ms()));
    for (const Alert& a : alerts.active()) send_event(*e, "alert", alert_body(a));
    events_clients.push_back(std::move(e));
  }

  void send_event(EventsClient& e, std::string_view name, const Value& data) {
    std::string s = "event: ";
    s += name;
    s += "\ndata: ";
    json::write(data, s);
    s += "\n\n";
    http::write_chunk(e.conn->out, s);
    mark_dirty(e.conn);
    e.last_write = clock::now();
  }

  void broadcast(std::string_view name, const Value& data, bool admins_only) {
    for (auto& e : events_clients)
      if (!admins_only || e->admin) send_event(*e, name, data);
  }

  // The loop's wait: the longest sleep, or until the next events-stream tick is due.
  int loop_wait_ms() const {
    const int longest = !accepting && accept_retry_at
                            ? std::min(longest_loop_sleep_ms(), static_cast<int>(kAcceptRetry.count()))  // the accept retry
                            : longest_loop_sleep_ms();
    if (events_clients.empty()) return longest;
    const auto now = clock::now();
    auto next = now + std::chrono::milliseconds(longest);
    for (const auto& e : events_clients) next = std::min(next, e->next_tick);
    if (next <= now) return 0;
    return static_cast<int>(std::chrono::duration_cast<std::chrono::milliseconds>(next - now).count()) + 1;  // + 1: never wake before it
  }

  // Ticks and heartbeats that are due, and the alerts once per kAlertLookEvery.
  void serve_events_streams(clock::time_point now) {
    if (now - alerts_looked >= kAlertLookEvery) look_at_alerts(now);
    for (auto& e : events_clients) {
      if (now >= e->next_tick) send_tick(*e, now);
      if (now - e->last_write >= kHeartbeat) {
        http::write_chunk(e->conn->out, ": hb\n\n");
        mark_dirty(e->conn);
        e->last_write = now;
      }
    }
  }

  void look_at_alerts(clock::time_point now) {
    alerts_looked = now;
    const core::Stats st = engine.stats();
    const util::HostMem hm = util::host_mem();
    const AlertInputs in{.preemptions = st.preemptions,
                         .rejected = rejected.load(std::memory_order_relaxed),
                         .expired = st.finished_by[static_cast<int>(core::Finish::expired)],
                         .host_ram_low = hm.ok && util::host_mem_low(hm)};
    for (const Alert& a : alerts.update(in, now, api::unix_ms())) broadcast("alert", alert_body(a), false);
  }

  void send_tick(EventsClient& e, clock::time_point now) {
    const core::Stats st = engine.stats();
    const api::TickView t{.before = e.last,
                          .now = st,
                          .interval_s = std::chrono::duration<double>(now - e.last_tick).count(),
                          .interval_ms = e.interval_ms,
                          .t_ms = api::unix_ms(),
                          .max_queue = cfg.max_queue,
                          .decode_floor_ms = cfg.decode_floor ? std::optional<double>(cfg.decode_floor->ms) : std::nullopt,
                          .slots = slot_views(e.admin, now)};
    send_event(e, "tick", api::tick_body(t));
    e.last = st;
    e.last_tick = now;
    const auto interval = std::chrono::milliseconds(e.interval_ms);
    e.next_tick += interval;
    if (e.next_tick <= now) e.next_tick = now + interval;  // a late tick is not made up
  }

  // The engine's occupied slots with what the server knows of their requests (ids and clients for admins only).
  std::vector<api::SlotView> slot_views(bool admin, clock::time_point now) const {
    using ms = std::chrono::duration<double, std::milli>;
    std::vector<api::SlotView> out;
    for (const core::SlotInfo& s : engine.slots()) {
      api::SlotView v;
      v.info = s;
      if (const auto it = slots.find(s.request_id); it != slots.end()) {
        const Gen& g = *it->second.first;
        const Choice& ch = *g.choices[it->second.second];
        if (admin) {
          v.request_id = g.rid;
          v.client = g.client;
        }
        v.context_limit_tokens = g.context_limit_tokens;
        if (ch.t_first) {
          v.ttft_ms = ms(*ch.t_first - g.t_submit).count();
          const double decoding_s = std::chrono::duration<double>(now - *ch.t_first).count();
          if (ch.completion_tokens > 1 && decoding_s > 0) v.tok_s = (ch.completion_tokens - 1) / decoding_s;  // tokens after the first
        }
        if (ch.steps > 0) v.tokens_per_step = static_cast<double>(ch.completion_tokens) / ch.steps;
      }
      out.push_back(std::move(v));
    }
    return out;
  }

  // A finished request into the requests log and to the admins' events streams.
  void record_finished(const Gen& g) {
    using ms = std::chrono::duration<double, std::milli>;
    const auto now = clock::now();
    const RequestClock rc = request_clock(g);
    RequestRecord r;
    r.id = g.rid;
    r.finished_at_ms = api::unix_ms();
    r.client = g.client;
    r.prompt_tokens = rc.prompt_tokens;
    r.cached_tokens = rc.cached_tokens;
    r.cache_source = core::cache_source_name(cache_source(g));
    r.completion_tokens = rc.completion_tokens;
    r.steps = rc.steps;
    if (rc.queue_s) r.queue_ms = std::llround(*rc.queue_s * 1000.0);
    if (const std::optional<RequestTimings> t = timings_of(rc)) r.ttft_ms = std::llround(t->ttft_ms);
    r.e2e_ms = std::llround(ms(now - g.t_submit).count());
    // the first choice's reason in the log's four words (tool calls end like a stop)
    const Choice& ch0 = *g.choices.front();
    const std::string_view f = ch0.finish;
    r.finish = f == "length" || f == "abort" || f == "error" ? std::string(f) : std::string("stop");
    if (g.expired) r.finish = "error";
    if (!events_clients.empty()) broadcast("request", to_json(r), true);
    request_log.add(std::move(r));
  }

  // GET /version: the build's `git describe` (a release build: its tag, "v0.2.0"; between releases
  // "v0.2.0-5-gabc1234"), the one version source, so it always matches the "build" of /v1/models.
  std::string version_body() const {
    std::string s = "{\"version\":";
    json::write_string(cfg.build.empty() ? std::string("unknown") : cfg.build, s);
    return s + "}";
  }

  std::string model_body() const {
    const auto& m = engine.model();
    std::string s = "{\"id\":";
    json::write_string(m.name, s);
    s += ",\"object\":\"model\",\"created\":";
    append_int(s, static_cast<long long>(std::time(nullptr)));
    s += ",\"owned_by\":\"blueshift\",\"root\":";
    json::write_string(m.name, s);
    s += ",\"parent\":null,\"max_model_len\":";
    append_int(s, m.max_model_len);  // the longest ONE request (prompt + output): the context per slot
    if (!cfg.arch.empty()) {  // which model this is: its arch, and the id of its files (null when not computed)
      s += ",\"arch\":";
      json::write_string(cfg.arch, s);
      s += ",\"weights_id\":";
      if (cfg.weights_id) json::write_string(*cfg.weights_id, s);
      else s += "null";
    }
    // The KV the requests running at once share, read live (qwen35's auto pool is re-sized after the warm-up). A shared
    // pool: its tokens (a request takes pages as it grows; slots x max_model_len may exceed it). Fixed per slot: every
    // slot owns max_model_len tokens. slots 0 (a stub without a limit): no slot or pool fields.
    const core::Stats st = engine.stats();
    if (st.slots > 0) {
      const bool pool = st.kv_pool_tokens > 0;
      s += ",\"slots\":";
      append_int(s, st.slots);
      s += ",\"kv_layout\":";
      s += pool ? "\"pool\"" : "\"per_slot\"";
      s += ",\"kv_pool_tokens\":";
      append_int(s, pool ? static_cast<long long>(st.kv_pool_tokens) : static_cast<long long>(st.slots) * m.max_model_len);
    }
    // What the model runs on (benchmarks record it): the tensor-parallel width and the cards in rank order.
    if (cfg.tensor_parallel > 0) {
      s += ",\"tensor_parallel\":";
      append_int(s, cfg.tensor_parallel);
    }
    if (!cfg.devices.empty()) {
      s += ",\"devices\":[";
      for (size_t d = 0; d < cfg.devices.size(); ++d) {
        s += d ? ",{\"name\":" : "{\"name\":";
        json::write_string(cfg.devices[d].name, s);
        s += ",\"memory_bytes\":";
        append_int(s, static_cast<long long>(cfg.devices[d].memory_bytes));
        if (cfg.devices[d].memory_gb > 0) {
          s += ",\"memory_gb\":";
          append_int(s, cfg.devices[d].memory_gb);
        }
        if (!cfg.devices[d].pci.empty()) {
          s += ",\"pci\":";
          json::write_string(cfg.devices[d].pci, s);
        }
        if (!cfg.devices[d].driver.empty()) {
          s += ",\"driver\":";
          json::write_string(cfg.devices[d].driver, s);
        }
        s += "}";
      }
      s += "]";
    }
    // What it runs and how it was started (benchmarks show it, so others can run the same).
    for (const auto &[key, value] : {std::pair{",\"build\":", &cfg.build}, {",\"oneapi\":", &cfg.oneapi}, {",\"drafter\":", &cfg.drafter}})
      if (!value->empty()) {
        s += key;
        json::write_string(*value, s);
      }
    if (!cfg.machine.kernel.empty()) {
      const util::Machine &mc = cfg.machine;
      s += ",\"machine\":{\"os\":";
      json::write_string(mc.os, s);
      s += ",\"kernel\":";
      json::write_string(mc.kernel, s);
      s += ",\"cpu\":";
      json::write_string(mc.cpu, s);
      s += ",\"cpu_threads\":";
      append_int(s, mc.cpu_threads);
      s += ",\"memory_gib\":";
      append_int(s, mc.memory_gib);
      s += "}";
    }
    if (!cfg.launch_args.empty() || !cfg.launch_env.empty()) {
      s += ",\"launch\":{\"args\":[";
      for (size_t a = 0; a < cfg.launch_args.size(); ++a) {
        if (a) s += ",";
        json::write_string(cfg.launch_args[a], s);
      }
      s += "],\"env\":{";
      for (size_t e = 0; e < cfg.launch_env.size(); ++e) {
        if (e) s += ",";
        json::write_string(cfg.launch_env[e].first, s);
        s += ":";
        json::write_string(cfg.launch_env[e].second, s);
      }
      s += "}}";
    }
    s += "}";
    return s;
  }

  std::string models_body() const {
    std::string s = "{\"object\":\"list\",\"data\":[";
    s += model_body();
    s += "]}";
    return s;
  }

  // The xenithium:vision_* series (image input on): images added, cache hits, encodes, evictions, the encoder's time
  // and the host time before it by part. metric / labelled: metrics_body's writers.
  template <class Metric, class Labelled>
  static void vision_metrics(const MediaHook::Stats& v, Metric& metric, Labelled& labelled) {
    metric("xenithium:vision_images_total", "counter", "Images and video frames requests sent (repeats of one held already included).",
           static_cast<double>(v.images));
    metric("xenithium:vision_cache_hits_total", "counter", "Images found held already (same content): not encoded again.", static_cast<double>(v.hits));
    metric("xenithium:vision_encoded_total", "counter", "Images and video frames run through the vision encoder.", static_cast<double>(v.encoded));
    metric("xenithium:vision_evicted_total", "counter", "Encoded images dropped to make room for new ones.", static_cast<double>(v.evicted));
    metric("xenithium:vision_encode_seconds_total", "counter",
           "Vision encoder wall time. It runs inside prompt processing: no other request steps meanwhile.", v.encode_ms * 1e-3);
    metric("xenithium:vision_build_seconds_total", "counter", "Of the encoder's time: building its kernels for image sizes not seen before.",
           v.build_ms * 1e-3);
    const util::ImageHostMs& h = v.host;
    labelled("xenithium:vision_host_seconds_total", "Host time of the images before the encoder, by part (it lengthens their own request's time to first token).", "part",
             {{"fetch", h.fetch_ms * 1e-3}, {"decode", h.decode_ms * 1e-3}, {"resize", h.resize_ms * 1e-3}, {"patchify", h.patchify_ms * 1e-3},
              {"hash", h.hash_ms * 1e-3}});
  }

  std::string metrics_body() const {
    const core::Stats st = engine.stats();
    std::string label = "{model_name=";
    json::write_string(engine.model().name, label);
    label += "}";
    std::string s;
    auto metric = [&](const char* name, const char* type, const char* help, double v) {
      s += "# HELP ";
      s += name;
      s += " ";
      s += help;
      s += "\n# TYPE ";
      s += name;
      s += " ";
      s += type;
      s += "\n";
      s += name;
      s += label;
      char b[48];
      std::snprintf(b, sizeof(b), " %.17g\n", v);
      s += b;
    };
    metric("vllm:num_requests_running", "gauge", "Requests in decode.", st.running);
    metric("vllm:num_requests_waiting", "gauge", "Requests waiting to be scheduled.", st.waiting);
    if (st.kv_pool_tokens > 0) {  // the shared KV pool
      metric("vllm:kv_cache_usage_perc", "gauge", "KV pool usage (1 = full).", static_cast<double>(st.kv_used_tokens) / static_cast<double>(st.kv_pool_tokens));
      metric("vllm:num_preemptions_total", "counter", "Requests preempted to free KV pages.", static_cast<double>(st.preemptions));
      metric("xenithium:kv_pool_tokens", "gauge", "Tokens of KV in the shared pool.", static_cast<double>(st.kv_pool_tokens));
      metric("xenithium:kv_used_tokens", "gauge", "Pool tokens held by running requests (and parked prefix-cache sequences).", static_cast<double>(st.kv_used_tokens));
    }
    // the prefix cache (tokens: the prompts looked up, the prompt tokens continued from cached states)
    metric("vllm:prefix_cache_queries_total", "counter", "Prompt tokens of the requests looked up in the prefix cache.", static_cast<double>(st.prefix_queries));
    metric("vllm:prefix_cache_hits_total", "counter", "Prompt tokens continued from the prefix cache instead of prefilled.", static_cast<double>(st.prefix_hits));
    metric("xenithium:prefix_cache_snapshots", "gauge", "Sequence-state snapshots the prefix cache holds.", static_cast<double>(st.prefix_snapshots));
    metric("xenithium:prefix_cache_live_total", "counter", "Requests continued from a parked slot's live state.", static_cast<double>(st.prefix_live));
    metric("xenithium:prefix_cache_restores_total", "counter", "Requests continued from a snapshot on its own slot.", static_cast<double>(st.prefix_restores));
    metric("xenithium:prefix_cache_forks_total", "counter", "Requests continued from a snapshot with the KV copied to another slot.", static_cast<double>(st.prefix_forks));
    metric("xenithium:prefix_cache_holds_total", "counter", "Requests that waited for a running request to prefill their common prefix.", static_cast<double>(st.prefix_holds));
    metric("xenithium:kv_lend_park_drops_total", "counter", "Parked sequences dropped by the KV-lending park timeout (their pages lent to experts again).",
           static_cast<double>(st.lend_park_drops));
    metric("xenithium:kv_lend_pressure_drops_total", "counter", "Parked sequences dropped so a reservation keeps the lent experts.",
           static_cast<double>(st.lend_pressure_drops));
    if (st.kv_store.on)
      for (const api::KvStoreFigure& f : api::kv_store_figures())
        metric(("xenithium:kv_store_" + std::string(f.name) + (f.counter ? "_total" : "")).c_str(), f.counter ? "counter" : "gauge", std::string(f.help).c_str(),
               static_cast<double>(st.kv_store.*f.value));
    metric("vllm:prompt_tokens_total", "counter", "Prefill tokens processed.", static_cast<double>(st.prompt_tokens));
    metric("vllm:generation_tokens_total", "counter", "Tokens generated.", static_cast<double>(st.generation_tokens));
    metric("vllm:spec_decode_num_drafts_total", "counter", "Speculative steps, one per request.",
           static_cast<double>(st.spec_drafts));
    metric("vllm:spec_decode_num_accepted_tokens_total", "counter", "Accepted draft tokens.",
           static_cast<double>(st.spec_accepted_tokens));
    metric("vllm:spec_decode_num_draft_tokens_total", "counter", "Proposed draft tokens.",
           static_cast<double>(st.spec_draft_tokens));
    metric("xenithium:lookup_steps_total", "counter", "Speculative steps drafted by lookup (XEN_LOOKUP), one per request.",
           static_cast<double>(st.lookup_steps));
    metric("xenithium:lookup_accepted_tokens_total", "counter", "Accepted lookup draft tokens.",
           static_cast<double>(st.lookup_accepted_tokens));
    {  // per draft position: [i] / [i - 1] is position i's conditional acceptance
      const char* name = "vllm:spec_decode_num_accepted_tokens_per_pos_total";
      s += "# HELP ";
      s += name;
      s += " Accepted draft tokens by draft position.\n# TYPE ";
      s += name;
      s += " counter\n";
      // depth = draft tokens per speculative step (the stub engine reports none: no lines)
      const int npos = st.spec_drafts ? static_cast<int>(std::min<uint64_t>(core::Stats::kSpecPositions,
                                                                            st.spec_draft_tokens / st.spec_drafts))
                                      : 0;
      for (int i = 0; i < npos; ++i) {
        s += name;
        s += label.substr(0, label.size() - 1);
        s += ",position=\"";
        s += std::to_string(i);
        s += "\"}";
        char b[48];
        std::snprintf(b, sizeof(b), " %.17g\n", static_cast<double>(st.spec_accepted_at[i]));
        s += b;
      }
    }
    metric("xenithium:engine_steps_total", "counter", "Engine steps.", static_cast<double>(st.steps));
    {  // host RAM as /metrics: the engine's status line and the watchdog's warning already print it; a steady climb ends in the kernel's OOM kill (exit 137)
      const util::HostMem hm = util::host_mem();
      metric("process_resident_memory_bytes", "gauge", "Resident memory of the server process (host RAM; driver-pinned buffers are not in it).",
             static_cast<double>(util::self_rss()));
      if (hm.ok) {
        metric("xenithium:host_memory_available_bytes", "gauge", "Host RAM available (MemAvailable).", static_cast<double>(hm.available));
        metric("xenithium:host_memory_total_bytes", "gauge", "Host RAM (MemTotal).", static_cast<double>(hm.total));
      }
    }
    metric("xenithium:requests_finished_total", "counter", "Requests finished.",
           static_cast<double>(st.requests_finished));
    metric("xenithium:server_live_requests", "gauge", "Requests the server is tracking.",
           static_cast<double>(gens.size()));
    metric("xenithium:request_slots", "gauge", "Requests the engine runs at once (0 = unlimited).", st.slots);
    metric("xenithium:requests_rejected_total", "counter", "Requests refused with 429 because the queue was full.",
           static_cast<double>(rejected.load(std::memory_order_relaxed)));
    {  // every request's last event by reason (queue cancels and queue-deadline expiries included)
      const char* name = "xenithium:requests_ended_total";
      s += "# HELP ";
      s += name;
      s += " Requests that ended, by finish reason.\n# TYPE ";
      s += name;
      s += " counter\n";
      for (int i = 1; i < core::Stats::kFinishKinds; ++i) {
        s += name;
        s += label.substr(0, label.size() - 1);
        s += ",finished_reason=\"";
        s += core::finish_name(static_cast<core::Finish>(i));
        s += "\"}";
        char b[48];
        std::snprintf(b, sizeof(b), " %.17g\n", static_cast<double>(st.finished_by[i]));
        s += b;
      }
    }
    auto histogram = [&](const char* name, const char* help, const auto& h) {
      s += "# HELP ";
      s += name;
      s += " ";
      s += help;
      s += "\n# TYPE ";
      s += name;
      s += " histogram\n";
      uint64_t cum = 0;
      char b[96];
      for (int i = 0; i <= h.kBounds; ++i) {
        cum += h.bucket[i];
        s += name;
        s += "_bucket";
        s += label.substr(0, label.size() - 1);
        if (i < h.kBounds) std::snprintf(b, sizeof(b), ",le=\"%g\"} %llu\n", h.bounds[i],
                                         static_cast<unsigned long long>(cum));
        else std::snprintf(b, sizeof(b), ",le=\"+Inf\"} %llu\n", static_cast<unsigned long long>(cum));
        s += b;
      }
      s += name;
      s += "_sum";
      s += label;
      std::snprintf(b, sizeof(b), " %.17g\n", h.sum);
      s += b;
      s += name;
      s += "_count";
      s += label;
      std::snprintf(b, sizeof(b), " %llu\n", static_cast<unsigned long long>(h.count));
      s += b;
    };
    histogram("vllm:request_queue_time_seconds", "Time a request waited for a slot.", st.queue_time);
    histogram("vllm:request_prefill_time_seconds", "Time from admission to the first token.", st.prefill_time);
    histogram("vllm:time_to_first_token_seconds", "Time from submission to the first token.", st.ttft);
    histogram("vllm:e2e_request_latency_seconds", "Time from submission to the last event.", st.e2e);
    histogram("xenithium:request_prepare_seconds", "Time per request to prepare it: JSON parse, checks, chat template, tokenizer, grammar (on a prepare thread since round 25).", prepare_hist);
    // a counter split by one label: one line per (label value, value) pair
    auto labelled = [&](const char* name, const char* help, const char* key, std::initializer_list<std::pair<const char*, double>> values) {
      s += "# HELP ";
      s += name;
      s += " ";
      s += help;
      s += "\n# TYPE ";
      s += name;
      s += " counter\n";
      for (const auto& [value_name, v] : values) {
        s += name;
        s += label.substr(0, label.size() - 1);
        s += ",";
        s += key;
        s += "=\"";
        s += value_name;
        s += "\"}";
        char b[48];
        std::snprintf(b, sizeof(b), " %.17g\n", v);
        s += b;
      }
    };
    {  // the step thread's wall time by phase (they add up to its running time)
      const core::LoopSeconds& l = st.loop_s;
      labelled("xenithium:loop_seconds_total",
               "Step-thread wall time by phase: prefill calls, prefix-cache snapshots copied back (restore), decode steps and the loop's own work, "
               "waiting for requests (idle).",
               "phase", {{"prefill", l.prefill_s}, {"restore", l.restore_s}, {"decode", l.decode_s}, {"idle", l.idle_s}});
    }
    histogram("xenithium:step_seconds", "Wall time of each decode step (a speculative verify with its accept, or a plain step).", st.decode_step);
    metric("xenithium:prompt_tokens_computed_total", "counter", "Prompt tokens the model prefilled (prefix-cache hits not; a recompute after a preemption again).",
           static_cast<double>(st.prompt_tokens_computed));
    if (const auto vs = cfg.media ? cfg.media->stats() : std::nullopt) vision_metrics(*vs, metric, labelled);
    if (cfg.decode_floor)  // a gauge only when known: a scraper reads an absent series as no floor, never as 0 s
      metric("xenithium:decode_floor_seconds", "gauge", "The lightest decode step's reads on one card over the card's read bandwidth: no decode step is faster.",
             std::chrono::duration<double>(std::chrono::duration<double, std::milli>(cfg.decode_floor->ms)).count());
    return s;
  }

  // ------------------------------------------------------------------ generation

  // Activation steering (a server with --steering): on unless the request says `"steering": false`; a string names one of
  // the bundle's profiles. The prompt's own end says whether the reply starts inside a thinking block.
  bool read_steering(const Value& r, const std::vector<int32_t>& prompt, bool chat, core::SteerParams& out, ApiError& err) const {
    const auto& model = engine.model();
    const Value* v = r.get("steering");
    if (v && v->is_null()) v = nullptr;
    if (v && !v->is_bool() && !v->is_string()) return err = {400, "steering must be a boolean or a profile's name", "BadRequestError", "steering"}, false;
    if (!model.steering) {
      if (v && (v->is_string() || v->b)) return err = {400, "this server has no steering bundle (--steering)", "BadRequestError", "steering"}, false;
      return true;
    }
    out.on = !v || v->is_string() || v->b;
    if (v && v->is_string()) {
      // the bundle's profile names are lower case (model/ocast reads them so): a request's name matches in any case
      const auto same_name = [&](const std::string& n) {
        const auto folded = [](char c) { return std::tolower(static_cast<unsigned char>(c)); };
        return std::ranges::equal(n, v->str, {}, folded, folded);
      };
      const auto& names = *model.steering;
      if (std::ranges::none_of(names, same_name)) {
        std::string have;
        for (const auto& n : names) have += (have.empty() ? "" : ", ") + n;
        return err = {400, "no steering profile \"" + v->str + "\" (the bundle's: " + have + ")", "BadRequestError", "steering"}, false;
      }
      out.profile = v->str;
    }
    const Value* kw = r.get_object("chat_template_kwargs");
    const Value* effort = r.get("reasoning_effort");
    if ((!effort || !effort->is_string()) && kw) effort = kw->get("reasoning_effort");
    if (effort && effort->is_string() && effort->str != "auto") out.effort = effort->str;
    const auto known = [](int32_t token) { return token >= 0 ? std::optional<int32_t>(token) : std::nullopt; };
    out.think_open = known(think_begin);
    out.think_close = known(think_end);
    for (size_t i = prompt.size(); i-- > 0;) {
      if (prompt[i] == think_end || (chat && prompt[i] == im_start)) break;
      if (prompt[i] == think_begin) {
        out.in_think = true;
        break;
      }
    }
    return true;
  }

  bool parse_sampling(const Value& r, bool chat, size_t prompt_len, core::SamplingParams& sp,
                      std::vector<std::string>& stops, ApiError& err) {
    const auto& model = engine.model();
    sp = model.default_sampling;
    double d;
    d = sp.temperature;
    if (!read_number(r, "temperature", d, err)) return false;
    if (d < 0) return err = {400, "temperature must be non-negative", "BadRequestError", "temperature"}, false;
    sp.temperature = static_cast<float>(d);
    d = sp.top_p;
    if (!read_number(r, "top_p", d, err)) return false;
    if (!(d > 0 && d <= 1)) return err = {400, "top_p must be in (0, 1]", "BadRequestError", "top_p"}, false;
    sp.top_p = static_cast<float>(d);
    d = sp.min_p;
    if (!read_number(r, "min_p", d, err)) return false;
    if (d < 0 || d > 1) return err = {400, "min_p must be in [0, 1]", "BadRequestError", "min_p"}, false;
    sp.min_p = static_cast<float>(d);
    d = sp.repetition_penalty;
    if (!read_number(r, "repetition_penalty", d, err)) return false;
    if (d <= 0) return err = {400, "repetition_penalty must be positive", "BadRequestError", "repetition_penalty"}, false;
    sp.repetition_penalty = static_cast<float>(d);
    d = sp.presence_penalty;
    if (!read_number(r, "presence_penalty", d, err)) return false;
    sp.presence_penalty = static_cast<float>(d);
    d = sp.frequency_penalty;
    if (!read_number(r, "frequency_penalty", d, err)) return false;
    sp.frequency_penalty = static_cast<float>(d);

    long long iv = 0;
    bool present = false;
    if (!read_int(r, "top_k", iv, present, err)) return false;
    if (present) {
      if (iv < -1) return err = {400, "top_k must be -1 (off) or positive", "BadRequestError", "top_k"}, false;
      sp.top_k = iv <= 0 ? 0 : static_cast<int32_t>(std::min<long long>(iv, 1 << 30));
    }
    if (!read_int(r, "seed", iv, present, err)) return false;
    if (present) {
      sp.has_seed = true;
      sp.seed = static_cast<uint64_t>(iv);
    }
    if (!read_bool(r, "ignore_eos", sp.ignore_eos, err)) return false;
    if (!read_logit_bias(r, tok.vocab_size(), sp.logit_bias, err)) return false;

    // max_tokens: chat may say max_completion_tokens; unset in chat = the rest of the context.
    const long long room = static_cast<long long>(model.max_model_len) - static_cast<long long>(prompt_len);
    long long mt = chat ? room : 16;
    bool have = false;
    if (chat) {
      if (!read_int(r, "max_completion_tokens", iv, present, err)) return false;
      if (present) mt = iv, have = true;
    }
    if (!have) {
      if (!read_int(r, "max_tokens", iv, present, err)) return false;
      if (present) mt = iv, have = true;
    }
    // Only a cap the client sent can be "< 1": an unset one defaults to the room left, which is < 1 exactly when the
    // prompt does not fit, and that is the context error below, not a max_tokens one.
    if (have && mt < 1) return err = {400, "max_tokens must be at least 1", "BadRequestError", "max_tokens"}, false;
    if (static_cast<long long>(prompt_len) >= model.max_model_len || mt > room) {
      mt = std::max(mt, 0LL);  // an unset cap defaults to a negative room here; do not report a negative request
      err = {400,
             "This model's maximum context length is " + std::to_string(model.max_model_len) +
                 " tokens. However, you requested " + std::to_string(mt) + " output tokens and your prompt contains " +
                 std::to_string(prompt_len) + " input tokens, for a total of " +
                 std::to_string(mt + static_cast<long long>(prompt_len)) + " tokens.",
             "BadRequestError", "max_tokens"};
      return false;
    }
    sp.max_tokens = static_cast<int32_t>(mt);

    if (const Value* st = r.get("stop"); st && !st->is_null()) {
      if (st->is_string()) {
        stops.push_back(st->str);
      } else if (st->is_array()) {
        for (const Value& s : st->arr) {
          if (!s.is_string()) return err = {400, "stop must be a string or a list of strings", "BadRequestError", "stop"}, false;
          stops.push_back(s.str);
        }
      } else {
        return err = {400, "stop must be a string or a list of strings", "BadRequestError", "stop"}, false;
      }
    }
    if (const Value* st = r.get("stop_token_ids"); st && !st->is_null()) {
      if (!st->is_array()) return err = {400, "stop_token_ids must be a list of integers", "BadRequestError", "stop_token_ids"}, false;
      for (const Value& t : st->arr) {
        if (!t.is_int()) return err = {400, "stop_token_ids must be a list of integers", "BadRequestError", "stop_token_ids"}, false;
        sp.stop_token_ids.push_back(static_cast<int32_t>(t.num));
      }
    }
    // logprobs: completions take a count of top alternatives, chat a bool + top_logprobs.
    if (chat) {
      bool lp = false;
      if (!read_bool(r, "logprobs", lp, err)) return false;
      long long tl = 0;
      bool have_tl = false;
      if (!read_int(r, "top_logprobs", tl, have_tl, err)) return false;
      if (have_tl && (tl < 0 || tl > 20))
        return err = {400, "top_logprobs must be in [0, 20]", "BadRequestError", "top_logprobs"}, false;
      if (have_tl && tl > 0 && !lp)
        return err = {400, "top_logprobs needs logprobs: true", "BadRequestError", "top_logprobs"}, false;
      if (lp) sp.logprobs = have_tl ? static_cast<int32_t>(tl) : 0;
    } else if (const Value* v = r.get("logprobs"); v && !v->is_null()) {
      if (!v->is_int() || v->num < 0 || v->num > 20)
        return err = {400, "logprobs must be an integer in [0, 20]", "BadRequestError", "logprobs"}, false;
      sp.logprobs = static_cast<int32_t>(v->num);
    }
    if (!read_int(r, "prompt_logprobs", iv, present, err)) return false;
    if (present) {
      if (iv < 0 || iv > 20) return err = {400, "prompt_logprobs must be in [0, 20]", "BadRequestError", "prompt_logprobs"}, false;
      sp.prompt_logprobs = static_cast<int32_t>(iv);
    }
    return true;
  }

  // Field checks shared by both endpoints (and the features that are deliberately not
  // implemented, rejected instead of silently ignored).
  bool check_request(const Value& r, bool chat, int& n, ApiError& err) {
    long long lv = 1;
    bool present;
    if (!read_int(r, "n", lv, present, err)) return false;
    if (lv < 1 || static_cast<size_t>(lv) > kMaxChoices)
      return err = {400, "n must be in [1, " + std::to_string(kMaxChoices) + "]", "BadRequestError", "n"}, false;
    n = static_cast<int>(lv);
    if (const Value* v = r.get("best_of"); v && !v->is_null()) {
      long long bo = 1;
      if (!read_int(r, "best_of", bo, present, err)) return false;
      if (present && bo != lv) return err = {400, "best_of must equal n (no beam search)", "BadRequestError", "best_of"}, false;
    }
    if (const Value* v = r.get("echo"); chat && v && v->is_bool() && v->b)
      return err = {400, "echo is a /v1/completions option", "BadRequestError", "echo"}, false;
    if (chat) {
      if (const Value* v = r.get("continue_final_message"); v && v->is_bool() && v->b)
        return err = {400, "continue_final_message is not supported", "BadRequestError", "continue_final_message"}, false;
    }
    return true;
  }

  // The launch's thinking default (Config::thinking) as the enable_thinking of a chat request that chose neither
  // enable_thinking nor reasoning_effort (each absent or null); nullptr = the request's own choice stands. Applied only
  // then, so it never meets an effort it would conflict with (Qwen4 refuses enable_thinking false with effort high).
  const Value* thinking_default(const Value* enable_thinking, const Value* reasoning_effort) const {
    static const Value kOn = Value::boolean(true), kOff = Value::boolean(false);
    const auto unset = [](const Value* v) { return !v || v->is_null(); };
    if (!cfg.thinking || !unset(enable_thinking) || !unset(reasoning_effort)) return nullptr;
    return *cfg.thinking ? &kOn : &kOff;
  }

  // Everything about a request that needs neither the connection nor the loop's state: JSON parse,
  // checks, chat template, tokenizer, grammar. Runs on a prepare thread, or
  // inline with prepare_threads 0. False: p.err is the answer.
  bool prepare(Prepared& p) {
    const auto t_prep = std::chrono::steady_clock::now();
    const bool chat = p.chat;
    auto send_error = [&p](const ApiError& e) {
      p.err = e;
      return false;
    };
    Value r;
    std::string perr;
    if (!json::parse(p.body, r, &perr) || !r.is_object())
      return send_error({400, perr.empty() ? "request body must be a JSON object" : "Invalid JSON: " + perr});
    p.body.clear();
    p.body.shrink_to_fit();
    if (p.responses) {  // the chat request the Responses request means
      Value chat_req;
      std::string rerr, rparam;
      if (!responses::to_chat(r, chat_req, rerr, rparam)) return send_error({400, rerr, "BadRequestError", rparam});
      p.resp_request = std::move(r);
      r = std::move(chat_req);
    }

    const auto& model = engine.model();
    if (const std::string* m = r.get_string("model"); m && !m->empty() && !serve::names_model(*m, model.name))
      return send_error({404, "The model `" + *m + "` does not exist.", "NotFoundError", "model"});

    ApiError err;
    int& n = p.n;
    if (!check_request(r, chat, n, err)) return send_error(err);

    bool& stream = p.stream;
    bool& include_usage = p.include_usage;
    if (!read_bool(r, "stream", stream, err)) return send_error(err);
    if (const Value* so = r.get_object("stream_options")) {
      if (!read_bool(*so, "include_usage", include_usage, err)) return send_error(err);
    }
    if (!read_trace(r, p.trace, err)) return send_error(err);

    // Structured output: the grammar is compiled once per schema and shared between
    // requests; each choice gets its own walk through it.
    Value constraint_schema;
    bool constrained = false, raw_choice = false;
    if (!parse_response_format(r, constraint_schema, constrained, raw_choice, err)) return send_error(err);

    auto& prompt = p.prompt;
    auto& prompt_text = p.prompt_text;
    std::string anchor_text;
    bool& thinking = p.thinking;
    bool& tools_on = p.tools_on;
    bool& no_tool_parse = p.no_tool_parse;
    bool& parallel_calls = p.parallel_calls;
    int& forced = p.forced;  // tool_choice 1 = a named function, 2 = required: the answer is the call(s) as JSON
    std::string& forced_name = p.forced_name;
    Value& tools_val = p.tools_val;  // the parser keeps a pointer to the schemas: moved into the Gen
    if (chat) {
      if (!chat_fmt) return send_error({400, "this model has no chat format; use /v1/completions"});
      const Value* messages = r.get("messages");
      if (!messages) return send_error({400, "messages is required", "BadRequestError", "messages"});
      // request-level fields override chat_template_kwargs unless null / "auto"; a top-level
      // reasoning_effort also sets enable_thinking = (effort not "none", nor "off" on a format with that level) when the user did not
      // pass enable_thinking. The output parser sees the same merged kwargs.
      text::ChatOptions opt;
      const Value* kw = r.get_object("chat_template_kwargs");
      const Value* et = kw ? kw->get("enable_thinking") : nullptr;
      opt.reasoning_effort = kw ? kw->get("reasoning_effort") : nullptr;
      static const Value kTrue = Value::boolean(true), kFalse = Value::boolean(false);
      if (const Value* top = r.get("reasoning_effort"); top && !top->is_null() && !(top->is_string() && top->str == "auto")) {
        opt.reasoning_effort = top;
        const bool off = top->is_string() && (top->str == "none" || (top->str == "off" && chat_fmt->effort_off_disables_thinking()));
        if (!et) et = off ? &kFalse : &kTrue;
      }
      if (const Value* d = thinking_default(et, opt.reasoning_effort)) et = d;
      opt.enable_thinking = text::flag_of(et);
      opt.preserve_thinking = text::flag_of(kw ? kw->get("preserve_thinking") : nullptr);
      opt.kwargs = kw;
      if (!read_bool(r, "add_generation_prompt", opt.add_generation_prompt, err)) return send_error(err);

      std::string choice_mode, choice_name;
      if (!parse_tool_choice(r, choice_mode, choice_name, err)) return send_error(err);
      const Value* tools = r.get("tools");
      Value filtered;
      if (tools && tools->is_array() && !tools->arr.empty()) {
        if (choice_mode == "none") {
          // the tools are rendered anyway and only the tool parser is skipped; a format that excludes the tools
          // on tool_choice "none" (Flint) renders none
          if (chat_fmt->exclude_tools_on_none()) tools = nullptr;
        } else if (choice_mode == "function") {
          bool found = false;
          filtered = Value::array();
          for (const Value& t : tools->arr) {
            const Value* f = t.get_object("function");
            const std::string* tn = f ? f->get_string("name") : nullptr;
            if (tn && *tn == choice_name) {
              filtered.push(t);
              found = true;
            }
          }
          if (!found)
            return send_error({400,
                               "Invalid value for 'tool_choice': function \"" + choice_name +
                                   "\" is not in the request's tools.",
                               "BadRequestError", "tool_choice"});
          tools = &filtered;
        }
      }
      // The image_url parts in the order the template prints them (messages, then parts), and the video_url
      // parts (their own placeholder token, their own order)
      std::vector<const std::string*> image_urls, video_urls;
      if (messages->is_array())
        for (const size_t at : text::prompt_order(*messages)) {
          const Value& msg = messages->arr[at];
          const Value* content = msg.is_object() ? msg.get("content") : nullptr;
          if (!content || !content->is_array()) continue;
          for (const Value& part : content->arr) {
            if (!part.is_object()) continue;
            const std::string* type = part.get_string("type");
            const bool video = type ? *type == "video_url" : !part.get("image_url") && part.get("video_url");
            if (!video && (type ? *type != "image_url" && *type != "input_image" : !part.get("image_url"))) continue;
            const Value* iu = part.get(video ? "video_url" : "image_url");
            const std::string* url = iu && iu->is_string() ? &iu->str : iu && iu->is_object() ? iu->get_string("url") : nullptr;
            if (url) (video ? video_urls : image_urls).push_back(url);
          }
        }
      if ((!image_urls.empty() || !video_urls.empty()) && !cfg.media)
        return send_error({400, std::string(image_urls.empty() ? "video" : "image") +
                                    " input is off on this server: start it with --vision on (XEN_VISION=1) on a model with a vision tower",
                           "BadRequestError", "messages"});
      if ((!image_urls.empty() || !video_urls.empty()) && !p.media_lane)  // ran as text: it must not hold a text lane with media work
        return send_error({400, "write the image_url / video_url keys of media parts plainly, not with JSON escapes", "BadRequestError", "messages"});
      opt.images = cfg.media != nullptr;
      std::vector<text::PromptSegment> segments;
      std::string terr;
      if (!chat_fmt->render_segments(*messages, tools, opt, segments, terr)) return send_error({400, terr});
      prompt.clear();
      std::string rendered;  // the whole prompt text (the quoted-token path below)
      bool data_segments = false;  // message data tokenized without special tokens (Qwen4): a quoted placeholder is text already
      for (const auto& seg : segments) {  // scaffolding with special tokens, message data as plain text (Qwen4)
        const auto ids = text::encode_segment(tok, seg);
        prompt.insert(prompt.end(), ids.begin(), ids.end());
        rendered += seg.text;
        data_segments |= !seg.special;
      }
      bool quoted = false;  // the request's text holds a special token's letters: they are text (a web page cannot forge a turn or a call)
      if (!data_segments) {
        std::vector<int32_t> ids;
        for (const int32_t t : prompt)
          if (added_ids.contains(t) && std::find(ids.begin(), ids.end(), t) == ids.end()) ids.push_back(t);
        if (auto as_text = encode_quoted_tokens_as_text({.format = *chat_fmt, .messages = *messages, .tools = tools, .options = opt}, rendered, tok, ids)) {
          prompt = std::move(*as_text);
          quoted = true;
        }
      }
      // (a prompt with quoted tokens has its own spelling of that text: it neither takes nor gives an anchor)
      if (image_urls.empty() && video_urls.empty() && !data_segments && !quoted && prompt.size() >= 64) {
        core::PrefixAnchorCodec codec;
        codec.decode_piece = [&](int32_t id, std::string& out) { tok.decode_piece(id, out, false); };
        codec.encode = [&](std::string_view sv) { return tok.encode(sv); };
        codec.is_special = [&](int32_t id) { return tok.is_special(id); };
        if (auto anchored = prefix_anchors.respell(codec, rendered, prompt, 64); anchored.respelled)
          prompt = std::move(anchored.tokens);
        anchor_text = std::move(rendered);
      }
      if (!image_urls.empty() || !video_urls.empty()) {  // each placeholder token -> the image's / the video frames' tokens
        util::FetchBudget fetch_budget = util::fetch_budget(cfg.fetch);  // all of this request's downloads together
        // Each image and video frame puts its tokens in the prompt. Once they pass the context no output fits, so the
        // request is refused before the next part is fetched and decoded: copies of one image share their image rows,
        // so only this bounds how many a body can carry.
        long long media_tokens = 0;
        const auto past_context = [&](long long more) {
          media_tokens += more;
          return static_cast<long long>(prompt.size()) + media_tokens >= model.max_model_len;
        };
        const auto context_refusal = [&](const std::string& part) {
          return send_error({400, part + ": the prompt with its images and video frames needs more than this model's maximum context length (" +
                                      std::to_string(model.max_model_len) + " tokens); send fewer or smaller images",
                             "BadRequestError", "messages"});
        };
        std::vector<server::MediaHook::Tokens> imgs;
        const auto client_left = [&](const std::string& part) {
          return send_error({400, part + ": not read, the client closed its connection", "BadRequestError", "messages"});
        };
        // One deadline for all of the request's media work (Config::media_work): checked before each part, and the
        // video tools stop at it.
        const auto media_deadline = std::chrono::steady_clock::now() + cfg.media_work;
        const auto out_of_time = [&](const std::string& part) {
          return send_error({400, part + ": not read, the request's images and videos took longer than the " + std::to_string(cfg.media_work.count()) +
                                      " s the server gives one request's media; send fewer or smaller ones",
                             "BadRequestError", "messages"});
        };
        for (size_t k = 0; k < image_urls.size(); ++k) {
          if (p.abandoned) return client_left("image " + std::to_string(k + 1));
          if (std::chrono::steady_clock::now() >= media_deadline) return out_of_time("image " + std::to_string(k + 1));
          std::string bytes, ierr;
          util::ImageHostMs host;
          server::MediaHook::Tokens t;
          const std::string& url = *image_urls[k];
          std::optional<util::Sha256::Digest> url_hash;
          if (url.starts_with("data:")) url_hash = util::sha256_by_mib({reinterpret_cast<const uint8_t*>(url.data()), url.size()});
          if (url_hash && cfg.media->known_image(*url_hash, t)) {
            if (past_context(t.count)) return context_refusal("image " + std::to_string(k + 1));
            imgs.push_back(std::move(t));
            continue;
          }
          const auto fetch_t0 = std::chrono::steady_clock::now();
          if (!util::load_media_url(*image_urls[k], cfg.fetch, fetch_budget, bytes, ierr)) return send_error({400, "image " + std::to_string(k + 1) + ": " + ierr, "BadRequestError", "messages"});
          const auto decode_t0 = std::chrono::steady_clock::now();
          util::Image im;
          if (!util::decode_image(reinterpret_cast<const uint8_t*>(bytes.data()), bytes.size(), im, ierr))
            return send_error({400, "image " + std::to_string(k + 1) + ": " + ierr, "BadRequestError", "messages"});
          host.fetch_ms = std::chrono::duration<double, std::milli>(decode_t0 - fetch_t0).count();
          host.decode_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - decode_t0).count();
          int status = 400;
          if (!cfg.media->add_image(im, host, t, status, ierr))
            return send_error({status, "image " + std::to_string(k + 1) + ": " + ierr, status == 503 ? "ServiceUnavailableError" : "BadRequestError", "messages"});
          if (url_hash) cfg.media->remember_image(*url_hash, t);
          if (past_context(t.count)) return context_refusal("image " + std::to_string(k + 1));
          imgs.push_back(std::move(t));
        }
        // a video's expansion = per frame: its timestamp's tokens, <|vision_start|>, its ids, <|vision_end|>
        std::vector<std::vector<int32_t>> vids;
        for (size_t k = 0; k < video_urls.size(); ++k) {
          if (p.abandoned) return client_left("video " + std::to_string(k + 1));
          if (std::chrono::steady_clock::now() >= media_deadline) return out_of_time("video " + std::to_string(k + 1));
          std::string bytes, verr;
          if (!util::load_media_url(*video_urls[k], cfg.fetch, fetch_budget, bytes, verr)) return send_error({400, "video " + std::to_string(k + 1) + ": " + verr, "BadRequestError", "messages"});
          std::vector<server::MediaHook::Tokens> frames;
          std::vector<std::string> stamps;
          int status = 400;
          if (!cfg.media->add_video(bytes, media_deadline, frames, stamps, status, verr))
            return send_error({status, "video " + std::to_string(k + 1) + ": " + verr, status == 503 ? "ServiceUnavailableError" : "BadRequestError", "messages"});
          long long frame_tokens = 0;
          for (const server::MediaHook::Tokens& f : frames) frame_tokens += f.count;
          if (past_context(frame_tokens)) return context_refusal("video " + std::to_string(k + 1));
          std::vector<int32_t> ids;
          for (size_t f = 0; f < frames.size(); ++f) {
            if (f < stamps.size())
              for (int32_t t : tok.encode(stamps[f])) ids.push_back(t);
            ids.push_back(cfg.media->vision_start());
            for (int i = 0; i < frames[f].count; ++i) ids.push_back(static_cast<int32_t>(frames[f].base + i));
            ids.push_back(cfg.media->vision_end());
            p.media.push_back(std::move(frames[f].lease));
          }
          vids.push_back(std::move(ids));
        }
        const int32_t pad = cfg.media->image_token(), vpad = cfg.media->video_token();
        auto count_placeholders = [&] {
          std::pair<size_t, size_t> n{0, 0};  // image, video
          for (int32_t t : prompt) n.first += t == pad, n.second += vpad >= 0 && t == vpad;
          return n;
        };
        const auto [found, vfound] = count_placeholders();
        if (found != imgs.size() || vfound != vids.size())
          return send_error({400, "the rendered prompt has " + std::to_string(found) + " image and " + std::to_string(vfound) + " video placeholders for " +
                                      std::to_string(imgs.size()) + " images and " + std::to_string(vids.size()) + " videos",
                             "BadRequestError", "messages"});
        std::vector<int32_t> expanded;
        const auto marks = cfg.media->image_marks();
        const auto put_mark = [&](std::string_view mark) {
          if (!mark.empty()) expanded.push_back(tok.token_id(mark));
        };
        size_t k = 0, j = 0;
        for (int32_t t : prompt) {
          if (t == pad) {
            put_mark(marks.first);
            for (int i = 0; i < imgs[k].count; ++i) expanded.push_back(static_cast<int32_t>(imgs[k].base + i));
            put_mark(marks.second);
            p.media.push_back(std::move(imgs[k].lease));
            ++k;
          } else if (vpad >= 0 && t == vpad) {
            expanded.insert(expanded.end(), vids[j].begin(), vids[j].end());
            ++j;
          } else {
            expanded.push_back(t);
          }
        }
        prompt = std::move(expanded);
      }
      thinking = chat_fmt->thinking_of(et, kw, opt.reasoning_effort);
      tools_on = tools && tools->is_array() && !tools->arr.empty();
      no_tool_parse = tools_on && choice_mode == "none";
      if (tools_on) tools_val = *tools;
      if (!read_bool(r, "parallel_tool_calls", parallel_calls, err)) return send_error(err);
      // tool_choice named / required: the output is guided by the function's parameters schema (named)
      // or an array of {name, parameters} (required)
      if (tools_on && (choice_mode == "function" || choice_mode == "required")) {
        if (constrained)
          return send_error({400, "tool_choice \"" + choice_mode + "\" cannot be combined with response_format / guided decoding", "BadRequestError", "tool_choice"});
        auto params_of = [](const Value& t) {
          const Value* f = t.get_object("function");
          const Value* ps = f ? f->get("parameters") : nullptr;
          if (ps && ps->is_object()) return *ps;
          Value o = Value::object();
          o.set("type", Value::string("object"));
          o.set("properties", Value::object());
          return o;
        };
        if (choice_mode == "function") {
          forced = 1;
          forced_name = choice_name;
          constraint_schema = params_of(tools->arr[0]);
        } else {
          forced = 2;
          Value any = Value::array(), defs = Value::object();
          for (const Value& t : tools->arr) {
            const Value* f = t.get_object("function");
            const std::string* nm = f ? f->get_string("name") : nullptr;
            if (!nm) continue;
            Value ps = params_of(t);
            if (const Value* d = ps.get_object("$defs")) {
              for (const auto& [k, v] : d->obj) defs.set(k, v);
              ps.erase("$defs");
            }
            Value name_s = Value::object(), en = Value::array();
            name_s.set("type", Value::string("string"));
            en.push(Value::string(*nm));
            name_s.set("enum", en);
            Value props = Value::object();
            props.set("name", name_s);
            props.set("parameters", ps);
            Value req = Value::array();
            req.push(Value::string("name"));
            req.push(Value::string("parameters"));
            Value br = Value::object();
            br.set("properties", props);
            br.set("required", req);
            any.push(br);
          }
          Value items = Value::object();
          items.set("type", Value::string("object"));
          items.set("anyOf", any);
          Value s = Value::object();
          s.set("type", Value::string("array"));
          s.set("minItems", Value::integer(1));
          if (!parallel_calls) s.set("maxItems", Value::integer(1));
          s.set("items", items);
          if (!defs.obj.empty()) s.set("$defs", defs);
          constraint_schema = s;
        }
        constrained = true;
        raw_choice = false;
      }
    } else {
      const Value* pv = r.get("prompt");
      if (pv && pv->is_array() && pv->arr.size() == 1 && pv->arr[0].is_string()) pv = &pv->arr[0];
      if (!pv) return send_error({400, "prompt is required", "BadRequestError", "prompt"});
      if (pv->is_string()) {
        prompt = tok.encode(pv->str);
        prompt_text = pv->str;
        if (prompt.size() >= 64) {
          core::PrefixAnchorCodec codec;
          codec.decode_piece = [&](int32_t id, std::string& out) { tok.decode_piece(id, out, false); };
          codec.encode = [&](std::string_view sv) { return tok.encode(sv); };
          codec.is_special = [&](int32_t id) { return tok.is_special(id); };
          if (auto anchored = prefix_anchors.respell(codec, prompt_text, prompt, 64); anchored.respelled)
            prompt = std::move(anchored.tokens);
        }
        anchor_text = prompt_text;
      } else if (pv->is_array() && !pv->arr.empty() && pv->arr[0].is_number()) {
        const int32_t vocab = tok.vocab_size();
        for (const Value& t : pv->arr) {
          if (!t.is_int() || t.num < 0 || t.num >= vocab)
            return send_error({400, "prompt token ids must be integers in [0, vocab)", "BadRequestError", "prompt"});
          prompt.push_back(static_cast<int32_t>(t.num));
        }
        for (int32_t t : prompt) tok.decode_piece(t, prompt_text, false);
      } else {
        return send_error({400, "prompt must be a string, one-element list of strings, or a list of token ids",
                              "BadRequestError", "prompt"});
      }
    }
    if (prompt.empty()) return send_error({400, "the prompt is empty", "BadRequestError", "prompt"});

    core::SamplingParams& sp = p.sp;
    std::vector<std::string>& stops = p.stops;
    if (!parse_sampling(r, chat, prompt.size(), sp, stops, err) || !read_session_id(r, sp.session_id, err) || !read_session_class(r, sp.agent, err))
      return send_error(err);
    // the prefix cache's mark of a chat request = where its last message header (the generation
    // prompt, "<|im_start|>assistant\n...") starts: the conversation's next turn renders everything before it the same
    // way and differs from there (the reply, rendered back without its reasoning, or other text)
    if (chat && im_start >= 0)
      for (size_t i = prompt.size(); i-- > 0;)
        if (prompt[i] == im_start) {
          sp.prefix_mark = static_cast<int32_t>(i);
          break;
        }
    if (chat && im_start < 0 && chat_fmt->opens_thinking()) sp.prefix_mark = static_cast<int32_t>(prompt.size());  // no such header: all of it stays
    if (!anchor_text.empty() && prompt.size() >= 64 && p.media.empty())
      prefix_anchors.record(anchor_text, prompt, sp.prefix_mark > 0 ? static_cast<size_t>(sp.prefix_mark) : prompt.size());
    if (!read_steering(r, prompt, chat, sp.steer, err)) return send_error(err);
    sp.steer.tools = tools_on;
    if (constrained) {  // a thinking chat is constrained after its reasoning ends (</think>)
      std::string cerr;
      const Value& s = raw_choice ? *constraint_schema.get("enum") : constraint_schema;
      const bool opens = chat && !thinking && think_begin >= 0 && think_end >= 0 && chat_fmt->opens_thinking();
      sp.constraint = constraint_for(s, raw_choice, chat && (thinking || opens) ? think_end : -1, cerr, false, opens ? think_begin : -1);
      if (!sp.constraint)
        return send_error({400, "structured output: " + cerr, "BadRequestError", raw_choice ? "guided_choice" : "response_format"});
    } else if (tools_on && !no_tool_parse && tool_call >= 0 && tool_args >= 0) {
      sp.constraint = tool_constraint(tools_val);
    }
    bool& echo = p.echo;
    bool& token_ids = p.token_ids;
    if (!chat && !read_bool(r, "echo", echo, err)) return send_error(err);
    if (!read_bool(r, "return_tokens_as_token_ids", token_ids, err)) return send_error(err);
    const int explicit_prompt_lp = p.explicit_prompt_lp = sp.prompt_logprobs;
    if (explicit_prompt_lp >= 0 && stream)
      return send_error({400, "prompt_logprobs is not supported with stream: true", "BadRequestError", "prompt_logprobs"});
    if (echo && sp.logprobs >= 0) sp.prompt_logprobs = std::max(sp.prompt_logprobs, sp.logprobs);
    if (sp.prompt_logprobs >= 0 && !model.prompt_logprobs)
      return send_error({400, "prompt logprobs (prompt_logprobs, or echo with logprobs) are not supported by this engine yet",
                            "BadRequestError", "prompt_logprobs"});
    p.prep_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_prep).count();
    return true;
  }

  // The loop thread's part: the queue cap, the Gen, the stream head, submit.
  void commit(Conn* c, Prepared& p) {
    const bool ka = p.ka, chat = p.chat;
    prepare_hist.observe(p.prep_s);
    const int n = p.n;
    const bool stream = p.stream, include_usage = p.include_usage, thinking = p.thinking, tools_on = p.tools_on,
               no_tool_parse = p.no_tool_parse, parallel_calls = p.parallel_calls, echo = p.echo, token_ids = p.token_ids;
    const int forced = p.forced, explicit_prompt_lp = p.explicit_prompt_lp;
    const auto& prompt = p.prompt;
    const auto& model = engine.model();
    const core::SamplingParams& sp = p.sp;
    if (cfg.max_queue > 0) {  // the request would have to queue behind more than the cap
      const core::Stats st = engine.stats();
      const long wait_after = static_cast<long>(st.waiting) + st.running + n - st.slots;
      if (st.slots > 0 && wait_after > cfg.max_queue) {
        rejected.fetch_add(1, std::memory_order_relaxed);
        const std::string body =
            error_body({429, "The queue is full (" + std::to_string(st.waiting) + " waiting, limit " +
                                 std::to_string(cfg.max_queue) + "); retry later.",
                        "TooManyRequestsError"});
        http::write_head(c->out, 429, "application/json", body.size(), ka, cors() + "Retry-After: 1\r\n");
        c->out += body;
        mark_dirty(c);
        return;
      }
    }

    auto g = std::make_unique<Gen>();
    g->id = ++next_id;
    g->conn = c;
    g->chat = chat;
    g->stream = stream;
    g->include_usage = include_usage;
    g->keep_alive = ka;
    g->echo = echo;
    g->prompt_tokens = static_cast<int32_t>(prompt.size());
    g->top_n = sp.logprobs;
    g->prompt_lp = explicit_prompt_lp;
    g->forced = forced;
    g->tool_parse_log = chat && tools_on && !forced && !no_tool_parse && tool_parse_log_on();
    g->forced_name = p.forced_name;
    g->parallel_calls = parallel_calls;
    if (explicit_prompt_lp >= 0) {
      g->prompt_ids = prompt;
      if (!p.media.empty())  // image ids are listed as the image token
        for (int32_t& t : g->prompt_ids)
          if (cfg.vocab > 0 && t >= cfg.vocab) t = cfg.media->pad_token(t);  // <|video_pad|> at video frames
    }
    g->media = std::move(p.media);
    g->rid = (chat ? "chatcmpl-" : "cmpl-") + random_hex(32);
    g->created = static_cast<long long>(std::time(nullptr));
    g->client = std::move(p.client);
    g->t_submit = clock::now();
    g->context_limit_tokens = std::min<int64_t>(model.max_model_len, static_cast<int64_t>(prompt.size()) + sp.max_tokens);
    g->trace = p.trace && chat && stream && !p.responses;  // the trace rides on chat chunks
    if (p.responses) {
      g->responses = true;
      g->rid = "resp_" + random_hex(32);
      g->meta.id = g->rid;
      g->meta.model = model.name;
      g->meta.created = g->created;
      g->meta.request = std::move(p.resp_request);
      g->meta.temperature = sp.temperature;
      g->meta.top_p = sp.top_p;
      g->meta.max_output_tokens = sp.max_tokens;
      g->meta.top_logprobs = std::max(0, sp.logprobs);
      if (stream) {
        http::write_chunked_head(c->out, 200, "text/event-stream", ka, (cors() + "Cache-Control: no-cache\r\n").c_str());
        std::string sse;
        g->rstream.created(g->meta, sse);
        http::write_chunk(c->out, sse);
        g->last_write = std::chrono::steady_clock::now();
        mark_dirty(c);
      }
    }

    if (stream && !g->responses) {
      std::string& h = g->chunk_head;
      h = "data: {\"id\":";
      json::write_string(g->rid, h);
      h += chat ? ",\"object\":\"chat.completion.chunk\",\"created\":" : ",\"object\":\"text_completion\",\"created\":";
      append_int(h, g->created);
      h += ",\"model\":";
      json::write_string(model.name, h);
      h += ",\"system_fingerprint\":";
      json::write_string(fingerprint, h);
      h += ",\"choices\":[{\"index\":";
      http::write_chunked_head(c->out, 200, "text/event-stream", ka, (cors() + "Cache-Control: no-cache\r\n").c_str());
      if (chat) {  // OpenAI opens with a role-only delta for every choice
        std::string sse;
        for (int i = 0; i < n; ++i) {
          sse += h;
          append_int(sse, i);
          sse += ",\"delta\":{\"role\":\"assistant\",\"content\":\"\"},\"logprobs\":null,\"finish_reason\":null}]}\n\n";
        }
        http::write_chunk(c->out, sse);
      }
      g->last_write = std::chrono::steady_clock::now();
      mark_dirty(c);
    }

    g->tools = std::move(p.tools_val);
    c->gen = g.get();
    Gen* gp = g.get();
    gens.emplace(gp->id, std::move(g));
    for (int i = 0; i < n; ++i) {
      auto ch = std::make_unique<Choice>(tok);
      ch->engine_id = ++next_id;
      ch->stop = text::StopMatcher(p.stops);
      if (chat) {
        ch->parser = forced ? chat_fmt->parser(thinking, nullptr)
                     : no_tool_parse ? chat_fmt->parser_no_tool_calls(thinking)
                                     : chat_fmt->parser(thinking, tools_on ? &gp->tools : nullptr);
        ch->marks = ch->parser->by_tokens(marks);
        ch->detok.keep_special(parser_markup);  // the parser reads the markup as text
      }
      ch->echo_text = p.prompt_text;
      ch->token_ids = token_ids;
      if (echo && sp.prompt_logprobs >= 0) ch->prompt_ids = prompt;
      const core::SamplingParams& csp = sp;
      slots.emplace(ch->engine_id, std::make_pair(gp, static_cast<size_t>(i)));
      const uint64_t id = ch->engine_id;
      gp->choices.push_back(std::move(ch));
      engine.submit(id, prompt, csp);
    }
    gp->remaining = gp->choices.size();
  }

  // ---- streaming pieces (per choice)

  // `top_members`: `,"key":value` members after `choices` (the stream's last choice chunk: the request's timings).
  void choice_chunk(const Gen& g, size_t idx, std::string& sse, std::string_view delta_json, const char* finish,
                    std::string_view lp_json = "null", std::string_view top_members = {}) {
    sse += g.chunk_head;
    append_int(sse, static_cast<long long>(idx));
    sse += ",\"delta\":";
    sse += delta_json;
    sse += ",\"logprobs\":";
    sse += lp_json;
    sse += ",\"finish_reason\":";
    if (finish) {
      sse += '"';
      sse += finish;
      sse += '"';
    } else {
      sse += "null";
    }
    sse += "}]";
    if (!finish) sse += trace_json;  // a traced stream's tokens: how they were made (empty otherwise)
    sse += top_members;
    sse += "}\n\n";
  }

  void text_chunk(const Gen& g, size_t idx, std::string& sse, std::string_view text, const char* finish,
                  std::string_view lp_json = "null", std::string_view top_members = {}) {
    sse += g.chunk_head;
    append_int(sse, static_cast<long long>(idx));
    sse += ",\"text\":";
    json::write_string(text, sse);
    sse += ",\"logprobs\":";
    sse += lp_json;
    sse += ",\"finish_reason\":";
    if (finish) {
      sse += '"';
      sse += finish;
      sse += '"';
    } else {
      sse += "null";
    }
    sse += ",\"stop_reason\":null}]";
    sse += top_members;
    sse += "}\n\n";
  }

  // The prompt tokens the request's prefix cache served: the first choice's (the prompt is counted once in the
  // usage); 0 where the engine never ran it.
  static int32_t cached_tokens(const Gen& g) {
    return g.choices.empty() ? 0 : std::clamp(g.choices[0]->cached_tokens, 0, g.prompt_tokens);
  }

  static core::CacheSource cache_source(const Gen& g) { return g.choices.empty() ? core::CacheSource::none : g.choices[0]->cache_source; }

  // What the server saw of the request over its choices; the requests log and the answer's timings both read it. The
  // slot wait is the first choice's, as the prompt's cached tokens are.
  static RequestClock request_clock(const Gen& g) {
    RequestClock rc;
    rc.submitted = g.t_submit;
    rc.prompt_tokens = g.prompt_tokens;
    rc.cached_tokens = cached_tokens(g);
    if (!g.choices.empty() && g.choices.front()->queue_s >= 0) rc.queue_s = static_cast<double>(g.choices.front()->queue_s);
    for (const auto& ch : g.choices) {
      rc.completion_tokens += ch->completion_tokens;
      rc.steps += ch->steps;
      rc.drafted_tokens += ch->drafted_tokens;
      rc.accepted_tokens += ch->accepted_tokens;
      if (!ch->t_first || !ch->t_last) continue;
      ++rc.choices_with_tokens;
      if (!rc.first_token || *ch->t_first < *rc.first_token) rc.first_token = ch->t_first;
      if (!rc.last_token || *ch->t_last > *rc.last_token) rc.last_token = ch->t_last;
    }
    return rc;
  }

  // The request's `timings` object (an extension beside `usage`) once it has a first token; nothing before it.
  static std::optional<json::Value> timings_value(const Gen& g) {
    const std::optional<RequestTimings> t = timings_of(request_clock(g));
    return t ? std::optional<json::Value>(to_json(*t)) : std::nullopt;
  }

  // `,"timings":{...}` when timings_value has one.
  static void append_timings(const Gen& g, std::string& s) {
    const std::optional<json::Value> t = timings_value(g);
    if (!t) return;
    s += ",\"timings\":";
    json::write(*t, s);
  }

  void usage_json(const Gen& g, std::string& s) {
    long long completion = 0;
    for (const auto& ch : g.choices) completion += ch->completion_tokens;
    s += "{\"prompt_tokens\":";
    append_int(s, g.prompt_tokens);
    s += ",\"total_tokens\":";
    append_int(s, static_cast<long long>(g.prompt_tokens) + completion);
    s += ",\"completion_tokens\":";
    append_int(s, completion);
    s += ",\"prompt_tokens_details\":{\"cached_tokens\":";
    append_int(s, cached_tokens(g));
    s += ",\"cache_source\":\"";
    s += core::cache_source_name(cache_source(g));
    s += "\"}}";
  }

  // tool_choice named / required: the collected JSON content -> ch.calls (a named call's arguments
  // are the text itself; required parses [{name, parameters}...])
  void forced_calls(const Gen& g, Choice& ch) {
    std::string_view body(ch.content);
    while (!body.empty() && std::isspace(static_cast<unsigned char>(body.front()))) body.remove_prefix(1);
    while (!body.empty() && std::isspace(static_cast<unsigned char>(body.back()))) body.remove_suffix(1);
    if (g.forced == 1) {
      if (!body.empty()) ch.calls.push_back({"chatcmpl-tool-" + random_hex(32), g.forced_name, ch.content});
    } else {
      Value arr;
      if (json::parse(body, arr) && arr.is_array())
        for (const Value& x : arr.arr) {
          const std::string* nm = x.get_string("name");
          const Value* ps = x.get("parameters");
          if (nm && ps) ch.calls.push_back({"chatcmpl-tool-" + random_hex(32), *nm, json::dump(*ps, json::Style::python)});
        }
    }
    if (!g.parallel_calls && ch.calls.size() > 1) ch.calls.resize(1);
    ch.content.clear();
  }

  void stream_deltas(Gen& g, Choice& ch, size_t idx, const std::vector<text::Delta>& deltas, std::string& sse) {
    using text::Delta;
    std::string d;
    for (const Delta& x : deltas) {
      if (!g.parallel_calls && (x.kind == Delta::tool_start || x.kind == Delta::tool_args) && x.index > 0) continue;
      d.clear();
      switch (x.kind) {
        case Delta::reasoning:
          d = "{\"reasoning\":";
          json::write_string(x.text, d);
          d += "}";
          break;
        case Delta::content:
          d = "{\"content\":";
          json::write_string(x.text, d);
          d += "}";
          break;
        case Delta::tool_start: {
          ch.stream_call_ids.push_back("chatcmpl-tool-" + random_hex(32));
          d = "{\"tool_calls\":[{\"index\":";
          append_int(d, x.index);
          d += ",\"id\":";
          json::write_string(ch.stream_call_ids.back(), d);
          d += ",\"type\":\"function\",\"function\":{\"name\":";
          json::write_string(x.text, d);
          d += ",\"arguments\":\"\"}}]}";
          break;
        }
        case Delta::tool_args:
          d = "{\"tool_calls\":[{\"index\":";
          append_int(d, x.index);
          d += ",\"function\":{\"arguments\":";
          json::write_string(x.text, d);
          d += "}}]}";
          break;
      }
      choice_chunk(g, idx, sse, d, nullptr);
    }
  }

  void accumulate(Choice& ch, const std::vector<text::Delta>& deltas) {
    using text::Delta;
    for (const Delta& x : deltas) {
      switch (x.kind) {
        case Delta::reasoning: ch.reasoning += x.text; break;
        case Delta::content: ch.content += x.text; break;
        case Delta::tool_start: ch.calls.push_back({"chatcmpl-tool-" + random_hex(32), x.text, "{}"}); break;
        case Delta::tool_args:
          if (!ch.calls.empty()) ch.calls.back().arguments = x.text;
          break;
      }
    }
  }

  // ---- logprobs

  // A token as text for logprobs: its bytes when they are valid UTF-8, else the
  // "bytes:\\xNN" spelling.
  std::string token_str(int32_t id, bool as_ids = false) const {
    if (as_ids) return "token_id:" + std::to_string(id);
    std::string piece;
    tok.decode_piece(id, piece, false);
    for (size_t i = 0; i < piece.size();) {
      size_t len = 1;
      if (text::utf8_at(piece, i, len) != text::Utf8::complete) {
        std::string b = "bytes:";
        char x[8];
        for (unsigned char ch : piece) {
          std::snprintf(x, sizeof(x), "\\x%02x", ch);
          b += x;
        }
        return b;
      }
      i += len;
    }
    return piece;
  }

  static size_t code_points(std::string_view s) {
    size_t n = 0;
    for (unsigned char ch : s) n += (ch & 0xC0) != 0x80;
    return n;
  }

  static void lp_number(std::string& out, float v, bool chat) {
    if (std::isnan(v)) out += "null";
    else if (std::isinf(v)) out += chat ? "-9999.0" : "-Infinity";
    else out += json::python_float_repr(static_cast<double>(v));
  }

  static void sep(std::string& s) {
    if (!s.empty()) s += ',';
  }

  // One token into the completions arrays (`lp` null: the prompt's first token).
  void add_completion_lp(Choice& ch, int32_t t, const core::TokenLogprob* lp) {
    const std::string ts = token_str(t, ch.token_ids);
    sep(ch.lp_tokens);
    json::write_string(ts, ch.lp_tokens);
    sep(ch.lp_values);
    if (lp) lp_number(ch.lp_values, lp->logprob, false);
    else ch.lp_values += "null";
    sep(ch.lp_top);
    if (!lp) {
      ch.lp_top += "null";
    } else {
      ch.lp_top += '{';
      bool first = true, has_self = false;
      for (const auto& [id, v] : lp->top) {
        if (!first) ch.lp_top += ',';
        first = false;
        has_self |= id == t;
        json::write_string(token_str(id, ch.token_ids), ch.lp_top);
        ch.lp_top += ':';
        lp_number(ch.lp_top, v, false);
      }
      if (!has_self) {  // the chosen token is listed too
        if (!first) ch.lp_top += ',';
        json::write_string(ts, ch.lp_top);
        ch.lp_top += ':';
        lp_number(ch.lp_top, lp->logprob, false);
      }
      ch.lp_top += '}';
    }
    sep(ch.lp_offsets);
    append_int(ch.lp_offsets, static_cast<long long>(ch.text_chars));
    ch.text_chars += code_points(ts);
  }

  void chat_lp_entry(std::string& out, int32_t t, float v, bool as_ids) const {
    const std::string ts = token_str(t, as_ids);
    std::string piece;
    tok.decode_piece(t, piece, false);
    out += "{\"token\":";
    json::write_string(ts, out);
    out += ",\"logprob\":";
    lp_number(out, v, true);
    out += ",\"bytes\":[";
    for (size_t i = 0; i < piece.size(); ++i) {
      if (i) out += ',';
      append_int(out, static_cast<unsigned char>(piece[i]));
    }
    out += ']';
  }

  void add_chat_lp(Choice& ch, int32_t t, const core::TokenLogprob& lp) const {
    sep(ch.lp_content);
    chat_lp_entry(ch.lp_content, t, lp.logprob, ch.token_ids);
    ch.lp_content += ",\"top_logprobs\":[";
    for (size_t i = 0; i < lp.top.size(); ++i) {
      if (i) ch.lp_content += ',';
      chat_lp_entry(ch.lp_content, lp.top[i].first, lp.top[i].second, ch.token_ids);
      ch.lp_content += '}';
    }
    ch.lp_content += "]}";
  }

  // The prompt_logprobs list: null for the first token, then per prompt token an
  // object keyed by token id: the token itself and the top k, each {logprob, rank, decoded_token}.
  std::string prompt_lp_list(const std::vector<int32_t>& ids, const std::vector<core::TokenLogprob>& lps, bool as_ids) const {
    std::string s = "[";
    for (size_t i = 0; i < ids.size() && i < lps.size(); ++i) {
      if (i) s += ',';
      if (i == 0) {
        s += "null";
        continue;
      }
      const core::TokenLogprob& lp = lps[i];
      s += '{';
      auto entry = [&](int32_t id, float v, int32_t rank) {
        s += '"';
        append_int(s, id);
        s += "\":{\"logprob\":";
        lp_number(s, v, false);
        s += ",\"rank\":";
        append_int(s, rank);
        s += ",\"decoded_token\":";
        json::write_string(token_str(id, as_ids), s);
        s += '}';
      };
      bool self_in_top = false;
      for (const auto& [id, v] : lp.top) self_in_top |= id == ids[i];
      if (!self_in_top) {
        entry(ids[i], lp.logprob, lp.rank);
        if (!lp.top.empty()) s += ',';
      }
      for (size_t k = 0; k < lp.top.size(); ++k) {
        if (k) s += ',';
        entry(lp.top[k].first, lp.top[k].second, static_cast<int32_t>(k + 1));
      }
      s += '}';
    }
    s += ']';
    return s;
  }

  std::string completion_lp_json(const Choice& ch, size_t t0, size_t v0, size_t p0, size_t o0) const {
    auto tail = [](const std::string& s, size_t from) {
      std::string_view v(s);
      v.remove_prefix(std::min(from, v.size()));
      if (!v.empty() && v.front() == ',') v.remove_prefix(1);
      return v;
    };
    std::string s = "{\"text_offset\":[";
    s += tail(ch.lp_offsets, o0);
    s += "],\"token_logprobs\":[";
    s += tail(ch.lp_values, v0);
    s += "],\"tokens\":[";
    s += tail(ch.lp_tokens, t0);
    s += "],\"top_logprobs\":[";
    s += tail(ch.lp_top, p0);
    s += "]}";
    return s;
  }

  // XEN_TOOL_PARSE_LOG=1: one stderr line per finished choice of a request with tools whose output looks like it
  // meant a call the parser did not return (tool markup in the text, or an answer that ends on ':' at a stop), and one
  // line when a call was recovered from a malformed form. The reason and the length only: no text of a chat goes to the log.
  static bool tool_parse_log_on() {
    static const bool on = util::env_flag("XEN_TOOL_PARSE_LOG");
    return on;
  }

  void log_tool_parse_miss(const Gen& g, size_t idx, const Choice& ch) const {
    const std::string& raw = ch.raw;
    const int calls = ch.parser->tool_calls();
    const char* reason = nullptr;
    if (calls > 0) {
      if (raw.find("<function=") != std::string::npos) return;  // the ordinary form
      reason = raw.find("<tool_call>") != std::string::npos ? "json_call" : "missing_function_prefix";
    } else if (raw.find("<tool_call>") != std::string::npos) {
      reason = "tool_call_tag_without_call";
    } else if (raw.find("<function=") != std::string::npos) {
      reason = "function_tag_without_call";
    } else if (raw.find("<parameter=") != std::string::npos) {
      reason = "parameter_tag_without_call";
    } else if (ch.parser->tool_markup()) {
      reason = "markup_without_call";
    } else {
      size_t e = raw.size();
      while (e > 0 && (raw[e - 1] == ' ' || raw[e - 1] == '\n' || raw[e - 1] == '\t' || raw[e - 1] == '\r')) --e;
      if (e > 0 && raw[e - 1] == ':' && std::strcmp(ch.finish, "stop") == 0) reason = "colon_stop";
    }
    if (!reason) return;
    std::fprintf(stderr, "%s id=%s choice=%zu reason=%s finish=%s calls=%d tokens=%d raw_bytes=%zu\n",
                 calls > 0 ? "TOOL_PARSE_RECOVERED" : "TOOL_PARSE_MISS", g.rid.c_str(), idx, reason, ch.finish, calls,
                 ch.completion_tokens, raw.size());
  }

  void message_json(const Choice& ch, std::string& s, bool forced = false) const {
    s += "\"message\":{\"role\":\"assistant\",\"content\":";
    if (ch.content.empty() && !ch.calls.empty() && !forced) s += "null";
    else json::write_string(ch.content, s);
    s += ",\"reasoning\":";
    if (ch.reasoning.empty()) s += "null";
    else json::write_string(ch.reasoning, s);
    s += ",\"refusal\":null,\"tool_calls\":[";
    for (size_t i = 0; i < ch.calls.size(); ++i) {
      if (i) s += ",";
      s += "{\"id\":";
      json::write_string(ch.calls[i].id, s);
      s += ",\"type\":\"function\",\"function\":{\"name\":";
      json::write_string(ch.calls[i].name, s);
      s += ",\"arguments\":";
      json::write_string(ch.calls[i].arguments, s);
      s += "}}";
    }
    s += "]}";
  }

  std::string final_body(const Gen& g) {
    const auto& model = engine.model();
    std::string s = "{\"id\":";
    json::write_string(g.rid, s);
    s += g.chat ? ",\"object\":\"chat.completion\",\"created\":" : ",\"object\":\"text_completion\",\"created\":";
    append_int(s, g.created);
    s += ",\"model\":";
    json::write_string(model.name, s);
    s += ",\"system_fingerprint\":";
    json::write_string(fingerprint, s);
    s += ",\"choices\":[";
    for (size_t i = 0; i < g.choices.size(); ++i) {
      const Choice& ch = *g.choices[i];
      if (i) s += ",";
      s += "{\"index\":";
      append_int(s, static_cast<long long>(i));
      s += ",";
      if (g.chat) {
        message_json(ch, s, g.forced != 0);
        s += ",\"logprobs\":";
        if (g.top_n >= 0) s += "{\"content\":[" + ch.lp_content + "]}";
        else s += "null";
      } else {
        s += "\"text\":";
        json::write_string(g.echo ? ch.echo_text + ch.text : ch.text, s);
        s += ",\"logprobs\":";
        if (g.top_n >= 0) s += completion_lp_json(ch, 0, 0, 0, 0);
        else s += "null";
      }
      s += ",\"finish_reason\":\"";
      s += ch.finish;
      s += "\"";
      if (!g.chat) s += ",\"stop_reason\":null";
      if (!g.chat && g.prompt_lp >= 0) s += ",\"prompt_logprobs\":" + (g.prompt_lp_json.empty() ? std::string("null") : g.prompt_lp_json);
      s += "}";
    }
    s += "]";
    if (g.chat && g.prompt_lp >= 0) s += ",\"prompt_logprobs\":" + (g.prompt_lp_json.empty() ? std::string("null") : g.prompt_lp_json);
    s += ",\"usage\":";
    usage_json(g, s);
    append_timings(g, s);
    s += "}";
    return s;
  }

  // A finished Responses request's output items, usage and status (one choice).
  const char* responses_result(const Gen& g, json::Value& output, json::Value& use) const {
    const Choice& ch = *g.choices[0];
    std::vector<responses::Call> calls;
    for (const auto& k : ch.calls) calls.push_back({k.id, k.name, k.arguments});
    output = responses::output_items(ch.reasoning, ch.content, ch.lp_content, g.top_n >= 0, calls);
    const long long reasoning = ch.reasoning.empty() ? 0 : static_cast<long long>(tok.encode(ch.reasoning).size());
    use = responses::usage(g.prompt_tokens, cached_tokens(g), core::cache_source_name(cache_source(g)), ch.completion_tokens, reasoning);
    return std::strcmp(ch.finish, "length") == 0 ? "incomplete" : "completed";
  }

  // The engine's event for one choice: the progress the console's views read, then its chunks / text. A traced chat
  // stream writes the step's accepted drafts and the model's own tokens as chunks of their own.
  void on_engine_event(const core::Event& ev) {
    const auto sit = slots.find(ev.id);
    if (sit == slots.end()) return;
    Gen& g = *sit->second.first;
    Choice& ch = *g.choices[sit->second.second];
    if (!ch.done) note_progress(ch, ev);
    if (g.trace && !ch.done && ev.n > 0) return emit_traced(ev, ch.steps, std::chrono::duration<double, std::milli>(clock::now() - *ch.t_first).count());
    emit_event(ev);
  }

  void note_progress(Choice& ch, const core::Event& ev) {
    ch.completion_tokens += ev.n;
    if (ev.queue_s >= 0) ch.queue_s = ev.queue_s;
    ch.drafted_tokens += ev.drafted;
    ch.accepted_tokens += ev.accepted;
    if (ev.n == 0) return;
    ++ch.steps;
    const auto now = clock::now();
    if (!ch.t_first) ch.t_first = now;
    ch.t_last = now;
  }

  // The tokens [from, to) of an event as an event of their own: the first part keeps what the engine sends once (the
  // prompt's logprobs, the cached count), the last part the finish.
  static core::Event event_part(const core::Event& ev, int from, int to) {
    const bool first = from == 0, last = to == ev.n;
    core::Event e;
    e.id = ev.id;
    e.n = static_cast<uint8_t>(to - from);
    std::copy(ev.tokens + from, ev.tokens + to, e.tokens);
    if (static_cast<size_t>(to) <= ev.logprobs.size()) e.logprobs.assign(ev.logprobs.begin() + from, ev.logprobs.begin() + to);
    if (first) {
      e.prompt_logprobs = ev.prompt_logprobs;
      e.cached_tokens = ev.cached_tokens;
      e.cache_source = ev.cache_source;
      e.queue_s = ev.queue_s;
    }
    if (last) {
      e.finish = ev.finish;
      e.stop_token = ev.stop_token;
      e.error = ev.error;
    }
    return e;
  }

  // The summed logprob of an event's tokens [from, to): the logprob of that part of the step's output; nullopt when the
  // request did not ask for logprobs (the engine then computes none, and the trace adds no device work for them).
  static std::optional<float> part_logprob(const core::Event& ev, int from, int to) {
    if (static_cast<size_t>(to) > ev.logprobs.size()) return std::nullopt;
    float sum = 0;
    for (int i = from; i < to; ++i) sum += ev.logprobs[static_cast<size_t>(i)].logprob;
    return sum;
  }

  // A traced stream's step: its leading accepted drafts, then the model's own tokens, each part's chunks carrying
  // xenithium {step, drafted, accepted, source, logprob, t_ms}: the part's summed logprob (null without logprobs in the
  // request) and the ms since the request's first token when the step's event reached the server. The text is the same
  // as untraced: the detokenizer, the stop matcher and the output parser take any split of the tokens. (A stop string
  // inside the drafts ends the choice there; the model's token of that step then sends no logprobs entry, as its text
  // is cut anyway.)
  void emit_traced(const core::Event& ev, int32_t step, double t_ms) {
    const int drafts = std::min<int>(ev.accepted, ev.n);
    const auto annotate = [&](std::string_view source, int from, int to) {
      trace_json = ",\"xenithium\":{\"step\":";
      append_int(trace_json, step);
      trace_json += ",\"drafted\":";
      append_int(trace_json, ev.drafted);
      trace_json += ",\"accepted\":";
      append_int(trace_json, ev.accepted);
      trace_json += ",\"source\":\"";
      trace_json += source;
      trace_json += "\",\"logprob\":";
      if (const std::optional<float> lp = part_logprob(ev, from, to)) lp_number(trace_json, *lp, true);
      else trace_json += "null";
      trace_json += ",\"t_ms\":";
      trace_json += json::python_float_repr(t_ms);
      trace_json += "}";
    };
    const std::string_view draft_source = ev.draft_source == core::DraftSource::lookup ? "lookup" : "draft";
    if (drafts == 0 || drafts == ev.n) {
      annotate(drafts == 0 ? std::string_view("model") : draft_source, 0, ev.n);
      emit_event(ev);
    } else {
      annotate(draft_source, 0, drafts);
      emit_event(event_part(ev, 0, drafts));
      annotate("model", drafts, ev.n);
      emit_event(event_part(ev, drafts, ev.n));  // a no-op when the drafts' part finished the choice
    }
    trace_json.clear();
  }

  // One event's chunks / accumulated text for its choice.
  void emit_event(const core::Event& ev) {
    auto sit = slots.find(ev.id);
    if (sit == slots.end()) return;
    Gen* gp = sit->second.first;
    const size_t idx = sit->second.second;
    Gen& g = *gp;
    Choice& ch = *g.choices[idx];
    const bool final_event = ev.finish != core::Finish::none;
    if (ch.done) {
      if (final_event) slots.erase(sit);
      return;
    }

    if (ev.cached_tokens >= 0) {
      ch.cached_tokens = ev.cached_tokens;
      ch.cache_source = ev.cache_source;
    }
    if (g.prompt_lp >= 0 && g.prompt_lp_json.empty() && !ev.prompt_logprobs.empty())
      g.prompt_lp_json = prompt_lp_list(g.prompt_ids, ev.prompt_logprobs, ch.token_ids);
    // Logprobs of this event: the echoed prompt's (first event), then each token's.
    const size_t t0 = ch.lp_tokens.size(), v0 = ch.lp_values.size(), p0 = ch.lp_top.size(), o0 = ch.lp_offsets.size();
    const size_t c0 = ch.lp_content.size();
    std::string echo_now;
    if (g.echo && !ch.echo_text.empty() && !ch.echo_sent) {
      ch.echo_sent = true;
      echo_now = ch.echo_text;
      if (g.top_n >= 0 && !ev.prompt_logprobs.empty())
        for (size_t i = 0; i < ch.prompt_ids.size() && i < ev.prompt_logprobs.size(); ++i)
          add_completion_lp(ch, ch.prompt_ids[i], i == 0 ? nullptr : &ev.prompt_logprobs[i]);
      else
        ch.text_chars += code_points(ch.echo_text);
    }
    if (g.top_n >= 0)
      for (int i = 0; i < ev.n && static_cast<size_t>(i) < ev.logprobs.size(); ++i) {
        if (g.chat) add_chat_lp(ch, ev.tokens[i], ev.logprobs[static_cast<size_t>(i)]);
        else add_completion_lp(ch, ev.tokens[i], &ev.logprobs[static_cast<size_t>(i)]);
      }

    std::string piece, out_text;
    std::vector<text::Delta> deltas;
    bool stopped = false;
    for (int i = 0; i < ev.n - (ev.stop_token ? 1 : 0) && !stopped; ++i) {
      const int32_t t = ev.tokens[i];
      const auto at = ch.marks ? std::find(mark_ids.begin(), mark_ids.end(), t) : mark_ids.end();
      if (at == mark_ids.end()) {
        ch.detok.push(t);
        continue;
      }
      ch.detok.flush(piece);  // the text before the mark, then the mark
      stopped = ch.stop.feed(piece, out_text);
      if (stopped) break;
      ch.stop.flush(out_text);
      ch.parser->feed(out_text, deltas);
      if (g.tool_parse_log) ch.raw += out_text;
      piece.clear();
      out_text.clear();
      const std::string& mark = marks[static_cast<size_t>(at - mark_ids.begin())];
      std::string held;
      stopped = ch.stop.feed(mark, held);  // a stop string can be a mark
      if (stopped) break;
      ch.stop.flush(held);
      ch.parser->mark(mark, deltas);
      if (g.tool_parse_log) ch.raw += mark;
    }
    if (!stopped) {
      if (final_event) ch.detok.flush(piece);
      else ch.detok.take(piece);
      stopped = ch.stop.feed(piece, out_text);
      if (final_event && !stopped) ch.stop.flush(out_text);
    }
    const bool finishing = final_event || stopped;

    if (ch.parser) {
      if (g.tool_parse_log) ch.raw += out_text;
      ch.parser->feed(out_text, deltas);
      if (finishing && !stopped && ev.finish == core::Finish::length) ch.parser->cut();
      if (finishing) ch.parser->finish(deltas);
    }
    if (g.forced) {  // the content is the call(s): collected, never sent as content
      for (const auto& d : deltas)
        if (d.kind == text::Delta::content) ch.content += d.text;
      deltas.erase(std::remove_if(deltas.begin(), deltas.end(), [](const text::Delta& d) { return d.kind == text::Delta::content; }), deltas.end());
    }

    if (finishing) {
      if (stopped) {
        ch.finish = "stop";
      } else {
        switch (ev.finish) {
          case core::Finish::stop: ch.finish = "stop"; break;
          case core::Finish::length: ch.finish = "length"; break;
          case core::Finish::cancelled: ch.finish = "abort"; break;
          case core::Finish::expired: ch.finish = "error"; g.expired = true; break;
          default: ch.finish = "error"; break;
        }
      }
      if (ch.parser && ch.parser->tool_calls() > 0 && std::strcmp(ch.finish, "stop") == 0) ch.finish = "tool_calls";
      if (g.tool_parse_log && ch.parser) {
        log_tool_parse_miss(g, idx, ch);
        ch.raw.clear();
        ch.raw.shrink_to_fit();
      }
      if (g.forced) {
        forced_calls(g, ch);
        // the finish reason: "tool_calls" for required, "stop" for a named function
        if (g.forced == 2 && !ch.calls.empty() && std::strcmp(ch.finish, "stop") == 0) ch.finish = "tool_calls";
        if (g.stream)
          for (size_t i = 0; i < ch.calls.size(); ++i) {
            deltas.push_back({text::Delta::tool_start, ch.calls[i].name, static_cast<int>(i)});
            deltas.push_back({text::Delta::tool_args, ch.calls[i].arguments, static_cast<int>(i)});
          }
      }
    }
    const bool engine_error =
        finishing && !stopped && (ev.finish == core::Finish::error || ev.finish == core::Finish::expired);

    Conn* c = g.conn;
    if (c && g.responses) {  // Responses events / items
      if (g.stream) {
        std::string sse;
        if (g.top_n >= 0 && ch.lp_content.size() != c0) {
          std::string_view v(ch.lp_content);
          v.remove_prefix(c0);
          if (!v.empty() && v.front() == ',') v.remove_prefix(1);
          sep(g.pending_lp);
          g.pending_lp += v;
        }
        for (const text::Delta& x : deltas) {
          if (!g.parallel_calls && (x.kind == text::Delta::tool_start || x.kind == text::Delta::tool_args) && x.index > 0) continue;
          switch (x.kind) {
            case text::Delta::reasoning: g.rstream.reasoning(x.text, sse); break;
            case text::Delta::content:
              g.rstream.content(x.text, g.pending_lp, sse);
              if (!x.text.empty()) g.pending_lp.clear();
              break;
            case text::Delta::tool_start: g.rstream.tool_start(x.text, x.index, sse); break;
            case text::Delta::tool_args: g.rstream.tool_args(x.text, sse); break;
          }
        }
        if (!sse.empty()) {
          http::write_chunk(c->out, sse);
          g.last_write = std::chrono::steady_clock::now();
          mark_dirty(c);
        }
      }
      if (!g.forced) accumulate(ch, deltas);
      else
        for (const auto& d : deltas)
          if (d.kind == text::Delta::reasoning) ch.reasoning += d.text;
      if (finishing && !g.forced && ch.parser) chat_fmt->finish_content(ch.content, ch.parser->tool_markup());
      if (finishing && !g.parallel_calls && ch.calls.size() > 1) ch.calls.resize(1);
    } else if (c) {
      if (g.stream) {
        std::string sse;
        const bool new_lp = g.chat ? ch.lp_content.size() != c0 : ch.lp_tokens.size() != t0;
        if (g.chat) {
          stream_deltas(g, ch, idx, deltas, sse);
          if (new_lp) {
            std::string_view v(ch.lp_content);
            v.remove_prefix(c0);
            if (!v.empty() && v.front() == ',') v.remove_prefix(1);
            choice_chunk(g, idx, sse, "{}", nullptr, "{\"content\":[" + std::string(v) + "]}");
          }
        } else if (!out_text.empty() || !echo_now.empty() || new_lp || (ev.n > 0 && !finishing)) {
          // a step's tokens get a chunk even when they add no text (an EOS under
          // ignore_eos, text held back by the stop matcher or an incomplete UTF-8 sequence);
          // the finishing step's chunk below carries it otherwise
          text_chunk(g, idx, sse, echo_now + out_text, nullptr,
                     new_lp ? completion_lp_json(ch, t0, v0, p0, o0) : std::string("null"));
        }
        if (finishing) {
          if (engine_error) {
            sse += "data: ";
            sse += ev.finish == core::Finish::expired
                       ? error_body({503, "The request waited longer than the queue deadline; retry later.",
                                     "ServiceUnavailableError"})
                       : error_body({500, ev.error.empty() ? "engine error" : ev.error, "InternalServerError"});
            sse += "\n\n";
          } else {
            // The stream's last choice chunk carries the request's timings, unless the usage chunk follows (it does then).
            std::string timings;
            if (g.remaining == 1 && !g.include_usage) append_timings(g, timings);
            if (g.chat) choice_chunk(g, idx, sse, "{}", ch.finish, "null", timings);
            else text_chunk(g, idx, sse, "", ch.finish, "null", timings);
          }
        }
        if (!sse.empty()) {
          http::write_chunk(c->out, sse);
          g.last_write = std::chrono::steady_clock::now();
          mark_dirty(c);
        }
      } else {
        if (g.chat) {
          if (!g.forced) accumulate(ch, deltas);
          else
            for (const auto& d : deltas)
              if (d.kind == text::Delta::reasoning) ch.reasoning += d.text;
          if (finishing && !g.forced && ch.parser) chat_fmt->finish_content(ch.content, ch.parser->tool_markup());
          if (finishing && !g.parallel_calls && ch.calls.size() > 1) ch.calls.resize(1);
        } else {
          ch.text += out_text;
        }
      }
    }

    if (!finishing) return;

    // This choice is over.
    ch.done = true;
    slots.erase(sit);
    if (!final_event && c) engine.cancel(ch.engine_id);  // a stop string ended it: free the slot now
    if (--g.remaining > 0) return;

    // Last choice: finish the response.
    if (c && g.responses) {
      const bool err = g.expired || std::strcmp(ch.finish, "error") == 0;
      const std::string emsg = g.expired ? "The request waited longer than the queue deadline; retry later."
                                         : ev.error.empty() ? std::string("engine error") : ev.error;
      const std::optional<json::Value> timings = err ? std::nullopt : timings_value(g);
      const json::Value* timings_or_null = timings ? &*timings : nullptr;
      if (g.stream) {
        std::string sse;
        if (err) {
          g.rstream.error(g.expired ? 503 : 500, emsg, sse);
        } else {
          json::Value output, use;
          const char* status = responses_result(g, output, use);
          g.rstream.completed(g.meta, status, output, use, timings_or_null, sse);
        }
        http::write_chunk(c->out, sse);
        http::write_last_chunk(c->out);
        mark_dirty(c);
      } else if (err) {
        send_error(c, {g.expired ? 503 : 500, emsg, g.expired ? "ServiceUnavailableError" : "InternalServerError"}, g.keep_alive);
      } else {
        json::Value output, use;
        const char* status = responses_result(g, output, use);
        send_json(c, 200, responses::response_json(g.meta, status, &output, &use, timings_or_null), g.keep_alive);
      }
      c->gen = nullptr;
    } else if (c) {
      if (g.stream) {
        std::string sse;
        if (g.include_usage) {
          sse += g.chunk_head.substr(0, g.chunk_head.size() - std::strlen("[{\"index\":")) + "[]";
          sse += ",\"usage\":";
          usage_json(g, sse);
          append_timings(g, sse);
          sse += "}\n\n";
        }
        sse += "data: [DONE]\n\n";
        http::write_chunk(c->out, sse);
        http::write_last_chunk(c->out);
        mark_dirty(c);
      } else {
        bool any_error = false;
        for (const auto& x : g.choices) any_error |= std::strcmp(x->finish, "error") == 0;
        if (g.expired) {
          const std::string body = error_body({503, "The request waited longer than the queue deadline; retry later.",
                                               "ServiceUnavailableError"});
          http::write_head(c->out, 503, "application/json", body.size(), g.keep_alive, cors() + "Retry-After: 1\r\n");
          c->out += body;
          mark_dirty(c);
        } else if (any_error) send_error(c, {500, "engine error", "InternalServerError"}, g.keep_alive);
        else send_json(c, 200, final_body(g), g.keep_alive);
      }
      c->gen = nullptr;
    }
    record_finished(g);
    const bool ka = g.keep_alive;
    const uint64_t gid = g.id;
    gens.erase(gid);  // frees `g`
    live.store(gens.size(), std::memory_order_relaxed);
    if (c) response_done(c, ka);
  }
};

// =====================================================================================

void fill_launch(Config &cfg, const std::vector<std::string> &args, const std::vector<std::string> &env) {
  constexpr const char *hidden = "(hidden)";
  for (size_t a = 0; a < args.size(); ++a) {
    const std::string &arg = args[a];
    const size_t eq = arg.find('=');
    const bool flag_eq = arg.rfind("--", 0) == 0 && eq != std::string::npos;
    if (flag_eq && (secret_name(arg.substr(0, eq)) || secret_value(std::string_view(arg).substr(eq + 1))))
      cfg.launch_args.push_back(arg.substr(0, eq) + "=" + hidden);
    else if ((a > 0 && args[a - 1].rfind("--", 0) == 0 && secret_name(args[a - 1])) || secret_value(arg))
      cfg.launch_args.emplace_back(hidden);
    else
      cfg.launch_args.push_back(hide_url_credentials(arg));
  }
  for (const std::string &kv : env) {
    const size_t eq = kv.find('=');
    if (eq == std::string::npos || kv.rfind("XEN_", 0) != 0) continue;
    const std::string name = kv.substr(0, eq), value = kv.substr(eq + 1);
    cfg.launch_env.push_back({name, secret_name(name) || secret_value(value) ? hidden : hide_url_credentials(value)});
  }
  std::sort(cfg.launch_env.begin(), cfg.launch_env.end());
}

Server::Server(Config cfg, core::Engine& engine, const text::Tokenizer& tok, const text::ChatFormat* chat)
    : impl_(std::make_unique<Impl>(std::move(cfg), engine, tok, chat)) {}
Server::~Server() = default;
bool Server::listen(std::string& err) { return impl_->listen(err); }
int Server::port() const { return impl_->bound_port; }
core::EventSink* Server::sink() { return impl_.get(); }
void Server::run() { impl_->run(); }
void Server::stop() {
  impl_->stopping.store(true);
  impl_->wake();
}
size_t Server::live_generations() const { return impl_->live.load(std::memory_order_relaxed); }

}  // namespace xenithium:server
