// Gate for the HTTP/1.1 request parser (xenithium/server/http.hpp) that the server and the web console share: body
// framing, the body limit against sizes near 2^64, and the framings a proxy in front could read differently; and the
// Host rule of a local caller (xenithium/server/local_caller.hpp).
#include <cstdio>
#include <string>
#include <string_view>

#include "xenithium/server/http.hpp"
#include "xenithium/server/local_caller.hpp"

namespace {
namespace http = xenithium::http;

int g_checks = 0, g_failures = 0;

void expect(bool ok, const std::string &what) {
  ++g_checks;
  if (!ok) ++g_failures;
  std::printf("[%s] %s\n", ok ? "PASS" : "FAIL", what.c_str());
}

// The body limit the cases use: small, so a size just past it is cheap to send.
constexpr size_t kTestBodyLimitBytes = 16;

struct Parsed {
  http::RequestParser::Status status = http::RequestParser::Status::need_more;
  int error_status = 0;
  std::string body;
};

Parsed parse(std::string_view bytes) {
  http::RequestParser p(http::Limits{.max_body_bytes = kTestBodyLimitBytes});
  Parsed r;
  r.status = p.feed(bytes);
  r.error_status = p.error_status();
  if (r.status == http::RequestParser::Status::done) r.body = p.request().body;
  return r;
}

bool done_with(const Parsed &r, std::string_view body) {
  return r.status == http::RequestParser::Status::done && r.body == body;
}

bool refused_with(const Parsed &r, int status) {
  return r.status == http::RequestParser::Status::error && r.error_status == status;
}

constexpr std::string_view kChunkedHead = "POST /v1/x HTTP/1.1\r\nHost: h\r\nTransfer-Encoding: chunked\r\n\r\n";

void body_framing_cases() {
  expect(done_with(parse("POST /v1/x HTTP/1.1\r\nHost: h\r\nContent-Length: 3\r\n\r\nabc"), "abc"),
         "Content-Length body read");
  expect(done_with(parse(std::string(kChunkedHead) + "3\r\nabc\r\n2\r\nde\r\n0\r\n\r\n"), "abcde"), "chunked body read");
  expect(done_with(parse(std::string(kChunkedHead) + "10\r\n0123456789abcdef\r\n0\r\n\r\n"), "0123456789abcdef"),
         "chunked body of exactly the limit read");
}

// The chunk sizes are summed against the body limit; a size near 2^64 must not wrap that sum.
void chunk_size_limit_cases() {
  expect(refused_with(parse(std::string(kChunkedHead) + "2\r\nab\r\nf\r\n"), 413), "chunks one byte past the limit: 413");
  for (const char *size : {"fffffffffffffffe", "ffffffffffffffff", "fffffffffffffff0"}) {
    const auto r = parse(std::string(kChunkedHead) + "2\r\nab\r\n" + size + "\r\n0\r\n\r\nGET / HTTP/1.1\r\n\r\n");
    expect(refused_with(r, 413), std::string("chunk size ") + size + " after 2 body bytes: 413, not a wrapped limit");
  }
  expect(refused_with(parse(std::string(kChunkedHead) + "10000000000000000\r\n"), 400),
         "chunk size past 64 bits: 400");
}

// cap_body lowers the limit for one request once its head is read (the web console: 1 MiB on most paths); reset()
// gives the next request the limit the parser was made with.
void cap_body_cases() {
  constexpr size_t kCapBytes = 4;
  http::RequestParser p(http::Limits{.max_body_bytes = kTestBodyLimitBytes});
  const std::string sized = "POST /v1/x HTTP/1.1\r\nHost: h\r\nContent-Length: 5\r\n\r\n";
  expect(p.feed(sized) == http::RequestParser::Status::need_more && p.head_done() && p.cap_body(kCapBytes) == http::RequestParser::Status::error &&
             p.error_status() == 413,
         "cap_body: a Content-Length past the lowered limit: 413 before the body");
  p.reset();
  expect(p.feed(sized + "abcde") == http::RequestParser::Status::done, "cap_body: reset() restores the limit given at construction");
  p.reset();
  const std::string head(kChunkedHead);
  expect(p.feed(head) == http::RequestParser::Status::need_more && p.cap_body(kCapBytes) == http::RequestParser::Status::need_more &&
             p.feed(head + "3\r\nabc\r\n2\r\nde\r\n") == http::RequestParser::Status::error && p.error_status() == 413,
         "cap_body: chunks past the lowered limit: 413");
}

// RFC 9112 6.1: a message with both Content-Length and Transfer-Encoding is the usual request-smuggling probe; a proxy
// in front may frame it by the length while the server frames it by the chunks.
void length_with_chunked_cases() {
  const auto r = parse("POST /v1/x HTTP/1.1\r\nHost: h\r\nContent-Length: 4\r\nTransfer-Encoding: chunked\r\n\r\n"
                       "0\r\n\r\n");
  expect(refused_with(r, 400), "Content-Length with Transfer-Encoding: 400");
  const auto reversed = parse("POST /v1/x HTTP/1.1\r\nHost: h\r\nTransfer-Encoding: chunked\r\nContent-Length: 4\r\n\r\n"
                              "0\r\n\r\n");
  expect(refused_with(reversed, 400), "Transfer-Encoding then Content-Length: 400");
}

// Which Host headers name this machine without a DNS lookup someone else controls (local_caller.hpp): what a local
// program sends passes; a name a web page could point at 127.0.0.1 does not.
void host_without_dns_cases() {
  const auto local = [](const char *h) {
    const std::string host(h);
    return xenithium::server::host_without_dns(&host);
  };
  expect(local("127.0.0.1:8000") && local("[::1]:8000") && local("localhost") && local("LocalHost:8000") && local("ui.localhost:8000") &&
             local("192.168.0.20:8000") && xenithium::server::host_without_dns(nullptr),
         "Host: addresses, localhost and *.localhost name this machine; so does no Host at all");
  expect(!local("rebound.example:8000") && !local("localhost.example") && !local("") && !local("[::1"), "Host: other names, an empty one, a broken bracket do not");
}

}  // namespace

int main() {
  body_framing_cases();
  chunk_size_limit_cases();
  cap_body_cases();
  length_with_chunked_cases();
  host_without_dns_cases();
  std::printf("%s: %d checks, %d failures\n", g_failures ? "FAIL" : "PASS", g_checks, g_failures);
  return g_failures ? 1 : 0;
}
