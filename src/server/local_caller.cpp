// Xenithium · whether a request on a loopback connection is a program of this machine calling directly
// (local_caller.hpp).
#include "xenithium/server/local_caller.hpp"

#include <arpa/inet.h>

#include <algorithm>
#include <array>
#include <cctype>

namespace xenithium::server {

namespace {

// The headers proxies add when they relay a request: RFC 7239's Forwarded, the de-facto X-Forwarded-* and X-Real-IP,
// and RFC 9110's Via. Lower-case, as the parser stores names.
constexpr std::array<std::string_view, 6> kProxyHeaders = {"forwarded", "x-forwarded-for", "x-forwarded-host", "x-forwarded-proto", "x-real-ip", "via"};

// The most of a header's value an answer repeats: enough to recognise it, not a channel for a long string.
constexpr size_t kQuotedValueChars = 64;

std::string lower(std::string_view s) {
  std::string out(s);
  std::ranges::transform(out, out.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
  return out;
}

// The host of a Host header without its port: "127.0.0.1:8000" -> "127.0.0.1", "[::1]:8000" -> "::1".
std::string host_part(std::string_view host) {
  if (host.starts_with('[')) {
    const size_t close = host.find(']');
    return close == std::string_view::npos ? std::string() : std::string(host.substr(1, close - 1));
  }
  return lower(host.substr(0, host.find(':')));
}

bool is_ip_literal(const std::string& host) {
  in6_addr scratch{};
  return inet_pton(AF_INET, host.c_str(), &scratch) == 1 || inet_pton(AF_INET6, host.c_str(), &scratch) == 1;
}

std::string quoted(std::string_view value) {
  return "\"" + std::string(value.substr(0, kQuotedValueChars)) + (value.size() > kQuotedValueChars ? "...\"" : "\"");
}

}  // namespace

const http::Header* proxy_header(const http::Request& req) {
  const auto relayed = std::ranges::find_if(req.headers, [](const http::Header& h) { return std::ranges::find(kProxyHeaders, h.name) != kProxyHeaders.end(); });
  return relayed == req.headers.end() ? nullptr : &*relayed;
}

bool host_without_dns(const std::string* host) {
  if (!host) return true;
  const std::string h = host_part(*host);
  return h == "localhost" || h.ends_with(".localhost") || is_ip_literal(h);
}

std::optional<std::string> loopback_doubt(const http::Request& req) {
  if (const http::Header* relayed = proxy_header(req)) return "it carries " + relayed->name + ", which a proxy adds";
  if (const std::string* origin = req.header("origin")) return "it carries Origin " + quoted(*origin) + ": a web page sent it";
  if (const std::string* host = req.header("host"); !host_without_dns(host)) return "its Host " + quoted(*host) + " is a name, not this machine's address";
  return std::nullopt;
}

std::string backoff_client(std::string_view address, bool loopback, const http::Request& req) {
  std::string client(address);
  if (loopback && proxy_header(req)) client += " relayed";
  return client;
}

}  // namespace xenithium::server
