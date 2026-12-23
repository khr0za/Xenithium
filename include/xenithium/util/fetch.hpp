// Xenithium · media URLs: the bytes behind an image / video URL of a request. data: URLs decode in place
// (util:parse_data_url); http:// and https:// are fetched with a GET (plain sockets; https through the system's
// OpenSSL loaded at run time, util/tls.hpp) under these rules: redirects followed, a size cap, a timeout, an
// optional allow-list of host names, and without that list only public addresses. file:// and other schemes are
// refused.
#pragma once

#include <chrono>
#include <cstddef>
#include <string>
#include <string_view>
#include <vector>

namespace xenithium::util {

struct FetchOptions {
  bool enabled = true;  // false: http(s) URLs are refused (data: only)
  double timeout_s = 30;  // all of a request's fetches together (connect, redirects, bodies)
  size_t max_bytes = 256ull << 20;  // the download cap of a request's fetches together (256 MiB)
  int max_redirects = 10;
  // Host names or address literals (lower case), checked on every hop. Empty = any host whose address is public
  // (public_address); a listed host may resolve to any address, since the operator named it.
  std::vector<std::string> allowed_domains;
  std::string ca_file;  // https trust store (PEM); empty = the system's
};

// What one request's fetches may still spend together. Every fetch of the request draws from one budget, so neither
// the number of links in a request nor a slow server holds a prepare thread past the timeout or takes more than
// max_bytes.
struct FetchBudget {
  std::chrono::steady_clock::time_point deadline;
  size_t bytes_left = 0;
};
// A budget of the options' timeout and size cap, starting now.
[[nodiscard]] FetchBudget fetch_budget(const FetchOptions &opt);

struct UrlParts {
  std::string scheme, host, port, path;  // scheme lower case; path with its query, without the fragment; IPv6 host bare
};
// "http(s)://[user@]host[:port][/path][?query][#frag]" -> parts; false for anything else.
bool split_url(const std::string &url, UrlParts &out);

// Whether a numeric IPv4 / IPv6 address is on the public internet: false for this machine (loopback, unspecified),
// private and shared networks (RFC 1918, 100.64/10, fc00::/7), link-local (169.254/16 with the cloud metadata
// address, fe80::/10), multicast, documentation and reserved ranges, and a v4-mapped / NAT64 / 6to4 address whose
// IPv4 part is one of those. Not an address literal: false.
[[nodiscard]] bool public_address(std::string_view ip);

// One http(s) GET with the options' rules, drawing on `budget`: the 2xx body. false + err (a message a 400 can carry)
// otherwise.
bool fetch_url(const std::string &url, const FetchOptions &opt, FetchBudget &budget, std::string &body, std::string &err);
// One fetch with a budget of its own.
bool fetch_url(const std::string &url, const FetchOptions &opt, std::string &body, std::string &err);

// A request's media URL -> its bytes: data: (base64) in place, http(s) fetched from `budget`. false + err.
bool load_media_url(const std::string &url, const FetchOptions &opt, FetchBudget &budget, std::string &bytes, std::string &err);
bool load_media_url(const std::string &url, const FetchOptions &opt, std::string &bytes, std::string &err);

// "a.com, B.org" -> {"a.com", "b.org"}.
std::vector<std::string> split_domains(const std::string &list);

}  // namespace xenithium:util
