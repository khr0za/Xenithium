// Xenithium · one HTTP/1.1 request from the console to the engine on its own connection, its answer read as it arrives:
// the head first (status and headers, which the proxy passes on), then the body piece by piece (a chat reply or the
// engine's event stream is forwarded as it comes, never buffered whole). Body framing by the benchmark's decoder.
#pragma once

#include <chrono>
#include <functional>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "http_stream.hpp"

namespace xenithium::launch::web {

struct UpstreamRequest {
  std::string method = "GET";
  std::string target = "/";  // path and query
  std::vector<std::pair<std::string, std::string>> headers{};  // sent as given (Host, Content-Length, Connection are added)
  std::string body{};
};

class UpstreamCall {
 public:
  enum class Read { data, end, timeout, failed };

  UpstreamCall() = default;
  ~UpstreamCall();
  UpstreamCall(const UpstreamCall &) = delete;
  UpstreamCall &operator=(const UpstreamCall &) = delete;

  // Connects and sends the request. False = the engine is unreachable (error() says why).
  bool open(const std::string &host, int port, const UpstreamRequest &req, std::chrono::milliseconds connect_timeout);
  // Reads until the response head is in. False = the connection failed or the answer is not HTTP.
  bool read_head(std::chrono::milliseconds timeout);
  // Called once with the answer's status when its head is in (the engine client watches how its token was taken).
  void on_head(std::function<void(int status)> observer) { on_head_ = std::move(observer); }
  [[nodiscard]] int status() const { return status_; }
  // A response header (name compared case-insensitively); nullopt when absent.
  [[nodiscard]] std::optional<std::string> header(std::string_view name) const;
  [[nodiscard]] const std::vector<std::pair<std::string, std::string>> &headers() const { return headers_; }
  // Body bytes that came, appended to `out`, waiting up to `wait` for some. `end` once the body is complete.
  Read read_body(std::string &out, std::chrono::milliseconds wait);
  // The whole rest of the body (small answers), within `timeout`; false when it did not complete.
  bool read_all(std::string &out, std::chrono::milliseconds timeout);
  [[nodiscard]] const std::string &error() const { return error_; }
  // The connection ended or failed (a read_head that returned false for this reason will not succeed later).
  [[nodiscard]] bool connection_lost() const { return closed_by_peer_ || fd_ < 0 || not_http_; }
  // The socket, to wait on it beside another (the proxy watches the browser too).
  [[nodiscard]] int fd() const { return fd_; }
  void close();

 private:
  bool fill(std::chrono::milliseconds wait, std::string &got);  // one read; false on timeout or failure (error_ set when failed)
  bool parse_head(std::string_view head);

  int fd_ = -1;
  std::string pending_;  // bytes read before the head was complete
  bench::HttpResponseDecoder decoder_;
  int status_ = 0;
  std::vector<std::pair<std::string, std::string>> headers_;
  std::string error_;
  bool head_done_ = false;
  bool closed_by_peer_ = false;
  bool not_http_ = false;  // the answer's head could not be read
  std::function<void(int)> on_head_{};
};

}  // namespace xenithium::launch::web
