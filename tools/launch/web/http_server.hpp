// Xenithium · the web console's HTTP/1.1 server: one thread per connection (a console has a few browsers, each with at
// most six connections), keep-alive, and responses either whole (Content-Length) or streamed (chunked: server-sent
// events and the engine proxy). Requests are read with the server's incremental parser (xenithium/server/http.hpp).
#pragma once

#include <atomic>
#include <chrono>
#include <cstddef>
#include <functional>
#include <list>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#include "xenithium/server/http.hpp"

namespace xenithium::launch::web {

using HeaderList = std::vector<std::pair<std::string, std::string>>;

// The other end of a connection, from the socket (never from a header).
struct Peer {
  std::string address{};  // "127.0.0.1", "192.168.1.20", "::1"
  bool loopback = false;
};

[[nodiscard]] bool is_loopback_address(std::string_view address);

// The answer to one request on one connection: send() once, or begin_stream(), write() pieces and end(). A HEAD request
// gets the head only. False from any call = the connection is gone (the peer closed it, or the write timed out).
class Response {
 public:
  Response(int fd, bool head_only, bool client_keep_alive);
  Response(const Response &) = delete;
  Response &operator=(const Response &) = delete;

  bool send(int http_status, std::string_view content_type, std::string_view body, const HeaderList &headers = {});
  bool begin_stream(int http_status, std::string_view content_type, const HeaderList &headers = {});
  bool write(std::string_view bytes);
  bool end();

  [[nodiscard]] bool started() const { return started_; }
  [[nodiscard]] bool streaming() const { return streaming_ && !ended_; }
  // The peer closed its side (checked without blocking): a stream stops writing.
  [[nodiscard]] bool peer_closed() const;
  // The connection may carry the next request: the answer is complete, nothing failed, and keep-alive holds.
  [[nodiscard]] bool reusable() const { return keep_alive_ && !failed_ && (!streaming_ || ended_); }
  void close_after() { keep_alive_ = false; }

 private:
  std::string head_of(int http_status, std::string_view content_type, const HeaderList &headers) const;
  bool write_all(std::string_view bytes);

  int fd_;
  bool head_only_;
  bool keep_alive_;
  bool started_ = false;
  bool streaming_ = false;
  bool ended_ = false;
  bool failed_ = false;
};

using Handler = std::function<void(const http::Request &, const Peer &, Response &)>;

// Called once a request's head is in, before its body is read: the most body bytes the request may bring, or nullopt
// after answering it through the Response (refused: the connection closes without reading the body).
using HeadCheck = std::function<std::optional<size_t>(const http::Request &head, const Peer &, Response &)>;

// What one client may hold of the server (designated initialisers; the defaults are the console's).
struct ServeLimits {
  HeadCheck head_check{};  // none: every body up to the parser's limit
  // Browsers open at most six connections per origin; a few tabs and a benchmark client stay far below this. Past it
  // a connection gets 503 at once instead of a thread; an address other than loopback gets at most half of them.
  size_t max_connections = 64;
  // A request must arrive within this, plus a second per min_receive_bytes_per_s of it, from its first byte (or from
  // the connection's start): else 408. A client trickling bytes cannot hold a thread.
  std::chrono::seconds request_receive{30};
  size_t min_receive_bytes_per_s = 16 * 1024;
};

class HttpServer {
 public:
  explicit HttpServer(Handler handler, ServeLimits limits = {});
  ~HttpServer();
  HttpServer(const HttpServer &) = delete;
  HttpServer &operator=(const HttpServer &) = delete;

  // Binds host:port (port 0 = a free one) and starts accepting. Throws std::runtime_error naming the address and why.
  void start(const std::string &host, int port);
  [[nodiscard]] int port() const { return port_; }
  // Closes the listening socket and every connection (a stream's writes then fail), and joins their threads.
  void stop();

 private:
  using Clock = std::chrono::steady_clock;
  struct Connection {
    int fd = -1;
    Peer peer{};
    std::thread thread{};
    std::atomic<bool> done{false};
    // Since when a kept-alive connection has waited for its next request (steady clock ticks); 0 while a request is
    // arriving or being answered. Only such a connection may be ended to make room (make_room).
    std::atomic<Clock::rep> idle_since{0};
    std::atomic<bool> evicted{false};  // make_room ended its wait: its thread closes it at its next poll step
  };
  void accept_loop();
  void serve(Connection &c, const Peer &peer);
  void reap_finished();
  // Why a new connection from `peer` is turned away (503), or nullopt: the cap, or the address's share. Connections
  // make_room ended no longer count. Under mu_.
  [[nodiscard]] std::optional<std::string> busy_for(const Peer &peer) const;
  // Room for a connection from `peer` at the cap or past its address's share: ends the kept-alive connection that has
  // waited longest for a next request (the address's own when its share is full), so idle connections cannot hold the
  // console's threads against new ones. false = every counted connection is busy with a request. Under mu_.
  bool make_room(const Peer &peer);
  // Runs ServeLimits::head_check on a parsed head and lowers the body limit to what it allows; false = refused and
  // answered (the connection is to close).
  bool admit_body(int fd, http::RequestParser &parser, const Peer &peer);
  // The request arriving since `since`, `bytes_in` of it so far, is past ServeLimits::request_receive and its rate.
  [[nodiscard]] bool late(Clock::time_point since, size_t bytes_in) const;
  // A closing error answer in plain text, then linger_close.
  void refuse(int fd, int http_status, const std::string &why);
  // Ends the write side and drops what the client still sends for a while: closing with unread input would reset the
  // connection, and the reset can destroy the answer before the client reads it.
  void linger_close(int fd);

  Handler handler_;
  ServeLimits limits_;
  int listen_fd_ = -1;
  int wake_pipe_[2] = {-1, -1};  // stop() writes a byte: the accept loop's poll returns
  int port_ = 0;
  std::atomic<bool> stopping_{false};
  std::thread acceptor_{};
  std::mutex mu_;
  std::list<std::unique_ptr<Connection>> connections_;
};

}  // namespace xenithium::launch::web
