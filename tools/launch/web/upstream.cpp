// Xenithium · one HTTP/1.1 request from the console to the engine (upstream.hpp).
#include "upstream.hpp"

#include <fcntl.h>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <memory>

namespace xenithium::launch::web {

namespace {

constexpr size_t kReadChunkBytes = 64 * 1024;
// A request the engine does not take within this time is a dead engine.
constexpr int kSendTimeoutS = 30;

bool same_name(std::string_view a, std::string_view b) {
  return a.size() == b.size() && std::equal(a.begin(), a.end(), b.begin(), [](char x, char y) { return std::tolower(static_cast<unsigned char>(x)) == std::tolower(static_cast<unsigned char>(y)); });
}

int connect_with_timeout(const addrinfo &ai, std::chrono::milliseconds timeout, std::string &error) {
  const int fd = ::socket(ai.ai_family, SOCK_STREAM | SOCK_CLOEXEC | SOCK_NONBLOCK, 0);
  if (fd < 0) {
    error = std::strerror(errno);
    return -1;
  }
  if (::connect(fd, ai.ai_addr, ai.ai_addrlen) != 0 && errno != EINPROGRESS) {
    error = std::strerror(errno);
    ::close(fd);
    return -1;
  }
  pollfd p{.fd = fd, .events = POLLOUT, .revents = 0};
  int so_error = 0;
  socklen_t len = sizeof so_error;
  if (::poll(&p, 1, static_cast<int>(timeout.count())) <= 0 || getsockopt(fd, SOL_SOCKET, SO_ERROR, &so_error, &len) != 0 || so_error != 0) {
    error = so_error ? std::strerror(so_error) : "no answer within " + std::to_string(timeout.count()) + " ms";
    ::close(fd);
    return -1;
  }
  fcntl(fd, F_SETFL, fcntl(fd, F_GETFL) & ~O_NONBLOCK);
  const timeval send_timeout{.tv_sec = kSendTimeoutS, .tv_usec = 0};
  setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &send_timeout, sizeof send_timeout);
  const int on = 1;
  setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &on, sizeof on);
  return fd;
}

}  // namespace

UpstreamCall::~UpstreamCall() { close(); }

void UpstreamCall::close() {
  if (fd_ >= 0) ::close(fd_);
  fd_ = -1;
}

bool UpstreamCall::open(const std::string &host, int port, const UpstreamRequest &req, std::chrono::milliseconds connect_timeout) {
  addrinfo hints{};
  hints.ai_family = AF_UNSPEC;
  hints.ai_socktype = SOCK_STREAM;
  hints.ai_flags = AI_NUMERICSERV;
  addrinfo *found = nullptr;
  if (const int rc = getaddrinfo(host.c_str(), std::to_string(port).c_str(), &hints, &found); rc != 0) {
    error_ = std::string("cannot resolve ") + host + ": " + gai_strerror(rc);
    return false;
  }
  std::unique_ptr<addrinfo, decltype(&freeaddrinfo)> guard(found, &freeaddrinfo);
  fd_ = connect_with_timeout(*found, connect_timeout, error_);
  if (fd_ < 0) {
    error_ = "cannot connect to " + host + ":" + std::to_string(port) + ": " + error_;
    return false;
  }
  std::string out = req.method + " " + req.target + " HTTP/1.1\r\nHost: " + host + ":" + std::to_string(port) + "\r\nConnection: close\r\n";
  for (const auto &[name, value] : req.headers) out += name + ": " + value + "\r\n";
  if (!req.body.empty() || req.method == "POST" || req.method == "PUT" || req.method == "PATCH") out += "Content-Length: " + std::to_string(req.body.size()) + "\r\n";
  out += "\r\n";
  out += req.body;
  std::string_view left = out;
  while (!left.empty()) {
    const ssize_t n = ::send(fd_, left.data(), left.size(), MSG_NOSIGNAL);
    if (n < 0 && errno == EINTR) continue;
    if (n <= 0) {
      error_ = std::string("cannot send the request: ") + std::strerror(errno);
      close();
      return false;
    }
    left.remove_prefix(static_cast<size_t>(n));
  }
  return true;
}

bool UpstreamCall::fill(std::chrono::milliseconds wait, std::string &got) {
  if (fd_ < 0 || closed_by_peer_) return false;
  pollfd p{.fd = fd_, .events = POLLIN, .revents = 0};
  const int ready = ::poll(&p, 1, static_cast<int>(wait.count()));
  if (ready == 0 || (ready < 0 && errno == EINTR)) return false;
  char buf[kReadChunkBytes];
  const ssize_t n = ready < 0 ? -1 : ::recv(fd_, buf, sizeof buf, 0);
  if (n <= 0) {
    closed_by_peer_ = true;
    if (n < 0) error_ = std::string("the connection failed: ") + std::strerror(errno);
    return false;
  }
  got.append(buf, static_cast<size_t>(n));
  return true;
}

bool UpstreamCall::parse_head(std::string_view head) {
  const size_t eol = head.find("\r\n");
  const std::string_view status_line = head.substr(0, eol);
  if (!status_line.starts_with("HTTP/1.") || status_line.size() < 12) {
    error_ = "the engine's answer is not HTTP";
    return false;
  }
  status_ = std::atoi(std::string(status_line.substr(9, 3)).c_str());
  for (size_t at = eol == std::string_view::npos ? head.size() : eol + 2; at < head.size();) {
    const size_t end = std::min(head.find("\r\n", at), head.size());
    const std::string_view line = head.substr(at, end - at);
    if (const size_t colon = line.find(':'); colon != std::string_view::npos) {
      std::string_view value = line.substr(colon + 1);
      while (!value.empty() && (value.front() == ' ' || value.front() == '\t')) value.remove_prefix(1);
      headers_.emplace_back(std::string(line.substr(0, colon)), std::string(value));
    }
    at = end + 2;
  }
  return true;
}

bool UpstreamCall::read_head(std::chrono::milliseconds timeout) {
  const auto deadline = std::chrono::steady_clock::now() + timeout;
  while (!head_done_) {
    if (const size_t end = pending_.find("\r\n\r\n"); end != std::string::npos) {
      if (!parse_head(std::string_view(pending_).substr(0, end))) {
        not_http_ = true;
        return false;
      }
      head_done_ = true;
      if (on_head_) on_head_(status_);
      std::string body;
      if (!decoder_.feed(pending_, body)) {
        error_ = decoder_.error();
        not_http_ = true;
        return false;
      }
      pending_ = std::move(body);  // the body bytes that came with the head
      return true;
    }
    const auto left = std::chrono::duration_cast<std::chrono::milliseconds>(deadline - std::chrono::steady_clock::now());
    if (left.count() <= 0) {
      error_ = "the engine sent no answer within " + std::to_string(timeout.count()) + " ms";
      return false;
    }
    if (!fill(left, pending_) && closed_by_peer_) {
      if (error_.empty()) error_ = "the engine closed the connection before answering";
      return false;
    }
  }
  return true;
}

std::optional<std::string> UpstreamCall::header(std::string_view name) const {
  for (const auto &[k, v] : headers_)
    if (same_name(k, name)) return v;
  return std::nullopt;
}

UpstreamCall::Read UpstreamCall::read_body(std::string &out, std::chrono::milliseconds wait) {
  if (!pending_.empty()) {
    out += pending_;
    pending_.clear();
    return Read::data;
  }
  if (decoder_.done() || (closed_by_peer_ && error_.empty())) return Read::end;
  std::string got;
  if (!fill(wait, got)) return closed_by_peer_ ? (error_.empty() ? Read::end : Read::failed) : Read::timeout;
  const size_t before = out.size();
  if (!decoder_.feed(got, out)) {
    error_ = decoder_.error();
    return Read::failed;
  }
  if (out.size() > before) return Read::data;
  return decoder_.done() ? Read::end : Read::timeout;
}

bool UpstreamCall::read_all(std::string &out, std::chrono::milliseconds timeout) {
  const auto deadline = std::chrono::steady_clock::now() + timeout;
  while (true) {
    const auto left = std::chrono::duration_cast<std::chrono::milliseconds>(deadline - std::chrono::steady_clock::now());
    if (left.count() <= 0) return false;
    switch (read_body(out, left)) {
      case Read::data:
      case Read::timeout: continue;
      case Read::end: return true;
      case Read::failed: return false;
    }
  }
}

}  // namespace xenithium::launch::web
