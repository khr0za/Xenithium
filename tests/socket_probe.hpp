// Raw-socket probes the server and console tests share: this machine's address seen from outside loopback, an IPv4
// connection to it, and "what arrives within so many ms".
#pragma once

#include <arpa/inet.h>
#include <ifaddrs.h>
#include <netinet/in.h>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>

#include <cstdint>
#include <string>

namespace xenithium::test {

// This machine's first IPv4 address that is not loopback (host order); 0 without one (the remote-client checks skip).
inline uint32_t outside_ipv4() {
  ifaddrs *list = nullptr;
  if (getifaddrs(&list) != 0) return 0;
  uint32_t found = 0;
  for (ifaddrs *i = list; i && !found; i = i->ifa_next)
    if (i->ifa_addr && i->ifa_addr->sa_family == AF_INET) {
      const uint32_t a = ntohl(reinterpret_cast<const sockaddr_in *>(i->ifa_addr)->sin_addr.s_addr);
      if ((a >> 24) != 127) found = a;
    }
  freeifaddrs(list);
  return found;
}

// A blocking TCP connection to `address` (host order) : port; -1 when it fails.
inline int connect_ipv4(uint32_t address, int port) {
  const int fd = ::socket(AF_INET, SOCK_STREAM | SOCK_CLOEXEC, 0);
  sockaddr_in a{};
  a.sin_family = AF_INET;
  a.sin_port = htons(static_cast<uint16_t>(port));
  a.sin_addr.s_addr = htonl(address);
  if (fd >= 0 && ::connect(fd, reinterpret_cast<sockaddr *>(&a), sizeof a) == 0) return fd;
  if (fd >= 0) ::close(fd);
  return -1;
}

// Bytes that arrive on fd within `ms`: "" when none came, "closed" when the other end closed the connection.
inline std::string read_within(int fd, int ms) {
  pollfd p{fd, POLLIN, 0};
  if (::poll(&p, 1, ms) <= 0) return "";
  char b[4096];
  const ssize_t r = ::recv(fd, b, sizeof b, 0);
  return r <= 0 ? std::string("closed") : std::string(b, static_cast<size_t>(r));
}

}  // namespace xenithium::test
