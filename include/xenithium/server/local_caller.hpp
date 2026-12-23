// Xenithium · whether a request on a loopback connection is a program of this machine calling directly. Both the
// server and the console trust such a caller more than one on the network (the server makes it an admin, the console
// lets it change access). A loopback peer alone does not prove it:
//   - a reverse proxy on this machine relays every client it lets in from loopback;
//   - a web page in a browser on this machine calls from loopback too (any site the operator has open);
//   - a page on a domain its author points at 127.0.0.1 (DNS rebinding) is same-origin to the browser.
// Each leaves a mark in the request: proxies add a forwarding header, browsers send Origin on every cross-origin call
// and on every POST, and a rebinding page's Host names the attacker's domain. Proxies that add no header (nginx's
// bare proxy_pass) leave none: their operators turn loopback trust off (XEN_LOOPBACK_ADMIN=0 on the server, a sign-in
// token on the console).
#pragma once

#include <optional>
#include <string>
#include <string_view>

#include "xenithium/server/http.hpp"

namespace xenithium::server {

// The first header a proxy adds when it relays a request (Forwarded, X-Forwarded-For, X-Forwarded-Host,
// X-Forwarded-Proto, X-Real-IP, Via); nullptr = none.
[[nodiscard]] const http::Header* proxy_header(const http::Request& req);

// Whether a Host header names this machine without a DNS lookup someone else controls: `localhost` or a name under
// `.localhost`, or an IP literal (with or without a port). A missing Host (HTTP/1.0) counts: no browser sends one.
[[nodiscard]] bool host_without_dns(const std::string* host);

// For a request on a loopback connection: why it may not be a local program's own call, naming the header that says
// so ("it carries X-Forwarded-For, which a proxy adds"); nullopt = nothing says so.
[[nodiscard]] std::optional<std::string> loopback_doubt(const http::Request& req);

// Who a wrong-token backoff (util/failure_backoff.hpp) counts a request against: its peer's address; on loopback, a
// request a proxy relayed (proxy_header) apart from a direct one. Every client of a proxy on this machine shares its
// address, so without the split one of them sending wrong tokens makes this machine's own programs (the console with
// the right token) wait too. A direct caller that adds a forwarding header only moves itself among the relayed ones; a
// bare proxy adds none and its clients count as direct.
[[nodiscard]] std::string backoff_client(std::string_view address, bool loopback, const http::Request& req);

}  // namespace xenithium::server
