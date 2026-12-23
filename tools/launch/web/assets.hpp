// Changed by khr0za.
// Xenithium · the browser app inside the launcher: every file of the console's dist/ (or the placeholder page of a
// build without Node), written into a C++ source at build time by blueshift-console-embed, served with ETags. Routing
// is by hash (#/serve), so the app is one index.html and its assets; /THIRD-PARTY-NOTICES.txt is a file like the others.
#pragma once

#include <cstddef>
#include <span>
#include <string_view>

#include "http_server.hpp"

namespace xenithium::launch::web {

struct Asset {
  std::string_view path;  // "/index.html", "/assets/index-B3d4Q7xi.js"
  std::string_view content_type;
  std::string_view etag;  // quoted, from the SHA-256 of the bytes
  const unsigned char *data;
  std::size_t size;
  [[nodiscard]] std::string_view bytes() const { return {reinterpret_cast<const char *>(data), size}; }
};

namespace embedded {
// Defined by the generated source (blueshift-console-embed).
extern const Asset kAssets[];
extern const std::size_t kAssetCount;
extern const bool kPlaceholder;  // the page saying how to build the app, not the app
}  // namespace embedded

[[nodiscard]] std::span<const Asset> assets();
[[nodiscard]] bool assets_are_placeholder();
// The asset a GET path names ("/" = /index.html); nullptr = none.
[[nodiscard]] const Asset *find_asset(std::string_view path);
// Answers a GET or HEAD for a static file: 200 with the bytes, 304 when If-None-Match carries its ETag. False = no
// such file (the caller answers 404).
bool serve_asset(const http::Request &req, Response &res);

}  // namespace xenithium::launch::web
