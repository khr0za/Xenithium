// Xenithium · access routes: GET/PUT /api/access, POST/DELETE /api/session.
#include "console.hpp"
#include "json_out.hpp"
#include "modules.hpp"

namespace xenithium::launch::web {

void add_access_routes(Router &router, Console &c) {
  router.add("GET", "/api/access", [&c](Call &call) { reply_json(call.res, status::kOk, c.access.describe(call.req)); });

  router.add("PUT", "/api/access", [&c](Call &call) {
    std::optional<std::string> cookie;
    const json::Value access = c.access.change(call.body(), call.req, call.peer, cookie);
    c.activity.note(ActivityLevel::ok, string_at(access, "auth") == "token" ? "Console token set" : "Console token turned off");
    HeaderList headers;
    if (cookie) headers.emplace_back("Set-Cookie", *cookie);
    reply_json(call.res, status::kOk, access, headers);
  });

  router.add("POST", "/api/session", [&c](Call &call) {
    const std::string cookie = c.access.sign_in(string_at(call.body(), "token").value_or(""), call.req, call.peer);
    reply_no_content(call.res, {{"Set-Cookie", cookie}});
  });

  router.add("DELETE", "/api/session", [&c](Call &call) { reply_no_content(call.res, {{"Set-Cookie", c.access.sign_out(call.req)}}); });
}

}  // namespace xenithium::launch::web
