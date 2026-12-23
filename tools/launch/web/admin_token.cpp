// Xenithium · the engine's admin token as the console uses it (admin_token.hpp).
#include "admin_token.hpp"

#include "clock.hpp"
#include "json_out.hpp"
#include "secrets.hpp"
#include "xenithium/util/env.hpp"
#include "xenithium/util/token_rules.hpp"

namespace xenithium::launch::web {

namespace {

// As an API key's random part: 32 bytes, 43 base64url characters, well inside the 16..256 token rule.
constexpr size_t kAdminTokenBytes = 32;

void put_new_token(ConsoleStore &store) {
  store.put(AdminTokenRecord{.token = base64url(random_bytes(kAdminTokenBytes)), .changed_at_ms = unix_now_ms()});
}

}  // namespace

AdminTokenRecord AdminTokenRecord::from_json(const json::Value &v) {
  return {.token = string_at(v, "token").value_or(""), .changed_at_ms = int_at(v, "changed_at_ms")};
}

json::Value AdminTokenRecord::to_json() const { return jobj({{"token", jstr(token)}, {"changed_at_ms", jint_or_null(changed_at_ms)}}); }

bool admin_token_from_environment() { return util::env_set("XEN_ADMIN_TOKEN"); }

std::optional<std::string> admin_token_refusal() {
  const auto env = util::env_text("XEN_ADMIN_TOKEN");
  if (!env || env->empty()) return std::nullopt;
  if (const std::optional<std::string> p = util::token_problem(*env))
    return "XEN_ADMIN_TOKEN (config/console.env or the environment) cannot be used: " + *p + " Or remove it, and the console makes its own.";
  return std::nullopt;
}

std::string admin_token(const ConsoleStore &store) {
  if (const auto env = util::env_text("XEN_ADMIN_TOKEN"); env && !env->empty()) return std::string(*env);
  return store.get<AdminTokenRecord>().token;
}

void ensure_admin_token(ConsoleStore &store) {
  if (!admin_token(store).empty()) return;
  put_new_token(store);
}

void regenerate_admin_token(ConsoleStore &store) { put_new_token(store); }

}  // namespace xenithium::launch::web
