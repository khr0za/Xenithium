// Xenithium · the engine's admin token as the console uses it. It is the console's own secret, not the operator's:
// the console makes it once (32 random bytes, kept in the `admin` section of console.json, mode 0600), passes it in
// the environment of every server it launches and sends it with its own engine calls (Chat, benchmarks, Lab, the
// requests log, drain). Browsers never get it: with API keys required it admits like a key. XEN_ADMIN_TOKEN in the
// launcher's environment (console.env) wins, for a server some other program starts or a script on another machine.
#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>

#include "store.hpp"
#include "xenithium/util/json.hpp"

namespace xenithium::launch::web {

struct AdminTokenRecord {
  static constexpr std::string_view kSection = "admin";
  std::string token{};
  std::optional<int64_t> changed_at_ms{};  // when the console made it
  [[nodiscard]] static AdminTokenRecord from_json(const json::Value &v);
  [[nodiscard]] json::Value to_json() const;
};

[[nodiscard]] std::string admin_token(const ConsoleStore &store);
// Whether the environment decides it (Keys then shows it and cannot regenerate it).
[[nodiscard]] bool admin_token_from_environment();
// Why the console must not start with the environment's XEN_ADMIN_TOKEN (util/token_rules.hpp; every server it
// launches would refuse it too); nullopt = it may, or the environment sets none.
[[nodiscard]] std::optional<std::string> admin_token_refusal();
// Makes the console's token when neither the environment nor console.json has one: the first start, or a console.json
// from a build that let the operator remove it.
void ensure_admin_token(ConsoleStore &store);
// A new token in place of the console's own; a running server keeps the earlier one until its next start.
void regenerate_admin_token(ConsoleStore &store);

}  // namespace xenithium::launch::web
