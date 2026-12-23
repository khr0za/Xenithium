// Xenithium · what a token or key someone types must be: the console's sign-in token, an API key the operator brings,
// the server's admin token (XEN_ADMIN_TOKEN). One rule for all of them, so a token the console takes also starts a
// server. Generated tokens (32 random bytes, base64url: 43 characters) pass it by construction. Header-only.
#pragma once

#include <algorithm>
#include <cstddef>
#include <optional>
#include <set>
#include <string>
#include <string_view>

namespace xenithium::util {

inline constexpr size_t kMinTokenChars = 16;
inline constexpr size_t kMaxTokenChars = 256;
// Fewer distinct characters than this is a pattern, not a token (the console app's own rule: lib/logic/access.ts
// badToken).
inline constexpr size_t kMinDistinctTokenChars = 6;

// nullopt = the token is usable; else what is wrong with it, in words a person acts on.
[[nodiscard]] inline std::optional<std::string> token_problem(std::string_view token) {
  if (!token.empty() && (token.front() == ' ' || token.back() == ' ')) return "Remove the spaces at its start or end.";
  if (token.size() < kMinTokenChars) return "Use at least " + std::to_string(kMinTokenChars) + " characters.";
  if (token.size() > kMaxTokenChars) return "Use at most " + std::to_string(kMaxTokenChars) + " characters.";
  if (std::ranges::any_of(token, [](unsigned char c) { return c < 0x21 || c > 0x7e; })) return "Use letters, digits and symbols, without spaces.";
  if (std::set<char>(token.begin(), token.end()).size() < kMinDistinctTokenChars) return "Use more different characters.";
  return std::nullopt;
}

}  // namespace xenithium::util
