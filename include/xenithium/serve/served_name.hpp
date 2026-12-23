// The model name a server has when none is set, and the name it had before the engine was called Blueshift. A server
// with one of the two answers to both, so clients set up with the old name keep working.
#pragma once

#include <string_view>

namespace xenithium::serve {

inline constexpr std::string_view kDefaultServedName = "blueshift";
inline constexpr std::string_view kOldServedName = "xenithium";

// Whether a request's model name means the served model.
constexpr bool names_model(std::string_view asked, std::string_view served) {
  const auto is_default = [](std::string_view s) { return s == kDefaultServedName || s == kOldServedName; };
  return asked == served || (is_default(asked) && is_default(served));
}

}  // namespace xenithium::serve
