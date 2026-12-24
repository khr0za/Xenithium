// Changed by khr0za.
// Xenithium · special tokens' letters in a request's text (xenithium/server/placeholder_literals.hpp).
#include "xenithium/server/placeholder_literals.hpp"

#include <string>
#include <utility>

namespace xenithium::server {

namespace {

constexpr size_t npos = std::string::npos;

// One token's text and the marker standing in for it while the request renders again.
struct Swap {
  std::string literal, marker;
};

// Letters and digits only: no template filter and no tojson escapes or splits it.
std::string marker_absent_from(std::string_view rendered, size_t kind) {
  for (size_t nonce = 0;; ++nonce) {
    std::string m = "XenPlaceholderLiteral" + std::to_string(kind) + "n" + std::to_string(nonce) + "X";
    if (rendered.find(m) == npos) return m;
  }
}

void replace_all(std::string &s, std::string_view from, std::string_view to) {
  for (size_t at = s.find(from); at != npos; at = s.find(from, at + to.size())) s.replace(at, from.size(), to);
}

// Every string the template can print; a media part's URL is not text and stays as sent. The JSON text of a call's arguments can
// hold '<' and '>' as \u003c and \u003e.
template <class V, class F>
void each_string(V &v, F &&f, bool arguments = false) {
  if (v.is_string()) f(v.str, arguments);
  else if (v.is_array())
    for (auto &e : v.arr) each_string(e, f);
  else if (v.is_object())
    for (auto &m : v.obj)
      if (m.first != "image_url" && m.first != "video_url") each_string(m.second, f, m.first == "arguments");
}

std::string escaped(std::string_view s, bool upper) {
  std::string out;
  for (const char c : s) c == '<' ? out += upper ? "\\u003C" : "\\u003c" : c == '>' ? out += upper ? "\\u003E" : "\\u003e" : out += c;
  return out;
}

bool holds(const json::Value &v, std::string_view literal) {
  bool any = false;
  each_string(v, [&](const std::string &s, bool arguments) {
    any = any || s.find(literal) != npos || (arguments && (s.find(escaped(literal, false)) != npos || s.find(escaped(literal, true)) != npos));
  });
  return any;
}

void swap_in(json::Value &v, std::span<const Swap> swaps) {
  each_string(v, [&](std::string &s, bool arguments) {
    for (const Swap &w : swaps) {
      replace_all(s, w.literal, w.marker);
      if (arguments) replace_all(s, escaped(w.literal, false), w.marker), replace_all(s, escaped(w.literal, true), w.marker);
    }
  });
}

// The leftmost marker in s at or after `from`: its position and swap, or npos.
std::pair<size_t, const Swap *> next_marker(std::string_view s, size_t from, std::span<const Swap> swaps) {
  std::pair<size_t, const Swap *> best{npos, nullptr};
  for (const Swap &w : swaps) {
    const size_t at = s.find(w.marker, from);
    if (at < best.first) best = {at, &w};
  }
  return best;
}

}  // namespace

std::optional<std::vector<int32_t>> encode_quoted_tokens_as_text(const PromptSource &src, std::string_view rendered, const text::Tokenizer &tok,
                                                                 std::span<const int32_t> token_ids) {
  std::vector<Swap> swaps;
  for (const int32_t id : token_ids) {
    if (id < 0) continue;
    std::string literal;
    tok.decode_piece(id, literal, false);
    if (literal.empty() || tok.token_id(literal) != id || !(holds(src.messages, literal) || (src.tools && holds(*src.tools, literal)))) continue;
    swaps.push_back({literal, marker_absent_from(rendered, swaps.size())});
  }
  if (swaps.empty()) return std::nullopt;

  for (const bool results_only : {false, true}) {
    json::Value messages = src.messages;
    std::optional<json::Value> tools;
    if (results_only) {
      if (!messages.is_array()) break;
      for (json::Value &m : messages.arr)
        if (const std::string *role = m.is_object() ? m.get_string("role") : nullptr; role && *role == "tool") swap_in(m, swaps);
    } else {
      swap_in(messages, swaps);
      if (src.tools) swap_in(tools.emplace(*src.tools), swaps);
    }
    std::string swapped, err;
    if (!src.format.render(messages, tools ? &*tools : src.tools, src.options, swapped, err)) continue;

    // Markers back to their literals, each one's bytes noted to be read as text
    std::string restored;
    std::vector<text::Tokenizer::TextSpan> as_text;
    for (size_t i = 0; i < swapped.size();) {
      const auto [at, swap] = next_marker(swapped, i, swaps);
      if (!swap) {
        restored.append(swapped, i);
        break;
      }
      restored.append(swapped, i, at - i);
      as_text.push_back({.begin = restored.size(), .end = restored.size() + swap->literal.size()});
      restored += swap->literal;
      i = at + swap->marker.size();
    }
    if (!as_text.empty() && restored == rendered) return tok.encode(restored, as_text);
  }
  return std::nullopt;
}

}  // namespace xenithium::server
