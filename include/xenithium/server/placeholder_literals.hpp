// Changed by khr0za.
// Xenithium · a request whose text holds the letters of a special or added token. The tokenizer parses those anywhere in a
// rendered prompt, so a web page or a file with `<|im_start|>` or `<tool_call>` in a message could forge a turn or a call,
// and a quoted `<|image_pad|>` adds a placeholder that no image fills. Here such letters of the request are read as
// text: only the template writes tokens. A request without them is encoded exactly as before.
// A format rendered as segments (ChatFormat::render_segments with data segments, Qwen4) never comes here: the server
// tokenizes its message data without special tokens.
#pragma once

#include <cstdint>
#include <optional>
#include <span>
#include <string_view>
#include <vector>

#include "xenithium/text/chat.hpp"
#include "xenithium/text/tokenizer.hpp"
#include "xenithium/util/json.hpp"

namespace xenithium::server {

struct PromptSource {
  const text::ChatFormat &format;
  const json::Value &messages;
  const json::Value *tools = nullptr;
  const text::ChatOptions &options;
};

// The prompt's ids with the letters of `token_ids` (special / added tokens that `rendered` encodes to) as ordinary text where
// they came from the request (messages, tools), the template's own kept as tokens. Renders the request again with those letters
// swapped for markers absent from `rendered`. A template can read such letters itself (Qwen3.8: a user message that is a
// <tool_response> block): then only the tool results' are text. nullopt: the request holds none, or swapping them back
// does not give `rendered` byte for byte (a template that changes text around them, as Muse's, which breaks "<|" itself).
[[nodiscard]] std::optional<std::vector<int32_t>> encode_quoted_tokens_as_text(const PromptSource &src, std::string_view rendered,
                                                                               const text::Tokenizer &tok, std::span<const int32_t> token_ids);

}  // namespace xenithium::server
