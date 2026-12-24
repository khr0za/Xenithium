// Changed by khr0za.
// A model family's chat format: the template that turns OpenAI messages into prompt text,
// and the parser that turns generated text back into reasoning, content and tool calls.
// The server and the core are written only against this interface; each arch provides its
// implementation (src/arch/<id>/chat.cpp) and one line in text:open_chat_format.
#pragma once

#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "xenithium/util/json.hpp"

namespace xenithium::text {

// A template variable as Jinja sees it: absent / undefined, the literal true, the literal
// false, or something else (a string, a number: defined, but neither `is true` nor `is false`).
enum class Flag : uint8_t { unset, yes, no, other };
Flag flag_of(const json::Value *v);  // nullptr and JSON null -> unset

struct ChatOptions {
  bool add_generation_prompt = true;
  Flag enable_thinking = Flag::unset;
  Flag preserve_thinking = Flag::unset;
  const json::Value *reasoning_effort = nullptr;  // as passed (string expected); nullptr = unset
  // The request's chat_template_kwargs object as sent (nullptr = none): a Jinja-rendered format passes every member to
  // the template, then the fields above over it.
  const json::Value *kwargs = nullptr;
  // The server has image input: image_url content parts render as the template's image placeholder (one per
  // image, in message order); false = they are refused (400).
  bool images = false;
};

// A piece of a rendered prompt. special: template scaffolding, tokenized with special / added-token matching
// (Tokenizer:encode); false: message data, tokenized as plain text (Tokenizer:encode_data), so text a client sends
// can never become a control token. Each segment is tokenized on its own: the prompt's ids are the segments' ids
// concatenated (a BPE merge never crosses a boundary).
struct PromptSegment {
  std::string text;
  bool special = true;
};

class Tokenizer;  // xenithium/text/tokenizer.hpp

// A rendered prompt's ids: each segment tokenized on its own (special: Tokenizer::encode, else encode_data), the ids
// concatenated. The server, the bake's calibration and the chat test read render_segments through it.
std::vector<int32_t> encode_segments(const Tokenizer &tok, std::span<const PromptSegment> segments);
// One segment's ids by the same rule, for a reader that also keeps each segment's text.
std::vector<int32_t> encode_segment(const Tokenizer &tok, const PromptSegment &segment);

// One piece of parsed output, in order.
// reasoning / content: text to append to that field.
// tool_start: a new tool call; text = the function name, index = 0, 1... per request.
// tool_args: that call's complete arguments (a JSON object text), once per call.
struct Delta {
  enum Kind : uint8_t { reasoning, content, tool_start, tool_args } kind = content;
  std::string text;
  int index = 0;
};

// Streaming output parser: fed the detokenized text as it is generated.
class OutputParser {
 public:
  virtual ~OutputParser() = default;
  virtual void feed(std::string_view text, std::vector<Delta> &out) = 0;
  virtual void finish(std::vector<Delta> &out) = 0;  // end of generation: release everything held back
  virtual void cut() {}  // before finish: the reply stopped at its token limit, not at an end the model chose
  virtual int tool_calls() const = 0;  // tool calls emitted so far
  // Tool-call markup was seen (a call, possibly dropped: no tools, a malformed call); a
  // non-streaming result strips the content then (finish_content).
  virtual bool tool_markup() const { return tool_calls() > 0; }
  // Marks by token. tokens: the markup that is one token each in this vocabulary. A parser that returns true gets each of those
  // tokens in mark(), and feed() reads text only: the same letters in ordinary tokens (a file about this format) are then text,
  // they end no call and are not dropped. false: the markup comes as text in feed(), as before.
  virtual bool by_tokens(std::span<const std::string> tokens) { (void)tokens; return false; }
  virtual void mark(std::string_view literal, std::vector<Delta> &out) { feed(literal, out); }
};

class ChatFormat {
 public:
  virtual ~ChatFormat() = default;
  // messages: the request's `messages` array; tools: its `tools` array or nullptr. Applies the
  // request normalisation, then renders the template. false + err (the
  // message a 400 carries) when the template or the normalisation rejects the request.
  virtual bool render(const json::Value &messages, const json::Value *tools, const ChatOptions &opt,
                      std::string &out, std::string &err) const = 0;
  // The same prompt as segments (their texts concatenated = render's text). The default is one scaffolding segment:
  // the whole text tokenized with special-token matching, as the conventional chat templates are. A format whose
  // reference tokenizes message data apart (Qwen4) overrides it; prompts must then be tokenized by segment.
  virtual bool render_segments(const json::Value &messages, const json::Value *tools, const ChatOptions &opt,
                               std::vector<PromptSegment> &out, std::string &err) const {
    std::string text;
    if (!render(messages, tools, opt, text, err)) return false;
    out.clear();
    out.push_back({std::move(text), true});
    return true;
  }
  // Does the generated text start inside the reasoning block for this request? (the parser's
  // view of chat_template_kwargs.enable_thinking: Python truthiness, default true)
  virtual bool thinking(const json::Value *enable_thinking) const = 0;
  // Same, also given the request's reasoning_effort (ChatOptions:reasoning_effort): a format where an effort turns
  // thinking off (Qwen4: "off" pre-fills an empty <think></think>) overrides it.
  virtual bool thinking_with_effort(const json::Value *enable_thinking, const json::Value *reasoning_effort) const {
    (void)reasoning_effort;
    return thinking(enable_thinking);
  }
  // Does reasoning_effort "off" mean thinking off for this format (Qwen4's effort levels)? Then a top-level "off" also
  // sets enable_thinking false, as "none" does for every format.
  virtual bool effort_off_disables_thinking() const { return false; }
  // Are the prompts segments with message data tokenized apart (render_segments overridden)? A flat Jinja string cannot
  // express that, so open_chat_format's "auto" keeps this built-in renderer for such a format.
  virtual bool segmented() const { return false; }
  // A tool message's text parts reach a Jinja template joined with "\n" into one part (the usual rule for chat templates);
  // false keeps them apart (Qwen4's template concatenates them, as its encoder does).
  virtual bool join_tool_parts() const { return true; }
  // The request's thinking state: the one call the server makes. A template that also reads other chat_template_kwargs
  // (kwargs: the request's object, or null) overrides it; the default is thinking_with_effort.
  virtual bool thinking_of(const json::Value *enable_thinking, const json::Value *kwargs, const json::Value *reasoning_effort) const {
    (void)kwargs;
    return thinking_with_effort(enable_thinking, reasoning_effort);
  }
  // Does the model write the opening token of its reasoning itself (thinking_of is false: the prompt does not open it)? Then a
  // constrained answer may begin with the reasoning.
  virtual bool opens_thinking() const { return false; }
  virtual std::unique_ptr<OutputParser> parser(bool thinking, bool tools) const = 0;
  // Same, given the request's `tools` array (nullptr = the request has none). Prefer this one:
  // each parsed argument is coerced to the type its parameter schema declares
  // ("5" -> 5 for an integer), which needs the schemas, not just whether tools exist.
  virtual std::unique_ptr<OutputParser> parser(bool thinking, const json::Value *tools) const {
    return parser(thinking, tools != nullptr);
  }
  // tool_choice "none" with tools: the tools are still rendered; calls in the output are
  // dropped (never returned) and the text around them is content, not stripped.
  virtual std::unique_ptr<OutputParser> parser_no_tool_calls(bool thinking) const { return parser(thinking, false); }
  // A whole (non-streamed) answer's content once the parser finished (tool_markup: the parser's
  // tool_markup): the adjustment a stream cannot know in advance.
  // qwen38: content before tool-call markup loses its leading whitespace.
  virtual void finish_content(std::string &content, bool tool_markup) const { (void)content, (void)tool_markup; }
  // tool_choice "none": true = the prompt is rendered without the tools (Flint), false = rendered with them (the
  // parser still drops calls).
  virtual bool exclude_tools_on_none() const { return false; }
};

// The order in which a prompt with images shows `messages`: each run of tool results in the order of the calls before it
// (a run with a result of no such call keeps its order). A client can send the results of two calls in the order in which
// they ended; the server then puts each image into its own result.
std::vector<size_t> prompt_order(const json::Value &messages);

// The chat format of a key (model:Arch:chat_format: the arch id, or a checkpoint family's such as qwen4); nullptr when
// there is none. Its renderer is the built-in one (the checkpoint's template rendered by hand).
std::unique_ptr<ChatFormat> open_chat_format(std::string_view format_id);

// The same with the renderer chosen by `source`:
// "auto" the checkpoint's own chat template (chat_template.jinja / tokenizer_config.json) through the Jinja
// interpreter (text/jinja.hpp); the built-in renderer when it has none or it does not parse, and always for a
// segmented format (ChatFormat::segmented, Qwen4: its prompts are segments, which a Jinja string cannot express);
// "builtin" the built-in renderer;
// "jinja" the checkpoint's template, nullptr when it has none or it does not parse;
// a path that template file through the interpreter (nullptr when it does not parse).
// The output parser, the request normalisation and the arch's options stay the built-in format's. note (optional):
// which renderer was chosen and why.
std::unique_ptr<ChatFormat> open_chat_format(std::string_view format_id, const std::string &model_dir, std::string_view source = "auto",
                                             std::string *note = nullptr);

}  // namespace xenithium:text
