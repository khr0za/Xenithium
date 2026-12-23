// Changed by khr0za.
// Xenithium · Muse-Glimmer-1.5's chat format (arch muse_glimmer): the format class and its output parser.
// The prompt comes from the checkpoint's own chat_template.jinja through the Jinja interpreter (text/jinja.hpp). That
// template breaks "<|" in message data ("< |"), so a flat string is safe and there is no built-in renderer.
// Output grammar: the generation prompt ends in <|start|>assistant, and each message names its recipient:
//    to=self<|message|>reasoning<|eom|>
//   <|start|>assistant to=commentary<|message|>text before a tool call<|eom|>
//   <|start|>assistant to=NAME<|message|><atem:function_calls>
//   <atem:invoke name="NAME">
//   <atem:parameter name="K">V</atem:parameter>
//   </atem:invoke>
//   </atem:function_calls><|eom|>
//   <|start|>assistant to=user<|message|>answer<|eot|>
// <|start|>, <|message|> and <|eom|> are special tokens: the detokenizer must keep them for this parser
// (Detokenizer::keep_special). <|eot|> (200008) and <|end_of_text|> (200001) stop the generation, <|eom|> does not.
#include "chat_internal.hpp"

namespace xenithium::text {

namespace {

using namespace chat::detail;

constexpr Literal kMuseLiterals[] = {
    {"<|start|>", kFuncPrefix},
    {"<|message|>", kCloseAngle},
    {"<|eom|>", kFuncEnd},
    {"<|eot|>", kFuncEnd},
};

constexpr std::string_view kInvokeOpen = "<atem:invoke name=\"", kInvokeClose = "</atem:invoke>";
constexpr std::string_view kMuseParamOpen = "<atem:parameter name=\"", kMuseParamClose = "</atem:parameter>";

// The template's esc_attr, undone.
std::string unescape_attr(std::string_view s) {
  constexpr std::pair<std::string_view, char> kEntities[] = {{"&quot;", '"'}, {"&#39;", '\''}, {"&lt;", '<'}, {"&gt;", '>'}, {"&amp;", '&'}};
  std::string out;
  for (size_t i = 0; i < s.size();) {
    size_t used = 0;
    for (const auto &[text, ch] : kEntities)
      if (starts_with(s.substr(i), text)) {
        out += ch;
        used = text.size();
        break;
      }
    if (!used) out += s[i], used = 1;
    i += used;
  }
  return out;
}

// to=self is reasoning, to=user and to=commentary are content, any other recipient is a tool call. Text is kept as
// generated. A second reasoning or content message in one turn is set apart from the first by a blank line. A call is a
// complete invoke whose name is one of the request's tools. Its values are raw text, typed by the tool's schema.
// Without tools (or tool_choice "none") a call's text is content.
class MuseParser final : public text::OutputParser {
 public:
  MuseParser(bool tools, const Value *schemas) : tools_(tools), schemas_(schemas), lex_(kMuseLiterals) {}

  bool by_tokens(std::span<const std::string> tokens) override { return by_tokens_ = has_all(tokens, {"<|start|>", "<|message|>", "<|eom|>"}); }
  void mark(std::string_view literal, std::vector<text::Delta> &out) override {
    out_ = &out;
    for (const Literal &l : kMuseLiterals)
      if (literal == l.text) return step(l.kind, literal);
  }
  void feed(std::string_view text, std::vector<text::Delta> &out) override {
    out_ = &out;
    if (by_tokens_) return step(kText, text);
    lex_.feed(text, [&](Lit k, std::string_view t) { step(k, t); });
  }

  void finish(std::vector<text::Delta> &out) override {
    out_ = &out;
    lex_.finish([&](Lit k, std::string_view t) { step(k, t); });
    if (state_ == State::header) emit(text::Delta::content, header_);  // no <|message|> came: nothing is lost
    end_message();
  }

  int tool_calls() const override { return calls_; }
  bool tool_markup() const override { return markup_; }

 private:
  enum class State : uint8_t { header, reasoning, content, call, between };

  void step(Lit k, std::string_view t) {
    if (k == kFuncPrefix) {
      end_message();
      state_ = State::header;
    } else if (k == kFuncEnd) {
      end_message();
    } else if (state_ == State::header) {
      if (k == kCloseAngle) begin_message();
      else header_ += t;
    } else if (state_ == State::call) {
      call_ += t;
    } else if (state_ != State::between) {
      emit(state_ == State::reasoning ? text::Delta::reasoning : text::Delta::content, t);
    }
  }

  void begin_message() {
    const size_t to = header_.find("to=");
    const std::string_view who = to == npos ? std::string_view("user") : py_strip(std::string_view(header_).substr(to + 3));
    if (who == "self") state_ = State::reasoning;
    else if (who == "user" || who == "commentary" || !tools_) state_ = State::content;
    else state_ = State::call, markup_ = true;
    header_.clear();
    apart_ = true;
  }

  void end_message() {
    if (state_ == State::call) end_call();
    call_.clear();
    header_.clear();
    state_ = State::between;
  }

  void emit(text::Delta::Kind kind, std::string_view t) {
    if (t.empty()) return;
    bool &seen = kind == text::Delta::reasoning ? reasoned_ : said_;
    std::string s = apart_ && seen ? "\n\n" : "";
    s += t;
    apart_ = false;
    seen = true;
    if (!out_->empty() && out_->back().kind == kind) out_->back().text += s;
    else out_->push_back({kind, std::move(s), 0});
  }

  void end_call() {
    const std::string_view s = call_;
    for (size_t p = s.find(kInvokeOpen); p != npos; p = s.find(kInvokeOpen, p)) {
      const size_t n0 = p + kInvokeOpen.size(), n1 = s.find("\">", n0), end = s.find(kInvokeClose, n0);
      if (n1 == npos || end == npos || n1 > end) return;
      p = end;
      const std::string name = unescape_attr(s.substr(n0, n1 - n0));
      if (!tool_known(name)) continue;
      const std::string_view body = s.substr(n1 + 2, end - n1 - 2);
      Value args = Value::object();
      for (size_t q = body.find(kMuseParamOpen); q != npos; q = body.find(kMuseParamOpen, q)) {
        const size_t k0 = q + kMuseParamOpen.size(), k1 = body.find("\">", k0);
        const size_t v1 = k1 == npos ? npos : body.find(kMuseParamClose, k1 + 2);
        if (v1 == npos) break;
        args.set(unescape_attr(body.substr(k0, k1 - k0)), Value::string(std::string(body.substr(k1 + 2, v1 - k1 - 2))));
        q = v1 + kMuseParamClose.size();
      }
      fix_arg_types(args, schemas_, name);
      out_->push_back({text::Delta::tool_start, name, calls_});
      out_->push_back({text::Delta::tool_args, json::dump(args, json::Style::python), calls_});
      ++calls_;
    }
  }

  bool tool_known(const std::string &name) const {
    if (!schemas_) return !name.empty();
    for (const auto &t : schemas_->arr) {
      const Value *f = t.get_object("function");
      const std::string *n = f ? f->get_string("name") : nullptr;
      if (n && *n == name) return true;
    }
    return false;
  }

  const bool tools_;
  bool by_tokens_ = false;
  const Value *schemas_;
  std::vector<text::Delta> *out_ = nullptr;
  Lexer lex_;
  State state_ = State::header;
  std::string header_, call_;
  bool apart_ = false, reasoned_ = false, said_ = false, markup_ = false;
  int calls_ = 0;
};

class MuseGlimmerChat final : public text::ChatFormat {
 public:
  bool render(const Value &, const Value *, const text::ChatOptions &, std::string &, std::string &err) const override {
    err = "muse_glimmer has no built-in renderer: the checkpoint's chat_template.jinja renders its prompts";
    return false;
  }
  // The template has no thinking switch (reasoning_effort sets the strength), and the reply marks its own reasoning.
  bool thinking(const Value *) const override { return true; }
  std::unique_ptr<text::OutputParser> parser(bool, bool tools) const override { return std::make_unique<MuseParser>(tools, nullptr); }
  std::unique_ptr<text::OutputParser> parser(bool, const Value *tools) const override {
    const bool have = tools && tools->is_array() && !tools->arr.empty();
    return std::make_unique<MuseParser>(have, have ? tools : nullptr);
  }
  std::unique_ptr<text::OutputParser> parser_no_tool_calls(bool) const override { return std::make_unique<MuseParser>(false, nullptr); }
};

}  // namespace

std::unique_ptr<ChatFormat> make_muse_glimmer_chat_format() { return std::make_unique<MuseGlimmerChat>(); }

}  // namespace xenithium::text
