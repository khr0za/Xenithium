// Changed by khr0za.
// Xenithium · the qwen3 reasoning + qwen3_xml tool-call output parser (qwen38, qwen35, llama).
#include "chat_internal.hpp"

namespace xenithium::text::chat::detail {

namespace {

// The marks that are tokens, and the special tokens that kLiterals drops: their letters in ordinary text are text.
constexpr Literal kMarkLiterals[] = {
    {"<think>", kThinkStart},       {"</think>", kThinkEnd},     {"<tool_call>", kToolStart},     {"</tool_call>", kToolEnd},
    {"<|im_end|>", kSpecial},       {"<|endoftext|>", kSpecial}, {"<|audio_start|>", kSpecial},   {"<|audio_end|>", kSpecial},
    {"<|audio_pad|>", kSpecial},    {"<|image_pad|>", kSpecial}, {"<|video_pad|>", kSpecial},     {"<|vision_start|>", kSpecial},
    {"<|vision_end|>", kSpecial},
};

// The non-streaming result, produced incrementally. Two passes:
// pass 1 (reasoning parser) splits reasoning from content; pass 2 (tool parser) runs the qwen3
// tool-call state machine over that content. Content before the first call is released as soon
// as it cannot change; see text for the one place a stream differs from the non-streaming result.
class Qwen3Parser final : public text::OutputParser {
 public:
  Qwen3Parser(bool thinking, bool tools, const Value *schemas, const Qwen3ParserOptions &o)
      : thinking_(thinking), tools_(tools), raw_(o.raw_content), qwen4_(o.args == ToolArgs::qwen4_detector), schemas_(schemas), s1_(thinking ? kReasoning : kAfter) {
    // The request's tool names: a call that lost its `<function` prefix is recognised only by one of them.
    if (tools_ && !raw_ && schemas_ && schemas_->is_array())
      for (const auto &t : schemas_->arr) {
        const Value *fn = t.get_object("function");
        const std::string *n = fn ? fn->get_string("name") : nullptr;
        if (n && !n->empty()) names_.push_back(*n);
      }
  }

  // By tokens: text with a mark's letters goes on with its '<' masked, so nothing below takes it for the mark; the results
  // are unmasked. A <tool_call> in an argument's text still opens a quoted call there (quote).
  bool by_tokens(std::span<const std::string> tokens) override {
    return by_tokens_ = has_all(tokens, {"<think>", "</think>", "<tool_call>", "</tool_call>"});
  }
  void mark(std::string_view literal, std::vector<text::Delta> &out) override {
    end_text(out);
    read(literal);
  }
  void feed(std::string_view text, std::vector<text::Delta> &out) override {
    out_ = &out;
    if (!by_tokens_) return read(text);
    text_.feed(text, [&](Lit k, std::string_view t) { read_text(k, t); });
  }

  void cut() override { cut_ = true; }

  void finish(std::vector<text::Delta> &out) override {
    end_text(out);
    if (thinking_) lex1_.finish([&](Lit k, std::string_view t) { pass1(k, t); });
    if (probing_) end_probe();
    if (draft_state_ == kUndecided || (draft_state_ == kCall && cut_)) end_draft();  // cut: the reasoning was still going
    else if (draft_state_ == kCall) {  // no </think> came: the call was meant
      draft_state_ = kNoDraft;
      s1_ = kAfter;
      pass2_text(draft_);
    }
    lex2_.finish([&](Lit k, std::string_view t) { pass2(k, t); });
    if (cut_ && depth_ > 0) mask_quote();
    while (!cut_ && logging_) read_unquoted();
    flush_hold();
    if (s2_ != kContent) end_call();  // a call cut off by the end of generation still counts
    if (!tool_seen_) {
      emit_content(held_);
    } else if (!called_) {
      // Text after a call survives only if no call announced a name; whitespace-only content
      // next to a call is dropped.
      const std::string rest = held_ + (named_ ? std::string() : after_);
      if (emitted_ || !all_space(rest)) emit_content(rest);
    }  // else content.strip: what is still held is trailing whitespace
    held_.clear();
    after_.clear();
  }

  int tool_calls() const override { return calls_; }
  bool tool_markup() const override { return called_; }  // a complete call was parsed (returned or not)

 private:
  void read_text(Lit k, std::string_view t) { read(k == kText ? std::string(t) : std::string(kMasked).append(t.substr(1))); }
  void end_text(std::vector<text::Delta> &out) {
    out_ = &out;
    text_.finish([&](Lit k, std::string_view t) { read_text(k, t); });
  }
  void read(std::string_view text) {
    if (thinking_) lex1_.feed(text, [&](Lit k, std::string_view t) { pass1(k, t); });
    else pass2_text(text);  // thinking off: the reasoning pass returns the text untouched
  }

  enum S1 : uint8_t { kReasoning, kAfter };
  enum Draft : uint8_t { kNoDraft, kUndecided, kCall };  // a <tool_call> in the reasoning: none, what follows it not seen, a call
  enum S2 : uint8_t { kContent, kPreamble, kName, kArgs, kBetween };

  // Pass 1: reasoning runs to </think>, or to <tool_call> (an implicit end; the tag stays in
  // the content), or to `<function=NAME>` for one of the request's tools. With tools in the request a call opened in the
  // reasoning is held first (draft): a </think> after it says it was a mention or an example, and it stays reasoning.
  // <think> inside reasoning and every later
  // </think> are dropped, as are special tokens; other tool markup is plain text here.
  void pass1(Lit k, std::string_view t) {
    if (k == kSpecial) return;
    if (k == kToolStartText || k == kToolEndText) k = kText;
    if (s1_ == kReasoning) {
      if (draft_state_ != kNoDraft) return draft(k, t);
      if (k == kThinkStart) return;
      // A call can also arrive inside the thinking block, as `<function=NAME>` with no `</think>` and no
      // `<tool_call>`. When NAME is one of the request's tools that is an implicit end of reasoning too; the
      // prefix and name are held until the `>` shows which. With no tools, or another name, it stays reasoning text.
      if (probing_) {
        if (k == kText && probe_.size() < 128) return void(probe_ += t);
        if (k == kCloseAngle && known_name(std::string_view(probe_).substr(10))) {
          probing_ = false;
          draft_ = probe_ + std::string(t);
          draft_param_ = false;
          draft_state_ = kCall;
          return;
        }
        end_probe();
      }
      if (k == kFuncPrefix && !names_.empty()) return void(probing_ = true), void(probe_ = t);
      if (k == kToolStart && !names_.empty()) return begin_draft(t);
      if (k == kThinkEnd || k == kToolStart) {
        s1_ = kAfter;
        if (k == kToolStart) pass2_text(t);
        return;
      }
      reasoning_text(t);
      return;
    }
    if (k != kThinkEnd) pass2_text(t);
  }

  void reasoning_text(std::string_view t) {
    if (!out_->empty() && out_->back().kind == text::Delta::reasoning) out_->back().text += shown(t);
    else out_->push_back({text::Delta::reasoning, shown(t), 0});
  }
  void begin_draft(std::string_view t) {
    draft_ = t;
    draft_param_ = false;
    draft_state_ = kUndecided;
  }
  void end_draft() {  // not a call: the held text is reasoning
    draft_state_ = kNoDraft;
    reasoning_text(draft_);
    draft_.clear();
  }
  // Text after a <tool_call> in the reasoning. It is a call's when what follows opens one of the forms pass 2 reads
  // (`<function=`, the two with a lost prefix, JSON); any other text makes the tag a mention. A call's text is held to
  // the end of the generation, or to a </think> outside its parameters.
  void draft(Lit k, std::string_view t) {
    if (k == kThinkEnd) {
      if (draft_param_) return;  // an argument's text (dropped, as after the reasoning)
      end_draft();
      s1_ = kAfter;
      return;
    }
    if (draft_state_ == kUndecided && k == kToolStart) return end_draft(), begin_draft(t);
    draft_ += t;
    if (k == kParamStart) draft_param_ = true;
    else if (k == kParamEnd || k == kFuncEnd) draft_param_ = false;
    if (draft_state_ == kCall) return;
    constexpr std::string_view kTag = "<tool_call>", kBare = "function=";
    const std::string_view body = std::string_view(draft_).substr(skip_space(draft_, kTag.size()));
    if (body.empty() || (body.size() < kBare.size() && starts_with(kBare, body))) return;  // more text decides
    if (k == kFuncPrefix || body.front() == '{' || body.front() == '=' || starts_with(body, kBare)) draft_state_ = kCall;
    else end_draft();
  }
  void end_probe() {  // not a call to a request tool: the held text is reasoning
    probing_ = false;
    reasoning_text(probe_);
  }

  void pass2_text(std::string_view t) {
    lex2_.feed(t, [&](Lit k, std::string_view x) { pass2(k, x); });
  }

  // Pass 2: the qwen3 tool-call state machine. Text in the preamble (between
  // <tool_call> and <function=) and between </function> and </tool_call> is dropped, except
  // that a preamble closed by </tool_call> with no <function= is read as a Hermes-style JSON
  // call ({"name": ..., "arguments": ...}); inside the arguments everything but </function> is
  // argument text, and a </tool_call> outside any <parameter=> also closes the call (Qwen4: a </parameter> inside a line
  // is the value's text, as in qwen4_args). A value may quote a whole call: see quote.
  void pass2(Lit k, std::string_view t) {
    if (k == kSpecial) return;
    if ((k == kToolStartText || k == kToolEndText) && s2_ != kArgs) k = kText;
    switch (s2_) {
      case kContent:
        if (!names_.empty()) {  // a call missing its `<function` prefix: a line `=NAME>` then `<parameter=`
          if (k == kText) return scan_text(t);
          if (k == kCloseAngle && !gt_ && hold_.size() > 1 && known_name(std::string_view(hold_).substr(1))) {
            hold_ += t;
            gt_ = true;
            return;
          }
          if (k == kParamStart && gt_) {
            const std::string name = hold_.substr(1, hold_.find('>') - 1);
            hold_.clear();
            gt_ = line_start_ = false;
            begin_call(kArgs);
            name_ = name;
            args_ += t;
            return;
          }
          flush_hold();
          line_start_ = false;
        }
        if (k == kToolStart) return begin_call(kPreamble);
        if (k == kFuncPrefix) return begin_call(kName);  // <function= without <tool_call>
        if (k == kThinkEnd) return;
        return text(t);
      case kPreamble:
        if (k == kParamStart || k == kFuncEnd) {  // `<tool_call>` then `function=NAME>` (the `<` lost) or `=NAME>`
          std::string nm;
          if (preamble_name(nm)) {
            pre_.clear();
            name_ = nm;
            if (k == kFuncEnd) return end_call(), void(s2_ = kBetween);  // no parameters: an empty call
            s2_ = kArgs;
            in_param_ = true;
            args_ += t;
            return;
          }
        }
        if (k == kToolEnd) end_call(), s2_ = kContent, line_start_ = false;
        else if (k == kFuncPrefix) s2_ = kName, pre_.clear();
        else pre_ += t;
        return;
      case kName:
        if (k == kCloseAngle) s2_ = kArgs;
        else if (k == kFuncEnd) end_call(), s2_ = kBetween;
        else name_ += t;
        return;
      case kArgs:
        if (quote(k, t)) return;
        if (k == kFuncEnd) return end_call(), void(s2_ = kBetween);
        if (k == kToolEnd && !in_param_) return end_call(), void(s2_ = kContent), void(line_start_ = false);
        if (k == kParamStart) in_param_ = true;
        else if (k == kParamEnd && (!qwen4_ || args_.ends_with('\n'))) in_param_ = false;
        args_ += t;
        return;
      case kBetween:
        if (k == kToolEnd) s2_ = kContent;
        else if (k == kToolStart) begin_call(kPreamble);
        else if (k == kFuncPrefix) begin_call(kName);
        return;
    }
  }

  // A call quoted in an argument (a file about this format): from "<tool_call>" and "<function" to
  // "</function>" and "</tool_call>".
  // The format has no escape for its tags, so they are paired: inside a quote nothing ends the argument. The quote is
  // kept with its '<' masked, which the argument readers do not take for markup. A quote that is never closed takes the
  // call's own end for its close and leaves the call open: finish then reads the text again without quotes. True: `t` is
  // dealt with.
  bool quote(Lit k, std::string_view t) {
    if (logging_) log_.emplace_back(k, t);
    if (quotes_off_ || (depth_ == 0 && !in_param_)) return false;
    if (k == kToolStartText) k = kToolStart;
    if (k == kToolEndText) k = kToolEnd;
    bool opened = false;
    if (k == kToolStart) {
      watching_ = true;
      near_.clear();
      if (depth_ == 0) quote_at_ = args_.size();
    } else if (watching_) {
      constexpr std::string_view kFunction = "<function";
      near_ += t;
      const std::string_view body = std::string_view(near_).substr(skip_space(near_, 0));
      opened = starts_with(body, kFunction);
      watching_ = !opened && (body.empty() || starts_with(kFunction, body));
    }
    if (opened && depth_++ == 0 && !logging_) {
      logging_ = true;
      log_.assign(1, {k, std::string(t)});
      before_quote_ = args_;
    }
    if (depth_ == 0) return false;
    args_ += t;
    if (k == kToolEnd && function_ended_ && --depth_ == 0) mask_quote();
    function_ended_ = k == kFuncEnd || (function_ended_ && k == kText && all_space(t));
    return true;
  }
  void mask_quote() {
    std::string q;
    for (const char c : std::string_view(args_).substr(quote_at_)) c == '<' ? q += kMasked : q += c;
    args_.replace(quote_at_, npos, q);
    masked_ = true;
  }
  static void unmask(std::string &s) {
    for (size_t i = s.find(kMasked); i != npos; i = s.find(kMasked, i + 1)) s.replace(i, kMasked.size(), "<");
  }
  std::string shown(std::string_view t) const {
    std::string s(t);
    if (by_tokens_) unmask(s);
    return s;
  }
  static void unmask(Value &v) {
    unmask(v.str);
    for (auto &x : v.arr) unmask(x);
    for (auto &kv : v.obj) unmask(kv.second);
  }
  void read_unquoted() {
    std::vector<std::pair<Lit, std::string>> log;
    log.swap(log_);
    args_.swap(before_quote_);
    reset_quotes();
    in_param_ = quotes_off_ = true;
    for (const auto &[k, t] : log) pass2(k, t);
  }
  void reset_quotes() {
    log_.clear();
    logging_ = quotes_off_ = watching_ = masked_ = function_ended_ = false;
    depth_ = 0;
  }

  void begin_call(S2 next) {
    reset_quotes();
    tool_seen_ = open_ = true;
    in_param_ = false;
    name_.clear();
    args_.clear();
    pre_.clear();
    s2_ = next;
  }

  // ---- a call missing its `<function` prefix: `=NAME>` alone on a line (NAME a request tool),
  // then only whitespace before `<parameter=`. The line is held while it can still become one;
  // anything else releases it as content unchanged. Char by char, so every split agrees.
  bool known_name(std::string_view n) const {
    for (const auto &x : names_)
      if (x == n) return true;
    return false;
  }
  // The preamble of a <tool_call> whose `<function=` lost its `<` (or all of `<function`): `function=NAME>` or
  // `=NAME>` alone, then <parameter= or </function>. NAME must be one of the request's tools when it lists any.
  bool preamble_name(std::string &out) const {
    std::string_view s = py_strip(pre_);
    if (s.substr(0, 8) == "function") s.remove_prefix(8);
    if (s.size() < 3 || s.front() != '=' || s.back() != '>') return false;
    s = s.substr(1, s.size() - 2);
    for (const char c : s)
      if (!((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_' || c == '-' || c == '.'))
        return false;
    if (!names_.empty() && !known_name(s)) return false;
    out.assign(s.data(), s.size());
    return true;
  }
  bool name_prefix(std::string_view n) const {
    for (const auto &x : names_)
      if (starts_with(x, n)) return true;
    return false;
  }
  void flush_hold() {
    gt_ = false;
    if (hold_.empty()) return;
    std::string h;
    h.swap(hold_);
    text(h);
  }
  void scan_text(std::string_view t) {
    size_t i = 0;
    while (i < t.size()) {
      const char c = t[i];
      if (gt_) {  // after `=NAME>`: whitespace waits for `<parameter=`
        if (c == ' ' || c == '\t' || c == '\n' || c == '\r') {
          hold_ += c;
          ++i;
          continue;
        }
        flush_hold();
      } else if (!hold_.empty() || line_start_) {
        if (hold_.empty() ? c == '=' : name_prefix(hold_.substr(1) + c)) {
          hold_ += c;
          line_start_ = false;
          ++i;
          continue;
        }
        flush_hold();
      }
      const size_t nl = t.find('\n', i);
      const size_t end = nl == npos ? t.size() : nl + 1;
      text(t.substr(i, end - i));
      line_start_ = nl != npos;
      i = end;
    }
  }

  // A call is complete: it is a tool call when its name is non-empty after strip; it is emitted
  // whole, since nothing about it changes later.
  void end_call() {
    logging_ = false;
    if (!open_) return;
    if (raw_) {  // tool_choice "none": the call's markup is dropped, nothing is returned
      open_ = false;
      return;
    }
    open_ = false;
    if (name_.empty() && args_.empty()) return json_call();
    // With no name after <function=, one is taken from a `"name": "..."` in the body
    // (its arguments still come from <parameter=> tags only).
    std::string raw_name = name_;
    if (raw_name.empty()) find_json_name(args_, raw_name);
    if (raw_name.empty()) return;
    named_ = true;  // from here on, text after a call is never content
    const std::string name(py_strip(raw_name));
    if (name.empty()) return;
    Value args;
    if (qwen4_) {
      args = qwen4_args(args_, schemas_, name);
    } else {
      args = all_space(args_) ? Value::object() : convert_args(args_);
      fix_arg_types(args, schemas_, name);
    }
    if (masked_ || by_tokens_) unmask(args);
    std::string args_text = json::dump(args, json::Style::python);
    called_ = true;
    if (!tools_) return;  // a request without tools: the call is parsed (it shapes the content) but not returned
    out_->push_back({text::Delta::tool_start, name, calls_});
    out_->push_back({text::Delta::tool_args, std::move(args_text), calls_});
    ++calls_;
  }

  // A <tool_call> with no <function=: the Hermes JSON form `{"name": N, "arguments": A}` (A an
  // object or a JSON string of one; "parameters" is accepted for "arguments"). Anything else
  // (empty, not JSON, no string name) is dropped as before.
  void json_call() {
    const std::string_view body = py_strip(pre_);
    if (body.empty() || body.front() != '{') return;
    Value v;
    if (!py_json_loads(body, v) || !v.is_object()) return;
    const std::string *n = v.get_string("name");
    if (!n) return;
    const std::string name(py_strip(*n));
    if (name.empty()) return;
    named_ = true;
    Value args = Value::object();
    const Value *a = v.get("arguments");
    if (!a) a = v.get("parameters");
    if (a && a->is_object()) {
      args = *a;
    } else if (a && a->is_string()) {
      Value parsed;
      if (py_json_loads(py_strip(a->str), parsed) && parsed.is_object()) args = std::move(parsed);
    }
    fix_arg_types(args, schemas_, name);
    if (by_tokens_) unmask(args);
    std::string args_text = json::dump(args, json::Style::python);
    called_ = true;
    if (!tools_) return;
    out_->push_back({text::Delta::tool_start, name, calls_});
    out_->push_back({text::Delta::tool_args, std::move(args_text), calls_});
    ++calls_;
  }

  // Content text of pass 2. The content is stripped when a call follows, which an
  // append-only stream cannot know in advance: trailing whitespace is held until more text comes
  // (exact), and leading whitespace until the first real text, after which it is released (the
  // one deviation: with a later call a non-streaming result would have stripped it). Text after the first
  // call is held until the end and kept only if no call announced a name.
  void text(std::string_view t) {
    if (raw_) return emit_content(t);  // tool_choice "none": all text around calls is content, unstripped
    if (tool_seen_) {
      if (!named_) after_ += t;
      return;
    }
    held_ += t;
    const size_t end = last_nonspace_end(held_);
    if (end == 0) return;
    emit_content(std::string_view(held_).substr(0, end));
    held_.erase(0, end);
  }

  void emit_content(std::string_view t) {
    if (t.empty()) return;
    emitted_ = true;
    if (!out_->empty() && out_->back().kind == text::Delta::content) out_->back().text += shown(t);
    else out_->push_back({text::Delta::content, shown(t), 0});
  }

  const bool thinking_, tools_, raw_, qwen4_;
  const Value *schemas_;
  std::vector<text::Delta> *out_ = nullptr;
  Lexer lex1_, lex2_, text_{kMarkLiterals};
  bool by_tokens_ = false;
  S1 s1_;
  S2 s2_ = kContent;
  std::string name_, args_, pre_;  // the open call (pre_: its preamble, a JSON call's body)
  std::vector<std::string> names_;  // the request's tool names
  std::string hold_;  // content held while it may be a prefix-less call's `=NAME>` line
  bool gt_ = false, line_start_ = true, in_param_ = false, probing_ = false;  // probing_: pass 1 holds `<function=NAME` in probe_
  bool open_ = false, tool_seen_ = false, named_ = false, called_ = false, emitted_ = false;
  std::vector<std::pair<Lit, std::string>> log_;  // logging_: what came since the argument's first quote opened
  std::string near_;  // watching_: the text since a <tool_call> in an argument
  std::string before_quote_;  // logging_: args_ then
  size_t quote_at_ = 0;  // in args_
  int depth_ = 0;  // quotes open
  bool logging_ = false, watching_ = false, masked_ = false, quotes_off_ = false, cut_ = false;
  bool function_ended_ = false;  // in a quote: only space since a </function>
  Draft draft_state_ = kNoDraft;
  bool draft_param_ = false;  // inside one of the held call's parameters
  std::string held_, after_, probe_, draft_;
  int calls_ = 0;
};

}  // namespace

std::unique_ptr<text::OutputParser> make_qwen3_parser(bool thinking, bool tools, const Value *schemas, const Qwen3ParserOptions &o) {
  return std::make_unique<Qwen3Parser>(thinking, tools, schemas, o);
}

}  // namespace xenithium:text:chat:detail
