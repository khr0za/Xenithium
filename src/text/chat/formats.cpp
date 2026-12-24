// Changed by khr0za.
// Xenithium · the built-in chat formats behind text:ChatFormat (xenithium/text/chat_formats.hpp):
// render: the request normalisation (request.cpp) followed by the arch's chat template rendered by hand
// (template_*.cpp), or the checkpoint's own template through the Jinja interpreter (JinjaChat).
// parser: the reasoning + tool-call parsers of a non-streaming response (parser_*.cpp).
// tests/data/chat_golden*.json hold the cases of every rule; comments say why a rule exists, the goldens say that it
// holds.
#include "xenithium/text/chat_formats.hpp"

#include <algorithm>
#include <optional>
#include <utility>

#include "chat_internal.hpp"

namespace xenithium::text {

using chat::detail::Message;
using chat::detail::Type;
using chat::detail::Value;
using namespace chat::detail;

namespace {

class Glm47Chat final : public text::ChatFormat {
 public:
  bool render(const Value &messages, const Value *tools, const text::ChatOptions &opt, std::string &out, std::string &err) const override {
    std::vector<Message> msgs;
    if (!normalise_messages(messages, msgs, err, {.keep_developer = true, .images = opt.images})) return false;
    std::vector<Value> tl;
    const bool have_tools = tools && !tools->is_null();
    if (have_tools && !normalise_tools(*tools, tl, err)) return false;
    return render_template_flint(msgs, have_tools ? &tl : nullptr, opt, out, err);
  }
  // The parser's view: on unless chat_template_kwargs sets enable_thinking (a JSON null counts as unset).
  bool thinking(const Value *v) const override {
    if (!v || v->is_null()) return true;
    switch (v->type) {
      case Type::boolean: return v->b;
      case Type::number: return v->num != 0;
      case Type::string: return !v->str.empty();
      case Type::array: return !v->arr.empty();
      case Type::object: return !v->obj.empty();
      default: return true;
    }
  }
  std::unique_ptr<text::OutputParser> parser(bool thinking, bool tools) const override { return make_glm47_parser(thinking, tools, nullptr); }
  std::unique_ptr<text::OutputParser> parser_no_tool_calls(bool thinking) const override {
    return make_glm47_parser(thinking, false, nullptr, true);
  }
  std::unique_ptr<text::OutputParser> parser(bool thinking, const Value *tools) const override {
    const bool have = tools && !tools->is_null();
    return make_glm47_parser(thinking, have, have ? tools : nullptr);
  }
  bool exclude_tools_on_none() const override { return true; }
  void finish_content(std::string &content, bool tool_markup) const override {
    if (tool_markup) content.erase(0, skip_space(content, 0));
  }
};

class Qwen3Chat final : public text::ChatFormat {
 public:
  explicit Qwen3Chat(ChatTemplate t) : tpl_(t) {}
  bool render(const Value &messages, const Value *tools, const text::ChatOptions &opt, std::string &out,
              std::string &err) const override {
    std::vector<Message> msgs;
    if (!normalise_messages(messages, msgs, err, {.images = opt.images})) return false;
    std::vector<Value> tl;
    const bool have_tools = tools && !tools->is_null();
    if (have_tools && !normalise_tools(*tools, tl, err)) return false;
    if (tpl_ == ChatTemplate::nanbeige43) return render_template_nanbeige(msgs, have_tools ? &tl : nullptr, opt, out, err);
    return render_template_qwen38(msgs, have_tools ? &tl : nullptr, opt, out, err);
  }

  // chat_template_kwargs.get("enable_thinking", True) under Python truthiness: an explicit null
  // is off here although the template treats it as undefined (on).
  bool thinking(const Value *v) const override {
    if (!v) return true;
    switch (v->type) {
      case Type::null: return false;
      case Type::boolean: return v->b;
      case Type::number: return v->num != 0;
      case Type::string: return !v->str.empty();
      case Type::array: return !v->arr.empty();
      case Type::object: return !v->obj.empty();
    }
    return true;
  }

  std::unique_ptr<text::OutputParser> parser(bool thinking, bool tools) const override {
    return make_qwen3_parser(thinking, tools, nullptr);
  }

  void finish_content(std::string &content, bool tool_markup) const override {
    if (tool_markup) content.erase(0, skip_space(content, 0));
  }
  std::unique_ptr<text::OutputParser> parser_no_tool_calls(bool thinking) const override {
    return make_qwen3_parser(thinking, false, nullptr, {.raw_content = true});
  }

  std::unique_ptr<text::OutputParser> parser(bool thinking, const Value *tools) const override {
    const bool have = tools && !tools->is_null();
    return make_qwen3_parser(thinking, have, have ? tools : nullptr);
  }

 private:
  ChatTemplate tpl_;
};

// Qwen4 (encoding_qwen4.py): the prompt as segments, message data tokenized without special-token matching; thinking
// follows the (enable_thinking, reasoning_effort) table ("off" pre-fills an empty think block); the qwen3 reasoning parser
// with Qwen4Detector's argument reading.
class Qwen4Chat final : public text::ChatFormat {
  static constexpr Qwen3ParserOptions kQwen4Parser{.args = ToolArgs::qwen4_detector};

 public:
  bool segmented() const override { return true; }
  bool join_tool_parts() const override { return false; }
  bool render_segments(const Value &messages, const Value *tools, const text::ChatOptions &opt, std::vector<text::PromptSegment> &out,
                       std::string &err) const override {
    std::vector<Message> msgs;
    if (!normalise_messages(messages, msgs, err, {.keep_developer = true, .images = opt.images, .join_tool_parts = false})) return false;
    std::vector<Value> tl;
    const bool have_tools = tools && !tools->is_null();
    if (have_tools && !normalise_tools(*tools, tl, err)) return false;  // validation; the tools render as sent
    return render_template_qwen4(messages, msgs, have_tools ? tools : nullptr, opt, out, err);
  }
  bool render(const Value &messages, const Value *tools, const text::ChatOptions &opt, std::string &out, std::string &err) const override {
    std::vector<text::PromptSegment> segs;
    if (!render_segments(messages, tools, opt, segs, err)) return false;
    out.clear();
    for (const auto &s : segs) out += s.text;
    return true;
  }
  bool thinking(const Value *v) const override { return thinking_with_effort(v, nullptr); }
  bool effort_off_disables_thinking() const override { return true; }
  // The generation starts inside the reasoning unless the effective effort is "off" (an invalid pair never renders).
  bool thinking_with_effort(const Value *enable_thinking, const Value *reasoning_effort) const override {
    text::ChatOptions o;
    o.enable_thinking = text::flag_of(enable_thinking);
    o.reasoning_effort = reasoning_effort;
    std::string err;
    return qwen4_effort(o, err) != "off";
  }
  std::unique_ptr<text::OutputParser> parser(bool thinking, bool tools) const override {
    return make_qwen3_parser(thinking, tools, nullptr, kQwen4Parser);
  }
  std::unique_ptr<text::OutputParser> parser(bool thinking, const Value *tools) const override {
    const bool have = tools && !tools->is_null();
    return make_qwen3_parser(thinking, have, have ? tools : nullptr, kQwen4Parser);
  }
  std::unique_ptr<text::OutputParser> parser_no_tool_calls(bool thinking) const override {
    return make_qwen3_parser(thinking, false, nullptr, {.raw_content = true, .args = ToolArgs::qwen4_detector});
  }
  void finish_content(std::string &content, bool tool_markup) const override {
    if (tool_markup) content.erase(0, skip_space(content, 0));
  }
};

// Mistral Tekken v15 (NemoChonk): segmented prompt with [SYSTEM_PROMPT], [AVAILABLE_TOOLS], [MODEL_SETTINGS],
// [INST]/[/INST], [TOOL_CALLS]/[ARGS], [TOOL_RESULTS]/[/TOOL_RESULTS], and streaming [THINK]/[/THINK] +
// [TOOL_CALLS]name[ARGS]{...} (with optional [CALL_ID] or legacy JSON array) output parser.
class MistralV15OutputParser final : public text::OutputParser {
 public:
  MistralV15OutputParser(bool tools, const Value *schemas, bool suppress = false)
      : tools_(tools), suppress_(suppress), schemas_(schemas) {}

  void feed(std::string_view text, std::vector<text::Delta> &out) override {
    out_ = &out;
    if (by_tokens_) return on_text(text);
    buf_.append(text);
    drain(false);
  }
  bool by_tokens(std::span<const std::string> tokens) override {
    return by_tokens_ = has_all(tokens, {"[THINK]", "[/THINK]", "[TOOL_CALLS]", "[ARGS]"});
  }
  void mark(std::string_view literal, std::vector<text::Delta> &out) override {
    out_ = &out;
    for (const auto &sp : kTags)
      if (literal == sp.lit) return on_tag(sp.tag);
  }
  void finish(std::vector<text::Delta> &out) override {
    out_ = &out;
    drain(true);
    if (in_call()) flush_call();
    if (suppress_) {
      emit_content(held_);
    } else if (calls_ == 0 && !called_) {
      if (!(tool_seen_ && !emitted_ && all_space(held_))) emit_content(held_);
    }
    held_.clear();
  }
  int tool_calls() const override { return calls_; }
  bool tool_markup() const override { return called_; }

 private:
  enum class State : uint8_t { content, think, call_name, call_id, call_args };
  enum class Tag : uint8_t { none, think_open, think_close, tool_calls, args, call_id };
  struct TagSpec {
    std::string_view lit;
    Tag tag;
  };
  static constexpr TagSpec kTags[] = {
      {"[THINK]", Tag::think_open},       {"[/THINK]", Tag::think_close},
      {"[TOOL_CALLS]", Tag::tool_calls},  {"[ARGS]", Tag::args},
      {"[CALL_ID]", Tag::call_id},
  };

  bool in_call() const { return st_ == State::call_name || st_ == State::call_id || st_ == State::call_args; }

  void emit_reasoning(std::string_view sv) {
    if (sv.empty()) return;
    if (!out_->empty() && out_->back().kind == text::Delta::reasoning) out_->back().text.append(sv);
    else out_->push_back({text::Delta::reasoning, std::string(sv), 0});
  }

  void emit_content(std::string_view sv) {
    if (sv.empty()) return;
    emitted_ = true;
    if (!out_->empty() && out_->back().kind == text::Delta::content) out_->back().text.append(sv);
    else out_->push_back({text::Delta::content, std::string(sv), 0});
  }

  void push_content(std::string_view sv) {
    if (sv.empty()) return;
    if (suppress_) {
      held_.append(sv);
      return;
    }
    held_.append(sv);
    const size_t end = last_nonspace_end(held_);
    if (end == 0) return;
    emit_content(std::string_view(held_).substr(0, end));
    held_.erase(0, end);
  }

  bool tool_known(const std::string &name) const {
    if (!schemas_ || !schemas_->is_array()) return true;
    for (const auto &t : schemas_->arr) {
      const Value *f = t.get_object("function");
      const std::string *n = f ? f->get_string("name") : t.get_string("name");
      if (n && *n == name) return true;
    }
    return false;
  }

  void emit_one_call(const std::string &name, Value args) {
    if (suppress_ || name.empty()) return;
    if (tools_ && !tool_known(name)) return;
    if (!args.is_object()) args = Value::object();
    fix_arg_types(args, schemas_, name);
    called_ = true;
    if (!tools_) return;
    out_->push_back({text::Delta::tool_start, name, calls_});
    out_->push_back({text::Delta::tool_args, json::dump(args, json::Style::python), calls_});
    ++calls_;
  }

  void flush_call() {
    st_ = State::content;
    const std::string name(py_strip(name_));
    const std::string raw_args(py_strip(args_));
    name_.clear();
    args_.clear();
    if (suppress_) return;
    if (name.empty() && raw_args.empty()) return;

    // Legacy Mistral JSON format: [TOOL_CALLS][{"name": "...", "arguments": {...}}]
    if (raw_args.empty() && !name.empty() && (name.front() == '[' || name.front() == '{')) {
      Value body;
      if (py_json_loads(name, body)) {
        auto handle_obj = [&](const Value &obj) {
          if (!obj.is_object()) return;
          const Value *nm = obj.get("name");
          if (!nm || !nm->is_string() || nm->str.empty()) return;
          Value a = Value::object();
          const Value *av = obj.get("arguments");
          if (!av) av = obj.get("parameters");
          if (av && av->is_object()) a = *av;
          else if (av && av->is_string()) {
            if (!py_json_loads(av->str, a) || !a.is_object()) a = Value::object();
          }
          emit_one_call(nm->str, std::move(a));
        };
        if (body.is_array()) {
          for (const auto &item : body.arr) handle_obj(item);
        } else {
          handle_obj(body);
        }
        return;
      }
    }

    if (name.empty()) return;
    Value args = Value::object();
    if (!raw_args.empty()) {
      if (!py_json_loads(raw_args, args) || !args.is_object()) {
        // Malformed / truncated JSON arguments: pass raw string through if tools enabled & known.
        if (tools_ && !tool_known(name)) return;
        called_ = true;
        if (!tools_) return;
        out_->push_back({text::Delta::tool_start, name, calls_});
        out_->push_back({text::Delta::tool_args, raw_args, calls_});
        ++calls_;
        return;
      }
    }
    emit_one_call(name, std::move(args));
  }

  void on_text(std::string_view sv) {
    if (sv.empty()) return;
    switch (st_) {
      case State::think: emit_reasoning(sv); break;
      case State::content: push_content(sv); break;
      case State::call_name: name_.append(sv); break;
      case State::call_id: break;
      case State::call_args: args_.append(sv); break;
    }
  }

  void on_tag(Tag tag) {
    switch (tag) {
      case Tag::think_open:
        if (in_call()) flush_call();
        st_ = State::think;
        break;
      case Tag::think_close:
        if (st_ == State::think) st_ = State::content;
        break;
      case Tag::tool_calls:
        if (in_call()) flush_call();
        tool_seen_ = true;
        st_ = State::call_name;
        name_.clear();
        args_.clear();
        break;
      case Tag::call_id:
        if (st_ == State::call_name) st_ = State::call_id;
        else if (st_ == State::call_args) args_.append("[CALL_ID]");
        else on_text("[CALL_ID]");
        break;
      case Tag::args:
        if (st_ == State::call_name || st_ == State::call_id) st_ = State::call_args;
        else if (st_ == State::call_args) args_.append("[ARGS]");
        else on_text("[ARGS]");
        break;
      case Tag::none: break;
    }
  }

  void drain(bool final) {
    const std::string_view b = buf_;
    size_t from = 0, i = 0;
    while (i < b.size()) {
      if (b[i] != '[') {
        ++i;
        continue;
      }
      const std::string_view rest = b.substr(i);
      Tag hit = Tag::none;
      size_t hit_len = 0;
      bool partial = false;
      for (const auto &sp : kTags) {
        if (starts_with(rest, sp.lit)) {
          hit = sp.tag;
          hit_len = sp.lit.size();
          break;
        }
        if (rest.size() < sp.lit.size() && starts_with(sp.lit, rest)) partial = true;
      }
      if (hit != Tag::none) {
        if (i > from) on_text(b.substr(from, i - from));
        on_tag(hit);
        i += hit_len;
        from = i;
      } else if (partial && !final) {
        break;
      } else {
        ++i;
      }
    }
    if (i > from) on_text(b.substr(from, i - from));
    buf_.erase(0, i);
  }

  const bool tools_, suppress_;
  bool by_tokens_ = false;
  const Value *schemas_;
  std::vector<text::Delta> *out_ = nullptr;
  std::string buf_, name_, args_, held_;
  State st_ = State::content;
  bool tool_seen_ = false, called_ = false, emitted_ = false;
  int calls_ = 0;
};

class MistralV15Chat final : public text::ChatFormat {
  // The tools as mistral-common writes them: name, description ("" when absent) and parameters ({} when absent) alone, with json.dumps' spaces.
  static bool tools_as_mistral(const Value &tools, std::string &out, std::string &err) {
    std::vector<Value> tl;
    if (!normalise_tools(tools, tl, err)) return false;
    Value list = Value::array();
    for (const Value &t : tl) {
      const Value &fn = *t.get("function"), &d = *fn.get("description"), &p = *fn.get("parameters");
      Value f = Value::object(), tool = Value::object();
      f.set("name", *fn.get("name"));
      f.set("description", d.is_null() ? Value::string("") : d);
      f.set("parameters", p.is_null() ? Value::object() : p);
      tool.set("type", Value::string("function"));
      tool.set("function", std::move(f));
      list.push(std::move(tool));
    }
    out = json::dump(list, json::Style::python);
    return true;
  }

  // The user's or the tool's content as mistral-common joins it: runs of text and, without a value, images. An empty line stands
  // between the texts of two messages, nothing between the texts of one.
  using Pieces = std::vector<std::optional<std::string>>;
  static void add_pieces(const Message &m, Pieces &out) {
    bool gap = !out.empty() && out.back();
    for (size_t k = 0; k < m.parts.size(); ++k) {
      if (k < m.image.size() && m.image[k]) out.emplace_back(std::nullopt);
      else if (m.parts[k].empty()) continue;
      else if (out.empty() || !out.back()) out.emplace_back(m.parts[k]);
      else (*out.back() += gap ? "\n\n" : "") += m.parts[k];
      gap = false;
    }
  }

 public:
  bool segmented() const override { return true; }
  bool render_segments(const Value &messages, const Value *tools, const text::ChatOptions &opt, std::vector<text::PromptSegment> &out,
                       std::string &err) const override {
    std::vector<Message> msgs;
    if (!normalise_messages(messages, msgs, err, {.keep_developer = false, .images = opt.images, .join_tool_parts = false})) return false;
    std::string tools_json;
    if (tools && tools->is_array() && !tools->arr.empty() && !tools_as_mistral(*tools, tools_json, err)) return false;
    out.clear();
    auto push_sp = [&](std::string s) { out.push_back({std::move(s), true}); };
    auto push_data = [&](std::string s) {
      if (!s.empty()) out.push_back({std::move(s), false});
    };
    push_sp("<s>");
    std::string effort = "high";
    if (opt.reasoning_effort && opt.reasoning_effort->is_string() && !opt.reasoning_effort->str.empty()) {
      const std::string e = ascii_lower(opt.reasoning_effort->str);
      if (e == "low" || e == "high" || e == "max") effort = e;
      else if (e == "medium") effort = "high";
    } else if (opt.enable_thinking == text::Flag::no) {
      effort = "low";
    }
    bool first_user = true;
    std::vector<std::string> call_ids;  // of the last assistant message
    auto push_pieces = [&](Pieces &ps) {
      for (auto &p : ps) p ? push_data(std::move(*p)) : push_sp("[IMG]");
    };
    for (size_t i = 0, end; i < msgs.size(); i = end) {
      const Message &m = msgs[i];
      end = i + 1;
      // As mistral-common: the messages in a row of a user, or of the assistant, are one message, with an empty line between their texts.
      if (m.role == "user" || m.role == "assistant")
        while (end < msgs.size() && msgs[end].role == m.role) ++end;
      std::string text;
      auto add_text = [&](const Message &x) {
        const std::string c = x.content();
        if (!c.empty()) (text += text.empty() ? "" : "\n\n") += c;
      };
      if (m.role == "system") {
        push_sp("[SYSTEM_PROMPT]");
        push_data(m.content());
        push_sp("[/SYSTEM_PROMPT]");
      } else if (m.role == "user") {
        if (first_user) {
          if (!tools_json.empty()) {
            push_sp("[AVAILABLE_TOOLS]");
            push_data(tools_json);
            push_sp("[/AVAILABLE_TOOLS]");
          }
          push_sp("[MODEL_SETTINGS]");
          push_data("{\"reasoning_effort\": \"" + effort + "\"}");
          push_sp("[/MODEL_SETTINGS]");
          first_user = false;
        }
        Pieces ps;
        for (size_t k = i; k < end; ++k) add_pieces(msgs[k], ps);
        if (ps.size() == 2 && !ps[1]) std::swap(ps[0], ps[1]);  // one text and then one image: the image goes first
        push_sp("[INST]");
        push_pieces(ps);
        push_sp("[/INST]");
      } else if (m.role == "assistant") {
        for (size_t k = i; k < end; ++k) {
          if (const Value *r = msgs[k].reasoning; r && r->is_string() && !r->str.empty()) {
            push_data(std::exchange(text, {}));
            push_sp("[THINK]");
            push_data(r->str);
            push_sp("[/THINK]");
          }
          add_text(msgs[k]);
        }
        push_data(std::move(text));
        call_ids.clear();
        for (size_t k = i; k < end; ++k)
          for (const auto &c : msgs[k].calls) {
            call_ids.push_back(c.id);
            push_sp("[TOOL_CALLS]");
            push_data(c.name);
            push_sp("[ARGS]");
            push_data(json::dump(c.args, json::Style::python));
          }
        push_sp("</s>");
      } else if (m.role == "tool") {  // the results in a row, in the order of the calls
        while (end < msgs.size() && msgs[end].role == "tool") ++end;
        auto at = [&](const Message &x) {
          return std::ranges::find_if(call_ids, [&](const std::string &id) { return x.tool_call_id && x.tool_call_id->is_string() && x.tool_call_id->str == id; });
        };
        const auto first = msgs.begin() + static_cast<std::ptrdiff_t>(i), last = msgs.begin() + static_cast<std::ptrdiff_t>(end);
        // Results with images stay in the request's order: the server gives its images to the placeholders in that order.
        if (std::none_of(first, last, [](const Message &x) { return !x.image.empty(); })) std::ranges::stable_sort(first, last, {}, at);
        for (size_t k = i; k < end; ++k) {
          Pieces ps;
          add_pieces(msgs[k], ps);
          push_sp("[TOOL_RESULTS]");
          push_pieces(ps);
          push_sp("[/TOOL_RESULTS]");
        }
      }
    }
    return true;
  }
  bool render(const Value &messages, const Value *tools, const text::ChatOptions &opt, std::string &out, std::string &err) const override {
    std::vector<text::PromptSegment> segs;
    if (!render_segments(messages, tools, opt, segs, err)) return false;
    out.clear();
    for (const auto &s : segs) out += s.text;
    return true;
  }
  bool thinking(const Value *) const override { return false; }  // model emits explicit [THINK] ... [/THINK]
  bool opens_thinking() const override { return true; }
  std::unique_ptr<text::OutputParser> parser(bool, bool tools) const override {
    return std::make_unique<MistralV15OutputParser>(tools, nullptr, false);
  }
  std::unique_ptr<text::OutputParser> parser(bool, const Value *tools) const override {
    return std::make_unique<MistralV15OutputParser>(tools != nullptr, tools, false);
  }
  std::unique_ptr<text::OutputParser> parser_no_tool_calls(bool) const override {
    return std::make_unique<MistralV15OutputParser>(false, nullptr, true);
  }
  void finish_content(std::string &content, bool tool_markup) const override {
    if (tool_markup) content.erase(0, skip_space(content, 0));
  }
};

// The checkpoint's template through the Jinja interpreter, over the normalised conversation.
class JinjaChat final : public text::ChatFormat {
 public:
  JinjaChat(std::unique_ptr<text::ChatFormat> base, std::shared_ptr<const text::jinja::Template> tpl, Value globals, bool keep_developer)
      : base_(std::move(base)), tpl_(std::move(tpl)), globals_(std::move(globals)), keep_developer_(keep_developer) {}

  bool render(const Value &messages, const Value *tools, const text::ChatOptions &opt, std::string &out, std::string &err) const override {
    std::vector<Message> msgs;
    if (!normalise_messages(messages, msgs, err, {.keep_developer = keep_developer_, .images = opt.images, .join_tool_parts = base_->join_tool_parts()}))
      return false;
    std::vector<Value> tl;
    const bool have_tools = tools && !tools->is_null();
    if (have_tools && !normalise_tools(*tools, tl, err)) return false;
    const bool parts = tpl_->iterates_content();
    Value conv = Value::array();
    for (const auto &m : msgs) {
      Value o = Value::object();
      o.set("role", Value::string(m.role));
      if (parts) {
        Value c = Value::array();
        for (size_t k = 0; k < m.parts.size(); ++k) {
          Value part = Value::object();
          if (k < m.image.size() && m.image[k]) {  // the template prints its own placeholder for an image / video item
            part.set("type", Value::string(m.image[k] == 2 ? "video" : "image"));
          } else {
            part.set("type", Value::string("text"));
            part.set("text", Value::string(m.parts[k]));
          }
          c.push(std::move(part));
        }
        o.set("content", std::move(c));
      } else {
        o.set("content", Value::string(m.joined("\n")));
      }
      if (m.reasoning) o.set("reasoning_content", *m.reasoning);
      if (!m.calls.empty()) {
        Value calls = Value::array();
        for (const auto &c : m.calls) {
          Value fn = Value::object();
          fn.set("name", Value::string(c.name));
          fn.set("arguments", c.args);
          Value call = Value::object();
          call.set("id", Value::string(c.id));
          call.set("type", Value::string("function"));
          call.set("function", std::move(fn));
          calls.push(std::move(call));
        }
        o.set("tool_calls", std::move(calls));
      }
      if (m.tool_call_id) o.set("tool_call_id", *m.tool_call_id);
      conv.push(std::move(o));
    }
    Value ctx = globals_;
    if (opt.kwargs && opt.kwargs->is_object())  // null kwargs are dropped (the template sees them undefined)
      for (const auto &kv : opt.kwargs->obj)
        if (!kv.second.is_null()) ctx.set(kv.first, kv.second);
    ctx.set("messages", std::move(conv));
    if (have_tools) {
      Value t = Value::array();
      for (auto &x : tl) t.push(std::move(x));
      ctx.set("tools", std::move(t));
    } else {
      ctx.set("tools", Value());
    }
    ctx.set("add_generation_prompt", Value::boolean(opt.add_generation_prompt));
    auto flag = [&](const char *k, text::Flag f) {
      if (f == text::Flag::yes || f == text::Flag::no) ctx.set(k, Value::boolean(f == text::Flag::yes));
      else if (f == text::Flag::unset) ctx.erase(k);
    };
    flag("enable_thinking", opt.enable_thinking);
    flag("preserve_thinking", opt.preserve_thinking);
    if (opt.reasoning_effort) ctx.set("reasoning_effort", *opt.reasoning_effort);
    return tpl_->render(ctx, out, err);
  }
  bool thinking(const Value *v) const override { return base_->thinking(v); }
  bool thinking_with_effort(const Value *v, const Value *effort) const override { return base_->thinking_with_effort(v, effort); }
  bool effort_off_disables_thinking() const override { return base_->effort_off_disables_thinking(); }
  bool thinking_of(const Value *v, const Value *kwargs, const Value *effort) const override { return base_->thinking_of(v, kwargs, effort); }
  bool opens_thinking() const override { return base_->opens_thinking(); }
  std::unique_ptr<text::OutputParser> parser(bool thinking, bool tools) const override { return base_->parser(thinking, tools); }
  std::unique_ptr<text::OutputParser> parser(bool thinking, const Value *tools) const override { return base_->parser(thinking, tools); }
  std::unique_ptr<text::OutputParser> parser_no_tool_calls(bool thinking) const override { return base_->parser_no_tool_calls(thinking); }
  void finish_content(std::string &content, bool tool_markup) const override { base_->finish_content(content, tool_markup); }
  bool exclude_tools_on_none() const override { return base_->exclude_tools_on_none(); }

 private:
  std::unique_ptr<text::ChatFormat> base_;
  std::shared_ptr<const text::jinja::Template> tpl_;
  Value globals_;
  bool keep_developer_;
};

}  // namespace

std::unique_ptr<ChatFormat> make_jinja_chat_format(std::unique_ptr<ChatFormat> base, std::shared_ptr<const jinja::Template> tpl, json::Value globals,
                                                   bool keep_developer) {
  return std::make_unique<JinjaChat>(std::move(base), std::move(tpl), std::move(globals), keep_developer);
}

std::unique_ptr<ChatFormat> make_chat_format(ChatTemplate t) {
  if (t == ChatTemplate::flint) return std::make_unique<Glm47Chat>();
  if (t == ChatTemplate::qwen4) return std::make_unique<Qwen4Chat>();
  if (t == ChatTemplate::mistral_v15) return std::make_unique<MistralV15Chat>();
  return std::make_unique<Qwen3Chat>(t);
}

}  // namespace xenithium:text
