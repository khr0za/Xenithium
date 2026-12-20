// Xenithium · GLM-5.3-Flash's chat format (arch glm53): its chat template rendered by hand (the checkpoint's
// tokenizer.chat_template, trim_blocks + lstrip_blocks) and the ChatFormat over it. tests/data/chat_golden_glm53.json
// holds llama.cpp's renders of it. The output grammar is GLM-4.7's (<think>...</think>, <tool_call>NAME<arg_key>K
// </arg_key><arg_value>V</arg_value></tool_call>), so the parser is the GLM-4.7 one (parser_glm47.cpp), with reasoning
// always on: the template opens <think> in every generation prompt and has no enable_thinking.
#include "chat_internal.hpp"

namespace xenithium::text::chat::detail {

namespace {

constexpr std::string_view kGlm53ToolsIntro =
    "<|system|>\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function "
    "signatures within <tools></tools> XML tags:\n<tools>\n";
constexpr std::string_view kGlm53ToolsOutro =
    "</tools>\n\nFor each function call, output the function name and arguments within the following XML format:\n"
    "<tool_call>{function-name}<arg_key>{arg-key-1}</arg_key><arg_value>{arg-value-1}</arg_value><arg_key>{arg-key-2}</arg_key>"
    "<arg_value>{arg-value-2}</arg_value>...</tool_call>";

// Jinja truthiness of a template variable (nullptr = undefined).
bool truthy(const Value *v) {
  if (!v) return false;
  switch (v->type) {
    case Type::null: return false;
    case Type::boolean: return v->b;
    case Type::number: return v->num != 0;
    case Type::string: return !v->str.empty();
    case Type::array: return !v->arr.empty();
    case Type::object: return !v->obj.empty();
  }
  return false;
}

// visible_text: the text parts with no separator, an image / video part as the template's placeholder.
std::string visible_text(const Message &m) {
  std::string s;
  for (size_t k = 0; k < m.parts.size(); ++k) {
    const uint8_t media = k < m.image.size() ? m.image[k] : 0;
    if (media == 1) s += "<|begin_of_image|><|image|><|end_of_image|>";
    else if (media == 2) s += "<|begin_of_video|><|video|><|end_of_video|>";
    else s += m.parts[k];
  }
  return s;
}

// id_of(tool message): its tool_call_id as Jinja prints it; empty when falsy.
std::string result_id(const Message &m) {
  if (!truthy(m.tool_call_id)) return {};
  if (m.tool_call_id->is_string()) return m.tool_call_id->str;
  std::string s;
  py_str(*m.tool_call_id, s, true);
  return s;
}

// The template's can_sort: the block [lo, hi] follows an assistant turn with calls, every result has an id that is
// unique in the block and names one of the calls, and the calls' ids are all set and unique.
bool can_sort(const std::vector<Message> &msgs, size_t lo, size_t hi) {
  if (lo == 0 || msgs[lo - 1].role != "assistant" || msgs[lo - 1].calls.empty()) return false;
  const auto &calls = msgs[lo - 1].calls;
  for (size_t k = lo; k <= hi; ++k) {
    const std::string id = result_id(msgs[k]);
    if (id.empty()) return false;
    int n = 0;
    for (size_t j = lo; j <= hi; ++j) n += result_id(msgs[j]) == id;
    if (n > 1) return false;
    bool found = false;
    for (const auto &c : calls) found |= c.id == id;
    if (!found) return false;
  }
  for (size_t i = 0; i < calls.size(); ++i) {
    if (calls[i].id.empty()) return false;
    for (size_t j = i + 1; j < calls.size(); ++j)
      if (calls[j].id == calls[i].id) return false;
  }
  return true;
}

}  // namespace

// [gMASK]<sop>, the reasoning-effort system line (low / high as asked, anything else Max), the tools block, then
// role markers with no end-of-turn token: <|system|> (a developer turn too: llama.cpp maps it to system), <|user|>,
// <|assistant|><think>R</think>content<tool_call>..., one <|observation|> per run of tool results (in the calls' order
// when their ids pair up one to one, else as sent), and <|assistant|><think> as the generation prompt. The template
// has no enable_thinking: thinking is always open. clear_thinking (a chat_template_kwargs member) empties the
// reasoning of the assistant turns up to the last user turn.
bool render_template_glm53(const std::vector<Message> &msgs, const std::vector<Value> *tools, const text::ChatOptions &opt, std::string &out,
                           std::string &err) {
  (void)err;
  out = "[gMASK]<sop><|system|>Reasoning Effort: ";
  const Value *e = opt.reasoning_effort;
  out += e && e->is_string() && e->str == "low" ? "Low" : e && e->is_string() && e->str == "high" ? "High" : "Max";
  if (tools && !tools->empty()) {
    out += kGlm53ToolsIntro;
    for (const auto &t : *tools) {
      const Value *fn = t.get("function");
      const Value &f = fn ? *fn : t;
      if (const Value *d = f.get("defer_loading"); d && truthy(d)) continue;
      out += '{';
      bool first = true;
      for (const auto &kv : f.obj) {  // tool_to_json: every key but defer_loading / strict, `"k": v | tojson`
        if (kv.first == "defer_loading" || kv.first == "strict") continue;
        out.append(first ? "\"" : ", \"").append(kv.first).append("\": ");
        json::write(kv.second, out, json::Style::python);
        first = false;
      }
      out += "}\n";
    }
    out += kGlm53ToolsOutro;
  }
  const bool clear = truthy(opt.kwargs && opt.kwargs->is_object() ? opt.kwargs->get("clear_thinking") : nullptr);
  long last_user = -1;
  for (size_t i = 0; i < msgs.size(); ++i)
    if (msgs[i].role == "user") last_user = static_cast<long>(i);
  for (size_t i = 0; i < msgs.size(); ++i) {
    const Message &m = msgs[i];
    if (m.role == "user") {
      out.append("<|user|>").append(visible_text(m));
    } else if (m.role == "system" || m.role == "developer") {
      out.append("<|system|>").append(visible_text(m));
    } else if (m.role == "assistant") {
      out += "<|assistant|>";
      std::string content = visible_text(m), reasoning;
      bool have = false;
      if (m.reasoning && m.reasoning->is_string()) {
        reasoning = m.reasoning->str, have = true;
      } else if (const size_t end = content.find("</think>"); end != std::string::npos) {
        // content.split('</think>')[0].split('<think>')[-1], and the text after the last </think>
        const std::string head = content.substr(0, end);
        const size_t open = head.rfind("<think>");
        reasoning = open == std::string::npos ? head : head.substr(open + 7);
        content.erase(0, content.rfind("</think>") + 8);
        have = true;
      }
      const bool keep = !clear || static_cast<long>(i) > last_user;
      out.append("<think>").append(keep && have ? reasoning : std::string()).append("</think>");
      out.append(py_strip(content));
      for (const ToolCall &c : m.calls) {
        out.append("<tool_call>").append(c.name);
        for (const auto &kv : c.args.obj) {
          out.append("<arg_key>").append(kv.first).append("</arg_key><arg_value>");
          if (kv.second.is_string()) out += kv.second.str;
          else json::write(kv.second, out, json::Style::python);
          out += "</arg_value>";
        }
        out += "</tool_call>";
      }
    } else if (m.role == "tool") {
      if (i > 0 && msgs[i - 1].role == "tool") continue;  // the run was rendered at its first message
      size_t hi = i;
      while (hi + 1 < msgs.size() && msgs[hi + 1].role == "tool") ++hi;
      out += "<|observation|>";
      auto response = [&](const Message &r) { out.append("<tool_response>").append(visible_text(r)).append("</tool_response>"); };
      if (can_sort(msgs, i, hi)) {
        for (const ToolCall &c : msgs[i - 1].calls)
          for (size_t k = i; k <= hi; ++k)
            if (result_id(msgs[k]) == c.id) response(msgs[k]);
      } else {
        for (size_t k = i; k <= hi; ++k) response(msgs[k]);
      }
    }
  }
  if (opt.add_generation_prompt) out += opt.enable_thinking == Flag::no ? "<|assistant|><think></think>" : "<|assistant|><think>";
  return true;
}

}  // namespace xenithium:text:chat:detail

namespace xenithium::text {

namespace {

using namespace chat::detail;

class Glm53Chat final : public text::ChatFormat {
 public:
  bool render(const Value &messages, const Value *tools, const text::ChatOptions &opt, std::string &out, std::string &err) const override {
    std::vector<Message> msgs;
    // developer turns are kept as they are and rendered as <|system|> in place (llama.cpp's mapping)
    if (!normalise_messages(messages, msgs, err, {.keep_developer = true, .images = opt.images})) return false;
    std::vector<Value> tl;
    const bool have_tools = tools && !tools->is_null();
    if (have_tools && !normalise_tools(*tools, tl, err)) return false;
    return render_template_glm53(msgs, have_tools ? &tl : nullptr, opt, out, err);
  }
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
  std::unique_ptr<text::OutputParser> parser_no_tool_calls(bool thinking) const override { return make_glm47_parser(thinking, false, nullptr, true); }
  std::unique_ptr<text::OutputParser> parser(bool thinking, const Value *tools) const override {
    const bool have = tools && !tools->is_null();
    return make_glm47_parser(thinking, have, have ? tools : nullptr);
  }
  void finish_content(std::string &content, bool tool_markup) const override {
    if (tool_markup) content.erase(0, skip_space(content, 0));
  }
};

}  // namespace

std::unique_ptr<ChatFormat> make_glm53_chat_format() { return std::make_unique<Glm53Chat>(); }

}  // namespace xenithium:text
