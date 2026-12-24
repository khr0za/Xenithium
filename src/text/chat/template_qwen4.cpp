// Changed by khr0za.
// Xenithium · Qwen4's chat encoder (the checkpoint's encoding_qwen4.py, Qwen4ChatEncoder.encode) rendered by hand:
// the prompt is a list of segments, protocol scaffolding (special tokens matched) and message data (plain text, so a
// "<think>" a user types is its BPE pieces, never the control token). Each segment is tokenized on its own, so the
// segment boundaries below are the reference's, one for one: merging two adjacent segments can change the ids.
// Golden: tests/data/chat_golden_qwen4.json (the reference's text and token ids).
#include <utility>
#include <cstdio>
#include <mutex>
#include <algorithm>

#include "chat_internal.hpp"

namespace xenithium::text::chat::detail {

namespace {

using text::Flag;
using text::PromptSegment;

constexpr std::string_view kEfforts[] = {"xhigh", "high", "low", "off"};

void sp(std::vector<PromptSegment> &out, std::string_view t) {  // scaffolding
  if (!t.empty()) out.push_back({std::string(t), true});
}
void dt(std::vector<PromptSegment> &out, std::string_view t) {  // data
  if (!t.empty()) out.push_back({std::string(t), false});
}

std::string repr(const Value *v) {  // Python repr of a JSON value as json.loads made it
  if (!v) return "None";
  std::string s;
  py_str(*v, s, false);
  return s;
}

// _as_text: a string as is, anything else json.dumps(ensure_ascii=False).
void as_text(const Value &v, std::string &out) {
  if (v.is_string()) out += v.str;
  else json::write(v, out, json::Style::python);
}

// _reasoning_to_text
std::string reasoning_text(const Value *r) {
  std::string out;
  if (!r || r->is_null()) return out;
  if (r->is_string()) return r->str;
  if (!r->is_array()) {
    as_text(*r, out);
    return out;
  }
  for (const auto &part : r->arr) {
    if (part.is_string()) {
      out += part.str;
      continue;
    }
    const Value *type = part.is_object() ? part.get("type") : nullptr;
    if (part.is_object() && (!type || type->is_null() || (type->is_string() && type->str == "text"))) {
      if (const Value *t = part.get("text")) as_text(*t, out);
    } else {
      as_text(part, out);
    }
  }
  return out;
}

std::string_view lstrip(std::string_view s) { return s.substr(skip_space(s, 0)); }
std::string_view rstrip(std::string_view s) { return s.substr(0, last_nonspace_end(s)); }

// _render_content over the normalised parts: text parts are data segments of their own, media placeholders scaffolding.
void content(const Message &m, std::vector<PromptSegment> &out) {
  for (size_t k = 0; k < m.parts.size(); ++k) {
    const uint8_t media = k < m.image.size() ? m.image[k] : 0;
    if (media) sp(out, media == 2 ? kVideoPart : kImagePart);
    else dt(out, m.parts[k]);
  }
}

// _normalize_arguments of a tool call's `arguments` (the JSON string the request carries): an object's items in
// order, or a list of objects' items. Unparseable or other arguments render no parameters (the request normalisation's
// leniency; the reference raises).
std::vector<std::pair<std::string, Value>> call_arguments(const Value *call) {
  std::vector<std::pair<std::string, Value>> pairs;
  const Value *fn = call ? call->get_object("function") : nullptr;
  const std::string *args = fn ? fn->get_string("arguments") : nullptr;
  if (!args || py_strip(*args).empty()) return pairs;
  Value v;
  if (!py_json_loads(*args, v)) return pairs;
  if (v.is_object()) {
    for (auto &kv : v.obj) pairs.emplace_back(kv.first, std::move(kv.second));
  } else if (v.is_array()) {
    for (auto &item : v.arr)
      if (item.is_object())
        for (auto &kv : item.obj) pairs.emplace_back(kv.first, std::move(kv.second));
  }
  return pairs;
}

// _tool_call_segments: the <tool_call> control tokens around one data segment (the function / parameter markup).
void tool_call(const ToolCall &c, const Value *raw, std::vector<PromptSegment> &out) {
  std::string body = "<function=" + c.name + ">\n";
  for (const auto &[k, v] : call_arguments(raw)) {
    body.append("<parameter=").append(k).append(">\n");
    as_text(v, body);
    body += "\n</parameter>\n";
  }
  body += "</function>\n";
  out.push_back({"<tool_call>\n", true});
  out.push_back({std::move(body), false});
  out.push_back({"</tool_call>", true});
}

// _normalize_tools + _render_tools_block
bool tools_block(const Value &tools, std::vector<PromptSegment> &out, std::string &err) {
  sp(out,
     "# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
     "You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n");
  for (const auto &t : tools.arr) {
    if (!t.is_object()) return fail(err, "unsupported tool spec: " + repr(&t));
    std::string s;
    const std::string *type = t.get_string("type");
    const Value *fn = t.get("function");
    if (type && *type == "function" && fn) {
      json::write(t, s, json::Style::python);  // as sent
    } else {  // {"function": ...} without the type, or a bare function schema: wrapped
      Value w = Value::object();
      w.set("type", Value::string("function"));
      w.set("function", fn ? *fn : t);
      json::write(w, s, json::Style::python);
    }
    dt(out, s);
    sp(out, "\n");
  }
  sp(out, "</tools>\n\nIf you choose to call a function, use exactly this format:\n");
  sp(out, "<tool_call>\n");
  dt(out, "<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n");
  sp(out, "</tool_call>");
  return true;
}

}  // namespace

std::string qwen4_effort(const text::ChatOptions &opt, std::string &err) {
  const Value *kw = opt.kwargs && opt.kwargs->is_object() ? opt.kwargs : nullptr;
  int et = -1;  // None
  if (opt.enable_thinking == Flag::yes) et = 1;
  else if (opt.enable_thinking == Flag::no) et = 0;
  else if (opt.enable_thinking == Flag::other) {
    err = "unsupported enable_thinking value: " + repr(kw ? kw->get("enable_thinking") : nullptr) + ", expected True, False, or None";
    return {};
  }
  const Value *e = opt.reasoning_effort && !opt.reasoning_effort->is_null() ? opt.reasoning_effort : nullptr;
  std::string effort;
  if (e) {
    for (std::string_view x : kEfforts)
      if (e->is_string() && e->str == x) effort = x;
    // OpenAI's values the reference encoder rejects, as Qwen4's levels: medium = the default (high), minimal = low,
    // none = off (OpenAI-style clients send medium)
    static constexpr std::pair<std::string_view, std::string_view> kAliases[] = {{"medium", "high"}, {"minimal", "low"}, {"none", "off"}};
    if (effort.empty() && e->is_string())
      for (const auto &[from, to] : kAliases)
        if (e->str == from) {
          effort = to;
          static std::once_flag logged;
          std::call_once(logged, [&] {
            std::fprintf(stderr, "qwen4 chat: reasoning_effort '%s' taken as '%s' (and medium / minimal / none as high / low / off from now on)\n",
                         std::string(from).c_str(), std::string(to).c_str());
          });
        }
    if (effort.empty()) {
      err = "unsupported reasoning_effort value: " + repr(e) + ", expected one of ('xhigh', 'high', 'low', 'off') or 'medium', 'minimal', 'none'";
      return {};
    }
  }
  // THINKING_MAPPING
  if (et < 0) return e ? effort : "high";
  if (et == 1 && effort != "off") return e ? effort : "high";
  if (et == 0 && (!e || effort == "off")) return "off";
  err = std::string("conflict thinking settings: enable_thinking=") + (et ? "True" : "False") +
        " reasoning_effort=" + (e ? "'" + effort + "'" : std::string("None")) + " ";
  return {};
}

bool render_template_qwen4(const Value &messages, const std::vector<Message> &msgs, const Value *tools, const text::ChatOptions &opt,
                           std::vector<PromptSegment> &out, std::string &err) {
  out.clear();
  const std::string effort = qwen4_effort(opt, err);
  if (effort.empty()) return false;
  if (opt.preserve_thinking == Flag::other) {
    const Value *kw = opt.kwargs && opt.kwargs->is_object() ? opt.kwargs : nullptr;
    return fail(err, "unsupported preserve_thinking value: " + repr(kw ? kw->get("preserve_thinking") : nullptr) +
                         ", expected True, False, or None");
  }
  const bool preserve = opt.preserve_thinking != Flag::no;

  // normalize_messages: developer renders as system; reasoning_content, else reasoning; without preserve_thinking
  // the assistant turns before the last user turn lose theirs.
  const size_t n = msgs.size();
  std::vector<std::string> role(n);
  std::vector<const Value *> raw(n), reasoning(n, nullptr);
  int last_user = -1;
  for (size_t i = 0; i < n; ++i) {
    raw[i] = &messages.arr[msgs[i].at];
    role[i] = msgs[i].role == "developer" ? "system" : msgs[i].role;
    if (role[i] != "system" && role[i] != "user" && role[i] != "assistant" && role[i] != "tool")
      return fail(err, "unsupported message role: " + repr(raw[i]->get("role")) + ", expected ('system', 'user', 'assistant', 'tool')");
    if (const Value *rc = raw[i]->get("reasoning_content")) reasoning[i] = rc;
    else reasoning[i] = raw[i]->get("reasoning");
    if (role[i] == "user") last_user = static_cast<int>(i);
  }
  if (!preserve)
    for (int i = 0; i < last_user; ++i)
      if (role[i] == "assistant") reasoning[i] = nullptr;

  // _reorder_tool_results: each run of tool messages follows the preceding assistant's tool_calls order, matched by
  // tool_call_id (else id) == tool_calls[].id; a run with an unmatched message keeps its order.
  std::vector<size_t> order;
  std::vector<std::pair<std::string, int>> ids;  // call id -> 1-based position (first occurrence)
  for (size_t i = 0; i < n;) {
    if (role[i] == "assistant") {
      ids.clear();
      if (const Value *tc = raw[i]->get("tool_calls"); tc && tc->is_array())
        for (size_t k = 0; k < tc->arr.size(); ++k) {
          const Value *id = tc->arr[k].is_object() ? tc->arr[k].get("id") : nullptr;
          if (!id || id->is_null()) continue;
          std::string key;
          py_str(*id, key, true);
          bool dup = false;
          for (const auto &x : ids) dup |= x.first == key;
          if (!dup) ids.emplace_back(key, static_cast<int>(k) + 1);
        }
    }
    if (role[i] != "tool") {
      order.push_back(i++);
      continue;
    }
    std::vector<std::pair<int, size_t>> run;  // (position, message)
    bool unresolved = false;
    for (; i < n && role[i] == "tool"; ++i) {
      const Value *cid = raw[i]->get("tool_call_id");
      if (!cid) cid = raw[i]->get("id");
      int pos = 0;
      if (cid && !cid->is_null()) {
        std::string key;
        py_str(*cid, key, true);
        for (const auto &x : ids)
          if (x.first == key) pos = x.second;
      }
      unresolved |= pos == 0;
      run.emplace_back(pos, i);
    }
    if (!unresolved) std::stable_sort(run.begin(), run.end(), [](const auto &a, const auto &b) { return a.first < b.first; });
    for (const auto &r : run) order.push_back(r.second);
  }

  // The reasoning-effort instruction is a system turn of its own, first; the tools go into it.
  const bool have_tools = tools && tools->is_array() && !tools->arr.empty();
  sp(out, "<|im_start|>system\n");
  dt(out, "Reasoning effort is set to " + effort + ".");
  if (have_tools) {
    sp(out, "\n\n");
    if (!tools_block(*tools, out, err)) return false;
  }
  sp(out, "<|im_end|>\n");

  for (size_t i : order) {
    const Message &m = msgs[i];
    if (role[i] == "system" || role[i] == "user") {
      sp(out, "<|im_start|>" + role[i] + "\n");
      content(m, out);
      sp(out, "<|im_end|>\n");
    } else if (role[i] == "tool") {
      sp(out, "<|im_start|>tool\n");
      content(m, out);
      sp(out, "\n<|im_end|>\n");
    } else {
      sp(out, "<|im_start|>assistant\n");
      std::vector<PromptSegment> block;
      content(m, block);
      // the content's outer data text is stripped, up to the first media segment on each side
      for (auto &s : block) {
        if (s.special) break;
        s.text = std::string(lstrip(s.text));
        if (!s.text.empty()) break;
      }
      for (auto it = block.rbegin(); it != block.rend(); ++it) {
        if (it->special) break;
        it->text = std::string(rstrip(it->text));
        if (!it->text.empty()) break;
      }
      sp(out, "<think>");
      dt(out, py_strip(reasoning_text(reasoning[i])));
      sp(out, "</think>");
      for (auto &s : block)
        if (!s.text.empty()) out.push_back(std::move(s));
      const Value *tc = raw[i]->get("tool_calls");
      for (size_t k = 0; k < m.calls.size(); ++k) tool_call(m.calls[k], tc && tc->is_array() ? &tc->arr[k] : nullptr, out);
      sp(out, "<|im_end|>");
      sp(out, "\n");
    }
  }
  if (opt.add_generation_prompt) {
    sp(out, "<|im_start|>assistant\n");
    // the next token may be </think> (no reasoning) or reasoning; with thinking off the think block is pre-filled
    // empty. No padding newline.
    sp(out, "<think>");
    if (effort == "off") sp(out, "</think>");
  }
  return true;
}

}  // namespace xenithium::text::chat::detail
