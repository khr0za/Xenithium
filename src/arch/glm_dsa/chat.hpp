// The Full checkpoint always opens <think>, even when Jinja receives enable_thinking=false.
// Keep its prompt and GLM-4.7 output grammar, and close the block before the first answer token.
#pragma once

#include <utility>

#include "xenithium/text/chat.hpp"

namespace xenithium::arch::glm_dsa {

class Chat final : public text::ChatFormat {
 public:
  explicit Chat(std::unique_ptr<text::ChatFormat> format) : format_(std::move(format)) {}

  bool render(const json::Value &messages, const json::Value *tools, const text::ChatOptions &opt, std::string &out,
              std::string &err) const override {
    const bool on = thinking_enabled(opt.enable_thinking, opt.kwargs, opt.reasoning_effort);
    auto resolved = opt;
    resolved.enable_thinking = on ? text::Flag::yes : text::Flag::no;
    if (!format_->render(messages, tools, resolved, out, err)) return false;
    if (opt.add_generation_prompt && !on && out.ends_with("<|assistant|><think>")) out += "</think>";
    return true;
  }

  bool thinking(const json::Value *v) const override { return format_->thinking(v); }
  bool effort_off_disables_thinking() const override { return true; }
  bool thinking_with_effort(const json::Value *v, const json::Value *effort) const override {
    return thinking_of(v, nullptr, effort);
  }
  bool thinking_of(const json::Value *v, const json::Value *kw, const json::Value *effort) const override {
    auto enabled = text::flag_of(v);
    if (enabled == text::Flag::other) enabled = thinking(v) ? text::Flag::yes : text::Flag::no;
    return thinking_enabled(enabled, kw, effort);
  }

  std::unique_ptr<text::OutputParser> parser(bool on, bool tools) const override { return format_->parser(on, tools); }
  std::unique_ptr<text::OutputParser> parser(bool on, const json::Value *tools) const override { return format_->parser(on, tools); }
  std::unique_ptr<text::OutputParser> parser_no_tool_calls(bool on) const override { return format_->parser_no_tool_calls(on); }
  void finish_content(std::string &content, bool tool_markup) const override { format_->finish_content(content, tool_markup); }

 private:
  bool thinking_enabled(text::Flag enabled, const json::Value *kw, const json::Value *effort) const {
    if (kw && kw->is_object()) {
      for (const auto name : {"enable_thinking", "think"})
        if (const auto *v = kw->get(name); v && !v->is_null()) return thinking(v);
    }
    if (enabled == text::Flag::yes || enabled == text::Flag::no) return enabled == text::Flag::yes;
    return !effort || !effort->is_string() || (effort->str != "off" && effort->str != "none");
  }

  std::unique_ptr<text::ChatFormat> format_;
};

}  // namespace xenithium::arch::glm_dsa
