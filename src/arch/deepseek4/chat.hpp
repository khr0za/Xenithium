// The 0731 template defaults to chat and gives "thinking" priority over "enable_thinking".
// The DSML grammar is the same as V4.1.
#pragma once

#include "xenithium/text/chat.hpp"

namespace xenithium::arch::deepseek4 {

class Chat final : public text::ChatFormat {
 public:
  explicit Chat(std::unique_ptr<text::ChatFormat> dsml) : dsml_(std::move(dsml)) {}

  bool render(const json::Value &, const json::Value *, const text::ChatOptions &, std::string &, std::string &err) const override {
    err = "deepseek4 requires chat_template.jinja from gguf-pack-ds4";
    return false;
  }
  bool thinking(const json::Value *v) const override { return v && !v->is_null() && dsml_->thinking(v); }
  bool thinking_of(const json::Value *v, const json::Value *kwargs, const json::Value *) const override {
    const auto *t = kwargs ? kwargs->get("thinking") : nullptr;
    return thinking(t && !t->is_null() ? t : v);
  }
  std::unique_ptr<text::OutputParser> parser(bool thinking, bool tools) const override { return dsml_->parser(thinking, tools); }
  std::unique_ptr<text::OutputParser> parser(bool thinking, const json::Value *tools) const override {
    return dsml_->parser(thinking, tools);
  }
  std::unique_ptr<text::OutputParser> parser_no_tool_calls(bool thinking) const override {
    return dsml_->parser_no_tool_calls(thinking);
  }

 private:
  std::unique_ptr<text::ChatFormat> dsml_;
};

}  // namespace xenithium::arch::deepseek4
