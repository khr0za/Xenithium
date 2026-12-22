// Changed by khr0za.
// Chat formats by key (model::Arch::chat_format: the arch id, or a checkpoint family's): one line per format.
#include "xenithium/text/chat_formats.hpp"
#include "xenithium/text/chat.hpp"

#include <fstream>
#include <sstream>

#include "xenithium/text/jinja.hpp"
#include "xenithium/text/tokenizer.hpp"
#include "chat/chat_internal.hpp"
#include "../arch/deepseek4/chat.hpp"

namespace xenithium::text {

Flag flag_of(const json::Value *v) {
  if (!v || v->is_null()) return Flag::unset;
  if (v->is_bool()) return v->b ? Flag::yes : Flag::no;
  return Flag::other;
}

std::vector<int32_t> encode_segment(const Tokenizer &tok, const PromptSegment &segment) {
  return segment.special ? tok.encode(segment.text) : tok.encode_data(segment.text);
}

std::vector<int32_t> encode_segments(const Tokenizer &tok, std::span<const PromptSegment> segments) {
  std::vector<int32_t> ids;
  for (const PromptSegment &segment : segments) {
    const std::vector<int32_t> part = encode_segment(tok, segment);
    ids.insert(ids.end(), part.begin(), part.end());
  }
  return ids;
}

std::unique_ptr<ChatFormat> open_chat_format(std::string_view format_id) {
  if (format_id == "qwen38") return make_chat_format();
  // the dense Qwen3.8-27B ships the same chat_template.jinja byte for byte and the same special tokens:
  // the same format
  if (format_id == "qwen35") return make_chat_format();
  // Llama-family checkpoints: the one served (Nanbeige4.3-33B) ships ChatML with <think> and XML tool calls
  if (format_id == "llama") return make_chat_format(ChatTemplate::nanbeige43);
  // Recursive Flint: its own role-marker template and the GLM-4.7-style tool-call parser
  if (format_id == "flint") return make_chat_format(ChatTemplate::flint);
  // Qwen4 (model_type qwen4_moe, served by arch qwen38): its Python encoder, segment-wise
  if (format_id == "qwen4") return make_chat_format(ChatTemplate::qwen4);
  // GLM-5.3-Flash: [gMASK]<sop> + role markers, reasoning always open, GLM-4.7-style tool calls
  if (format_id == "glm53") return make_glm53_chat_format();
  // DeepSeek-V4-Flash / DeepSeek-V4.1-Flash: chat_template.jinja through Jinja, DSML tool calls, <think> reasoning
  if (format_id == "deepseek4") return std::make_unique<arch::deepseek4::Chat>(make_deepseek41_chat_format());
  if (format_id == "deepseek41") return make_deepseek41_chat_format();
  // Inkling 2 Mini: the pack's chat_template.jinja through the Jinja interpreter, <think> reasoning + XML tool calls
  if (format_id == "inkling2") return make_inkling2_chat_format();
  // Muse-Glimmer-1.5: chat_template.jinja through Jinja, messages by recipient (self = reasoning), atem tool calls
  if (format_id == "muse_glimmer") return make_muse_glimmer_chat_format();
  // Mistral 5 NemoChonk (Tekken v15): segmented [SYSTEM_PROMPT]/[MODEL_SETTINGS]/[INST] + [THINK]/[/THINK]
  if (format_id == "nemochonk" || format_id == "mistral_v15") return make_chat_format(ChatTemplate::mistral_v15);
  return nullptr;
}

std::unique_ptr<ChatFormat> open_chat_format(std::string_view format_id, const std::string &model_dir, std::string_view source, std::string *note) {
  auto base = open_chat_format(format_id);
  auto say = [&](const std::string &s) {
    if (note) *note = s;
  };
  if (!base) {
    say("no chat format " + std::string(format_id));
    return nullptr;
  }
  if (source == "builtin") {
    say("built-in renderer (" + std::string(format_id) + ")");
    return base;
  }
  // A segmented format tokenizes message data without special-token matching, which a flat Jinja string cannot
  // express (Qwen4's tokenizer-compat/chat_template.jinja is for compatibility only): "auto" keeps the built-in
  // renderer; the template stays available as "jinja" or by path.
  if (base->segmented() && source == "auto") {
    say("built-in renderer (" + std::string(format_id) + ": message data is tokenized without special tokens, which the Jinja template cannot express)");
    return base;
  }
  json::Value globals;
  std::string tpl = jinja::load_chat_template(model_dir, &globals), from = "the checkpoint's chat template";
  if (source != "auto" && source != "jinja") {
    std::ifstream f{std::string(source), std::ios::binary};
    if (!f) {
      say("cannot read the chat template " + std::string(source));
      return nullptr;
    }
    std::ostringstream ss;
    ss << f.rdbuf();
    tpl = ss.str();
    from = std::string(source);
  }
  if (tpl.empty()) {
    if (source == "jinja") {
      say("the checkpoint ships no chat template");
      return nullptr;
    }
    say("built-in renderer (the checkpoint ships no chat template)");
    return base;
  }
  std::string err;
  auto t = jinja::Template::parse(tpl, &err);
  if (!t) {
    if (source != "auto") {
      say(from + " does not parse: " + err);
      return nullptr;
    }
    say("built-in renderer (" + from + " does not parse: " + err + ")");
    return base;
  }
  // a developer role the template knows is kept, else it is renamed to system
  const bool developer = tpl.find("'developer'") != std::string::npos || tpl.find("\"developer\"") != std::string::npos;
  say("Jinja renderer over " + from + (t->iterates_content() ? " (content as parts)" : " (content as one string)"));
  return make_jinja_chat_format(std::move(base), std::move(t), std::move(globals), developer);
}

}  // namespace xenithium:text
