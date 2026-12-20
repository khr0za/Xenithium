// GLM-5.3 Full UD-IQ1_M. chat_template.jinja is the tokenizer.chat_template of shard 1.
// Its Jinja render always ends in <think>. Disabled reasoning must close that block before generation.
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

#include "xenithium/arch/glm_dsa/serve.hpp"
#include "xenithium/model/arch.hpp"
#include "xenithium/text/chat.hpp"
#include "launching.hpp"
#include "../tools/server/options.hpp"

namespace {
using namespace xenithium;
using json::Value;
constexpr auto kDir = "tests/data/glm_dsa";

void check(bool ok, const std::string &what) {
  if (!ok) throw std::runtime_error(what);
}

void check_chat(const text::ChatFormat &fmt, bool on, const Value *enabled, const Value *kw, const Value *effort) {
  Value messages;
  check(json::parse(R"([{"role":"user","content":"Hello"}])", messages), "messages");
  text::ChatOptions opt{.enable_thinking = text::flag_of(enabled), .reasoning_effort = effort, .kwargs = kw};
  std::string prompt, err;
  std::vector<text::PromptSegment> segments;
  if (!fmt.render_segments(messages, nullptr, opt, segments, err)) throw std::runtime_error(err);
  for (const auto &segment : segments) prompt += segment.text;
  const std::string raw = "[gMASK]<sop><|system|>Reasoning Effort: Max<|user|>Hello<|assistant|><think>";
  check(prompt == (on ? raw : raw + "</think>"), "wrong generation prompt " + prompt);
  const bool thinking = fmt.thinking_of(enabled, kw, effort);
  check(thinking == on, "prompt and parser disagree");
  auto parser = fmt.parser(thinking, nullptr);
  std::vector<text::Delta> deltas;
  parser->feed(on ? "work</thi" : "<think>private</thi", deltas);
  parser->feed("nk>Answer", deltas);
  parser->finish(deltas);
  std::string reasoning, content;
  for (const auto &d : deltas) {
    if (d.kind == text::Delta::reasoning) reasoning += d.text;
    if (d.kind == text::Delta::content) content += d.text;
  }
  check(content == "Answer" && reasoning == (on ? "work" : ""), "streamed answer or reasoning leaked");
}

void check_launcher() {
  const auto profile = model::arch_settings_of(kDir);
  check(profile.arch == "glm_dsa" && profile.setup_key == "XEN_Q38_TP", "wrong checkpoint or TP profile");
  const auto catalog = launch::library_catalog();
  const auto defaults = launch::defaults_of(catalog);
  auto from = defaults;
  from["XEN_Q38_TP"] = "8";
  from["XEN_SLOTS"] = "16";
  from["XEN_CONTEXT"] = "512";
  from["XEN_MOE_CPU"] = "auto";
  const auto values = launch::launch_values_of(catalog, defaults, profile.arch, from);
  check(launch::setup_key_of(profile.arch) == profile.setup_key && values.at("XEN_Q38_TP") == "8" &&
        values.at("XEN_SLOTS") == "16" && values.at("XEN_CONTEXT") == "512" &&
        values.at("XEN_MOE_CPU") != "auto", "launcher lost TP8 settings or enabled CPU experts");
  std::vector<std::string> args{"xenithium-server", "--model", kDir, "--reasoning", "off", "--tp", "8",
                                "--slots", "16", "--context", "512", "--graphs", "1"};
  std::vector<char *> argv;
  for (auto &arg : args) argv.push_back(arg.data());
  serve::Options o;
  std::vector<std::string> ids;
  server_cli::Provenance source;
  check(server_cli::parse(static_cast<int>(argv.size()), argv.data(), o, ids, source) == -1, "TP8 CLI parse");
  check(o.tp == 8 && o.slots == 16 && o.graphs && o.thinking == "off", "TP8 CLI bindings");
  check(server_cli::check_settings(o, ids) == -1, "TP8 settings");
  for (int n = 1; n <= 16; ++n) {
    o.slots = n;
    const auto s = arch::glm_dsa::check_options(o);
    check(s.slots == n && s.step_rows >= n, "slot count changed");
  }
  auto refused = [](const serve::Options &bad) {
    try {
      arch::glm_dsa::check_options(bad);
    } catch (const serve::OptionError &) {
      return true;
    }
    return false;
  };
  o.slots = 17;
  check(refused(o) && server_cli::check_settings(o, ids) == 2, "17 slots accepted");
  o.slots = 16;
  o.step_rows = 8;
  check(refused(o), "step buffer smaller than batch");
  o.step_rows = 16;
  o.kv_pool_tokens = 1024;
  check(refused(o), "pooled MLA cache accepted");
  o.kv_pool_tokens = -1;
  o.kv_split = "tokens";
  check(refused(o), "token sharding accepted");
  o.kv_split = "heads";
  o.moe_cpu = "auto";
  check(refused(o), "CPU expert offload accepted");
}
}  // namespace

int main() try {
  check_launcher();
  for (const auto source : {"builtin", "jinja", "auto"}) {
    std::string note;
    auto fmt = text::open_chat_format("glm_dsa", kDir, source, &note);
    check(fmt != nullptr, note);
    for (const int think : {0, 1}) {
      const Value enabled = Value::boolean(think != 0);
      check_chat(*fmt, think, &enabled, nullptr, nullptr);
      Value kw = Value::object();
      kw.set("think", Value::integer(think));
      const Value launch_default = Value::boolean(think == 0);
      check_chat(*fmt, think, &launch_default, &kw, nullptr);
    }
    const Value off = Value::string("off");
    check_chat(*fmt, false, nullptr, nullptr, &off);
    check_chat(*fmt, true, nullptr, nullptr, nullptr);
  }
  return 0;
} catch (const std::exception &e) {
  std::fprintf(stderr, "glm-dsa-chat: %s\n", e.what());
  return 1;
}
