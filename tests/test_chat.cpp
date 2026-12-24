// Changed by khr0za.
// Host-only gate for qwen38's chat format against the golden
// (tests/data/chat_golden.json; Qwen4: chat_golden_qwen4.json, its reference encoder's text and token ids):
// render: every case byte-equal to the golden's prompt, or rejected (with the golden's exact
// message where the case asks for it).
// parser: every model output parsed to the golden's non-streaming reasoning / content /
// tool calls, fed whole, one byte at a time and in random chunks (all identical).
#include <unistd.h>

#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <optional>
#include <random>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include "xenithium/text/chat_formats.hpp"
#include "xenithium/text/chat.hpp"
#include "xenithium/text/tokenizer.hpp"
#include "xenithium/util/json.hpp"

namespace {
namespace json = xenithium::json;
namespace text = xenithium::text;

int g_checks = 0, g_failures = 0;
bool g_verbose = false;

bool check(bool ok, const std::string &what) {
  ++g_checks;
  if (!ok) {
    ++g_failures;
    std::printf("[FAIL] %s\n", what.c_str());
  } else if (g_verbose) {
    std::printf("[PASS] %s\n", what.c_str());
  }
  return ok;
}

std::string show(const std::string &s) {
  std::string o;
  json::write_string(s, o);
  return o;
}

// Python str.lstrip over the whitespace a model actually emits around content.
std::string lstrip_py(const std::string &s) {
  size_t i = 0;
  while (i < s.size()) {
    const auto c = static_cast<unsigned char>(s[i]);
    if (c == ' ' || (c >= 0x09 && c <= 0x0d) || (c >= 0x1c && c <= 0x1f)) {
      ++i;
    } else if (s.compare(i, 2, "\xc2\xa0") == 0 || s.compare(i, 2, "\xc2\x85") == 0) {
      i += 2;
    } else if (s.compare(i, 3, "\xe3\x80\x80") == 0 || s.compare(i, 3, "\xe2\x80\xa8") == 0 ||
               s.compare(i, 3, "\xe2\x80\xa9") == 0) {
      i += 3;
    } else {
      break;
    }
  }
  return s.substr(i);
}

// ---- render ------------------------------------------------------------------------------------

void render_case(const text::ChatFormat &fmt, const json::Value &c) {
  const std::string name = "render/" + *c.get_string("name");
  const json::Value &req = *c.get("request");
  const json::Value *opts = c.get("options");
  text::ChatOptions opt;
  if (const json::Value *v = opts->get("add_generation_prompt")) opt.add_generation_prompt = v->is_bool() && v->b;
  opt.enable_thinking = text::flag_of(opts->get("enable_thinking"));
  opt.preserve_thinking = text::flag_of(opts->get("preserve_thinking"));
  opt.reasoning_effort = opts->get("reasoning_effort");
  if (const json::Value *v = opts->get("images")) opt.images = v->is_bool() && v->b;  // the server has image input
  // every option but add_generation_prompt is a chat_template_kwargs member (the Jinja renderer passes them all)
  json::Value kw = json::Value::object();
  for (const auto &m : opts->obj)
    if (m.first != "add_generation_prompt") kw.set(m.first, m.second);
  opt.kwargs = &kw;
  std::string out, err;
  const bool ok = fmt.render(*req.get("messages"), req.get("tools"), opt, out, err);
  if (const std::string *want = c.get_string("prompt")) {
    if (!check(ok && out == *want, name)) {
      if (!ok) std::printf("    rejected: %s\n", err.c_str());
      size_t i = 0;
      while (i < out.size() && i < want->size() && out[i] == (*want)[i]) ++i;
      std::printf("    first difference at byte %zu\n    want: %s\n    got:  %s\n", i,
                  show(want->substr(i, 120)).c_str(), show(out.substr(i, 120)).c_str());
    }
    return;
  }
  const json::Value *exact = c.get("error_exact");
  const std::string &want = *c.get_string("error");
  if (!check(!ok, name + " rejected")) return;
  if (exact && exact->is_bool() && exact->b && !check(err == want, name + " message"))
    std::printf("    want: %s\n    got:  %s\n", want.c_str(), err.c_str());
}

// ---- parser ------------------------------------------------------------------------------------

struct Parsed {
  std::string reasoning, content;
  std::vector<std::pair<std::string, std::string>> calls;
  bool well_formed = true;  // tool_start then its tool_args, indices 0, 1...
  int count = 0;
  bool markup = false;  // the parser's tool_markup
  bool operator==(const Parsed &o) const {
    return reasoning == o.reasoning && content == o.content && calls == o.calls;
  }
};

bool g_no_tool_calls = false;  // the case's request has tool_choice "none" (parser_no_tool_calls)

Parsed parsed(const text::OutputParser &p, const std::vector<text::Delta> &d);
Parsed run_parser(const text::ChatFormat &fmt, bool thinking, const json::Value *tools,
                  const std::string &output, const std::vector<size_t> &cuts) {
  auto p = g_no_tool_calls ? fmt.parser_no_tool_calls(thinking) : fmt.parser(thinking, tools);
  std::vector<text::Delta> d;
  size_t from = 0;
  for (size_t cut : cuts) {
    p->feed(std::string_view(output).substr(from, cut - from), d);
    from = cut;
  }
  p->feed(std::string_view(output).substr(from), d);
  p->finish(d);
  return parsed(*p, d);
}

// The answer as the server gives it to a parser that takes its marks as tokens (OutputParser::by_tokens): in `output` a mark's
// letters are its token, special tokens that are no marks never arrive, and `quoted` stands for ordinary text, byte by byte.
// nullopt: the format's parser reads its marks as text.
const std::vector<std::string> kMarks = {"<think>", "</think>", "<tool_call>", "</tool_call>", "<|start|>", "<|message|>", "<|eom|>", "[THINK]", "[/THINK]", "[TOOL_CALLS]", "[ARGS]", "[CALL_ID]"};
const std::vector<std::string> kDropped = {"<|eot|>", "<|im_end|>", "<|endoftext|>", "<|audio_start|>", "<|audio_end|>", "<|audio_pad|>", "<|image_pad|>", "<|video_pad|>", "<|vision_start|>", "<|vision_end|>"};
constexpr std::string_view kQuoted = "@QUOTED@";
std::optional<Parsed> run_tokens(const text::ChatFormat &fmt, bool thinking, const json::Value *tools, const std::string &output, const std::string &quoted = "") {
  auto p = g_no_tool_calls ? fmt.parser_no_tool_calls(thinking) : fmt.parser(thinking, tools);
  if (!p->by_tokens(kMarks)) return std::nullopt;
  std::vector<text::Delta> d;
  for (size_t i = 0; i < output.size();) {
    const std::string_view rest = std::string_view(output).substr(i);
    const auto starts = [&](std::string_view m) { return rest.starts_with(m); };
    if (const auto m = std::ranges::find_if(kMarks, starts); m != kMarks.end()) p->mark(*m, d), i += m->size();
    else if (const auto s = std::ranges::find_if(kDropped, starts); s != kDropped.end()) i += s->size();
    else if (starts(kQuoted)) {
      for (const char &c : quoted) p->feed({&c, 1}, d);
      i += kQuoted.size();
    } else p->feed(rest.substr(0, 1), d), ++i;
  }
  p->finish(d);
  return parsed(*p, d);
}

Parsed parsed(const text::OutputParser &p, const std::vector<text::Delta> &d) {
  Parsed r;
  for (const auto &x : d) {
    switch (x.kind) {
      case text::Delta::reasoning: r.reasoning += x.text; break;
      case text::Delta::content: r.content += x.text; break;
      case text::Delta::tool_start:
        r.well_formed &= x.index == static_cast<int>(r.calls.size());
        r.calls.push_back({x.text, ""});
        break;
      case text::Delta::tool_args:
        r.well_formed &= !r.calls.empty() && x.index == static_cast<int>(r.calls.size()) - 1 &&
                         r.calls.back().second.empty();
        if (!r.calls.empty()) r.calls.back().second = x.text;
        break;
    }
  }
  r.count = p.tool_calls();
  r.markup = p.tool_markup();
  return r;
}

std::string describe(const Parsed &p) {
  std::string s = "reasoning=" + show(p.reasoning) + " content=" + show(p.content) + " calls=[";
  for (const auto &c : p.calls) s += c.first + " " + c.second + "; ";
  return s + "]";
}

int g_deviations = 0;

void parser_case(const text::ChatFormat &fmt, const json::Value &c) {
  const std::string name = "parser/" + *c.get_string("name");
  if (const std::string *skip = c.get_string("skip")) {
    std::printf("[SKIP] %s: %s\n", name.c_str(), skip->c_str());
    return;
  }
  const std::string &output = *c.get_string("output");
  // The parser's view of enable_thinking must match the golden's truthiness.
  const bool thinking = fmt.thinking(c.get("enable_thinking"));
  check(thinking == c.get("thinking")->b, name + " thinking()");
  const json::Value *tools = c.get("tools");
  if (tools && tools->is_null()) tools = nullptr;
  const json::Value *req = c.get_object("request");
  const std::string *tc = req ? req->get_string("tool_choice") : nullptr;
  g_no_tool_calls = tc && *tc == "none" && req->get_array("tools") && !req->get_array("tools")->arr.empty();

  const json::Value &exp = *c.get("expected");
  Parsed want;
  if (const std::string *s = exp.get_string("reasoning")) want.reasoning = *s;
  if (const std::string *s = exp.get_string("content")) want.content = *s;
  for (const auto &tc : exp.get("tool_calls")->arr)
    want.calls.push_back({*tc.get_string("name"), *tc.get_string("arguments")});

  Parsed whole = run_parser(fmt, thinking, tools, output, {});
  // A whole answer goes through finish_content (as the server's non-streamed answers do), which
  // must give the golden's content exactly. The streamed content may differ in one
  // documented way: content followed by tool-call markup keeps its leading whitespace (released
  // before the call was known); the golden's content has it stripped.
  std::string fin = whole.content;
  fmt.finish_content(fin, whole.markup);
  bool same = whole.reasoning == want.reasoning && whole.calls == want.calls && fin == want.content;
  bool deviation = false;
  if (whole.content != want.content) {
    deviation = c.get("reference_tools_called")->b && lstrip_py(whole.content) == want.content;
    same &= deviation;
  }
  if (!check(same && whole.well_formed && whole.count == static_cast<int>(whole.calls.size()), name)) {
    std::printf("    want: %s\n    got:  %s\n", describe(want).c_str(), describe(whole).c_str());
  } else if (deviation) {
    ++g_deviations;
    std::printf("[DEV ] %s: content %s, reference %s (leading whitespace before a tool call)\n",
                name.c_str(), show(whole.content).c_str(), show(want.content).c_str());
  }

  if (const auto t = run_tokens(fmt, thinking, tools, output); t && !check(*t == whole && t->well_formed && t->markup == whole.markup, name + " marks by token"))
    std::printf("    text:  %s\n    token: %s\n", describe(whole).c_str(), describe(*t).c_str());

  // Chunking must not matter: one byte at a time, and random splits.
  std::vector<size_t> bytes;
  for (size_t i = 1; i < output.size(); ++i) bytes.push_back(i);
  const Parsed by_byte = run_parser(fmt, thinking, tools, output, bytes);
  if (!check(by_byte == whole && by_byte.well_formed, name + " 1-byte chunks"))
    std::printf("    whole: %s\n    bytes: %s\n", describe(whole).c_str(), describe(by_byte).c_str());
  std::mt19937 rng(static_cast<uint32_t>(output.size() * 2654435761u + 7));
  for (int round = 0; round < 8; ++round) {
    std::vector<size_t> cuts;
    for (size_t i = 1; i < output.size(); ++i)
      if (rng() % 5 == 0) cuts.push_back(i);
    const Parsed split = run_parser(fmt, thinking, tools, output, cuts);
    if (!check(split == whole && split.well_formed, name + " random chunks #" + std::to_string(round))) {
      std::printf("    whole: %s\n    split: %s\n", describe(whole).c_str(), describe(split).c_str());
      break;
    }
  }
}

// A recovery case beyond the golden (calls the reference parser loses): the whole result must be `want`, and every
// split of the output (each single cut, one byte at a time) must give the same result.
int g_recovery = 0;
void recovery_case(const text::ChatFormat &fmt, const std::string &name, bool thinking, const json::Value *tools,
                   const std::string &output, const Parsed &want) {
  ++g_recovery;
  const std::string n = "recovery/" + name;
  const Parsed whole = run_parser(fmt, thinking, tools, output, {});
  if (!check(whole == want && whole.well_formed && whole.count == static_cast<int>(whole.calls.size()), n))
    std::printf("    want: %s\n    got:  %s\n", describe(want).c_str(), describe(whole).c_str());
  bool ok = true;
  for (size_t i = 1; i < output.size() && ok; ++i) {
    const Parsed split = run_parser(fmt, thinking, tools, output, {i});
    if (!(split == whole && split.well_formed)) {
      ok = false;
      std::printf("    cut %zu: %s\n    whole: %s\n", i, describe(split).c_str(), describe(whole).c_str());
    }
  }
  check(ok, n + " every cut");
  std::vector<size_t> bytes;
  for (size_t i = 1; i < output.size(); ++i) bytes.push_back(i);
  const Parsed by_byte = run_parser(fmt, thinking, tools, output, bytes);
  if (!check(by_byte == whole && by_byte.well_formed, n + " 1-byte chunks"))
    std::printf("    whole: %s\n    bytes: %s\n", describe(whole).c_str(), describe(by_byte).c_str());
}

Parsed want_of(std::string reasoning, std::string content, std::vector<std::pair<std::string, std::string>> calls) {
  Parsed p;
  p.reasoning = std::move(reasoning);
  p.content = std::move(content);
  p.calls = std::move(calls);
  return p;
}

void recovery_cases(const text::ChatFormat &fmt) {
  json::Value tools;
  check(json::parse(R"([{"type":"function","function":{"name":"execute_code","parameters":{"type":"object","properties":{"code":{"type":"string"}}}}},
                       {"type":"function","function":{"name":"terminal","parameters":{"type":"object","properties":{"command":{"type":"string"},"timeout":{"type":"integer"}}}}}])",
                    tools),
        "recovery tools json");
  const json::Value *t = &tools;
  // (A) a Hermes JSON call inside <tool_call>: returned, its arguments typed by the schema.
  recovery_case(fmt, "json_call", true, t,
                "r</think>Now the driver:\n\n<tool_call>\n{\"name\": \"terminal\", \"arguments\": {\"command\": \"ls -l\", \"timeout\": \"30\"}}\n</tool_call>",
                want_of("r", "Now the driver:", {{"terminal", "{\"command\": \"ls -l\", \"timeout\": 30}"}}));
  recovery_case(fmt, "json_call_string_args", false, t,
                "Flushing:<tool_call>{\"name\": \"terminal\", \"arguments\": \"{\\\"command\\\": \\\"sync\\\"}\"}</tool_call>",
                want_of("", "Flushing:", {{"terminal", "{\"command\": \"sync\"}"}}));
  recovery_case(fmt, "json_call_parameters", false, t,
                "<tool_call>{\"name\": \"execute_code\", \"parameters\": {\"code\": \"print(1 > 0)\"}}</tool_call>",
                want_of("", "", {{"execute_code", "{\"code\": \"print(1 > 0)\"}"}}));
  recovery_case(fmt, "json_call_then_xml_call", false, t,
                "a<tool_call>{\"name\": \"terminal\", \"arguments\": {}}</tool_call>\n<tool_call>\n<function=execute_code>\n<parameter=code>\nx\n</parameter>\n</function>\n</tool_call>",
                want_of("", "a", {{"terminal", "{}"}, {"execute_code", "{\"code\": \"x\"}"}}));
  recovery_case(fmt, "json_call_not_json", false, t, "a<tool_call>not json</tool_call> b", want_of("", "a b", {}));
  recovery_case(fmt, "json_call_cut", false, t, "a<tool_call>{\"name\": \"terminal\", \"argu", want_of("", "a", {}));
  // A </tool_call> outside any parameter closes a call with no </function>: the next call is its own.
  recovery_case(fmt, "tool_end_without_function_end", false, t,
                "go<tool_call>\n<function=terminal>\n<parameter=command>\nls\n</parameter>\n</tool_call>\n<tool_call>\n<function=execute_code>\n<parameter=code>\ny\n</parameter>\n</function>\n</tool_call>",
                want_of("", "go", {{"terminal", "{\"command\": \"ls\"}"}, {"execute_code", "{\"code\": \"y\"}"}}));
  // (B) a call that lost its `<function` prefix, for a request tool name.
  recovery_case(fmt, "missing_function_prefix", true, t,
                "r</think>Copying and re-running:\n\n=execute_code>\n<parameter=code>\nfrom hermes_tools import terminal\nprint(terminal('ls'))\n</parameter>",
                want_of("r", "Copying and re-running:", {{"execute_code", "{\"code\": \"from hermes_tools import terminal\\nprint(terminal('ls'))\"}"}}));
  recovery_case(fmt, "missing_function_prefix_closed", false, t,
                "=terminal>  \n<parameter=command>\npwd\n</parameter>\n</function>\n</tool_call>\nafter",
                want_of("", "", {{"terminal", "{\"command\": \"pwd\"}"}}));
  // ... never for an unknown name, nor without the <parameter= that follows, nor mid-line.
  recovery_case(fmt, "missing_prefix_unknown_name", false, t,
                "Running:\n\n=execute_cod>\n<parameter=code>\nx\n</parameter>",
                want_of("", "Running:\n\n=execute_cod>\n<parameter=code>\nx\n</parameter>", {}));
  recovery_case(fmt, "missing_prefix_longer_name", false, t,
                "=terminals>\n<parameter=command>\nx\n</parameter>",
                want_of("", "=terminals>\n<parameter=command>\nx\n</parameter>", {}));
  recovery_case(fmt, "prose_eq_name_gt", false, t, "Set a=foo> b and\n=terminal> is the arrow\n=terminal>\nno param\n=",
                want_of("", "Set a=foo> b and\n=terminal> is the arrow\n=terminal>\nno param\n=", {}));
  recovery_case(fmt, "prose_mid_line", false, t, "x =terminal>\n<parameter=command>\nls\n</parameter>",
                want_of("", "x =terminal>\n<parameter=command>\nls\n</parameter>", {}));
  // (C) inside <tool_call>, a `<function=` that lost its `<` (or `<function`): the call is returned; with no
  // parameters it is an empty call (the tool reports the missing argument instead of the turn ending silently).
  recovery_case(fmt, "preamble_function_lost_lt", true, t,
                "r</think>Testing:\n\n<tool_call>\nfunction=execute_code>\n<parameter=code>\nprint(1 > 0)\n</parameter>\n</function>\n</tool_call>",
                want_of("r", "Testing:", {{"execute_code", "{\"code\": \"print(1 > 0)\"}"}}));
  recovery_case(fmt, "preamble_eq_name", false, t,
                "<tool_call>\n=terminal>\n<parameter=command>\nls\n</parameter>\n</function>\n</tool_call>",
                want_of("", "", {{"terminal", "{\"command\": \"ls\"}"}}));
  recovery_case(fmt, "preamble_function_lost_lt_no_params", false, t,
                "Checking:\n<tool_call>\nfunction=execute_code>\n</function>\n</tool_call>",
                want_of("", "Checking:", {{"execute_code", "{}"}}));
  recovery_case(fmt, "preamble_lost_lt_then_call", false, t,
                "<tool_call>\nfunction=terminal>\n<parameter=command>\npwd\n</parameter>\n</function>\n</tool_call>\n<tool_call>\n<function=execute_code>\n<parameter=code>\ny\n</parameter>\n</function>\n</tool_call>",
                want_of("", "", {{"terminal", "{\"command\": \"pwd\"}"}, {"execute_code", "{\"code\": \"y\"}"}}));
  recovery_case(fmt, "preamble_unknown_name", false, t,
                "a<tool_call>\nfunction=execute_cod>\n<parameter=code>\nx\n</parameter>\n</function>\n</tool_call>",
                want_of("", "a", {}));
  // With no tools in the request the prefix-less form stays text.
  recovery_case(fmt, "missing_prefix_no_tools", false, nullptr, "=terminal>\n<parameter=command>\nls\n</parameter>",
                want_of("", "=terminal>\n<parameter=command>\nls\n</parameter>", {}));
  // (D) a call to one of the request's tools inside the thinking block (no </think>, no <tool_call>) ends the reasoning.
  const std::string inline_call = "Checking.\n<function=terminal>\n<parameter=command>\nls\n</parameter>\n</function>";
  const Parsed ls = want_of("Checking.\n", "", {{"terminal", "{\"command\": \"ls\"}"}});
  recovery_case(fmt, "call_in_thinking", true, t, inline_call, ls);
  recovery_case(fmt, "call_in_thinking_cut", true, t, "Checking.\n<function=terminal>\n<parameter=command>\nls", want_of("Checking.\n", "", {{"terminal", "{}"}}));
  // ... another name stays reasoning (the reference does too), and so does a name cut off before its `>`.
  recovery_case(fmt, "call_in_thinking_unknown_name", true, t, "a <function=x> b</think>c", want_of("a <function=x> b", "c", {}));
  recovery_case(fmt, "call_in_thinking_cut_name", true, t, "a <function=termin", want_of("a <function=termin", "", {}));
  // ... with no tools the same text stays reasoning.
  recovery_case(fmt, "call_in_thinking_no_tools", true, nullptr, inline_call, want_of(inline_call, "", {}));
  // ... and the ordinary endings are unchanged: </think> then a call, <tool_call> inside the thinking block.
  recovery_case(fmt, "call_after_think_end", true, t, "Checking.</think>\n<function=terminal>\n<parameter=command>\nls\n</parameter>\n</function>",
                want_of("Checking.", "", {{"terminal", "{\"command\": \"ls\"}"}}));
  recovery_case(fmt, "tool_call_in_thinking", true, t,
                "Checking.\n<tool_call>\n<function=terminal>\n<parameter=command>\nls\n</parameter>\n</function>\n</tool_call>", ls);
}

// The goldens by the source tree's path (a compile definition): __FILE__ can be relative to the build dir (ccache's
// base_dir rewrites it), which ctest's working directory does not match.
std::string default_golden(const char *file) { return std::string(XENITHIUM_SOURCE_DIR) + "/tests/data/" + file; }

bool load_golden(const std::string &path, json::Value &golden) {
  std::ifstream in(path, std::ios::binary);
  if (!in) {
    std::printf("chat: cannot open %s\n", path.c_str());
    return false;
  }
  std::stringstream ss;
  ss << in.rdbuf();
  std::string err;
  if (!json::parse(ss.str(), golden, &err)) {
    std::printf("chat: bad golden %s: %s\n", path.c_str(), err.c_str());
    return false;
  }
  return true;
}

// ---- qwen4 ------------------------------------------------------------------------------------------

text::ChatOptions options_of(const json::Value &opts, json::Value &kw) {
  text::ChatOptions opt;
  if (const json::Value *v = opts.get("add_generation_prompt")) opt.add_generation_prompt = v->is_bool() && v->b;
  opt.enable_thinking = text::flag_of(opts.get("enable_thinking"));
  opt.preserve_thinking = text::flag_of(opts.get("preserve_thinking"));
  opt.reasoning_effort = opts.get("reasoning_effort");
  if (const json::Value *v = opts.get("images")) opt.images = v->is_bool() && v->b;
  kw = json::Value::object();
  for (const auto &m : opts.obj)
    if (m.first != "add_generation_prompt") kw.set(m.first, m.second);
  opt.kwargs = &kw;
  return opt;
}

// Qwen4's encoder: every golden render byte-equal (text and, with the tokenizer, the ids of the segment-wise
// encoding), the reference's exact messages for the thinking-control errors; the qwen3 parser with Qwen4Detector's
// argument reading on the detector's cases; the thinking switch the server derives; the format chosen by model_type;
// the compatibility Jinja template over the same renders (with the checkpoint).
struct Qwen4Counts {
  size_t render = 0, ids = 0, parser = 0, jinja = 0, jinja_same = 0;
};

Qwen4Counts test_qwen4(const json::Value &golden, const std::string &model) {
  Qwen4Counts n;
  auto fmt = text::open_chat_format("qwen4");
  if (!check(fmt != nullptr, "open_chat_format(qwen4)")) return n;
  text::Tokenizer tok;
  std::string terr;
  const bool have_tok = !model.empty() && tok.load(model, terr);
  if (!have_tok) std::printf("chat: [SKIP] qwen4 token ids: no tokenizer (%s)\n", model.empty() ? "XENITHIUM_TOKENIZER_MODEL_QWEN4 unset" : terr.c_str());
  for (const auto &c : golden.get_array("render")->arr) {
    // reasoning_effort values the reference rejects but the engine takes as aliases (OpenAI clients send them):
    // medium / minimal / none render as high / low / off
    static const std::pair<const char *, const char *> kAlias[] = {{"medium", "high"}, {"minimal", "low"}, {"none", "off"}};
    const json::Value *eff = c.get("options") ? c.get("options")->get("reasoning_effort") : nullptr;
    const char *alias_to = nullptr;
    for (const auto &a : kAlias)
      if (eff && eff->is_string() && eff->str == a.first) alias_to = a.second;
    if (alias_to) {
      json::Value o = *c.get("options"), kw_a, kw_b;
      o.set("reasoning_effort", json::Value::string(alias_to));
      const text::ChatOptions opt_a = options_of(*c.get("options"), kw_a), opt_b = options_of(o, kw_b);
      const json::Value &req = *c.get("request");
      std::string a, b, ea, eb;
      check(fmt->render(*req.get("messages"), req.get("tools"), opt_a, a, ea) && fmt->render(*req.get("messages"), req.get("tools"), opt_b, b, eb) &&
                a == b,
            "qwen4/" + *c.get_string("name") + ": reasoning_effort " + eff->str + " renders as " + alias_to);
      ++n.render;
      continue;
    }
    render_case(*fmt, c);
    ++n.render;
    const std::string name = "qwen4/" + *c.get_string("name");
    json::Value kw;
    const text::ChatOptions opt = options_of(*c.get("options"), kw);
    std::vector<text::PromptSegment> segs;
    std::string err, joined;
    const json::Value &req = *c.get("request");
    const bool ok = fmt->render_segments(*req.get("messages"), req.get("tools"), opt, segs, err);
    const json::Value *want_ids = c.get_array("ids");
    if (!want_ids) {
      check(!ok, name + " segments rejected");
      continue;
    }
    for (const auto &sg : segs) joined += sg.text;
    check(ok && joined == *c.get_string("prompt"), name + " segments = text");
    if (!have_tok) continue;
    std::vector<int32_t> want;
    const std::vector<int32_t> ids = text::encode_segments(tok, segs);
    for (const auto &x : want_ids->arr) want.push_back(static_cast<int32_t>(std::stol(x.str)));
    if (!check(ids == want, name + " ids")) {
      size_t k = 0;
      while (k < ids.size() && k < want.size() && ids[k] == want[k]) ++k;
      std::printf("    first difference at token %zu of %zu / %zu\n", k, ids.size(), want.size());
    }
    ++n.ids;
  }
  for (const auto &c : golden.get_array("parser")->arr) {
    parser_case(*fmt, c);
    ++n.parser;
  }
  // Qwen4Detector's typing beyond the golden: a schema type that the value is not keeps the text; no schema = json.loads
  {
    const json::Value tools = [] {
      json::Value t;
      json::parse(R"([{"type": "function", "function": {"name": "f", "parameters": {"type": "object", "properties": {
        "i": {"type": "integer"}, "n": {"type": ["null", "number"]}, "b": {"type": "boolean"}, "e": {"enum": [1, 2]},
        "a": {"anyOf": [{"type": "null"}, {"type": "array"}]}, "s": {"type": "string"}}}}}])", t);
      return t;
    }();
    auto p = fmt->parser(true, &tools);
    std::vector<text::Delta> d;
    p->feed("r</think><tool_call>\n<function=f>\n<parameter=i>\n7.0\n</parameter>\n<parameter=n>\nabc\n</parameter>\n"
            "<parameter=b>\n1\n</parameter>\n<parameter=e>\n2\n</parameter>\n<parameter=a>\n[1]\n</parameter>\n"
            "<parameter=s>\n{\"k\": 1}\n</parameter>\n<parameter=x>\n{\"k\": [true]}\n</parameter>\n<parameter=i>\n8\n</parameter>\n"
            "</function>\n</tool_call>", d);
    p->finish(d);
    const std::string want = R"({"i": 8, "n": "abc", "b": "1", "e": 2, "a": [1], "s": "{\"k\": 1}", "x": {"k": [true]}})";
    if (!check(d.size() == 3 && d[2].kind == text::Delta::tool_args && d[2].text == want, "qwen4 parser: detector typing") && d.size() == 3)
      std::printf("    got: %s\n", d[2].text.c_str());
  }
  // The parser's thinking switch: an effort of "off" (alone in chat_template_kwargs, or enable_thinking false) starts
  // the output after the pre-filled </think>.
  {
    const json::Value off = json::Value::string("off"), low = json::Value::string("low"), f = json::Value::boolean(false),
                      t = json::Value::boolean(true), nul;
    check(fmt->thinking_with_effort(nullptr, nullptr) && fmt->thinking_with_effort(&nul, &low) && fmt->thinking_with_effort(&t, nullptr),
          "qwen4 thinking on by default");
    check(!fmt->thinking_with_effort(nullptr, &off) && !fmt->thinking_with_effort(&f, nullptr) && !fmt->thinking_with_effort(&f, &off),
          "qwen4 thinking off: reasoning_effort off alone, enable_thinking false");
    check(!fmt->thinking(&f) && fmt->thinking(nullptr), "qwen4 thinking(enable_thinking)");
    check(fmt->effort_off_disables_thinking() && !text::open_chat_format("qwen38")->effort_off_disables_thinking(),
          "reasoning_effort off turns thinking off on qwen4 only (the server's enable_thinking default)");
    // the effort alone in chat_template_kwargs renders the pre-filled empty think block
    json::Value msgs, kw = json::Value::object();
    json::parse(R"([{"role": "user", "content": "hi"}])", msgs);
    kw.set("reasoning_effort", off);
    text::ChatOptions opt;
    opt.kwargs = &kw;
    opt.reasoning_effort = kw.get("reasoning_effort");
    std::string out, err;
    check(fmt->render(msgs, nullptr, opt, out, err) && out.size() > 15 && out.compare(out.size() - 15, 15, "<think></think>") == 0 &&
              out.find("Reasoning effort is set to off.") != std::string::npos,
          "qwen4 reasoning_effort off alone");
  }
  // A segmented format: "auto" keeps the built-in renderer (a flat Jinja string cannot tokenize message data apart).
  {  // a value that quotes the call markup: a </parameter> inside a line ends nothing, so a </tool_call> after it is text too
    json::Value tools;
    json::parse(R"([{"type":"function","function":{"name":"w","parameters":{"type":"object","properties":{"content":{"type":"string"}}}}}])", tools);
    const std::string value = "Use:\n<tool_call>\n  <parameter name=\"a\">1</parameter>\n</tool_call>\nDone.";
    const std::string reply = "<tool_call>\n<function=w>\n<parameter=content>\n" + value + "\n</parameter>\n</function>\n</tool_call>";
    for (const size_t step : {size_t{1}, size_t{7}, reply.size()}) {  // streamed in pieces and whole
      auto parser = text::open_chat_format("qwen4")->parser(false, &tools);
      std::vector<text::Delta> d;
      for (size_t i = 0; i < reply.size(); i += step) parser->feed(std::string_view(reply).substr(i, step), d);
      parser->finish(d);
      std::string args;
      for (const auto &x : d)
        if (x.kind == text::Delta::tool_args) args += x.text;
      json::Value v;
      const std::string *got = json::parse(args, v) ? v.get_string("content") : nullptr;
      check(parser->tool_calls() == 1 && got && *got == value, "qwen4 parser: a value that quotes the markup is kept whole (pieces of " + std::to_string(step) + "): " + args);
    }
  }
  {  // a call in the reasoning: a mention or an example when a </think> follows, a call when the reply ends with it
    json::Value tools;
    json::parse(R"([{"type":"function","function":{"name":"w","parameters":{"type":"object","properties":{"a":{"type":"string"}}}}}])", tools);
    const std::string call = "<tool_call>\n<function=w>\n<parameter=a>\n1\n</parameter>\n</function>\n</tool_call>";
    struct Case { const char *what; std::string reply, reasoning, content; int calls; };
    const Case cases[] = {
        {"a mention", "Use <tool_call> and </tool_call>.\n</think>\n\n" + call, "Use <tool_call> and </tool_call>.\n", "", 1},
        {"mentions side by side", "<tool_call> <tool_call><b></think>Hi", "<tool_call> <tool_call><b>", "Hi", 0},
        {"an example, then the call", "Draft:\n" + call + "\nGood.</think>\n\n" + call, "Draft:\n" + call + "\nGood.", "", 1},
        {"an example without <tool_call>", "Draft: <function=w>\n</function> ok</think>Done", "Draft: <function=w>\n</function> ok", "Done", 0},
        {"a call that ends the reply", "Now.\n" + call, "Now.\n", "", 1},
        {"a JSON call that ends the reply", "Now.\n<tool_call>\n{\"name\": \"w\", \"arguments\": {\"a\": \"1\"}}\n</tool_call>", "Now.\n", "", 1},
        {"a mention cut by the end", "Use <tool_call>", "Use <tool_call>", "", 0},
        {"an argument with </think>", "Now.\n<tool_call>\n<function=w>\n<parameter=a>\nx</think>y\n</parameter>\n</function>\n</tool_call>", "Now.\n", "", 1}};
    for (const char *format : {"qwen4", "qwen38"})
      for (const Case &c : cases)
        for (const size_t step : {size_t{1}, size_t{5}, c.reply.size()}) {
          auto parser = text::open_chat_format(format)->parser(true, &tools);
          std::vector<text::Delta> d;
          for (size_t i = 0; i < c.reply.size(); i += step) parser->feed(std::string_view(c.reply).substr(i, step), d);
          parser->finish(d);
          std::string reasoning, content;
          for (const auto &x : d)
            if (x.kind == text::Delta::reasoning) reasoning += x.text;
            else if (x.kind == text::Delta::content) content += x.text;
          check(parser->tool_calls() == c.calls && reasoning == c.reasoning && content == c.content,
                std::string(format) + " parser, in the reasoning: " + c.what + " (pieces of " + std::to_string(step) + "): " + std::to_string(parser->tool_calls()) + " calls [" + reasoning + "] [" + content + "]");
        }
  }
  {  // an argument that quotes whole calls, laid out as the format writes them; a reply cut at its limit
    json::Value tools;
    json::parse(R"([{"type":"function","function":{"name":"w","parameters":{"type":"object","properties":{"a":{"type":"string"},"b":{"type":"string"}}}}}])", tools);
    auto call = [](const std::string &a) { return "<tool_call>\n<function=w>\n<parameter=a>\n" + a + "\n</parameter>\n</function>\n</tool_call>"; };
    const std::string plain = call("1"), odd = "<tool_call>\n<function name=\"N\">\n<parameter name=\"P\">\n</parameter>\n</function>\n</tool_call>";
    const std::string text = "Use `<tool_call>`:\n```\n" + plain + "\n```\nor\n" + odd + "\nand " + plain + ". End `</tool_call>`.", deep = "x\n" + call("y\n" + plain + "\nz") + "\nw",
                      open = "Starts with\n<tool_call>\n<function=NAME>\nand so on.";
    struct Case { const char *what; std::string reply; bool cut; std::vector<std::string> a; };
    const Case cases[] = {{"quotes", call(text), false, {text}}, {"quotes, then a second call", call(text) + "\n" + plain, false, {text, "1"}}, {"a quote in a quote", call(deep), false, {deep}},
                          {"a quote left open", call(open), false, {open}}, {"a quote left open, then a second call", call(open) + "\n" + call(text), false, {open, text}},
                          {"two plain calls", plain + "\n" + plain, false, {"1", "1"}}, {"cut in a draft", "Try\n" + plain + "\nor maybe", true, {}}};
    for (const char *format : {"qwen4", "qwen38"})
      for (const Case &c : cases)
        for (const size_t step : {size_t{1}, size_t{9}, c.reply.size()}) {
          auto parser = text::open_chat_format(format)->parser(c.cut, &tools);  // the cut one is in its reasoning
          std::vector<text::Delta> d;
          for (size_t i = 0; i < c.reply.size(); i += step) parser->feed(std::string_view(c.reply).substr(i, step), d);
          if (c.cut) parser->cut();
          parser->finish(d);
          std::vector<std::string> got;
          for (const auto &x : d)
            if (json::Value v; x.kind == text::Delta::tool_args && json::parse(x.text, v)) got.push_back(v.get_string("a") ? *v.get_string("a") : "?");
          std::string all;
          for (const auto &g : got) all += "[" + g + "]";
          check(got == c.a && parser->tool_calls() == static_cast<int>(c.a.size()), std::string(format) + " parser: " + c.what + " (pieces of " + std::to_string(step) + "): " + all);
        }
  }
  check(text::open_chat_format("qwen4")->segmented() && !text::open_chat_format("qwen38")->segmented(), "qwen4 is the segmented format");
  {
    const char *tmp = std::getenv("TMPDIR");
    std::string tmpl = std::string(tmp ? tmp : "/tmp") + "/xenithium-chat-XXXXXX";
    if (::mkdtemp(tmpl.data())) {
      const std::string dir = tmpl;
      std::ofstream(dir + "/chat_template.jinja") << "{{ messages[0].content }}";
      std::string note;
      auto f = text::open_chat_format("qwen4", dir, "auto", &note);
      json::Value msgs;
      json::parse(R"([{"role": "user", "content": "<think>"}])", msgs);
      text::ChatOptions opt;
      std::vector<text::PromptSegment> segs;
      std::string err;
      check(f && f->render_segments(msgs, nullptr, opt, segs, err) && segs.size() > 4 && !segs[4].special && segs[4].text == "<think>",
            "qwen4 auto keeps the built-in renderer beside a chat template (" + note + ")");
      std::remove((dir + "/chat_template.jinja").c_str());
      ::rmdir(dir.c_str());
    }
  }
  // The checkpoint's compatibility template through the Jinja interpreter: the same text as the encoder (its errors are
  // its own raise_exception messages).
  if (!model.empty()) {
    std::string note;
    auto jf = text::open_chat_format("qwen4", model, "jinja", &note);
    if (check(jf != nullptr, "qwen4 jinja: " + note)) {
      std::printf("chat: qwen4 jinja: %s\n", note.c_str());
      for (const auto &c : golden.get_array("render")->arr) {
        json::Value cc = c;
        cc.set("name", json::Value::string("jinja-qwen4/" + *c.get_string("name")));
        cc.set("error_exact", json::Value::boolean(false));
        const int before = g_failures;
        render_case(*jf, cc);
        ++n.jinja;
        n.jinja_same += g_failures == before;
      }
    }
  }
  return n;
}

}  // namespace

int main(int argc, char **argv) {
  std::string path = default_golden("chat_golden.json");
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    if (a == "-v") g_verbose = true;
    else path = a;
  }
  json::Value golden;
  if (!load_golden(path, golden)) return 2;
  auto fmt = text::open_chat_format("qwen38");
  if (!check(fmt != nullptr, "open_chat_format(qwen38)")) return 1;
  {  // a tool result with images keeps its parts in order (found by Wrapzii for Muse, Niluthon/Xenithium 1fbb03ef)
    json::Value msgs;
    json::parse(R"([{"role":"user","content":"go"},{"role":"tool","tool_call_id":"t","content":[{"type":"text","text":"a"},{"type":"image_url","image_url":{"url":"u"}},{"type":"text","text":"b"},{"type":"image_url","image_url":{"url":"v"}}]}])", msgs);
    text::ChatOptions opt;
    opt.images = true;
    std::string out, err;
    const std::string pad = "<|vision_start|><|image_pad|><|vision_end|>";
    check(fmt->render(msgs, nullptr, opt, out, err) && out.find("a" + pad + "b" + pad) != std::string::npos, "tool images stay at their places: " + out + err);
  }

  const auto &render = golden.get_array("render")->arr;
  const auto &parser = golden.get_array("parser")->arr;
  for (const auto &c : render) render_case(*fmt, c);
  for (const auto &c : parser) parser_case(*fmt, c);
  g_no_tool_calls = false;
  recovery_cases(*fmt);

  // The bool overload is the schema-less form: same parse, arguments left as strings.
  {
    auto p = fmt->parser(true, true);
    std::vector<text::Delta> d;
    p->feed("r</think><tool_call><function=f><parameter=n>\n5\n</parameter></function></tool_call>", d);
    p->finish(d);
    check(d.size() == 3 && d[1].kind == text::Delta::tool_start && d[1].text == "f" &&
              d[2].text == "{\"n\": \"5\"}" && p->tool_calls() == 1,
          "parser(thinking, bool): untyped arguments");
  }

  // Inkling 2: the reply's thinking and text parts, the markers dropped, the same parse at every cut of the stream.
  {
    const auto ink = text::open_chat_format("inkling2");
    if (check(ink != nullptr, "open_chat_format(inkling2)")) {
      const std::string out =
          "<|message_model|><|content_thinking|>plan a<b<|end_message|><|message_model|><|content_text|>Hello <world><|end_message|>";
      bool same = true;
      for (size_t cut = 1; cut < out.size(); ++cut) {
        const Parsed r = run_parser(*ink, false, nullptr, out, {cut});
        same = same && r.reasoning == "plan a<b" && r.content == "Hello <world>";
      }
      check(same, "inkling2 parser: thinking and text parts at every cut");
    }
  }

  // Nanbeige4.3 (arch llama): its template's renders (the parser is the same as above).
  size_t nb_render = 0;
  {
    json::Value nb;
    auto fmt_nb = text::open_chat_format("llama");
    if (check(fmt_nb != nullptr, "open_chat_format(llama)") && load_golden(default_golden("chat_golden_nanbeige.json"), nb)) {
      const auto &r = nb.get_array("render")->arr;
      for (const auto &c : r) render_case(*fmt_nb, c);
      nb_render = r.size();
    } else {
      check(false, "chat_golden_nanbeige.json");
    }
  }

  // Recursive Flint (arch flint): its template's renders and its own (GLM-4.7-style) parser.
  size_t fl_render = 0, fl_parser = 0;
  {
    json::Value fl;
    auto fmt_fl = text::open_chat_format("flint");
    if (check(fmt_fl != nullptr, "open_chat_format(flint)") && load_golden(default_golden("chat_golden_flint.json"), fl)) {
      check(fmt_fl->exclude_tools_on_none(), "flint: tool_choice none renders no tools");
      const auto &r = fl.get_array("render")->arr;
      for (const auto &c : r) render_case(*fmt_fl, c);
      const auto &pc = fl.get_array("parser")->arr;
      for (const auto &c : pc) parser_case(*fmt_fl, c);
      fl_render = r.size(), fl_parser = pc.size();
    } else {
      check(false, "chat_golden_flint.json");
    }
  }

  // The upstream GLM-5.3 template always opens reasoning. The built-in format also
  // supports an explicit opt-out, which closes the block in the generation prompt.
  size_t glm_render = 0, glm_parser = 0;
  {
    json::Value gl;
    auto fmt_gl = text::open_chat_format("glm53");
    if (check(fmt_gl != nullptr, "open_chat_format(glm53)") && load_golden(default_golden("chat_golden_glm53.json"), gl)) {
      auto named = [](const json::Value &c, const std::string &prefix) {
        json::Value cc = c;
        cc.set("name", json::Value::string(prefix + *c.get_string("name")));
        return cc;
      };
      const auto &r = gl.get_array("render")->arr;
      for (const auto &c : r) {
        auto native = named(c, "glm53/");
        const auto *opts = c.get("options");
        const auto *enable = opts->get("enable_thinking");
        const auto *generate = opts->get("add_generation_prompt");
        if (enable && enable->is_bool() && !enable->b && generate && generate->b && c.get_string("prompt"))
          native.set("prompt", json::Value::string(*c.get_string("prompt") + "</think>"));
        render_case(*fmt_gl, native);
      }
      const auto &pc = gl.get_array("parser")->arr;
      for (const auto &c : pc) {
        auto native = named(c, "glm53/");
        const auto *enable = c.get("enable_thinking");
        if (enable && enable->is_bool() && !enable->b) native.set("thinking", json::Value::boolean(false));
        parser_case(*fmt_gl, native);
      }
      glm_render = r.size(), glm_parser = pc.size();
      std::string note;
      auto jf = text::open_chat_format("glm53", "", default_golden("glm53_chat_template.jinja"), &note);
      if (check(jf != nullptr, "jinja glm53: " + note)) {
        for (const auto &c : r) render_case(*jf, named(c, "jinja-glm53/"));
      }
    } else {
      check(false, "chat_golden_glm53.json");
    }
  }

  // DeepSeek-V4.1-Flash (arch deepseek41): the Jinja renderer over its template (tests/data/deepseek41_chat_template.jinja)
  // against llama.cpp's renders, and its DSML parser. It has no built-in renderer.
  size_t ds_render = 0, ds_parser = 0;
  {
    json::Value ds;
    auto fmt_ds = text::open_chat_format("deepseek41");
    if (check(fmt_ds != nullptr, "open_chat_format(deepseek41)") && load_golden(default_golden("chat_golden_deepseek41.json"), ds)) {
      auto named = [](const json::Value &c, const std::string &prefix) {
        json::Value cc = c;
        cc.set("name", json::Value::string(prefix + *c.get_string("name")));
        return cc;
      };
      const auto &r = ds.get_array("render")->arr;
      std::string note;
      auto jf = text::open_chat_format("deepseek41", "", default_golden("deepseek41_chat_template.jinja"), &note);
      if (check(jf != nullptr, "jinja deepseek41: " + note)) {
        for (const auto &c : r) render_case(*jf, named(c, "jinja-deepseek41/"));
      }
      const auto &pc = ds.get_array("parser")->arr;
      for (const auto &c : pc) parser_case(*fmt_ds, named(c, "deepseek41/"));
      ds_render = r.size(), ds_parser = pc.size();
    } else {
      check(false, "chat_golden_deepseek41.json");
    }
  }

  // Muse-Glimmer-1.5 (arch muse_glimmer): the Jinja renderer over its template against transformers' renders, and its
  // recipient / atem parser. It has no built-in renderer.
  size_t mg_render = 0, mg_parser = 0;
  {
    json::Value mg;
    auto fmt_mg = text::open_chat_format("muse_glimmer");
    if (check(fmt_mg != nullptr, "open_chat_format(muse_glimmer)") && load_golden(default_golden("chat_golden_muse_glimmer.json"), mg)) {
      auto named = [](const json::Value &c, const std::string &prefix) {
        json::Value cc = c;
        cc.set("name", json::Value::string(prefix + *c.get_string("name")));
        return cc;
      };
      const auto &r = mg.get_array("render")->arr;
      std::string note;
      auto jf = text::open_chat_format("muse_glimmer", "", default_golden("muse_glimmer_chat_template.jinja"), &note);
      if (check(jf != nullptr, "jinja muse_glimmer: " + note)) {
        for (const auto &c : r) {
          json::Value cc = named(c, "jinja-muse_glimmer/"), opts = *c.get("options");
          opts.set("bos_token", json::Value::string("<|begin_of_text|>"));  // from tokenizer_config.json when a folder is served
          cc.set("options", std::move(opts));
          render_case(*jf, cc);
        }
      }
      const auto &pc = mg.get_array("parser")->arr;
      for (const auto &c : pc) parser_case(*fmt_mg, named(c, "muse_glimmer/"));
      mg_render = r.size(), mg_parser = pc.size();
    } else {
      check(false, "chat_golden_muse_glimmer.json");
    }
  }

  // The Jinja renderer (text/jinja.hpp) over each checkpoint's own template against the same golden renders: the
  // interpreter's gate. A checkpoint that is not on this machine is skipped.
  size_t jinja_cases = 0;
  {
    const char *home = std::getenv("HOME");
    const std::string models = std::getenv("XENITHIUM_MODELS") ? std::getenv("XENITHIUM_MODELS") : std::string(home ? home : "") + "/models";
    const struct {
      const char *arch, *dir, *golden;
    } sets[] = {{"qwen38", "qwen38-w4a16", "chat_golden.json"},
                {"llama", "nanbeige43-33b-int4", "chat_golden_nanbeige.json"},
                {"flint", "flint-int4", "chat_golden_flint.json"},
                {"muse_glimmer", "Muse-Glimmer-1.5-30B-Uncensored", "chat_golden_muse_glimmer.json"}};
    for (const auto &st : sets) {
      const std::string dir = models + "/" + st.dir;
      std::ifstream probe(dir + "/tokenizer_config.json");
      if (!probe) {
        std::printf("chat: [SKIP] jinja %s: %s not present\n", st.arch, dir.c_str());
        continue;
      }
      std::string note;
      auto jf = text::open_chat_format(st.arch, dir, "jinja", &note);
      if (!check(jf != nullptr, std::string("jinja ") + st.arch + ": " + note)) continue;
      std::printf("chat: jinja %s: %s\n", st.arch, note.c_str());
      json::Value g;
      if (!load_golden(default_golden(st.golden), g)) continue;
      for (const auto &c : g.get_array("render")->arr) {
        json::Value cc = c;
        cc.set("name", json::Value::string(std::string("jinja-") + st.arch + "/" + *c.get_string("name")));
        render_case(*jf, cc);
        ++jinja_cases;
      }
    }
  }

  // Qwen4 (the arch-independent format of a qwen4_moe checkpoint); the tokenizer and the compatibility template come
  // from its folder: XENITHIUM_TOKENIZER_MODEL_QWEN4, else XENITHIUM_MODELS (~/models)/qwen4-35b-a3b-fp8 when present.
  Qwen4Counts q4;
  {
    json::Value g;
    const char *home = std::getenv("HOME");
    std::string model = std::getenv("XENITHIUM_TOKENIZER_MODEL_QWEN4") ? std::getenv("XENITHIUM_TOKENIZER_MODEL_QWEN4") : "";
    if (model.empty()) {
      const std::string d = (std::getenv("XENITHIUM_MODELS") ? std::string(std::getenv("XENITHIUM_MODELS")) : std::string(home ? home : "") + "/models") +
                            "/qwen4-35b-a3b-fp8";
      if (std::ifstream(d + "/config.json")) model = d;
    }
    if (load_golden(default_golden("chat_golden_qwen4.json"), g)) q4 = test_qwen4(g, model);
    else check(false, "chat_golden_qwen4.json");
  }

  // The letters of a mark in ordinary tokens are text in the reasoning, in an argument and in the content, for each format
  {
    json::Value tools;
    json::parse(R"([{"type":"function","function":{"name":"write","parameters":{"type":"object","properties":{"path":{"type":"string"},"content":{"type":"string"}}}}}])", tools);
    std::string all = "a";
    for (const auto *l : {&kMarks, &kDropped})
      for (const std::string &m : *l) all += " " + m;
    all += " b";
    struct Case { const char *format; std::string thought, call; };
    const std::string xml = "\n</think>\n\n<tool_call>\n<function=write>\n<parameter=path>\nx\n</parameter>\n<parameter=content>\n@QUOTED@\n</parameter>\n</function>\n</tool_call>";
    const Case cases[] = {
        {"qwen38", "", xml}, {"qwen4", "", xml},
        {"muse_glimmer", " to=self<|message|>", "<|eom|><|start|>assistant to=write<|message|><atem:function_calls>\n<atem:invoke name=\"write\">\n<atem:parameter name=\"path\">x</atem:parameter>\n<atem:parameter name=\"content\">@QUOTED@</atem:parameter>\n</atem:invoke>\n</atem:function_calls><|eom|>"},
        {"nemochonk", "[THINK]", "[/THINK][TOOL_CALLS]write[ARGS]{\"path\": \"x\", \"content\": \"@QUOTED@\"}"}};
    for (const Case &c : cases) {
      const auto f = text::open_chat_format(c.format);
      const std::string n = std::string("marks as text/") + c.format;
      check(!f->parser(true, true)->by_tokens({}), n + ": a vocabulary without the marks reads them as text");
      const auto call = run_tokens(*f, true, &tools, c.thought + "@QUOTED@" + c.call, all);
      const std::string args = "{\"path\": \"x\", \"content\": \"" + all + "\"}";
      if (!check(call && call->reasoning.starts_with(all) && call->reasoning.size() <= all.size() + 1 && call->calls.size() == 1 && call->calls[0].second == args, n + ": reasoning and argument") && call)
        std::printf("    %s\n", describe(*call).c_str());
      const bool muse = std::string_view(c.format) == "muse_glimmer", nemo = std::string_view(c.format) == "nemochonk";
      const auto said = run_tokens(*f, true, &tools, muse ? " to=user<|message|>@QUOTED@" : nemo ? "@QUOTED@" : "t</think>@QUOTED@", all);
      if (!check(said && said->content == all && said->calls.empty(), n + ": content") && said) std::printf("    %s\n", describe(*said).c_str());
    }
    // a whole call quoted in a file, in ordinary tokens
    const std::string quoted = "<tool_call>\n<function=write>\n<parameter=path>\ny\n</parameter>\n</function>\n</tool_call>";
    const auto q = run_tokens(*text::open_chat_format("qwen4"), true, &tools, "t" + xml, quoted);
    json::Value got;
    check(q && q->calls.size() == 1 && json::parse(q->calls[0].second, got) && *got.get_string("content") == quoted, "marks as text/qwen4: a quoted call in a file");
  }

  // Mistral v15 (nemochonk) reasoning + parallel tool-call parser and multi-turn rendering.
  {
    auto mf = text::make_chat_format(text::ChatTemplate::mistral_v15);
    json::Value tools;
    json::parse(R"([{"type":"function","function":{"name":"web_search","parameters":{"type":"object","properties":{"query":{"type":"string"},"limit":{"type":"integer"}}}}}])", tools);

    auto run_parse = [&](const std::string &raw, bool byte_by_byte, bool suppress, std::string &reas, std::string &cont,
                         std::vector<std::pair<std::string, std::string>> &calls) {
      reas.clear();
      cont.clear();
      calls.clear();
      auto p = suppress ? mf->parser_no_tool_calls(false) : mf->parser(false, &tools);
      std::vector<text::Delta> ds;
      if (byte_by_byte) {
        for (size_t i = 0; i < raw.size(); ++i) p->feed(std::string_view(raw).substr(i, 1), ds);
      } else {
        p->feed(raw, ds);
      }
      p->finish(ds);
      for (const auto &d : ds) {
        if (d.kind == text::Delta::reasoning) reas += d.text;
        else if (d.kind == text::Delta::content) cont += d.text;
        else if (d.kind == text::Delta::tool_start) calls.push_back({d.text, ""});
        else if (d.kind == text::Delta::tool_args && !calls.empty()) calls.back().second = d.text;
      }
    };

    const std::string multi =
        "[THINK]Need to search.[/THINK]"
        "[TOOL_CALLS]web_search[ARGS]{\"query\": \"q1\", \"limit\": 6}"
        "[TOOL_CALLS]web_search[ARGS]{\"query\": \"q2\", \"limit\": 6}";
    std::string r1, c1, r2, c2;
    std::vector<std::pair<std::string, std::string>> tc1, tc2;
    run_parse(multi, false, false, r1, c1, tc1);
    run_parse(multi, true, false, r2, c2, tc2);
    check(r1 == "Need to search." && c1.empty() && tc1.size() == 2 && tc1[0].first == "web_search" &&
              tc1[0].second == "{\"query\": \"q1\", \"limit\": 6}" && tc1[1].second == "{\"query\": \"q2\", \"limit\": 6}",
          "mistral_v15: parallel [TOOL_CALLS]name[ARGS]json");
    check(r1 == r2 && c1 == c2 && tc1 == tc2, "mistral_v15: streaming byte-by-byte == whole");

    // With [CALL_ID]
    run_parse("[TOOL_CALLS]web_search[CALL_ID]abc123[ARGS]{\"query\": \"id_test\", \"limit\": \"5\"}", true, false, r1, c1, tc1);
    check(tc1.size() == 1 && tc1[0].first == "web_search" && tc1[0].second == "{\"query\": \"id_test\", \"limit\": 5}",
          "mistral_v15: [CALL_ID] + schema int coercion");

    // Legacy JSON array format
    run_parse("[TOOL_CALLS][{\"name\": \"web_search\", \"arguments\": {\"query\": \"legacy\"}}]", true, false, r1, c1, tc1);
    check(tc1.size() == 1 && tc1[0].first == "web_search" && tc1[0].second == "{\"query\": \"legacy\"}",
          "mistral_v15: legacy JSON array fallback");

    // Suppressed (tool_choice none)
    run_parse("Hello[TOOL_CALLS]web_search[ARGS]{\"query\": \"x\"}", true, true, r1, c1, tc1);
    check(tc1.empty() && c1 == "Hello", "mistral_v15: tool_choice none drops calls");

    // The prompts of mistral-common 1.13.1 (tekken v15) for OpenAI chats: tools, calls, results, thoughts, messages in a row, images
    std::ifstream in(default_golden("chat_golden_nemochonk.json"));
    const std::string raw((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    json::Value cases;
    check(json::parse(raw, cases) && cases.is_array() && !cases.arr.empty(), "chat_golden_nemochonk.json");
    for (const json::Value &c : cases.arr) {
      std::string rendered, rerr;
      text::ChatOptions opt;
      opt.reasoning_effort = c.get("reasoning_effort");
      opt.images = true;
      const bool same = mf->render(*c.get("messages"), c.get("tools"), opt, rendered, rerr) && rendered == *c.get_string("prompt");
      check(same, "mistral_v15: " + *c.get_string("name"));
      if (!same) std::printf("  want %s\n  got  %s %s\n", c.get_string("prompt")->c_str(), rendered.c_str(), rerr.c_str());
    }
  }

  std::printf("chat: %zu render cases, %zu parser cases, %d leading-whitespace deviations; nanbeige43 %zu render cases; flint %zu render, %zu parser; "
              "glm53 %zu render (+ jinja), %zu parser; deepseek41 %zu jinja render, %zu parser; muse_glimmer %zu jinja render, %zu parser; jinja %zu render cases\n",
              render.size(), parser.size(), g_deviations, nb_render, fl_render, fl_parser, glm_render, glm_parser, ds_render, ds_parser,
              mg_render, mg_parser, jinja_cases);
  std::printf("chat: %d tool-call recovery cases\n", g_recovery);
  std::printf("chat: qwen4 %zu render cases (%zu with ids), %zu parser cases; its Jinja template %zu of %zu renders identical\n", q4.render, q4.ids,
              q4.parser, q4.jinja_same, q4.jinja);
  std::printf("chat: %d checks, %d failed\n", g_checks, g_failures);
  return g_failures ? 1 : 0;
}
