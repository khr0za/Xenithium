// Changed by khr0za.
// Host-only gate for the settings catalog (src/settings): every entry unique, bound to its own serve::Options field and
// round-tripping its default; every Options field bound or listed as a command; the descriptions' layout; listed() for
// hidden settings; the rules (each kind holds, fires, is skipped on an unused key; every rule names catalog keys); the
// snapshot file (defaults, ranges, the keys each arch reads) and the tables of docs/server-env.md equal to what the
// catalog generates; the environment reads (std::getenv only in util/env.hpp, every XEN_ name read a setting, its helper
// fitting the setting's kind and its fallback the stated default); settings files read without a shell; the resolver's
// layers in a scratch project folder.
#include <algorithm>
#include <array>
#include <cctype>
#include <charconv>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <optional>
#include <regex>
#include <set>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

#include <unistd.h>

#include "xenithium/arch/qwen35/settings.hpp"
#include "xenithium/arch/qwen38/settings.hpp"
#include "xenithium/model/arch.hpp"
#include "xenithium/serve/options.hpp"
#include "xenithium/serve/tp_split.hpp"
#include "xenithium/settings/catalog.hpp"
#include "xenithium/settings/check.hpp"
#include "xenithium/settings/docs.hpp"
#include "xenithium/settings/env_file.hpp"
#include "xenithium/settings/profile.hpp"
#include "xenithium/settings/render.hpp"
#include "xenithium/settings/resolve.hpp"
#include "xenithium/settings/state_dir.hpp"

namespace st = xenithium::settings;
namespace serve = xenithium::serve;

namespace {

int g_failures = 0;
void expect(bool ok, const std::string &what) {
  std::printf("[%s] %s\n", ok ? "PASS" : "FAIL", what.c_str());
  if (!ok) ++g_failures;
}
bool has(std::string_view hay, std::string_view needle) { return hay.find(needle) != std::string_view::npos; }

// ---- the aggregate arity probe: how many initialisers serve::Options takes (its field count) ----
struct AnyField {
  template <class T>
  operator T() const;  // unevaluated only
};
template <class T, class... A>
concept BraceInit = requires { T{std::declval<A>()...}; };
template <class T, class... A>
consteval std::size_t arity() {
  if constexpr (BraceInit<T, A..., AnyField>) return arity<T, A..., AnyField>();
  else return sizeof...(A);
}

// serve::Options fields that are commands, not settings (a mode of the run, not a value to resolve)
constexpr std::size_t kCommandFields = 1;  // plan (--plan)

bool kind_fits_field(st::Kind k, st::FieldType t) {
  using K = st::Kind;
  using F = st::FieldType;
  switch (k) {
    case K::integer: return t == F::int32 || t == F::int64 || t == F::text;  // text: the sampling defaults (empty = the checkpoint's)
    case K::real: return t == F::real || t == F::text;
    case K::toggle: return t == F::boolean || t == F::int32;
    case K::choice: return t == F::text || t == F::int32;
    case K::path:
    case K::text:
    case K::int_list:
    case K::choice_list: return t == F::text;
  }
  return false;
}

void test_entries() {
  const st::Catalog &cat = st::catalog();
  std::set<std::string_view> ids;
  std::string dup, unbound_flag, bad_default, bad_kind, bad_choice_default, no_brief;
  for (const st::Setting &s : cat.all()) {
    if (!ids.insert(s.id()).second) dup += std::string(s.id()) + " ";
    if (s.delivery == st::Delivery::flag && !s.bound()) unbound_flag += std::string(s.id()) + " ";
    if (s.brief.empty()) no_brief += std::string(s.id()) + " ";
    if (!s.bound()) continue;
    if (!kind_fits_field(s.kind, s.bind.type)) bad_kind += std::string(s.id()) + " ";
    // the field's initialiser formats and parses back to itself
    serve::Options o;
    const std::string d = s.bind.get(o);
    serve::Options p;
    if (!s.bind.set(p, d) || s.bind.get(p) != d) bad_default += std::string(s.id()) + "=" + d + " ";
    if (s.kind == st::Kind::choice) {
      const std::string def = cat.default_of(s);
      if (std::none_of(s.bounds.choices.begin(), s.bounds.choices.end(), [&](const st::Choice &c) { return c.value == def; }))
        bad_choice_default += std::string(s.id()) + " ";
    }
  }
  expect(dup.empty(), "every setting id is unique (" + dup + ")");
  expect(unbound_flag.empty(), "every flag entry is bound to a serve::Options field (" + unbound_flag + ")");
  expect(bad_default.empty(), "every bound field's default formats and parses back to itself (" + bad_default + ")");
  expect(bad_kind.empty(), "every entry's kind fits its field's type (" + bad_kind + ")");
  expect(bad_choice_default.empty(), "every choice default is one of its choices (" + bad_choice_default + ")");
  expect(no_brief.empty(), "every setting has a description (" + no_brief + ")");

  // Two keys may bind one field (the two card keys of the two runtimes), so the gate counts the fields, not the entries.
  std::set<const void *> fields;
  const serve::Options probe;
  for (const st::Setting &s : cat.all())
    if (s.bound()) fields.insert(s.bind.field(probe));
  constexpr std::size_t n = arity<serve::Options>();
  expect(fields.size() + kCommandFields == n,
         "every serve::Options field has a catalog entry (" + std::to_string(fields.size()) + " bound + " + std::to_string(kCommandFields) +
             " command = " + std::to_string(n) + " fields)");

  std::set<std::string_view> flags;
  std::string dup_flag;
  for (const st::Setting &s : cat.all())
    if (!s.flag.empty() && !flags.insert(s.flag).second && s.flag != "--tp" && s.flag != "--card") dup_flag += std::string(s.flag) + " ";
  expect(dup_flag.empty(), "every flag names one field (the card keys of the two runtimes share --tp / --card) (" + dup_flag + ")");
  expect(cat.find("XEN_SLOTS") && cat.find_flag("--slots") == cat.find("XEN_SLOTS") && cat.find("--stub-step-ms") && !cat.find("XEN_NOPE"),
         "find by key, by flag, a flag-only entry by its flag");
  expect(cat.default_of(*cat.find("XEN_CONTEXT")) == "262144" && cat.default_of(*cat.find("XEN_HOT_RANK")) == "auto" &&
             cat.default_of(*cat.find("XEN_HOT")).empty() && cat.default_of(*cat.find("XEN_KV_POOL_TOKENS")) == "auto" &&
             cat.default_of(*cat.find("XEN_RESERVE")) == "0.25",
         "defaults: the field's initialiser, or the entry's word");
}

void test_parse() {
  const st::Catalog &cat = st::catalog();
  serve::Options o;
  const st::Setting &slots = *cat.find("XEN_SLOTS"), &stall = *cat.find("XEN_PREFILL_STALL_MS"), &graphs = *cat.find("XEN_GRAPHS"),
                    &pool = *cat.find("XEN_KV_POOL_TOKENS");
  expect(!slots.bind.set(o, "abc") && !slots.bind.set(o, "12x") && !slots.bind.set(o, "") && !slots.bind.set(o, "99999999999"),
         "strict parse: a number is the whole text and fits the field");
  expect(!stall.bind.set(o, "abc") && stall.bind.set(o, "2.5") && o.prefill_stall_ms == 2.5 && !stall.bind.set(o, "inf"), "strict parse: reals");
  expect(!graphs.bind.set(o, "2") && graphs.bind.set(o, "0") && !o.graphs, "strict parse: a toggle is 0 or 1");
  expect(pool.bind.set(o, "auto") && o.kv_pool_tokens == -1 && pool.bind.set(o, "4096") && o.kv_pool_tokens == 4096 && pool.bind.get(o) == "4096",
         "the KV pool's auto word round-trips");
  serve::Options a;
  const auto bad = st::apply({{"XEN_SLOTS", "8"}, {"XEN_KV", "bf16"}, {"XEN_PORT", "x"}, {"XEN_UNKNOWN", "1"}}, a);
  expect(a.slots == 8 && a.kv == "bf16" && bad == std::vector<std::string>{"XEN_PORT"}, "apply: values through the bindings, a bad one named");
  const st::Setting &emu = *cat.find("XEN_EMU_CARD");
  const auto refusal = [&emu](std::string_view value) {
    const std::optional<st::Finding> f = st::check_value(emu, value);
    return f ? f->message : std::string();
  };
  expect(emu.kind == st::Kind::choice_list && refusal("off").empty() && refusal("b60").empty() && refusal("off,b60").empty() &&
             refusal("b70,b60,off,b50").empty(),
         "a choice list: one value of the closed list, or several separated by commas");
  expect(has(refusal("b580"), "each one of off, b70, b65, b60, b50") && !refusal("off,b580").empty() && !refusal("off,,b60").empty() &&
             !refusal("off,b60,").empty() && !refusal("off, b60").empty(),
         "a choice list: a value outside the list, an empty item and a space are refused, naming the list (" + refusal("b580") + ")");
}

// The descriptions' layout (the launcher's help panel draws it): code spans closed per paragraph, every word choice of a
// closed list named, a setting the memory plan reads says what it does to memory, no measured results.
void test_briefs() {
  std::string bad_ticks, no_value, no_kv, speeds;
  for (const st::Setting &s : st::catalog().all()) {
    const std::string_view b = s.brief;
    size_t p0 = 0;
    while (p0 <= b.size()) {
      const size_t nl = b.find('\n', p0);
      const std::string_view para = b.substr(p0, nl == std::string_view::npos ? std::string_view::npos : nl - p0);
      if (std::count(para.begin(), para.end(), '`') % 2) bad_ticks += std::string(s.id()) + " ";
      if (nl == std::string_view::npos) break;
      p0 = nl + 1;
    }
    if (s.kind == st::Kind::choice || s.kind == st::Kind::choice_list)
      for (const st::Choice &c : s.bounds.choices)
        if (!c.value.empty() && !std::isdigit(static_cast<unsigned char>(c.value[0])) && !has(b, "`" + std::string(c.value) + "`"))
          no_value += std::string(s.id()) + "=" + std::string(c.value) + " ";
    if (s.moves_memory && s.key != "XEN_MODEL" && !has(b, "KV") && !has(b, "VRAM") && !has(b, "RAM") && !has(b, "memory")) no_kv += std::string(s.id()) + " ";
    for (const char *w : {"tok/s", "ms per step", "ms per token", "% faster", "% slower", "% tok", "Measured", "\nGain", "\nCost", "KL 0."})
      if (has(b, w)) speeds += std::string(s.id()) + " ";
  }
  expect(bad_ticks.empty(), "descriptions: every code span closes in its paragraph (" + bad_ticks + ")");
  expect(no_value.empty(), "descriptions: every choice of a closed list has its line (" + no_value + ")");
  expect(no_kv.empty(), "descriptions: a setting that moves memory says so (" + no_kv + ")");
  expect(speeds.empty(), "descriptions: what a setting gives and takes, without measured results (" + speeds + ")");
}

void test_listed() {
  const st::Catalog &cat = st::catalog();
  const st::Setting *hidden = cat.find("--stub-step-ms"), *shown = cat.find("XEN_SLOTS");
  expect(hidden && hidden->hidden && shown && !shown->hidden, "the stub's flags are hidden entries, the slots are not");
  if (!hidden || !shown) return;
  const st::Values defaults = cat.defaults();
  st::Values changed = defaults;
  changed[std::string(hidden->id())] = "5";
  st::Report named;
  named.findings.push_back({.rule = "value.range", .keys = {std::string(hidden->id())}, .message = "between 0 and 1"});
  expect(st::listed(*shown, defaults, {}, {}), "listed: a setting that is not hidden is listed");
  expect(!st::listed(*hidden, defaults, {}, {}), "listed: a hidden setting at its default is not listed");
  expect(st::listed(*hidden, defaults, {}, {.show_hidden = true}), "listed: a hidden setting is listed when hidden ones are asked for");
  expect(st::listed(*hidden, changed, {}, {}), "listed: a hidden setting with a changed value is listed");
  expect(st::listed(*hidden, defaults, named, {}), "listed: a hidden setting a finding names is listed");
}


// ---- rules ----

const st::Finding *finding(const st::Report &r, std::string_view rule) {
  for (const st::Finding &f : r.findings)
    if (f.rule == rule) return &f;
  return nullptr;
}

const st::Finding *finding_on(const st::Report &r, std::string_view key) {
  for (const st::Finding &f : r.findings)
    if (!f.keys.empty() && f.keys.front() == key) return &f;
  return nullptr;
}

st::Report check_on(std::string_view arch, const st::Values &values) {
  const st::Profile p = xenithium::model::arch_settings(arch);
  return st::check({.values = values, .profile = p});
}

std::string unused_on(std::string_view arch, std::string_view key, const st::Values &values) {
  return st::unused_reason(*st::catalog().find(key), values, xenithium::model::arch_settings(arch));
}

void test_rule_tables() {
  std::string bad_key, dup_id;
  for (const st::Profile &p : xenithium::model::arch_profiles()) {
    std::set<std::string_view> ids;
    for (const auto *rules : {&p.rules, &st::generic_rules()})
      for (const st::Rule &r : *rules) {
        if (rules == &p.rules && !ids.insert(r.id).second) dup_id += std::string(p.arch) + ":" + std::string(r.id) + " ";
        for (const std::string_view k : r.keys)
          if (!st::catalog().find(k)) bad_key += std::string(r.id) + ":" + std::string(k) + " ";
      }
    for (const st::Narrow &n : p.narrow)
      if (!st::catalog().find(n.key)) bad_key += std::string(p.arch) + ":" + std::string(n.key) + " ";
    for (const st::Unread &u : p.refuses_unread)
      if (!st::catalog().find(u.key)) bad_key += std::string(p.arch) + ":" + std::string(u.key) + " ";
  }
  expect(bad_key.empty(), "every key a rule, narrowing or Unread line names is a catalog key " + bad_key);
  expect(dup_id.empty(), "rule ids are unique within an arch's profile " + dup_id);
}

void test_needs() {
  expect(unused_on("qwen35", "XEN_QUEUE_AGING", {{"XEN_QUEUE_POLICY", "fifo"}}) == "only with queue policy sjf", "needs: unmet greys the setting with its why");
  expect(unused_on("qwen35", "XEN_QUEUE_AGING", {{"XEN_QUEUE_POLICY", "sjf"}}).empty(), "needs: met, the setting is used");
  expect(unused_on("qwen35", "XEN_HOT", {}) == "ignored for qwen35", "needs: a capability the arch lacks comes first");
  expect(unused_on("qwen38", "XEN_HOT", {}).empty(), "needs: the arch with the capability reads it");
  expect(unused_on("qwen38", "XEN_KV", {{"XEN_STUB", "1"}}) == "not used by the stub engine", "needs: the stub engine reads a few settings only");
  expect(unused_on("", "XEN_HOT", {}).empty(), "needs: the open profile reads every setting");
  expect(unused_on("qwen35", "XEN_CARD", {{"XEN_TP", "2"}}).empty() && unused_on("qwen38", "XEN_Q38_CARD", {{"XEN_Q38_TP", "2"}}).empty() &&
             !unused_on("qwen38", "XEN_Q38_CARD", {{"XEN_Q38_TP", "4"}}).empty() && !unused_on("inkling2", "XEN_Q38_CARD", {{"XEN_Q38_TP", "2"}}).empty(),
         "the card setting: read at TP2 (the pair's first card) but for inkling2, not at TP4");
  const st::Values launched = st::launch_values({{"XEN_QUEUE_POLICY", "fifo"}, {"XEN_QUEUE_AGING", "99"}}, xenithium::model::arch_settings("qwen35"));
  expect(launched.at("XEN_QUEUE_AGING") == st::catalog().default_of(*st::catalog().find("XEN_QUEUE_AGING")),
         "launch_values: an unused setting is launched at its default");
}

void test_refuses_and_warns() {
  expect(finding(check_on("qwen38", {{"XEN_STEP_ROWS", "8"}, {"XEN_SLOTS", "9"}}), "step-rows.eight-holds-eight"), "refuses: fires when it holds");
  expect(!finding(check_on("qwen38", {{"XEN_STEP_ROWS", "8"}, {"XEN_SLOTS", "8"}}), "step-rows.eight-holds-eight"), "refuses: quiet when it does not");
  const st::Values owner = {{"XEN_PREFILL_OWNER_ROWS", "1"}, {"XEN_PREFILL_FETCH", "96"}};
  st::Values two = owner, four = owner;
  two["XEN_Q38_TP"] = "2", four["XEN_Q38_TP"] = "4";
  expect(finding(check_on("qwen38", two), "prefill-owner-rows.no-fetch"), "refuses: owner rows with the expert fetch at TP2");
  expect(!finding(check_on("qwen38", four), "prefill-owner-rows.no-fetch"), "refuses: skipped while one of its keys is unused (owner rows at TP4)");
  const st::Finding *steer_two = finding(check_on("qwen38", {{"XEN_STEERING", "b.ocast"}, {"XEN_Q38_TP", "2"}}), "steering.one-card");
  expect(steer_two && steer_two->severity == st::Severity::error && steer_two->value == "2",
         "refuses: activation steering on two cards, naming the cards given");
  expect(!finding(check_on("qwen38", {{"XEN_STEERING", "b.ocast"}, {"XEN_Q38_TP", "1"}}), "steering.one-card"), "refuses: activation steering on one card runs");
  const st::Report low_port = check_on("qwen38", {{"XEN_PORT", "80"}});
  const st::Finding *port = finding(low_port, "port.privileged");
  expect(port && port->severity == st::Severity::warning, "warns: a warning, not an error");
  expect(!finding(check_on("qwen38", {{"XEN_PORT", "1.5"}}), "port.privileged"), "a number condition reads an integer setting as a whole number");
  const st::Finding *no_admin = finding(check_on("qwen38", {{"XEN_LOOPBACK_ADMIN", "0"}}), "loopback-admin.no-token");
  expect(no_admin && no_admin->severity == st::Severity::warning, "warns: loopback admins off with no admin token leaves no admin");
  expect(!finding(check_on("qwen38", {{"XEN_LOOPBACK_ADMIN", "0"}, {"XEN_ADMIN_TOKEN", "a-token-of-sixteen+"}}), "loopback-admin.no-token") &&
             !finding(check_on("qwen38", {}), "loopback-admin.no-token"),
         "warns: quiet with the token, and at the defaults");
  const st::Finding *weak = finding(check_on("qwen38", {{"XEN_ADMIN_TOKEN", "admin"}}), "admin-token.weak");
  expect(weak && weak->severity == st::Severity::error && weak->value.empty() && weak->message.find("16") != std::string::npos,
         "refuses: a weak admin token (5 characters), saying why without repeating the token");
  expect(!finding(check_on("qwen38", {{"XEN_ADMIN_TOKEN", "a-token-of-sixteen+"}}), "admin-token.weak") && !finding(check_on("qwen38", {}), "admin-token.weak"),
         "refuses: quiet for a token the console would take, and for none");
}

void test_unsupported() {
  const st::Report xmx = check_on("qwen38", {{"XEN_QSA_PREFILL", "xmx"}, {"XEN_KV", "bf16"}});
  const st::Finding *f = finding(xmx, "unused.qsa-prefill.xmx-needs-int8-kv");
  expect(f && f->severity == st::Severity::error, "unsupported refused: a greyed value the server refuses is an error");
  for (const char *kv : {"int8", "int8-v4"})
    for (const char *kernel : {"xmx", "simd"})
      expect(!finding(check_on("qwen38", {{"XEN_QSA_PREFILL", kernel}, {"XEN_KV", kv}}), "unused.qsa-prefill.xmx-needs-int8-kv"),
             "the prompt attention's kernel is a choice on both int8 KV formats");
  for (const char *kv : {"int8", "bf16"}) {
    constexpr std::string_view kRule = "unused.kv-v4-centre.needs-int8-v4";
    expect(!finding(check_on("qwen38", {{"XEN_KV", kv}}), kRule), "the int8-v4 V centring's default is quiet with another KV");
    const st::Report off = check_on("qwen38", {{"XEN_KV_V4_CENTRE", "0"}, {"XEN_KV", kv}});
    const st::Finding *c = finding(off, kRule);
    expect(c && c->severity == st::Severity::unused, "the int8-v4 V centring switched off is not used with another KV, never refused");
  }
  expect(!finding(check_on("qwen38", {{"XEN_KV_V4_CENTRE", "0"}, {"XEN_KV", "int8-v4"}}), "unused.kv-v4-centre.needs-int8-v4"),
         "the int8-v4 V centring is read with the int8-v4 KV");
  const st::Report dense = check_on("qwen35", {{"XEN_KV_V4_CENTRE", "0"}, {"XEN_KV", "int8-v4"}});
  const st::Finding *d = finding(dense, "unused.qwen35");
  expect(d && d->severity == st::Severity::unused, "the int8-v4 V centring is qwen38's: the dense 27B does not read it");
  const st::Report foreign = check_on("qwen38", {{"XEN_ATTN_SELECT", "512"}});
  const st::Finding *g = finding(foreign, "unused.qwen38");
  expect(g && g->severity == st::Severity::unused, "unsupported ignored: a value the arch does not read is said, not refused");
  const st::Report unread = check_on("llama", {{"XEN_ATTN_SELECT", "512"}});
  const st::Finding *h = finding(unread, "unused.llama");
  expect(h && h->severity == st::Severity::error, "an arch's Unread line refuses a value it does not read");
  const st::Report nine = check_on("llama", {{"XEN_SLOTS", "9"}});
  const st::Finding *slots = finding_on(nine, "XEN_SLOTS");
  expect(slots && slots->message == "between 1 and 8", "an arch's narrower range: llama runs at most 8 slots");
  expect(!finding_on(check_on("muse_glimmer", {{"XEN_SLOTS", "16"}}), "XEN_SLOTS"), "muse_glimmer runs 16 slots, although it takes llama's narrower ranges");
  const st::Report zero = check_on("llama", {{"XEN_SLOTS", "0"}});
  const st::Finding *slots0 = finding_on(zero, "XEN_SLOTS");
  expect(slots0 && slots0->message == "between 1 and 8", "a value off the catalog's range shows the arch's range");
}

// XEN_TP_SPLIT: the value's forms (one parser, serve/tp_split.hpp), the default, and who refuses what.
void test_tp_split() {
  using xenithium::serve::TpSplit;
  namespace serve = xenithium::serve;
  const st::Setting *s = st::catalog().find("XEN_TP_SPLIT");
  expect(s && s->flag == "--tp-split" && s->output == st::Output::numerics && s->moves_memory && st::catalog().default_of(*s) == "even",
         "XEN_TP_SPLIT: a numerics setting the memory plan reads, default even");
  expect(xenithium::serve::Options{}.tp_split == "even", "the option's initialiser is the default: even");
  const std::optional<TpSplit> even = serve::parse_tp_split("even"), by_part = serve::parse_tp_split("auto"), weights = serve::parse_tp_split("4:3");
  const std::array<uint32_t, 2> four_to_three = {4, 3};
  expect(even && even->mode == TpSplit::Mode::even && by_part && by_part->mode == TpSplit::Mode::by_part && weights &&
             weights->mode == TpSplit::Mode::weights && weights->weights == four_to_three,
         "parse: even, auto and A:B");
  for (const std::string_view bad : {"", "Even", "3", "3:", ":2", "0:1", "1:0", "03:2", "3:2:1", "3 : 2", "-3:2", "65536:1", "1.5:1", "8GiB:6GiB", "auto:1"})
    expect(!serve::parse_tp_split(bad), "parse: \"" + std::string(bad) + "\" is none of the forms");
  // the settings check: quiet at the default and for every form, the form's refusal otherwise
  for (const char *good : {"even", "auto", "4:3", "1:1", "65535:1"})
    expect(!finding_on(check_on("qwen38", {{"XEN_TP_SPLIT", good}, {"XEN_Q38_TP", "2"}}), "XEN_TP_SPLIT"), std::string("qwen38 on two cards takes ") + good);
  expect(!finding_on(check_on("qwen38", {}), "XEN_TP_SPLIT"), "quiet at the defaults");
  const st::Report malformed = check_on("qwen38", {{"XEN_TP_SPLIT", "4/3"}, {"XEN_Q38_TP", "2"}});
  const st::Finding *form = finding(malformed, "tp-split.form");
  expect(form && form->severity == st::Severity::error && form->value == "4/3" && form->message == serve::kTpSplitForms,
         "a value of no form is refused with the forms it takes");
  // one and four cards take even only
  for (const char *cards : {"1", "4"})
    for (const char *split : {"auto", "3:2"}) {
      const st::Report r = check_on("qwen38", {{"XEN_TP_SPLIT", split}, {"XEN_Q38_TP", cards}});
      const st::Finding *f = finding(r, "tp-split.two-cards");
      expect(f && f->severity == st::Severity::error && f->message.find("built for two cards") != std::string::npos &&
                 f->message.find("XEN_TP_SPLIT even") != std::string::npos,
             std::string("qwen38 on ") + cards + " card(s) refuses " + split + " and names the fix");
    }
  expect(!finding_on(check_on("qwen38", {{"XEN_TP_SPLIT", "even"}, {"XEN_Q38_TP", "4"}}), "XEN_TP_SPLIT") &&
             !finding_on(check_on("qwen38", {{"XEN_TP_SPLIT", "even"}, {"XEN_Q38_TP", "1"}}), "XEN_TP_SPLIT"),
         "even is taken on one and four cards");
  // the dense 27B takes every form on two cards (its MLP's columns follow it) and even only on one
  for (const char *good : {"even", "auto", "4:3", "84:52"}) {
    expect(!finding_on(check_on("qwen35", {{"XEN_TP_SPLIT", good}, {"XEN_TP", "2"}}), "XEN_TP_SPLIT"), std::string("qwen35 on two cards takes ") + good);
    expect(!finding_on(check_on("qwen35", {{"XEN_TP_SPLIT", good}}), "XEN_TP_SPLIT"), std::string("qwen35 at the default card count takes ") + good);
  }
  for (const char *split : {"auto", "3:2"}) {
    const st::Report r = check_on("qwen35", {{"XEN_TP_SPLIT", split}, {"XEN_TP", "1"}});
    const st::Finding *f = finding(r, "tp-split.mlp-two-cards");
    expect(f && f->severity == st::Severity::error && f->message.find("built for two cards") != std::string::npos &&
               f->message.find("XEN_TP_SPLIT even, or XEN_TP 2") != std::string::npos,
           std::string("qwen35 on one card refuses ") + split + " and names the fix");
  }
  expect(!finding_on(check_on("qwen35", {{"XEN_TP_SPLIT", "even"}, {"XEN_TP", "1"}}), "XEN_TP_SPLIT"), "qwen35 on one card takes even");
  // four cards: nemochonk's, refused by the other archs of the same setting; one card: refused by nemochonk
  expect(!finding_on(check_on("nemochonk", {{"XEN_TP", "4"}}), "XEN_TP") && !finding_on(check_on("nemochonk", {{"XEN_TP", "2"}}), "XEN_TP") &&
             finding_on(check_on("nemochonk", {{"XEN_TP", "1"}}), "XEN_TP"),
         "nemochonk runs on two or four cards");
  for (const char *arch : {"qwen35", "llama", "flint"})
    expect(finding_on(check_on(arch, {{"XEN_TP", "4"}}), "XEN_TP") && !finding_on(check_on(arch, {{"XEN_TP", "1"}}), "XEN_TP"),
           std::string(arch) + " refuses four cards");
  const st::Report malformed35 = check_on("qwen35", {{"XEN_TP_SPLIT", "nonsense"}});
  expect(finding(malformed35, "tp-split.form") != nullptr, "qwen35 refuses a value of no form with the forms it takes");
  // the archs of that runtime without an uneven split refuse any value but even, saying what it takes
  for (const char *arch : {"llama", "flint"}) {
    for (const char *split : {"auto", "3:2", "nonsense"}) {
      const st::Report r = check_on(arch, {{"XEN_TP_SPLIT", split}});
      const st::Finding *f = finding_on(r, "XEN_TP_SPLIT");
      expect(f && f->severity == st::Severity::error && f->rule == "unused." + std::string(arch) && f->message.find("set XEN_TP_SPLIT even") != std::string::npos &&
                 f->message.find("splits every matrix evenly") != std::string::npos,
             std::string(arch) + " refuses XEN_TP_SPLIT " + split + ": even only");
    }
    expect(!finding_on(check_on(arch, {{"XEN_TP_SPLIT", "even"}}), "XEN_TP_SPLIT"), std::string(arch) + " takes even");
  }
  // the backends' own refusals (an uneven table against the checkpoint and the options) are declared for the docs
  const st::Rule &declared = xenithium::arch::qwen38::backend_rule(xenithium::arch::qwen38::BackendRule::tp_split);
  expect(declared.id == "tp-split.uneven-experts" && declared.backend_checked && declared.keys.front() == "XEN_TP_SPLIT",
         "the backend's uneven-split refusal is a declared rule");
  const st::Rule &declared_mlp = xenithium::arch::qwen35::backend_rule(xenithium::arch::qwen35::BackendRule::tp_split);
  expect(declared_mlp.id == "tp-split.uneven-mlp" && declared_mlp.backend_checked && declared_mlp.keys.front() == "XEN_TP_SPLIT",
         "the dense runtime's uneven-split refusal is a declared rule");
}

void test_unread_flags() {
  const st::Values values = {{"XEN_ATTN_SELECT", "512"}, {"XEN_DECODE_ATTN", "fast"}, {"XEN_SLOTS", "4"}};
  const std::vector<std::string> given = {"XEN_ATTN_SELECT", "XEN_SLOTS"};
  const st::Report r = st::check({.values = values, .profile = xenithium::model::arch_settings("qwen38"), .command_line = given});
  const st::Finding *f = finding(r, "unread.command-line");
  expect(f && f->severity == st::Severity::error && f->keys == std::vector<std::string>{"XEN_ATTN_SELECT"},
         "a flag the arch does not read is refused when the command line sets it");
  const st::Finding *d = finding_on(r, "XEN_DECODE_ATTN");
  expect(d && d->severity == st::Severity::unused, "the same kind of value from a file is warned of, not refused");
  const st::Report open = st::check({.values = values, .profile = xenithium::model::arch_settings(""), .command_line = given});
  expect(!finding(open, "unread.command-line"), "no model: every setting is read, no flag refused");
}

// glm53 and deepseek41 read the MoE runtime's cards (XEN_Q38_TP): their four-card launches (core5) pass the check, and
// TP4 stays refused for the dense runtime (XEN_TP: 2 / 1).
void test_moe_gguf_launch() {
  for (const char *arch : {"glm53", "deepseek41"}) {
    st::Values values = {{"XEN_Q38_TP", "4"}, {"XEN_SLOTS", "4"}, {"XEN_MOE_CPU_THREADS", "16"}};
    if (std::string_view(arch) == "glm53") values["XEN_MTP"] = "self";
    const std::vector<std::string> given = {"XEN_Q38_TP", "XEN_SLOTS", "XEN_MOE_CPU_THREADS"};
    const st::Report r = st::check({.values = values, .profile = xenithium::model::arch_settings(arch), .command_line = given});
    std::string bad;
    for (const st::Finding &f : r.findings)
      if (f.severity == st::Severity::error && !f.keys.empty() && values.count(f.keys.front())) bad += " " + f.headline(f.keys.front());
    expect(bad.empty(), std::string(arch) + ": --tp 4 --slots 4 --moe-cpu-threads 16 (glm53: --mtp self) pass the check" + bad);
  }
  const st::Report dense = st::check({.values = {{"XEN_TP", "4"}}, .profile = xenithium::model::arch_settings("qwen35")});
  const st::Finding *tp = finding_on(dense, "XEN_TP");
  expect(tp && tp->severity == st::Severity::error, "qwen35: --tp 4 is refused (the dense runtime runs on one or two cards)");
}

void test_flag_spelling() {
  const st::Report r = st::check({.values = {{"XEN_STEP_ROWS", "8"}, {"XEN_SLOTS", "9"}},
                                  .profile = xenithium::model::arch_settings("qwen38"),
                                  .spelling = st::Spelling::flag});
  const st::Finding *f = finding(r, "step-rows.eight-holds-eight");
  expect(f && st::headline_of(*f, st::Spelling::flag) == "--step-rows 8: 8-row steps hold at most 8 streams: --slots 1..8",
         "a command line's finding names the flags");
}

void test_snapshot() {
  std::ifstream f("tests/data/settings_catalog.json", std::ios::binary);
  std::stringstream ss;
  ss << f.rdbuf();
  expect(f.good() && ss.str() == st::snapshot_json(xenithium::model::arch_profiles()),
         "tests/data/settings_catalog.json is what the catalog generates (build/blueshift-settings snapshot --write; review the diff)");
}

// The settings' part of the KV store's layout: what can change a stored byte changes the text, the rest does not, and a
// setting nobody judged is in.
void test_store_layout() {
  const auto id = [](const std::string &path) { return path == "/copy/m" ? std::string("id:/m") : "id:" + path; };  // /copy/m: the same files as /m
  const auto text = [&](st::Values v) {
    v.try_emplace("XEN_MODEL", "/m");
    return st::store_layout(v, id);
  };
  const std::string base = text({});
  std::string same, other;
  for (const auto &[key, value] : st::Values{{"XEN_KV", "bf16"}, {"XEN_DENSE_BYTES", "2"}, {"XEN_MODEL", "/n"}, {"XEN_DRAFTER_MODEL", "/drafter"},
                                             {"XEN_MTP", "self"}, {"XEN_LORA_ADAPTER", "/lora"}, {"XEN_CONTEXT", "1048576"}, {"XEN_YARN_TIERS", "off"},
                                             {"XEN_Q38_TP", "4"}, {"XEN_SEG_ROWS", "8"}, {"XEN_PREFILL_MOE", "w4a8"}, {"XEN_PREFILL_SHORT", "0"},
                                             {"XEN_PREFIX_LIVE", "1"}, {"XEN_W8_PF_A8", "off"}, {"XEN_PF_ONEDNN", "1"}})
    if (text({{key, value}}) == base) same += key + " ";
  for (const auto &[key, value] : st::Values{{"XEN_PORT", "9000"}, {"XEN_SLOTS", "16"}, {"XEN_KV_POOL_TOKENS", "524288"}, {"XEN_HOT", "10000"},
                                             {"XEN_Q38_CARD", "1"}, {"XEN_VISION", "1"}, {"XEN_KV_LEND", "off"}, {"XEN_KV_ADMIT", "pool"}, {"XEN_KV_STORE_DIR", "/kv"},
                                             {"XEN_PREFIX_CACHE_GIB", "16"}, {"XEN_LOOKUP", "0"}, {"XEN_TEMPERATURE", "0.7"}, {"XEN_SERVED_NAME", "x"},
                                             {"XEN_PF_LOG", "1"}, {"XEN_MODEL", "/copy/m"}})
    if (text({{key, value}}) != base) other += key + " ";
  expect(same.empty(), "store layout: a setting that can change a stored byte changes the text (not: " + same + ")");
  expect(other.empty(), "store layout: ports, slots, pool sizes and the like do not (but: " + other + ")");
  expect(text({{"XEN_DRAFTER_MODEL", "/a"}}) != text({{"XEN_DRAFTER_MODEL", "/b"}}), "store layout: another drafter is another text");
  const std::string token = "not-for-the-disk";
  const std::string hashed = text({{"XEN_ADMIN_TOKEN", token}, {"XEN_API_KEYS_FILE", token}, {"XEN_PROMPT_STREAM_PASS", token}});  // PASS: a secret's name
  expect(!has(hashed, token) && hashed != base, "store layout: a value under a secret's name is never in the text itself");
  std::string lines;
  for (const st::Setting &s : st::catalog().all())
    if (s.path == st::PathRole::none && has("\n" + text(st::catalog().defaults()), "\n" + std::string(s.id()) + "=")) lines += std::string(s.id()) + " ";
  expect(lines.empty() && has(text({{"XEN_MODEL", st::catalog().default_of(*st::catalog().find("XEN_MODEL"))}}), "XEN_MODEL=id:"),
         "store layout: a setting at its default has no line, so a new one keeps the stored caches; a file always has one (but: " + lines + ")");
  const std::string now = st::snapshot_json(xenithium::model::arch_profiles());
  const auto was = [&](const std::string &key, std::string snapshot) {  // the snapshot of a build where key had another default
    const size_t at = snapshot.find("\"default\":\"", snapshot.find("{\"key\":\"" + key + "\"")) + 11;
    return snapshot.insert(at, "9");
  };
  std::string older = now;
  const std::string version = "\"kv_store_version\": ";
  older.replace(older.find(version), version.size(), version + "9");
  expect(st::stored_default_changes(now).empty() && st::stored_default_changes(was("XEN_SEG_ROWS", now)) == std::vector<std::string>{"XEN_SEG_ROWS"} &&
             st::stored_default_changes(was("XEN_PORT", now)).empty() && st::stored_default_changes(was("XEN_SEG_ROWS", older)).empty(),
         "store layout: a changed default that stored caches depend on needs another kKvStoreVersion");
  std::string out;
  for (const st::Setting &s : st::catalog().all())
    if (s.output != st::Output::same && !has("\n" + text({{std::string(s.id()), "x"}}), "\n" + std::string(s.id()) + "=")) out += std::string(s.id()) + " ";
  expect(out.empty(), "store layout: every setting that the catalog marks as changing the output is in (not: " + out + ")");
}

void test_docs() {
  std::ifstream f("docs/server-env.md", std::ios::binary);
  std::stringstream ss;
  ss << f.rdbuf();
  std::string error;
  const auto updated = st::docs_update(ss.str(), xenithium::model::arch_profiles(), error);
  expect(f.good() && updated && *updated == ss.str(),
         "docs/server-env.md's tables are what the catalog generates (build/blueshift-settings docs --write; review the diff)" +
             (error.empty() ? std::string() : ": " + error));
}

// ---- the environment reads (include/xenithium/util/env.hpp): one helper per meaning, every XEN_ name a setting ----

// Variables the engine reads that belong to a tool, not to the server's settings.
constexpr std::string_view kToolVariables[] = {
    "XEN_BENCH_RUNS",  // blueshift-bench's runs folder (the launcher shows them)
    // the web console's access (blueshift-launch --web; docs/launcher.md, "Web console")
    "XEN_CONSOLE_TOKEN", "XEN_CONSOLE_AUTH", "XEN_CONSOLE_HOSTS"};
// Test hooks of the GPU tests, not settings: read only when a test sets them.
constexpr std::string_view kTestHooks[] = {"XEN_GLM_TEST_POOL_STALL_FILE", "XEN_DS_TEST_POOL_STALL_FILE", "XEN_GLM_TEST_DRAFT"};
// A floor that fails when the scan stops matching the reads (a renamed helper): the engine read 45 names at the
// catalog's introduction, some of them only through a name held in a variable.
constexpr std::size_t kSwitchNamesReadAtLeast = 40;

struct EnvRead {
  std::string where;  // file:line
  std::string helper, name, fallback;  // fallback: the literal of env_int_or / env_real_or, else empty
};

// Every helper call with a literal XEN_ name, and every std::getenv outside env.hpp, in the engine's sources.
std::vector<EnvRead> env_reads(std::vector<std::string> &raw_reads) {
  static const std::regex call(R"re(\b(env_\w+)\("(XEN_[A-Z0-9_]+)"(?:,\s*([-0-9.]+))?)re");
  std::vector<EnvRead> out;
  for (const char *root : {"src", "include", "tools/server", "tools/launch", "tools/settings"})
    for (const auto &e : std::filesystem::recursive_directory_iterator(root)) {
      const std::string path = e.path().generic_string();
      if (!e.is_regular_file() || !(path.ends_with(".cpp") || path.ends_with(".hpp"))) continue;
      std::ifstream f(path);
      std::string line;
      for (int n = 1; std::getline(f, line); ++n) {
        const std::string where = path + ":" + std::to_string(n);
        if (has(line, "getenv(") && path != "include/xenithium/util/env.hpp") raw_reads.push_back(where);
        for (std::sregex_iterator m(line.begin(), line.end(), call), end; m != end; ++m)
          out.push_back({.where = where, .helper = (*m)[1], .name = (*m)[2], .fallback = (*m)[3]});
      }
    }
  return out;
}

// What a helper reads the text as, against the setting's kind.
bool helper_fits(std::string_view helper, st::Kind k) {
  using K = st::Kind;
  if (helper == "env_int" || helper == "env_int_or") return k == K::integer || k == K::choice || k == K::toggle;
  if (helper == "env_real" || helper == "env_real_or") return k == K::real || k == K::integer;  // an integer reads as a real too
  if (helper == "env_text" || helper == "env_set") return true;
  return k == K::toggle || k == K::choice || k == K::integer;  // the on / off readings
}

// The fallback a read uses is the default the catalog states: the entry's default, or (an empty default = the switch's
// own) a number its description names.
bool fallback_documented(const st::Setting &s, std::string_view fallback) {
  const double value = std::stod(std::string(fallback));
  const std::string def = st::catalog().default_of(s);
  if (!def.empty()) return std::stod(def) == value;
  char shortest[32];  // 128.0 -> "128", as a description writes it
  const std::string_view number(shortest, std::to_chars(std::begin(shortest), std::end(shortest), value).ptr);
  static const auto word = [](std::string_view text, std::string_view w) {
    for (size_t p = text.find(w); p != std::string_view::npos; p = text.find(w, p + 1)) {
      const bool left = p == 0 || !std::isdigit(static_cast<unsigned char>(text[p - 1]));
      const bool right = p + w.size() == text.size() || !std::isdigit(static_cast<unsigned char>(text[p + w.size()]));
      if (left && right) return true;
    }
    return false;
  };
  return value == 0 || word(s.brief, number) || word(s.docs, number);  // 0: off, the reading of an unset switch
}

void test_env_reads() {
  std::vector<std::string> raw;
  const std::vector<EnvRead> reads = env_reads(raw);
  std::string raw_list, unknown, misfit, undocumented;
  for (const std::string &w : raw) raw_list += w + " ";
  std::set<std::string> names;
  for (const EnvRead &r : reads) {
    names.insert(r.name);
    if (std::ranges::find(kToolVariables, r.name) != std::end(kToolVariables)) continue;
    if (std::ranges::find(kTestHooks, r.name) != std::end(kTestHooks)) continue;
    const st::Setting *s = st::catalog().find(r.name);
    if (!s) {
      unknown += r.name + " (" + r.where + ") ";
      continue;
    }
    if (!helper_fits(r.helper, s->kind)) misfit += r.helper + " " + r.name + " (" + r.where + ") ";
    if (!r.fallback.empty() && !fallback_documented(*s, r.fallback)) undocumented += r.name + " " + r.fallback + " (" + r.where + ") ";
  }
  expect(raw_list.empty(), "std::getenv only in include/xenithium/util/env.hpp (" + raw_list + ")");
  expect(unknown.empty(), "every XEN_ name read is a catalog setting (" + unknown + ")");
  expect(misfit.empty(), "every read's helper fits its setting's kind (" + misfit + ")");
  expect(undocumented.empty(), "every read's fallback is the default its setting states (" + undocumented + ")");
  expect(names.size() >= kSwitchNamesReadAtLeast, "the scan finds the switches' reads (" + std::to_string(names.size()) + " names)");
}

void test_env_file() {
  const st::EnvFile f = st::EnvFile::parse("# note\nexport XEN_SLOTS=8\nXEN_HOST='a b'\nXEN_PORT=9000 # the port\nXEN_CORS_ORIGIN='it'\\''s'\n");
  const auto v = f.values();
  expect(v.at("XEN_SLOTS") == "8" && v.at("XEN_HOST") == "a b" && v.at("XEN_PORT") == "9000" && v.at("XEN_CORS_ORIGIN") == "it's",
         "env file: export, single quotes, a trailing comment, an escaped quote");
  st::EnvFile g = f;
  g.set("XEN_SLOTS", "4");
  g.set("XEN_TP", "1");
  g.erase("XEN_PORT");
  expect(g.text() == "# note\nXEN_SLOTS=4\nXEN_HOST='a b'\nXEN_CORS_ORIGIN='it'\\''s'\nXEN_TP=1\n", "env file: a rewrite keeps the other lines in place");
  expect(st::env_unquote("~/m") == st::expand_home("$HOME/m") && st::env_unquote("'~/m'") == "~/m", "env file: ~ expands unquoted, not in single quotes");
  // A line break in a value would write a second setting the reader takes as the file's own.
  const auto refused = [](const std::string &value) {
    st::EnvFile h;
    try {
      h.set("XEN_CHAT_TEMPLATE", value);
    } catch (const std::invalid_argument &e) {
      return std::string(e.what()).find("XEN_CHAT_TEMPLATE") != std::string::npos && h.text().empty();
    }
    return false;
  };
  expect(refused("a.jinja\nXEN_ADMIN_TOKEN=x") && refused("a\rb") && refused(std::string("a\0b", 3)) && !refused("a\tb"),
         "env file: a value with a line break or a NUL is refused naming its key, nothing written; a tab is kept (quoted)");
  expect(st::env_line("XEN_HOST", "a b") == "XEN_HOST='a b'", "env file: env_line is the line set() writes");
}

// A scratch project folder: models/m.env for checkpoint ckpt, its two-card setup file, a settings file.
struct Scratch {
  std::filesystem::path root = std::filesystem::temp_directory_path() / ("xen-settings-test-" + std::to_string(::getpid()));
  Scratch() {
    std::filesystem::create_directories(root / "models/presets");
    std::filesystem::create_directories(root / "ckpt");
    write("models/m.env", "XEN_MODEL=" + (root / "ckpt").string() + "\nXEN_SLOTS=2\nXEN_PORT=9001\nXEN_MODEL_ONLY_KEY=1\n");
    write("models/m.tp2.env", "XEN_SLOTS=6\nXEN_MODEL=/elsewhere\nXEN_Q38_TP=4\n");
    write("models/presets/m.env", "XEN_SLOTS=99\n");
    write("server.env", "XEN_MODEL=" + (root / "ckpt").string() + "\nXEN_PORT=9002\n");
  }
  ~Scratch() { std::filesystem::remove_all(root); }
  void write(const std::string &rel, const std::string &text) const { std::ofstream(root / rel) << text; }
  [[nodiscard]] st::Resolved resolve(std::vector<std::pair<std::string, std::string>> env, std::vector<std::string> args = {}) const {
    return st::resolve({.root = root.string(), .settings_file = (root / "server.env").string(), .environment = std::move(env), .args = std::move(args)});
  }
};

// The auto ranking's folder: $XDG_STATE_HOME (absolute) or $HOME/.local/state, outside the checkout; a file the
// checkout's old .cache/experts/ still holds is noted for the server to copy, and once copied it is not noted again.
void test_ranking_folder(const Scratch &s, const st::ProfileOf &moe) {
  const auto ranked_in = [&](std::vector<std::pair<std::string, std::string>> env) {
    return st::resolve({.root = s.root.string(), .settings_file = (s.root / "server.env").string(), .environment = std::move(env), .profile_of = moe});
  };
  const std::string home = (s.root / "home").string();
  const std::string in_home = home + "/.local/state/xenithium/experts/ckpt/hot-rank.xrc";
  expect(ranked_in({{"HOME", home}}).values.at("XEN_HOT_RANK") == in_home, "ranking folder: HOME's .local/state/xenithium/experts");
  expect(ranked_in({{"HOME", home}, {"XDG_STATE_HOME", "/state"}}).values.at("XEN_HOT_RANK") == "/state/xenithium/experts/ckpt/hot-rank.xrc",
         "ranking folder: XDG_STATE_HOME's xenithium/experts");
  expect(ranked_in({{"HOME", home}, {"XDG_STATE_HOME", "relative"}}).values.at("XEN_HOT_RANK") == in_home,
         "ranking folder: a relative XDG_STATE_HOME is ignored, as the XDG spec reads it");
  expect(!ranked_in({{"HOME", home}}).ranking_import, "ranking folder: no file in the checkout's old folder, nothing to copy");

  const std::filesystem::path legacy = s.root / ".cache/experts/ckpt/hot-rank.xrc";
  std::filesystem::create_directories(legacy.parent_path());
  const std::string bytes = "XRC1 learned counts";
  s.write(".cache/experts/ckpt/hot-rank.xrc", bytes);
  expect(!ranked_in({}).ranking_import, "ranking folder: without HOME the old folder is the folder, nothing to copy");
  const st::Resolved old = ranked_in({{"HOME", home}});
  expect(old.ranking_import && old.ranking_import->from == legacy.string() && old.ranking_import->to == in_home,
         "ranking folder: a file in the checkout's old folder is noted for the server to copy");
  if (!old.ranking_import) return;
  const std::optional<std::string> error = st::import_ranking(*old.ranking_import);
  std::stringstream copied;
  copied << std::ifstream(in_home).rdbuf();
  expect(!error && copied.str() == bytes, "ranking folder: the copy lands whole (" + error.value_or("copied") + ")");
  expect(!ranked_in({{"HOME", home}}).ranking_import, "ranking folder: once copied, nothing more to copy");
  const std::optional<std::string> missing = st::import_ranking({.from = (s.root / "none.xrc").string(), .to = in_home + ".x"});
  expect(missing && missing->find("none.xrc") != std::string::npos, "ranking folder: a failed copy names the file (" + missing.value_or("") + ")");
}

void test_resolve_layers() {
  const Scratch s;
  const st::Resolved r = s.resolve({});
  expect(r.model_file == (s.root / "models/m.env").string(), "resolve: the model's file found by its checkpoint (the user's file over the preset)");
  expect(r.values.at("XEN_SLOTS") == "6" && r.origins.at("XEN_SLOTS").layer == st::LayerKind::setup_file, "resolve: the setup's file over the model's");
  expect(r.values.at("XEN_MODEL") == (s.root / "ckpt").string(), "resolve: a setup file never sets the checkpoint");
  expect(r.values.at("XEN_Q38_TP") == "2", "resolve: a setup file never sets its setup key");
  expect(r.values.at("XEN_PORT") == "9002", "resolve: the settings file over the model's file");
  expect(r.options.port == 9002 && r.options.slots == 6, "resolve: the options carry the resolved values");
  expect(std::ranges::count(r.environment, std::pair<std::string, std::string>{"XEN_MODEL_ONLY_KEY", "1"}) == 1,
         "resolve: a model file's unknown key is passed on");
  const st::Resolved env = s.resolve({{"XEN_SLOTS", "3"}}, {"--port", "9003"});
  expect(env.values.at("XEN_SLOTS") == "3" && env.values.at("XEN_PORT") == "9003", "resolve: the environment over the files, a flag over all");
  expect(st::command_line(env, "x").find(" --slots 3 ") != std::string::npos, "resolve: the command line holds the resolved value");
  const st::Resolved none = s.resolve({{"XEN_MODEL_ENV", ""}});
  expect(none.model_file.empty() && none.values.at("XEN_SLOTS") == "4", "resolve: XEN_MODEL_ENV= applies no model file");
  const st::Resolved bad = st::resolve({.root = s.root.string(), .settings_file = (s.root / "none.env").string()});
  expect(!bad.report.ok(), "resolve: a named settings file that is missing is an error");
}

void test_resolve_files() {
  const Scratch s;
  s.write("models/other.env", "XEN_MODEL=/somewhere/else\nXEN_SLOTS=7\n");
  s.write("models/presets/explicit.env", "XEN_PRESET_EXPLICIT=1\nXEN_MODEL=" + (s.root / "ckpt").string() + "\nXEN_SLOTS=5\n");
  const st::Resolved other = s.resolve({{"XEN_MODEL_ENV", "other"}});
  expect(other.model_file == (s.root / "models/m.env").string() && other.values.at("XEN_SLOTS") == "6",
         "resolve: a named file for another checkpoint is not applied (the checkpoint's own file instead)");
  std::filesystem::remove(s.root / "models/m.env");
  const st::Resolved explicit_only = s.resolve({});
  expect(explicit_only.model_file.empty(), "resolve: a preset marked explicit is never found by its checkpoint");
  s.write("server.env", "XEN_MODEL_ENV=explicit\nXEN_MODEL=" + (s.root / "ckpt").string() + "\nXEN_MTP=~/mtp\nXEN_NOT_A_SETTING=1\nXEN_PF_ONEDNN=1\n");
  const st::Resolved named = s.resolve({});
  expect(named.model_file == (s.root / "models/presets/explicit.env").string() && named.values.at("XEN_SLOTS") == "5",
         "resolve: the settings file's pointer names a preset by id");
  expect(named.values.at("XEN_MTP") == st::expand_home("~/mtp"), "resolve: ~ in a path setting expands (XEN_MTP too)");
  expect(std::ranges::count(named.environment, std::pair<std::string, std::string>{"XEN_NOT_A_SETTING", "1"}) == 1 &&
             std::ranges::any_of(named.report.findings, [](const st::Finding &f) { return f.rule == "file.unknown-key"; }),
         "resolve: an unknown XEN_ key is passed on with a notice");
  expect(std::ranges::count(named.environment, std::pair<std::string, std::string>{"XEN_PF_ONEDNN", "1"}) == 1,
         "resolve: a hidden switch set in a file reaches the server's environment");
  const st::Resolved stub = s.resolve({}, {"--stub-step-ms", "5"});
  expect(st::command_line(stub, "x").find(" --stub-step-ms 5") != std::string::npos, "resolve: a hidden flag is on the command line");
  const st::Resolved caller = s.resolve({{"XEN_MODEL_ENV", ""}});
  expect(caller.model_file.empty(), "resolve: the caller's XEN_MODEL_ENV wins over the settings file's");
  const auto moe = [](const std::string &) { return xenithium::model::arch_settings("qwen38"); };
  const st::Resolved ranked = st::resolve({.root = s.root.string(), .settings_file = (s.root / "server.env").string(), .profile_of = moe});
  expect(ranked.values.at("XEN_HOT_RANK") == (s.root / ".cache/experts/ckpt/hot-rank.xrc").string(),
         "resolve: XEN_HOT_RANK auto is the checkpoint's ranking file where the arch tiers its experts (no HOME: the checkout's folder)");
  test_ranking_folder(s, moe);
  expect(s.resolve({}).values.at("XEN_HOT_RANK").empty(), "resolve: XEN_HOT_RANK auto is empty where the arch has no expert tiers");
  s.write("server.env", "XEN_MODEL=" + (s.root / "ckpt").string() + "\nXEN_THINKING_DEFAULT=off\n");
  const st::Resolved alias = s.resolve({});
  expect(alias.values.at("XEN_THINKING") == "off" && alias.options.thinking == "off" &&
             std::ranges::any_of(alias.report.findings, [](const st::Finding &f) { return f.rule == "file.former-key"; }) &&
             std::ranges::none_of(alias.environment, [](const auto &kv) { return kv.first == "XEN_THINKING_DEFAULT"; }),
         "resolve: XEN_THINKING_DEFAULT in a file is XEN_THINKING, with a notice naming it");
  s.write("server.env", "XEN_MODEL=" + (s.root / "ckpt").string() + "\n");  // the environment's value, not the file's
  expect(s.resolve({{"XEN_THINKING_DEFAULT", "on"}}).values.at("XEN_THINKING") == "on",
         "resolve: XEN_THINKING_DEFAULT in the environment is XEN_THINKING");
}

}  // namespace

int main() {
  test_entries();
  test_parse();
  test_briefs();
  test_listed();
  test_rule_tables();
  test_needs();
  test_refuses_and_warns();
  test_unsupported();
  test_tp_split();
  test_unread_flags();
  test_moe_gguf_launch();
  test_flag_spelling();
  test_snapshot();
  test_store_layout();
  test_docs();
  test_env_reads();
  test_env_file();
  test_resolve_layers();
  test_resolve_files();
  std::printf("%s: %d failure(s)\n", g_failures ? "FAIL" : "PASS", g_failures);
  return g_failures ? 1 : 0;
}
