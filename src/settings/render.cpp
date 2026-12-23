// Changed by khr0za.
// Xenithium · what is generated from the catalog.
#include "xenithium/settings/render.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <string_view>

#include "xenithium/settings/catalog.hpp"
#include "xenithium/settings/profile.hpp"
#include "xenithium/util/json.hpp"

namespace xenithium::settings {

namespace {

using json::Value;

Value string_array(std::span<const std::string_view> items) {
  Value a = Value::array();
  for (const std::string_view s : items) a.push(Value::string(s));
  return a;
}

Value bound_value(double v) {
  return v == std::trunc(v) && std::fabs(v) < 9.0e15 ? Value::integer(static_cast<int64_t>(v)) : Value::real(v);
}

Value bounds_json(const Setting &s) {
  const Bounds &b = s.bounds;
  Value o = Value::object();
  if (std::isfinite(b.lo)) o.set("lo", bound_value(b.lo));
  if (std::isfinite(b.hi)) o.set("hi", bound_value(b.hi));
  if (b.multiple_of) o.set("multiple_of", Value::integer(b.multiple_of));
  if (b.lo_open) o.set("lo_open", Value::boolean(true));
  if (b.hi_open) o.set("hi_open", Value::boolean(true));
  if (b.zero_is_off) o.set("zero_is_off", Value::boolean(true));
  if (b.empty_ok) o.set("empty_ok", Value::boolean(true));
  if (b.max_items) o.set("max_items", Value::integer(b.max_items));
  if (!b.choices.empty()) {
    Value c = Value::array();
    for (const Choice &ch : b.choices) c.push(Value::string(ch.value));
    o.set("choices", std::move(c));
  }
  if (!b.words.empty()) o.set("words", string_array(b.words));
  return o;
}

Value needs_json(Capabilities needs) {
  Value a = Value::array();
  for (int c = 0; c < kCapabilityCount; ++c)
    if (needs.has(static_cast<Capability>(c))) a.push(Value::string(capability_name(static_cast<Capability>(c))));
  return a;
}

Value snapshot_entry(const Catalog &cat, const Setting &s) {
  Value o = Value::object();
  o.set("key", Value::string(s.key));
  o.set("flag", Value::string(s.flag));
  o.set("group", Value::string(group_id(s.group)));
  o.set("kind", Value::string(kind_name(s.kind)));
  o.set("default", Value::string(cat.default_of(s)));
  o.set("bounds", bounds_json(s));
  o.set("delivery", Value::string(delivery_name(s.delivery)));
  o.set("needs", needs_json(s.needs));
  o.set("output", Value::string(output_name(s.output)));
  if (s.moves_memory) o.set("moves_memory", Value::boolean(true));
  if (s.stub_reads) o.set("stub_reads", Value::boolean(true));
  o.set("hidden", Value::boolean(s.hidden));
  if (s.file == FileScope::model) o.set("file", Value::string("model"));
  if (s.path != PathRole::none) o.set("path", Value::string(path_role_name(s.path)));
  if (!s.former_keys.empty()) o.set("former_keys", string_array(s.former_keys));
  return o;
}

// The description up to its first ". " or the end of its first paragraph.
std::string_view first_sentence(std::string_view brief) {
  const size_t para = std::min(brief.find('\n'), brief.size());
  const size_t dot = brief.substr(0, para).find(". ");
  return brief.substr(0, dot == std::string_view::npos ? para : dot + 1);
}

}  // namespace

std::string help_text(bool all) {
  const Catalog &cat = catalog();
  std::string out = "blueshift-server --model DIR [options]   (every setting: docs/server-env.md; --help all: the hidden ones too)\n";
  int hidden = 0;
  for (int g = 0; g < kGroupCount; ++g) {
    std::string block;
    for (const Setting &s : cat.all()) {
      if (static_cast<int>(s.group) != g || s.delivery != Delivery::flag) continue;
      if (s.hidden && !all) {
        ++hidden;
        continue;
      }
      if (&s != cat.find_flag(s.flag)) continue;  // a flag two runtimes' keys share: once
      std::string line = "  " + std::string(s.flag);
      if (!s.presence_flag) line += " " + std::string(s.value_hint.empty() ? "VALUE" : s.value_hint);
      // the binary's own default (a settings file's default words, XEN_HOT_RANK auto, are the resolver's)
      const std::string def = s.bound() ? s.bind.get(serve::Options{}) : cat.default_of(s);
      line += def.empty() ? "" : " [" + def + "]";
      block += line + "  " + std::string(first_sentence(s.brief)) + "\n";
    }
    if (!block.empty()) out += "\n" + std::string(group_name(static_cast<Group>(g))) + ":\n" + block;
  }
  if (hidden) out += "\n" + std::to_string(hidden) + " hidden flags: --help all\n";
  return out;
}

std::string snapshot_json(std::span<const Profile> profiles) {
  const Catalog &cat = catalog();
  std::string out = "{\"settings\": [\n";
  bool first = true;
  for (const Setting &s : cat.all()) {
    if (!first) out += ",\n";
    first = false;
    out += json::dump(snapshot_entry(cat, s));
  }
  out += "\n],\n\"applies\": {";
  first = true;
  for (const Profile &p : profiles) {
    Value keys = Value::array();
    for (const Setting &s : cat.all())
      if (applies(s, p)) keys.push(Value::string(s.id()));
    out += (first ? "\n" : ",\n") + json::dump(Value::string(p.arch)) + ": " + json::dump(keys);
    first = false;
  }
  out += "\n}}\n";
  return out;
}

}  // namespace xenithium::settings
