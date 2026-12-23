// Xenithium · the memory plan as JSON (memory/plan.hpp): what --plan prints and front ends read back. The first fields
// keep the names and formats --plan printed before the calculator was shared (tools and logs read them).
#include <cmath>
#include <cstdio>
#include <string>

#include "xenithium/memory/plan.hpp"
#include "xenithium/util/json.hpp"

namespace xenithium::memory {

namespace {

namespace json = xenithium::json;

std::string_view source_name(Source s) { return s == Source::measured ? "measured" : "card_table"; }

// GiB figures to three decimals, as --plan prints them: the parts add up without visible drift.
constexpr double kThousandthsPerGib = 1000.0;
json::Value gib_value(double gib) { return json::Value::real(std::round(gib * kThousandthsPerGib) / kThousandthsPerGib); }

std::string_view severity_word(settings::Severity s) { return settings::severity_name(s); }

settings::Severity severity_of(std::string_view word) {
  for (const settings::Severity s : {settings::Severity::error, settings::Severity::warning, settings::Severity::unused, settings::Severity::notice})
    if (settings::severity_name(s) == word) return s;
  return settings::Severity::notice;
}

json::Value finding_json(const settings::Finding &f) {
  json::Value o = json::Value::object();
  o.set("rule", json::Value::string(f.rule));
  o.set("severity", json::Value::string(severity_word(f.severity)));
  json::Value keys = json::Value::array();
  for (const std::string &k : f.keys) keys.push(json::Value::string(k));
  o.set("keys", std::move(keys));
  o.set("message", json::Value::string(f.message));
  o.set("fix", json::Value::string(f.fix));
  return o;
}

// The fields past the first ones: the cards one by one, the host's parts, the findings.
std::string more_fields(const Plan &p) {
  json::Value o = json::Value::object();
  json::Value cards = json::Value::array();
  for (const CardMemory &c : p.available.cards) {
    json::Value x = json::Value::object();
    x.set("pci", json::Value::string(c.pci));
    x.set("free_gib", json::Value::real(c.free_gib));
    x.set("idle_free_gib", json::Value::real(c.idle_free_gib));
    x.set("source", json::Value::string(source_name(c.source)));
    cards.push(std::move(x));
  }
  o.set("card_memory", std::move(cards));
  o.set("reserve_gib", json::Value::real(p.demand.card.reserve_gib));
  o.set("prefix_pinned_gib", json::Value::real(p.prefix_gib));
  o.set("host_peak_gib", json::Value::real(p.demand.host.load_peak_gib));
  o.set("host_ok", json::Value::boolean(p.available.host.ok));
  o.set("decode_step_bytes", p.demand.decode_step_bytes ? json::Value::real(*p.demand.decode_step_bytes) : json::Value());
  if (const std::optional<ExpertDemand> &e = p.demand.experts) {  // what a front end needs to price moving experts
    o.set("hot_fit", json::Value::integer(p.hot_fit));
    o.set("hot_asked", e->pinned_hot ? json::Value::integer(*e->pinned_hot) : json::Value());
    o.set("expert_card_bytes", json::Value::real(p.expert_card_bytes()));  // the tightest card's
    o.set("expert_host_bytes", json::Value::real(e->host_bytes_each));
    // each card's own figures, in the server's card order: the scalars above and hot_gib / vram_used_gib are
    // tight_card's, and the cards differ once their shares of an expert do (tp_split_effective)
    o.set("tight_card", json::Value::integer(p.tight_card));
    o.set("hot_bound_card", json::Value::integer(p.hot_bound_card));
    json::Value per_card = json::Value::array();
    for (int card = 0; card < static_cast<int>(e->card_bytes_each.size()); ++card) {
      json::Value x = json::Value::object();
      x.set("expert_bytes", json::Value::real(e->card_bytes(card)));
      x.set("hot_gib", gib_value(p.hot_gib_on(card)));
      x.set("set_aside_gib", gib_value(p.set_aside_gib_on(card)));
      x.set("vram_used_gib", gib_value(p.vram_used_gib_on(card)));
      per_card.push(std::move(x));
    }
    o.set("per_card", std::move(per_card));
  } else if (!p.demand.card_each.empty()) {
    // a load whose cards hold their own parts (a weight split unevenly between them, tp_split_effective): each
    // card's figures in the server's card order; weights_gib, state_gib, scratch_gib and vram_used_gib above are
    // tight_card's
    o.set("tight_card", json::Value::integer(p.tight_card));
    json::Value per_card = json::Value::array();
    for (int card = 0; card < static_cast<int>(p.demand.card_each.size()); ++card) {
      json::Value x = json::Value::object();
      x.set("weights_gib", gib_value(p.card_demand(card).weights_gib));
      x.set("state_gib", gib_value(p.card_demand(card).state_gib));
      x.set("scratch_gib", gib_value(p.runtime_gib_on(card)));
      x.set("vram_used_gib", gib_value(p.vram_used_gib_on(card)));
      per_card.push(std::move(x));
    }
    o.set("per_card", std::move(per_card));
  }
  o.set("tp_split", json::Value::string(p.demand.split.requested));
  o.set("tp_split_effective", json::Value::string(p.demand.split.effective));
  json::Value findings = json::Value::array();
  for (const settings::Finding &f : p.findings) findings.push(finding_json(f));
  o.set("findings", std::move(findings));
  const std::string text = json::dump(o);
  return text.substr(1, text.size() - 2);  // the members without the braces
}

double num(const json::Value &v, std::string_view key, double fallback = 0) {
  const json::Value *x = v.get(key);
  return x && x->is_number() ? x->num : fallback;
}

std::string text_of(const json::Value &v, std::string_view key) {
  const std::string *s = v.get_string(key);
  return s ? *s : std::string();
}

// One hot expert's bytes on each of `cards` cards: the plan's per_card entries when it lists exactly those cards, else
// (a plan from before the entries) the tightest card's figure for every card.
std::vector<double> expert_bytes_by_card(const json::Value &v, size_t cards) {
  std::vector<double> bytes;
  if (const json::Value *per_card = v.get_array("per_card"); per_card && per_card->arr.size() == cards)
    for (const json::Value &card : per_card->arr) bytes.push_back(num(card, "expert_bytes"));
  return bytes.empty() ? std::vector<double>(cards, num(v, "expert_card_bytes")) : bytes;
}

// A card index of the plan (tight_card, hot_bound_card); 0 for a plan without the key or an index past its cards.
int card_index(const json::Value &v, std::string_view key, int cards) {
  const int card = static_cast<int>(num(v, key));
  return card >= 0 && card < cards ? card : 0;
}

// The cards' own parts of a plan without routed experts (per_card with one entry per card; a plan without them keeps
// one figure for every card). The JSON holds each card's runtime figure whole (scratch_gib, the reserve in it), and a
// plan read back holds the tightest card's in runtime_gib alone: a card's runtime part is kept as its difference from
// that, which is what Plan::runtime_gib_on adds.
void read_card_parts(const json::Value &v, Plan &p) {
  const json::Value *per_card = v.get_array("per_card");
  if (!per_card || per_card->arr.size() != static_cast<size_t>(std::max(1, p.demand.cards))) return;
  p.tight_card = card_index(v, "tight_card", p.demand.cards);
  for (const json::Value &card : per_card->arr)
    p.demand.card_each.push_back({.weights_gib = num(card, "weights_gib"),
                                  .state_gib = num(card, "state_gib"),
                                  .runtime_gib = num(card, "scratch_gib") - p.runtime_gib,
                                  .reserve_gib = p.demand.card.reserve_gib});
}

settings::Finding finding_of(const json::Value &v) {
  settings::Finding f{.rule = text_of(v, "rule"), .severity = severity_of(text_of(v, "severity")), .message = text_of(v, "message"),
                      .fix = text_of(v, "fix"), .stage = settings::Stage::plan};
  if (const json::Value *keys = v.get_array("keys"))
    for (const json::Value &k : keys->arr)
      if (k.is_string()) f.keys.push_back(k.str);
  return f;
}

}  // namespace

std::string to_json(const Plan &p) {
  const Demand &d = p.demand;
  const int64_t experts_total = d.experts ? d.experts->total : 0;
  const int moe_layers = d.experts ? d.experts->moe_layers : 0;
  char b[1600];
  std::snprintf(b, sizeof b,
                "{\"arch\":\"%s\",\"exact\":%s,\"cards\":%d,\"card_gib\":%.3f,\"vram_used_gib\":%.3f,\"weights_gib\":%.3f,\"kv_gib\":%.3f,"
                "\"state_gib\":%.3f,\"scratch_gib\":%.3f,\"hot_gib\":%.3f,\"hot_experts\":%lld,\"experts_total\":%lld,"
                "\"moe_layers\":%d,\"kv_tokens\":%lld,\"context\":%lld,\"slots\":%d,\"cold_gib\":%.3f,\"embed_gib\":%.3f,\"pinned_gib\":%.3f,"
                "\"prefix_gib\":%.3f,\"host_other_gib\":%.3f,\"host_keep_gib\":%.3f,\"host_total_gib\":%.3f,\"host_available_gib\":%.3f,",
                d.arch.c_str(), d.exact ? "true" : "false", d.cards, p.card_gib, p.vram_used_gib(), d.card.weights_gib, p.kv_gib, d.card.state_gib,
                p.runtime_gib, p.hot_gib, static_cast<long long>(p.hot_experts), static_cast<long long>(experts_total), moe_layers,
                static_cast<long long>(p.kv_tokens), static_cast<long long>(d.context), d.slots, p.cold_gib, d.host.embed_gib, p.pinned_gib(),
                d.host.prefix_gib, d.host.process_gib, d.host.keep_gib, p.available.host.total_gib, p.available.host.available_gib);
  return b + more_fields(p) + "}";
}

bool from_json(std::string_view text, Plan &p) {
  p = {};
  json::Value v;
  if (!json::parse(text, v) || !v.is_object()) return false;
  Demand &d = p.demand;
  d.arch = text_of(v, "arch");
  if (d.arch.empty() || num(v, "card_gib") <= 0) return false;
  if (const json::Value *e = v.get("exact"); e && e->is_bool()) d.exact = e->b;
  d.cards = static_cast<int>(num(v, "cards")), d.slots = static_cast<int>(num(v, "slots"));
  d.context = static_cast<int64_t>(num(v, "context"));
  d.card = {.weights_gib = num(v, "weights_gib"), .state_gib = num(v, "state_gib"), .reserve_gib = num(v, "reserve_gib")};
  if (const auto total = static_cast<int64_t>(num(v, "experts_total")); total > 0) {
    const json::Value *asked = v.get("hot_asked");
    d.experts = ExpertDemand{.total = total,
                             .moe_layers = static_cast<int>(num(v, "moe_layers")),
                             .card_bytes_each = expert_bytes_by_card(v, static_cast<size_t>(std::max(1, d.cards))),
                             .host_bytes_each = num(v, "expert_host_bytes"),
                             .pinned_hot = asked && asked->is_number() ? std::optional<int64_t>(static_cast<int64_t>(asked->num)) : std::nullopt};
    p.tight_card = card_index(v, "tight_card", d.cards);
    p.hot_bound_card = card_index(v, "hot_bound_card", d.cards);
    if (const json::Value *per_card = v.get_array("per_card"); per_card && per_card->arr.size() == d.experts->card_bytes_each.size())
      for (const json::Value &card : per_card->arr) p.set_aside_gib.push_back(num(card, "set_aside_gib"));
  }
  if (const std::string asked = text_of(v, "tp_split"); !asked.empty()) d.split = {.requested = asked, .effective = text_of(v, "tp_split_effective")};
  d.host = {.embed_gib = num(v, "embed_gib"), .prefix_gib = num(v, "prefix_gib"), .process_gib = num(v, "host_other_gib"), .keep_gib = num(v, "host_keep_gib"),
            .load_peak_gib = num(v, "host_peak_gib")};
  p.card_gib = num(v, "card_gib");
  p.kv_tokens = static_cast<int64_t>(num(v, "kv_tokens")), p.kv_gib = num(v, "kv_gib");
  p.runtime_gib = num(v, "scratch_gib");
  if (!d.experts) read_card_parts(v, p);
  p.hot_experts = static_cast<int64_t>(num(v, "hot_experts")), p.hot_gib = num(v, "hot_gib"), p.cold_gib = num(v, "cold_gib");
  p.hot_fit = static_cast<int64_t>(num(v, "hot_fit", static_cast<double>(p.hot_experts)));  // (a plan from before the field)
  p.prefix_gib = num(v, "prefix_pinned_gib", d.host.prefix_gib);
  p.available.host = {.total_gib = num(v, "host_total_gib"), .available_gib = num(v, "host_available_gib"), .ok = num(v, "host_total_gib") > 0};
  if (const json::Value *cards = v.get_array("card_memory"))
    for (const json::Value &c : cards->arr)
      p.available.cards.push_back({.pci = text_of(c, "pci"), .free_gib = num(c, "free_gib"), .idle_free_gib = num(c, "idle_free_gib"),
                                   .source = text_of(c, "source") == "measured" ? Source::measured : Source::card_table});
  if (const json::Value *findings = v.get_array("findings"))
    for (const json::Value &f : findings->arr) p.findings.push_back(finding_of(f));
  if (const json::Value *bytes = v.get("decode_step_bytes"); bytes && bytes->is_number()) d.decode_step_bytes = bytes->num;
  return true;
}

namespace {

// One card's VRAM by part as the config endpoint lists it.
json::Value parts_json(const CardParts &parts) {
  json::Value parts_gib = json::Value::object();
  parts_gib.set("weights", gib_value(parts.weights_gib));
  parts_gib.set("slot_state", gib_value(parts.slot_state_gib));
  parts_gib.set("buffers", gib_value(parts.buffers_gib));
  parts_gib.set("hot_experts", gib_value(parts.hot_experts_gib));
  parts_gib.set("kv_pool", gib_value(parts.kv_pool_gib));
  parts_gib.set("reserve", gib_value(parts.reserve_gib));
  return parts_gib;
}

}  // namespace

json::Value by_card_json(const Plan &p) {
  // each card its own parts when the plan holds them per card; else the tightest card's for every card
  const size_t own_parts = p.demand.experts ? p.demand.experts->card_bytes_each.size() : p.demand.card_each.size();
  json::Value cards = json::Value::array();
  const std::vector<double> usable = usable_gib_by_card(p);
  for (size_t i = 0; i < usable.size(); ++i) {
    json::Value c = json::Value::object();
    c.set("index", json::Value::integer(static_cast<int64_t>(i)));
    c.set("pci", i < p.available.cards.size() && !p.available.cards[i].pci.empty() ? json::Value::string(p.available.cards[i].pci) : json::Value());
    c.set("usable_gib", gib_value(usable[i]));
    c.set("parts_gib", parts_json(i < own_parts ? card_parts(p, static_cast<int>(i)) : card_parts(p)));
    cards.push(std::move(c));
  }
  json::Value host = json::Value::object();
  host.set("pinned_gib", gib_value(p.pinned_gib()));
  host.set("cold_experts_gib", gib_value(p.cold_gib));
  host.set("prefix_cache_gib", gib_value(p.prefix_gib));
  json::Value o = json::Value::object();
  o.set("cards", std::move(cards));
  o.set("kv_tokens", json::Value::integer(p.kv_tokens));
  o.set("hot_experts", json::Value::integer(p.hot_experts));
  o.set("experts_total", json::Value::integer(p.experts_total()));
  o.set("host", std::move(host));
  return o;
}

}  // namespace xenithium::memory
