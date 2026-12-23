// Xenithium · the memory calculator (memory/plan.hpp): the pool, the hot experts, the host RAM and the plan's findings.
#include "xenithium/memory/plan.hpp"

#include <algorithm>
#include <cmath>
#include <format>
#include <limits>
#include <span>
#include <vector>

#include "xenithium/memory/card_fit.hpp"
#include "xenithium/memory/largest_fitting.hpp"
#include "xenithium/memory/pool_after_experts.hpp"
#include "xenithium/settings/rule.hpp"
#include "xenithium/util/cards.hpp"

namespace xenithium::memory {

namespace {

namespace st = settings;

// A card whose free VRAM is this far below an idle card's is held by another process (a server, a desktop): an idle
// card reads within 0.01 GiB of the table (sysman 31.852 free on a B70 against the table's 31.85).
constexpr double kBusyCardGib = 0.5;

// Cards whose idle free memory differs by this much are of unlike kinds: the card table's kinds differ by 8 GiB or
// more, and a card outside the table reads its own size (a B70's 31.89 GiB against the table's 31.85 free).
constexpr double kUnlikeCardGib = 1.0;

// The fitting values a refusal names must load, and the plan is an estimate: on the dense 27B's shipped setups under
// XEN_EMU_CARD b50 / b60 the plan counted 0.07-0.12 GiB per card more room than the two-card loads found at their KV
// check and 0.51 GiB more than the one-card load found after its warm-up, so a candidate must fit with this to spare.
constexpr double kNamedFitSpareGib = 0.75;

// The max context a refusal names, in whole steps of this many tokens (a figure a user types; the pages are 64).
constexpr int64_t kContextStep = 1024;

st::Finding finding(st::EngineRule r, st::Severity severity, std::string message, std::string fix = {}) {
  const st::Rule &rule = st::engine_rule(r);
  return {.rule = std::string(rule.id), .severity = severity, .keys = {rule.keys.begin(), rule.keys.end()}, .message = std::move(message),
          .fix = std::move(fix), .stage = st::Stage::plan};
}

// The refusal of a demand whose fixed part leaves no VRAM for the KV: names the card, each part and the GiB short.
st::Finding model_exceeds_card(const Demand &d, double card_gib, double rings_gib, double kept_free_gib) {
  const CardDemand &c = d.card;
  std::string parts = std::format("weights {:.2f}", c.weights_gib);
  const auto add = [&parts](const char *name, double gib) {
    if (gib > 0) parts += std::format(", {} {:.2f}", name, gib);
  };
  add("recurrent state", c.state_gib);
  add("runtime", c.runtime_gib);
  add("sliding-window rings", rings_gib);
  add("kept free", kept_free_gib);
  const double total = c.weights_gib + c.state_gib + c.runtime_gib + rings_gib + kept_free_gib;
  const util::CardSpec &card = util::plan_card();
  return finding(st::EngineRule::memory, st::Severity::error,
                 std::format("the model does not fit an {} ({} card{}): before any KV it needs {:.2f} GiB per card ({}) and the card has {:.2f} GiB: "
                             "{:.2f} GiB short; run it on more cards or a card with more memory",
                             card.name, d.cards, d.cards == 1 ? "" : "s", total, parts, card_gib, total - card_gib));
}

// The refusal of a KV cache larger than the VRAM the fixed part leaves, with the GiB short.
st::Finding kv_exceeds_card(std::string_view what, double need_gib, double free_gib, std::string_view fix) {
  return finding(st::EngineRule::memory, st::Severity::error,
                 std::format("the KV of {} needs {:.2f} GiB per card, about {:.2f} GiB will be free ({:.2f} GiB short){}{}", what, need_gib, free_gib,
                             need_gib - free_gib, fix.empty() ? "" : ": ", fix));
}

int64_t pages_of(int64_t tokens, int64_t page) { return (tokens + page - 1) / page; }

// Whether the cards hold parts of one expert that differ in bytes (an uneven split of its columns between them).
bool expert_parts_differ(const ExpertDemand &e) {
  return std::ranges::adjacent_find(e.card_bytes_each, std::ranges::not_equal_to()) != e.card_bytes_each.end();
}

// Whether the cards hold weights of unlike bytes (Demand::card_each: a weight split unevenly between them).
bool card_weights_differ(const Demand &d) {
  return std::ranges::adjacent_find(d.card_each, std::ranges::not_equal_to(), &CardDemand::weights_gib) != d.card_each.end();
}

// The pool's pages and its refusal, for a load that books its pool before anything that fills the rest of the card
// (PoolSizing fixed / per_slot / vram_left). Sets p.kv_tokens / kv_gib; false = refused (the finding is in p).
bool fit_pool(const Demand &d, double card_gib, Plan &p) {
  const KvDemand &kv = d.kv;
  const double rings = kv.rings_gib * kGiB, page = kv.bytes_per_token * static_cast<double>(kv.page_tokens);
  const int64_t slot_pages = d.context / kv.page_tokens;
  const double room = (card_gib - d.card.weights_gib - d.card.state_gib - d.card.runtime_gib) * kGiB;  // for the KV and what stays free
  // the VRAM the pages may take: the load's first check alone for a pool of a given size, the auto pool's keep too;
  // none at all = the model does not fit the card, whatever the context
  const double first_room = room - kv.first_check_keep_gib * kGiB - rings, auto_room = room - kv.auto_keep_gib * kGiB - rings;
  const bool auto_pool = kv.sizing == PoolSizing::vram_left;
  const double kv_room = auto_pool ? std::min(auto_room, first_room) : first_room;
  if (kv_room <= 0) {
    p.findings.push_back(model_exceeds_card(d, card_gib, kv.rings_gib, (room - rings - kv_room) / kGiB));
    return false;
  }
  const int64_t first_fit = static_cast<int64_t>(std::max(0.0, first_room) / page), auto_fit = static_cast<int64_t>(std::max(0.0, auto_room) / page);
  int64_t pool = 0;
  switch (kv.sizing) {
    case PoolSizing::per_slot: pool = slot_pages * d.slots; break;
    case PoolSizing::fixed: pool = pages_of(kv.asked_tokens, kv.page_tokens); break;
    case PoolSizing::vram_left: pool = std::min<int64_t>(auto_fit, slot_pages * d.slots); break;
    case PoolSizing::after_experts: break;
  }
  const auto refuse = [&](int64_t have, std::string_view what) {
    const double need_gib = (static_cast<double>(auto_pool ? slot_pages : pool) * page + rings) / kGiB;
    const double free_gib = (static_cast<double>(have) * page + rings) / kGiB;
    // a pool of a set size names the largest that fits here; the slots and the max context that fit are the fix
    const std::string fix = kv.sizing == PoolSizing::fixed
                                ? std::format("XEN_KV_POOL_TOKENS={} holds at most {} tokens here (auto takes what fits)", kv.asked_tokens, have * kv.page_tokens)
                            : kv.sizing == PoolSizing::per_slot ? std::string("share the KV pool: XEN_KV_POOL_TOKENS auto")
                                                                : std::string();
    p.findings.push_back(kv_exceeds_card(what, need_gib, free_gib, fix));
    return false;
  };
  if (!auto_pool && pool > first_fit) return refuse(first_fit, kv.sizing == PoolSizing::per_slot ? "every slot at the max context" : "the pool");
  if (auto_pool && std::min(auto_fit, first_fit) < slot_pages) return refuse(std::min(auto_fit, first_fit), "one max context");
  p.kv_tokens = pool * kv.page_tokens;
  p.kv_gib = (static_cast<double>(pool) * page + rings) / kGiB;
  return true;
}

// The pool of a MoE load that sizes it before its hot experts (memory::pool_after_experts): its least while experts
// stay cold, else what every routed expert and the step graphs leave, at most every slot at the max context. Each card
// holds its own bytes of every expert, so the pages beside them are the least over the cards (free_gib: card_free_gib).
bool fit_pool_after_experts(const Demand &d, double card_gib, std::span<const double> free_gib, Plan &p) {
  const KvDemand &kv = d.kv;
  const double page = kv.bytes_per_token * static_cast<double>(kv.page_tokens);
  const int64_t one_context = pages_of(d.context, kv.page_tokens), all_pages = static_cast<int64_t>(d.slots) * one_context;
  const double fixed_gib = d.card.weights_gib + d.card.state_gib + p.runtime_gib;
  const auto pages_in = [&](double bytes) { return bytes > 0 ? static_cast<int64_t>(bytes / page) : int64_t{0}; };
  int64_t beside_experts_pages = std::numeric_limits<int64_t>::max(), beside_graphs_pages = beside_experts_pages;
  for (size_t c = 0; c < free_gib.size(); ++c) {
    const double experts = d.experts ? static_cast<double>(d.experts->total) * d.experts->card_bytes(static_cast<int>(c)) : 0.0;
    const double beside_experts = (free_gib[c] - fixed_gib) * kGiB - experts, beside_graphs = beside_experts - kv.grown_keep_gib * kGiB;
    beside_experts_pages = std::min(beside_experts_pages, pages_in(beside_experts));
    beside_graphs_pages = std::min(beside_graphs_pages, pages_in(beside_graphs));
  }
  const PoolAfterExpertsPages pool = pool_after_experts({.least_pages = std::min(pages_of(kv.least_tokens, kv.page_tokens), all_pages),
                                                         .one_context_pages = one_context,
                                                         .all_pages = all_pages,
                                                         .beside_experts_pages = beside_experts_pages,
                                                         .beside_graphs_pages = beside_graphs_pages});
  const int64_t pages = pool.pages;
  if (pool.keeps_graph_room) {
    p.runtime_gib += kv.grown_keep_gib;  // the bound-bucket graphs then take it (it shows in the VRAM total)
    p.pool_keeps_graph_room = true;
  }
  if (fixed_gib >= card_gib) {
    p.findings.push_back(model_exceeds_card(d, card_gib, 0, d.card.reserve_gib));
    return false;
  }
  const double kv_gib = static_cast<double>(pages) * page / kGiB;
  const double beside_kv_gib = d.card.weights_gib + d.card.state_gib + p.runtime_gib;  // (with the grown pool's graphs)
  if (beside_kv_gib + kv_gib > card_gib) {
    p.findings.push_back(kv_exceeds_card("the pool", kv_gib, card_gib - beside_kv_gib, ""));
    return false;
  }
  p.kv_tokens = pages * kv.page_tokens;
  p.kv_gib = kv_gib;
  return true;
}

// The hot experts: what the cards hold after everything else (their keep too, unless the pool's graph room holds it),
// at most every expert; a pinned count is cut to it. Each card holds its own bytes of every hot expert, so the count is
// the least over the cards of (the card's room / its bytes of one expert): memory::pieces_every_card_holds, the load's
// own rule. Once some stay cold the load sets blobs aside for them first, out of the same room on every card, sized by
// how many stay cold before it (ExpertDemand::cold_set_aside). hot_gib and the set-aside in runtime_gib are the
// tightest card's.
void fit_experts(const Demand &d, std::span<const double> free_gib, Plan &p) {
  if (!d.experts) return;
  const ExpertDemand &e = *d.experts;
  if (!p.pool_keeps_graph_room) p.runtime_gib += e.keep_gib;  // (it shows in the VRAM total)
  std::vector<CardRoom> rooms;
  for (size_t c = 0; c < free_gib.size(); ++c)
    rooms.push_back({.room_bytes = (free_gib[c] - d.card.weights_gib - p.kv_gib - d.card.state_gib - p.runtime_gib) * kGiB,
                     .bytes_each = e.card_bytes(static_cast<int>(c))});
  int64_t fit = pieces_every_card_holds(rooms, e.total);
  const int64_t hot_before = e.pinned_hot ? std::min(*e.pinned_hot, fit) : fit;
  if (hot_before < e.total && e.cold_set_aside) {
    for (size_t c = 0; c < rooms.size(); ++c) {
      const double aside = static_cast<double>(e.cold_set_aside(e.total - hot_before, static_cast<int>(c))) * rooms[c].bytes_each;
      rooms[c].room_bytes -= aside;
      p.set_aside_gib.push_back(aside / kGiB);
      if (static_cast<int>(c) == p.tight_card) p.runtime_gib += aside / kGiB;  // (it shows in the VRAM total)
    }
    fit = pieces_every_card_holds(rooms, e.total);
  }
  p.hot_bound_card = card_bounding_pieces(rooms, e.total);
  p.hot_fit = fit;
  p.hot_experts = e.pinned_hot ? std::min(*e.pinned_hot, fit) : fit;
  p.hot_gib = static_cast<double>(p.hot_experts) * p.expert_card_bytes() / kGiB;
  p.cold_gib = static_cast<double>(e.total - p.hot_experts) * e.host_bytes_each / kGiB;
  if (e.pinned_hot && *e.pinned_hot > fit && fit < e.total)
    p.findings.push_back(finding(st::EngineRule::hot_cut, st::Severity::warning,
                                 std::format("only ~{} of these {} hot experts fit the VRAM left (after the KV pool, drafter, scratch and the reserve){}: the "
                                             "load cuts the count to that; auto (empty) does the same",
                                             st::with_commas(fit), st::with_commas(*e.pinned_hot),
                                             expert_parts_differ(e) ? std::format(", card {} bounds them", p.hot_bound_card) : std::string())));
}

// The host RAM: what stays pinned must fit the free RAM with the process's other RAM, the system's share and the load's
// peak; the prefix cache is pinned at start and cut by the load to what is left.
void fit_host(const Demand &d, Plan &p) {
  const HostDemand &h = d.host;
  const HostMemory &host = p.available.host;
  const double room = p.host_room_gib(), held = p.cold_gib + h.embed_gib;
  p.prefix_gib = host.ok ? std::clamp(room + h.load_peak_gib - held, 0.0, h.prefix_gib) : h.prefix_gib;  // (the peak is over before it)
  if (!host.ok) return;
  if (held > room) {
    const std::string fix = d.experts ? "hold more experts in VRAM: fewer slots, a shorter context or a smaller KV pool leave room for them" + std::string(d.experts->pinned_hot ? ", or raise XEN_HOT" : "")
                                      : "free host RAM, or run on more cards";
    st::Finding f = finding(st::EngineRule::host_memory, st::Severity::error,
                            std::format("the load pins {} GiB of host RAM ({}embedding {}), {} GiB are free and {} of them stay for the server process, "
                                        "the system{}",
                                        gib_text(held), d.experts ? "cold experts " + gib_text(p.cold_gib) + ", " : "", gib_text(h.embed_gib),
                                        gib_text(host.available_gib), gib_text(h.process_gib + h.keep_gib + h.load_peak_gib),
                                        h.load_peak_gib > 0 ? " and the load's read-ahead" : ""),
                            fix);
    if (!d.experts) f.keys = {"XEN_PREFIX_CACHE_GIB"};  // (no hot-expert count to change)
    p.findings.push_back(std::move(f));
  } else if (p.prefix_gib < h.prefix_gib) {
    p.findings.push_back(finding(st::EngineRule::prefix_cut, st::Severity::warning,
                                 std::format("only ~{} of the {} GiB prefix cache fit the host RAM left after the pinned weights; the load cuts it to that (fewer "
                                             "remembered conversations)",
                                             gib_text(p.prefix_gib), gib_text(h.prefix_gib))));
  }
}

// A card other processes hold memory on: the plan counts only what is free now.
void note_busy_cards(Plan &p) {
  for (size_t i = 0; i < p.available.cards.size(); ++i) {
    const CardMemory &c = p.available.cards[i];
    if (c.held_gib() < kBusyCardGib) continue;
    p.findings.push_back(finding(st::EngineRule::cards_busy, st::Severity::warning,
                                 std::format("card {} ({}): {} GiB of its VRAM are held by other processes; the plan counts the {} GiB free now", i, c.pci,
                                             gib_text(c.held_gib()), gib_text(c.free_gib)),
                                 "stop the process holding it (a running server) for the whole card"));
  }
}

// Cards of unlike kinds: every card holds the same parts, sized for the tightest, so a larger card's extra memory
// stays free. Judged on the idle figures, so a card another process holds memory on is not taken for a smaller kind.
// Routed experts whose parts differ between the cards (--tp-split) are the one part that follows the cards: the text
// then names the split and the card that bounds the hot experts. The finding goes in at `at`, where the plan's
// findings about the cards stand, though it is written once the experts are placed.
void note_unlike_cards(Plan &p, size_t at) {
  const std::vector<CardMemory> &cards = p.available.cards;
  if (cards.empty()) return;
  const auto smallest = std::ranges::min_element(cards, {}, &CardMemory::idle_free_gib);
  std::string larger;
  for (size_t i = 0; i < cards.size(); ++i) {
    const double extra_gib = cards[i].idle_free_gib - smallest->idle_free_gib;
    if (extra_gib >= kUnlikeCardGib) larger += std::format("{}card {} has {} GiB more", larger.empty() ? "" : ", ", i, gib_text(extra_gib));
  }
  if (larger.empty()) return;
  const bool experts_follow = p.demand.experts && expert_parts_differ(*p.demand.experts);
  const std::string parts =
      experts_follow ? std::format("the routed experts are split {} between the cards (XEN_TP_SPLIT {}) and card {} bounds how many stay in VRAM; every "
                                   "other part is the same on each card, sized for the smallest",
                                   p.demand.split.effective, p.demand.split.requested, p.hot_bound_card)
      : card_weights_differ(p.demand)
          ? std::format("the cards hold unequal parts of the weights ({}, XEN_TP_SPLIT {}) and card {} bounds the KV pool; every other part is the "
                        "same on each card",
                        p.demand.split.effective, p.demand.split.requested, p.tight_card)
          : std::string("every card holds the same parts, sized for the smallest, so that memory stays unused");
  p.findings.insert(p.findings.begin() + static_cast<std::ptrdiff_t>(std::min(at, p.findings.size())),
                    finding(st::EngineRule::cards_unlike, st::Severity::warning,
                            std::format("the cards differ in memory: {} than card {}; {}", larger, smallest - cards.begin(), parts)));
}

}  // namespace

bool cards_differ_in_memory(const Available &a) {
  if (a.cards.empty()) return false;
  const auto [least, most] = std::ranges::minmax_element(a.cards, {}, &CardMemory::idle_free_gib);
  return most->idle_free_gib - least->idle_free_gib >= kUnlikeCardGib;
}

double Plan::vram_used_gib() const { return demand.card.weights_gib + kv_gib + demand.card.state_gib + runtime_gib + hot_gib; }

// A card whose part of an expert is the tightest card's size holds the plan's own hot_gib (to the bit, also in a plan
// read back from JSON, whose figure is rounded); a part of another size is counted in its own bytes.
double Plan::hot_gib_on(int card) const {
  if (!demand.experts || demand.experts->card_bytes(card) == expert_card_bytes()) return hot_gib;
  return static_cast<double>(hot_experts) * demand.experts->card_bytes(card) / kGiB;
}

double Plan::set_aside_gib_on(int card) const { return set_aside_gib.empty() ? 0.0 : set_aside_gib.at(static_cast<size_t>(card)); }

const CardDemand &Plan::card_demand(int card) const { return demand.card_each.empty() ? demand.card : demand.card_each.at(static_cast<size_t>(card)); }

// runtime_gib as `card` holds it: with its own set-aside for the cold experts in place of the tightest card's, and its
// own runtime part in place of the tightest card's (a card that holds the same has runtime_gib itself, to the bit).
double Plan::runtime_gib_on(int card) const {
  const double tight_aside = set_aside_gib_on(tight_card), own_aside = set_aside_gib_on(card);
  const double with_own_aside = own_aside == tight_aside ? runtime_gib : runtime_gib - tight_aside + own_aside;
  const double tight_runtime = demand.card.runtime_gib, own_runtime = card_demand(card).runtime_gib;
  return own_runtime == tight_runtime ? with_own_aside : with_own_aside - tight_runtime + own_runtime;
}

double Plan::vram_used_gib_on(int card) const {
  return card_demand(card).weights_gib + kv_gib + card_demand(card).state_gib + runtime_gib_on(card) + hot_gib_on(card);
}

double Plan::pinned_gib() const { return cold_gib + demand.host.embed_gib + prefix_gib; }

CardParts card_parts(const Plan &p) { return card_parts(p, p.tight_card); }

CardParts card_parts(const Plan &p, int card) {
  // the runtime part holds the reserve (the plan's "scratch"): shown apart, at most what the runtime part holds
  const double runtime_gib = p.runtime_gib_on(card), reserve = std::min(p.demand.card.reserve_gib, runtime_gib);
  return {.weights_gib = p.card_demand(card).weights_gib,
          .slot_state_gib = p.card_demand(card).state_gib,
          .buffers_gib = std::max(0.0, runtime_gib - reserve),
          .hot_experts_gib = p.hot_gib_on(card),
          .kv_pool_gib = p.kv_gib,
          .reserve_gib = reserve};
}

std::vector<double> usable_gib_by_card(const Plan &p) {
  if (p.available.cards.empty()) return std::vector<double>(static_cast<size_t>(std::max(1, p.demand.cards)), p.card_gib);
  std::vector<double> out;
  out.reserve(p.available.cards.size());
  for (const CardMemory &c : p.available.cards) out.push_back(c.free_gib);
  return out;
}

double Plan::host_room_gib() const {
  const HostDemand &h = demand.host;
  return available.host.available_gib - h.process_gib - h.keep_gib - h.load_peak_gib;
}

const settings::Finding *Plan::first_error() const {
  const auto it = std::ranges::find(findings, settings::Severity::error, &settings::Finding::severity);
  return it == findings.end() ? nullptr : &*it;
}

const settings::Finding *Plan::vram_refusal() const {
  const std::string_view id = st::engine_rule(st::EngineRule::memory).id;
  const auto it = std::ranges::find(findings, id, &settings::Finding::rule);
  return it == findings.end() ? nullptr : &*it;
}

namespace {

// The free VRAM of each of the demand's cards, in the server's card order: the reading's own figures when it lists
// exactly those cards, else the tightest card's for every card (no reading: the plan then sizes every card alike).
std::vector<double> card_free_gib(const Demand &d, const Available &a) {
  const size_t cards = static_cast<size_t>(std::max(1, d.cards));
  if (a.cards.size() != cards) return std::vector<double>(cards, a.tightest_free_gib());
  std::vector<double> free_gib;
  for (const CardMemory &c : a.cards) free_gib.push_back(c.free_gib);
  return free_gib;
}

// The card that bounds the pool, of free_gib's cards: the least free VRAM, or with the cards' own parts
// (Demand::card_each) the least free VRAM past them; the first of equals.
int tightest_card(const Demand &d, std::span<const double> free_gib) {
  if (d.card_each.size() != free_gib.size()) return static_cast<int>(std::ranges::min_element(free_gib) - free_gib.begin());
  const auto room_gib = [&](size_t c) { return free_gib[c] - d.card_each[c].weights_gib - d.card_each[c].state_gib - d.card_each[c].runtime_gib; };
  size_t tight = 0;
  for (size_t c = 1; c < free_gib.size(); ++c)
    if (room_gib(c) < room_gib(tight)) tight = c;
  return static_cast<int>(tight);
}

}  // namespace

Plan fit(const Demand &asked, const Available &a) {
  const std::vector<double> free_gib = card_free_gib(asked, a);
  const int tight_card = tightest_card(asked, free_gib);
  const bool own_parts = asked.card_each.size() == free_gib.size();
  Demand d = asked;
  if (own_parts) d.card = d.card_each[static_cast<size_t>(tight_card)];
  Plan p{.demand = d,
         .available = a,
         .card_gib = own_parts ? free_gib[static_cast<size_t>(tight_card)] : a.tightest_free_gib(),
         .tight_card = tight_card,
         .runtime_gib = d.card.runtime_gib + d.card.reserve_gib};
  note_busy_cards(p);
  const size_t unlike_cards_at = p.findings.size();
  const bool pool_ok = d.kv.sizing == PoolSizing::after_experts ? fit_pool_after_experts(d, p.card_gib, free_gib, p) : fit_pool(d, p.card_gib, p);
  if (pool_ok) fit_experts(d, free_gib, p);
  else if (d.experts) p.cold_gib = static_cast<double>(d.experts->total) * d.experts->host_bytes_each / kGiB;  // none placed: all cold
  note_unlike_cards(p, unlike_cards_at);
  fit_host(d, p);
  return p;
}

std::string fitting_values(const Demand &asked, const DemandOf &demand_of, const Available &a) {
  Available spare = a;
  for (CardMemory &c : spare.cards) c.free_gib -= kNamedFitSpareGib;
  const auto fits = [&](const Variation &v) {
    const std::optional<Demand> d = demand_of(v);
    if (!d) return false;
    const Plan p = fit(*d, spare);
    return std::ranges::none_of(p.findings, [](const st::Finding &f) { return f.rule == st::engine_rule(st::EngineRule::memory).id; });
  };
  // a pool of a set size names its own largest; the alternatives here take the auto pool, which sizes itself
  const bool pinned_pool = asked.kv.sizing == PoolSizing::fixed;
  if (pinned_pool && fits({.auto_pool = true})) return "XEN_KV_POOL_TOKENS=auto fits";
  const auto slots = largest_fitting(asked.slots, 1, [&](int64_t s) { return fits({.slots = static_cast<int>(s), .auto_pool = pinned_pool}); });
  const auto context = largest_fitting(asked.context, kContextStep, [&](int64_t c) { return fits({.context = c, .auto_pool = pinned_pool}); });
  const char *pool = pinned_pool ? " and XEN_KV_POOL_TOKENS=auto" : "";
  std::string out;
  if (slots) out = std::format("XEN_SLOTS={} at XEN_CONTEXT={}{}", *slots, asked.context, pool);
  if (context) out += std::format("{}XEN_CONTEXT={} at XEN_SLOTS={}{}", out.empty() ? "" : ", or ", *context, asked.slots, pool);
  if (out.empty()) return std::format("no fewer slots (XEN_SLOTS={}) and no shorter max context (XEN_CONTEXT={}) fit", asked.slots, asked.context);
  return std::format("XEN_SLOTS={} with XEN_CONTEXT={} does not fit; the largest that fit: {}", asked.slots, asked.context, out);
}

std::string refusal_text(const settings::Finding &f) { return f.fix.empty() ? f.message : f.message + "; " + f.fix; }

}  // namespace xenithium::memory
