// Xenithium · gate memory: the memory calculator (memory/plan.hpp) on demands and machines written out here.
// Written for this engine. Host only: the dense pool sized to the VRAM left and capped at every slot's context; a pool
// of a set size refused with the most it can hold; a model whose fixed part exceeds the card; the MoE pool kept at its
// least while experts stay cold, the hot experts after it, a pinned hot count cut, the step graphs' room kept under the
// least once every expert is hot; the host RAM: the prefix cache pinned at start and cut to the RAM left, the pinned set
// past the free RAM refused; a card other processes hold memory on; cards of unlike memory; the idle figures of cards
// emulated one by one; the largest values a refusal names; the JSON a front end reads back, the split by card; a dense
// load whose cards hold parts of unlike bytes; the words every front end prints.
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

#include "xenithium/memory/plan.hpp"
#include "xenithium/memory/pool_after_experts.hpp"
#include "xenithium/settings/rule.hpp"

namespace {

namespace mem = xenithium::memory;
namespace st = xenithium::settings;

int g_checks = 0, g_failures = 0;
#define CHECK(cond, ...)                                \
  do {                                                  \
    ++g_checks;                                         \
    if (!(cond)) {                                      \
      ++g_failures;                                     \
      std::printf("[FAIL] %s:%d: ", __FILE__, __LINE__); \
      std::printf(__VA_ARGS__);                         \
      std::printf("\n");                                \
    }                                                   \
  } while (0)

bool has(const std::string &s, const char *part) { return s.find(part) != std::string::npos; }

// A B70's idle free memory (util::kCards), the figure every card of these cases starts from.
constexpr double kIdleGib = 31.85;
constexpr double kMiB = 1048576.0;

mem::Available idle_cards(int cards, double host_available_gib = 50) {
  mem::Available a{.host = {.total_gib = 60, .available_gib = host_available_gib, .ok = true}};
  for (int i = 0; i < cards; ++i) a.cards.push_back({.pci = "card" + std::to_string(i), .free_gib = kIdleGib, .idle_free_gib = kIdleGib});
  return a;
}

// A dense model on two cards: 10 GiB weights, 1 GiB state, 1.5 GiB runtime, a 16 KiB KV token (1 MiB pages).
mem::Demand dense(mem::PoolSizing sizing, int slots, int64_t context, int64_t asked = 0) {
  return {.arch = "dense",
          .cards = 2,
          .slots = slots,
          .context = context,
          .card = {.weights_gib = 10, .state_gib = 1, .runtime_gib = 1.5, .reserve_gib = 0.25},
          .kv = {.sizing = sizing, .bytes_per_token = 16384, .page_tokens = 64, .asked_tokens = asked, .first_check_keep_gib = 1.26, .auto_keep_gib = 0.25},
          .host = {.embed_gib = 2, .prefix_gib = 8, .process_gib = 2.5, .keep_gib = 2}};
}

// A MoE model: 24,576 experts of 1 MiB per card (2 MiB pinned while cold), an 8 KiB KV token (0.5 MiB pages).
mem::Demand moe(std::optional<int64_t> pinned_hot = std::nullopt) {
  return {.arch = "moe",
          .cards = 2,
          .slots = 16,
          .context = 524288,
          .card = {.weights_gib = 3, .runtime_gib = 4, .reserve_gib = 0.25},
          .kv = {.sizing = mem::PoolSizing::after_experts, .bytes_per_token = 8192, .page_tokens = 64, .least_tokens = 524288, .first_check_keep_gib = 0.25,
                 .grown_keep_gib = 0.5},
          .experts = mem::ExpertDemand{.total = 24576,
                                       .moe_layers = 48,
                                       .card_bytes_each = {kMiB, kMiB},
                                       .host_bytes_each = 2 * kMiB,
                                       .pinned_hot = pinned_hot},
          .host = {.embed_gib = 1, .prefix_gib = 8, .process_gib = 2.5, .keep_gib = 2}};
}

const st::Finding *finding_of(const mem::Plan &p, st::EngineRule r) {
  for (const st::Finding &f : p.findings)
    if (f.rule == st::engine_rule(r).id) return &f;
  return nullptr;
}

// `json` without one member ("key": a number, a string or an array without arrays inside) and the comma before it.
std::string without_member(std::string json, const std::string &key) {
  const std::string lead = ",\"" + key + "\":";
  const size_t at = json.find(lead);
  if (at == std::string::npos) return json;
  const size_t value = at + lead.size();
  const size_t end = json[value] == '[' ? json.find(']', value) + 1 : json[value] == '"' ? json.find('"', value + 1) + 1 : json.find_first_of(",}", value);
  return json.erase(at, end - at);
}

void test_dense_pool() {
  // room = 31.85 - 10 - 1 - 1.5 = 19.35 GiB; the auto pool keeps the reserve: 19.1 GiB = 19,558 pages of 1 MiB
  const mem::Plan p = mem::fit(dense(mem::PoolSizing::vram_left, 8, 262144), idle_cards(2));
  CHECK(!p.first_error() && p.kv_tokens == 19558 * 64, "auto pool: the VRAM left after the reserve (%lld tokens)", static_cast<long long>(p.kv_tokens));
  CHECK(std::fabs(p.runtime_gib - 1.75) < 1e-12 && std::fabs(p.vram_used_gib() - (12.5 + 0.25 + p.kv_gib)) < 1e-9, "the reserve shows in the runtime part");
  const mem::Plan capped = mem::fit(dense(mem::PoolSizing::vram_left, 4, 262144), idle_cards(2));
  CHECK(capped.kv_tokens == 4 * 262144, "auto pool: at most every slot at the max context (%lld)", static_cast<long long>(capped.kv_tokens));
  const mem::Plan per_slot = mem::fit(dense(mem::PoolSizing::per_slot, 4, 262144), idle_cards(2));
  CHECK(!per_slot.first_error() && per_slot.kv_tokens == 4 * 262144, "per-slot pool: every slot's context");
}

void test_dense_refusals() {
  // the first check keeps 1.26 GiB: 18.09 GiB = 18,524 pages hold 1,185,536 tokens
  const mem::Plan big = mem::fit(dense(mem::PoolSizing::fixed, 4, 262144, 30000000), idle_cards(2));
  const st::Finding *f = big.first_error();
  CHECK(f && f->rule == "memory.does-not-fit" && has(f->message, "XEN_KV_POOL_TOKENS=30000000 holds at most 1185536 tokens here"),
        "a set pool past the card names the most it holds (%s)", f ? f->message.c_str() : "none");
  mem::Demand heavy = dense(mem::PoolSizing::vram_left, 4, 262144);
  heavy.card.weights_gib = 31;
  const mem::Plan heavy_plan = mem::fit(heavy, idle_cards(2));
  const st::Finding *g = heavy_plan.first_error();
  CHECK(g && has(g->message, "the model does not fit") && has(g->message, "weights 31.00"), "fixed part past the card (%s)", g ? g->message.c_str() : "none");
  // one max context of 8,388,608 tokens (128 GiB of KV) never fits: the longest context at 4 slots does, with 0.75 GiB
  // to spare: 17.34 GiB = 17,756 pages = 1,136,384 tokens, in whole steps of 1,024 tokens 1,135,616
  const mem::Demand huge = dense(mem::PoolSizing::vram_left, 4, 8388608);
  const mem::Plan hp = mem::fit(huge, idle_cards(2));
  CHECK(hp.first_error() && has(hp.first_error()->message, "one max context"), "an auto pool below one max context is refused");
  const mem::DemandOf at = [](const mem::Variation &v) -> std::optional<mem::Demand> {
    return dense(mem::PoolSizing::vram_left, v.slots.value_or(4), v.context.value_or(8388608));
  };
  const std::string fix = mem::fitting_values(huge, at, idle_cards(2));
  CHECK(has(fix, "XEN_CONTEXT=1135616 at XEN_SLOTS=4") && !has(fix, "XEN_SLOTS=3"), "the fitting values: the longest context, no fewer slots (%s)", fix.c_str());
}

void test_moe() {
  // the pool's least (8,192 pages = 4 GiB): the 0.1 GiB every expert leaves is below it; the hot experts after it fill
  // 31.85 - 3 - 4 - 4.25 = 20.6 GiB = 21,094 experts; 3,482 stay cold (2 MiB pinned each)
  const mem::Plan p = mem::fit(moe(), idle_cards(2));
  CHECK(!p.first_error() && p.kv_tokens == 524288 && p.hot_experts == 21094, "MoE: the least pool, then the hot experts (%lld tokens, %lld hot)",
        static_cast<long long>(p.kv_tokens), static_cast<long long>(p.hot_experts));
  CHECK(std::fabs(p.cold_gib - 3482 * 2.0 / 1024) < 1e-9, "MoE: the cold experts' pinned RAM (%.3f GiB)", p.cold_gib);
  const mem::Plan pinned = mem::fit(moe(23000), idle_cards(2));
  CHECK(pinned.hot_experts == 21094 && finding_of(pinned, st::EngineRule::hot_cut), "a pinned hot count past the fit is cut, with a warning");
  CHECK(!finding_of(mem::fit(moe(20000), idle_cards(2)), st::EngineRule::hot_cut), "a pinned hot count within the fit: no warning");
  const mem::Plan fewer = mem::fit(moe(20000), idle_cards(2));
  CHECK(fewer.hot_experts == 20000 && fewer.hot_fit == 21094 && p.hot_fit == p.hot_experts,
        "the most that fit stays known below a pinned count (%lld hot of %lld that fit)", static_cast<long long>(fewer.hot_experts),
        static_cast<long long>(fewer.hot_fit));
  mem::Available roomy = idle_cards(2);
  for (mem::CardMemory &c : roomy.cards) c.free_gib = c.idle_free_gib = 60;  // every expert fits: the pool grows into the rest
  const mem::Plan grown = mem::fit(moe(), roomy);
  CHECK(grown.kv_tokens > 524288 && grown.hot_experts == 24576 && std::fabs(grown.runtime_gib - 4.75) < 1e-12,
        "MoE on a large card: the pool grows past its least and keeps its graphs' share free");
  // the slots' state is held beside the grown pool too: the pool gives it up (within a page), every expert stays hot
  mem::Demand with_state = moe();
  with_state.card.state_gib = 1.5;
  const mem::Plan grown_state = mem::fit(with_state, roomy);
  CHECK(grown_state.hot_experts == 24576 && std::fabs(grown.kv_gib - grown_state.kv_gib - 1.5) < 0.5 / 1024,
        "MoE on a large card: the grown pool leaves the state's VRAM (%.4f -> %.4f GiB, %lld hot)", grown.kv_gib, grown_state.kv_gib,
        static_cast<long long>(grown_state.hot_experts));
  // every expert hot beside the least (4 contexts of 131,072 = 4 GiB) but not with the graphs' 0.5 GiB too: the pool
  // gives up the graphs' room under its least (4.25 - 0.5 GiB = 7,680 pages), every expert stays hot
  mem::Demand short_ctx = moe();
  short_ctx.context = 131072;
  mem::Available tight = idle_cards(2);
  for (mem::CardMemory &c : tight.cards) c.free_gib = c.idle_free_gib = 3 + 4.25 + 24 + 4.25;
  const mem::Plan yielded = mem::fit(short_ctx, tight);
  CHECK(!yielded.first_error() && yielded.kv_tokens == 7680 * 64 && yielded.hot_experts == 24576 && std::fabs(yielded.runtime_gib - 4.75) < 1e-12,
        "MoE, every expert hot beside the least: the pool keeps the graphs' room under its least (%lld tokens, %lld hot)",
        static_cast<long long>(yielded.kv_tokens), static_cast<long long>(yielded.hot_experts));
  // the experts' keep (a drafter's warm-up graphs, 0.25 GiB): out of the hot experts while some stay cold (256 fewer of
  // 1 MiB); inside the graphs' room, counted once, when the pool keeps that room
  mem::Demand keep = moe();
  keep.experts->keep_gib = 0.25;
  const mem::Plan kept_cold = mem::fit(keep, idle_cards(2));
  CHECK(kept_cold.kv_tokens == 524288 && kept_cold.hot_experts == 21094 - 256 && std::fabs(kept_cold.runtime_gib - 4.5) < 1e-12,
        "experts cold: their keep comes out of the hot experts (%lld hot)", static_cast<long long>(kept_cold.hot_experts));
  keep.kv.grown_keep_gib = 0.5 + 0.25;
  const mem::Plan kept_grown = mem::fit(keep, roomy);
  CHECK(kept_grown.pool_keeps_graph_room && kept_grown.hot_experts == 24576 && std::fabs(kept_grown.runtime_gib - 5.0) < 1e-12,
        "every expert hot: the keep is in the graphs' room, counted once (%.3f GiB runtime)", kept_grown.runtime_gib);
  // the cold experts' set-aside follows how many stay cold before it (an auto fetch sizes itself from them): 3,482 cold
  // before it, one blob each per 10 of them = 349 blobs (1 MiB) out of the hot experts; none while every expert is hot
  mem::Demand aside = moe();
  int64_t asked_cold = -1;
  aside.experts->cold_set_aside = [&asked_cold](int64_t cold, int) { return asked_cold = cold, (cold + 9) / 10; };
  const mem::Plan set_aside = mem::fit(aside, idle_cards(2));
  CHECK(asked_cold == 3482 && set_aside.hot_experts == 21094 - 349 && std::fabs(set_aside.runtime_gib - (4.25 + 349 / 1024.0)) < 1e-12,
        "experts cold: the set-aside is sized from the experts cold before it (%lld cold asked, %lld hot)", static_cast<long long>(asked_cold),
        static_cast<long long>(set_aside.hot_experts));
  asked_cold = -1;
  CHECK(mem::fit(aside, roomy).hot_experts == 24576 && asked_cold == -1, "every expert hot: no set-aside asked for");
  // the rule itself: cold experts keep the least; never under one context, and then no graph room is counted
  constexpr mem::PoolAfterExpertsRoom kRoom{.least_pages = 100, .one_context_pages = 25, .all_pages = 400, .beside_experts_pages = 90, .beside_graphs_pages = 80};
  CHECK(mem::pool_after_experts(kRoom).pages == 100 && !mem::pool_after_experts(kRoom).keeps_graph_room, "experts cold beside the least: the least");
  constexpr mem::PoolAfterExpertsRoom kHot{.least_pages = 100, .one_context_pages = 25, .all_pages = 400, .beside_experts_pages = 105, .beside_graphs_pages = 95};
  CHECK(mem::pool_after_experts(kHot).pages == 95 && mem::pool_after_experts(kHot).keeps_graph_room, "every expert hot: the graphs' room under the least");
  constexpr mem::PoolAfterExpertsRoom kTiny{.least_pages = 30, .one_context_pages = 25, .all_pages = 400, .beside_experts_pages = 30, .beside_graphs_pages = 20};
  CHECK(mem::pool_after_experts(kTiny).pages == 25 && !mem::pool_after_experts(kTiny).keeps_graph_room, "never under one context");
}

// Each card holds its own bytes of every hot expert: the count is the least over the cards of (the card's room / its
// bytes of one expert), each card with its own free memory; the per-card figures are the tightest card's.
void test_expert_bytes_per_card() {
  constexpr double kB60IdleGib = 23.85;
  mem::Available pair = idle_cards(2);  // a larger card and a smaller one
  pair.cards[1].free_gib = pair.cards[1].idle_free_gib = kB60IdleGib;
  mem::Available tight_pair = idle_cards(2);  // two of the smaller
  for (mem::CardMemory &c : tight_pair.cards) c.free_gib = c.idle_free_gib = kB60IdleGib;
  // one size on both cards: the tightest card bounds the count, as on two cards of its kind (room 12.6 GiB of 1 MiB)
  const mem::Plan even = mem::fit(moe(), pair), both_tight = mem::fit(moe(), tight_pair);
  CHECK(even.tight_card == 1 && even.hot_experts == 12902 && even.hot_experts == both_tight.hot_experts && even.hot_gib == both_tight.hot_gib &&
            even.kv_tokens == both_tight.kv_tokens && even.cold_gib == both_tight.cold_gib && even.runtime_gib == both_tight.runtime_gib,
        "one expert size on unlike cards: the smaller card's plan (%lld hot, card %d)", static_cast<long long>(even.hot_experts), even.tight_card);
  // 1.25 MiB each against 1.5 : 1 MiB with the larger part on the larger card (the same host bytes): the smaller card
  // holds 12.6 GiB / 1.25 MiB = 10,321 or / 1 MiB = 12,902, the larger 20.6 GiB / 1.5 MiB = 14,062
  auto with_bytes = [](double card0, double card1) {
    mem::Demand d = moe();
    d.experts->card_bytes_each = {card0, card1};
    d.experts->host_bytes_each = card0 + card1;
    return d;
  };
  const mem::Plan halves = mem::fit(with_bytes(1.25 * kMiB, 1.25 * kMiB), pair), wide_on_large = mem::fit(with_bytes(1.5 * kMiB, kMiB), pair);
  CHECK(halves.hot_experts == 10321 && wide_on_large.hot_experts == 12902 && wide_on_large.hot_fit == 12902,
        "the larger part on the larger card: the least over the cards (%lld hot against %lld at equal parts)",
        static_cast<long long>(wide_on_large.hot_experts),
        static_cast<long long>(halves.hot_experts));
  CHECK(wide_on_large.expert_card_bytes() == kMiB && std::fabs(wide_on_large.hot_gib - 12902 / 1024.0) < 1e-12 &&
            std::fabs(wide_on_large.cold_gib - (24576 - 12902) * 2.5 / 1024.0) < 1e-12,
        "the per-card figures are the tightest card's, in its own expert bytes; a cold expert pins every card's part");
  // the larger part on the smaller card: that card bounds the count at 12.6 GiB / 1.5 MiB
  const mem::Plan wide_on_small = mem::fit(with_bytes(kMiB, 1.5 * kMiB), pair);
  CHECK(wide_on_small.hot_experts == 8601, "the larger part on the smaller card: %lld hot", static_cast<long long>(wide_on_small.hot_experts));
  // like cards: the card with the larger part bounds the count (20.6 GiB / 1.5 MiB)
  const mem::Plan like = mem::fit(with_bytes(1.5 * kMiB, kMiB), idle_cards(2));
  CHECK(like.hot_experts == 14062 && like.tight_card == 0, "like cards: the larger part bounds the count (%lld hot)", static_cast<long long>(like.hot_experts));
  // the cold experts' set-aside is each card's own blobs out of its own room: 100 blobs of 1.5 MiB on card 0, 200 of
  // 1 MiB on card 1 -> min(14,062.9 - 100, 12,902.4 - 200) hot, the tightest card's 200 MiB in the runtime
  mem::Demand aside = with_bytes(1.5 * kMiB, kMiB);
  aside.experts->cold_set_aside = [](int64_t, int card) { return card == 0 ? int64_t{100} : int64_t{200}; };
  const mem::Plan set_aside = mem::fit(aside, pair);
  CHECK(set_aside.hot_experts == 12702 && std::fabs(set_aside.runtime_gib - (4.25 + 200 / 1024.0)) < 1e-12,
        "the set-aside per card, in the card's own bytes (%lld hot, %.4f GiB runtime)", static_cast<long long>(set_aside.hot_experts), set_aside.runtime_gib);
  // the auto pool beside every expert: each card's own expert bytes leave it, the least over the cards. 24,576 experts
  // of 0.5 : 0.25 MiB leave 31.85 - 7.25 - 12 = 12.6 GiB on card 0 and 23.85 - 7.25 - 6 = 10.6 GiB on card 1; the
  // graphs' 0.5 GiB off the smaller room: 10.1 GiB of 0.5 MiB pages
  const mem::Plan grown = mem::fit(with_bytes(0.5 * kMiB, 0.25 * kMiB), pair);
  CHECK(grown.hot_experts == 24576 && grown.pool_keeps_graph_room && grown.kv_tokens == static_cast<int64_t>(10.1 * 2048) * 64,
        "every expert hot: the pool takes the least room over the cards (%lld tokens)", static_cast<long long>(grown.kv_tokens));
  // the plan's JSON keeps the tightest card's expert size in its old key and lists each card's own beside it
  mem::Plan back;
  const std::vector<double> each_card = {1.5 * kMiB, kMiB};
  CHECK(mem::from_json(mem::to_json(wide_on_large), back) && back.demand.experts->card_bytes_each == each_card && back.expert_card_bytes() == kMiB &&
            back.demand.experts->host_bytes_each == 2.5 * kMiB && back.hot_experts == 12902,
        "the JSON carries each card's expert bytes, the tightest card's in the old key, and every card's pinned bytes");
}

void test_host() {
  // pinned for the process's life: cold 6.8 + embedding 1; room = 20 - 2.5 - 2 = 15.5; the prefix cache gets 7.7 of 8
  const mem::Plan p = mem::fit(moe(), idle_cards(2, 20));
  CHECK(!p.first_error() && finding_of(p, st::EngineRule::prefix_cut) && std::fabs(p.prefix_gib - (15.5 - p.cold_gib - 1)) < 1e-9,
        "the prefix cache is cut to the RAM left (%.3f GiB)", p.prefix_gib);
  CHECK(std::fabs(p.pinned_gib() - (p.cold_gib + 1 + p.prefix_gib)) < 1e-12, "the prefix cache counts as pinned");
  const mem::Plan none = mem::fit(moe(), idle_cards(2, 10));
  const st::Finding *f = none.first_error();
  CHECK(f && f->rule == "memory.host-ram" && has(f->message, "cold experts") && none.prefix_gib == 0, "pinned RAM past the free RAM is an error (%s)",
        f ? f->message.c_str() : "none");
  mem::Demand peak = moe();
  peak.host.load_peak_gib = 9;
  CHECK(finding_of(mem::fit(peak, idle_cards(2, 20)), st::EngineRule::host_memory), "the load's read-ahead counts against the free RAM");
  CHECK(!finding_of(mem::fit(moe(), idle_cards(2, 50)), st::EngineRule::prefix_cut), "enough RAM: the whole prefix cache, no warning");
}

void test_busy_cards() {
  mem::Available a = idle_cards(2);
  a.cards[1].free_gib = 20;
  a.cards[1].source = mem::Source::measured;
  const mem::Plan p = mem::fit(dense(mem::PoolSizing::vram_left, 8, 262144), a);
  const st::Finding *f = finding_of(p, st::EngineRule::cards_busy);
  CHECK(f && has(f->message, "card 1") && p.card_gib == 20, "a card other processes hold memory on: a warning, the plan on what is free (%s)",
        f ? f->message.c_str() : "none");
  CHECK(!finding_of(mem::fit(dense(mem::PoolSizing::vram_left, 8, 262144), idle_cards(2)), st::EngineRule::cards_busy), "idle cards: no warning");
}

// A B70 beside a B60 (8 GiB less): the plan fills each card as the smaller one and names the memory left unused.
void test_unlike_cards() {
  constexpr double kSmallIdleGib = kIdleGib - 8;
  mem::Available a = idle_cards(2);
  a.cards[1].free_gib = a.cards[1].idle_free_gib = kSmallIdleGib;
  const mem::Plan p = mem::fit(dense(mem::PoolSizing::vram_left, 8, 262144), a);
  const st::Finding *f = finding_of(p, st::EngineRule::cards_unlike);
  CHECK(f && f->severity == st::Severity::warning && has(f->message, "card 0 has 8.0 GiB more than card 1") && p.card_gib == kSmallIdleGib &&
            !finding_of(p, st::EngineRule::cards_busy),
        "unlike cards: a warning naming the larger card's extra memory, the plan on the smaller card's (%s)", f ? f->message.c_str() : "none");
  mem::Available four = idle_cards(4);
  four.cards[1].free_gib = four.cards[1].idle_free_gib = kSmallIdleGib;
  const st::Finding *g = finding_of(mem::fit(dense(mem::PoolSizing::vram_left, 8, 262144), four), st::EngineRule::cards_unlike);
  CHECK(g && has(g->message, "card 0 has 8.0 GiB more, card 2 has 8.0 GiB more, card 3 has 8.0 GiB more than card 1"), "unlike cards: every larger card is named (%s)",
        g ? g->message.c_str() : "none");
  mem::Available busy = idle_cards(2);
  busy.cards[1].free_gib = kSmallIdleGib;  // a like card another process holds 8 GiB on
  CHECK(!finding_of(mem::fit(dense(mem::PoolSizing::vram_left, 8, 262144), busy), st::EngineRule::cards_unlike) &&
            !finding_of(mem::fit(dense(mem::PoolSizing::vram_left, 8, 262144), idle_cards(2)), st::EngineRule::cards_unlike),
        "like cards, idle or busy: no unlike-cards warning");
}

// The cards' idle figures without a reading (--plan idle): each card as XEN_EMU_CARD names it, by the server's card number.
void test_read_available_emulated() {
  constexpr double kB60IdleGib = 23.85, kB50IdleGib = 15.85;
  const mem::Available alike = mem::read_available({.cards = 2, .emu_card = "b60", .figures = mem::CardFigures::idle});
  CHECK(alike.cards.size() == 2 && alike.cards[0].free_gib == kB60IdleGib && alike.cards[1].free_gib == kB60IdleGib, "one key: every card as a B60");
  const mem::Available pair = mem::read_available({.cards = 2, .emu_card = "b50,b60", .figures = mem::CardFigures::idle});
  CHECK(pair.cards.size() == 2 && pair.cards[0].idle_free_gib == kB50IdleGib && pair.cards[1].idle_free_gib == kB60IdleGib &&
            pair.tightest_free_gib() == kB50IdleGib,
        "one key per card: card 0 as a B50, card 1 as a B60, the tightest is the B50");
  const mem::Available one = mem::read_available({.cards = 1, .first_card = 1, .emu_card = "b50,b60", .figures = mem::CardFigures::idle});
  CHECK(one.cards.size() == 1 && one.cards[0].free_gib == kB60IdleGib, "a one-card setup on card 1 takes card 1's key");
  const mem::Available past = mem::read_available({.cards = 4, .emu_card = "b50,b60", .figures = mem::CardFigures::idle});
  const mem::Available plain = mem::read_available({.cards = 4, .emu_card = "off", .figures = mem::CardFigures::idle});
  CHECK(past.cards.size() == 4 && past.cards[2].free_gib == plain.cards[2].free_gib && past.cards[3].free_gib == plain.cards[3].free_gib,
        "cards past the list's end are planned as they are");
}

void test_json() {
  const mem::Plan p = mem::fit(moe(23000), idle_cards(2, 20));
  mem::Plan back;
  CHECK(mem::from_json(mem::to_json(p), back), "the JSON reads back");
  CHECK(back.kv_tokens == p.kv_tokens && back.hot_experts == p.hot_experts && back.demand.experts && back.demand.experts->total == 24576 &&
            back.available.cards.size() == 2 && back.findings.size() == p.findings.size(),
        "the JSON keeps the pool, the experts, the cards and the findings");
  CHECK(back.hot_fit == p.hot_fit && back.hot_fit >= back.hot_experts && back.demand.experts->card_bytes_each == p.demand.experts->card_bytes_each &&
            back.demand.experts->host_bytes_each == p.demand.experts->host_bytes_each && back.demand.experts->pinned_hot == p.demand.experts->pinned_hot,
        "the JSON keeps what prices moving experts: the most that fit, the count asked, one expert's VRAM and host bytes");
  CHECK(std::fabs(back.vram_used_gib() - p.vram_used_gib()) < 1e-3 && std::fabs(back.pinned_gib() - p.pinned_gib()) < 2e-3 &&
            std::fabs(back.host_room_gib() - p.host_room_gib()) < 2e-3,
        "the figures a front end shows read back to 3 decimals");
  CHECK(has(mem::to_json(p), "{\"arch\":\"moe\",\"exact\":false,\"cards\":2,\"card_gib\":31.850,"), "the first fields keep --plan's earlier names");
  CHECK(!mem::from_json("{\"arch\":\"\"}", back) && !mem::from_json("not json", back), "not a plan: false");
  mem::Demand counted = moe(23000);
  counted.decode_step_bytes = 2.5e9;
  mem::Plan counted_back;
  CHECK(!back.demand.decode_step_bytes && mem::from_json(mem::to_json(mem::fit(counted, idle_cards(2, 20))), counted_back) &&
            counted_back.demand.decode_step_bytes == 2.5e9,
        "the decode step's bytes read back, and stay unset when the runtime counts none");
}

// A split of every expert that gives the cards parts of unlike bytes (--tp-split): each card's own figures, the card
// that bounds the hot count, the split in the plan's words and JSON, and the table a pair of unlike cards holds the most
// experts at.
void test_uneven_expert_split() {
  constexpr double kB60IdleGib = 23.85;
  mem::Available pair = idle_cards(2);  // a larger card and a smaller one: 20.6 GiB and 12.6 GiB of room for the experts
  pair.cards[1].free_gib = pair.cards[1].idle_free_gib = kB60IdleGib;
  auto split_at = [](double card0_mib, double card1_mib, std::optional<int64_t> pinned_hot = std::nullopt) {
    mem::Demand d = moe(pinned_hot);
    d.experts->card_bytes_each = {card0_mib * kMiB, card1_mib * kMiB};
    d.experts->host_bytes_each = (card0_mib + card1_mib) * kMiB;
    d.split = {.requested = "3:2", .effective = "384:256 of 640 expert columns"};
    return d;
  };
  // which cards count as unlike: by what an idle card of each kind has free, never by what a process holds now
  mem::Available busy = idle_cards(2);
  busy.cards[1].free_gib = kB60IdleGib;
  CHECK(mem::cards_differ_in_memory(pair) && !mem::cards_differ_in_memory(idle_cards(2)) && !mem::cards_differ_in_memory(busy) &&
            !mem::cards_differ_in_memory(mem::Available{}),
        "cards differ in memory by their kinds' idle figures: an unlike pair, not like cards (idle or busy), not without a reading");
  // the count per table of parts, as a resolver ranks them: on the unlike pair 1.5 : 1 holds the most, like cards
  // hold the most at equal parts
  const int64_t pair_even = mem::fit(split_at(1.25, 1.25), pair).hot_fit, pair_wide = mem::fit(split_at(1.5, 1), pair).hot_fit;
  const int64_t pair_wider = mem::fit(split_at(1.75, 0.75), pair).hot_fit, pair_narrow = mem::fit(split_at(1, 1.5), pair).hot_fit;
  CHECK(pair_even == 10321 && pair_wide == 12902 && pair_wider == 12053 && pair_narrow == 8601,
        "an unlike pair: 1.5 : 1 holds the most experts (%lld; equal parts %lld, 1.75 : 0.75 %lld, 1 : 1.5 %lld)", static_cast<long long>(pair_wide),
        static_cast<long long>(pair_even), static_cast<long long>(pair_wider), static_cast<long long>(pair_narrow));
  const int64_t like_even = mem::fit(split_at(1.25, 1.25), idle_cards(2)).hot_fit, like_wide = mem::fit(split_at(1.5, 1), idle_cards(2)).hot_fit;
  CHECK(like_even == 16875 && like_wide == 14062, "like cards: equal parts hold the most (%lld against %lld)", static_cast<long long>(like_even),
        static_cast<long long>(like_wide));
  // the card that bounds the count is not always the tightest: 2 : 0.5 MiB leaves card 1 room for every expert, and
  // card 0 holds 20.6 GiB / 2 MiB
  const mem::Plan lopsided = mem::fit(split_at(2, 0.5), pair);
  CHECK(lopsided.tight_card == 1 && lopsided.hot_bound_card == 0 && lopsided.hot_experts == 10547, "2 : 0.5 MiB: card 0 bounds %lld hot, card 1 is the tightest",
        static_cast<long long>(lopsided.hot_experts));
  const mem::Plan wide = mem::fit(split_at(1.5, 1), pair);
  CHECK(wide.tight_card == 1 && wide.hot_bound_card == 1, "1.5 : 1 MiB: the smaller card bounds the count");
  // each card's own figures: the tightest card's are the plan's scalars to the bit, the other card counts its own bytes
  CHECK(lopsided.hot_gib_on(1) == lopsided.hot_gib && lopsided.vram_used_gib_on(1) == lopsided.vram_used_gib() &&
            std::fabs(lopsided.hot_gib_on(0) - 10547 * 2 / 1024.0) < 1e-12 &&
            std::fabs(lopsided.vram_used_gib_on(0) - (lopsided.vram_used_gib() - lopsided.hot_gib + lopsided.hot_gib_on(0))) < 1e-9,
        "per card: card 1's figures are the scalars, card 0 holds %.3f GiB of hot experts", lopsided.hot_gib_on(0));
  // the set-aside per card in the card's own bytes: 100 blobs of 1.5 MiB on card 0, 200 of 1 MiB on card 1
  mem::Demand aside = split_at(1.5, 1);
  aside.experts->cold_set_aside = [](int64_t, int card) { return card == 0 ? int64_t{100} : int64_t{200}; };
  const mem::Plan set_aside = mem::fit(aside, pair);
  const mem::CardParts wide_card = mem::card_parts(set_aside, 0), tight_card = mem::card_parts(set_aside, 1), plain = mem::card_parts(set_aside);
  const double wide_sum = wide_card.weights_gib + wide_card.slot_state_gib + wide_card.buffers_gib + wide_card.hot_experts_gib + wide_card.kv_pool_gib + wide_card.reserve_gib;
  CHECK(std::fabs(set_aside.set_aside_gib_on(0) - 150 / 1024.0) < 1e-12 && std::fabs(set_aside.set_aside_gib_on(1) - 200 / 1024.0) < 1e-12 &&
            std::fabs(wide_sum - set_aside.vram_used_gib_on(0)) < 1e-9 && tight_card.buffers_gib == plain.buffers_gib &&
            tight_card.hot_experts_gib == plain.hot_experts_gib && std::fabs(wide_card.buffers_gib - (plain.buffers_gib - 50 / 1024.0)) < 1e-9,
        "card parts per card: each card's own set-aside and hot experts, adding up to its VRAM used (%.4f GiB on card 0)", wide_sum);
  // the JSON: the old keys keep the tightest card's figures, the new ones list each card and the split, and they read back
  const std::string json = mem::to_json(set_aside);
  CHECK(has(json, "\"expert_card_bytes\":1048576") && has(json, "\"tp_split\":\"3:2\"") && has(json, "\"tp_split_effective\":\"384:256 of 640 expert columns\"") &&
            has(json, "\"tight_card\":1") && has(json, "\"hot_bound_card\":1") && has(json, "\"per_card\":[{\"expert_bytes\":1572864"),
        "to_json: the split, the tightest and the bounding card, each card's figures (%s)", json.substr(json.find("\"tight_card\""), 220).c_str());
  mem::Plan back;
  const bool read = mem::from_json(json, back);
  const std::vector<double> want_bytes = {1.5 * kMiB, kMiB};
  CHECK(read && back.demand.experts->card_bytes_each == want_bytes && back.tight_card == 1 && back.hot_bound_card == 1 && back.demand.split.requested == "3:2" &&
            back.demand.split.effective == "384:256 of 640 expert columns" && std::fabs(back.vram_used_gib_on(0) - set_aside.vram_used_gib_on(0)) < 2e-3 &&
            std::fabs(back.hot_gib_on(0) - set_aside.hot_gib_on(0)) < 1e-9 && back.expert_card_bytes() == kMiB,
        "from_json: each card's expert bytes and set-aside, the split and the cards read back");
  // a plan written before the per-card keys: the tightest card's figure for every card, the split even
  std::string older = json;
  for (const char *key : {"per_card", "tight_card", "hot_bound_card", "tp_split", "tp_split_effective"}) older = without_member(older, key);
  mem::Plan before;
  CHECK(mem::from_json(older, before) && before.demand.experts->card_bytes_each == std::vector<double>(2, kMiB) && before.tight_card == 0 &&
            before.demand.split.requested == "even" && before.vram_used_gib_on(1) == before.vram_used_gib(),
        "from_json: a plan without the per-card keys holds the one figure for every card (%s)", older.substr(older.find("\"hot_fit\""), 120).c_str());
  // the words: the unlike-cards warning names the split and the bounding card, a cut pinned count the card that bounds it
  const st::Finding *unlike = finding_of(wide, st::EngineRule::cards_unlike);
  CHECK(unlike && has(unlike->message, "card 0 has 8.0 GiB more than card 1") && has(unlike->message, "split 384:256 of 640 expert columns") &&
            has(unlike->message, "XEN_TP_SPLIT 3:2") && has(unlike->message, "card 1 bounds") && !has(unlike->message, "stays unused"),
        "unlike cards with an uneven split: the split and the bounding card (%s)", unlike ? unlike->message.c_str() : "none");
  const mem::Plan even_parts = mem::fit(moe(), pair), cut_plan = mem::fit(split_at(2, 0.5, 20000), pair), cut_even_plan = mem::fit(moe(20000), pair);
  const st::Finding *unlike_even = finding_of(even_parts, st::EngineRule::cards_unlike);
  CHECK(unlike_even && has(unlike_even->message, "every card holds the same parts, sized for the smallest, so that memory stays unused"),
        "unlike cards with equal parts: the text every card set had");
  const st::Finding *cut = finding_of(cut_plan, st::EngineRule::hot_cut);
  const st::Finding *cut_even = finding_of(cut_even_plan, st::EngineRule::hot_cut);
  CHECK(cut && has(cut->message, "only ~10,547 of these 20,000 hot experts") && has(cut->message, ", card 0 bounds them") && cut_even &&
            !has(cut_even->message, "bounds them"),
        "a pinned count cut at an uneven split names the bounding card (%s)", cut ? cut->message.c_str() : "none");
}

// The split by card every front end shows: the parts add up to the VRAM the plan uses, the reserve apart from the
// runtime; each card's usable VRAM is its reading, or the tightest figure for every card of the setup without one.
void test_by_card() {
  const mem::Plan p = mem::fit(moe(23000), idle_cards(2, 20));
  const mem::CardParts c = mem::card_parts(p);
  const double sum = c.weights_gib + c.slot_state_gib + c.buffers_gib + c.hot_experts_gib + c.kv_pool_gib + c.reserve_gib;
  CHECK(std::fabs(sum - p.vram_used_gib()) < 1e-9 && c.reserve_gib == 0.25 && c.hot_experts_gib == p.hot_gib && c.weights_gib == 3,
        "card parts add up to the VRAM used (%.6f of %.6f GiB), the reserve apart", sum, p.vram_used_gib());
  mem::Available unread = idle_cards(2, 20);
  unread.cards.clear();
  const mem::Plan blind = mem::fit(dense(mem::PoolSizing::vram_left, 4, 32768), unread);
  const bool read_each = mem::usable_gib_by_card(p) == std::vector<double>(2, kIdleGib);
  const bool tightest_each = mem::usable_gib_by_card(blind) == std::vector<double>(2, blind.card_gib);
  CHECK(read_each && tightest_each, "usable VRAM per card: each card's reading, else the tightest figure for each of the setup's cards");
  const xenithium::json::Value v = mem::by_card_json(p);
  const xenithium::json::Value *cards = v.get_array("cards");
  const xenithium::json::Value *first = cards && cards->arr.size() == 2 ? cards->arr[0].get_object("parts_gib") : nullptr;
  bool parts_ok = first != nullptr;
  for (const char *k : {"weights", "slot_state", "buffers", "hot_experts", "kv_pool", "reserve"}) parts_ok = parts_ok && first->get(k) && first->get(k)->is_number();
  CHECK(parts_ok && cards->arr[1].get_string("pci") && *cards->arr[1].get_string("pci") == "card1" && v.get("kv_tokens")->num == static_cast<double>(p.kv_tokens) &&
            v.get("experts_total")->num == 24576 && v.get_object("host") && v.get_object("host")->get("prefix_cache_gib"),
        "by_card_json: two cards with their pci and every part, the pool, the experts, the host RAM (%s)", xenithium::json::dump(v).substr(0, 160).c_str());
}

// A dense load whose cards hold weights of unlike bytes (Demand::card_each: an MLP split unevenly between two cards):
// the pool is sized for the card with the least room past its own parts, the old keys keep that card's figures, and
// each card's figures are listed beside them. Parts that are alike on both cards plan as the one-figure demand did.
void test_cards_own_parts() {
  constexpr double kB60IdleGib = 23.85;
  constexpr int64_t kTokensPerGib = 65536;  // 16 KiB a token: a GiB of room is 1,024 one-MiB pages of 64 tokens
  mem::Available pair = idle_cards(2);  // a larger card and a smaller one
  pair.cards[1].free_gib = pair.cards[1].idle_free_gib = kB60IdleGib;
  const mem::Demand one = dense(mem::PoolSizing::vram_left, 16, 131072);
  const auto with_weights = [&](double card0_gib, double card1_gib) {
    mem::Demand d = one;
    mem::CardDemand card0 = one.card, card1 = one.card;
    card0.weights_gib = card0_gib, card1.weights_gib = card1_gib;
    d.card_each = {card0, card1};
    d.split = {.requested = "auto", .effective = "84:52 of 136 MLP column groups"};
    return d;
  };
  const mem::Plan plain = mem::fit(one, pair), alike = mem::fit(with_weights(10, 10), pair);
  std::string alike_json = mem::to_json(alike), plain_json = mem::to_json(plain);
  for (const char *key : {"per_card", "tight_card", "tp_split", "tp_split_effective"}) alike_json = without_member(alike_json, key), plain_json = without_member(plain_json, key);
  CHECK(alike.kv_tokens == plain.kv_tokens && alike.tight_card == 1 && alike.card_gib == plain.card_gib && alike.vram_used_gib() == plain.vram_used_gib() &&
            alike.vram_used_gib_on(0) == plain.vram_used_gib() && alike_json == plain_json,
        "cards' own parts, alike on both: the plan of the one-figure demand (%lld tokens)", static_cast<long long>(alike.kv_tokens));
  const st::Finding *unlike_alike = finding_of(alike, st::EngineRule::cards_unlike);
  CHECK(unlike_alike && has(unlike_alike->message, "every card holds the same parts, sized for the smallest, so that memory stays unused"),
        "cards' own parts, alike on both: the unlike-cards text every card set had");
  // the wider part on the larger card: the smaller card holds a GiB less and bounds the pool with a GiB more room
  const mem::Plan wide_on_large = mem::fit(with_weights(11, 9), pair);
  CHECK(wide_on_large.tight_card == 1 && wide_on_large.card_gib == kB60IdleGib && wide_on_large.demand.card.weights_gib == 9 &&
            wide_on_large.kv_tokens == plain.kv_tokens + kTokensPerGib,
        "the wider part on the larger card: the smaller card bounds the pool with its own weights (%lld tokens against %lld)",
        static_cast<long long>(wide_on_large.kv_tokens), static_cast<long long>(plain.kv_tokens));
  CHECK(wide_on_large.card_demand(0).weights_gib == 11 && wide_on_large.vram_used_gib_on(1) == wide_on_large.vram_used_gib() &&
            std::fabs(wide_on_large.vram_used_gib_on(0) - (wide_on_large.vram_used_gib() + 2)) < 1e-9 && wide_on_large.vram_used_gib_on(0) < kIdleGib,
        "each card's VRAM in use is its own: 2 GiB more on the wider card (%.3f and %.3f GiB)", wide_on_large.vram_used_gib_on(0),
        wide_on_large.vram_used_gib_on(1));
  // the wider part on the smaller card costs the pool that GiB; on like cards the card that holds more bounds it
  const mem::Plan wide_on_small = mem::fit(with_weights(9, 11), pair), like_cards = mem::fit(with_weights(11, 9), idle_cards(2));
  CHECK(wide_on_small.tight_card == 1 && wide_on_small.kv_tokens == plain.kv_tokens - kTokensPerGib && like_cards.tight_card == 0 &&
            like_cards.demand.card.weights_gib == 11 && like_cards.card_gib == kIdleGib,
        "the wider part on the smaller card shrinks the pool; on like cards the card holding more bounds it");
  // a card's own runtime part
  mem::Demand runtime_apart = with_weights(11, 9);
  runtime_apart.card_each[0].runtime_gib += 0.5;
  const mem::Plan apart = mem::fit(runtime_apart, pair);
  CHECK(apart.runtime_gib_on(1) == apart.runtime_gib && std::fabs(apart.runtime_gib_on(0) - (apart.runtime_gib + 0.5)) < 1e-12 &&
            std::fabs(apart.vram_used_gib_on(0) - (wide_on_large.vram_used_gib_on(0) + 0.5)) < 1e-9,
        "a card's own runtime part shows in its runtime figure and its VRAM in use");
  // the JSON: the old keys keep the tightest card's figures, per_card lists each card, and they read back
  const std::string json = mem::to_json(apart);
  CHECK(has(json, "\"weights_gib\":9.000") && has(json, "\"tight_card\":1") && has(json, "\"tp_split\":\"auto\"") &&
            has(json, "\"tp_split_effective\":\"84:52 of 136 MLP column groups\"") && has(json, "\"per_card\":[{\"weights_gib\":11.0,\"state_gib\":1.0,\"scratch_gib\":2.25,") &&
            has(json, "{\"weights_gib\":9.0,\"state_gib\":1.0,\"scratch_gib\":1.75,"),
        "to_json: the tightest card's figures in the old keys, each card's under per_card (%s)", json.substr(json.find("\"tight_card\""), 260).c_str());
  mem::Plan back;
  const bool read = mem::from_json(json, back);
  CHECK(read && back.tight_card == 1 && back.demand.card_each.size() == 2 && back.card_demand(0).weights_gib == 11 && back.card_demand(1).weights_gib == 9 &&
            std::fabs(back.runtime_gib_on(0) - apart.runtime_gib_on(0)) < 2e-3 && back.runtime_gib_on(1) == back.runtime_gib &&
            std::fabs(back.vram_used_gib_on(0) - apart.vram_used_gib_on(0)) < 4e-3 && std::fabs(back.vram_used_gib_on(1) - apart.vram_used_gib()) < 4e-3,
        "from_json: each card's parts read back (card 0 in use %.3f GiB, written %.3f)", back.vram_used_gib_on(0), apart.vram_used_gib_on(0));
  const mem::CardParts wide_parts = mem::card_parts(apart, 0), tight_parts = mem::card_parts(apart, 1), shown = mem::card_parts(apart);
  CHECK(wide_parts.weights_gib == 11 && tight_parts.weights_gib == 9 && shown.weights_gib == 9 && std::fabs(wide_parts.buffers_gib - (tight_parts.buffers_gib + 0.5)) < 1e-12 &&
            wide_parts.kv_pool_gib == tight_parts.kv_pool_gib,
        "card parts per card: each card's own weights and buffers, one pool");
  // the words: the unlike-cards warning names the split and the card that bounds the pool
  const st::Finding *unlike = finding_of(wide_on_large, st::EngineRule::cards_unlike);
  CHECK(unlike && has(unlike->message, "card 0 has 8.0 GiB more than card 1") && has(unlike->message, "unequal parts of the weights (84:52 of 136 MLP column groups") &&
            has(unlike->message, "XEN_TP_SPLIT auto") && has(unlike->message, "card 1 bounds the KV pool") && !has(unlike->message, "stays unused"),
        "unlike cards with an uneven weight split: the split and the bounding card (%s)", unlike ? unlike->message.c_str() : "none");
}

void test_words() {
  CHECK(mem::kv_capacity_text(1112000, 524288, 16) == "2 requests at the full 524,288-token max context, or all 16 slots at 69,440 tokens each",
        "kv_capacity_text: full contexts, or every slot at once");
  CHECK(mem::kv_capacity_text(262144, 32768, 8) == "every one of the 8 slots can reach the full 32,768-token max context at once", "kv_capacity_text: every slot");
  CHECK(mem::kv_capacity_text(1000, 32768, 1) == "less than one request at the full 32,768-token max context" && mem::kv_capacity_text(0, 1, 1).empty(),
        "kv_capacity_text: below one context");
  CHECK(mem::kv_delta_text(556000, 1112000) == "-50 %" && mem::kv_delta_text(1150000, 1112000) == "+3.4 %" && mem::kv_delta_text(1112000, 1112000) == "same" &&
            mem::kv_delta_text(0, 5).empty(),
        "kv_delta_text");
  CHECK(mem::gib_text(31.85) == "31.9" && mem::gib_text(120.4) == "120", "gib_text");
}

}  // namespace

int main() {
  test_dense_pool();
  test_dense_refusals();
  test_moe();
  test_expert_bytes_per_card();
  test_host();
  test_busy_cards();
  test_unlike_cards();
  test_read_available_emulated();
  test_json();
  test_by_card();
  test_uneven_expert_split();
  test_cards_own_parts();
  test_words();
  std::printf("%s: %d checks, %d failures\n", g_failures ? "FAIL" : "PASS", g_checks, g_failures);
  return g_failures ? 1 : 0;
}
