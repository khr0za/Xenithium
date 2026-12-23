// Xenithium · the memory calculator: a load's demand (memory/demand.hpp) fitted into the memory a machine has
// (memory/available.hpp). It answers how many KV tokens and hot experts the load will have, what each card and the host
// RAM hold by part, and what will not work (plan-stage findings). The server's --plan prints a plan as JSON; the
// launcher and other front ends read it back with from_json and show it with the words below, so every front end shows
// the same numbers and the same findings.
#pragma once

#include <cstdint>
#include <functional>
#include <optional>
#include <string>
#include <vector>

#include "xenithium/memory/available.hpp"
#include "xenithium/memory/demand.hpp"
#include "xenithium/settings/finding.hpp"
#include "xenithium/util/json.hpp"

namespace xenithium::memory {

struct Plan {
  Demand demand{};
  Available available{};
  double card_gib = 0;      // the VRAM the plan fills on each card: the tightest card's free memory
  // The tightest card (the least free VRAM, the first of equals; 0 without a reading; with Demand::card_each the card
  // with the least free VRAM past its own parts): the per-card figures below (hot_gib, runtime_gib with the cold
  // experts' set-aside, vram_used_gib) and demand.card are this card's, in its own bytes.
  int tight_card = 0;
  // The card whose room bounds the hot experts: the least of (room / its own bytes of one expert), the first of
  // equals. Cards whose expert parts are one size are bounded by tight_card; parts that differ can make it the other.
  int hot_bound_card = 0;
  // The cold experts' set-aside on each card, GiB ([card]; empty: none set aside): runtime_gib holds tight_card's.
  std::vector<double> set_aside_gib{};
  int64_t kv_tokens = 0;    // the KV pool, over all slots
  double kv_gib = 0;        // per card, with the rings
  double runtime_gib = 0;   // the runtime, the reserve and what a grown pool keeps free (the plan's "scratch")
  bool pool_keeps_graph_room = false;  // the pool left the step graphs' room (memory::pool_after_experts) in runtime_gib
  int64_t hot_experts = 0;  // routed experts in VRAM, over all layers
  int64_t hot_fit = 0;      // the most routed experts the VRAM left holds (what auto places; a pinned count is cut to it)
  double hot_gib = 0;       // per card
  double cold_gib = 0;      // pinned host RAM of the cold experts
  double prefix_gib = 0;    // the prefix cache's pinned host RAM after the load's cut
  std::vector<settings::Finding> findings{};

  [[nodiscard]] double vram_used_gib() const;  // per card
  [[nodiscard]] int64_t experts_total() const { return demand.experts ? demand.experts->total : 0; }  // 0 = no hot / cold split
  // One hot expert's bytes on the tightest card (0 without routed experts): what the per-card expert figures count in.
  [[nodiscard]] double expert_card_bytes() const { return demand.experts ? demand.experts->card_bytes(tight_card) : 0.0; }
  // One card's own figures (the cards' expert parts differ in bytes once their shares of an expert do, and their
  // other parts with Demand::card_each): its parts besides the KV and the experts, its hot experts, its set-aside for
  // the cold ones, what the plan's runtime figure is on it, and its VRAM in use. tight_card's are demand.card,
  // hot_gib, runtime_gib and vram_used_gib().
  [[nodiscard]] const CardDemand &card_demand(int card) const;
  [[nodiscard]] double hot_gib_on(int card) const;
  [[nodiscard]] double set_aside_gib_on(int card) const;
  [[nodiscard]] double runtime_gib_on(int card) const;
  [[nodiscard]] double vram_used_gib_on(int card) const;
  [[nodiscard]] double pinned_gib() const;     // host RAM pinned for the process's life: cold experts, embedding, prefix cache
  // Host RAM the pinned set may use: free now less the process's other RAM, the system's share and the load's peak.
  [[nodiscard]] double host_room_gib() const;
  [[nodiscard]] const settings::Finding *first_error() const;
  // The VRAM refusal (rule memory.does-not-fit): nullptr when the pool fits the cards.
  [[nodiscard]] const settings::Finding *vram_refusal() const;
};

// The plan of `d` on `a`. Never throws for memory: what does not fit is an error finding (rule memory.does-not-fit),
// and the parts that do fit are filled as far as they go.
[[nodiscard]] Plan fit(const Demand &d, const Available &a);

// What a plan that does not fit could change: the demand at other slots, another max context or the auto pool
// (nullopt: the arch refuses those settings for another reason).
struct Variation {
  std::optional<int> slots{};
  std::optional<int64_t> context{};
  bool auto_pool = false;
};
using DemandOf = std::function<std::optional<Demand>(const Variation &)>;
// The largest values that fit, in the words a refusal ends with ("XEN_SLOTS=3 at XEN_CONTEXT=262144, or ..."). The plan
// never lowers a setting itself (the value may be the user's, and nothing tells a user's value from a shipped one), so a
// refusal names the most slots at the asked max context and the longest max context (whole 1,024-token steps) at the
// asked slots, each found by re-planning (a candidate the arch refuses for any reason counts as not fitting), with VRAM
// to spare on every card (the plan is an estimate; a named value must load).
[[nodiscard]] std::string fitting_values(const Demand &asked, const DemandOf &demand_of, const Available &a);

// The server's refusal text of a plan's first error: the message, then the fitting values when there are any.
[[nodiscard]] std::string refusal_text(const settings::Finding &f);

// ---- words (one text for every front end) ----
// What a pool holds: "2 requests at the full 524,288-token max context, or all 16 slots at 69,440 tokens each".
[[nodiscard]] std::string kv_capacity_text(int64_t kv_tokens, int64_t context, int slots);
// "+29 %", "-50 %", "same": a value's pool against the current one ("" when either is 0).
[[nodiscard]] std::string kv_delta_text(int64_t tokens, int64_t now);
// "31.9", "120": a GiB figure as the plans show it.
[[nodiscard]] std::string gib_text(double gib);

// ---- by card (one split for every front end: the console's plan, the server's config endpoint) ----
// One card's VRAM by part, GiB, as the plan sizes every card (the tightest card's figures: the loads size all alike).
// The parts add up to Plan::vram_used_gib.
struct CardParts {
  double weights_gib = 0;      // non-expert weights, drafters, adapters
  double slot_state_gib = 0;   // per-slot and per-context buffers (recurrent state, block summaries)
  double buffers_gib = 0;      // scratch, staging, graphs, the runtime's own
  double hot_experts_gib = 0;  // routed experts in VRAM
  double kv_pool_gib = 0;      // the KV pool with its rings
  double reserve_gib = 0;      // kept free (--reserve)
};
[[nodiscard]] CardParts card_parts(const Plan &p);
// The same parts as `card` holds them: its own hot experts and set-aside (they add up to Plan::vram_used_gib_on).
[[nodiscard]] CardParts card_parts(const Plan &p, int card);
// Whether the setup's cards are of unlike kinds by memory: judged on what an idle card of each kind has free, so a
// card another process holds memory on is not taken for a smaller kind. False without a reading.
[[nodiscard]] bool cards_differ_in_memory(const Available &a);
// Each card's usable VRAM in the server's order: what it had free when planned; without a reading, the tightest
// card's figure for each of the setup's cards.
[[nodiscard]] std::vector<double> usable_gib_by_card(const Plan &p);

// ---- JSON (--plan's output; front ends read it back) ----
[[nodiscard]] std::string to_json(const Plan &p);
// false when the text is not a plan.
[[nodiscard]] bool from_json(std::string_view text, Plan &p);
// The plan by card as GET /xenithium/v1/config reports it: {cards: [{index, pci, usable_gib, parts_gib}], kv_tokens,
// hot_experts, experts_total, host: {pinned_gib, cold_experts_gib, prefix_cache_gib}}.
[[nodiscard]] json::Value by_card_json(const Plan &p);

}  // namespace xenithium::memory
