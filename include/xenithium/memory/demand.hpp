// Xenithium · what a load takes, as its arch counts it before the load: the parts each card holds besides the KV pool
// and the hot experts, how the load sizes its pool, the experts, the host RAM it pins. Nothing here depends on the
// machine: memory/plan.hpp fits a demand into the memory a machine has (memory/available.hpp). An arch's serving backend
// fills it (serve::BackendEntry::demand); its figures are the load's own arithmetic, with the parts the arch cannot
// count exactly fitted to its loads.
#pragma once

#include <cstdint>
#include <functional>
#include <optional>
#include <string>
#include <vector>

namespace xenithium::memory {

// How the load sizes its KV pool.
enum class PoolSizing : uint8_t {
  fixed,          // --kv-pool-tokens N: N tokens, rounded up to whole pages
  per_slot,       // --kv-pool-tokens 0: every slot at the max context
  vram_left,      // auto on a dense card: the VRAM the other parts leave, at most every slot at the max context
  after_experts,  // auto on a MoE card: memory::pool_after_experts (its least while experts stay cold)
};

// What one card holds besides the KV pool and the hot experts (GiB, the tightest card: the loads size these parts alike
// on every card; the hot experts' bytes are per card, ExpertDemand).
struct CardDemand {
  double weights_gib = 0;  // non-expert weights, drafters, adapters
  double state_gib = 0;    // per-slot and per-context buffers (recurrent state, block summaries)
  double runtime_gib = 0;  // scratch, staging, graphs, the runtime's own: everything else but the reserve
  double reserve_gib = 0;  // --reserve, as the plan shows it
};

struct KvDemand {
  PoolSizing sizing = PoolSizing::vram_left;
  double bytes_per_token = 0;  // one token's KV on one card
  int64_t page_tokens = 64;
  int64_t asked_tokens = 0;    // fixed: the pool asked for
  int64_t least_tokens = 0;    // after_experts: the pool's least
  double rings_gib = 0;        // sliding-window rings booked beside the pool's pages
  // fixed / per_slot / vram_left: VRAM past the other parts the load's first pool check keeps free (it can be negative:
  // VRAM the warm-up takes later is still free then), and what an auto pool leaves free (the reserve)
  double first_check_keep_gib = 0;
  double auto_keep_gib = 0;
  // after_experts: what the load keeps free for the step graphs once every expert is hot beside the least (the
  // experts' keep_gib among it)
  double grown_keep_gib = 0;
};

// Routed experts with a hot (VRAM) / cold (pinned host RAM) split. An expert is hot on every card or on none; each
// card holds its own part of it, and the parts differ in bytes when the cards' shares of the expert do.
struct ExpertDemand {
  int64_t total = 0;  // over all MoE layers
  int moe_layers = 0;
  std::vector<double> card_bytes_each{};  // [card], Demand::cards entries: one hot expert's bytes on that card
  double host_bytes_each = 0;  // one cold expert's pinned host bytes (every card's part)
  std::optional<int64_t> pinned_hot{};  // --hot N; nullopt = as many as fit
  // Blobs (of card_bytes_each[card]) the load sets aside on `card` out of its hot experts' VRAM once some experts stay
  // cold (the prompt reads' cold-expert stage, the live exchange's spares, the fetch buffers), for this many experts
  // cold before the set-aside (an auto fetch sizes itself from them); empty: none.
  std::function<int64_t(int64_t cold, int card)> cold_set_aside{};
  // VRAM the hot experts leave free for graphs recorded after the load (a drafter's warm-up), unless the pool already
  // keeps it in the step graphs' room (Plan::pool_keeps_graph_room)
  double keep_gib = 0;
  [[nodiscard]] double card_bytes(int card) const { return card_bytes_each.at(static_cast<size_t>(card)); }
};

struct HostDemand {
  double embed_gib = 0;      // the pinned embedding table
  double prefix_gib = 0;     // the prefix cache asked for: pinned at start, cut by the load to the RAM left
  double process_gib = 0;    // the process's RAM besides the pinned set (heap, runtime, driver)
  double keep_gib = 0;       // RAM the load leaves to the system
  double load_peak_gib = 0;  // taken only while the load runs, on top of what stays (read-ahead buffers)
};

// How a load divides between two cards the parts that can follow unequal card weights (--tp-split), as its plan shows
// it: the setting's value and what the arch resolved it to.
struct SplitDemand {
  std::string requested = "even";  // even | auto | A:B
  std::string effective{};  // the split each such part runs ("384:256 of 640 expert columns"); empty: no part follows the setting
};

struct Demand {
  std::string arch{};
  bool exact = false;  // the arch counts every part exactly (no fitted constant)
  int cards = 0, slots = 0;
  int64_t context = 0;  // one request's max tokens
  SplitDemand split{};
  CardDemand card{};
  // Each card's own parts, for a load whose cards hold parts of unlike bytes ([card], `cards` entries in the server's
  // card order: a dense MLP split unevenly between two cards); empty: every card holds `card`. memory::fit sizes the
  // pool for the card these leave the least room on and gives that card's parts as its plan's `card`. A load with
  // routed experts leaves it empty (their per-card bytes are ExpertDemand's).
  std::vector<CardDemand> card_each{};
  KvDemand kv{};
  std::optional<ExpertDemand> experts{};
  HostDemand host{};
  // Not memory, but sized from the same deployment: the bytes the lightest decode step reads on one card (one token, no
  // drafts, an empty context: model::least_decode_step_bytes), the decode floor's numerator. nullopt = the runtime does
  // not count them.
  std::optional<double> decode_step_bytes{};
};

}  // namespace xenithium::memory
