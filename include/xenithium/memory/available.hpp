// Xenithium · the memory a load can have: each card's free VRAM and the host's free RAM, read without opening a device.
// The memory calculator (memory/plan.hpp) fits a load's demand into it; the server's --plan, the launcher and any other
// front end read the same figures through this one reader.
#pragma once

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace xenithium::memory {

inline constexpr double kGiB = 1073741824.0;

// Where a card's figures come from.
enum class Source : uint8_t {
  measured,    // Level Zero sysman: the card's free memory now (other processes' allocations taken out)
  card_table,  // the card table's free memory of an idle card (util::kCards): no reading, or idle figures asked for
};

struct CardMemory {
  std::string pci{};          // "0000:0a:00.0"; empty for a table figure
  // The card table's key of the card this one runs as ("b70"; util::kCards): the card it is emulated as, else the card
  // it is. Empty for a card outside the table. What a choice that must not move with the memory other processes hold
  // goes by (a split that changes the output's last bits).
  std::string kind{};
  double free_gib = 0;        // what a load may take now (an emulated card's share of it)
  double idle_free_gib = 0;   // what an idle card of this kind has free (the card table; the emulated card's)
  Source source = Source::card_table;
  // VRAM other processes hold on this card: idle - free, 0 when the card reads as idle.
  [[nodiscard]] double held_gib() const { return idle_free_gib > free_gib ? idle_free_gib - free_gib : 0.0; }
};

struct HostMemory {
  double total_gib = 0, available_gib = 0;  // MemTotal, MemAvailable
  bool ok = false;  // /proc/meminfo read
};

struct Available {
  std::vector<CardMemory> cards{};  // the setup's cards, in the server's order
  HostMemory host{};
  // The free VRAM of the tightest card: the loads size every card alike, so it bounds them all.
  [[nodiscard]] double tightest_free_gib() const;
};

// Measured figures, or those of idle cards (a front end planning a launch that will first stop the server holding the
// cards; the gates that compare plans across machines states).
enum class CardFigures : uint8_t { measured, idle };

struct ReadOptions {
  int cards = 2;       // the setup's card count (TP1 / TP2 / TP4)
  int first_card = 0;  // TP1: the card it runs on (--card)
  std::string_view emu_card{};  // XEN_EMU_CARD's value: the memory each card has as the card it is emulated as
  CardFigures figures = CardFigures::measured;
};

// The setup's cards and the host RAM. A card sysman cannot read (no driver stack, fewer cards visible than the setup
// names) takes the card table's idle figure, marked so.
[[nodiscard]] Available read_available(const ReadOptions &opt);

// The host's RAM now (/proc/meminfo).
[[nodiscard]] HostMemory read_host();

}  // namespace xenithium::memory
