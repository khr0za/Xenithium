// Xenithium · the Battlemage cards the engine knows: their specs, how a device is identified as one, and the card an
// emulation run pretends to be (XEN_EMU_CARD).
// Header-only and host-only (no SYCL / Level Zero): the launcher, the memory plan, the rt layer and the 256-GRF kernel
// library (a separate shared object) all read the same table, so it must not live in one library's static state.
// Sources: PCI ids from Intel's Xe KMD GPU list (dgpu-docs.intel.com, "Xe KMD Driver GPUs": E223 Arc Pro B70, E222 Arc
// Pro B65, E211 Arc Pro B60) and the xe module's aliases; the B70 row is read from the card (xpu-smi discovery: 256 XVE
// = 32 Xe cores, 2,800 MHz max; sysman 31.85 GiB free of 31.89 on an idle card, zeDeviceGetMemoryProperties 30.30); the
// B65 row is its spec sheet (20 Xe cores, 32 GB GDDR6 256-bit, 608 GB/s, 2,400 MHz, Gen5 x16); the
// B60 row is Intel's public spec (20 Xe cores, 24 GB GDDR6 192-bit, 456 GB/s, 2,400 MHz); the B50 row is Intel's product
// page (device id 0xE212, 16 Xe cores / 128 XVE, 16 GB GDDR6 128-bit, 224 GB/s, 2,600 MHz max dynamic clock, 1,700
// base, 70 W). The B65 / B60 / B50 memory figures (free_gib, l0_gib) and read floors (floor_gbs: spec x 604 / 608) are
// arithmetic from the B70's (same overhead; the B60 has 8 GiB less, the B50 16).
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <string>
#include <string_view>
#include <stdexcept>
#include <utility>

#include "xenithium/util/env.hpp"

namespace xenithium::util {

struct CardSpec {
  const char *key;  // "b70" | "b65" | "b60" | "b50": the XEN_EMU_CARD value and the log key
  const char *name;  // "Arc Pro B70"
  const char *die;  // "BMG-G31"
  uint32_t pci_id;  // PCI device id (vendor 0x8086)
  int xe_cores;  // Xe2 cores (8 XVE each, 8 hardware threads per XVE)
  int vram_gb;  // GDDR6 (GiB-sized parts)
  int bus_bits;  // memory bus width
  double bw_gbs;  // peak memory bandwidth, GB/s (1e9)
  double floor_gbs;  // the read floor the budgets use: the B70's 604 of 608; the others scaled by it
  int max_mhz;  // graphics clock
  double free_gib;  // sysman free device memory on an idle card (what the loads budget from)
  double l0_gib;  // zeDeviceGetMemoryProperties' figure (the launcher's rough fit)
  bool measured;  // the row was read from a card (else spec sheet / arithmetic)
};

inline constexpr CardSpec kCards[] = {
    {"b70", "Arc Pro B70", "BMG-G31", 0xe223, 32, 32, 256, 608, 604, 2800, 31.85, 30.30, true},
    {"b65", "Arc Pro B65", "BMG-G31", 0xe222, 20, 32, 256, 608, 604, 2400, 31.85, 30.30, false},
    {"b60", "Arc Pro B60", "BMG-G21", 0xe211, 20, 24, 192, 456, 453, 2400, 23.85, 22.30, false},
    {"b50", "Arc Pro B50", "BMG-G21", 0xe212, 16, 16, 128, 224, 222.5, 2600, 15.85, 14.30, false},
};

// A card's compute weight: its Xe cores times its clock, what the rate of a compute-bound launch follows. Work that
// runs whole on one card of a setup (a call's rows by owner) is shared out by it (util/card_spans.hpp).
constexpr uint32_t compute_weight(const CardSpec &c) { return static_cast<uint32_t>(c.xe_cores) * static_cast<uint32_t>(c.max_mhz); }

constexpr const CardSpec *card_by_key(std::string_view key) {
  for (const auto &c : kCards)
    if (key == c.key) return &c;
  return nullptr;
}

inline const CardSpec *card_by_pci(uint32_t id) {
  for (const auto &c : kCards)
    if (c.pci_id == id) return &c;
  return nullptr;
}

// Battlemage = PCI ids 0xE200..0xE23F (the xe driver's BMG list: E202..E216 are G21 parts, E220..E223 G31).
inline bool is_battlemage(uint32_t id) { return (id & 0xffc0u) == 0xe200u; }
inline const char *battlemage_die(uint32_t id) { return !is_battlemage(id) ? "" : (id & 0xfff0u) == 0xe220u ? "BMG-G31" : "BMG-G21"; }

struct CardMatch {
  const CardSpec *spec = nullptr;  // nullptr = not a card of the table
  const char *how = "unknown";  // "pci id" | "name" | "cores + VRAM" | "unknown"
};

// What card a device is: its PCI id first (exact), then the driver's marketing name ("Intel(R) Arc(TM) Pro B60
// Graphics"; some drivers report only "Intel(R) Graphics [0xe223]"), then, for an unlisted Battlemage id, its Xe cores and
// memory (32 cores and more than 28 GiB = B70; 20 cores with more than 28 GiB = B65, with 20-28 GiB = B60; 16 cores with
// more than 12 GiB = B50).
inline CardMatch identify_card(uint32_t pci_id, std::string_view name, int xe_cores, uint64_t vram_bytes) {
  if (const CardSpec *c = card_by_pci(pci_id)) return {c, "pci id"};
  for (const auto &c : kCards) {
    const std::string tag = std::string("Pro ") + static_cast<char>(c.key[0] - 'a' + 'A') + (c.key + 1);  // "Pro B60"
    const size_t at = name.find(tag);
    if (at != std::string_view::npos && (at + tag.size() == name.size() || name[at + tag.size()] == ' ')) return {&c, "name"};
  }
  if (is_battlemage(pci_id)) {
    const double gib = static_cast<double>(vram_bytes) / 1073741824.0;
    if (xe_cores == 32 && gib > 28) return {card_by_key("b70"), "cores + VRAM"};
    if (xe_cores == 20 && gib > 28) return {card_by_key("b65"), "cores + VRAM"};
    if (xe_cores == 20 && gib > 20) return {card_by_key("b60"), "cores + VRAM"};  // a B580 (20 cores, 12 GB) stays unknown
    if (xe_cores == 16 && gib > 12) return {card_by_key("b50"), "cores + VRAM"};  // (16 GB reads about 14.3 GiB: the B70's ratio)
  }
  return {};
}

// A device's nominal memory in GB (the size on the box): the table's for a known card, else from the reported module
// size (zeDeviceGetMemoryProperties: a 32 GB B70 reports 30.30 GiB, sysman 31.89; the B70's ratio scales an unknown card).
inline int nominal_vram_gb(const CardSpec *spec, uint64_t vram_bytes) {
  if (spec) return spec->vram_gb;
  return static_cast<int>(std::lround(static_cast<double>(vram_bytes) / 1073741824.0 * 32 / 30.30));
}

// XEN_EMU_CARD: the card each card of this process pretends to be (launch shapes for its cores, its VRAM;
// docs/server-env.md). One key runs every card as that card ("b60"); a comma-separated list gives one key per card in
// the server's card order ("off,b60": card 0 as it is, card 1 as a B60, a pair of unlike cards), and a card past the
// list's end runs as it is. Unset, empty or "off" = none. The readers here never throw (kernels read them): an unknown
// key counts as no card; the server's option check (the settings catalog) and rt's Fabric (card_view) refuse it.
inline std::string_view emu_card_value() { return env_text("XEN_EMU_CARD").value_or(""); }
// One key that leaves its card as it is.
constexpr bool emu_key_off(std::string_view key) { return key.empty() || key == "off" || key == "0" || key == "none"; }
// The keys a value holds: 1 = one key for every card.
constexpr size_t emu_card_entries(std::string_view value) { return static_cast<size_t>(std::ranges::count(value, ',')) + 1; }
// The key card `card` (the server's card number) runs under.
constexpr std::string_view emu_card_key(std::string_view value, size_t card) {
  if (emu_card_entries(value) == 1) return value;
  for (size_t entry = 0;; ++entry) {
    const size_t end = std::min(value.find(','), value.size());
    if (entry == card) return value.substr(0, end);
    if (end == value.size()) return "off";
    value.remove_prefix(end + 1);
  }
}
// No card is emulated.
constexpr bool emu_card_off(std::string_view value) {
  for (size_t entry = 0; entry < emu_card_entries(value); ++entry)
    if (!emu_key_off(emu_card_key(value, entry))) return false;
  return true;
}
// Every key is off or a card of the table.
constexpr bool emu_card_valid(std::string_view value) {
  for (size_t entry = 0; entry < emu_card_entries(value); ++entry)
    if (const std::string_view key = emu_card_key(value, entry); !emu_key_off(key) && !card_by_key(key)) return false;
  return true;
}
// The smallest card a value emulates (fewest Xe cores, then least memory), nullptr = none. What a reader without a
// card number takes (a device no fabric opened, a plan's one figure for the setup): a fabric of unlike cards runs its
// smallest card's launch profile and sizes every card as its tightest.
constexpr const CardSpec *smallest_emulated_card(std::string_view value) {
  const CardSpec *least = nullptr;
  for (size_t entry = 0; entry < emu_card_entries(value); ++entry) {
    const CardSpec *card = card_by_key(emu_card_key(value, entry));  // nullptr: off, or an unknown key
    if (card && (!least || std::pair(card->xe_cores, card->vram_gb) < std::pair(least->xe_cores, least->vram_gb))) least = card;
  }
  return least;
}
inline const CardSpec *smallest_emulated_card() { return smallest_emulated_card(emu_card_value()); }

// What a device is and what it runs as under `emu_key`, its key of an XEN_EMU_CARD value (emu_card_key). card_view
// throws std:runtime_error for an unknown key or an emulated card larger than the device in cores, memory or bandwidth
// (an emulation can only take away).
struct CardView {
  const CardSpec *phys = nullptr;  // the identified card (nullptr = not in kCards)
  const char *how = "unknown";  // how it was identified (identify_card)
  const CardSpec *emu = nullptr;  // the emulated card (emu_key), nullptr = none (also when it is the card itself)
  int phys_cores = 0, cores = 0;  // Xe cores: the device's, the effective
  uint64_t phys_vram = 0, vram = 0;  // memory module bytes: the device's, the effective
  uint64_t vram_cut = 0;  // bytes the emulation hides from every budget: the nominal GB difference (B60 on a B70: 8 GiB)
  double bw_gbs = 0;  // effective peak memory bandwidth (spec), 0 = unknown card
  std::string describe() const;  // the "card N..." log line's text
};
CardView card_view(uint32_t pci_id, std::string_view name, int xe_cores, uint64_t vram_bytes, std::string_view emu_key);

// The card of this machine a host-only reader takes without opening a device: the smallest Battlemage card in sysfs
// (/sys/class/drm/card*/device/device), else the B70 (the default).
const CardSpec &sysfs_card();
// The one card a host-only plan budgets a setup for: the smallest emulated card, else sysfs_card.
const CardSpec &plan_card();

}  // namespace xenithium:util
