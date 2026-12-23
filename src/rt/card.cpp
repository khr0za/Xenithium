// Xenithium · which card a device is, and the card it runs as (rt/card.hpp; the table and the logic: util/cards.hpp).
#include "xenithium/rt/card.hpp"

#include <cstdio>
#include <mutex>
#include <set>

namespace xenithium::rt {

util::CardView card_view(const l0::DeviceInfo &info) {
  return util::card_view(info.device_id, info.name, static_cast<int>(info.eu_total()) / kXvePerCore, info.vram_bytes,
                         util::emu_card_key(util::emu_card_value(), info.index));
}

uint64_t emulated_vram_cut(const l0::DeviceInfo &info) {
  if (util::emu_card_off(util::emu_card_value())) return 0;
  try {
    return card_view(info).vram_cut;
  } catch (...) {
    return 0;  // the Fabric refuses the setting; a size query does not
  }
}

void log_card(size_t index, const l0::DeviceInfo &info) {
  static std::mutex mu;
  static std::set<std::string> seen;
  const util::CardView v = card_view(info);  // throws on a bad XEN_EMU_CARD before anything is allocated
  std::lock_guard<std::mutex> lk(mu);
  if (!seen.insert(info.pci_bdf() + "/" + info.name).second) return;
  std::fprintf(stderr, "card %zu: %s; %s at %s\n", index, v.describe().c_str(), info.name.c_str(), info.pci_bdf().c_str());
}

namespace {
// A process that opens several fabrics of the same cards logs a "profile:" text once.
bool first_time_said(const std::string &text) {
  static std::mutex mu;
  static std::set<std::string> said;
  std::lock_guard<std::mutex> lk(mu);
  return said.insert(text).second;
}
}  // namespace

FabricProfile resolve_fabric(std::span<const l0::DeviceInfo> infos) {
  std::vector<FabricCard> cards;
  cards.reserve(infos.size());
  for (const l0::DeviceInfo &info : infos)
    cards.push_back({.view = card_view(info), .threads_per_xve = static_cast<int>(info.threads_per_eu), .clock_mhz = static_cast<int>(info.clock_mhz)});
  FabricProfile fp = resolve_fabric_profile(cards, launch_profile_value(), launch_forms_value());
  if (first_time_said(fp.describe())) std::fprintf(stderr, "profile: %s\n", fp.describe().c_str());
  for (const std::string &w : fp.warnings)
    if (first_time_said(w)) std::fprintf(stderr, "profile: warning: %s\n", w.c_str());
  return fp;
}

void log_pair_rows(const PairRows &rows) {
  const std::string text = "a two-card call's rows " + rows.describe();
  if (first_time_said(text)) std::fprintf(stderr, "profile: %s\n", text.c_str());
}

}  // namespace xenithium:rt
