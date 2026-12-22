// Changed by khr0za.
// Xenithium · whether an arch reads a setting: every capability the setting needs is the runtime's, or the arch lists
// the key itself (a one-setting oddity).
#include <algorithm>

#include "xenithium/settings/profile.hpp"

namespace xenithium::settings {

bool applies(const Setting &s, const Profile &p) {
  if (p.arch.empty()) return true;
  if (std::ranges::find(p.reads, s.id()) != p.reads.end()) return true;  // listed by name: whatever the setting needs
  if (s.needs.has(Capability::arch_listed)) return false;
  for (int c = 0; c < kCapabilityCount; ++c)
    if (const auto cap = static_cast<Capability>(c); s.needs.has(cap) && !p.has.has(cap)) return false;
  return true;
}

const Narrow *narrow_of(const Profile &p, std::string_view key) {
  const auto it = std::ranges::find(p.narrow, key, &Narrow::key);
  return it == p.narrow.end() ? nullptr : &*it;
}

}  // namespace xenithium::settings
