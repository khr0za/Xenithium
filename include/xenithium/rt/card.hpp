// Xenithium · which card a device is, the card it runs as (XEN_EMU_CARD emulation), and the launch profile its kernels
// read (rt/launch_profile.hpp).
// Every Fabric names its cards at start ("card 0..." on stderr, once per device and process) and installs its launch
// profile on each of its devices ("profile: ..."). The kernels read the profile of their queue's device
// (launch_profile): its cores are the emulated card's when emulating, the XEN_LAUNCH_PROFILE card's when set; and
// l0:vram_state / Device:budget_vram report the emulated card's memory, so every budget, the auto KV pool and the
// hot-expert fit size themselves for it.
// Emulation runs a smaller Battlemage card on a bigger one (a B65, B60 or B50 on a B70; a B60 or B50 on a B65; a B50 on a
// B60): the same Xe2 cores, ISA and AOT binary (bmg = IP 20.1.0, the G21 die; the G31 cards run it), fewer cores and,
// for the B60 and B50, less memory and bandwidth. What it covers: the identity, the VRAM (exact for every budget), the
// launch shapes that depend on the core count. Not emulated: the missing cores and the bandwidth (the B70's driver
// exposes one compute engine, and a kernel holding cores from another queue, process or the render engine is
// time-sliced with the engine's instead of sharing the card), the clock (B60 / B65 2,400 MHz, B50 2,600, vs 2,800; a cap
// needs root), the L2 size and the PCIe link.
#pragma once

#include <sycl/sycl.hpp>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <mutex>
#include <set>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "xenithium/rt/l0.hpp"
#include "xenithium/rt/launch_profile.hpp"
#include "xenithium/util/cards.hpp"

namespace xenithium::rt {

// The card `info` is, with its key of XEN_EMU_CARD applied (util:card_view; throws on a bad or too large key).
util::CardView card_view(const l0::DeviceInfo &info);

// Bytes of device memory the emulation hides on this device (0 without emulation; never throws).
uint64_t emulated_vram_cut(const l0::DeviceInfo &info);

// Prints card_view(info).describe to stderr the first time a process opens that device.
void log_card(size_t index, const l0::DeviceInfo &info);

// The profile of the cards `infos` (one fabric) under XEN_LAUNCH_PROFILE and XEN_LAUNCH_FORMS: a launch profile per
// card and the pair's rows; prints the "profile:" line and its warnings the first time a process resolves that text.
// Throws on a bad XEN_EMU_CARD / XEN_LAUNCH_PROFILE / XEN_LAUNCH_FORMS.
FabricProfile resolve_fabric(std::span<const l0::DeviceInfo> infos);

// Prints how a two-card call's rows divide ("profile: ...") the first time a process says that text: called by a model
// whose calls follow the fabric's rows, when they are not the halves.
void log_pair_rows(const PairRows &rows);

// Prints a fallback's line once per process and text (a fallback must not apply silently).
inline void log_fallback_once(const std::string &what) {
  static std::mutex mu;
  static std::set<std::string> said;
  std::lock_guard<std::mutex> lk(mu);
  if (said.insert(what).second) std::fprintf(stderr, "profile: warning: %s\n", what.c_str());
}

// The Xe cores of a device no fabric opened: the device's, or the emulated card's when that is smaller. Such a device
// has no card number, so under a per-card XEN_EMU_CARD it takes the smallest emulated card, as a fabric of those cards.
inline int xe_cores(const sycl::device &d) {
  int hw = 0;
  try {
    if (d.has(sycl::aspect::ext_intel_gpu_eu_count) && d.has(sycl::aspect::ext_intel_gpu_eu_count_per_subslice)) {
      const int eu = static_cast<int>(d.get_info<sycl::ext::intel::info::device::gpu_eu_count>());
      const int per = static_cast<int>(d.get_info<sycl::ext::intel::info::device::gpu_eu_count_per_subslice>());
      if (eu > 0 && per > 0) hw = eu / per;
    }
    if (hw <= 0) hw = static_cast<int>(d.get_info<sycl::info::device::max_compute_units>()) / kXvePerCore;
  } catch (...) {
  }
  if (hw <= 0) {
    hw = util::card_by_key("b70")->xe_cores;
    log_fallback_once("a device reports no Xe cores: launch shapes for the Arc Pro B70's 32");
  }
  const util::CardSpec *e = util::smallest_emulated_card();
  return e && e->xe_cores < hw ? e->xe_cores : hw;
}

// The profile of a device no fabric opened (a test's or a probe's bare queue): derived from the device itself, the
// cores as xe_cores, clock and floor from the card table by PCI id (else the device's clock, an unknown floor).
inline LaunchProfile device_launch_profile(const sycl::device &d) {
  int threads_per_xve = kXe2ThreadsPerXve;
  if (d.has(sycl::aspect::ext_intel_gpu_hw_threads_per_eu)) {
    threads_per_xve = static_cast<int>(d.get_info<sycl::ext::intel::info::device::gpu_hw_threads_per_eu>());
  } else {
    log_fallback_once("a device reports no threads per XVE: thread slots taken at Xe2's 8 per XVE");
  }
  const util::CardSpec *phys = d.has(sycl::aspect::ext_intel_device_id) ? util::card_by_pci(d.get_info<sycl::ext::intel::info::device::device_id>()) : nullptr;
  const CardGeometry g{.xe_cores = xe_cores(d),
                       .threads_per_xve = threads_per_xve,
                       .timestamp_mhz = phys ? phys->max_mhz : static_cast<int>(d.get_info<sycl::info::device::max_clock_frequency>()),
                       .read_floor_gbs = phys ? phys->floor_gbs : 0};
  const util::CardSpec *emu = util::smallest_emulated_card();
  const util::CardSpec *as = emu && emu->xe_cores == g.xe_cores ? emu : phys;  // xe_cores applied the emulation
  return derive(as ? std::string_view(as->key) : std::string_view("device"), g);
}

// The launch profiles the fabrics installed, by device. Header-inline: the executable and the two shared kernel
// libraries (libxenithium_kernels.so, the 256-GRF libxenithium_kernels_xl.so) must read one table, and an inline
// function's static is one object per process (a weak symbol of default visibility, bound to the first definition).
struct InstalledProfiles {
  std::mutex mu;
  std::vector<std::pair<sycl::device, LaunchProfile>> by_device;
};
inline InstalledProfiles &installed_profiles() {
  static InstalledProfiles table;
  return table;
}

// Installs (or replaces) device d's profile: the Fabric at open, the arch's options after (the W4 k-split target).
inline void install_launch_profile(const sycl::device &d, const LaunchProfile &p) {
  InstalledProfiles &t = installed_profiles();
  std::lock_guard<std::mutex> lk(t.mu);
  for (auto &[dev, prof] : t.by_device)
    if (dev == d) {
      prof = p;
      return;
    }
  t.by_device.emplace_back(d, p);
}

// The profile a kernel on device d sizes its launches by: the one its fabric installed, else derived from the device
// (and kept, so every later call on d reads the same values).
inline LaunchProfile launch_profile(const sycl::device &d) {
  InstalledProfiles &t = installed_profiles();
  {
    std::lock_guard<std::mutex> lk(t.mu);
    for (const auto &[dev, prof] : t.by_device)
      if (dev == d) return prof;
  }
  const LaunchProfile p = device_launch_profile(d);
  install_launch_profile(d, p);
  return p;
}

}  // namespace xenithium:rt
