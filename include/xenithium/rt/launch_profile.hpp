// Xenithium · the launch profile: the card facts every core-count-dependent launch choice reads, and the clock wait
// bounds count in.
// One profile per Fabric, resolved when it opens from its smallest card (k splits and split sums must agree on every
// rank) and installed per device (rt/card.hpp: launch_profile), so a kernel called with a bare queue finds its
// fabric's. Every count is the cores times a per-core constant of the Xe2 core; the B70 derives the values its kernels
// were tuned with (the static_assert below), so a B70's launch shapes are fixed by construction.
// Host-only (no SYCL / Level Zero): the derivation and the resolution are constexpr / inline, gated by host tests
// (tests/test_cards.cpp), and the kernel headers include it for the wait bounds.
#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "xenithium/rt/launch_rules.hpp"
#include "xenithium/rt/pair_rows.hpp"
#include "xenithium/util/cards.hpp"
#include "xenithium/util/env.hpp"

namespace xenithium::rt {

inline constexpr int kXvePerCore = 8;  // Xe2: 8 vector engines (XVE) per Xe core, on every Battlemage card
inline constexpr int kXe2ThreadsPerXve = 8;  // hardware threads per XVE at 128 GRF on Xe2 (4 at 256 GRF)
// Shared local memory per Xe core on Xe2, the same on every Battlemage card: the work-groups resident on a core share
// it, so a group's SLM sets how many of it a core holds (rt/occupancy.hpp).
inline constexpr int kXe2SlmBytesPerCore = 128 * 1024;
inline constexpr int64_t kCyclesPerMsPerMhz = 1000;  // 1 MHz = 1,000 cycles a millisecond

// What a launch profile is derived from: one card as the kernels see it.
struct CardGeometry {
  int xe_cores = 0;  // the cores the launches are sized for (the emulated or the XEN_LAUNCH_PROFILE card's)
  int threads_per_xve = kXe2ThreadsPerXve;  // at 128 GRF, as the device reports it
  int slm_bytes_per_core = kXe2SlmBytesPerCore;
  // The GPU timestamp clock (esimd::rdtsc, event-less stamps): the PHYSICAL card's nominal clock, also under an
  // emulation. The counter counts GT core cycles, so it ticks at the LIVE clock: on a B70 2,800 MHz with one thread
  // busy, 2,691 MHz with every thread busy (sysfs act_freq 2,683), lower again under the prefill power cap. The nominal
  // clock is its fastest rate: a stamp converted at it reads short under load (by live / nominal); event-calibrated
  // stamps (a profiling queue) are exact.
  int timestamp_mhz = 0;
  double read_floor_gbs = 0;  // the physical card's read floor, GB/s (util::CardSpec::floor_gbs; 0 = not a table card)
};

struct LaunchProfile {
  std::string_view key = "device";  // the card the shapes are for: a util::kCards key, or "device" (an unlisted card)
  int xe_cores = 0;  // work-groups that fill a core make one wave of this many
  int thread_slots = 0;  // hardware threads at 128 GRF: xe_cores x kXvePerCore x threads per XVE
  int slm_bytes_per_core = 0;  // shared local memory a core's resident work-groups share
  int64_t timestamp_cycles_per_ms = 0;  // GPU timestamp cycles a millisecond (the stamps' clock)
  double read_floor_gbs = 0;  // the physical card's read floor, GB/s (0 = unknown)
  // The W4 decode GEMMs' auto k-split target in work-items, set by the serving options (XEN_W4_ITEMS through the
  // arch's step options); empty = the kernel's own default (kernels::kW4MinWorkItems).
  std::optional<int> w4_ksplit_items;
  // Launch rules' forms forced for a measurement (XEN_LAUNCH_FORMS, rt/launch_rules.hpp); none = every rule decides.
  LaunchForms forced{};

  constexpr bool operator==(const LaunchProfile &) const = default;
  // Nanoseconds per GPU timestamp cycle (stamps read without event profiling).
  double ns_per_timestamp() const { return 1e6 / static_cast<double>(timestamp_cycles_per_ms); }
};

// The geometry of a card of the table (Xe2: 8 threads per XVE at 128 GRF).
constexpr CardGeometry geometry_of(const util::CardSpec &c) {
  return {.xe_cores = c.xe_cores, .threads_per_xve = kXe2ThreadsPerXve, .timestamp_mhz = c.max_mhz, .read_floor_gbs = c.floor_gbs};
}

// The derived profile: every count is the cores times a per-core constant (no tuned rows exist yet).
[[nodiscard]] constexpr LaunchProfile derive(std::string_view key, const CardGeometry &g) {
  return {.key = key,
          .xe_cores = g.xe_cores,
          .thread_slots = g.xe_cores * kXvePerCore * g.threads_per_xve,
          .slm_bytes_per_core = g.slm_bytes_per_core,
          .timestamp_cycles_per_ms = int64_t{g.timestamp_mhz} * kCyclesPerMsPerMhz,
          .read_floor_gbs = g.read_floor_gbs,
          .w4_ksplit_items = std::nullopt};
}

[[nodiscard]] constexpr LaunchProfile derive(const util::CardSpec &c) { return derive(c.key, geometry_of(c)); }

// The B70 derives the values the kernels were tuned with: 32 cores (the attention tail plan, the
// W4A8 per-row prefill's waves), 2,048 thread slots (the W4 9-16-row decode shape), 128 KiB of SLM a core, 2.8 GHz
// stamps and 604 GB/s.
static_assert(derive(*util::card_by_key("b70")) == LaunchProfile{.key = "b70",
                                                                .xe_cores = 32,
                                                                .thread_slots = 2048,
                                                                .slm_bytes_per_core = 128 * 1024,
                                                                .timestamp_cycles_per_ms = 2'800'000,
                                                                .read_floor_gbs = 604,
                                                                .w4_ksplit_items = std::nullopt});

// A launch whose thread count the model fixes (one thread per output tile and k part, the k split being the B70's:
// a row's bits) runs in two waves where it overflows the card's thread slots, the second nearly empty (the dense 27B's
// gate | up: 1,088 threads a card against 1,024 slots on 16 cores). Packing two of its tiles into each thread keeps
// every tile's arithmetic and halves the threads: true when that is what makes the launch fit one wave. A B70 packs
// only launches of 2,049-4,096 threads: of the shipped settings the dense 27B's one-card gate | up in prompt calls of
// <= 32 rows (2,176 threads) and its draft-vocabulary head in int4 (3,076); kernels/gemm/w4_decode_body.hpp says
// which row shapes have a packed body, tests/test_launch_shapes.cpp pins the shipped launches per preset and card.
[[nodiscard]] constexpr bool pairs_into_one_wave(const LaunchProfile &p, int64_t threads) {
  return threads > p.thread_slots && threads <= 2 * int64_t{p.thread_slots};
}
static_assert(!pairs_into_one_wave(derive(*util::card_by_key("b70")), 2048) && pairs_into_one_wave(derive(*util::card_by_key("b50")), 1088),
              "a B70 runs the 27B's W4 decode launches unpacked; 16 cores pack its 1,088-thread gate | up");

// The clock a device wait bound counts in: the fastest timestamp clock of the card table, so a bound of N ms waits at
// least N ms on every card (on a slower clock it only stretches; a bound is an upper limit, not a measurement).
constexpr int64_t wait_bound_mhz() {
  int64_t mhz = 0;
  for (const auto &c : util::kCards) mhz = std::max<int64_t>(mhz, c.max_mhz);
  return mhz;
}
// The GPU timestamp cycles a millisecond of a device wait bound (wait_bound_mhz), for bounds set at run time.
inline constexpr uint64_t kWaitBoundCyclesPerMs = static_cast<uint64_t>(wait_bound_mhz() * kCyclesPerMsPerMhz);
// A device wait bound of `ms` milliseconds in GPU timestamp cycles (the option structs' wait_cycles defaults; consteval
// so the device code sees the same literal it always did).
consteval uint64_t wait_bound_cycles(uint64_t ms) { return ms * kWaitBoundCyclesPerMs; }
static_assert(wait_bound_cycles(1000) == 2'800'000'000ull, "the bounds the kernels were tuned with (2.8 GHz)");

// XEN_LAUNCH_PROFILE (--launch-profile, docs/server-env.md): the launch shapes of another card's core count on this
// card's memory (XEN_EMU_CARD also hides memory). Unset, empty or "auto" = from the card (or the emulated card).
inline std::string_view launch_profile_value() { return util::env_text("XEN_LAUNCH_PROFILE").value_or(""); }
inline bool launch_profile_auto(std::string_view v) { return v.empty() || v == "auto"; }
inline bool launch_profile_valid(std::string_view v) { return launch_profile_auto(v) || util::card_by_key(v) != nullptr; }
// XEN_LAUNCH_FORMS (docs/server-env.md, rt/launch_rules.hpp): launch rules' forms forced for a measurement.
inline std::string_view launch_forms_value() { return util::env_text("XEN_LAUNCH_FORMS").value_or(""); }

// One card of a fabric as the resolution sees it.
struct FabricCard {
  util::CardView view;  // identity and effective cores (XEN_EMU_CARD applied)
  int threads_per_xve = 0;  // the device's report at 128 GRF (0 = not reported)
  int clock_mhz = 0;  // the device's reported clock, used only for a card not in the table (0 = not reported)
};

// A fabric's resolved profile: what every card's kernels read, and the load log's "profile:" line.
struct FabricProfile {
  std::vector<LaunchProfile> per_card;  // the launch fields are the fabric's; clock and floor each card's own
  PairRows pair_rows;  // two cards: how a call's rows divide between them (rt/pair_rows.hpp); even otherwise
  std::string source;  // where the launch shapes come from
  std::vector<std::string> warnings;  // unlike cards, fallbacks: one log line each
  std::string describe() const;  // the "profile: ..." line's text (after the colon)
};

namespace launch_profile_detail {

inline std::string commas(int64_t v) {
  std::string s = std::to_string(v);
  for (int i = static_cast<int>(s.size()) - 3; i > 0; i -= 3) s.insert(static_cast<size_t>(i), ",");
  return s;
}

inline const util::CardSpec *runs_as(const util::CardView &v) { return v.emu ? v.emu : v.phys; }

// The compute weight a card runs with (util::compute_weight): the table's for the card it runs as (the emulated card
// under XEN_EMU_CARD), else its effective cores times the clock the device reports; 0 = unknown.
inline uint32_t compute_weight_of(const FabricCard &c) {
  if (const util::CardSpec *as = runs_as(c.view)) return util::compute_weight(*as);
  return c.view.cores > 0 && c.clock_mhz > 0 ? static_cast<uint32_t>(c.view.cores) * static_cast<uint32_t>(c.clock_mhz) : 0;
}

// The physical card's timestamp clock: the table's for a known card, else the device's report, else the B70's (logged).
inline int timestamp_mhz_of(const FabricCard &c, std::vector<std::string> &warnings) {
  if (c.view.phys) return c.view.phys->max_mhz;
  if (c.clock_mhz > 0) return c.clock_mhz;
  const util::CardSpec &b70 = *util::card_by_key("b70");
  warnings.push_back("the device reports no clock: GPU timestamps taken at the " + std::string(b70.name) + "'s " + commas(b70.max_mhz) + " MHz");
  return b70.max_mhz;
}

}  // namespace launch_profile_detail

// The profile of a fabric of `cards` under XEN_LAUNCH_PROFILE = `override_value`: the smallest card's (fewest
// effective cores; every rank must run the same k splits and split sums), or the override card's, with the launch
// forms XEN_LAUNCH_FORMS = `forms_value` forces; and, for two cards, how a call's rows divide between them (by their
// compute weights: an override changes the launch shapes, not the cards). Throws std::runtime_error for an unknown
// override or one with more cores than the smallest card runs with (a profile can only take cores away, as
// XEN_EMU_CARD), and std::invalid_argument for a forms text parse_launch_forms refuses.
[[nodiscard]] inline FabricProfile resolve_fabric_profile(std::span<const FabricCard> cards, std::string_view override_value,
                                                          std::string_view forms_value = {}) {
  namespace d = launch_profile_detail;
  if (cards.empty()) throw std::runtime_error("launch profile: a fabric without cards");
  const LaunchForms forced = parse_launch_forms(forms_value);
  FabricProfile out;
  const FabricCard *least = &cards.front();
  for (const FabricCard &c : cards)
    if (c.view.cores < least->view.cores) least = &c;
  for (const FabricCard &c : cards)
    if (c.view.cores != least->view.cores || d::runs_as(c.view) != d::runs_as(least->view)) {
      out.warnings.push_back("the fabric's cards differ: every card runs the launch profile of its smallest (" + std::to_string(least->view.cores) +
                             " Xe cores)");
      break;
    }

  const util::CardSpec *as = d::runs_as(least->view);
  std::string_view key = as ? std::string_view(as->key) : std::string_view("device");
  int cores = least->view.cores;
  if (cores <= 0) {
    const util::CardSpec &b70 = *util::card_by_key("b70");
    cores = b70.xe_cores;
    out.warnings.push_back("the device reports no Xe cores: launch shapes for the " + std::string(b70.name) + "'s " + std::to_string(cores));
  }
  out.source = least->view.emu ? "emulated card (XEN_EMU_CARD)" : least->view.phys ? "from the card" : "an unlisted card: its own geometry";
  if (!launch_profile_auto(override_value)) {
    const util::CardSpec *o = util::card_by_key(override_value);
    if (!o) {
      std::string all = "auto";
      for (const auto &c : util::kCards) all += std::string("|") + c.key;
      throw std::runtime_error("XEN_LAUNCH_PROFILE=" + std::string(override_value) + ": not a known card (" + all + ")");
    }
    if (o->xe_cores > cores)
      throw std::runtime_error("XEN_LAUNCH_PROFILE=" + std::string(override_value) + ": the " + o->name + "'s " + std::to_string(o->xe_cores) +
                               " Xe cores are more than this fabric runs with (" + std::to_string(cores) +
                               "); a launch profile can only take cores away");
    key = o->key;
    cores = o->xe_cores;
    out.source = "XEN_LAUNCH_PROFILE (the card's memory unchanged)";
  }
  const int threads = least->threads_per_xve > 0 ? least->threads_per_xve : kXe2ThreadsPerXve;
  if (least->threads_per_xve <= 0)
    out.warnings.push_back("the device reports no threads per XVE: thread slots taken at Xe2's " + std::to_string(kXe2ThreadsPerXve));

  if (cards.size() == 2) {
    const uint32_t weight0 = d::compute_weight_of(cards[0]), weight1 = d::compute_weight_of(cards[1]);
    if (weight0 == 0 || weight1 == 0) out.warnings.push_back("a card reports no Xe cores or clock: a two-card call's rows are halved");
    out.pair_rows = pair_rows(forced, weight0, weight1);
  }

  for (const FabricCard &c : cards) {
    const CardGeometry g{.xe_cores = cores,
                         .threads_per_xve = threads,
                         .timestamp_mhz = d::timestamp_mhz_of(c, out.warnings),
                         .read_floor_gbs = c.view.phys ? c.view.phys->floor_gbs : 0};
    LaunchProfile p = derive(key, g);
    p.forced = forced;
    out.per_card.push_back(p);
  }
  return out;
}

inline std::string FabricProfile::describe() const {
  namespace d = launch_profile_detail;
  const LaunchProfile &p = per_card.front();
  char floor[48] = "unknown";
  if (p.read_floor_gbs > 0) std::snprintf(floor, sizeof floor, "%g GB/s", p.read_floor_gbs);
  const std::string forced = p.forced.any() ? ", forced launch forms " + p.forced.describe() : "";
  return std::string(p.key) + " derived, " + source + ": " + std::to_string(p.xe_cores) + " Xe cores, " + d::commas(p.thread_slots) +
         " thread slots at 128 GRF, GPU timestamps " + d::commas(p.timestamp_cycles_per_ms / kCyclesPerMsPerMhz) + " MHz, read floor " + floor + forced;
}

}  // namespace xenithium::rt
