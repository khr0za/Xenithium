// Xenithium · how many waves a launch takes on a card: the resident work-groups a core holds by its hardware threads
// and its shared local memory, and the pick among a launch's bit-neutral forms by that count.
// A wave is every core holding as many of the launch's work-groups as fit at once; a launch whose groups do not fill
// a whole number of waves leaves cores idle in its last one. A launch-shape rule (the GDN scan's staging in
// kernels/linear_attention/gdn_scan_stage.hpp) states each form's group (threads, SLM, GRF mode) and group count, and the
// rule follows the card through the profile: on a B70 a form the kernel was tuned with keeps its place whenever no
// other form saves a wave (fewest_waves keeps the first of a tie).
// Host-only (no SYCL), constexpr: the host tests and the sweep tool (xenithium-probe tune) read the same arithmetic.
#pragma once

#include <algorithm>
#include <concepts>
#include <cstdint>
#include <functional>
#include <limits>
#include <span>
#include <stdexcept>

#include "xenithium/rt/launch_profile.hpp"

namespace xenithium::rt {

// A kernel's register mode: 256 GRF halves the hardware threads a vector engine holds.
enum class Grf : uint8_t { k128, k256 };

// What one work-group of a launch holds on its core while it runs.
struct GroupFootprint {
  int threads = 1;  // hardware threads: ESIMD work-items, or SIMT work-items / the sub-group size
  int slm_bytes = 0;  // shared local memory it declares
  Grf grf = Grf::k128;
};

// A launch as the wave count sees it: its groups, all alike.
struct LaunchShape {
  GroupFootprint group;
  int64_t groups = 0;
};

// Hardware threads one core holds in `grf` mode.
[[nodiscard]] constexpr int thread_slots_per_core(const LaunchProfile &p, Grf grf) {
  const int at128 = p.thread_slots / p.xe_cores;
  return grf == Grf::k256 ? at128 / 2 : at128;
}

// Work-groups of footprint `g` one core holds at once: the fewer of what its threads and its SLM allow (0: the group
// does not fit a core at all).
[[nodiscard]] constexpr int groups_per_core(const LaunchProfile &p, const GroupFootprint &g) {
  const int by_threads = g.threads > 0 ? thread_slots_per_core(p, g.grf) / g.threads : 0;
  const int by_slm = g.slm_bytes > 0 ? p.slm_bytes_per_core / g.slm_bytes : by_threads;
  return std::min(by_threads, by_slm);
}

// Work-groups of footprint `g` the whole card holds at once.
[[nodiscard]] constexpr int64_t groups_per_wave(const LaunchProfile &p, const GroupFootprint &g) {
  return int64_t{groups_per_core(p, g)} * p.xe_cores;
}

// A launch whose group fits no core: never chosen by fewest_waves.
inline constexpr int64_t kNoWaveFits = std::numeric_limits<int64_t>::max();

// Waves the launch takes on a card of profile `p` (kNoWaveFits when its group fits no core).
[[nodiscard]] constexpr int64_t waves(const LaunchProfile &p, const LaunchShape &s) {
  const int64_t per_wave = groups_per_wave(p, s.group);
  if (per_wave <= 0) return kNoWaveFits;
  return (s.groups + per_wave - 1) / per_wave;
}

// The form among `forms` whose launch (`shape_of(form)`) takes the fewest waves; a tie keeps the earlier form, so a
// rule lists the form its kernel was tuned with first and moves off it only where another form saves a wave.
template <class Form, class ShapeOf>
  requires std::invocable<const ShapeOf &, Form> && std::same_as<std::invoke_result_t<const ShapeOf &, Form>, LaunchShape>
[[nodiscard]] constexpr Form fewest_waves(const LaunchProfile &p, std::span<const Form> forms, const ShapeOf &shape_of) {
  if (forms.empty()) throw std::invalid_argument("fewest_waves: no form to choose from");
  Form best = forms.front();
  int64_t best_waves = waves(p, std::invoke(shape_of, best));
  for (const Form f : forms.subspan(1)) {
    const int64_t w = waves(p, std::invoke(shape_of, f));
    if (w < best_waves) {
      best = f;
      best_waves = w;
    }
  }
  return best;
}

}  // namespace xenithium::rt
