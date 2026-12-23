// Changed by khr0za.
// blueshift-bench's clock (sim_clock.hpp): the real steady clock, or a dilated one in a mock run.
#include "sim_clock.hpp"

#include <thread>

namespace xenithium::bench {

namespace {

using RealClock = std::chrono::steady_clock;

// Simulated seconds per real second, and the instant both clocks were last anchored at. Set before the run's threads
// start (set_dilation), read by all of them afterwards.
double g_factor = 1;
RealClock::time_point g_real_anchor = RealClock::now();
Clock::time_point g_sim_anchor{g_real_anchor.time_since_epoch()};

}  // namespace

Clock::time_point Clock::now() {
  const RealClock::duration real_elapsed = RealClock::now() - g_real_anchor;
  return g_sim_anchor + std::chrono::duration_cast<duration>(real_elapsed * g_factor);
}

void Clock::set_dilation(double factor) {
  g_sim_anchor = now();
  g_real_anchor = RealClock::now();
  g_factor = factor;
}

void Clock::sleep_for(std::chrono::duration<double> simulated) { std::this_thread::sleep_for(simulated / g_factor); }

double Clock::dilation() { return g_factor; }

}  // namespace xenithium::bench
