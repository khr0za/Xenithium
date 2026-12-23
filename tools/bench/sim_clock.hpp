// Changed by khr0za.
// blueshift-bench's clock (sim_clock.cpp). A mock run dilates it: simulated time runs `factor` times faster than the real
// steady clock, and every wait of the bench (request schedules, pauses, idle windows) and of the fake endpoint is a
// simulated wait. A simulated minute of load then takes a fraction of a real one, and every duration the report shows
// is simulated. Factor 1, the default of every real run, is the real steady clock.
#pragma once

#include <chrono>

namespace xenithium::bench {

struct Clock {
  using duration = std::chrono::steady_clock::duration;
  using rep = duration::rep;
  using period = duration::period;
  using time_point = std::chrono::steady_clock::time_point;  // the type the TLS layer's deadlines use: simulated values on the steady clock
  static constexpr bool is_steady = true;

  [[nodiscard]] static time_point now();
  // Sets the dilation (simulated seconds per real second). Call before any request is made: the clock re-anchors here.
  static void set_dilation(double factor);
  [[nodiscard]] static double dilation();
  // Waits `simulated` simulated seconds: the real wait is that divided by the dilation.
  static void sleep_for(std::chrono::duration<double> simulated);
};

}  // namespace xenithium::bench
