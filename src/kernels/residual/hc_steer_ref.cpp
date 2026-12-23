// Host references of the steering kernels (hc_steer.hpp), in double: RadianceOpenCast's arithmetic (Apache-2.0).
#include <algorithm>
#include <cmath>
#include <vector>

#include "xenithium/kernels/residual/hc_steer.hpp"

namespace xenithium::kernels {

void steer_stream_ref(double *h, int n, const SteerEntry &e, double scale, const float *dir, const float *u, const float *v, int rank) {
  const double eff = scale * e.scale * (e.mode == static_cast<int>(SteerMode::low_rank) ? e.target : 1.0);
  if (!e.active) return;
  double hh = 0;
  for (int i = 0; i < n; ++i) hh += h[i] * h[i];
  const double len = std::sqrt(hh);
  std::vector<double> d(static_cast<size_t>(n), 0.0);
  double a = e.rho, b = 0;  // h' = a h + b d
  if (eff != 0 && hh > 1e-24) {
    const auto mode = static_cast<SteerMode>(e.mode);
    if (mode == SteerMode::low_rank) {
      for (int r = 0; r < rank; ++r) {
        double p = 0;
        for (int i = 0; i < n; ++i) p += v[r * n + i] * h[i];
        const double z = std::max(0.0, std::tanh(p / len + e.b[r]));
        for (int i = 0; i < n; ++i) d[static_cast<size_t>(i)] += z * u[r * n + i];
      }
    } else {
      for (int i = 0; i < n; ++i) d[static_cast<size_t>(i)] = eff * dir[i];
    }
    double dd = 0, hd = 0;
    for (int i = 0; i < n; ++i) dd += d[static_cast<size_t>(i)] * d[static_cast<size_t>(i)], hd += h[i] * d[static_cast<size_t>(i)];
    const double dl = std::sqrt(dd);
    auto kept_length = [&](double f) {
      double uu = 0;
      for (int i = 0; i < n; ++i) uu += std::pow(h[i] + f * d[static_cast<size_t>(i)], 2);
      a = e.rho * len / std::sqrt(uu), b = a * f;
    };
    if (dd > 1e-12 || (mode != SteerMode::low_rank && dd > 1e-24)) switch (mode) {
        case SteerMode::additive: b = e.rho; break;
        case SteerMode::norm_preserving: kept_length(1); break;
        case SteerMode::low_rank: kept_length(eff * len / std::max(1.0, dl)); break;
        case SteerMode::clamped: {
          const double f = std::clamp(((e.is_cos ? e.target * len : e.target) - hd / dl) / dl, 0.0, 1.0);
          if (f > 1e-12) kept_length(f);
          break;
        }
        case SteerMode::geodesic: {
          const double c0 = std::clamp(hd / dl / len, -1.0, 1.0), c1 = std::clamp(e.is_cos ? e.target : e.target / len, -1.0, 1.0);
          if (c0 >= c1) break;
          const double th = std::acos(c0) - std::min(1.0, dl) * (std::acos(c0) - std::acos(c1));
          double pp = 0;
          for (int i = 0; i < n; ++i) pp += std::pow(h[i] - hd / dd * d[static_cast<size_t>(i)], 2);
          if (pp <= 1e-12 * hh) break;
          a = e.rho * len * std::sin(th) / std::sqrt(pp);
          b = e.rho * len * std::cos(th) / dl - a * hd / dd;
          break;
        }
      }
  }
  for (int i = 0; i < n; ++i) h[i] = a * h[i] + b * d[static_cast<size_t>(i)];
}

SteerGateOut steer_score_ref(const double *h, int S, int n, const float *mu, const float *c, int protos, bool stream_mean) {
  SteerGateOut o;
  const auto N = static_cast<size_t>(n);
  double best = -1e30, all = 0;
  for (int k = 0; k < protos; ++k) {
    double sum = 0, dot_all = 0;
    int valid = 0;
    for (size_t s = 0; s < static_cast<size_t>(S); ++s) {
      double ss = 0, cc = 0, dot = 0;
      for (size_t j = s * N; j < (s + 1) * N; ++j) {
        const double d = h[j] - mu[j], w = c[static_cast<size_t>(k) * static_cast<size_t>(S) * N + j];
        ss += d * d, cc += w * w, dot += d * w;
      }
      if (k == 0) all += ss;
      if (k == 0 && s == 0) o.energy0 = static_cast<float>(ss);
      dot_all += dot;
      if (ss > 1e-12 && cc > 1e-12) sum += std::clamp(dot / std::sqrt(ss * cc), -1.0, 1.0), ++valid;
    }
    if (stream_mean) best = std::max(best, valid ? sum / valid : -1e30);
    else best = dot_all / std::sqrt(all + 1e-12);
  }
  if (!stream_mean) o.energy0 = static_cast<float>(all);
  o.score = best < -1e29 ? 0.f : static_cast<float>(best);
  return o;
}

float steer_control_ref(const SteerGateCfg &c, int phase, float gate_scale, float I, float e, SteerGateOut &out) {
  out.I = I, out.e = e;
  if (phase < 2 || phase > 4 || !((c.phase_mask >> (phase - 2)) & 1)) return 0.f;
  const double v = c.sign * out.score;
  const double now = c.tau_hi > c.tau_lo ? std::clamp((v - c.tau_lo) / (static_cast<double>(c.tau_hi) - c.tau_lo), 0.0, 1.0) : v >= c.tau_lo ? 1.0 : 0.0;
  const double u = c.kp * now + c.ki * I + c.kd * (now - e);
  out.I = static_cast<float>(std::clamp(c.gamma * I + now, 0.0, static_cast<double>(c.i_max)));
  out.e = static_cast<float>(now);
  return static_cast<float>(std::clamp(u, 0.0, 1.0)) * c.scale * gate_scale;
}

}  // namespace xenithium::kernels
