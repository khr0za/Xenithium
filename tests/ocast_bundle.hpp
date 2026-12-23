// A synthetic .ocast bundle for the tests: a writer of the format and a small random bundle with every kind of part.
#pragma once

#include <cmath>
#include <cstdint>
#include <cstring>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include "xenithium/util/sha256.hpp"

namespace xenithium::test {

struct BundleWriter {
  std::string policy;
  struct T {
    std::string name;
    std::vector<uint32_t> dims;
    std::vector<float> v;
  };
  std::vector<T> tensors;

  std::string bytes() const {
    auto up = [](size_t n) { return (n + 255) / 256 * 256; };
    const size_t dir = up(64 + policy.size()), data = up(dir + tensors.size() * 64);
    size_t end = data;
    for (const T &t : tensors) end = up(end) + t.v.size() * 4;
    std::string b(end, '\0');
    auto put = [&](size_t at, const auto &v) { std::memcpy(b.data() + at, &v, sizeof v); };
    std::memcpy(b.data(), "OCAST\0\0\0", 8);
    put(8, uint32_t{2}), put(16, uint64_t{64}), put(24, uint64_t{policy.size()}), put(32, uint64_t{dir});
    put(40, static_cast<uint32_t>(tensors.size())), put(48, uint64_t{data}), put(56, uint64_t{end - data});
    std::memcpy(b.data() + 64, policy.data(), policy.size());
    size_t at = data;
    for (size_t i = 0; i < tensors.size(); ++i) {
      const T &t = tensors[i];
      const size_t e = dir + i * 64;
      at = up(at);
      std::memcpy(b.data() + e, t.name.data(), t.name.size());
      b[e + 28] = 0, b[e + 29] = static_cast<char>(t.dims.size());
      for (size_t d = 0; d < t.dims.size(); ++d) put(e + 32 + d * 4, t.dims[d]);
      put(e + 48, uint64_t{at}), put(e + 56, uint64_t{t.v.size() * 4});
      std::memcpy(b.data() + at, t.v.data(), t.v.size() * 4);
      at += t.v.size() * 4;
    }
    util::Sha256 s;
    s.update(b);
    const auto d = s.finish();
    b.append(reinterpret_cast<const char *>(d.data()), d.size());
    return b;
  }
};

// Two routes, three experts (low-rank, low-rank, geodesic) on layers first .. first + 1, two gates read after `first`
// (the first with a PID controller and the think exit on it).
inline BundleWriter small_bundle(int S, int H, int first, unsigned seed = 1) {
  std::mt19937 rng(seed);
  std::normal_distribution<float> nd;
  const uint32_t s = static_cast<uint32_t>(S), h = static_cast<uint32_t>(H), W = s * h;
  BundleWriter w;
  auto unit = [&](std::vector<uint32_t> dims, uint32_t n) {  // rows of n values, each of length 1
    size_t all = 1;
    for (uint32_t d : dims) all *= d;
    std::vector<float> v(all);
    for (size_t r = 0; r < all; r += n) {
      double ss = 0;
      for (size_t i = r; i < r + n; ++i) v[i] = nd(rng), ss += v[i] * v[i];
      for (size_t i = r; i < r + n; ++i) v[i] = static_cast<float>(v[i] / std::sqrt(ss));
    }
    return std::pair(dims, v);
  };
  auto add = [&](std::string name, auto t) { w.tensors.push_back({std::move(name), t.first, t.second}); };
  auto fill = [&](std::vector<uint32_t> dims, float a, float spread) {
    size_t all = 1;
    for (uint32_t d : dims) all *= d;
    std::vector<float> v(all);
    for (float &x : v) x = a + spread * nd(rng);
    return std::pair(dims, v);
  };
  const std::string a = std::to_string(first), b = std::to_string(first + 1);
  w.policy = R"({"mode":"cast","arch_hint":"test","hc":)" + std::to_string(S) + R"(,"scale":1.0,"layer_range":[)" + a + "," + b +
             R"(],"cast":{"router_layer":)" + a +
             R"(,"n_routes":2,"n_experts":3,"think_after":3,"min_margin":0.001,"route_names":["code","prose"],"router_bias":[0.0,0.0],)"
             R"("route_map":[[0,1,2],[1,-1,2]],"low_rank_rank":2,"expert_alpha":[0.1,0.06,0.0],)"
             R"("expert_inject_mode":["lowrank_geodesic","lowrank_geodesic","geodesic_cosine_clamp"],"expert_target_cos":[0,0,[0.2,0.3]],)"
             R"("think_exit":{"enabled":true,"min_think_tokens":4,"pid_gate_index":0,"pid_threshold":0.5,"pid_full":1.5,)"
             R"("max_think_tokens":100,"reserve_output_tokens":10,"ramp_tokens":50,"bias_start":2.0,"bias_max":12.0},)"
             R"("think_exit_by_effort":{"low":{"max_think_tokens":20}}},)"
             R"("token_gates":{"k_protos":2,"use_stream_mean_cos":true,"scale":1.0,"gate_layer":)" + a + R"(,"layer_range":[)" + a + "," + b +
             R"(],"gates":[{"name":"loop","tau_lo":-0.05,"tau_hi":0.05,"scale":0.4,"phase_mask":3,"inject_mode":"geodesic_cosine_clamp","target_cos":0.1,)"
             R"("pid":{"kp":0.6,"ki":0.2,"kd":0.1,"gamma":0.9,"i_max":4.0}},)"
             R"({"name":"hedge","tau_lo":-0.1,"tau_hi":0.1,"scale":0.2,"phase_mask":7,"inject_mode":"norm_preserving"}]},)"
             R"("default_profile":"quality","auto_select":{"tools":"agentic-safe","low_effort":"fast","default":"quality"},)"
             R"("profiles":{"quality":{},"fast":{"alpha_scale":0.5},"agentic-safe":{"skip_answer":true}}})";
  add("router.mu", fill({s, h}, 0.f, 0.1f));
  add("router.w", unit({2, W}, W));
  add("tgate.mu", fill({W}, 0.f, 0.1f));
  add("tgate.c_mp", unit({2, 2, s, h}, h));
  add("gate.rho", fill({2, s}, 1.f, 0.01f));
  add("gate.stream_scale", fill({2, s}, 1.f, 0.1f));
  add("exp.rho", fill({2, 3, s}, 1.f, 0.01f));
  add("exp.stream_scale", fill({2, 3, s}, 1.f, 0.1f));
  for (const std::string &l : {a, b}) {
    add("direction." + l, unit({3 * s, h}, h));
    add("lowrank.u." + l, unit({3, s, 2, h}, h));
    add("lowrank.v." + l, unit({3, s, 2, h}, h));
    add("lowrank.b." + l, fill({3, s, 2}, 0.3f, 0.2f));
    add("tgate.dir.g0." + l, unit({W}, h));
    add("tgate.dir.g1." + l, unit({W}, h));
  }
  return w;
}

}  // namespace xenithium::test
