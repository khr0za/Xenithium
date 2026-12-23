// Host gate for activation steering (model/ocast.hpp): the file's checks, routes, profiles, the think exit, the loop
// detector, and the per-sequence state over chains, trees, rejected drafts and a preemption.
#include <array>
#include <cmath>
#include <cstdio>
#include <functional>
#include <stdexcept>
#include <string>
#include <vector>

#include "ocast_bundle.hpp"
#include "xenithium/model/ocast.hpp"

namespace {
namespace k = xenithium::kernels;
namespace m = xenithium::model;
int g_failures = 0;
void expect(bool ok, const std::string &what) {
  std::printf("[%s] %s\n", ok ? "PASS" : "FAIL", what.c_str());
  if (!ok) ++g_failures;
}
bool refuses(const std::function<void()> &f, const std::string &word) {
  try {
    f();
  } catch (const std::exception &e) {
    return std::string(e.what()).find(word) != std::string::npos;
  }
  return false;
}
constexpr int S = 4, H = 32, L = 3;
constexpr int kOpen = 900, kClose = 901;

using Outs = std::vector<k::SteerGateOut>;
Outs outs(int rows, float tag) {  // what the gates "read": a recognisable state per row
  Outs o(static_cast<size_t>(rows) * k::kSteerMaxGates);
  for (int r = 0; r < rows; ++r)
    for (int g = 0; g < k::kSteerMaxGates; ++g) {
      auto &x = o[static_cast<size_t>(r * k::kSteerMaxGates + g)];
      x.score = tag * 37.f + static_cast<float>(r * 11 % 7), x.I = 0.01f * (tag + static_cast<float>(r)), x.e = 0.001f * (tag + static_cast<float>(r));
    }
  return o;
}
m::SteerRequest request() {
  m::SteerRequest r;
  r.on = true, r.think_open = kOpen, r.think_close = kClose, r.in_think = true, r.max_tokens = 1000;
  return r;
}

void test_file() {
  const auto w = xenithium::test::small_bundle(S, H, L);
  const std::string good = w.bytes();
  const auto o = m::Ocast::parse(good, "t.ocast");
  expect(o.streams == S && o.hidden == H && o.routes == 2 && o.experts == 3 && o.gates.size() == 2 && o.rank == 2 && o.first == L && o.last == L + 1 &&
             o.last_layer() == L + 1 && o.gates_read(L) && !o.gates_read(L + 1) && o.steers(L + 1) && !o.steers(L + 2),
         "the bundle's shape, layers and gates");
  expect(o.gates[0].cfg.kp == 0.6f && o.gates[0].cfg.i_max == 4.f && o.gates[0].cfg.phase_mask == 3 && o.gates[1].move.mode == k::SteerMode::norm_preserving,
         "the gates' controllers and modes");
  expect(o.expert_move(2, L).target == 0.2f && o.expert_move(2, L + 1).target == 0.3f && o.expert_move(0, L).target == 0.1f, "targets per layer, a low-rank expert's step");
  std::string bad = good;
  bad[bad.size() / 2] ^= 1;
  expect(refuses([&] { m::Ocast::parse(bad, "t"); }, "SHA-256"), "a flipped bit is refused");
  expect(refuses([&] { m::Ocast::parse(good.substr(0, good.size() - 100), "t"); }, "SHA-256"), "a cut file is refused");
  expect(refuses([&] { m::Ocast::parse("GGUF" + std::string(200, 'x'), "t"); }, "not an .ocast"), "another format is refused");
  auto w2 = w;
  w2.tensors[0].v[3] = NAN;
  expect(refuses([&] { m::Ocast::parse(w2.bytes(), "t"); }, "not finite"), "a NaN is refused");
  auto w3 = w;
  w3.tensors.pop_back(), w3.tensors.erase(w3.tensors.begin() + 1);
  expect(refuses([&] { m::Ocast::parse(w3.bytes(), "t"); }, "router.w is missing"), "a missing tensor is refused by name");
  // two tensors of the same size pointed at the same bytes (re-signed): refused before any is read
  std::string alias = good.substr(0, good.size() - 32);
  uint64_t dir = 0, at0 = 0;
  std::memcpy(&dir, alias.data() + 32, 8);
  std::memcpy(&at0, alias.data() + dir + 48, 8);
  expect(w.tensors[0].v.size() == w.tensors[2].v.size(), "the test bundle's tensors 0 and 2 are of one size");
  std::memcpy(alias.data() + dir + 2 * 64 + 48, &at0, 8);
  xenithium::util::Sha256 sha;
  sha.update(alias);
  const auto digest = sha.finish();
  alias.append(reinterpret_cast<const char *>(digest.data()), digest.size());
  expect(refuses([&] { m::Ocast::parse(alias, "t"); }, "share bytes"), "tensors that share bytes are refused");
}

void test_route_profile() {
  auto o = m::Ocast::parse(xenithium::test::small_bundle(S, H, L).bytes(), "t");
  const auto &mu = o.find("router.mu")->data, &w = o.find("router.w")->data;
  const size_t W = static_cast<size_t>(S) * H;
  std::vector<float> h(W);
  bool ok = true;
  for (int r = 0; r < 2; ++r) {
    for (size_t j = 0; j < W; ++j) h[j] = mu[j] + 5 * w[static_cast<size_t>(r) * W + j];
    const auto q = o.route(h);
    ok &= q.route == r && q.margin > 0.5f && q.strength == 1.f;
  }
  expect(ok, "a row along a route's direction takes it");
  for (size_t j = 0; j < W; ++j) h[j] = mu[j] + w[j] + w[W + j];
  expect(!o.route(h).route || o.route(h).margin >= o.min_margin, "a close call takes none");
  o.min_margin = 3.f;
  expect(!o.route(h).route, "under the margin: none");
  expect(o.profile("", true, "")->skip_answer && o.profile("", false, "low")->alpha_scale == 0.5f && o.profile("", false, "high")->alpha_scale == 1.f &&
             o.profile("FAST", true, "")->alpha_scale == 0.5f && !o.profile("nope", false, ""),
         "profiles: by tools, by effort, by name, unknown");
  expect(o.exit_for("low").max_think == 20 && o.exit_for("minimal").max_think == 20 && o.exit_for("high").max_think == 100 && o.exit_for("low").min_think == 4,
         "the think exit by effort inherits the bundle's");
  const auto &t = o.think_exit;
  expect(t.bias(3, 3, 1000, 9.f) == 0.f && t.bias(10, 10, 1000, 0.4f) == 0.f && t.bias(10, 10, 1000, 0.5f) == 2.f && t.bias(10, 10, 1000, 1.0f) == 7.f &&
             t.bias(10, 10, 1000, 5.f) == 12.f && t.bias(125, 125, 1000, 0.f) == 7.f,
         "the think exit's ramps: the controller, the thinking budget");
  expect(t.bias(1, 990, 1000, 0.f) >= 10000.f && t.bias(60, 60, 1000, 0.f) == 0.f, "the reserved output closes the block");
}

void test_loop() {
  std::array<float, 128> r{};
  bool ok = true;
  for (int p : {1, 2, 3, 5, 20}) {
    const int reps = p == 1 ? 20 : p == 2 ? 12 : p <= 4 ? 8 : 6;
    int hit = -1;
    for (int n = 0; n < 128; ++n) {
      r[static_cast<size_t>(n)] = static_cast<float>(n % p) * 100.f;
      if (hit < 0 && m::steer_loop(r, n + 1)) hit = n + 1;
    }
    ok &= hit == p * reps;
  }
  expect(ok, "a period repeated often enough is a loop, at its last token");
  for (int n = 0; n < 128; ++n) r[static_cast<size_t>(n)] = static_cast<float>(n * n % 127) * 50.f;
  expect(!m::steer_loop(r, 128), "text that does not repeat is none");
}


// More preempted requests than the tracker keeps: the one parked longest is dropped, the others keep their route.
void test_parked_limit(const m::Ocast &o, std::span<const uint16_t> h) {
  m::SteerTracker t(o, 1, 8);
  const auto parked = static_cast<uint64_t>(m::SteerTracker::kParkedMax) + 1;
  for (uint64_t id = 1; id <= parked; ++id) {
    t.begin(0, id, request());
    t.prompt_row(0, h);
    t.end(0, true);
  }
  t.begin(0, 1, request());  // no prompt row: a request that comes back keeps the route it took, a new one has none
  const bool oldest_dropped = !t.view(0).route;
  bool others_kept = true;
  for (uint64_t id = 2; id <= parked; ++id) {
    t.begin(0, id, request());
    others_kept &= t.view(0).route == 0;
  }
  expect(oldest_dropped && others_kept, "past the parked limit the request parked longest is dropped");
}

void test_tracker() {
  const auto o = m::Ocast::parse(xenithium::test::small_bundle(S, H, L).bytes(), "t");
  const auto &mu = o.find("router.mu")->data, &w = o.find("router.w")->data;
  std::vector<uint16_t> h(static_cast<size_t>(S) * H);
  for (size_t j = 0; j < h.size(); ++j) {
    const float v = mu[j] + 5 * w[j];
    uint32_t b;
    std::memcpy(&b, &v, 4);
    h[j] = static_cast<uint16_t>(b >> 16);
  }
  m::SteerTracker t(o, 2, 16);
  k::SteerRow row[16];
  t.begin(0, 7, request());
  t.prompt_row(0, h);
  const int32_t a[4] = {1, 2, 3, 4};
  t.plan(0, a, 4, nullptr, 2, row);
  expect(row[0].parent == -1 && row[1].parent == 2 && row[3].parent == 4 && row[0].phase == 2 && row[1].phase == 2 && row[2].phase == 3 && row[0].expert == 0 &&
             row[2].expert == 1 && row[0].gate_scale == 1.f,
         "a chain: parents in step rows, the first thinking phase ends after think_after tokens");
  auto g = outs(6, 1.f);
  t.commit(0, g.data(), 2, nullptr);  // 2 of 4 kept
  t.plan(0, a, 1, nullptr, 0, row);
  expect(t.view(0).think == 2 && row[0].I[0] == g[3 * 8].I && row[0].e[1] == g[3 * 8 + 1].e, "rejected rows leave nothing behind");
  t.commit(0, outs(1, 2.f).data(), 1, nullptr);
  // a tree: 0 -> {1, 2}, 1 -> 3 (close), 2 -> 4
  const int32_t b[5] = {5, 6, 7, kClose, 8};
  const int par[5] = {-1, 0, 0, 1, 2};
  t.plan(0, b, 5, par, 0, row);
  expect(row[3].phase == 4 && row[3].expert == 2 && row[4].phase == 3 && row[3].parent == 1 && row[4].parent == 2, "a tree: each row's phase follows its path");
  const int kept[3] = {0, 1, 3};
  t.commit(0, outs(5, 3.f).data(), 3, kept);
  expect(!t.view(0).thinking && t.view(0).out == 6, "the kept path is committed");
  t.end(0, true);
  const int32_t wrote[6] = {1, 2, 1, 5, 6, kClose};  // the engine hands back what the request wrote: its prompt holds it now
  t.begin(1, 7, request(), wrote);
  expect(t.view(1).out == 6 && t.view(1).think == 5 && !t.view(1).thinking && t.view(1).route == 0 && !t.on(0), "a preempted request goes on in another slot");
  t.plan(1, a, 1, nullptr, 0, row);
  expect(row[0].phase == 4 && row[0].I[0] == outs(5, 3.f)[3 * 8].I, "a resumed request keeps its phase and its controllers");
  t.begin(0, 8, request());
  t.prompt_row(0, h);
  expect(t.view(0).out == 0, "a new request starts fresh");
  test_parked_limit(o, h);
  // a periodic run in the thinking block: the loop raises the close bias
  bool raised = false;
  for (int i = 0; i < 30; ++i) {
    t.plan(0, a, 1, nullptr, 0, row);
    raised |= i < 20 && t.bias(0, 0).add > 0;
    t.commit(0, outs(1, 1.f).data(), 1, nullptr);
  }
  t.plan(0, a, 1, nullptr, 0, row);
  expect(t.view(0).looped && !raised && t.bias(0, 0).token == kClose && t.bias(0, 0).add > 2.f && row[0].I[0] == 4.f, "a loop in the thinking raises </think>");
  auto tools = request();
  tools.tools = true;
  t.begin(0, 9, tools);
  t.prompt_row(0, h);
  const int32_t c[2] = {kClose, 5};
  t.plan(0, c, 2, nullptr, 0, row);
  expect(row[0].phase == 4 && row[0].expert == -1 && row[0].gate_scale == 1.f, "the tools profile leaves the answer's experts out, not the gates");
  t.begin(0, 10, m::SteerRequest{});
  t.plan(0, a, 2, nullptr, 0, row);
  t.commit(0, g.data(), 2, nullptr);
  expect(row[0].phase == 0 && row[1].gate_scale == 0.f && t.bias(0, 0).add == 0.f, "a request without steering has none");
  auto wrong = request();
  wrong.profile = "nope";
  expect(refuses([&] { t.begin(0, 11, wrong); }, "nope"), "an unknown profile is refused");
}

// The loop detector watches the think exit's gate (pid_gate_index), not always the first one.
void test_loop_gate() {
  for (const int watched : {0, 1}) {
    auto w = xenithium::test::small_bundle(S, H, L);
    const std::string from = R"("pid_gate_index":0)";
    w.policy.replace(w.policy.find(from), from.size(), R"("pid_gate_index":)" + std::to_string(watched));
    const auto o = m::Ocast::parse(w.bytes(), "t");
    m::SteerTracker t(o, 1, 4);
    std::array<bool, 2> looped{};
    for (const int still : {0, 1}) {  // the gate whose reading repeats; the other one's never does
      t.begin(0, static_cast<uint64_t>(still + 1), request());
      k::SteerRow row[4];
      for (int i = 0; i < 30; ++i) {
        const int32_t tok = 1;
        t.plan(0, &tok, 1, nullptr, 0, row);
        Outs g(static_cast<size_t>(k::kSteerMaxGates));
        for (int x = 0; x < 2; ++x) g[static_cast<size_t>(x)].score = x == still ? 1.f : static_cast<float>(i * i % 127);
        t.commit(0, g.data(), 1, nullptr);
      }
      looped[static_cast<size_t>(still)] = t.view(0).looped;
    }
    expect(o.loop_gate() == watched && looped[static_cast<size_t>(watched)] && !looped[static_cast<size_t>(1 - watched)],
           "the loop detector watches gate " + std::to_string(watched) + ", the think exit's");
  }
}

// Per-route and per-profile think exits: the bundle itself sets no thinking budget, as OpenCAST v6.2 bundles do.
void test_exit_choice() {
  auto w = xenithium::test::small_bundle(S, H, L);
  auto sub = [&](const std::string &a, const std::string &b) {
    const size_t at = w.policy.find(a);
    expect(at != std::string::npos, "the test bundle has " + a);
    if (at != std::string::npos) w.policy.replace(at, a.size(), b);
  };
  sub(R"("min_think_tokens":4,)", R"("min_think_tokens":30,)");
  sub(R"("max_think_tokens":100,)", R"("max_think_tokens":0,)");
  sub(R"("think_exit_by_effort":)", R"("think_exit_by_route":{"Code":{"max_think_tokens":8}},"think_exit_by_effort":)");
  sub(R"("fast":{"alpha_scale":0.5})", R"("fast":{"alpha_scale":0.5,"think_after":1,"think_exit":{"min_think_tokens":2,"max_think_tokens":6,"bias_start":3.0}})");
  const auto o = m::Ocast::parse(w.bytes(), "t");
  const auto &code = o.think_exit_by_route.at("code");
  const auto &fast = o.profiles.at("fast");
  expect(code.max_think == 8 && code.min_think == 8 && code.enabled && code.bias_max == 12.f && code.reserve_output == 10 && o.think_exit.min_think == 30 && o.think_exit.max_think == 0,
         "a route's think exit inherits the bundle's, its minimum no higher than its budget");
  expect(fast.exit && fast.think_after == 1 && fast.exit->bias_start == 3.f && fast.exit->ramp == 50 && !o.profiles.at("quality").exit && !o.profiles.at("quality").think_after,
         "a profile's think_after and think exit");
  expect(m::OcastThinkExit{}.min_think == 256, "the default minimum");
  {  // a think exit that names only "enabled": every other key at the format's default
    auto bare = xenithium::test::small_bundle(S, H, L);
    const size_t from = bare.policy.find(R"("think_exit":{)"), to = bare.policy.find('}', from);
    bare.policy.replace(from, to + 1 - from, R"("think_exit":{"enabled":true})");
    const auto d = m::Ocast::parse(bare.bytes(), "t").think_exit;
    expect(d.enabled && d.gate == 0 && d.threshold == 1.35f && d.full == 1.4f && d.min_think == 256 && d.max_think == 0 && d.reserve_output == 4096 &&
               d.ramp == 256 && d.bias_start == 3.f && d.bias_max == 22.f && !d.close_token,
           "a think exit's missing keys take the format's defaults");
  }

  const auto &mu = o.find("router.mu")->data, &rw = o.find("router.w")->data;
  const size_t W = static_cast<size_t>(S) * H;
  auto towards = [&](size_t route) {
    std::vector<uint16_t> h(W);
    for (size_t j = 0; j < W; ++j) {
      const float v = mu[j] + 5 * rw[route * W + j];
      uint32_t b;
      std::memcpy(&b, &v, 4);
      h[j] = static_cast<uint16_t>(b >> 16);
    }
    return h;
  };
  m::SteerTracker t(o, 1, 4);
  uint64_t id = 0;
  auto limit = [&](size_t route, const std::string &effort, const std::string &profile, bool tools) {
    auto r = request();
    r.effort = effort, r.profile = profile, r.tools = tools;
    t.begin(0, ++id, r);
    t.prompt_row(0, towards(route));
    return t.view(0).max_think;
  };
  expect(limit(0, "", "", false) == 8 && limit(0, "Medium", "", false) == 8, "no effort, or medium: the route's budget");
  expect(limit(1, "", "", false) == 0, "a route without one: the bundle's");
  expect(limit(0, "low", "", false) == 20 && limit(0, "minimal", "", false) == 20 && limit(0, "high", "", false) == 0 && limit(0, "xhigh", "", false) == 0 && limit(0, "max", "", false) == 0,
         "an effort the request asks for goes before the route");
  expect(limit(0, "", "", true) == 0 && limit(0, "low", "", true) == 20, "a request with tools never takes the route's");
  expect(limit(0, "high", "fast", false) == 6 && limit(0, "", "FAST", true) == 6 && limit(0, "", "quality", false) == 8, "a named profile's think exit goes first, one without leaves it to the route");
  auto o2 = o;
  o2.tools_profile = "fast";
  m::SteerTracker t2(o2, 1, 4);
  auto r2 = request();
  r2.tools = true;
  t2.begin(0, 1, r2);
  expect(t2.view(0).max_think == 6, "the tools profile's think exit, without its name in the request");

  // the bias itself, token by token: from 8 tokens on the code route, from 6 on the fast profile
  auto first_bias = [&](size_t route, const std::string &profile) {
    limit(route, "", profile, false);
    k::SteerRow row[4];
    for (int i = 1; i <= 25; ++i) {
      const int32_t tok = i;
      t.plan(0, &tok, 1, nullptr, 0, row);
      if (t.bias(0, 0).add > 0) return i;
      t.commit(0, Outs(static_cast<size_t>(k::kSteerMaxGates)).data(), 1, nullptr);
    }
    return 0;
  };
  expect(first_bias(0, "") == 8 && first_bias(0, "fast") == 6, "</think> is raised from the route's or the profile's budget on");
  limit(0, "", "fast", false);
  k::SteerRow row[4];
  const int32_t a[3] = {1, 2, 3};
  t.plan(0, a, 3, nullptr, 0, row);
  const bool f = row[0].phase == 3;
  limit(0, "", "", false);
  t.plan(0, a, 3, nullptr, 0, row);
  expect(f && row[0].phase == 2 && row[1].phase == 2 && row[2].phase == 3, "a profile's think_after ends the first phase, else the bundle's");
  // a preempted request keeps its route's budget
  auto r = request();
  limit(0, "", "", false);
  t.end(0, true);
  t.begin(0, id, r, std::span<const int32_t>(a, 3));
  expect(t.view(0).max_think == 8 && t.view(0).think == 3, "a preempted request keeps its route's budget");
}
}  // namespace

int main() {
  test_file();
  test_route_profile();
  test_loop();
  test_tracker();
  test_loop_gate();
  test_exit_choice();
  std::printf("%s\n", g_failures ? "FAILED" : "all passed");
  return g_failures ? 1 : 0;
}
