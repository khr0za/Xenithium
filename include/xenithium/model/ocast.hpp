// Xenithium · OpenCAST activation-steering bundles (`.ocast` v1 / v2, made for Radiance's RadianceOpenCast plugin):
// the file, its policy, and the host half of running one. Nothing here needs a card.
//
// What a bundle does to a reply (the prompt's own rows are never changed):
//   route    the residual streams of the prompt's last token, after the router layer, pick one of a few routes
//            (code, maths, prose, ...) or none (too close a call, or unlike anything the router was fitted on)
//   experts  the route and the reply's phase (first thinking tokens / thinking / answer) pick an expert: per layer a
//            direction, or a low-rank map, that moves each stream (every mode but the additive one keeps its length)
//   gates    per token, how much the streams look like a behaviour (looping, hedging, ...) sets how hard that gate's
//            own direction pushes; a leaky PID controller smooths it along the reply
//   exit     from some thinking length on, a gate that stays high (or a periodic loop, or a spent token budget) adds a
//            bias to </think>
//
// Format and arithmetic follow RadianceOpenCast (Apache-2.0, github.com/Code000-211/RadianceOpenCast), rules that
// belong to its engine (phases, think exit) follow Radiance (Apache-2.0).
#pragma once

#include <array>
#include <cstdint>
#include <map>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "xenithium/kernels/residual/hc_steer_data.hpp"

namespace xenithium::model {

// The thinking tokens the loop detector keeps: at least its longest period (20) times the repeats that period needs (6).
inline constexpr int kSteerLoopRing = 128;

struct OcastTensor {
  std::vector<int64_t> dims;
  std::vector<float> data;
};

// A key the bundle leaves out takes the format's default, the value the format's own loader starts from.
struct OcastThinkExit {
  bool enabled = false;
  std::optional<int> close_token;  // none: the request's
  int min_think = 256;   // never above max_think in a bundle read from a file
  std::optional<int> gate = 0;  // the gate whose controller triggers it; none: no controller trigger
  float threshold = 1.35f, full = 1.4f;
  int max_think = 0;     // 0 = none
  int reserve_output = 4096;
  int ramp = 256;
  float bias_start = 3.f, bias_max = 22.f;
  // The bias on the close token of a row inside the thinking block; u: the gate's controller output.
  [[nodiscard]] float bias(int64_t think_tokens, int64_t generated, int64_t max_tokens, float u) const;
};

struct OcastProfile {
  bool skip_answer = false, skip_think = false;
  float alpha_scale = 1.f;
  std::optional<int> think_after;      // none: the bundle's
  std::optional<OcastThinkExit> exit;  // for a request that names the profile or brings tools
};

struct OcastGate {
  std::string name;
  int layer = 0;             // evaluated on the streams after this layer
  int first = 0, last = -1;  // the layers it steers
  kernels::SteerGateCfg cfg;
  kernels::SteerMove move;
};

struct Ocast {
  std::string path;
  int streams = 0, hidden = 0;
  float scale = 1.f, gate_scale = 1.f;
  int first = 0, last = -1;  // the experts' layers
  int think_after = 24;      // thinking tokens counted as the first phase
  // routing
  int router_layer = -1, routes = 0, experts = 0, ood_rank = 0;
  float ood_max = 0.f, min_margin = 0.f;
  // The out-of-distribution distance: none = the difference from router.mu scaled to unit length; unit_length = each
  // value times router.ood_inv_std first; as_is = times router.ood_inv_std, not scaled.
  enum class OodWhiten : uint8_t { none, unit_length, as_is };
  OodWhiten ood_whiten = OodWhiten::none;
  std::vector<float> router_bias;
  std::vector<std::string> route_names;
  std::vector<int> route_map;  // [routes][3]: the expert of phase 2 / 3 / 4, -1 = none
  // experts
  int rank = 0;
  std::vector<float> expert_alpha;
  std::vector<kernels::SteerMode> expert_mode;
  std::vector<std::vector<float>> expert_target;  // [experts][layers of the range, or 1]
  // gates
  int protos = 1;
  bool stream_mean = false;
  std::vector<OcastGate> gates;
  // profiles
  std::map<std::string, OcastProfile> profiles;
  std::string default_profile = "quality", tools_profile = "agentic-safe", low_effort_profile = "fast";
  bool skip_answer_on_tools = false;
  OcastThinkExit think_exit;
  std::map<std::string, OcastThinkExit> think_exit_by_effort;
  std::map<std::string, OcastThinkExit> think_exit_by_route;  // by the route's name, lower case
  std::map<std::string, OcastTensor> tensors;

  // Reads and checks a file (size, layout, SHA-256, finite values, every tensor the policy names at its shape).
  // Throws std::runtime_error naming the file and what is wrong.
  static Ocast load(const std::string &path);
  static Ocast parse(std::string_view bytes, const std::string &name);

  [[nodiscard]] int width() const { return streams * hidden; }
  [[nodiscard]] const OcastTensor *find(const std::string &name) const;
  [[nodiscard]] bool expert_layer(int l) const { return routes > 0 && experts > 0 && l >= first && l <= last; }
  [[nodiscard]] bool gate_steers(int g, int l) const;
  [[nodiscard]] bool gates_read(int l) const;   // a gate is evaluated after layer l
  [[nodiscard]] bool steers(int l) const;       // an expert or a gate moves the streams after layer l
  [[nodiscard]] int last_layer() const;         // the last layer anything above happens at
  [[nodiscard]] kernels::SteerMove expert_move(int e, int l) const;
  [[nodiscard]] const OcastThinkExit &exit_for(const std::string &effort) const;
  // The gate the loop detector watches: the bundle's think exit's gate (pid_gate_index), the first one when that names
  // none of the gates. Only with gates.
  [[nodiscard]] int loop_gate() const;
  // The profile a request runs: by name, else by its tools and effort. nullptr: an unknown name.
  [[nodiscard]] const OcastProfile *profile(const std::string &name, bool tools, const std::string &effort) const;

  struct Route {
    std::optional<int> route;  // none: no route is close enough, or the prompt is too far from the router's data
    float margin = 0.f, ood = 0.f;
    float strength = 1.f;  // what the distance from the router's data leaves of the steering, 1 .. 0.25
  };
  // h: the streams of the prompt's last token [streams * hidden].
  [[nodiscard]] Route route(std::span<const float> h) const;
};

// What a request tells the steering (core::SteerParams' model-side twin).
struct SteerRequest {
  bool on = false;
  std::string profile;  // empty = by tools and effort
  bool tools = false;
  std::string effort;
  std::optional<int32_t> think_open, think_close;  // the thinking block's tokens, when the tokenizer has them
  bool in_think = false;  // the prompt ends inside an open thinking block
  int64_t max_tokens = 0;
};

// The steering of every sequence slot across decode steps. Per step: plan() for each segment, in row order; the step
// runs; commit() with what the gates read and the rows kept. A row's state follows its parent row, so drafts that are
// rejected, chains and trees alike, leave nothing behind.
class SteerTracker {
 public:
  SteerTracker(const Ocast &o, int slots, int max_rows);

  // A request takes the slot. `id` lets a preempted request (end(slot, true)) keep its route and controllers, in any
  // slot; `replied`: what it wrote before (its prompt holds it now), which sets its phase.
  void begin(int slot, uint64_t id, const SteerRequest &r, std::span<const int32_t> replied = {});
  void end(int slot, bool keep);
  // The preempted requests it keeps (one cancelled while preempted never comes back): past them, the one parked
  // longest is dropped (it starts over as a new request if it does come back).
  static constexpr size_t kParkedMax = 64;
  [[nodiscard]] bool on(int slot) const { return seqs_[static_cast<size_t>(slot)].req.on; }
  // The last prompt row's streams (bf16 bits): the route is taken from the first one after begin().
  void prompt_row(int slot, std::span<const uint16_t> h);

  // The segment's rows as the kernels take them, at out[0 .. rows); row0: the segment's first row in the step.
  // parent null = a chain.
  void plan(int slot, const int32_t *tokens, int rows, const int *parent, int row0, kernels::SteerRow *out);
  // gate_out: [step rows][kSteerMaxGates]; kept: the rows kept, in order (null = 0 .. n - 1).
  void commit(int slot, const kernels::SteerGateOut *gate_out, int n, const int *kept);

  struct Bias {
    int32_t token = -1;
    float add = 0.f;
  };
  // The bias on the pick of row r of the slot's last planned segment.
  [[nodiscard]] Bias bias(int slot, int r) const;

  struct View {  // for logs and tests
    std::optional<int> route;
    float strength = 1.f;
    int64_t think = 0, out = 0;
    bool thinking = false, looped = false;
    float u = 0.f;  // the think-exit gate's controller
    int min_think = 0, max_think = 0;  // the request's think exit
  };
  [[nodiscard]] View view(int slot) const;

 private:
  enum class Think : uint8_t { lead, inside, done };
  struct Pos {  // the reply up to and including a token
    Think st = Think::lead;
    int64_t body = 0, out = 0;
  };
  static constexpr int kRing = kSteerLoopRing;
  struct Seq {
    uint64_t id = 0;
    uint64_t parked_at = 0;  // when it was parked (park_tick_), for the limit
    SteerRequest req;
    const OcastProfile *prof = nullptr;
    const OcastThinkExit *exit = nullptr;  // exit_cfg(), again once the route is known
    bool routed = false;
    Ocast::Route route;
    Pos pos;
    std::array<float, kernels::kSteerMaxGates> I{}, e{};
    float u = 0.f;
    bool looped = false;
    std::array<float, kRing> ring{};
    int ring_n = 0;
    // the planned segment
    int row0 = 0;
    std::vector<Pos> rows;
  };
  [[nodiscard]] Pos after(const Seq &q, Pos p, int32_t token) const;
  [[nodiscard]] kernels::SteerPhase phase(const Seq &q, const Pos &p) const;
  // The think exit of a request: its profile's when it names the profile or brings tools, else its effort's when it asks
  // for one other than medium, else its route's, else the bundle's. A request with tools never takes its route's: a short
  // turn of an agent ("continue") looks like a question with a short answer.
  [[nodiscard]] const OcastThinkExit &exit_cfg(const Seq &q) const;
  const Ocast &o_;
  int max_rows_;
  std::vector<Seq> seqs_;
  std::unordered_map<uint64_t, Seq> parked_;
  uint64_t park_tick_ = 0;
};

// A periodic run in the last values of a ring (newest at ring[(n - 1) % kSteerLoopRing]): a period of 1 .. 20 tokens
// repeated often enough (20 times for one token, down to 6).
[[nodiscard]] bool steer_loop(std::span<const float, kSteerLoopRing> ring, int n);

}  // namespace xenithium::model
