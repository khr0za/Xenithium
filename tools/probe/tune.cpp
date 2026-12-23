// Changed by khr0za.
// blueshift-probe tune: the launch-shape sweep of one card, run without a checkpoint.
//
// For every core-count-dependent launch choice that a synthetic call can drive (full-entropy weights, the served
// shapes of a named set of models), the candidate launch forms are timed in one interleaved run per shape (rounds of
// every candidate in turn, warmed by wall time, each sample a batch of whole calls held behind a gate kernel until the
// host has enqueued them all, so they run back to back as a recorded step does), and the
// form the engine picks on this card (its own choosing function on the launch profile the engine resolves here, so
// XEN_LAUNCH_PROFILE / XEN_EMU_CARD apply) is set against the fastest: AGREES (within the candidates' ranges over the
// rounds) or DIFFERS by x %. Bit-neutral fields must give the first candidate's output bit for bit (a mismatch is a
// failure: exit 1); bit-changing fields are reported as a gain only, with their largest difference. A candidate is
// selected without a rebuild: through the launch profile installed on the device (the W4 decode body, the HC up-mix
// body, the GDN scan staging as a forced launch form) or the kernel's explicit choice parameter (pf_dense_tiles'
// tiles, gdn_rows_ab's block, the W4 k split).
//
// usage: blueshift-probe tune [--device N] [--budget-s S] [--rounds R] [--shapes 27b,flash-next,qwen4] [--fields LIST]
//   --budget-s  wall-time budget of the whole sweep, seconds (default 600); every shape gets an equal share
//   --rounds    interleaved rounds per shape (default 5): a candidate's range over them is the noise
//   --shapes    the models whose shapes are swept: 27b (the dense 27B at one and two cards), flash-next (Flash-Next at
//               one, two and four cards), qwen4 (Qwen4-35B-A3B's GDN at one and two cards); default 27b,flash-next
//   --fields    w4-body, hc-up-mix, gdn-ab, gdn-scan-stage, gdn-tree8-save, pf-tiles (bit-neutral), w4-ksplit (bit-changing); default all
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/sycl.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "probe.hpp"
#include "warmup.hpp"
#include "xenithium/kernels/gemm/dense.hpp"
#include "xenithium/kernels/gemm/mlp.hpp"
#include "xenithium/kernels/gemm/pf_dense.hpp"
#include "xenithium/kernels/gemm/w4_decode_body.hpp"
#include "xenithium/kernels/gemm/w4a16_gemm.hpp"
#include "xenithium/kernels/linear_attention/gdn_rows.hpp"
#include "xenithium/kernels/linear_attention/gdn_scan.hpp"
#include "xenithium/kernels/linear_attention/gdn_scan_stage.hpp"
#include "xenithium/kernels/linear_attention/gdn_tree8_save.hpp"
#include "xenithium/kernels/pack.hpp"
#include "xenithium/kernels/rows.hpp"
#include "xenithium/kernels/residual/hc.hpp"
#include "xenithium/kernels/residual/hc_up_mix_body.hpp"
#include "xenithium/rt/card.hpp"
#include "xenithium/rt/device.hpp"

namespace {

namespace k = xenithium::kernels;
namespace rt = xenithium::rt;
namespace esimd = sycl::ext::intel::esimd;
using bf16 = sycl::ext::oneapi::bfloat16;
using Clock = std::chrono::steady_clock;

constexpr double kDefaultBudgetS = 600;  // about ten minutes for every field of both models on one card
constexpr int kDefaultRounds = 5;
constexpr size_t kRotateBytes = 96ull << 20;  // > 4x the B70's 24 MiB L2: every call reads its weights from memory
constexpr int kMinCallsPerSample = 4, kMaxCallsPerSample = 400;
// The gate before a sample's calls holds the queue for the host's enqueueing time of the batch (measured on the last
// sample) times this, plus a margin, so the calls run back to back; the first sample assumes a slow enqueue.
constexpr double kGateOverSubmit = 1.5, kGateMarginUs = 200, kFirstSubmitUsPerCall = 50;
constexpr double kHeaderBudgetS = 15;  // the read floor and the two clock reads, before the fields' shares
constexpr size_t kReadBytes = 1ull << 30;  // the read-floor buffer (probe bw's default size)
constexpr int kReadIters = 50;
constexpr uint64_t kClockSpinCycles = 280'000'000;  // 0.1 s of spinning at 2.8 GHz per clock read
constexpr int kClockReps = 3;
constexpr int kClockLoadOps = 64;  // integer ops between two counter reads under full load: keeps every thread busy
constexpr int kXe2ThreadsPerXve256Grf = rt::kXe2ThreadsPerXve / 2;  // Xe2: half the hardware threads at 256 GRF

// ---- options -------------------------------------------------------------------------------------------------------

struct TuneOptions {
  int device = 0;
  double budget_s = kDefaultBudgetS;
  int rounds = kDefaultRounds;
  std::vector<std::string> shapes = {"27b", "flash-next"};
  std::vector<std::string> fields;  // empty = every field
};

std::vector<std::string> split_list(std::string_view s) {
  std::vector<std::string> out;
  std::stringstream ss{std::string(s)};
  for (std::string t; std::getline(ss, t, ',');)
    if (!t.empty()) out.push_back(t);
  return out;
}

TuneOptions parse_options(int argc, char **argv) {
  TuneOptions o;
  for (int i = 0; i < argc; i += 2) {
    const std::string_view a = argv[i];
    if (i + 1 >= argc) throw std::invalid_argument("tune: " + std::string(a) + " needs a value");
    const std::string v = argv[i + 1];
    if (a == "--device") o.device = std::stoi(v);
    else if (a == "--budget-s") o.budget_s = std::stod(v);
    else if (a == "--rounds") o.rounds = std::stoi(v);
    else if (a == "--shapes") o.shapes = split_list(v);
    else if (a == "--fields") o.fields = split_list(v);
    else throw std::invalid_argument("tune: unknown flag " + std::string(a) + " (--device N --budget-s S --rounds R --shapes 27b,flash-next --fields LIST)");
  }
  if (o.rounds < 2) throw std::invalid_argument("tune: --rounds " + std::to_string(o.rounds) + ": at least 2 (the noise is the range over rounds)");
  if (o.budget_s <= kHeaderBudgetS) throw std::invalid_argument("tune: --budget-s " + std::to_string(o.budget_s) + ": more than " + std::to_string(kHeaderBudgetS));
  return o;
}

// ---- device memory -------------------------------------------------------------------------------------------------

// A device allocation freed with its queue's context.
class DeviceBuffer {
 public:
  DeviceBuffer(sycl::queue &q, size_t bytes) : q_(&q), p_(sycl::aligned_alloc_device(4096, std::max<size_t>(bytes, 64), q)), bytes_(bytes) {
    if (!p_) throw std::runtime_error("tune: a device allocation of " + std::to_string(bytes) + " bytes failed");
  }
  DeviceBuffer(DeviceBuffer &&o) noexcept : q_(o.q_), p_(std::exchange(o.p_, nullptr)), bytes_(o.bytes_) {}
  DeviceBuffer(const DeviceBuffer &) = delete;
  DeviceBuffer &operator=(const DeviceBuffer &) = delete;
  DeviceBuffer &operator=(DeviceBuffer &&) = delete;
  ~DeviceBuffer() {
    if (p_) sycl::free(p_, *q_);
  }
  template <typename T>
  T *as() const { return static_cast<T *>(p_); }
  size_t bytes() const { return bytes_; }

 private:
  sycl::queue *q_ = nullptr;
  void *p_ = nullptr;
  size_t bytes_ = 0;
};

// splitmix64: a fast full-entropy stream for the synthetic weights.
class Entropy {
 public:
  explicit Entropy(uint64_t seed) : s_(seed) {}
  uint64_t next() {
    uint64_t z = (s_ += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
  }
  void fill(std::span<uint8_t> out) {
    for (size_t i = 0; i < out.size(); i += 8) {
      const uint64_t v = next();
      std::memcpy(out.data() + i, &v, std::min<size_t>(8, out.size() - i));
    }
  }
  // A finite bf16 in about [-2, 2]: random mantissa and sign, exponent 2^-3 .. 2^0.
  bf16 activation() {
    const uint64_t v = next();
    const float m = 1.f + static_cast<float>(v & 0xFFFF) / 65536.f;
    return bf16(std::ldexp((v >> 16) & 1 ? -m : m, -static_cast<int>((v >> 17) % 4)));
  }

 private:
  uint64_t s_;
};

DeviceBuffer upload_random(sycl::queue &q, Entropy &e, size_t bytes) {
  std::vector<uint8_t> host(bytes);
  e.fill(host);
  DeviceBuffer d(q, bytes);
  q.memcpy(d.as<void>(), host.data(), bytes).wait();
  return d;
}

template <typename T>
DeviceBuffer upload(sycl::queue &q, const std::vector<T> &host) {
  DeviceBuffer d(q, host.size() * sizeof(T));
  q.memcpy(d.as<void>(), host.data(), host.size() * sizeof(T)).wait();
  return d;
}

DeviceBuffer random_activations(sycl::queue &q, Entropy &e, size_t count) {
  std::vector<bf16> host(count);
  for (bf16 &v : host) v = e.activation();
  return upload(q, host);
}

// How many copies of a `bytes` weight set make the calls read past L2.
int rotating_copies(size_t bytes) { return static_cast<int>(std::max<size_t>(1, kRotateBytes / std::max<size_t>(bytes, 1) + 1)); }

std::vector<uint8_t> download(sycl::queue &q, const DeviceBuffer &d, size_t bytes) {
  std::vector<uint8_t> out(bytes);
  q.memcpy(out.data(), d.as<void>(), bytes).wait();
  return out;
}

// ---- timing --------------------------------------------------------------------------------------------------------

// One candidate launch form of a shape.
struct Candidate {
  std::string name;
  std::function<sycl::event(int copy)> call;  // one whole call on weight copy `copy`
  std::optional<rt::LaunchProfile> profile;  // installed on the device while it runs (empty: the engine's)
};

struct Timing {
  std::vector<double> round_us;  // the median call time of each round
  double median_us = 0, lo_us = 0, hi_us = 0;
};

double median_of(std::vector<double> v) {
  std::sort(v.begin(), v.end());
  return v.size() % 2 ? v[v.size() / 2] : 0.5 * (v[v.size() / 2 - 1] + v[v.size() / 2]);
}

uint64_t stamp(const sycl::event &e, bool end) {
  return end ? e.get_profiling_info<sycl::info::event_profiling::command_end>() : e.get_profiling_info<sycl::info::event_profiling::command_start>();
}

// The shared state of a sweep: the queue, the engine's profile, the rounds, and the gate's length (see sample_us).
struct Sweep {
  sycl::queue &q;
  rt::LaunchProfile engine;
  int rounds = kDefaultRounds;
  double *submit_us_per_call = nullptr;  // the host's enqueueing time per call, last measured (sizes the gate)
};

class ProfileScope {
 public:
  ProfileScope(const Sweep &s, const std::optional<rt::LaunchProfile> &p) : s_(s) { rt::install_launch_profile(s_.q.get_device(), p.value_or(s_.engine)); }
  ProfileScope(const ProfileScope &) = delete;
  ProfileScope &operator=(const ProfileScope &) = delete;
  ~ProfileScope() { rt::install_launch_profile(s_.q.get_device(), s_.engine); }

 private:
  const Sweep &s_;
};

// One thread spinning `cycles` GPU timestamp cycles: the queue is held while the host enqueues a batch behind it.
sycl::event gate(sycl::queue &q, uint64_t cycles) {
  return q.parallel_for(sycl::nd_range<1>(1, 1), [=](sycl::nd_item<1>) SYCL_ESIMD_KERNEL {
    const uint64_t t0 = esimd::rdtsc();
    while (esimd::rdtsc() - t0 < cycles) {
    }
  });
}

// One sample: a gate, then `calls` whole calls enqueued behind it; the time from the gate's end to the last call's end
// over the calls. The gate outlasts the host's enqueueing, so the calls run back to back as a recorded step replays
// them (a short kernel is not timed at the host's submission rate) and a call of several launches is timed whole.
double sample_us(const Sweep &s, const Candidate &c, int calls, int &copy, int copies) {
  const ProfileScope scope(s, c.profile);
  const double gate_us = kGateMarginUs + kGateOverSubmit * *s.submit_us_per_call * calls;
  const double cycles_per_us = static_cast<double>(s.engine.timestamp_cycles_per_ms) / 1e3;
  const auto t0 = Clock::now();
  const sycl::event held = gate(s.q, static_cast<uint64_t>(gate_us * cycles_per_us));
  sycl::event last;
  for (int i = 0; i < calls; ++i) last = c.call(copy++ % copies);
  *s.submit_us_per_call = std::chrono::duration<double, std::micro>(Clock::now() - t0).count() / calls;
  last.wait_and_throw();
  return static_cast<double>(stamp(last, true) - stamp(held, true)) / 1e3 / calls;
}

// Every candidate in turn, `rounds` times, after a wall-time warm-up; `budget_us` of samples in all.
std::vector<Timing> time_interleaved(const Sweep &s, const std::vector<Candidate> &cands, int copies, double budget_us) {
  int copy = 0;
  size_t turn = 0;
  xenithium::probe::warm_for([&] { sample_us(s, cands[turn++ % cands.size()], 1, copy, copies); });
  double slowest_us = 0;
  for (const Candidate &c : cands) slowest_us = std::max(slowest_us, sample_us(s, c, kMinCallsPerSample, copy, copies));
  const double per_sample_us = budget_us / (static_cast<double>(s.rounds) * cands.size());
  const int calls = std::clamp(static_cast<int>(per_sample_us / std::max(slowest_us, 1.0)), kMinCallsPerSample, kMaxCallsPerSample);
  std::vector<Timing> t(cands.size());
  for (int r = 0; r < s.rounds; ++r)
    for (size_t j = 0; j < cands.size(); ++j) {  // the order rotates by round: no candidate always follows another
      const size_t i = (j + static_cast<size_t>(r)) % cands.size();
      t[i].round_us.push_back(sample_us(s, cands[i], calls, copy, copies));
    }
  for (Timing &x : t) {
    x.median_us = median_of(x.round_us);
    x.lo_us = *std::min_element(x.round_us.begin(), x.round_us.end());
    x.hi_us = *std::max_element(x.round_us.begin(), x.round_us.end());
  }
  return t;
}

// ---- results -------------------------------------------------------------------------------------------------------

enum class FieldKind { bit_neutral, bit_changing };

struct ShapeResult {
  std::string field, shape;
  FieldKind kind = FieldKind::bit_neutral;
  std::vector<std::string> names;
  std::vector<Timing> timings;
  size_t engine = 0, fastest = 0;
  bool agrees = true;
  double diff_pct = 0;  // engine's pick over the fastest, %
  bool bits_equal = true;  // bit-neutral: every candidate's output equals the first's
  double max_rel_diff = 0;  // bit-changing: the largest |difference| over the first's largest |value|
};

// The engine's pick against the fastest: AGREES when the gap is inside either candidate's range over the rounds.
void judge(ShapeResult &r) {
  r.fastest = 0;
  for (size_t i = 1; i < r.timings.size(); ++i)
    if (r.timings[i].median_us < r.timings[r.fastest].median_us) r.fastest = i;
  const Timing &e = r.timings[r.engine], &f = r.timings[r.fastest];
  const double noise_us = std::max(e.hi_us - e.lo_us, f.hi_us - f.lo_us);
  r.diff_pct = 100.0 * (e.median_us / f.median_us - 1.0);
  r.agrees = r.engine == r.fastest || e.median_us - f.median_us <= noise_us;
}

void print_result(const ShapeResult &r) {
  std::printf("  %-44s", r.shape.c_str());
  for (size_t i = 0; i < r.names.size(); ++i)
    std::printf(" | %s %.2f (%.2f-%.2f)", r.names[i].c_str(), r.timings[i].median_us, r.timings[i].lo_us, r.timings[i].hi_us);
  std::printf(" | engine %s, fastest %s: ", r.names[r.engine].c_str(), r.names[r.fastest].c_str());
  if (r.agrees) std::printf("AGREES");
  else std::printf("DIFFERS by %+.1f %%", r.diff_pct);
  if (r.kind == FieldKind::bit_neutral) std::printf(" | bits %s\n", r.bits_equal ? "equal" : "DIFFER (FAILURE)");
  else std::printf(" | gain only (bit-changing), max |diff| / max |ref| %.3g\n", r.max_rel_diff);
  std::fflush(stdout);
}

// Runs the candidates of one shape: timing, the output check, the verdict. `output` returns the call's output bytes
// after a call on copy 0 (the buffer poisoned first); `engine` is the index of the engine's pick.
ShapeResult run_shape(const Sweep &s, std::string field, std::string shape, FieldKind kind, const std::vector<Candidate> &cands, size_t engine,
                      int copies, double budget_us, const std::function<std::vector<uint8_t>(const Candidate &)> &output) {
  ShapeResult r;
  r.field = std::move(field);
  r.shape = std::move(shape);
  r.kind = kind;
  if (engine >= cands.size()) throw std::logic_error("tune: " + r.shape + ": the engine's pick is not among the candidates");
  for (const Candidate &c : cands) r.names.push_back(c.name);
  r.engine = engine;
  r.timings = time_interleaved(s, cands, copies, budget_us);
  const std::vector<uint8_t> ref = output(cands.front());
  for (size_t i = 1; i < cands.size(); ++i) {
    const std::vector<uint8_t> got = output(cands[i]);
    if (kind == FieldKind::bit_neutral) {
      r.bits_equal = r.bits_equal && got == ref;
      continue;
    }
    const size_t n = ref.size() / sizeof(float);  // bit-changing fields compare fp32 outputs
    double max_ref = 0, max_diff = 0;
    for (size_t j = 0; j < n; ++j) {
      float a = 0, b = 0;
      std::memcpy(&a, ref.data() + 4 * j, 4);
      std::memcpy(&b, got.data() + 4 * j, 4);
      max_ref = std::max(max_ref, static_cast<double>(std::fabs(a)));
      max_diff = std::max(max_diff, static_cast<double>(std::fabs(a - b)));
    }
    r.max_rel_diff = std::max(r.max_rel_diff, max_ref > 0 ? max_diff / max_ref : max_diff);
  }
  judge(r);
  print_result(r);
  return r;
}

// ---- the shapes ----------------------------------------------------------------------------------------------------

// A W4 decode matrix of a model at a card count: the call's n (the [gate | up] call: both halves) and k, and the k-split
// target its arch passes (0 = the launch profile's auto split).
struct W4Matrix {
  std::string name;
  int n = 0, k = 0;
  bool swiglu = false;
  int ksplit_items = 0;
};
struct PfMatrix {
  std::string name;
  int n = 0, k = 0;
  bool i8 = true;
};
struct GdnDims {
  int hidden = 0, v_heads = 0, cards = 1;
  bool swish = false;  // the output gate silu(z) (the 27B) instead of sigmoid(z)
};
struct HcDims {
  int hidden = 0, lowrank = 0;
};

// One model at one card count: the shapes of its launches this tool sweeps.
struct ShapeSet {
  std::string name;
  std::vector<W4Matrix> w4;
  std::optional<GdnDims> gdn;
  std::optional<HcDims> hc;
  std::vector<PfMatrix> pf;
};

// The dense 27B (config.json: hidden 5,120, intermediate 17,408, 24 q heads x 256 (q | gate), 4 kv heads, 48 v / 16 k
// linear heads x 128, vocabulary 248,320): its W4 decode matrices per card (column split n / t, row split k / t), the
// one-card gate | up split target of its arch (16,384 items), the int4 draft-vocabulary head (98,304 + 128 rows).
constexpr int k27bHidden = 5120, k27bInter = 17408, k27bQkv = 14336, k27bAttnOut = 6144, k27bQkvz = 16384, k27bGdnOut = 6144;
constexpr int k27bVHeads = 48, k27bDraftHeadRows = 98304 + 128, k27bGateUpItemsOneCard = 16384;

ShapeSet dense27b(int t) {
  ShapeSet s;
  s.name = "27b-tp" + std::to_string(t);
  s.w4 = {{"attention q|gate|k|v", k27bQkv / t, k27bHidden}, {"attention o", k27bHidden, k27bAttnOut / t}, {"GDN qkvz", k27bQkvz / t, k27bHidden},
          {"GDN out", k27bHidden, k27bGdnOut / t}};
  if (t == 1) {
    s.w4.push_back({"MLP gate|up (decode)", 2 * k27bInter, k27bHidden, true, k27bGateUpItemsOneCard});
    s.w4.push_back({"MLP gate|up (prompt call)", 2 * k27bInter, k27bHidden, true});
  } else {
    s.w4.push_back({"MLP gate|up", 2 * k27bInter / t, k27bHidden, true});
  }
  s.w4.push_back({"MLP down", k27bHidden, k27bInter / t});
  s.w4.push_back({"draft-vocabulary head (int4)", k27bDraftHeadRows / t, k27bHidden});
  s.gdn = GdnDims{.hidden = k27bHidden, .v_heads = k27bVHeads, .cards = t, .swish = true};
  return s;
}

// Flash-Next (config.json: hidden 2,560, 48 v linear heads; 4 hyper-connection streams, mixer rank 320): the GDN a | b
// dots per card count, the HC up-mix (replicated: one shape), and at four cards its W8A16 / bf16 prompt-call matrices
// per card (the shapes its served prompt calls launch).
constexpr int kFlashHidden = 2560, kFlashVHeads = 48, kFlashHcLowrank = 320;

ShapeSet flash_next(int t) {
  ShapeSet s;
  s.name = "flash-next-tp" + std::to_string(t);
  s.gdn = GdnDims{.hidden = kFlashHidden, .v_heads = kFlashVHeads, .cards = t};
  if (t == 4) {
    s.hc = HcDims{.hidden = kFlashHidden, .lowrank = kFlashHcLowrank};
    s.pf = {{"GDN qkvz", 4096, 2560}, {"QSA q|gate|k|v", 5120, 2560}, {"QSA o", 2560, 1536}, {"GDN out", 2560, 1024},
            {"shared down", 2560, 640},  {"HC up", 10240, 320},         {"PLE kv", 6400, 2560}, {"router (bf16)", 512, 2560, false},
            {"indexer qk (bf16)", 640, 2560, false}};
  }
  return s;
}

// Qwen4-35B-A3B (config.json: hidden 2,048, 32 v / 16 k linear heads): the GDN launches at one and two cards.
constexpr int kQwen4Hidden = 2048, kQwen4VHeads = 32;

ShapeSet qwen4(int t) {
  ShapeSet s;
  s.name = "qwen4-tp" + std::to_string(t);
  s.gdn = GdnDims{.hidden = kQwen4Hidden, .v_heads = kQwen4VHeads, .cards = t};
  return s;
}

std::vector<ShapeSet> shape_sets(const std::vector<std::string> &names) {
  std::vector<ShapeSet> out;
  for (const std::string &n : names) {
    if (n == "27b")
      for (int t : {1, 2}) out.push_back(dense27b(t));
    else if (n == "flash-next")
      for (int t : {1, 2, 4}) out.push_back(flash_next(t));
    else if (n == "qwen4")
      for (int t : {1, 2}) out.push_back(qwen4(t));
    else throw std::invalid_argument("tune: --shapes " + n + ": 27b, flash-next or qwen4");
  }
  return out;
}

// ---- field: the W4 decode body (packed forms, H16 / C16) -------------------------------------------------------------

constexpr int kW4Rows[] = {1, 2, 4, 8, 12, 16};

const char *body_name(k::W4DecodeBody b) {
  switch (b) {
    case k::W4DecodeBody::one_tile: return "one_tile";
    case k::W4DecodeBody::packed: return "packed";
    case k::W4DecodeBody::halves16: return "halves16";
  }
  return "?";
}

// The thread slots of a profile that makes w4_decode_body pick `body` for a launch of `threads` one-tile threads (packed:
// one slot short of the threads, inside every pack bound, the 1-8-row second-wave share included).
int slots_for_body(k::W4DecodeBody body, int64_t threads) {
  switch (body) {
    case k::W4DecodeBody::halves16: return static_cast<int>(2 * threads);
    case k::W4DecodeBody::packed: return static_cast<int>(threads - 1);
    case k::W4DecodeBody::one_tile: break;
  }
  return static_cast<int>(threads);
}

// One W4 matrix's synthetic data: rotating copies of the blocks and scales, A, the outputs, the silu table.
struct W4Data {
  std::vector<DeviceBuffer> w, sc;
  DeviceBuffer a, c, h, tab;
};

W4Data make_w4(sycl::queue &q, Entropy &e, const W4Matrix &m) {
  const k::W4Problem p{m.n, m.k};
  const int copies = rotating_copies(p.packed_bytes() + p.scale_count() * 2);
  W4Data d{.w = {},
           .sc = {},
           .a = random_activations(q, e, static_cast<size_t>(k::kStepRows32) * m.k),
           .c = DeviceBuffer(q, static_cast<size_t>(k::kStepRows32) * m.n * sizeof(float)),
           .h = DeviceBuffer(q, static_cast<size_t>(k::kStepRows32) * (m.n / 2) * sizeof(bf16)),
           .tab = DeviceBuffer(q, k::kSiluTabSize * sizeof(float))};
  std::vector<sycl::half> scales(p.scale_count());
  for (int i = 0; i < copies; ++i) {
    d.w.push_back(upload_random(q, e, p.packed_bytes()));  // any nibble is a valid int4 code
    for (sycl::half &v : scales) v = sycl::half(std::ldexp(1.f, -static_cast<int>(e.next() % 8)));
    d.sc.push_back(upload(q, scales));
  }
  k::swiglu_table(q, d.tab.as<float>()).wait();
  return d;
}

sycl::event w4_call(sycl::queue &q, const W4Data &d, const W4Matrix &m, int rows, int ksplit, int copy) {
  const auto *a = d.a.as<bf16>();
  const auto *w = d.w[static_cast<size_t>(copy)].as<uint8_t>();
  const auto *sc = d.sc[static_cast<size_t>(copy)].as<sycl::half>();
  if (m.swiglu) return k::w4a16_gemm_rows_swiglu(q, rows, a, w, sc, d.tab.as<float>(), d.h.as<bf16>(), m.n / 2, m.k, ksplit);
  return k::w4a16_gemm_rows(q, rows, a, w, sc, d.c.as<float>(), m.n, m.k, ksplit);
}

std::vector<uint8_t> w4_output(sycl::queue &q, const W4Data &d, const W4Matrix &m, int rows) {
  const DeviceBuffer &out = m.swiglu ? d.h : d.c;
  const size_t bytes = static_cast<size_t>(rows) * (m.swiglu ? m.n / 2 * sizeof(bf16) : m.n * sizeof(float));
  return download(q, out, bytes);
}

// The k split the engine's arch gives the matrix on this profile.
int engine_ksplit(const rt::LaunchProfile &p, const W4Matrix &m) {
  return k::w4a16_ksplit_for(m.n, m.k, m.ksplit_items > 0 ? m.ksplit_items : p.w4_ksplit_items.value_or(k::kW4MinWorkItems));
}

std::vector<ShapeResult> sweep_w4_body(const Sweep &s, Entropy &e, const ShapeSet &set, const W4Matrix &m, double budget_us) {
  std::vector<ShapeResult> out;
  const int ks = engine_ksplit(s.engine, m);
  const int64_t threads = int64_t{m.n / k::kW4Width} * k::w4_launched_ksplit(ks, m.k);
  std::optional<W4Data> d;
  for (int rows : kW4Rows) {
    const k::W4DecodeCall call{.rows = rows, .n = m.n, .k = m.k, .ksplit = ks, .swiglu = m.swiglu};
    std::vector<Candidate> cands;
    std::vector<k::W4DecodeBody> bodies;
    for (k::W4DecodeBody b : {k::W4DecodeBody::one_tile, k::W4DecodeBody::packed, k::W4DecodeBody::halves16}) {
      rt::LaunchProfile p = s.engine;
      p.thread_slots = slots_for_body(b, threads);
      if (k::w4_decode_body(p, call) != b) continue;  // no such body at this row shape / split
      bodies.push_back(b);
      cands.push_back({.name = body_name(b), .call = {}, .profile = p});
    }
    if (cands.size() < 2) continue;
    if (!d) d.emplace(make_w4(s.q, e, m));
    for (Candidate &c : cands) c.call = [&s, &d, &m, rows, ks](int copy) { return w4_call(s.q, *d, m, rows, ks, copy); };
    const auto engine = std::find(bodies.begin(), bodies.end(), k::w4_decode_body(s.engine, call));
    char shape[160];
    std::snprintf(shape, sizeof shape, "%s %s n=%d k=%d ks=%d rows=%d", set.name.c_str(), m.name.c_str(), m.n, m.k, k::w4_launched_ksplit(ks, m.k), rows);
    out.push_back(run_shape(s, "w4-body", shape, FieldKind::bit_neutral, cands, static_cast<size_t>(engine - bodies.begin()), static_cast<int>(d->w.size()),
                            budget_us, [&](const Candidate &c) {
                              const ProfileScope scope(s, c.profile);
                              s.q.memset((m.swiglu ? d->h : d->c).as<void>(), 0xFF, (m.swiglu ? d->h : d->c).bytes()).wait();
                              c.call(0).wait();
                              return w4_output(s.q, *d, m, rows);
                            }));
  }
  return out;
}

int w4_body_shapes(const Sweep &s, const W4Matrix &m) {
  const int ks = engine_ksplit(s.engine, m);
  const int64_t threads = int64_t{m.n / k::kW4Width} * k::w4_launched_ksplit(ks, m.k);
  int n = 0;
  for (int rows : kW4Rows) {
    int bodies = 0;
    for (k::W4DecodeBody b : {k::W4DecodeBody::one_tile, k::W4DecodeBody::packed, k::W4DecodeBody::halves16}) {
      rt::LaunchProfile p = s.engine;
      p.thread_slots = slots_for_body(b, threads);
      bodies += k::w4_decode_body(p, {.rows = rows, .n = m.n, .k = m.k, .ksplit = ks, .swiglu = m.swiglu}) == b;
    }
    n += bodies >= 2;
  }
  return n;
}

// ---- field: the W4 auto k-split target (bit-changing) ----------------------------------------------------------------

constexpr int kW4KsplitItems[] = {512, 1024, 2048};
constexpr int kW4KsplitRows[] = {1, 8};

std::vector<int> ksplit_candidates(const W4Matrix &m) {
  std::vector<int> out;
  for (int items : kW4KsplitItems) {
    const int ks = k::w4a16_ksplit_for(m.n, m.k, items);
    if (std::find(out.begin(), out.end(), ks) == out.end()) out.push_back(ks);
  }
  return out;
}

std::vector<ShapeResult> sweep_w4_ksplit(const Sweep &s, Entropy &e, const ShapeSet &set, const W4Matrix &m, double budget_us) {
  std::vector<ShapeResult> out;
  const std::vector<int> splits = ksplit_candidates(m);
  if (splits.size() < 2 || m.ksplit_items > 0 || m.swiglu) return out;  // the arch's own split; fp32 outputs only
  const W4Data d = make_w4(s.q, e, m);
  const int engine_ks = engine_ksplit(s.engine, m);
  for (int rows : kW4KsplitRows) {
    std::vector<Candidate> cands;
    for (int ks : splits)
      cands.push_back({.name = "ks" + std::to_string(ks), .call = [&s, &d, &m, rows, ks](int copy) { return w4_call(s.q, d, m, rows, ks, copy); }, .profile = {}});
    const size_t engine = static_cast<size_t>(std::find(splits.begin(), splits.end(), engine_ks) - splits.begin());
    if (engine >= splits.size()) continue;
    char shape[160];
    std::snprintf(shape, sizeof shape, "%s %s n=%d k=%d rows=%d", set.name.c_str(), m.name.c_str(), m.n, m.k, rows);
    out.push_back(run_shape(s, "w4-ksplit", shape, FieldKind::bit_changing, cands, engine, static_cast<int>(d.w.size()), budget_us, [&](const Candidate &c) {
      s.q.memset(d.c.as<void>(), 0xFF, d.c.bytes()).wait();
      c.call(0).wait();
      return w4_output(s.q, d, m, rows);
    }));
  }
  return out;
}

int w4_ksplit_shapes(const W4Matrix &m) {
  return ksplit_candidates(m).size() >= 2 && m.ksplit_items == 0 && !m.swiglu ? static_cast<int>(std::size(kW4KsplitRows)) : 0;
}

// ---- field: the HC up-mix body (packed or one tile a work-group) -----------------------------------------------------

constexpr int kHcRows[] = {1, 4, 8};

const char *hc_body_name(k::HcUpMixBody b) {
  switch (b) {
    case k::HcUpMixBody::one_tile: return "one_tile";
    case k::HcUpMixBody::packed: return "packed";
    case k::HcUpMixBody::shared_a: return "shared_a";
  }
  return "?";
}

std::vector<ShapeResult> sweep_hc(const Sweep &s, Entropy &e, const ShapeSet &set, const HcDims &dims, double budget_us) {
  std::vector<ShapeResult> out;
  const k::HcShape shape{.streams = k::kHcUpMixStreams, .hidden = dims.hidden, .lowrank = dims.lowrank};
  const int n = shape.width(), lora_ld = dims.lowrank;
  const size_t wbytes = static_cast<size_t>(n) * dims.lowrank;  // int8 up matrix
  const int copies = rotating_copies(wbytes);
  std::vector<DeviceBuffer> w;
  for (int i = 0; i < copies; ++i) w.push_back(upload_random(s.q, e, wbytes));
  std::vector<float> scale(static_cast<size_t>(n)), lora(static_cast<size_t>(k::kStepRows32) * lora_ld);
  for (float &v : scale) v = 1e-3f * static_cast<float>(1 + e.next() % 100);
  for (float &v : lora) v = static_cast<float>(e.activation());
  const DeviceBuffer dscale = upload(s.q, scale), dlora = upload(s.q, lora);
  const DeviceBuffer xn = random_activations(s.q, e, static_cast<size_t>(k::kStepRows32) * n);
  const DeviceBuffer y(s.q, static_cast<size_t>(k::kStepRows32) * dims.hidden * sizeof(bf16));
  auto call = [&](int rows, int copy) {
    const k::DenseWeights up{.w = w[static_cast<size_t>(copy)].as<void>(), .scale = dscale.as<float>(), .kind = k::DenseKind::i8, .n = n, .k = dims.lowrank};
    return k::hc_up_mix(s.q, shape, rows, dlora.as<float>(), lora_ld, up, xn.as<bf16>(), y.as<bf16>(), 0);
  };
  const k::HcUpMixCall base{.rows = 1, .hidden = dims.hidden, .ksplit = k::kHcUpMixKSplit};
  const int64_t threads = k::hc_up_mix_threads(base);
  for (int rows : kHcRows) {
    const k::HcUpMixCall c{.rows = rows, .hidden = dims.hidden, .ksplit = k::kHcUpMixKSplit};
    std::vector<Candidate> cands;
    std::vector<k::HcUpMixBody> bodies;
    for (k::HcUpMixBody b : {k::HcUpMixBody::one_tile, k::HcUpMixBody::packed}) {
      rt::LaunchProfile p = s.engine;
      p.thread_slots = static_cast<int>(b == k::HcUpMixBody::packed ? (threads + 1) / 2 : threads);
      if (k::hc_up_mix_body(p, c) != b) continue;
      bodies.push_back(b);
      cands.push_back({.name = hc_body_name(b), .call = [&call, rows](int copy) { return call(rows, copy); }, .profile = p});
    }
    if (cands.size() < 2) continue;
    const auto engine = std::find(bodies.begin(), bodies.end(), k::hc_up_mix_body(s.engine, c));
    char label[160];
    std::snprintf(label, sizeof label, "%s HC up-mix hidden=%d rank=%d ks=%d rows=%d", set.name.c_str(), dims.hidden, dims.lowrank, k::kHcUpMixKSplit, rows);
    out.push_back(run_shape(s, "hc-up-mix", label, FieldKind::bit_neutral, cands, static_cast<size_t>(engine - bodies.begin()), copies, budget_us,
                            [&](const Candidate &cand) {
                              const ProfileScope scope(s, cand.profile);
                              s.q.memset(y.as<void>(), 0xFF, y.bytes()).wait();
                              cand.call(0).wait();
                              return download(s.q, y, static_cast<size_t>(rows) * dims.hidden * sizeof(bf16));
                            }));
  }
  return out;
}

// ---- field: the GDN a | b dots' block (gdn_ab_block: the smallest block that fits one wave) -------------------------

constexpr int kGdnAbRows[] = {64, 96, 128, 160, 192, 256, 384, 512, 640, 768, 1024, 1536};
constexpr int kGdnKHeads = 16, kGdnHeadDim = 128;  // both models' linear attention: 16 k heads, 128 per head

const char *ab_block_name(k::GdnAbBlock b) {
  switch (b) {
    case k::GdnAbBlock::one_dot: return "1x1";
    case k::GdnAbBlock::one_row: return "1x4";
    case k::GdnAbBlock::four_rows: return "4x4";
    case k::GdnAbBlock::big: return "8x8";
  }
  return "?";
}

std::vector<ShapeResult> sweep_gdn_ab(const Sweep &s, Entropy &e, const ShapeSet &set, const GdnDims &dims, double budget_us) {
  std::vector<ShapeResult> out;
  k::GdnShape shape;
  shape.hidden = dims.hidden;
  shape.k_heads = kGdnKHeads;
  shape.v_heads = dims.v_heads;
  shape.k_dim = kGdnHeadDim;
  shape.v_dim = kGdnHeadDim;
  shape.cards = dims.cards;
  shape.card = 0;
  const int vh = shape.vh(), ld = shape.ab_n();
  const int rows_max = *std::max_element(std::begin(kGdnAbRows), std::end(kGdnAbRows));
  const DeviceBuffer wa = random_activations(s.q, e, static_cast<size_t>(vh) * dims.hidden), wb = random_activations(s.q, e, static_cast<size_t>(vh) * dims.hidden);
  const DeviceBuffer x = random_activations(s.q, e, static_cast<size_t>(rows_max) * dims.hidden);
  const DeviceBuffer ab(s.q, static_cast<size_t>(rows_max) * ld * sizeof(float));
  k::GdnWeights w;
  w.a = wa.as<bf16>();
  w.b = wb.as<bf16>();
  for (int rows : kGdnAbRows) {
    std::vector<Candidate> cands;
    std::vector<k::GdnAbBlock> blocks;
    for (k::GdnAbBlock b : {k::GdnAbBlock::one_row, k::GdnAbBlock::four_rows, k::GdnAbBlock::big, k::GdnAbBlock::one_dot}) {
      if (!k::gdn_ab_block_fits(b, vh) || (b == k::GdnAbBlock::one_dot && !blocks.empty())) continue;  // 1x1 only where nothing wider fits
      blocks.push_back(b);
      cands.push_back({.name = ab_block_name(b), .call = [&s, &shape, &w, &x, &ab, rows, ld, b](int) {
                         return k::gdn_rows_ab(s.q, shape, rows, x.as<bf16>(), w, ab.as<float>(), ld, b);
                       }, .profile = {}});
    }
    if (cands.size() < 2) continue;
    const auto engine = std::find(blocks.begin(), blocks.end(), k::gdn_ab_block(s.engine, rows, vh));
    char label[160];
    std::snprintf(label, sizeof label, "%s GDN a|b hidden=%d v_heads=%d rows=%d", set.name.c_str(), dims.hidden, vh, rows);
    out.push_back(run_shape(s, "gdn-ab", label, FieldKind::bit_neutral, cands, static_cast<size_t>(engine - blocks.begin()), 1, budget_us, [&](const Candidate &c) {
      s.q.memset(ab.as<void>(), 0xFF, ab.bytes()).wait();
      c.call(0).wait();
      return download(s.q, ab, static_cast<size_t>(rows) * ld * sizeof(float));
    }));
  }
  return out;
}

int gdn_ab_shapes(const GdnDims &dims) {
  const int vh = dims.v_heads / dims.cards;
  return vh % k::kGdnAbHeads ? 0 : static_cast<int>(std::size(kGdnAbRows));
}

// ---- field: the GDN prompt scan's SLM staging (gdn_scan_stage: 64 KB where it saves a wave) -------------------------

// Prompt calls of a 1,024- and a 4,096-row chunk (the shipped prefill chunks): 16 and 64 chunks of 64 rows.
constexpr int kGdnScanRows[] = {1024, 4096};
// Synthetic gates in the served range: decay in [e^-0.1, 1), beta in (0, 1); q / k rows at about unit norm.
constexpr float kGdnScanMaxNegLogDecay = 0.1f, kGdnScanUnitScale = 0.09f;

const char *scan_stage_name(k::GdnScanStage stage) { return rt::kGdnScanStageFormNames[static_cast<size_t>(stage)].data(); }

// One gdn_scan call's buffers: inputs from the stream, the state and output the call writes, the scratch.
struct GdnScanData {
  DeviceBuffer qn, kn, cv, gate, lgate, accept, S, o, wk, qg, kt, kt_lo, mt, uv, gc;
  k::GdnScanScratch scratch() const {
    return {.wk = wk.as<bf16>(), .qg = qg.as<bf16>(), .kt = kt.as<bf16>(), .mt = mt.as<bf16>(), .kt_lo = kt_lo.as<bf16>(), .uv = uv.as<float>(),
            .gc = gc.as<float>()};
  }
};

std::vector<float> scaled_activations(Entropy &e, size_t count, float scale) {
  std::vector<float> v(count);
  for (float &x : v) x = static_cast<float>(e.activation()) * scale;
  return v;
}

GdnScanData make_gdn_scan(sycl::queue &q, Entropy &e, const k::GdnShape &sh, int rows) {
  const size_t T = static_cast<size_t>(rows), vh = static_cast<size_t>(sh.vh());
  std::vector<float> gate(T * 2 * vh), lgate(T * vh);
  for (size_t t = 0; t < T; ++t)
    for (size_t h = 0; h < vh; ++h) {
      const float u0 = static_cast<float>(e.next() & 0xFFFF) / 65536.f, u1 = static_cast<float>(e.next() & 0xFFFF) / 65536.f;
      lgate[t * vh + h] = -kGdnScanMaxNegLogDecay * u0;
      gate[t * 2 * vh + h] = std::exp(lgate[t * vh + h]);
      gate[t * 2 * vh + vh + h] = 0.05f + 0.9f * u1;
    }
  const k::GdnScanSizes z = k::gdn_scan_sizes(sh, rows);
  const size_t state = vh * static_cast<size_t>(sh.v_dim) * sh.k_dim;
  return {.qn = upload(q, scaled_activations(e, T * sh.key_w(), kGdnScanUnitScale)),
          .kn = upload(q, scaled_activations(e, T * sh.key_w(), kGdnScanUnitScale)),
          .cv = upload(q, scaled_activations(e, T * sh.conv_ch(), 1.f)),
          .gate = upload(q, gate),
          .lgate = upload(q, lgate),
          .accept = upload(q, std::vector<int32_t>{0}),
          .S = DeviceBuffer(q, state * sizeof(float)),
          .o = DeviceBuffer(q, T * sh.val_w() * sizeof(bf16)),
          .wk = DeviceBuffer(q, z.wk * sizeof(bf16)),
          .qg = DeviceBuffer(q, z.wk * sizeof(bf16)),
          .kt = DeviceBuffer(q, z.wk * sizeof(bf16)),
          .kt_lo = DeviceBuffer(q, z.wk * sizeof(bf16)),
          .mt = DeviceBuffer(q, z.mt * sizeof(bf16)),
          .uv = DeviceBuffer(q, z.uv * sizeof(float)),
          .gc = DeviceBuffer(q, z.gc * sizeof(float))};
}

std::vector<ShapeResult> sweep_gdn_scan(const Sweep &s, Entropy &e, const ShapeSet &set, const GdnDims &dims, double budget_us) {
  std::vector<ShapeResult> out;
  k::GdnShape sh;
  sh.hidden = dims.hidden;
  sh.k_heads = kGdnKHeads;
  sh.v_heads = dims.v_heads;
  sh.k_dim = kGdnHeadDim;
  sh.v_dim = kGdnHeadDim;
  sh.cards = dims.cards;
  sh.card = 0;
  const int vh = sh.vh();
  for (int rows : kGdnScanRows) {
    const GdnScanData d = make_gdn_scan(s.q, e, sh, rows);
    auto call = [&s, &sh, &d, rows](int) {
      return k::gdn_scan(s.q, sh, rows, 0, d.accept.as<int32_t>(), d.qn.as<float>(), d.kn.as<float>(), d.cv.as<float>(), d.gate.as<float>(),
                         d.lgate.as<float>(), d.S.as<float>(), d.o.as<bf16>(), d.scratch());
    };
    std::vector<Candidate> cands;
    for (k::GdnScanStage stage : k::kGdnScanStages) {
      rt::LaunchProfile p = s.engine;
      p.forced = rt::parse_launch_forms(std::string("gdn-scan-stage=") + scan_stage_name(stage));
      cands.push_back({.name = scan_stage_name(stage), .call = call, .profile = p});
    }
    const size_t engine = static_cast<size_t>(k::gdn_scan_stage(s.engine, vh));
    char label[160];
    std::snprintf(label, sizeof label, "%s GDN scan v_heads=%d rows=%d", set.name.c_str(), vh, rows);
    out.push_back(run_shape(s, "gdn-scan-stage", label, FieldKind::bit_neutral, cands, engine, 1, budget_us, [&](const Candidate &c) {
      const ProfileScope scope(s, c.profile);
      s.q.memset(d.S.as<void>(), 0, d.S.bytes()).wait();  // every candidate from the same empty state
      s.q.memset(d.o.as<void>(), 0xFF, d.o.bytes()).wait();
      c.call(0).wait();
      std::vector<uint8_t> bytes = download(s.q, d.o, d.o.bytes());
      const std::vector<uint8_t> state = download(s.q, d.S, d.S.bytes());
      bytes.insert(bytes.end(), state.begin(), state.end());
      return bytes;
    }));
  }
  return out;
}

// ---- field: where the 8-row GDN tree core keeps a tree's only saved state (gdn_tree8_save) ---------------------------

// One tree segment a sequence: 8 rows, row 0's branch restored twice (one saved row: aux bit 48), after a 7-row replay.
constexpr int kTree8Rows = k::kGdnMaxRows, kTree8Replay = 7, kTree8MaxSeqs = 4;
constexpr int kTree8Parents[kTree8Rows] = {-1, 0, 1, 2, 0, 4, 0, 6};

const char *tree8_save_name(k::GdnTree8Save f) { return rt::kGdnTree8SaveFormNames[static_cast<size_t>(f)].data(); }

// A decode layer's buffers for 8-row tree steps of up to kTree8MaxSeqs sequences on one card's heads: int8 qkvz / out
// weights (rotating copies; any byte is a valid int8 code), the per-slot state and logs, the segment records, tree_S.
struct GdnTree8Data {
  k::GdnShape sh;
  std::vector<DeviceBuffer> qkvz, out_w;
  DeviceBuffer qkvz_sc, out_sc, a, b, conv, a_log, dt_bias, norm;
  DeviceBuffer S, win0, win1, y0, y1, ab0, ab1, seg, tree_S, accept, x, core, partial, ystep, out;
  k::GdnWeights weights(int copy) const {
    k::GdnWeights w;
    w.qkvz = k::DenseWeights{.w = qkvz[static_cast<size_t>(copy)].as<void>(), .scale = qkvz_sc.as<float>(), .kind = k::DenseKind::i8, .n = sh.qkvz_n(), .k = sh.hidden};
    w.out = k::DenseWeights{.w = out_w[static_cast<size_t>(copy)].as<void>(), .scale = out_sc.as<float>(), .kind = k::DenseKind::i8, .n = sh.hidden, .k = sh.val_w()};
    w.a = a.as<bf16>(), w.b = b.as<bf16>(), w.conv = conv.as<bf16>(), w.a_log = a_log.as<bf16>(), w.dt_bias = dt_bias.as<bf16>(), w.norm = norm.as<bf16>();
    return w;
  }
  k::GdnState state() const {
    k::GdnState st;
    st.S = S.as<float>();
    st.win[0] = win0.as<bf16>(), st.win[1] = win1.as<bf16>();
    st.y[0] = y0.as<float>(), st.y[1] = y1.as<float>();
    st.ab[0] = ab0.as<float>(), st.ab[1] = ab1.as<float>();
    st.accept = accept.as<int32_t>();
    st.log_rows = kTree8Rows;
    st.seg = seg.as<int32_t>();
    st.seg_rows = kTree8Rows;
    st.slot_S = k::gdn_S_elems(sh), st.slot_win = k::gdn_win_elems(sh);
    st.slot_y = static_cast<size_t>(kTree8Rows) * sh.qkvz_n(), st.slot_ab = static_cast<size_t>(kTree8Rows) * sh.ab_n();
    st.accept_max = kTree8Replay;
    st.tree = true;
    st.tree_S = tree_S.as<float>();
    return st;
  }
};

// Small positive scales for the int8 rows: outputs stay finite through the layer's sums.
std::vector<float> small_scales(Entropy &e, int n) {
  std::vector<float> v(static_cast<size_t>(n));
  for (float &x : v) x = 1e-3f * static_cast<float>(1 + e.next() % 16);
  return v;
}

GdnTree8Data make_gdn_tree8(sycl::queue &q, Entropy &e, const k::GdnShape &sh) {
  const int vh = sh.vh(), H = sh.hidden, rows = kTree8Rows * kTree8MaxSeqs;
  const size_t qkvz_bytes = k::dense_packed_elems(sh.qkvz_n(), H), out_bytes = k::dense_packed_elems(H, sh.val_w());
  const int copies = rotating_copies(qkvz_bytes + out_bytes);
  const size_t slots = kTree8MaxSeqs;
  auto zeros = [&q](size_t bytes) {
    DeviceBuffer d(q, bytes);
    q.memset(d.as<void>(), 0, bytes).wait();
    return d;
  };
  GdnTree8Data d{.sh = sh,
                 .qkvz = {},
                 .out_w = {},
                 .qkvz_sc = upload(q, small_scales(e, sh.qkvz_n())),
                 .out_sc = upload(q, small_scales(e, H)),
                 .a = random_activations(q, e, static_cast<size_t>(vh) * H),
                 .b = random_activations(q, e, static_cast<size_t>(vh) * H),
                 .conv = random_activations(q, e, static_cast<size_t>(sh.conv_ch()) * k::kGdnTaps),
                 .a_log = random_activations(q, e, static_cast<size_t>(vh)),
                 .dt_bias = random_activations(q, e, static_cast<size_t>(vh)),
                 .norm = random_activations(q, e, static_cast<size_t>(sh.v_dim)),
                 .S = zeros(slots * k::gdn_S_elems(sh) * sizeof(float)),
                 .win0 = zeros(slots * k::gdn_win_elems(sh) * sizeof(bf16)),
                 .win1 = zeros(slots * k::gdn_win_elems(sh) * sizeof(bf16)),
                 .y0 = zeros(slots * kTree8Rows * sh.qkvz_n() * sizeof(float)),
                 .y1 = zeros(slots * kTree8Rows * sh.qkvz_n() * sizeof(float)),
                 .ab0 = zeros(slots * kTree8Rows * sh.ab_n() * sizeof(float)),
                 .ab1 = zeros(slots * kTree8Rows * sh.ab_n() * sizeof(float)),
                 .seg = zeros(static_cast<size_t>(k::kMaxSegs) * k::kSegRec * sizeof(int32_t)),
                 .tree_S = zeros(k::gdn_tree_S_elems(sh, rows) * sizeof(float)),
                 .accept = zeros(sizeof(int32_t)),
                 .x = random_activations(q, e, static_cast<size_t>(k::kStepRows32) * H),
                 .core = zeros(static_cast<size_t>(k::kStepRows32) * sh.val_w() * sizeof(bf16)),
                 .partial = zeros(static_cast<size_t>(k::kStepRows32) * H * sizeof(float)),
                 .ystep = zeros(static_cast<size_t>(rows) * sh.qkvz_n() * sizeof(float)),
                 .out = zeros(static_cast<size_t>(k::kStepRows32) * H * sizeof(bf16))};
  for (int i = 0; i < copies; ++i) {
    d.qkvz.push_back(upload_random(q, e, qkvz_bytes));
    d.out_w.push_back(upload_random(q, e, out_bytes));
  }
  return d;
}

// The records of `seqs` sequences' 8-row trees (slot i, the 7-row replay, parity 0), written to the device.
void write_tree8_records(sycl::queue &q, const GdnTree8Data &d, int seqs) {
  uint64_t tw = k::kTreeFlag;
  for (int j = 1; j < kTree8Rows; ++j) tw |= static_cast<uint64_t>(kTree8Parents[j]) << (4 * j);
  const uint64_t aux = k::tree_aux_word(kTree8Parents, kTree8Rows);
  std::vector<int32_t> rec(static_cast<size_t>(k::kMaxSegs) * k::kSegRec, 0);
  for (int sg = 0; sg < seqs; ++sg) {
    int32_t *r = rec.data() + static_cast<size_t>(sg) * k::kSegRec;
    r[k::kSegAccept] = kTree8Replay;
    r[k::kSegSlot] = sg;
    k::rec_word_set(r, k::kSegTree, k::kSegTreeHi, tw);
    k::rec_word_set(r, k::kSegTreeAux, k::kSegTreeAux2, aux);
  }
  q.memcpy(d.seg.as<void>(), rec.data(), rec.size() * sizeof(int32_t)).wait();
}

std::vector<ShapeResult> sweep_gdn_tree8(const Sweep &s, Entropy &e, const ShapeSet &set, const GdnDims &dims, double budget_us) {
  std::vector<ShapeResult> out;
  k::GdnShape sh;  // one card's heads as a one-card layer: the core and the out slice are the TP card's, with no wire
  sh.hidden = dims.hidden;
  sh.k_heads = kGdnKHeads / dims.cards;
  sh.v_heads = dims.v_heads / dims.cards;
  sh.k_dim = kGdnHeadDim;
  sh.v_dim = kGdnHeadDim;
  sh.swish = dims.swish;
  const GdnTree8Data d = make_gdn_tree8(s.q, e, sh);
  const int copies = static_cast<int>(d.qkvz.size());
  for (int seqs = 1; seqs <= kTree8MaxSeqs; ++seqs) {
    write_tree8_records(s.q, d, seqs);
    const k::GdnState st = d.state();
    k::GdnScratch sc{.core = d.core.as<bf16>(), .partial = d.partial.as<float>(), .y = d.ystep.as<float>()};
    auto call = [&s, &d, st, sc, seqs](int copy) {
      return k::gdn_decode(s.q, d.sh, kTree8Rows * seqs, d.x.as<bf16>(), d.weights(copy), st, 0, sc, nullptr, 0, d.out.as<bf16>()).reduce;
    };
    std::vector<Candidate> cands;
    for (k::GdnTree8Save f : k::kGdnTree8SaveForms) {
      rt::LaunchProfile p = s.engine;
      p.forced = rt::parse_launch_forms(std::string("gdn-tree8-save=") + tree8_save_name(f));
      cands.push_back({.name = tree8_save_name(f), .call = call, .profile = p});
    }
    const size_t engine = static_cast<size_t>(k::gdn_tree8_save(s.engine, k::GdnTree8Call{.v_heads = sh.vh(), .segments = seqs}));
    char label[160];
    std::snprintf(label, sizeof label, "%s GDN 8-row trees v_heads=%d sequences=%d", set.name.c_str(), sh.vh(), seqs);
    out.push_back(run_shape(s, "gdn-tree8-save", label, FieldKind::bit_neutral, cands, engine, copies, budget_us, [&](const Candidate &c) {
      const ProfileScope scope(s, c.profile);
      for (const DeviceBuffer *b : {&d.S, &d.win0, &d.win1, &d.y0, &d.y1, &d.ab0, &d.ab1, &d.tree_S})  // the same empty state
        s.q.memset(b->as<void>(), 0, b->bytes()).wait();
      s.q.memset(d.core.as<void>(), 0xFF, d.core.bytes()).wait();
      c.call(0).wait();
      std::vector<uint8_t> bytes = download(s.q, d.core, static_cast<size_t>(kTree8Rows) * seqs * sh.val_w() * sizeof(bf16));
      const std::vector<uint8_t> state = download(s.q, d.S, static_cast<size_t>(seqs) * k::gdn_S_elems(sh) * sizeof(float));
      bytes.insert(bytes.end(), state.begin(), state.end());
      return bytes;
    }));
  }
  return out;
}

// ---- field: the prompt-call dense GEMM's tiles per work-group (kPfMinWgs, kPfDirectItems) ----------------------------

constexpr int kPfRows[] = {1, 8, 16, 32, 64, 128, 256};
constexpr int kPfDirectMaxRows = 32;  // the direct kernel takes calls of up to 32 rows
constexpr int kPfDirect = -1;  // pf_dense_tiles' nt for the direct kernel

std::string pf_body_name(int nt) { return nt < 0 ? "direct" : "slm" + std::to_string(nt); }

std::vector<ShapeResult> sweep_pf(const Sweep &s, Entropy &e, const ShapeSet &set, const PfMatrix &m, double budget_us) {
  std::vector<ShapeResult> out;
  const size_t wbytes = static_cast<size_t>(m.n) * m.k * (m.i8 ? 1 : 2);
  const int copies = rotating_copies(wbytes);
  std::vector<DeviceBuffer> w;
  for (int i = 0; i < copies; ++i) {
    std::vector<uint8_t> host(wbytes);
    e.fill(host);
    if (!m.i8)
      for (size_t j = 1; j < wbytes; j += 2) host[j] &= 0xBF;  // a finite bf16: the exponent's top bit clear
    w.push_back(upload(s.q, host));
  }
  std::vector<float> scale(static_cast<size_t>(m.n));
  for (float &v : scale) v = 1e-3f * static_cast<float>(1 + e.next() % 100);
  const DeviceBuffer dscale = upload(s.q, scale);
  const int rows_max = *std::max_element(std::begin(kPfRows), std::end(kPfRows));
  const DeviceBuffer x = random_activations(s.q, e, static_cast<size_t>(rows_max) * m.k);
  const DeviceBuffer y(s.q, static_cast<size_t>(rows_max) * m.n * sizeof(bf16));
  auto weights = [&](int copy) {
    return k::DenseWeights{.w = w[static_cast<size_t>(copy)].as<void>(), .scale = m.i8 ? dscale.as<float>() : nullptr,
                           .kind = m.i8 ? k::DenseKind::i8 : k::DenseKind::bf16, .n = m.n, .k = m.k};
  };
  for (int rows : kPfRows) {
    std::vector<Candidate> cands;
    std::vector<int> nts;
    for (int nt : {kPfDirect, 4, 2, 1}) {
      if (nt == kPfDirect && rows > kPfDirectMaxRows) continue;
      nts.push_back(nt);
      cands.push_back({.name = pf_body_name(nt), .call = [&s, &x, &y, &weights, &m, rows, nt](int copy) {
                         return k::pf_dense_tiles(s.q, rows, weights(copy), x.as<bf16>(), m.k, k::PfOut{.b16 = y.as<bf16>()}, nt);
                       }, .profile = {}});
    }
    const int chosen = k::pf_dense_chosen_tiles(rows, weights(0));
    const auto engine = std::find(nts.begin(), nts.end(), chosen < 0 ? kPfDirect : chosen);
    char label[160];
    std::snprintf(label, sizeof label, "%s %s n=%d k=%d rows=%d", set.name.c_str(), m.name.c_str(), m.n, m.k, rows);
    out.push_back(run_shape(s, "pf-tiles", label, FieldKind::bit_neutral, cands, static_cast<size_t>(engine - nts.begin()), copies, budget_us, [&](const Candidate &c) {
      s.q.memset(y.as<void>(), 0xFF, y.bytes()).wait();
      c.call(0).wait();
      return download(s.q, y, static_cast<size_t>(rows) * m.n * sizeof(bf16));
    }));
  }
  return out;
}

// ---- the card: identity, read floor, timestamp clock ---------------------------------------------------------------

// Every one of `threads` one-item work-groups spins `cycles` GPU timestamp cycles with `ops` integer ops between two
// counter reads; the counter's rate over the launch's event time is the clock it ticks at under that load.
double timestamp_mhz(sycl::queue &q, int threads, int ops) {
  constexpr int kLanes = 16;
  const DeviceBuffer sink(q, static_cast<size_t>(threads) * kLanes * sizeof(uint32_t));
  uint32_t *out = sink.as<uint32_t>();
  const uint64_t cycles = kClockSpinCycles;
  std::vector<double> mhz;
  for (int r = 0; r < kClockReps; ++r) {
    sycl::event ev = q.parallel_for(sycl::nd_range<1>(static_cast<size_t>(threads), 1), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
      const uint32_t t = static_cast<uint32_t>(it.get_global_id(0));
      const uint64_t t0 = esimd::rdtsc();
      uint64_t now = t0;
      esimd::simd<uint32_t, kLanes> v(t, 1);
      while (now - t0 < cycles) {
        for (int i = 0; i < ops; ++i) v = (v * 1664525u + 1013904223u) ^ (v >> 13);
        now = esimd::rdtsc();
      }
      esimd::block_store<uint32_t, kLanes>(out + kLanes * t, v);
    });
    ev.wait_and_throw();
    mhz.push_back(static_cast<double>(cycles) / (static_cast<double>(stamp(ev, true) - stamp(ev, false)) / 1e3));
  }
  return median_of(mhz);
}

struct CardFacts {
  double read_gbs_best = 0, read_gbs_median = 0;
  double clock_idle_mhz = 0, clock_load_mhz = 0;
};

CardFacts print_card(xenithium::Device &dev, const rt::LaunchProfile &p) {
  const auto &info = dev.info();
  std::printf("card: %s at %s, pci id 0x%04x: %s\n", info.name.c_str(), info.pci_bdf().c_str(), info.device_id, rt::card_view(info).describe().c_str());
  std::printf("launch profile (the engine's on this card): %.*s, %d Xe cores, %d thread slots at 128 GRF (%d threads per XVE), %d at 256 GRF (%d per XVE)\n",
              static_cast<int>(p.key.size()), p.key.data(), p.xe_cores, p.thread_slots, p.thread_slots / (p.xe_cores * rt::kXvePerCore),
              p.xe_cores * rt::kXvePerCore * kXe2ThreadsPerXve256Grf, kXe2ThreadsPerXve256Grf);
  CardFacts f;
  std::vector<double> ms = plain_read_ms(dev, kReadBytes, kReadIters);
  std::sort(ms.begin(), ms.end());
  f.read_gbs_best = static_cast<double>(kReadBytes) / (ms.front() * 1e6);
  f.read_gbs_median = static_cast<double>(kReadBytes) / (median_of(ms) * 1e6);
  std::printf("read floor: %.1f GB/s best, %.1f median (plain read of 1 GiB, full entropy; the card table says %.0f)\n", f.read_gbs_best, f.read_gbs_median,
              p.read_floor_gbs);
  f.clock_idle_mhz = timestamp_mhz(dev.compute(), 1, 0);
  f.clock_load_mhz = timestamp_mhz(dev.compute(), p.thread_slots, kClockLoadOps);
  std::printf("GPU timestamp clock: %.1f MHz with one thread spinning, %.1f MHz with %d threads busy (profile: %lld MHz)\n", f.clock_idle_mhz,
              f.clock_load_mhz, p.thread_slots, static_cast<long long>(p.timestamp_cycles_per_ms / rt::kCyclesPerMsPerMhz));
  std::fflush(stdout);
  return f;
}

// ---- the sweep -----------------------------------------------------------------------------------------------------

bool wanted(const TuneOptions &o, std::string_view field) {
  return o.fields.empty() || std::find(o.fields.begin(), o.fields.end(), field) != o.fields.end();
}

// One unit of the sweep: a field on one shape set's matrix (or dims), `shapes` timed shapes of it.
struct Job {
  std::string field;
  int shapes = 0;
  std::function<std::vector<ShapeResult>(double budget_per_shape_us)> run;
};

std::vector<Job> plan_jobs(const TuneOptions &o, const Sweep &s, Entropy &e, const std::vector<ShapeSet> &sets) {
  std::vector<Job> jobs;
  for (const ShapeSet &set : sets) {
    if (wanted(o, "w4-body"))
      for (const W4Matrix &m : set.w4)
        jobs.push_back({"w4-body", w4_body_shapes(s, m), [&s, &e, &set, &m](double us) { return sweep_w4_body(s, e, set, m, us); }});
    if (wanted(o, "hc-up-mix") && set.hc)
      jobs.push_back({"hc-up-mix", static_cast<int>(std::size(kHcRows)), [&s, &e, &set](double us) { return sweep_hc(s, e, set, *set.hc, us); }});
    if (wanted(o, "gdn-ab") && set.gdn)
      jobs.push_back({"gdn-ab", gdn_ab_shapes(*set.gdn), [&s, &e, &set](double us) { return sweep_gdn_ab(s, e, set, *set.gdn, us); }});
    if (wanted(o, "gdn-scan-stage") && set.gdn)
      jobs.push_back({"gdn-scan-stage", static_cast<int>(std::size(kGdnScanRows)), [&s, &e, &set](double us) { return sweep_gdn_scan(s, e, set, *set.gdn, us); }});
    if (wanted(o, "gdn-tree8-save") && set.gdn)
      jobs.push_back({"gdn-tree8-save", kTree8MaxSeqs, [&s, &e, &set](double us) { return sweep_gdn_tree8(s, e, set, *set.gdn, us); }});
    if (wanted(o, "pf-tiles"))
      for (const PfMatrix &m : set.pf)
        jobs.push_back({"pf-tiles", static_cast<int>(std::size(kPfRows)), [&s, &e, &set, &m](double us) { return sweep_pf(s, e, set, m, us); }});
  }
  if (wanted(o, "w4-ksplit"))
    for (const ShapeSet &set : sets)
      for (const W4Matrix &m : set.w4)
        jobs.push_back({"w4-ksplit", w4_ksplit_shapes(m), [&s, &e, &set, &m](double us) { return sweep_w4_ksplit(s, e, set, m, us); }});
  std::erase_if(jobs, [](const Job &j) { return j.shapes == 0; });
  return jobs;
}

const char *field_title(std::string_view f) {
  if (f == "w4-body") return "the W4 decode GEMM's body per row shape: one tile a thread, two (packed), or two 8-row halves (bit-neutral; rule kernels::w4_decode_body)";
  if (f == "hc-up-mix") return "the HC up-mix: one column tile a work-group or two (bit-neutral; rule kernels::hc_up_mix_body)";
  if (f == "gdn-ab") return "the GDN a|b dots' rows x heads per sub-group (bit-neutral; rule kernels::gdn_ab_block: the smallest block that fits one wave of the thread slots)";
  if (f == "gdn-scan-stage")
    return "the GDN prompt scan's shared-memory staging, 80 or 64 KB a work-group (bit-neutral; rule kernels::gdn_scan_stage: 64 KB where it saves a wave)";
  if (f == "gdn-tree8-save")
    return "a GDN decode layer of 8-row tree steps: the tree's only saved state in shared memory or in tree_S (bit-neutral; rule kernels::gdn_tree8_save: "
           "tree_S where it saves a wave)";
  if (f == "pf-tiles") return "the prompt-call dense GEMM's body: direct or SLM with 4 / 2 / 1 tiles a work-group (bit-neutral; rule pf_dense: kPfMinWgs, kPfDirectItems)";
  if (f == "w4-ksplit") return "the W4 decode GEMM's auto k split target, 512 / 1,024 / 2,048 items (BIT-CHANGING: a gain only, never applied)";
  return "?";
}

void print_report(const rt::LaunchProfile &p, const CardFacts &f, const std::vector<ShapeResult> &all) {
  std::printf("\n== machine-readable (one line per field and shape)\n");
  std::printf("tune-card profile=%.*s cores=%d slots=%d read_gbs=%.1f clock_idle_mhz=%.1f clock_load_mhz=%.1f\n", static_cast<int>(p.key.size()), p.key.data(),
              p.xe_cores, p.thread_slots, f.read_gbs_best, f.clock_idle_mhz, f.clock_load_mhz);
  for (const ShapeResult &r : all) {
    std::printf("tune-row field=%s shape=\"%s\" engine=%s fastest=%s verdict=%s diff_pct=%.1f engine_us=%.2f fastest_us=%.2f %s\n", r.field.c_str(),
                r.shape.c_str(), r.names[r.engine].c_str(), r.names[r.fastest].c_str(), r.agrees ? "AGREES" : "DIFFERS", r.diff_pct,
                r.timings[r.engine].median_us, r.timings[r.fastest].median_us,
                r.kind == FieldKind::bit_neutral ? (r.bits_equal ? "bits=equal" : "bits=DIFFER") : "bit-changing");
  }
}

}  // namespace

int cmd_tune(int argc, char **argv) {
  const TuneOptions o = parse_options(argc, argv);
  const auto t0 = Clock::now();
  const auto loader = xenithium::l0::Loader::open();
  auto dev = xenithium::Device::open(loader, static_cast<size_t>(o.device));
  const rt::LaunchProfile engine = rt::resolve_fabric(std::span(&dev.info(), 1)).per_card.front();
  rt::install_launch_profile(dev.sycl_device(), engine);
  const CardFacts facts = print_card(dev, engine);
  double submit_us_per_call = kFirstSubmitUsPerCall;
  const Sweep s{.q = dev.compute(), .engine = engine, .rounds = o.rounds, .submit_us_per_call = &submit_us_per_call};
  Entropy e(20261205);
  const std::vector<ShapeSet> sets = shape_sets(o.shapes);
  const std::vector<Job> jobs = plan_jobs(o, s, e, sets);
  int shapes_left = 0;
  for (const Job &j : jobs) shapes_left += j.shapes;
  std::printf("sweep: %zu jobs, %d shapes, %d interleaved rounds each, budget %.0f s\n", jobs.size(), shapes_left, o.rounds, o.budget_s);
  std::vector<ShapeResult> all;
  std::string field;
  for (const Job &j : jobs) {
    if (j.field != field) std::printf("\n== %s: %s\n", (field = j.field).c_str(), field_title(field));
    const double left_us = (o.budget_s - std::chrono::duration<double>(Clock::now() - t0).count()) * 1e6;
    const double per_shape_us = std::max(0.0, left_us) / std::max(shapes_left, 1);
    for (ShapeResult &r : j.run(per_shape_us)) all.push_back(std::move(r));
    shapes_left -= j.shapes;
  }
  print_report(engine, facts, all);
  const auto failures = std::count_if(all.begin(), all.end(), [](const ShapeResult &r) { return r.kind == FieldKind::bit_neutral && !r.bits_equal; });
  const auto differs = std::count_if(all.begin(), all.end(), [](const ShapeResult &r) { return !r.agrees; });
  std::printf("\ntune: %zu shapes, %ld DIFFER, %ld bit-neutral FAILURES, %.0f s\n", all.size(), static_cast<long>(differs), static_cast<long>(failures),
              std::chrono::duration<double>(Clock::now() - t0).count());
  return failures ? 1 : 0;
}
