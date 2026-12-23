// blueshift-probe deepseek41: the DeepSeek-V4.1-Flash device model on two cards (TP2) or four (--tp 4). Loads the model, runs a prompt in
// steps of up to 32 rows, then greedy decode steps of one row, and prints the step times, the drive reads, the memory,
// the hit rate, the exchange's work, the wire errors and the MoE CPU pool's work.
// blueshift-probe deepseek41 --model DIR [--tokens FILE | --prompt-len N | --text FILE [--chat 1 [--think 1]]] [--gen N] [--dump DIR]
//                       [--hot-gib G] [--rank FILE] [--save-rank FILE] [--save-rank-decode FILE] [--profile-prompt 1] [--feed N] [--reserve-gib G] [--context N]
//                       [--cpu-threads N] [--step-cap N] [--moe-bench DIR|synthetic [--moe-steps N] [--moe-warm N]]
//                       [--exchange N [--exchange-cache-gib G]] [--host-attn 0|1] [--layers N] [--min-mem-gib G] [--warm-gib G]
//                       [--out-ids FILE]
// --tokens FILE: whitespace-separated token ids (the prompt). --text FILE: the prompt = the file's text, tokenized with
// DIR/tokenizer.json (no BOS). --chat 1: the file's text is one user message, rendered by the pack's chat template
// (thinking off; --think 1: on), as the server renders it. --prompt-len N: with --tokens or --text, keep the first N ids;
// alone, N synthetic ids (default 16).
// --profile-prompt 1: after the prompt, run it once more on a fresh sequence with the prompt-time split
// (Model::set_part_profile: eager steps, a barrier on card 0 after each part) and print the device time of each part.
// --profile-decode N: after the decode steps (and after their prints, so the speed and the ids do not change), run N more
// 1-row steps with the part profiler on (as --profile-prompt) and print the decode split per step. N is cut to the room
// left in the context (raise --context by N for all N).
// --save-rank FILE: count the routing of every step (prompt and decode) and write it as XRC1 route counts.
// --save-rank-decode FILE: the same for the decode steps only (no prompt picks): the decode routing alone. The prompt
// group pass stays on with it alone.
// --feed N: the last N ids of --tokens are not prompt: the first N decode steps take them in place of the picks
// (golden run: 32 ids, --feed 8 --gen 8 = the same 24-row step and 8 one-row steps as llama.cpp).
// With --feed N the probe compares each fed id with its own prediction for that position (an end-to-end check): the
// count of fed steps where its top-1 is the fed id, the first step that differs, and for each difference its top 5 and
// whether the fed id is in them. --out-ids FILE: the generated ids (whitespace-separated, the decode inputs then the
// last pick); with --feed also FILE.top5, one line per fed step: step, fed id, top-5 ids.
// --ppl N: perplexity of the first N ids of --tokens, scored as llama-perplexity scores one chunk of n_ctx = N: the logits
// at position i predict id i+1 for i in [N/2, N-1), NLL from the fp32 log-softmax of the full vocabulary, PPL = exp(mean
// NLL). The run is the --feed path: the prompt is ids 0..N/2, then ids N/2+1..N-2 are fed one row per step (it sets --feed
// and --gen). With --out-ids also FILE.nll, one line per scored position: position, id, NLL.
// --dump DIR: fp32 dumps of each layer for every step with llama.cpp's tensor names (no profiling step).
// --hot-gib G: VRAM for hot experts on each card (default: what is free after the rest, less the reserve).
// --reserve-gib G: VRAM kept free on each card (default 3.5, room for a display or other programs on the cards).
// --rank FILE: XRC1 route counts, the hot set's order.
// --step-cap N: rows per step at most (1..32, default 32).
// --exchange N: the live expert exchange (arch/common/exchange.hpp) with a limit of N exchanges per step, 1..8. Default: 2
// (the tested setup); --exchange 0 turns it off. --exchange-cache-gib G: page cache kept for experts in VRAM (default 4;
// 0 = no limit).
// --host-attn 1: attention through the host reference csa_ref (slow; a whole-model check of the device attention).
// --layers N: run only the first N layers, then the head (0 = all; for a pack that holds only some layers).
// --min-mem-gib G: refuse to load below G GiB of MemAvailable (default 60: the cold experts are read through the page
// cache; 0 = no check).
// XEN_MOE_CPU_TIMEOUT_MS (env, as the server's --moe-cpu-timeout-ms): the card's wait bound for the CPU pool per MoE
// layer (default 100 here). A cold page cache reads the experts from the drive: raise it for the first runs.
// --warm-gib G: cold experts read into the page cache after the load, on a background thread (default 61; 0 = off).
// --prompt-wait-warm 1: wait for that read to end before the first prompt step (default 0; the moe-bench always waits).
// --moe-bench DIR|synthetic: the MoE bench in place of the prompt and decode. Each step takes one row and runs only
// the MoE stage of the 40 layers, each on its golden input (DIR/ffn_norm-L.f32, L = 0..39). --moe-steps N measured steps
// (default: the golden rows) after --moe-warm N steps (default 2; with the exchange 256, so that it reaches its steady
// state). "synthetic" = N(0,1) rows (no real routing). Before the steps it waits (240 s at most) until the background warm
// read after the load has ended. Prints the device time of the stage for each step (mean, p50,
// p95), its cold part (card 0's waits for the CPU pool) and hot part, the hit rate, the drive MB for each step, the
// exchange's copies, the anonymous memory, and with golden files the router agreement and the output error.
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "xenithium/arch/common/exchange.hpp"
#include "xenithium/arch/deepseek41/model.hpp"
#include "xenithium/arch/deepseek41/serve.hpp"
#include "xenithium/kernels/pack.hpp"
#include "xenithium/model/route_counts.hpp"
#include "xenithium/rt/fabric.hpp"
#include "xenithium/rt/l0.hpp"
#include "xenithium/text/chat.hpp"
#include "xenithium/text/tokenizer.hpp"

#include "probe.hpp"

namespace ds = xenithium::arch::deepseek41;

namespace {

using XchgStats = xenithium::arch::common::ExchangeStats;
xenithium::arch::common::ExpertExchange *exchange_of(ds::Model &m) { return m.exchange(); }

using clk = std::chrono::steady_clock;

double ms_since(clk::time_point t0) { return std::chrono::duration<double, std::milli>(clk::now() - t0).count(); }

double pct(const std::vector<double> &v, double p) { return ds::StepMeter::pct(v, p); }

template <typename T>
std::vector<T> read_file(const std::string &path) {  // empty when the file is missing
  std::ifstream f(path, std::ios::binary | std::ios::ate);
  if (!f) return {};
  std::vector<T> v(static_cast<size_t>(f.tellg()) / sizeof(T));
  f.seekg(0);
  f.read(reinterpret_cast<char *>(v.data()), static_cast<std::streamsize>(v.size() * sizeof(T)));
  return v;
}

void print_dist(const char *what, const std::vector<double> &v) {
  double sum = 0;
  for (double x : v) sum += x;
  std::printf("  %-44s mean %6.2f  p50 %6.2f  p95 %6.2f ms\n", what, v.empty() ? 0.0 : sum / static_cast<double>(v.size()), pct(v, 0.5), pct(v, 0.95));
}

std::string cpu_line(const ds::Model::MoeCpuStats &a, const ds::Model::MoeCpuStats &b) {  // b - a
  const uint64_t req = b.requests - a.requests;
  char s[320];
  std::snprintf(s, sizeof s, "%llu requests, %llu experts, %.1f us per request (longest since load %.0f us), %llu slow (over 3 ms), %llu over 100 ms, %llu timeouts; steal %s, %llu jobs stolen",
                static_cast<unsigned long long>(req), static_cast<unsigned long long>(b.experts - a.experts), req ? (b.busy_us - a.busy_us) / static_cast<double>(req) : 0.0,
                b.max_us, static_cast<unsigned long long>(b.slow - a.slow), static_cast<unsigned long long>(b.late - a.late),
                static_cast<unsigned long long>(b.timeouts - a.timeouts), b.steal ? "on" : "off", static_cast<unsigned long long>(b.stolen - a.stolen));
  return s;
}

std::string xchg_line(const XchgStats &a, const XchgStats &b) {  // b - a
  const int64_t steps = b.steps - a.steps;
  char s[320];
  std::snprintf(s, sizeof s, "hit rate %.1f %% over %lld 1-row steps, %lld copies (%.2f for each step), %lld dropped (%lld not in the page cache), late boundaries %lld (worker) + %lld (copies), %lld page drops",
                b.picks > a.picks ? 100.0 * static_cast<double>(b.hot_picks - a.hot_picks) / static_cast<double>(b.picks - a.picks) : 0.0,
                static_cast<long long>(steps), static_cast<long long>(b.exchanges - a.exchanges),
                steps > 0 ? static_cast<double>(b.exchanges - a.exchanges) / static_cast<double>(steps) : 0.0, static_cast<long long>(b.dropped - a.dropped),
                static_cast<long long>(b.skipped_cold - a.skipped_cold), static_cast<long long>(b.late_worker - a.late_worker),
                static_cast<long long>(b.late_copy - a.late_copy), static_cast<long long>(b.page_drops - a.page_drops));
  return s;
}

// Wait for the warm read after the load (--warm-gib) to end: it reads the drive that also gives the cold experts. End: no
// new background bytes for 3 s (after 15 s if none came yet), 240 s at most.
void wait_warm_read(ds::Model &m, const char *who) {
  const auto t0 = clk::now();
  uint64_t last = m.background_read_bytes();
  int still = 0;
  while (ms_since(t0) < 240e3) {
    std::this_thread::sleep_for(std::chrono::seconds(1));
    const uint64_t b = m.background_read_bytes();
    still = b == last ? still + 1 : 0;
    last = b;
    if (still >= 3 && (b > 0 || ms_since(t0) >= 15e3)) break;
  }
  std::printf("%s: background reads %.1f GB after the load; waited %.0f s for them to end%s; MemAvailable %.1f GiB\n", who,
              static_cast<double>(last) / 1e9, ms_since(t0) / 1e3, still >= 3 ? "" : " (NOT ended: 240 s limit)",
              static_cast<double>(ds::mem_available_kib()) / 1048576.0);
}

// The MoE bench: the MoE stage of every layer, one row per step.
int moe_bench(ds::Model &m, const std::string &src, int steps, int warm) {
  namespace k = xenithium::kernels;
  const auto &cfg = m.config();
  const int M = cfg.moe_layers(), H = cfg.hidden, T = cfg.topk, D = cfg.dense_layers;
  const bool golden = src != "synthetic";
  std::vector<std::vector<float>> in(static_cast<size_t>(M)), ref(static_cast<size_t>(M));
  std::vector<std::vector<int32_t>> gid(static_cast<size_t>(M));
  int rows = 32;
  if (golden) {
    for (int s = 0; s < M; ++s) {
      const std::string l = std::to_string(D + s);
      in[static_cast<size_t>(s)] = read_file<float>(src + "/ffn_norm-" + l + ".f32");
      const size_t n = in[static_cast<size_t>(s)].size();
      if (n == 0 || n % static_cast<size_t>(H)) throw std::runtime_error("deepseek41 moe-bench: " + src + "/ffn_norm-" + l + ".f32 missing or not [rows][hidden] f32");
      if (s == 0) rows = static_cast<int>(n / static_cast<size_t>(H));
      if (n != static_cast<size_t>(rows) * H) throw std::runtime_error("deepseek41 moe-bench: the ffn_norm files hold different row counts");
      ref[static_cast<size_t>(s)] = read_file<float>(src + "/ffn_out-" + l + ".f32");
      gid[static_cast<size_t>(s)] = read_file<int32_t>(src + "/ffn_moe_topk-" + l + ".i32");
      if (ref[static_cast<size_t>(s)].size() != n) ref[static_cast<size_t>(s)].clear();
      if (gid[static_cast<size_t>(s)].size() != static_cast<size_t>(rows) * T) gid[static_cast<size_t>(s)].clear();
    }
  } else {
    std::mt19937 g(41);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (auto &v : in) {
      v.resize(static_cast<size_t>(rows) * H);
      for (float &x : v) x = nd(g);
    }
  }
  auto *xc = exchange_of(m);
  if (steps <= 0) steps = rows;
  if (warm < 0) warm = xc ? 256 : 2;
  std::printf("deepseek41 moe-bench: inputs %s; %d steps of 1 row after %d warm-up steps; %d MoE layers per step, TP2; exchange %s\n",
              golden ? ("golden ffn_norm-" + std::to_string(D) + ".." + std::to_string(D + M - 1) + " from " + src + " (" + std::to_string(rows) + " rows)").c_str()
                     : "SYNTHETIC (N(0,1) rows, no golden dir: the routing is not a real one)",
              steps, warm, M, xc ? "on" : "off");
  if (xc && rows < warm + steps)
    std::printf("deepseek41 moe-bench: NOTE the %d input rows repeat. The exchange learns their experts, so its hit rate here is higher than in a real decode\n", rows);
  wait_warm_read(m, "deepseek41 moe-bench");  // the bench measures the steady state
  std::vector<uint16_t> x(static_cast<size_t>(M) * H), out(x.size());
  std::vector<int32_t> ids;
  std::vector<double> span, wall, cold, hot, err;
  int64_t picks = 0, hot_picks = 0, gpicks = 0, agree = 0;
  ds::Model::MoeCpuStats cpu0;
  XchgStats xs0;
  ds::StepMeter meter([&m] { return m.background_read_bytes(); });
  for (int i = -warm; i < steps; ++i) {
    const int r = (i + warm) % rows;
    for (int s = 0; s < M; ++s)
      for (int h = 0; h < H; ++h) x[static_cast<size_t>(s) * H + h] = k::bf16_bits(in[static_cast<size_t>(s)][static_cast<size_t>(r) * H + h]);
    if (i == 0) {
      cpu0 = m.moe_cpu_stats();
      if (xc) xs0 = xc->stats();
      meter.reset();
    }
    meter.before();
    const auto t = m.moe_only(x.data(), 1, out.data());
    meter.after(1);
    if (i < 0) continue;
    span.push_back(t.span_ms);
    wall.push_back(t.wall_ms);
    cold.push_back(t.cpu_wait_ms);
    hot.push_back(t.span_ms - t.cpu_wait_ms);
    m.route_ids(1, ids);
    for (int s = 0; s < M; ++s) {
      const auto &gs = gid[static_cast<size_t>(s)];
      for (int j = 0; j < T; ++j) {
        const int32_t e = ids[static_cast<size_t>(s) * T + j];
        ++picks;
        hot_picks += m.expert_hot(s, e) ? 1 : 0;
        if (!gs.empty()) {
          ++gpicks;
          const auto row = gs.begin() + static_cast<std::ptrdiff_t>(r) * T;
          agree += std::find(row, row + T, e) != row + T ? 1 : 0;
        }
      }
      const auto &rf = ref[static_cast<size_t>(s)];
      if (rf.empty()) continue;
      double d = 0, n = 0;
      for (int h = 0; h < H; ++h) {
        const double a = k::bf16_value(out[static_cast<size_t>(s) * H + h]), b = rf[static_cast<size_t>(r) * H + h];
        d += (a - b) * (a - b);
        n += b * b;
      }
      err.push_back(n > 0 ? std::sqrt(d / n) : 0.0);
    }
  }
  std::printf("deepseek41 moe-bench: for each step (%d layers):\n", M);
  print_dist("MoE stage, card 0 device span", span);
  print_dist("  cold part: card 0's waits for the CPU pool", cold);
  print_dist("  hot part: span less those waits", hot);
  print_dist("host wall (submission to both cards done)", wall);
  std::printf("  hit rate %.1f %% (%lld of %lld picks hot, read after each step); %.1f cold picks for each step\n",
              picks ? 100.0 * static_cast<double>(hot_picks) / static_cast<double>(picks) : 0.0, static_cast<long long>(hot_picks), static_cast<long long>(picks),
              static_cast<double>(picks - hot_picks) / static_cast<double>(steps));
  std::printf("  %s\n", meter.line().c_str());
  std::printf("  CPU pool: %s\n", cpu_line(cpu0, m.moe_cpu_stats()).c_str());
  if (xc) std::printf("  expert exchange (measured steps): %s\n", xchg_line(xs0, xc->stats()).c_str());
  if (gpicks) std::printf("  router: %.1f %% of the picks are in llama.cpp's top-%d\n", 100.0 * static_cast<double>(agree) / static_cast<double>(gpicks), T);
  if (!err.empty())
    std::printf("  output against golden ffn_out: rel L2 p50 %.2e, p95 %.2e, max %.2e over %zu (step, layer) pairs (limit 2e-2)\n", pct(err, 0.5), pct(err, 0.95),
                *std::max_element(err.begin(), err.end()), err.size());
  double mean = 0;
  for (double v : span) mean += v;
  mean /= static_cast<double>(span.size());
  std::printf("deepseek41 moe-bench: exchange %s: mean %.2f ms for each step%s\n", xc ? "on" : "off", mean, golden ? "" : " [synthetic inputs]");
  return 0;
}

// The prompt-time split of the profiled prompt run (probe --profile-prompt).
void print_split(const ds::Model &m, int cap, double plain_ms, double prof_ms) {
  const auto &a = m.part_profile(false), &f = m.part_profile(true);
  std::printf("deepseek41: prompt split, card 0 device time (eager steps, a barrier after each part): %d steps, %d of them of %d rows, %lld rows\n", a.steps,
              f.steps, cap, static_cast<long long>(a.rows));
  std::printf("deepseek41:   %-40s %16s %12s %7s\n", "part", "ms per 32-row step", "prompt ms", "share");
  auto line = [&](const char *name, double fv, double av) {
    char per[32] = "-";
    if (f.steps > 0) std::snprintf(per, sizeof per, "%.2f", fv / f.steps);
    std::printf("deepseek41:   %-40s %16s %12.1f %6.1f %%\n", name, per, av, a.total > 0 ? 100.0 * av / a.total : 0.0);
  };
  using M = ds::Model;
  // the routed MoE = the MoE part less the shared expert's launches; its hot experts on the card = the rest of it
  const double fr = f.ms[M::kPartMoe] - f.moe_shared, ar = a.ms[M::kPartMoe] - a.moe_shared;
  line("routed MoE", fr, ar);
  line("  hot experts on the card (+ launch gaps)", fr - f.moe_cpu_wait - f.moe_route - f.moe_combine, ar - a.moe_cpu_wait - a.moe_route - a.moe_combine);
  line("  wait for the CPU pool (cold experts)", f.moe_cpu_wait, a.moe_cpu_wait);
  line("  router + route", f.moe_route, a.moe_route);
  line("  combine (+ card exchange)", f.moe_combine, a.moe_combine);
  line("shared expert", f.moe_shared, a.moe_shared);
  for (int p = 0; p < M::kParts; ++p)
    if (p != M::kPartMoe) line(M::part_name(p), f.ms[p], a.ms[p]);
  line("total (first barrier to last)", f.total, a.total);
  std::printf("deepseek41: profiled prompt %.1f ms wall; the first run %.1f ms (%+.1f %%: eager launches, barriers, event reads)\n", prof_ms, plain_ms,
              plain_ms > 0 ? 100.0 * (prof_ms / plain_ms - 1.0) : 0.0);
}

// The decode split of the profiled 1-row steps (probe --profile-decode). walls = host ms of each profiled step.
void print_decode_split(const ds::Model &m, const std::vector<double> &walls) {
  const auto &a = m.part_profile(false);
  if (a.steps <= 0 || walls.empty()) return;
  const double n = a.steps;
  double wsum = 0;
  for (double w : walls) wsum += w;
  std::printf("deepseek41: decode split, card 0 device time (eager steps, a barrier after each part): %d steps of 1 row\n", a.steps);
  std::printf("deepseek41:   %-40s %12s %7s\n", "part", "ms per step", "share");
  auto line = [&](const char *name, double v) { std::printf("deepseek41:   %-40s %12.3f %6.1f %%\n", name, v / n, a.total > 0 ? 100.0 * v / a.total : 0.0); };
  using M = ds::Model;
  const double r = a.ms[M::kPartMoe] - a.moe_shared;
  line("routed MoE", r);
  line("  hot experts on the card (+ launch gaps)", r - a.moe_cpu_wait - a.moe_route - a.moe_combine);
  line("  wait for the CPU pool (cold experts)", a.moe_cpu_wait);
  line("  router + route", a.moe_route);
  line("  combine (+ card exchange)", a.moe_combine);
  line("shared expert", a.moe_shared);
  double parts = a.ms[M::kPartMoe];
  for (int p = 0; p < M::kParts; ++p)
    if (p != M::kPartMoe) line(M::part_name(p), a.ms[p]), parts += a.ms[p];
  line("parts sum", parts);
  line("total (first barrier to last)", a.total);
  line("  total less the parts (gaps between parts)", a.total - parts);
  std::printf("deepseek41: profiled decode steps: wall mean %.3f ms, median %.3f ms, p95 %.3f ms; wall less the device total %.3f ms per step "
              "(host work, waits outside the parts)\n",
              wsum / static_cast<double>(walls.size()), pct(walls, 50), pct(walls, 95), wsum / static_cast<double>(walls.size()) - a.total / n);
}

std::string read_text(const std::string &path) {
  std::ifstream f(path, std::ios::binary);
  if (!f) throw std::runtime_error("deepseek41: cannot read " + path);
  return std::string((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
}

// The text as one user message through the pack's chat template, as the server renders a chat request.
std::string chat_prompt(const std::string &dir, const std::string &text, bool think) {
  namespace json = xenithium::json;
  std::string note, out, err;
  auto fmt = xenithium::text::open_chat_format("deepseek41", dir, "auto", &note);
  if (!fmt) throw std::runtime_error("deepseek41: no chat format for the pack " + dir);
  json::Value msgs = json::Value::array(), msg = json::Value::object();
  msg.set("role", json::Value::string("user"));
  msg.set("content", json::Value::string(text));
  msgs.push(std::move(msg));
  json::Value kw = json::Value::object();
  kw.set("enable_thinking", json::Value::boolean(think));
  kw.set("thinking", json::Value::boolean(think));
  xenithium::text::ChatOptions opt;
  opt.enable_thinking = think ? xenithium::text::Flag::yes : xenithium::text::Flag::no;
  opt.kwargs = &kw;
  if (!fmt->render(msgs, nullptr, opt, out, err)) throw std::runtime_error("deepseek41: chat template: " + err);
  std::printf("deepseek41: chat template (%s), thinking %s\n", note.c_str(), think ? "on" : "off");
  return out;
}

}  // namespace

int cmd_deepseek41(int argc, char **argv) {
  std::setvbuf(stdout, nullptr, _IOLBF, 0);  // line-buffered: a run stopped by a time limit keeps the lines printed so far
  std::string dir, tokens_file, text_file, dump, rank, moe_src, save_rank, save_rank_decode, out_ids;
  int profile_prompt = 0, profile_decode = 0, chat = 0, think = 0;
  int step_cap = 32, xchg = -1;  // -1 = not given
  double xchg_cache = 4;
  int prompt_len = -1, gen = 32, cpu_threads = 8, moe_steps = 0, moe_warm = -1, feed = 0, ppl = 0;
  int64_t context = 4096;
  double hot_gib = -1, reserve_gib = 3.5;
  int host_attn = 0, layers = 0;
  double min_mem_gib = 60, warm_gib = 61;
  int prompt_wait_warm = 0;
  for (int i = 0; i < argc; ++i) {
    const std::string a = argv[i];
    if (i + 1 >= argc) throw std::invalid_argument("deepseek41: " + a + " needs a value");
    const char *v = argv[++i];
    if (a == "--model") dir = v;
    else if (a == "--tokens") tokens_file = v;
    else if (a == "--text") text_file = v;
    else if (a == "--chat") chat = std::atoi(v);
    else if (a == "--think") think = std::atoi(v);
    else if (a == "--save-rank") save_rank = v;
    else if (a == "--save-rank-decode") save_rank_decode = v;
    else if (a == "--profile-prompt") profile_prompt = std::atoi(v);
    else if (a == "--profile-decode") profile_decode = std::atoi(v);
    else if (a == "--step-cap") step_cap = std::atoi(v);
    else if (a == "--exchange") xchg = std::atoi(v);
    else if (a == "--exchange-cache-gib") xchg_cache = std::atof(v);
    else if (a == "--prompt-len") prompt_len = std::atoi(v);
    else if (a == "--gen") gen = std::atoi(v);
    else if (a == "--feed") feed = std::atoi(v);
    else if (a == "--ppl") ppl = std::atoi(v);
    else if (a == "--dump") dump = v;
    else if (a == "--hot-gib") hot_gib = std::atof(v);
    else if (a == "--reserve-gib") reserve_gib = std::atof(v);
    else if (a == "--rank") rank = v;
    else if (a == "--context") context = std::atoll(v);
    else if (a == "--cpu-threads") cpu_threads = std::atoi(v);
    else if (a == "--moe-bench") moe_src = v;
    else if (a == "--moe-steps") moe_steps = std::atoi(v);
    else if (a == "--moe-warm") moe_warm = std::atoi(v);
    else if (a == "--host-attn") host_attn = std::atoi(v);
    else if (a == "--out-ids") out_ids = v;
    else if (a == "--layers") layers = std::atoi(v);
    else if (a == "--min-mem-gib") min_mem_gib = std::atof(v);
    else if (a == "--warm-gib") warm_gib = std::atof(v);
    else if (a == "--prompt-wait-warm") prompt_wait_warm = std::atoi(v);
    else if (a == "--tp") {
      if (std::string(v) != "2" && std::string(v) != "4") throw std::invalid_argument("deepseek41: --tp takes 2 or 4 (got " + std::string(v) + ")");
      g_tp = std::atoi(v);
    } else throw std::invalid_argument("deepseek41: unknown flag " + a);
  }
  if (dir.empty())
    throw std::invalid_argument("usage: blueshift-probe deepseek41 --model DIR [--tp 2|4] [--tokens FILE [--feed N | --ppl N] | --text FILE [--chat 1 [--think 1]]] [--prompt-len N] [--save-rank FILE] [--save-rank-decode FILE] "
                                "[--profile-prompt 1] [--profile-decode N] [--gen N] [--dump DIR] [--hot-gib G] [--reserve-gib G] [--rank FILE] [--context N] [--cpu-threads N] "
                                "[--step-cap N] [--moe-bench DIR|synthetic [--moe-steps N] [--moe-warm N]] [--exchange N [--exchange-cache-gib G]] "
                                "[--host-attn 0|1] [--layers N] [--min-mem-gib G] [--warm-gib G] [--prompt-wait-warm 0|1] [--out-ids FILE]");
  if (chat && text_file.empty()) throw std::invalid_argument("deepseek41: --chat 1 needs --text FILE");
  if (xchg > ds::kExchangeMaxLimit) throw std::invalid_argument("deepseek41: --exchange takes 0.." + std::to_string(ds::kExchangeMaxLimit));
  const int64_t avail0 = ds::mem_available_kib();
  if (layers < 0) throw std::invalid_argument("deepseek41: --layers takes 0 (all) or more");
  if (min_mem_gib > 0 && avail0 >= 0 && static_cast<double>(avail0) < min_mem_gib * 1048576.0)
    throw std::runtime_error("deepseek41: MemAvailable " + std::to_string(avail0 / 1048576) + " GiB: the model loads at " + std::to_string(static_cast<int>(min_mem_gib)) +
                             " GiB or more (the cold experts are read through the page cache); --min-mem-gib G lowers the bound, 0 = no check");

  ds::ModelOptions mo;
  mo.context = context;
  mo.hot_bytes_per_card = hot_gib < 0 ? -1 : static_cast<int64_t>(hot_gib * 1073741824.0);
  mo.reserve_gib = reserve_gib;
  mo.rank_file = rank;
  mo.moe_cpu.threads = cpu_threads;
  if (const char *v = std::getenv("XEN_MOE_CPU_TIMEOUT_MS"); v != nullptr && v[0] != '\0') mo.moe_cpu.timeout_ms = std::max(1, std::atoi(v));
  mo.step_rows_cap = step_cap;
  mo.host_attention = host_attn != 0;
  mo.layers = layers;
  mo.min_mem_avail_gib = min_mem_gib;
  mo.warm_gib = warm_gib;
  const bool xchg_default = xchg < 0;
  if (xchg_default) xchg = ds::kExchangeDefaultLimit;
  if (xchg > 0) {
    mo.exchange.on = true;
    mo.exchange.limit = xchg;
    mo.exchange.cache_gib = xchg_cache;
  }
  mo.dump_dir = dump;
  if (!dump.empty()) std::filesystem::create_directories(dump);

  const auto loader = xenithium::l0::Loader::open();
  xenithium::Fabric fab(loader, tp_devices("deepseek41", true));  // --tp 2 (the default) or 4
  ds::Model m(loader, fab, dir, mo);
  const auto &cfg = m.config();
  const auto &ls = m.load_stats();
  std::printf("deepseek41: loaded in %.1f s (dense %.1f s, experts %.1f s); dense %.2f / %.2f GiB; hot experts %lld (%.2f / %.2f GiB), cold %lld (%.2f GiB "
              "in the GGUF); free before the experts %.2f GiB\n",
              ls.total_s, ls.dense_s, ls.experts_s, static_cast<double>(ls.dense_bytes[0]) / 1073741824.0, static_cast<double>(ls.dense_bytes[1]) / 1073741824.0,
              static_cast<long long>(ls.hot_experts), static_cast<double>(ls.hot_bytes[0]) / 1073741824.0, static_cast<double>(ls.hot_bytes[1]) / 1073741824.0,
              static_cast<long long>(ls.cold_experts), static_cast<double>(ls.cold_bytes) / 1073741824.0, ls.free_after_dense_gib);
  std::printf("deepseek41: MoE CPU pool %s; context %lld\n", ls.moe_cpu.c_str(), static_cast<long long>(m.capacity()));
  std::printf("deepseek41: expert exchange %s (%s)\n", ls.exchange.c_str(),
              xchg_default ? "the default; --exchange 0 turns it off" : xchg == 0 ? "--exchange 0" : "--exchange");
  std::printf("deepseek41: after the load: anon %.2f GiB; MemAvailable %.1f GiB (before the load %.1f GiB)\n", static_cast<double>(ds::anon_kib()) / 1048576.0,
              static_cast<double>(ds::mem_available_kib()) / 1048576.0, static_cast<double>(avail0) / 1048576.0);

  if (!moe_src.empty()) return moe_bench(m, moe_src, moe_steps, moe_warm);

  std::vector<int32_t> prompt;
  if (!tokens_file.empty()) {
    std::ifstream f(tokens_file);
    if (!f) throw std::runtime_error("deepseek41: cannot read " + tokens_file);
    for (long long t; f >> t;) prompt.push_back(static_cast<int32_t>(t));
  } else if (!text_file.empty()) {
    const std::string text = read_text(text_file);
    xenithium::text::Tokenizer tok;
    std::string err;
    if (!tok.load(dir, err)) throw std::runtime_error("deepseek41: tokenizer: " + err);
    prompt = tok.encode(chat ? chat_prompt(dir, text, think != 0) : text);  // no BOS (a chat template writes its own)
    std::printf("deepseek41: %s: %zu tokens\n", text_file.c_str(), prompt.size());
  } else {
    if (prompt_len < 0) prompt_len = 16;
    for (int i = 0; i < prompt_len; ++i) prompt.push_back(static_cast<int32_t>((100 + 7919LL * i) % cfg.vocab));
    if (cfg.bos >= 0 && !prompt.empty()) prompt[0] = static_cast<int32_t>(cfg.bos);
  }
  if (prompt_len > 0 && static_cast<size_t>(prompt_len) < prompt.size()) prompt.resize(static_cast<size_t>(prompt_len));
  const int ppl_first = ppl / 2;
  std::vector<int32_t> ppl_ids;  // the scored chunk
  if (ppl > 0) {
    if (tokens_file.empty() || ppl < 5 || prompt.size() < static_cast<size_t>(ppl))
      throw std::invalid_argument("deepseek41: --ppl N needs --tokens with N >= 5 ids or more (the file has " + std::to_string(prompt.size()) + ")");
    ppl_ids.assign(prompt.begin(), prompt.begin() + ppl);
    prompt.assign(ppl_ids.begin(), ppl_ids.end() - 1);  // id N-1 is only a target
    feed = gen = ppl - 2 - ppl_first;
  }
  if (feed < 0 || feed > gen || (feed > 0 && tokens_file.empty())) throw std::invalid_argument("deepseek41: --feed needs --tokens and 0 <= N <= --gen");
  if (static_cast<size_t>(feed) >= prompt.size()) throw std::invalid_argument("deepseek41: --feed leaves no prompt");
  const std::vector<int32_t> fed(prompt.end() - feed, prompt.end());
  prompt.resize(prompt.size() - static_cast<size_t>(feed));
  if (prompt.empty()) throw std::invalid_argument("deepseek41: empty prompt");
  if (static_cast<int64_t>(prompt.size()) + gen + 1 > m.capacity()) throw std::invalid_argument("deepseek41: prompt + gen past the context");

  std::vector<double> counts, counts_dec;  // [layer][expert], XRC1: every step, decode steps only
  std::vector<int32_t> ids;
  const int dl = cfg.dense_layers, ne = cfg.experts, nk = cfg.topk;
  auto count = [&](int rows, bool decode) {
    const bool all = !save_rank.empty(), dec = decode && !save_rank_decode.empty();
    if (!all && !dec) return;
    if (all && counts.empty()) counts.assign(static_cast<size_t>(cfg.layers) * ne, 0.0);
    if (dec && counts_dec.empty()) counts_dec.assign(static_cast<size_t>(cfg.layers) * ne, 0.0);
    m.route_ids(rows, ids);  // [MoE slot][rows][topk]
    for (size_t i = 0; i < ids.size(); ++i) {
      const int slot = static_cast<int>(i / (static_cast<size_t>(rows) * nk)), e = ids[i];
      if (e < 0 || e >= ne) continue;
      if (all) counts[static_cast<size_t>(dl + slot) * ne + e] += 1;
      if (dec) counts_dec[static_cast<size_t>(dl + slot) * ne + e] += 1;
    }
  };

  ds::StepMeter meter([&m] { return m.background_read_bytes(); });
  const int cap = m.step_rows_cap();
  int32_t next = 0;
  // Fed runs: the top 5 of the prediction for each fed position (the prompt's last row, then each decode step).
  std::vector<std::array<int32_t, 5>> top5;
  std::vector<float> lg;
  auto top5_of = [&](int rows) {
    m.logits(rows, lg);
    const size_t V = lg.size() / static_cast<size_t>(rows);
    const float *r = lg.data() + (static_cast<size_t>(rows) - 1) * V;
    std::array<int32_t, 5> t;
    t.fill(-1);
    for (size_t v = 0; v < V; ++v) {
      int j = 5;
      while (j > 0 && (t[j - 1] < 0 || r[v] > r[t[j - 1]])) --j;
      if (j < 5) {
        for (int k = 4; k > j; --k) t[k] = t[k - 1];
        t[j] = static_cast<int32_t>(v);
      }
    }
    return t;
  };
  // --ppl: the NLL of each scored position (fp32 log-softmax of the full vocabulary, summed in double).
  std::vector<double> nll;
  auto score = [&](int rows) {
    if (ppl == 0) return;
    m.logits(rows, lg);
    const size_t V = lg.size() / static_cast<size_t>(rows);
    const float *r = lg.data() + (static_cast<size_t>(rows) - 1) * V;
    const int32_t target = ppl_ids[static_cast<size_t>(ppl_first) + 1 + nll.size()];
    float mx = r[0];
    for (size_t v = 1; v < V; ++v) mx = std::max(mx, r[v]);
    double sum = 0;
    for (size_t v = 0; v < V; ++v) sum += std::exp(static_cast<double>(r[v] - mx));
    nll.push_back(std::log(sum) - static_cast<double>(r[target] - mx));
  };
  // A fresh sequence, the prompt in steps of up to cap rows; wall ms. The main run (count_routes) takes the prompt group
  // pass when it is on (the default; XEN_DS_PROMPT_GROUP=0 turns it off) and --save-rank is not given (count() reads the routes of each step).
  auto run_prompt = [&](bool count_routes) {
    m.begin_sequence();
    const auto tp = clk::now();
    if (count_routes && save_rank.empty() && m.prompt_group_rows() > 0) {
      meter.before();
      // One Model::prompt call per group (the same group calls as one call for the whole prompt), and a progress line
      // after each, so a long prompt stopped by a time limit shows how far it came.
      const int N = static_cast<int>(prompt.size()), G = m.prompt_group_rows(), K = (N + G - 1) / G;
      const int64_t d0 = ds::drive_read_bytes();
      for (int i = 0, k = 1; i < N; i += G, ++k) {
        const int g = std::min(G, N - i);
        const bool last = i + g >= N;
        m.prompt(prompt.data() + i, g, false, [&](int, int n) {  // the last chunk of the call
          if (!last) return;
          next = m.tokens(n).back();
          if (feed > 0) {
            top5.assign(1, top5_of(n));
            score(n);
          }
        });
        if (K > 1)
          std::printf("deepseek41: prompt group call %d of %d: %d of %d rows, %.1f s, drive %.1f GB so far\n", k, K, i + g, N, ms_since(tp) / 1e3,
                      static_cast<double>(ds::drive_read_bytes() - d0) / 1e9);
      }
      meter.after(N);
      return ms_since(tp);
    }
    for (size_t i = 0; i < prompt.size(); i += static_cast<size_t>(cap)) {
      const int n = static_cast<int>(std::min(prompt.size() - i, static_cast<size_t>(cap)));
      meter.before();
      m.step(prompt.data() + i, n);
      meter.after(n);
      next = m.tokens(n).back();
      if (count_routes) count(n, false);
      if (feed > 0 && i + static_cast<size_t>(n) >= prompt.size()) {
        top5.assign(1, top5_of(n));
        if (count_routes) score(n);
      }
    }
    return ms_since(tp);
  };
  auto *xc = exchange_of(m);
  m.reset_hit_stats();
  if (prompt_wait_warm) wait_warm_read(m, "deepseek41");
  const int64_t rp0 = ds::drive_read_bytes();
  const uint64_t bp0 = m.background_read_bytes();
  const double prompt_ms = run_prompt(true);
  // The background reader counts the bytes it asks for, also the ones already in the page cache: print both, no difference.
  const double drive_gb = static_cast<double>(ds::drive_read_bytes() - rp0) / 1e9, bg_gb = static_cast<double>(m.background_read_bytes() - bp0) / 1e9;
  std::printf("deepseek41: prompt %zu tokens in %.1f ms (%.1f tok/s, TTFT %.2f s); drive %.1f GB read, background reader %.1f GB asked (cached bytes included)\n", prompt.size(), prompt_ms,
              static_cast<double>(prompt.size()) * 1e3 / prompt_ms, prompt_ms / 1e3, drive_gb, bg_gb);
  std::printf("deepseek41: prompt group pass %s\n", m.load_stats().prompt_group.c_str());
  if (const auto &g = m.group_stats(); g.calls > 0)
    std::printf("deepseek41: prompt group: %d calls, %d chunks; pass A %.1f ms, pool %.1f ms, pass B %.1f ms, head %.1f ms, total %.1f ms; "
                "card 0 pool: %llu cold pairs, %llu requests served from the store, %llu missed\n",
                g.calls, g.chunks, g.pass_a_ms, g.pool_ms, g.pass_b_ms, g.head_ms, g.total_ms, static_cast<unsigned long long>(g.cold_pairs),
                static_cast<unsigned long long>(g.served), static_cast<unsigned long long>(g.missed));
  if (const auto &g = m.group_stats(); g.stream_layers + g.pool_layers > 0)
    std::printf("deepseek41: prompt stream: %d layers streamed, %d on the pool; card 0 streamed %llu experts (%.1f GB), stream %.1f ms, pool fill %.1f ms\n",
                g.stream_layers, g.pool_layers, static_cast<unsigned long long>(g.streamed), static_cast<double>(g.stream_bytes) * 1e-9, g.stream_ms, g.fill_ms);
  const ds::Model::HitStats hit_prompt = m.hit_stats();
  if (profile_prompt) {
    m.set_part_profile(true);
    m.reset_part_profile();
    const double prof_ms = run_prompt(false);
    m.set_part_profile(false);
    print_split(m, cap, prompt_ms, prof_ms);
  }
  m.reset_hit_stats();  // the decode steps' own counts from here
  meter.reset();
  const auto cpu0 = m.moe_cpu_stats();
  XchgStats xs0;
  if (xc) xs0 = xc->stats();

  std::vector<int32_t> out, picks{next};
  for (int i = 0; i < gen; ++i) {
    if (i < feed) next = fed[static_cast<size_t>(i)];
    out.push_back(next);
    meter.before();
    m.step(&next, 1);
    meter.after(1);
    next = m.tokens(1)[0];
    count(1, true);
    picks.push_back(next);
    if (i + 1 < feed) top5.push_back(top5_of(1));
    if (i < feed) score(1);
  }
  out.push_back(next);
  std::printf("deepseek41: generated");
  for (int32_t t : out) std::printf(" %d", t);
  std::printf("\n");
  if (feed > 0) {  // the inputs above hold the fed ids; these are the model's own picks after each step
    std::printf("deepseek41: %d decode inputs were fed; picks after the prompt and after each decode step:", feed);
    for (int32_t t : picks) std::printf(" %d", t);
    std::printf("\n");
    // picks[i] is the prediction for the position of fed[i] (i = 0: after the prompt).
    int same = 0, first = -1, in5 = 0;
    for (int i = 0; i < feed; ++i) {
      const int32_t f = fed[static_cast<size_t>(i)], p = picks[static_cast<size_t>(i)];
      if (p == f) {
        ++same;
        continue;
      }
      if (first < 0) first = i;
      const auto &t = top5[static_cast<size_t>(i)];
      const bool hit = std::find(t.begin(), t.end(), f) != t.end();
      in5 += hit ? 1 : 0;
      std::printf("deepseek41: fed step %d: fed %d, top-1 %d; top 5 %d %d %d %d %d; fed id %s the top 5\n", i, f, p, t[0], t[1], t[2], t[3], t[4],
                  hit ? "in" : "NOT in");
    }
    std::printf("deepseek41: fed check: top-1 == fed id at %d of %d steps (%.1f %%); first difference at step %d; "
                "%d of %d differences have the fed id in the top 5\n",
                same, feed, 100.0 * same / feed, first, in5, feed - same);
  }
  if (ppl > 0) {
    double sum = 0;
    for (double x : nll) sum += x;
    const double mean = sum / static_cast<double>(nll.size());
    std::printf("deepseek41: perplexity: n_ctx %d, first %d, %zu scored positions, mean NLL %.6f, PPL %.4f (llama-perplexity scoring of one chunk)\n", ppl,
                ppl_first, nll.size(), mean, std::exp(mean));
    if (!out_ids.empty()) {
      std::ofstream o(out_ids + ".nll");
      for (size_t i = 0; i < nll.size(); ++i) o << ppl_first + static_cast<int>(i) << ' ' << ppl_ids[static_cast<size_t>(ppl_first) + 1 + i] << ' ' << nll[i] << '\n';
      if (!o) throw std::runtime_error("deepseek41: cannot write " + out_ids + ".nll");
    }
  }
  if (!out_ids.empty()) {
    std::ofstream o(out_ids);
    for (size_t i = 0; i < out.size(); ++i) o << (i ? " " : "") << out[i];
    o << "\n";
    if (feed > 0) {
      std::ofstream t5(out_ids + ".top5");
      for (int i = 0; i < feed; ++i) {
        const auto &t = top5[static_cast<size_t>(i)];
        t5 << i << ' ' << fed[static_cast<size_t>(i)] << ' ' << t[0] << ' ' << t[1] << ' ' << t[2] << ' ' << t[3] << ' ' << t[4] << '\n';
      }
    }
    if (!o) throw std::runtime_error("deepseek41: cannot write " + out_ids);
    std::printf("deepseek41: generated ids written to %s%s\n", out_ids.c_str(), feed > 0 ? " (top 5 of the fed steps: .top5)" : "");
  }
  if (!save_rank.empty()) {
    xenithium::model::write_route_counts(save_rank, cfg.layers, ne, counts);
    std::printf("deepseek41: route counts of %zu tokens (%d MoE layers x top %d) written to %s\n", prompt.size() + static_cast<size_t>(gen), cfg.layers - dl, nk,
                save_rank.c_str());
  }
  if (!save_rank_decode.empty()) {
    if (counts_dec.empty()) counts_dec.assign(static_cast<size_t>(cfg.layers) * ne, 0.0);  // --gen 0: an empty file, not none
    xenithium::model::write_route_counts(save_rank_decode, cfg.layers, ne, counts_dec);
    std::printf("deepseek41: decode-only route counts of %d tokens (%d MoE layers x top %d) written to %s\n", gen, cfg.layers - dl, nk, save_rank_decode.c_str());
  }
  if (gen > 0) std::printf("deepseek41: %s\n", meter.line().c_str());
  {  // decode: the steps above; prompt: the first prompt run (a 1-row last prompt step counts as decode, so it is not in either)
    ds::Model::HitStats h = m.hit_stats();
    h.prompt_steps = hit_prompt.prompt_steps, h.prompt_picks = hit_prompt.prompt_picks, h.prompt_hot = hit_prompt.prompt_hot;
    std::printf("deepseek41: %s\n", ds::Model::hit_line(h).c_str());
  }
  if (xc) std::printf("deepseek41: expert exchange (decode steps): %s\n", xchg_line(xs0, xc->stats()).c_str());
  std::printf("deepseek41: MoE CPU pool (decode steps): %s\n", cpu_line(cpu0, m.moe_cpu_stats()).c_str());
  if (profile_decode > 0 && dump.empty()) {
    const int room = static_cast<int>(m.capacity() - m.position()) - 1;  // keep one position for the eager step below
    const int n = std::max(0, std::min(profile_decode, room));
    if (n < profile_decode) std::printf("deepseek41: --profile-decode %d: %d steps fit in the context (raise --context)\n", profile_decode, n);
    if (n > 0) {
      std::vector<double> walls;
      bool on = false;
      try {
        m.set_part_profile(true);
        on = true;
      } catch (const std::exception &e) {
        std::printf("deepseek41: --profile-decode: %s\n", e.what());
      }
      if (on) {
        m.reset_part_profile();
        for (int i = 0; i < n; ++i) {
          const auto t0 = clk::now();
          m.step(&next, 1);
          next = m.tokens(1)[0];
          walls.push_back(ms_since(t0));
        }
        m.set_part_profile(false);
        print_decode_split(m, walls);
      }
    }
  }
  // one eager step with profiling: the GPU span (embed start to pick end, card 0)
  if (dump.empty() && m.position() + 1 <= m.capacity()) {
    m.set_profiling(true);
    const auto t0 = clk::now();
    m.step(&next, 1);
    const double wall = ms_since(t0);
    std::printf("deepseek41: eager step %.2f ms wall, GPU span %.2f ms (card 0)\n", wall, m.gpu_span_ms());
    m.set_profiling(false);
  }
  const auto cs = m.moe_cpu_stats();
  std::printf("deepseek41: wire errors 0x%x; cards agree %s; MoE CPU pool since load: %llu requests, %llu experts, %llu slow, %llu over 100 ms, %llu timeouts, longest %.0f us\n",
              m.wire_errors(), m.cards_agree() ? "yes" : "NO", static_cast<unsigned long long>(cs.requests), static_cast<unsigned long long>(cs.experts),
              static_cast<unsigned long long>(cs.slow), static_cast<unsigned long long>(cs.late), static_cast<unsigned long long>(cs.timeouts), cs.max_us);
  if (const std::string cap = m.wire_captures(); !cap.empty()) std::printf("deepseek41: wire first failures:%s\n", cap.c_str());
  return 0;
}
