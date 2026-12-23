// blueshift-probe glm53: the GLM-5.3-Flash device model on two cards (TP2). Loads the model, runs a prompt in steps of
// up to 32 rows, then greedy decode steps of one row, and prints the step times, the wire errors, the MoE CPU pool's
// work and the load.
// blueshift-probe glm53 --model DIR [--tokens FILE | --prompt-len N] [--gen N] [--dump DIR] [--hot-gib G] [--rank FILE]
//                       [--text FILE] [--save-rank FILE] [--profile-prompt 1] [--feed N] [--reserve-gib G] [--context N] [--graphs 0|1] [--cpu-threads N] [--moe-bench DIR|synthetic [--moe-steps N]]
//                       [--feed-text FILE] [--step-cap N] [--exchange N [--exchange-sync 0|1] [--exchange-test N] [--exchange-cache-gib G] [--exchange-read-ms T] [--exchange-seed S]]
// --feed-text FILE: the decode steps take the ids of this file's text (tokenized as --text) in place of the picks, up to
// --gen of them (for example llama.cpp's answer to the same prompt, to compare the picks against it).
// --tp 4: the model on cards 0-3 (default 2: cards 0, 1). The load line prints cards 0 and 1 only.
// --step-cap N: rows per step at most (1..32, default 32). 1 = the prompt runs as 1-row steps (the exchange then runs from
// the first token).
// --exchange N: the live expert exchange (arch/common/exchange.hpp) with a limit of N exchanges per step (0 = count the hit
// rate only). Prints its setup, its statistics after the decode, and check_tables (device tables against the store) at
// the end. --exchange-sync 1: the three stages in one boundary, and check_tables after every decode step.
// --exchange-test N: N random exchanges per step among the experts the step read, in place of the policy (a stress test of the tables).
// --exchange-cache-gib G: page cache kept for experts in VRAM (default 4; 0 = no limit).
// --exchange-read-ms T: wait bound for the page reads of one batch (default 25); sync mode uses its own 2000 ms.
// --tokens FILE: whitespace-separated token ids (the prompt). --text FILE: the prompt = the file's text, tokenized with
// DIR/tokenizer.json (no BOS). --prompt-len N: with --tokens or --text, keep the first N ids; alone, N synthetic ids
// (default 16).
// --profile-prompt 1: after the prompt, run it once more on a fresh sequence with the prompt-time split
// (Model::set_part_profile: eager steps, a barrier on card 0 after each part) and print the device time per part (mean
// per 32-row step, prompt total), and the wall time against the first run. The decode then continues after it.
// --save-rank FILE: count the routing of every step (prompt and decode) and write it as XRC1 route counts (the input
// of --rank and of the server's --hot-rank).
// --ids-out FILE: the prompt ids, then the generated ids (the decode inputs and the last pick), whitespace separated (a
// --tokens file: with --feed N, a fed run of another build on the same prompt; the fed check below).
// Fed runs print "fed check": how many of the picks after decode steps 0..N-2 equal the next fed id, and for each miss
// the fed id's rank in the step's top 5 (the logits are read only at a miss).
// --feed N: the last N ids of --tokens are not prompt: the first N decode steps take them in place of the picks
// (golden run: 32 ids, --feed 8 --gen 8 = the same 24-row step and 8 one-row steps as llama.cpp).
// --dump DIR: per-layer fp32 dumps of every step with llama.cpp's tensor names (graphs off, no extra profiling step).
// --hot-gib G: VRAM for hot experts per card (default: what is free after the rest, minus the reserve).
// --reserve-gib G: VRAM kept free per card (default 3.5, ModelOptions::reserve_gib).
// --rank FILE: XRC1 route counts, the hot set's order.
// --moe-bench DIR|synthetic [--moe-steps N]: a bench of the MoE stage alone in place of the prompt and decode. Each step takes one row
// and runs only the MoE stage of the 42 MoE layers, each on its golden input (DIR/ffn_norm-L.f32, L = 3..44); default
// steps = the golden rows. "synthetic" = N(0,1) rows (no real routing). Prints the device time of the stage per step
// (mean, p50, p95), its cold part (card 0's waits for the CPU pool) and hot part, the hot-expert hit rate, and with
// golden files the router agreement (ffn_moe_topk-L.i32) and the output error (ffn_out-L.f32).
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "xenithium/arch/glm53/model.hpp"
#include "xenithium/kernels/pack.hpp"
#include "xenithium/model/route_counts.hpp"
#include "xenithium/rt/fabric.hpp"
#include "xenithium/rt/l0.hpp"
#include "xenithium/text/tokenizer.hpp"

#include "probe.hpp"

namespace g53 = xenithium::arch::glm53;

namespace {

using clk = std::chrono::steady_clock;

double ms_since(clk::time_point t0) { return std::chrono::duration<double, std::milli>(clk::now() - t0).count(); }

double pct(std::vector<double> v, double p) {
  if (v.empty()) return 0;
  std::sort(v.begin(), v.end());
  return v[std::min(v.size() - 1, static_cast<size_t>(p * static_cast<double>(v.size() - 1) + 0.5))];
}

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

// The MoE stage bench (--moe-bench): the MoE stage of every MoE layer, one row per step.
int moe_bench(g53::Model &m, const std::string &src, int steps) {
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
      if (n == 0 || n % static_cast<size_t>(H)) throw std::runtime_error("glm53 moe-bench: " + src + "/ffn_norm-" + l + ".f32 missing or not [rows][hidden] f32");
      if (s == 0) rows = static_cast<int>(n / static_cast<size_t>(H));
      if (n != static_cast<size_t>(rows) * H) throw std::runtime_error("glm53 moe-bench: the ffn_norm files hold different row counts");
      ref[static_cast<size_t>(s)] = read_file<float>(src + "/ffn_out-" + l + ".f32");
      gid[static_cast<size_t>(s)] = read_file<int32_t>(src + "/ffn_moe_topk-" + l + ".i32");
      if (ref[static_cast<size_t>(s)].size() != n) ref[static_cast<size_t>(s)].clear();
      if (gid[static_cast<size_t>(s)].size() != static_cast<size_t>(rows) * T) gid[static_cast<size_t>(s)].clear();
    }
  } else {
    std::mt19937 g(53);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (auto &v : in) {
      v.resize(static_cast<size_t>(rows) * H);
      for (float &x : v) x = nd(g);
    }
  }
  if (steps <= 0) steps = rows;
  std::printf("glm53 moe-bench: inputs %s; %d steps of 1 row after 2 warm-up steps; %d MoE layers per step, TP2\n",
              golden ? ("golden ffn_norm-" + std::to_string(D) + ".." + std::to_string(D + M - 1) + " from " + src + " (" + std::to_string(rows) + " rows)").c_str()
                     : "SYNTHETIC (N(0,1) rows, no golden dir: the routing is not a real one)",
              steps, M);
  std::vector<uint16_t> x(static_cast<size_t>(M) * H), out(x.size());
  std::vector<int32_t> ids;
  std::vector<double> span, wall, cold, hot, err;
  int64_t picks = 0, hot_picks = 0, gpicks = 0, agree = 0;
  g53::Model::MoeCpuStats cpu0;
  for (int i = -2; i < steps; ++i) {
    const int r = (i + 2) % rows;
    for (int s = 0; s < M; ++s)
      for (int h = 0; h < H; ++h) x[static_cast<size_t>(s) * H + h] = k::bf16_bits(in[static_cast<size_t>(s)][static_cast<size_t>(r) * H + h]);
    const auto t = m.moe_only(x.data(), 1, out.data());
    if (i < 0) {
      cpu0 = m.moe_cpu_stats();
      continue;
    }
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
  const auto cpu1 = m.moe_cpu_stats();
  std::printf("glm53 moe-bench: per step (%d layers):\n", M);
  print_dist("MoE stage, card 0 device span", span);
  print_dist("  cold part: card 0's waits for the CPU pool", cold);
  print_dist("  hot part: span minus those waits", hot);
  print_dist("host wall (submission to both cards done)", wall);
  const uint64_t req = cpu1.requests - cpu0.requests;
  std::printf("  hit rate %.1f %% (%lld of %lld picks hot); %.1f cold picks per step\n", picks ? 100.0 * static_cast<double>(hot_picks) / static_cast<double>(picks) : 0.0,
              static_cast<long long>(hot_picks), static_cast<long long>(picks), static_cast<double>(picks - hot_picks) / static_cast<double>(steps));
  std::printf("  CPU pool: %llu requests, %llu experts, %.1f us per request (longest since load %.0f us), %llu timeouts\n", static_cast<unsigned long long>(req),
              static_cast<unsigned long long>(cpu1.experts - cpu0.experts), req ? (cpu1.busy_us - cpu0.busy_us) / static_cast<double>(req) : 0.0, cpu1.max_us,
              static_cast<unsigned long long>(cpu1.timeouts));
  if (gpicks) std::printf("  router: %.1f %% of the picks are in llama.cpp's top-%d\n", 100.0 * static_cast<double>(agree) / static_cast<double>(gpicks), T);
  if (auto *xc = m.exchange()) std::printf("  expert exchange: %s\n", xc->stats_line().c_str());
  if (!err.empty())
    std::printf("  output vs golden ffn_out: rel L2 p50 %.2e, p95 %.2e, max %.2e over %zu (step, layer) pairs (bound 2e-2)\n", pct(err, 0.5), pct(err, 0.95),
                *std::max_element(err.begin(), err.end()), err.size());
  double mean = 0;
  for (double v : span) mean += v;
  mean /= static_cast<double>(span.size());
  std::printf("glm53 moe-bench: mean %.2f ms per step%s\n", mean, golden ? "" : " [synthetic inputs]");
  return 0;
}

// The prompt-time split of the profiled prompt run (probe --profile-prompt).
void print_split(const g53::Model &m, int cap, double plain_ms, double prof_ms) {
  const auto &a = m.part_profile(false), &f = m.part_profile(true);
  std::printf("glm53: prompt split, card 0 device time (eager steps, a barrier after each part): %d steps, %d of them of %d rows, %lld rows\n", a.steps,
              f.steps, cap, static_cast<long long>(a.rows));
  std::printf("glm53:   %-40s %16s %12s %7s\n", "part", "ms per 32-row step", "prompt ms", "share");
  auto line = [&](const char *name, double fv, double av) {
    char per[32] = "-";
    if (f.steps > 0) std::snprintf(per, sizeof per, "%.2f", fv / f.steps);
    std::printf("glm53:   %-40s %16s %12.1f %6.1f %%\n", name, per, av, a.total > 0 ? 100.0 * av / a.total : 0.0);
  };
  using M = g53::Model;
  // the routed MoE = the MoE part less the shared expert's launches; its hot experts on the card = the rest of it
  const double fr = f.ms[M::kPartMoe] - f.moe_shared, ar = a.ms[M::kPartMoe] - a.moe_shared;
  line("routed MoE", fr, ar);
  line("  hot experts on the card (+ launch gaps)", fr - f.moe_cpu_wait - f.moe_route - f.moe_combine, ar - a.moe_cpu_wait - a.moe_route - a.moe_combine);
  line("  wait for the CPU pool (cold experts)", f.moe_cpu_wait, a.moe_cpu_wait);
  line("  router + route", f.moe_route, a.moe_route);
  line("  combine (+ card exchange)", f.moe_combine, a.moe_combine);
  line("shared expert", f.moe_shared, a.moe_shared);
  for (int p = M::kPartDenseFfn; p < M::kParts; ++p) line(M::part_name(p), f.ms[p], a.ms[p]);
  line("total (first barrier to last)", f.total, a.total);
  std::printf("glm53: profiled prompt %.1f ms wall; the first run %.1f ms (%+.1f %%: eager launches, barriers, event reads)\n", prof_ms, plain_ms,
              plain_ms > 0 ? 100.0 * (prof_ms / plain_ms - 1.0) : 0.0);
}

}  // namespace

int cmd_glm53(int argc, char **argv) {
  std::string dir, tokens_file, text_file, dump, rank, moe_src, save_rank, logits_out, feed_text, ids_out;
  int profile_prompt = 0;
  int step_cap = 32, xchg = -1, xchg_sync = 0, xchg_test = 0;
  double xchg_cache = 4;
  int xchg_read_ms = 25;
  uint64_t xchg_seed = 1;
  int prompt_len = -1, gen = 32, graphs = 1, cpu_threads = 8, moe_steps = 0, feed = 0, tp = 2;
  int64_t context = 4096;
  double hot_gib = -1, reserve_gib = 3.5;
  for (int i = 0; i < argc; ++i) {
    const std::string a = argv[i];
    if (i + 1 >= argc) throw std::invalid_argument("glm53: " + a + " needs a value");
    const char *v = argv[++i];
    if (a == "--model") dir = v;
    else if (a == "--tokens") tokens_file = v;
    else if (a == "--text") text_file = v;
    else if (a == "--save-rank") save_rank = v;
    else if (a == "--logits-out") logits_out = v;
    else if (a == "--ids-out") ids_out = v;
    else if (a == "--profile-prompt") profile_prompt = std::atoi(v);
    else if (a == "--step-cap") step_cap = std::atoi(v);
    else if (a == "--feed-text") feed_text = v;
    else if (a == "--exchange") xchg = std::atoi(v);
    else if (a == "--exchange-sync") xchg_sync = std::atoi(v);
    else if (a == "--exchange-test") xchg_test = std::atoi(v);
    else if (a == "--exchange-cache-gib") xchg_cache = std::atof(v);
    else if (a == "--exchange-read-ms") xchg_read_ms = std::atoi(v);
    else if (a == "--exchange-seed") xchg_seed = std::strtoull(v, nullptr, 10);
    else if (a == "--prompt-len") prompt_len = std::atoi(v);
    else if (a == "--gen") gen = std::atoi(v);
    else if (a == "--feed") feed = std::atoi(v);
    else if (a == "--dump") dump = v;
    else if (a == "--hot-gib") hot_gib = std::atof(v);
    else if (a == "--reserve-gib") reserve_gib = std::atof(v);
    else if (a == "--rank") rank = v;
    else if (a == "--context") context = std::atoll(v);
    else if (a == "--graphs") graphs = std::atoi(v);
    else if (a == "--cpu-threads") cpu_threads = std::atoi(v);
    else if (a == "--moe-bench") moe_src = v;
    else if (a == "--moe-steps") moe_steps = std::atoi(v);
    else if (a == "--tp") tp = std::atoi(v);
    else throw std::invalid_argument("glm53: unknown flag " + a);
  }
  if (dir.empty()) throw std::invalid_argument("usage: blueshift-probe glm53 --model DIR [--tokens FILE [--feed N] | --text FILE] [--prompt-len N] [--save-rank FILE] [--profile-prompt 1] [--logits-out FILE] [--ids-out FILE] [--gen N] [--dump DIR] [--hot-gib G] [--reserve-gib G] [--rank FILE] [--context N] [--graphs 0|1] [--cpu-threads N] [--moe-bench DIR|synthetic [--moe-steps N]] [--feed-text FILE] [--step-cap N] [--exchange N [--exchange-sync 0|1] [--exchange-test N] [--exchange-cache-gib G] [--exchange-read-ms T] [--exchange-seed S]]");

  g53::ModelOptions mo;
  mo.context = context;
  mo.hot_bytes_per_card = hot_gib < 0 ? -1 : static_cast<int64_t>(hot_gib * 1073741824.0);
  mo.reserve_gib = reserve_gib;
  mo.rank_file = rank;
  mo.graphs = graphs != 0;
  mo.moe_cpu.threads = cpu_threads;
  // XEN_MOE_CPU_TIMEOUT_MS: the card's wait bound per MoE layer (default 100 here; the server's default is 500). A cold
  // page cache (GGUF pages not cached) can need more than 100 ms.
  if (const char *v = std::getenv("XEN_MOE_CPU_TIMEOUT_MS"); v != nullptr && v[0] != '\0') mo.moe_cpu.timeout_ms = std::atoi(v);
  mo.step_rows_cap = step_cap;
  if (xchg >= 0) {
    mo.exchange.on = true;
    mo.exchange.limit = xchg;
    mo.exchange.sync = xchg_sync != 0;
    mo.exchange.test_random = xchg_test;
    mo.exchange.cache_gib = xchg_cache;
    mo.exchange.read_ms = xchg_read_ms;
    mo.exchange.seed = xchg_seed;
  }
  mo.dump_dir = dump;
  if (!dump.empty()) std::filesystem::create_directories(dump);

  const auto loader = xenithium::l0::Loader::open();
  if (tp != 2 && tp != 4) throw std::invalid_argument("glm53: --tp 2 or 4");
  xenithium::Fabric fab(loader, tp == 4 ? std::vector<size_t>{0, 1, 2, 3} : std::vector<size_t>{0, 1});  // --tp 4: cards 0-3
  g53::Model m(loader, fab, dir, mo);
  const auto &cfg = m.config();
  const auto &ls = m.load_stats();
  std::printf("glm53: loaded in %.1f s (dense %.1f s, experts %.1f s); dense %.2f / %.2f GiB; hot experts %lld (%.2f / %.2f GiB), cold %lld (%.2f GiB "
              "in the GGUF); free before the experts %.2f GiB\n",
              ls.total_s, ls.dense_s, ls.experts_s, static_cast<double>(ls.dense_bytes[0]) / 1073741824.0, static_cast<double>(ls.dense_bytes[1]) / 1073741824.0,
              static_cast<long long>(ls.hot_experts), static_cast<double>(ls.hot_bytes[0]) / 1073741824.0, static_cast<double>(ls.hot_bytes[1]) / 1073741824.0,
              static_cast<long long>(ls.cold_experts), static_cast<double>(ls.cold_bytes) / 1073741824.0, ls.free_after_dense_gib);
  std::printf("glm53: MoE CPU pool %s; context %lld; graphs %s\n", ls.moe_cpu.c_str(), static_cast<long long>(m.capacity()), mo.graphs && dump.empty() ? "on" : "off");
  std::printf("glm53: expert exchange %s\n", ls.exchange.c_str());
  std::printf("glm53: hot expert bytes per card %lld / %lld (the spares not in them); hot budget %lld per card (hot experts + spares)\n",
              static_cast<long long>(ls.hot_bytes[0]), static_cast<long long>(ls.hot_bytes[1]), static_cast<long long>(ls.hot_budget));

  if (!moe_src.empty()) return moe_bench(m, moe_src, moe_steps);

  auto tokenize_file = [&](const std::string &path) {  // no BOS
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("glm53: cannot read " + path);
    const std::string text((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    xenithium::text::Tokenizer tok;
    std::string err;
    if (!tok.load(dir, err)) throw std::runtime_error("glm53: tokenizer: " + err);
    const auto ids = tok.encode(text);
    std::printf("glm53: %s: %zu tokens\n", path.c_str(), ids.size());
    return ids;
  };
  std::vector<int32_t> prompt;
  if (!tokens_file.empty()) {
    std::ifstream f(tokens_file);
    if (!f) throw std::runtime_error("glm53: cannot read " + tokens_file);
    for (long long t; f >> t;) prompt.push_back(static_cast<int32_t>(t));
  } else if (!text_file.empty()) {
    prompt = tokenize_file(text_file);
  } else {
    if (prompt_len < 0) prompt_len = 16;
    for (int i = 0; i < prompt_len; ++i) prompt.push_back(static_cast<int32_t>((100 + 7919LL * i) % cfg.vocab));
    if (cfg.bos >= 0 && !prompt.empty()) prompt[0] = static_cast<int32_t>(cfg.bos);
  }
  if (prompt_len > 0 && static_cast<size_t>(prompt_len) < prompt.size()) prompt.resize(static_cast<size_t>(prompt_len));
  std::vector<int32_t> fed;
  if (!feed_text.empty()) {
    if (feed != 0) throw std::invalid_argument("glm53: --feed and --feed-text exclude each other");
    fed = tokenize_file(feed_text);
    if (fed.size() > static_cast<size_t>(gen)) fed.resize(static_cast<size_t>(gen));
    feed = static_cast<int>(fed.size());
  } else {
    if (feed < 0 || feed > gen || (feed > 0 && tokens_file.empty())) throw std::invalid_argument("glm53: --feed needs --tokens and 0 <= N <= --gen");
    if (static_cast<size_t>(feed) >= prompt.size()) throw std::invalid_argument("glm53: --feed leaves no prompt");
    fed.assign(prompt.end() - feed, prompt.end());
    prompt.resize(prompt.size() - static_cast<size_t>(feed));
  }
  if (prompt.empty()) throw std::invalid_argument("glm53: empty prompt");
  if (static_cast<int64_t>(prompt.size()) + gen + 1 > m.capacity()) throw std::invalid_argument("glm53: prompt + gen past the context");

  std::vector<double> counts;  // [layer][expert], XRC1 (dense layers: zero rows)
  std::vector<int32_t> ids;
  const int dl = cfg.dense_layers, ne = cfg.experts, nk = cfg.topk;
  auto count = [&](int rows) {
    if (save_rank.empty()) return;
    if (counts.empty()) counts.assign(static_cast<size_t>(cfg.layers) * ne, 0.0);
    m.route_ids(rows, ids);  // [MoE slot][rows][topk]
    for (size_t i = 0; i < ids.size(); ++i) {
      const int slot = static_cast<int>(i / (static_cast<size_t>(rows) * nk)), e = ids[i];
      if (e >= 0 && e < ne) counts[static_cast<size_t>(dl + slot) * ne + e] += 1;
    }
  };

  const int cap = m.step_rows_cap();
  int32_t next = 0;
  auto run_prompt = [&](bool count_routes) {  // a fresh sequence, the prompt in steps of up to cap rows; wall ms
    m.begin_sequence();
    const auto tp = clk::now();
    if (const int g = m.prompt_group_rows(); g > 0 && prompt.size() > static_cast<size_t>(cap)) {  // XEN_PROMPT_GROUP
      for (size_t i = 0; i < prompt.size(); i += static_cast<size_t>(g)) {
        const int n = static_cast<int>(std::min(prompt.size() - i, static_cast<size_t>(g)));
        m.prefill_group(prompt.data() + i, n, false, [&](int, int r) { next = m.tokens(r).back(); });
      }
      return ms_since(tp);  // (no route counts: the route records hold the last chunk only)
    }
    for (size_t i = 0; i < prompt.size(); i += static_cast<size_t>(cap)) {
      const int n = static_cast<int>(std::min(prompt.size() - i, static_cast<size_t>(cap)));
      m.step(prompt.data() + i, n);
      next = m.tokens(n).back();
      if (count_routes) count(n);
    }
    return ms_since(tp);
  };
  m.reset_hit_stats();
  const double prompt_ms = run_prompt(true);
  std::printf("glm53: prompt %zu tokens in %.1f ms (%.1f tok/s), %d graphs recorded\n", prompt.size(), prompt_ms,
              static_cast<double>(prompt.size()) * 1e3 / prompt_ms, m.graphs_recorded());
  const g53::Model::HitStats hit_prompt = m.hit_stats();
  if (!logits_out.empty()) {  // the last prompt step's logits, fp32 [rows][vocab] (rows = the last step's), for A/B checks
    const int lr = static_cast<int>((prompt.size() - 1) % static_cast<size_t>(cap)) + 1;
    std::vector<float> lg;
    m.logits(lr, lg);
    FILE *f = std::fopen(logits_out.c_str(), "wb");
    if (!f || std::fwrite(lg.data(), sizeof(float), lg.size(), f) != lg.size()) throw std::runtime_error("glm53: cannot write " + logits_out);
    std::fclose(f);
    std::printf("glm53: logits of the last %d prompt rows (%d x %lld fp32) -> %s\n", lr, lr, static_cast<long long>(cfg.vocab), logits_out.c_str());
  }
  if (m.prompt_group_rows() > 0) {
    const auto &gs = m.group_stats();
    std::printf("glm53: prompt group %s\n", m.load_stats().prompt_group.c_str());
    std::printf("glm53: prompt group: %d calls, %d steps; host ms: pass A %.1f, pool or stream %.1f, pass B %.1f, head %.1f, total %.1f; cold pairs %llu, "
                "requests from the store %llu, not matched %llu; pool store %.1f MiB per card\n",
                gs.calls, gs.chunks, gs.pass_a_ms, gs.pool_ms, gs.pass_b_ms, gs.head_ms, gs.total_ms, static_cast<unsigned long long>(gs.cold_pairs),
                static_cast<unsigned long long>(gs.served), static_cast<unsigned long long>(gs.missed), static_cast<double>(gs.store_bytes) / 1048576.0);
    std::printf("glm53: prompt group paths: %llu MoE layers streamed, %llu by the pool; streamed %llu blobs (%.2f GB, card 0), stream host ms %.1f, pool fill ms %.1f\n",
                static_cast<unsigned long long>(gs.stream_layers), static_cast<unsigned long long>(gs.pool_layers), static_cast<unsigned long long>(gs.streamed),
                static_cast<double>(gs.stream_bytes) / 1e9, gs.stream_ms, gs.fill_ms);
    if (gs.stream_layers > 0) {
      std::printf("glm53: prompt group streamed experts by pairs (card 0, experts/pairs):");
      const char *bin[5] = {"1-3", "4-7", "8-15", "16-31", "32+"};
      for (int i = 0; i < 5; ++i)
        std::printf(" %s %llu/%llu", bin[i], static_cast<unsigned long long>(gs.few_experts[i]), static_cast<unsigned long long>(gs.few_pairs[i]));
      std::printf("\n");
      if (gs.few_pool_experts > 0)
        std::printf("glm53: prompt group few-row experts on the pool (XEN_PROMPT_STREAM_FEW, card 0): %llu experts, %llu pairs, host ms %.1f\n",
                    static_cast<unsigned long long>(gs.few_pool_experts), static_cast<unsigned long long>(gs.few_pool_pairs), gs.few_pool_ms);
    }
  }
  if (profile_prompt) {
    m.set_part_profile(true);
    m.reset_part_profile();
    const double prof_ms = run_prompt(false);
    m.set_part_profile(false);
    print_split(m, cap, prompt_ms, prof_ms);
  }
  m.reset_hit_stats();  // the decode steps' own counts from here

  std::vector<int32_t> out, picks{next};
  std::vector<double> step_ms;
  auto *xc = m.exchange();
  int64_t table_bad = 0, table_checks = 0;
  int fed_n = 0, fed_eq = 0, fed_top5 = 0;
  std::string fed_miss;
  std::vector<float> lg1;
  for (int i = 0; i < gen; ++i) {
    if (i < feed) next = fed[static_cast<size_t>(i)];
    out.push_back(next);
    const auto t0 = clk::now();
    m.step(&next, 1);
    step_ms.push_back(ms_since(t0));
    next = m.tokens(1)[0];
    if (i + 1 < feed) {  // the fed check: this step's pick against the next fed id
      const int32_t want = fed[static_cast<size_t>(i + 1)];
      ++fed_n;
      if (next == want) {
        ++fed_eq;
      } else {
        m.logits(1, lg1);
        std::vector<int32_t> top(lg1.size());
        for (size_t v = 0; v < top.size(); ++v) top[v] = static_cast<int32_t>(v);
        std::partial_sort(top.begin(), top.begin() + 5, top.end(), [&](int32_t a, int32_t b) { return lg1[static_cast<size_t>(a)] > lg1[static_cast<size_t>(b)]; });
        int rank = -1;
        for (int r = 0; r < 5; ++r)
          if (top[static_cast<size_t>(r)] == want) rank = r + 1;
        if (rank > 0) ++fed_top5;
        char b[200];
        std::snprintf(b, sizeof b, " [step %d: pick %d, fed %d %s; top5 %d %d %d %d %d]", i, next, want, rank > 0 ? ("rank " + std::to_string(rank)).c_str() : "not in top 5",
                      top[0], top[1], top[2], top[3], top[4]);
        fed_miss += b;
      }
    }
    count(1);
    picks.push_back(next);
    if (xc && xchg_sync) table_bad += xc->check_tables(), ++table_checks;
  }
  out.push_back(next);
  std::printf("glm53: generated");
  for (int32_t t : out) std::printf(" %d", t);
  std::printf("\n");
  if (fed_n > 0)
    std::printf("glm53: fed check: %d of %d picks equal the next fed id (decode steps 0..%d); misses %d, %d of them with the fed id in the top 5;%s\n", fed_eq,
                fed_n, fed_n - 1, fed_n - fed_eq, fed_top5, fed_miss.c_str());
  if (!ids_out.empty()) {
    FILE *f = std::fopen(ids_out.c_str(), "w");
    if (!f) throw std::runtime_error("glm53: cannot write " + ids_out);
    for (int32_t t : prompt) std::fprintf(f, "%d\n", t);
    for (int32_t t : out) std::fprintf(f, "%d\n", t);
    std::fclose(f);
    std::printf("glm53: %zu prompt ids and %zu generated ids -> %s\n", prompt.size(), out.size(), ids_out.c_str());
  }
  if (feed > 0) {  // the inputs above hold the fed ids; these are the model's own picks after each step
    std::printf("glm53: %d decode inputs were fed; picks after the prompt and after each decode step:", feed);
    for (int32_t t : picks) std::printf(" %d", t);
    std::printf("\n");
  }
  if (!save_rank.empty()) {
    xenithium::model::write_route_counts(save_rank, cfg.layers, ne, counts);
    std::printf("glm53: route counts of %zu tokens (%d MoE layers x top %d) written to %s\n", prompt.size() + static_cast<size_t>(gen),
                cfg.layers - dl, nk, save_rank.c_str());
  }
  if (!step_ms.empty()) {
    const double med = pct(step_ms, 0.5);
    std::printf("glm53: decode %d steps: median %.2f ms, p90 %.2f ms, %.2f tok/s (median); first step %.2f ms (graph recording %s)\n", gen, med,
                pct(step_ms, 0.9), 1e3 / med, step_ms[0], m.graphs_recorded() > 0 ? "inside" : "none");
  }
  {  // decode: the steps above; prompt: the first prompt run (a 1-row last prompt step counts as decode, so it is not in either)
    g53::Model::HitStats h = m.hit_stats();
    h.prompt_steps = hit_prompt.prompt_steps, h.prompt_picks = hit_prompt.prompt_picks, h.prompt_hot = hit_prompt.prompt_hot;
    std::printf("glm53: %s\n", g53::Model::hit_line(h).c_str());
  }
  if (xc) {
    std::printf("glm53: expert exchange (all 1-row steps, the prompt's too): %s\n", xc->stats_line().c_str());
    table_bad += xc->check_tables(), ++table_checks;
    std::printf("glm53: expert exchange tables: %lld wrong entries in %lld checks (both cards against the store)\n", static_cast<long long>(table_bad),
                static_cast<long long>(table_checks));
  }
  // one eager step with profiling: the GPU span (embed start to pick end, card 0)
  if (dump.empty() && m.position() + 1 <= m.capacity()) {
    m.set_profiling(true);
    const auto t0 = clk::now();
    m.step(&next, 1);
    const double wall = ms_since(t0);
    std::printf("glm53: eager step %.2f ms wall, GPU span %.2f ms (card 0)\n", wall, m.gpu_span_ms());
    m.set_profiling(false);
  }
  const auto cs = m.moe_cpu_stats();
  std::printf("glm53: wire errors 0x%x; cards agree %s; MoE CPU pool: %llu requests, %llu experts, %llu timeouts, %.1f us per request, longest %.0f us\n",
              m.wire_errors(), m.cards_agree() ? "yes" : "NO", static_cast<unsigned long long>(cs.requests), static_cast<unsigned long long>(cs.experts),
              static_cast<unsigned long long>(cs.timeouts), cs.requests ? cs.busy_us / static_cast<double>(cs.requests) : 0.0, cs.max_us);
  std::printf("glm53: VRAM free per card at the end:");
  for (size_t c = 0; c < fab.size(); ++c) {
    const auto vs = xenithium::l0::vram_state(loader.info(fab.rank_index(c)));
    std::printf("%s card %zu %.3f GiB", c ? "," : "", c, vs.ok ? static_cast<double>(vs.free) / 1073741824.0 : -1.0);
  }
  std::printf("\n");
  return 0;
}
