// blueshift-inkling2-quality: the Inkling 2 Mini quality gate and speed check on one card.
//
//   --model PACK.basalt --kld-base FILE.kld [--chunks N] [--verify-width T] [--parity] [--rows-log FILE]
//       Full-vocabulary KLD against llama.cpp's BF16 base, by Basalt's rule: per chunk reset the model, prefill positions
//       0..255, score the teacher-forced positions 256..510 against tokens 257..511. --verify-width T scores windows of
//       T causal rows (1 = plain decode). --parity runs each window twice (first with wrong ids after its first row, as a
//       rejected draft, then with the true ids from the same position). It compares the logits bit for bit with the same
//       windows without the rejected runs (rollback; exit 1 when a row differs), and with a T = 1 pass (width; exit 2
//       when only a top-1 pick differs). --rows-log also lists each row that differs.
//   --model PACK.basalt --kld-base FILE.kld --compare-host N
//       Runs the first N tokens of chunk 0 on the card and on the FP32 host reference. Prints the largest difference of
//       the DSpark taps (visit 5, 23, 41 inputs, the head input) and of the logits per row. Device bring-up.
//   --model PACK.basalt --kld-base FILE.kld --bench [--energy-file /sys/.../energy1_input]
//       pp2048, pp16384 (prefill) and tg128 (greedy decode after a 2,048-token prompt) in tokens per second. The prompt
//       tokens are the base file's chunks in order, repeated. With --energy-file (a microjoule counter): mean watts.
//   --model PACK.basalt --make-model-dir DIR
//       Writes the folder that blueshift-server takes with --model DIR.
// Common: --backend gpu|host (default gpu), --card N, --context N, --max-rows N, --threads N (host backend).
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

#include "arch/inkling2/dspark_hook.hpp"
#include "xenithium/arch/inkling2/arch.hpp"
#include "xenithium/kernels/inkling2_trace.hpp"
#include "xenithium/arch/inkling2/model.hpp"
#include "xenithium/eval/kld_file.hpp"
#include "xenithium/text/tokenizer.hpp"
#include "xenithium/util/sha256.hpp"

namespace {

using xenithium::arch::inkling2::Model;
using xenithium::arch::inkling2::ModelOptions;
using xenithium::arch::inkling2::Taps;
using xenithium::eval::KldFile;
using xenithium::eval::KldRowScore;

struct Args {
  std::string model, kld_base, rows_log, energy_file, make_model_dir, draft_prompts;
  int draft_tokens = 128;
  double max_kld = INFINITY;
  int chunks = 2, verify_width = 1, compare_host = 0, threads = 0;
  bool parity = false, bench = false, profile = false, verify_dspark = false, bench_draft = false;
  xenithium::arch::inkling2::DsparkBlockQuant dspark_quant = xenithium::arch::inkling2::DsparkBlockQuant::Q8_0;
  xenithium::arch::inkling2::DsparkHeadMode dspark_head = xenithium::arch::inkling2::DsparkHeadMode::Screen;
  ModelOptions opt;
};

[[noreturn]] void usage(const char *why) {
  std::fprintf(stderr,
               "blueshift-inkling2-quality: %s\n"
               "  --model PACK.basalt --kld-base FILE.kld [--chunks N] [--max-kld X] [--verify-width 1..8] [--parity] [--rows-log FILE]\n"
               "  --model PACK.basalt --kld-base FILE.kld --compare-host N\n"
               "  --model PACK.basalt --kld-base FILE.kld --bench [--energy-file FILE] [--profile (GPU ms of each stage and kernel; pp2048 only)]\n"
               "  --model PACK.basalt --kld-base FILE.kld --verify-dspark (the card's drafter vs the host reference, BF16 and Q8_0 blocks, both heads)\n"
               "  --model PACK.basalt --kld-base FILE.kld --bench-draft [--dspark-quant bf16|q8] [--dspark-head exhaustive|screen] [--energy-file FILE]\n"
               "      [--draft-prompts DIR (conv.ids, struct.ids, prose.ids: one line of comma-separated chat-templated ids each, as basalt-bench)] [--draft-tokens N]\n"
               "  --model PACK.basalt --make-model-dir DIR\n"
               "  common: --backend gpu|host  --card N  --tp 1|2  --cards A,B (--tp 2; default 0,1)  --no-graph  --trace-kernels (synchronized eager GPU\n"
               "      execution)  --context N  --max-rows N  --threads N  --energy-file accepts a comma-separated list (one hwmon path per card)\n",
               why);
  std::exit(2);
}

Args parse(int argc, char **argv) {
  Args a;
  for (int i = 1; i < argc; ++i) {
    const std::string k = argv[i];
    auto val = [&]() -> std::string {
      if (i + 1 >= argc) usage((k + " needs a value").c_str());
      return argv[++i];
    };
    if (k == "--model") a.model = val();
    else if (k == "--kld-base") a.kld_base = val();
    else if (k == "--rows-log") a.rows_log = val();
    else if (k == "--energy-file") a.energy_file = val();
    else if (k == "--make-model-dir") a.make_model_dir = val();
    else if (k == "--chunks") a.chunks = std::stoi(val());
    else if (k == "--max-kld") {
      a.max_kld = std::stod(val());
      if (!(a.max_kld >= 0) || !std::isfinite(a.max_kld)) usage("--max-kld takes a finite, nonnegative limit");
    }
    else if (k == "--verify-width") a.verify_width = std::stoi(val());
    else if (k == "--compare-host") a.compare_host = std::stoi(val());
    else if (k == "--card") a.opt.card = std::stoi(val());
    else if (k == "--tp") a.opt.tp = std::stoi(val());
    else if (k == "--cards") {
      const std::string v = val();
      a.opt.cards.clear();
      for (size_t at = 0; at <= v.size();) {
        const size_t end = std::min(v.find(',', at), v.size());
        a.opt.cards.push_back(std::stoi(v.substr(at, end - at)));
        at = end + 1;
      }
    }
    else if (k == "--context") a.opt.context = std::stoi(val());
    else if (k == "--max-rows") a.opt.max_rows = std::stoi(val());
    else if (k == "--threads") a.opt.host_threads = std::stoi(val());
    else if (k == "--parity") a.parity = true;
    else if (k == "--trace-kernels") a.opt.trace_kernels = true;
    else if (k == "--no-graph") a.opt.graph = false;
    else if (k == "--bench") a.bench = true;
    else if (k == "--profile") a.profile = true;
    else if (k == "--verify-dspark") a.verify_dspark = true;
    else if (k == "--draft-prompts") a.draft_prompts = val();
    else if (k == "--draft-tokens") a.draft_tokens = std::stoi(val());
    else if (k == "--bench-draft") a.bench_draft = true;
    else if (k == "--dspark-quant") {
      const std::string v = val();
      if (v != "bf16" && v != "q8") usage("--dspark-quant takes bf16 or q8");
      a.dspark_quant = v == "bf16" ? xenithium::arch::inkling2::DsparkBlockQuant::Bf16 : xenithium::arch::inkling2::DsparkBlockQuant::Q8_0;
    } else if (k == "--dspark-head") {
      const std::string v = val();
      if (v != "exhaustive" && v != "screen") usage("--dspark-head takes exhaustive or screen");
      a.dspark_head = v == "screen" ? xenithium::arch::inkling2::DsparkHeadMode::Screen : xenithium::arch::inkling2::DsparkHeadMode::Exhaustive;
    }
    else if (k == "--backend") {
      const std::string b = val();
      if (b != "gpu" && b != "host") usage("--backend takes gpu or host");
      a.opt.host_reference = b == "host";
    } else usage(("unknown option " + k).c_str());
  }
  if (a.chunks < 1) usage("--chunks must be positive");
  if (a.model.empty()) usage("--model is required");
  if (a.verify_width < 1 || a.verify_width > 8) usage("--verify-width takes 1..8");
  if (a.make_model_dir.empty() && a.kld_base.empty()) usage("--kld-base is required");
  if (a.profile && !a.bench) usage("--profile needs --bench");
  if (a.opt.tp != 1 && a.opt.tp != 2) usage("--tp takes 1 or 2");
  if (a.opt.tp == 2 && a.opt.cards.empty()) a.opt.cards = {0, 1};
  if (a.opt.tp == 2 && (a.opt.cards.size() != 2 || a.opt.cards[0] == a.opt.cards[1])) usage("--tp 2 takes two different cards: --cards A,B");
  if (a.opt.tp == 1 && !a.opt.cards.empty()) usage("--cards is for --tp 2. One card: --card N");
  if (a.verify_dspark || a.bench_draft) a.opt.dspark = true;
  if (a.bench) a.opt.context = std::max(a.opt.context, a.profile ? 2048 + 256 : 16384 + 256);
  return a;
}

double now_s() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

// Prefill tokens [0, n) of `ids` in chunks of the model's row limit. No logits.
void prefill(Model &m, const int32_t *ids, int64_t n) {
  for (int64_t p = 0; p < n;) {
    const int t = static_cast<int>(std::min<int64_t>(m.max_rows(), n - p));
    m.forward(ids + p, t, p, nullptr, 0);
    p += t;
  }
}

int first_argmax(const float *l, int n) {
  int best = 0;
  for (int i = 1; i < n; ++i)
    if (l[i] > l[best]) best = i;
  return best;
}

// One chunk's scored rows at window width T. With `wrong_first`, each window first runs with wrong ids after its first
// row (a fully rejected draft), then again with the true ids: the second run must not see the first one's state.
void score_rows(Model &m, std::span<const int32_t> toks, int first, int rows, int T, bool wrong_first, std::vector<float> &logits_out) {
  const int vocab = m.vocab();
  logits_out.resize(static_cast<size_t>(rows) * vocab);
  std::vector<int32_t> wrong(8);
  for (int r = 0; r < rows;) {
    const int t = std::min(T, rows - r);
    const int64_t pos = first + r;
    if (wrong_first && t > 1) {
      wrong[0] = toks[static_cast<size_t>(pos)];
      for (int i = 1; i < t; ++i) wrong[static_cast<size_t>(i)] = (toks[static_cast<size_t>(pos + i)] + 7919 * i) % vocab;
      m.forward(wrong.data(), t, pos, logits_out.data() + static_cast<size_t>(r) * vocab, t);
    }
    m.forward(toks.data() + pos, t, pos, logits_out.data() + static_cast<size_t>(r) * vocab, t);
    r += t;
  }
}

int run_kld(const Args &a, Model &m, const KldFile &kld) {
  const int vocab = m.vocab(), first = kld.first_position(), rows = kld.rows_per_chunk();
  if (std::isfinite(a.max_kld) && a.chunks > kld.chunks())
    throw std::runtime_error("the KLD base has fewer chunks than requested for the quality gate");
  const int chunks = std::min(a.chunks, kld.chunks());
  std::FILE *log = a.rows_log.empty() ? nullptr : std::fopen(a.rows_log.c_str(), "w");
  if (!a.rows_log.empty() && !log) throw std::runtime_error(a.rows_log + ": cannot write");
  if (log) std::fprintf(log, "chunk\tposition\ttrue_id\tnll_ref\tnll_cand\tkld\ttop_ref\ttop_cand\tdlogp_top\tlogits_sha256\n");

  std::vector<KldRowScore> scores;
  std::vector<float> logits, plain, clean;
  double parity_max = 0, rollback_max = 0;
  long parity_flips = 0, rollback_rows = 0;
  const double t0 = now_s();
  for (int c = 0; c < chunks; ++c) {
    const std::span<const int32_t> toks = kld.tokens(c);
    m.reset();
    prefill(m, toks.data(), first);
    score_rows(m, toks, first, rows, a.verify_width, a.parity, logits);
    for (int r = 0; r < rows; ++r) {
      const int32_t true_id = toks[static_cast<size_t>(first + r + 1)];
      const KldRowScore s = xenithium::eval::kld_score_row(kld.row(c, r), logits.data() + static_cast<size_t>(r) * vocab, vocab, true_id);
      scores.push_back(s);
      if (log) {
        const char *row = reinterpret_cast<const char *>(logits.data() + static_cast<size_t>(r) * vocab);
        const auto digest = xenithium::util::sha256_hex({row, static_cast<size_t>(vocab) * sizeof(float)});
        std::fprintf(log, "%d\t%d\t%d\t%.6f\t%.6f\t%.8f\t%d\t%d\t%.6f\t%s\n", c, first + r, true_id, s.nll_ref, s.nll_cand, s.kld, s.top_ref,
                     s.top_cand, s.dlogp_top, digest.c_str());
      }
    }
    if (a.parity) {
      // Rollback: the same windows without the rejected runs. The kernels and inputs are the same, so any difference
      // is state that a rejected window left behind.
      m.reset();
      prefill(m, toks.data(), first);
      score_rows(m, toks, first, rows, a.verify_width, false, clean);
      // Width: single rows. The dense and head kernels tile T = 1 and T > 1 calls differently, so the bits can differ.
      m.reset();
      prefill(m, toks.data(), first);
      score_rows(m, toks, first, rows, 1, false, plain);
      for (int r = 0; r < rows; ++r) {
        const size_t at = static_cast<size_t>(r) * vocab;
        const float *x = logits.data() + at, *y = plain.data() + at, *z = clean.data() + at;
        double row_max = 0;
        for (int i = 0; i < vocab; ++i) {
          parity_max = std::max(parity_max, static_cast<double>(std::fabs(z[i] - y[i])));
          row_max = std::max(row_max, static_cast<double>(std::fabs(x[i] - z[i])));
        }
        rollback_max = std::max(rollback_max, row_max);
        rollback_rows += std::memcmp(x, z, static_cast<size_t>(vocab) * sizeof(float)) != 0;
        parity_flips += first_argmax(z, vocab) != first_argmax(y, vocab);
        if (log && (row_max > 0 || first_argmax(z, vocab) != first_argmax(y, vocab)))
          std::fprintf(log, "# parity chunk %d position %d: rollback max %.6g, width top-1 %d vs %d\n", c, first + r, row_max,
                       first_argmax(z, vocab), first_argmax(y, vocab));
      }
    }
    const xenithium::eval::KldSummary s = xenithium::eval::kld_summarize(scores);
    std::printf("chunk %d/%d: rows %zu  mean KLD %.8f  top-1 %.4f%%  PPL %.5f  (%.1f s)\n", c + 1, chunks, s.rows, s.mean, s.top1_pct, s.ppl,
                now_s() - t0);
    std::fflush(stdout);
  }
  if (log) std::fclose(log);

  const xenithium::eval::KldSummary s = xenithium::eval::kld_summarize(scores);
  std::printf("\nrows %zu  verify width %d  backend %s\n", s.rows, a.verify_width, a.opt.host_reference ? "host" : "gpu");
  std::printf("KLD mean %.8f  median %.8f  p99 %.7f  max %.6f\n", s.mean, s.median, s.p99, s.max);
  std::printf("top-1 %.4f%%  PPL %.5f  reference PPL %.5f  mean |dlogp| at the reference top %.6f\n", s.top1_pct, s.ppl, s.ref_ppl, s.dlogp_top);
  std::printf("Basalt 3090 FE, 20 chunks, its Q8_1 activations: KLD mean 0.00256466 median 0.0010152 p99 0.0249223 max 0.373693, top-1 97.7647%%, "
              "PPL 7.67619, reference PPL 7.64597\n");
  if (a.parity) {
    std::printf("rollback: T = %d windows after a rejected window vs the same windows without: %ld of %zu rows differ, max |dlogit| %.6g\n",
                a.verify_width, rollback_rows, s.rows, rollback_max);
    std::printf("width: T = %d windows vs T = 1: max |dlogit| %.6g, top-1 changes %ld of %zu rows\n", a.verify_width, parity_max,
                parity_flips, s.rows);
    if (rollback_rows) return 1;  // a rejected window left state behind
    if (parity_flips) return 2;   // no rollback fault: the T = 1 and T > 1 kernels round differently
  }
  if (!std::isfinite(s.mean) || s.mean > a.max_kld) {
    std::fprintf(stderr, "mean KLD %.8f exceeds the quality gate %.8f or is nonfinite\n", s.mean, a.max_kld);
    return 3;
  }
  return 0;
}

double max_diff(const float *x, const float *y, size_t n) {
  double d = 0;
  for (size_t i = 0; i < n; ++i) {
    if (!std::isfinite(x[i]) || !std::isfinite(y[i])) return std::numeric_limits<double>::infinity();
    d = std::max(d, std::fabs(static_cast<double>(x[i]) - y[i]));
  }
  return d;
}

// --compare-host N: N positions on the card and on the host reference. With --verify-width W > 1 the card runs them as
// windows of W rows (one forward call each) and the host one row at a time: a row of a window must match its T = 1 row.
int run_compare_host(const Args &a, Model &gpu, const KldFile &kld) {
  ModelOptions ho = a.opt;
  ho.host_reference = true;
  const std::unique_ptr<Model> host = Model::open(a.model, ho);
  const std::span<const int32_t> toks = kld.tokens(0);
  const int n = std::min<int>(a.compare_host, static_cast<int>(toks.size())), vocab = gpu.vocab();
  const int W = std::max(1, a.verify_width);
  const size_t e = static_cast<size_t>(gpu.pack().hidden());
  std::vector<float> lg(static_cast<size_t>(W) * vocab), lh(static_cast<size_t>(vocab));
  gpu.reset(), host->reset();
  std::printf("pos\tid\ttap5\ttap23\ttap41\tfinal\tlogits\ttop_gpu\ttop_host\n");
  int bad = 0;
  for (int p0 = 0; p0 < n; p0 += W) {
    const int rows = std::min(W, n - p0);
    Taps tg, th;
    gpu.forward(&toks[static_cast<size_t>(p0)], rows, p0, lg.data(), rows, &tg);
    for (int r = 0; r < rows; ++r) {
      const int p = p0 + r;
      host->forward(&toks[static_cast<size_t>(p)], 1, p, lh.data(), 1, &th);
      const float *row = lg.data() + static_cast<size_t>(r) * vocab;
      const size_t at = static_cast<size_t>(r) * e;
      const int ag = first_argmax(row, vocab), ah = first_argmax(lh.data(), vocab);
      const double d5 = max_diff(tg.visit5 + at, th.visit5, e), d23 = max_diff(tg.visit23 + at, th.visit23, e);
      const double d41 = max_diff(tg.visit41 + at, th.visit41, e), df = max_diff(tg.final_norm + at, th.final_norm, e);
      const double dl = max_diff(row, lh.data(), static_cast<size_t>(vocab));
      bad += ag != ah || !std::isfinite(std::max({d5, d23, d41, df, dl}));
      std::printf("%d\t%d\t%.3g\t%.3g\t%.3g\t%.3g\t%.3g\t%d\t%d\n", p, toks[static_cast<size_t>(p)], d5, d23, d41, df, dl, ag, ah);
    }
    std::fflush(stdout);
  }
  std::printf("rows with a top-1 difference or nonfinite output: %d of %d (windows of %d rows)\n", bad, n, W);
  return bad ? 1 : 0;
}

// `paths`: one hwmon energy counter, or a comma-separated list (one per card): the sum of their microjoules.
double read_microjoules(const std::string &paths) {
  double sum = 0;
  size_t at = 0;
  while (at <= paths.size()) {
    const size_t end = std::min(paths.find(',', at), paths.size());
    const std::string path = paths.substr(at, end - at);
    std::ifstream f(path);
    double v = 0;
    if (!(f >> v)) throw std::runtime_error(path + ": cannot read the energy counter");
    sum += v;
    at = end + 1;
  }
  return sum;
}

// The stage and kernel GPU times of one bench phase, from the in-order queue's profiling timestamps (I2Profile).
void print_profile(const char *name, const xenithium::kernels::I2Profile &p, int steps, double wall_s) {
  std::map<std::string, double> stages;
  std::vector<std::pair<double, std::string>> rows;
  double gpu = 0;
  for (const auto &[label, t] : p.totals) {
    gpu += t.ns;
    stages[label.substr(0, label.find(" | "))] += t.ns;
    char line[256];
    std::snprintf(line, sizeof line, "%-60s %8.2f", label.c_str(), static_cast<double>(t.calls) / steps);
    rows.emplace_back(t.ns, line);
  }
  const double per = 1e-6 / steps;
  std::printf("profile %s (event timestamps, eager kernels; a graph replay is one row): %d steps, wall %.3f ms/step, GPU %.3f ms/step, "
              "host gaps %.3f ms/step\n", name, steps, 1e3 * wall_s / steps, gpu * per, 1e3 * wall_s / steps - gpu * per);
  std::vector<std::pair<double, std::string>> by_stage;
  for (const auto &[stage, ns] : stages) by_stage.emplace_back(ns, stage);
  std::sort(by_stage.rbegin(), by_stage.rend());
  for (const auto &[ns, stage] : by_stage) std::printf("  stage  %-50s %9.3f ms/step %6.2f%%\n", stage.c_str(), ns * per, 100 * ns / gpu);
  std::sort(rows.rbegin(), rows.rend());
  std::printf("  %-60s %8s %9s %7s\n", "stage | kernel", "calls", "ms/step", "%");
  for (const auto &[ns, line] : rows) std::printf("  %s %9.3f %6.2f%%\n", line.c_str(), ns * per, 100 * ns / gpu);
  std::fflush(stdout);
}

int run_bench(const Args &a, Model &m, const KldFile &kld) {
  std::vector<int32_t> ids;
  for (int c = 0; c < kld.chunks(); ++c) {
    const std::span<const int32_t> t = kld.tokens(c);
    ids.insert(ids.end(), t.begin(), t.end());
  }
  auto prompt = [&](int64_t n) {
    std::vector<int32_t> p(static_cast<size_t>(n));
    for (int64_t i = 0; i < n; ++i) p[static_cast<size_t>(i)] = ids[static_cast<size_t>(i) % ids.size()];
    return p;
  };
  auto timed = [&](const char *name, int64_t tokens, int steps, auto &&body) {
    xenithium::kernels::I2Profile profile;
    if (a.profile) xenithium::kernels::I2Profile::current = &profile;
    const double e0 = a.energy_file.empty() ? 0 : read_microjoules(a.energy_file), t0 = now_s();
    body();
    m.drain();
    const double dt = now_s() - t0;
    xenithium::kernels::I2Profile::current = nullptr;
    if (a.profile) print_profile(name, profile, steps ? steps : static_cast<int>((tokens + m.max_rows() - 1) / m.max_rows()), dt);
    std::printf("%s: %lld tokens in %.3f s = %.2f tok/s", name, static_cast<long long>(tokens), dt, static_cast<double>(tokens) / dt);
    if (steps) std::printf(", %.3f ms/step", 1000.0 * dt / steps);
    if (!a.energy_file.empty()) std::printf(", %.1f W", (read_microjoules(a.energy_file) - e0) * 1e-6 / dt);
    std::printf("\n");
    std::fflush(stdout);
  };
  int result = 0;
  for (const int64_t n : {int64_t{2048}, int64_t{16384}}) {
    if (a.profile && n != 2048) break;
    const std::vector<int32_t> p = prompt(n);
    m.reset();
    timed(n == 2048 ? "pp2048" : "pp16384", n, 0, [&] { prefill(m, p.data(), n); });
    if (n != 2048) continue;

    // Use the next corpus token as the anchor. Warm each graph at its timed
    // starting position, then overwrite the warm-up rows with the measured call.
    int32_t id = ids[static_cast<size_t>(n) % ids.size()];
    std::vector<int32_t> greedy(128);
    m.forward_retained(&id, 1, n, 1);
    int32_t warm_id;
    m.read_picks(1, &warm_id);
    timed("tg128 (after pp2048, T=1)", 128, 128, [&] {
      for (int i = 0; i < 128; ++i) {
        greedy[i] = id;
        m.forward_retained(&id, 1, n + i, 1);
        m.read_picks(1, &id);
      }
    });

    m.reset();
    prefill(m, p.data(), n);
    Taps taps;
    std::vector<int32_t> verify_picks(128);
    m.forward_retained(greedy.data(), 8, n, 8, &taps);
    m.read_picks(8, verify_picks.data());
    timed("verify128 (after pp2048, T=8)", 128, 16, [&] {
      for (int i = 0; i < 128; i += 8) {
        m.forward_retained(greedy.data() + i, 8, n + i, 8, &taps);
        m.read_picks(8, verify_picks.data() + i);
      }
    });
    for (int i = 0; i < 128; ++i) {
      const int32_t expected = i + 1 < 128 ? greedy[i + 1] : id;
      if (verify_picks[i] != expected) {
        std::fprintf(stderr, "verify128: at position %lld, T=8 picked %d and T=1 picked %d\n",
                     static_cast<long long>(n + i), verify_picks[i], expected);
        result = 2;
        break;
      }
    }
  }
  return result;
}

namespace ik = xenithium::arch::inkling2;

const char *quant_name(ik::DsparkBlockQuant q) { return q == ik::DsparkBlockQuant::Bf16 ? "BF16" : "Q8_0"; }
const char *head_name(ik::DsparkHeadMode h) { return h == ik::DsparkHeadMode::Screen ? "screen" : "exhaustive"; }

// The card's drafter against the host reference on the same taps: the first max_rows tokens of 3 corpus chunks, 7 drafts.
int run_verify_dspark(Model &m, const KldFile &kld) {
  const Model::DraftShare share = m.draft_share();
  sycl::queue &q = *static_cast<sycl::queue *>(share.queue);
  const ik::DsparkWeightsDesc w = ik::bind_dspark(m.pack(), share.host_head_q8, m.vocab());
  const int rows = m.max_rows(), prefixes = std::min(3, kld.chunks());
  const size_t E = static_cast<size_t>(m.pack().hidden());
  std::vector<std::array<std::vector<float>, 4>> taps(static_cast<size_t>(prefixes));
  std::vector<int32_t> anchors(static_cast<size_t>(prefixes));
  for (int c = 0; c < prefixes; ++c) {
    const std::span<const int32_t> toks = kld.tokens(c);
    m.reset();
    Taps t;
    m.forward(toks.data(), rows, 0, nullptr, 0, &t);
    const float *src[4] = {t.visit5, t.visit23, t.visit41, t.final_norm};
    for (int i = 0; i < 4; ++i) taps[static_cast<size_t>(c)][static_cast<size_t>(i)].assign(src[i], src[i] + static_cast<size_t>(rows) * E);
    anchors[static_cast<size_t>(c)] = toks[static_cast<size_t>(rows)];
  }
  int bad = 0;
  for (const ik::DsparkBlockQuant quant : {ik::DsparkBlockQuant::Bf16, ik::DsparkBlockQuant::Q8_0})
    for (const ik::DsparkHeadMode head : {ik::DsparkHeadMode::Exhaustive, ik::DsparkHeadMode::Screen}) {
      const ik::DsparkConfig cfg = ik::dspark_config(m, quant, head);
      ik::DsparkHostDrafter host;
      ik::DsparkDeviceDrafter dev;
      std::string err;
      const double t0 = now_s();
      if (!host.init(w, cfg, err) || !dev.init(q, w, ik::dspark_shared(share), cfg, err)) throw std::runtime_error(err);
      std::printf("dspark blocks %s head %s: init %.1f s, %.1f MiB on the card\n", quant_name(quant), head_name(head), now_s() - t0,
                  static_cast<double>(dev.device_bytes()) / (1 << 20));
      for (int c = 0; c < prefixes; ++c) {
        host.rollback(0);
        dev.rollback(0);
        const auto &tc = taps[static_cast<size_t>(c)];
        const float *const tp[4] = {tc[0].data(), tc[1].data(), tc[2].data(), tc[3].data()};
        const auto r = dev.verify_against_host(host, tp, rows, 0, anchors[static_cast<size_t>(c)], ik::ds::kMaxDrafts);
        const bool ok = r.err.empty() && r.n == ik::ds::kMaxDrafts && r.ids_equal == r.n;
        bad += !ok;
        std::printf("  chunk %d (%d rows, anchor %d): ids equal %d/%d, max |conf diff| %.3g, max h rel %.3g %s%s\n", c, rows,
                    anchors[static_cast<size_t>(c)], r.ids_equal, r.n, r.max_conf_diff, r.max_h_rel, ok ? "OK" : "MISMATCH ", r.err.c_str());
        std::fflush(stdout);
      }
    }
  std::printf("dspark verify: %d mismatches\n", bad);
  return bad ? 1 : 0;
}

// Prefill `p`, the taps of each chunk to `hook` (if any); the greedy pick of the last row.
int32_t prefill_pick(Model &m, const std::vector<int32_t> &p, ik::DraftHook *hook) {
  const int64_t n = static_cast<int64_t>(p.size());
  for (int64_t i = 0; i < n;) {
    const int t = static_cast<int>(std::min<int64_t>(m.max_rows(), n - i));
    Taps taps;
    m.forward_retained(p.data() + i, t, i, i + t == n ? 1 : 0, hook ? &taps : nullptr);
    if (hook) hook->commit(i, taps, t);
    i += t;
  }
  int32_t id;
  m.read_picks(1, &id);
  return id;
}

// Greedy speculative decoding with DSpark (7 drafts, the anchor + drafts verified in one window) against plain T = 1
// greedy decoding of the same prompt: the outputs must be equal token for token.
int run_bench_draft(const Args &a, Model &m, const KldFile &kld) {
  const std::string dir = (std::filesystem::temp_directory_path() / "inkling2-dspark-tokenizer").string();
  std::filesystem::create_directories(dir);
  ik::export_tokenizer_files(m.pack(), dir, false);
  xenithium::text::Tokenizer tok;
  std::string err;
  if (!tok.load(dir, err)) throw std::runtime_error(dir + ": " + err);
  auto chat = [&](const std::string &user) {
    return tok.encode("<|message_system|><|content_text|>Thinking effort level: 0<|end_message|><|message_user|><|content_text|>" + user +
                      "<|end_message|><|message_model|>");
  };
  const std::span<const int32_t> corpus = kld.tokens(0);
  std::vector<std::pair<const char *, std::vector<int32_t>>> prompts = {
      {"chat", chat("What are three practical tips for staying focused while working from home? Answer briefly.")},
      {"structured", chat("Return only JSON: a list of 5 objects with fields \"id\" (int), \"name\" (string), \"email\" (string) and "
                          "\"active\" (bool) for example users, then a Python function that validates one such object.")},
      {"prose", std::vector<int32_t>(corpus.begin(), corpus.begin() + 256)},
  };
  if (!a.draft_prompts.empty()) {
    prompts.clear();
    for (const char *name : {"conv", "struct", "prose"}) {
      std::ifstream f(a.draft_prompts + "/" + name + ".ids");
      std::vector<int32_t> ids;
      std::string id;
      while (std::getline(f, id, ',')) ids.push_back(static_cast<int32_t>(std::stol(id)));
      if (ids.empty()) throw std::runtime_error(a.draft_prompts + "/" + name + ".ids: no ids");
      prompts.emplace_back(name, std::move(ids));
    }
  }
  const int kTokens = a.draft_tokens;
  ik::DsparkHook hook(m, a.dspark_quant, a.dspark_head);
  std::printf("bench-draft: blocks %s, head %s, %d committed tokens per prompt, greedy\n", quant_name(a.dspark_quant), head_name(a.dspark_head), kTokens);
  auto energy = [&] { return a.energy_file.empty() ? 0.0 : read_microjoules(a.energy_file) * 1e-6; };
  ik::DsparkDepthPolicy policy;
  {
    // Record the T = 1 decode graph and the T = 2..8 verify graphs before the timed loops.
    const std::array<int32_t, 8> warm{};
    Taps taps;
    m.forward_retained(warm.data(), 1, 0, 1);
    for (int T = 1; T <= 8; ++T) m.forward_retained(warm.data(), T, 0, T, &taps);
    // the depth policy starts from measured verify times
    for (int T = 1; T <= 8; ++T) {
      const double t = now_s();
      m.forward_retained(warm.data(), T, 0, T, &taps);
      policy.observe_verify(T, now_s() - t);
    }
  }
  int result = 0;
  for (const auto &[name, p] : prompts) {
    const int64_t n = static_cast<int64_t>(p.size());
    // plain T = 1
    m.reset();
    std::vector<int32_t> plain{prefill_pick(m, p, nullptr)};
    double e0 = energy(), t0 = now_s();
    for (int i = 0; static_cast<int>(plain.size()) < kTokens; ++i) {
      int32_t id = plain.back();
      m.forward_retained(&id, 1, n + i, 1);
      m.read_picks(1, &id);
      plain.push_back(id);
    }
    const double plain_s = now_s() - t0, plain_j = energy() - e0;

    std::printf("%s: prompt %lld tokens. plain T=1: %.2f tok/s", name, static_cast<long long>(n), (kTokens - 1) / plain_s);
    if (!a.energy_file.empty()) std::printf(", %.1f W, %.3f J/tok", plain_j / plain_s, plain_j / (kTokens - 1));
    std::printf("\n");

    // drafted: 7 drafts each step, then the depth that DsparkDepthPolicy chooses from the drafts' confidences
    for (const bool adaptive : {false, true}) {
      m.reset();
      hook.reset();
      std::vector<int32_t> out{prefill_pick(m, p, &hook)};
      int64_t pos = n;
      int steps = 0, drafted = 0, accepted = 0;
      double draft_s = 0, verify_s = 0, peak_w = 0, win_t = now_s(), win_e = energy();
      e0 = energy(), t0 = now_s();
      while (static_cast<int>(out.size()) < kTokens) {
        const int32_t anchor = out.back();
        double t = now_s();
        std::vector<int32_t> d = hook.draft(anchor, pos, ik::ds::kMaxDrafts);
        const double dt_draft = now_s() - t;
        draft_s += dt_draft;
        const ik::DsparkDraftResult &dr = hook.last();
        if (adaptive) {
          policy.observe_draft(dt_draft);
          d.resize(static_cast<size_t>(policy.choose(dr.conf.data(), static_cast<int>(d.size()), kTokens - static_cast<int>(out.size()))));
        }
        std::array<int32_t, 8> window{}, y{};
        window[0] = anchor;
        std::copy(d.begin(), d.end(), window.begin() + 1);
        const int T = 1 + static_cast<int>(d.size());
        t = now_s();
        Taps taps;
        m.forward_retained(window.data(), T, pos, T, &taps);
        m.read_picks(T, y.data());
        const double dt_verify = now_s() - t;
        verify_s += dt_verify;
        int acc = 0;
        while (acc < static_cast<int>(d.size()) && d[static_cast<size_t>(acc)] == y[static_cast<size_t>(acc)]) ++acc;
        if (adaptive) {
          policy.observe_verify(T, dt_verify);
          policy.observe_accept(dr.conf.data(), static_cast<int>(d.size()), acc);
        }
        hook.commit(pos, taps, acc + 1);
        pos += acc + 1;
        for (int i = 0; i <= acc; ++i) out.push_back(y[static_cast<size_t>(i)]);
        ++steps, drafted += static_cast<int>(d.size()), accepted += acc;
        if (!a.energy_file.empty() && now_s() - win_t >= 0.05) {
          const double tn = now_s(), en = energy();
          peak_w = std::max(peak_w, (en - win_e) / (tn - win_t));
          win_t = tn, win_e = en;
        }
      }
      const double draft_wall = now_s() - t0, draft_j = energy() - e0;
      out.resize(kTokens);
      int first_diff = -1;
      for (int i = 0; i < kTokens && first_diff < 0; ++i)
        if (out[static_cast<size_t>(i)] != plain[static_cast<size_t>(i)]) first_diff = i;
      std::printf("  drafted (%s): %d steps, %.2f tokens/step, draft %.3f ms/step, verify %.3f ms/step, acceptance %.1f%% (%d of %d drafts), "
                  "%.2f committed tok/s (x%.2f)",
                  adaptive ? "adaptive depth" : "k=7", steps, static_cast<double>(kTokens - 1) / steps, 1e3 * draft_s / steps,
                  1e3 * verify_s / steps, 100.0 * accepted / std::max(1, drafted), accepted, drafted, (kTokens - 1) / draft_wall,
                  plain_s / draft_wall);
      if (!a.energy_file.empty())
        std::printf(", mean %.1f W, peak %.1f W (50 ms windows), %.3f J/tok", draft_j / draft_wall, peak_w, draft_j / (kTokens - 1));
      if (first_diff < 0) std::printf("\n  lossless: drafted output == plain T=1 output, %d tokens\n", kTokens);
      else {
        std::printf("\n  LOSSY: first difference at output token %d: drafted %d, plain %d\n", first_diff, out[static_cast<size_t>(first_diff)],
                    plain[static_cast<size_t>(first_diff)]);
        result = 2;
      }
    }
    std::fflush(stdout);
  }
  return result;
}

}  // namespace

int main(int argc, char **argv) {
  try {
    const Args a = parse(argc, argv);
    if (!a.make_model_dir.empty()) {
      xenithium::arch::inkling2::write_model_dir(a.model, a.make_model_dir);
      std::printf("%s: written. Serve it with blueshift-server --model %s\n", a.make_model_dir.c_str(), a.make_model_dir.c_str());
      return 0;
    }
    const KldFile kld = KldFile::open(a.kld_base);
    const std::unique_ptr<Model> m = Model::open(a.model, a.opt);
    if (kld.vocab() != m->vocab())
      throw std::runtime_error(a.kld_base + ": vocabulary " + std::to_string(kld.vocab()) + ", the model serves " + std::to_string(m->vocab()));
    if (a.compare_host > 0) return run_compare_host(a, *m, kld);
    if (a.verify_dspark) return run_verify_dspark(*m, kld);
    if (a.bench_draft) return run_bench_draft(a, *m, kld);
    if (a.bench) return run_bench(a, *m, kld);
    return run_kld(a, *m, kld);
  } catch (const std::exception &e) {
    std::fprintf(stderr, "blueshift-inkling2-quality: %s\n", e.what());
    return 1;
  }
}
