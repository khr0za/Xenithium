// Xenithium · blueshift-xchg-replay: replays recorded decode routes through model::Placement, the policy of the live
// expert exchange, with a copy limit and a delay, and prints the share of the picks that go to experts in VRAM. Host
// only, no card.
//
// Input: DIR/meta.json {"prompts": [{"id": .., "n_prompt": .., "n_gen": ..}, ...]} and DIR/<id>.routes.i16, int16
// little-endian [n_prompt + n_gen][layers][topk] expert ids, the prompt tokens first. Only the decode tokens are
// replayed. The model shape and the expert sizes come from the command line.
//
// For each prompt, the start placement holds the experts with the most decode picks per byte in the other prompts, while
// they fit in --hot-bytes. The same counts seed the scores (--prior-reads reads per layer). After each decode token, one
// round with at most `limit` exchanges. An exchange chosen after token t is in the tables from token t + 1 + delay: until
// then the leaving expert stays in VRAM and the entering one stays cold, and neither may take part in another exchange.
//
// GLM-5.3-Flash: --layers 42 --experts 288 --topk 8 --expert-bytes 7536640,8:9830400,9:8781824,41:8781824
//                --hot-bytes <the hot budget of both cards>
// DeepSeek-V4.1-Flash: --layers 40 --experts 384 --topk 6 --hot-bytes <budget> --expert-bytes 8028160,
//   7:8540160,8:8540160,10:9461760,11:8949760,12:8949760,15:8949760,17:9687040,18:9461760,19:9687040,22:9461760,
//   23:9871360,24:8949760,25:9461760,26:9871360,27:9687040,28:9461760,29:8949760,31:8949760,32:8949760,33:9871360,
//   34:9687040,35:9687040,36:8949760,37:8949760,38:10199040,39:10608640 (one line, no spaces)
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "xenithium/model/placement.hpp"
#include "xenithium/util/json.hpp"

namespace {

using xenithium::model::Placement;
using xenithium::model::PlacementOptions;

struct Prompt {
  std::string id;
  std::vector<int16_t> decode;  // [tokens][layers][topk]
};

struct Stats {
  double all = 0, first64 = 0, last_half = 0, swaps_per_token = 0;
};

std::string read_file(const std::string &path) {
  std::ifstream f(path, std::ios::binary);
  if (!f) throw std::runtime_error("cannot open " + path);
  return std::string(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
}

std::vector<int> parse_ints(const std::string &s) {
  std::vector<int> v;
  std::stringstream ss(s);
  for (std::string t; std::getline(ss, t, ',');) v.push_back(std::stoi(t));
  return v;
}

// "B[,SLOT:B...]": B for every layer, then the layers with another size
std::vector<double> parse_bytes(const std::string &s, int layers) {
  std::vector<double> b(static_cast<size_t>(layers), 1.0);
  std::stringstream ss(s);
  bool first = true;
  for (std::string t; std::getline(ss, t, ','); first = false) {
    const size_t c = t.find(':');
    if (c == std::string::npos) {
      if (!first) throw std::invalid_argument("--expert-bytes: only the first value has no SLOT:");
      std::fill(b.begin(), b.end(), std::stod(t));
    } else {
      const int m = std::stoi(t.substr(0, c));
      if (m < 0 || m >= layers) throw std::invalid_argument("--expert-bytes: slot out of range");
      b[static_cast<size_t>(m)] = std::stod(t.substr(c + 1));
    }
  }
  return b;
}

std::vector<Prompt> load(const std::string &dir, int L, int E, int K) {
  xenithium::json::Value meta;
  std::string err;
  if (!xenithium::json::parse(read_file(dir + "/meta.json"), meta, &err)) throw std::runtime_error("meta.json: " + err);
  const auto *ps = meta.get_array("prompts");
  if (!ps) throw std::runtime_error("meta.json: no prompts");
  std::vector<Prompt> out;
  for (const auto &p : ps->arr) {
    Prompt q;
    q.id = *p.get_string("id");
    const size_t n_prompt = static_cast<size_t>(p.get("n_prompt")->num), n_gen = static_cast<size_t>(p.get("n_gen")->num);
    const size_t per_token = static_cast<size_t>(L) * static_cast<size_t>(K);
    const std::string raw = read_file(dir + "/" + q.id + ".routes.i16");
    if (raw.size() != (n_prompt + n_gen) * per_token * sizeof(int16_t))
      throw std::runtime_error(q.id + ": the file size does not match n_prompt + n_gen, --layers and --topk");
    q.decode.resize(n_gen * per_token);
    std::copy_n(raw.data() + n_prompt * per_token * sizeof(int16_t), q.decode.size() * sizeof(int16_t),
                reinterpret_cast<char *>(q.decode.data()));
    for (int16_t e : q.decode)
      if (e < 0 || e >= E) throw std::runtime_error(q.id + ": expert id out of range");
    out.push_back(std::move(q));
  }
  return out;
}

// counts per (layer, expert) of the decode picks
void count(const Prompt &p, int L, int E, int K, std::vector<double> &c) {
  for (size_t i = 0; i < p.decode.size(); ++i)
    c[(i / static_cast<size_t>(K)) % static_cast<size_t>(L) * static_cast<size_t>(E) + static_cast<size_t>(p.decode[i])] += 1.0;
}

// the most picks per byte first (ties: lower index), while they fit
std::vector<uint8_t> hot_set(const std::vector<double> &rank, const std::vector<double> &bytes, int E, double budget) {
  std::vector<size_t> order(rank.size());
  std::iota(order.begin(), order.end(), size_t{0});
  auto per_byte = [&](size_t j) { return rank[j] / bytes[j / static_cast<size_t>(E)]; };
  std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) { return per_byte(a) > per_byte(b); });
  std::vector<uint8_t> hot(rank.size(), 0);
  double used = 0;
  for (size_t j : order) {
    used += bytes[j / static_cast<size_t>(E)];
    if (used > budget) break;
    hot[j] = 1;
  }
  return hot;
}

struct Pending {
  int ready, layer, out, in;
};

Stats replay(const Prompt &p, int L, int E, int K, const std::vector<uint8_t> &start, const std::vector<double> &prior,
             const PlacementOptions &o, double prior_reads, int delay) {
  Placement pl(L, E, start, &prior, o, prior_reads);
  std::vector<uint8_t> tables = start, no_enter(start.size()), no_leave(start.size());
  std::vector<Pending> flight;
  const size_t per_token = static_cast<size_t>(L) * static_cast<size_t>(K);
  const int T = static_cast<int>(p.decode.size() / per_token);
  std::vector<double> hits(static_cast<size_t>(T), 0.0);
  int64_t swaps = 0;
  for (int t = 0; t < T; ++t) {
    for (const Pending &f : flight)
      if (f.ready <= t) {
        tables[static_cast<size_t>(f.layer) * E + f.out] = 0;
        tables[static_cast<size_t>(f.layer) * E + f.in] = 1;
      }
    flight.erase(std::remove_if(flight.begin(), flight.end(), [&](const Pending &f) { return f.ready <= t; }), flight.end());
    const int16_t *ids = p.decode.data() + static_cast<size_t>(t) * per_token;
    for (int l = 0; l < L; ++l) {
      int32_t row[256];
      for (int k = 0; k < K; ++k) {
        row[k] = ids[l * K + k];
        hits[static_cast<size_t>(t)] += tables[static_cast<size_t>(l) * E + row[k]];
      }
      pl.add(l, row, K);
    }
    std::fill(no_enter.begin(), no_enter.end(), uint8_t{0});
    std::fill(no_leave.begin(), no_leave.end(), uint8_t{0});
    for (const Pending &f : flight) {
      no_enter[static_cast<size_t>(f.layer) * E + f.out] = 1;
      no_leave[static_cast<size_t>(f.layer) * E + f.in] = 1;
    }
    for (const Placement::Swap &w : pl.round(&no_enter, &no_leave)) flight.push_back({t + 1 + delay, w.layer, w.hot, w.cold});
    swaps = pl.swaps();
  }
  const double picks = static_cast<double>(per_token);
  const int h = T / 2;
  Stats s;
  s.all = std::accumulate(hits.begin(), hits.end(), 0.0) / (T * picks);
  s.first64 = std::accumulate(hits.begin(), hits.begin() + std::min(64, T), 0.0) / (std::min(64, T) * picks);
  s.last_half = std::accumulate(hits.begin() + h, hits.end(), 0.0) / ((T - h) * picks);
  s.swaps_per_token = static_cast<double>(swaps) / T;
  return s;
}

int usage() {
  std::fprintf(stderr,
               "usage: blueshift-xchg-replay --dir DIR --layers L --experts E --topk K --hot-bytes N\n"
               "         [--expert-bytes B[,SLOT:B...]] [--limits 0,1,2,4] [--delay 2] [--half-life 64] [--prior-reads R]\n"
               "  --prior-reads: the prior's reads per layer (default 64 x topk = 64 tokens of picks)\n");
  return 2;
}

}  // namespace

int main(int argc, char **argv) {
  std::string dir, bytes_arg = "1", limits_arg = "0,1,2,4";
  int L = 0, E = 0, K = 0, delay = 2;
  double hot_bytes = 0, half_life = 64, prior_reads = -1;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    if (i + 1 >= argc) return usage();
    const std::string v = argv[++i];
    if (a == "--dir") dir = v;
    else if (a == "--layers") L = std::stoi(v);
    else if (a == "--experts") E = std::stoi(v);
    else if (a == "--topk") K = std::stoi(v);
    else if (a == "--hot-bytes") hot_bytes = std::stod(v);
    else if (a == "--expert-bytes") bytes_arg = v;
    else if (a == "--limits") limits_arg = v;
    else if (a == "--delay") delay = std::stoi(v);
    else if (a == "--half-life") half_life = std::stod(v);
    else if (a == "--prior-reads") prior_reads = std::stod(v);
    else return usage();
  }
  if (dir.empty() || L < 1 || E < 1 || K < 1 || K > 256 || hot_bytes <= 0 || delay < 0) return usage();
  if (prior_reads < 0) prior_reads = 64.0 * K;
  try {
    const std::vector<double> bytes = parse_bytes(bytes_arg, L);
    const std::vector<Prompt> ps = load(dir, L, E, K);
    if (ps.size() < 2) throw std::runtime_error("need 2 or more prompts (the start rank comes from the others)");
    const size_t LE = static_cast<size_t>(L) * static_cast<size_t>(E);
    std::printf("replay %s: %zu prompts, %d layers x %d experts, top-%d, delay %d, half-life %g, prior %g reads/layer\n",
                dir.c_str(), ps.size(), L, E, K, delay, half_life, prior_reads);
    std::printf("limit | hit all | first 64 | last half | exchanges/token | per prompt (all)\n");
    for (int limit : parse_ints(limits_arg)) {
      const PlacementOptions o = PlacementOptions::per_step(limit, half_life);
      Stats mean;
      std::string each;
      for (size_t k = 0; k < ps.size(); ++k) {
        std::vector<double> rank(LE, 0.0);
        for (size_t j = 0; j < ps.size(); ++j)
          if (j != k) count(ps[j], L, E, K, rank);
        const Stats s = replay(ps[k], L, E, K, hot_set(rank, bytes, E, hot_bytes), rank, o, prior_reads, delay);
        mean.all += s.all / ps.size(), mean.first64 += s.first64 / ps.size(), mean.last_half += s.last_half / ps.size();
        mean.swaps_per_token += s.swaps_per_token / ps.size();
        char buf[64];
        std::snprintf(buf, sizeof buf, " %s %.4f", ps[k].id.c_str(), s.all);
        each += buf;
      }
      std::printf("%5d | %7.4f | %8.4f | %9.4f | %15.2f |%s\n", limit, mean.all, mean.first64, mean.last_half,
                  mean.swaps_per_token, each.c_str());
    }
  } catch (const std::exception &e) {
    std::fprintf(stderr, "xchg-replay: %s\n", e.what());
    return 1;
  }
  return 0;
}
