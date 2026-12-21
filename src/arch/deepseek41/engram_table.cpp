// Xenithium · deepseek41 n-gram table: row ids, IQ4_NL row decode, gathers by direct reads.
// The row ids follow llama.cpp's engram_hash (deepseek41.cpp) and the row decode its dequantize_row_iq4_nl.
// Derived from ggml (llama.cpp), MIT License, Copyright (c) 2023-2024 The ggml authors.
#include "xenithium/arch/deepseek41/engram_table.hpp"

#include "engram_table.hpp"

#include <fcntl.h>
#include <immintrin.h>
#include <sched.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <barrier>
#include <bit>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <latch>
#include <mutex>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>

#include "xenithium/kernels/tile/iq_tile.hpp"
#include "xenithium/util/env.hpp"
#include "xenithium/util/host_mem.hpp"
#include "xenithium/util/json.hpp"

namespace xenithium::arch::deepseek41 {

namespace {

constexpr const char *kTable = "per_layer_token_embd.weight";

int64_t now_ns() { return std::chrono::steady_clock::now().time_since_epoch().count(); }

uint16_t bf16_rne(float f) {
  uint32_t u;
  std::memcpy(&u, &f, 4);
  if ((u & 0x7fffffffu) > 0x7f800000u) return static_cast<uint16_t>((u >> 16) | 0x40u);
  return static_cast<uint16_t>((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

}  // namespace

EngramIds EngramIds::from_gguf(const model::GgufModel &g) {
  EngramIds e;
  const auto &layers = g.get_ints("deepseek41.ple.layers");
  const auto &mult = g.get_ints("deepseek41.ple.layer_multipliers");
  const auto &offs = g.get_ints("deepseek41.ple.head_offsets");
  const auto &primes = g.get_ints("deepseek41.ple.head_vocab_sizes");
  const auto &map = g.get_ints("deepseek41.engram.token_map");
  const int64_t pad_id = g.get_int("deepseek41.engram.pad_token_id");
  if (layers.size() != kEngramLayers || g.get_int("deepseek41.ple.ngram_size") != kEngramNgram ||
      g.get_int("deepseek41.ple.heads_per_ngram") != kEngramHeads ||
      g.get_int("deepseek41.embedding_length_per_layer_input") != kEngramHeadDim || mult.size() != e.mult.size() ||
      offs.size() != e.offset.size() || primes.size() != e.prime.size() || pad_id < 0 ||
      pad_id >= static_cast<int64_t>(map.size()))
    throw std::runtime_error("engram: the GGUF's ple / engram metadata does not match the DeepSeek-V4.1 layout");
  for (int i = 0; i < kEngramLayers; ++i) e.layers[i] = static_cast<int>(layers[i]);
  for (size_t i = 0; i < mult.size(); ++i) e.mult[i] = static_cast<uint64_t>(mult[i]);
  for (size_t i = 0; i < primes.size(); ++i) {
    if (primes[i] < 2 || offs[i] < 0 || offs[i] + primes[i] > INT32_MAX) throw std::runtime_error("engram: head bucket range out of range");
    e.prime[i] = static_cast<uint32_t>(primes[i]);
    e.offset[i] = static_cast<uint32_t>(offs[i]);
  }
  e.token_map.assign(map.begin(), map.end());
  e.pad = e.token_map[pad_id];
  return e;
}

EngramIds EngramIds::from_config(const std::string &model_dir) {
  std::ifstream f(model_dir + "/config.json");
  std::stringstream ss;
  ss << f.rdbuf();
  json::Value c;
  std::string err;
  if (!f || !json::parse(ss.str(), c, &err)) throw std::runtime_error("engram: " + model_dir + "/config.json: " + err);
  auto ints = [&](const char *k) {
    const json::Value *a = c.get_array(k);
    if (!a) throw std::runtime_error(std::string("engram: config.json has no ") + k);
    std::vector<int64_t> v;
    for (const auto &x : a->arr) v.push_back(static_cast<int64_t>(x.num));
    return v;
  };
  auto num = [&](const char *k) {
    const json::Value *x = c.get(k);
    if (!x || !x->is_number()) throw std::runtime_error(std::string("engram: config.json has no ") + k);
    return static_cast<int64_t>(x->num);
  };
  const auto layers = ints("engram_layers"), mult = ints("engram_multipliers"), offs = ints("engram_head_offsets"),
             sizes = ints("engram_head_sizes");
  const int64_t pad_id = num("engram_pad_id");
  if (layers.size() != kEngramLayers || num("engram_ngram") != kEngramNgram || num("engram_heads") != kEngramHeads ||
      num("engram_dim") != kEngramHeadDim || mult.size() != std::tuple_size<decltype(EngramIds::mult)>::value ||
      offs.size() != std::tuple_size<decltype(EngramIds::offset)>::value || sizes.size() != offs.size())
    throw std::runtime_error("engram: config.json engram_* does not match the DeepSeek-V4.1 layout");
  EngramIds e;
  for (int i = 0; i < kEngramLayers; ++i) e.layers[i] = static_cast<int>(layers[i]);
  for (size_t i = 0; i < mult.size(); ++i) e.mult[i] = static_cast<uint64_t>(mult[i]);
  for (size_t i = 0; i < offs.size(); ++i) {
    if (sizes[i] < 2 || offs[i] < 0 || offs[i] + sizes[i] > INT32_MAX) throw std::runtime_error("engram: head bucket range out of range");
    e.prime[i] = static_cast<uint32_t>(sizes[i]);
    e.offset[i] = static_cast<uint32_t>(offs[i]);
  }
  const json::Value *tm = c.get("engram_token_map");
  const std::string tm_path = model_dir + "/" + (tm && tm->is_string() ? tm->str : std::string("engram_token_map.bin"));
  std::ifstream t(tm_path, std::ios::binary | std::ios::ate);
  const auto bytes = static_cast<size_t>(t.tellg());
  if (!t || bytes % 4) throw std::runtime_error("engram: cannot read " + tm_path);
  e.token_map.resize(bytes / 4);
  t.seekg(0);
  t.read(reinterpret_cast<char *>(e.token_map.data()), static_cast<std::streamsize>(bytes));
  if (pad_id < 0 || pad_id >= static_cast<int64_t>(e.token_map.size())) throw std::runtime_error("engram: pad id out of the token map");
  e.pad = e.token_map[pad_id];
  return e;
}

// llama.cpp deepseek41.cpp engram_hash: shift 0 is the token itself. Once a shift is blocked (sequence start or a dead
// token), it and every longer shift take the pad id.
void EngramIds::ids(const int32_t *seq, int64_t pos, int64_t n, int64_t *out) const {
  const auto cid = [&](int32_t t) -> int64_t { return t < 0 || t >= static_cast<int32_t>(token_map.size()) ? -1 : token_map[t]; };
  for (int64_t i = 0; i < n; ++i) {
    const int64_t p = pos + i;
    uint64_t toks[kEngramNgram];
    bool blocked = false;
    for (int s = 0; s < kEngramNgram; ++s) {
      const int64_t c = p - s < 0 ? -1 : cid(seq[p - s]);
      blocked = blocked || c == -1;
      toks[s] = static_cast<uint64_t>(blocked ? pad : c);
    }
    for (int e = 0; e < kEngramLayers; ++e) {
      const uint64_t *m = mult.data() + e * kEngramNgram;
      const uint32_t *pr = prime.data() + e * kEngramCols;
      const uint32_t *of = offset.data() + e * kEngramCols;
      int64_t *o = out + i * kEngramRowsPerToken + e * kEngramCols;
      uint64_t rolling = toks[0] * m[0];
      for (int k = 1; k < kEngramNgram; ++k) {
        rolling ^= toks[k] * m[k];
        for (int h = 0; h < kEngramHeads; ++h) {
          const int col = (k - 1) * kEngramHeads + h;
          o[col] = static_cast<int64_t>(rolling % pr[col] + of[col]);
        }
      }
    }
  }
}

void engram_decode_row_f32(const uint8_t *row, float *out) {
  for (int b = 0; b < kEngramHeadDim / 32; ++b) {
    const uint8_t *blk = row + 18 * b;
    _Float16 dh;
    std::memcpy(&dh, blk, 2);
    const float d = static_cast<float>(dh);
    const uint8_t *qs = blk + 2;
    for (int j = 0; j < 16; ++j) {
      out[32 * b + j] = d * static_cast<float>(kernels::iq::kvalues_iq4nl[qs[j] & 0xf]);
      out[32 * b + j + 16] = d * static_cast<float>(kernels::iq::kvalues_iq4nl[qs[j] >> 4]);
    }
  }
}

void engram_decode_row_bf16(const uint8_t *row, uint16_t *out) {
  float f[kEngramHeadDim];
  engram_decode_row_f32(row, f);
  for (int i = 0; i < kEngramHeadDim; ++i) out[i] = bf16_rne(f[i]);
}

namespace {
const model::GgufTensor &table_tensor(const model::GgufModel &g) {
  const model::GgufTensor &t = g.at(kTable);
  if (t.type != model::GgmlType::iq4_nl || t.row_elems() != kEngramHeadDim || t.row_bytes() != kEngramRowBytes)
    throw std::runtime_error("engram: per_layer_token_embd.weight is not IQ4_NL rows of 256");
  return t;
}
}  // namespace

namespace engram {
namespace {

// One hardware thread per allowed physical core. Each worker faults in and
// keeps the same output tiles, so the two sockets use their own DRAM.
std::vector<int> cores() {
  cpu_set_t allowed;
  std::vector<int> cpus;
  std::set<std::string> seen;
  if (sched_getaffinity(0, sizeof allowed, &allowed) == 0) {
    for (int i = 0; i < CPU_SETSIZE && cpus.size() < 96; ++i) {
      if (!CPU_ISSET(i, &allowed)) continue;
      std::ifstream siblings("/sys/devices/system/cpu/cpu" + std::to_string(i) + "/topology/thread_siblings_list");
      std::string list;
      if (!(siblings >> list) || seen.insert(list).second) cpus.push_back(i);
    }
  }
  if (cpus.empty()) cpus.push_back(-1);
  return cpus;
}

// Reuse a widened 16-column vector over up to four tokens. Each output
// follows increasing k, independent of batch shape and worker count.
template <int M>
__attribute__((target("avx2,fma")))
void project(const int8_t *w, const float *x, const float *scale, float *y, int n) {
  __m256 lo[M], hi[M];
  for (int r = 0; r < M; ++r) lo[r] = hi[r] = _mm256_setzero_ps();
  for (int k = 0; k < width; ++k) {
    const auto *p = reinterpret_cast<const __m128i *>(w + k * tile);
    const __m128i bytes = _mm_loadu_si128(p);
    const __m256 a = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(bytes));
    const __m256 b = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(bytes, 8)));
    for (int r = 0; r < M; ++r) {
      const __m256 v = _mm256_set1_ps(x[r * width + k]);
      lo[r] = _mm256_fmadd_ps(v, a, lo[r]);
      hi[r] = _mm256_fmadd_ps(v, b, hi[r]);
    }
  }
  for (int r = 0; r < M; ++r) {
    _mm256_storeu_ps(y + r * n, _mm256_mul_ps(lo[r], _mm256_loadu_ps(scale)));
    _mm256_storeu_ps(y + r * n + 8, _mm256_mul_ps(hi[r], _mm256_loadu_ps(scale + 8)));
  }
}

struct TableStep final : Step {
  const uint8_t *mapped[2] = {nullptr, nullptr};
  std::vector<int> cpu_to_node;
  int64_t ids[max_rows * kEngramCols];
  std::vector<float> x, scales;
  std::unique_ptr<int8_t[]> weights;
  std::vector<std::thread> workers;
  std::atomic<int64_t> epoch{0};
  std::atomic<int> left{0};
  std::atomic<bool> pending{false};
  std::unique_ptr<std::barrier<>> gathered;

  int replica_slot_for_cpu(int cpu_id) const {
    if (!numa_dup || !mapped[1] || cpu_id < 0 || static_cast<size_t>(cpu_id) >= cpu_to_node.size()) return 0;
    return cpu_to_node[static_cast<size_t>(cpu_id)] == numa_node1 ? 1 : 0;
  }

  void wait() { pending.wait(true); }

  ~TableStep() override {
    wait();
    epoch.store(-1);
    epoch.notify_all();
    for (auto &t : workers) t.join();
  }

  void launch() {
    pending.store(true);
    left.store(static_cast<int>(workers.size()));
    ++epoch;
    epoch.notify_all();
  }

  void begin(const int64_t *all_ids, int nrows) override {
    wait();
    ++generation;
    rows = nrows;
    if (buffers) buffers->reset();
    if (!cpu) return;
    for (int r = 0; r < rows; ++r)
      std::copy_n(all_ids + r * kEngramRowsPerToken + kEngramCols, kEngramCols, ids + r * kEngramCols);
    if (!workers.empty()) launch();
  }

  void compute(int i, int count, int first, int end, int n, int replica_slot) {
    const uint8_t *local_mapped = mapped[replica_slot] ? mapped[replica_slot] : mapped[0];
    for (int j = i; j < rows * kEngramCols; j += count) {
      float *out = x.data() + j * kEngramHeadDim;
      engram_decode_row_f32(local_mapped + ids[j] * kEngramRowBytes, out);
      for (int h = 0; h < kEngramHeadDim; ++h)
        out[h] = std::bit_cast<float>(static_cast<uint32_t>(bf16_rne(out[h])) << 16);
    }
    gathered->arrive_and_wait();
    for (int c = first; c < end; c += tile) {
      const auto *w = weights.get() + c * width;
      const auto *scale = scales.data() + c;
      for (int r = 0; r < rows; r += 4) {
        const auto *src = x.data() + r * width;
        auto *dst = buffers->kv + r * n + c;
        switch (rows - r) {
          case 1: project<1>(w, src, scale, dst, n); break;
          case 2: project<2>(w, src, scale, dst, n); break;
          case 3: project<3>(w, src, scale, dst, n); break;
          default: project<4>(w, src, scale, dst, n); break;
        }
        if (buffers->kv_node1) {
          const int mr = std::min(4, rows - r);
          for (int rr = 0; rr < mr; ++rr)
            std::memcpy(buffers->kv_node1 + (r + rr) * n + c, dst + rr * n, tile * sizeof(float));
        }
      }
    }
    if (left.fetch_sub(1) == 1) {
      buffers->publish(rows);
      pending.store(false);
      pending.notify_one();
    }
  }

  void bind(const int8_t *packed, const float *scale, int n) override {
    const auto cpus = cores();
    const int count = std::min<int>(n / tile, cpus.size());
    weights = std::make_unique_for_overwrite<int8_t[]>(n * width);
    scales.assign(scale, scale + n);
    x.resize(max_rows * width);
    gathered = std::make_unique<std::barrier<>>(count);
    auto copied = std::make_shared<std::latch>(count);
    try {
      for (int i = 0; i < count; ++i) {
        const int rslot = replica_slot_for_cpu(cpus[i]);
        workers.emplace_back([this, i, count, cpu = cpus[i], rslot, n, packed, copied] {
          if (cpu >= 0) {
            cpu_set_t set;
            CPU_ZERO(&set);
            CPU_SET(cpu, &set);
            (void)sched_setaffinity(0, sizeof set, &set);
          }
          const int first = (n / tile * i / count) * tile;
          const int end = (n / tile * (i + 1) / count) * tile;
          for (int c = first; c < end; c += tile)
            for (int k = 0; k < width; k += 2) {
              const int8_t *p = packed + pair_offset(n, c, k);
              int8_t *out = weights.get() + c * width + k * tile;
              for (int j = 0; j < tile; ++j) {
                out[j] = p[j * 2];
                out[tile + j] = p[j * 2 + 1];
              }
            }
          copied->count_down();
          int64_t seen = 0;
          for (;;) {
            epoch.wait(seen);
            seen = epoch.load();
            if (seen < 0) return;
            compute(i, count, first, end, n, rslot);
          }
        });
      }
    } catch (...) {
      epoch.store(-1);
      epoch.notify_all();
      for (auto &t : workers) t.join();
      workers.clear();
      throw;
    }
    copied->wait();
    launch();
  }
};

std::mutex tables_mu;
std::unordered_map<const EngramTable *, std::shared_ptr<Step>> tables;

}  // namespace

std::shared_ptr<Step> make_step(const uint8_t *mapped, bool cpu) {
  return make_step(mapped, nullptr, 0, -1, {}, cpu);
}

std::shared_ptr<Step> make_step(const uint8_t *mapped_node0, const uint8_t *mapped_node1, int node0, int node1,
                                std::vector<int> cpu_to_node, bool cpu) {
  auto step = std::make_shared<TableStep>();
  step->mapped[0] = mapped_node0;
  step->mapped[1] = mapped_node1;
  step->numa_dup = (mapped_node0 != nullptr && mapped_node1 != nullptr && mapped_node1 != mapped_node0 && node1 >= 0);
  step->numa_node0 = node0;
  step->numa_node1 = node1;
  step->cpu_to_node = std::move(cpu_to_node);
  step->cpu = cpu && mapped_node0 && __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
  return step;
}

}  // namespace engram

std::vector<int> engram_parse_id_list(std::string_view text) {
  std::vector<int> out;
  size_t i = 0;
  while (i < text.size()) {
    while (i < text.size() && (text[i] == ' ' || text[i] == ',' || text[i] == '\n' || text[i] == '\r' || text[i] == '\t')) ++i;
    if (i >= text.size()) break;
    auto read_int = [&]() -> int {
      int v = 0;
      bool any = false;
      while (i < text.size() && text[i] >= '0' && text[i] <= '9') {
        v = v * 10 + (text[i] - '0');
        any = true;
        ++i;
      }
      return any ? v : -1;
    };
    const int lo = read_int();
    if (lo < 0) {
      while (i < text.size() && text[i] != ',') ++i;
      continue;
    }
    int hi = lo;
    if (i < text.size() && text[i] == '-') {
      ++i;
      const int parsed_hi = read_int();
      if (parsed_hi >= lo) hi = parsed_hi;
    }
    for (int id = lo; id <= hi && out.size() < 4096; ++id) out.push_back(id);
  }
  return out;
}

EngramNumaNodeInfo engram_parse_node_meminfo(int node, std::string_view text) {
  EngramNumaNodeInfo info;
  info.node = node;
  uint64_t mem_free = 0, inactive_file = 0, sreclaimable = 0;
  bool has_total = false, has_free = false;
  size_t pos = 0;
  while (pos < text.size()) {
    size_t eol = text.find('\n', pos);
    if (eol == std::string_view::npos) eol = text.size();
    const std::string_view line = text.substr(pos, eol - pos);
    pos = eol + 1;
    const size_t colon = line.find(':');
    if (colon == std::string_view::npos) continue;
    const std::string_view key = line.substr(0, colon);
    unsigned long long kb = 0;
    const std::string tail(line.substr(colon + 1));
    if (std::sscanf(tail.c_str(), " %llu kB", &kb) != 1) continue;
    const uint64_t bytes = static_cast<uint64_t>(kb) * 1024ull;
    if (key.find("MemTotal") != std::string_view::npos) info.total_bytes = bytes, has_total = true;
    else if (key.find("MemFree") != std::string_view::npos) mem_free = bytes, has_free = true;
    else if (key.find("Inactive(file)") != std::string_view::npos) inactive_file = bytes;
    else if (key.find("SReclaimable") != std::string_view::npos) sreclaimable = bytes;
  }
  if (has_total && has_free) {
    info.avail_bytes = mem_free + inactive_file + sreclaimable;
    if (info.avail_bytes > info.total_bytes) info.avail_bytes = info.total_bytes;
    info.ok = true;
  }
  return info;
}

EngramNumaTopology engram_detect_numa_topology() {
  EngramNumaTopology topo;
  auto read_text = [](const std::string &path) -> std::string {
    std::ifstream f(path);
    if (!f) return {};
    std::stringstream ss;
    ss << f.rdbuf();
    return ss.str();
  };
  topo.online_nodes = engram_parse_id_list(read_text("/sys/devices/system/node/online"));
  if (topo.online_nodes.empty()) {
    for (int n = 0; n < 8; ++n) {
      if (!read_text("/sys/devices/system/node/node" + std::to_string(n) + "/meminfo").empty()) topo.online_nodes.push_back(n);
    }
  }
  for (const int n : topo.online_nodes) {
    const auto cpus = engram_parse_id_list(read_text("/sys/devices/system/node/node" + std::to_string(n) + "/cpulist"));
    for (const int c : cpus) {
      if (c < 0 || c >= 4096) continue;
      if (static_cast<size_t>(c) >= topo.cpu_to_node.size()) topo.cpu_to_node.resize(static_cast<size_t>(c) + 1, -1);
      topo.cpu_to_node[static_cast<size_t>(c)] = n;
    }
  }
  if (!topo.online_nodes.empty()) {
    topo.node0 = engram_parse_node_meminfo(topo.online_nodes[0],
                                           read_text("/sys/devices/system/node/node" + std::to_string(topo.online_nodes[0]) + "/meminfo"));
  }
  if (topo.online_nodes.size() >= 2) {
    topo.node1 = engram_parse_node_meminfo(topo.online_nodes[1],
                                           read_text("/sys/devices/system/node/node" + std::to_string(topo.online_nodes[1]) + "/meminfo"));
  }
  return topo;
}

bool engram_should_numa_dup(uint64_t table_bytes, int online_nodes, uint64_t node1_avail_bytes, bool node1_ok,
                            int opt_numa_dup, std::optional<std::string_view> env_val) {
  if (table_bytes == 0 || online_nodes < 2) return false;
  if (opt_numa_dup == 0) return false;
  if (opt_numa_dup > 0) return true;
  if (env_val && !env_val->empty()) {
    if (*env_val == "0") return false;
    if (*env_val == "1") return true;
    if (*env_val != "auto") return false;
  }
  if (!node1_ok) return false;
  // Require Node 1 available RAM >= 2.5 * table_bytes without overflow.
  return static_cast<unsigned __int128>(node1_avail_bytes) * 2 >= static_cast<unsigned __int128>(table_bytes) * 5;
}

bool engram_should_prewarm(uint64_t table_bytes, uint64_t avail_bytes, bool avail_ok, int opt_prewarm,
                           std::optional<std::string_view> env_val) {
  if (opt_prewarm == 0) return false;
  if (opt_prewarm > 0) return true;
  if (env_val && !env_val->empty()) return *env_val != "0";
  if (!avail_ok || avail_bytes <= kEngramPrewarmHeadroomBytes) return false;
  return avail_bytes - kEngramPrewarmHeadroomBytes > table_bytes;
}

EngramTable::EngramTable(const model::GgufModel &g, Options opt)
    : EngramTable(EngramIds::from_gguf(g), g.shards().at(table_tensor(g).shard).path, table_tensor(g).offset, table_tensor(g).rows(), opt) {}

EngramTable::EngramTable(EngramIds ids, const std::string &table_path, uint64_t offset, int64_t rows, Options opt)
    : ids_(std::move(ids)), opt_(opt), table_rows_(rows) {
  const int64_t last = static_cast<int64_t>(ids_.offset.back()) + ids_.prime.back();
  if (last > rows) throw std::runtime_error("engram: the head offsets reach past the table's rows");
  reader_ = std::make_unique<model::RowReader>(std::vector<model::RowReader::Segment>{{table_path, offset, rows}}, kEngramRowBytes, 1, opt.direct);
  if (opt.cache_bytes >= 2 * sizeof(Slot)) {  // at least 2 slots: bits >= 1 keeps shift_ below 64
    int bits = 0;
    while ((sizeof(Slot) << (bits + 1)) <= opt.cache_bytes) ++bits;
    cache_.resize(size_t{1} << bits);
    shift_ = 64 - bits;
  }
  const EngramNumaTopology topo = engram_detect_numa_topology();
  cpu_to_node_ = topo.cpu_to_node;
  if (!topo.online_nodes.empty()) numa_dup_.node0 = topo.online_nodes[0];
  if (topo.online_nodes.size() >= 2) numa_dup_.node1 = topo.online_nodes[1];

  const uint64_t table_bytes = static_cast<uint64_t>(rows) * kEngramRowBytes;
  const util::HostMem hm = util::host_mem();
  const auto env_val = util::env_text("XEN_ENGRAM_PREWARM");
  if (engram_should_prewarm(table_bytes, hm.available, hm.ok, opt.prewarm, env_val)) {
    const auto numa_env = util::env_text("XEN_ENGRAM_NUMA_DUP");
    const bool want_numa = engram_should_numa_dup(table_bytes, topo.node_count(), topo.node1.avail_bytes, topo.node1.ok,
                                                  opt.numa_dup, numa_env);
    if (!want_numa || !try_prewarm_numa_dup(table_path, offset, rows, topo)) {
      prewarm_table(table_path, offset, rows);
      numa_rows_[0] = mapped_rows_;
      numa_rows_[1] = mapped_rows_;
    }
  } else if (table_bytes >= (1ull << 30)) {
    std::fprintf(stderr, "engram prewarm: skipped (table %.2f GiB, available %.1f GiB, need > table + 64 GiB or XEN_ENGRAM_PREWARM=1)\n",
                 static_cast<double>(table_bytes) / static_cast<double>(1ull << 30),
                 hm.ok ? static_cast<double>(hm.available) / static_cast<double>(1ull << 30) : 0.0);
  }
}

EngramTable::~EngramTable() {
  {
    std::lock_guard lock(engram::tables_mu);
    engram::tables.erase(this);
  }
  for (int s = 0; s < 2; ++s) {
    if (numa_base_[s] && numa_len_) ::munmap(numa_base_[s], numa_len_);
    numa_base_[s] = nullptr;
    numa_rows_[s] = nullptr;
  }
  if (mapped_base_ && mapped_len_) ::munmap(const_cast<uint8_t *>(mapped_base_), mapped_len_);
  if (cached_fd_ >= 0) ::close(cached_fd_);
}

int EngramTable::current_cpu_numa_node() const {
#if defined(__linux__)
  const int cpu = ::sched_getcpu();
  if (cpu >= 0 && static_cast<size_t>(cpu) < cpu_to_node_.size() && cpu_to_node_[static_cast<size_t>(cpu)] >= 0)
    return cpu_to_node_[static_cast<size_t>(cpu)];
#endif
  return numa_dup_.node0;
}

const uint8_t *EngramTable::table_for_node(int numa_node) const {
  if (numa_dup_.active && numa_rows_[1] && numa_node == numa_dup_.node1) return numa_rows_[1];
  return mapped_rows_;
}

const uint8_t *EngramTable::table_for_rank(int rank, int cards) const {
  if (numa_dup_.active && numa_rows_[1] && engram_rank_numa_slot(rank, cards) == 1) return numa_rows_[1];
  return mapped_rows_;
}

const uint8_t *EngramTable::table_for_current_cpu() const {
  return table_for_node(current_cpu_numa_node());
}

bool EngramTable::try_prewarm_numa_dup(const std::string &table_path, uint64_t offset, int64_t rows,
                                       const EngramNumaTopology &topo) {
  if (rows <= 0 || topo.online_nodes.size() < 2) return false;
  const uint64_t table_bytes = static_cast<uint64_t>(rows) * kEngramRowBytes;
  const int fd = ::open(table_path.c_str(), O_RDONLY | O_CLOEXEC);
  if (fd < 0) return false;
  struct stat st{};
  if (::fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || static_cast<uint64_t>(st.st_size) < offset + table_bytes) {
    ::close(fd);
    return false;
  }
  const long ps = ::sysconf(_SC_PAGESIZE);
  const uint64_t page = ps > 0 ? static_cast<uint64_t>(ps) : 4096ull;
  const size_t alloc_len = static_cast<size_t>((table_bytes + page - 1) & ~(page - 1));
  const int n0 = topo.online_nodes[0], n1 = topo.online_nodes[1];

  void *p0 = ::mmap(nullptr, alloc_len, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  void *p1 = p0 != MAP_FAILED ? ::mmap(nullptr, alloc_len, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0) : MAP_FAILED;
  auto cleanup = [&] {
    if (p0 && p0 != MAP_FAILED) ::munmap(p0, alloc_len);
    if (p1 && p1 != MAP_FAILED) ::munmap(p1, alloc_len);
    ::close(fd);
  };
  if (p0 == MAP_FAILED || p1 == MAP_FAILED) {
    cleanup();
    return false;
  }
#ifdef MADV_HUGEPAGE
  if (alloc_len >= (4ull << 20)) {
    (void)::madvise(p0, alloc_len, MADV_HUGEPAGE);
    (void)::madvise(p1, alloc_len, MADV_HUGEPAGE);
  }
#endif
  if (!engram::bind_numa_node(p0, alloc_len, n0, 0u) || !engram::bind_numa_node(p1, alloc_len, n1, 0u)) {
    std::fprintf(stderr, "engram numa-dup: MPOL_BIND to nodes %d/%d unavailable (%s), falling back to single copy\n",
                 n0, n1, std::strerror(errno));
    cleanup();
    return false;
  }

  const auto t0 = std::chrono::steady_clock::now();
  const size_t hw = std::thread::hardware_concurrency();
  const size_t max_threads = std::min<size_t>(16, std::max<size_t>(1, hw / 4));
  const size_t nthreads = table_bytes < (16ull << 20) ? 1 : max_threads;
  constexpr size_t kWindow = 16u << 20;
  std::atomic<bool> io_ok{true};

  auto pread_full = [&](int f, uint8_t *dst, size_t len, uint64_t off) -> bool {
    size_t done = 0;
    while (done < len) {
      const ssize_t got = ::pread(f, dst + done, len - done, static_cast<off_t>(off + done));
      if (got < 0) {
        if (errno == EINTR) continue;
        return false;
      }
      if (got == 0) return false;
      done += static_cast<size_t>(got);
    }
    return true;
  };

  auto worker = [&](size_t tid) {
    const uint64_t b0 = (table_bytes * tid / nthreads) & ~(page - 1);
    const uint64_t b1 = tid + 1 == nthreads ? table_bytes : ((table_bytes * (tid + 1) / nthreads) & ~(page - 1));
    uint8_t *d0 = static_cast<uint8_t *>(p0);
    uint8_t *d1 = static_cast<uint8_t *>(p1);
    for (uint64_t off = b0; off < b1 && io_ok.load(std::memory_order_relaxed); off += kWindow) {
      const size_t len = static_cast<size_t>(std::min<uint64_t>(kWindow, b1 - off));
      const uint64_t next = off + len;
      if (next < b1) {
        const size_t nlen = static_cast<size_t>(std::min<uint64_t>(kWindow, b1 - next));
        (void)::posix_fadvise(fd, static_cast<off_t>(offset + next), static_cast<off_t>(nlen), POSIX_FADV_WILLNEED);
      }
      if (!pread_full(fd, d0 + off, len, offset + off)) {
        io_ok.store(false, std::memory_order_relaxed);
        return;
      }
      std::memcpy(d1 + off, d0 + off, len);
      // Release the file page cache so Linux keeps 2x RAM (Node 0 + Node 1), not 3x.
      (void)::posix_fadvise(fd, static_cast<off_t>(offset + off), static_cast<off_t>(len), POSIX_FADV_DONTNEED);
    }
  };

  if (nthreads == 1) {
    worker(0);
  } else {
    std::vector<std::thread> pool;
    pool.reserve(nthreads);
    for (size_t t = 0; t < nthreads; ++t) pool.emplace_back(worker, t);
    for (auto &th : pool) th.join();
  }
  ::close(fd);

  if (!io_ok.load()) {
    ::munmap(p0, alloc_len);
    ::munmap(p1, alloc_len);
    return false;
  }

  (void)::mprotect(p0, alloc_len, PROT_READ);
  (void)::mprotect(p1, alloc_len, PROT_READ);
  (void)::madvise(p0, alloc_len, MADV_RANDOM);
  (void)::madvise(p1, alloc_len, MADV_RANDOM);

  numa_base_[0] = p0;
  numa_base_[1] = p1;
  numa_rows_[0] = static_cast<const uint8_t *>(p0);
  numa_rows_[1] = static_cast<const uint8_t *>(p1);
  numa_len_ = alloc_len;
  mapped_rows_ = numa_rows_[0];

  const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  prewarm_ = PrewarmStats{true, table_bytes, sec, 100.0, nthreads};
  numa_dup_ = NumaDupStats{true, n0, n1, table_bytes, sec, nthreads};
  if (table_bytes >= (1ull << 30)) {
    std::fprintf(stderr, "engram numa-dup: 2x %.2f GiB bound to NUMA nodes %d and %d in %.2fs (%zu threads, MPOL_BIND, read-only)\n",
                 static_cast<double>(table_bytes) / static_cast<double>(1ull << 30), n0, n1, sec, nthreads);
  } else {
    std::fprintf(stderr, "engram numa-dup: 2x %.2f MiB bound to NUMA nodes %d and %d in %.3fs (%zu threads, MPOL_BIND, read-only)\n",
                 static_cast<double>(table_bytes) / static_cast<double>(1ull << 20), n0, n1, sec, nthreads);
  }
  return true;
}

void EngramTable::prewarm_table(const std::string &table_path, uint64_t offset, int64_t rows) {
  if (rows <= 0) return;
  const uint64_t table_bytes = static_cast<uint64_t>(rows) * kEngramRowBytes;
  const int fd = ::open(table_path.c_str(), O_RDONLY | O_CLOEXEC);
  if (fd < 0) {
    std::fprintf(stderr, "engram prewarm: open %s failed (%s); keeping O_DIRECT\n", table_path.c_str(), std::strerror(errno));
    return;
  }
  struct stat st{};
  if (::fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || static_cast<uint64_t>(st.st_size) < offset + table_bytes) {
    ::close(fd);
    return;
  }
  const long ps = ::sysconf(_SC_PAGESIZE);
  const uint64_t page = ps > 0 ? static_cast<uint64_t>(ps) : 4096ull;
  const uint64_t map_off = offset & ~(page - 1);
  const uint64_t delta = offset - map_off;
  const size_t map_len = static_cast<size_t>(delta + table_bytes);
  // Read-only shared page-cache mapping, never mlock: Linux can reclaim cleanly under memory pressure.
  void *p = ::mmap(nullptr, map_len, PROT_READ, MAP_SHARED, fd, static_cast<off_t>(map_off));
  if (p == MAP_FAILED) {
    std::fprintf(stderr, "engram prewarm: mmap %.2f GiB failed (%s); keeping O_DIRECT\n",
                 static_cast<double>(table_bytes) / static_cast<double>(1ull << 30), std::strerror(errno));
    ::close(fd);
    return;
  }
  cached_fd_ = fd;
  mapped_base_ = static_cast<const uint8_t *>(p);
  mapped_rows_ = mapped_base_ + delta;
  mapped_len_ = map_len;

  const auto t0 = std::chrono::steady_clock::now();
  const size_t hw = std::thread::hardware_concurrency();
  const size_t max_threads = std::min<size_t>(8, std::max<size_t>(1, hw / 4));
  const size_t nthreads = table_bytes < (16ull << 20) ? 1 : max_threads;
  constexpr size_t kWindow = 16u << 20;  // 16 MiB posix_fadvise(WILLNEED) + sequential touch window
  const size_t total_pages = (map_len + page - 1) / page;
  std::atomic<uint64_t> touch_sink{0};

  auto worker = [&](size_t tid) {
    const size_t p0 = total_pages * tid / nthreads;
    const size_t p1 = total_pages * (tid + 1) / nthreads;
    const size_t b0 = p0 * page;
    const size_t b1 = std::min<size_t>(p1 * page, map_len);
    uint64_t acc = 0;
    for (size_t off = b0; off < b1; off += kWindow) {
      const size_t len = std::min<size_t>(kWindow, b1 - off);
      (void)::posix_fadvise(fd, static_cast<off_t>(map_off + off), static_cast<off_t>(len), POSIX_FADV_WILLNEED);
      const size_t next = off + len;
      if (next < b1) {
        const size_t nlen = std::min<size_t>(kWindow, b1 - next);
        (void)::posix_fadvise(fd, static_cast<off_t>(map_off + next), static_cast<off_t>(nlen), POSIX_FADV_WILLNEED);
      }
      for (size_t q = off; q < off + len; q += page) acc += mapped_base_[q];
    }
    touch_sink.fetch_xor(acc, std::memory_order_relaxed);
  };

  if (nthreads == 1) {
    worker(0);
  } else {
    std::vector<std::thread> pool;
    pool.reserve(nthreads);
    for (size_t t = 0; t < nthreads; ++t) pool.emplace_back(worker, t);
    for (auto &th : pool) th.join();
  }
  (void)touch_sink.load(std::memory_order_relaxed);
  (void)::madvise(const_cast<uint8_t *>(mapped_base_), mapped_len_, MADV_RANDOM);

  // Sample page residency via mincore (all pages for <= 4096 pages, else 4096 strided probes).
  size_t probed = 0, resident = 0;
  if (total_pages <= 4096) {
    std::vector<unsigned char> vec(total_pages, 0);
    if (::mincore(const_cast<uint8_t *>(mapped_base_), mapped_len_, vec.data()) == 0) {
      probed = total_pages;
      for (unsigned char v : vec) resident += (v & 1u);
    }
  } else {
    constexpr size_t kSamples = 4096;
    for (size_t s = 0; s < kSamples; ++s) {
      const size_t pg = (s * (total_pages - 1)) / (kSamples - 1);
      unsigned char v = 0;
      if (::mincore(const_cast<uint8_t *>(mapped_base_ + pg * page), page, &v) == 0) {
        ++probed;
        resident += (v & 1u);
      }
    }
  }

  const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  const double res_pct = probed ? 100.0 * static_cast<double>(resident) / static_cast<double>(probed) : 0.0;
  prewarm_ = PrewarmStats{true, table_bytes, sec, res_pct, nthreads};
  if (table_bytes >= (1ull << 30)) {
    std::fprintf(stderr, "engram prewarm: %.2f GiB warmed in %.2fs (%.1f%% resident, %zu threads, page-cache mmap, no mlock)\n",
                 static_cast<double>(table_bytes) / static_cast<double>(1ull << 30), sec, res_pct, nthreads);
  } else {
    std::fprintf(stderr, "engram prewarm: %.2f MiB warmed in %.3fs (%.1f%% resident, %zu threads, page-cache mmap, no mlock)\n",
                 static_cast<double>(table_bytes) / static_cast<double>(1ull << 20), sec, res_pct, nthreads);
  }
}

void EngramTable::start(const int64_t *ids, int64_t n, int numa_node) {
  engram::current.reset();
  t0_ns_ = now_ns();
  job_ids_ = ids;
  job_n_ = n;
  job_numa_node_ = numa_node >= 0 ? numa_node : current_cpu_numa_node();
  miss_ids_.clear();
  miss_pos_.clear();
  const int64_t rows = n * kEngramRowsPerToken;
  for (int64_t i = 0; i < rows; ++i) {
    if (mapped_rows_ && (ids[i] < 0 || ids[i] >= table_rows_))
      throw std::runtime_error("engram: row id " + std::to_string(ids[i]) + " out of range");
    const Slot *s = cache_slot(ids[i]);
    if (s && s->id == ids[i]) continue;
    miss_ids_.push_back(ids[i]);
    miss_pos_.push_back(i);
  }
  hits_ += rows - static_cast<int64_t>(miss_ids_.size());
  reads_ += static_cast<int64_t>(miss_ids_.size());
  if (n > 0 && n <= engram::max_rows && ids_.layers[0] == 1 && ids_.layers[1] == 14) {
    std::shared_ptr<engram::Step> step;
    {
      std::lock_guard lock(engram::tables_mu);
      auto &entry = engram::tables[this];
      if (!entry) {
        entry = engram::make_step(mapped_rows_, numa_dup_.active ? numa_rows_[1] : nullptr, numa_dup_.node0,
                                  numa_dup_.node1, cpu_to_node_, util::env_is_one("XEN_ENGRAM_CPU_ASYNC"));
      }
      step = entry;
    }
    step->begin(ids, static_cast<int>(n));
    engram::current = step;
    engram::generation = step->generation;
  }
  if (mapped_rows_) return;
  drive_reads_ += static_cast<int64_t>(miss_ids_.size());
  miss_rows_.resize(miss_ids_.size() * kEngramRowBytes);
  reader_->start(miss_ids_.data(), miss_ids_.size(), miss_rows_.data());
}

void EngramTable::finish(uint16_t *e, int numa_node) {
  if (!mapped_rows_) reader_->finish();
  const double ms = static_cast<double>(now_ns() - t0_ns_) * 1e-6;
  if (ms > opt_.slow_ms) {
    ++slow_;
    std::fprintf(stderr, "engram: %lld rows (%zu from the drive) took %.1f ms (slow gather %lld)\n",
                 static_cast<long long>(job_n_ * kEngramRowsPerToken), mapped_rows_ ? size_t{0} : miss_ids_.size(), ms,
                 static_cast<long long>(slow_));
  }
  const int eff_node = numa_node >= 0 ? numa_node : (job_numa_node_ >= 0 ? job_numa_node_ : current_cpu_numa_node());
  const uint8_t *local_rows = table_for_node(eff_node);
  // Hits first: a miss's cache insert below can take the slot of a hit of this job.
  const int64_t rows = job_n_ * kEngramRowsPerToken;
  std::vector<uint8_t> hit(static_cast<size_t>(rows), 1);
  for (const int64_t i : miss_pos_) hit[i] = 0;
  for (int64_t i = 0; i < rows; ++i)
    if (hit[i]) engram_decode_row_bf16(cache_slot(job_ids_[i])->row, e + i * kEngramHeadDim);
  for (size_t k = 0; k < miss_ids_.size(); ++k) {
    const uint8_t *row = local_rows ? (local_rows + static_cast<size_t>(miss_ids_[k]) * kEngramRowBytes)
                                    : (miss_rows_.data() + k * kEngramRowBytes);
    engram_decode_row_bf16(row, e + miss_pos_[k] * kEngramHeadDim);
    if (Slot *s = cache_slot(miss_ids_[k])) {
      s->id = miss_ids_[k];
      std::memcpy(s->row, row, kEngramRowBytes);
    }
  }
}

}  // namespace xenithium::arch::deepseek41
