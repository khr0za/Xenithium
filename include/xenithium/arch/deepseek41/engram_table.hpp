// Xenithium · DeepSeek-V4.1 n-gram table ("Engram") on the host.
// The table `per_layer_token_embd.weight` (IQ4_NL, 768,022,850 rows of 256 values = 144 B) stays on the drive. For each
// token, 48 rows: 2 table layers (1, 14) x n-gram orders 2, 3, 4 x 8 heads (llama.cpp deepseek41.cpp engram_hash).
// The rows are read with direct reads (model::RowReader direct): table pages must not push the cold experts out of the
// page cache. A cache of raw rows in RAM (key = row id) keeps repeated n-grams off the drive.
#pragma once

#include <array>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "xenithium/model/gguf.hpp"
#include "xenithium/model/row_reader.hpp"

namespace xenithium::arch::deepseek41 {

inline constexpr int kEngramLayers = 2;             // table layers, in model order (layers 1 and 14)
inline constexpr int kEngramNgram = 4;              // orders 2..4 from the token and its 3 previous tokens
inline constexpr int kEngramHeads = 8;              // heads for each order
inline constexpr int kEngramCols = (kEngramNgram - 1) * kEngramHeads;  // 24 rows for each table layer
inline constexpr int kEngramRowsPerToken = kEngramLayers * kEngramCols;  // 48
inline constexpr int kEngramHeadDim = 256;
inline constexpr int kEngramDim = kEngramCols * kEngramHeadDim;  // 6144 values for each table layer
inline constexpr size_t kEngramRowBytes = 144;                  // 8 IQ4_NL blocks of 18 B
inline constexpr uint64_t kEngramPrewarmHeadroomBytes = 64ull << 30;  // 64 GiB host RAM headroom for auto page-cache pre-warm

// Auto-enables page-cache pre-warm when opt_prewarm / XEN_ENGRAM_PREWARM allows it and host RAM exceeds table_bytes + 64 GiB.
bool engram_should_prewarm(uint64_t table_bytes, uint64_t avail_bytes, bool avail_ok, int opt_prewarm,
                           std::optional<std::string_view> env_val);

struct EngramNumaNodeInfo {
  int node = -1;
  uint64_t total_bytes = 0;
  uint64_t avail_bytes = 0;  // MemFree + Inactive(file) + SReclaimable
  bool ok = false;
};

struct EngramNumaTopology {
  std::vector<int> online_nodes;
  std::vector<int> cpu_to_node;  // Linux CPU id -> NUMA node id (-1 if unknown)
  EngramNumaNodeInfo node0, node1;
  int node_count() const { return static_cast<int>(online_nodes.size()); }
};

// Pure sysfs parsers and Linux NUMA topology detector for 2x Engram RAM duplication.
std::vector<int> engram_parse_id_list(std::string_view text);
EngramNumaNodeInfo engram_parse_node_meminfo(int node, std::string_view text);
EngramNumaTopology engram_detect_numa_topology();

// Auto-enables 2x NUMA RAM duplication on 2-socket hosts when Node 1 has >= 2.5x table_bytes free,
// or when forced via XEN_ENGRAM_NUMA_DUP=1 / opt_numa_dup=1. Single-socket hosts always return false (0 extra RAM).
bool engram_should_numa_dup(uint64_t table_bytes, int online_nodes, uint64_t node1_avail_bytes, bool node1_ok,
                            int opt_numa_dup, std::optional<std::string_view> env_val);

// Maps GPU card rank to socket slot (0 for cards 0..3 or <=4 cards, 1 for cards 4..7 on 2-socket TP8 hosts).
inline constexpr int engram_rank_numa_slot(int rank, int cards = 8) { return (cards > 4 && rank >= 4) ? 1 : 0; }

// The token ids -> table row ids, with the constants of the GGUF metadata (deepseek41.ple.*, deepseek41.engram.*).
struct EngramIds {
  std::vector<int32_t> token_map;  // vocabulary id -> n-gram id (< 0: dead)
  int64_t pad = 0;                 // token_map[engram.pad_token_id]
  std::array<int, kEngramLayers> layers{};
  std::array<uint64_t, kEngramLayers * kEngramNgram> mult{};
  std::array<uint32_t, kEngramLayers * kEngramCols> prime{}, offset{};

  static EngramIds from_gguf(const model::GgufModel &g);
  // From a Xenithium model folder (xenithium-bake gguf-pack-ds41): config.json engram_* and engram_token_map.bin (int32).
  static EngramIds from_config(const std::string &model_dir);
  // Row ids [n][48] of positions pos .. pos + n - 1 of one sequence. seq[0 .. pos + n) are its tokens from position 0.
  // Order in a token's 48: table layer, then order 2..4, then head (llama.cpp's engram_ids-<layer> column order).
  void ids(const int32_t *seq, int64_t pos, int64_t n, int64_t *out) const;
};

// IQ4_NL row (144 B) -> 256 floats, as llama.cpp's dequantize_row_iq4_nl.
void engram_decode_row_f32(const uint8_t *row, float *out);
// The same, rounded to nearest-even bf16 bits.
void engram_decode_row_bf16(const uint8_t *row, uint16_t *out);

class EngramTable {
 public:
  struct Options {
    bool direct = true;               // O_DIRECT reads (false: through the page cache, for tests only)
    size_t cache_bytes = 256u << 20;  // raw-row cache; 0 = off
    double slow_ms = 20.0;            // a gather above this time is counted and logged
    int prewarm = -1;                 // -1 = auto / XEN_ENGRAM_PREWARM, 0 = off, 1 = on
    int numa_dup = -1;                // -1 = auto / XEN_ENGRAM_NUMA_DUP, 0 = off, 1 = on
  };
  struct PrewarmStats {
    bool active = false;
    uint64_t bytes = 0;
    double seconds = 0.0;
    double resident_pct = 0.0;
    size_t threads = 0;
  };
  struct NumaDupStats {
    bool active = false;
    int node0 = 0;
    int node1 = -1;
    uint64_t replica_bytes = 0;
    double seconds = 0.0;
    size_t threads = 0;
  };
  // g: the model's GGUF set (shard 1 has the metadata, the Engram file holds per_layer_token_embd.weight).
  EngramTable(const model::GgufModel &g, Options opt);
  explicit EngramTable(const model::GgufModel &g) : EngramTable(g, Options{}) {}
  // The table file, the file offset of row 0 and the row count (the model folder's native/XIQ.json "engram" entry).
  EngramTable(EngramIds ids, const std::string &table_path, uint64_t offset, int64_t rows, Options opt);
  EngramTable(const EngramTable &) = delete;
  EngramTable &operator=(const EngramTable &) = delete;
  ~EngramTable();

  const EngramIds &hash() const { return ids_; }
  void ids(const int32_t *seq, int64_t pos, int64_t n, int64_t *out) const { ids_.ids(seq, pos, n, out); }

  // Rows ids [n][48] -> bf16 bits [n][2][6144]. start() queues the drive reads of the rows that are not in the
  // cache; finish() waits for them and decodes. ids must stay valid until finish() returns. One job at a time.
  // Optional numa_node (-1 = detect current CPU's NUMA node) selects the local replica when 2x NUMA dup is active.
  void start(const int64_t *ids, int64_t n = 1, int numa_node = -1);
  void finish(uint16_t *e, int numa_node = -1);
  void gather(const int64_t *ids, int64_t n, uint16_t *e, int numa_node = -1) {
    start(ids, n, numa_node);
    finish(e, numa_node);
  }

  model::RowReader &reader() { return *reader_; }
  bool prewarmed() const { return mapped_rows_ != nullptr; }
  const PrewarmStats &prewarm_stats() const { return prewarm_; }
  bool numa_duplicated() const { return numa_dup_.active; }
  const NumaDupStats &numa_dup_stats() const { return numa_dup_; }
  const uint8_t *table_for_node(int numa_node) const;
  const uint8_t *table_for_rank(int rank, int cards = 8) const;
  const uint8_t *table_for_current_cpu() const;
  int current_cpu_numa_node() const;
  int64_t slow_gathers() const { return slow_; }
  int64_t cache_hits() const { return hits_; }
  int64_t rows_read() const { return reads_; }
  int64_t drive_reads() const { return drive_reads_; }

 private:
  void prewarm_table(const std::string &table_path, uint64_t offset, int64_t rows);
  bool try_prewarm_numa_dup(const std::string &table_path, uint64_t offset, int64_t rows, const EngramNumaTopology &topo);

  struct Slot {
    int64_t id = -1;
    uint8_t row[kEngramRowBytes];
  };
  Slot *cache_slot(int64_t id) { return cache_.empty() ? nullptr : &cache_[(static_cast<uint64_t>(id) * 0x9E3779B97F4A7C15ull) >> shift_]; }

  EngramIds ids_;
  Options opt_;
  std::unique_ptr<model::RowReader> reader_;
  int cached_fd_ = -1;
  const uint8_t *mapped_base_ = nullptr;
  const uint8_t *mapped_rows_ = nullptr;
  size_t mapped_len_ = 0;
  void *numa_base_[2] = {nullptr, nullptr};
  const uint8_t *numa_rows_[2] = {nullptr, nullptr};
  size_t numa_len_ = 0;
  std::vector<int> cpu_to_node_;
  int64_t table_rows_ = 0;
  PrewarmStats prewarm_;
  NumaDupStats numa_dup_;
  std::vector<Slot> cache_;  // direct-mapped
  int shift_ = 64;

  // current job
  const int64_t *job_ids_ = nullptr;
  int64_t job_n_ = 0;
  int job_numa_node_ = -1;
  std::vector<int64_t> miss_ids_;
  std::vector<int64_t> miss_pos_;  // index into job_ids_ of each miss
  std::vector<uint8_t> miss_rows_;
  int64_t t0_ns_ = 0;
  int64_t slow_ = 0, hits_ = 0, reads_ = 0, drive_reads_ = 0;
};

}  // namespace xenithium::arch::deepseek41
