// Host gate for the DeepSeek-V4.1 n-gram table: the hash constants from the GGUF, the IQ4_NL row decode
// against gguf-py (tests/data/engram/iq4nl_rows.bin, written by gguf-py's dequantize from the real table), direct reads
// against page-cache reads of the same rows (4 KiB border rows, the last row), the row cache, and the ids against
// llama.cpp's engram_ids-<layer> dumps when a golden set is given. The synthetic read test always runs.
//   XEN_DS_GGUF     shard 1 of a DeepSeek-V4.1-Flash GGUF (required for the comparisons)
//   XEN_DS_PACK     a Xenithium model folder (gguf-pack-ds41): its engram_* config gives the same ids (optional)
//   XEN_DS_ROWS     the gguf-py rows file (default: tests/data/engram/iq4nl_rows.bin in the source tree)
//   XEN_DS_GOLDEN   llama.cpp dump folder with INDEX.json, all stages (optional)
//   XEN_DS_GOLDEN_IDS  llama.cpp dump folder with ids and rows only, e.g. 4 texts x ~200 tokens (optional)
#include <sys/stat.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <future>
#include <memory>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#include "xenithium/arch/deepseek41/engram_table.hpp"
#include "xenithium/kernels/embed/engram_ref.hpp"
#include "xenithium/model/gguf.hpp"
#include "xenithium/util/json.hpp"

namespace {
namespace ds = xenithium::arch::deepseek41;
using xenithium::model::GgufModel;

int g_failures = 0;
void expect(bool ok, const std::string &what) {
  std::printf("[%s] %s\n", ok ? "PASS" : "FAIL", what.c_str());
  if (!ok) ++g_failures;
}
bool exists(const std::string &p) {
  struct stat st{};
  return ::stat(p.c_str(), &st) == 0;
}
std::string env_or(const char *k, const char *d) {
  const char *v = std::getenv(k);
  return v && *v ? v : d;
}

uint16_t bf16_rne(float f) {
  uint32_t u;
  std::memcpy(&u, &f, 4);
  return static_cast<uint16_t>((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

struct ExpectedRow {
  int64_t id;
  std::vector<float> v;
};
std::vector<ExpectedRow> load_expected(const std::string &path) {
  std::ifstream f(path, std::ios::binary);
  uint32_t n = 0;
  f.read(reinterpret_cast<char *>(&n), 4);
  std::vector<ExpectedRow> rows(n);
  for (auto &r : rows) {
    r.v.resize(ds::kEngramHeadDim);
    f.read(reinterpret_cast<char *>(&r.id), 8);
    f.read(reinterpret_cast<char *>(r.v.data()), ds::kEngramHeadDim * 4);
  }
  if (!f) rows.clear();
  return rows;
}

void test_ids_shape(const ds::EngramIds &h) {
  expect(h.layers[0] == 1 && h.layers[1] == 14, "table layers are 1 and 14");
  // A sequence start: positions 0..3 of one sequence. Position 0 has the pad id in shifts 1..3, so its order-3 and order-4
  // values differ from order 2 only by pad terms; every id is inside its head's bucket range.
  const std::vector<int32_t> seq{0, 5000, 70000, 123, 9};
  std::vector<int64_t> ids(seq.size() * ds::kEngramRowsPerToken);
  h.ids(seq.data(), 0, static_cast<int64_t>(seq.size()), ids.data());
  bool in_range = true;
  for (size_t t = 0; t < seq.size(); ++t)
    for (int c = 0; c < ds::kEngramRowsPerToken; ++c) {
      const int64_t id = ids[t * ds::kEngramRowsPerToken + c];
      in_range = in_range && id >= h.offset[c] && id < static_cast<int64_t>(h.offset[c]) + h.prime[c];
    }
  expect(in_range, "each id is inside its head's bucket range");
  // ids of position p do not depend on tokens before p - 3
  std::vector<int32_t> seq2 = seq;
  seq2[0] = 777;
  std::vector<int64_t> ids2(ids.size());
  h.ids(seq2.data(), 0, static_cast<int64_t>(seq2.size()), ids2.data());
  expect(std::equal(ids.begin() + 4 * ds::kEngramRowsPerToken, ids.end(), ids2.begin() + 4 * ds::kEngramRowsPerToken) &&
             !std::equal(ids.begin() + 3 * ds::kEngramRowsPerToken, ids.begin() + 4 * ds::kEngramRowsPerToken, ids2.begin() + 3 * ds::kEngramRowsPerToken),
         "position 4 uses tokens 1..4 only, position 3 uses token 0");
  // one call over a span equals one call for each position
  std::vector<int64_t> one(ds::kEngramRowsPerToken);
  h.ids(seq.data(), 2, 1, one.data());
  expect(std::equal(one.begin(), one.end(), ids.begin() + 2 * ds::kEngramRowsPerToken), "ids(pos, 1) equals the span call");
}

void test_rows(const GgufModel &g, const std::string &expected_path) {
  const auto rows = load_expected(expected_path);
  expect(!rows.empty(), "read " + expected_path);
  if (rows.empty()) return;
  ds::EngramTable direct(g), cached(g, ds::EngramTable::Options{false, 0, 20.0});
  std::vector<int64_t> ids;
  for (const auto &r : rows) ids.push_back(r.id);
  std::vector<uint8_t> a(ids.size() * ds::kEngramRowBytes), b(a.size());
  direct.reader().gather(ids.data(), ids.size(), a.data());
  cached.reader().gather(ids.data(), ids.size(), b.data());
  expect(direct.reader().direct() && a == b, "direct reads equal page-cache reads (" + std::to_string(ids.size()) + " rows, border and last rows)");
  int bad_f32 = 0, bad_bf16 = 0;
  for (size_t k = 0; k < rows.size(); ++k) {
    float f[ds::kEngramHeadDim];
    uint16_t h[ds::kEngramHeadDim];
    ds::engram_decode_row_f32(a.data() + k * ds::kEngramRowBytes, f);
    ds::engram_decode_row_bf16(a.data() + k * ds::kEngramRowBytes, h);
    for (int i = 0; i < ds::kEngramHeadDim; ++i) {
      bad_f32 += std::memcmp(&f[i], &rows[k].v[i], 4) != 0;
      bad_bf16 += h[i] != bf16_rne(rows[k].v[i]);
    }
  }
  expect(bad_f32 == 0, "IQ4_NL decode equals gguf-py bit for bit (" + std::to_string(bad_f32) + " different values)");
  expect(bad_bf16 == 0, "bf16 rows are the round-to-nearest-even of gguf-py's values");
}

// Match the group's worker-to-step handoff with a full chunk and one tail token.
void test_group_reads() {
  std::unique_ptr<FILE, decltype(&std::fclose)> file(std::tmpfile(), std::fclose);
  std::vector<uint8_t> raw(64 * ds::kEngramRowBytes);
  for (size_t i = 0; i < raw.size(); i += 18) {
    raw[i + 1] = 0x3c;  // d = 1
    for (size_t j = 2; j < 18; ++j) raw[i + j] = static_cast<uint8_t>(i / 18 + j);
  }
  if (!file || std::fwrite(raw.data(), 1, raw.size(), file.get()) != raw.size() || std::fflush(file.get())) {
    expect(false, "create synthetic Engram table");
    return;
  }
  const std::string path = "/proc/self/fd/" + std::to_string(fileno(file.get()));
  ds::EngramTable table(ds::EngramIds{}, path, 0, 64, {false, 1u << 16, 1000.});
  std::vector<int64_t> ids(33 * ds::kEngramRowsPerToken);
  std::vector<uint16_t> rows(ids.size() * ds::kEngramHeadDim), expected(rows.size());
  for (size_t i = 0; i < ids.size(); ++i) {
    ids[i] = (i * 19) % 64;
    ds::engram_decode_row_bf16(raw.data() + ids[i] * ds::kEngramRowBytes, expected.data() + i * ds::kEngramHeadDim);
  }
  auto group = std::async(std::launch::async, [&] {
    table.start(ids.data(), 32);
    table.finish(rows.data());
  });
  group.get();
  constexpr size_t tail = 32 * ds::kEngramRowsPerToken;
  table.start(ids.data() + tail, 1);
  table.finish(rows.data() + tail * ds::kEngramHeadDim);
  expect(rows == expected && table.cache_hits() > 0, "Engram group reads and next-step cache hits match the IQ4_NL rows");
}

void test_prewarm() {
  // Decision logic: auto requires avail > table + 64 GiB; env and Options::prewarm override cleanly.
  constexpr uint64_t kGiB = 1ull << 30;
  constexpr uint64_t kTab107 = 107ull * kGiB;
  expect(ds::engram_should_prewarm(kTab107, 970ull * kGiB, true, -1, std::nullopt),
         "prewarm auto ON when 970 GiB available > 107 GiB + 64 GiB");
  expect(!ds::engram_should_prewarm(kTab107, 171ull * kGiB, true, -1, std::nullopt),
         "prewarm auto OFF at exact 107 + 64 GiB boundary");
  expect(ds::engram_should_prewarm(kTab107, 171ull * kGiB + 1, true, -1, std::nullopt),
         "prewarm auto ON just above 107 + 64 GiB headroom");
  expect(!ds::engram_should_prewarm(kTab107, 970ull * kGiB, true, -1, std::string_view("0")),
         "XEN_ENGRAM_PREWARM=0 disables prewarm even with 970 GiB free");
  expect(ds::engram_should_prewarm(kTab107, 32ull * kGiB, true, -1, std::string_view("1")),
         "XEN_ENGRAM_PREWARM=1 forces prewarm on");
  expect(!ds::engram_should_prewarm(kTab107, 970ull * kGiB, false, -1, std::nullopt),
         "prewarm auto OFF when MemAvailable is unreadable");
  expect(!ds::engram_should_prewarm(kTab107, 970ull * kGiB, true, 0, std::string_view("1")),
         "Options::prewarm=0 disables prewarm");
  expect(ds::engram_should_prewarm(kTab107, 0, false, 1, std::string_view("0")),
         "Options::prewarm=1 enables prewarm");

  // Non-page-aligned offset (32 B, as in GGUF shards): prewarmed page-cache mmap must match non-prewarmed bit-for-bit.
  constexpr uint64_t kOff = 32;
  constexpr int64_t kRows = 200;
  std::unique_ptr<FILE, decltype(&std::fclose)> file(std::tmpfile(), std::fclose);
  std::vector<uint8_t> raw(kOff + static_cast<size_t>(kRows) * ds::kEngramRowBytes, 0x5a);
  for (int64_t r = 0; r < kRows; ++r) {
    uint8_t *dst = raw.data() + kOff + static_cast<size_t>(r) * ds::kEngramRowBytes;
    for (int b = 0; b < ds::kEngramHeadDim / 32; ++b) {
      dst[18 * b + 0] = static_cast<uint8_t>((r + b) & 0xff);
      dst[18 * b + 1] = 0x3c;
      for (int j = 2; j < 18; ++j) dst[18 * b + j] = static_cast<uint8_t>((r * 13 + b * 7 + j) & 0xff);
    }
  }
  if (!file || std::fwrite(raw.data(), 1, raw.size(), file.get()) != raw.size() || std::fflush(file.get())) {
    expect(false, "create synthetic non-page-aligned Engram shard");
    return;
  }
  const std::string path = "/proc/self/fd/" + std::to_string(fileno(file.get()));
  ds::EngramTable warm(ds::EngramIds{}, path, kOff, kRows, {false, 0, 1000.0, 1});
  ds::EngramTable cold(ds::EngramIds{}, path, kOff, kRows, {false, 0, 1000.0, 0});
  expect(warm.prewarmed() && warm.prewarm_stats().active && warm.prewarm_stats().bytes == static_cast<uint64_t>(kRows) * ds::kEngramRowBytes &&
             warm.prewarm_stats().resident_pct >= 99.0 && !cold.prewarmed(),
         "Engram prewarm maps table with non-page-aligned offset and reports resident pages");
  std::vector<int64_t> ids(4 * ds::kEngramRowsPerToken);
  for (size_t i = 0; i < ids.size(); ++i) ids[i] = static_cast<int64_t>((i * 37 + 11) % kRows);
  std::vector<uint16_t> out_w(ids.size() * ds::kEngramHeadDim), out_c(out_w.size());
  warm.gather(ids.data(), 4, out_w.data());
  cold.gather(ids.data(), 4, out_c.data());
  expect(out_w == out_c && warm.drive_reads() == 0 && cold.drive_reads() == static_cast<int64_t>(ids.size()),
         "prewarmed Engram gather matches non-prewarmed bit-for-bit with zero drive reads");
}

void test_cache(const GgufModel &g) {
  ds::EngramTable t(g, ds::EngramTable::Options{true, 16u << 20, 20.0});
  std::mt19937 rng(3);
  std::vector<int32_t> seq(64);
  for (auto &x : seq) x = static_cast<int32_t>(rng() % 120000);
  std::vector<int64_t> ids(seq.size() * ds::kEngramRowsPerToken);
  t.ids(seq.data(), 0, static_cast<int64_t>(seq.size()), ids.data());
  std::vector<uint16_t> e1(ids.size() * ds::kEngramHeadDim), e2(e1.size()), e3(e1.size());
  t.gather(ids.data(), static_cast<int64_t>(seq.size()), e1.data());
  const int64_t read1 = t.rows_read();
  t.gather(ids.data(), static_cast<int64_t>(seq.size()), e2.data());
  ds::EngramTable nocache(g, ds::EngramTable::Options{true, 0, 20.0});
  nocache.gather(ids.data(), static_cast<int64_t>(seq.size()), e3.data());
  expect(e1 == e2 && e1 == e3, "the cache gives the rows of the drive");
  expect(t.rows_read() - read1 < read1 / 10, "a repeat gather reads from the cache (" + std::to_string(t.rows_read() - read1) + " of " +
                                                std::to_string(ids.size()) + " rows read again)");
}

// ---- llama.cpp golden data (e.g. 24 prompt + 8 generated tokens) ----------------------------------------------------------
std::vector<char> read_file(const std::string &path) {
  std::ifstream in(path, std::ios::binary);
  return std::vector<char>(std::istreambuf_iterator<char>(in), {});
}
template <typename T>
std::vector<T> golden(const xenithium::json::Value &index, const std::string &dir, const std::string &name, int layer) {
  for (const auto &f : index.get_array("files")->arr)
    if (*f.get_string("name") == name && static_cast<int>(f.get("layer")->num) == layer) {
      const auto b = read_file(dir + "/" + *f.get_string("file"));
      std::vector<T> v(b.size() / sizeof(T));
      std::memcpy(v.data(), b.data(), v.size() * sizeof(T));
      return v;
    }
  return {};
}

// The ids and rows equal llama.cpp's; the host reference of the add on llama.cpp's own kv and streams gives its
// engram_out (teacher-forced: checks the semantics of engram_ref_add, the device block is checked against it).
// dir: a dump of all stages, or of ids and rows only (e.g. 4 texts of about 200 tokens, special tokens). Empty: skipped.
void test_golden(const GgufModel &g, const ds::EngramIds &h, const std::string &dir) {
  if (dir.empty()) {
    std::printf("[SKIP] golden comparison: no folder given\n");
    return;
  }
  std::ifstream ji(dir + "/INDEX.json");
  if (!ji) {
    std::printf("[SKIP] golden comparison: no %s/INDEX.json\n", dir.c_str());
    return;
  }
  std::stringstream ss;
  ss << ji.rdbuf();
  xenithium::json::Value index;
  std::string err;
  if (!xenithium::json::parse(ss.str(), index, &err)) {
    expect(false, "INDEX.json parses: " + err);
    return;
  }
  std::vector<int32_t> seq;
  for (const auto &t : index.get_array("token_ids")->arr) seq.push_back(static_cast<int32_t>(t.num));
  const int64_t T = static_cast<int64_t>(seq.size());
  std::vector<int64_t> ids(T * ds::kEngramRowsPerToken);
  h.ids(seq.data(), 0, T, ids.data());
  ds::EngramTable tab(g, ds::EngramTable::Options{true, 0, 20.0});
  constexpr int H = 5120, S = 4, KV = 5 * H;
  for (int e = 0; e < ds::kEngramLayers; ++e) {
    const int L = h.layers[e];
    const std::string tag = "layer " + std::to_string(L) + ", " + std::to_string(T) + " tokens";
    const auto gid = golden<int32_t>(index, dir, "engram_ids", L);
    const auto grows = golden<float>(index, dir, "engram_rows", L);
    const auto gkv = golden<float>(index, dir, "engram_kv", L);
    const auto gx = golden<float>(index, dir, "l_out", L - 1);
    const auto gout = golden<float>(index, dir, "engram_out", L);
    const auto ggate = golden<float>(index, dir, "engram_gate", L);
    if (gid.size() != static_cast<size_t>(T * ds::kEngramCols) || grows.size() != static_cast<size_t>(T * ds::kEngramDim)) {
      expect(false, tag + ": golden engram_ids and engram_rows with the expected sizes in " + dir);
      continue;
    }
    const bool stages = gkv.size() == static_cast<size_t>(T * KV) && gx.size() == static_cast<size_t>(T * S * H) && gout.size() == gx.size() &&
                        ggate.size() == static_cast<size_t>(T * S);
    int bad_id = 0;
    std::vector<int64_t> mine(T * ds::kEngramCols);
    for (int64_t t = 0; t < T; ++t)
      for (int c = 0; c < ds::kEngramCols; ++c) {
        mine[t * ds::kEngramCols + c] = ids[t * ds::kEngramRowsPerToken + e * ds::kEngramCols + c];
        bad_id += mine[t * ds::kEngramCols + c] != gid[t * ds::kEngramCols + c];
      }
    expect(bad_id == 0, tag + ": ids equal llama.cpp's engram_ids (" + std::to_string(bad_id) + " different)");
    std::vector<uint8_t> raw(mine.size() * ds::kEngramRowBytes);
    tab.reader().gather(mine.data(), mine.size(), raw.data());
    int bad_row = 0;
    for (size_t r = 0; r < mine.size(); ++r) {
      float f[ds::kEngramHeadDim];
      ds::engram_decode_row_f32(raw.data() + r * ds::kEngramRowBytes, f);
      bad_row += std::memcmp(f, grows.data() + r * ds::kEngramHeadDim, sizeof f) != 0;
    }
    expect(bad_row == 0, tag + ": rows equal llama.cpp's engram_rows bit for bit (" + std::to_string(bad_row) + " rows different)");
    if (!stages) continue;
    std::vector<float> gate(static_cast<size_t>(S) * H);
    g.read_rows_f32(g.at("blk." + std::to_string(L) + ".engram_gate.weight"), 0, S, gate.data());
    double worst = 0, worst_g = 0;
    for (int64_t t = 0; t < T; ++t) {
      std::vector<double> x(gx.begin() + t * S * H, gx.begin() + (t + 1) * S * H);
      double gv[S];
      const float *kv = gkv.data() + t * KV;
      xenithium::kernels::engram_ref_add(H, S, kv, kv + S * H, gate.data(), 1e-20, x.data(), gv);
      for (int s = 0; s < S; ++s) {
        double ss2 = 0;
        for (int i = 0; i < H; ++i) ss2 += static_cast<double>(gout[(t * S + s) * H + i]) * gout[(t * S + s) * H + i];
        const double rms = std::sqrt(ss2 / H);
        for (int i = 0; i < H; ++i) worst = std::max(worst, std::fabs(x[s * H + i] - gout[(t * S + s) * H + i]) / rms);
        worst_g = std::max(worst_g, std::fabs(gv[s] - ggate[t * S + s]));
      }
    }
    char b[200];
    std::snprintf(b, sizeof b, "%s: host reference on llama.cpp's kv and streams: gate within %.1e, out within %.1e of the stream rms (limit 1e-4)",
                  tag.c_str(), worst_g, worst);
    expect(worst <= 1e-4 && worst_g <= 1e-5, b);
  }
}

}  // namespace

int main() {
  test_group_reads();
  test_prewarm();
  const std::string gguf = env_or("XEN_DS_GGUF", "");
  if (gguf.empty() || !exists(gguf)) {
    std::printf("[SKIP] no GGUF: set XEN_DS_GGUF to shard 1 of DeepSeek-V4.1-Flash (now \"%s\")\n", gguf.c_str());
    return g_failures ? 1 : 0;
  }
  const GgufModel g = GgufModel::open(gguf);
  const ds::EngramIds h = ds::EngramIds::from_gguf(g);
  test_ids_shape(h);
  const std::string pack = env_or("XEN_DS_PACK", "");
  if (!pack.empty() && exists(pack + "/config.json")) {
    const ds::EngramIds p = ds::EngramIds::from_config(pack);
    expect(p.token_map == h.token_map && p.pad == h.pad && p.layers == h.layers && p.mult == h.mult && p.prime == h.prime && p.offset == h.offset,
           "the model folder's engram config equals the GGUF's (" + pack + ")");
  } else {
    std::printf("[SKIP] engram config: no model folder (XEN_DS_PACK) %s\n", pack.c_str());
  }
  test_rows(g, env_or("XEN_DS_ROWS", XENITHIUM_SOURCE_DIR "/tests/data/engram/iq4nl_rows.bin"));
  test_cache(g);
  test_golden(g, h, env_or("XEN_DS_GOLDEN", ""));
  test_golden(g, h, env_or("XEN_DS_GOLDEN_IDS", ""));
  std::printf("%s (%d failures)\n", g_failures ? "FAIL" : "PASS", g_failures);
  return g_failures ? 1 : 0;
}
