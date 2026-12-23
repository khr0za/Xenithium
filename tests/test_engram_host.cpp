// Host gate for the DeepSeek-V4.1 n-gram table: the hash constants from the GGUF, the IQ4_NL row decode
// against gguf-py (tests/data/engram/iq4nl_rows.bin, written by gguf-py's dequantize from the real table), direct reads
// against page-cache reads of the same rows (4 KiB border rows, the last row), the row cache, and the ids against
// llama.cpp's engram_ids-<layer> dumps when a golden set is given. The synthetic read test always runs.
//   XEN_DS_GGUF     shard 1 of a DeepSeek-V4.1-Flash GGUF (required for the comparisons)
//   XEN_DS_PACK     a Blueshift model folder (gguf-pack-ds41): its engram_* config gives the same ids (optional)
//   XEN_DS_ROWS     the gguf-py rows file (default: tests/data/engram/iq4nl_rows.bin in the source tree)
//   XEN_DS_GOLDEN   llama.cpp dump folder with INDEX.json, all stages (optional)
//   XEN_DS_GOLDEN_IDS  llama.cpp dump folder with ids and rows only, e.g. 4 texts x ~200 tokens (optional)
// Derived from ggml (llama.cpp), MIT License, Copyright (c) 2023-2026 The ggml authors.
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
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

void write_synthetic_engram_row(ds::EngramFormat fmt, uint8_t *dst, int64_t seed) {
  std::mt19937 rng(static_cast<uint32_t>(seed * 2654435761u + static_cast<int>(fmt) * 97u + 13u));
  const size_t rb = ds::engram_row_bytes(fmt);
  for (size_t i = 0; i < rb; ++i) dst[i] = static_cast<uint8_t>(rng() & 0xffu);
  if (fmt == ds::EngramFormat::iq4_nl) {
    for (int b = 0; b < ds::kEngramHeadDim / 32; ++b) {
      const uint16_t dh = static_cast<uint16_t>(((b ^ seed) & 1 ? 0x8000u : 0x0000u) | (0x2c00u + (rng() & 0x0fffu)));
      std::memcpy(dst + b * 18, &dh, 2);
    }
  } else if (fmt == ds::EngramFormat::q6_k) {
    const uint16_t dh = static_cast<uint16_t>((seed & 1 ? 0x8000u : 0x0000u) | (0x2400u + (rng() & 0x0fffu)));
    std::memcpy(dst + 208, &dh, 2);
  } else if (fmt == ds::EngramFormat::q8_0) {
    for (int b = 0; b < ds::kEngramHeadDim / 32; ++b) {
      const uint16_t dh = static_cast<uint16_t>(((b ^ seed) & 1 ? 0x8000u : 0x0000u) | (0x2400u + (rng() & 0x0fffu)));
      std::memcpy(dst + b * 34, &dh, 2);
    }
  } else if (fmt == ds::EngramFormat::mxfp8) {
    for (int b = 0; b < ds::kEngramHeadDim / 32; ++b) {
      dst[b * 33] = static_cast<uint8_t>(118u + ((seed + b * 3) % 18u));  // E8M0 finite normal scale
      for (int j = 0; j < 32; ++j) {
        uint8_t q = dst[b * 33 + 1 + j];
        if ((q & 0x7fu) == 0x7fu) q ^= 1u;  // keep finite for general rows; NaN tested separately
        dst[b * 33 + 1 + j] = q;
      }
    }
  }
}

void write_minimal_engram_gguf(const std::string &path, uint32_t ggml_type_id, int64_t rows, const std::vector<uint8_t> &payload) {
  std::ofstream f(path, std::ios::binary);
  auto put = [&](auto v) { f.write(reinterpret_cast<const char *>(&v), sizeof(v)); };
  auto put_str = [&](const std::string &s) {
    put(static_cast<uint64_t>(s.size()));
    f.write(s.data(), static_cast<std::streamsize>(s.size()));
  };
  put(uint32_t{0x46554747u});  // "GGUF"
  put(uint32_t{3u});           // version 3
  put(uint64_t{1u});           // n_tensors
  put(uint64_t{3u});           // n_kv
  // KV 0: general.alignment = 32 (UINT32 = 4)
  put_str("general.alignment");
  put(uint32_t{4u});
  put(uint32_t{32u});
  // KV 1: string metadata (STRING = 8)
  put_str("general.name");
  put(uint32_t{8u});
  put_str("synthetic-engram");
  // KV 2: array metadata (ARRAY = 9 of INT32 = 5)
  put_str("deepseek41.ple.layers");
  put(uint32_t{9u});
  put(uint32_t{5u});
  put(uint64_t{2u});
  put(int32_t{1});
  put(int32_t{14});
  // Tensor 0: per_layer_token_embd.weight [256, rows]
  put_str("per_layer_token_embd.weight");
  put(uint32_t{2u});
  put(uint64_t{ds::kEngramHeadDim});
  put(static_cast<uint64_t>(rows));
  put(ggml_type_id);
  put(uint64_t{0u});
  const uint64_t pos = static_cast<uint64_t>(f.tellp());
  const uint64_t pad = ((pos + 31u) & ~uint64_t{31u}) - pos;
  for (uint64_t i = 0; i < pad; ++i) put(uint8_t{0u});
  f.write(reinterpret_cast<const char *>(payload.data()), static_cast<std::streamsize>(payload.size()));
  f.flush();
}

void test_multiformat_decoders() {
  // Format metadata helpers.
  expect(ds::engram_row_bytes(ds::EngramFormat::iq4_nl) == 144 && ds::engram_row_bytes(ds::EngramFormat::q6_k) == 210 &&
             ds::engram_row_bytes(ds::EngramFormat::mxfp8) == 264 && ds::engram_row_bytes(ds::EngramFormat::q8_0) == 272 &&
             ds::engram_format_from_ggml_id(20u) == ds::EngramFormat::iq4_nl &&
             ds::engram_format_from_ggml_id(14u) == ds::EngramFormat::q6_k &&
             ds::engram_format_from_ggml_id(8u) == ds::EngramFormat::q8_0 &&
             ds::engram_format_from_ggml_id(43u) == ds::EngramFormat::mxfp8 &&
             !ds::engram_format_from_ggml_id(99u).has_value() &&
             ds::engram_format_from_row_bytes(210) == ds::EngramFormat::q6_k &&
             ds::engram_format_from_row_bytes(264) == ds::EngramFormat::mxfp8 &&
             ds::engram_format_from_row_bytes(272) == ds::EngramFormat::q8_0 &&
             ds::engram_format_from_name("MXFP8") == ds::EngramFormat::mxfp8 &&
             ds::engram_format_from_name("Q6_K") == ds::EngramFormat::q6_k &&
             ds::engram_format_from_name("q8_0") == ds::EngramFormat::q8_0,
         "EngramFormat row_bytes, ggml_type id, and name helpers cover IQ4_NL/Q6_K/Q8_0/MXFP8");

  // Q6_K CPU reference decode check (16 rows, boundary values and negative scales).
  {
    int bad = 0;
    for (int r = 0; r < 16; ++r) {
      std::array<uint8_t, ds::kEngramQ6kRowBytes> raw{};
      write_synthetic_engram_row(ds::EngramFormat::q6_k, raw.data(), r + 1);
      if (r == 0) {
        std::fill(raw.begin(), raw.begin() + 128, uint8_t{0xff});  // max nibbles -> 63 - 32 = +31
        std::fill(raw.begin() + 128, raw.begin() + 192, uint8_t{0xff});
        raw[0] = 0x00, raw[128] = 0x00;                            // min value -> 0 - 32 = -32
        raw[192] = static_cast<uint8_t>(int8_t{-128});
        raw[193] = static_cast<uint8_t>(int8_t{127});
      }
      float got_f[ds::kEngramHeadDim]{}, ref_f[ds::kEngramHeadDim]{};
      uint16_t got_b[ds::kEngramHeadDim]{};
      ds::engram_decode_row_f32(ds::EngramFormat::q6_k, raw.data(), got_f);
      ds::engram_decode_row_bf16(ds::EngramFormat::q6_k, raw.data(), got_b);
      _Float16 dh;
      std::memcpy(&dh, raw.data() + 208, 2);
      const float d = static_cast<float>(dh);
      const auto *sc = reinterpret_cast<const int8_t *>(raw.data() + 192);
      for (int n = 0; n < 2; ++n) {
        const uint8_t *ql = raw.data() + n * 64;
        const uint8_t *qh = raw.data() + 128 + n * 32;
        const int8_t *sn = sc + n * 8;
        for (int l = 0; l < 32; ++l) {
          const int is = l / 16;
          const int q1 = static_cast<int>((ql[l] & 0xf) | (((qh[l] >> 0) & 3) << 4)) - 32;
          const int q2 = static_cast<int>((ql[l + 32] & 0xf) | (((qh[l] >> 2) & 3) << 4)) - 32;
          const int q3 = static_cast<int>((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
          const int q4 = static_cast<int>((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
          ref_f[n * 128 + l + 0] = d * sn[is + 0] * q1;
          ref_f[n * 128 + l + 32] = d * sn[is + 2] * q2;
          ref_f[n * 128 + l + 64] = d * sn[is + 4] * q3;
          ref_f[n * 128 + l + 96] = d * sn[is + 6] * q4;
        }
      }
      for (int i = 0; i < ds::kEngramHeadDim; ++i) {
        bad += (std::memcmp(&got_f[i], &ref_f[i], 4) != 0);
        bad += (got_b[i] != bf16_rne(ref_f[i]));
      }
    }
    expect(bad == 0, "Q6_K Engram row decode f32/bf16 matches GGML reference bit-for-bit (16 rows)");
  }

  // Q8_0 CPU reference decode check (16 rows).
  {
    int bad = 0;
    for (int r = 0; r < 16; ++r) {
      std::array<uint8_t, ds::kEngramQ8_0RowBytes> raw{};
      write_synthetic_engram_row(ds::EngramFormat::q8_0, raw.data(), r + 101);
      if (r == 0) {
        raw[2] = static_cast<uint8_t>(int8_t{-128});
        raw[3] = static_cast<uint8_t>(int8_t{127});
      }
      float got_f[ds::kEngramHeadDim]{};
      uint16_t got_b[ds::kEngramHeadDim]{};
      ds::engram_decode_row_f32(ds::EngramFormat::q8_0, raw.data(), got_f);
      ds::engram_decode_row_bf16(ds::EngramFormat::q8_0, raw.data(), got_b);
      for (int b = 0; b < ds::kEngramHeadDim / 32; ++b) {
        _Float16 dh;
        std::memcpy(&dh, raw.data() + b * 34, 2);
        const float d = static_cast<float>(dh);
        const auto *qs = reinterpret_cast<const int8_t *>(raw.data() + b * 34 + 2);
        for (int j = 0; j < 32; ++j) {
          const float want = static_cast<float>(qs[j]) * d;
          bad += (std::memcmp(&got_f[b * 32 + j], &want, 4) != 0);
          bad += (got_b[b * 32 + j] != bf16_rne(want));
        }
      }
    }
    expect(bad == 0, "Q8_0 Engram row decode f32/bf16 matches GGML reference bit-for-bit (16 rows)");
  }

  // MXFP8 CPU reference decode check: exhaustive all 256 FP8 E4M3FN codes + E8M0 edge scales (0, 1, 127, 254, 255).
  {
    int bad = 0;
    auto fp8_ref = [](uint8_t q) -> float {
      const float sgn = (q & 0x80u) ? -1.0f : 1.0f;
      const int exp = (q >> 3) & 0xF;
      const int man = q & 0x7;
      if (exp == 0) return sgn * std::ldexp(static_cast<float>(man), -9);
      if (exp == 15 && man == 7) return std::copysign(std::nanf(""), sgn);
      return sgn * std::ldexp(1.0f + static_cast<float>(man) / 8.0f, exp - 7);
    };
    std::array<uint8_t, ds::kEngramMxfp8RowBytes> raw{};
    for (int b = 0; b < 8; ++b) {
      raw[b * 33] = 127u;  // scale = 2^0 = 1.0
      for (int j = 0; j < 32; ++j) raw[b * 33 + 1 + j] = static_cast<uint8_t>(b * 32 + j);
    }
    float got_f[ds::kEngramHeadDim]{};
    uint16_t got_b[ds::kEngramHeadDim]{};
    ds::engram_decode_row_f32(ds::EngramFormat::mxfp8, raw.data(), got_f);
    ds::engram_decode_row_bf16(ds::EngramFormat::mxfp8, raw.data(), got_b);
    for (int q = 0; q < 256; ++q) {
      if ((q & 0x7f) == 0x7f) {
        bad += (!std::isnan(got_f[q]) || (got_b[q] & 0x7fffu) <= 0x7f80u);
      } else {
        const float want = fp8_ref(static_cast<uint8_t>(q));
        bad += (std::memcmp(&got_f[q], &want, 4) != 0);
        bad += (got_b[q] != bf16_rne(want));
      }
    }
    // Check E8M0 edge exponents: e=0 (2^-127), e=1 (2^-126), e=126 (0.5), e=128 (2.0), e=254 (2^127), e=255 (NaN).
    const uint8_t edge_e[8] = {0u, 1u, 120u, 126u, 127u, 128u, 254u, 255u};
    for (int b = 0; b < 8; ++b) {
      raw[b * 33] = edge_e[b];
      for (int j = 0; j < 32; ++j) raw[b * 33 + 1 + j] = static_cast<uint8_t>(0x38u);  // FP8 +1.0
    }
    ds::engram_decode_row_f32(ds::EngramFormat::mxfp8, raw.data(), got_f);
    ds::engram_decode_row_bf16(ds::EngramFormat::mxfp8, raw.data(), got_b);
    for (int b = 0; b < 8; ++b) {
      const float v = got_f[b * 32];
      if (edge_e[b] == 255u) {
        bad += (!std::isnan(v) || (got_b[b * 32] & 0x7fffu) <= 0x7f80u);
      } else {
        const float want = std::ldexp(1.0f, static_cast<int>(edge_e[b]) - 127);
        bad += (std::memcmp(&v, &want, 4) != 0);
      }
    }
    expect(bad == 0, "MXFP8 Engram row decode matches OCP E8M0 + E4M3FN bit-for-bit across all 256 codes and edge scales");
  }
}

void test_multiformat_table_and_override() {
  namespace fs = std::filesystem;
  const fs::path dir = fs::temp_directory_path() / ("xen-engram-fmt-" + std::to_string(::getpid()));
  fs::remove_all(dir);
  fs::create_directories(dir / "native");

  constexpr int64_t kRows = 96;
  // Write minimal config.json + engram_token_map.bin for EngramIds::from_config.
  {
    std::vector<int32_t> tmap(16);
    for (int i = 0; i < 16; ++i) tmap[i] = i;
    std::ofstream tm(dir / "engram_token_map.bin", std::ios::binary);
    tm.write(reinterpret_cast<const char *>(tmap.data()), static_cast<std::streamsize>(tmap.size() * sizeof(int32_t)));
    std::ostringstream cfg;
    cfg << "{\"engram_layers\":[1,14],\"engram_ngram\":4,\"engram_heads\":8,\"engram_dim\":256,"
        << "\"engram_pad_id\":2,\"engram_token_map\":\"engram_token_map.bin\","
        << "\"engram_multipliers\":[3,5,7,11,13,17,19,23],\"engram_head_offsets\":[";
    for (int i = 0; i < ds::kEngramRowsPerToken; ++i) cfg << (i ? "," : "") << (i * 2);
    cfg << "],\"engram_head_sizes\":[";
    for (int i = 0; i < ds::kEngramRowsPerToken; ++i) cfg << (i ? "," : "") << 2;
    cfg << "]}";
    std::ofstream cf(dir / "config.json");
    cf << cfg.str();
  }

  // Test non-page-aligned (192 B) prewarm + cold + cache across all 4 formats AND GGUF v3 inspect.
  struct Case {
    ds::EngramFormat fmt;
    uint32_t ggml_id;
    const char *fname;
  };
  const Case cases[] = {
      {ds::EngramFormat::iq4_nl, 20u, "shard-iq4nl.gguf"},
      {ds::EngramFormat::q6_k, 14u, "shard-q6k.gguf"},
      {ds::EngramFormat::q8_0, 8u, "shard-q80.gguf"},
      {ds::EngramFormat::mxfp8, 43u, "shard-mxfp8.gguf_file"},
  };
  std::vector<int64_t> ids(4 * ds::kEngramRowsPerToken);
  for (size_t i = 0; i < ids.size(); ++i) ids[i] = static_cast<int64_t>((i * 17 + 5) % kRows);

  std::vector<uint8_t> q6k_payload, mxfp8_payload;
  for (const auto &cs : cases) {
    const size_t rb = ds::engram_row_bytes(cs.fmt);
    std::vector<uint8_t> payload(static_cast<size_t>(kRows) * rb);
    for (int64_t r = 0; r < kRows; ++r) write_synthetic_engram_row(cs.fmt, payload.data() + static_cast<size_t>(r) * rb, r + 300);
    if (cs.fmt == ds::EngramFormat::q6_k) q6k_payload = payload;
    if (cs.fmt == ds::EngramFormat::mxfp8) mxfp8_payload = payload;
    const std::string gpath = (dir / cs.fname).string();
    write_minimal_engram_gguf(gpath, cs.ggml_id, kRows, payload);

    const ds::EngramShardInfo info = ds::engram_inspect_gguf_file(gpath);
    expect(info.format == cs.fmt && info.rows == kRows && info.row_bytes() == rb && info.offset % 32 == 0,
           std::string("engram_inspect_gguf_file parses ") + ds::engram_format_name(cs.fmt) + " (ggml_type " + std::to_string(cs.ggml_id) + ")");

    ds::EngramTable warm(ds::EngramIds{}, gpath, info.offset, kRows, {false, 0, 1000.0, 1, 0}, cs.fmt);
    ds::EngramTable cold(ds::EngramIds{}, gpath, info.offset, kRows, {false, 1u << 16, 1000.0, 0, 0}, cs.fmt);
    std::vector<uint16_t> out_w(ids.size() * ds::kEngramHeadDim), out_c(out_w.size()), out_c2(out_w.size()), want(out_w.size());
    for (size_t i = 0; i < ids.size(); ++i)
      ds::engram_decode_row_bf16(cs.fmt, payload.data() + static_cast<size_t>(ids[i]) * rb, want.data() + i * ds::kEngramHeadDim);
    warm.gather(ids.data(), 4, out_w.data());
    cold.gather(ids.data(), 4, out_c.data());
    cold.gather(ids.data(), 4, out_c2.data());
    expect(warm.format() == cs.fmt && warm.row_bytes() == rb && out_w == want && out_c == want && out_c2 == want && cold.cache_hits() > 0,
           std::string("EngramTable prewarm + cold + cache parity for ") + ds::engram_format_name(cs.fmt));
  }

  // Test EngramTable::open_for_pack: first reads Q6_K from XIQ.json, then standalone MXFP8 file overrides it cleanly.
  {
    std::ofstream xf(dir / "native/XIQ.json");
    xf << "{\"engram\":{\"file\":\"shard-q6k.gguf\",\"offset\":0,\"row_bytes\":210}}";
    xf.close();
    expect(ds::engram_find_override(dir.string()).empty(), "engram_find_override returns empty when no standalone override exists");
    auto tab_q6 = ds::EngramTable::open_for_pack(dir.string(), {false, 0, 1000.0, 0, 0});
    std::vector<uint16_t> got_q6(ids.size() * ds::kEngramHeadDim), want_q6(got_q6.size());
    for (size_t i = 0; i < ids.size(); ++i)
      ds::engram_decode_row_bf16(ds::EngramFormat::q6_k, q6k_payload.data() + static_cast<size_t>(ids[i]) * ds::kEngramQ6kRowBytes,
                                 want_q6.data() + i * ds::kEngramHeadDim);
    tab_q6->gather(ids.data(), 4, got_q6.data());
    expect(tab_q6->format() == ds::EngramFormat::q6_k && got_q6 == want_q6,
           "EngramTable::open_for_pack loads Q6_K from XIQ.json engram.file");

    const std::string ov_path = (dir / "DeepSeek-V4.1-Flash-1214-engram-MXFP8.gguf_file").string();
    write_minimal_engram_gguf(ov_path, ds::kGgmlTypeMxfp8, kRows, mxfp8_payload);
    expect(ds::engram_find_override(dir.string()) == ov_path, "engram_find_override finds standalone engram-MXFP8.gguf_file");
    auto tab_mx = ds::EngramTable::open_for_pack(dir.string(), {false, 0, 1000.0, 0, 0});
    std::vector<uint16_t> got_mx(ids.size() * ds::kEngramHeadDim), want_mx(got_mx.size());
    for (size_t i = 0; i < ids.size(); ++i)
      ds::engram_decode_row_bf16(ds::EngramFormat::mxfp8, mxfp8_payload.data() + static_cast<size_t>(ids[i]) * ds::kEngramMxfp8RowBytes,
                                 want_mx.data() + i * ds::kEngramHeadDim);
    tab_mx->gather(ids.data(), 4, got_mx.data());
    expect(tab_mx->format() == ds::EngramFormat::mxfp8 && tab_mx->row_bytes() == ds::kEngramMxfp8RowBytes && got_mx == want_mx,
           "EngramTable::open_for_pack prefers standalone MXFP8 override over XIQ.json");
  }
  fs::remove_all(dir);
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
  test_multiformat_decoders();
  test_multiformat_table_and_override();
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
