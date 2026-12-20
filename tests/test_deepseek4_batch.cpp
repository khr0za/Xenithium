// Host checks of the same batch records, causal gathers, compressor and FP8
// conversion that the device kernels consume.
#include <array>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <vector>

#include "../src/arch/deepseek4/attn_layout.hpp"
#include "../src/arch/deepseek4/dspark.hpp"

namespace d = xenithium::arch::deepseek4;

namespace {

void require(bool ok, const char *what) {
  if (!ok) throw std::runtime_error(what);
}

template <class F>
void reject(F f) {
  try {
    f();
  } catch (const std::exception &) {
    return;
  }
  throw std::runtime_error("invalid batch accepted");
}

void slots() {
  require(d::graph_bound(1, 128) == 128 && d::graph_bound(2048, 65536) == 2048 &&
              d::graph_bound(2049, 65536) == 4096 && d::graph_bound(4100, 4101) == 4101 &&
              d::graph_bound(65536, 65536) == 65536, "graph growth");
  d::Batch batch{{}, 16, 65536, 129280};
  d::StepRow meta[128];
  int ids[16], tokens[16];
  for (int i = 0; i < 16; ++i) {
    ids[i] = 15 - i;
    tokens[i] = i + 12;
    batch.positions[i] = i * 1024;
  }
  for (int n = 1; n <= 16; ++n) {
    const auto old = batch.positions;
    const int width = d::decode_bucket(n);
    require(width == (n == 1 ? 1 : n <= 2 ? 2 : n <= 4 ? 4 : n <= 8 ? 8 : 16), "graph bucket");
    const int need = batch.prepare(meta, ids, tokens, n, false, width);
    require(need == old[15] + 1, "longest context");
    for (int i = 0; i < n; ++i)
      require(meta[i].slot == ids[i] && meta[i].token == tokens[i] && meta[i].pos == old[ids[i]], "decode metadata");
    for (int i = n; i < width; ++i) require(meta[i].slot == -1 && meta[i].token == 0, "inactive slot");
    batch.commit(meta, n);
    for (int i = 0; i < 16; ++i) require(batch.positions[i] == old[i] + (i >= 16 - n), "commit");
  }
  for (int ratio : {4, 128}) {
    const d::AttnLayout l{65536, ratio};
    for (int slot = 0; slot < 16; ++slot) {
      require(l.window(slot, 65535) == (slot + 1) * 128 - 1, "last window row");
      require(l.compressed(slot, l.block_count(65535) - 1) == (slot + 1) * (65536 / ratio) - 1, "last KV row");
      require(l.ring(slot, 65535) == (slot + 1) * (ratio == 4 ? 8 : 128) - 1, "last compressor row");
    }
  }
  batch.positions[15] = 65535;
  batch.prepare(meta, ids, tokens, 1, false, 1);
  batch.commit(meta, 1);
  reject([&] { batch.prepare(meta, ids, tokens, 1, false, 1); });
  batch.positions[15] = 0;
  tokens[1] = 129280;
  reject([&] { batch.prepare(meta, ids, tokens, 2, false, 2); });
  tokens[1] = 0;
  ids[1] = ids[0];
  reject([&] { batch.prepare(meta, ids, tokens, 2, false, 2); });
  require(batch.positions[15] == 0 && d::chunk_row(15, false, 42, 41) < 0, "slot reuse or decode history");
}

void pages() {
  d::Reservations pool(16, 262144);
  for (int i = 0; i < 16; ++i) require(pool.reserve(i, 65536), "16 concurrent contexts");
  require(pool.available() == 0 && !pool.reserve(1, 65537), "pool full");
  pool.release(15);
  require(pool.reserve(1, 65537) && pool.held(1) == 65664, "reallocate on growth");
  require(!pool.reserve(15, 65536) && pool.held(15) == 0, "atomic reservation");

  using Pages = xenithium::model::KvPages;
  Pages table(16, 4, 4, true);
  require(table.reserve(15, Pages::kPageTokens) && table.reserve(0, Pages::kPageTokens) &&
              table.reserve(15, 2 * Pages::kPageTokens), "fragmented allocation");
  d::AttnLayout csa{512, 4, table.table().data()}, hca{512, 128, table.table().data()};
  require(csa.compressed(15, 31) == 31 && csa.compressed(15, 32) == 64 && hca.compressed(15, 1) == 2,
          "remapped block addresses");
  table.release(0);
  require(table.reserve(6, Pages::kPageTokens) && hca.compressed(6, 0) == 1 && csa.compressed(6, 4) == 36, "page reuse");
}

void prefill(int ratio) {
  // One column, independent dense history for the scalar oracle. Batches
  // cross the SWA wrap, CSA overlap, and HCA boundaries off alignment.
  constexpr int n = 513, slot = 15;
  d::Batch batch{{}, 16, 65536, 129280};
  d::AttnLayout l{65536, ratio};
  const int width = ratio == 4 ? 2 : 1;
  std::vector<float> values(n * width), gates(n * width), ape(ratio * width);
  std::vector<float> ring(l.ring_size() * width * 16, -999), score(ring), window(128 * 16, -999);
  for (int j = 0; j < n * width; ++j) {
    values[j] = float((j * 37) % 71 - 35) / 64;
    gates[j] = float((j * 13) % 31 - 15) / 32;
  }
  for (int j = 0; j < ratio * width; ++j) ape[j] = float(j % 11) / 16;
  int32_t tokens[128]{};
  d::StepRow meta[128];
  float diff = 0;
  int start = 0;
  for (int rows : {3, 128, 121, 7, 128, 126}) {
    batch.prepare(meta, &slot, tokens, rows, true, rows);
    const d::CompressorInput input{l, 1, ring.data(), score.data(), values.data() + start * width,
                                   gates.data() + start * width, ape.data()};
    for (int r = 0; r < rows; ++r) {
      const int pos = start + r;
      require(meta[r].pos == pos && l.raw_begin(pos) == std::max(0, pos - 127), "causal boundary");
      for (int t = l.raw_begin(pos); t <= pos; ++t) {
        const int j = d::chunk_row(r, true, pos, t);
        const float raw = j < 0 ? window[l.window(slot, t)] : input.v[j * width];
        require(raw == values[t * width], "SWA gather");
      }
      if ((pos + 1) % ratio) continue;
      const int base = pos + 1 - ratio;
      const int first = ratio == 4 ? std::max(0, base - 4) : base;
      double sum = 0, mass = 0;
      for (int t = first; t <= pos; ++t) {
        const int at = t * width + (ratio == 4 && t >= base);
        const double w = std::exp(double(gates[at] + ape[at % (ratio * width)]));
        sum += w * values[at];
        mass += w;
      }
      const float pooled = input.pool(meta[r], r, true, 0);
      require(std::isfinite(pooled), "pool result");
      diff = std::max(diff, std::abs(pooled - static_cast<float>(sum / mass)));
    }
    for (int r = 0; r < rows; ++r) {
      window[l.window(slot, start + r)] = input.v[r * width];
      for (int j = 0; j < width; ++j) {
        const int at = l.ring(slot, start + r) * width + j;
        ring[at] = input.v[r * width + j];
        score[at] = input.s[r * width + j] + ape[(start + r) % ratio * width + j];
      }
    }
    batch.commit(meta, rows);
    start += rows;
  }
  std::printf("SWA + ratio %d batched vs scalar compressor max_abs_diff=%g\n", ratio, diff);
  require(start == n && diff < 1.e-6f, "batched prefill");
}

void attention(int ratio) {
  // A full 128-row prompt crossing the 512-block selection threshold.
  // The synthetic indexer ranks recent blocks highest. The scalar oracle
  // appends one key at a time and never reads the future part of the chunk.
  constexpr int start = 2039, rows = 128, slot = 7, top = 512, cap = 2304;
  d::AttnLayout l{cap, ratio};
  std::vector<float> window(16 * 128, -99.f), raw(rows), blocks(16 * cap / 4, -99.f);
  std::vector<int32_t> selected(rows * top, -1);
  auto value = [](int t) { return ((t * 23) % 101 - 50) / 32.f; };
  auto block = [](int b) { return ((b * 17) % 83 - 41) / 64.f; };
  for (int t = start - 128; t < start; ++t) window[l.window(slot, t)] = value(t);
  for (int r = 0; r < rows; ++r) raw[r] = value(start + r);
  for (int b = 0; b < l.block_count(start + rows - 1); ++b) blocks[l.compressed(slot, b)] = block(b);
  using Keys = d::CausalKeys<1, top, float, float>;
  const Keys keys{l, true, window.data(), raw.data(), blocks.data(), selected.data()};
  require(keys.count({-1, 0, 0}) == 0, "inactive query");
  float diff = 0;
  for (int r = 0; r < rows; ++r) {
    const int pos = start + r, n = ratio ? (pos + 1) / ratio : 0;
    const int first = ratio == 4 ? std::max(0, n - top) : 0;
    if (first) for (int j = 0; j < top; ++j) selected[r * top + j] = first + j;
    const d::StepRow row{slot, pos, 0};
    const float q = value(pos + 11);
    double mass = std::exp(-0.25), sum = 0;
    auto add = [&](float x) {
      const double w = std::exp(double(q) * x);
      mass += w;
      sum += w * x;
    };
    for (int t = pos - 127; t <= pos; ++t) add(value(t));
    for (int b = first; b < n; ++b) add(block(b));
    require(keys.count(row) == 128 + n - first, "causal key count");
    float mx = -0.25f;
    for (int j = 0; j < keys.count(row); ++j) mx = std::max(mx, q * keys.get(r, row, j, 0));
    float z = std::exp(-0.25f - mx), y = 0;
    for (int j = 0; j < keys.count(row); ++j) {
      const float x = keys.get(r, row, j, 0);
      const float w = std::exp(q * x - mx);
      z += w;
      y += x * w;
    }
    require(std::isfinite(y / z), "finite attention result");
    diff = std::max(diff, std::abs(y / z - static_cast<float>(sum / mass)));
  }
  std::printf("Attention ratio %d batch vs single-token reference max_abs_diff=%g\n", ratio, diff);
  require(diff < 2.e-6f, "batched causal attention");
}

// Verify six rows, accept every possible prefix, then replace the suffix.
// Cross both block ends and every alignment in the overlapping CSA ring.
void rollback(int ratio) {
  constexpr int margin = d::DSpark::max_depth, rows = margin + 1, slot = 0;
  const d::AttnLayout l{512, ratio, nullptr, margin};
  d::StepRow meta[8];
  int32_t tokens[rows]{};
  for (int begin = 248; begin <= 256; ++begin) {
    for (int keep = 1; keep <= rows; ++keep) {
      d::Batch b{{}, 1, 512, 129280};
      std::vector<float> window(l.window_size()), ring(l.ring_size()), blocks(512 / ratio);
      auto append = [&](int pos, float value) {
        window[l.window(0, pos)] = ring[l.ring(0, pos)] = value;
        if ((pos + 1) % ratio == 0) blocks[l.compressed(0, pos / ratio)] = value;
      };
      for (int t = 0; t < begin; ++t) append(t, t);
      b.positions[0] = begin;
      b.prepare(meta, &slot, tokens, rows, true, 8);
      for (auto row : meta)
        if (row.slot >= 0) append(row.pos, row.pos < begin + keep ? row.pos : -1);
      b.commit(meta, rows);
      const int end = b.rewind(rows - keep, margin);
      require(end == begin + keep, "wrong accepted prefix");
      for (int t = end - (ratio == 4 ? 8 : 128); t < end; ++t)
        require(ring[l.ring(0, t)] == t, "rejection destroyed compressor history");
      b.prepare(meta, &slot, tokens, rows, true, 8);
      float raw[rows];
      for (int r = 0; r < rows; ++r) {
        const int pos = end + r;
        raw[r] = pos;
        if ((pos + 1) % ratio == 0) blocks[l.compressed(0, pos / ratio)] = pos;
      }
      d::CausalKeys<1, 512, float, float> keys{l, true, window.data(), raw, blocks.data(), nullptr};
      for (int r = 0; r < rows; ++r) {
        const int pos = end + r;
        require(meta[r].pos == pos && keys.count(meta[r]) == 128 + (pos + 1) / ratio, "stale block count");
        for (int j = 0; j < keys.count(meta[r]); ++j) {
          const int want = j < 128 ? pos - 127 + j : (j - 127) * ratio - 1;
          require(keys.get(r, meta[r], j, 0) == want, "rejected key visible after rollback");
        }
      }
    }
  }
}

void fp8() {
  for (int i = 0; i < 256; ++i) {
    d::KvFp8 v;
    v.bits = static_cast<uint8_t>(i);
    const float f = static_cast<float>(v);
    if ((i & 127) == 127) require(std::isnan(f), "E4M3FN NaN");
    else require(d::KvFp8(f).bits == i, "E4M3FN roundtrip");
  }
  require(d::KvFp8(1.f).bits == 56 && d::KvFp8(1.0625f).bits == 56 && d::KvFp8(1.1875f).bits == 58 &&
          d::KvFp8(-999.f).bits == 254 && d::KvFp8(0x1p-9f).bits == 1, "FP8 rounding");
}

}  // namespace

int main() {
  slots();
  pages();
  prefill(4);
  prefill(128);
  for (int ratio : {0, 4, 128}) attention(ratio);
  rollback(4);
  rollback(128);
  fp8();
}
