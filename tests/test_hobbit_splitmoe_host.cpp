#include "xenithium/arch/deepseek41/mxfp4_e8m0_palette.hpp"
#include "xenithium/kernels/moe/hobbit_policy.hpp"
#include "xenithium/kernels/moe/mxfp4_e8m0_palette.hpp"
#include "xenithium/kernels/moe/sp_moe_ring.hpp"
#include "kernels/moe/moe_cpu_mxfp4_avx2.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <stdexcept>
#include <thread>
#include <vector>

namespace {
using namespace xenithium::kernels;
using namespace xenithium::kernels::splitmoe;

#define CHECK(condition) do { if (!(condition)) throw std::runtime_error(#condition); } while (false)

// Follow the device's absolute super-block and lane indices independently
// of unpack(). Check the two partial down tiles and split-K gate/up.
void device_palette_test(int blocks) {
  constexpr int rows = 64;
  constexpr uint8_t scales[] = {0, 1, 254, 255};
  const size_t stride = 17 * blocks;
  std::vector<uint8_t> src(rows * stride), recovered(src.size());
  std::mt19937 rng(7);
  for (auto &x : src) x = static_cast<uint8_t>(rng());
  for (size_t i = 0; i < src.size(); i += 17) src[i] = scales[rng() % 4];
  const int w = mxgpu::width(blocks);
  for (bool mixed : {false, true}) {
    if (mixed) src[src.size() - 17] = 120;
    const size_t bytes = mxgpu::measure(src.data(), stride, rows, blocks);
    CHECK(bytes == mxgpu::packed_bytes(rows, blocks) + (mixed ? 32 * w * 3 / 4 : 0));
    std::vector<uint8_t> blob(bytes);
    mxgpu::pack(src.data(), stride, rows, blocks, blob.data(), bytes);
    mxgpu::unpack(blob.data(), rows, blocks, recovered.data(), stride);
    CHECK(src == recovered);
    for (int r = 0; r < rows; r += 16) {
      for (int sb = 0; sb * 8 < blocks; ++sb) {
        mxgpu::Entry entry;
        std::memcpy(&entry, blob.data() + mxgpu::panel_index(r, blocks, sb) * sizeof(entry), sizeof(entry));
        const auto *q = blob.data() + (entry.offset & ~mxgpu::kRaw);
        const auto *e = q + 16 * 32 * w;
        for (int lane = 0; lane < 16; ++lane) {
          for (int g = 0; g < 8 && sb * 8 + g < blocks; ++g) {
            const auto i = mxgpu::panel_block(r, blocks, sb) + lane * w + g;
            const auto *p = src.data() + (r + lane) * stride + (sb * 8 + g) * 17;
            const uint8_t scale = entry.offset & mxgpu::kRaw ? e[i] :
                static_cast<uint8_t>(entry.lut >> (8 * ((e[i / 4] >> (2 * (i % 4))) & 3)));
            CHECK(scale == *p && std::memcmp(q + 16 * i, p + 1, 16) == 0);
          }
        }
      }
    }
  }
  for (size_t i = 0; i < src.size(); i += 17) src[i] = static_cast<uint8_t>(i / 17);
  const size_t raw = mxgpu::measure(src.data(), stride, rows, blocks);
  CHECK(raw == src.size() + mxgpu::directory(rows, blocks));
  std::vector<uint8_t> blob(raw);
  mxgpu::pack(src.data(), stride, rows, blocks, blob.data(), raw);
  mxgpu::unpack(blob.data(), rows, blocks, recovered.data(), stride);
  CHECK(src == recovered);
}

// Full residency, four scales per panel. Count directory, alignment and
// section padding before multiplying by cards, experts and layer counts.
void device_budget_test(int tp) {
  using T = IqType;
  auto saved = [tp](T gu, size_t layers) {
    auto layout = iq_tp_layout(5120, 2304, tp, gu, T::mxfp4);
    const size_t native = layout.stride;
    mxgpu::configure(layout, layout.up + 64, layout.bytes - layout.down + 64);
    CHECK(!layout.mx_gu && !layout.mx_dn && layout.stride == native);
    mxgpu::configure(layout, mxgpu::packed_bytes(layout.inter_c(), 160), mxgpu::packed_bytes(5120, layout.dn_nb()));
    CHECK(layout.mx_gu == (gu == T::mxfp4) && layout.mx_dn);
    return (native - layout.stride) * tp * 384 * layers;
  };
  CHECK(saved(T::mxfp4, 40) == 12582912000ull);
  const size_t iq3 = saved(T::iq3_xxs, 10) + saved(T::q3_k, 10) + saved(T::iq2_s, 5) +
                     saved(T::iq2_xxs, 3) + saved(T::iq2_xs, 2);
  CHECK(iq3 == (tp == 8 ? 3019898880ull : 3082813440ull));
}

void palette_test() {
  for (const int levels : {1, 4, 5, 256}) {
    constexpr int blocks = 10003;
    std::vector<uint8_t> bytes(17 * blocks);
    for (int i = 0; i < blocks; ++i) {
      bytes[17 * i] = levels == 256 ? uint8_t(i) : uint8_t(120 + (i % 1000 ? i % std::min(2, levels) : i / 1000 % levels));
      for (int j = 1; j <= 16; ++j) bytes[17 * i + j] = uint8_t(i * j);
    }
    auto p = pack_mxfp4(bytes);
    CHECK(p.raw() == (levels == 256));
    CHECK(p.exceptions() == (levels == 5 ? 2u : 0u));
    CHECK(p.storage_bytes() == 5 + (p.raw() ? bytes.size() : 16 * blocks + 2501 + 5 * p.exceptions()));
    CHECK(p.unpack() == bytes);
    for (size_t i = 0; i < p.blocks(); ++i) CHECK(p.scale(i) == bytes[17 * i]);
  }
  CHECK(pack_mxfp4({}).unpack().empty());
  try {
    (void)pack_mxfp4(std::array<uint8_t, 16>{});
    CHECK(false);
  } catch (const std::invalid_argument &) {}
}

void compact_test(int tp, IqType t) {
  const auto l = iq_tp_layout(256, 2304, tp, t, t);
  const int block = iq_block_bytes(t);
  const int width = t == IqType::mxfp4 ? 17 : (block - 2) / 8;
  const int scales = t == IqType::mxfp4 ? 0 : 2 * l.dn_nb();
  const int groups = 72 / tp;
  const size_t gu = l.inter_c() * block, stride = 9 * block;
  std::vector<uint8_t> input(2 * gu + 256 * stride);
  std::mt19937 rng(411);
  for (auto &v : input) v = uint8_t(rng());
  const auto *down = input.data() + 2 * gu;
  for (int card = 0; card < tp; ++card) {
    IqExpertView v{input.data(), input.data() + gu, down + l.dn_byte_offset(card), uint32_t(stride)};
    const auto out = compact_expert(l, v, card);
    const size_t row = scales + groups * width;
    CHECK(out.size() == 2 * gu + 256 * row);
    CHECK(std::memcmp(input.data(), out.data(), 2 * gu) == 0);
    for (int r = 0; r < 256; ++r) {
      const auto *packed = out.data() + 2 * gu + row * r;
      for (int j = 0; j < groups; ++j) {
        const int id = card * groups + j;
        const auto *b = down + stride * r + id / 8 * block;
        const auto *group = packed + scales + j * width;
        if (scales) {
          CHECK(std::memcmp(packed + 2 * ((l.h_off(card) / 32 + j) / 8), b, 2) == 0);
          CHECK(std::memcmp(group, b + 2 + 8 * (id % 8), 8) == 0);
          if (width == 12) CHECK(std::memcmp(group + 8, b + 66 + 4 * (id % 8), 4) == 0);
        } else {
          CHECK(std::memcmp(group, b + 17 * (id % 8), 17) == 0);
        }
      }
    }
  }
}

void policy_test() {
  const ExpertBytes e[] = {{2, 10, 15, 5}, {9, 10, 15, 5}, {3, 10, 15, 5}, {3, 10, 15, 5}};
  HobbitOptions opt{false, 50, IqType::iq2_xxs, 0.1f};
  HobbitPolicy exact(opt, e, 2, 20, 30);
  CHECK(exact.route(0, 0.01f, true).cpu);
  CHECK(exact.route(0, 0.01f, true).format == IqType::mxfp4);
  CHECK(!exact.route(1, 1, false).cpu && exact.placement(2).hot);
  CHECK(exact.vram_bytes() == 20 && exact.ddr_bytes() == 30);
  for (auto proxy : {IqType::iq2_xxs, IqType::iq3_xxs}) {
    opt.enabled = true;
    opt.proxy = proxy;
    HobbitPolicy p(opt, e, 2, 30, 30);
    CHECK(p.vram_bytes() == 30 && p.ddr_bytes() == 30);
    CHECK(p.route(1, 0.01f, true).format == IqType::mxfp4);
    const auto low = p.route(0, std::nextafter(0.1f, 0.f), true);
    CHECK(!low.cpu && low.format == proxy && low.offset == 10);
    CHECK(p.route(0, 0.01f, false).cpu);
    CHECK(p.route(0, std::numeric_limits<float>::quiet_NaN(), true).cpu);
    const auto high = p.route(3, 0.1f, true);
    CHECK(high.cpu && high.format == IqType::mxfp4 && high.offset == 15);
    for (auto vram : {29, 30}) {
      try {
        HobbitPolicy over(opt, e, 2, vram, 59 - vram);
        CHECK(false);
      } catch (const std::length_error &) {}
    }
  }
}

void budget_test(int tp, size_t dense, size_t kv, size_t expected) {
  constexpr size_t cap = 313ull * (1ull << 30) / 10;
  const auto l = iq_tp_layout(5120, 2304, tp, IqType::mxfp4, IqType::mxfp4);
  const size_t k = l.inter_c();
  const size_t native = 3 * 5120 * k / 128 * 65 + 64;
  const size_t proxy = 5120 * (2 * k * 66 / 256 + k / 32 * 8 + 2 * l.dn_tiles());
  const size_t fixed = dense + kv + (384ull << 20);
  std::vector<ExpertBytes> experts(384 * (tp == 8 ? 40 : 20), {1, native, l.stride, proxy});
  HobbitOptions opt{true, 82, IqType::iq2_xxs, 0.1f};
  const HobbitPolicy plan(opt, experts, 384, cap - fixed, 1ull << 37);
  CHECK(plan.vram_bytes() + fixed == expected);
  CHECK(plan.ddr_bytes() == 6489047040ull);
  opt.native_percent = 85;
  try {
    HobbitPolicy over(opt, experts, 384, cap - fixed, 1ull << 37);
    CHECK(false);
  } catch (const std::length_error &) {}
}

void ring_test() {
  SpMoeRing ring(2049, 1024);
  const int ids[] = {14, 18};
  const float conf[] = {0.9f, 0.2f};
  auto jobs = ring.plan_draft(ids, conf, [](int id) {
    return std::array<DraftExpert, 2>{{{uint64_t(id), id == 14 ? 0.4f : 1.f}, {14, 0.1f}}};
  }, 3);
  CHECK(ring.capacity() == 2 && jobs.size() == 2 && jobs[0].handle == 14);
  const DraftExpert next[] = {{20, 1}, {20, 2}};
  CHECK(!ring.acquire(14) && ring.plan(next, 1).empty());
  for (auto j : jobs) CHECK(ring.complete(j, true));
  auto a = ring.acquire(14), b = ring.acquire(14);
  CHECK(a && b && ring.release(*a) && !ring.release(*a));
  auto c = ring.acquire(18);
  CHECK(c && ring.plan(next, 1).empty());
  CHECK(ring.release(*c));
  auto miss = ring.plan(next, 2);
  CHECK(miss.size() == 1 && miss[0].slot == jobs[1].slot);
  CHECK(!ring.complete(jobs[1], true) && ring.complete(miss[0], false));
  CHECK(!ring.acquire(18) && !ring.acquire(20) && ring.release(*b));
  auto retry = ring.plan(next, 1);
  CHECK(retry.size() == 1 && !ring.complete(miss[0], true) && ring.complete(retry[0], true));
  const DraftExpert more[] = {{21, 1}};
  auto evict = ring.plan(more, 1);
  CHECK(evict.size() == 1 && evict[0].slot == jobs[0].slot && !ring.acquire(14));
}

float bf(uint16_t v) { return std::bit_cast<float>(uint32_t(v) << 16); }

// Independent scalar decoding and the CPU reference's odd-then-even pair order.
float reference(IqType t, const uint8_t *w, const uint16_t *x, int blocks) {
  float lanes[16]{};
  for (int sb = 0; sb < blocks; ++sb, w += iq_native_bytes(t), x += iq_native_weights(t)) {
    for (int q = 0; q < iq_native_weights(t) / 32; ++q) {
      int code[32];
      float scale, second = 0;
      if (t == IqType::mxfp4) {
        const auto *b = w;
        scale = std::ldexp(1.f, int(b[0]) - 128);
        for (int j = 0; j < 32; ++j) code[j] = DecMxfp4::values[(b[1 + j % 16] >> (4 * (j / 16))) & 15];
      } else if (t == IqType::q3_k) {
        const int h = w[108] + 256 * w[109], e = (h >> 10) & 31;
        const float d = std::ldexp(float((h & 1023) + (e ? 1024 : 0)), std::max(1, e) - 25) * (h >> 15 ? -1.f : 1.f);
        auto factor = [&](int i) {
          const int lo = (w[96 + i % 8] >> (i < 8 ? 0 : 4)) & 15;
          const int hi = (w[104 + i % 4] >> (2 * (i / 4))) & 3;
          return d * float(lo + 16 * hi - 32);
        };
        scale = factor(2 * q);
        second = factor(2 * q + 1);
        for (int j = 0; j < 32; ++j) {
          const int v = (w[32 + 32 * (q / 4) + j] >> (2 * (q % 4))) & 3;
          code[j] = v - ((w[j] >> q) & 1 ? 0 : 4);
        }
      } else {
        const int h = w[0] + 256 * w[1], e = (h >> 10) & 31;
        const float d = std::ldexp(float((h & 1023) + (e ? 1024 : 0)), std::max(1, e) - 25) * (h >> 15 ? -1.f : 1.f);
        const bool small = t == IqType::iq3_xxs;
        uint32_t meta;
        std::memcpy(&meta, w + 66 + 4 * q, 4);
        const int sc = small ? int(meta >> 28) : (w[106 + q / 2] >> (4 * (q % 2))) & 15;
        scale = d * (2 * sc + 1) * (small ? 0.25f : 1.f);
        for (int j = 0; j < 32; ++j) {
          const int index = w[2 + 8 * q + j / 4];
          const int high = (w[66 + q] >> (j / 4)) & 1;
          const auto v = small ? iq::iq3xxs_grid[index] : iq::iq3s_grid[index + high * 256];
          const int sign = small ? iq::ksigns_iq2xs[(meta >> (7 * (j / 8))) & 127] : w[74 + 4 * q + j / 8];
          code[j] = int((v >> (8 * (j % 4))) & 255) * ((sign >> (j % 8)) & 1 ? -1 : 1);
        }
      }
      for (int j = 0; j < 32; j += 2) {
        float dp = std::fma(float(code[j + 1]), bf(x[q * 32 + j + 1]), 0.f);
        dp = std::fma(float(code[j]), bf(x[q * 32 + j]), dp);
        lanes[j / 2] = std::fma(dp, t == IqType::q3_k && j >= 16 ? second : scale, lanes[j / 2]);
      }
    }
  }
  for (int gap = 8; gap; gap /= 2)
    for (int i = 0; i < gap; ++i) lanes[i] += lanes[i + gap];
  return lanes[0];
}

void parallel_test() {
  constexpr size_t columns = 256 * 16, stride = 17;
  std::vector<uint8_t> w(columns * stride);
  for (size_t i = 0; i < columns; ++i) {
    w[i * stride] = uint8_t(i / 16);
    w[i * stride + 1] = uint8_t((i % 16) | ((15 - i % 16) << 4));
  }
  uint16_t lo[32]{}, hi[32]{};
  lo[0] = hi[16] = 0x3f80;  // bf16 1
  const uint16_t *x[] = {lo, hi};
  std::vector<float> out(2 * columns);
  auto run = [&](int node) {
    gemm_avx2(IqType::mxfp4, w.data(), stride, 1, x, 2, numa_tiles(256, node, 2, 0, 1), out.data(), columns);
  };
  std::jthread worker(run, 1);
  run(0);
  worker.join();
  for (size_t i = 0; i < columns; ++i) {
    float b[32];
    DecMxfp4::block(w.data() + i * stride, b);
    CHECK(std::bit_cast<uint32_t>(out[i]) == std::bit_cast<uint32_t>(b[0]));
    CHECK(std::bit_cast<uint32_t>(out[columns + i]) == std::bit_cast<uint32_t>(b[16]));
  }
}

void tile_test(IqType t, int blocks) {
  std::mt19937 rng(1234);
  const int k = blocks * iq_native_weights(t);
  std::vector<uint16_t> inputs(32 * k);
  const uint16_t *x[32];
  for (int r = 0; r < 32; ++r) {
    x[r] = inputs.data() + r * k;
    for (int j = 0; j < k; ++j) inputs[r * k + j] = uint16_t((rng() & 0x807f) | ((112 + rng() % 30) << 7));
  }
  const int stride = blocks * iq_native_bytes(t) + (t == IqType::mxfp4 ? 0 : 3);
  std::vector<uint8_t> weights(16 * stride);
  for (auto &v : weights) v = uint8_t(rng());
  for (int i = 0; i < 16; ++i)
    for (int sb = 0; sb < blocks; ++sb) {
      auto *w = weights.data() + i * stride + sb * iq_native_bytes(t);
      if (t == IqType::mxfp4) {
        w[0] = uint8_t(i ? 115 + rng() % 20 : sb % 2);
      } else {
        auto &high = w[t == IqType::q3_k ? 109 : 1];
        high = uint8_t(i ? (high & 0x9f) | 0x20 : 0);
      }
    }
  float result[32][16], expected[32][16];
  for (int r = 0; r < 32; ++r)
    for (int i = 0; i < 16; ++i)
      expected[r][i] = reference(t, weights.data() + i * stride, x[r], blocks);
  for (int rows = 1; rows <= 32; ++rows) {
    rows16_avx2(t, weights.data(), stride, blocks, x, rows, result);
    CHECK(std::memcmp(expected, result, rows * sizeof(result[0])) == 0);
  }
  if (k == 5120) {
    // TP8 pool jobs can own only the first twelve columns of this tile.
    for (int rows : {1, 4, 32}) {
      std::memset(result, 0, sizeof result);
      rows16_avx2(t, weights.data(), stride, blocks, x, rows, result, 12);
      for (int r = 0; r < rows; ++r) {
        CHECK(std::memcmp(expected[r], result[r], 12 * sizeof(float)) == 0);
        for (int i = 12; i < 16; ++i) CHECK(std::bit_cast<uint32_t>(result[r][i]) == 0);
      }
    }
  }
  if (blocks == 2 || blocks == 3) {
    const int cards = blocks == 2 ? 8 : 4;
    const auto full = inputs;
    for (int card = 0; card < cards; ++card) {
      const int first = card * (8 / cards), end = first + 72 / cards;
      for (int r = 0; r < 32; ++r) {
        auto *p = inputs.data() + r * k;
        std::fill_n(p, k, uint16_t{0});
        std::copy_n(full.data() + r * k + first * 32, (end - first) * 32, p + first * 32);
      }
      for (int r = 0; r < 32; ++r)
        for (int i = 0; i < 16; ++i)
          expected[r][i] = reference(t, weights.data() + i * stride, x[r], blocks);
      for (int rows = 1; rows <= 32; ++rows) {
        rows16_avx2(t, weights.data(), stride, blocks, x, rows, result, 16, {first, end});
        CHECK(std::memcmp(expected, result, rows * sizeof(result[0])) == 0);
      }
    }
  }
}

}  // namespace

int main() {
  palette_test();
  for (int blocks : {9, 18, 160}) device_palette_test(blocks);
  for (int tp : {4, 8}) device_budget_test(tp);
  for (int tp : {4, 8})
    for (auto t : {IqType::mxfp4, IqType::iq2_xxs, IqType::iq3_xxs}) compact_test(tp, t);
  policy_test();
  budget_test(8, 1619251200, 12763392, 33505502976ull);
  budget_test(4, 1448394752, 7397504, 33321811840ull);
  budget_test(4, 1294217216, 5366016, 33165602816ull);
  ring_test();
  int next = 0;
  for (int node = 0; node < 2; ++node)
    for (int worker = 0; worker < 48; ++worker) {
      auto tiles = numa_tiles(321, node, 2, worker, 48);
      CHECK(tiles.begin == next && tiles.end >= tiles.begin);
      next = tiles.end;
    }
  CHECK(next == 321);
  if (!avx2_available()) {
    std::puts("Host policies passed. Skipped AVX2/FMA on this CPU.");
    return 0;
  }
  parallel_test();
  for (int blocks : {9, 18, 160}) tile_test(IqType::mxfp4, blocks);
  for (auto t : {IqType::iq3_xxs, IqType::iq3_s, IqType::q3_k})
    for (int blocks : {2, 3, 20}) tile_test(t, blocks);
  std::puts("Host policies passed. AVX2/FMA matches scalar bits for four formats and R=1..32.");
}
