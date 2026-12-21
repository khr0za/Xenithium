// Host coverage for the same row compaction and cold masks used by decode.
#include "../src/arch/deepseek41/engram_table.hpp"
#include "xenithium/kernels/moe/hobbit_pack.hpp"
#include "xenithium/kernels/moe/moe_cpu.hpp"
#include "xenithium/kernels/moe/moe_offload.hpp"
#include "xenithium/kernels/moe/moe_prune.hpp"

#include <cmath>
#include <cstdio>
#include <numeric>
#include <random>
#include <stdexcept>

namespace {
using namespace xenithium::kernels::splitmoe;
#define CHECK(c) do { if (!(c)) throw std::runtime_error(#c); } while (false)

struct Route {
  uint32_t mask[12]{};
  uint32_t mask_hi[3][12]{};
  int row_n[64]{};
  int16_t row_slot[64][6]{};
  float weight[64][12]{};
  float topw[64][6]{};
};

void defaults() {
  for (int rows = 1; rows <= 64; ++rows) CHECK(!filter_active(rows, 0, 0.f));
  CHECK(!filter_active(1, 32, 0.f));
  CHECK(!filter_active(16, 0, 1.f));
  CHECK(filter_active(2, 32, 0.f));
  CHECK(filter_active(1, 0, .9f));
  CHECK(!shadow_active(false, .2f) && !shadow_active(true, 0.f));

  Route rt;
  rt.mask[0] = 0xffffffffu;
  const auto cpu = split_slot(rt, 0, true, false, 0.f);
  const auto gpu = split_slot(rt, 0, false, false, 0.f);
  CHECK(cpu.cpu == rt.mask[0] && !cpu.proxy && !cpu.gpu);
  CHECK(gpu.gpu == rt.mask[0] && !gpu.proxy && !gpu.cpu);
}

void pruning() {
  const auto divide = [](float total, float kept) { return total / kept; };
  // ASET retains 15/16 of a mass of 2, with two equal tail weights.
  int32_t ids[6] = {5, 1, 0, 3, 2, 4};
  float weights[6] = {.0625f, .5f, .875f, .125f, .375f, .0625f};
  const int n = aset_prefix(ids, weights, 6, 2.f, .90f, divide);
  CHECK(n == 4 && ids[0] == 0 && ids[1] == 1 && ids[2] == 2 && ids[3] == 3);
  CHECK(weights[4] == 0 && weights[5] == 0);
  CHECK(std::abs(std::accumulate(weights, weights + n, 0.f) - 2.f) < 1e-6f);
  CHECK(std::abs(weights[0] - .875f * 16.f / 15.f) < 1e-6f);

  // At p=0.95 only one of the two tied tails survives. Lower expert id wins.
  int32_t ties[6] = {0, 1, 2, 3, 5, 4};
  float tw[6] = {.875f, .5f, .375f, .125f, .0625f, .0625f};
  CHECK(aset_prefix(ties, tw, 6, 2.f, .95f, divide) == 5);
  CHECK(ties[4] == 4 && tw[5] == 0.f);
  CHECK(std::abs(std::accumulate(tw, tw + 5, 0.f) - 2.f) < 1e-6f);

  // Row zero pins 0..3. The remaining two places go to 7 and 9. Expert 8
  // is a cold dropped expert, 6 is a hot dropped expert, 1 and 7 are cold.
  int32_t draft[6] = {8, 1, 6, 7, 9, 3};
  float dw[6] = {.25f, .375f, .25f, .625f, .375f, .125f};
  const auto keep = [](int e) { return e < 4 || e == 7 || e == 9; };
  const int kept = compact_budget(draft, dw, 6, 2.f, keep, divide);
  CHECK(kept == 4 && draft[0] == 1 && draft[1] == 7 && draft[2] == 9 && draft[3] == 3);
  CHECK(dw[0] == .5f && dw[2] == .5f && dw[4] == 0 && dw[5] == 0);
  CHECK(std::abs(std::accumulate(dw, dw + kept, 0.f) - 2.f) < 1e-6f);

  Route rt;
  for (int j = 0; j < n; ++j) rt.mask[ids[j]] |= 1;
  for (int j = 0; j < kept; ++j) rt.mask[draft[j]] |= 2;
  constexpr uint32_t expected[12] = {1, 3, 1, 3, 0, 0, 0, 2, 0, 2, 0, 0};
  for (int u = 0; u < 12; ++u) {
    const bool cold = u == 1 || u == 7 || u == 8;
    const auto mixed = split_slot(rt, u, cold, false, 0.f);
    const auto resident = split_slot(rt, u, false, false, 0.f);
    CHECK(mixed.cpu == (cold ? expected[u] : 0u));
    CHECK((mixed.gpu | mixed.cpu) == expected[u] && resident.gpu == expected[u]);
    CHECK(!(mixed.gpu & mixed.cpu) && !mixed.proxy);
  }
  // All 64 membership masks for a six-expert row, including an empty
  // intersection and the all-kept case. Preserve rank and the original mass.
  for (unsigned mask = 0; mask < 64; ++mask) {
    int32_t order[6] = {0, 1, 2, 3, 4, 5};
    float w[6] = {1.f, 2.f, 3.f, 4.f, 5.f, 6.f};
    const int count = compact_budget(order, w, 6, 21.f, [=](int id) { return (mask >> id) & 1u; }, divide);
    int sum = 0, pos = 0;
    for (int j = 0; j < 6; ++j) {
      if (!(mask & (1u << j))) continue;
      CHECK(order[pos++] == j);
      sum += j + 1;
    }
    CHECK(count == pos);
    for (int j = 0; j < count; ++j) CHECK(std::abs(w[j] - 21.f * (order[j] + 1) / sum) < 2e-6f);
    for (int j = count; j < 6; ++j) CHECK(w[j] == 0.f);
  }
  CHECK(compact_budget(draft, dw, kept, 2.f, [](int) { return false; }, divide) == 0);
  for (float w : dw) CHECK(w == 0.f);
}

void mixed_rows() {
  Route rt;
  // One expert, different ownership per row. Include an exact boundary and bit 31.
  rt.mask[1] = 0x80000007u;
  for (int r : {0, 1, 2, 31}) {
    const float w = r == 0 ? 1.75f : r == 1 ? .25f : .125f;
    rt.row_n[r] = 2;
    rt.weight[r][1] = rt.topw[r][0] = w;
    rt.topw[r][1] = 2.f - w;
  }
  const auto m = split_slot(rt, 1, true, true, .125f);
  CHECK(!m.gpu && m.cpu == 3u && m.proxy == 0x80000004u);
  CHECK(split_slot(rt, 1, true, false, .125f).cpu == rt.mask[1]);
  CHECK(split_slot(rt, 1, false, true, .125f).gpu == rt.mask[1]);
  CHECK(split_slot(rt, 1, true, true, 1.f).cpu == 1u);
  rt.weight[2][1] = rt.topw[2][0] = rt.topw[2][1] = 1.f;
  CHECK(split_slot(rt, 1, true, true, 1.f).cpu == 5u);
}

void wide_rows() {
  using xenithium::kernels::MoeCpuMail;
  using xenithium::kernels::kMoeCpuRows;
  MoeCpuMail mail{};
  mail.row_pitch = kMoeCpuRows;
  // Reuse a full mailbox for successively shorter batches. A short request
  // must ignore the previous upper mask and retain the 64-row output pitch.
  for (int rows = 64; rows >= 1; --rows) {
    Route rt;
    mail.rows = rows;
    uint64_t expected = 0, proxies = 0;
    for (int r = 0; r < rows; ++r) {
      (r < 32 ? rt.mask[7] : rt.mask_hi[0][7]) |= 1u << (r & 31);
      const bool proxy = (r % 3) == 1;
      if (proxy) proxies |= uint64_t{1} << r;
      else expected |= uint64_t{1} << r;
      const float w = proxy ? .0625f : .125f;
      rt.weight[r][7] = rt.topw[r][1] = w;
      rt.topw[r][0] = 1.f - w;
      rt.row_n[r] = 2;
      rt.row_slot[r][0] = 2;
      rt.row_slot[r][1] = 7;
      CHECK(proxy_entry(rt, 7, r, 64, 6) == r * 7 + 1);
      if (r < 32) CHECK(proxy_entry(rt, 7, r, 32, 6) == 7 * 32 + r);
    }
    const auto lo = split_slot(rt, 7, true, true, .125f);
    const auto hi = split_slot(rt, 7, true, true, .125f, 1);
    CHECK(!(lo.cpu & lo.proxy) && !(hi.cpu & hi.proxy));
    CHECK((lo.cpu | lo.proxy) == rt.mask[7] && (hi.cpu | hi.proxy) == rt.mask_hi[0][7]);
    CHECK(xenithium::kernels::moe_cpu_mask(lo.proxy, hi.proxy) == proxies);
    mail.mask[0] = lo.cpu;
    if (rows > 32) mail.mask_hi[0] = hi.cpu;
    CHECK(mail.pitch() == 64 && mail.row_mask(0) == expected);
  }
  Route upper;
  upper.mask_hi[0][3] = 0x80000001u;
  CHECK(split_slot(upper, 3, false, false, 0.f, 1).gpu == 0x80000001u);
  CHECK(split_slot(upper, 3, true, false, .5f, 1).cpu == 0x80000001u);
}

void ranked_placement() {
  // Use the same reads-per-byte ordering as the store. The first layer is on the other PP stage.
  const std::vector<double> rank{999, 999, 999, 999, 1, 7, 7, 9, 0, 8, 16, 0};
  std::vector<double> scores;
  const auto hot = xenithium::arch::common::iq_ranked_hot({10, 10, 20}, 4, 4, 50, rank, 1, 3, scores);
  CHECK(hot == std::vector<size_t>({7, 10, 5, 6}));
  const auto resident = [&](int m, int e) {
    return std::find(hot.begin(), hot.end(), static_cast<size_t>(4 * m + e)) != hot.end();
  };
  const auto shadows = hobbit_picks(1, 3, 4, 3, rank, resident);
  CHECK(shadows.size() == 3);
  CHECK(shadows[0] == std::make_pair(1, 0) && shadows[1] == std::make_pair(2, 1));
  CHECK(shadows[2] == std::make_pair(2, 0));
  for (const auto &[m, e] : shadows) CHECK(!resident(m, e));
  CHECK(hobbit_picks(1, 3, 4, 0, rank, resident).empty());
  CHECK(hobbit_picks(1, 3, 4, 10, rank, [](int, int) { return true; }).empty());
}

void packing() {
  constexpr size_t table = 40 * 384 * 8, slot = 3 * 5120 * 288 / 32 * kHobbitBlockBytes;
  CHECK(hobbit_capacity(512u << 20, 0, table, slot) == 388);
  CHECK(hobbit_capacity(2u << 30, 1u << 30, table, slot) == 388);
  CHECK(hobbit_capacity(2u << 30, 1u << 30, table, slot * 2) == 194);
  CHECK(hobbit_capacity(512u << 20, 0, table, slot * 2) == 194);
  CHECK(hobbit_capacity(0, 1, table, slot) == 0);
  CHECK(hobbit_capacity(table + slot + 15, 16, table, slot) == 0);
  CHECK(hobbit_capacity(table + slot + 16, 16, table, slot) == 1);
  std::mt19937 rng(47);
  // E2M1 codes for -3, -1, +1, +3. Guarantee both magnitudes in every block.
  constexpr int nibble[] = {13, 10, 2, 5};
  for (int e = 100; e < 142; ++e) {
    uint8_t src[17]{}, dst[kHobbitBlockBytes]{};
    src[0] = static_cast<uint8_t>(e);
    int levels[32];
    for (int j = 0; j < 32; ++j) {
      const int code = j < 4 ? j : static_cast<int>(rng() % 4);
      src[1 + j % 16] |= nibble[code] << (4 * (j / 16));
      levels[j] = 2 * code - 3;
    }
    hobbit_pack_block(src, dst);
    CHECK((dst[0] + 256 * dst[1]) == e * 128);
    for (int j = 0; j < 32; ++j) CHECK(hobbit_level(dst[2 + j / 4], j % 4) == levels[j]);
  }
}
}  // namespace

int main() {
  defaults();
  pruning();
  mixed_rows();
  wide_rows();
  ranked_placement();
  packing();
  std::puts("PASS: defaults, ASET and MoE-Spec, HOBBIT, 1-64 rows, ranked scratch, placement, VRAM guard and packing");
}
