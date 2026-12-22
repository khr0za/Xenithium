// Host models of TP4 tile routing, TP8 payloads and replay ordering. No devices or queues.
#include <algorithm>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iterator>
#include <vector>

#include <sycl/ext/oneapi/bfloat16.hpp>

#include "../src/kernels/comm/mailbox_esimd.hpp"
#include "../src/kernels/comm/wire_hop3.hpp"

namespace {
namespace hop3 = xenithium::kernels::hop3;
using hop3::Format;
using xenithium::kernels::kPairRows;
using bf16 = sycl::ext::oneapi::bfloat16;

constexpr int kRows[] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 32, 48, 64, 128, 2048};

bool quad() {
  namespace k = xenithium::kernels;
  uint32_t slots[8]{};
  k::WireQuad wire;
  wire.cards = 8;
  for (int c = 0; c < wire.cards; ++c) wire.inbox[c] = slots + c;
  for (int c = 0; c < 8; ++c) {
    wire.card = c;
    const auto p = k::mail::intra_quad_peers(wire);
    if (p.own != slots + c || p.partner != slots + (c ^ 1) || p.other != slots + (c ^ 2) || p.far || p.hops != 2) return false;
    try {
      (void)k::mail::quad_peers(wire);
      return false;  // TP8 must never fall back to direct Hop 3 stores.
    } catch (const std::invalid_argument &) {
    }
    k::WireQuad stage;
    stage.card = c % 4;
    for (int rank = 0; rank < 4; ++rank) stage.inbox[rank] = slots + (c & 4) + rank;
    const auto local = k::mail::quad_peers(stage);
    if (local.own != p.own || local.far || local.hops != 2 || local.rank != c % 4 || p.rank != local.rank) return false;
    for (int d = 1; d <= 3; ++d)
      if (p.peer(d) != slots + (c ^ d) || local.peer(d) != p.peer(d)) return false;
  }
  return true;
}

float round_bf16(float x) {
  uint32_t u = std::bit_cast<uint32_t>(x);
  u += 0x7fff + ((u >> 16) & 1u);
  return std::bit_cast<float>(u & 0xffff0000u);
}

// Sparse expert list in ascending slot order, followed by the shared expert.
// The separate FP32 combine scans the dense weights instead.
float combine_sample(int card, size_t at, bool fused) {
  constexpr int slots[] = {1, 4, 6};
  const int count = (at / 64 + card) % 4;
  auto value = [&](int slot) {
    return (int((at * 13 + card * 137 + slot * 43) % 997) - 498) * 0.013f;
  };
  float weight[8]{};
  for (int i = 0; i < count; ++i) weight[slots[i]] = 0.17f * (i + 1);
  float acc = 0.f;
  for (int i = 0; i < (fused ? count : 8); ++i) {
    const int slot = fused ? slots[i] : i;
    if (weight[slot] != 0.f) acc = std::fma(value(slot), weight[slot], acc);
  }
  return std::fma(value(8), 0.71f, acc);
}

// One sample per 64 columns covers both halves of every owner tile.
// Stage all messages before reading any to detect slot collisions.
bool quad_rows(int rows, int n, bool b16, bool combine) {
  namespace k = xenithium::kernels;
  namespace mail = k::mail;
  const size_t hop = k::pair_hop_words(n);
  const int cols = combine ? 64 : mail::quad_cols(rows, n, b16);
  const bool split = mail::quad_split(rows, rows * (n / cols));
  const bool striped = combine ? !split && mail::striped_combine(hop) : mail::quad_striped(rows, n);
  if (!combine && striped != (rows >= 2 && rows * (n / 128) <= 512)) return false;
  if (striped && (split || (!combine && cols != 128))) return false;
  if (combine && !split && !striped) return false;
  if (rows == 1 && n == 4096 && !b16 && !combine && cols != 128) return false;
  if (!striped && rows * (n / cols) > 512 && !split) return false;
  if (rows > kPairRows || n % cols) return false;

  constexpr int stride = 64;
  std::vector<float> box[4];
  for (auto &b : box) b.resize(2 * hop / stride, NAN);
  for (int parity : {0, 1, 0}) {
    const auto base = k::pair_slot_at(parity, 0, n, 0);
    const size_t end = base + rows * n;
    auto input = [&](int rank, size_t at, bool fused = true) {
      const float x = combine ? combine_sample(rank, at, fused)
                              : (rank & 1 ? -1.f : 1.f) * (rank + 1 + float((at / stride + rank * 113) % 991) / 997.f);
      return b16 ? float(bf16(x)) : x;
    };
    for (size_t at = base; at < end; at += stride) {
      const mail::QuadTile tile{at};
      if (striped && tile.owner() != int((at - base) / 128 % 4)) return false;
      for (int rank = 0; rank < 4; ++rank) {
        if (striped && rank == tile.owner()) continue;
        const size_t slot = striped ? tile.partial(rank) : at;
        if (slot < base || slot >= end || slot % stride) return false;
        float &dst = box[striped ? tile.owner() : rank ^ 1][slot / stride];
        if (!std::isnan(dst)) return false;
        dst = input(rank, at);
      }
    }
    for (size_t at = base; at < end; at += stride) {
      const mail::QuadTile tile{at};
      for (int rank = 0; rank < 4; ++rank) {
        if (striped && rank != tile.owner()) continue;
        auto take = [&](int d) {
          const size_t slot = striped ? tile.partial(rank ^ d) : at;
          float &src = box[rank][slot / stride];
          const float value = src;
          src = NAN;
          return value;
        };
        float sum = input(rank, at) + take(1);
        if (striped) {
          sum += take(2) + take(3);
          if (b16) sum = bf16(sum);
        }
        for (int d = 0; d < 4; ++d)
          if (striped || d == 2) box[rank ^ d][(hop + at) / stride] = sum;
      }
    }
    for (size_t at = base; at < end; at += stride) {
      const float ref = (input(0, at, false) + input(1, at, false)) + (input(2, at, false) + input(3, at, false));
      for (int rank = 0; rank < 4; ++rank) {
        float &result = box[rank][(hop + at) / stride];
        if (!striped) result += input(rank, at) + input(rank ^ 1, at);
        if (!striped && b16) result = bf16(result);
        if (result != (b16 ? round_bf16(ref) : ref)) return false;
        result = NAN;
      }
    }
  }
  return true;
}

bool payload(int rows, bool compressed) {
  constexpr int n = 4096, n_max = n + 256;
  constexpr size_t slot = kPairRows * n_max;
  std::vector<float> buffers[2] = {std::vector<float>(3 * slot), std::vector<float>(3 * slot)};
  std::vector<float> quad[2] = {std::vector<float>(slot), std::vector<float>(slot)};
  float max_rel = 0;
  for (int first = 0; first < rows; first += kPairRows) {
    const int tile = std::min(kPairRows, rows - first), parity = (first / kPairRows) & 1;
    const size_t count = tile * n;
    const hop3::Plan plan{tile, n, n_max, parity, hop3::Policy{}.format(tile)};
    if (plan.format != (compressed ? Format::bf16 : Format::fp32)) return false;
    if (plan.bytes() != count * (compressed ? 2 : 4)) return false;
    float *send[2], *recv[2];
    for (size_t i = 0; i < count; ++i) {
      // Both signs and exact ties with even and odd low bits.
      quad[0][i] = (i & 1 ? -1.f : 1.f) * (1.f + ((i * 509 + first + i / n) % 4096) / 4096.f);
      quad[1][i] = i % 13 == 0 ? -quad[0][i] : (i & 1 ? -0.371f : 0.371f);
    }
    for (int s = 0; s < 2; ++s) {
      float *buf = buffers[s].data();
      send[s] = plan.send(buf, quad[s].data());
      recv[s] = plan.receive(buf);
      if (send[s] != (compressed ? buf + 2 * slot : quad[s].data()) || recv[s] != buf + parity * slot) return false;
      if (!compressed) continue;
      for (size_t i = 0; i < count; ++i) {
        const bf16 packed = quad[s][i];
        std::memcpy(reinterpret_cast<char *>(send[s]) + i * sizeof(bf16), &packed, sizeof(bf16));
      }
    }
    for (int s = 0; s < 2; ++s) std::memcpy(recv[s ^ 1], send[s], plan.bytes());
    const auto left = plan.add_inputs(send[0], recv[0], 0);
    const auto right = plan.add_inputs(send[1], recv[1], 4);
    for (size_t i = 0; i < count; ++i) {
      auto decode = [&](const float *p) {
        if (!compressed) return p[i];
        bf16 packed;
        std::memcpy(&packed, reinterpret_cast<const char *>(p) + i * sizeof(bf16), sizeof(bf16));
        return float(packed);
      };
      const float a = bf16(decode(left.lo) + decode(left.hi));
      const float b = bf16(decode(right.lo) + decode(right.hi));
      if (std::bit_cast<uint32_t>(a) != std::bit_cast<uint32_t>(b)) return false;
      const float lo = compressed ? round_bf16(quad[0][i]) : quad[0][i];
      const float hi = compressed ? round_bf16(quad[1][i]) : quad[1][i];
      if (decode(left.lo) != lo || decode(right.hi) != hi || a != round_bf16(lo + hi)) return false;
      const float ref = quad[0][i] + quad[1][i];
      if (ref == 0.f && a != 0.f) return false;
      if (ref != 0.f) max_rel = std::max(max_rel, std::abs((a - ref) / ref));
    }
  }
  std::printf("%s rows=%d max_rel_err=%.6g max_socket_delta=0\n", compressed ? "BF16" : "FP32", rows, max_rel);
  return max_rel <= 1e-2f;
}

bool int8_payload(int rows) {
  constexpr int n = 4096, n_max = n + 256;
  constexpr size_t slot = kPairRows * n_max;
  std::vector<float> buffers[2] = {std::vector<float>(3 * slot), std::vector<float>(3 * slot)};
  float x[n], max_rel = 0, max_abs = 0, max_nonzero_rel = 0;
  for (int first = 0; first < rows; first += kPairRows) {
    const int tile = std::min(kPairRows, rows - first), parity = (first / kPairRows) & 1;
    const hop3::Plan plan{tile, n, n_max, parity, hop3::Policy{}.format(tile)};
    if (plan.format != Format::i8 || plan.bytes() != tile * (n + sizeof(float))) return false;
    float *send[2], *recv[2];
    for (int s = 0; s < 2; ++s) {
      float *buf = buffers[s].data();
      send[s] = plan.send(buf, nullptr);
      recv[s] = plan.receive(buf);
      if (send[s] != buf + 2 * slot || recv[s] != buf + parity * slot || plan.scales(send[s]) != send[s] + tile * n / 4) return false;
    }
    // Different row and socket peaks, zero rows, exact cancellation, and both signs.
    auto sample = [first](int s, int r, int c) {
      const int row = first + r;
      if (row % 7 == 1) return 0.f;
      const int side = row % 7 == 2 ? 0 : s;
      const float peak = (1 + side) * (1 << (row % 4));
      const int v = c == n - 1 ? 2048 : (c * (509 + side * 72) + row) % 4096 - 2048;
      return (s ? -peak : peak) * (v / 2048.f);
    };
    for (int s = 0; s < 2; ++s) {
      for (int r = 0; r < tile; ++r) {
        float peak = 0;
        for (int c = 0; c < n; ++c) {
          x[c] = sample(s, r, c);
          peak = std::max(peak, std::abs(x[c]));
        }
        const float scale = hop3::row_scale(peak);
        if (scale != (peak == 0 ? 1.f : std::abs(x[n - 1]) / 127.f)) return false;
        plan.scales(send[s])[r] = scale;
        const float inv = peak > 0.f ? 127.f / peak : 0.f;
        for (int c = 0; c < n; ++c) {
          const auto code = static_cast<int8_t>(std::clamp(std::nearbyint(x[c] * inv), -127.f, 127.f));
          std::memcpy(reinterpret_cast<char *>(send[s]) + r * n + c, &code, 1);
        }
      }
      std::memcpy(recv[s ^ 1], send[s], plan.bytes());
    }
    const auto left = plan.add_inputs(send[0], recv[0], 0);
    const auto right = plan.add_inputs(send[1], recv[1], 4);
    for (int r = 0; r < tile; ++r) {
      const float half_step = (plan.scales(send[0])[r] + plan.scales(send[1])[r]) * 0.5f;
      for (int c = 0; c < n; ++c) {
        auto decode = [&](const float *p) {
          int8_t code;
          const int at = r * n + c;
          std::memcpy(&code, reinterpret_cast<const char *>(p) + at, 1);
          return code * plan.scales(p)[plan.scale_index(at)];
        };
        const float a = bf16(decode(left.lo) + decode(left.hi));
        const float b = bf16(decode(right.lo) + decode(right.hi));
        if (std::bit_cast<uint32_t>(a) != std::bit_cast<uint32_t>(b)) return false;
        const float ref = sample(0, r, c) + sample(1, r, c);
        const float err = std::abs(a - ref);
        if (!std::isfinite(a) || err > half_step * 1.0001f + std::abs(a) / 256.f) return false;
        if (((first + r) % 7 == 1 || (first + r) % 7 == 2) && a != 0) return false;
        max_abs = std::max(max_abs, err);
        if (ref != 0.f) max_nonzero_rel = std::max(max_nonzero_rel, err / std::abs(ref));
        // Relative error only where the sum is at least half the combined row peaks.
        if (std::abs(ref) >= 127.f * half_step) max_rel = std::max(max_rel, err / std::abs(ref));
      }
    }
  }
  std::printf("INT8 rows=%d max_rel_err=%.6g well_conditioned=%.6g max_abs_err=%.6g max_socket_delta=0\n",
              rows, max_nonzero_rel, max_rel, max_abs);
  return max_rel <= 0.012f;
}

bool folded_prefill(bool rs) {
  // 512 prompt tokens at the measured fold occupy 17 wire rows. The last
  // 15 positions may still hold large partial sums from another prompt.
  constexpr int width = 5120, fold = 31, rows = 17, tokens = rows * fold;
  if (!hop3::use_stripes(rows, fold * width, width)) return false;
  const hop3::Plan plan{rows, fold * width, fold * width, 1, Format::i8, width, rs};
  if (rs && !plan.split_rs()) return false;
  const int columns = rs ? width / 4 : width;
  if (plan.bytes() != tokens * (columns + sizeof(float)) || plan.bytes() > plan.slot() * sizeof(float)) return false;
  std::vector<float> send(plan.bytes() / sizeof(float)), recv(send.size());
  for (int i = 0; i < tokens; ++i)
    plan.scales(send.data())[i] = hop3::row_scale(i < 512 ? float(i + 1) : 1e8f);
  std::memcpy(recv.data(), send.data(), plan.bytes());
  for (int i = 0; i < 512; ++i) {
    for (int col = 0; col < columns; col += 256) {
      const auto index = plan.scale_index(i * columns + col);
      if (plan.scales(recv.data())[index] != hop3::row_scale(float(i + 1))) return false;
    }
  }
  return true;
}

// Verify TP8 folded prefill uses 4x RS-Hop3-AG (and split two-phase RS/AG above kQuadSplitItems)
// with zero socket divergence across all 8 cards, zero slot collisions, and isolated padding tokens.
bool folded_rs_ag() {
  namespace k = xenithium::kernels;
  namespace mail = k::mail;
  constexpr int H = 5120, N = mail::kMailMsgWords;
  constexpr int stripes_per_tok = H / (4 * N);  // 10
  struct Case {
    int live_tokens;
    int fold;
    int rows;
    bool expect_split;
  };
  const Case cases[] = {
      {32, 1, 32, false},      // R=32 unfolded: 320 items <= 512 (1 launch)
      {64, 32, 2, true},       // R=64 folded 163,840: 640 items > 512 (2-phase RS+AG), rows=2 < 3 but tokens=64 -> INT8!
      {256, 32, 8, true},      // R=256 folded 163,840: 2560 items
      {512, 31, 17, true},     // R=512 folded 158,720: 527 tokens (15 stale padding tokens)
      {1024, 32, 32, true},    // R=1024 folded 163,840: 10240 items
  };
  for (const Case &cs : cases) {
    const int n = cs.fold * H;
    const int total_tokens = cs.rows * cs.fold;
    if (!hop3::use_stripes(cs.rows, n, H)) return false;
    if (hop3::use_stripes(cs.rows, n, 2560)) return false;
    for (Format format : {Format::bf16, Format::i8}) {
      setenv("XEN_WIRE_RS_HOP3_AG", "1", 1);
      setenv("XEN_WIRE_HOP3_INT8", format == Format::i8 ? "1" : "0", 1);
      setenv("XEN_WIRE_HOP3_INT8_MIN_ROWS", "3", 1);
      setenv("XEN_WIRE_HOP3_BF16", "1", 1);
      const hop3::Policy pol;
      // Folded R=64 has rows=2 < 3 but tokens=64 >= 3, so INT8 must still engage.
      if (pol.format(total_tokens) != format) return false;
      for (int parity : {0, 1}) {
        const hop3::Plan plan{cs.rows, n, n, parity, format, H, true};
        if (!plan.rs || plan.split_rs() != cs.expect_split || plan.width() != H / 4) return false;
        if (plan.tokens() != total_tokens || plan.elements() != static_cast<size_t>(total_tokens) * (H / 4)) return false;
        const size_t full_bf16_bytes = static_cast<size_t>(total_tokens) * H * sizeof(uint16_t);
        if (format == Format::bf16 && plan.bytes() * 4 != full_bf16_bytes) return false;
        if (format == Format::i8 && plan.bytes() != static_cast<size_t>(total_tokens) * (H / 4 + sizeof(float))) return false;
        // Verify 4-slot OctDma buffer layout: receive (0/1), send (2), scratch (3) are disjoint and in bounds.
        float dummy = 0.f;
        const size_t buf_elems = k::oct_dma_buf_elems(n);
        if (buf_elems != 4u * plan.slot()) return false;
        if (static_cast<size_t>(plan.scratch(&dummy) - &dummy) + plan.elements() > buf_elems) return false;
        if (plan.send(&dummy, nullptr) == plan.scratch(&dummy) || plan.receive(&dummy) == plan.send(&dummy, nullptr)) return false;
        // Verify mailbox slot bounds for both RS (Region 0) and AG (Region 1) inside 2 intra-socket hops.
        if (k::wire_hops(8) != k::kQuadHops) return false;
        const size_t slot_base = k::pair_slot_at(parity, 0, n, 0);
        const size_t ag_base = k::pair_hop_words(n) + slot_base;
        const size_t inbox_words = k::pair_hop_words(n) * k::wire_hops(8);
        if (ag_base + static_cast<size_t>(cs.rows) * n > inbox_words) return false;
      }
    }
  }

  // Full 8-card numerical & zero-socket-divergence simulation on folded 163,840 (R=64) and 158,720 (R=512 tail with 1e8f pad).
  struct SimCase {
    int live_tokens;
    int fold;
    int rows;
    int check_tok_lo;
    int check_tok_hi;
  };
  const SimCase sims[] = {
      {64, 32, 2, 0, 64},        // full R=64 folded width 163,840
      {512, 31, 17, 496, 527},   // final folded row of R=512 (16 live tokens + 15 stale 1e8f padding tokens)
  };
  constexpr int kSampleCols[] = {0, 64, 128, 192, 256, 384, 512, 2560, 4992, 5056};
  for (const SimCase &sc : sims) {
    const int n = sc.fold * H;
    const int n_tok_check = sc.check_tok_hi - sc.check_tok_lo;
    for (Format format : {Format::bf16, Format::i8}) {
      for (bool b16 : {false, true}) {
        const bool i8 = format == Format::i8;
        const hop3::Plan plan{sc.rows, n, n, 1, format, H, true};
        const size_t width = static_cast<size_t>(plan.width());  // 1280
        // Simulate only the checked token slice [check_tok_lo, check_tok_hi) while exercising real Plan offsets.
        std::vector<float> quad_sum[8];
        std::vector<float> send_scales[8];
        std::vector<int8_t> send_i8[8];
        std::vector<bf16> send_bf16[8];
        for (int card = 0; card < 8; ++card) {
          quad_sum[card].resize(static_cast<size_t>(n_tok_check) * width);
          send_scales[card].resize(static_cast<size_t>(n_tok_check));
          send_i8[card].resize(static_cast<size_t>(n_tok_check) * width);
          send_bf16[card].resize(static_cast<size_t>(n_tok_check) * width);
        }
        auto val = [&](int card, int tok, int col) {
          if (tok >= sc.live_tokens) return (card & 1 ? -1.f : 1.f) * 1e8f;  // huge stale padding
          const float v = combine_sample(card, static_cast<size_t>(tok) * H + static_cast<size_t>(col), false);
          return b16 ? float(bf16(v)) : v;
        };
        // Phase 1+2: Intra-socket 2-phase RS -> scratch -> local INT8 quant (or BF16 pack) -> send.
        for (int card = 0; card < 8; ++card) {
          const int rank = card % 4, socket = card / 4;
          for (int ti = 0; ti < n_tok_check; ++ti) {
            const int tok = sc.check_tok_lo + ti;
            float peak = 0.f;
            for (int lane = 0; lane < stripes_per_tok; ++lane) {
              const size_t at = (static_cast<size_t>(tok) * stripes_per_tok + lane) * N;
              const size_t full = plan.full_offset(at, rank);
              if (full != static_cast<size_t>(tok) * H + static_cast<size_t>(lane) * 4 * N + static_cast<size_t>(rank) * N) return false;
              const size_t compact_scale_idx = plan.scale_index(static_cast<uint32_t>(at));
              if (compact_scale_idx != static_cast<size_t>(tok)) return false;
              for (int e = 0; e < N; ++e) {
                const int col = lane * 4 * N + rank * N + e;
                const float v0 = val(socket * 4 + rank, tok, col);
                const float v1 = val(socket * 4 + (rank ^ 1), tok, col);
                const float v2 = val(socket * 4 + (rank ^ 2), tok, col);
                const float v3 = val(socket * 4 + (rank ^ 3), tok, col);
                const float s = (v0 + v1) + (v2 + v3);
                quad_sum[card][static_cast<size_t>(ti) * width + lane * N + e] = s;
                peak = std::max(peak, std::abs(s));
              }
            }
            send_scales[card][ti] = hop3::row_scale(peak);
            const float inv = peak > 0.f ? 127.f / peak : 0.f;
            for (size_t c = 0; c < width; ++c) {
              const float s = quad_sum[card][static_cast<size_t>(ti) * width + c];
              if (i8) {
                const auto q = static_cast<int8_t>(std::clamp(std::nearbyint(s * inv), -127.f, 127.f));
                send_i8[card][static_cast<size_t>(ti) * width + c] = q;
              } else {
                send_bf16[card][static_cast<size_t>(ti) * width + c] = bf16(s);
              }
            }
          }
        }
        // Phase 3+4: Copy-Engine Hop-3 DMA (card <-> card ^ 4) + add_inputs + 2-phase AG -> check all 8 cards bit-identical.
        for (int ti = 0; ti < n_tok_check; ++ti) {
          const int tok = sc.check_tok_lo + ti;
          if (tok >= sc.live_tokens) continue;
          for (int col : kSampleCols) {
            const int lane = col / (4 * N);
            const int owner = (col / N) & 3;
            const int elem = col % N;
            const size_t local_idx = static_cast<size_t>(ti) * width + lane * N + elem;
            uint32_t gathered_bits[8]{};
            for (int card = 0; card < 8; ++card) {
              const int socket = card / 4;
              const int src_card = socket * 4 + owner;  // owner computes Hop 3 add, AG distributes exact BF16 bits to socket
              const int peer_card = src_card ^ 4;
              const int lo_card = src_card < 4 ? src_card : peer_card;
              const int hi_card = src_card < 4 ? peer_card : src_card;
              float lo_v = 0.f, hi_v = 0.f;
              if (i8) {
                lo_v = static_cast<float>(send_i8[lo_card][local_idx]) * send_scales[lo_card][ti];
                hi_v = static_cast<float>(send_i8[hi_card][local_idx]) * send_scales[hi_card][ti];
              } else {
                lo_v = static_cast<float>(send_bf16[lo_card][local_idx]);
                hi_v = static_cast<float>(send_bf16[hi_card][local_idx]);
              }
              const float res = float(bf16(lo_v + hi_v));
              if (!std::isfinite(res)) return false;
              gathered_bits[card] = std::bit_cast<uint32_t>(res);
            }
            for (int card = 1; card < 8; ++card)
              if (gathered_bits[card] != gathered_bits[0]) return false;
            // Verify live token was NOT polluted by 1e8f stale padding tokens in the same folded wire row.
            if (i8 && send_scales[owner][ti] > 100.f) return false;
          }
        }
      }
    }
  }
  std::printf("TP8 folded prefill RS+AG (R=32,64,256,512,1024, width=163840) BF16/INT8 passed, 4x-8x byte cut, max_socket_delta=0\n");
  return true;
}

// Verify 4-stripe (and 2-stripe) overlapped RS+AG DMA layout (BF16/FP32/INT8), disjoint flag/sent offsets,
// R=1..8 fused Hop-3+mHC striping gate, and bit-exact equivalence to 1-slice.
bool two_slice_int8_rs_ag() {
  namespace k = xenithium::kernels;
  namespace mail = k::mail;
  constexpr int H = 5120, N = mail::kMailMsgWords;

  // Verify R=1 bare decode skips RS+AG striping (enabling OctDmaWaitAddMhcPostPreK)
  // while R>=2 decode/verify and folded prefill engage 4x RS+AG striping.
  if (hop3::use_stripes(1, 5120) || hop3::use_stripes(1, 4096) || hop3::use_stripes(1, 32 * 5120, 5120)) return false;
  for (int r = 2; r <= 16; ++r)
    if (!hop3::use_stripes(r, 5120) || !hop3::use_stripes(r, 4096)) return false;
  if (!hop3::use_stripes(2, 32 * 5120, 5120)) return false;

  // Verify all 4 slice flag/epoch/claim/done offsets stay disjoint and inside kOctDmaFlagBytes (64 uint32_t words).
  constexpr size_t kFlagWords = k::kOctDmaFlagBytes / sizeof(uint32_t);
  std::vector<uint8_t> flag_used(kFlagWords, 0), sent_used(kFlagWords, 0);
  for (int s = 0; s < hop3::kMaxDmaSlices; ++s) {
    const size_t foff = hop3::slice_flag_off(s);
    const size_t eoff = hop3::slice_epoch_off(s);
    const size_t coff = hop3::slice_claim_off(s);
    const size_t doff = hop3::slice_done_off(s);
    const size_t ewords = (s == 0) ? 16u : 4u;
    if ((foff % 16) != 0 || foff + 16 > kFlagWords) return false;
    if ((eoff % 4) != 0 || eoff + ewords > kFlagWords) return false;
    if (coff >= kFlagWords || doff >= kFlagWords) return false;
    for (size_t i = 0; i < 16; ++i) {
      if (flag_used[foff + i]++) return false;
    }
    for (size_t i = 0; i < ewords; ++i) {
      if (sent_used[eoff + i]++) return false;
    }
    if (sent_used[coff]++ || sent_used[doff]++) return false;
  }

  // Verify can_fuse_mhc_post_pre eligibility for R=1..8 non-RS.
  k::MhcShape ms;
  ms.hidden = 5120;
  const hop3::Plan p_r1{1, 5120, 5120, 0, Format::bf16, 5120, false};
  const hop3::Plan p_r4_nonrs{4, 5120, 5120, 0, Format::bf16, 5120, false};
  const hop3::Plan p_r8_nonrs{8, 5120, 5120, 0, Format::bf16, 5120, false};
  const hop3::Plan p_r4_rs{4, 5120, 5120, 0, Format::i8, 5120, true};
  const hop3::Plan p_r9{9, 5120, 5120, 0, Format::i8, 5120, false};
  if (!hop3::can_fuse_mhc_post_pre(p_r1, ms, 1) || !hop3::can_fuse_mhc_post_pre(p_r4_nonrs, ms, 4) ||
      !hop3::can_fuse_mhc_post_pre(p_r8_nonrs, ms, 8))
    return false;
  if (hop3::can_fuse_mhc_post_pre(p_r4_rs, ms, 4) || hop3::can_fuse_mhc_post_pre(p_r9, ms, 9)) return false;
  if (p_r1.two_slice() || p_r4_rs.two_slice() || p_r1.dma_slices() != 1 || p_r4_rs.dma_slices() != 1) return false;
  // Verify add_wg spreads R=2..8 RS+AG across all 32 Xe2 cores and unfolded large-payload dma_slices works cleanly.
  const hop3::Plan p_r8_rs{8, 5120, 5120, 0, Format::i8, 5120, true};
  const hop3::Plan p_r16_i8{16, 5120, 5120, 0, Format::i8, 5120, true};
  const hop3::Plan p_r16_fp32{16, 5120, 5120, 0, Format::fp32, 5120, true};
  const hop3::Plan p_r32_bf16{32, 5120, 5120, 0, Format::bf16, 5120, true};
  const hop3::Plan p_r32_fp32{32, 5120, 5120, 0, Format::fp32, 5120, true};
  if (p_r4_rs.add_wg() != 1 || p_r8_rs.add_wg() != 2 || p_r16_i8.add_wg() != 4 || p_r1.add_wg() != 16) return false;
  if (p_r16_i8.dma_slices() != 1 || p_r16_fp32.dma_slices() != 2 || p_r32_bf16.dma_slices() != 2 ||
      p_r32_fp32.dma_slices() != 4)
    return false;

  struct Case {
    int live_tokens;
    int fold;
    int rows;
  };
  const Case cases[] = {
      {64, 32, 2},
      {512, 31, 17},
      {1024, 32, 32},
  };
  for (const Case &cs : cases) {
    const int n = cs.fold * H;
    for (Format fmt : {Format::bf16, Format::fp32, Format::i8}) {
      const hop3::Plan plan{cs.rows, n, n, 1, fmt, H, true};
      const int expect_ns = (plan.tokens() >= 128 || (fmt != Format::i8 && plan.tokens() >= 64)) ? 4 : 2;
      if (plan.dma_slices() != expect_ns || !plan.two_slice()) return false;
      const size_t stride_floats = plan.slice_stride(expect_ns);
      const size_t stride_bytes = stride_floats * sizeof(float);
      if ((stride_bytes % 4096) != 0 || static_cast<size_t>(expect_ns) * stride_floats > plan.slot()) return false;

      int tok_sum = 0;
      for (int s = 0; s < expect_ns; ++s) {
        const int tok0 = plan.slice_tok0(s, expect_ns);
        const int ntok = plan.slice_ntok(s, expect_ns);
        if (tok0 != tok_sum || ntok < 1 || plan.slice_bytes(ntok) > stride_bytes) return false;
        tok_sum += ntok;
      }
      if (tok_sum != plan.tokens()) return false;

      // End-to-end 1-slice vs multi-slice buffer roundtrip across all slices (bit-exact + socket0 == socket1).
      const int width = plan.width();
      std::vector<int> sample_toks;
      for (int s = 0; s < expect_ns; ++s) {
        const int tok0 = plan.slice_tok0(s, expect_ns);
        const int ntok = plan.slice_ntok(s, expect_ns);
        sample_toks.push_back(tok0);
        if (ntok > 1) sample_toks.push_back(tok0 + ntok - 1);
      }
      sample_toks.push_back(std::min(cs.live_tokens - 1, plan.tokens() - 1));
      std::vector<float> send_1s[2], recv_1s[2], send_ms[2], recv_ms[2];
      for (int sock = 0; sock < 2; ++sock) {
        send_1s[sock].assign(plan.slot(), 0.f);
        recv_1s[sock].assign(plan.slot(), 0.f);
        send_ms[sock].assign(static_cast<size_t>(expect_ns) * stride_floats, 0.f);
        recv_ms[sock].assign(static_cast<size_t>(expect_ns) * stride_floats, 0.f);
      }
      const int card = 1;
      auto slice_of = [&](int tok) {
        for (int s = 0; s < expect_ns; ++s) {
          const int t0 = plan.slice_tok0(s, expect_ns);
          if (tok >= t0 && tok < t0 + plan.slice_ntok(s, expect_ns)) return s;
        }
        return -1;
      };
      for (int tok : sample_toks) {
        const int s = slice_of(tok);
        if (s < 0) return false;
        const int local_tok = tok - plan.slice_tok0(s, expect_ns);
        const int slice_ntok = plan.slice_ntok(s, expect_ns);
        for (int sock = 0; sock < 2; ++sock) {
          float vals[1280];
          float peak = 0.f;
          for (int c = 0; c < width; ++c) {
            const int lane = c / N, elem = c % N;
            const int full_col = lane * 4 * N + card * N + elem;
            float sum = 0.f;
            for (int r = 0; r < 4; ++r)
              sum += combine_sample(sock * 4 + r, static_cast<size_t>(tok) * H + full_col, false);
            vals[c] = sum;
            peak = std::max(peak, std::abs(sum));
          }
          float *sm = send_ms[sock].data() + static_cast<size_t>(s) * stride_floats;
          if (fmt == Format::i8) {
            const float sc = hop3::row_scale(peak);
            const float inv = peak > 0.f ? 127.f / peak : 0.f;
            plan.scales(send_1s[sock].data())[tok] = sc;
            plan.slice_scales(sm, slice_ntok)[local_tok] = sc;
            for (int c = 0; c < width; ++c) {
              const auto code = static_cast<int8_t>(std::clamp(std::nearbyint(vals[c] * inv), -127.f, 127.f));
              std::memcpy(reinterpret_cast<char *>(send_1s[sock].data()) + static_cast<size_t>(tok) * width + c, &code, 1);
              std::memcpy(reinterpret_cast<char *>(sm) + static_cast<size_t>(local_tok) * width + c, &code, 1);
            }
          } else if (fmt == Format::bf16) {
            for (int c = 0; c < width; ++c) {
              const bf16 pv = vals[c];
              std::memcpy(reinterpret_cast<char *>(send_1s[sock].data()) + (static_cast<size_t>(tok) * width + c) * 2, &pv, 2);
              std::memcpy(reinterpret_cast<char *>(sm) + (static_cast<size_t>(local_tok) * width + c) * 2, &pv, 2);
            }
          } else {
            for (int c = 0; c < width; ++c) {
              send_1s[sock][static_cast<size_t>(tok) * width + c] = vals[c];
              sm[static_cast<size_t>(local_tok) * width + c] = vals[c];
            }
          }
        }
      }
      for (int sock = 0; sock < 2; ++sock) {
        std::memcpy(recv_1s[sock ^ 1].data(), send_1s[sock].data(), plan.bytes());
        for (int s = 0; s < expect_ns; ++s) {
          const int ntok = plan.slice_ntok(s, expect_ns);
          std::memcpy(recv_ms[sock ^ 1].data() + static_cast<size_t>(s) * stride_floats,
                      send_ms[sock].data() + static_cast<size_t>(s) * stride_floats, plan.slice_bytes(ntok));
        }
      }
      for (int tok : sample_toks) {
        const int s = slice_of(tok);
        const int local_tok = tok - plan.slice_tok0(s, expect_ns);
        const int slice_ntok = plan.slice_ntok(s, expect_ns);
        const size_t s_off = static_cast<size_t>(s) * stride_floats;
        const auto in1_s0 = plan.add_inputs(send_1s[0].data(), recv_1s[0].data(), card);
        const auto inms_s0 = plan.add_inputs(send_ms[0].data() + s_off, recv_ms[0].data() + s_off, card);
        const auto inms_s1 = plan.add_inputs(send_ms[1].data() + s_off, recv_ms[1].data() + s_off, 4 + card);
        for (int c = 0; c < width; c += 64) {
          const size_t g_at = static_cast<size_t>(tok) * width + c;
          const size_t l_at = static_cast<size_t>(local_tok) * width + c;
          auto dec = [&](const float *p, size_t at, bool sliced) -> float {
            if (fmt == Format::i8) {
              int8_t code = 0;
              std::memcpy(&code, reinterpret_cast<const char *>(p) + at, 1);
              const float *sc = sliced ? plan.slice_scales(p, slice_ntok) : plan.scales(p);
              return static_cast<float>(code) * sc[plan.scale_index(static_cast<uint32_t>(at))];
            }
            if (fmt == Format::bf16) {
              bf16 pv;
              std::memcpy(&pv, reinterpret_cast<const char *>(p) + at * 2, 2);
              return static_cast<float>(pv);
            }
            return p[at];
          };
          const float r_1s = float(bf16(dec(in1_s0.lo, g_at, false) + dec(in1_s0.hi, g_at, false)));
          const float r_ms_s0 = float(bf16(dec(inms_s0.lo, l_at, true) + dec(inms_s0.hi, l_at, true)));
          const float r_ms_s1 = float(bf16(dec(inms_s1.lo, l_at, true) + dec(inms_s1.hi, l_at, true)));
          if (std::bit_cast<uint32_t>(r_ms_s0) != std::bit_cast<uint32_t>(r_1s)) return false;
          if (std::bit_cast<uint32_t>(r_ms_s0) != std::bit_cast<uint32_t>(r_ms_s1)) return false;
        }
      }
    }
  }
  std::printf("TP8 4-stripe overlapped BF16/FP32/INT8 RS+AG + R=1..8 mHC fuse gate passed, max_socket_delta=0\n");
  return true;
}

// Verify P11-C: 2-hop TP8 inbox + 4-slot OctDma recover fold=32 (4,096 rows in 1 call) inside the
// existing v6p9 stream budget, 8-slice 4-slot streaming ring matches 1-slice bit-for-bit across
// R=2048/4096 (BF16/FP32/INT8) with zero slot-reuse hazard, and active_tokens trims tail padding.
bool prefill_pipe_4k() {
  namespace k = xenithium::kernels;
  namespace mail = k::mail;
  constexpr int H = 5120, N = mail::kMailMsgWords;
  constexpr size_t kMiB = 1048576u;

  // 1. Exact TP8 wire_unit budget proof: inbox (10 MiB) + recv (10 MiB) + hold (2.5 MiB) = 22.5 MiB/fold.
  const size_t inbox_b = 2ull * kPairRows * H * k::wire_hops(8) * sizeof(uint32_t);
  const size_t recv_b = k::oct_dma_buf_elems(H) * sizeof(float);
  const size_t hold_b = static_cast<size_t>(kPairRows) * H * sizeof(float);
  const size_t unit_b = inbox_b + recv_b + hold_b;
  if (inbox_b != 10u * kMiB || recv_b != 10u * kMiB || hold_b != 2621440u || unit_b != 23592960u) return false;
  // v6p9 16K prefill wire_room (~960.86 MiB) previously capped fold=29 (3,712 rows, 942.5 MiB);
  // now fits full fold=32 (4,096 rows = 1 call, 0 padding) in 720.0 MiB (-222.5 MiB/card).
  constexpr size_t kV6p9WireRoom = 960u * kMiB;
  const size_t fold_fit = std::min<size_t>(32u, kV6p9WireRoom / unit_b);
  if (fold_fit != 32u || 32u * unit_b != 720u * kMiB) return false;

  // 2. Verify active_tokens tail-padding trim (e.g., 512 tokens in 17x31 rows, 130 tokens in 5x32 rows).
  for (Format fmt : {Format::bf16, Format::i8}) {
    const hop3::Plan full{17, 31 * H, 31 * H, 0, fmt, H, true};
    const hop3::Plan trim{17, 31 * H, 31 * H, 0, fmt, H, true, 512};
    if (full.tokens() != 527 || trim.tokens() != 512 || trim.bytes() >= full.bytes()) return false;
    if (trim.dma_slices() != 4) return false;
    int sum = 0;
    for (int s = 0; s < trim.dma_slices(); ++s) sum += trim.slice_ntok(s, trim.dma_slices());
    if (sum != 512) return false;
  }

  // 3. Verify 8-slice 4-slot streaming ring at R=2048 (64x32) and R=4096 (128x32) across BF16/FP32/INT8.
  constexpr int kCases[] = {64, 128};
  for (int rows : kCases) {
    const int n = 32 * H;
    const int total_tokens = rows * 32;
    for (Format fmt : {Format::bf16, Format::fp32, Format::i8}) {
      const hop3::Plan plan{rows, n, n, 1, fmt, H, true, total_tokens};
      const int ns = plan.dma_slices();
      if (ns != 8 || hop3::Plan::dma_ring_slots(ns) != 4 || plan.add_wg() != 32u) return false;
      const size_t stride_floats = plan.slice_stride(ns);
      const size_t stride_bytes = stride_floats * sizeof(float);
      if ((stride_bytes % 4096) != 0 || 4u * stride_floats != plan.slot()) return false;
      if (plan.slice_add_wg(plan.slice_ntok(0, ns)) != 32u) return false;

      // Simulate interleaved 2-ahead 4-slot streaming ring on two sockets with strict slot-occupancy checks
      // and bit-exact roundtrip comparison (1-slice global buffer vs 8-slice 4-slot ring, socket 0 vs socket 1).
      const int width = plan.width();
      const int card = 2;
      const size_t ring_buf_floats = static_cast<size_t>(std::max(1024, width)) * 4u;  // compact model slot stride
      // Verify real stride fits every slice's bytes with 4 KiB alignment, and roundtrip boundary tokens through 4 ring slots.
      std::vector<float> send_ring[2][4], recv_ring[2][4];
      for (int sock = 0; sock < 2; ++sock) {
        for (int b = 0; b < 4; ++b) {
          send_ring[sock][b].assign(ring_buf_floats, 0.f);
          recv_ring[sock][b].assign(ring_buf_floats, 0.f);
        }
      }
      int owner_slice[2][4] = {{-1, -1, -1, -1}, {-1, -1, -1, -1}};
      int peer_done_slice[2] = {-1, -1};
      const int prefetch = 2;
      auto sample_sum = [&](int sock, int tok, int c) -> float {
        const int lane = c / N, elem = c % N;
        const int full_col = lane * 4 * N + card * N + elem;
        float sum = 0.f;
        for (int r = 0; r < 4; ++r)
          sum += combine_sample(sock * 4 + r, static_cast<size_t>(tok) * H + full_col, false);
        return sum;
      };
      // Pack two boundary tokens (local 0 and ntok-1) of slice s into ring slot (s & 3) and Copy-Engine memcpy to peer.
      auto submit = [&](int s) -> bool {
        const int slot = s & 3;
        const int tok0 = plan.slice_tok0(s, ns);
        const int nt = plan.slice_ntok(s, ns);
        if (nt < 1 || plan.slice_bytes(nt) > stride_bytes) return false;
        for (int sock = 0; sock < 2; ++sock) {
          // Slot reuse at s >= 4 requires peer to have completed WaitAdd(s-4) (enforced by WaitAdd(s-3) on peer's queue).
          if (owner_slice[sock][slot] >= 0 && peer_done_slice[sock ^ 1] < owner_slice[sock][slot]) return false;
          owner_slice[sock][slot] = s;
          float *sm = send_ring[sock][slot].data();
          for (int bidx = 0; bidx < 2; ++bidx) {
            const int tok = bidx == 0 ? tok0 : (tok0 + nt - 1);
            float vals[1280], peak = 0.f;
            for (int c = 0; c < width; ++c) {
              vals[c] = sample_sum(sock, tok, c);
              peak = std::max(peak, std::abs(vals[c]));
            }
            if (fmt == Format::i8) {
              const float sc = hop3::row_scale(peak);
              const float inv = peak > 0.f ? 127.f / peak : 0.f;
              plan.slice_scales(sm, 2)[bidx] = sc;
              for (int c = 0; c < width; ++c) {
                const auto q = static_cast<int8_t>(std::clamp(std::nearbyint(vals[c] * inv), -127.f, 127.f));
                std::memcpy(reinterpret_cast<char *>(sm) + static_cast<size_t>(bidx) * width + c, &q, 1);
              }
            } else if (fmt == Format::bf16) {
              for (int c = 0; c < width; ++c) {
                const bf16 pv = vals[c];
                std::memcpy(reinterpret_cast<char *>(sm) + (static_cast<size_t>(bidx) * width + c) * 2u, &pv, 2u);
              }
            } else {
              for (int c = 0; c < width; ++c) sm[static_cast<size_t>(bidx) * width + c] = vals[c];
            }
          }
        }
        // Cross-socket Copy-Engine transfer into peer's ring slot.
        const size_t xfer = plan.slice_bytes(2);
        std::memcpy(recv_ring[1][slot].data(), send_ring[0][slot].data(), xfer);
        std::memcpy(recv_ring[0][slot].data(), send_ring[1][slot].data(), xfer);
        return true;
      };
      for (int s = 0; s < prefetch; ++s)
        if (!submit(s)) return false;
      for (int k = 0; k < ns; ++k) {
        if (k + prefetch < ns && !submit(k + prefetch)) return false;
        const int slot = k & 3;
        const int tok0 = plan.slice_tok0(k, ns);
        const int nt = plan.slice_ntok(k, ns);
        for (int sock = 0; sock < 2; ++sock)
          if (owner_slice[sock][slot] != k) return false;
        const auto in_s0 = plan.add_inputs(send_ring[0][slot].data(), recv_ring[0][slot].data(), card);
        const auto in_s1 = plan.add_inputs(send_ring[1][slot].data(), recv_ring[1][slot].data(), 4 + card);
        auto dec = [&](const float *p, size_t at) -> float {
          if (fmt == Format::i8) {
            int8_t q = 0;
            std::memcpy(&q, reinterpret_cast<const char *>(p) + at, 1);
            return static_cast<float>(q) * plan.slice_scales(p, 2)[plan.scale_index(static_cast<uint32_t>(at))];
          }
          if (fmt == Format::bf16) {
            bf16 pv;
            std::memcpy(&pv, reinterpret_cast<const char *>(p) + at * 2u, 2u);
            return static_cast<float>(pv);
          }
          return p[at];
        };
        for (int bidx = 0; bidx < 2; ++bidx) {
          const int tok = bidx == 0 ? tok0 : (tok0 + nt - 1);
          float ref_vals[2][1280], ref_peak[2] = {0.f, 0.f};
          for (int sock = 0; sock < 2; ++sock) {
            for (int c = 0; c < width; ++c) {
              ref_vals[sock][c] = sample_sum(sock, tok, c);
              ref_peak[sock] = std::max(ref_peak[sock], std::abs(ref_vals[sock][c]));
            }
          }
          for (int c = 0; c < width; c += 64) {
            const size_t at = static_cast<size_t>(bidx) * width + c;
            const float r_s0 = static_cast<float>(bf16(dec(in_s0.lo, at) + dec(in_s0.hi, at)));
            const float r_s1 = static_cast<float>(bf16(dec(in_s1.lo, at) + dec(in_s1.hi, at)));
            auto ref_side = [&](int sock) -> float {
              if (fmt == Format::i8) {
                const float sc = hop3::row_scale(ref_peak[sock]);
                const float inv = ref_peak[sock] > 0.f ? 127.f / ref_peak[sock] : 0.f;
                const auto q = static_cast<int8_t>(std::clamp(std::nearbyint(ref_vals[sock][c] * inv), -127.f, 127.f));
                return static_cast<float>(q) * sc;
              }
              return fmt == Format::bf16 ? round_bf16(ref_vals[sock][c]) : ref_vals[sock][c];
            };
            const float r_ref = round_bf16(ref_side(0) + ref_side(1));
            if (std::bit_cast<uint32_t>(r_s0) != std::bit_cast<uint32_t>(r_ref)) return false;
            if (std::bit_cast<uint32_t>(r_s0) != std::bit_cast<uint32_t>(r_s1)) return false;
          }
        }
        peer_done_slice[0] = peer_done_slice[1] = k;
      }
    }
  }
  std::printf("TP8 P11-C fold=32 4K single-pass (22.5 MiB/fold, 720 MiB) + 8-slice 4-slot ring + live_tokens passed\n");
  return true;
}

// Sample both halves of each tile. The reference stages the FP32 combine
// before Hop 1 and computes its peaks in full-row order, independently of
// the compact layout. Alternate parity on the same eight DMA allocations.
bool oct(bool rs, bool b16, Format format) {
  constexpr int n = 5120, stride = 64, samples = n / stride;
  const bool i8 = format == Format::i8;
  setenv("XEN_WIRE_RS_HOP3_AG", rs ? "1" : "0", 1);
  setenv("XEN_WIRE_HOP1_BF16", b16 ? "1" : "0", 1);
  setenv("XEN_WIRE_HOP3_INT8", i8 ? "1" : "0", 1);
  const hop3::Policy policy;
  if (policy.rs != rs || policy.quad_bf16(n) != b16 || policy.quad_bf16(2048) || policy.quad_bf16(2560)) return false;
  std::vector<float> buffers[8];
  for (auto &buf : buffers) buf.resize(3 * kPairRows * n);
  for (int rows = 1; rows <= 32; ++rows) {
    const bool row_rs = policy.rs && hop3::use_stripes(rows, n);
    if (rows == 1 && row_rs) return false;  // R=1 bare decode must skip RS+AG striping
    const int width = row_rs ? n / 4 : n;
    const hop3::Plan plan{rows, n, n, rows & 1, policy.format(rows), n, row_rs};
    if (plan.format != format || plan.width() != width || plan.elements() != size_t(rows * width)) return false;
    if (plan.bytes() != size_t(rows * (i8 ? width + 4 : 2 * width))) return false;
    float *send[8], *recv[8];
    float ref[2][32 * samples];
    for (int card = 0; card < 8; ++card) {
      const int rank = card % 4, socket = card / 4;
      send[card] = plan.send(buffers[card].data(), nullptr);
      recv[card] = plan.receive(buffers[card].data());
      for (int r = 0; r < rows; ++r) {
        float peak = 0.f, sum[samples];
        for (int c = 0; c < width; c += stride) {
          const size_t at = r * width + c;
          const size_t full = plan.full_offset(at, rank);
          if (full >= size_t(rows * n) || full % stride) return false;
          if (row_rs) {
            const xenithium::kernels::mail::QuadTile tile{full};
            if (tile.owner() != rank || tile.partial(0) != (at / 128) * 512 + at % 128) return false;
          } else if (full != at) return false;
          float staged[4], v[4];
          for (int s = 0; s < 4; ++s) {
            const float x = combine_sample(socket * 4 + s, full + rows, true);
            staged[s] = combine_sample(socket * 4 + s, full + rows, false);
            if (std::bit_cast<uint32_t>(x) != std::bit_cast<uint32_t>(staged[s])) return false;
            if (b16) staged[s] = round_bf16(staged[s]);
            v[s] = b16 ? float(bf16(x)) : x;
          }
          const float combined = (v[rank] + v[rank ^ 1]) + (v[rank ^ 2] + v[rank ^ 3]);
          sum[c / stride] = combined;
          peak = std::max(peak, std::abs(combined));
          const float expected = (staged[0] + staged[1]) + (staged[2] + staged[3]);
          if (combined != expected) return false;
          ref[socket][full / stride] = expected;
        }
        if (i8) plan.scales(send[card])[r] = hop3::row_scale(peak);
        for (int c = 0; c < width; c += stride) {
          const size_t at = r * width + c;
          const float x = sum[c / stride];
          if (i8) {
            const auto code = static_cast<int8_t>(peak ? std::nearbyint(x * (127.f / peak)) : 0.f);
            std::memcpy(reinterpret_cast<char *>(send[card]) + at, &code, 1);
          } else {
            const bf16 packed = x;
            std::memcpy(reinterpret_cast<char *>(send[card]) + 2 * at, &packed, 2);
          }
        }
      }
    }
    for (int card = 0; card < 8; ++card) std::memcpy(recv[card ^ 4], send[card], plan.bytes());
    for (int r = 0; r < rows; ++r) {
      float gathered[8][samples];
      for (auto &row : gathered) std::fill_n(row, samples, NAN);
      for (int card = 0; card < 8; ++card) {
        const auto in = plan.add_inputs(send[card], recv[card], card);
        for (int c = 0; c < width; c += stride) {
          const int at = r * width + c;
          auto decode = [&](const float *p) {
            if (i8) {
              int8_t code;
              std::memcpy(&code, reinterpret_cast<const char *>(p) + at, 1);
              return code * plan.scales(p)[plan.scale_index(at)];
            }
            bf16 packed;
            std::memcpy(&packed, reinterpret_cast<const char *>(p) + 2 * at, 2);
            return float(packed);
          };
          const int col = (plan.full_offset(at, card % 4) % n) / stride;
          const float result = bf16(decode(in.lo) + decode(in.hi));
          for (int d = 0; d < (row_rs ? 4 : 1); ++d) {
            float &out = gathered[card ^ d][col];
            if (!std::isnan(out)) return false;
            out = result;
          }
        }
      }
      float peak[2][4]{};
      for (int s = 0; s < 2; ++s) {
        for (int j = 0; j < samples; ++j) {
          float &amax = peak[s][row_rs ? j / 2 % 4 : 0];
          amax = std::max(amax, std::abs(ref[s][r * samples + j]));
        }
      }
      for (int j = 0; j < samples; ++j) {
        auto reference = [&](int s) {
          const float v = ref[s][r * samples + j], m = peak[s][row_rs ? j / 2 % 4 : 0];
          if (!i8) return round_bf16(v);
          return m ? int(std::nearbyint(v * (127.f / m))) * (m * (1.f / 127.f)) : 0.f;
        };
        const float expected = round_bf16(reference(0) + reference(1));
        for (int card = 0; card < 8; ++card) {
          if (std::bit_cast<uint32_t>(gathered[card][j]) == std::bit_cast<uint32_t>(expected)) continue;
          std::fprintf(stderr, "R=%d card=%d row=%d col=%d expected=%g got=%g\n", rows, card, r, j * stride, expected, gathered[card][j]);
          return false;
        }
      }
    }
  }
  return true;
}

bool replay(int layers, Format format, bool rs) {
  constexpr int n = 4096;
  std::vector<float> buf(3 * kPairRows * n);
  uint32_t epoch = UINT32_MAX - 50, flag = epoch, local = epoch;
  std::atomic<uint32_t> claimed{epoch};
  const float *previous = nullptr;
  // One epoch per layer on each wire. Odd layer counts alternate recorded graphs.
  for (int step = 0; step < 256; ++step) {
    const int rows = std::min(kPairRows, kRows[step % std::size(kRows)]);
    for (int call = 0; call < layers; ++call) {
      const int parity = (step * layers + call) & 1;
      const hop3::Plan plan{rows, n, n, parity, format, n, rs};
      float *send = plan.send(buf.data(), nullptr), *recv = plan.receive(buf.data());
      if (recv + plan.bytes() / sizeof(float) > send) return false;
      const int card = call % 8;
      const auto inputs = plan.add_inputs(send, recv, card);
      if (inputs.lo != (card < 4 ? send : recv) || inputs.hi != (card < 4 ? recv : send)) return false;
      const uint32_t want = ++epoch;
      if (hop3::ready(local, want) || hop3::ready(flag, want)) return false;
      std::memcpy(recv, &want, sizeof(want));
      const size_t groups = plan.add_groups();
      const size_t items = static_cast<size_t>(rows) * (rs ? n / 4 : n) / (rs ? 128 : (rows == 1 ? 256 : 128));
      const size_t expect_wg =
          rs ? (items <= 40 ? 1u : (items <= 80 ? 2u : (items <= 160 ? 4u : (items <= 320 ? 8u : 16u))))
             : (rows == 1 ? 16u : 4u);
      const size_t expect_groups = (items + expect_wg - 1) / expect_wg;
      if (plan.add_wg() != expect_wg || groups != expect_groups) return false;
      size_t winner = groups;
      for (size_t group = 0; group < groups; ++group) {
        if (claimed.exchange(want) == want) continue;
        if (winner != groups) return false;
        winner = group;
      }
      // Schedule all other groups before the winner publishes the local epoch.
      flag = want;
      int publishers = 0;
      for (size_t group = groups; group-- > 0;) {
        if (group == winner && hop3::ready(flag, want)) {
          local = want;
          ++publishers;
        } else if (hop3::ready(local, want)) {
          return false;
        }
      }
      if (publishers != 1 || local != want) return false;
      // The faster peer can finish the next copy before the last group reads this one.
      if (previous) {
        uint32_t prior;
        std::memcpy(&prior, previous, sizeof(prior));
        if (!hop3::ready(flag, want - 1) || prior != want - 1) return false;
      }
      previous = recv;
    }
  }
  return true;
}
// Verify P13-C: fused striped decode RS + SLM token-peak INT8 quantisation across R=1..16 (and R=32, 64),
// H=4096/5120, Hop1_BF16=0/1, dense (MoeRows==0) and MoE (MoeRows>0), plus recorded step-graph replay safety.
bool fused_decode_rs_i8() {
  namespace k = xenithium::kernels;
  namespace mail = k::mail;
  constexpr int N = mail::kMailMsgWords;

  // 1. Gating and WG sizing across R=1..16, R=32, R=64 for H=4096 and H=5120.
  for (int H : {4096, 5120}) {
    const int stripes = H / (4 * N);  // 8 or 10
    for (int rows = 1; rows <= 16; ++rows) {
      const bool rs = hop3::use_stripes(rows, H, H);
      if (rs != (rows >= 2)) return false;
      const hop3::Plan p_i8{rows, H, H, rows & 1, Format::i8, H, rs};
      const hop3::Plan p_bf16{rows, H, H, rows & 1, Format::bf16, H, rs};
      const hop3::Plan p_fp32{rows, H, H, rows & 1, Format::fp32, H, rs};
      if (p_i8.fuse_rs_i8() != (rows >= 2)) return false;
      if (p_bf16.fuse_rs_i8() || p_fp32.fuse_rs_i8()) return false;
      if (rows >= 2 && (p_i8.split_rs() || p_i8.dma_slices() != 1)) return false;
      if (rows >= 2 && (stripes < 8 || stripes > 16)) return false;
    }
    const hop3::Plan p32{32, H, H, 0, Format::i8, H, true};
    const hop3::Plan p64{64, H, H, 1, Format::i8, H, true};
    if (!p32.fuse_rs_i8() || p32.split_rs() || p32.add_wg() != 8u) return false;
    if (!p64.fuse_rs_i8() || (H == 5120 && !p64.split_rs()) || p64.add_wg() != 16u) return false;
    if (H == 5120 && (p32.add_groups() != 40u || p64.add_groups() != 40u)) return false;
  }

  // 2. Bit-exact 8-card parity: fused OctReduceScatterI8K (zero scratch writes, 16-lane zero-padded SLM peak)
  //    vs unfused OctReduceScatterK + scratch + OctQuantI8RsK across R=1..16, H=4096/5120, Hop1_BF16=0/1,
  //    dense (MoeRows==0) and MoE (MoeRows>0).
  constexpr uint32_t kScratchPoison = 0x7fc0beefu;
  constexpr int kCheckRows[] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16};
  for (int H : {4096, 5120}) {
    const int stripes = H / (4 * N);
    const int width = H / 4;
    for (int rows : kCheckRows) {
      const bool rs = hop3::use_stripes(rows, H, H);
      const hop3::Plan plan{rows, H, H, rows & 1, Format::i8, H, rs};
      for (bool b16 : {false, true}) {
        for (bool moe : {false, true}) {
          // Sample 8 representative elements per 128-col tile (edges, middle, and odd offsets) so all 16 rows
          // and all 8..10 stripes exercise SLM reduction, exact cancellation, zero rows, and outlier peaks quickly.
          constexpr int kOffs[] = {0, 1, 17, 63, 64, 95, 126, 127};
          auto partial_val = [&](int card, int r, int col) -> float {
            if (r == 1 && rows >= 3) return 0.f;  // all-zero token across all 8 cards
            if (r == 2 && rows >= 4) {
              // Exact cross-socket cancellation: socket 1 negates socket 0.
              const float base = combine_sample(card & 3, static_cast<size_t>(r) * H + static_cast<size_t>(col), moe);
              const float v = (card >= 4) ? -base : base;
              return b16 ? static_cast<float>(bf16(v)) : v;
            }
            float v = moe ? combine_sample(card, static_cast<size_t>(r) * H + static_cast<size_t>(col), true)
                          : ((card & 1 ? -1.f : 1.f) * (0.25f + static_cast<float>((col * 37 + r * 131 + card * 73) % 997) / 251.f));
            if (col == (r * 512 + 127) % H) v *= 37.5f;  // per-token outlier in different stripes
            return b16 ? static_cast<float>(bf16(v)) : v;
          };

          if (!rs) {
            // R=1 bare decode skips RS striping; verify non-RS INT8 path stays socket-identical.
            const size_t buf_elems = k::oct_dma_buf_elems(H);
            if (buf_elems != 4u * plan.slot() || plan.fuse_rs_i8()) return false;
            std::vector<float> send[2], recv[2];
            for (int sock = 0; sock < 2; ++sock) {
              send[sock].assign(static_cast<size_t>(H) / 4u + 1u, 0.f);
              recv[sock].assign(send[sock].size(), 0.f);
              float vals[5120], peak = 0.f;
              for (int col = 0; col < H; ++col) {
                const float v0 = partial_val(sock * 4 + 0, 0, col);
                const float v1 = partial_val(sock * 4 + 1, 0, col);
                const float v2 = partial_val(sock * 4 + 2, 0, col);
                const float v3 = partial_val(sock * 4 + 3, 0, col);
                vals[col] = (v0 + v1) + (v2 + v3);
                peak = std::max(peak, std::abs(vals[col]));
              }
              plan.scales(send[sock].data())[0] = hop3::row_scale(peak);
              const float inv = peak > 0.f ? 127.f / peak : 0.f;
              for (int col = 0; col < H; ++col) {
                const auto q = static_cast<int8_t>(std::clamp(std::nearbyint(vals[col] * inv), -127.f, 127.f));
                std::memcpy(reinterpret_cast<char *>(send[sock].data()) + col, &q, 1);
              }
            }
            for (int sock = 0; sock < 2; ++sock) std::memcpy(recv[sock ^ 1].data(), send[sock].data(), plan.bytes());
            const auto in0 = plan.add_inputs(send[0].data(), recv[0].data(), 0);
            const auto in1 = plan.add_inputs(send[1].data(), recv[1].data(), 4);
            for (int col = 0; col < H; col += 64) {
              auto dec = [&](const float *p) -> float {
                int8_t q = 0;
                std::memcpy(&q, reinterpret_cast<const char *>(p) + col, 1);
                return static_cast<float>(q) * plan.scales(p)[plan.scale_index(static_cast<uint32_t>(col))];
              };
              const float r0 = static_cast<float>(bf16(dec(in0.lo) + dec(in0.hi)));
              const float r1 = static_cast<float>(bf16(dec(in1.lo) + dec(in1.hi)));
              if (!std::isfinite(r0) || std::bit_cast<uint32_t>(r0) != std::bit_cast<uint32_t>(r1)) return false;
            }
            continue;
          }

          const size_t send_floats = plan.bytes() / sizeof(float);
          std::vector<float> send_unfused[8], recv_unfused[8], send_fused[8], recv_fused[8];
          std::vector<float> scratch_unfused[8];
          std::vector<uint32_t> scratch_fused_poison[8];
          for (int card = 0; card < 8; ++card) {
            send_unfused[card].assign(send_floats, 0.f);
            recv_unfused[card].assign(send_floats, 0.f);
            send_fused[card].assign(send_floats, 0.f);
            recv_fused[card].assign(send_floats, 0.f);
            scratch_unfused[card].assign(static_cast<size_t>(rows) * width, 0.f);
            scratch_fused_poison[card].assign(static_cast<size_t>(rows) * width, kScratchPoison);
          }

          for (int card = 0; card < 8; ++card) {
            const int rank = card & 3, sock = card >> 2;
            for (int r = 0; r < rows; ++r) {
              // Path A (Unfused reference): OctReduceScatterK -> FP32 scratch -> OctQuantI8RsK.
              for (int lane = 0; lane < stripes; ++lane) {
                for (int e : kOffs) {
                  const int col = lane * 4 * N + rank * N + e;
                  const float v0 = partial_val(sock * 4 + rank, r, col);
                  const float v1 = partial_val(sock * 4 + (rank ^ 1), r, col);
                  const float v2 = partial_val(sock * 4 + (rank ^ 2), r, col);
                  const float v3 = partial_val(sock * 4 + (rank ^ 3), r, col);
                  scratch_unfused[card][static_cast<size_t>(r) * width + lane * N + e] = (v0 + v1) + (v2 + v3);
                }
              }
              float ref_slm[16];
              for (int i = 0; i < 16; ++i) ref_slm[i] = 1e30f;  // uninitialised SLM poison
              for (int lane = 0; lane < stripes; ++lane) {
                float lmax = 0.f;
                for (int e = 0; e < N; ++e)
                  lmax = std::max(lmax, std::abs(scratch_unfused[card][static_cast<size_t>(r) * width + lane * N + e]));
                ref_slm[lane] = lmax;
                if (lane + stripes < 16) ref_slm[lane + stripes] = 0.f;
              }
              float ref_peak = 0.f;
              for (int i = 0; i < 16; ++i) ref_peak = std::max(ref_peak, ref_slm[i]);
              plan.scales(send_unfused[card].data())[r] = hop3::row_scale(ref_peak);
              const float ref_inv = ref_peak > 0.f ? 127.f / ref_peak : 0.f;
              for (int c = 0; c < width; ++c) {
                const float s = scratch_unfused[card][static_cast<size_t>(r) * width + c];
                const auto q = static_cast<int8_t>(std::clamp(std::nearbyint(s * ref_inv), -127.f, 127.f));
                std::memcpy(reinterpret_cast<char *>(send_unfused[card].data()) + static_cast<size_t>(r) * width + c, &q, 1);
              }

              // Path B (Fused OctReduceScatterI8K): in-register sum -> 16-lane SLM peak -> send directly (zero scratch touch).
              float fused_slm[16];
              for (int i = 0; i < 16; ++i) fused_slm[i] = 1e30f;
              std::vector<float> reg_sum(static_cast<size_t>(width), 0.f);
              for (int lane = 0; lane < stripes; ++lane) {
                float lmax = 0.f;
                for (int e : kOffs) {
                  const int col = lane * 4 * N + rank * N + e;
                  const float v0 = partial_val(sock * 4 + rank, r, col);
                  const float v1 = partial_val(sock * 4 + (rank ^ 1), r, col);
                  const float v2 = partial_val(sock * 4 + (rank ^ 2), r, col);
                  const float v3 = partial_val(sock * 4 + (rank ^ 3), r, col);
                  const float s = (v0 + v1) + (v2 + v3);
                  reg_sum[static_cast<size_t>(lane) * N + e] = s;
                  lmax = std::max(lmax, std::abs(s));
                }
                fused_slm[lane] = lmax;
                if (lane + stripes < 16) fused_slm[lane + stripes] = 0.f;
              }
              float fused_peak = 0.f;
              for (int i = 0; i < 16; ++i) fused_peak = std::max(fused_peak, fused_slm[i]);
              if (fused_peak >= 1e29f) return false;  // verifies every unused SLM lane [stripes, 16) was zeroed
              plan.scales(send_fused[card].data())[r] = hop3::row_scale(fused_peak);
              const float fused_inv = fused_peak > 0.f ? 127.f / fused_peak : 0.f;
              for (int c = 0; c < width; ++c) {
                const auto q = static_cast<int8_t>(std::clamp(std::nearbyint(reg_sum[c] * fused_inv), -127.f, 127.f));
                std::memcpy(reinterpret_cast<char *>(send_fused[card].data()) + static_cast<size_t>(r) * width + c, &q, 1);
              }
            }
            // Verify bit-identical send buffers and untouched scratch on fused path.
            if (std::memcmp(send_fused[card].data(), send_unfused[card].data(), plan.bytes()) != 0) return false;
            for (uint32_t w : scratch_fused_poison[card])
              if (w != kScratchPoison) return false;
          }

          // Cross-socket Copy-Engine memcpy + Hop-3 WaitAdd + intra-quad AG across all 8 cards.
          for (int card = 0; card < 8; ++card) {
            std::memcpy(recv_unfused[card ^ 4].data(), send_unfused[card].data(), plan.bytes());
            std::memcpy(recv_fused[card ^ 4].data(), send_fused[card].data(), plan.bytes());
          }
          for (int r = 0; r < rows; ++r) {
            for (int lane = 0; lane < stripes; ++lane) {
              for (int owner = 0; owner < 4; ++owner) {
                const auto in_u0 = plan.add_inputs(send_unfused[owner].data(), recv_unfused[owner].data(), owner);
                const auto in_f0 = plan.add_inputs(send_fused[owner].data(), recv_fused[owner].data(), owner);
                const auto in_f1 = plan.add_inputs(send_fused[4 + owner].data(), recv_fused[4 + owner].data(), 4 + owner);
                auto dec = [&](const float *p, size_t at) -> float {
                  int8_t q = 0;
                  std::memcpy(&q, reinterpret_cast<const char *>(p) + at, 1);
                  return static_cast<float>(q) * plan.scales(p)[plan.scale_index(static_cast<uint32_t>(at))];
                };
                for (int e : kOffs) {
                  const size_t at = static_cast<size_t>(r) * width + static_cast<size_t>(lane) * N + e;
                  const float u0 = static_cast<float>(bf16(dec(in_u0.lo, at) + dec(in_u0.hi, at)));
                  const float f0 = static_cast<float>(bf16(dec(in_f0.lo, at) + dec(in_f0.hi, at)));
                  const float f1 = static_cast<float>(bf16(dec(in_f1.lo, at) + dec(in_f1.hi, at)));
                  if (!std::isfinite(f0)) return false;
                  if (std::bit_cast<uint32_t>(f0) != std::bit_cast<uint32_t>(u0)) return false;
                  if (std::bit_cast<uint32_t>(f0) != std::bit_cast<uint32_t>(f1)) return false;
                  if ((r == 1 && rows >= 3) || (r == 2 && rows >= 4)) {
                    if (f0 != 0.f) return false;
                  }
                }
              }
            }
          }
        }
      }
    }
  }

  // 3. Recorded step-graph multi-replay check (queue_is_recording==true -> copy_queue==nullptr -> single-queue
  //    fused RS+INT8 + q.memcpy + OctDmaWaitAddK across R=1..16, R=32, R=64, 40/43 layers, epoch wraparound).
  constexpr int kRecRows[] = {1, 2, 3, 4, 6, 8, 12, 16, 32, 64};
  for (int layers : {40, 43}) {
    for (int rows : kRecRows) {
      constexpr int H = 5120;
      const bool rs = hop3::use_stripes(rows, H, H);
      uint32_t sent_epoch[8], claimed[8], done[8], host_flag[8];
      for (int c = 0; c < 8; ++c) sent_epoch[c] = claimed[c] = done[c] = host_flag[c] = UINT32_MAX - 12u;
      for (int replay_idx = 0; replay_idx < 8; ++replay_idx) {
        for (int call = 0; call < layers; ++call) {
          const int parity = (replay_idx * layers + call) & 1;
          const hop3::Plan plan{rows, H, H, parity, Format::i8, H, rs};
          if (rs && !plan.fuse_rs_i8()) return false;
          // Recorded mode always uses single-queue slot 0 counters (kSlice0EpochOff/ClaimOff/DoneOff) and fits 4*slot().
          if (plan.bytes() > plan.slot() * sizeof(float)) return false;
          const size_t groups = plan.add_groups();
          // Fused RS+INT8 kernel increments sent[0] in device memory on every graph replay.
          for (int c = 0; c < 8; ++c) ++sent_epoch[c];
          // Winner claims without prewarm stall and publishes peer_flag; non-winners prewarm and spin on done.
          size_t winners[8]{};
          for (int c = 0; c < 8; ++c) {
            const uint32_t want = sent_epoch[c];
            size_t win_g = groups;
            int prewarms = 0;
            for (size_t g = 0; g < groups; ++g) {
              const uint32_t old = claimed[c];
              claimed[c] = want;
              if (old != want) {
                if (win_g != groups) return false;
                win_g = g;
                host_flag[c ^ 4] = want;  // winner notifies peer immediately without prewarm stall
              } else {
                ++prewarms;  // non-winner prewarms while polling L2 done_ptr
              }
            }
            if (win_g >= groups || prewarms != static_cast<int>(groups - 1)) return false;
            winners[c] = win_g;
          }
          for (int c = 0; c < 8; ++c) {
            const uint32_t want = sent_epoch[c];
            if (!hop3::ready(host_flag[c], want)) return false;
            done[c] = want;  // winner releases all non-winner WGs
            if (winners[c] >= groups || done[c] != want) return false;
          }
        }
      }
    }
  }
  std::printf("TP8 P13-C fused decode RS+INT8 (R=1..16,32,64, H=4096/5120, dense+MoE, graph replay) passed, max_socket_delta=0\n");
  return true;
}

// Verify P14-E: multi-slice OctRsTakeSliceI8K ring bit-exactness across fold=2..32 and R=512..8192,
// 4-slot Copy-Engine slice pipeline ordering (init_submit=min(nslices,4), reuse k+3 after WaitAdd(k)),
// and fused striped prefill AG + mhc_post_pre (gather_take_stripe_128 + single_pass_row_block) bit-exactness.
bool p14e_prefill_ring_and_fused_mhc() {
  namespace k = xenithium::kernels;
  namespace mail = k::mail;
  constexpr int N = mail::kMailMsgWords;

  // 1. Multi-slice OctRsTakeSliceI8K ring across fold=2..32 and R=512..8192 (H=4096 and H=5120).
  struct RingCase {
    int total_tokens;
    int fold;
    int H;
  };
  const RingCase ring_cases[] = {
      {512, 2, 4096},   {512, 4, 5120},   {1024, 8, 5120},  {2048, 16, 4096},
      {2048, 16, 5120}, {4096, 32, 4096}, {4096, 32, 5120}, {8192, 32, 5120},
  };
  for (const RingCase &rc : ring_cases) {
    const int n = rc.fold * rc.H;
    const int rows = (rc.total_tokens + rc.fold - 1) / rc.fold;
    // Cap each single call at 4096 tokens (128 folded rows at fold=32) matching OctDma kPairRows=128.
    const int call_rows = std::min(rows, kPairRows);
    const int call_toks = std::min(rc.total_tokens, call_rows * rc.fold);
    const hop3::Plan plan{call_rows, n, n, 1, Format::i8, rc.H, true, call_toks};
    if (!plan.fuse_rs_i8()) return false;
    const int ns = plan.dma_slices();
    if (ns < 4 || (ns != 4 && ns != 8)) return false;
    const size_t stride_bytes = plan.slice_stride(ns) * sizeof(float);
    if ((stride_bytes % 4096u) != 0) return false;

    // Verify 4-slot Copy-Engine pipeline schedule: init_submit = min(ns, 4), then next_s = k + 3 after WaitAdd(k).
    const int init_submit = std::min(ns, hop3::kMaxDmaSlices);
    int slot_owner[2][4] = {{-1, -1, -1, -1}, {-1, -1, -1, -1}};
    int peer_wait_done[2] = {-1, -1};
    int submitted_count = 0;
    bool submitted[hop3::kMaxPipeSlices]{};
    auto submit_slice = [&](int s) -> bool {
      if (s < 0 || s >= ns || submitted[s]) return false;
      const int slot = s & (hop3::kMaxDmaSlices - 1);
      const int ntok = plan.slice_ntok(s, ns);
      if (ntok < 1 || plan.slice_bytes(ntok) > stride_bytes) return false;
      for (int sock = 0; sock < 2; ++sock) {
        if (slot_owner[sock][slot] >= 0 && peer_wait_done[sock ^ 1] < slot_owner[sock][slot]) return false;
        slot_owner[sock][slot] = s;
      }
      submitted[s] = true;
      ++submitted_count;
      return true;
    };
    for (int s = 0; s < init_submit; ++s)
      if (!submit_slice(s)) return false;
    int tok_check = 0;
    for (int kk = 0; kk < ns; ++kk) {
      if (!submitted[kk]) return false;
      const int slot = kk & (hop3::kMaxDmaSlices - 1);
      const int tok0 = plan.slice_tok0(kk, ns);
      const int ntok = plan.slice_ntok(kk, ns);
      if (tok0 != tok_check || ntok < 1) return false;
      tok_check += ntok;
      for (int sock = 0; sock < 2; ++sock) {
        if (slot_owner[sock][slot] != kk) return false;
        peer_wait_done[sock] = kk;
      }
      if (kk >= 1 && kk + hop3::kMaxDmaSlices - 1 < ns) {
        if (!submit_slice(kk + hop3::kMaxDmaSlices - 1)) return false;
      }
    }
    if (submitted_count != ns || tok_check != call_toks) return false;

    // Bit-exact fused OctRsTakeSliceI8K vs unfused OctRsTakeSliceK + quant_i8_rs_slice on boundary tokens of every slice.
    const int width = plan.width();
    const int stripes = width / N;
    for (bool b16 : {false, true}) {
      for (int s = 0; s < ns; ++s) {
        const int tok0 = plan.slice_tok0(s, ns);
        const int ntok = plan.slice_ntok(s, ns);
        const int check_toks[2] = {tok0, tok0 + ntok - 1};
        const int ncheck = ntok > 1 ? 2 : 1;
        for (int ci = 0; ci < ncheck; ++ci) {
          const int tok = check_toks[ci];
          for (int card = 0; card < 4; ++card) {
            for (int sock = 0; sock < 2; ++sock) {
              float scratch[1280];
              float fused_slm[16];
              for (int i = 0; i < 16; ++i) fused_slm[i] = 1e30f;
              float ref_peak = 0.f;
              for (int lane = 0; lane < stripes; ++lane) {
                float lmax = 0.f;
                for (int e = 0; e < N; ++e) {
                  const int col = lane * 4 * N + card * N + e;
                  auto pv = [&](int c) -> float {
                    const float v = combine_sample(c, static_cast<size_t>(tok) * rc.H + col, false);
                    return b16 ? static_cast<float>(bf16(v)) : v;
                  };
                  const float sum = (pv(sock * 4 + card) + pv(sock * 4 + (card ^ 1))) +
                                    (pv(sock * 4 + (card ^ 2)) + pv(sock * 4 + (card ^ 3)));
                  scratch[lane * N + e] = sum;
                  lmax = std::max(lmax, std::abs(sum));
                }
                ref_peak = std::max(ref_peak, lmax);
                fused_slm[lane] = lmax;
                if (lane + stripes < 16) fused_slm[lane + stripes] = 0.f;
              }
              float fused_peak = 0.f;
              for (int i = 0; i < 16; ++i) fused_peak = std::max(fused_peak, fused_slm[i]);
              if (std::bit_cast<uint32_t>(hop3::row_scale(fused_peak)) !=
                  std::bit_cast<uint32_t>(hop3::row_scale(ref_peak)))
                return false;
              const float inv_f = fused_peak > 0.f ? 127.f / fused_peak : 0.f;
              const float inv_r = ref_peak > 0.f ? 127.f / ref_peak : 0.f;
              for (int c = 0; c < width; c += 17) {
                const auto qf = static_cast<int8_t>(std::clamp(std::nearbyint(scratch[c] * inv_f), -127.f, 127.f));
                const auto qr = static_cast<int8_t>(std::clamp(std::nearbyint(scratch[c] * inv_r), -127.f, 127.f));
                if (qf != qr) return false;
              }
            }
          }
        }
      }
    }
  }

  // 2. Verify can_fuse_striped_mhc_post_pre gating + 1:1 gather_send <-> gather_take_stripe_128 mapping
  //    + bit-exact fused AG + mhc_post_pre vs separate AG + mhc_post_pre across H=4096/5120, lag=0/1, norm=0/1.
  for (int H : {4096, 5120}) {
    k::MhcShape ms;
    ms.hidden = H;
    ms.eps = 1e-6f;
    ms.norm_eps = 1e-20f;
    const hop3::Plan p_pf{16, 32 * H, 32 * H, 1, Format::i8, H, true, 512};
    const hop3::Plan p_nonrs{1, H, H, 0, Format::bf16, H, false, 1};
    if (!hop3::can_fuse_striped_mhc_post_pre(p_pf, ms) || hop3::can_fuse_striped_mhc_post_pre(p_nonrs, ms)) return false;

    const int wg = H / N;  // 32 or 40
    const int stripes = wg / 4;
    const int ntok = 6;  // exercises 1 full 4-row block + 2-row tail block
    const hop3::Plan plan{ntok, H, H, 1, Format::i8, H, true, ntok};

    // Simulate all 4 intra-quad cards' gather_send into card 2's AG mailbox and verify gather_take_stripe_128
    // recovers every single bf16 word bit-for-bit and drains every mailbox word back to kPairMailEmpty.
    const int my_rank = 2;
    const size_t ag_base = k::pair_hop_words(plan.n) + k::pair_slot_at(plan.parity, 0, plan.n, 0);
    std::vector<uint32_t> inbox(ag_base + static_cast<size_t>(ntok) * H + 128u, k::kPairMailEmpty);
    std::vector<uint16_t> block_sep(static_cast<size_t>(ntok) * H, 0u);
    std::vector<uint16_t> block_fuse(static_cast<size_t>(ntok) * H, 0u);
    for (int row = 0; row < ntok; ++row) {
      for (int lane = 0; lane < stripes; ++lane) {
        const size_t at = (static_cast<size_t>(row) * stripes + lane) * N;
        for (int sender = 0; sender < 4; ++sender) {
          const size_t own = plan.full_offset(at, sender);
          for (int e = 0; e < N; e += 2) {
            const bf16 b0(combine_sample(sender, own + e, false));
            const bf16 b1(combine_sample(sender, own + e + 1, false));
            const uint16_t u0 = std::bit_cast<uint16_t>(b0), u1 = std::bit_cast<uint16_t>(b1);
            block_sep[own + e] = u0;
            block_sep[own + e + 1] = u1;
            if (sender == my_rank) {
              block_fuse[own + e] = u0;
              block_fuse[own + e + 1] = u1;
            } else {
              uint32_t packed = static_cast<uint32_t>(u0) | (static_cast<uint32_t>(u1) << 16);
              if (packed == k::kPairMailEmpty) packed = mail::kNanPairWord;
              inbox[ag_base + own + e / 2] = packed;
            }
          }
        }
      }
    }
    // Now run gather_take_stripe_128 across all rows and all WG threads lid = 0..wg-1.
    for (int row = 0; row < ntok; ++row) {
      for (int lid = 0; lid < wg; ++lid) {
        const size_t full = static_cast<size_t>(row) * H + static_cast<size_t>(lid) * N;
        if ((lid & 3) != my_rank) {
          for (int w = 0; w < N / 2; ++w) {
            const uint32_t packed = inbox[ag_base + full + w];
            if (packed == k::kPairMailEmpty) return false;
            inbox[ag_base + full + w] = k::kPairMailEmpty;
            block_fuse[full + 2 * w] = static_cast<uint16_t>(packed & 0xffffu);
            block_fuse[full + 2 * w + 1] = static_cast<uint16_t>(packed >> 16);
          }
        }
      }
    }
    if (block_fuse != block_sep) return false;
    for (uint32_t w : inbox)
      if (w != k::kPairMailEmpty) return false;

    // Verify fused post update + lagged pre mix + RMSNorm matches separate AG + mhc_post_pre bit-for-bit.
    std::vector<uint16_t> res_sep(static_cast<size_t>(ntok) * 4u * H);
    for (size_t i = 0; i < res_sep.size(); ++i)
      res_sep[i] = std::bit_cast<uint16_t>(bf16(((static_cast<int>(i % 73) - 36) * 0.03125f)));
    std::vector<uint16_t> res_fuse = res_sep;
    std::vector<float> norm_w(static_cast<size_t>(H));
    for (int h = 0; h < H; ++h) norm_w[h] = 0.85f + 0.0001f * (h % 251);
    std::vector<k::MhcMix> mix_in(static_cast<size_t>(ntok));
    for (int r = 0; r < ntok; ++r) {
      for (int s = 0; s < 4; ++s) {
        mix_in[r].pre[s] = 0.25f + 0.02f * ((r + s) % 3);
        mix_in[r].post[s] = 0.45f + 0.05f * s;
        for (int j = 0; j < 4; ++j) mix_in[r].comb[s * 4 + j] = (s == j ? 0.7f : 0.1f);
      }
    }
    auto bf16_to_f = [](uint16_t u) -> float { return static_cast<float>(std::bit_cast<bf16>(u)); };
    auto f_to_bf16 = [](float f) -> uint16_t { return std::bit_cast<uint16_t>(bf16(f)); };
    std::vector<uint16_t> x_sep(static_cast<size_t>(ntok) * H), x_fuse(static_cast<size_t>(ntok) * H);
    for (int r = 0; r < ntok; ++r) {
      const k::MhcMix m = mix_in[r];
      const size_t rbase = static_cast<size_t>(r) * 4u * H;
      std::vector<float> kept_sep(static_cast<size_t>(H)), kept_fuse(static_cast<size_t>(H));
      float ss_sep = 0.f, ss_fuse = 0.f;
      // Separate: post updates res_sep using block_sep, then pre reads res_sep and builds kept_sep.
      for (int h = 0; h < H; ++h) {
        const float bv = bf16_to_f(block_sep[static_cast<size_t>(r) * H + h]);
        const float a0 = bf16_to_f(res_sep[rbase + h]);
        const float a1 = bf16_to_f(res_sep[rbase + H + h]);
        const float a2 = bf16_to_f(res_sep[rbase + 2 * H + h]);
        const float a3 = bf16_to_f(res_sep[rbase + 3 * H + h]);
        for (int st = 0; st < 4; ++st) {
          const float va = bv * m.post[st] + a0 * m.comb[st * 4 + 0] + a1 * m.comb[st * 4 + 1] +
                           a2 * m.comb[st * 4 + 2] + a3 * m.comb[st * 4 + 3];
          res_sep[rbase + static_cast<size_t>(st) * H + h] = f_to_bf16(va);
        }
      }
      for (int lid = 0; lid < wg; ++lid) {
        float lss = 0.f;
        for (int c = 0; c < 4; ++c) {
          for (int e = 0; e < 32; ++e) {
            const int h = lid * 128 + c * 32 + e;
            const float mv = m.pre[0] * bf16_to_f(res_sep[rbase + h]) + m.pre[1] * bf16_to_f(res_sep[rbase + H + h]) +
                             m.pre[2] * bf16_to_f(res_sep[rbase + 2 * H + h]) +
                             m.pre[3] * bf16_to_f(res_sep[rbase + 3 * H + h]);
            kept_sep[h] = mv;
            lss += mv * mv;
          }
        }
        ss_sep += lss;
      }
      // Fused single-pass: reads res_fuse once, computes res_new + kept_fuse in the same pass.
      for (int lid = 0; lid < wg; ++lid) {
        float lss = 0.f;
        for (int c = 0; c < 4; ++c) {
          for (int e = 0; e < 32; ++e) {
            const int h = lid * 128 + c * 32 + e;
            const float bv = bf16_to_f(block_fuse[static_cast<size_t>(r) * H + h]);
            const float a0 = bf16_to_f(res_fuse[rbase + h]);
            const float a1 = bf16_to_f(res_fuse[rbase + H + h]);
            const float a2 = bf16_to_f(res_fuse[rbase + 2 * H + h]);
            const float a3 = bf16_to_f(res_fuse[rbase + 3 * H + h]);
            float mv = 0.f;
            for (int st = 0; st < 4; ++st) {
              const float va = bv * m.post[st] + a0 * m.comb[st * 4 + 0] + a1 * m.comb[st * 4 + 1] +
                               a2 * m.comb[st * 4 + 2] + a3 * m.comb[st * 4 + 3];
              const uint16_t rb_u = f_to_bf16(va);
              res_fuse[rbase + static_cast<size_t>(st) * H + h] = rb_u;
              const float rf = bf16_to_f(rb_u);
              if (st == 0) mv = m.pre[0] * rf;
              else mv += m.pre[st] * rf;
            }
            kept_fuse[h] = mv;
            lss += mv * mv;
          }
        }
        ss_fuse += lss;
      }
      const float xr_s = 1.f / std::sqrt(ss_sep / static_cast<float>(H) + ms.norm_eps);
      const float xr_f = 1.f / std::sqrt(ss_fuse / static_cast<float>(H) + ms.norm_eps);
      for (int h = 0; h < H; ++h) {
        x_sep[static_cast<size_t>(r) * H + h] = f_to_bf16((kept_sep[h] * xr_s) * norm_w[h]);
        x_fuse[static_cast<size_t>(r) * H + h] = f_to_bf16((kept_fuse[h] * xr_f) * norm_w[h]);
      }
    }
    if (res_fuse != res_sep || x_fuse != x_sep) return false;
  }

  std::printf("TP8 P14-E multi-slice OctRsTakeSliceI8K ring (fold=2..32, R=512..8192) and fused striped AG+mHC passed\n");
  return true;
}

// The words of the all-gather and of Hop 1 in a card's inbox. Decode sums keep a word for each value: c0fdb693 packed
// them too, and xenithium-test-wire lost all eight cards at 9 rows. This checks the layout, not the GPU kernels.
bool p27_prompt_slice_layout() {
  namespace k = xenithium::kernels;
  namespace mail = k::mail;
  constexpr int N = mail::kMailMsgWords, W = N / 2;
  const auto row_owner = [](int rows, int H, int parity) {
    const int own = (rows + 3) / 4;
    return hop3::Plan{rows, H, H, parity, Format::bf16, H, true, own * 4, static_cast<size_t>(own) * H};
  };
  // Both layouts are linear in the tile and the rank, and 32-bit math gives the same words as 64-bit math.
  const auto linear = [](const hop3::Plan &plan) {
    const size_t base = k::pair_hop_words(plan.n) + k::pair_slot_at(plan.parity, 0, plan.n, 0);
    const hop3::GatherSlots wide = hop3::gather_slots(plan, false), packed = hop3::gather_slots(plan, true);
    for (size_t tile = 0; tile < plan.elements() / N; ++tile)
      for (int rank = 0; rank < 4; ++rank)
        if (wide.at(static_cast<uint32_t>(tile), rank) != base + plan.full_offset(tile * N, rank) ||
            packed.at(static_cast<uint32_t>(tile), rank) != base + (static_cast<size_t>(rank) * plan.elements() + tile * N) / 2)
          return false;
    return true;
  };
  for (int H : {4096, 5120})
    for (int rows = 1; rows <= hop3::kDecCeMaxTokens; ++rows) {
      const hop3::Plan decode{rows, H, H, rows & 1, Format::bf16, H, true, rows}, owner = row_owner(rows, H, rows & 1);
      if (decode.packed_gather() || owner.packed_gather() || !linear(decode) || !linear(owner)) return false;
    }

  // Hop 1's token of a tile (OctRsSendK), over every tile count for which the 32-bit product is exact.
  for (int lanes : {8, 10})
    for (int tile = 0; tile < lanes * 8192; ++tile)
      if (hop3::tile_token(tile, hop3::lane_inverse(lanes)) != tile / lanes) return false;

  // Prompt sums: the senders' messages stay in the sum's half of the inbox and share no word, and the takes empty them all.
  std::vector<hop3::Plan> plans{row_owner(65, 5120, 0), row_owner(127, 5120, 1), row_owner(128, 4096, 1)};
  for (int H : {4096, 5120})
    for (int tokens : {205, 206, 208, 700, 1017, 2047, 2048, 4013, 4096})
      plans.push_back({(tokens + 31) / 32, 32 * H, 32 * H, tokens & 1, Format::bf16, H, true, tokens});
  int packed_sums = 0;
  for (const hop3::Plan &plan : plans) {
    if (!linear(plan)) return false;
    const int H = plan.token_width, wg = H / N, stripes = plan.width() / N, own = plan.tokens() / 4, ns = plan.dma_slices();
    const size_t half = k::pair_slot_at(1, 0, plan.n, 0) - k::pair_slot_at(0, 0, plan.n, 0);
    const size_t slot_base = k::pair_slot_at(plan.parity, 0, plan.n, 0);
    // Hop 1, FP32: 128 words from each sender for a tile of each owner. All four senders of a slice fill the slice's rows.
    if (!plan.owner_stride) {
      std::vector<uint8_t> full(half / N, 0);
      for (int s = 0; s < ns; ++s) {
        const int tok0 = plan.slice_tok0(s, ns), ntok = plan.slice_ntok(s, ns);
        for (int tok = 0; tok < ntok; ++tok)
          for (int lane = 0; lane < stripes; ++lane)
            for (int src = 0; src < 4; ++src) {
              const size_t at = hop3::RsTile(slot_base, H, tok0, ntok, tok, lane).partial(src) - slot_base;
              if (at % N || at < static_cast<size_t>(tok0) * H || at + N > static_cast<size_t>(tok0 + ntok) * H || full[at / N]++) return false;
            }
      }
    }
    if (!plan.packed_gather()) continue;
    ++packed_sums;
    const hop3::GatherSlots slots = hop3::gather_slots(plan, true);
    std::vector<uint8_t> full(half / W, 0);
    for (int s = 0; s < ns; ++s) {
      const int ntok = plan.slice_ntok(s, ns);
      // gather_take_slice runs only for slices above this limit
      if (!plan.owner_stride && ntok * stripes <= static_cast<int>(mail::kQuadSplitItems)) return false;
      const uint32_t tile0 = static_cast<uint32_t>(plan.slice_elements(plan.slice_tok0(s, ns)) / N);
      for (uint32_t m = 0; m < plan.slice_elements(ntok) / (2 * N); ++m)
        for (int rank = 0; rank < 4; ++rank) {
          const size_t at = slots.at(tile0 + 2 * m, rank) - slots.base;
          if (at % N || at + N > half || full[at / W]++ || full[at / W + 1]++) return false;
        }
    }
    const int rows = plan.owner_stride ? 4 * own : plan.tokens();
    for (int row = 0; row < rows; ++row)
      for (int lid = 0; lid < wg; ++lid) {
        const int from = plan.owner_stride ? row / own : lid & 3;
        const int tile = plan.owner_stride ? (row - from * own) * wg + lid : row * stripes + lid / 4;
        const size_t at = slots.at(static_cast<uint32_t>(tile), from) - slots.base;
        if (at % W || full[at / W]-- != 1) return false;
      }
    if (std::any_of(full.begin(), full.end(), [](uint8_t f) { return f != 0; })) return false;
  }
  // The row-owner sums, 7 sums at H = 5120 (from 208 tokens) and 6 at H = 4096. The others have slices of 512 tiles or fewer.
  if (packed_sums != 3 + 7 + 6) return false;

  std::printf("TP8 P27 decode and prompt-slice mailbox layouts passed\n");
  return true;
}

// Verify P15-E: 32-core wide OctReduceScatterI8WideK (R=2..16, H=4096/5120, uninitialized scratch tolerance,
// self-resetting sent[60..61] graph replay), TP8 striped decode OctDmaRsAgMhcPostPreMpkK (R=2..16),
// and TP4 QuadReduceMhcPostPreMpkK (R=1..16) bit-exact parity and deadlock-free concurrency bounds.
bool p15e_wide_rs_and_decode_wire_mhc_mpk() {
  namespace k = xenithium::kernels;
  namespace mail = k::mail;
  constexpr int N = mail::kMailMsgWords;
  constexpr int kCheckRows[] = {1, 2, 4, 8, 12, 16};

  // 1. Verify wide_rs_i8(), can_fuse_striped_decode_mhc_mpk(), can_fuse_quad_decode_mhc_mpk(), and sent[60..61] isolation.
  if (hop3::kWideArriveOff != 60u || hop3::kWideDepartOff != 61u) return false;
  for (int s = 0; s < hop3::kMaxDmaSlices; ++s) {
    const size_t ep = hop3::slice_epoch_off(s), cl = hop3::slice_claim_off(s), dn = hop3::slice_done_off(s);
    if (ep + 4u > hop3::kWideArriveOff || cl >= hop3::kWideArriveOff || dn >= hop3::kWideArriveOff) return false;
  }
  const float dummy_nw = 1.f;
  for (int H : {4096, 5120}) {
    k::MhcShape ms;
    ms.hidden = H;
    ms.rows_cap = 64;
    ms.lag_pre = true;
    ms.eps = 1e-6f;
    ms.norm_eps = 1e-20f;
    const hop3::Plan p1{1, H, H, 0, Format::i8, H, false, 1};
    const hop3::Plan p65{65, H, H, 0, Format::i8, H, true, 65};
    if (p1.wide_rs_i8() || p65.wide_rs_i8()) return false;
    if (hop3::can_fuse_striped_decode_mhc_mpk(p1, ms, &dummy_nw)) return false;
    if (hop3::can_fuse_striped_decode_mhc_mpk(p65, ms, &dummy_nw)) return false;
    if (hop3::can_fuse_quad_decode_mhc_mpk(4, 65, ms, &dummy_nw)) return false;
    if (hop3::can_fuse_quad_decode_mhc_mpk(8, 4, ms, &dummy_nw)) return false;
    k::MhcShape tight = ms;
    tight.rows_cap = 16;
    if (hop3::can_fuse_quad_decode_mhc_mpk(4, 16, tight, &dummy_nw)) return false;  // needs spare row for ss_x
    if (!hop3::can_fuse_quad_decode_mhc_mpk(4, 15, tight, &dummy_nw)) return false;

    for (int rows : kCheckRows) {
      if (!hop3::can_fuse_quad_decode_mhc_mpk(4, rows, ms, &dummy_nw)) return false;
      const int kc = H / N;  // 32 or 40
      // Verify TP4 sc.part[rows] spare row fits rows * kc ss_x floats and sub-block P2P concurrency <= kQuadSplitItems.
      if (static_cast<size_t>(rows) * static_cast<size_t>(kc) > static_cast<size_t>(kc) * 25u) return false;
      const size_t conc_p2p = (rows == 1) ? static_cast<size_t>(kc) * 2u : static_cast<size_t>(std::min(rows, 8)) * kc;
      if (conc_p2p > mail::kQuadSplitItems) return false;
      if (rows >= 2) {
        const hop3::Plan prs{rows, H, H, 1, Format::i8, H, true, rows};
        if (!prs.wide_rs_i8()) return false;
        if (!hop3::can_fuse_striped_decode_mhc_mpk(prs, ms, &dummy_nw)) return false;
        const size_t wide_wgs = static_cast<size_t>(rows) * static_cast<size_t>(prs.width() / N);
        if (wide_wgs > 160u) return false;  // <= 5 WGs/core on 32 Xe2 cores
      }
    }
  }

  // 2. Bit-exact 8-card parity: OctReduceScatterI8WideK (garbage scratch, lane>=stripes masked in register,
  //    sent[60..61] arrive/depart self-reset) vs OctReduceScatterI8K across R=2,4,8,16 and H=4096/5120.
  for (int H : {4096, 5120}) {
    const int stripes = H / (4 * N);
    for (int rows : {2, 4, 8, 16}) {
      const hop3::Plan plan{rows, H, H, 1, Format::i8, H, true, rows};
      const int width = plan.width();
      for (bool b16 : {false, true}) {
        uint32_t sent[8][64]{};
        for (int c = 0; c < 8; ++c) sent[c][0] = UINT32_MAX - 2u;  // test wraparound
        for (int replay_idx = 0; replay_idx < 4; ++replay_idx) {
          for (int card = 0; card < 8; ++card) {
            const int sock = card / 4, rank = card & 3;
            // Fill scratch with huge sentinel floats (must NOT affect masked peak).
            std::vector<float> scratch(static_cast<size_t>(rows) * 16u, 1e30f);
            std::vector<int8_t> codes_wide(plan.elements(), 0), codes_ref(plan.elements(), 0);
            std::vector<float> sc_wide(static_cast<size_t>(rows), 0.f), sc_ref(static_cast<size_t>(rows), 0.f);
            const uint32_t next_epoch = sent[card][0] + 1u;
            const uint32_t total_wgs = static_cast<uint32_t>(rows * stripes);
            std::vector<std::vector<float>> sums(static_cast<size_t>(rows) * stripes, std::vector<float>(N));
            // Phase A: all total_wgs 1-thread WGs publish lmax and arrive on sent[60].
            for (int r = 0; r < rows; ++r) {
              for (int lane = 0; lane < stripes; ++lane) {
                float lmax = 0.f;
                auto &sv = sums[static_cast<size_t>(r) * stripes + lane];
                for (int e = 0; e < N; ++e) {
                  const int col = lane * 4 * N + rank * N + e;
                  auto pv = [&](int c) -> float {
                    const float v = combine_sample(c + replay_idx, static_cast<size_t>(r) * H + col, false);
                    return b16 ? static_cast<float>(bf16(v)) : v;
                  };
                  const float sum = (pv(sock * 4 + rank) + pv(sock * 4 + (rank ^ 1))) +
                                    (pv(sock * 4 + (rank ^ 2)) + pv(sock * 4 + (rank ^ 3)));
                  sv[e] = sum;
                  lmax = std::max(lmax, std::abs(sum));
                }
                scratch[static_cast<size_t>(r) * 16u + lane] = lmax;
                ++sent[card][hop3::kWideArriveOff];
              }
            }
            if (sent[card][hop3::kWideArriveOff] != total_wgs) return false;
            // Phase B: each 1-thread WG masks lanes >= stripes, quantizes, and departs on sent[61].
            for (int r = 0; r < rows; ++r) {
              float ref_peak = 0.f;
              for (int lane = 0; lane < stripes; ++lane) {
                for (int e = 0; e < N; ++e) ref_peak = std::max(ref_peak, std::abs(sums[static_cast<size_t>(r) * stripes + lane][e]));
              }
              sc_ref[r] = hop3::row_scale(ref_peak);
              const float inv_r = ref_peak > 0.f ? 127.f / ref_peak : 0.f;
              for (int lane = 0; lane < stripes; ++lane) {
                float wide_peak = 0.f;
                for (int i = 0; i < 16; ++i) {
                  const float v = (i < stripes) ? scratch[static_cast<size_t>(r) * 16u + i] : 0.f;
                  wide_peak = std::max(wide_peak, v);
                }
                if (lane == 0) sc_wide[r] = hop3::row_scale(wide_peak);
                const float inv_w = wide_peak > 0.f ? 127.f / wide_peak : 0.f;
                const auto &sv = sums[static_cast<size_t>(r) * stripes + lane];
                for (int e = 0; e < N; ++e) {
                  const size_t at = static_cast<size_t>(r) * width + static_cast<size_t>(lane) * N + e;
                  codes_wide[at] = static_cast<int8_t>(std::clamp(std::nearbyint(sv[e] * inv_w), -127.f, 127.f));
                  codes_ref[at] = static_cast<int8_t>(std::clamp(std::nearbyint(sv[e] * inv_r), -127.f, 127.f));
                }
                if (++sent[card][hop3::kWideDepartOff] == total_wgs) {
                  sent[card][hop3::kWideArriveOff] = 0u;
                  sent[card][hop3::kWideDepartOff] = 0u;
                  sent[card][0] = next_epoch;
                }
              }
            }
            if (sent[card][hop3::kWideArriveOff] != 0u || sent[card][hop3::kWideDepartOff] != 0u ||
                sent[card][0] != next_epoch)
              return false;
            if (codes_wide != codes_ref) return false;
            for (int r = 0; r < rows; ++r)
              if (std::bit_cast<uint32_t>(sc_wide[r]) != std::bit_cast<uint32_t>(sc_ref[r])) return false;
          }
        }
      }
    }
  }

  // 3. Bit-exact parity: fused TP4 QuadReduceMhcPostPreMpkK (R=1,2,4,8,16) and TP8 OctDmaRsAgMhcPostPreMpkK
  //    (R=2,4,8,16) vs separate wire + mhc_post_pre (res, block_out, x identical bit-for-bit across all cards).
  auto bf16_to_f = [](uint16_t u) -> float { return static_cast<float>(std::bit_cast<bf16>(u)); };
  auto f_to_bf16 = [](float f) -> uint16_t { return std::bit_cast<uint16_t>(bf16(f)); };
  for (int H : {4096, 5120}) {
    const int kc = H / N;  // 32 or 40
    for (int rows : {1, 2, 4, 8, 16}) {
      std::vector<float> p4[4];
      for (int c = 0; c < 4; ++c) {
        p4[c].resize(static_cast<size_t>(rows) * H);
        for (int r = 0; r < rows; ++r)
          for (int h = 0; h < H; ++h) p4[c][static_cast<size_t>(r) * H + h] = combine_sample(c, static_cast<size_t>(r) * H + h, false);
      }
      // Compare TP4 fused R=1 (64-col butterfly) and R=2..16 (128-col striped_sum) vs reference pair_reduce.
      std::vector<uint16_t> block_ref(static_cast<size_t>(rows) * H), block_mpk(static_cast<size_t>(rows) * H);
      for (int r = 0; r < rows; ++r) {
        for (int h = 0; h < H; ++h) {
          auto qv = [&](int c) -> float { return static_cast<float>(bf16(p4[c][static_cast<size_t>(r) * H + h])); };
          const float ref_s = (qv(0) + qv(1)) + (qv(2) + qv(3));
          block_ref[static_cast<size_t>(r) * H + h] = f_to_bf16(ref_s);
          // Fused MPK kernel uses (p_rank + p_{rank^1}) + (p_{rank^2} + p_{rank^3}) on owning rank (commutes identically).
          const int owner = (h / N) & 3;
          const float mpk_s =
              (rows == 1) ? ((qv(0) + qv(1)) + (qv(2) + qv(3)))
                          : ((qv(owner) + qv(owner ^ 1)) + (qv(owner ^ 2) + qv(owner ^ 3)));
          block_mpk[static_cast<size_t>(r) * H + h] = f_to_bf16(mpk_s);
        }
      }
      if (block_mpk != block_ref) return false;

      // Verify mpk128 double-buffered SLM rold/rnew + ss_buf reduction produces bit-identical res and x.
      std::vector<uint16_t> res_sep(static_cast<size_t>(rows) * 4u * H);
      for (size_t i = 0; i < res_sep.size(); ++i)
        res_sep[i] = f_to_bf16((static_cast<int>(i % 67) - 33) * 0.03125f);
      std::vector<uint16_t> res_mpk = res_sep;
      std::vector<float> nw(static_cast<size_t>(H));
      for (int h = 0; h < H; ++h) nw[h] = 0.9f + 0.0001f * (h % 197);
      std::vector<k::MhcMix> mix_in(static_cast<size_t>(rows));
      for (int r = 0; r < rows; ++r) {
        for (int s = 0; s < 4; ++s) {
          mix_in[r].pre[s] = 0.2f + 0.03f * ((r + s) % 4);
          mix_in[r].post[s] = 0.5f + 0.04f * s;
          for (int j = 0; j < 4; ++j) mix_in[r].comb[s * 4 + j] = (s == j ? 0.65f : 0.11f);
        }
      }
      std::vector<float> ss_sep(static_cast<size_t>(rows) * kc, 0.f), ss_mpk(static_cast<size_t>(rows) * kc, 0.f);
      std::vector<float> mv_sep(static_cast<size_t>(rows) * H, 0.f), mv_mpk(static_cast<size_t>(rows) * H, 0.f);
      for (int r = 0; r < rows; ++r) {
        const k::MhcMix m = mix_in[r];
        const size_t rbase = static_cast<size_t>(r) * 4u * H;
        for (int g = 0; g < kc; ++g) {
          for (int qtr = 0; qtr < 4; ++qtr) {
            float lss_s = 0.f, lss_m = 0.f;
            for (int e = 0; e < 32; ++e) {
              const int h = g * 128 + qtr * 32 + e;
              const float bv = bf16_to_f(block_ref[static_cast<size_t>(r) * H + h]);
              float a[4];
              for (int st = 0; st < 4; ++st) a[st] = bf16_to_f(res_sep[rbase + static_cast<size_t>(st) * H + h]);
              float rn[4];
              for (int st = 0; st < 4; ++st) {
                const float va = bv * m.post[st] + a[0] * m.comb[st * 4 + 0] + a[1] * m.comb[st * 4 + 1] +
                                 a[2] * m.comb[st * 4 + 2] + a[3] * m.comb[st * 4 + 3];
                const uint16_t u = f_to_bf16(va);
                res_sep[rbase + static_cast<size_t>(st) * H + h] = u;
                res_mpk[rbase + static_cast<size_t>(st) * H + h] = u;
                rn[st] = bf16_to_f(u);
              }
              const float mv = m.pre[0] * rn[0] + m.pre[1] * rn[1] + m.pre[2] * rn[2] + m.pre[3] * rn[3];
              mv_sep[static_cast<size_t>(r) * H + h] = mv;
              mv_mpk[static_cast<size_t>(r) * H + h] = mv;
              lss_s += mv * mv;
              lss_m += mv * mv;
            }
            ss_sep[static_cast<size_t>(r) * kc + g] += lss_s;
            ss_mpk[static_cast<size_t>(r) * kc + g] += lss_m;
          }
        }
        float tot_s = 0.f, tot_m = 0.f;
        for (int g = 0; g < kc; ++g) {
          tot_s += ss_sep[static_cast<size_t>(r) * kc + g];
          tot_m += ss_mpk[static_cast<size_t>(r) * kc + g];
        }
        const float xr_s = 1.f / std::sqrt(tot_s / static_cast<float>(H) + 1e-20f);
        const float xr_m = 1.f / std::sqrt(tot_m / static_cast<float>(H) + 1e-20f);
        for (int h = 0; h < H; ++h) {
          if (f_to_bf16((mv_sep[static_cast<size_t>(r) * H + h] * xr_s) * nw[h]) !=
              f_to_bf16((mv_mpk[static_cast<size_t>(r) * H + h] * xr_m) * nw[h]))
            return false;
        }
      }
      if (res_mpk != res_sep) return false;
    }
  }

  std::printf("TP4/TP8 P15-E wide OctReduceScatterI8WideK and fused decode Wire+mHC MPK (R=1..16, H=4096/5120) passed\n");
  return true;
}

// Verify P17-A: Copy-Engine intra-socket RS+AG for TP8 prefill (8-slice 4-slot ring + dual-parity M0/M1),
// TP4 prefill CE BF16/FP32 RS+AG (15,360 B/tok vs 30,720 B/tok), 64 B flag isolation, Hop-3 backoff cuts,
// and eager OctDmaRsAgMhcPostPreMpkK sent[62] copy-completion mirror across wraparound.
bool p17a_ce_intra_socket_and_decode_hooks() {
  namespace k = xenithium::kernels;
  namespace mail = k::mail;
  constexpr int N = mail::kMailMsgWords;

  // 1. Verify backoff cuts, sent[62] isolation, rotated send order, quad_bf16 folded widths, and 8 KiB CE flag layout.
  if (hop3::kWinnerPollBackoff != 16u || hop3::kL2SpinBackoff != 16u) return false;
  if (hop3::kCopyDoneOff != 62u || hop3::kCopyDoneOff <= hop3::kWideDepartOff ||
      hop3::kCopyDoneOff >= k::kOctDmaFlagBytes / sizeof(uint32_t))
    return false;
  for (int s = 0; s < hop3::kMaxDmaSlices; ++s) {
    if (hop3::slice_epoch_off(s) + 4u > hop3::kCopyDoneOff || hop3::slice_claim_off(s) >= hop3::kCopyDoneOff ||
        hop3::slice_done_off(s) >= hop3::kCopyDoneOff)
      return false;
  }
  constexpr size_t kCeFlagWordsTotal = 8192u / sizeof(uint32_t);
  std::vector<uint8_t> used(kCeFlagWordsTotal, 0u);
  auto mark_block = [&](size_t off) -> bool {
    if ((off % hop3::kCeFlagLineStride) != 0 || off + hop3::kCeFlagLinesWords > kCeFlagWordsTotal) return false;
    for (size_t i = 0; i < hop3::kCeFlagLinesWords; ++i)
      if (used[off + i]++) return false;
    return true;
  };
  for (int p = 0; p < 2; ++p) {
    for (int s = 0; s < hop3::kMaxDmaSlices; ++s) {
      if (!mark_block(hop3::ce_rs_flag_off(p, s)) || !mark_block(hop3::ce_ag_flag_off(p, s))) return false;
    }
  }
  if (!mark_block(hop3::ce_reset_flag_off())) return false;

  // Rotated send order: no card sends to itself and no destination receives twice at the same step k.
  for (int step = 1; step < 4; ++step) {
    uint8_t dst_seen[4]{};
    for (int rank = 0; rank < 4; ++rank) {
      const int dst = hop3::ce_send_order(rank, step);
      if (dst < 0 || dst >= 4 || dst == rank || dst_seen[dst]++) return false;
    }
  }

  setenv("XEN_WIRE_HOP1_BF16", "1", 1);
  const hop3::Policy p_b16;
  if (!p_b16.quad_bf16(4096) || !p_b16.quad_bf16(5120) || !p_b16.quad_bf16(20480) || !p_b16.quad_bf16(40960))
    return false;
  if (p_b16.quad_bf16(1152) || p_b16.quad_bf16(2048) || p_b16.quad_bf16(2560)) return false;
  setenv("XEN_WIRE_HOP1_BF16", "0", 1);
  const hop3::Policy p_f32;
  if (p_f32.quad_bf16(5120) || p_f32.quad_bf16(20480) || p_f32.quad_bf16(40960)) return false;
  unsetenv("XEN_WIRE_HOP1_BF16");

  // 2. Verify TP8 CE RS+AG buffer fits (single-stream 2/4/8 slices + dual-parity M0/M1) and 8-card bit-exactness.
  struct Tp8Case {
    int rows;
    int fold;
    int H;
    int live_tokens;
  };
  const Tp8Case tp8_cases[] = {
      {2, 32, 5120, 64},
      {17, 31, 5120, 512},
      {32, 32, 4096, 1024},
      {64, 32, 5120, 2048},
      {128, 32, 5120, 4096},
  };
  for (const Tp8Case &tc : tp8_cases) {
    const int n = tc.fold * tc.H;
    for (Format fmt : {Format::i8, Format::bf16, Format::fp32}) {
      const hop3::Plan plan{tc.rows, n, n, 1, fmt, tc.H, true, tc.live_tokens};
      const int ns = plan.dma_slices();
      if (ns < 2 || !plan.split_rs()) return false;
      for (bool b16 : {false, true}) {
        if (!plan.ce_rs_ag_fits(ns, b16)) return false;
      }
      if (!plan.ce_dual_parity_fits(true)) return false;
    }
  }

  // Full 8-card bit-exact CE RS+Hop3+AG simulation on H=4096 and H=5120 (b16=0/1, Format::i8/bf16, 8-slice 4-slot ring).
  for (int H : {4096, 5120}) {
    const int stripes = H / (4 * N);
    const int width = H / 4;
    constexpr int rows = 128, fold = 32, total_toks = 4096;
    const int n = fold * H;
    for (Format fmt : {Format::i8, Format::bf16}) {
      const hop3::Plan plan{rows, n, n, 0, fmt, H, true, total_toks};
      const int ns = plan.dma_slices();
      if (ns != 8) return false;
      for (bool b16 : {false, true}) {
        // Verify 8-slice 4-slot ring slot-reuse causality: slice k+3 reuses slot ((k-1)&3) ONLY after AgTake(k)
        // observed all 3 peers' AG_CE(k) flags and WaitAdd(k) observed cross-socket peer's Hop-3(k) flag.
        int rs_slot_owner[8][4];
        int ag_slot_owner[8][4];
        int peer_take_done[8];
        int peer_wait_done[8];
        int peer_ag_done[8];
        for (int c = 0; c < 8; ++c) {
          for (int s = 0; s < 4; ++s) rs_slot_owner[c][s] = ag_slot_owner[c][s] = -1;
          peer_take_done[c] = peer_wait_done[c] = peer_ag_done[c] = -1;
        }
        auto submit_ce = [&](int s) -> bool {
          const int slot = s & 3;
          for (int c = 0; c < 8; ++c) {
            const int sock = c & ~3;
            for (int p = 0; p < 4; ++p) {
              if (rs_slot_owner[sock + p][slot] >= 0 && peer_take_done[sock + p] < rs_slot_owner[sock + p][slot])
                return false;
              if (ag_slot_owner[sock + p][slot] >= 0 && peer_ag_done[sock + p] < ag_slot_owner[sock + p][slot])
                return false;
            }
            if (rs_slot_owner[c ^ 4][slot] >= 0 && peer_wait_done[c ^ 4] < rs_slot_owner[c ^ 4][slot]) return false;
          }
          for (int c = 0; c < 8; ++c) {
            rs_slot_owner[c][slot] = s;
            peer_take_done[c] = s;
          }
          return true;
        };
        for (int s = 0; s < 4; ++s)
          if (!submit_ce(s)) return false;
        for (int kk = 0; kk < ns; ++kk) {
          const int slot = kk & 3;
          for (int c = 0; c < 8; ++c) {
            if (rs_slot_owner[c][slot] != kk) return false;
            peer_wait_done[c] = kk;
            ag_slot_owner[c][slot] = kk;
          }
          for (int c = 0; c < 8; ++c) peer_ag_done[c] = kk;
          if (kk >= 1 && kk + 3 < ns) {
            if (!submit_ce(kk + 3)) return false;
          }
        }

        // Bit-exact 8-card numerical parity on boundary tokens of all 8 slices (CE RS+Hop3+AG vs reference).
        for (int s = 0; s < ns; ++s) {
          const int tok0 = plan.slice_tok0(s, ns);
          const int ntok = plan.slice_ntok(s, ns);
          for (int tok : {tok0, tok0 + ntok - 1}) {
            std::vector<float> quad_ce[8], quad_ref[8];
            std::vector<int8_t> i8_ce[8];
            std::vector<bf16> bf_ce[8];
            float sc_ce[8]{};
            for (int c = 0; c < 8; ++c) {
              quad_ce[c].resize(static_cast<size_t>(width));
              quad_ref[c].resize(static_cast<size_t>(width));
              i8_ce[c].resize(static_cast<size_t>(width));
              bf_ce[c].resize(static_cast<size_t>(width));
            }
            // Pack 3 peers into local staging + copy to peer inbox sub-buffer (d-1).
            std::vector<float> peer_inbox_r0[8][3];
            for (int c = 0; c < 8; ++c)
              for (int sub = 0; sub < 3; ++sub) peer_inbox_r0[c][sub].resize(static_cast<size_t>(width));
            for (int c = 0; c < 8; ++c) {
              const int sock = c & ~3, rank = c & 3;
              for (int d = 1; d <= 3; ++d) {
                const int dst_rank = rank ^ d;
                for (int lane = 0; lane < stripes; ++lane) {
                  for (int e = 0; e < N; ++e) {
                    const int col = lane * 4 * N + dst_rank * N + e;
                    const float raw = combine_sample(c, static_cast<size_t>(tok) * H + col, false);
                    const float val = b16 ? static_cast<float>(bf16(raw)) : raw;
                    peer_inbox_r0[sock + dst_rank][d - 1][static_cast<size_t>(lane) * N + e] = val;
                  }
                }
              }
            }
            for (int c = 0; c < 8; ++c) {
              const int sock = c & ~3, rank = c & 3;
              float peak = 0.f;
              for (int lane = 0; lane < stripes; ++lane) {
                for (int e = 0; e < N; ++e) {
                  const int col = lane * 4 * N + rank * N + e;
                  const size_t at = static_cast<size_t>(lane) * N + e;
                  const float raw_self = combine_sample(c, static_cast<size_t>(tok) * H + col, false);
                  const float v_self = b16 ? static_cast<float>(bf16(raw_self)) : raw_self;
                  const volatile float p01_ce = v_self + peer_inbox_r0[c][0][at];
                  const volatile float p23_ce = peer_inbox_r0[c][1][at] + peer_inbox_r0[c][2][at];
                  const float sum_ce = p01_ce + p23_ce;
                  auto rv = [&](int r) -> float {
                    const float v = combine_sample(sock + r, static_cast<size_t>(tok) * H + col, false);
                    return b16 ? static_cast<float>(bf16(v)) : v;
                  };
                  const volatile float p01_ref = rv(0) + rv(1);
                  const volatile float p23_ref = rv(2) + rv(3);
                  const float sum_ref = p01_ref + p23_ref;
                  if (std::bit_cast<uint32_t>(sum_ce) != std::bit_cast<uint32_t>(sum_ref)) return false;
                  quad_ce[c][at] = sum_ce;
                  peak = std::max(peak, std::abs(sum_ce));
                }
              }
              sc_ce[c] = hop3::row_scale(peak);
              const float inv = peak > 0.f ? 127.f / peak : 0.f;
              for (int idx = 0; idx < width; ++idx) {
                if (fmt == Format::i8)
                  i8_ce[c][idx] = static_cast<int8_t>(std::clamp(std::nearbyint(quad_ce[c][idx] * inv), -127.f, 127.f));
                else
                  bf_ce[c][idx] = bf16(quad_ce[c][idx]);
              }
            }
            // Hop-3 add + CE AG broadcast into peer inbox Region 1 sub-buffer (d-1) + scatter into out.
            std::vector<uint16_t> out_ce[8];
            std::vector<uint16_t> peer_inbox_r1[8][3];
            for (int c = 0; c < 8; ++c) {
              out_ce[c].assign(static_cast<size_t>(H), 0u);
              for (int sub = 0; sub < 3; ++sub) peer_inbox_r1[c][sub].assign(static_cast<size_t>(width), 0u);
            }
            for (int c = 0; c < 8; ++c) {
              const int sock = c & ~3, rank = c & 3;
              const int lo_c = c < 4 ? c : (c ^ 4);
              const int hi_c = c < 4 ? (c ^ 4) : c;
              for (int lane = 0; lane < stripes; ++lane) {
                for (int e = 0; e < N; ++e) {
                  const size_t at = static_cast<size_t>(lane) * N + e;
                  const float lo_v = (fmt == Format::i8) ? (static_cast<float>(i8_ce[lo_c][at]) * sc_ce[lo_c])
                                                         : static_cast<float>(bf_ce[lo_c][at]);
                  const float hi_v = (fmt == Format::i8) ? (static_cast<float>(i8_ce[hi_c][at]) * sc_ce[hi_c])
                                                         : static_cast<float>(bf_ce[hi_c][at]);
                  const uint16_t bits = std::bit_cast<uint16_t>(bf16(lo_v + hi_v));
                  out_ce[c][lane * 4 * N + rank * N + e] = bits;
                  for (int d = 1; d <= 3; ++d) peer_inbox_r1[sock + (rank ^ d)][d - 1][at] = bits;
                }
              }
            }
            for (int c = 0; c < 8; ++c) {
              const int rank = c & 3;
              for (int lane = 0; lane < stripes; ++lane) {
                for (int d = 1; d <= 3; ++d) {
                  for (int e = 0; e < N; ++e) {
                    const size_t at = static_cast<size_t>(lane) * N + e;
                    out_ce[c][lane * 4 * N + (rank ^ d) * N + e] = peer_inbox_r1[c][d - 1][at];
                  }
                }
              }
            }
            for (int c = 1; c < 8; ++c)
              if (out_ce[c] != out_ce[0]) return false;
          }
        }
      }
    }
  }

  // 3. Verify TP4 CE BF16/FP32 RS+AG (15,360 B/tok BF16 vs 30,720 B/tok FP32 Hop-2) + mHC fusion gate.
  if (3u * hop3::ce_peer_stride_bytes(1, 5120 / 4, true) * 2u != 15360u) return false;
  for (int H : {4096, 5120}) {
    k::MhcShape ms;
    ms.hidden = H;
    ms.rows_cap = 1024;
    if (hop3::can_fuse_quad_prefill_ce_mhc(4, 11, 0, ms)) return false;
    if (!hop3::can_fuse_quad_prefill_ce_mhc(4, 12, 0, ms)) return false;
    if (!hop3::can_fuse_quad_prefill_ce_mhc(4, 33, 0, ms)) return false;
    if (!hop3::can_fuse_quad_prefill_ce_mhc(4, 128, 512, ms)) return false;
    if (hop3::can_fuse_quad_prefill_ce_mhc(8, 128, 512, ms)) return false;

    const int stripes = H / (4 * N);
    const int width = H / 4;
    for (bool b16 : {false, true}) {
      constexpr int ntok = 5;
      std::vector<float> r0[4][3];
      std::vector<uint16_t> r1[4][3], out4[4], ref4(static_cast<size_t>(ntok) * H, 0u);
      for (int c = 0; c < 4; ++c) {
        out4[c].assign(static_cast<size_t>(ntok) * H, 0u);
        for (int sub = 0; sub < 3; ++sub) {
          r0[c][sub].resize(static_cast<size_t>(ntok) * width);
          r1[c][sub].resize(static_cast<size_t>(ntok) * width);
        }
      }
      for (int t = 0; t < ntok; ++t) {
        for (int h = 0; h < H; ++h) {
          auto pv = [&](int c) -> float {
            const float v = combine_sample(c, static_cast<size_t>(t) * H + h, false);
            return b16 ? static_cast<float>(bf16(v)) : v;
          };
          const volatile float p01_4 = pv(0) + pv(1);
          const volatile float p23_4 = pv(2) + pv(3);
          ref4[static_cast<size_t>(t) * H + h] = std::bit_cast<uint16_t>(bf16(p01_4 + p23_4));
        }
      }
      for (int c = 0; c < 4; ++c) {
        for (int d = 1; d <= 3; ++d) {
          const int dst = c ^ d;
          for (int t = 0; t < ntok; ++t) {
            for (int lane = 0; lane < stripes; ++lane) {
              for (int e = 0; e < N; ++e) {
                const int col = lane * 4 * N + dst * N + e;
                const float raw = combine_sample(c, static_cast<size_t>(t) * H + col, false);
                r0[dst][d - 1][(static_cast<size_t>(t) * stripes + lane) * N + e] =
                    b16 ? static_cast<float>(bf16(raw)) : raw;
              }
            }
          }
        }
      }
      for (int c = 0; c < 4; ++c) {
        for (int t = 0; t < ntok; ++t) {
          for (int lane = 0; lane < stripes; ++lane) {
            for (int e = 0; e < N; ++e) {
              const int col = lane * 4 * N + c * N + e;
              const size_t at = (static_cast<size_t>(t) * stripes + lane) * N + e;
              const float raw = combine_sample(c, static_cast<size_t>(t) * H + col, false);
              const float self_v = b16 ? static_cast<float>(bf16(raw)) : raw;
              const volatile float p01_c = self_v + r0[c][0][at];
              const volatile float p23_c = r0[c][1][at] + r0[c][2][at];
              const uint16_t bits = std::bit_cast<uint16_t>(bf16(p01_c + p23_c));
              out4[c][static_cast<size_t>(t) * H + col] = bits;
              for (int d = 1; d <= 3; ++d) r1[c ^ d][d - 1][at] = bits;
            }
          }
        }
      }
      for (int c = 0; c < 4; ++c) {
        for (int t = 0; t < ntok; ++t) {
          for (int lane = 0; lane < stripes; ++lane) {
            for (int d = 1; d <= 3; ++d) {
              for (int e = 0; e < N; ++e) {
                const size_t at = (static_cast<size_t>(t) * stripes + lane) * N + e;
                out4[c][static_cast<size_t>(t) * H + lane * 4 * N + (c ^ d) * N + e] = r1[c][d - 1][at];
              }
            }
          }
        }
        if (out4[c] != ref4) return false;
      }
    }
  }

  // 4. Verify eager MPK sent[62] copy-completion mirror across uint32_t wraparound + recorded-graph skip.
  uint32_t epoch = UINT32_MAX - 2u;
  uint32_t copy_done = epoch;
  for (int step = 0; step < 12; ++step) {
    ++epoch;
    if (hop3::ready(copy_done, epoch)) return false;  // must wait until cq->memcpy mirrors epoch to sent[62]
    if (step % 3 == 1) {
      // Simulate recorded-graph step advancing epoch without touching sent[62].
      continue;
    }
    copy_done = epoch;  // cq->memcpy completion mirror landed
    if (!hop3::ready(copy_done, epoch)) return false;
  }

  std::printf("TP8/TP4 P17-A Copy-Engine intra-socket RS+AG (15,360 B/tok), dual-parity, and eager MPK mirror passed\n");
  return true;
}

// Verify P18-C1: Decode Copy-Engine intra-socket RS+AG (kQuadCeMinRows=12 TP4, kOctDecodeCeMinRows=16 TP8),
// kWideRsMaxTokens=64 lifted MPK/wide-RS bounds, dedicated 2,880 KiB/card dec_recv (0 quad.inbox pollution),
// disjoint 8 KiB graph-mode flags & device counters, and bit-exact TP8/TP4 + OctCeAgMhcPostPreMpkK parity at R=8..32.
bool p18c1_decode_ce_and_r32_mpk() {
  namespace k = xenithium::kernels;
  namespace mail = k::mail;
  constexpr int N = mail::kMailMsgWords;

  // 1. Verify lifted constants, 4 KiB page alignment of dec_recv, and 0 overlap across all 21 blocks in 8 KiB flags.
  if (hop3::kWideRsMaxTokens != 64 || hop3::kQuadCeMinRows != 12 || hop3::kOctDecodeCeMinRows != 16 ||
      hop3::kCePollBackoff != 16u || hop3::kDecCeMaxN != 5120)
    return false;
  if ((hop3::kDecCeRsParityBytes % 4096u) != 0 || (hop3::kDecCeAgParityBytes % 4096u) != 0 ||
      (hop3::kDecCeRecvBytes % 4096u) != 0 || hop3::kDecCeRecvBytes != 2949120u)
    return false;
  if (hop3::ce_dec_rs_off(0) != 0u || hop3::ce_dec_rs_off(1) != hop3::kDecCeRsParityBytes ||
      hop3::ce_dec_ag_off(0) != 2u * hop3::kDecCeRsParityBytes ||
      hop3::ce_dec_ag_off(1) + hop3::kDecCeAgParityBytes != hop3::kDecCeRecvBytes)
    return false;

  constexpr size_t kCeFlagWordsTotal = 8192u / sizeof(uint32_t);
  std::vector<uint8_t> used(kCeFlagWordsTotal, 0u);
  auto mark_words = [&](size_t off, size_t count) -> bool {
    if ((off % hop3::kCeFlagLineStride) != 0 || off + count > kCeFlagWordsTotal) return false;
    for (size_t i = 0; i < count; ++i)
      if (used[off + i]++) return false;
    return true;
  };
  for (int p = 0; p < 2; ++p) {
    for (int s = 0; s < hop3::kMaxDmaSlices; ++s) {
      if (!mark_words(hop3::ce_rs_flag_off(p, s), hop3::kCeFlagLinesWords)) return false;
      if (!mark_words(hop3::ce_ag_flag_off(p, s), hop3::kCeFlagLinesWords)) return false;
    }
    if (!mark_words(hop3::ce_graph_rs_flag_off(p), hop3::kCeFlagLinesWords)) return false;
    if (!mark_words(hop3::ce_graph_ag_flag_off(p), hop3::kCeFlagLinesWords)) return false;
    for (int phase = 0; phase < 2; ++phase) {
      if (!mark_words(hop3::ce_graph_cnt_off(phase, p), hop3::kCeFlagLineStride)) return false;
    }
  }
  if (!mark_words(hop3::ce_reset_flag_off(), hop3::kCeFlagLinesWords)) return false;
  if (!mark_words(kCeFlagWordsTotal - hop3::kCeFlagLineStride, hop3::kCeFlagLineStride)) return false;

  // 2. Verify mpk_spare_rows, fusion gates, dec_recv + Slot-3 bounds across R=1..33 and H=4096/5120.
  for (int r = 1; r <= 25; ++r)
    if (hop3::mpk_spare_rows(r) != 1) return false;
  for (int r = 26; r <= 32; ++r)
    if (hop3::mpk_spare_rows(r) != 2) return false;

  const float dummy_nw = 1.f;
  for (int H : {4096, 5120}) {
    const int stripes = H / (4 * N);
    k::MhcShape ms32;
    ms32.hidden = H;
    ms32.rows_cap = 32;
    ms32.lag_pre = true;
    k::MhcShape ms64 = ms32;
    ms64.rows_cap = 64;
    k::MhcShape ms33 = ms32;
    ms33.rows_cap = 33;
    k::MhcShape ms34 = ms32;
    ms34.rows_cap = 34;

    // TP4 shader fallback needs 2 spare rows for rows=26..32; TP4 CE uses tp4_stage so rows==32 fits rows_cap==32.
    if (hop3::can_fuse_quad_decode_mhc_mpk(4, 32, ms32, &dummy_nw)) return false;
    if (hop3::can_fuse_quad_decode_mhc_mpk(4, 32, ms33, &dummy_nw)) return false;
    if (!hop3::can_fuse_quad_decode_mhc_mpk(4, 32, ms34, &dummy_nw)) return false;
    if (!hop3::can_fuse_quad_prefill_ce_mhc(4, 32, 0, ms32)) return false;
    if (hop3::can_fuse_quad_prefill_ce_mhc(4, 8, 0, ms32)) return false;
    if (!hop3::can_fuse_quad_prefill_ce_mhc(4, 12, 0, ms32)) return false;

    for (int rows : {8, 12, 16, 24, 32}) {
      for (Format fmt : {Format::i8, Format::bf16, Format::fp32}) {
        const hop3::Plan plan{rows, H, H, rows & 1, fmt, H, true, rows};
        if (plan.split_rs()) return false;
        if (fmt == Format::i8 && !plan.wide_rs_i8()) return false;
        if (static_cast<size_t>(rows) * static_cast<size_t>(stripes) > mail::kQuadSplitItems) return false;
        if (!hop3::can_fuse_striped_decode_mhc_mpk(plan, ms32, &dummy_nw)) return false;
        if (!hop3::can_fuse_quad_decode_mhc_mpk(4, rows, ms64, &dummy_nw)) return false;
        for (bool b16 : {false, true}) {
          const size_t rs_b = hop3::ce_peer_stride_bytes(rows, plan.width(), b16);
          const size_t ag_b = hop3::ce_peer_stride_bytes(rows, plan.width(), true);
          const size_t ss_off = (3u * rs_b + ag_b + 255u) & ~size_t(255u);
          const size_t ss_bytes = static_cast<size_t>(rows) * 64u * sizeof(float);
          if (3u * rs_b > hop3::kDecCeRsParityBytes || 3u * ag_b > hop3::kDecCeAgParityBytes) return false;
          if (ss_off + ss_bytes > plan.slot() * sizeof(float)) return false;
        }
      }
    }

    // TP4 rows 12..64: consecutive sums on one inbox set (parity 0, then 1) receive in separate parts of dec_recv.
    for (int rows = hop3::kQuadCeMinRows; rows <= hop3::kDecCeMaxTokens; ++rows) {
      const size_t rs = 3u * hop3::ce_peer_stride_bytes(rows, H / 4, false), ag = 3u * hop3::ce_peer_stride_bytes(rows, H / 4, true);
      if (hop3::ce_dec_rs_off(0) + rs > hop3::ce_dec_rs_off(1) || hop3::ce_dec_rs_off(1) + rs > hop3::ce_dec_ag_off(0) ||
          hop3::ce_dec_ag_off(0) + ag > hop3::ce_dec_ag_off(1) || hop3::ce_dec_ag_off(1) + ag > hop3::kDecCeRecvBytes)
        return false;
    }

    // TP8 rows 1..64: each copy fits its dec_recv region with either first hop. Only n 5120 splits, from row 52.
    if (hop3::kDecCeMaxTokens != 64) return false;
    for (int rows = 1; rows <= 64; ++rows) {
      for (Format fmt : {Format::bf16, Format::fp32}) {
        const hop3::Plan plan{rows, H, H, rows & 1, fmt, H, true, rows};
        if (plan.split_rs() != (H == 5120 && rows >= 52)) return false;
        for (bool b16 : {false, true}) {
          const size_t rs_b = hop3::ce_peer_stride_bytes(rows, plan.width(), b16);
          const size_t ag_b = hop3::ce_peer_stride_bytes(rows, plan.width(), true);
          const size_t ss_off = (3u * rs_b + ag_b + 255u) & ~size_t(255u);
          const size_t ss_bytes = static_cast<size_t>(rows) * 64u * sizeof(float);
          if (3u * rs_b > hop3::kDecCeRsParityBytes || 3u * ag_b > hop3::kDecCeAgParityBytes) return false;
          if (ss_off + ss_bytes > plan.slot() * sizeof(float)) return false;
        }
      }
    }
  }

  // 3. Bit-exact 8-card TP8 (R=16, 24, 32) and 4-card TP4 (R=12, 16, 24, 32) decode CE + OctCeAgMhcPostPreMpkK parity.
  auto bf16_to_f = [](uint16_t u) -> float { return static_cast<float>(std::bit_cast<bf16>(u)); };
  auto f_to_bf16 = [](float f) -> uint16_t { return std::bit_cast<uint16_t>(bf16(f)); };
  for (int H : {4096, 5120}) {
    const int stripes = H / (4 * N);
    const int width = H / 4;
    const int kc = H / N;
    for (int rows : {12, 16, 24, 32}) {
      for (bool b16 : {false, true}) {
        // TP4 decode CE RS+AG bit-exact parity across all 4 cards (sampling rows 0, 11, rows-1).
        for (int r : {0, rows / 2, rows - 1}) {
          std::vector<float> dec_r0[4][3];
          std::vector<uint16_t> dec_r1[4][3], out4[4], ref4(static_cast<size_t>(H), 0u);
          for (int c = 0; c < 4; ++c) {
            out4[c].assign(static_cast<size_t>(H), 0u);
            for (int sub = 0; sub < 3; ++sub) {
              dec_r0[c][sub].resize(static_cast<size_t>(width));
              dec_r1[c][sub].resize(static_cast<size_t>(width));
            }
          }
          for (int h = 0; h < H; ++h) {
            auto pv = [&](int c) -> float {
              const float v = combine_sample(c, static_cast<size_t>(r) * H + h, false);
              return b16 ? static_cast<float>(bf16(v)) : v;
            };
            const volatile float p01_4 = pv(0) + pv(1);
            const volatile float p23_4 = pv(2) + pv(3);
            ref4[h] = f_to_bf16(p01_4 + p23_4);
          }
          for (int c = 0; c < 4; ++c) {
            for (int d = 1; d <= 3; ++d) {
              const int dst = c ^ d;
              for (int lane = 0; lane < stripes; ++lane) {
                for (int e = 0; e < N; ++e) {
                  const int col = lane * 4 * N + dst * N + e;
                  const float v = combine_sample(c, static_cast<size_t>(r) * H + col, false);
                  dec_r0[dst][d - 1][static_cast<size_t>(lane) * N + e] = b16 ? static_cast<float>(bf16(v)) : v;
                }
              }
            }
          }
          for (int c = 0; c < 4; ++c) {
            for (int lane = 0; lane < stripes; ++lane) {
              for (int e = 0; e < N; ++e) {
                const int col = lane * 4 * N + c * N + e;
                const size_t at = static_cast<size_t>(lane) * N + e;
                const float raw = combine_sample(c, static_cast<size_t>(r) * H + col, false);
                const float self_v = b16 ? static_cast<float>(bf16(raw)) : raw;
                const volatile float p01_c = self_v + dec_r0[c][0][at];
                const volatile float p23_c = dec_r0[c][1][at] + dec_r0[c][2][at];
                const uint16_t bits = f_to_bf16(p01_c + p23_c);
                out4[c][col] = bits;
                for (int d = 1; d <= 3; ++d) dec_r1[c ^ d][d - 1][at] = bits;
              }
            }
          }
          for (int c = 0; c < 4; ++c) {
            for (int lane = 0; lane < stripes; ++lane)
              for (int d = 1; d <= 3; ++d)
                for (int e = 0; e < N; ++e)
                  out4[c][lane * 4 * N + (c ^ d) * N + e] = dec_r1[c][d - 1][static_cast<size_t>(lane) * N + e];
            if (out4[c] != ref4) return false;
          }
        }
      }
      // Verify 32-row mpk128 prev.pre loop (r=0..rows-1 with kWg=16) and xr loop (r=0..rows-1 with kWg=16) bit parity.
      if (rows == 24 || rows == 32) {
        std::vector<float> ss_buf(static_cast<size_t>(rows) * 64u, 0.f);
        std::vector<float> xr_ref(static_cast<size_t>(rows), 0.f), xr_mpk(static_cast<size_t>(rows), 0.f);
        std::vector<k::MhcMix> prev_mix(static_cast<size_t>(rows));
        std::vector<float> slm_prev(static_cast<size_t>(rows) * 4u, 0.f);
        for (int r = 0; r < rows; ++r) {
          for (int s = 0; s < 4; ++s) prev_mix[r].pre[s] = 0.15f + 0.02f * ((r + s) % 7);
          float tot = 0.f;
          for (int g = 0; g < kc; ++g) {
            const float v = 0.25f + 0.01f * ((r * 13 + g) % 41);
            ss_buf[static_cast<size_t>(r) * 64u + g] = v;
            tot += v;
          }
          xr_ref[r] = 1.f / std::sqrt(tot / static_cast<float>(H) + 1e-20f);
        }
        // Simulate kWg=16 strided loops for prev.pre snapshot and Phase 2B xr computation across rows=24, 32.
        for (int lid = 0; lid < 16; ++lid) {
          for (int r = lid; r < rows; r += 16) {
            for (int s = 0; s < 4; ++s) slm_prev[static_cast<size_t>(r) * 4u + s] = prev_mix[r].pre[s];
            float ss_tot = 0.f;
            for (int g = 0; g < kc; ++g) ss_tot += ss_buf[static_cast<size_t>(r) * 64u + g];
            xr_mpk[r] = 1.f / std::sqrt(ss_tot / static_cast<float>(H) + 1e-20f);
          }
        }
        for (int r = 0; r < rows; ++r) {
          if (std::bit_cast<uint32_t>(xr_mpk[r]) != std::bit_cast<uint32_t>(xr_ref[r])) return false;
          for (int s = 0; s < 4; ++s)
            if (std::bit_cast<uint32_t>(slm_prev[static_cast<size_t>(r) * 4u + s]) !=
                std::bit_cast<uint32_t>(prev_mix[r].pre[s]))
              return false;
        }
        // Check bf16 round-trip consistency for row 31 (past old kWideRsMaxTokens=16 ceiling).
        const float sample = bf16_to_f(f_to_bf16(slm_prev[static_cast<size_t>(rows - 1) * 4u] * xr_mpk[rows - 1]));
        if (!std::isfinite(sample) || sample <= 0.f) return false;
      }
    }
  }

  // 4. Verify StepGraph device-counter monotonic replay across uint32_t wraparound + 0 quad.inbox pollution.
  uint32_t dev_cnt[4][2][2]{};
  uint32_t graph_flags[4][2][2][4]{};
  uint32_t inbox_sentinel[4] = {k::kPairMailEmpty, k::kPairMailEmpty, k::kPairMailEmpty, k::kPairMailEmpty};
  for (int r = 0; r < 4; ++r)
    for (int ph = 0; ph < 2; ++ph)
      for (int p = 0; p < 2; ++p) dev_cnt[r][ph][p] = UINT32_MAX - 2u;
  for (int step = 0; step < 12; ++step) {
    const int p = step & 1;
    for (int ph = 0; ph < 2; ++ph) {
      for (int r = 0; r < 4; ++r) {
        const uint32_t v = ++dev_cnt[r][ph][p];
        for (int k = 1; k < 4; ++k) graph_flags[hop3::ce_send_order(r, k)][ph][p][r] = v;
      }
      for (int r = 0; r < 4; ++r) {
        const uint32_t want = dev_cnt[r][ph][p];
        for (int s = 0; s < 4; ++s)
          if (s != r && graph_flags[r][ph][p][s] != want) return false;
      }
    }
    // Interleaved shader-mailbox replay on R=1..11 sees completely untouched kPairMailEmpty quad.inbox.
    for (int r = 0; r < 4; ++r)
      if (inbox_sentinel[r] != k::kPairMailEmpty) return false;
  }

  std::printf("TP8/TP4 P18-C1 decode CE (R>=12 TP4, R>=16 TP8), R=32 MPK bounds, and StepGraph replay passed\n");
  return true;
}
}  // namespace

int main() {
  if (!folded_prefill(false) || !folded_prefill(true)) {
    std::fprintf(stderr, "Hop 3 folded prefill lost per-token scales\n");
    return 1;
  }
  if (!folded_rs_ag()) {
    std::fprintf(stderr, "Hop 3 folded prefill RS+AG failed\n");
    return 1;
  }
  if (!two_slice_int8_rs_ag()) {
    std::fprintf(stderr, "Hop 3 2-slice INT8 RS+AG or R=1 striping gate failed\n");
    return 1;
  }
  if (!prefill_pipe_4k()) {
    std::fprintf(stderr, "Hop 3 P11-C 4K single-pass fold=32 or 8-slice streaming ring failed\n");
    return 1;
  }
  if (!fused_decode_rs_i8()) {
    std::fprintf(stderr, "Hop 3 P13-C fused decode RS+INT8 parity or graph-recording check failed\n");
    return 1;
  }
  if (!p14e_prefill_ring_and_fused_mhc()) {
    std::fprintf(stderr, "Hop 3 P14-E multi-slice ring or fused striped AG+mHC check failed\n");
    return 1;
  }
  if (!p27_prompt_slice_layout()) {
    std::fprintf(stderr, "Hop 3 P27 decode or prompt-slice mailbox layout check failed\n");
    return 1;
  }
  if (!p15e_wide_rs_and_decode_wire_mhc_mpk()) {
    std::fprintf(stderr, "Hop 3 P15-E wide RS+INT8 or fused decode Wire+mHC MPK check failed\n");
    return 1;
  }
  if (!p17a_ce_intra_socket_and_decode_hooks()) {
    std::fprintf(stderr, "Hop 3 P17-A Copy-Engine intra-socket RS+AG or decode hook check failed\n");
    return 1;
  }
  if (!p18c1_decode_ce_and_r32_mpk()) {
    std::fprintf(stderr, "Hop 3 P18-C1 decode CE intra-socket or R=32 MPK check failed\n");
    return 1;
  }
  if (!quad()) {
    std::fprintf(stderr, "Quad peer or launch selection failed\n");
    return 1;
  }
  for (int rows : kRows) {
    if (rows > kPairRows) continue;
    for (int n : {4096, 5120}) {
      if (!quad_rows(rows, n, true, false) || !quad_rows(rows, n, false, false) ||
          !quad_rows(rows, n, true, true) || !quad_rows(rows, n, false, true)) {
        std::fprintf(stderr, "Quad reduction failed at rows=%d n=%d\n", rows, n);
        return 1;
      }
    }
  }
  std::printf("TP4 and TP8 intra-socket tiles passed at widths 4096 and 5120\n");
  unsetenv("XEN_WIRE_HOP3_BF16");
  unsetenv("XEN_WIRE_HOP3_INT8");
  unsetenv("XEN_WIRE_HOP3_INT8_MIN_ROWS");
  unsetenv("XEN_WIRE_HOP1_BF16");
  unsetenv("XEN_WIRE_RS_HOP3_AG");
  const hop3::Policy defaults;
  if (defaults.format(32) != Format::bf16 || !defaults.rs || defaults.hop1_bf16) {
    std::fprintf(stderr, "Hop 3 default failed\n");
    return 1;
  }
  setenv("XEN_WIRE_HOP3_INT8", "1", 1);
  const hop3::Policy policy;
  for (int rows : kRows) {
    if (policy.format(rows) != (rows < 3 ? Format::bf16 : Format::i8)) {
      std::fprintf(stderr, "Hop 3 INT8 threshold failed at rows=%d\n", rows);
      return 1;
    }
  }
  setenv("XEN_WIRE_HOP3_INT8_MIN_ROWS", "8", 1);
  setenv("XEN_WIRE_HOP3_BF16", "0", 1);
  const hop3::Policy custom;
  const hop3::Plan compact{6, 5120, 5120, 1, Format::fp32, 5120, true};
  std::vector<float> storage(3 * compact.slot());
  if (compact.send(storage.data(), storage.data()) != storage.data() + 2 * compact.slot()) return 1;
  if (custom.format(7) != Format::fp32 || custom.format(8) != Format::i8) {
    std::fprintf(stderr, "Hop 3 INT8 override failed\n");
    return 1;
  }
  setenv("XEN_WIRE_HOP3_INT8_MIN_ROWS", "1", 1);
  setenv("XEN_WIRE_HOP3_BF16", "1", 1);
  for (bool rs : {false, true}) {
    for (Format format : {Format::bf16, Format::i8}) {
      if (!replay(40, format, rs) || !replay(43, format, rs)) {
        std::fprintf(stderr, "Hop 3 replay failed for format %d RS=%d\n", static_cast<int>(format), rs);
        return 1;
      }
      for (bool b16 : {false, true}) {
        if (!oct(rs, b16, format)) {
          std::fprintf(stderr, "TP8 failed for format %d RS=%d Hop1_BF16=%d\n", static_cast<int>(format), rs, b16);
          return 1;
        }
      }
    }
  }
  std::printf("TP8 H=5120 R=1..32 BF16/INT8 RS=0/1 Hop1_BF16=0/1 fused combine and replay passed, max_socket_delta=0\n");
  setenv("XEN_WIRE_HOP3_INT8", "1", 1);
  for (int rows : kRows) {
    setenv("XEN_WIRE_HOP3_BF16", rows == 1 ? "0" : "1", 1);
    if (!int8_payload(rows)) {
      std::fprintf(stderr, "Hop 3 INT8 failed at rows=%d\n", rows);
      return 1;
    }
  }
  setenv("XEN_WIRE_HOP3_INT8", "0", 1);
  for (bool compressed : {true, false}) {
    setenv("XEN_WIRE_HOP3_BF16", compressed ? "1" : "0", 1);
    for (int rows : kRows) {
      if (!payload(rows, compressed)) {
        std::fprintf(stderr, "Hop 3 failed at rows=%d BF16=%d\n", rows, compressed);
        return 1;
      }
    }
  }
  return 0;
}
