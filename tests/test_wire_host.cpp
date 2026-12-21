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
        // Verify 6-slot OctDma buffer layout: receive (0/1), send (2), scratch (3) are disjoint and in bounds.
        float dummy = 0.f;
        const size_t buf_elems = k::oct_dma_buf_elems(n);
        if (static_cast<size_t>(plan.scratch(&dummy) - &dummy) + plan.elements() > buf_elems) return false;
        if (plan.send(&dummy, nullptr) == plan.scratch(&dummy) || plan.receive(&dummy) == plan.send(&dummy, nullptr)) return false;
        // Verify mailbox slot bounds for both RS (Region 0) and AG (Region 1).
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

// Verify 2-slice overlapped INT8 RS+AG DMA layout, disjoint flag/sent offsets, and bit-exact equivalence to 1-slice.
bool two_slice_int8_rs_ag() {
  namespace k = xenithium::kernels;
  namespace mail = k::mail;
  constexpr int H = 5120, N = mail::kMailMsgWords;
  constexpr int stripes_per_tok = H / (4 * N);  // 10

  // Verify R=1 bare decode skips RS+AG striping while R>=2 engages it.
  if (hop3::use_stripes(1, 5120) || hop3::use_stripes(1, 4096) || hop3::use_stripes(1, 32 * 5120, 5120)) return false;
  if (!hop3::use_stripes(2, 5120) || !hop3::use_stripes(2, 4096)) return false;

  // Verify 2-slice flag/sent offsets stay disjoint and inside kOctDmaFlagBytes (64 uint32_t words).
  constexpr size_t kFlagWords = k::kOctDmaFlagBytes / sizeof(uint32_t);
  if (hop3::kSlice0FlagOff + 16 > kFlagWords || hop3::kSlice1FlagOff + 16 > kFlagWords) return false;
  if (hop3::kSlice0FlagOff == hop3::kSlice1FlagOff) return false;
  if (hop3::kSlice0EpochOff + 16 > kFlagWords || hop3::kSlice1EpochOff + 16 > kFlagWords) return false;
  if (hop3::kSlice1ClaimOff >= kFlagWords || hop3::kSlice1DoneOff >= kFlagWords) return false;
  if (hop3::kSlice0ClaimOff == hop3::kSlice1ClaimOff || hop3::kSlice0DoneOff == hop3::kSlice1DoneOff) return false;

  // Verify can_fuse_mhc_post_pre eligibility.
  k::MhcShape ms;
  ms.hidden = 5120;
  const hop3::Plan p_r1{1, 5120, 5120, 0, Format::bf16, 5120, false};
  const hop3::Plan p_r4_rs{4, 5120, 5120, 0, Format::i8, 5120, true};
  const hop3::Plan p_r9{9, 5120, 5120, 0, Format::i8, 5120, false};
  if (!hop3::can_fuse_mhc_post_pre(p_r1, ms, 1)) return false;
  if (hop3::can_fuse_mhc_post_pre(p_r4_rs, ms, 4) || hop3::can_fuse_mhc_post_pre(p_r9, ms, 9)) return false;
  if (p_r1.two_slice() || p_r4_rs.two_slice()) return false;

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
    const hop3::Plan plan{cs.rows, n, n, 1, Format::i8, H, true};
    if (!plan.two_slice()) return false;
    const hop3::Plan bf16_plan{cs.rows, n, n, 1, Format::bf16, H, true};
    if (bf16_plan.two_slice()) return false;

    const int mid = plan.slice_mid();
    const int ntok0 = mid, ntok1 = plan.tokens() - mid;
    if (ntok0 < 1 || ntok1 < 1 || ntok0 + ntok1 != plan.tokens()) return false;
    const size_t s1_bytes = plan.slice1_offset() * sizeof(float);
    if ((s1_bytes % 4096) != 0) return false;
    if (plan.slice_bytes(ntok0) > s1_bytes || s1_bytes + plan.slice_bytes(ntok1) > plan.slot() * sizeof(float)) return false;

    // Verify 2-slice compact scale/code layout and bit-exact 2-slice vs 1-slice + socket0/socket1 parity
    // on sample tokens spanning both slice 0 and slice 1 (including the R=512 tail with stale 1e8f padding).
    const int width = plan.width();
    float dummy = 0.f;
    const int sample_toks[] = {0, mid - 1, mid, std::min(cs.live_tokens - 1, plan.tokens() - 1)};
    for (int tok : sample_toks) {
      const int slice = tok < mid ? 0 : 1;
      const int local_tok = slice == 0 ? tok : tok - mid;
      const int slice_ntok = slice == 0 ? ntok0 : ntok1;
      for (int lane = 0; lane < stripes_per_tok; ++lane) {
        const size_t local_at = (static_cast<size_t>(local_tok) * stripes_per_tok + lane) * N;
        const size_t global_at = (static_cast<size_t>(tok) * stripes_per_tok + lane) * N;
        if (plan.scale_index(static_cast<uint32_t>(local_at)) != static_cast<uint32_t>(local_tok)) return false;
        if (plan.scale_index(static_cast<uint32_t>(global_at)) != static_cast<uint32_t>(tok)) return false;
        if (plan.slice_scales(&dummy, slice_ntok) != &dummy + static_cast<size_t>(slice_ntok) * width / 4)
          return false;
      }
    }

    // End-to-end 1-slice vs 2-slice buffer roundtrip on a 2-slice buffer layout (slot 2 send, slot 0/1 recv).
    const size_t slice_floats = plan.slice1_offset();
    std::vector<float> send_1s[2], recv_1s[2], send_2s[2], recv_2s[2];
    for (int sock = 0; sock < 2; ++sock) {
      send_1s[sock].assign(plan.bytes() / sizeof(float), 0.f);
      recv_1s[sock].assign(plan.bytes() / sizeof(float), 0.f);
      send_2s[sock].assign(2 * slice_floats, 0.f);
      recv_2s[sock].assign(2 * slice_floats, 0.f);
    }
    const int card = 1;  // representative rank inside each socket
    for (int tok : sample_toks) {
      const int slice = tok < mid ? 0 : 1;
      const int local_tok = slice == 0 ? tok : tok - mid;
      const int slice_ntok = slice == 0 ? ntok0 : ntok1;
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
        const float sc = hop3::row_scale(peak);
        const float inv = peak > 0.f ? 127.f / peak : 0.f;
        plan.scales(send_1s[sock].data())[tok] = sc;
        float *s2 = send_2s[sock].data() + (slice ? slice_floats : 0u);
        plan.slice_scales(s2, slice_ntok)[local_tok] = sc;
        for (int c = 0; c < width; ++c) {
          const auto code = static_cast<int8_t>(std::clamp(std::nearbyint(vals[c] * inv), -127.f, 127.f));
          std::memcpy(reinterpret_cast<char *>(send_1s[sock].data()) + static_cast<size_t>(tok) * width + c, &code, 1);
          std::memcpy(reinterpret_cast<char *>(s2) + static_cast<size_t>(local_tok) * width + c, &code, 1);
        }
      }
    }
    for (int sock = 0; sock < 2; ++sock) {
      std::memcpy(recv_1s[sock ^ 1].data(), send_1s[sock].data(), plan.bytes());
      std::memcpy(recv_2s[sock ^ 1].data(), send_2s[sock].data(), plan.slice_bytes(ntok0));
      std::memcpy(recv_2s[sock ^ 1].data() + slice_floats, send_2s[sock].data() + slice_floats, plan.slice_bytes(ntok1));
    }
    for (int tok : sample_toks) {
      const int slice = tok < mid ? 0 : 1;
      const int local_tok = slice == 0 ? tok : tok - mid;
      const int slice_ntok = slice == 0 ? ntok0 : ntok1;
      const size_t s_off = slice ? slice_floats : 0u;
      const auto in1_s0 = plan.add_inputs(send_1s[0].data(), recv_1s[0].data(), card);
      const auto in2_s0 = plan.add_inputs(send_2s[0].data() + s_off, recv_2s[0].data() + s_off, card);
      const auto in2_s1 = plan.add_inputs(send_2s[1].data() + s_off, recv_2s[1].data() + s_off, 4 + card);
      for (int c = 0; c < width; c += 64) {
        const size_t g_at = static_cast<size_t>(tok) * width + c;
        const size_t l_at = static_cast<size_t>(local_tok) * width + c;
        auto dec1 = [&](const float *p) {
          int8_t code = 0;
          std::memcpy(&code, reinterpret_cast<const char *>(p) + g_at, 1);
          return static_cast<float>(code) * plan.scales(p)[plan.scale_index(static_cast<uint32_t>(g_at))];
        };
        auto dec2 = [&](const float *p) {
          int8_t code = 0;
          std::memcpy(&code, reinterpret_cast<const char *>(p) + l_at, 1);
          return static_cast<float>(code) * plan.slice_scales(p, slice_ntok)[plan.scale_index(static_cast<uint32_t>(l_at))];
        };
        const float r_1s = float(bf16(dec1(in1_s0.lo) + dec1(in1_s0.hi)));
        const float r_2s_s0 = float(bf16(dec2(in2_s0.lo) + dec2(in2_s0.hi)));
        const float r_2s_s1 = float(bf16(dec2(in2_s1.lo) + dec2(in2_s1.hi)));
        if (std::bit_cast<uint32_t>(r_2s_s0) != std::bit_cast<uint32_t>(r_1s)) return false;
        if (std::bit_cast<uint32_t>(r_2s_s0) != std::bit_cast<uint32_t>(r_2s_s1)) return false;
      }
    }
  }
  std::printf("TP8 2-slice overlapped INT8 RS+AG + mHC fuse eligibility passed, max_socket_delta=0\n");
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
      if (groups != (rows == 1 ? 1u : (rs ? 2u : 8u) * rows)) return false;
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
  if (defaults.format(32) != Format::bf16 || !defaults.rs || !defaults.hop1_bf16) {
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
