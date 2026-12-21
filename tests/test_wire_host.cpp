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
    auto input = [&](int rank, size_t at) {
      const float x = (rank & 1 ? -1.f : 1.f) * (rank + 1 + float((at / stride + rank * 113) % 991) / 997.f);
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
      const float ref = (input(0, at) + input(1, at)) + (input(2, at) + input(3, at));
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

bool folded_prefill() {
  // 512 prompt tokens at the measured fold occupy 17 wire rows. The last
  // 15 positions may still hold large partial sums from another prompt.
  constexpr int width = 5120, fold = 31, rows = 17, tokens = rows * fold;
  const hop3::Plan plan{rows, fold * width, fold * width, 1, Format::i8, width};
  if (plan.bytes() != tokens * (width + sizeof(float)) || plan.bytes() > plan.slot() * sizeof(float)) return false;
  std::vector<float> send(plan.bytes() / sizeof(float)), recv(send.size());
  for (int i = 0; i < tokens; ++i)
    plan.scales(send.data())[i] = hop3::row_scale(i < 512 ? float(i + 1) : 1e8f);
  std::memcpy(recv.data(), send.data(), plan.bytes());
  for (int i = 0; i < 512; ++i) {
    for (int col = 0; col < width; col += 256) {
      const auto index = plan.scale_index(i * width + col);
      if (plan.scales(recv.data())[index] != hop3::row_scale(float(i + 1))) return false;
    }
  }
  return true;
}

bool replay(int layers, Format format) {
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
      const hop3::Plan plan{rows, n, n, parity, format};
      float *send = plan.send(buf.data(), nullptr), *recv = plan.receive(buf.data());
      if (recv + plan.bytes() / sizeof(float) > send) return false;
      const int card = call % 8;
      const auto inputs = plan.add_inputs(send, recv, card);
      if (inputs.lo != (card < 4 ? send : recv) || inputs.hi != (card < 4 ? recv : send)) return false;
      const uint32_t want = ++epoch;
      if (hop3::ready(local, want) || hop3::ready(flag, want)) return false;
      std::memcpy(recv, &want, sizeof(want));
      const size_t groups = plan.add_groups();
      if (groups != (rows == 1 ? 1u : 8u * rows)) return false;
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
  if (!folded_prefill()) {
    std::fprintf(stderr, "Hop 3 folded prefill lost per-token scales\n");
    return 1;
  }
  if (!quad()) {
    std::fprintf(stderr, "Quad peer or launch selection failed\n");
    return 1;
  }
  for (int rows : kRows) {
    if (rows > kPairRows) continue;
    for (int n : {4096, 5120}) {
      if (!quad_rows(rows, n, true, false) || !quad_rows(rows, n, false, false) || !quad_rows(rows, n, false, true)) {
        std::fprintf(stderr, "Quad reduction failed at rows=%d n=%d\n", rows, n);
        return 1;
      }
    }
  }
  std::printf("TP4 and TP8 intra-socket tiles passed at widths 4096 and 5120\n");
  unsetenv("XEN_WIRE_HOP3_BF16");
  unsetenv("XEN_WIRE_HOP3_INT8");
  unsetenv("XEN_WIRE_HOP3_INT8_MIN_ROWS");
  if (hop3::Policy{}.format(32) != Format::bf16) {
    std::fprintf(stderr, "Hop 3 default failed\n");
    return 1;
  }
  setenv("XEN_WIRE_HOP3_INT8", "1", 1);
  const hop3::Policy policy;
  for (int rows : kRows) {
    if (policy.format(rows) != (rows < 4 ? Format::bf16 : Format::i8)) {
      std::fprintf(stderr, "Hop 3 INT8 threshold failed at rows=%d\n", rows);
      return 1;
    }
  }
  setenv("XEN_WIRE_HOP3_INT8_MIN_ROWS", "8", 1);
  setenv("XEN_WIRE_HOP3_BF16", "0", 1);
  const hop3::Policy custom;
  if (custom.format(7) != Format::fp32 || custom.format(8) != Format::i8) {
    std::fprintf(stderr, "Hop 3 INT8 override failed\n");
    return 1;
  }
  for (Format format : {Format::bf16, Format::i8}) {
    if (!replay(40, format) || !replay(43, format)) {
      std::fprintf(stderr, "Hop 3 replay failed for format %d\n", static_cast<int>(format));
      return 1;
    }
  }
  setenv("XEN_WIRE_HOP3_INT8_MIN_ROWS", "1", 1);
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
