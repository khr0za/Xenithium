// Host model of a TP8 Hop 3 copy and the two queues' flag ordering. No devices or queues.
#include <algorithm>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include <sycl/ext/oneapi/bfloat16.hpp>

#include "../src/kernels/comm/mailbox_esimd.hpp"
#include "../src/kernels/comm/wire_hop3.hpp"

namespace {
namespace hop3 = xenithium::kernels::hop3;
using hop3::Format;
using xenithium::kernels::kPairRows;
using bf16 = sycl::ext::oneapi::bfloat16;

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
    if (local.own != p.own || local.partner != p.partner || local.other != p.other || local.far || local.hops != 2) return false;
  }
  for (int rows = 1; rows <= 16; ++rows) {
    const int cols = k::mail::quad_cols(rows, 4096, false);
    if (cols != k::mail::kMailMsgWords || k::mail::quad_split(rows, rows * (4096 / cols))) return false;
    if (k::mail::quad_cols(rows, 4096, true) != k::pair_cols(rows, 4096, true) ||
        k::mail::quad_cols(rows, 5120, false) != k::pair_cols(rows, 5120, false)) return false;
  }
  return k::mail::quad_split(128, 128 * (4096 / k::mail::quad_cols(128, 4096, false)));
}

float round_bf16(float x) {
  uint32_t u = std::bit_cast<uint32_t>(x);
  u += 0x7fff + ((u >> 16) & 1u);
  return std::bit_cast<float>(u & 0xffff0000u);
}

bool payload(int rows, bool compressed) {
  constexpr int n = 4096, n_max = n + 256;
  constexpr size_t slot = kPairRows * n_max;
  std::vector<float> src(3 * slot), dst(2 * slot), quad(slot);
  float max_rel = 0, max_skew = 0;
  for (int first = 0; first < rows; first += kPairRows) {
    const int tile = std::min(kPairRows, rows - first), parity = (first / kPairRows) & 1;
    const size_t count = tile * n;
    const hop3::Plan plan{tile, n, n_max, parity, hop3::Policy{}.format(tile)};
    if (plan.format != (compressed ? Format::bf16 : Format::fp32)) return false;
    float *send = plan.send(src.data(), quad.data()), *recv = plan.receive(dst.data());
    if (plan.bytes() != count * (compressed ? 2 : 4) || recv != dst.data() + parity * slot ||
        send != (compressed ? src.data() + 2 * slot : quad.data())) return false;

    for (size_t i = 0; i < count; ++i) {
      // Both signs and exact ties with even and odd low bits.
      quad[i] = (i & 1 ? -1.f : 1.f) * (1.f + ((i * 509 + first) % 4096) / 4096.f);
      if (compressed) {
        const bf16 packed = quad[i];
        std::memcpy(reinterpret_cast<char *>(send) + i * sizeof(bf16), &packed, sizeof(bf16));
      }
    }
    std::memcpy(recv, send, plan.bytes());
    for (size_t i = 0; i < count; ++i) {
      float peer;
      if (compressed) {
        bf16 packed;
        std::memcpy(&packed, reinterpret_cast<const char *>(recv) + i * sizeof(bf16), sizeof(bf16));
        peer = packed;
      } else {
        peer = recv[i];
      }
      const float expected = compressed ? round_bf16(quad[i]) : quad[i];
      // Relative error is unbounded near cancellation. Check the exact rounded sum in every case.
      const bool cancel = i % 13 == 0;
      const float local = cancel ? -quad[i] : (i & 1 ? -0.371f : 0.371f);
      const float result = bf16(local + peer);
      if (peer != expected || result != round_bf16(local + expected)) return false;
      const float ref = local + quad[i];
      const float reverse = bf16(quad[i] + (compressed ? float(bf16(local)) : local));
      if (reverse != round_bf16(quad[i] + (compressed ? round_bf16(local) : local))) return false;
      max_skew = std::max(max_skew, std::abs(result - reverse));
      if (!cancel) max_rel = std::max({max_rel, std::abs((result - ref) / ref), std::abs((reverse - ref) / ref)});
    }
  }
  std::printf("%s rows=%d max_rel_err=%.6g max_socket_delta=%.6g\n", compressed ? "BF16" : "FP32", rows, max_rel, max_skew);
  return max_rel <= 1e-2f && (compressed || max_skew == 0);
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
    for (int r = 0; r < tile; ++r) {
      const float half_step = (plan.scales(send[0])[r] + plan.scales(send[1])[r]) * 0.5f;
      for (int c = 0; c < n; ++c) {
        auto decode = [&](float *p) {
          int8_t code;
          std::memcpy(&code, reinterpret_cast<char *>(p) + r * n + c, 1);
          return code * plan.scales(p)[r];
        };
        const float a = bf16(decode(send[0]) + decode(recv[0]));
        const float b = bf16(decode(recv[1]) + decode(send[1]));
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

bool replay(int layers) {
  uint32_t epoch = UINT32_MAX - 50, flag = epoch;
  std::atomic<uint32_t> claimed{epoch};
  uint32_t slots[2]{};
  // One epoch per layer on each wire. Odd layer counts alternate recorded graphs.
  for (int step = 0; step < 256; ++step) {
    for (int call = 0; call < layers; ++call) {
      const int parity = (step * layers + call) & 1;
      const uint32_t want = ++epoch;
      if (hop3::ready(flag, want)) return false;
      slots[parity] = want;
      int publishers = 0;
      const int groups = 1 + step % 16;
      for (int group = 0; group < groups; ++group) {
        if (claimed.exchange(want) != want) {
          flag = want;
          ++publishers;
        }
      }
      if (publishers != 1 || !hop3::ready(flag, want)) return false;
      // The faster peer can finish the next copy before the last group reads this one.
      if (step || call) {
        if (!hop3::ready(flag, want - 1) || slots[parity ^ 1] != want - 1) return false;
      }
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
  unsetenv("XEN_WIRE_HOP3_BF16");
  unsetenv("XEN_WIRE_HOP3_INT8");
  unsetenv("XEN_WIRE_HOP3_INT8_MIN_ROWS");
  if (hop3::Policy{}.format(32) != Format::bf16) {
    std::fprintf(stderr, "Hop 3 default failed\n");
    return 1;
  }
  setenv("XEN_WIRE_HOP3_INT8", "1", 1);
  const hop3::Policy policy;
  for (int rows : {32, 1, 2, 4, 3, 16, 1}) {
    if (policy.format(rows) != (rows < 4 ? Format::bf16 : Format::i8)) {
      std::fprintf(stderr, "Hop 3 INT8 threshold failed at rows=%d\n", rows);
      return 1;
    }
  }
  setenv("XEN_WIRE_HOP3_INT8_MIN_ROWS", "8", 1);
  setenv("XEN_WIRE_HOP3_BF16", "0", 1);
  const hop3::Policy custom;
  if (custom.format(7) != Format::fp32 || custom.format(8) != Format::i8 || !replay(40) || !replay(43)) {
    std::fprintf(stderr, "Hop 3 INT8 override or replay failed\n");
    return 1;
  }
  setenv("XEN_WIRE_HOP3_INT8_MIN_ROWS", "1", 1);
  for (int rows : {1, 4, 6, 16, 128, 2048}) {
    setenv("XEN_WIRE_HOP3_BF16", rows == 1 ? "0" : "1", 1);
    if (!int8_payload(rows)) {
      std::fprintf(stderr, "Hop 3 INT8 failed at rows=%d\n", rows);
      return 1;
    }
  }
  setenv("XEN_WIRE_HOP3_INT8", "0", 1);
  for (bool compressed : {true, false}) {
    setenv("XEN_WIRE_HOP3_BF16", compressed ? "1" : "0", 1);
    for (int rows : {1, 4, 8, 16, 128, 2048}) {
      if (!payload(rows, compressed)) {
        std::fprintf(stderr, "Hop 3 failed at rows=%d BF16=%d\n", rows, compressed);
        return 1;
      }
    }
  }
  return 0;
}
