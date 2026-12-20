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
    const int chunks = 4096 / k::pair_cols(rows, 4096, false);
    if (k::mail::quad_split(rows, rows * chunks)) return false;
  }
  return k::mail::quad_split(128, 128 * (4096 / k::pair_cols(128, 4096, false)));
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
    const hop3::Plan plan{tile, n, n_max, parity, hop3::compressed()};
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
  if (!quad()) {
    std::fprintf(stderr, "Quad peer or launch selection failed\n");
    return 1;
  }
  unsetenv("XEN_WIRE_HOP3_BF16");
  if (!hop3::compressed() || !replay(40) || !replay(43)) {
    std::fprintf(stderr, "Hop 3 default or replay failed\n");
    return 1;
  }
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
