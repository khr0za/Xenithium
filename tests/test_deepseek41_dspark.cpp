// The 1017 GGUF v3 header, with tokenizer lists, chat template and attribution
// metadata removed. All 78 tensor descriptors are original. No model weights.
// A sparse file exercises the actual loader, three layers and Markov recurrence.
#include "xenithium/arch/deepseek41/dspark.hpp"
#include "xenithium/model/gguf.hpp"
#include "../src/arch/deepseek41/dspark_gpu_linear.hpp"
#include "../src/arch/deepseek41/dspark_attention.hpp"
#include "../src/arch/deepseek41/dspark_batch.hpp"
#include "../src/arch/deepseek41/dspark_gpu_markov.hpp"
#include "../src/arch/deepseek41/dspark_weights.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <unistd.h>

using xenithium::arch::deepseek41::DSpark;

// Replay the device ring addressing and FP32 reductions against the
// reference's contiguous, chronological keys and FP64 accumulators.
static void check_attention() {
  using xenithium::arch::deepseek41::spark::Position;
  using xenithium::arch::deepseek41::spark::attention_ref;
  constexpr int D = 512, W = DSpark::window;
  float error = 0;
  for (int batch : {1, 4, 8, 16}) {
    const int depth = batch == 1 ? 5 : batch == 4 ? 4 : batch == 8 ? 3 : 2;
    DSpark::Block cache(batch * W), draft(batch * depth);
    std::vector<Position> positions;
    for (int i = 0; i < batch; ++i) {
      const int end = i == 1 ? 0 : i == 2 ? 7 : 16384 + 37 * i;
      const int slot = batch - 1 - i;
      positions.push_back({slot, end});
      for (int t = std::max(0, end - W); t < end + depth; ++t) {
        DSpark::Row key(D);
        for (int j = 0; j < D; ++j) key[j] = float((j * 7 + t * 5 + i * 3) % 53 - 26) / 32;
        if (t < end) cache[slot * W + t % W] = std::move(key);
        else draft[i * depth + t - end] = std::move(key);
      }
    }
    for (int r = 0; r < batch * depth; ++r) {
      const auto p = positions[r / depth];
      DSpark::Block keys;
      for (int t = std::max(0, p.pos - W); t < p.pos; ++t) keys.push_back(cache[p.slot * W + t % W]);
      for (int j = 0; j < depth; ++j) keys.push_back(draft[r / depth * depth + j]);
      DSpark::Row q(D);
      for (int j = 0; j < D; ++j) q[j] = float((j * 11 + 3 * r) % 29 - 14) / 16;
      const float sink = r % 3 ? -1.f : 3.f;
      auto ref = q;
      // Position zero isolates the attention from the separate RoPE passes.
      attention_ref(ref, keys, {sink}, 0);
      auto value = [&](int t) -> const DSpark::Row & {
        return t < p.history() ? cache.at(p.past(t)) : draft.at(r / depth * depth + t - p.history());
      };
      std::vector<float> weights(p.history() + depth);
      float peak = sink;
      for (int t = 0; t < int(weights.size()); ++t) {
        float acc[64]{};
        for (int j = 0; j < D; ++j) acc[j % 64] += q[j] * value(t).at(j);
        weights[t] = std::accumulate(acc, acc + 64, 0.f) / std::sqrt(float(D));
        peak = std::max(peak, weights[t]);
      }
      float den = std::exp(sink - peak);
      for (auto &w : weights) den += (w = std::exp(w - peak));
      DSpark::Row out(D);
      for (int t = 0; t < int(weights.size()); ++t)
        for (int j = 0; j < D; ++j) out[j] += value(t)[j] * (weights[t] / den);
      for (int j = 0; j < D; ++j) {
        const float diff = std::abs(out[j] - ref[j]);
        if (!(diff < 1e-5f)) throw std::runtime_error("DSpark ring attention mismatch");
        error = std::max(error, diff);
      }
    }
  }
  std::cout << "DSpark host ring attention B=1,4,8,16 max_abs_diff=" << error << '\n';
}

static void check_markov_batch() {
  namespace k = xenithium::kernels;
  using namespace xenithium::arch::deepseek41::spark;
  namespace d = xenithium::arch::deepseek41;
  constexpr int n = 32, width = 256;
  std::vector<uint16_t> w1(n * width), w2(n * width);
  for (int i = 0; i < n * width; ++i) {
    w1[i] = k::bf16_bits(float((i * 3 + i / 7) % 17 - 8) / 8);
    w2[i] = k::bf16_bits(float((i * 5 + i / 11) % 23 - 11) / 16);
  }
  auto packed = w2;
  pack_markov_w2(reinterpret_cast<uint8_t *>(packed.data()), n);
  auto replay = [&](const std::vector<int> &slots, int depth) {
    const int batch = int(slots.size());
    std::vector<int32_t> inputs(batch * depth, DSpark::mask), tokens(batch * depth, -1);
    std::vector<int32_t> prev(batch);
    for (int s = 0; s < batch; ++s) inputs[s * depth] = prev[s] = slots[s] * 2 + 1;
    for (int step = 0; step < depth; ++step) {
      for (int s = batch; s % 4; ++s)
        if (markov_row(s, batch, depth, step) != (batch - 1) * depth + step)
          throw std::runtime_error("Markov tile padding crossed slot boundary");
      for (int s = 0; s < batch; ++s) {
        const int row = markov_row(s, batch, depth, step);
        const int id = markov_previous(row, step, inputs.data(), tokens.data());
        if (id != prev[s]) throw std::runtime_error("Markov latent crossed slot boundary");
        float x[width];
        for (int j = 0; j < width; ++j) x[j] = k::bf16_value(w1[id * width + j]);
        double reference[n];
        k::dense_ref_bf16(x, w2.data(), 1, n, width, reference);
        uint64_t keys[n];
        int order[n];
        for (int i = 0; i < n; ++i) {
          float score = 0;
          for (int j = 0; j < width; ++j) {
            const int off = markov_tile(n / 16, j / 128, i / 16) + j % 128 / 2 * 32 + i % 16 * 2 + j % 2;
            score += x[j] * k::bf16_value(packed[off]);
          }
          if (score != reference[i]) throw std::runtime_error("Markov W2 VNNI dot mismatch");
          const float logit = float((slots[s] * depth + step + i) % 7) / 8;
          reference[i] += logit;
          keys[i] = markov_key(score + logit, i);
          order[i] = i;
        }
        std::partial_sort(keys, keys + 2, keys + n, std::greater<>());
        std::stable_sort(order, order + n, [&](int a, int b) { return reference[a] > reference[b]; });
        for (int j = 0; j < 2; ++j)
          if (markov_token(uint32_t(keys[j])) != order[j]) throw std::runtime_error("Markov top two mismatch");
        tokens[row] = markov_token(uint32_t(keys[0]));
        prev[s] = order[0];
      }
    }
  };
  // PP2 gives the drafter a single TP4 fabric on socket one. TP8 can
  // split requests between two independent heads, each with 32 rows.
  const int shuffled[] = {0, 3, 6, 9, 12, 15, 2, 5, 8, 11, 14, 1, 4, 7, 10, 13};
  for (bool split : {false, true}) {
    for (int batch : {1, 4, 8, 16}) {
      for (int depth = 1; depth <= DSpark::max_depth; ++depth) {
        int begin = 0;
        while (begin < batch) {
          const int count = d::draft_span(split, shuffled + begin, batch - begin, 32 / depth);
          if (count < 1 || count > batch - begin) throw std::runtime_error("invalid DSpark draft span");
          std::vector<int> local[2];
          for (int i = begin; i < begin + count; ++i) {
            const int slot = shuffled[i], socket = d::draft_socket(split, slot);
            if (socket != int(split && slot % 2 == 0)) throw std::runtime_error("DSpark wrong TP4 group");
            local[socket].push_back(slot);
          }
          for (const auto &slots : local) {
            if (slots.size() * depth > 32) throw std::runtime_error("DSpark head overflow");
            if (!slots.empty()) replay(slots, depth);
          }
          begin += count;
        }
      }
    }
  }
  std::cout << "DSpark packed BF16 Markov TP8 and PP2xTP4 B=1,4,8,16 depths 1-5 max_abs_diff=0, top two exact\n";
}

static void check_markov_key() {
  using xenithium::arch::deepseek41::spark::markov_key;
  using xenithium::arch::deepseek41::spark::markov_token;
  const auto token0 = markov_key(-0.f, 0);
  if (markov_token(0) != 0 || markov_token(0xffffffffu) != 0 ||
      uint32_t(token0) != 0xfffffffeu || token0 <= markov_key(+0.f, 16160) ||
      markov_key(-2.f, 16159) <= markov_key(-2.f, 16160) ||
      markov_key(1.f, 0) >= markov_key(1.00001f, DSpark::vocab - 1))
    throw std::runtime_error("DSpark Markov FP32 ranking, cross-shard tie or mailbox sentinel");
}

// Host replay of the VNNI tile addressing. The small dyadic inputs fit
// exactly in FP16 and the FP32 reduction order does not affect the sum.
static void check_q8_tiles(int batch, int groups) {
  namespace spark = xenithium::arch::deepseek41::spark;
  namespace k = xenithium::kernels;
  namespace m = xenithium::model;
  constexpr int K = 4096, N = 32, stride = K / 32 * 34;
  std::vector<uint8_t> raw(groups * N * stride);
  for (int b = 0; b < groups * N * K / 32; ++b) {
    raw[34 * b + 1] = 0x34 + 4 * (b % 3);
    for (int j = 0; j < 32; ++j) raw[34 * b + j + 2] = uint8_t((31 * b + 11 * j) % 255 - 127);
  }
  std::vector<uint8_t> packed(raw.size());
  spark::Shard{{raw.data(), 8, groups * N, K}, 0, spark::Split::replicate, 4}.pack(packed.data(), true);
  spark::pack_q8_tiles(packed, groups * N, K);
  std::vector<float> x(batch * groups * K), out(batch * groups * N, NAN), decoded(K);
  for (size_t i = 0; i < x.size(); ++i) x[i] = float(int(i % 13) - 6) / 8;
  const int M = spark::Q8Tile::height(batch), bands = (batch + M - 1) / M;
  for (int index = 0; index < bands * groups * (N / 16); ++index) {
    const spark::Q8Tile t(index, bands, N, M);
    const auto *tile = packed.data() + (t.group * N + t.col) * stride;
    for (int r = t.row; r < std::min(t.row + M, batch); ++r) {
      const int row = r * groups + t.group;
      for (int n = 0; n < 16; ++n) {
        float sum = 0;
        for (int b = 0; b < K / 32; ++b) {
          const auto *p = tile + (b / 2) * k::i2_dpas_block_bytes(k::kI2PackQ8);
          const int scale = (b % 2 * 16 + n) * 2;
          const float d = k::i2_half_to_float(p[scale] | (p[scale + 1] << 8));
          float dot = 0;
          for (int j = 0; j < 32; ++j) {
            const int offset = 64 + ((b % 2 * 16 + j / 2) * 16 + n) * 2 + j % 2;
            dot += int8_t(p[offset]) * x[row * K + b * 32 + j];
          }
          sum += d * dot;
        }
        out[row * N + t.col + n] = sum;
      }
    }
  }
  for (int i = 0; i < groups * N; ++i) {
    m::gguf_dequant_row(m::GgmlType::q8_0, raw.data() + i * stride, decoded.data(), K);
    for (int r = 0; r < batch; ++r) {
      const float ref = std::inner_product(decoded.begin(), decoded.end(), x.data() + (r * groups + i / N) * K, 0.f);
      if (out[r * groups * N + i] != ref) throw std::runtime_error("DSpark grouped Q8 VNNI tile mismatch");
    }
  }
}

static void check_linear() {
  namespace spark = xenithium::arch::deepseek41::spark;
  namespace m = xenithium::model;
  namespace k = xenithium::kernels;
  constexpr int cols = 2304;
  uint8_t q8[cols / 32 * 34], mx[cols / 32 * 17];
  float qref[cols], mref[cols];
  for (int b = 0; b < cols / 32; ++b) {
    q8[34 * b] = 0;
    q8[34 * b + 1] = 0x34 + 4 * (b % 3);
    mx[17 * b] = 125 + b % 4;
    for (int j = 0; j < 32; ++j) q8[34 * b + j + 2] = uint8_t((31 * b + 11 * j) % 255 - 127);
    for (int j = 0; j < 16; ++j) mx[17 * b + j + 1] = uint8_t(79 * b + 13 * j);
  }
  m::gguf_dequant_row(m::GgmlType::q8_0, q8, qref, cols);
  m::gguf_dequant_row(m::GgmlType::mxfp4, mx, mref, cols);
  for (int batch : {1, 4, 5, 8, 11, 15, 16, 32}) {
    auto check_routes = [](int rows, int width, auto index) {
      std::vector<uint8_t> seen(rows * width);
      for (int i = 0; i < rows * width; ++i)
        if (seen.at(index(i, rows))++) throw std::runtime_error("DSpark expert tile wrote a route twice");
    };
    check_routes(batch * 3, 576, spark::expert_index<576, 16>);
    check_routes(batch, 5120, spark::expert_index<5120, 64>);
    for (int tp : {4, 8}) {
      check_q8_tiles(batch, 8 / tp);
      const int shard = cols / tp;
      std::vector<uint8_t> shared(shard / 32 * 34), routed(shard / 32 * 17);
      std::vector<float> x(batch * cols), qsum(batch), msum(batch);
      for (size_t i = 0; i < x.size(); ++i) x[i] = float(int(i % 13) - 6) / 8;
      for (int c = 0; c < tp; ++c) {
        spark::Shard{{q8, 8, 1, cols}, c, spark::Split::columns, tp}.pack(shared.data(), true);
        spark::Shard{{mx, 39, 1, cols}, c, spark::Split::columns, tp}.pack(routed.data());
        spark::pack_q8_tiles(shared, 1, shard);
        for (int b = 0; b < shard / 32; ++b) {
          const float d = k::i2_half_to_float(shared[b * 34] | shared[b * 34 + 1] << 8);
          float values[32];
          k::DecMxfp4::block(routed.data() + 17 * b, values);
          for (int r = 0; r < batch; ++r) {
            for (int j = 0; j < 32; ++j) {
              const float v = x[r * cols + c * shard + 32 * b + j];
              qsum[r] += d * int8_t(shared[b * 34 + 2 + j]) * v;
              msum[r] += values[j] * v;
            }
          }
        }
      }
      for (int r = 0; r < batch; ++r) {
        if (qsum[r] != std::inner_product(qref, qref + cols, x.data() + r * cols, 0.f) ||
            msum[r] != std::inner_product(mref, mref + cols, x.data() + r * cols, 0.f))
          throw std::runtime_error("DSpark native expert down shard mismatch");
      }
    }
  }
  std::cout << "DSpark host Q8_0 VNNI, Q8_0/MXFP4 down, TP4/TP8 rows=1,4,8,15,16,32 vs GGUF max_abs_diff=0\n";
}

// Every tap contributes to every output. Taking a single contiguous slice
// of the input would pair two of the taps with the wrong feature channels.
template <int cards>
static void check_features() {
  using namespace xenithium::arch::deepseek41::spark;
  namespace m = xenithium::model;
  constexpr int slice = H / cards, inter = 2304 / cards;
  constexpr int width = DSpark::taps * H, local = DSpark::taps * slice;
  std::vector<uint8_t> raw(width / 32 * 34), packed(raw.size() / cards);
  DSpark::Row x(width), w(width), x_c(local);
  for (int b = 0; b < width / 32; ++b) {
    raw[b * 34 + 1] = 0x38;
    for (int i = 0; i < 32; ++i) {
      raw[b * 34 + 2 + i] = uint8_t((b * 7 + i) % 19 - 9);
      x[32 * b + i] = float((b * 3 + i) % 11 - 5);
    }
  }
  m::gguf_dequant_row(m::GgmlType::q8_0, raw.data(), w.data(), width);
  const float ref = std::inner_product(w.begin(), w.end(), x.begin(), 0.f);
  float sum = 0;
  for (int c = 0; c < cards; ++c) {
    Shard{{raw.data(), 8, 1, width}, c, Split::taps, cards}.pack(packed.data());
    for (int tap = 0; tap < DSpark::taps; ++tap)
      std::copy_n(x.data() + tap * H + c * slice, slice, x_c.data() + tap * slice);
    float y;
    xenithium::kernels::i2_q8_gemv_ref(1, x_c.data(), local, packed.data(), 0, 1, local, &y, 1, 0);
    sum += y;
  }
  if (sum != ref) throw std::runtime_error("sharded three-tap Q8 projection");

  // The TP split repeats inside every expert, including the last row.
  constexpr int count = 3;
  raw.resize(count * cards * inter * 17);
  for (size_t i = 0; i < raw.size(); ++i) raw[i] = uint8_t(i * 37 + i / 257);
  packed.resize(raw.size() / cards);
  for (int c = 0; c < cards; ++c) {
    Shard{{raw.data(), 39, count * cards * inter, 32}, c, Split::experts, cards}.pack(packed.data());
    for (int e = 0; e < count; ++e)
      if (std::memcmp(raw.data() + (e * cards + c) * inter * 17, packed.data() + e * inter * 17, inter * 17))
        throw std::runtime_error("MXFP4 gate/up expert split");
  }
  std::cout << "DSpark TP" << cards << " three-tap Q8 projection max_abs_diff=0, MXFP4 expert slices exact\n";
}

// Model the XOR merges with the same FP32 key and BF16 payload as
// the device. The synthetic target returns zero logits to isolate the chain.
template <int cards>
static std::vector<int32_t> sharded_chain(const std::string &path, int anchor, int depth) {
  using namespace xenithium::arch::deepseek41::spark;
  namespace m = xenithium::model;
  File file(path);
  constexpr int local_vocab = DSpark::vocab / cards;
  std::vector<uint8_t> w1[cards], w2[cards];
  for (int c = 0; c < cards; ++c) {
    auto pack = [&](const char *name, std::vector<uint8_t> &dst) {
      const Shard shard{file.tensors.at(name), c, Split::rows, cards};
      dst.resize(shard.bytes());
      shard.pack(dst.data());
    };
    pack("markov_w1.weight", w1[c]);
    pack("markov_w2.weight", w2[c]);
  }
  std::vector<int32_t> result;
  for (int r = 0; r < depth; ++r) {
    float latent[256], weight[256];
    m::gguf_dequant_row(m::GgmlType::bf16, w1[anchor / local_vocab].data() + anchor % local_vocab * 512, latent, 256);
    uint64_t best[cards]{};
    for (int c = 0; c < cards; ++c)
      for (int i = 0; i < local_vocab; ++i) {
        m::gguf_dequant_row(m::GgmlType::bf16, w2[c].data() + i * 512, weight, 256);
        const float dot = std::inner_product(weight, weight + 256, latent, 0.f);
        best[c] = std::max(best[c], markov_key(dot, c * local_vocab + i));
      }
    for (int hop = 1; hop < cards; hop *= 2)
      for (int c = 0; c < cards; ++c) best[c] = std::max(best[c], best[c ^ hop]);
    anchor = static_cast<int>(0xfffffffeu - uint32_t(best[0]));
    result.push_back(anchor);
  }
  return result;
}

int main(int argc, char **argv) try {
  check_attention();
  check_markov_key();
  check_markov_batch();
  check_linear();
  check_features<4>();
  check_features<8>();
  const std::string header = argc > 1 ? argv[1] : "tests/data/deepseek41/dspark-1017.header";
  std::ifstream input(header, std::ios::binary);
  std::unique_ptr<FILE, decltype(&std::fclose)> tmp(std::tmpfile(), std::fclose);
  if (!input || !tmp) throw std::runtime_error("cannot open DSpark fixture");
  std::vector<char> data((std::istreambuf_iterator<char>(input)), {});
  const int fd = fileno(tmp.get());
  const std::string path = "/proc/self/fd/" + std::to_string(fd);
  auto put = [&](off_t offset, const auto &v) {
    if (pwrite(fd, &v, sizeof v, data.size() + offset) != sizeof v) throw std::runtime_error("short write");
  };
  if (pwrite(fd, data.data(), data.size(), 0) != ssize_t(data.size())) throw std::runtime_error("short header");
  bool rejected = false;
  try {
    DSpark truncated(path);
  } catch (const std::runtime_error &) {
    rejected = true;
  }
  if (!rejected) throw std::runtime_error("accepted missing tensor data");
  if (ftruncate(fd, data.size() + 7971648512LL)) throw std::runtime_error("cannot size sparse fixture");

  // A signal in column 16 goes through expert 0's high nibbles and down
  // projection to column 0. Its only way to the normalized head is this path.
  put(7394225920LL + 16 * 4, 1.f);  // layer 0 ffn_norm
  put(7971628032LL, 1.f);           // output_norm
  for (off_t off : {0LL, 1604321280LL}) put(off, uint16_t{0x207f});
  put(802160640, uint16_t{0x027f});
  // Layer 39's first channel -> fc -> injected KV -> group 0 -> output 1.
  // All queries, mask keys and sinks are zero. A nonzero second output thus
  // requires both the Q8_0 target feature projection and the attention path.
  auto q8_one = [&](off_t off) {
    put(off, uint16_t{0x3c00});
    put(off + 2, int8_t{1});
  };
  q8_one(7398199296LL + 2 * DSpark::width / 32 * 34);
  put(7398178816LL, 1.f);
  q8_one(7219453184LL);
  put(7219446016LL, 1.f);
  q8_one(7222238464LL);
  q8_one(7257890048LL + 8192 / 32 * 34);
  put(7971628032LL + 4, 1.f);
  // The first two proposals keep the original 7 -> 11 -> 13 fixture.
  // Then the winning latent crosses all three hops and a shard boundary.
  constexpr int V = DSpark::vocab / 8;
  const std::vector<int32_t> expected{11, 13, 8 * V - 1, 4 * V, V};
  int prev = 7;
  for (int r = 0; r < DSpark::max_depth; ++r) {
    put(7839245312LL + prev * 512 + 2 * r, uint16_t{0x3f80});
    put(7905436672LL + expected[r] * 512 + 2 * r, uint16_t{0x3f80});
    prev = expected[r];
  }
  put(7795047680LL + DSpark::width * 4, 1.f);  // confidence uses W1[prev][0]
  DSpark ds(path);
  DSpark::Row features(DSpark::feature_rows * DSpark::taps * DSpark::width);
  features[2 * DSpark::width] = 1.f;
  ds.commit(2, features.data());
  DSpark::Row emb(DSpark::width);
  emb[16] = 1;
  const auto result = ds.draft(7, DSpark::max_depth, emb, emb, [](const DSpark::Block &h) {
    if (h.size() != DSpark::max_depth || !(h[0][0] > 0 && h[1][0] > 0)) throw std::runtime_error("MXFP4 expert contribution missing");
    if (!(h[0][1] > 0 && h[1][1] > 0)) throw std::runtime_error("Q8_0 target feature contribution missing");
    return DSpark::Row(h.size() * DSpark::vocab);
  });
  if (result.ids != expected || std::abs(result.confidence.at(0) - 0.7310586f) > 1e-6f ||
      result.confidence.at(1) != 0.5f) throw std::runtime_error("Markov chain or confidence mismatch");
  if (sharded_chain<4>(path, 7, DSpark::max_depth) != result.ids) throw std::runtime_error("TP4 vs host Markov mismatch");
  if (sharded_chain<8>(path, 7, DSpark::max_depth) != result.ids) throw std::runtime_error("TP8 vs host Markov mismatch");
  std::cout << "DSpark TP4 and TP8 match host on all five Markov picks\n";
  std::cout << "DSpark 1017: 78 tensors, Q8_0 injection, MXFP4 expert, anchor 7 -> 11 -> 13, confidence and truncation passed\n";
  return 0;
} catch (const std::exception &e) {
  std::cerr << e.what() << '\n';
  return 1;
}
