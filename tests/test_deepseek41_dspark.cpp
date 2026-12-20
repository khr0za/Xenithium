// The 1017 GGUF v3 header, with tokenizer lists, chat template and attribution
// metadata removed. All 78 tensor descriptors are original. No model weights.
// A sparse file exercises the actual loader, three layers and Markov recurrence.
#include "xenithium/arch/deepseek41/dspark.hpp"
#include "xenithium/model/gguf.hpp"
#include "../src/arch/deepseek41/dspark_gpu_linear.hpp"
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

static void check_markov_key() {
  using xenithium::arch::deepseek41::spark::markov_key;
  const auto token0 = markov_key(-0.f, 0);
  if (uint32_t(token0) != 0xfffffffeu || token0 <= markov_key(+0.f, 16160) ||
      markov_key(-2.f, 16159) <= markov_key(-2.f, 16160) ||
      markov_key(1.f, 0) >= markov_key(1.00001f, DSpark::vocab - 1))
    throw std::runtime_error("DSpark Markov FP32 ranking, cross-shard tie or mailbox sentinel");
}

// Exact dyadic inputs keep the result independent of the reduction order.
// Each shard's tail must survive the 256-column tile boundary.
template <int cards>
static void check_linear() {
  namespace spark = xenithium::arch::deepseek41::spark;
  namespace m = xenithium::model;
  constexpr int cols = 2304, shard = cols / cards;
  uint8_t q8[cols / 32 * 34], mx[cols / 32 * 17], packed[sizeof q8];
  float x[cols], decoded[cols];
  for (int i = 0; i < cols; ++i) x[i] = float(i % 13 - 6) / 8;
  for (int b = 0; b < cols / 32; ++b) {
    q8[34 * b] = 0;
    q8[34 * b + 1] = 0x34 + 4 * (b % 3);
    mx[17 * b] = 125 + b % 4;
    for (int j = 0; j < 32; ++j) q8[34 * b + j + 2] = uint8_t((31 * b + 11 * j) % 255 - 127);
    for (int j = 0; j < 16; ++j) mx[17 * b + j + 1] = uint8_t(79 * b + 13 * j);
  }
  auto dot = [&](m::GgmlType type, const uint8_t *data) {
    m::gguf_dequant_row(type, data, decoded, cols);
    return std::inner_product(decoded, decoded + cols, x, 0.f);
  };
  const float qref = dot(m::GgmlType::q8_0, q8), mref = dot(m::GgmlType::mxfp4, mx);
  const spark::Tensor qw{q8, 8, 1, cols}, mw{mx, 39, 1, cols};
  spark::Shard{qw, 0, spark::Split::replicate, cards}.pack(packed);
  float dense;
  xenithium::kernels::i2_q8_gemv_ref(1, x, cols, packed, 0, 1, cols, &dense, 1, 0);
  float qsum = 0, msum = 0;
  for (int c = 0; c < cards; ++c) {
    uint8_t local[shard / 32 * 17];
    spark::Shard{qw, c, spark::Split::columns, cards}.pack(packed);
    spark::Shard{mw, c, spark::Split::columns, cards}.pack(local);
    for (int i = 0; i < 16; ++i) {
      qsum += spark::down_lane<true>(packed, x + c * shard, i, shard / 32);
      msum += spark::down_lane<false>(local, x + c * shard, i, shard / 32);
    }
  }
  if (dense != qref || qsum != qref || msum != mref) throw std::runtime_error("sharded down or packed Q8 mismatch");
  std::cout << "DSpark Q8_0 and MXFP4 down, " << cards << " x " << shard << " columns vs GGUF, max_abs_diff=0\n";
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
  check_markov_key();
  check_linear<4>();
  check_linear<8>();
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
