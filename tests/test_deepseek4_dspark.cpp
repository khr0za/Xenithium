// dspark-DeepSeek-V4-Flash-0731-Q8_0.gguf v3 header with all 81 tensor descriptors.
// Only the chat template and tokenizer arrays were removed. Pass the full header as argv[1] to test that too.
// The sparse payload below contains synthetic weights only.
#include "../src/arch/deepseek4/dspark.hpp"
#include "xenithium/model/gguf.hpp"
#include "../src/arch/deepseek4/dspark_gpu_linear.hpp"
#include "../src/arch/deepseek4/dspark_gpu_markov.hpp"
#include "../src/arch/deepseek4/dspark_weights.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <unistd.h>

using xenithium::arch::deepseek4::DSpark;

static void check_markov_key() {
  using xenithium::arch::deepseek4::spark::markov_key;
  const auto token0 = markov_key(-0.f, 0);
  if (uint32_t(token0) != 0xfffffffeu || token0 <= markov_key(+0.f, 16160) ||
      markov_key(-2.f, 16159) <= markov_key(-2.f, 16160) ||
      markov_key(1.f, 0) >= markov_key(1.00001f, DSpark::vocab - 1))
    throw std::runtime_error("DSpark Markov FP32 ranking, cross-shard tie or mailbox sentinel");
}

// Exact dyadic inputs keep the result independent of the reduction order.
static void check_linear() {
  namespace spark = xenithium::arch::deepseek4::spark;
  namespace m = xenithium::model;
  constexpr int cols = 2048, shard = cols / 8;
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
  spark::Shard{qw, 0, spark::Split::replicate}.pack(packed);
  float dense;
  xenithium::kernels::i2_q8_gemv_ref(1, x, cols, packed, 0, 1, cols, &dense, 1, 0);
  float qsum = 0, msum = 0;
  for (int c = 0; c < 8; ++c) {
    uint8_t local[shard / 32 * 17];
    spark::Shard{qw, c, spark::Split::columns}.pack(packed);
    spark::Shard{mw, c, spark::Split::columns}.pack(local);
    float part;
    xenithium::kernels::i2_q8_gemv_ref(1, x + c * shard, shard, packed, 0, 1, shard, &part, 1, 0);
    qsum += part;
    for (int i = 0; i < 16; ++i) msum += spark::down_lane(local, x + c * shard, i);
  }
  if (dense != qref || qsum != qref || msum != mref) throw std::runtime_error("TP8 down or packed Q8 mismatch");
  std::cout << "DSpark Q8_0 and MXFP4 down, 8 x 256 columns vs GGUF, max_abs_diff=0\n";
}

// Every tap contributes to every output. Taking a single contiguous eighth
// of the input would pair two of the taps with the wrong feature channels.
static void check_features() {
  using namespace xenithium::arch::deepseek4::spark;
  namespace m = xenithium::model;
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
    Shard{{raw.data(), 8, 1, width}, c, Split::taps}.pack(packed.data());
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
    Shard{{raw.data(), 39, count * cards * inter, 32}, c, Split::experts}.pack(packed.data());
    for (int e = 0; e < count; ++e)
      if (std::memcmp(raw.data() + (e * cards + c) * inter * 17, packed.data() + e * inter * 17, inter * 17))
        throw std::runtime_error("MXFP4 gate/up expert split");
  }
  std::cout << "DSpark TP8 three-tap Q8 projection max_abs_diff=0, MXFP4 expert slices exact\n";
}

// Model the three XOR merges with the same FP32 key and BF16 payload as
// the device. The synthetic target returns zero logits to isolate the chain.
static std::vector<int32_t> sharded_chain(const std::string &path, int anchor, int depth) {
  using namespace xenithium::arch::deepseek4::spark;
  namespace m = xenithium::model;
  File file(path);
  std::vector<uint8_t> w1[cards], w2[cards];
  for (int c = 0; c < cards; ++c) {
    auto pack = [&](const char *name, std::vector<uint8_t> &dst) {
      const Shard shard{file.tensors.at(name), c, Split::rows};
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
    for (int hop : {1, 2, 4})
      for (int c = 0; c < cards; ++c) best[c] = std::max(best[c], best[c ^ hop]);
    anchor = static_cast<int>(0xfffffffeu - uint32_t(best[0]));
    result.push_back(anchor);
  }
  return result;
}

int main(int argc, char **argv) try {
  check_markov_key();
  check_linear();
  check_features();
  const std::string header = argc > 1 ? argv[1] : "tests/data/deepseek4/dspark-0731.header";
  std::ifstream input(header, std::ios::binary);
  std::unique_ptr<FILE, decltype(&std::fclose)> tmp(std::tmpfile(), std::fclose);
  if (!input || !tmp) throw std::runtime_error("cannot open DSpark fixture");
  std::vector<char> data((std::istreambuf_iterator<char>(input)), {});
  const int fd = fileno(tmp.get());
  const std::string path = "/proc/self/fd/" + std::to_string(fd);
  if (pwrite(fd, data.data(), data.size(), 0) != ssize_t(data.size())) throw std::runtime_error("short header");
  bool rejected = false;
  try {
    DSpark truncated(path);
  } catch (const std::runtime_error &) {
    rejected = true;
  }
  if (!rejected) throw std::runtime_error("accepted missing tensor data");
  constexpr off_t payload = 10896057440LL - 5253152;  // original file minus aligned header
  if (ftruncate(fd, data.size() + payload)) throw std::runtime_error("cannot size sparse fixture");
  const auto gguf = xenithium::model::GgufModel::open(path);
  if (gguf.tensors().size() != 81 || gguf.shards().front().data_offset != data.size())
    throw std::runtime_error("wrong 0731 tensor table");
  auto put = [&](const char *name, size_t offset, const auto &v) {
    const auto &t = gguf.at(name);
    if (offset + sizeof v > t.bytes || pwrite(fd, &v, sizeof v, t.offset + offset) != sizeof v)
      throw std::runtime_error("cannot write synthetic " + t.name);
  };

  // One feature from layer 43 enters key 0. Zero queries give equal weight
  // to both committed positions, all temporary positions and one sink.
  auto q8_one = [&](const char *name, int block) {
    put(name, 34 * block, uint16_t{0x3c00});
    put(name, 34 * block + 2, int8_t{1});
  };
  q8_one("fc.weight", 2 * DSpark::width / 32);
  put("enc.output_norm.weight", 0, 1.f);
  q8_one("blk.0.attn_kv.weight", 0);
  put("blk.0.attn_kv_a_norm.weight", 0, 1.f);
  q8_one("blk.0.attn_output_a.weight", 0);
  q8_one("blk.0.attn_output_b.weight", 8192 / 32);

  // Six biased experts win with an unbiased sum below 2^-14. Only the
  // sixth has weights. Each rank contributes 1/8 of its clamped SwiGLU.
  put("blk.0.ffn_norm.weight", 16 * 4, 1.f);
  for (int e = 0; e < 6; ++e) {
    put("blk.0.exp_probs_b.bias", 4 * e, 2.f);
    put("blk.0.ffn_gate_inp.weight", 2 * (4096 * e + 16), uint16_t{0xbfc0});  // -1.5
  }
  for (int c = 0; c < 8; ++c) {
    const int neuron = c * 256;
    for (auto *name : {"blk.0.ffn_gate_exps.weight", "blk.0.ffn_up_exps.weight"})
      put(name, (5 * 2048 + neuron) * (4096 / 32 * 17), uint16_t{0x207f});  // column 16
    put("blk.0.ffn_down_exps.weight", (5 * 4096 * 2048 + neuron) / 32 * 17, uint16_t{0x027c});
  }
  for (int j : {0, 1, 16}) put("output_norm.weight", j * 4, 1.f);
  // A quarter from each stream distinguishes output_hc from the FFN pre-mix.
  for (int s = 0; s < 4; ++s) put("output_hc_base.weight", s * 4, -std::log(3.f));

  constexpr int V = xenithium::arch::deepseek4::spark::local_vocab;
  const std::vector<int32_t> expected{11, 13, 8 * V - 1, 4 * V, V};
  int prev = 7;
  for (int r = 0; r < DSpark::max_depth; ++r) {
    put("markov_w1.weight", prev * 512 + 2 * r, uint16_t{0x3f80});
    put("markov_w2.weight", expected[r] * 512 + 2 * r, uint16_t{0x3f80});
    prev = expected[r];
  }
  put("conf_proj.weight", 16 * 2, uint16_t{0x3f80});
  put("conf_proj.weight", DSpark::width * 2, uint16_t{0x3f80});
  DSpark ds(path);
  DSpark::Row features(DSpark::feature_rows * DSpark::taps * DSpark::width);
  features[2 * DSpark::width] = 1.f;
  ds.commit(2, features.data());
  DSpark::Row emb(DSpark::width);
  emb[16] = 1;
  const auto result = ds.draft(7, DSpark::max_depth, emb, emb, [](const DSpark::Block &h) {
    // All four residual streams remain identical. Each zero mHC mixer
    // retains (1 - eps) of the residual and adds its block with unit gain.
    constexpr double eps = 1e-6, keep = 1 - eps, pre = 4 * (0.5 + eps);
    const double attn = std::sqrt(512.) / (2 + DSpark::max_depth + 1);
    const double x = pre * keep / std::sqrt(pre * pre * (keep * keep + attn * attn) / 4096 + eps);
    const double p = std::sqrt(std::log1p(std::exp(-1.5 * x)));
    const double moe = 1.5 * p / 0x1p-14 * 100 / (1 + std::exp(-10.));
    const double residual = keep * keep, value = attn * keep;
    const double head = 4 * (0.25 + eps) * std::pow(keep, 4);
    const double norm = std::sqrt((moe * moe + value * value + residual * residual) / 4096 + eps / (head * head));
    if (h.size() != DSpark::max_depth) throw std::runtime_error("wrong number of draft rows");
    for (const auto &row : h) {
      if (!(std::abs(row.at(0) - moe / norm) < 0.001 && std::abs(row.at(1) - value / norm) < 0.001 &&
            std::abs(row.at(16) - residual / norm) < 0.001))
        throw std::runtime_error("0731 Q8 attention, MXFP4 top-six router or residual mismatch");
    }
    return DSpark::Row(h.size() * DSpark::vocab);
  });
  // Channel 16 before output_norm is approximately one. W1 adds one only in the first row.
  if (result.ids != expected || !(std::abs(result.confidence.at(0) - 0.8807971f) < 1e-5f &&
                                  std::abs(result.confidence.at(1) - 0.7310586f) < 1e-5f))
    throw std::runtime_error("Markov chain or confidence mismatch");
  if (sharded_chain(path, 7, DSpark::max_depth) != result.ids) throw std::runtime_error("TP8 vs host Markov mismatch");
  std::cout << "DSpark 0731: 81 tensors, Q8_0 injection, MXFP4 top-six clamp, TP8 Markov, confidence and truncation passed\n";
  return 0;
} catch (const std::exception &e) {
  std::cerr << e.what() << '\n';
  return 1;
}
