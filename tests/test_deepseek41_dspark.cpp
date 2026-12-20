// The 1017 GGUF v3 header, with tokenizer lists, chat template and attribution
// metadata removed. All 78 tensor descriptors are original. No model weights.
// A sparse file exercises the actual loader, three layers and Markov recurrence.
#include "xenithium/arch/deepseek41/dspark.hpp"

#include <cmath>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <unistd.h>

using xenithium::arch::deepseek41::DSpark;

int main(int argc, char **argv) try {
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
  // W1[7] = e0, W1[11] = e1, W2[11] = e0, W2[13] = e1.
  put(7839245312LL + 7 * 512, uint16_t{0x3f80});
  put(7839245312LL + 11 * 512 + 2, uint16_t{0x3f80});
  put(7905436672LL + 11 * 512, uint16_t{0x3f80});
  put(7905436672LL + 13 * 512 + 2, uint16_t{0x3f80});
  put(7795047680LL + DSpark::width * 4, 1.f);  // confidence uses W1[prev][0]
  DSpark ds(path);
  DSpark::Row features(DSpark::feature_rows * DSpark::taps * DSpark::width);
  features[2 * DSpark::width] = 1.f;
  ds.commit(2, features.data());
  DSpark::Row emb(DSpark::width);
  emb[16] = 1;
  const auto result = ds.draft(7, 2, emb, emb, [](const DSpark::Block &h) {
    if (h.size() != 2 || !(h[0][0] > 0 && h[1][0] > 0)) throw std::runtime_error("MXFP4 expert contribution missing");
    if (!(h[0][1] > 0 && h[1][1] > 0)) throw std::runtime_error("Q8_0 target feature contribution missing");
    return DSpark::Row(h.size() * DSpark::vocab);
  });
  if (result.ids != std::vector<int32_t>{11, 13} || std::abs(result.confidence.at(0) - 0.7310586f) > 1e-6f ||
      result.confidence.at(1) != 0.5f) throw std::runtime_error("Markov chain or confidence mismatch");
  std::cout << "DSpark 1017: 78 tensors, Q8_0 injection, MXFP4 expert, anchor 7 -> 11 -> 13, confidence and truncation passed\n";
  return 0;
} catch (const std::exception &e) {
  std::cerr << e.what() << '\n';
  return 1;
}
