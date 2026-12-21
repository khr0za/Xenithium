// Xenithium · GGUF reader and dense decoders (src/model/gguf*.cpp).
// 1. Decoders: one real block of each dense type of the GLM-5.3-Flash GGUF (row 7, block 1 of the named tensor; q8_0: 8
//    blocks), with the FNV-1a 64 hash of gguf-py's fp32 values (llama.cpp gguf-py, gguf/quants.py dequantize). Bit-equal.
// 2. Parser: a synthetic two-shard split set (metadata of each kind, f32 and f16 tensors, alignment) read back.
// 3. The real GLM file set ($XEN_GLM_GGUF, the UD-IQ2_XXS build) when set: tensor count and one expert tensor's place.
#include <unistd.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

#include "xenithium/model/gguf.hpp"

using namespace xenithium::model;

static int failures = 0;
#define CHECK(c)                                                       \
  do {                                                                 \
    if (!(c)) {                                                        \
      std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); \
      ++failures;                                                      \
    }                                                                  \
  } while (0)

namespace {

struct Golden {
  GgmlType type;
  const char *tensor;
  unsigned long long fnv;
  float v0, v1;
  const char *hex;
};

const Golden kGolden[] = {
    {GgmlType::q4_k, "token_embd.weight", 0xe15533447e1425aeull, 0.00525093079, -0.0010433197,
     "b801780bfcf2baebeea8b8a8f93f37ad8a7664612b2925185833fc0489809b464fe747a773737925a54a9827b9478ca90715da2af94edc90e8595ad7bfb6b489837b4cd718faaa63dbd56a398e657675293e5a76452c7cba7a290aa7496a3ff9ab3b44024a44a0596d56596e345e2bba688f5829ac65f2581b45876d4a69a90e9f0e50725b65365e67d9996c4a42425d"},
    {GgmlType::q5_k, "blk.0.attn_k.weight", 0x042d16a0c4575473ull, -0.0315102339, -0.0104441643,
     "a7031212bff6ebacb4fff4f5099143aff666e8ae0b5ad968ea7aa0bc1a4ce553a04052ce170aa406eaccc05aa3202180227871140112f7dd531f8b875a8706259da34c8bcc59cd6a8714a740f21d6f60c395db6f263c9d35d39efd2dce42600ead6bf01a8a5ed7b064b0a6eee46e055d569bf8b98d70ff2c10ba5d1a53024e11419e1d8586a939aa90a9ecd07a1d2bca6e7a59649f70c343beb2102ddeb730f209ad95f59aa6aafa1119190aae8f6b5b"},
    {GgmlType::q6_k, "blk.0.ffn_down.weight", 0x1d1f85cc3d8a097bull, 0.027089119, 0.0216712952,
     "cc201791d6cf82003ecd1eeaf14f8b01c80e58700249cac75a7ab05bd5eb5f0f420741758fba962f1ec2c64aba7185f501e1142f9cec064656016c3f9a2f4a28109be3147ae0ac66f0d4fac1304a85229b1b4c314d5320016f010eb0850e92a50aefcea9b709c991402896312d4a3010c75e2c76fc49408932df2ad01904a67d28a541aa5699a8a027ede99496984ee92e5295b8b688616bb266abdc516c1981f705658a84215aba76a9599694b46ea159aaa29fa9efa8a9ab811a526b279aa64c5248379335ca519db6bcc1ceb280b22b81"},
    {GgmlType::q8_0, "blk.0.hc_attn_fn.weight", 0xb7cc80b49ef92552ull, -0.0141835213, 0.0300217867,
     "bf0bc47f42042ed333e06aea13ac2f0fd2432159f551a707413a46f0d11becabe0bc380ccb1d39e4eef652ede22e51a8601824ee2246dd06def736074405fef1e381fe8ada0c05c82a46f1fbfa0a3f2a17c0eb1cf216f012e8c312b028a3e1eb47c4e7627f02040ed7e752c2b3b710f9eacd002af2e8edfb280c2325fa17b4c97f20c6f119ef18e0ea0c22271ab9250bddc9a1d830d0e47f3ad847e70f5ecb4a26f50df14bedd605fdd3950ac799d13b22ed197f113d3b299ee2d6d5e15bfc829be5e5de43fd5cbc0c09163a710cfff97681d6d6279041d90b3341042919f72bb837ecf8df4e2101dc38d9ce2b10710c27ec0103f221287d1e503100c0b140f0fa041b1707177f17f7a40cedc51d4ef9"},
    {GgmlType::q3_k, "blk.45.ffn_down_exps.weight", 0x59131b695b42a1c3ull, 0.00979375839, -0.0293812752,
     "63b2c02a4702b2b98cd633ac52576d25fccb4ee3b1eb0cd36df8f9d7bd17007365f562f428fad6288ac0c21ef3998dd0027339d2cca301d9bd0f3c8014f5fc270df098bad3a871c6db9cb62badcc95a8483e4b0c31f2fa49e758a89500fcdc10cdddaf6ba5dd5507cc02ce033990"},
    {GgmlType::q2_k, "blk.45.ffn_gate_exps.weight", 0x760a5a5573adfb75ull, -0.0369758606, -0.013469696,
     "9c79bece9fbffcad589ddd5d5bbb24ab98a9959bdad5149b55eac1e752a6fca518aa5aead1549a549088e964669bcf5fcd1e1a1803f9fb9b5adc1f199fdb8d998556d651d3531275a4a1fae8256d90e60318351c"},
};

std::vector<uint8_t> unhex(const char *s) {
  std::vector<uint8_t> out;
  for (; s[0] && s[1]; s += 2) out.push_back(static_cast<uint8_t>(std::stoi(std::string(s, 2), nullptr, 16)));
  return out;
}

uint64_t fnv(const void *p, size_t n) {
  uint64_t h = 1469598103934665603ull;
  for (size_t i = 0; i < n; ++i) h = (h ^ static_cast<const uint8_t *>(p)[i]) * 1099511628211ull;
  return h;
}

void test_decoders() {
  for (const Golden &g : kGolden) {
    const std::vector<uint8_t> blk = unhex(g.hex);
    CHECK(blk.size() == ggml_row_bytes(g.type, 256));
    float y[256];
    gguf_dequant_row(g.type, blk.data(), y, 256);
    const bool ok = fnv(y, sizeof y) == g.fnv && y[0] == g.v0 && y[1] == g.v1;
    if (!ok) std::fprintf(stderr, "decoder %s (%s): y0 %.9g y1 %.9g\n", ggml_type_name(g.type), g.tensor, y[0], y[1]);
    CHECK(ok);
  }
}

// A minimal GGUF writer for the parser test.
struct W {
  std::vector<uint8_t> b;
  template <class T> void put(T v) {
    const auto *p = reinterpret_cast<const uint8_t *>(&v);
    b.insert(b.end(), p, p + sizeof v);
  }
  void str(const std::string &s) {
    put<uint64_t>(s.size());
    b.insert(b.end(), s.begin(), s.end());
  }
};

void write_shard(const std::string &path, int no, const std::vector<std::pair<std::string, std::vector<float>>> &f32s, bool f16) {
  W w;
  w.put<uint32_t>(0x46554747u);
  w.put<uint32_t>(3);
  w.put<uint64_t>(f32s.size());
  w.put<uint64_t>(no == 0 ? 6 : 1);
  w.str("split.no"), w.put<uint32_t>(2), w.put<uint16_t>(static_cast<uint16_t>(no));
  if (no == 0) {
    w.str("general.architecture"), w.put<uint32_t>(8), w.str("toy");
    w.str("toy.eps"), w.put<uint32_t>(6), w.put<float>(1e-5f);
    w.str("toy.flag"), w.put<uint32_t>(7), w.put<uint8_t>(1);
    w.str("toy.ids"), w.put<uint32_t>(9), w.put<uint32_t>(5), w.put<uint64_t>(3), w.put<int32_t>(-1), w.put<int32_t>(0), w.put<int32_t>(7);
    w.str("toy.words"), w.put<uint32_t>(9), w.put<uint32_t>(8), w.put<uint64_t>(2), w.str("a b"), w.str("\xc4\xa0x");
  }
  uint64_t off = 0;
  for (const auto &[name, v] : f32s) {
    w.str(name);
    w.put<uint32_t>(2), w.put<uint64_t>(4), w.put<uint64_t>(v.size() / 4);
    w.put<uint32_t>(f16 ? 1 : 0), w.put<uint64_t>(off);
    off += (v.size() * (f16 ? 2 : 4) + 31) / 32 * 32;
  }
  while (w.b.size() % 32) w.b.push_back(0);
  for (const auto &[name, v] : f32s) {
    for (const float x : v) {
      if (f16) {
        // exact halves only: x = k / 4 with small k
        uint16_t h = 0;
        if (x != 0) {
          int e = 0;
          const float m = std::frexp(x, &e);  // x = m * 2^e, 0.5 <= |m| < 1
          h = static_cast<uint16_t>((x < 0 ? 0x8000 : 0) | ((e - 1 + 15) << 10) | static_cast<int>((std::fabs(m) * 2 - 1) * 1024));
        }
        w.put<uint16_t>(h);
      } else {
        w.put<float>(x);
      }
    }
    while (w.b.size() % 32) w.b.push_back(0);
  }
  FILE *f = std::fopen(path.c_str(), "wb");
  std::fwrite(w.b.data(), 1, w.b.size(), f);
  std::fclose(f);
}

void test_parser() {
  const std::string dir = std::filesystem::temp_directory_path() / ("xen-gguf-test-" + std::to_string(::getpid()));
  std::filesystem::create_directories(dir);
  std::vector<float> a(12), b(8);
  for (size_t i = 0; i < a.size(); ++i) a[i] = 0.5f * static_cast<float>(i) - 2.0f;
  for (size_t i = 0; i < b.size(); ++i) b[i] = 0.25f * static_cast<float>(i + 1);
  write_shard(dir + "/toy-00001-of-00002.gguf", 0, {{"a.weight", a}}, false);
  write_shard(dir + "/toy-00002-of-00002.gguf", 1, {{"b.weight", b}}, true);
  const GgufModel g = GgufModel::open(dir + "/toy-00002-of-00002.gguf");  // any shard opens the set
  CHECK(g.shards().size() == 2 && g.tensors().size() == 2);
  CHECK(g.get_str("general.architecture") == "toy");
  CHECK(static_cast<float>(g.get_num("toy.eps")) == 1e-5f);
  CHECK(g.get_int("toy.flag") == 1);
  CHECK((g.get_ints("toy.ids") == std::vector<int64_t>{-1, 0, 7}));
  CHECK(g.get_strs("toy.words").size() == 2 && g.get_strs("toy.words")[1] == "\xc4\xa0x");
  CHECK(g.get_int("toy.missing", 42) == 42);
  const GgufTensor &ta = g.at("a.weight"), &tb = g.at("b.weight");
  CHECK(ta.shard == 0 && tb.shard == 1 && ta.rows() == 3 && tb.rows() == 2 && tb.type == GgmlType::f16 && tb.bytes == 16);
  CHECK(ta.offset % 32 == 0 && tb.offset % 32 == 0);
  std::vector<float> ra(12), rb(4);
  g.read_rows_f32(ta, 0, 3, ra.data());
  g.read_rows_f32(tb, 1, 1, rb.data());
  CHECK(ra == a);
  CHECK((rb == std::vector<float>(b.begin() + 4, b.end())));
  std::filesystem::remove_all(dir);
}

void test_mxfp8() {
  CHECK(static_cast<uint32_t>(GgmlType::mxfp8) == 43u);
  CHECK(std::strcmp(ggml_type_name(GgmlType::mxfp8), "mxfp8") == 0);
  CHECK(ggml_block_elems(GgmlType::mxfp8) == 32 && ggml_block_bytes(GgmlType::mxfp8) == 33);
  CHECK(ggml_row_bytes(GgmlType::mxfp8, 256) == 264);

  uint8_t blk[33] = {};
  blk[0] = 127;       // E8M0 scale = 1.0
  blk[1 + 0] = 0x00;  // +0.0
  blk[1 + 1] = 0x38;  // +1.0
  blk[1 + 2] = 0xb8;  // -1.0
  blk[1 + 3] = 0x7e;  // +448.0
  blk[1 + 4] = 0x01;  // +2^-9
  blk[1 + 5] = 0x07;  // +7 * 2^-9
  blk[1 + 6] = 0x7f;  // NaN
  float y[32] = {};
  gguf_dequant_row(GgmlType::mxfp8, blk, y, 32);
  CHECK(y[0] == 0.0f && y[1] == 1.0f && y[2] == -1.0f && y[3] == 448.0f);
  CHECK(y[4] == (1.0f / 512.0f) && y[5] == (7.0f / 512.0f) && std::isnan(y[6]));

  blk[0] = 129;  // E8M0 scale = 4.0
  gguf_dequant_row(GgmlType::mxfp8, blk, y, 32);
  CHECK(y[1] == 4.0f && y[4] == (1.0f / 128.0f));

  blk[0] = 0;  // E8M0 scale = 2^-127
  gguf_dequant_row(GgmlType::mxfp8, blk, y, 32);
  CHECK(y[1] == std::ldexp(1.0f, -127));

  blk[0] = 255;  // E8M0 NaN
  gguf_dequant_row(GgmlType::mxfp8, blk, y, 32);
  CHECK(std::isnan(y[1]));

  // Round-trip synthetic single-shard GGUF v3 file with an MXFP8 tensor (2 rows x 256 cols = 528 B).
  const std::string dir = (std::filesystem::temp_directory_path() / ("xen-gguf-mxfp8-" + std::to_string(::getpid()))).string();
  std::filesystem::create_directories(dir);
  const std::string path = dir + "/engram-mxfp8.gguf";
  W w;
  w.put<uint32_t>(0x46554747u);
  w.put<uint32_t>(3);
  w.put<uint64_t>(1);
  w.put<uint64_t>(0);
  w.str("per_layer_token_embd.weight");
  w.put<uint32_t>(2), w.put<uint64_t>(256), w.put<uint64_t>(2);
  w.put<uint32_t>(43), w.put<uint64_t>(0);
  while (w.b.size() % 32) w.b.push_back(0);
  std::vector<uint8_t> raw(2 * 264, 0);
  for (int b = 0; b < 16; ++b) {
    raw[static_cast<size_t>(b) * 33] = 127;
    raw[static_cast<size_t>(b) * 33 + 1] = 0x38;  // +1.0
    raw[static_cast<size_t>(b) * 33 + 2] = 0xc0;  // -2.0
  }
  w.b.insert(w.b.end(), raw.begin(), raw.end());
  FILE *f = std::fopen(path.c_str(), "wb");
  std::fwrite(w.b.data(), 1, w.b.size(), f);
  std::fclose(f);
  const GgufModel g = GgufModel::open(path);
  const GgufTensor &t = g.at("per_layer_token_embd.weight");
  CHECK(t.type == GgmlType::mxfp8 && t.rows() == 2 && t.row_elems() == 256 && t.row_bytes() == 264 && t.bytes == 528);
  std::vector<float> got(256, 0.f);
  g.read_rows_f32(t, 1, 1, got.data());
  CHECK(got[0] == 1.0f && got[1] == -2.0f && got[32] == 1.0f && got[33] == -2.0f);
  std::filesystem::remove_all(dir);
}

void test_real() {
  const char *env = std::getenv("XEN_GLM_GGUF");
  const std::string dir = env ? env : "";
  if (dir.empty() || !std::filesystem::exists(dir)) {
    std::printf("skip: no GLM-5.3-Flash GGUF at '%s' (XEN_GLM_GGUF)\n", dir.c_str());
    return;
  }
  const GgufModel g = GgufModel::open(dir);
  CHECK(g.shards().size() == 4 && g.tensors().size() == 1412);
  const GgufTensor &t = g.at("blk.3.ffn_gate_exps.weight");
  CHECK(t.type == GgmlType::iq2_xxs && t.shard == 1 && t.offset == 2365808480ull && t.bytes == 622854144ull);
  CHECK((t.dims == std::vector<int64_t>{4096, 2048, 288}));
  CHECK(g.at("blk.11.ffn_down_exps.weight").type == GgmlType::iq4_xs);
  CHECK(g.get_strs("tokenizer.ggml.merges").size() == 321649);
}

}  // namespace

int main() {
  test_decoders();
  test_mxfp8();
  test_parser();
  test_real();
  if (failures) {
    std::fprintf(stderr, "test_gguf_host: %d failures\n", failures);
    return 1;
  }
  std::printf("test_gguf_host: ok\n");
  return 0;
}
