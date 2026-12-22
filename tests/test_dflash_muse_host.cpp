// The Muse Glimmer DFlash 2 drafter's host side, without SYCL and without a card: ModelOpt NVFP4 codes, scales, nibble
// order and card slices from a synthetic checkpoint, the logit cap, a 16-row block's ring and tree words. With a
// checkpoint directory as the argument (its headers are enough): that drafter's plan and VRAM per card.
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include <unistd.h>

#include "xenithium/arch/common/dflash_plan.hpp"
#include "xenithium/kernels/drafter/logit_cap.hpp"
#include "xenithium/kernels/pack.hpp"
#include "xenithium/kernels/rows.hpp"
#include "xenithium/model/nvfp4.hpp"

namespace k = xenithium::kernels;
namespace m = xenithium::model;
namespace a = xenithium::arch;
using Split = m::DenseSpec::Split;

namespace {

int g_pass = 0, g_fail = 0;
void expect(bool ok, const std::string &what) {
  std::printf("[%s] %s\n", ok ? "PASS" : "FAIL", what.c_str());
  ok ? ++g_pass : ++g_fail;
}
template <class F>
std::string refusal(F &&f) {
  try {
    f();
  } catch (const std::exception &e) {
    return e.what();
  }
  return "";
}

struct Shard {
  std::string header = "{", data;
  void add(const std::string &name, const std::string &dtype, const std::string &shape, const void *p, size_t n) {
    header += (header.size() > 1 ? "," : "") + ("\"" + name + "\":{\"dtype\":\"" + dtype + "\",\"shape\":" + shape + ",\"data_offsets\":[" + std::to_string(data.size()) + "," +
              std::to_string(data.size() + n) + "]}");
    data.append(static_cast<const char *>(p), n);
  }
  void write(const std::string &path) const {
    const std::string h = header + "}";
    const uint64_t n = h.size();
    std::ofstream f(path, std::ios::binary);
    f.write(reinterpret_cast<const char *>(&n), 8);
    f << h << data;
  }
};

// An NVFP4 Linear of n x kk with codes and scales from a counter; want = its values from the definition
struct Linear {
  std::vector<uint8_t> codes, scales;
  float global;
  std::vector<uint16_t> want;
  Linear(int n, int kk, uint32_t seed, float g) : codes(static_cast<size_t>(n) * kk / 2), scales(static_cast<size_t>(n) * kk / 16), global(g), want(static_cast<size_t>(n) * kk) {
    uint32_t x = seed;
    auto next = [&] { return x = x * 1664525u + 1013904223u, x >> 24; };
    for (auto &c : codes) c = static_cast<uint8_t>(next());
    for (auto &s : scales) s = static_cast<uint8_t>(next() % 127);
    for (size_t i = 0; i < want.size(); ++i) {
      const int code = i % 2 ? codes[i / 2] >> 4 : codes[i / 2] & 15;
      want[i] = k::bf16_bits(m::e2m1_value(static_cast<uint8_t>(code)) * k::e4m3_value(scales[i / 16]) * global);
    }
  }
  void add(Shard &s, const std::string &mod, int n, int kk) const {
    const std::string N = std::to_string(n);
    s.add(mod + ".weight", "U8", "[" + N + "," + std::to_string(kk / 2) + "]", codes.data(), codes.size());
    s.add(mod + ".weight_scale", "F8_E4M3", "[" + N + "," + std::to_string(kk / 16) + "]", scales.data(), scales.size());
    s.add(mod + ".weight_scale_2", "F32", "[]", &global, 4);
  }
};

void codes_and_scales() {
  const float mag[8] = {0.f, .5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f};
  bool e2 = true, e4 = true, tab = true;
  for (int c = 0; c < 16; ++c) e2 = e2 && m::e2m1_value(static_cast<uint8_t>(c)) == (c & 8 ? -mag[c & 7] : mag[c & 7]);
  expect(e2, "E2M1: all 16 codes");
  for (int s = 0; s < 256; ++s) {
    const int e = (s >> 3) & 15, f = s & 7;
    const double v = (s & 128 ? -1.0 : 1.0) * (e ? std::pow(2.0, e - 7) * (1.0 + f / 8.0) : std::pow(2.0, -6) * f / 8.0);
    const float got = k::e4m3_value(static_cast<uint8_t>(s));
    e4 = e4 && ((s & 127) == 127 ? std::isnan(got) : got == static_cast<float>(v));
  }
  expect(e4 && k::e4m3_value(0x7e) == 448.f, "E4M3: all 256 codes, largest 448, 0x7f / 0xff NaN");
  const auto t = m::nvfp4_table(1.f);
  for (int s = 0; s < 256; ++s)
    for (int c = 0; c < 16 && (s & 127) != 127; ++c)
      tab = tab && k::bf16_value(t[static_cast<size_t>(s)][static_cast<size_t>(c)]) == m::e2m1_value(static_cast<uint8_t>(c)) * k::e4m3_value(static_cast<uint8_t>(s));
  expect(tab, "E2M1 x E4M3 is exact in bf16");
  uint8_t codes[8] = {0x21}, scale = 0x38;  // element 0 = code 1 (0.5), element 1 = code 2 (1.0); scale 1.0
  uint16_t row[16];
  m::nvfp4_row(m::nvfp4_table(2.f), codes, &scale, 16, row);
  expect(k::bf16_value(row[0]) == 1.f && k::bf16_value(row[1]) == 2.f && row[2] == 0, "element 2j in the low nibble; weight_scale_2 multiplies");
  expect(!refusal([] { (void)m::nvfp4_table(0.f); }).empty() && !refusal([] { (void)m::nvfp4_table(NAN); }).empty(), "weight_scale_2 of 0 or NaN is refused");
}

void slices(const std::string &dir) {
  const int n = 64, kk = 256;
  const Linear p(n, kk, 1, 2e-4f), q(n, kk, 7, 1.6e-4f);
  Shard s;
  p.add(s, "a", n, kk);
  q.add(s, "b", n, kk);
  Linear bad = p;
  bad.scales[5] = 0x7f;
  bad.add(s, "nan", n, kk);
  s.add("raw.weight", "U8", "[64,128]", p.codes.data(), p.codes.size());
  s.add("raw.weight_scale", "F8_E4M3", "[64,16]", p.scales.data(), p.scales.size());
  s.add("raw.weight_scale_2", "BF16", "[2]", &p.global, 4);
  s.write(dir + "/model.safetensors");
  const auto ck = m::Checkpoint::open(dir);
  for (int C : {1, 2, 4})
    for (int threads : {1, 3}) {
      const auto rows = a::dflash_nvfp4_read(ck, {"a.weight", {"a", "b"}, Split::rows}, C, threads);
      const auto cols = a::dflash_nvfp4_read(ck, {"a.weight", {"a"}, Split::cols}, C, threads);
      bool ok = true;
      const int nc = n / C, kc = kk / C;
      for (int c = 0; c < C; ++c) {
        for (int i = 0; i < nc * kk; ++i) {
          const size_t src = static_cast<size_t>(c) * nc * kk + i, z = static_cast<size_t>(c);
          ok = ok && rows[z][static_cast<size_t>(i)] == p.want[src] && rows[z][static_cast<size_t>(nc * kk + i)] == q.want[src];
        }
        for (int r = 0; r < n; ++r)
          for (int i = 0; i < kc; ++i) ok = ok && cols[static_cast<size_t>(c)][static_cast<size_t>(r * kc + i)] == p.want[static_cast<size_t>(r * kk + c * kc + i)];
      }
      expect(ok, "dequantised slices, " + std::to_string(C) + " card(s), " + std::to_string(threads) + " thread(s): rows of two modules, columns of one");
    }
  expect(refusal([&] { (void)a::dflash_nvfp4_read(ck, {"nan.weight", {"nan"}, Split::rows}, 1, 1); }).find("NaN") != std::string::npos, "a NaN scale is refused");
  expect(refusal([&] { (void)a::dflash_nvfp4_shape(ck, {"raw.weight", {"raw"}, Split::rows}, 1); }).find("not NVFP4") != std::string::npos, "a wrong global scale dtype is refused");
}

void cap() {
  const float mult = 0.19611613513818404f, top = 20.f;
  bool mono = true, value = true, bf_mono = true;
  float last = -1e9f, last_bf = -1e9f;
  for (int i = -4000; i <= 4000; ++i) {
    const float x = static_cast<float>(i) / 16.f, y = k::capped_logit(x, mult, top), b = k::bf16_value(k::bf16_bits(y));
    value = value && std::fabs(y - 20.0 * std::tanh(static_cast<double>(x) * mult / 20.0)) < 1e-5 && std::fabs(y) <= top;
    mono = mono && y >= last, bf_mono = bf_mono && b >= last_bf;
    last = y, last_bf = b;
  }
  expect(value, "logit cap: 20 tanh(x mult / 20) within 1e-5 on [-250, 250]");
  expect(mono && bf_mono, "logit cap: monotone, in fp32 and after bf16 rounding");
  expect(k::capped_logit(3.f, 1.f, 0.f) == 3.f, "logit cap: 0 = the logit as it is");
}

void block16() {
  const int ring = a::dflash_ring_rows(2048, 16);
  expect(ring == 2176 && ring >= 2048 + k::kMaxRows && ring % 16 == 0, "block 16: ring of " + std::to_string(ring) + " rows holds the window and the widest step");
  bool ok = true;
  for (int seed = 1; seed < 200; ++seed) {
    int par[16] = {-1}, node[16], pre[16];
    for (int j = 1; j < 16; ++j) par[j] = (seed * 31 + j * j * 7) % j;
    k::tree_preorder(par, 16, node, pre);
    const uint64_t tw = k::tree_word(pre, 16);
    for (int j = 0; j < 16; ++j) {
      ok = ok && k::tree_parent(tw, j) == pre[j];
      std::vector<int> path;
      for (int x = j; x >= 0; x = pre[x]) path.insert(path.begin(), x);
      const uint64_t pw = k::tree_path_word(path.data(), static_cast<int>(path.size()));
      for (size_t r = 0; r < path.size(); ++r) ok = ok && k::path_row(pw, static_cast<int>(r)) == path[r];
    }
  }
  expect(ok, "block 16: tree words of 16 rows and every accepted path read back");
}

void checkpoint(const std::string &dir) {
  const auto ck = m::Checkpoint::open(dir);
  for (int bytes : {1, 2}) {
    std::vector<a::DFlashNvfp4> nv;
    const auto plan = a::dflash_dense_plan(ck, 5, bytes, false, &nv);
    bool u8 = false;
    for (const auto &sp : plan) u8 = u8 || ck.at(sp.name).dtype == m::DType::u8;
    const auto fc = a::dflash_nvfp4_shape(ck, nv.at(0), 2);
    expect(!u8 && nv.size() == 26 && fc.n == 6656 && fc.k == 16640, dir + ": 26 NVFP4 matrices apart from the store's plan");
    for (int C : {1, 2}) std::printf("  dense_bytes %d, %d card(s): %.1f MB per card in converted matrices\n", bytes, C, static_cast<double>(a::dflash_nvfp4_card_bytes(ck, nv, C, bytes)) / 1e6);
  }
  std::vector<a::DFlashNvfp4> nv;
  expect(!refusal([&] { (void)a::dflash_dense_plan(ck, 5, 4, false, &nv); }).empty(), "dense_bytes 4 is refused");
  expect(!refusal([&] { (void)a::dflash_dense_plan(ck, 5, 1); }).empty(), "a caller that takes no NVFP4 matrices is refused");
}

}  // namespace

int main(int argc, char **argv) {
  const std::string dir = (std::filesystem::temp_directory_path() / ("xen_dflash_muse_" + std::to_string(::getpid()))).string();
  std::filesystem::create_directories(dir);
  codes_and_scales();
  slices(dir);
  cap();
  block16();
  if (argc > 1) checkpoint(argv[1]);
  std::filesystem::remove_all(dir);
  std::printf("%d passed, %d failed\n", g_pass, g_fail);
  return g_fail ? 1 : 0;
}
