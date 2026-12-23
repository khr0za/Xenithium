// Changed by khr0za.
// Host gate for Qwen4-35B-A3B BF16 dense-trunk mode (--dense-bytes 2 / XEN_DENSE_BYTES=2):
// synthetic Qwen4-35B-A3B w8r1 checkpoint validation, dense_plan store switches (dense_bytes=1 vs 2),
// exact per-card VRAM delta at TP1/TP2/TP4, settings parser/env resolution, and BF16 DPAS tile /
// shared-expert numerical parity against FP32 references. The same checkpoint with w8g32 experts (one bf16 scale per 32
// inputs): the config's parse, its refusals, the validator and the budget's bytes per expert.
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <map>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#include <fcntl.h>
#include <unistd.h>

#include "xenithium/arch/qwen38/arch.hpp"
#include "xenithium/kernels/moe/i8_experts.hpp"
#include "xenithium/kernels/pack.hpp"
#include "xenithium/load/dense_layout.hpp"
#include "xenithium/model/arch.hpp"
#include "xenithium/model/checkpoint.hpp"
#include "xenithium/model/config.hpp"
#include "xenithium/serve/options.hpp"
#include "xenithium/settings/catalog.hpp"
#include "xenithium/settings/check.hpp"
#include "xenithium/settings/resolve.hpp"

namespace fs = std::filesystem;
namespace m = xenithium::model;
namespace k = xenithium::kernels;

namespace {

int g_fail = 0, g_pass = 0;
void expect(bool ok, const std::string &what) {
  std::printf("[%s] %s\n", ok ? "PASS" : "FAIL", what.c_str());
  ok ? ++g_pass : ++g_fail;
}

const std::string kW8r1Config = R"("quant_method": "xenithium-int8-row", "bits": 8, "sym": true, "packing_format": "xenithium:w8r1")";
const std::string kW8g32Config = R"("quant_method": "xenithium-int8-group", "bits": 8, "group_size": 32, "sym": true, "packing_format": "xenithium:w8g32")";

// g32: the experts in format w8g32, else w8r1.
fs::path make_synthetic_qwen4(bool g32) {
  const char *tmp = std::getenv("TMPDIR");
  const fs::path dir = fs::path(tmp ? tmp : "/tmp") / ((g32 ? "xen-test-qwen4-w8g32-" : "xen-test-qwen4-bf16-") + std::to_string(::getpid()));
  fs::remove_all(dir);
  fs::create_directories(dir);

  // Full Qwen4-35B-A3B w8r1 config (40 layers: 30 GDN + 10 QSA, 256 experts, hidden 2048).
  std::ostringstream lt;
  for (int l = 0; l < 40; ++l) {
    if (l) lt << ",";
    lt << ((l % 4 == 3) ? "\"full_attention\"" : "\"linear_attention\"");
  }
  std::ofstream(dir / "config.json") << R"({
    "architectures": ["Qwen4MoeForConditionalGeneration"],
    "model_type": "qwen4_moe",
    "quantization_config": {)" << (g32 ? kW8g32Config : kW8r1Config) << R"(},
    "text_config": {
      "model_type": "qwen4_moe_text",
      "hidden_size": 2048,
      "num_hidden_layers": 40,
      "vocab_size": 248320,
      "max_position_embeddings": 262144,
      "rms_norm_eps": 1e-6,
      "tie_word_embeddings": false,
      "layer_types": [)" << lt.str() << R"(],
      "full_attention_interval": 4,
      "num_attention_heads": 16,
      "num_key_value_heads": 2,
      "head_dim": 256,
      "partial_rotary_factor": 0.25,
      "rope_parameters": {"rope_theta": 10000000.0},
      "output_gate_type": "sigmoid",
      "indexer_n_heads": 16,
      "indexer_kv_heads": 2,
      "indexer_head_dim": 64,
      "indexer_compress_ratio": 16,
      "indexer_budget": 2048,
      "linear_num_key_heads": 16,
      "linear_num_value_heads": 32,
      "linear_key_head_dim": 128,
      "linear_value_head_dim": 128,
      "linear_conv_kernel_dim": 4,
      "num_experts": 256,
      "num_experts_per_tok": 8,
      "moe_intermediate_size": 512,
      "shared_expert_intermediate_size": 512,
      "hc_count": 4,
      "hc_lowrank": 256,
      "ple_layer_ids": [2],
      "ngram_size": 3,
      "heads_per_ngram": 8,
      "ple_embed_dim": 2048,
      "ple_conv_kernel_size": 4,
      "split_ngram_parts": 128,
      "ngram_vocab_size_base": 10000000,
      "ple_embedding_dtype": "int8",
      "mtp_num_hidden_layers": 0
    }
  })";

  // Build one sparse safetensors shard covering every validated tensor of Qwen4-35B-A3B w8r1.
  std::ostringstream hdr;
  hdr << "{";
  uint64_t off = 0;
  bool first = true;
  auto add = [&](const std::string &name, const char *dt, size_t esz, const std::vector<int64_t> &shape) {
    uint64_t elems = 1;
    for (int64_t d : shape) elems *= static_cast<uint64_t>(d);
    const uint64_t bytes = elems * esz;
    if (!first) hdr << ",";
    first = false;
    hdr << "\"" << name << "\":{\"dtype\":\"" << dt << "\",\"shape\":[";
    for (size_t i = 0; i < shape.size(); ++i) hdr << (i ? "," : "") << shape[i];
    hdr << "],\"data_offsets\":[" << off << "," << (off + bytes) << "]}";
    off += bytes;
  };
  auto bf = [&](const std::string &n, const std::vector<int64_t> &s) { add(n, "BF16", 2, s); };
  auto i8 = [&](const std::string &n, const std::vector<int64_t> &s) { add(n, "I8", 1, s); };
  auto f32 = [&](const std::string &n, const std::vector<int64_t> &s) { add(n, "F32", 4, s); };
  auto i64 = [&](const std::string &n, const std::vector<int64_t> &s) { add(n, "I64", 8, s); };
  auto u8 = [&](const std::string &n, const std::vector<int64_t> &s) { add(n, "U8", 1, s); };

  const std::string T = "model.language_model.";
  const int64_t H = 2048, HC = 4 * H, R = 256, V = 248320, QD = 16 * 256, KD = 2 * 256;
  const int64_t KQ = 16 * 128, VQ = 32 * 128, QKV = 2 * KQ + VQ;
  bf(T + "embed_tokens.weight", {V, H});
  bf("lm_head.weight", {V, H});
  bf(T + "hyper_connection_mixer.hc_norm.weight", {HC});
  bf(T + "hyper_connection_mixer.input_mix_weight_down.weight", {R, HC});
  bf(T + "hyper_connection_mixer.input_mix_weight_up.weight", {HC, R});
  for (int l = 0; l < 40; ++l) {
    const std::string L = T + "layers." + std::to_string(l) + ".";
    for (const char *mix : {"attn_hyper_connection.", "mlp_hyper_connection."}) {
      bf(L + mix + "block_inject_weight.weight", {4, HC});
      bf(L + mix + "hc_norm.weight", {HC});
      bf(L + mix + "input_mix_weight_down.weight", {R, HC});
      bf(L + mix + "input_mix_weight_up.weight", {HC, R});
    }
    if (l % 4 == 3) {
      bf(L + "self_attn.q_proj.weight", {2 * QD, H});
      bf(L + "self_attn.k_proj.weight", {KD, H});
      bf(L + "self_attn.v_proj.weight", {KD, H});
      bf(L + "self_attn.o_proj.weight", {H, QD});
      bf(L + "self_attn.q_norm.weight", {256});
      bf(L + "self_attn.k_norm.weight", {256});
      bf(L + "self_attn.indexer.index_qk_proj.weight", {(16 + 2) * 64, H});
      bf(L + "self_attn.indexer.q_layernorm.weight", {64});
      bf(L + "self_attn.indexer.k_layernorm.weight", {64});
    } else {
      bf(L + "linear_attn.in_proj_qkv.weight", {QKV, H});
      bf(L + "linear_attn.in_proj_z.weight", {VQ, H});
      bf(L + "linear_attn.in_proj_a.weight", {32, H});
      bf(L + "linear_attn.in_proj_b.weight", {32, H});
      bf(L + "linear_attn.conv1d.weight", {QKV, 1, 4});
      bf(L + "linear_attn.A_log", {32});
      bf(L + "linear_attn.dt_bias", {32});
      bf(L + "linear_attn.norm.weight", {128});
      bf(L + "linear_attn.out_proj.weight", {H, VQ});
    }
    bf(L + "mlp.gate.weight", {256, H});
    bf(L + "mlp.shared_expert.gate_proj.weight", {512, H});
    bf(L + "mlp.shared_expert.up_proj.weight", {512, H});
    bf(L + "mlp.shared_expert.down_proj.weight", {H, 512});
    bf(L + "mlp.shared_expert_gate.weight", {1, H});
    for (int e = 0; e < 256; ++e) {
      const std::string ep = L + "mlp.experts." + std::to_string(e) + ".";
      auto scale = [&](const char *proj, int64_t rows, int64_t cols) {
        if (g32) bf(ep + proj + ".weight_scale", {rows, cols / 32});
        else f32(ep + proj + ".weight_scale", {rows});
      };
      i8(ep + "gate_proj.weight", {512, H});
      scale("gate_proj", 512, H);
      i8(ep + "up_proj.weight", {512, H});
      scale("up_proj", 512, H);
      i8(ep + "down_proj.weight", {H, 512});
      scale("down_proj", H, 512);
    }
  }
  const std::string PL = T + "layers.1.ple.";
  bf(PL + "key_proj.weight", {HC, H});
  bf(PL + "value_proj.weight", {H, H});
  bf(PL + "conv1d.weight", {HC, 1, 4});
  bf(PL + "norm_conv.weight", {HC});
  bf(PL + "norm_key.weight", {HC});
  bf(PL + "norm_query.weight", {HC});
  i64(PL + "ple_embedding.layer_multipliers", {3});
  i64(PL + "ple_embedding.ngram_heads_offsets", {16});
  i64(PL + "ple_embedding.ngram_heads_vocab_sizes", {16});
  for (int s = 0; s < 128; ++s) u8(PL + "ple_embedding.ngram_embedding.shard_" + std::to_string(s) + ".weight", {128, 128 + 4});
  hdr << "}";

  const std::string hs = hdr.str();
  const fs::path shard = dir / "model.safetensors";
  const int fd = ::open(shard.c_str(), O_CREAT | O_TRUNC | O_WRONLY, 0644);
  if (fd < 0) throw std::runtime_error("cannot create synthetic shard");
  uint64_t hlen = hs.size();
  unsigned char le[8];
  for (int i = 0; i < 8; ++i) le[i] = static_cast<unsigned char>((hlen >> (8 * i)) & 0xff);
  const ssize_t w1 = ::write(fd, le, 8);
  const ssize_t w2 = ::write(fd, hs.data(), hs.size());
  const int tr = ::ftruncate(fd, static_cast<off_t>(8 + hs.size() + off));
  ::close(fd);
  if (w1 != 8 || w2 != static_cast<ssize_t>(hs.size()) || tr != 0) throw std::runtime_error("failed to write synthetic shard");
  return dir;
}

void test_plan_and_vram(const fs::path &dir) {
  const auto mc = m::ModelConfig::load(dir.string());
  const auto ck = m::Checkpoint::open(dir.string());
  const auto arch = m::open_arch(mc);
  expect(arch->id() == "qwen38", "arch id is qwen38 for qwen4_moe w8r1");
  const auto bad = arch->validate(ck, nullptr);
  expect(bad.empty(), "synthetic Qwen4-35B-A3B w8r1 checkpoint validates cleanly (" + std::to_string(bad.size()) + " errors)");

  m::DeployParams p1;
  p1.cards = 2;
  p1.dense_bytes = 1;
  m::DeployParams p2 = p1;
  p2.dense_bytes = 2;
  const auto plan1 = arch->dense_plan(ck, p1);
  const auto plan2 = arch->dense_plan(ck, p2);
  expect(plan1.size() == plan2.size(), "dense_plan entry count identical between dense_bytes 1 and 2 (" + std::to_string(plan1.size()) + ")");

  int switched = 0, shared = 0, stayed_bf16 = 0, stayed_raw = 0, unexpected = 0;
  bool lm_bf16 = false, shared_i8 = true, router_bf16 = true, idx_bf16 = true, ple_kv_bf16 = false;
  for (size_t i = 0; i < plan1.size(); ++i) {
    const auto &a = plan1[i], &b = plan2[i];
    if (a.name != b.name || a.split != b.split || a.comp != b.comp) ++unexpected;
    if (a.store == m::DenseSpec::Store::i8 && b.store == m::DenseSpec::Store::bf16) ++switched;
    else if (a.comp == m::Component::shared_expert && a.store == m::DenseSpec::Store::i8 && b.store == a.store) ++shared;
    else if (a.store == m::DenseSpec::Store::bf16 && b.store == m::DenseSpec::Store::bf16) ++stayed_bf16;
    else if (a.store == m::DenseSpec::Store::raw && b.store == m::DenseSpec::Store::raw) ++stayed_raw;
    else ++unexpected;
    if (b.name == "lm_head.weight") lm_bf16 = (b.store == m::DenseSpec::Store::bf16);
    if (b.name.find("shared_expert.") != std::string::npos && b.store != m::DenseSpec::Store::i8) shared_i8 = false;  // moe_decode takes int8 only
    if (b.comp == m::Component::router && b.store != m::DenseSpec::Store::bf16) router_bf16 = false;
    if (b.name.find("indexer.index_qk_proj") != std::string::npos && b.store != m::DenseSpec::Store::bf16) idx_bf16 = false;
    if (b.name.find("ple.key_proj") != std::string::npos) ple_kv_bf16 = (b.store == m::DenseSpec::Store::bf16);
  }
  expect(unexpected == 0 && switched > 0 && lm_bf16 && shared == 80 && shared_i8 && router_bf16 && idx_bf16 && ple_kv_bf16,
         "dense_bytes=2 switches all " + std::to_string(switched) + " trunk/lm_head/ple matrices i8->bf16 and keeps the shared expert int8 (" +
             std::to_string(stayed_bf16) + " stayed bf16, " + std::to_string(stayed_raw) + " stayed raw)");

  // dense_group32: the int8 rows become i8g32, but for the matrices without an i8g32 kernel (the mixers, the 8-bit
  // experts' shared expert), which are bf16.
  m::DeployParams p32 = p1;
  p32.dense_group32 = true;
  const auto plan32 = arch->dense_plan(ck, p32);
  int grouped = 0, exact = 0, wrong = plan32.size() == plan1.size() ? 0 : 1;
  for (size_t i = 0; i < std::min(plan1.size(), plan32.size()); ++i) {
    using St = m::DenseSpec::Store;
    const auto &a = plan1[i], &b = plan32[i];
    const bool no_kernel = a.comp == m::Component::hyper_connection || a.comp == m::Component::shared_expert;
    const St want = a.store != St::i8 ? a.store : no_kernel ? St::bf16 : St::i8g32;
    wrong += a.name != b.name || a.append != b.append || b.store != want;
    grouped += b.store == St::i8g32, exact += a.store == St::i8 && b.store == St::bf16;
  }
  const auto gib = [&](const m::DeployParams &p) { return static_cast<double>(xenithium::load::dense_card_bytes(ck, arch->dense_plan(ck, p), 2)[0]) / 1073741824.0; };
  char g32_msg[240];
  std::snprintf(g32_msg, sizeof g32_msg, "dense_group32: %d matrices i8g32 (lm_head, 40 layers x 2, PLE), %d bf16; TP2 dense VRAM/card int8 rows %.3f, group32 %.3f, bf16 %.3f GiB",
                grouped, exact, gib(p1), gib(p32), gib(p2));
  expect(wrong == 0 && grouped == 82 && exact == 162 + 80 && gib(p1) < gib(p32) && gib(p32) < gib(p2), g32_msg);

  // P2-4 & head_rescore eligibility: under dense_bytes=2 all 30 GDN in_proj_qkv + 30 out_proj specs are bf16
  // (accepted by gdn_w4 / w4_tensors override loops) and plain lm_head.weight is bf16 for head_rescore cloning.
  int gdn_bf16 = 0;
  bool plain_lm = false;
  for (const auto &sp : plan2) {
    if ((sp.name.find(".linear_attn.in_proj_qkv.") != std::string::npos ||
         sp.name.find(".linear_attn.out_proj.") != std::string::npos) &&
        sp.store == m::DenseSpec::Store::bf16)
      ++gdn_bf16;
    if (sp.name == "lm_head.weight" && sp.key.empty() && sp.store == m::DenseSpec::Store::bf16) plain_lm = true;
  }
  expect(gdn_bf16 == 60 && plain_lm,
         "P2-4/head_rescore: dense_bytes=2 exposes all 60 GDN specs (" + std::to_string(gdn_bf16) +
             ") and plain lm_head.weight as bf16");

  // P2-5: MTP --draft-vocab vhead VRAM growth under dense_bytes=1 vs 2 matches serve::demand() sizing.
  for (int cards : {1, 2, 4}) {
    auto mk_vhead = [](m::DenseSpec::Store st) {
      m::DenseSpec sp;
      sp.name = "lm_head.weight";
      sp.split = m::DenseSpec::Split::rows;
      sp.store = st;
      sp.comp = m::Component::lm_head;
      sp.row_ranges = {{0, 98304}, {248000, 248128}};
      sp.key = "mtp.draft_vocab_head";
      return sp;
    };
    const size_t vh1 = xenithium::load::dense_card_bytes(ck, {mk_vhead(m::DenseSpec::Store::i8)}, cards)[0];
    const size_t vh2 = xenithium::load::dense_card_bytes(ck, {mk_vhead(m::DenseSpec::Store::bf16)}, cards)[0];
    const size_t vdelta = vh2 - vh1;
    const size_t expect_min = (180ull << 20) / static_cast<size_t>(cards);
    const size_t expect_max = (210ull << 20) / static_cast<size_t>(cards);
    char vmsg[200];
    std::snprintf(vmsg, sizeof vmsg, "P2-5 TP%d MTP draft_vocab_head VRAM/card: i8 %.1f MiB -> bf16 %.1f MiB (+%.1f MiB)",
                  cards, vh1 / 1048576.0, vh2 / 1048576.0, vdelta / 1048576.0);
    expect(vh2 > vh1 && vdelta >= expect_min && vdelta <= expect_max, vmsg);
  }

  // Exact per-card dense VRAM deltas across TP1, TP2, TP4 (real load::dense_card_bytes + arch::budget).
  for (int cards : {1, 2, 4}) {
    m::DeployParams d1, d2;
    d1.cards = d2.cards = cards;
    d1.dense_bytes = 1;
    d2.dense_bytes = 2;
    const auto b1 = xenithium::load::dense_card_bytes(ck, arch->dense_plan(ck, d1), cards);
    const auto b2 = xenithium::load::dense_card_bytes(ck, arch->dense_plan(ck, d2), cards);
    const size_t delta = b2[0] - b1[0];
    const auto bud1 = arch->budget(ck, d1);
    const auto bud2 = arch->budget(ck, d2);
    double r1 = 0, r2 = 0;
    for (const auto &r : bud1.rows) r1 += r.resident_bytes;
    for (const auto &r : bud2.rows) r2 += r.resident_bytes;
    const double bdelta = r2 - r1;
    char msg[256];
    std::snprintf(msg, sizeof msg, "TP%d dense VRAM/card: dense_bytes=1 %.3f GiB -> dense_bytes=2 %.3f GiB (exact delta +%.3f GiB / +%zu B; budget +%.3f GiB)",
                  cards, b1[0] / 1073741824.0, b2[0] / 1073741824.0, delta / 1073741824.0, delta, bdelta / 1073741824.0);
    // Budget and packed dense_card_bytes agree within 16 MiB (alignment/padding).
    expect(b2[0] > b1[0] && std::fabs(static_cast<double>(delta) - bdelta) < 16.0 * 1048576.0, msg);
  }
}

void test_bf16_dense_pack_and_shared_parity() {
  // Verify BF16 DPAS tile layout (pack_dense_bf16) matches exact dense_ref_bf16 to 0.0 ULPs
  // and beats per-row INT8 quantization (quantize_i8_rows) in MSE, matching shared_dot dispatch.
  constexpr int M = 4, N = 64, K = 256;
  std::mt19937 rng(711);
  std::normal_distribution<float> dist(0.f, 0.5f);
  std::vector<uint16_t> w_bf16(N * K);
  std::vector<float> x_f32(M * K);
  for (int i = 0; i < N * K; ++i) {
    float v = dist(rng);
    if (i % 61 == 0) v *= 12.f;  // outlier channels like Qwen4 trunk
    w_bf16[i] = k::bf16_bits(v);
  }
  for (int i = 0; i < M * K; ++i) x_f32[i] = k::bf16_value(k::bf16_bits(dist(rng)));

  std::vector<uint16_t> packed(k::dense_packed_elems(N, K));
  k::pack_dense_bf16(w_bf16.data(), N, K, packed.data());

  // Unpack directly using the exact DPAS VNNI addressing that moed::bf16_dot and DenseK read.
  std::vector<double> ref_bf16(M * N, 0.0), dpas_bf16(M * N, 0.0);
  k::dense_ref_bf16(x_f32.data(), w_bf16.data(), M, N, K, ref_bf16.data());
  const int tiles = N / 16, groups = K / 128;
  for (int m_i = 0; m_i < M; ++m_i) {
    for (int t = 0; t < tiles; ++t) {
      for (int lane = 0; lane < 16; ++lane) {
        double acc = 0.0;
        for (int g = 0; g < groups; ++g) {
          const uint16_t *blk = packed.data() + (static_cast<size_t>(g) * tiles + t) * k::kDenseCalls * k::kDenseCallElems;
          for (int c = 0; c < k::kDenseCalls; ++c) {
            const uint16_t *call = blk + c * k::kDenseCallElems;
            for (int kin = 0; kin < 16; ++kin) {
              const uint16_t wb = call[(kin / 2) * 32 + lane * 2 + (kin & 1)];
              const int kk = g * 128 + c * 16 + kin;
              acc += static_cast<double>(x_f32[m_i * K + kk]) * static_cast<double>(k::bf16_value(wb));
            }
          }
        }
        dpas_bf16[m_i * N + t * 16 + lane] = acc;
      }
    }
  }
  double max_dpas_diff = 0.0;
  for (size_t i = 0; i < ref_bf16.size(); ++i) max_dpas_diff = std::max(max_dpas_diff, std::fabs(ref_bf16[i] - dpas_bf16[i]));
  expect(max_dpas_diff == 0.0, "pack_dense_bf16 VNNI layout matches dense_ref_bf16 bit-for-bit (max diff " + std::to_string(max_dpas_diff) + ")");

  // Compare INT8 per-row quantization error vs BF16 (0 error) on outlier-heavy weights.
  std::vector<int8_t> codes(N * K);
  std::vector<float> scale(N);
  k::quantize_i8_rows(w_bf16.data(), N, K, codes.data(), scale.data(), 1);
  std::vector<double> ref_i8(M * N, 0.0);
  k::dense_ref_i8(x_f32.data(), codes.data(), scale.data(), M, N, K, ref_i8.data());
  double i8_err = 0.0;
  for (size_t i = 0; i < ref_bf16.size(); ++i) i8_err = std::max(i8_err, std::fabs(ref_bf16[i] - ref_i8[i]));
  expect(i8_err > 1e-2 && max_dpas_diff == 0.0, "BF16 dense packing eliminates INT8 outlier error (i8 max err " + std::to_string(i8_err) + ")");
}

void test_settings_wiring(const fs::path &model_dir) {
  const auto &cat = xenithium::settings::catalog();
  const auto *e = cat.find("XEN_DENSE_BYTES");
  expect(e != nullptr && e->flag == "--dense-bytes", "catalog registers XEN_DENSE_BYTES / --dense-bytes");
  if (!e) return;
  xenithium::serve::Options opt;
  expect(opt.dense_bytes == 1, "Options::dense_bytes defaults to 1");

  xenithium::settings::ResolveInput in_cli;
  in_cli.args = {"--dense-bytes", "2"};
  auto r = xenithium::settings::resolve(in_cli);
  expect(r.report.ok() && r.options.dense_bytes == 2, "resolve sets options.dense_bytes == 2 from --dense-bytes 2");

  xenithium::settings::ResolveInput in_env;
  in_env.environment = {{"XEN_DENSE_BYTES", "2"}};
  auto r_env = xenithium::settings::resolve(in_env);
  expect(r_env.report.ok() && r_env.options.dense_bytes == 2, "resolve sets options.dense_bytes == 2 from XEN_DENSE_BYTES=2");

  xenithium::settings::ResolveInput in_bad;
  in_bad.args = {"--dense-bytes", "4"};
  auto r_bad = xenithium::settings::resolve(in_bad);
  expect(xenithium::settings::check_value(*e, "4").has_value() && !xenithium::settings::check_value(*e, "2").has_value(),
         "check_value accepts 2 and rejects 4 for XEN_DENSE_BYTES");

  // Track B2 qwen38 profile rules: accepts --prefill-w4 a8 and --lm-head int4-rescore + --dense-bytes 2, refuses --lm-head int4.
  const auto &prof = m::arch_settings("qwen38");
  const auto r_ok = xenithium::settings::check(
      {.values = {{"XEN_MODEL", model_dir.string()}, {"XEN_DENSE_BYTES", "2"}, {"XEN_PREFILL_W4", "a8"}, {"XEN_LM_HEAD", "int4-rescore"}},
       .profile = prof});
  const auto r_no_i4 = xenithium::settings::check({.values = {{"XEN_MODEL", model_dir.string()}, {"XEN_LM_HEAD", "int4"}}, .profile = prof});
  bool has_narrow_lm = false;
  for (const auto &f : r_no_i4.findings)
    if (f.rule == "model.narrow" && !f.keys.empty() && f.keys.front() == "XEN_LM_HEAD") has_narrow_lm = true;
  std::string fmsg;
  if (!r_ok.ok())
    for (const auto &f : r_ok.findings) fmsg += " [" + f.rule + ":" + f.message + "]";
  expect(r_ok.ok() && !r_no_i4.ok() && has_narrow_lm,
         "qwen38 profile accepts dense_bytes=2 + prefill_w4=a8 + lm_head=int4-rescore and refuses lm_head=int4" + fmsg);

  bool diag_ok = true;
  for (const char *key : {"XEN_LAUNCH_FORMS", "XEN_MOE_COMBINE_CI", "XEN_MOE_DEC_KS", "XEN_HC_DEC_KS", "XEN_GDN_DEC_KS"}) {
    if (!cat.find(key)) diag_ok = false;
  }
  expect(diag_ok, "catalog registers the Track B2 hidden diagnostic switches");
}

void test_w8g32_checkpoint() {
  using Config = xenithium::arch::qwen38::Config;
  const fs::path dir = make_synthetic_qwen4(true);
  const Config c = Config::parse(m::ModelConfig::load(dir.string()));
  expect(c.int8g32_experts() && c.w8_experts() && !c.int8_experts() && c.w_group == 128, "w8g32: the config parses as int8g32 experts");
  const auto ck = m::Checkpoint::open(dir.string());
  const auto arch = m::open_arch(m::ModelConfig::load(dir.string()));
  const auto bad = arch->validate(ck, nullptr);
  expect(bad.empty(), "w8g32: the synthetic checkpoint validates cleanly (" + std::to_string(bad.size()) + " errors)");
  m::DeployParams p;
  p.cards = 2;
  const double want = 3.0 * 2048 * 512 * (1 + 2.0 / 32);
  expect(arch->budget(ck, p).expert_bytes == want, "w8g32: the budget counts codes and scales, 3,342,336 bytes per expert");

  std::ifstream in(dir / "config.json");
  const std::string text((std::istreambuf_iterator<char>(in)), {});
  auto refused = [&](const std::string &from, const std::string &to) {
    std::string changed = text;
    changed.replace(changed.find(from), from.size(), to);
    std::ofstream(dir / "config.json") << changed;
    try {
      Config::parse(m::ModelConfig::load(dir.string()));
    } catch (const std::exception &e) {
      return std::string(e.what()).find("xenithium-int8-group") != std::string::npos;
    }
    return false;
  };
  expect(refused("\"group_size\": 32", "\"group_size\": 64") && refused("xenithium:w8g32", "xenithium:w8r1"), "w8g32: another group size or packing is refused");
  std::string as_r1 = text;
  as_r1.replace(as_r1.find(kW8g32Config), kW8g32Config.size(), kW8r1Config);
  std::ofstream(dir / "config.json") << as_r1;
  expect(!m::open_arch(m::ModelConfig::load(dir.string()))->validate(ck, nullptr).empty(), "w8g32: its tensors under a w8r1 config do not validate");
  fs::remove_all(dir);
}

}  // namespace

int main() {
  const fs::path dir = make_synthetic_qwen4(false);
  test_plan_and_vram(dir);
  test_bf16_dense_pack_and_shared_parity();
  test_settings_wiring(dir);
  fs::remove_all(dir);
  test_w8g32_checkpoint();
  std::printf("SUMMARY: %d passed, %d failed\n", g_pass, g_fail);
  return g_fail ? 1 : 0;
}
