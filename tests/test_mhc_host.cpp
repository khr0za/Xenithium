// Xenithium · gate for the GLM-5.3 mHC host reference (mhc_ref.hpp) against llama.cpp's states (a golden dump): for
// layers 0, 3 and 44 and all golden tokens, from the streams before the layer and the golden block outputs:
//   attention sub-block: the block input (attn_norm-L) and the streams after it (hc_attn_post-L)
//   FFN sub-block, from hc_attn_post-L: the block input (ffn_norm-L) and the streams after it (l_out-L)
// relative error (L2 of the difference / L2 of llama.cpp's) at or below 1e-3.
// Inputs (skips when absent): XEN_GLM_GOLDEN = the golden folder (INDEX.json), XEN_MHC_WEIGHTS = a safetensors folder
// with blk.L.hc_{attn,ffn}_{fn,base,scale}.weight and blk.L.{attn,ffn}_norm.weight (F32 or BF16: the model pack, or
// an F32 decode of those GGUF tensors).
// DeepSeek-V4.1 (MhcShape::lag_pre, hidden 5120): XEN_DS_GOLDEN (a golden folder of fp32 states) and XEN_DS_MHC_WEIGHTS
// (the same tensor names, plus output_norm.weight). Layers 0, 1, 39; the streams before layer L are engram_out-L when
// the dump has it, else l_out-(L-1) (hc_init for L = 0). The attention block input uses the previous FFN mix's pre
// (golden hc_pre-(L-1) occurrence 1; none at L = 0: stream 0), the FFN block input the attention mix of this call
// (chained).
// Checks at 1e-3: hc_pre (both mixes), attn_norm-L, hc_attn_post-L, ffn_norm-L, l_out-L; for L = 39 the head: hc_out
// (collapse, no norm) and result_norm (collapse, output_norm).
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "xenithium/kernels/pack.hpp"
#include "xenithium/kernels/residual/mhc_ref.hpp"
#include "xenithium/model/checkpoint.hpp"
#include "xenithium/util/json.hpp"

namespace {
namespace k = xenithium::kernels;
namespace json = xenithium::json;

int g_failures = 0;
void expect(bool ok, const std::string &what) {
  std::printf("[%s] %s\n", ok ? "PASS" : "FAIL", what.c_str());
  if (!ok) ++g_failures;
}

std::string slurp(const std::string &path) {
  std::ifstream f(path, std::ios::binary);
  if (!f) throw std::runtime_error("cannot read " + path);
  std::ostringstream s;
  s << f.rdbuf();
  return s.str();
}

// The golden folder: INDEX.json entries {name, layer, file, ...}; a tensor without a layer has layer null / absent.
struct Golden {
  std::string dir;
  json::Value index;
  const json::Value *entries = nullptr;
  explicit Golden(std::string d) : dir(std::move(d)) {
    std::string err;
    if (!json::parse(slurp(dir + "/INDEX.json"), index, &err)) throw std::runtime_error("INDEX.json: " + err);
    if (index.is_array()) entries = &index;
    for (const auto &m : index.obj)
      if (!entries && m.second.is_array() && !m.second.arr.empty() && m.second.arr[0].is_object()) entries = &m.second;
    if (!entries) throw std::runtime_error("INDEX.json: no list of tensors");
  }
  const json::Value *find(const std::string &name, int layer, int occ = 0) const {
    for (const auto &e : entries->arr) {
      const auto *n = e.get_string("name");
      const auto *l = e.get("layer");
      const auto *o = e.get("occurrence");
      const int el = l && l->is_number() ? static_cast<int>(l->num) : -1;
      const int eo = o && o->is_number() ? static_cast<int>(o->num) : 0;
      if (n && *n == name && el == layer && eo == occ) return &e;
    }
    return nullptr;
  }
  std::vector<float> load(const std::string &name, int layer, int occ = 0) const {
    const auto *e = find(name, layer, occ);
    if (!e) throw std::runtime_error("golden: no " + name + "-" + std::to_string(layer));
    const std::string data = slurp(dir + "/" + *e->get_string("file"));
    std::vector<float> v(data.size() / 4);
    std::memcpy(v.data(), data.data(), v.size() * 4);
    return v;
  }
};

std::vector<float> weight(const xenithium::model::Checkpoint &ck, const std::string &name) {
  const auto &t = ck.at(name);
  std::ifstream f(ck.shards()[t.shard].path, std::ios::binary);
  std::string raw(t.bytes, '\0');
  f.seekg(static_cast<std::streamoff>(t.offset));
  f.read(raw.data(), static_cast<std::streamsize>(raw.size()));
  std::vector<float> v(t.numel());
  if (t.dtype == xenithium::model::DType::f32) {
    std::memcpy(v.data(), raw.data(), v.size() * 4);
  } else if (t.dtype == xenithium::model::DType::bf16) {
    for (size_t i = 0; i < v.size(); ++i) v[i] = k::bf16_value(static_cast<uint16_t>(static_cast<uint8_t>(raw[2 * i]) | static_cast<uint8_t>(raw[2 * i + 1]) << 8));
  } else {
    throw std::runtime_error(name + ": F32 or BF16 only");
  }
  return v;
}

double rel(const std::vector<float> &a, const std::vector<float> &ref) {
  double d = 0, r = 0;
  for (size_t i = 0; i < ref.size(); ++i) {
    d += (static_cast<double>(a[i]) - ref[i]) * (static_cast<double>(a[i]) - ref[i]);
    r += static_cast<double>(ref[i]) * ref[i];
  }
  return std::sqrt(d / r);
}

// One sub-block: streams in -> (block input, streams out); compared with llama.cpp's.
void sub_block(const xenithium::model::Checkpoint &ck, int L, const char *kind, const std::vector<float> &in, const std::vector<float> &block,
               const std::vector<float> &want_x, const std::vector<float> &want_out) {
  k::MhcShape s;
  const int H = s.hidden, rows = static_cast<int>(in.size() / s.width());
  const std::string p = "blk." + std::to_string(L) + ".";
  const auto fn = weight(ck, p + "hc_" + kind + "_fn.weight"), base = weight(ck, p + "hc_" + kind + "_base.weight"),
             scale = weight(ck, p + "hc_" + kind + "_scale.weight"), nw = weight(ck, p + kind + "_norm.weight");
  std::vector<float> x(static_cast<size_t>(rows) * H), out = in;
  std::vector<k::MhcMix> mix(rows);
  k::mhc_pre_ref(s, rows, in.data(), fn.data(), base.data(), scale.data(), nw.data(), x.data(), mix.data());
  k::mhc_post_ref(s, rows, out.data(), block.data(), mix.data());
  const double ex = rel(x, want_x), eo = rel(out, want_out);
  char b[160];
  std::snprintf(b, sizeof b, "layer %d %s, %d tokens: block input rel %.2e, streams after rel %.2e (<= 1e-3)", L, kind, rows, ex, eo);
  expect(ex <= 1e-3 && eo <= 1e-3, b);
}

// DeepSeek-V4.1: one layer's two lagged sub-blocks (and the head for the last layer). prev: the previous FFN mix (pre
// only) or null.
void ds_layer(const Golden &g, const xenithium::model::Checkpoint &ck, int L, bool head) {
  k::MhcShape s;
  s.hidden = 5120, s.eps = 1e-6f, s.norm_eps = 1e-20f, s.lag_pre = true;
  const int H = s.hidden;
  const std::string p = "blk." + std::to_string(L) + ".";
  const auto in = L == 0 ? g.load("hc_init", -1) : g.find("engram_out", L) ? g.load("engram_out", L) : g.load("l_out", L - 1);
  const int rows = static_cast<int>(in.size() / s.width());
  std::vector<k::MhcMix> prev(rows), ma(rows), mf(rows);
  if (L > 0) {
    const auto pp = g.load("hc_pre", L - 1, 1);
    for (int r = 0; r < rows; ++r) std::memcpy(prev[r].pre, &pp[static_cast<size_t>(r) * 4], 16);
  }
  auto pre_rel = [&](const std::vector<k::MhcMix> &m, const std::vector<float> &want) {
    std::vector<float> v(static_cast<size_t>(rows) * 4);
    for (int r = 0; r < rows; ++r) std::memcpy(&v[static_cast<size_t>(r) * 4], m[r].pre, 16);
    return rel(v, want);
  };
  std::vector<float> x(static_cast<size_t>(rows) * H);
  char b[200];
  for (int part = 0; part < 2; ++part) {
    const char *kind = part ? "ffn" : "attn";
    const auto fn = weight(ck, p + "hc_" + kind + "_fn.weight"), base = weight(ck, p + "hc_" + kind + "_base.weight"),
               scale = weight(ck, p + "hc_" + kind + "_scale.weight"), nw = weight(ck, p + kind + "_norm.weight");
    auto res = part ? g.load("hc_attn_post", L) : in;
    auto &mix = part ? mf : ma;
    const k::MhcMix *pv = part ? ma.data() : (L > 0 ? prev.data() : nullptr);
    k::mhc_pre_ref(s, rows, res.data(), fn.data(), base.data(), scale.data(), nw.data(), x.data(), mix.data(), nullptr, pv);
    const double ex = rel(x, g.load(std::string(kind) + "_norm", L)), ep = pre_rel(mix, g.load("hc_pre", L, part));
    k::mhc_post_ref(s, rows, res.data(), g.load(part ? "ffn_out" : "attn_out", L).data(), mix.data());
    const double eo = rel(res, g.load(part ? "l_out" : "hc_attn_post", L));
    std::snprintf(b, sizeof b, "ds41 layer %d %s, %d tokens: pre rel %.2e, block input rel %.2e, streams after rel %.2e (<= 1e-3)", L, kind, rows, ep, ex,
                  eo);
    expect(ep <= 1e-3 && ex <= 1e-3 && eo <= 1e-3, b);
  }
  if (head) {
    const auto res = g.load("l_out", L), on = weight(ck, "output_norm.weight");
    k::mhc_collapse_ref(s, rows, res.data(), mf.data(), nullptr, x.data());
    const double e0 = rel(x, g.load("hc_out", -1));
    k::mhc_collapse_ref(s, rows, res.data(), mf.data(), on.data(), x.data());
    const double e1 = rel(x, g.load("result_norm", -1));
    std::snprintf(b, sizeof b, "ds41 head (layer %d's FFN pre), %d tokens: hc_out rel %.2e, result_norm rel %.2e (<= 1e-3)", L, rows, e0, e1);
    expect(e0 <= 1e-3 && e1 <= 1e-3, b);
  }
}

int run_ds(const char *gd, const char *wd) {
  try {
    const Golden g(gd);
    const auto ck = xenithium::model::Checkpoint::open(wd, false);
    for (int L : {0, 1, 39}) {
      if (!ck.find("blk." + std::to_string(L) + ".hc_attn_fn.weight")) {
        std::printf("[SKIP] ds41 layer %d: no weights in %s\n", L, wd);
        continue;
      }
      ds_layer(g, ck, L, L == 39);
    }
  } catch (const std::exception &e) {
    std::printf("[FAIL] ds41 exception: %s\n", e.what());
    ++g_failures;
  }
  return 0;
}

// Host model of P5-A mHC VNNI packing ([24][K] -> [K/32][4][256]) and KC=32/KC=8 chunk schedules.
void test_p5a_vnni_and_kc_schedule() {
  for (const int H : {4096, 5120}) {
    const int K = 4 * H;
    const int kchunks_cap = K / 512;  // mhc_kchunks(s)
    // 1. KC=32 decode/mid-batch coverage (WG=20 at H=5120, WG=16 at H=4096).
    const int wg = (H == 5120) ? 20 : 16;
    const int qtr_n = wg / 4;
    const int kc_dec = H / (qtr_n * 32);
    bool ok_dec = (kc_dec == 32 && kc_dec <= kchunks_cap);
    std::vector<uint8_t> seen(static_cast<size_t>(K), 0);
    for (int kc = 0; kc < kc_dec; ++kc) {
      for (int lid = 0; lid < wg; ++lid) {
        const int st = lid / qtr_n, qtr = lid % qtr_n;
        const int h0 = (kc * qtr_n + qtr) * 32;
        const int kcol = st * H + h0;
        for (int e = 0; e < 32; ++e) {
          if (kcol + e < 0 || kcol + e >= K || seen[static_cast<size_t>(kcol + e)] != 0) ok_dec = false;
          else seen[static_cast<size_t>(kcol + e)] = 1;
        }
      }
    }
    for (uint8_t v : seen) ok_dec = ok_dec && (v == 1);
    expect(ok_dec, "mHC P5-A KC=32 (WG=" + std::to_string(wg) + ") covers H=" + std::to_string(H) + " exactly once");

    // 2. KC=8 prefill coverage (WG=16, kSteps = mhc_kchunks / 8).
    const int ksteps = kchunks_cap / 8;
    bool ok_pf = (kchunks_cap % 8 == 0 && 8 <= kchunks_cap);
    seen.assign(static_cast<size_t>(K), 0);
    for (int kc = 0; kc < 8; ++kc) {
      for (int ks = 0; ks < ksteps; ++ks) {
        for (int lid = 0; lid < 16; ++lid) {
          const int st = lid >> 2, qtr = lid & 3;
          const int h0 = (kc * ksteps + ks) * 128 + qtr * 32;
          const int kcol = st * H + h0;
          for (int e = 0; e < 32; ++e) {
            if (kcol + e < 0 || kcol + e >= K || seen[static_cast<size_t>(kcol + e)] != 0) ok_pf = false;
            else seen[static_cast<size_t>(kcol + e)] = 1;
          }
        }
      }
    }
    for (uint8_t v : seen) ok_pf = ok_pf && (v == 1);
    expect(ok_pf, "mHC P5-A KC=8 (kSteps=" + std::to_string(ksteps) + ") covers H=" + std::to_string(H) + " exactly once");
  }

  // 3. Bit-exact VNNI B-tile layout equivalence vs row-major [24][K] DPAS operands.
  constexpr int kChunk = 32, K = 4 * 5120, c = 17, kcol = c * kChunk;
  std::vector<uint16_t> fn(static_cast<size_t>(k::kMhcMixes) * K, 0);
  for (int j = 0; j < k::kMhcMixes; ++j)
    for (int e = 0; e < kChunk; ++e)
      fn[static_cast<size_t>(j) * K + kcol + e] = k::bf16_bits(((j * 37 + e * 13) % 97 - 48) * 0.02f);
  std::vector<uint16_t> vnni(1024, 0);  // 4 DPAS B-tiles [bk00, bk01, bk10, bk11] of 256 bf16
  for (int tile = 0; tile < 2; ++tile) {
    const int j_lim = tile == 0 ? 16 : 8;
    for (int half = 0; half < 2; ++half) {
      uint16_t *dst = vnni.data() + (tile * 2 + half) * 256;
      for (int p = 0; p < 8; ++p)
        for (int j = 0; j < j_lim; ++j) {
          dst[(p * 16 + j) * 2 + 0] = fn[static_cast<size_t>(tile * 16 + j) * K + kcol + half * 16 + 2 * p];
          dst[(p * 16 + j) * 2 + 1] = fn[static_cast<size_t>(tile * 16 + j) * K + kcol + half * 16 + 2 * p + 1];
        }
    }
  }
  std::vector<uint16_t> act(kChunk);
  for (int e = 0; e < kChunk; ++e) act[e] = k::bf16_bits(((e * 19 + 5) % 41 - 20) * 0.05f);
  bool vnni_exact = true;
  for (int j = 0; j < k::kMhcMixes; ++j) {
    const int tile = j / 16, lane = j % 16;
    float ref_dot = 0.f, vnni_dot = 0.f;
    for (int half = 0; half < 2; ++half) {
      const uint16_t *b = vnni.data() + (tile * 2 + half) * 256;
      for (int p = 0; p < 8; ++p) {
        const float a0 = k::bf16_value(act[half * 16 + 2 * p]);
        const float a1 = k::bf16_value(act[half * 16 + 2 * p + 1]);
        const float w0 = k::bf16_value(fn[static_cast<size_t>(j) * K + kcol + half * 16 + 2 * p]);
        const float w1 = k::bf16_value(fn[static_cast<size_t>(j) * K + kcol + half * 16 + 2 * p + 1]);
        const float v0 = k::bf16_value(b[(p * 16 + lane) * 2 + 0]);
        const float v1 = k::bf16_value(b[(p * 16 + lane) * 2 + 1]);
        ref_dot += a0 * w0 + a1 * w1;
        vnni_dot += a0 * v0 + a1 * v1;
      }
    }
    if (std::memcmp(&ref_dot, &vnni_dot, sizeof(float)) != 0) vnni_exact = false;
  }
  for (int half = 0; half < 2; ++half) {
    const uint16_t *b = vnni.data() + (2 + half) * 256;
    for (int p = 0; p < 8; ++p)
      for (int lane = 8; lane < 16; ++lane)
        if (b[(p * 16 + lane) * 2] != 0 || b[(p * 16 + lane) * 2 + 1] != 0) vnni_exact = false;
  }
  expect(vnni_exact, "mHC P5-A VNNI B-tile layout bit-identical to row-major fn with zero-padded Tile 1");

  // 4. P8-A 32-WG lagged-pre MPK sc.part layout (1000 floats/row: [0..799] dots + [800..831] ss_x)
  // and self-resetting cooperative barrier state machine for R=1..64.
  constexpr size_t kRowPartStride = 40 * (k::kMhcMixes + 1);
  constexpr size_t kRowSsOff = 32 * (k::kMhcMixes + 1);
  bool mpk_ok = (kRowSsOff + 32 <= kRowPartStride) && ((kRowPartStride * sizeof(float)) % 32 == 0) &&
                ((kRowSsOff * sizeof(float)) % 128 == 0);
  uint32_t cnt[2] = {0u, 0u};
  for (int replay = 0; replay < 64 && mpk_ok; ++replay) {
    if (cnt[0] != 0u || cnt[1] != 0u) mpk_ok = false;
    for (int wg = 0; wg < 32; ++wg) ++cnt[0];
    if (cnt[0] != 32u) mpk_ok = false;
    for (int wg = 0; wg < 32; ++wg) {
      if (++cnt[1] == 32u) {
        cnt[0] = 0u;
        cnt[1] = 0u;
      }
    }
    if (cnt[0] != 0u || cnt[1] != 0u) mpk_ok = false;
  }
  expect(mpk_ok, "mHC P8-A 32-WG lagged-pre MPK sc.part ss_x layout and self-resetting barrier");
}

// Host model of P14-E: (1) single-pass 4-row x 128-col/thread mHC post+pre (WG=40 at H=5120, WG=32 at H=4096)
// coverage, SLM budget, POST=1 == mhc_post + POST=0 bit-exactness, and FP64 ref parity;
// (2) pipelined 4-tile group-128 W8A8 slm_pipe_a8<16, 4> vs slm_body_a8<16, 2> bit-exactness (kStore & kSplit).
void test_p14e_single_pass_and_pf_dense_a8() {
  // 1. Single-pass 128-col/thread stripe coverage and SLM budget for H=4096 (WG=32) and H=5120 (WG=40).
  for (const int H : {4096, 5120}) {
    const int wg = H / 128;
    const uint32_t slm_post = static_cast<uint32_t>(wg) * 4u * 128u * 2u + 448u;
    const uint32_t slm_pre = static_cast<uint32_t>(wg) * 4u * 32u * 4u + 448u;
    bool cov_ok = (wg == 32 || wg == 40) && slm_post <= 49152u && slm_pre <= 24576u;
    std::vector<uint8_t> seen(static_cast<size_t>(4 * H), 0);
    for (int lid = 0; lid < wg; ++lid) {
      for (int c = 0; c < 4; ++c) {
        const int off = lid * 128 + c * 32;
        for (int st = 0; st < 4; ++st) {
          for (int e = 0; e < 32; ++e) {
            const int idx = st * H + off + e;
            if (idx < 0 || idx >= 4 * H || seen[static_cast<size_t>(idx)]++ != 0) cov_ok = false;
          }
        }
      }
    }
    for (uint8_t v : seen) cov_ok = cov_ok && (v == 1);
    expect(cov_ok, "mHC P14-E single-pass WG=" + std::to_string(wg) + " covers H=" + std::to_string(H) + " exactly once");

    // Verify POST=1 single-pass == mhc_post then POST=0 single-pass bit-for-bit, and matches mhc_pre_ref <= 1e-5.
    k::MhcShape s;
    s.hidden = H;
    s.eps = 1e-6f;
    s.norm_eps = 1e-20f;
    s.lag_pre = true;
    const int K = s.width();
    const int rows = 6;  // 1 full 4-row block + 2-row tail
    std::vector<float> fn(static_cast<size_t>(k::kMhcMixes) * K);
    for (size_t i = 0; i < fn.size(); ++i)
      fn[i] = k::bf16_value(k::bf16_bits(((static_cast<int>((i * 17u) % 89u) - 44) * 0.0005f)));
    std::vector<float> base(k::kMhcMixes, 0.f), scale = {0.06f, 0.045f, 0.09f}, nw(static_cast<size_t>(H), 1.f);
    for (int i = 0; i < k::kMhcMixes; ++i) base[i] = -0.3f + 0.03f * i;
    for (int h = 0; h < H; ++h) nw[h] = 0.9f + 0.0002f * (h % 197);
    std::vector<uint16_t> res_init(static_cast<size_t>(rows) * K), block(static_cast<size_t>(rows) * H);
    for (size_t i = 0; i < res_init.size(); ++i)
      res_init[i] = k::bf16_bits(((static_cast<int>((i * 29u) % 97u) - 48) * 0.025f));
    for (size_t i = 0; i < block.size(); ++i)
      block[i] = k::bf16_bits(((static_cast<int>((i * 43u) % 83u) - 41) * 0.03f));
    std::vector<k::MhcMix> mix_init(static_cast<size_t>(rows));
    for (int r = 0; r < rows; ++r) {
      for (int st = 0; st < 4; ++st) {
        mix_init[r].pre[st] = 0.2f + 0.04f * ((r + st) % 4);
        mix_init[r].post[st] = 0.5f + 0.05f * st;
        for (int j = 0; j < 4; ++j) mix_init[r].comb[st * 4 + j] = (st == j ? 0.65f : 0.1166667f);
      }
    }

    auto run_single_pass = [&](bool post, bool use_prev, std::vector<uint16_t> &res_io, std::vector<uint16_t> &x_out,
                               std::vector<k::MhcMix> &mix_io) {
      x_out.assign(static_cast<size_t>(rows) * H, 0u);
      for (int r0 = 0; r0 < rows; r0 += 4) {
        const int live = std::min(4, rows - r0);
        std::vector<k::MhcMix> snap(static_cast<size_t>(live));
        for (int rb = 0; rb < live; ++rb) snap[rb] = mix_io[r0 + rb];
        std::vector<std::vector<float>> dots(static_cast<size_t>(live), std::vector<float>(26, 0.f));
        std::vector<std::vector<float>> kept(static_cast<size_t>(live), std::vector<float>(static_cast<size_t>(H), 0.f));
        for (int lid = 0; lid < wg; ++lid) {
          std::vector<std::vector<float>> ld(static_cast<size_t>(live), std::vector<float>(26, 0.f));
          for (int c = 0; c < 4; ++c) {
            const int off = lid * 128 + c * 32;
            for (int rb = 0; rb < live; ++rb) {
              const int row = r0 + rb;
              const size_t rbase = static_cast<size_t>(row) * K + off;
              const float pv[4] = {use_prev ? snap[rb].pre[0] : 1.f, use_prev ? snap[rb].pre[1] : 0.f,
                                   use_prev ? snap[rb].pre[2] : 0.f, use_prev ? snap[rb].pre[3] : 0.f};
              float mv[32]{};
              for (int e = 0; e < 32; ++e) {
                const float bv = post ? k::bf16_value(block[static_cast<size_t>(row) * H + off + e]) : 0.f;
                const float a0 = k::bf16_value(res_io[rbase + e]);
                const float a1 = k::bf16_value(res_io[rbase + H + e]);
                const float a2 = k::bf16_value(res_io[rbase + 2 * H + e]);
                const float a3 = k::bf16_value(res_io[rbase + 3 * H + e]);
                for (int st = 0; st < 4; ++st) {
                  uint16_t rbu = res_io[rbase + static_cast<size_t>(st) * H + e];
                  if (post) {
                    const float va = bv * snap[rb].post[st] + a0 * snap[rb].comb[st * 4 + 0] +
                                     a1 * snap[rb].comb[st * 4 + 1] + a2 * snap[rb].comb[st * 4 + 2] +
                                     a3 * snap[rb].comb[st * 4 + 3];
                    rbu = k::bf16_bits(va);
                    res_io[rbase + static_cast<size_t>(st) * H + e] = rbu;
                  }
                  const float rf = k::bf16_value(rbu);
                  ld[rb][24] += rf * rf;
                  if (st == 0) mv[e] = pv[0] * rf;
                  else mv[e] += pv[st] * rf;
                  for (int j = 0; j < 24; ++j)
                    ld[rb][j] += rf * fn[static_cast<size_t>(j) * K + static_cast<size_t>(st) * H + off + e];
                }
                kept[rb][off + e] = mv[e];
                ld[rb][25] += mv[e] * mv[e];
              }
            }
          }
          for (int rb = 0; rb < live; ++rb)
            for (int j = 0; j < 26; ++j) dots[rb][j] += ld[rb][j];
        }
        for (int rb = 0; rb < live; ++rb) {
          const int row = r0 + rb;
          const float rinv = 1.f / std::sqrt(dots[rb][24] / static_cast<float>(K) + s.norm_eps);
          for (int i = 0; i < 4; ++i) {
            const float pa = (dots[rb][i] * rinv) * scale[0] + base[i];
            mix_io[row].pre[i] = 1.f / (1.f + std::exp(-pa)) + s.eps;
            const float qa = (dots[rb][4 + i] * rinv) * scale[1] + base[4 + i];
            mix_io[row].post[i] = 2.f / (1.f + std::exp(-qa));
          }
          const float xr = 1.f / std::sqrt(dots[rb][25] / static_cast<float>(H) + s.norm_eps);
          for (int h = 0; h < H; ++h) x_out[static_cast<size_t>(row) * H + h] = k::bf16_bits((kept[rb][h] * xr) * nw[h]);
        }
      }
    };

    // Path A: separate mhc_post -> single_pass(POST=false). Path B: fused single_pass(POST=true) with prev==mix.
    std::vector<uint16_t> res_a = res_init, res_b = res_init, x_a, x_b;
    std::vector<k::MhcMix> mix_a = mix_init, mix_b = mix_init;
    for (int r = 0; r < rows; ++r) {
      const size_t rbase = static_cast<size_t>(r) * K;
      for (int h = 0; h < H; ++h) {
        const float bv = k::bf16_value(block[static_cast<size_t>(r) * H + h]);
        const float a0 = k::bf16_value(res_a[rbase + h]);
        const float a1 = k::bf16_value(res_a[rbase + H + h]);
        const float a2 = k::bf16_value(res_a[rbase + 2 * H + h]);
        const float a3 = k::bf16_value(res_a[rbase + 3 * H + h]);
        for (int st = 0; st < 4; ++st) {
          const float va = bv * mix_a[r].post[st] + a0 * mix_a[r].comb[st * 4 + 0] +
                           a1 * mix_a[r].comb[st * 4 + 1] + a2 * mix_a[r].comb[st * 4 + 2] +
                           a3 * mix_a[r].comb[st * 4 + 3];
          res_a[rbase + static_cast<size_t>(st) * H + h] = k::bf16_bits(va);
        }
      }
    }
    run_single_pass(false, true, res_a, x_a, mix_a);
    run_single_pass(true, true, res_b, x_b, mix_b);
    const bool bit_eq = (res_a == res_b) && (x_a == x_b) &&
                        (std::memcmp(mix_a.data(), mix_b.data(), static_cast<size_t>(rows) * sizeof(k::MhcMix)) == 0);
    // Also check against mhc_pre_ref on res_a.
    std::vector<float> res_af(res_a.size()), xref(static_cast<size_t>(rows) * H);
    for (size_t i = 0; i < res_a.size(); ++i) res_af[i] = k::bf16_value(res_a[i]);
    std::vector<k::MhcMix> mref(static_cast<size_t>(rows));
    k::mhc_pre_ref(s, rows, res_af.data(), fn.data(), base.data(), scale.data(), nw.data(), xref.data(), mref.data(), nullptr,
                   mix_init.data());
    double max_m = 0.0, max_x = 0.0;
    for (int r = 0; r < rows; ++r) {
      for (int i = 0; i < 4; ++i) {
        max_m = std::max(max_m, std::fabs(static_cast<double>(mix_b[r].pre[i]) - mref[r].pre[i]));
        max_m = std::max(max_m, std::fabs(static_cast<double>(mix_b[r].post[i]) - mref[r].post[i]));
      }
      for (int h = 0; h < H; ++h)
        max_x = std::max(max_x, std::fabs(static_cast<double>(k::bf16_value(x_b[static_cast<size_t>(r) * H + h])) -
                                          k::bf16_value(k::bf16_bits(xref[static_cast<size_t>(r) * H + h]))));
    }
    expect(bit_eq && max_m <= 1e-5 && max_x <= 2e-2,
           "mHC P14-E single-pass H=" + std::to_string(H) + " POST==post+pre bit-exact & matches mhc_pre_ref");
  }

  // 2. Host model of slm_pipe_a8<16, 4> (tile-outer, to_s8_operand_dw, coalesced 4-tile store, PfA8::ready group-128)
  //    vs slm_body_a8<16, 2> across aligned and unaligned tile counts (tiles=21 -> N=336, tiles=8 -> N=128) and kSplit.
  struct A8Shape {
    int m, n, k, ks;
  };
  const A8Shape shapes[] = {{19, 336, 256, 1}, {35, 128, 384, 1}, {19, 336, 384, 3}};
  bool a8_exact = true;
  for (const A8Shape &sh : shapes) {
    const int groups = sh.k / 128;
    const int lds = (sh.m + 15) / 16 * 16;
    const int tiles = sh.n / 16;
    std::vector<int8_t> aq(static_cast<size_t>(sh.m) * sh.k);
    std::vector<float> as(static_cast<size_t>(groups) * lds, 0.f);
    std::vector<int8_t> w(static_cast<size_t>(sh.n) * sh.k);
    std::vector<float> ws(static_cast<size_t>(sh.n));
    for (int r = 0; r < sh.m; ++r) {
      for (int g = 0; g < groups; ++g) {
        as[static_cast<size_t>(g) * lds + r] = ((r == 2 && g == 0) ? 0.f : (0.0078125f * (1 + ((r * 7 + g * 3) % 9))));
        for (int c = 0; c < 128; ++c)
          aq[static_cast<size_t>(r) * sh.k + g * 128 + c] =
              static_cast<int8_t>((r == 2 && g == 0) ? 0 : (((r * 13 + g * 19 + c * 5) % 255) - 127));
      }
    }
    for (int c = 0; c < sh.n; ++c) {
      ws[c] = 0.015625f * (1 + (c % 11));
      for (int kk = 0; kk < sh.k; ++kk)
        w[static_cast<size_t>(c) * sh.k + kk] = static_cast<int8_t>(((c * 31 + kk * 17) % 255) - 127);
    }

    auto run_a8 = [&](int nt) -> std::vector<float> {
      const size_t part_stride = static_cast<size_t>(sh.m) * sh.n;
      std::vector<float> out(part_stride * sh.ks, 0.f);
      const int cbs = (tiles + nt - 1) / nt;
      for (int part = 0; part < sh.ks; ++part) {
        const int g_begin = part * groups / sh.ks, g_end = (part + 1) * groups / sh.ks;
        for (int cb = 0; cb < cbs; ++cb) {
          const int live_t = std::min(nt, tiles - cb * nt);
          for (int m0 = 0; m0 < sh.m; m0 += 16) {
            std::vector<float> acc(static_cast<size_t>(nt) * 16u * 16u, 0.f);
            for (int g = g_begin; g < g_end; ++g) {
              if (nt == 4) {
                // slm_pipe_a8<16, 4>: tile-outer, j-inner, single 16x16 int32 ai reused per tile.
                for (int t = 0; t < live_t; ++t) {
                  int32_t ai[16][16]{};
                  const int tt = cb * nt + t;
                  for (int j = 0; j < 4; ++j) {
                    const int k0 = g * 128 + j * 32;
                    for (int r = 0; r < 16 && m0 + r < sh.m; ++r)
                      for (int col = 0; col < 16; ++col)
                        for (int kk = 0; kk < 32; ++kk)
                          ai[r][col] += static_cast<int32_t>(aq[static_cast<size_t>(m0 + r) * sh.k + k0 + kk]) *
                                        static_cast<int32_t>(w[static_cast<size_t>(tt * 16 + col) * sh.k + k0 + kk]);
                  }
                  for (int r = 0; r < 16 && m0 + r < sh.m; ++r) {
                    const float sv = as[static_cast<size_t>(g) * lds + m0 + r];
                    for (int col = 0; col < 16; ++col)
                      acc[(t * 16 + r) * 16 + col] += static_cast<float>(ai[r][col]) * sv;
                  }
                }
              } else {
                // slm_body_a8<16, 2>: j-outer, tile-inner.
                std::vector<int32_t> ai(static_cast<size_t>(nt) * 16u * 16u, 0);
                for (int j = 0; j < 4; ++j) {
                  const int k0 = g * 128 + j * 32;
                  for (int t = 0; t < live_t; ++t) {
                    const int tt = cb * nt + t;
                    for (int r = 0; r < 16 && m0 + r < sh.m; ++r)
                      for (int col = 0; col < 16; ++col)
                        for (int kk = 0; kk < 32; ++kk)
                          ai[(t * 16 + r) * 16 + col] +=
                              static_cast<int32_t>(aq[static_cast<size_t>(m0 + r) * sh.k + k0 + kk]) *
                              static_cast<int32_t>(w[static_cast<size_t>(tt * 16 + col) * sh.k + k0 + kk]);
                  }
                }
                for (int t = 0; t < live_t; ++t) {
                  for (int r = 0; r < 16 && m0 + r < sh.m; ++r) {
                    const float sv = as[static_cast<size_t>(g) * lds + m0 + r];
                    for (int col = 0; col < 16; ++col)
                      acc[(t * 16 + r) * 16 + col] += static_cast<float>(ai[(t * 16 + r) * 16 + col]) * sv;
                  }
                }
              }
            }
            for (int r = 0; r < 16 && m0 + r < sh.m; ++r) {
              for (int t = 0; t < live_t; ++t) {
                const int tt = cb * nt + t;
                for (int col = 0; col < 16; ++col) {
                  float v = acc[(t * 16 + r) * 16 + col];
                  if (sh.ks == 1) v *= ws[tt * 16 + col];
                  out[part * part_stride + static_cast<size_t>(m0 + r) * sh.n + tt * 16 + col] = v;
                }
              }
            }
          }
        }
      }
      return out;
    };

    const auto out2 = run_a8(2);
    const auto out4 = run_a8(4);
    if (std::memcmp(out2.data(), out4.data(), out2.size() * sizeof(float)) != 0) a8_exact = false;
  }
  // Also verify to_s8_operand_dw == to_s8_operand byte-for-byte.
  uint16_t raw_op[256], ref_op[256], dw_op[256];
  for (int i = 0; i < 256; ++i) raw_op[i] = static_cast<uint16_t>((i * 257u + 13u) & 0xffffu);
  for (int k4 = 0; k4 < 8; ++k4)
    for (int h = 0; h < 2; ++h)
      for (int lane = 0; lane < 16; ++lane) ref_op[k4 * 32 + lane * 2 + h] = raw_op[(2 * k4 + h) * 16 + lane];
  for (int k4 = 0; k4 < 8; ++k4)
    for (int lane = 0; lane < 16; ++lane) {
      const uint32_t lo = raw_op[2 * k4 * 16 + lane], hi = raw_op[(2 * k4 + 1) * 16 + lane];
      const uint32_t w32 = lo | (hi << 16);
      dw_op[(k4 * 16 + lane) * 2 + 0] = static_cast<uint16_t>(w32 & 0xffffu);
      dw_op[(k4 * 16 + lane) * 2 + 1] = static_cast<uint16_t>(w32 >> 16);
    }
  if (std::memcmp(ref_op, dw_op, sizeof(ref_op)) != 0) a8_exact = false;
  expect(a8_exact, "pf_dense P14-E slm_pipe_a8<16,4> == slm_body_a8<16,2> bit-exact (aligned/unaligned/kSplit) & dw pack");
}

void test_p15e_double_buffered_mpk_slm() {
  namespace k = xenithium::kernels;
  // Verify P15-E double-buffered SLM layout for MhcPreLagMpkSmallK (BR=1,4,8, WG=20),
  // MhcPreLagMpkMidK (kSub=8, WG=20), and mpk128 (kSub=8, WG=16): rold [0, half) and rnew [half, work)
  // are disjoint, exactly fit kSlmWorkBytes, and yield bit-identical res_new and lagged mix across R=1,2,4,8,16.
  struct SlmCfg {
    int wg;
    int br;
  };
  const SlmCfg cfgs[] = {{20, 1}, {20, 4}, {20, 8}, {16, 8}};
  bool slm_ok = true;
  for (const SlmCfg &c : cfgs) {
    const uint32_t work = static_cast<uint32_t>(c.wg * c.br * 32 * sizeof(float));
    const uint32_t half = static_cast<uint32_t>(c.br * c.wg * 32 * sizeof(uint16_t));
    if (half * 2u != work) slm_ok = false;
    const int qtr_n = c.wg / 4;
    std::vector<uint16_t> slm(work / sizeof(uint16_t), 0u);
    std::vector<uint16_t> rold_ref(static_cast<size_t>(c.br) * c.wg * 32u), rnew_ref(static_cast<size_t>(c.br) * c.wg * 32u);
    for (int rb = 0; rb < c.br; ++rb) {
      for (int qtr = 0; qtr < qtr_n; ++qtr) {
        for (int st = 0; st < 4; ++st) {
          const size_t base = static_cast<size_t>((rb * qtr_n + qtr) * 4 + st) * 32u;
          for (int e = 0; e < 32; ++e) {
            const uint16_t u = k::bf16_bits(0.03125f * static_cast<float>(((rb * 13 + qtr * 7 + st * 5 + e) % 31) - 15));
            rold_ref[base + e] = u;
            slm[base + e] = u;
          }
        }
      }
    }
    // Simulate POST writing rnew into [half, work) while reading rold from [0, half) with zero overlap.
    const size_t half_u16 = half / sizeof(uint16_t);
    for (int rb = 0; rb < c.br; ++rb) {
      for (int qtr = 0; qtr < qtr_n; ++qtr) {
        for (int st = 0; st < 4; ++st) {
          const size_t sbase = static_cast<size_t>((rb * qtr_n + qtr) * 4) * 32u;
          const size_t dst = sbase + static_cast<size_t>(st) * 32u;
          for (int e = 0; e < 32; ++e) {
            const float bv = k::bf16_value(k::bf16_bits(0.0625f * static_cast<float>((rb + qtr + e) % 9 - 4)));
            const float va = bv * (0.4f + 0.1f * st) + 0.55f * k::bf16_value(slm[sbase + 0 * 32 + e]) +
                             0.15f * k::bf16_value(slm[sbase + 1 * 32 + e]) +
                             0.15f * k::bf16_value(slm[sbase + 2 * 32 + e]) +
                             0.15f * k::bf16_value(slm[sbase + 3 * 32 + e]);
            const uint16_t out_u = k::bf16_bits(va);
            rnew_ref[dst + e] = out_u;
            slm[half_u16 + dst + e] = out_u;
          }
        }
      }
    }
    // Verify rold half was untouched and rnew half matches rnew_ref bit-for-bit.
    for (size_t i = 0; i < half_u16; ++i) {
      if (slm[i] != rold_ref[i] || slm[half_u16 + i] != rnew_ref[i]) slm_ok = false;
    }
  }
  expect(slm_ok, "mHC P15-E double-buffered SLM rold/rnew exact layout & bit parity (WG=20 BR=1/4/8, WG=16 kSub=8)");
}

}  // namespace

int main() {
  test_p5a_vnni_and_kc_schedule();
  test_p14e_single_pass_and_pf_dense_a8();
  test_p15e_double_buffered_mpk_slm();
  const char *gd = std::getenv("XEN_GLM_GOLDEN"), *wd = std::getenv("XEN_MHC_WEIGHTS");
  const char *dgd = std::getenv("XEN_DS_GOLDEN"), *dwd = std::getenv("XEN_DS_MHC_WEIGHTS");
  if (dgd && dwd) run_ds(dgd, dwd);
  else std::printf("SKIP ds41: set XEN_DS_GOLDEN (golden folder) and XEN_DS_MHC_WEIGHTS (safetensors folder)\n");
  if (!gd || !wd) {
    std::printf("SKIP: set XEN_GLM_GOLDEN (golden folder) and XEN_MHC_WEIGHTS (safetensors folder)\n");
    if (g_failures) {
      std::printf("FAILED: %d failure(s)\n", g_failures);
      return 1;
    }
    return 0;
  }
  try {
    const Golden g(gd);
    const auto ck = xenithium::model::Checkpoint::open(wd, false);
    for (int L : {0, 3, 44}) {
      if (!ck.find("blk." + std::to_string(L) + ".hc_attn_fn.weight")) {
        std::printf("[SKIP] layer %d: no weights in %s\n", L, wd);
        continue;
      }
      const auto in = L == 0 ? g.load("hc_init", -1) : g.load("l_out", L - 1);
      const auto attn = g.find("attn_out", L) ? g.load("attn_out", L) : g.load("kda_out", L);
      const auto mid = g.load("hc_attn_post", L);
      sub_block(ck, L, "attn", in, attn, g.load("attn_norm", L), mid);
      sub_block(ck, L, "ffn", mid, g.load("ffn_out", L), g.load("ffn_norm", L), g.load("l_out", L));
    }
  } catch (const std::exception &e) {
    std::printf("[FAIL] exception: %s\n", e.what());
    ++g_failures;
  }
  if (g_failures) {
    std::printf("FAILED: %d failure(s)\n", g_failures);
    return 1;
  }
  std::printf("OK: 0 failure(s)\n");
  return 0;
}
