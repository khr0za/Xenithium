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

}  // namespace

int main() {
  test_p5a_vnni_and_kc_schedule();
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
