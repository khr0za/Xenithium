// Xenithium · host gate for the KDA reference (kernels/linear_attention/kda_ref.hpp) on real GLM-5.3-Flash layers.
// Weights: the KDA tensors of layer L dequantised to fp32 ($XEN_KDA_DATA/L<L>/<gguf name>.f32, [out][in]). Checks, each
// skipped when its files are absent:
// - numpy: the reference against an independent float64 numpy reading of the llama.cpp code ($XEN_KDA_DATA/L<L>/ref_s1:
//   x, out and intermediates for 32 tokens from a zero state; seed 3 has a 30 times larger x). Both are fp64 math:
//   relative L2 error <= 1e-5.
// - golden: the reference against llama.cpp's own tensors ($XEN_KDA_GOLDEN, INDEX.json + <name>-<layer>.f32, token-major
//   fp32): x = attn_norm-L, 32 tokens from a zero state, out vs kda_out-L. Plain (fp64, no activation rounding): relative L2
//   error <= 2e-2. ggml-emulated (the activations rounded as llama.cpp's x86 CPU backend does before each mul_mat): <= 1e-3.
//   The conv outputs and the scan output o are printed against kda_{q,k,v}_conv-L and kda_scan_out-L when present.
// Derived from ggml (llama.cpp), MIT License, Copyright (c) 2023-2026 The ggml authors.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <vector>

#include "xenithium/kernels/linear_attention/kda_ref.hpp"
#include "xenithium/util/json.hpp"

namespace {
namespace k = xenithium::kernels;
namespace json = xenithium::json;
int g_failures = 0;
void expect(bool ok, const std::string &what) {
  std::printf("[%s] %s\n", ok ? "PASS" : "FAIL", what.c_str());
  if (!ok) ++g_failures;
}

std::string data_dir() {
  const char *e = std::getenv("XEN_KDA_DATA");
  return e ? e : "";
}
bool exists(const std::string &p) { return std::ifstream(p).good(); }
std::vector<float> read_f32(const std::string &p, size_t n) {
  std::ifstream f(p, std::ios::binary);
  std::vector<float> v(n);
  f.read(reinterpret_cast<char *>(v.data()), static_cast<std::streamsize>(n * 4));
  if (!f || f.peek() != EOF) throw std::runtime_error("read_f32: " + p + " does not hold " + std::to_string(n) + " floats");
  return v;
}
void append(std::vector<float> &dst, const std::vector<float> &src) { dst.insert(dst.end(), src.begin(), src.end()); }

// The whole layer (cards = 1) from the fp32 dump.
k::KdaRefWeights load_layer(const k::KdaShape &s, const std::string &dir, int layer) {
  const size_t H = s.hidden, W = s.width(), R = s.rank;
  const std::string pre = dir + "/blk." + std::to_string(layer) + ".";
  auto t = [&](const char *name, size_t n) { return read_f32(pre + name + ".f32", n); };
  k::KdaRefWeights w;
  append(w.qkv, t("attn_q.weight", W * H));
  append(w.qkv, t("attn_k.weight", W * H));
  append(w.qkv, t("attn_v.weight", W * H));
  append(w.lr, t("ssm_f_a.weight", R * H));
  append(w.lr, t("ssm_g_a.weight", R * H));
  append(w.lr, t("ssm_beta.weight", s.hc() * H));
  w.fb = t("ssm_f_b.weight", W * R);
  w.gb = t("ssm_g_b.weight", W * R);
  w.out = t("attn_output.weight", H * W);
  append(w.conv, t("ssm_conv1d_q.weight", W * s.taps));
  append(w.conv, t("ssm_conv1d_k.weight", W * s.taps));
  append(w.conv, t("ssm_conv1d_v.weight", W * s.taps));
  w.a = t("ssm_a", s.hc());
  w.dt_bias = t("ssm_dt.bias", W);
  w.norm = t("ssm_norm.weight", s.dim);
  return w;
}

struct RelErr {
  double d2 = 0, r2 = 0;
  void add(const float *dev, const float *ref, size_t n) {
    for (size_t i = 0; i < n; ++i) {
      d2 += (static_cast<double>(dev[i]) - ref[i]) * (static_cast<double>(dev[i]) - ref[i]);
      r2 += static_cast<double>(ref[i]) * ref[i];
    }
  }
  double value() const { return std::sqrt(d2 / (r2 > 0 ? r2 : 1)); }
};

// ---- llama.cpp's activation rounding (ggml-cpu on x86; the dequantised values, which the vec_dot sums use) ----------
// fp16(v) as a float: round to nearest even, subnormals kept (F16C _cvtss_sh). 0 <= v < 65504.
float fp16_round(float v) {
  if (v == 0) return 0;
  int e;
  std::frexp(v, &e);
  const float step = std::ldexp(1.0f, std::max(e - 11, -24));
  return std::nearbyint(v / step) * step;
}
// quantize_row_q8_0, AVX2 path: per 32 values d = amax / 127 stored fp16, q = round half even (x * (127 / amax)).
// The ref version (1 / d, roundf) differs only on ties. out = fp16(d) q; out may be x.
void q8_0(const float *x, float *out, int n) {
  for (int b = 0; b < n; b += 32) {
    float amax = 0;
    for (int j = 0; j < 32; ++j) amax = std::max(amax, std::fabs(x[b + j]));
    const float d = fp16_round(amax / 127.f), id = amax != 0 ? 127.f / amax : 0.f;
    for (int j = 0; j < 32; ++j) out[b + j] = d * std::nearbyint(x[b + j] * id);
  }
}
// quantize_row_q8_K = quantize_row_q8_K_ref on x86: per 256 values iscale = -127 / (the first value of largest magnitude,
// signed), q = min(127, nearest_int(iscale x)) (round half even), d = 1 / iscale in fp32. out = d q.
void q8_K(const float *x, float *out, int n) {
  for (int b = 0; b < n; b += 256) {
    float amax = 0, mx = 0;
    for (int j = 0; j < 256; ++j)
      if (std::fabs(x[b + j]) > amax) amax = std::fabs(x[b + j]), mx = x[b + j];
    const float iscale = amax != 0 ? -127.f / mx : 0.f, d = amax != 0 ? 1.f / iscale : 0.f;
    for (int j = 0; j < 256; ++j) out[b + j] = d * std::min(127.f, std::nearbyint(iscale * x[b + j]));
  }
}
double dot(const float *a, const float *x, int n) {
  double acc = 0;
  for (int i = 0; i < n; ++i) acc += static_cast<double>(a[i]) * x[i];
  return acc;
}

// The reference through T tokens from a zero state; per token the conv outputs c (after silu, q | k | v), o, y, out.
// ggml: the mul_mat inputs rounded to the vec_dot type of each GGUF weight, as llama.cpp's CPU backend does (build_kda_layer):
// x -> Q8_K before q, k, v (Q5_K); x -> Q8_0 before f_a, g_a, beta (Q8_0); fa -> Q8_0 before f_b, ga -> Q8_0 before g_b
// (Q8_0); y -> Q8_K before attn_output (Q5_K). The core sums fb . fa and gb . ga from lr, so the rounded fa | ga go in there.
struct Run {
  std::vector<float> c, o, y, out;
};
Run run_ref(const k::KdaShape &s, const k::KdaRefWeights &w, const std::vector<float> &x, int T, bool ggml = false) {
  const int H = s.hidden, W = s.width(), CC = s.qkv_n(), R = s.rank, NL = 2 * R + s.hc(), TP = s.taps;
  Run r;
  r.c.resize(static_cast<size_t>(T) * CC);
  r.o.resize(static_cast<size_t>(T) * W);
  r.y.resize(static_cast<size_t>(T) * W);
  r.out.resize(static_cast<size_t>(T) * H);
  k::KdaRefState st;
  st.reset(s);
  std::vector<float> qkv(CC), lr(NL), xq(H), yq(W), win(static_cast<size_t>(TP - 1) * CC, 0.f);
  std::vector<double> part(H);
  for (int t = 0; t < T; ++t) {
    const float *xt = &x[static_cast<size_t>(t) * H];
    float *yt = &r.y[static_cast<size_t>(t) * W];
    if (ggml) {
      q8_K(xt, xq.data(), H);
      k::kda_ref_proj(s, w, xq.data(), qkv.data(), lr.data());  // q | k | v; lr is replaced below
      q8_0(xt, xq.data(), H);
      for (int n = 0; n < NL; ++n) lr[n] = static_cast<float>(dot(&w.lr[static_cast<size_t>(n) * H], xq.data(), H));
      q8_0(lr.data(), lr.data(), 2 * R);  // fa | ga (two rows of 128); the beta logits go to a sigmoid, not a mul_mat
    } else {
      k::kda_ref_proj(s, w, xt, qkv.data(), lr.data());
    }
    for (int ch = 0; ch < CC; ++ch) {  // the conv outputs as in kda_ref_core, for the golden intermediates
      const float *wt = &w.conv[static_cast<size_t>(ch) * TP];
      double acc = 0;
      for (int j = 0; j < TP - 1; ++j) acc += wt[j] * static_cast<double>(win[static_cast<size_t>(j) * CC + ch]);
      acc += wt[TP - 1] * static_cast<double>(qkv[ch]);
      r.c[static_cast<size_t>(t) * CC + ch] = static_cast<float>(acc / (1 + std::exp(-acc)));
      for (int j = 0; j + 1 < TP - 1; ++j) win[static_cast<size_t>(j) * CC + ch] = win[static_cast<size_t>(j + 1) * CC + ch];
      win[static_cast<size_t>(TP - 2) * CC + ch] = qkv[ch];
    }
    k::kda_ref_core(s, w, st, qkv.data(), lr.data(), &r.o[static_cast<size_t>(t) * W], yt, false);
    if (ggml) q8_K(yt, yq.data(), W);
    k::kda_ref_out(s, w, ggml ? yq.data() : yt, part.data());
    for (int n = 0; n < H; ++n) r.out[static_cast<size_t>(t) * H + n] = static_cast<float>(part[n]);
  }
  return r;
}

void test_numpy(const k::KdaShape &s, int layer, int seed) {
  const std::string dir = data_dir() + "/L" + std::to_string(layer), ref = dir + "/ref_s" + std::to_string(seed);
  if (!exists(dir + "/blk." + std::to_string(layer) + ".attn_q.weight.f32") || !exists(ref + "/x.f32")) {
    std::printf("[SKIP] numpy check of layer %d: no files in %s\n", layer, ref.c_str());
    return;
  }
  constexpr int T = 32;
  const int H = s.hidden, W = s.width();
  const auto w = load_layer(s, dir, layer);
  const auto x = read_f32(ref + "/x.f32", static_cast<size_t>(T) * H);
  const Run r = run_ref(s, w, x, T);
  RelErr eo, ey, eout;
  eo.add(r.o.data(), read_f32(ref + "/o.f32", static_cast<size_t>(T) * W).data(), static_cast<size_t>(T) * W);
  ey.add(r.y.data(), read_f32(ref + "/gated.f32", static_cast<size_t>(T) * W).data(), static_cast<size_t>(T) * W);
  eout.add(r.out.data(), read_f32(ref + "/out.f32", static_cast<size_t>(T) * H).data(), static_cast<size_t>(T) * H);
  char what[256];
  std::snprintf(what, sizeof what, "layer %d seed %d, 32 tokens vs numpy: relative L2 error o %.2e, y %.2e, out %.2e (bound 1e-5)", layer, seed, eo.value(),
                ey.value(), eout.value());
  expect(eo.value() <= 1e-5 && ey.value() <= 1e-5 && eout.value() <= 1e-5, what);
}

// ---- golden: llama.cpp's tensors (INDEX.json: name, layer, shape (token axis first), dtype, file; token ids) ----------
struct GoldenEntry {
  std::string name, file, dtype;
  int layer = -1;
  size_t numel = 0;  // the shape's product; 0: the file size decides
};
struct Golden {
  std::string dir, error;  // error: why the folder is unusable (empty: usable)
  std::vector<GoldenEntry> entries;
  size_t tokens = 0;
  const GoldenEntry *find(const std::string &name, int layer) const {
    const std::string suffix = "-" + std::to_string(layer);
    for (const auto &e : entries)
      if ((e.name == name && e.layer == layer) || e.name == name + suffix) return exists(path(e)) ? &e : nullptr;
    return nullptr;
  }
  std::string path(const GoldenEntry &e) const { return dir + "/" + e.file; }
  std::vector<float> read(const GoldenEntry &e) const {
    size_t n = e.numel;
    if (!n) n = static_cast<size_t>(std::ifstream(path(e), std::ios::binary | std::ios::ate).tellg()) / 4;
    if (!e.dtype.empty() && e.dtype != "f32" && e.dtype != "F32" && e.dtype != "float32")
      throw std::runtime_error(e.file + ": dtype " + e.dtype + ", not f32");
    return read_f32(path(e), n);
  }
};
// The entries: the root array, the first array of named objects in the root object, or else the root object's object
// members (the key is the name when there is no "name").
Golden load_golden() {
  Golden g;
  const char *env = std::getenv("XEN_KDA_GOLDEN");
  g.dir = env ? env : "";
  if (g.dir.empty()) {
    g.error = "XEN_KDA_GOLDEN is not set";
    return g;
  }
  std::ifstream f(g.dir + "/INDEX.json");
  if (!f) {
    g.error = "no " + g.dir + "/INDEX.json";
    return g;
  }
  const std::string text((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
  json::Value root;
  std::string err;
  if (!json::parse(text, root, &err)) {
    g.error = g.dir + "/INDEX.json: " + err;
    return g;
  }
  auto add = [&](const json::Value &v, const std::string &key) {
    GoldenEntry e;
    const std::string *name = v.get_string("name"), *file = v.get_string("file"), *dtype = v.get_string("dtype");
    const json::Value *layer = v.get("layer"), *shape = v.get_array("shape");
    e.name = name ? *name : key;
    if (layer && layer->is_number()) e.layer = static_cast<int>(layer->num);
    e.file = file ? *file : e.name + "-" + std::to_string(e.layer) + ".f32";
    if (dtype) e.dtype = *dtype;
    if (shape) {
      e.numel = 1;
      for (const auto &d : shape->arr) e.numel *= static_cast<size_t>(d.num);
    }
    if (!e.name.empty()) g.entries.push_back(e);
  };
  const json::Value *list = root.is_array() ? &root : nullptr;
  if (root.is_object()) {
    for (const auto &m : root.obj)
      if (!list && m.second.is_array() && !m.second.arr.empty() && m.second.arr[0].get_string("name")) list = &m.second;
    for (const char *key : {"tokens", "token_ids"})
      if (const json::Value *a = root.get_array(key); a && !g.tokens) g.tokens = a->arr.size();
  }
  if (list) {
    for (const auto &v : list->arr)
      if (v.is_object()) add(v, "");
  } else if (root.is_object()) {
    for (const auto &m : root.obj)
      if (m.second.is_object()) add(m.second, m.first);
  }
  if (g.entries.empty()) g.error = g.dir + "/INDEX.json lists no tensors";
  return g;
}

void test_golden(const k::KdaShape &s, const Golden &g, int layer) {
  const std::string dir = data_dir() + "/L" + std::to_string(layer);
  if (!g.error.empty()) {
    std::printf("[SKIP] golden check of layer %d: %s\n", layer, g.error.c_str());
    return;
  }
  const GoldenEntry *ein = g.find("attn_norm", layer), *eout = g.find("kda_out", layer);
  if (!ein || !eout) {
    std::printf("[SKIP] golden check of layer %d: no attn_norm-%d or kda_out-%d in %s\n", layer, layer, layer, g.dir.c_str());
    return;
  }
  if (!exists(dir + "/blk." + std::to_string(layer) + ".attn_q.weight.f32")) {
    std::printf("[SKIP] golden check of layer %d: no weight dump in %s\n", layer, dir.c_str());
    return;
  }
  const int H = s.hidden, W = s.width(), CC = s.qkv_n();
  char what[512];
  try {
    const auto x = g.read(*ein), gout = g.read(*eout);
    if (x.empty() || x.size() % H || gout.size() != x.size()) {
      std::snprintf(what, sizeof what, "golden layer %d: attn_norm %zu floats, kda_out %zu (want tokens x %d each)", layer, x.size(), gout.size(), H);
      expect(false, what);
      return;
    }
    const int T = static_cast<int>(x.size() / H);
    const auto w = load_layer(s, dir, layer);
    const Run plain = run_ref(s, w, x, T), emu = run_ref(s, w, x, T, true);
    // out vs kda_out: all tokens, and the worst token
    auto out_err = [&](const Run &r, double &worst, int &worst_t) {
      RelErr all;
      worst = 0, worst_t = 0;
      for (int t = 0; t < T; ++t) {
        RelErr one;
        one.add(&r.out[static_cast<size_t>(t) * H], &gout[static_cast<size_t>(t) * H], H);
        all.add(&r.out[static_cast<size_t>(t) * H], &gout[static_cast<size_t>(t) * H], H);
        if (one.value() > worst) worst = one.value(), worst_t = t;
      }
      return all.value();
    };
    double wp, we;
    int tp, te;
    const double ep = out_err(plain, wp, tp), ee = out_err(emu, we, te);
    std::snprintf(what, sizeof what,
                  "golden layer %d, %d tokens vs llama.cpp kda_out: relative L2 error plain %.2e (bound 2e-2), ggml-emulated %.2e (bound 1e-3); "
                  "worst token plain %.2e (t %d), ggml-emulated %.2e (t %d)",
                  layer, T, ep, ee, wp, tp, we, te);
    expect(ep <= 2e-2 && ee <= 1e-3, what);
    // the intermediates, printed only: per token [heads][128] (= this o and c layout)
    struct Part {
      const char *name;
      const std::vector<float> Run::*v;
      int off, stride;
    };
    for (const Part &p : {Part{"kda_q_conv", &Run::c, 0, CC}, Part{"kda_k_conv", &Run::c, W, CC}, Part{"kda_v_conv", &Run::c, 2 * W, CC},
                          Part{"kda_scan_out", &Run::o, 0, W}}) {
      const GoldenEntry *e = g.find(p.name, layer);
      if (!e) continue;
      try {
        const auto gv = g.read(*e);
        if (gv.size() != static_cast<size_t>(T) * W) {
          std::printf("[INFO] golden layer %d %s: %zu floats, not %d x %d: not compared\n", layer, p.name, gv.size(), T, W);
          continue;
        }
        RelErr a, b;
        for (int t = 0; t < T; ++t) {
          a.add(&(plain.*p.v)[static_cast<size_t>(t) * p.stride + p.off], &gv[static_cast<size_t>(t) * W], W);
          b.add(&(emu.*p.v)[static_cast<size_t>(t) * p.stride + p.off], &gv[static_cast<size_t>(t) * W], W);
        }
        std::printf("[INFO] golden layer %d %s: relative L2 error plain %.2e, ggml-emulated %.2e\n", layer, p.name, a.value(), b.value());
      } catch (const std::exception &ex) {
        std::printf("[INFO] golden layer %d %s: %s\n", layer, p.name, ex.what());
      }
    }
  } catch (const std::exception &ex) {
    expect(false, "golden layer " + std::to_string(layer) + ": " + ex.what());
  }
}

}  // namespace

int main() {
  const k::KdaShape s{4096, 64, 128, 4, 128, -5.0f, 1, 0};
  // seed 3: x 30 times larger, so the output norm's sum and the saturated decay / beta ends count
  for (int layer : {0, 1, 2}) test_numpy(s, layer, 1);
  test_numpy(s, 0, 2);
  test_numpy(s, 0, 3);
  const Golden g = load_golden();
  if (g.error.empty()) std::printf("[INFO] golden data %s: %zu tensors, %zu token ids\n", g.dir.c_str(), g.entries.size(), g.tokens);
  for (int layer : {0, 1, 2}) test_golden(s, g, layer);
  std::printf("%s\n", g_failures ? "FAILED" : "ALL PASS");
  return g_failures ? 1 : 0;
}
