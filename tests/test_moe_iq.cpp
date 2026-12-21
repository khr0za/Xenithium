// Xenithium · gate moe-iq (GPU): the decode MoE's ESIMD IQ launches (moe_iq.cpp: gate_up and down of the routed slots)
// against the host reference moe_iq_ref, on real GLM-5.3-Flash experts (folder $XEN_GLM_IQ_DATA: per expert its raw
// GGUF bytes behind a header, see load_expert, and test rows x). One device: it runs card 0's and card 1's blobs one
// after the other and adds the two partials (TP: each card has half of the down k), then compares with moe_iq_ref's y.
// Cases: layers 3, 11, 12; steps of 1, 4 and 32 rows (shapes 4, 4, 32); 8 slots over 2 experts with different row
// masks, slot 7 a host-pool expert (null blob: its partial must stay untouched); every lookup / sign / tile variant.
// Also moe_rows' list paths (moe_iq_rows_gate_up / down): dp4a and DPAS on 5 segments, DPAS on 3 blocks over the 32
// rows, y (bf16 per card) vs the reference.
// Bounds (NMSE: sum of squared differences / sum of squared reference values, over every computed row): y <= 2.5e-4 vs
// moe_iq_ref (kBound) and <= 5e-5 vs ref_q8 (moe_iq_ref with the kernels' int8 rounding of x and h; kBoundQ8); h <= 1e-6
// vs ref_q8's h; down <= 1e-6 vs a reference of the device's own h; every variant's y <= 1e-9 vs the default's.
// --q8-host (no GPU): the NMSE of the int8 rounding alone vs moe_iq_ref, for the device's and llama.cpp's rules.
// No data ($XEN_GLM_IQ_DATA unset or empty): prints [SKIP] and passes.
// --bench [layer]: card timing (no checks): gate_up and down, 1 row x 8 experts, 4 rows x 8 experts (every row
// in every slot) and 4 rows x 32 experts (one row each), over every variant. Distinct blob copies per slot and two
// sets used in turn, so the L2 cache does not hold a step's weights. Device: the first GPU of the SYCL selector
// (ONEAPI_DEVICE_SELECTOR / ZE_AFFINITY_MASK pick the card).
// --bench-decode [layer]: the whole moe_decode of one card's TP2 half on one device: cards = 1 with inter = 1024 (a
// TP2 card blob is bit-equal to a 1-card blob of half the inter), 288 distinct expert blobs (copies of the 2 test
// experts), bf16 router of random weights (GLM route: sigmoid_norm, no shared gate, scale 2.5), int8 shared expert of
// 2048 columns (replicated: the whole shared expert per card), local combine (no wire: the 2-card all-reduce is not
// in this number). Timing: the GPU span from the router's start to the combine's end, 1 and 4 rows.
// --rows-check [layer]: the same card model, act_clamp 10. moe_rows (64 rows: the 32 test rows, then test rows plus
// noise): its top-k == moe_route on its own logits bit for bit; output vs moe_decode in 2 steps of 32 rows: the dp4a list
// path (XEN_IQ_ROWS=dp4a) NMSE <= 1e-5, the DPAS path <= 2.5e-4 (the decode's int8 rounding), DPAS blocks == segments.
// Then the moe_rows timing for 512 and 4096 rows (no checks). The card model has GLM's route bias and floor.
// --picks [layer]: moe_rows_picks (a prompt group's routed experts + shared expert from given picks, per-expert
// pointer tables) on 200 rows in passes of 64, both cards' calls into one y, vs topw x moe_iq_ref + the shared expert's
// host reference: one table; the hot table + 2 ring-piece tables (accumulate); one pass. NMSE <= 5e-5 (kBoundDp). Also
// moe_route_picks bit for bit. Also the expert passes (MoeRowsScratch pk_*).
// --picks-bench [layer]: the card model above: moe_rows_picks at G = 512, 1024, 4096 vs moe_decode in 32-row steps.
// --q4k-tp4: Mixed IQ3+, compact down and MXFP4 panels on TP4/8, synthetic experts, no data (run_q4k_tp4).
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <new>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <sycl/sycl.hpp>

#include "../src/kernels/moe/moe_iq_launch.hpp"
#include "xenithium/arch/deepseek41/mxfp4_e8m0_palette.hpp"
#include "xenithium/kernels/gemm/dense.hpp"
#include "xenithium/kernels/moe/iq_compact.hpp"
#include "xenithium/kernels/moe/moe.hpp"
#include "xenithium/kernels/moe/moe_iq.hpp"
#include "xenithium/kernels/moe/moe_rows.hpp"
#include "xenithium/kernels/pack.hpp"

namespace k = xenithium::kernels;
using bf16 = k::moe_bf16;

namespace {

int g_checks = 0, g_failures = 0;
#define CHECK(cond, ...)                                \
  do {                                                  \
    ++g_checks;                                         \
    if (!(cond)) {                                      \
      ++g_failures;                                     \
      std::printf("[FAIL] %s:%d: ", __FILE__, __LINE__); \
      std::printf(__VA_ARGS__);                         \
      std::printf("\n");                                \
    }                                                   \
  } while (0)

constexpr int H = 4096, I = 2048, Ic = I / 2, kXRows = 32, kTopk = 8, kSlots = 8;
constexpr uint32_t kMagic = 0x45514958;
constexpr int kHdrBytes = 128;
// Device vs moe_iq_ref (fp32 activations). The int8 rounding of x and h alone costs 1.3-1.5e-4 on these layers
// (--q8-host, 32 rows); llama.cpp's CPU rule (Q8_K, groups of 256) costs 3.0-3.5e-4. Above 2.5e-4 the kernels add
// error of their own (kBoundH, kBoundDn and kBoundVar are the kernels' own checks).
constexpr double kBound = 2.5e-4;
// Device vs ref_q8 (the same int8 rounding of x and h, but ref_q8 makes its own h): a 1-ulp bf16 difference of an h
// value can move its int8 code (one code step is amax / 127 of its 32-group), so this NMSE is about 1e-5 and larger for
// fewer rows (measured: 6.8e-6 for 32 rows, 1.2-2.1e-5 for 1 and 4 rows). The tight checks of the kernels:
// h vs ref_q8's h (kBoundH), and down vs a reference of the device's own h (kBoundDn: the same int8 codes, only fp32
// sums differ), and every variant vs the default (kBoundVar). The list path's y is bf16 (2^-9 relative: about 1e-6).
// kBoundH: the kernel rounds g and u to bf16 before the activation (as the bf16 path does) and then h; ref_q8 rounds
// only h. Three bf16 roundings: measured 1.4e-6 to 4.6e-6.
constexpr double kBoundQ8 = 5e-5, kBoundQ8L = 5e-5, kBoundRows = 1e-5;
constexpr double kBoundH = 1e-5, kBoundDn = 1e-6, kBoundVar = 1e-9;
// moe_rows' DPAS path vs moe_iq_ref: bf16 activations; bf16 rounding of the scaled weights, h and y (2^-9 relative each:
// about 1.3e-6 in NMSE each, plus bf16 x and the bf16 g and u). Measured: 1.98e-5 to 2.11e-5.
constexpr double kBoundDp = 5e-5;
constexpr float kClamp = 10.f;

bool read_file(const std::string &path, std::vector<uint8_t> &out) {
  FILE *f = std::fopen(path.c_str(), "rb");
  if (!f) return false;
  std::fseek(f, 0, SEEK_END);
  const long n = std::ftell(f);
  std::fseek(f, 0, SEEK_SET);
  out.resize(n > 0 ? static_cast<size_t>(n) : 0);
  const bool ok = n > 0 && std::fread(out.data(), 1, out.size(), f) == out.size();
  std::fclose(f);
  return ok;
}

const char *type_name(k::IqType t) {
  switch (t) {
    case k::IqType::iq1_s: return "iq1_s";
    case k::IqType::iq1_m: return "iq1_m";
    case k::IqType::iq2_xs: return "iq2_xs";
    case k::IqType::mxfp4: return "mxfp4";
    case k::IqType::iq2_xxs: return "iq2_xxs";
    case k::IqType::iq2_s: return "iq2_s";
    case k::IqType::iq3_xxs: return "iq3_xxs";
    case k::IqType::iq3_s: return "iq3_s";
    case k::IqType::iq4_xs: return "iq4_xs";
    case k::IqType::q3_k: return "q3_k";
    case k::IqType::q6_k: return "q6_k";
    case k::IqType::q4_k: return "q4_k";
    default: return "?";
  }
}

struct Expert {
  k::IqType gu = k::IqType::none, dn = k::IqType::none;
  std::vector<uint8_t> raw;
  uint64_t off[3] = {0, 0, 0};
  const uint8_t *G() const { return raw.data() + off[0]; }
  const uint8_t *U() const { return raw.data() + off[1]; }
  const uint8_t *D() const { return raw.data() + off[2]; }
  int gbs() const { return k::iq_block_bytes(gu); }
  int dbs() const { return k::iq_block_bytes(dn); }
};

bool load_expert(const std::string &dir, int layer, int e, Expert &x) {
  char stem[64];
  std::snprintf(stem, sizeof stem, "/L%02d_e%03d.xiq", layer, e);
  if (!read_file(dir + stem, x.raw) || x.raw.size() < kHdrBytes) return false;
  uint32_t h32[14];
  uint64_t h64[9];
  std::memcpy(h32, x.raw.data(), sizeof h32);
  std::memcpy(h64, x.raw.data() + 56, sizeof h64);
  if (h32[0] != kMagic || h32[10] != H || h32[11] != I) return false;
  x.gu = static_cast<k::IqType>(h32[6]);
  x.dn = static_cast<k::IqType>(h32[7]);
  for (int i = 0; i < 3; ++i) x.off[i] = h64[3 + i];
  return x.off[2] + h64[2] == x.raw.size();
}

// The card blob of card c (the iq_tp_layout addresses).
std::vector<uint8_t> card_blob(const Expert &e, const k::IqBlobLayout &l, int c) {
  std::vector<uint8_t> b(l.stride, 0);
  const size_t gub = static_cast<size_t>(Ic) * l.gu_row_bytes();
  std::memcpy(b.data() + l.gate, e.G() + static_cast<size_t>(c) * Ic * 16 * e.gbs(), gub);
  std::memcpy(b.data() + l.up, e.U() + static_cast<size_t>(c) * Ic * 16 * e.gbs(), gub);
  for (int n = 0; n < H; ++n)
    std::memcpy(b.data() + l.down + static_cast<size_t>(n) * l.dn_row_bytes(), e.D() + (static_cast<size_t>(n) * 8 + 4 * c) * e.dbs(), 4 * e.dbs());
  return b;
}

std::vector<float> read_x(const std::string &dir, int layer) {
  char stem[32];
  std::snprintf(stem, sizeof stem, "/L%02d.x", layer);
  std::vector<uint8_t> b;
  if (!read_file(dir + stem, b) || b.size() != static_cast<size_t>(kXRows) * H * 4) return {};
  std::vector<float> x(static_cast<size_t>(kXRows) * H);
  std::memcpy(x.data(), b.data(), b.size());
  return x;
}

k::MoeShape glm_shape() {
  k::MoeShape s;
  s.hidden = H, s.inter = I, s.experts = 288, s.topk = kTopk, s.shared_inter = I;
  s.cards = 2, s.tp = true, s.iq = true, s.act_clamp = kClamp;
  return s;
}

std::string cfg_name(const k::IqConfig &c) {
  char b[64];
  std::snprintf(b, sizeof b, "%d,%d,%d,%d,%d", c.lookup, c.signs, c.rows, c.nb, c.groups);
  return b;
}

// ---- moe_iq_ref with int8 activations ------------------------------------------------------------------------------
// A quantised matmul rounds its activations to int8 in groups of g values: scale amax / 127, q = round-to-nearest-
// even(v * 127 / amax). g = 32: the device kernels' rule (iq_quant, llama.cpp's quantize_q8_1). g = 256: llama.cpp's
// CPU rule for IQ weights (Q8_K: the rounding inside the golden data).
void quant_groups(float *v, int n, int g) {
  for (int b = 0; b < n; b += g) {
    float amax = 0.f;
    for (int i = 0; i < g; ++i) amax = std::max(amax, std::fabs(v[b + i]));
    if (amax == 0.f) continue;
    const float d = amax * (1.f / 127.f), id = 127.f / amax;
    for (int i = 0; i < g; ++i) v[b + i] = d * std::nearbyint(v[b + i] * id);
  }
}
float bfr(float v) { return static_cast<float>(bf16(v)); }

// moe_iq_ref's math (bf16 x, double sums, bf16 g / u / h, clamp kClamp) with x and h rounded to int8 in groups of g.
// hout (optional): h [rows][2 Ic] before its int8 rounding.
void ref_q8(const k::IqBlobLayout &l, const k::IqExpertView &c0, const k::IqExpertView &c1, int rows, const float *x, float *y, int g,
            float *hout = nullptr) {
  const int I2 = 2 * Ic;
  std::vector<float> xq(static_cast<size_t>(rows) * H), h(static_cast<size_t>(rows) * I2), wg(H), wu(H), wd(I2);
  for (size_t i = 0; i < xq.size(); ++i) xq[i] = bfr(x[i]);
  for (int r = 0; r < rows; ++r) quant_groups(xq.data() + static_cast<size_t>(r) * H, H, g);
  const k::IqExpertView *v[2] = {&c0, &c1};
  const size_t gub = static_cast<size_t>(l.gu_row_bytes());
  const double c = kClamp;
  for (int cd = 0; cd < 2; ++cd)
    for (int j = 0; j < Ic; ++j) {
      k::iq_dequant_row(l.gu, v[cd]->gate + j * gub, wg.data(), H);
      k::iq_dequant_row(l.gu, v[cd]->up + j * gub, wu.data(), H);
      for (int r = 0; r < rows; ++r) {
        const float *xr = xq.data() + static_cast<size_t>(r) * H;
        double ag = 0, au = 0;
        for (int kk = 0; kk < H; ++kk) ag += static_cast<double>(xr[kk]) * wg[kk], au += static_cast<double>(xr[kk]) * wu[kk];
        double gg = bfr(static_cast<float>(ag)), uu = bfr(static_cast<float>(au));
        gg = std::min(gg, c), uu = std::min(std::max(uu, -c), c);
        h[static_cast<size_t>(r) * I2 + cd * Ic + j] = bfr(static_cast<float>(gg / (1.0 + std::exp(-gg)) * uu));
      }
    }
  if (hout) std::copy(h.begin(), h.end(), hout);
  for (int r = 0; r < rows; ++r) quant_groups(h.data() + static_cast<size_t>(r) * I2, I2, g);  // g divides Ic: no group spans the cards
  for (int n = 0; n < H; ++n) {
    k::iq_dequant_row(l.dn, c0.down + static_cast<size_t>(n) * c0.dn_stride, wd.data(), Ic);
    k::iq_dequant_row(l.dn, c1.down + static_cast<size_t>(n) * c1.dn_stride, wd.data() + Ic, Ic);
    for (int r = 0; r < rows; ++r) {
      const float *hr = h.data() + static_cast<size_t>(r) * I2;
      double a = 0;
      for (int kk = 0; kk < I2; ++kk) a += static_cast<double>(hr[kk]) * wd[kk];
      y[static_cast<size_t>(r) * H + n] = static_cast<float>(a);
    }
  }
}

double nmse_of(const float *a, const float *ref, size_t n) {
  double num = 0, den = 0;
  for (size_t i = 0; i < n; ++i) {
    const double d = static_cast<double>(a[i]) - ref[i];
    num += d * d, den += static_cast<double>(ref[i]) * ref[i];
  }
  return den > 0 ? num / den : num;
}

// --q8-host (no GPU): the NMSE that int8 activations alone cause against moe_iq_ref, for the device rule (groups of 32)
// and for llama.cpp's CPU rule (groups of 256), on the test experts of layers 3, 11 and 12 (32 rows).
int run_q8_host(const std::string &dir) {
  for (int layer : {3, 11, 12}) {
    const std::vector<float> x = read_x(dir, layer);
    for (int e : {0, 200}) {
      Expert ex;
      if (!load_expert(dir, layer, e, ex) || x.empty()) {
        std::printf("[SKIP] q8-host: no test data for layer %d\n", layer);
        return 0;
      }
      const k::IqBlobLayout l = k::iq_tp_layout(H, I, 2, ex.gu, ex.dn);
      const auto b0 = card_blob(ex, l, 0), b1 = card_blob(ex, l, 1);
      const auto v0 = k::iq_view(l, b0.data()), v1 = k::iq_view(l, b1.data());
      const size_t n = static_cast<size_t>(kXRows) * H;
      std::vector<float> yref(n), y32(n), y256(n);
      k::moe_iq_ref(l, v0, v1, kClamp, kXRows, x.data(), yref.data());
      ref_q8(l, v0, v1, kXRows, x.data(), y32.data(), 32);
      ref_q8(l, v0, v1, kXRows, x.data(), y256.data(), 256);
      std::printf("q8-host layer %d expert %d (%s / %s): NMSE vs moe_iq_ref: int8 x, h in groups of 32 (device) %.3g, of 256 (llama.cpp CPU, Q8_K) %.3g\n",
                  layer, e, type_name(ex.gu), type_name(ex.dn), nmse_of(y32.data(), yref.data(), n), nmse_of(y256.data(), yref.data(), n));
    }
  }
  return 0;
}

// The device buffers of one shape.
struct Dev {
  sycl::queue &q;
  int kM;
  k::MoeScratch sc;
  bf16 *x = nullptr;
  size_t h_elems = 0, p_elems = 0;
  int HW = 0;
  Dev(sycl::queue &qq, const k::MoeShape &s, int km) : q(qq), kM(km) {
    HW = std::max(s.inter, s.shared_inter);
    const int slots = km * s.topk + 1;
    h_elems = static_cast<size_t>(slots) * km * HW, p_elems = static_cast<size_t>(slots) * km * H;
    sc.route = sycl::malloc_device<k::MoeRoute>(1, q);
    sc.h = sycl::malloc_device<bf16>(h_elems, q);
    sc.partial = sycl::malloc_device<float>(p_elems, q);
    x = sycl::malloc_device<bf16>(static_cast<size_t>(km) * H, q);
  }
  ~Dev() {
    sycl::free(sc.route, q), sycl::free(sc.h, q), sycl::free(sc.partial, q), sycl::free(x, q);
  }
};

void set_x(Dev &d, const std::vector<float> &x, int rows) {
  std::vector<bf16> xb(static_cast<size_t>(d.kM) * H, bf16(0.f));
  for (size_t i = 0; i < static_cast<size_t>(rows) * H; ++i) xb[i] = bf16(x[i]);
  d.q.memcpy(d.x, xb.data(), xb.size() * sizeof(bf16)).wait();
}

// ---- the test ------------------------------------------------------------------------------------------------------
int run_test(sycl::queue &q, const std::string &dir) {
  const int layers[3] = {3, 11, 12}, exps[2] = {0, 200}, steps[3] = {1, 4, 32};
  const std::vector<k::IqConfig> gu_cfgs = {{}, {1, 1}, {2, 1}, {3, 1}, {1, 2}, {2, 2}, {3, 2}, {4, 2}, {5, 2}, {0, 0, 16}};
  const std::vector<k::IqConfig> dn_cfgs = {{}, {1, 1}, {3, 1}, {1, 2}, {5, 1}, {5, 2}, {0, 0, 0, 4}, {0, 0, 0, 0, 2}, {0, 0, 0, 0, 8}};
  bool any = false;
  for (int layer : layers) {
    Expert ex[2];
    const std::vector<float> x = read_x(dir, layer);
    if (!load_expert(dir, layer, exps[0], ex[0]) || !load_expert(dir, layer, exps[1], ex[1]) || x.empty()) {
      std::printf("[SKIP] layer %d: no test data in %s\n", layer, dir.c_str());
      continue;
    }
    any = true;
    const k::MoeShape s = glm_shape();
    k::MoeWeights w;
    w.iq = k::iq_tp_layout(H, I, 2, ex[0].gu, ex[0].dn);
    // reference y of both experts, all 32 rows
    // and the same math with the device's int8 rounding of x and h (groups of 32): yq8
    // href: ref_q8's h (before its int8 rounding); wdq: the dequantised down rows [H][2 Ic] (both cards' k halves)
    std::vector<float> yref[2], yq8[2], href[2], wdq[2];
    for (int e = 0; e < 2; ++e) {
      const auto b0 = card_blob(ex[e], w.iq, 0), b1 = card_blob(ex[e], w.iq, 1);
      const auto v0 = k::iq_view(w.iq, b0.data()), v1 = k::iq_view(w.iq, b1.data());
      yref[e].resize(static_cast<size_t>(kXRows) * H);
      yq8[e].resize(yref[e].size());
      href[e].resize(static_cast<size_t>(kXRows) * 2 * Ic);
      k::moe_iq_ref(w.iq, v0, v1, kClamp, kXRows, x.data(), yref[e].data());
      ref_q8(w.iq, v0, v1, kXRows, x.data(), yq8[e].data(), 32, href[e].data());
      wdq[e].resize(static_cast<size_t>(H) * 2 * Ic);
      for (int n = 0; n < H; ++n) {
        k::iq_dequant_row(w.iq.dn, v0.down + static_cast<size_t>(n) * v0.dn_stride, wdq[e].data() + static_cast<size_t>(n) * 2 * Ic, Ic);
        k::iq_dequant_row(w.iq.dn, v1.down + static_cast<size_t>(n) * v1.dn_stride, wdq[e].data() + static_cast<size_t>(n) * 2 * Ic + Ic, Ic);
      }
    }
    // device blobs [card][expert]
    uint8_t *blob[2][2];
    for (int c = 0; c < 2; ++c)
      for (int e = 0; e < 2; ++e) {
        const auto b = card_blob(ex[e], w.iq, c);
        blob[c][e] = sycl::malloc_device<uint8_t>(b.size(), q);
        q.memcpy(blob[c][e], b.data(), b.size()).wait();
      }
    std::printf("layer %d: gate/up %s, down %s\n", layer, type_name(w.iq.gu), type_name(w.iq.dn));
    for (int rows : steps) {
      const int kM = rows <= 4 ? 4 : 32;
      Dev d(q, s, kM);
      set_x(d, x, rows);
      // 8 slots: expert u % 2; slot u takes row r when (r + u) % 3 != 2 (every row when rows == 1); slot 7 = pool
      k::MoeRoute rt{};
      rt.count = kSlots;
      uint32_t mask[kSlots];
      for (int u = 0; u < kSlots; ++u) {
        mask[u] = 0;
        for (int r = 0; r < rows; ++r)
          if (rows == 1 || (r + u) % 3 != 2) mask[u] |= 1u << r;
        rt.mask[u] = mask[u];
        rt.expert[u] = exps[u % 2];
      }
      // hdev[c]: card c's h of the routed slots [slot][kM][Ic] (bf16 -> float), from the last run
      std::vector<float> hdev[2];
      auto run = [&](const k::IqConfig &gc, const k::IqConfig &dc, std::vector<float> &part) {
        part.assign(d.p_elems, 0.f);
        std::vector<float> one(d.p_elems);
        std::vector<bf16> hb(static_cast<size_t>(kSlots - 1) * kM * d.HW);
        for (int c = 0; c < 2; ++c) {
          for (int u = 0; u < kSlots; ++u) rt.blob[u] = u == kSlots - 1 ? nullptr : blob[c][u % 2];
          q.memcpy(d.sc.route, &rt, sizeof rt).wait();
          q.fill(d.sc.partial, 7.f, d.p_elems).wait();  // the pool slot must keep this
          k::moe_iq_gate_up(q, s, kM, rows, d.x, w, d.sc, kSlots, gc);
          k::moe_iq_down(q, s, kM, rows, w, d.sc, kSlots, dc);
          q.wait();
          q.memcpy(one.data(), d.sc.partial, d.p_elems * 4).wait();
          for (size_t i = 0; i < d.p_elems; ++i) part[i] += one[i];
          q.memcpy(hb.data(), d.sc.h, hb.size() * sizeof(bf16)).wait();
          hdev[c].resize(static_cast<size_t>(kSlots - 1) * kM * Ic);
          for (size_t sr = 0; sr < static_cast<size_t>(kSlots - 1) * kM; ++sr)
            for (int j = 0; j < Ic; ++j) hdev[c][sr * Ic + j] = static_cast<float>(hb[sr * d.HW + j]);
        }
      };
      // h of the routed slots vs ref_q8's h: NMSE over every computed (slot, row)
      auto check_h = [&](const char *what) {
        double num = 0, den = 0;
        for (int u = 0; u < kSlots - 1; ++u)
          for (int r = 0; r < rows; ++r) {
            if (!(mask[u] >> r & 1u)) continue;
            for (int c = 0; c < 2; ++c)
              for (int j = 0; j < Ic; ++j) {
                const double hr = href[u % 2][static_cast<size_t>(r) * 2 * Ic + c * Ic + j];
                const double df = hdev[c][(static_cast<size_t>(u) * kM + r) * Ic + j] - hr;
                num += df * df, den += hr * hr;
              }
          }
        const double nm = den > 0 ? num / den : num;
        CHECK(nm <= kBoundH && std::isfinite(nm), "layer %d rows %d %s: h vs the int8-activation reference's h NMSE %.3g > %.0e", layer, rows, what, nm, kBoundH);
        return nm;
      };
      // down of slots 0 and 1 (both experts) vs a reference from the device's own h (int8 in groups of 32, as iq_quant)
      auto check_down = [&](const std::vector<float> &part) {
        double num = 0, den = 0;
        std::vector<float> hq(2 * Ic);
        for (int u = 0; u < 2; ++u)
          for (int r = 0; r < rows; ++r) {
            if (!(mask[u] >> r & 1u)) continue;
            for (int c = 0; c < 2; ++c)
              std::copy_n(hdev[c].data() + (static_cast<size_t>(u) * kM + r) * Ic, Ic, hq.data() + c * Ic);
            quant_groups(hq.data(), 2 * Ic, 32);
            const float *p = part.data() + (static_cast<size_t>(u) * kM + r) * H;
            for (int n = 0; n < H; ++n) {
              const float *wr = wdq[u % 2].data() + static_cast<size_t>(n) * 2 * Ic;
              double a = 0;
              for (int kk = 0; kk < 2 * Ic; ++kk) a += static_cast<double>(hq[kk]) * wr[kk];
              const double df = p[n] - a;
              num += df * df, den += a * a;
            }
          }
        const double nm = den > 0 ? num / den : num;
        CHECK(nm <= kBoundDn && std::isfinite(nm), "layer %d rows %d: down vs a reference of the device's h NMSE %.3g > %.0e", layer, rows, nm, kBoundDn);
        return nm;
      };
      // a variant's y vs the default's y (the routed slots)
      auto check_var = [&](const std::vector<float> &part, const std::vector<float> &def, const char *what) {
        double num = 0, den = 0;
        for (int u = 0; u < kSlots - 1; ++u)
          for (int r = 0; r < rows; ++r) {
            if (!(mask[u] >> r & 1u)) continue;
            const size_t o = (static_cast<size_t>(u) * kM + r) * H;
            for (int n = 0; n < H; ++n) {
              const double df = static_cast<double>(part[o + n]) - def[o + n];
              num += df * df, den += static_cast<double>(def[o + n]) * def[o + n];
            }
          }
        const double nm = den > 0 ? num / den : num;
        CHECK(nm <= kBoundVar && std::isfinite(nm), "layer %d rows %d %s: y vs the default variant's y NMSE %.3g > %.0e", layer, rows, what, nm, kBoundVar);
        return nm;
      };
      auto score = [&](const std::vector<float> &part, const char *what) {
        double num = 0, den = 0, num8 = 0, den8 = 0;
        bool pool_ok = true;
        for (int u = 0; u < kSlots; ++u)
          for (int r = 0; r < rows; ++r) {
            if (!(mask[u] >> r & 1u)) continue;
            const float *p = part.data() + (static_cast<size_t>(u) * kM + r) * H;
            if (u == kSlots - 1) {
              for (int n = 0; n < H; ++n) pool_ok &= p[n] == 14.f;
              continue;
            }
            const float *y = yref[u % 2].data() + static_cast<size_t>(r) * H;
            const float *y8 = yq8[u % 2].data() + static_cast<size_t>(r) * H;
            for (int n = 0; n < H; ++n) {
              const double df = static_cast<double>(p[n]) - y[n], d8 = static_cast<double>(p[n]) - y8[n];
              num += df * df, den += static_cast<double>(y[n]) * y[n];
              num8 += d8 * d8, den8 += static_cast<double>(y8[n]) * y8[n];
            }
          }
        const double nmse = den > 0 ? num / den : num, nmse8 = den8 > 0 ? num8 / den8 : num8;
        CHECK(nmse8 <= kBoundQ8 && std::isfinite(nmse8), "layer %d rows %d %s: NMSE vs the int8-activation reference %.3g > %.0e", layer, rows, what, nmse8,
              kBoundQ8);
        CHECK(nmse <= kBound && std::isfinite(nmse), "layer %d rows %d %s: NMSE %.3g > %.0e", layer, rows, what, nmse, kBound);
        CHECK(pool_ok, "layer %d rows %d %s: the pool slot's partial changed", layer, rows, what);
        return std::pair<double, double>{nmse, nmse8};
      };
      std::vector<float> part, def;
      for (const auto &gc : gu_cfgs) {
        run(gc, {}, part);
        const std::string what = "gate_up " + cfg_name(gc);
        const auto e = score(part, what.c_str());
        const double nh = check_h(what.c_str());
        double nd = 0, nv = 0;
        if (def.empty()) nd = check_down(part), def = part;
        else nv = check_var(part, def, what.c_str());
        std::printf("  rows %2d  gate_up %-11s down default    NMSE %.3g (vs int8-act ref %.3g; h %.3g, down from the device's h %.3g, vs default %.3g)\n", rows,
                    cfg_name(gc).c_str(), e.first, e.second, nh, nd, nv);
      }
      for (size_t i = 1; i < dn_cfgs.size(); ++i) {
        run({}, dn_cfgs[i], part);
        const std::string what = "down " + cfg_name(dn_cfgs[i]);
        const auto e = score(part, what.c_str());
        const double nv = check_var(part, def, what.c_str());
        std::printf("  rows %2d  gate_up default    down %-11s NMSE %.3g (vs int8-act ref %.3g; vs default %.3g)\n", rows, cfg_name(dn_cfgs[i]).c_str(), e.first,
                    e.second, nv);
      }
      {  // XEN_IQ_PREQ=0: the work-items quantise x and h themselves; the same rule, so the same bits as the default
        setenv("XEN_IQ_PREQ", "0", 1);
        run({}, {}, part);
        unsetenv("XEN_IQ_PREQ");
        const auto e = score(part, "XEN_IQ_PREQ=0");
        const double nv = check_var(part, def, "XEN_IQ_PREQ=0");
        std::printf("  rows %2d  XEN_IQ_PREQ=0 (work-items quantise)  NMSE %.3g (vs int8-act ref %.3g; vs default %.3g)\n", rows, e.first, e.second, nv);
      }
      // The four switched launch forms (XEN_IQ_ROW2, XEN_IQ_GRID6, XEN_IQ_HPQ, 16 down groups), one at a time and
      // together, against the forms before them: per card, the whole h buffer (the h rows with their pre-quantised
      // records) and the whole partial buffer from the same fill, bit for bit. The hot list = slots 0..6 (slot 7 is the
      // pool's). At 1 row the grid has 6 work-group rows, so slot 6 runs as work-group 0's second slot. The masks hold
      // 2 rows at 4 rows (slots 2 and 5), and 21 or 22 rows at 32 rows (last passes of 1 and of 2 rows).
      {
        const size_t hb = d.h_elems * sizeof(bf16), pb = d.p_elems * 4;
        auto raw = [&](bool row2, bool grid6, bool hpq, int groups, std::vector<uint8_t> &out) {
          setenv("XEN_IQ_ROW2", row2 ? "1" : "0", 1), setenv("XEN_IQ_GRID6", grid6 ? "1" : "0", 1), setenv("XEN_IQ_HPQ", hpq ? "1" : "0", 1);
          k::IqConfig gc, dc;
          gc.hot = dc.hot = 1, dc.groups = groups;
          out.assign(2 * (hb + pb), 0);
          for (int c = 0; c < 2; ++c) {
            rt.hot_n = 0;
            for (int u = 0; u < kSlots; ++u) {
              rt.blob[u] = u == kSlots - 1 ? nullptr : blob[c][u % 2];
              if (rt.blob[u]) rt.hot[rt.hot_n++] = static_cast<int16_t>(u);
            }
            q.memcpy(d.sc.route, &rt, sizeof rt).wait();
            q.fill(d.sc.partial, 7.f, d.p_elems).wait();
            q.memset(d.sc.h, 0, hb).wait();
            k::moe_iq_gate_up(q, s, kM, rows, d.x, w, d.sc, kSlots, gc);
            k::moe_iq_down(q, s, kM, rows, w, d.sc, kSlots, dc);
            q.wait();
            q.memcpy(out.data() + c * (hb + pb), d.sc.h, hb).wait();
            q.memcpy(out.data() + c * (hb + pb) + hb, d.sc.partial, pb).wait();
          }
          unsetenv("XEN_IQ_ROW2"), unsetenv("XEN_IQ_GRID6"), unsetenv("XEN_IQ_HPQ");
        };
        struct Form {
          const char *name;
          bool row2, grid6, hpq;
          int groups;
        };
        const Form forms[5] = {{"XEN_IQ_ROW2", true, false, false, 4},
                               {"XEN_IQ_GRID6", false, true, false, 4},
                               {"XEN_IQ_HPQ", false, false, true, 4},
                               {"16 down groups", false, false, false, 16},
                               {"all four", true, true, true, 16}};
        std::vector<uint8_t> old, now;
        raw(false, false, false, 4, old);
        for (const Form &f : forms) {
          raw(f.row2, f.grid6, f.hpq, f.groups, now);
          size_t bad_h = 0, bad_p = 0;
          for (size_t i = 0; i < old.size(); ++i) (i % (hb + pb) < hb ? bad_h : bad_p) += old[i] != now[i];
          CHECK(bad_h == 0 && bad_p == 0, "layer %d rows %d %s: %zu bytes of h (with its records) and %zu bytes of the partials differ from the forms before",
                layer, rows, f.name, bad_h, bad_p);
          std::printf("  rows %2d  %-14s vs the forms before: %zu of %zu h bytes (with the records), %zu of %zu partial bytes differ\n", rows, f.name, bad_h,
                      2 * hb, bad_p, 2 * pb);
        }
      }
    }
    // Passes by live row count (moe_iq.cpp: a pass with one live row runs the 1-row pass, not the padded 4-row one).
    // Steps of M = 1..4 rows (shape 4) and M = 31..32 rows (shape 32), 7 routed slots over the 2 experts, two mask sets:
    // `single` (one row per slot; shape 32: rows M - 1 down, so the mask's high bits) and `shared` (shape 4: 2..M rows
    // per slot at M >= 2; shape 32: M, 29, 5, 2 and 6 rows - 29 and 5 end in a pass of one row after 4-row passes, 6 in
    // a pass of two rows, and 2 rows are one 2-row pass: XEN_IQ_ROW2).
    // Every computed (slot, row), per card, against the 1-row step of that x row (the 1-row kernel), gate/up and down
    // apart: h bit for bit; then down runs on the 1-row step's h (a gate/up difference cannot reach it) and its partial
    // bit for bit. Each part prints the values whose bits differ and the largest |difference|, so a card run tells a
    // wrong row (large) from a rounding difference (1 ulp). The two cards' sum vs the references.
    // That down runs with XEN_IQ_HPQ=0: it quantises the h it is given (gate_up's own records are of its own h).
    for (const int kM : {4, 32}) {
      constexpr int kLive = kSlots - 1;
      struct Diff {
        long bad = 0, n = 0;
        double max = 0;
        void add(bool differs, double a, double b) {
          ++n, bad += differs;
          if (differs) max = std::max(max, std::fabs(a - b));
        }
      };
      Dev d(q, s, kM);
      const size_t slot_p = static_cast<size_t>(kM) * H, slot_h = static_cast<size_t>(kM) * d.HW;
      auto route = [&](int c, const uint32_t *mask) {
        k::MoeRoute rt{};
        rt.count = kLive;
        for (int u = 0; u < kLive; ++u) rt.mask[u] = mask[u], rt.expert[u] = exps[u % 2], rt.blob[u] = blob[c][u % 2];
        q.memcpy(d.sc.route, &rt, sizeof rt).wait();
      };
      std::vector<float> part(kLive * slot_p);
      std::vector<bf16> h(kLive * slot_h);
      // the 1-row steps: x row r alone, every slot (its row 0); [card][r], slot u at u x H (partial) and u x Ic (h)
      std::vector<float> one_p[2][kXRows];
      std::vector<bf16> one_h[2][kXRows];
      const uint32_t row0[kLive] = {1, 1, 1, 1, 1, 1, 1};
      for (int r = 0; r < kM; ++r) {
        set_x(d, std::vector<float>(x.begin() + static_cast<std::ptrdiff_t>(r) * H, x.begin() + static_cast<std::ptrdiff_t>(r + 1) * H), 1);
        for (int c = 0; c < 2; ++c) {
          route(c, row0);
          k::moe_iq_gate_up(q, s, kM, 1, d.x, w, d.sc, kLive);
          k::moe_iq_down(q, s, kM, 1, w, d.sc, kLive);
          q.wait();
          q.memcpy(part.data(), d.sc.partial, part.size() * 4).wait();
          q.memcpy(h.data(), d.sc.h, h.size() * sizeof(bf16)).wait();
          one_p[c][r].resize(static_cast<size_t>(kLive) * H), one_h[c][r].resize(static_cast<size_t>(kLive) * Ic);
          for (size_t u = 0; u < kLive; ++u) {
            std::copy_n(part.data() + u * slot_p, H, one_p[c][r].data() + u * H);
            std::copy_n(h.data() + u * slot_h, Ic, one_h[c][r].data() + u * Ic);
          }
        }
      }
      auto single_mask = [&](int u, int M) { return 1u << (kM == 4 ? u % M : M - 1 - u * 5 % M); };
      auto shared_mask = [&](int u, int M) {
        const uint32_t full = M == 32 ? ~0u : (1u << M) - 1u;
        if (kM == 32) {
          if (u % 4 == 0) return full;  // every row
          if (u == 6) return 1u | 1u << 4 | 1u << 7 | 1u << 13 | 1u << 22 | 1u << (M - 1);  // 6 rows
          if (u % 4 == 1) return full & ~(1u << 1 | 1u << 9 | (M == 32 ? 1u << 17 : 0u));  // 29 rows
          if (u % 4 == 2) return 1u | 1u << 7 | 1u << 13 | 1u << 22 | 1u << (M - 1);  // 5 rows
          return 1u << 3 | 1u << (M - 2);  // 2 rows
        }
        if (M < 3 || u % 3 == 0) return full;  // every row
        if (u % 3 == 1) return full & ~(1u << (u % M));  // M - 1 rows
        return 3u << (u % (M - 1));  // 2 rows
      };
      for (const int M : kM == 4 ? std::vector<int>{1, 2, 3, 4} : std::vector<int>{31, 32}) {
        set_x(d, x, M);
        for (int set = 0; set < 2; ++set) {
          uint32_t mask[kLive];
          for (int u = 0; u < kLive; ++u) mask[u] = set == 0 ? single_mask(u, M) : shared_mask(u, M);
          Diff gu, dn;
          std::vector<float> parts[2];
          for (int c = 0; c < 2; ++c) {
            route(c, mask);
            k::moe_iq_gate_up(q, s, kM, M, d.x, w, d.sc, kLive);
            q.wait();
            q.memcpy(h.data(), d.sc.h, h.size() * sizeof(bf16)).wait();
            for (size_t u = 0; u < kLive; ++u)
              for (int r = 0; r < M; ++r) {
                if (!(mask[u] >> r & 1u)) continue;
                bf16 *hr = h.data() + u * slot_h + static_cast<size_t>(r) * d.HW;
                const bf16 *h1 = one_h[c][r].data() + u * Ic;
                for (int j = 0; j < Ic; ++j) gu.add(std::memcmp(hr + j, h1 + j, sizeof(bf16)) != 0, static_cast<float>(hr[j]), static_cast<float>(h1[j]));
                std::copy_n(h1, Ic, hr);
              }
            q.memcpy(d.sc.h, h.data(), h.size() * sizeof(bf16)).wait();  // down's input: the 1-row steps' h
            setenv("XEN_IQ_HPQ", "0", 1);
            k::moe_iq_down(q, s, kM, M, w, d.sc, kLive);
            unsetenv("XEN_IQ_HPQ");
            q.wait();
            parts[c].resize(part.size());
            q.memcpy(parts[c].data(), d.sc.partial, part.size() * 4).wait();
            for (size_t u = 0; u < kLive; ++u)
              for (int r = 0; r < M; ++r) {
                if (!(mask[u] >> r & 1u)) continue;
                const float *pr = parts[c].data() + u * slot_p + static_cast<size_t>(r) * H, *p1 = one_p[c][r].data() + u * H;
                for (int n = 0; n < H; ++n) dn.add(std::memcmp(pr + n, p1 + n, 4) != 0, pr[n], p1[n]);
              }
          }
          double num = 0, den = 0, num8 = 0, den8 = 0;
          for (size_t u = 0; u < kLive; ++u)
            for (int r = 0; r < M; ++r) {
              if (!(mask[u] >> r & 1u)) continue;
              const size_t op = u * slot_p + static_cast<size_t>(r) * H;
              const float *y = yref[u % 2].data() + static_cast<size_t>(r) * H, *y8 = yq8[u % 2].data() + static_cast<size_t>(r) * H;
              for (int n = 0; n < H; ++n) {
                const double p = static_cast<double>(parts[0][op + n]) + parts[1][op + n];
                num += (p - y[n]) * (p - y[n]), den += static_cast<double>(y[n]) * y[n];
                num8 += (p - y8[n]) * (p - y8[n]), den8 += static_cast<double>(y8[n]) * y8[n];
              }
            }
          const double nmse = den > 0 ? num / den : num, nmse8 = den8 > 0 ? num8 / den8 : num8;
          const char *what = set == 0 ? "single" : "shared";
          CHECK(gu.bad == 0, "layer %d shape %d rows %d %s masks: gate/up, %ld of %ld h values differ from the 1-row step's bits (max |diff| %.3g)", layer, kM,
                M, what, gu.bad, gu.n, gu.max);
          CHECK(dn.bad == 0, "layer %d shape %d rows %d %s masks: down, %ld of %ld partial values differ from the 1-row step's bits (max |diff| %.3g)", layer,
                kM, M, what, dn.bad, dn.n, dn.max);
          CHECK(nmse8 <= kBoundQ8 && std::isfinite(nmse8), "layer %d shape %d rows %d %s masks: NMSE vs the int8-activation reference %.3g > %.0e", layer, kM, M,
                what, nmse8, kBoundQ8);
          CHECK(nmse <= kBound && std::isfinite(nmse), "layer %d shape %d rows %d %s masks: NMSE %.3g > %.0e", layer, kM, M, what, nmse, kBound);
          std::printf("  shape %2d rows %2d  %s masks  vs the 1-row step's bits: gate/up %ld of %ld values differ, max |diff| %.3g; down %ld of %ld, max |diff| "
                      "%.3g;  NMSE %.3g (vs int8-act ref %.3g)\n",
                      kM, M, what, gu.bad, gu.n, gu.max, dn.bad, dn.n, dn.max, nmse, nmse8);
        }
      }
    }
    // moe_rows' list paths (moe_iq_rows_*), x rows by the row map. y (bf16, one per card) summed over the cards vs
    // moe_iq_ref. Three passes:
    // - dp4a (XEN_IQ_ROWS=dp4a, int8 activations as moe_decode), segments of <= 16 rows: expert 0 rows 0-15 and 16-31;
    //   expert 1 the odd rows (16) and rows 2, 7, 11, 20, 29; an expert of the other pass (null blob).
    // - DPAS (the default, bf16 activations) on the same segments (a work-group per segment).
    // - DPAS on blocks of <= 32 rows (MoeRowsScratch blk): expert 0 rows 0-31; expert 1 the odd rows and rows 2, 7, 11,
    //   20, 29 (21 rows); the null-blob expert.
    {
      struct Seg {
        int e;
        std::vector<int> rows;
      };
      Seg a{0, {}}, b{0, {}}, c{1, {}}, d{1, {2, 7, 11, 20, 29}}, z{2, {0, 1, 2}}, ab{0, {}}, cd{1, {}};
      for (int r = 0; r < 16; ++r) a.rows.push_back(r), b.rows.push_back(16 + r), c.rows.push_back(2 * r + 1);
      for (int r = 0; r < 32; ++r) ab.rows.push_back(r);
      cd.rows = c.rows, cd.rows.insert(cd.rows.end(), d.rows.begin(), d.rows.end());
      const std::vector<Seg> segs = {a, b, c, d, z}, blks = {ab, cd, z};
      Dev d32(q, s, 32);
      set_x(d32, x, kXRows);
      const uint8_t **tab = sycl::malloc_device<const uint8_t *>(3, q);
      auto pass = [&](const std::vector<Seg> &lst, bool blocks, bool dp4a, const char *what) {
        std::vector<int32_t> ent, rowmap;
        for (const Seg &g : lst) {
          ent.insert(ent.end(), {g.e, static_cast<int32_t>(rowmap.size()), static_cast<int32_t>(g.rows.size()), 0});
          rowmap.insert(rowmap.end(), g.rows.begin(), g.rows.end());
        }
        const int npos = static_cast<int>(rowmap.size()), max_lst = static_cast<int>(lst.size()) + 3;
        std::vector<int32_t> lstn(16, 0);
        lstn[0] = static_cast<int32_t>(lst.size());
        k::MoeRowsScratch rs;
        rs.seg = sycl::malloc_device<int32_t>(static_cast<size_t>(max_lst) * 4, q);
        rs.seg_n = sycl::malloc_device<int32_t>(16, q);
        rs.row = sycl::malloc_device<int32_t>(npos, q);
        rs.h = sycl::malloc_device<bf16>(static_cast<size_t>(npos) * Ic, q);
        rs.y = sycl::malloc_device<bf16>(static_cast<size_t>(npos) * H, q);
        q.memcpy(rs.seg, ent.data(), ent.size() * 4).wait();
        q.memcpy(rs.seg_n, lstn.data(), 64).wait();
        q.memcpy(rs.row, rowmap.data(), rowmap.size() * 4).wait();
        if (blocks) rs.blk = rs.seg, rs.blk_n = rs.seg_n;  // the same entries as the block list
        if (dp4a) setenv("XEN_IQ_ROWS", "dp4a", 1);
        std::vector<float> ysum(static_cast<size_t>(npos) * H, 0.f);
        std::vector<bf16> yb(static_cast<size_t>(npos) * H);
        for (int cc = 0; cc < 2; ++cc) {
          const uint8_t *t[3] = {blob[cc][0], blob[cc][1], nullptr};
          q.memcpy(tab, t, sizeof t).wait();
          k::MoeWeights wl = w;
          wl.blobs = tab;
          q.fill(rs.y, bf16(7.f), static_cast<size_t>(npos) * H).wait();
          k::moe_iq_rows_gate_up(q, s, max_lst, d32.x, wl, rs, blocks ? max_lst : 0);
          k::moe_iq_rows_down(q, s, max_lst, wl, rs, blocks ? max_lst : 0);
          q.wait();
          q.memcpy(yb.data(), rs.y, yb.size() * 2).wait();
          for (size_t i = 0; i < yb.size(); ++i) ysum[i] += static_cast<float>(yb[i]);
        }
        if (dp4a) unsetenv("XEN_IQ_ROWS");
        double num = 0, den = 0, num8 = 0, den8 = 0;
        bool skip_ok = true;
        int pos = 0;
        for (const Seg &g : lst)
          for (int r : g.rows) {
            const float *py = ysum.data() + static_cast<size_t>(pos++) * H;
            if (g.e == 2) {
              for (int n = 0; n < H; ++n) skip_ok &= py[n] == 14.f;
              continue;
            }
            const float *y = yref[g.e].data() + static_cast<size_t>(r) * H, *y8 = yq8[g.e].data() + static_cast<size_t>(r) * H;
            for (int n = 0; n < H; ++n) {
              const double df = static_cast<double>(py[n]) - y[n], d8 = static_cast<double>(py[n]) - y8[n];
              num += df * df, den += static_cast<double>(y[n]) * y[n];
              num8 += d8 * d8, den8 += static_cast<double>(y8[n]) * y8[n];
            }
          }
        const double nmse = den > 0 ? num / den : num, nmse8 = den8 > 0 ? num8 / den8 : num8;
        if (dp4a) {
          CHECK(nmse8 <= kBoundQ8L && std::isfinite(nmse8), "layer %d moe_rows %s: NMSE vs the int8-activation reference %.3g > %.0e", layer, what, nmse8,
                kBoundQ8L);
          CHECK(nmse <= kBound && std::isfinite(nmse), "layer %d moe_rows %s: NMSE %.3g > %.0e", layer, what, nmse, kBound);
        } else {
          CHECK(nmse <= kBoundDp && std::isfinite(nmse), "layer %d moe_rows %s: NMSE %.3g > %.0e", layer, what, nmse, kBoundDp);
        }
        CHECK(skip_ok, "layer %d moe_rows %s: the null-blob entry's y changed", layer, what);
        std::printf("  moe_rows %-22s (%zu entries, %d positions)  NMSE %.3g (vs int8-act ref %.3g)\n", what, lst.size(), npos, nmse, nmse8);
        sycl::free(rs.seg, q), sycl::free(rs.seg_n, q), sycl::free(rs.row, q), sycl::free(rs.h, q), sycl::free(rs.y, q);
      };
      pass(segs, false, true, "dp4a segments");
      pass(segs, false, false, "DPAS segments");
      pass(blks, true, false, "DPAS blocks");
      sycl::free(tab, q);
    }
    for (auto &bc : blob)
      for (auto *b : bc) sycl::free(b, q);
  }
  if (!any) {
    std::printf("[SKIP] moe-iq: no test data\n");
    return 0;
  }
  std::printf("%s: %d checks, %d failures\n", g_failures ? "FAIL" : "PASS", g_checks, g_failures);
  return g_failures ? 1 : 0;
}

// ---- the bench -----------------------------------------------------------------------------------------------------
double median(std::vector<double> v) {
  std::sort(v.begin(), v.end());
  return v.empty() ? 0 : v[v.size() / 2];
}

int run_bench(sycl::queue &q, const std::string &dir, int layer) {
  Expert ex[2];
  const std::vector<float> x = read_x(dir, layer);
  if (!load_expert(dir, layer, 0, ex[0]) || !load_expert(dir, layer, 200, ex[1]) || x.empty()) {
    std::printf("[SKIP] bench: no test data for layer %d\n", layer);
    return 0;
  }
  k::MoeShape s = glm_shape();
  k::MoeWeights w;
  w.iq = k::iq_tp_layout(H, I, 2, ex[0].gu, ex[0].dn);
  std::printf("bench layer %d: gate/up %s, down %s, card blob %zu bytes\n", layer, type_name(w.iq.gu), type_name(w.iq.dn), w.iq.bytes);
  // 2 sets x 32 distinct blobs (card 0's cut)
  constexpr int kSets = 2, kMaxSlots = 32;
  std::vector<uint8_t *> blobs;
  for (int i = 0; i < kSets * kMaxSlots; ++i) {
    const auto b = card_blob(ex[i % 2], w.iq, 0);
    blobs.push_back(sycl::malloc_device<uint8_t>(b.size(), q));
    q.memcpy(blobs.back(), b.data(), b.size()).wait();
  }
  struct Case {
    const char *name;
    int rows, slots;
  };
  const Case cases[3] = {{"1 row x 8 experts", 1, 8}, {"4 rows x 8 experts (all rows)", 4, 8}, {"4 rows x 32 experts (1 row each)", 4, 32}};
  const std::vector<k::IqConfig> gu_cfgs = {{}, {1, 1}, {2, 1}, {3, 1}, {1, 2}, {2, 2}, {3, 2}, {4, 2}, {5, 2}, {0, 0, 16}};
  const std::vector<k::IqConfig> dn_cfgs = {{}, {1, 1}, {3, 1}, {1, 2}, {5, 1}, {5, 2}, {0, 0, 0, 4}, {0, 0, 0, 0, 2}, {0, 0, 0, 0, 8}};
  const int iters = std::getenv("XEN_IQ_BENCH_ITERS") ? std::atoi(std::getenv("XEN_IQ_BENCH_ITERS")) : 100;
  // a launch's time from the start of its pre-quant launch (XEN_IQ_PREQ) to the end of its kernel
  auto span = [](const sycl::event &e0, const sycl::event &e1) {
    return static_cast<double>(e1.get_profiling_info<sycl::info::event_profiling::command_end>() -
                               e0.get_profiling_info<sycl::info::event_profiling::command_start>());
  };
  for (const Case &cs : cases) {
    const int kM = 4;
    Dev d(q, s, kM);
    set_x(d, x, cs.rows);
    k::MoeRoute rt[kSets];
    for (int set = 0; set < kSets; ++set) {
      rt[set] = k::MoeRoute{};
      rt[set].count = cs.slots;
      for (int u = 0; u < cs.slots; ++u) {
        rt[set].blob[u] = blobs[set * kMaxSlots + u];
        rt[set].mask[u] = cs.slots == 8 ? (1u << cs.rows) - 1u : 1u << (u / 8);
      }
    }
    k::MoeRoute *drt = sycl::malloc_device<k::MoeRoute>(kSets, q);
    q.memcpy(drt, rt, sizeof rt).wait();
    std::printf("%s:\n", cs.name);
    auto time = [&](const k::IqConfig &gc, const k::IqConfig &dc, double &tg, double &td) {
      std::vector<double> g, dn;
      for (int it = -10; it < iters; ++it) {
        k::MoeScratch sc = d.sc;
        sc.route = drt + (it & 1);
        sycl::event pg, pd;
        const sycl::event eg = k::moe_iq_gate_up(q, s, kM, cs.rows, d.x, w, sc, cs.slots, gc, &pg);
        sycl::event ed = k::moe_iq_down(q, s, kM, cs.rows, w, sc, cs.slots, dc, &pd);
        ed.wait();
        if (it >= 0) g.push_back(span(pg, eg)), dn.push_back(span(pd, ed));
      }
      tg = median(g) / 1e3, td = median(dn) / 1e3;
    };
    double tg0 = 0, td0 = 0;
    for (const auto &gc : gu_cfgs) {
      double tg, td;
      time(gc, {}, tg, td);
      if (gc.lookup == 0 && gc.rows == 0) tg0 = tg, td0 = td;
      std::printf("  gate_up %-11s %8.1f us   (down default %8.1f us)\n", cfg_name(gc).c_str(), tg, td);
    }
    for (size_t i = 1; i < dn_cfgs.size(); ++i) {
      double tg, td;
      time({}, dn_cfgs[i], tg, td);
      std::printf("  down    %-11s %8.1f us\n", cfg_name(dn_cfgs[i]).c_str(), td);
    }
    std::printf("  default gate_up + down: %.1f us (each with its pre-quant launch)\n", tg0 + td0);
    {
      setenv("XEN_IQ_PREQ", "0", 1);
      double tg, td;
      time({}, {}, tg, td);
      unsetenv("XEN_IQ_PREQ");
      std::printf("  XEN_IQ_PREQ=0 (work-items quantise): gate_up %.1f + down %.1f = %.1f us\n", tg, td, tg + td);
    }
    sycl::free(drt, q);
  }
  for (auto *b : blobs) sycl::free(b, q);
  return 0;
}


// ---- one card's TP2 half of a GLM MoE layer on one device (bench-decode, rows-check) -------------------------------
// cards = 1 with inter = 1024 (a TP2 card blob is bit-equal to a 1-card blob of half the inter), 288 distinct expert
// blobs (copies of the 2 test experts), bf16 router of random weights, int8 shared expert of 2048 columns.
struct HalfCard {
  sycl::queue &q;
  k::MoeShape s;
  k::MoeWeights w;
  std::vector<float> x;  // the layer's 32 test rows
  std::vector<void *> mem;
  static constexpr int E = 288, SI = 2048, Ih = I / 2;
  explicit HalfCard(sycl::queue &qq) : q(qq) {}
  ~HalfCard() {
    for (void *p : mem) sycl::free(p, q);
  }
  void *dev(size_t bytes) {
    void *p = sycl::malloc_device(std::max<size_t>(bytes, 64), q);
    mem.push_back(p);
    return p;
  }
  void *up(const void *src, size_t bytes) {
    void *p = dev(bytes);
    q.memcpy(p, src, bytes).wait();
    return p;
  }
  // false: no test data (prints [SKIP]); throws on a layout mismatch
  bool build(const std::string &dir, int layer, const char *tag) {
    Expert ex[2];
    x = read_x(dir, layer);
    if (!load_expert(dir, layer, 0, ex[0]) || !load_expert(dir, layer, 200, ex[1]) || x.empty()) {
      std::printf("[SKIP] %s: no test data for layer %d\n", tag, layer);
      return false;
    }
    s.hidden = H, s.inter = Ih, s.experts = E, s.topk = kTopk, s.shared_inter = SI;
    s.cards = 1, s.card = 0, s.tp = true, s.iq = true;
    s.route = k::MoeRouteMode::sigmoid_norm, s.route_scale = 2.5f, s.route_floor = 6.103515625e-5f, s.shared_gate = false;
    s.route_bias = true;
    w.iq = k::iq_tp_layout(H, Ih, 1, ex[0].gu, ex[0].dn);
    const k::IqBlobLayout l2 = k::iq_tp_layout(H, I, 2, ex[0].gu, ex[0].dn);
    if (l2.gate != w.iq.gate || l2.up != w.iq.up || l2.down != w.iq.down || l2.bytes != w.iq.bytes)
      throw std::runtime_error("the TP2 half layout differs from the 1-card layout");
    std::vector<const uint8_t *> table(E);
    for (int e = 0; e < E; ++e) {
      const auto b = card_blob(ex[e % 2], l2, 0);
      table[e] = static_cast<const uint8_t *>(up(b.data(), b.size()));
    }
    w.blobs = static_cast<const uint8_t *const *>(up(table.data(), E * sizeof(void *)));
    std::mt19937 rng(1234);
    std::normal_distribution<float> nd(0.f, 0.02f);
    std::vector<uint16_t> rbits(static_cast<size_t>(E) * H);
    for (auto &v : rbits) {
      const bf16 b(nd(rng));
      std::memcpy(&v, &b, 2);
    }
    std::vector<uint16_t> rp(k::dense_packed_elems(E, H));
    k::pack_dense_bf16(rbits.data(), E, H, rp.data());
    w.router = k::DenseWeights{up(rp.data(), rp.size() * 2), nullptr, k::DenseKind::bf16, E, H};
    std::uniform_real_distribution<float> ub(0.f, 0.05f);  // the selection bias (GLM's exp_probs_b)
    std::vector<float> bias(E);
    for (auto &v : bias) v = ub(rng);
    w.route_bias = static_cast<const float *>(up(bias.data(), E * 4));
    auto i8 = [&](int n, int kk) {
      std::uniform_int_distribution<int> uc(-127, 127);
      std::vector<int8_t> codes(static_cast<size_t>(n) * kk), packed(k::dense_packed_elems(n, kk));
      for (auto &v : codes) v = static_cast<int8_t>(uc(rng));
      k::pack_dense_i8(codes.data(), n, kk, packed.data());
      std::vector<float> sc(n, 0.0006f);
      return k::DenseWeights{up(packed.data(), packed.size()), static_cast<const float *>(up(sc.data(), sc.size() * 4)), k::DenseKind::i8, n, kk};
    };
    w.shared_gu = i8(2 * SI, H);
    w.shared_down = i8(H, SI);
    return true;
  }
  // m bf16 rows on the device: the 32 test rows first, then test rows plus noise (distinct routes)
  bf16 *rows_x(int m) {
    std::vector<bf16> xb(static_cast<size_t>(m) * H);
    std::mt19937 rng(77);
    std::normal_distribution<float> nd(0.f, 1.f);
    for (int r = 0; r < m; ++r) {
      const float *xr = x.data() + static_cast<size_t>(r % kXRows) * H;
      double ss = 0;
      for (int i = 0; i < H; ++i) ss += static_cast<double>(xr[i]) * xr[i];
      const float sd = r < kXRows ? 0.f : 0.5f * static_cast<float>(std::sqrt(ss / H));
      for (int i = 0; i < H; ++i) xb[static_cast<size_t>(r) * H + i] = bf16(xr[i] + sd * nd(rng));
    }
    return static_cast<bf16 *>(up(xb.data(), xb.size() * 2));
  }
  k::MoeScratch decode_scratch() {
    k::MoeScratch sc;
    sc.logits = static_cast<float *>(dev(static_cast<size_t>(kXRows) * E * 4));
    sc.route = static_cast<k::MoeRoute *>(dev(sizeof(k::MoeRoute)));
    sc.h = static_cast<bf16 *>(dev(k::moe_h_elems(s) * 2));
    sc.partial = static_cast<float *>(dev(k::moe_partial_elems(s) * 4));
    return sc;
  }
  // moe_rows' scratch for m rows: the W4A16-free IQ path reads no xq / xs / hq / hs / xr / blk
  k::MoeRowsScratch rows_scratch(int m) {
    const auto z = k::moe_rows_sizes(s, m, w.router.n);
    k::MoeRowsScratch rs;
    rs.logits = static_cast<float *>(dev(z.logits * 4));
    rs.ids = static_cast<int32_t *>(dev(z.ids * 4));
    rs.topw = static_cast<float *>(dev(z.ids * 4));
    rs.sg = static_cast<float *>(dev(z.sg * 4));
    rs.slot = static_cast<int32_t *>(dev(z.ids * 4));
    rs.row = static_cast<int32_t *>(dev(z.row * 4));
    rs.seg = static_cast<int32_t *>(dev(z.seg * 4));
    rs.seg_n = static_cast<int32_t *>(dev(64));
    rs.blk = static_cast<int32_t *>(dev(std::max<size_t>(z.blk * 4, 64)));  // the block list (moe_rows' DPAS path: blocks of <= 32 rows)
    rs.blk_n = static_cast<int32_t *>(dev(64));
    rs.h = static_cast<bf16 *>(dev(z.h * 2));
    rs.y = static_cast<k::moe_bf16 *>(dev(z.y * 2));
    rs.sgu = static_cast<float *>(dev(z.sgu * 4));
    rs.sh = static_cast<bf16 *>(dev(z.sh * 2));
    rs.sy = static_cast<float *>(dev(z.sy * 4));
    return rs;
  }
};

double ev_t0(const sycl::event &e) { return static_cast<double>(e.get_profiling_info<sycl::info::event_profiling::command_start>()); }
double ev_t1(const sycl::event &e) { return static_cast<double>(e.get_profiling_info<sycl::info::event_profiling::command_end>()); }
int bench_iters() { return std::getenv("XEN_IQ_BENCH_ITERS") ? std::atoi(std::getenv("XEN_IQ_BENCH_ITERS")) : 100; }

// ---- the whole moe_decode (one card's TP2 half) --------------------------------------------------------------------
int run_bench_decode(sycl::queue &q, const std::string &dir, int layer) {
  HalfCard hc(q);
  if (!hc.build(dir, layer, "bench-decode")) return 0;
  k::MoeScratch sc = hc.decode_scratch();
  bf16 *dx = hc.rows_x(kXRows);
  bf16 *out = static_cast<bf16 *>(hc.dev(static_cast<size_t>(kXRows) * H * 2));
  const int iters = bench_iters();
  std::printf("bench-decode layer %d: one card's TP2 half (cards 1, inter %d), 288 blobs, shared %d, local combine\n", layer, HalfCard::Ih, HalfCard::SI);
  for (int rows : {1, 4}) {
    std::vector<double> span, router, route, comb, rgu, sgu, rdn, sdn;
    for (int it = -10; it < iters; ++it) {
      // a different x row each step, so the route changes
      const bf16 *xi = dx + static_cast<size_t>((it + 10) % (kXRows - rows + 1)) * H;
      const k::MoeEvents e = k::moe_decode(q, hc.s, rows, xi, hc.w, sc, nullptr, 0, out, 0, 0, nullptr);
      q.wait();
      if (it < 0) continue;
      span.push_back(ev_t1(e.combine) - ev_t0(e.router));
      router.push_back(ev_t1(e.router) - ev_t0(e.router));
      route.push_back(ev_t1(e.route) - ev_t0(e.route));
      comb.push_back(ev_t1(e.combine) - ev_t0(e.combine));
      // iq: e.gate_up / e.down are the shared slot's launches; the routed IQ launches (with their pre-quant) run before each
      rgu.push_back(ev_t0(e.gate_up) - ev_t1(e.route));
      sgu.push_back(ev_t1(e.gate_up) - ev_t0(e.gate_up));
      rdn.push_back(ev_t0(e.down) - ev_t1(e.gate_up));
      sdn.push_back(ev_t1(e.down) - ev_t0(e.down));
    }
    std::printf("  rows %d: span %.1f us (router %.1f, route %.1f, combine %.1f; medians)\n", rows, median(span) / 1e3, median(router) / 1e3,
                median(route) / 1e3, median(comb) / 1e3);
    std::printf("          routed gate_up %.1f, shared gate_up %.1f, routed down %.1f, shared down %.1f (routed: with pre-quant and gaps)\n",
                median(rgu) / 1e3, median(sgu) / 1e3, median(rdn) / 1e3, median(sdn) / 1e3);
  }
  return 0;
}

// ---- moe_rows with iq (the prompt path) vs moe_decode, and its timing ----------------------------------------------
int run_rows_check(sycl::queue &q, const std::string &dir, int layer) {
  HalfCard hc(q);
  if (!hc.build(dir, layer, "rows-check")) return 0;
  hc.s.act_clamp = kClamp;
  constexpr int M = 64, K = kTopk;
  bf16 *dx = hc.rows_x(M);
  bf16 *odec = static_cast<bf16 *>(hc.dev(static_cast<size_t>(M) * H * 2));
  bf16 *orow = static_cast<bf16 *>(hc.dev(static_cast<size_t>(M) * H * 2));
  {
    // moe_decode in steps of 32 rows; its route record per step
    k::MoeScratch sc = hc.decode_scratch();
    std::vector<int32_t> dids(static_cast<size_t>(M) * K), rids(dids.size());
    std::vector<float> rtw(dids.size());
    for (int r0 = 0; r0 < M; r0 += kXRows) {
      k::moe_decode(q, hc.s, kXRows, dx + static_cast<size_t>(r0) * H, hc.w, sc, nullptr, 0, odec + static_cast<size_t>(r0) * H, 0, 0, nullptr);
      k::MoeRoute rt;
      q.memcpy(&rt, sc.route, sizeof rt).wait();
      for (int r = 0; r < kXRows; ++r)
        for (int j = 0; j < K; ++j) {
          dids[static_cast<size_t>(r0 + r) * K + j] = rt.ids[r][j];
        }
    }
    const k::MoeRowsScratch rs = hc.rows_scratch(M);
    setenv("XEN_IQ_ROWS", "dp4a", 1);  // first the dp4a path: the decode path's kernels and int8 rounding
    k::moe_rows(q, hc.s, M, dx, hc.w, rs, nullptr, 0, orow);
    q.wait();
    unsetenv("XEN_IQ_ROWS");
    q.memcpy(rids.data(), rs.ids, rids.size() * 4);
    q.memcpy(rtw.data(), rs.topw, rtw.size() * 4).wait();
    // moe_rows' topk vs the decode route launch on moe_rows' own logits (the two routers' GEMMs sum in another
    // order, so only the same logits give a bit-for-bit compare): ids and weights bit for bit
    std::vector<int32_t> lids(dids.size());
    std::vector<float> ltw(dids.size());
    for (int r0 = 0; r0 < M; r0 += kXRows) {
      k::moe_route(q, hc.s, kXRows, rs.logits + static_cast<size_t>(r0) * hc.w.router.n, hc.w.router.n, hc.w.blobs, sc.route, hc.w.route_bias);
      k::MoeRoute rt;
      q.memcpy(&rt, sc.route, sizeof rt).wait();
      for (int r = 0; r < kXRows; ++r)
        for (int j = 0; j < K; ++j) {
          lids[static_cast<size_t>(r0 + r) * K + j] = rt.ids[r][j];
          ltw[static_cast<size_t>(r0 + r) * K + j] = rt.topw[r][j];
        }
    }
    int id_diff = 0, dec_diff = 0, tw_diff = 0;
    for (size_t i = 0; i < rids.size(); ++i) {
      id_diff += rids[i] != lids[i];
      tw_diff += std::memcmp(&rtw[i], &ltw[i], 4) != 0;
      dec_diff += rids[i] != dids[i];
    }
    CHECK(id_diff == 0 && tw_diff == 0, "rows-check L%d: moe_rows' topk vs moe_route on the same logits: %d ids, %d weights differ (of %d)", layer,
          id_diff, tw_diff, M * K);
    auto rd = [&](const bf16 *p) {
      std::vector<bf16> v(static_cast<size_t>(M) * H);
      q.memcpy(v.data(), p, v.size() * 2).wait();
      return v;
    };
    auto nmse_bf = [](const std::vector<bf16> &a, const std::vector<bf16> &b) {
      double num = 0, den = 0;
      for (size_t i = 0; i < a.size(); ++i) {
        const double d = static_cast<double>(a[i]) - static_cast<double>(b[i]);
        num += d * d, den += static_cast<double>(b[i]) * static_cast<double>(b[i]);
      }
      return den > 0 ? num / den : 1.0;
    };
    const std::vector<bf16> ydec = rd(odec), y8 = rd(orow);
    const double nmse = nmse_bf(y8, ydec);
    std::printf("rows-check layer %d: moe_rows dp4a (%d rows) vs moe_decode (2 x 32 rows): NMSE %.3g; route vs moe_route: %d ids, %d weights differ; "
                "ids vs moe_decode's own logits: %d differ (info)\n",
                layer, M, nmse, id_diff, tw_diff, dec_diff);
    CHECK(nmse <= kBoundRows, "rows-check L%d: dp4a NMSE %.3g > %.0e", layer, nmse, kBoundRows);  // the same kernels and int8 rounding
    // the DPAS path (the default; bf16 activations): blocks of <= 32 rows, then segments of <= 16 (bit for bit the same)
    k::moe_rows(q, hc.s, M, dx, hc.w, rs, nullptr, 0, orow);
    const std::vector<bf16> yb = rd(orow);
    k::MoeRowsScratch rs2 = rs;
    rs2.blk = nullptr, rs2.blk_n = nullptr;
    k::moe_rows(q, hc.s, M, dx, hc.w, rs2, nullptr, 0, orow);
    const std::vector<bf16> ys = rd(orow);
    int bs_diff = 0;
    for (size_t i = 0; i < yb.size(); ++i) bs_diff += std::memcmp(&yb[i], &ys[i], 2) != 0;
    const double nd = nmse_bf(yb, ydec), n8 = nmse_bf(yb, y8);
    std::printf("rows-check layer %d: moe_rows DPAS vs moe_decode NMSE %.3g, vs moe_rows dp4a %.3g; blocks vs segments: %d of %zu differ\n", layer, nd, n8,
                bs_diff, yb.size());
    CHECK(nd <= kBound && std::isfinite(nd), "rows-check L%d: DPAS vs moe_decode NMSE %.3g > %.0e", layer, nd, kBound);  // the decode's int8 rounding
    CHECK(bs_diff == 0, "rows-check L%d: DPAS blocks vs segments: %d values differ", layer, bs_diff);
  }
  // timing (no checks): the GPU span from the router's start to the combine's end
  const int iters = std::max(3, bench_iters() / 10);
  for (int mode = 0; mode < 3; ++mode)  // DPAS blocks (the default), DPAS segments, dp4a
  for (int m : {512, 4096}) {
    bf16 *xm = hc.rows_x(m);
    bf16 *om = static_cast<bf16 *>(hc.dev(static_cast<size_t>(m) * H * 2));
    k::MoeRowsScratch rs = hc.rows_scratch(m);
    if (mode > 0) rs.blk = nullptr, rs.blk_n = nullptr;
    if (mode == 2) setenv("XEN_IQ_ROWS", "dp4a", 1);
    std::vector<double> span, gu, dn;
    for (int it = -2; it < iters; ++it) {
      const k::MoeEvents e = k::moe_rows(q, hc.s, m, xm, hc.w, rs, nullptr, 0, om);
      q.wait();
      if (it < 0) continue;
      span.push_back(ev_t1(e.combine) - ev_t0(e.router));
      gu.push_back(ev_t1(e.gate_up) - ev_t0(e.gate_up));
      dn.push_back(ev_t1(e.down) - ev_t0(e.down));
    }
    unsetenv("XEN_IQ_ROWS");
    std::printf("  moe_rows %-14s %4d rows: span %.2f ms (iq gate_up %.2f, down %.2f; medians of %d), %.1f us per row\n",
                mode == 0 ? "DPAS blocks" : mode == 1 ? "DPAS segments" : "dp4a", m, median(span) / 1e6, median(gu) / 1e6, median(dn) / 1e6, iters,
                median(span) / 1e3 / m);
  }
  std::printf("%s: %d checks, %d failures\n", g_failures ? "FAIL" : "PASS", g_checks, g_failures);
  return g_failures ? 1 : 0;
}

// ---- moe_rows_picks: a prompt group's routed experts and shared expert from given picks -----------------------------
// The device's free VRAM in GiB (ZES_ENABLE_SYSMAN=1; -1 = unknown). The picks runs may share the card with other
// loads: each stops before it starts when it would leave less than 3 GiB free.
double free_gib(sycl::queue &q) {
  const sycl::device d = q.get_device();
  if (!d.has(sycl::aspect::ext_intel_free_memory)) return -1;
  return static_cast<double>(d.get_info<sycl::ext::intel::info::device::free_memory>()) / 1073741824.0;
}
bool vram_ok(sycl::queue &q, const char *tag, double need_gib) {
  const double f = free_gib(q);
  std::printf("%s: free VRAM %.2f GiB (needs %.1f GiB + 3 GiB left free)\n", tag, f, need_gib);
  if (f >= 0 && f < need_gib + 3.0) {
    std::printf("[STOP] %s: too little free VRAM; nothing run\n", tag);
    return false;
  }
  return true;
}
// Device scratch of moe_rows for p rows (the picks call reads slot, row, seg, blk, h, y, sgu, sh, sy).
struct PicksScratch {
  sycl::queue &q;
  std::vector<void *> mem;
  k::MoeRowsScratch rs;
  // m > 0: also the expert passes' list of m rows (pk_slot, pk_row, pk_eo)
  PicksScratch(sycl::queue &qq, const k::MoeShape &s, int p, int m = 0) : q(qq) {
    const auto z = k::moe_rows_sizes(s, p, s.experts);
    auto dev = [&](size_t bytes) {
      void *v = sycl::malloc_device(std::max<size_t>(bytes, 64), q);
      mem.push_back(v);
      return v;
    };
    rs.slot = static_cast<int32_t *>(dev(z.ids * 4));
    rs.row = static_cast<int32_t *>(dev(z.row * 4));
    rs.seg = static_cast<int32_t *>(dev(z.seg * 4));
    rs.seg_n = static_cast<int32_t *>(dev(64));
    rs.blk = static_cast<int32_t *>(dev(z.blk * 4));
    rs.blk_n = static_cast<int32_t *>(dev(64));
    rs.h = static_cast<bf16 *>(dev(z.h * 2));
    rs.y = static_cast<bf16 *>(dev(z.y * 2));
    rs.sgu = static_cast<float *>(dev(z.sgu * 4));
    rs.sh = static_cast<bf16 *>(dev(z.sh * 2));
    rs.sy = static_cast<float *>(dev(z.sy * 4));
    if (m > 0) {
      rs.pk_slot = static_cast<int32_t *>(dev(static_cast<size_t>(m) * s.topk * 4));
      rs.pk_row = static_cast<int32_t *>(dev(static_cast<size_t>(m) * s.topk * 4));
      rs.pk_eo = static_cast<int32_t *>(dev(static_cast<size_t>(2) * s.experts * 4));
    }
  }
  void xp(bool on) {  // expert passes on / off (the arrays stay allocated)
    if (on && !saved[0]) return;
    if (!on && rs.pk_slot) saved[0] = rs.pk_slot, saved[1] = rs.pk_row, saved[2] = rs.pk_eo, rs.pk_slot = rs.pk_row = rs.pk_eo = nullptr;
    if (on) rs.pk_slot = saved[0], rs.pk_row = saved[1], rs.pk_eo = saved[2];
  }
  int32_t *saved[3] = {nullptr, nullptr, nullptr};
  ~PicksScratch() {
    for (void *v : mem) sycl::free(v, q);
  }
};

// Both cards' calls on one device (cards 2; card 0's calls, then card 1's, into one y), so y = the whole MoE output:
// the sum over each row's picks of topw x moe_iq_ref (the 2 test experts copied to 288 table entries: entry e = test
// expert e % 2), plus the shared expert (random int8, 256 columns) x the shared gate. Row r = test row r % 32; picks:
// random distinct experts, random weights. Bound: kBoundDp (moe_rows' DPAS path; relative L2 7.1e-3).
int run_picks(sycl::queue &q, const std::string &dir, int layer) {
  Expert ex[2];
  const std::vector<float> x = read_x(dir, layer);
  if (!load_expert(dir, layer, 0, ex[0]) || !load_expert(dir, layer, 200, ex[1]) || x.empty()) {
    std::printf("[SKIP] picks: no test data for layer %d\n", layer);
    return 0;
  }
  if (!vram_ok(q, "picks", 0.5)) return 2;
  constexpr int G = 200, P = 64, SI = 256, E = 288, K = kTopk;
  k::MoeShape s = glm_shape();
  s.shared_inter = SI;
  k::MoeWeights w;
  w.iq = k::iq_tp_layout(H, I, 2, ex[0].gu, ex[0].dn);
  std::vector<void *> mem;
  auto up = [&](const void *src, size_t bytes) {
    void *v = sycl::malloc_device(std::max<size_t>(bytes, 64), q);
    q.memcpy(v, src, bytes).wait();
    mem.push_back(v);
    return v;
  };
  std::vector<float> yref[2];
  const uint8_t *blob[2][2];
  for (int e = 0; e < 2; ++e) {
    const auto b0 = card_blob(ex[e], w.iq, 0), b1 = card_blob(ex[e], w.iq, 1);
    const auto v0 = k::iq_view(w.iq, b0.data()), v1 = k::iq_view(w.iq, b1.data());
    yref[e].resize(static_cast<size_t>(kXRows) * H);
    k::moe_iq_ref(w.iq, v0, v1, kClamp, kXRows, x.data(), yref[e].data());
    blob[0][e] = static_cast<const uint8_t *>(up(b0.data(), b0.size()));
    blob[1][e] = static_cast<const uint8_t *>(up(b1.data(), b1.size()));
  }
  // the shared expert: int8 codes, one scale per row; host reference per test row (bf16 x, double sums, bf16 g / u / h)
  std::mt19937 rng(4321);
  std::uniform_int_distribution<int> uc(-127, 127);
  const float ssc = 0.0006f;
  std::vector<int8_t> cgu(static_cast<size_t>(2) * SI * H), cdn(static_cast<size_t>(H) * SI);
  for (auto &v : cgu) v = static_cast<int8_t>(uc(rng));
  for (auto &v : cdn) v = static_cast<int8_t>(uc(rng));
  auto i8w = [&](const std::vector<int8_t> &codes, int n, int kk) {
    std::vector<int8_t> packed(k::dense_packed_elems(n, kk));
    k::pack_dense_i8(codes.data(), n, kk, packed.data());
    std::vector<float> sc(n, ssc);
    return k::DenseWeights{up(packed.data(), packed.size()), static_cast<const float *>(up(sc.data(), sc.size() * 4)), k::DenseKind::i8, n, kk};
  };
  w.shared_gu = i8w(cgu, 2 * SI, H);
  w.shared_down = i8w(cdn, H, SI);
  std::vector<float> ysh(static_cast<size_t>(kXRows) * H);
  for (int r = 0; r < kXRows; ++r) {
    std::vector<float> xb(H), hb(SI);
    for (int i = 0; i < H; ++i) xb[i] = static_cast<float>(bf16(x[static_cast<size_t>(r) * H + i]));
    for (int c = 0; c < SI; ++c) {
      double g = 0, u = 0;
      for (int i = 0; i < H; ++i) {
        g += static_cast<double>(xb[i]) * cgu[static_cast<size_t>(c) * H + i];
        u += static_cast<double>(xb[i]) * cgu[static_cast<size_t>(SI + c) * H + i];
      }
      float gf = static_cast<float>(bf16(static_cast<float>(g * ssc))), uf = static_cast<float>(bf16(static_cast<float>(u * ssc)));
      gf = std::min(gf, kClamp), uf = std::max(-kClamp, std::min(uf, kClamp));
      hb[c] = static_cast<float>(bf16(static_cast<float>(gf / (1.0 + std::exp(-static_cast<double>(gf))) * uf)));
    }
    for (int n = 0; n < H; ++n) {
      double a = 0;
      for (int c = 0; c < SI; ++c) a += static_cast<double>(hb[c]) * cdn[static_cast<size_t>(n) * SI + c];
      ysh[static_cast<size_t>(r) * H + n] = static_cast<float>(a * ssc);
    }
  }
  // rows, picks, gates
  std::vector<bf16> xb(static_cast<size_t>(G) * H);
  for (int r = 0; r < G; ++r)
    for (int i = 0; i < H; ++i) xb[static_cast<size_t>(r) * H + i] = bf16(x[static_cast<size_t>(r % kXRows) * H + i]);
  std::vector<int32_t> ids(static_cast<size_t>(G) * K);
  std::vector<float> topw(ids.size()), sg(G);
  std::uniform_real_distribution<float> uw(0.05f, 0.5f), ug(0.2f, 1.f);
  std::vector<int> perm(E);
  for (int r = 0; r < G; ++r) {
    for (int e = 0; e < E; ++e) perm[e] = e;
    for (int j = 0; j < K; ++j) {
      std::swap(perm[j], perm[j + rng() % (E - j)]);
      ids[static_cast<size_t>(r) * K + j] = perm[j];
      topw[static_cast<size_t>(r) * K + j] = uw(rng);
    }
    sg[r] = ug(rng);
  }
  std::vector<double> ref(static_cast<size_t>(G) * H, 0.0);
  for (int r = 0; r < G; ++r) {
    double *o = ref.data() + static_cast<size_t>(r) * H;
    for (int j = 0; j < K; ++j) {
      const float *ye = yref[ids[static_cast<size_t>(r) * K + j] % 2].data() + static_cast<size_t>(r % kXRows) * H;
      for (int n = 0; n < H; ++n) o[n] += static_cast<double>(topw[static_cast<size_t>(r) * K + j]) * ye[n];
    }
    for (int n = 0; n < H; ++n) o[n] += static_cast<double>(sg[r]) * ysh[static_cast<size_t>(r % kXRows) * H + n];
  }
  const bf16 *dx = static_cast<const bf16 *>(up(xb.data(), xb.size() * 2));
  const int32_t *dids = static_cast<const int32_t *>(up(ids.data(), ids.size() * 4));
  const float *dtw = static_cast<const float *>(up(topw.data(), topw.size() * 4));
  const float *dsg = static_cast<const float *>(up(sg.data(), sg.size() * 4));
  float *dy = static_cast<float *>(up(std::vector<float>(static_cast<size_t>(G) * H, 0.f).data(), static_cast<size_t>(G) * H * 4));
  // tables [card][split]: split 0 = every entry; 1-3 = entries e % 3 == 0 (hot), 1, 2 (ring pieces); the rest null
  const uint8_t **tab[2][4];
  for (int c = 0; c < 2; ++c)
    for (int t = 0; t < 4; ++t) {
      std::vector<const uint8_t *> v(E, nullptr);
      for (int e = 0; e < E; ++e)
        if (t == 0 || e % 3 == t - 1) v[e] = blob[c][e % 2];
      tab[c][t] = static_cast<const uint8_t **>(up(v.data(), E * sizeof(void *)));
    }
  auto read_y = [&]() {
    std::vector<float> v(static_cast<size_t>(G) * H);
    q.memcpy(v.data(), dy, v.size() * 4).wait();
    return v;
  };
  auto nmse_ref = [&](const std::vector<float> &v) {
    double num = 0, den = 0;
    for (size_t i = 0; i < v.size(); ++i) {
      const double d = v[i] - ref[i];
      num += d * d, den += ref[i] * ref[i];
    }
    return den > 0 ? num / den : 1.0;
  };
  // tables: the splits to run per card, in order; the first call of each card has the shared gate
  auto run = [&](const std::vector<int> &splits, int p, bool xpass = false) {
    PicksScratch ps(q, s, p, xpass ? G : 0);
    q.fill(dy, 7.f, static_cast<size_t>(G) * H).wait();  // stale values: the first call must store, not add
    bool first = true;
    for (int c = 0; c < 2; ++c) {
      k::MoeShape sc = s;
      sc.card = c;
      for (size_t i = 0; i < splits.size(); ++i) {
        k::MoeWeights wc = w;
        wc.blobs = tab[c][splits[i]];
        k::moe_rows_picks(q, sc, G, p, dx, dids, dtw, wc, ps.rs, dy, !first, i == 0 ? dsg : nullptr);
        first = false;
      }
    }
    q.wait();
    return read_y();
  };
  const std::vector<float> y1 = run({0}, P), y3 = run({1, 2, 3}, P), yw = run({0}, G);
  const std::vector<float> yx1 = run({0}, P, true), yx3 = run({1, 2, 3}, P, true), yx3w = run({1, 2, 3}, G, true), yx3b = run({1, 2, 3}, P, true);
  const double n1 = nmse_ref(y1), n3 = nmse_ref(y3), nw = nmse_ref(yw);
  const double nx1 = nmse_ref(yx1), nx3 = nmse_ref(yx3);
  int pass_diff = 0, xw_diff = 0, rerun_diff = 0;
  for (size_t i = 0; i < y1.size(); ++i) {
    pass_diff += std::memcmp(&y1[i], &yw[i], 4) != 0, xw_diff += std::memcmp(&yx3w[i], &y3[i], 4) != 0;
    rerun_diff += std::memcmp(&yx3[i], &yx3b[i], 4) != 0;
  }
  std::printf("picks layer %d expert passes (%d positions each): NMSE one table %.3g, hot + 2 pieces %.3g; differ (of %zu): "
              "a second run %d, one expert pass vs row passes %d (info)\n",
              layer, P * K, nx1, nx3, y1.size(), rerun_diff, xw_diff);
  CHECK(rerun_diff == 0, "picks L%d: expert passes change bits: a second run %d", layer, rerun_diff);
  CHECK(nx1 <= kBoundDp && std::isfinite(nx1), "picks L%d: expert passes, one table NMSE %.3g > %.0e", layer, nx1, kBoundDp);
  CHECK(nx3 <= kBoundDp && std::isfinite(nx3), "picks L%d: expert passes, hot + 2 pieces NMSE %.3g > %.0e", layer, nx3, kBoundDp);
  std::printf("picks layer %d (%d rows, top-%d of %d, shared %d, 2 cards on one device): NMSE one table %.3g, hot + 2 pieces %.3g, one pass of %d rows %.3g, "
              "passes of %d vs one pass: %d of %zu values differ (info)\n",
              layer, G, K, E, SI, n1, n3, G, nw, P, pass_diff, y1.size());
  CHECK(n1 <= kBoundDp && std::isfinite(n1), "picks L%d: one table NMSE %.3g > %.0e", layer, n1, kBoundDp);
  CHECK(n3 <= kBoundDp && std::isfinite(n3), "picks L%d: hot + 2 pieces NMSE %.3g > %.0e", layer, n3, kBoundDp);
  CHECK(nw <= kBoundDp && std::isfinite(nw), "picks L%d: one pass NMSE %.3g > %.0e", layer, nw, kBoundDp);
  // moe_route_picks: a route record's rows -> [rows][topk] and [rows], bit for bit
  {
    auto rt = std::make_unique<k::MoeRoute>();
    for (int r = 0; r < kXRows; ++r) {
      for (int j = 0; j < K; ++j) rt->ids[r][j] = (r * 37 + j * 11) % E, rt->topw[r][j] = 0.01f * (r + 1) + j;
      rt->shared_gate[r] = 0.5f + r;
    }
    void *drt = up(rt.get(), sizeof(k::MoeRoute));
    int32_t *gi = sycl::malloc_device<int32_t>(kXRows * K, q);
    float *gw = sycl::malloc_device<float>(kXRows * K, q), *gs = sycl::malloc_device<float>(kXRows, q);
    k::moe_route_picks(q, s, static_cast<const k::MoeRoute *>(drt), kXRows, gi, gw, gs);
    std::vector<int32_t> hi(kXRows * K);
    std::vector<float> hw(kXRows * K), hs(kXRows);
    q.memcpy(hi.data(), gi, hi.size() * 4);
    q.memcpy(hw.data(), gw, hw.size() * 4);
    q.memcpy(hs.data(), gs, hs.size() * 4).wait();
    int bad = 0;
    for (int r = 0; r < kXRows; ++r) {
      for (int j = 0; j < K; ++j) bad += hi[r * K + j] != rt->ids[r][j] || hw[r * K + j] != rt->topw[r][j];
      bad += hs[r] != rt->shared_gate[r];
    }
    CHECK(bad == 0, "moe_route_picks: %d values differ", bad);
    sycl::free(gi, q), sycl::free(gw, q), sycl::free(gs, q);
  }
  for (void *v : mem) sycl::free(v, q);
  std::printf("%s: %d checks, %d failures\n", g_failures ? "FAIL" : "PASS", g_checks, g_failures);
  return g_failures ? 1 : 0;
}

// Timing (no checks), one card's TP2 half (HalfCard): moe_rows_picks over G rows (the picks and shared gates of
// moe_rows' own router on the same rows) vs moe_decode in steps of 32 rows (today's prompt path).
int run_picks_bench(sycl::queue &q, const std::string &dir, int layer) {
  if (!vram_ok(q, "picks-bench", 3.5)) return 2;
  HalfCard hc(q);
  if (!hc.build(dir, layer, "picks-bench")) return 0;
  hc.s.act_clamp = kClamp;
  const int iters = std::max(3, bench_iters() / 20);
  std::printf("picks-bench: timings are noisy when another load runs on the card\n");
  std::printf("picks-bench layer %d: one card's TP2 half (cards 1, inter %d), 288 blobs, shared %d; medians of %d\n", layer, HalfCard::Ih, HalfCard::SI, iters);
  for (int G : {512, 1024, 4096}) {
    bf16 *xm = hc.rows_x(G);
    bf16 *om = static_cast<bf16 *>(hc.dev(static_cast<size_t>(G) * H * 2));
    float *y = static_cast<float *>(hc.dev(static_cast<size_t>(G) * H * 4));
    const k::MoeRowsScratch rs = hc.rows_scratch(G);
    k::moe_rows(q, hc.s, G, xm, hc.w, rs, nullptr, 0, om);  // its picks: rs.ids / topw / sg
    q.wait();
    // the 32-row loop
    k::MoeScratch dsc = hc.decode_scratch();
    std::vector<double> loop, routed;
    for (int it = -1; it < iters; ++it) {
      double sum_routed = 0;
      sycl::event first, last;
      for (int r0 = 0; r0 < G; r0 += kXRows) {
        const k::MoeEvents e = k::moe_decode(q, hc.s, kXRows, xm + static_cast<size_t>(r0) * H, hc.w, dsc, nullptr, 0, om + static_cast<size_t>(r0) * H, 0, 0, nullptr);
        if (r0 == 0) first = e.router;
        last = e.combine;
        q.wait();
        sum_routed += (ev_t0(e.gate_up) - ev_t1(e.route)) + (ev_t0(e.down) - ev_t1(e.gate_up));
      }
      if (it < 0) continue;
      loop.push_back(ev_t1(last) - ev_t0(first));
      routed.push_back(sum_routed);
    }
    std::printf("  G %4d  moe_decode x %d steps: span %.2f ms (routed experts %.2f ms)\n", G, G / kXRows, median(loop) / 1e6, median(routed) / 1e6);
    // moe_rows_picks: one table (every expert) with the shared expert; hot + 2 pieces (entries e % 3) without it
    std::vector<const uint8_t *> all(HalfCard::E);
    q.memcpy(all.data(), hc.w.blobs, HalfCard::E * sizeof(void *)).wait();
    const uint8_t **tab[3];
    for (int t = 0; t < 3; ++t) {
      std::vector<const uint8_t *> v(HalfCard::E, nullptr);
      for (int e = 0; e < HalfCard::E; ++e)
        if (e % 3 == t) v[e] = all[e];
      tab[t] = static_cast<const uint8_t **>(hc.up(v.data(), v.size() * sizeof(void *)));
    }
    for (int P : {512, 1024, 4096}) {
      if (P > G) continue;
      PicksScratch ps(q, hc.s, P, G);
      // 0: one table + shared; 1: one table, no shared; 2: 3 tables, shared in the first; 4, 5: 0, 2 on expert passes
      for (int mode : {0, 1, 2, 4, 5}) {
        if (mode >= 4 && P == G) continue;  // one pass either way
        ps.xp(mode >= 4);
        std::vector<double> span;
        for (int it = -1; it < iters; ++it) {
          sycl::event first, last;
          if (mode != 2 && mode != 5) {
            const k::MoeEvents e = k::moe_rows_picks(q, hc.s, G, P, xm, rs.ids, rs.topw, hc.w, ps.rs, y, false, mode != 1 ? rs.sg : nullptr);
            first = e.router, last = e.combine;
          } else {
            for (int t = 0; t < 3; ++t) {
              k::MoeWeights wt = hc.w;
              wt.blobs = tab[t];
              const k::MoeEvents e = k::moe_rows_picks(q, hc.s, G, P, xm, rs.ids, rs.topw, wt, ps.rs, y, t > 0, t == 0 ? rs.sg : nullptr);
              if (t == 0) first = e.router;
              last = e.combine;
            }
          }
          q.wait();
          if (it >= 0) span.push_back(ev_t1(last) - ev_t0(first));
        }
        std::printf("  G %4d  moe_rows_picks passes of %4d, %-36s span %.2f ms, %.1f us per row\n", G, P,
                    mode == 0 ? "one table + shared:" : mode == 1 ? "one table, no shared:" : mode == 2 ? "hot + 2 pieces + shared:"
                    : mode == 4 ? "XP one table + shared:" : "XP hot + 2 pieces + shared:",
                    median(span) / 1e6, median(span) / 1e3 / G);
      }
    }
  }
  return 0;
}

}  // namespace

// Print the first differing BF16 or FP32 lane, including signed zeros.
template <typename T>
static std::string first_bit_diff(const T *ref, const T *got, int n) {
  static_assert(sizeof(T) == 2 || sizeof(T) == 4);
  for (int i = 0; i < n; ++i) {
    if (std::memcmp(ref + i, got + i, sizeof(T)) == 0) continue;
    unsigned a = 0, b = 0;
    std::memcpy(&a, ref + i, sizeof(T));
    std::memcpy(&b, got + i, sizeof(T));
    char msg[96];
    std::snprintf(msg, sizeof msg, "column %d default=0x%08x variant=0x%08x", i, a, b);
    return msg;
  }
  return {};
}

// Run small fused and wide grouped decode on one shard. Defer combine so the
// test can inspect every routed and shared FP32 partial before any peer sum.
void check_wide_iq(sycl::queue &q, k::MoeShape s, const std::vector<float> &x, k::MoeWeights w,
                   uint8_t *const *blob, const k::IqBlobLayout &alt, uint8_t *const *packed) {
  HalfCard mem(q);
  s.rows_cap = 16, s.topk = 6, s.shared_gate = false, s.shared_split = true;
  s.route = k::MoeRouteMode::sqrt_softplus_norm;
  const int h = s.hidden, ic = w.iq.inter_c(), hw = std::max(s.inter, s.shared_inter);
  const int padded = 256 * w.iq.dn_tiles(), off = w.iq.h_off(s.card);
  // For the normal router, x carries six positive logits in its first
  // 48 coordinates. The diagonal maps these to exactly the desired IDs.
  const int nlogits = 8 * s.topk;
  std::vector<uint16_t> diagonal(s.experts * h), router(k::dense_packed_elems(s.experts, h));
  for (int e = 0; e < nlogits; ++e) diagonal[e * h + e] = 0x3f80u;
  k::pack_dense_bf16(diagonal.data(), s.experts, h, router.data());
  w.router = {mem.up(router.data(), router.size() * sizeof(uint16_t)), nullptr, k::DenseKind::bf16, s.experts, h};
  std::mt19937 shared_rng(15003);
  auto shared = [&](int n, int cols) {
    // A constant code would hide swapped panels or a wrong K offset.
    std::vector<int8_t> values(k::dense_packed_elems(n, cols));
    for (auto &v : values) v = static_cast<int8_t>(int(shared_rng() % 15) - 7);
    auto *codes = mem.up(values.data(), values.size());
    std::vector<float> scales(n);
    for (int i = 0; i < n; ++i) scales[i] = 0.001f * (1 + i % 23);
    const auto *scale = static_cast<const float *>(mem.up(scales.data(), n * sizeof(float)));
    return k::DenseWeights{codes, scale, k::DenseKind::i8, n, cols};
  };
  w.shared_gu = shared(2 * ic, h);
  w.shared_down = shared(h, ic);
  const auto table = [&](uint8_t *const *pair) {
    std::vector<const uint8_t *> pointers(s.experts);
    for (int e = 0; e < s.experts; ++e) pointers[e] = pair[e % 2];
    return static_cast<const uint8_t *const *>(mem.up(pointers.data(), pointers.size() * sizeof(void *)));
  };
  w.blobs = table(blob);
  auto variant = w;
  if (packed) {
    variant.iq = alt;
    variant.blobs = table(packed);
  }
  k::MoeWire wire;
  wire.quad.card = s.card, wire.quad.cards = s.cards;
  wire.quad.inbox.fill(static_cast<uint32_t *>(mem.dev(k::moe_wire_words(s) * sizeof(uint32_t))));
  // One device simulates a TP4 owner exchange. Each peer contributes
  // ready FP32 zeros to this card and has a separate inbox for sends.
  auto owner_wire = wire;
  const size_t box_bytes = k::owner_sum_words(h) * sizeof(uint32_t);
  constexpr size_t error_bytes = (k::kWireCapAt + k::kWireCapWords) * sizeof(uint32_t);
  bf16 *owner_out = nullptr;
  if (s.cards == 4) {
    owner_wire.owner.card = s.card;
    for (auto &box : owner_wire.owner.inbox) box = static_cast<uint32_t *>(mem.dev(box_bytes));
    owner_wire.error = static_cast<uint32_t *>(mem.dev(error_bytes));
    owner_out = static_cast<bf16 *>(mem.dev(8 * h * sizeof(bf16)));
  }
  k::MoeCombine pending;
  k::MoeScratch sc;
  sc.pending = &pending;
  sc.logits = static_cast<float *>(mem.dev(s.rows_cap * s.experts * sizeof(float)));
  sc.route = static_cast<k::MoeRoute *>(mem.dev(sizeof(k::MoeRoute)));
  q.memset(sc.route, 0, sizeof(k::MoeRoute));
  sc.h = static_cast<bf16 *>(mem.dev(k::moe_h_elems(s) * sizeof(bf16)));
  sc.partial = static_cast<float *>(mem.dev(k::moe_partial_elems(s) * sizeof(float)));
  std::vector<bf16> xb(s.rows_cap * h);
  for (size_t i = 0; i < xb.size(); ++i) xb[i] = bf16(i < x.size() ? x[i] : -x[i % x.size()]);
  auto *dx = static_cast<bf16 *>(mem.dev(xb.size() * sizeof(bf16)));

  constexpr std::pair<int, bool> cases[] = {
      {2, false}, {3, false}, {4, false}, {5, false}, {6, false}, {7, false}, {8, false},
      {4, true}, {8, true}, {10, false}, {12, false}, {16, false},
  };
  const char *row2 = std::getenv("XEN_IQ_ROW2"), *grid = std::getenv("XEN_IQ_GRID6");
  const bool allow_small = (!row2 || std::strcmp(row2, "0") != 0) && (!grid || std::strcmp(grid, "0") != 0);
  for (auto [rows, singletons] : cases) {
    const bool small = rows <= 8 && allow_small;
    // The wide Q4_K path does not publish a quantized down record.
    if (!small && w.iq.dn == k::IqType::q4_k) continue;
    const int kM = k::row_shape(rows);
    // Contiguous ids make the sorted route slot equal to the id. Include
    // a shared mask, a pair and singletons. R=4 gives 19 hot slots,
    // R=5 gives 25, and R=10 starts the five-tile path at 50.
    std::vector<int32_t> ids(rows * s.topk);
    int next = 2;
    for (int r = 0; r < rows; ++r) {
      int32_t *p = ids.data() + r * s.topk;
      if (singletons) {
        for (int j = 0; j < s.topk; ++j) p[j] = r * s.topk + j;
        continue;
      }
      p[0] = 0;
      p[1] = r == 0 || r == rows - 1 ? 1 : next++;
      for (int j = 2; j < s.topk; ++j) p[j] = rows == 4 && r == 1 && j == 2 ? 2 : next++;
    }
    // Exercise both the normal route with its input quantization and the
    // explicit picks with their separate input quantization.
    const bool normal = small && !singletons;
    s.selected_experts = normal ? nullptr : static_cast<const int32_t *>(mem.up(ids.data(), ids.size() * sizeof(int32_t)));
    auto input = xb;
    if (normal) {
      for (int r = 0; r < rows; ++r) {
        std::fill_n(input.data() + r * h, nlogits, bf16(0.f));
        for (int j = 0; j < s.topk; ++j) input[r * h + ids[r * s.topk + j]] = bf16(0.5f + j * 0.125f);
      }
    }
    q.memcpy(dx, input.data(), input.size() * sizeof(bf16));
    const int active = 1 + *std::max_element(ids.begin(), ids.end());
    std::vector<uint32_t> expected(active), masks(active);
    for (int r = 0; r < rows; ++r)
      for (int j = 0; j < s.topk; ++j) expected[ids[r * s.topk + j]] |= 1u << r;
    const int shared_slot = kM * s.topk;
    const size_t entries = static_cast<size_t>(shared_slot + 1) * kM;
    std::vector<float> ref(entries * h), got(entries * h);
    std::vector<uint8_t> ref_h(entries * hw * sizeof(bf16)), got_h(ref_h.size()), native_h;
    const bool check_owner = small && s.cards == 4 && (rows == 4 || rows == 6 || rows == 8);
    auto owner_sum = [&](const k::MoeWeights &weights, int poison, bool fused) {
      std::vector<uint8_t> result;
      if (!check_owner) return result;
      auto direct = sc;
      direct.pending = nullptr;
      for (auto *box : owner_wire.owner.inbox) q.memset(box, 0, box_bytes);
      q.memset(owner_wire.error, 0, error_bytes);
      q.memset(owner_out, poison, rows * h * sizeof(bf16));
      q.memset(direct.h, poison, ref_h.size());
      q.memset(direct.partial, poison, ref.size() * sizeof(float));
      k::moe_decode(q, s, rows, dx, weights, direct, &owner_wire, 0, owner_out);
      result.resize(rows * h * sizeof(float));
      std::vector<float> local(fused ? rows * h : 0);
      if (fused) q.memcpy(local.data(), direct.partial, result.size());
      for (int r = 0; r < rows; ++r) {
        auto *dst = result.data() + r * h * sizeof(float);
        const int owner = k::row_owner(r, rows);
        if (owner == s.card) {
          q.memcpy(dst, owner_out + r * h, h * sizeof(bf16));
        } else {
          // owner_sum_at with parity zero. Preserve all FP32 send bits.
          const int slot = s.card * k::kOwnerRowsMax + r - k::owner_rows(owner, rows).lo;
          q.memcpy(dst, owner_wire.owner.inbox[owner] + slot * h, h * sizeof(float));
        }
      }
      uint32_t error = 0;
      q.memcpy(&error, owner_wire.error, sizeof(error)).wait_and_throw();
      CHECK(!error, "TP4 owner sum R=%d card %d error %u", rows, s.card, error);
      // A fallback keeps per-expert partials here. A direct down group
      // must put the final FP32 row at exactly the offset the wire reads.
      if (fused) {
        for (int r = 0; r < rows; ++r)
          if (k::row_owner(r, rows) != s.card)
            CHECK(std::memcmp(local.data() + r * h, result.data() + r * h * sizeof(float), h * sizeof(float)) == 0,
                  "TP4 R=%d card %d row %d direct partial differs from owner send", rows, s.card, r);
      }
      return result;
    };
    auto run = [&](const k::MoeWeights &weights, std::vector<float> &y, std::vector<uint8_t> &buf, int poison) {
      q.memset(sc.h, poison, buf.size());
      q.memset(sc.partial, poison, y.size() * sizeof(float));
      pending = {};
      k::moe_decode(q, s, rows, dx, weights, sc, &wire, 0, nullptr);
      CHECK(pending.rows == rows && pending.topk == s.topk && pending.route == sc.route &&
                pending.partial == sc.partial && pending.wire == &wire,
            "TP%d R=%d singletons=%d lost deferred combine", s.cards, rows, singletons);
      q.memcpy(buf.data(), sc.h, buf.size());
      q.memcpy(y.data(), sc.partial, y.size() * sizeof(float));
      q.memcpy(masks.data(), sc.route->mask, masks.size() * sizeof(uint32_t));
      q.wait_and_throw();
      CHECK(masks == expected, "TP%d R=%d singletons=%d unexpected route masks", s.cards, rows, singletons);
    };
    // A nonempty down override selects the separate IQ launches. Zero
    // retains their default tiling and the padded activation records.
    setenv("XEN_IQ_DN", "0", 1);
    run(w, ref, ref_h, 0x31);
    const auto owner_ref = owner_sum(w, 0x31, false);
    unsetenv("XEN_IQ_DN");
    for (int pass = 0; pass < (packed ? 2 : 1); ++pass) {
      run(pass ? variant : w, got, got_h, 0x42 + pass);
      const auto combined = owner_sum(pass ? variant : w, 0x42 + pass, true);
      for (int r = 0; r < rows; ++r) {
        if (check_owner) {
          const size_t at = r * h * sizeof(float);
          const bool owned = k::row_owner(r, rows) == s.card;
          const size_t bytes = h * (owned ? sizeof(bf16) : sizeof(float));
          CHECK(std::memcmp(owner_ref.data() + at, combined.data() + at, bytes) == 0 &&
                    std::any_of(combined.data() + at, combined.data() + at + bytes, [](uint8_t v) { return v != 0; }),
                "TP4 %s/%s packed=%d card %d row %d/%d %s direct sum differs or is empty",
                type_name(w.iq.gu), type_name(w.iq.dn), pass, s.card, r, rows, owned ? "owned BF16" : "sent FP32");
        }
        for (int j = 0; j <= s.topk; ++j) {
          const int slot = j == s.topk ? shared_slot : ids[r * s.topk + j];
          const size_t i = static_cast<size_t>(slot) * kM + r;
          const auto *a = ref.data() + i * h, *b = got.data() + i * h;
          CHECK(std::memcmp(a, b, h * sizeof(float)) == 0, "wide TP%d card %d %s/%s packed=%d slot %d row %d/%d partial %s",
                s.cards, s.card, type_name(w.iq.gu), type_name(w.iq.dn), pass, slot, r, rows, first_bit_diff(a, b, h).c_str());
          if (slot == shared_slot) continue;
          const size_t at = i * hw * sizeof(bf16);
          if (pass)
            CHECK(std::memcmp(native_h.data() + at, got_h.data() + at, 4 * ic) == 0,
                  "wide TP%d card %d %s slot %d row %d/%d packed gate/up BF16 bits differ", s.cards, s.card, type_name(w.iq.gu), slot, r, rows);
          const auto *src = ref_h.data() + at + 2 * padded, *dst = got_h.data() + at + 4 * ic;
          const int start = small ? off : 0, span = small ? padded : ic;
          CHECK(std::memcmp(src + off, dst + start, ic) == 0 &&
                    std::memcmp(src + padded + off / 8, dst + span + start / 8, ic / 8) == 0,
                "wide TP%d card %d %s/%s packed=%d slot %d row %d/%d K32 codes or scales differ",
                s.cards, s.card, type_name(w.iq.gu), type_name(w.iq.dn), pass, slot, r, rows);
          if (small) {
            auto zero = [](const uint8_t *begin, const uint8_t *end) {
              return std::all_of(begin, end, [](uint8_t v) { return v == 0; });
            };
            CHECK(zero(dst, dst + off) && zero(dst + off + ic, dst + padded) &&
                      zero(dst + padded, dst + padded + off / 8) &&
                      zero(dst + padded + (off + ic) / 8, dst + padded + padded / 8),
                  "fused TP%d %s packed=%d slot %d row %d/%d nonzero K32 padding", s.cards, type_name(w.iq.dn), pass, slot, r, rows);
          }
        }
      }
      if (!pass && packed) native_h = got_h;
    }
  }
}

// Compare ordinary 16-row passes with a full pass that mixes every
// regular bin, two persistent strips, null picks and direct additions.
void check_iq_prefill(sycl::queue &q, k::MoeShape s, k::MoeWeights w, const std::vector<float> &x,
                      const uint8_t *a, const uint8_t *b) {
  constexpr int rows = 256;
  HalfCard mem(q);
  s.experts = 7;
  s.card = 1;
  s.topk = 3;
  const auto z = k::moe_rows_sizes(s, rows, s.experts);
  CHECK(z.h * sizeof(bf16) == static_cast<size_t>(rows) * s.topk * (s.inter_local() / 32) * 36,
        "prefill TP%d compact K32 scratch size", s.cards);
  const uint8_t *table[] = {a, b, a, b, a, nullptr, nullptr};
  w.blobs = static_cast<const uint8_t *const *>(mem.up(table, sizeof(table)));
  std::vector<bf16> inputs(rows * s.hidden);
  std::vector<float> prior(inputs.size()), ref(inputs.size()), got(inputs.size());
  for (size_t i = 0; i < inputs.size(); ++i) {
    inputs[i] = bf16(x[i % x.size()] + (int(i / s.hidden) - 128) * 0.00037f);
    prior[i] = (int(i % 113) - 56) * 0.00373f;
  }
  std::vector<int32_t> ids(rows * s.topk);
  std::vector<float> weights(ids.size());
  for (int r = 0; r < rows; ++r) {
    // Expert counts 160, 96, 64, 16 and 32. Reverse some pick orders.
    ids[3 * r] = r < 160 ? 0 : 1;
    ids[3 * r + 1] = r < 64 ? 2 : 5;
    ids[3 * r + 2] = r < 16 ? 3 : r < 48 ? 4 : 6;
    if (r & 1) std::swap(ids[3 * r], ids[3 * r + 2]);
  }
  for (size_t i = 0; i < weights.size(); ++i) weights[i] = (1 + i % 23) * 0.0187f;
  const auto *dx = static_cast<const bf16 *>(mem.up(inputs.data(), inputs.size() * sizeof(bf16)));
  const auto *di = static_cast<const int32_t *>(mem.up(ids.data(), ids.size() * sizeof(int32_t)));
  const auto *dw = static_cast<const float *>(mem.up(weights.data(), weights.size() * sizeof(float)));
  auto run = [&](int pass, std::vector<float> &out) {
    PicksScratch scratch(q, s, pass, pass == rows ? rows : 0);
    const size_t bytes = prior.size() * sizeof(float);
    auto *dy = static_cast<float *>(mem.up(prior.data(), bytes));
    k::moe_rows_picks(q, s, rows, pass, dx, di, dw, w, scratch.rs, dy, true);
    q.memcpy(out.data(), dy, bytes).wait_and_throw();
  };
  run(16, ref);
  run(rows, got);
  CHECK(std::memcmp(ref.data(), got.data(), ref.size() * sizeof(float)) == 0 &&
            std::memcmp(ref.data(), prior.data(), ref.size() * sizeof(float)) != 0,
        "prefill TP%d %s/%s full pass vs 16 rows %s", s.cards, type_name(w.iq.gu), type_name(w.iq.dn),
        first_bit_diff(ref.data(), got.data(), rows * s.hidden).c_str());
}

// --q4k-tp4: Mixed IQ3+ types on DeepSeek's TP4 and TP8 layouts.
// MXFP4 down has 18 or 9 blocks per row. The last tile holds two blocks or one.
// One device runs each card's blob and adds the partials. y vs a double reference on
// iq_dequant_row's weights (bf16 x, g, u, h; x and h rounded to int8 in groups of 32 as the kernels do): NMSE <= kBound.
// Without that rounding the reference failed 5 of 12 checks at NMSE 9.9e-4 on core5 (cfb97378). Steps of 1 to 32 rows,
// 3 slots: 2 experts with different row masks and a null blob (a host-pool expert: its partial must stay untouched).
template <int C>
void check_iq_shards(sycl::queue &q) {
  constexpr int Hd = 5120, Id = 2304, kN = 3;
  using T = k::IqType;
  const std::pair<T, T> formats[] = {
      {T::q4_k, T::q4_k}, {T::q4_k, T::q6_k}, {T::q4_k, T::iq4_xs},
      {T::iq3_xxs, T::iq3_s}, {T::iq3_s, T::iq3_xxs}, {T::q6_k, T::mxfp4},
      {T::mxfp4, T::iq4_xs}, {T::iq4_xs, T::q4_k},
      {T::q3_k, T::mxfp4}, {T::iq3_xxs, T::q3_k}, {T::mxfp4, T::mxfp4},
      {T::iq3_xxs, T::mxfp4}, {T::iq3_s, T::q3_k},
  };
  std::mt19937 rng(11);
  std::normal_distribution<float> nd(0.f, 1.f);
  std::vector<float> x(static_cast<size_t>(8) * Hd);
  for (size_t i = 0; i < x.size(); ++i) x[i] = static_cast<float>(bf16(nd(rng) * (i % 509 == 3 ? 25.f : 1.f) * 0.08f));
  // random codes; every super-block's fp16 d is 0.01 (0x211f), q4_k's dmin 0.005 (0x1d1f), negative in every second block
  auto fill = [&](std::vector<uint8_t> &b, k::IqType t, size_t blocks) {
    const size_t bb = static_cast<size_t>(k::iq_block_bytes(t));
    b.resize(blocks * bb);
    for (uint8_t &v : b) v = static_cast<uint8_t>(rng());
    for (size_t i = 0; i < blocks; ++i) {
      uint8_t *p = b.data() + i * bb;
      if (t == T::mxfp4) {
        for (int g = 0; g < 8; ++g) p[17 * g] = static_cast<uint8_t>(121 + g % 4);
        continue;
      }
      if (t == T::q3_k) p += 108;
      if (t == T::q6_k) p += 208;
      p[0] = 0x1f, p[1] = 0x21;
      if (t == k::IqType::q4_k) p[2] = 0x1f, p[3] = static_cast<uint8_t>(0x1d | ((i & 1) << 7));
    }
  };
  const auto streamed = [](T t) { return t == T::mxfp4 || t == T::q3_k || t == T::iq3_xxs || t == T::iq3_s; };
  const bool defaults = !std::getenv("XEN_IQ_GU") && !std::getenv("XEN_IQ_DN") && !std::getenv("XEN_IQ_PREQ");
  for (const auto &[gu, dn] : formats) {
    const bool test_palette = defaults && dn == T::mxfp4 && streamed(gu);
    const bool test_compact = defaults && (dn == T::q3_k || dn == T::iq3_s);
    const bool test_packed = test_palette || test_compact;
    const char *hpq = std::getenv("XEN_IQ_HPQ");
    const bool test_wide = defaults && ((streamed(gu) && streamed(dn)) || (gu == T::q4_k && dn == T::q4_k)) &&
                           !(hpq && std::strcmp(hpq, "1") == 0);
    if (C == 8 && !test_packed && !test_wide) continue;
    k::MoeShape s;
    s.hidden = Hd, s.inter = Id, s.experts = 384, s.topk = kN, s.shared_inter = Id;
    s.cards = C, s.tp = true, s.iq = true, s.act_clamp = kClamp;
    k::MoeWeights w;
    w.iq = k::iq_tp_layout(Hd, Id, C, gu, dn);
    const k::IqBlobLayout &l = w.iq;
    auto alt = w;
    uint8_t *packed[C][2]{};
    if (test_palette) {
      // Leave room for a raw panel in gate and down. Up stays entirely packed.
      k::mxgpu::configure(alt.iq, k::mxgpu::packed_bytes(Id / C, Hd / 32) + 32 * 32 * 3 / 4,
                         k::mxgpu::packed_bytes(Hd, l.dn_nb()) + 32 * l.dn_nb() * 3 / 4);
      CHECK(alt.iq.mx_gu == (gu == T::mxfp4) && alt.iq.mx_dn && l.dn_nb() == Id / (32 * C), "TP%d MXFP4 palette layout", C);
    } else if (test_compact) {
      alt.iq = k::iq_tp_layout(Hd, Id, C, gu, dn, true);
      CHECK(alt.iq.compact_dn && alt.iq.device_dn_row_bytes() == (C == 8 ? 132 : 260), "TP%d %s compact layout", C, type_name(dn));
    }
    const size_t grb = static_cast<size_t>(l.gu_row_bytes()), bb = static_cast<size_t>(k::iq_block_bytes(dn)), drb = Id / 256 * bb;
    std::vector<uint8_t> G[2], U[2], D[2];
    std::vector<float> yref[2];
    uint8_t *blob[C][2];
    for (int e = 0; e < 2; ++e) {
      fill(G[e], gu, static_cast<size_t>(Id) * (Hd / 256));
      fill(U[e], gu, static_cast<size_t>(Id) * (Hd / 256));
      fill(D[e], dn, static_cast<size_t>(Hd) * (Id / 256));
      if (test_palette && e == 1) {
        if (gu == T::mxfp4) G[e][0] = 120;
        D[e][D[e].size() - 17] = 120;
      }
      for (int c = 0; c < C; ++c) {  // a card blob: [gate rows][up rows][down rows of dn_nb() blocks from dn_first(c)]
        std::vector<uint8_t> b(l.stride, 0);
        const size_t gb = static_cast<size_t>(l.inter_c()) * grb;
        std::memcpy(b.data() + l.gate, G[e].data() + c * gb, gb);
        std::memcpy(b.data() + l.up, U[e].data() + c * gb, gb);
        for (int n = 0; n < Hd; ++n)
          std::memcpy(b.data() + l.down + static_cast<size_t>(n) * l.dn_row_bytes(),
                      D[e].data() + n * drb + l.dn_byte_offset(c), l.dn_row_bytes());
        blob[c][e] = sycl::malloc_device<uint8_t>(b.size(), q);
        q.memcpy(blob[c][e], b.data(), b.size()).wait();
        if (test_packed) {
          const auto &p = alt.iq;
          std::vector<uint8_t> data(p.stride);
          if (p.mx_gu) {
            k::mxgpu::pack(b.data() + l.gate, grb, l.inter_c(), Hd / 32, data.data() + p.gate, p.up - p.gate);
            k::mxgpu::pack(b.data() + l.up, grb, l.inter_c(), Hd / 32, data.data() + p.up, p.down - p.up);
          } else {
            std::memcpy(data.data(), b.data(), l.down);
          }
          if (p.mx_dn) {
            k::mxgpu::pack(b.data() + l.down, l.dn_row_bytes(), Hd, l.dn_nb(), data.data() + p.down, p.bytes - p.down);
          } else {
            for (int n = 0; n < Hd; ++n)
              k::iq_pack_down_row(p, c, b.data() + l.down + n * l.dn_row_bytes(), data.data() + p.down + n * p.device_dn_row_bytes());
          }
          packed[c][e] = sycl::malloc_device<uint8_t>(data.size(), q);
          q.memcpy(packed[c][e], data.data(), data.size()).wait();
        }
      }
      std::vector<float> wg(Hd), wu(Hd), wd(Id), hf(static_cast<size_t>(8) * Id), xq(x);
      for (int r = 0; r < 8; ++r) quant_groups(xq.data() + static_cast<size_t>(r) * Hd, Hd, 32);
      for (int i = 0; i < Id; ++i) {
        k::iq_dequant_row(gu, G[e].data() + i * grb, wg.data(), Hd);
        k::iq_dequant_row(gu, U[e].data() + i * grb, wu.data(), Hd);
        for (int r = 0; r < 8; ++r) {
          double g = 0, u = 0;
          for (int n = 0; n < Hd; ++n) g += static_cast<double>(wg[n]) * xq[static_cast<size_t>(r) * Hd + n], u += static_cast<double>(wu[n]) * xq[static_cast<size_t>(r) * Hd + n];
          const float gb = std::min(static_cast<float>(bf16(static_cast<float>(g))), kClamp);
          const float ub = std::min(std::max(static_cast<float>(bf16(static_cast<float>(u))), -kClamp), kClamp);
          hf[static_cast<size_t>(r) * Id + i] = static_cast<float>(bf16(gb / (1.f + std::exp(-gb)) * ub));
        }
      }
      for (int r = 0; r < 8; ++r) quant_groups(hf.data() + static_cast<size_t>(r) * Id, Id, 32);  // Both shards contain whole groups.
      yref[e].resize(static_cast<size_t>(8) * Hd);
      for (int n = 0; n < Hd; ++n) {
        k::iq_dequant_row(dn, D[e].data() + n * drb, wd.data(), Id);
        for (int r = 0; r < 8; ++r) {
          double y = 0;
          for (int i = 0; i < Id; ++i) y += static_cast<double>(wd[i]) * hf[static_cast<size_t>(r) * Id + i];
          yref[e][static_cast<size_t>(r) * Hd + n] = static_cast<float>(y);
        }
      }
    }
    if (test_wide) {
      // The last shard has the largest leading pad or the final raw MX panel.
      s.card = C - 1;
      check_wide_iq(q, s, x, w, blob[s.card], alt.iq, test_packed ? packed[s.card] : nullptr);
      if (alt.iq.mx_gu) {
        s.card = 0;  // the first gate panel has raw scales
        check_wide_iq(q, s, x, w, blob[0], alt.iq, packed[0]);
      }
    }
    for (int rows : {1, 4, 5, 8, 16, 32}) {
      if (!test_packed && rows != 1 && rows != 8) continue;
      const int kM = rows <= 4 ? 4 : rows <= 8 ? 8 : rows, HW = std::max(s.inter, s.shared_inter), slots = kM * s.topk + 1;
      // Reserve the full scratch including the PQ tail. Only kN slots
      // are routed, so transfer and compare just those entries.
      const size_t h_elems = static_cast<size_t>(slots) * kM * HW, p_elems = static_cast<size_t>(kN) * kM * Hd;
      k::MoeScratch sc;
      sc.route = sycl::malloc_device<k::MoeRoute>(1, q);
      sc.h = sycl::malloc_device<bf16>(h_elems, q);
      sc.partial = sycl::malloc_device<float>(static_cast<size_t>(slots) * kM * Hd, q);
      bf16 *dx = sycl::malloc_device<bf16>(static_cast<size_t>(kM) * Hd, q);
      std::vector<bf16> xb(static_cast<size_t>(kM) * Hd, bf16(0.f));
      for (size_t i = 0; i < static_cast<size_t>(rows) * Hd; ++i) xb[i] = bf16(x[i % x.size()]);
      q.memcpy(dx, xb.data(), xb.size() * sizeof(bf16)).wait();
      k::MoeRoute rt{};
      rt.count = kN;
      // At eight rows, slot 0 exercises a 4+2 pass. Slot 1 exercises
      // a 4+1 pass whose last live row is row 6.
      for (int u = 0; u < kN; ++u) {
        rt.expert[u] = u;
        for (int r = 0; r < rows; ++r)
          if (rows == 1 || (r + u) % 3 != 2) rt.mask[u] |= 1u << r;
      }
      // Use the top mask bit, a nonadjacent pair, and the last panel
      // of the raw-scale expert. Repeat the eight reference inputs.
      if (rows >= 16) {
        rt.mask[0] = 1u << (rows - 1);
        rt.mask[1] = (1u << (rows - 2)) | 1u;
      }
      std::vector<float> part(p_elems, 0.f), one(p_elems);
      for (int c = 0; c < C; ++c) {
        s.card = c;
        for (int u = 0; u < kN; ++u) rt.blob[u] = u == kN - 1 ? nullptr : blob[c][u];
        q.memcpy(sc.route, &rt, sizeof rt).wait();
        q.fill(sc.partial, 7.f, p_elems).wait();
        q.fill(sc.h, bf16(7.f), h_elems).wait();  // a pad column not zeroed by gate_up would change y
        k::moe_iq_gate_up(q, s, kM, rows, dx, w, sc, kN, k::IqConfig{});
        k::moe_iq_down(q, s, kM, rows, w, sc, kN, k::IqConfig{});
        q.wait();
        q.memcpy(one.data(), sc.partial, p_elems * 4).wait();
        for (size_t i = 0; i < p_elems; ++i) part[i] += one[i];
        // Compare live entries before summing cards. Cross-check the
        // grouped path against explicit tiles and in-item quantization.
        if (defaults && streamed(gu) && streamed(dn)) {
          const size_t entries = static_cast<size_t>(kN) * kM;
          std::vector<bf16> ref_h(entries * HW), got_h(entries * HW);
          std::vector<float> got(entries * Hd);
          q.memcpy(ref_h.data(), sc.h, ref_h.size() * sizeof(bf16)).wait();
          const auto compare = [&](const k::MoeWeights &weights, bool pq, bool force_tiles) {
            const k::IqConfig g_cfg = force_tiles ? k::IqConfig{0, 0, 16} : k::IqConfig{};
            const k::IqConfig d_cfg = force_tiles ? k::IqConfig{5, 2, 8} : k::IqConfig{};
            q.fill(sc.partial, -3.f, p_elems).wait();
            q.fill(sc.h, bf16(-3.f), h_elems).wait();
            if (!pq) setenv("XEN_IQ_PREQ", "0", 1);
            k::moe_iq_gate_up(q, s, kM, rows, dx, weights, sc, kN, g_cfg);
            k::moe_iq_down(q, s, kM, rows, weights, sc, kN, d_cfg);
            if (!pq) unsetenv("XEN_IQ_PREQ");
            q.wait_and_throw();
            q.memcpy(got_h.data(), sc.h, got_h.size() * sizeof(bf16)).wait();
            q.memcpy(got.data(), sc.partial, got.size() * sizeof(float)).wait();
            for (int u = 0; u < kN - 1; ++u)
              for (int r = 0; r < rows; ++r) {
                if (!(rt.mask[u] >> r & 1u)) continue;
                const size_t i = static_cast<size_t>(u) * kM + r;
                CHECK(std::memcmp(ref_h.data() + i * HW, got_h.data() + i * HW, l.dn_k() * sizeof(bf16)) == 0,
                      "%s gate_up bits differ card %d slot %d row %d/%d PQ=%d packed=%d %s", type_name(gu), c, u, r, rows, pq, weights.iq.mx_gu,
                      first_bit_diff(ref_h.data() + i * HW, got_h.data() + i * HW, l.dn_k()).c_str());
                CHECK(std::memcmp(one.data() + i * Hd, got.data() + i * Hd, Hd * sizeof(float)) == 0,
                      "%s down bits differ card %d slot %d row %d/%d PQ=%d packed=%d %s", type_name(dn), c, u, r, rows, pq,
                      weights.iq.mx_dn || weights.iq.compact_dn,
                      first_bit_diff(one.data() + i * Hd, got.data() + i * Hd, Hd).c_str());
              }
          };
          compare(w, true, true);
          compare(w, false, false);
          if (test_packed) {
            for (int u = 0; u < kN - 1; ++u) rt.blob[u] = packed[c][u];
            q.memcpy(sc.route, &rt, sizeof rt).wait();
            compare(alt, true, false);
            compare(alt, true, true);
            compare(alt, false, false);
          }
        }
      }
      double num = 0, den = 0;
      bool pool_ok = true;
      for (int u = 0; u < kN; ++u)
        for (int r = 0; r < rows; ++r) {
          if (!(rt.mask[u] >> r & 1u)) continue;
          const float *p = part.data() + (static_cast<size_t>(u) * kM + r) * Hd;
          for (int n = 0; n < Hd; ++n) {
            if (u == kN - 1) {
              pool_ok = pool_ok && p[n] == 7.f * C;
              continue;
            }
            const double ref = yref[u][static_cast<size_t>(r % 8) * Hd + n], d = p[n] - ref;
            num += d * d, den += ref * ref;
          }
        }
      const double nmse = den > 0 ? num / den : 1.0;
      std::printf("q4k-tp%d %s / %s rows %d: %d cards' y vs the reference NMSE %.3e\n", C, type_name(gu), type_name(dn), rows, C, nmse);
      CHECK(nmse <= kBound && std::isfinite(nmse), "q4k-tp%d %s / %s rows %d: NMSE %.3g > %.0e", C, type_name(gu), type_name(dn), rows, nmse, kBound);
      CHECK(pool_ok, "q4k-tp%d %s / %s rows %d: the null-blob slot's partial changed", C, type_name(gu), type_name(dn), rows);
      sycl::free(sc.route, q), sycl::free(sc.h, q), sycl::free(sc.partial, q), sycl::free(dx, q);
    }
    if (defaults && !std::getenv("XEN_IQ_ROWS")) {
      check_iq_prefill(q, s, w, x, blob[1][0], blob[1][1]);
      if (test_packed) check_iq_prefill(q, s, alt, x, packed[1][0], packed[1][1]);
    }
    for (int c = 0; c < C; ++c)
      for (int e = 0; e < 2; ++e) {
        sycl::free(blob[c][e], q);
        if (test_packed) sycl::free(packed[c][e], q);
      }
  }
}

// Verify both halves of DenseC on a partial row bucket. Each case uses
// the real projection dimensions and the production automatic K split.
void check_dense_verify(sycl::queue &q) {
  std::mt19937 rng(73);
  const std::pair<int, int> shapes[] = {{1792, 5120}, {4096, 1280}, {8192, 1280}, {5120, 1024}, {5120, 2048}};
  for (auto [n, cols] : shapes) {
    HalfCard mem(q);
    auto upload = [&](const void *src, size_t bytes) {
      void *p = sycl::aligned_alloc_device(64, bytes, q);
      if (!p) throw std::bad_alloc();
      mem.mem.push_back(p);
      q.memcpy(p, src, bytes).wait_and_throw();
      return p;
    };
    std::vector<int8_t> weights(k::dense_packed_elems(n, cols));
    std::vector<bf16> x(16 * cols);
    std::vector<float> scales(n);
    for (auto &v : weights) v = static_cast<int8_t>(int(rng() % 255) - 127);
    for (auto &v : x) v = bf16((int(rng() % 4097) - 2048) / 2048.f);
    for (auto &v : scales) v = 0.0001f * (1 + rng() % 97);
    const auto *dx = static_cast<const bf16 *>(upload(x.data(), x.size() * sizeof(bf16)));
    const k::DenseWeights w{upload(weights.data(), weights.size()),
                            static_cast<const float *>(upload(scales.data(), n * sizeof(float))), k::DenseKind::i8, n, cols};
    std::vector<uint32_t> ref(16 * n), got(16 * n);
    const size_t bytes = ref.size() * sizeof(float);
    auto *y = static_cast<float *>(mem.dev(bytes));
    for (int rows : {9, 12, 15, 16}) {
      q.memset(y, 0x31, bytes);
      k::dense_gemm(q, rows, dx, w, y);
      q.memcpy(ref.data(), y, bytes);
      q.memset(y, 0x42, bytes);
      k::dense_gemm(q, rows, dx, k::streamed(w), y);
      q.memcpy(got.data(), y, bytes).wait_and_throw();
      CHECK(std::equal(ref.begin(), ref.begin() + rows * n, got.begin()), "dense stream R=%d N=%d K=%d changed FP32 bits", rows, n, cols);
      CHECK(std::all_of(got.begin() + rows * n, got.end(), [](uint32_t v) { return v == 0x42424242u; }),
            "dense stream R=%d N=%d K=%d wrote past live rows", rows, n, cols);
    }
  }
}

int run_q4k_tp4(sycl::queue &q) {
  // Use the production queue properties for small fused and wide grouped decode.
  sycl::queue decode{q.get_context(), q.get_device(), sycl::property_list{sycl::property::queue::in_order()}};
  check_dense_verify(decode);
  check_iq_shards<4>(decode);
  check_iq_shards<8>(decode);
  std::printf("%s: %d checks, %d failures\n", g_failures ? "FAILED" : "OK", g_checks, g_failures);
  return g_failures ? 1 : 0;
}

int main(int argc, char **argv) {
  const char *env = std::getenv("XEN_GLM_IQ_DATA");
  const bool synthetic = argc > 1 && std::string(argv[1]) == "--q4k-tp4";
  if (!synthetic && (!env || !*env)) {
    std::printf("[SKIP] moe-iq: set XEN_GLM_IQ_DATA (the GLM IQ test data folder)\n");
    return 0;
  }
  const std::string dir = env ? env : "";
  if (argc > 1 && std::string(argv[1]) == "--q8-host") return run_q8_host(dir);  // before the queue: no GPU
  sycl::queue q{sycl::gpu_selector_v, sycl::property_list{sycl::property::queue::in_order(), sycl::property::queue::enable_profiling()}};
  std::printf("device: %s\n", q.get_device().get_info<sycl::info::device::name>().c_str());
  try {
    if (argc > 1 && std::string(argv[1]) == "--bench-decode") return run_bench_decode(q, dir, argc > 2 ? std::atoi(argv[2]) : 3);
    if (argc > 1 && std::string(argv[1]) == "--rows-check") return run_rows_check(q, dir, argc > 2 ? std::atoi(argv[2]) : 3);
    if (argc > 1 && std::string(argv[1]) == "--bench") return run_bench(q, dir, argc > 2 ? std::atoi(argv[2]) : 3);
    if (argc > 1 && std::string(argv[1]) == "--picks") return run_picks(q, dir, argc > 2 ? std::atoi(argv[2]) : 3);
    if (synthetic) return run_q4k_tp4(q);
    if (argc > 1 && std::string(argv[1]) == "--picks-bench") return run_picks_bench(q, dir, argc > 2 ? std::atoi(argv[2]) : 3);
    return run_test(q, dir);
  } catch (const std::exception &e) {
    std::printf("[FAIL] exception: %s\n", e.what());
    return 1;
  }
}
