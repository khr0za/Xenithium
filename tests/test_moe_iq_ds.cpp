// Xenithium · gate moe-iq-ds (GPU): the decode MoE's ESIMD IQ launches (moe_iq.cpp) on DeepSeek-V4.1-Flash's experts
// hidden 5120, inter 2304 at TP2 (1,152 per card: 5 down super-blocks per card row, h padded to 1,280),
// types iq1_m (layer 0), iq2_xxs (layer 10), iq2_xxs / iq2_xs (layer 23), iq2_xs (layer 39). Data: $XEN_DS_IQ_DATA
// (made by extract_iq_ds.py, as for moe-iq-ds-host): 2 experts per layer and 32 rows of x.
// One device runs card 0's and card 1's blobs (MoeShape::card 0, then 1) and adds the two partials, then compares with
// moe_iq_ref's y. Steps of 1 and 8 rows (shapes 4 and 8). 7 slots: 6 over the 2 experts with different row masks,
// slot 6 a host-pool expert (null blob: its partial must stay untouched). h is filled with 7 before each card's run,
// so a pad column that gate_up does not zero changes y. Every lookup / sign / tile variant.
// Bounds (NMSE over every computed row): y <= 2.5e-4 vs moe_iq_ref and <= 5e-5 vs ref_q8 (the same math with the
// kernels' int8 rounding of x and h). A 1e-4 bound is below the int8 floor: --q8-host gives 1.31e-4 to 1.67e-4
// for the rounding alone (GLM's moe-iq uses 2.5e-4 too). Every variant's y <= 1e-9 vs the default's.
// Also moe_rows' list paths (moe_iq_rows_*, DPAS, bf16 activations) on segments and blocks over the 32 x rows: y <= 5e-5
// vs moe_iq_ref (32 rows), the h pad zeroed, a null-blob entry untouched; XEN_IQ_ROWS=dp4a refuses the layout.
// --q8-host (no GPU): the NMSE of the int8 rounding alone vs moe_iq_ref.
// --bench [layer]: gate_up + down (each with its pre-quant launch), 1 row x 6 experts, every variant. Two sets of 6
// distinct blob copies used in turn, so the L2 cache does not hold a step's weights.
// --bench-decode [layer]: the whole moe_decode of card 0's TP2 half on one device: cards = 1 with inter = 1152 (card
// 0's TP2 blob is bit-equal to a 1-card blob of inter 1152), 384 distinct expert blobs (copies of the 2 test experts),
// bf16 router of random weights (sqrt_softplus_norm, bias, scale 1.5, floor 1e-20), int8 shared expert of 2,304
// columns (the whole shared expert: at TP2 a card computes 1,152 of them), local combine (no wire).
// --rows-check [layer]: moe_rows (the prompt path) on the bench-decode card model: topk vs moe_route bit for bit, y vs
// moe_decode, blocks vs segments; then moe_rows' timing for 512 and 4096 rows.
// --bench-decode-tp8 [q4] [iters]: no data needed. Times the decode MoE of 40 layers on one device, as card 7 of TP8
// (run_bench_decode_tp): fixed picks, 144 distinct expert blobs per layer, no profiling queue, no wire.
// --bench-decode-tp4 [q4] [iters]: the same for 20 layers of 576-column shards, as card 3 of TP4 (one PP2 x TP4 stage).
// --tp4-sum-time: no data needed. Cards 0-3 (one socket). Times and checks the TP4 decode sum kernels alone, with no MoE
// before them (run_tp4_sum_time). It is here because the wire test does not link moe.cpp.
// Device: the first GPU of the SYCL selector (ZE_AFFINITY_MASK picks the card). No data: prints [SKIP] and passes.
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <sycl/sycl.hpp>

#include "../src/kernels/moe/moe_iq_launch.hpp"
#include "xenithium/arch/deepseek41/mxfp4_e8m0_palette.hpp"
#include "xenithium/kernels/comm/wire.hpp"
#include "xenithium/kernels/moe/iq_compact.hpp"
#include "xenithium/kernels/moe/moe.hpp"
#include "xenithium/kernels/moe/moe_iq.hpp"
#include "xenithium/kernels/pack.hpp"
#include "xenithium/kernels/residual/mhc.hpp"
#include "xenithium/rt/fabric.hpp"

namespace xenithium::kernels {
decltype(pair_reduce_mhc_post_pre) moe_reduce_mhc_post_pre;  // moe.cpp
}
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

constexpr int H = 5120, I = 2304, Ic = I / 2, GB = H / 256, DB = I / 256, kXRows = 32, kTopk = 6, kSlots = 7, kE = 384;
constexpr uint32_t kMagic = 0x45514958;  // "XIQE"
constexpr int kHdrBytes = 128;
constexpr double kBound = 2.5e-4, kBoundQ8 = 5e-5, kBoundVar = 1e-9;
// moe_rows' DPAS path (bf16 activations) vs moe_iq_ref: bf16 rounding of the scaled weights, g, u, h and the card's y
// (GLM's test_moe_iq kBoundDp).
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
    case k::IqType::iq2_xxs: return "iq2_xxs";
    case k::IqType::iq2_xs: return "iq2_xs";
    case k::IqType::iq2_s: return "iq2_s";
    case k::IqType::iq3_xxs: return "iq3_xxs";
    case k::IqType::q3_k: return "q3_k";
    case k::IqType::mxfp4: return "mxfp4";
    case k::IqType::iq1_m: return "iq1_m";
    default: return "?";
  }
}

// The GGUF bytes of one expert (gate | up | down, whole rows: gate / up 20 blocks, down 9 blocks).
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

// The card blob of card c: gate and up rows c x 1152 .. + 1151, and of every down row the 5 blocks from dn_first(c).
std::vector<uint8_t> card_blob(const Expert &e, const k::IqBlobLayout &l, int c) {
  std::vector<uint8_t> b(l.stride, 0);
  const size_t gub = static_cast<size_t>(Ic) * l.gu_row_bytes();
  std::memcpy(b.data() + l.gate, e.G() + static_cast<size_t>(c) * Ic * GB * e.gbs(), gub);
  std::memcpy(b.data() + l.up, e.U() + static_cast<size_t>(c) * Ic * GB * e.gbs(), gub);
  for (int n = 0; n < H; ++n)
    std::memcpy(b.data() + l.down + static_cast<size_t>(n) * l.dn_row_bytes(), e.D() + (static_cast<size_t>(n) * DB + l.dn_first(c)) * e.dbs(),
                l.dn_row_bytes());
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

k::MoeShape ds_shape() {
  k::MoeShape s;
  s.hidden = H, s.inter = I, s.experts = kE, s.topk = kTopk, s.shared_inter = I;
  s.cards = 2, s.tp = true, s.iq = true, s.act_clamp = kClamp;
  return s;
}

std::string cfg_name(const k::IqConfig &c) {
  char b[64];
  std::snprintf(b, sizeof b, "%d,%d,%d,%d,%d", c.lookup, c.signs, c.rows, c.nb, c.groups);
  return b;
}

// The variants of a type (lookup 1 / 3 only for iq1_m: it has no sign bits).
std::vector<k::IqConfig> gu_cfgs(k::IqType t) {
  if (t == k::IqType::iq1_m) return {{}, {1, 1}, {0, 0, 16}};
  return {{}, {1, 1}, {2, 1}, {3, 1}, {1, 2}, {3, 2}, {4, 2}, {0, 0, 16}};
}
std::vector<k::IqConfig> dn_cfgs(k::IqType t) {
  std::vector<k::IqConfig> v = t == k::IqType::iq1_m ? std::vector<k::IqConfig>{{}, {3, 1}}
                                                     : std::vector<k::IqConfig>{{}, {1, 1}, {1, 2}, {2, 1}, {3, 1}, {3, 2}, {4, 2}};
  // The lookup / sign variants run 8 rows per work-item. Geometry: rows 2 (default) / 4 / 8, groups 4 (default) / 2 / 8 / 16.
  const std::vector<k::IqConfig> geo = {{0, 0, 0, 0, 2}, {0, 0, 0, 0, 8}, {0, 0, 0, 0, 16}, {0, 0, 4}, {0, 0, 4, 0, 8},
                                        {0, 0, 8}, {0, 0, 8, 0, 2}, {0, 0, 8, 0, 8}};
  v.insert(v.end(), geo.begin(), geo.end());
  return v;
}

// ---- moe_iq_ref with int8 activations (groups of 32: the kernels' rule) --------------------------------------------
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

// moe_iq_ref's math with x and h rounded to int8 in groups of 32. A card's 1,152 h values start a 32-group (card 1's
// window starts with 128 zeros), so the global h in groups of 32 gives the same codes. Card c's down columns: the
// 1,280 values of its 5 blocks, from column c x h_pad.
void ref_q8(const k::IqBlobLayout &l, const k::IqExpertView &c0, const k::IqExpertView &c1, int rows, const float *x, float *y) {
  std::vector<float> xq(static_cast<size_t>(rows) * H), h(static_cast<size_t>(rows) * I), wg(H), wu(H), wd(I), w5(l.dn_k());
  for (size_t i = 0; i < xq.size(); ++i) xq[i] = bfr(x[i]);
  for (int r = 0; r < rows; ++r) quant_groups(xq.data() + static_cast<size_t>(r) * H, H, 32);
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
        h[static_cast<size_t>(r) * I + cd * Ic + j] = bfr(static_cast<float>(gg / (1.0 + std::exp(-gg)) * uu));
      }
    }
  for (int r = 0; r < rows; ++r) quant_groups(h.data() + static_cast<size_t>(r) * I, I, 32);
  for (int n = 0; n < H; ++n) {
    for (int cd = 0; cd < 2; ++cd) {
      k::iq_dequant_row(l.dn, v[cd]->down + static_cast<size_t>(n) * v[cd]->dn_stride, w5.data(), l.dn_k());
      std::copy_n(w5.data() + cd * l.h_pad, Ic, wd.data() + cd * Ic);
    }
    for (int r = 0; r < rows; ++r) {
      const float *hr = h.data() + static_cast<size_t>(r) * I;
      double a = 0;
      for (int kk = 0; kk < I; ++kk) a += static_cast<double>(hr[kk]) * wd[kk];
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

const int kLayers[4] = {0, 10, 23, 39};

int run_q8_host(const std::string &dir) {
  for (int layer : kLayers) {
    const std::vector<float> x = read_x(dir, layer);
    Expert ex;
    if (!load_expert(dir, layer, 0, ex) || x.empty()) {
      std::printf("[SKIP] q8-host: no test data for layer %d\n", layer);
      continue;
    }
    const k::IqBlobLayout l = k::iq_tp_layout(H, I, 2, ex.gu, ex.dn);
    const auto b0 = card_blob(ex, l, 0), b1 = card_blob(ex, l, 1);
    const auto v0 = k::iq_view(l, b0.data()), v1 = k::iq_view(l, b1.data());
    for (int rows : {1, 8, 32}) {
      const size_t n = static_cast<size_t>(rows) * H;
      std::vector<float> yref(n), y8(n);
      k::moe_iq_ref(l, v0, v1, kClamp, rows, x.data(), yref.data());
      ref_q8(l, v0, v1, rows, x.data(), y8.data());
      std::printf("q8-host layer %d expert 0 (%s / %s) rows %d: NMSE of int8 x, h (groups of 32) vs moe_iq_ref %.3g\n", layer, type_name(ex.gu),
                  type_name(ex.dn), rows, nmse_of(y8.data(), yref.data(), n));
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
  ~Dev() { sycl::free(sc.route, q), sycl::free(sc.h, q), sycl::free(sc.partial, q), sycl::free(x, q); }
};

void set_x(Dev &d, const std::vector<float> &x, int rows) {
  std::vector<bf16> xb(static_cast<size_t>(d.kM) * H, bf16(0.f));
  for (size_t i = 0; i < static_cast<size_t>(rows) * H; ++i) xb[i] = bf16(x[i]);
  d.q.memcpy(d.x, xb.data(), xb.size() * sizeof(bf16)).wait();
}

// ---- moe_rows' list paths (moe_iq_rows_*: the prompt path, DPAS) --------------------------------------------------
// x rows by the row map; y (bf16, one per card: MoeShape::card 0, then 1) summed over the cards vs moe_iq_ref.
// - segments of <= 16 rows (a work-group per segment): expert 0 rows 0-15 and 16-31; expert 1 the odd rows (16) and
//   rows 2, 7, 11, 20, 29; an expert of the other pass (null blob: its y must stay 7 + 7).
// - blocks of <= 32 rows (MoeRowsScratch blk), 32-row tiles: expert 0 rows 0-31; expert 1 the odd rows and rows 2, 7,
//   11, 20, 29 (21 rows); the null-blob expert.
// - blocks of 64 rows (moe_iq_rows_*_dpas, blk_rows 64: moe_rows_picks' kernel for passes with >= 64 picks per expert):
//   the same blocks.
// h (dn_k = 1,280 columns) is filled with 7 first: the pad columns of every computed row must be 0 after gate_up.
// XEN_IQ_ROWS=dp4a has no DeepSeek kernel: it must throw.
void run_rows(sycl::queue &q, k::MoeShape s, const k::MoeWeights &w, const std::vector<float> &x, const std::vector<float> (&yref)[2], uint8_t *(&blob)[2][2],
              int layer) {
  struct Seg {
    int e;
    std::vector<int> rows;
  };
  Seg a{0, {}}, b{0, {}}, c{1, {}}, d{1, {2, 7, 11, 20, 29}}, z{2, {0, 1, 2}}, ab{0, {}}, cd{1, {}};
  for (int r = 0; r < 16; ++r) a.rows.push_back(r), b.rows.push_back(16 + r), c.rows.push_back(2 * r + 1);
  for (int r = 0; r < 32; ++r) ab.rows.push_back(r);
  cd.rows = c.rows, cd.rows.insert(cd.rows.end(), d.rows.begin(), d.rows.end());
  const std::vector<Seg> segs = {a, b, c, d, z}, blks = {ab, cd, z};
  const int HK = w.iq.dn_k();
  bf16 *x32 = sycl::malloc_device<bf16>(static_cast<size_t>(kXRows) * H, q);
  {
    std::vector<bf16> xb(static_cast<size_t>(kXRows) * H);
    for (size_t i = 0; i < xb.size(); ++i) xb[i] = bf16(x[i]);
    q.memcpy(x32, xb.data(), xb.size() * sizeof(bf16)).wait();
  }
  const uint8_t **tab = sycl::malloc_device<const uint8_t *>(3, q);
  // mode 0: moe_iq_rows_* (segments or blocks of 32); 1: moe_iq_rows_*_dpas with blocks of 64 rows; 2: dp4a (must throw)
  auto pass = [&](const std::vector<Seg> &lst, bool blocks, int mode, const char *what) {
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
    rs.h = sycl::malloc_device<bf16>(static_cast<size_t>(npos) * HK, q);
    rs.y = sycl::malloc_device<bf16>(static_cast<size_t>(npos) * H, q);
    q.memcpy(rs.seg, ent.data(), ent.size() * 4).wait();
    q.memcpy(rs.seg_n, lstn.data(), 64).wait();
    q.memcpy(rs.row, rowmap.data(), rowmap.size() * 4).wait();
    if (blocks) rs.blk = rs.seg, rs.blk_n = rs.seg_n;  // the same entries as the block list
    std::vector<float> ysum(static_cast<size_t>(npos) * H, 0.f);
    std::vector<bf16> yb(static_cast<size_t>(npos) * H), hb(static_cast<size_t>(npos) * HK);
    int pad_bad = 0;
    bool threw = false;
    for (int cc = 0; cc < 2; ++cc) {
      s.card = cc;
      const uint8_t *t[3] = {blob[cc][0], blob[cc][1], nullptr};
      q.memcpy(tab, t, sizeof t).wait();
      k::MoeWeights wl = w;
      wl.blobs = tab;
      q.fill(rs.y, bf16(7.f), static_cast<size_t>(npos) * H).wait();
      q.fill(rs.h, bf16(7.f), static_cast<size_t>(npos) * HK).wait();
      if (mode == 2) {
        setenv("XEN_IQ_ROWS", "dp4a", 1);
        try {
          k::moe_iq_rows_gate_up(q, s, max_lst, x32, wl, rs, 0);
        } catch (const std::invalid_argument &) {
          threw = true;
        }
        unsetenv("XEN_IQ_ROWS");
        break;
      }
      if (mode == 1) {
        k::moe_iq_rows_gate_up_dpas(q, s, max_lst, x32, wl, rs, true, 64);
        k::moe_iq_rows_down_dpas(q, s, max_lst, wl, rs, true, 64);
      } else {
        k::moe_iq_rows_gate_up(q, s, max_lst, x32, wl, rs, blocks ? max_lst : 0);
        k::moe_iq_rows_down(q, s, max_lst, wl, rs, blocks ? max_lst : 0);
      }
      q.wait();
      q.memcpy(yb.data(), rs.y, yb.size() * 2).wait();
      for (size_t i = 0; i < yb.size(); ++i) ysum[i] += static_cast<float>(yb[i]);
      q.memcpy(hb.data(), rs.h, hb.size() * 2).wait();
      const int pad_at = cc == 0 ? Ic : 0;
      int pos = 0;
      for (const Seg &g : lst)
        for (size_t i = 0; i < g.rows.size(); ++i, ++pos)
          if (g.e != 2)
            for (int j = 0; j < w.iq.h_pad; ++j) pad_bad += static_cast<float>(hb[static_cast<size_t>(pos) * HK + pad_at + j]) != 0.f;
    }
    s.card = 0;
    if (mode == 2) {
      CHECK(threw, "layer %d moe_rows %s: XEN_IQ_ROWS=dp4a must refuse the DeepSeek layout", layer, what);
      std::printf("  moe_rows %-26s refused: %s\n", what, threw ? "yes" : "NO");
    } else {
      double num = 0, den = 0;
      bool skip_ok = true;
      int pos = 0;
      for (const Seg &g : lst)
        for (int r : g.rows) {
          const float *py = ysum.data() + static_cast<size_t>(pos++) * H;
          if (g.e == 2) {
            for (int n = 0; n < H; ++n) skip_ok &= py[n] == 14.f;
            continue;
          }
          const float *y = yref[g.e].data() + static_cast<size_t>(r) * H;
          for (int n = 0; n < H; ++n) {
            const double df = static_cast<double>(py[n]) - y[n];
            num += df * df, den += static_cast<double>(y[n]) * y[n];
          }
        }
      const double nmse = den > 0 ? num / den : num;
      CHECK(nmse <= kBoundDp && std::isfinite(nmse), "layer %d moe_rows %s: NMSE %.3g > %.0e", layer, what, nmse, kBoundDp);
      CHECK(skip_ok, "layer %d moe_rows %s: the null-blob entry's y changed", layer, what);
      CHECK(pad_bad == 0, "layer %d moe_rows %s: %d h pad values are not 0", layer, what, pad_bad);
      std::printf("  moe_rows %-26s (%zu entries, %d positions)  NMSE %.3g, h pad values not 0: %d\n", what, lst.size(), npos, nmse, pad_bad);
    }
    sycl::free(rs.seg, q), sycl::free(rs.seg_n, q), sycl::free(rs.row, q), sycl::free(rs.h, q), sycl::free(rs.y, q);
  };
  pass(segs, false, 0, "DPAS segments");
  pass(blks, true, 0, "DPAS blocks");
  pass(blks, true, 1, "DPAS blocks of 64 rows");
  pass(segs, false, 2, "XEN_IQ_ROWS=dp4a");
  sycl::free(tab, q), sycl::free(x32, q);
}

// ---- the test ------------------------------------------------------------------------------------------------------
int run_test(sycl::queue &q, const std::string &dir) {
  const int exps[2] = {0, 200}, steps[2] = {1, 8};
  bool any = false;
  for (int layer : kLayers) {
    Expert ex[2];
    const std::vector<float> x = read_x(dir, layer);
    if (!load_expert(dir, layer, exps[0], ex[0]) || !load_expert(dir, layer, exps[1], ex[1]) || x.empty()) {
      std::printf("[SKIP] layer %d: no test data in %s\n", layer, dir.c_str());
      continue;
    }
    any = true;
    k::MoeShape s = ds_shape();
    k::MoeWeights w;
    w.iq = k::iq_tp_layout(H, I, 2, ex[0].gu, ex[0].dn);
    std::vector<float> yref[2], yq8[2];
    for (int e = 0; e < 2; ++e) {
      const auto b0 = card_blob(ex[e], w.iq, 0), b1 = card_blob(ex[e], w.iq, 1);
      const auto v0 = k::iq_view(w.iq, b0.data()), v1 = k::iq_view(w.iq, b1.data());
      yref[e].resize(static_cast<size_t>(kXRows) * H);  // 32 rows: moe_rows' list paths (the first 8: the decode steps)
      yq8[e].resize(static_cast<size_t>(8) * H);
      k::moe_iq_ref(w.iq, v0, v1, kClamp, kXRows, x.data(), yref[e].data());
      ref_q8(w.iq, v0, v1, 8, x.data(), yq8[e].data());
    }
    uint8_t *blob[2][2];
    for (int c = 0; c < 2; ++c)
      for (int e = 0; e < 2; ++e) {
        const auto b = card_blob(ex[e], w.iq, c);
        blob[c][e] = sycl::malloc_device<uint8_t>(b.size(), q);
        q.memcpy(blob[c][e], b.data(), b.size()).wait();
      }
    std::printf("layer %d: gate/up %s, down %s (dn_nb %d, h_pad %d)\n", layer, type_name(w.iq.gu), type_name(w.iq.dn), w.iq.dn_nb(), w.iq.h_pad);
    for (int rows : steps) {
      const int kM = rows <= 4 ? 4 : 8;
      Dev d(q, s, kM);
      set_x(d, x, rows);
      // 7 slots: expert u % 2; slot u takes row r when (r + u) % 3 != 2 (every row when rows == 1); slot 6 = pool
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
      int pad_bad = 0;
      auto run = [&](const k::IqConfig &gc, const k::IqConfig &dc, std::vector<float> &part) {
        part.assign(d.p_elems, 0.f);
        std::vector<float> one(d.p_elems);
        std::vector<bf16> hb(static_cast<size_t>(kSlots - 1) * kM * d.HW);
        for (int c = 0; c < 2; ++c) {
          s.card = c;
          for (int u = 0; u < kSlots; ++u) rt.blob[u] = u == kSlots - 1 ? nullptr : blob[c][u % 2];
          q.memcpy(d.sc.route, &rt, sizeof rt).wait();
          q.fill(d.sc.partial, 7.f, d.p_elems).wait();  // the pool slot must keep this
          q.fill(d.sc.h, bf16(7.f), d.h_elems).wait();  // a pad column not zeroed by gate_up would change y
          k::moe_iq_gate_up(q, s, kM, rows, d.x, w, d.sc, kSlots, gc);
          k::moe_iq_down(q, s, kM, rows, w, d.sc, kSlots, dc);
          q.wait();
          q.memcpy(one.data(), d.sc.partial, d.p_elems * 4).wait();
          for (size_t i = 0; i < d.p_elems; ++i) part[i] += one[i];
          q.memcpy(hb.data(), d.sc.h, hb.size() * sizeof(bf16)).wait();
          const int pad_at = c == 0 ? Ic : 0;
          for (int u = 0; u < kSlots - 1; ++u)
            for (int r = 0; r < rows; ++r)
              if (mask[u] >> r & 1u)
                for (int j = 0; j < w.iq.h_pad; ++j) pad_bad += static_cast<float>(hb[(static_cast<size_t>(u) * kM + r) * d.HW + pad_at + j]) != 0.f;
        }
        s.card = 0;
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
            const float *y = yref[u % 2].data() + static_cast<size_t>(r) * H, *y8 = yq8[u % 2].data() + static_cast<size_t>(r) * H;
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
        CHECK(pad_bad == 0, "layer %d rows %d %s: %d h pad values are not 0", layer, rows, what, pad_bad);
        pad_bad = 0;
        return std::pair<double, double>{nmse, nmse8};
      };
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
      std::vector<float> part, def;
      for (const auto &gc : gu_cfgs(w.iq.gu)) {
        run(gc, {}, part);
        const std::string what = "gate_up " + cfg_name(gc);
        const auto e = score(part, what.c_str());
        double nv = 0;
        if (def.empty()) def = part;
        else nv = check_var(part, def, what.c_str());
        std::printf("  rows %d  gate_up %-11s down default    NMSE %.3g (vs int8-act ref %.3g; vs default %.3g)\n", rows, cfg_name(gc).c_str(), e.first,
                    e.second, nv);
      }
      const auto dcs = dn_cfgs(w.iq.dn);
      for (size_t i = 1; i < dcs.size(); ++i) {
        run({}, dcs[i], part);
        const std::string what = "down " + cfg_name(dcs[i]);
        const auto e = score(part, what.c_str());
        const double nv = check_var(part, def, what.c_str());
        std::printf("  rows %d  gate_up default    down %-11s NMSE %.3g (vs int8-act ref %.3g; vs default %.3g)\n", rows, cfg_name(dcs[i]).c_str(), e.first,
                    e.second, nv);
      }
      {  // XEN_IQ_PREQ=0: the work-items quantise x and h themselves (the same rule, so the same bits)
        setenv("XEN_IQ_PREQ", "0", 1);
        run({}, {}, part);
        unsetenv("XEN_IQ_PREQ");
        const auto e = score(part, "XEN_IQ_PREQ=0");
        const double nv = check_var(part, def, "XEN_IQ_PREQ=0");
        std::printf("  rows %d  XEN_IQ_PREQ=0 (work-items quantise)  NMSE %.3g (vs int8-act ref %.3g; vs default %.3g)\n", rows, e.first, e.second, nv);
      }
    }
    run_rows(q, s, w, x, yref, blob, layer);
    for (auto &bc : blob)
      for (auto *b : bc) sycl::free(b, q);
  }
  if (!any) {
    std::printf("[SKIP] moe-iq-ds: no test data\n");
    return 0;
  }
  std::printf("%s: %d checks, %d failures\n", g_failures ? "FAIL" : "PASS", g_checks, g_failures);
  return g_failures ? 1 : 0;
}

// ---- the benches ---------------------------------------------------------------------------------------------------
double median(std::vector<double> v) {
  std::sort(v.begin(), v.end());
  return v.empty() ? 0 : v[v.size() / 2];
}
double ev_t0(const sycl::event &e) { return static_cast<double>(e.get_profiling_info<sycl::info::event_profiling::command_start>()); }
double ev_t1(const sycl::event &e) { return static_cast<double>(e.get_profiling_info<sycl::info::event_profiling::command_end>()); }
int bench_iters() { return std::getenv("XEN_IQ_BENCH_ITERS") ? std::atoi(std::getenv("XEN_IQ_BENCH_ITERS")) : 100; }

int run_bench(sycl::queue &q, const std::string &dir, int layer) {
  Expert ex[2];
  const std::vector<float> x = read_x(dir, layer);
  if (!load_expert(dir, layer, 0, ex[0]) || !load_expert(dir, layer, 200, ex[1]) || x.empty()) {
    std::printf("[SKIP] bench: no test data for layer %d\n", layer);
    return 0;
  }
  const k::MoeShape s = ds_shape();
  k::MoeWeights w;
  w.iq = k::iq_tp_layout(H, I, 2, ex[0].gu, ex[0].dn);
  std::printf("bench layer %d: gate/up %s, down %s, card blob %zu bytes, card 0, 1 row x 6 experts\n", layer, type_name(w.iq.gu), type_name(w.iq.dn), w.iq.bytes);
  constexpr int kSets = 2, kN = kTopk;
  std::vector<uint8_t *> blobs;
  for (int i = 0; i < kSets * kN; ++i) {
    const auto b = card_blob(ex[i % 2], w.iq, 0);
    blobs.push_back(sycl::malloc_device<uint8_t>(b.size(), q));
    q.memcpy(blobs.back(), b.data(), b.size()).wait();
  }
  const int kM = 4, rows = 1, iters = bench_iters();
  Dev d(q, s, kM);
  set_x(d, x, rows);
  k::MoeRoute rt[kSets];
  for (int set = 0; set < kSets; ++set) {
    rt[set] = k::MoeRoute{};
    rt[set].count = kN;
    for (int u = 0; u < kN; ++u) rt[set].blob[u] = blobs[set * kN + u], rt[set].mask[u] = 1u;
  }
  k::MoeRoute *drt = sycl::malloc_device<k::MoeRoute>(kSets, q);
  q.memcpy(drt, rt, sizeof rt).wait();
  auto time = [&](const k::IqConfig &gc, const k::IqConfig &dc, double &tg, double &td) {
    std::vector<double> g, dn;
    for (int it = -10; it < iters; ++it) {
      k::MoeScratch sc = d.sc;
      sc.route = drt + (it & 1);
      sycl::event pg, pd;
      const sycl::event eg = k::moe_iq_gate_up(q, s, kM, rows, d.x, w, sc, kN, gc, &pg);
      sycl::event ed = k::moe_iq_down(q, s, kM, rows, w, sc, kN, dc, &pd);
      ed.wait();
      if (it >= 0) g.push_back(ev_t1(eg) - ev_t0(pg)), dn.push_back(ev_t1(ed) - ev_t0(pd));
    }
    tg = median(g) / 1e3, td = median(dn) / 1e3;
  };
  double tg0 = 0, td0 = 0, best_g = 1e30, best_d = 1e30;
  std::string bg, bd;
  for (const auto &gc : gu_cfgs(w.iq.gu)) {
    double tg, td;
    time(gc, {}, tg, td);
    if (gc.lookup == 0 && gc.rows == 0) tg0 = tg, td0 = td;
    if (tg < best_g) best_g = tg, bg = cfg_name(gc);
    std::printf("  gate_up %-11s %8.1f us   (down default %8.1f us)\n", cfg_name(gc).c_str(), tg, td);
  }
  const auto dcs = dn_cfgs(w.iq.dn);
  for (size_t i = 0; i < dcs.size(); ++i) {
    double tg, td;
    time({}, dcs[i], tg, td);
    if (td < best_d) best_d = td, bd = cfg_name(dcs[i]);
    if (i) std::printf("  down    %-11s %8.1f us\n", cfg_name(dcs[i]).c_str(), td);
  }
  std::printf("  default gate_up + down: %.1f us. Fastest: gate_up %s %.1f + down %s %.1f = %.1f us (each with its pre-quant launch)\n", tg0 + td0,
              bg.c_str(), best_g, bd.c_str(), best_d, best_g + best_d);
  {
    setenv("XEN_IQ_PREQ", "0", 1);
    double tg, td;
    time({}, {}, tg, td);
    unsetenv("XEN_IQ_PREQ");
    std::printf("  XEN_IQ_PREQ=0 (work-items quantise): gate_up %.1f + down %.1f = %.1f us\n", tg, td, tg + td);
  }
  sycl::free(drt, q);
  for (auto *b : blobs) sycl::free(b, q);
  return 0;
}

// The whole moe_decode of card 0's TP2 half on one device (see the header).
// Card 0's TP2 half on one device: cards = 1 with inter = 1152 (card 0's TP2 blob is bit-equal to a 1-card blob of inter
// 1152), 384 distinct expert blobs (copies of the 2 test experts), bf16 router of random weights (sqrt_softplus_norm,
// bias, scale 1.5, floor 1e-20), int8 shared expert of 2,304 columns (the whole shared expert).
struct HalfCard {
  sycl::queue &q;
  std::vector<void *> mem;
  k::MoeShape s;
  k::MoeWeights w;
  std::vector<float> x;
  static constexpr int SI = I;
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
    s.hidden = H, s.inter = Ic, s.experts = kE, s.topk = kTopk, s.shared_inter = SI;
    s.cards = 1, s.card = 0, s.tp = true, s.iq = true, s.act_clamp = kClamp;
    s.route = k::MoeRouteMode::sqrt_softplus_norm, s.route_scale = 1.5f, s.route_floor = 1e-20f, s.route_bias = true, s.shared_gate = false;
    w.iq = k::iq_tp_layout(H, Ic, 1, ex[0].gu, ex[0].dn);
    const k::IqBlobLayout l2 = k::iq_tp_layout(H, I, 2, ex[0].gu, ex[0].dn);
    if (l2.gate != w.iq.gate || l2.up != w.iq.up || l2.down != w.iq.down || l2.bytes != w.iq.bytes || l2.dn_nb() != w.iq.dn_nb() || l2.h_pad != w.iq.h_pad)
      throw std::runtime_error("card 0's TP2 layout differs from the 1-card layout of inter 1152");
    std::vector<const uint8_t *> table(kE);
    for (int e = 0; e < kE; ++e) {
      const auto b = card_blob(ex[e % 2], l2, 0);
      table[e] = static_cast<const uint8_t *>(up(b.data(), b.size()));
    }
    w.blobs = static_cast<const uint8_t *const *>(up(table.data(), kE * sizeof(void *)));
    std::mt19937 rng(1234);
    std::normal_distribution<float> nd(0.f, 0.02f);
    std::vector<uint16_t> rbits(static_cast<size_t>(kE) * H);
    for (auto &v : rbits) {
      const bf16 b(nd(rng));
      std::memcpy(&v, &b, 2);
    }
    std::vector<uint16_t> rp(k::dense_packed_elems(kE, H));
    k::pack_dense_bf16(rbits.data(), kE, H, rp.data());
    w.router = k::DenseWeights{up(rp.data(), rp.size() * 2), nullptr, k::DenseKind::bf16, kE, H};
    std::uniform_real_distribution<float> ub(0.f, 0.05f);
    std::vector<float> bias(kE);
    for (auto &v : bias) v = ub(rng);
    w.route_bias = static_cast<const float *>(up(bias.data(), kE * 4));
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
    sc.logits = static_cast<float *>(dev(static_cast<size_t>(kXRows) * kE * 4));
    sc.route = static_cast<k::MoeRoute *>(dev(sizeof(k::MoeRoute)));
    sc.h = static_cast<bf16 *>(dev(k::moe_h_elems(s) * 2));
    sc.partial = static_cast<float *>(dev(k::moe_partial_elems(s) * 4));
    return sc;
  }
  // moe_rows' scratch for m rows: the IQ path reads no xq / xs / hq / hs / xr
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
    rs.blk = static_cast<int32_t *>(dev(std::max<size_t>(z.blk * 4, 64)));
    rs.blk_n = static_cast<int32_t *>(dev(64));
    rs.h = static_cast<bf16 *>(dev(z.h * 2));
    rs.y = static_cast<bf16 *>(dev(z.y * 2));
    rs.sgu = static_cast<float *>(dev(z.sgu * 4));
    rs.sh = static_cast<bf16 *>(dev(z.sh * 2));
    rs.sy = static_cast<float *>(dev(z.sy * 4));
    return rs;
  }
};

int run_bench_decode(sycl::queue &q, const std::string &dir, int layer) {
  HalfCard hc(q);
  if (!hc.build(dir, layer, "bench-decode")) return 0;
  const k::MoeShape &s = hc.s;
  const k::MoeWeights &w = hc.w;
  constexpr int SI = HalfCard::SI;
  k::MoeScratch sc = hc.decode_scratch();
  const bf16 *dx = hc.rows_x(kXRows);
  bf16 *out = static_cast<bf16 *>(hc.dev(static_cast<size_t>(kXRows) * H * 2));
  const int iters = bench_iters();
  std::printf("bench-decode layer %d (%s / %s): card 0's TP2 half (cards 1, inter %d), %d blobs, shared %d (whole), local combine\n", layer,
              type_name(w.iq.gu), type_name(w.iq.dn), Ic, kE, SI);
  for (int rows : {1, 4}) {
    std::vector<double> span, router, route, comb, rgu, sgu, rdn, sdn;
    for (int it = -10; it < iters; ++it) {
      const bf16 *xi = dx + static_cast<size_t>((it + 10) % (kXRows - rows + 1)) * H;  // a different x row each step: the route changes
      const k::MoeEvents e = k::moe_decode(q, s, rows, xi, w, sc, nullptr, 0, out, 0, 0, nullptr);
      q.wait();
      if (it < 0) continue;
      span.push_back(ev_t1(e.combine) - ev_t0(e.router));
      router.push_back(ev_t1(e.router) - ev_t0(e.router));
      route.push_back(ev_t1(e.route) - ev_t0(e.route));
      comb.push_back(ev_t1(e.combine) - ev_t0(e.combine));
      // iq: e.gate_up / e.down are the shared slot's launches. The routed IQ launches (with their pre-quant) run before each.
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

// ---- --rows-check [layer]: moe_rows with iq (the prompt path, DPAS) on the half card vs moe_decode, and its timing ----
// 64 rows (the 32 test rows, then test rows plus noise). moe_rows' topk vs moe_route on moe_rows' own logits: ids and
// weights bit for bit (sqrt_softplus_norm, bias, scale, floor). y vs moe_decode in steps of 8 rows: NMSE <= 2.5e-4 (the
// decode's int8 rounding). Blocks vs segments: bit for bit. Then the timing for 512 and 4096 rows (no checks).
int run_rows_check(sycl::queue &q, const std::string &dir, int layer) {
  HalfCard hc(q);
  if (!hc.build(dir, layer, "rows-check")) return 0;
  constexpr int M = 64, K = kTopk, St = 8;
  bf16 *dx = hc.rows_x(M);
  bf16 *odec = static_cast<bf16 *>(hc.dev(static_cast<size_t>(M) * H * 2));
  bf16 *orow = static_cast<bf16 *>(hc.dev(static_cast<size_t>(M) * H * 2));
  std::printf("rows-check layer %d (%s / %s): card 0's TP2 half, %d rows\n", layer, type_name(hc.w.iq.gu), type_name(hc.w.iq.dn), M);
  {
    k::MoeScratch sc = hc.decode_scratch();
    std::vector<int32_t> dids(static_cast<size_t>(M) * K), rids(dids.size()), lids(dids.size());
    std::vector<float> rtw(dids.size()), ltw(dids.size());
    for (int r0 = 0; r0 < M; r0 += St) {
      k::moe_decode(q, hc.s, St, dx + static_cast<size_t>(r0) * H, hc.w, sc, nullptr, 0, odec + static_cast<size_t>(r0) * H, 0, 0, nullptr);
      k::MoeRoute rt;
      q.memcpy(&rt, sc.route, sizeof rt).wait();
      for (int r = 0; r < St; ++r)
        for (int j = 0; j < K; ++j) dids[static_cast<size_t>(r0 + r) * K + j] = rt.ids[r][j];
    }
    const k::MoeRowsScratch rs = hc.rows_scratch(M);
    k::moe_rows(q, hc.s, M, dx, hc.w, rs, nullptr, 0, orow);  // DPAS, blocks of <= 32 rows (the default)
    q.wait();
    q.memcpy(rids.data(), rs.ids, rids.size() * 4);
    q.memcpy(rtw.data(), rs.topw, rtw.size() * 4).wait();
    for (int r0 = 0; r0 < M; r0 += St) {
      k::moe_route(q, hc.s, St, rs.logits + static_cast<size_t>(r0) * hc.w.router.n, hc.w.router.n, hc.w.blobs, sc.route, hc.w.route_bias);
      k::MoeRoute rt;
      q.memcpy(&rt, sc.route, sizeof rt).wait();
      for (int r = 0; r < St; ++r)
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
    const std::vector<bf16> ydec = rd(odec), yb = rd(orow);
    k::MoeRowsScratch rs2 = rs;
    rs2.blk = nullptr, rs2.blk_n = nullptr;
    k::moe_rows(q, hc.s, M, dx, hc.w, rs2, nullptr, 0, orow);  // segments of <= 16 rows
    const std::vector<bf16> ys = rd(orow);
    int bs_diff = 0;
    for (size_t i = 0; i < yb.size(); ++i) bs_diff += std::memcmp(&yb[i], &ys[i], 2) != 0;
    const double nd = nmse_bf(yb, ydec);
    std::printf("rows-check layer %d: moe_rows DPAS vs moe_decode (%d x %d rows) NMSE %.3g; route vs moe_route: %d ids, %d weights differ (of %d); "
                "ids vs moe_decode's own logits: %d differ (info); blocks vs segments: %d of %zu differ\n",
                layer, M / St, St, nd, id_diff, tw_diff, M * K, dec_diff, bs_diff, yb.size());
    CHECK(nd <= kBound && std::isfinite(nd), "rows-check L%d: DPAS vs moe_decode NMSE %.3g > %.0e", layer, nd, kBound);
    CHECK(bs_diff == 0, "rows-check L%d: DPAS blocks vs segments: %d values differ", layer, bs_diff);
  }
  const int iters = std::max(3, bench_iters() / 10);
  for (int mode = 0; mode < 2; ++mode)  // DPAS blocks (the default), DPAS segments
    for (int m : {512, 4096}) {
      bf16 *xm = hc.rows_x(m);
      bf16 *om = static_cast<bf16 *>(hc.dev(static_cast<size_t>(m) * H * 2));
      k::MoeRowsScratch rs = hc.rows_scratch(m);
      if (mode > 0) rs.blk = nullptr, rs.blk_n = nullptr;
      std::vector<double> span, gu, dn;
      for (int it = -2; it < iters; ++it) {
        const k::MoeEvents e = k::moe_rows(q, hc.s, m, xm, hc.w, rs, nullptr, 0, om);
        q.wait();
        if (it < 0) continue;
        span.push_back(ev_t1(e.combine) - ev_t0(e.router));
        gu.push_back(ev_t1(e.gate_up) - ev_t0(e.gate_up));
        dn.push_back(ev_t1(e.down) - ev_t0(e.down));
      }
      std::printf("  moe_rows %-14s %4d rows: span %.2f ms (iq gate_up %.2f, down %.2f; medians of %d), %.1f us per row\n",
                  mode == 0 ? "DPAS blocks" : "DPAS segments", m, median(span) / 1e6, median(gu) / 1e6, median(dn) / 1e6, iters, median(span) / 1e3 / m);
    }
  std::printf("%s: %d checks, %d failures\n", g_failures ? "FAIL" : "PASS", g_checks, g_failures);
  return g_failures ? 1 : 0;
}

// ---- --bench-decode-tp8 [q4] [iters]: the routed decode MoE of 40 layers on one card, as card 7 of TP8 -----------------
// ---- --bench-decode-tp4 [q4] [iters]: 20 layers as card 3 of TP4 (576 columns), half of the 40 layers in the same mix ---
// A step of R rows has 6 R (row, expert) pairs over U unique experts. U sets the bytes a step must read, R / U sets how
// often one decoded weight is used. The live paths need a queue without profiling, so the time is the wall clock of 40
// moe_decode calls and one wait. The combine stays pending (no wire). "fixed" is the same step with null blobs: router,
// route, shared expert and activation quantization. GB/s counts each unique expert's blob once, against the whole time.
// Parity: every row of a step vs the same row in a 1-row step, on every live partial of the first layer of each format.
struct Tp8Run {
  k::IqType gu, dn;
  int layers;
};
using IqT = k::IqType;
const std::vector<Tp8Run> kIq3Layers = {  // UD-IQ3_XXS, layers 0 to 39
    {IqT::iq2_xxs, IqT::mxfp4, 3}, {IqT::iq2_xs, IqT::mxfp4, 2},   {IqT::iq2_s, IqT::mxfp4, 5},
    {IqT::iq3_xxs, IqT::mxfp4, 5}, {IqT::iq2_s, IqT::q3_k, 5},     {IqT::iq3_xxs, IqT::mxfp4, 5},
    {IqT::q3_k, IqT::mxfp4, 10},   {IqT::iq3_xxs, IqT::q3_k, 4},   {IqT::q3_k, IqT::q3_k, 1},
};
const std::vector<Tp8Run> kQ4Layers = {{IqT::mxfp4, IqT::mxfp4, 40}};  // UD-Q4_K_XL
// TP4 shards are twice as large. 40 layers of 144 Q4 experts would take 26 GB of the card, so TP4 has 20: one PP2 stage.
const std::vector<Tp8Run> kIq3HalfLayers = {
    {IqT::iq2_xxs, IqT::mxfp4, 1}, {IqT::iq2_xs, IqT::mxfp4, 1}, {IqT::iq2_s, IqT::mxfp4, 3},  {IqT::iq3_xxs, IqT::mxfp4, 5},
    {IqT::iq2_s, IqT::q3_k, 2},    {IqT::q3_k, IqT::mxfp4, 5},   {IqT::iq3_xxs, IqT::q3_k, 2}, {IqT::q3_k, IqT::q3_k, 1},
};
const std::vector<Tp8Run> kQ4HalfLayers = {{IqT::mxfp4, IqT::mxfp4, 20}};
constexpr int kTp8Blobs = 144, kTp8Rows = 64;
constexpr double kB70GBs = 604.0;

struct Tp8Case {
  int rows, uniq;
  bool zipf;
};
// 1, 4, 8 rows per expert at R = 16, 64, 64. Then R = 48 (288 pairs) over U. U = 98 cannot take 4 or 8 rows per expert:
// that is 392 or 784 pairs, and 64 rows have 384. R = 32 is a PP2 x TP4 step with three draft tokens, here on a TP8 shard.
const std::vector<Tp8Case> kTp8Cases = {
    {4, 15, true},   {16, 41, true},  {24, 50, true},   {32, 61, true},   {48, 80, true},   {48, 98, true},  {64, 98, true},
    {16, 96, false}, {64, 96, false}, {64, 48, false},  {48, 36, false},  {48, 64, false}, {48, 98, false}, {48, 144, false},
};
// PP2 x TP4 runs 8 of 16 streams per step: R = 32 with three draft tokens, 48 with five. Then 1, 2, 2 and 8 rows per expert.
const std::vector<Tp8Case> kTp4Cases = {
    {16, 41, true}, {24, 50, true}, {32, 61, true}, {48, 98, true}, {16, 96, false}, {32, 96, false}, {48, 144, false}, {48, 36, false},
};
// Every expert of a case has mr rows.
struct Tp8Bucket {
  int mr;
  Tp8Case c;
};
const std::vector<Tp8Bucket> kTp8Buckets = {{1, {16, 96, false}}, {2, {48, 144, false}}, {4, {64, 96, false}}, {8, {64, 48, false}}};
const std::vector<Tp8Bucket> kTp4Buckets = {{1, {16, 96, false}}, {2, {32, 96, false}}, {2, {48, 144, false}}, {4, {48, 72, false}}, {8, {48, 36, false}}};

// `rows` x 6 expert ids, each of `uniq` experts at least once and at most once per row. zipf: the pairs above one per
// expert follow 1 / rank. Every expert goes to the rows with the most open picks, so any such count list fits.
std::vector<int32_t> tp8_picks(int rows, int uniq, bool zipf, uint32_t seed) {
  std::mt19937 rng(seed);
  std::vector<int> count(uniq, 1), id(kTp8Blobs), open(rows, kTopk), order(rows);
  int left = rows * kTopk - uniq;
  if (zipf) {
    std::vector<double> cdf(uniq);
    double z = 0;
    for (int i = 0; i < uniq; ++i) cdf[i] = z += 1.0 / (i + 1);
    while (left > 0) {
      const double t = rng() / 4294967296.0 * z;
      const auto i = std::min<size_t>(std::upper_bound(cdf.begin(), cdf.end(), t) - cdf.begin(), uniq - 1);
      if (count[i] < rows) ++count[i], --left;
    }
  } else {
    for (int i = 0; i < left; ++i) ++count[i % uniq];
  }
  std::iota(id.begin(), id.end(), 0);
  std::shuffle(id.begin(), id.end(), rng);
  std::iota(order.begin(), order.end(), 0);
  std::vector<int32_t> picks(static_cast<size_t>(rows) * kTopk);
  for (int u = 0; u < uniq; ++u) {
    std::shuffle(order.begin(), order.end(), rng);
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return open[a] > open[b]; });
    for (int j = 0; j < count[u]; ++j) {
      const int r = order[j];
      picks[static_cast<size_t>(r) * kTopk + (kTopk - open[r])] = id[u];
      --open[r];
    }
  }
  return picks;
}

// The production layout of a TP4 or TP8 blob: packed MXFP4 panels and compact Q3_K down rows.
k::IqBlobLayout tp8_layout(int cards, IqT gu, IqT dn) {
  auto l = k::iq_tp_layout(H, I, cards, gu, dn, true);
  if (gu == IqT::mxfp4 || dn == IqT::mxfp4)
    k::mxgpu::configure(l, gu == IqT::mxfp4 ? k::mxgpu::packed_bytes(l.inter_c(), H / 32) : 0,
                        dn == IqT::mxfp4 ? k::mxgpu::packed_bytes(H, l.dn_nb()) : 0);
  return l;
}

// One valid blob with random codes. Every FP16 block scale is 0.01, every MXFP4 panel has four exponents.
std::vector<uint8_t> tp8_blob(const k::IqBlobLayout &l, int card, std::mt19937 &rng) {
  auto fill = [&](IqT t, size_t bytes) {
    std::vector<uint8_t> b((bytes + 3) / 4 * 4);
    for (size_t i = 0; i < b.size(); i += 4) {
      const uint32_t v = static_cast<uint32_t>(rng());
      std::memcpy(b.data() + i, &v, 4);
    }
    const size_t step = static_cast<size_t>(k::iq_native_bytes(t));
    for (size_t i = 0; i < bytes; i += step) {
      if (t == IqT::mxfp4) {
        b[i] = static_cast<uint8_t>(121 + i / step % 4);
      } else {
        uint8_t *d = b.data() + i + (t == IqT::q3_k ? 108 : 0);
        d[0] = 0x1f, d[1] = 0x21;
      }
    }
    return b;
  };
  std::vector<uint8_t> out(l.stride, 0);
  const size_t grb = static_cast<size_t>(l.gu_row_bytes()), drb = static_cast<size_t>(l.dn_row_bytes());
  for (const size_t at : {l.gate, l.up}) {
    const auto m = fill(l.gu, l.inter_c() * grb);
    if (l.mx_gu) k::mxgpu::pack(m.data(), grb, l.inter_c(), H / 32, out.data() + at, l.up - l.gate);
    else std::memcpy(out.data() + at, m.data(), l.inter_c() * grb);
  }
  const auto m = fill(l.dn, H * drb);
  if (l.mx_dn) {
    k::mxgpu::pack(m.data(), drb, H, l.dn_nb(), out.data() + l.down, l.bytes - l.down);
  } else {
    for (int n = 0; n < H; ++n)
      k::iq_pack_down_row(l, card, m.data() + n * drb, out.data() + l.down + static_cast<size_t>(n) * l.device_dn_row_bytes());
  }
  return out;
}

// The decode of a pass of mr rows, as the grouped kernels choose it at 9 to 64 rows (moe.cpp: sparse, iqk::kDotGateRows).
std::string tp8_path(IqT t, int mr, bool gate) {
  const bool live = t == IqT::iq3_xxs || t == IqT::iq3_s || t == IqT::q3_k || t == IqT::mxfp4;
  const int dot = gate ? (live || t == IqT::iq2_xs || t == IqT::iq2_s ? 4 : 1) : live ? 2 : 1;
  return std::string(mr <= dot ? "dp4a" : "dpas") + "x" + std::to_string(mr);
}

int run_bench_decode_tp(sycl::queue &q, int cards, bool q4, int iters) {
  const bool tp4 = cards == 4;
  const int card = cards - 1;
  const std::string name = "bench-decode-tp" + std::to_string(cards);
  const auto &runs = tp4 ? (q4 ? kQ4HalfLayers : kIq3HalfLayers) : q4 ? kQ4Layers : kIq3Layers;
  HalfCard hc(q);  // owns the device memory
  std::mt19937 rng(20261222);
  std::normal_distribution<float> nd(0.f, 1.f);

  k::MoeShape s;
  s.hidden = H, s.inter = I, s.experts = kE, s.topk = kTopk, s.shared_inter = I;
  s.cards = cards, s.card = card, s.tp = true, s.iq = true, s.act_clamp = kClamp, s.rows_cap = kTp8Rows;
  s.route = k::MoeRouteMode::sqrt_softplus_norm, s.route_scale = 1.5f, s.route_floor = 1e-20f;
  s.shared_gate = false, s.shared_split = true;

  k::MoeWeights base;
  {
    std::vector<uint16_t> bits(static_cast<size_t>(kE) * H), packed(k::dense_packed_elems(kE, H));
    for (auto &v : bits) {
      const bf16 b(0.02f * nd(rng));
      std::memcpy(&v, &b, 2);
    }
    k::pack_dense_bf16(bits.data(), kE, H, packed.data());
    base.router = k::DenseWeights{hc.up(packed.data(), packed.size() * 2), nullptr, k::DenseKind::bf16, kE, H};
    auto i8 = [&](int n, int cols) {
      std::vector<int8_t> codes(k::dense_packed_elems(n, cols));
      for (auto &v : codes) v = static_cast<int8_t>(static_cast<int>(rng() % 15) - 7);
      const std::vector<float> scale(n, 0.001f);
      return k::DenseWeights{hc.up(codes.data(), codes.size()), static_cast<const float *>(hc.up(scale.data(), scale.size() * 4)),
                             k::DenseKind::i8, n, cols};
    };
    base.shared_gu = i8(2 * s.shared_w(), H);
    base.shared_down = i8(H, s.shared_w());
  }

  // Expert e of a layer holds one of six random blobs (e % 6), at its own address.
  std::vector<k::MoeWeights> layer;
  std::vector<int> first;  // each run's first layer
  size_t mix_bytes = 0;    // one expert in every layer
  for (const auto &run : runs) {
    k::MoeWeights w = base;
    w.iq = tp8_layout(cards, run.gu, run.dn);
    const size_t st = w.iq.stride;
    std::vector<uint8_t> host(st * kTopk);
    for (int i = 0; i < kTopk; ++i) {
      const auto b = tp8_blob(w.iq, card, rng);
      std::memcpy(host.data() + i * st, b.data(), st);
    }
    first.push_back(static_cast<int>(layer.size()));
    for (int l = 0; l < run.layers; ++l) {
      auto *mem = sycl::malloc_device<uint8_t>(st * kTp8Blobs, q);
      if (!mem) throw std::runtime_error(name + ": no device memory for the blobs");
      hc.mem.push_back(mem);
      for (int e = 0; e < kTp8Blobs; e += kTopk) q.memcpy(mem + e * st, host.data(), host.size());
      std::vector<const uint8_t *> table(kE, nullptr);
      for (int e = 0; e < kTp8Blobs; ++e) table[e] = mem + e * st;
      w.blobs = static_cast<const uint8_t *const *>(hc.up(table.data(), table.size() * sizeof(void *)));
      layer.push_back(w);
      mix_bytes += w.iq.bytes;
    }
    q.wait_and_throw();
  }
  const int nl = static_cast<int>(layer.size());
  const std::vector<const uint8_t *> none(kE, nullptr);
  const auto *null_blobs = static_cast<const uint8_t *const *>(hc.up(none.data(), none.size() * sizeof(void *)));

  // A 1-row step reads the row's whole 4-row shape.
  std::vector<bf16> xb(static_cast<size_t>(kTp8Rows + 4) * H);
  for (size_t i = 0; i < xb.size(); ++i) xb[i] = bf16(0.08f * nd(rng) * (i % 509 == 3 ? 25.f : 1.f));
  const auto *dx = static_cast<const bf16 *>(hc.up(xb.data(), xb.size() * sizeof(bf16)));

  k::MoeWire wire;
  wire.quad.card = s.card, wire.quad.cards = s.cards;
  wire.quad.inbox.fill(static_cast<uint32_t *>(hc.dev(k::moe_wire_words(s) * sizeof(uint32_t))));
  k::MoeCombine pending;
  k::MoeScratch sc;
  sc.pending = &pending;
  sc.logits = static_cast<float *>(hc.dev(static_cast<size_t>(kTp8Rows) * kE * sizeof(float)));
  sc.route = static_cast<k::MoeRoute *>(hc.dev(sizeof(k::MoeRoute)));
  q.memset(sc.route, 0, sizeof(k::MoeRoute));
  sc.h = static_cast<bf16 *>(hc.dev(k::moe_h_elems(s) * sizeof(bf16)));
  sc.partial = static_cast<float *>(hc.dev(k::moe_partial_elems(s) * sizeof(float)));
  auto *picks = static_cast<int32_t *>(hc.dev(static_cast<size_t>(nl) * kTp8Rows * kTopk * sizeof(int32_t)));
  auto layer_picks = [&](int l) { return picks + static_cast<size_t>(l) * kTp8Rows * kTopk; };

  auto step = [&](int l, int rows, const bf16 *x, const int32_t *ids, bool null) {
    k::MoeWeights w = layer[l];
    if (null) w.blobs = null_blobs;
    s.selected_experts = ids;
    pending = {};
    return k::moe_decode(q, s, rows, x, w, sc, &wire, 0, nullptr);
  };
  // The live routed partials of the last step: [rows][6][hidden] in the row's slot order, and their expert ids.
  auto rt = std::make_unique<k::MoeRoute>();
  auto read = [&](int rows, float *y, int32_t *ids) {
    q.memcpy(rt.get(), sc.route, sizeof(k::MoeRoute)).wait_and_throw();
    const int kM = k::row_shape(rows);
    for (int r = 0; r < rows; ++r) {
      if (rt->row_n[r] != kTopk) throw std::runtime_error(name + ": a row lost an expert");
      for (int j = 0; j < kTopk; ++j) {
        const int u = rt->row_slot[r][j];
        const size_t entry = rows > k::kStepRows32 ? static_cast<size_t>(r) * (kTopk + 1) + j : static_cast<size_t>(u) * kM + r;
        ids[r * kTopk + j] = rt->expert[u];
        q.memcpy(y + (static_cast<size_t>(r) * kTopk + j) * H, sc.partial + entry * H, H * sizeof(float));
      }
    }
    q.wait_and_throw();
  };
  // Median wall time in ms of one step over `list` (each layer with its own picks).
  auto time = [&](const std::vector<int> &list, int rows, bool null, int n) {
    std::vector<double> ms;
    for (int it = -2; it < n; ++it) {
      const auto t0 = std::chrono::steady_clock::now();
      for (int l : list) step(l, rows, dx, layer_picks(l), null);
      q.wait_and_throw();
      const std::chrono::duration<double, std::milli> dt = std::chrono::steady_clock::now() - t0;
      if (it >= 0) ms.push_back(dt.count());
    }
    return median(ms);
  };

  // {route, gate/up, down} in ms over `list`, median step. The host waits for each launch's event, so the queue needs no
  // profiling and the kernels stay the live ones. Each part includes one wake-up of the host. gate/up and down include
  // the shared expert's launch.
  auto split = [&](const std::vector<int> &list, int rows, int n) {
    std::vector<double> part[3];
    for (int it = -1; it < n; ++it) {
      double sum[3] = {};
      for (int l : list) {
        auto t0 = std::chrono::steady_clock::now();
        k::MoeEvents e = step(l, rows, dx, layer_picks(l), false);
        auto lap = [&](int i) {
          const auto t1 = std::chrono::steady_clock::now();
          sum[i] += std::chrono::duration<double, std::milli>(t1 - t0).count();
          t0 = t1;
        };
        e.router.wait(), e.route.wait(), lap(0);
        e.gate_up.wait(), lap(1);
        e.down.wait(), lap(2);
      }
      q.wait_and_throw();
      for (int i = 0; i < 3 && it >= 0; ++i) part[i].push_back(sum[i]);
    }
    return std::array<double, 3>{median(part[0]), median(part[1]), median(part[2])};
  };
  auto run_list = [&](size_t i) {  // 40 launches of one format
    std::vector<int> list(40);
    for (int j = 0; j < 40; ++j) list[j] = first[i] + j % runs[i].layers;
    return list;
  };

  std::printf("%s %s: card %d of %d, %d layers, %d blobs per layer, %.2f MB per expert (mean), %d steps per case\n",
              name.c_str(), q4 ? "UD-Q4_K_XL" : "UD-IQ3_XXS", card, cards, nl, kTp8Blobs, mix_bytes / 1e6 / nl, iters);

  // Row r of blob i in a 1-row step: ref[run][r][i][hidden].
  std::vector<std::vector<float>> ref(runs.size());
  {
    int32_t ids[kTopk];
    std::iota(ids, ids + kTopk, 0);
    const auto *six = static_cast<const int32_t *>(hc.up(ids, sizeof ids));
    for (size_t i = 0; i < runs.size(); ++i) {
      ref[i].resize(static_cast<size_t>(kTp8Rows) * kTopk * H);
      for (int r = 0; r < kTp8Rows; ++r) {
        step(first[i], 1, dx + static_cast<size_t>(r) * H, six, false);
        read(1, ref[i].data() + static_cast<size_t>(r) * kTopk * H, ids);
        CHECK(std::is_sorted(ids, ids + kTopk) && ids[0] == 0 && ids[kTopk - 1] == kTopk - 1, "%s: 1-row slot order", name.c_str());
      }
    }
  }

  std::vector<int> all(nl);
  std::iota(all.begin(), all.end(), 0);
  double fixed[kTp8Rows + 1] = {};
  std::vector<float> y(static_cast<size_t>(kTp8Rows) * kTopk * H);
  std::vector<int32_t> ids(static_cast<size_t>(kTp8Rows) * kTopk);
  auto load = [&](const Tp8Case &c) {
    std::vector<int32_t> p(static_cast<size_t>(nl) * kTp8Rows * kTopk, 0);
    for (int l = 0; l < nl; ++l) {
      const auto one = tp8_picks(c.rows, c.uniq, c.zipf, 7919u * l + 31u * c.rows + c.uniq);
      std::copy(one.begin(), one.end(), p.begin() + static_cast<size_t>(l) * kTp8Rows * kTopk);
    }
    q.memcpy(picks, p.data(), p.size() * sizeof(int32_t)).wait_and_throw();
  };
  std::printf("   R    U  picks    pairs  pairs/U      ms   fixed  us/pair    GB/s  of 604  partials vs 1-row steps\n");
  for (const auto &c : tp4 ? kTp4Cases : kTp8Cases) {
    load(c);
    size_t diff = 0, total = 0;
    double max_abs = 0;
    uint64_t hash = 1469598103934665603ull;
    std::string kinds;  // the formats that are not bit-exact
    for (size_t i = 0; i < runs.size(); ++i) {
      step(first[i], c.rows, dx, layer_picks(first[i]), false);
      read(c.rows, y.data(), ids.data());
      double num = 0, den = 0;
      size_t bad = 0;
      for (int e = 0; e < c.rows * kTopk; ++e) {
        const float *a = y.data() + static_cast<size_t>(e) * H;
        const float *b = ref[i].data() + (static_cast<size_t>(e / kTopk) * kTopk + ids[e] % kTopk) * H;
        for (int n = 0; n < H; ++n) {
          uint32_t v;
          std::memcpy(&v, a + n, 4);
          hash = (hash ^ v) * 1099511628211ull;
          bad += std::memcmp(a + n, b + n, 4) != 0;
          const double d = static_cast<double>(a[n]) - b[n];
          max_abs = std::max(max_abs, std::fabs(d));
          num += d * d, den += static_cast<double>(b[n]) * b[n];
        }
      }
      CHECK(den > 0 && num <= kBoundVar * den, "%s R=%d U=%d %s/%s: NMSE %.3g vs 1-row steps", name.c_str(), c.rows, c.uniq,
            type_name(runs[i].gu), type_name(runs[i].dn), den > 0 ? num / den : -1.0);
      if (bad) kinds += std::string(kinds.empty() ? "" : ",") + type_name(runs[i].gu) + "/" + type_name(runs[i].dn);
      diff += bad, total += static_cast<size_t>(c.rows) * kTopk * H;
    }
    if (fixed[c.rows] == 0) fixed[c.rows] = time(all, c.rows, true, iters);
    const double ms = time(all, c.rows, false, iters), gbs = c.uniq * static_cast<double>(mix_bytes) / 1e6 / ms;
    const int pairs = c.rows * kTopk;
    std::printf("  %2d  %3d  %-7s  %5d  %7.2f  %6.2f  %6.2f  %7.2f  %6.1f  %5.1f%%  ", c.rows, c.uniq, c.zipf ? "zipf" : "uniform", pairs,
                static_cast<double>(pairs) / c.uniq, ms, fixed[c.rows], (ms - fixed[c.rows]) * 1e3 / nl / pairs, gbs, 100 * gbs / kB70GBs);
    if (diff) std::printf("%zu of %zu differ, max_abs_err %.3g (%s)", diff, total, max_abs, kinds.c_str());
    else std::printf("bit-exact, max_abs_err 0");
    const auto part = split(all, c.rows, 3);
    std::printf(", hash %016llx  gate_up_ms %.2f  down_ms %.2f\n", static_cast<unsigned long long>(hash), part[1], part[2]);
  }

  // The formats on their own: a run's layers in turn, 40 launches, so the cost of each decoder shows.
  for (const auto &fc : tp4 ? std::vector<Tp8Case>{{32, 61, true}, {48, 98, true}} : std::vector<Tp8Case>{{48, 98, true}}) {
    load(fc);
    std::printf("  by format, R %d, U %d, zipf, 40 launches:\n", fc.rows, fc.uniq);
    for (size_t i = 0; i < runs.size(); ++i) {
      const auto list = run_list(i);
      const double ms = time(list, fc.rows, false, std::max(3, iters / 2)), mb = layer[first[i]].iq.bytes / 1e6;
      const auto part = split(list, fc.rows, 3);
      std::printf("    L%02d  %-7s / %-5s  %.2f MB per expert  %6.2f ms  %7.2f us/pair  %6.1f GB/s  gate_up_ms %6.2f  down_ms %6.2f\n", first[i],
                  type_name(runs[i].gu), type_name(runs[i].dn), mb, ms, (ms - fixed[fc.rows]) * 1e3 / 40 / (fc.rows * kTopk),
                  fc.uniq * 40 * mb / ms, part[1], part[2]);
    }
  }

  // One pass width at a time: every expert has mr rows, so each line is the cost of one kernel path.
  std::printf("  by rows per expert, 40 launches, us per expert pass without the null-blob step:\n");
  for (const auto &b : tp4 ? kTp4Buckets : kTp8Buckets) {
    load(b.c);
    for (size_t i = 0; i < runs.size(); ++i) {
      const auto part = split(run_list(i), b.c.rows, 3);
      const double ms = part[0] + part[1] + part[2];
      std::printf("    %d rows (R %d, U %3d)  L%02d  %-7s / %-5s  gate_up_ms %6.2f %s  down_ms %6.2f %s  route_ms %5.2f  %6.2f us/pass\n", b.mr,
                  b.c.rows, b.c.uniq, first[i], type_name(runs[i].gu), type_name(runs[i].dn), part[1], tp8_path(runs[i].gu, b.mr, true).c_str(), part[2],
                  tp8_path(runs[i].dn, b.mr, false).c_str(), part[0], (ms - fixed[b.c.rows]) * 1e3 / 40 / b.c.uniq);
    }
  }
  std::printf("%s: %d checks, %d failures\n", g_failures ? "FAIL" : "PASS", g_checks, g_failures);
  return g_failures ? 1 : 0;
}

// The TP4 decode sums as a step runs them: 40 back to back in a recorded graph per card, the parity alternating. The hot
// inbox set is prewarmed and takes the copy path. The cold set is not, so its sums take the mailbox kernels. Every sum has
// the same partials, so each block must be the host's bf16((p0 + p1) + (p2 + p3)) on every card.
int run_tp4_sum_time(const xenithium::l0::Loader &loader) {
  namespace sx = sycl::ext::oneapi::experimental;
  constexpr int kC = 4, kCap = 64, kSums = 40, kReplays = 5, kRounds = 7, kMoeSums = 18;
  constexpr size_t kElems = static_cast<size_t>(kCap) * H;
  if (loader.size() < kC) {
    std::printf("[SKIP] --tp4-sum-time: %zu card(s) visible\n", loader.size());
    return 0;
  }
  xenithium::Fabric f(loader, {0, 1, 2, 3}, false);
  k::mhc_cache_set(true);
  k::MhcShape s;
  s.hidden = H, s.rows_cap = kCap, s.eps = 1e-6f, s.norm_eps = 1e-20f, s.lag_pre = true;

  std::mt19937 rng(2828);
  std::normal_distribution<float> nd(0.f, 1.f);
  std::vector<float> parts[kC], base(k::kMhcMixes), norm(H);
  std::vector<bf16> h_res(4 * kElems), fn(static_cast<size_t>(k::kMhcMixes) * 4 * H), want(kElems);
  const float scale[3] = {0.06f, 0.045f, 0.09f};
  for (auto &v : h_res) v = nd(rng);
  for (auto &v : fn) v = nd(rng) * 0.03f;
  for (auto &v : base) v = nd(rng);
  for (auto &v : norm) v = 1.f + 0.2f * nd(rng);
  for (auto &p : parts) {
    p.resize(kElems);
    for (auto &v : p) v = nd(rng);
  }
  for (size_t i = 0; i < kElems; ++i) {
    volatile float lo = parts[0][i] + parts[1][i], hi = parts[2][i] + parts[3][i];  // volatile: no reassociation
    want[i] = bf16(lo + hi);
  }

  struct Card {
    float *part, *norm;
    bf16 *out, *res, *x;
    k::MhcMix *mix;
    k::MhcWeights weights;
    k::MhcScratch scratch;
    k::PairWire hot, cold;
  } cards[kC];
  std::vector<void *> mem;
  k::WireQuad hot, cold;
  hot.cards = cold.cards = kC;
  const size_t inbox_bytes = k::pair_wire_words(H, kC) * sizeof(uint32_t);
  for (int c = 0; c < kC; ++c) {
    auto &q = f.compute(c);
    const auto upload = [&](const void *src, size_t bytes, size_t alloc_bytes = 0) {
      mem.push_back(f.alloc(c, std::max(bytes, alloc_bytes)));
      if (src) q.memcpy(mem.back(), src, bytes).wait();
      else q.memset(mem.back(), 0, bytes).wait();
      return mem.back();
    };
    Card &b = cards[c];
    b.part = static_cast<float *>(upload(parts[c].data(), kElems * sizeof(float)));
    b.norm = static_cast<float *>(upload(norm.data(), H * sizeof(float)));
    b.out = static_cast<bf16 *>(upload(nullptr, kElems * sizeof(bf16)));
    b.res = static_cast<bf16 *>(upload(h_res.data(), h_res.size() * sizeof(bf16)));
    b.x = static_cast<bf16 *>(upload(nullptr, kElems * sizeof(bf16)));
    b.mix = static_cast<k::MhcMix *>(upload(nullptr, kCap * sizeof(k::MhcMix)));
    // 16 MiB, like the model's weight blocks: mhc packs the weights of a smaller allocation again on every call.
    b.weights = {static_cast<bf16 *>(upload(fn.data(), fn.size() * sizeof(bf16), size_t(16) << 20)),
                 static_cast<float *>(upload(base.data(), base.size() * sizeof(float))),
                 static_cast<float *>(upload(scale, sizeof scale))};
    b.scratch.part = static_cast<float *>(upload(nullptr, k::mhc_part_floats(s) * sizeof(float)));
    b.scratch.count = static_cast<uint32_t *>(upload(nullptr, k::mhc_count_words(s) * sizeof(uint32_t)));
    b.hot.error = b.cold.error = static_cast<uint32_t *>(upload(nullptr, 4096));
    b.hot.wait_cycles = b.cold.wait_cycles = 2800000000ull;
    for (k::WireQuad *w : {&hot, &cold}) {
      w->inbox[c] = static_cast<uint32_t *>(f.alloc_mailbox(c, inbox_bytes));
      mem.push_back(w->inbox[c]);
      k::pair_wire_init(q, H, w->inbox[c], kC).wait();
    }
  }
  bool ready = true;
  for (int c = 0; c < kC; ++c) {
    Card &b = cards[c];
    b.hot.quad = hot, b.cold.quad = cold;
    b.hot.quad.card = b.cold.quad.card = c;
    b.hot.inbox = hot.inbox[c], b.cold.inbox = cold.inbox[c];
    ready = k::prewarm_quad_ce(f.compute(c), b.hot.quad) && ready;
  }
  for (int c = 0; c < kC; ++c) ready = ready && k::quad_ce_ready(f.compute(c), cards[c].hot.quad) && !k::quad_ce_ready(f.compute(c), cards[c].cold.quad);
  CHECK(ready, "the prewarmed inbox set must have the copy path and the other set must not");
  if (!ready) return 1;

  constexpr const char *kArms[] = {"mHC alone",
                                   "copy path, sum and mHC (attention, and MoE from 12 rows)",
                                   "MoE mailbox kernel, sum and mHC (MoE before)",
                                   "attention mailbox kernel, sum and mHC",
                                   "copy path, sum alone",
                                   "mailbox kernels, sum alone"};
  constexpr int kArmCount = static_cast<int>(std::size(kArms));
  const auto submit = [&](int c, int arm, int rows, int parity) {
    auto &q = f.compute(c);
    const Card &b = cards[c];
    if (arm == 0) k::mhc_post_pre(q, s, rows, b.res, b.out, b.weights, b.scratch, b.norm, b.x, b.mix, b.mix);
    else if (arm >= 4) k::pair_reduce(q, rows, H, b.part, arm == 4 ? &b.hot : &b.cold, parity, b.out);
    else
      (arm == 2 ? k::moe_reduce_mhc_post_pre : k::pair_reduce_mhc_post_pre)(q, rows, H, b.part, arm == 1 ? b.hot : b.cold, parity, b.out, s, b.res, b.weights,
                                                                           b.scratch, b.norm, b.x, b.mix, b.mix);
  };
  for (const int rows : {4, 16, 24, 32}) {
    double best[kArmCount]{};
    for (int arm = 0; arm < kArmCount; ++arm) {
      std::printf("[RUN] rows %d, %s\n", rows, kArms[arm]);
      const size_t n = static_cast<size_t>(rows) * H;
      for (int c = 0; c < kC; ++c) {  // the eager mixer also packs the weights before a graph records
        auto &q = f.compute(c);
        q.memcpy(cards[c].res, h_res.data(), h_res.size() * sizeof(bf16));
        k::mhc_pre(q, s, rows, cards[c].res, cards[c].weights, cards[c].scratch, cards[c].norm, cards[c].x, cards[c].mix);
        submit(c, 0, rows, 0);
        if (arm) q.memset(cards[c].out, 0, n * sizeof(bf16));
      }
      f.drain();
      std::vector<sx::command_graph<sx::graph_state::executable>> exec;
      for (int c = 0; c < kC; ++c) {
        sx::command_graph<sx::graph_state::modifiable> graph(f.compute(c).get_context(), f.compute(c).get_device());
        graph.begin_recording(f.compute(c));
        for (int i = 0; i < kSums; ++i) submit(c, arm, rows, i & 1);
        graph.end_recording();
        exec.push_back(graph.finalize());
      }
      std::vector<double> us;
      for (int round = 0; round <= kRounds; ++round) {
        const auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < kReplays; ++i)
          for (int c = 0; c < kC; ++c) f.compute(c).ext_oneapi_graph(exec[c]);
        f.drain();
        const double t = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / (kReplays * kSums);
        if (round) us.push_back(t);  // round 0 warms up
      }
      std::sort(us.begin(), us.end());
      best[arm] = us[us.size() / 2];
      size_t bad = 0;
      uint32_t timeouts = 0;
      for (int c = 0; c < kC; ++c) {
        std::vector<bf16> got(n);
        uint32_t e = 0;
        f.compute(c).memcpy(got.data(), cards[c].out, n * sizeof(bf16)).wait();
        f.compute(c).memcpy(&e, cards[c].hot.error, sizeof e).wait();
        timeouts += e != 0;
        for (size_t i = 0; arm && i < n; ++i) bad += std::memcmp(&got[i], &want[i], sizeof(bf16)) != 0;
      }
      CHECK(bad == 0 && timeouts == 0, "rows %d, %s: %zu words differ from the host's sum, %u cards timed out", rows, kArms[arm], bad, timeouts);
      if (timeouts) return 1;  // the inboxes are not empty any more
      std::printf("[TIME] rows %d, %s: median %.1f us, best %.1f us per call\n", rows, kArms[arm], best[arm], us.front());
    }
    if (rows >= 12)
      std::printf("[TIME] rows %d, MoE mailbox kernel less the copy path: %.1f us per call, %.2f ms per stage of %d deferred sums\n", rows, best[2] - best[1],
                  (best[2] - best[1]) * kMoeSums / 1000.0, kMoeSums);
  }
  for (void *p : mem) f.release(p);
  std::printf("%s: %d checks, %d failures\n", g_failures ? "FAIL" : "PASS", g_checks, g_failures);
  return g_failures ? 1 : 0;
}

}  // namespace

int main(int argc, char **argv) {
  if (argc > 1 && std::string(argv[1]) == "--tp4-sum-time") {
    std::setvbuf(stdout, nullptr, _IOLBF, 0);  // a crash or a timeout keeps the last [RUN] line
    unsetenv("XEN_WIRE_HOP1_BF16");            // the host's sum is the default wire's: fp32 partials
    try {
      return run_tp4_sum_time(xenithium::l0::Loader::open());
    } catch (const std::exception &e) {
      std::printf("[FAIL] exception: %s\n", e.what());
      return 1;
    }
  }
  const bool tp4 = argc > 1 && std::string(argv[1]) == "--bench-decode-tp4";
  if (tp4 || (argc > 1 && std::string(argv[1]) == "--bench-decode-tp8")) {  // no test data, no profiling (it turns the live paths off)
    const bool q4 = argc > 2 && std::string(argv[2]) == "q4";
    const int at = q4 ? 3 : 2;
    try {
      sycl::queue q{sycl::gpu_selector_v, sycl::property::queue::in_order()};
      std::printf("device: %s\n", q.get_device().get_info<sycl::info::device::name>().c_str());
      return run_bench_decode_tp(q, tp4 ? 4 : 8, q4, argc > at ? std::max(1, std::atoi(argv[at])) : 8);
    } catch (const std::exception &e) {
      std::printf("[FAIL] exception: %s\n", e.what());
      return 1;
    }
  }
  const char *env = std::getenv("XEN_DS_IQ_DATA");
  if (!env || !*env) {
    std::printf("[SKIP] moe-iq-ds: set XEN_DS_IQ_DATA to the DeepSeek IQ test data\n");
    return 0;
  }
  const std::string dir = env;
  if (argc > 1 && std::string(argv[1]) == "--q8-host") return run_q8_host(dir);  // before the queue: no GPU
  sycl::queue q{sycl::gpu_selector_v, sycl::property_list{sycl::property::queue::in_order(), sycl::property::queue::enable_profiling()}};
  std::printf("device: %s\n", q.get_device().get_info<sycl::info::device::name>().c_str());
  try {
    if (argc > 1 && std::string(argv[1]) == "--bench-decode") return run_bench_decode(q, dir, argc > 2 ? std::atoi(argv[2]) : 0);
    if (argc > 1 && std::string(argv[1]) == "--bench") return run_bench(q, dir, argc > 2 ? std::atoi(argv[2]) : 39);
    if (argc > 1 && std::string(argv[1]) == "--rows-check") return run_rows_check(q, dir, argc > 2 ? std::atoi(argv[2]) : 0);
    return run_test(q, dir);
  } catch (const std::exception &e) {
    std::printf("[FAIL] exception: %s\n", e.what());
    return 1;
  }
}
