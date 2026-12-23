// Xenithium · gate moe-cpu-iq-host: the CPU cold path's IQ kernels (moe_cpu_iq_gate_up / moe_cpu_iq_down) on real GLM-5.3
// experts, read in place from the GGUF (layers 3, 11, 12: IQ2_XXS + IQ3_XXS, IQ2_S + IQ4_XS, IQ2_XXS + IQ4_XS).
// Host only. For 1 and 8 rows and both cards' parts: AVX-512 and scalar give the same bits (h and y); a card blob gives
// the same bits as the GGUF in place (dn_stride differs); y (both cards summed) is within NMSE 1e-4 of the fp32 reference
// (moe_iq_ref). Inputs: XEN_MOE_IN (raw fp32 [rows][4096] file) if set, else heavy-tailed random rows. GGUF folder:
// $XEN_GLM_GGUF; those checks are skipped (exit 0) when it is unset or absent. First, with no GGUF (packed_down): the
// down kernel on the full slab's rows by card gives the bits of the GGUF order.
#include <sys/stat.h>

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <random>
#include <string>
#include <thread>
#include <vector>

#include "test_moe_cpu_iq_gguf.hpp"
#include "xenithium/kernels/moe/moe_cpu.hpp"
#include "xenithium/kernels/moe/moe_iq.hpp"

namespace k = xenithium::kernels;

namespace {

int g_checks = 0, g_failures = 0;
#define CHECK(cond, ...)                                 \
  do {                                                   \
    ++g_checks;                                          \
    if (!(cond)) {                                       \
      ++g_failures;                                      \
      std::printf("[FAIL] %s:%d: ", __FILE__, __LINE__); \
      std::printf(__VA_ARGS__);                          \
      std::printf("\n");                                 \
    }                                                    \
  } while (0)

constexpr int H = 4096, I = 2048, C = 2, Ic = I / C, E = 288;

uint16_t f2bf(float f) {
  uint32_t u;
  std::memcpy(&u, &f, 4);
  u += 0x7fffu + ((u >> 16) & 1u);
  return static_cast<uint16_t>(u >> 16);
}

k::IqType iq_of(uint32_t ggml) {
  switch (ggml) {
    case 14: return k::IqType::q6_k;
    case 16: return k::IqType::iq2_xxs;
    case 18: return k::IqType::iq3_xxs;
    case 21: return k::IqType::iq3_s;
    case 22: return k::IqType::iq2_s;
    case 23: return k::IqType::iq4_xs;
    default: return k::IqType::none;
  }
}

struct Expert {
  k::IqBlobLayout l;
  std::vector<uint8_t> gate, up, down;  // the whole expert, GGUF order
  k::IqExpertView gguf(int c) const {
    k::IqExpertView v;
    const size_t rb = static_cast<size_t>(l.gu_row_bytes());
    v.gate = gate.data() + static_cast<size_t>(c) * Ic * rb;
    v.up = up.data() + static_cast<size_t>(c) * Ic * rb;
    v.down = down.data() + static_cast<size_t>(c) * l.dn_row_bytes();
    v.dn_stride = static_cast<uint32_t>(2 * l.dn_row_bytes());
    return v;
  }
  std::vector<uint8_t> blob(int c) const {  // a card blob: [gate rows][up rows][down rows]
    std::vector<uint8_t> b(l.stride, 0);
    const k::IqExpertView v = gguf(c);
    const size_t gb = static_cast<size_t>(Ic) * l.gu_row_bytes();
    std::memcpy(b.data() + l.gate, v.gate, gb);
    std::memcpy(b.data() + l.up, v.up, gb);
    for (int n = 0; n < H; ++n) std::memcpy(b.data() + l.down + static_cast<size_t>(n) * l.dn_row_bytes(), v.down + static_cast<size_t>(n) * v.dn_stride, l.dn_row_bytes());
    return b;
  }
};

Expert load(const std::map<std::string, xen_test_gguf::Tensor> &ix, int layer, int e) {
  const auto &tg = ix.at("blk." + std::to_string(layer) + ".ffn_gate_exps.weight");
  const auto &tu = ix.at("blk." + std::to_string(layer) + ".ffn_up_exps.weight");
  const auto &td = ix.at("blk." + std::to_string(layer) + ".ffn_down_exps.weight");
  Expert x;
  x.l = k::iq_tp_layout(H, I, C, iq_of(tg.type), iq_of(td.type));
  const size_t gbytes = tg.bytes / E, dbytes = td.bytes / E;
  x.gate.resize(gbytes);
  x.up.resize(gbytes);
  x.down.resize(dbytes);
  xen_test_gguf::read_bytes(tg.file, tg.offset + static_cast<uint64_t>(e) * gbytes, x.gate.data(), gbytes);
  xen_test_gguf::read_bytes(tu.file, tu.offset + static_cast<uint64_t>(e) * gbytes, x.up.data(), gbytes);
  xen_test_gguf::read_bytes(td.file, td.offset + static_cast<uint64_t>(e) * dbytes, x.down.data(), dbytes);
  return x;
}

// One card's part with the kernels: h [32][Ic] and y [32][H] for the rows of `mask`
void run_card(k::MoeCpuIsa isa, const k::IqBlobLayout &l, const k::IqExpertView &v, float clamp, const std::vector<uint16_t> &xb, uint32_t mask,
              std::vector<uint16_t> &h, std::vector<float> &y) {
  h.assign(static_cast<size_t>(32) * Ic, 0);
  y.assign(static_cast<size_t>(32) * H, 0.f);
  k::moe_cpu_iq_gate_up(isa, l, v, clamp, xb.data(), H, mask, 0, Ic / 16, h.data());
  k::moe_cpu_iq_down(isa, l, v, h.data(), mask, 0, H / 16, y.data(), H);
}

std::vector<float> inputs(int rows) {
  std::vector<float> x(static_cast<size_t>(rows) * H);
  if (const char *p = std::getenv("XEN_MOE_IN")) {
    FILE *f = std::fopen(p, "rb");
    if (!f || std::fread(x.data(), sizeof(float), x.size(), f) != x.size()) {
      std::printf("[FAIL] XEN_MOE_IN %s: cannot read %d rows\n", p, rows);
      std::exit(1);
    }
    std::fclose(f);
    return x;
  }
  std::mt19937 rng(7);
  std::normal_distribution<float> nd(0.f, 1.f);
  for (int r = 0; r < rows; ++r)
    for (int i = 0; i < H; ++i) x[static_cast<size_t>(r) * H + i] = nd(rng) * (i % 509 == 3 ? 25.f : 1.f) * 0.08f;
  return x;
}

// The pool's fake store: slot m = experts[m], handle as IqExpertStore::handle, this card's part in place in the GGUF.
struct FakeStore {
  const std::vector<Expert> *x;
};
k::IqExpertView fake_resolve(void *ctx, uint64_t hd, int card) {
  const FakeStore &f = *static_cast<const FakeStore *>(ctx);
  return (*f.x)[(hd >> 32) & 0x7fffffffu].gguf(card);
}
uint64_t handle(int m, int e) { return 0x8000000000000000ull | (uint64_t(m) << 32) | uint32_t(e); }

// Golden data (llama.cpp's tensors of a run of the model, folder $XEN_MOE_GOLDEN): for layers 3, 11, 12 and
// tokens 0, 12, 24, 31, the routed sum sum_j w[t][j] expert_{topk[t][j]}(ffn_norm[t]) with the kernels (both card parts)
// against ffn_moe_out. llama.cpp quantises x to Q8_K for its IQ dot products, so the bound is looser: NMSE <= 1e-3. This
// also checks the GGUF offsets and the route's semantics (weights after the 2.5 scale). Reads up to about 0.7 GB.
bool read_raw(const std::string &p, void *dst, size_t n) {
  FILE *f = std::fopen(p.c_str(), "rb");
  const bool ok = f && std::fread(dst, 1, n, f) == n;
  if (f) std::fclose(f);
  return ok;
}
double mem_available_gib() {
  FILE *f = std::fopen("/proc/meminfo", "r");
  char line[256];
  double kb = 0;
  while (f && std::fgets(line, sizeof line, f))
    if (std::sscanf(line, "MemAvailable: %lf kB", &kb) == 1) break;
  if (f) std::fclose(f);
  return kb / (1024.0 * 1024.0);
}
void golden(const std::map<std::string, xen_test_gguf::Tensor> &ix, k::MoeCpuIsa isa, float clamp) {
  const char *env = std::getenv("XEN_MOE_GOLDEN");
  const std::string dir = env ? env : "";
  struct stat st;
  if (dir.empty() || stat((dir + "/INDEX.json").c_str(), &st) != 0) {
    std::printf("[SKIP] golden: no %s/INDEX.json (XEN_MOE_GOLDEN)\n", dir.c_str());
    return;
  }
  if (mem_available_gib() < 30) {
    std::printf("[SKIP] golden: MemAvailable %.1f GiB < 30\n", mem_available_gib());
    return;
  }
  constexpr int T = 32, K = 8;
  const int toks[4] = {0, 12, 24, 31};
  for (int layer : {3, 11, 12}) {
    const std::string L = "-" + std::to_string(layer);
    std::vector<float> xn(static_cast<size_t>(T) * H), wt(T * K), yo(static_cast<size_t>(T) * H);
    std::vector<int32_t> ids(T * K);
    if (!read_raw(dir + "/ffn_norm" + L + ".f32", xn.data(), xn.size() * 4) || !read_raw(dir + "/ffn_moe_topk" + L + ".i32", ids.data(), ids.size() * 4) ||
        !read_raw(dir + "/ffn_moe_weights_scaled" + L + ".f32", wt.data(), wt.size() * 4) ||
        !read_raw(dir + "/ffn_moe_out" + L + ".f32", yo.data(), yo.size() * 4)) {
      std::printf("[SKIP] golden layer %d: a file is missing or short\n", layer);
      continue;
    }
    std::map<int, Expert> cache;
    double num = 0, den = 0;
    for (int t : toks) {
      std::vector<uint16_t> xb(static_cast<size_t>(32) * H, 0);
      for (int i = 0; i < H; ++i) xb[i] = f2bf(xn[static_cast<size_t>(t) * H + i]);
      std::vector<double> y(H, 0.0);
      for (int j = 0; j < K; ++j) {
        const int e = ids[t * K + j];
        if (e < 0 || e >= E) {
          CHECK(false, "golden layer %d token %d: expert id %d", layer, t, e);
          return;
        }
        if (!cache.count(e)) cache.emplace(e, load(ix, layer, e));
        const Expert &x = cache.at(e);
        for (int c = 0; c < C; ++c) {
          std::vector<uint16_t> h;
          std::vector<float> yc;
          run_card(isa, x.l, x.gguf(c), clamp, xb, 1u, h, yc);
          for (int i = 0; i < H; ++i) y[i] += static_cast<double>(wt[t * K + j]) * yc[i];
        }
      }
      for (int i = 0; i < H; ++i) {
        const double r = yo[static_cast<size_t>(t) * H + i];
        num += (y[i] - r) * (y[i] - r), den += r * r;
      }
    }
    const double nmse = den > 0 ? num / den : 1.0;
    std::printf("golden layer %2d: routed sum vs llama.cpp ffn_moe_out, 4 tokens, %zu experts: NMSE %.3e\n", layer, cache.size(), nmse);
    CHECK(nmse <= 1e-3, "golden layer %d: NMSE %.3e > 1e-3", layer, nmse);
  }
}

// The full slab's down rows by card (IqExpertStore, XEN_IQ_DN_PACK) on 4 cards: one card's part of every output row, one
// after the other (stride 272 B for iq4_xs, 420 B for q6_k), against the GGUF order (stride = the row of all cards:
// 1,088 B, 1,680 B). moe_cpu_iq_down gives the same bits on both, for each card, 1 and 8 rows, scalar and AVX-512, and
// with the fast schedule's prefetch. Random super-blocks with finite scales: needs no GGUF.
void packed_down(k::MoeCpuIsa simd) {
  constexpr int kC = 4;
  std::mt19937 rng(23);
  std::normal_distribution<float> nd(0.f, 1.f);
  for (const k::IqType dn : {k::IqType::iq4_xs, k::IqType::q6_k}) {
    const k::IqBlobLayout l = k::iq_tp_layout(H, I, kC, k::IqType::iq4_xs, dn);
    const size_t bb = static_cast<size_t>(k::iq_block_bytes(dn)), part = static_cast<size_t>(l.dn_row_bytes()), full = kC * part;
    CHECK(part == (dn == k::IqType::q6_k ? 420u : 272u) && full == (dn == k::IqType::q6_k ? 1680u : 1088u), "down row: %zu of %zu B", part, full);
    std::vector<uint8_t> gguf(static_cast<size_t>(H) * full), packed(gguf.size());
    for (uint8_t &b : gguf) b = static_cast<uint8_t>(rng());
    for (size_t sb = 0; sb < gguf.size() / bb; ++sb) gguf[sb * bb + (dn == k::IqType::q6_k ? 209 : 1)] &= 0x3f;  // the block's fp16 d: below 2
    for (int c = 0; c < kC; ++c)
      for (int n = 0; n < H; ++n) std::memcpy(packed.data() + (static_cast<size_t>(c) * H + n) * part, gguf.data() + n * full + c * part, part);
    std::vector<uint16_t> h(static_cast<size_t>(32) * l.dn_k());
    for (uint16_t &v : h) v = f2bf(nd(rng) * 0.3f);
    int bad = 0;
    for (int c = 0; c < kC; ++c) {
      k::IqExpertView vg, vp;
      vg.down = gguf.data() + c * part, vg.dn_stride = static_cast<uint32_t>(full);
      vp.down = packed.data() + static_cast<size_t>(c) * H * part, vp.dn_stride = static_cast<uint32_t>(part);
      for (const uint32_t mask : {0x1u, 0xffu})
        for (const k::MoeCpuIsa isa : {k::MoeCpuIsa::none, simd}) {
          std::vector<float> yg(static_cast<size_t>(32) * H, 0.f), yp(yg.size(), 0.f), yf(yg.size(), 0.f);
          k::moe_cpu_iq_down(isa, l, vg, h.data(), mask, 0, H / 16, yg.data(), H);
          k::moe_cpu_iq_down(isa, l, vp, h.data(), mask, 0, H / 16, yp.data(), H);
          const uint16_t *hr[8];
          float *yr[8];
          int nr = 0;
          for (uint32_t mk = mask; mk; mk &= mk - 1, ++nr) {
            const size_t r = static_cast<size_t>(__builtin_ctz(mk));
            hr[nr] = h.data() + r * l.dn_k(), yr[nr] = yf.data() + r * H;
          }
          k::moe_cpu_iq_down_rows(isa, l, vp, hr, nr, 0, H / 16, yr, true);
          if (std::memcmp(yg.data(), yp.data(), yg.size() * 4) != 0 || std::memcmp(yg.data(), yf.data(), yg.size() * 4) != 0) ++bad;
        }
    }
    CHECK(bad == 0, "down type %d: %d of 16 runs on the rows by card differ from the GGUF order", static_cast<int>(dn), bad);
  }
}

}  // namespace

int main() {
  const k::MoeCpuIsa simd = k::moe_cpu_detect("avx512");
  std::printf("isa: %s\n", k::moe_cpu_isa_name(simd));
  packed_down(simd);
  struct stat st;
  const char *genv = std::getenv("XEN_GLM_GGUF");  // the directory of another GGUF of this model (UD-IQ4_XS: iq3_s, iq4_xs, q6_k)
  const char *gdir = genv && *genv ? genv : xen_test_gguf::kGlmDir;
  if (stat(gdir, &st) != 0) {
    std::printf("[SKIP] no GGUF at '%s' (XEN_GLM_GGUF); the rows by card: %d checks, %d failures\n", gdir, g_checks, g_failures);
    return g_failures ? 1 : 0;
  }
  std::printf("GGUF: %s\n", gdir);
  const auto ix = xen_test_gguf::read_index(gdir);
  const float clamp = 10.f;
  const int layers[3] = {3, 11, 12}, experts[3] = {0, 141, 287};
  std::vector<Expert> xs;
  for (int li = 0; li < 3; ++li) xs.push_back(load(ix, layers[li], experts[li]));
  for (int li = 0; li < 3; ++li) {
    const Expert &x = xs[li];
    for (int rows : {1, 8}) {
      const std::vector<float> xin = inputs(rows);
      std::vector<uint16_t> xb(static_cast<size_t>(32) * H, 0);
      for (size_t i = 0; i < xin.size(); ++i) xb[i] = f2bf(xin[i]);
      const uint32_t mask = rows == 32 ? ~0u : (1u << rows) - 1u;
      std::vector<float> yref(static_cast<size_t>(rows) * H);
      k::moe_iq_ref(x.l, x.gguf(0), x.gguf(1), clamp, rows, xin.data(), yref.data());
      std::vector<float> ysum(static_cast<size_t>(rows) * H, 0.f);
      for (int c = 0; c < C; ++c) {
        std::vector<uint16_t> hs, hv, hb;
        std::vector<float> ys, yv, yb;
        run_card(k::MoeCpuIsa::none, x.l, x.gguf(c), clamp, xb, mask, hs, ys);
        if (simd != k::MoeCpuIsa::none) {
          run_card(simd, x.l, x.gguf(c), clamp, xb, mask, hv, yv);
          CHECK(hv == hs && yv == ys, "layer %d rows %d card %d: AVX-512 differs from scalar", layers[li], rows, c);
        }
        const std::vector<uint8_t> blob = x.blob(c);
        run_card(simd, x.l, k::iq_view(x.l, blob.data()), clamp, xb, mask, hb, yb);
        CHECK(hb == hs && yb == ys, "layer %d rows %d card %d: card blob differs from GGUF in place", layers[li], rows, c);
        for (size_t i = 0; i < ysum.size(); ++i) ysum[i] += ys[i];
      }
      double num = 0, den = 0;
      for (size_t i = 0; i < ysum.size(); ++i) {
        num += (static_cast<double>(ysum[i]) - yref[i]) * (static_cast<double>(ysum[i]) - yref[i]);
        den += static_cast<double>(yref[i]) * yref[i];
      }
      const double nmse = den > 0 ? num / den : 1.0;
      std::printf("layer %2d expert %3d (gu %d, dn %d) rows %d: NMSE %.3e  |y| rms %.3e\n", layers[li], experts[li], static_cast<int>(x.l.gu),
                  static_cast<int>(x.l.dn), rows, nmse, std::sqrt(den / ysum.size()));
      CHECK(nmse <= 1e-4, "layer %d rows %d: NMSE %.3e > 1e-4", layers[li], rows, nmse);
    }
  }

  // The pool: mailbox words = handles, resolve gives this card's part; y = the direct calls' y, every run.
  {
    const std::vector<float> xin = inputs(8);
    std::vector<uint16_t> xb(static_cast<size_t>(32) * H, 0);
    for (size_t i = 0; i < xin.size(); ++i) xb[i] = f2bf(xin[i]);
    std::vector<k::IqBlobLayout> lays;
    for (const Expert &x : xs) lays.push_back(x.l);
    FakeStore fs{&xs};
    k::MoeCpuMail *mail = static_cast<k::MoeCpuMail *>(std::aligned_alloc(4096, (sizeof(k::MoeCpuMail) + 4095) & ~size_t(4095)));
    std::memset(mail, 0, sizeof(k::MoeCpuMail));
    std::vector<float> ypool(static_cast<size_t>(k::kMoeCpuMax) * 32 * H, 0.f);
    const uint32_t masks[4] = {0x1u, 0xffu, 0x24u, 0x8u};
    const int slot[4] = {0, 1, 2, 1};
    // mode 0: the default schedule; 1: XEN_MOE_CPU_STEAL=1; 2: the same with XEN_MOE_CPU_STEAL_US=0 (every helper
    // recomputes every unfinished job at once: many lost claims) and 200 requests. Each mode: the direct calls' bits.
    for (int mode = 0; mode < 3; ++mode)
    for (int card = 0; card < C; ++card) {
      if (mode > 0) setenv("XEN_MOE_CPU_STEAL", "1", 1);
      if (mode == 2) setenv("XEN_MOE_CPU_STEAL_US", "0", 1);
      k::MoeCpuShape s;
      s.hidden = H, s.span.len = Ic, s.card = card, s.cards = C;
      s.iq = lays.data(), s.resolve = fake_resolve, s.resolve_ctx = &fs, s.act_clamp = clamp;
      k::MoeCpuOptions o;
      o.isa = simd, o.threads = 3;
      k::MoeCpuPool pool(s, o, mail, xb.data(), ypool.data());
      unsetenv("XEN_MOE_CPU_STEAL"), unsetenv("XEN_MOE_CPU_STEAL_US");
      CHECK(pool.steal() == (mode > 0), "pool card %d mode %d: steal %d", card, mode, static_cast<int>(pool.steal()));
      std::vector<std::vector<float>> want(4);
      for (int e = 0; e < 4; ++e) {
        std::vector<uint16_t> h;
        run_card(simd, xs[slot[e]].l, xs[slot[e]].gguf(card), clamp, xb, masks[e], h, want[e]);
      }
      int bad = 0;
      for (int run = 0; run < (mode == 2 ? 200 : 20); ++run) {
        std::fill(ypool.begin(), ypool.end(), 0.f);
        const int n = 1 + run % 4;
        uint64_t hd[4];
        for (int e = 0; e < n; ++e) hd[e] = handle(slot[e], experts[slot[e]]);
        pool.run_once(n, 8, masks, hd);
        for (int e = 0; e < n; ++e)
          if (std::memcmp(ypool.data() + static_cast<size_t>(e) * 32 * H, want[e].data(), want[e].size() * sizeof(float)) != 0) ++bad;
      }
      CHECK(bad == 0, "pool card %d mode %d: %d of the experts' y differ from the direct calls", card, mode, bad);
      std::printf("pool card %d mode %d (%s): %llu requests, %llu experts, max %.0f us, stolen %llu\n", card, mode,
                  mode == 0 ? "default" : mode == 1 ? "steal" : "steal, 0 us", static_cast<unsigned long long>(pool.served()),
                  static_cast<unsigned long long>(pool.experts()), pool.max_us(), static_cast<unsigned long long>(pool.stolen()));
    }
    // a stalled pool (stall_us 5 ms) still completes every request; slow() counts each one
    {
      k::MoeCpuShape s;
      s.hidden = H, s.span.len = Ic, s.card = 0, s.cards = C;
      s.iq = lays.data(), s.resolve = fake_resolve, s.resolve_ctx = &fs, s.act_clamp = clamp;
      k::MoeCpuOptions o;
      o.isa = simd, o.threads = 3, o.stall_us = 5000;
      k::MoeCpuPool pool(s, o, mail, xb.data(), ypool.data());
      std::vector<float> want;
      std::vector<uint16_t> h;
      run_card(simd, xs[0].l, xs[0].gguf(0), clamp, xb, masks[0], h, want);
      const uint64_t hd = handle(0, experts[0]);
      for (int i = 0; i < 3; ++i) pool.run_once(1, 8, masks, &hd);
      for (int i = 0; i < 100 && pool.slow() < 3; ++i) std::this_thread::sleep_for(std::chrono::milliseconds(1));  // counted after done
      CHECK(pool.served() == 3 && pool.slow() == 3 && pool.max_us() >= 5000, "stalled pool: served %llu, slow %llu, max %.0f us (want 3, 3, >= 5000)",
            static_cast<unsigned long long>(pool.served()), static_cast<unsigned long long>(pool.slow()), pool.max_us());
      CHECK(std::memcmp(ypool.data(), want.data(), want.size() * sizeof(float)) == 0, "stalled pool: y differs from the direct calls");
    }
    std::free(mail);
  }
  // Check 3 of the prompt group (MoeCpuGroup): 7 chunks (the last one 13 rows), each chunk's list of the 3 experts with
  // random row masks, so an expert has more than 32 rows in the group. run_group's store = the per-chunk requests' y
  // (same bits); serve_group answers the same requests from the store; a request that does not match is computed live.
  // Card 0 with the plain schedule, card 1 with XEN_MOE_CPU_FAST=1.
  {
    constexpr int kChunks = 7, kLast = 13;
    const std::vector<float> xin = inputs(kChunks * 32);
    std::vector<uint16_t> gx(static_cast<size_t>(kChunks) * 32 * H);
    for (size_t i = 0; i < xin.size(); ++i) gx[i] = f2bf(xin[i]);
    std::vector<k::IqBlobLayout> lays;
    for (const Expert &x : xs) lays.push_back(x.l);
    FakeStore fs{&xs};
    const size_t mb = (sizeof(k::MoeCpuMail) + 4095) & ~size_t(4095);
    auto *mail = static_cast<k::MoeCpuMail *>(std::aligned_alloc(4096, mb));
    auto *gm = static_cast<k::MoeCpuMail *>(std::aligned_alloc(4096, ((kChunks * sizeof(k::MoeCpuMail)) + 4095) & ~size_t(4095)));
    std::memset(mail, 0, sizeof(k::MoeCpuMail));
    std::memset(static_cast<void *>(gm), 0, kChunks * sizeof(k::MoeCpuMail));
    std::mt19937 rng(11);
    for (int c = 0; c < kChunks; ++c) {
      const int rows = c == kChunks - 1 ? kLast : 32, n = 1 + c % 3;
      const uint32_t full = rows == 32 ? ~0u : (1u << rows) - 1u;
      gm[c].n = n, gm[c].rows = rows;
      for (int i = 0; i < n; ++i) {
        const int m = (c + i) % 3;  // first-seen order differs from slot order
        uint32_t mk = static_cast<uint32_t>(rng()) & full;
        if (c == 2 && i == 0) mk = full;
        gm[c].mask[i] = mk ? mk : 1u;
        gm[c].blob[i] = handle(m, experts[m]);
      }
    }
    std::vector<uint16_t> xb(static_cast<size_t>(32) * H, 0);
    std::vector<float> ypool(static_cast<size_t>(k::kMoeCpuMax) * 32 * H, 0.f);
    for (int card = 0; card < C; ++card) {
      setenv("XEN_MOE_CPU_FAST", card == 1 ? "1" : "0", 1);
      k::MoeCpuShape s;
      s.hidden = H, s.span.len = Ic, s.card = card, s.cards = C;
      s.iq = lays.data(), s.resolve = fake_resolve, s.resolve_ctx = &fs, s.act_clamp = clamp;
      k::MoeCpuOptions o;
      o.isa = simd, o.threads = 4;
      k::MoeCpuPool pool(s, o, mail, xb.data(), ypool.data());
      // the per-chunk requests (today's path): ref[c] = y rows of (slot i, row r) in mask order
      std::vector<std::vector<float>> ref(kChunks);
      const auto t0 = std::chrono::steady_clock::now();
      for (int c = 0; c < kChunks; ++c) {
        std::memcpy(xb.data(), gx.data() + static_cast<size_t>(c) * 32 * H, xb.size() * 2);
        pool.run_once(gm[c].n, gm[c].rows, gm[c].mask, gm[c].blob);
        for (int i = 0; i < gm[c].n; ++i)
          for (uint32_t mk = gm[c].mask[i]; mk; mk &= mk - 1) {
            const float *yr = ypool.data() + (static_cast<size_t>(i) * 32 + __builtin_ctz(mk)) * H;
            ref[c].insert(ref[c].end(), yr, yr + H);
          }
      }
      const double chunk_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
      k::MoeCpuGroup g;
      g.chunks = kChunks, g.mail = gm, g.x = gx.data();
      const auto t1 = std::chrono::steady_clock::now();
      pool.run_group(g, 20000);
      const double group_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t1).count();
      int most = 0;
      for (int e = 0; e < g.experts(); ++e) most = std::max(most, g.pair0[static_cast<size_t>(e) + 1] - g.pair0[static_cast<size_t>(e)]);
      CHECK(g.experts() == 3 && most > 32, "group card %d: %d experts, at most %d rows (want 3, > 32)", card, g.experts(), most);
      int bad = 0;
      for (int c = 0; c < kChunks; ++c) {
        const int k0 = g.chunk0[static_cast<size_t>(c)], np = g.chunk0[static_cast<size_t>(c) + 1] - k0;
        if (static_cast<size_t>(np) * H != ref[c].size()) {
          ++bad;
          continue;
        }
        for (int p = 0; p < np; ++p)
          if (std::memcmp(g.y.data() + static_cast<size_t>(g.at[static_cast<size_t>(k0 + p)]) * H, ref[c].data() + static_cast<size_t>(p) * H, H * 4) != 0)
            ++bad;
      }
      CHECK(bad == 0, "group card %d: %d of the store's rows differ from the per-chunk requests", card, bad);
      // serve: the same requests, answered from the store
      pool.serve_group(&g);
      int sbad = 0;
      for (int c = 0; c < kChunks; ++c) {
        std::fill(ypool.begin(), ypool.end(), 0.f);
        std::fill(xb.begin(), xb.end(), uint16_t(0));  // the store answers: x is not read
        pool.run_once(gm[c].n, gm[c].rows, gm[c].mask, gm[c].blob);
        size_t q = 0;
        for (int i = 0; i < gm[c].n; ++i)
          for (uint32_t mk = gm[c].mask[i]; mk; mk &= mk - 1, q += H)
            if (std::memcmp(ypool.data() + (static_cast<size_t>(i) * 32 + __builtin_ctz(mk)) * H, ref[c].data() + q, H * 4) != 0) ++sbad;
      }
      CHECK(sbad == 0 && pool.group_served() == kChunks && pool.group_missed() == 0, "serve card %d: %d rows differ, %llu served, %llu missed", card, sbad,
            static_cast<unsigned long long>(pool.group_served()), static_cast<unsigned long long>(pool.group_missed()));
      // a request that does not match chunk 0's list: computed live
      pool.serve_group(&g);
      std::memcpy(xb.data(), gx.data(), xb.size() * 2);
      uint32_t mk2[k::kMoeCpuMax];
      std::memcpy(mk2, gm[0].mask, sizeof mk2);
      mk2[0] ^= 0x10u;
      if (!mk2[0]) mk2[0] = 1u;
      pool.run_once(gm[0].n, gm[0].rows, mk2, gm[0].blob);
      std::vector<float> want;
      std::vector<uint16_t> h;
      const int m0 = static_cast<int>((gm[0].blob[0] >> 32) & 0x7fffffffu);
      run_card(simd, xs[m0].l, xs[m0].gguf(card), clamp, xb, mk2[0], h, want);
      int lbad = 0;
      for (uint32_t mk = mk2[0]; mk; mk &= mk - 1) {
        const size_t off = static_cast<size_t>(__builtin_ctz(mk)) * H;
        if (std::memcmp(ypool.data() + off, want.data() + off, H * 4) != 0) ++lbad;
      }
      CHECK(lbad == 0 && pool.group_missed() == 1, "serve card %d: a changed request: %d rows differ, %llu missed (want 0, 1)", card, lbad,
            static_cast<unsigned long long>(pool.group_missed()));
      // [empty, A, A]: a chunk with no CPU expert sends no request (moe.cpp's route: n_cpu == 0); the next two chunks have
      // the same list with other x rows. Each request's y = the direct calls on that chunk's x, and both come from the store.
      std::vector<k::MoeCpuMail> em(3);
      em[0].rows = 32;
      for (int c = 1; c < 3; ++c) {
        em[c].n = 2, em[c].rows = 32;
        em[c].mask[0] = 0x00ff00ffu, em[c].blob[0] = handle(0, experts[0]);
        em[c].mask[1] = 0x80000001u, em[c].blob[1] = handle(1, experts[1]);
      }
      k::MoeCpuGroup eg;
      eg.chunks = 3, eg.mail = em.data(), eg.x = gx.data();  // chunk c's x = gx's rows [32 c, 32 c + 32)
      pool.run_group(eg, 20000);
      pool.serve_group(&eg);
      const uint64_t served0 = pool.group_served(), missed0 = pool.group_missed();
      int ebad = 0;
      for (int c = 1; c < 3; ++c) {
        std::memcpy(xb.data(), gx.data() + static_cast<size_t>(c) * 32 * H, xb.size() * 2);
        std::fill(ypool.begin(), ypool.end(), 0.f);
        pool.run_once(em[c].n, em[c].rows, em[c].mask, em[c].blob);
        for (int i = 0; i < em[c].n; ++i) {
          run_card(simd, xs[i].l, xs[i].gguf(card), clamp, xb, em[c].mask[i], h, want);
          for (uint32_t mk = em[c].mask[i]; mk; mk &= mk - 1) {
            const size_t off = static_cast<size_t>(__builtin_ctz(mk)) * H;
            if (std::memcmp(ypool.data() + static_cast<size_t>(i) * 32 * H + off, want.data() + off, H * 4) != 0) ++ebad;
          }
        }
      }
      CHECK(ebad == 0 && pool.group_served() - served0 == 2 && pool.group_missed() == missed0,
            "serve card %d: [empty, A, A]: %d rows differ from the direct calls, %llu served, %llu missed (want 0, 2, 0)", card, ebad,
            static_cast<unsigned long long>(pool.group_served() - served0), static_cast<unsigned long long>(pool.group_missed() - missed0));
      pool.serve_group(nullptr);
      // the stream fill: the 3 experts (and one twice) into ring slots = their card blobs (the sections; padding is not written)
      {
        const uint64_t hs[4] = {handle(2, experts[2]), handle(0, experts[0]), handle(1, experts[1]), handle(0, experts[0])};
        size_t st = 0;
        for (const Expert &x : xs) st = std::max(st, x.l.stride);
        std::vector<uint8_t> ring(4 * st, 0xa5);
        k::MoeCpuFill f;
        f.n = 4, f.handle = hs, f.ring = ring.data(), f.stride = st;
        pool.start_fill(f);
        pool.wait_fill(20000);
        int fbad = 0;
        for (int i = 0; i < 4; ++i) {
          const Expert &x = xs[static_cast<size_t>((hs[i] >> 32) & 0x7fffffffu)];
          const std::vector<uint8_t> b = x.blob(card);
          const size_t gb = static_cast<size_t>(Ic) * x.l.gu_row_bytes(), db = static_cast<size_t>(H) * x.l.dn_row_bytes();
          const uint8_t *r = ring.data() + static_cast<size_t>(i) * st;
          fbad += std::memcmp(r + x.l.gate, b.data() + x.l.gate, gb) != 0;
          fbad += std::memcmp(r + x.l.up, b.data() + x.l.up, gb) != 0;
          fbad += std::memcmp(r + x.l.down, b.data() + x.l.down, db) != 0;
        }
        CHECK(fbad == 0 && pool.fill_blobs() == 4, "fill card %d: %d sections differ from the card blobs, %llu blobs", card, fbad,
              static_cast<unsigned long long>(pool.fill_blobs()));
      }
      std::printf("group card %d (fast %d): %d chunks, %d experts, %d pairs, most rows %d; per-chunk %.1f ms, group %.1f ms; store %.1f MB\n", card,
                  card == 1, kChunks, g.experts(), g.pairs(), most, chunk_ms, group_ms, static_cast<double>(g.bytes()) / 1e6);
    }
    unsetenv("XEN_MOE_CPU_FAST");
    std::free(gm);
    std::free(mail);
  }
  golden(ix, simd, clamp);
  std::printf("%s: %d checks, %d failures\n", g_failures ? "FAIL" : "PASS", g_checks, g_failures);
  return g_failures ? 1 : 0;
}
