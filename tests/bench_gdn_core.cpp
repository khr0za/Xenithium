// xenithium-bench-gdn-core: the GDN decode block (gdn_decode) on one card, synthetic weights, the serve call shapes.
// xenithium-bench-gdn-core [--shape q38|q35|q35x2] [--layers N] [--reps R] [--modes r1,x5,r4,r8]
// Shapes (one card's heads): q38 = Flash-Next at TP2 (hidden 2560, 8 key / 24 value heads, sigmoid gate),
// q35 = the 27B at TP1 (5120, 16 / 48, swish), q35x2 = the 27B at TP2 (5120, 8 / 24, swish). The projections are int8
// here for every shape (the 27B serves them W4): the core's work is the same, the GEMM rows are not the 27B's.
// Modes, as the servers call it (segment records, slot strides): r1 = plain decode (1 row, commit, accept 0),
// x5 = five sequences of 1 row (commit), r4 = one sequence of 4 rows replaying 2 (an MTP-style verify),
// r8 = one sequence of 8 rows replaying 4 on an 8-row log (the DFlash2 chain verify, the 256-GRF core).
// Prints the median GPU time of each launch and the step span per layer (N layers chained, distinct weights and
// state per layer), and a hash of every output, logged row and committed state of a fixed 6-step run per mode:
// two builds give the same bits when their hashes match.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "xenithium/kernels/linear_attention/gdn.hpp"
#include "xenithium/kernels/pack.hpp"
#include "xenithium/kernels/rows.hpp"
#include "xenithium/rt/fabric.hpp"

#ifdef XEN_GDN_STAMP
namespace xenithium::kernels::gdn_detail {
extern uint64_t *g_gdn_stamp;  // gdn_core.hpp (stamp builds): 8 GPU ticks per work-group
}
#endif

namespace {
namespace k = xenithium::kernels;
using bf16 = sycl::ext::oneapi::bfloat16;

float bfr(float v) { return k::bf16_value(k::bf16_bits(v)); }
double ev_us(const sycl::event &e) {
  const auto a = e.get_profiling_info<sycl::info::event_profiling::command_start>();
  const auto b = e.get_profiling_info<sycl::info::event_profiling::command_end>();
  return static_cast<double>(b - a) * 1e-3;
}
double median(std::vector<double> v) {
  if (v.empty()) return 0;
  std::sort(v.begin(), v.end());
  return v[v.size() / 2];
}
uint64_t fnv(uint64_t h, const void *p, size_t n) {
  const auto *b = static_cast<const uint8_t *>(p);
  for (size_t i = 0; i < n; ++i) h = (h ^ b[i]) * 1099511628211ull;
  return h;
}

struct Mode {
  const char *name;
  int segs, seg_rows, accept, log_rows;
  bool commit;
  int rows() const { return segs * seg_rows; }
};
const Mode kModes[] = {{"r1", 1, 1, 0, 4, true}, {"x5", 5, 1, 0, 4, true}, {"r4", 1, 4, 2, 4, false}, {"r8", 1, 8, 4, 8, false}};
constexpr int kSlots = 8;

struct Bench {
  xenithium::Fabric &f;
  sycl::queue &q;
  k::GdnShape s;
  int NL;
  std::vector<void *> mem;
  std::vector<k::GdnWeights> w;
  std::vector<k::GdnState> st;  // per layer, kSlots slots, 8-row logs
  int32_t *rec = nullptr;
  k::GdnScratch sc;
  bf16 *out = nullptr;
  std::vector<bf16 *> xs;

  void *dev(size_t bytes) {
    void *p = f.alloc(0, std::max<size_t>(bytes, 64));
    mem.push_back(p);
    return p;
  }
  template <typename T>
  T *up(const std::vector<T> &v) {
    auto *p = static_cast<T *>(dev(v.size() * sizeof(T)));
    q.memcpy(p, v.data(), v.size() * sizeof(T)).wait();
    return p;
  }
  template <typename T>
  T *copy_of(const T *src, size_t bytes) {
    auto *p = static_cast<T *>(dev(bytes));
    q.memcpy(p, src, bytes).wait();
    return p;
  }

  Bench(xenithium::Fabric &fab, const k::GdnShape &shape, int layers) : f(fab), q(fab.compute(0)), s(shape), NL(layers) {
    std::mt19937 rng(12345);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::uniform_real_distribution<float> ud(0.f, 1.f);
    const int H = s.hidden, CC = s.conv_ch(), VW = s.val_w(), VH = s.vh();
    auto bits = [&](size_t n, float sd) {
      std::vector<uint16_t> b(n);
      for (auto &x : b) x = k::bf16_bits(nd(rng) * sd);
      return b;
    };
    auto i8 = [&](int n, int kk, float sd) {
      const auto wb = bits(static_cast<size_t>(n) * kk, sd);
      std::vector<int8_t> codes(wb.size());
      std::vector<float> scl(n);
      k::quantize_i8_rows(wb.data(), n, kk, codes.data(), scl.data(), 1);
      std::vector<int8_t> packed(k::dense_packed_elems(n, kk));
      k::pack_dense_i8(codes.data(), n, kk, packed.data());
      return k::DenseWeights{up(packed), up(scl), k::DenseKind::i8, n, kk};
    };
    k::GdnWeights w0;
    w0.qkvz = i8(s.qkvz_n(), H, 1.f / std::sqrt(static_cast<float>(H)));
    w0.out = i8(H, VW, 1.f / std::sqrt(static_cast<float>(VW)));
    w0.a = reinterpret_cast<const bf16 *>(up(bits(static_cast<size_t>(VH) * H, 1.f / std::sqrt(static_cast<float>(H)))));
    w0.b = reinterpret_cast<const bf16 *>(up(bits(static_cast<size_t>(VH) * H, 1.f / std::sqrt(static_cast<float>(H)))));
    w0.conv = reinterpret_cast<const bf16 *>(up(bits(static_cast<size_t>(CC) * 4, 0.4f)));
    std::vector<uint16_t> al(VH), dt(VH), nw(128);
    for (int h = 0; h < VH; ++h) {
      al[h] = k::bf16_bits(std::log(1.f + 15.f * ud(rng)));
      dt[h] = k::bf16_bits(-3.f + 4.f * ud(rng));
    }
    for (auto &v : nw) v = k::bf16_bits(0.5f + ud(rng));
    w0.a_log = reinterpret_cast<const bf16 *>(up(al));
    w0.dt_bias = reinterpret_cast<const bf16 *>(up(dt));
    w0.norm = reinterpret_cast<const bf16 *>(up(nw));
    // every layer its own copy (L2 sees the real stream)
    const size_t ab_b = static_cast<size_t>(VH) * H * 2;
    for (int l = 0; l < NL; ++l) {
      k::GdnWeights wl = w0;
      if (l > 0) {
        wl.qkvz.w = copy_of(static_cast<const int8_t *>(w0.qkvz.w), k::dense_packed_elems(w0.qkvz.n, w0.qkvz.k));
        wl.out.w = copy_of(static_cast<const int8_t *>(w0.out.w), k::dense_packed_elems(w0.out.n, w0.out.k));
        wl.a = copy_of(w0.a, ab_b);
        wl.b = copy_of(w0.b, ab_b);
        wl.conv = copy_of(w0.conv, static_cast<size_t>(CC) * 4 * 2);
      }
      w.push_back(wl);
      k::GdnState g;
      g.log_rows = k::kGdnMaxRows;
      g.slot_S = k::gdn_S_elems(s);
      g.slot_win = k::gdn_win_elems(s);
      g.slot_y = static_cast<size_t>(g.log_rows) * wl.qkvz.n;
      g.slot_ab = static_cast<size_t>(g.log_rows) * s.ab_n();
      g.S = static_cast<float *>(dev(kSlots * g.slot_S * 4));
      for (int p = 0; p < 2; ++p) {
        g.win[p] = static_cast<bf16 *>(dev(kSlots * g.slot_win * 2));
        g.y[p] = static_cast<float *>(dev(kSlots * g.slot_y * 4));
        g.ab[p] = static_cast<float *>(dev(kSlots * g.slot_ab * 4));
      }
      st.push_back(g);
    }
    rec = static_cast<int32_t *>(dev(k::kMaxSegs * k::kSegRec * 4));
    constexpr size_t kR = k::kStepRows32;
    sc.core = static_cast<bf16 *>(dev(kR * VW * 2));
    sc.partial = static_cast<float *>(dev(kR * H * 4));
    sc.y = static_cast<float *>(dev(kR * w0.qkvz.n * 4));
    out = static_cast<bf16 *>(dev(kR * H * 2));
    q.memset(sc.core, 0, kR * VW * 2).wait();
    for (int i = 0; i < 8; ++i) {
      std::vector<uint16_t> xb(kR * H);
      for (auto &v : xb) v = k::bf16_bits(nd(rng));
      xs.push_back(reinterpret_cast<bf16 *>(up(xb)));
    }
    reset_all();
  }
  ~Bench() {
    for (void *p : mem) f.release(p);
  }
  void reset_layer(int l) {
    const auto &g = st[l];
    q.memset(g.S, 0, kSlots * g.slot_S * 4);
    for (int p = 0; p < 2; ++p) {
      q.memset(g.win[p], 0, kSlots * g.slot_win * 2);
      q.memset(g.y[p], 0, kSlots * g.slot_y * 4);
      q.memset(g.ab[p], 0, kSlots * g.slot_ab * 4);
    }
    q.wait();
  }
  void reset_all() {
    for (int l = 0; l < NL; ++l) reset_layer(l);
  }
  // the step's records: segment i on slot i, the sequence's step count n (parity n & 1); accept of the previous step
  void set_rec(const Mode &m, int n) {
    std::vector<int32_t> r(static_cast<size_t>(k::kMaxSegs) * k::kSegRec, 0);
    for (int i = 0; i < m.segs; ++i) {
      r[static_cast<size_t>(i) * k::kSegRec + k::kSegPos] = n * m.seg_rows;
      r[static_cast<size_t>(i) * k::kSegRec + k::kSegAccept] = n == 0 ? 0 : m.accept;
      r[static_cast<size_t>(i) * k::kSegRec + k::kSegParity] = n & 1;
      r[static_cast<size_t>(i) * k::kSegRec + k::kSegSlot] = i;
    }
    q.memcpy(rec, r.data(), r.size() * 4);
  }
  k::GdnEvents layer(const Mode &m, int l, int n) {
    k::GdnState g = st[l];
    g.seg = rec;
    g.seg_rows = m.seg_rows;
    g.log_rows = m.log_rows;
    g.slot_y = static_cast<size_t>(k::kGdnMaxRows) * w[l].qkvz.n;  // the allocation's stride (8-row logs) for both log sizes
    g.accept_max = m.commit ? 1 : (m.log_rows == k::kGdnMaxRows ? k::kGdnMaxRows : k::kGdnRows);
    g.commit = m.commit;
    return k::gdn_decode(q, s, m.rows(), xs[(n + l) % xs.size()], w[l], g, 0, sc, nullptr, 0, out);
  }

  uint64_t check(const Mode &m) {
    reset_layer(0);
    uint64_t h = 1469598103934665603ull;
    const int R = m.rows(), H = s.hidden, VW = s.val_w();
    std::vector<uint8_t> buf;
    auto add = [&](const void *p, size_t bytes) {
      buf.resize(bytes);
      q.memcpy(buf.data(), p, bytes).wait();
      h = fnv(h, buf.data(), bytes);
    };
    for (int n = 0; n < 6; ++n) {
      set_rec(m, n);
      layer(m, 0, n);
      q.wait_and_throw();
      add(out, static_cast<size_t>(R) * H * 2);
      add(sc.core, static_cast<size_t>(R) * VW * 2);
    }
    const auto &g = st[0];
    add(g.S, static_cast<size_t>(m.segs) * g.slot_S * 4);
    for (int p = 0; p < 2; ++p) {
      add(g.win[p], static_cast<size_t>(m.segs) * g.slot_win * 2);
      // the pending logs: only what the protocol reads back (rows of non-committing steps; a committed step's log is dead)
      if (!m.commit) {
        for (int sl = 0; sl < m.segs; ++sl) {
          for (int r = 0; r < m.seg_rows; ++r) add(g.y[p] + sl * g.slot_y + static_cast<size_t>(r) * w[0].qkvz.n, static_cast<size_t>(s.conv_ch()) * 4);
          add(g.ab[p] + sl * g.slot_ab, static_cast<size_t>(m.seg_rows) * s.ab_n() * 4);
        }
      }
    }
    return h;
  }

  void time(const Mode &m, int reps) {
    reset_all();
    std::vector<double> kt[4], span;
    for (int n = 0; n < reps + 2; ++n) {
      set_rec(m, n);
      std::vector<k::GdnEvents> ev;
      for (int l = 0; l < NL; ++l) ev.push_back(layer(m, l, n));
      q.wait_and_throw();
      if (n < 2) continue;
      for (int l = 2; l < NL; ++l) {
        kt[0].push_back(ev_us(ev[l].qkvz));
        kt[1].push_back(ev_us(ev[l].core));
        kt[2].push_back(ev_us(ev[l].out));
        kt[3].push_back(ev_us(ev[l].reduce));
      }
      const auto a = ev[1].reduce.get_profiling_info<sycl::info::event_profiling::command_end>();
      const auto b = ev[NL - 1].reduce.get_profiling_info<sycl::info::event_profiling::command_end>();
      span.push_back(static_cast<double>(b - a) * 1e-3 / (NL - 2));
    }
    const double sum = median(kt[0]) + median(kt[1]) + median(kt[2]) + median(kt[3]);
    std::printf("%-4s rows %2d | qkvz %7.2f  core %7.2f  out %7.2f  reduce %6.2f  (sum %7.2f) | span per layer %7.2f us | x%d layers %.3f ms\n", m.name,
                m.rows(), median(kt[0]), median(kt[1]), median(kt[2]), median(kt[3]), sum, median(span), NL, median(span) * NL / 1000);
#ifdef XEN_GDN_STAMP
    stamps(m, median(kt[1]));
#endif
  }
#ifdef XEN_GDN_STAMP
  // the last launched layer's core: ticks per work-group at the phase ends (gdn_core.hpp XEN_STAMP 0..7)
  uint64_t *stb = nullptr;
  void stamps(const Mode &m, double core_us) {
    const int nwg = m.segs * s.vh();
    std::vector<uint64_t> v(static_cast<size_t>(nwg) * 8);
    q.memcpy(v.data(), stb, v.size() * 8).wait();
    uint64_t s0 = ~0ull, s7 = 0;
    for (int g = 0; g < nwg; ++g) s0 = std::min(s0, v[g * 8]), s7 = std::max(s7, v[g * 8 + 7]);
    const double span = static_cast<double>(s7 - s0);
    std::printf("stamps %-4s %d work-groups, first start -> last end %.0f ticks (core event %.2f us: %.2f ticks/ns)\n", m.name, nwg, span, core_us,
                span / (core_us * 1e3));
    const char *nm[8] = {"start", "loads+ab", "conv", "kq-norm", "gates", "state", "out-norm", "end"};
    std::printf("stamps %-4s phase ticks (median / max over work-groups):", m.name);
    std::vector<double> st;
    for (int g = 0; g < nwg; ++g) st.push_back(static_cast<double>(v[g * 8] - s0));
    std::printf(" start-skew %.0f/%.0f", median(st), *std::max_element(st.begin(), st.end()));
    for (int p = 1; p < 8; ++p) {
      std::vector<double> d;
      for (int g = 0; g < nwg; ++g) d.push_back(static_cast<double>(v[g * 8 + p] - v[g * 8 + p - 1]));
      std::printf(" | %s %.0f/%.0f", nm[p], median(d), *std::max_element(d.begin(), d.end()));
    }
    std::printf("\n");
  }
#endif
};

}  // namespace

int main(int argc, char **argv) {
  std::string shape = "q38", modes = "r1,x5,r4,r8";
  int layers = 0, reps = 20;
  for (int i = 1; i + 1 < argc; i += 2) {
    const std::string a = argv[i], v = argv[i + 1];
    if (a == "--shape") shape = v;
    else if (a == "--layers") layers = std::stoi(v);
    else if (a == "--reps") reps = std::stoi(v);
    else if (a == "--modes") modes = v;
    else {
      std::fprintf(stderr, "unknown argument %s\n", a.c_str());
      return 2;
    }
  }
  k::GdnShape s;
  if (shape == "q38") s = k::GdnShape{2560, 8, 24, 128, 128, 1, 0, 1e-6f, false};
  else if (shape == "q35") s = k::GdnShape{5120, 16, 48, 128, 128, 1, 0, 1e-6f, true};
  else if (shape == "q35x2") s = k::GdnShape{5120, 8, 24, 128, 128, 1, 0, 1e-6f, true};
  else {
    std::fprintf(stderr, "shape q38 | q35 | q35x2\n");
    return 2;
  }
  if (!layers) layers = shape == "q38" ? 36 : 48;
  try {
    const auto loader = xenithium::l0::Loader::open();
    xenithium::Fabric f(loader, {0});
    Bench b(f, s, layers);
#ifdef XEN_GDN_STAMP
    b.stb = static_cast<uint64_t *>(sycl::malloc_device(64 * 1024, b.q));
    b.q.memset(b.stb, 0, 64 * 1024).wait();
    xenithium::kernels::gdn_detail::g_gdn_stamp = b.stb;
#endif
    std::printf("shape %s: hidden %d, %d key / %d value heads, %s gate, int8 projections, %d layers\n", shape.c_str(), s.hidden, s.kh(), s.vh(),
                s.swish ? "swish" : "sigmoid", layers);
    for (const auto &m : kModes) {
      if (modes.find(m.name) == std::string::npos) continue;
      std::printf("hash %-4s %016llx\n", m.name, static_cast<unsigned long long>(b.check(m)));
    }
    for (const auto &m : kModes) {
      if (modes.find(m.name) == std::string::npos) continue;
      b.time(m, reps);
    }
  } catch (const std::exception &e) {
    std::printf("[FAIL] exception: %s\n", e.what());
    return 1;
  }
  return 0;
}
