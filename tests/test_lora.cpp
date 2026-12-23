// LoRA adapter gate (GPU): the delta kernels (kernels::lora_apply) against the host reference, and the qwen35
// runtime's loader (arch::qwen35::LoraSet: every card's slice of every module, packed and uploaded) through them, the
// Gated DeltaNet's in_proj_qkv sections through gdn_lora_qkv and its in_proj_a / in_proj_b merged copies. One
// card runs the reference and the zero-adapter invariance; two cards also exercise the row / column slices. The
// reference rounds where the kernel does (the mid to bf16, once); the DPAS bodies sum in tile order, so the bound is a
// small relative tolerance. The adapter reader and the placement have their own host gate (test_adapter).
#include <algorithm>
#include <cmath>

#include "lora_fixture.hpp"
#include "xenithium/arch/qwen35/lora.hpp"
#include "xenithium/kernels/gemm/lora.hpp"
#include "xenithium/kernels/gemm/lora_ref.hpp"
#include "xenithium/kernels/gemm/w4a16_gemm.hpp"
#include "xenithium/kernels/linear_attention/gdn.hpp"
#include "xenithium/rt/fabric.hpp"
#include "xenithium/rt/l0.hpp"

using namespace lora_fixture;
namespace k = xenithium::kernels;
namespace q35 = xenithium::arch::qwen35;
using bf16 = sycl::ext::oneapi::bfloat16;

namespace {

// A [rows][cols] row-major matrix padded with zero rows / columns.
std::vector<uint16_t> padded(const std::vector<uint16_t> &src, int rows, int cols, int rows_pad, int cols_pad) {
  std::vector<uint16_t> o(static_cast<size_t>(rows_pad) * cols_pad, 0);
  for (int r = 0; r < rows; ++r)
    for (int c = 0; c < cols; ++c) o[static_cast<size_t>(r) * cols_pad + c] = src[static_cast<size_t>(r) * cols + c];
  return o;
}
// Card c's columns of a [rows][cols] matrix (a module's padded A, the input x) when the module is split by columns.
std::vector<uint16_t> card_cols(const std::vector<uint16_t> &src, int rows, int cols, int c, int C, bool by_rows) {
  if (by_rows) return src;  // A and x whole
  const int k_ = cols / C, c0 = c * k_;
  std::vector<uint16_t> o(static_cast<size_t>(rows) * k_);
  for (int r = 0; r < rows; ++r)
    for (int i = 0; i < k_; ++i) o[static_cast<size_t>(r) * k_ + i] = src[static_cast<size_t>(r) * cols + c0 + i];
  return o;
}
// Card c's rows of a module's padded B [out][r16] when the module is split by rows.
std::vector<uint16_t> card_rows(const std::vector<uint16_t> &b, int out, int r16, int c, int C, bool by_rows) {
  if (!by_rows) return b;  // B whole
  const int n = out / C;
  return {b.begin() + static_cast<ptrdiff_t>(c) * n * r16, b.begin() + static_cast<ptrdiff_t>(c + 1) * n * r16};
}
// The module's delta start and row stride in a card's target buffer: the q | k | v row, the gate | up row, or hidden.
int out_off(const Mod &m, const Geom &g, int C) {
  const std::string p = m.path;
  return p == "self_attn.k_proj" ? g.q_n() / C : p == "self_attn.v_proj" ? (g.q_n() + g.k_n()) / C : p == "mlp.up_proj" ? g.inter / C : 0;
}
int out_ld(const Mod &m, const Geom &g, int C) {
  if (!m.by_rows) return g.hidden;  // o, down: the partial
  return m.attention ? (g.q_n() + 2 * g.k_n()) / C : 2 * g.inter / C;
}
const k::LoraModule &module_of(const q35::LoraSet &set, int c, int l, const Mod &m) {
  static const k::LoraModule none;
  const std::string p = m.path;
  if (m.attention) {
    const k::GqaLora *a = set.attn(c, l);
    return !a ? none : p == "self_attn.q_proj" ? a->q : p == "self_attn.k_proj" ? a->k : p == "self_attn.v_proj" ? a->v : a->o;
  }
  const q35::MlpLora *mlp = set.mlp(c, l);
  return !mlp ? none : p == "mlp.gate_proj" ? mlp->gate : p == "mlp.up_proj" ? mlp->up : mlp->down;
}

// The GDN layer's in_proj_qkv sections: B's first row, the section's rows, its offset in a card's [q | k | v | z] row.
struct Section {
  int row0, out, off;
};
std::vector<Section> qkv_sections(const Geom &g, int C) {
  return {{0, g.lin_k(), 0}, {g.lin_k(), g.lin_k(), g.lin_k() / C}, {2 * g.lin_k(), g.lin_v(), 2 * g.lin_k() / C}};
}
int qkvz_ld(const Geom &g, int C) { return (2 * g.lin_k() + 2 * g.lin_v()) / C; }  // a card's q | k | v | z row

// Card c's merged copy of in_proj_a / in_proj_b's rows: bf16(W + scale B A), the delta summed in fp32 in rank order
// (the loader's definition; a zero delta keeps W's bits).
std::vector<uint16_t> merged_ref(const Mod &md, int rank, int c, int C, float scale, const std::vector<uint16_t> &w) {
  const std::vector<uint16_t> a = bf16_of(full_a(md, 1, rank, false)), b = bf16_of(full_b(md, 1, rank, false));
  const int n = md.out / C, kk = md.in;
  std::vector<uint16_t> o = w;
  for (int i = 0; i < n; ++i)
    for (int x = 0; x < kk; ++x) {
      float d = 0;
      for (int j = 0; j < rank; ++j)
        d += k::bf16_value(b[(static_cast<size_t>(c) * n + i) * rank + j]) * k::bf16_value(a[static_cast<size_t>(j) * kk + x]);
      if (d != 0.f) o[static_cast<size_t>(i) * kk + x] = k::bf16_bits(k::bf16_value(w[static_cast<size_t>(i) * kk + x]) + scale * d);
    }
  return o;
}
// Whether two bf16 matrices agree within one unit in the last place (the fp32 sums may contract differently).
bool bf16_ulp1(const std::vector<uint16_t> &got, const std::vector<uint16_t> &ref, size_t &off) {
  off = 0;
  for (size_t i = 0; i < got.size(); ++i) {
    const int d = static_cast<int>(got[i]) - static_cast<int>(ref[i]);
    off += (got[i] >> 15) != (ref[i] >> 15) || d > 1 || d < -1;
  }
  return got.size() == ref.size() && off == 0;
}

// A fp32 comparison with the "same rounding points" bound: the worst relative deviation (of max(|ref|, the
// row's rms)) is small and at most 1 % of the elements are off an absolute + relative floor.
bool fp32_cmp(const std::vector<float> &got, const std::vector<float> &ref, size_t row, double &worst, size_t &off) {
  worst = 0;
  off = 0;
  if (!row) row = got.size();
  for (size_t r0 = 0; r0 < got.size(); r0 += row) {
    double ss = 0;
    for (size_t i = r0; i < r0 + row && i < got.size(); ++i) ss += static_cast<double>(ref[i]) * ref[i];
    const double rms = std::sqrt(ss / static_cast<double>(row));
    for (size_t i = r0; i < r0 + row && i < got.size(); ++i) {
      const double d = std::fabs(got[i] - ref[i]);
      worst = std::max(worst, d / std::max<double>({static_cast<double>(std::fabs(ref[i])), rms, 1e-30}));
      off += d > 2e-3 + 4e-3 * std::max<double>(static_cast<double>(std::fabs(ref[i])), rms);
    }
  }
  return worst <= 0.02 && off * 100 <= got.size();
}

// One device buffer filled from host data, released with the scope.
template <typename T>
struct Dev {
  xenithium::Fabric &fab;
  T *p;
  Dev(xenithium::Fabric &f, int card, const void *src, size_t bytes) : fab(f), p(static_cast<T *>(f.alloc(static_cast<size_t>(card), std::max<size_t>(bytes, 4096)))) {
    fab.copy(static_cast<size_t>(card)).copy(p, src, bytes, true);
  }
  ~Dev() { fab.release(p); }
  Dev(const Dev &) = delete;
  Dev &operator=(const Dev &) = delete;
};

}  // namespace

int main() {
  try {
    const auto loader = xenithium::l0::Loader::open();
    const int C = std::min(2, static_cast<int>(loader.size()));
    std::vector<size_t> ranks(static_cast<size_t>(C));
    for (int c = 0; c < C; ++c) ranks[static_cast<size_t>(c)] = static_cast<size_t>(c);
    xenithium::Fabric fab(loader, ranks, false);
    const Geom g;
    const q35::Config cfg = g.config();
    const fs::path base = tmpdir("lora");

    // ---- the loaded adapter: every card's modules through lora_apply vs the host reference (decode + prefill rows) ----
    for (const int rank : {16, 12}) {  // 12: the rank padded to 16 with zero rows / columns
      const int alpha = 2 * rank, r16 = 16;
      const fs::path d = base / ("r" + std::to_string(rank));
      write_adapter(d, g, rank, alpha, false);
      q35::LoraSet set(fab, cfg, d.string(), even_mlp_columns(cfg, C), 128);  // calls of up to 128 rows (decode 4, prefill 100)
      const std::string tag = "rank " + std::to_string(rank);
      expect(set.plan().cards == C && set.plan().rank == rank && set.plan().rank16 == r16 && set.plan().scale == 2.0f, tag + ": cards, rank, padded rank, scale");
      expect(set.name() == d.filename().string() && set.base_model() == "test-base", tag + ": the adapter's name and base model");
      expect(set.reads_attn_input(0) && !set.reads_attn_input(1) && set.reads_mlp_input(0) && set.reads_mlp_input(1),
             tag + ": which layers' deltas read the attention / MLP input");
      for (int c = 0; c < C; ++c) {
        const k::GqaLora *a0 = set.attn(c, 0);
        const q35::MlpLora *m0 = set.mlp(c, 0), *m1 = set.mlp(c, 1);
        expect(a0 && a0->q.present() && a0->k.present() && a0->v.present() && a0->o.present() && a0->scratch, tag + ": the attention layer carries q / k / v / o and the card's scratch");
        expect(!set.attn(c, 1), tag + ": the GDN layer has no attention deltas (null)");
        expect(m0 && m1 && m1->gate.present() && m1->up.present() && m1->down.present() && m0->scratch == a0->scratch, tag + ": both layers carry the MLP's gate / up / down");
        const k::GdnLora *g1 = set.gdn(c, 1);
        expect(g1 && g1->q.present() && g1->k.present() && g1->v.present() && g1->out.present() && g1->scratch == a0->scratch && !set.gdn(c, 0),
               tag + ": the GDN layer carries in_proj_qkv's three sections and out_proj, the attention layer none (null)");
      }
      for (const int m : {4, 100}) {
        std::vector<uint16_t> x(static_cast<size_t>(m) * 64);
        for (size_t i = 0; i < x.size(); ++i) x[i] = k::bf16_bits(val(0xABCDu, i));
        for (int c = 0; c < C; ++c)
          for (int l = 0; l < g.layers; ++l)
            for (const Mod &md : all_mods(g)) {
              if ((md.attention && l != 0) || md.gdn) continue;  // (the GDN's modules below)
              const k::LoraModule &lm = module_of(set, c, l, md);
              const std::vector<uint16_t> a = card_cols(padded(bf16_of(full_a(md, l, rank, false)), rank, md.in, r16, md.in), r16, md.in, c, C, md.by_rows);
              const std::vector<uint16_t> b = card_rows(padded(bf16_of(full_b(md, l, rank, false)), md.out, rank, md.out, r16), md.out, r16, c, C, md.by_rows);
              const std::vector<uint16_t> xc = card_cols(x, m, md.in, c, C, md.by_rows);
              const int off = out_off(md, g, C), ld = out_ld(md, g, C);
              std::vector<float> ref(static_cast<size_t>(m) * ld, 0.f);
              k::lora_apply_ref(a.data(), b.data(), r16, lm.k, lm.n, xc.data(), m, 2.0f, off, ld, ref.data());
              const Dev<bf16> d_x(fab, c, xc.data(), xc.size() * 2);
              const std::vector<float> zero(ref.size(), 0.f);
              const Dev<float> d_out(fab, c, zero.data(), zero.size() * 4);
              k::lora_apply(fab.compute(static_cast<size_t>(c)), m, d_x.p, lm, d_out.p, ld, *set.attn(c, 0)->scratch);
              fab.compute(static_cast<size_t>(c)).wait_and_throw();
              std::vector<float> got(ref.size());
              fab.copy(static_cast<size_t>(c)).copy(got.data(), d_out.p, got.size() * 4, true);
              double worst = 0;
              size_t n_off = 0;
              const bool ok = lm.present() && lm.out_off == off && fp32_cmp(got, ref, static_cast<size_t>(ld), worst, n_off);
              char what[200];
              std::snprintf(what, sizeof what, "%s: %s layer %d card %d m=%d == host reference (worst %.1e, %zu off)", tag.c_str(), md.path, l, c, m, worst, n_off);
              expect(ok, what);
            }
        // the GDN layer: in_proj_qkv's three sections through gdn_lora_qkv into a card's [q | k | v | z] row (one A, each
        // section's rows of B cut by head), out_proj from the card's columns of the core's rows into the partial
        for (int c = 0; c < C; ++c) {
          auto &q = fab.compute(static_cast<size_t>(c));
          const k::GdnLora *gl = set.gdn(c, 1);
          if (!gl) continue;  // (reported above)
          const Mod qkv = mod_named(g, "linear_attn.in_proj_qkv"), out = mod_named(g, "linear_attn.out_proj");
          {
            const int ld = qkvz_ld(g, C);
            const std::vector<uint16_t> a = padded(bf16_of(full_a(qkv, 1, rank, false)), rank, qkv.in, r16, qkv.in);
            const std::vector<uint16_t> b = padded(bf16_of(full_b(qkv, 1, rank, false)), qkv.out, rank, qkv.out, r16);
            std::vector<float> ref(static_cast<size_t>(m) * ld, 0.f);
            bool offs = true;
            const k::LoraModule *mods[3] = {&gl->q, &gl->k, &gl->v};
            for (int i = 0; i < 3; ++i) {
              const Section sec = qkv_sections(g, C)[static_cast<size_t>(i)];
              const int n = sec.out / C, r0 = sec.row0 + c * n;  // the card's heads of the section
              const std::vector<uint16_t> bc(b.begin() + static_cast<ptrdiff_t>(r0) * r16, b.begin() + static_cast<ptrdiff_t>(r0 + n) * r16);
              k::lora_apply_ref(a.data(), bc.data(), r16, qkv.in, n, x.data(), m, 2.0f, sec.off, ld, ref.data());
              offs = offs && mods[i]->out_off == sec.off && mods[i]->n == n && mods[i]->k == qkv.in;
            }
            const Dev<bf16> d_x(fab, c, x.data(), x.size() * 2);
            const std::vector<float> zero(ref.size(), 0.f);
            const Dev<float> d_out(fab, c, zero.data(), zero.size() * 4);
            k::GdnWeights w;
            w.qkvz.n = ld, w.lora = gl;
            k::gdn_lora_qkv(q, m, d_x.p, w, d_out.p);
            q.wait_and_throw();
            std::vector<float> got(ref.size());
            fab.copy(static_cast<size_t>(c)).copy(got.data(), d_out.p, got.size() * 4, true);
            double worst = 0;
            size_t n_off = 0;
            const bool ok = offs && fp32_cmp(got, ref, static_cast<size_t>(ld), worst, n_off);
            char what[200];
            std::snprintf(what, sizeof what, "%s: linear_attn.in_proj_qkv q | k | v card %d m=%d == host reference (worst %.1e, %zu off)", tag.c_str(), c, m, worst, n_off);
            expect(ok, what);
          }
          {
            std::vector<uint16_t> core(static_cast<size_t>(m) * out.in);  // the core's rows [m][lin_v], the card's columns
            for (size_t i = 0; i < core.size(); ++i) core[i] = k::bf16_bits(val(0xC0DEu, i));
            const std::vector<uint16_t> a = card_cols(padded(bf16_of(full_a(out, 1, rank, false)), rank, out.in, r16, out.in), r16, out.in, c, C, false);
            const std::vector<uint16_t> b = padded(bf16_of(full_b(out, 1, rank, false)), out.out, rank, out.out, r16);
            const std::vector<uint16_t> xc = card_cols(core, m, out.in, c, C, false);
            const int ld = g.hidden;
            std::vector<float> ref(static_cast<size_t>(m) * ld, 0.f);
            k::lora_apply_ref(a.data(), b.data(), r16, out.in / C, out.out, xc.data(), m, 2.0f, 0, ld, ref.data());
            const Dev<bf16> d_x(fab, c, xc.data(), xc.size() * 2);
            const std::vector<float> zero(ref.size(), 0.f);
            const Dev<float> d_out(fab, c, zero.data(), zero.size() * 4);
            k::lora_apply(q, m, d_x.p, gl->out, d_out.p, ld, *gl->scratch);
            q.wait_and_throw();
            std::vector<float> got(ref.size());
            fab.copy(static_cast<size_t>(c)).copy(got.data(), d_out.p, got.size() * 4, true);
            double worst = 0;
            size_t n_off = 0;
            const bool ok = gl->out.k == out.in / C && gl->out.n == out.out && fp32_cmp(got, ref, static_cast<size_t>(ld), worst, n_off);
            char what[200];
            std::snprintf(what, sizeof what, "%s: linear_attn.out_proj card %d m=%d == host reference (worst %.1e, %zu off)", tag.c_str(), c, m, worst, n_off);
            expect(ok, what);
          }
        }
      }
      // in_proj_a / in_proj_b: merged into the card's copy of its base rows; a layer without them keeps its pointers
      for (int c = 0; c < C; ++c) {
        const int n = g.lin_v_heads / C;
        std::vector<uint16_t> wa(static_cast<size_t>(n) * g.hidden), wb(wa.size());
        for (size_t i = 0; i < wa.size(); ++i) wa[i] = k::bf16_bits(val(0xA000u + static_cast<uint32_t>(c), i)), wb[i] = k::bf16_bits(val(0xB000u + static_cast<uint32_t>(c), i));
        const Dev<bf16> d_a(fab, c, wa.data(), wa.size() * 2), d_b(fab, c, wb.data(), wb.size() * 2);
        k::GdnWeights w0, w1;
        w0.a = w1.a = d_a.p, w0.b = w1.b = d_b.p;
        set.merge_gdn_ab(c, 0, w0);
        expect(w0.a == d_a.p && w0.b == d_b.p, tag + ": a layer without in_proj_a / in_proj_b deltas keeps its matrices (card " + std::to_string(c) + ")");
        set.merge_gdn_ab(c, 1, w1);
        std::vector<uint16_t> ga(wa.size()), gb(wb.size());
        fab.copy(static_cast<size_t>(c)).copy(ga.data(), w1.a, ga.size() * 2, true);
        fab.copy(static_cast<size_t>(c)).copy(gb.data(), w1.b, gb.size() * 2, true);
        std::vector<uint16_t> base_a(wa.size()), base_b(wb.size());  // the base rows are not written
        fab.copy(static_cast<size_t>(c)).copy(base_a.data(), d_a.p, base_a.size() * 2, true);
        fab.copy(static_cast<size_t>(c)).copy(base_b.data(), d_b.p, base_b.size() * 2, true);
        size_t off_a = 0, off_b = 0;
        const bool ok = w1.a != d_a.p && w1.b != d_b.p && bf16_ulp1(ga, merged_ref(mod_named(g, "linear_attn.in_proj_a"), rank, c, C, 2.0f, wa), off_a) &&
                        bf16_ulp1(gb, merged_ref(mod_named(g, "linear_attn.in_proj_b"), rank, c, C, 2.0f, wb), off_b) && base_a == wa && base_b == wb &&
                        ga != wa && gb != wb;
        expect(ok, tag + ": in_proj_a / in_proj_b card " + std::to_string(c) + " merged into copies == bf16(W + scale B A) within 1 ulp (" + std::to_string(off_a) + " / " +
                       std::to_string(off_b) + " off), the base rows untouched");
        expect(throws([&] { set.merge_gdn_ab(c, 1, w1); }), tag + ": a second merge of the same layer and card throws");
      }
    }

    // ---- an all-zero adapter leaves the output bit-identical; the scratch and codes-only guards ------------------------
    {
      const fs::path d = base / "zero";
      write_adapter(d, g, 16, 32, true);
      q35::LoraSet set(fab, cfg, d.string(), even_mlp_columns(cfg, C), 16);
      const int m = 4, c = 0;
      const k::GqaLora &attn = *set.attn(c, 0);
      const k::LoraModule &lm = attn.q;
      std::vector<uint16_t> x(static_cast<size_t>(m) * lm.k);
      for (size_t i = 0; i < x.size(); ++i) x[i] = k::bf16_bits(val(0x1234u, i));
      const int ld = out_ld(all_mods(g)[0], g, C);
      std::vector<float> init(static_cast<size_t>(m) * ld);
      for (size_t i = 0; i < init.size(); ++i) init[i] = val(0x5678u, i);
      const Dev<bf16> d_x(fab, c, x.data(), x.size() * 2);
      const Dev<float> d_out(fab, c, init.data(), init.size() * 4);
      auto &q = fab.compute(static_cast<size_t>(c));
      k::lora_apply(q, m, d_x.p, lm, d_out.p, ld, *attn.scratch);
      q.wait_and_throw();
      std::vector<float> got(init.size());
      fab.copy(static_cast<size_t>(c)).copy(got.data(), d_out.p, got.size() * 4, true);
      expect(got == init, "zero adapter: lora_apply leaves the output bit-identical (the delta is exactly 0)");
      {  // the GDN's: the in_proj_qkv sections leave the projection's bits, the merged in_proj_a / in_proj_b the base's
        const int ldz = qkvz_ld(g, C);
        std::vector<float> yz(static_cast<size_t>(m) * ldz);
        for (size_t i = 0; i < yz.size(); ++i) yz[i] = val(0x9ABCu, i);
        std::vector<uint16_t> xg(static_cast<size_t>(m) * g.hidden);
        for (size_t i = 0; i < xg.size(); ++i) xg[i] = k::bf16_bits(val(0x4321u, i));
        const Dev<bf16> d_xg(fab, c, xg.data(), xg.size() * 2);
        const Dev<float> d_y(fab, c, yz.data(), yz.size() * 4);
        k::GdnWeights w;
        w.qkvz.n = ldz, w.lora = set.gdn(c, 1);
        k::gdn_lora_qkv(fab.compute(static_cast<size_t>(c)), m, d_xg.p, w, d_y.p);
        fab.compute(static_cast<size_t>(c)).wait_and_throw();
        std::vector<float> gy(yz.size());
        fab.copy(static_cast<size_t>(c)).copy(gy.data(), d_y.p, gy.size() * 4, true);
        expect(w.lora && gy == yz, "zero adapter: gdn_lora_qkv leaves the qkvz projection bit-identical");
        const int n = g.lin_v_heads / C;
        std::vector<uint16_t> wa(static_cast<size_t>(n) * g.hidden);
        for (size_t i = 0; i < wa.size(); ++i) wa[i] = k::bf16_bits(val(0xD00Du, i));
        wa[0] = 0x8000;  // a -0 keeps its sign
        const Dev<bf16> d_a(fab, c, wa.data(), wa.size() * 2), d_b(fab, c, wa.data(), wa.size() * 2);
        w.a = d_a.p, w.b = d_b.p;
        set.merge_gdn_ab(c, 1, w);
        std::vector<uint16_t> ga(wa.size()), gb(wa.size());
        fab.copy(static_cast<size_t>(c)).copy(ga.data(), w.a, ga.size() * 2, true);
        fab.copy(static_cast<size_t>(c)).copy(gb.data(), w.b, gb.size() * 2, true);
        expect(w.a != d_a.p && ga == wa && gb == wa, "zero adapter: the merged in_proj_a / in_proj_b copies are the base rows bit for bit");
      }
      // the scratch holds a decode step's largest shape (64 rows), whatever was asked: a longer call throws before any launch
      expect(attn.scratch->rows == k::kLoraDecodeRows, "scratch: reserved for 16 rows it holds the largest decode shape");
      expect(throws([&] { k::lora_apply(q, 100, d_x.p, lm, d_out.p, ld, *attn.scratch); }), "scratch: a call past the reserved rows throws");
      // rows registered as written codes only (the prompt path's int8-code norms) have no bf16 values to read
      const int kw = 128;  // the registry takes whole 128-column groups
      const std::vector<float> filler(1024, 1.f);
      const Dev<bf16> d_xw(fab, c, filler.data(), static_cast<size_t>(m) * kw * 2);
      const Dev<int8_t> codes(fab, c, filler.data(), 4096);
      const Dev<float> scales(fab, c, filler.data(), 4096);
      k::LoraModule wide = lm;
      wide.k = kw;  // only its shape is read before the refusal
      k::w4a16_pf_a8_input(q, d_xw.p, kw, m, kw, codes.p, scales.p, 4, nullptr, true);
      std::string msg;
      expect(throws([&] { k::lora_apply(q, m, d_xw.p, wide, d_out.p, ld, *attn.scratch); }, &msg) && msg.find("codes only") != std::string::npos,
             "codes-only input: lora_apply refuses rows written without bf16 values (" + msg + ")");
      k::w4a16_pf_a8_input_clear(q);
      expect(!k::w4a16_pf_codes_only(q, d_xw.p, kw, kw), "codes-only input: the mark goes with the registration");
    }

    fs::remove_all(base);
  } catch (const std::exception &e) {
    std::printf("[FAIL] exception: %s\n", e.what());
    return 1;
  }
  std::printf("%s: %d passed, %d failed\n", g_fail ? "FAILED" : "OK", g_pass, g_fail);
  return g_fail ? 1 : 0;
}
