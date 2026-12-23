// Changed by khr0za.
// blueshift-probe mlp35split: the qwen35 dense MLP with its intermediate columns split unevenly between the two cards,
// on real weights, against a host reference over the UNSPLIT matrices.
// The layers' gate | up and down are loaded twice through DenseStore, cut by the table --tp-split A:B gives (whole
// 128-column groups nearest the weights) and by the equal split, and run by one Mlp each. Per layer:
//   decode     Mlp::run at the uneven table: out within mlp35's bound of kernels::dense_mlp_ref over the whole gate, up
//              and down (no slice of any kind on the host side), both cards identical, run to run identical; every
//              intermediate column's h bit-equal to the equal split's (the one gate | up k split of Mlp::run); what a
//              card's own k split would move (reported).
//   many rows  Mlp::run_rows for each call size: sampled rows within the same bound of the same reference, both cards
//              identical, run to run identical; h against the equal split's (reported: the route goes by each call's
//              width).
//   control    down of card 1 cut at the equal split's offset while gate | up follow the table: the reference must
//              refuse it, in decode and in a many-row call.
//   served route (reported, no bound: the reference is W4A16) gate | up + swiglu as W4A8 on oneDNN at each table: how
//              many h elements differ between the tables.
// blueshift-probe mlp35split --model DIR --tp-split A:B [--layers 0,3] [--rows N] [--pf-chunk M] [--threads T]
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <optional>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "xenithium/arch/qwen35/arch.hpp"
#include "xenithium/arch/qwen35/mlp.hpp"
#include "xenithium/arch/qwen35/mlp_columns.hpp"
#include "xenithium/kernels/gemm/onednn_pf.hpp"
#include "xenithium/kernels/gemm/w4a16_gemm.hpp"
#include "xenithium/kernels/pack.hpp"
#include "xenithium/load/dense_store.hpp"
#include "xenithium/model/arch.hpp"
#include "xenithium/model/bulk_read.hpp"
#include "xenithium/model/checkpoint.hpp"
#include "xenithium/model/config.hpp"
#include "xenithium/rt/fabric.hpp"
#include "xenithium/serve/tp_split.hpp"
#include "probe.hpp"
#include "qwen35_host.hpp"

namespace {
namespace m = xenithium::model;
namespace k = xenithium::kernels;
namespace q35 = xenithium::arch::qwen35;
namespace u = xenithium::util;
using bf16 = sycl::ext::oneapi::bfloat16;

constexpr int kCards = 2;
// Rows of a many-row call the host reference is computed for: the whole MLP in double is ~270 M products per row.
constexpr int kSampledRows = 4;
// The served preset's oneDNN route: every W4A8 many-row GEMM (output width >= 1) from 512 rows.
constexpr int kOneDnnAllMinN = 1, kOneDnnPresetRows = 512;

// One split of the MLP's columns on the cards: the layers' matrices cut by the table, and an Mlp that reads them.
struct SplitLoad {
  u::CardSpans columns;
  std::vector<m::DenseSpec> plan;
  xenithium::load::DenseStore dense;
  q35::Mlp mlp;

  SplitLoad(xenithium::Fabric &fab, const q35::Config &cfg, const m::Checkpoint &ck, std::vector<m::DenseSpec> specs, const u::CardSpans &table, int threads)
      : columns(table), plan(std::move(specs)), dense(fab), mlp(fab, cfg, table) {
    q35::stamp_mlp_columns(plan, columns);
    q35::check_mlp_slices(ck, plan, cfg, columns);
    dense.load(ck, plan, threads);
  }
  [[nodiscard]] std::vector<q35::MlpWeights> weights(int layer) const {
    std::vector<q35::MlpWeights> w(kCards);
    for (int c = 0; c < kCards; ++c) w[static_cast<size_t>(c)] = mlp.weights(dense, c, layer);
    return w;
  }
};

const m::DenseSpec &layer_spec(const std::vector<m::DenseSpec> &plan, int layer, const char *module) {
  for (const m::DenseSpec &sp : plan)
    if (sp.layer == layer && sp.name.find(module) != std::string::npos) return sp;
  throw std::runtime_error(std::string("mlp35split: no ") + module + " of layer " + std::to_string(layer) + " in the plan");
}

// The layer's whole MLP on the host for x [rows][H]: gate | up [2 I][H] and down [H][I] read from the checkpoint with
// no split (one card, no span), kernels::dense_mlp_ref in double, one rounding to bf16.
std::vector<uint16_t> unsplit_reference(const m::Checkpoint &ck, const std::vector<m::DenseSpec> &plan, int layer, const q35::Config &cfg, int rows,
                                        const std::vector<float> &x) {
  m::DenseSpec gate = layer_spec(plan, layer, "gate_proj"), down = layer_spec(plan, layer, "down_proj");
  gate.spans = {}, down.spans = {};
  const auto gate_srcs = w4_sources(ck, gate), down_srcs = w4_sources(ck, down);
  const auto gate_buf = m::bulk_read(ck, gate_srcs), down_buf = m::bulk_read(ck, down_srcs);
  const int H = cfg.hidden, I = cfg.inter;
  const HostW4 gate_up = host_w4_slice(ck, gate, gate_buf, gate_srcs, 0, 1, 2 * I, H);
  const HostW4 down_all = host_w4_slice(ck, down, down_buf, down_srcs, 0, 1, H, I);
  if (gate_up.rows != 2 * I || down_all.rows != H) throw std::runtime_error("mlp35split: the unsplit host matrices are not [2 I][H] and [H][I]");
  std::vector<double> part(static_cast<size_t>(rows) * H);
  k::dense_mlp_ref(rows, H, I, x.data(), gate_up.gptq.data(), gate_up.scales.data(), down_all.gptq.data(), down_all.scales.data(), part.data());
  std::vector<uint16_t> ref(part.size());
  for (size_t i = 0; i < ref.size(); ++i) ref[i] = k::bf16_bits(static_cast<float>(part[i]));
  return ref;
}

std::vector<uint16_t> read_bf16(xenithium::Fabric &fab, int card, const bf16 *from, size_t elems) {
  std::vector<uint16_t> v(elems);
  fab.compute(static_cast<size_t>(card)).memcpy(v.data(), from, elems * 2).wait();
  return v;
}

// The cards' h rows side by side in column order, [rows][I]: card c's [rows][its columns] lands at its span's start.
std::vector<uint16_t> whole_h(xenithium::Fabric &fab, const u::CardSpans &columns, int rows, int inter, const bf16 *const *card_h) {
  std::vector<uint16_t> all(static_cast<size_t>(rows) * inter);
  for (int c = 0; c < columns.cards; ++c) {
    const u::CardRange own = u::card_range(columns, c);
    const std::vector<uint16_t> part = read_bf16(fab, c, card_h[c], static_cast<size_t>(rows) * own.size());
    for (int r = 0; r < rows; ++r)
      std::copy_n(part.begin() + static_cast<ptrdiff_t>(r * own.size()), own.size(), all.begin() + static_cast<ptrdiff_t>(static_cast<int64_t>(r) * inter + own.begin));
  }
  return all;
}

size_t differing(const std::vector<uint16_t> &a, const std::vector<uint16_t> &b) {
  size_t n = a.size() == b.size() ? 0 : std::max(a.size(), b.size());
  for (size_t i = 0; i < std::min(a.size(), b.size()); ++i) n += a[i] != b[i];
  return n;
}

// The rows `picked` of a [.][H] bf16 buffer, in that order.
std::vector<uint16_t> pick_rows(const std::vector<uint16_t> &all, const std::vector<int> &picked, int H) {
  std::vector<uint16_t> out;
  for (const int r : picked) out.insert(out.end(), all.begin() + static_cast<ptrdiff_t>(r) * H, all.begin() + static_cast<ptrdiff_t>(r + 1) * H);
  return out;
}

double rel_rms(const std::vector<uint16_t> &a, const std::vector<uint16_t> &b) {
  double diff = 0, base = 0;
  for (size_t i = 0; i < a.size(); ++i) {
    const double x = k::bf16_value(a[i]), y = k::bf16_value(b[i]);
    diff += (x - y) * (x - y), base += y * y;
  }
  return base > 0 ? std::sqrt(diff / base) : 0;
}

std::string diff_text(const MlpRefDiff &d) {
  char text[160];
  std::snprintf(text, sizeof text, "max %d ulp, worst %.2e, %zu / %zu off, %zu beyond the bound", d.max_ulp, d.worst, d.off, d.elems, d.beyond);
  return text;
}

struct Checks {
  int failed = 0;
  void operator()(bool ok, const std::string &what) {
    std::printf("[%s] %s\n", ok ? "PASS" : "FAIL", what.c_str());
    failed += !ok;
  }
};

}  // namespace

int cmd_mlp35_split(const std::string &model, const std::string &layers_arg, int rows, int rows_max, int threads) {
  const auto mc = m::ModelConfig::load(model);
  const auto arch = m::open_arch(mc);
  if (arch->id() != "qwen35") {
    std::fprintf(stderr, "mlp35split: %s is arch %s, not qwen35\n", model.c_str(), std::string(arch->id()).c_str());
    return 2;
  }
  const q35::Config cfg = q35::Config::parse(mc);
  const std::optional<xenithium::serve::TpSplit> split = xenithium::serve::parse_tp_split(g_tp_split);
  if (!split || split->mode != xenithium::serve::TpSplit::Mode::weights || rows < 1 || rows > q35::Mlp::kRows || rows_max < 64) {
    std::fprintf(stderr, "mlp35split: --tp-split A:B (two card weights; mlp35 checks the equal split), --rows 1..%d, --pf-chunk 64 or more\n", q35::Mlp::kRows);
    return 2;
  }
  const int H = cfg.hidden, I = cfg.inter;
  const u::CardSpans even = q35::mlp_even_columns(cfg, kCards);
  const u::CardSpans table = u::card_spans(I, q35::kMlpColumnGroup, q35::kMlpColumnGroup, split->weights);
  std::vector<int> layers;
  {
    std::stringstream ss(layers_arg);
    std::string t;
    while (std::getline(ss, t, ','))
      if (!t.empty()) layers.push_back(std::stoi(t));
  }
  const m::Checkpoint ck = m::Checkpoint::open(model);
  std::vector<m::DenseSpec> specs;
  for (const auto &sp : arch->dense_plan(ck, m::DeployParams{}))
    if (sp.store == m::DenseSpec::Store::w4 && sp.comp == m::Component::dense_mlp && std::find(layers.begin(), layers.end(), sp.layer) != layers.end())
      specs.push_back(sp);
  const auto loader = xenithium::l0::Loader::open();
  xenithium::Fabric fab(loader, {0, 1});
  SplitLoad uneven(fab, cfg, ck, specs, table, threads), equal(fab, cfg, ck, specs, even, threads);
  const std::string name = q35::mlp_columns_text(table);
  std::printf("mlp35split: layers %s, the MLP's %d columns per card %s (--tp-split %s) beside %s; reference: the unsplit matrices\n", layers_arg.c_str(), I,
              name.c_str(), g_tp_split.c_str(), q35::mlp_columns_text(even).c_str());
  Checks check;
  check(true, "load: gate, up and down of each card name the same columns at " + name + " and at the equal split (check_mlp_slices)");

  // Inputs ~N(0, 1) as bf16 (a residual stream after a norm is O(1)), the same on both cards: rows_max rows, of which
  // a decode step takes the first `rows`.
  std::mt19937 rng(11);
  std::normal_distribution<float> nd(0.f, 1.f);
  std::vector<bf16> xb(static_cast<size_t>(rows_max) * H);
  std::vector<float> xf(xb.size());
  for (size_t i = 0; i < xb.size(); ++i) xb[i] = bf16(nd(rng)), xf[i] = static_cast<float>(xb[i]);
  std::vector<const bf16 *> x(kCards);
  std::vector<bf16 *> out(kCards);
  for (int c = 0; c < kCards; ++c) {
    auto *d = static_cast<bf16 *>(fab.alloc(static_cast<size_t>(c), xb.size() * 2));
    fab.compute(static_cast<size_t>(c)).memcpy(d, xb.data(), xb.size() * 2).wait();
    x[static_cast<size_t>(c)] = d;
    out[static_cast<size_t>(c)] = static_cast<bf16 *>(fab.alloc(static_cast<size_t>(c), xb.size() * 2));
  }
  uneven.mlp.reserve_rows(rows_max);
  equal.mlp.reserve_rows(rows_max);
  const std::vector<int> call_rows = {64, rows_max};
  const bool control = table[1].len < even[1].len;  // card 1's narrower down fits inside the equal split's slice

  for (const int L : layers) {
    const std::string at = "layer " + std::to_string(L) + ", " + name + ": ";
    const std::vector<q35::MlpWeights> w = uneven.weights(L), w_even = equal.weights(L);
    // The control's weights: card 1's down is the first table[1].len columns of the EQUAL split's slice (columns from
    // the equal offset on), where the table puts later columns; every shape still fits.
    std::vector<q35::MlpWeights> w_miscut = w;
    if (control) w_miscut[1].down = w_even[1].down, w_miscut[1].down.k = table[1].len;

    // ---- decode ----
    const std::vector<uint16_t> ref = unsplit_reference(ck, uneven.plan, L, cfg, rows, xf);
    auto decode = [&](q35::Mlp &mlp, const std::vector<q35::MlpWeights> &weights, int gu_ksplit, int card) {
      mlp.run(rows, x, weights, gu_ksplit);
      mlp.wait();
      return read_bf16(fab, card, mlp.card(card).out, ref.size());
    };
    const std::vector<uint16_t> got0 = decode(uneven.mlp, w, 0, 0), got1 = read_bf16(fab, 1, uneven.mlp.card(1).out, ref.size());
    const bf16 *h_uneven[kCards] = {uneven.mlp.card(0).h, uneven.mlp.card(1).h}, *h_equal[kCards] = {equal.mlp.card(0).h, equal.mlp.card(1).h};
    const std::vector<uint16_t> h_split = whole_h(fab, table, rows, I, h_uneven);
    const std::vector<uint16_t> again0 = decode(uneven.mlp, w, 0, 0), again1 = read_bf16(fab, 1, uneven.mlp.card(1).out, ref.size());
    const MlpRefDiff d = mlp_ref_diff(got0, ref, rows, H);
    check(d.within(), at + "decode, " + std::to_string(rows) + " rows: out within the bound of the unsplit reference (" + diff_text(d) + ")");
    check(got0 == got1 && got0 == again0 && got1 == again1, at + "decode: both cards identical, run to run identical");
    const std::vector<uint16_t> even_out = decode(equal.mlp, w_even, 0, 0);
    const std::vector<uint16_t> h_even = whole_h(fab, even, rows, I, h_equal);
    check(mlp_ref_diff(even_out, ref, rows, H).within(), at + "decode: the equal split within the same bound of the same reference (" +
                                                             diff_text(mlp_ref_diff(even_out, ref, rows, H)) + ")");
    const size_t h_moved = differing(h_split, h_even);
    check(h_moved == 0, at + "decode: every intermediate column's h equals the equal split's bit for bit (" + std::to_string(h_moved) + " of " +
                            std::to_string(h_even.size()) + " differ)");
    std::printf("[INFO] %sdecode: out differs from the equal split's in %zu of %zu elements, rel rms %.2e (down's sum is cut at another column)\n", at.c_str(),
                differing(got0, even_out), ref.size(), rel_rms(got0, even_out));
    {  // what a card's own k split would do: the split its device picks for its own gate | up width
      const int own_ks = k::w4a16_auto_ksplit(fab.compute(1), 2 * table[1].len, H), pinned_ks = k::w4a16_auto_ksplit(fab.compute(1), uneven.mlp.gate_up_ksplit_n(), H);
      if (own_ks == pinned_ks) {
        std::printf("[INFO] %sdecode: card 1's own gate | up k split is the equal split's (%d)\n", at.c_str(), pinned_ks);
      } else {
        decode(uneven.mlp, w, own_ks, 0);
        const size_t own_moved = differing(whole_h(fab, table, rows, I, h_uneven), h_even);
        std::printf("[INFO] %sdecode: at card 1's own gate | up k split (%d, the equal split's is %d) %zu of %zu h elements differ from the equal split's\n",
                    at.c_str(), own_ks, pinned_ks, own_moved, h_even.size());
      }
    }
    if (control) {
      const MlpRefDiff bad = mlp_ref_diff(decode(uneven.mlp, w_miscut, 0, 0), ref, rows, H);
      check(!bad.within() && bad.beyond * 2 > bad.elems, at + "control, decode: down cut at the equal offset is refused by the reference (" + diff_text(bad) + ")");
    }

    // ---- many rows ----
    for (const int rows_call : call_rows) {
      const std::string call = at + std::to_string(rows_call) + "-row call: ";
      std::vector<int> picked;
      for (int i = 0; i < kSampledRows; ++i) picked.push_back(i * (rows_call - 1) / (kSampledRows - 1));
      std::vector<float> x_picked;
      for (const int r : picked) x_picked.insert(x_picked.end(), xf.begin() + static_cast<ptrdiff_t>(r) * H, xf.begin() + static_cast<ptrdiff_t>(r + 1) * H);
      const std::vector<uint16_t> ref_rows = unsplit_reference(ck, uneven.plan, L, cfg, kSampledRows, x_picked);
      auto many = [&](q35::Mlp &mlp, const std::vector<q35::MlpWeights> &weights, int card) {
        mlp.run_rows(rows_call, x, weights, out);
        mlp.wait();
        return read_bf16(fab, card, out[static_cast<size_t>(card)], static_cast<size_t>(rows_call) * H);
      };
      const std::vector<uint16_t> all0 = many(uneven.mlp, w, 0), all1 = read_bf16(fab, 1, out[1], all0.size());
      const bf16 *hr_uneven[kCards] = {uneven.mlp.rows_h(0), uneven.mlp.rows_h(1)}, *hr_equal[kCards] = {equal.mlp.rows_h(0), equal.mlp.rows_h(1)};
      const std::vector<uint16_t> hr_split = whole_h(fab, table, rows_call, I, hr_uneven);
      const std::vector<uint16_t> rerun0 = many(uneven.mlp, w, 0), rerun1 = read_bf16(fab, 1, out[1], all0.size());
      const MlpRefDiff dr = mlp_ref_diff(pick_rows(all0, picked, H), ref_rows, kSampledRows, H);
      check(dr.within(), call + std::to_string(kSampledRows) + " sampled rows within the bound of the unsplit reference (" + diff_text(dr) + ")");
      check(all0 == all1 && all0 == rerun0 && all1 == rerun1, call + "both cards identical, run to run identical");
      const std::vector<uint16_t> even_rows = many(equal.mlp, w_even, 0);
      const std::vector<uint16_t> hr_even = whole_h(fab, even, rows_call, I, hr_equal);
      std::printf("[INFO] %sh differs from the equal split's in %zu of %zu elements; out in %zu of %zu, rel rms %.2e\n", call.c_str(), differing(hr_split, hr_even),
                  hr_even.size(), differing(all0, even_rows), all0.size(), rel_rms(all0, even_rows));
      if (control) {
        const MlpRefDiff bad = mlp_ref_diff(pick_rows(many(uneven.mlp, w_miscut, 0), picked, H), ref_rows, kSampledRows, H);
        check(!bad.within() && bad.beyond * 2 > bad.elems, call + "control: down cut at the equal offset is refused by the reference (" + diff_text(bad) + ")");
      }
    }
    check(uneven.mlp.wire_error(0) == 0 && uneven.mlp.wire_error(1) == 0 && equal.mlp.wire_error(0) == 0 && equal.mlp.wire_error(1) == 0,
          at + "pair wires: no mailbox timeout");

    // ---- the served many-row route: gate | up + swiglu as W4A8 on oneDNN, h written in full ----
    try {
      k::w4a16_pf_set_a8(true);
      for (int c = 0; c < kCards; ++c) k::w4a16_pf_a8_reserve(fab.compute(static_cast<size_t>(c)), rows_max, std::max(H, I));
      k::w4a16_pf_set_onednn(kOneDnnAllMinN);
      k::w4a16_pf_set_onednn_rows(kOneDnnPresetRows);
      auto glu_h = [&](const SplitLoad &load, const std::vector<q35::MlpWeights> &weights) {
        std::vector<bf16 *> h(kCards);
        for (int c = 0; c < kCards; ++c) {
          const int ipc = load.mlp.ipc(c);
          h[static_cast<size_t>(c)] = static_cast<bf16 *>(fab.alloc(static_cast<size_t>(c), static_cast<size_t>(rows_max) * ipc * 2));
          k::w4a16_gemm_pf_swiglu(fab.compute(static_cast<size_t>(c)), rows_max, x[static_cast<size_t>(c)], H, weights[static_cast<size_t>(c)].gate_up.w,
                                  weights[static_cast<size_t>(c)].gate_up.scales, h[static_cast<size_t>(c)], ipc, ipc, H);
        }
        for (int c = 0; c < kCards; ++c) fab.compute(static_cast<size_t>(c)).wait_and_throw();
        const bf16 *card_h[kCards] = {h[0], h[1]};
        std::vector<uint16_t> all = whole_h(fab, load.columns, rows_max, I, card_h);
        for (bf16 *p : h) fab.release(p);
        return all;
      };
      const std::vector<uint16_t> a8_split = glu_h(uneven, w), a8_even = glu_h(equal, w_even), a8_again = glu_h(equal, w_even);
      std::printf("[INFO] %sW4A8 gate | up on oneDNN, %d rows: %zu of %zu h elements differ from the equal split's (the equal split run twice: %zu differ)\n",
                  at.c_str(), rows_max, differing(a8_split, a8_even), a8_even.size(), differing(a8_again, a8_even));
    } catch (const std::exception &e) {
      std::printf("[INFO] %sW4A8 gate | up on oneDNN: not run (%s)\n", at.c_str(), e.what());
    }
    k::w4a16_pf_set_onednn(0);
    k::w4a16_pf_set_a8(false);
  }
  for (int c = 0; c < kCards; ++c) {
    fab.release(const_cast<bf16 *>(x[static_cast<size_t>(c)]));
    fab.release(out[static_cast<size_t>(c)]);
  }
  std::printf("mlp35split: %s - %zu layer(s) at %s vs dense_mlp_ref over the unsplit matrices (2 ulps of max(|ref|, rms), <= 5 %% off)%s\n",
              check.failed ? "FAIL" : "PASS", layers.size(), name.c_str(), control ? "" : "; no control (card 1 holds the wider span)");
  return check.failed ? 1 : 0;
}
