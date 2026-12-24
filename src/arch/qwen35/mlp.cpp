// Changed by khr0za.
#include "xenithium/arch/qwen35/mlp.hpp"

#include <algorithm>
#include <stdexcept>
#include <string>

#include "xenithium/kernels/gemm/nvfp4.hpp"
#include "xenithium/kernels/gemm/pf_dense.hpp"
#include "xenithium/kernels/gemm/w4a16_gemm.hpp"
#include "xenithium/kernels/gemm/w8g32.hpp"

namespace xenithium::arch::qwen35 {

namespace {
// [rows][2 ipc] fp32 gate | up, [rows][ipc] bf16 h, [rows][hidden] fp32 partial / bf16 out
size_t gate_up_bytes(int rows, int ipc) { return static_cast<size_t>(rows) * 2 * static_cast<size_t>(ipc) * 4; }
size_t h_bytes(int rows, int ipc) { return static_cast<size_t>(rows) * static_cast<size_t>(ipc) * 2; }
size_t part_bytes(int rows, int hidden) { return static_cast<size_t>(rows) * static_cast<size_t>(hidden) * 4; }
size_t out_bytes(int rows, int hidden) { return static_cast<size_t>(rows) * static_cast<size_t>(hidden) * 2; }
// the intermediate columns card `card` holds: its span of the load's table
int ipc_of(const util::CardSpans &columns, int card) { return static_cast<int>(util::card_range(columns, card).size()); }

std::string shape_text(int n, int k) { return "[" + std::to_string(n) + "][" + std::to_string(k) + "]"; }

constexpr int kPfShapeByRows = -1;  // the many-row GEMM's launch shape left to the call's rows (w4a16_gemm_pf_swiglu)
}  // namespace

// One k split of gate | up for every card: an intermediate column's dot product then sums its k groups in the same
// order whichever card holds the column. The device's own split of the equal split's width, as the kernel picks it
// for that width when asked for none; a decode step and a short prompt call (the decode GEMM's) both take it.
int Mlp::gate_up_step_ksplit(int c) { return kernels::w4a16_auto_ksplit(fab_.compute(static_cast<size_t>(c)), gate_up_ksplit_n_, hidden_); }

size_t MlpBytes::total() const {
  return card_alloc_bytes(gate_up) + card_alloc_bytes(h) + card_alloc_bytes(part) + card_alloc_bytes(out) + card_alloc_bytes(silu) +
         wire_inbox.value_or(0) + card_alloc_bytes(wire_error);
}

size_t MlpRowsBytes::total() const {
  return card_alloc_bytes(gate_up) + card_alloc_bytes(h) + card_alloc_bytes(part) + wire_inbox.value_or(0) + card_alloc_bytes(wire_error);
}

MlpBytes Mlp::bytes_of(const Config &cfg, const util::CardSpans &columns, int card, int rows) {
  const int ipc = ipc_of(columns, card);
  const bool wire = columns.cards > 1;  // the two-card sum
  return {.gate_up = gate_up_bytes(rows, ipc),
          .h = h_bytes(rows, ipc),
          .part = part_bytes(rows, cfg.hidden),
          .out = out_bytes(rows, cfg.hidden),
          .silu = static_cast<size_t>(kernels::kSiluTabSize) * 4,
          .wire_inbox = bytes_if(wire, [&] { return kernels::pair_wire_words(cfg.hidden) * 4; }),
          .wire_error = bytes_if(wire, [] { return kStatusWordsBytes; })};
}

MlpRowsBytes Mlp::rows_bytes_of(const Config &cfg, const util::CardSpans &columns, int card, int rows_max, const MlpRowsSetup &setup) {
  const int ipc = ipc_of(columns, card);
  const bool wire = columns.cards > 1 && !setup.lent_wire;  // the MLP's own rows wire
  return {.gate_up = bytes_if(setup.gate_up, [&] { return gate_up_bytes(rows_max, ipc); }),
          .h = bytes_if(!setup.lent_h, [&] { return h_bytes(rows_max, ipc); }),
          .part = part_bytes(rows_max, cfg.hidden),
          .wire_inbox = bytes_if(wire, [&] { return kernels::pair_rows_wire_words(rows_max, cfg.hidden) * 4; }),
          .wire_error = bytes_if(wire, [] { return kStatusWordsBytes; })};
}

Mlp::Mlp(Fabric &fab, const Config &cfg, const util::CardSpans &columns, int rows) : fab_(fab), cfg_(cfg), columns_(columns), step_rows_(rows) {
  if (rows < 1 || rows > kRows) throw std::invalid_argument("qwen35 mlp: rows 1..kRows");
  const int C = static_cast<int>(fab.size());
  if (C > 2) throw std::runtime_error("qwen35 mlp: the pair wire pairs exactly two cards");
  check_mlp_columns(cfg, columns, C);
  if (cfg.hidden % 64) throw std::runtime_error("qwen35 mlp: hidden size " + std::to_string(cfg.hidden) + " is not a multiple of 64");
  hidden_ = cfg.hidden;
  gate_up_ksplit_n_ = 2 * ipc_of(mlp_even_columns(cfg, C), 0);
  cards_.resize(static_cast<size_t>(C));
  ev_.resize(static_cast<size_t>(C));
  for (int c = 0; c < C; ++c) {
    Card &k = cards_[static_cast<size_t>(c)];
    const MlpBytes bytes = bytes_of(cfg, columns, c, step_rows_);
    auto dev = [&](size_t b) { return fab.alloc(static_cast<size_t>(c), card_alloc_bytes(b)); };
    k.gu = static_cast<float *>(dev(bytes.gate_up));
    k.h = static_cast<bf16 *>(dev(bytes.h));
    k.part = static_cast<float *>(dev(bytes.part));
    k.out = static_cast<bf16 *>(dev(bytes.out));
    k.silu = static_cast<float *>(dev(bytes.silu));
    if (bytes.wire_inbox) {
      k.wire.inbox = static_cast<uint32_t *>(fab.alloc_mailbox(static_cast<size_t>(c), *bytes.wire_inbox));
      k.wire.error = static_cast<uint32_t *>(dev(*bytes.wire_error));
    }
  }
  for (int c = 0; c < C; ++c) {
    Card &k = cards_[static_cast<size_t>(c)];
    const MlpBytes bytes = bytes_of(cfg, columns, c, step_rows_);
    auto &q = fab.compute(static_cast<size_t>(c));
    // Dead rows of the GEMM inputs must hold finite values: zero them once.
    q.memset(k.gu, 0, bytes.gate_up);
    q.memset(k.h, 0, bytes.h);
    q.memset(k.part, 0, bytes.part);
    kernels::swiglu_table(q, k.silu);
    if (C > 1) {
      k.wire.peer_inbox = cards_[static_cast<size_t>((c + 1) % C)].wire.inbox;
      kernels::pair_wire_init(q, hidden_, k.wire.inbox);
      q.memset(k.wire.error, 0, kStatusWordsBytes);
    }
    q.wait();
  }
}

Mlp::~Mlp() {
  for (size_t c = 0; c < cards_.size(); ++c) fab_.compute(c).wait();
  for (Card &k : cards_)
    for (void *p : {(void *)k.gu, (void *)k.h, (void *)k.part, (void *)k.out, (void *)k.silu, (void *)k.wire.inbox, (void *)k.wire.error})
      if (p) fab_.release(p);
  for (Rows &r : rows_)
    for (void *p : {(void *)r.gu, h_ext_ ? nullptr : (void *)r.h, (void *)r.part, wire_ext_ ? nullptr : (void *)r.wire.inbox,
                    wire_ext_ ? nullptr : (void *)r.wire.error})
      if (p) fab_.release(p);
}

void Mlp::reserve_rows(int rows_max, const std::vector<bf16 *> &h, const std::vector<const kernels::PairRowsWire *> &wire) {
  if (rows_max <= rows_max_) return;
  if (rows_max_ > 0) throw std::logic_error("qwen35 mlp: reserve_rows once");
  const int C = static_cast<int>(cards_.size());
  if (!h.empty() && static_cast<int>(h.size()) != C) throw std::invalid_argument("qwen35 mlp: reserve_rows takes one h per card");
  if (!wire.empty() && static_cast<int>(wire.size()) != C) throw std::invalid_argument("qwen35 mlp: reserve_rows takes one wire per card");
  h_ext_ = !h.empty();
  wire_ext_ = !wire.empty();
  ext_wire_ = wire;
  rows_.resize(static_cast<size_t>(C));
  for (int c = 0; c < C; ++c) {
    Rows &r = rows_[static_cast<size_t>(c)];
    // gu: on the first unfused call
    const MlpRowsBytes bytes = rows_bytes_of(cfg_, columns_, c, rows_max, {.lent_h = h_ext_, .lent_wire = wire_ext_, .gate_up = false});
    auto dev = [&](size_t b) { return fab_.alloc(static_cast<size_t>(c), card_alloc_bytes(b)); };
    r.h = bytes.h ? static_cast<bf16 *>(dev(*bytes.h)) : h[static_cast<size_t>(c)];
    r.part = static_cast<float *>(dev(bytes.part));
    if (C > 1 && wire_ext_) {
      if (wire[static_cast<size_t>(c)]->rows_max < rows_max || wire[static_cast<size_t>(c)]->n_max < hidden_)
        throw std::invalid_argument("qwen35 mlp: the caller's wire is short of rows_max rows");
      r.wire = {};  // run_rows reads the caller's wire at each call (its bf16 flag stays the MLP's own: fp32)
    } else if (bytes.wire_inbox) {
      r.wire.inbox = static_cast<uint32_t *>(fab_.alloc_mailbox(static_cast<size_t>(c), *bytes.wire_inbox));
      r.wire.error = static_cast<uint32_t *>(dev(*bytes.wire_error));
      r.wire.rows_max = rows_max;
      r.wire.n_max = hidden_;
    }
  }
  for (int c = 0; c < C; ++c) {
    Rows &r = rows_[static_cast<size_t>(c)];
    auto &q = fab_.compute(static_cast<size_t>(c));
    if (C > 1 && !wire_ext_) {
      r.wire.peer_inbox = rows_[static_cast<size_t>((c + 1) % C)].wire.inbox;
      kernels::pair_rows_wire_init(q, rows_max, hidden_, r.wire.inbox);
      q.memset(r.wire.error, 0, kStatusWordsBytes);
    }
    q.wait();
  }
  rows_max_ = rows_max;
}

float *Mlp::alloc_rows_gate_up(int c) {
  return static_cast<float *>(fab_.alloc(static_cast<size_t>(c), card_alloc_bytes(gate_up_bytes(rows_max_, ipc(c)))));
}

void Mlp::reserve_rows_gu() {
  if (rows_max_ < 1) throw std::logic_error("qwen35 mlp: reserve_rows_gu after reserve_rows");
  for (size_t c = 0; c < rows_.size(); ++c)
    if (!rows_[c].gu) rows_[c].gu = alloc_rows_gate_up(static_cast<int>(c));
}

// Card c's unfused gate | up of rows [lo, lo + rows) into the fp32 gu, the layer's gate / up deltas added, then swiglu
// into h (bf16 values, no codes: a W4A8 down quantises h itself).
void Mlp::gate_up_unfused(int c, int lo, int rows, const bf16 *x, const MlpWeights &w) {
  Rows &r = rows_[static_cast<size_t>(c)];
  Events &ev = ev_[static_cast<size_t>(c)];
  auto &q = fab_.compute(static_cast<size_t>(c));
  const int ipc = this->ipc(c), gate_up_n = 2 * ipc;  // the card's columns: gu's row is [gate | up], h's row the columns
  const bf16 *xr = x + static_cast<size_t>(lo) * hidden_;
  if (w.dense() && !w.lora) {  // swiglu in the GEMM's epilogue (same bits)
    const float *silu = cards_[static_cast<size_t>(c)].silu;
    bf16 *h = r.h + static_cast<size_t>(lo) * ipc;
    if (w.gate_up_d.kind == kernels::DenseKind::nvfp4 ? kernels::nvfp4_pf_swiglu_fits(rows, w.gate_up_d, xr, hidden_)
                                                      : kernels::w8g32_pf_swiglu_fits(rows, w.gate_up_d, xr, hidden_)) {
      ev.gu = ev.silu = w.gate_up_d.kind == kernels::DenseKind::nvfp4 ? kernels::nvfp4_pf_swiglu(q, rows, w.gate_up_d, xr, hidden_, silu, h, ipc)
                                                                      : kernels::w8g32_pf_swiglu(q, rows, w.gate_up_d, xr, hidden_, silu, h, ipc);
      return;
    }
  }
  if (!r.gu) r.gu = alloc_rows_gate_up(c);
  float *gu = r.gu + static_cast<size_t>(lo) * gate_up_n;
  ev.gu = w.dense() ? kernels::pf_dense(q, rows, w.gate_up_d, xr, hidden_, {.f32 = gu, .ld = gate_up_n})
                    : kernels::w4a16_gemm_pf(q, rows, xr, hidden_, w.gate_up.w, w.gate_up.scales, gu, gate_up_n, gate_up_n, hidden_);
  if (w.lora)
    for (const kernels::LoraModule *lm : {&w.lora->gate, &w.lora->up})  // up's out_off is ipc: its half of the row
      if (lm->present()) ev.gu = kernels::lora_apply(q, rows, xr, *lm, gu, gate_up_n, *w.lora->scratch);
  ev.silu = kernels::swiglu(q, rows, ipc, gu, r.h + static_cast<size_t>(lo) * ipc);
  kernels::w4a16_pf_a8_input_clear(q);  // h rewritten without codes (drops a W4A8 GLU's registered h codes)
}

void Mlp::gate_up_rows(int c, int lo, int rows, const bf16 *x, const MlpWeights &w) {
  if (lo < 0 || rows < 1 || lo + rows > rows_max_) throw std::invalid_argument("qwen35 mlp: gate_up_rows past reserve_rows");
  if (w.dense() || (w.lora && w.lora->gate_up())) return gate_up_unfused(c, lo, rows, x, w);  // the deltas need the fp32 gate | up
  Rows &r = rows_[static_cast<size_t>(c)];
  const int ipc = this->ipc(c);
  // h's only reader is down (run_rows): on W4A8 it takes the codes. A down delta reads the bf16 h: written in full then.
  kernels::w4a16_pf_set_h_codes_only(!(w.lora && w.lora->down.present()));
  ev_[static_cast<size_t>(c)].gu = ev_[static_cast<size_t>(c)].silu =
      kernels::w4a16_gemm_pf_swiglu(fab_.compute(static_cast<size_t>(c)), rows, x + static_cast<size_t>(lo) * hidden_, hidden_, w.gate_up.w, w.gate_up.scales,
                                    r.h + static_cast<size_t>(lo) * ipc, ipc, ipc, hidden_, kPfShapeByRows, gate_up_step_ksplit(c));
  kernels::w4a16_pf_set_h_codes_only(false);
}

void Mlp::run_rows(int m, const std::vector<const bf16 *> &x, const std::vector<MlpWeights> &w, const std::vector<bf16 *> &out, bool reduce, bool fused,
                   const kernels::PairSplitSend *const *send, bool gu_ready, int parity) {
  const size_t C = cards_.size();
  if (m < 1 || m > rows_max_) throw std::invalid_argument("qwen35 mlp: run_rows past reserve_rows");
  if (x.size() != C || w.size() != C || out.size() != C) throw std::invalid_argument("qwen35 mlp: one input, weight set and output per card");
  if (send && (reduce || C != 2)) throw std::invalid_argument("qwen35 mlp: send is the split sum's (two cards, reduce false)");
  if (gu_ready && !fused) throw std::invalid_argument("qwen35 mlp: gu_ready is the fused path's");
  sent_.assign(C, sycl::event{});
  for (size_t c = 0; c < C; ++c) {
    Rows &r = rows_[c];
    auto &q = fab_.compute(c);
    // the card's columns: h's row stride and width, down's k (stride == width keeps a short call on its short route)
    const int ipc = this->ipc(static_cast<int>(c));
    const MlpLora *lora = w[c].lora;
    const bool gu_lora = lora && lora->gate_up();
    const bool dn_lora = lora && lora->down.present();
    if (gu_ready) {
      // h filled by gate_up_rows (its gate | up deltas applied there)
    } else if (fused && !gu_lora && !w[c].dense()) {
      // h's only reader is down below; on W4A8 it takes the codes (a split down starts at row m / 2: codes are found
      // from a row that is a multiple of 4). A down delta reads the bf16 h: written in full then.
      const bool codes_only = (!send || (m / 2) % 4 == 0) && !dn_lora;
      kernels::w4a16_pf_set_h_codes_only(codes_only);
      ev_[c].gu = ev_[c].silu = kernels::w4a16_gemm_pf_swiglu(q, m, x[c], hidden_, w[c].gate_up.w, w[c].gate_up.scales, r.h, ipc, ipc, hidden_, kPfShapeByRows,
                                                              gate_up_step_ksplit(static_cast<int>(c)));
      kernels::w4a16_pf_set_h_codes_only(false);
    } else {
      gate_up_unfused(static_cast<int>(c), 0, m, x[c], w[c]);
    }
    auto down = [&](int lo, int rows) -> sycl::event {
      if (w[c].dense())
        return kernels::pf_dense(q, rows, w[c].down_d, r.h + static_cast<size_t>(lo) * ipc, ipc, {.f32 = r.part + static_cast<size_t>(lo) * hidden_, .ld = hidden_});
      return kernels::w4a16_gemm_pf(q, rows, r.h + static_cast<size_t>(lo) * ipc, ipc, w[c].down.w, w[c].down.scales, r.part + static_cast<size_t>(lo) * hidden_,
                                    hidden_, hidden_, ipc);
    };
    if (send && send[c] && !dn_lora) {  // the peer's rows first, their copy beside the own rows (a LoRA down: the plain sum)
      const kernels::PairSplitSend &sd = *send[c];
      const int card = static_cast<int>(c);
      const kernels::RowRange peer = kernels::pair_split_owner_rows(*sd.sp, 1 - card, m), own = kernels::pair_split_owner_rows(*sd.sp, card, m);
      if (peer.rows() > 0) down(peer.lo, peer.rows());
      sent_[c] = kernels::pair_split_send(q, sd.side, card, m, hidden_, r.part, *sd.sp, sd.seq);
      if (own.rows() > 0) ev_[c].down = down(own.lo, own.rows());
    } else {
      ev_[c].down = down(0, m);
    }
    if (dn_lora) ev_[c].down = kernels::lora_apply(q, m, r.h, lora->down, r.part, hidden_, *lora->scratch);  // the down delta before the sum
    if (reduce) {
      kernels::PairRowsWire xw{};
      if (wire_ext_ && C > 1) {
        xw = *ext_wire_[c];
        xw.bf16 = false;  // the MLP's prefill sums stay fp32
      }
      ev_[c].reduce = kernels::pair_reduce_rows(q, m, hidden_, r.part, C > 1 ? (wire_ext_ ? &xw : &r.wire) : nullptr, wire_ext_ ? parity : rows_parity_, out[c]);
    }
  }
  if (reduce && !wire_ext_) rows_parity_ ^= 1;
}

MlpWeights Mlp::weights(const load::DenseStore &dense, int card, int layer) const {
  const std::string P = cfg_.prefix + "layers." + std::to_string(layer) + ".mlp.";
  MlpWeights w;
  if (cfg_.w_dense) {
    w.gate_up_d = dense.at(card, cfg_.packed_name(P + "gate_proj")).dense();
    w.down_d = dense.at(card, cfg_.packed_name(P + "down_proj")).dense();
    return w;
  }
  w.gate_up = dense.at(card, cfg_.packed_name(P + "gate_proj")).w4();
  w.down = dense.at(card, cfg_.packed_name(P + "down_proj")).w4();
  return w;
}

void Mlp::check_slices(const std::vector<MlpWeights> &w) const {
  for (size_t c = 0; c < w.size(); ++c) {
    const int ipc = this->ipc(static_cast<int>(c));
    if (w[c].dense() && w[c].lora) throw std::invalid_argument("qwen35 mlp: no adapter deltas on dense weights");
    const auto check = [&](const auto &gate_up, const auto &down) {
      if (gate_up.n == 2 * ipc && gate_up.k == hidden_ && down.n == hidden_ && down.k == ipc) return;
      throw std::invalid_argument("qwen35 mlp: card " + std::to_string(c) + " holds gate | up " + shape_text(gate_up.n, gate_up.k) + " and down " +
                                  shape_text(down.n, down.k) + ", its " + std::to_string(ipc) + " columns of " + mlp_columns_text(columns_) + " need " +
                                  shape_text(2 * ipc, hidden_) + " and " + shape_text(hidden_, ipc) + " (load the store's plan with the same columns: stamp_mlp_columns)");
    };
    if (w[c].dense()) check(w[c].gate_up_d, w[c].down_d);
    else check(w[c].gate_up, w[c].down);
  }
}

void Mlp::run(int rows, const std::vector<const bf16 *> &x, const std::vector<MlpWeights> &w, int gu_ksplit, int dn_ksplit) {
  const size_t C = cards_.size();
  if (rows < 1 || rows > step_rows_) throw std::invalid_argument("qwen35 mlp: rows");
  if (x.size() != C || w.size() != C) throw std::invalid_argument("qwen35 mlp: one input and one weight set per card");
  check_slices(w);
  for (size_t c = 0; c < C; ++c) {
    Card &k = cards_[c];
    auto &q = fab_.compute(c);
    const int ipc = this->ipc(static_cast<int>(c));
    const int gate_up_ks = gu_ksplit > 0 ? gu_ksplit : gate_up_step_ksplit(static_cast<int>(c));
    const MlpLora *lora = w[c].lora;
    if (w[c].dense()) {
      // swiglu in the gate|up epilogue (same bits). Not at 17-32 rows: there w8g32_gemm reads each weight tile once for both
      // 16-row halves of a step, the fused launch once per half (Muse at 8 and 16 streams: 7-9 % slower, measured).
      if (fused_ && rows <= 16 && w[c].gate_up_d.kind == kernels::DenseKind::i8g32) {
        ev_[c].gu = ev_[c].silu = kernels::w8g32_gemm_swiglu(q, rows, x[c], w[c].gate_up_d, k.silu, k.h, gu_ksplit);
      } else if (fused_ && w[c].gate_up_d.kind == kernels::DenseKind::nvfp4) {
        ev_[c].gu = ev_[c].silu = kernels::nvfp4_gemm_swiglu(q, rows, x[c], w[c].gate_up_d, k.silu, k.h, gu_ksplit);
      } else {
        ev_[c].gu = kernels::dense_gemm(q, rows, x[c], w[c].gate_up_d, k.gu, gu_ksplit);
        ev_[c].silu = kernels::swiglu(q, rows, ipc, k.gu, k.h);
      }
      ev_[c].down = kernels::dense_gemm(q, rows, k.h, w[c].down_d, k.part, dn_ksplit);
      ev_[c].reduce = kernels::pair_reduce(q, rows, hidden_, k.part, C > 1 ? &k.wire : nullptr, parity_, k.out);
      continue;
    }
    if (fused_ && !(lora && lora->gate_up())) {  // swiglu in the gate|up epilogue (same bits); a LoRA gate | up needs the fp32 gu
      ev_[c].gu = ev_[c].silu = kernels::w4a16_gemm_rows_swiglu(q, rows, x[c], w[c].gate_up.w, w[c].gate_up.scales, k.silu, k.h, ipc, hidden_, gate_up_ks);
    } else {
      ev_[c].gu = kernels::w4a16_gemm_rows(q, rows, x[c], w[c].gate_up.w, w[c].gate_up.scales, k.gu, 2 * ipc, hidden_, gate_up_ks);
      if (lora)
        for (const kernels::LoraModule *lm : {&lora->gate, &lora->up})  // up's out_off is ipc: its half of the row
          if (lm->present()) ev_[c].gu = kernels::lora_apply(q, rows, x[c], *lm, k.gu, 2 * ipc, *lora->scratch);
      ev_[c].silu = kernels::swiglu(q, rows, ipc, k.gu, k.h);
    }
    ev_[c].down = kernels::w4a16_gemm_rows(q, rows, k.h, w[c].down.w, w[c].down.scales, k.part, hidden_, ipc, dn_ksplit);
    if (lora && lora->down.present()) ev_[c].down = kernels::lora_apply(q, rows, k.h, lora->down, k.part, hidden_, *lora->scratch);  // before the reduce
    ev_[c].reduce = kernels::pair_reduce(q, rows, hidden_, k.part, C > 1 ? &k.wire : nullptr, parity_, k.out);
  }
  parity_ ^= 1;
}

void Mlp::wait() {
  for (size_t c = 0; c < cards_.size(); ++c) fab_.compute(c).wait_and_throw();
}

uint32_t Mlp::wire_error(int c) {
  uint32_t e = 0, f = 0;
  if (cards_[static_cast<size_t>(c)].wire.error) fab_.compute(static_cast<size_t>(c)).memcpy(&e, cards_[static_cast<size_t>(c)].wire.error, 4).wait();
  if (!rows_.empty() && rows_[static_cast<size_t>(c)].wire.error)
    fab_.compute(static_cast<size_t>(c)).memcpy(&f, rows_[static_cast<size_t>(c)].wire.error, 4).wait();
  return e | f;
}

}  // namespace xenithium::arch::qwen35
