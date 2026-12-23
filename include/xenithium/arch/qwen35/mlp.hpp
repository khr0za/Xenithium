// Changed by khr0za.
// Xenithium · qwen35 dense SwiGLU MLP on the cards.
//
// TP by intermediate column over the two cards: each card holds the columns of its span of the load's table
// (arch/qwen35/mlp_columns.hpp; ipc = that span's length, I/2 at the equal split): gate | up rows [2 ipc][H] as one W4
// matrix (DenseStore: gate_proj's slice, then up_proj's) and down's k columns [H][ipc]. Per step and
// layer, on each card: gu = x . Wgu^T (w4a16_gemm_rows) -> h = swiglu(gu) -> part = h . Wd^T ->
// out = bf16(part_0 + part_1) through the mailbox (pair_reduce). Both cards end with the same bf16
// out; the caller adds it to the residual (rms_norm's bf16 add). Four launches per layer, or three with swiglu in
// the gate|up epilogue (set_fused, bit for bit). One card (TP1): the whole matrices, out = bf16(part) without a wire.
#pragma once

#include <cstdint>
#include <optional>
#include <vector>

#include "xenithium/arch/qwen35/arch.hpp"
#include "xenithium/arch/qwen35/mlp_columns.hpp"
#include "xenithium/arch/qwen35/runtime_vram.hpp"
#include "xenithium/kernels/gemm/dense.hpp"
#include "xenithium/kernels/gemm/mlp.hpp"
#include "xenithium/kernels/gemm/lora.hpp"
#include "xenithium/kernels/rows.hpp"
#include "xenithium/kernels/comm/wire.hpp"
#include "xenithium/load/dense_store.hpp"
#include "xenithium/rt/fabric.hpp"

namespace xenithium::arch::qwen35 {

// A layer's low-rank (LoRA) deltas on this card's MLP projections (kernels/gemm/lora.hpp; an absent module keeps
// nulls). gate / up read the layer's input and land in the fp32 gate | up before swiglu (up at column ipc); down reads h
// and lands in the fp32 partial before the two-card sum. scratch: the card's, shared with the attention deltas.
struct MlpLora {
  kernels::LoraModule gate, up, down;
  kernels::LoraScratch *scratch = nullptr;
  bool gate_up() const { return gate.present() || up.present(); }
};

struct MlpWeights {
  load::W4Weights gate_up;  // [2 ipc][H]
  load::W4Weights down;     // [H][ipc]
  // Arch muse_glimmer (Config::w_dense): the same two matrices as BF16 or int8 group-32 weights in place of the W4 ones,
  // on dense_gemm (steps) and pf_dense (many rows). swiglu is a launch of its own, except in the steps of up to 16 rows on int8
  // group-32 weights: there it runs in the gate | up epilogue (w8g32_gemm_swiglu, the same bits; not when unfused). No deltas.
  kernels::DenseWeights gate_up_d, down_d;
  bool dense() const { return gate_up_d.valid(); }
  // The layer's adapter deltas (null: none, the layer runs exactly as without the field). gate / up deltas take the
  // gate | up -> swiglu path: the fused epilogue has no fp32 gate | up to add to.
  const MlpLora *lora = nullptr;
};

// One card's decode MLP buffers (Mlp::Card; bytes before the card_alloc_bytes floor).
struct MlpBytes {
  size_t gate_up = 0, h = 0, part = 0, out = 0, silu = 0;
  std::optional<size_t> wire_inbox, wire_error;  // the two-card sum (TP2); the inbox is a mailbox
  [[nodiscard]] size_t total() const;
};

// One card's many-row MLP buffers (Mlp::Rows) as reserve_rows / reserve_rows_gu allocate them.
struct MlpRowsBytes {
  std::optional<size_t> gate_up;  // the fp32 gate | up: reserve_rows_gu (else on the first unfused call, not counted)
  std::optional<size_t> h;        // none when the caller lends h
  size_t part = 0;
  std::optional<size_t> wire_inbox, wire_error;  // the MLP's own rows wire (TP2 without the caller's); a mailbox
  [[nodiscard]] size_t total() const;
};
// What reserve_rows takes from its caller, and whether reserve_rows_gu follows it at the load.
struct MlpRowsSetup {
  bool lent_h = false;     // the caller's h (Mlp::reserve_rows' h)
  bool lent_wire = false;  // the caller's rows wire (Mlp::reserve_rows' wire)
  bool gate_up = false;    // reserve_rows_gu
};

class Mlp {
 public:
  static constexpr int kRows = kernels::kStepRows32;
  using bf16 = sycl::ext::oneapi::bfloat16;

  struct Card {
    float *gu = nullptr;    // [kRows][2 ipc]
    bf16 *h = nullptr;      // [kRows][ipc]
    float *part = nullptr;  // [kRows][H]
    bf16 *out = nullptr;    // [kRows][H]
    float *silu = nullptr;  // kernels:swiglu_table (s(g) by g's bf16 bits) for the fused decode gate|up
    kernels::PairWire wire;
  };
  struct Events {
    sycl::event gu, silu, down, reduce;
  };
  // Many rows (prefill): chunk-sized scratch and mailbox per card.
  struct Rows {
    float *gu = nullptr;    // [rows_max][2 ipc] (allocated by the first unfused run_rows)
    bf16 *h = nullptr;      // [rows_max][ipc]
    float *part = nullptr;  // [rows_max][H]
    kernels::PairRowsWire wire;
  };

  // columns: each card's span of the intermediate columns (one per card of the fabric, tiling them in whole groups;
  // the table the store's plan was loaded with). rows: the rows its step buffers hold (<= kRows; the model's step /
  // call rows)
  Mlp(Fabric &fab, const Config &cfg, const util::CardSpans &columns, int rows = kRows);
  // The buffers the constructor allocates on card `card` of the table's cards, and reserve_rows(rows_max)
  // (+ reserve_rows_gu) with that setup (the memory plan counts them before a load).
  [[nodiscard]] static MlpBytes bytes_of(const Config &cfg, const util::CardSpans &columns, int card, int rows);
  [[nodiscard]] static MlpRowsBytes rows_bytes_of(const Config &cfg, const util::CardSpans &columns, int card, int rows_max, const MlpRowsSetup &setup);
  Mlp(const Mlp &) = delete;
  Mlp &operator=(const Mlp &) = delete;
  ~Mlp();

  // The layer's slices on card c from the store (layers.L.mlp.{gate_proj,down_proj}, the checkpoint's packed name).
  MlpWeights weights(const load::DenseStore &dense, int card, int layer) const;
  // One layer on every card: x[c] bf16 [rows][H] (rows finite), w[c] the card's slices; out in card(c).out.
  // Submits on both cards and returns; the mailbox parity alternates per call.
  // gu_ksplit 0: every card runs gate | up at the k split its device picks for gate_up_ksplit_n() (the equal split's
  // width), so the split does not move with a card's own width.
  void run(int rows, const std::vector<const bf16 *> &x, const std::vector<MlpWeights> &w, int gu_ksplit = 0, int dn_ksplit = 0);
  // Prefill: allocate the many-row scratch for up to rows_max rows (once). h (optional, one per card): the caller's
  // [rows_max][ipc] bf16 for h (the model's shared stage scratch; not released here). wire (optional, one per card): the
  // caller's rows wire for the reduce (the model's mixer wire, its parity passed to run_rows), no own mailbox.
  void reserve_rows(int rows_max, const std::vector<bf16 *> &h = {}, const std::vector<const kernels::PairRowsWire *> &wire = {});
  // The many-row fp32 gate | up scratch now (after reserve_rows) instead of on the first unfused run_rows: for a load
  // that always takes the unfused path (an adapter's gate / up deltas), so the bytes are booked before the KV pool is
  // fitted to the VRAM left.
  void reserve_rows_gu();
  // m rows (<= rows_max) on every card: gu = w4a16_gemm_pf -> swiglu -> down w4a16_gemm_pf -> pair_reduce_rows into
  // out[c] bf16 [m][H]. The same rounding points as run(); the GEMMs sum k in another order (fp32 only).
  // reduce false: leave the fp32 partial in rows_part(c) for the caller's split sum; out unused.
  // fused = gate|up with swiglu in its epilogue (w4a16_gemm_pf_swiglu: same bits, no fp32 gu); send (reduce
  // false only): null, or per card the split's send - down's peer rows first, their copy on the side queue beside the
  // own rows (the same path as gdn_rows'); the copies' events in sent(c).
  // gu_ready (fused only): h already holds the gate|up + swiglu of every row (gate_up_rows in row parts).
  // parity: the reduce's mailbox parity with reserve_rows' caller wire (the caller alternates it), else unused.
  void run_rows(int m, const std::vector<const bf16 *> &x, const std::vector<MlpWeights> &w, const std::vector<bf16 *> &out, bool reduce = true,
                bool fused = true, const kernels::PairSplitSend *const *send = nullptr, bool gu_ready = false, int parity = 0);
  // Card c's fused gate|up + swiglu of rows [lo, lo + rows) of x (bf16 [.][H], x pointing at row 0) into h.
  void gate_up_rows(int c, int lo, int rows, const bf16 *x, const MlpWeights &w);
  const sycl::event &sent(int c) const { return sent_[static_cast<size_t>(c)]; }
  const float *rows_part(int c) const { return rows_[static_cast<size_t>(c)].part; }
  const bf16 *rows_h(int c) const { return rows_[static_cast<size_t>(c)].h; }  // [rows_max][ipc(c)], after run_rows / gate_up_rows
  void wait();
  const Card &card(int c) const { return cards_[static_cast<size_t>(c)]; }
  const Events &events(int c) const { return ev_[static_cast<size_t>(c)]; }
  int hidden() const { return hidden_; }
  // The intermediate columns card c holds, and the load's table.
  int ipc(int c) const { return static_cast<int>(util::card_range(columns_, c).size()); }
  const util::CardSpans &columns() const { return columns_; }
  // The gate | up width (n) whose k split every card's decode launch takes: twice the equal split's columns per card.
  int gate_up_ksplit_n() const { return gate_up_ksplit_n_; }
  uint32_t wire_error(int c);
  void set_wire_bf16(bool on) {  // the decode sum's bf16 wire (kernels:PairWire:bf16)
    for (Card &k : cards_) k.wire.bf16 = on;
  }
  void set_wire_i8(bool on) {  // its int8 wire (kernels:PairWire:i8)
    for (Card &k : cards_) k.wire.i8 = on;
  }
  // run() as gate|up with swiglu in its epilogue (kernels::w4a16_gemm_rows_swiglu, the same bits; three launches per
  // layer). false = the gate|up -> swiglu -> down.
  void set_fused(bool on) { fused_ = on; }
  // the decode wire's parity (step graphs: recorded state)
  int parity() const { return parity_; }
  void set_parity(int p) { parity_ = p & 1; }

 private:
  void gate_up_unfused(int c, int lo, int rows, const bf16 *x, const MlpWeights &w);
  // The k split card c's decode step runs gate | up at when the caller names none, and with it a short prompt call's
  // (the decode GEMM's): its device's split of gate_up_ksplit_n(), not of the card's own width.
  [[nodiscard]] int gate_up_step_ksplit(int c);
  // Card c's many-row fp32 gate | up, [rows_max][2 ipc(c)].
  [[nodiscard]] float *alloc_rows_gate_up(int c);
  // Throws unless every card's slices have the shapes of its columns (it cannot see WHICH columns a slice holds:
  // check_mlp_slices does, at the load).
  void check_slices(const std::vector<MlpWeights> &w) const;

  Fabric &fab_;
  Config cfg_;
  util::CardSpans columns_;
  int hidden_ = 0, gate_up_ksplit_n_ = 0, parity_ = 0, rows_max_ = 0, rows_parity_ = 0, step_rows_ = kRows;
  bool fused_ = true;
  bool h_ext_ = false;     // rows_[c].h is the caller's (reserve_rows)
  bool wire_ext_ = false;  // the reduce uses the caller's wire (reserve_rows)
  std::vector<const kernels::PairRowsWire *> ext_wire_;
  std::vector<Card> cards_;
  std::vector<Rows> rows_;
  std::vector<Events> ev_;
  std::vector<sycl::event> sent_;
};

}  // namespace xenithium::arch::qwen35
