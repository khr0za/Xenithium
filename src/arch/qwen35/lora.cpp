// Xenithium · a LoRA adapter on the cards of the qwen35 runtime (arch/qwen35/lora.hpp).
#include "xenithium/arch/qwen35/lora.hpp"

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <string>

#include "xenithium/kernels/pack.hpp"
#include "xenithium/model/adapter.hpp"
#include "xenithium/rt/fabric.hpp"

namespace xenithium::arch::qwen35 {

namespace {

// Pad a [rows][cols] bf16 matrix to [rows_pad][cols_pad] (zero the extra rows / cols), row-major.
std::vector<uint16_t> pad2(const std::vector<uint16_t> &src, int rows, int cols, int rows_pad, int cols_pad) {
  std::vector<uint16_t> out(static_cast<size_t>(rows_pad) * cols_pad, 0);
  for (int r = 0; r < rows; ++r) std::copy_n(src.begin() + static_cast<ptrdiff_t>(r) * cols, cols, out.begin() + static_cast<ptrdiff_t>(r) * cols_pad);
  return out;
}
// Rows [r0, r0 + nrows) of a [.][cols] row-major matrix.
std::vector<uint16_t> rows_slice(const std::vector<uint16_t> &src, int cols, int r0, int nrows) {
  return {src.begin() + static_cast<ptrdiff_t>(r0) * cols, src.begin() + static_cast<ptrdiff_t>(r0 + nrows) * cols};
}
// Cols [c0, c0 + ncols) of a [rows][cols] row-major matrix -> [rows][ncols].
std::vector<uint16_t> cols_slice(const std::vector<uint16_t> &src, int rows, int cols, int c0, int ncols) {
  std::vector<uint16_t> out(static_cast<size_t>(rows) * ncols);
  for (int r = 0; r < rows; ++r) std::copy_n(src.begin() + static_cast<ptrdiff_t>(r) * cols + c0, ncols, out.begin() + static_cast<ptrdiff_t>(r) * ncols);
  return out;
}

// The slot's module in a layer's attention / GDN / MLP deltas.
kernels::LoraModule &module_of(kernels::GqaLora &attn, kernels::GdnLora &gdn, MlpLora &mlp, LoraSlot slot) {
  switch (slot) {
    case LoraSlot::q: return attn.q;
    case LoraSlot::k: return attn.k;
    case LoraSlot::v: return attn.v;
    case LoraSlot::o: return attn.o;
    case LoraSlot::gate: return mlp.gate;
    case LoraSlot::up: return mlp.up;
    case LoraSlot::down: return mlp.down;
    case LoraSlot::gdn_q: return gdn.q;
    case LoraSlot::gdn_k: return gdn.k;
    case LoraSlot::gdn_v: return gdn.v;
    case LoraSlot::gdn_out: return gdn.out;
    case LoraSlot::gdn_a:
    case LoraSlot::gdn_b: break;  // merged (merge_gdn_ab): no module
  }
  throw std::logic_error("qwen35 lora: unknown slot");
}

bool any(const kernels::GqaLora &a) { return a.qkv() || a.o.present(); }
bool any(const kernels::GdnLora &g) { return g.qkv() || g.out.present(); }
bool any(const MlpLora &m) { return m.gate_up() || m.down.present(); }

}  // namespace

LoraSet::LoraSet(Fabric &fab, const Config &cfg, const std::string &dir, const util::CardSpans &mlp_columns, int m_max)
    : fab_(fab), layers_(cfg.layers), m_max_(m_max) {
  if (m_max < 1) throw std::invalid_argument("qwen35 lora: m_max >= 1");
  if (mlp_columns.cards != static_cast<int>(fab.size())) throw std::invalid_argument("qwen35 lora: one span of MLP columns per card of the fabric");
  const model::Adapter adapter = model::Adapter::open(dir, cfg.prefix + "layers.");
  plan_ = lora_plan(cfg, adapter, mlp_columns);
  name_ = adapter.name(), base_model_ = adapter.base_model();
  const int C = plan_.cards, r = plan_.rank, r16 = plan_.rank16;

  // The per-card buffer layout: every placement's packed A then B (the same offsets on every card).
  struct Span {
    size_t a = 0, b = 0;
  };
  std::vector<Span> spans(plan_.at.size());
  size_t total = 0;
  for (size_t i = 0; i < plan_.at.size(); ++i) {
    const LoraPlacement &p = plan_.at[i];
    if (p.merged) continue;  // (its copy is allocated on its own)
    spans[i].a = total, total += static_cast<size_t>(r16) * p.k * 2;
    spans[i].b = total, total += static_cast<size_t>(p.n) * r16 * 2;
  }

  attn_.assign(static_cast<size_t>(C) * layers_, kernels::GqaLora{});
  gdn_.assign(static_cast<size_t>(C) * layers_, kernels::GdnLora{});
  mlp_.assign(static_cast<size_t>(C) * layers_, MlpLora{});
  scratch_.assign(static_cast<size_t>(C), kernels::LoraScratch{});
  try {
    std::vector<uint8_t *> base(static_cast<size_t>(C));
    for (int c = 0; c < C && total; ++c) owned_.push_back(base[static_cast<size_t>(c)] = static_cast<uint8_t *>(fab_.alloc(static_cast<size_t>(c), total)));
    // one staging buffer per card (the pack writes every byte); each tensor is read once and cut for every card
    std::vector<std::vector<uint8_t>> host(static_cast<size_t>(C), std::vector<uint8_t>(total));
    for (size_t i = 0; i < plan_.at.size(); ++i) {
      const LoraPlacement &p = plan_.at[i];
      if (p.merged) {  // A and B kept for merge_gdn_ab; the cards' copies booked now
        Merge mg;
        mg.layer = p.layer, mg.slot = p.slot, mg.n = p.n, mg.k = p.k;
        mg.a = adapter.read_bf16(*p.a), mg.b = adapter.read_bf16(*p.b);
        mg.done.assign(static_cast<size_t>(C), false);
        for (int c = 0; c < C; ++c) {
          mg.copy.push_back(static_cast<uint16_t *>(fab_.alloc(static_cast<size_t>(c), static_cast<size_t>(p.n) * p.k * 2)));
          owned_.push_back(mg.copy.back());
        }
        merges_.push_back(std::move(mg));
        continue;
      }
      const std::vector<uint16_t> a = pad2(adapter.read_bf16(*p.a), r, p.in, r16, p.in);  // [r16][in]
      // [out][r16]: the slot's rows of B (an in_proj_qkv section: from b_row0)
      const std::vector<uint16_t> b = pad2(rows_slice(adapter.read_bf16(*p.b), r, p.b_row0, p.out), p.out, r, p.out, r16);
      for (int c = 0; c < C; ++c) {
        // by rows: A whole, B the card's output rows; by columns: A the card's input columns, B whole
        const int start = plan_.slice_start(p, c);
        const std::vector<uint16_t> a_card = p.by_rows ? a : cols_slice(a, r16, p.in, start, p.k);
        const std::vector<uint16_t> b_card = p.by_rows ? rows_slice(b, r16, start, p.n) : b;
        uint8_t *h = host[static_cast<size_t>(c)].data();
        kernels::pack_dense_bf16(a_card.data(), r16, p.k, reinterpret_cast<uint16_t *>(h + spans[i].a));
        kernels::pack_dense_bf16(b_card.data(), p.n, r16, reinterpret_cast<uint16_t *>(h + spans[i].b));
        kernels::LoraModule &lm = module_of(attn_[at(c, p.layer)], gdn_[at(c, p.layer)], mlp_[at(c, p.layer)], p.slot);
        lm.a = reinterpret_cast<const uint16_t *>(base[static_cast<size_t>(c)] + spans[i].a);
        lm.b = reinterpret_cast<const uint16_t *>(base[static_cast<size_t>(c)] + spans[i].b);
        lm.r16 = r16, lm.k = p.k, lm.n = p.n, lm.out_off = p.out_off, lm.scale = plan_.scale;
      }
    }
    for (int c = 0; c < C && total; ++c) fab_.copy(static_cast<size_t>(c)).copy(base[static_cast<size_t>(c)], host[static_cast<size_t>(c)].data(), total, true);  // blocking

    const size_t rows = static_cast<size_t>(LoraPlan::scratch_rows(m_max));
    for (int c = 0; c < C; ++c) {
      kernels::LoraScratch &sc = scratch_[static_cast<size_t>(c)];
      sc.r16 = r16, sc.n_max = plan_.n_max(), sc.rows = static_cast<int>(rows);
      owned_.push_back(sc.mid_f32 = static_cast<float *>(fab_.alloc(static_cast<size_t>(c), rows * r16 * 4)));
      owned_.push_back(sc.mid_b16 = static_cast<kernels::bf16 *>(fab_.alloc(static_cast<size_t>(c), rows * r16 * 2)));
      // (an adapter whose targets are all merged applies no delta: one column keeps the allocation non-empty)
      owned_.push_back(sc.delta = static_cast<float *>(fab_.alloc(static_cast<size_t>(c), rows * static_cast<size_t>(std::max(sc.n_max, 1)) * 4)));
      for (int l = 0; l < layers_; ++l) attn_[at(c, l)].scratch = gdn_[at(c, l)].scratch = mlp_[at(c, l)].scratch = &sc;
    }
  } catch (...) {
    for (void *p : owned_) fab_.release(p);
    throw;
  }
  for (LoraPlacement &p : plan_.at) p.a = p.b = nullptr;  // the adapter (and its tensor list) ends with this scope
}

LoraSet::~LoraSet() {
  for (void *p : owned_) fab_.release(p);
}

const kernels::GqaLora *LoraSet::attn(int card, int layer) const { return any(attn_[at(card, layer)]) ? &attn_[at(card, layer)] : nullptr; }
const kernels::GdnLora *LoraSet::gdn(int card, int layer) const { return any(gdn_[at(card, layer)]) ? &gdn_[at(card, layer)] : nullptr; }
const MlpLora *LoraSet::mlp(int card, int layer) const { return any(mlp_[at(card, layer)]) ? &mlp_[at(card, layer)] : nullptr; }
// (every card carries the same modules: card 0 answers for all)
bool LoraSet::reads_attn_input(int layer) const { return attn_[at(0, layer)].qkv(); }
bool LoraSet::reads_mlp_input(int layer) const { return mlp_[at(0, layer)].gate_up(); }

void LoraSet::merge_gdn_ab(int card, int layer, kernels::GdnWeights &w) {
  const int r = plan_.rank;
  for (Merge &mg : merges_) {
    if (mg.layer != layer) continue;
    const size_t c = static_cast<size_t>(card);
    if (mg.done[c]) throw std::logic_error("qwen35 lora: layer " + std::to_string(layer) + "'s in_proj_a / in_proj_b are merged once");
    const kernels::gdn_bf16 *&mat = mg.slot == LoraSlot::gdn_a ? w.a : w.b;
    if (!mat) throw std::invalid_argument("qwen35 lora: merge_gdn_ab on a layer without its base in_proj_a / in_proj_b");
    std::vector<uint16_t> rows(static_cast<size_t>(mg.n) * mg.k);
    fab_.copy(c).copy(rows.data(), mat, rows.size() * 2, true);  // blocking
    // W' = bf16(W + scale B A) on the card's rows [card n, card n + n) of B
    std::vector<float> delta(static_cast<size_t>(mg.k));
    for (int i = 0; i < mg.n; ++i) {
      std::fill(delta.begin(), delta.end(), 0.f);
      const uint16_t *brow = mg.b.data() + (static_cast<size_t>(card) * mg.n + i) * r;
      for (int j = 0; j < r; ++j) {
        const float bv = kernels::bf16_value(brow[j]);
        const uint16_t *arow = mg.a.data() + static_cast<size_t>(j) * mg.k;
        for (int x = 0; x < mg.k; ++x) delta[static_cast<size_t>(x)] += bv * kernels::bf16_value(arow[x]);
      }
      uint16_t *wrow = rows.data() + static_cast<size_t>(i) * mg.k;
      for (int x = 0; x < mg.k; ++x)  // (a zero delta keeps the weight's bits, a -0 included)
        if (delta[static_cast<size_t>(x)] != 0.f) wrow[x] = kernels::bf16_bits(kernels::bf16_value(wrow[x]) + plan_.scale * delta[static_cast<size_t>(x)]);
    }
    fab_.copy(c).copy(mg.copy[c], rows.data(), rows.size() * 2, true);
    mat = reinterpret_cast<const kernels::gdn_bf16 *>(mg.copy[c]);
    mg.done[c] = true;
    if (std::all_of(mg.done.begin(), mg.done.end(), [](bool d) { return d; })) {  // every card has its copy: the host A / B go
      std::vector<uint16_t>().swap(mg.a);
      std::vector<uint16_t>().swap(mg.b);
    }
  }
}

}  // namespace xenithium::arch::qwen35
