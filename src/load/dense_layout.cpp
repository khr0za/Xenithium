// Changed by khr0za.
#include "xenithium/load/dense_layout.hpp"

#include <algorithm>
#include <stdexcept>
#include <string>

#include "xenithium/kernels/pack.hpp"
#include "xenithium/model/dtype.hpp"

namespace xenithium::load {

using model::DenseSpec;
using W4L = DenseSpec::W4Layout;

namespace {

std::string w4_sibling(const std::string &packed_name, W4L layout, const char *which) {
  const std::string suffix = layout == W4L::gptq ? ".qweight" : layout == W4L::mlx ? ".weight" : ".weight_packed";
  if (packed_name.size() <= suffix.size() || packed_name.compare(packed_name.size() - suffix.size(), suffix.size(), suffix) != 0)
    throw std::runtime_error("dense store: w4 tensor " + packed_name + " is not a *" + suffix);
  return packed_name.substr(0, packed_name.size() - suffix.size()) + which;
}
std::string w4_scale_name(const std::string &packed_name, W4L layout) {
  return w4_sibling(packed_name, layout, layout == W4L::gptq || layout == W4L::mlx ? ".scales" : ".weight_scale");
}
// gptq: qzeros; ct_zp: weight_zero_point; affine: the group biases
std::string w4_zeros_name(const std::string &packed_name, W4L layout = W4L::gptq) {
  return w4_sibling(packed_name, layout, layout == W4L::gptq ? ".qzeros" : layout == W4L::mlx ? ".biases" : ".weight_zero_point");
}
// The logical n of a packed tensor in its layout.
int64_t w4_n(const model::TensorInfo &t, W4L layout) { return layout == W4L::gptq ? t.dim(1) : t.dim(0); }
void w4_check(const model::Checkpoint &ck, const std::string &name, const model::TensorInfo &t, int64_t n, int64_t k, W4L layout) {
  if (layout == W4L::mlx) {  // affine, group 64: codes U8 [n][k/2], scales and biases BF16 [n][k/64]
    const int64_t G = kernels::kW4AffGroup;
    if (t.dtype != model::DType::u8 || t.shape.size() != 2) throw std::runtime_error("dense store: " + name + " must be U8 2-D");
    if (k % kernels::kW4Group || n % 16) throw std::runtime_error("dense store: " + name + " k is not a multiple of 128 or n of 16");
    for (const std::string &sib : {w4_scale_name(name, layout), w4_zeros_name(name, layout)}) {
      const model::TensorInfo *s = ck.find(sib);
      if (!s || s->dtype != model::DType::bf16 || s->shape != std::vector<int64_t>{n, k / G})
        throw std::runtime_error("dense store: " + sib + " missing or not BF16 [n, k/64]");
    }
    return;
  }
  if (t.dtype != model::DType::i32 || t.shape.size() != 2) throw std::runtime_error("dense store: " + name + " must be I32 2-D");
  if (k % kernels::kW4Group) throw std::runtime_error("dense store: " + name + " k is not a multiple of 128");
  if (layout == W4L::ct_zp) {  // compressed-tensors asymmetric, group 32: scales bf16 / f16 [n][k/32], zero points I32 [n/8][k/32]
    const int64_t G = kernels::kW4ZpGroup;
    const model::TensorInfo *s = ck.find(w4_scale_name(name, layout)), *z = ck.find(w4_zeros_name(name, layout));
    if (!s || (s->dtype != model::DType::bf16 && s->dtype != model::DType::f16) || s->shape != std::vector<int64_t>{n, k / G})
      throw std::runtime_error("dense store: " + w4_scale_name(name, layout) + " missing or not BF16 / F16 [n, k/32]");
    if (n % 16 || !z || z->dtype != model::DType::i32 || z->shape != std::vector<int64_t>{n / 8, k / G})
      throw std::runtime_error("dense store: " + w4_zeros_name(name, layout) + " missing or not I32 [n/8, k/32] (n a multiple of 16)");
    return;
  }
  const model::TensorInfo *s = ck.find(w4_scale_name(name, layout));
  const std::vector<int64_t> want = layout == W4L::gptq ? std::vector<int64_t>{k / kernels::kW4Group, n} : std::vector<int64_t>{n, k / kernels::kW4Group};
  if (!s || s->dtype != model::DType::f16 || s->shape != want)
    throw std::runtime_error("dense store: " + w4_scale_name(name, layout) + " missing or not F16 " + (layout == W4L::gptq ? "[k/128, n]" : "[n, k/128]"));
  if (layout == W4L::gptq) {
    const model::TensorInfo *z = ck.find(w4_zeros_name(name));
    if (!z || z->dtype != model::DType::i32 || z->shape != std::vector<int64_t>{k / kernels::kW4Group, n / 8})
      throw std::runtime_error("dense store: " + w4_zeros_name(name) + " missing or not I32 [k/128, n/8]");
  }
}

// The tensor a spec's name means (a Linear's `.weight` may be stored as its `.weight_packed`).
const model::TensorInfo &source_of(const model::Checkpoint &ck, const std::string &name) {
  const model::TensorInfo *t = model::linear_tensor(ck, name);
  return t ? *t : ck.at(name);  // (at: throws)
}

// "[0, 10752) [10752, 17408)": a span table as the ranges it gives the cards, for a refusal's text.
std::string spans_text(const util::CardSpans &spans) {
  std::string text;
  for (int c = 0; c < spans.cards; ++c)
    text += (c ? " [" : "[") + std::to_string(spans[c].start) + ", " + std::to_string(spans[c].end()) + ")";
  return text.empty() ? "(none)" : text;
}

// The piece a spec's spans are whole numbers of: a row split in the 16-row tiles a matrix is padded to, a column split
// of an int4 or NVFP4 matrix in 128-k groups and of an i8g32 one in its 32-k groups (the same rule as the equal split's
// refusal), any other in single units.
int span_piece(const DenseSpec &sp) {
  const bool int4 = sp.store == DenseSpec::Store::w4 || sp.store == DenseSpec::Store::w4r || sp.store == DenseSpec::Store::w4d;
  if (sp.split == DenseSpec::Split::cols)
    return int4 || sp.store == DenseSpec::Store::nvfp4 ? kernels::kW4Group : sp.store == DenseSpec::Store::i8g32 ? kernels::kI8G32 : 1;
  return sp.store == DenseSpec::Store::raw ? 1 : kernels::kW4Width;
}

// Refuses a span table the spec cannot be cut by: another card count, spans that do not tile the split dimension's
// `size` units in whole pieces, or a row split that also names sections, row ranges, head-wise appends or peer rows
// (each of those cuts the rows by its own rule).
void check_spec_spans(const DenseSpec &sp, int64_t size, int cards) {
  const bool rows = sp.split == DenseSpec::Split::rows;
  if (!rows && sp.split != DenseSpec::Split::cols) throw std::runtime_error("dense store: " + sp.name + ": spans need a rows or cols split");
  if (rows && (!sp.sections.empty() || !sp.row_ranges.empty() || sp.append_heads > 0 || sp.peer_block > 0))
    throw std::runtime_error("dense store: " + sp.name + ": a row split by spans takes no sections, row_ranges, append_heads or peer rows");
  if (sp.spans.cards != cards || !util::card_spans_tile(sp.spans, size, span_piece(sp)))
    throw std::runtime_error("dense store: " + sp.name + ": its spans " + spans_text(sp.spans) + " do not cut its " + std::to_string(size) +
                             (rows ? " rows" : " columns") + " into one part per card (" + std::to_string(cards) + ") of whole " +
                             std::to_string(span_piece(sp)) + "s; take the equal split or spans that tile it");
}

// The source rows card `c` of `C` holds of spec `sp` (its first tensor, then its appended ones) and its columns.
void place_rows(const model::Checkpoint &ck, const DenseSpec &sp, int64_t d0, int64_t cols_all, int c, int C, DenseSlice &it) {
  const model::TensorInfo &t = *it.t;
  const bool w4 = sp.store == DenseSpec::Store::w4, w4r = sp.store == DenseSpec::Store::w4r, w4d = sp.store == DenseSpec::Store::w4d;
  const W4L layout = sp.w4_layout;
  const bool by_spans = sp.spans.cards > 0;  // the card's span of the split dimension, else its contiguous 1/C
  switch (sp.split) {
    case DenseSpec::Split::rows:
      if (by_spans) {
        check_spec_spans(sp, d0, C);
        const util::CardRange own = util::card_range(sp.spans, c);
        it.src_rows = {{own.begin, own.end}};
      } else if (!sp.row_ranges.empty()) {  // a row subset as one matrix, then its contiguous 1/C
        if (!sp.sections.empty() || !sp.append.empty()) throw std::runtime_error("dense store: " + sp.name + ": row_ranges take no sections / append");
        it.src_rows = model::slice_row_ranges(d0, sp.row_ranges, c, C);
      } else {
        it.src_rows = slice_rows(d0, sp.sections, c, C);
      }
      if (sp.peer_block > 0) {  // the partner's (card ^ 1) rows: the first peer_keep of each peer_block
        if (C % 2 || sp.peer_keep <= 0 || sp.peer_keep > sp.peer_block)
          throw std::runtime_error("dense store: " + sp.name + ": the partner's rows need an even card count and 0 < peer_keep <= peer_block");
        for (const auto &r : slice_rows(d0, sp.sections, c ^ 1, C)) {
          if ((r.second - r.first) % sp.peer_block) throw std::runtime_error("dense store: " + sp.name + ": a card's rows are not whole peer blocks");
          for (int64_t b = r.first; b < r.second; b += sp.peer_block) it.src_rows.push_back({b, b + sp.peer_keep});
        }
      }
      it.cols = cols_all;
      break;
    case DenseSpec::Split::cols:
      it.src_rows = {{0, d0}};
      if (by_spans) {
        check_spec_spans(sp, cols_all, C);
        const util::CardRange own = util::card_range(sp.spans, c);
        it.cols = own.size();
        it.col0 = own.begin;
        break;
      }
      if (cols_all % C || ((w4 || w4r || w4d) && cols_all % (C * kernels::kW4Group)))
        throw std::runtime_error("dense store: " + sp.name + " columns do not split over the cards" + (w4 || w4r || w4d ? " by whole 128-k groups" : ""));
      if (sp.store == DenseSpec::Store::i8g32 && cols_all / C % kernels::kI8G32)
        throw std::runtime_error("dense store: " + sp.name + " columns do not split over the cards by whole 32-k groups");
      if (model::is_nvfp4(it.form) && cols_all / C % model::kNvfp4Group)
        throw std::runtime_error("dense store: " + sp.name + " columns do not split over the cards by whole NVFP4 groups");
      it.cols = cols_all / C;
      it.col0 = it.cols * c;
      break;
    default:
      if (by_spans) check_spec_spans(sp, d0, C);  // refused: nothing is split
      it.src_rows = {{0, d0}};
      it.cols = cols_all;
  }
  it.src_t.assign(it.src_rows.size(), &t);
  if (it.form != model::LinearForm::dense) it.src_s.assign(it.src_rows.size(), &model::linear_scale(ck, sp.name));
  if (model::is_nvfp4(it.form)) it.src_z.assign(it.src_rows.size(), &model::linear_scale2(ck, sp.name));
  if (w4 || w4d) it.src_s.assign(it.src_rows.size(), &ck.at(w4_scale_name(sp.name, layout)));
  if ((w4 || w4d) && layout == W4L::gptq) it.src_z.assign(it.src_rows.size(), &ck.at(w4_zeros_name(sp.name)));
  if (layout == W4L::ct_zp) {
    if (!w4 || sp.w4_group != kernels::kW4ZpGroup) throw std::runtime_error("dense store: " + sp.name + ": ct_zp needs Store::w4 with group 32");
    it.src_z.assign(it.src_rows.size(), &ck.at(w4_zeros_name(sp.name, layout)));
    it.G = kernels::kW4ZpGroup;
  }
  if (layout == W4L::mlx) {
    if (!w4 || sp.w4_group != kernels::kW4AffGroup) throw std::runtime_error("dense store: " + sp.name + ": mlx needs Store::w4 with group 64");
    it.src_z.assign(it.src_rows.size(), &ck.at(w4_zeros_name(sp.name, layout)));
    it.G = kernels::kW4AffGroup;
  }
  if (sp.append.empty()) return;
  if ((sp.split != DenseSpec::Split::replicate && sp.split != DenseSpec::Split::rows) || sp.store == DenseSpec::Store::raw)
    throw std::runtime_error("dense store: " + sp.name + ": appended rows need a replicated or row-split matrix");
  for (size_t i = 0; i < sp.append.size(); ++i) {
    const std::string &an = sp.append[i];
    const model::TensorInfo &a = source_of(ck, an);
    const int64_t a_n = w4 || w4d ? w4_n(a, layout) : a.dim(0);
    const model::LinearForm a_form = w4 || w4d ? model::LinearForm::dense : model::linear_form(ck, an);
    if (a.dtype != t.dtype || a_form != it.form || ((w4 || w4d) ? w4_k(a, layout) : model::linear_k(a, a_form)) != cols_all)
      throw std::runtime_error("dense store: " + an + " does not match " + sp.name + "'s columns and stored form (one device matrix holds both)");
    if (it.form != model::LinearForm::dense) it.src_s.push_back(&model::linear_scale(ck, an));
    if (model::is_nvfp4(it.form)) it.src_z.push_back(&model::linear_scale2(ck, an));
    if (w4 || w4d) {
      w4_check(ck, an, a, a_n, cols_all, layout);
      it.src_s.push_back(&ck.at(w4_scale_name(an, layout)));
      if (layout == W4L::gptq) it.src_z.push_back(&ck.at(w4_zeros_name(an)));
      if (layout == W4L::ct_zp || layout == W4L::mlx) it.src_z.push_back(&ck.at(w4_zeros_name(an, layout)));
    }
    if (sp.split == DenseSpec::Split::rows && sp.append_heads > 0 && sp.append_heads < C && static_cast<int>(i) >= sp.append_heads_from) {
      // fewer heads than cards: this card's head whole
      if (C % sp.append_heads || a_n % sp.append_heads) throw std::runtime_error("dense store: " + an + ": heads do not divide over the cards");
      const int64_t hr = a_n / sp.append_heads, h = static_cast<int64_t>(c) * sp.append_heads / C;
      it.src_rows.push_back({h * hr, (h + 1) * hr});
    } else if (sp.split == DenseSpec::Split::rows && by_spans) {
      // the same rows as the first tensor's: row j of each tensor is one output column of the pair they form
      if (a_n != d0)
        throw std::runtime_error("dense store: " + an + " has " + std::to_string(a_n) + " rows, " + sp.name + " " + std::to_string(d0) +
                                 ": a row split by spans cuts every appended tensor at the same rows");
      const util::CardRange own = util::card_range(sp.spans, c);
      it.src_rows.push_back({own.begin, own.end});
    } else if (sp.split == DenseSpec::Split::rows) {
      for (const auto &r : slice_rows(a_n, {}, c, C)) it.src_rows.push_back(r);  // its own 1/C
    } else {
      it.src_rows.push_back({0, a_n});
    }
    it.src_t.push_back(&a);
  }
}

// The slice's rows padded for its format and the bytes it takes on the card (data, scales, zero points / biases).
void size_slice(const DenseSpec &sp, DenseSlice &it) {
  const DenseSpec::Store est = sp.store;
  const bool w4 = est == DenseSpec::Store::w4, w4r = est == DenseSpec::Store::w4r, w4d = est == DenseSpec::Store::w4d;
  for (const auto &r : it.src_rows) it.rows += r.second - r.first;
  const bool mat = est != DenseSpec::Store::raw;
  if (mat && it.cols % 16) throw std::runtime_error("dense store: " + sp.name + " k is not a multiple of 16");
  it.rows_pad = mat ? (it.rows + 15) / 16 * 16 : it.rows;
  if (w4 || w4r) {
    if (it.cols % kernels::kW4Group) throw std::runtime_error("dense store: " + sp.name + " k is not a multiple of 128");
    it.scale_off = dense_align_up(static_cast<size_t>(it.rows_pad * it.cols / 2));
    it.bytes = it.scale_off + dense_align_up(static_cast<size_t>(it.rows_pad * (it.cols / it.G)) * 2);
    it.payload = static_cast<size_t>(it.rows * it.cols / 2) + static_cast<size_t>(it.rows * (it.cols / it.G)) * 2;
    if (sp.w4_layout == W4L::ct_zp) {  // + the zero points, two 4-bit values per byte
      it.zero_off = it.bytes;
      it.bytes += dense_align_up(static_cast<size_t>(it.rows_pad * (it.cols / it.G) / 2));
      it.payload += static_cast<size_t>(it.rows * (it.cols / it.G) / 2);
    }
    if (sp.w4_layout == W4L::mlx) {  // + the bf16 biases
      it.zero_off = it.bytes;
      it.bytes += dense_align_up(static_cast<size_t>(it.rows_pad * (it.cols / it.G)) * 2);
      it.payload += static_cast<size_t>(it.rows * (it.cols / it.G)) * 2;
    }
  } else if (est == DenseSpec::Store::i8 || (w4d && sp.dense_bytes == 1)) {
    it.bytes = dense_align_up(static_cast<size_t>(it.rows_pad * it.cols)) + dense_align_up(static_cast<size_t>(it.rows_pad) * 4);
    it.scale_off = dense_align_up(static_cast<size_t>(it.rows_pad * it.cols));
    it.payload = static_cast<size_t>(it.rows * it.cols) + static_cast<size_t>(it.rows) * 4;
  } else if (est == DenseSpec::Store::i8g32) {
    if (it.cols % kernels::kI8G32) throw std::runtime_error("dense store: " + sp.name + " k is not a multiple of 32");
    const int64_t groups = it.cols / kernels::kI8G32;
    it.scale_off = dense_align_up(static_cast<size_t>(it.rows_pad * it.cols));
    it.bytes = it.scale_off + dense_align_up(static_cast<size_t>(it.rows_pad * groups) * 2);
    it.payload = static_cast<size_t>(it.rows * it.cols) + static_cast<size_t>(it.rows * groups) * 2;
  } else if (est == DenseSpec::Store::nvfp4) {
    if (it.cols % kernels::kW4Group) throw std::runtime_error("dense store: " + sp.name + " k is not a multiple of 128");
    const int n = static_cast<int>(it.rows_pad), k = static_cast<int>(it.cols);
    it.scale_off = dense_align_up(kernels::fp4_code_bytes(n, k));
    it.zero_off = it.scale_off + dense_align_up(kernels::fp4_scale_bytes(n, k));
    it.bytes = it.zero_off + dense_align_up(static_cast<size_t>(it.rows_pad) * 4);
    it.payload = static_cast<size_t>(it.rows * it.cols / 2 + it.rows * (it.cols / kernels::kFp4Group) + it.rows * 4);
  } else if (est == DenseSpec::Store::bf16 || w4d) {
    it.bytes = dense_align_up(static_cast<size_t>(it.rows_pad * it.cols) * 2);
    it.payload = static_cast<size_t>(it.rows * it.cols) * 2;
  } else {
    it.bytes = dense_align_up(static_cast<size_t>(it.rows * it.cols) * it.esize);
    it.payload = static_cast<size_t>(it.rows * it.cols) * it.esize;
  }
  if (w4d && it.cols % kernels::kW4Group) throw std::runtime_error("dense store: " + sp.name + " k is not a multiple of 128");
}

}  // namespace

int64_t w4_k(const model::TensorInfo &t, W4L layout) { return layout == W4L::mlx ? t.dim(1) * 2 : (layout == W4L::gptq ? t.dim(0) : t.dim(1)) * 8; }

std::vector<std::pair<int64_t, int64_t>> slice_rows(int64_t d0, const std::vector<int64_t> &sections, int card, int cards) {
  std::vector<int64_t> secs = sections.empty() ? std::vector<int64_t>{d0} : sections;
  int64_t sum = 0, off = 0;
  for (int64_t s : secs) sum += s;
  if (sum != d0) throw std::runtime_error("slice_rows: sections do not add up to the leading dimension");
  std::vector<std::pair<int64_t, int64_t>> out;
  for (int64_t s : secs) {
    if (s % cards) throw std::runtime_error("slice_rows: a section does not split over the cards");
    out.push_back({off + s / cards * card, off + s / cards * (card + 1)});
    off += s;
  }
  return out;
}

std::vector<DenseSlice> dense_slices(const model::Checkpoint &ck, const std::vector<DenseSpec> &plan, int cards) {
  std::vector<DenseSlice> out;
  for (size_t si = 0; si < plan.size(); ++si) {
    const DenseSpec &sp = plan[si];
    const model::TensorInfo &t = source_of(ck, sp.name);
    const bool w4 = sp.store == DenseSpec::Store::w4;  // packed int4 source
    const bool w4d = sp.store == DenseSpec::Store::w4d;  // GPTQ int4 source, dequantised to dense at load
    const W4L layout = sp.w4_layout;
    const int64_t d0 = w4 || w4d ? w4_n(t, layout) : t.dim(0);
    const model::LinearForm form = w4 || w4d ? model::LinearForm::dense : model::linear_form(ck, sp.name);
    const int64_t cols_all = w4 || w4d ? w4_k(t, layout) : model::linear_k(t, form);
    if (w4 || w4d) w4_check(ck, sp.name, t, d0, cols_all, layout);
    // A matrix source is bf16, or f16, FP8 or NVFP4 (converted to bf16 at load); raw tensors of other types keep their bytes.
    if (!w4 && !w4d && sp.store != DenseSpec::Store::raw && form == model::LinearForm::dense && t.dtype != model::DType::bf16 && t.dtype != model::DType::f16)
      throw std::runtime_error("dense store: " + sp.name + " must be bf16 (or f16, FP8, NVFP4) to be stored as a matrix");
    if (sp.store == DenseSpec::Store::nvfp4 && !model::is_nvfp4(form))
      throw std::runtime_error("dense store: " + sp.name + " is not an NVFP4 Linear (model/linear_form.hpp)");
    if (form != model::LinearForm::dense)
      if (const std::string bad = model::linear_problem(ck, sp.name, d0, cols_all); !bad.empty()) throw std::runtime_error("dense store: " + bad);
    const int ncards = sp.split == DenseSpec::Split::host ? 1 : cards;
    for (int c = 0; c < ncards; ++c) {
      DenseSlice it;
      it.spec = si;
      it.card = c;
      it.t = &t;
      it.form = form;
      it.esize = form == model::LinearForm::dense ? model::dtype_size(t.dtype) : 2;  // (a raw slice of the others: bf16 values)
      place_rows(ck, sp, d0, cols_all, c, cards, it);
      size_slice(sp, it);
      out.push_back(std::move(it));
    }
  }
  return out;
}

std::vector<SlicePart> slice_parts(const DenseSpec &sp, const DenseSlice &slice) {
  if (sp.split == DenseSpec::Split::cols) return {{.tensor = sp.name, .begin = slice.col0, .end = slice.col0 + slice.cols}};
  if (sp.split != DenseSpec::Split::rows || slice.src_rows.size() != 1 + sp.append.size())
    throw std::runtime_error("dense store: " + sp.name + " is not cut in one range per tensor (a rows split without sections, or a cols split)");
  std::vector<SlicePart> parts;
  for (size_t i = 0; i < slice.src_rows.size(); ++i)
    parts.push_back({.tensor = i ? sp.append[i - 1] : sp.name, .begin = slice.src_rows[i].first, .end = slice.src_rows[i].second});
  return parts;
}

void check_slices_follow(const std::vector<DenseSpec> &plan, const std::vector<DenseSlice> &slices, std::span<const size_t> specs,
                         const util::CardSpans &spans, int64_t size, int piece) {
  if (!util::card_spans_tile(spans, size, piece))
    throw std::runtime_error("dense store: the cards' spans " + spans_text(spans) + " do not tile [0, " + std::to_string(size) + ") in whole " +
                             std::to_string(piece) + "s");
  for (const DenseSlice &slice : slices) {
    if (std::find(specs.begin(), specs.end(), slice.spec) == specs.end()) continue;
    const util::CardRange want = util::card_range(spans, slice.card);
    for (const SlicePart &part : slice_parts(plan[slice.spec], slice))
      if (part.begin != want.begin || part.end != want.end)
        throw std::runtime_error("dense store: " + part.tensor + " on card " + std::to_string(slice.card) + " is cut at [" + std::to_string(part.begin) + ", " +
                                 std::to_string(part.end) + "), the card's span is [" + std::to_string(want.begin) + ", " + std::to_string(want.end) +
                                 "): the matrices of one split must name the same units on a card (one span table for all of them)");
  }
}

std::vector<size_t> dense_card_bytes(const model::Checkpoint &ck, const std::vector<DenseSpec> &plan, int cards) {
  std::vector<size_t> bytes(static_cast<size_t>(cards), 0);
  for (const DenseSlice &s : dense_slices(ck, plan, cards))
    if (plan[s.spec].split != DenseSpec::Split::host) bytes[static_cast<size_t>(s.card)] += s.bytes;
  return bytes;
}

}  // namespace xenithium::load
