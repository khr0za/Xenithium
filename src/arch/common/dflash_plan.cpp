// Changed by khr0za.
// Xenithium · a DFlash 2 / DSpine drafter's tensor placement (see dflash_plan.hpp).
#include "xenithium/arch/common/dflash_plan.hpp"

#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <cstring>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>

#include "xenithium/kernels/pack.hpp"
#include "xenithium/kernels/rows.hpp"
#include "xenithium/model/nvfp4.hpp"

namespace xenithium::arch {

namespace {

std::vector<uint8_t> read_tensor(const model::Checkpoint &ck, const model::TensorInfo &t) {
  std::vector<uint8_t> out(t.bytes);
  const std::string &path = ck.shards()[t.shard].path;
  const int fd = ::open(path.c_str(), O_RDONLY);
  if (fd < 0) throw std::runtime_error("dflash: cannot open " + path);
  size_t got = 0;
  while (got < out.size()) {
    const ssize_t r = ::pread(fd, out.data() + got, out.size() - got, static_cast<off_t>(t.offset + got));
    if (r <= 0) break;
    got += static_cast<size_t>(r);
  }
  ::close(fd);
  if (got != out.size()) throw std::runtime_error("dflash: short read in " + path);
  return out;
}

}  // namespace

void dflash_rows_parallel(int n, int threads, const std::function<void(int, int)> &fn) {
  const int blocks = (n + 15) / 16, T = std::clamp(threads, 1, std::max(blocks, 1));
  std::vector<std::thread> th;
  for (int t = 0; t < T; ++t) {
    const int r0 = static_cast<int>(static_cast<int64_t>(blocks) * t / T) * 16, r1 = std::min(n, static_cast<int>(static_cast<int64_t>(blocks) * (t + 1) / T) * 16);
    if (r0 < r1) th.emplace_back(fn, r0, r1);
  }
  for (auto &x : th) x.join();
}

DFlashShape dflash_nvfp4_shape(const model::Checkpoint &ck, const DFlashNvfp4 &m, int cards) {
  using D = model::DType;
  DFlashShape out;
  for (const std::string &mod : m.modules) {
    const model::TensorInfo &w = ck.at(mod + ".weight"), &s = ck.at(mod + ".weight_scale"), &g = ck.at(mod + ".weight_scale_2");
    if (w.dtype != D::u8 || s.dtype != D::f8_e4m3 || g.dtype != D::f32 || w.shape.size() != 2 || s.shape.size() != 2 || g.bytes != 4 ||
        s.shape[0] != w.shape[0] || s.shape[1] * (model::kNvfp4Group / 2) != w.shape[1])
      throw std::runtime_error("dflash: " + mod + " is not NVFP4 (U8 codes [n][k/2], F8_E4M3 scales [n][k/16], one F32 scale)");
    const int n = static_cast<int>(w.shape[0]), kk = static_cast<int>(w.shape[1]) * 2;
    const bool rows = m.split == model::DenseSpec::Split::rows;
    if ((rows ? n : kk) % (16 * cards)) throw std::runtime_error("dflash: " + mod + " does not split over " + std::to_string(cards) + " cards in blocks of 16");
    const int nc = rows ? n / cards : n, kc = rows ? kk : kk / cards;
    if (out.n && out.k != kc) throw std::runtime_error("dflash: " + mod + " does not match " + m.modules.front() + "'s columns");
    out.n += nc;
    out.k = kc;
  }
  return out;
}

std::vector<std::vector<uint16_t>> dflash_nvfp4_read(const model::Checkpoint &ck, const DFlashNvfp4 &m, int cards, int threads) {
  const DFlashShape sh = dflash_nvfp4_shape(ck, m, cards);
  const size_t kc = static_cast<size_t>(sh.k);
  std::vector<std::vector<uint16_t>> out(static_cast<size_t>(cards), std::vector<uint16_t>(static_cast<size_t>(sh.n) * kc));
  int at = 0;  // the slice's rows filled by the modules before
  for (const std::string &mod : m.modules) {
    const model::TensorInfo &w = ck.at(mod + ".weight");
    const std::vector<uint8_t> codes = read_tensor(ck, w), scales = read_tensor(ck, ck.at(mod + ".weight_scale")), g = read_tensor(ck, ck.at(mod + ".weight_scale_2"));
    if (std::any_of(scales.begin(), scales.end(), [](uint8_t s) { return (s & 0x7f) == 0x7f; })) throw std::runtime_error("dflash: " + mod + ".weight_scale has a NaN");
    float global;
    std::memcpy(&global, g.data(), 4);
    const model::Nvfp4Table table = model::nvfp4_table(global);
    const bool rows = m.split == model::DenseSpec::Split::rows;
    const int n = static_cast<int>(w.shape[0]), nc = rows ? n / cards : n;
    const size_t code_row = static_cast<size_t>(w.shape[1]), scale_row = code_row / (model::kNvfp4Group / 2);
    for (int c = 0; c < cards; ++c) {
      const size_t r_at = rows ? static_cast<size_t>(c) * nc : 0, k_at = rows ? 0 : static_cast<size_t>(c) * kc;
      uint16_t *dst = out[static_cast<size_t>(c)].data() + static_cast<size_t>(at) * kc;
      dflash_rows_parallel(nc, threads, [&](int r0, int r1) {
        for (size_t r = static_cast<size_t>(r0); r < static_cast<size_t>(r1); ++r)
          model::nvfp4_row(table, codes.data() + (r_at + r) * code_row + k_at / 2, scales.data() + (r_at + r) * scale_row + k_at / model::kNvfp4Group, sh.k,
                           dst + r * kc);
      });
    }
    at += nc;
  }
  return out;
}

size_t dflash_nvfp4_card_bytes(const model::Checkpoint &ck, const std::vector<DFlashNvfp4> &mats, int cards, int dense_bytes) {
  size_t b = 0;
  for (const DFlashNvfp4 &m : mats) {
    const DFlashShape s = dflash_nvfp4_shape(ck, m, cards);
    b += kernels::dense_packed_elems(s.n, s.k) * (dense_bytes == 2 ? 2 : 1) + (dense_bytes == 2 ? 0 : static_cast<size_t>(s.n) * 4);
  }
  return b;
}

std::vector<model::DenseSpec> dflash_dense_plan(const model::Checkpoint &ck, int layers, int dense_bytes, bool dspine, std::vector<DFlashNvfp4> *nvfp4) {
  using S = model::DenseSpec;
  if (dense_bytes != 1 && dense_bytes != 2 && dense_bytes != 4) throw std::invalid_argument("dflash plan: dense_bytes 1 (int8), 2 (bf16) or 4 (int4 by RTN)");
  const S::Store mat = dense_bytes == 2 ? S::Store::bf16 : S::Store::i8;
  const S::Store big = dense_bytes == 4 ? S::Store::w4r : mat;  // q, o, gate | up, down
  std::vector<S> out;
  auto add = [&](std::string name, S::Split split, S::Store store, int layer, std::vector<std::string> append = {}) {
    if (!ck.find(name)) throw std::runtime_error("dflash plan: missing " + name);
    for (const auto &a : append)
      if (!ck.find(a)) throw std::runtime_error("dflash plan: missing " + a);
    S sp;
    sp.name = std::move(name);
    sp.split = split;
    sp.store = store;
    sp.append = std::move(append);
    sp.comp = model::Component::mtp;
    sp.layer = layer;
    out.push_back(std::move(sp));
  };
  // A Linear: `.weight` (bf16 / f16) keeps `intended`; `.qweight` is the GPTQ int4 path the 27B body
  // and MTP already use. The store is keyed as `<module>.weight` so the drafter's lookups stay the same.
  auto add_mat = [&](const std::string &module, S::Split split, S::Store intended, int layer, std::vector<std::string> append_mods = {}) {
    if (ck.find(module + ".weight_scale_2")) {
      if (!nvfp4) throw std::runtime_error("dflash plan: " + module + " is NVFP4: the caller does not load it");
      if (dense_bytes == 4) throw std::invalid_argument("dflash plan: an NVFP4 drafter takes dense_bytes 1 (int8) or 2 (bf16), not 4 (int4 by RTN)");
      if (split != S::Split::rows && split != S::Split::cols) throw std::runtime_error("dflash plan: a replicated NVFP4 matrix is not implemented: " + module);
      append_mods.insert(append_mods.begin(), module);
      nvfp4->push_back({module + ".weight", std::move(append_mods), split});
      return;
    }
    const bool gptq = ck.find(module + ".qweight") && !ck.find(module + ".weight");
    if (!gptq && !ck.find(module + ".weight")) throw std::runtime_error("dflash plan: missing " + module + ".weight or .qweight");
    std::vector<std::string> ap;
    for (const auto &m : append_mods) {
      const bool a_q = ck.find(m + ".qweight") && !ck.find(m + ".weight");
      if (!a_q && !ck.find(m + ".weight")) throw std::runtime_error("dflash plan: missing " + m + ".weight or .qweight");
      if (a_q != gptq) throw std::runtime_error("dflash plan: mixed .weight / .qweight append on " + module);
      ap.push_back(m + (a_q ? ".qweight" : ".weight"));
    }
    if (!gptq) {
      add(module + ".weight", split, intended, layer, std::move(ap));
      return;
    }
    if (intended == S::Store::w4r) {
      add(module + ".qweight", split, S::Store::w4, layer, std::move(ap));  // already int4: pack into the W4 GEMM layout
    } else {
      add(module + ".qweight", split, S::Store::w4d, layer, std::move(ap));  // fc (and other dense-only mats): dequant to mat precision
      out.back().dense_bytes = intended == S::Store::bf16 ? 2 : 1;
    }
    out.back().w4_layout = S::W4Layout::gptq;
    out.back().key = module + ".weight";
  };
  add_mat("fc", S::Split::cols, mat, 0);
  add("hidden_norm.weight", S::Split::replicate, S::Store::raw, 0);
  add("norm.weight", S::Split::replicate, S::Store::raw, layers - 1);
  if (!dspine) add_mat("candidate_selector.hidden_projection", S::Split::replicate, mat, layers - 1);
  for (int l = 0; l < layers; ++l) {
    const std::string L = "layers." + std::to_string(l) + ".";
    add(L + "input_layernorm.weight", S::Split::replicate, S::Store::raw, l);
    add(L + "post_attention_layernorm.weight", S::Split::replicate, S::Store::raw, l);
    add_mat(L + "self_attn.q_proj", S::Split::rows, big, l);
    add_mat(L + "self_attn.k_proj", S::Split::rows, mat, l, {L + "self_attn.v_proj"});
    add_mat(L + "self_attn.o_proj", S::Split::cols, big, l);
    add(L + "self_attn.q_norm.weight", S::Split::replicate, S::Store::raw, l);
    add(L + "self_attn.k_norm.weight", S::Split::replicate, S::Store::raw, l);
    add_mat(L + "mlp.gate_proj", S::Split::rows, big, l, {L + "mlp.up_proj"});
    add_mat(L + "mlp.down_proj", S::Split::cols, big, l);
    if (dspine) continue;  // DSpine: no convolution (its bridge loads in DFlash::load_dspine)
    add_mat(L + "attention_conv.kernel_projection", S::Split::replicate, mat, l);
    add(L + "attention_conv.base_kernel", S::Split::replicate, S::Store::raw, l);
    add_mat(L + "mlp_conv.kernel_projection", S::Split::replicate, mat, l);
    add(L + "mlp_conv.base_kernel", S::Split::replicate, S::Store::raw, l);
  }
  return out;
}

int64_t dflash_specials_row(const std::vector<int64_t> &eos) {
  if (eos.empty()) throw std::invalid_argument("dflash: a draft vocabulary needs the target's eos id");
  return *std::min_element(eos.begin(), eos.end()) / 64 * 64;
}

model::DenseSpec dflash_head_spec(const model::Checkpoint &target, int64_t vocab, int64_t specials, bool head_w4, int dense_bytes) {
  model::DenseSpec sp;
  sp.name = head_w4 ? "lm_head.qweight" : "lm_head.weight";  // the target's int4 head rows
  sp.key = "lm_head.weight";
  sp.split = model::DenseSpec::Split::rows;
  sp.store = head_w4 ? model::DenseSpec::Store::w4 : dense_bytes == 2 ? model::DenseSpec::Store::bf16 : model::DenseSpec::Store::i8;
  sp.w4_layout = model::DenseSpec::W4Layout::gptq;
  if (target.find("lm_head.biases")) {  // an affine int4 head (arch flint): its own rows, as the target reads them
    sp.name = "lm_head.weight";
    sp.store = model::DenseSpec::Store::w4;
    sp.w4_layout = model::DenseSpec::W4Layout::mlx;
    sp.w4_group = kernels::kW4AffGroup;
  }
  sp.row_ranges = {{0, vocab}, {specials, specials + 128}};
  sp.comp = model::Component::mtp;
  sp.layer = 0;
  if (!target.find(sp.name)) throw std::runtime_error("dflash: the target has no " + sp.name + " for the draft vocabulary");
  return sp;
}

int dflash_ring_rows(int window, int step_rows) { return (window + 2 * std::max(step_rows, kernels::kStepRows64) + 127) / 128 * 128; }

}  // namespace xenithium::arch
