#include "layers.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <functional>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>

#include "xenithium/load/dense_layout.hpp"

namespace xenithium::arch::deepseek41 {

namespace k = xenithium::kernels;
using Store = model::DenseSpec::Store;

namespace {

// A raw tensor (bytes as stored) of exactly `bytes` bytes on card c.
const load::DeviceTensor &raw(const load::DenseStore &d, int c, const std::string &name, size_t bytes) {
  const auto &t = d.at(c, name);
  if (t.store != Store::raw) throw std::runtime_error("deepseek41: " + name + " must be raw (row-major) in the dense plan: the kernel reads it as stored");
  if (t.bytes != bytes)
    throw std::runtime_error("deepseek41: " + name + " holds " + std::to_string(t.bytes) + " bytes on card " + std::to_string(c) + ", want " +
                             std::to_string(bytes));
  return t;
}
template <typename T>
const T *as(const load::DeviceTensor &t) {
  return reinterpret_cast<const T *>(t.ptr);
}
const float *f32(const load::DenseStore &d, int c, const std::string &name, size_t n) { return as<float>(raw(d, c, name, n * 4)); }

// A packed matrix (i8 or bf16) of n rows (padded to 16) and k columns on card c.
k::DenseWeights mat(const load::DenseStore &d, int c, const std::string &name, int n, int kk) {
  const auto w = d.at(c, name).dense();
  if (w.n != n || w.k != kk)
    throw std::runtime_error("deepseek41: " + name + " is " + std::to_string(w.n) + " x " + std::to_string(w.k) + " on card " + std::to_string(c) +
                             ", want " + std::to_string(n) + " x " + std::to_string(kk));
  return w;
}

}  // namespace

MhcSet MhcSet::from(const load::DenseStore &dense, const Config &cfg, int cards) {
  MhcSet m;
  const MhcDims d = cfg.mhc_dims();
  m.shape.hidden = d.hidden;
  m.shape.streams = d.streams;
  m.shape.sinkhorn = d.sinkhorn;
  m.shape.eps = d.eps;
  m.shape.norm_eps = d.norm_eps;
  m.shape.lag_pre = d.lag_pre;
  m.shape.rows_cap = k::kStepRows64;
  if (cfg.hc != k::kMhcStreams || cfg.hc_mixes() != k::kMhcMixes || m.shape.width() % k::kMhcKChunk)
    throw std::runtime_error("deepseek41 mhc: the kernel runs 4 streams (24 mixes) of a width that is a multiple of 512");
  const size_t fn_bytes = static_cast<size_t>(k::kMhcMixes) * m.shape.width() * 2;
  for (auto *v : {&m.attn, &m.ffn}) v->assign(static_cast<size_t>(cards), std::vector<k::MhcWeights>(static_cast<size_t>(cfg.layers)));
  for (auto *v : {&m.attn_norm, &m.ffn_norm}) v->assign(static_cast<size_t>(cards), std::vector<const float *>(static_cast<size_t>(cfg.layers)));
  for (int c = 0; c < cards; ++c)
    for (int l = cfg.first_layer; l < cfg.layer_end(); ++l) {
      if (!cfg.owns(l)) continue;
      auto weights = [&](const std::string &p) {
        k::MhcWeights w;
        w.fn = as<k::mhc_bf16>(raw(dense, c, block_name(l, p + "fn.weight"), fn_bytes));
        w.base = f32(dense, c, block_name(l, p + "base.weight"), k::kMhcMixes);
        w.scale = f32(dense, c, block_name(l, p + "scale.weight"), 3);
        return w;
      };
      const size_t C = static_cast<size_t>(c), L = static_cast<size_t>(l);
      m.attn[C][L] = weights("hc_attn_");
      m.ffn[C][L] = weights("hc_ffn_");
      m.attn_norm[C][L] = f32(dense, c, block_name(l, "attn_norm.weight"), static_cast<size_t>(cfg.hidden));
      m.ffn_norm[C][L] = f32(dense, c, block_name(l, "ffn_norm.weight"), static_cast<size_t>(cfg.hidden));
    }
  return m;
}

// The card's part (csa.hpp): q heads 32c .., groups 4c .. of attn_output_a, columns 4096c .. of
// attn_output_b. The dense plan splits them so (rows, rows, cols); the rest is on both cards.
CsaSet CsaSet::from(Fabric &fab, const load::DenseStore &dense, const Config &cfg, int cards, int positions, const SetAlloc &alloc) {
  CsaSet s;
  s.shape = cfg.csa_shape();
  s.cards = cards;
  s.positions = positions;
  const int H = cfg.hidden, D = cfg.head_dim, hq = cfg.heads / cards, R = cfg.q_rank;
  if (D != k::kCsaLat || cfg.heads % (cards * k::kCsaHeadGroup) || cfg.o_groups * k::kCsaHeadGroup != cfg.heads)
    throw std::runtime_error("deepseek41 csa: head_dim 512 and whole groups of 8 heads per card");
  s.local = s.shape;
  s.local.heads = hq;
  s.local.groups = hq / k::kCsaHeadGroup;
  const int oa_n = hq / k::kCsaHeadGroup * cfg.o_rank, oa_k = k::kCsaHeadGroup * D;
  // the two rope tables [positions][32 cos | 32 sin] on each card
  std::vector<const float *> rope_plain(static_cast<size_t>(cards)), rope_comp(static_cast<size_t>(cards));
  const std::vector<float> plain = k::csa_rope_table(s.shape.rope_plain, positions);
  const std::vector<float> comp = k::csa_rope_table(s.shape.rope_comp, positions);
  for (int c = 0; c < cards; ++c) {
    auto &q = fab.compute(static_cast<size_t>(c));
    for (auto [src, dst] : {std::pair{&plain, &rope_plain}, std::pair{&comp, &rope_comp}}) {
      void *p = alloc(c, src->size() * 4);
      q.memcpy(p, src->data(), src->size() * 4);
      (*dst)[static_cast<size_t>(c)] = static_cast<const float *>(p);
    }
    q.wait();
  }
  s.w.assign(static_cast<size_t>(cards), std::vector<k::CsaWeights>(static_cast<size_t>(cfg.layers)));
  s.iw.assign(static_cast<size_t>(cards), std::vector<k::CsaIndexWeights>(static_cast<size_t>(cfg.layers)));
  for (int c = 0; c < cards; ++c)
    for (int l = cfg.first_layer; l < cfg.layer_end(); ++l) {
      if (!cfg.owns(l)) continue;
      auto B = [&](const char *rest) { return block_name(l, rest); };
      const int ratio = s.shape.layers[static_cast<size_t>(l)].ratio;
      k::CsaWeights &w = s.w[static_cast<size_t>(c)][static_cast<size_t>(l)];
      w.a = mat(dense, c, B("attn_q_a.weight"), R + D, H);
      w.qb = mat(dense, c, B("attn_q_b.weight"), hq * D, R);
      w.oa = mat(dense, c, B("attn_output_a.weight"), oa_n, oa_k);
      w.ob = mat(dense, c, B("attn_output_b.weight"), H, oa_n);
      w.q_norm = f32(dense, c, B("attn_q_a_norm.weight"), static_cast<size_t>(R));
      w.kv_norm = f32(dense, c, B("attn_kv_a_norm.weight"), static_cast<size_t>(D));
      w.sinks = f32(dense, c, B("attn_sinks.weight"), static_cast<size_t>(cfg.heads));
      w.rope = ratio == 0 ? rope_plain[static_cast<size_t>(c)] : rope_comp[static_cast<size_t>(c)];
      w.rope_positions = positions;
      const bool kvs = cfg.is_kv_source(l), ixs = cfg.is_index_source(l);
      if (!kvs && !ixs) continue;
      k::CsaIndexWeights &iw = s.iw[static_cast<size_t>(c)][static_cast<size_t>(l)];
      iw.x = mat(dense, c, kvs ? B("attn_compressor_kv.weight") : B("indexer.proj.weight"), k::csa_index_x_rows(s.shape, l), H);
      if (kvs) {
        iw.ik = as<k::csa_bf16>(raw(dense, c, B("indexer.attn_k.weight"), static_cast<size_t>(k::kCsaIdxDim) * D * 2));
        iw.c_norm = f32(dense, c, B("attn_compressor_norm.weight"), static_cast<size_t>(D));
        iw.ik_norm = f32(dense, c, B("indexer.k_norm.weight"), static_cast<size_t>(k::kCsaIdxDim));
      }
      if (ixs) iw.iqb = mat(dense, c, B("indexer.attn_q_b.weight"), k::kCsaIdxHeads * k::kCsaIdxDim, R);
      iw.rope = rope_comp[static_cast<size_t>(c)];
      iw.rope_positions = positions;
    }
  return s;
}

void CsaSet::copy_mate_ob(Fabric &fab, int layers, const SetAlloc &alloc) {
  constexpr int S = 4;  // cards per socket
  if (cards != 2 * S || fab.size() != static_cast<size_t>(cards) || w.size() != fab.size() || layers < 1 || w[0].size() < static_cast<size_t>(layers))
    throw std::invalid_argument("deepseek41 csa: the mates' attn_output_b copies need 8 cards and layers of the set");
  const size_t L = static_cast<size_t>(layers);
  const int n = w[0][0].ob.n, kk = w[0][0].ob.k;
  for (const auto &card : w)
    for (size_t l = 0; l < L; ++l) {
      const k::DenseWeights &ob = card[l].ob;
      if (!ob.valid() || ob.kind != k::DenseKind::i8 || ob.n != n || ob.k != kk)
        throw std::runtime_error("deepseek41 csa: the mates' attn_output_b copies need int8 slices of one shape");
    }
  const size_t codes = static_cast<size_t>(n) * static_cast<size_t>(kk), scales = static_cast<size_t>(n) * 4;
  const size_t scale_off = (codes + 4095) / 4096 * 4096, stride = static_cast<size_t>(mate_ob_slice_bytes(n, kk));
  std::vector<std::vector<std::array<k::DenseWeights, 4>>> out(w.size(), std::vector<std::array<k::DenseWeights, 4>>(L));
  fab.drain();
  for (int s = 0; s < cards; s += S) {
    auto at = [s](int r) { return static_cast<size_t>(s + r); };
    auto wait = [&] {
      for (int r = 0; r < S; ++r) fab.compute(at(r)).wait_and_throw();
    };
    std::array<uint8_t *, S> mem{};
    for (int r = 0; r < S; ++r) mem[static_cast<size_t>(r)] = static_cast<uint8_t *>(alloc(s + r, 3 * L * stride));
    const std::unique_ptr<uint8_t, std::function<void(uint8_t *)>> host(static_cast<uint8_t *>(fab.alloc_host(at(0), S * stride)),
                                                                        [&fab](uint8_t *p) { fab.release(p); });
    for (size_t l = 0; l < L; ++l) {
      for (int r = 0; r < S; ++r) {
        const k::DenseWeights &ob = w[at(r)][l].ob;
        uint8_t *dst = host.get() + static_cast<size_t>(r) * stride;
        fab.compute(at(r)).memcpy(dst, ob.w, codes);
        fab.compute(at(r)).memcpy(dst + scale_off, ob.scale, scales);
      }
      wait();
      for (int r = 0; r < S; ++r) {
        uint8_t *dst = mem[static_cast<size_t>(r)] + 3 * l * stride;
        for (int o = 0; o < S; ++o) {
          k::DenseWeights &m = out[at(r)][l][static_cast<size_t>(o)];
          m = w[at(o)][l].ob;
          if (o == r) continue;
          const uint8_t *src = host.get() + static_cast<size_t>(o) * stride;
          fab.compute(at(r)).memcpy(dst, src, codes);
          fab.compute(at(r)).memcpy(dst + scale_off, src + scale_off, scales);
          m.w = dst;
          m.scale = reinterpret_cast<const float *>(dst + scale_off);
          dst += stride;
        }
      }
      wait();
    }
  }
  mate_ob = std::move(out);
}

size_t CsaSet::join_cards(Fabric &fab, const std::vector<int> &layers, const SetAlloc &alloc) {
  constexpr size_t S = 4;
  if (cards != static_cast<int>(S) || fab.size() != S || w.size() != S) throw std::invalid_argument("deepseek41 csa: whole attention matrices need a TP4 set");
  struct Matrix {
    k::DenseWeights k::CsaWeights::*of;
    bool by_rows;
  };
  constexpr std::array<Matrix, 3> matrices{{{&k::CsaWeights::qb, true}, {&k::CsaWeights::oa, true}, {&k::CsaWeights::ob, false}}};
  auto scale_offset = [](size_t codes) { return (codes + 4095) / 4096 * 4096; };
  size_t most = 0;
  for (const int l : layers)
    for (const Matrix &m : matrices)
      for (size_t c = 0; c < S; ++c) {
        const k::DenseWeights &v = w[c].at(static_cast<size_t>(l)).*m.of, &v0 = w[0][static_cast<size_t>(l)].*m.of;
        if (!v.valid() || v.kind != k::DenseKind::i8 || v.n != v0.n || v.k != v0.k)
          throw std::runtime_error("deepseek41 csa: whole attention matrices need int8 slices of one shape");
        most = std::max(most, scale_offset(S * static_cast<size_t>(v.n) * static_cast<size_t>(v.k)) + S * static_cast<size_t>(v.n) * sizeof(float));
      }
  if (layers.empty()) return 0;
  fab.drain();
  auto wait = [&] {
    for (size_t c = 0; c < S; ++c) fab.compute(c).wait_and_throw();
  };
  const std::unique_ptr<uint8_t, std::function<void(uint8_t *)>> host(static_cast<uint8_t *>(fab.alloc_host(0, most)), [&fab](uint8_t *p) { fab.release(p); });
  std::vector<std::vector<k::CsaWeights>> out(S, std::vector<k::CsaWeights>(w[0].size()));
  size_t bytes = 0;
  for (const int layer : layers) {
    const size_t l = static_cast<size_t>(layer);
    for (size_t c = 0; c < S; ++c) out[c][l] = w[c][l];
    for (const Matrix &m : matrices) {
      const k::DenseWeights slice = w[0][l].*m.of;
      const size_t codes = S * static_cast<size_t>(slice.n) * static_cast<size_t>(slice.k), at = scale_offset(codes), n = static_cast<size_t>(slice.n);
      uint8_t *scales = host.get() + at;
      for (size_t c = 0; c < S; ++c) {
        const k::DenseWeights &v = w[c][l].*m.of;
        for (const load::DenseRun &r : load::join_dense_i8(v.n, v.k, static_cast<int>(S), static_cast<int>(c), m.by_rows))
          fab.compute(c).memcpy(host.get() + r.to, static_cast<const uint8_t *>(v.w) + r.from, r.bytes);
        fab.compute(c).memcpy(scales + c * n * sizeof(float), v.scale, n * sizeof(float));
      }
      wait();
      // Column slices keep the scales of their whole rows (DenseSpec::row_scale_all).
      for (size_t c = 1; c < S && !m.by_rows; ++c)
        if (std::memcmp(scales, scales + c * n * sizeof(float), n * sizeof(float)) != 0)
          throw std::runtime_error("deepseek41 csa: the cards' attn_output_b slices have different row scales");
      const size_t rows = m.by_rows ? S * n : n, size = at + rows * sizeof(float);
      for (size_t c = 0; c < S; ++c) {
        auto *mem = static_cast<uint8_t *>(alloc(static_cast<int>(c), size));
        fab.compute(c).memcpy(mem, host.get(), codes);
        fab.compute(c).memcpy(mem + at, scales, rows * sizeof(float));
        k::DenseWeights &v = out[c][l].*m.of;
        v.w = mem;
        v.scale = reinterpret_cast<const float *>(mem + at);
        v.n = static_cast<int>(rows);
        v.k = m.by_rows ? slice.k : static_cast<int>(S) * slice.k;
      }
      bytes += size;
      wait();
    }
  }
  whole = std::move(out);
  return bytes;
}

int EngramSet::index_of(int layer) const {
  for (size_t i = 0; i < layers.size(); ++i)
    if (layers[i] == layer) return static_cast<int>(i);
  return -1;
}

EngramSet EngramSet::from(const load::DenseStore &dense, const Config &cfg, int cards) {
  EngramSet e;
  e.shape.hidden = cfg.hidden;
  e.shape.streams = cfg.hc;
  e.shape.emb = cfg.engram.width();
  e.shape.eps = static_cast<float>(cfg.rms_eps);
  // A stage with one of the table's layers keeps both entries: the index is also the layer's place in the table's rows.
  if (std::ranges::any_of(cfg.engram.layers, [&](int l) { return cfg.owns_engram(l); })) e.layers = cfg.engram.layers;
  e.w.assign(static_cast<size_t>(cards), std::vector<k::EngramWeights>(e.layers.size()));
  for (int c = 0; c < cards; ++c)
    for (size_t i = 0; i < e.layers.size(); ++i) {
      const int l = e.layers[i];
      if (!cfg.owns_engram(l)) continue;
      k::EngramWeights &w = e.w[static_cast<size_t>(c)][i];
      w.kv = mat(dense, c, block_name(l, "engram_kv.weight"), e.shape.kv_n(), e.shape.emb);
      w.gate = f32(dense, c, block_name(l, "engram_gate.weight"), static_cast<size_t>(e.shape.width()));
    }
  return e;
}

}  // namespace xenithium::arch::deepseek41
