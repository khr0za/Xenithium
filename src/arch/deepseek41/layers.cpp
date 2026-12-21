#include "layers.hpp"

#include <cstdint>
#include <stdexcept>
#include <string>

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
  for (int l : cfg.engram.layers)
    if (cfg.owns_engram(l)) e.layers.push_back(l);
  e.w.assign(static_cast<size_t>(cards), std::vector<k::EngramWeights>(e.layers.size()));
  for (int c = 0; c < cards; ++c)
    for (size_t i = 0; i < e.layers.size(); ++i) {
      const int l = e.layers[i];
      k::EngramWeights &w = e.w[static_cast<size_t>(c)][i];
      w.kv = mat(dense, c, block_name(l, "engram_kv.weight"), e.shape.kv_n(), e.shape.emb);
      w.gate = f32(dense, c, block_name(l, "engram_gate.weight"), static_cast<size_t>(e.shape.width()));
    }
  return e;
}

}  // namespace xenithium::arch::deepseek41
