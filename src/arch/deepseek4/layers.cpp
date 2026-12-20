#include "layers.hpp"
#include "xenithium/arch/deepseek4/hash.hpp"

#include <fcntl.h>
#include <unistd.h>

#include <cstdint>
#include <stdexcept>
#include <string>

namespace xenithium::arch::deepseek4 {

namespace k = xenithium::kernels;
using Store = model::DenseSpec::Store;

namespace {

const load::DeviceTensor &raw(const load::DenseStore &d, int c, const std::string &name, size_t bytes) {
  const auto &t = d.at(c, name);
  if (t.store != Store::raw) throw std::runtime_error("deepseek4: " + name + " must be raw in the dense plan");
  if (t.bytes != bytes)
    throw std::runtime_error("deepseek4: " + name + " holds " + std::to_string(t.bytes) + " bytes on card " + std::to_string(c) + ", want " +
                             std::to_string(bytes));
  return t;
}

template <typename T>
const T *as(const load::DeviceTensor &t) {
  return reinterpret_cast<const T *>(t.ptr);
}

const float *f32(const load::DenseStore &d, int c, const std::string &name, size_t n) { return as<float>(raw(d, c, name, n * 4)); }

void read_at(const std::string &path, uint64_t offset, size_t bytes, void *dst) {
  const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
  if (fd < 0) throw std::runtime_error("deepseek4: cannot open " + path);
  auto *p = static_cast<uint8_t *>(dst);
  size_t done = 0;
  while (done < bytes) {
    const ssize_t n = ::pread(fd, p + done, bytes - done, static_cast<off_t>(offset + done));
    if (n <= 0) {
      ::close(fd);
      throw std::runtime_error("deepseek4: short read of " + path);
    }
    done += static_cast<size_t>(n);
  }
  ::close(fd);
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
  m.shape.rows_cap = k::kStepRows32;
  if (cfg.hc != k::kMhcStreams || cfg.hc_mixes() != k::kMhcMixes || m.shape.width() % k::kMhcKChunk)
    throw std::runtime_error("deepseek4 mhc: requires 4 streams (24 mixes) and width a multiple of 512");
  const size_t fn_bytes = static_cast<size_t>(k::kMhcMixes) * m.shape.width() * 2;
  for (auto *v : {&m.attn, &m.ffn}) v->assign(static_cast<size_t>(cards), std::vector<k::MhcWeights>(static_cast<size_t>(cfg.layers)));
  for (auto *v : {&m.attn_norm, &m.ffn_norm}) v->assign(static_cast<size_t>(cards), std::vector<const float *>(static_cast<size_t>(cfg.layers)));
  for (int c = 0; c < cards; ++c)
    for (int l = 0; l < cfg.layers; ++l) {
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

HashRouteSet HashRouteSet::from(const model::Checkpoint &ck, const Config &cfg) {
  HashRouteSet hs;
  hs.tid2eid.resize(static_cast<size_t>(cfg.hash_layers));
  const size_t elems = static_cast<size_t>(cfg.vocab) * static_cast<size_t>(cfg.topk);
  std::vector<float> bias(static_cast<size_t>(cfg.experts));
  for (int l = 0; l < cfg.hash_layers; ++l) {
    const std::string name = block_name(l, "ffn_gate_tid2eid.weight");
    const model::TensorInfo &t = ck.at(name);
    if (t.dtype != model::DType::i32 || t.shape != std::vector<int64_t>{cfg.vocab, cfg.topk})
      throw std::runtime_error("deepseek4 hash route: " + name + " must be I32 [vocab][topk]");
    auto &table = hs.tid2eid[static_cast<size_t>(l)];
    table.resize(elems);
    read_at(ck.shards().at(t.shard).path, t.offset, t.bytes, table.data());
    for (size_t i = 0; i < elems; i += cfg.topk)
      hash_route_bias(table.data() + i, cfg.topk, bias.data(), cfg.experts);
  }
  return hs;
}

}  // namespace xenithium::arch::deepseek4
