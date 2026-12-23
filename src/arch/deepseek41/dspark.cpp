// Derived from ggml (llama.cpp), MIT License, Copyright (c) 2023-2026 The ggml authors.
#include "dspark_weights.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fcntl.h>
#include <numeric>
#include <stdexcept>
#include <string_view>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include "xenithium/model/gguf.hpp"

namespace xenithium::arch::deepseek41 {
namespace {

constexpr uint32_t f32 = 0, q8 = 8, bf16 = 30, mxfp4 = 39;

void require(bool ok, const std::string &what) {
  if (!ok) throw std::runtime_error("deepseek41 DSpark: " + what);
}

// GgufModel rejects type 39. Keep this reader local to the fixed, single-file
// 1017 layout. Only validated tensor shapes determine the extent of a view.
struct Header {
  const uint8_t *p;
  size_t left;

  const uint8_t *take(size_t n) {
    if (n > left) throw std::runtime_error("deepseek41 DSpark: truncated header");
    const auto *start = p;
    left -= n;
    p += n;
    return start;
  }
  template <typename T> T read() {
    T v;
    std::memcpy(&v, take(sizeof v), sizeof v);
    return v;
  }
  std::string_view str() {
    const auto n = read<uint64_t>();
    return {reinterpret_cast<const char *>(take(n)), n};
  }
  void metadata(uint64_t count) {
    using Values = std::vector<double>;
    std::unordered_map<std::string, Values> expected{
        {"block_count", {3}}, {"block_size", {5}}, {"target_layers", {37, 38, 39}},
        {"context_length", {1048576}}, {"feed_forward_length", {2304}}, {"expert_feed_forward_length", {2304}},
        {"sample_from_anchor", {1}}, {"has_confidence_head", {1}}, {"embedding_length", {5120}},
        {"attention.sliding_window", {128}}, {"attention.head_count", {64}}, {"attention.head_count_kv", {1}},
        {"attention.key_length", {512}}, {"attention.value_length", {512}}, {"attention.compress_ratios", {0, 0, 0}},
        {"attention.output_group_count", {8}}, {"attention.output_lora_rank", {1024}}, {"attention.q_lora_rank", {1280}},
        {"rope.dimension_count", {64}}, {"rope.freq_base", {10000}}, {"attention.layer_norm_rms_epsilon", {1e-20f}},
        {"hyper_connection.count", {4}}, {"hyper_connection.single_pass", {1}}, {"hyper_connection.epsilon", {1e-6f}},
        {"hyper_connection.sinkhorn_iterations", {20}}, {"expert_count", {128}}, {"expert_used_count", {3}},
        {"expert_shared_count", {1}}, {"expert_gating_func", {4}}, {"expert_weights_norm", {1}}, {"expert_weights_scale", {1.5}},
        {"swiglu_clamp_exp", {10, 10, 10}}, {"swiglu_clamp_shexp", {10, 10, 10}}};
    bool arch = false, mask_id = false;
    for (uint64_t i = 0; i < count; ++i) {
      const auto name = str();
      uint32_t t = read<uint32_t>();
      uint64_t n = 1;
      if (t == 9) {
        t = read<uint32_t>();
        n = read<uint64_t>();
      }
      if (name == "general.architecture") {
        require(t == 8 && n == 1 && str() == "dflash", "expected dflash");
        arch = true;
      } else if (name == "tokenizer.ggml.mask_token_id") {
        require(t == 4 && n == 1 && read<uint32_t>() == DSpark::mask, "wrong mask token");
        mask_id = true;
      } else if (name == "general.alignment") {
        require(t == 4 && n == 1 && read<uint32_t>() == 32, "unsupported alignment");
      } else if (name.starts_with("dflash.")) {
        auto it = expected.find(std::string(name.substr(7)));
        require((t == 4 || t == 5 || t == 6 || t == 7) && n <= 3, std::string(name));
        Values v;
        for (size_t j = 0; j < n; ++j) {
          if (t == 7) v.push_back(read<uint8_t>());
          else if (t == 6) v.push_back(read<float>());
          else v.push_back(read<uint32_t>());
        }
        if (it != expected.end()) {
          require(it->second == v, std::string(name));
          expected.erase(it);
        }
      } else if (t == 8) {
        for (uint64_t j = 0; j < n; ++j) str();
      } else {
        constexpr size_t sizes[] = {1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8};
        require(t < std::size(sizes) && sizes[t] && n <= left / sizes[t], "bad metadata");
        take(n * sizes[t]);
      }
    }
    require(arch && mask_id && expected.empty(), "missing DFlash metadata");
  }
};

size_t stride(uint32_t type, int cols) {
  if (type == mxfp4) return cols / 32 * 17;
  return model::ggml_row_bytes(static_cast<model::GgmlType>(type), cols);
}

// ggml dequantize_row_mxfp4. Each pair of nibbles holds columns j and j+16.
void decode(uint32_t type, const uint8_t *p, float *out, int cols) {
  if (type != mxfp4) {
    model::gguf_dequant_row(static_cast<model::GgmlType>(type), p, out, cols);
    return;
  }
  constexpr int levels[] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};
  for (int i = 0; i < cols; i += 32, p += 17) {
    const float scale = std::ldexp(1.f, int(p[0]) - 128);
    for (int j = 0; j < 16; ++j) {
      out[i + j] = scale * levels[p[1 + j] & 15];
      out[i + j + 16] = scale * levels[p[1 + j] >> 4];
    }
  }
}

}  // namespace

DSpark::DSpark(const std::string &path) {
  spark::File f(path);
  file_ = std::move(f.mapping);
  for (const auto &[name, t] : f.tensors) tensors_[name] = {t.data, t.type, t.rows, t.cols};
}

spark::File::File(const std::string &path) {
  constexpr int width = DSpark::width, vocab = DSpark::vocab;
  const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
  require(fd >= 0, "cannot open " + path);
  struct stat st{};
  const size_t size = ::fstat(fd, &st) == 0 && S_ISREG(st.st_mode) ? st.st_size : 0;
  void *base = ::mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd, 0);
  ::close(fd);
  require(base != MAP_FAILED, "cannot map " + path);
  mapping.reset(static_cast<const uint8_t *>(base), [base, size](auto) { ::munmap(base, size); });
  Header h{mapping.get(), size};
  require(h.read<uint32_t>() == 0x46554747 && h.read<uint32_t>() == 3 && h.read<uint64_t>() == 78, "expected GGUF v3 with 78 tensors");
  h.metadata(h.read<uint64_t>());
  struct Desc {
    std::vector<uint64_t> dims;
    uint32_t type;
    uint64_t offset;
  };
  std::unordered_map<std::string, Desc> table;
  for (int i = 0; i < 78; ++i) {
    const std::string name(h.str());
    const auto nd = h.read<uint32_t>();
    require(nd > 0 && nd <= 3, name);
    Desc d;
    for (unsigned j = 0; j < nd; ++j) d.dims.push_back(h.read<uint64_t>());
    d.type = h.read<uint32_t>();
    d.offset = h.read<uint64_t>();
    require(table.emplace(name, d).second, "duplicate tensor " + name);
  }
  const size_t start = (size - h.left + 31) & ~size_t{31};
  auto add = [&](const std::string &name, uint32_t type, std::vector<uint64_t> dims) {
    const auto it = table.find(name);
    require(it != table.end() && it->second.dims == dims && it->second.type == type, "missing or incompatible " + name);
    const size_t off = it->second.offset;
    const int cols = static_cast<int>(dims.front());
    const int rows = std::accumulate(dims.begin() + 1, dims.end(), 1, std::multiplies<>());
    require(start <= size && off % 32 == 0 && off <= size - start && stride(type, cols) * rows <= size - start - off, "bad extent " + name);
    tensors[name] = {mapping.get() + start + off, type, rows, cols};
  };
  add("fc.weight", q8, {3 * width, width});
  add("enc.output_norm.weight", f32, {width});
  add("output_norm.weight", f32, {width});
  add("conf_proj.weight", f32, {width + 256, 1});
  add("markov_w1.weight", bf16, {256, vocab});
  add("markov_w2.weight", bf16, {256, vocab});
  for (int l = 0; l < 3; ++l) {
    const std::string p = "blk." + std::to_string(l) + ".";
    add(p + "attn_q_a.weight", q8, {width, 1280});
    add(p + "attn_q_b.weight", q8, {1280, 32768});
    add(p + "attn_kv.weight", q8, {width, 512});
    add(p + "attn_output_a.weight", q8, {4096, 8192});
    add(p + "attn_output_b.weight", q8, {8192, width});
    add(p + "attn_sinks.weight", f32, {64});
    add(p + "attn_q_a_norm.weight", f32, {1280});
    add(p + "attn_kv_a_norm.weight", f32, {512});
    add(p + "ffn_gate_inp.weight", f32, {width, 128});
    add(p + "exp_probs_b.bias", f32, {128});
    for (const auto *stage : {"attn", "ffn"}) {
      add(p + stage + "_norm.weight", f32, {width});
      add(p + "hc_" + stage + "_base.weight", f32, {24});
      add(p + "hc_" + stage + "_scale.weight", f32, {3});
      add(p + "hc_" + stage + "_fn.weight", f32, {4 * width, 24});
    }
    for (const auto *op : {"gate", "up"}) {
      add(p + "ffn_" + op + "_exps.weight", mxfp4, {width, 2304, 128});
      add(p + "ffn_" + op + "_shexp.weight", q8, {width, 2304});
    }
    add(p + "ffn_down_exps.weight", mxfp4, {2304, width, 128});
    add(p + "ffn_down_shexp.weight", q8, {2304, width});
  }
}

DSpark::Row DSpark::vector(const std::string &name) const {
  const auto &t = tensors_.at(name);
  Row out(t.cols * t.rows);
  decode(t.type, t.data, out.data(), static_cast<int>(out.size()));
  return out;
}

DSpark::Row DSpark::mv(const std::string &name, const Row &x, int group, int groups) const {
  const auto &t = tensors_.at(name);
  require(t.cols == int(x.size()) && group >= 0 && group < groups && t.rows % groups == 0, "matrix mismatch " + name);
  const int rows = t.rows / groups;
  const size_t bytes = stride(t.type, t.cols);
  const auto *data = t.data + group * rows * bytes;
  Row w(t.cols), out(rows);
  for (int r = 0; r < rows; ++r) {
    decode(t.type, data + r * bytes, w.data(), t.cols);
    out[r] = std::inner_product(w.begin(), w.end(), x.begin(), 0.f);
  }
  return out;
}

void DSpark::reset() {
  for (auto &kv : cache_) kv.clear();
  end_ = 0;
}

// Decode each row of the 80 MiB Q8_0 feature projection once per accepted
// batch. Pack the same channel of consecutive positions together so the
// multiply-adds vectorize across tokens without changing their summation order.
DSpark::Block DSpark::project_features(int first, int end, const float *features) const {
  const int n = end - first;
  const auto &t = tensors_.at("fc.weight");
  if (n == 1) {
    const float *f = features + (first % feature_rows) * t.cols;
    return {mv("fc.weight", Row(f, f + t.cols))};
  }
  const int pitch = (n + 7) & ~7;
  Row packed(t.cols * pitch), w(t.cols);
  for (int i = 0; i < n; ++i) {
    const float *f = features + ((first + i) % feature_rows) * t.cols;
    for (int j = 0; j < t.cols; ++j) packed[j * pitch + i] = f[j];
  }
  Block result(n, Row(width));
  const size_t bytes = stride(t.type, t.cols);
  for (int r = 0; r < width; ++r) {
    decode(t.type, t.data + r * bytes, w.data(), t.cols);
    alignas(64) float sum[window] = {};
    for (int j = 0; j < t.cols; ++j)
      for (int i = 0; i < pitch; ++i) sum[i] += w[j] * packed[j * pitch + i];
    for (int i = 0; i < n; ++i) result[i][r] = sum[i];
  }
  return result;
}

void DSpark::commit(int end, const float *features) {
  require(features && end >= end_ && end <= 1048576, "invalid committed position");
  if (end == end_) return;
  const Row gamma = vector("enc.output_norm.weight");
  const int first = std::max(end_, end - window);
  Block rows = project_features(first, end, features);
  for (auto &kv : cache_) {
    const int drop = std::max(0, int(kv.size()) + end - first - window);
    kv.erase(kv.begin(), kv.begin() + drop);
  }
  for (int p = first; p < end; ++p) {
    Row &x = rows[p - first];
    norm(x, gamma);
    for (int l = 0; l < 3; ++l) cache_[l].push_back(key(l, x, p));
  }
  end_ = end;
}

DSpark::Draft DSpark::draft(int anchor, int depth, const Row &anchor_embedding, const Row &mask_embedding,
                            const std::function<Row(const Block &)> &head) const {
  require(anchor >= 0 && anchor < vocab && depth >= 1 && depth <= max_depth && end_ + depth <= 1048576, "invalid draft");
  Block noise(depth, mask_embedding);
  noise.front() = anchor_embedding;
  const Block hidden = forward(noise, end_);
  Block normed = hidden;
  const Row gamma = vector("output_norm.weight");
  for (auto &x : normed) norm(x, gamma);
  const Row logits = head(normed);
  require(int(logits.size()) == depth * vocab, "invalid target head");
  Draft out;
  int prev = anchor;
  for (int r = 0; r < depth; ++r) {
    Row latent(256);
    decode(bf16, tensors_.at("markov_w1.weight").data + prev * 512, latent.data(), 256);
    Row score = mv("markov_w2.weight", latent);
    for (int i = 0; i < vocab; ++i) score[i] += logits[r * vocab + i];
    prev = int(std::max_element(score.begin(), score.end()) - score.begin());
    out.ids.push_back(prev);
    Row feat = hidden[r];
    feat.insert(feat.end(), latent.begin(), latent.end());
    const float conf = mv("conf_proj.weight", feat)[0];
    out.confidence.push_back(1.f / (1.f + std::exp(-conf)));
  }
  return out;
}

}  // namespace xenithium::arch::deepseek41
