#include "dspark.hpp"

#include <algorithm>
#include <cmath>
#include <fcntl.h>
#include <numeric>
#include <stdexcept>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include "xenithium/model/gguf.hpp"

namespace xenithium::arch::deepseek4 {
namespace {

using model::GgmlType;
using enum model::GgmlType;

void require(bool ok, const std::string &what) {
  if (!ok) throw std::runtime_error("deepseek4 DSpark: " + what);
}

void check_metadata(const model::GgufModel &g) {
  require(g.shards().size() == 1 && g.tensors().size() == 81 && g.get_str("general.architecture") == "dflash",
          "expected a single DFlash GGUF with 81 tensors");
  require(g.get_int("tokenizer.ggml.mask_token_id") == DSpark::mask, "wrong mask token");
  require(g.get_ints("dflash.target_layers") == std::vector<int64_t>{41, 42, 43}, "wrong target layers");
  require(g.get_ints("dflash.attention.compress_ratios") == std::vector<int64_t>{0, 0, 0}, "expected uncompressed attention");
  require(!g.get_int("dflash.hyper_connection.single_pass", 0) && g.get_int("dflash.sample_from_anchor", 1),
          "expected non-lagged mHC and sampling from the anchor");
  for (const auto *key : {"dflash.swiglu_clamp_exp", "dflash.swiglu_clamp_shexp"})
    require(g.get_nums(key) == std::vector<double>{10, 10, 10}, key);

  constexpr std::pair<const char *, double> expected[] = {
      {"block_count", 3}, {"block_size", DSpark::max_depth}, {"context_length", 1048576}, {"embedding_length", DSpark::width},
      {"attention.sliding_window", DSpark::window}, {"attention.head_count", 64}, {"attention.head_count_kv", 1},
      {"attention.key_length", 512}, {"attention.value_length", 512}, {"attention.output_group_count", 8},
      {"attention.output_lora_rank", 1024}, {"attention.q_lora_rank", 1024}, {"attention.layer_norm_rms_epsilon", 1e-6f},
      {"rope.dimension_count", 64}, {"rope.freq_base", 10000}, {"hyper_connection.count", 4},
      {"hyper_connection.epsilon", 1e-6f}, {"hyper_connection.sinkhorn_iterations", 20}, {"hash_layer_count", 0},
      {"expert_count", 256}, {"expert_used_count", 6}, {"expert_feed_forward_length", 2048}, {"expert_shared_count", 1},
      {"expert_gating_func", 4}, {"expert_weights_norm", 1}, {"expert_weights_scale", 1.5}};
  for (const auto &[key, value] : expected) require(g.get_num(std::string("dflash.") + key) == value, key);
}

void decode(uint32_t type, const uint8_t *p, float *out, int cols) {
  model::gguf_dequant_row(static_cast<GgmlType>(type), p, out, cols);
}

}  // namespace

DSpark::DSpark(const std::string &path) : file_(path) {}

spark::File::File(const std::string &path) {
  constexpr int width = DSpark::width, vocab = DSpark::vocab;
  const auto g = model::GgufModel::open(path);
  check_metadata(g);
  const auto &shard = g.shards().front();
  const int fd = ::open(shard.path.c_str(), O_RDONLY | O_CLOEXEC);
  require(fd >= 0, "cannot open " + path);
  struct stat st{};
  const size_t size = ::fstat(fd, &st) == 0 && S_ISREG(st.st_mode) ? st.st_size : 0;
  const auto *base = static_cast<const uint8_t *>(::mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd, 0));
  ::close(fd);
  require(base != MAP_FAILED, "cannot map " + path);
  mapping.reset(base, [size](auto p) { ::munmap(const_cast<uint8_t *>(p), size); });
  require(size == shard.file_bytes, "file size changed during load");
  auto add = [&](const std::string &name, GgmlType type, std::vector<int64_t> dims) {
    const auto &t = g.at(name);
    require(t.type == type && t.dims == dims, "incompatible " + name);
    tensors[name] = {base + t.offset, static_cast<uint32_t>(type), static_cast<int>(t.rows()), static_cast<int>(t.row_elems())};
  };
  add("fc.weight", q8_0, {3 * width, width});
  add("enc.output_norm.weight", f32, {width});
  add("output_norm.weight", f32, {width});
  add("output_hc_base.weight", f32, {4});
  add("output_hc_scale.weight", f32, {1});
  add("output_hc_fn.weight", f32, {4 * width, 4});
  add("conf_proj.weight", bf16, {width + 256, 1});
  add("markov_w1.weight", bf16, {256, vocab});
  add("markov_w2.weight", bf16, {256, vocab});
  for (int l = 0; l < 3; ++l) {
    const std::string p = "blk." + std::to_string(l) + ".";
    add(p + "attn_q_a.weight", q8_0, {width, 1024});
    add(p + "attn_q_b.weight", q8_0, {1024, 32768});
    add(p + "attn_kv.weight", q8_0, {width, 512});
    add(p + "attn_output_a.weight", q8_0, {4096, 8192});
    add(p + "attn_output_b.weight", q8_0, {8192, width});
    add(p + "attn_sinks.weight", f32, {64});
    add(p + "attn_q_a_norm.weight", f32, {1024});
    add(p + "attn_kv_a_norm.weight", f32, {512});
    add(p + "ffn_gate_inp.weight", bf16, {width, 256});
    add(p + "exp_probs_b.bias", f32, {256});
    for (const auto *stage : {"attn", "ffn"}) {
      add(p + stage + "_norm.weight", f32, {width});
      add(p + "hc_" + stage + "_base.weight", f32, {24});
      add(p + "hc_" + stage + "_scale.weight", f32, {3});
      add(p + "hc_" + stage + "_fn.weight", f32, {4 * width, 24});
    }
    for (const auto *op : {"gate", "up"}) {
      add(p + "ffn_" + op + "_exps.weight", mxfp4, {width, 2048, 256});
      add(p + "ffn_" + op + "_shexp.weight", q8_0, {width, 2048});
    }
    add(p + "ffn_down_exps.weight", mxfp4, {2048, width, 256});
    add(p + "ffn_down_shexp.weight", q8_0, {2048, width});
  }
}

DSpark::Row DSpark::vector(const std::string &name) const {
  const auto &t = file_.tensors.at(name);
  Row out(t.cols * t.rows);
  decode(t.type, t.data, out.data(), static_cast<int>(out.size()));
  return out;
}

DSpark::Row DSpark::mv(const std::string &name, const Row &x, int group, int groups) const {
  const auto &t = file_.tensors.at(name);
  require(t.cols == int(x.size()) && group >= 0 && group < groups && t.rows % groups == 0, "matrix mismatch " + name);
  const int rows = t.rows / groups;
  const size_t bytes = model::ggml_row_bytes(static_cast<GgmlType>(t.type), t.cols);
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

// Decode each row of the 51 MiB Q8_0 feature projection once per accepted
// batch. Pack the same channel of consecutive positions together so the
// multiply-adds vectorize across tokens without changing their summation order.
DSpark::Block DSpark::project_features(int first, int end, const float *features) const {
  const int n = end - first;
  const auto &t = file_.tensors.at("fc.weight");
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
  const size_t bytes = model::ggml_row_bytes(static_cast<GgmlType>(t.type), t.cols);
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
    model::gguf_dequant_row(bf16, file_.tensors.at("markov_w1.weight").data + prev * 512, latent.data(), 256);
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

}  // namespace xenithium::arch::deepseek4
