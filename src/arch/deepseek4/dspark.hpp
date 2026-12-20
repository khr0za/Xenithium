// DeepSeek-V4-Flash-0731's DFlash-format DSpark sidecar, host reference.
#pragma once

#include <array>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace xenithium::arch::deepseek4 {

namespace spark {

struct Tensor {
  const uint8_t *data;
  uint32_t type;
  int rows, cols;
};

struct File {
  explicit File(const std::string &path);
  std::shared_ptr<const uint8_t> mapping;
  std::unordered_map<std::string, Tensor> tensors;
};

}  // namespace spark

// Discard the rejected target suffix before drafting from the new anchor.
// A depth of zero defers the feature projection until drafting resumes.
using Propose = std::function<std::vector<int32_t>(int rejected, int32_t anchor, int depth)>;

class DSpark {
 public:
  using Row = std::vector<float>;
  using Block = std::vector<Row>;
  static constexpr int width = 4096, vocab = 129280, mask = 128799;
  static constexpr int taps = 3, first_layer = 41, window = 128, max_depth = 5;

  // A tentative suffix must not overwrite committed rows while the target verifies it.
  static constexpr int feature_rows = window + max_depth;
  // 1.293 GiB of weights per rank plus KV, work buffers and alignment.
  static constexpr double reserve_gib = 1.31;

  explicit DSpark(const std::string &path);
  void reset();
  // Only accepted target positions enter the cache. features holds a ring of
  // [feature_rows][3][4096] layer-input means, indexed by absolute position.
  void commit(int end, const float *features);
  struct Draft {
    std::vector<int32_t> ids;
    Row confidence;
  };
  // The target supplies the embedding rows and projects the normalized hidden
  // rows with its own vocabulary head. Position zero also predicts a token.
  Draft draft(int anchor, int depth, const Row &anchor_embedding, const Row &mask_embedding,
              const std::function<Row(const Block &)> &head) const;

 private:
  spark::File file_;
  std::array<Block, 3> cache_;
  int end_ = 0;
  Row vector(const std::string &name) const;
  Row mv(const std::string &name, const Row &x, int group = 0, int groups = 1) const;
  Block project_features(int first, int end, const float *features) const;
  static void norm(Row &x, const Row &weight);
  Row key(int layer, const Row &x, int pos) const;
  Block forward(const Block &embeddings, int pos) const;
};

}  // namespace xenithium::arch::deepseek4
