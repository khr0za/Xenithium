// DeepSeek-V4.1-Flash-1017's DFlash-format DSpark sidecar, host reference.
#pragma once

#include <array>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace xenithium::arch::deepseek41 {

class DSpark {
 public:
  using Row = std::vector<float>;
  using Block = std::vector<Row>;
  static constexpr int width = 5120, vocab = 129280, mask = 128799;
  static constexpr int taps = 3, first_layer = 37, window = 128, max_depth = 5;

  // Even if lookup drafting defers commit, a rejected suffix or 16-node Markov
  // tree cannot overwrite the oldest target feature still needed by the next draft.
  static constexpr int feature_rows = window + 16;

  explicit DSpark(const std::string &path);
  void reset();
  // Only accepted target positions enter the cache. features holds a ring of
  // [feature_rows][3][5120] layer-input means, indexed by absolute position.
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
  struct Tensor {
    const uint8_t *data;
    uint32_t type;
    int rows, cols;
  };
  std::shared_ptr<const uint8_t> file_;
  std::unordered_map<std::string, Tensor> tensors_;
  std::array<Block, 3> cache_;
  int end_ = 0;
  Row vector(const std::string &name) const;
  Row mv(const std::string &name, const Row &x, int group = 0, int groups = 1) const;
  Block project_features(int first, int end, const float *features) const;
  static void norm(Row &x, const Row &weight);
  Row key(int layer, const Row &x, int pos) const;
  Block forward(const Block &embeddings, int pos) const;
};

}  // namespace xenithium::arch::deepseek41
