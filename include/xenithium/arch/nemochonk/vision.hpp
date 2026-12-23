// Changed by khr0za.
// Xenithium · image input for nemochonk: Mistral's Pixtral-style encoder (params.json vision_encoder) and the store of
// the images that prompts name.
//
// An image, as mistral-common prepares it: the longer side at most max_side pixels, a grid of w x h tokens of 28 x 28
// pixels that covers it, a cubic resize to that grid, CLIP's mean and deviation. In the prompt: h rows of w [IMG]
// tokens, each row closed by [IMG_BREAK], the last by [IMG_END]. The encoder: one linear layer per 14 x 14 patch, an
// RMS norm, 30 blocks (RMS norm, attention with a 2-D rotary embedding, RMS norm, SwiGLU), an RMS norm, 2 x 2 patches
// merged by a linear layer, two linear layers with a GELU into the text model's width.
//
// VisionTower: the blocks in equal parts on the model's cards, one card after the other, so each weight is held once.
// The rows go from card to card through host memory (one copy per image and card). The blocks' matrices are int8 per
// row, the rest BF16.
//
// ImageStore: every distinct image gets one range of token ids above the vocabulary, for the life of the process, so
// the prefix cache can always continue a chat over its old images. The encoded rows stay in host memory (LRU, only
// images that no request holds leave). A prefill call copies the rows its tokens name into the embedding table's
// window (Model::prefill).
#pragma once

#include <cstddef>
#include <cstdint>
#include <list>
#include <map>
#include <memory>
#include <mutex>
#include <vector>

#include "xenithium/model/config.hpp"
#include "xenithium/server/server.hpp"
#include "xenithium/util/image.hpp"
#include "xenithium/util/sha256.hpp"

namespace xenithium::model {
class Checkpoint;
}
namespace xenithium {
class Fabric;
}

namespace xenithium::arch::nemochonk {

struct VisionConfig {
  bool present = false;
  int hidden = 0, inter = 0, layers = 0, heads = 0, patch = 14, merge = 2, max_side = 0;
  double theta = 10000.0, mm_norm_eps = 1e-5;
  bool gelu_tanh = false;  // the adapter's GELU by its tanh form
  int text_hidden = 0;
  int32_t image_token = -1, break_token = -1, end_token = -1;

  int head_dim() const { return hidden / heads; }
  int patch_dim() const { return 3 * patch * patch; }
  int cell() const { return patch * merge; }  // pixels per token and side
  static VisionConfig parse(const model::ModelConfig &cfg);  // present = false without a vision_encoder
};

struct ImageGrid {
  int w = 0, h = 0;  // merged tokens
  int cells() const { return w * h; }
  int ids() const { return (w + 1) * h; }  // with the break and end tokens
};
ImageGrid image_grid(const VisionConfig &vc, int width, int height, int64_t max_pixels);
int max_patches(const VisionConfig &vc, int64_t max_pixels);  // of any image under the cap
// The image resized to its grid and cut into patches: bf16 [h merge][w merge][patch_dim], rows of patches in raster order, each [C][P][P].
std::vector<uint16_t> image_patches(const VisionConfig &vc, const util::Image &img, ImageGrid g);

class VisionTower {
 public:
  VisionTower(Fabric &fab, const model::Checkpoint &ck, const VisionConfig &vc, int max_patches, int threads);
  VisionTower(const VisionTower &) = delete;
  VisionTower &operator=(const VisionTower &) = delete;
  ~VisionTower();

  // The most bytes the tower takes on one of `cards` cards.
  static size_t card_bytes(const VisionConfig &vc, int cards, int max_patches);

  // One image at a time, in units (the patch embedding, each block, the merger), so that decode steps can run between them.
  void begin(const std::vector<uint16_t> &patches, ImageGrid g);
  bool step();  // runs the next unit to its end; true: it was the last one
  std::vector<uint16_t> take();  // the image's rows, bf16 [cells][text_hidden]

 private:
  struct Card;
  struct Block;
  void run_block(Card &C, const Block &B);

  Fabric &fab_;
  VisionConfig vc_;
  int max_patches_ = 0;
  std::vector<std::unique_ptr<Card>> cards_;
  void *stage_ = nullptr;  // host USM: the patches, the rows between two cards, the finished rows
  ImageGrid grid_;
  int unit_ = -1;
};

class ImageStore final : public server::MediaHook {
 public:
  ImageStore(std::unique_ptr<VisionTower> tower, const VisionConfig &vc, int64_t vocab, int64_t max_pixels, size_t host_bytes);
  ~ImageStore() override;

  // Any thread (server::MediaHook).
  bool add_image(const util::Image &img, const util::ImageHostMs &host, Tokens &out, int &status, std::string &err) override;
  void remember_image(const util::Sha256::Digest &url_hash, const Tokens &image) override;
  bool known_image(const util::Sha256::Digest &url_hash, Tokens &out) override;
  int32_t image_token() const override { return vc_.image_token; }
  int64_t max_pixels() const override { return max_pixels_; }
  int32_t pad_token(int64_t id) const override;
  std::optional<Stats> stats() const override;
  void content_ids(const int32_t *tokens, int64_t n, int32_t *out) const;  // core::StepModel::content_ids

  // The engine's thread. begin: whether tokens[0, n) name images that are not encoded; advance: about budget_ms of
  // that work (<= 0: all of it), true once none is left; abort: the rest is dropped.
  bool begin(const int32_t *tokens, int n);
  bool advance(double budget_ms);
  void abort();
  // Maps ids for the embedding table: a break or an end to its token, a cell to vocab + i with its row written to
  // window[i][text_hidden] (i = the token's index in the call). Encodes what is missing. False when no id was an image's.
  bool map(const int32_t *tokens, int n, int32_t *out, uint16_t *window);

 private:
  struct Entry {
    int64_t base = 0;  // ids [base, base + grid.ids())
    ImageGrid grid;
    util::Sha256::Digest content{};  // of the pixels and the grid
    int refs = 0;
    std::vector<uint16_t> patches;  // until encoded
    std::vector<uint16_t> rows;     // [cells][text_hidden], once encoded
    std::list<Entry *>::iterator lru{};  // in lru_ while rows are held
  };
  Entry *find(int64_t id) const;  // under mu_
  void release(Entry *e);
  void hold(Entry *e, Tokens &out);  // under mu_

  std::unique_ptr<VisionTower> tower_;
  VisionConfig vc_;
  int64_t vocab_, max_pixels_, next_base_;
  size_t host_bytes_, held_bytes_ = 0;
  mutable std::mutex mu_;
  std::map<util::Sha256::Digest, std::unique_ptr<Entry>> by_content_;  // entries are never erased
  std::map<util::Sha256::Digest, Entry *> by_url_;                     // the client's data: URL
  std::map<int64_t, Entry *> by_base_;
  std::list<Entry *> lru_;  // least recently used first
  Stats stats_;
  std::vector<Entry *> queue_;  // the engine's thread: images to encode, each with a reference; the first may be in the tower
  bool in_tower_ = false;
  double image_ms_ = 0;
};

}  // namespace xenithium::arch::nemochonk
