// Xenithium · Muse Glimmer 1.5's vision tower on the cards: 50 pre-norm blocks (hidden 1536, 16 heads of 96) over an image's
// 14 x 14 patches, every 4th block (and the last) attends the whole image, the others windows of 32 x 32 patches; then 2 x 2
// patches folded into the channels, a two-layer adapter and the projection to the text model's width.
//
// The hidden states stay in window order (vision.hpp, PatchOrder) from the first layer to the last. An image of at least two
// slices of kMinSliceRows patches is cut by rows over the cards, as arch::VisionTower does: each card runs its own rows, and
// before the attention the cards copy each other the k / v rows that they need (every row for a whole-image layer, the
// window that a cut divides for the others). The last step runs on the first card, which copies the rows to the others.
//
// The blocks' weights stay in host RAM and come to the cards one after the other (arch::BlockStream).
//
// The rows are the projection's output. The model applies its weightless RMS norm to every gathered embedding, text and
// image rows alike (qwen35::Head::embed_norm), so the tower does not.
// Changed by khr0za. The layers follow munikor's Muse port in Niluthon/Xenithium (pull request 96).
#pragma once

#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include "xenithium/arch/common/block_stream.hpp"
#include "xenithium/arch/common/vision.hpp"
#include "xenithium/arch/muse_glimmer/vision.hpp"
#include "xenithium/rt/fabric.hpp"

namespace xenithium::arch::muse_glimmer {

class Tower final : public ImageTower {
 public:
  // max_patches: the largest image's (scratch sizing).
  Tower(Fabric &fab, const model::Checkpoint &ck, const VisionConfig &vc, int max_patches);
  Tower(const Tower &) = delete;
  Tower &operator=(const Tower &) = delete;
  ~Tower() override;

  static constexpr int kMinSliceRows = 16384;
  // Bytes on each card of `cards` (weights + scratch).
  static size_t bytes_on(const VisionConfig &vc, int max_patches, int cards);

  bool resize(const util::Image &img, int64_t max_pixels, util::Image &out, std::string &err) const override;
  void patchify(std::span<const util::Image> frames, model::VisionInput &out) const override;

  // One image at a time. encode_advance runs whole units: the embedding, a block, the merge.
  [[nodiscard]] bool can_begin(int) const override { return !job_; }
  void encode_begin(const model::VisionInput &in, const std::vector<void *> &dst, uint64_t tag) override;
  [[nodiscard]] bool encode_advance(double budget_ms) override;
  [[nodiscard]] std::vector<Finished> take_finished() override;
  void encode_drop() override;
  [[nodiscard]] int encodes_under_way() const override { return job_ ? 1 : 0; }

 private:
  struct Card;
  struct Job;
  struct Block;
  void load_weights(const model::Checkpoint &ck);
  void alloc_scratch();
  void prepare_linears();
  void *device_alloc(size_t c, size_t bytes);
  void wait_cards();
  Block block_on(size_t i, int layer);
  // Rows [first, last) of `rows_of(card)`: each card copies the part it owns to the other cards' (the engine's peer copies).
  void share_rows(const Job &j, int first, int last);
  void embed(Job &j);
  void block(Job &j, int layer);
  void merge(Job &j);

  Fabric &fab_;
  VisionConfig vc_;
  int max_patches_ = 0;
  std::vector<std::unique_ptr<Card>> cards_;
  std::vector<void *> owned_;
  std::unique_ptr<BlockStream> stream_;
  std::unique_ptr<Job> job_;
  std::vector<Finished> finished_;
};

}  // namespace xenithium::arch::muse_glimmer
