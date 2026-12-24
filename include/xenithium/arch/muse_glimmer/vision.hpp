// Xenithium · Muse Glimmer 1.5's image input on the host: the tower's configuration, the image processor's sizes, and the
// per-patch tables. The device side is vision_tower.hpp.
// Changed by khr0za. The configuration and the tables come from munikor's Muse port in Niluthon/Xenithium (pull request 96).
#pragma once

#include <cstdint>
#include <span>
#include <string>
#include <vector>

#include "xenithium/model/config.hpp"
#include "xenithium/model/vision.hpp"
#include "xenithium/util/image.hpp"

namespace xenithium::arch::muse_glimmer {

// config.json `vision_config` and its siblings at the top level.
struct VisionConfig {
  bool present = false;
  int layers = 0, hidden = 0, heads = 0, inter = 0;
  int patch = 0, temporal = 0, merge = 0;
  int side = 0;  // the learned position table: side x side; also the patches per side of an attention window
  double eps = 0, rope_theta = 0;
  std::vector<bool> full;  // per layer: every patch attends the whole image (false: its window)
  int merged = 0, projector = 0;  // out_hidden_size, projector_hidden_size
  int text_hidden = 0;            // the rows' width
  int image_token = -1;

  int head_dim() const { return hidden / heads; }
  int patch_dim() const { return temporal * 3 * patch * patch; }
  int cell() const { return patch * merge; }  // pixels per side of an image token
  // present = false without a vision_config of this model. Throws on a tower that this code does not run.
  static VisionConfig parse(const model::ModelConfig &mc);
  // What the image store reads: patch, merge, the rows' width, the image token. No video token: videos are refused.
  model::VisionConfig store_config() const;
};

inline constexpr int kMaxImageTokens = 4096;  // processor_config.json max_image_tokens

// The image processor's size: the grid of whole cells next to the image's own (scaled to max_tokens if it is larger)
// whose aspect ratio is closest to the image's.
void smart_resize(int height, int width, int cell, int max_tokens, int &out_h, int &out_w);

// The order of an image's patches in the tower: window by window (rows of windows, then columns), row by row inside a
// window. The hidden states keep this order through every layer.
struct PatchOrder {
  std::vector<int32_t> source;   // [n] slot -> patch (row x gw + column)
  std::vector<int32_t> slot;     // [n] patch -> slot
  std::vector<int32_t> windows;  // first slot of each window, then n
};
PatchOrder patch_order(int gh, int gw, int window);

// One resized image -> bf16 patches [n][time][RGB][y][x] in the tower's order (the image repeated in time).
void patchify(const VisionConfig &vc, const util::Image &img, model::VisionInput &out, util::Workers &workers = util::media_workers());

// The tables of a grid, in the tower's order.
struct PatchTables {
  std::vector<int32_t> pos_idx;  // [n][4] rows of the position table
  std::vector<float> pos_w;      // [n][4] their weights
  std::vector<float> cos, sin;   // [n][head_dim / 2]: head_dim / 4 column frequencies, then the row ones
  std::vector<int32_t> merge;    // [n / merge^2][merge^2] the slots of an image token's patches
};
PatchTables patch_tables(const VisionConfig &vc, int gh, int gw, const PatchOrder &order);

}  // namespace xenithium::arch::muse_glimmer
