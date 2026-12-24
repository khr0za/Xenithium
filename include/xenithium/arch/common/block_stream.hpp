// Xenithium · the blocks of an image tower, kept in pinned host RAM and brought to the cards one after the other.
//
// A tower's weights are needed only while an image is encoded, and on the cards they take the place of KV (Muse Glimmer 1.5:
// 3.7 GB per card, 130,000 tokens of context). Each card has room for kRooms blocks: while it computes one, its copy engine
// brings the next.
// New in khr0za's fork.
#pragma once

#include <array>
#include <cstddef>
#include <memory>
#include <vector>

#include <sycl/sycl.hpp>

#include "xenithium/rt/fabric.hpp"

namespace xenithium::arch {

class BlockStream {
 public:
  static constexpr int kRooms = 3;  // one computing, one ready, one arriving

  // Rooms on the first `cards` cards; `blocks` blocks of `block_bytes` each.
  BlockStream(Fabric &fab, size_t cards, size_t block_bytes, int blocks);
  BlockStream(const BlockStream &) = delete;
  BlockStream &operator=(const BlockStream &) = delete;
  ~BlockStream();

  static size_t bytes_on_card(size_t block_bytes) { return kRooms * (block_bytes + 4096); }

  // The host copy of a block: the load writes it.
  [[nodiscard]] char *host(int block) { return host_.at(static_cast<size_t>(block)); }
  // The block on the card, all there when the call returns; the copy of the block after it starts. A card takes its blocks in
  // order, one image at a time.
  const char *bring(size_t card, int block);
  // A block that `bring` returned last.
  [[nodiscard]] const char *at(size_t card, int block) const { return room(card, block).at; }
  // `last`: the last kernel on the card that reads the block. Its room takes another block after that.
  void done(size_t card, int block, sycl::event last) { rooms_[card][static_cast<size_t>(block % kRooms)].read = std::move(last); }

 private:
  struct Room {
    char *at = nullptr;
    int block = -1;
    sycl::event read;
  };
  [[nodiscard]] const Room &room(size_t card, int block) const { return rooms_[card][static_cast<size_t>(block % kRooms)]; }
  void fetch(size_t card, int block);

  Fabric &fab_;
  size_t block_bytes_;
  std::vector<std::array<Room, kRooms>> rooms_;
  std::vector<char *> host_;
};

// Gives the tensors of a block their places in its bytes, one after the other.
class BlockPlaces {
 public:
  size_t take(size_t bytes) {
    const size_t at = bytes_;
    bytes_ = (bytes_ + bytes + 63) / 64 * 64;
    return at;
  }
  [[nodiscard]] size_t bytes() const { return bytes_; }

 private:
  size_t bytes_ = 0;
};

}  // namespace xenithium::arch
