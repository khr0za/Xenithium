// Xenithium · an image tower's blocks from host RAM (block_stream.hpp).
// New in khr0za's fork.
#include "xenithium/arch/common/block_stream.hpp"

#include <algorithm>
#include <stdexcept>
#include <string>

namespace xenithium::arch {

namespace {
constexpr size_t kCopyBytes = size_t{32} << 20;  // one copy at most
}

BlockStream::BlockStream(Fabric &fab, size_t cards, size_t block_bytes, int blocks) : fab_(fab), block_bytes_(block_bytes), rooms_(cards) {
  for (size_t c = 0; c < cards; ++c)
    for (Room &r : rooms_[c]) {
      r.at = static_cast<char *>(fab_.alloc(c, block_bytes));
      if (!r.at) throw std::runtime_error("image tower: out of device memory on card " + std::to_string(c));
    }
  for (int b = 0; b < blocks; ++b) {
    host_.push_back(static_cast<char *>(fab_.alloc_host(block_bytes)));
    if (!host_.back()) throw std::runtime_error("image tower: out of pinned host memory");
  }
}

BlockStream::~BlockStream() {
  for (size_t c = 0; c < rooms_.size(); ++c) {
    fab_.compute(c).wait();
    fab_.copy(c).wait();
    for (const Room &r : rooms_[c]) fab_.release(r.at);
  }
  for (char *p : host_) fab_.release(p);
}

void BlockStream::fetch(size_t card, int block) {
  Room &r = rooms_[card][static_cast<size_t>(block % kRooms)];
  if (r.block == block) return;
  r.read.wait();
  std::vector<l0::Queue::CopyOp> ops;
  for (size_t at = 0; at < block_bytes_; at += kCopyBytes) ops.push_back({r.at + at, host(block) + at, std::min(kCopyBytes, block_bytes_ - at)});
  fab_.copy(card).copy_batch(ops, false);  // after the copy before it
  r.block = block;
}

const char *BlockStream::bring(size_t card, int block) {
  fetch(card, block);
  fab_.copy(card).wait();
  if (block + 1 < static_cast<int>(host_.size())) fetch(card, block + 1);
  return at(card, block);
}

}  // namespace xenithium::arch
