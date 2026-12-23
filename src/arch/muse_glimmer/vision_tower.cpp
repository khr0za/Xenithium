// Xenithium · Muse Glimmer 1.5's vision tower on the cards (vision_tower.hpp).
// Changed by khr0za. The layers follow munikor's Muse port in Niluthon/Xenithium (pull request 96).
#include "xenithium/arch/muse_glimmer/vision_tower.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <exception>
#include <stdexcept>
#include <thread>
#include <utility>

#include "xenithium/kernels/encoder/vit.hpp"
#include "xenithium/kernels/pack.hpp"

namespace xenithium::arch::muse_glimmer {

namespace k = xenithium::kernels;
using bf16 = k::vit_bf16;

namespace {

using Clock = std::chrono::steady_clock;
double ms_since(Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); }

constexpr int kSliceAlign = 16;  // a cut between the cards at a multiple of these rows
constexpr size_t kAllocSlack = 4096;
constexpr size_t kCopyBytes = size_t{32} << 20;  // one copy of a block's bytes at most

struct Linears {
  k::VitLinearShape embed, qkv, proj, fc1, fc2;       // rows = patches
  k::VitLinearShape adapter1, adapter2, projection;   // rows = image tokens
};
Linears linears_of(const VisionConfig &v) {
  const int H = v.hidden, I = v.inter, P = v.projector, D = v.patch_dim();
  return {.embed = {.n = H, .k = D, .lda = D, .ldo = H},
          .qkv = {.n = H, .k = H, .lda = H, .ldo = 3 * H, .bias = true},
          .proj = {.n = H, .k = H, .lda = H, .ldo = H, .bias = true, .residual = true},
          .fc1 = {.n = I, .k = H, .lda = H, .ldo = I, .act = k::VitAct::gelu_erf, .bias = true},
          .fc2 = {.n = H, .k = I, .lda = I, .ldo = H, .bias = true, .residual = true},
          .adapter1 = {.n = P, .k = v.merged, .lda = v.merged, .ldo = P, .act = k::VitAct::gelu_erf},
          .adapter2 = {.n = P, .k = P, .lda = P, .ldo = P, .act = k::VitAct::gelu_erf},
          .projection = {.n = v.text_hidden, .k = P, .lda = P, .ldo = v.text_hidden}};
}

int cards_for(int patches, int cards) { return patches >= cards * Tower::kMinSliceRows ? cards : 1; }

// The most rows one card runs over every image of up to max_patches patches.
int slice_rows_max(int max_patches, int cards) {
  if (cards == 1) return max_patches;
  const int whole = std::min(max_patches, cards * Tower::kMinSliceRows - 1);
  return std::max(whole, max_patches / cards + 2 * kSliceAlign);
}

// The buffers of one card: rows = its slice's, patches = the image's.
struct Sizes {
  size_t hidden = 0;   // [rows][hidden]: x twice, the norm's output, q, the attention's output
  size_t kv = 0;       // [patches][2 x hidden]
  size_t mlp = 0;      // [rows][max(inter, 3 x hidden)]
  size_t patches = 0;  // [rows][patch_dim]
  size_t rope = 0;     // each of cos / sin
  size_t pos = 0;      // each of the table's rows and weights: [rows][4]
  size_t slots = 0;    // [patches] int32
  size_t merged = 0, adapter = 0;  // [tokens][merged]; each of two [tokens][projector]
  [[nodiscard]] size_t total() const { return 5 * hidden + kv + mlp + patches + 2 * rope + 2 * pos + slots + merged + 2 * adapter + 18 * kAllocSlack; }
};
Sizes sizes_of(const VisionConfig &v, int max_patches, int cards) {
  const size_t r = static_cast<size_t>(slice_rows_max(max_patches, cards)), n = static_cast<size_t>(max_patches), H = static_cast<size_t>(v.hidden);
  const size_t tokens = n / static_cast<size_t>(v.merge * v.merge);
  return {.hidden = r * H * 2,
          .kv = n * 2 * H * 2,
          .mlp = r * static_cast<size_t>(std::max(v.inter, 3 * v.hidden)) * 2,
          .patches = r * static_cast<size_t>(v.patch_dim()) * 2,
          .rope = r * static_cast<size_t>(v.head_dim() / 2) * 4,
          .pos = r * 4 * 4,
          .slots = n * 4,
          .merged = tokens * static_cast<size_t>(v.merged) * 2,
          .adapter = tokens * static_cast<size_t>(v.projector) * 2};
}

// Where a block's tensors are in its bytes.
struct BlockLayout {
  std::array<size_t, 4> norms;  // fp32 [hidden]: norm 1's gain and bias, norm 2's
  std::array<size_t, 4> attn_w, attn_b;  // q, k, v, proj
  size_t fc1_w, fc1_b, fc2_w, fc2_b;
  size_t bytes = 0;
};
BlockLayout block_layout(const VisionConfig &v) {
  BlockLayout b{};
  const auto take = [&](size_t bytes) { return std::exchange(b.bytes, (b.bytes + bytes + 63) / 64 * 64); };
  const size_t H = static_cast<size_t>(v.hidden), I = static_cast<size_t>(v.inter);
  for (size_t &at : b.norms) at = take(H * 4);
  for (size_t &at : b.attn_w) at = take(H * H * 2);
  for (size_t &at : b.attn_b) at = take(H * 2);
  b.fc1_w = take(I * H * 2), b.fc1_b = take(I * 2), b.fc2_w = take(H * I * 2), b.fc2_b = take(H * 2);
  return b;
}

size_t weight_bytes(const VisionConfig &v) {
  const size_t H = static_cast<size_t>(v.hidden), P = static_cast<size_t>(v.projector), L = static_cast<size_t>(std::min(v.layers, Tower::kBlocksOnCard));
  const size_t ends = (H * static_cast<size_t>(v.patch_dim()) + static_cast<size_t>(v.side) * v.side * H) * 2 + 4 * H * 4;
  const size_t projector = (P * static_cast<size_t>(v.merged) + P * P + static_cast<size_t>(v.text_hidden) * P) * 2;
  return block_layout(v).bytes * L + ends + projector + (L + 9) * kAllocSlack;
}

// x[r] = bf16(x[r] + bf16(sum over 4 taps of table[idx[r][t]] x w[r][t]))
sycl::event add_positions(sycl::queue &q, int rows, int H, const bf16 *table, const int32_t *idx, const float *w, bf16 *x) {
  return q.parallel_for(sycl::range<2>(static_cast<size_t>(rows), static_cast<size_t>(H)), [=](sycl::id<2> id) {
    const size_t r = id[0], d = id[1], h = static_cast<size_t>(H);
    float s = 0;
    for (size_t t = 0; t < 4; ++t) s += static_cast<float>(table[static_cast<size_t>(idx[r * 4 + t]) * h + d]) * w[r * 4 + t];
    x[r * h + d] = bf16(static_cast<float>(x[r * h + d]) + static_cast<float>(bf16(s)));
  });
}

// out[token][channel x group + place] = x[slots[token x group + place]][channel]
sycl::event fold_patches(sycl::queue &q, int tokens, int H, int group, const int32_t *slots, const bf16 *x, bf16 *out) {
  const size_t h = static_cast<size_t>(H), g = static_cast<size_t>(group);
  return q.parallel_for(sycl::range<2>(static_cast<size_t>(tokens), h * g), [=](sycl::id<2> id) {
    const size_t t = id[0], at = id[1];
    out[t * h * g + at] = x[static_cast<size_t>(slots[t * g + at % g]) * h + at / g];
  });
}

}  // namespace

struct Tower::Block {
  const float *n1g, *n1b, *n2g, *n2b;
  std::array<const bf16 *, 4> attn_w, attn_b;  // q, k, v, proj
  const bf16 *fc1_w, *fc1_b, *fc2_w, *fc2_b;
};

struct Tower::Card {
  bf16 *patch_w = nullptr, *pos_table = nullptr;
  float *pre_g = nullptr, *pre_b = nullptr, *post_g = nullptr, *post_b = nullptr;
  struct Room {  // one block's
    char *at = nullptr;
    int layer = -1;     // the block in it; -1 = none
    sycl::event read;   // the last kernel that reads it
  };
  std::array<Room, kBlocksOnCard> rooms;
  bf16 *adapter1 = nullptr, *adapter2 = nullptr, *projection = nullptr;

  bf16 *x[2] = {}, *xn = nullptr, *q = nullptr, *o = nullptr, *kv = nullptr, *mlp = nullptr, *patches = nullptr, *merged = nullptr, *a[2] = {};
  float *cos = nullptr, *sin = nullptr, *pos_w = nullptr, *scale = nullptr;
  int32_t *pos_idx = nullptr, *slots = nullptr;
};

struct Tower::Job {
  const model::VisionInput *in = nullptr;
  std::vector<void *> dst;
  uint64_t tag = 0;
  PatchOrder order;
  PatchTables tables;
  std::vector<int> cut;  // card i runs rows [cut[i], cut[i + 1])
  int next = -1;         // -1 the embedding, then the blocks, then the merge
  EncodeTimes times{};
  double built0_ms = 0;
  [[nodiscard]] size_t used() const { return cut.size() - 1; }
  [[nodiscard]] int rows(size_t i) const { return cut[i + 1] - cut[i]; }
};

size_t Tower::bytes_on(const VisionConfig &vc, int max_patches, int cards) { return weight_bytes(vc) + sizes_of(vc, max_patches, cards).total(); }

Tower::Tower(Fabric &fab, const model::Checkpoint &ck, const VisionConfig &vc, int max_patches) : fab_(fab), vc_(vc), max_patches_(max_patches) {
  for (size_t c = 0; c < fab.size(); ++c) cards_.push_back(std::make_unique<Card>());
  load_weights(ck);
  alloc_scratch();
  prepare_linears();
}

Tower::~Tower() {
  wait_cards();
  for (size_t c = 0; c < cards_.size(); ++c) fab_.copy(c).wait();
  for (void *p : owned_) fab_.release(p);
}

void *Tower::device_alloc(size_t c, size_t bytes) {
  void *p = fab_.alloc(c, bytes);
  if (!p) throw std::runtime_error("muse vision tower: out of device memory on card " + std::to_string(c));
  owned_.push_back(p);
  return p;
}

void Tower::wait_cards() {
  for (size_t c = 0; c < cards_.size(); ++c) fab_.compute(c).wait();
}

void Tower::load_weights(const model::Checkpoint &ck) {
  const int64_t H = vc_.hidden, I = vc_.inter, P = vc_.projector;
  std::vector<uint16_t> raw;
  std::vector<float> wide;
  const auto to_cards = [&](const void *host, size_t bytes, auto &&put) {
    for (size_t c = 0; c < cards_.size(); ++c) {
      void *p = device_alloc(c, bytes);
      fab_.compute(c).memcpy(p, host, bytes);
      put(*cards_[c], p);
    }
    wait_cards();
  };
  const auto matrix = [&](const std::string &name, int64_t n, auto &&put) {
    read_tower_tensor(ck, name, raw, n);
    to_cards(raw.data(), raw.size() * 2, [&](Card &C, void *p) { put(C) = static_cast<bf16 *>(p); });
  };
  const auto norm = [&](const std::string &name, auto &&put) {  // the norm kernel reads fp32
    read_tower_tensor(ck, name, raw, H);
    wide.resize(raw.size());
    std::ranges::transform(raw, wide.begin(), [](uint16_t b) { return k::bf16_value(b); });
    to_cards(wide.data(), wide.size() * 4, [&](Card &C, void *p) { put(C) = static_cast<float *>(p); });
  };
  const std::string T = "model.vision_tower.";
  matrix(T + "patch_embedder.patch_embedding.weight", H * vc_.patch_dim(), [](Card &C) -> bf16 *& { return C.patch_w; });
  matrix(T + "patch_embedder.position_embedding_table.weight", int64_t{vc_.side} * vc_.side * H, [](Card &C) -> bf16 *& { return C.pos_table; });
  norm(T + "ln_pre.weight", [](Card &C) -> float *& { return C.pre_g; });
  norm(T + "ln_pre.bias", [](Card &C) -> float *& { return C.pre_b; });
  norm(T + "ln_post.weight", [](Card &C) -> float *& { return C.post_g; });
  norm(T + "ln_post.bias", [](Card &C) -> float *& { return C.post_b; });
  const BlockLayout at = block_layout(vc_);
  for (size_t c = 0; c < cards_.size(); ++c)
    for (auto &room : cards_[c]->rooms) room.at = static_cast<char *>(device_alloc(c, at.bytes));
  for (size_t l = 0; l < static_cast<size_t>(vc_.layers); ++l) {
    const std::string L = T + "layers." + std::to_string(l) + ".";
    auto *to = static_cast<char *>(fab_.alloc_host(at.bytes));
    if (!to) throw std::runtime_error("muse vision tower: out of pinned host memory");
    owned_.push_back(to);
    host_blocks_.push_back(to);
    const auto words = [&](const std::string &name, int64_t n, size_t where) {
      read_tower_tensor(ck, L + name, raw, n);
      std::memcpy(to + where, raw.data(), raw.size() * 2);
    };
    size_t k_norm = 0;
    for (const char *name : {"norm1.weight", "norm1.bias", "norm2.weight", "norm2.bias"}) {
      read_tower_tensor(ck, L + name, raw, H);
      std::ranges::transform(raw, reinterpret_cast<float *>(to + at.norms[k_norm++]), [](uint16_t b) { return k::bf16_value(b); });
    }
    size_t k_attn = 0;
    for (const char *name : {"attn.q_proj.", "attn.k_proj.", "attn.v_proj.", "attn.proj."}) {
      words(std::string(name) + "weight", H * H, at.attn_w[k_attn]);
      words(std::string(name) + "bias", H, at.attn_b[k_attn++]);
    }
    words("mlp.fc1.weight", I * H, at.fc1_w), words("mlp.fc1.bias", I, at.fc1_b);
    words("mlp.fc2.weight", H * I, at.fc2_w), words("mlp.fc2.bias", H, at.fc2_b);
  }
  matrix("model.vision_adapter.fc1.weight", P * vc_.merged, [](Card &C) -> bf16 *& { return C.adapter1; });
  matrix("model.vision_adapter.fc2.weight", P * P, [](Card &C) -> bf16 *& { return C.adapter2; });
  matrix("model.vision_projection.weight", int64_t{vc_.text_hidden} * P, [](Card &C) -> bf16 *& { return C.projection; });
}

void Tower::bring_block(size_t i, int layer) {
  Card::Room &room = cards_[i]->rooms[static_cast<size_t>(layer % kBlocksOnCard)];
  if (room.layer == layer) return;
  room.read.wait();
  const size_t bytes = block_layout(vc_).bytes;
  std::vector<l0::Queue::CopyOp> ops;
  for (size_t at = 0; at < bytes; at += kCopyBytes) ops.push_back({room.at + at, host_blocks_[static_cast<size_t>(layer)] + at, std::min(kCopyBytes, bytes - at)});
  fab_.copy(i).copy_batch(ops, false);  // (waits for the copy before it)
  room.layer = layer;
}

Tower::Block Tower::block_on(size_t i, int layer) {
  bring_block(i, layer);
  fab_.copy(i).wait();
  if (layer + 1 < vc_.layers) bring_block(i, layer + 1);
  const BlockLayout at = block_layout(vc_);
  const char *w = cards_[i]->rooms[static_cast<size_t>(layer % kBlocksOnCard)].at;
  const auto norm = [&](size_t k) { return reinterpret_cast<const float *>(w + at.norms[k]); };
  const auto words = [&](size_t where) { return reinterpret_cast<const bf16 *>(w + where); };
  Block b{.n1g = norm(0), .n1b = norm(1), .n2g = norm(2), .n2b = norm(3), .attn_w = {}, .attn_b = {},
          .fc1_w = words(at.fc1_w), .fc1_b = words(at.fc1_b), .fc2_w = words(at.fc2_w), .fc2_b = words(at.fc2_b)};
  for (size_t k = 0; k < 4; ++k) b.attn_w[k] = words(at.attn_w[k]), b.attn_b[k] = words(at.attn_b[k]);
  return b;
}

void Tower::alloc_scratch() {
  const Sizes s = sizes_of(vc_, max_patches_, static_cast<int>(cards_.size()));
  const float scale = 1.0f / std::sqrt(static_cast<float>(vc_.head_dim()));
  for (size_t c = 0; c < cards_.size(); ++c) {
    Card &C = *cards_[c];
    const auto words = [&](size_t bytes) { return static_cast<bf16 *>(device_alloc(c, bytes)); };
    const auto floats = [&](size_t bytes) { return static_cast<float *>(device_alloc(c, bytes)); };
    const auto ints = [&](size_t bytes) { return static_cast<int32_t *>(device_alloc(c, bytes)); };
    C.x[0] = words(s.hidden), C.x[1] = words(s.hidden), C.xn = words(s.hidden), C.q = words(s.hidden), C.o = words(s.hidden);
    C.kv = words(s.kv), C.mlp = words(s.mlp), C.patches = words(s.patches);
    C.cos = floats(s.rope), C.sin = floats(s.rope), C.pos_w = floats(s.pos), C.pos_idx = ints(s.pos), C.slots = ints(s.slots);
    C.merged = words(s.merged), C.a[0] = words(s.adapter), C.a[1] = words(s.adapter);
    C.scale = floats(kAllocSlack);
    fab_.compute(c).memcpy(C.scale, &scale, sizeof scale).wait();
  }
  if (cards_.size() > 1)  // the other cards copy their rows into these
    for (size_t c = 0; c < cards_.size(); ++c) fab_.ready_for_peer_copies(c, cards_[c]->kv);
}

// oneDNN's kernels for every row count an image can give, made at load (as VisionTower::prepare_linears).
void Tower::prepare_linears() {
  const Linears L = linears_of(vc_);
  const std::array trunk{L.embed, L.qkv, L.proj, L.fc1, L.fc2};
  const std::array merger{L.adapter1, L.adapter2, L.projection};
  const auto t0 = Clock::now();
  std::vector<std::exception_ptr> errors(cards_.size());
  {
    std::vector<std::jthread> threads;
    for (size_t c = 0; c < cards_.size(); ++c)
      threads.emplace_back([&, c] {
        try {
          k::vit_linear_prepare(fab_.compute(c), trunk, slice_rows_max(max_patches_, static_cast<int>(cards_.size())));
          if (c == 0) k::vit_linear_prepare(fab_.compute(c), merger, max_patches_ / (vc_.merge * vc_.merge));
        } catch (...) {
          errors[c] = std::current_exception();
        }
      });
  }
  for (const std::exception_ptr &e : errors)
    if (e) std::rethrow_exception(e);
  std::fprintf(stderr, "vision: oneDNN kernels of the Muse tower's linears made in %.0f ms\n", ms_since(t0));
}

bool Tower::resize(const util::Image &img, int64_t max_pixels, util::Image &out, std::string &err) const {
  const int cell = vc_.cell();
  const int tokens = static_cast<int>(std::clamp<int64_t>(max_pixels / (int64_t{cell} * cell), 1, kMaxImageTokens));
  if (img.w < 1 || img.h < 1) return err = "the image is empty", false;
  int h = 0, w = 0;
  smart_resize(img.h, img.w, cell, tokens, h, w);
  model::resize_u8(img, w, h, model::ResizeFilter::lanczos, out);
  return true;
}

void Tower::patchify(std::span<const util::Image> frames, model::VisionInput &out) const { muse_glimmer::patchify(vc_, frames[0], out); }

void Tower::encode_begin(const model::VisionInput &in, const std::vector<void *> &dst, uint64_t tag) {
  if (job_) throw std::logic_error("muse vision tower: an encode is under way");
  const int n = in.patches_n(), used = cards_for(n, static_cast<int>(cards_.size()));
  if (n < 1 || n > max_patches_) throw std::invalid_argument("muse vision tower: " + std::to_string(n) + " patches (at most " + std::to_string(max_patches_) + ")");
  auto j = std::make_unique<Job>();
  j->in = &in, j->dst = dst, j->tag = tag;
  j->order = patch_order(in.gh, in.gw, vc_.side);
  j->tables = patch_tables(vc_, in.gh, in.gw, j->order);
  for (int i = 0; i < used; ++i) j->cut.push_back(static_cast<int>(int64_t{n} * i / used / kSliceAlign * kSliceAlign));
  j->cut.push_back(n);
  j->times.cards = used;
  j->built0_ms = k::vit_build_totals().ms;
  job_ = std::move(j);
}

bool Tower::encode_advance(double budget_ms) {
  if (!job_) throw std::logic_error("muse vision tower: encode_advance without an encode under way");
  const auto t0 = Clock::now();
  Job &j = *job_;
  ++j.times.parts;
  for (;;) {
    const auto unit_t0 = Clock::now();
    if (j.next < 0) embed(j);
    else if (j.next < vc_.layers) block(j, j.next);
    else merge(j);
    if (++j.next > vc_.layers) break;
    if (budget_ms <= 0) continue;
    wait_cards();  // a part ends with the cards idle, and the unit's time says whether another one fits
    if (ms_since(t0) + ms_since(unit_t0) > budget_ms) {
      j.times.total_ms += ms_since(t0);
      return false;
    }
  }
  j.times.total_ms += ms_since(t0);
  j.times.build_ms = k::vit_build_totals().ms - j.built0_ms;
  finished_.push_back({.tag = j.tag, .times = j.times});
  job_.reset();
  return true;
}

std::vector<ImageTower::Finished> Tower::take_finished() { return std::exchange(finished_, {}); }

void Tower::encode_drop() {
  if (!job_) return;
  wait_cards();
  job_.reset();
}

void Tower::share_rows(const Job &j, int first, int last) {
  const size_t row_words = static_cast<size_t>(2) * vc_.hidden, n = j.used();
  wait_cards();
  const auto t0 = Clock::now();
  for (size_t i = 0; i < n; ++i) {
    const int a = std::max(first, j.cut[i]), b = std::min(last, j.cut[i + 1]);
    if (a >= b) continue;
    const size_t at = static_cast<size_t>(a) * row_words, bytes = static_cast<size_t>(b - a) * row_words * 2;
    for (size_t d = 1; d < n; ++d) fab_.compute(i).memcpy(cards_[(i + d) % n]->kv + at, cards_[i]->kv + at, bytes);
  }
  wait_cards();
  job_->times.exchange_ms += ms_since(t0);
}

void Tower::embed(Job &j) {
  const size_t half = static_cast<size_t>(vc_.head_dim() / 2), pd = static_cast<size_t>(vc_.patch_dim());
  for (size_t i = 0; i < j.used(); ++i) {
    Card &C = *cards_[i];
    sycl::queue &q = fab_.compute(i);
    const size_t at = static_cast<size_t>(j.cut[i]), rows = static_cast<size_t>(j.rows(i));
    q.memcpy(C.patches, j.in->patches.data() + at * pd, rows * pd * 2);
    q.memcpy(C.pos_idx, j.tables.pos_idx.data() + at * 4, rows * 4 * 4);
    q.memcpy(C.pos_w, j.tables.pos_w.data() + at * 4, rows * 4 * 4);
    q.memcpy(C.cos, j.tables.cos.data() + at * half, rows * half * 4);
    q.memcpy(C.sin, j.tables.sin.data() + at * half, rows * half * 4);
    if (i == 0) q.memcpy(C.slots, j.tables.merge.data(), j.tables.merge.size() * 4);
    k::vit_linear(q, j.rows(i), linears_of(vc_).embed, C.patches, C.patch_w, nullptr, nullptr, C.x[1]);
    add_positions(q, j.rows(i), vc_.hidden, C.pos_table, C.pos_idx, C.pos_w, C.x[1]);
    k::vit_layer_norm(q, j.rows(i), vc_.hidden, C.x[1], C.pre_g, C.pre_b, static_cast<float>(vc_.eps), C.x[0]);
  }
}

void Tower::block(Job &j, int layer) {
  const Linears L = linears_of(vc_);
  const int H = vc_.hidden, heads = vc_.heads, hd = vc_.head_dim(), n = j.in->patches_n();
  const float eps = static_cast<float>(vc_.eps);
  const size_t h = static_cast<size_t>(H);
  std::vector<Block> blocks;
  for (size_t i = 0; i < j.used(); ++i) blocks.push_back(block_on(i, layer));
  for (size_t i = 0; i < j.used(); ++i) {
    Card &C = *cards_[i];
    sycl::queue &q = fab_.compute(i);
    const Block &B = blocks[i];
    k::vit_layer_norm(q, j.rows(i), H, C.x[0], B.n1g, B.n1b, eps, C.xn);
    for (size_t p = 0; p < 3; ++p) k::vit_linear(q, j.rows(i), L.qkv, C.xn, B.attn_w[p], B.attn_b[p], nullptr, C.mlp + p * h);
    k::vit_rope(q, j.rows(i), heads, hd, C.cos, C.sin, {.data = C.mlp, .row_words = 3 * H}, {.data = C.q, .row_words = H},
                {.data = C.kv + static_cast<size_t>(j.cut[i]) * 2 * h, .row_words = 2 * H});
  }
  const std::vector<int32_t> whole{0, n};
  const std::vector<int32_t> &windows = vc_.full[static_cast<size_t>(layer)] ? whole : j.order.windows;
  for (size_t w = 0; w + 1 < windows.size(); ++w)
    for (size_t i = 1; i < j.used(); ++i)
      if (windows[w] < j.cut[i] && j.cut[i] < windows[w + 1]) {  // a cut divides it
        share_rows(j, windows[w], windows[w + 1]);
        break;
      }
  for (size_t i = 0; i < j.used(); ++i) {
    Card &C = *cards_[i];
    sycl::queue &q = fab_.compute(i);
    const Block &B = blocks[i];
    for (size_t w = 0; w + 1 < windows.size(); ++w) {
      const int a = std::max(windows[w], j.cut[i]), b = std::min(windows[w + 1], j.cut[i + 1]);
      if (a >= b) continue;
      const size_t own = static_cast<size_t>(a - j.cut[i]) * h;
      k::vit_attention(q, b - a, windows[w + 1] - windows[w], heads, hd, {.data = C.q + own, .row_words = H},
                       {.data = C.kv + static_cast<size_t>(windows[w]) * 2 * h, .row_words = 2 * H}, C.scale, C.o + own);
    }
    k::vit_linear(q, j.rows(i), L.proj, C.o, B.attn_w[3], B.attn_b[3], C.x[0], C.x[1]);
    k::vit_layer_norm(q, j.rows(i), H, C.x[1], B.n2g, B.n2b, eps, C.xn);
    k::vit_linear(q, j.rows(i), L.fc1, C.xn, B.fc1_w, B.fc1_b, nullptr, C.mlp);
    C.rooms[static_cast<size_t>(layer % kBlocksOnCard)].read = k::vit_linear(q, j.rows(i), L.fc2, C.mlp, B.fc2_w, B.fc2_b, C.x[1], C.x[0]);
  }
}

void Tower::merge(Job &j) {
  const Linears L = linears_of(vc_);
  const int group = vc_.merge * vc_.merge, tokens = j.in->patches_n() / group;
  const size_t h = static_cast<size_t>(vc_.hidden);
  Card &first = *cards_[0];
  for (size_t i = 0; i < j.used(); ++i) {  // every row's last norm, gathered in the first card's kv buffer as [patches][hidden]
    Card &C = *cards_[i];
    sycl::queue &q = fab_.compute(i);
    k::vit_layer_norm(q, j.rows(i), vc_.hidden, C.x[0], C.post_g, C.post_b, static_cast<float>(vc_.eps), C.xn);
    q.wait();
    q.memcpy(first.kv + static_cast<size_t>(j.cut[i]) * h, C.xn, static_cast<size_t>(j.rows(i)) * h * 2);
  }
  wait_cards();
  sycl::queue &q = fab_.compute(0);
  bf16 *out = static_cast<bf16 *>(j.dst[0]);
  fold_patches(q, tokens, vc_.hidden, group, first.slots, first.kv, first.merged);
  k::vit_linear(q, tokens, L.adapter1, first.merged, first.adapter1, nullptr, nullptr, first.a[0]);
  k::vit_linear(q, tokens, L.adapter2, first.a[0], first.adapter2, nullptr, nullptr, first.a[1]);
  k::vit_linear(q, tokens, L.projection, first.a[1], first.projection, nullptr, nullptr, out);
  q.wait();
  const auto t0 = Clock::now();
  for (size_t c = 1; c < j.dst.size(); ++c) q.memcpy(j.dst[c], out, static_cast<size_t>(tokens) * static_cast<size_t>(vc_.text_hidden) * 2);
  q.wait();
  j.times.gather_ms = ms_since(t0);
}

}  // namespace xenithium::arch::muse_glimmer
