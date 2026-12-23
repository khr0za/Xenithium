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

constexpr size_t kAllocSlack = 4096;

struct Linears {
  k::VitLinearShape embed, qkv, proj, fc1, fc2;       // rows = patches
  k::VitLinearShape adapter1, adapter2, projection;   // rows = image tokens
};
Linears linears_of(const VisionConfig &v) {
  const int H = v.hidden, I = v.inter, P = v.projector, D = v.patch_dim();
  return {.embed = {.n = H, .k = D, .lda = D, .ldo = H, .fp32_out = true},
          .qkv = {.n = H, .k = H, .lda = H, .ldo = 3 * H, .bias = true, .fp32_out = true},
          .proj = {.n = H, .k = H, .lda = H, .ldo = H, .bias = true, .residual = true, .fp32_out = true},
          .fc1 = {.n = I, .k = H, .lda = H, .ldo = I, .act = k::VitAct::gelu_erf, .bias = true},
          .fc2 = {.n = H, .k = I, .lda = I, .ldo = H, .bias = true, .residual = true, .fp32_out = true},
          .adapter1 = {.n = P, .k = v.merged, .lda = v.merged, .ldo = P, .act = k::VitAct::gelu_erf},
          .adapter2 = {.n = P, .k = P, .lda = P, .ldo = P, .act = k::VitAct::gelu_erf},
          .projection = {.n = v.text_hidden, .k = P, .lda = P, .ldo = v.text_hidden}};
}

// The buffers of one card, for an image of n patches.
struct Sizes {
  size_t hidden = 0;   // [n][hidden] bf16: the norm's output, q, the attention's output; x twice, in fp32
  size_t kv = 0;       // [n][2 x hidden]
  size_t mlp = 0;      // [n]: [inter] bf16, or the q / k / v projection [3 x hidden] fp32
  size_t patches = 0;  // [n][patch_dim]
  size_t rope = 0;     // each of cos / sin
  size_t pos = 0;      // each of the table's rows and weights: [n][4]
  size_t slots = 0;    // [n] int32
  size_t merged = 0, adapter = 0;  // [tokens][merged]; each of two [tokens][projector]
  [[nodiscard]] size_t total() const { return 7 * hidden + kv + mlp + patches + 2 * rope + 2 * pos + slots + merged + 2 * adapter + 20 * kAllocSlack; }
};
Sizes sizes_of(const VisionConfig &v, int max_patches) {
  const size_t n = static_cast<size_t>(max_patches), H = static_cast<size_t>(v.hidden);
  const size_t tokens = n / static_cast<size_t>(v.merge * v.merge);
  return {.hidden = n * H * 2,
          .kv = n * 2 * H * 2,
          .mlp = n * std::max(static_cast<size_t>(v.inter) * 2, 3 * H * 4),
          .patches = n * static_cast<size_t>(v.patch_dim()) * 2,
          .rope = n * static_cast<size_t>(v.head_dim() / 2) * 4,
          .pos = n * 4 * 4,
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
  BlockPlaces places;
  const auto take = [&](size_t bytes) { return places.take(bytes); };
  const size_t H = static_cast<size_t>(v.hidden), I = static_cast<size_t>(v.inter);
  for (size_t &at : b.norms) at = take(H * 4);
  for (size_t &at : b.attn_w) at = take(H * H * 2);
  for (size_t &at : b.attn_b) at = take(H * 2);
  b.fc1_w = take(I * H * 2), b.fc1_b = take(I * 2), b.fc2_w = take(H * I * 2), b.fc2_b = take(H * 2);
  b.bytes = places.bytes();
  return b;
}

size_t weight_bytes(const VisionConfig &v) {
  const size_t H = static_cast<size_t>(v.hidden), P = static_cast<size_t>(v.projector);
  const size_t ends = (H * static_cast<size_t>(v.patch_dim()) + static_cast<size_t>(v.side) * v.side * H) * 2 + 6 * H * 4;
  const size_t projector = (P * static_cast<size_t>(v.merged) + P * P + static_cast<size_t>(v.text_hidden) * P) * 2;
  return BlockStream::bytes_on_card(block_layout(v).bytes) + ends + projector + 10 * kAllocSlack;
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
  float *patch_shift = nullptr, *centre = nullptr;  // [hidden]: vit_embed_add's shift, vit_key_centre
  float *pre_g = nullptr, *pre_b = nullptr, *post_g = nullptr, *post_b = nullptr;
  bf16 *adapter1 = nullptr, *adapter2 = nullptr, *projection = nullptr;

  float *x[2] = {};  // the state the blocks add to
  bf16 *xn = nullptr, *q = nullptr, *o = nullptr, *kv = nullptr, *mlp = nullptr, *patches = nullptr, *merged = nullptr, *a[2] = {};
  float *cos = nullptr, *sin = nullptr, *pos_w = nullptr, *scale = nullptr;
  int32_t *pos_idx = nullptr, *slots = nullptr;
};

struct Tower::Job {
  size_t card = 0;
  const model::VisionInput *in = nullptr;
  std::vector<void *> dst;
  uint64_t tag = 0;
  PatchOrder order;
  PatchTables tables;
  int next = -1;  // -1 the embedding, then the blocks, then the merge
  EncodeTimes times{};
  double built0_ms = 0;
};

size_t Tower::bytes_on(const VisionConfig &vc, int max_patches) { return weight_bytes(vc) + sizes_of(vc, max_patches).total(); }

Tower::Tower(Fabric &fab, const model::Checkpoint &ck, const VisionConfig &vc, int max_patches) : fab_(fab), vc_(vc), max_patches_(max_patches) {
  for (size_t c = 0; c < fab.size(); ++c) cards_.push_back(std::make_unique<Card>());
  load_weights(ck);
  alloc_scratch();
  prepare_linears();
}

Tower::~Tower() {
  wait_cards();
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
  const std::vector<float> shift = pixel_shift(ck, T + "patch_embedder.patch_embedding.weight", "", vc_.hidden, vc_.patch_dim());
  to_cards(shift.data(), shift.size() * 4, [&](Card &C, void *p) { C.patch_shift = static_cast<float *>(p); });
  norm(T + "ln_pre.weight", [](Card &C) -> float *& { return C.pre_g; });
  norm(T + "ln_pre.bias", [](Card &C) -> float *& { return C.pre_b; });
  norm(T + "ln_post.weight", [](Card &C) -> float *& { return C.post_g; });
  norm(T + "ln_post.bias", [](Card &C) -> float *& { return C.post_b; });
  const BlockLayout at = block_layout(vc_);
  stream_ = std::make_unique<BlockStream>(fab_, cards_.size(), at.bytes, vc_.layers);
  for (size_t l = 0; l < static_cast<size_t>(vc_.layers); ++l) {
    const std::string L = T + "layers." + std::to_string(l) + ".";
    char *to = stream_->host(static_cast<int>(l));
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

Tower::Block Tower::block_at(const char *w) const {
  const BlockLayout at = block_layout(vc_);
  const auto norm = [&](size_t k) { return reinterpret_cast<const float *>(w + at.norms[k]); };
  const auto words = [&](size_t where) { return reinterpret_cast<const bf16 *>(w + where); };
  Block b{.n1g = norm(0), .n1b = norm(1), .n2g = norm(2), .n2b = norm(3), .attn_w = {}, .attn_b = {},
          .fc1_w = words(at.fc1_w), .fc1_b = words(at.fc1_b), .fc2_w = words(at.fc2_w), .fc2_b = words(at.fc2_b)};
  for (size_t k = 0; k < 4; ++k) b.attn_w[k] = words(at.attn_w[k]), b.attn_b[k] = words(at.attn_b[k]);
  return b;
}

void Tower::alloc_scratch() {
  const Sizes s = sizes_of(vc_, max_patches_);
  const float scale = 1.0f / std::sqrt(static_cast<float>(vc_.head_dim()));
  for (size_t c = 0; c < cards_.size(); ++c) {
    Card &C = *cards_[c];
    const auto words = [&](size_t bytes) { return static_cast<bf16 *>(device_alloc(c, bytes)); };
    const auto floats = [&](size_t bytes) { return static_cast<float *>(device_alloc(c, bytes)); };
    const auto ints = [&](size_t bytes) { return static_cast<int32_t *>(device_alloc(c, bytes)); };
    C.x[0] = floats(2 * s.hidden), C.x[1] = floats(2 * s.hidden), C.xn = words(s.hidden), C.q = words(s.hidden), C.o = words(s.hidden);
    C.kv = words(s.kv), C.mlp = words(s.mlp), C.patches = words(s.patches);
    C.cos = floats(s.rope), C.sin = floats(s.rope), C.pos_w = floats(s.pos), C.pos_idx = ints(s.pos), C.slots = ints(s.slots);
    C.merged = words(s.merged), C.a[0] = words(s.adapter), C.a[1] = words(s.adapter);
    C.scale = floats(kAllocSlack), C.centre = floats(static_cast<size_t>(vc_.hidden) * 4);
    fab_.compute(c).memcpy(C.scale, &scale, sizeof scale).wait();
  }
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
          k::vit_linear_prepare(fab_.compute(c), trunk, max_patches_);
          k::vit_linear_prepare(fab_.compute(c), merger, max_patches_ / (vc_.merge * vc_.merge));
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

size_t Tower::free_card() const {
  for (size_t c = 0; c < cards_.size(); ++c)
    if (std::ranges::none_of(jobs_, [c](const auto &j) { return j->card == c; })) return c;
  return cards_.size();
}

void Tower::encode_begin(const model::VisionInput &in, const std::vector<void *> &dst, uint64_t tag) {
  const int n = in.patches_n();
  if (!can_begin(n)) throw std::logic_error("muse vision tower: every card has an encode under way");
  if (n < 1 || n > max_patches_) throw std::invalid_argument("muse vision tower: " + std::to_string(n) + " patches (at most " + std::to_string(max_patches_) + ")");
  auto j = std::make_unique<Job>();
  j->card = free_card();
  j->in = &in, j->dst = dst, j->tag = tag;
  j->order = patch_order(in.gh, in.gw, vc_.side);
  j->tables = patch_tables(vc_, in.gh, in.gw, j->order);
  j->times.cards = 1;
  j->built0_ms = k::vit_build_totals().ms;
  jobs_.push_back(std::move(j));
}

void Tower::unit(Job &j) {
  if (j.next < 0) embed(j);
  else if (j.next < vc_.layers) block(j, j.next);
  else merge(j);
  ++j.next;
}

bool Tower::encode_advance(double budget_ms) {
  if (jobs_.empty()) throw std::logic_error("muse vision tower: encode_advance without an encode under way");
  const auto t0 = Clock::now();
  const auto over = [&](const auto &j) { return j->next > vc_.layers; };
  while (!std::ranges::all_of(jobs_, over)) {
    const auto unit_t0 = Clock::now();
    for (const auto &j : jobs_)  // the host queues one card's unit while the others run theirs
      if (!over(j)) unit(*j);
    if (budget_ms <= 0) continue;
    wait_cards();  // a part ends with the cards idle, and the units' time says whether others fit
    if (ms_since(t0) + ms_since(unit_t0) > budget_ms) break;
  }
  const double part_ms = ms_since(t0);
  for (const auto &j : jobs_) {
    j->times.total_ms += part_ms, ++j->times.parts;
    if (!over(j)) continue;
    j->times.build_ms = k::vit_build_totals().ms - j->built0_ms;
    finished_.push_back({.tag = j->tag, .times = j->times});
  }
  std::erase_if(jobs_, over);
  return jobs_.empty();
}

std::vector<ImageTower::Finished> Tower::take_finished() { return std::exchange(finished_, {}); }

void Tower::encode_drop() {
  if (jobs_.empty()) return;
  wait_cards();
  jobs_.clear();
}

void Tower::embed(Job &j) {
  const size_t half = static_cast<size_t>(vc_.head_dim() / 2), n = static_cast<size_t>(j.in->patches_n());
  const int rows = j.in->patches_n();
  Card &C = *cards_[j.card];
  sycl::queue &q = fab_.compute(j.card);
  q.memcpy(C.patches, j.in->patches.data(), n * static_cast<size_t>(vc_.patch_dim()) * 2);
  q.memcpy(C.pos_idx, j.tables.pos_idx.data(), n * 4 * 4);
  q.memcpy(C.pos_w, j.tables.pos_w.data(), n * 4 * 4);
  q.memcpy(C.cos, j.tables.cos.data(), n * half * 4);
  q.memcpy(C.sin, j.tables.sin.data(), n * half * 4);
  q.memcpy(C.slots, j.tables.merge.data(), j.tables.merge.size() * 4);
  k::vit_pixels(q, n * static_cast<size_t>(vc_.patch_dim()), C.patches);
  k::vit_linear(q, rows, linears_of(vc_).embed, C.patches, C.patch_w, nullptr, nullptr, C.x[1]);
  k::vit_embed_add(q, rows, vc_.hidden, kPixelScale, C.patch_shift, C.pos_table, C.pos_idx, C.pos_w, C.x[1]);
  k::vit_layer_norm(q, rows, vc_.hidden, C.x[1], C.pre_g, C.pre_b, static_cast<float>(vc_.eps), C.x[0]);
}

void Tower::block(Job &j, int layer) {
  const Linears L = linears_of(vc_);
  const int H = vc_.hidden, heads = vc_.heads, hd = vc_.head_dim(), n = j.in->patches_n();
  const float eps = static_cast<float>(vc_.eps);
  const size_t h = static_cast<size_t>(H);
  Card &C = *cards_[j.card];
  sycl::queue &q = fab_.compute(j.card);
  const Block B = block_at(stream_->bring(j.card, layer));
  k::vit_layer_norm(q, n, H, C.x[0], B.n1g, B.n1b, eps, C.xn);
  auto *qkv = reinterpret_cast<float *>(C.mlp);
  for (size_t p = 0; p < 3; ++p) k::vit_linear(q, n, L.qkv, C.xn, B.attn_w[p], B.attn_b[p], nullptr, qkv + p * h);
  k::vit_key_centre(q, n, heads, hd, C.cos, C.sin, qkv, 3 * H, C.centre);
  k::vit_rope(q, n, heads, hd, C.cos, C.sin, qkv, 3 * H, C.centre, {.data = C.q, .row_words = H}, {.data = C.kv, .row_words = 2 * H});
  const std::vector<int32_t> whole{0, n};
  const std::vector<int32_t> &windows = vc_.full[static_cast<size_t>(layer)] ? whole : j.order.windows;
  for (size_t w = 0; w + 1 < windows.size(); ++w) {
    const size_t at = static_cast<size_t>(windows[w]) * h;
    const int rows = windows[w + 1] - windows[w];
    k::vit_attention(q, rows, rows, heads, hd, {.data = C.q + at, .row_words = H}, {.data = C.kv + 2 * at, .row_words = 2 * H}, C.scale, C.o + at);
  }
  k::vit_linear(q, n, L.proj, C.o, B.attn_w[3], B.attn_b[3], C.x[0], C.x[1]);
  k::vit_layer_norm(q, n, H, C.x[1], B.n2g, B.n2b, eps, C.xn);
  k::vit_linear(q, n, L.fc1, C.xn, B.fc1_w, B.fc1_b, nullptr, C.mlp);
  stream_->done(j.card, layer, k::vit_linear(q, n, L.fc2, C.mlp, B.fc2_w, B.fc2_b, C.x[1], C.x[0]));
}

void Tower::merge(Job &j) {
  const Linears L = linears_of(vc_);
  const int n = j.in->patches_n(), group = vc_.merge * vc_.merge, tokens = n / group;
  Card &C = *cards_[j.card];
  sycl::queue &q = fab_.compute(j.card);
  bf16 *out = static_cast<bf16 *>(j.dst[j.card]);
  k::vit_layer_norm(q, n, vc_.hidden, C.x[0], C.post_g, C.post_b, static_cast<float>(vc_.eps), C.xn);
  fold_patches(q, tokens, vc_.hidden, group, C.slots, C.xn, C.merged);
  k::vit_linear(q, tokens, L.adapter1, C.merged, C.adapter1, nullptr, nullptr, C.a[0]);
  k::vit_linear(q, tokens, L.adapter2, C.a[0], C.adapter2, nullptr, nullptr, C.a[1]);
  k::vit_linear(q, tokens, L.projection, C.a[1], C.projection, nullptr, nullptr, out);
  q.wait();
  const auto t0 = Clock::now();
  for (size_t c = 0; c < j.dst.size(); ++c)
    if (c != j.card) q.memcpy(j.dst[c], out, static_cast<size_t>(tokens) * static_cast<size_t>(vc_.text_hidden) * 2);
  q.wait();
  j.times.gather_ms = ms_since(t0);
}

}  // namespace xenithium::arch::muse_glimmer
