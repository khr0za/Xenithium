// Changed by khr0za.
// nemochonk's image encoder on the cards and the store of encoded images (vision.hpp).
#include "xenithium/arch/nemochonk/vision.hpp"

#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <utility>

#include "xenithium/arch/nemochonk/kernels.hpp"
#include "xenithium/kernels/encoder/vit.hpp"
#include "xenithium/kernels/gemm/pf_dense.hpp"
#include "xenithium/kernels/pack.hpp"
#include "xenithium/model/checkpoint.hpp"
#include "xenithium/model/vision.hpp"
#include "xenithium/rt/fabric.hpp"
#include "xenithium/util/workers.hpp"

namespace xenithium::arch::nemochonk {

namespace k = xenithium::kernels;
using k::DenseWeights;
using Clock = std::chrono::steady_clock;

namespace {

constexpr float kNormEps = 1e-5f;       // of every norm inside the encoder
constexpr int kMlpRows = 2048;          // the MLP's rows per part: its [rows][3 inter] scratch is the block's q / k / v
constexpr size_t kSlackBytes = 8u << 20;  // of the allocations' alignment, per card

double ms_since(Clock::time_point t0) { return std::chrono::duration<double, std::milli>(Clock::now() - t0).count(); }

std::vector<uint16_t> read_bf16(const model::Checkpoint &ck, const std::string &name, size_t elems) {
  const model::TensorInfo &t = ck.at(name);
  if (t.dtype != model::DType::bf16 || static_cast<size_t>(t.numel()) != elems) throw std::runtime_error("nemochonk: " + name + ": not the expected bf16 shape");
  std::vector<uint16_t> out(elems);
  const int fd = ::open(ck.shards()[t.shard].path.c_str(), O_RDONLY | O_CLOEXEC);
  size_t got = 0;
  while (fd >= 0 && got < elems * 2) {
    const ssize_t n = ::pread(fd, reinterpret_cast<char *>(out.data()) + got, elems * 2 - got, static_cast<off_t>(t.offset + got));
    if (n <= 0) break;
    got += static_cast<size_t>(n);
  }
  if (fd >= 0) ::close(fd);
  if (got != elems * 2) throw std::runtime_error("nemochonk: cannot read " + name);
  return out;
}

sycl::event silu_gate(sycl::queue &q, int rows, int inter, const bf16 *gate_up, bf16 *out) {
  return q.parallel_for(sycl::range<2>(static_cast<size_t>(rows), static_cast<size_t>(inter)), [=](sycl::id<2> at) {
    const size_t r = at[0], i = at[1], n = static_cast<size_t>(inter);
    const float g = static_cast<float>(gate_up[r * 2 * n + i]), u = static_cast<float>(gate_up[r * 2 * n + n + i]);
    out[r * n + i] = static_cast<bf16>(static_cast<float>(static_cast<bf16>(g / (1.f + sycl::exp(-g)))) * u);
  });
}

// [h merge][w merge][dim] in raster order -> [h w][merge^2 dim]: the cell's patches side by side, row by row.
sycl::event merge_cells(sycl::queue &q, ImageGrid g, int merge, int dim, const bf16 *x, bf16 *out) {
  const size_t cells = static_cast<size_t>(g.cells()), per = static_cast<size_t>(merge) * merge, D = static_cast<size_t>(dim), w = static_cast<size_t>(g.w), m = static_cast<size_t>(merge);
  return q.parallel_for(sycl::range<2>(cells * per, D), [=](sycl::id<2> at) {
    const size_t cell = at[0] / per, s = at[0] % per;
    const size_t row = cell / w * m + s / m, col = cell % w * m + s % m;
    out[at[0] * D + at[1]] = x[(row * w * m + col) * D + at[1]];
  });
}

}  // namespace

struct VisionTower::Block {
  bf16 *attn_norm = nullptr, *ffn_norm = nullptr;
  DenseWeights qkv, o, gate_up, down;
};

struct VisionTower::Card {
  sycl::queue *q = nullptr;
  int first = 0;  // its blocks: [first, first + blocks.size())
  std::vector<Block> blocks;
  bf16 *x = nullptr, *y = nullptr, *qkv = nullptr;  // [patches][hidden], the same, [patches][3 hidden]
  float *cs = nullptr, *sn = nullptr;                // [patches][head_dim / 2]
  float *scale = nullptr;
  // the first card's
  bf16 *patches = nullptr, *embed = nullptr, *ln_pre = nullptr;
  // the last card's
  bf16 *mm_norm = nullptr, *merge = nullptr, *w_in = nullptr, *w_out = nullptr;
};

size_t VisionTower::card_bytes(const VisionConfig &v, int cards, int patches) {
  const size_t H = static_cast<size_t>(v.hidden), I = static_cast<size_t>(v.inter), T = static_cast<size_t>(v.text_hidden), P = static_cast<size_t>(patches);
  const size_t block = 4 * H * H + 3 * H * I + (3 * H + H + 2 * I + H) * 4 + 2 * H * 2;
  const size_t blocks = static_cast<size_t>((v.layers + cards - 1) / cards) * block;
  const size_t rows = P * H * 5 * 2 + P * static_cast<size_t>(v.head_dim()) * 4;
  const size_t ends = std::max(P * static_cast<size_t>(v.patch_dim()) * 2, (4 * H * H + H * T + T * T) * 2);
  return blocks + rows + ends + kSlackBytes;
}

VisionTower::VisionTower(Fabric &fab, const model::Checkpoint &ck, const VisionConfig &vc, int max_patches, int threads)
    : fab_(fab), vc_(vc), max_patches_(max_patches) {
  const int H = vc_.hidden, I = vc_.inter, T = vc_.text_hidden, C = static_cast<int>(fab.size()), hd = vc_.head_dim();
  const size_t P = static_cast<size_t>(max_patches), Hz = static_cast<size_t>(H);
  util::Workers workers(std::max(1, threads));
  const auto dev = [&](int c, size_t bytes) { return fab_.alloc(static_cast<size_t>(c), bytes); };
  const auto put = [&](int c, const void *src, size_t bytes) {
    void *at = dev(c, bytes);
    fab_.compute(static_cast<size_t>(c)).memcpy(at, src, bytes).wait();
    return at;
  };
  const auto put_bf16 = [&](int c, const std::string &name, size_t elems) { return static_cast<bf16 *>(put(c, read_bf16(ck, name, elems).data(), elems * 2)); };
  const auto put_i8 = [&](int c, const std::vector<uint16_t> &w, int n, int kd) {
    std::vector<int8_t> codes(w.size()), packed(k::dense_packed_elems(n, kd));
    std::vector<float> scales(static_cast<size_t>(n));
    workers.for_ranges(n / 16, 4, [&](int64_t b0, int64_t b1) {
      const int r0 = static_cast<int>(b0) * 16, r1 = static_cast<int>(b1) * 16;
      k::quantize_i8_rows(w.data() + static_cast<size_t>(r0) * kd, r1 - r0, kd, codes.data() + static_cast<size_t>(r0) * kd, scales.data() + r0);
      k::pack_dense_i8_rows(codes.data(), n, kd, r0, r1, packed.data());
    });
    DenseWeights d;
    d.w = put(c, packed.data(), packed.size());
    d.scale = static_cast<const float *>(put(c, scales.data(), scales.size() * 4));
    d.kind = k::DenseKind::i8, d.n = n, d.k = kd, d.l2 = k::DenseL2::stream;
    return d;
  };
  // The checkpoint rotates pairs (2 i, 2 i + 1) of a head, vit_rope the halves (i, i + hd / 2): the q and k rows of a
  // head move to that order, which their product does not see.
  const auto halves = [&](std::vector<uint16_t> &w) {
    const std::vector<uint16_t> in = w;
    for (int r = 0; r < H; ++r) {
      const int d = r % hd, from = r - d + (d < hd / 2 ? 2 * d : 2 * (d - hd / 2) + 1);
      std::copy_n(in.data() + static_cast<size_t>(from) * H, H, w.data() + static_cast<size_t>(r) * H);
    }
  };
  stage_ = fab_.alloc_host(P * std::max({Hz * 2, static_cast<size_t>(vc_.patch_dim()) * 2, static_cast<size_t>(hd) * 4}));
  for (int c = 0; c < C; ++c) {
    auto card = std::make_unique<Card>();
    Card &K = *card;
    K.q = &fab_.compute(static_cast<size_t>(c));
    K.first = vc_.layers * c / C;
    for (int l = K.first; l < vc_.layers * (c + 1) / C; ++l) {
      const std::string at = "vision_encoder.transformer.layers." + std::to_string(l) + ".";
      Block b;
      b.attn_norm = put_bf16(c, at + "attention_norm.weight", Hz);
      b.ffn_norm = put_bf16(c, at + "ffn_norm.weight", Hz);
      std::vector<uint16_t> wq = read_bf16(ck, at + "attention.wq.weight", Hz * Hz), wk = read_bf16(ck, at + "attention.wk.weight", Hz * Hz);
      const std::vector<uint16_t> wv = read_bf16(ck, at + "attention.wv.weight", Hz * Hz);
      halves(wq), halves(wk);
      wq.insert(wq.end(), wk.begin(), wk.end()), wq.insert(wq.end(), wv.begin(), wv.end());
      b.qkv = put_i8(c, wq, 3 * H, H);
      b.o = put_i8(c, read_bf16(ck, at + "attention.wo.weight", Hz * Hz), H, H);
      std::vector<uint16_t> w1 = read_bf16(ck, at + "feed_forward.w1.weight", Hz * static_cast<size_t>(I));
      const std::vector<uint16_t> w3 = read_bf16(ck, at + "feed_forward.w3.weight", Hz * static_cast<size_t>(I));
      w1.insert(w1.end(), w3.begin(), w3.end());
      b.gate_up = put_i8(c, w1, 2 * I, H);
      b.down = put_i8(c, read_bf16(ck, at + "feed_forward.w2.weight", Hz * static_cast<size_t>(I)), H, I);
      K.blocks.push_back(b);
    }
    K.x = static_cast<bf16 *>(dev(c, P * Hz * 2)), K.y = static_cast<bf16 *>(dev(c, P * Hz * 2)), K.qkv = static_cast<bf16 *>(dev(c, P * Hz * 6));
    K.cs = static_cast<float *>(dev(c, P * static_cast<size_t>(hd / 2) * 4)), K.sn = static_cast<float *>(dev(c, P * static_cast<size_t>(hd / 2) * 4));
    const float scale = static_cast<float>(1.0 / std::sqrt(static_cast<double>(hd)));
    K.scale = static_cast<float *>(put(c, &scale, 4));
    if (c == 0) {
      K.patches = static_cast<bf16 *>(dev(c, P * static_cast<size_t>(vc_.patch_dim()) * 2));
      K.embed = put_bf16(c, "vision_encoder.patch_conv.weight", Hz * static_cast<size_t>(vc_.patch_dim()));
      K.ln_pre = put_bf16(c, "vision_encoder.ln_pre.weight", Hz);
    }
    if (c == C - 1) {
      // The checkpoint's merging layer reads [dim][patch of the cell], merge_cells writes [patch][dim].
      const size_t per = static_cast<size_t>(vc_.merge) * vc_.merge;
      const std::vector<uint16_t> in = read_bf16(ck, "patch_merger.merging_layer.weight", Hz * Hz * per);
      std::vector<uint16_t> w(in.size());
      for (size_t r = 0; r < Hz; ++r)
        for (size_t d = 0; d < Hz; ++d)
          for (size_t s = 0; s < per; ++s) w[(r * per + s) * Hz + d] = in[(r * Hz + d) * per + s];
      K.merge = static_cast<bf16 *>(put(c, w.data(), w.size() * 2));
      K.mm_norm = put_bf16(c, "pre_mm_projector_norm.weight", Hz);
      K.w_in = put_bf16(c, "vision_language_adapter.w_in.weight", static_cast<size_t>(T) * Hz);
      K.w_out = put_bf16(c, "vision_language_adapter.w_out.weight", static_cast<size_t>(T) * T);
    }
    cards_.push_back(std::move(card));
  }
}

VisionTower::~VisionTower() {
  for (auto &c : cards_) c->q->wait();
  for (auto &c : cards_) {
    for (const Block &b : c->blocks)
      for (const void *p : {static_cast<const void *>(b.attn_norm), static_cast<const void *>(b.ffn_norm), b.qkv.w, static_cast<const void *>(b.qkv.scale), b.o.w,
                            static_cast<const void *>(b.o.scale), b.gate_up.w, static_cast<const void *>(b.gate_up.scale), b.down.w, static_cast<const void *>(b.down.scale)})
        fab_.release(const_cast<void *>(p));
    for (void *p : {static_cast<void *>(c->x), static_cast<void *>(c->y), static_cast<void *>(c->qkv), static_cast<void *>(c->cs), static_cast<void *>(c->sn),
                    static_cast<void *>(c->scale), static_cast<void *>(c->patches), static_cast<void *>(c->embed), static_cast<void *>(c->ln_pre),
                    static_cast<void *>(c->mm_norm), static_cast<void *>(c->merge), static_cast<void *>(c->w_in), static_cast<void *>(c->w_out)})
      if (p) fab_.release(p);
  }
  if (stage_) fab_.release(stage_);
}

void VisionTower::begin(const std::vector<uint16_t> &patches, ImageGrid g) {
  const int gw = g.w * vc_.merge, gh = g.h * vc_.merge, half = vc_.head_dim() / 2, quarter = half / 2;
  if (gw * gh > max_patches_) throw std::logic_error("nemochonk: an image larger than the encoder's buffers");
  grid_ = g, unit_ = 0;
  auto *cs = static_cast<float *>(stage_), *sn = cs + static_cast<size_t>(gw) * gh * half;  // both fit: head_dim floats a patch
  std::vector<float> fr(static_cast<size_t>(quarter)), fc(static_cast<size_t>(quarter));
  for (int i = 0; i < quarter; ++i) {  // the head's frequencies in turn: a row's, a column's
    fr[static_cast<size_t>(i)] = 1.0f / std::pow(static_cast<float>(vc_.theta), static_cast<float>(4 * i) / static_cast<float>(vc_.head_dim()));
    fc[static_cast<size_t>(i)] = 1.0f / std::pow(static_cast<float>(vc_.theta), static_cast<float>(4 * i + 2) / static_cast<float>(vc_.head_dim()));
  }
  for (int r = 0; r < gh; ++r)
    for (int c = 0; c < gw; ++c)
      for (int i = 0; i < half; ++i) {
        const float a = i < quarter ? static_cast<float>(r) * fr[static_cast<size_t>(i)] : static_cast<float>(c) * fc[static_cast<size_t>(i - quarter)];
        const size_t at = (static_cast<size_t>(r) * gw + c) * half + i;
        cs[at] = std::cos(a), sn[at] = std::sin(a);
      }
  const size_t bytes = static_cast<size_t>(gw) * gh * half * 4;
  for (auto &c : cards_) c->q->memcpy(c->cs, cs, bytes), c->q->memcpy(c->sn, sn, bytes);
  for (auto &c : cards_) c->q->wait();
  std::memcpy(stage_, patches.data(), patches.size() * 2);
  cards_.front()->q->memcpy(cards_.front()->patches, stage_, patches.size() * 2).wait();
}

void VisionTower::run_block(Card &C, const Block &B) {
  sycl::queue &q = *C.q;
  const int N = grid_.cells() * vc_.merge * vc_.merge, H = vc_.hidden, I = vc_.inter;
  const size_t elems = static_cast<size_t>(N) * H;
  rmsnorm_bf16(q, N, H, C.x, B.attn_norm, kNormEps, C.y);
  k::pf_dense(q, N, B.qkv, C.y, H, k::PfOut{.b16 = C.qkv, .ld = 3 * H});
  const k::VitRows<bf16> qr{C.qkv, 3 * H}, kv{C.qkv + H, 3 * H};
  k::vit_rope(q, N, vc_.heads, vc_.head_dim(), C.cs, C.sn, qr, qr, kv);
  k::vit_attention(q, N, N, vc_.heads, vc_.head_dim(), qr, kv, C.scale, C.y);
  k::pf_dense(q, N, B.o, C.y, H, k::PfOut{.b16 = C.qkv, .ld = H});
  residual_add_bf16(q, elems, C.x, C.qkv, nullptr, C.x);
  rmsnorm_bf16(q, N, H, C.x, B.ffn_norm, kNormEps, C.y);
  const int part = std::min(kMlpRows, static_cast<int>(static_cast<size_t>(max_patches_) * H / I / 16 * 16));  // [part][3 inter] in qkv
  for (int r = 0; r < N; r += part) {
    const int m = std::min(part, N - r);
    bf16 *rows = C.y + static_cast<size_t>(r) * H, *act = C.qkv + static_cast<size_t>(part) * 2 * I;
    k::pf_dense(q, m, B.gate_up, rows, H, k::PfOut{.b16 = C.qkv, .ld = 2 * I});
    silu_gate(q, m, I, C.qkv, act);
    k::pf_dense(q, m, B.down, act, I, k::PfOut{.b16 = rows, .ld = H});
  }
  residual_add_bf16(q, elems, C.x, C.y, nullptr, C.x).wait();
}

bool VisionTower::step() {
  const int N = grid_.cells() * vc_.merge * vc_.merge, H = vc_.hidden, T = vc_.text_hidden, cells = grid_.cells();
  const size_t bytes = static_cast<size_t>(N) * H * 2;
  if (unit_ == 0) {
    Card &C = *cards_.front();
    k::vit_linear(*C.q, N, {.n = H, .k = vc_.patch_dim(), .lda = vc_.patch_dim(), .ldo = H}, C.patches, C.embed, nullptr, nullptr, C.y);
    rmsnorm_bf16(*C.q, N, H, C.y, C.ln_pre, kNormEps, C.x).wait();
  } else if (unit_ <= vc_.layers) {
    const int l = unit_ - 1;
    size_t c = cards_.size() - 1;
    while (cards_[c]->first > l) --c;
    if (c > 0 && cards_[c]->first == l) {  // the rows come from the card before, through host memory
      cards_[c - 1]->q->memcpy(stage_, cards_[c - 1]->x, bytes).wait();
      cards_[c]->q->memcpy(cards_[c]->x, stage_, bytes).wait();
    }
    run_block(*cards_[c], cards_[c]->blocks[static_cast<size_t>(l - cards_[c]->first)]);
  } else {
    Card &C = *cards_.back();
    const int M = H * vc_.merge * vc_.merge;
    rmsnorm_bf16(*C.q, N, H, C.x, C.mm_norm, static_cast<float>(vc_.mm_norm_eps), C.y);
    merge_cells(*C.q, grid_, vc_.merge, H, C.y, C.qkv);
    k::vit_linear(*C.q, cells, {.n = H, .k = M, .lda = M, .ldo = H}, C.qkv, C.merge, nullptr, nullptr, C.x);
    k::vit_linear(*C.q, cells, {.n = T, .k = H, .lda = H, .ldo = T, .act = vc_.gelu_tanh ? k::VitAct::gelu_tanh : k::VitAct::gelu_erf}, C.x, C.w_in, nullptr, nullptr, C.y);
    k::vit_linear(*C.q, cells, {.n = T, .k = T, .lda = T, .ldo = T}, C.y, C.w_out, nullptr, nullptr, C.x);
    C.q->memcpy(stage_, C.x, static_cast<size_t>(cells) * T * 2).wait();
  }
  return unit_++ > vc_.layers;
}

std::vector<uint16_t> VisionTower::take() {
  const auto *rows = static_cast<const uint16_t *>(stage_);
  return {rows, rows + static_cast<size_t>(grid_.cells()) * vc_.text_hidden};
}

// ---- the store ---------------------------------------------------------------------------------------------------------

ImageStore::ImageStore(std::unique_ptr<VisionTower> tower, const VisionConfig &vc, int64_t vocab, int64_t max_pixels, size_t host_bytes)
    : tower_(std::move(tower)), vc_(vc), vocab_(vocab), max_pixels_(max_pixels), next_base_(vocab), host_bytes_(host_bytes) {}
ImageStore::~ImageStore() = default;

ImageStore::Entry *ImageStore::find(int64_t id) const {
  if (id < vocab_) return nullptr;
  auto it = by_base_.upper_bound(id);
  if (it == by_base_.begin()) return nullptr;
  Entry *e = std::prev(it)->second;
  return id < e->base + e->grid.ids() ? e : nullptr;
}

void ImageStore::release(Entry *e) {
  std::lock_guard<std::mutex> lock(mu_);
  if (--e->refs == 0) std::vector<uint16_t>().swap(e->patches);  // never read: the prefix cache held its tokens
}

bool ImageStore::add_image(const util::Image &img, const util::ImageHostMs &host, Tokens &out, int &status, std::string &err) {
  const auto t0 = Clock::now();
  const ImageGrid g = image_grid(vc_, img.w, img.h, max_pixels_);
  const util::Sha256::Digest pixels = model::content_hash({&img, 1});
  util::Sha256 sha;
  sha.update({reinterpret_cast<const char *>(pixels.data()), pixels.size()});
  sha.update({reinterpret_cast<const char *>(&g), sizeof g});
  const util::Sha256::Digest key = sha.finish();
  util::ImageHostMs spent = host;
  spent.hash_ms = ms_since(t0);
  std::vector<uint16_t> patches;
  for (;;) {
    std::unique_lock<std::mutex> lock(mu_);
    auto it = by_content_.find(key);
    if (it == by_content_.end()) {
      if (next_base_ + g.ids() > INT32_MAX) return status = 503, err = "the server has no image ids left: start it again", false;
      auto e = std::make_unique<Entry>();
      e->base = next_base_, e->grid = g, e->content = key;
      next_base_ += g.ids();
      by_base_[e->base] = e.get();
      it = by_content_.emplace(key, std::move(e)).first;
    }
    Entry *e = it->second.get();
    const bool known = !e->rows.empty() || !e->patches.empty();
    if (!known && patches.empty()) {  // without the lock, then again
      lock.unlock();
      const auto t1 = Clock::now();
      patches = image_patches(vc_, img, g);
      spent.patchify_ms = ms_since(t1);
      continue;
    }
    if (!known) e->patches = std::move(patches);
    stats_.hits += known, stats_.host += spent;
    hold(e, out);
    return true;
  }
}

void ImageStore::hold(Entry *e, Tokens &out) {
  ++e->refs, ++stats_.images;
  out.base = e->base, out.count = e->grid.ids();
  out.lease = std::shared_ptr<void>(e, [this](void *p) { release(static_cast<Entry *>(p)); });
}

void ImageStore::remember_image(const util::Sha256::Digest &url_hash, const Tokens &image) {
  std::lock_guard<std::mutex> lock(mu_);
  if (Entry *e = find(image.base)) by_url_[url_hash] = e;
}

bool ImageStore::known_image(const util::Sha256::Digest &url_hash, Tokens &out) {
  std::lock_guard<std::mutex> lock(mu_);
  const auto it = by_url_.find(url_hash);
  if (it == by_url_.end() || (it->second->rows.empty() && it->second->patches.empty())) return false;
  ++stats_.hits;
  hold(it->second, out);
  return true;
}

void ImageStore::content_ids(const int32_t *tokens, int64_t n, int32_t *out) const {
  std::lock_guard<std::mutex> lock(mu_);
  const Entry *e = nullptr;
  for (int64_t i = 0; i < n; ++i) {
    out[i] = tokens[i];
    if (tokens[i] < vocab_) continue;
    if (!e || tokens[i] < e->base || tokens[i] >= e->base + e->grid.ids()) e = find(tokens[i]);
    if (!e) {
      out[i] = -1;
      continue;
    }
    const auto at = static_cast<uint64_t>(tokens[i] - e->base);
    uint64_t x = 0;  // four cells in a row name the whole hash
    std::memcpy(&x, e->content.data() + at % 4 * 8, 8);
    x += at * 0x9e3779b97f4a7c15ull;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
    out[i] = static_cast<int32_t>(-2 - static_cast<int64_t>((x ^ (x >> 31)) % 0x7ffffffe));
  }
}

int32_t ImageStore::pad_token(int64_t id) const {
  std::lock_guard<std::mutex> lock(mu_);
  const Entry *e = find(id);
  if (!e) return vc_.image_token;
  const int64_t i = id - e->base;
  return (i + 1) % (e->grid.w + 1) ? vc_.image_token : i + 1 == e->grid.ids() ? vc_.end_token : vc_.break_token;
}

std::optional<server::MediaHook::Stats> ImageStore::stats() const {
  std::lock_guard<std::mutex> lock(mu_);
  return stats_;
}

bool ImageStore::begin(const int32_t *tokens, int n) {
  std::lock_guard<std::mutex> lock(mu_);
  Entry *last = nullptr;
  for (int i = 0; i < n; ++i) {
    if (tokens[i] < vocab_) continue;
    Entry *e = find(tokens[i]);
    if (!e || e == last) continue;
    last = e;
    if (!e->rows.empty() || std::ranges::find(queue_, e) != queue_.end()) continue;
    ++e->refs;
    queue_.push_back(e);
  }
  return !queue_.empty();
}

bool ImageStore::advance(double budget_ms) {
  const auto t0 = Clock::now();
  while (!queue_.empty()) {
    Entry *e = queue_.front();
    const auto t1 = Clock::now();
    if (!in_tower_) {
      if (e->patches.empty()) throw std::logic_error("nemochonk: an image without its patches");
      tower_->begin(e->patches, e->grid);
      in_tower_ = true, image_ms_ = 0;
    }
    bool done = false;
    while (!done && (budget_ms <= 0 || ms_since(t0) < budget_ms)) done = tower_->step();
    image_ms_ += ms_since(t1);
    if (!done) return false;
    in_tower_ = false;
    std::vector<uint16_t> rows = tower_->take();
    queue_.erase(queue_.begin());
    {
      std::lock_guard<std::mutex> lock(mu_);
      held_bytes_ += rows.size() * 2;
      e->rows = std::move(rows);
      std::vector<uint16_t>().swap(e->patches);
      e->lru = lru_.insert(lru_.end(), e);
      --e->refs, ++stats_.encoded, stats_.encode_ms += image_ms_;
      for (auto it = lru_.begin(); held_bytes_ > host_bytes_ && it != lru_.end();) {
        Entry *old = *it;
        if (old->refs > 0 || old == e) {
          ++it;
          continue;
        }
        held_bytes_ -= old->rows.size() * 2;
        std::vector<uint16_t>().swap(old->rows);
        it = lru_.erase(it), ++stats_.evicted;
      }
    }
    std::fprintf(stderr, "nemochonk: image of %d x %d cells encoded in %.0f ms\n", e->grid.w, e->grid.h, image_ms_);
    if (budget_ms > 0 && ms_since(t0) >= budget_ms) break;
  }
  return queue_.empty();
}

void ImageStore::abort() {
  for (Entry *e : std::exchange(queue_, {})) release(e);
  in_tower_ = false;
}

bool ImageStore::map(const int32_t *tokens, int n, int32_t *out, uint16_t *window) {
  if (std::none_of(tokens, tokens + n, [&](int32_t t) { return t >= vocab_; })) return false;
  if (begin(tokens, n)) advance(0);
  std::lock_guard<std::mutex> lock(mu_);
  Entry *e = nullptr;
  const size_t T = static_cast<size_t>(vc_.text_hidden);
  for (int i = 0; i < n; ++i) {
    out[i] = tokens[i];
    if (tokens[i] < vocab_) continue;
    if (!e || tokens[i] < e->base || tokens[i] >= e->base + e->grid.ids()) {
      e = find(tokens[i]);
      if (!e || e->rows.empty()) throw std::logic_error("nemochonk: a prompt names an image that the store does not hold");
      lru_.splice(lru_.end(), lru_, e->lru);
    }
    const int at = static_cast<int>(tokens[i] - e->base), row = at / (e->grid.w + 1), col = at % (e->grid.w + 1);
    if (col == e->grid.w) {
      out[i] = row + 1 == e->grid.h ? vc_.end_token : vc_.break_token;
    } else {
      out[i] = static_cast<int32_t>(vocab_ + i);
      std::memcpy(window + static_cast<size_t>(i) * T, e->rows.data() + (static_cast<size_t>(row) * e->grid.w + col) * T, T * 2);
    }
  }
  return true;
}

}  // namespace xenithium::arch::nemochonk
