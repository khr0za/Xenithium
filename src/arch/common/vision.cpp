// Changed by khr0za.
// Xenithium · image input on the cards (xenithium/arch/common/vision.hpp): the vision tower and the store of image
// embeddings the prompts name.
#include "xenithium/arch/common/vision.hpp"

#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <exception>
#include <format>
#include <stdexcept>
#include <thread>
#include <utility>

#include "xenithium/kernels/encoder/vit.hpp"
#include "xenithium/kernels/pack.hpp"
#include "xenithium/model/checkpoint.hpp"

namespace xenithium::arch {

namespace k = xenithium::kernels;
using bf16 = k::vit_bf16;

namespace {

constexpr float kLnEps = 1e-6f;

// Device bytes kept for the allocations' alignment, per group of a block's tensors (and one group each for the
// embedding side and the merger side) and for the scratch buffers of one card.
constexpr size_t kWeightSlackBytesPerGroup = 16 * 4096;
constexpr size_t kScratchSlackBytes = 64 * 4096;

// Device bytes of the weights: the rooms of the blocks / the embedding side / the merger side (bf16; the LayerNorms' gamma and
// beta fp32, as the norm kernel reads them).
struct BlockLayout {  // where a block's tensors are in its bytes
  size_t qkv_w, qkv_b, proj_w, proj_b, fc1_w, fc1_b, fc2_w, fc2_b, n1g, n1b, n2g, n2b, bytes;
};
BlockLayout block_layout(const model::VisionConfig &v) {
  const size_t H = static_cast<size_t>(v.hidden), I = static_cast<size_t>(v.inter);
  BlockPlaces p;
  BlockLayout b{};
  b.qkv_w = p.take(3 * H * H * 2), b.qkv_b = p.take(3 * H * 2), b.proj_w = p.take(H * H * 2), b.proj_b = p.take(H * 2);
  b.fc1_w = p.take(I * H * 2), b.fc1_b = p.take(I * 2), b.fc2_w = p.take(H * I * 2), b.fc2_b = p.take(H * 2);
  b.n1g = p.take(H * 4), b.n1b = p.take(H * 4), b.n2g = p.take(H * 4), b.n2b = p.take(H * 4);
  b.bytes = p.bytes();
  return b;
}
size_t embed_bytes(const model::VisionConfig &v) {
  const size_t H = static_cast<size_t>(v.hidden);
  return (H * static_cast<size_t>(v.patch_dim()) + static_cast<size_t>(v.num_pos) * H) * 2 + H * 4;
}
size_t merger_bytes(const model::VisionConfig &v) {
  const size_t M = static_cast<size_t>(v.merged_dim()), O = static_cast<size_t>(v.out_hidden);
  return (M * M + M + O * M + O) * 2 + 2 * static_cast<size_t>(v.hidden) * 4;
}
size_t weight_bytes(const model::VisionConfig &v) {
  return embed_bytes(v) + BlockStream::bytes_on_card(block_layout(v).bytes) + merger_bytes(v) + kWeightSlackBytesPerGroup * 2;
}

// The cards a tower runs on in a fabric of `cards`: only the matrix-unit attention takes a range of query rows, so a
// tower on oneDNN's fused attention (heads that kernel is not built for) runs every row on one card.
int tower_cards(const model::VisionConfig &v, int cards) { return k::vit_attention_xmx_takes(v.heads, v.head_dim()) ? cards : 1; }

int merge_group(const model::VisionConfig &v) { return v.merge * v.merge; }

// The tower's linear layers: the calls and the kernels prepared at load read their shapes here.
struct TowerLinears {
  k::VitLinearShape embed, qkv, proj, fc1, fc2, merger_fc1, merger_fc2;
};
TowerLinears tower_linears(const model::VisionConfig &v) {
  const int H = v.hidden, I = v.inter, P = v.patch_dim(), M = v.merged_dim(), O = v.out_hidden;
  return {.embed = {.n = H, .k = P, .lda = P, .ldo = H, .fp32_out = true},  // its bias: vit_embed_add's shift
          .qkv = {.n = 3 * H, .k = H, .lda = H, .ldo = 3 * H, .bias = true, .fp32_out = true},
          .proj = {.n = H, .k = H, .lda = H, .ldo = H, .bias = true, .residual = true, .fp32_out = true},
          .fc1 = {.n = I, .k = H, .lda = H, .ldo = I, .act = k::VitAct::gelu_tanh, .bias = true},
          .fc2 = {.n = H, .k = I, .lda = I, .ldo = H, .bias = true, .residual = true, .fp32_out = true},
          .merger_fc1 = {.n = M, .k = M, .lda = M, .ldo = M, .act = k::VitAct::gelu_erf, .bias = true},
          .merger_fc2 = {.n = O, .k = M, .lda = M, .ldo = O, .bias = true}};
}

// The card that card i sends its rows to at step d (1 .. n - 1) of an all-to-all copy over n cards: at each step every
// card sends to a different card and receives from a different one, where in card order every card would send to the
// same card first (measured on four B70s: 40.4 -> 21.2 ms of copies per 1024x1024 encode, 121.9 -> 63.6 ms at
// 2048x1536).
size_t rotated_peer(size_t i, size_t d, size_t n) { return (i + d) % n; }

// The cards an image of `patches` patches is split over on a tower of `tower_cards` cards: one per
// min_patches_per_card patches, at most one per merge group.
int split_cards(const model::VisionConfig &v, int patches, int tower_cards, int min_patches_per_card) {
  return std::clamp(std::min(patches / min_patches_per_card, patches / merge_group(v)), 1, tower_cards);
}

// The rows of the largest slice of an image split over `used` cards (encode's slices differ by one merge group at
// most).
int largest_slice(const model::VisionConfig &v, int patches, int used) {
  const int groups = patches / merge_group(v);
  return (groups + used - 1) / used * merge_group(v);
}

// The most rows one card holds over every image of up to max_patches patches: a smaller image runs on fewer cards, so
// its slice can be larger than the largest image's.
int card_rows_max(const model::VisionConfig &v, int max_patches, int tower_cards, int min_patches_per_card) {
  int most = 0;
  for (int n = merge_group(v); n <= max_patches; n += merge_group(v))
    most = std::max(most, largest_slice(v, n, split_cards(v, n, tower_cards, min_patches_per_card)));
  return most;
}

// The scratch one tower card holds, per buffer, for every image of up to max_patches patches: the card's own rows for
// everything but kv, which holds every row of the image (the other cards copy their rows in). The allocation and
// bytes_on() read the same sizes.
struct ScratchBytes {
  size_t rows = 0;     // [rows][hidden] bf16: the norm output and the attention output; each of the two hidden states has twice that (fp32)
  size_t q = 0;        // [rows][hidden]
  size_t kv = 0;       // [patches][2 x hidden]: k, then v
  size_t mlp = 0;      // [rows]: the MLP's hidden [inter] in bf16, before it the block's q / k / v projection [3 x hidden] in fp32
  size_t rope = 0;     // each of cos and sin: [rows][head_dim / 2] fp32
  size_t patches = 0;  // [rows][patch_dim]
  size_t pos_idx = 0;  // [rows][4] int32
  size_t pos_w = 0;    // [rows][4] bf16
  size_t merged = 0;   // [rows / merge^2][merged_dim]
  [[nodiscard]] size_t total() const { return 6 * rows + q + kv + mlp + 2 * rope + patches + pos_idx + pos_w + merged + kScratchSlackBytes; }
};
ScratchBytes scratch_bytes(const model::VisionConfig &v, int max_patches, int tower_cards, int min_patches_per_card) {
  const size_t r = static_cast<size_t>(card_rows_max(v, max_patches, tower_cards, min_patches_per_card)), H = static_cast<size_t>(v.hidden);
  return {.rows = r * H * 2,
          .q = r * H * 2,
          .kv = static_cast<size_t>(max_patches) * 2 * H * 2,
          .mlp = r * std::max(static_cast<size_t>(v.inter) * 2, 3 * H * 4),
          .rope = r * static_cast<size_t>(v.head_dim() / 2) * 4,
          .patches = r * static_cast<size_t>(v.patch_dim()) * 2,
          .pos_idx = r * 4 * 4,
          .pos_w = r * 4 * 2,
          .merged = r / static_cast<size_t>(merge_group(v)) * static_cast<size_t>(v.merged_dim()) * 2};
}

using Clock = std::chrono::steady_clock;
double ms_between(Clock::time_point a, Clock::time_point b) { return std::chrono::duration<double, std::milli>(b - a).count(); }

// The units an encode runs in (VisionTower::encode_advance), in order: the embedding, per block the q / k / v with
// their copies, the attention and the projection + MLP, then the merger with its copies.
enum class Unit : uint8_t { embed, qkv, attention, mlp, merge, done };
constexpr size_t kUnits = static_cast<size_t>(Unit::done);
// An attention unit's query rows are whole work-groups of vit_attention_xmx (32 items x 16 rows), so a cut leaves no
// partial group but the slice's last.
constexpr int kAttentionRowsQuantum = 512;
// An attention not timed yet in an image first runs this share of its rows; that unit's time then sizes the others.
constexpr int kFirstAttentionShare = 16;

}  // namespace

std::vector<float> pixel_shift(const model::Checkpoint &ck, const std::string &weight, const std::string &bias, int hidden, int patch_dim) {
  std::vector<uint16_t> w, b;
  read_tower_tensor(ck, weight, w, int64_t{hidden} * patch_dim);
  if (!bias.empty()) read_tower_tensor(ck, bias, b, hidden);
  std::vector<float> shift(static_cast<size_t>(hidden));
  for (size_t h = 0; h < shift.size(); ++h) {
    double sum = 0;
    for (size_t j = 0; j < static_cast<size_t>(patch_dim); ++j) sum += k::bf16_value(w[h * static_cast<size_t>(patch_dim) + j]);
    shift[h] = static_cast<float>((b.empty() ? 0.0 : k::bf16_value(b[h])) - sum);
  }
  return shift;
}

void read_tower_tensor(const model::Checkpoint &ck, const std::string &name, std::vector<uint16_t> &out, int64_t expect) {
  const model::TensorInfo &t = ck.at(name);
  if (t.dtype != model::DType::bf16) throw std::runtime_error("vision tower: " + name + " is " + t.dtype_str + " (bf16 expected)");
  if (t.numel() != expect) throw std::runtime_error("vision tower: " + name + " has " + std::to_string(t.numel()) + " elements, " + std::to_string(expect) + " expected");
  out.resize(static_cast<size_t>(t.numel()));
  const int fd = ::open(ck.shards()[t.shard].path.c_str(), O_RDONLY);
  if (fd < 0) throw std::runtime_error("vision tower: cannot open " + ck.shards()[t.shard].path);
  size_t done = 0;
  while (done < t.bytes) {
    const ssize_t r = ::pread(fd, reinterpret_cast<char *>(out.data()) + done, t.bytes - done, static_cast<off_t>(t.offset + done));
    if (r <= 0) {
      ::close(fd);
      throw std::runtime_error("vision tower: read failed for " + name);
    }
    done += static_cast<size_t>(r);
  }
  ::close(fd);
}

// What one encode job (a prepare() call, or an encode ahead in parts) encoded, summed for its log line.
struct VisionStore::EncodeLog {
  int images = 0, frames = 0;  // frames: a video's temporal patches
  int64_t patches = 0, tokens = 0;
  int width = 0, height = 0;  // the image's size at the tower, named when the job encoded one image
  EncodeTimes times{};  // the images' own times summed: the copies, the most cards one ran on, the op split
  double wall_ms = 0;   // the tower's wall time over the job's calls (images that ran at once overlap in times)
  double build_ms = 0;  // of it, oneDNN building kernels
  int parts = 0;        // the calls it ran in
  int at_once = 1;      // the most images the tower encoded at once
  util::ImageHostMs host{};

  void add(const model::VisionInput &in, int merge, const util::ImageHostMs &h, const EncodeTimes &t) {
    ++(in.video ? frames : images);
    patches += in.patches_n(), tokens += in.tokens(merge);
    width = in.width, height = in.height;
    times += t;
    host += h;
  }
  void print() const;
};

void VisionStore::EncodeLog::print() const {
  std::string what;  // "1 image of 4096x3072 px", "6 images", "2 images + 64 video frames"
  if (images == 1 && frames == 0) what = std::format("1 image of {}x{} px", width, height);
  else if (images > 0) what = std::format("{} images", images);
  if (frames > 0) what += std::format("{}{} video frames", what.empty() ? "" : " + ", frames);
  const EncodeTimes &t = times;
  std::string where = t.cards == 1 ? "on 1 card" : std::format("on {} cards (k / v rows between them {:.1f}, merged rows to every card {:.1f})", t.cards, t.exchange_ms, t.gather_ms);
  if (at_once > 1) where += std::format(", {} images at once", at_once);
  const std::string in_parts = parts > 1 ? std::format(" in {} parts", parts) : "";
  const util::ImageHostMs &h = host;
  std::fprintf(stderr, "%s\n",
               std::format("vision: encoded {} ({} patches -> {} tokens) in {:.1f} ms{} {}; oneDNN builds {:.1f} of it; on the host before: {:.1f} ms "
                           "(fetch {:.1f}, decode {:.1f}, resize {:.1f}, patchify {:.1f}, hash {:.1f})",
                           what, patches, tokens, wall_ms, in_parts, where, build_ms, h.total_ms(), h.fetch_ms, h.decode_ms, h.resize_ms, h.patchify_ms, h.hash_ms)
                   .c_str());
  if (!t.op_ms) return;
  std::string ops;  // "upload 1.2, embed 3.4, ..."
  for (size_t i = 0; i < kTowerOps; ++i) ops += std::format("{}{} {:.1f}", i ? ", " : "", tower_op_name(static_cast<TowerOp>(i)), (*t.op_ms)[i]);
  std::fprintf(stderr, "vision: encode profile, ms per op kind (a wait after every op): %s\n", ops.c_str());
}

std::string_view tower_op_name(TowerOp op) {
  static constexpr std::array<std::string_view, kTowerOps> kNames = {"upload", "embed", "norm", "qkv", "rope", "exchange",
                                                                     "attention", "proj", "mlp", "merger", "gather"};
  return kNames[static_cast<size_t>(op)];
}

EncodeTimes &EncodeTimes::operator+=(const EncodeTimes &o) {
  total_ms += o.total_ms, exchange_ms += o.exchange_ms, gather_ms += o.gather_ms, build_ms += o.build_ms;
  cards = std::max(cards, o.cards);
  parts += o.parts;
  if (o.op_ms) {
    if (!op_ms) op_ms.emplace();  // value-initialised: zeros
    for (size_t i = 0; i < kTowerOps; ++i) (*op_ms)[i] += (*o.op_ms)[i];
  }
  return *this;
}

// The profile's clock. On: after each op a host wait on its queue, and the wall time since the previous mark charged
// to the op's kind (consecutive marks split the encode's wall time between them; resume() at a part's start leaves
// the time between an encode's parts out). Off: nothing, no wait.
class VisionTower::OpClock {
 public:
  explicit OpClock(bool on) : on_(on), last_(Clock::now()) {}
  void resume() { last_ = Clock::now(); }
  void mark(sycl::queue &q, TowerOp op) {
    if (!on_) return;
    q.wait();
    const auto now = Clock::now();
    ms_[static_cast<size_t>(op)] += ms_between(last_, now);
    last_ = now;
  }
  [[nodiscard]] std::optional<std::array<double, kTowerOps>> result() const {
    if (!on_) return std::nullopt;
    return ms_;
  }

 private:
  bool on_ = false;
  Clock::time_point last_{};
  std::array<double, kTowerOps> ms_{};
};

struct VisionTower::Block {
  const bf16 *qkv_w, *qkv_b, *proj_w, *proj_b, *fc1_w, *fc1_b, *fc2_w, *fc2_b;
  const float *n1g, *n1b, *n2g, *n2b;
};

VisionTower::Block VisionTower::block_at(const char *bytes) const {
  const BlockLayout l = block_layout(vc_);
  const auto words = [&](size_t at) { return reinterpret_cast<const bf16 *>(bytes + at); };
  const auto norm = [&](size_t at) { return reinterpret_cast<const float *>(bytes + at); };
  return {.qkv_w = words(l.qkv_w), .qkv_b = words(l.qkv_b), .proj_w = words(l.proj_w), .proj_b = words(l.proj_b), .fc1_w = words(l.fc1_w), .fc1_b = words(l.fc1_b),
          .fc2_w = words(l.fc2_w), .fc2_b = words(l.fc2_b), .n1g = norm(l.n1g), .n1b = norm(l.n1b), .n2g = norm(l.n2g), .n2b = norm(l.n2b)};
}

// One card's copy of the tower and its scratch. Buffers of [rows] hold the card's own rows of an image (row 0 = the
// slice's first patch); kv holds every row of the image at its own index.
struct VisionTower::Card {
  int c = 0;
  bf16 *patch_w = nullptr, *pos = nullptr;
  float *patch_shift = nullptr;  // [hidden]: the patch embedding's bias - its weights' row sums (vit_embed_add)
  float *mn_g = nullptr, *mn_b = nullptr;
  bf16 *m1_w = nullptr, *m1_b = nullptr, *m2_w = nullptr, *m2_b = nullptr;
  float *x[2] = {};  // [rows][hidden]: the state the blocks add to
  bf16 *xn = nullptr, *o = nullptr;  // [rows][hidden]
  bf16 *h = nullptr;  // [rows][inter]: the MLP's hidden; [rows][3 x hidden] fp32 before it: the block's q / k / v projection
  bf16 *q = nullptr, *kv = nullptr;  // [rows][hidden]; [patches][2 x hidden], k then v
  float *centre = nullptr;           // [hidden]: vit_key_centre
  bf16 *patches = nullptr, *pw = nullptr, *mrg = nullptr;
  int32_t *idx = nullptr;
  float *cs = nullptr, *sn = nullptr;
  float *attn_scale = nullptr;  // hd^-0.5 for vit_attention (it reads it on the device); only where that kernel runs
};

size_t VisionTower::bytes_on(const model::VisionConfig &v, int max_patches, int cards, int c, const VisionTowerOptions &opts) {
  const int tower = tower_cards(v, cards);
  if (c >= tower) return 0;
  return weight_bytes(v) + scratch_bytes(v, max_patches, tower, opts.min_patches_per_card).total();
}

size_t VisionTower::bytes(int c) const { return bytes_on(vc_, max_patches_, static_cast<int>(fab_.size()), c, opts_); }

int VisionTower::cards_for(int patches) const { return split_cards(vc_, patches, static_cast<int>(cards_.size()), opts_.min_patches_per_card); }

VisionTower::VisionTower(Fabric &fab, const model::Checkpoint &ck, const model::VisionConfig &vc, int max_patches, VisionTowerOptions opts)
    : fab_(fab), vc_(vc), max_patches_(max_patches), opts_(opts), xmx_attention_(k::vit_attention_xmx_takes(vc.heads, vc.head_dim())) {
  if (!vc.present) throw std::invalid_argument("vision tower: the checkpoint has no vision_config");
  if (opts.min_patches_per_card < 1) throw std::invalid_argument("vision tower: min_patches_per_card " + std::to_string(opts.min_patches_per_card) + " (at least 1)");
  for (int c = 0; c < tower_cards(vc, static_cast<int>(fab.size())); ++c) {
    cards_.push_back(std::make_unique<Card>());
    cards_.back()->c = c;
  }
  load_weights(ck);
  alloc_scratch();
  prepare_linears();
}

// oneDNN generates a GPU kernel the first time a linear meets a range of row counts. Generated inside an encode, they
// held one part far over its budget while other streams waited (the first image of each new size) and were most of a
// small image's encode; here every card generates them at load, one thread each, for every row count it can meet.
void VisionTower::prepare_linears() {
  const TowerLinears L = tower_linears(vc_);
  const std::array trunk{L.embed, L.qkv, L.proj, L.fc1, L.fc2};
  const std::array merger{L.merger_fc1, L.merger_fc2};
  const int rows = card_rows_max(vc_, max_patches_, static_cast<int>(cards_.size()), opts_.min_patches_per_card);
  const auto t0 = Clock::now();
  std::vector<std::exception_ptr> errors(cards_.size());
  {
    std::vector<std::jthread> threads;
    for (size_t i = 0; i < cards_.size(); ++i)
      threads.emplace_back([&, i] {
        try {
          sycl::queue &q = fab_.compute(static_cast<size_t>(cards_[i]->c));
          k::vit_linear_prepare(q, trunk, rows);
          k::vit_linear_prepare(q, merger, rows / merge_group(vc_));
        } catch (...) {
          errors[i] = std::current_exception();
        }
      });
  }
  for (const std::exception_ptr &e : errors)
    if (e) std::rethrow_exception(e);
  std::fprintf(stderr, "%s\n",
               std::format("vision: oneDNN kernels of the tower's linears for 1 .. {} rows per card made on {} card{} in {:.0f} ms", rows, cards_.size(),
                           cards_.size() == 1 ? "" : "s", ms_between(t0, Clock::now()))
                   .c_str());
}

VisionTower::~VisionTower() {
  wait_cards(cards_.size());
  for (void *p : owned_) fab_.release(p);
}

void *VisionTower::device_alloc(int c, size_t bytes) {
  void *p = fab_.alloc(static_cast<size_t>(c), std::max<size_t>(bytes, 4096));
  if (!p) throw std::runtime_error("vision tower: out of device memory on card " + std::to_string(c));
  owned_.push_back(p);
  return p;
}

void VisionTower::wait_cards(size_t used) {
  for (size_t i = 0; i < used; ++i) fab_.compute(static_cast<size_t>(cards_[i]->c)).wait();
}

void VisionTower::load_weights(const model::Checkpoint &ck) {
  const int64_t H = vc_.hidden, I = vc_.inter, M = vc_.merged_dim(), O = vc_.out_hidden;
  std::vector<uint16_t> buf;
  // One tensor read once and copied to every tower card: [card] -> its copy.
  auto bf16_on_cards = [&](const std::string &name, int64_t n) {
    read_tower_tensor(ck, "model.visual." + name, buf, n);
    std::vector<bf16 *> out;
    for (const auto &C : cards_) {
      out.push_back(static_cast<bf16 *>(device_alloc(C->c, buf.size() * 2)));
      fab_.compute(static_cast<size_t>(C->c)).memcpy(out.back(), buf.data(), buf.size() * 2);
    }
    wait_cards(cards_.size());  // buf takes the next tensor
    return out;
  };
  auto f32_on_cards = [&](const std::string &name, int64_t n) {  // the norms' gamma and beta, widened for the norm kernel
    read_tower_tensor(ck, "model.visual." + name, buf, n);
    std::vector<float> f(buf.size());
    for (size_t i = 0; i < buf.size(); ++i) f[i] = k::bf16_value(buf[i]);
    std::vector<float *> out;
    for (const auto &C : cards_) {
      out.push_back(static_cast<float *>(device_alloc(C->c, f.size() * 4)));
      fab_.compute(static_cast<size_t>(C->c)).memcpy(out.back(), f.data(), f.size() * 4);
    }
    wait_cards(cards_.size());
    return out;
  };
  const auto patch_w = bf16_on_cards("patch_embed.proj.weight", H * vc_.patch_dim());
  const std::vector<float> shift = pixel_shift(ck, "model.visual.patch_embed.proj.weight", "model.visual.patch_embed.proj.bias", vc_.hidden, vc_.patch_dim());
  const auto pos = bf16_on_cards("pos_embed.weight", vc_.num_pos * H);
  const BlockLayout l = block_layout(vc_);
  stream_ = std::make_unique<BlockStream>(fab_, cards_.size(), l.bytes, vc_.depth);
  for (int b = 0; b < vc_.depth; ++b) {
    const auto words = [&](const char *name, int64_t n, size_t at) {
      read_tower_tensor(ck, "model.visual.blocks." + std::to_string(b) + "." + name, buf, n);
      std::memcpy(stream_->host(b) + at, buf.data(), buf.size() * 2);
    };
    const auto norm = [&](const char *name, size_t at) {
      read_tower_tensor(ck, "model.visual.blocks." + std::to_string(b) + "." + name, buf, H);
      std::ranges::transform(buf, reinterpret_cast<float *>(stream_->host(b) + at), [](uint16_t v) { return k::bf16_value(v); });
    };
    norm("norm1.weight", l.n1g), norm("norm1.bias", l.n1b), norm("norm2.weight", l.n2g), norm("norm2.bias", l.n2b);
    words("attn.qkv.weight", 3 * H * H, l.qkv_w), words("attn.qkv.bias", 3 * H, l.qkv_b);
    words("attn.proj.weight", H * H, l.proj_w), words("attn.proj.bias", H, l.proj_b);
    words("mlp.linear_fc1.weight", I * H, l.fc1_w), words("mlp.linear_fc1.bias", I, l.fc1_b);
    words("mlp.linear_fc2.weight", H * I, l.fc2_w), words("mlp.linear_fc2.bias", H, l.fc2_b);
  }
  const auto mn_g = f32_on_cards("merger.norm.weight", H), mn_b = f32_on_cards("merger.norm.bias", H);
  const auto m1_w = bf16_on_cards("merger.linear_fc1.weight", M * M), m1_b = bf16_on_cards("merger.linear_fc1.bias", M);
  const auto m2_w = bf16_on_cards("merger.linear_fc2.weight", O * M), m2_b = bf16_on_cards("merger.linear_fc2.bias", O);
  for (size_t i = 0; i < cards_.size(); ++i) {
    Card &C = *cards_[i];
    C.patch_w = patch_w[i], C.pos = pos[i];
    C.patch_shift = static_cast<float *>(device_alloc(C.c, shift.size() * 4));
    fab_.compute(static_cast<size_t>(C.c)).memcpy(C.patch_shift, shift.data(), shift.size() * 4).wait();
    C.mn_g = mn_g[i], C.mn_b = mn_b[i];
    C.m1_w = m1_w[i], C.m1_b = m1_b[i], C.m2_w = m2_w[i], C.m2_b = m2_b[i];
  }
}

void VisionTower::alloc_scratch() {
  const ScratchBytes sb = scratch_bytes(vc_, max_patches_, static_cast<int>(cards_.size()), opts_.min_patches_per_card);
  for (const auto &Cp : cards_) {
    Card &C = *Cp;
    for (auto &x : C.x) x = static_cast<float *>(device_alloc(C.c, 2 * sb.rows));
    C.xn = static_cast<bf16 *>(device_alloc(C.c, sb.rows));
    C.o = static_cast<bf16 *>(device_alloc(C.c, sb.rows));
    C.q = static_cast<bf16 *>(device_alloc(C.c, sb.q));
    C.kv = static_cast<bf16 *>(device_alloc(C.c, sb.kv));
    C.centre = static_cast<float *>(device_alloc(C.c, static_cast<size_t>(vc_.hidden) * 4));
    C.h = static_cast<bf16 *>(device_alloc(C.c, sb.mlp));
    C.cs = static_cast<float *>(device_alloc(C.c, sb.rope));
    C.sn = static_cast<float *>(device_alloc(C.c, sb.rope));
    C.patches = static_cast<bf16 *>(device_alloc(C.c, sb.patches));
    C.idx = static_cast<int32_t *>(device_alloc(C.c, sb.pos_idx));
    C.pw = static_cast<bf16 *>(device_alloc(C.c, sb.pos_w));
    C.mrg = static_cast<bf16 *>(device_alloc(C.c, sb.merged));
    if (!xmx_attention_) {
      C.attn_scale = static_cast<float *>(device_alloc(C.c, sizeof(float)));
      const float attn_scale = 1.f / std::sqrt(static_cast<float>(vc_.head_dim()));
      fab_.compute(static_cast<size_t>(C.c)).memcpy(C.attn_scale, &attn_scale, sizeof attn_scale).wait();
    }
  }
  // the other cards copy their rows' k / v into every card's buffer: mapped for them now, not at the first image
  if (cards_.size() > 1)
    for (const auto &C : cards_) fab_.ready_for_peer_copies(static_cast<size_t>(C->c), C->kv);
}

void VisionTower::upload_rows(Card &C, const model::VisionInput &in, RowSlice s, OpClock &ops) {
  sycl::queue &q = fab_.compute(static_cast<size_t>(C.c));
  const size_t begin = static_cast<size_t>(s.begin), rows = static_cast<size_t>(s.rows), pd = static_cast<size_t>(vc_.patch_dim());
  const size_t angles = static_cast<size_t>(vc_.head_dim() / 2), pos_taps = 4;
  q.memcpy(C.patches, in.patches.data() + begin * pd, rows * pd * 2);
  q.memcpy(C.idx, in.pos_idx.data() + begin * pos_taps, rows * pos_taps * 4);
  q.memcpy(C.pw, in.pos_w.data() + begin * pos_taps, rows * pos_taps * 2);
  q.memcpy(C.cs, in.rope_cos.data() + begin * angles, rows * angles * 4);
  q.memcpy(C.sn, in.rope_sin.data() + begin * angles, rows * angles * 4);
  ops.mark(q, TowerOp::upload);
}

void VisionTower::embed_rows(Card &C, RowSlice s, OpClock &ops) {
  sycl::queue &q = fab_.compute(static_cast<size_t>(C.c));
  const int H = vc_.hidden;
  k::vit_pixels(q, static_cast<size_t>(s.rows) * static_cast<size_t>(vc_.patch_dim()), C.patches);
  k::vit_linear(q, s.rows, tower_linears(vc_).embed, C.patches, C.patch_w, nullptr, nullptr, C.x[0]);
  k::vit_embed_add(q, s.rows, H, kPixelScale, C.patch_shift, C.pos, C.idx, C.pw, C.x[0]);
  ops.mark(q, TowerOp::embed);
}

// Where a block's q / k / v sit for the attention: q of the card's rows, k / v of every row of the image.
struct VisionTower::QkvViews {
  k::VitRows<bf16> q, kv;
  bool centred = false;
};

// q goes to the card's q and k / v to the image's rows of kv, contiguous, so one copy per card moves a split image's to
// the others. The keys of an image on one card are centred; a split image's cards would each need the others' mean.
VisionTower::QkvViews VisionTower::qkv_views(const Card &C, bool split) const {
  const int H = vc_.hidden;
  return {.q = {.data = C.q, .row_words = H}, .kv = {.data = C.kv, .row_words = 2 * H}, .centred = !split};
}

// One image's encode under way: the cards it runs on, where it is, and what its units took so far (every block runs
// the same shapes, so a unit timed in one block predicts it in the next).
struct VisionTower::Job {
  explicit Job(bool profile) : ops(profile) {}
  uint64_t tag = 0;
  const model::VisionInput *in = nullptr;
  std::vector<void *> dst;
  int N = 0;
  std::vector<size_t> cards;  // the tower cards its slices run on: slice i on cards_[cards[i]]
  std::vector<RowSlice> slices;
  std::vector<QkvViews> at;
  OpClock ops;
  EncodeTimes t{};
  double built0_ms = 0;  // vit_build_totals at its start
  Unit next = Unit::embed;
  int block = 0;
  int attn_row = 0;         // the block's attention: the query rows below it (from each slice's start) are done
  bool attn_cut = false;    // the attention kernel takes ranges of query rows (else one unit per block)
  std::array<std::optional<double>, kUnits> unit_ms{};  // the last time of each kind
  std::optional<double> attn_row_ms;                    // a cut attention's time per query row of a card
  // The part under way (VisionTower::encode_advance): the predicted time of the units it queued, whether it queued
  // one yet, whether it takes more.
  double part_ms = 0;
  bool part_empty = true, part_open = false;

  void begin_part() { part_ms = 0, part_empty = true, part_open = true; }
  [[nodiscard]] int slice_rows_max() const {
    int most = 0;
    for (const RowSlice &s : slices) most = std::max(most, s.rows);
    return most;
  }
  [[nodiscard]] bool cut_attention_next() const { return next == Unit::attention && attn_cut; }
  [[nodiscard]] bool next_seen() const { return cut_attention_next() ? attn_row_ms.has_value() : unit_ms[static_cast<size_t>(next)].has_value(); }
  // Whether the next unit runs in this part (nullopt: it waits for the next part), with the query rows it takes when
  // it is an attention (0 otherwise). left_ms: the part's time left; nullopt: the encode runs whole. A unit not timed
  // yet runs only as a part's first; a cut attention takes the whole work-groups its time per row fits in left_ms (as
  // a part's first at least one group; the image's first attention a kFirstAttentionShare of its rows).
  [[nodiscard]] std::optional<int> admit(std::optional<double> left_ms) const {
    const int rows_left = next == Unit::attention ? slice_rows_max() - attn_row : 0;
    if (!left_ms) return rows_left;
    if (!cut_attention_next()) {
      const std::optional<double> ms = unit_ms[static_cast<size_t>(next)];
      if (part_empty || (ms && *ms <= *left_ms)) return rows_left;
      return std::nullopt;
    }
    if (!attn_row_ms) {
      if (!part_empty) return std::nullopt;
      const int share = (slice_rows_max() + kFirstAttentionShare - 1) / kFirstAttentionShare;
      return std::min(rows_left, (share + kAttentionRowsQuantum - 1) / kAttentionRowsQuantum * kAttentionRowsQuantum);
    }
    const int fit = static_cast<int>(*left_ms / *attn_row_ms) / kAttentionRowsQuantum * kAttentionRowsQuantum;
    if (fit <= 0 && !part_empty) return std::nullopt;
    return std::min(rows_left, std::max(fit, kAttentionRowsQuantum));
  }
  void learn(Unit u, double ms, int attn_rows) {
    if (u == Unit::attention && attn_cut) attn_row_ms = ms / attn_rows;
    else unit_ms[static_cast<size_t>(u)] = ms;
  }
  // the next unit's time from its earlier blocks (next_seen())
  [[nodiscard]] double predicted_ms(int attn_rows) const { return cut_attention_next() ? *attn_row_ms * attn_rows : *unit_ms[static_cast<size_t>(next)]; }
};

VisionTower::Card &VisionTower::card_of(const Job &j, size_t slice) { return *cards_[j.cards[slice]]; }

void VisionTower::wait_job(const Job &j) {
  for (const size_t i : j.cards) fab_.compute(static_cast<size_t>(cards_[i]->c)).wait();
}

std::vector<size_t> VisionTower::free_cards() const {
  std::vector<bool> busy(cards_.size());
  for (const auto &j : jobs_)
    for (const size_t i : j->cards) busy[i] = true;
  std::vector<size_t> free;
  for (size_t i = 0; i < cards_.size(); ++i)
    if (!busy[i]) free.push_back(i);
  return free;
}

// The card's rows of the block's q / k / v, rotated, to where `at` puts them. The projection is one call into the
// MLP's scratch (free until the MLP); cut by output columns oneDNN would sum the rows of small images in another order.
void VisionTower::qkv_rows(Card &C, const Block &B, RowSlice s, const QkvViews &at, OpClock &ops) {
  sycl::queue &q = fab_.compute(static_cast<size_t>(C.c));
  const int H = vc_.hidden;
  auto *qkv = reinterpret_cast<float *>(C.h);
  const float *centre = at.centred ? C.centre : nullptr;
  const k::VitRows<bf16> own_kv{.data = at.kv.data + static_cast<size_t>(s.begin) * static_cast<size_t>(at.kv.row_words), .row_words = at.kv.row_words};
  k::vit_layer_norm(q, s.rows, H, C.x[0], B.n1g, B.n1b, kLnEps, C.xn);
  ops.mark(q, TowerOp::norm);
  k::vit_linear(q, s.rows, tower_linears(vc_).qkv, C.xn, B.qkv_w, B.qkv_b, nullptr, qkv);
  ops.mark(q, TowerOp::qkv);
  if (centre) k::vit_key_centre(q, s.rows, vc_.heads, vc_.head_dim(), C.cs, C.sn, qkv, 3 * H, C.centre);
  k::vit_rope(q, s.rows, vc_.heads, vc_.head_dim(), C.cs, C.sn, qkv, 3 * H, centre, at.q, own_kv);
  ops.mark(q, TowerOp::rope);
}

// Every card's rows of k / v into every other card's kv, at the same rows (q stays: a card's attention reads only its
// own query rows). Two host waits order it: the first holds the copies until every card has written its own rows AND
// finished the previous block's attention, which read the rows these copies overwrite; the second holds every
// attention until all rows have arrived. The copies are made by the sending card's queue, the job's card i's d-th copy
// to its card rotated_peer(i, d, n). Only the job's cards wait: another image on other cards runs on.
void VisionTower::exchange_kv(Job &j) {
  const size_t n = j.slices.size();
  if (n < 2) return;
  wait_job(j);
  const auto copies_t0 = Clock::now();
  const size_t row_words = static_cast<size_t>(2) * vc_.hidden;
  for (size_t i = 0; i < n; ++i) {
    const size_t at = static_cast<size_t>(j.slices[i].begin) * row_words, bytes = static_cast<size_t>(j.slices[i].rows) * row_words * 2;
    const Card &from = card_of(j, i);
    sycl::queue &q = fab_.compute(static_cast<size_t>(from.c));
    for (size_t d = 1; d < n; ++d) q.memcpy(card_of(j, rotated_peer(i, d, n)).kv + at, from.kv + at, bytes);
  }
  wait_job(j);
  j.t.exchange_ms += ms_between(copies_t0, Clock::now());
  j.ops.mark(fab_.compute(static_cast<size_t>(card_of(j, 0).c)), TowerOp::exchange);
}

void VisionTower::attend_rows(Card &C, int N, RowSlice s, int first, int rows, const QkvViews &at, OpClock &ops) {
  sycl::queue &q = fab_.compute(static_cast<size_t>(C.c));
  const size_t row_words = static_cast<size_t>(vc_.hidden);
  if (xmx_attention_) {
    const k::VitRows<bf16> q_rows{.data = at.q.data + static_cast<size_t>(first) * static_cast<size_t>(at.q.row_words), .row_words = at.q.row_words};
    k::vit_attention_xmx(q, N, vc_.heads, vc_.head_dim(), q_rows, at.kv, C.o + static_cast<size_t>(first) * row_words, s.begin + first, rows);
  } else {
    if (first != 0 || rows != s.rows) throw std::logic_error("vision tower: the fused attention runs every row of the image at once");
    k::vit_attention(q, N, N, vc_.heads, vc_.head_dim(), at.q, at.kv, C.attn_scale, C.o);  // one card: the slice is the image
  }
  ops.mark(q, TowerOp::attention);
}

sycl::event VisionTower::proj_mlp_rows(Card &C, const Block &B, RowSlice s, OpClock &ops) {
  sycl::queue &q = fab_.compute(static_cast<size_t>(C.c));
  const int H = vc_.hidden, M = s.rows;
  const TowerLinears L = tower_linears(vc_);
  // the hidden state stays in x[0]: the attention's residual sum goes to x[1], the MLP's back to x[0]
  float *x = C.x[0], *y = C.x[1];
  k::vit_linear(q, M, L.proj, C.o, B.proj_w, B.proj_b, x, y);
  ops.mark(q, TowerOp::proj);
  k::vit_layer_norm(q, M, H, y, B.n2g, B.n2b, kLnEps, C.xn);
  ops.mark(q, TowerOp::norm);
  k::vit_linear(q, M, L.fc1, C.xn, B.fc1_w, B.fc1_b, nullptr, C.h);
  const sycl::event last = k::vit_linear(q, M, L.fc2, C.h, B.fc2_w, B.fc2_b, y, x);
  ops.mark(q, TowerOp::mlp);
  return last;
}

// The card's rows through the merger into `tokens`: its slice's first merged token in the card's image rows.
void VisionTower::merge_rows(Card &C, RowSlice s, void *tokens, OpClock &ops) {
  sycl::queue &q = fab_.compute(static_cast<size_t>(C.c));
  const int T = s.rows / merge_group(vc_);
  const TowerLinears L = tower_linears(vc_);
  k::vit_layer_norm(q, s.rows, vc_.hidden, C.x[0], C.mn_g, C.mn_b, kLnEps, C.xn);  // per patch, then [T][merge^2 x hidden]
  k::vit_linear(q, T, L.merger_fc1, C.xn, C.m1_w, C.m1_b, nullptr, C.mrg);
  k::vit_linear(q, T, L.merger_fc2, C.mrg, C.m2_w, C.m2_b, nullptr, static_cast<bf16 *>(tokens));
  ops.mark(q, TowerOp::merger);
}

// Each card's merged tokens into every other card's image rows (cards the image did not run on too), by the card's
// queue once every card of the job has its merger done; rotated like the k / v exchange, so no card takes every first
// copy.
void VisionTower::gather_tokens(Job &j) {
  wait_job(j);
  const auto copies_t0 = Clock::now();
  const size_t token_bytes = static_cast<size_t>(vc_.out_hidden) * 2;
  for (size_t i = 0; i < j.slices.size(); ++i) {
    const size_t at = static_cast<size_t>(j.slices[i].begin / merge_group(vc_)) * token_bytes;
    const size_t bytes = static_cast<size_t>(j.slices[i].rows / merge_group(vc_)) * token_bytes;
    const size_t from = static_cast<size_t>(card_of(j, i).c);
    for (size_t d = 1; d < j.dst.size(); ++d) {
      const size_t to = rotated_peer(from, d, j.dst.size());
      fab_.compute(from).memcpy(static_cast<char *>(j.dst[to]) + at, static_cast<const char *>(j.dst[from]) + at, bytes);
    }
  }
  wait_job(j);
  j.t.gather_ms = ms_between(copies_t0, Clock::now());
  j.ops.mark(fab_.compute(static_cast<size_t>(card_of(j, 0).c)), TowerOp::gather);
}

void VisionTower::run_unit(Job &j, int attn_rows) {
  switch (j.next) {
    case Unit::embed:
      for (size_t i = 0; i < j.slices.size(); ++i) {
        upload_rows(card_of(j, i), *j.in, j.slices[i], j.ops);
        embed_rows(card_of(j, i), j.slices[i], j.ops);
      }
      j.next = Unit::qkv;
      break;
    case Unit::qkv:
      for (size_t i = 0; i < j.slices.size(); ++i) qkv_rows(card_of(j, i), block_at(stream_->bring(j.cards[i], j.block)), j.slices[i], j.at[i], j.ops);
      exchange_kv(j);
      j.attn_row = 0;
      j.next = Unit::attention;
      break;
    case Unit::attention:
      for (size_t i = 0; i < j.slices.size(); ++i)
        if (const int rows = std::min(attn_rows, j.slices[i].rows - j.attn_row); rows > 0) attend_rows(card_of(j, i), j.N, j.slices[i], j.attn_row, rows, j.at[i], j.ops);
      j.attn_row += attn_rows;
      if (j.attn_row >= j.slice_rows_max()) j.next = Unit::mlp;
      break;
    case Unit::mlp:
      for (size_t i = 0; i < j.slices.size(); ++i)
        stream_->done(j.cards[i], j.block, proj_mlp_rows(card_of(j, i), block_at(stream_->at(j.cards[i], j.block)), j.slices[i], j.ops));
      j.next = ++j.block < vc_.depth ? Unit::qkv : Unit::merge;
      break;
    case Unit::merge: {
      const size_t token_bytes = static_cast<size_t>(vc_.out_hidden) * 2;
      for (size_t i = 0; i < j.slices.size(); ++i) {
        Card &C = card_of(j, i);
        merge_rows(C, j.slices[i], static_cast<char *>(j.dst[static_cast<size_t>(C.c)]) + static_cast<size_t>(j.slices[i].begin / merge_group(vc_)) * token_bytes, j.ops);
      }
      gather_tokens(j);
      j.next = Unit::done;
      break;
    }
    case Unit::done:
      throw std::logic_error("vision tower: a unit past the encode's end");
  }
}

bool VisionTower::can_begin(int patches) const { return static_cast<int>(free_cards().size()) >= cards_for(patches); }

void VisionTower::encode_begin(const model::VisionInput &in, const std::vector<void *> &dst, uint64_t tag) {
  const int N = in.patches_n(), group = merge_group(vc_);
  if (N > max_patches_ || N % group) throw std::invalid_argument("vision tower: " + std::to_string(N) + " patches (at most " + std::to_string(max_patches_) + ")");
  if (dst.size() != fab_.size())
    throw std::invalid_argument("vision tower: rows on " + std::to_string(dst.size()) + " cards, the fabric has " + std::to_string(fab_.size()));
  const int used = cards_for(N), groups = N / group;
  const std::vector<size_t> free = free_cards();
  if (static_cast<int>(free.size()) < used)
    throw std::logic_error("vision tower: an image of " + std::to_string(N) + " patches needs " + std::to_string(used) + " free cards, " + std::to_string(free.size()) +
                           " are free (check can_begin first)");
  auto j = std::make_unique<Job>(opts_.profile);
  j->tag = tag;
  j->in = &in;
  j->dst = dst;
  j->N = N;
  j->built0_ms = k::vit_build_totals().ms;
  j->attn_cut = xmx_attention_;
  j->cards.assign(free.begin(), free.begin() + used);
  for (int i = 0; i < used; ++i) {
    const int g0 = groups * i / used, g1 = groups * (i + 1) / used;
    j->slices.push_back({.begin = g0 * group, .rows = (g1 - g0) * group});
    j->at.push_back(qkv_views(card_of(*j, static_cast<size_t>(i)), used > 1));
  }
  j->t.cards = used;
  jobs_.push_back(std::move(j));
}

// The part's time so far is the predicted time of the units queued in it: a unit timed in an earlier block is queued
// without a wait; one not timed yet is waited for and ends the job's part (its time sizes the next parts).
bool VisionTower::step_job(Job &j, double budget_ms) {
  const bool whole = budget_ms <= 0;
  if (j.next == Unit::done) return false;
  const std::optional<int> attn_rows = j.admit(whole ? std::nullopt : std::optional(budget_ms - j.part_ms));
  if (!attn_rows) return false;
  const Unit u = j.next;
  const bool seen = j.next_seen();
  const double predicted_ms = seen && !whole ? j.predicted_ms(*attn_rows) : 0;
  const double built0_ms = k::vit_build_totals().ms;
  const auto u0 = Clock::now();
  run_unit(j, *attn_rows);
  j.part_empty = false;
  if (whole) return true;
  if (seen) {
    j.part_ms += predicted_ms;
    return true;
  }
  wait_job(j);  // the job's cards were idle when its part began: the wait times this unit alone
  // what it learns leaves out oneDNN's builds for a new image size: the image's later blocks do not build again
  j.learn(u, ms_between(u0, Clock::now()) - (k::vit_build_totals().ms - built0_ms), *attn_rows);
  return false;
}

void VisionTower::finish_job(std::unique_ptr<Job> j) {
  j->t.build_ms = k::vit_build_totals().ms - j->built0_ms;
  j->t.op_ms = j->ops.result();
  last_ = j->t;
  finished_.push_back({.tag = j->tag, .times = std::move(j->t)});
}

bool VisionTower::resize(const util::Image &img, int64_t max_pixels, util::Image &out, std::string &err) const {
  return model::resize_image(vc_, img, max_pixels, out, err);
}

void VisionTower::patchify(std::span<const util::Image> frames, model::VisionInput &out) const {
  if (frames.size() > 1) model::preprocess_frames(vc_, frames[0], frames[1], out);
  else model::patchify_image(vc_, frames[0], out);
}

bool VisionTower::encode_advance(double budget_ms) {
  if (jobs_.empty()) throw std::logic_error("vision tower: encode_advance without an encode under way");
  const auto t0 = Clock::now();
  for (const auto &j : jobs_) {
    j->ops.resume();
    j->begin_part();
  }
  // one unit of each job in turn: the host queues a job's unit while the cards of the others run theirs
  for (bool queued = true; queued;) {
    queued = false;
    for (const auto &j : jobs_) {
      if (!j->part_open) continue;
      j->part_open = step_job(*j, budget_ms);
      queued = queued || j->part_open;
    }
  }
  if (budget_ms > 0)
    for (const auto &j : jobs_) wait_job(*j);  // a part ends with the cards idle, so the work between parts starts at once
  const double part_ms = ms_between(t0, Clock::now());
  for (auto it = jobs_.begin(); it != jobs_.end();) {
    (*it)->t.total_ms += part_ms;
    ++(*it)->t.parts;
    if ((*it)->next != Unit::done) {
      ++it;
      continue;
    }
    finish_job(std::move(*it));
    it = jobs_.erase(it);
  }
  return jobs_.empty();
}

std::vector<ImageTower::Finished> VisionTower::take_finished() { return std::exchange(finished_, {}); }

void VisionTower::encode_drop() {
  if (jobs_.empty()) return;
  wait_cards(cards_.size());  // the units already queued finish before the scratch is free
  jobs_.clear();
}

void VisionTower::encode(const model::VisionInput &in, const std::vector<void *> &dst) {
  if (!jobs_.empty()) throw std::logic_error("vision tower: encode() while encodes are under way");
  encode_begin(in, dst);
  if (!encode_advance(0)) throw std::logic_error("vision tower: an encode run whole stopped early");
  finished_.pop_back();  // its own: the caller reads last_times()
}

// ---- the store ----------------------------------------------------------------------------------------------------

VisionStore::Lease::~Lease() {
  if (store) store->release(key);
}

VisionStore::VisionStore(Fabric &fab, std::unique_ptr<ImageTower> tower, const model::VisionConfig &vc, int64_t vocab, int64_t rows)
    : fab_(fab), tower_(std::move(tower)), vc_(vc), vocab_(vocab), rows_(rows) {
  next_base_ = vocab;
  for (size_t c = 0; c < fab.size(); ++c) {  // every card's embedding gather reads the rows
    void *p = fab_.alloc(c, pool_bytes(vc, rows));
    if (!p) {
      for (void *q : pool_) fab_.release(q);  // the destructor does not run for a constructor that throws
      throw std::runtime_error("vision store: out of device memory for the image rows on card " + std::to_string(c));
    }
    pool_.push_back(p);
  }
  // the tower's cards copy the merged rows into every card's pool: mapped for them now, not at the first image
  if (fab.size() > 1)
    for (size_t c = 0; c < fab.size(); ++c) fab_.ready_for_peer_copies(c, pool_[c]);
}

VisionStore::~VisionStore() {
  wait_cards();
  for (void *p : pool_) fab_.release(p);
}

void VisionStore::wait_cards() {
  for (size_t c = 0; c < pool_.size(); ++c) fab_.compute(c).wait();
}

size_t VisionStore::pixel_bytes(const Entry &e) {
  size_t n = 0;
  for (const util::Image &f : e.frames) n += f.rgb.size();
  return n;
}

std::shared_ptr<VisionStore::Lease> VisionStore::lease_of(uint64_t key, Entry &e) {
  ++e.refs;
  e.seen = ++tick_;
  auto lease = std::make_shared<Lease>();
  lease->base = e.base, lease->tokens = e.tokens, lease->store = this, lease->key = key;
  return lease;
}

void VisionStore::release(uint64_t key) {
  const std::lock_guard<std::mutex> lk(mu_);
  --by_key_.at(key).refs;
  drop_pixels();
}

void VisionStore::drop_pixels() {
  while (pixels_ > kPixelBytes) {
    Entry *oldest = nullptr;
    for (auto &[key, e] : by_key_)
      if (e.refs == 0 && !e.frames.empty() && (!oldest || e.seen < oldest->seen)) oldest = &e;
    if (!oldest) return;
    pixels_ -= pixel_bytes(*oldest);
    oldest->frames.clear();
  }
}

void VisionStore::remember(const util::Sha256::Digest &file, int64_t base) {
  const std::lock_guard<std::mutex> lk(mu_);
  if (by_key_.contains(static_cast<uint64_t>(base))) by_file_[file] = static_cast<uint64_t>(base);
}

std::shared_ptr<VisionStore::Lease> VisionStore::find(const util::Sha256::Digest &file) {
  const std::lock_guard<std::mutex> lk(mu_);
  const auto it = by_file_.find(file);
  if (it == by_file_.end()) return nullptr;
  Entry &e = by_key_.at(it->second);
  if (e.frames.empty()) return nullptr;
  ++stats_.images, ++stats_.hits;
  return lease_of(it->second, e);
}

std::shared_ptr<VisionStore::Lease> VisionStore::add(std::vector<util::Image> &&frames, std::string &err, const util::ImageHostMs &host) {
  const util::Image &im = frames.at(0);
  const int cell = vc_.patch * vc_.merge, gh = im.h / cell, gw = im.w / cell, tokens = gh * gw;
  const auto hash_t0 = Clock::now();
  const util::Sha256::Digest content = model::content_hash(frames);
  util::ImageHostMs spent = host;
  spent.hash_ms = ms_between(hash_t0, Clock::now());
  const std::lock_guard<std::mutex> lk(mu_);
  ++stats_.images;
  stats_.host += spent;
  const auto held = by_content_.find(content);
  auto it = held == by_content_.end() ? by_key_.end() : by_key_.find(held->second);
  if (it != by_key_.end()) {
    ++stats_.hits;
  } else {
    if (tokens > rows_) {
      err = "the image needs " + std::to_string(tokens) + " tokens, more than the server's image rows (" + std::to_string(rows_) + ")";
      return nullptr;
    }
    if (next_base_ + tokens > INT32_MAX) {
      err = "the server ran out of image token ids (restart it)";
      return nullptr;
    }
    Entry e;
    e.content = content;
    e.base = next_base_, e.tokens = tokens, e.gh = gh, e.gw = gw;
    e.video = frames.size() > 1;
    e.host = spent;
    next_base_ += tokens;
    const auto key = static_cast<uint64_t>(e.base);
    by_content_[content] = key;
    it = by_key_.emplace(key, std::move(e)).first;
  }
  Entry &e = it->second;
  auto lease = lease_of(it->first, e);  // before drop_pixels: an image with a lease keeps its pixels
  if (e.frames.empty()) {
    e.frames = std::move(frames);
    pixels_ += pixel_bytes(e);
    drop_pixels();
  }
  return lease;
}

const VisionStore::Entry *VisionStore::entry_of(int64_t id, uint64_t *key) const {
  if (id < vocab_) return nullptr;
  auto b = by_key_.upper_bound(static_cast<uint64_t>(id));
  if (b == by_key_.begin()) return nullptr;
  --b;
  const Entry &e = b->second;
  if (id >= e.base + e.tokens) return nullptr;
  if (key) *key = b->first;
  return &e;
}

int32_t VisionStore::pad_token(int64_t id) const {
  if (id < vocab_) return static_cast<int32_t>(id);
  const std::lock_guard<std::mutex> lk(mu_);
  const Entry *e = entry_of(id);
  return e && e->video && vc_.video_token >= 0 ? vc_.video_token : vc_.image_token;
}

bool VisionStore::image(int64_t id, model::MropeImage &out) const {
  const std::lock_guard<std::mutex> lk(mu_);
  const Entry *e = entry_of(id);
  if (!e) return false;
  out = model::MropeImage{e->base, e->tokens, e->gh, e->gw};
  return true;
}

void VisionStore::content_ids(const int32_t *tokens, int m, int32_t *out) const {
  const std::lock_guard<std::mutex> lk(mu_);
  for (int i = 0; i < m;) {
    if (tokens[i] < vocab_) {
      out[i] = tokens[i];
      ++i;
      continue;
    }
    const Entry *e = entry_of(tokens[i]);
    if (!e) {
      out[i++] = -1;
      continue;
    }
    std::array<uint64_t, 4> word;  // an id holds 31 bits of one of them: a KV block of an image names the whole digest
    std::memcpy(word.data(), e->content.data(), sizeof word);
    for (; i < m && tokens[i] >= e->base && tokens[i] < e->base + e->tokens; ++i) {
      const auto at = static_cast<uint64_t>(tokens[i] - e->base);
      uint64_t x = word[at % 4] + at * 0x9e3779b97f4a7c15ull;  // splitmix64's mix
      x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
      x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
      out[i] = static_cast<int32_t>(-2 - static_cast<int64_t>((x ^ (x >> 31)) % 0x7ffffffe));  // -2 .. INT32_MIN + 1
    }
  }
}

std::vector<uint64_t> VisionStore::images_of(const int32_t *tokens, int m) const {
  std::vector<uint64_t> keys;
  for (int i = 0; i < m;) {
    uint64_t key = 0;
    const Entry *e = entry_of(tokens[i], &key);
    if (!e) {
      ++i;
      continue;
    }
    if (std::ranges::find(keys, key) == keys.end()) keys.push_back(key);
    while (i < m && tokens[i] >= e->base && tokens[i] < e->base + e->tokens) ++i;
  }
  return keys;
}

int64_t VisionStore::free_rows(int tokens) const {
  std::vector<std::pair<int64_t, int>> held;
  for (const uint64_t key : placed_) {
    const Entry &e = by_key_.at(key);
    held.push_back({e.row, e.tokens});
  }
  std::ranges::sort(held);
  int64_t at = 0;
  for (const auto &[row, n] : held) {
    if (row - at >= tokens) return at;
    at = std::max(at, row + n);
  }
  return rows_ - at >= tokens ? at : -1;
}

bool VisionStore::give_rows(uint64_t key, uint64_t before) {
  Entry &e = by_key_.at(key);
  int64_t row = free_rows(e.tokens);
  while (row < 0) {
    uint64_t victim = 0;
    const Entry *oldest = nullptr;
    for (const uint64_t k : placed_) {
      const Entry &x = by_key_.at(k);
      if (x.encoded && x.used < before && (!oldest || x.used < oldest->used)) oldest = &x, victim = k;
    }
    if (!oldest) return false;
    Entry &v = by_key_.at(victim);
    v.row = -1, v.encoded = false;
    std::erase(placed_, victim);
    ++stats_.evicted;
    row = free_rows(e.tokens);
  }
  e.row = row;
  placed_.push_back(key);
  return true;
}

std::vector<void *> VisionStore::rows_of(int64_t row) const {
  std::vector<void *> dst;
  for (void *p : pool_) dst.push_back(static_cast<char *>(p) + static_cast<size_t>(row) * vc_.out_hidden * 2);
  return dst;
}

void VisionStore::begin_encode(uint64_t key) {
  auto in = std::make_unique<model::VisionInput>();
  std::span<const util::Image> frames;
  int64_t row;
  {
    const std::lock_guard<std::mutex> lk(mu_);
    const Entry &e = by_key_.at(key);  // the request whose prompt names it holds a lease: the pixels stay
    frames = e.frames, row = e.row;
  }
  tower_->patchify(frames, *in);
  tower_->encode_begin(*in, rows_of(row), key);
  in_tower_.push_back({.key = key, .input = std::move(in)});
}

void VisionStore::encoded(uint64_t key, const EncodeTimes &times, EncodeLog &log) {
  const auto it = std::ranges::find(in_tower_, key, &Encoding::key);
  const std::lock_guard<std::mutex> lk(mu_);
  Entry &e = by_key_.at(key);
  log.add(*it->input, vc_.merge, std::exchange(e.host, {}), times);
  in_tower_.erase(it);
  e.encoded = true;
  ++stats_.encoded;
}

void VisionStore::start_queued(std::vector<uint64_t> &queue, EncodeLog &log) {
  while (!queue.empty()) {
    int patches = 0;
    {
      const std::lock_guard<std::mutex> lk(mu_);
      patches = by_key_.at(queue.front()).tokens * vc_.merge * vc_.merge;
    }
    if (!tower_->can_begin(patches)) break;  // in order: a large image waits for the cards it needs
    begin_encode(queue.front());
    queue.erase(queue.begin());
  }
  log.at_once = std::max(log.at_once, tower_->encodes_under_way());
}

bool VisionStore::run_queue(std::vector<uint64_t> &queue, double budget_ms, EncodeLog &log) {
  const auto t0 = Clock::now();
  const double built0_ms = k::vit_build_totals().ms;
  bool ran = false;
  for (;;) {
    start_queued(queue, log);
    if (in_tower_.empty()) break;
    const double left_ms = budget_ms <= 0 ? 0 : budget_ms - ms_between(t0, Clock::now());
    if (budget_ms > 0 && left_ms <= 0) break;  // the images not started wait for the next part
    const bool idle = tower_->encode_advance(left_ms);
    ran = true;
    for (const ImageTower::Finished &f : tower_->take_finished()) encoded(f.tag, f.times, log);
    if (!idle) break;  // an encode under way used the part
  }
  if (ran) {  // the wall time, not the images' own: images that ran at once overlap
    const double wall_ms = ms_between(t0, Clock::now()), built_ms = k::vit_build_totals().ms - built0_ms;
    log.wall_ms += wall_ms, log.build_ms += built_ms, ++log.parts;
    const std::lock_guard<std::mutex> lk(mu_);
    stats_.encode_ms += wall_ms;
    stats_.build_ms += built_ms;
  }
  return queue.empty() && in_tower_.empty();
}

bool VisionStore::encode_ahead(const int32_t *tokens, int m) {
  bool evicts = false;
  {
    const std::lock_guard<std::mutex> lk(mu_);
    const std::vector<uint64_t> keys = images_of(tokens, m);
    if (keys.empty()) return !ahead_.empty() || !in_tower_.empty();
    ++tick_;
    const uint64_t evicted0 = stats_.evicted;
    for (const uint64_t key : keys)  // what this prompt reads later stays, encoded already or not
      if (Entry &e = by_key_.at(key); e.row >= 0) e.used = tick_;
    for (const uint64_t key : keys) {
      Entry &e = by_key_.at(key);
      if (e.row >= 0) continue;
      if (!give_rows(key, std::min(prepared_[0], tick_))) break;  // the pool is full: a later call takes the rest
      e.used = tick_;
      ahead_.push_back(key);
    }
    evicts = stats_.evicted != evicted0;
  }
  if (evicts) wait_cards();
  if (ahead_.empty() && in_tower_.empty()) return false;
  if (!ahead_log_) ahead_log_ = std::make_unique<EncodeLog>();
  return true;
}

bool VisionStore::encode_advance(double budget_ms) {
  if (!ahead_log_) return ahead_.empty() && in_tower_.empty();  // no encode ahead was taken
  if (!run_queue(ahead_, budget_ms, *ahead_log_)) return false;
  ahead_log_->print();
  ahead_log_.reset();
  return true;
}

void VisionStore::encode_drop() {
  tower_->encode_drop();
  const std::lock_guard<std::mutex> lk(mu_);
  const auto unplace = [&](uint64_t key) {
    by_key_.at(key).row = -1;
    std::erase(placed_, key);
  };
  for (const uint64_t key : ahead_) unplace(key);
  for (const Encoding &x : in_tower_) unplace(x.key);
  ahead_.clear();
  in_tower_.clear();
  ahead_log_.reset();
}

void VisionStore::prepare(const int32_t *tokens, int m, int32_t *out) {
  // the tower's scratch holds an encode ahead under way: it ends first
  if ((!ahead_.empty() || !in_tower_.empty()) && !encode_advance(0)) throw std::logic_error("vision store: an encode ahead run whole stopped early");
  std::vector<uint64_t> todo;
  {
    const std::lock_guard<std::mutex> lk(mu_);
    const std::vector<uint64_t> keys = images_of(tokens, m);
    if (!keys.empty()) {
      prepared_ = {prepared_[1], prepared_[2], ++tick_};
      for (const uint64_t key : keys) by_key_.at(key).used = tick_;
      for (const uint64_t key : keys) {
        const Entry &e = by_key_.at(key);
        if (e.encoded || e.frames.empty()) continue;
        if (!give_rows(key, tick_)) throw std::logic_error("vision store: one prompt call names more images than the pool holds (XEN_VISION_IMAGES)");
        todo.push_back(key);
      }
    }
  }
  if (!todo.empty()) {
    wait_cards();
    EncodeLog log;
    if (!run_queue(todo, 0, log)) throw std::logic_error("vision store: an encode run whole stopped early");
    log.print();
  }
  const std::lock_guard<std::mutex> lk(mu_);
  const Entry *e = nullptr;
  for (int i = 0; i < m; ++i) {
    const int32_t t = tokens[i];
    if (t < vocab_) {
      out[i] = t;
      continue;
    }
    if (!e || t < e->base || t >= e->base + e->tokens) e = entry_of(t);
    if (!e || !e->encoded) {
      if (!warned_) std::fprintf(stderr, "vision: token %d names no held image: fed as the image token (warned once)\n", t), warned_ = true;
      out[i] = vc_.image_token;
      continue;
    }
    out[i] = static_cast<int32_t>(vocab_ + e->row + (t - e->base));
  }
}

VisionStore::Stats VisionStore::stats() const {
  const std::lock_guard<std::mutex> lk(mu_);
  return stats_;
}

}  // namespace xenithium::arch
