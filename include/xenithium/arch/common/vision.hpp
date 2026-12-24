// Changed by khr0za.
// Xenithium · image input on the cards, for any arch whose checkpoint carries a Qwen3-VL-family vision tower
// (model::VisionConfig, kernels/encoder/vit.hpp).
//
// VisionTower: the whole tower (model.visual.*, bf16, the checkpoint's own layouts) on every card of the fabric, and
// one image's patches split by rows over the cards (sequence parallel); images too small to split run one per card,
// several at once. encode() runs one image: each card uploads its
// rows' patches + tables and runs the patch embedding (a linear over [C][T][P][P]), the position grid, the blocks
// (pre-norm attention + MLP) and the merger (LayerNorm per patch, 2 x 2 patches concatenated, fc1 + GELU(erf), fc2) on
// its own rows; in each block the cards copy their rows' k / v into the other cards' kv buffers, so each card's
// attention reads every key and value of the image for its own query rows; at the end each card copies its merged
// tokens into every other card's image rows. A card's rows are whole 2 x 2 merge groups, so the merger never needs
// another card's patches. The norms, the rope, the position grid and the attention give a row the same bits however
// the rows are cut, but oneDNN's linear layers sum in an order that depends on the rows per call: an image's rows differ
// by bf16 rounding between card counts (bounded against the one-card rows in tests/test_vision.cpp), and are the same
// run to run for one count.
//
// The image rows (VisionStore's pool) live on EVERY card of the fabric too, because every card's embedding gather
// reads them (a four-card model gathers on all four).
//
// ImageTower: what the store needs of a model's tower (VisionTower here, muse_glimmer's own). It scales an image to the
// tower's size, cuts it into patches, and encodes in parts.
//
// VisionStore: the images the prompts name. An image registered by the server (any thread) gets a range of virtual token
// ids [base, base + tokens): base >= the vocabulary, issued once for its content and never reused, so the same picture
// sent again gets the same ids for the life of the server and the prefix cache can continue a conversation over it. Its
// pixels (at the tower's size) stay in host RAM: always while a request names it (a Lease), then up to kPixelBytes, least
// recently used first out. Its embedding rows live in a pool on every card only while prompt calls need them. An image
// that the prefix cache covers needs no rows, so a chat can hold more images than the pool.
// The engine thread calls prepare() over a prefill chunk's tokens: images without rows get them (the images used least
// recently lose theirs) and are encoded then, and the chunk's ids are mapped for the device to vocab + pool row (the
// embedding gather reads rows >= vocab from the pool). The engine can also encode a prompt's images ahead of its prefill
// calls, in parts with other requests' decode steps between them (encode_ahead / encode_advance:
// core::StepModel::prefill_inputs_*); prepare() then finds them encoded.
#pragma once

#include <array>
#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "xenithium/arch/common/block_stream.hpp"
#include "xenithium/model/vision.hpp"
#include "xenithium/rt/fabric.hpp"
#include "xenithium/util/image.hpp"

namespace xenithium::model {
class Checkpoint;
}

namespace xenithium::arch {

// The tower's ops by kind, for the profile's split of an encode (exchange: the k / v rows the cards copy to each other
// in every block; gather: the merged rows each card copies to every other card's image rows).
enum class TowerOp : uint8_t { upload, embed, norm, qkv, rope, exchange, attention, proj, mlp, merger, gather };
inline constexpr size_t kTowerOps = static_cast<size_t>(TowerOp::gather) + 1;
[[nodiscard]] std::string_view tower_op_name(TowerOp op);

// Where one encode's wall time went, by the host clock. Always measured, with no wait the encode does not need anyway:
// exchange_ms sums the waits for the copies of the k / v rows between the cards (each wait starts once every card has
// written its own rows, so it times the copies alone), gather_ms is the wait for the merged rows' copies to every
// card. build_ms is the host time oneDNN spent building kernels for a new image size. An encode in parts
// (VisionTower::encode_advance) sums its parts' times: what other work ran between them is not in total_ms. Images
// encoded at once (on other cards) each count the wall time of the parts they ran in, so their totals overlap.
struct EncodeTimes {
  double total_ms = 0;
  int cards = 0;  // the cards the image's rows were split over (the most over a sum of encodes)
  int parts = 0;  // the calls it ran in (1: whole)
  double exchange_ms = 0;
  double gather_ms = 0;
  double build_ms = 0;
  // Profiling only (VisionTowerOptions::profile): the wall time per op kind, from a host wait after every op. The
  // waits keep the host from queueing ahead and run the cards one after another, so a profiled encode is slower than
  // an unprofiled one.
  std::optional<std::array<double, kTowerOps>> op_ms{};
  EncodeTimes &operator+=(const EncodeTimes &o);
};

// One bf16 tensor of a tower as raw bits; throws unless it is bf16 with `expect` elements.
void read_tower_tensor(const model::Checkpoint &ck, const std::string &name, std::vector<uint16_t> &out, int64_t expect);
// A patch embedding [hidden][patch_dim] applied to pixels 0 .. 255 in place of (p - 127.5) / 127.5: W v + b = (W p) kPixelScale + shift,
// shift = b - the sum of each row of W (no bias: an empty name).
inline constexpr float kPixelScale = 1.f / 127.5f;
[[nodiscard]] std::vector<float> pixel_shift(const model::Checkpoint &ck, const std::string &weight, const std::string &bias, int hidden, int patch_dim);

// A tower as the store runs it (one image at a time names its patches by `in`, which must live until its encode ends).
class ImageTower {
 public:
  virtual ~ImageTower() = default;
  // The image at the size the tower takes, at most max_pixels. false + err: the tower cannot take it. Any thread.
  virtual bool resize(const util::Image &img, int64_t max_pixels, util::Image &out, std::string &err) const = 0;
  // Images of that size (one, or a video's two frames) -> patches and tables. Any thread.
  virtual void patchify(std::span<const util::Image> frames, model::VisionInput &out) const = 0;
  // Encodes in parts: see VisionTower.
  struct Finished {
    uint64_t tag = 0;
    EncodeTimes times{};
  };
  [[nodiscard]] virtual bool can_begin(int patches) const = 0;
  virtual void encode_begin(const model::VisionInput &in, const std::vector<void *> &dst, uint64_t tag) = 0;
  [[nodiscard]] virtual bool encode_advance(double budget_ms) = 0;
  [[nodiscard]] virtual std::vector<Finished> take_finished() = 0;
  virtual void encode_drop() = 0;
  [[nodiscard]] virtual int encodes_under_way() const = 0;
};

struct VisionTowerOptions {
  bool profile = false;  // EncodeTimes::op_ms: a host wait after every op (slows the encode)
  // The fewest patches a card takes when an image is split over the cards (VisionTower::cards_for): below it a card's
  // share of a block is shorter than the block's copies and waits between the cards. It depends on the links between the
  // cards. Two B70s in an EPYC server, 4,000 patches: 80 ms on one card, 100-190 ms on two. Four B70s in another machine,
  // 4,096 patches: 67 ms on one, 42.5 ms on four. Tests lower it to split small images.
  int min_patches_per_card = 16384;
};

class VisionTower final : public ImageTower {
 public:
  // max_patches: the largest image's patches (scratch sizing; preprocess() never exceeds it at the server's cap). Also
  // makes oneDNN's kernels for the linears at every row count an encode can give them (the cards at once, on the host:
  // ~0.7-1.4 s at 4,096-49,152 patches per card on B70s), so no encode generates one.
  VisionTower(Fabric &fab, const model::Checkpoint &ck, const model::VisionConfig &vc, int max_patches, VisionTowerOptions opts = {});
  VisionTower(const VisionTower &) = delete;
  VisionTower &operator=(const VisionTower &) = delete;
  ~VisionTower() override;

  bool resize(const util::Image &img, int64_t max_pixels, util::Image &out, std::string &err) const override;
  void patchify(std::span<const util::Image> frames, model::VisionInput &out) const override;

  // Bytes the tower would hold on card c of a `cards`-card fabric (weights + scratch), without loading: the serving
  // backend reserves them before the hot experts fill the VRAM. The same on every card the tower runs on; 0 past them.
  static size_t bytes_on(const model::VisionConfig &vc, int max_patches, int cards, int c, const VisionTowerOptions &opts = {});
  size_t bytes(int c) const;

  // The cards an image of `patches` patches is split over: fewer than the tower's for a small image, where a card's
  // share of the work would be shorter than the copies between the cards.
  [[nodiscard]] int cards_for(int patches) const;

  // One image -> dst[c] (device rows [tokens][out_hidden] bf16 on card c, every card of the fabric). Blocks until
  // written. The tower must be idle.
  void encode(const model::VisionInput &in, const std::vector<void *> &dst);
  // Encodes in parts, so other work can run on the cards between them, and several at once on the tower's cards: an
  // image takes the lowest cards_for() free cards, so small images run one per card side by side (a card gives an
  // image the same rows as any other card: the same kernels on the same shapes).
  //   can_begin: whether the free cards can take an image of `patches` patches now.
  //   encode_begin starts one (nothing runs yet; `in` must live until it ends; tag names it in take_finished()).
  //   encode_advance runs about budget_ms of every encode under way in whole units (the upload and patch embedding; per
  //   block the q / k / v with their copies, the attention by query rows, the projection and MLP; the merger with its
  //   copies), at least one unit each (<= 0: all of them), the cards' units queued in turn; true once none is under way.
  //   take_finished: the encodes that ended since the last call (their rows are in dst).
  //   encode_drop discards every started encode.
  // The parts run the kernels of one encode on the same rows (only the attention is launched per range of query rows,
  // which keeps each row's bits), so the rows do not depend on the cut nor on what ran beside them.
  [[nodiscard]] bool can_begin(int patches) const override;
  void encode_begin(const model::VisionInput &in, const std::vector<void *> &dst, uint64_t tag = 0) override;
  [[nodiscard]] bool encode_advance(double budget_ms) override;
  [[nodiscard]] std::vector<Finished> take_finished() override;
  void encode_drop() override;
  [[nodiscard]] bool encoding() const { return !jobs_.empty(); }
  [[nodiscard]] int encodes_under_way() const override { return static_cast<int>(jobs_.size()); }
  double last_ms() const { return last_.total_ms; }
  const EncodeTimes &last_times() const { return last_; }  // the encode that ended last

 private:
  struct Block;
  Block block_at(const char *bytes) const;  // its tensors in a block's bytes
  struct Card;
  class OpClock;
  struct RowSlice {  // one card's rows of an image: patches [begin, begin + rows), whole merge groups
    int begin = 0, rows = 0;
  };
  struct QkvViews;
  struct Job;
  void load_weights(const model::Checkpoint &ck);
  void alloc_scratch();
  void prepare_linears();
  void *device_alloc(int c, size_t bytes);
  void wait_cards(size_t used);
  void wait_job(const Job &j);
  [[nodiscard]] std::vector<size_t> free_cards() const;  // tower card indices no encode under way runs on, lowest first
  Card &card_of(const Job &j, size_t slice);
  void upload_rows(Card &C, const model::VisionInput &in, RowSlice s, OpClock &ops);
  void embed_rows(Card &C, RowSlice s, OpClock &ops);
  QkvViews qkv_views(const Card &C, bool split) const;
  void qkv_rows(Card &C, const Block &B, RowSlice s, const QkvViews &at, OpClock &ops);
  void exchange_kv(Job &j);
  // q of the card's rows [first, first + rows) (counted from its slice's start), k / v of every row -> o of those rows
  void attend_rows(Card &C, int N, RowSlice s, int first, int rows, const QkvViews &at, OpClock &ops);
  sycl::event proj_mlp_rows(Card &C, const Block &B, RowSlice s, OpClock &ops);
  void merge_rows(Card &C, RowSlice s, void *tokens, OpClock &ops);
  void gather_tokens(Job &j);
  // the job's next unit (an attention unit: query rows [attn_row, attn_row + attn_rows) of every card's slice)
  void run_unit(Job &j, int attn_rows);
  // One part of the job (budget_ms <= 0: the rest of it): its next units, whichever fit; false once it cannot take
  // another this part. Called for every job in turn, so units of jobs on other cards are queued between its own.
  bool step_job(Job &j, double budget_ms);
  void finish_job(std::unique_ptr<Job> j);

  Fabric &fab_;
  model::VisionConfig vc_;
  int max_patches_ = 0;
  VisionTowerOptions opts_{};
  // The attention kernel, chosen once from the tower's heads: the matrix-unit kernel where it is built for them,
  // else oneDNN's fused SDPA (any heads, at under half the rate, with a build per image size, and every query row in
  // one launch: such a tower runs on one card).
  bool xmx_attention_ = false;
  std::vector<std::unique_ptr<Card>> cards_;  // the cards the tower runs on: the fabric's first ones
  std::unique_ptr<BlockStream> stream_;       // the blocks' weights
  std::vector<void *> owned_;  // device allocations (released in the destructor)
  std::vector<std::unique_ptr<Job>> jobs_;  // the encodes under way, in the order they began
  std::vector<Finished> finished_;          // ended since the last take_finished()
  EncodeTimes last_{};
};

class VisionStore {
 public:
  // rows: the pool's rows per card (the most image tokens with embeddings at once: more than one prompt call names); a
  // pool on every card of `fab`. vc: the tower's sizes and tokens (patch, merge, out_hidden, image_token, video_token).
  VisionStore(Fabric &fab, std::unique_ptr<ImageTower> tower, const model::VisionConfig &vc, int64_t vocab, int64_t rows);
  VisionStore(const VisionStore &) = delete;
  VisionStore &operator=(const VisionStore &) = delete;
  ~VisionStore();

  static size_t pool_bytes(const model::VisionConfig &vc, int64_t rows) { return static_cast<size_t>(rows) * vc.out_hidden * 2 + 4096; }
  // Host RAM for the pixels of images no request names (about 1,300 screenshots of 1,024 tokens).
  static constexpr size_t kPixelBytes = size_t{4} << 30;

  struct Lease {
    int64_t base = 0;  // the first virtual token id
    int tokens = 0;
    VisionStore *store = nullptr;
    uint64_t key = 0;
    ~Lease();
  };
  // Any thread. An image at the tower's size (ImageTower::resize; a video's patch: two frames); nullptr + err when the
  // pool can never hold it. host: the time it took so far (fetch, decode, resize); add() times the hash and keeps the
  // sum for the encode's log line and stats().
  std::shared_ptr<Lease> add(std::vector<util::Image> &&frames, std::string &err, const util::ImageHostMs &host = {});
  // Any thread. remember: the held image at `base` came from a file of this hash. find: the image of such a hash, so a
  // client's old images are not decoded and scaled again; nullptr = not held.
  void remember(const util::Sha256::Digest &file, int64_t base);
  std::shared_ptr<Lease> find(const util::Sha256::Digest &file);

  // Engine thread: maps tokens[0, m) for the device (ids >= vocab -> vocab + pool row), encoding the images they name
  // first (one log line per call that encodes: the images' sizes, the tower's parts, their host time before it).
  // out may equal tokens. An id of no held image maps to the image token (logged once). An encode ahead still under
  // way runs to its end first. The rows stay until the next calls need their place.
  void prepare(const int32_t *tokens, int m, int32_t *out);
  // Engine thread, the encode ahead of the prefill calls (core::StepModel::prefill_inputs_*): encode_ahead takes the
  // images tokens[0, m) name that are not encoded yet, in order, as far as the pool has room beside the images of the
  // last prompt calls (true = some), encode_advance runs about budget_ms of their encodes (<= 0: all of them; one log
  // line when the last ends) and returns true once none is left, encode_drop discards what is left (those images are
  // encoded by a later call).
  bool encode_ahead(const int32_t *tokens, int m);
  [[nodiscard]] bool encode_advance(double budget_ms);
  void encode_drop();
  // Any thread: the image a virtual id names (its first id, tokens and merged grid: the M-RoPE geometry); false = none.
  bool image(int64_t id, model::MropeImage &out) const;
  // The token every id-based input (PLE n-grams, penalties) reads at an image position.
  int32_t image_token() const { return vc_.image_token; }
  // That token for a virtual id: the video token at a video frame's ids, else the image token.
  int32_t pad_token(int64_t id) const;
  // tokens[0, m) with each virtual id replaced by a negative number made from the image's content and the place in it:
  // the same for the same picture in every server process (the KV store's keys). An id of no image maps to -1.
  void content_ids(const int32_t *tokens, int m, int32_t *out) const;
  int64_t vocab() const { return vocab_; }
  // Card c's image rows; throws std::out_of_range for a card the store does not cover (a device kernel handed a
  // pointer read past the list faults on the card and can take the host down with it).
  const void *pool(int c) const { return pool_.at(static_cast<size_t>(c)); }
  int cards() const { return static_cast<int>(pool_.size()); }
  int64_t rows() const { return rows_; }
  const model::VisionConfig &config() const { return vc_; }
  const ImageTower &tower() const { return *tower_; }
  int64_t max_pixels = 0;  // the server's cap (ImageTower::resize)

  struct Stats {
    uint64_t images = 0, encoded = 0, hits = 0, evicted = 0;  // images: every add() / find() (video frames and hits too)
    double encode_ms = 0;  // the tower's wall time over every encode
    double build_ms = 0;   // of which oneDNN building kernels for new image sizes
    util::ImageHostMs host{};  // the host time of every image before the tower
  };
  Stats stats() const;

 private:
  struct Entry {
    util::Sha256::Digest content{};  // model::content_hash
    int64_t base = 0;   // virtual ids [base, base + tokens)
    int tokens = 0;
    int gh = 0, gw = 0;  // merged grid
    bool video = false;  // a video's temporal patch
    std::vector<util::Image> frames;  // its pixels at the tower's size; empty once dropped (no request names it then)
    int refs = 0;        // leases
    uint64_t seen = 0;   // tick of the last add() / find(): the order the pixels are dropped in
    int64_t row = -1;    // pool rows [row, row + tokens); -1 = none
    bool encoded = false;  // the rows hold its embeddings
    uint64_t used = 0;   // tick of the last prompt call that named it: the order the rows are given away in
    util::ImageHostMs host{};  // its host time before the tower (the encode's log line)
  };
  [[nodiscard]] static size_t pixel_bytes(const Entry &e);
  std::shared_ptr<Lease> lease_of(uint64_t key, Entry &e);  // (mu_ held)
  void drop_pixels();  // past kPixelBytes (mu_ held)
  void release(uint64_t key);
  const Entry *entry_of(int64_t id, uint64_t *key = nullptr) const;  // the image a virtual id names; nullptr = none (mu_ held)
  struct EncodeLog;
  // The images tokens[0, m) name, each once, in order (mu_ held).
  std::vector<uint64_t> images_of(const int32_t *tokens, int m) const;
  int64_t free_rows(int tokens) const;  // first fit between the images with rows; -1 = none (mu_ held)
  // Pool rows for the image: the encoded images used before tick `before` lose theirs, oldest first. false = no room (mu_ held).
  bool give_rows(uint64_t key, uint64_t before);
  std::vector<void *> rows_of(int64_t row) const;  // every card's pool at a pool row
  void wait_cards();  // the prompt calls queued may still read the rows that an encode writes next
  // Starts the tower on the image `key`
  void begin_encode(uint64_t key);
  // The tower's encode of `key` ended: the entry is encoded, its times into the log
  void encoded(uint64_t key, const EncodeTimes &times, EncodeLog &log);
  // Starts the queue's images on the tower, in order, while its free cards can take the next one.
  void start_queued(std::vector<uint64_t> &queue, EncodeLog &log);
  // About budget_ms of the queue's encodes (<= 0: all of them), the ended ones logged; the time into the log and the
  // stats. True once the queue is empty and the tower idle.
  bool run_queue(std::vector<uint64_t> &queue, double budget_ms, EncodeLog &log);

  Fabric &fab_;
  std::unique_ptr<ImageTower> tower_;
  model::VisionConfig vc_;
  int64_t vocab_ = 0, rows_ = 0;
  std::vector<void *> pool_;
  mutable std::mutex mu_;
  std::map<uint64_t, Entry> by_key_;  // an image's key, its first virtual id -> entry; never erased (about 250 bytes an image without its pixels)
  std::map<util::Sha256::Digest, uint64_t> by_content_, by_file_;  // content hash, client file's hash -> key
  std::vector<uint64_t> placed_;                // the images with pool rows
  int64_t next_base_ = 0;
  size_t pixels_ = 0;  // host bytes of every entry's frames
  uint64_t tick_ = 0;
  // ticks of the last prepare() calls that named images. A prompt call makes up to three (its tokens, the next token,
  // the drafter's tokens) and can launch their reads later, so encode_ahead leaves the images of the last three alone.
  std::array<uint64_t, 3> prepared_{};
  Stats stats_;
  bool warned_ = false;
  struct Encoding {
    uint64_t key = 0;
    std::unique_ptr<model::VisionInput> input;
  };
  std::vector<Encoding> in_tower_;        // the images the tower is encoding
  std::vector<uint64_t> ahead_;           // the images of the encode ahead not started yet
  std::unique_ptr<EncodeLog> ahead_log_;  // what it encoded so far
};

}  // namespace xenithium::arch
