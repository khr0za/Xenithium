// Xenithium · glm53 MTP drafter on the cards (block 45, one residual stream). Semantics, the sidecar and the API:
// xenithium/arch/glm53/mtp_drafter.hpp. The MLA and MoE launches are the trunk's kernels (mla_decode, moe_decode) on a
// one-layer MlaSet / MoeSet built from the sidecar's dense store; the norms, the e | h join and the residual adds are the
// small launches below.
#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <map>
#include <stdexcept>
#include <string>

#include <sycl/sycl.hpp>

#include "head.hpp"
#include "layers.hpp"
#include "moe.hpp"
#include "xenithium/arch/common/iq_expert_store.hpp"
#include "xenithium/arch/glm53/mtp_drafter.hpp"
#include "xenithium/kernels/attention/mla.hpp"
#include "xenithium/kernels/comm/wire.hpp"
#include "xenithium/kernels/gemm/dense.hpp"
#include "xenithium/kernels/moe/moe.hpp"
#include "xenithium/load/dense_store.hpp"
#include "xenithium/model/checkpoint.hpp"
#include "xenithium/util/env.hpp"

namespace xenithium::arch::glm53 {

namespace k = xenithium::kernels;

namespace {

using bf16 = sycl::ext::oneapi::bfloat16;
constexpr int kRows = k::kStepRows32;  // rows of every step buffer (the kernels' row shapes read up to that many)
constexpr int kMaxRows = kMtpStepRows;  // rows of one drafter step
constexpr int kQueueMax = 16;  // passes queued before one wait: each has its own pinned position word and (a 1-row pick) its own entry of the head's tokens
constexpr int kPinInts = 2048;  // pin_pos: a segment record (k::kSegRec ints) per queued pass, or per segment of a draft_segs call's passes
constexpr size_t kRingElems = static_cast<size_t>(k::kMlaRing) * 256;  // a state's ring (mla.hpp)
constexpr size_t kGraphCap = 256;  // recorded draft_segs graphs (keys): at the cap all of them go and the calls record again
static_assert(kQueueMax <= k::kPickMaxRows && kQueueMax * k::kSegRec <= kPinInts, "the head's tokens and pin_pos hold a queue's passes");
static_assert(kMtpMapLast == kRows && kMtpMapInts == 2 * kRows, "the row map holds a step's rows twice");

// A switch that is on unless the environment sets it to 0.
bool env_default_on(const char *name) { return util::env_unless_zero(name); }

// s = x (+ y, rounded to bf16 as the stored stream); sum (may be null) = s; out = bf16(rmsnorm(s) x w), row r at
// out + r x out_ld. One work-group per row.
sycl::event add_norm(sycl::queue &q, int rows, int hidden, const bf16 *x, const bf16 *y, bf16 *sum, const float *w, float eps, bf16 *out, int out_ld) {
  constexpr int kWg = 256;
  return q.parallel_for(sycl::nd_range<1>(static_cast<size_t>(rows) * kWg, kWg), [=](sycl::nd_item<1> it) {
    const int r = static_cast<int>(it.get_group(0)), t = static_cast<int>(it.get_local_id(0));
    const size_t base = static_cast<size_t>(r) * hidden;
    auto val = [&](int i) {
      float s = static_cast<float>(x[base + i]);
      if (y) s = static_cast<float>(bf16(s + static_cast<float>(y[base + i])));
      return s;
    };
    float ss = 0.f;
    for (int i = t; i < hidden; i += kWg) {
      const float v = val(i);
      ss += v * v;
    }
    ss = sycl::reduce_over_group(it.get_group(), ss, sycl::plus<float>());
    const float scale = sycl::rsqrt(ss / static_cast<float>(hidden) + eps);
    for (int i = t; i < hidden; i += kWg) {
      const float v = val(i);
      if (sum) sum[base + i] = bf16(v);
      out[static_cast<size_t>(r) * out_ld + i] = bf16(v * scale * w[i]);
    }
  });
}

sycl::event to_bf16(sycl::queue &q, size_t n, const float *f, bf16 *x) {
  return q.parallel_for(sycl::range<1>(n), [=](sycl::id<1> i) { x[i] = bf16(f[i]); });
}

// ---- the fused norms (XEN_MTP_NORM_FUSE) and the row map's launches -------------------------------------------------------

constexpr int kNormWg = 256;  // add_norm's work-group

// One work-group of a fused norm: add_norm's sums in add_norm's order over the row's values val(i), then
// put(i, the value, bf16(rmsnorm x w)) for each.
template <class Val, class Put>
void norm_group(const sycl::nd_item<1> &it, int hidden, const float *w, float eps, Val val, Put put) {
  const int t = static_cast<int>(it.get_local_id(0));
  float ss = 0.f;
  for (int i = t; i < hidden; i += kNormWg) {
    const float v = val(i);
    ss += v * v;
  }
  ss = sycl::reduce_over_group(it.get_group(), ss, sycl::plus<float>());
  const float scale = sycl::rsqrt(ss / static_cast<float>(hidden) + eps);
  for (int i = t; i < hidden; i += kNormWg) {
    const float v = val(i);
    put(i, v, bf16(v * scale * w[i]));
  }
}

// A block's two input norms in one grid: work-group g < rows = add_norm of row g of e x we to out[g][0 .. hidden),
// g >= rows = add_norm of row g - rows of h x wh to out[g - rows][hidden .. 2 hidden).
sycl::event in_norm(sycl::queue &q, int rows, int hidden, const bf16 *e, const bf16 *h, const float *we, const float *wh, float eps, bf16 *out) {
  return q.parallel_for(sycl::nd_range<1>(static_cast<size_t>(rows) * 2 * kNormWg, kNormWg), [=](sycl::nd_item<1> it) {
    const int g = static_cast<int>(it.get_group(0)), r = g < rows ? g : g - rows;
    const bf16 *x = (g < rows ? e : h) + static_cast<size_t>(r) * hidden;
    bf16 *o = out + static_cast<size_t>(r) * 2 * hidden + (g < rows ? 0 : hidden);
    norm_group(it, hidden, g < rows ? we : wh, eps, [=](int i) { return static_cast<float>(x[i]); }, [=](int i, float, bf16 n) { o[i] = n; });
  });
}

// to_bf16 and add_norm in one launch: x = bf16(f), stored (the residual reads it); out = bf16(rmsnorm(x) x w) from the
// rounded values.
sycl::event cast_norm(sycl::queue &q, int rows, int hidden, const float *f, bf16 *x, const float *w, float eps, bf16 *out) {
  return q.parallel_for(sycl::nd_range<1>(static_cast<size_t>(rows) * kNormWg, kNormWg), [=](sycl::nd_item<1> it) {
    const size_t base = it.get_group(0) * static_cast<size_t>(hidden);
    norm_group(it, hidden, w, eps, [=](int i) { return static_cast<float>(bf16(f[base + i])); },
               [=](int i, float v, bf16 n) { x[base + i] = bf16(v), out[base + i] = n; });
  });
}

// add_norm of x + y (no stored sum) on n single rows that the map names: work-group g = row map[j0 + g] of x and y,
// to row j0 + g of out.
sycl::event map_norm(sycl::queue &q, int j0, int n, int hidden, const int32_t *map, const bf16 *x, const bf16 *y, const float *w, float eps, bf16 *out) {
  return q.parallel_for(sycl::nd_range<1>(static_cast<size_t>(n) * kNormWg, kNormWg), [=](sycl::nd_item<1> it) {
    const int j = j0 + static_cast<int>(it.get_group(0));
    const size_t base = static_cast<size_t>(map[j]) * hidden;
    bf16 *o = out + static_cast<size_t>(j) * hidden;
    norm_group(it, hidden, w, eps, [=](int i) { return static_cast<float>(bf16(static_cast<float>(x[base + i]) + static_cast<float>(y[base + i]))); },
               [=](int i, float, bf16 sn) { o[i] = sn; });
  });
}

// h row r = the row that map[r] names: row m >= 0 of the head's `out`, or row -1 - m of `keep` (mtp_seg_map).
sycl::event row_gather(sycl::queue &q, int rows, int hidden, const int32_t *map, const bf16 *out, const bf16 *keep, bf16 *h) {
  return q.parallel_for(sycl::range<2>(static_cast<size_t>(rows), static_cast<size_t>(hidden)), [=](sycl::id<2> id) {
    const int m = map[id[0]];
    const bf16 *src = m >= 0 ? out + static_cast<size_t>(m) * hidden : keep + static_cast<size_t>(-1 - m) * hidden;
    h[id[0] * hidden + id[1]] = src[id[1]];
  });
}

// The sidecar's dense tensors, placed as the trunk places an MLA + MoE layer (arch.cpp dense_plan); the nextn tensors
// on every card.
std::vector<model::DenseSpec> sidecar_plan(const model::Checkpoint &ck) {
  using S = model::DenseSpec;
  using model::Component;
  const S::Store mat = model::DeployParams{}.dense_bytes == 1 ? S::Store::i8 : S::Store::bf16;
  const auto R = S::Split::replicate, ROWS = S::Split::rows, COLS = S::Split::cols;
  const auto RAW = S::Store::raw, BF = S::Store::bf16;
  std::vector<S> out;
  auto B = [](const char *rest) { return block_name(kMtpLayer, rest); };
  auto need = [&](const std::string &name) {
    if (!ck.find(name)) throw std::runtime_error("glm53 mtp: the sidecar has no " + name);
    return name;
  };
  auto add = [&](const char *rest, S::Split split, S::Store store, Component comp, std::initializer_list<const char *> append = {}) {
    S sp;
    sp.name = need(B(rest));
    sp.split = split;
    sp.store = store;
    sp.comp = comp;
    sp.layer = kMtpLayer;
    for (const char *a : append) sp.append.push_back(need(B(a)));
    out.push_back(std::move(sp));
  };
  const auto A = Component::attention;
  add("nextn.eh_proj.weight", R, mat, Component::other);
  for (const char *n : {"nextn.enorm.weight", "nextn.hnorm.weight", "nextn.shared_head_norm.weight", "attn_norm.weight", "ffn_norm.weight"})
    add(n, R, RAW, Component::norm);
  add("attn_q_a.weight", R, mat, A, {"attn_kv_a_mqa.weight"});
  add("attn_q_a_norm.weight", R, RAW, A);
  add("attn_kv_a_norm.weight", R, RAW, A);
  add("attn_q_b.weight", ROWS, mat, A);
  add("attn_k_b.weight", ROWS, RAW, A);
  add("attn_v_b.weight", ROWS, RAW, A);
  add("attn_output.weight", COLS, mat, A);
  add("indexer.attn_q_b.weight", R, BF, A);
  add("indexer.attn_k.weight", R, BF, A, {"indexer_compressor_gate.weight", "indexer.proj.weight"});
  add("indexer.k_norm.weight", R, RAW, A);
  add("indexer.k_norm.bias", R, RAW, A);
  add("indexer_compressor_ape.weight", R, RAW, A);
  add("ffn_gate_inp.weight", R, BF, Component::router);
  add("exp_probs_b.bias", R, RAW, Component::router);
  add("ffn_gate_shexp.weight", R, mat, Component::shared_expert, {"ffn_up_shexp.weight"});
  add("ffn_down_shexp.weight", R, mat, Component::shared_expert);
  return out;
}

// The trunk's config with block 45 as its one layer that the sets read: an MLA layer, MoE slot 0.
Config block_config(const Config &trunk) {
  Config c = trunk;
  c.layers = kMtpLayer + 1;
  c.dense_layers = kMtpLayer;
  c.mla.assign(static_cast<size_t>(c.layers), false);
  c.mla[static_cast<size_t>(kMtpLayer)] = true;
  return c;
}

}  // namespace

struct GlmMtpDrafter::Impl {
  struct Card {
    std::vector<void *> mem;
    size_t bytes = 0;
    bf16 *e = nullptr, *h = nullptr;      // [kRows][hidden]: the pass's embedding and hidden rows
    bf16 *eh = nullptr;                   // [kRows][2 hidden]: enorm(e) | hnorm(h)
    float *f = nullptr;                   // [kRows][hidden]: eh_proj's output
    bf16 *x0 = nullptr, *x1 = nullptr, *x2 = nullptr;  // [kRows][hidden]: the stream after eh_proj, the attention, the MoE
    bf16 *xn = nullptr, *y = nullptr;     // [kRows][hidden]: a block's normed input, its output
    int32_t *posw = nullptr;              // the pass's segment records (rows.hpp): [kSegPos] the position of row 0, [kSegSlot] the state
    int32_t *map = nullptr;               // [kMtpMapInts]: a draft_segs call's row map (mtp_seg_map)
    int32_t *picks = nullptr;             // card 0, [kPinInts]: a graph's picks, [pass][drafting segment]
    bf16 *keep = nullptr;                 // [states][hidden]: each state's kept row (GlmMtpDrafter::keep)
    uint32_t *err = nullptr;              // the wires' error words: [0] pw, [16] mw
    const float *enorm = nullptr, *hnorm = nullptr, *head_norm = nullptr, *attn_norm = nullptr, *ffn_norm = nullptr;
    k::DenseWeights ehw;
    k::PairWire pw;
    k::MoeWire mw;
    k::MlaScratch lsc;
    k::MlaCache lc;
    k::MoeScratch msc;
    const uint8_t **tab = nullptr;
    uint8_t *cold = nullptr;
  };

  Fabric &fab;
  Head &head;
  Config cfg;  // block_config
  int nc = 0, H = 0;
  int64_t cap = 0, vocab = 0;
  float eps = 0;
  model::Checkpoint ck;
  load::DenseStore dense;
  std::unique_ptr<common::IqExpertStore> experts;
  MlaSet mla;
  MoeSet moe;
  const uint16_t *embed = nullptr;  // the trunk's host table [vocab][hidden] bf16
  std::vector<Card> cards;
  uint16_t *pin_e = nullptr, *pin_h = nullptr;  // pinned host [kRows][hidden], [kMaxRows][hidden]
  int32_t *pin_pos = nullptr;  // pinned host [kPinInts]: the segment record of each queued pass
  int32_t *pin_map = nullptr;  // pinned host [kMtpMapInts]: a draft_segs call's row map
  // XEN_MTP_GRAPH (default on): the launches of a draft_segs call run as one recorded graph per card and MtpGraphKey.
  // They take what a call changes from the row map and the pinned records, and the MLA bounds are buckets
  // (mtp_bound_bucket). 0: eager launches that hold the host's values, with a page's bounds.
  bool graph_on = env_default_on("XEN_MTP_GRAPH");
  // XEN_MTP_NORM_FUSE (default on), in a draft_segs call: the drafting segments' last-row norms are one launch, a
  // block's two input norms are one grid, and the attention norm's launch also makes the BF16 x0 from eh_proj's FP32
  // (7 launches fewer per card with 4 drafting sequences at depth 2). Same sums in the same order, same rounding.
  // 0: the single launches.
  bool norm_fuse = env_default_on("XEN_MTP_NORM_FUSE");
  using Exec = sycl::ext::oneapi::experimental::command_graph<sycl::ext::oneapi::experimental::graph_state::executable>;
  std::map<MtpGraphKey, std::vector<Exec>> graphs;  // [card]
  bool graph_failed = false;  // a graph's finalize failed (device memory): eager launches from then on
  int queued = 0;    // passes queued since the last drain
  int npick = 0;     // of them, the passes with a 1-row pick: the i-th one's pick is in the head's tokens[i] on every card
  int tok_at = 0;    // the entry of the head's tokens that holds the last pick (queued or drained)
  struct State {
    int64_t pos = 0;   // the next pass's position
    int64_t ring_pos[k::kMlaRing];  // the position whose index row each ring row holds (position % kMlaRing); -1 = none
    int32_t last_draft = -1;  // the last pass's last pick; -1 before the first pass and after reset / rollback
    State() { std::fill(std::begin(ring_pos), std::end(ring_pos), int64_t{-1}); }
  };
  std::vector<State> states;
  int cur = 0;       // the state of the one-sequence calls (GlmMtpDrafter::use)
  size_t pages = 0;  // cache pages per state
  int pair_parity = 0, moe_parity = 0, last_rows = 1;

  Impl(Fabric &fab_, const load::DenseStore &trunk, Head &head_, const Config &trunk_cfg, const std::string &dir, const MtpDrafterOptions &opt);
  ~Impl();
  void release_all();
  void set_token(int row, int32_t id) const {
    if (id < 0 || id >= vocab) throw std::invalid_argument("glm53 mtp: token id " + std::to_string(id));
    std::memcpy(pin_e + static_cast<size_t>(row) * H, embed + static_cast<size_t>(id) * H, static_cast<size_t>(H) * 2);
  }
  // rows: every row's pick, tokens[0 .. rows - 1] (Head::lm_pick). last: the last row's pick alone, tokens[npick]
  // (Head::lm_pick_row).
  enum class Pick { none, rows, last };
  void queue_pass(int rows, int head_row, Pick pick, bool chain);
  std::vector<int32_t> drain();
  std::vector<int32_t> pass(int rows, int head_row, bool pick = true);
  std::vector<int32_t> chain(int k_);
  // The next pass of state s may run at `to`: the ring still holds the index rows of the pool's earlier positions.
  void check_restart(int s, int64_t to) const {
    const State &st = states[static_cast<size_t>(s)];
    if (to < 0 || to > st.pos) throw std::invalid_argument("glm53 mtp: rollback to " + std::to_string(to) + " outside [0, " + std::to_string(st.pos) + "]");
    // mla.hpp: the ring holds the raw index rows of a slot's last 16 positions. A restart inside a pool reads the pool's
    // earlier rows from it: each must still be the row of its position.
    for (int64_t t = to / k::kMlaPool * k::kMlaPool; t < to; ++t)
      if (st.ring_pos[t % k::kMlaRing] != t)
        throw std::invalid_argument("glm53 mtp: rollback to " + std::to_string(to) + ": the index row of position " + std::to_string(t) +
                                    " is no longer in the ring; go back to position " + std::to_string(to / k::kMlaPool * k::kMlaPool) + " and run its passes again");
  }
  // one block-45 step of `rows` rows from K.e and h (a card's rows: K.h, or null = the head's `out` in place), the
  // segment records at pin: up to the MoE (x1 = the stream after the attention, y = the MoE's output)
  void queue_block(int rows, bool head_h, const int32_t *pin, int recs, int seg_rows, int64_t bound);
  // The launches of a draft_segs call, no wait: the first pass of `segs`, each padded to S rows; the picks of the
  // drafting segments ds; `chains` chain passes. bounds: each block's MLA bound. picks [1 + chains][drafting segments]:
  // where the copies of card 0's picks go. With graph_on the launches hold the counts of segs and ds and nothing else
  // of them (the cards read pin_pos, pin_e and the row map).
  void launch_segs(const std::vector<MtpSeg> &segs, int S, const std::vector<int> &ds, int chains, const int64_t *bounds, int32_t *picks);
  void run_segs(const MtpGraphKey &key, const std::vector<MtpSeg> &segs, int S, const std::vector<int> &ds, int chains);
};

GlmMtpDrafter::Impl::Impl(Fabric &fab_, const load::DenseStore &trunk, Head &head_, const Config &trunk_cfg, const std::string &dir, const MtpDrafterOptions &opt)
    : fab(fab_), head(head_), cfg(block_config(trunk_cfg)), ck(model::Checkpoint::open(dir, false)), dense(fab_) {
  struct Guard {  // a throw below: the buffers taken so far go back
    Impl *p;
    ~Guard() {
      if (p) p->release_all();
    }
  } guard{this};
  if (opt.states < 1 || opt.states > kRows) throw std::invalid_argument("glm53 mtp: states 1.." + std::to_string(kRows));
  states.resize(static_cast<size_t>(opt.states));
  if (trunk_cfg.layers != kMtpLayer) throw std::runtime_error("glm53 mtp: the MTP block is block " + std::to_string(kMtpLayer) + ", the trunk has " + std::to_string(trunk_cfg.layers) + " layers");
  nc = static_cast<int>(fab.size());
  H = cfg.hidden;
  vocab = cfg.vocab;
  eps = static_cast<float>(cfg.rms_eps);
  cap = std::max<int64_t>(k::kMlaPage, (static_cast<int64_t>(opt.context) + k::kMlaPage - 1) / k::kMlaPage * k::kMlaPage);
  // several states: one page more, so that a draft_segs call's padding rows (up to kMtpSegRows - 1 positions past a
  // sequence's last row) stay inside the cache at the end of the context
  if (opt.states > 1) cap += k::kMlaPage;
  const auto &emb = trunk.at(0, "token_embd.weight");
  if (emb.bytes != static_cast<size_t>(vocab) * H * 2) throw std::runtime_error("glm53 mtp: the trunk's token_embd must be bf16 [vocab][hidden] on the host");
  embed = reinterpret_cast<const uint16_t *>(emb.ptr);

  dense.load(ck, sidecar_plan(ck), opt.threads);
  mla = MlaSet::from(dense, cfg, nc);
  moe = MoeSet::from(dense, cfg, nc);
  const int E = cfg.experts;
  common::IqStoreConfig sc;
  sc.first_layer = kMtpLayer, sc.layers = 1, sc.experts = E, sc.hidden = H, sc.inter = cfg.moe_inter, sc.cards = nc;
  experts = std::make_unique<common::IqExpertStore>(fab, sc);
  common::IqStoreOptions so;
  so.model_dir = dir;
  so.threads = opt.threads;
  so.populate = false;
  experts->load(so);
  if (experts->hot_count(0) != E)
    throw std::runtime_error("glm53 mtp: " + std::to_string(experts->hot_count(0)) + " of " + std::to_string(E) + " routed experts fit in VRAM; the drafter needs all");
  if (experts->layout(0).inter_c() != moe.shape.inter_local()) throw std::runtime_error("glm53 mtp: the XIQ card blobs do not split the inner size as the MoE shape does");

  pin_e = static_cast<uint16_t *>(fab.alloc_host(static_cast<size_t>(kRows) * H * 2));
  pin_h = static_cast<uint16_t *>(fab.alloc_host(static_cast<size_t>(kMaxRows) * H * 2));
  pin_pos = static_cast<int32_t *>(fab.alloc_host(static_cast<size_t>(kPinInts) * 4));
  pin_map = static_cast<int32_t *>(fab.alloc_host(static_cast<size_t>(kMtpMapInts) * 4));
  const size_t R = static_cast<size_t>(kRows), Hs = static_cast<size_t>(H), P = static_cast<size_t>(cap / k::kMlaPage), NS = states.size();
  pages = P;
  cards.resize(static_cast<size_t>(nc));
  for (int c = 0; c < nc; ++c) {
    Card &K = cards[static_cast<size_t>(c)];
    auto &q = fab.compute(static_cast<size_t>(c));
    auto dev = [&](size_t bytes) {
      bytes = std::max<size_t>(bytes, 64);
      void *ptr = fab.alloc(static_cast<size_t>(c), bytes);
      q.memset(ptr, 0, bytes);
      K.mem.push_back(ptr);
      K.bytes += bytes;
      return ptr;
    };
    auto vec = [&](const char *rest) {
      const auto &t = dense.at(c, block_name(kMtpLayer, rest));
      if (t.bytes != Hs * 4) throw std::runtime_error(std::string("glm53 mtp: ") + rest + " must be fp32 [hidden]");
      return reinterpret_cast<const float *>(t.ptr);
    };
    K.enorm = vec("nextn.enorm.weight"), K.hnorm = vec("nextn.hnorm.weight"), K.head_norm = vec("nextn.shared_head_norm.weight");
    K.attn_norm = vec("attn_norm.weight"), K.ffn_norm = vec("ffn_norm.weight");
    K.ehw = dense.at(c, block_name(kMtpLayer, "nextn.eh_proj.weight")).dense();
    if (K.ehw.n != H || K.ehw.k != 2 * H) throw std::runtime_error("glm53 mtp: nextn.eh_proj must be [hidden][2 hidden]");
    K.e = static_cast<bf16 *>(dev(R * Hs * 2)), K.h = static_cast<bf16 *>(dev(R * Hs * 2)), K.eh = static_cast<bf16 *>(dev(R * Hs * 4));
    K.f = static_cast<float *>(dev(R * Hs * 4));
    K.x0 = static_cast<bf16 *>(dev(R * Hs * 2)), K.x1 = static_cast<bf16 *>(dev(R * Hs * 2)), K.x2 = static_cast<bf16 *>(dev(R * Hs * 2));
    K.xn = static_cast<bf16 *>(dev(R * Hs * 2)), K.y = static_cast<bf16 *>(dev(R * Hs * 2));
    K.posw = static_cast<int32_t *>(dev(R * k::kSegRec * 4));
    K.map = static_cast<int32_t *>(dev(static_cast<size_t>(kMtpMapInts) * 4));
    if (c == 0) K.picks = static_cast<int32_t *>(dev(static_cast<size_t>(kPinInts) * 4));
    K.keep = static_cast<bf16 *>(dev(NS * Hs * 2));
    K.err = static_cast<uint32_t *>(dev(256));
    const bool host_mail = true;
    K.pw.inbox = static_cast<uint32_t *>(fab.alloc_mailbox(static_cast<size_t>(c), k::pair_wire_words(H, nc) * 4, host_mail));
    K.mem.push_back(K.pw.inbox);
    K.pw.error = K.err;
    // the MLA caches and the scratch, as the trunk's (model.cpp): state s owns the pages [s P, s P + P) (with one state:
    // the identity page table)
    const auto lsh = mla.shape_of(c);
    {
      std::vector<int32_t> ident(NS * P);
      for (size_t i = 0; i < NS * P; ++i) ident[i] = static_cast<int32_t>(i);
      auto *table = static_cast<int32_t *>(dev(NS * P * 4));
      q.memcpy(table, ident.data(), NS * P * 4).wait();
      K.lc.pages = table;
    }
    k::mla_alloc_latent(K.lc, NS * P, k::mla_int8(), dev);
    K.lc.kc = static_cast<bf16 *>(dev(NS * P * k::mla_page_kc_elems() * 2));
    K.lc.ring = static_cast<bf16 *>(dev(NS * kRingElems * 2));
    K.lc.max_tokens = static_cast<int>(cap);
    K.lc.slot_pages = NS > 1 ? static_cast<int>(P) : 0;
    auto &ls = K.lsc;
    ls.ya = static_cast<float *>(dev(R * lsh.a_n() * 4));
    ls.yi = static_cast<float *>(dev(R * lsh.ia_n() * 4));
    ls.qr = static_cast<bf16 *>(dev(R * lsh.q_rank * 2));
    ls.yq = static_cast<float *>(dev(R * lsh.q_n() * 4));
    ls.yiq = static_cast<float *>(dev(R * lsh.iq_n() * 4));
    ls.qabs = static_cast<bf16 *>(dev(R * lsh.hq() * lsh.latent * 2));
    ls.kg = static_cast<bf16 *>(dev(R * 2 * lsh.idx_dim * 2));
    ls.iw = static_cast<float *>(dev(R * lsh.idx_heads * 4));
    ls.nblk = static_cast<int32_t *>(dev(R * 4));
    ls.score = static_cast<uint32_t *>(dev(k::mla_score_words(static_cast<int>(cap), kRows) * 4));
    ls.cand_key = static_cast<uint32_t *>(dev(R * 16 * 512 * 4));
    ls.cand_id = static_cast<int32_t *>(dev(R * 16 * 512 * 4));
    ls.cand_n = static_cast<int32_t *>(dev(R * 16 * 4));
    ls.sel = static_cast<int32_t *>(dev(R * 512 * 4));
    ls.sel_n = static_cast<int32_t *>(dev(R * 4));
    ls.part = static_cast<float *>(dev(k::mla_part_floats(lsh, kRows) * 4));
    ls.ol = static_cast<bf16 *>(dev(R * lsh.hq() * lsh.latent * 2));
    ls.attn = static_cast<bf16 *>(dev(R * lsh.o_k() * 2));
    ls.partial = static_cast<float *>(dev(R * Hs * 4));
    // MoE: every expert hot
    const auto msh = moe.shape_of(c);
    k::MoeWeights &mw = moe.w[static_cast<size_t>(c)][0];
    K.msc.logits = static_cast<float *>(dev(R * mw.router.n * 4));
    K.msc.route = static_cast<k::MoeRoute *>(dev(sizeof(k::MoeRoute)));
    K.msc.h = static_cast<bf16 *>(dev(k::moe_h_elems(msh) * 2));
    K.msc.partial = static_cast<float *>(dev(k::moe_partial_elems(msh) * 4));
    K.mw.inbox = static_cast<uint32_t *>(fab.alloc_mailbox(static_cast<size_t>(c), k::moe_wire_words(msh) * 4, host_mail));
    K.mem.push_back(K.mw.inbox);
    K.mw.error = K.err + 16;
    std::vector<const uint8_t *> t(static_cast<size_t>(E));
    for (int e = 0; e < E; ++e) t[static_cast<size_t>(e)] = experts->card_blob(0, e, c);
    K.tab = static_cast<const uint8_t **>(dev(t.size() * 8));
    K.cold = static_cast<uint8_t *>(dev(std::max<size_t>(t.size(), 4096)));
    q.memcpy(K.tab, t.data(), t.size() * 8).wait();
    mw.blobs = K.tab;
    mw.cold = K.cold;
    mw.iq = experts->layout(0);
    q.wait();
  }
  k::WireQuad pq, mq;  // TP4/TP8: multi-card recursive-doubling wires
  pq.cards = mq.cards = nc;
  for (int c = 0; c < nc && (nc == 4 || nc == 8); ++c) pq.inbox[static_cast<size_t>(c)] = cards[static_cast<size_t>(c)].pw.inbox, mq.inbox[static_cast<size_t>(c)] = cards[static_cast<size_t>(c)].mw.inbox;
  for (int c = 0; c < nc; ++c) {
    Card &K = cards[static_cast<size_t>(c)];
    auto &q = fab.compute(static_cast<size_t>(c));
    if (nc == 4 || nc == 8) {
      K.pw.quad = pq, K.mw.quad = mq;
      K.pw.quad.card = K.mw.quad.card = c;
    } else {
      K.pw.peer_inbox = cards[static_cast<size_t>(c ^ 1)].pw.inbox;
      K.mw.peer_inbox = cards[static_cast<size_t>(c ^ 1)].mw.inbox;
    }
    k::pair_wire_init(q, H, K.pw.inbox, nc).wait();
    k::moe_wire_init(q, moe.shape_of(c), K.mw.inbox).wait();
  }
  guard.p = nullptr;
}

void GlmMtpDrafter::Impl::release_all() {
  for (size_t c = 0; c < cards.size(); ++c) {
    try {
      fab.compute(c).wait();
    } catch (...) {
    }
  }
  graphs.clear();
  experts.reset();
  for (Card &K : cards) {
    for (void *ptr : K.mem) fab.release(ptr);
    K.mem.clear();
  }
  for (void *ptr : {static_cast<void *>(pin_e), static_cast<void *>(pin_h), static_cast<void *>(pin_pos), static_cast<void *>(pin_map)})
    if (ptr) fab.release(ptr);
  pin_e = pin_h = nullptr, pin_pos = pin_map = nullptr;
}

GlmMtpDrafter::Impl::~Impl() { release_all(); }

// Queues one step of `rows` rows at positions pos .. pos + rows - 1 and moves pos; no wait (drain() after the last
// queued step). The rows' embeddings: pin_e (the caller filled it; it is read when the copy runs, so one such step per
// drain), or with `chain` the row of the last pick, gathered on each card from the head's table by the id in the card's
// own tokens[tok_at] (the pick's merge leaves every card the same global id: head.hpp of the kernels). The hidden rows:
// pin_h (head_row < 0), or rows head_row .. head_row + rows - 1 of the head's `out` on each card (the trunk's normed
// hidden, or the last pass's), read in place. Every card's launches of a block are queued before the next block's (the
// wires' mailbox waits find the partner's launch queued). The step's last launch writes rows 0 .. rows - 1 of `out`.
void GlmMtpDrafter::Impl::queue_pass(int rows, int head_row, Pick pick, bool chain) {
  State &S = states[static_cast<size_t>(cur)];
  int64_t &pos = S.pos;
  if (pos + rows > cap) throw std::runtime_error("glm53 mtp: position " + std::to_string(pos + rows) + " is past the drafter's context " + std::to_string(cap));
  const size_t row_bytes = static_cast<size_t>(H) * 2, cs_rows = static_cast<size_t>(rows);
  int32_t *pin = pin_pos + queued * k::kSegRec;
  std::fill(pin, pin + k::kSegRec, 0);
  pin[k::kSegPos] = static_cast<int32_t>(pos);
  pin[k::kSegSlot] = cur;
  if (!chain && pos == 0) std::memset(pin_e, 0, row_bytes);  // position 0 has no token input (the reference masks its embedding)
  k::MlaStep st;
  st.pos_bound = static_cast<int>(std::min<int64_t>(cap, (pos + rows + k::kMlaPage - 1) / k::kMlaPage * k::kMlaPage));
  st.stride = states.size() > 1 ? k::kSegRec : 0;  // one state: the bare position word (slot 0)
  for (int c = 0; c < nc; ++c) {
    auto &q = fab.compute(static_cast<size_t>(c));
    Card &K = cards[static_cast<size_t>(c)];
    if (chain) k::embed_gather(q, head.embed_table(c), head.card(c).tokens + tok_at, 1, H, 1, K.e);
    else q.memcpy(K.e, pin_e, cs_rows * row_bytes);
    if (head_row < 0) q.memcpy(K.h, pin_h, cs_rows * row_bytes);
    const bf16 *h = head_row < 0 ? K.h : head.card(c).out + static_cast<size_t>(head_row) * H;
    q.memcpy(K.posw, pin, static_cast<size_t>(k::kSegRec) * 4);
    add_norm(q, rows, H, K.e, nullptr, nullptr, K.enorm, eps, K.eh, 2 * H);
    add_norm(q, rows, H, h, nullptr, nullptr, K.hnorm, eps, K.eh + H, 2 * H);
    k::dense_gemm(q, rows, K.eh, K.ehw, K.f);
    to_bf16(q, cs_rows * H, K.f, K.x0);
    add_norm(q, rows, H, K.x0, nullptr, nullptr, K.attn_norm, eps, K.xn, H);
    st.pos = K.posw;
    k::mla_decode(q, mla.shape_of(c), rows, K.xn, mla.w[static_cast<size_t>(c)][static_cast<size_t>(kMtpLayer)], K.lc, st, K.lsc, &K.pw, pair_parity, K.y);
  }
  pair_parity ^= 1;
  for (int c = 0; c < nc; ++c) {
    auto &q = fab.compute(static_cast<size_t>(c));
    Card &K = cards[static_cast<size_t>(c)];
    add_norm(q, rows, H, K.x0, K.y, K.x1, K.ffn_norm, eps, K.xn, H);
    k::moe_decode(q, moe.shape_of(c), rows, K.xn, moe.w[static_cast<size_t>(c)][0], K.msc, &K.mw, moe_parity, K.y);
  }
  moe_parity ^= 1;
  for (int c = 0; c < nc; ++c) {
    Card &K = cards[static_cast<size_t>(c)];
    add_norm(fab.compute(static_cast<size_t>(c)), rows, H, K.x1, K.y, K.x2, K.head_norm, eps, head.card(c).out, H);
  }
  if (pick == Pick::rows) {
    head.lm_pick(rows);
    tok_at = rows - 1;
  } else if (pick == Pick::last) {
    head.lm_pick_row(rows - 1, npick);
    tok_at = npick++;
  }
  for (int r = 0; r < rows; ++r) S.ring_pos[(pos + r) % k::kMlaRing] = pos + r;
  pos += rows;
  last_rows = rows;
  S.last_draft = -1;
  ++queued;
}

void GlmMtpDrafter::Impl::queue_block(int rows, bool head_h, const int32_t *pin, int recs, int seg_rows, int64_t bound) {
  k::MlaStep st;
  st.pos_bound = static_cast<int>(bound);
  st.stride = k::kSegRec;
  st.seg_rows = seg_rows;
  for (int c = 0; c < nc; ++c) {
    auto &q = fab.compute(static_cast<size_t>(c));
    Card &K = cards[static_cast<size_t>(c)];
    q.memcpy(K.posw, pin, static_cast<size_t>(recs) * k::kSegRec * 4);
    const bf16 *h = head_h ? head.card(c).out : K.h;
    if (norm_fuse) {
      in_norm(q, rows, H, K.e, h, K.enorm, K.hnorm, eps, K.eh);
      k::dense_gemm(q, rows, K.eh, K.ehw, K.f);
      cast_norm(q, rows, H, K.f, K.x0, K.attn_norm, eps, K.xn);
    } else {
      add_norm(q, rows, H, K.e, nullptr, nullptr, K.enorm, eps, K.eh, 2 * H);
      add_norm(q, rows, H, h, nullptr, nullptr, K.hnorm, eps, K.eh + H, 2 * H);
      k::dense_gemm(q, rows, K.eh, K.ehw, K.f);
      to_bf16(q, static_cast<size_t>(rows) * H, K.f, K.x0);
      add_norm(q, rows, H, K.x0, nullptr, nullptr, K.attn_norm, eps, K.xn, H);
    }
    st.pos = K.posw;
    k::mla_decode(q, mla.shape_of(c), rows, K.xn, mla.w[static_cast<size_t>(c)][static_cast<size_t>(kMtpLayer)], K.lc, st, K.lsc, &K.pw, pair_parity, K.y);
  }
  pair_parity ^= 1;
  for (int c = 0; c < nc; ++c) {
    auto &q = fab.compute(static_cast<size_t>(c));
    Card &K = cards[static_cast<size_t>(c)];
    add_norm(q, rows, H, K.x0, K.y, K.x1, K.ffn_norm, eps, K.xn, H);
    k::moe_decode(q, moe.shape_of(c), rows, K.xn, moe.w[static_cast<size_t>(c)][0], K.msc, &K.mw, moe_parity, K.y);
  }
  moe_parity ^= 1;
}

void GlmMtpDrafter::Impl::launch_segs(const std::vector<MtpSeg> &segs, int S, const std::vector<int> &ds, int chains, const int64_t *bounds, int32_t *picks) {
  const int N = static_cast<int>(segs.size()), nd = static_cast<int>(ds.size()), rows = N * S;
  const size_t row_bytes = static_cast<size_t>(H) * 2;
  // pass 1: the embeddings and the hiddens (a padding row repeats the segment's last row), read before a launch
  // writes the head
  for (int c = 0; c < nc; ++c) {
    auto &q = fab.compute(static_cast<size_t>(c));
    Card &K = cards[static_cast<size_t>(c)];
    q.memcpy(K.e, pin_e, static_cast<size_t>(rows) * row_bytes);
    if (graph_on || norm_fuse) q.memcpy(K.map, pin_map, static_cast<size_t>(kMtpMapInts) * 4);
    if (graph_on) {
      row_gather(q, rows, H, K.map, head.card(c).out, K.keep, K.h);
      continue;
    }
    for (int g = 0; g < N; ++g) {
      const MtpSeg &sg = segs[static_cast<size_t>(g)];
      const bf16 *src = sg.head_row < 0 ? K.keep + static_cast<size_t>(sg.state) * H : head.card(c).out + static_cast<size_t>(sg.head_row) * H;
      q.memcpy(K.h + static_cast<size_t>(g * S) * H, src, static_cast<size_t>(sg.rows) * row_bytes);
      for (int r = sg.rows; r < S; ++r) q.memcpy(K.h + static_cast<size_t>(g * S + r) * H, src + static_cast<size_t>(sg.rows - 1) * H, row_bytes);
    }
  }
  queue_block(rows, false, pin_pos, N, N > 1 ? S : 0, bounds[0]);
  if (nd > 0) {
    // the drafting segments' last rows, packed: row j of the head's `out` = the j-th drafting segment's
    for (int c = 0; c < nc; ++c) {
      auto &q = fab.compute(static_cast<size_t>(c));
      Card &K = cards[static_cast<size_t>(c)];
      bf16 *out = head.card(c).out;
      if (norm_fuse) {
        map_norm(q, 0, nd, H, K.map + kMtpMapLast, K.x1, K.y, K.head_norm, eps, out);
        continue;
      }
      for (int j = 0; j < nd; ++j) {
        if (graph_on) {
          map_norm(q, j, 1, H, K.map + kMtpMapLast, K.x1, K.y, K.head_norm, eps, out);
          continue;
        }
        const size_t at = static_cast<size_t>(ds[static_cast<size_t>(j)] * S + segs[static_cast<size_t>(ds[static_cast<size_t>(j)])].rows - 1) * H;
        add_norm(q, 1, H, K.x1 + at, K.y + at, nullptr, K.head_norm, eps, out + static_cast<size_t>(j) * H, H);
      }
    }
    head.lm_pick(nd);
    fab.compute(0).memcpy(picks, head.card(0).tokens, static_cast<size_t>(nd) * 4);
  }
  // the chain: one row per drafting sequence, from the pass before it (its normed hidden in `out`, its pick in the
  // head's tokens, both read on the cards)
  for (int i = 0; i < chains; ++i) {
    for (int c = 0; c < nc; ++c)
      k::embed_gather(fab.compute(static_cast<size_t>(c)), head.embed_table(c), head.card(c).tokens, nd, H, 1, cards[static_cast<size_t>(c)].e);
    queue_block(nd, true, pin_pos + (N + i * nd) * k::kSegRec, nd, nd > 1 ? 1 : 0, bounds[1 + i]);
    for (int c = 0; c < nc; ++c) {
      Card &K = cards[static_cast<size_t>(c)];
      add_norm(fab.compute(static_cast<size_t>(c)), nd, H, K.x1, K.y, nullptr, K.head_norm, eps, head.card(c).out, H);
    }
    head.lm_pick(nd);
    fab.compute(0).memcpy(picks + static_cast<size_t>(i + 1) * nd, head.card(0).tokens, static_cast<size_t>(nd) * 4);
  }
}

// launch_segs as one graph per card: recorded on the key's first call, replayed on the later ones (the pattern of
// model.cpp's step graphs). Every card's graph is in flight with the others': the mailbox waits inside them pair up.
// The picks go to card 0's `picks`.
void GlmMtpDrafter::Impl::run_segs(const MtpGraphKey &key, const std::vector<MtpSeg> &segs, int S, const std::vector<int> &ds, int chains) {
  namespace sx = sycl::ext::oneapi::experimental;
  auto it = graphs.find(key);
  if (it == graphs.end() && !graph_failed) {
    std::vector<sx::command_graph<sx::graph_state::modifiable>> g;
    for (int c = 0; c < nc; ++c) g.emplace_back(fab.compute(static_cast<size_t>(c)).get_context(), fab.compute(static_cast<size_t>(c)).get_device());
    const int pp = pair_parity, mp = moe_parity;
    for (int c = 0; c < nc; ++c) g[static_cast<size_t>(c)].begin_recording(fab.compute(static_cast<size_t>(c)));
    try {
      launch_segs(segs, S, ds, chains, key.bounds.data(), cards[0].picks);
    } catch (...) {
      for (auto &one : g) one.end_recording();
      pair_parity = pp, moe_parity = mp;
      throw;
    }
    for (auto &one : g) one.end_recording();
    const bool ends = pair_parity == key.end_pair() && moe_parity == key.end_moe();
    pair_parity = pp, moe_parity = mp;  // recording ran nothing
    if (!ends) throw std::logic_error("glm53 mtp: a recorded draft's launches do not end at its key's wire parities");
    try {
      std::vector<Exec> exec;
      for (auto &one : g) exec.push_back(one.finalize());
      if (graphs.size() >= kGraphCap) graphs.clear();  // none is in flight: every draft_segs call ends with a wait
      it = graphs.emplace(key, std::move(exec)).first;
    } catch (const std::exception &x) {
      std::fprintf(stderr, "glm53 mtp: draft graph finalize: %s; the drafts run without a graph from here\n", x.what());
      graph_failed = true;
    }
  }
  if (it == graphs.end()) return launch_segs(segs, S, ds, chains, key.bounds.data(), cards[0].picks);
  for (int c = 0; c < nc; ++c) fab.compute(static_cast<size_t>(c)).ext_oneapi_graph(it->second[static_cast<size_t>(c)]);
  pair_parity = key.end_pair(), moe_parity = key.end_moe();
}

// One wait for everything queued. Queued behind it, so read in that wait: the 1-row picks of the queued passes (card
// 0's tokens) and every card's sticky wire error words. Throws on a mailbox timeout.
std::vector<int32_t> GlmMtpDrafter::Impl::drain() {
  std::vector<int32_t> picks(static_cast<size_t>(npick));
  std::vector<std::array<uint32_t, 18>> e(static_cast<size_t>(nc));  // per card: [0] pw, [16] mw, [17] the head's pick wire
  for (int c = 0; c < nc; ++c) {
    auto &q = fab.compute(static_cast<size_t>(c));
    q.memcpy(e[static_cast<size_t>(c)].data(), cards[static_cast<size_t>(c)].err, 17 * sizeof(uint32_t));
    q.memcpy(&e[static_cast<size_t>(c)][17], head.card(c).wire.error, sizeof(uint32_t));
  }
  if (npick > 0) fab.compute(0).memcpy(picks.data(), head.card(0).tokens, picks.size() * 4);
  queued = npick = 0;
  std::exception_ptr failed;  // every card's copies end before `e` and `picks` go, also when a card throws
  for (int c = 0; c < nc; ++c) {
    try {
      fab.compute(static_cast<size_t>(c)).wait_and_throw();
    } catch (...) {
      if (!failed) failed = std::current_exception();
    }
  }
  if (failed) std::rethrow_exception(failed);
  for (int c = 0; c < nc; ++c) {
    const auto &w = e[static_cast<size_t>(c)];
    if (w[0] | w[16] | w[17]) throw std::runtime_error("glm53 mtp: a mailbox wait timed out on card " + std::to_string(c));
  }
  return picks;
}

// One step, waited for. pick: every row's pick is returned (false: no lm_head, a pass that only fills the cache).
std::vector<int32_t> GlmMtpDrafter::Impl::pass(int rows, int head_row, bool pick) {
  queue_pass(rows, head_row, pick ? Pick::rows : Pick::none, false);
  drain();
  if (!pick) return {};
  std::vector<int32_t> picks = head.tokens(0, rows);
  states[static_cast<size_t>(cur)].last_draft = picks.back();
  return picks;
}

// k_ passes of one row behind the last picking pass (queued or drained), each from the pass before it: its normed
// hidden in the head's `out` and its pick on the cards. No host wait between the passes: one drain for them and for
// what was queued before (more than kQueueMax passes: a drain per kQueueMax). Returns the 1-row picks of every drained
// pass, in order.
std::vector<int32_t> GlmMtpDrafter::Impl::chain(int k_) {
  const int64_t pos = states[static_cast<size_t>(cur)].pos;
  if (pos + k_ > cap) throw std::runtime_error("glm53 mtp: position " + std::to_string(pos + k_) + " is past the drafter's context " + std::to_string(cap));
  std::vector<int32_t> out;
  auto take = [&] {
    const std::vector<int32_t> d = drain();
    out.insert(out.end(), d.begin(), d.end());
  };
  for (int i = 0; i < k_; ++i) {
    if (queued == kQueueMax) take();
    queue_pass(1, last_rows - 1, Pick::last, true);
  }
  take();
  if (!out.empty()) states[static_cast<size_t>(cur)].last_draft = out.back();
  return out;
}

GlmMtpDrafter::GlmMtpDrafter(Fabric &fab, const load::DenseStore &trunk, Head &head, const Config &cfg, const std::string &sidecar_dir, const MtpDrafterOptions &opt)
    : p_(std::make_unique<Impl>(fab, trunk, head, cfg, sidecar_dir, opt)) {}

GlmMtpDrafter::~GlmMtpDrafter() = default;

int GlmMtpDrafter::states() const { return static_cast<int>(p_->states.size()); }

void GlmMtpDrafter::use(int state) {
  if (state < 0 || state >= states()) throw std::invalid_argument("glm53 mtp: state " + std::to_string(state) + " of " + std::to_string(states()));
  p_->cur = state;
}

void GlmMtpDrafter::reset() { p_->states[static_cast<size_t>(p_->cur)] = Impl::State{}; }

int64_t GlmMtpDrafter::position() const { return p_->states[static_cast<size_t>(p_->cur)].pos; }

void GlmMtpDrafter::rollback(int64_t pos) {
  p_->check_restart(p_->cur, pos);
  Impl::State &st = p_->states[static_cast<size_t>(p_->cur)];
  st.pos = pos, st.last_draft = -1;
}

std::vector<int32_t> GlmMtpDrafter::draft_rows(const uint16_t *hidden, const int32_t *token_ids, int64_t pos, int rows) {
  if (rows < 1 || rows > kMaxRows) throw std::invalid_argument("glm53 mtp: rows 1.." + std::to_string(kMaxRows));
  if (pos != position()) throw std::invalid_argument("glm53 mtp: a pass at position " + std::to_string(pos) + ", the cache is at " + std::to_string(position()) + " (rollback first)");
  for (int r = 0; r < rows; ++r) p_->set_token(r, token_ids[r]);
  std::memcpy(p_->pin_h, hidden, static_cast<size_t>(rows) * p_->H * 2);
  return p_->pass(rows, -1);
}

std::vector<int32_t> GlmMtpDrafter::draft_rows_head(int first_row, const int32_t *token_ids, int64_t pos, int rows, bool pick) {
  if (rows < 1 || rows > kMaxRows || first_row < 0 || first_row + rows > kRows)
    throw std::invalid_argument("glm53 mtp: 1.." + std::to_string(kMaxRows) + " head rows inside 0.." + std::to_string(kRows - 1));
  if (pos != position()) throw std::invalid_argument("glm53 mtp: a pass at position " + std::to_string(pos) + ", the cache is at " + std::to_string(position()) + " (rollback first)");
  for (int r = 0; r < rows; ++r) p_->set_token(r, token_ids[r]);
  return p_->pass(rows, first_row, pick);
}

std::vector<int32_t> GlmMtpDrafter::draft_head_chain(int first_row, const int32_t *token_ids, int64_t pos, int rows, int depth) {
  if (rows < 1 || rows > kMaxRows || first_row < 0 || first_row + rows > kRows || depth < 1)
    throw std::invalid_argument("glm53 mtp: 1.." + std::to_string(kMaxRows) + " head rows inside 0.." + std::to_string(kRows - 1) + ", a depth of 1 or more");
  if (pos != position()) throw std::invalid_argument("glm53 mtp: a pass at position " + std::to_string(pos) + ", the cache is at " + std::to_string(position()) + " (rollback first)");
  if (pos + rows + depth - 1 > p_->cap)  // before anything is queued
    throw std::runtime_error("glm53 mtp: position " + std::to_string(pos + rows + depth - 1) + " is past the drafter's context " + std::to_string(p_->cap));
  for (int r = 0; r < rows; ++r) p_->set_token(r, token_ids[r]);
  p_->queue_pass(rows, first_row, Impl::Pick::last, false);
  return p_->chain(depth - 1);
}

std::vector<int32_t> GlmMtpDrafter::draft_chain(int k_) {
  if (k_ < 1) return {};
  if (p_->states[static_cast<size_t>(p_->cur)].last_draft < 0) throw std::invalid_argument("glm53 mtp: draft_chain needs a pass before it");
  return p_->chain(k_);
}

int32_t GlmMtpDrafter::draft_step(const uint16_t *hidden, int32_t token_id, int64_t pos) { return draft_rows(hidden, &token_id, pos, 1)[0]; }

std::vector<int32_t> GlmMtpDrafter::draft_k(const uint16_t *hidden, int32_t token_id, int64_t pos, int k_) {
  if (k_ < 1) throw std::invalid_argument("glm53 mtp: draft_k needs k >= 1");
  std::vector<int32_t> out{draft_step(hidden, token_id, pos)};
  const std::vector<int32_t> more = draft_chain(k_ - 1);
  out.insert(out.end(), more.begin(), more.end());
  return out;
}

void GlmMtpDrafter::last_hidden(uint16_t *dst) const {
  p_->fab.compute(0).memcpy(dst, p_->head.card(0).out + static_cast<size_t>(p_->last_rows - 1) * p_->H, static_cast<size_t>(p_->H) * 2).wait();
}

std::vector<std::vector<int32_t>> GlmMtpDrafter::draft_segs(const std::vector<MtpSeg> &segs, int depth) {
  Impl &p = *p_;
  const int N = static_cast<int>(segs.size()), H = p.H;
  std::vector<std::vector<int32_t>> out(segs.size());
  if (N == 0) return out;
  depth = std::max(depth, 0);
  int S = 0, nd = 0;
  std::vector<bool> seen(p.states.size(), false);
  const int64_t text_cap = p.cap - (states() > 1 ? k::kMlaPage : 0);  // (the page past it holds padding rows only)
  for (const MtpSeg &g : segs) {
    if (g.state < 0 || g.state >= states() || seen[static_cast<size_t>(g.state)]) throw std::invalid_argument("glm53 mtp: a draft_segs call takes each state once");
    seen[static_cast<size_t>(g.state)] = true;
    if (g.rows < 1 || g.rows > kMtpSegRows || !g.tok || (g.head_row < 0 ? g.rows != 1 : g.head_row + g.rows > kRows))
      throw std::invalid_argument("glm53 mtp: a segment has 1.." + std::to_string(kMtpSegRows) + " rows of the head, or the kept row");
    p.check_restart(g.state, g.pos);
    const bool drafts = g.draft && depth > 0;
    if (g.pos + g.rows + (drafts ? depth - 1 : 0) > text_cap)
      throw std::runtime_error("glm53 mtp: position " + std::to_string(g.pos + g.rows + (drafts ? depth - 1 : 0)) + " is past the drafter's context " + std::to_string(text_cap));
    S = std::max(S, g.rows);
    nd += drafts;
  }
  const int rows = N * S, chains = nd > 0 ? depth - 1 : 0;
  if (rows > kRows || (N + chains * nd) * k::kSegRec > kPinInts || p.queued != 0 || (N > 1 && states() == 1))
    throw std::invalid_argument("glm53 mtp: a draft_segs call of " + std::to_string(N) + " segments, " + std::to_string(rows) + " rows");
  const auto bound_of = [&](int64_t need) { return std::min<int64_t>(p.cap, (need + k::kMlaPage - 1) / k::kMlaPage * k::kMlaPage); };
  const MtpGraphKey key = mtp_graph_key(segs, depth, p.pair_parity, p.moe_parity, p.cap);
  std::vector<int64_t> bounds = key.bounds;  // each block's MLA bound; without the graphs: a page's, below
  // pass 1: the records, the tokens' embeddings (a padding row repeats the segment's last row)
  std::fill(p.pin_pos, p.pin_pos + (N + chains * nd) * k::kSegRec, 0);
  int64_t need = 0;
  for (int g = 0; g < N; ++g) {
    const MtpSeg &sg = segs[static_cast<size_t>(g)];
    p.pin_pos[g * k::kSegRec + k::kSegPos] = static_cast<int32_t>(sg.pos);
    p.pin_pos[g * k::kSegRec + k::kSegSlot] = sg.state;
    need = std::max(need, sg.pos + S);
    for (int r = 0; r < S; ++r) {
      p.set_token(g * S + r, sg.tok[std::min(r, sg.rows - 1)]);
      if (sg.pos + r == 0) std::memset(p.pin_e + static_cast<size_t>(g * S + r) * H, 0, static_cast<size_t>(H) * 2);  // position 0 has no token input
    }
  }
  if (!p.graph_on) bounds[0] = bound_of(need);
  std::vector<int> ds;  // the drafting segments
  for (int g = 0; g < N && nd > 0; ++g)
    if (segs[static_cast<size_t>(g)].draft) ds.push_back(g);
  // the chain passes' records: pass i has one row per drafting sequence, i positions after its last row
  const auto chain_at = [&](int i, int j) {
    const MtpSeg &sg = segs[static_cast<size_t>(ds[static_cast<size_t>(j)])];
    return sg.pos + sg.rows + i;
  };
  for (int i = 0; i < chains; ++i) {
    int32_t *rec = p.pin_pos + (N + i * nd) * k::kSegRec;
    need = 0;
    for (int j = 0; j < nd; ++j) {
      rec[j * k::kSegRec + k::kSegPos] = static_cast<int32_t>(chain_at(i, j));
      rec[j * k::kSegRec + k::kSegSlot] = segs[static_cast<size_t>(ds[static_cast<size_t>(j)])].state;
      need = std::max(need, chain_at(i, j) + 1);
    }
    if (!p.graph_on) bounds[static_cast<size_t>(1 + i)] = bound_of(need);
  }
  if (p.graph_on || p.norm_fuse) mtp_seg_map(segs, S, nd > 0, p.pin_map);
  std::vector<int32_t> picks(static_cast<size_t>(depth) * static_cast<size_t>(nd));
  if (p.graph_on) {
    p.run_segs(key, segs, S, ds, chains);
    if (nd > 0) p.fab.compute(0).memcpy(picks.data(), p.cards[0].picks, picks.size() * 4);
  } else {
    p.launch_segs(segs, S, ds, chains, bounds.data(), picks.data());
  }
  for (const MtpSeg &sg : segs) {
    Impl::State &st = p.states[static_cast<size_t>(sg.state)];
    for (int r = 0; r < S; ++r) st.ring_pos[(sg.pos + r) % k::kMlaRing] = r < sg.rows ? sg.pos + r : -1;
    st.pos = sg.pos + sg.rows;
    st.last_draft = -1;
  }
  for (int i = 0; i < chains; ++i)
    for (int j = 0; j < nd; ++j)
      p.states[static_cast<size_t>(segs[static_cast<size_t>(ds[static_cast<size_t>(j)])].state)].ring_pos[chain_at(i, j) % k::kMlaRing] = -1;  // a draft's index row, not the text's
  p.last_rows = 1;
  p.queued = 1;
  p.drain();  // one wait: the picks' copies above are queued before it
  for (int j = 0; j < nd; ++j) {
    std::vector<int32_t> &o = out[static_cast<size_t>(ds[static_cast<size_t>(j)])];
    for (int i = 0; i < depth; ++i) o.push_back(picks[static_cast<size_t>(i * nd + j)]);
  }
  return out;
}

void GlmMtpDrafter::keep(int state, int head_row) {
  if (state < 0 || state >= states() || head_row < 0 || head_row >= kRows) throw std::invalid_argument("glm53 mtp: keep: a state and a row of the head");
  for (int c = 0; c < p_->nc; ++c)
    p_->fab.compute(static_cast<size_t>(c)).memcpy(p_->cards[static_cast<size_t>(c)].keep + static_cast<size_t>(state) * p_->H,
                                                 p_->head.card(c).out + static_cast<size_t>(head_row) * p_->H, static_cast<size_t>(p_->H) * 2);
}

size_t GlmMtpDrafter::snap_bytes() const { return kRingElems * 2 + static_cast<size_t>(p_->H) * 2; }

void GlmMtpDrafter::snap_copy(int state, int card, void *host, bool save) {
  if (state < 0 || state >= states()) throw std::invalid_argument("glm53 mtp: state " + std::to_string(state) + " of " + std::to_string(states()));
  auto &q = p_->fab.compute(static_cast<size_t>(card));
  const Impl::Card &K = p_->cards[static_cast<size_t>(card)];
  char *h = static_cast<char *>(host);
  const auto copy = [&](void *dev, size_t bytes) {
    if (save) q.memcpy(h, dev, bytes);
    else q.memcpy(dev, h, bytes);
    h += bytes;
  };
  copy(K.lc.ring + static_cast<size_t>(state) * kRingElems, kRingElems * 2);
  copy(K.keep + static_cast<size_t>(state) * p_->H, static_cast<size_t>(p_->H) * 2);
}

MtpCursor GlmMtpDrafter::cursor(int state) const {
  const Impl::State &st = p_->states.at(static_cast<size_t>(state));
  MtpCursor c;
  c.pos = st.pos;
  std::copy(std::begin(st.ring_pos), std::end(st.ring_pos), std::begin(c.ring_pos));
  return c;
}

void GlmMtpDrafter::set_cursor(int state, const MtpCursor &c) {
  Impl::State &st = p_->states.at(static_cast<size_t>(state));
  st.pos = c.pos, st.last_draft = -1;
  std::copy(std::begin(c.ring_pos), std::end(c.ring_pos), std::begin(st.ring_pos));
}

void GlmMtpDrafter::fork(int dst, int src, int64_t pos) {
  if (dst < 0 || dst >= states() || src < 0 || src >= states() || pos < 0 || pos > p_->cap) throw std::invalid_argument("glm53 mtp: fork: two states and a position of the context");
  if (dst == src) return;
  const size_t P = p_->pages, n = static_cast<size_t>((pos + k::kMlaPage - 1) / k::kMlaPage);
  for (int c = 0; c < p_->nc; ++c)
    k::mla_copy_pages(p_->fab.compute(static_cast<size_t>(c)), p_->cards[static_cast<size_t>(c)].lc, static_cast<size_t>(dst) * P, static_cast<size_t>(src) * P, n);
}

int64_t GlmMtpDrafter::vram_bytes(int card) const {
  const size_t c = static_cast<size_t>(card);
  return static_cast<int64_t>(p_->dense.stats().card_alloc.at(c)) + p_->experts->hot_bytes(card) + static_cast<int64_t>(p_->cards.at(c).bytes);
}

int64_t GlmMtpDrafter::state_bytes(int card) const {
  const bool i8 = p_->cards.at(static_cast<size_t>(card)).lc.lat8 != nullptr;
  return static_cast<int64_t>(p_->pages * (k::mla_page_lat_bytes(i8) + k::mla_page_scale_bytes(i8) + k::mla_page_kc_elems() * 2) + p_->pages * 4 + kRingElems * 2 +
                              static_cast<size_t>(p_->H) * 2);
}

}  // namespace xenithium::arch::glm53
