// Xenithium · deepseek41 Model internals (model.cpp). Not a public header.
#pragma once

#include <stdexcept>
#include <utility>
#include <vector>

#include "layers.hpp"
#include "pp2_tp4.hpp"
#include "moe.hpp"
#include "xenithium/arch/deepseek41/model.hpp"
#include "xenithium/kernels/comm/wire.hpp"
#include "xenithium/kernels/moe/moe_cpu.hpp"
#include "xenithium/kernels/moe/moe_rows.hpp"

namespace xenithium::arch::deepseek41 {

struct Model::Pipeline {
  Pipeline(const l0::Loader &loader, Fabric &parent, const std::string &dir, ModelOptions options);
  // The A, B, A layout: the two handoffs. Group A calls it when its head and its selection buffers exist.
  void link_groups(Model &group_a);
  Fabric first, second;
  Model encoder;
  pp2::Handoff handoff[2];  // cards 0-3 to cards 4-7
  pp2::Handoff front[2];    // cards 4-7 to cards 0-3: the A, B, A layout only
  pp2::Carry carry;
  bool continuous;
  pp2::Layout layout;  // off: the stages split at handoff[0].split_layer()
  struct Preview {
    int depth = 0;
    float cutoff = 0;
    std::vector<int> lengths;
    int width = 1;
  } preview;
  std::vector<int32_t> prefix;
};

// One part of group A's layers (Model::Span). The same thread runs the two parts one after the other.
struct Model::Turn {
  Turn(Model &model, Span part) : m(model), cfg(model.cfg_) {
    if (m.part_ != Span::all || cfg.gap_end <= cfg.gap_first) throw std::logic_error("deepseek41 PP2: no such part of the layers");
    m.part_ = part;
    if (part == Span::front) m.cfg_.end_layer = cfg.gap_first;
    else m.cfg_.first_layer = cfg.gap_end;
    m.cfg_.gap_first = m.cfg_.gap_end = 0;
    swap();
  }
  ~Turn() {
    swap();
    m.cfg_.first_layer = cfg.first_layer, m.cfg_.end_layer = cfg.end_layer;
    m.cfg_.gap_first = cfg.gap_first, m.cfg_.gap_end = cfg.gap_end;
    m.part_ = Span::all;
  }
  Turn(const Turn &) = delete;
  Turn &operator=(const Turn &) = delete;

 private:
  void swap();
  Model &m;
  struct Range {
    int first_layer, end_layer, gap_first, gap_end;
    explicit Range(const Config &c) : first_layer(c.first_layer), end_layer(c.end_layer), gap_first(c.gap_first), gap_end(c.gap_end) {}
  } cfg;
};

struct Model::Sets {
  MhcSet mhc;
  CsaSet csa;
  EngramSet eng;
  MoeSet moe;
};

// One card's per-step buffers, the sequence's states and the wires. Step buffers hold kStepRows64 rows, zeroed, so rows
// past a step's live rows stay finite for the GEMMs' row shapes.
// The parts of a PP2 x TP4 step that XEN_PROFILE_STEP times. A part ends at its stamp and starts at the one before.
enum class StepPart : uint8_t { start, embed, engram_wait, engram, mhc, csa_prep, csa_idx, csa_attn, attn_sum_mhc, capture, moe, moe_and_sum, moe_sum_mhc, head, count };

// One card's stamps: a GPU cycle count (kernels::stamp) between two launches, recorded with them in the step graph.
struct StepStamps {
  static constexpr size_t kWords = 512;
  uint64_t *dev = nullptr, *host = nullptr;  // [kWords], null without the profile
  std::vector<StepPart> *parts = nullptr;    // the step being submitted, null between steps
  void add(sycl::queue &q, StepPart p) {
    if (!parts || parts->size() == kWords) return;
    kernels::stamp(q, dev + parts->size());
    parts->push_back(p);
  }
};

struct Model::Card {
  using bf16 = sycl::ext::oneapi::bfloat16;
  std::vector<void *> mem;               // every allocation below (released by the model)
  float *prefix_logits = nullptr;         // Stage 1, first microbatch while the second projects
  bf16 *x = nullptr;                     // [rows][hidden]: a block's input (mHC pre)
  bf16 *y = nullptr;                     // [rows][hidden]: a block's output (both cards the same)
  kernels::MhcMix *mix = nullptr;        // [rows]: one mix buffer for the whole lagged chain (mhc.hpp: prev may be mix)
  kernels::MhcScratch hsc;
  int32_t *seg = nullptr;                // the step's segment record (rows.hpp): [kSegPos] = position of row 0
  uint32_t *err_host = nullptr;          // pinned snapshot of pick, pair and MoE errors
  uint32_t *err = nullptr;               // the wires' error words: [0] pw, [16] mw
  kernels::PairWire pw;                  // the attention two-card sums
  StepStamps stamps;
  // CSA (device attention)
  void submit_attention(sycl::queue &q, const Config &cfg, const CsaSet &csa, int c, int l, int rows, int64_t bound,
                        bf16 *input, bf16 *output, int32_t *record, kernels::CsaSel *selections, int seg_rows, int parity,
                        float *partial = nullptr, const uint64_t *tree_mask = nullptr, const int32_t *tree_pos = nullptr,
                        bool defer_reduce = false, const kernels::CsaKv *decode_kv = nullptr);
  void submit_attention_prep_index(sycl::queue &q, const Config &cfg, const CsaSet &csa, int c, int l, int rows, int64_t bound,
                                   bf16 *input, int32_t *record, kernels::CsaSel *selections, int seg_rows,
                                   const uint64_t *tree_mask = nullptr, const int32_t *tree_pos = nullptr);
  void submit_attention_decode(sycl::queue &q, const Config &cfg, const CsaSet &csa, int c, int l, int rows, int64_t bound,
                               bf16 *output, int32_t *record, kernels::CsaSel *selections, int seg_rows, int parity,
                               float *partial = nullptr, const uint64_t *tree_mask = nullptr, const int32_t *tree_pos = nullptr,
                               bool defer_reduce = false, const kernels::CsaKv *decode_kv = nullptr);
  kernels::CsaScratch csc;
  std::vector<kernels::CsaWin> win;      // [layer]
  std::vector<kernels::CsaKv> kv;        // [layer]: set at the kv sources
  std::vector<kernels::CsaSel> sel;      // [layer]: set at the index sources
  std::vector<bf16 *> tree_x;            // [layer]: saved pre-attn x at kv_sources for native tree accept
  uint64_t *tree_mask = nullptr;         // [kCsaMaxRows]: native causal ancestor bitmask on device
  int32_t *tree_pos = nullptr;           // [kCsaMaxRows]: virtual RoPE positions on device
  int32_t *pages = nullptr;              // the compressed rows' page table: identity
  kernels::CsaIndexScratch isc;
  // the n-gram add
  kernels::EngramScratch esc;
  // MoE
  kernels::MoeScratch msc;               // msc.route: one record per MoE slot
  kernels::MoeWire mw;
  const uint8_t **tab = nullptr;         // [slot][experts]: hot = the card blob, cold = IqExpertStore::handle
  uint8_t *cold = nullptr;               // [slot][experts]: 0 hot, 2 cold (the CPU pool's)
  bf16 *bx = nullptr, *by = nullptr;     // moe_only: [slot][32][hidden] inputs and outputs, made on first use
};

// The prompt group's buffers (model_group.cpp). Device, per card: each chunk's residual streams, block input / output
// and mHC mix (the step buffers' layout, chunk c at rows [c x step_cap, ...)), the chunks' position records
// and CSA selections (an index source's selection is read by later layers of the same chunk), pass A's route state.
// Pinned host: per card the chunks' mailboxes and the group's x rows (the route launch writes both); the chunks' n-gram rows.
struct Model::Group {
  int rows = 0, chunks = 0;
  int fold = 1;
  kernels::PairWire wide[kMaxCards];
  size_t setup_wire(Model &model, size_t room);
  // The inboxes of the attention's row exchange: TP8's BF16 gather (kernels::socket_row_scatter) or a TP4 group's own rows
  // (kernels::socket_row_gather), `words` per card. For the load only: one thread, idle queues.
  kernels::OwnerMail row_mail[kMaxCards];
  int row_mail_slot = 0;  // the parity of the next exchange
  void setup_row_mail(Model &model, size_t words);
  struct PerCard {
    sycl::ext::oneapi::bfloat16 *res = nullptr, *x = nullptr, *y = nullptr;
    sycl::ext::oneapi::bfloat16 *eng = nullptr;  // [table layer][rows + kStepRows32][6144]
    std::unique_ptr<sycl::queue> eng_queue;
    // PP2 receives the next group here while this card reads res and mix.
    sycl::ext::oneapi::bfloat16 *next_res = nullptr;
    kernels::MhcMix *next_mix = nullptr;
    // The A, B, A layout, group A: the rows of its second part. group B fills next_res while this card reads back_res.
    sycl::ext::oneapi::bfloat16 *back_res = nullptr;
    kernels::MhcMix *back_mix = nullptr;
    kernels::MhcMix *mix = nullptr;
    int32_t *seg = nullptr;                          // [chunks][kSegRec]
    uint32_t *state = nullptr;                       // pass A's route state (moe_cpu_state_init)
    kernels::MoeCpuMail *mail = nullptr;             // pinned [chunks]
    sycl::ext::oneapi::bfloat16 *xh = nullptr;       // pinned [chunks x kMoeCpuRows][hidden]
    std::vector<std::vector<kernels::CsaSel>> sel;   // [chunks][layer]: set at the index sources
    std::vector<void *> mem;
  } card[kMaxCards];
  int32_t *ids = nullptr;       // pinned [rows]
  int32_t *seg_host = nullptr;  // pinned [chunks][kSegRec]
  uint16_t *eng = nullptr;      // pinned [table layer][rows][6144]
  kernels::MoeCpuGroup pool[kMaxCards];
  // The stream path (as glm53's; XEN_DS_PROMPT_STREAM=1, default off): per MoE layer, when the group's cold pairs are at
  // least `ratio` x its cold experts. Per card: the group's picks (moe_route_picks of each chunk's record), the fp32
  // partial, moe_rows_picks' scratch for pass_rows rows, the hot table of each MoE slot (a cold expert: null), the ring
  // (two halves of `slots` blobs: pinned host, which the pool fills, and VRAM, which the card copies it to), and one
  // table per ring piece of the layer (device, and its pinned host copy).
  bool stream = false;
  bool overlap = false;  // XEN_DS_PROMPT_STREAM_OVERLAP: the ring copies on the copy engine (Fabric::copy)
  bool rehot = false;    // the live exchange is on (with XEN_DS_PROMPT_STREAM_XCHG): the hot tables are rebuilt per call
  int slots = 0, pass_rows = 512, pieces_max = 0;
  double ratio = 12;
  size_t stride = 0;
  struct StreamCard {
    float *yf = nullptr;
    kernels::MhcScratch hsc;  // resident prompts reuse yf between reductions
    int32_t *ids = nullptr;
    float *topw = nullptr, *sg = nullptr;
    kernels::MoeRowsScratch rsc;
    const uint8_t **hot = nullptr;       // device [MoE slots][experts]
    const uint8_t **tab = nullptr;       // device [pieces_max][experts]
    const uint8_t **tab_host = nullptr;  // pinned [pieces_max][experts]
    uint8_t *vram[2] = {}, *pin[2] = {};
    std::vector<uint64_t> cold;  // the layer's cold experts (handles, first-seen order)
    kernels::MoeCpuFill fill;
    sycl::event dma[2];
    sycl::event cmp[2];  // overlap: the compute queue's barrier after the call that read vram[h]
  } st[kMaxCards];
};

// The marks of one profiled step (Model::set_part_profile): card 0's barriers, each after the launches of one part.
struct Model::PartRun {
  std::vector<std::pair<int, sycl::event>> marks;  // (part, barrier); marks[0] = the step's start (part -1)
  std::vector<kernels::MoeEvents> moe;             // card 0's moe_decode events
};

}  // namespace xenithium::arch::deepseek41
