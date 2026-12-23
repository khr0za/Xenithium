// Changed by khr0za.
#include "xenithium/arch/qwen38/head.hpp"

#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <string>

#include "xenithium/arch/qwen38/hc.hpp"
#include "xenithium/arch/qwen38/runtime_vram.hpp"
#include "xenithium/kernels/residual/hc_steer.hpp"
#include "xenithium/kernels/comm/wire.hpp"

namespace xenithium::arch::qwen38 {

namespace {
const std::string kP = "model.language_model.";
// The pick wire's inbox: both hops' regions (kernels::kPickWireWords4 words each way).
constexpr size_t kPickInboxBytes = 4096;
static_assert(static_cast<size_t>(kernels::kPickWireWords4) * 4 <= kPickInboxBytes, "the pick inbox holds both hops' regions");
}  // namespace

int Head::lora_ld_of(const Config &cfg) { return std::max(cfg.hc_lowrank, hc_down_ld(cfg)); }

int Head::vocab_per_card_of(const Config &cfg, int cards) { return static_cast<int>(cfg.vocab / cards); }

Head::Bytes Head::bytes_of(const Config &cfg, int cards, int buf_rows, int rescore) {
  const kernels::HcShape hc = qwen38::hc_shape(cfg);
  const size_t rows = static_cast<size_t>(buf_rows), W = static_cast<size_t>(hc.width());
  const int vpc = vocab_per_card_of(cfg, cards);
  Bytes b{.res = rows * W * 2,
          .lora = rows * static_cast<size_t>(lora_ld_of(cfg)) * 4,
          .xn = rows * W * 2,
          .s = rows * static_cast<size_t>(hc.lowrank) * 2,
          .gate = rows * W * 4,
          .out = rows * static_cast<size_t>(hc.hidden) * 2,
          .logits = rows * static_cast<size_t>(vpc) * 4,
          .tokens = static_cast<size_t>(kernels::kPickMaxRows) * sizeof(int32_t),
          .scratch = kernels::pick_scratch_bytes(vpc)};
  if (cards > 1) b.wire_inbox = kPickInboxBytes, b.wire_step = sizeof(int32_t), b.wire_error = sizeof(uint32_t);
  if (rescore > 0) {
    b.sel_scratch = kernels::head_select_scratch_bytes(vpc);
    b.tiles = rows * static_cast<size_t>(kernels::kHeadTilesMax) * static_cast<size_t>(kernels::head_select_parts(vpc)) * 4;
  }
  return b;
}

size_t Head::Bytes::card_bytes() const {
  auto f = [](size_t bytes) { return floored(bytes, kPageFloorBytes); };
  size_t sum = kStateBuffers * (f(res) + f(lora)) + f(xn) + f(s) + f(gate) + f(out) + f(logits) + f(tokens) + f(scratch);
  if (sel_scratch > 0) sum += f(sel_scratch) + f(tiles);
  if (wire_inbox > 0) sum += wire_inbox + f(wire_step) + f(wire_error);
  return sum;
}

Head::Head(Fabric &fab, const load::DenseStore &dense, const Config &cfg, int buf_rows, int rescore)
    : fab_(fab), buf_rows_(buf_rows), rescore_(rescore) {
  if (rescore < 0 || rescore > kernels::kHeadTilesMax) throw std::invalid_argument("qwen38 head: rescore 0.." + std::to_string(kernels::kHeadTilesMax) + " tiles");
  if (buf_rows < 1 || buf_rows > kRows) throw std::invalid_argument("qwen38 head: buffers of 1.." + std::to_string(kRows) + " rows, got " + std::to_string(buf_rows));
  hc_ = qwen38::hc_shape(cfg);
  const int C = static_cast<int>(fab.size());
  if (C != 1 && C != 2 && C != 4) throw std::runtime_error("qwen38 head: the pick wire runs on 1, 2 or 4 cards");  // 4 cards: two hops
  if (cfg.vocab % (16 * C)) throw std::runtime_error("qwen38 head: vocab does not split into 16-row tiles per card");
  vpc_ = vocab_per_card_of(cfg, C);
  const int W = hc_.width(), R = hc_.lowrank;
  lora_ld_ = lora_ld_of(cfg);
  const Bytes z = bytes_of(cfg, C, buf_rows, rescore);
  cards_.resize(static_cast<size_t>(C));
  ev_.resize(static_cast<size_t>(C));
  for (int c = 0; c < C; ++c) {
    auto get = [&](const std::string &n) -> const load::DeviceTensor & { return dense.at(c, n); };
    embed_.push_back(reinterpret_cast<const bf16 *>(get(kP + "embed_tokens.weight").ptr));
    kernels::HcWeights m;
    m.norm = reinterpret_cast<const bf16 *>(get(kP + "hyper_connection_mixer.hc_norm.weight").ptr);
    // the final mixer streams past L2 at 1-8 rows (read once a step); lm_head loads through L2: past it, it read slower
    m.down = kernels::streamed(get(kP + "hyper_connection_mixer.input_mix_weight_down.weight").dense());
    m.up = kernels::streamed(get(kP + "hyper_connection_mixer.input_mix_weight_up.weight").dense());
    mix_.push_back(m);
    lm_.push_back(get("lm_head.weight").dense());
    if (lm_.back().n != vpc_ || m.down.n != R || m.up.n != W) throw std::runtime_error("qwen38 head: unexpected weight shapes");
    if (rescore_) {
      lm4_.push_back(lm_mat(get(kHeadW4Key)));
      if (!lm4_.back().is_w4() || lm4_.back().n != vpc_ || lm4_.back().k != hc_.hidden) throw std::runtime_error("qwen38 head: unexpected int4 lm_head copy");
      if ((lm_.back().kind != kernels::DenseKind::i8 && lm_.back().kind != kernels::DenseKind::bf16) || kernels::dense_auto_ksplit(vpc_, hc_.hidden) != 1)
        throw std::runtime_error("qwen38 head: the rescore needs int8 or bf16 rows in one k item");
      if (16 * rescore_ > vpc_ / 16 / kernels::head_select_parts(vpc_)) throw std::runtime_error("qwen38 head: too many rescore tiles for the slice");
    }

    Card &k = cards_[static_cast<size_t>(c)];
    auto dev = [&](size_t bytes) { return fab.alloc(static_cast<size_t>(c), floored(bytes, kPageFloorBytes)); };
    for (int i = 0; i < Bytes::kStateBuffers; ++i) {
      k.st.res[i] = static_cast<bf16 *>(dev(z.res));
      k.st.lora[i] = static_cast<float *>(dev(z.lora));
    }
    k.xn = static_cast<bf16 *>(dev(z.xn));
    k.s = static_cast<bf16 *>(dev(z.s));
    k.gate = static_cast<float *>(dev(z.gate));
    k.out = static_cast<bf16 *>(dev(z.out));
    k.logits = static_cast<float *>(dev(z.logits));
    k.tokens = static_cast<int32_t *>(dev(z.tokens));
    k.scratch = dev(z.scratch);
    if (rescore_) {
      k.sel_scratch = dev(z.sel_scratch);
      k.tiles = static_cast<int32_t *>(dev(z.tiles));
    }
    if (C > 1) {
      k.wire.inbox = static_cast<uint32_t *>(fab.alloc_mailbox(static_cast<size_t>(c), z.wire_inbox));
      k.wire.step = static_cast<int32_t *>(dev(z.wire_step));
      k.wire.error = static_cast<uint32_t *>(dev(z.wire_error));
    }
  }
  ids_host_ = static_cast<int32_t *>(fab.alloc_host(4096));
  std::memset(ids_host_, 0, 4096);
  // Dead rows of the GEMM inputs must hold finite values: zero them once (rows < buf_rows reuse
  // whatever the last full step left, which is finite).
  for (int c = 0; c < C; ++c) {
    Card &k = cards_[static_cast<size_t>(c)];
    auto &q = fab.compute(static_cast<size_t>(c));
    for (int i = 0; i < Bytes::kStateBuffers; ++i) {
      q.memset(k.st.res[i], 0, z.res);
      q.memset(k.st.lora[i], 0, z.lora);
    }
    q.memset(k.xn, 0, z.xn);
    q.memset(k.s, 0, z.s);
    q.memset(k.out, 0, z.out);
    if (C > 1) {
      k.wire.peer_inbox = cards_[static_cast<size_t>(c ^ 1)].wire.inbox;
      if (C == 4) k.wire.peer2_inbox = cards_[static_cast<size_t>(c ^ 2)].wire.inbox;  // the second hop
      std::vector<uint32_t> empty(z.wire_inbox / sizeof(uint32_t), kernels::kMailEmpty);
      q.memcpy(k.wire.inbox, empty.data(), z.wire_inbox);
      q.memset(k.wire.step, 0, z.wire_step);
      q.memset(k.wire.error, 0, z.wire_error);
    }
    q.wait();
  }
}

Head::~Head() {
  for (size_t c = 0; c < cards_.size(); ++c) fab_.compute(c).wait();
  for (Card &k : cards_)
    for (void *p : {(void *)k.st.res[0], (void *)k.st.res[1], (void *)k.st.lora[0], (void *)k.st.lora[1], (void *)k.xn, (void *)k.s, (void *)k.gate, (void *)k.out, (void *)k.logits,
                    (void *)k.tokens, k.scratch, k.sel_scratch, (void *)k.tiles, (void *)k.wire.inbox, (void *)k.wire.step, (void *)k.wire.error})
      if (p) fab_.release(p);
  if (ids_host_) fab_.release(ids_host_);
}

void Head::set_ids(const int32_t *ids, int rows) {
  if (rows < 1 || rows > buf_rows_) throw std::invalid_argument("qwen38 head: rows");
  // A host write into the pinned buffer the embed reads.
  // The waits keep it safe when an earlier embed is still queued; after a step's wait they return at once.
  for (size_t c = 0; c < cards_.size(); ++c) fab_.compute(c).wait();
  std::memcpy(ids_host_, ids, static_cast<size_t>(rows) * 4);
}

void Head::embed(int rows) {
  for (size_t c = 0; c < cards_.size(); ++c)
    ev_[c].embed = kernels::embed_gather(fab_.compute(c), embed_[c], ids_host_, rows, hc_.hidden, hc_.streams, cards_[c].st.residual());
}

void Head::final_mix(int rows, const std::vector<bf16 *> &block, kernels::HcPath path) {
  const size_t C = cards_.size();
  for (size_t c = 0; c < C; ++c) {
    const bf16 *blk = c < block.size() ? block[c] : nullptr;
    const auto e = kernels::hc_mixer(fab_.compute(c), hc_, rows, cards_[c].st, blk, mix_[c], scratch(static_cast<int>(c)), cards_[c].out, path);
    ev_[c].norm = e.norm;
    ev_[c].down = e.down;
    ev_[c].mix = e.up;
  }
}

void Head::final_mix_own(int rows, const std::vector<bf16 *> &block) {
  const size_t C = cards_.size();
  if (static_cast<int>(C) != kernels::kWireCardsMax || rows < kernels::kOwnerMinRows || block.size() != C)
    throw std::invalid_argument("qwen38 head: rows by owner need four cards, 4+ rows and every card's block");
  for (size_t c = 0; c < C; ++c) {
    const auto e = kernels::hc_mixer_at(fab_.compute(c), hc_, kernels::owner_rows(static_cast<int>(c), rows), cards_[c].st, block[c], mix_[c],
                                        scratch(static_cast<int>(c)), cards_[c].out);
    ev_[c].norm = e.norm;
    ev_[c].down = e.down;
    ev_[c].mix = e.up;
  }
}

void Head::lm_pick(int rows, const kernels::SteerRowBias *bias) {
  const size_t C = cards_.size();
  for (size_t c = 0; c < C; ++c) {
    auto &q = fab_.compute(c);
    Card &k = cards_[c];
    if (!rescore_) {
      ev_[c].lm = kernels::dense_gemm(q, rows, k.out, lm_[c], k.logits);
      continue;
    }
    lm_gemm(q, rows, k.out, lm4_[c], k.logits);
    kernels::head_select_tiles(q, k.logits, vpc_, rows, vpc_, rescore_, k.sel_scratch, k.tiles);
    ev_[c].lm = kernels::dense_gemm_tiles(q, rows, k.out, lm_[c], k.logits, k.tiles, rescore_ * kernels::head_select_parts(vpc_));
  }
  if (bias) kernels::hc_steer_bias(fab_.compute(0), rows, bias, vpc_, cards_[0].logits, vpc_);
  for (size_t c = 0; c < C; ++c)
    ev_[c].pick = kernels::greedy_pick(fab_.compute(c), cards_[c].logits, vpc_, rows, vpc_, static_cast<int>(c) * vpc_, cards_[c].scratch,
                                       C > 1 ? &cards_[c].wire : nullptr, cards_[c].tokens, &ev_[c].chunks);
}

void Head::lm_pick(int rows, const std::vector<const bf16 *> &in, const std::vector<int32_t *> &tokens, const std::vector<float *> &logits,
                   const std::vector<kernels::DenseWeights> *w) {
  const size_t C = cards_.size();
  if (in.size() != C || tokens.size() != C || logits.size() != C) throw std::invalid_argument("qwen38 head: lm_pick needs one input, token and logits buffer per card");
  if (w && (w->size() != C || (*w)[0].n != lm_[0].n || (*w)[0].k != lm_[0].k)) throw std::invalid_argument("qwen38 head: lm_pick weights must match lm_head's slice");
  for (size_t c = 0; c < C; ++c) kernels::dense_gemm(fab_.compute(c), rows, in[c], w ? (*w)[c] : lm_[c], logits[c]);
  for (size_t c = 0; c < C; ++c)  // events not kept: events(c) stays the target step's (gpu_span_ms)
    kernels::greedy_pick(fab_.compute(c), logits[c], vpc_, rows, vpc_, static_cast<int>(c) * vpc_, cards_[c].scratch,
                         C > 1 ? &cards_[c].wire : nullptr, tokens[c]);
}

void Head::wait() {
  for (size_t c = 0; c < cards_.size(); ++c) fab_.compute(c).wait_and_throw();
}

std::vector<int32_t> Head::tokens(int card, int rows) {
  std::vector<int32_t> t(static_cast<size_t>(rows));
  fab_.compute(static_cast<size_t>(card)).memcpy(t.data(), cards_[static_cast<size_t>(card)].tokens, t.size() * 4).wait();
  return t;
}

uint32_t Head::wire_error(int c) {
  uint32_t e = 0;
  if (cards_[static_cast<size_t>(c)].wire.error)
    fab_.compute(static_cast<size_t>(c)).memcpy(&e, cards_[static_cast<size_t>(c)].wire.error, 4).wait();
  return e;
}

}  // namespace xenithium::arch::qwen38
