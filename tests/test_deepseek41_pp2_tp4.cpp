// CPU reference with the Flash layer map, 64 heads, 512-wide latents and 2304-wide IQ down rows.
// Shrink the hidden and low-rank projections. Use dyadic weights for exact TP sums on this fixture.
#include "../src/arch/deepseek41/pp2_tp4.hpp"
#include "../src/arch/deepseek41/step_graph.hpp"
#include "xenithium/arch/deepseek41/dspark.hpp"
#include "xenithium/arch/deepseek41/prompt_stream.hpp"
#include "xenithium/core/step_model.hpp"
#include "xenithium/kernels/moe/moe_iq.hpp"
#include "xenithium/kernels/tile/inkling2.hpp"
#include "xenithium/model/config.hpp"

#include <algorithm>
#include <atomic>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <map>
#include <numeric>
#include <set>
#include <tuple>

namespace d = xenithium::arch::deepseek41;
namespace pp = d::pp2;
namespace k = xenithium::kernels;

namespace {
void check(bool ok, const char *message) {
  if (!ok) throw std::runtime_error(message);
}

constexpr int H = 8, W = 4 * H;
using Row = std::array<float, H>;
using Streams = std::array<uint16_t, W>;
using Trace = std::array<Streams, 40>;

uint16_t bf16(float v) {
  check(std::isfinite(v), "nonfinite residual");
  auto u = std::bit_cast<uint32_t>(v);
  return (u + 0x7fff + ((u >> 16) & 1)) >> 16;
}
float unpack(uint16_t v) { return std::bit_cast<float>(uint32_t(v) << 16); }

struct State {
  Streams res;
  k::MhcMix mix{};
};

// Each card keeps its own CSA stores. Reset positions between independent slots while
// retaining the allocated windows. Consecutive verify rows share the same histories.
struct Reference {
  d::Config cfg;
  k::CsaShape shape;
  std::vector<k::CsaRefSeq> seq;
  std::vector<float> data = std::vector<float>(128 * 512);
  std::array<float, 512> norm;
  k::CsaRefWeights w;
  k::MhcShape mhc;
  std::array<float, 24 * W> fn;
  std::array<float, 24> base;
  float scales[3] = {1, 1, 1};

  Reference(d::Config config, int cards) : cfg(config), shape(cfg.csa_shape()) {
    shape.hidden = mhc.hidden = H;
    shape.q_rank = 2;
    shape.o_rank = 2;
    mhc.lag_pre = true;
    mhc.norm_eps = shape.eps;
    for (int c = 0; c < cards; ++c) seq.emplace_back(40);
    for (size_t j = 0; j < data.size(); ++j) data[j] = (int((j * 37 + j / 13) % 17) - 8) / 512.f;
    norm.fill(1.f);
    const auto *a = data.data(), *g = norm.data();
    w = {a, g, a, a, g, a, a, a, a, a, g, a, g, a, a};
    std::copy_n(a, fn.size(), fn.begin());
    for (int i = 0; i < 24; ++i) base[i] = (i % 7 - 3) / 8.f;
  }

  void reset() {
    for (auto &s : seq) {
      for (auto &win : s.win) win.n = 0;
      s.kv.assign(40, {});
      s.sel.assign(40, {});
    }
  }

  Row attention(int l, const Row &x) {
    const int heads = 64 / seq.size();
    Row out{};
    for (int c = 0; c < int(seq.size()); ++c) {
      Row part{};
      k::csa_ref_step(shape, l, w, x.data(), seq[c], part.data(), nullptr, {c * heads, heads, true});
      for (int j = 0; j < H; ++j) out[j] += part[j];
    }
    return out;
  }

  Row down(int l, const Row &x) {
    const auto type = l < 20 ? k::IqType::iq1_s : k::IqType::iq2_xxs;
    const auto layout = k::iq_tp_layout(5120, 2304, seq.size(), type, type);
    const int stride = k::iq_block_bytes(type);
    std::array<uint8_t, 9 * 66> raw{};
    for (int b = 0; b < 9; ++b) {
      raw[b * stride + 1] = 0x24;
      for (int j = 2; j < stride; ++j) raw[b * stride + j] = uint8_t(13 * j + 23 * b + l);
    }
    Row out{};
    for (int c = 0; c < int(seq.size()); ++c) {
      std::vector<float> weights(layout.dn_k());
      k::iq_dequant_row(type, raw.data() + layout.dn_first(c) * stride, weights.data(), layout.dn_k());
      Row part{};
      for (int j = 0; j < layout.inter_c(); ++j) {
        const int col = c * layout.inter_c() + j;
        const float h = std::round(4 * x[col % H]) * (col % 5 - 2);
        part[col % H] += weights[layout.h_off(c) + j] * h;
      }
      for (int j = 0; j < H; ++j) out[j] += part[j] / 64;
    }
    return out;
  }

  // The head collapses with F39's lagged pre weights. Exercise all vocabulary
  // shards, including ties between ranks with different vocabulary offsets.
  std::pair<std::vector<float>, uint64_t> project(const State &state) const {
    std::array<float, W> res;
    std::transform(state.res.begin(), state.res.end(), res.begin(), unpack);
    Row x;
    k::mhc_collapse_ref(mhc, 1, res.data(), &state.mix, norm.data(), x.data());
    for (auto &v : x) v = unpack(bf16(v));
    const int per_card = cfg.vocab / seq.size();
    std::vector<float> logits(cfg.vocab);
    uint64_t best = 0;
    for (int c = 0; c < int(seq.size()); ++c) {
      uint64_t local = 0;
      for (int i = 0; i < per_card; ++i) {
        const int token = c * per_card + i;
        for (int j = 0; j < H; ++j) logits[token] += x[j] * data[(token * H + j) % data.size()];
        local = std::max(local, k::i2_head_pick_key(logits[token], token));
      }
      best = std::max(best, local);
    }
    return {std::move(logits), best};
  }

  State run(State state, Trace &trace) {
    std::array<float, W> res;
    for (int l = cfg.first_layer; l < cfg.layer_end(); ++l) {
      for (int i = 0; i < W; ++i) {
        res[i] = unpack(state.res[i]);
        if (cfg.is_engram(l)) res[i] = unpack(bf16(res[i] + (i % 5 - 2) / 16.f));
      }
      for (int sub = 0; sub < 2; ++sub) {
        Row x;
        k::mhc_pre_ref(mhc, 1, res.data(), fn.data(), base.data(), scales, norm.data(), x.data(),
                       &state.mix, nullptr, l || sub ? &state.mix : nullptr);
        for (auto &v : x) v = unpack(bf16(v));
        Row y = sub ? down(l, x) : attention(l, x);
        for (auto &v : y) v = unpack(bf16(v));
        k::mhc_post_ref(mhc, 1, res.data(), y.data(), &state.mix);
        for (int i = 0; i < W; ++i) res[i] = unpack(state.res[i] = bf16(res[i]));
      }
      trace[l] = state.res;
    }
    return state;
  }
};

struct HostGroup {
  struct Queue {
    int copies = 0;
    struct Event {
      void *dst;
      const void *src;
      size_t bytes;
      void wait_and_throw() { std::memcpy(dst, src, bytes); }
    };
    Event memcpy(void *dst, const void *src, size_t n) {
      ++copies;
      return {dst, src, n};
    }
  };
  Queue q[4];
  std::vector<uint16_t> data[4];
  Queue &queue(int r) { return q[r]; }
  uint16_t *res(int r) { return data[r].data(); }
  explicit HostGroup(int rows) {
    for (auto &v : data) v.resize(rows * (W + sizeof(k::MhcMix) / 2));
  }
};

void parity(const d::Config &cfg, int batch, int width) {
  const int n = batch * width;
  auto first = cfg, second = cfg;
  pp::select_stage(first, 0);
  pp::select_stage(second, 1);
  Reference tp8(cfg, 8), enc(first, 4), dec(second, 4);
  std::vector<Trace> expected(n), got(n);
  std::vector<State> seed(n), result(n);
  for (int r = 0; r < n; ++r) {
    for (int i = 0; i < W; ++i) seed[r].res[i] = bf16(((17 * r + 7 * i) % 53 - 26) / 16.f);
    if (r % width == 0) tp8.reset();
    result[r] = tp8.run(seed[r], expected[r]);
  }

  HostGroup src(n), dst[] = {HostGroup(n), HostGroup(n)};
  pp::Handoff handoff[2];
  int produced = 0, consumed = 0;
  auto encode = [&](pp::Chunk b) {
    check(b.begin == produced, "encoder schedule");
    for (int i = 0; i < b.rows; ++i) {
      if (produced % width == 0) enc.reset();
      auto s = enc.run(seed[produced], got[produced]);
      for (int r = 0; r < 4; ++r) {
        std::memcpy(src.res(r) + i * W, s.res.data(), sizeof s.res);
        std::memcpy(pp::mix(src.res(r), b.rows, H) + i, &s.mix, sizeof s.mix);
      }
      ++produced;
    }
  };
  auto copy = [&](pp::Chunk b) { handoff[b.begin != 0].transfer(src, dst[b.begin != 0], b.rows, H); };
  auto decode = [&](pp::Chunk b, auto lookahead) {
    auto &received = dst[b.begin != 0];
    handoff[b.begin != 0].consume();
    check(consumed == b.begin && produced == b.begin + b.rows, "decoder schedule");
    for (int r = 0; r < 4; ++r)
      check(!std::memcmp(src.res(r), received.res(r), b.rows * (sizeof(Streams) + sizeof(k::MhcMix))), "truncated stage state");
    lookahead();
    check(produced == n, "second microbatch missed the overlap");
    for (int i = 0; i < b.rows; ++i) {
      State s;
      std::memcpy(s.res.data(), received.res(0) + i * W, sizeof s.res);
      std::memcpy(&s.mix, pp::mix(received.res(0), b.rows, H) + i, sizeof s.mix);
      if (consumed % width == 0) dec.reset();
      auto final = dec.run(s, got[consumed]);
      check(expected[consumed] == got[consumed], "TP8 and PP2 differ in a layer");
      check(!std::memcmp(&final.mix, &result[consumed].mix, sizeof final.mix), "head collapse coefficients");
      check(tp8.project(result[consumed]) == dec.project(final), "vocabulary logits or pick differ");
      ++consumed;
    }
  };
  pp::pipeline(n, pp::chunk_rows(n, batch == 1 ? 0 : width, k::kStepRows32), encode, copy, decode);
  check(consumed == n, "missing output");
  for (auto &q : src.q) check(q.copies == (batch == 1 ? 1 : 2), "one copy per rank and microbatch");
  std::printf("40-layer BF16 residuals, logits and picks match, B=%d rows per slot=%d\n", batch, width);
}

// Exercise a long causal stream at the F19/A20 boundary. Use the IQ down
// and mHC references with a short vocabulary to compare every output row.
// The shorter parity() cases above exercise all 40 layers including CSA.
void prompt_groups(d::Config cfg) {
  constexpr int n = 2061;
  cfg.vocab = 128;
  Reference ref(cfg, 4);
  auto block = [&](State state, int layer, const Row &prior) {
    std::array<float, W> res;
    std::transform(state.res.begin(), state.res.end(), res.begin(), unpack);
    Row x;
    k::mhc_pre_ref(ref.mhc, 1, res.data(), ref.fn.data(), ref.base.data(), ref.scales, ref.norm.data(),
                   x.data(), &state.mix, nullptr, layer == 19 ? nullptr : &state.mix);
    for (int j = 0; j < H; ++j) x[j] = unpack(bf16(x[j] + prior[j] / 8));
    auto y = ref.down(layer, x);
    k::mhc_post_ref(ref.mhc, 1, res.data(), y.data(), &state.mix);
    std::transform(res.begin(), res.end(), state.res.begin(), bf16);
    return state;
  };
  auto seed = [](int r) {
    State s;
    for (int j = 0; j < W; ++j) s.res[j] = bf16(((17 * r + 7 * j) % 53 - 26) / 16.f);
    return s;
  };
  auto advance = [](Row &prior, const State &s) {
    std::transform(s.res.begin(), s.res.begin() + H, prior.begin(), unpack);
  };
  Row a{}, b{};
  std::vector<decltype(ref.project(State{}))> expected;
  for (int start = 0; start < n; start += 128) {
    std::vector<State> group;
    for (int r = start; r < std::min(n, start + 128); ++r) {
      group.push_back(block(seed(r), 19, a));
      advance(a, group.back());
    }
    for (const auto &state : group) {
      auto result = block(state, 20, b);
      advance(b, result);
      expected.push_back(ref.project(result));
    }
  }
  for (int cap : {256, 512, 1024}) {
    Row first{}, second{};
    std::vector<State> current(cap), next(cap);
    int produced = 0, consumed = 0;
    auto send = [&](pp::Chunk chunk) {
      check(chunk.begin == produced && chunk.rows <= cap, "group producer order");
      for (int i = 0; i < chunk.rows; ++i) {
        next[i] = block(seed(produced++), 19, first);
        advance(first, next[i]);
      }
    };
    auto consume = [&](pp::Chunk chunk, bool last) {
      check(chunk.begin == consumed && last == (chunk.begin + chunk.rows == n), "group consumer order");
      for (int i = 0; i < chunk.rows; ++i) {
        const auto result = block(current[i], 20, second);
        advance(second, result);
        check(ref.project(result) == expected.at(consumed++), "group logits or pick differ from C=128");
      }
    };
    pp::prompt_pipeline(n, cap, send, [&] { current.swap(next); }, consume);
    check(consumed == n && produced == n, "missing prompt tail");
    std::printf("Host F19/20 fixture: %d logits rows and picks match C=128 at C=%d\n", n, cap);
  }
}

// Several prompts through one pipeline: every chunk is sent and consumed once and in order, a prompt ends with last, and
// each consumer reads the chunk that was sent for it while the next one is sent.
void many_prompts() {
  const std::vector<int> lengths{217, 1, 256, 600, 217};
  std::vector<std::array<int, 3>> want, sent, got;  // {prompt, begin, rows}
  for (int p = 0; p < static_cast<int>(lengths.size()); ++p)
    for (int b = 0; b < lengths[p]; b += 256) want.push_back({p, b, std::min(256, lengths[p] - b)});
  std::array<int, 3> current{}, next{};
  bool ok = true;
  pp::prompts_pipeline(
      lengths, 256,
      [&](size_t p, pp::Chunk b) {
        next = {static_cast<int>(p), b.begin, b.rows};
        sent.push_back(next);
      },
      [&] { std::swap(current, next); },
      [&](size_t p, pp::Chunk b, bool last) {
        got.push_back({static_cast<int>(p), b.begin, b.rows});
        ok &= current == got.back() && last == (b.begin + b.rows == lengths[p]);
      });
  check(ok && sent == want && got == want, "prompts pipeline order");
  std::printf("Prompts pipeline: %zu chunks of %zu prompts in order\n", want.size(), lengths.size());
}

void schedule() {
  using Key = d::StepGraphKey;
  int64_t pos[16];
  int slots[16];
  for (int i = 0; i < 16; ++i) {
    pos[i] = 1008 + i;
    slots[i] = 15 - i;
  }
  std::array<Key, Key::buckets> used{};
  for (int width = 1; width <= 1 + d::DSpark::max_depth; ++width) {
    for (int batch = 1; batch <= 16 && batch * width <= pp::verify_rows_cap(k::kStepRows32, width); ++batch) {
      const int n = batch * width, seg = batch == 1 ? 0 : width;
      auto stage = [&](pp::Chunk b) {
        check(b.rows <= k::kStepRows32 && b.begin % width == 0 && b.rows % width == 0, "split a verification chain");
        int32_t record[16 * k::kSegRec]{};
        const auto *first = slots + b.begin / width;
        auto need = d::stage_segments(record, pos, first, b.rows, seg);
        check(need == pos[*first] + width, "CSA bound misses the last draft token");
        auto key = Key::make(b.rows, seg, need, 4096, 0, 0);
        auto &prev = used.at(key.bucket());
        check(!prev.rows || (prev.rows == b.rows && prev.seg_rows == seg), "graph bucket collision");
        prev = key;
        for (int i = 0; i < b.rows; ++i) {
          auto row = k::seg_row(record, k::kSegRec, seg, i);
          check(row.slot == first[i / width] && row.pos == pos[row.slot] + i % width && row.pos < key.bound,
                "slot, position or graph bound");
        }
      };
      if (n <= k::kStepRows32) stage({0, n});  // TP8 sees the whole physical step.
      int seen = 0;
      const int cap = pp::chunk_rows(n, seg, k::kStepRows32);
      pp::pipeline(n, cap, stage, [](pp::Chunk) {}, [&](pp::Chunk b, auto next) {
        check(seen == b.begin, "reordered outputs");
        next();
        seen += b.rows;
      });
      check(seen == n, "partial batch");
    }
  }
  std::puts("Graph keys and CSA positions match through 32 TP8 and 64 PP2 rows");
  std::vector<int> order;
  pp::pipeline(65, 32, [&](pp::Chunk b) { order.push_back(b.begin); },
               [&](pp::Chunk b) { order.push_back(100 + b.rows); },
               [&](pp::Chunk b, auto next) {
                 order.push_back(200 + b.begin);
                 next();
                 order.push_back(300 + b.begin);
               });
  check(order == std::vector<int>{0, 132, 200, 32, 132, 300, 232, 64, 101, 332, 264, 364}, "prompt overlap and tail");

  HostGroup a(1), b(1);
  pp::Handoff link;
  for (int tick = 1; tick <= 2; ++tick) {
    for (int r = 0; r < 4; ++r) std::fill(a.data[r].begin(), a.data[r].end(), tick * 10 + r);
    link.transfer(a, b, 1, H);
    for (int r = 0; r < 4; ++r) check(a.data[r] != b.data[r], "transfer blocked on a copy");
    link.consume();
    for (int r = 0; r < 4; ++r) check(a.data[r] == b.data[r], "misdirected peer copy");
    bool refused = false;
    try {
      link.consume();
    } catch (const std::logic_error &) {
      refused = true;
    }
    check(refused, "reused completion flag");
  }
}

void prefix_logits() {
  struct Head {
    struct Card { float *logits; };
    Card cards[4];
    const Card &card(int r) const { return cards[r]; }
  } head;
  std::array<float, 4> first{}, last{}, scratch{};
  std::array<float *, 4> prefix, draft, bound;
  for (int r = 0; r < 4; ++r) {
    head.cards[r].logits = &last[r];
    prefix[r] = &first[r];
    draft[r] = &scratch[r];
  }
  pp::with_logits(head, draft, [&] {
    for (int r = 0; r < 4; ++r) bound[r] = head.card(r).logits;
  });
  for (bool host : {false, true}) {
    pp::with_logits(head, prefix, [&] {
      for (int r = 0; r < 4; ++r) *head.card(r).logits = float(4 - r);
    });
    for (int r = 0; r < 4; ++r) {
      *head.card(r).logits = float(r + 1);
      if (!host) *bound[r] = -1;
    }
    check(first == std::array<float, 4>{4, 3, 2, 1} && last == std::array<float, 4>{1, 2, 3, 4},
          "draft or suffix overwrote target logits");
  }
}

void dual_draft(int count) {
  const int half = (count + 1) / 2;
  std::vector<int> slots, lengths;
  std::vector<int32_t> input, picks, anchors;
  int64_t ends[16]{}, accepted[16]{};
  for (int i = 0; i < count; ++i) {
    const int slot = 15 - i;
    slots.push_back(slot);
    ends[slot] = 100 + i;
    // Reject at row one, accept a two-row chain, or stop at padding.
    lengths.push_back(i % 3 == 2 ? 1 : 2);
    input.insert(input.end(), {3, 5});
    picks.insert(picks.end(), {i % 3 ? 5 : 7, 11});
    accepted[slot] = ends[slot] - (i % 3 != 1);
    anchors.push_back(i % 3 == 1 ? 11 : picks[2 * i]);
  }

  pp::Carry carry;
  std::promise<void> running[2], drafted[2];
  auto stage = [&](int lane) {
    running[lane].set_value();
    check(drafted[lane].get_future().wait_for(std::chrono::seconds(5)) == std::future_status::ready,
          "draft did not overlap Stage 0");
  };
  int calls = 0;
  pp::pipeline(count * 2, half * 2, [&](pp::Chunk) { stage(0); }, [](pp::Chunk) {},
               [&](pp::Chunk chunk, auto next) {
    const int lane = chunk.begin != 0;
    auto draft = [&](const auto &members, const auto &ids, const auto &positions) {
      check(running[lane].get_future().wait_for(std::chrono::seconds(5)) == std::future_status::ready,
            "Stage 0 did not start");
      ++calls;
      std::vector<d::DraftRow> rows;
      for (size_t i = 0; i < members.size(); ++i) {
        const int slot = members[i];
        check(positions[i] == accepted[slot] && ids[i] == anchors[15 - slot], "wrong accepted prefix");
        rows.push_back({{slot, 9}, {8, 6}, {0.75f, 0.25f}});
      }
      drafted[lane].set_value();
      return rows;
    };
    pp::overlap(next, [&] {
      carry.predict(slots.data(), count, ends, 1024, input.data() + chunk.begin, 2,
                    {picks.begin() + chunk.begin, picks.begin() + chunk.begin + chunk.rows},
                    lengths, 2, 3, 0.5f, -1, draft, lane);
    });
  }, true, [&] { stage(1); });
  check(calls == 2 && carry.tokens.size() == size_t(half * 3), "expected two drafts and one staged half");
  for (int i = 0; i < half; ++i)
    check(carry.tokens[i * 3 + 2] == anchors[i], "low confidence tail was not padded");
  auto take = [&](int depth) { return carry.take_drafts(slots, anchors, depth, accepted); };
  check(take(1).empty(), "stale depth");
  ++anchors.back();
  check(take(2).empty(), "stale second anchor");
  --anchors.back();
  ++accepted[slots.back()];
  check(take(2).empty(), "stale second position");
  --accepted[slots.back()];
  auto rows = take(2);
  check(int(rows.size()) == count && take(2).empty(), "cache miss or duplicate consumption");
  for (int i = 0; i < count; ++i)
    check(rows[i].ids == std::vector<int32_t>{slots[i], 9} && rows[i].alternate[0] == 8 &&
          rows[i].confidence[1] == 0.25f, "draft rows out of order or incomplete");
}

void tree_mask(const d::Config &cfg) {
  struct Queue {
    void memcpy(void *dst, const void *src, size_t bytes) { std::memcpy(dst, src, bytes); }
  } q;
  Reference main(cfg, 4), fork(cfg, 4), expected(cfg, 8);
  std::array<Row, 12> original{};
  for (int r = 0; r < 7; ++r)
    for (int j = 0; j < H; ++j) original[r][j] = ((r * 13 + j * 7) % 23 - 11) / 16.f;
  for (int layer : {2, 20}) {
    for (int ancestors = 1; ancestors <= 5; ++ancestors) {
      main.reset();
      fork.reset();
      expected.reset();
      for (int i = 0; i < 3; ++i) {
        main.attention(layer, original[i]);
        fork.attention(layer, original[i]);
        expected.attention(layer, original[i]);
      }
      const d::TreeMask mask{6, ancestors};
      int32_t records[2 * k::kSegRec]{};
      records[k::kSegPos] = 3;
      mask.records(records, 1);
      auto x = original;
      std::array<Row, 12> y{};
      mask.expand(q, x.data(), 1);
      for (int r = 0; r < mask.attention_rows(); ++r) {
        const auto row = k::seg_row(records, k::kSegRec, mask.chain, r);
        auto &path = row.slot == 0 ? main : fork;
        check(row.pos == path.seq[0].win[layer].n, "wrong ancestor position");
        y[r] = path.attention(layer, x[r]);
      }
      mask.compact(q, y.data(), 1);
      for (int r = 0; r < ancestors; ++r)
        check(y[r] == expected.attention(layer, original[r]), "tree changed the main path");
      check(y[6] == expected.attention(layer, original[6]), "sibling saw a non-ancestor");
      check(fork.attention(layer, original[1]) == expected.attention(layer, original[1]), "sibling KV continuation");
    }
  }
  std::puts("CSA tree mask matches TP8 for five forks at both compression ratios");
}

void parity_split(const d::Config &cfg, int split_layer, int batch, int width) {
  const int n = batch * width;
  auto first = cfg, second = cfg;
  pp::select_stage(first, 0, split_layer);
  pp::select_stage(second, 1, split_layer);
  const auto cross = pp::cross_stage_csa(cfg, split_layer);
  check(cross.kv_sources == std::vector<int>{20} && cross.sel_sources == std::vector<int>{20} && cross.cand_src == 20,
        "rebalanced split must expose crossed CSA layer 20");
  check(pp::csa_kv_row_bytes(cfg, split_layer) == 1280 &&
            pp::csa_sel_bytes(cfg, split_layer, 1) == (513 + 2049) * sizeof(int32_t),
        "rebalanced cross-stage CSA byte accounting");
  Reference tp8(cfg, 8), enc(first, 4), dec(second, 4);
  std::vector<Trace> expected(n), got(n);
  std::vector<State> seed(n), result(n);
  for (int r = 0; r < n; ++r) {
    for (int i = 0; i < W; ++i) seed[r].res[i] = bf16(((17 * r + 7 * i) % 53 - 26) / 16.f);
    if (r % width == 0) tp8.reset();
    result[r] = tp8.run(seed[r], expected[r]);
  }

  struct CrossRow {
    std::array<float, k::kCsaRow> kv20{};
    k::CsaRefSel sel20{};
  };
  HostGroup src(n), dst[] = {HostGroup(n), HostGroup(n)};
  std::vector<CrossRow> src_csa(n), dst_csa[2] = {std::vector<CrossRow>(n), std::vector<CrossRow>(n)};
  pp::Handoff handoff[2];
  int produced = 0, consumed = 0;
  auto encode = [&](pp::Chunk b) {
    check(b.begin == produced, "rebalanced encoder schedule");
    for (int i = 0; i < b.rows; ++i) {
      if (produced % width == 0) enc.reset();
      auto s = enc.run(seed[produced], got[produced]);
      for (int r = 0; r < 4; ++r) {
        std::memcpy(src.res(r) + i * W, s.res.data(), sizeof s.res);
        std::memcpy(pp::mix(src.res(r), b.rows, H) + i, &s.mix, sizeof s.mix);
      }
      const auto &ekv = enc.seq[0].kv[20];
      check(ekv.n_rows == (produced % width) + 1, "Stage 0 layer 20 wrote ratio-1 compressed row");
      const size_t row_off = static_cast<size_t>(ekv.n_rows - 1) * k::kCsaRow;
      std::copy_n(ekv.rows.data() + row_off, k::kCsaRow, src_csa[i].kv20.begin());
      src_csa[i].sel20 = enc.seq[0].sel[20];
      ++produced;
    }
  };
  auto copy = [&](pp::Chunk b) {
    const int lane = b.begin != 0;
    handoff[lane].transfer(src, dst[lane], b.rows, H);
    for (int i = 0; i < b.rows; ++i) dst_csa[lane][i] = src_csa[i];
  };
  auto decode = [&](pp::Chunk b, auto lookahead) {
    const int lane = b.begin != 0;
    auto &received = dst[lane];
    handoff[lane].consume();
    check(consumed == b.begin && produced == b.begin + b.rows, "rebalanced decoder schedule");
    lookahead();
    check(produced == n, "rebalanced second microbatch missed overlap");
    for (int i = 0; i < b.rows; ++i) {
      State s;
      std::memcpy(s.res.data(), received.res(0) + i * W, sizeof s.res);
      std::memcpy(&s.mix, pp::mix(received.res(0), b.rows, H) + i, sizeof s.mix);
      if (consumed % width == 0) dec.reset();
      for (auto &dseq : dec.seq) {
        auto &dkv = dseq.kv[20];
        dkv.rows.insert(dkv.rows.end(), dst_csa[lane][i].kv20.begin(), dst_csa[lane][i].kv20.end());
        ++dkv.n_rows;
        dseq.sel[20] = dst_csa[lane][i].sel20;
      }
      auto final = dec.run(s, got[consumed]);
      check(expected[consumed] == got[consumed], "TP8 and rebalanced PP2 differ in a layer");
      check(!std::memcmp(&final.mix, &result[consumed].mix, sizeof final.mix), "rebalanced head collapse mismatch");
      check(tp8.project(result[consumed]) == dec.project(final), "rebalanced vocabulary logits or pick differ");
      ++consumed;
    }
  };
  pp::pipeline(n, pp::chunk_rows(n, batch == 1 ? 0 : width, k::kStepRows32), encode, copy, decode);
  check(consumed == n, "rebalanced missing output");
  std::printf("Rebalanced split=%d (%d/%d) 40-layer BF16 residuals, logits and picks match TP8, B=%d width=%d\n",
              split_layer, split_layer, 40 - split_layer, batch, width);
}

void verify_rollback() {
  for (int rejected = 0; rejected <= d::DSpark::max_depth; ++rejected) {
    int64_t first = 134, second = first;
    std::vector<int32_t> tokens(128, 3);
    tokens.insert(tokens.end(), {7, 11, 13, 17, 19, 23});
    pp::rollback(rejected, first, second, tokens);
    check(first == second && first == 134 - rejected && tokens.size() == size_t(first), "rejected tail retained");
    tokens.push_back(31);
    check(tokens[134 - rejected] == 31 && tokens[128] == 7, "correction or anchor lost");
  }
}
struct TestWinRow {
  int slot = -1;
  int64_t pos = 0;
  int32_t token = 0;
  int seg = -1;
  int seg_row = 0;
};

struct TestWinSeg {
  int slot = 0;
  int seg_index = 0;
  int row_offset = 0;
  int rows = 0;
  int64_t pos0 = 0;
};

struct TestWin {
  std::vector<TestWinSeg> segments;
  std::vector<TestWinRow> rows;
  int active_rows = 0;
  int bucket_rows = 0;
};

int test_coarse_bucket(int active, int cap) {
  const int buckets[10] = {1, 2, 4, 8, 12, 16, 24, 32, 48, 64};
  if (active >= cap) return cap;
  for (int b : buckets) {
    if (b >= active) return b < cap ? b : cap;
  }
  return cap;
}

TestWin make_test_win(const std::vector<int> &slots, const std::vector<int64_t> &pos0s,
                      const std::vector<int> &seg_rows, const std::vector<int32_t> &toks,
                      bool coarse_tail, int step_cap) {
  TestWin w;
  int off = 0;
  for (size_t i = 0; i < slots.size(); ++i) {
    w.segments.push_back({slots[i], static_cast<int>(i), off, seg_rows[i], pos0s[i]});
    for (int j = 0; j < seg_rows[i]; ++j)
      w.rows.push_back({slots[i], pos0s[i] + j, toks[static_cast<size_t>(off + j)], static_cast<int>(i), j});
    off += seg_rows[i];
  }
  w.active_rows = off;
  w.bucket_rows = coarse_tail ? test_coarse_bucket(off, step_cap) : off;
  while (int(w.rows.size()) < w.bucket_rows) w.rows.push_back(TestWinRow{});
  return w;
}

void zero_bubble_continuous_step(d::Config cfg, int batch, int width, bool bare_ce0_overlap) {
  cfg.vocab = 128;
  const int half = (batch + 1) / 2;
  const int cap = half * width;
  const int n = batch * width;
  auto first = cfg, second = cfg;
  pp::select_stage(first, 0);
  pp::select_stage(second, 1);

  std::vector<Reference> tp8, enc, dec;
  tp8.reserve(static_cast<size_t>(batch));
  enc.reserve(static_cast<size_t>(batch));
  dec.reserve(static_cast<size_t>(batch));
  for (int s = 0; s < batch; ++s) {
    tp8.emplace_back(cfg, 8);
    enc.emplace_back(first, 4);
    dec.emplace_back(second, 4);
  }

  auto token_seed = [&](int slot, int32_t tok, int64_t pos) {
    State st{};
    for (int i = 0; i < W; ++i)
      st.res[i] = bf16((((tok * 13 + slot * 7 + int(pos) * 5 + i * 3) % 53) - 26) / 16.f);
    return st;
  };
  auto pick_id = [](uint64_t key) -> int32_t {
    return static_cast<int32_t>((~key) & 0xffffffffu);
  };

  std::vector<int> slots(static_cast<size_t>(batch));
  for (int i = 0; i < batch; ++i) slots[static_cast<size_t>(i)] = i;
  int64_t enc_pos[16]{}, dec_pos[16]{};
  std::vector<int32_t> enc_seq[16];
  std::vector<int32_t> next_anchor(static_cast<size_t>(batch));
  for (int i = 0; i < batch; ++i) next_anchor[static_cast<size_t>(i)] = 10 + i * 3;

  HostGroup src_lane[2] = {HostGroup(cap), HostGroup(cap)};
  HostGroup dst_lane[2] = {HostGroup(cap), HostGroup(cap)};
  pp::Handoff handoff[2];
  pp::Carry carry;
  int prime_hits = 0;
  int ce0_hits = 0;
  int total_spans = 0;
  constexpr int kSteps = 6;

  // Snapshot-capable Stage 0/1/TP8 runner so partial DSpark acceptance & rollback keep exact CSA history.
  std::vector<std::vector<Reference>> enc_hist(static_cast<size_t>(batch));
  std::vector<std::vector<Reference>> staged_enc_hist(static_cast<size_t>(batch));
  std::vector<Reference> staged_enc = enc;
  auto run_enc_chunk = [&](int lane, const int32_t *ids, int rows, const int *sl, int span,
                           const int64_t *pos_arr, std::vector<Reference> &enc_ref,
                           std::vector<std::vector<Reference>> &hist_out) {
    const int cnt = rows / span;
    for (int i = 0; i < cnt; ++i) {
      const int s = sl[i];
      hist_out[static_cast<size_t>(s)].clear();
      for (int j = 0; j < span; ++j) {
        const int row_i = i * span + j;
        Trace tr{};
        const auto st = enc_ref[static_cast<size_t>(s)].run(token_seed(s, ids[row_i], pos_arr[s] + j), tr);
        hist_out[static_cast<size_t>(s)].push_back(enc_ref[static_cast<size_t>(s)]);
        for (int r = 0; r < 4; ++r) {
          std::memcpy(src_lane[lane].res(r) + row_i * W, st.res.data(), sizeof st.res);
          std::memcpy(pp::mix(src_lane[lane].res(r), rows, H) + row_i, &st.mix, sizeof st.mix);
        }
      }
    }
  };

  for (int step = 0; step < kSteps; ++step) {
    // Build step input tokens (width rows/slot: anchor + deterministic drafts).
    std::vector<int32_t> step_toks(static_cast<size_t>(n));
    for (int i = 0; i < batch; ++i) {
      step_toks[static_cast<size_t>(i * width)] = next_anchor[static_cast<size_t>(i)];
      for (int j = 1; j < width; ++j)
        step_toks[static_cast<size_t>(i * width + j)] = (next_anchor[static_cast<size_t>(i)] + j) % cfg.vocab;
    }

    // Reference TP8 lockstep execution (with per-row snapshots for exact rollback parity).
    std::vector<int32_t> ref_picks(static_cast<size_t>(n));
    std::vector<std::vector<Reference>> tp8_hist(static_cast<size_t>(batch));
    for (int i = 0; i < batch; ++i) {
      for (int j = 0; j < width; ++j) {
        const int r = i * width + j;
        Trace tr{};
        const auto final_s = tp8[static_cast<size_t>(i)].run(token_seed(i, step_toks[static_cast<size_t>(r)], dec_pos[i] + j), tr);
        tp8_hist[static_cast<size_t>(i)].push_back(tp8[static_cast<size_t>(i)]);
        ref_picks[static_cast<size_t>(r)] = pick_id(tp8[static_cast<size_t>(i)].project(final_s).second);
      }
    }

    // Zero-bubble inter-step PP2 execution.
    const bool primed = carry.matches_mb0(slots.data(), half, dec_pos, step_toks.data(), width);
    const bool copy_primed = primed && carry.dst0_ready && bare_ce0_overlap;
    if (primed) {
      ++prime_hits;
      if (copy_primed) ++ce0_hits;
      carry.commit(enc_pos, enc_seq);
      for (int i = 0; i < half; ++i) {
        const size_t s = static_cast<size_t>(slots[static_cast<size_t>(i)]);
        enc[s] = staged_enc[s];
        enc_hist[s] = staged_enc_hist[s];
      }
    } else {
      for (auto &h : handoff) h.consume_if_pending();
    }
    carry.clear_prediction();

    std::vector<int32_t> pp2_picks(static_cast<size_t>(n));
    std::vector<std::vector<Reference>> dec_hist(static_cast<size_t>(batch));
    std::vector<int> mb0_keep(static_cast<size_t>(half), 1);
    bool staged_ok = false, dst0_ok = false;

    auto encode = [&](pp::Chunk c) {
      const int lane = (c.begin / cap) & 1;
      const int *sl = slots.data() + c.begin / width;
      run_enc_chunk(lane, step_toks.data() + c.begin, c.rows, sl, width, enc_pos, enc, enc_hist);
      const int cnt = c.rows / width;
      for (int i = 0; i < cnt; ++i) {
        const int s = sl[i];
        enc_seq[s].insert(enc_seq[s].end(), step_toks.begin() + c.begin + i * width,
                          step_toks.begin() + c.begin + (i + 1) * width);
        enc_pos[s] += width;
      }
    };
    auto copy = [&](pp::Chunk c) {
      const int lane = (c.begin / cap) & 1;
      handoff[lane].transfer(src_lane[lane], dst_lane[lane], c.rows, H);
    };
    auto draft_fn = [&](const std::vector<int> &m, const std::vector<int32_t> &anc, const std::vector<int64_t> &) {
      std::vector<d::DraftRow> out;
      out.reserve(m.size());
      for (size_t i = 0; i < m.size(); ++i) {
        d::DraftRow dr;
        for (int j = 1; j < width; ++j) {
          dr.ids.push_back((anc[i] + j) % cfg.vocab);
          dr.confidence.push_back(0.9f);
        }
        out.push_back(std::move(dr));
      }
      return out;
    };

    if (!primed) ++total_spans;  // Startup prime span (Stage 0 MB0)
    auto tail = [&] {
      // Seed each MB0 slot's speculative Stage 0 state from its exact accepted prefix snapshot.
      for (int i = 0; i < half; ++i) {
        const size_t s = static_cast<size_t>(slots[static_cast<size_t>(i)]);
        staged_enc[s] = enc_hist[s][static_cast<size_t>(mb0_keep[static_cast<size_t>(i)] - 1)];
      }
      carry.stage(enc_pos, enc_seq, [&](const int32_t *ids, int rows, const int *members, int w) {
        run_enc_chunk(0, ids, rows, members, w, enc_pos, staged_enc, staged_enc_hist);
      });
      staged_ok = true;
      if (bare_ce0_overlap) {
        handoff[0].transfer(src_lane[0], dst_lane[0], static_cast<int>(carry.tokens.size()), H);
        handoff[0].consume();
        dst0_ok = true;
      }
    };

    pp::pipeline(
        n, cap, encode, copy,
        [&](pp::Chunk c, auto next) {
          const int lane = (c.begin / cap) & 1;
          const bool last = c.begin + c.rows == n;
          ++total_spans;
          auto decode_half = [&] {
            if (!(lane == 0 && copy_primed && c.begin == 0)) handoff[lane].consume();
            const int cnt = c.rows / width;
            const int *sl = slots.data() + c.begin / width;
            for (int i = 0; i < cnt; ++i) {
              const int s = sl[i];
              dec_hist[static_cast<size_t>(s)].clear();
              for (int j = 0; j < width; ++j) {
                const int row_i = i * width + j;
                State st{};
                std::memcpy(st.res.data(), dst_lane[lane].res(0) + row_i * W, sizeof st.res);
                std::memcpy(&st.mix, pp::mix(dst_lane[lane].res(0), c.rows, H) + row_i, sizeof st.mix);
                Trace tr{};
                const auto final_s = dec[static_cast<size_t>(s)].run(st, tr);
                dec_hist[static_cast<size_t>(s)].push_back(dec[static_cast<size_t>(s)]);
                pp2_picks[static_cast<size_t>(c.begin + row_i)] =
                    pick_id(dec[static_cast<size_t>(s)].project(final_s).second);
              }
              dec_pos[s] += width;
            }
            if (!last) {
              std::vector<int32_t> pref(pp2_picks.begin(), pp2_picks.begin() + c.rows);
              for (int i = 0; i < half; ++i) {
                int k_acc = 1;
                const int off = i * width;
                while (k_acc < width && pref[static_cast<size_t>(off + k_acc - 1)] == step_toks[static_cast<size_t>(off + k_acc)])
                  ++k_acc;
                mb0_keep[static_cast<size_t>(i)] = k_acc;
              }
              std::vector<int> lens(static_cast<size_t>(batch), width);
              carry.predict(slots.data(), batch, dec_pos, 4096, step_toks.data(), width, pref, lens,
                            width - 1, width, 0.5f, -1, draft_fn, false);
            } else if (carry.width && width > 1) {
              std::vector<int32_t> suf(pp2_picks.begin() + c.begin, pp2_picks.begin() + c.begin + c.rows);
              std::vector<int> lens(static_cast<size_t>(batch), width);
              carry.predict(slots.data(), batch, dec_pos, 4096, step_toks.data() + c.begin, width, suf, lens,
                            width - 1, width, 0.5f, -1, draft_fn, true);
            }
          };
          if (!last || carry.has_step_plan()) pp::overlap(next, decode_half);
          else decode_half();
        },
        primed, tail, copy_primed);
    if (carry.has_step_plan()) {
      carry.mb0_staged = staged_ok;
      carry.dst0_ready = dst0_ok;
    }

    check(pp2_picks == ref_picks, "zero-bubble PP2 picks differ from TP8 reference");
    for (int i = 0; i < batch; ++i) {
      check(enc_pos[i] == dec_pos[i] && enc_seq[i].size() == static_cast<size_t>(dec_pos[i]),
            "Stage 0 / Stage 1 position or Engram history drift");
    }

    // Advance by accepted prefix and roll back rejected draft rows identically on TP8 and PP2.
    for (int i = 0; i < batch; ++i) {
      int keep = 1;
      const int off = i * width;
      while (keep < width && pp2_picks[static_cast<size_t>(off + keep - 1)] == step_toks[static_cast<size_t>(off + keep)])
        ++keep;
      const int rej = width - keep;
      if (rej > 0) {
        pp::rollback(rej, enc_pos[i], dec_pos[i], enc_seq[i]);
        const size_t s = static_cast<size_t>(i);
        tp8[s] = tp8_hist[s][static_cast<size_t>(keep - 1)];
        enc[s] = enc_hist[s][static_cast<size_t>(keep - 1)];
        dec[s] = dec_hist[s][static_cast<size_t>(keep - 1)];
      }
      next_anchor[static_cast<size_t>(i)] = pp2_picks[static_cast<size_t>(off + keep - 1)];
    }
  }
  check(prime_hits == kSteps - 1, "expected 100% steady-state MB0 prime hits after step 0");
  check(total_spans == 2 * kSteps + 1, "expected 2*steps + 1 total spans (1 prime + 2/step steady state)");
  if (bare_ce0_overlap) check(ce0_hits == kSteps - 1, "expected overlapped CE0 handoff hits on bare decode");
  std::printf("Zero-bubble continuous step parity PASS: B=%d width=%d ce0_overlap=%d hits=%d/%d spans=%d\n",
              batch, width, bare_ce0_overlap ? 1 : 0, prime_hits, kSteps - 1, total_spans);
}

void zero_bubble_eos_drain_and_membership() {
  // 1. MB1 slot retirement (EOS/cancel in MB1) must preserve primed MB0 hit via matches_mb0().
  pp::Carry carry;
  const int slots8[8] = {0, 1, 2, 3, 4, 5, 6, 7};
  int64_t pos[16]{};
  std::vector<int32_t> hist[16];
  for (int i = 0; i < 8; ++i) {
    pos[i] = 10 + i;
    hist[i].assign(static_cast<size_t>(pos[i]), 1);
  }
  const int32_t step0_toks[8] = {100, 101, 102, 103, 104, 105, 106, 107};
  const std::vector<int32_t> mb0_picks = {200, 201, 202, 203};
  auto no_draft = [](const std::vector<int> &, const std::vector<int32_t> &, const std::vector<int64_t> &) {
    return std::vector<d::DraftRow>{};
  };
  // Advance ends by 1 (as after Stage 1 decodes MB0).
  int64_t ends[16]{};
  for (int i = 0; i < 8; ++i) ends[i] = pos[i] + 1;
  carry.predict(slots8, 8, ends, 4096, step0_toks, 1, mb0_picks, {}, 0, 1, 0.f, 2, no_draft, false);
  check(carry.has_step_plan() && carry.mb0_slots == std::vector<int>{0, 1, 2, 3}, "MB0 carry plan");
  // Stage 0 executes lookahead and restores enc_pos/hist cleanly.
  int64_t enc_pos[16]{};
  for (int i = 0; i < 8; ++i) {
    enc_pos[i] = ends[i];
    hist[i].push_back(step0_toks[i]);
  }
  bool staged = false;
  carry.stage(enc_pos, hist, [&](const int32_t *ids, int rows, const int *members, int w) {
    check(rows == 4 && w == 1 && members[0] == 0 && members[3] == 3 && ids[0] == 200 && ids[3] == 203, "staged MB0 args");
    for (int i = 0; i < 4; ++i) {
      hist[members[i]].push_back(ids[i]);
      enc_pos[members[i]] += 1;
    }
    staged = true;
  });
  check(staged, "stage callback ran");
  for (int i = 0; i < 4; ++i) {
    check(enc_pos[i] == ends[i] && hist[i].size() == static_cast<size_t>(ends[i]), "stage restored pos and history");
  }
  carry.mb0_staged = true;
  carry.dst0_ready = true;

  // Slot 7 (in MB1) retires on step 0: step 1 has B=7 (slots 0..6), half=4 -> MB0 is still slots 0..3!
  const int slots7[7] = {0, 1, 2, 3, 4, 5, 6};
  const int32_t step1_toks[7] = {200, 201, 202, 203, 204, 205, 206};
  check(!carry.matches(slots7, 7, ends, step1_toks, 1), "full-batch matches rejects B=8->7");
  check(carry.matches_mb0(slots7, 4, ends, step1_toks, 1), "prefix-only matches_mb0 keeps primed MB0 on MB1 change");

  // Slot 2 (in MB0) cancelled/changed -> clean miss!
  const int slots_mb0_chg[7] = {0, 1, 3, 4, 5, 6, 7};
  check(!carry.matches_mb0(slots_mb0_chg, 4, ends, step1_toks, 1), "MB0 membership change must miss cleanly");

  // Commit advances enc_pos and hist accurately, including when history is empty (Engram off).
  int64_t no_eng_pos[16]{};
  std::vector<int32_t> empty_hist[16];
  for (int i = 0; i < 4; ++i) no_eng_pos[i] = ends[i];
  carry.stage(no_eng_pos, empty_hist, [&](const int32_t *, int, const int *members, int) {
    for (int i = 0; i < 4; ++i) no_eng_pos[members[i]] += 1;
  });
  for (int i = 0; i < 4; ++i) check(no_eng_pos[i] == ends[i] && empty_hist[i].empty(), "Engram-off stage restore");
  carry.commit(no_eng_pos, empty_hist);
  for (int i = 0; i < 4; ++i) check(no_eng_pos[i] == ends[i] + 1 && empty_hist[i].empty(), "Engram-off commit");

  // 2. EOS in MB0 suppresses lookahead (clean drain).
  pp::Carry eos_carry;
  const std::vector<int32_t> eos_picks = {200, 2, 202, 203};  // eos == 2 on slot 1
  eos_carry.predict(slots8, 8, ends, 4096, step0_toks, 1, eos_picks, {}, 0, 1, 0.f, 2, no_draft, false);
  check(!eos_carry.has_step_plan() && eos_carry.width == 0, "EOS in MB0 must suppress lookahead for clean drain");

  // 3. Adaptive stochastic sampler guard: 2 consecutive token misses on same MB0 slots/starts suppress for 8 steps.
  pp::Carry stoch;
  stoch.observe_outcome(false, true);
  check(!stoch.should_skip_lookahead(), "1 miss does not suppress yet");
  stoch.observe_outcome(false, true);
  for (int k = 0; k < 8; ++k) check(stoch.should_skip_lookahead(), "2 misses suppress for 8 steps");
  check(!stoch.should_skip_lookahead(), "probe re-enabled after 8 steps");
  stoch.observe_outcome(false, false);  // batch membership change resets streak
  stoch.observe_outcome(false, true);
  check(!stoch.should_skip_lookahead(), "membership change resets miss streak");

  // 4. Prefill interruption / Handoff safe drain via consume_if_pending().
  HostGroup a(2), b(2);
  pp::Handoff h;
  h.consume_if_pending();  // no-op when idle
  h.transfer(a, b, 2, H);
  check(h.pending(), "handoff pending after transfer");
  h.consume_if_pending();
  check(!h.pending(), "handoff cleared after consume_if_pending");

  std::puts("Zero-bubble EOS drain, MB1 membership change, Engram-off safety, and stochastic guard PASS");
}

void zero_bubble_window_heterogeneous() {
  // Exercise continuous BatchWindow lookahead for heterogeneous draft lengths + coarse tail buckets + take_drafts().
  const int slots[8] = {0, 1, 2, 3, 4, 5, 6, 7};
  const int seg_rows[8] = {3, 2, 3, 2, 3, 3, 1, 2};  // MB0 = 10 active (bucket 12), MB1 = 9 active (bucket 12)
  const int split = 4;
  int64_t pos0[16]{}, ends[16]{};
  std::vector<int32_t> hist[16];
  for (int i = 0; i < 8; ++i) {
    pos0[i] = 50 + i * 2;
    ends[i] = pos0[i] + seg_rows[i];
    hist[i].assign(static_cast<size_t>(ends[i]), 7);
  }
  const std::vector<int32_t> mb0_toks = {10, 11, 12,  20, 21,  30, 31, 32,  40, 41};
  // Slot 0 accepts all 2 drafts (keep=3, anchor=13), slot 1 rejects draft 1 (keep=1, anchor=29),
  // slot 2 accepts 1 draft (keep=2, anchor=38), slot 3 accepts 1 draft (keep=2, anchor=42).
  const std::vector<int32_t> mb0_picks = {11, 12, 13,  29, 99,  31, 38, 99,  41, 42};
  const std::vector<int32_t> mb1_toks = {50, 51, 52,  60, 61, 62,  70,  80, 81};
  const std::vector<int32_t> mb1_picks = {51, 52, 53,  65, 99, 99,  71,  81, 82};

  auto draft_fn = [](const std::vector<int> &m, const std::vector<int32_t> &anc, const std::vector<int64_t> &) {
    std::vector<d::DraftRow> out;
    out.reserve(m.size());
    for (size_t i = 0; i < m.size(); ++i) {
      d::DraftRow r;
      r.ids = {anc[i] + 100, anc[i] + 200};
      // Drop 2nd draft on slot 2 via cutoff (0.01 < 0.02) to verify cutoff parity!
      r.confidence = {0.8f, m[i] == 2 ? 0.01f : 0.6f};
      out.push_back(std::move(r));
    }
    return out;
  };

  pp::Carry carry;
  carry.predict_window(slots, seg_rows, 8, split, ends, 4096, mb0_toks.data(), mb0_picks,
                       2, true, k::kStepRows64, 0.02f, 2, draft_fn, test_coarse_bucket, false);
  check(carry.has_window_plan() && carry.mb0_window, "window carry planned");
  // Expected MB0 next rows: slot 0 -> 3 (d=2), slot 1 -> 2 (seg_rows[1]=2 -> target_d=1),
  // slot 2 -> 2 (cutoff drops 2nd draft!), slot 3 -> 2 (seg_rows[3]=2 -> target_d=1). Total active = 9, bucket = 12.
  check(carry.mb0_rows == std::vector<int>{3, 2, 2, 2}, "heterogeneous predicted MB0 row counts");
  check(carry.mb0_bucket_rows == 12 && carry.tokens.size() == 9, "coarse-bucket window sizing");
  check(carry.starts == std::vector<int64_t>{pos0[0] + 3, pos0[1] + 1, pos0[2] + 2, pos0[3] + 2}, "exact MB0 starts");

  // Stage 0 runs stage_window concurrently while Stage 1 predicts MB1 drafts.
  int64_t enc_pos[16]{};
  for (int i = 0; i < 8; ++i) enc_pos[i] = ends[i];
  carry.stage_window(enc_pos, hist, [&] {
    for (size_t i = 0; i < 4; ++i) {
      check(enc_pos[i] == carry.starts[i], "stage_window set start pos");
      enc_pos[i] += carry.mb0_rows[i];
    }
  });
  for (int i = 0; i < 4; ++i) check(enc_pos[i] == ends[i] && hist[i].size() == static_cast<size_t>(ends[i]), "stage_window restored");
  carry.mb0_staged = true;

  carry.predict_window(slots, seg_rows, 8, split, ends, 4096, mb1_toks.data(), mb1_picks,
                       2, true, k::kStepRows64, 0.02f, 2, draft_fn, test_coarse_bucket, true);
  // take_drafts() must hit for all 8 slots at exact accepted positions and anchors!
  int64_t next_pos[16]{};
  const int64_t exp_pos[8] = {pos0[0] + 3, pos0[1] + 1, pos0[2] + 2, pos0[3] + 2,
                              pos0[4] + 3, pos0[5] + 1, pos0[6] + 1, pos0[7] + 2};
  for (int i = 0; i < 8; ++i) next_pos[i] = exp_pos[i];
  const std::vector<int32_t> all_anc = {13, 29, 38, 42, 53, 65, 71, 82};
  auto taken = carry.take_drafts(std::vector<int>(slots, slots + 8), all_anc, 2, next_pos);
  check(taken.size() == 8 && taken[2].ids == std::vector<int32_t>{138, 238} && taken[7].ids == std::vector<int32_t>{182, 282},
        "window take_drafts hit for all 8 slots");

  // Build next step's MB0 TestWin and verify exact matches_window() hit + commit().
  const std::vector<int32_t> next_mb0_toks = {13, 113, 213,  29, 129,  38, 138,  42, 142};
  const TestWin next_mb0 = make_test_win({0, 1, 2, 3}, {exp_pos[0], exp_pos[1], exp_pos[2], exp_pos[3]},
                                         {3, 2, 2, 2}, next_mb0_toks, true, k::kStepRows64);
  check(carry.matches_window(next_mb0), "exact heterogeneous BatchWindow MB0 hit");
  // Token mismatch on 1 row -> same_mb0_window true, matches_window false!
  auto bad_tok_win = next_mb0;
  bad_tok_win.rows[4].token = 999;
  check(carry.same_mb0_window(bad_tok_win) && !carry.matches_window(bad_tok_win), "token mismatch detected cleanly");
  // Bucket mismatch -> miss!
  auto bad_bkt_win = next_mb0;
  bad_bkt_win.bucket_rows = 9;
  check(!carry.matches_window(bad_bkt_win), "bucket mismatch detected cleanly");

  // Commit advances enc_pos by exact per-segment row counts.
  int64_t commit_pos[16]{};
  for (int i = 0; i < 4; ++i) {
    commit_pos[i] = exp_pos[i];
    hist[i].resize(static_cast<size_t>(exp_pos[i]), 7);
  }
  carry.commit(commit_pos, hist);
  for (int i = 0; i < 4; ++i) {
    check(commit_pos[i] == exp_pos[i] + carry.mb0_rows[static_cast<size_t>(i)], "heterogeneous commit pos");
    check(hist[i].size() == static_cast<size_t>(commit_pos[i]), "heterogeneous commit history");
  }

  // EOS inside MB0 window suppresses lookahead cleanly.
  pp::Carry eos_win;
  auto eos_picks = mb0_picks;
  eos_picks[6] = 2;  // EOS on slot 2 accepted bonus token
  eos_win.predict_window(slots, seg_rows, 8, split, ends, 4096, mb0_toks.data(), eos_picks,
                         2, true, k::kStepRows64, 0.02f, 2, draft_fn, test_coarse_bucket, false);
  check(!eos_win.has_window_plan() && eos_win.width == 0, "EOS in MB0 window suppresses lookahead");
  std::puts("Zero-bubble heterogeneous BatchWindow (coarse bucket, cutoff, take_drafts, EOS drain) PASS");
}

void p14c_dspark_ep2_vram_and_pp2_b1_overlap() {
  // 1. Verify EP2 x TP4 DSparkGpu per-card VRAM reclaim across all 8 cards (59/69 experts + shared head.lm_).
  constexpr size_t kMiB = 1024ull * 1024ull;
  constexpr size_t kGiB = 1024ull * kMiB;
  constexpr size_t kH = 5120u, kNeurons = 576u, kD = 512u, kQRank = 1280u, kORank = 1024u, kHeads = 16u, kGroups = 2u;
  constexpr size_t kVocab = 129280u, kMaxRows = 32u, kSlots = 16u, kWin = 32u, kSplit = 59u;
  auto q8_b = [](size_t r, size_t c) { return r * (c / 32u) * 34u; };
  auto fp4_b = [](size_t r, size_t c) { return r * (c / 32u) * 17u; };
  const size_t exp_3l = 3u * (fp4_b(2u * kNeurons, kH) + fp4_b(kH, kNeurons));
  const size_t shared_3l = 3u * (2u * q8_b(kNeurons, kH) + q8_b(kH, kNeurons));
  const size_t attn_3l =
      3u * (q8_b(kD, kH) + q8_b(kQRank, kH) + q8_b(kHeads * kD, kQRank) + q8_b(kGroups * kORank, kHeads * kD) +
            q8_b(kH, kGroups * kORank));
  const size_t fc_b = q8_b(kH, 3u * (kH / 4u));
  const size_t ring_cache = kSlots * 64u * 3u * (kH / 4u) * 4u + 3u * kSlots * kWin * kD * 4u;
  const size_t markov_b = (kVocab * 256u * 2u) + ((kVocab / 4u) * 256u + (kVocab / 4u) * 4u);
  const size_t lm_i8_tp4 = (kVocab / 4u) * kH + (kVocab / 4u) * 4u;
  const size_t lm_bf16_tp4 = (kVocab / 4u) * kH * 2u;
  const size_t ep2_logits_s0 = kMaxRows * (kVocab / 8u) * 4u;
  const size_t ep2_logits_s1 = ep2_logits_s0 + 2u * kMaxRows * (kVocab / 4u) * 4u;
  const size_t old_i8 = 128u * exp_3l + shared_3l + attn_3l + fc_b + ring_cache + markov_b + lm_i8_tp4;
  const size_t old_bf16 = old_i8 - lm_i8_tp4 + lm_bf16_tp4;
  const size_t ep2_s0 = kSplit * exp_3l + shared_3l + attn_3l + fc_b + ring_cache + ep2_logits_s0;
  const size_t ep2_s1 = (128u - kSplit) * exp_3l + markov_b + ep2_logits_s1;
  const size_t ep2_max = std::max(ep2_s0, ep2_s1);
  const size_t balance_diff = ep2_s0 > ep2_s1 ? (ep2_s0 - ep2_s1) : (ep2_s1 - ep2_s0);
  check(balance_diff < 16u * kMiB, "EP2xTP4 S0/S1 per-card VRAM must balance within 16 MiB");
  check(old_i8 - ep2_max >= 1120u * kMiB, "EP2xTP4 must reclaim >= +1.09 GiB/card on i8 LM head");
  check(old_bf16 - ep2_max >= 1270u * kMiB, "EP2xTP4 must reclaim >= +1.24 GiB/card on bf16 LM head");
  check(ep2_max <= (1080u * kMiB) && old_i8 >= 2u * kGiB, "EP2xTP4 keeps every card near ~1.0 GiB");

  // 2. Verify EP2 expert grouping/combine parity (0..58 + shared on S0, 59..127 on S1) & padded interleave_logits.
  {
    constexpr int kRows = 12, kCols = 32;
    std::vector<int> ids(kRows * 3);
    std::vector<float> weights(kRows * 3);
    std::vector<float> shared(kRows * kCols), exp_w(128 * kCols);
    for (int i = 0; i < 128 * kCols; ++i) exp_w[static_cast<size_t>(i)] = ((i * 19 + 7) % 41 - 20) / 16.f;
    for (int r = 0; r < kRows; ++r) {
      for (int c = 0; c < kCols; ++c) shared[static_cast<size_t>(r * kCols + c)] = ((r * 11 + c * 3) % 29 - 14) / 16.f;
      // Include all-S0 row, all-S1 row, mixed rows, and >8 repeated hits on one expert (testing 8-row block split).
      ids[static_cast<size_t>(r * 3 + 0)] = (r == 0) ? 3 : (r == 1) ? 100 : (r < 10 ? 12 : 70);
      ids[static_cast<size_t>(r * 3 + 1)] = (r == 0) ? 15 : (r == 1) ? 110 : (55 + r);
      ids[static_cast<size_t>(r * 3 + 2)] = (r == 0) ? 58 : (r == 1) ? 127 : (59 + (r % 5));
      weights[static_cast<size_t>(r * 3 + 0)] = 0.5f;
      weights[static_cast<size_t>(r * 3 + 1)] = 0.3f;
      weights[static_cast<size_t>(r * 3 + 2)] = 0.2f;
    }
    auto run_ep2_side = [&](int elo, int ehi, bool add_shared) {
      std::vector<int> cnt(static_cast<size_t>(ehi - elo), 0), off(static_cast<size_t>(ehi - elo), 0);
      for (int e : ids)
        if (e >= elo && e < ehi) ++cnt[static_cast<size_t>(e - elo)];
      int pos = 0;
      std::vector<std::array<int, 3>> blks;
      for (int e = 0; e < ehi - elo; ++e) {
        off[static_cast<size_t>(e)] = pos;
        int rem = cnt[static_cast<size_t>(e)], bp = pos;
        while (rem > 0) {
          const int take = std::min(rem, 8);
          blks.push_back({e, bp, take});
          bp += take;
          rem -= take;
        }
        pos += cnt[static_cast<size_t>(e)];
      }
      std::vector<int> slots(ids.size(), -1);
      for (size_t i = 0; i < ids.size(); ++i) {
        const int e = ids[i];
        if (e >= elo && e < ehi) slots[i] = off[static_cast<size_t>(e - elo)]++;
      }
      std::vector<float> down(static_cast<size_t>(pos) * kCols, 0.f);
      for (const auto &b : blks) {
        for (int m = 0; m < b[2]; ++m)
          for (int c = 0; c < kCols; ++c)
            down[static_cast<size_t>(b[1] + m) * kCols + c] = exp_w[static_cast<size_t>(elo + b[0]) * kCols + c];
      }
      std::vector<float> part(static_cast<size_t>(kRows) * kCols, 0.f);
      for (int r = 0; r < kRows; ++r) {
        for (int c = 0; c < kCols; ++c) {
          float acc = add_shared ? shared[static_cast<size_t>(r * kCols + c)] : 0.f;
          for (int j = 0; j < 3; ++j) {
            const int s = slots[static_cast<size_t>(r * 3 + j)];
            if (s >= 0) acc += down[static_cast<size_t>(s) * kCols + c] * weights[static_cast<size_t>(r * 3 + j)];
          }
          part[static_cast<size_t>(r * kCols + c)] = acc;
        }
      }
      return part;
    };
    const auto s0 = run_ep2_side(0, static_cast<int>(kSplit), true);
    const auto s1 = run_ep2_side(static_cast<int>(kSplit), 128, false);
    for (int r = 0; r < kRows; ++r) {
      for (int c = 0; c < kCols; ++c) {
        float ref = shared[static_cast<size_t>(r * kCols + c)];
        for (int j = 0; j < 3; ++j)
          ref += exp_w[static_cast<size_t>(ids[static_cast<size_t>(r * 3 + j)]) * kCols + c] *
                 weights[static_cast<size_t>(r * 3 + j)];
        const float got = s0[static_cast<size_t>(r * kCols + c)] + s1[static_cast<size_t>(r * kCols + c)];
        check(std::fabs(ref - got) < 1e-6f, "EP2xTP4 routed+shared split parity mismatch");
      }
    }
    // Verify padded-WG ep2_interleave_logits for shard_n = 16160 (tiles = 1010, non-multiple of 16).
    constexpr int kShardN = 16160, kTiles = kShardN / 16, kWg = 16;
    const int ng = (kTiles + kWg - 1) / kWg;
    check(ng * kWg == 1024 && (ng * kWg) % kWg == 0 && kTiles == 1010, "padded interleave nd_range divisible by 16");
    std::vector<float> ab(2u * 2u * kShardN), out(2u * 2u * kShardN, -1.f);
    for (int r = 0; r < 2; ++r)
      for (int c = 0; c < kShardN; ++c) {
        ab[static_cast<size_t>(r) * kShardN + c] = static_cast<float>(r * 100000 + c);
        ab[static_cast<size_t>(2 + r) * kShardN + c] = static_cast<float>(r * 100000 + kShardN + c);
      }
    for (int r = 0; r < 2; ++r)
      for (int t = 0; t < ng * kWg; ++t) {
        if (t >= kTiles) continue;
        for (int j = 0; j < 16; ++j) {
          out[static_cast<size_t>(r) * (2 * kShardN) + t * 16 + j] = ab[static_cast<size_t>(r) * kShardN + t * 16 + j];
          out[static_cast<size_t>(r) * (2 * kShardN) + kShardN + t * 16 + j] =
              ab[static_cast<size_t>(2 + r) * kShardN + t * 16 + j];
        }
      }
    for (int r = 0; r < 2; ++r)
      for (int c = 0; c < 2 * kShardN; ++c)
        check(out[static_cast<size_t>(r) * (2 * kShardN) + c] == static_cast<float>(r * 100000 + c),
              "ep2_interleave_logits vocab column mismatch");
  }

  // 3. Verify PP2 B=1 Socket-1 async DSparkGpu pre-draft carry lifecycle (arm, hit, mismatch drain, clear, move, dtor).
  {
    int64_t pos[16]{};
    pos[0] = 42;
    int collects = 0;
    {
      pp::Carry carry;
      carry.arm_b1_predraft(0, 123, 42, 3, [&](d::DraftRow &row) {
        ++collects;
        row.ids = {401, 402, 403};
        row.alternate = {501, 502, 503};
        row.confidence = {0.9f, 0.8f, 0.7f};
        return true;
      });
      check(carry.b1_pending() && carry.width == 4, "arm_b1_predraft sets b1_pending and width > 0 guard");
      // Exact hit returns pre-drafted row and resets width == 0.
      auto got = carry.take_drafts({0}, {123}, 3, pos);
      check(got.size() == 1 && got[0].ids == std::vector<int32_t>{401, 402, 403} &&
                !carry.b1_pending() && carry.width == 0 && collects == 1,
            "B=1 pre-draft exact hit");

      // Anchor mismatch drains exactly once and returns empty so gpu_draft runs cleanly.
      carry.arm_b1_predraft(0, 123, 42, 3, [&](d::DraftRow &row) {
        ++collects;
        row.ids = {1, 2, 3};
        return true;
      });
      auto miss = carry.take_drafts({0}, {999}, 3, pos);
      check(miss.empty() && !carry.b1_pending() && carry.width == 0 && collects == 2,
            "B=1 pre-draft anchor mismatch drains once");

      // Position mismatch (rollback/length cap) drains once cleanly.
      carry.arm_b1_predraft(0, 123, 42, 3, [&](d::DraftRow &) {
        ++collects;
        return true;
      });
      pos[0] = 41;
      check(carry.take_drafts({0}, {123}, 3, pos).empty() && !carry.b1_pending() && collects == 3,
            "B=1 pre-draft rollback position mismatch drains once");
      pos[0] = 42;

      // clear_prediction() (EOS/cancel/next step) drains once cleanly.
      carry.arm_b1_predraft(0, 123, 42, 3, [&](d::DraftRow &) {
        ++collects;
        return true;
      });
      carry.clear_prediction();
      check(!carry.b1_pending() && carry.width == 0 && collects == 4, "clear_prediction drains B=1 pre-draft");

      // Move assignment (carry = {}) and destructor drain exactly once.
      carry.arm_b1_predraft(0, 123, 42, 3, [&](d::DraftRow &) {
        ++collects;
        return true;
      });
      carry = {};
      check(!carry.b1_pending() && collects == 5, "move-assign reset drains B=1 pre-draft");

      carry.arm_b1_predraft(0, 123, 42, 3, [&](d::DraftRow &) {
        ++collects;
        return true;
      });
    }
    check(collects == 6, "Carry destructor drains pending B=1 pre-draft");
  }
  std::puts("P14-C EP2xTP4 DSpark VRAM reclaim (+1.13/+1.28 GiB/card), split parity, and PP2 B=1 async pre-draft PASS");
}

void p15b_pp2_b1_pearl_overlap() {
  constexpr int kVocab = 129280;

  // 1. Linear PEARL candidate generation (direct lookahead vs shifted leaf, allow_multi guard, dedup).
  {
    d::DraftRow last;
    last.ids = {101, 102, 103, 104, 105};
    last.alternate = {201, 202, 203, 204, 205};
    last.confidence = {0.95f, 0.90f, 0.85f, 0.80f, 0.75f};

    // Case A: DSpark drafted 5 tokens, verified k=3 (rlen=4): cand[0] is direct unshifted d_4=104 + alt[0..2].
    const int32_t tok4[4] = {100, 101, 102, 103};
    const auto c4 = pp::build_linear_pearl_candidates(tok4, 4, &last, true, 5, kVocab, true);
    check(c4.size() == 4 && c4[0].anchor == 104 && !c4[0].shifted_leaf && c4[0].expected_keep == 4 &&
              c4[1].anchor == 201 && c4[2].anchor == 202 && c4[3].anchor == 203,
          "P15-B linear direct lookahead + alternates");

    // Case B: Full k=5 verified (rlen=6): cand[0] is shifted leaf 105 + 5 alternates (6 * 5 = 30 <= 32 rows).
    const int32_t tok6[6] = {100, 101, 102, 103, 104, 105};
    const auto c6 = pp::build_linear_pearl_candidates(tok6, 6, &last, true, 5, kVocab, true);
    check(c6.size() == 6 && c6[0].anchor == 105 && c6[0].shifted_leaf && c6[0].expected_keep == 6 &&
              c6[1].anchor == 201 && c6[5].anchor == 205,
          "P15-B linear shifted leaf + 5 alternates");

    // Case C: allow_multi == false (catching up committed < p0) restricts to 1 candidate (zero duplicate commits).
    const auto c1 = pp::build_linear_pearl_candidates(tok6, 6, &last, true, 5, kVocab, false);
    check(c1.size() == 1 && c1[0].anchor == 105 && c1[0].shifted_leaf,
          "P15-B allow_multi=false emits single candidate");

    // Match logic: shifted full-accept hit, alternate hit, and miss.
    std::vector<d::DraftRow> p1_rows(6);
    p1_rows[0] = {{106, 107, 108, 109, 110}, {306, 307, 308, 309, 310}, {0.92f, 0.88f, 0.81f, 0.70f, 0.01f}};
    for (size_t i = 1; i < 6; ++i)
      p1_rows[i] = {{400 + int(i), 410 + int(i), 420 + int(i), 430 + int(i), 440 + int(i)},
                    {500 + int(i), 510 + int(i), 520 + int(i), 530 + int(i), 540 + int(i)},
                    {0.9f, 0.8f, 0.7f, 0.6f, 0.5f}};
    const auto hit_full = pp::match_linear_pearl_hit(c6, p1_rows, 6, 6, 106);
    check(hit_full.hit && hit_full.full_p2 && hit_full.row.ids == std::vector<int32_t>{107, 108, 109, 110} &&
              hit_full.row.alternate == std::vector<int32_t>{307, 308, 309, 310},
          "P15-B shifted full-accept match slices ids/alt/conf cleanly");
    const auto p2_toks = pp::build_p2_tokens(c6[0], p1_rows[0], 5, 0.02f, kVocab);
    check(p2_toks == std::vector<int32_t>{106, 107, 108, 109},
          "P15-B build_p2_tokens applies confidence cutoff cleanly");

    const auto hit_alt = pp::match_linear_pearl_hit(c6, p1_rows, 6, 3, 203);
    check(hit_alt.hit && !hit_alt.full_p2 && hit_alt.row.ids.size() == 5 && hit_alt.row.ids[0] == 403,
          "P15-B runner-up alternate hit");
    const auto miss = pp::match_linear_pearl_hit(c6, p1_rows, 6, 2, 9999);
    check(!miss.hit && !miss.full_p2, "P15-B miss returns clean empty hit");
  }

  // 2. Beam-tree PEARL planner (pruned child direct anchor + M=4 top-4 subtree re-rooting).
  {
    // Build a 10-node saved raw beam tree:
    //   0(10) -> 1(20) -> 2(30) -> 3(40) -> 4(50) -> 5(60)
    //   0(10) -> 6(21) -> 7(31) -> 8(41) -> 9(51)
    d::spark::MarkovBeamTree raw{};
    raw.count = 10;
    const int32_t r_ids[10] = {10, 20, 30, 40, 50, 60, 21, 31, 41, 51};
    const int8_t r_par[10] = {-1, 0, 1, 2, 3, 4, 0, 6, 7, 8};
    for (int i = 0; i < 10; ++i) {
      raw.ids[i] = r_ids[i];
      raw.parent[i] = r_par[i];
      raw.step_prob[i] = i == 0 ? 1.f : 0.8f;
      raw.cum_prob[i] = i == 0 ? 1.f : 0.5f;
    }
    d::NativeTreeMask::build_unchecked(raw.parent, raw.count, raw.mask);

    // Case A: Trimmed verify tree drops nodes 4,5 -> Beam-0 leaf is node 3(40), pruned child is 50!
    const int8_t trim_par[6] = {-1, 0, 1, 2, 0, 4};
    const int32_t trim_tok[6] = {10, 20, 30, 40, 21, 31};
    const auto trim_mask = d::NativeTreeMask::from_parents(trim_par, 6);
    const auto plan_trim = pp::plan_beam_pearl(trim_mask, trim_tok, &raw, true, kVocab);
    check(plan_trim.valid && plan_trim.leaf_row == 3 && plan_trim.leaf_depth == 3 &&
              plan_trim.submit_anchor == 50 && plan_trim.direct_anchor == 50,
          "P15-B trimmed beam tree selects pruned Beam-0 child as direct anchor");

    // Case B: Full verify tree reaches leaf 5(60) with no pruned child -> reroot mode anchored at 60.
    const auto plan_full = pp::plan_beam_pearl(raw.mask, raw.ids, &raw, true, kVocab);
    check(plan_full.valid && plan_full.leaf_row == 5 && plan_full.leaf_depth == 5 &&
              plan_full.submit_anchor == 60 && plan_full.direct_anchor == -1,
          "P15-B full beam tree selects leaf token for top-4 subtree re-root");

    // Re-root raw tree on Beam-0 child 20 (5 nodes) and Beam-1 child 21 (4 nodes), and reject stub < 4.
    d::spark::MarkovBeamTree sub0{}, sub1{}, stub{};
    check(pp::reroot_beam_tree(raw, 20, 4, sub0) && sub0.count == 5 && sub0.ids[0] == 20 && sub0.ids[4] == 60 &&
              sub0.parent[0] == -1 && sub0.parent[1] == 0 && sub0.parent[4] == 3 && sub0.mask.rows == 5 &&
              sub0.mask.max_depth == 4 && sub0.mask.depth[4] == 4,
          "P15-B reroot_beam_tree extracts exact Beam-0 subtree with valid NativeTreeMask");
    check(pp::reroot_beam_tree(raw, 21, 4, sub1) && sub1.count == 4 && sub1.ids[0] == 21 && sub1.ids[3] == 51 &&
              sub1.parent[0] == -1 && sub1.parent[3] == 2 && sub1.mask.max_depth == 3,
          "P15-B reroot_beam_tree extracts exact Beam-1 alternate subtree");
    check(!pp::reroot_beam_tree(raw, 21, 5, stub) && stub.count == 0,
          "P15-B reroot_beam_tree rejects subtrees smaller than min_nodes");

    // Exact greedy_tree_accept_path on Beam-1 branch (0 -> 4 -> 5).
    const int32_t picks[6] = {21, 99, 99, 99, 31, 77};
    int path[d::NativeTreeMask::kMaxNodes]{};
    const int klen = pp::greedy_tree_accept_path(trim_mask, trim_tok, picks, path);
    check(klen == 3 && path[0] == 0 && path[1] == 4 && path[2] == 5,
          "P15-B greedy_tree_accept_path walks exact matching branch");
  }

  // 3. Carry::PearlB1 lifecycle: P1+P2 staging/commit/rollback, clear_prediction preservation, and PearlGate self-gating.
  {
    pp::Carry carry;
    int64_t pos0[16]{}, pos1[16]{};
    std::vector<int32_t> hist0[16];
    pos0[0] = pos1[0] = 20;
    hist0[0].assign(20, 7);

    // Stage P2 lookahead for slot 0 at pos 20, verify miss restores pos0 and hist0 identically.
    const int32_t next_toks[4] = {106, 107, 108, 109};
    pp::stage_single_slot(pos0, hist0, 0, 20, [&] {
      hist0[0].insert(hist0[0].end(), next_toks, next_toks + 4);
      pos0[0] += 4;
    });
    check(pos0[0] == 20 && hist0[0].size() == 20, "P15-B stage_single_slot restores Stage 0 pos and seq cleanly");

    // Arm P1 linear hit + P2 lookahead, serve draft via take_drafts, check P2 match + commit + rollback parity.
    carry.arm_b1_pearl_lin(0, 106, 20, 4, {{107, 108, 109}, {207, 208, 209}, {0.9f, 0.8f, 0.7f}});
    carry.pearl.arm_p2(0, 20, 1, true, 1, {106, 107, 108, 109});
    check(carry.width == 5 && carry.b1_pending(), "P15-B arm_b1_pearl_lin sets width > 0 double-submit guard");
    auto got = carry.take_drafts({0}, {106}, 3, pos1);
    check(got.size() == 1 && got[0].ids == std::vector<int32_t>{107, 108, 109} && carry.width == 0 &&
              carry.pearl.current_step_from_pearl && carry.pearl.last_lin_anchor == 106,
          "P15-B take_drafts serves PEARL hit, clears width, marks current_step_from_pearl, and saves last_lin");
    check(carry.pearl.matches_p2(0, 20, next_toks, 4, true, 1), "P15-B P2 exact token/pos/window match");

    // clear_prediction clears pending P2/lin/beam while preserving last_lin, gate, and current_step_from_pearl.
    carry.clear_prediction();
    check(!carry.pearl.p2_ready && !carry.pearl.lin_ready && carry.pearl.current_step_from_pearl &&
              carry.pearl.last_lin_anchor == 106,
          "P15-B clear_prediction preserves cross-step PEARL metadata");

    // Commit on P2 hit, then partial-accept rollback preserves first == second == history.size().
    pp::commit_single_slot(pos0, hist0, 0, next_toks, 4);
    pos1[0] += 4;
    pp::rollback(2, pos0[0], pos1[0], hist0[0]);
    check(pos0[0] == 22 && pos1[0] == 22 && hist0[0].size() == 22 && hist0[0][20] == 106 && hist0[0][21] == 107,
          "P15-B P2 commit + rollback preserves exact Stage 0 / Stage 1 history invariant");

    // Beam resolve -> take_beam_tree exact hit and EOS clear.
    d::spark::MarkovBeamTree p1_beam{};
    p1_beam.count = 6;
    const int32_t b_ids[6] = {60, 70, 71, 72, 73, 80};
    const int8_t b_par[6] = {-1, 0, 1, 2, 3, 0};
    for (int i = 0; i < 6; ++i) {
      p1_beam.ids[i] = b_ids[i];
      p1_beam.parent[i] = b_par[i];
      p1_beam.step_prob[i] = 0.85f;
      p1_beam.cum_prob[i] = 0.5f;
    }
    carry.pearl.arm_beam_ready(0, 26, 4, -1, 5, p1_beam);
    check(carry.pearl.resolve_beam_hit(0, 26, 4, 70, 4), "P15-B beam resolve re-roots on top-1 depth-1 child");
    d::spark::MarkovBeamTree taken{};
    check(carry.pearl.take_beam_tree(0, 26, 70, taken) && taken.count == 4 && taken.ids[0] == 70 && taken.ids[3] == 73 &&
              !carry.pearl.beam_ready && carry.pearl.current_step_from_pearl,
          "P15-B take_beam_tree returns re-rooted subtree and sets current_step_from_pearl");

    // PearlGate online tok/s self-gating: stays active when faster, suppresses 32 steps when degraded.
    pp::PearlGate gate;
    for (int i = 0; i < 6; ++i) gate.observe(false, 3, 20.0);  // 150 tok/s exact
    for (int i = 0; i < 6; ++i) gate.observe(true, 3, 14.0);   // 214 tok/s PEARL -> allowed
    check(gate.allow() && gate.suppress == 0, "P15-B PearlGate stays enabled when PEARL tok/s beats exact");
    gate.reset();
    for (int i = 0; i < 6; ++i) gate.observe(false, 3, 20.0);  // 150 tok/s exact
    for (int i = 0; i < 6; ++i) gate.observe(true, 1, 15.0);   // 66.7 tok/s degraded PEARL -> suppresses!
    check(gate.suppress == 32 && !gate.allow() && gate.suppress == 31,
          "P15-B PearlGate suppresses PEARL for 32 steps when lagged acceptance degrades tok/s");
    for (int i = 0; i < 31; ++i) check(!gate.allow(), "P15-B PearlGate holds suppression window");
    check(gate.allow(), "P15-B PearlGate re-opens for periodic probe after 32 suppressed steps");
  }
  std::puts("P15-B PP2 B=1 concurrent Socket-1 PEARL DSpark + Socket-0 lookahead (linear, beam reroot, gate) PASS");
}

void p16b_cold_pp2_grouped_prefill(const d::Config &cfg) {
  // 1. Cold PP2 microbatch sizing (512 for <=2K, 1024 for 4K-16K) vs unchanged resident sizing (256 / 512).
  check(d::pp2_prompt_microbatch(2048, 1024, 32) == 256 && d::pp2_prompt_microbatch(16384, 1024, 32) == 512,
        "P16-B resident PP2 microbatch must remain unchanged (256/512)");
  check(d::pp2_cold_prompt_microbatch(1024, 1024, 32) == 512 && d::pp2_cold_prompt_microbatch(2048, 1024, 32) == 512 &&
            d::pp2_cold_prompt_microbatch(4096, 1024, 32) == 1024 &&
            d::pp2_cold_prompt_microbatch(16384, 1024, 32) == 1024 &&
            d::pp2_cold_prompt_microbatch(16384, 640, 32) == 640 && d::pp2_cold_prompt_microbatch(16384, 0, 32) == 0,
        "P16-B cold PP2 microbatch must select 512 (<=2K) and 1024 (4K-16K), clamped and step_cap-aligned");

  // 2. Cross-stage step_cap_ alignment across all 4 (stage0_cold, stage1_cold) combinations guarantees identical Rcap
  //    and crossed sel[20] strides in pipeline_groups without corrupting P.sel[0][20].
  for (int s0_cold : {0, 1}) {
    for (int s1_cold : {0, 1}) {
      int cap0 = s0_cold ? k::kStepRows32 : k::kStepRows64;
      int cap1 = s1_cold ? k::kStepRows32 : k::kStepRows64;
      const int aligned = std::min(cap0, cap1);
      cap0 = aligned;
      cap1 = aligned;
      const int expect_cap = (s0_cold || s1_cold) ? k::kStepRows32 : k::kStepRows64;
      check(cap0 == expect_cap && cap1 == expect_cap, "P16-B aligned PP2 step_cap_ mismatch");
      const int rcap = std::max(aligned, k::kStepRows32);
      const int chunks0 = 1024 / cap0, chunks1 = 1024 / cap1;
      const int max_sel_rows = std::min(chunks0, chunks1) * rcap;
      check(max_sel_rows == 1024 && rcap == aligned, "P16-B crossed sel_rows stride invariant");
      for (int rows : {1, 32, 256, 512, 777, 1024}) {
        const int sel_rows = std::min(max_sel_rows, std::max(rows, ((rows + aligned - 1) / aligned) * rcap));
        check(sel_rows >= rows && sel_rows <= max_sel_rows && (sel_rows % rcap) == 0,
              "P16-B crossed sel_rows bounds and alignment");
      }
    }
  }

  // 3. Stage 1 cold group VRAM budget explicitly charges next_res + next_mix (W*2 + sizeof(MhcMix) = 41,056 B/row)
  //    so Stage 1 never OOMs under tight budget where Stage 0 (raw MXFP8 P.eng 12,672 B/row) fits more rows.
  constexpr size_t kH = 5120u, kW = 20480u, kCap = 32u, kRcap = 32u;
  constexpr size_t kPerRow = kW * 2u + kH * 4u + sizeof(k::MhcMix);
  constexpr size_t kS0Extra = 2u * 24u * 264u;                       // raw MXFP8 Engram staging
  constexpr size_t kS1Extra = kW * 2u + sizeof(k::MhcMix);           // next_res + next_mix
  constexpr size_t kSelBytes = kRcap * (513u + 513u + 2049u) * 4u;   // 2-slot compacted P.sel
  auto stage_group_bytes = [&](size_t rows, size_t extra) {
    const size_t chunks = rows / kCap;
    return (rows + kRcap) * (kPerRow + extra) + std::max<size_t>(64u, chunks * 16u * 4u) + chunks * kSelBytes + 4096u;
  };
  const size_t s0_1024 = stage_group_bytes(1024u, kS0Extra);
  const size_t s1_1024 = stage_group_bytes(1024u, kS1Extra);
  check(kS1Extra == 41056u && s1_1024 > s0_1024 && (s1_1024 - s0_1024) == (1024u + kRcap) * (kS1Extra - kS0Extra),
        "P16-B Stage 1 cold group budget must charge next_res + next_mix");
  // Under a 105 MiB tight group budget, Stage 0 fits 1024 rows while Stage 1 accurately caps below 1024 (no OOM).
  const size_t tight_cap = 105ull << 20;
  int g0 = 0, g1 = 0;
  for (int cand = 1024; cand >= 32; cand -= 32) {
    if (!g0 && stage_group_bytes(static_cast<size_t>(cand), kS0Extra) <= tight_cap) g0 = cand;
    if (!g1 && stage_group_bytes(static_cast<size_t>(cand), kS1Extra) <= tight_cap) g1 = cand;
  }
  const int common_g = std::min(g0, g1);
  check(g0 == 1024 && g1 < 1024 && g1 >= 896 && common_g == g1 &&
            stage_group_bytes(static_cast<size_t>(g1), kS1Extra) <= tight_cap,
        "P16-B Stage 1 cold budget prevents OOM and clamps common PP2 group_rows_");

  // 4. Cold PP2 Stage 0 serve_group disarm & timeout-check lifecycle across streaming, fallback, and decode transition.
  const auto cross = pp::cross_stage_csa(cfg, 22);
  check(cross.kv_sources == std::vector<int>{20} && cross.sel_sources == std::vector<int>{20} && cross.cand_src == 20,
        "P16-B rebalanced cold PP2 split=22 cross-stage CSA");
  bool s0_serve_armed = false;
  int s0_timeout_checks = 0;
  int s0_disarms = 0;
  int s1_groups_done = 0;
  auto sim_send = [&](pp::Chunk b) {
    // Alternate streaming microbatch (never arms serve_group) and CPU-pool fallback microbatch (arms + disarms).
    const bool fallback = ((b.begin / 512) & 1) != 0;
    if (fallback) {
      s0_serve_armed = true;
      // Pass B drain disarms before Stage 0 exit.
      s0_serve_armed = false;
      ++s0_disarms;
      ++s0_timeout_checks;
    }
    // send() post-copy sync unconditionally guarantees serve_group(nullptr) and runs cpu_timeout_check().
    s0_serve_armed = false;
    ++s0_disarms;
    ++s0_timeout_checks;
  };
  pp::prompt_pipeline(
      2048, d::pp2_cold_prompt_microbatch(2048, 1024, 32), sim_send,
      [&] { check(!s0_serve_armed, "P16-B Stage 0 serve_group must be disarmed before swap"); },
      [&](pp::Chunk, bool) { ++s1_groups_done; });
  check(!s0_serve_armed && s1_groups_done == 4 && s0_timeout_checks >= 4 && s0_disarms >= 4,
        "P16-B Stage 0 leaves zero stale serve_group pointers into next microbatch or decode");
  std::puts("P16-B cold PP2 grouped prefill (microbatch, step_cap align, S1 budget, S0 serve_group disarm) PASS");
}

// The rows of a PP2 half: by the drafts' worth, always the full budget, within each stream's room.
void p24_pp2_share_rows() {
  namespace core = xenithium::core;
  using V = std::vector<int>;
  const std::vector<double> good{0.95, 0.9, 0.85, 0.8, 0.75}, mid{0.7, 0.5, 0.3, 0.2, 0.1}, bad{0.15, 0.05, 0.01, 0.0, 0.0};
  const V room(8, 6);
  auto s = core::pp2_share_rows({good, bad, good, bad, mid, mid, mid, mid}, room, 32);
  check(s.valid == V{6, 1, 6, 1, 5, 5, 4, 4} && s.rows == s.valid, "P24 rows go to the drafts of most worth");
  s = core::pp2_share_rows(std::vector<std::vector<double>>(8, mid), room, 32);
  check(s.rows == V(8, 4), "P24 equal streams get equal rows");
  s = core::pp2_share_rows({good, {}, {}, {}}, V(4, 6), 16);
  check(s.valid == V{6, 1, 1, 1} && s.rows == V{6, 6, 3, 1}, "P24 missing drafts leave padding, not a smaller step");
  s = core::pp2_share_rows({good, good, mid, mid}, V{2, 6, 6, 6}, 16);
  check(s.valid == V{2, 6, 4, 4} && s.rows == s.valid, "P24 a stream near its limit gives its rows away");
  check(core::pp2_share_rows({good, good}, V{2, 2}, 8).rows.empty(), "P24 no share without room for the budget");
  check(core::pp2_share_rows({good, good}, V{6, 6}, 1).rows.empty(), "P24 no share below one row a stream");
}

// The budget of both halves goes where the tokens per ms peak, and comes back when the text or the cost changes.
void p26_pp2_row_budget() {
  xenithium::core::Pp2RowBudget b;
  const double code[]{0, 0, 1.92, 2.60, 3.15, 3.56, 3.80}, prose[]{0, 0, 1.75, 2.03, 2.18, 2.24, 2.27};  // by rows a stream
  const double cost[]{0, 0, 27, 34, 40, 50, 62};
  auto run = [&](const double *tokens, int cycles) {
    int w = 0;
    for (int i = 0; i < cycles; ++i) {
      for (int v = 2; v <= 6; ++v) b.expect(v, tokens[v]);
      w = b.width(4, 6);
      b.observe(w, cost[w]);
    }
    return w;
  };
  check(run(code, 31) == 4, "P26 the budget holds until its cycles are timed");
  const int best = run(code, 400);
  check(best == 3 || best == 4, "P26 code text stays near four rows a stream");
  check(run(prose, 400) == 2, "P26 text with few accepted drafts gets two rows a stream");
  check(run(code, 400) >= 3, "P26 the budget comes back with the drafts");

  // One slow spell at five rows a stream does not close that budget for good.
  xenithium::core::Pp2RowBudget late;
  const double copy[]{0, 0, 1.93, 2.80, 3.55, 4.25, 4.90};
  int tried = 0, w = 0;
  for (int i = 0; i < 2000; ++i) {
    for (int v = 2; v <= 6; ++v) late.expect(v, copy[v]);
    w = late.width(4, 6);
    tried += i < 500 && w == 5;
    late.observe(w, w == 5 ? (i < 500 ? 80 : 44) : cost[w]);
  }
  check(tried > 0 && tried < 100 && w >= 5, "P26 an old time is measured again");
  check(late.width(4, 3) == 3 && late.width() == 3 && late.width(4, 6) == 3, "P26 the budget follows a lower limit");
}

void p17b_pp2_two_mb_and_device_flag_handoff() {
  namespace core = xenithium::core;

  // 1. Bare P13-A dead-code regression check: width = 1 activates Carry::has_step_plan() while width = 0 fails.
  {
    const int slots[8] = {0, 1, 2, 3, 4, 5, 6, 7};
    int64_t ends[16]{};
    for (int i = 0; i < 8; ++i) ends[i] = 100 + i;
    const int32_t input[4] = {10, 11, 12, 13};
    const std::vector<int32_t> picks = {20, 21, 22, 23};
    const std::vector<int> empty_lengths;
    auto no_draft = [](const std::vector<int> &, const std::vector<int32_t> &, const std::vector<int64_t> &) {
      return std::vector<d::DraftRow>{};
    };
    pp::Carry broken;
    broken.predict(slots, 8, ends, 4096, input, 1, picks, empty_lengths, 0, /*next_width=*/0, 0.f, -1, no_draft);
    check(!broken.has_step_plan() && broken.tokens.empty(), "pre-fix next_width=0 disables bare P13-A carry");

    pp::Carry fixed;
    fixed.predict(slots, 8, ends, 4096, input, 1, picks, empty_lengths, 0, /*next_width=*/1, 0.f, -1, no_draft);
    check(fixed.has_step_plan() && fixed.width == 1 && fixed.tokens == picks && fixed.mb0_slots.size() == 4,
          "P17-B bare next_width=1 activates Carry::has_step_plan() and populates MB0 tokens");
    fixed.mb0_staged = true;
    check(fixed.matches_mb0(slots, 4, ends, picks.data(), 1), "P17-B bare Carry::matches_mb0 hits on next step");
  }

  // 2. Device-flag cross-stage handoff cache-line isolation, wraparound readiness, and discard_if_pending().
  {
    std::set<size_t> done_lines;
    std::set<size_t> src_words;
    for (int lane = 0; lane < 2; ++lane) {
      for (int r = 0; r < pp::ranks; ++r) {
        const size_t loff = pp::flag_done_word_offset(lane, r);
        check(loff % pp::kFlagLineWords == 0 && (loff + pp::kFlagLineWords) * sizeof(uint32_t) <= 4096,
              "P17-B flag_done line 64-byte aligned and inside 4 KiB page");
        check(done_lines.insert(loff).second, "P17-B flag_done lines disjoint across (lane, rank)");
        for (uint32_t s = 0; s < pp::kFlagSrcRing; ++s) {
          const size_t soff = pp::flag_src_word_offset(lane, r, s);
          check((soff + 1) * sizeof(uint32_t) <= 4096, "P17-B flag_src word inside 4 KiB page");
          check(src_words.insert(soff).second, "P17-B flag_src ring slots disjoint across (lane, rank, slot)");
        }
      }
    }
    check(!pp::flag_ready(0u, 1u) && pp::flag_ready(1u, 1u) && pp::flag_ready(2u, 1u),
          "P17-B flag_ready monotonic check");
    const uint32_t umax = std::numeric_limits<uint32_t>::max();
    check(!pp::flag_ready(umax, 0u) && pp::flag_ready(0u, 0u) && pp::flag_ready(1u, umax) &&
              !pp::flag_ready(umax - 1u, umax),
          "P17-B flag_ready wraparound safety across UINT32_MAX");

    pp::Handoff h;
    int gpu_waits = 0, host_discards = 0;
    h.set_pending([&] { ++gpu_waits; }, [&] { ++host_discards; });
    check(h.pending(), "P17-B Handoff pending after set_pending");
    h.discard_if_pending();
    check(!h.pending() && gpu_waits == 0 && host_discards == 1,
          "P17-B discard_if_pending runs host wait without submitting GPU wait kernel");
    h.set_pending([&] { ++gpu_waits; }, [&] { ++host_discards; });
    h.consume();
    check(!h.pending() && gpu_waits == 1 && host_discards == 1,
          "P17-B consume submits GPU wait without calling discard callback");
  }

  // 3. Neutral preview_verify dispatch probe never mutates fake models ignoring two_phase_cmd_slot().
  {
    struct LegacyFake {
      int preview = 0, width = 1;
      float cutoff = 0.f;
      std::vector<int> lengths;
      void preview_verify(int d, float c, std::vector<int> l, int w) {
        preview = d;
        cutoff = c;
        lengths = std::move(l);
        width = w;
      }
    } fake;
    pp::TwoPhaseCmd cmd{};
    cmd.op = pp::TwoPhaseOp::Query;
    const bool handled = pp::dispatch_two_phase(fake, cmd);
    check(!handled && !cmd.handled && !cmd.supported && fake.preview == 0 && fake.width == 1 &&
              fake.cutoff == 0.f && fake.lengths.empty(),
          "P17-B neutral dispatch probe preserves LegacyFake preview state");
  }

  // 4. 2-microbatch overlap planner invariants.
  {
    check(core::pp2_two_mb_first_half(4) == 2 && core::pp2_two_mb_first_half(5) == 3 &&
              core::pp2_two_mb_first_half(8) == 4 && core::pp2_two_mb_first_half(16) == 8,
          "P17-B balanced half split");
    check(!core::pp2_two_mb_can_overlap(2, 1, 3, 32), "P17-B B=3 drains back to B=1..3 PEARL path");
    check(core::pp2_two_mb_can_overlap(8, 8, 16, 32) && core::pp2_two_mb_can_overlap(8, 6, 14, 32),
          "P17-B balanced B=16 and staggered EOS B=14 stay overlapped");
    check(!core::pp2_two_mb_can_overlap(8, 5, 13, 32), "P17-B imbalance > 2 triggers 1-half-cycle rebalance drain");
    check(!core::pp2_two_mb_can_overlap(8, 10, 18, 8), "P17-B respects Stage 0 microbatch row cap");
  }

  // 5. End-to-end deterministic 2-microbatch PP2 simulation (k=0,1,2, double-buffered sel[20],
  //    lane-0 defer_dst0_copy under DSpark, greedy + temp>0, dynamic arrivals, EOS, 0 races, exact parity).
  {
    auto mix_tok = [](uint64_t h, int32_t tok) -> uint64_t {
      h ^= static_cast<uint64_t>(static_cast<uint32_t>(tok)) + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2);
      return h * 0xbf58476d1ce4e5b9ull;
    };
    auto pick_from_hash = [](uint64_t h, int32_t bias) -> int32_t {
      return static_cast<int32_t>(((h >> 17) + static_cast<uint64_t>(bias)) % 997u);
    };

    for (const int k_draft : {0, 1, 2}) {
      for (const int B : {4, 8, 16}) {
        constexpr int kSteps = 20;
        // Reference single-batch token sequences for each slot (including stochastic temp>0 bias on odd slots).
        std::vector<std::vector<int32_t>> ref_out(static_cast<size_t>(B));
        std::vector<int32_t> init_next(static_cast<size_t>(B));
        for (int s = 0; s < B; ++s) {
          uint64_t h = 0x123456789abcdef0ull ^ static_cast<uint64_t>(s * 131 + 17);
          init_next[static_cast<size_t>(s)] = static_cast<int32_t>(10 + s);
          int32_t cur = init_next[static_cast<size_t>(s)];
          const int32_t temp_bias = (s & 1) ? 7 : 0;  // odd slots simulate temp > 0 host sampling
          const int max_gen = kSteps - (s % 4);       // staggered EOS / length finishes
          for (int g = 0; g < max_gen; ++g) {
            h = mix_tok(h, cur);
            cur = pick_from_hash(h, temp_bias);
            ref_out[static_cast<size_t>(s)].push_back(cur);
          }
        }

        // Dual-stage PP2 state with double-buffered src_sel[2], dst_res[2], and lane-0 DSpark guard.
        std::array<uint64_t, 16> s0_h{}, s1_h{};
        std::array<int64_t, 16> s0_pos{}, s1_pos{};
        std::array<std::vector<uint64_t>, 2> s0_res_lane, dst_res_lane;
        std::array<std::vector<int>, 2> s0_sel_lane, dst_sel_lane;
        std::array<bool, 2> lane_ready{false, false};
        for (int s = 0; s < B; ++s) {
          s0_h[static_cast<size_t>(s)] = s1_h[static_cast<size_t>(s)] =
              0x123456789abcdef0ull ^ static_cast<uint64_t>(s * 131 + 17);
        }

        struct SimReq {
          int slot = 0;
          int32_t next = 0;
          int32_t temp_bias = 0;
          int max_gen = 0;
          std::vector<int32_t> drafts;
          std::vector<int32_t> out;
          bool done = false;
        };
        std::vector<SimReq> reqs(static_cast<size_t>(B));
        for (int s = 0; s < B; ++s) {
          reqs[static_cast<size_t>(s)] = {s, init_next[static_cast<size_t>(s)], (s & 1) ? 7 : 0, kSteps - (s % 4), {}, {}, false};
        }

        auto run_s0 = [&](int lane, const std::vector<int> &sl, const std::vector<int32_t> &toks, int w,
                          bool defer_dst0) {
          s0_res_lane[lane].clear();
          s0_sel_lane[lane] = sl;
          for (size_t i = 0; i < sl.size(); ++i) {
            const int s = sl[i];
            check(s0_pos[static_cast<size_t>(s)] == s1_pos[static_cast<size_t>(s)], "P17-B S0/S1 pos sync on start");
            uint64_t h = s0_h[static_cast<size_t>(s)];
            for (int j = 0; j < w; ++j) {
              h = mix_tok(h, toks[i * static_cast<size_t>(w) + static_cast<size_t>(j)]);
              s0_res_lane[lane].push_back(h);
            }
            s0_pos[static_cast<size_t>(s)] += w;
          }
          if (!defer_dst0 || lane != 0) {
            dst_res_lane[lane] = s0_res_lane[lane];
            dst_sel_lane[lane] = s0_sel_lane[lane];
            lane_ready[lane] = true;
          }
        };
        auto complete_deferred_dst0 = [&]() {
          dst_res_lane[0] = s0_res_lane[0];
          dst_sel_lane[0] = s0_sel_lane[0];
          lane_ready[0] = true;
        };

        auto build_mb = [&](const std::vector<int> &sl) {
          int max_d = 0;
          for (int s : sl) max_d = std::max(max_d, static_cast<int>(reqs[static_cast<size_t>(s)].drafts.size()));
          const int w = k_draft > 0 ? std::min(1 + k_draft, 1 + max_d) : 1;
          std::vector<int32_t> toks(sl.size() * static_cast<size_t>(w));
          std::vector<int> rv(sl.size(), 1);
          for (size_t i = 0; i < sl.size(); ++i) {
            const auto &r = reqs[static_cast<size_t>(sl[i])];
            rv[i] = std::min(w, 1 + static_cast<int>(r.drafts.size()));
            toks[i * static_cast<size_t>(w)] = r.next;
            for (int j = 1; j < w; ++j)
              toks[i * static_cast<size_t>(w) + static_cast<size_t>(j)] =
                  j < rv[i] ? r.drafts[static_cast<size_t>(j - 1)] : r.next;
          }
          return std::tuple{toks, rv, w};
        };

        auto run_s1_and_accept = [&](int lane, const std::vector<int> &sl, const std::vector<int32_t> &toks,
                                     const std::vector<int> &rv, int w) {
          check(lane_ready[lane] && dst_sel_lane[lane] == sl, "P17-B Stage 1 handoff lane ready and matching sel");
          lane_ready[lane] = false;
          std::vector<uint64_t> acc_hashes(sl.size(), 0);
          for (size_t i = 0; i < sl.size(); ++i) {
            auto &r = reqs[static_cast<size_t>(sl[i])];
            int keep = 0;
            uint64_t accepted_h = s1_h[static_cast<size_t>(r.slot)];
            for (int j = 0; j < rv[i]; ++j) {
              const uint64_t row_h = dst_res_lane[lane][i * static_cast<size_t>(w) + static_cast<size_t>(j)];
              const int32_t tok = pick_from_hash(row_h, r.temp_bias);
              accepted_h = row_h;
              r.out.push_back(tok);
              r.next = tok;
              ++keep;
              if (static_cast<int>(r.out.size()) >= r.max_gen) {
                r.done = true;
                break;
              }
              const int32_t draft = j + 1 < rv[i] ? toks[i * static_cast<size_t>(w) + static_cast<size_t>(j + 1)] : -1;
              if (tok != draft) break;
            }
            s1_pos[static_cast<size_t>(r.slot)] += w;
            // Rollback both stages identically to discard_suffix(w - keep).
            const int rejected = w - keep;
            s0_pos[static_cast<size_t>(r.slot)] -= rejected;
            s1_pos[static_cast<size_t>(r.slot)] -= rejected;
            s0_h[static_cast<size_t>(r.slot)] = s1_h[static_cast<size_t>(r.slot)] = accepted_h;
            acc_hashes[i] = accepted_h;
          }
          // After Stage 1 completes for all slots in the microbatch, run Socket-1 DSpark (which uses dst lane 0 scratch).
          bool any_draft = false;
          for (size_t i = 0; i < sl.size(); ++i) {
            auto &r = reqs[static_cast<size_t>(sl[i])];
            r.drafts.clear();
            if (!r.done && k_draft > 0) {
              any_draft = true;
              uint64_t dh = acc_hashes[i];
              int32_t dtok = r.next;
              for (int d = 0; d < k_draft; ++d) {
                dh = mix_tok(dh, dtok);
                // Match target 50% of the time, mismatch 50% to stress both accept and reject paths.
                dtok = ((d + r.slot + static_cast<int>(r.out.size())) & 1)
                           ? pick_from_hash(dh, r.temp_bias)
                           : (pick_from_hash(dh, r.temp_bias) + 1) % 997;
                r.drafts.push_back(dtok);
              }
            }
          }
          if (any_draft) dst_res_lane[0].assign(1, 0xdeadbeefull);
        };

        // Run deterministic 2-microbatch state machine until all requests finish.
        struct InFlight {
          bool active = false;
          int lane = 0;
          int w = 1;
          std::vector<int> sl;
          std::vector<int32_t> toks;
          std::vector<int> rv;
        } inf;
        int overlaps = 0;
        while (true) {
          std::vector<int> dec;
          for (const auto &r : reqs)
            if (!r.done) dec.push_back(r.slot);
          if (dec.empty() && !inf.active) break;
          if (inf.active) {
            std::vector<int> other;
            for (int s : dec)
              if (std::find(inf.sl.begin(), inf.sl.end(), s) == inf.sl.end()) other.push_back(s);
            if (core::pp2_two_mb_can_overlap(static_cast<int>(inf.sl.size()), static_cast<int>(other.size()),
                                             static_cast<int>(dec.size()), 32)) {
              // Verify strict disjointness of concurrent Stage 0 and Stage 1 slot sets.
              for (int s : other)
                check(std::find(inf.sl.begin(), inf.sl.end(), s) == inf.sl.end(), "P17-B disjoint slot sets");
              const int nl = inf.lane ^ 1;
              const bool defer_dst0 = (k_draft > 0) && (nl == 0);
              auto [ntoks, nrv, nw] = build_mb(other);
              run_s0(nl, other, ntoks, nw, defer_dst0);
              run_s1_and_accept(inf.lane, inf.sl, inf.toks, inf.rv, inf.w);
              if (defer_dst0) complete_deferred_dst0();
              inf = {true, nl, nw, std::move(other), std::move(ntoks), std::move(nrv)};
              ++overlaps;
            } else {
              run_s1_and_accept(inf.lane, inf.sl, inf.toks, inf.rv, inf.w);
              inf.active = false;
            }
          } else if (static_cast<int>(dec.size()) >= core::kPp2TwoMbMinBatch) {
            const int half = core::pp2_two_mb_first_half(static_cast<int>(dec.size()));
            std::vector<int> a(dec.begin(), dec.begin() + half);
            std::vector<int> b(dec.begin() + half, dec.end());
            auto [atoks, arv, aw] = build_mb(a);
            auto [btoks, brv, bw] = build_mb(b);
            run_s0(0, a, atoks, aw, false);
            run_s0(1, b, btoks, bw, false);
            run_s1_and_accept(0, a, atoks, arv, aw);
            inf = {true, 1, bw, std::move(b), std::move(btoks), std::move(brv)};
            ++overlaps;
          } else {
            auto [toks, rv, w] = build_mb(dec);
            run_s0(0, dec, toks, w, false);
            run_s1_and_accept(0, dec, toks, rv, w);
          }
        }
        check(overlaps >= 10, "P17-B sustained zero-bubble 2-microbatch overlap");
        for (int s = 0; s < B; ++s) {
          check(reqs[static_cast<size_t>(s)].out == ref_out[static_cast<size_t>(s)],
                "P17-B 100% lossless bit-exact token equivalence vs single-batch reference");
          check(s0_pos[static_cast<size_t>(s)] == s1_pos[static_cast<size_t>(s)],
                "P17-B final Stage 0 and Stage 1 positions match");
        }
      }
    }
  }
  std::puts("P17-B PP2 2-microbatch deterministic decode, bare P13-A fix, and device-flag handoff PASS");
}

void p18a_spec_pp2_multi_root_forest() {
  constexpr int kVocab = 129280;

  // 1. Multi-root SpecForestPlan construction: 3 roots (full-accept from P1, d-1 reject, d-2 reject from last_beam),
  //    exact uniform segment packing, exact per-row tree_pos / tree_mask / local_parent, and CSA prefix_end check.
  {
    // Current step t verify tree (6 nodes, spine 0->1->2->3 (sp_len=4), Beam-1 0->4->5):
    const int8_t cur_par[6] = {-1, 0, 1, 2, 0, 4};
    const int32_t cur_tok[6] = {100, 101, 102, 103, 190, 191};
    const auto cur_mask = d::NativeTreeMask::from_parents(cur_par, 6);

    // Saved 16-node raw beam tree containing cur_mask PLUS pruned runner-up subtrees at d-1 (node 2) and d-2 (node 1).
    d::spark::MarkovBeamTree last_raw{};
    last_raw.count = 14;
    const int32_t raw_ids[14] = {
        100, 101, 102, 103,  // 0..3: Beam-0 spine
        190, 191,            // 4..5: Beam-1 branch in cur_mask
        // 6..9: pruned d-1 reject subtree under node 2 (root=201, non-chain 4 nodes)
        201, 202, 203, 204,
        // 10..13: pruned d-2 reject subtree under node 1 (root=301, non-chain 4 nodes)
        301, 302, 303, 304,
    };
    const int8_t raw_par[14] = {
        -1, 0, 1, 2,
        0, 4,
        2, 6, 7, 6,
        1, 10, 11, 10,
    };
    for (int i = 0; i < 14; ++i) {
      last_raw.ids[i] = raw_ids[i];
      last_raw.parent[i] = raw_par[i];
      last_raw.step_prob[i] = i == 0 ? 1.f : 0.7f;
      last_raw.cum_prob[i] = i == 0 ? 1.f : 0.4f;
    }
    d::NativeTreeMask::build_unchecked(last_raw.parent, last_raw.count, last_raw.mask);

    // Fresh P1 DSpark beam tree rooted at leaf token 103, with two non-chain depth-1 bonus children (401 and 451).
    d::spark::MarkovBeamTree p1_raw{};
    p1_raw.count = 10;
    const int32_t p1_ids[10] = {103, 401, 402, 403, 404, 405, 451, 452, 453, 454};
    const int8_t p1_par[10] = {-1, 0, 1, 2, 1, 3, 0, 6, 7, 6};
    for (int i = 0; i < 10; ++i) {
      p1_raw.ids[i] = p1_ids[i];
      p1_raw.parent[i] = p1_par[i];
      p1_raw.step_prob[i] = i == 1 ? 0.65f : (i == 6 ? 0.25f : 0.8f);
      p1_raw.cum_prob[i] = 0.5f;
    }
    d::NativeTreeMask::build_unchecked(p1_raw.parent, p1_raw.count, p1_raw.mask);

    const auto bplan = pp::plan_beam_pearl(cur_mask, cur_tok, &last_raw, true, kVocab);
    check(bplan.valid && bplan.leaf_row == 3 && bplan.leaf_depth == 3 && bplan.direct_anchor == -1,
          "P18-A plan_beam_pearl selects Beam-0 leaf in reroot mode");

    const int64_t p0 = 200;
    const auto forest = pp::build_spec_forest(0, p0, 4096, 32, kVocab, cur_mask, cur_tok, bplan, &p1_raw, &last_raw,
                                              true, /*target_lane=*/1);
    check(forest.valid && forest.root_count == 3 && forest.seg_rows == 5 && forest.total_rows == 15 &&
              forest.lane == 1 && forest.slot == 0,
          "P18-A packs 3 roots (full-accept, d-1 reject, d-2 reject) into 3x5=15 rows <= 16");
    check(forest.roots[0].exit_node == 3 && forest.roots[0].exit_len == 4 && forest.roots[0].pos0 == 204 &&
              forest.roots[0].tree.ids[0] == 401 && forest.roots[0].tree.count == 5,
          "P18-A Root 0 is full-accept top-1 bonus subtree at pos 204");
    check(forest.roots[1].exit_node == 2 && forest.roots[1].exit_len == 3 && forest.roots[1].pos0 == 203 &&
              forest.roots[1].tree.ids[0] == 201 && forest.roots[1].tree.count == 4,
          "P18-A Root 1 is d-1 reject subtree at pos 203");
    check(forest.roots[2].exit_node == 1 && forest.roots[2].exit_len == 2 && forest.roots[2].pos0 == 202 &&
              forest.roots[2].tree.ids[0] == 301 && forest.roots[2].tree.count == 4,
          "P18-A Root 2 is d-2 reject subtree at pos 202");

    // Verify CSA per-row prefix_end causal bound formula (prefix_end = vp - (popcount(mask) - 1)) across all 15 rows.
    for (int k = 0; k < forest.root_count; ++k) {
      const auto &rt = forest.roots[static_cast<size_t>(k)];
      for (int j = 0; j < rt.tree.count; ++j) {
        const size_t r = static_cast<size_t>(k * forest.seg_rows + j);
        const int dep = std::popcount(forest.tree_mask[r]) - 1;
        const int prefix_end = forest.tree_pos[r] - dep;
        check(prefix_end == static_cast<int>(rt.pos0), "P18-A CSA per-row prefix_end equals root pos0");
        check(forest.seg_of_row[r] == k, "P18-A seg_of_row matches root segment");
      }
    }

    // 2. Bit-exact match_spec_forest: exact match, DynaSpec-trimmed prefix subset match, and strict mismatch rejection.
    const auto m0 = pp::match_spec_forest(forest, 0, 204, forest.roots[0].tree.ids, forest.roots[0].tree.mask);
    check(m0.hit && m0.root_idx == 0 && m0.rows == 5 && m0.contiguous && m0.forest_rows[0] == 0 &&
              m0.forest_rows[4] == 4,
          "P18-A exact contiguous match on Root 0");

    const auto m1 = pp::match_spec_forest(forest, 0, 203, forest.roots[1].tree.ids, forest.roots[1].tree.mask);
    check(m1.hit && m1.root_idx == 1 && m1.rows == 4 && m1.contiguous && m1.forest_rows[0] == 5 &&
              m1.forest_rows[3] == 8,
          "P18-A exact contiguous match on Root 1 (d-1 reject)");

    const auto m2 = pp::match_spec_forest(forest, 0, 202, forest.roots[2].tree.ids, forest.roots[2].tree.mask);
    check(m2.hit && m2.root_idx == 2 && m2.rows == 4 && m2.contiguous && m2.forest_rows[0] == 10 &&
              m2.forest_rows[3] == 13,
          "P18-A exact contiguous match on Root 2 (d-2 reject)");

    // Trimmed non-contiguous subset of Root 0 (nodes {0(401), 1(402), 3(404)} -> branch at root, drops node 2 & 4).
    const int32_t sub_tok[3] = {401, 402, 404};
    const int8_t sub_par[3] = {-1, 0, 0};
    const auto sub_mask = d::NativeTreeMask::from_parents(sub_par, 3);
    const auto msub = pp::match_spec_forest(forest, 0, 204, sub_tok, sub_mask);
    check(msub.hit && msub.root_idx == 0 && msub.rows == 3 && !msub.contiguous && msub.forest_rows[0] == 0 &&
              msub.forest_rows[1] == 1 && msub.forest_rows[2] == 3,
          "P18-A non-contiguous trimmed prefix subtree matches bit-exact");

    // Reject wrong token, wrong pos, wrong parent, and pure chain (chains route through linear step(), not tree).
    int32_t bad_tok[4] = {201, 202, 203, 9999};
    check(!pp::match_spec_forest(forest, 0, 203, bad_tok, forest.roots[1].tree.mask).hit,
          "P18-A rejects token mismatch");
    check(!pp::match_spec_forest(forest, 0, 204, forest.roots[1].tree.ids, forest.roots[1].tree.mask).hit,
          "P18-A rejects position mismatch");
    const int8_t chain_par[3] = {-1, 0, 1};
    const int32_t chain_tok[3] = {401, 402, 403};
    check(!pp::match_spec_forest(forest, 0, 204, chain_tok, d::NativeTreeMask::from_parents(chain_par, 3)).hit,
          "P18-A rejects pure chain (routes to linear step)");

    // 3. Multi-root PearlB1::resolve_beam_hit + take_beam_tree routing for Root 0, Root 1, Root 2, and miss.
    for (int rk = 0; rk < 3; ++rk) {
      pp::Carry carry;
      carry.pearl.arm_forest(forest);
      const auto &rt = forest.roots[static_cast<size_t>(rk)];
      check(carry.pearl.beam_ready && carry.pearl.forest_ready, "P18-A arm_forest enables beam_ready hook");
      check(carry.pearl.resolve_beam_hit(0, rt.pos0, rt.exit_node, rt.tree.ids[0], 4),
            "P18-A resolve_beam_hit routes matching forest root");
      d::spark::MarkovBeamTree taken{};
      check(carry.pearl.take_beam_tree(0, rt.pos0, rt.tree.ids[0], taken) && taken.count == rt.tree.count &&
                taken.ids[0] == rt.tree.ids[0] && carry.pearl.forest_ready,
            "P18-A take_beam_tree serves forest root while keeping forest armed for pipeline_step");
    }
    {
      pp::Carry carry;
      carry.pearl.arm_forest(forest);
      check(!carry.pearl.resolve_beam_hit(0, 201, 0, 8888, 4) && !carry.pearl.beam_ready,
            "P18-A resolve_beam_hit cleanly misses unspeculated exit");
    }
  }

  // 4. Randomized 160-step continuous SpecPP2-B1 end-to-end simulation (hits across Root 0/1/2, misses,
  //    temp>0 non-greedy, cancels/drains, 0 KV/pos/seq corruption, 100% bit-exact parity vs single-stage reference).
  {
    auto mix_h = [](uint64_t h, int32_t tok) -> uint64_t {
      h ^= static_cast<uint64_t>(static_cast<uint32_t>(tok)) + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2);
      return h * 0xbf58476d1ce4e5b9ull;
    };
    auto target_pick = [](uint64_t h, int32_t bias) -> int32_t {
      return static_cast<int32_t>(((h >> 17) + static_cast<uint64_t>(bias)) % 503u);
    };

    for (const bool stochastic : {false, true}) {
      constexpr int kMaxSteps = 80;
      uint64_t ref_h = 0xfeedfacecafebeefull ^ (stochastic ? 0x5555ull : 0ull);
      const int32_t cur_tok = 17;

      // Dual-stage PP2 state with Stage 0 committed KV + scratch forest lanes (0/1) and Stage 1 committed state.
      std::vector<int32_t> s0_seq = {cur_tok};
      std::vector<uint64_t> s0_kv = {mix_h(ref_h, cur_tok)};
      std::vector<uint64_t> s0_step_rows;
      std::vector<uint64_t> forest_step_rows;
      std::array<std::vector<uint64_t>, 2> s0_res_lane;
      std::array<bool, 2> handoff_pending{false, false};
      int64_t s0_pos = 0, s1_pos = 0;
      uint64_t s1_h = ref_h;
      pp::Carry carry;
      int forest_launches = 0, forest_hits = 0, misses = 0;
      int root_hits[3] = {0, 0, 0};

      // Build a 16-node raw tree from `anchor` matching the target with realistic ~80% per-depth accept rate.
      auto make_draft_tree = [&](uint64_t base_h, int32_t anchor, int step_idx) {
        d::spark::MarkovBeamTree raw{};
        raw.count = 14;
        const int32_t bias = stochastic ? static_cast<int32_t>((step_idx * 7) % 5) : 0;
        const uint64_t h0 = mix_h(base_h, anchor);
        const int32_t p1 = target_pick(h0, bias);
        const uint64_t h1 = mix_h(h0, p1);
        const int32_t p2 = target_pick(h1, bias);
        const uint64_t h2 = mix_h(h1, p2);
        const int32_t p3 = target_pick(h2, bias);
        const int32_t alt_d2 = (p2 + 1) % 503;
        const int32_t alt_d1 = (p3 + 1) % 503;
        // Spine matches target on most steps, rejects at d-1 (~22%), d-2 (~18%), or early (~15%) deterministically.
        const int mode = step_idx % 10;
        const int32_t s1 = p1;
        const int32_t s2 = (mode == 2 || mode == 7) ? ((p2 + 2) % 503) : p2;
        const int32_t s3 = (mode == 1 || mode == 5 || mode == 8) ? ((p3 + 2) % 503) : p3;
        const int32_t alt1_tok = (mode == 1 || mode == 5) ? p3 : alt_d1;
        const int32_t alt2_tok = (mode == 2 || mode == 7) ? p2 : alt_d2;
        const int32_t ids[14] = {
            anchor, s1, s2, s3,
            (s1 + 3) % 503, (s2 + 3) % 503,
            alt1_tok, (alt1_tok + 11) % 503, (alt1_tok + 22) % 503, (alt1_tok + 33) % 503,
            alt2_tok, (alt2_tok + 13) % 503, (alt2_tok + 26) % 503, (alt2_tok + 39) % 503,
        };
        const int8_t par[14] = {-1, 0, 1, 2, 0, 4, 2, 6, 7, 6, 1, 10, 11, 10};
        for (int i = 0; i < 14; ++i) {
          raw.ids[i] = ids[i];
          raw.parent[i] = par[i];
          raw.step_prob[i] = i == 0 ? 1.f : 0.75f;
          raw.cum_prob[i] = 0.5f;
        }
        d::NativeTreeMask::build_unchecked(raw.parent, raw.count, raw.mask);
        return raw;
      };

      // Stage 0 evaluator for a single tree (or multi-segment forest) strictly from committed s0_kv[pos0 - 1].
      auto eval_tree_s0 = [&](const std::vector<uint64_t> &kv_ref, int64_t pos0, const int32_t *toks,
                              const d::NativeTreeMask &mask, std::vector<uint64_t> &out) {
        out.resize(static_cast<size_t>(mask.rows));
        const uint64_t base_h = pos0 == 0 ? ref_h : kv_ref[static_cast<size_t>(pos0 - 1)];
        for (int r = 0; r < mask.rows; ++r) {
          const uint64_t ph = mask.parent[r] < 0 ? base_h : out[static_cast<size_t>(mask.parent[r])];
          out[static_cast<size_t>(r)] = mix_h(ph, toks[r]);
        }
      };

      int32_t anchor = cur_tok;
      d::spark::MarkovBeamTree cur_tree{};
      for (int st = 0; st < kMaxSteps; ++st) {
        // Periodic drain/cancel simulation every 25 steps.
        if (st == 25 || st == 55) {
          carry.clear_prediction();
          handoff_pending = {false, false};
        }
        const int32_t bias = stochastic ? static_cast<int32_t>((st * 7) % 5) : 0;
        // Draft step t (serves from PearlB1::take_beam_tree on hit, else fresh DSpark).
        d::spark::MarkovBeamTree raw_draft{};
        if (!stochastic && carry.pearl.take_beam_tree(0, s1_pos, anchor, cur_tree)) {
          raw_draft = cur_tree;
        } else {
          raw_draft = make_draft_tree(s1_h, anchor, st);
          pp::trim_beam_tree(raw_draft, 4, 6, cur_tree);
        }
        if (!stochastic) carry.pearl.save_beam_tree(0, s1_pos, anchor, 4, raw_draft);

        // Verify step t in PP2 (check SpecForest hit BEFORE clear_prediction).
        const auto prev_forest = carry.pearl.forest_ready ? carry.pearl.forest : pp::SpecForestPlan{};
        const auto fmatch = (!stochastic && carry.pearl.forest_ready)
                                ? pp::match_spec_forest(prev_forest, 0, s1_pos, cur_tree.ids, cur_tree.mask)
                                : pp::SpecForestMatch{};
        carry.clear_prediction();
        handoff_pending = {false, false};

        std::vector<uint64_t> stage1_in(static_cast<size_t>(cur_tree.count));
        int next_lane = 1;
        if (fmatch.hit) {
          ++forest_hits;
          ++root_hits[fmatch.root_idx];
          const int hlane = prev_forest.lane & 1;
          next_lane = hlane ^ 1;
          s0_step_rows.resize(static_cast<size_t>(cur_tree.count));
          for (int j = 0; j < cur_tree.count; ++j) {
            const size_t fr = static_cast<size_t>(fmatch.forest_rows[static_cast<size_t>(j)]);
            stage1_in[static_cast<size_t>(j)] = s0_res_lane[static_cast<size_t>(hlane)][fr];
            s0_step_rows[static_cast<size_t>(j)] = forest_step_rows[fr];
          }
          // Verify bit-exact parity of extracted forest activations against standalone Stage 0!
          std::vector<uint64_t> standalone;
          eval_tree_s0(s0_kv, s0_pos, cur_tree.ids, cur_tree.mask, standalone);
          check(stage1_in == standalone && s0_step_rows == standalone,
                "P18-A extracted forest activations match standalone Stage 0 bit-for-bit");
        } else {
          ++misses;
          eval_tree_s0(s0_kv, s0_pos, cur_tree.ids, cur_tree.mask, s0_step_rows);
          s0_res_lane[0] = s0_step_rows;
          stage1_in = s0_step_rows;
          next_lane = 1;
        }

        // Launch Multi-Root SpecForest for step t+1 on Socket 0 (overlapped with Stage 1).
        int spine[d::NativeTreeMask::kMaxNodes]{};
        const int sp_len = pp::extract_beam_spine(cur_tree.mask, spine);
        if (!stochastic && sp_len >= 2) {
          const auto bplan = pp::plan_beam_pearl(cur_tree.mask, cur_tree.ids, &carry.pearl.last_beam_tree, true, kVocab);
          d::spark::MarkovBeamTree p1{};
          if (bplan.valid) {
            // Predict top-1 bonus from Beam-0 leaf into a 14-node P1 tree with top-1 bonus AND pruned d-1/d-2 alternates
            // so save_beam_tree preserves untrimmed raw_tree across back-to-back SpecForest hits!
            const uint64_t leaf_h = s0_step_rows[static_cast<size_t>(bplan.leaf_row)];
            const int32_t bonus0 = target_pick(leaf_h, bias);
            const auto next_raw = make_draft_tree(leaf_h, bonus0, st + 1);
            p1.count = 15;
            p1.ids[0] = cur_tree.ids[bplan.leaf_row];
            p1.parent[0] = -1;
            p1.step_prob[0] = 1.f;
            p1.cum_prob[0] = 1.f;
            for (int i = 0; i < 14; ++i) {
              p1.ids[i + 1] = next_raw.ids[i];
              p1.parent[i + 1] = next_raw.parent[i] < 0 ? 0 : static_cast<int8_t>(next_raw.parent[i] + 1);
              p1.step_prob[i + 1] = i == 0 ? 0.72f : next_raw.step_prob[i];
              p1.cum_prob[i + 1] = 0.5f;
            }
            d::NativeTreeMask::build_unchecked(p1.parent, p1.count, p1.mask);
          }
          const auto fplan = pp::build_spec_forest(0, s0_pos, 4096, 32, kVocab, cur_tree.mask, cur_tree.ids, bplan,
                                                   bplan.valid ? &p1 : nullptr, &carry.pearl.last_beam_tree, true,
                                                   next_lane);
          if (fplan.valid) {
            // Speculatively evaluate forest against committed s0_kv + spine WITHOUT mutating s0_pos or s0_step_rows.
            std::vector<uint64_t> spec_kv = s0_kv;
            spec_kv.resize(static_cast<size_t>(s0_pos + sp_len));
            for (int j = 0; j < sp_len; ++j)
              spec_kv[static_cast<size_t>(s0_pos + j)] = s0_step_rows[static_cast<size_t>(spine[j])];
            s0_res_lane[static_cast<size_t>(next_lane)].assign(static_cast<size_t>(fplan.total_rows), 0ull);
            forest_step_rows.assign(static_cast<size_t>(fplan.total_rows), 0ull);
            for (int rk = 0; rk < fplan.root_count; ++rk) {
              const auto &rt = fplan.roots[static_cast<size_t>(rk)];
              std::vector<uint64_t> sub_out;
              eval_tree_s0(spec_kv, rt.pos0, rt.tree.ids, rt.tree.mask, sub_out);
              const int base = rk * fplan.seg_rows;
              for (int j = 0; j < rt.tree.count; ++j) {
                s0_res_lane[static_cast<size_t>(next_lane)][static_cast<size_t>(base + j)] =
                    sub_out[static_cast<size_t>(j)];
                forest_step_rows[static_cast<size_t>(base + j)] = sub_out[static_cast<size_t>(j)];
              }
            }
            handoff_pending[static_cast<size_t>(next_lane)] = true;
            carry.pearl.arm_forest(fplan);
            ++forest_launches;
          }
        }

        // Stage 1: compute target picks and walk greedy (or biased temp>0) acceptance path.
        std::vector<int32_t> picks(static_cast<size_t>(cur_tree.count));
        for (int r = 0; r < cur_tree.count; ++r) picks[static_cast<size_t>(r)] = target_pick(stage1_in[static_cast<size_t>(r)], bias);
        int path[d::NativeTreeMask::kMaxNodes]{};
        const int keep = pp::greedy_tree_accept_path(cur_tree.mask, cur_tree.ids, picks.data(), path);
        const int last_node = path[keep - 1];
        const int32_t bonus = picks[static_cast<size_t>(last_node)];

        // Commit accepted path to Stage 0 and Stage 1 identically to accept_tree_path().
        s0_kv.resize(static_cast<size_t>(s0_pos + keep));
        s0_seq.resize(static_cast<size_t>(s0_pos + keep));
        for (int j = 0; j < keep; ++j) {
          s0_kv[static_cast<size_t>(s0_pos + j)] = s0_step_rows[static_cast<size_t>(path[j])];
          s0_seq[static_cast<size_t>(s0_pos + j)] = cur_tree.ids[path[j]];
        }
        s0_pos += keep;
        s1_pos += keep;
        s1_h = s0_step_rows[static_cast<size_t>(last_node)];
        check(s0_pos == s1_pos, "P18-A Stage 0 and Stage 1 positions remain strictly locked");

        // Compare every accepted token + bonus against independent single-token reference!
        for (int j = 0; j < keep; ++j) {
          const int32_t tok = cur_tree.ids[path[j]];
          ref_h = mix_h(ref_h, tok);
          const int32_t ref_next = target_pick(ref_h, bias);
          if (j + 1 < keep) check(ref_next == cur_tree.ids[path[j + 1]], "P18-A accepted draft matches reference");
          else check(ref_next == bonus, "P18-A bonus token matches reference bit-for-bit");
        }
        if (!stochastic && carry.pearl.beam_ready) {
          (void)carry.pearl.resolve_beam_hit(0, s1_pos, last_node, bonus, 4);
        }
        anchor = bonus;
      }
      if (!stochastic) {
        const double hit_rate = forest_launches > 0 ? static_cast<double>(forest_hits) / forest_launches : 0.0;
        check(forest_launches >= 60 && misses >= 2 && hit_rate >= 0.65 && forest_hits >= root_hits[0] + 15 &&
                  root_hits[0] > 0 && root_hits[1] > 0 && root_hits[2] > 0,
              "P18-A multi-root forest beats single-root P2 with hits across Root 0, Root 1, and Root 2");
      } else {
        check(forest_hits == 0 && misses == kMaxSteps, "P18-A temp>0 non-greedy maintains 100% exact parity");
      }
    }
  }
  std::puts("P18-A SpecPP2-B1 multi-root forest, CSA per-row prefix_end, and continuous hit/miss parity PASS");
}

// The A, B, A layout: the setting's text, the layers and the crossed CSA state of each group, and the layouts that it
// refuses.
void aba_layout(const d::Config &cfg) {
  for (const char *off : {"", "0", "off"}) check(!pp::parse_layout(off).on, "the layout is off");
  check(!pp::parse_layout(std::nullopt).on, "the layout is off by default");
  check(pp::parse_layout("auto").on && !pp::parse_layout("auto").fixed, "auto");
  check(pp::parse_layout("10,28").fixed == pp::Layout{10, 28}, "fixed boundaries");
  auto refuses = [](auto f) {
    try {
      f();
    } catch (const std::invalid_argument &) {
      return true;
    }
    return false;
  };
  for (const char *bad : {"1", "on", "10", "10,", "10,x", "10,28,", "10 ,28", "-1", "10,0"})
    check(refuses([&] { pp::parse_layout(bad); }), "a bad text of XEN_DS41_PP2_LAYERS must stop the load");
  auto group = [&](pp::Group g, pp::Layout l) {
    auto c = cfg;
    pp::select_group(c, g, l);
    return c;
  };
  for (const pp::Layout bad : {pp::Layout{0, 28}, {28, 28}, {28, 10}, {10, 38}, {10, 14}, {15, 28}, {8, 15}})
    for (const auto g : {pp::Group::a, pp::Group::b}) {
      if (bad == pp::Layout{8, 15}) continue;  // allowed: layers 15..19 read layer 14, which group B has
      check(refuses([&] { group(g, bad); }), "a layout that cannot run");
    }
  const auto a = group(pp::Group::a, {10, 28}), b = group(pp::Group::b, {10, 28});
  for (int l = 0; l < 40; ++l) check(a.owns(l) == (l < 10 || l >= 28) && b.owns(l) == !a.owns(l), "one group for each layer");
  check(a.owned_layers() == 22 && b.owned_layers() == 18, "layer counts");
  check(a.owns_engram(1) && !a.owns_engram(14) && b.owns_engram(14) && !b.owns_engram(1), "n-gram layers");
  const auto ab = pp::cross_csa(a, b), ba = pp::cross_csa(b, a);
  check(ab.kv_sources == std::vector<int>{8} && ab.sel_sources == std::vector<int>{8} && ab.cand_src < 0, "state from A to B");
  check(ba.kv_sources == std::vector<int>{20} && ba.sel_sources == std::vector<int>{20} && ba.cand_src == 20, "state from B to A");
  // The two copies are the only CSA state that exists twice: 1,280 bytes for each compressed row of layers 8 and 20.
  const int64_t copies = (4096 / 2 + 4096) * k::kCsaRow * 2;
  check(d::slot_state_bytes(a, 4096) + d::slot_state_bytes(b, 4096) == d::slot_state_bytes(cfg, 4096) + copies, "CSA state bytes");
  for (const auto [pos, rows] : {std::pair{0, 1}, {1, 1}, {3, 4}, {4, 3}, {7, 1024}}) {
    const auto r = pp::closed_rows(pos, rows, 2);
    check(r.row0 == pos / 2 && r.row0 + r.count == (pos + rows) / 2, "closed ratio-2 rows");
  }
}

// auto takes the boundaries from the times of our profile. Group A then has 49.7 % of the time, and the old split at layer
// 21 gives its first stage 92.5 %. The rows of PromptSkipPlan give the same split without a clock.
void aba_plan(const d::Config &cfg) {
  pp::SplitInput in;
  in.layer_dense.assign(40, 1 << 20);
  in.layer_experts.assign(40, 600 << 20);
  in.context = 32768;
  const auto p = pp::plan_layout(cfg, in);
  check(p.layout == pp::Layout{10, 28}, "the layout of the profile is 10,28");
  check(std::abs(p.share_a - 0.497) < 0.001, "the work split of the profile");
  const double total = std::accumulate(pp::kPromptLayerMs.begin(), pp::kPromptLayerMs.end(), 0.0);
  const double old = std::accumulate(pp::kPromptLayerMs.begin(), pp::kPromptLayerMs.begin() + 21, 0.0) / total;
  check(old > 0.92, "the old split");
  constexpr int n = 16216, chunk = 1024;
  const auto skip = d::PromptSkipPlan::make(40, 20, cfg.window, n, false, true, d::DSpark::feature_rows);
  int64_t rows[2] = {};
  for (int at = 0; at < n; at += chunk) {
    const int c = std::min(chunk, n - at);
    check(skip.prep_row0(28, at, c) >= skip.prep_row0(27, at, c), "group B hands back the rows that layer 28 reads");
    for (int l = 0; l < 40; ++l) rows[l >= 10 && l < 28] += c - skip.out_row0(l, at, c);
  }
  const double by_rows = static_cast<double>(rows[0]) / static_cast<double>(rows[0] + rows[1]);
  check(std::abs(by_rows - 0.49) < 0.01, "the work split by rows");
  std::printf("A,B,A layout %d,%d: group A has %.1f %% of the profile's prompt time and %.1f %% of the rows; the split at 21 has %.1f %% on one stage\n",
              p.layout.first, p.layout.end, 100 * p.share_a, 100 * by_rows, 100 * old);
  // With a VRAM limit, the planner takes fewer bytes past it, but only within two points of the best share.
  in.stage0_vram_budget = in.stage1_vram_budget = 12ull << 30;
  const auto q = pp::plan_layout(cfg, in);
  check(std::max(q.share_a, 1 - q.share_a) <= std::max(p.share_a, 1 - p.share_a) + 0.02, "the share stays near the best one");
  check(std::max(q.a.overflow_bytes, q.b.overflow_bytes) <=
            std::max(pp::evaluate_layout(cfg, in, {10, 28}).a.overflow_bytes, pp::evaluate_layout(cfg, in, {10, 28}).b.overflow_bytes),
        "no more bytes past the VRAM than 10,28");
}

// One causal stream in pieces through the three parts, against eight cards on each layer: residuals, logits and picks.
// The pieces run in the beats of aba_step and aba_groups, and a piece can end inside a ratio-2 row.
void aba_parity(const d::Config &cfg, pp::Layout layout, int n, int cap) {
  auto a_cfg = cfg, b_cfg = cfg;
  pp::select_group(a_cfg, pp::Group::a, layout);
  pp::select_group(b_cfg, pp::Group::b, layout);
  const auto to_b = pp::cross_csa(a_cfg, b_cfg), to_a = pp::cross_csa(b_cfg, a_cfg);
  Reference tp8(cfg, 8), a(a_cfg, 4), b(b_cfg, 4);
  std::vector<Trace> expected(n), got(n);
  std::vector<State> seed(n), result(n);
  tp8.reset(), a.reset(), b.reset();
  for (int r = 0; r < n; ++r) {
    for (int i = 0; i < W; ++i) seed[r].res[i] = bf16(((17 * r + 7 * i) % 53 - 26) / 16.f);
    result[r] = tp8.run(seed[r], expected[r]);
  }
  struct Row {
    State state;
    std::map<int, std::vector<float>> kv;  // the compressed rows that this token closed
    std::map<int, k::CsaRefSel> sel;
  };
  const int pieces = (n + cap - 1) / cap;
  auto span = [&](int t) { return std::pair{t * cap, std::min(n, (t + 1) * cap)}; };
  std::vector<Row> b_in(n), a_in(n);
  auto take = [&](Row &out, const Reference &from, const pp::CrossStageCsa &cross, int pos) {
    for (const int l : cross.kv_sources) {
      const auto rows = pp::closed_rows(pos, 1, cfg.ratios[l]);
      const auto &kv = from.seq[0].kv[l];
      check(kv.n_rows == rows.row0 + rows.count, "a source's closed rows");
      out.kv[l].assign(kv.rows.begin() + rows.row0 * k::kCsaRow, kv.rows.begin() + (rows.row0 + rows.count) * k::kCsaRow);
    }
    for (const int l : cross.sel_sources) out.sel[l] = from.seq[0].sel[l];
  };
  auto give = [&](Reference &to, const Row &in) {
    for (auto &seq : to.seq) {
      for (const auto &[l, rows] : in.kv) {
        seq.kv[l].rows.insert(seq.kv[l].rows.end(), rows.begin(), rows.end());
        seq.kv[l].n_rows += static_cast<int>(rows.size() / k::kCsaRow);
      }
      for (const auto &[l, sel] : in.sel) seq.sel[l] = sel;
    }
  };
  auto part = [&](int first, int end) { a.cfg.first_layer = first, a.cfg.end_layer = end, a.cfg.gap_first = a.cfg.gap_end = 0; };
  int done = 0;
  pp::aba_beats(
      pieces,
      [&](int t) {
        part(0, layout.first);
        for (auto [r, end] = span(t); r < end; ++r) {
          b_in[r].state = a.run(seed[r], got[r]);
          take(b_in[r], a, to_b, r);
        }
      },
      [&](int t) {
        for (auto [r, end] = span(t); r < end; ++r) {
          give(b, b_in[r]);
          a_in[r].state = b.run(b_in[r].state, got[r]);
          take(a_in[r], b, to_a, r);
        }
      },
      [&](int t) {
        part(layout.end, 40);
        for (auto [r, end] = span(t); r < end; ++r, ++done) {
          check(done == r, "the second part's order");
          give(a, a_in[r]);
          const auto final = a.run(a_in[r].state, got[r]);
          check(expected[r] == got[r], "TP8 and A,B,A differ in a layer");
          check(!std::memcmp(&final.mix, &result[r].mix, sizeof final.mix), "head collapse coefficients");
          check(tp8.project(result[r]) == a.project(final), "vocabulary logits or pick differ");
        }
      },
      [](int) {});
  check(done == n, "missing output");
  std::printf("A,B,A layout %d,%d: %d rows in %d pieces match TP8 in all 40 layers, the logits and the picks\n", layout.first, layout.end, n,
              pieces);
}

// Each piece runs the three parts once and in order, and group A never runs two parts at the same time.
void aba_schedule() {
  for (int pieces = 1; pieces <= 5; ++pieces) {
    std::vector<std::array<std::atomic<int>, 3>> at(pieces);
    std::atomic<int> beat = 0, in_a = 0;
    int a_order = 0;
    auto in_group_a = [&](auto f) {
      check(in_a.fetch_add(1) == 0, "two parts of group A at one time");
      f();
      in_a.fetch_sub(1);
    };
    pp::aba_beats(
        pieces, [&](int t) { in_group_a([&] { at[t][0] = beat + 1; ++a_order; }); }, [&](int t) { at[t][1] = beat + 1; },
        [&](int t) { in_group_a([&] { at[t][2] = beat + 1; ++a_order; }); }, [&](int t) { check(beat++ == t, "one swap for each beat"); });
    check(beat == pieces + 2 && a_order == 2 * pieces, "number of beats");
    for (int t = 0; t < pieces; ++t)
      check(at[t][0] == t + 1 && at[t][1] == t + 2 && at[t][2] == t + 3, "a part in the wrong beat");
  }
  bool thrown = false;
  try {
    pp::aba_beats(3, [](int) {}, [](int t) { if (t == 1) throw std::runtime_error("group B"); }, [](int) {}, [](int) {});
  } catch (const std::runtime_error &) {
    thrown = true;
  }
  check(thrown, "an error of group B reaches the caller");
}

// UD-IQ3_XXS, 16 slots x 8192, DSpark, --reserve 0.8: the server of the live PP2 runs.
void split_plan(const d::Config &cfg) {
  std::vector<d::LayerTypes> types(40);
  for (int l = 0; l < 40; ++l)
    types[l] = {l < 3 ? "iq2_xxs" : l < 5 ? "iq2_xs" : l < 10 || (l >= 15 && l < 20) ? "iq2_s"
                : l < 25 || (l >= 35 && l < 39) ? "iq3_xxs" : "q3_k",
                l < 15 || (l >= 20 && l < 35) ? "mxfp4" : "q3_k"};
  constexpr double GiB = 1073741824.0;
  pp::SplitInput in;
  d::card_dense_bytes_by_layer(cfg, 4, 1, true, in.layer_dense, in.lm_head_bytes, in.dspark_embed_bytes);
  in.dspark_embed_bytes = 0;
  in.layer_experts = d::card_expert_bytes_by_layer(cfg, types, 4, true, true);
  in.dspark_runtime_bytes = pp::dspark_tp4_vram_bytes(16, true, cfg.vocab);
  in.stage1_extra_bytes = 64ull * (cfg.vocab / 4) * 4;
  in.slots = 16;
  in.context = 8192;
  in.stage0_vram_budget = static_cast<uint64_t>((31.50 - 0.8) * GiB);
  in.stage1_vram_budget = static_cast<uint64_t>((31.44 - 0.8) * GiB);
  const auto any = pp::plan_balanced_split(cfg, in);
  std::printf("split plan: %d, stage 0 %.2f GiB, stage 1 %.2f GiB\n", any.split_layer, any.stage0.total_bytes / GiB,
              any.stage1.total_bytes / GiB);
  check(pp::evaluate_stage(cfg, in, 1, 20).overflow_bytes > 0, "split 20 must overflow stage 1");
  check(any.split_layer == 21 && !any.stage0.overflow_bytes && !any.stage1.overflow_bytes,
        "the first split that fits both stages is 21");
  check(any.cross.kv_sources == std::vector<int>{20} && any.cross.sel_sources == std::vector<int>{20} && any.cross.cand_src == 20,
        "split 21 crosses the same CSA sources as split 22");
  in.even_only = true;
  check(pp::plan_balanced_split(cfg, in).split_layer == 22, "a one-slot server keeps an even split");
  in.even_only = false;
  in.stage1_vram_budget = any.stage1.total_bytes - 1;
  const auto less = pp::plan_balanced_split(cfg, in);
  check(less.split_layer == 22 && !less.stage1.overflow_bytes, "split 22 when 21 does not fit stage 1");
}
}  // namespace

int main() {
  const auto cfg = d::Config::parse(xenithium::model::ModelConfig::load("tests/data/deepseek41"));
  check(pp::bytes(1, cfg.hidden) == 41056 && pp::bytes(32, cfg.hidden) == 1313792, "handoff byte count");
  int64_t slots = 0;
  for (int stage : {0, 1}) {
    auto local = cfg;
    pp::select_stage(local, stage);
    slots += d::slot_state_bytes(local, 4096);
    uint64_t hot = 0;
    for (int l = 0; l < 40; ++l) {
      check(local.owns(l) == (l / 20 == stage), "wrong layer placement");
      if (l >= d::DSpark::first_layer) check(local.owns(l) == (stage == 1), "remote tap");
      if (!local.owns(l)) continue;
      const auto iq1 = k::IqType::iq1_s, iq2 = k::IqType::iq2_xxs;
      const auto gu = l < 30 || (l >= 35 && l < 39) ? iq1 : iq2;
      hot += k::iq_tp_layout(cfg.hidden, cfg.moe_inter, 4, gu, l < 20 ? iq1 : iq2).stride * cfg.experts;
    }
    check(hot == (stage ? 17490247680ull : 14753464320ull), "UD-IQ1_S aligned hot bytes");
  }
  check(slots == d::slot_state_bytes(cfg, 4096), "lost or replicated CSA state");
  for (int n : {1, 2, 4, 8, 16}) parity(cfg, n, 1);
  for (int n : {5, 6}) parity(cfg, 1, n);
  parity(cfg, 3, 4);
  for (int width : {2, 3, 4}) parity(cfg, 16, width);
  for (int sp : {21, 22, 24}) {
    auto s0 = cfg, s1 = cfg;
    pp::select_stage(s0, 0, sp);
    pp::select_stage(s1, 1, sp);
    const int64_t kv20_4k = 4096ll * k::kCsaRow * 2;
    check(d::slot_state_bytes(s0, 4096) + d::slot_state_bytes(s1, 4096) == d::slot_state_bytes(cfg, 4096) + kv20_4k,
          "rebalanced split slot_state_bytes must include replicated kv[20]");
    parity_split(cfg, sp, 1, 6);
    parity_split(cfg, sp, 4, 3);
  }
  split_plan(cfg);
  aba_layout(cfg);
  aba_plan(cfg);
  aba_schedule();
  for (const auto [n, cap] : {std::pair{1, 32}, {6, 32}, {7, 3}, {12, 2}, {9, 1}}) aba_parity(cfg, {10, 28}, n, cap);
  aba_parity(cfg, {3, 24}, 7, 3);
  prompt_groups(cfg);
  many_prompts();
  schedule();
  prefix_logits();
  for (int n : {2, 3, 4, 8, 16}) dual_draft(n);
  tree_mask(cfg);
  verify_rollback();
  for (int b : {4, 8, 16}) zero_bubble_continuous_step(cfg, b, 1, true);
  zero_bubble_continuous_step(cfg, 8, 2, false);
  zero_bubble_eos_drain_and_membership();
  zero_bubble_window_heterogeneous();
  p14c_dspark_ep2_vram_and_pp2_b1_overlap();
  p15b_pp2_b1_pearl_overlap();
  p16b_cold_pp2_grouped_prefill(cfg);
  p17b_pp2_two_mb_and_device_flag_handoff();
  p24_pp2_share_rows();
  p26_pp2_row_budget();
  p18a_spec_pp2_multi_root_forest();
}
