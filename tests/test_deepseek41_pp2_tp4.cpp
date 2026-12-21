// CPU reference with the Flash layer map, 64 heads, 512-wide latents and 2304-wide IQ down rows.
// Shrink the hidden and low-rank projections. Use dyadic weights for exact TP sums on this fixture.
#include "../src/arch/deepseek41/pp2_tp4.hpp"
#include "../src/arch/deepseek41/step_graph.hpp"
#include "xenithium/arch/deepseek41/dspark.hpp"
#include "xenithium/kernels/moe/moe_iq.hpp"
#include "xenithium/kernels/tile/inkling2.hpp"
#include "xenithium/model/config.hpp"

#include <bit>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>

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
  prompt_groups(cfg);
  schedule();
  prefix_logits();
  for (int n : {2, 3, 4, 8, 16}) dual_draft(n);
  tree_mask(cfg);
  verify_rollback();
}
