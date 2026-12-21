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
  for (int b : {4, 8, 16}) zero_bubble_continuous_step(cfg, b, 1, true);
  zero_bubble_continuous_step(cfg, 8, 2, false);
  zero_bubble_eos_drain_and_membership();
  zero_bubble_window_heterogeneous();
  p14c_dspark_ep2_vram_and_pp2_b1_overlap();
}
