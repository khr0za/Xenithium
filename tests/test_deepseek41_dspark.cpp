// The 1017 GGUF v3 header, with tokenizer lists, chat template and attribution
// metadata removed. All 78 tensor descriptors are original. No model weights.
// A sparse file exercises the actual loader, three layers and Markov recurrence.
#include "xenithium/arch/deepseek41/dspark.hpp"
#include "xenithium/model/gguf.hpp"
#include "../src/arch/deepseek41/dspark_gpu_linear.hpp"
#include "../src/arch/deepseek41/dspark_attention.hpp"
#include "../src/arch/deepseek41/dspark_batch.hpp"
#include "../src/arch/deepseek41/dspark_gpu_markov.hpp"
#include "../src/arch/deepseek41/dspark_schedule.hpp"
#include "../src/arch/deepseek41/dspark_weights.hpp"
#include "../src/arch/deepseek41/step_graph.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <numeric>
#include <random>
#include <stdexcept>
#include <utility>
#include <unistd.h>

using xenithium::arch::deepseek41::DSpark;

// Replay the device ring addressing and FP32 reductions against the
// reference's contiguous, chronological keys and FP64 accumulators.
static void check_attention() {
  using xenithium::arch::deepseek41::spark::Position;
  using xenithium::arch::deepseek41::spark::attention_ref;
  constexpr int D = 512, W = DSpark::window;
  float error = 0;
  for (int batch : {1, 4, 8, 16}) {
    const int depth = batch == 1 ? 5 : batch == 4 ? 4 : batch == 8 ? 3 : 2;
    DSpark::Block cache(batch * W), draft(batch * depth);
    std::vector<Position> positions;
    for (int i = 0; i < batch; ++i) {
      const int end = i == 1 ? 0 : i == 2 ? 7 : 16384 + 37 * i;
      const int slot = batch - 1 - i;
      positions.push_back({slot, end});
      for (int t = std::max(0, end - W); t < end + depth; ++t) {
        DSpark::Row key(D);
        for (int j = 0; j < D; ++j) key[j] = float((j * 7 + t * 5 + i * 3) % 53 - 26) / 32;
        if (t < end) cache[slot * W + t % W] = std::move(key);
        else draft[i * depth + t - end] = std::move(key);
      }
    }
    for (int r = 0; r < batch * depth; ++r) {
      const auto p = positions[r / depth];
      DSpark::Block keys;
      for (int t = std::max(0, p.pos - W); t < p.pos; ++t) keys.push_back(cache[p.slot * W + t % W]);
      for (int j = 0; j < depth; ++j) keys.push_back(draft[r / depth * depth + j]);
      DSpark::Row q(D);
      for (int j = 0; j < D; ++j) q[j] = float((j * 11 + 3 * r) % 29 - 14) / 16;
      const float sink = r % 3 ? -1.f : 3.f;
      auto ref = q;
      // Position zero isolates the attention from the separate RoPE passes.
      attention_ref(ref, keys, {sink}, 0);
      auto value = [&](int t) -> const DSpark::Row & {
        return t < p.history() ? cache.at(p.past(t)) : draft.at(r / depth * depth + t - p.history());
      };
      std::vector<float> weights(p.history() + depth);
      float peak = sink;
      for (int t = 0; t < int(weights.size()); ++t) {
        float acc[64]{};
        for (int j = 0; j < D; ++j) acc[j % 64] += q[j] * value(t).at(j);
        weights[t] = std::accumulate(acc, acc + 64, 0.f) / std::sqrt(float(D));
        peak = std::max(peak, weights[t]);
      }
      float den = std::exp(sink - peak);
      for (auto &w : weights) den += (w = std::exp(w - peak));
      DSpark::Row out(D);
      for (int t = 0; t < int(weights.size()); ++t)
        for (int j = 0; j < D; ++j) out[j] += value(t)[j] * (weights[t] / den);
      for (int j = 0; j < D; ++j) {
        const float diff = std::abs(out[j] - ref[j]);
        if (!(diff < 1e-5f)) throw std::runtime_error("DSpark ring attention mismatch");
        error = std::max(error, diff);
      }
    }
  }
  std::cout << "DSpark host ring attention B=1,4,8,16 max_abs_diff=" << error << '\n';
}

static void check_markov_batch() {
  namespace k = xenithium::kernels;
  using namespace xenithium::arch::deepseek41::spark;
  namespace d = xenithium::arch::deepseek41;
  constexpr int n = 32, width = 256;
  std::vector<uint16_t> w1(n * width), w2(n * width);
  for (int i = 0; i < n * width; ++i) {
    w1[i] = k::bf16_bits(float((i * 3 + i / 7) % 17 - 8) / 8);
    w2[i] = k::bf16_bits(float((i * 5 + i / 11) % 23 - 11) / 16);
  }
  std::vector<int8_t> packed;
  std::vector<float> scale;
  quantize_pack_markov_w2(w2.data(), n, packed, scale);
  auto replay = [&](const std::vector<int> &slots, int depth) {
    const int batch = int(slots.size());
    std::vector<int32_t> inputs(batch * depth, DSpark::mask), tokens(batch * depth, -1);
    std::vector<int32_t> prev(batch);
    for (int s = 0; s < batch; ++s) inputs[s * depth] = prev[s] = slots[s] * 2 + 1;
    for (int step = 0; step < depth; ++step) {
      const int M = batch >= 5 ? 8 : batch >= 2 ? 4 : 1;
      for (int s = batch; s % M; ++s)
        if (markov_row(s, batch, depth, step) != (batch - 1) * depth + step)
          throw std::runtime_error("Markov tile padding crossed slot boundary");
      for (int s = 0; s < batch; ++s) {
        const int row = markov_row(s, batch, depth, step);
        const int id = markov_previous(row, step, inputs.data(), tokens.data());
        if (id != prev[s]) throw std::runtime_error("Markov latent crossed slot boundary");
        float x[width];
        for (int j = 0; j < width; ++j) x[j] = k::bf16_value(w1[id * width + j]);
        std::vector<int8_t> raw_codes(n * width);
        std::vector<float> raw_scale(n);
        k::quantize_i8_rows(w2.data(), n, width, raw_codes.data(), raw_scale.data());
        double reference[n];
        k::dense_ref_i8(x, raw_codes.data(), raw_scale.data(), 1, n, width, reference);
        uint64_t keys[n];
        int order[n];
        for (int i = 0; i < n; ++i) {
          float dot = 0;
          for (int j = 0; j < width; ++j) {
            const int c = j / 16, p = (j % 16) / 2, e = j & 1;
            const size_t off = markov_i8_tile(i / 16) + static_cast<size_t>((c * 8 + p) * 32 + (i % 16) * 2 + e);
            dot += x[j] * static_cast<float>(packed[off]);
          }
          const float score = dot * scale[i];
          if (std::abs(score - float(reference[i])) > 1e-4f)
            throw std::runtime_error("Markov W2 INT8 VNNI dot mismatch");
          const float logit = float((slots[s] * depth + step + i) % 7) / 8;
          reference[i] += logit;
          keys[i] = markov_key(score + logit, i);
          order[i] = i;
        }
        std::partial_sort(keys, keys + 2, keys + n, std::greater<>());
        std::stable_sort(order, order + n, [&](int a, int b) { return reference[a] > reference[b]; });
        for (int j = 0; j < 2; ++j)
          if (markov_token(uint32_t(keys[j])) != order[j]) throw std::runtime_error("Markov top two mismatch");
        tokens[row] = markov_token(uint32_t(keys[0]));
        prev[s] = order[0];
      }
    }
  };
  // PP2 gives the drafter a single TP4 fabric on socket one. TP8 can
  // split requests between two independent heads, each with 32 rows.
  const int shuffled[] = {0, 3, 6, 9, 12, 15, 2, 5, 8, 11, 14, 1, 4, 7, 10, 13};
  for (bool split : {false, true}) {
    for (int batch : {1, 4, 8, 16}) {
      for (int depth = 1; depth <= DSpark::max_depth; ++depth) {
        int begin = 0;
        while (begin < batch) {
          const int count = d::draft_span(split, shuffled + begin, batch - begin, 32 / depth);
          if (count < 1 || count > batch - begin) throw std::runtime_error("invalid DSpark draft span");
          std::vector<int> local[2];
          for (int i = begin; i < begin + count; ++i) {
            const int slot = shuffled[i], socket = d::draft_socket(split, slot);
            if (socket != int(split && slot % 2 == 0)) throw std::runtime_error("DSpark wrong TP4 group");
            local[socket].push_back(slot);
          }
          for (const auto &slots : local) {
            if (slots.size() * depth > 32) throw std::runtime_error("DSpark head overflow");
            if (!slots.empty()) replay(slots, depth);
          }
          begin += count;
        }
      }
    }
  }
  static_assert(static_cast<size_t>(DSpark::vocab / 4) * markov_width == 8273920);
  std::cout << "DSpark packed INT8 Markov (8.27 MB/card) TP8 and PP2xTP4 B=1,4,8,16 depths 1-5 top two exact\n";
}

// Verify INT8 markov_w2 quantization and optional top-1024 prefilter achieve
// >= 99% top-1 and top-2 agreement with BF16 markov_w2 on realistic distributions.
static void check_markov_i8_parity() {
  namespace k = xenithium::kernels;
  using namespace xenithium::arch::deepseek41::spark;
  constexpr int vocab = 4096, trials = 200, width = markov_width;
  std::mt19937 rng(4107);
  std::normal_distribution<float> dist_w(0.f, 0.08f), dist_l(0.f, 2.2f);
  std::vector<uint16_t> w2(static_cast<size_t>(vocab) * width);
  for (auto &v : w2) v = k::bf16_bits(dist_w(rng));
  std::vector<int8_t> packed;
  std::vector<float> scale;
  quantize_pack_markov_w2(w2.data(), vocab, packed, scale);
  int top1_i8 = 0, top2_i8 = 0, top1_pf = 0, top2_pf = 0;
  std::vector<float> x(width), logits(vocab);
  std::vector<double> ref_dot(vocab);
  std::vector<int32_t> cand(markov_prefilter_max);
  for (int t = 0; t < trials; ++t) {
    for (int j = 0; j < width; ++j) x[j] = k::bf16_value(k::bf16_bits(dist_w(rng) * 3.f));
    for (int v = 0; v < vocab; ++v) logits[v] = dist_l(rng);
    // Inject peaked top candidates representative of LLM lm_head logits.
    const int p0 = int(rng() % vocab), p1 = (p0 + 137) % vocab, p2 = (p0 + 911) % vocab;
    logits[p0] += 11.f;
    logits[p1] += 10.2f;
    logits[p2] += 9.4f;
    k::dense_ref_bf16(x.data(), w2.data(), 1, vocab, width, ref_dot.data());
    uint64_t ref_best[2]{}, i8_best[2]{}, pf_best[2]{};
    auto push = [](uint64_t (&b)[2], uint64_t key) {
      if (key > b[0]) {
        b[1] = b[0];
        b[0] = key;
      } else if (key > b[1]) {
        b[1] = key;
      }
    };
    auto score_i8_tile = [&](int tile, uint64_t (&b)[2]) {
      const int8_t *tw = packed.data() + markov_i8_tile(tile);
      for (int lane = 0; lane < 16; ++lane) {
        const int v = tile * 16 + lane;
        float dot = 0.f;
        for (int c = 0; c < 16; ++c)
          for (int p = 0; p < 8; ++p) {
            const int8_t *q = tw + (c * 8 + p) * 32 + lane * 2;
            dot += x[c * 16 + 2 * p] * float(q[0]) + x[c * 16 + 2 * p + 1] * float(q[1]);
          }
        push(b, markov_key(dot * scale[v] + logits[v], uint32_t(v)));
      }
    };
    for (int v = 0; v < vocab; ++v) push(ref_best, markov_key(float(ref_dot[v]) + logits[v], uint32_t(v)));
    for (int tile = 0; tile < vocab / 16; ++tile) score_i8_tile(tile, i8_best);
    prefilter_markov_tiles_ref(logits.data(), vocab, markov_prefilter_max, cand.data());
    for (int i = 0; i < markov_prefilter_max; ++i) score_i8_tile(cand[i], pf_best);
    if (markov_token(uint32_t(i8_best[0])) == markov_token(uint32_t(ref_best[0]))) ++top1_i8;
    if (markov_token(uint32_t(i8_best[0])) == markov_token(uint32_t(ref_best[0])) &&
        markov_token(uint32_t(i8_best[1])) == markov_token(uint32_t(ref_best[1])))
      ++top2_i8;
    if (markov_token(uint32_t(pf_best[0])) == markov_token(uint32_t(ref_best[0]))) ++top1_pf;
    if (markov_token(uint32_t(pf_best[0])) == markov_token(uint32_t(ref_best[0])) &&
        markov_token(uint32_t(pf_best[1])) == markov_token(uint32_t(ref_best[1])))
      ++top2_pf;
  }
  const double r1 = 100.0 * top1_i8 / trials, r2 = 100.0 * top2_i8 / trials;
  const double p1 = 100.0 * top1_pf / trials, p2 = 100.0 * top2_pf / trials;
  if (r1 < 99.0 || r2 < 99.0 || p1 < 99.0 || p2 < 99.0)
    throw std::runtime_error("DSpark INT8 markov_w2 or top-1024 prefilter agreement below 99%");
  std::cout << "DSpark INT8 markov_w2 parity: full top1=" << r1 << "% top2=" << r2
            << "%, top-1024 prefilter top1=" << p1 << "% top2=" << p2 << "%\n";
}

static void check_markov_key() {
  using xenithium::arch::deepseek41::spark::markov_key;
  using xenithium::arch::deepseek41::spark::markov_token;
  const auto token0 = markov_key(-0.f, 0);
  if (markov_token(0) != 0 || markov_token(0xffffffffu) != 0 ||
      uint32_t(token0) != 0xfffffffeu || token0 <= markov_key(+0.f, 16160) ||
      markov_key(-2.f, 16159) <= markov_key(-2.f, 16160) ||
      markov_key(1.f, 0) >= markov_key(1.00001f, DSpark::vocab - 1))
    throw std::runtime_error("DSpark Markov FP32 ranking, cross-shard tie or mailbox sentinel");
}

// Host replay of the VNNI tile addressing. The small dyadic inputs fit
// exactly in FP16 and the FP32 reduction order does not affect the sum.
static void check_q8_tiles(int batch, int groups) {
  namespace spark = xenithium::arch::deepseek41::spark;
  namespace k = xenithium::kernels;
  namespace m = xenithium::model;
  constexpr int K = 4096, N = 32, stride = K / 32 * 34;
  std::vector<uint8_t> raw(groups * N * stride);
  for (int b = 0; b < groups * N * K / 32; ++b) {
    raw[34 * b + 1] = 0x34 + 4 * (b % 3);
    for (int j = 0; j < 32; ++j) raw[34 * b + j + 2] = uint8_t((31 * b + 11 * j) % 255 - 127);
  }
  std::vector<uint8_t> packed(raw.size());
  spark::Shard{{raw.data(), 8, groups * N, K}, 0, spark::Split::replicate, 4}.pack(packed.data(), true);
  spark::pack_q8_tiles(packed, groups * N, K);
  std::vector<float> x(batch * groups * K), out(batch * groups * N, NAN), decoded(K);
  for (size_t i = 0; i < x.size(); ++i) x[i] = float(int(i % 13) - 6) / 8;
  const int M = spark::Q8Tile::height(batch), bands = (batch + M - 1) / M;
  for (int index = 0; index < bands * groups * (N / 16); ++index) {
    const spark::Q8Tile t(index, bands, N, M);
    const auto *tile = packed.data() + (t.group * N + t.col) * stride;
    for (int r = t.row; r < std::min(t.row + M, batch); ++r) {
      const int row = r * groups + t.group;
      for (int n = 0; n < 16; ++n) {
        float sum = 0;
        for (int b = 0; b < K / 32; ++b) {
          const auto *p = tile + (b / 2) * k::i2_dpas_block_bytes(k::kI2PackQ8);
          const int scale = (b % 2 * 16 + n) * 2;
          const float d = k::i2_half_to_float(p[scale] | (p[scale + 1] << 8));
          float dot = 0;
          for (int j = 0; j < 32; ++j) {
            const int offset = 64 + ((b % 2 * 16 + j / 2) * 16 + n) * 2 + j % 2;
            dot += int8_t(p[offset]) * x[row * K + b * 32 + j];
          }
          sum += d * dot;
        }
        out[row * N + t.col + n] = sum;
      }
    }
  }
  for (int i = 0; i < groups * N; ++i) {
    m::gguf_dequant_row(m::GgmlType::q8_0, raw.data() + i * stride, decoded.data(), K);
    for (int r = 0; r < batch; ++r) {
      const float ref = std::inner_product(decoded.begin(), decoded.end(), x.data() + (r * groups + i / N) * K, 0.f);
      if (out[r * groups * N + i] != ref) throw std::runtime_error("DSpark grouped Q8 VNNI tile mismatch");
    }
  }
}

static void check_linear() {
  namespace spark = xenithium::arch::deepseek41::spark;
  namespace m = xenithium::model;
  namespace k = xenithium::kernels;
  constexpr int cols = 2304;
  uint8_t q8[cols / 32 * 34], mx[cols / 32 * 17];
  float qref[cols], mref[cols];
  for (int b = 0; b < cols / 32; ++b) {
    q8[34 * b] = 0;
    q8[34 * b + 1] = 0x34 + 4 * (b % 3);
    mx[17 * b] = 125 + b % 4;
    for (int j = 0; j < 32; ++j) q8[34 * b + j + 2] = uint8_t((31 * b + 11 * j) % 255 - 127);
    for (int j = 0; j < 16; ++j) mx[17 * b + j + 1] = uint8_t(79 * b + 13 * j);
  }
  m::gguf_dequant_row(m::GgmlType::q8_0, q8, qref, cols);
  m::gguf_dequant_row(m::GgmlType::mxfp4, mx, mref, cols);
  for (int batch : {1, 4, 5, 8, 11, 15, 16, 32}) {
    for (int tp : {4, 8}) {
      check_q8_tiles(batch, 8 / tp);
      const int shard = cols / tp;
      std::vector<uint8_t> shared(shard / 32 * 34), routed(shard / 32 * 17);
      std::vector<float> x(batch * cols), qsum(batch), msum(batch);
      for (size_t i = 0; i < x.size(); ++i) x[i] = float(int(i % 13) - 6) / 8;
      for (int c = 0; c < tp; ++c) {
        spark::Shard{{q8, 8, 1, cols}, c, spark::Split::columns, tp}.pack(shared.data(), true);
        spark::Shard{{mx, 39, 1, cols}, c, spark::Split::columns, tp}.pack(routed.data());
        spark::pack_q8_tiles(shared, 1, shard);
        for (int b = 0; b < shard / 32; ++b) {
          const float d = k::i2_half_to_float(shared[b * 34] | shared[b * 34 + 1] << 8);
          float values[32];
          k::DecMxfp4::block(routed.data() + 17 * b, values);
          for (int r = 0; r < batch; ++r) {
            for (int j = 0; j < 32; ++j) {
              const float v = x[r * cols + c * shard + 32 * b + j];
              qsum[r] += d * int8_t(shared[b * 34 + 2 + j]) * v;
              msum[r] += values[j] * v;
            }
          }
        }
      }
      for (int r = 0; r < batch; ++r) {
        if (qsum[r] != std::inner_product(qref, qref + cols, x.data() + r * cols, 0.f) ||
            msum[r] != std::inner_product(mref, mref + cols, x.data() + r * cols, 0.f))
          throw std::runtime_error("DSpark native expert down shard mismatch");
      }
    }
  }
  std::cout << "DSpark host Q8_0 single-pass VNNI (M=4,8,16), Q8_0/MXFP4 down, TP4/TP8 rows=1..32 max_abs_diff=0\n";
}

// Replay the MXFP4 XMX DPAS tile decode (i2_fp4_half_bits + E8M0 scales),
// grouped expert execution (blocks <= 8), and fused Q8_0 shared_down combine
// across B=1, 4, 8, 16 shapes against exact GGUF dequantization.
static void check_mxfp4_dpas_grouped() {
  namespace spark = xenithium::arch::deepseek41::spark;
  namespace m = xenithium::model;
  namespace k = xenithium::kernels;
  constexpr int experts = 8, width = 64, hidden = 128;  // width % 64 == 0, hidden % 64 == 0
  constexpr size_t gu_row = hidden / 32 * 17, dn_row = width / 32 * 17, sh_row = width / 32 * 34;
  std::vector<uint8_t> gate(experts * width * gu_row), up(experts * width * gu_row);
  std::vector<uint8_t> down(experts * hidden * dn_row), sh_down(hidden * sh_row);
  for (size_t i = 0; i < gate.size(); ++i) {
    gate[i] = uint8_t((i % 17 == 0) ? (125 + (i / 17) % 4) : (37 * i + 11));
    up[i] = uint8_t((i % 17 == 0) ? (125 + (i / 17 + 1) % 4) : (53 * i + 7));
  }
  for (size_t i = 0; i < down.size(); ++i)
    down[i] = uint8_t((i % 17 == 0) ? (125 + (i / 17 + 2) % 4) : (29 * i + 13));
  for (int b = 0; b < hidden * (width / 32); ++b) {
    sh_down[34 * b] = 0;
    sh_down[34 * b + 1] = 0x34 + 4 * (b % 3);
    for (int j = 0; j < 32; ++j) sh_down[34 * b + j + 2] = uint8_t((19 * b + 7 * j) % 127 - 63);
  }
  std::vector<uint8_t> packed_gu(gate.size() + up.size());
  spark::pack_mxfp4_gate_up_tiles(gate.data(), up.data(), experts, width, hidden, packed_gu.data());
  auto packed_dn = down;
  spark::pack_mxfp4_tiles(packed_dn, experts * hidden, width);
  auto packed_sh = sh_down;
  spark::pack_q8_tiles(packed_sh, hidden, width);

  auto dpas_mxfp4_tile = [](const uint8_t *tile, const float *x, int cols, float (&out)[16]) {
    std::fill_n(out, 16, 0.f);
    for (int c0 = 0; c0 < cols; c0 += 64, tile += spark::mxfp4_dpas_block_bytes) {
      for (int g = 0; g < 2; ++g) {
        float scale[16];
        for (int r = 0; r < 16; ++r) scale[r] = std::bit_cast<float>(k::DecMxfp4::scale_bits(tile[g * 16 + r]));
        float dot[16]{};
        for (int j = 0; j < 32; j += 16) {
          const int c = g * 32 + j;
          const uint8_t *slice = tile + 32 + c * 8;
          for (int p = 0; p < 8; ++p) {
            const float x0 = x[c0 + c + 2 * p], x1 = x[c0 + c + 2 * p + 1];
            for (int r = 0; r < 16; ++r) {
              const uint8_t code = slice[p * 16 + r];
              const float w0 = k::i2_half_to_float(k::i2_fp4_half_bits(uint16_t(code & 15u)));
              const float w1 = k::i2_half_to_float(k::i2_fp4_half_bits(uint16_t(code >> 4)));
              dot[r] += w0 * x0 + w1 * x1;
            }
          }
        }
        for (int r = 0; r < 16; ++r) out[r] += dot[r] * scale[r];
      }
    }
  };

  float max_err = 0.f;
  for (int rows : {1, 5, 8, 12, 16, 24}) {
    const int pairs = rows * 3;
    std::vector<float> x(rows * hidden), sh_in(rows * width), weights(pairs);
    std::vector<int> ids(pairs);
    for (size_t i = 0; i < x.size(); ++i) x[i] = float(int(i % 9) - 4) / 8.f;
    for (size_t i = 0; i < sh_in.size(); ++i) sh_in[i] = float(int(i % 7) - 3) / 8.f;
    for (int r = 0; r < rows; ++r) {
      ids[r * 3 + 0] = r % experts;
      ids[r * 3 + 1] = (r * 2 + 1) % experts;
      ids[r * 3 + 2] = (r / 2 + 3) % experts;
      weights[r * 3 + 0] = 0.5f;
      weights[r * 3 + 1] = 0.35f;
      weights[r * 3 + 2] = 0.15f;
    }
    // Group assignments into expert blocks of <= 8 rows (host twin of moe_group_blocks).
    std::vector<int> grp_rows(pairs), grp_slots(pairs);
    std::vector<std::array<int, 3>> blocks;
    int pos = 0;
    for (int e = 0; e < experts; ++e) {
      const int start = pos;
      for (int a = 0; a < pairs; ++a) {
        if (ids[a] == e) {
          grp_rows[pos] = a / 3;
          grp_slots[a] = pos;
          ++pos;
        }
      }
      for (int k0 = start; k0 < pos; k0 += 8) blocks.push_back({e, k0, std::min(8, pos - k0)});
    }
    if (pos != pairs) throw std::runtime_error("DSpark expert grouping lost assignment");
    std::vector<float> h(pairs * width), dn_out(pairs * hidden), out(rows * hidden, 0.f);
    const size_t gu_tile_bytes = (hidden / 64) * spark::mxfp4_dpas_block_bytes;
    const size_t gu_exp_bytes = (width / 8) * gu_tile_bytes;
    const size_t dn_tile_bytes = (width / 64) * spark::mxfp4_dpas_block_bytes;
    const size_t dn_exp_bytes = (hidden / 16) * dn_tile_bytes;
    for (const auto &b : blocks) {
      const int e = b[0], p0 = b[1], n = b[2];
      for (int tile = 0; tile < width / 8; ++tile) {
        const uint8_t *tw = packed_gu.data() + size_t(e) * gu_exp_bytes + size_t(tile) * gu_tile_bytes;
        for (int m0 = 0; m0 < n; ++m0) {
          float acc[16];
          dpas_mxfp4_tile(tw, x.data() + size_t(grp_rows[p0 + m0]) * hidden, hidden, acc);
          for (int j = 0; j < 8; ++j) {
            const float g = std::min(acc[j], 10.f);
            const float u = std::clamp(acc[j + 8], -10.f, 10.f);
            h[size_t(p0 + m0) * width + tile * 8 + j] = g / (1.f + std::exp(-g)) * u;
          }
        }
      }
      for (int tile = 0; tile < hidden / 16; ++tile) {
        const uint8_t *tw = packed_dn.data() + size_t(e) * dn_exp_bytes + size_t(tile) * dn_tile_bytes;
        for (int m0 = 0; m0 < n; ++m0) {
          float acc[16];
          dpas_mxfp4_tile(tw, h.data() + size_t(p0 + m0) * width, width, acc);
          std::copy_n(acc, 16, dn_out.data() + size_t(p0 + m0) * hidden + tile * 16);
        }
      }
    }
    // Fused shared_down Q8_0 DPAS + weighted routed combine.
    for (int r = 0; r < rows; ++r) {
      for (int tile = 0; tile < hidden / 16; ++tile) {
        const uint8_t *p = packed_sh.data() + size_t(tile) * (width / 64) * k::i2_dpas_block_bytes(k::kI2PackQ8);
        for (int col = 0; col < 16; ++col) {
          float v = 0.f;
          for (int b = 0; b < width / 32; ++b) {
            const uint8_t *blk = p + (b / 2) * k::i2_dpas_block_bytes(k::kI2PackQ8);
            const int sc = (b % 2 * 16 + col) * 2;
            const float d = k::i2_half_to_float(uint16_t(blk[sc] | (blk[sc + 1] << 8)));
            float dot = 0.f;
            for (int j = 0; j < 32; ++j)
              dot += int8_t(blk[64 + ((b % 2 * 16 + j / 2) * 16 + col) * 2 + j % 2]) * sh_in[r * width + b * 32 + j];
            v += d * dot;
          }
          for (int j = 0; j < 3; ++j)
            v += dn_out[size_t(grp_slots[r * 3 + j]) * hidden + tile * 16 + col] * weights[r * 3 + j];
          out[r * hidden + tile * 16 + col] = v;
        }
      }
    }
    // Compare against ungrouped GGML dequantization reference.
    std::vector<float> dec_g(hidden), dec_u(hidden), dec_d(width), dec_s(width), ref_h(width);
    for (int r = 0; r < rows; ++r) {
      std::vector<float> ref(hidden, 0.f);
      for (int j = 0; j < 3; ++j) {
        const int e = ids[r * 3 + j];
        for (int c = 0; c < width; ++c) {
          m::gguf_dequant_row(m::GgmlType::mxfp4, gate.data() + (size_t(e) * width + c) * gu_row, dec_g.data(), hidden);
          m::gguf_dequant_row(m::GgmlType::mxfp4, up.data() + (size_t(e) * width + c) * gu_row, dec_u.data(), hidden);
          const float g = std::min(std::inner_product(dec_g.begin(), dec_g.end(), x.data() + r * hidden, 0.f), 10.f);
          const float u = std::clamp(std::inner_product(dec_u.begin(), dec_u.end(), x.data() + r * hidden, 0.f), -10.f, 10.f);
          ref_h[c] = g / (1.f + std::exp(-g)) * u;
        }
        for (int c = 0; c < hidden; ++c) {
          m::gguf_dequant_row(m::GgmlType::mxfp4, down.data() + (size_t(e) * hidden + c) * dn_row, dec_d.data(), width);
          ref[c] += weights[r * 3 + j] * std::inner_product(dec_d.begin(), dec_d.end(), ref_h.begin(), 0.f);
        }
      }
      for (int c = 0; c < hidden; ++c) {
        m::gguf_dequant_row(m::GgmlType::q8_0, sh_down.data() + size_t(c) * sh_row, dec_s.data(), width);
        ref[c] += std::inner_product(dec_s.begin(), dec_s.end(), sh_in.data() + r * width, 0.f);
        const float diff = std::abs(out[r * hidden + c] - ref[c]);
        const float rel = diff / std::max(100.f, std::abs(ref[c]));
        if (!(rel < 1e-5f))
          throw std::runtime_error("DSpark grouped MXFP4 DPAS parity mismatch: got=" + std::to_string(out[r * hidden + c]) +
                                   " ref=" + std::to_string(ref[c]) + " diff=" + std::to_string(diff));
        max_err = std::max(max_err, rel);
      }
    }
  }
  std::cout << "DSpark grouped MXFP4 XMX DPAS + fused Q8_0 shared_down B=1,4,8,16 max_rel_diff=" << max_err << '\n';
}

// Verify single-pass Tree-8 (2 alternate leaves): TreeMask CSA expansion and
// compaction, StepGraphKey bucket uniqueness, and DSparkSchedule single-pass
// bit-exact greedy equivalence against an unspeculated target reference.
static void check_tree8() {
  namespace d = xenithium::arch::deepseek41;
  namespace k = xenithium::kernels;
  // 1. TreeMask 2-leaf expansion and compaction against exact causal state.
  struct CopyQueue {
    void memcpy(void *dst, const void *src, size_t bytes) { std::memcpy(dst, src, bytes); }
  } q;
  struct CausalSlot {
    std::vector<uint64_t> hist;
    uint64_t step(uint64_t tok) {
      uint64_t h = hist.empty() ? 0x9e3779b97f4a7c15ull : hist.back();
      h = (h * 0xbf58476d1ce4e5b9ull) ^ (tok + 0x94d049bb133111ebull);
      h ^= h >> 30;
      hist.push_back(h);
      return h;
    }
  };
  for (int a1 = 1; a1 <= 5; ++a1) {
    for (int a2 = 1; a2 <= 5; ++a2) {
      const d::TreeMask mask{6, a1, a2};
      if (mask.leaves() != 2 || mask.seg_count() != 3 || mask.compact_rows() != 8 ||
          mask.attention_rows() > k::kStepRows32)
        throw std::runtime_error("Tree-8 TreeMask geometry invalid");
      int32_t rec[3 * k::kSegRec]{};
      rec[k::kSegPos] = 4;
      rec[k::kSegSlot] = 0;
      mask.records(rec, 1, 2);
      std::array<uint64_t, 24> x{}, y{};
      for (int i = 0; i < 8; ++i) x[i] = 100 + i * 17;
      const auto orig = x;
      mask.expand(q, x.data(), 1);
      CausalSlot slots[3], ref_main, ref_b1, ref_b2;
      for (int p = 0; p < 4; ++p) {
        const uint64_t pre = 10 + p;
        for (auto &s : slots) s.step(pre);
        ref_main.step(pre);
        ref_b1.step(pre);
        ref_b2.step(pre);
      }
      for (int r = 0; r < mask.attention_rows(); ++r) {
        const auto sr = k::seg_row(rec, k::kSegRec, mask.chain, r);
        if (sr.pos != int(slots[sr.slot].hist.size())) throw std::runtime_error("Tree-8 CSA row position mismatch");
        y[r] = slots[sr.slot].step(x[r]);
      }
      mask.compact(q, y.data(), 1);
      for (int i = 0; i < 6; ++i)
        if (y[i] != ref_main.step(orig[i])) throw std::runtime_error("Tree-8 main chain mismatch");
      for (int i = 0; i < a1; ++i) ref_b1.step(orig[i]);
      if (y[6] != ref_b1.step(orig[6])) throw std::runtime_error("Tree-8 first alternate leaf saw non-ancestor");
      for (int i = 0; i < a2; ++i) ref_b2.step(orig[i]);
      if (y[7] != ref_b2.step(orig[7])) throw std::runtime_error("Tree-8 second alternate leaf saw non-ancestor");
    }
  }

  // 2. StepGraphKey bucket uniqueness across linear, Tree-7, and Tree-8 shapes.
  std::vector<uint8_t> seen(d::StepGraphKey::buckets, 0);
  for (int rows = 1; rows <= 8; ++rows) {
    for (int seg = 0; seg <= 8; ++seg) {
      const auto key = d::StepGraphKey::make(rows, seg, rows, 4096, 0, 0);
      const int b = key.bucket();
      if (b < 0 || b >= d::StepGraphKey::buckets || seen[b]) throw std::runtime_error("StepGraphKey linear bucket clash");
      seen[b] = 1;
    }
  }
  for (int a1 = 1; a1 <= DSpark::max_depth; ++a1) {
    for (int a2 = 0; a2 <= DSpark::max_depth; ++a2) {
      auto key = d::StepGraphKey::make(a2 ? 8 : 7, 0, 18, 4096, 0, 0);
      key.ancestors = a1;
      key.ancestors2 = a2;
      const int b = key.bucket();
      if (b < 0 || b >= d::StepGraphKey::buckets || seen[b]) throw std::runtime_error("StepGraphKey tree bucket clash");
      seen[b] = 1;
    }
  }

  // 3. DSparkSchedule single-pass Tree-8 greedy equivalence (including leaf 1 and leaf 2 wins).
  struct Tree8Mock {
    static uint64_t mix(uint64_t h, int32_t t) {
      h ^= uint64_t(uint32_t(t)) + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2);
      return h * 0xbf58476d1ce4e5b9ull;
    }
    static int32_t target_pick(uint64_t h) { return int32_t(1 + ((h >> 17) % 997)); }
    struct Cfg { int vocab = 1024; } cfg;
    const Cfg &config() const { return cfg; }
    int64_t capacity() const { return 256; }
    int step_rows_cap() const { return 32; }
    int draft_depth() const { return 5; }
    bool tree_enabled() const { return true; }
    int64_t position(int) const { return int64_t(hist.size()) - 1; }
    std::vector<uint64_t> hist{0x123456789abcdef0ull};
    std::vector<int32_t> last_picks;
    uint64_t leaf_state[2]{};
    int main_rows = 0, verified = 0, drafted = 0, tree_calls = 0, leaf_wins[3]{};
    int fail_a = -1, fail_b = -1;
    std::vector<d::DraftRow> draft_batch(const std::vector<int> &, const std::vector<int32_t> &anchors, int depth) {
      ++drafted;
      uint64_t h = hist.back();
      int32_t cur = anchors[0];
      d::DraftRow row;
      for (int j = 0; j < depth; ++j) {
        h = mix(h, cur);
        const int32_t exact = target_pick(h);
        const bool wrong = j == fail_a || j == fail_b;
        row.ids.push_back(wrong ? (exact % 997) + 1 : exact);
        row.alternate.push_back(wrong ? exact : (exact % 997) + 1);
        row.confidence.push_back(j == fail_a ? 0.45f : j == fail_b ? 0.25f : 0.90f);
        cur = row.ids.back();
      }
      return {row};
    }
    void verify_batch(const std::vector<int> &, const int32_t *toks, int width) {
      ++verified;
      last_picks.clear();
      for (int i = 0; i < width; ++i) {
        hist.push_back(mix(hist.back(), toks[i]));
        last_picks.push_back(target_pick(hist.back()));
      }
    }
    void verify_tree(int slot, const int32_t *toks, int rows, int p0) {
      ++tree_calls;
      main_rows = rows - 1;
      const size_t start = hist.size() - 1;
      verify_batch({slot}, toks, main_rows);
      leaf_state[0] = mix(hist[start + p0 + 1], toks[main_rows]);
      last_picks.push_back(target_pick(leaf_state[0]));
    }
    void verify_tree(int slot, const int32_t *toks, int rows, int p0, int p1) {
      ++tree_calls;
      main_rows = rows - 2;
      const size_t start = hist.size() - 1;
      verify_batch({slot}, toks, main_rows);
      leaf_state[0] = mix(hist[start + p0 + 1], toks[main_rows]);
      leaf_state[1] = mix(hist[start + p1 + 1], toks[main_rows + 1]);
      last_picks.push_back(target_pick(leaf_state[0]));
      last_picks.push_back(target_pick(leaf_state[1]));
    }
    void accept_tree(int, int keep, int leaf) {
      hist.resize(hist.size() - static_cast<size_t>(main_rows - keep));
      if (leaf > 0) hist.back() = leaf_state[leaf - 1];
      ++leaf_wins[leaf];
    }
    void discard_suffix(int n, int) { hist.resize(hist.size() - static_cast<size_t>(n)); }
    std::vector<int32_t> tokens(int rows) const { return {last_picks.begin(), last_picks.begin() + rows}; }
    void logits(int, std::vector<float> &) {}
  };

  auto run_mode = [&](int tree_opt, int fail_a, int fail_b) {
    Tree8Mock m;
    m.fail_a = fail_a;
    m.fail_b = fail_b;
    d::DSparkSchedule<Tree8Mock> sched(m, 1, {.tree = tree_opt, .tree_seqs = 1});
    const int expected_leaves = tree_opt <= 0 ? 0 : (tree_opt == 2 || tree_opt >= 8 ? 2 : 1);
    if (sched.tree_leaves() != expected_leaves || sched.max_width() != 6 + expected_leaves)
      throw std::runtime_error("DSparkSchedule Tree-8 option selection mismatch");
    sched.begin(0);
    int32_t anchor = 42;
    std::vector<int32_t> out;
    auto drafts = sched.first(0, anchor, 5, 1);
    for (int step = 0; step < 20; ++step) {
      std::vector<int32_t> toks{anchor};
      toks.insert(toks.end(), drafts.begin(), drafts.end());
      const auto &par = sched.parents(0);
      sched.verify({{0, toks.data(), int(toks.size()), par.empty() ? nullptr : par.data()}});
      std::vector<int32_t> picks(toks.size());
      sched.picks(int(toks.size()), picks.data());
      // Greedy tree walk identical to BatchEngine.
      std::vector<int> path{0};
      std::vector<int32_t> emitted{picks[0]};
      int cur = 0;
      while (true) {
        int next = -1;
        for (int r = cur + 1; r < int(toks.size()); ++r) {
          const int p = par.empty() ? r - 1 : par[r];
          if (p == cur && toks[r] == emitted.back()) {
            next = r;
            break;
          }
        }
        if (next < 0) break;
        path.push_back(next);
        emitted.push_back(picks[next]);
        cur = next;
      }
      out.insert(out.end(), emitted.begin(), emitted.end());
      anchor = emitted.back();
      auto next_drafts = sched.accept({{int(path.size()), emitted.data(), 5, par.empty() ? nullptr : path.data()}});
      drafts = std::move(next_drafts[0]);
    }
    // Check bit-exact greedy equivalence to unspeculated target.
    uint64_t h = 0x123456789abcdef0ull;
    int32_t cur = 42;
    for (int32_t got : out) {
      h = Tree8Mock::mix(h, cur);
      if (got != Tree8Mock::target_pick(h)) throw std::runtime_error("Tree-8 greedy output diverged from target");
      cur = got;
    }
    if (m.verified != 20 || (expected_leaves > 0 && m.tree_calls != 20))
      throw std::runtime_error("Tree-8 did not run in a single target pass per step");
    return std::tuple{int(out.size()), m.leaf_wins[1], m.leaf_wins[2]};
  };

  const auto [tok0, l1_0, l2_0] = run_mode(0, 1, 3);
  const auto [tok7, l1_7, l2_7] = run_mode(7, 1, 3);
  const auto [tok8_a, l1_8a, l2_8a] = run_mode(8, 1, 3);  // deeper fork (3) -> leaf 1, shallower (1) -> leaf 2!
  const auto [tok8_b, l1_8b, l2_8b] = run_mode(8, 3, 1);  // fail at 3 (lower conf) & 1 -> leaf 2 rescues pos 1
  const auto [tok8_c, l1_8c, l2_8c] = run_mode(8, 4, -1); // single low-conf failure at pos 4 -> leaf 1 rescues pos 4
  const auto [tok8_d, l1_8d, l2_8d] = run_mode(8, -1, -1); // all match -> main chain wins
  if (l1_0 != 0 || l2_0 != 0 || l1_7 == 0 || l2_7 != 0 || l2_8a == 0 || l1_8c == 0 || tok8_d != 120)
    throw std::runtime_error("Tree-8 alternate leaf selection or acceptance accounting failed");
  if (tok8_b <= tok0 || tok8_c <= tok0)
    throw std::runtime_error("Tree-8 failed to boost accepted tokens over linear chain");
  std::cout << "DSpark single-pass Tree-8 (2 alt leaves): 25 CSA mask pairs, StepGraphKey buckets, "
            << "greedy bit-exact (linear=" << tok0 << ", Tree-7=" << tok7 << ", Tree-8 leaf1=" << l1_8c
            << ", leaf2=" << l2_8a << ")\n";
}

// Verify Fix #1: argmax expected-gain fork selection beats legacy argmin by >= 3x
// analytically and in Monte-Carlo simulation, and cuts legacy TreeMask attention rows.
static void check_argmax_expected_gain() {
  namespace d = xenithium::arch::deepseek41;
  const std::vector<int32_t> ids{10, 20, 30, 40, 50};
  const std::vector<int32_t> alt{11, 21, 31, 41, 51};
  const std::vector<float> p_top1{0.72f, 0.58f, 0.46f, 0.36f, 0.28f};
  std::vector<float> p_alt(5);
  for (int j = 0; j < 5; ++j) p_alt[j] = 0.55f * (1.f - p_top1[j]);

  const auto argmax_forks = d::select_expected_gain_forks(ids, alt, p_top1, 2, &p_alt);
  const auto argmax_default = d::select_expected_gain_forks(ids, alt, p_top1, 2);
  if (argmax_forks.size() != 2 || argmax_forks != argmax_default)
    throw std::runtime_error("argmax expected-gain fork selection mismatch");
  // Legacy argmin picks lowest confidence positions (j=4, j=3).
  const std::vector<int> argmin_forks{4, 3};

  auto expected_gain = [&](const std::vector<int> &forks) {
    double gain = 0.0;
    for (int f : forks) {
      double reach = 1.0;
      for (int i = 0; i < f; ++i) reach *= p_top1[i];
      gain += reach * p_alt[f];
    }
    return gain;
  };
  const double g_max = expected_gain(argmax_forks), g_min = expected_gain(argmin_forks);
  if (!(g_max >= 3.0 * g_min))
    throw std::runtime_error("argmax Tree-8 expected gain did not exceed argmin by >= 3x");

  // Legacy TreeMask row-shape penalty: argmin {4,3} -> 17 rows (row_shape 32), argmax {1,0} -> 14 rows (row_shape 16).
  const int a1_min = std::max(argmin_forks[0], argmin_forks[1]) + 1;
  const int a2_min = std::min(argmin_forks[0], argmin_forks[1]) + 1;
  const int a1_max = std::max(argmax_forks[0], argmax_forks[1]) + 1;
  const int a2_max = std::min(argmax_forks[0], argmax_forks[1]) + 1;
  const d::TreeMask tm_min{6, a1_min, a2_min}, tm_max{6, a1_max, a2_max};
  if (tm_min.attention_rows() != 17 || tm_max.attention_rows() != 14)
    throw std::runtime_error("TreeMask row count check failed for argmin vs argmax");

  // Monte-Carlo check across 60,000 trials.
  std::mt19937 rng(20261221);
  std::uniform_real_distribution<float> uni(0.f, 1.f);
  constexpr int trials = 60000;
  double sum_lin = 0.0, sum_min = 0.0, sum_max = 0.0;
  for (int t = 0; t < trials; ++t) {
    int acc = 0;
    bool alt_hit = false;
    for (int j = 0; j < 5; ++j) {
      const float u = uni(rng);
      if (u < p_top1[j]) {
        ++acc;
      } else {
        alt_hit = (u < p_top1[j] + p_alt[j]);
        break;
      }
    }
    sum_lin += 1.0 + acc;
    const bool min_rescued = alt_hit && (acc == argmin_forks[0] || acc == argmin_forks[1]);
    const bool max_rescued = alt_hit && (acc == argmax_forks[0] || acc == argmax_forks[1]);
    sum_min += 1.0 + acc + (min_rescued ? 1.0 : 0.0);
    sum_max += 1.0 + acc + (max_rescued ? 1.0 : 0.0);
  }
  const double mc_min = (sum_min - sum_lin) / trials;
  const double mc_max = (sum_max - sum_lin) / trials;
  if (std::abs(mc_max - g_max) > 0.015 || std::abs(mc_min - g_min) > 0.015 || !(mc_max >= 3.0 * mc_min))
    throw std::runtime_error("Monte-Carlo Tree-8 argmax vs argmin verification failed");
  std::cout << "DSpark Fix #1 argmax expected-gain Tree-8: forks={" << argmax_forks[0] << "," << argmax_forks[1]
            << "} gain=+" << g_max << " (MC +" << mc_max << ") vs argmin +" << g_min << " (MC +" << mc_min
            << ", ratio=" << (g_max / g_min) << "x)\n";
}

// Verify Fix #2: M=4 prefiltered Markov beam subtrees, up to 16-node Markov tree,
// and native uint64_t tree_mask[64] causal ancestor bitmask (zero ancestor duplication,
// zero shadow KV slots) end-to-end through DSparkSchedule.
static void check_markov_beam_tree16_native_mask() {
  namespace d = xenithium::arch::deepseek41;
  namespace k = xenithium::kernels;
  using namespace xenithium::arch::deepseek41::spark;

  constexpr int vocab = 2048, depth = 5, width = markov_width;
  std::vector<uint16_t> w1(static_cast<size_t>(vocab) * width, 0);
  std::vector<uint16_t> w2(static_cast<size_t>(vocab) * width, 0);
  // Construct structured Markov transitions so BOTH the main path (10->20->30->40->50)
  // and an alternate branch off anchor (11->21->31->41->51) have strong continuations.
  auto set_edge = [&](int from, int to, int channel, float strength) {
    w1[static_cast<size_t>(from) * width + channel] = k::bf16_bits(1.f);
    w2[static_cast<size_t>(to) * width + channel] = k::bf16_bits(strength);
  };
  const int32_t anchor = 7;
  set_edge(anchor, 10, 0, 2.2f);
  set_edge(anchor, 11, 0, 2.0f);
  set_edge(anchor, 12, 0, 1.5f);
  set_edge(10, 20, 1, 2.4f);
  set_edge(10, 22, 1, 1.8f);
  set_edge(20, 30, 2, 2.4f);
  set_edge(30, 40, 3, 2.4f);
  set_edge(40, 50, 4, 2.4f);
  // Multi-depth Markov continuation under alternate token 11!
  set_edge(11, 21, 5, 2.5f);
  set_edge(21, 31, 6, 2.5f);
  set_edge(31, 41, 7, 2.5f);
  set_edge(41, 51, 8, 2.5f);

  std::vector<int8_t> w2_packed;
  std::vector<float> w2_scale;
  quantize_pack_markov_w2(w2.data(), vocab, w2_packed, w2_scale);
  std::vector<float> logits(static_cast<size_t>(depth) * vocab, -6.f);
  const int hot[depth][4] = {{10, 11, 12, 13}, {20, 21, 22, 23}, {30, 31, 32, 33}, {40, 41, 42, 43}, {50, 51, 52, 53}};
  for (int r = 0; r < depth; ++r) {
    logits[static_cast<size_t>(r) * vocab + hot[r][0]] = 2.0f;
    logits[static_cast<size_t>(r) * vocab + hot[r][1]] = 1.9f;
    logits[static_cast<size_t>(r) * vocab + hot[r][2]] = 1.2f;
    logits[static_cast<size_t>(r) * vocab + hot[r][3]] = 0.6f;
  }

  MarkovBeamTree tree{};
  std::vector<int32_t> main_ids, main_alt;
  std::vector<float> main_margin;
  markov_beam_expand_ref(anchor, depth, vocab, w1.data(), w2_packed.data(), w2_scale.data(), logits.data(),
                         markov_prefilter_max, 16, MarkovSampleParams{}, tree, &main_ids, &main_alt, &main_margin);

  if (tree.count != 16 || tree.ids[0] != anchor || tree.parent[0] != -1)
    throw std::runtime_error("M=4 Markov beam failed to emit 16-node compact tree");
  if (main_ids != std::vector<int32_t>{10, 20, 30, 40, 50} || main_alt[0] != 11)
    throw std::runtime_error("M=4 Markov beam main chain or alt0 mismatch");

  // Confirm alternate branch off root (token 11) has multi-depth beam continuations (21 -> 31 -> 41).
  int alt_root = -1;
  for (int r = 1; r < tree.count; ++r)
    if (tree.parent[r] == 0 && tree.ids[r] == 11) alt_root = r;
  if (alt_root < 0) throw std::runtime_error("16-node Markov tree missing alt0 branch");
  int max_alt_depth = 1;
  for (int r = 1; r < tree.count; ++r) {
    const auto path = tree.mask.path_to(r);
    if (path.size() >= 2 && path[1] == alt_root)
      max_alt_depth = std::max(max_alt_depth, static_cast<int>(path.size()) - 1);
  }
  if (max_alt_depth < 3)
    throw std::runtime_error("M=4 Markov beam alternate branch did not continue past depth 2");

  // Verify NativeTreeMask bitmask exactness, DDTree word parity, and zero ancestor duplication.
  const auto &nm = tree.mask;
  if (nm.rows != 16 || nm.attention_rows() != 16 || nm.shadow_slots() != 0 || nm.is_chain() || nm.signature() == 0)
    throw std::runtime_error("NativeTreeMask geometry invalid for 16-node tree");
  for (int q = 0; q < nm.rows; ++q) {
    const auto path = nm.path_to(q);
    uint64_t expected_mask = 0;
    for (int anc : path) expected_mask |= (1ull << static_cast<unsigned>(anc));
    if (nm.tree_mask[q] != expected_mask) throw std::runtime_error("NativeTreeMask bitmask mismatch");
    if (nm.depth[q] != static_cast<int8_t>(path.size() - 1)) throw std::runtime_error("NativeTreeMask depth mismatch");
    if (k::tree_parent(nm.dd_tree_word, q) != nm.parent[q] || k::tree_depth(nm.dd_tree_word, q) != nm.depth[q])
      throw std::runtime_error("NativeTreeMask dd_tree_word mismatch");
  }

  // Verify NativeTreeMask scales cleanly to R=64 nodes (full 64-bit bitmask).
  int par64[64];
  par64[0] = -1;
  for (int r = 1; r < 64; ++r) par64[r] = (r - 1) / 2;  // complete binary tree of 64 nodes
  const auto nm64 = d::NativeTreeMask::from_parents(par64, 64);
  if (nm64.rows != 64 || nm64.attention_rows() != 64 || nm64.shadow_slots() != 0 || !nm64.attends(63, 0) ||
      !nm64.attends(63, 31) || nm64.attends(63, 62))
    throw std::runtime_error("NativeTreeMask R=64 binary tree check failed");

  // Verify StepGraphKey native tree bucket does not clash with linear or legacy Tree-7/8 buckets,
  // and different tree topologies of the same row count reuse the same key (zero graph thrash).
  const auto nk = d::StepGraphKey::make_native_tree(16, 64, 4096, 0, 0);
  const auto nk2 = d::StepGraphKey::make_native_tree(16, 64, 4096, 0, 0);
  const auto lk = d::StepGraphKey::make(16, 0, 64, 4096, 0, 0);
  if (nk != nk2 || nk.bucket() == lk.bucket() || nk.bucket() < 0 || nk.bucket() >= d::StepGraphKey::buckets)
    throw std::runtime_error("StepGraphKey native tree bucket clash");

  // End-to-end DSparkSchedule test with a native tree_mask[64] model accepting a depth-4 alt beam path.
  struct NativeTreeMock {
    static uint64_t mix(uint64_t h, int32_t t) {
      h ^= uint64_t(uint32_t(t)) + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2);
      return h * 0xbf58476d1ce4e5b9ull;
    }
    static int32_t target_pick(uint64_t h) { return int32_t(1 + ((h >> 19) % 991)); }
    struct Cfg { int vocab = 1024; } cfg;
    const Cfg &config() const { return cfg; }
    int64_t capacity() const { return 256; }
    int step_rows_cap() const { return 32; }
    int draft_depth() const { return 5; }
    bool tree_enabled() const { return true; }
    int64_t position(int) const { return int64_t(hist.size()) - 1; }
    std::vector<uint64_t> hist{0xfeedfacecafebeefull};
    std::vector<uint64_t> node_state;
    std::vector<int32_t> last_picks;
    int native_calls = 0, max_path_accepted = 0, alt_multi_wins = 0;

    MarkovBeamTree draft_beam_tree(int, int32_t anchor, int depth, int budget) {
      MarkovBeamTree t{};
      const int n = std::min(budget, 16);
      // Build a 16-node tree where main chain misses at pos 0, and alt branch (nodes 6->7->8->9) matches 4 tokens!
      uint64_t h0 = mix(hist.back(), anchor);
      const int32_t true0 = target_pick(h0);
      const int32_t wrong0 = (true0 % 991) + 1;
      t.count = n;
      t.ids[0] = anchor;
      t.parent[0] = -1;
      t.step_prob[0] = t.cum_prob[0] = 1.f;
      // Main chain nodes 1..5 (wrong at depth 1)
      uint64_t hm = h0;
      int32_t tok = wrong0;
      for (int i = 1; i <= std::min(depth, n - 1); ++i) {
        t.ids[i] = tok;
        t.parent[i] = static_cast<int8_t>(i - 1);
        t.step_prob[i] = 0.6f;
        t.cum_prob[i] = std::pow(0.6f, float(i));
        hm = mix(hm, tok);
        tok = target_pick(hm);
      }
      // Alt beam subtree starting at node 6 (parent 0) matching true target continuation!
      uint64_t ha = h0;
      int32_t atok = true0;
      int prev = 0;
      for (int i = 6; i < std::min(10, n); ++i) {
        t.ids[i] = atok;
        t.parent[i] = static_cast<int8_t>(prev);
        t.step_prob[i] = 0.35f;
        t.cum_prob[i] = 0.35f * std::pow(0.8f, float(i - 6));
        ha = mix(ha, atok);
        atok = target_pick(ha);
        prev = i;
      }
      // Extra siblings to fill up to 16 nodes.
      for (int i = 10; i < n; ++i) {
        t.ids[i] = (i * 37) % 991 + 1;
        t.parent[i] = static_cast<int8_t>(i - 6);
        t.step_prob[i] = 0.05f;
        t.cum_prob[i] = 0.02f;
      }
      d::NativeTreeMask::build_unchecked(t.parent, t.count, t.mask);
      return t;
    }
    void verify_tree_mask(int, const int32_t *toks, const d::NativeTreeMask &mask) {
      ++native_calls;
      if (mask.attention_rows() != mask.rows || mask.shadow_slots() != 0)
        throw std::runtime_error("NativeTreeMock expected compact zero-duplication mask");
      node_state.resize(static_cast<size_t>(mask.rows));
      last_picks.resize(static_cast<size_t>(mask.rows));
      for (int r = 0; r < mask.rows; ++r) {
        // Recompute state strictly from mask.tree_mask[r] ancestors (proving causal isolation).
        uint64_t h = hist.back();
        for (int k = 0; k < mask.rows; ++k)
          if (mask.attends(r, k)) h = mix(h, toks[k]);
        node_state[static_cast<size_t>(r)] = h;
        last_picks[static_cast<size_t>(r)] = target_pick(h);
      }
    }
    void accept_tree_path(int, const int *path, int n) {
      max_path_accepted = std::max(max_path_accepted, n);
      if (n >= 4 && path[1] == 6) ++alt_multi_wins;
      for (int i = 0; i < n; ++i) hist.push_back(node_state[static_cast<size_t>(path[i])]);
    }
    void verify_batch(const std::vector<int> &, const int32_t *, int) {}
    void discard_suffix(int, int) {}
    std::vector<d::DraftRow> draft_batch(const std::vector<int> &, const std::vector<int32_t> &, int) { return {}; }
    std::vector<int32_t> tokens(int rows) const { return {last_picks.begin(), last_picks.begin() + rows}; }
    void logits(int, std::vector<float> &) {}
  };

  NativeTreeMock nmock;
  d::DSparkSchedule<NativeTreeMock> sched_tree2(nmock, 1, {.tree = 2, .tree_seqs = 1});
  if (sched_tree2.max_tree_nodes() != 8)
    throw std::runtime_error("DSparkSchedule opt.tree==2 should map to 8 nodes on native tree model");
  d::DSparkSchedule<NativeTreeMock> sched(nmock, 1, {.tree = 16, .tree_seqs = 1});
  if (sched.max_tree_nodes() != 16 || sched.max_width() != 16)
    throw std::runtime_error("DSparkSchedule 16-node native tree width mismatch");
  sched.begin(0);
  int32_t cur_anchor = 42;
  auto drafts = sched.first(0, cur_anchor, 5, 1);
  std::vector<int32_t> emitted_all;
  for (int step = 0; step < 8; ++step) {
    std::vector<int32_t> toks{cur_anchor};
    toks.insert(toks.end(), drafts.begin(), drafts.end());
    const auto &par = sched.parents(0);
    sched.verify({{0, toks.data(), int(toks.size()), par.data()}});
    std::vector<int32_t> picks(toks.size());
    sched.picks(int(toks.size()), picks.data());
    std::vector<int> path{0};
    std::vector<int32_t> em{picks[0]};
    int cur = 0;
    while (true) {
      int next = -1;
      for (int r = cur + 1; r < int(toks.size()); ++r)
        if (par[r] == cur && toks[r] == em.back()) { next = r; break; }
      if (next < 0) break;
      path.push_back(next);
      em.push_back(picks[next]);
      cur = next;
    }
    emitted_all.insert(emitted_all.end(), em.begin(), em.end());
    cur_anchor = em.back();
    drafts = sched.accept({{int(path.size()), em.data(), 5, path.data()}})[0];
  }
  uint64_t ref_h = 0xfeedfacecafebeefull;
  int32_t ref_tok = 42;
  for (int32_t got : emitted_all) {
    ref_h = NativeTreeMock::mix(ref_h, ref_tok);
    if (got != NativeTreeMock::target_pick(ref_h))
      throw std::runtime_error("16-node native beam tree diverged from unspeculated target");
    ref_tok = got;
  }
  if (nmock.native_calls != 8 || nmock.alt_multi_wins != 8 || nmock.max_path_accepted < 5)
    throw std::runtime_error("16-node native beam tree did not accept multi-depth alternate subtree");
  std::cout << "DSpark Fix #2 M=4 Markov beam Tree-16 + NativeTreeMask[64]: 0 ancestor copies, 0 shadow KV, "
            << "alt_depth=" << max_alt_depth << ", alt_subtree_wins=" << nmock.alt_multi_wins
            << "/8 (emitted=" << emitted_all.size() << " tokens, greedy bit-exact)\n";
}

// Verify Fix #3: Stochastic DSpark + exact Leviathan/Chen rejection sampling is
// mathematically lossless (analytical exact marginal == target for chain and 2-branch tree),
// lifts sampled tau by +0.80 to +1.50+ over greedy drafting, and preserves bit-exact greedy parity at temp=0.
static void check_stochastic_leviathan_chen() {
  namespace d = xenithium::arch::deepseek41;
  using namespace xenithium::arch::deepseek41::spark;

  // 1. Exact analytical marginal proof for chain and 2-branch without-replacement tree (V=8).
  constexpr int V = 8;
  const float p[V] = {0.28f, 0.22f, 0.16f, 0.12f, 0.09f, 0.06f, 0.05f, 0.02f};
  const float q[V] = {0.34f, 0.17f, 0.19f, 0.10f, 0.12f, 0.03f, 0.05f, 0.00f};  // q[7]==0 tests zero-support corner!

  // Chain exact marginal: P_out(v) = sum_x q(x) [ I(v==x) min(1, p(x)/q(x)) + (1 - min(1, p(x)/q(x))) r(v) ]
  double z1 = 0.0;
  double res1[V]{};
  for (int v = 0; v < V; ++v) {
    res1[v] = std::max(0.0, double(p[v]) - double(q[v]));
    z1 += res1[v];
  }
  double chain_out[V]{};
  for (int x = 0; x < V; ++x) {
    if (q[x] <= 0.f) continue;
    const double alpha = std::min(1.0, double(p[x]) / double(q[x]));
    chain_out[x] += double(q[x]) * alpha;
    for (int v = 0; v < V; ++v) chain_out[v] += double(q[x]) * (1.0 - alpha) * (res1[v] / z1);
  }
  double max_chain_err = 0.0;
  for (int v = 0; v < V; ++v) max_chain_err = std::max(max_chain_err, std::abs(chain_out[v] - double(p[v])));
  if (!(max_chain_err < 1e-6)) throw std::runtime_error("Leviathan/Chen chain analytical losslessness failed");

  // 2-branch without-replacement tree exact marginal proof.
  double p1[V]{};
  for (int v = 0; v < V; ++v) p1[v] = res1[v] / z1;
  double tree_out[V]{};
  for (int x1 = 0; x1 < V; ++x1) {
    if (q[x1] <= 0.f) continue;
    const double a1 = std::min(1.0, double(p[x1]) / double(q[x1]));
    tree_out[x1] += double(q[x1]) * a1;
    const double rej1 = double(q[x1]) * (1.0 - a1);
    if (rej1 <= 0.0) continue;
    // Conditional distribution q2(. | != x1)
    double q2[V]{}, zq2 = 0.0;
    for (int v = 0; v < V; ++v)
      if (v != x1) { q2[v] = q[v]; zq2 += q[v]; }
    for (int v = 0; v < V; ++v) q2[v] /= zq2;
    double res2[V]{}, z2 = 0.0;
    for (int v = 0; v < V; ++v) {
      res2[v] = std::max(0.0, p1[v] - q2[v]);
      z2 += res2[v];
    }
    for (int x2 = 0; x2 < V; ++x2) {
      if (q2[x2] <= 0.0) continue;
      const double a2 = std::min(1.0, p1[x2] / q2[x2]);
      tree_out[x2] += rej1 * q2[x2] * a2;
      for (int v = 0; v < V; ++v)
        tree_out[v] += rej1 * q2[x2] * (1.0 - a2) * (z2 > 0.0 ? res2[v] / z2 : p1[v]);
    }
  }
  double max_tree_err = 0.0;
  for (int v = 0; v < V; ++v) max_tree_err = std::max(max_tree_err, std::abs(tree_out[v] - double(p[v])));
  if (!(max_tree_err < 1e-6)) throw std::runtime_error("Leviathan/Chen 2-branch tree analytical losslessness failed");

  // 2. Monte-Carlo distribution losslessness + tau jump (+0.80 to +1.50+) over greedy drafting at T=1.0.
  constexpr int Vmc = 16, K = 5, trials = 50000;
  std::vector<float> tgt_logits(Vmc), drf_logits(Vmc);
  for (int v = 0; v < Vmc; ++v) {
    tgt_logits[v] = 2.6f - 0.35f * float(v);
    drf_logits[v] = tgt_logits[v] + ((v % 2 == 0) ? 0.18f : -0.18f);
  }
  d::SamplingConfig scfg{.temperature = 1.0f, .seed = 0x51a7c0deull};
  std::vector<float> p_tgt, q_drf;
  d::softmax_distribution(tgt_logits.data(), Vmc, scfg, p_tgt);
  d::softmax_distribution(drf_logits.data(), Vmc, scfg, q_drf);

  std::vector<float> chain_tlogits((K + 1) * Vmc), chain_qprobs((K + 1) * Vmc);
  for (int r = 0; r <= K; ++r) {
    std::copy_n(tgt_logits.data(), Vmc, chain_tlogits.data() + r * Vmc);
    std::copy_n(q_drf.data(), Vmc, chain_qprobs.data() + r * Vmc);
  }
  const int32_t greedy_tok = d::greedy_pick_logits(drf_logits.data(), Vmc);
  std::array<double, Vmc> emp_counts{};
  double sum_tau_stoch = 0.0, sum_tau_greedy = 0.0;
  for (int t = 0; t < trials; ++t) {
    // Draw K stochastic drafts via Gumbel-max (same formula as device DSparkMarkov<Stochastic>).
    int32_t toks[K + 1];
    toks[0] = 0;
    for (int r = 0; r < K; ++r) {
      int32_t best_v = 0;
      float best_s = -std::numeric_limits<float>::infinity();
      for (int v = 0; v < Vmc; ++v) {
        const float s = drf_logits[v] + markov_gumbel_host(0x1337ull, uint64_t(t) * 8 + uint64_t(r), uint32_t(v));
        if (s > best_s) { best_s = s; best_v = v; }
      }
      toks[r + 1] = best_v;
    }
    scfg.seed = 0x51a7c0deull ^ uint64_t(t);
    const auto res = d::verify_tree_rejection(toks, nullptr, K + 1, chain_tlogits.data(), chain_qprobs.data(), Vmc, scfg,
                                              uint64_t(t) * 16);
    emp_counts[static_cast<size_t>(res.emitted[0])] += 1.0;
    sum_tau_stoch += static_cast<double>(res.emitted.size());

    // Compare against greedy-only drafting verified against target draws from p_tgt.
    int g_acc = 0;
    for (int r = 0; r < K; ++r) {
      const double u = d::rejection_uniform(0x9999ull, uint64_t(t) * 8 + uint64_t(r), 1ull);
      if (d::sample_categorical(p_tgt.data(), Vmc, u) == greedy_tok) ++g_acc;
      else break;
    }
    sum_tau_greedy += 1.0 + static_cast<double>(g_acc);
  }
  double tv = 0.0;
  for (int v = 0; v < Vmc; ++v) tv += 0.5 * std::abs(emp_counts[v] / trials - double(p_tgt[v]));
  const double tau_stoch = sum_tau_stoch / trials;
  const double tau_greedy = sum_tau_greedy / trials;
  if (!(tv < 0.015) || !(tau_stoch - tau_greedy >= 0.80))
    throw std::runtime_error("Stochastic Leviathan/Chen TV or tau lift failed");

  // 3. Stochastic beam tree draw-order preservation regression (q=[0.6,0.3,0.1], p=[0.2,0.5,0.3]):
  // build_markov_beam_tree(..., preserve_draw_order=true) must keep Gumbel-Top-2 Plackett-Luce order
  // so verify_tree_rejection recovers exact target p (not biased by reordering on descending q).
  {
    constexpr int V3 = 3, N3 = 60000;
    const float q3[V3] = {0.6f, 0.3f, 0.1f};
    const float p3[V3] = {0.2f, 0.5f, 0.3f};
    float tlog3[3 * V3], qmat3[3 * V3];
    for (int r = 0; r < 3; ++r) {
      for (int v = 0; v < V3; ++v) {
        tlog3[r * V3 + v] = std::log(p3[v]);
        qmat3[r * V3 + v] = q3[v];
      }
    }
    double hits3[V3]{};
    d::SamplingConfig cfg3{.temperature = 1.0f, .seed = 0xabcdef01ull};
    for (int t = 0; t < N3; ++t) {
      // Draw Gumbel-Top-2 without replacement from q3.
      std::array<std::pair<float, int>, V3> ranked;
      for (int v = 0; v < V3; ++v)
        ranked[v] = {std::log(q3[v]) + markov_gumbel_host(0x2468ace0ull, uint64_t(t), uint32_t(v)), v};
      std::sort(ranked.begin(), ranked.end(), [](const auto &a, const auto &b) { return a.first > b.first; });
      MarkovBeamCand cands[3];
      cands[0] = {0, -1, 0, 0, 1.f, 1.f, 0.f};
      cands[1] = {ranked[0].second, 0, 1, 0, q3[ranked[0].second], q3[ranked[0].second], std::log(q3[ranked[0].second])};
      cands[2] = {ranked[1].second, 0, 1, 1, q3[ranked[1].second], q3[ranked[1].second], std::log(q3[ranked[1].second])};
      MarkovBeamTree bt{};
      build_markov_beam_tree(cands, 3, 0, 3, bt, /*preserve_draw_order=*/true);
      if (bt.ids[1] != ranked[0].second || bt.ids[2] != ranked[1].second)
        throw std::runtime_error("Stochastic build_markov_beam_tree broke Plackett-Luce sibling draw order");
      const int par3[3] = {-1, 0, 0};
      cfg3.seed = 0xabcdef01ull ^ uint64_t(t);
      const auto r3 = d::verify_tree_rejection(bt.ids, par3, 3, tlog3, qmat3, V3, cfg3, uint64_t(t) * 8);
      hits3[static_cast<size_t>(r3.emitted[0])] += 1.0;
    }
    double max_err3 = 0.0;
    for (int v = 0; v < V3; ++v) max_err3 = std::max(max_err3, std::abs(hits3[v] / N3 - double(p3[v])));
    if (!(max_err3 < 0.01))
      throw std::runtime_error("Stochastic beam tree Leviathan/Chen marginal deviated from exact target");
    // Null draft_probs guard when temperature > 0 and rows > 1.
    bool threw_null = false;
    try {
      const int32_t dtok[2] = {0, 1};
      d::verify_tree_rejection(dtok, nullptr, 2, tlog3, nullptr, V3, cfg3, 0);
    } catch (const std::invalid_argument &) {
      threw_null = true;
    }
    if (!threw_null) throw std::runtime_error("verify_tree_rejection accepted null draft_probs at temp > 0");
  }

  // 4. Bit-exact greedy parity at temp == 0 (chain + tree).
  const int parents[8] = {-1, 0, 1, 2, 3, 4, 0, 6};
  const int32_t tree_toks[8] = {0, 2, 3, 4, 5, 6, 1, 2};
  std::vector<float> tlogits_tree(8 * Vmc, -5.f);
  tlogits_tree[0 * Vmc + 1] = 4.f;  // root picks alt child 6 (tok=1)
  tlogits_tree[6 * Vmc + 2] = 4.f;  // node 6 picks beam child 7 (tok=2)
  tlogits_tree[7 * Vmc + 9] = 4.f;  // bonus token 9
  const d::SamplingConfig gcfg{.temperature = 0.0f, .seed = 12345};
  const auto gres = d::verify_tree_rejection(tree_toks, parents, 8, tlogits_tree.data(), nullptr, Vmc, gcfg, 0);
  if (gres.path != std::vector<int>{0, 6, 7} || gres.emitted != std::vector<int32_t>{1, 2, 9} ||
      gres.accepted_drafts != 2)
    throw std::runtime_error("temp==0 greedy parity diverged");

  std::cout << "DSpark Fix #3 stochastic Leviathan/Chen: analytical_err(chain=" << max_chain_err
            << ", tree=" << max_tree_err << "), MC TV=" << tv << ", tau(stoch=" << tau_stoch
            << " vs greedy=" << tau_greedy << ", lift=+" << (tau_stoch - tau_greedy) << "), temp=0 greedy bit-exact\n";
}

// Verify Fix #4: unpadded B=1 DICE verification (zero dummy verify rows) and
// online 2-parameter NNLS DraftCost fit + dynamic draft length/tree size selection.
static void check_unpadded_dice_and_nnls() {
  namespace d = xenithium::arch::deepseek41;

  // 1. Online DraftCostNNLS exact fit, KKT non-negativity, and dynamic depth/tree selection.
  d::DraftCostNNLS nnls(1.0);  // decay=1.0 for exact noiseless fit test
  for (int r : {1, 3, 6, 8, 12, 16}) nnls.observe(r, 10.2 + 0.45 * double(r));
  if (!nnls.calibrated() || std::abs(nnls.c0() - 10.2) > 1e-6 || std::abs(nnls.c1() - 0.45) > 1e-6)
    throw std::runtime_error("DraftCostNNLS exact linear fit mismatch");

  // Adversarial decreasing latencies (unconstrained OLS gives c1 < 0): NNLS must enforce c0 >= 0, c1 >= 0.
  d::DraftCostNNLS nnls_neg_slope(1.0);
  nnls_neg_slope.observe(1, 12.0);
  nnls_neg_slope.observe(8, 10.0);
  if (nnls_neg_slope.c0() < 0.0 || nnls_neg_slope.c1() < 0.0 || nnls_neg_slope.c1() > 1e-9)
    throw std::runtime_error("DraftCostNNLS violated non-negativity on negative slope");

  // Adversarial steep slope (unconstrained OLS gives c0 < 0): NNLS must clamp c0 == 0, c1 > 0.
  d::DraftCostNNLS nnls_neg_int(1.0);
  nnls_neg_int.observe(4, 2.0);
  nnls_neg_int.observe(8, 10.0);
  if (nnls_neg_int.c0() != 0.0 || !(nnls_neg_int.c1() > 0.0))
    throw std::runtime_error("DraftCostNNLS violated non-negativity on negative intercept");

  // Regime comparison: expensive marginal rows shrink depth/tree; cheap marginal rows widen depth/tree.
  d::DraftCostNNLS expensive(1.0), cheap(1.0);
  for (int r : {1, 4, 8, 16}) {
    expensive.observe(r, 8.0 + 3.0 * double(r));
    cheap.observe(r, 10.0 + 0.12 * double(r));
  }
  const float chain_p[5] = {0.75f, 0.65f, 0.50f, 0.35f, 0.25f};
  const int d_exp = expensive.pick_chain_depth(chain_p, 5, 1.2);
  const int d_chp = cheap.pick_chain_depth(chain_p, 5, 1.2);
  if (!(d_chp > d_exp)) throw std::runtime_error("DraftCostNNLS failed to adapt chain depth to marginal cost");

  float tree_cum[16];
  tree_cum[0] = 1.0f;
  for (int i = 1; i < 16; ++i) tree_cum[i] = 0.60f * std::pow(0.78f, float(i - 1));
  const int r_exp = expensive.pick_tree_nodes(tree_cum, 16, 1.2);
  const int r_chp = cheap.pick_tree_nodes(tree_cum, 16, 1.2);
  if (!(r_chp > r_exp) || r_chp < 12)
    throw std::runtime_error("DraftCostNNLS failed to adapt tree budget to marginal cost");

  // 2. DSparkSchedule unpadded B=1 DICE verify: DICE trims to 2 drafts -> verify runs exact 3 rows (no padding to 6!).
  struct UnpadMock {
    struct Cfg { int vocab = 64; } cfg;
    const Cfg &config() const { return cfg; }
    int64_t capacity() const { return 128; }
    int step_rows_cap() const { return 32; }
    int draft_depth() const { return 5; }
    bool tree_enabled() const { return true; }
    int64_t position(int) const { return pos; }
    int64_t pos = 0;
    int last_verify_width = 0, verify_calls = 0;
    std::vector<int32_t> last_picks;
    std::vector<d::DraftRow> draft_batch(const std::vector<int> &, const std::vector<int32_t> &, int depth) {
      d::DraftRow r;
      for (int j = 0; j < depth; ++j) {
        r.ids.push_back(10 + j);
        r.alternate.push_back(20 + j);
        r.confidence.push_back(j < 2 ? 0.85f : 0.005f);  // DICE cuts at j=2
      }
      return {r};
    }
    void verify_batch(const std::vector<int> &, const int32_t *toks, int width) {
      ++verify_calls;
      last_verify_width = width;
      pos += width;
      last_picks.assign(toks, toks + width);
    }
    void verify_tree(int, const int32_t *, int, int) {}
    void accept_tree(int, int, bool) {}
    void discard_suffix(int n, int) { pos -= n; }
    std::vector<int32_t> tokens(int rows) const { return {last_picks.begin(), last_picks.begin() + rows}; }
    void logits(int rows, std::vector<float> &out) { out.assign(static_cast<size_t>(rows) * cfg.vocab, 0.f); }
  };

  UnpadMock um;
  d::DSparkSchedule<UnpadMock> sched(um, 1, {.cutoff = 0.02f, .varlen = 1});
  sched.begin(0);
  const auto ids = sched.first(0, 4, 5, 1);
  if (ids.size() != 2) throw std::runtime_error("DICE did not truncate low-confidence tail");
  const int32_t short_chain[3] = {4, ids[0], ids[1]};
  sched.verify({{0, short_chain, 3}});
  if (um.last_verify_width != 3 || um.pos != 3)
    throw std::runtime_error("Unpadded B=1 DICE verify still padded dummy rows");
  int32_t got_picks[3];
  sched.picks(3, got_picks);
  sched.accept({{3, got_picks, 0}});
  if (um.pos != 3) throw std::runtime_error("Unpadded B=1 DICE accept position mismatch");

  // Legacy opt.varlen=0 check for backwards compatibility.
  UnpadMock pm;
  d::DSparkSchedule<UnpadMock> legacy_sched(pm, 1, {.cutoff = 0.02f, .varlen = 0});
  legacy_sched.begin(0);
  const auto lids = legacy_sched.first(0, 4, 5, 1);
  const int32_t lchain[3] = {4, lids[0], lids[1]};
  legacy_sched.verify({{0, lchain, 3}});
  if (pm.last_verify_width != 6 || pm.pos != 6)
    throw std::runtime_error("Legacy padded B=1 DICE mode mismatch");

  std::cout << "DSpark Fix #4 unpadded B=1 DICE + DraftCostNNLS: verify_width=3 (vs legacy 6), "
            << "NNLS fit=(c0=" << nnls.c0() << ", c1=" << nnls.c1() << "), depth(exp=" << d_exp
            << ", cheap=" << d_chp << "), tree(exp=" << r_exp << ", cheap=" << r_chp << ")\n";
}

// Verify P5-D Markov prefilter floor hardening: positive XEN_DSPARK_MARKOV_TOPK (16/32)
// resolves to the 64-tile budget (>= 16-tile / 256-token floor), direct calls clamp >= 16 tiles,
// M=4 beam trees recover conditional bigram winners outside top-2 tiles with tau >= 3.0, and
// non-finite (-inf/NaN) logits never poison LSE softmax or beam sorting.
static void check_markov_prefilter_floor() {
  namespace k = xenithium::kernels;
  using namespace xenithium::arch::deepseek41::spark;

  static_assert(markov_prefilter_min == 16 && markov_prefilter_max == 64);
  if (markov_prefilter_tiles_from_env(0) != 0 || markov_prefilter_tiles_from_env(-8) != 0 ||
      markov_prefilter_tiles_from_env(1) != 64 || markov_prefilter_tiles_from_env(16) != 64 ||
      markov_prefilter_tiles_from_env(32) != 64 || markov_prefilter_tiles_from_env(256) != 64 ||
      markov_prefilter_tiles_from_env(1024) != 64 || markov_prefilter_tiles_from_env(4096) != 64)
    throw std::runtime_error("markov_prefilter_tiles_from_env violated 64-tile floor");

  if (markov_prefilter_clamp(0, 1024) != 0 || markov_prefilter_clamp(-4, 1024) != 0 ||
      markov_prefilter_clamp(1, 1024) != 16 || markov_prefilter_clamp(2, 1024) != 16 ||
      markov_prefilter_clamp(15, 1024) != 16 || markov_prefilter_clamp(16, 1024) != 16 ||
      markov_prefilter_clamp(32, 1024) != 32 || markov_prefilter_clamp(64, 1024) != 64 ||
      markov_prefilter_clamp(128, 1024) != 64 || markov_prefilter_clamp(32, 8) != 8 ||
      markov_prefilter_clamp(1, 8) != 8)
    throw std::runtime_error("markov_prefilter_clamp violated [16, 64] bounds");

  // Place conditional bigram winners in tile ranks 24..43 (pruned by old 1-2 tile TOPK=16/32,
  // preserved by 64-tile floor) so M=4 beam expansion recovers exact full-vocab tree with tau >= 3.0.
  constexpr int vocab = 2048, depth = 5, width = markov_width;  // 128 tiles
  std::vector<uint16_t> w1(static_cast<size_t>(vocab) * width, 0);
  std::vector<uint16_t> w2(static_cast<size_t>(vocab) * width, 0);
  auto set_edge = [&](int from, int to, int channel, float strength) {
    w1[static_cast<size_t>(from) * width + channel] = k::bf16_bits(1.f);
    w2[static_cast<size_t>(to) * width + channel] = k::bf16_bits(strength);
  };
  const int32_t anchor = 5;
  const int main_tok[depth] = {400, 464, 528, 592, 656};  // tiles 25, 29, 33, 37, 41
  const int alt_tok[depth] = {416, 480, 544, 608, 672};   // tiles 26, 30, 34, 38, 42
  set_edge(anchor, main_tok[0], 0, 5.2f);
  set_edge(anchor, alt_tok[0], 0, 4.9f);
  for (int r = 0; r < depth - 1; ++r) {
    set_edge(main_tok[r], main_tok[r + 1], r + 1, 5.6f);
    set_edge(alt_tok[r], alt_tok[r + 1], r + 8, 5.4f);
  }
  std::vector<int8_t> w2_packed;
  std::vector<float> w2_scale;
  quantize_pack_markov_w2(w2.data(), vocab, w2_packed, w2_scale);

  std::vector<float> logits(static_cast<size_t>(depth) * vocab, -20.f);
  for (int r = 0; r < depth; ++r) {
    float *rl = logits.data() + static_cast<size_t>(r) * vocab;
    // 20 distractor tiles (tiles 0..19) outrank conditional winners in raw logits alone.
    for (int t = 0; t < 20; ++t) rl[t * 16] = 2.6f - 0.02f * float(t);
    rl[main_tok[r]] = 1.8f;
    rl[alt_tok[r]] = 1.6f;
  }

  MarkovBeamTree tree_full{}, tree_16{}, tree_32{};
  std::vector<int32_t> full_ids, ids_16, ids_32, full_alt, alt_16, alt_32;
  markov_beam_expand_ref(anchor, depth, vocab, w1.data(), w2_packed.data(), w2_scale.data(), logits.data(),
                         0, 16, MarkovSampleParams{}, tree_full, &full_ids, &full_alt);
  markov_beam_expand_ref(anchor, depth, vocab, w1.data(), w2_packed.data(), w2_scale.data(), logits.data(),
                         markov_prefilter_tiles_from_env(16), 16, MarkovSampleParams{}, tree_16, &ids_16, &alt_16);
  markov_beam_expand_ref(anchor, depth, vocab, w1.data(), w2_packed.data(), w2_scale.data(), logits.data(),
                         markov_prefilter_tiles_from_env(32), 16, MarkovSampleParams{}, tree_32, &ids_32, &alt_32);

  if (tree_full.count != 16 || tree_16.count != 16 || tree_32.count != 16)
    throw std::runtime_error("MARKOV_TOPK=16/32 floor failed to emit 16-node beam tree");
  if (ids_16 != full_ids || ids_32 != full_ids || alt_16 != full_alt || alt_32 != full_alt)
    throw std::runtime_error("MARKOV_TOPK=16/32 diverged from full-vocab conditional bigram winners");
  for (int r = 0; r < depth; ++r)
    if (ids_16[r] != main_tok[r]) throw std::runtime_error("MARKOV_TOPK=16/32 lost conditional bigram chain");
  for (int i = 0; i < 16; ++i) {
    if (tree_16.ids[i] != tree_full.ids[i] || tree_16.parent[i] != tree_full.parent[i] ||
        tree_32.ids[i] != tree_full.ids[i] || tree_32.parent[i] != tree_full.parent[i])
      throw std::runtime_error("MARKOV_TOPK=16/32 beam tree topology diverged from full vocab");
  }
  double tau_greedy = 1.0;
  for (int i = 1; i < tree_16.count; ++i) tau_greedy += static_cast<double>(tree_16.cum_prob[i]);
  if (!(tau_greedy >= 3.0))
    throw std::runtime_error("MARKOV_TOPK=16/32 M=4 beam tree expected tau below 3.0");

  // Stochastic mode parity with XEN_DSPARK_MARKOV_TOPK=16/32.
  const MarkovSampleParams sp{0x20261221ull, 17ull, 1.0f};
  MarkovBeamTree st_full{}, st_16{};
  markov_beam_expand_ref(anchor, depth, vocab, w1.data(), w2_packed.data(), w2_scale.data(), logits.data(),
                         0, 16, sp, st_full);
  markov_beam_expand_ref(anchor, depth, vocab, w1.data(), w2_packed.data(), w2_scale.data(), logits.data(),
                         markov_prefilter_tiles_from_env(16), 16, sp, st_16);
  if (st_16.count != st_full.count || st_16.count != 16)
    throw std::runtime_error("Stochastic MARKOV_TOPK=16 beam tree node count mismatch");
  for (int i = 0; i < 16; ++i)
    if (st_16.ids[i] != st_full.ids[i] || st_16.parent[i] != st_full.parent[i])
      throw std::runtime_error("Stochastic MARKOV_TOPK=16 beam tree diverged from full vocab");

  // Direct sub-16 prefilter request is clamped up to 16 tiles (256 tokens/card floor) and recovers tile 10 winners.
  std::vector<float> logits_floor(static_cast<size_t>(depth) * vocab, -20.f);
  for (int r = 0; r < depth; ++r) {
    float *rl = logits_floor.data() + static_cast<size_t>(r) * vocab;
    for (int t = 0; t < 10; ++t) rl[t * 16] = 2.4f - 0.02f * float(t);
    rl[main_tok[r]] = 1.8f;  // tile rank 10 (inside 16-tile floor, outside 2 tiles)
    rl[alt_tok[r]] = 1.6f;   // tile rank 11
  }
  MarkovBeamTree tree_clamp{};
  std::vector<int32_t> clamp_ids;
  markov_beam_expand_ref(anchor, depth, vocab, w1.data(), w2_packed.data(), w2_scale.data(), logits_floor.data(),
                         2, 16, MarkovSampleParams{}, tree_clamp, &clamp_ids);
  for (int r = 0; r < depth; ++r)
    if (clamp_ids[r] != main_tok[r]) throw std::runtime_error("markov_beam_expand_ref failed 16-tile floor clamp");

  // Non-finite (-INFINITY and NAN) logit resilience: finite probabilities and uncorrupted winners.
  std::vector<float> logits_nf = logits;
  for (int r = 0; r < depth; ++r) {
    float *rl = logits_nf.data() + static_cast<size_t>(r) * vocab;
    rl[main_tok[r] + 1] = -std::numeric_limits<float>::infinity();
    rl[main_tok[r] + 2] = std::numeric_limits<float>::quiet_NaN();
    rl[1] = std::numeric_limits<float>::quiet_NaN();
  }
  MarkovBeamTree tree_nf{};
  std::vector<int32_t> nf_ids;
  markov_beam_expand_ref(anchor, depth, vocab, w1.data(), w2_packed.data(), w2_scale.data(), logits_nf.data(),
                         markov_prefilter_tiles_from_env(16), 16, MarkovSampleParams{}, tree_nf, &nf_ids);
  if (tree_nf.count != 16 || nf_ids != full_ids)
    throw std::runtime_error("Non-finite logits corrupted Markov beam winners");
  for (int i = 0; i < tree_nf.count; ++i)
    if (!std::isfinite(tree_nf.step_prob[i]) || !std::isfinite(tree_nf.cum_prob[i]) ||
        tree_nf.step_prob[i] < 0.f || tree_nf.cum_prob[i] < 0.f)
      throw std::runtime_error("Non-finite logits poisoned Markov beam LSE probabilities");

  std::cout << "DSpark P5-D MARKOV_TOPK floor (16/32 -> 64 tiles, clamp >= 16 tiles): M=4 beam Tree-16 exact vs full vocab, "
            << "tau=" << tau_greedy << " (>= 3.0), -inf/NaN LSE hardened\n";
}

// Every tap contributes to every output. Taking a single contiguous slice
// of the input would pair two of the taps with the wrong feature channels.
template <int cards>
static void check_features() {
  using namespace xenithium::arch::deepseek41::spark;
  namespace m = xenithium::model;
  constexpr int slice = H / cards, inter = 2304 / cards;
  constexpr int width = DSpark::taps * H, local = DSpark::taps * slice;
  std::vector<uint8_t> raw(width / 32 * 34), packed(raw.size() / cards);
  DSpark::Row x(width), w(width), x_c(local);
  for (int b = 0; b < width / 32; ++b) {
    raw[b * 34 + 1] = 0x38;
    for (int i = 0; i < 32; ++i) {
      raw[b * 34 + 2 + i] = uint8_t((b * 7 + i) % 19 - 9);
      x[32 * b + i] = float((b * 3 + i) % 11 - 5);
    }
  }
  m::gguf_dequant_row(m::GgmlType::q8_0, raw.data(), w.data(), width);
  const float ref = std::inner_product(w.begin(), w.end(), x.begin(), 0.f);
  float sum = 0;
  for (int c = 0; c < cards; ++c) {
    Shard{{raw.data(), 8, 1, width}, c, Split::taps, cards}.pack(packed.data());
    for (int tap = 0; tap < DSpark::taps; ++tap)
      std::copy_n(x.data() + tap * H + c * slice, slice, x_c.data() + tap * slice);
    float y;
    xenithium::kernels::i2_q8_gemv_ref(1, x_c.data(), local, packed.data(), 0, 1, local, &y, 1, 0);
    sum += y;
  }
  if (sum != ref) throw std::runtime_error("sharded three-tap Q8 projection");

  // The TP split repeats inside every expert, including the last row.
  constexpr int count = 3;
  raw.resize(count * cards * inter * 17);
  for (size_t i = 0; i < raw.size(); ++i) raw[i] = uint8_t(i * 37 + i / 257);
  packed.resize(raw.size() / cards);
  for (int c = 0; c < cards; ++c) {
    Shard{{raw.data(), 39, count * cards * inter, 32}, c, Split::experts, cards}.pack(packed.data());
    for (int e = 0; e < count; ++e)
      if (std::memcmp(raw.data() + (e * cards + c) * inter * 17, packed.data() + e * inter * 17, inter * 17))
        throw std::runtime_error("MXFP4 gate/up expert split");
  }
  std::cout << "DSpark TP" << cards << " three-tap Q8 projection max_abs_diff=0, MXFP4 expert slices exact\n";
}

// Model the XOR merges with the same FP32 key and BF16 payload as
// the device. The synthetic target returns zero logits to isolate the chain.
template <int cards>
static std::vector<int32_t> sharded_chain(const std::string &path, int anchor, int depth) {
  using namespace xenithium::arch::deepseek41::spark;
  namespace m = xenithium::model;
  File file(path);
  constexpr int local_vocab = DSpark::vocab / cards;
  std::vector<uint8_t> w1[cards], w2[cards];
  for (int c = 0; c < cards; ++c) {
    auto pack = [&](const char *name, std::vector<uint8_t> &dst) {
      const Shard shard{file.tensors.at(name), c, Split::rows, cards};
      dst.resize(shard.bytes());
      shard.pack(dst.data());
    };
    pack("markov_w1.weight", w1[c]);
    pack("markov_w2.weight", w2[c]);
  }
  std::vector<int32_t> result;
  for (int r = 0; r < depth; ++r) {
    float latent[256], weight[256];
    m::gguf_dequant_row(m::GgmlType::bf16, w1[anchor / local_vocab].data() + anchor % local_vocab * 512, latent, 256);
    uint64_t best[cards]{};
    for (int c = 0; c < cards; ++c)
      for (int i = 0; i < local_vocab; ++i) {
        m::gguf_dequant_row(m::GgmlType::bf16, w2[c].data() + i * 512, weight, 256);
        const float dot = std::inner_product(weight, weight + 256, latent, 0.f);
        best[c] = std::max(best[c], markov_key(dot, c * local_vocab + i));
      }
    for (int hop = 1; hop < cards; hop *= 2)
      for (int c = 0; c < cards; ++c) best[c] = std::max(best[c], best[c ^ hop]);
    anchor = static_cast<int>(0xfffffffeu - uint32_t(best[0]));
    result.push_back(anchor);
  }
  return result;
}

// Verify P7-B: EcoSpec R=1..64 expert-locality tree scoring + valid parent invariants,
// GPU confidence early-exit (beam + chain), candidate-space exact stochastic rejection,
// and Saguaro/PEARL zero-bubble async pre-drafting pipeline.
static void check_p7b_ecospec_async_early_exit() {
  namespace d = xenithium::arch::deepseek41;
  namespace k = xenithium::kernels;
  using namespace xenithium::arch::deepseek41::spark;

  // 1. EcoSpec expert-locality tree selection across R = 1, 8, 16, 32, 48, 64.
  d::DraftCostNNLS cost(1.0, 8.0, 0.30, 0.10, 384, 6);
  std::vector<MarkovBeamCand> pool;
  pool.push_back({100, -1, 0, 0, 1.f, 1.f, 0.f});
  // Depth-1 children off root (0): valid distribution summing to 1.00, all above depth-2 cum_probs.
  pool.push_back({10, 0, 1, 0, 0.28f, 0.280f, 1.f});
  pool.push_back({11, 0, 1, 1, 0.26f, 0.260f, 0.8f});
  pool.push_back({12, 0, 1, 2, 0.24f, 0.240f, 0.5f});
  pool.push_back({13, 0, 1, 3, 0.22f, 0.220f, 0.3f});
  // Depth-2 (exact cum_prob = parent.cum_prob * step_prob): branch 11 -> 20 (shared with 10 -> 20)
  // competes head-to-head against isolated branch 12 -> 999 with higher raw cum_prob (0.204 vs 0.195).
  pool.push_back({20, 1, 2, 0, 0.75f, 0.210f, 0.9f});
  pool.push_back({20, 2, 2, 0, 0.75f, 0.195f, 0.85f});   // shares token 20 at depth 2 -> phi = 0.35
  pool.push_back({999, 3, 2, 0, 0.85f, 0.204f, 0.86f});  // isolated token 999 -> phi = 1.0
  // Expand pool to > 80 valid candidates across depths 2..5 to exercise R = 64 selection.
  for (int p = 1; p < 22 && pool.size() < 88; ++p) {
    for (int s = 0; s < 4 && pool.size() < 88; ++s) {
      if (p <= 3 && s == 0) continue;  // already added depth-2 child 0 above
      const int32_t tok = (s == 0) ? 20 : static_cast<int32_t>(300 + p * 7 + s);
      const float cp = std::max(0.005f, pool[static_cast<size_t>(p)].cum_prob * (0.45f - 0.08f * float(s)));
      pool.push_back({tok, static_cast<int16_t>(p), static_cast<int8_t>(pool[static_cast<size_t>(p)].depth + 1),
                      static_cast<int8_t>(s), 0.3f, cp, 0.1f});
    }
  }
  // On a 7-node budget (root + 4 depth-1 + 1->20 + 1 shootout slot): raw cum_prob picks isolated 3->999,
  // while EcoSpec prefers shared-token 2->20 in both greedy and draw-order-preserving stochastic modes.
  MarkovBeamTree raw7{};
  build_markov_beam_tree(pool.data(), 8, 100, 7, raw7, false);
  bool raw_isolated = false;
  for (int r = 1; r < raw7.count; ++r) raw_isolated |= (raw7.ids[r] == 999);
  if (!raw_isolated) throw std::runtime_error("Raw beam baseline did not pick higher-cum_prob isolated branch");
  for (bool stoch : {false, true}) {
    d::EcoSpecTree eco7{};
    d::select_ecospec_tree(pool.data(), 8, 100, 7, cost, eco7, stoch);
    bool picked_shared = false, picked_isolated = false;
    for (int r = 1; r < eco7.count; ++r) {
      if (eco7.ids[r] == 20 && eco7.parent[r] == 2) picked_shared = true;
      if (eco7.ids[r] == 999) picked_isolated = true;
    }
    if (!picked_shared || picked_isolated)
      throw std::runtime_error("EcoSpec failed to prefer shared-token branch over isolated higher-cost branch");
  }

  for (int R : {1, 8, 16, 32, 48, 64}) {
    for (bool stoch : {false, true}) {
      d::EcoSpecTree tree{};
      d::select_ecospec_tree(pool.data(), static_cast<int>(pool.size()), 100, R, cost, tree, stoch);
      if (tree.count != R || tree.ids[0] != 100 || tree.parent[0] != -1)
        throw std::runtime_error("EcoSpec R=1..64 tree root or count invalid");
      const auto checked = d::NativeTreeMask::from_parents(tree.parent, tree.count);
      for (int r = 1; r < tree.count; ++r) {
        if (tree.parent[r] < 0 || tree.parent[r] >= r || tree.mask.tree_mask[r] != checked.tree_mask[r])
          throw std::runtime_error("EcoSpec parent-index or NativeTreeMask invariant violated");
      }
    }
  }

  // 2. GPU confidence early-exit host mirror: flat/low-confidence beam stops before depth=5;
  // high-confidence beam runs full depth=5; chain early-exit skips wire steps when all slots drop below cutoff.
  constexpr int vocab = 256, depth = 5, width = markov_width;
  std::vector<uint16_t> w1(static_cast<size_t>(vocab) * width, 0);
  std::vector<uint16_t> w2(static_cast<size_t>(vocab) * width, 0);
  std::vector<int8_t> w2_packed;
  std::vector<float> w2_scale;
  quantize_pack_markov_w2(w2.data(), vocab, w2_packed, w2_scale);
  std::vector<float> flat_logits(static_cast<size_t>(depth) * vocab, 0.f);  // uniform 1/256 = 0.0039 < 0.02!
  MarkovBeamTree flat_tree{};
  int stopped_flat = 0;
  markov_beam_expand_ref(1, depth, vocab, w1.data(), w2_packed.data(), w2_scale.data(), flat_logits.data(),
                         markov_prefilter_max, 16, MarkovSampleParams{0ull, 0ull, 0.f, 0.02f}, flat_tree,
                         nullptr, nullptr, nullptr, &stopped_flat);
  if (stopped_flat != 1 || flat_tree.count > 5)
    throw std::runtime_error("GPU beam confidence early-exit did not stop at depth 1 on flat logits");

  // TP4 butterfly LSE combine must be bit-identical across all 4 card merge orders
  // (prevents cross-card active_beams divergence and PickWire deadlock on early-exit).
  {
    const float inf = std::numeric_limits<float>::infinity();
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const float m_cases[8][4] = {
        {8.125f, 8.125f, 7.75f, 9.03125f},
        {-0.0f, 0.0f, 0.0f, -0.0f},
        {12.34567f, 11.98765f, 12.11111f, 12.22222f},
        {-inf, 3.5f, -inf, 3.5f},
        {-inf, -inf, -inf, -inf},
        {nan, 2.25f, 2.25f, nan},
        {0.1234567f, 0.1234568f, 0.1234566f, 0.1234569f},
        {-40.f, -41.f, -39.5f, -40.5f},
    };
    const float s_cases[8][4] = {
        {17.3f, 29.1f, 41.7f, 11.9f},
        {5.25f, 5.25f, 5.25f, 5.25f},
        {134.125f, 89.33333f, 211.77777f, 64.99999f},
        {0.f, 12.5f, 0.f, 19.25f},
        {0.f, 0.f, 0.f, 0.f},
        {1.f, 8.75f, 8.75f, 2.f},
        {98.12345f, 98.12346f, 98.12344f, 98.12347f},
        {3.14159f, 2.71828f, 1.61803f, 1.41421f},
    };
    for (int t = 0; t < 8; ++t) {
      float h1m[4], h1s[4], h2m[4], h2s[4];
      for (int c = 0; c < 4; ++c) {
        h1m[c] = m_cases[t][c];
        h1s[c] = s_cases[t][c];
        beam_combine_lse_host(h1m[c], h1s[c], m_cases[t][c ^ 1], s_cases[t][c ^ 1]);
      }
      for (int c = 0; c < 4; ++c) {
        h2m[c] = h1m[c];
        h2s[c] = h1s[c];
        beam_combine_lse_host(h2m[c], h2s[c], h1m[c ^ 2], h1s[c ^ 2]);
      }
      for (int c = 1; c < 4; ++c) {
        if (std::bit_cast<uint32_t>(h2m[c]) != std::bit_cast<uint32_t>(h2m[0]) ||
            std::bit_cast<uint32_t>(h2s[c]) != std::bit_cast<uint32_t>(h2s[0]))
          throw std::runtime_error("TP4 butterfly beam_combine_lse diverged across cards");
      }
    }
  }

  const float chain_conf[2 * 5] = {0.85f, 0.60f, 0.01f, 0.90f, 0.90f, 0.75f, 0.005f, 0.80f, 0.80f, 0.80f};
  const float cutoffs[2] = {0.02f, 0.02f};
  std::vector<int> slot_steps;
  std::vector<float> out_conf;
  const int wire_steps = markov_chain_early_exit_ref(2, 5, chain_conf, cutoffs, slot_steps, out_conf);
  if (wire_steps != 2 || slot_steps != std::vector<int>{2, 1} || out_conf[2] != 0.01f || out_conf[3] != 0.f)
    throw std::runtime_error("GPU chain confidence early-exit mirror mismatch");

  // 3. Candidate-space exact Leviathan/Chen rejection matches dense full-vocab rejection identically.
  constexpr int Vc = 16;
  const int par_c[4] = {-1, 0, 1, 0};
  const int32_t tok_c[4] = {0, 1, 2, 3};
  std::vector<float> dense_logits(4 * Vc), dense_q(4 * Vc, 0.f);
  std::vector<int32_t> cand_ids(4 * Vc);
  std::vector<float> cand_vals(4 * Vc);
  std::vector<std::vector<std::pair<int32_t, float>>> sparse_q(4);
  for (int r = 0; r < 4; ++r) {
    float zq = 0.f;
    for (int v = 0; v < Vc; ++v) {
      const float lg = 3.0f - 0.3f * float((v + r) % Vc);
      dense_logits[static_cast<size_t>(r) * Vc + v] = lg;
      cand_ids[static_cast<size_t>(r) * Vc + v] = v;
      cand_vals[static_cast<size_t>(r) * Vc + v] = lg;
      const float qv = std::exp(lg - 3.0f);
      dense_q[static_cast<size_t>(r) * Vc + v] = qv;
      zq += qv;
    }
    for (int v = 0; v < Vc; ++v) {
      dense_q[static_cast<size_t>(r) * Vc + v] /= zq;
      sparse_q[static_cast<size_t>(r)].push_back({v, dense_q[static_cast<size_t>(r) * Vc + v]});
    }
  }
  for (float temp : {0.0f, 0.7f, 1.0f}) {
    const d::SamplingConfig cfg{.temperature = temp, .top_k = 8, .top_p = 0.9f, .seed = 0x7777ull};
    const auto rd = d::verify_tree_rejection(tok_c, par_c, 4, dense_logits.data(), dense_q.data(), Vc, cfg, 11);
    const auto rc = d::verify_tree_rejection_cands(tok_c, par_c, 4, cand_ids.data(), cand_vals.data(), Vc, sparse_q, cfg, 11);
    if (rd.path != rc.path || rd.emitted != rc.emitted || rd.accepted_drafts != rc.accepted_drafts)
      throw std::runtime_error("verify_tree_rejection_cands diverged from dense verify_tree_rejection");
  }

  // 4. Saguaro/PEARL zero-bubble async pre-drafting through DSparkSchedule (100% greedy hits + safe miss fallback).
  struct AsyncDraftMock {
    static uint64_t mix(uint64_t h, int32_t t) {
      h ^= uint64_t(uint32_t(t)) + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2);
      return h * 0xbf58476d1ce4e5b9ull;
    }
    static int32_t pick(uint64_t h) { return int32_t(1 + ((h >> 17) % 509)); }
    struct Cfg { int vocab = 512; } cfg;
    const Cfg &config() const { return cfg; }
    int64_t capacity() const { return 256; }
    int step_rows_cap() const { return 64; }
    int draft_depth() const { return 5; }
    bool tree_enabled() const { return false; }
    int64_t position(int sl) const { return static_cast<int64_t>(hist[sl].size()) - 1; }
    std::vector<uint64_t> hist[2]{{0x1111222233334444ull}, {0x5555666677778888ull}};
    std::vector<int32_t> last_picks;
    std::vector<d::DraftRow> pending;
    int sync_drafts = 0, async_submits = 0;

    d::DraftRow make_row(uint64_t base_h, int32_t anchor, int depth) const {
      d::DraftRow r;
      uint64_t h = mix(base_h, anchor);
      for (int j = 0; j < depth; ++j) {
        const int32_t tok = pick(h);
        r.ids.push_back(tok);
        r.alternate.push_back((tok % 509) + 1);
        r.confidence.push_back(0.92f);
        h = mix(h, tok);
      }
      return r;
    }
    void submit_draft_async(const std::vector<int> &slots, const std::vector<int32_t> &anchors,
                            const std::vector<int64_t> &positions, int depth) {
      ++async_submits;
      pending.clear();
      for (size_t i = 0; i < slots.size(); ++i)
        pending.push_back(make_row(hist[slots[i]].at(static_cast<size_t>(positions[i])), anchors[i], depth));
    }
    std::vector<d::DraftRow> take_draft_async(const std::vector<int> &, int) { return std::exchange(pending, {}); }
    std::vector<d::DraftRow> draft_batch(const std::vector<int> &slots, const std::vector<int32_t> &anchors, int depth) {
      ++sync_drafts;
      std::vector<d::DraftRow> out;
      for (size_t i = 0; i < slots.size(); ++i) out.push_back(make_row(hist[slots[i]].back(), anchors[i], depth));
      return out;
    }
    void verify_batch(const std::vector<int> &slots, const int32_t *toks, int width) {
      last_picks.clear();
      for (size_t i = 0; i < slots.size(); ++i) {
        for (int j = 0; j < width; ++j) {
          hist[slots[i]].push_back(mix(hist[slots[i]].back(), toks[i * width + j]));
          last_picks.push_back(pick(hist[slots[i]].back()));
        }
      }
    }
    void discard_suffix(int n, int sl) { hist[sl].resize(hist[sl].size() - static_cast<size_t>(n)); }
    std::vector<int32_t> tokens(int rows) const { return {last_picks.begin(), last_picks.begin() + rows}; }
    void logits(int, std::vector<float> &) {}
  };
  AsyncDraftMock am;
  d::DSparkSchedule<AsyncDraftMock> asched(am, 2, {});
  asched.begin(0);
  int32_t a0 = 9;
  auto dr = asched.first(0, a0, 5, 1);  // 1 sync draft for initial proposals
  for (int step = 0; step < 6; ++step) {
    std::vector<int32_t> seg{a0};
    seg.insert(seg.end(), dr.begin(), dr.end());
    asched.verify({{0, seg.data(), static_cast<int>(seg.size())}});
    std::vector<int32_t> pks(seg.size());
    asched.picks(static_cast<int>(seg.size()), pks.data());
    int keep = 1;
    while (keep < static_cast<int>(seg.size()) && pks[static_cast<size_t>(keep - 1)] == seg[static_cast<size_t>(keep)]) ++keep;
    a0 = pks[static_cast<size_t>(keep - 1)];
    dr = asched.accept({{keep, pks.data(), 5}})[0];
  }
  if (am.sync_drafts != 1 || asched.async_draft_hits() != 6 || asched.async_draft_misses() != 0)
    throw std::runtime_error("Saguaro/PEARL async pre-drafting did not achieve 100% zero-bubble hit rate");

  std::cout << "DSpark P7-B: EcoSpec R=1..64 trees, GPU early-exit (beam+chain), cands rejection parity, "
            << "and async pre-draft (hits=" << asched.async_draft_hits() << "/6, sync=" << am.sync_drafts << ")\n";
}

// Verify P12-A: marginal step_prob beam early-exit (no premature depth-2/3 starvation),
// greedy Beam-0 depth-5 reservation + calibrated depth scoring (beam16 strictly dominates lin4/lin5),
// lossless suffix tree fusion & depth > 5 leaf extension, canonical {6,8,12,16} EcoSpec buckets,
// and smart async pre-draft skip when a lookup suffix match is already present.
static void check_p12a_beam16_turbo() {
  namespace d = xenithium::arch::deepseek41;
  namespace k = xenithium::kernels;
  using namespace xenithium::arch::deepseek41::spark;

  // 1. Moderate-confidence logits (step_prob ~ 0.30 => cum_prob^4 ~ 0.008 < 0.02) must NOT stop early
  // under default conf_cutoff = 0.02f, and must preserve the full depth-5 main chain inside 16 nodes.
  constexpr int vocab = 256, depth = 5, width = markov_width;
  std::vector<uint16_t> w1(static_cast<size_t>(vocab) * width, 0);
  std::vector<uint16_t> w2(static_cast<size_t>(vocab) * width, 0);
  auto set_edge = [&](int from, int to, int ch, float strength) {
    w1[static_cast<size_t>(from) * width + ch] = k::bf16_bits(1.f);
    w2[static_cast<size_t>(to) * width + ch] = k::bf16_bits(strength);
  };
  const int main_seq[depth] = {10, 20, 30, 40, 50};
  const int alt_seq[depth] = {11, 21, 31, 41, 51};
  set_edge(7, 10, 0, 1.5f);
  set_edge(7, 11, 0, 1.3f);
  for (int r = 1; r < depth; ++r) {
    set_edge(main_seq[r - 1], main_seq[r], r, 1.5f);
    set_edge(alt_seq[r - 1], alt_seq[r], 8 + r, 1.5f);
  }
  std::vector<int8_t> w2_packed;
  std::vector<float> w2_scale;
  quantize_pack_markov_w2(w2.data(), vocab, w2_packed, w2_scale);
  std::vector<float> mod_logits(static_cast<size_t>(depth) * vocab, 0.f);
  for (int r = 0; r < depth; ++r) {
    float *rl = mod_logits.data() + static_cast<size_t>(r) * vocab;
    rl[main_seq[r]] = 3.9f;
    rl[alt_seq[r]] = 3.7f;
    rl[main_seq[r] + 2] = 3.4f;
    rl[main_seq[r] + 3] = 3.2f;
  }
  MarkovBeamTree mod_tree{};
  std::vector<int32_t> main_ids;
  int stopped_mod = 0;
  markov_beam_expand_ref(7, depth, vocab, w1.data(), w2_packed.data(), w2_scale.data(), mod_logits.data(),
                         0, 16, MarkovSampleParams{0ull, 0ull, 0.f, 0.02f}, mod_tree, &main_ids,
                         nullptr, nullptr, &stopped_mod);
  if (stopped_mod != depth || mod_tree.count != 16 || mod_tree.mask.max_depth != depth)
    throw std::runtime_error("P12-A: moderate-confidence beam16 stopped early or starved depth 5");
  // Verify Beam-0 main chain (10->20->30->40->50) is completely present on a root-to-leaf path.
  int cur = 0;
  for (int r = 0; r < depth; ++r) {
    int nxt = -1;
    for (int i = 1; i < mod_tree.count; ++i)
      if (mod_tree.parent[i] == cur && mod_tree.ids[i] == main_ids[static_cast<size_t>(r)]) { nxt = i; break; }
    if (nxt < 0) throw std::runtime_error("P12-A: beam16 missing guaranteed Beam-0 main chain token");
    cur = nxt;
  }

  // 2. Pointwise dominance: beam16 >= lin5 >= lin4 on every greedy target path, strictly > on alt branch.
  auto eval_tree = [&](const MarkovBeamTree &t, const int32_t *truth, int truth_n) {
    int node = 0, acc = 0;
    while (acc < truth_n) {
      int nxt = -1;
      for (int i = 1; i < t.count; ++i)
        if (t.parent[i] == node && t.ids[i] == truth[acc]) { nxt = i; break; }
      if (nxt < 0) break;
      node = nxt;
      ++acc;
    }
    return acc;
  };
  const int32_t truth_main[5] = {10, 20, 30, 40, 50};
  const int32_t truth_alt[5] = {11, 21, 31, 41, 51};
  const int beam_main = eval_tree(mod_tree, truth_main, 5);
  const int beam_alt = eval_tree(mod_tree, truth_alt, 5);
  if (beam_main != 5 || beam_alt < 4)
    throw std::runtime_error("P12-A: beam16 failed to dominate lin4/lin5 on main and alt branches");

  // 3. Suffix tree fusion & depth > 5 leaf extension through DSparkSchedule (100% lossless greedy parity).
  struct SuffixBeamMock {
    struct Cfg { int vocab = 512; } cfg;
    const Cfg &config() const { return cfg; }
    int64_t capacity() const { return 256; }
    int step_rows_cap() const { return 32; }
    int draft_depth() const { return 5; }
    bool tree_enabled() const { return true; }
    int64_t position(int) const { return static_cast<int64_t>(seq.size()); }
    std::vector<int32_t> seq;
    std::vector<int32_t> target_stream;
    std::vector<int32_t> node_pos;
    std::vector<int32_t> last_picks;
    int max_seen_depth = 0;
    int max_accepted = 0;
    int pending_linear_rows = 0;

    int32_t oracle(size_t idx) const {
      if (idx < target_stream.size()) return target_stream[idx];
      return static_cast<int32_t>(300 + (idx % 100));
    }
    MarkovBeamTree draft_beam_tree(int, int32_t anchor, int depth, int budget) {
      MarkovBeamTree t{};
      const int n = std::min(budget, 16);
      t.count = n;
      t.ids[0] = anchor;
      t.parent[0] = -1;
      t.step_prob[0] = t.cum_prob[0] = 1.f;
      // Beam-0 predicts exact 5 target tokens starting after seq.size(); remaining nodes are weaker forks.
      const size_t base = seq.size();
      for (int i = 1; i <= std::min(depth, n - 1); ++i) {
        t.ids[i] = oracle(base + static_cast<size_t>(i));
        t.parent[i] = static_cast<int8_t>(i - 1);
        t.step_prob[i] = 0.55f;
        t.cum_prob[i] = std::pow(0.55f, static_cast<float>(i));
      }
      for (int i = depth + 1; i < n; ++i) {
        t.ids[i] = static_cast<int32_t>(400 + i);
        t.parent[i] = static_cast<int8_t>((i - depth - 1) % 3);
        t.step_prob[i] = 0.12f;
        t.cum_prob[i] = 0.04f;
      }
      d::NativeTreeMask::build_unchecked(t.parent, t.count, t.mask);
      return t;
    }
    void verify_tree_mask(int, const int32_t *toks, const d::NativeTreeMask &mask) {
      max_seen_depth = std::max<int>(max_seen_depth, mask.max_depth);
      last_picks.resize(static_cast<size_t>(mask.rows));
      node_pos.resize(static_cast<size_t>(mask.rows));
      for (int r = 0; r < mask.rows; ++r) {
        const auto path = mask.path_to(r);
        bool prefix_ok = true;
        for (size_t j = 0; j < path.size(); ++j) {
          if (toks[path[j]] != oracle(seq.size() + j)) { prefix_ok = false; break; }
        }
        node_pos[static_cast<size_t>(r)] = static_cast<int32_t>(seq.size() + path.size());
        last_picks[static_cast<size_t>(r)] = prefix_ok ? oracle(seq.size() + path.size()) : 499;
      }
    }
    void accept_tree_path(int, const int *path, int n) {
      max_accepted = std::max(max_accepted, n);
      for (int i = 0; i < n; ++i) seq.push_back(oracle(seq.size()));
      (void)path;
    }
    void verify_batch(const std::vector<int> &slots, const int32_t *toks, int rows) {
      max_seen_depth = std::max(max_seen_depth, std::max(0, rows - 1));
      const size_t total = slots.size() * static_cast<size_t>(rows);
      last_picks.resize(total);
      node_pos.resize(total);
      const size_t base = seq.size();
      for (size_t s = 0; s < slots.size(); ++s) {
        bool prefix_ok = true;
        for (int r = 0; r < rows; ++r) {
          const size_t idx = s * static_cast<size_t>(rows) + static_cast<size_t>(r);
          if (toks[idx] != oracle(base + static_cast<size_t>(r))) prefix_ok = false;
          node_pos[idx] = static_cast<int32_t>(base + static_cast<size_t>(r) + 1);
          last_picks[idx] = prefix_ok ? oracle(base + static_cast<size_t>(r) + 1) : 499;
        }
      }
      if (slots.size() == 1) {
        for (int r = 0; r < rows; ++r) seq.push_back(toks[r]);
        pending_linear_rows = rows;
      }
    }
    void discard_suffix(int drop, int) {
      if (pending_linear_rows > 0) {
        const int kept = std::max(0, pending_linear_rows - drop);
        max_accepted = std::max(max_accepted, kept);
        pending_linear_rows = 0;
      }
      if (drop > 0 && static_cast<size_t>(drop) <= seq.size()) seq.resize(seq.size() - static_cast<size_t>(drop));
    }
    std::vector<d::DraftRow> draft_batch(const std::vector<int> &, const std::vector<int32_t> &, int) { return {}; }
    std::vector<int32_t> tokens(int rows) const { return {last_picks.begin(), last_picks.begin() + rows}; }
    void logits(int, std::vector<float> &) {}
  };

  SuffixBeamMock sm;
  // Prompt contains a 14-token pattern [100..113] that repeats during generation right after anchor 100.
  const std::vector<int32_t> prompt_toks = {50, 51, 52, 53, 100, 101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111, 112, 113, 60, 61};
  sm.seq = prompt_toks;
  sm.target_stream = prompt_toks;
  // Next generated tokens: 70 (no root match!), then 100..113 (matches at Beam-0's leaf after depth 5 -> extends to depth 10+!).
  sm.target_stream.push_back(70);
  for (int t = 100; t <= 113; ++t) sm.target_stream.push_back(t);
  sm.target_stream.push_back(71);

  d::DSparkSchedule<SuffixBeamMock> ssched(sm, 1, {.tree = 16, .tree_seqs = 1, .lookup = 4, .depths = {5}});
  ssched.begin(0);
  ssched.prompt(0, prompt_toks.data(), static_cast<int>(prompt_toks.size()));
  int32_t anchor = 70;
  auto drafts = ssched.first(0, anchor, 5, 1);
  if (ssched.last_tree_mask().max_depth < 9 || ssched.last_tree_mask().rows > 16)
    throw std::runtime_error("P12-A: suffix tree fusion failed to extend beam16 leaf past depth 5");
  std::vector<int32_t> seg{anchor};
  seg.insert(seg.end(), drafts.begin(), drafts.end());
  const auto &par = ssched.parents(0);
  ssched.verify({{0, seg.data(), static_cast<int>(seg.size()), par.data()}});
  std::vector<int32_t> pks(seg.size());
  ssched.picks(static_cast<int>(seg.size()), pks.data());
  std::vector<int> path{0};
  std::vector<int32_t> emitted{pks[0]};
  int node = 0;
  while (true) {
    int nxt = -1;
    for (int r = node + 1; r < static_cast<int>(seg.size()); ++r)
      if (par[static_cast<size_t>(r)] == node && seg[static_cast<size_t>(r)] == emitted.back()) { nxt = r; break; }
    if (nxt < 0) break;
    path.push_back(nxt);
    emitted.push_back(pks[static_cast<size_t>(nxt)]);
    node = nxt;
  }
  (void)ssched.accept({{static_cast<int>(path.size()), emitted.data(), 5, path.data()}});
  if (sm.max_seen_depth < 9 || sm.max_accepted < 10)
    throw std::runtime_error("P12-A: suffix-extended beam16 did not accept >= 10 tokens in one step");
  for (size_t i = 0; i < emitted.size(); ++i) {
    if (emitted[i] != sm.oracle(prompt_toks.size() + 1 + i))
      throw std::runtime_error("P12-A: suffix-extended beam16 diverged from greedy target");
  }

  // 4. Canonical {2, 4, 6, 8, 12, 16} EcoSpec trimming and smart async pre-draft skip on lookup hit.
  d::DSparkSchedule<SuffixBeamMock> csched(sm, 1, {.tree = 16, .tree_seqs = 1, .lookup = 0});
  csched.begin(0);
  csched.cost_model().observe(1, 10.8);
  csched.cost_model().observe(6, 26.0);
  csched.cost_model().observe(16, 42.0);
  const auto trimmed = csched.first(0, 70, 5, 1);
  const int rows_out = 1 + static_cast<int>(trimmed.size());
  if (rows_out != 2 && rows_out != 4 && rows_out != 6 && rows_out != 8 && rows_out != 12 && rows_out != 16)
    throw std::runtime_error("P12-A: calibrated beam_proposals did not snap to canonical {2,4,6,8,12,16} bucket");

  struct AsyncLookupMock {
    struct Cfg { int vocab = 512; } cfg;
    const Cfg &config() const { return cfg; }
    int64_t capacity() const { return 128; }
    int step_rows_cap() const { return 32; }
    int draft_depth() const { return 4; }
    bool tree_enabled() const { return false; }
    int64_t position(int) const { return pos; }
    int64_t pos = 0;
    int async_submits = 0;
    std::vector<int32_t> picks_out;
    void submit_draft_async(const std::vector<int> &, const std::vector<int32_t> &,
                            const std::vector<int64_t> &, int) { ++async_submits; }
    std::vector<d::DraftRow> take_draft_async(const std::vector<int> &, int) { return {}; }
    std::vector<d::DraftRow> draft_batch(const std::vector<int> &, const std::vector<int32_t> &, int) {
      return {{{1, 2, 3, 4}, {5, 6, 7, 8}, {0.9f, 0.9f, 0.9f, 0.9f}}};
    }
    void verify_batch(const std::vector<int> &, const int32_t *, int w) { pos += w; }
    void discard_suffix(int n, int) { pos -= n; }
    std::vector<int32_t> tokens(int rows) const { return {picks_out.begin(), picks_out.begin() + rows}; }
    void logits(int, std::vector<float> &) {}
  };
  AsyncLookupMock alm;
  d::DSparkSchedule<AsyncLookupMock> alsched(alm, 1, {.lookup = 4});
  alsched.begin(0);
  const std::vector<int32_t> p_hist = {10, 11, 12, 13, 14, 15, 16, 17, 20, 21, 22};
  alsched.prompt(0, p_hist.data(), static_cast<int>(p_hist.size()));
  alm.pos = static_cast<int64_t>(p_hist.size());
  (void)alsched.first(0, 10, 4, 1);  // history now ends with [..., 20, 21, 22, 10]
  // Segment [10, 11, 12] with picks [11, 12, 13]: predicted continuation ends with [10, 11, 12, 13] -> suffix hit!
  const int32_t lseg[3] = {10, 11, 12};
  alm.picks_out = {11, 12, 13};
  alsched.verify({{0, lseg, 3}});
  if (alm.async_submits != 0)
    throw std::runtime_error("P12-A: async pre-draft did not skip launch when a 4-gram lookup hit existed");
  (void)alsched.accept({{3, alm.picks_out.data(), 0}});

  std::cout << "DSpark P12-A: marginal step_prob early-exit, beam16 depth-5 dominance (main=" << beam_main
            << ", alt=" << beam_alt << "), suffix leaf extension (depth=" << sm.max_seen_depth
            << ", accepted=" << sm.max_accepted << " in 1 step), canonical bucket=" << rows_out
            << ", lookup async skip=0 submits\n";
}

// Verify P14-A: online per-depth empirical acceptance calibration p_cal(d, step_prob),
// greedy Beam-0 depth-5 spine protection in rerank_beam_tree_ecospec, canonical
// DynaSpec bucket selection across {2, 4, 6, 8, 12, 16}, lossless Beam-0 confidence
// early-exit (depth 1/2 sharp drop, adaptive depth cap, bit-identical normal path),
// and exact NativeTreeMask + greedy target parity through DSparkSchedule.
static void check_p14a_dynaspec_calibrated() {
  namespace d = xenithium::arch::deepseek41;
  namespace k = xenithium::kernels;
  using namespace xenithium::arch::deepseek41::spark;

  // 1. Monotonic priors, fixed-point calibration, empirical pos_accept fitting, and sibling conservation.
  for (int j = 0; j < 8; ++j) {
    const float pa = d::DepthAcceptCalibrator::prior_accept(j);
    const float pr = d::DepthAcceptCalibrator::prior_raw_prob(j);
    if (!(pa > 0.f && pa < 1.f && pr > 0.f && pr < 1.f))
      throw std::runtime_error("P14-A: prior_accept/prior_raw_prob out of (0,1)");
    if (j > 0 && (pa > d::DepthAcceptCalibrator::prior_accept(j - 1) ||
                  pr > d::DepthAcceptCalibrator::prior_raw_prob(j - 1)))
      throw std::runtime_error("P14-A: calibration priors are not monotonically non-increasing");
    const float fp = d::DepthAcceptCalibrator::calibrate_step(j, pr, nullptr);
    if (std::abs(fp - pa) > 1e-5f)
      throw std::runtime_error("P14-A: calibrate_step fixed point violated at prior_raw_prob");
  }
  const float pa_hard[15] = {0.35f, 0.25f, 0.18f, 0.12f, 0.08f, 0.08f, 0.08f, 0.08f,
                             0.08f, 0.08f, 0.08f, 0.08f, 0.08f, 0.08f, 0.08f};
  const float pr_hard[15] = {0.30f, 0.20f, 0.15f, 0.12f, 0.10f, 0.10f, 0.10f, 0.10f,
                             0.10f, 0.10f, 0.10f, 0.10f, 0.10f, 0.10f, 0.10f};
  const float pa_easy[15] = {0.90f, 0.85f, 0.80f, 0.76f, 0.72f, 0.70f, 0.68f, 0.66f,
                             0.64f, 0.62f, 0.60f, 0.58f, 0.56f, 0.54f, 0.52f};
  const float pr_easy[15] = {0.70f, 0.60f, 0.52f, 0.45f, 0.40f, 0.38f, 0.36f, 0.34f,
                             0.32f, 0.30f, 0.28f, 0.26f, 0.24f, 0.22f, 0.20f};
  const int obs_warm[15] = {20, 20, 20, 20, 20, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10};
  const float p_hard_d0 = d::DepthAcceptCalibrator::calibrate_step(0, 0.45f, pa_hard, obs_warm, pr_hard);
  const float p_easy_d0 = d::DepthAcceptCalibrator::calibrate_step(0, 0.45f, pa_easy, obs_warm, pr_easy);
  const float p_sudden_hard = d::DepthAcceptCalibrator::calibrate_step(0, 0.06f, pa_easy, obs_warm, pr_easy);
  if (!(p_easy_d0 > p_hard_d0 + 0.20f) || !(p_sudden_hard < 0.40f))
    throw std::runtime_error("P14-A: empirical pos_accept/pos_raw_prob calibration shift failed");

  // 2. Beam-0 depth-5 spine protection inside rerank_beam_tree_ecospec (greedy mode)
  // while preserving Plackett-Luce sibling draw order in stochastic mode.
  d::DraftCostNNLS cost_iq3(1.0);
  cost_iq3.observe(1, 10.2);
  cost_iq3.observe(4, 13.7);
  cost_iq3.observe(8, 18.2);
  cost_iq3.observe(16, 26.6);
  {
    MarkovBeamTree raw{};
    raw.count = 16;
    raw.ids[0] = 99;
    raw.parent[0] = -1;
    raw.step_prob[0] = raw.cum_prob[0] = 1.f;
    // Beam-0 depth-5 spine suffers heavy raw T=1 softmax decay (cum_prob[5] = 0.00032).
    const int32_t spine_tok[5] = {10, 20, 30, 40, 50};
    const float spine_sp[5] = {0.30f, 0.24f, 0.20f, 0.16f, 0.14f};
    float cp = 1.f;
    for (int i = 1; i <= 5; ++i) {
      cp *= spine_sp[i - 1];
      raw.ids[i] = spine_tok[i - 1];
      raw.parent[i] = static_cast<int8_t>(i - 1);
      raw.step_prob[i] = spine_sp[i - 1];
      raw.cum_prob[i] = cp;
    }
    // 10 shallow alternates with much higher raw cum_prob than Beam-0 depths 3..5.
    const int8_t alt_par[10] = {0, 0, 0, 6, 7, 8, 1, 1, 2, 2};
    const float alt_sp[10] = {0.25f, 0.22f, 0.18f, 0.40f, 0.35f, 0.30f, 0.28f, 0.24f, 0.26f, 0.22f};
    for (int j = 0; j < 10; ++j) {
      const int r = 6 + j;
      raw.ids[r] = 200 + j;
      raw.parent[r] = alt_par[j];
      raw.step_prob[r] = alt_sp[j];
      raw.cum_prob[r] = raw.cum_prob[alt_par[j]] * alt_sp[j];
    }
    d::NativeTreeMask::build_unchecked(raw.parent, raw.count, raw.mask);

    for (int cap : {6, 8, 12, 16}) {
      d::EcoSpecTree eco{};
      d::rerank_beam_tree_ecospec(raw, cap, cost_iq3, eco, /*preserve_draw_order=*/false);
      if (eco.count != cap || eco.mask.max_depth != 5)
        throw std::runtime_error("P14-A: rerank_beam_tree_ecospec starved greedy Beam-0 depth-5 spine");
      for (int i = 1; i <= 5; ++i) {
        if (eco.ids[i] != spine_tok[i - 1] || eco.parent[i] != i - 1)
          throw std::runtime_error("P14-A: greedy Beam-0 spine displaced from rows 1..5");
      }
      const auto chk = d::NativeTreeMask::from_parents(eco.parent, eco.count);
      for (int r = 0; r < eco.count; ++r) {
        if (eco.mask.tree_mask[r] != chk.tree_mask[r])
          throw std::runtime_error("P14-A: rerank_beam_tree_ecospec NativeTreeMask mismatch");
      }
    }
    // Stochastic mode keeps valid Plackett-Luce sibling draw order without forcing greedy spine first.
    d::EcoSpecTree eco_st{};
    d::rerank_beam_tree_ecospec(raw, 8, cost_iq3, eco_st, /*preserve_draw_order=*/true);
    if (eco_st.count != 8 || eco_st.ids[0] != 99 || eco_st.parent[0] != -1)
      throw std::runtime_error("P14-A: stochastic rerank_beam_tree_ecospec failed");
    const auto chk_st = d::NativeTreeMask::from_parents(eco_st.parent, eco_st.count);
    for (int r = 0; r < eco_st.count; ++r) {
      if (eco_st.mask.tree_mask[r] != chk_st.tree_mask[r])
        throw std::runtime_error("P14-A: stochastic rerank_beam_tree_ecospec NativeTreeMask mismatch");
    }
  }

  // 3. Canonical DynaSpec bucket selection across all 6 buckets {2, 4, 6, 8, 12, 16} + mass conservation.
  const int8_t par_std[16] = {-1, 0, 1, 2, 3, 4, 0, 6, 7, 8, 1, 10, 0, 12, 2, 14};
  const int8_t par_suf[16] = {-1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 0, 12, 1, 14};
  const int8_t par_rich[16] = {-1, 0, 1, 2, 3, 4, 0, 6, 7, 8, 9, 0, 11, 12, 13, 14};
  const float sp_r2[16] = {1.f, 0.06f, 0.05f, 0.04f, 0.03f, 0.02f, 0.05f, 0.04f,
                           0.03f, 0.02f, 0.04f, 0.03f, 0.04f, 0.03f, 0.03f, 0.02f};
  const float sp_r4[16] = {1.f, 0.35f, 0.25f, 0.04f, 0.02f, 0.01f, 0.06f, 0.04f,
                           0.02f, 0.01f, 0.04f, 0.02f, 0.03f, 0.01f, 0.02f, 0.01f};
  const float sp_r6[16] = {1.f, 0.88f, 0.82f, 0.76f, 0.72f, 0.68f, 0.04f, 0.10f,
                           0.08f, 0.05f, 0.03f, 0.08f, 0.02f, 0.05f, 0.02f, 0.05f};
  const float sp_r8[16] = {1.f, 0.48f, 0.65f, 0.55f, 0.45f, 0.35f, 0.42f, 0.70f,
                           0.60f, 0.50f, 0.05f, 0.10f, 0.03f, 0.08f, 0.03f, 0.08f};
  const float sp_r12[16] = {1.f, 0.82f, 0.82f, 0.82f, 0.82f, 0.82f, 0.82f, 0.82f,
                            0.82f, 0.82f, 0.82f, 0.82f, 0.05f, 0.10f, 0.04f, 0.08f};
  const float sp_r16[16] = {1.f, 0.36f, 0.70f, 0.65f, 0.60f, 0.55f, 0.34f, 0.70f,
                            0.65f, 0.60f, 0.55f, 0.26f, 0.70f, 0.65f, 0.60f, 0.55f};
  // Verify sibling probability mass conservation <= 1.0 under every parent on the rich 3-way tree.
  float cal_rich[16]{};
  d::DepthAcceptCalibrator::calibrate_tree_cum_probs(par_rich, sp_r16, 16, nullptr, nullptr, nullptr, cal_rich);
  for (int u = 0; u < 16; ++u) {
    float csum = 0.f;
    for (int r = 1; r < 16; ++r)
      if (par_rich[r] == u && cal_rich[u] > 0.f) csum += cal_rich[r] / cal_rich[u];
    if (csum > 1.0001f) throw std::runtime_error("P14-A: sibling calibrated mass exceeded 1.0");
  }
  const int b2 = cost_iq3.pick_tree_nodes(par_std, sp_r2, 16, nullptr, nullptr, nullptr, 1.5, true);
  const int b4 = cost_iq3.pick_tree_nodes(par_std, sp_r4, 16, nullptr, nullptr, nullptr, 1.5, true);
  const int b6 = cost_iq3.pick_tree_nodes(par_std, sp_r6, 16, nullptr, nullptr, nullptr, 1.5, true);
  const int b8 = cost_iq3.pick_tree_nodes(par_std, sp_r8, 16, nullptr, nullptr, nullptr, 1.5, true);
  const int b12 = cost_iq3.pick_tree_nodes(par_suf, sp_r12, 16, nullptr, nullptr, nullptr, 1.5, true);
  const int b16 = cost_iq3.pick_tree_nodes(par_rich, sp_r16, 16, nullptr, nullptr, nullptr, 1.5, true);
  if (b2 != 2 || b4 != 4 || b6 != 6 || b8 != 8 || b12 != 12 || b16 != 16)
    throw std::runtime_error("P14-A: DynaSpec bucket selection missed {2,4,6,8,12,16} regimes: got " +
                             std::to_string(b2) + "," + std::to_string(b4) + "," + std::to_string(b6) + "," +
                             std::to_string(b8) + "," + std::to_string(b12) + "," + std::to_string(b16));
  // Hard empirical slot must shrink rich-tree bucket compared to easy empirical slot.
  const int b16_hard = cost_iq3.pick_tree_nodes(par_rich, sp_r16, 16, pa_hard, obs_warm, pr_hard, 1.5, true);
  const int b16_easy = cost_iq3.pick_tree_nodes(par_rich, sp_r16, 16, pa_easy, obs_warm, pr_easy, 1.5, true);
  if (!(b16_hard < b16_easy))
    throw std::runtime_error("P14-A: hard empirical pos_accept did not tighten bucket vs easy slot");

  // 4. Lossless Beam-0 confidence early-exit in markov_beam_expand_ref & build_markov_beam_tree:
  // (a) depth-1 drop, (b) depth-2 sharp cliff, (c) strong-alt rescue, (d) adaptive max_beam_depth,
  // (e) 100% bit-identical output on normal/high-confidence steps.
  constexpr int vocab = 256, depth = 5, width = markov_width;
  std::vector<uint16_t> w1(static_cast<size_t>(vocab) * width, 0);
  std::vector<uint16_t> w2(static_cast<size_t>(vocab) * width, 0);
  auto set_edge = [&](int from, int to, int ch, float strength) {
    w1[static_cast<size_t>(from) * width + ch] = k::bf16_bits(1.f);
    w2[static_cast<size_t>(to) * width + ch] = k::bf16_bits(strength);
  };
  const int main_seq[depth] = {10, 20, 30, 40, 50};
  const int alt_seq[depth] = {11, 21, 31, 41, 51};
  set_edge(7, 10, 0, 1.5f);
  set_edge(7, 11, 0, 1.3f);
  for (int r = 1; r < depth; ++r) {
    set_edge(main_seq[r - 1], main_seq[r], r, 1.5f);
    set_edge(alt_seq[r - 1], alt_seq[r], 8 + r, 1.5f);
  }
  std::vector<int8_t> w2_packed;
  std::vector<float> w2_scale;
  quantize_pack_markov_w2(w2.data(), vocab, w2_packed, w2_scale);

  // (a) Depth-1 collapse (top-1 step_prob ~ 0.05 < beam0_drop_cut = 0.10) halts at depth 1.
  std::vector<float> d1_drop_logits(static_cast<size_t>(depth) * vocab, 0.f);
  for (int r = 0; r < depth; ++r) d1_drop_logits[static_cast<size_t>(r) * vocab + main_seq[r]] = 1.2f;
  MarkovBeamTree t_d1{};
  int st_d1 = 0;
  markov_beam_expand_ref(7, depth, vocab, w1.data(), w2_packed.data(), w2_scale.data(), d1_drop_logits.data(),
                         0, 16, MarkovSampleParams{0ull, 0ull, 0.f, 0.02f, 0.10f, 0}, t_d1,
                         nullptr, nullptr, nullptr, &st_d1);
  if (st_d1 != 1 || t_d1.mask.max_depth != 1 || t_d1.count > 5)
    throw std::runtime_error("P14-A: Beam-0 depth-1 sharp drop did not halt at depth 1");

  // (b) Depth-2 sharp relative cliff (strong depth 1 ~ 0.92, cliff at depth 2 ~ 0.115 < 0.92*0.22) halts at depth 2.
  std::vector<float> d2_cliff_logits(static_cast<size_t>(depth) * vocab, 0.f);
  d2_cliff_logits[0 * vocab + main_seq[0]] = 6.5f;  // depth 1 very confident (~0.92)
  for (int r = 1; r < depth; ++r) d2_cliff_logits[static_cast<size_t>(r) * vocab + main_seq[r]] = 2.0f;
  MarkovBeamTree t_d2{};
  int st_d2 = 0;
  markov_beam_expand_ref(7, depth, vocab, w1.data(), w2_packed.data(), w2_scale.data(), d2_cliff_logits.data(),
                         0, 16, MarkovSampleParams{0ull, 0ull, 0.f, 0.02f, 0.10f, 0}, t_d2,
                         nullptr, nullptr, nullptr, &st_d2);
  if (st_d2 != 2 || t_d2.mask.max_depth != 2)
    throw std::runtime_error("P14-A: Beam-0 depth-2 sharp cliff did not halt at depth 2");

  // (c) Strong alternate beam at depth 2 (via Markov bigram edge 11->21 while Beam-0 10->20 collapses)
  // rescues expansion past depth 2.
  std::vector<uint16_t> w1_r = w1;
  std::vector<uint16_t> w2_r = w2;
  w1_r[static_cast<size_t>(alt_seq[0]) * width + 9] = k::bf16_bits(4.0f);
  w2_r[static_cast<size_t>(alt_seq[1]) * width + 9] = k::bf16_bits(1.75f);  // dot = 7.0 ONLY on alt beam 11 -> 21
  std::vector<int8_t> w2_r_packed;
  std::vector<float> w2_r_scale;
  quantize_pack_markov_w2(w2_r.data(), vocab, w2_r_packed, w2_r_scale);
  std::vector<float> d2_rescue_logits(static_cast<size_t>(depth) * vocab, 0.f);
  d2_rescue_logits[0 * vocab + main_seq[0]] = 5.4f;
  d2_rescue_logits[0 * vocab + alt_seq[0]] = 5.3f;
  // At r = 1 base logits are flat 0.0: Beam-0 (10->20, dot=1.5) collapses to ~0.017 < 0.085,
  // while Beam-1 (11->21, dot=7.0) stays strong (~0.81, cum_prob ~ 0.30 >= 0.15) and rescues depths 3..5.
  for (int r = 2; r < depth; ++r) {
    d2_rescue_logits[static_cast<size_t>(r) * vocab + alt_seq[r]] = 5.5f;
    d2_rescue_logits[static_cast<size_t>(r) * vocab + main_seq[r]] = 4.5f;
  }
  MarkovBeamTree t_rescue{};
  int st_rescue = 0;
  markov_beam_expand_ref(7, depth, vocab, w1_r.data(), w2_r_packed.data(), w2_r_scale.data(), d2_rescue_logits.data(),
                         0, 16, MarkovSampleParams{0ull, 0ull, 0.f, 0.02f, 0.10f, 0}, t_rescue,
                         nullptr, nullptr, nullptr, &st_rescue);
  if (st_rescue != depth || t_rescue.mask.max_depth < 4)
    throw std::runtime_error("P14-A: depth-2 early-exit prematurely killed strong alternate beam");

  // (d) Normal/high-confidence logits are 100% bit-identical with beam0_drop_cut enabled,
  // while adaptive max_beam_depth = 2 halts cleanly at depth 2.
  std::vector<float> conf_logits(static_cast<size_t>(depth) * vocab, 0.f);
  for (int r = 0; r < depth; ++r) {
    float *rl = conf_logits.data() + static_cast<size_t>(r) * vocab;
    rl[main_seq[r]] = 5.0f;
    rl[alt_seq[r]] = 4.2f;
    rl[main_seq[r] + 2] = 3.5f;
  }
  MarkovBeamTree t_base{}, t_drop{}, t_cap2{};
  int st_base = 0, st_drop = 0, st_cap2 = 0;
  markov_beam_expand_ref(7, depth, vocab, w1.data(), w2_packed.data(), w2_scale.data(), conf_logits.data(),
                         0, 16, MarkovSampleParams{0ull, 0ull, 0.f, 0.02f, 0.f, 0}, t_base,
                         nullptr, nullptr, nullptr, &st_base);
  markov_beam_expand_ref(7, depth, vocab, w1.data(), w2_packed.data(), w2_scale.data(), conf_logits.data(),
                         0, 16, MarkovSampleParams{0ull, 0ull, 0.f, 0.02f, 0.10f, 0}, t_drop,
                         nullptr, nullptr, nullptr, &st_drop);
  markov_beam_expand_ref(7, depth, vocab, w1.data(), w2_packed.data(), w2_scale.data(), conf_logits.data(),
                         0, 16, MarkovSampleParams{0ull, 0ull, 0.f, 0.02f, 0.10f, 2}, t_cap2,
                         nullptr, nullptr, nullptr, &st_cap2);
  if (st_base != depth || st_drop != depth || t_base.count != t_drop.count || st_cap2 != 2 ||
      t_cap2.mask.max_depth != 2)
    throw std::runtime_error("P14-A: normal-confidence bit-exact parity or max_beam_depth=2 failed");
  for (int i = 0; i < t_base.count; ++i) {
    if (t_base.ids[i] != t_drop.ids[i] || t_base.parent[i] != t_drop.parent[i] ||
        t_base.step_prob[i] != t_drop.step_prob[i] || t_base.cum_prob[i] != t_drop.cum_prob[i] ||
        t_base.mask.tree_mask[i] != t_drop.mask.tree_mask[i])
      throw std::runtime_error("P14-A: beam0_drop_cut altered normal-confidence MarkovBeamTree");
  }
  // Host build_markov_beam_tree early-exit cap matches depth-2 halt cleanly.
  MarkovBeamCand hcands[12]{};
  hcands[0] = {7, -1, 0, 0, 1.f, 1.f, 0.f};
  hcands[1] = {10, 0, 1, 0, 0.80f, 0.80f, 5.f};
  hcands[2] = {11, 0, 1, 1, 0.05f, 0.05f, 1.f};
  hcands[3] = {20, 1, 2, 0, 0.06f, 0.048f, 0.8f};  // sharp cliff at depth 2
  hcands[4] = {30, 3, 3, 0, 0.50f, 0.024f, 3.f};
  hcands[5] = {40, 4, 4, 0, 0.50f, 0.012f, 3.f};
  MarkovBeamTree ht_full{}, ht_drop{}, ht_cap2{};
  build_markov_beam_tree(hcands, 6, 7, 16, ht_full, false);
  build_markov_beam_tree(hcands, 6, 7, 16, ht_drop, false, 0, 0.10f);
  build_markov_beam_tree(hcands, 6, 7, 16, ht_cap2, false, 2, 0.f);
  if (ht_full.mask.max_depth != 4 || ht_drop.mask.max_depth != 2 || ht_cap2.mask.max_depth != 2)
    throw std::runtime_error("P14-A: host build_markov_beam_tree early-exit or depth cap mismatch");

  // 5. End-to-end DSparkSchedule DynaSpec run: hard vs easy regimes select R=2..16 dynamically
  // while preserving 100% lossless bit-exact greedy target output and valid NativeTreeMask.
  struct DynaSpecMock {
    struct Cfg { int vocab = 512; } cfg;
    const Cfg &config() const { return cfg; }
    int64_t capacity() const { return 256; }
    int step_rows_cap() const { return 32; }
    int draft_depth() const { return 5; }
    bool tree_enabled() const { return true; }
    bool step_recorded() const { return true; }
    int64_t position(int) const { return static_cast<int64_t>(hist.size()) - 1; }
    uint64_t mix(uint64_t h, int32_t t) const {
      h ^= uint64_t(uint32_t(t)) + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2);
      return h * 0xbf58476d1ce4e5b9ull;
    }
    int32_t pick(uint64_t h) const { return int32_t(1 + ((h >> 17) % 499)); }
    std::vector<uint64_t> hist{0x13579bdf2468ace0ull};
    std::vector<uint64_t> node_state;
    std::vector<int32_t> last_picks;
    int regime = 0;  // 0: hard (R=2), 1: confident chain (R=6), 2: 2-way fork (R=8)
    std::vector<int> seen_rows;

    MarkovBeamTree draft_beam_tree(int, int32_t anchor, int depth, int budget) {
      MarkovBeamTree t{};
      const int n = std::min(budget, 16);
      t.count = n;
      t.ids[0] = anchor;
      t.parent[0] = -1;
      t.step_prob[0] = t.cum_prob[0] = 1.f;
      uint64_t h0 = mix(hist.back(), anchor);
      uint64_t h = h0;
      float cp = 1.f;
      const float main_sp[5] = {regime == 0 ? 0.05f : (regime == 1 ? 0.85f : 0.48f),
                                regime == 0 ? 0.05f : (regime == 1 ? 0.85f : 0.65f),
                                regime == 0 ? 0.05f : (regime == 1 ? 0.85f : 0.55f),
                                regime == 0 ? 0.05f : (regime == 1 ? 0.85f : 0.45f),
                                regime == 0 ? 0.05f : (regime == 1 ? 0.85f : 0.35f)};
      for (int i = 1; i <= std::min(depth, n - 1); ++i) {
        const int32_t exact = pick(h);
        const int32_t tok = (regime == 1) ? exact : ((exact % 499) + 1);
        const float sp = main_sp[i - 1];
        cp *= sp;
        t.ids[i] = tok;
        t.parent[i] = static_cast<int8_t>(i - 1);
        t.step_prob[i] = sp;
        t.cum_prob[i] = cp;
        h = mix(h, tok);
      }
      if (regime == 2 && n >= 10) {
        uint64_t ha = h0;
        const float asp[4] = {0.42f, 0.70f, 0.60f, 0.50f};
        float acp = 1.f;
        int prev = 0;
        for (int j = 0; j < 4; ++j) {
          const int r = 6 + j;
          const int32_t atok = pick(ha);
          acp *= asp[j];
          t.ids[r] = atok;
          t.parent[r] = static_cast<int8_t>(prev);
          t.step_prob[r] = asp[j];
          t.cum_prob[r] = acp;
          ha = mix(ha, atok);
          prev = r;
        }
        for (int i = 10; i < n; ++i) {
          t.ids[i] = static_cast<int32_t>(300 + i);
          t.parent[i] = static_cast<int8_t>((i - 10) % 3);
          t.step_prob[i] = 0.03f;
          t.cum_prob[i] = 0.01f;
        }
      } else {
        for (int i = depth + 1; i < n; ++i) {
          t.ids[i] = static_cast<int32_t>(300 + i);
          t.parent[i] = static_cast<int8_t>((i - depth - 1) % 3);
          t.step_prob[i] = 0.03f;
          t.cum_prob[i] = 0.01f;
        }
      }
      d::NativeTreeMask::build_unchecked(t.parent, t.count, t.mask);
      return t;
    }
    void verify_tree_mask(int, const int32_t *toks, const d::NativeTreeMask &mask) {
      seen_rows.push_back(mask.rows);
      node_state.resize(static_cast<size_t>(mask.rows));
      last_picks.resize(static_cast<size_t>(mask.rows));
      for (int r = 0; r < mask.rows; ++r) {
        uint64_t h = hist.back();
        for (int j = 0; j < mask.rows; ++j)
          if (mask.attends(r, j)) h = mix(h, toks[j]);
        node_state[static_cast<size_t>(r)] = h;
        last_picks[static_cast<size_t>(r)] = pick(h);
      }
    }
    void accept_tree_path(int, const int *path, int n) {
      for (int i = 0; i < n; ++i) hist.push_back(node_state[static_cast<size_t>(path[i])]);
    }
    void verify_batch(const std::vector<int> &, const int32_t *toks, int width) {
      seen_rows.push_back(width);
      last_picks.clear();
      for (int i = 0; i < width; ++i) {
        hist.push_back(mix(hist.back(), toks[i]));
        last_picks.push_back(pick(hist.back()));
      }
    }
    void discard_suffix(int n, int) { hist.resize(hist.size() - static_cast<size_t>(n)); }
    std::vector<d::DraftRow> draft_batch(const std::vector<int> &, const std::vector<int32_t> &, int) { return {}; }
    std::vector<int32_t> tokens(int rows) const { return {last_picks.begin(), last_picks.begin() + rows}; }
    void logits(int, std::vector<float> &) {}
  };

  DynaSpecMock dm;
  d::DSparkSchedule<DynaSpecMock> dsched(dm, 1, {.tree = 16, .tree_seqs = 1, .lookup = 0});
  dsched.begin(0);
  dsched.cost_model().observe(1, 10.2);
  dsched.cost_model().observe(4, 13.7);
  dsched.cost_model().observe(8, 18.2);
  dsched.cost_model().observe(16, 26.6);
  int32_t cur_tok = 17;
  dm.regime = 0;
  auto drafts = dsched.first(0, cur_tok, 5, 1);
  if (1 + static_cast<int>(drafts.size()) != 2)
    throw std::runtime_error("P14-A: DSparkSchedule did not drop hard token to R=2");
  std::vector<int32_t> emitted_all;
  for (int step = 0; step < 6; ++step) {
    std::vector<int32_t> seg{cur_tok};
    seg.insert(seg.end(), drafts.begin(), drafts.end());
    const auto &par = dsched.parents(0);
    dsched.verify({{0, seg.data(), static_cast<int>(seg.size()), par.empty() ? nullptr : par.data()}});
    std::vector<int32_t> pks(seg.size());
    dsched.picks(static_cast<int>(seg.size()), pks.data());
    std::vector<int> path{0};
    std::vector<int32_t> em{pks[0]};
    int cur = 0;
    while (true) {
      int nxt = -1;
      for (int r = cur + 1; r < static_cast<int>(seg.size()); ++r) {
        const int p = par.empty() ? (r - 1) : par[static_cast<size_t>(r)];
        if (p == cur && seg[static_cast<size_t>(r)] == em.back()) { nxt = r; break; }
      }
      if (nxt < 0) break;
      path.push_back(nxt);
      em.push_back(pks[static_cast<size_t>(nxt)]);
      cur = nxt;
    }
    emitted_all.insert(emitted_all.end(), em.begin(), em.end());
    cur_tok = em.back();
    dm.regime = (step + 1 < 2) ? 0 : (step + 1 < 4 ? 1 : 2);
    drafts = dsched.accept({{static_cast<int>(path.size()), em.data(), 5, par.empty() ? nullptr : path.data()}})[0];
  }
  uint64_t ref_h = 0x13579bdf2468ace0ull;
  int32_t ref_t = 17;
  for (int32_t got : emitted_all) {
    ref_h = dm.mix(ref_h, ref_t);
    if (got != dm.pick(ref_h))
      throw std::runtime_error("P14-A: DynaSpec adaptive schedule diverged from exact greedy target");
    ref_t = got;
  }
  bool saw_r2 = false, saw_r6 = false, saw_tree = false;
  for (int r : dm.seen_rows) {
    saw_r2 |= (r == 2);
    saw_r6 |= (r == 6);
    saw_tree |= (r >= 8);
  }
  if (!saw_r2 || !saw_r6 || !saw_tree)
    throw std::runtime_error("P14-A: DSparkSchedule did not transition dynamically across R=2, R=6, and R>=8 tree");

  // 6. Single-element XEN_DRAFT_DEPTHS=5 (opt.depths = {5}) with beam trees must keep DynaSpec
  // bucket trimming and Beam-0 early exit active, while multi-entry opt.depths = {5, 4} stays fixed.
  {
    DynaSpecMock dm_d5;
    d::DSparkSchedule<DynaSpecMock> dsched_d5(dm_d5, 1, {.tree = 16, .tree_seqs = 1, .lookup = 0, .depths = {5}});
    dsched_d5.begin(0);
    dsched_d5.cost_model().observe(1, 10.2);
    dsched_d5.cost_model().observe(4, 13.7);
    dsched_d5.cost_model().observe(8, 18.2);
    dsched_d5.cost_model().observe(16, 26.6);
    dm_d5.regime = 0;
    const auto d5_hard = dsched_d5.first(0, 17, 5, 1);
    const auto d5_sp = d::spark::active_slot_sample_params()[0];
    dm_d5.regime = 1;
    const auto d5_conf = dsched_d5.first(0, 17, 5, 1);
    if (1 + static_cast<int>(d5_hard.size()) != 2 || 1 + static_cast<int>(d5_conf.size()) != 6 ||
        !(d5_sp.beam0_drop_cut >= 0.08f))
      throw std::runtime_error("P14-A: single-element depths={5} disabled beam-tree DynaSpec or Beam-0 early exit");

    DynaSpecMock dm_multi;
    d::DSparkSchedule<DynaSpecMock> dsched_multi(dm_multi, 1, {.tree = 16, .tree_seqs = 1, .lookup = 0, .depths = {5, 4}});
    dsched_multi.begin(0);
    dsched_multi.cost_model().observe(1, 10.2);
    dsched_multi.cost_model().observe(4, 13.7);
    dsched_multi.cost_model().observe(8, 18.2);
    dsched_multi.cost_model().observe(16, 26.6);
    dm_multi.regime = 0;
    const auto multi_hard = dsched_multi.first(0, 17, 5, 1);
    const auto multi_sp = d::spark::active_slot_sample_params()[0];
    if (1 + static_cast<int>(multi_hard.size()) != 16 || multi_sp.beam0_drop_cut != 0.f)
      throw std::runtime_error("P14-A: multi-entry depths={5,4} did not preserve fixed beam-tree depth");
  }

  std::cout << "DSpark P14-A: calibrated DynaSpec buckets={" << b2 << "," << b4 << "," << b6 << "," << b8 << ","
            << b12 << "," << b16 << "}, hard/easy=" << b16_hard << "/" << b16_easy
            << ", Beam-0 depth-5 protected, early-exit(d1=" << st_d1 << ", d2=" << st_d2 << ", rescue=" << st_rescue
            << ", cap2=" << st_cap2 << "), bit-exact greedy (" << emitted_all.size() << " tokens)\n";
}

// Verify P15-A: Screened DSpark LM head (TP8->TP4 lm2 merge bit-exactness, tile/row budgets,
// 2-bit screen + rescore beam parity, greedy order round-trip, 4-way beam_merge sub-reduction)
// and startup StepGraph pre-warm planners.
static void check_p15a_dspark_screen_and_prewarm() {
  namespace sp = xenithium::arch::deepseek41::spark;
  namespace k = xenithium::kernels;
  namespace d = xenithium::arch::deepseek41;

  // 1. TP8 -> TP4 DenseKind::i2 shard merge matches full-matrix quantize_i2_groups + pack_dense_i2 bit-for-bit.
  constexpr int n0 = 32, full_n = 2 * n0, kk = 256;
  std::mt19937 rng(20261501);
  std::normal_distribution<float> nd(0.f, 0.35f);
  std::vector<uint16_t> w_full(static_cast<size_t>(full_n) * kk);
  for (auto &v : w_full) v = k::bf16_bits(nd(rng));

  std::vector<uint8_t> q_full(static_cast<size_t>(full_n) * kk), p_full(k::dense_i2_bytes(full_n, kk));
  std::vector<float> s_full(static_cast<size_t>(kk / 128) * full_n);
  k::quantize_i2_groups(w_full.data(), full_n, kk, q_full.data(), s_full.data());
  k::pack_dense_i2(q_full.data(), full_n, kk, p_full.data());

  std::vector<uint8_t> q0(static_cast<size_t>(n0) * kk), p0(k::dense_i2_bytes(n0, kk));
  std::vector<uint8_t> q1(static_cast<size_t>(n0) * kk), p1(k::dense_i2_bytes(n0, kk));
  std::vector<float> s0(static_cast<size_t>(kk / 128) * n0), s1(static_cast<size_t>(kk / 128) * n0);
  k::quantize_i2_groups(w_full.data(), n0, kk, q0.data(), s0.data());
  k::pack_dense_i2(q0.data(), n0, kk, p0.data());
  k::quantize_i2_groups(w_full.data() + static_cast<size_t>(n0) * kk, n0, kk, q1.data(), s1.data());
  k::pack_dense_i2(q1.data(), n0, kk, p1.data());

  std::vector<uint8_t> p_merged;
  std::vector<float> s_merged;
  sp::merge_lm_i2_shards_host(p0.data(), s0.data(), p1.data(), s1.data(), n0, kk, p_merged, s_merged);
  if (p_merged != p_full || s_merged != s_full)
    throw std::runtime_error("P15-A: merged TP8->TP4 lm2 codes or scales differ from full TP4 pack");

  // 2. DSpark LM screen tile and row-cap budgets across TP4, PP2, and EP2.
  if (sp::dspark_lm_screen_tiles(32, 8, 0, true) != 32 || sp::dspark_lm_screen_tiles(32, 8, 64, true) != 32 ||
      sp::dspark_lm_screen_tiles(16, 8, 0, true) != 16 || sp::dspark_lm_screen_tiles(4, 8, 0, true) != 8 ||
      sp::dspark_lm_screen_tiles(0, 8, 64, true) != 0)
    throw std::runtime_error("P15-A: EP2 lm2 screen tile budget mismatch");
  if (sp::dspark_lm_screen_tiles(32, 8, 0, false) != 64 || sp::dspark_lm_screen_tiles(32, 4, 0, false) != 64 ||
      sp::dspark_lm_screen_tiles(16, 8, 0, false) != 32 || sp::dspark_lm_screen_tiles(16, 8, 64, false) != 64 ||
      sp::dspark_lm_screen_tiles(0, 8, 64, false) != 0)
    throw std::runtime_error("P15-A: TP4 lm2 screen tile budget mismatch");
  if (sp::dspark_lm_screen_max_rows(false, false, 32) != 16 ||
      sp::dspark_lm_screen_max_rows(true, false, 32) != 32 ||
      sp::dspark_lm_screen_max_rows(false, true, 32) != 32)
    throw std::runtime_error("P15-A: lm2 screen max_rows budget mismatch");

  // 3. 2-bit screen + exact rescore preserves greedy Markov beam tree identically on peaked logits.
  constexpr int vocab = 512, hidden = 128, depth = 4;
  std::vector<uint16_t> lm_bf16(static_cast<size_t>(vocab) * hidden);
  for (auto &v : lm_bf16) v = k::bf16_bits(nd(rng) * 0.25f);
  std::vector<float> x_in(static_cast<size_t>(depth) * hidden);
  for (auto &v : x_in) v = nd(rng);
  const std::array<int32_t, depth> winners = {37, 193, 321, 467};
  for (int r = 0; r < depth; ++r) {
    const int tok = winners[static_cast<size_t>(r)];
    for (int j = 0; j < hidden; ++j)
      lm_bf16[static_cast<size_t>(tok) * hidden + j] = k::bf16_bits(x_in[static_cast<size_t>(r) * hidden + j] * 1.4f);
  }
  std::vector<uint8_t> lm_q2(static_cast<size_t>(vocab) * hidden);
  std::vector<float> lm_s2(static_cast<size_t>(hidden / 128) * vocab);
  k::quantize_i2_groups(lm_bf16.data(), vocab, hidden, lm_q2.data(), lm_s2.data());
  std::vector<double> y_i2_d(static_cast<size_t>(depth) * vocab), y_exact_d(static_cast<size_t>(depth) * vocab);
  k::dense_ref_i2(x_in.data(), lm_q2.data(), lm_s2.data(), depth, vocab, hidden, y_i2_d.data());
  k::dense_ref_bf16(x_in.data(), lm_bf16.data(), depth, vocab, hidden, y_exact_d.data());
  std::vector<float> y_i2(y_i2_d.size()), y_exact(y_exact_d.size()), y_screened(y_exact_d.size(), -1e30f);
  for (size_t i = 0; i < y_exact.size(); ++i) {
    y_i2[i] = static_cast<float>(y_i2_d[i]);
    y_exact[i] = static_cast<float>(y_exact_d[i]);
  }
  constexpr int screen_t = 16;
  std::vector<int32_t> sel(screen_t);
  for (int r = 0; r < depth; ++r) {
    sp::prefilter_markov_tiles_ref(y_i2.data() + static_cast<size_t>(r) * vocab, vocab, screen_t, sel.data());
    for (int ti = 0; ti < screen_t; ++ti) {
      const int col0 = sel[static_cast<size_t>(ti)] * 16;
      for (int lane = 0; lane < 16; ++lane)
        y_screened[static_cast<size_t>(r) * vocab + col0 + lane] = y_exact[static_cast<size_t>(r) * vocab + col0 + lane];
    }
  }
  std::vector<uint16_t> w1(static_cast<size_t>(vocab) * sp::markov_width, k::bf16_bits(0.f));
  std::vector<uint16_t> w2_bf16(static_cast<size_t>(vocab) * sp::markov_width, k::bf16_bits(0.f));
  for (int i = 0; i < vocab; ++i) {
    w1[static_cast<size_t>(i) * sp::markov_width + (i % 16)] = k::bf16_bits(0.25f);
    w2_bf16[static_cast<size_t>(i) * sp::markov_width + (i % 16)] = k::bf16_bits(0.25f);
  }
  std::vector<int8_t> w2_i8;
  std::vector<float> w2_sc;
  sp::quantize_pack_markov_w2(w2_bf16.data(), vocab, w2_i8, w2_sc);
  sp::MarkovBeamTree tree_full{}, tree_scr{};
  std::vector<int32_t> ids_full, ids_scr;
  sp::markov_beam_expand_ref(5, depth, vocab, w1.data(), w2_i8.data(), w2_sc.data(), y_exact.data(), 0, 8, {},
                             tree_full, &ids_full);
  sp::markov_beam_expand_ref(5, depth, vocab, w1.data(), w2_i8.data(), w2_sc.data(), y_screened.data(), screen_t, 8,
                             {}, tree_scr, &ids_scr);
  if (ids_full != ids_scr || tree_full.count != tree_scr.count)
    throw std::runtime_error("P15-A: screened DSpark LM head diverged from full LM head on peaked greedy beam");
  for (int i = 0; i < tree_full.count; ++i)
    if (tree_full.ids[i] != tree_scr.ids[i] || tree_full.parent[i] != tree_scr.parent[i])
      throw std::runtime_error("P15-A: screened beam tree node mismatch");

  // 4. Greedy beam_pack_tile order round-trip and 4-way beam_merge sub-reduction parity.
  const std::array<float, 10> probes = {
      -std::numeric_limits<float>::infinity(), -1234.5f, -1e-20f, -0.0f, 0.0f,
      1e-30f, 0.5f, 17.25f, 1e20f, std::numeric_limits<float>::infinity()};
  for (float v : probes) {
    const float rt = sp::markov_score_from_order(sp::markov_order_f32(v));
    if (v == 0.f) {
      if (!(rt == 0.f && !std::signbit(rt))) throw std::runtime_error("P15-A: signed-zero order round-trip failed");
    } else if (std::bit_cast<uint32_t>(rt) != std::bit_cast<uint32_t>(v)) {
      throw std::runtime_error("P15-A: greedy order_scores -> markov_score_from_order bit mismatch");
    }
  }
  const float nan_rt = sp::markov_score_from_order(sp::markov_order_f32(std::numeric_limits<float>::quiet_NaN()));
  if (!std::isinf(nan_rt) || nan_rt > 0.f)
    throw std::runtime_error("P15-A: NaN order round-trip did not map to -INFINITY");

  // Compare sequential vs 4-way strided beam_merge over 64 tiles.
  std::vector<float> tile_max(64), tile_sum(64);
  for (int l = 0; l < 64; ++l) {
    tile_max[static_cast<size_t>(l)] = -4.f + 0.15f * static_cast<float>((l * 19) % 64);
    tile_sum[static_cast<size_t>(l)] = 1.f + 0.05f * static_cast<float>((l * 7) % 16);
  }
  float seq_m = -std::numeric_limits<float>::infinity(), seq_s = 0.f;
  for (int l = 0; l < 64; ++l) sp::beam_combine_lse_host(seq_m, seq_s, tile_max[l], tile_sum[l]);
  float par_m = -std::numeric_limits<float>::infinity(), par_s = 0.f;
  for (int sub = 0; sub < 4; ++sub) {
    float sm = -std::numeric_limits<float>::infinity(), ss = 0.f;
    for (int l = sub; l < 64; l += 4) sp::beam_combine_lse_host(sm, ss, tile_max[l], tile_sum[l]);
    sp::beam_combine_lse_host(par_m, par_s, sm, ss);
  }
  if (seq_m != par_m || std::abs(seq_s - par_s) > 1e-4f * seq_s)
    throw std::runtime_error("P15-A: 4-way beam_merge LSE reduction diverged from sequential");

  // 5. Startup StepGraph pre-warm planners (bare, linear, beam8, beam16, single-bound vs multi-bound, cold vs resident).
  const auto bare_lin = sp::prewarm_linear_rows(0, false, 0, 32);
  const auto bare_tree = sp::prewarm_tree_rows(false, 0, 32);
  if (bare_lin != std::vector<int>({1}) || !bare_tree.empty())
    throw std::runtime_error("P15-A: bare pre-warm row plan mismatch");
  const auto lin3_rows = sp::prewarm_linear_rows(3, false, 0, 32);
  if (lin3_rows != std::vector<int>({1, 2, 3, 4}))
    throw std::runtime_error("P15-A: lin3 pre-warm row plan mismatch");
  const auto b8_lin = sp::prewarm_linear_rows(5, true, 8, 32);
  const auto b8_tree = sp::prewarm_tree_rows(true, 8, 32);
  if (b8_lin != std::vector<int>({1, 2, 4, 6, 8}) || b8_tree != std::vector<int>({4, 6, 8}))
    throw std::runtime_error("P15-A: beam8 pre-warm row plan mismatch");
  const auto b16_tree = sp::prewarm_tree_rows(true, 16, 32);
  if (b16_tree != std::vector<int>({4, 6, 8, 12, 16}))
    throw std::runtime_error("P15-A: beam16 pre-warm row plan mismatch");
  if (sp::prewarm_csa_bounds(16384, true, true) != std::vector<int64_t>({1024, 4096, 16384}) ||
      sp::prewarm_csa_bounds(16384, false, true) != std::vector<int64_t>({1024, 4096}) ||
      sp::prewarm_csa_bounds(16384, true, false) != std::vector<int64_t>({4096}) ||
      sp::prewarm_csa_bounds(2048, true, false) != std::vector<int64_t>({1024}))
    throw std::runtime_error("P15-A: CSA bound pre-warm plan mismatch");

  for (int64_t bound : {int64_t(1024), int64_t(4096), int64_t(16384)}) {
    const int64_t pos0 = sp::prewarm_prompt_len_for_bound(bound, 16, 16384);
    for (int r : {1, 2, 4, 6, 8, 12, 16}) {
      const auto lk = d::StepGraphKey::make(r, 0, pos0 + r, 16384, 0, 0);
      if (lk.bound != bound) throw std::runtime_error("P15-A: prewarm_prompt_len_for_bound missed target CSA bound");
    }
  }
  for (int r : b16_tree) {
    const auto mask = sp::prewarm_tree_mask(r);
    if (mask.rows != r || mask.is_chain() || mask.max_depth < 1 || mask.max_depth >= r)
      throw std::runtime_error("P15-A: invalid prewarm_tree_mask");
    const auto nk = d::StepGraphKey::make_native_tree(r, 2049 + mask.max_depth + 1, 16384, 0, 0);
    const auto lk = d::StepGraphKey::make(r, 0, 2049 + r, 16384, 0, 0);
    if (nk.bound != 4096 || nk.bucket() == lk.bucket())
      throw std::runtime_error("P15-A: prewarm_tree_mask did not hit distinct native_tree StepGraph bucket");
  }
  if (sp::resolve_lookup_len(0, 4) != 0 || sp::resolve_lookup_len(-1, 4) != 0 ||
      sp::resolve_lookup_len(0, 0) != 0 || sp::resolve_lookup_len(1, 4) != 4 ||
      sp::resolve_lookup_len(1, 0) != 4 || sp::resolve_lookup_len(1, 6) != 6 ||
      sp::resolve_lookup_len(4, 4) != 4 || sp::resolve_lookup_len(2, 4) != 2 ||
      sp::resolve_lookup_len(99, 4) != 8)
    throw std::runtime_error("P15-A: resolve_lookup_len mismatch");

  std::cout << "DSpark P15-A: lm2 TP8->TP4 merge bit-exact, screened beam parity exact, "
            << "4-way beam_merge parity ok, StepGraph pre-warm plans verified\n";
}

// Verify P18-B: confidence-gated 2-pass iterative DSpark (depth 5 -> 10, zero L.cache mutation),
// R=32 Markov/SAM tree cap + deep leaf grafting (depth 5 & 10 leaves), and DynaSpec {2..32} buckets.
static void check_p18b_twopass_sam32_dynaspec() {
  namespace sp = xenithium::arch::deepseek41::spark;
  namespace d = xenithium::arch::deepseek41;
  namespace core = xenithium::core;

  // 1. Header-level R=32 caps and pre-warm tree row plans.
  if (sp::markov_tree_max_nodes != 32 || sp::markov_tree_max_nodes > d::NativeTreeMask::kMaxNodes ||
      core::SuffixDrafter::kBeamFusionMaxNodes != 32 || core::VerifyPrefetchResult::kMaxRows != 32)
    throw std::runtime_error("P18-B: R=32 tree or prefetch cap mismatch");
  if (sp::prewarm_tree_rows(true, 32, 32) != std::vector<int>({4, 6, 8, 12, 16, 24, 32}) ||
      sp::prewarm_tree_rows(true, 24, 32) != std::vector<int>({4, 6, 8, 12, 16, 24}))
    throw std::runtime_error("P18-B: prewarm_tree_rows did not include 24 and 32 buckets");

  // 2. Confidence gating for Pass-2 launch (cum_prob >= 0.30 or step_prob >= 0.70, greedy, full depth 5).
  const sp::MarkovBeamLeaf leaf_cum{5, 5, 42, 0.62f, 0.31f};
  const sp::MarkovBeamLeaf leaf_step{5, 5, 42, 0.72f, 0.22f};
  const sp::MarkovBeamLeaf leaf_low{5, 5, 42, 0.65f, 0.25f};
  const sp::MarkovBeamLeaf leaf_short{3, 3, 42, 0.90f, 0.75f};
  const sp::MarkovBeamLeaf leaf_mask{5, 5, DSpark::mask, 0.95f, 0.85f};
  if (!sp::markov_pass2_should_launch(leaf_cum, 5, 5, false) ||
      !sp::markov_pass2_should_launch(leaf_step, 5, 5, false) ||
      sp::markov_pass2_should_launch(leaf_low, 5, 5, false) ||
      sp::markov_pass2_should_launch(leaf_short, 5, 5, false) ||
      sp::markov_pass2_should_launch(leaf_mask, 5, 5, false) ||
      sp::markov_pass2_should_launch(leaf_cum, 5, 5, true) ||
      sp::markov_pass2_should_launch(leaf_cum, 5, 0, false))
    throw std::runtime_error("P18-B: markov_pass2_should_launch confidence/safety gate mismatch");

  // 3. DepthAcceptCalibrator::evaluate_pass2 auto-gating across hard, degraded, cold, and high-acc streams.
  d::DraftCostNNLS cost_iq3(0.95, 11.0, 0.40, 0.19);
  cost_iq3.observe(1, 12.5);
  cost_iq3.observe(4, 17.0);
  cost_iq3.observe(8, 22.8);
  cost_iq3.observe(16, 33.6);
  cost_iq3.observe(32, 52.7);

  const float pa_cold[15] = {-1.f, -1.f, -1.f, -1.f, -1.f, -1.f, -1.f, -1.f, -1.f, -1.f, -1.f, -1.f, -1.f, -1.f, -1.f};
  const int obs_zero[15]{};
  const float pa_hard[15] = {0.25f, 0.20f, 0.15f, 0.12f, 0.10f, -1.f, -1.f, -1.f, -1.f, -1.f, -1.f, -1.f, -1.f, -1.f, -1.f};
  const int obs_p1[15] = {10, 10, 10, 10, 10, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
  const float pa_lag_fail[15] = {0.85f, 0.85f, 0.85f, 0.85f, 0.85f, 0.12f, 0.10f, 0.08f, 0.08f, 0.08f, -1.f, -1.f, -1.f, -1.f, -1.f};
  const int obs_p2[15] = {15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 0, 0, 0, 0, 0};
  const float pa_easy[15] = {0.90f, 0.88f, 0.86f, 0.84f, 0.82f, 0.80f, 0.78f, 0.75f, 0.72f, 0.70f, 0.70f, 0.68f, 0.65f, 0.62f, 0.60f};
  const auto dec_cold = cost_iq3.evaluate_pass2(pa_cold, obs_zero, nullptr, 32, 1.2);
  const auto dec_hard = cost_iq3.evaluate_pass2(pa_hard, obs_p1, nullptr, 32, 1.2);
  const auto dec_fail = cost_iq3.evaluate_pass2(pa_lag_fail, obs_p2, nullptr, 32, 1.2);
  const auto dec_easy = cost_iq3.evaluate_pass2(pa_easy, obs_p2, nullptr, 32, 1.2);
  const auto dec_pp2 = cost_iq3.evaluate_pass2(pa_easy, obs_p2, nullptr, 32, 0.0);
  if (!dec_cold.enable || dec_hard.enable || dec_fail.enable || !dec_easy.enable || !(dec_easy.net_tps_delta > 0.0) ||
      !dec_pp2.enable || !(dec_pp2.net_tps_delta > dec_easy.net_tps_delta))
    throw std::runtime_error("P18-B: DepthAcceptCalibrator::evaluate_pass2 gating failed");

  // 4. 2-pass candidate merge (depths 1..10, <= 32 nodes), strict topological parent order,
  // exact cum_prob chain rule, and zero uncommitted L.cache addressing invariant.
  sp::MarkovBeamState st1{};
  st1.cands[0] = {7, -1, 0, 0, 1.f, 1.f, 0.f};
  st1.cand_count = 1;
  float cp1 = 1.f;
  int16_t par1 = 0;
  for (int d_i = 1; d_i <= 5; ++d_i) {
    const float step_p = 0.82f;
    cp1 *= step_p;
    const int16_t cur = static_cast<int16_t>(st1.cand_count);
    st1.cands[st1.cand_count++] = {100 + d_i, par1, static_cast<int8_t>(d_i), 0, step_p, cp1, 5.f};
    st1.cands[st1.cand_count++] = {200 + d_i, par1, static_cast<int8_t>(d_i), 1, 0.14f, (cp1 / step_p) * 0.14f, 3.f};
    st1.cands[st1.cand_count++] = {300 + d_i, par1, static_cast<int8_t>(d_i), 2, 0.03f, (cp1 / step_p) * 0.03f, 1.f};
    par1 = cur;
  }
  const sp::MarkovBeamLeaf found_leaf = sp::find_markov_beam0_leaf(st1.cands, st1.cand_count, 5);
  if (found_leaf.idx != 13 || found_leaf.depth != 5 || found_leaf.token != 105 ||
      !sp::markov_pass2_should_launch(found_leaf, 5, 5, false))
    throw std::runtime_error("P18-B: find_markov_beam0_leaf missed Pass-1 depth-5 leaf");

  sp::MarkovBeamState st2{};
  st2.cands[0] = {found_leaf.token, -1, 0, 0, 1.f, 1.f, 0.f};
  st2.cand_count = 1;
  float cp2 = 1.f;
  int16_t par2 = 0;
  for (int d_i = 1; d_i <= 5; ++d_i) {
    const float step_p = 0.80f;
    cp2 *= step_p;
    const int16_t cur = static_cast<int16_t>(st2.cand_count);
    st2.cands[st2.cand_count++] = {105 + d_i, par2, static_cast<int8_t>(d_i), 0, step_p, cp2, 4.8f};
    st2.cands[st2.cand_count++] = {250 + d_i, par2, static_cast<int8_t>(d_i), 1, 0.15f, (cp2 / step_p) * 0.15f, 2.8f};
    st2.cands[st2.cand_count++] = {350 + d_i, par2, static_cast<int8_t>(d_i), 2, 0.04f, (cp2 / step_p) * 0.04f, 1.0f};
    par2 = cur;
  }

  std::array<sp::MarkovBeamCand, sp::markov_beam_max_cand_2pass> merged{};
  const int merged_n = sp::merge_markov_two_pass_cands(st1, found_leaf, st2, merged.data(), static_cast<int>(merged.size()));
  if (merged_n != st1.cand_count + st2.cand_count - 1)
    throw std::runtime_error("P18-B: merge_markov_two_pass_cands count mismatch");
  for (int i = 1; i < merged_n; ++i) {
    if (merged[static_cast<size_t>(i)].parent < 0 || merged[static_cast<size_t>(i)].parent >= i)
      throw std::runtime_error("P18-B: merged 2-pass candidates broke causal parent order");
  }
  const auto &d10_cand = merged[static_cast<size_t>(st1.cand_count + 12)];
  if (d10_cand.depth != 10 || d10_cand.token != 110 || std::abs(d10_cand.cum_prob - found_leaf.cum_prob * cp2) > 1e-5f)
    throw std::runtime_error("P18-B: merged depth-10 token or chain-rule cum_prob mismatch");

  sp::MarkovBeamTree tree32{};
  sp::build_markov_beam_tree(merged.data(), merged_n, 7, 32, tree32, false);
  if (tree32.count != 31 || tree32.mask.max_depth != 10 || tree32.parent[0] != -1)
    throw std::runtime_error("P18-B: 2-pass build_markov_beam_tree did not reach depth 10 inside R<=32");
  for (int d_i = 1; d_i <= 10; ++d_i) {
    if (tree32.ids[d_i] != 100 + d_i || tree32.parent[d_i] != d_i - 1)
      throw std::runtime_error("P18-B: 2-pass Beam-0 depth-10 spine displaced");
  }
  const auto chk32 = d::NativeTreeMask::from_parents(tree32.parent, tree32.count);
  for (int r = 0; r < tree32.count; ++r) {
    if (tree32.mask.tree_mask[r] != chk32.tree_mask[r])
      throw std::runtime_error("P18-B: 2-pass NativeTreeMask bitmask mismatch");
  }
  // Verify Position{slot, p0} attention read boundary stays strictly inside committed [0..p0-1] even for p0 < 128.
  const sp::Position p_small{0, 7};
  if (p_small.history() != 7 || p_small.past(6) != 6)
    throw std::runtime_error("P18-B: committed L.cache Position boundary check failed");

  // 5. DynaSpec {2, 4, 6, 8, 12, 16, 24, 32} bucket selection including R=24 and R=32 regimes.
  int8_t par_24[32]{};
  float sp_24[32]{};
  int8_t par_32[32]{};
  float sp_32[32]{};
  par_24[0] = par_32[0] = -1;
  sp_24[0] = sp_32[0] = 1.f;
  // R=24 regime: deep confident chain (1..23) + weak tail (24..31).
  for (int r = 1; r < 32; ++r) {
    par_24[r] = static_cast<int8_t>(r < 24 ? (r - 1) : (r - 24));
    sp_24[r] = r < 24 ? 0.90f : 0.02f;
  }
  // R=32 regime: deep confident chain (1..20) + confident Beam-1 branch (21..31 off root).
  for (int r = 1; r <= 20; ++r) {
    par_32[r] = static_cast<int8_t>(r - 1);
    sp_32[r] = r == 1 ? 0.56f : 0.93f;
  }
  for (int r = 21; r < 32; ++r) {
    par_32[r] = static_cast<int8_t>(r == 21 ? 0 : (r - 1));
    sp_32[r] = r == 21 ? 0.42f : 0.93f;
  }
  float pa_high_deep[15];
  int obs_deep[15];
  for (int i = 0; i < 15; ++i) {
    pa_high_deep[i] = 0.94f;
    obs_deep[i] = 20;
  }
  const int b24 = cost_iq3.pick_tree_nodes(par_24, sp_24, 32, pa_high_deep, obs_deep, nullptr, 1.2, true);
  const int b32 = cost_iq3.pick_tree_nodes(par_32, sp_32, 32, pa_high_deep, obs_deep, nullptr, 1.2, true);
  if (b24 != 24 || b32 != 32)
    throw std::runtime_error("P18-B: DynaSpec failed to select R=24/R=32 buckets: got " +
                             std::to_string(b24) + "," + std::to_string(b32));

  // 6. End-to-end DSparkSchedule (opt.tree = 32, lookup = 4): 2-pass depth-10 tree + SAM leaf grafting
  // up to R=32, zero L.cache mutation on Pass 2, Beam-1 protection, and bit-exact greedy output.
  struct TwoPassSam32Mock {
    struct Cfg { int vocab = 1024; } cfg;
    const Cfg &config() const { return cfg; }
    int64_t capacity() const { return 512; }
    int step_rows_cap() const { return 64; }
    int draft_depth() const { return 5; }
    bool tree_enabled() const { return true; }
    bool step_recorded() const { return true; }
    int64_t position(int) const { return static_cast<int64_t>(seq.size()); }

    std::vector<int32_t> seq;
    std::vector<std::vector<int32_t>> node_seqs;
    std::vector<int32_t> last_picks;
    std::vector<int> seen_rows;
    int64_t cache_committed_end = 0;
    int pass2_launches = 0;
    int regime = 0;  // 0: easy 2-pass + suffix leaf repeat, 1: hard low-conf (R=2, pass2 off)

    int32_t target_next(const std::vector<int32_t> &s) const {
      if (!s.empty() && s.back() == 53) return 400;
      if (!s.empty() && s.back() >= 400 && s.back() < 425) return s.back() + 1;
      uint64_t h = 0x517cc1b727220a95ull;
      for (int32_t t : s) {
        h ^= static_cast<uint64_t>(static_cast<uint32_t>(t)) + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2);
        h *= 0xbf58476d1ce4e5b9ull;
      }
      return static_cast<int32_t>(1 + ((h >> 17) % 900));
    }

    sp::MarkovBeamTree draft_beam_tree(int slot, int32_t anchor, int depth, int budget) {
      const auto params = sp::active_slot_sample_params()[static_cast<size_t>(slot)];
      const int64_t p0 = position(slot);
      cache_committed_end = p0;
      const int64_t end_before_p2 = cache_committed_end;

      sp::MarkovBeamTree t{};
      t.ids[0] = anchor;
      t.parent[0] = -1;
      t.step_prob[0] = t.cum_prob[0] = 1.f;
      t.count = 1;
      std::vector<int32_t> sim = seq;
      sim.push_back(anchor);

      const bool easy = (regime == 0);
      const int d1 = std::min(depth, 5);
      float cp = 1.f;
      for (int i = 1; i <= d1; ++i) {
        const int32_t nxt = easy ? target_next(sim) : static_cast<int32_t>(950 + i);
        const float stp = easy ? 0.88f : 0.05f;
        cp *= stp;
        t.ids[t.count] = nxt;
        t.parent[t.count] = static_cast<int8_t>(i - 1);
        t.step_prob[t.count] = stp;
        t.cum_prob[t.count] = cp;
        ++t.count;
        sim.push_back(nxt);
      }
      // Confidence-gated Pass 2 (depths 6..10): must never mutate cache_committed_end!
      const sp::MarkovBeamLeaf lf{d1, d1, t.ids[d1], t.step_prob[d1], t.cum_prob[d1]};
      if (sp::markov_pass2_should_launch(lf, d1, params.pass2_depth, params.inv_temp > 0.f)) {
        ++pass2_launches;
        for (int i = 1; i <= params.pass2_depth && t.count < budget && t.count < sp::markov_tree_max_nodes; ++i) {
          const int32_t nxt = target_next(sim);
          const float stp = 0.90f;
          cp *= stp;
          t.ids[t.count] = nxt;
          t.parent[t.count] = static_cast<int8_t>(t.count - 1);
          t.step_prob[t.count] = stp;
          t.cum_prob[t.count] = cp;
          ++t.count;
          sim.push_back(nxt);
        }
        if (cache_committed_end != end_before_p2)
          throw std::runtime_error("P18-B: Pass 2 mutated committed L.cache watermark");
      }
      // Add Beam-1 side branch at root so tree is non-chain and Beam-1 protection is exercised.
      if (t.count < budget && t.count < sp::markov_tree_max_nodes) {
        const int32_t b1_tok = (t.ids[1] % 900) + 1;
        t.ids[t.count] = b1_tok;
        t.parent[t.count] = 0;
        t.step_prob[t.count] = easy ? 0.11f : 0.04f;
        t.cum_prob[t.count] = t.step_prob[t.count];
        ++t.count;
      }
      d::NativeTreeMask::build_unchecked(t.parent, t.count, t.mask);
      return t;
    }

    void verify_tree_mask(int, const int32_t *toks, const d::NativeTreeMask &mask) {
      seen_rows.push_back(mask.rows);
      node_seqs.resize(static_cast<size_t>(mask.rows));
      last_picks.resize(static_cast<size_t>(mask.rows));
      for (int r = 0; r < mask.rows; ++r) {
        std::vector<int32_t> s = seq;
        for (int j = 0; j < mask.rows; ++j)
          if (mask.attends(r, j)) s.push_back(toks[j]);
        last_picks[static_cast<size_t>(r)] = target_next(s);
        node_seqs[static_cast<size_t>(r)] = std::move(s);
      }
    }
    void accept_tree_path(int, const int *path, int n) { seq = node_seqs[static_cast<size_t>(path[n - 1])]; }
    void verify_batch(const std::vector<int> &, const int32_t *toks, int width) {
      seen_rows.push_back(width);
      last_picks.clear();
      for (int i = 0; i < width; ++i) {
        seq.push_back(toks[i]);
        last_picks.push_back(target_next(seq));
      }
    }
    void discard_suffix(int n, int) { seq.resize(seq.size() - static_cast<size_t>(n)); }
    std::vector<d::DraftRow> draft_batch(const std::vector<int> &, const std::vector<int32_t> &, int) { return {}; }
    std::vector<int32_t> tokens(int rows) const { return {last_picks.begin(), last_picks.begin() + rows}; }
    void logits(int, std::vector<float> &) {}
  };

  TwoPassSam32Mock mock;
  // Seed prompt history with 406..425 + novel tail 50,51,52 so anchor 53 has NO root prompt match:
  // Pass 1 drafts 400..404, Pass 2 drafts 405..409, and depth-10 leaf grafts 20 suffix tokens into R=32!
  for (int32_t t = 406; t <= 425; ++t) mock.seq.push_back(t);
  mock.seq.push_back(50);
  mock.seq.push_back(51);
  mock.seq.push_back(52);

  d::DSparkSchedule<TwoPassSam32Mock> sched(mock, 1, {.tree = 32, .tree_seqs = 1, .lookup = 4});
  sched.begin(0);
  sched.prompt(0, mock.seq.data(), static_cast<int>(mock.seq.size()));
  if (sched.max_tree_nodes() != 32) throw std::runtime_error("P18-B: DSparkSchedule max_tree_nodes != 32");

  // Step 0 (pre-calibration): full 2-pass (depth 10) + 20-token suffix graft fills R=32 with Beam-1 intact!
  int32_t cur_tok = 53;
  std::vector<int32_t> ref_seq = mock.seq;
  auto drafts = sched.first(0, cur_tok, 5, 1);
  const auto &par1_v = sched.parents(0);
  if (mock.pass2_launches != 1 || static_cast<int>(par1_v.size()) != 32)
    throw std::runtime_error("P18-B: 2-pass + suffix R=32 first draft did not trigger full 32-node tree");
  // Verify Beam-1 side branch (second child of root) survived grafting inside R=32.
  int root_children = 0;
  for (size_t r = 1; r < par1_v.size(); ++r) root_children += (par1_v[r] == 0);
  if (root_children < 2) throw std::runtime_error("P18-B: Beam-1 side branch lost during R=32 suffix graft");

  // Calibrate NNLS cost model after Step 0 first draft so Steps 1..2 exercise DynaSpec R=2..32 switching.
  sched.cost_model().observe(1, 12.5);
  sched.cost_model().observe(8, 22.8);
  sched.cost_model().observe(16, 33.6);
  sched.cost_model().observe(32, 52.7);

  std::vector<int32_t> emitted;
  for (int step = 0; step < 3; ++step) {
    std::vector<int32_t> seg{cur_tok};
    seg.insert(seg.end(), drafts.begin(), drafts.end());
    const auto &par = sched.parents(0);
    sched.verify({{0, seg.data(), static_cast<int>(seg.size()), par.empty() ? nullptr : par.data()}});
    std::vector<int32_t> pks(seg.size());
    sched.picks(static_cast<int>(seg.size()), pks.data());
    std::vector<int> path{0};
    std::vector<int32_t> em{pks[0]};
    int cur = 0;
    while (true) {
      int nxt = -1;
      for (int r = cur + 1; r < static_cast<int>(seg.size()); ++r) {
        const int p = par.empty() ? (r - 1) : par[static_cast<size_t>(r)];
        if (p == cur && seg[static_cast<size_t>(r)] == em.back()) { nxt = r; break; }
      }
      if (nxt < 0) break;
      path.push_back(nxt);
      em.push_back(pks[static_cast<size_t>(nxt)]);
      cur = nxt;
    }
    emitted.insert(emitted.end(), em.begin(), em.end());
    cur_tok = em.back();
    // Step 1 is hard, thus Pass 2 is skipped and DynaSpec drops to R=2. The draft after step 2 is never verified.
    mock.regime = (step == 1) ? 0 : 1;
    drafts = sched.accept({{static_cast<int>(path.size()), em.data(), 5, par.empty() ? nullptr : path.data()}})[0];
  }
  // Verify 100% bit-exact greedy target parity against reference sequence.
  int32_t ref_tok = 53;
  for (int32_t got : emitted) {
    ref_seq.push_back(ref_tok);
    if (got != mock.target_next(ref_seq))
      throw std::runtime_error("P18-B: 2-pass + SAM32 schedule diverged from exact greedy target");
    ref_tok = got;
  }
  bool saw_r32 = false, saw_compact = false, saw_rescaled = false;
  for (size_t i = 0; i < mock.seen_rows.size(); ++i) {
    saw_r32 |= (mock.seen_rows[i] == 32);
    saw_compact |= (mock.seen_rows[i] == 2);
    if (i == 2) saw_rescaled = (mock.seen_rows[i] >= 12);
  }
  if (!saw_r32 || !saw_compact || !saw_rescaled || mock.pass2_launches != 2 || emitted.size() < 28)
    throw std::runtime_error("P18-B: end-to-end 2-pass/DynaSpec R=32 + compact transition mismatch");

  std::cout << "DSpark P18-B: 2-pass DSpark (depth 5->10, zero L.cache mutation), R=32 SAM leaf graft, "
            << "DynaSpec {2..32} (b24=" << b24 << ", b32=" << b32 << "), bit-exact greedy ("
            << emitted.size() << " tokens)\n";
}

// Verify P19-B16-DRAFT: 16 streams draft 48 rows in one launch, verify 32, 48, 64 or mixed rows with the exact
// target tokens (also with wrong drafts), reuse deeper and wider pre-drafts, and fit U(R) to measured experts.
static void check_p19_b16_draft_sched() {
  namespace d = xenithium::arch::deepseek41;
  constexpr int B = 16;
  struct WindowMock {
    struct Cfg { int vocab = 512; } cfg;
    std::vector<std::vector<uint64_t>> hist;
    std::vector<int32_t> last_picks;
    std::vector<d::DraftRow> pending;
    int sync_drafts = 0, async_submits = 0, max_draft_rows = 0, max_verify_rows = 0;
    WindowMock() {
      for (int i = 0; i < B; ++i) hist.push_back({0x1111222233334444ull * uint64_t(i + 1)});
    }
    static uint64_t mix(uint64_t h, int32_t t) {
      h ^= uint64_t(uint32_t(t)) + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2);
      return h * 0xbf58476d1ce4e5b9ull;
    }
    static int32_t pick(uint64_t h) { return int32_t(1 + ((h >> 17) % 509)); }
    const Cfg &config() const { return cfg; }
    int64_t capacity() const { return 256; }
    int step_rows_cap() const { return 64; }
    int draft_depth() const { return 5; }
    bool tree_enabled() const { return false; }
    int64_t position(int sl) const { return static_cast<int64_t>(hist[sl].size()) - 1; }
    // About one draft in four is wrong.
    d::DraftRow make_row(uint64_t h, int32_t anchor, int depth) const {
      d::DraftRow r;
      h = mix(h, anchor);
      for (int j = 0; j < depth; ++j) {
        const int32_t good = pick(h), tok = (h >> 40) % 4 ? good : good % 509 + 1;
        r.ids.push_back(tok);
        r.alternate.push_back(tok % 509 + 1);
        r.confidence.push_back(0.92f);
        h = mix(h, tok);
      }
      return r;
    }
    void submit_draft_async(const std::vector<int> &slots, const std::vector<int32_t> &anchors,
                            const std::vector<int64_t> &positions, int depth) {
      ++async_submits;
      max_draft_rows = std::max(max_draft_rows, static_cast<int>(slots.size()) * depth);
      pending.clear();
      for (size_t i = 0; i < slots.size(); ++i)
        pending.push_back(make_row(hist[slots[i]].at(static_cast<size_t>(positions[i])), anchors[i], depth));
    }
    std::vector<d::DraftRow> take_draft_async(const std::vector<int> &, int) { return std::exchange(pending, {}); }
    std::vector<d::DraftRow> draft_batch(const std::vector<int> &slots, const std::vector<int32_t> &anchors, int depth) {
      ++sync_drafts;
      max_draft_rows = std::max(max_draft_rows, static_cast<int>(slots.size()) * depth);
      std::vector<d::DraftRow> out;
      for (size_t i = 0; i < slots.size(); ++i) out.push_back(make_row(hist[slots[i]].back(), anchors[i], depth));
      return out;
    }
    void verify_window(const d::BatchWindow &w) {
      if (!w.valid(B, capacity()) || w.bucket_rows > step_rows_cap())
        throw std::runtime_error("P19-B16: invalid verify window");
      max_verify_rows = std::max(max_verify_rows, w.active_rows);
      last_picks.assign(static_cast<size_t>(w.bucket_rows), 0);
      for (int r = 0; r < w.active_rows; ++r) {
        const auto &row = w.rows[static_cast<size_t>(r)];
        auto &h = hist[row.slot];
        h.push_back(mix(h.back(), row.token));
        last_picks[static_cast<size_t>(r)] = pick(h.back());
      }
    }
    void verify_batch(const std::vector<int> &slots, const int32_t *toks, int width) {
      last_picks.clear();
      for (size_t i = 0; i < slots.size(); ++i)
        for (int j = 0; j < width; ++j) {
          hist[slots[i]].push_back(mix(hist[slots[i]].back(), toks[i * width + j]));
          last_picks.push_back(pick(hist[slots[i]].back()));
        }
    }
    void discard_suffix(int n, int sl) { hist[sl].resize(hist[sl].size() - static_cast<size_t>(n)); }
    std::vector<int32_t> tokens(int rows) const { return {last_picks.begin(), last_picks.begin() + rows}; }
    void logits(int, std::vector<float> &) {}
  };
  using Sched = d::DSparkSchedule<WindowMock>;
  const d::DSparkOptions opt{.varlen = 1, .coarse_buckets = 1};

  // 1. The depth cap keeps every stream count in one 48-row launch.
  {
    WindowMock m;
    Sched s(m, B, opt);
    if (s.window_depth(16) != 3 || s.window_depth(12) != 4 || s.window_depth(9) != 5 || s.window_depth(1) != 5)
      throw std::runtime_error("P19-B16: wrong window draft depth");
    for (int n = 1; n <= B; ++n)
      if (n * s.window_depth(n) > d::spark::dspark_draft_rows)
        throw std::runtime_error("P19-B16: a draft does not fit in one launch");
  }

  // 2. Every stream emits the target's own sequence, for each verify width.
  // want: draft rows per stream (-1 = mixed 0..3). idle: some streams request no draft (SAM supplied them).
  // cut: one step ends a stream's accept early, thus its pre-draft must miss. sampled: stream 5 is sampled.
  constexpr int steps = 10;
  auto run = [&](int want, bool idle, bool cut, bool sampled) {
    WindowMock m;
    Sched s(m, B, opt);
    std::vector<int32_t> anchor(B);
    std::vector<uint64_t> ref(B);
    std::vector<std::vector<int32_t>> drafts(B);
    for (int i = 0; i < B; ++i) {
      ref[i] = m.hist[i].back();
      anchor[i] = 9 + i;
      s.begin(i);
    }
    if (sampled) s.set_draft_sampling(5, 0x77ull, 1, 1.f);
    for (int i = 0; i < B; ++i) drafts[i] = s.first(i, anchor[i], 5, B);
    int rejected = 0, cuts = 0;
    for (int step = 0; step < steps; ++step) {
      std::vector<std::vector<int32_t>> seg(B);
      std::vector<xenithium::core::StepModel::SpecSeg> segs;
      int rows = 0;
      for (int i = 0; i < B; ++i) {
        const int n = std::min(want < 0 ? i % 4 : want, static_cast<int>(drafts[i].size()));
        seg[i] = {anchor[i]};
        seg[i].insert(seg[i].end(), drafts[i].begin(), drafts[i].begin() + n);
        segs.push_back({i, seg[i].data(), n + 1});
        rows += n + 1;
      }
      s.verify(segs);
      std::vector<int32_t> picks(static_cast<size_t>(rows));
      s.picks(rows, picks.data());
      std::vector<xenithium::core::StepModel::SpecAccept> acc;
      for (int i = 0, at = 0; i < B; at += static_cast<int>(seg[i].size()), ++i) {
        const int32_t *p = picks.data() + at;
        const int n = static_cast<int>(seg[i].size());
        int keep = 1;
        while (keep < n && p[keep - 1] == seg[i][static_cast<size_t>(keep)]) ++keep;
        rejected += n - keep;
        if (cut && !cuts && keep > 1) {
          keep = 1;
          ++cuts;
        }
        for (int j = 0; j < keep; ++j) {
          ref[i] = WindowMock::mix(ref[i], anchor[i]);
          if (p[j] != WindowMock::pick(ref[i])) throw std::runtime_error("P19-B16: a stream left the target sequence");
          anchor[i] = p[j];
        }
        acc.push_back({keep, p, idle && (i + step) % 3 == 0 ? 0 : want < 0 ? 2 + i % 2 : want});
      }
      drafts = s.accept(acc);
      for (int i = 0; i < B; ++i)
        if (m.hist[i].back() != ref[i])
          throw std::runtime_error("P19-B16: a rejected row stayed in the context");
    }
    const int misses = static_cast<int>(s.async_draft_misses()), hits = static_cast<int>(s.async_draft_hits());
    if (!rejected) throw std::runtime_error("P19-B16: the run had no wrong draft");
    if (m.max_draft_rows > d::spark::dspark_draft_rows || (want > 0 && !idle && m.max_verify_rows != B * (want + 1)))
      throw std::runtime_error("P19-B16: wrong draft or verify row count");
    // The 16 first drafts are sync. After them, only a miss or a sampled batch drafts in sync.
    if (sampled ? (m.async_submits != 0 || m.sync_drafts != B + steps)
                : (cuts != int(cut) || misses != cuts || hits != steps - cuts || m.sync_drafts != B + cuts))
      throw std::runtime_error("P19-B16: wrong pre-draft hit count");
  };
  for (int want : {1, 2, 3, -1})
    for (bool idle : {false, true}) {
      run(want, idle, false, false);
      run(want, idle, false, true);
    }
  run(3, false, true, false);

  // 3. U(R) follows a measured expert count, and keeps the uniform model without one.
  d::DraftCostNNLS cost;
  auto uniform = [&] {
    for (int r : {1, 16, 32, 48, 64})
      if (cost.unique_experts(r) != d::DraftCostNNLS::moe_unique_experts(r)) return false;
    return true;
  };
  cost.observe_unique(1, 6.0);
  cost.observe_unique(48, 0.0);
  cost.observe_unique(48, -3.0);
  cost.observe_unique(48, std::nan(""));
  if (!uniform()) throw std::runtime_error("P19-B16: an invalid expert count changed U(R)");
  cost.observe_unique(48, 120.0);
  if (std::abs(cost.unique_experts(48) - 120.0) > 1e-6 || !(cost.unique_experts(32) < 120.0) ||
      !(cost.unique_experts(64) > 120.0))
    throw std::runtime_error("P19-B16: U(R) does not follow the measured expert count");

  // 4. P20: a restored prefix gives the first draft its prompt match, without a draft launch.
  for (bool restored : {false, true}) {
    WindowMock m;
    auto lk = opt;
    lk.lookup = 3;
    Sched s(m, B, lk);
    const std::vector<int32_t> prefix{7, 11, 12, 13, 14, 15, 16, 8}, rest{9, 11, 12};
    s.begin(0);
    if (restored) s.prompt(0, prefix.data(), static_cast<int>(prefix.size()));
    s.prompt(0, rest.data(), static_cast<int>(rest.size()));
    const auto got = s.first(0, 13, 3, B);
    // first() can return fewer than 3 drafts at 16 streams.
    const std::vector<int32_t> want{14, 15, 16};
    if (got.empty() || got.size() > want.size() || m.sync_drafts != int(!restored) ||
        (restored && !std::equal(got.begin(), got.end(), want.begin())))
      throw std::runtime_error("P20-B16: wrong first draft after a restored prefix");
  }
  // P20: a deep lookup row is worth less than a neural row at depth 3, and the first lookup row more.
  using xenithium::core::lookup_row_gain;
  if (!(lookup_row_gain(0.88f, 15) < 0.6 * 0.6 * 0.6) || !(lookup_row_gain(0.88f, 1) > 0.6))
    throw std::runtime_error("P20-B16: wrong lookup row gain");

  std::cout << "DSpark P19-B16: 48-row drafts, 32/48/64/mixed verify rows, pre-draft reuse, measured U(R)\n";
}

int main(int argc, char **argv) try {
  check_attention();
  check_markov_key();
  check_markov_batch();
  check_markov_i8_parity();
  check_linear();
  check_mxfp4_dpas_grouped();
  check_tree8();
  check_argmax_expected_gain();
  check_markov_beam_tree16_native_mask();
  check_stochastic_leviathan_chen();
  check_unpadded_dice_and_nnls();
  check_markov_prefilter_floor();
  check_p7b_ecospec_async_early_exit();
  check_p12a_beam16_turbo();
  check_p14a_dynaspec_calibrated();
  check_p15a_dspark_screen_and_prewarm();
  check_p18b_twopass_sam32_dynaspec();
  check_p19_b16_draft_sched();
  check_features<4>();
  check_features<8>();
  const std::string header = argc > 1 ? argv[1] : "tests/data/deepseek41/dspark-1017.header";
  std::ifstream input(header, std::ios::binary);
  std::unique_ptr<FILE, decltype(&std::fclose)> tmp(std::tmpfile(), std::fclose);
  if (!input || !tmp) throw std::runtime_error("cannot open DSpark fixture");
  std::vector<char> data((std::istreambuf_iterator<char>(input)), {});
  const int fd = fileno(tmp.get());
  const std::string path = "/proc/self/fd/" + std::to_string(fd);
  auto put = [&](off_t offset, const auto &v) {
    if (pwrite(fd, &v, sizeof v, data.size() + offset) != sizeof v) throw std::runtime_error("short write");
  };
  if (pwrite(fd, data.data(), data.size(), 0) != ssize_t(data.size())) throw std::runtime_error("short header");
  bool rejected = false;
  try {
    DSpark truncated(path);
  } catch (const std::runtime_error &) {
    rejected = true;
  }
  if (!rejected) throw std::runtime_error("accepted missing tensor data");
  if (ftruncate(fd, data.size() + 7971648512LL)) throw std::runtime_error("cannot size sparse fixture");

  // A signal in column 16 goes through expert 0's high nibbles and down
  // projection to column 0. Its only way to the normalized head is this path.
  put(7394225920LL + 16 * 4, 1.f);  // layer 0 ffn_norm
  put(7971628032LL, 1.f);           // output_norm
  for (off_t off : {0LL, 1604321280LL}) put(off, uint16_t{0x207f});
  put(802160640, uint16_t{0x027f});
  // Layer 39's first channel -> fc -> injected KV -> group 0 -> output 1.
  // All queries, mask keys and sinks are zero. A nonzero second output thus
  // requires both the Q8_0 target feature projection and the attention path.
  auto q8_one = [&](off_t off) {
    put(off, uint16_t{0x3c00});
    put(off + 2, int8_t{1});
  };
  q8_one(7398199296LL + 2 * DSpark::width / 32 * 34);
  put(7398178816LL, 1.f);
  q8_one(7219453184LL);
  put(7219446016LL, 1.f);
  q8_one(7222238464LL);
  q8_one(7257890048LL + 8192 / 32 * 34);
  put(7971628032LL + 4, 1.f);
  // The first two proposals keep the original 7 -> 11 -> 13 fixture.
  // Then the winning latent crosses all three hops and a shard boundary.
  constexpr int V = DSpark::vocab / 8;
  const std::vector<int32_t> expected{11, 13, 8 * V - 1, 4 * V, V};
  int prev = 7;
  for (int r = 0; r < DSpark::max_depth; ++r) {
    put(7839245312LL + prev * 512 + 2 * r, uint16_t{0x3f80});
    put(7905436672LL + expected[r] * 512 + 2 * r, uint16_t{0x3f80});
    prev = expected[r];
  }
  put(7795047680LL + DSpark::width * 4, 1.f);  // confidence uses W1[prev][0]
  DSpark ds(path);
  DSpark::Row features(DSpark::feature_rows * DSpark::taps * DSpark::width);
  features[2 * DSpark::width] = 1.f;
  ds.commit(2, features.data());
  DSpark::Row emb(DSpark::width);
  emb[16] = 1;
  const auto result = ds.draft(7, DSpark::max_depth, emb, emb, [](const DSpark::Block &h) {
    if (h.size() != DSpark::max_depth || !(h[0][0] > 0 && h[1][0] > 0)) throw std::runtime_error("MXFP4 expert contribution missing");
    if (!(h[0][1] > 0 && h[1][1] > 0)) throw std::runtime_error("Q8_0 target feature contribution missing");
    return DSpark::Row(h.size() * DSpark::vocab);
  });
  if (result.ids != expected || std::abs(result.confidence.at(0) - 0.7310586f) > 1e-6f ||
      result.confidence.at(1) != 0.5f) throw std::runtime_error("Markov chain or confidence mismatch");
  if (sharded_chain<4>(path, 7, DSpark::max_depth) != result.ids) throw std::runtime_error("TP4 vs host Markov mismatch");
  if (sharded_chain<8>(path, 7, DSpark::max_depth) != result.ids) throw std::runtime_error("TP8 vs host Markov mismatch");
  std::cout << "DSpark TP4 and TP8 match host on all five Markov picks\n";
  std::cout << "DSpark 1017: 78 tensors, Q8_0 injection, MXFP4 expert, anchor 7 -> 11 -> 13, confidence and truncation passed\n";
  return 0;
} catch (const std::exception &e) {
  std::cerr << e.what() << '\n';
  return 1;
}
