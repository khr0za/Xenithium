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
        row.confidence.push_back(j == fail_a ? 0.15f : j == fail_b ? 0.25f : 0.90f);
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

int main(int argc, char **argv) try {
  check_attention();
  check_markov_key();
  check_markov_batch();
  check_markov_i8_parity();
  check_linear();
  check_mxfp4_dpas_grouped();
  check_tree8();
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
