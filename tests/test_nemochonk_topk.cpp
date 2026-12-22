#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <sycl/sycl.hpp>
#include <vector>

#include "xenithium/arch/nemochonk/kernels.hpp"

template <int kRows = 4>
int check_length(int kLen) {
  namespace nk = xenithium::arch::nemochonk;
  sycl::queue q(sycl::gpu_selector_v, sycl::property::queue::in_order{});
  std::printf("Device: %s\n", q.get_device().get_info<sycl::info::device::name>().c_str());

  static_assert(kRows >= 4);
  constexpr int kIdxHeads = 4;
  constexpr int kIdxDim = 128;
  constexpr int kTopk = 2048;
  std::printf("Context: %d\n", kLen);
  constexpr int kWStride = 16;

  // Prepare deterministic inputs including:
  // row 0: continuous varied scores
  // row 1: many exact ties (quantized small ints)
  // row 2: all-zero scores (extreme tie band)
  // row 3: sparse high scores + large tie band
  std::mt19937 rng(42);
  std::uniform_int_distribution<int> idist(-120, 120);
  std::uniform_real_distribution<float> fdist(-1.0f, 1.0f);

  std::vector<int8_t> h_k(static_cast<size_t>(kLen) * kIdxDim);
  std::vector<float> h_ks(kLen);
  for (int j = 0; j < kLen; ++j) {
    h_ks[j] = 0.01f * (1.0f + (j % 7));
    for (int d = 0; d < kIdxDim; ++d) {
      h_k[static_cast<size_t>(j) * kIdxDim + d] = static_cast<int8_t>(idist(rng));
    }
  }
  std::vector<float> h_q(static_cast<size_t>(kRows) * kIdxHeads * kIdxDim, 0.0f);
  std::vector<float> h_w(static_cast<size_t>(kRows) * kWStride, 0.0f);
  for (int r = 0; r < kRows; ++r) {
    if (r == 2) {
      // all zero -> all scores 0.0f!
      continue;
    }
    for (int h = 0; h < kIdxHeads; ++h) {
      h_w[r * kWStride + h] = (r == 1) ? 1.0f : (0.5f + 0.25f * h);
      for (int d = 0; d < kIdxDim; ++d) {
        if (r == 1) h_q[(r * kIdxHeads + h) * kIdxDim + d] = (d < 4) ? 1.0f : 0.0f;
        else if (r == 3) h_q[(r * kIdxHeads + h) * kIdxDim + d] = (d == 0) ? 1.0f : 0.0f;
        else h_q[(r * kIdxHeads + h) * kIdxDim + d] = fdist(rng);
      }
    }
  }

  auto *work = sycl::malloc_device<nk::SelectionRow>(kRows, q);
  auto *d_k = sycl::malloc_device<int8_t>(h_k.size(), q);
  auto *d_ks = sycl::malloc_device<float>(h_ks.size(), q);
  auto *d_q = sycl::malloc_device<float>(h_q.size(), q);
  auto *d_w = sycl::malloc_device<float>(h_w.size(), q);
  auto *d_scores = sycl::malloc_device<float>(static_cast<size_t>(kRows) * kLen, q);
  auto *d_topk = sycl::malloc_device<int32_t>(static_cast<size_t>(kRows) * kTopk, q);
  auto *d_slots = sycl::malloc_device<int32_t>(kRows, q);
  auto *d_pos = sycl::malloc_device<int64_t>(kRows, q);

  q.memcpy(d_k, h_k.data(), h_k.size()).wait();
  q.memcpy(d_ks, h_ks.data(), h_ks.size() * sizeof(float)).wait();
  q.memcpy(d_q, h_q.data(), h_q.size() * sizeof(float)).wait();
  q.memcpy(d_w, h_w.data(), h_w.size() * sizeof(float)).wait();

  int32_t h_slots[kRows] = {0, 0, 0, 0};
  int64_t h_pos[kRows];
  for (int r = 0; r < kRows; ++r) h_pos[r] = kLen - kRows + r;
  q.memcpy(d_slots, h_slots, sizeof(h_slots)).wait();
  q.memcpy(d_pos, h_pos, sizeof(h_pos)).wait();

  std::vector<float> paired_scores;
  // 1. Prefill dsa_indexer_topk_i8 determinism over 16 runs
  std::vector<int32_t> ref_pf(static_cast<size_t>(kRows) * kTopk);
  std::vector<int32_t> got(static_cast<size_t>(kRows) * kTopk);
  for (int run = 0; run < 16; ++run) {
    q.memset(d_topk, 0xCC, got.size() * sizeof(int32_t));
    nk::dsa_indexer_topk_i8(q, kRows, kIdxHeads, kIdxDim, kTopk, kLen - kRows, d_q, d_w, kWStride,
                            d_k, d_ks, d_scores, d_topk, work).wait();
    q.memcpy(got.data(), d_topk, got.size() * sizeof(int32_t)).wait();
    if (run == 0) {
      ref_pf = got;
      if constexpr (kRows == 17) {
        paired_scores.resize(static_cast<size_t>(kRows) * kLen);
        q.memcpy(paired_scores.data(), d_scores, paired_scores.size() * sizeof(float)).wait();
      }
      for (int r = 0; r < kRows; ++r) {
        const int len = kLen - kRows + r + 1;
        for (int i = 0; i < kTopk; ++i) {
          const int32_t idx = ref_pf[static_cast<size_t>(r) * kTopk + i];
          if (idx < 0 || idx >= len) {
            std::fprintf(stderr, "FAIL prefill range row=%d i=%d idx=%d\n", r, i, idx);
            return 1;
          }
          if (i > 0 && idx <= ref_pf[static_cast<size_t>(r) * kTopk + i - 1]) {
            std::fprintf(stderr, "FAIL prefill not strictly ascending row=%d i=%d\n", r, i);
            return 1;
          }
        }
      }
      // Row 2 is all-zero -> must be exact [0, 1, ..., 2047]
      for (int i = 0; i < kTopk; ++i) {
        if (ref_pf[2 * kTopk + i] != i) {
          std::fprintf(stderr, "FAIL prefill all-tie row2 i=%d got=%d\n", i, ref_pf[2 * kTopk + i]);
          return 1;
        }
      }
    } else if (got != ref_pf) {
      std::fprintf(stderr, "FAIL prefill nondeterministic on run %d!\n", run);
      return 1;
    }
  }
  std::printf("PASS prefill dsa_indexer_topk_i8: 16/16 bitwise identical, strictly ascending, lowest-index ties\n");

  // Compare the tiled path against the original per-row threshold search.
  nk::dsa_indexer_topk_i8(q, kRows, kIdxHeads, kIdxDim, kTopk, kLen - kRows, d_q, d_w, kWStride,
                          d_k, d_ks, d_scores, d_topk).wait();
  q.memcpy(got.data(), d_topk, got.size() * sizeof(int32_t)).wait();
  if (got != ref_pf) {
    std::fprintf(stderr, "FAIL tiled vs single-group selection\n");
    return 1;
  }

  // 2. Decode dsa_indexer_topk_i8_decode determinism + exact match with prefill!
  std::vector<int32_t> ref_dec(static_cast<size_t>(kRows) * kTopk);
  for (int run = 0; run < 16; ++run) {
    q.memset(d_topk, 0xCC, got.size() * sizeof(int32_t));
    nk::dsa_indexer_topk_i8_decode(q, kRows, kIdxHeads, kIdxDim, kTopk, kLen, kLen,
                                   d_slots, d_pos, d_q, d_w, kWStride, d_k, d_ks, d_scores, d_topk, work).wait();
    q.memcpy(got.data(), d_topk, got.size() * sizeof(int32_t)).wait();
    if (run == 0) {
      ref_dec = got;
      if (ref_dec != ref_pf) {
        std::fprintf(stderr, "FAIL decode != prefill!\n");
        return 1;
      }
    } else if (got != ref_dec) {
      std::fprintf(stderr, "FAIL decode nondeterministic on run %d!\n", run);
      return 1;
    }
  }
  std::printf("PASS decode dsa_indexer_topk_i8_decode: 16/16 bitwise identical and matches prefill\n");

  // Check that no omitted score exceeds the lowest selected score outside tolerance.
  std::vector<float> h_scores(static_cast<size_t>(kRows) * kLen);
  q.memcpy(h_scores.data(), d_scores, h_scores.size() * sizeof(float)).wait();
  for (int r = 0; r < kRows; ++r) {
    const int len = kLen - kRows + r + 1;
    if (!paired_scores.empty() &&
        std::memcmp(&paired_scores[r * kLen], &h_scores[r * kLen], len * sizeof(float))) {
      std::fprintf(stderr, "FAIL paired scores differ from decode at row %d\n", r);
      return 1;
    }
    std::vector<uint8_t> sel(len, 0);
    float min_sel = 1e30f, max_unsel = -1e30f;
    for (int i = 0; i < kTopk; ++i) {
      int idx = ref_pf[r * kTopk + i];
      sel[idx] = 1;
      min_sel = std::min(min_sel, h_scores[r * kLen + idx]);
    }
    for (int j = 0; j < len; ++j) {
      if (!sel[j]) max_unsel = std::max(max_unsel, h_scores[r * kLen + j]);
    }
    if (min_sel + 1e-4f < max_unsel) {
      std::fprintf(stderr, "FAIL row %d min_sel=%.6f < max_unsel=%.6f\n", r, min_sel, max_unsel);
      return 1;
    }
    std::printf("  row %d: min_sel=%.6f >= max_unsel=%.6f (PASS)\n", r, min_sel, max_unsel);
  }

  // Replaying a long graph can include a dense row and much shorter sparse
  // rows. Reuse dirty scratch and compare with single-group selection.
  if (kLen > 32768) {
    const int64_t mixed[kRows] = {511, kTopk, kLen / 2, kLen - 1};
    q.memcpy(d_pos, mixed, sizeof(mixed)).wait();
    auto run_mixed = [&](nk::SelectionRow *scratch) {
      q.memset(d_topk, 0xCC, got.size() * sizeof(int32_t));
      nk::dsa_indexer_topk_i8_decode(q, kRows, kIdxHeads, kIdxDim, kTopk, kLen, kLen,
                                     d_slots, d_pos, d_q, d_w, kWStride, d_k, d_ks, d_scores, d_topk, scratch);
      q.memcpy(got.data(), d_topk, got.size() * sizeof(int32_t)).wait();
    };
    run_mixed(nullptr);
    const auto reference = got;
    run_mixed(work);
    if (got != reference) {
      std::fprintf(stderr, "FAIL mixed lengths on long decode grid\n");
      return 1;
    }
  }
  sycl::free(work, q);
  sycl::free(d_k, q);
  sycl::free(d_ks, q);
  sycl::free(d_q, q);
  sycl::free(d_w, q);
  sycl::free(d_scores, q);
  sycl::free(d_topk, q);
  sycl::free(d_slots, q);
  sycl::free(d_pos, q);
  return 0;
}

// Check every output bit against direct K/V reads. Short streams ignore
// top-k IDs even if another stream in the same graph uses sparse attention.
int check_mqa() {
  namespace nk = xenithium::arch::nemochonk;
  using bf16 = sycl::ext::oneapi::bfloat16;
  sycl::queue q(sycl::gpu_selector_v, sycl::property::queue::in_order{});
  constexpr int rows = 4, cap = 8192, topk = 2048, heads = 8, dim = 256, stride = 2688;
  std::mt19937 rng(29);
  std::vector<int8_t> keys(rows * cap * dim), values(keys.size());
  std::vector<float> ks(rows * cap), vs(ks.size()), query(rows * stride);
  std::vector<int32_t> slots{2, 0, 3, 1}, ids(rows * topk);
  std::vector<int64_t> positions{cap - 1, 0, 2047, 2048};
  for (auto &x : keys) x = static_cast<int>(rng() % 255) - 127;
  for (auto &x : values) x = static_cast<int>(rng() % 255) - 127;
  for (auto &x : ks) x = std::uniform_real_distribution<float>(0.001f, 0.04f)(rng);
  for (auto &x : vs) x = std::uniform_real_distribution<float>(0.001f, 0.04f)(rng);
  for (auto &x : query) x = std::uniform_real_distribution<float>(-2, 2)(rng);
  for (int i = 0; i < rows * topk; ++i) ids[i] = rng() % (positions[i / topk] + 1);
  ids[7] = -1;
  ids[15] = cap;
  auto upload = [&]<typename T>(const std::vector<T> &v) {
    auto p = sycl::malloc_device<T>(v.size(), q);
    q.memcpy(p, v.data(), v.size() * sizeof(T));
    return p;
  };
  auto k = upload(keys), v = upload(values);
  auto sk = upload(ks), sv = upload(vs), x = upload(query);
  auto sl = upload(slots), ind = upload(ids);
  auto pos = upload(positions);
  auto work = sycl::malloc_device<nk::MqaRow>(rows * topk, q);
  auto out = sycl::malloc_device<bf16>(rows * heads * dim, q);
  bool ok = true;
  for (int n = 1; n <= rows; ++n) {
    auto run = [&](nk::MqaRow *scratch) {
      std::vector<bf16> result(n * heads * dim);
      q.memset(out, scratch ? 0xCC : 0, result.size() * sizeof(bf16));
      nk::dsa_mqa_i8_decode(q, n, heads, dim, cap, sl, pos, x, stride, k, sk, v, sv, ind, topk, out, scratch);
      q.memcpy(result.data(), out, result.size() * sizeof(bf16)).wait_and_throw();
      return result;
    };
    auto direct = run(nullptr);
    auto staged = run(work);
    if (std::memcmp(direct.data(), staged.data(), direct.size() * sizeof(bf16))) {
      std::fprintf(stderr, "FAIL staged INT8 MQA, batch %d\n", n);
      ok = false;
    }
  }
  for (void *p : std::vector<void *>{k, v, sk, sv, x, sl, ind, pos, work, out}) sycl::free(p, q);
  return ok ? 0 : 1;
}

int main() {
  if (check_mqa()) return 1;
  // Paired prompt scoring, including an unpaired final row, vs direct decode.
  if (check_length<17>(65539)) return 1;
  for (int length : {2052, 8192, 32769, 65536, 131072, 262145, 524289, 1048576}) {
    if (check_length(length)) return 1;
  }
  return 0;
}
