// Changed by khr0za.
// Gate for the vision tower on the cards: the encoder's own kernels bit-exact against their host
// references (kernels/encoder/vit.hpp: position-grid sampling, 2-D rope), the attention kernels (bounded against a
// double attention; the matrix-unit one exact on one-hot and uniform p, its query-row ranges, its refusals), then the
// whole tower on a checkpoint's real
// weights against the reference's output (HF Qwen3VLVisionModel in bf16 on the CPU: per
// image the cosine of every token's row and the relative rms error, the tower split by rows over two and four cards
// within bf16 rounding of the one-card rows, and the encode time; then the image store on every card of a fabric of up to
// four cards (each card's embedding gather reads the same image rows).
#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <numeric>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

#include <sycl/sycl.hpp>

#include "xenithium/arch/common/vision.hpp"
#include "xenithium/kernels/encoder/vit.hpp"
#include "xenithium/kernels/head/head.hpp"
#include "xenithium/kernels/pack.hpp"
#include "xenithium/model/checkpoint.hpp"
#include "xenithium/model/config.hpp"
#include "xenithium/model/vision.hpp"
#include "xenithium/rt/fabric.hpp"
#include "xenithium/rt/l0.hpp"
#include "xenithium/util/json.hpp"

namespace {
namespace k = xenithium::kernels;
namespace m = xenithium::model;
namespace json = xenithium::json;
using bf16 = k::vit_bf16;

int g_checks = 0, g_failures = 0;
#define CHECK(cond, ...)                                  \
  do {                                                    \
    ++g_checks;                                           \
    if (!(cond)) {                                        \
      ++g_failures;                                       \
      std::printf("[FAIL] %s:%d ", __FILE__, __LINE__);   \
      std::printf(__VA_ARGS__);                           \
      std::printf("\n");                                  \
    }                                                     \
  } while (0)

std::string read_all(const std::string &p) {
  std::ifstream f(p, std::ios::binary);
  std::ostringstream ss;
  ss << f.rdbuf();
  return ss.str();
}

void kernel_cases(sycl::queue &q) {
  std::mt19937 rng(167);
  std::normal_distribution<float> nd(0.f, 1.f);
  const int n = 300, H = 1152, side = 48, heads = 16, hd = 72;
  // vit_pos_add
  std::vector<uint16_t> table(static_cast<size_t>(side) * side * H), x(static_cast<size_t>(n) * H), w(static_cast<size_t>(n) * 4);
  std::vector<int32_t> idx(static_cast<size_t>(n) * 4);
  for (auto &v : table) v = k::bf16_bits(nd(rng) * 0.05f);
  for (auto &v : x) v = k::bf16_bits(nd(rng));
  for (int p = 0; p < n; ++p)
    for (int j = 0; j < 4; ++j) {
      idx[static_cast<size_t>(p) * 4 + j] = static_cast<int32_t>(rng() % (side * side));
      w[static_cast<size_t>(p) * 4 + j] = k::bf16_bits(std::fabs(nd(rng)) * 0.3f);
    }
  auto *dt = sycl::malloc_device<uint16_t>(table.size(), q);
  auto *dx = sycl::malloc_device<uint16_t>(x.size(), q);
  auto *dw = sycl::malloc_device<uint16_t>(w.size(), q);
  auto *di = sycl::malloc_device<int32_t>(idx.size(), q);
  q.memcpy(dt, table.data(), table.size() * 2);
  q.memcpy(dx, x.data(), x.size() * 2);
  q.memcpy(dw, w.data(), w.size() * 2);
  q.memcpy(di, idx.data(), idx.size() * 4).wait();
  k::vit_pos_add(q, n, H, reinterpret_cast<bf16 *>(dt), di, reinterpret_cast<bf16 *>(dw), reinterpret_cast<bf16 *>(dx)).wait();
  std::vector<uint16_t> got(x.size());
  q.memcpy(got.data(), dx, got.size() * 2).wait();
  k::vit_pos_add_ref(n, H, table.data(), idx.data(), w.data(), x.data());
  size_t bad = 0;
  for (size_t i = 0; i < x.size(); ++i) bad += got[i] != x[i];
  CHECK(bad == 0, "vit_pos_add: %zu of %zu words differ from the host reference", bad, x.size());
  // vit_rope, into the tower's layout: q to its own rows [n][heads][hd], k and v to kv rows [n][2][heads][hd]
  const size_t qw = static_cast<size_t>(heads) * hd;
  std::vector<uint16_t> qkv(static_cast<size_t>(n) * 3 * qw);
  std::vector<float> cs(static_cast<size_t>(n) * hd / 2), sn(cs.size());
  for (auto &v : qkv) v = k::bf16_bits(nd(rng) * 2.f);
  for (size_t i = 0; i < cs.size(); ++i) {
    const float a = nd(rng) * 10.f;
    cs[i] = std::cos(a), sn[i] = std::sin(a);
  }
  std::vector<uint16_t> qh(static_cast<size_t>(n) * qw), kvh(static_cast<size_t>(n) * 2 * qw);
  auto *dqkv = sycl::malloc_device<uint16_t>(qkv.size(), q);
  auto *dq = sycl::malloc_device<uint16_t>(qh.size(), q);
  auto *dkv = sycl::malloc_device<uint16_t>(kvh.size(), q);
  auto *dc = sycl::malloc_device<float>(cs.size(), q);
  auto *ds = sycl::malloc_device<float>(sn.size(), q);
  q.memcpy(dqkv, qkv.data(), qkv.size() * 2);
  q.memcpy(dc, cs.data(), cs.size() * 4);
  q.memcpy(ds, sn.data(), sn.size() * 4).wait();
  k::vit_rope(q, n, heads, hd, dc, ds, {.data = reinterpret_cast<const bf16 *>(dqkv), .row_words = static_cast<int>(3 * qw)},
              {.data = reinterpret_cast<bf16 *>(dq), .row_words = static_cast<int>(qw)}, {.data = reinterpret_cast<bf16 *>(dkv), .row_words = static_cast<int>(2 * qw)})
      .wait();
  q.memcpy(qh.data(), dq, qh.size() * 2);
  q.memcpy(kvh.data(), dkv, kvh.size() * 2).wait();
  const std::vector<uint16_t> unrotated = qkv;
  k::vit_rope_ref(n, heads, hd, cs.data(), sn.data(), qkv.data());
  bad = 0;
  for (size_t p = 0; p < static_cast<size_t>(n); ++p)
    for (size_t j = 0; j < 3 * qw; ++j) bad += qkv[p * 3 * qw + j] != (j < qw ? qh[p * qw + j] : kvh[p * 2 * qw + j - qw]);
  CHECK(bad == 0, "vit_rope: %zu of %zu words differ from the host reference", bad, qkv.size());
  {  // from fp32 rows of the same values: the same words without a centre; with one, bf16(the rotated key - the centre)
    std::vector<float> wide(unrotated.size()), centre(qw);
    for (size_t i = 0; i < wide.size(); ++i) wide[i] = k::bf16_value(unrotated[i]);
    auto *df = sycl::malloc_device<float>(wide.size(), q), *dm = sycl::malloc_device<float>(qw, q);
    q.memcpy(df, wide.data(), wide.size() * 4).wait();
    k::vit_key_centre(q, n, heads, hd, dc, ds, df, static_cast<int>(3 * qw), dm).wait();
    q.memcpy(centre.data(), dm, qw * 4).wait();
    for (const float *use : {static_cast<const float *>(nullptr), static_cast<const float *>(dm)}) {
      k::vit_rope(q, n, heads, hd, dc, ds, df, static_cast<int>(3 * qw), use, {.data = reinterpret_cast<bf16 *>(dq), .row_words = static_cast<int>(qw)},
                  {.data = reinterpret_cast<bf16 *>(dkv), .row_words = static_cast<int>(2 * qw)})
          .wait();
      q.memcpy(qh.data(), dq, qh.size() * 2);
      q.memcpy(kvh.data(), dkv, kvh.size() * 2).wait();
      std::vector<uint16_t> want(wide.size());
      k::vit_rope_ref(n, heads, hd, cs.data(), sn.data(), wide.data(), use ? centre.data() : nullptr, want.data());
      size_t off = 0;
      double worst = 0;  // of the mean of all rotated keys, against the centre (n <= the rows it samples: the same rows)
      for (size_t j = 0; j < 3 * qw; ++j) {
        const size_t h = j / hd, i = j % hd, half = static_cast<size_t>(hd) / 2, at = i % half;
        double sum = 0;
        for (size_t t = 0; t < static_cast<size_t>(n); ++t) {
          const float *row = wide.data() + t * 3 * qw + h * hd, c = cs[t * half + at], sine = sn[t * half + at];
          sum += i < half ? row[i] * c - row[i + half] * sine : row[i] * c + row[i - half] * sine;
          off += want[t * 3 * qw + j] != (j < qw ? qh[t * qw + j] : kvh[t * 2 * qw + j - qw]);
        }
        if (use && j >= qw && j < 2 * qw) worst = std::max(worst, std::abs(sum / n - centre[j - qw]));
      }
      CHECK(off == 0, "vit_rope from fp32 rows, %s: %zu words differ", use ? "centred keys" : "no centre", off);
      CHECK(n > 128 || worst < 1e-4, "vit_key_centre is %.6f off the mean rotated key", worst);
    }
    std::vector<uint16_t> levels(256);
    for (int v = 0; v < 256; ++v) levels[static_cast<size_t>(v)] = k::bf16_bits((static_cast<float>(v) - 127.5f) / 127.5f);
    q.memcpy(dq, levels.data(), 512).wait();
    k::vit_pixels(q, 256, reinterpret_cast<bf16 *>(dq)).wait();
    q.memcpy(levels.data(), dq, 512).wait();
    int lost = 0;
    for (int v = 0; v < 256; ++v) lost += k::bf16_value(levels[static_cast<size_t>(v)]) != static_cast<float>(v);
    CHECK(lost == 0, "vit_pixels: %d of 256 pixel values do not come back", lost);
    sycl::free(df, q), sycl::free(dm, q);
  }
  {  // vit_rope in place on one qkv buffer, at a head_dim whose 35 angles take the one-word items (its own generator:
     // the cases below keep their inputs)
    std::mt19937 rng1(1670);
    std::normal_distribution<float> nd1(0.f, 1.f);
    const int heads1 = 3, hd1 = 70, qw1 = heads1 * hd1;
    std::vector<uint16_t> rows(static_cast<size_t>(n) * 3 * qw1), got1(rows.size());
    std::vector<float> c1(static_cast<size_t>(n) * hd1 / 2), s1(c1.size());
    for (auto &v : rows) v = k::bf16_bits(nd1(rng1) * 2.f);
    for (size_t i = 0; i < c1.size(); ++i) {
      const float a = nd1(rng1) * 10.f;
      c1[i] = std::cos(a), s1[i] = std::sin(a);
    }
    auto *dr = sycl::malloc_device<uint16_t>(rows.size(), q);
    auto *dc1 = sycl::malloc_device<float>(c1.size(), q);
    auto *ds1 = sycl::malloc_device<float>(s1.size(), q);
    q.memcpy(dr, rows.data(), rows.size() * 2);
    q.memcpy(dc1, c1.data(), c1.size() * 4);
    q.memcpy(ds1, s1.data(), s1.size() * 4).wait();
    auto *b1 = reinterpret_cast<bf16 *>(dr);
    k::vit_rope(q, n, heads1, hd1, dc1, ds1, {.data = b1, .row_words = 3 * qw1}, {.data = b1, .row_words = 3 * qw1}, {.data = b1 + qw1, .row_words = 3 * qw1}).wait();
    q.memcpy(got1.data(), dr, got1.size() * 2).wait();
    k::vit_rope_ref(n, heads1, hd1, c1.data(), s1.data(), rows.data());
    size_t bad1 = 0;
    for (size_t i = 0; i < rows.size(); ++i) bad1 += got1[i] != rows[i];
    CHECK(bad1 == 0, "vit_rope in place, %d heads of %d: %zu of %zu words differ from the host reference", heads1, hd1, bad1, rows.size());
    for (void *p : {static_cast<void *>(dr), static_cast<void *>(dc1), static_cast<void *>(ds1)}) sycl::free(p, q);
  }
  for (void *p : {static_cast<void *>(dt), static_cast<void *>(dx), static_cast<void *>(dw), static_cast<void *>(di), static_cast<void *>(dq), static_cast<void *>(dkv),
                  static_cast<void *>(dqkv), static_cast<void *>(dc), static_cast<void *>(ds)})
    sycl::free(p, q);
  std::printf("  kernels: vit_pos_add %d x %d, vit_rope %d x %d heads x %d: bit-exact\n", n, H, n, heads, hd);
}

// ---- vit_layer_norm: both forms against the host reference ---------------------------------------------------------

constexpr uint16_t kPoison = 0xA5A5;  // an output word no case produces: a row the kernel did not write shows

struct LayerNormCase {
  int rows = 0, width = 0;
  int offset_words = 0;  // x and y start this many words into their buffers: 1 = not 16-byte aligned
  const char *form = "";
};
constexpr LayerNormCase kLayerNormCases[] = {
    {.rows = 257, .width = 1152, .offset_words = 0, .form = "block messages"},
    {.rows = 2, .width = 1152, .offset_words = 0, .form = "block messages"},
    {.rows = 65, .width = 1152, .offset_words = 1, .form = "per-lane loads (unaligned rows)"},
    {.rows = 33, .width = 1024, .offset_words = 0, .form = "per-lane loads (no block instance)"},
    {.rows = 17, .width = 1000, .offset_words = 0, .form = "per-lane loads (no block instance)"},
};

// Rows with a large offset and an outlier column (the two-pass statistics), outputs poisoned first.
void layer_norm_cases(sycl::queue &q) {
  std::mt19937 rng(171);
  std::normal_distribution<float> nd(0.f, 1.f);
  for (const LayerNormCase &lc : kLayerNormCases) {
    const int H = lc.width;
    const size_t words = static_cast<size_t>(lc.rows) * H, off = static_cast<size_t>(lc.offset_words);
    std::vector<uint16_t> x(words), want(words), got(words);
    std::vector<float> g(static_cast<size_t>(H)), b(g.size());
    for (int r = 0; r < lc.rows; ++r)
      for (int c = 0; c < H; ++c) x[static_cast<size_t>(r) * H + c] = k::bf16_bits(nd(rng) + (r % 3 == 0 ? 300.f : 0.f) + (c == 5 && r % 2 ? 4000.f : 0.f));
    for (size_t c = 0; c < g.size(); ++c) g[c] = nd(rng), b[c] = nd(rng) * 0.1f;
    auto *dx = sycl::malloc_device<uint16_t>(words + off, q);
    auto *dy = sycl::malloc_device<uint16_t>(words + off, q);
    auto *dg = sycl::malloc_device<float>(g.size(), q);
    auto *db = sycl::malloc_device<float>(b.size(), q);
    q.memcpy(dx + off, x.data(), words * 2);
    q.fill(dy, kPoison, words + off);
    q.memcpy(dg, g.data(), g.size() * 4);
    q.memcpy(db, b.data(), b.size() * 4);
    q.wait();  // the queue is out of order: every copy and the poison before the kernel
    k::vit_layer_norm(q, lc.rows, H, reinterpret_cast<bf16 *>(dx + off), dg, db, 1e-6f, reinterpret_cast<bf16 *>(dy + off)).wait();
    q.memcpy(got.data(), dy + off, words * 2).wait();
    k::vit_layer_norm_ref(lc.rows, H, x.data(), g.data(), b.data(), 1e-6f, want.data());
    size_t bad = 0;
    for (size_t i = 0; i < words; ++i) bad += want[i] != got[i];
    CHECK(bad == 0, "vit_layer_norm %d x %d, %s: %zu of %zu words differ from the host reference", lc.rows, H, lc.form, bad, words);
    std::printf("  kernels: vit_layer_norm %d x %d, %s: %s\n", lc.rows, H, lc.form, bad ? "DIFFERS" : "bit-exact");
    std::vector<float> wide(words);  // the same values as fp32 x: the same words
    for (size_t i = 0; i < words; ++i) wide[i] = k::bf16_value(x[i]);
    auto *df = sycl::malloc_device<float>(words + off, q);
    q.memcpy(df + off, wide.data(), words * 4).wait();
    k::vit_layer_norm(q, lc.rows, H, df + off, dg, db, 1e-6f, reinterpret_cast<bf16 *>(dy + off)).wait();
    q.memcpy(got.data(), dy + off, words * 2).wait();
    CHECK(got == want, "vit_layer_norm %d x %d, %s: fp32 x gives other words than bf16 x of the same values", lc.rows, H, lc.form);
    k::vit_layer_norm(q, lc.rows, H, df + off, dg, db, 1e-6f, df + off).wait();
    q.memcpy(wide.data(), df + off, words * 4).wait();
    for (size_t i = 0; i < words; ++i) got[i] = k::bf16_bits(wide[i]);
    CHECK(got == want, "vit_layer_norm %d x %d, %s: the fp32 output rounds to other words", lc.rows, H, lc.form);
    sycl::free(df, q);
    for (void *p : {static_cast<void *>(dx), static_cast<void *>(dy), static_cast<void *>(dg), static_cast<void *>(db)}) sycl::free(p, q);
  }
}

// ---- the attention kernels: vit_attention (oneDNN's fused SDPA) and vit_attention_xmx (the matrix units) -------------

constexpr int kAttnHeads = 16, kAttnHd = 72;  // the tower's
constexpr size_t kQkvRowWords = static_cast<size_t>(3) * kAttnHeads * kAttnHd, kOutRowWords = static_cast<size_t>(kAttnHeads) * kAttnHd;
constexpr int kLargestImagePatches = 49152; // 4096 x 3072 px: the kernel's 2D loads at their farthest rows

enum class AttnKernel { sdpa, xmx };
const char *name_of(AttnKernel kernel) { return kernel == AttnKernel::sdpa ? "vit_attention" : "vit_attention_xmx"; }
// Where the kernel reads q / k / v: the tower's (q of the query rows in its own buffer, k / v of every token in
// another) or views of one qkv buffer [seq][3][heads][hd]
enum class AttnLayout { tower, one_buffer };

// Device memory of `words` bf16 for one case.
class DeviceWords {
 public:
  DeviceWords(sycl::queue &q, size_t words) : q_(q), p_(sycl::aligned_alloc_device<uint16_t>(4096, words, q)) {
    if (!p_) throw std::runtime_error("test-vision: out of device memory");
  }
  ~DeviceWords() { sycl::free(p_, q_); }
  DeviceWords(const DeviceWords &) = delete;
  DeviceWords &operator=(const DeviceWords &) = delete;
  [[nodiscard]] uint16_t *get() const { return p_; }

 private:
  sycl::queue &q_;
  uint16_t *p_;
};

// Runs an attention kernel on host q, k, v.
class AttnRunner {
 public:
  explicit AttnRunner(sycl::queue &q) : q_(q), scale_(sycl::aligned_alloc_device<float>(4096, 1, q)) {
    const float scale = 1.f / std::sqrt(static_cast<float>(kAttnHd));
    q_.memcpy(scale_, &scale, sizeof scale).wait();
  }
  ~AttnRunner() { sycl::free(scale_, q_); }
  AttnRunner(const AttnRunner &) = delete;
  AttnRunner &operator=(const AttnRunner &) = delete;

  // o [seq][heads][hd] after the kernel wrote query rows [row0, row0 + rows) over `before` (all poison when null), from
  // the output pointer at row row0; vit_attention always writes every row.
  std::vector<uint16_t> run(AttnKernel kernel, int seq, const std::vector<uint16_t> &qkv, int row0, int rows, const std::vector<uint16_t> *before = nullptr,
                            AttnLayout layout = AttnLayout::tower) {
    if (kernel == AttnKernel::sdpa) row0 = 0, rows = seq;
    std::vector<uint16_t> o = before ? *before : std::vector<uint16_t>(static_cast<size_t>(seq) * kOutRowWords, kPoison);
    const DeviceWords dout(q_, static_cast<size_t>(seq) * kOutRowWords);
    q_.memcpy(dout.get(), o.data(), o.size() * 2).wait();
    auto *out = reinterpret_cast<bf16 *>(dout.get());
    const auto attend = [&](k::VitRows<const bf16> qr, k::VitRows<const bf16> kvr) {
      if (kernel == AttnKernel::sdpa) k::vit_attention(q_, seq, seq, kAttnHeads, kAttnHd, qr, kvr, scale_, out).wait();
      else k::vit_attention_xmx(q_, seq, kAttnHeads, kAttnHd, qr, kvr, out + static_cast<size_t>(row0) * kOutRowWords, row0, rows).wait();
    };
    constexpr int kQkvRow = static_cast<int>(kQkvRowWords), kQRow = static_cast<int>(kOutRowWords), kKvRow = 2 * kQRow;
    if (layout == AttnLayout::one_buffer) {
      const DeviceWords dqkv(q_, qkv.size());
      q_.memcpy(dqkv.get(), qkv.data(), qkv.size() * 2).wait();
      const auto *in = reinterpret_cast<const bf16 *>(dqkv.get());
      attend({.data = in + static_cast<size_t>(row0) * kQkvRowWords, .row_words = kQkvRow}, {.data = in + kOutRowWords, .row_words = kQkvRow});
    } else {
      std::vector<uint16_t> qh(static_cast<size_t>(rows) * kOutRowWords), kvh(static_cast<size_t>(seq) * kKvRow);
      for (size_t t = 0; t < static_cast<size_t>(seq); ++t) {
        const auto row = qkv.begin() + static_cast<std::ptrdiff_t>(t * kQkvRowWords);
        std::copy(row + kQRow, row + kQkvRow, kvh.begin() + static_cast<std::ptrdiff_t>(t * kKvRow));
        if (t >= static_cast<size_t>(row0) && t < static_cast<size_t>(row0 + rows))
          std::copy(row, row + kQRow, qh.begin() + static_cast<std::ptrdiff_t>((t - static_cast<size_t>(row0)) * kOutRowWords));
      }
      const DeviceWords dq(q_, qh.size()), dkv(q_, kvh.size());
      q_.memcpy(dq.get(), qh.data(), qh.size() * 2);
      q_.memcpy(dkv.get(), kvh.data(), kvh.size() * 2).wait();
      attend({.data = reinterpret_cast<const bf16 *>(dq.get()), .row_words = kQRow}, {.data = reinterpret_cast<const bf16 *>(dkv.get()), .row_words = kKvRow});
    }
    q_.memcpy(o.data(), dout.get(), o.size() * 2).wait();
    return o;
  }
  std::vector<uint16_t> run(AttnKernel kernel, int seq, const std::vector<uint16_t> &qkv) { return run(kernel, seq, qkv, 0, seq); }

 private:
  sycl::queue &q_;
  float *scale_;  // hd^-0.5 on the device, vit_attention's
};

struct AttnError {
  double rel_rms = 0, worst = 0;  // over the sampled rows; the worst (row, head)
  int worst_row = -1;
};
// o against the double attention (vit_attention_ref) on a sample of ~97 query rows, every head
AttnError attention_error(int seq, const std::vector<uint16_t> &qkv, const std::vector<uint16_t> &o) {
  AttnError e;
  double num = 0, den = 0;
  std::vector<double> want(kOutRowWords);
  for (int r = 0; r < seq; r += std::max(1, seq / 97)) {
    k::vit_attention_ref(seq, kAttnHeads, kAttnHd, qkv.data(), r, want.data());
    for (int h = 0; h < kAttnHeads; ++h) {
      double rn = 0, rd = 0;
      for (int i = 0; i < kAttnHd; ++i) {
        const double a = want[static_cast<size_t>(h) * kAttnHd + i], g = k::bf16_value(o[static_cast<size_t>(r) * kOutRowWords + static_cast<size_t>(h) * kAttnHd + i]);
        rn += (g - a) * (g - a), rd += a * a;
      }
      num += rn, den += rd;
      if (std::sqrt(rn / rd) > e.worst) e.worst = std::sqrt(rn / rd), e.worst_row = r;
    }
  }
  e.rel_rms = std::sqrt(num / den);
  return e;
}

// Real-valued q, k, v (peaked at gain 1.5, flat at 0.5): each kernel within bf16's bound of the double attention (p and
// o rounded) and bit-identical run to run; the matrix-unit kernel no further from it than oneDNN's; its query-row
// range writes those rows only, and two launches that cut an image give the bits of one.
void attention_bound_cases(AttnRunner &runner) {
  std::mt19937 rng(7);
  std::normal_distribution<float> nd(0.f, 1.f);
  for (const int seq : {4, 20, 308, 936, 1012, 4048}) {
    for (const float gain : {1.5f, 0.5f}) {
      std::vector<uint16_t> qkv(static_cast<size_t>(seq) * kQkvRowWords);
      for (auto &v : qkv) v = k::bf16_bits(nd(rng) * gain);
      AttnError sdpa_error;
      for (const AttnKernel kernel : {AttnKernel::sdpa, AttnKernel::xmx}) {
        const auto o = runner.run(kernel, seq, qkv), again = runner.run(kernel, seq, qkv);
        const AttnError e = attention_error(seq, qkv, o);
        std::printf("  %-17s seq %4d gain %.1f: rel rms %.5f, worst (row, head) %.5f at row %d\n", name_of(kernel), seq, gain, e.rel_rms, e.worst, e.worst_row);
        CHECK(again == o, "%s seq %d: not deterministic run to run", name_of(kernel), seq);
        CHECK(e.rel_rms < 0.01 && e.worst < 0.03, "%s seq %d gain %.1f off a double attention (rel rms %.5f, worst %.5f)", name_of(kernel), seq, gain, e.rel_rms, e.worst);
        CHECK(runner.run(kernel, seq, qkv, 0, seq, nullptr, AttnLayout::one_buffer) == o, "%s seq %d: one qkv buffer != the tower's q and kv buffers", name_of(kernel), seq);
        if (kernel == AttnKernel::sdpa) {
          sdpa_error = e;
          continue;
        }
        CHECK(e.rel_rms <= 1.1 * sdpa_error.rel_rms + 1e-4, "vit_attention_xmx seq %d gain %.1f: rel rms %.5f vs the double attention, vit_attention %.5f", seq, gain, e.rel_rms,
              sdpa_error.rel_rms);
        const int cut = seq > 100 ? 100 : seq / 2;  // no multiple of the kernel's 16 rows per item
        auto parts = runner.run(kernel, seq, qkv, 0, cut);
        const bool rest_untouched = std::all_of(parts.begin() + static_cast<std::ptrdiff_t>(static_cast<size_t>(cut) * kOutRowWords), parts.end(), [](uint16_t w) { return w == kPoison; });
        CHECK(rest_untouched, "vit_attention_xmx seq %d: query rows [0, %d) wrote past row %d", seq, cut, cut);
        parts = runner.run(kernel, seq, qkv, cut, seq - cut, &parts);
        CHECK(parts == o, "vit_attention_xmx seq %d: query rows [0, %d) + [%d, %d) != one launch", seq, cut, cut, seq);
      }
    }
  }
}

// One-hot: q and k are +-A codes of hd bits, so a query row's target token scores hd A^2 and every other token
// 2 A^2 less per differing bit: the target's p is exactly 1, every other exactly 0 (exp2 underflows), and o must be the
// target's v bit for bit. The premise (the smallest gap) and the output are checked on every row_step-th query row.
void attention_one_hot_case(AttnRunner &runner, int seq, int row_step) {
  constexpr int kA = 16;
  constexpr double kUnderflowLog2 = 160.0;  // exp2 of less is 0 in fp32 on the device (no subnormals)
  constexpr uint64_t kHighBits = (1ull << (kAttnHd - 64)) - 1;
  std::mt19937_64 rng(static_cast<uint64_t>(seq) * 977 + 5);
  struct Code {
    uint64_t lo = 0, hi = 0;  // hd bits
    [[nodiscard]] bool bit(int i) const { return ((i < 64 ? lo : hi) >> (i % 64)) & 1u; }
    [[nodiscard]] int differing(const Code &o) const { return std::popcount(lo ^ o.lo) + std::popcount(hi ^ o.hi); }
  };
  std::vector<Code> code(static_cast<size_t>(seq) * kAttnHeads);  // [token][head]
  for (auto &c : code) c = {rng(), rng() & kHighBits};
  std::vector<int> target(static_cast<size_t>(seq) * kAttnHeads);  // [query row][head]
  for (auto &t : target) t = static_cast<int>(rng() % static_cast<uint64_t>(seq));
  std::vector<uint16_t> qkv(static_cast<size_t>(seq) * kQkvRowWords);
  for (int t = 0; t < seq; ++t)
    for (int h = 0; h < kAttnHeads; ++h) {
      const size_t at = static_cast<size_t>(t) * kAttnHeads + h;
      uint16_t *row = qkv.data() + static_cast<size_t>(t) * kQkvRowWords;
      const Code &q_code = code[static_cast<size_t>(target[at]) * kAttnHeads + h], &k_code = code[at];
      for (int i = 0; i < kAttnHd; ++i) {
        row[h * kAttnHd + i] = k::bf16_bits(q_code.bit(i) ? kA : -kA);
        row[(kAttnHeads + h) * kAttnHd + i] = k::bf16_bits(k_code.bit(i) ? kA : -kA);
        row[(2 * kAttnHeads + h) * kAttnHd + i] = k::bf16_bits(static_cast<float>(static_cast<int16_t>(rng())) / 64.f);
      }
    }
  const auto o = runner.run(AttnKernel::xmx, seq, qkv);
  int fewest_differing = kAttnHd;
  size_t bad = 0, words = 0;
  for (int r = 0; r < seq; r += row_step)
    for (int h = 0; h < kAttnHeads; ++h) {
      const int tg = target[static_cast<size_t>(r) * kAttnHeads + h];
      const Code &want_code = code[static_cast<size_t>(tg) * kAttnHeads + h];
      for (int t = 0; t < seq; ++t)
        if (t != tg) fewest_differing = std::min(fewest_differing, want_code.differing(code[static_cast<size_t>(t) * kAttnHeads + h]));
      const uint16_t *want = qkv.data() + static_cast<size_t>(tg) * kQkvRowWords + static_cast<size_t>(2 * kAttnHeads + h) * kAttnHd;
      const uint16_t *got = o.data() + static_cast<size_t>(r) * kOutRowWords + static_cast<size_t>(h) * kAttnHd;
      for (int i = 0; i < kAttnHd; ++i) bad += got[i] != want[i];
      words += kAttnHd;
    }
  const double gap_log2 = 2.0 * fewest_differing * kA * kA * 1.4426950408889634 / std::sqrt(static_cast<double>(kAttnHd));
  CHECK(gap_log2 > kUnderflowLog2, "one-hot seq %d: the case's premise fails (another token's p is 2^-%.0f, not 0)", seq, gap_log2);
  CHECK(bad == 0, "vit_attention_xmx one-hot seq %d: %zu of %zu words differ from the target token's v", seq, bad, words);
}

// Uniform: q = 0, so every p is exactly 1 and o = bf16(sum(v) x (1 / seq)) with small integer v (the sum exact in any
// order); v = 0 gives zeros of either sign.
void attention_uniform_case(AttnRunner &runner, int seq, bool zero_v) {
  std::mt19937 rng(static_cast<uint32_t>(seq) * 31 + 7);
  std::normal_distribution<float> nd(0.f, 1.f);
  std::vector<uint16_t> qkv(static_cast<size_t>(seq) * kQkvRowWords);
  std::vector<int> sum(kOutRowWords, 0);
  for (int t = 0; t < seq; ++t) {
    uint16_t *row = qkv.data() + static_cast<size_t>(t) * kQkvRowWords;
    for (size_t j = 0; j < kOutRowWords; ++j) {
      const int v = zero_v ? 0 : static_cast<int>(rng() % 9) - 4;
      row[j] = k::bf16_bits(0.f);
      row[kOutRowWords + j] = k::bf16_bits(nd(rng));
      row[2 * kOutRowWords + j] = k::bf16_bits(static_cast<float>(v));
      sum[j] += v;
    }
  }
  const float inv = 1.f / static_cast<float>(seq);
  std::vector<uint16_t> want(kOutRowWords);  // every query row's
  for (size_t j = 0; j < kOutRowWords; ++j) want[j] = k::bf16_bits(static_cast<float>(static_cast<double>(sum[j]) * static_cast<double>(inv)));
  const auto o = runner.run(AttnKernel::xmx, seq, qkv);
  size_t bad = 0;
  for (size_t i = 0; i < o.size(); ++i) bad += o[i] != want[i % kOutRowWords] && !(zero_v && (o[i] & 0x7FFF) == 0);
  CHECK(bad == 0, "vit_attention_xmx %s seq %d: %zu of %zu words differ from the exact mean of v", zero_v ? "zero-v" : "uniform", seq, bad, o.size());
}

// What vit_attention_xmx is not built for is refused by name, never run.
void attention_refusal_cases(sycl::queue &q) {
  CHECK(k::vit_attention_xmx_takes(kAttnHeads, kAttnHd), "vit_attention_xmx takes the tower's %d heads of %d", kAttnHeads, kAttnHd);
  CHECK(!k::vit_attention_xmx_takes(kAttnHeads, 64), "vit_attention_xmx takes no head_dim 64");
  CHECK(!k::vit_attention_xmx_takes(2, kAttnHd), "vit_attention_xmx takes no q row of part of a 64-byte line");
  constexpr int kQRow = static_cast<int>(kOutRowWords), kKvRow = 2 * kQRow, kLineWords = 32;
  struct Call {
    const char *what;
    int seq, heads, hd, row0, rows;
    int q_row_words = kQRow, kv_row_words = kKvRow;
  };
  for (const Call &c : {Call{"head_dim 64", 32, kAttnHeads, 64, 0, 32}, Call{"query rows past the image", 32, kAttnHeads, kAttnHd, 16, 17},
                        Call{"no query row", 32, kAttnHeads, kAttnHd, 0, 0}, Call{"q rows narrower than the heads", 32, kAttnHeads, kAttnHd, 0, 32, kQRow - kLineWords},
                        Call{"kv rows of part of a 64-byte line", 32, kAttnHeads, kAttnHd, 0, 32, kQRow, kKvRow + kLineWords / 2}}) {
    bool refused = false;
    try {
      k::vit_attention_xmx(q, c.seq, c.heads, c.hd, {.row_words = c.q_row_words}, {.row_words = c.kv_row_words}, nullptr, c.row0, c.rows);
    } catch (const std::invalid_argument &) {
      refused = true;
    }
    CHECK(refused, "vit_attention_xmx refuses %s", c.what);
  }
}

void attention_cases(sycl::queue &q) {
  AttnRunner runner(q);
  attention_bound_cases(runner);
  const int checks_before = g_checks, failures_before = g_failures;
  for (const int seq : {4, 20, 308, 936, 1012, 4048}) {
    attention_one_hot_case(runner, seq, 1);
    attention_uniform_case(runner, seq, false);
    attention_uniform_case(runner, seq, true);
  }
  attention_one_hot_case(runner, kLargestImagePatches, 97);
  attention_uniform_case(runner, kLargestImagePatches, false);
  attention_refusal_cases(q);
  std::printf("  vit_attention_xmx: one-hot and uniform p exact at 4 .. %d tokens, refusals: %d checks, %d failed\n", kLargestImagePatches, g_checks - checks_before,
              g_failures - failures_before);
}

// The tower's seven linear shapes (qwen38: hidden 1152, inter 4304, patch 1536, merged 4608, out 2560), every one
// with a bias; the merger's at a quarter of the patches.
struct LinearCase {
  k::VitLinearShape shape;
  bool merger = false;
};
constexpr LinearCase kLinearCases[] = {
    {{.n = 3456, .k = 1152, .lda = 1152, .ldo = 3456, .bias = true}},
    {{.n = 1152, .k = 1152, .lda = 1152, .ldo = 1152, .bias = true, .residual = true}},
    {{.n = 4304, .k = 1152, .lda = 1152, .ldo = 4304, .act = k::VitAct::gelu_tanh, .bias = true}},
    {{.n = 1152, .k = 4304, .lda = 4304, .ldo = 1152, .bias = true, .residual = true}},
    {{.n = 4608, .k = 4608, .lda = 4608, .ldo = 4608, .act = k::VitAct::gelu_erf, .bias = true}, true},
    {{.n = 2560, .k = 4608, .lda = 4608, .ldo = 2560, .bias = true}, true},
    {{.n = 1152, .k = 1536, .lda = 1536, .ldo = 1152, .bias = true}},
};

// m rows of `sh` on random data: run to run the same, row 0 near a double reference (bias, activation, residual).
void check_linear(sycl::queue &q, int m, const k::VitLinearShape &sh, std::mt19937 &rng, bool fp32_too) {
  std::normal_distribution<float> nd(0.f, 1.f);
  std::vector<uint16_t> a(static_cast<size_t>(m) * sh.k), w(static_cast<size_t>(sh.n) * sh.k), b(sh.n), r(static_cast<size_t>(m) * sh.n);
  for (auto &v : a) v = k::bf16_bits(nd(rng));
  for (auto &v : w) v = k::bf16_bits(nd(rng) * 0.03f);
  for (auto &v : b) v = k::bf16_bits(nd(rng) * 0.1f);
  for (auto &v : r) v = k::bf16_bits(nd(rng));
  auto *da = sycl::malloc_device<uint16_t>(a.size(), q);
  auto *dw = sycl::malloc_device<uint16_t>(w.size(), q);
  auto *db = sycl::malloc_device<uint16_t>(b.size(), q);
  auto *dr = sycl::malloc_device<uint16_t>(r.size(), q);
  auto *dout = sycl::malloc_device<uint16_t>(r.size(), q);
  q.memcpy(da, a.data(), a.size() * 2), q.memcpy(dw, w.data(), w.size() * 2), q.memcpy(db, b.data(), b.size() * 2), q.memcpy(dr, r.data(), r.size() * 2).wait();
  std::vector<uint16_t> o1(r.size()), o2(r.size());
  for (auto *o : {&o1, &o2}) {
    k::vit_linear(q, m, sh, reinterpret_cast<bf16 *>(da), reinterpret_cast<bf16 *>(dw), reinterpret_cast<bf16 *>(db), sh.residual ? reinterpret_cast<bf16 *>(dr) : nullptr,
                  reinterpret_cast<bf16 *>(dout))
        .wait();
    q.memcpy(o->data(), dout, o->size() * 2).wait();
  }
  // loose: the rounding is bf16's
  double num = 0, den = 0;
  for (int j = 0; j < sh.n; ++j) {
    double acc = k::bf16_value(b[j]);
    for (int t = 0; t < sh.k; ++t) acc += static_cast<double>(k::bf16_value(a[t])) * k::bf16_value(w[static_cast<size_t>(j) * sh.k + t]);
    if (sh.act == k::VitAct::gelu_tanh) acc = 0.5 * acc * (1 + std::tanh(0.7978845608028654 * (acc + 0.044715 * acc * acc * acc)));
    if (sh.act == k::VitAct::gelu_erf) acc = 0.5 * acc * (1 + std::erf(acc / std::sqrt(2.0)));
    if (sh.residual) acc += k::bf16_value(r[j]);
    const double g = k::bf16_value(o1[j]);
    num += (g - acc) * (g - acc), den += acc * acc;
  }
  if (fp32_too) {  // the fp32 output rounds to the bf16 one (a sum near the middle of two bf16 values may go either way)
    k::VitLinearShape wide = sh;
    wide.fp32_out = true;
    auto *fr = sycl::malloc_device<float>(r.size(), q), *fout = sycl::malloc_device<float>(r.size(), q);
    std::vector<float> host(r.size());
    for (size_t i = 0; i < r.size(); ++i) host[i] = k::bf16_value(r[i]);
    q.memcpy(fr, host.data(), host.size() * 4).wait();
    k::vit_linear(q, m, wide, reinterpret_cast<bf16 *>(da), reinterpret_cast<bf16 *>(dw), reinterpret_cast<bf16 *>(db), sh.residual ? fr : nullptr, fout).wait();
    q.memcpy(host.data(), fout, host.size() * 4).wait();
    size_t bad = 0;
    for (size_t i = 0; i < r.size(); ++i) bad += k::bf16_bits(host[i]) != o1[i];
    CHECK(bad * 1000 <= r.size(), "vit_linear %d x %d x %d: %zu of %zu fp32 outputs round to other words than the bf16 output", m, sh.n, sh.k, bad, r.size());
    sycl::free(fr, q), sycl::free(fout, q);
  }
  const bool det = o1 == o2;
  CHECK(det, "vit_linear %d x %d x %d: not deterministic run to run", m, sh.n, sh.k);
  CHECK(std::sqrt(num / den) < 0.01, "vit_linear %d x %d x %d: row 0 rel rms %.5f vs double", m, sh.n, sh.k, std::sqrt(num / den));
  if (!det) std::printf("  vit_linear %d x %d x %d: NOT deterministic\n", m, sh.n, sh.k);
  for (void *p : {static_cast<void *>(da), static_cast<void *>(dw), static_cast<void *>(db), static_cast<void *>(dr), static_cast<void *>(dout)}) sycl::free(p, q);
}

// vit_linear run to run on the tower's shapes at a few patch counts
void linear_cases(sycl::queue &q) {
  std::mt19937 rng(11);
  for (const int m0 : {308, 936, 4048})
    for (const LinearCase &c : kLinearCases) check_linear(q, c.merger ? m0 / 4 : m0, c.shape, rng, true);
  std::printf("  vit_linear: the tower's 7 shapes at 308 / 936 / 4048 patches checked (row 0 vs double, run to run)\n");
}

// After vit_linear_prepare up to some rows, a call at a row count not built before makes its primitive without
// generating a kernel (a generated one took 2-59 ms on a B70, a reused one ~0.04 ms), and its rows pass the same
// checks. A bias or a residual the shape does not name is refused.
void linear_prepare_cases(sycl::queue &q) {
  constexpr int kPreparedPatches = 5000;
  constexpr int kNewPatches[] = {1700, 2900, 4999};  // not built by linear_cases
  constexpr double kNoKernelMs = 1.0;                // per build, on average: far under one generated kernel
  std::vector<k::VitLinearShape> trunk, merger;
  for (const LinearCase &c : kLinearCases) (c.merger ? merger : trunk).push_back(c.shape);
  const double prepare_ms = k::vit_linear_prepare(q, trunk, kPreparedPatches) + k::vit_linear_prepare(q, merger, kPreparedPatches / 4);
  const k::VitBuildTotals before = k::vit_build_totals();
  std::mt19937 rng(12);
  for (const int m0 : kNewPatches)
    for (const LinearCase &c : kLinearCases) check_linear(q, c.merger ? m0 / 4 : m0, c.shape, rng, false);
  const k::VitBuildTotals after = k::vit_build_totals();
  const uint64_t builds = after.builds - before.builds;
  const double ms_per_build = (after.ms - before.ms) / static_cast<double>(std::max<uint64_t>(builds, 1));
  CHECK(builds == std::size(kNewPatches) * std::size(kLinearCases), "vit_linear: %llu builds for %zu new shapes", static_cast<unsigned long long>(builds),
        std::size(kNewPatches) * std::size(kLinearCases));
  CHECK(ms_per_build < kNoKernelMs, "vit_linear after vit_linear_prepare: %.3f ms per build (a kernel generated)", ms_per_build);
  const k::VitLinearShape sh = kLinearCases[1].shape;  // bias and residual
  for (const auto &[what, no_bias, no_res] : {std::tuple{"no bias", true, false}, std::tuple{"no residual", false, true}}) {
    bool refused = false;
    try {
      const bf16 dummy{};
      k::vit_linear(q, 4, sh, &dummy, &dummy, no_bias ? nullptr : &dummy, no_res ? nullptr : &dummy, nullptr);
    } catch (const std::invalid_argument &) {
      refused = true;
    }
    CHECK(refused, "vit_linear refuses a call with %s where the shape names one", what);
  }
  std::printf("  vit_linear_prepare: 1 .. %d patches in %.0f ms, then %llu new shapes at %.3f ms per build\n", kPreparedPatches, prepare_ms,
              static_cast<unsigned long long>(builds), ms_per_build);
}

// An encode in parts (VisionTower::encode_advance) gives the whole encode's rows on every card at any cut, and a
// dropped one leaves the next encode's rows unchanged. The rows are poisoned before each encode, so every one of them
// is written by it.
void parts_cases(xenithium::arch::VisionTower &tower, xenithium::Fabric &fab, const m::VisionConfig &vc, const m::VisionInput &in, const std::vector<void *> &dst,
                 const std::vector<uint16_t> &whole, const std::string &key) {
  constexpr double kOneUnitMs = 1e-3;  // shorter than any unit: every part runs one
  constexpr double kFewUnitsMs = 4;
  constexpr int kPartsBeforeDrop = 5;
  const int units_min = 2 + 3 * vc.depth;  // the embedding, per block q / k / v, attention, MLP, the merger
  const size_t bytes = whole.size() * 2;
  auto poison = [&] {
    for (size_t c = 0; c < fab.size(); ++c) fab.compute(c).memset(dst[c], 0xff, bytes).wait();
  };
  auto same_on_every_card = [&] {
    std::vector<uint16_t> got(whole.size());
    bool same = true;
    for (size_t c = 0; c < fab.size(); ++c) {
      fab.compute(c).memcpy(got.data(), dst[c], bytes).wait();
      same = same && got == whole;
    }
    return same;
  };
  for (const double budget_ms : {kOneUnitMs, kFewUnitsMs}) {
    poison();
    tower.encode_begin(in, dst);
    int parts = 1;
    while (!tower.encode_advance(budget_ms)) ++parts;
    const auto &t = tower.last_times();
    CHECK(same_on_every_card() && t.parts == parts, "%s: an encode in %d parts of %.3f ms gives the whole encode's rows on every card (%d parts counted)", key.c_str(),
          parts, budget_ms, t.parts);
    if (budget_ms == kOneUnitMs) CHECK(parts >= units_min, "%s: parts of %.3f ms run one unit each (%d parts, at least %d units)", key.c_str(), budget_ms, parts, units_min);
    std::printf("      in parts of %.3f ms: %d parts, %.1f ms of work\n", budget_ms, parts, t.total_ms);
  }
  tower.encode_begin(in, dst);
  for (int i = 0; i < kPartsBeforeDrop; ++i) CHECK(!tower.encode_advance(kOneUnitMs), "%s: part %d of a cut encode is not its last", key.c_str(), i);
  tower.encode_drop();
  CHECK(!tower.encoding(), "%s: a dropped encode is not under way", key.c_str());
  poison();
  tower.encode(in, dst);
  CHECK(same_on_every_card(), "%s: an encode after a dropped one gives the whole encode's rows", key.c_str());
}

void tower_cases(const std::string &gold, const std::string &model_dir, const std::string &tag) {
  const std::string di = read_all(gold + "/dec/index.json"), pi = read_all(gold + "/pp/u8.json"), ti = read_all(gold + "/tower/index.json");
  if (di.empty() || pi.empty() || ti.empty()) {
    std::printf("[SKIP] no tower goldens in %s\n", gold.c_str());
    return;
  }
  json::Value D, P, T;
  json::parse(di, D), json::parse(pi, P), json::parse(ti, T);
  const auto cfg = m::ModelConfig::load(model_dir);
  const m::VisionConfig vc = m::VisionConfig::parse(cfg);
  CHECK(vc.present, "%s has a vision tower", model_dir.c_str());
  if (!vc.present) return;
  const auto ck = m::Checkpoint::open(model_dir);
  const xenithium::l0::Loader loader = xenithium::l0::Loader::open();
  const int max_patches = 4096;
  // Every image split over every card of the fabric (the served split keeps small images on fewer cards): one, two and
  // four cards, as many as the host has; each against the one-card rows.
  constexpr xenithium::arch::VisionTowerOptions kSplitAll{.min_patches_per_card = 4};
  std::vector<size_t> card_counts = {1};
  for (const size_t n : {size_t{2}, size_t{4}})
    if (loader.size() >= n) card_counts.push_back(n);
  struct OneCard {
    std::vector<uint16_t> rows;
    double fp32_rel_rms = 0;  // its distance from the fp32 tower
  };
  // Two bf16 towers whose errors from the fp32 tower are e apart by about sqrt(2) e when the errors are independent.
  constexpr double kSplitMovesAtMost = 1.5;
  std::map<std::string, OneCard> one_card;  // image key -> its rows on one card
  for (const size_t ncards : card_counts) {
    std::vector<size_t> ids(ncards);
    std::iota(ids.begin(), ids.end(), size_t{0});
    xenithium::Fabric fab(loader, ids, false);
    const auto tl = std::chrono::steady_clock::now();
    xenithium::arch::VisionTower tower(fab, ck, vc, max_patches, kSplitAll);
    std::printf("  %s tower on %zu card(s): loaded in %.2f s; %.3f GiB per card\n", tag.c_str(), ncards,
                std::chrono::duration<double>(std::chrono::steady_clock::now() - tl).count(), tower.bytes(0) / 1073741824.0);
    xenithium::arch::VisionTower profiled(fab, ck, vc, max_patches, {.profile = true, .min_patches_per_card = kSplitAll.min_patches_per_card});
    for (const auto &kv : T.obj) {
      if (kv.first.rfind(tag + ".", 0) != 0) continue;
      const std::string key = kv.first.substr(tag.size() + 1);  // <image>.<cap>
      const std::string name = key.substr(0, key.rfind('.'));
      const int64_t cap = std::stoll(key.substr(key.rfind('.') + 1));
      const json::Value *d = D.get(name);
      const std::string rgb = read_all(gold + "/dec/" + name + ".rgb"), want = read_all(gold + "/tower/" + kv.first + ".f32");
      if (!d || rgb.empty() || want.empty()) continue;
      xenithium::util::Image im;
      im.w = static_cast<int>(d->get("w")->num), im.h = static_cast<int>(d->get("h")->num);
      im.rgb.assign(rgb.begin(), rgb.end());
      m::VisionInput in;
      std::string err;
      CHECK(m::preprocess(vc, im, cap, in, err), "%s", err.c_str());
      const int toks = in.tokens(vc.merge);
      std::vector<void *> dst;
      for (size_t c = 0; c < fab.size(); ++c) dst.push_back(fab.alloc(c, static_cast<size_t>(toks) * vc.out_hidden * 2 + 4096));
      tower.encode(in, dst);  // first: compiles the shapes
      std::vector<uint16_t> first(static_cast<size_t>(toks) * vc.out_hidden);
      fab.compute(0).memcpy(first.data(), dst[0], first.size() * 2).wait();
      double best = 1e9;
      for (int r = 0; r < 3; ++r) {
        tower.encode(in, dst);
        best = std::min(best, tower.last_ms());
      }
      std::vector<std::vector<uint16_t>> got(fab.size(), std::vector<uint16_t>(static_cast<size_t>(toks) * vc.out_hidden));
      for (size_t c = 0; c < fab.size(); ++c) fab.compute(c).memcpy(got[c].data(), dst[c], got[c].size() * 2).wait();
      CHECK(first == got[0], "%s: the encode is not deterministic run to run", key.c_str());
      for (size_t c = 1; c < fab.size(); ++c) CHECK(got[c] == got[0], "%s: card %zu's rows differ from card 0's", key.c_str(), c);
      {  // the encode's times: split over every card, the copies inside the total; no op split unprofiled
        const auto &t = tower.last_times();
        CHECK(t.cards == static_cast<int>(ncards) && !t.op_ms && t.exchange_ms + t.gather_ms <= t.total_ms,
              "%s: encode times: %d cards of %zu, copies %.2f + %.2f ms of %.2f ms", key.c_str(), t.cards, ncards, t.exchange_ms, t.gather_ms, t.total_ms);
        // profiled: the same bits, every op kind timed, the kinds add up to the total
        profiled.encode(in, dst);
        std::vector<uint16_t> prof(got[0].size());
        fab.compute(0).memcpy(prof.data(), dst[0], prof.size() * 2).wait();
        const auto &p = profiled.last_times();
        double ops = 0;
        if (p.op_ms)
          for (const double ms : *p.op_ms) ops += ms;
        CHECK(prof == got[0] && p.op_ms && std::abs(ops - p.total_ms) <= 0.05 * p.total_ms + 0.5,
              "%s: a profiled encode gives the same rows (%s) and its op kinds add up (%.2f of %.2f ms)", key.c_str(), prof == got[0] ? "same" : "differ",
              ops, p.total_ms);
      }
      parts_cases(tower, fab, vc, in, dst, got[0], key);
      // against the fp32 tower (the truth both bf16 implementations approximate), next to the reference's own bf16 run
      const std::string want32 = read_all(gold + "/tower/" + kv.first + ".fp32");
      const float *ref = reinterpret_cast<const float *>(want.data());
      const float *r32 = want32.empty() ? nullptr : reinterpret_cast<const float *>(want32.data());
      CHECK(want.size() == got[0].size() * 4, "%s: golden rows %zu vs %d tokens", key.c_str(), want.size() / 4 / vc.out_hidden, toks);
      if (want.size() != got[0].size() * 4 || !r32) continue;
      auto score = [&](auto val, double &cmin, double &cmean) {
        double num = 0, den = 0;
        cmin = 1, cmean = 0;
        for (int t = 0; t < toks; ++t) {
          double dot = 0, a2 = 0, b2 = 0;
          for (int j = 0; j < vc.out_hidden; ++j) {
            const size_t i = static_cast<size_t>(t) * vc.out_hidden + j;
            const double a = val(i), b = r32[i];
            dot += a * b, a2 += a * a, b2 += b * b, num += (a - b) * (a - b), den += b * b;
          }
          const double c = dot / std::sqrt(a2 * b2 + 1e-30);
          cmin = std::min(cmin, c), cmean += c / toks;
        }
        return std::sqrt(num / den);
      };
      double oc, om, hc, hm;
      const double ro = score([&](size_t i) { return static_cast<double>(k::bf16_value(got[0][i])); }, oc, om);
      const double rh = score([&](size_t i) { return static_cast<double>(ref[i]); }, hc, hm);
      std::printf("    %-26s grid %2dx%-3d %4d patches -> %4d tokens: encode %6.1f ms | vs fp32: rel rms %.4f, cos mean %.5f min %.4f "
                  "(the reference's bf16: %.4f, %.5f, %.4f)\n",
                  key.c_str(), in.gh, in.gw, in.patches_n(), toks, best, ro, om, oc, rh, hm, hc);
      CHECK(ro <= 1.25 * rh + 0.005 && om >= hm - 0.002, "%s: further from the fp32 tower than the reference's bf16 run", key.c_str());
      // Split by rows, the linear layers run fewer rows per call and oneDNN sums them in another order: the rows move
      // by bf16 rounding, no further from the one-card rows than two bf16 towers' errors apart (each is ro from fp32).
      if (ncards == 1) one_card[key] = {got[0], ro};
      else if (const auto it = one_card.find(key); it != one_card.end()) {
        const std::vector<uint16_t> &one = it->second.rows;
        double num = 0, den = 0;
        size_t differ = 0;
        for (size_t i = 0; i < one.size(); ++i) {
          const double a = k::bf16_value(got[0][i]), b = k::bf16_value(one[i]);
          num += (a - b) * (a - b), den += b * b, differ += got[0][i] != one[i];
        }
        const double moved = std::sqrt(num / den);
        std::printf("      %zu cards against one card: %zu of %zu values differ, rel rms %.4f (one card from fp32: %.4f)\n", ncards, differ, one.size(), moved,
                    it->second.fp32_rel_rms);
        CHECK(moved <= kSplitMovesAtMost * it->second.fp32_rel_rms, "%s: %zu cards moved the rows by rel rms %.4f, over %.1f x one card's %.4f from fp32", key.c_str(),
              ncards, moved, kSplitMovesAtMost, it->second.fp32_rel_rms);
      }
      for (size_t c = 0; c < fab.size(); ++c) fab.release(dst[c]);
    }
  }
}

// The tower on videos: one encode per temporal patch (two frames; the reference attends within each temporal
// patch), the rows concatenated == the reference's run of the whole video, against its fp32 tower beside its own bf16 run.
void video_cases(const std::string &gold, const std::string &model_dir, const std::string &tag) {
  const std::string data = XENITHIUM_SOURCE_DIR "/tests/data/vision/video";
  const std::string ii = read_all(data + "/index.json"), ti = read_all(gold + "/tower.json");
  if (ii.empty() || ti.empty()) {
    std::printf("[SKIP] no video tower goldens in %s\n", gold.c_str());
    return;
  }
  json::Value I, T;
  json::parse(ii, I), json::parse(ti, T);
  const auto cfg = m::ModelConfig::load(model_dir);
  const m::VisionConfig vc = m::VisionConfig::parse(cfg);
  const auto ck = m::Checkpoint::open(model_dir);
  const xenithium::l0::Loader loader = xenithium::l0::Loader::open();
  xenithium::Fabric fab(loader, std::vector<size_t>{0, 1}, false);
  xenithium::arch::VisionTower tower(fab, ck, vc, 4096);
  for (const auto &kv : T.obj) {
    if (kv.first.rfind(tag + ".", 0) != 0) continue;
    const std::string name = kv.first.substr(tag.size() + 1);
    const json::Value *e = I.get(name);
    const std::string fr = read_all(data + "/" + name + ".frames.u8"), want32 = read_all(gold + "/" + kv.first + ".fp32"), want16 = read_all(gold + "/" + kv.first + ".f32");
    if (!e || fr.empty() || want32.empty() || want16.empty()) continue;
    const int n = static_cast<int>(e->get("n")->num), H = static_cast<int>(e->get("h")->num), W = static_cast<int>(e->get("w")->num);
    int rh = 0, rw = 0;
    std::string err;
    CHECK(m::video_smart_resize(n, H, W, vc.temporal, vc.patch * vc.merge, vc.video_min_pixels, vc.video_max_pixels, rh, rw, err), "%s", err.c_str());
    std::vector<xenithium::util::Image> rs(static_cast<size_t>(n));
    for (int f = 0; f < n; ++f) {
      xenithium::util::Image im;
      im.w = W, im.h = H;
      im.rgb.assign(fr.begin() + static_cast<std::ptrdiff_t>(static_cast<size_t>(f) * H * W * 3), fr.begin() + static_cast<std::ptrdiff_t>(static_cast<size_t>(f + 1) * H * W * 3));
      m::resize_bicubic_u8(im, rw, rh, rs[static_cast<size_t>(f)]);
    }
    std::vector<uint16_t> got;
    double ms = 0;
    for (int t = 0; t < (n + 1) / 2; ++t) {
      m::VisionInput in;
      m::preprocess_frames(vc, rs[static_cast<size_t>(2 * t)], rs[static_cast<size_t>(std::min(2 * t + 1, n - 1))], in);
      const int toks = in.tokens(vc.merge);
      std::vector<void *> dst;
      for (size_t c = 0; c < fab.size(); ++c) dst.push_back(fab.alloc(c, static_cast<size_t>(toks) * vc.out_hidden * 2 + 4096));
      tower.encode(in, dst);
      ms += tower.last_ms();
      std::vector<uint16_t> rows(static_cast<size_t>(toks) * vc.out_hidden);
      fab.compute(0).memcpy(rows.data(), dst[0], rows.size() * 2).wait();
      got.insert(got.end(), rows.begin(), rows.end());
      for (size_t c = 0; c < fab.size(); ++c) fab.release(dst[c]);
    }
    const float *r32 = reinterpret_cast<const float *>(want32.data()), *r16 = reinterpret_cast<const float *>(want16.data());
    CHECK(want32.size() == got.size() * 4, "%s: %zu rows vs the reference's %zu", name.c_str(), got.size() / vc.out_hidden, want32.size() / 4 / vc.out_hidden);
    if (want32.size() != got.size() * 4) continue;
    const int toks = static_cast<int>(got.size() / vc.out_hidden);
    auto score = [&](auto val, double &cmin, double &cmean) {
      double num = 0, den = 0;
      cmin = 1, cmean = 0;
      for (int t = 0; t < toks; ++t) {
        double dot = 0, a2 = 0, b2 = 0;
        for (int j = 0; j < vc.out_hidden; ++j) {
          const size_t i = static_cast<size_t>(t) * vc.out_hidden + j;
          const double a = val(i), b = r32[i];
          dot += a * b, a2 += a * a, b2 += b * b, num += (a - b) * (a - b), den += b * b;
        }
        const double c = dot / std::sqrt(a2 * b2 + 1e-30);
        cmin = std::min(cmin, c), cmean += c / toks;
      }
      return std::sqrt(num / den);
    };
    double oc, om, hc, hm;
    const double ro = score([&](size_t i) { return static_cast<double>(k::bf16_value(got[i])); }, oc, om);
    const double rh2 = score([&](size_t i) { return static_cast<double>(r16[i]); }, hc, hm);
    std::printf("    video %-14s %d frames -> %d tokens: encode %6.1f ms | vs fp32: rel rms %.4f, cos mean %.5f min %.4f (the reference's bf16: %.4f, %.5f, %.4f)\n",
                name.c_str(), n, toks, ms, ro, om, oc, rh2, hm, hc);
    CHECK(ro <= 1.25 * rh2 + 0.005 && om >= hm - 0.002, "%s: further from the fp32 tower than the reference's bf16 run", name.c_str());
  }
}

// The image store on every card of the fabric (up to four, as many as the host has): each card's embedding gather of
// an image's ids reads the rows the tower wrote, the same rows on every card, and a card past the store is refused
// (a pointer read past the store's list would fault on the card).
void store_cases(const std::string &model_dir) {
  const auto cfg = m::ModelConfig::load(model_dir);
  const m::VisionConfig vc = m::VisionConfig::parse(cfg);
  if (!vc.present) return;
  const auto ck = m::Checkpoint::open(model_dir);
  const xenithium::l0::Loader loader = xenithium::l0::Loader::open();
  constexpr size_t kMostCards = 4;  // the widest load an arch makes (qwen38 TP4)
  std::vector<size_t> ids;
  for (size_t c = 0; c < std::min(loader.size(), kMostCards); ++c) ids.push_back(c);
  xenithium::Fabric fab(loader, ids, false);
  constexpr int kMaxPatches = 1024;
  constexpr int64_t kRows = 512;
  const int32_t vocab = static_cast<int32_t>(m::ModelConfig::need_int(cfg.text(), "vocab_size"));
  xenithium::arch::VisionStore store(fab, std::make_unique<xenithium::arch::VisionTower>(fab, ck, vc, kMaxPatches), vc, vocab, kRows);
  CHECK(store.cards() == static_cast<int>(fab.size()), "the store holds rows on %d of %zu cards", store.cards(), fab.size());
  bool refused = false;
  try {
    (void)store.pool(static_cast<int>(fab.size()));
  } catch (const std::out_of_range &) {
    refused = true;
  }
  CHECK(refused, "a card past the store is refused");

  xenithium::util::Image im;  // a gradient, so the rows are not all equal
  im.w = 160, im.h = 120;
  im.rgb.resize(static_cast<size_t>(im.w) * im.h * 3);
  for (size_t i = 0; i < im.rgb.size(); ++i) im.rgb[i] = static_cast<uint8_t>((i * 7) % 251);
  std::string err;
  const auto scaled = [&](const xenithium::util::Image &from) {
    std::vector<xenithium::util::Image> out(1);
    CHECK(store.tower().resize(from, static_cast<int64_t>(kMaxPatches) * vc.patch * vc.patch, out[0], err), "%s", err.c_str());
    return out;
  };
  const auto lease = store.add(scaled(im), err);
  CHECK(lease != nullptr, "store add: %s", err.c_str());
  if (!lease) return;
  const int n = lease->tokens;
  std::vector<int32_t> toks(static_cast<size_t>(n)), mapped(static_cast<size_t>(n));
  for (int i = 0; i < n; ++i) toks[static_cast<size_t>(i)] = static_cast<int32_t>(lease->base + i);
  store.prepare(toks.data(), n, mapped.data());
  {  // the store's counters: one image added and encoded, its hash timed; the same content again is a hit
    const auto lease2 = store.add(scaled(im), err, {.decode_ms = 2.5});
    const auto s = store.stats();
    CHECK(lease2 && lease2->base == lease->base, "the same image again gets the same ids");
    CHECK(s.images == 2 && s.hits == 1 && s.encoded == 1 && s.encode_ms > 0 && s.host.hash_ms > 0 && s.host.decode_ms == 2.5,
          "store stats: %llu images, %llu hits, %llu encoded, %.1f ms encode, %.3f ms hash, %.1f ms decode", static_cast<unsigned long long>(s.images),
          static_cast<unsigned long long>(s.hits), static_cast<unsigned long long>(s.encoded), s.encode_ms, s.host.hash_ms, s.host.decode_ms);
  }
  {  // images encoded ahead in parts: prepare() then maps without encoding; one dropped halfway is encoded by prepare()
    constexpr double kOneUnitMs = 1e-3;
    auto other_image = [&](int shift) {
      xenithium::util::Image o = im;
      for (size_t i = 0; i < o.rgb.size(); ++i) o.rgb[i] = static_cast<uint8_t>((i * 7 + static_cast<size_t>(shift)) % 251);
      return store.add(scaled(o), err);
    };
    auto ids_of = [](const xenithium::arch::VisionStore::Lease &l) {
      std::vector<int32_t> ids(static_cast<size_t>(l.tokens));
      for (int i = 0; i < l.tokens; ++i) ids[static_cast<size_t>(i)] = static_cast<int32_t>(l.base + i);
      return ids;
    };
    const uint64_t encoded0 = store.stats().encoded;
    const auto ahead = other_image(1), dropped = other_image(2);
    CHECK(ahead && dropped, "store add: %s", err.c_str());
    if (!ahead || !dropped) return;
    std::vector<int32_t> ids = ids_of(*ahead), out(ids.size());
    CHECK(store.encode_ahead(ids.data(), static_cast<int>(ids.size())), "an image not encoded yet is taken for the encode ahead");
    int parts = 1;
    while (!store.encode_advance(kOneUnitMs)) ++parts;
    CHECK(parts > 1 && !store.encode_ahead(ids.data(), static_cast<int>(ids.size())), "the encode ahead ran in %d parts; its image is not taken again", parts);
    store.prepare(ids.data(), static_cast<int>(ids.size()), out.data());
    CHECK(store.stats().encoded == encoded0 + 1, "prepare() after the encode ahead encodes nothing (%llu encodes)",
          static_cast<unsigned long long>(store.stats().encoded - encoded0));
    ids = ids_of(*dropped), out.resize(ids.size());
    CHECK(store.encode_ahead(ids.data(), static_cast<int>(ids.size())) && !store.encode_advance(kOneUnitMs), "a second encode ahead is under way after a part");
    store.encode_drop();
    store.prepare(ids.data(), static_cast<int>(ids.size()), out.data());
    CHECK(store.stats().encoded == encoded0 + 2, "an image whose encode ahead was dropped is encoded by prepare() (%llu encodes)",
          static_cast<unsigned long long>(store.stats().encoded - encoded0));

    // A chat with more images than the pool holds: every image keeps its ids, and one whose rows went to others is
    // encoded again when a prompt call names it. The ids of its content do not depend on the ids that it got.
    const xenithium::util::Sha256::Digest file{77}, other_file{78};
    store.remember(file, ahead->base);
    std::vector<std::shared_ptr<xenithium::arch::VisionStore::Lease>> many;
    for (int i = 0; i * n <= 2 * kRows; ++i) many.push_back(other_image(10 + i));
    const uint64_t encoded1 = store.stats().encoded;
    for (const auto &l : many) {
      CHECK(l != nullptr, "more images than the pool holds: %s", err.c_str());
      if (!l) return;
      ids = ids_of(*l), out.resize(ids.size());
      store.prepare(ids.data(), static_cast<int>(ids.size()), out.data());
    }
    CHECK(store.stats().encoded == encoded1 + many.size() && store.stats().evicted > 0, "%zu images through a pool of %lld rows", many.size(), static_cast<long long>(kRows));
    const auto same = store.find(file);
    CHECK(same && same->base == ahead->base && !store.find(other_file), "an image is found by the hash of its file, with the ids that it had");
    ids = ids_of(*ahead), out.resize(ids.size());
    store.prepare(ids.data(), static_cast<int>(ids.size()), out.data());
    CHECK(store.stats().encoded == encoded1 + many.size() + 1 && out[0] >= vocab, "an image without rows is encoded again");
    std::vector<int32_t> c0(ids.size()), c1(ids.size());
    store.content_ids(ids.data(), static_cast<int>(ids.size()), c0.data());
    ids = ids_of(*dropped);
    store.content_ids(ids.data(), static_cast<int>(ids.size()), c1.data());
    CHECK(std::ranges::all_of(c0, [](int32_t v) { return v < -1; }) && c0 != c1 && c0[0] != c0[1], "content ids are negative and differ by image and place");
    ids = ids_of(*lease);
    store.prepare(ids.data(), n, mapped.data());
  }

  using hb = xenithium::kernels::head_bf16;
  const int H = vc.out_hidden;
  std::vector<std::vector<uint16_t>> rows(fab.size(), std::vector<uint16_t>(static_cast<size_t>(n) * H));
  for (size_t c = 0; c < fab.size(); ++c) {
    sycl::queue &q = fab.compute(c);
    auto *dev_ids = static_cast<int32_t *>(fab.alloc(c, mapped.size() * 4 + 4096));
    auto *out = static_cast<hb *>(fab.alloc(c, rows[c].size() * 2 + 4096));
    auto *table = static_cast<hb *>(fab.alloc(c, static_cast<size_t>(H) * 2 + 4096));  // no id < vocab: never read
    q.memcpy(dev_ids, mapped.data(), mapped.size() * 4).wait();
    xenithium::kernels::embed_gather_ext(q, table, dev_ids, n, H, 1, out, static_cast<const hb *>(store.pool(static_cast<int>(c))), vocab).wait();
    q.memcpy(rows[c].data(), out, rows[c].size() * 2).wait();
    for (void *p : {static_cast<void *>(dev_ids), static_cast<void *>(out), static_cast<void *>(table)}) fab.release(p);
  }
  size_t nonzero = 0;
  for (const uint16_t v : rows[0]) nonzero += v != 0;
  CHECK(nonzero > rows[0].size() / 2, "card 0 gathered the image's rows (%zu of %zu values nonzero)", nonzero, rows[0].size());
  for (size_t c = 1; c < fab.size(); ++c) CHECK(rows[c] == rows[0], "card %zu gathers the same image rows as card 0", c);
  std::printf("  store on %zu cards: %d image tokens gathered on every card\n", fab.size(), n);
}

// A gradient whose phase moves with `seed`, so images of one size differ.
xenithium::util::Image gradient_image(int w, int h, int seed) {
  xenithium::util::Image im;
  im.w = w, im.h = h;
  im.rgb.resize(static_cast<size_t>(w) * h * 3);
  for (size_t i = 0; i < im.rgb.size(); ++i) im.rgb[i] = static_cast<uint8_t>((i * 7 + static_cast<size_t>(seed) * 37) % 251);
  return im;
}

// Several images at once over the cards: small images (one card each, the default split) run side by side, a split
// image takes the cards it needs while small ones run on the others. Every image's rows on every card equal its encode
// alone (card 0), bit for bit: through the tower whole and in parts, through the store's prepare() and encode ahead.
// The rows are poisoned first, so each was written by its own encode.
void concurrent_cases(const std::string &model_dir) {
  const auto cfg = m::ModelConfig::load(model_dir);
  const m::VisionConfig vc = m::VisionConfig::parse(cfg);
  if (!vc.present) return;
  const auto ck = m::Checkpoint::open(model_dir);
  const xenithium::l0::Loader loader = xenithium::l0::Loader::open();
  constexpr size_t kMostCards = 4;
  std::vector<size_t> ids;
  for (size_t c = 0; c < std::min(loader.size(), kMostCards); ++c) ids.push_back(c);
  if (ids.size() < 2) {
    std::printf("[SKIP] images at once: one card\n");
    return;
  }
  xenithium::Fabric fab(loader, ids, false);
  const int cards = static_cast<int>(fab.size());
  constexpr int kSplitW = 1024, kSplitH = 512;  // 2,048 patches of 16 px: two cards at 1,024 patches per card
  const int max_patches = kSplitW * kSplitH / (vc.patch * vc.patch);
  constexpr int kSplitAt = 2;  // the split image's place in the queue: small ones before and after it
  const int small_images = 2 * cards + 1;
  std::vector<xenithium::util::Image> scaled(static_cast<size_t>(small_images) + 1);
  std::vector<m::VisionInput> ins;
  std::string err;
  for (int i = 0; i <= small_images; ++i) {
    const bool split = i == kSplitAt;
    auto &im = scaled[static_cast<size_t>(i)];
    CHECK(m::resize_image(vc, split ? gradient_image(kSplitW, kSplitH, i) : gradient_image(256 + 64 * (i % 3), 192, i), int64_t{1} << 24, im, err), "%s", err.c_str());
    ins.emplace_back();
    m::patchify_image(vc, im, ins.back());
  }
  const auto K = ins.size();
  auto rows_bytes = [&](size_t i) { return static_cast<size_t>(ins[i].tokens(vc.merge)) * vc.out_hidden * 2; };
  std::vector<std::vector<void *>> dst(K);
  for (size_t i = 0; i < K; ++i)
    for (size_t c = 0; c < fab.size(); ++c) dst[i].push_back(fab.alloc(c, rows_bytes(i) + 4096));
  auto read_rows = [&](const void *p, size_t c, size_t bytes) {
    std::vector<uint16_t> r(bytes / 2);
    fab.compute(c).memcpy(r.data(), p, bytes).wait();
    return r;
  };
  xenithium::arch::VisionTower tower(fab, ck, vc, max_patches, {.min_patches_per_card = 1024});
  CHECK(tower.cards_for(ins[kSplitAt].patches_n()) == 2 && tower.cards_for(ins[0].patches_n()) == 1, "the split image takes 2 cards (%d), a small one 1 (%d)",
        tower.cards_for(ins[kSplitAt].patches_n()), tower.cards_for(ins[0].patches_n()));
  std::vector<std::vector<uint16_t>> alone(K);
  double alone_ms = 0;
  for (size_t i = 0; i < K; ++i) {
    tower.encode(ins[i], dst[i]);
    alone_ms += tower.last_ms();
    alone[i] = read_rows(dst[i][0], 0, rows_bytes(i));
  }
  // image i's rows on every card (row_at(c): where card c holds them) == its encode alone
  auto same_as_alone = [&](size_t i, auto &&row_at) {
    for (size_t c = 0; c < fab.size(); ++c)
      if (read_rows(row_at(c), c, rows_bytes(i)) != alone[i]) return false;
    return true;
  };
  auto poison = [&] {
    for (size_t i = 0; i < K; ++i)
      for (size_t c = 0; c < fab.size(); ++c) fab.compute(c).memset(dst[i][c], 0xff, rows_bytes(i)).wait();
  };

  constexpr double kOneUnitMs = 1e-3, kFewUnitsMs = 4;
  for (const double budget_ms : {0.0, kOneUnitMs, kFewUnitsMs}) {
    poison();
    size_t next = 0, ended = 0;
    int at_once = 0, parts = 0;
    const auto t0 = std::chrono::steady_clock::now();
    while (next < K || tower.encoding()) {
      for (; next < K && tower.can_begin(ins[next].patches_n()); ++next) tower.encode_begin(ins[next], dst[next], next);
      at_once = std::max(at_once, tower.encodes_under_way());
      (void)tower.encode_advance(budget_ms);
      ++parts;
      ended += tower.take_finished().size();
    }
    const double wall_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    size_t same = 0;
    for (size_t i = 0; i < K; ++i) same += same_as_alone(i, [&](size_t c) { return dst[i][c]; });
    CHECK(same == K && ended == K && at_once == cards, "tower, parts of %.3f ms: %zu of %zu images equal their encode alone on every card; %zu ended; %d at once (%d cards)",
          budget_ms, same, K, ended, at_once, cards);
    std::printf("    %zu images at once, parts of %.3f ms: %d parts, %.1f ms (alone, one after another: %.1f ms of work)\n", K, budget_ms, parts, wall_ms, alone_ms);
  }

  const int32_t vocab = static_cast<int32_t>(m::ModelConfig::need_int(cfg.text(), "vocab_size"));
  int64_t pool_rows = 0;
  for (const auto &in : ins) pool_rows += in.tokens(vc.merge);
  for (const bool ahead : {false, true}) {
    xenithium::arch::VisionStore store(fab, std::make_unique<xenithium::arch::VisionTower>(fab, ck, vc, max_patches, xenithium::arch::VisionTowerOptions{.min_patches_per_card = 1024}), vc, vocab, pool_rows);
    std::vector<std::shared_ptr<xenithium::arch::VisionStore::Lease>> leases;
    std::vector<int32_t> prompt;
    for (const auto &im : scaled) {
      leases.push_back(store.add({im}, err));
      CHECK(leases.back() != nullptr, "store add: %s", err.c_str());
      if (!leases.back()) return;
      for (int t = 0; t < leases.back()->tokens; ++t) prompt.push_back(static_cast<int32_t>(leases.back()->base + t));
    }
    int parts = 0;
    if (ahead) {
      CHECK(store.encode_ahead(prompt.data(), static_cast<int>(prompt.size())), "store: the images are taken for the encode ahead");
      do ++parts;
      while (!store.encode_advance(kOneUnitMs));
    }
    std::vector<int32_t> mapped(prompt.size());
    store.prepare(prompt.data(), static_cast<int>(prompt.size()), mapped.data());
    size_t same = 0, at = 0;
    for (size_t i = 0; i < K; ++i) {
      const size_t row_offset = static_cast<size_t>(mapped[at] - vocab) * vc.out_hidden * 2;
      same += same_as_alone(i, [&](size_t c) { return static_cast<const char *>(store.pool(static_cast<int>(c))) + row_offset; });
      at += static_cast<size_t>(leases[i]->tokens);
    }
    const auto s = store.stats();
    CHECK(same == K && s.encoded == K && s.encode_ms > 0, "store, %s: %zu of %zu images equal their encode alone on every card; %llu encoded in %.1f ms",
          ahead ? "encoded ahead in parts" : "prepare()", same, K, static_cast<unsigned long long>(s.encoded), s.encode_ms);
    if (ahead) std::printf("    store: encoded ahead in %d parts\n", parts);
  }
  for (auto &d : dst)
    for (size_t c = 0; c < fab.size(); ++c) fab.release(d[c]);
}

}  // namespace

int main(int argc, char **argv) {
  const char *home = std::getenv("HOME");
  const std::string gold = argc > 1 ? argv[1] : XENITHIUM_SOURCE_DIR "/.spike/r167/golden";
  const std::string model_dir = argc > 2 ? argv[2] : std::string(home ? home : "") + "/models/qwen38-w4a16-intel";
  const std::string tag = argc > 3 ? argv[3] : "qwen38";
  {
    sycl::queue q(sycl::gpu_selector_v);
    kernel_cases(q);
    layer_norm_cases(q);
    attention_cases(q);
    linear_cases(q);
    linear_prepare_cases(q);
  }
  if (std::filesystem::exists(model_dir + "/config.json")) {
    tower_cases(gold, model_dir, tag);
    store_cases(model_dir);
    concurrent_cases(model_dir);
    video_cases(argc > 4 ? argv[4] : XENITHIUM_SOURCE_DIR "/.spike/r168/golden/out", model_dir, tag);
  } else {
    std::printf("[SKIP] tower, store and video cases: no checkpoint at %s (pass its directory as the second argument)\n", model_dir.c_str());
  }
  std::printf("%s: %d checks, %d failures\n", g_failures ? "FAIL" : "PASS", g_checks, g_failures);
  return g_failures ? 1 : 0;
}
