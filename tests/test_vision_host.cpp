// Changed by khr0za: Muse's sizes, and content keys over whole pictures.
// Gate for the vision input's host side (xenithium/model/vision.hpp): smart_resize, the uint8 antialiased bicubic
// resize against the reference image processor's output pixels (tests/data/vision/pp.json + <image>.<cap>.u8: its
// pixel_values mapped back to 8-bit, exact), the normalisation + patch layout, the position / rotary tables, the same
// bytes and content key on one thread and on several. An optional argument names a directory with more goldens.
#include <cmath>
#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "xenithium/arch/muse_glimmer/vision.hpp"
#include "xenithium/kernels/pack.hpp"
#include "xenithium/model/vision.hpp"
#include "xenithium/util/json.hpp"

namespace {
namespace m = xenithium::model;
namespace u = xenithium::util;
namespace json = xenithium::json;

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

m::VisionConfig qwen_vc() {
  m::VisionConfig vc;
  vc.present = true;
  vc.depth = 27, vc.hidden = 1152, vc.heads = 16, vc.inter = 4304, vc.out_hidden = 2560, vc.num_pos = 2304;
  vc.act = "gelu_pytorch_tanh", vc.image_token = 248056;
  return vc;
}

void resize_cases() {
  std::string err;
  int h, w;
  CHECK(m::smart_resize(61, 97, 32, 65536, 1048576, h, w, err) && h == 224 && w == 352, "small image scaled up: %dx%d", h, w);
  CHECK(m::smart_resize(928, 1920, 32, 65536, 1048576, h, w, err) && h == 704 && w == 1472, "1920x928 at 1M: %dx%d", h, w);
  CHECK(m::smart_resize(928, 1920, 32, 65536, 262144, h, w, err) && h == 352 && w == 736, "1920x928 at 256K: %dx%d", h, w);
  CHECK(m::smart_resize(480, 640, 32, 65536, 16777216, h, w, err) && h == 480 && w == 640, "640x480 kept: %dx%d", h, w);
  CHECK(!m::smart_resize(10, 2500, 32, 65536, 1048576, h, w, err), "aspect ratio 250 refused");
  m::VisionConfig vc = qwen_vc();
  CHECK(m::vision_tokens(vc, 928, 1920, 1048576, err) == 1012, "tokens of 1920x928 at 1M");
}

// dec: dir with index.json + <name>.rgb (decoded images); pp: dir with pp.json / u8.json + <key>.u8
void golden_cases(const std::string &dec_dir, const std::string &pp_dir, const std::string &pp_index) {
  const std::string pi = read_all(pp_dir + "/" + pp_index), di = read_all(dec_dir + "/index.json");
  if (pi.empty() || di.empty()) {
    std::printf("[SKIP] no preprocessing goldens in %s\n", pp_dir.c_str());
    return;
  }
  json::Value P, D;
  CHECK(json::parse(pi, P) && json::parse(di, D), "golden index json");
  const m::VisionConfig vc = qwen_vc();
  for (const auto &kv : P.obj) {
    const std::string &key = kv.first;
    const size_t dot = key.rfind('.');
    const std::string name = key.substr(0, dot);
    const int64_t cap = std::stoll(key.substr(dot + 1));
    const json::Value *d = D.get(name);
    const std::string rgb = read_all(dec_dir + "/" + name + ".rgb"), want = read_all(pp_dir + "/" + key + ".u8");
    if (!d || rgb.empty() || want.empty()) {
      std::printf("[SKIP] %s\n", key.c_str());
      continue;
    }
    u::Image im;
    im.w = static_cast<int>(d->get("w")->num), im.h = static_cast<int>(d->get("h")->num);
    im.rgb.assign(rgb.begin(), rgb.end());
    m::VisionInput vi;
    std::string err;
    CHECK(m::preprocess(vc, im, cap, vi, err), "%s: %s", key.c_str(), err.c_str());
    const json::Value &g = *kv.second.get("grid");
    CHECK(vi.gh == static_cast<int>(g.arr[1].num) && vi.gw == static_cast<int>(g.arr[2].num), "%s: grid %dx%d", key.c_str(), vi.gh, vi.gw);
    // the resized pixels, rebuilt from the patches (frame 0) and compared as 8-bit values
    const int W = vi.width, H = vi.height;
    if (want.size() != static_cast<size_t>(W) * H * 3) {
      CHECK(false, "%s: golden size", key.c_str());
      continue;
    }
    size_t bad = 0, bad_bits = 0, bad_dup = 0;
    int maxd = 0;
    const int pd = vc.patch_dim();
    int p = 0;
    for (int bh = 0; bh < vi.gh / 2; ++bh)
      for (int bw = 0; bw < vi.gw / 2; ++bw)
        for (int i = 0; i < 2; ++i)
          for (int j = 0; j < 2; ++j, ++p)
            for (int c = 0; c < 3; ++c)
              for (int y = 0; y < 16; ++y)
                for (int x = 0; x < 16; ++x) {
                  const int r = (bh * 2 + i) * 16 + y, col = (bw * 2 + j) * 16 + x;
                  const int g8 = static_cast<uint8_t>(want[(static_cast<size_t>(r) * W + col) * 3 + c]);
                  const uint16_t got = vi.patches[static_cast<size_t>(p) * pd + ((c * 2 + 0) * 16 + y) * 16 + x];
                  const uint16_t dup = vi.patches[static_cast<size_t>(p) * pd + ((c * 2 + 1) * 16 + y) * 16 + x];
                  const uint16_t exp = xenithium::kernels::bf16_bits((static_cast<float>(g8) - 127.5f) / 127.5f);
                  if (got != exp) {
                    ++bad_bits;
                    const int v8 = static_cast<int>(std::lround(xenithium::kernels::bf16_value(got) * 127.5f + 127.5f));
                    if (v8 != g8) ++bad, maxd = std::max(maxd, std::abs(v8 - g8));
                  }
                  if (dup != got) ++bad_dup;
                }
    std::printf("  %-26s grid %3dx%-3d pixels differing %zu (max %d), bf16 words %zu\n", key.c_str(), vi.gh, vi.gw, bad, maxd, bad_bits);
    CHECK(bad == 0 && bad_bits == 0, "%s: %zu resized samples differ from the reference", key.c_str(), bad);
    CHECK(bad_dup == 0, "%s: temporal frames differ", key.c_str());
    // tables: bilinear weights sum to ~1, indices in range, rope angles of the row / column
    double wmax = 0;
    for (int q = 0; q < vi.patches_n(); ++q) {
      double s = 0;
      for (int k = 0; k < 4; ++k) {
        s += xenithium::kernels::bf16_value(vi.pos_w[static_cast<size_t>(q) * 4 + k]);
        CHECK(vi.pos_idx[static_cast<size_t>(q) * 4 + k] >= 0 && vi.pos_idx[static_cast<size_t>(q) * 4 + k] < vc.num_pos, "pos index");
      }
      wmax = std::max(wmax, std::fabs(s - 1.0));
    }
    CHECK(wmax < 0.02, "%s: bilinear weights sum off by %g", key.c_str(), wmax);
  }
}

// Mrope:row over the reference's get_rope_index golden (text runs and images, separate
// images) and Mrope:pick against apply_interleaved_mrope's selection of every (row, frequency).
void mrope_cases(const std::string &dir) {
  std::string idx_text = read_all(dir + "/index.json"), err;
  if (idx_text.empty()) {
    std::printf("  mrope: no golden in %s (skipped)\n", dir.c_str());
    return;
  }
  json::Value idx;
  CHECK(json::parse(idx_text, idx, &err), "mrope index.json: %s", err.c_str());
  const std::string pos_b = read_all(dir + "/pos.i32"), sel_b = read_all(dir + "/sel.i32");
  const int n = static_cast<int>(idx.get("n")->num), merge = static_cast<int>(idx.get("merge")->num);
  xenithium::model::Mrope mr;
  for (int i = 0; i < 3; ++i) mr.sec[i] = static_cast<int>(idx.get("mrope_section")->arr[static_cast<size_t>(i)].num);
  const int half = mr.sec[0] + mr.sec[1] + mr.sec[2];
  CHECK(pos_b.size() == static_cast<size_t>(3) * n * 4 && sel_b.size() == static_cast<size_t>(n) * half * 4, "mrope golden sizes");
  if (g_failures) return;
  const int32_t *gp = reinterpret_cast<const int32_t *>(pos_b.data()), *gs = reinterpret_cast<const int32_t *>(sel_b.data());
  int64_t delta = 0, P = 0, img_base = 1000000;
  size_t bad = 0, bad_sel = 0, images = 0;
  for (const json::Value &seg : idx.get("layout")->arr) {
    const bool text = seg.arr[0].str == "text";
    xenithium::model::MropeImage im;
    int rows = static_cast<int>(seg.arr[1].num);
    if (!text) {
      im.gh = rows / merge, im.gw = static_cast<int>(seg.arr[2].num) / merge, im.tokens = im.gh * im.gw, im.base = img_base;
      img_base += im.tokens;
      ++images;
      rows = im.tokens;
    }
    for (int k = 0; k < rows; ++k, ++P) {
      int64_t thw[3];
      xenithium::model::Mrope::row(P, delta, text ? nullptr : &im, k, thw);
      for (int a = 0; a < 3; ++a) bad += thw[a] != gp[static_cast<size_t>(a) * n + P];
      for (int i = 0; i < half; ++i) bad_sel += thw[mr.pick(i)] != gs[static_cast<size_t>(P) * half + i];
    }
  }
  CHECK(P == n, "mrope: %lld rows rebuilt of %d", static_cast<long long>(P), n);
  CHECK(bad == 0 && bad_sel == 0, "mrope: %zu positions, %zu frequency picks differ from the reference", bad, bad_sel);
  CHECK(delta == static_cast<int64_t>(idx.get("delta")->num), "mrope: delta %lld vs the reference's %lld", static_cast<long long>(delta),
        static_cast<long long>(idx.get("delta")->num));
  // compose: each frequency's cos / sin from its picked position's 1-D row
  std::vector<uint16_t> table(static_cast<size_t>(200) * 2 * half), row(2 * half);
  for (size_t i = 0; i < table.size(); ++i) table[i] = static_cast<uint16_t>(i * 2654435761u >> 16);
  const int64_t thw[3] = {7, 150, 31};
  mr.compose(table.data(), 2 * half, thw, row.data());
  size_t bad_c = 0;
  for (int i = 0; i < half; ++i)
    bad_c += row[i] != table[static_cast<size_t>(thw[mr.pick(i)]) * 2 * half + i] || row[half + i] != table[static_cast<size_t>(thw[mr.pick(i)]) * 2 * half + half + i];
  CHECK(bad_c == 0, "mrope compose: %zu frequencies off", bad_c);
  // axis_mask (the trained QSA selector's frequencies): pick's choice per frequency, each frequency on one axis. The
  // reference's sections interleave all 32 frequencies; [16, 8, 8] also has t-only frequencies past 3 x 8.
  for (const xenithium::model::Mrope &ms : {mr, xenithium::model::Mrope{{16, 8, 8}}}) {
    const uint32_t masks[3] = {ms.axis_mask(0), ms.axis_mask(1), ms.axis_mask(2)};
    size_t bad_m = 0;
    for (int i = 0; i < xenithium::model::Mrope::kMaskFreqs; ++i)
      for (int a = 0; a < 3; ++a) bad_m += ((masks[a] >> i & 1u) != 0) != (ms.pick(i) == a);
    CHECK(bad_m == 0 && (masks[0] | masks[1] | masks[2]) == ~uint32_t(0) && !(masks[0] & masks[1]) && !(masks[0] & masks[2]) && !(masks[1] & masks[2]),
          "mrope axis_mask [%d, %d, %d]: %zu bits differ from pick (t %08x h %08x w %08x)", ms.sec[0], ms.sec[1], ms.sec[2], bad_m, masks[0], masks[1],
          masks[2]);
  }
  std::printf("  mrope: %d rows (%zu images) == the reference's positions and frequency picks, delta %lld\n", n,
              images, static_cast<long long>(delta));
}

// The image processor on one thread and on several: the same bytes (patches, position entries, angles) and the same
// content key, for an image scaled down, one scaled to multiples of 32 and one already at the tower's size (copied).
// The angles also equal the per-patch formula: fp32 cos / sin of (fp32 row or column x inv_freq).
void threads_cases() {
  const m::VisionConfig vc = qwen_vc();
  u::Workers one(1), several(8);
  struct Case {
    int w, h;
    int64_t cap;
    const char *what;
  };
  const Case cases[] = {{1000, 700, 262144, "scaled down"}, {1000, 700, 16777216, "to multiples of 32"}, {1024, 768, 16777216, "kept"}};
  for (const Case &c : cases) {
    u::Image im;
    im.w = c.w, im.h = c.h;
    im.rgb.resize(static_cast<size_t>(c.w) * c.h * 3);
    uint32_t seed = 777u + static_cast<uint32_t>(c.w + c.h);
    for (size_t i = 0; i < im.rgb.size(); ++i) im.rgb[i] = static_cast<uint8_t>(((seed = seed * 1664525u + 1013904223u) >> 26) + i % 192);
    m::VisionInput a, b;
    std::string err;
    CHECK(m::preprocess(vc, im, c.cap, a, err, one) && m::preprocess(vc, im, c.cap, b, err, several), "%s: %s", c.what, err.c_str());
    const bool same = a.gh == b.gh && a.gw == b.gw && a.patches == b.patches && a.pos_idx == b.pos_idx && a.pos_w == b.pos_w &&
                      a.rope_cos == b.rope_cos && a.rope_sin == b.rope_sin;
    CHECK(same, "%s (%dx%d patches): 8 threads differ from 1", c.what, a.gh, a.gw);
    u::Image scaled[2];
    CHECK(m::resize_image(vc, im, c.cap, scaled[0], err, one), "%s: %s", c.what, err.c_str());
    const std::span<const u::Image> first(scaled, 1);
    const auto key = m::content_hash(first, one);
    CHECK(key == m::content_hash(first, several), "%s: the content key depends on the thread count", c.what);
    // the angles by the per-patch formula, merge order
    const int hd = vc.head_dim(), nf = hd / 4, M = vc.merge;
    std::vector<float> inv(static_cast<size_t>(nf));
    for (int i = 0; i < nf; ++i) inv[static_cast<size_t>(i)] = 1.0f / std::pow(10000.0f, static_cast<float>(2 * i) / static_cast<float>(hd / 2));
    size_t bad_angles = 0;
    int p = 0;
    for (int bh = 0; bh < a.gh / M; ++bh)
      for (int bw = 0; bw < a.gw / M; ++bw)
        for (int i = 0; i < M; ++i)
          for (int j = 0; j < M; ++j, ++p)
            for (int f = 0; f < nf; ++f) {
              const float ar = static_cast<float>(bh * M + i) * inv[static_cast<size_t>(f)], ac = static_cast<float>(bw * M + j) * inv[static_cast<size_t>(f)];
              const size_t o = static_cast<size_t>(p) * (hd / 2);
              bad_angles += a.rope_cos[o + f] != std::cos(ar) || a.rope_sin[o + f] != std::sin(ar) || a.rope_cos[o + nf + f] != std::cos(ac) ||
                            a.rope_sin[o + nf + f] != std::sin(ac);
            }
    CHECK(bad_angles == 0, "%s: %zu angles differ from the per-patch formula", c.what, bad_angles);
    u::Image other;  // the same picture below another size limit: other rows, so another key (a stored chat must not take them)
    CHECK(m::resize_image(vc, im, 131072, other, err, one) && m::content_hash({&other, 1}) != key, "%s: two size limits share a content key", c.what);
    scaled[1] = scaled[0];
    CHECK(m::content_hash(scaled) != key, "%s: a video's two frames share an image's content key", c.what);
    scaled[0].rgb[scaled[0].rgb.size() - 1] ^= 1;
    CHECK(m::content_hash(first) != key, "%s: a changed last value keeps the content key", c.what);
    std::printf("  %-20s %dx%d -> %dx%d patches: 1 thread == 8 threads\n", c.what, c.w, c.h, a.gh, a.gw);
  }
}

// Muse Glimmer 1.5: the sizes of Transformers' image processor (28-pixel cells, 1,337 tokens), and its patch order.
void muse_cases() {
  namespace mg = xenithium::arch::muse_glimmer;
  struct Size {
    int w, h, want_w, want_h;
  };
  for (const Size z : {Size{1280, 800, 1260, 784}, {1600, 1064, 1232, 812}, {1000, 700, 1008, 700}, {2560, 1080, 1568, 644}, {780, 1688, 700, 1484}}) {
    int h = 0, w = 0;
    mg::smart_resize(z.h, z.w, 28, 1337, h, w);
    CHECK(w == z.want_w && h == z.want_h, "muse %dx%d -> %dx%d, the reference has %dx%d", z.w, z.h, w, h, z.want_w, z.want_h);
  }
  const mg::PatchOrder o = mg::patch_order(40, 70, 32);  // windows of 32x32, 32x32, 32x6, 8x32, 8x32, 8x6
  CHECK((o.windows == std::vector<int32_t>{0, 1024, 2048, 2240, 2496, 2752, 2800}), "muse: %zu window marks", o.windows.size());
  CHECK(o.source[32] == 70 && o.source[1024] == 32 && o.slot[70] == 32, "muse: a window's rows follow each other");
}

}  // namespace

int main(int argc, char **argv) {
  resize_cases();
  muse_cases();
  threads_cases();
  const std::string data = XENITHIUM_SOURCE_DIR "/tests/data/vision";
  golden_cases(data, data, "pp.json");
  mrope_cases(data + "/mrope");
  if (argc > 1) golden_cases(std::string(argv[1]) + "/dec", std::string(argv[1]) + "/pp", "u8.json");
  std::printf("%s: %d checks, %d failures\n", g_failures ? "FAIL" : "PASS", g_checks, g_failures);
  return g_failures ? 1 : 0;
}
