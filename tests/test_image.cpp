// Gate for the image input (xenithium/util/image.hpp): base64 / data URLs, and the PNG / JPEG decoders against the
// golden decoded pixels (tests/data/vision/: each file's RGB after the EXIF / transparency rules) on one thread and on
// several, and every PNG row filter on hand-written files. Every case must be pixel-exact.
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "xenithium/util/image.hpp"
#include "xenithium/util/json.hpp"

namespace {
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

void base64_cases() {
  std::string out, err;
  CHECK(u::base64_decode("aGVsbG8=", out) && out == "hello", "base64 hello");
  CHECK(u::base64_decode("aGVsbG8h", out) && out == "hello!", "base64 hello!");
  CHECK(u::base64_decode("aGk=", out) && out == "hi", "base64 hi");
  CHECK(u::base64_decode("", out) && out.empty(), "base64 empty");
  CHECK(!u::base64_decode("aGk", out), "base64 short quantum");
  CHECK(!u::base64_decode("aG=k", out), "base64 data after pad");
  CHECK(!u::base64_decode("aGk=\n", out), "base64 whitespace is invalid (strict)");
  for (int n = 0; n < 40; ++n) {
    std::string s;
    for (int i = 0; i < n; ++i) s += static_cast<char>((i * 37 + n) & 255);
    CHECK(u::base64_decode(u::base64_encode(s), out) && out == s, "base64 round trip %d", n);
  }
  CHECK(u::parse_data_url("data:image/png;base64,aGk=", out, err) && out == "hi", "data url");
  CHECK(!u::parse_data_url("https://x/y.png", out, err) && err.find("data:") != std::string::npos, "http url refused");
  CHECK(!u::parse_data_url("data:image/png,abc", out, err), "non-base64 data url refused");
  u::Image im;
  CHECK(!u::decode_image(reinterpret_cast<const uint8_t *>("GIF89a...."), 10, im, err), "gif refused");
}

// EXIF (a TIFF header and its first IFD), whose offsets come from the file: an IFD offset near 2^32 must not wrap the
// bounds check into a read 4 GiB past the buffer.
void exif_cases() {
  const uint8_t tag_6[] = {'I', 'I', 42, 0, 8, 0, 0, 0,        // little-endian TIFF, first IFD at 8
                           1, 0,                               // one entry
                           0x12, 0x01, 3, 0, 1, 0, 0, 0, 6, 0, 0, 0};  // Orientation, SHORT, count 1, value 6
  CHECK(u::exif_orientation(tag_6, sizeof tag_6) == 6, "exif: orientation 6 read");
  const uint8_t ifd_past_end[] = {'I', 'I', 42, 0, 7, 0, 0, 0};
  CHECK(u::exif_orientation(ifd_past_end, sizeof ifd_past_end) == 1, "exif: IFD offset one byte short of its count");
  for (const uint8_t last : {uint8_t{0xFE}, uint8_t{0xFF}}) {
    const uint8_t wrapping[] = {'I', 'I', 42, 0, last, 0xFF, 0xFF, 0xFF};
    CHECK(u::exif_orientation(wrapping, sizeof wrapping) == 1, "exif: IFD offset 0xFFFFFF%02X ignored", last);
  }
}

// Deflate bits: header fields go least significant bit first, Huffman codes most significant bit first (RFC 1951 3.1.1).
struct DeflateWriter {
  std::vector<uint8_t> bytes{0x78, 0x01};  // zlib header: deflate, 32 KiB window, no dictionary, check bits
  int used = 8;                             // bits used in the last byte
  void bit(int b) {
    if (used == 8) bytes.push_back(0), used = 0;
    bytes.back() = static_cast<uint8_t>(bytes.back() | (b & 1) << used++);
  }
  void field(uint32_t v, int n) {
    for (int i = 0; i < n; ++i) bit(static_cast<int>(v >> i));
  }
  void code(uint32_t c, int n) {
    for (int i = n - 1; i >= 0; --i) bit(static_cast<int>(c >> i));
  }
  // Fixed-Huffman codes (RFC 1951 3.2.6) for the few symbols the cases use.
  void literal(uint8_t v) { code(0x30u + v, 8); }       // literals 0-143: 8 bits from 00110000
  void match_258_at_distance_1() {
    code(0xC0u + (285 - 280), 8);                       // length symbol 285 = 258 bytes, no extra bits
    code(0, 5);                                         // distance symbol 0 = 1 byte back
  }
  void end_of_block() { code(0, 7); }                   // symbol 256
};

// One fixed-Huffman block: a literal, then `matches` copies of 258 bytes. Inflates to 1 + 258 x matches bytes.
std::vector<uint8_t> long_match_stream(int matches) {
  DeflateWriter w;
  w.field(1, 1);  // final block
  w.field(1, 2);  // fixed Huffman codes
  w.literal(7);
  for (int i = 0; i < matches; ++i) w.match_258_at_distance_1();
  w.end_of_block();
  return w.bytes;
}

// The inflate output cap holds inside a block: one block may be the whole stream, and deflate expands about 1,000 : 1.
// zlib_inflate tolerates one byte past the expected size and refuses a second.
void inflate_cap_cases() {
  std::vector<uint8_t> out;
  std::string err;
  const auto exact = long_match_stream(4);
  constexpr size_t kExactBytes = 1 + 258 * 4;
  CHECK(u::zlib_inflate(exact.data(), exact.size(), out, kExactBytes, err) && out.size() == kExactBytes,
        "inflate: a stream of exactly the expected size passes (%s)", err.c_str());
  CHECK(u::zlib_inflate(exact.data(), exact.size(), out, kExactBytes - 1, err), "inflate: one byte over is tolerated");
  CHECK(!u::zlib_inflate(exact.data(), exact.size(), out, kExactBytes - 2, err), "inflate: two bytes over are refused");

  constexpr int kBombMatches = 200000;  // ~51.6 MB of output from ~325 KB of stream (13 bits per match)
  constexpr size_t kBombExpectBytes = 100;
  const auto bomb = long_match_stream(kBombMatches);
  err.clear();
  CHECK(!u::zlib_inflate(bomb.data(), bomb.size(), out, kBombExpectBytes, err), "inflate: bomb refused");
  CHECK(err.find("larger than its header says") != std::string::npos, "inflate: bomb error names the size: %s", err.c_str());
  CHECK(out.size() <= kBombExpectBytes + 1, "inflate: bomb stopped at the cap, not after the block (%zu bytes out)",
        out.size());
}

// A JPEG written by hand: SOI, one quantiser table of ones, a frame of one gray component, one-symbol Huffman tables,
// then the scans a case wants (their entropy data may be empty: the reader then decodes zeros).
struct JpegWriter {
  std::vector<uint8_t> bytes{0xFF, 0xD8};
  void segment(uint8_t marker, const std::vector<uint8_t> &body) {
    bytes.insert(bytes.end(), {0xFF, marker, static_cast<uint8_t>((body.size() + 2) >> 8), static_cast<uint8_t>(body.size() + 2)});
    bytes.insert(bytes.end(), body.begin(), body.end());
  }
  void quantiser() {
    std::vector<uint8_t> b{0x00};
    b.resize(65, 1);
    segment(0xDB, b);
  }
  void frame(uint8_t sof, int w, int h) {
    segment(sof, {8, static_cast<uint8_t>(h >> 8), static_cast<uint8_t>(h), static_cast<uint8_t>(w >> 8), static_cast<uint8_t>(w), 1, 1, 0x11, 0});
  }
  // a table whose one code ("0", one bit) decodes to `symbol`: class 0 DC, 1 AC
  void table(int cls, uint8_t symbol) {
    std::vector<uint8_t> b{static_cast<uint8_t>(cls << 4), 1};
    b.resize(17, 0);
    b.push_back(symbol);
    segment(0xC4, b);
  }
  void scan(int ss, int se, const std::vector<uint8_t> &data = {}) {
    segment(0xDA, {1, 1, 0x00, static_cast<uint8_t>(ss), static_cast<uint8_t>(se), 0x00});
    bytes.insert(bytes.end(), data.begin(), data.end());
  }
  std::vector<uint8_t> end() {
    bytes.insert(bytes.end(), {0xFF, 0xD9});
    return bytes;
  }
};

// The decode work a JPEG may buy: the pixel cap (8192 x 8192) refused from the frame header, before any allocation;
// at most 64 passes of scans over the frame's blocks (a scan without data still costs a pass); a DC difference
// category past 16 (which would shift by more than an int holds) refused.
void jpeg_work_cases() {
  std::string err;
  u::RawImage raw;
  auto frame_only = [](int w, int h) {
    JpegWriter j;
    j.quantiser();
    j.frame(0xC0, w, h);
    return j.end();
  };
  const auto edge = frame_only(8192, 8192), past = frame_only(8193, 8192);
  CHECK(u::decode_jpeg(edge.data(), edge.size(), raw, err) && raw.w == 8192, "jpeg: 8192 x 8192 decodes (%s)", err.c_str());
  CHECK(!u::decode_jpeg(past.data(), past.size(), raw, err) && err.find("image too large") != std::string::npos, "jpeg: 8193 x 8192 refused: %s",
        err.c_str());
  auto progressive = [](int scans) {
    JpegWriter j;
    j.quantiser();
    j.frame(0xC2, 1024, 1024);
    j.table(0, 0);
    for (int i = 0; i < scans; ++i) j.scan(0, 0);
    return j.end();
  };
  const auto most = progressive(64), over = progressive(65);
  CHECK(u::decode_jpeg(most.data(), most.size(), raw, err), "jpeg: 64 scans over every block decode (%s)", err.c_str());
  CHECK(!u::decode_jpeg(over.data(), over.size(), raw, err) && err.find("more scans") != std::string::npos, "jpeg: a 65th pass refused: %s", err.c_str());
  JpegWriter j;
  j.quantiser();
  j.frame(0xC0, 8, 8);
  j.table(0, 32);  // DC category 32
  j.table(1, 0x00);  // AC end of block
  j.scan(0, 63, {0x00, 0x00, 0x00, 0x00, 0x00, 0x00});
  const auto bad_dc = j.end();
  CHECK(!u::decode_jpeg(bad_dc.data(), bad_dc.size(), raw, err) && err.find("DC") != std::string::npos, "jpeg: a DC category of 32 refused: %s",
        err.c_str());
}

void golden_cases(const std::string &dir) {
  const std::string idx_text = read_all(dir + "/index.json");
  if (idx_text.empty()) {
    std::printf("[SKIP] no goldens in %s\n", dir.c_str());
    return;
  }
  json::Value idx;
  std::string err;
  CHECK(json::parse(idx_text, idx, &err), "index.json: %s", err.c_str());
  u::Workers one(1), several(8);  // the pixels must not depend on how the rows are split
  for (const auto &kv : idx.obj)
    for (u::Workers *workers : {&one, &several}) {
      const std::string &name = kv.first;
      const std::string file = read_all(dir + "/" + *kv.second.get_string("path"));
      const std::string want = read_all(dir + "/" + name + ".rgb");
      if (file.empty() || want.empty()) {
        std::printf("[SKIP] %s: missing files\n", name.c_str());
        continue;
      }
      u::Image im;
      std::string e;
      const bool ok = u::decode_image(reinterpret_cast<const uint8_t *>(file.data()), file.size(), im, e, *workers);
      CHECK(ok, "%s (%d threads): decode failed: %s", name.c_str(), workers->threads(), e.c_str());
      if (!ok) continue;
      const int w = static_cast<int>(kv.second.get("w")->num), h = static_cast<int>(kv.second.get("h")->num);
      CHECK(im.w == w && im.h == h, "%s: size %dx%d, want %dx%d", name.c_str(), im.w, im.h, w, h);
      if (im.w != w || im.h != h || want.size() != im.rgb.size()) continue;
      size_t diff = 0;
      int maxd = 0;
      for (size_t i = 0; i < want.size(); ++i) {
        const int d = std::abs(static_cast<int>(static_cast<uint8_t>(want[i])) - im.rgb[i]);
        if (d) ++diff, maxd = std::max(maxd, d);
      }
      std::printf("  %-20s %5dx%-5d %d threads: differing samples %zu of %zu (max %d)\n", name.c_str(), w, h, workers->threads(), diff, want.size(),
                  maxd);
      CHECK(diff == 0, "%s (%d threads): %zu samples differ from the reference (max %d)", name.c_str(), workers->threads(), diff, maxd);
    }
}

// A PNG written by hand: IHDR, a PLTE when given, the filtered rows in stored (uncompressed) deflate blocks, IEND.
// The decoder checks no CRC or Adler sum, so those are left 0.
std::vector<uint8_t> png_file(int w, int h, int ct, int depth, const std::vector<uint8_t> &filtered, const std::vector<uint8_t> &plte) {
  std::vector<uint8_t> f{0x89, 'P', 'N', 'G', '\r', '\n', 0x1a, '\n'};
  const auto be32 = [](std::vector<uint8_t> &v, uint32_t x) {
    for (int s = 24; s >= 0; s -= 8) v.push_back(static_cast<uint8_t>(x >> s));
  };
  const auto chunk = [&](const char *type, const std::vector<uint8_t> &body) {
    be32(f, static_cast<uint32_t>(body.size()));
    f.insert(f.end(), type, type + 4);
    f.insert(f.end(), body.begin(), body.end());
    be32(f, 0);
  };
  std::vector<uint8_t> ihdr;
  be32(ihdr, static_cast<uint32_t>(w)), be32(ihdr, static_cast<uint32_t>(h));
  ihdr.insert(ihdr.end(), {static_cast<uint8_t>(depth), static_cast<uint8_t>(ct), 0, 0, 0});
  chunk("IHDR", ihdr);
  if (!plte.empty()) chunk("PLTE", plte);
  constexpr size_t kStoredMax = 65535;  // a stored block's LEN is 16 bits
  std::vector<uint8_t> z{0x78, 0x01};
  for (size_t at = 0; at < filtered.size(); at += kStoredMax) {
    const size_t len = std::min(kStoredMax, filtered.size() - at);
    z.push_back(at + len == filtered.size() ? 1 : 0);  // BFINAL, BTYPE 00, then byte-aligned
    z.insert(z.end(), {static_cast<uint8_t>(len), static_cast<uint8_t>(len >> 8), static_cast<uint8_t>(~len), static_cast<uint8_t>(~len >> 8)});
    z.insert(z.end(), filtered.begin() + static_cast<std::ptrdiff_t>(at), filtered.begin() + static_cast<std::ptrdiff_t>(at + len));
  }
  z.insert(z.end(), {0, 0, 0, 0});
  chunk("IDAT", z);
  chunk("IEND", {});
  return f;
}

// The PNG row filters as the format defines them (the encoder's side): filter type y % 5 for row y.
std::vector<uint8_t> filter_rows(const std::vector<uint8_t> &raw, int h, size_t stride, int bpp) {
  std::vector<uint8_t> out;
  const std::vector<uint8_t> zero(stride, 0);
  for (int y = 0; y < h; ++y) {
    const uint8_t *row = raw.data() + static_cast<size_t>(y) * stride, *prev = y ? row - stride : zero.data();
    const int f = y % 5;
    out.push_back(static_cast<uint8_t>(f));
    for (size_t i = 0; i < stride; ++i) {
      const int a = i >= static_cast<size_t>(bpp) ? row[i - bpp] : 0, b = prev[i], c = i >= static_cast<size_t>(bpp) ? prev[i - bpp] : 0;
      const int p = a + b - c, pa = std::abs(p - a), pb = std::abs(p - b), pc = std::abs(p - c);
      const int paeth = pa <= pb && pa <= pc ? a : pb <= pc ? b : c;
      const int pred[5] = {0, a, b, (a + b) >> 1, paeth};
      out.push_back(static_cast<uint8_t>(row[i] - pred[f]));
    }
  }
  return out;
}

// Every row filter at every bytes-per-pixel the formats give (1 to 8), against the samples written; and the same
// pixels from one thread and from several. 203 rows: the sample expansion and RGB conversion split into ranges.
void png_filter_cases() {
  struct Form {
    const char *name;
    int ct, depth, samples, channels;  // channels: RawImage's output
  };
  const Form forms[] = {{"gray8", 0, 8, 1, 1}, {"rgb8", 2, 8, 3, 3}, {"rgba8", 6, 8, 4, 4}, {"gray-alpha16", 4, 16, 2, 2},
                        {"rgb16", 2, 16, 3, 3}, {"palette8", 3, 8, 1, 3}, {"gray1", 0, 1, 1, 1}};
  constexpr int W = 67, H = 203;
  u::Workers one(1), several(8);
  for (const Form &fm : forms) {
    const int bits_px = fm.samples * fm.depth, bpp = std::max(1, bits_px / 8);
    const size_t stride = (static_cast<size_t>(W) * bits_px + 7) / 8;
    std::vector<uint8_t> raw(stride * H);
    uint32_t seed = 12345u + static_cast<uint32_t>(fm.ct * 31 + fm.depth);
    for (uint8_t &v : raw) v = static_cast<uint8_t>((seed = seed * 1664525u + 1013904223u) >> 24);
    std::vector<uint8_t> plte;
    if (fm.ct == 3)
      for (int i = 0; i < 256 * 3; ++i) plte.push_back(static_cast<uint8_t>(i * 7 + 3));
    const auto file = png_file(W, H, fm.ct, fm.depth, filter_rows(raw, H, stride, bpp), plte);
    std::vector<uint8_t> want(static_cast<size_t>(W) * H * fm.channels);
    for (int y = 0; y < H; ++y)
      for (int x = 0; x < W; ++x) {
        const uint8_t *row = raw.data() + static_cast<size_t>(y) * stride;
        uint8_t *o = want.data() + (static_cast<size_t>(y) * W + x) * fm.channels;
        if (fm.depth == 1) o[0] = static_cast<uint8_t>(((row[x >> 3] >> (7 - (x & 7))) & 1) * 255);
        else if (fm.ct == 3) std::copy_n(plte.data() + static_cast<size_t>(row[x]) * 3, 3, o);
        else
          for (int s = 0; s < fm.samples; ++s) o[s] = row[(static_cast<size_t>(x) * fm.samples + s) * (fm.depth / 8)];  // 16-bit: the high byte
      }
    std::vector<uint8_t> rgb_one;
    for (u::Workers *workers : {&one, &several}) {
      u::RawImage got;
      std::string err;
      const bool ok = u::decode_png(file.data(), file.size(), got, err, *workers);
      CHECK(ok && got.w == W && got.h == H && got.channels == fm.channels, "png %s (%d threads): %s", fm.name, workers->threads(), err.c_str());
      const bool same = ok && std::equal(want.begin(), want.end(), got.px.begin(), got.px.end());
      CHECK(same, "png %s (%d threads): samples differ from those written", fm.name, workers->threads());
      u::Image im;
      CHECK(u::decode_image(file.data(), file.size(), im, err, *workers), "png %s (%d threads) to RGB: %s", fm.name, workers->threads(), err.c_str());
      if (workers == &one) rgb_one.assign(im.rgb.begin(), im.rgb.end());
      else CHECK(std::equal(rgb_one.begin(), rgb_one.end(), im.rgb.begin(), im.rgb.end()), "png %s: RGB from 8 threads differs from 1", fm.name);
    }
  }
}

}  // namespace

int main(int argc, char **argv) {
  base64_cases();
  exif_cases();
  inflate_cap_cases();
  jpeg_work_cases();
  png_filter_cases();
  golden_cases(argc > 1 ? argv[1] : XENITHIUM_SOURCE_DIR "/tests/data/vision");
  std::printf("%s: %d checks, %d failures\n", g_failures ? "FAIL" : "PASS", g_checks, g_failures);
  return g_failures ? 1 : 0;
}
