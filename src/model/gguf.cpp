// Xenithium · GGUF reader (include/xenithium/model/gguf.hpp): headers, metadata, tensor table, pread.
#include "xenithium/model/gguf.hpp"

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <regex>
#include <stdexcept>

namespace xenithium::model {

namespace {

namespace fs = std::filesystem;

[[noreturn]] void fail(const std::string &path, const std::string &what) {
  throw std::runtime_error("gguf " + path + ": " + what);
}

void pread_all(int fd, void *dst, uint64_t bytes, uint64_t off, const std::string &path) {
  auto *p = static_cast<uint8_t *>(dst);
  while (bytes > 0) {
    const ssize_t r = ::pread(fd, p, std::min<uint64_t>(bytes, 1ull << 30), static_cast<off_t>(off));
    if (r < 0 && errno == EINTR) continue;
    if (r <= 0) fail(path, "read failed at offset " + std::to_string(off) + (r < 0 ? std::string(": ") + std::strerror(errno) : ": end of file"));
    p += r, off += static_cast<uint64_t>(r), bytes -= static_cast<uint64_t>(r);
  }
}

// Sequential reads of a header through a 1 MiB buffer; hashes every byte it passes (FNV-1a 64).
class HeaderReader {
 public:
  HeaderReader(int fd, uint64_t file_bytes, const std::string &path) : fd_(fd), size_(file_bytes), path_(path) {}

  void bytes(void *dst, uint64_t n) {
    auto *p = static_cast<uint8_t *>(dst);
    while (n > 0) {
      if (pos_ == end_) fill();
      const uint64_t k = std::min<uint64_t>(n, end_ - pos_);
      std::memcpy(p, buf_.data() + (pos_ - base_), k);
      pos_ += k, p += k, n -= k;
    }
  }
  template <class T> T get() {
    T v;
    bytes(&v, sizeof v);
    return v;
  }
  std::string str() {
    const uint64_t n = get<uint64_t>();
    if (n > (1ull << 30)) fail(path_, "string length " + std::to_string(n) + " at offset " + std::to_string(pos_));
    std::string s(n, '\0');
    bytes(s.data(), n);
    return s;
  }
  uint64_t pos() const { return pos_; }

 private:
  void fill() {
    if (pos_ >= size_) fail(path_, "header runs past the end of the file");
    base_ = pos_;
    const uint64_t n = std::min<uint64_t>(buf_.size(), size_ - pos_);
    pread_all(fd_, buf_.data(), n, pos_, path_);
    end_ = pos_ + n;
  }
  int fd_;
  uint64_t size_;
  std::string path_;
  std::vector<uint8_t> buf_ = std::vector<uint8_t>(1 << 20);
  uint64_t base_ = 0, pos_ = 0, end_ = 0;
};

GgufValue read_scalar(HeaderReader &r, GgufValue::Kind k, const std::string &path) {
  GgufValue v;
  v.kind = k;
  switch (k) {
    case GgufValue::u8: v.i = r.get<uint8_t>(); break;
    case GgufValue::i8: v.i = r.get<int8_t>(); break;
    case GgufValue::u16: v.i = r.get<uint16_t>(); break;
    case GgufValue::i16: v.i = r.get<int16_t>(); break;
    case GgufValue::u32: v.i = r.get<uint32_t>(); break;
    case GgufValue::i32: v.i = r.get<int32_t>(); break;
    case GgufValue::u64: v.i = static_cast<int64_t>(r.get<uint64_t>()); break;
    case GgufValue::i64: v.i = r.get<int64_t>(); break;
    case GgufValue::boolean: v.i = r.get<uint8_t>() != 0; break;
    case GgufValue::f32: v.f = r.get<float>(); return v;
    case GgufValue::f64: v.f = r.get<double>(); return v;
    case GgufValue::string: v.s = r.str(); return v;
    default: fail(path, "metadata value type " + std::to_string(static_cast<uint32_t>(k)));
  }
  v.f = static_cast<double>(v.i);
  return v;
}

GgufValue read_value(HeaderReader &r, const std::string &path) {
  const auto k = static_cast<GgufValue::Kind>(r.get<uint32_t>());
  if (k != GgufValue::array) return read_scalar(r, k, path);
  GgufValue v;
  v.kind = GgufValue::array;
  v.arr_type = static_cast<GgufValue::Kind>(r.get<uint32_t>());
  const uint64_t n = r.get<uint64_t>();
  if (v.arr_type == GgufValue::array) fail(path, "nested metadata arrays are not supported");
  if (v.arr_type == GgufValue::string) v.strs.reserve(n);
  for (uint64_t i = 0; i < n; ++i) {
    GgufValue e = read_scalar(r, v.arr_type, path);
    if (v.arr_type == GgufValue::string) v.strs.push_back(std::move(e.s));
    else if (v.arr_type == GgufValue::f32 || v.arr_type == GgufValue::f64) v.nums.push_back(e.f);
    else v.ints.push_back(e.i);
  }
  return v;
}

// The shard paths of `path` (see GgufModel::open), in shard order.
std::vector<std::string> shard_paths(const std::string &path) {
  std::string first = path;
  if (fs::is_directory(path)) {
    std::vector<std::string> g;
    for (const auto &e : fs::directory_iterator(path))
      if (e.is_regular_file() && e.path().extension() == ".gguf") g.push_back(fs::absolute(e.path()).string());
    if (g.empty()) fail(path, "no .gguf file in the directory");
    std::sort(g.begin(), g.end());
    first = g[0];
  }
  first = fs::absolute(first).string();
  static const std::regex split(R"((.*)-(\d{5})-of-(\d{5})\.gguf)");
  std::smatch m;
  if (!std::regex_match(first, m, split)) return {first};
  const int n = std::stoi(m[3].str());
  std::vector<std::string> out;
  for (int k = 1; k <= n; ++k) {
    char tail[32];
    std::snprintf(tail, sizeof tail, "-%05d-of-%05d.gguf", k, n);
    out.push_back(m[1].str() + tail);
    if (!fs::exists(out.back())) fail(out.back(), "shard missing");
  }
  return out;
}

}  // namespace

const char *ggml_type_name(GgmlType t) {
  switch (t) {
    case GgmlType::f32: return "f32";
    case GgmlType::f16: return "f16";
    case GgmlType::q4_0: return "q4_0";
    case GgmlType::q4_1: return "q4_1";
    case GgmlType::q5_0: return "q5_0";
    case GgmlType::q5_1: return "q5_1";
    case GgmlType::q8_0: return "q8_0";
    case GgmlType::q8_1: return "q8_1";
    case GgmlType::q2_k: return "q2_k";
    case GgmlType::q3_k: return "q3_k";
    case GgmlType::q4_k: return "q4_k";
    case GgmlType::q5_k: return "q5_k";
    case GgmlType::q6_k: return "q6_k";
    case GgmlType::q8_k: return "q8_k";
    case GgmlType::iq2_xxs: return "iq2_xxs";
    case GgmlType::iq2_xs: return "iq2_xs";
    case GgmlType::iq3_xxs: return "iq3_xxs";
    case GgmlType::iq1_s: return "iq1_s";
    case GgmlType::iq4_nl: return "iq4_nl";
    case GgmlType::iq3_s: return "iq3_s";
    case GgmlType::iq2_s: return "iq2_s";
    case GgmlType::iq4_xs: return "iq4_xs";
    case GgmlType::i8: return "i8";
    case GgmlType::i16: return "i16";
    case GgmlType::i32: return "i32";
    case GgmlType::i64: return "i64";
    case GgmlType::f64: return "f64";
    case GgmlType::iq1_m: return "iq1_m";
    case GgmlType::bf16: return "bf16";
    case GgmlType::mxfp4: return "mxfp4";
    case GgmlType::mxfp8: return "mxfp8";
  }
  return "?";
}

int ggml_block_elems(GgmlType t) {
  switch (t) {
    case GgmlType::f32: case GgmlType::f16: case GgmlType::bf16: case GgmlType::i8: case GgmlType::i16:
    case GgmlType::i32: case GgmlType::i64: case GgmlType::f64: return 1;
    case GgmlType::q4_0: case GgmlType::q4_1: case GgmlType::q5_0: case GgmlType::q5_1: case GgmlType::q8_0:
    case GgmlType::q8_1: case GgmlType::iq4_nl: return 32;
    case GgmlType::mxfp4: case GgmlType::mxfp8: return 32;
    case GgmlType::q2_k: case GgmlType::q3_k: case GgmlType::q4_k: case GgmlType::q5_k: case GgmlType::q6_k:
    case GgmlType::q8_k: case GgmlType::iq2_xxs: case GgmlType::iq2_xs: case GgmlType::iq3_xxs: case GgmlType::iq1_s:
    case GgmlType::iq3_s: case GgmlType::iq2_s: case GgmlType::iq4_xs: case GgmlType::iq1_m: return 256;
  }
  return 0;
}

int ggml_block_bytes(GgmlType t) {
  switch (t) {
    case GgmlType::f32: return 4;
    case GgmlType::f16: return 2;
    case GgmlType::bf16: return 2;
    case GgmlType::mxfp4: return 17;
    case GgmlType::mxfp8: return 33;
    case GgmlType::i8: return 1;
    case GgmlType::i16: return 2;
    case GgmlType::i32: return 4;
    case GgmlType::i64: return 8;
    case GgmlType::f64: return 8;
    case GgmlType::q4_0: return 18;
    case GgmlType::q4_1: return 20;
    case GgmlType::q5_0: return 22;
    case GgmlType::q5_1: return 24;
    case GgmlType::q8_0: return 34;
    case GgmlType::q8_1: return 36;
    case GgmlType::iq4_nl: return 18;
    case GgmlType::q2_k: return 84;
    case GgmlType::q3_k: return 110;
    case GgmlType::q4_k: return 144;
    case GgmlType::q5_k: return 176;
    case GgmlType::q6_k: return 210;
    case GgmlType::q8_k: return 292;
    case GgmlType::iq2_xxs: return 66;
    case GgmlType::iq2_xs: return 74;
    case GgmlType::iq3_xxs: return 98;
    case GgmlType::iq1_s: return 50;
    case GgmlType::iq3_s: return 110;
    case GgmlType::iq2_s: return 82;
    case GgmlType::iq4_xs: return 136;
    case GgmlType::iq1_m: return 56;
  }
  return 0;
}

uint64_t ggml_row_bytes(GgmlType t, int64_t n) {
  const int be = ggml_block_elems(t);
  if (be == 0 || n % be != 0) throw std::runtime_error(std::string("ggml_row_bytes: ") + ggml_type_name(t) + " row of " + std::to_string(n));
  return static_cast<uint64_t>(n / be) * static_cast<uint64_t>(ggml_block_bytes(t));
}

GgufModel GgufModel::open(const std::string &path) {
  GgufModel g;
  const std::vector<std::string> paths = shard_paths(path);
  for (size_t si = 0; si < paths.size(); ++si) {
    const std::string &p = paths[si];
    const int fd = ::open(p.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) fail(p, std::string("open: ") + std::strerror(errno));
    g.fds_.push_back(fd);
    struct stat st {};
    if (::fstat(fd, &st) != 0) fail(p, "fstat failed");
    GgufShard sh;
    sh.path = p;
    sh.file_bytes = static_cast<uint64_t>(st.st_size);
    sh.mtime = static_cast<int64_t>(st.st_mtime);

    HeaderReader r(fd, sh.file_bytes, p);
    if (r.get<uint32_t>() != 0x46554747u) fail(p, "not a GGUF file (magic)");
    const uint32_t version = r.get<uint32_t>();
    if (version != 3 && version != 2) fail(p, "GGUF version " + std::to_string(version) + " (expected 2 or 3)");
    const uint64_t n_tensors = r.get<uint64_t>(), n_kv = r.get<uint64_t>();
    uint64_t alignment = 32;
    for (uint64_t i = 0; i < n_kv; ++i) {
      std::string key = r.str();
      GgufValue v = read_value(r, p);
      if (key == "general.alignment") {
        if (v.kind != GgufValue::u32 || v.i <= 0 || (v.i & (v.i - 1)) != 0) fail(p, "general.alignment must be a u32 power of two");
        alignment = static_cast<uint64_t>(v.i);
      }
      if (si == 0) {
        g.kv_index_[key] = static_cast<uint32_t>(g.kv_.size());
        g.kv_.emplace_back(std::move(key), std::move(v));
      }
    }
    const size_t first = g.tensors_.size();
    for (uint64_t i = 0; i < n_tensors; ++i) {
      GgufTensor t;
      t.name = r.str();
      const uint32_t nd = r.get<uint32_t>();
      if (nd == 0 || nd > 4) fail(p, t.name + ": " + std::to_string(nd) + " dims");
      // as ggml checks: dims >= 1, a whole number of blocks per row, no overflow, an aligned offset
      uint64_t numel = 1;
      for (uint32_t d = 0; d < nd; ++d) {
        const uint64_t n = r.get<uint64_t>();
        if (n == 0 || n > static_cast<uint64_t>(INT64_MAX) || numel > static_cast<uint64_t>(INT64_MAX) / n) fail(p, t.name + ": bad dims");
        numel *= n;
        t.dims.push_back(static_cast<int64_t>(n));
      }
      t.type = static_cast<GgmlType>(r.get<uint32_t>());
      t.offset = r.get<uint64_t>();  // relative to the data section until fixed below
      t.shard = static_cast<uint32_t>(si);
      if (ggml_block_bytes(t.type) == 0) fail(p, t.name + ": unknown ggml type " + std::to_string(static_cast<uint32_t>(t.type)));
      if (t.dims[0] % ggml_block_elems(t.type) != 0) fail(p, t.name + ": a row is not a whole number of blocks");
      if (t.offset % alignment != 0) fail(p, t.name + ": unaligned data offset");
      const uint64_t blocks = numel / static_cast<uint64_t>(ggml_block_elems(t.type)), bb = ggml_block_bytes(t.type);
      if (blocks > UINT64_MAX / bb) fail(p, t.name + ": bad dims");
      t.bytes = blocks * bb;
      g.tensors_.push_back(std::move(t));
    }
    sh.data_offset = (r.pos() + alignment - 1) / alignment * alignment;
    // The hash covers the header bytes [0, data_offset): read them again in one pass.
    {
      std::vector<uint8_t> buf(1 << 20);
      uint64_t h = 1469598103934665603ull;
      const uint64_t hash_end = std::min(sh.data_offset, sh.file_bytes);
      for (uint64_t off = 0; off < hash_end; off += buf.size()) {
        const uint64_t n = std::min<uint64_t>(buf.size(), hash_end - off);
        pread_all(fd, buf.data(), n, off, p);
        for (uint64_t k = 0; k < n; ++k) h = (h ^ buf[k]) * 1099511628211ull;
      }
      sh.header_hash = h;
    }
    for (size_t i = first; i < g.tensors_.size(); ++i) {
      GgufTensor &t = g.tensors_[i];
      if (sh.data_offset > sh.file_bytes || t.offset > sh.file_bytes - sh.data_offset) fail(p, t.name + ": data runs past the end of the file");
      t.offset += sh.data_offset;
      if (t.bytes > sh.file_bytes - t.offset) fail(p, t.name + ": data runs past the end of the file");
      if (!g.by_name_.emplace(t.name, static_cast<uint32_t>(i)).second) fail(p, t.name + ": duplicate tensor name");
    }
    sh.tensors = g.tensors_.size() - first;
    g.shards_.push_back(std::move(sh));
  }
  const GgufValue *count = g.get("split.tensors.count");
  if (count && static_cast<size_t>(count->i) != g.tensors_.size())
    fail(path, "split.tensors.count " + std::to_string(count->i) + " but " + std::to_string(g.tensors_.size()) + " tensors read");
  return g;
}

GgufModel::GgufModel(GgufModel &&o) noexcept { *this = std::move(o); }

GgufModel &GgufModel::operator=(GgufModel &&o) noexcept {
  if (this != &o) {
    for (const int fd : fds_) ::close(fd);
    shards_ = std::move(o.shards_);
    fds_ = std::move(o.fds_);
    tensors_ = std::move(o.tensors_);
    kv_ = std::move(o.kv_);
    by_name_ = std::move(o.by_name_);
    kv_index_ = std::move(o.kv_index_);
    o.fds_.clear();
  }
  return *this;
}

GgufModel::~GgufModel() {
  for (const int fd : fds_) ::close(fd);
}

const GgufTensor *GgufModel::find(std::string_view name) const {
  const auto it = by_name_.find(std::string(name));
  return it == by_name_.end() ? nullptr : &tensors_[it->second];
}

const GgufTensor &GgufModel::at(std::string_view name) const {
  const GgufTensor *t = find(name);
  if (!t) throw std::runtime_error("gguf: no tensor " + std::string(name));
  return *t;
}

const GgufValue *GgufModel::get(std::string_view key) const {
  const auto it = kv_index_.find(std::string(key));
  return it == kv_index_.end() ? nullptr : &kv_[it->second].second;
}

namespace {

bool is_int_kind(GgufValue::Kind k) {
  return k == GgufValue::u8 || k == GgufValue::i8 || k == GgufValue::u16 || k == GgufValue::i16 || k == GgufValue::u32 ||
         k == GgufValue::i32 || k == GgufValue::u64 || k == GgufValue::i64 || k == GgufValue::boolean;
}

const GgufValue &need(const GgufModel &g, std::string_view key, bool ok_kind(const GgufValue &), const char *what) {
  const GgufValue *v = g.get(key);
  if (!v) throw std::runtime_error("gguf: no metadata key " + std::string(key));
  if (!ok_kind(*v)) throw std::runtime_error("gguf: metadata " + std::string(key) + " is not " + what);
  return *v;
}

}  // namespace

int64_t GgufModel::get_int(std::string_view key) const {
  return need(*this, key, [](const GgufValue &v) { return is_int_kind(v.kind); }, "an integer").i;
}

double GgufModel::get_num(std::string_view key) const {
  return need(*this, key, [](const GgufValue &v) { return is_int_kind(v.kind) || v.kind == GgufValue::f32 || v.kind == GgufValue::f64; }, "a number").f;
}

const std::string &GgufModel::get_str(std::string_view key) const {
  return need(*this, key, [](const GgufValue &v) { return v.kind == GgufValue::string; }, "a string").s;
}

const std::vector<std::string> &GgufModel::get_strs(std::string_view key) const {
  return need(*this, key, [](const GgufValue &v) { return v.kind == GgufValue::array && v.arr_type == GgufValue::string; }, "a string array").strs;
}

const std::vector<int64_t> &GgufModel::get_ints(std::string_view key) const {
  return need(*this, key, [](const GgufValue &v) { return v.kind == GgufValue::array && is_int_kind(v.arr_type); }, "an integer array").ints;
}

const std::vector<double> &GgufModel::get_nums(std::string_view key) const {
  return need(*this, key, [](const GgufValue &v) { return v.kind == GgufValue::array && (v.arr_type == GgufValue::f32 || v.arr_type == GgufValue::f64); }, "a float array").nums;
}

int64_t GgufModel::get_int(std::string_view key, int64_t dflt) const { return get(key) ? get_int(key) : dflt; }
double GgufModel::get_num(std::string_view key, double dflt) const { return get(key) ? get_num(key) : dflt; }

void GgufModel::read(const GgufTensor &t, uint64_t off, uint64_t bytes, void *dst) const {
  if (off + bytes > t.bytes) throw std::runtime_error("gguf: read past the end of " + t.name);
  pread_all(fds_[t.shard], dst, bytes, t.offset + off, shards_[t.shard].path);
}

void GgufModel::read_rows_f32(const GgufTensor &t, int64_t r0, int64_t n, float *dst) const {
  if (r0 < 0 || r0 + n > t.rows()) throw std::runtime_error("gguf: rows out of range in " + t.name);
  const uint64_t rb = t.row_bytes();
  const int64_t k = t.row_elems();
  if (t.type == GgmlType::f32) {
    read(t, static_cast<uint64_t>(r0) * rb, static_cast<uint64_t>(n) * rb, dst);
    return;
  }
  std::vector<uint8_t> raw(static_cast<size_t>(n) * rb);
  read(t, static_cast<uint64_t>(r0) * rb, raw.size(), raw.data());
  for (int64_t r = 0; r < n; ++r) gguf_dequant_row(t.type, raw.data() + static_cast<size_t>(r) * rb, dst + r * k, k);
}

}  // namespace xenithium::model
