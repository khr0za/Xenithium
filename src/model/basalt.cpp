// The .basalt container reader (xenithium/model/basalt.hpp).
// Parts derived from Basalt (https://github.com/jesdga95/basalt), MIT License, Copyright (c) 2026 Jesús Gulfo.
#include "xenithium/model/basalt.hpp"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <utility>

namespace xenithium::model {
namespace {

constexpr char kMagic[8] = {'B', 'A', 'S', 'A', 'L', 'T', 'M', 'F'};
constexpr uint32_t kVersion = 2;
constexpr uint64_t kHeader = 64, kEntry = 128, kNameBytes = 64;
constexpr uint64_t kMaxSections = (kBasaltHeaderBytes - kHeader) / kEntry;

uint32_t rd_u32(const uint8_t *p) {
  uint32_t v;
  std::memcpy(&v, p, 4);
  return v;
}
uint64_t rd_u64(const uint8_t *p) {
  uint64_t v;
  std::memcpy(&v, p, 8);
  return v;
}

const json::Value &empty_object() {
  static const json::Value v = json::Value::object();
  return v;
}
const json::Value &null_value() {
  static const json::Value v;
  return v;
}

// A JSON number as a non-negative integer, exact for every u64 (the lexeme, not the double).
bool json_u64(const json::Value *v, uint64_t &out) {
  if (!v || !v->is_number() || !v->is_int() || v->str.empty() || v->str[0] == '-') return false;
  errno = 0;
  char *end = nullptr;
  const unsigned long long x = std::strtoull(v->str.c_str(), &end, 10);
  if (errno || *end) return false;
  out = x;
  return true;
}

// a x b, false on overflow of u64
bool mul_u64(uint64_t a, uint64_t b, uint64_t &out) { return !__builtin_mul_overflow(a, b, &out); }

// Sorts the ranges by start (ties keep their order) and returns the index of the first one that starts inside its
// predecessor, or -1.
template <typename T, typename Start, typename Bytes>
int first_overlap(std::vector<const T *> &v, Start start, Bytes bytes) {
  std::stable_sort(v.begin(), v.end(), [&](const T *x, const T *y) { return start(*x) < start(*y); });
  for (size_t i = 1; i < v.size(); ++i)
    if (start(*v[i]) < start(*v[i - 1]) + bytes(*v[i - 1])) return static_cast<int>(i);
  return -1;
}

}  // namespace

int64_t BasaltTensor::elems() const {
  int64_t n = 1;
  for (const int64_t d : dims) n *= d;
  return n;
}

uint64_t basalt_expert_blob_bytes(int type, int64_t hidden, int64_t inter) {
  if (hidden <= 0 || inter <= 0) return 0;
  const uint64_t h = static_cast<uint64_t>(hidden), f = static_cast<uint64_t>(inter);
  if (type == kBasaltExpertNvfp4) {
    if (h % 64 || f % 64) return 0;
    return 2 * f * (h / 64 * 36) + h * (f / 64 * 36) + 16;
  }
  if (type == kBasaltExpertQ8) {
    if (h % 32 || f % 32) return 0;
    return 2 * f * (h / 32 * 34) + h * (f / 32 * 34);
  }
  return 0;
}

BasaltFile::BasaltFile(BasaltFile &&o) noexcept { *this = std::move(o); }

BasaltFile &BasaltFile::operator=(BasaltFile &&o) noexcept {
  if (this == &o) return *this;
  close();
  path_ = std::move(o.path_);
  map_ = std::exchange(o.map_, nullptr);
  size_ = std::exchange(o.size_, 0);
  sections_ = std::move(o.sections_);
  meta_ = std::move(o.meta_);  // the members keep their addresses: the three pointers below stay valid
  hf_config_ = std::exchange(o.hf_config_, nullptr);
  gguf_kv_ = std::exchange(o.gguf_kv_, nullptr);
  dspark_ = std::exchange(o.dspark_, nullptr);
  tensors_ = std::move(o.tensors_);
  expert_layers_ = std::move(o.expert_layers_);
  layers_ = o.layers_, hidden_ = o.hidden_, expert_count_ = o.expert_count_, expert_inter_ = o.expert_inter_;
  vocab_ = o.vocab_, eos_ = o.eos_, pad_ = o.pad_;
  return *this;
}

BasaltFile::~BasaltFile() { close(); }

void BasaltFile::close() noexcept {
  if (map_) ::munmap(const_cast<uint8_t *>(map_), size_);
  map_ = nullptr;
  size_ = 0;
}

BasaltFile BasaltFile::open(const std::string &path) {
  BasaltFile f;
  f.path_ = path;
  const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
  if (fd < 0) throw std::runtime_error(path + ": cannot open (" + std::strerror(errno) + ")");
  struct stat st {};
  if (::fstat(fd, &st) != 0 || st.st_size < static_cast<off_t>(kHeader)) {
    ::close(fd);
    throw std::runtime_error(path + ": not a .basalt file (shorter than its 64-byte header)");
  }
  void *m = ::mmap(nullptr, static_cast<size_t>(st.st_size), PROT_READ, MAP_PRIVATE, fd, 0);
  const int err = errno;
  ::close(fd);
  if (m == MAP_FAILED) throw std::runtime_error(path + ": mmap failed (" + std::strerror(err) + ")");
  f.map_ = static_cast<const uint8_t *>(m);
  f.size_ = static_cast<uint64_t>(st.st_size);
  f.parse_directory();
  f.parse_meta();
  f.parse_experts();
  return f;
}

void BasaltFile::parse_directory() {
  if (std::memcmp(map_, kMagic, 8) != 0) throw std::runtime_error(path_ + ": not a .basalt file (magic is not BASALTMF)");
  const uint32_t version = rd_u32(map_ + 8), count = rd_u32(map_ + 12);
  const uint64_t file_bytes = rd_u64(map_ + 16);
  if (version != kVersion) throw std::runtime_error(path_ + ": .basalt version " + std::to_string(version) + ", this reader takes version 2");
  if (file_bytes != size_)
    throw std::runtime_error(path_ + ": the header gives " + std::to_string(file_bytes) + " bytes, the file has " + std::to_string(size_) +
                             " (truncated or still being written)");
  if (count == 0 || count > kMaxSections || kHeader + count * kEntry > size_)
    throw std::runtime_error(path_ + ": section count " + std::to_string(count) + " does not fit the 64 KiB directory");
  sections_.reserve(count);
  for (uint32_t i = 0; i < count; ++i) {
    const uint8_t *e = map_ + kHeader + i * kEntry;
    BasaltSection s;
    s.name.assign(reinterpret_cast<const char *>(e), ::strnlen(reinterpret_cast<const char *>(e), kNameBytes));
    s.offset = rd_u64(e + 64);
    s.bytes = rd_u64(e + 72);
    std::memcpy(s.sha256.data(), e + 80, 32);
    if (s.name.empty()) throw std::runtime_error(path_ + ": section " + std::to_string(i) + " has no name");
    if (section(s.name)) throw std::runtime_error(path_ + ": section " + s.name + " is listed twice");
    if (s.offset % kBasaltSectionAlign || s.offset < kBasaltHeaderBytes)
      throw std::runtime_error(path_ + ": section " + s.name + " at offset " + std::to_string(s.offset) + " is not on a 2 MiB boundary past the directory");
    if (s.offset > size_ || s.bytes > size_ - s.offset)
      throw std::runtime_error(path_ + ": section " + s.name + " ends past the file");
    sections_.push_back(std::move(s));
  }
  std::vector<const BasaltSection *> order;
  for (const BasaltSection &s : sections_) order.push_back(&s);
  const int at = first_overlap(order, [](const BasaltSection &s) { return s.offset; }, [](const BasaltSection &s) { return s.bytes; });
  if (at >= 0)
    throw std::runtime_error(path_ + ": sections " + order[static_cast<size_t>(at) - 1]->name + " and " + order[static_cast<size_t>(at)]->name + " overlap");
}

const BasaltSection *BasaltFile::section(std::string_view name) const {
  for (const BasaltSection &s : sections_)
    if (s.name == name) return &s;
  return nullptr;
}

std::span<const uint8_t> BasaltFile::section_bytes(std::string_view name) const {
  const BasaltSection *s = section(name);
  if (!s) throw std::runtime_error(path_ + ": no section " + std::string(name));
  return {map_ + s->offset, static_cast<size_t>(s->bytes)};
}

std::string_view BasaltFile::section_text(std::string_view name) const {
  const std::span<const uint8_t> b = section_bytes(name);
  return {reinterpret_cast<const char *>(b.data()), b.size()};
}

void BasaltFile::parse_meta() {
  std::string err;
  if (!json::parse(section_text("meta"), meta_, &err)) throw std::runtime_error(path_ + ": meta is not JSON (" + err + ")");
  const std::string *arch = meta_.get_string("arch");
  if (!arch || *arch != "inkling2") throw std::runtime_error(path_ + ": not an inkling2 pack (meta.arch is " + (arch ? "'" + *arch + "'" : "absent") + ")");
  gguf_kv_ = meta_.get_object("gguf_kv");
  const json::Value *tj = meta_.get_object("tensors");
  if (!gguf_kv_ || !tj) throw std::runtime_error(path_ + ": meta has no gguf_kv / tensors");
  const json::Value *hf = meta_.get_object("hf_config");
  hf_config_ = hf ? hf : &empty_object();
  const json::Value *ds = meta_.get("dspark");
  dspark_ = ds ? ds : &null_value();

  tensors_.reserve(tj->obj.size());
  for (const json::Member &kv : tj->obj) {
    const std::string where = path_ + ": tensor " + kv.first;
    const json::Value &d = kv.second;
    BasaltTensor t;
    t.name = kv.first;
    uint64_t type = 0, rel = 0;
    if (!d.is_object() || !json_u64(d.get("type_id"), type) || !json_u64(d.get("bytes"), t.bytes) || !json_u64(d.get("offset"), rel))
      throw std::runtime_error(where + ": the descriptor lacks type_id / bytes / offset");
    if (type != kBasaltTypeF32 && type != kBasaltTypeBf16 && type != kBasaltTypeQ8)
      throw std::runtime_error(where + ": type " + std::to_string(type) + " is not F32 (0), Q8_0 (8) or BF16 (30)");
    t.type = static_cast<int>(type);
    const json::Value *shape = d.get_array("shape");
    if (!shape || shape->arr.empty()) throw std::runtime_error(where + ": no shape");
    uint64_t elems = 1;
    for (const json::Value &x : shape->arr) {
      uint64_t n = 0;
      if (!json_u64(&x, n) || n == 0 || n > static_cast<uint64_t>(std::numeric_limits<int64_t>::max()) || !mul_u64(elems, n, elems) ||
          elems > static_cast<uint64_t>(std::numeric_limits<int64_t>::max()) / 4)
        throw std::runtime_error(where + ": a dimension is zero, not an integer, or the element count overflows");
      t.dims.push_back(static_cast<int64_t>(n));
    }
    uint64_t want = 0;
    if (t.type == kBasaltTypeF32) {
      want = elems * 4;
    } else if (t.type == kBasaltTypeBf16) {
      want = elems * 2;
    } else {
      if (t.dims.front() % 32) throw std::runtime_error(where + ": a Q8_0 row of " + std::to_string(t.dims.front()) + " values is not whole 32-value blocks");
      want = elems / 32 * 34;
    }
    if (t.bytes != want)
      throw std::runtime_error(where + ": " + std::to_string(t.bytes) + " bytes, its type and shape give " + std::to_string(want));
    const std::string *sec_name = d.get_string("section");
    t.section = sec_name ? *sec_name : "gguf";
    const BasaltSection *sec = section(t.section);
    if (!sec) throw std::runtime_error(where + ": names a missing section " + t.section);
    if (rel % kBasaltTensorAlign) throw std::runtime_error(where + ": offset " + std::to_string(rel) + " is not a multiple of 4 KiB");
    if (rel > sec->bytes || t.bytes > sec->bytes - rel)
      throw std::runtime_error(where + ": [" + std::to_string(rel) + ", +" + std::to_string(t.bytes) + ") is outside section " + t.section + " (" +
                               std::to_string(sec->bytes) + " bytes)");
    t.offset = sec->offset + rel;
    tensors_.push_back(std::move(t));
  }
  std::sort(tensors_.begin(), tensors_.end(), [](const BasaltTensor &a, const BasaltTensor &b) { return a.name < b.name; });
  for (size_t i = 1; i < tensors_.size(); ++i)
    if (tensors_[i].name == tensors_[i - 1].name) throw std::runtime_error(path_ + ": tensor " + tensors_[i].name + " is listed twice");
  std::vector<const BasaltTensor *> order;
  for (const BasaltTensor &t : tensors_) order.push_back(&t);
  const int at = first_overlap(order, [](const BasaltTensor &t) { return t.offset; }, [](const BasaltTensor &t) { return t.bytes; });
  if (at >= 0)
    throw std::runtime_error(path_ + ": tensors " + order[static_cast<size_t>(at) - 1]->name + " and " + order[static_cast<size_t>(at)]->name + " overlap");

  layers_ = static_cast<int>(kv_int("inkling2.block_count"));
  hidden_ = static_cast<int>(kv_int("inkling2.embedding_length"));
  expert_count_ = static_cast<int>(kv_int("inkling2.expert_count"));
  expert_inter_ = static_cast<int>(kv_int("inkling2.expert_feed_forward_length"));
  if (layers_ <= 0 || hidden_ <= 0 || expert_count_ <= 0 || expert_inter_ <= 0)
    throw std::runtime_error(path_ + ": meta.gguf_kv's inkling2 geometry is incomplete (block_count, embedding_length, expert_count, expert_feed_forward_length)");
  const BasaltTensor *embd = tensor("token_embd.weight");
  if (!embd || embd->dims.size() != 2 || embd->dims[0] != hidden_)
    throw std::runtime_error(path_ + ": no token_embd.weight of [vocab][" + std::to_string(hidden_) + "]: the vocabulary size comes from it");
  vocab_ = embd->dims[1];
  eos_ = kv_int_or("tokenizer.ggml.eos_token_id", -1);
  pad_ = kv_int_or("tokenizer.ggml.padding_token_id", -1);
}

int64_t BasaltFile::kv_int(std::string_view key) const {
  const json::Value *v = gguf_kv_->get(key);
  if (!v || !v->is_number()) throw std::runtime_error(path_ + ": meta.gguf_kv has no number " + std::string(key));
  return static_cast<int64_t>(v->num);
}

int64_t BasaltFile::kv_int_or(std::string_view key, int64_t fallback) const {
  const json::Value *v = gguf_kv_->get(key);
  return v && v->is_number() ? static_cast<int64_t>(v->num) : fallback;
}

double BasaltFile::kv_num_or(std::string_view key, double fallback) const {
  const json::Value *v = gguf_kv_->get(key);
  return v && v->is_number() ? v->num : fallback;
}

const BasaltTensor *BasaltFile::tensor(std::string_view name) const {
  const auto it = std::lower_bound(tensors_.begin(), tensors_.end(), name, [](const BasaltTensor &t, std::string_view n) { return t.name < n; });
  return it != tensors_.end() && it->name == name ? &*it : nullptr;
}

const BasaltTensor &BasaltFile::need(std::string_view name) const {
  const BasaltTensor *t = tensor(name);
  if (!t) throw std::runtime_error(path_ + ": no tensor " + std::string(name));
  return *t;
}

std::vector<const BasaltTensor *> BasaltFile::tensors_with_prefix(std::string_view prefix) const {
  std::vector<const BasaltTensor *> out;
  auto it = std::lower_bound(tensors_.begin(), tensors_.end(), prefix, [](const BasaltTensor &t, std::string_view n) { return t.name < n; });
  for (; it != tensors_.end() && std::string_view(it->name).starts_with(prefix); ++it) out.push_back(&*it);
  return out;
}

bool BasaltFile::has_dspark() const { return !tensors_with_prefix("dspark.").empty(); }

void BasaltFile::parse_experts() {
  const BasaltSection *pool = section("experts");
  if (!pool) throw std::runtime_error(path_ + ": no section experts");
  std::istringstream in{std::string(section_text("experts.layout"))};
  std::string line;
  if (!std::getline(in, line) || !line.starts_with("# experts v6"))
    throw std::runtime_error(path_ + ": experts.layout does not start with '# experts v6' (another blob layout)");
  expert_layers_.assign(static_cast<size_t>(layers_), BasaltExpertLayer{});
  std::vector<bool> seen(static_cast<size_t>(layers_), false);
  while (std::getline(in, line)) {
    if (line.empty() || line[0] == '#') continue;
    const std::string where = path_ + ": experts.layout line '" + line + "'";
    std::istringstream ls(line);
    long long l = 0, gu = 0, dt = 0;
    unsigned long long off = 0, blob = 0;
    if (!(ls >> l >> gu >> dt >> off >> blob) || l < 0 || l >= layers_ || seen[static_cast<size_t>(l)])
      throw std::runtime_error(where + ": not `layer gu_type d_type offset blob_bytes` of a layer listed once");
    if (gu != dt || (gu != kBasaltExpertNvfp4 && gu != kBasaltExpertQ8))
      throw std::runtime_error(where + ": the gate/up and down types must both be 40 (NVFP4) or both 8 (Q8_0)");
    const uint64_t want = basalt_expert_blob_bytes(static_cast<int>(gu), hidden_, expert_inter_);
    if (want == 0 || blob != want)
      throw std::runtime_error(where + ": " + std::to_string(blob) + " bytes per expert, type " + std::to_string(gu) + " experts of " +
                               std::to_string(expert_inter_) + " x " + std::to_string(hidden_) + " take " + std::to_string(want));
    uint64_t all = 0;
    if (!mul_u64(blob, static_cast<uint64_t>(expert_count_), all) || off > pool->bytes || all > pool->bytes - off)
      throw std::runtime_error(where + ": its " + std::to_string(expert_count_) + " experts end past the experts section (" +
                               std::to_string(pool->bytes) + " bytes)");
    expert_layers_[static_cast<size_t>(l)] = {static_cast<int>(l), static_cast<int>(gu), static_cast<int>(dt), pool->offset + off, blob};
    seen[static_cast<size_t>(l)] = true;
  }
  for (int l = 0; l < layers_; ++l)
    if (!seen[static_cast<size_t>(l)]) throw std::runtime_error(path_ + ": experts.layout lists no experts for layer " + std::to_string(l));
  std::vector<const BasaltExpertLayer *> order;
  for (const BasaltExpertLayer &e : expert_layers_) order.push_back(&e);
  const uint64_t n = static_cast<uint64_t>(expert_count_);
  const int at = first_overlap(order, [](const BasaltExpertLayer &e) { return e.offset; }, [n](const BasaltExpertLayer &e) { return e.blob_bytes * n; });
  if (at >= 0)
    throw std::runtime_error(path_ + ": experts.layout layers " + std::to_string(order[static_cast<size_t>(at) - 1]->layer) + " and " +
                             std::to_string(order[static_cast<size_t>(at)]->layer) + " overlap");
}

const uint8_t *BasaltFile::expert(int layer, int e) const {
  if (layer < 0 || layer >= layers_ || e < 0 || e >= expert_count_)
    throw std::runtime_error(path_ + ": no expert " + std::to_string(e) + " of layer " + std::to_string(layer));
  const BasaltExpertLayer &l = expert_layers_[static_cast<size_t>(layer)];
  return map_ + l.offset + static_cast<uint64_t>(e) * l.blob_bytes;
}

}  // namespace xenithium::model
