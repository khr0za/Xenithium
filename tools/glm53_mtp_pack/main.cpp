// blueshift-glm53-mtp-pack --gguf DIR --out OUT [--format iq4|iq3|iq2] [--threads 8] [--experts N]
// The MTP sidecar of GLM-5.3-Flash (arch/glm53/mtp_drafter.hpp) from the GGUF files (UD-IQ2_XXS or UD-IQ4_XS): block 45
// only, the trunk is not read.
//   OUT/mtp-00.safetensors       every non-expert tensor of block 45 under its GGUF name (matrices BF16, vectors F32)
//   OUT/native/mtp-experts.xiq   the 288 routed experts (from Q2_K / Q3_K / Q4_K) in the types of --format: iq4 (default) =
//                                gate and up IQ4_XS, down Q6_K; iq3 = IQ3_S, IQ4_XS; iq2 = IQ2_XXS, IQ3_XXS
//   OUT/native/XIQ.json          the expert manifest (one layer, first_layer 45)
//   OUT/SOURCE.txt               the format, the source shards and the repack error of each expert tensor
// --experts N (development): repack the first N experts only; the others' bytes stay zero.
// Safe to run again: every file is written as NAME.part and renamed at its end.
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <atomic>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "xenithium/arch/glm53/mtp_drafter.hpp"
#include "xenithium/model/gguf.hpp"
#include "xenithium/util/json.hpp"

namespace fs = std::filesystem;
namespace g53 = xenithium::arch::glm53;
namespace json = xenithium::json;
namespace k = xenithium::kernels;
using json::Value;
using xenithium::model::GgmlType;
using xenithium::model::GgufModel;
using xenithium::model::GgufTensor;

namespace {

bool ends_with(const std::string &s, const char *tail) {
  const size_t n = std::strlen(tail);
  return s.size() >= n && s.compare(s.size() - n, n, tail) == 0;
}

// As gguf-pack (spec 4): vectors and small tables stay F32, every other tensor is a BF16 matrix.
bool keep_f32(const GgufTensor &t) {
  if (t.dims.size() == 1) return true;
  for (const char *key : {".exp_probs_b", ".indexer.k_norm.", ".indexer_compressor_ape", "_norm.weight", ".bias"})
    if (t.name.find(key) != std::string::npos) return true;
  return false;
}

uint16_t bf16_round(float f) {
  uint32_t u;
  std::memcpy(&u, &f, 4);
  if ((u & 0x7f800000u) == 0x7f800000u) return static_cast<uint16_t>(u >> 16);
  return static_cast<uint16_t>((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

void pwrite_all(int fd, const void *src, uint64_t bytes, uint64_t off, const std::string &path) {
  const auto *p = static_cast<const uint8_t *>(src);
  while (bytes > 0) {
    const ssize_t w = ::pwrite(fd, p, std::min<uint64_t>(bytes, 1ull << 30), static_cast<off_t>(off));
    if (w < 0 && errno == EINTR) continue;
    if (w <= 0) throw std::runtime_error("write failed: " + path);
    p += w, off += static_cast<uint64_t>(w), bytes -= static_cast<uint64_t>(w);
  }
}

void write_text(const std::string &path, const std::string &text) {
  {
    std::ofstream f(path + ".part", std::ios::binary);
    f.write(text.data(), static_cast<std::streamsize>(text.size()));
    if (!f) throw std::runtime_error("cannot write " + path);
  }
  fs::rename(path + ".part", path);
}

uint64_t write_dense(const GgufModel &g, const std::vector<const GgufTensor *> &dense, const std::string &path) {
  Value h = Value::object();
  Value meta = Value::object();
  meta.set("format", Value::string("pt"));
  meta.set("source", Value::string("gguf"));
  h.set("__metadata__", std::move(meta));
  uint64_t off = 0;
  for (const GgufTensor *t : dense) {
    const uint64_t bytes = static_cast<uint64_t>(t->numel()) * (keep_f32(*t) ? 4 : 2);
    Value e = Value::object();
    e.set("dtype", Value::string(keep_f32(*t) ? "F32" : "BF16"));
    Value sh = Value::array();
    for (size_t d = t->dims.size(); d-- > 0;) sh.push(Value::integer(t->dims[d]));
    e.set("shape", std::move(sh));
    Value o = Value::array();
    o.push(Value::integer(static_cast<int64_t>(off)));
    o.push(Value::integer(static_cast<int64_t>(off + bytes)));
    e.set("data_offsets", std::move(o));
    h.set(t->name, std::move(e));
    off += bytes;
  }
  std::string hs = json::dump(h);
  while (hs.size() % 8) hs += ' ';
  const std::string part = path + ".part";
  const int fd = ::open(part.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0644);
  if (fd < 0) throw std::runtime_error("cannot write " + part);
  const uint64_t hl = hs.size();
  pwrite_all(fd, &hl, 8, 0, part);
  pwrite_all(fd, hs.data(), hs.size(), 8, part);
  uint64_t pos = 8 + hl;
  std::vector<float> rows;
  std::vector<uint16_t> bf;
  for (const GgufTensor *t : dense) {
    const int64_t n = t->rows(), kk = t->row_elems();
    constexpr int64_t kChunk = 64;
    rows.resize(static_cast<size_t>(kChunk * kk));
    for (int64_t r = 0; r < n; r += kChunk) {
      const int64_t c = std::min(kChunk, n - r);
      g.read_rows_f32(*t, r, c, rows.data());
      const size_t elems = static_cast<size_t>(c * kk);
      if (keep_f32(*t)) {
        pwrite_all(fd, rows.data(), elems * 4, pos, part);
        pos += elems * 4;
      } else {
        bf.resize(elems);
        for (size_t i = 0; i < elems; ++i) bf[i] = bf16_round(rows[i]);
        pwrite_all(fd, bf.data(), elems * 2, pos, part);
        pos += elems * 2;
      }
    }
  }
  if (::fsync(fd) != 0 || ::close(fd) != 0) throw std::runtime_error("write failed: " + part);
  fs::rename(part, path);
  return pos;
}

struct Section {
  const GgufTensor *t;
  const char *key;
  k::IqType dst;
  int row_elems;            // weights of one row
  int rows;                 // rows of one expert
  uint64_t offset, bytes;
  g53::MtpRepackStats st;
};

int run(int argc, char **argv) {
  std::string src, out, format = "iq4";
  int threads = 8, limit = -1;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    auto val = [&]() -> std::string {
      if (i + 1 >= argc) throw std::runtime_error(a + " needs a value");
      return argv[++i];
    };
    if (a == "--gguf") src = val();
    else if (a == "--out") out = val();
    else if (a == "--format") format = val();
    else if (a == "--threads") threads = std::stoi(val());
    else if (a == "--experts") limit = std::stoi(val());
    else throw std::runtime_error("unknown option " + a);
  }
  if (src.empty() || out.empty()) throw std::runtime_error("usage: blueshift-glm53-mtp-pack --gguf DIR --out OUT [--format iq4|iq3|iq2] [--threads 8] [--experts N]");
  const g53::MtpFormat *fmt = nullptr;
  for (const g53::MtpFormat &f : g53::kMtpFormats)
    if (format == f.name) fmt = &f;
  if (!fmt) throw std::runtime_error("--format " + format + " (iq4, iq3, iq2)");
  const GgufModel g = GgufModel::open(src);
  const std::string A = g.get_str("general.architecture") + ".";
  const int hidden = static_cast<int>(g.get_int(A + "embedding_length")), inter = static_cast<int>(g.get_int(A + "expert_feed_forward_length"));
  const int experts = static_cast<int>(g.get_int(A + "expert_count"));
  const std::string P = "blk." + std::to_string(g53::kMtpLayer) + ".";
  std::vector<const GgufTensor *> dense;
  for (const GgufTensor &t : g.tensors())
    if (t.name.rfind(P, 0) == 0 && !ends_with(t.name, "_exps.weight")) dense.push_back(&t);
  if (dense.empty() || !g.find(P + "nextn.eh_proj.weight")) throw std::runtime_error("no MTP block (" + P + "nextn.*) in " + src);
  const GgufTensor &G = g.at(P + "ffn_gate_exps.weight"), &U = g.at(P + "ffn_up_exps.weight"), &D = g.at(P + "ffn_down_exps.weight");
  const std::vector<int64_t> gu_dims{hidden, inter, experts}, dn_dims{inter, hidden, experts};
  if (G.dims != gu_dims || U.dims != gu_dims || D.dims != dn_dims || hidden % 256 || inter % 256) throw std::runtime_error(P + "ffn_*_exps: unexpected dims");
  if (limit < 0 || limit > experts) limit = experts;

  fs::create_directories(out + "/native");
  const std::string dense_path = out + "/" + g53::kMtpDenseFile, xiq_path = fs::absolute(out + "/" + g53::kMtpExpertFile).string();
  const uint64_t dense_bytes = write_dense(g, dense, dense_path);
  std::printf("mtp-pack: %s: %zu tensors, %.3f GB\n", g53::kMtpDenseFile, dense.size(), static_cast<double>(dense_bytes) / 1e9);
  std::fflush(stdout);

  Section sec[3] = {{&G, "gate", fmt->gu, hidden, inter, 0, 0, {}}, {&U, "up", fmt->gu, hidden, inter, 0, 0, {}}, {&D, "down", fmt->dn, inter, hidden, 0, 0, {}}};
  uint64_t off = 0;
  for (Section &s : sec) {
    s.offset = off;
    s.bytes = static_cast<uint64_t>(experts) * s.rows * (s.row_elems / 256) * k::iq_block_bytes(s.dst);
    off = (s.offset + s.bytes + 4095) / 4096 * 4096;
  }
  const std::string part = xiq_path + ".part";
  const int fd = ::open(part.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0644);
  if (fd < 0 || ::ftruncate(fd, static_cast<off_t>(off)) != 0) throw std::runtime_error("cannot write " + part);
  std::atomic<int> next{0};
  std::mutex mu;
  std::string error;
  auto work = [&] {
    std::vector<uint8_t> in, dst;
    for (;;) {
      const int job = next.fetch_add(1);
      if (job >= 3 * limit) return;
      Section &s = sec[job % 3];
      const int e = job / 3;
      try {
        const uint64_t src_row = s.t->row_bytes(), dst_row = static_cast<uint64_t>(s.row_elems / 256) * k::iq_block_bytes(s.dst);
        in.resize(src_row * s.rows), dst.resize(dst_row * s.rows);
        g.read(*s.t, static_cast<uint64_t>(e) * src_row * s.rows, in.size(), in.data());
        g53::MtpRepackStats st;
        for (int r = 0; r < s.rows; ++r) g53::mtp_repack_row(s.t->type, in.data() + r * src_row, s.row_elems, s.dst, dst.data() + r * dst_row, &st);
        pwrite_all(fd, dst.data(), dst.size(), s.offset + static_cast<uint64_t>(e) * dst.size(), part);
        const std::lock_guard<std::mutex> lock(mu);
        s.st.add(st);
        if (job % 3 == 2 && (e + 1) % 16 == 0) std::printf("mtp-pack: %d / %d experts\n", e + 1, limit), std::fflush(stdout);
      } catch (const std::exception &ex) {
        const std::lock_guard<std::mutex> lock(mu);
        if (error.empty()) error = ex.what();
        next = 3 * limit;
      }
    }
  };
  std::vector<std::thread> pool;
  for (int t = 0; t < std::max(1, threads); ++t) pool.emplace_back(work);
  for (auto &t : pool) t.join();
  if (!error.empty()) throw std::runtime_error(error);
  if (::fsync(fd) != 0 || ::close(fd) != 0) throw std::runtime_error("write failed: " + part);
  fs::rename(part, xiq_path);

  struct stat sb {};
  if (::stat(xiq_path.c_str(), &sb) != 0) throw std::runtime_error("cannot stat " + xiq_path);
  Value x = Value::object();
  x.set("format", Value::string("XIQ1"));
  x.set("hidden", Value::integer(hidden));
  x.set("inter", Value::integer(inter));
  x.set("experts", Value::integer(experts));
  x.set("topk", Value::integer(g.get_int(A + "expert_used_count")));
  x.set("first_layer", Value::integer(g53::kMtpLayer));
  Value shards = Value::array(), shard = Value::object();
  shard.set("file", Value::string(xiq_path));
  shard.set("size", Value::integer(static_cast<int64_t>(sb.st_size)));
  shard.set("mtime", Value::integer(static_cast<int64_t>(sb.st_mtime)));
  shards.push(std::move(shard));
  x.set("shards", std::move(shards));
  Value layer = Value::object();
  layer.set("m", Value::integer(0));
  layer.set("layer", Value::integer(g53::kMtpLayer));
  layer.set("gu", Value::string(g53::mtp_type_name(fmt->gu)));
  layer.set("dn", Value::string(g53::mtp_type_name(fmt->dn)));
  std::string source = "MTP sidecar of block " + std::to_string(g53::kMtpLayer) + ", format " + fmt->name + (limit < experts ? " (the first " + std::to_string(limit) + " experts only)\n" : "\n");
  for (const auto &sh : g.shards()) source += "gguf " + sh.path + " size " + std::to_string(sh.file_bytes) + " mtime " + std::to_string(sh.mtime) + "\n";
  for (const Section &s : sec) {
    Value r = Value::object();
    r.set("file", Value::string(xiq_path));
    r.set("offset", Value::integer(static_cast<int64_t>(s.offset)));
    r.set("bytes", Value::integer(static_cast<int64_t>(s.bytes)));
    layer.set(s.key, std::move(r));
    char line[256];
    std::snprintf(line, sizeof line, "%s %s -> %s: %lld weights, rel rms error %.6f, max abs error %.4g, not finite %lld\n", s.key,
                  xenithium::model::ggml_type_name(s.t->type), g53::mtp_type_name(s.dst), static_cast<long long>(s.st.n), s.st.rel_rms(),
                  s.st.max_abs, static_cast<long long>(s.st.bad));
    source += line;
    std::printf("mtp-pack: %s", line);
    if (s.st.bad) throw std::runtime_error(std::string(s.key) + ": repacked weights that are not finite");
  }
  Value layers = Value::array();
  layers.push(std::move(layer));
  x.set("layers", std::move(layers));
  write_text(out + "/native/XIQ.json", json::dump(x) + "\n");
  write_text(out + "/SOURCE.txt", source);
  std::printf("mtp-pack: %s: %.3f GB\n", g53::kMtpExpertFile, static_cast<double>(sb.st_size) / 1e9);
  return 0;
}

}  // namespace

int main(int argc, char **argv) {
  try {
    return run(argc, argv);
  } catch (const std::exception &e) {
    std::fprintf(stderr, "blueshift-glm53-mtp-pack: %s\n", e.what());
    return 1;
  }
}
