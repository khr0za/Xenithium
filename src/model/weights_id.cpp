// Changed by khr0za.
// Xenithium · a checkpoint folder's identity (weights_id.hpp).
#include "xenithium/model/weights_id.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <string_view>
#include <vector>

#include "xenithium/util/sha256.hpp"

namespace xenithium::model {

namespace {

namespace fs = std::filesystem;

constexpr size_t kHeaderLengthBytes = 8;  // a safetensors file starts with its JSON header's length, u64 little-endian
constexpr std::string_view kSafetensors = ".safetensors";

std::array<char, 8> le64(uint64_t v) {
  std::array<char, 8> b{};
  for (size_t i = 0; i < b.size(); ++i) b[i] = static_cast<char>((v >> (8 * i)) & 0xff);
  return b;
}

void feed_name_and_size(util::Sha256 &h, const fs::path &p, uint64_t size) {
  h.update(p.filename().string());
  h.update(std::string_view("\0", 1));
  const auto b = le64(size);
  h.update(std::string_view(b.data(), b.size()));
}

bool read_bytes(std::ifstream &f, std::string &out, uint64_t n) {
  out.resize(n);
  return static_cast<bool>(f.read(out.data(), static_cast<std::streamsize>(n)));
}

}  // namespace

std::optional<std::string> weights_id(const std::string &model_dir, std::string &err) {
  std::error_code ec;
  const fs::path dir(model_dir);
  fs::path config = dir / "config.json";
  if (!fs::is_regular_file(config, ec) && fs::is_regular_file(dir / "params.json", ec)) config = dir / "params.json";
  util::Sha256 h;
  {
    std::ifstream f(config, std::ios::binary);
    const uint64_t size = fs::file_size(config, ec);
    std::string text;
    if (!f || ec || !read_bytes(f, text, size)) {
      err = config.string() + ": cannot be read";
      return std::nullopt;
    }
    feed_name_and_size(h, config, size);
    h.update(text);
  }
  std::vector<fs::path> shards;
  for (const fs::directory_entry &e : fs::directory_iterator(dir, ec))
    if (e.is_regular_file() && e.path().filename().string().ends_with(kSafetensors)) shards.push_back(e.path());
  if (ec) {
    err = model_dir + ": cannot list the folder (" + ec.message() + ")";
    return std::nullopt;
  }
  std::sort(shards.begin(), shards.end(), [](const fs::path &a, const fs::path &b) { return a.filename() < b.filename(); });
  for (const fs::path &p : shards) {
    const uint64_t size = fs::file_size(p, ec);
    std::ifstream f(p, std::ios::binary);
    std::string length_bytes, header;
    if (ec || !f || !read_bytes(f, length_bytes, kHeaderLengthBytes)) {
      err = p.string() + ": cannot read its header length";
      return std::nullopt;
    }
    uint64_t length = 0;
    for (size_t i = 0; i < kHeaderLengthBytes; ++i) length |= static_cast<uint64_t>(static_cast<unsigned char>(length_bytes[i])) << (8 * i);
    if (length > size - kHeaderLengthBytes || !read_bytes(f, header, length)) {
      err = p.string() + ": its header length " + std::to_string(length) + " runs past the file's " + std::to_string(size) + " bytes";
      return std::nullopt;
    }
    feed_name_and_size(h, p, size);
    h.update(length_bytes);
    h.update(header);
  }
  return util::hex(h.finish());
}

}  // namespace xenithium::model
