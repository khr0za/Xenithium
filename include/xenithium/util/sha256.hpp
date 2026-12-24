// Changed by khr0za.
// Xenithium · SHA-256 (FIPS 180-4) over bytes fed in pieces: a model's weights id (config.json, the safetensors
// headers and the file sizes), the console's token and API-key hashes, the images' content. Host only, no library.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <string_view>

#include "xenithium/util/workers.hpp"

namespace xenithium::util {

class Sha256 {
 public:
  using Digest = std::array<uint8_t, 32>;

  Sha256();
  void update(std::string_view bytes);
  // The digest of everything fed; the object is spent afterwards (a new one starts the next hash).
  [[nodiscard]] Digest finish();

 private:
  void compress(const uint8_t *block);

  std::array<uint32_t, 8> state_{};
  std::array<uint8_t, 64> block_{};
  size_t block_used_ = 0;
  uint64_t total_bytes_ = 0;
};

// The digest as 64 lower-case hex digits.
[[nodiscard]] std::string hex(const Sha256::Digest &d);
// sha256_hex("abc") = "ba7816bf...".
[[nodiscard]] std::string sha256_hex(std::string_view bytes);
// The digest of the SHA-256 of each MiB, for a large input on several threads; the same for every thread count.
[[nodiscard]] Sha256::Digest sha256_by_mib(std::span<const uint8_t> bytes, Workers &workers = media_workers());
// Equal strings in a time that depends only on their lengths (token and key checks).
[[nodiscard]] bool equal_constant_time(std::string_view a, std::string_view b);

}  // namespace xenithium::util
