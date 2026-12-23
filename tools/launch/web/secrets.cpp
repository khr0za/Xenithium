// Xenithium · the console's secrets on disk and their making (secrets.hpp).
#include "secrets.hpp"

#include <sys/random.h>
#include <sys/stat.h>

#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <stdexcept>
#include <string>

#include "settings.hpp"

namespace xenithium::launch::web {

namespace {

// Mode 0600, the user that wrote them alone may read them: the files hold token hashes, key hashes and the admin token.
constexpr mode_t kPrivateFileMode = 0600;
constexpr std::string_view kBase64UrlAlphabet = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_";
// Base64 carries 6 bits per character; bytes bring 8 (the low bits of the accumulator are all that is read).
constexpr int kBitsPerByte = 8;
constexpr int kBitsPerChar = 6;
constexpr uint32_t kCharMask = (1u << kBitsPerChar) - 1;

}  // namespace

void write_private_file(const std::string &path, std::string_view text) {
  std::error_code ec;
  std::filesystem::create_directories(std::filesystem::path(path).parent_path(), ec);
  std::string err;
  if (!write_text_atomic(path, std::string(text), &err, kPrivateFileMode)) throw std::runtime_error(err + "; check the disk and the folder's permissions");
}

std::string random_bytes(size_t n) {
  std::string out(n, '\0');
  for (size_t got = 0; got < n;) {
    const ssize_t r = getrandom(out.data() + got, n - got, 0);
    if (r > 0) got += static_cast<size_t>(r);
    else if (errno != EINTR) throw std::runtime_error(std::string("getrandom: ") + std::strerror(errno));
  }
  return out;
}

std::string base64url(std::string_view bytes) {
  std::string out;
  uint32_t acc = 0;
  int bits = 0;
  for (const unsigned char c : bytes) {
    acc = (acc << kBitsPerByte) | c;
    bits += kBitsPerByte;
    while (bits >= kBitsPerChar) {
      bits -= kBitsPerChar;
      out += kBase64UrlAlphabet[(acc >> bits) & kCharMask];
    }
  }
  if (bits > 0) out += kBase64UrlAlphabet[(acc << (kBitsPerChar - bits)) & kCharMask];
  return out;
}

}  // namespace xenithium::launch::web
