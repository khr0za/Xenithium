#pragma once
#include <cstdlib>
#include <string_view>
#include <stdexcept>

namespace xenithium::nemochonk {
inline constexpr int kMaxRows = 1024;

inline bool prefill_option(const char *key) {
  const char *v = std::getenv(key);
  return v && std::string_view(v) == "1";
}

inline bool configured_expert_switch() {
  if (!prefill_option("XEN_NEMO_SWITCH_EP"))
    return false;
  if (!prefill_option("XEN_NEMO_SPLIT_PREFILL") || !prefill_option("XEN_NEMO_TP_EXPERTS") ||
      !prefill_option("XEN_NEMO_EP"))
    throw std::invalid_argument("XEN_NEMO_SWITCH_EP requires split prefill, TP experts and whole experts");
  return true;
}

inline int configured_chunk(int requested = 0) {
  if (requested == 128 || requested == 1024 || requested == 4096)
    return requested;
  if (!requested) {
    const char *v = std::getenv("XEN_NEMO_CHUNK");
    if (!v || std::string_view(v) == "128")
      return 128;
    if (std::string_view(v) == "1024")
      return 1024;
    if (std::string_view(v) == "4096")
      return 4096;
  }
  throw std::invalid_argument("NemoChonk prefill chunk must be 128, 1024 or 4096");
}

inline int configured_stage_keep() {
  const char *value = std::getenv("XEN_NEMO_STAGE_KEEP");
  if (!value)
    return 0;
  char *end = nullptr;
  const long n = std::strtol(value, &end, 10);
  if (value == end || *end || n < 0 || n > 512)
    throw std::invalid_argument("XEN_NEMO_STAGE_KEEP must be 0..512 per host expert layer");
  if (n && !prefill_option("XEN_NEMO_STAGE"))
    throw std::invalid_argument("XEN_NEMO_STAGE_KEEP requires XEN_NEMO_STAGE=1");
  return static_cast<int>(n);
}

inline int configured_bin_rows() {
  const char *v = std::getenv("XEN_NEMO_BIN_ROWS");
  if (!v || std::string_view(v) == "4")
    return 4;
  if (std::string_view(v) == "8")
    return 8;
  if (std::string_view(v) == "16")
    return 16;
  if (std::string_view(v) == "32")
    return 32;
  throw std::invalid_argument("XEN_NEMO_BIN_ROWS must be 4, 8, 16 or 32");
}

inline int configured_prefill_rows() {
  const char *value = std::getenv("XEN_NEMO_BATCH");
  if (!value)
    return 32;
  char *end = nullptr;
  const long n = std::strtol(value, &end, 10);
  if (*end || n < 1 || n > kMaxRows)
    throw std::invalid_argument("XEN_NEMO_BATCH must be 1..1024");
  return static_cast<int>(n);
}
} // namespace xenithium::nemochonk
