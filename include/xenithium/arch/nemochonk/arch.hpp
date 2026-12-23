// Changed by khr0za.
// Xenithium · arch module "nemochonk": Mistral's NemoChonk-Nano-95B-A7B, a hybrid of gated delta blocks (GDP, 32), sparse
// attention blocks (DSA, 8) and latent expert layers (28 of 512 experts, 10 active), on three residual streams.
//
// The model folder is a pack "nemochonk-mxfp4-v1" (B-Line's format, https://github.com/nxtlvlyt/b-line; see NOTICE):
//   manifest.json                       {"format": "nemochonk-mxfp4-v1", ...}
//   params.json, tekken.json            Mistral's configuration and tokenizer, unchanged
//   trunk.safetensors                   the dense weights as Q8_0, the indexers and routers as BF16, the norms as FP32
//   experts-mxfp4-L03 ... L37           the routed experts, the checkpoint's own MXFP4 codes and scales
//   mtp/                                optional: Mistral's MTP layer in the same form (--mtp <folder>)
// The 72 sublayers of params.json are 40 blocks here: a mixer (GDP or DSA) and, in 32 of them, a feed-forward (28 MoE, 4
// dense). The runtime's shapes are the constants below: Config::parse refuses a checkpoint that differs.
#pragma once

#include <cstdint>
#include <string>
#include <string_view>

#include "xenithium/model/arch.hpp"

namespace xenithium::arch::nemochonk {

inline constexpr int kBlocks = 40, kGdpBlocks = 32, kDsaBlocks = 8, kMoeBlocks = 28;
inline constexpr int kMaxSlots = 8;           // sequences (pack_slot_rows_sig names a slot in 3 bits)
inline constexpr int kGpuSampleMaxRows = 16;  // rows of a decode step: the sampler, the GDP verify tape
inline constexpr int64_t kMaxContext = 1048576;

enum class KvMode : uint8_t { fp16, int8_v4, int4 };
// --kv: bf16 is served as FP16 (the same bytes), int8 as INT8 K and INT4 V
KvMode kv_mode_of(std::string_view kv);

// Bytes per token of one attention block, its sparse index included:
//   fp16     128 x FP16 index + 2 x 256 x FP16 K / V                                                  = 1280
//   int8-v4  128 x FP16 index + 256 x INT8 K + FP32 scale + 256 x INT4 V + 8 BF16 scales               = 660
//   int4     128 x FP8 index + 256 x INT4 K + 4 BF16 scales + the same for V, both rotated (WHT-64)   = 400
inline constexpr int64_t kv_block_bytes(KvMode mode) {
  switch (mode) {
    case KvMode::int4: return 128 + 2 * (128 + 4 * 2);
    case KvMode::int8_v4: return 128 * 2 + 256 + 4 + 128 + 8 * 2;
    case KvMode::fp16: break;
  }
  return 128 * 2 + 2 * 256 * 2;
}

struct Config {
  int64_t vocab = 262144, trained_context = kMaxContext;
  std::string dir;
  bool mtp = false;     // the folder holds mtp/
  bool vision = false;  // params.json names a vision encoder (not served)

  // Throws std::runtime_error that names the key.
  static Config parse(const model::ModelConfig &mc);
};

model::ArchEntry entry();

}  // namespace xenithium::arch::nemochonk
