// Xenithium · the qwen35 runtime's VRAM besides the weights and the KV pages, counted before a load.
//
// Every buffer the load allocates takes its size from one function that the allocating code calls too: Model's own
// per-card buffers (model_step_bytes, model_prefill_bytes, model_late_bytes: model.hpp), Head::bytes_of, Mlp::bytes_of /
// Mlp::rows_bytes_of, Mtp::bytes_of and arch::HeadCands::card_bytes. model_vram sums them for the memory plan.
#pragma once

#include <algorithm>
#include <concepts>
#include <cstddef>
#include <optional>
#include <utility>
#include <vector>

namespace xenithium::arch::qwen35 {

struct Config;
struct ModelOptions;

// Every device buffer of the runtime takes at least one 4 KiB page: a step record or a wire flag never shares a page
// with another buffer. The mailboxes (Fabric::alloc_mailbox) are allocated at their own size.
inline constexpr size_t kMinCardAllocBytes = 4096;
[[nodiscard]] constexpr size_t card_alloc_bytes(size_t bytes) { return std::max(bytes, kMinCardAllocBytes); }
// A buffer allocated only under its condition (nullopt: not allocated, no bytes).
[[nodiscard]] constexpr size_t card_alloc_bytes(const std::optional<size_t> &bytes) { return bytes ? card_alloc_bytes(*bytes) : 0; }
// The size functions' optional buffers: bytes() when `allocated`, else none (bytes() not called: a shape the load never
// builds is not asked for its sizes).
template <std::invocable F>
[[nodiscard]] constexpr std::optional<size_t> bytes_if(bool allocated, F &&bytes) {
  return allocated ? std::optional<size_t>(std::forward<F>(bytes)()) : std::nullopt;
}
// The buffers of a few status words (a step's accept / position words, a wire's error word) are asked at this size.
inline constexpr size_t kStatusWordsBytes = 64;

// What a load learns beyond the config and the options, from the environment or another checkpoint.
struct ModelVramInputs {
  // A trained page-selection bank is loaded (XEN_TRAINED_QSA_DELTA_DIR): the prefix cache keeps no device staging
  // buffers then.
  bool trained_qsa = false;
  // Per card, the block drafter's context rings one prefix-cache snapshot holds (DFlash::ring_slot_bytes; 0 = none).
  size_t drafter_snap_bytes = 0;
};

// One card's runtime VRAM of a load (the cards differ: card 0 holds a few buffers alone, and the MLP's buffers follow
// the card's columns).
struct ModelVram {
  size_t state_bytes = 0;    // what grows with the slots or the max context (GDN states, the rope table, page tables)
  size_t scratch_bytes = 0;  // the rest: step and prefill-chunk buffers, wires, the head, the MLP, the MTP layer's scratch
  [[nodiscard]] size_t total() const { return state_bytes + scratch_bytes; }
};

// The runtime VRAM a Model load with these options allocates on each of `cards` cards ([card]), by the functions its
// constructor sizes its buffers with. Counted: Model's own buffers (step, prefill chunk, rope table, page table, the prefix cache's device
// buffers, the MTP records), Head, the sampling candidates, Mlp (its many-row scratch too), the MTP layer's scratch and
// per-slot rows. With them the kernels' workspaces the load reserves (flint's many-row MoE scratch and affine row sums,
// the W4A8 prefill's and decode's activation codes). Left out, as other parts of the plan count them or nothing sizes
// them before the load: the weights (dense store, MoE blobs, the drafters' and the LoRA adapter's matrices), the KV
// pages and arch flint's sliding-layer rings (sliding_ring_bytes), the block drafter (DFlash::vram), the LoRA
// adapter's scratch, the trained page-selection bank (trained_qsa::Device::bytes_per_rank), the image tower, workspaces
// the kernels allocate on first use, step graphs and the driver's memory. Arch llama / flint come from the config
// (Config::llama, Config::flint). The options are taken as the load takes them (Model refuses what it cannot build;
// this does not check).
[[nodiscard]] std::vector<ModelVram> model_vram(const Config &cfg, const ModelOptions &opt, int cards, const ModelVramInputs &inputs = {});

}  // namespace xenithium::arch::qwen35
