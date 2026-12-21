// Xenithium · deepseek41: the switches of the prompt group's stream path (as glm53's, model_group.cpp). All off by
// default: with none set, the stream path takes no VRAM from the hot set and the group computes the cold experts on the
// CPU pool.
//   XEN_DS_PROMPT_STREAM=1          the stream path: in a group layer with enough cold pairs, the cold experts go through
//                                   a VRAM ring to the card (moe_rows_picks), not to the CPU pool
//   XEN_DS_PROMPT_STREAM_MIB        VRAM per card for the ring and the stream's buffers (default 1536); taken out of the
//                                   hot-set budget at load
//   XEN_DS_PROMPT_STREAM_EXPERTS=1  expert passes (one sort of a call's picks), else row passes
//   XEN_DS_PROMPT_STREAM_OVERLAP=1  the ring copies on the copy engine, else on the compute queue
//   XEN_DS_PROMPT_STREAM_XCHG=1     the stream path stays on with the live expert exchange (the hot tables are rebuilt at
//                                   each group call); without it the exchange turns the stream path off
//   XEN_DS_PROMPT_STREAM_PASS       rows per pass (default 512, at least 32)
//   XEN_DS_PROMPT_STREAM_RATIO      a layer streams when its cold pairs >= RATIO x its cold experts (default 12)
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>

#include "xenithium/util/env.hpp"

namespace xenithium::arch::deepseek41 {

struct ResidentPrompt {
  int rows = 0, pass = 0;
  size_t group_bytes = 0, stream_bytes = 0, wire_room = 0;
};

// Charge both allocations to the same free-space reading. Prefer a full
// expert pass over reading the weights again to finish a larger group.
template <class GroupBytes, class StreamBytes>
ResidentPrompt fit_resident_prompt(int target, int step, int pass_limit, size_t group_cap, size_t stream_cap,
                                   size_t room, GroupBytes group_bytes, StreamBytes stream_bytes) {
  for (int steps = target / step; steps; steps /= 2) {
    const int rows = steps * step;
    const size_t group = group_bytes(rows);
    if (group > group_cap || group > room) continue;
    const int pass = pass_limit ? std::min(rows, pass_limit) : rows;
    const size_t stream = stream_bytes(rows, pass);
    const size_t left = std::min(stream_cap, room - group);
    if (stream <= left) return {rows, pass, group, stream, left - stream};
  }
  return {};
}

struct PromptStreamEnv {
  bool on = false, experts = false, overlap = false, xchg = false;
  int pass_rows = 512;
  double ratio = 12.0;
  int64_t mib = 1536;
  // The VRAM per card that the load takes out of the hot-set budget for the stream (0 when the stream is off)
  int64_t reserve_bytes() const { return on ? mib << 20 : 0; }
};

inline PromptStreamEnv prompt_stream_env() {
  auto num = [](const char *name, double def) { return util::env_real_or(name, def); };
  PromptStreamEnv e;
  e.on = num("XEN_DS_PROMPT_STREAM", 0) != 0;
  e.experts = num("XEN_DS_PROMPT_STREAM_EXPERTS", 0) != 0;
  e.overlap = num("XEN_DS_PROMPT_STREAM_OVERLAP", 0) != 0;
  e.xchg = num("XEN_DS_PROMPT_STREAM_XCHG", 0) != 0;
  const double pr = num("XEN_DS_PROMPT_STREAM_PASS", 512);
  e.pass_rows = pr < 32 ? 32 : static_cast<int>(pr);
  e.ratio = num("XEN_DS_PROMPT_STREAM_RATIO", 12.0);
  const double mb = num("XEN_DS_PROMPT_STREAM_MIB", 1536);
  e.mib = mb < 64 ? 64 : static_cast<int64_t>(mb);
  return e;
}

}  // namespace xenithium::arch::deepseek41
