// Changed by khr0za.
// Xenithium · arch nemochonk's runtime (src/arch/nemochonk/model.cpp): a core::StepModel over 1, 2 or 4 cards.
#pragma once

#include <memory>
#include <string>

#include "xenithium/arch/nemochonk/arch.hpp"
#include "xenithium/core/batch_engine.hpp"
#include "xenithium/rt/fabric.hpp"
#include "xenithium/rt/l0.hpp"

namespace xenithium::arch::nemochonk {

struct ModelOptions {
  std::string dir;
  int context = 16384;  // tokens per slot
  int slots = 1;        // 1..kMaxSlots
  int snapshots = 0;    // the prefix cache's entries, in host memory
  bool graphs = true;   // steps of one sequence, verifies and drafter passes replay recorded graphs
  KvMode kv = KvMode::int8_v4;
  int chunk = 0;                  // prompt tokens per engine call; 0 = 4096
  double vram_reserve_gib = 0.5;  // kept free on each card when the prompt batch is sized
  // The drafter: the pack's MTP layer, or a DFlash 2 checkpoint, or neither
  std::string mtp;  // the folder with mtp-dense.safetensors
  int mtp_depth = 3;
  std::string dflash_dir;
  int dflash_depth = 0;        // a chain's drafts; 0 = the checkpoint's block size less one
  int dflash_dense_bytes = 1;  // 1 = INT8, 2 = BF16, 4 = INT4
  double dflash_cut = 0.02;    // drafts under this confidence are dropped (0 = none)
  int dflash_defer = 64;
  int dflash_tree = 0;       // a tree of this many nodes with one stream (0 = a chain)
  int dflash_tree_wide = 0;  // the wide tree's nodes, 1..15
  std::string dflash_tree_noise = "auto";
};

class Model : public core::StepModel {
 public:
  static std::unique_ptr<Model> open(const l0::Loader &loader, Fabric &fab, const ModelOptions &opt);
  virtual bool has_dflash() const = 0;
  // Waits until every queue of the model is idle.
  virtual void drain() = 0;
};

}  // namespace xenithium::arch::nemochonk
