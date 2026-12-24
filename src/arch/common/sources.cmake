# Changed by khr0za.
# common: code shared by several archs' runtimes.
xenithium_arch_sources(
  HOST   dflash_plan.cpp dspine_head.cpp exchange_score.cpp
  DEVICE head_cands.cpp vision.cpp block_stream.cpp lm_mat.cpp dflash.cpp iq_expert_store.cpp exchange.cpp side_copy.cpp)
