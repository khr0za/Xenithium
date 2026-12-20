# deepseek41: DeepSeek-V4.1-Flash (CSA attention, 384-expert MoE with GGUF IQ experts, mHC with a lagged collapse, n-gram
# table; TP2): the arch module, the device model and the serving backend.
xenithium_arch_sources(
  HOST   arch.cpp engram_table.cpp dspark.cpp dspark_block.cpp
  DEVICE dspark_gpu.cpp layers.cpp head.cpp moe.cpp ep_decode.cpp attn_host.cpp model.cpp model_group.cpp
  SERVE  serve.cpp)
# Keep the IQ down products in the same order as the TP8 decode kernels.
set_source_files_properties(${CMAKE_CURRENT_LIST_DIR}/ep_decode.cpp PROPERTIES COMPILE_OPTIONS "-fno-associative-math")
