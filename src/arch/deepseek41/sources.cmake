# deepseek41: DeepSeek-V4.1-Flash (CSA attention, 384-expert MoE with GGUF IQ experts, mHC with a lagged collapse, n-gram
# table; TP2): the arch module, the device model and the serving backend.
xenithium_arch_sources(
  HOST   arch.cpp engram_table.cpp dspark.cpp dspark_block.cpp
  DEVICE dspark_gpu.cpp layers.cpp head.cpp moe.cpp attn_host.cpp model.cpp model_group.cpp pp2_tp4.cpp prefix.cpp
  SERVE  serve.cpp)
