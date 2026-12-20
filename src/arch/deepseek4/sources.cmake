# deepseek4: DeepSeek-V4-Flash-0731 (SWA / overlap CSA-4 + LID / HCA-128 attention, 256-expert MoE with 3 leading
# hash-routed layers, non-lagged mHC + output_hc head; TP2/TP4/TP8): arch module, device model, and serving backend.
xenithium_arch_sources(
  HOST   arch.cpp dspark.cpp dspark_block.cpp
  DEVICE layers.cpp head.cpp moe.cpp attn.cpp attn_host.cpp model.cpp dspark_gpu.cpp
  SERVE  serve.cpp)
