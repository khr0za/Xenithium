# glm_dsa: GLM-5.3 744B (MLA + DSA lightning indexer on all 78 trunk layers, 3 dense FFN + 75 MoE layers with
# 256 routed XIQ experts and 1 shared expert, plain RMSNorm residual; TP2/TP4/TP8).
xenithium_arch_sources(
  HOST   arch.cpp
  DEVICE layers.cpp attn.cpp ffn.cpp lm_head.cpp moe_set.cpp model.cpp
  SERVE  serve.cpp)
