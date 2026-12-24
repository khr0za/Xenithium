# Changed by khr0za.
# muse_glimmer: Muse Glimmer 1.5: the arch module, its CPU reference and its image input; its runtime is qwen35's (src/arch/qwen35/serve.cpp).
xenithium_arch_sources(
  HOST   arch.cpp reference.cpp settings.cpp vision.cpp
  DEVICE vision_tower.cpp)
