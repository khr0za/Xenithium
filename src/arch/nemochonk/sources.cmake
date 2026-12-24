# Changed by khr0za.
# nemochonk: Mistral 5 Nano (NemoChonk-Nano-95B-A7B-Preview)
xenithium_arch_sources(
  HOST   arch.cpp image.cpp settings.cpp
  DEVICE kernels.cpp prefill_kernels.cpp model.cpp vision.cpp kv_store.cpp
  SERVE  serve.cpp)
