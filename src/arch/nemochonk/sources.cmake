# nemochonk: Mistral 5 Nano (NemoChonk-Nano-95B-A7B-Preview)
xenithium_arch_sources(
  HOST   arch.cpp settings.cpp
  DEVICE kernels.cpp prefill_kernels.cpp model.cpp
  SERVE  serve.cpp)
