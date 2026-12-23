# Changed by khr0za.
# nemochonk: NemoChonk-Nano-95B-A7B (gated delta blocks, sparse attention, 512 latent MXFP4 experts) from a nemochonk-mxfp4-v1 pack.
xenithium_arch_sources(
  HOST   arch.cpp
  DEVICE model.cpp
  SERVE  serve.cpp)
