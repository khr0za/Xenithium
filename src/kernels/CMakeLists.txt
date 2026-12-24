# Changed by khr0za.
# Kernels, one block per family (the directory under src/kernels/ and include/xenithium/kernels/). A new kernel = its
# .cpp in the family's list: SOURCES (128 GRF), XL (only kernels that spill at 128 GRF) or REF (exact host references).
#
# Why two device libraries: the grf_size<256> kernel property does not reach ESIMD kernels under AOT (every kernel
# compiled at 128 GRF), so the 256-GRF kernels live in a library whose device image is compiled with -doubleGRF; the
# other kernels keep 128 GRF. Only kernels that spill at 128 belong in XL: at 256 a kernel gets half the threads per EU,
# which slows a kernel that does not spill. Both libraries are shared: their device code is compiled once per build.

xenithium_kernel_family(gemm
  SOURCES int8_gemm.cpp w4a16_gemm.cpp dense.cpp pf_dense.cpp w8g32.cpp nvfp4.cpp mlp.cpp w4kn_rows.cpp lora.cpp block_scaled.cpp
  XL      w4a16_rows.cpp onednn_pf.cpp w8g32_pf_xl.cpp nvfp4_pf_xl.cpp
  REF     lora_ref.cpp)
xenithium_kernel_family(attention
  SOURCES gqa.cpp gqa_sel.cpp qsa.cpp kv_copy.cpp mla.cpp csa.cpp csa_proj.cpp csa_index.cpp inkling2.cpp
  XL      gqa_rows.cpp gqa_staged.cpp gqa_fa.cpp gqa_seg.cpp gqa_sdpa.cpp qsa_pf_xmx.cpp csa_pf_attn.cpp
  REF     qsa_ref.cpp mla_ref.cpp csa_ref.cpp)
xenithium_kernel_family(linear_attention
  SOURCES gdn.cpp gdn_rows.cpp gdn_core8.cpp kda.cpp
  XL      gdn_scan.cpp gdn_core16.cpp gdp_rows.cpp
  REF     kda_ref.cpp)
xenithium_kernel_family(moe
  SOURCES moe.cpp moe_rows.cpp moe_aff.cpp moe_fp8.cpp moe_i8.cpp moe_iq.cpp moe_pairs.cpp inkling2.cpp
  XL      moe_rows_gu.cpp moe_aff_rows.cpp moe_iq_rows.cpp moe_rows_fp8_blk.cpp
  REF     moe_cpu.cpp fp8_experts.cpp i8_experts.cpp i8g32_experts.cpp moe_iq_ref.cpp moe_cpu_iq.cpp inkling2_ref.cpp tp_blob.cpp)
# the IQ MoE kernels keep the written order of their products and sums (no reassociation; contraction stays): a row has
# the same bits in every kernel that computes it (moe_iq.cpp, "one row, the same bits")
set_source_files_properties(${CMAKE_CURRENT_SOURCE_DIR}/moe/moe_iq.cpp PROPERTIES COMPILE_OPTIONS "-fno-associative-math")
xenithium_kernel_family(residual
  SOURCES rmsnorm.cpp hc.cpp hc_fused.cpp hc_steer.cpp hc_steer_ref.cpp mhc.cpp inkling2.cpp
  REF     mhc_ref.cpp)
xenithium_kernel_family(embed
  SOURCES embed_aff.cpp ple.cpp engram.cpp
  REF     ple_ref.cpp engram_ref.cpp)
xenithium_kernel_family(head
  SOURCES head.cpp logprob.cpp inkling2.cpp)
xenithium_kernel_family(drafter
  SOURCES mtp.cpp dflash.cpp dspine.cpp dspark.cpp)
xenithium_kernel_family(comm
  SOURCES wire.cpp copy.cpp xgmi_keepalive.cpp read_rate.cpp)
xenithium_kernel_family(encoder
  SOURCES vit.cpp
  XL      vit_onednn.cpp vit_attn_xmx.cpp
  REF     vit_ref.cpp)
# the vision encoder's own kernels keep the header's rounding points on the card (no contraction / reassociation)
set_source_files_properties(${CMAKE_CURRENT_SOURCE_DIR}/encoder/vit.cpp PROPERTIES COMPILE_OPTIONS "-fp-model=precise")
# The 8-bit experts' kernels (moe/moe_fp8.cpp, moe/moe_i8.cpp) are compiled with -fp-model=precise. Every other kernel
# file except encoder/vit.cpp has the compiler's default, the fast floating point.
# Why: these kernels keep their written order (the scaled k sums, silu) in every row tier's instance. The fast floating
# point groups products per instance, and a row's bits must not depend on the tier, the launch or the step's row count
# that carries it (gate xenithium-test-moe-fp8: the kernel gates against the host references, the row-count gate).
# The flag covers these two files only, so it costs nothing elsewhere. Their sums are DPAS chains and fmas the code
# already orders, so the fast floating point may give the same bits there. No GPU gate has shown that yet.
# XENITHIUM_W8_FP_FAST=ON compiles the two files on the fast floating point, to run that gate on it and to measure the
# difference. Keep it OFF for a build that serves until the gate passes with it ON.
# The Inkling 2 kernels are compiled with -fp-model=precise for the same reason: the dense and head kernels have a T = 1
# instance and a T > 1 instance, and a verify window's rows must have the bits of single-row decode
# (blueshift-inkling2-quality --parity).
set_source_files_properties(${CMAKE_CURRENT_SOURCE_DIR}/gemm/block_scaled.cpp ${CMAKE_CURRENT_SOURCE_DIR}/head/inkling2.cpp
                            ${CMAKE_CURRENT_SOURCE_DIR}/moe/inkling2.cpp ${CMAKE_CURRENT_SOURCE_DIR}/attention/inkling2.cpp
                            ${CMAKE_CURRENT_SOURCE_DIR}/residual/inkling2.cpp ${CMAKE_CURRENT_SOURCE_DIR}/drafter/dspark.cpp
                            PROPERTIES COMPILE_OPTIONS "-fp-model=precise")
# the group-32 int8 and the NVFP4 GEMMs: the written order of the scaled sums in every row shape (a row's bits are the same in each)
set_source_files_properties(${CMAKE_CURRENT_SOURCE_DIR}/gemm/w8g32.cpp ${CMAKE_CURRENT_SOURCE_DIR}/gemm/w8g32_pf_xl.cpp
                            ${CMAKE_CURRENT_SOURCE_DIR}/gemm/nvfp4.cpp ${CMAKE_CURRENT_SOURCE_DIR}/gemm/nvfp4_pf_xl.cpp
                            PROPERTIES COMPILE_OPTIONS "-fp-model=precise")
option(XENITHIUM_W8_FP_FAST "The 8-bit expert kernels without -fp-model=precise (an experiment: gate xenithium-test-moe-fp8 first)" OFF)
if(NOT XENITHIUM_W8_FP_FAST)
  set_source_files_properties(${CMAKE_CURRENT_SOURCE_DIR}/moe/moe_fp8.cpp ${CMAKE_CURRENT_SOURCE_DIR}/moe/moe_i8.cpp
                              PROPERTIES COMPILE_OPTIONS "-fp-model=precise")
endif()

# Weight packers and the exact CPU references: host code shared by kernels, loaders and tests. Position-independent:
# the shared kernel library links the few packers its kernels call (bf16 conversions, the W4 row packer).
add_library(xenithium_pack STATIC pack.cpp ${XENITHIUM_KERNELS_REF})
xenithium_host(xenithium_pack)
set_target_properties(xenithium_pack PROPERTIES POSITION_INDEPENDENT_CODE ON)
# So do the runtime and utility objects: the shared kernels call l0::Queue / l0::Context (comm/wire.cpp, embed/engram.cpp).
set_target_properties(xenithium_rt xenithium_util PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_link_libraries(xenithium_pack PUBLIC Threads::Threads)  # the MoE CPU path's pool (moe/moe_cpu.cpp)

add_library(xenithium_kernels_xl SHARED ${XENITHIUM_KERNELS_XL})
target_compile_options(xenithium_kernels_xl PRIVATE ${XENITHIUM_SYCL_FLAGS})
target_link_options(xenithium_kernels_xl PRIVATE -fsycl -fsycl-max-parallel-link-jobs=${XENITHIUM_LINK_JOBS} "-fsycl-targets=${XENITHIUM_SYCL_TARGET}"
                    "-Xsycl-target-backend=${XENITHIUM_SYCL_TARGET}" "-device ${XENITHIUM_SYCL_DEVICE} -options -doubleGRF")
target_include_directories(xenithium_kernels_xl PUBLIC ${PROJECT_SOURCE_DIR}/include PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})

# Shared, so the 128-GRF device code is compiled for the card once, at this library's link. As a static library every
# SYCL executable linking it (the server, the probe, each GPU gate) ran the whole device compile again at its own link.
add_library(xenithium_kernels SHARED ${XENITHIUM_KERNELS_SOURCES})
xenithium_sycl(xenithium_kernels)
# a symbol the library needs and links from nowhere fails its link here, not the load of every binary using it
target_link_options(xenithium_kernels PRIVATE -Wl,--no-undefined)
# the families' private device headers (e.g. "gemm/w4a16_c32.hpp") are included relative to src/kernels
target_include_directories(xenithium_kernels PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(xenithium_kernels PUBLIC xenithium_rt xenithium_pack xenithium_kernels_xl)
# onednn-refactor: the W4A8 prefill GEMMs on oneDNN (gemm/onednn_pf.cpp in the XL library beside w4a16_rows.cpp, its
# caller; dnnl from $DNNLROOT when scripts/oneapi-env.sh got XEN_DNNL_ROOT, else oneAPI's)
find_library(XENITHIUM_DNNL dnnl HINTS $ENV{DNNLROOT}/lib NO_DEFAULT_PATH)  # $DNNLROOT first: oneapi-vars' CMAKE_PREFIX_PATH beats HINTS
find_library(XENITHIUM_DNNL dnnl HINTS /opt/intel/oneapi/dnnl/latest/lib REQUIRED)
get_filename_component(XENITHIUM_DNNL_DIR ${XENITHIUM_DNNL} DIRECTORY)
find_path(XENITHIUM_DNNL_INCLUDE oneapi/dnnl/dnnl.hpp HINTS ${XENITHIUM_DNNL_DIR}/../include NO_DEFAULT_PATH REQUIRED)
target_link_libraries(xenithium_kernels_xl PUBLIC ${XENITHIUM_DNNL})
# BEFORE: the headers must match the linked lib, not the oneAPI copy on CPATH
target_include_directories(xenithium_kernels_xl BEFORE PRIVATE ${XENITHIUM_DNNL_INCLUDE} ${XENITHIUM_DNNL_INCLUDE}/oneapi/dnnl)
