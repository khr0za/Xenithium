# Changed by khr0za.
# The engine's libraries, in layer order (a layer links only the ones above it):
#
#   xenithium_util        JSON, HTTP client helpers, image input (PNG / JPEG / data URLs), card specs host
#   xenithium_settings    the settings catalog, rules, checks, resolver and what is generated from them host
#   xenithium_text        tokenizer, Unicode, Jinja, chat formats + parsers            host
#   xenithium_serve       core (engine interface, batch engine, sampler) + HTTP server host
#   xenithium_eval        log-prob records, the KL gate                                 host
#   xenithium_pack        weight packers + exact host references (src/kernels)          host
#   xenithium_model       checkpoint, config, placement, the arch registry + HOST arch code   host
#   xenithium_memory      the memory calculator: free VRAM / RAM, a load's demand fitted, findings host
#   xenithium_rt          Level Zero devices, queues, the two-card fabric               SYCL
#   xenithium_kernels(_xl) the kernels (src/kernels/CMakeLists.txt)                     SYCL
#   xenithium_arch        DEVICE arch code: loaders, each arch's Model                  SYCL
#   xenithium_gpu_engine  SERVE arch code: StepModel adapters + serving backends        SYCL
#   xenithium_quant(_gpu) the offline bake's calibration and AutoRound                  host / SYCL
#
# Archs contribute their sources through src/arch/<id>/sources.cmake (cmake/Xenithium.cmake: xenithium_arch_sources).

set(XENITHIUM_ARCHS common qwen38 qwen35 llama flint muse_glimmer glm53 deepseek4 deepseek41 inkling2 nemochonk CACHE INTERNAL "arch modules under src/arch/")
foreach(arch IN LISTS XENITHIUM_ARCHS)
  include(arch/${arch}/sources.cmake)
endforeach()

# ---- host libraries --------------------------------------------------------------------------------------------------
add_library(xenithium_util STATIC util/json.cpp util/http.cpp util/image.cpp util/image_png.cpp util/image_jpeg.cpp
            util/fetch.cpp util/tls.cpp util/video.cpp util/cards.cpp util/sha256.cpp  # media URLs (https by the system's OpenSSL, loaded with dlopen)
            util/workers.cpp)  # host threads for the media path's rows
xenithium_host(xenithium_util)
target_link_libraries(xenithium_util PUBLIC ${CMAKE_DL_LIBS} Threads::Threads)

# The settings catalog (every server setting as data), its rules and checks, the settings-file resolver and what is
# generated from them (flags, help, docs tables, schema). Host only, std + JSON only: what it needs from the archs arrives
# as data (settings::Profile) through the arch registry.
add_library(xenithium_settings STATIC
  settings/catalog.cpp settings/names.cpp settings/check.cpp settings/profile.cpp settings/rules.cpp settings/env_file.cpp settings/resolve.cpp settings/render.cpp settings/docs.cpp settings/state_dir.cpp
  settings/catalog/model_network.cpp settings/catalog/capacity.cpp settings/catalog/speculative.cpp settings/catalog/prompt.cpp
  settings/catalog/numerics.cpp settings/catalog/trained_select.cpp settings/catalog/sampling.cpp settings/catalog/queue.cpp
  settings/catalog/runtime.cpp settings/catalog/diagnostics.cpp settings/catalog/adapters.cpp)
xenithium_host(xenithium_settings)
target_link_libraries(xenithium_settings PUBLIC xenithium_util)

add_library(xenithium_text STATIC
  text/tokenizer.cpp text/unicode.cpp text/json_constraint.cpp text/jinja.cpp text/chat_registry.cpp
  text/chat/request.cpp text/chat/template_qwen38.cpp text/chat/template_nanbeige.cpp text/chat/template_flint.cpp text/chat/template_qwen4.cpp
  text/chat/template_glm53.cpp text/chat/template_inkling2.cpp
  text/chat/parse_args.cpp text/chat/parser_qwen3.cpp text/chat/parser_glm47.cpp text/chat/parser_deepseek41.cpp text/chat/parser_muse_glimmer.cpp
  text/chat/formats.cpp)
xenithium_host(xenithium_text)
target_link_libraries(xenithium_text PUBLIC xenithium_util)

add_library(xenithium_serve STATIC core/engine.cpp core/sampler.cpp core/stub_engine.cpp core/suffix_drafter.cpp core/batch_engine.cpp core/batch_engine_store.cpp core/kv_store.cpp server/http.cpp server/server.cpp
            server/placeholder_literals.cpp server/responses.cpp  # /v1/responses
            server/api_keys.cpp server/request_log.cpp server/alerts.cpp server/engine_api.cpp  # the console's /xenithium/v1 endpoints
            server/request_timings.cpp  # per-request times: the requests log and the answers' `timings`
            server/local_caller.cpp)  # who on loopback is this machine's own program
xenithium_host(xenithium_serve)
target_link_libraries(xenithium_serve PUBLIC xenithium_text Threads::Threads)

add_library(xenithium_eval STATIC eval/logprobs.cpp eval/reference.cpp eval/kld_file.cpp)
xenithium_host(xenithium_eval)
target_link_libraries(xenithium_eval PUBLIC xenithium_util)

add_library(xenithium_model STATIC
  model/checkpoint.cpp model/adapter.cpp model/bulk_read.cpp model/row_reader.cpp model/route_counts.cpp model/route_record.cpp model/placement.cpp model/expert_cache.cpp model/config.cpp model/registry.cpp model/arch_settings.cpp model/vision.cpp
  model/ocast.cpp  # activation-steering bundles (--steering)
  model/linear_form.cpp  # a Linear as the checkpoint stores it (BF16, FP8, NVFP4)
  model/weights_id.cpp  # GET /v1/models/{id} weights_id
  model/gguf.cpp model/gguf_dequant.cpp
  model/basalt.cpp  # the Inkling 2 .basalt pack (arch inkling2)
  load/dense_layout.cpp
  ${XENITHIUM_ARCH_HOST})
xenithium_host(xenithium_model)
target_link_libraries(xenithium_model PUBLIC xenithium_util xenithium_settings xenithium_pack Threads::Threads)

# The memory calculator: the memory a machine has (sysman, loaded with dlopen; /proc/meminfo), a load's demand fitted
# into it, the plan's findings, words and JSON. The server's --plan and every front end use it.
add_library(xenithium_memory STATIC memory/available.cpp memory/fit.cpp memory/text.cpp memory/json.cpp)
xenithium_host(xenithium_memory)
target_link_libraries(xenithium_memory PUBLIC xenithium_util xenithium_settings ${CMAKE_DL_LIBS})

# ---- device libraries ------------------------------------------------------------------------------------------------
add_library(xenithium_rt STATIC rt/l0.cpp rt/device.cpp rt/fabric.cpp rt/card.cpp)
xenithium_sycl(xenithium_rt)
target_link_libraries(xenithium_rt PUBLIC xenithium_util Threads::Threads)

add_subdirectory(kernels)

add_library(xenithium_arch STATIC ${XENITHIUM_ARCH_DEVICE} load/dense_store.cpp)
xenithium_sycl(xenithium_arch)
target_link_libraries(xenithium_arch PUBLIC xenithium_rt xenithium_model xenithium_kernels)

add_library(xenithium_gpu_engine STATIC ${XENITHIUM_ARCH_SERVE} serve/backend.cpp serve/registry.cpp)
xenithium_sycl(xenithium_gpu_engine)
target_link_libraries(xenithium_gpu_engine PUBLIC xenithium_arch xenithium_serve xenithium_memory)

# ---- offline bake ----------------------------------------------------------------------------------------------------
# Calibration mix (native parquet / snappy / JSON readers), AutoRound tuning of the routed experts on the cards and / or
# the CPU, baked engine-native weights + an AutoRound export.
add_library(xenithium_quant STATIC quant/parquet.cpp quant/calib.cpp quant/autoround.cpp quant/export.cpp quant/nvfp4.cpp)
xenithium_host(xenithium_quant)
target_compile_options(xenithium_quant PRIVATE -O3)
target_link_libraries(xenithium_quant PUBLIC xenithium_text Threads::Threads)

# The AutoRound GPU worker (SYCL kernels). Precise fp and IEEE fp32 division on the device (by default device division
# is approximate even under -fp-model=precise): the quantiser's w / s must round
# like the host's, or codes flip at the boundaries.
add_library(xenithium_quant_gpu STATIC quant/autoround_gpu.cpp)
xenithium_sycl(xenithium_quant_gpu)
target_compile_options(xenithium_quant_gpu PRIVATE -O3 -fp-model=precise -foffload-fp32-prec-div)
# AOT compiles the device code when the executable links, and the division precision is chosen there: without this on
# the link line the compile flag above has no effect.
target_link_options(xenithium_quant_gpu INTERFACE -foffload-fp32-prec-div)
target_link_libraries(xenithium_quant_gpu PUBLIC xenithium_quant)
