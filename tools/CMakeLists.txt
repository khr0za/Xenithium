# Changed by khr0za.
# Executables. SYCL unless HOST (cmake/Xenithium.cmake: xenithium_tool).

# The OpenAI-compatible server (docs/server-env.md): options, then the arch's serving backend. build_rev.cpp holds the
# checkout's `git describe` (cmake/BuildRev.cmake, refreshed at every build, rewritten only when it changes): the
# server reports it in GET /v1/models. Without a checkout (a Docker build) -DXENITHIUM_BUILD_REV=REV gives it.
set(XENITHIUM_BUILD_REV "" CACHE STRING "The revision to report when the source has no git checkout (Docker builds)")
set(XENITHIUM_BUILD_REV_CPP ${CMAKE_CURRENT_BINARY_DIR}/build_rev.cpp)
add_custom_target(xenithium-build-rev
  COMMAND ${CMAKE_COMMAND} -DSRC=${PROJECT_SOURCE_DIR} -DREV=${XENITHIUM_BUILD_REV} -DOUT=${XENITHIUM_BUILD_REV_CPP} -P ${PROJECT_SOURCE_DIR}/cmake/BuildRev.cmake
  BYPRODUCTS ${XENITHIUM_BUILD_REV_CPP}
  COMMENT "Reading the build's git revision"
  VERBATIM)
xenithium_tool(blueshift-server SOURCES server/main.cpp server/options.cpp ${XENITHIUM_BUILD_REV_CPP} LIBS xenithium_gpu_engine)
add_dependencies(blueshift-server xenithium-build-rev)

# Checkpoint catalog, arch validation and the byte budget.
xenithium_tool(blueshift-inspect HOST SOURCES inspect/main.cpp LIBS xenithium_model)

# The settings catalog's generators and gates (docs tables, the snapshot, the preset lint; docs/server-env.md).
xenithium_tool(blueshift-settings HOST SOURCES settings/main.cpp LIBS xenithium_model)

# A chat-format golden from the engine's Jinja interpreter over a checkpoint's chat template (or --check one).
xenithium_tool(blueshift-gen-chat-golden HOST SOURCES gen_chat_golden/main.cpp LIBS xenithium_model xenithium_text)

# The interactive launcher (scripts/launch.sh, docs/launcher.md): server.env settings, model pick, launch and live
# status. Host only, no curses: its own terminal layer. A library so tests/test_launch.cpp links the same code.
add_library(xenithium_launch STATIC launch/term.cpp launch/settings.cpp launch/proc.cpp launch/gpu.cpp launch/chat.cpp launch/bench.cpp launch/job.cpp launch/launching.cpp launch/app.cpp)
xenithium_host(xenithium_launch)
target_include_directories(xenithium_launch PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/launch)
target_link_libraries(xenithium_launch PUBLIC xenithium_model xenithium_memory xenithium_util Threads::Threads)
# blueshift-launch itself links the web console too (below): `--web` serves it.

# The benchmark (tools/bench/main.cpp, docs/bench.md): scenarios against any OpenAI-compatible endpoint. Host only, no
# engine code: JSON and TLS from xenithium_util. The corpus (bench/corpus/<set>/<kind>/<file>, sets engine and generic) is
# embedded through a generator built first, so the tool is one binary. A library so tests/test_bench.cpp and the launcher's Bench tab share the code.
xenithium_tool(blueshift-bench-embed HOST SOURCES bench/embed/main.cpp)
file(GLOB_RECURSE XENITHIUM_BENCH_CORPUS CONFIGURE_DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/bench/corpus/*/*/*)
set(XENITHIUM_BENCH_CORPUS_CPP ${CMAKE_CURRENT_BINARY_DIR}/bench_corpus_data.cpp)
add_custom_command(OUTPUT ${XENITHIUM_BENCH_CORPUS_CPP}
  COMMAND blueshift-bench-embed ${CMAKE_CURRENT_SOURCE_DIR}/bench/corpus ${XENITHIUM_BENCH_CORPUS_CPP}
  DEPENDS blueshift-bench-embed ${XENITHIUM_BENCH_CORPUS}
  COMMENT "Embedding the benchmark corpus")
add_library(xenithium_bench STATIC
  bench/stats.cpp bench/format.cpp bench/http_stream.cpp bench/client.cpp bench/corpus.cpp bench/prompts.cpp bench/params.cpp
  bench/counters.cpp bench/power.cpp bench/image.cpp bench/quality.cpp bench/grader.cpp bench/finance.cpp bench/session.cpp bench/report.cpp bench/mock.cpp bench/mock_endpoint.cpp bench/sim_clock.cpp bench/svg_charts.cpp
  bench/html_assets.cpp bench/html_report.cpp bench/runner.cpp bench/registry.cpp
  bench/scenarios/common.cpp bench/scenarios/decode.cpp bench/scenarios/concurrency.cpp bench/scenarios/prefill.cpp
  bench/scenarios/deep_decode.cpp bench/scenarios/turns.cpp bench/scenarios/burst.cpp bench/scenarios/late_arrival.cpp
  bench/scenarios/mixed.cpp bench/scenarios/needle.cpp bench/scenarios/repeat.cpp bench/scenarios/structured.cpp
  bench/scenarios/arrivals.cpp bench/scenarios/vision.cpp bench/scenarios/quality.cpp bench/scenarios/finance.cpp bench/scenarios/long_agents.cpp
  bench/scenarios/prefill_decode.cpp bench/scenarios/chat_sessions.cpp bench/scenarios/rag.cpp bench/scenarios/autocomplete.cpp
  bench/scenarios/tool_calls.cpp bench/scenarios/long_reply.cpp
  ${XENITHIUM_BENCH_CORPUS_CPP})
xenithium_host(xenithium_bench)
target_include_directories(xenithium_bench PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/bench)
target_link_libraries(xenithium_bench PUBLIC xenithium_util Threads::Threads)
xenithium_tool(blueshift-bench HOST SOURCES bench/main.cpp LIBS xenithium_bench)

# The web console (blueshift-launch --web, docs/launcher.md): the browser app of dashboard/console, built by npm and
# written into a C++ source by a generator, so the launcher stays one binary. Without npm (or XENITHIUM_CONSOLE=OFF) a
# one-page placeholder says how to build it; XENITHIUM_CONSOLE_DIST=DIR embeds an app built elsewhere (the Docker
# image's Node stage) without running npm. Its notices (dist/THIRD-PARTY-NOTICES.txt: the MIT and OFL texts the
# minified files no longer carry) are embedded and installed beside the binary.
option(XENITHIUM_CONSOLE "Build the web console's app into blueshift-launch (needs Node.js 20.19+ and npm at build time)" ON)
set(XENITHIUM_CONSOLE_DIST "" CACHE PATH "An already built console dist/ to embed instead of running npm")
find_program(XENITHIUM_NPM npm)
find_program(XENITHIUM_NODE node)
set(XENITHIUM_CONSOLE_SRC ${PROJECT_SOURCE_DIR}/dashboard/console)
set(XENITHIUM_CONSOLE_CPP ${CMAKE_CURRENT_BINARY_DIR}/console_assets.cpp)
xenithium_tool(blueshift-console-embed HOST SOURCES launch/web/embed/main.cpp LIBS xenithium_util)
include(GNUInstallDirs)
if(XENITHIUM_CONSOLE AND XENITHIUM_CONSOLE_DIST)
  set(XENITHIUM_CONSOLE_BUILT ${XENITHIUM_CONSOLE_DIST})
  file(GLOB_RECURSE XENITHIUM_CONSOLE_INPUTS CONFIGURE_DEPENDS ${XENITHIUM_CONSOLE_DIST}/*)
elseif(XENITHIUM_CONSOLE AND XENITHIUM_NPM AND EXISTS ${XENITHIUM_CONSOLE_SRC}/package.json)
  set(XENITHIUM_CONSOLE_BUILT ${XENITHIUM_CONSOLE_SRC}/dist)
  file(GLOB_RECURSE XENITHIUM_CONSOLE_SOURCES CONFIGURE_DEPENDS ${XENITHIUM_CONSOLE_SRC}/src/* ${XENITHIUM_CONSOLE_SRC}/public/*
       ${XENITHIUM_CONSOLE_SRC}/scripts/*)
  foreach(f index.html package.json package-lock.json vite.config.ts svelte.config.js tsconfig.json THIRD-PARTY-NOTICES.md)
    list(APPEND XENITHIUM_CONSOLE_SOURCES ${XENITHIUM_CONSOLE_SRC}/${f})
  endforeach()
  set(XENITHIUM_CONSOLE_INPUTS ${CMAKE_CURRENT_BINARY_DIR}/console_dist.stamp)
  add_custom_command(OUTPUT ${XENITHIUM_CONSOLE_INPUTS}
    COMMAND ${CMAKE_COMMAND} -DNPM=${XENITHIUM_NPM} -DNODE=${XENITHIUM_NODE} -DSRC=${XENITHIUM_CONSOLE_SRC} -DSTAMP=${XENITHIUM_CONSOLE_INPUTS}
            -P ${PROJECT_SOURCE_DIR}/cmake/ConsoleBuild.cmake
    DEPENDS ${XENITHIUM_CONSOLE_SOURCES} ${PROJECT_SOURCE_DIR}/cmake/ConsoleBuild.cmake
    COMMENT "Building the web console's app (npm run build in dashboard/console)"
    VERBATIM)
else()
  if(XENITHIUM_CONSOLE)
    message(STATUS "xenithium: npm not found: blueshift-launch --web serves a placeholder page (-DXENITHIUM_NPM=/path/to/npm builds the app)")
  endif()
endif()
if(XENITHIUM_CONSOLE_BUILT)
  add_custom_command(OUTPUT ${XENITHIUM_CONSOLE_CPP}
    COMMAND blueshift-console-embed ${XENITHIUM_CONSOLE_BUILT} ${XENITHIUM_CONSOLE_CPP}
    DEPENDS blueshift-console-embed ${XENITHIUM_CONSOLE_INPUTS}
    COMMENT "Embedding the web console's app")
  install(FILES ${XENITHIUM_CONSOLE_BUILT}/THIRD-PARTY-NOTICES.txt DESTINATION ${CMAKE_INSTALL_DOCDIR} RENAME console-THIRD-PARTY-NOTICES.txt)
else()
  add_custom_command(OUTPUT ${XENITHIUM_CONSOLE_CPP}
    COMMAND blueshift-console-embed --placeholder ${CMAKE_CURRENT_SOURCE_DIR}/launch/web/placeholder ${XENITHIUM_CONSOLE_CPP}
    DEPENDS blueshift-console-embed ${CMAKE_CURRENT_SOURCE_DIR}/launch/web/placeholder/index.html
    COMMENT "Embedding the web console's placeholder page")
endif()
add_library(xenithium_console STATIC
  launch/web/json_out.cpp launch/web/http_server.cpp launch/web/router.cpp launch/web/sse.cpp launch/web/events.cpp
  launch/web/upstream.cpp launch/web/engine_client.cpp launch/web/store.cpp launch/web/logbook.cpp launch/web/request_lines.cpp
  launch/web/activity.cpp
  launch/web/alerts.cpp launch/web/models.cpp launch/web/server_control.cpp launch/web/engine_relay.cpp launch/web/access.cpp
  launch/web/admin_token.cpp launch/web/assets.cpp launch/web/proxy.cpp launch/web/machine.cpp launch/web/console.cpp
  launch/web/modules.cpp launch/web/routes_access.cpp launch/web/routes_engine.cpp launch/web/routes_events.cpp
  launch/web/routes_machine.cpp launch/web/routes_server.cpp launch/web/routes_logs.cpp launch/web/routes_settings.cpp
  launch/web/routes_presets.cpp launch/web/routes_power.cpp launch/web/routes_keys.cpp launch/web/routes_bench.cpp
  launch/web/routes_lab.cpp launch/web/run.cpp
  launch/web/secrets.cpp launch/web/local_day.cpp launch/web/tariff.cpp launch/web/energy_meter.cpp launch/web/energy_log.cpp launch/web/energy_account.cpp
  launch/web/power_report.cpp launch/web/power_alerts.cpp launch/web/power_monitor.cpp launch/web/keys_file.cpp
  launch/web/catalogue.cpp launch/web/browser_values.cpp launch/web/settings_files.cpp launch/web/shipped_presets.cpp launch/web/plan_runner.cpp launch/web/preset_shelf.cpp launch/web/settings_status.cpp
  launch/web/engine_facts.cpp launch/web/job_runner.cpp launch/web/job_server.cpp launch/web/bench_endpoint.cpp launch/web/bench_spec.cpp launch/web/bench_steps.cpp
  launch/web/bench_presets.cpp launch/web/bench_record.cpp launch/web/bench_runs.cpp launch/web/bench_bands.cpp launch/web/bench_job.cpp
  launch/web/lab_store.cpp launch/web/lab_experiment.cpp
  ${XENITHIUM_CONSOLE_CPP} ${XENITHIUM_BUILD_REV_CPP})
xenithium_host(xenithium_console)
add_dependencies(xenithium_console xenithium-build-rev)
target_include_directories(xenithium_console PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/launch/web)
target_link_libraries(xenithium_console PUBLIC xenithium_launch xenithium_serve xenithium_bench xenithium_util Threads::Threads)
xenithium_tool(blueshift-launch HOST SOURCES launch/main.cpp LIBS xenithium_console)

# Downstream gate: GSM8K / HumanEval / needle against a running server.
xenithium_tool(blueshift-evalrun HOST SOURCES evalrun/main.cpp LIBS xenithium_quant xenithium_util Threads::Threads)

# The host side of the KL gate: the reference dumps, dump vs dump comparison.
xenithium_tool(blueshift-kl HOST SOURCES kl/main.cpp LIBS xenithium_eval)

# Inkling 2 Mini on one card: the full-vocabulary KLD against llama.cpp's BF16 base by Basalt's rule, the verify-window
# parity, the card-vs-host-reference diff and pp / tg timing (tools/inkling2_quality/main.cpp).
xenithium_tool(blueshift-inkling2-quality SOURCES inkling2_quality/main.cpp LIBS xenithium_gpu_engine xenithium_eval)
target_include_directories(blueshift-inkling2-quality PRIVATE ${PROJECT_SOURCE_DIR}/src)  # arch/inkling2/dspark_hook.hpp

xenithium_tool(blueshift-quant HOST SOURCES quant/main.cpp LIBS xenithium_model)

# The GLM-5.3-Flash MTP sidecar: block 45 from the GGUF, its routed experts stored again as IQ4_XS / Q6_K (arch/glm53/mtp_drafter.hpp).
xenithium_tool(blueshift-glm53-mtp-pack HOST SOURCES glm53_mtp_pack/main.cpp LIBS xenithium_model Threads::Threads)
target_compile_options(blueshift-glm53-mtp-pack PRIVATE -O3)

# Offline bake (docs: references/offline-bake.md in the engine skill).
option(XENITHIUM_BAKE_GGUF_ONLY "Build blueshift-bake with the host-only GGUF packers" OFF)
set(gguf_packers bake/gguf_pack.cpp bake/gguf_pack_ds4.cpp bake/gguf_pack_ds41.cpp)
if(XENITHIUM_BAKE_GGUF_ONLY)
  xenithium_tool(blueshift-bake HOST SOURCES bake/main.cpp ${gguf_packers} LIBS xenithium_model)
  target_compile_definitions(blueshift-bake PRIVATE XENITHIUM_BAKE_GGUF_ONLY)
else()
  xenithium_tool(blueshift-bake
    SOURCES bake/main.cpp bake/synth.cpp bake/experts.cpp bake/ple.cpp bake/calib_run.cpp bake/assemble.cpp bake/mtp.cpp bake/head.cpp bake/prompts.cpp bake/dense.cpp bake/dense_nvfp4.cpp ${gguf_packers}
    LIBS xenithium_quant_gpu xenithium_quant xenithium_arch xenithium_model xenithium_eval)
endif()

# Host reference of the MTP drafter, scored on the target's hiddens (probe --hidden-out).
xenithium_tool(blueshift-mtp-ref SOURCES mtp_ref/main.cpp LIBS xenithium_kernels xenithium_model)
target_compile_options(blueshift-mtp-ref PRIVATE -O3)

# Offline scoring of prefill routing predictors on a probe --pf-route-trace capture.
xenithium_tool(blueshift-lookahead HOST SOURCES lookahead/main.cpp LIBS xenithium_model)
target_compile_options(blueshift-lookahead PRIVATE -O3)

# Replays recorded decode routes through the live exchange's policy (model::Placement): the hit rate for each copy limit.
xenithium_tool(blueshift-xchg-replay HOST SOURCES probe/xchg_replay.cpp LIBS xenithium_model)

# Benchmarks and gates on the cards: one subcommand per op / model (tools/probe/main.cpp lists them).
xenithium_tool(blueshift-probe
  SOURCES probe/main.cpp probe/flags.cpp probe/moe.cpp probe/wirelat.cpp probe/launch.cpp probe/gdn.cpp probe/qsa.cpp probe/ple.cpp probe/model.cpp probe/pf_graphs.cpp probe/mtp.cpp probe/seqs.cpp probe/serve.cpp
          probe/prefix.cpp probe/qwen35.cpp probe/qwen35_mlp_split.cpp probe/qwen35_gdn.cpp probe/qwen35_attn.cpp probe/qwen35_model.cpp probe/qwen35_dflash.cpp probe/tune.cpp
          probe/qwen35_prefix.cpp probe/qwen35_select.cpp probe/qwen35_headx.cpp probe/llama.cpp probe/flint.cpp probe/muse.cpp probe/rank.cpp probe/dflash38.cpp probe/glm53.cpp probe/deepseek41.cpp
  LIBS xenithium_kernels xenithium_arch xenithium_eval xenithium_gpu_engine)
