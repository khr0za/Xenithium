# syntax=docker/dockerfile:1.7
# Changed by khr0za.
#
# Blueshift image: builds the engine with the toolchain it is tested with (oneAPI 2026.2 DPC++, oneAPI's oneDNN, Level
# Zero + the Intel GPU user-mode driver with its OpenCL device) and ships a runtime image without the compiler.
#
#   XEN_BUILD_REV=$(git describe --always --dirty) docker compose build    (compose.yaml at the repo root; the usual way)
#   docker build -f docker/Dockerfile --build-arg XEN_BUILD_REV=$(git describe --always --dirty) -t blueshift:beta .
#
# XEN_BUILD_REV: the revision GET /v1/models reports as "build" (the context has no .git: .dockerignore); without it,
# "unknown", and a benchmark page cannot say which revision to check out.
#
# Stages: deps (compiler, oneDNN, build tools: scripts/install-deps.sh) -> console (the web console's app, Node) ->
# build (the engine with the app embedded in blueshift-launch, then the host test gates) -> runtime (SYCL runtime,
# oneDNN, Level Zero, the GPU driver, ffmpeg, the binaries, scripts/, models/presets/, docs/).
# The host supplies only the kernel driver (xe) and /dev/dri. Layout inside: /opt/xenithium is the project root
# (build/, scripts/, models/, docs/), as on the host, so scripts/start-server.sh and the launcher run unchanged.

ARG BASE=ubuntu:26.04

# ---------------------------------------------------------------- deps
FROM ${BASE} AS deps
# locked = the versions in docker/deps.lock (the tested ones); latest = the apt sources' newest
ARG XEN_DEPS=locked
# a mirror of the locked GPU-driver .deb files, tried before the PPA's file store (scripts/install-deps.sh)
ARG XEN_DEPS_MIRROR=
WORKDIR /opt/xenithium
COPY docker/keys/ docker/keys/
COPY docker/deps.lock docker/
COPY scripts/install-deps.sh scripts/
RUN XEN_DEPS=${XEN_DEPS} XEN_DEPS_MIRROR=${XEN_DEPS_MIRROR} XEN_DEPS_STRICT=1 scripts/install-deps.sh && \
    rm -rf /var/lib/apt/lists/*
# No oneCCL, by design (the two-card exchange is the engine's own): fail if anything pulls it in.
RUN if dpkg -l | grep -qi 'intel-oneapi-ccl'; then echo "oneCCL must not be in this image" >&2; exit 1; fi

# ---------------------------------------------------------------- console
# The web console's browser app (blueshift-launch --web): built here with Node, embedded into blueshift-launch by the
# build stage (XENITHIUM_CONSOLE_DIST). Only dist/ leaves this stage; Node stays out of the other images.
FROM node:22-slim AS console
WORKDIR /opt/console
COPY dashboard/console/package.json dashboard/console/package-lock.json ./
RUN npm ci --no-audit --no-fund
COPY dashboard/console/ ./
RUN npm run build && test -f dist/THIRD-PARTY-NOTICES.txt

# ---------------------------------------------------------------- build
FROM deps AS build
ARG XEN_BUILD_REV=
COPY . /opt/xenithium
COPY --from=console /opt/console/dist/ /opt/console-dist/
ENV XEN_ONEAPI=/opt/intel/oneapi/2026.2
# Same configure as scripts/build-host.sh (Release, icpx, AOT for bmg), then the host gates (ctest label host; the gpu
# gates need the cards: run scripts/test.sh on the host or in the container).
RUN bash -c 'set -euo pipefail; source scripts/oneapi-env.sh; \
      cmake -S . -B build -G Ninja -DCMAKE_CXX_COMPILER=icpx -DCMAKE_BUILD_TYPE=Release -DXENITHIUM_BUILD_REV="${XEN_BUILD_REV}" \
        -DXENITHIUM_CONSOLE_DIST=/opt/console-dist; \
      cmake --build build -j "$(nproc)"; \
      ctest --test-dir build -L host --output-on-failure'
# What the runtime image takes: the tools with the links of their old names (not the test binaries) and the kernel library they load from build/.
RUN mkdir -p /stage/build && \
    find build -maxdepth 1 \( -name 'blueshift-*' -o -type l -name 'xenithium-*' -o -type f -name '*.so' \) \
      -exec cp -a {} /stage/build/ \; && \
    ls /stage/build

# ---------------------------------------------------------------- runtime
FROM ${BASE} AS runtime
# marks this project's containers: the "containers hold the cards" checks skip them (their servers are seen as processes)
LABEL org.xenithium=1
ARG XEN_DEPS=locked
ARG XEN_DEPS_MIRROR=
WORKDIR /opt/xenithium
COPY docker/keys/ docker/keys/
COPY docker/deps.lock docker/
COPY scripts/install-deps.sh scripts/
RUN XEN_DEPS=${XEN_DEPS} XEN_DEPS_MIRROR=${XEN_DEPS_MIRROR} XEN_DEPS_STRICT=1 scripts/install-deps.sh --runtime && \
    rm -rf /var/lib/apt/lists/*
COPY --from=build /stage/build/ build/
COPY scripts/ scripts/
COPY models/presets/ models/presets/
COPY docs/server-env.md docs/launcher.md docs/bench.md docs/
COPY LICENSE NOTICE ./
# The console app's licences (MIT, OFL), as the minified files no longer carry them.
COPY --from=console /opt/console/dist/THIRD-PARTY-NOTICES.txt docs/console-THIRD-PARTY-NOTICES.txt
COPY docker/entrypoint.sh docker/healthcheck.sh docker/
# The docker client: the launcher and the scripts check which containers hold the cards, as on the host, when the
# host's socket is mounted (opt-in: compose.docker-socket.yaml); without it they report that they cannot see.
COPY --from=docker:29-cli /usr/local/bin/docker /usr/local/bin/docker
ENV XEN_ONEAPI=/opt/intel/oneapi/2026.2 ZE_ENABLE_VALIDATION_LAYER=0
# Every library the binaries and the SYCL Level Zero adapters load must resolve (a missing libumf / libhwloc makes SYCL
# report "no device" while Level Zero works), and the OpenCL ICD oneDNN builds its GPU kernels through must be there.
RUN bash -c 'set -euo pipefail; source scripts/oneapi-env.sh; \
      missing=$(ldd build/blueshift-* build/*.so "$CMPLR_ROOT"/lib/libur_adapter_level_zero*.so.0 | grep "not found" || true); \
      [[ -z "$missing" ]] || { echo "unresolved libraries:"; echo "$missing"; exit 1; }; \
      ls /etc/OpenCL/vendors/intel*.icd; \
      ldd build/blueshift-server | grep -E "dnnl|sycl"'
ENTRYPOINT ["/opt/xenithium/docker/entrypoint.sh"]
CMD ["scripts/start-server.sh"]
