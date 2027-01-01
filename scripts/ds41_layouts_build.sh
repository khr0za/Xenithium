#!/usr/bin/env bash
# The two builds for scripts/ds41_layouts.py on core5, on the CPU only: ROOT/src/ds41-layouts and ds41-layouts-before
# to ROOT/build. Safe to run again. src/arch/deepseek41/PP2.md, "GPU test", has the steps before and after it.
#   scripts/ds41_layouts_build.sh ROOT
cd "${1:?usage: $0 ROOT}" || exit 1
taskset -pc 0-23,48-71,96-119,144-167 $$ >/dev/null  # the CPUs of the earlier builds and runs
source /opt/intel/oneapi/setvars.sh --force >/dev/null 2>&1
export PATH=/opt/intel/oneapi/compiler/2026.2/bin:$PATH
DNNL=/opt/intel/oneapi/dnnl/2026.1
for name in ds41-layouts ds41-layouts-before; do
  [ -f "build/$name/build.ninja" ] || cmake -G Ninja -S "src/$name" -B "build/$name" -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_CXX_COMPILER=/opt/intel/oneapi/compiler/2026.2/bin/icpx -DXENITHIUM_LINK_JOBS=24 \
    -DXENITHIUM_DNNL=$DNNL/lib/libdnnl.so -DXENITHIUM_DNNL_INCLUDE=$DNNL/include || exit 1
  nice -n 15 cmake --build "build/$name" -j 48 \
    --target blueshift-server blueshift-bake xenithium-test-mate-ob xenithium-test-wire || exit 1
done
