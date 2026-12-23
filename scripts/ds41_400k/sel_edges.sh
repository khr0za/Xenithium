#!/bin/bash
# usage: run.sh <source tree> <tag>. Compiles for the CPU (JIT, spir64) and runs there. No GPU is opened.
taskset -pc 0-23,48-71,96-119,144-167 $$ >/dev/null
source /opt/intel/oneapi/setvars.sh --force >/dev/null 2>&1; export PATH=/opt/intel/oneapi/compiler/2026.2/bin:$PATH
S=$1; W=$(dirname "$(readlink -f "$0")")/$2; mkdir -p "$W"; cd "$W"
sed "s#SRC/#$S/#" ../sel_edges.cpp > t.cpp
awk '/^template <int L, class Key, class Id>$/{p=1} p{print} /^void csa_select_sub/{e=1} e&&/^}$/{exit}' "$S/src/arch/deepseek41/model_group.cpp" > group_select.inc
F="-fsycl -fsycl-targets=spir64 -std=c++20 -O2 -fsycl-device-code-split=per_kernel -I. -I$S/include -I$S/src -I$S/src/kernels"
icpx $F -c t.cpp -o t.o & icpx $F -c "$S/src/kernels/attention/qsa.cpp" -o q.o & wait; ls *.o
icpx -fsycl -fsycl-targets=spir64 -fsycl-device-code-split=per_kernel t.o q.o -Wl,--unresolved-symbols=ignore-all -lze_loader -o t || exit 9
export LD_LIBRARY_PATH=/opt/intel/oneapi/compiler/2026.2/lib:/opt/intel/oneapi/tbb/latest/lib:/opt/intel/oneapi/tcm/latest/lib:/opt/intel/oneapi/umf/latest/lib
mkdir -p v; export OCL_ICD_FILENAMES=/opt/intel/oneapi/compiler/2026.2/lib/libintelocl.so OCL_ICD_VENDORS=$PWD/v/ ONEAPI_DEVICE_SELECTOR=opencl:cpu
timeout 900 stdbuf -oL ./t 2>&1 | tee result.txt; exit ${PIPESTATUS[0]}
