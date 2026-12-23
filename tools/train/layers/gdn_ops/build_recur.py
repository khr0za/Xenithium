#!/usr/bin/env python3
"""Compile csrc/gdn_recur.sycl to build_recur/gdn_recur.so. Needs no card.

    PATH=/opt/intel/oneapi/compiler/2026.2/bin:$PATH CXX=icpx CC=icx python build_recur.py
Do not source setvars.sh (it breaks `import torch`). scan_fn.py loads the finished .so.
"""
import os

os.environ["TORCH_XPU_ARCH_LIST"] = "bmg"  # the other targets crash the ESIMD compiler
import torch  # noqa: E402,F401
from torch.utils.cpp_extension import load  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "build_recur")
os.makedirs(OUT, exist_ok=True)
load(name="gdn_recur", sources=[os.path.join(HERE, "csrc", "gdn_recur.sycl")], with_sycl=True, build_directory=OUT, verbose=True,
     extra_cflags=["-O3", "-std=c++20"], extra_sycl_cflags=["-std=c++20", "-fsycl-range-rounding=disable"])
print("[build] ok", flush=True)
