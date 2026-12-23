#!/usr/bin/env python3
"""Build the BF16 MoE experts SYCL extension with torch's JIT loader.

Compile needs icpx on PATH and CXX=icpx; it does not need a card. Do NOT source
oneAPI setvars.sh: it puts the system oneAPI runtime ahead of torch's bundled
runtime and breaks `import torch`. See the core5-torch-sycl-extension-recipe.

    PATH=/opt/intel/oneapi/compiler/2026.2/bin:$PATH CXX=icpx CC=icx \
        python build.py           # compile only
"""
import os
import time

HERE = os.path.dirname(os.path.abspath(__file__))
BUILD_DIR = os.path.join(HERE, "build")


def load_ext(verbose=True):
    import torch  # noqa: F401  import before the extension so its runtime loads first
    from torch.utils.cpp_extension import load
    os.makedirs(BUILD_DIR, exist_ok=True)
    t0 = time.time()
    mod = load(
        name="moe_experts_xpu_ext",
        sources=[os.path.join(HERE, "csrc", "experts.sycl")],
        with_sycl=True,
        extra_cflags=["-O3", "-std=c++20"],
        extra_sycl_cflags=["-std=c++20", "-fsycl-range-rounding=disable"],
        build_directory=BUILD_DIR,
        verbose=verbose,
    )
    if verbose:
        print(f"[build] ok in {time.time() - t0:.0f}s: {mod}", flush=True)
    return mod


_XMX_BUILD = os.path.join(HERE, "build_xmx")


def load_xmx(verbose=True):
    """Build the ESIMD XMX (DPAS) experts extension. ESIMD builds under the same
    JIT recipe; the matrix engine is enabled by the SYCL_ESIMD_KERNEL attribute
    and <sycl/ext/intel/esimd.hpp>, no AOT flags needed."""
    import torch  # noqa: F401
    from torch.utils.cpp_extension import load
    os.makedirs(_XMX_BUILD, exist_ok=True)
    t0 = time.time()
    mod = load(
        name="moe_experts_xmx_ext",
        sources=[os.path.join(HERE, "csrc", "experts_xmx.sycl")],
        with_sycl=True,
        extra_cflags=["-O3", "-std=c++20"],
        # JIT (spir64): compile the ESIMD device code to SPIR-V and let the
        # runtime lower it for bmg at load. The AOT gen compiler (ocloc) crashes
        # on this ESIMD kernel under the default multi-target + auto-large-GRF.
        extra_sycl_cflags=["-std=c++20", "-fsycl-range-rounding=disable",
                           "-fsycl-targets=spir64"],
        build_directory=_XMX_BUILD,
        verbose=verbose,
    )
    if verbose:
        print(f"[build-xmx] ok in {time.time() - t0:.0f}s: {mod}", flush=True)
    return mod


if __name__ == "__main__":
    import sys
    if "--xmx" in sys.argv:
        load_xmx()
    else:
        load_ext()
