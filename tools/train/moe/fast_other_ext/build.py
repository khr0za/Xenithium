#!/usr/bin/env python3
"""Build fast_other_ext.so (ESIMD kernels for Qwen4-35B non-expert/non-GDN ops)."""
import os
import time

HERE = os.path.dirname(os.path.abspath(__file__))
BUILD_DIR = os.path.join(HERE, "build")


def load_ext(verbose=True):
    os.environ["TORCH_XPU_ARCH_LIST"] = "bmg"
    import torch  # noqa: F401
    from torch.utils.cpp_extension import load
    os.makedirs(BUILD_DIR, exist_ok=True)
    t0 = time.time()
    mod = load(
        name="fast_other_ext",
        sources=[os.path.join(HERE, "csrc", "fast_other.sycl")],
        with_sycl=True,
        extra_cflags=["-O3", "-std=c++20"],
        extra_sycl_cflags=["-std=c++20", "-fsycl-range-rounding=disable"],
        build_directory=BUILD_DIR,
        verbose=verbose,
    )
    if verbose:
        print(f"[build-fast-other] ok in {time.time() - t0:.0f}s: {mod}", flush=True)
    return mod


if __name__ == "__main__":
    load_ext()
