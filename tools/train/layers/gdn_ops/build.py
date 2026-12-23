#!/usr/bin/env python3
"""Build (and optionally GPU-test) the gated-delta SYCL extension with torch's JIT loader.

Compile needs icpx on PATH and CXX=icpx; it does not need a card. The GPU test (--test) launches
a kernel and so needs card 4 under gpu4.lock. Do NOT source oneAPI setvars.sh: it puts the system
oneAPI runtime ahead of torch's bundled runtime and breaks `import torch` (urKernelSetArgLocal).
"""
import argparse, os, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
BUILD_DIR = os.path.join(HERE, "build")


def build():
    import torch  # noqa: F401  (import before the extension so its runtime loads first)
    from torch.utils.cpp_extension import load
    os.makedirs(BUILD_DIR, exist_ok=True)
    t0 = time.time()
    mod = load(
        name="gdn_probe",
        sources=[os.path.join(HERE, "csrc", "probe.sycl")],
        with_sycl=True,
        extra_cflags=["-O3", "-std=c++20"],
        # Disable range rounding: its helper (sycl::detail::reportAdjustedRange) is newer than
        # torch 2.15's bundled sycl runtime, so a rounded-range parallel_for fails to load.
        extra_sycl_cflags=["-std=c++20", "-fsycl-range-rounding=disable"],
        build_directory=BUILD_DIR,
        verbose=True,
    )
    print(f"[build] ok in {time.time() - t0:.0f}s: {mod}", flush=True)
    return mod


def test(mod):
    import torch
    x = torch.arange(16, device="xpu", dtype=torch.float32)
    y = mod.add_scalar(x, 2.5)
    torch.xpu.synchronize()
    exp = x + 2.5
    err = (y - exp).abs().max().item()
    ok = err == 0.0
    print(f"[test] add_scalar max_err={err} -> {'OK' if ok else 'FAIL'}", flush=True)
    return ok


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", action="store_true", help="also launch the kernel on card (needs gpu4.lock)")
    a = ap.parse_args()
    mod = build()
    if a.test:
        sys.exit(0 if test(mod) else 1)
