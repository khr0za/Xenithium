#!/usr/bin/env python3
"""Check scan_fn.Scan against autograd of gdn._scan (output, all six gradients), and time it.

CPU: torch recurrence, FP64 logic check. XPU: the kernel, FP32, needs card 4 under gpu4.lock.
"""
import argparse
import time

import torch

import scan_fn
from gdn import _preprocess, _scan

SHAPES = {"27b": (16, 48, 128, 128), "35b": (16, 32, 128, 128)}  # nk, nv, dk, dv
NAMES = ("q", "k", "u", "kc", "a", "d")


def inputs(shape, T, dev, dtype):
    nk, nv, dk, dv = SHAPES[shape]
    g = torch.Generator(device=dev).manual_seed(0)
    r = lambda *s: torch.randn(*s, device=dev, generator=g)
    gate = -torch.nn.functional.softplus(r(1, T, nv) - 4)  # slow decay: the state must live across chunks
    p = _preprocess(r(1, T, nk, dk), r(1, T, nk, dk), r(1, T, nv, dv), gate, r(1, T, nv).sigmoid(), 64, True)
    return [x.detach().to(dtype).contiguous() for x in p[:6]]


def grads(fn, ins, do):
    xs = [x.clone().requires_grad_(True) for x in ins]
    out = fn(*xs)
    out.backward(do)
    return [out.detach()] + [x.grad for x in xs]


def ms(fn, n, sync):
    for _ in range(3):
        fn()
    sync()
    ts = []
    for _ in range(n):
        t = time.perf_counter()
        fn()
        sync()
        ts.append((time.perf_counter() - t) * 1e3)
    return sorted(ts)[n // 2]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="xpu")
    ap.add_argument("--shapes", nargs="+", default=["27b", "35b"])
    ap.add_argument("--T", type=int, default=4096)
    ap.add_argument("--iters", type=int, default=15)
    a = ap.parse_args()
    cpu = a.device == "cpu"
    sync = (lambda: None) if cpu else torch.xpu.synchronize
    dtype, tol = (torch.float64, 1e-10) if cpu else (torch.float32, 1e-5)
    if not cpu:
        assert scan_fn._kernel() is not None, "no kernel: run build_recur.py"
    ok = True
    for shape in a.shapes:
        ins = inputs(shape, a.T, a.device, dtype)
        ref_fn = lambda *x: _scan(*x, None)[0]
        do = torch.randn_like(ins[2])
        ref, got = grads(ref_fn, ins, do), grads(scan_fn.scan, ins, do)
        errs = [((x - y).norm() / x.norm()).item() for x, y in zip(ref, got)]
        ok &= max(errs) < tol
        print(f"[{shape}] rel err  out {errs[0]:.1e}  " + "  ".join(f"d{n} {e:.1e}" for n, e in zip(NAMES, errs[1:])), flush=True)
        if cpu:
            continue
        for name, fn in (("autograd of _scan", ref_fn), ("Scan", scan_fn.scan)):
            xs = [x.clone().requires_grad_(True) for x in ins]
            with torch.no_grad():
                f = ms(lambda: fn(*xs), a.iters, sync)
            outs = []

            def bwd_only():  # the backward alone: the graph is ready and the queue is empty
                torch.autograd.backward(outs.pop(), do)
            ts = []
            for _ in range(a.iters + 3):
                outs.append(fn(*xs))
                sync()
                t = time.perf_counter()
                bwd_only()
                sync()
                ts.append((time.perf_counter() - t) * 1e3)
                for x in xs:
                    x.grad = None
            print(f"    {name:18s} forward {f:7.2f} ms   backward {sorted(ts[3:])[a.iters // 2]:7.2f} ms", flush=True)
    print("ALL OK" if ok else "OUT OF TOLERANCE")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
