#!/usr/bin/env python3
"""Check core_fn against the transformers scan with autograd (output, five gradients), and time it.

--device cpu: FP64 for both sides, so the check is of the logic. --device xpu: BF16 inputs as in
training, against the transformers code in FP32; needs card 4 below gpu4.lock.
"""
import argparse
import sys

import torch
from transformers.models.qwen3_5.modeling_qwen3_5 import torch_chunk_gated_delta_rule as reference

import gdn
import scan_fn
from core_fn import gated_delta_core
from test_scan_fn import SHAPES, ms

NAMES = ("query", "key", "value", "g", "beta")


def inputs(shape, B, T, dev, dtype):
    nk, nv, dk, dv = SHAPES[shape]
    gen = torch.Generator(device=dev).manual_seed(0)
    r = lambda *s: torch.randn(*s, device=dev, generator=gen)
    # slow decay for half of the heads, so that the state lives across chunks
    gate = -torch.nn.functional.softplus(r(B, T, nv) - 6 * (torch.arange(nv, device=dev) % 2))
    return [x.to(dtype) for x in (r(B, T, nk, dk), r(B, T, nk, dk), r(B, T, nv, dv), gate, r(B, T, nv).sigmoid())]


def grads(fn, ins, do):
    xs = [x.clone().requires_grad_() for x in ins]
    out = fn(*xs)
    out = out[0] if isinstance(out, tuple) else out
    out.backward(do.to(out.dtype))
    return [out.detach()] + [x.grad for x in xs]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="xpu")
    ap.add_argument("--shapes", nargs="+", default=["27b", "35b"])
    ap.add_argument("--T", type=int, default=4096)
    ap.add_argument("--B", type=int, default=1)
    ap.add_argument("--iters", type=int, default=15)
    a = ap.parse_args()
    cpu = a.device == "cpu"
    ok = True
    if cpu:
        torch.Tensor.float = torch.Tensor.double  # the reference forces FP32 with .float()
    else:
        assert scan_fn._kernel() is not None, "no kernel: run build_recur.py"
    err = lambda x, y: ((x.double() - y.double()).norm() / y.double().norm()).item()
    show = lambda t, e: print(f"  {t:34s} out {e[0]:.1e}  " + "  ".join(f"{n} {i:.1e}" for n, i in zip(NAMES, e[1:])), flush=True)
    for shape in a.shapes:
        print(f"[{shape} B{a.B} T{a.T}]")
        for dtype, tol in (((torch.float64, 1e-10),) if cpu else ((torch.float32, 1e-4), (torch.bfloat16, 1e-2))):
            ins = inputs(shape, a.B, a.T, a.device, dtype)
            do = torch.randn_like(ins[2])
            ref = grads(reference, ins, do)
            e = [err(x, y) for x, y in zip(grads(gated_delta_core, ins, do), ref)]
            show(f"core   {dtype}", e)
            show(f"stack  {dtype}", [err(x, y) for x, y in zip(grads(gdn.gated_delta_net, ins, do), ref)])
            ok &= max(e) < tol
        if not cpu:
            sync = torch.xpu.synchronize
            for name, fn in (("stack", gdn.gated_delta_net), ("core", gated_delta_core)):
                xs = [x.clone().requires_grad_() for x in ins]
                with torch.no_grad():
                    f = ms(lambda: fn(*xs), a.iters, sync)
                fb = ms(lambda: grads(fn, ins, do), a.iters, sync)
                torch.xpu.reset_peak_memory_stats()
                base = torch.xpu.memory_allocated()
                grads(fn, ins, do)
                print(f"  {name:6s} forward {f:7.2f} ms   forward+backward {fb:7.2f} ms   peak {(torch.xpu.max_memory_allocated() - base) / 2**30:.2f} GiB", flush=True)
    print("ALL OK" if ok else "OUT OF TOLERANCE")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
