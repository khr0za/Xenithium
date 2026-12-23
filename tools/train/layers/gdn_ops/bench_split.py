#!/usr/bin/env python3
"""Within-core timing split for the gated-delta operator on one card.

Answers one question before the SYCL kernel is written: inside the gated-delta core, how much
time is the sequential scan (_scan, many tiny launches) versus the parallel preprocess
(_preprocess, big FP32 materializations)? That decides what the kernel must replace.

Times, for the 27B linear-layer shapes at the real sequence length, on XPU, BF16 inputs:
  - full gated_delta_net forward
  - _preprocess alone
  - _scan alone (given preprocessed tensors)
  - full forward + backward
Each is warmed up and timed with a per-iteration torch.xpu.synchronize() (an async-enqueue
backlog gives bogus times otherwise). Run under the card-4 lock; set ZE_AFFINITY_MASK=4.
"""
import argparse
import time

import torch

from gdn import _preprocess, _scan, gated_delta_net

# (num_k_heads, num_v_heads, head_k_dim, head_v_dim)
SHAPES = {"27b": (16, 48, 128, 128), "35b": (16, 32, 128, 128)}


def make_inputs(shape, B, T, device, dtype):
    nk, nv, dk, dv = SHAPES[shape]
    g = torch.Generator(device=device).manual_seed(0)
    r = lambda *s: torch.randn(*s, device=device, dtype=torch.float32, generator=g)
    query = r(B, T, nk, dk).to(dtype)
    key = r(B, T, nk, dk).to(dtype)
    value = r(B, T, nv, dv).to(dtype)
    gate = -torch.nn.functional.softplus(r(B, T, nv)).to(dtype)
    beta = r(B, T, nv).sigmoid().to(dtype)
    return query, key, value, gate, beta


def timed(fn, iters, sync):
    fn()  # warmup
    sync()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
        sync()
    return (time.perf_counter() - t0) / iters * 1e3  # ms


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="xpu")
    ap.add_argument("--shape", default="27b", choices=list(SHAPES))
    ap.add_argument("--T", type=int, default=4096)
    ap.add_argument("--iters", type=int, default=20)
    ap.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float32"])
    a = ap.parse_args()
    dev, dtype = a.device, getattr(torch, a.dtype)
    sync = torch.xpu.synchronize if dev == "xpu" else (lambda: None)

    q0, k0, v0, g0, b0 = make_inputs(a.shape, 1, a.T, dev, dtype)
    C = 64

    pre = lambda: _preprocess(q0, k0, v0, g0, b0, C, True)
    pp = pre()[:6]  # drop the trailing shapes tuple; _scan takes the 6 tensors + initial_state
    scan = lambda: _scan(*pp, None)
    fwd = lambda: gated_delta_net(q0, k0, v0, g0, b0, chunk_size=C)

    def fwd_bwd():
        qr, kr, vr, gr, br = (x.clone().requires_grad_(True) for x in (q0, k0, v0, g0, b0))
        out, _ = gated_delta_net(qr, kr, vr, gr, br, chunk_size=C)
        out.float().pow(2).sum().backward()

    def pre_fwd_bwd():
        qr, kr, vr, gr, br = (x.clone().requires_grad_(True) for x in (q0, k0, v0, g0, b0))
        outs = _preprocess(qr, kr, vr, gr, br, C, True)
        sum(o.float().pow(2).sum() for o in outs[:6]).backward()

    t_pre = timed(pre, a.iters, sync)
    t_scan = timed(scan, a.iters, sync)
    t_fwd = timed(fwd, a.iters, sync)
    t_fb = timed(fwd_bwd, a.iters, sync)
    t_prefb = timed(pre_fwd_bwd, a.iters, sync)

    print(f"shape={a.shape} T={a.T} dtype={a.dtype} iters={a.iters}")
    print(f"  _preprocess        {t_pre:8.3f} ms")
    print(f"  _scan              {t_scan:8.3f} ms   ({t_scan/t_fwd*100:4.1f}% of fwd)")
    print(f"  full forward       {t_fwd:8.3f} ms")
    print(f"  forward+backward   {t_fb:8.3f} ms   (backward approx {t_fb - t_fwd:7.3f} ms)")
    print(f"  preprocess fwd+bwd {t_prefb:8.3f} ms   (preprocess backward is most of this)")
    print(f"  pre+scan sum       {t_pre+t_scan:8.3f} ms  (standalone, overlaps in real fwd)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
