#!/usr/bin/env python3
"""Build the gdn_scan SYCL extension and check scan_forward against the torch gdn._scan.

Compile needs icpx on PATH + CXX=icpx (no card). The comparison launches the kernel, so it needs
card 4 under gpu4.lock. Checks, for the 27B and 35B head shapes at a real-ish sequence length:
the scan output and the final state, max abs error vs the reference _scan (both FP32).
"""
import argparse
import os
import time

HERE = os.path.dirname(os.path.abspath(__file__))
BUILD_DIR = os.path.join(HERE, "build_scan")

SHAPES = {"27b": (16, 48, 128, 128), "35b": (16, 32, 128, 128)}  # nk, nv, dk, dv


def build():
    import torch  # noqa: F401  (load torch runtime before the extension)
    from torch.utils.cpp_extension import load
    os.makedirs(BUILD_DIR, exist_ok=True)
    t0 = time.time()
    mod = load(
        name="gdn_scan",
        sources=[os.path.join(HERE, "csrc", "gdn_scan.sycl")],
        with_sycl=True,
        extra_cflags=["-O3", "-std=c++20"],
        extra_sycl_cflags=["-std=c++20", "-fsycl-range-rounding=disable"],
        build_directory=BUILD_DIR,
        verbose=True,
    )
    print(f"[build] ok in {time.time() - t0:.0f}s", flush=True)
    return mod


def make_pre(shape, B, T, device):
    """Raw inputs -> gdn._preprocess outputs (the six tensors scan_forward consumes), FP32 xpu."""
    import torch
    from gdn import _preprocess
    nk, nv, dk, dv = SHAPES[shape]
    g = torch.Generator(device=device).manual_seed(0)
    r = lambda *s: torch.randn(*s, device=device, dtype=torch.float32, generator=g)
    query, key = r(B, T, nk, dk).bfloat16(), r(B, T, nk, dk).bfloat16()
    value = r(B, T, nv, dv).bfloat16()
    gate = -torch.nn.functional.softplus(r(B, T, nv)).bfloat16()
    beta = r(B, T, nv).sigmoid().bfloat16()
    q, k, u, kc, a, cdec, _ = _preprocess(query, key, value, gate, beta, 64, True)
    d = cdec.reshape(q.shape[0], q.shape[1], q.shape[2]).contiguous()  # [B,H,NC]
    return q.contiguous(), k.contiguous(), u.contiguous(), kc.contiguous(), a.contiguous(), d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shapes", nargs="+", default=["27b", "35b"])
    ap.add_argument("--T", type=int, default=4096)
    ap.add_argument("--no-test", action="store_true", help="build only, no card")
    ap.add_argument("--bench", action="store_true", help="also time kernel vs torch _scan")
    ap.add_argument("--bwd", action="store_true", help="check scan_backward grads vs autograd")
    ap.add_argument("--iters", type=int, default=30)
    a = ap.parse_args()
    mod = build()
    if a.no_test:
        return 0
    import time

    import torch
    from gdn import _scan
    assert torch.xpu.is_available(), "no xpu"

    def timed(fn):
        fn()
        torch.xpu.synchronize()
        t0 = time.perf_counter()
        for _ in range(a.iters):
            fn()
            torch.xpu.synchronize()
        return (time.perf_counter() - t0) / a.iters * 1e3

    ok = True
    for shape in a.shapes:
        q, k, u, kc, aa, d = make_pre(shape, 1, a.T, "xpu")
        dd = d[..., None, None]
        out_ref, s_ref = _scan(q, k, u, kc, aa, dd, None)
        torch.xpu.synchronize()
        out_k, s_k = mod.scan_forward(q, k, u, kc, aa, d, None)
        torch.xpu.synchronize()
        eo = (out_k - out_ref).abs().max().item()
        es = (s_k - s_ref).abs().max().item()
        ro = eo / (out_ref.abs().max().item() + 1e-12)
        rs = es / (s_ref.abs().max().item() + 1e-12)
        print(f"[{shape} T{a.T}] out abs={eo:.3e} rel={ro:.3e}  state abs={es:.3e} rel={rs:.3e}")
        if ro > 1e-4 or rs > 1e-4:
            ok = False
        if a.bench:
            tt = timed(lambda: _scan(q, k, u, kc, aa, dd, None))
            tk = timed(lambda: mod.scan_forward(q, k, u, kc, aa, d, None))
            print(f"    torch _scan {tt:7.3f} ms   kernel {tk:7.3f} ms   speedup {tt/tk:4.1f}x")
        if a.bwd:
            ql = [x.detach().clone().requires_grad_(True) for x in (q, k, u, kc, aa)]
            dl = d.detach().clone().requires_grad_(True)
            dout = torch.randn_like(out_ref)
            out_a, _ = _scan(ql[0], ql[1], ql[2], ql[3], ql[4], dl[..., None, None], None)
            out_a.backward(dout)
            ga = [x.grad for x in ql] + [dl.grad]
            torch.xpu.synchronize()
            gk = mod.scan_backward(q, k, u, kc, aa, d, dout, None)
            torch.xpu.synchronize()
            names = ["dq", "dk", "du", "dkc", "da", "dd"]
            worst = 0.0
            for n, x, y in zip(names, ga, gk):
                e = (x - y).abs().max().item() / (x.abs().max().item() + 1e-12)
                worst = max(worst, e)
                print(f"    {n:3s} rel={e:.2e}", end="")
            print(f"   worst={worst:.2e} {'OK' if worst < 2e-4 else 'FAIL'}")
            if worst >= 2e-4:
                ok = False
            if a.bench:
                tb = timed(lambda: mod.scan_backward(q, k, u, kc, aa, d, dout, None))
                print(f"    scan_backward kernel {tb:7.3f} ms")
    print("ALL OK" if ok else "SCAN KERNEL OUT OF TOLERANCE")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
