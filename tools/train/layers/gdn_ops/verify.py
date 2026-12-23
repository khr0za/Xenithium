#!/usr/bin/env python3
"""Check gdn_ops.gated_delta_net against the transformers reference scan.

Checks, for the 27B and 35B head shapes:
  - forward output error, FP32 and BF16 inputs;
  - gradient error for query, key, value, g, beta, FP32 and BF16;
  - a finite-difference check of the backward on a tiny case (forward<->backward consistency).

Runs on CPU (small shapes, no card) or XPU (real shapes). The reference is the transformers
pure-torch fallback, so run with HF_HUB_OFFLINE=1.
"""
import argparse
import os

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from transformers.models.qwen3_5.modeling_qwen3_5 import torch_chunk_gated_delta_rule as REF  # noqa: E402

import sys  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from gdn_ops.gdn import gated_delta_net  # noqa: E402

SHAPES = {  # num_k_heads, num_v_heads, head_k_dim, head_v_dim
    "27b": (16, 48, 128, 128),
    "35b": (16, 32, 128, 128),
    "tiny": (1, 2, 4, 4),
}


def make_inputs(shape, B, T, device, dtype, seed=0):
    nk, nv, dk, dv = SHAPES[shape]
    gen = torch.Generator(device=device).manual_seed(seed)
    r = lambda *s: torch.randn(*s, device=device, dtype=dtype, generator=gen)
    query = r(B, T, nk, dk)
    key = r(B, T, nk, dk)
    value = r(B, T, nv, dv)
    g = -F.softplus(r(B, T, nv).float()).to(dtype)   # decay in log space, <= 0
    beta = torch.sigmoid(r(B, T, nv).float()).to(dtype)
    for t in (query, key, value, g, beta):
        t.requires_grad_(True)
    return query, key, value, g, beta


def rel_err(a, b):
    return ((a - b).float().norm() / (b.float().norm() + 1e-30)).item()


def run_once(shape, B, T, device, dtype, chunk_size=64):
    ins = make_inputs(shape, B, T, device, dtype)
    names = ["query", "key", "value", "g", "beta"]
    # Reference
    ref_out, _ = REF(*[x for x in ins], chunk_size=chunk_size, use_qk_l2norm_in_kernel=True)
    gen = torch.Generator(device=device).manual_seed(123)
    w = torch.randn(ref_out.shape, device=device, dtype=ref_out.dtype, generator=gen)
    (ref_out.float() * w.float()).sum().backward()
    ref_grads = [x.grad.detach().clone() for x in ins]
    for x in ins:
        x.grad = None
    # Mine
    my_out, _ = gated_delta_net(*ins, chunk_size=chunk_size, use_qk_l2norm_in_kernel=True)
    (my_out.float() * w.float()).sum().backward()
    my_grads = [x.grad.detach().clone() for x in ins]
    fe = rel_err(my_out, ref_out)
    ge = {n: rel_err(mg, rg) for n, mg, rg in zip(names, my_grads, ref_grads)}
    worst = max(ge, key=ge.get)
    print(f"[{shape} B{B} T{T} {str(dtype).split('.')[-1]:>8}] fwd={fe:.2e}  "
          f"grad worst={worst} {ge[worst]:.2e}  " + " ".join(f"{n}={ge[n]:.1e}" for n in names))
    return fe, ge


def finite_diff(device):
    """Directional finite-difference of the backward on a tiny case: forward<->backward
    consistency. Per-element FD is unreliable here because q/k are L2-normalized inside the op,
    so the gradient is ~0 for input directions that only change a vector's magnitude and a tiny
    denominator makes the relative error explode. Instead perturb along one random unit direction
    over all inputs at once and compare the numeric slope to the analytic directional derivative
    sum(g_i . d_i); the aggregate averages out the near-zero components. FP32 (as the models
    force) with an FP32-appropriate step."""
    torch.manual_seed(0)
    nk, nv, dk, dv = SHAPES["tiny"]
    B, T, C = 1, 8, 4
    base = [t.detach().clone() for t in make_inputs("tiny", B, T, device, torch.float32)]
    w = torch.randn(B, T, nv, dv, device=device, dtype=torch.float32)

    def value(vals):
        with torch.no_grad():
            out, _ = gated_delta_net(*vals, chunk_size=C, use_qk_l2norm_in_kernel=True)
            return (out * w).sum().item()

    xs = [b.clone().requires_grad_(True) for b in base]
    out, _ = gated_delta_net(*xs, chunk_size=C, use_qk_l2norm_in_kernel=True)
    (out * w).sum().backward()

    dirs = [torch.randn_like(b) for b in base]
    norm = sum(float((d * d).sum()) for d in dirs) ** 0.5
    dirs = [d / norm for d in dirs]
    ana = sum(float((x.grad * d).sum()) for x, d in zip(xs, dirs))

    eps = 1e-3
    vp = [b + eps * d for b, d in zip(base, dirs)]
    vm = [b - eps * d for b, d in zip(base, dirs)]
    num = (value(vp) - value(vm)) / (2 * eps)
    rel = abs(num - ana) / (abs(ana) + 1e-6)
    print(f"[finite-diff tiny fp32] directional rel err = {rel:.2e}")
    return rel


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--shapes", nargs="+", default=["27b", "35b"])
    ap.add_argument("--T", type=int, nargs="+", default=[256])
    ap.add_argument("--full", action="store_true", help="also T=4096")
    ap.add_argument("--fd", action="store_true", help="run the finite-difference check")
    a = ap.parse_args()
    dev = a.device
    if dev == "xpu":
        assert torch.xpu.is_available(), "no xpu"
    Ts = list(a.T) + ([4096] if a.full else [])
    ok = True
    for shape in a.shapes:
        for T in Ts:
            for dtype in (torch.float32, torch.bfloat16):
                fe, ge = run_once(shape, 1, T, dev, dtype)
                tol = 5e-3 if dtype == torch.float32 else 8e-2
                if fe > tol or max(ge.values()) > (tol if dtype == torch.float32 else 2e-1):
                    ok = False
    if a.fd:
        w = finite_diff("cpu")  # FP32 FD, run on cpu
        if w > 3e-2:
            ok = False
    print("ALL OK" if ok else "SOME CHECKS OUT OF TOLERANCE")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
