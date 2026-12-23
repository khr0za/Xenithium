"""The gated-delta scan as an autograd function: one sequential kernel, then batched matmuls.

The forward and the backward have the same sequential core (csrc/gdn_recur.sycl):
    traj[c] = S;  v[c] = u[c] + sx X[c] S;  S = d[c] S + w[c] + sy Y[c]^T v[c]
All other work is independent for each chunk, so it is one batched matmul over all chunks. The
adjoint is checked against autograd in test_scan_fn.py (--device cpu, FP64). FP32 throughout.
"""
import importlib.util
import os

import torch

SO = os.path.join(os.path.dirname(os.path.abspath(__file__)), "build_recur", "gdn_recur.so")
_ext = None


def _kernel():
    """The prebuilt extension (see build_recur.py), or None."""
    global _ext
    if _ext is None and os.path.exists(SO):
        spec = importlib.util.spec_from_file_location("gdn_recur", SO)
        _ext = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(_ext)
    return _ext


def recur_torch(X, Y, u, w, d, sx, sy, reverse):
    """The same recurrence in torch, for the CPU, for other shapes and as the reference."""
    N, NC, C, DK = X.shape
    S = X.new_zeros(N, DK, u.shape[-1])
    traj, v = [None] * NC, [None] * NC
    for c in (reversed(range(NC)) if reverse else range(NC)):
        traj[c] = S
        v[c] = torch.baddbmm(u[:, c], X[:, c], S, alpha=sx)
        S = torch.baddbmm(S * d[:, c, None, None], Y[:, c].mT, v[c], alpha=sy)
        if w is not None:
            S = S + w[:, c]
    return torch.stack(traj, 1), torch.stack(v, 1)


def recur(X, Y, u, w, d, sx, sy, reverse):
    if X.device.type == "xpu" and X.shape[2:] == (64, 128) and u.shape[-1] == 128 and _kernel() is not None:
        return _ext.recur(X, Y, u, w, d, sx, sy, reverse)
    return recur_torch(X, Y, u, w, d, sx, sy, reverse)


class Scan(torch.autograd.Function):
    """out = scan(q, k, u, kc, a, d), each [N, NC, C, *] with N = batch * heads, d [N, NC]."""

    @staticmethod
    def forward(ctx, q, k, u, kc, a, d):
        traj, v = recur(kc, k, u, None, d, -1.0, 1.0, False)
        ctx.save_for_backward(q, k, kc, a, d, traj, v)
        return (q @ traj).add_(a @ v)

    @staticmethod
    def backward(ctx, do):
        q, k, kc, a, d, traj, v = ctx.saved_tensors
        dtraj, dv = recur(k, kc, a.mT @ do, q.mT @ do, d, 1.0, -1.0, True)
        dd = (traj.flatten(2).unsqueeze(2) @ dtraj.flatten(2).unsqueeze(3)).view_as(d)
        return do @ traj.mT, v @ dtraj.mT, dv, (dv @ traj.mT).neg_(), do @ v.mT, dd


def scan(q, k, u, kc, a, cdec):
    """gdn._scan without an initial or a final state: [B, H, NC, C, *] in, [B, H, NC, C, dv] out."""
    B, H, NC = q.shape[:3]
    return Scan.apply(*(x.flatten(0, 1) for x in (q, k, u, kc, a)), cdec.reshape(B * H, NC)).unflatten(0, (B, H))
