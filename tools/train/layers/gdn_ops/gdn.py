"""Gated-delta-net scan operator for one-card training of Qwen3.8-27B and Qwen4-35B-A3B.

One generic core for both models: all shapes come from the tensors (GQA ratio = num_v_heads /
num_k_heads), and the output-gate activation (silu for 27B, sigmoid for 35B) stays in the layer,
outside this core. The maths are the transformers `torch_chunk_gated_delta_rule`, in the faster
`gdn_stack` arrangement (chunk outputs to a list, and the unit-triangular inverse by log2(chunk)
matmul doublings in place of solve_triangular). Verified against the reference to ~6e-6 in FP32.

The scan runs in FP32, as the models force (mamba_ssm_dtype float32), so gradients match the
reference to FP32 precision regardless of the input dtype.

Layout here (after preprocess), per (batch, value-head): the sequence is cut into chunks of
`chunk_size`. `_scan` carries the recurrent state S [head_k_dim, head_v_dim] across chunks; it is
the only sequential part. `_preprocess` is the parallel per-chunk work. When no graph is needed,
`scan_auto` runs the scan in the SYCL kernel (build_scan/gdn_scan.so, or $GDN_SCAN_SO); the kernel
has no backward, so a call that needs a graph uses the torch `_scan`.
"""
import functools
import importlib.util
import os

import torch
import torch.nn.functional as F


def _preprocess(query, key, value, g, beta, chunk_size, use_qk_l2norm_in_kernel):
    """Parallel per-chunk work. Returns q, k, nv_ (u), kc, intra, cdec, each [B, H, NC, C, *],
    plus (B, H, dk, dv, T) for reshaping. H = num_v_heads, C = chunk_size, NC = number of chunks."""
    B, T, nk, dk = key.shape
    nv = value.shape[2]
    q, k = (x.repeat_interleave(nv // nk, dim=2) for x in (query, key))          # GQA
    q, k, v, b, d = (x.transpose(1, 2).float() for x in (q, k, value, beta, g))  # -> [B, H, T, *], fp32
    if use_qk_l2norm_in_kernel:
        q, k = (x * torch.rsqrt((x * x).sum(-1, keepdim=True) + 1e-6) for x in (q, k))
    q = q * dk ** -0.5
    pad = -T % chunk_size
    q, k, v = (F.pad(x, (0, 0, 0, pad)) for x in (q, k, v))
    b, d = (F.pad(x, (0, pad)) for x in (b, d))
    q, k, kb, vb = (x.reshape(B, nv, -1, chunk_size, x.shape[-1]) for x in (q, k, k * b[..., None], v * b[..., None]))
    cd = d.reshape(B, nv, -1, chunk_size).cumsum(3)                              # cumulative decay (log)
    up = torch.ones(chunk_size, chunk_size, dtype=torch.bool, device=q.device).triu(1)
    pw = (cd.unsqueeze(4) - cd.unsqueeze(3)).masked_fill(up, float("-inf")).exp()  # pairwise decay, lower-tri
    A = ((kb @ k.transpose(-1, -2)) * pw).tril(-1)                               # strictly lower, system = I + A
    intra = (q @ k.transpose(-1, -2)) * pw
    inv, p = torch.eye(chunk_size, device=q.device) - A, A @ A                   # (I+A)^-1 = (I-A)(I+A^2)(I+A^4)...
    n = 2
    while n < chunk_size:
        inv = inv + inv @ p
        n *= 2
        if n < chunk_size:
            p = p @ p
    nv_, kc = inv @ vb, inv @ (kb * cd.exp()[..., None])
    q, k = q * cd.exp()[..., None], k * (cd[..., -1:] - cd).exp()[..., None]
    cdec = cd[..., -1].exp()[..., None, None]                                    # per-chunk total decay
    return q, k, nv_, kc, intra, cdec, (B, nv, dk, value.shape[-1], T)


def _scan(q, k, nv_, kc, intra, cdec, initial_state):
    """Sequential inter-chunk recurrence, in torch, with autograd. State S is [B, H, dk, dv]; returns stacked per-chunk output [B, H, NC, C, dv]."""
    B, H, NC, C, dk = q.shape
    dv = nv_.shape[-1]
    S = initial_state if initial_state is not None else q.new_zeros(B, H, dk, dv)
    out = []
    for qi, ki, vi, kci, ai, di in zip(*(x.unbind(2) for x in (q, k, nv_, kc, intra, cdec))):
        vn = vi - kci @ S
        out.append(qi @ S + ai @ vn)
        S = S * di + ki.transpose(-1, -2) @ vn
    return torch.stack(out, 2), S


@functools.lru_cache(None)
def scan_kernel():
    """The prebuilt SYCL module, or None when it is not built. A module that is there but does not
    load is an error, not a fallback."""
    so = os.environ.get("GDN_SCAN_SO") or os.path.join(os.path.dirname(os.path.abspath(__file__)), "build_scan", "gdn_scan.so")
    if not os.path.exists(so):
        return None
    spec = importlib.util.spec_from_file_location("gdn_scan", so)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def kernel_fits(q, nv_):
    """The kernel is compiled for chunk 64, head_k_dim = head_v_dim = 128, FP32, on XPU."""
    return q.is_xpu and tuple(q.shape[3:]) == (64, 128) and nv_.shape[-1] == 128 and scan_kernel() is not None


def scan_auto(q, k, nv_, kc, intra, cdec, initial_state):
    """`_scan` in the SYCL kernel when no graph is needed and the shapes fit, else in torch."""
    ts = (q, k, nv_, kc, intra, cdec)
    graph = torch.is_grad_enabled() and any(t.requires_grad for t in ts + (initial_state,) if t is not None)
    if graph or not kernel_fits(q, nv_):
        return _scan(*ts, initial_state)
    return tuple(scan_kernel().scan_forward(q, k, nv_, kc, intra, cdec.flatten(2), initial_state))


def gated_delta_net(query, key, value, g, beta, chunk_size=64, initial_state=None,
                    output_final_state=False, use_qk_l2norm_in_kernel=True, scan=scan_auto, **kwargs):
    """Chunked gated delta rule. Signature matches transformers torch_chunk_gated_delta_rule.

    query, key: [B, T, num_k_heads, head_k_dim]; value: [B, T, num_v_heads, head_v_dim];
    g (decay, log-space, <= 0) and beta: [B, T, num_v_heads].
    `scan` is the inter-chunk scan to use (same arguments as `_scan`). Other keyword arguments that
    the models pass (cu_seqlens) are ignored, as in transformers.
    Returns (core_attn_out [B, T, num_v_heads, head_v_dim], final_state or None).
    """
    dt = query.dtype
    T = key.shape[1]
    q, k, nv_, kc, intra, cdec, (B, H, dk, dv, _) = _preprocess(
        query, key, value, g, beta, chunk_size, use_qk_l2norm_in_kernel)
    y, S = scan(q, k, nv_, kc, intra, cdec, initial_state)
    y = y.reshape(B, H, -1, dv)[:, :, :T]
    y = y.transpose(1, 2).to(dt).contiguous()
    return y, (S if output_final_state else None)
