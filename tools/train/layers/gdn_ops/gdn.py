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
the only sequential part. `_preprocess` is the parallel per-chunk work. The scan runs in scan_fn.py
(SYCL kernel, forward and backward); a call with an initial or a final state uses `_scan`.
"""
import torch
import torch.nn.functional as F

if __package__:
    from .scan_fn import scan
else:
    from scan_fn import scan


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
    """Sequential inter-chunk recurrence, in torch, with autograd: the reference for scan_fn.scan,
    and the path for calls with a state. State S is [B, H, dk, dv]; returns stacked per-chunk output [B, H, NC, C, dv]."""
    B, H, NC, C, dk = q.shape
    dv = nv_.shape[-1]
    S = initial_state if initial_state is not None else q.new_zeros(B, H, dk, dv)
    out = []
    for qi, ki, vi, kci, ai, di in zip(*(x.unbind(2) for x in (q, k, nv_, kc, intra, cdec))):
        vn = vi - kci @ S
        out.append(qi @ S + ai @ vn)
        S = S * di + ki.transpose(-1, -2) @ vn
    return torch.stack(out, 2), S


def gated_delta_net(query, key, value, g, beta, chunk_size=64, initial_state=None,
                    output_final_state=False, use_qk_l2norm_in_kernel=True, torch_scan=False, **kwargs):
    """Chunked gated delta rule. Signature matches transformers torch_chunk_gated_delta_rule.

    query, key: [B, T, num_k_heads, head_k_dim]; value: [B, T, num_v_heads, head_v_dim];
    g (decay, log-space, <= 0) and beta: [B, T, num_v_heads].
    torch_scan=True uses the torch `_scan` in place of the kernel. Other keyword arguments that the
    models pass (cu_seqlens) are ignored, as in transformers.
    Returns (core_attn_out [B, T, num_v_heads, head_v_dim], final_state or None).
    """
    dt = query.dtype
    T = key.shape[1]
    q, k, nv_, kc, intra, cdec, (B, H, dk, dv, _) = _preprocess(
        query, key, value, g, beta, chunk_size, use_qk_l2norm_in_kernel)
    if torch_scan or output_final_state or initial_state is not None:
        y, S = _scan(q, k, nv_, kc, intra, cdec, initial_state)
    else:
        y, S = scan(q, k, nv_, kc, intra, cdec), None
    y = y.reshape(B, H, -1, dv)[:, :, :T]
    y = y.transpose(1, 2).to(dt).contiguous()
    return y, (S if output_final_state else None)
