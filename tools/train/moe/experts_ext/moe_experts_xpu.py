#!/usr/bin/env python3
"""Drop-in MoE experts forward for Qwen4-35B-A3B, backed by the XPU SYCL kernel.

Segmentation (sort tokens by expert, prefix sums, block offsets) runs with torch
GPU ops; none of them copies counts to the host. The extension then builds
single-expert blocks on device and runs the fused forward. The output is cast to
bf16 here to match the eager reference.

Usage:
    from moe_experts_xpu import qwen4moe_experts_forward_xpu
    out = qwen4moe_experts_forward_xpu(hidden, top_k_index, top_k_weights,
                                       gate_up_proj, down_proj)

`backward` is not implemented yet (step 2 forward milestone). The autograd
Function raises if a backward is requested; call it under torch.no_grad for now.
"""
import torch

from vnni_pack import vnni_pack

BLK = 8  # rows of one expert per block; matches the planned XMX M-tile

_EXT = None
_XMX = None


def _ext():
    global _EXT
    if _EXT is None:
        from build import load_ext
        _EXT = load_ext(verbose=False)
    return _EXT


def _xmx():
    global _XMX
    if _XMX is None:
        # Prefer the prebuilt .so (built by `python build.py --xmx`). torch's
        # load() recompiles with perturbed flags once XPU is initialized, which
        # breaks the ESIMD dpas compile; loading the prebuilt .so avoids that.
        import os
        so = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                          "build_xmx", "moe_experts_xmx_ext.so")
        if os.path.exists(so):
            import importlib.util
            spec = importlib.util.spec_from_file_location("moe_experts_xmx_ext", so)
            _XMX = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(_XMX)
        else:
            from build import load_xmx
            _XMX = load_xmx(verbose=False)
    return _XMX


def _segment(top_k_index, E):
    """Sort routed slots by expert and build block offsets. All on device."""
    N, K = top_k_index.shape
    NK = N * K
    flat = top_k_index.reshape(-1).to(torch.int32)
    sorted_expert, order = torch.sort(flat)               # order: sorted -> slot
    counts = torch.bincount(sorted_expert, minlength=E).to(torch.int32)
    eoff = (counts.cumsum(0) - counts).to(torch.int32)    # expert start in order
    bpe = (counts + (BLK - 1)) // BLK                     # blocks per expert
    boff = (bpe.cumsum(0) - bpe).to(torch.int32)          # block start per expert
    maxB = E + NK // BLK + 1                               # static upper bound
    dev = top_k_index.device
    block_expert = torch.full((maxB,), -1, dtype=torch.int32, device=dev)
    block_first = torch.zeros(maxB, dtype=torch.int32, device=dev)
    block_n = torch.zeros(maxB, dtype=torch.int32, device=dev)
    return order, counts, eoff, boff, block_expert, block_first, block_n, maxB, K


def qwen4moe_experts_forward_xpu(hidden, top_k_index, top_k_weights,
                                 gate_up_proj, down_proj):
    """hidden [N,D] bf16, top_k_index/_weights [N,K], gate_up_proj [E,2I,D] bf16,
    down_proj [E,D,I] bf16 -> [N,D] bf16."""
    E = gate_up_proj.size(0)
    (order, counts, eoff, boff, block_expert, block_first, block_n,
     maxB, K) = _segment(top_k_index, E)
    topw = top_k_weights.reshape(-1).to(torch.float32).contiguous()
    out = _ext().experts_forward(
        hidden.contiguous(), gate_up_proj.contiguous(), down_proj.contiguous(),
        order.contiguous(), counts, eoff, boff,
        block_expert, block_first, block_n, topw,
        int(K), int(maxB), int(BLK))
    return out.to(hidden.dtype)


def qwen4moe_experts_forward_xmx(hidden, top_k_index, top_k_weights,
                                 gate_up_proj, down_proj, gate_up_p=None,
                                 down_p=None):
    """XMX (ESIMD DPAS) forward. Weights are VNNI-packed; pass pre-packed
    gate_up_p/down_p to avoid re-packing each call (training amortizes the pack
    over forward + recompute + backward)."""
    E = gate_up_proj.size(0)
    D = hidden.size(1)
    I = down_proj.size(2)
    if gate_up_p is None:
        gate_up_p = vnni_pack(gate_up_proj.contiguous())   # [E, 2I, D] -> [E, 2I*D]
    if down_p is None:
        down_p = vnni_pack(down_proj.contiguous())         # [E, D, I]  -> [E, D*I]
    (order, counts, eoff, boff, block_expert, block_first, block_n,
     maxB, K) = _segment(top_k_index, E)
    topw = top_k_weights.reshape(-1).to(torch.float32).contiguous()
    out = _xmx().experts_forward_xmx(
        hidden.contiguous(), gate_up_p.contiguous(), down_p.contiguous(),
        order.contiguous(), counts, eoff, boff,
        block_expert, block_first, block_n, topw,
        int(D), int(I), int(K), int(maxB))
    return out.to(hidden.dtype)
