#!/usr/bin/env python3
"""Drop-in SwiGLU MoE experts forward + backward for Qwen4-35B-A3B, backed by ESIMD XMX kernels.

Segmentation (sort tokens by expert, prefix sums, block offsets) runs on device with zero
host syncs. Weights stay in raw row-major [E, N, K] BF16 layout (no VNNI pre-packing, no
weight copies). Forward uses 64-row weight reuse; backward computes dX, dWgu, dWd, dtopw
with ESIMD XMX DPAS and zero atomics.

Usage:
    from moe_experts_xpu import qwen4moe_experts_xmx
    Qwen4MoeTextExperts.forward = qwen4moe_experts_xmx
"""
import importlib.util
import os
import torch

BLK = 64  # rows per expert block for 64-row weight reuse

_XMX = None


def _xmx():
    global _XMX
    if _XMX is None:
        so = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                          "build_xmx", "moe_experts_xmx_ext.so")
        if os.path.exists(so):
            spec = importlib.util.spec_from_file_location("moe_experts_xmx_ext", so)
            _XMX = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(_XMX)
        else:
            from build import load_xmx
            _XMX = load_xmx(verbose=False)
    return _XMX


def _segment(top_k_index, E, blk=BLK):
    """Sort routed slots by expert and build block offsets. All on device, zero host sync."""
    N, K = top_k_index.shape
    NK = N * K
    flat = top_k_index.reshape(-1).to(torch.int32)
    sorted_expert, order = torch.sort(flat)
    counts = torch.bincount(sorted_expert, minlength=E).to(torch.int32)
    eoff = (counts.cumsum(0) - counts).to(torch.int32)
    bpe = (counts + (blk - 1)) // blk
    boff = (bpe.cumsum(0) - bpe).to(torch.int32)
    maxB = E + NK // blk + 1
    dev = top_k_index.device
    block_expert = torch.full((maxB,), -1, dtype=torch.int32, device=dev)
    block_first = torch.zeros(maxB, dtype=torch.int32, device=dev)
    block_n = torch.zeros(maxB, dtype=torch.int32, device=dev)
    return order, counts, eoff, boff, block_expert, block_first, block_n, maxB, K


class _GroupedXmxExpertsFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hidden, top_k_index, top_k_weights, gate_up_proj, down_proj):
        E = gate_up_proj.size(0)
        in_dtype = hidden.dtype
        w_dtype = top_k_weights.dtype
        x = hidden.to(torch.bfloat16).contiguous()
        gu = gate_up_proj.to(torch.bfloat16).contiguous()
        dn = down_proj.to(torch.bfloat16).contiguous()
        (order, counts, eoff, boff, block_expert, block_first, block_n,
         maxB, K) = _segment(top_k_index, E, BLK)
        topw = top_k_weights.reshape(-1).to(torch.float32).contiguous()
        out, gu_sorted, y_sorted, inv_order = _xmx().experts_xmx_fwd(
            x, gu, dn, order.contiguous(), counts, eoff, boff,
            block_expert, block_first, block_n, topw, int(K), int(maxB))
        ctx.save_for_backward(
            x, gu, dn, gu_sorted, y_sorted, order, inv_order,
            counts, eoff, block_expert, block_first, block_n, topw)
        ctx.meta = (K, maxB, in_dtype, w_dtype, gate_up_proj.dtype, down_proj.dtype,
                    top_k_weights.shape)
        return out.to(in_dtype)

    @staticmethod
    def backward(ctx, dout):
        (x, gu, dn, gu_sorted, y_sorted, order, inv_order,
         counts, eoff, block_expert, block_first, block_n, topw) = ctx.saved_tensors
        K, maxB, in_dtype, w_dtype, gu_dtype, dn_dtype, w_shape = ctx.meta
        dX, dtopw, dWgu, dWd = _xmx().experts_xmx_bwd(
            dout.to(torch.bfloat16).contiguous(), x, gu, dn, gu_sorted, y_sorted,
            order.contiguous(), inv_order, counts, eoff,
            block_expert, block_first, block_n, topw, int(K), int(maxB))
        return (dX.to(in_dtype), None, dtopw.view(w_shape).to(w_dtype),
                dWgu.to(gu_dtype), dWd.to(dn_dtype))


def grouped_xmx_experts(hidden, top_k_index, top_k_weights, gate_up_proj, down_proj):
    """Full forward + backward SwiGLU MoE experts using ESIMD XMX kernels."""
    return _GroupedXmxExpertsFn.apply(hidden, top_k_index, top_k_weights, gate_up_proj, down_proj)


def qwen4moe_experts_xmx(self, hidden_states, top_k_index, top_k_weights):
    """Drop-in for transformers Qwen4MoeTextExperts.forward."""
    return grouped_xmx_experts(hidden_states, top_k_index, top_k_weights,
                               self.gate_up_proj, self.down_proj)


def qwen4moe_experts_forward_xmx(hidden, top_k_index, top_k_weights,
                                 gate_up_proj, down_proj, gate_up_p=None,
                                 down_p=None):
    """Compatibility helper matching the old forward-only signature."""
    return grouped_xmx_experts(hidden, top_k_index, top_k_weights, gate_up_proj, down_proj)
