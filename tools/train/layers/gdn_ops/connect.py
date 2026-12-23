"""Use the fast gated-delta core and norms in Qwen3.5 of transformers, and choose the recompute for each layer.

    from transformers.models.qwen3_5 import modeling_qwen3_5
    from gdn_ops.connect import connect, run_layer
    connect(modeling_qwen3_5)                       # one time, before the first step
    h = run_layer(layer, h, recompute="core", **kw)  # in place of checkpoint(layer, h, ...)

recompute="all":  the full layer is computed again in the backward. Smallest VRAM.
recompute="core": the activations of the layer stay in VRAM and only the gated-delta core is
                  computed again. Less work, more VRAM. A full-attention layer keeps everything.
recompute="none": nothing is computed again. Least work, most VRAM.
"""
import torch
from torch.utils.checkpoint import checkpoint

from . import scan_fn
from .core_fn import gated_delta_core
from .norm_fn import connect_norms

_core_recompute = False


def connect(modeling):
    """Replace modeling.torch_chunk_gated_delta_rule and the forward of the two norms. A core call with a
    recurrent state (generation with a cache) or without the query/key normalisation still goes to the
    transformers function."""
    if torch.xpu.is_available() and scan_fn._kernel() is None:
        raise RuntimeError(f"{scan_fn.SO} is not built (build_recur.py)")
    original = modeling.torch_chunk_gated_delta_rule

    def core(query, key, value, g, beta, chunk_size=64, initial_state=None, output_final_state=False,
             use_qk_l2norm_in_kernel=False, **kw):
        if initial_state is not None or output_final_state or not use_qk_l2norm_in_kernel:
            return original(query, key, value, g, beta, chunk_size, initial_state, output_final_state,
                            use_qk_l2norm_in_kernel, **kw)
        args = (query, key, value, g, beta, chunk_size)
        if _core_recompute:
            return checkpoint(gated_delta_core, *args, use_reentrant=False), None
        return gated_delta_core(*args), None

    modeling.torch_chunk_gated_delta_rule = core
    connect_norms(modeling)


def run_layer(layer, h, recompute, **kw):
    global _core_recompute
    if recompute not in ("all", "core", "core_moe", "none"):
        raise ValueError(f"recompute: {recompute!r}")
    if getattr(layer, "gradient_checkpointing", False):
        raise RuntimeError("the layer has its own checkpointing on: call model.gradient_checkpointing_disable() first")
    if not torch.is_grad_enabled():
        return layer(h, **kw)
    if recompute == "all":
        return checkpoint(layer, h, use_reentrant=False, **kw)
    _core_recompute = recompute in ("core", "core_moe")
    exp = getattr(getattr(layer, "mlp", None), "experts", None) if recompute == "core_moe" else None
    had_fwd = exp is not None and "forward" in exp.__dict__
    orig_fwd = exp.forward if exp is not None else None
    if exp is not None:
        exp.forward = lambda *a, **k: checkpoint(orig_fwd, *a, use_reentrant=False, **k)
    try:
        return layer(h, **kw)
    finally:
        _core_recompute = False
        if exp is not None:
            if had_fwd:
                exp.forward = orig_fwd
            else:
                del exp.forward
