"""Connect the gated-delta scan kernel (tools/train/layers/gdn_ops) to a transformers model.

    from transformers.models.qwen4_moe import modeling_qwen4_moe as M
    from scan_connect import connect
    connect(M, "<folder of gdn.py, scan_fn.py and build_recur/gdn_recur.so>")

Each linear-attention layer of the module then uses the kernel, forward and backward. The scan runs
in FP32 on XPU. gdn.gated_delta_net alone does not do this: in training it uses the torch scan.

Correct, but no real gain in the training step (measured, 5 layers, 150 W): 2,362 against 2,346 tok/s.
The kernel removes the wait for many small launches, and in the step the card has other work in its
queue at that time. The work of the card is almost the same: 57 against 60 ms for each linear layer.
"""
import sys


def connect(modeling, ops_dir):
    """Replace modeling.torch_chunk_gated_delta_rule. Returns the new function."""
    if ops_dir not in sys.path:
        sys.path.insert(0, ops_dir)
    import gdn
    import scan_fn
    if scan_fn._kernel() is None:
        raise RuntimeError(f"no scan kernel at {scan_fn.SO}: run build_recur.py")

    def kernel_scan(q, k, u, kc, a, cdec, initial_state):
        # scan_fn uses torch for other shapes without a message: here that is an error.
        if not q.is_xpu or tuple(q.shape[3:]) != (64, 128) or u.shape[-1] != 128:
            raise RuntimeError(f"the scan kernel does not fit q {tuple(q.shape)}, v {tuple(u.shape)} on {q.device}")
        return scan_fn.scan(q, k, u, kc, a, cdec), None

    def rule(query, key, value, g, beta, initial_state=None, output_final_state=False, **kw):
        # The kernel has no initial and no final state: a call with a cache (generation) uses torch.
        cached = initial_state is not None or output_final_state
        return gdn.gated_delta_net(query, key, value, g, beta, initial_state=initial_state,
                                   output_final_state=output_final_state,
                                   scan=gdn._scan if cached else kernel_scan, **kw)

    modeling.torch_chunk_gated_delta_rule = rule
    return rule
