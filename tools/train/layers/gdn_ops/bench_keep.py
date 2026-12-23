#!/usr/bin/env python3
"""8 layers of Qwen3.8-27B: full recompute against "keep the layer, recompute only the core".

Prints tok/s and the peak VRAM for each form. Run it with card4.sh.
"""
import sys
import time

import torch
from torch.utils.checkpoint import checkpoint

sys.path[:0] = [__file__.rsplit("/", 2)[0], __file__.rsplit("/", 1)[0]]
from bench_8layers import Model  # noqa: E402
from core_fn import gated_delta_core  # noqa: E402


def core(q, k, v, g, beta, **kw):
    return gated_delta_core(q, k, v, g, beta), None


def core_recomputed(q, k, v, g, beta, **kw):
    return checkpoint(gated_delta_core, q, k, v, g, beta, use_reentrant=False), None


def main():
    mm = Model(8)
    x = (torch.randn(1, 4096, mm.cfg.hidden_size, device="xpu", dtype=torch.bfloat16) * 0.02).requires_grad_()
    gr = torch.randn_like(x) * 1e-3
    for name, fn, full in (("full recompute, core", core, True), ("keep, core recomputed", core_recomputed, False)):
        mm.M.torch_chunk_gated_delta_rule = fn
        if full:
            mm.m.gradient_checkpointing_enable({"use_reentrant": False})
        else:
            mm.m.gradient_checkpointing_disable()
        torch.xpu.empty_cache()
        torch.xpu.reset_peak_memory_stats()
        try:
            n, t0 = 0, None
            while t0 is None or time.perf_counter() - t0 < 20:
                mm.m(inputs_embeds=x, use_cache=False).last_hidden_state.backward(gr)
                torch.xpu.synchronize()
                n += 1
                if n == 2:  # two warm-up steps
                    t0 = time.perf_counter()
            s = (time.perf_counter() - t0) / (n - 2)
            print(f"{name:24s} {4096 / s:7.1f} tok/s  {s * 1e3:7.1f} ms  peak {torch.xpu.max_memory_allocated() / 2**30:.2f} GiB", flush=True)
        except torch.OutOfMemoryError as e:
            print(f"{name:24s} out of memory: {str(e)[:160]}", flush=True)


if __name__ == "__main__":
    main()
