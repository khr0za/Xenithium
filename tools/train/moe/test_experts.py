"""Check grouped_bmm_experts against the transformers expert loop, then time it.

Runs on one XPU card. The eager loop in Qwen4MoeTextExperts.forward is the
reference. The check compares the output, the input gradient and every weight
gradient, in FP32 (the logic) and in BF16 (the result on the card). The timing
reports experts-only tok/s and the padding factor at a realistic expert load.

    python test_experts.py --config <Qwen4-35B config.json> [--tokens 4096]
"""
import argparse
import json
import os
import sys
import time
import types

import torch
from transformers.activations import ACT2FN
from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeTextExperts

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from moe_experts import grouped_bmm_experts  # noqa: E402

DEV = "xpu"


def routing(n_tokens, n_experts, top_k, sigma=0.8, seed=0):
    """Top-k indices and weights with a log-normal expert popularity, like the
    real router: a few experts are much more popular, so the load spread matches
    training (largest expert about 5-6x the mean)."""
    gen = torch.Generator(DEV).manual_seed(seed)
    pop = torch.randn(n_experts, generator=gen, device=DEV) * sigma
    gumbel = -torch.log(-torch.log(torch.rand(n_tokens, n_experts, generator=gen, device=DEV).clamp(1e-6, 1 - 1e-6)))
    logits = pop + gumbel
    val, idx = torch.topk(torch.softmax(logits, -1), top_k, dim=-1)
    val = val / val.sum(-1, keepdim=True)
    return idx, val


def build_experts(cfg, dtype):
    c = types.SimpleNamespace(num_experts=cfg["num_experts"], hidden_size=cfg["hidden_size"],
                              moe_intermediate_size=cfg["moe_intermediate_size"], hidden_act=cfg["hidden_act"],
                              _experts_implementation="eager")  # dispatcher then runs the loop (the reference)
    torch.manual_seed(0)
    m = Qwen4MoeTextExperts(c).to(DEV, dtype)
    with torch.no_grad():
        m.gate_up_proj.normal_(0, 0.02)
        m.down_proj.normal_(0, 0.02)
    return m


def run_once(m, x, idx, w, forward):
    x = x.detach().requires_grad_()
    m.zero_grad(set_to_none=True)
    y = forward(m, x, idx, w)
    gy = torch.randn(y.shape, generator=torch.Generator().manual_seed(1)).to(y.device, y.dtype)
    y.backward(gy)
    grads = [x.grad.float().cpu(), m.gate_up_proj.grad.float().cpu(), m.down_proj.grad.float().cpu()]
    return y.detach().float().cpu(), grads


def rel_err(a, b):
    return ((a - b).norm() / (b.norm() + 1e-30)).item()


def check(cfg, n_tokens):
    top_k = cfg["num_experts_per_tok"]
    idx, w = routing(n_tokens, cfg["num_experts"], top_k)
    for dtype in (torch.float32, torch.bfloat16):
        m = build_experts(cfg, dtype)
        x = (torch.randn(n_tokens, cfg["hidden_size"], device=DEV, dtype=dtype) * 0.02)
        wk = w.to(dtype)
        ref_y, ref_g = run_once(m, x, idx, wk, lambda m, x, i, w: Qwen4MoeTextExperts.forward(m, x, i, w))
        fast_y, fast_g = run_once(m, x, idx, wk, lambda m, x, i, w: grouped_bmm_experts(
            x, i, w, m.gate_up_proj, m.down_proj, m.act_fn, m.num_experts))
        names = ["output", "input_grad", "gate_up_grad", "down_grad"]
        errs = [rel_err(fast_y, ref_y)] + [rel_err(a, b) for a, b in zip(fast_g, ref_g)]
        print(json.dumps({"check": "experts", "dtype": str(dtype), "tokens": n_tokens,
                          **{n: round(e, 8) for n, e in zip(names, errs)}}), flush=True)
        del m, x
        torch.xpu.empty_cache()


def timed(fn, secs=4.0):
    for _ in range(2):
        fn()
    torch.xpu.synchronize()
    n, t0 = 0, time.time()
    while n < 2 or time.time() - t0 < secs:
        fn()
        n += 1
    torch.xpu.synchronize()
    return (time.time() - t0) / n


def speed(cfg, n_tokens, groups=16):
    top_k = cfg["num_experts_per_tok"]
    idx, w = routing(n_tokens, cfg["num_experts"], top_k)
    load = torch.bincount(idx.reshape(-1), minlength=cfg["num_experts"]).float()
    m = build_experts(cfg, torch.bfloat16)
    x = (torch.randn(n_tokens, cfg["hidden_size"], device=DEV, dtype=torch.bfloat16) * 0.02).requires_grad_()
    wk = w.to(torch.bfloat16)

    def fwd():
        return grouped_bmm_experts(x, idx, wk, m.gate_up_proj, m.down_proj, m.act_fn, m.num_experts, groups=groups)

    def fwd_bwd():
        m.zero_grad(set_to_none=True)
        if x.grad is not None:
            x.grad = None
        fwd().backward(gy)

    y = fwd()
    gy = torch.randn_like(y)
    torch.xpu.reset_peak_memory_stats()
    s_f = timed(fwd)
    s_fb = timed(fwd_bwd)
    # padding factor: padded slots processed / real slots
    g = cfg["num_experts"] // groups
    ld = load[torch.argsort(load, descending=True)]
    padded = sum(int(ld[b].item()) * g for b in range(0, cfg["num_experts"], g))
    print(json.dumps({"speed": "experts", "tokens": n_tokens, "groups": groups,
                      "ms_fwd": round(s_f * 1e3, 2), "ms_fwd_bwd": round(s_fb * 1e3, 2),
                      "tok_s_fwd": round(n_tokens / s_f), "tok_s_fwd_bwd": round(n_tokens / s_fb),
                      "pad_factor": round(padded / (n_tokens * top_k), 3),
                      "max_over_mean": round((load.max() / load.mean()).item(), 2),
                      "vram_gib": round(torch.xpu.max_memory_allocated() / 2**30, 2)}), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--tokens", type=int, default=4096)
    a = ap.parse_args()
    cfg = json.load(open(a.config))["text_config"]
    print("device", torch.xpu.get_device_name(0), torch.__version__, flush=True)
    check(cfg, 1024)
    check(cfg, a.tokens)
    speed(cfg, a.tokens)
