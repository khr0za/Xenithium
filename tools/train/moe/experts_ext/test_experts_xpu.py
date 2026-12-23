"""Check qwen4moe_experts_forward_xpu against the transformers expert loop, then
time it. Forward only (step 2 forward milestone).

The eager loop in Qwen4MoeTextExperts.forward is the reference. The check runs in
FP32 (the logic) and BF16 (the result on the card); the kernel always accumulates
in FP32, so the FP32 run is the real logic check and the BF16 run shows the result
error. Timing reports experts-only forward ms and tok/s at a realistic load.

    python test_experts_xpu.py --config <Qwen4-35B config.json> [--tokens 4096]
"""
import argparse
import json
import os
import sys
import time
import types

import torch
from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeTextExperts

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from moe_experts_xpu import (qwen4moe_experts_forward_xpu,  # noqa: E402
                             qwen4moe_experts_forward_xmx)
from vnni_pack import vnni_pack  # noqa: E402

DEV = "xpu"


def routing(n_tokens, n_experts, top_k, sigma=0.8, seed=0):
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
                              _experts_implementation="eager")
    torch.manual_seed(0)
    m = Qwen4MoeTextExperts(c).to(DEV, dtype)
    with torch.no_grad():
        m.gate_up_proj.normal_(0, 0.02)
        m.down_proj.normal_(0, 0.02)
    return m


def rel_err(a, b):
    return ((a - b).norm() / (b.norm() + 1e-30)).item()


def check(cfg, n_tokens):
    top_k = cfg["num_experts_per_tok"]
    idx, w = routing(n_tokens, cfg["num_experts"], top_k)
    for dtype in (torch.float32, torch.bfloat16):
        m = build_experts(cfg, dtype)
        x = (torch.randn(n_tokens, cfg["hidden_size"], device=DEV, dtype=dtype) * 0.02)
        wk = w.to(dtype)
        with torch.no_grad():
            ref = Qwen4MoeTextExperts.forward(m, x, idx, wk).float().cpu()
            # kernel wants bf16 weights/x; for the fp32 logic check feed bf16 copies
            fast = qwen4moe_experts_forward_xpu(
                x.to(torch.bfloat16), idx, wk.to(torch.bfloat16),
                m.gate_up_proj.to(torch.bfloat16), m.down_proj.to(torch.bfloat16)).float().cpu()
        print(json.dumps({"check": "experts_xpu", "dtype": str(dtype), "tokens": n_tokens,
                          "output": round(rel_err(fast, ref), 8)}), flush=True)
        del m, x
        torch.xpu.empty_cache()


def check_xmx(cfg, n_tokens):
    top_k = cfg["num_experts_per_tok"]
    idx, w = routing(n_tokens, cfg["num_experts"], top_k)
    for dtype in (torch.float32, torch.bfloat16):
        m = build_experts(cfg, dtype)
        x = (torch.randn(n_tokens, cfg["hidden_size"], device=DEV, dtype=dtype) * 0.02)
        wk = w.to(dtype)
        with torch.no_grad():
            ref = Qwen4MoeTextExperts.forward(m, x, idx, wk).float().cpu()
            fast = qwen4moe_experts_forward_xmx(
                x.to(torch.bfloat16), idx, wk.to(torch.bfloat16),
                m.gate_up_proj.to(torch.bfloat16), m.down_proj.to(torch.bfloat16)).float().cpu()
        print(json.dumps({"check": "experts_xmx", "dtype": str(dtype), "tokens": n_tokens,
                          "output": round(rel_err(fast, ref), 8)}), flush=True)
        del m, x
        torch.xpu.empty_cache()


def speed_xmx(cfg, n_tokens):
    top_k = cfg["num_experts_per_tok"]
    idx, w = routing(n_tokens, cfg["num_experts"], top_k)
    load = torch.bincount(idx.reshape(-1), minlength=cfg["num_experts"]).float()
    m = build_experts(cfg, torch.bfloat16)
    x = (torch.randn(n_tokens, cfg["hidden_size"], device=DEV, dtype=torch.bfloat16) * 0.02)
    wk = w.to(torch.bfloat16)
    gu_p = vnni_pack(m.gate_up_proj.contiguous())  # pre-pack (amortized in training)
    d_p = vnni_pack(m.down_proj.contiguous())

    def fwd():
        return qwen4moe_experts_forward_xmx(x, idx, wk, m.gate_up_proj, m.down_proj,
                                            gate_up_p=gu_p, down_p=d_p)

    torch.xpu.reset_peak_memory_stats()
    s_f = timed(fwd)
    print(json.dumps({"speed": "experts_xmx_fwd", "tokens": n_tokens,
                      "ms_fwd": round(s_f * 1e3, 2), "tok_s_fwd": round(n_tokens / s_f),
                      "max_over_mean": round((load.max() / load.mean()).item(), 2),
                      "vram_gib": round(torch.xpu.max_memory_allocated() / 2**30, 2)}), flush=True)


def timed(fn, secs=4.0):
    for _ in range(3):
        fn()
    torch.xpu.synchronize()
    n, t0 = 0, time.time()
    while n < 3 or time.time() - t0 < secs:
        fn()
        n += 1
    torch.xpu.synchronize()
    return (time.time() - t0) / n


def speed(cfg, n_tokens):
    top_k = cfg["num_experts_per_tok"]
    idx, w = routing(n_tokens, cfg["num_experts"], top_k)
    load = torch.bincount(idx.reshape(-1), minlength=cfg["num_experts"]).float()
    m = build_experts(cfg, torch.bfloat16)
    x = (torch.randn(n_tokens, cfg["hidden_size"], device=DEV, dtype=torch.bfloat16) * 0.02)
    wk = w.to(torch.bfloat16)

    def fwd():
        return qwen4moe_experts_forward_xpu(x, idx, wk, m.gate_up_proj, m.down_proj)

    torch.xpu.reset_peak_memory_stats()
    s_f = timed(fwd)
    print(json.dumps({"speed": "experts_xpu_fwd", "tokens": n_tokens,
                      "ms_fwd": round(s_f * 1e3, 2), "tok_s_fwd": round(n_tokens / s_f),
                      "max_over_mean": round((load.max() / load.mean()).item(), 2),
                      "vram_gib": round(torch.xpu.max_memory_allocated() / 2**30, 2)}), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--tokens", type=int, default=4096)
    ap.add_argument("--xmx", action="store_true", help="test the ESIMD DPAS kernel")
    ap.add_argument("--speed", action="store_true", help="also run the timing")
    a = ap.parse_args()
    cfg = json.load(open(a.config))["text_config"]
    print("device", torch.xpu.get_device_name(0), torch.__version__, flush=True)
    if a.xmx:
        check_xmx(cfg, 1024)
        check_xmx(cfg, a.tokens)
        if a.speed:
            speed_xmx(cfg, a.tokens)
    else:
        check(cfg, 1024)
        check(cfg, a.tokens)
        if a.speed:
            speed(cfg, a.tokens)
