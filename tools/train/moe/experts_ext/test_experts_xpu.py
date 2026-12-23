#!/usr/bin/env python3
"""Check qwen4moe_experts_xmx (forward + backward dX, dWgu, dWd, dtopw) against the
transformers eager expert loop and grouped_bmm_experts, then benchmark ms/layer.

    python test_experts_xpu.py --config <Qwen4-35B config.json> [--tokens 4096] --xmx --speed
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
sys.path[:0] = [HERE, os.path.dirname(HERE)]
from moe_experts import grouped_bmm_experts  # noqa: E402
from moe_experts_xpu import grouped_xmx_experts  # noqa: E402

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
    return ((a.float() - b.float()).norm() / (b.float().norm() + 1e-30)).item()


def check_xmx(cfg, n_tokens):
    top_k = cfg["num_experts_per_tok"]
    idx, w0 = routing(n_tokens, cfg["num_experts"], top_k)
    for dtype in (torch.float32, torch.bfloat16):
        m = build_experts(cfg, dtype)
        x0 = (torch.randn(n_tokens, cfg["hidden_size"], device=DEV, dtype=dtype) * 0.02)
        dy0 = (torch.randn(n_tokens, cfg["hidden_size"], device=DEV, dtype=dtype) * 0.02)
        wk0 = w0.to(dtype)

        # Reference: eager loop
        x_r = x0.clone().requires_grad_()
        wk_r = wk0.clone().requires_grad_()
        gu_r = m.gate_up_proj.detach().clone().requires_grad_()
        dn_r = m.down_proj.detach().clone().requires_grad_()
        m_ref = build_experts(cfg, dtype)
        m_ref.gate_up_proj = torch.nn.Parameter(gu_r)
        m_ref.down_proj = torch.nn.Parameter(dn_r)
        y_ref = Qwen4MoeTextExperts.forward(m_ref, x_r, idx, wk_r)
        y_ref.backward(dy0)
        ref = (y_ref.detach().cpu(), x_r.grad.detach().cpu(), wk_r.grad.detach().cpu(),
               gu_r.grad.detach().cpu(), dn_r.grad.detach().cpu())
        del m_ref, x_r, wk_r, gu_r, dn_r, y_ref
        torch.xpu.empty_cache()

        # XMX (runs BF16 DPAS with FP32 accumulation)
        x_f = x0.clone().requires_grad_()
        wk_f = wk0.clone().requires_grad_()
        gu_f = m.gate_up_proj.detach().clone().requires_grad_()
        dn_f = m.down_proj.detach().clone().requires_grad_()
        y_f = grouped_xmx_experts(x_f, idx, wk_f, gu_f, dn_f)
        y_f.backward(dy0)
        got = (y_f.detach().cpu(), x_f.grad.detach().cpu(), wk_f.grad.detach().cpu(),
               gu_f.grad.detach().cpu(), dn_f.grad.detach().cpu())
        del x_f, wk_f, gu_f, dn_f, y_f
        torch.xpu.empty_cache()

        # Also compare against bmm
        x_b = x0.clone().requires_grad_()
        wk_b = wk0.clone().requires_grad_()
        gu_b = m.gate_up_proj.detach().clone().requires_grad_()
        dn_b = m.down_proj.detach().clone().requires_grad_()
        y_b = grouped_bmm_experts(x_b, idx, wk_b, gu_b, dn_b, m.act_fn, cfg["num_experts"])
        y_b.backward(dy0)
        bmm = (y_b.detach().cpu(), x_b.grad.detach().cpu(), wk_b.grad.detach().cpu(),
               gu_b.grad.detach().cpu(), dn_b.grad.detach().cpu())
        del m, x_b, wk_b, gu_b, dn_b, y_b
        torch.xpu.empty_cache()

        names = ("out", "dX", "dtopw", "dWgu", "dWd")
        err_eager = {k: round(rel_err(g, r), 6) for k, g, r in zip(names, got, ref)}
        err_bmm = {k: round(rel_err(g, b), 6) for k, g, b in zip(names, got, bmm)}
        print(json.dumps({"check": "experts_xmx_vs_eager", "dtype": str(dtype), "tokens": n_tokens,
                          **err_eager}), flush=True)
        print(json.dumps({"check": "experts_xmx_vs_bmm", "dtype": str(dtype), "tokens": n_tokens,
                          **err_bmm}), flush=True)


def timed(fn, secs=4.0):
    for _ in range(2):
        fn()
    torch.xpu.synchronize()
    n, t0 = 0, time.time()
    while n < 3 or time.time() - t0 < secs:
        fn()
        n += 1
    torch.xpu.synchronize()
    return (time.time() - t0) / n


def speed_compare(cfg, n_tokens):
    top_k = cfg["num_experts_per_tok"]
    idx, w = routing(n_tokens, cfg["num_experts"], top_k)
    load = torch.bincount(idx.reshape(-1), minlength=cfg["num_experts"]).float()
    m = build_experts(cfg, torch.bfloat16)
    x = (torch.randn(n_tokens, cfg["hidden_size"], device=DEV, dtype=torch.bfloat16) * 0.02).requires_grad_()
    wk = w.to(torch.bfloat16).requires_grad_()
    dy = torch.randn_like(x) * 0.02

    for name, fn in (
        ("bmm", lambda: grouped_bmm_experts(x, idx, wk, m.gate_up_proj, m.down_proj, m.act_fn, cfg["num_experts"])),
        ("xmx", lambda: grouped_xmx_experts(x, idx, wk, m.gate_up_proj, m.down_proj)),
    ):
        torch.xpu.reset_peak_memory_stats()
        with torch.no_grad():
            s_f = timed(fn)
        torch.xpu.reset_peak_memory_stats()
        def fb():
            x.grad = wk.grad = m.gate_up_proj.grad = m.down_proj.grad = None
            fn().backward(dy)
        s_fb = timed(fb)
        vram = torch.xpu.max_memory_allocated() / 2**30
        print(json.dumps({
            "speed": name, "tokens": n_tokens,
            "ms_fwd": round(s_f * 1e3, 2),
            "ms_fwd_bwd": round(s_fb * 1e3, 2),
            "ms_bwd": round((s_fb - s_f) * 1e3, 2),
            "ms_with_recompute": round((s_fb + s_f) * 1e3, 2),
            "max_over_mean": round((load.max() / load.mean()).item(), 2),
            "vram_gib": round(vram, 2),
        }), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--tokens", type=int, default=4096)
    ap.add_argument("--xmx", action="store_true")
    ap.add_argument("--speed", action="store_true")
    a = ap.parse_args()
    # Hard 30 GiB cap
    tot = torch.xpu.get_device_properties(0).total_memory / (1024 ** 3)
    torch.xpu.set_per_process_memory_fraction(min(1.0, 30.0 / tot), 0)
    cfg = json.load(open(a.config))["text_config"]
    print("device", torch.xpu.get_device_name(0), torch.__version__, flush=True)
    check_xmx(cfg, 1024)
    check_xmx(cfg, a.tokens)
    if a.speed:
        speed_compare(cfg, a.tokens)
