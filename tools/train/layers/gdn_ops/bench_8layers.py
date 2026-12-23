#!/usr/bin/env python3
"""8 layers of Qwen3.8-27B (6 linear + 2 full attention) on one card: tok/s for each form of the scan.

Uses the model build, the stage and the power sampler of ../../../speed/measure.py (the source of
the 1,561 and 1,936 tok/s baselines), so the numbers compare. One model, one process; the variants
take turns in each round, so a drift of clock or temperature hits all of them.

A variant is <checkpoint mode>:<scan>.
  nr = use_reentrant=False, as in ft.py and in the baselines. Both forward passes run with grad on.
  re = use_reentrant=True. The first forward pass runs below no_grad.
  hf        the transformers code
  stack     gated_delta_net with the torch scan
  fastfwd   gated_delta_net with scan_auto: the kernel only where no graph is needed. With `nr` there
            is no such place, so nr:fastfwd is the same as nr:stack.
  fnreplay  the kernel in each forward pass; the backward runs the torch scan again, with autograd
To add a form, add one line to SCANS.

Modes: --rounds N (speed), --check (loss and gradients against nr:stack), --core (one operator call).
Run it below gpu4.lock with ZE_AFFINITY_MASK=4.
"""
import argparse
import json
import os
import sys
import time
from types import SimpleNamespace

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.environ.get("SPEED_DIR", "/home/agents/asrock-train/speed")]
import measure  # noqa: E402

measure.HERE = HERE  # samples go here, not in the folder of the speed session
os.makedirs(f"{HERE}/logs", exist_ok=True)


def make_scans():
    import torch
    import gdn

    class KernelForward(torch.autograd.Function):
        @staticmethod
        def forward(ctx, *ts):
            ctx.save_for_backward(*ts)
            return gdn.scan_auto(*ts, None)[0]

        @staticmethod
        def backward(ctx, dy):
            with torch.enable_grad():
                ts = [t.detach().requires_grad_() for t in ctx.saved_tensors]
                return torch.autograd.grad(gdn._scan(*ts, None)[0], ts, dy)

    def fnreplay(*a):
        assert a[6] is None
        return KernelForward.apply(*a[:6]), None

    return {"stack": gdn._scan, "fastfwd": gdn.scan_auto, "fnreplay": fnreplay}


def emit(**kw):
    print(json.dumps(kw), flush=True)
    with open(f"{HERE}/results_8layers.jsonl", "a") as f:
        f.write(json.dumps(dict(kw, t=time.strftime("%F %T"))) + "\n")


class Model:
    def __init__(self, layers, dtype=None):
        import functools
        import gdn
        from transformers.models.qwen3_5 import modeling_qwen3_5 as M
        self.M, self.m = M, None
        self.fns = {"hf": M.torch_chunk_gated_delta_rule}
        self.fns.update({n: functools.partial(gdn.gated_delta_net, scan=s) for n, s in make_scans().items()})
        self.m, self.cfg, _ = measure.build(SimpleNamespace(model="27b", gdn="hf", cmd="layers"), layers, True, dtype)

    def use(self, variant):
        mode, scan = variant.split(":")
        self.m.gradient_checkpointing_enable({"use_reentrant": {"nr": False, "re": True}[mode]})
        self.M.torch_chunk_gated_delta_rule = self.fns[scan]


def speed(a, path):
    import torch
    mm = Model(a.layers)
    torch.manual_seed(1)
    x = (torch.randn(1, a.seq, mm.cfg.hidden_size, device="xpu", dtype=torch.bfloat16) * 0.02).requires_grad_()
    gr = torch.randn_like(x) * 1e-3

    def stage():
        mm.m(inputs_embeds=x, use_cache=False).last_hidden_state.backward(gr)

    res = {v: [] for v in a.variants}
    for r in range(a.rounds):
        for v in a.variants:
            mm.use(v)
            torch.xpu.reset_peak_memory_stats()
            s, p = measure.repeat(stage, a.secs, path)
            res[v].append(s)
            emit(part="stage", round=r, variant=v, layers=a.layers, seq=a.seq, tok_s=round(a.seq / s, 1), ms=round(s * 1e3, 1),
                 vram_gib=round(torch.xpu.max_memory_allocated() / 2**30, 2), **p)
    for v, s in res.items():
        t = sorted(a.seq / i for i in s)
        emit(part="summary", variant=v, tok_s=round(sum(t) / len(t), 1), lo=round(t[0], 1), hi=round(t[-1], 1), rounds=len(t))


def check(a):
    """Loss (cross-entropy on 512 classes), input gradient and all weight gradients against the first variant."""
    import torch
    F = torch.nn.functional
    dt = getattr(torch, a.dtype)
    mm = Model(a.layers, dt)
    torch.manual_seed(1)
    D = mm.cfg.hidden_size
    x = (torch.randn(1, a.seq, D, device="xpu", dtype=dt) * 0.02).requires_grad_()
    head = torch.randn(D, 512, device="xpu") * 0.02
    ids = torch.randint(0, 512, (a.seq,), device="xpu")
    names = ["input"] + [n for n, _ in mm.m.layers.named_parameters()]
    ref = None
    for v in a.variants:
        mm.use(v)
        x.grad = None
        mm.m.zero_grad(set_to_none=True)
        loss = F.cross_entropy(mm.m(inputs_embeds=x, use_cache=False).last_hidden_state[0].float() @ head, ids)
        loss.backward()
        got = [x.grad.cpu()] + [p.grad.cpu() for p in mm.m.layers.parameters()]
        if ref is None:
            ref, loss0 = got, loss.item()
        e = [((p.float() - q.float()).norm() / (q.float().norm() + 1e-30)).item() for p, q in zip(got, ref)]
        w = max(range(len(e)), key=e.__getitem__)
        emit(part="check", variant=v, ref=a.variants[0], dtype=a.dtype, layers=a.layers, seq=a.seq, loss=loss.item(),
             loss_diff=loss.item() - loss0, n_grads=len(e), exact=sum(i == 0 for i in e), worst=names[w], worst_err=e[w],
             median_err=sorted(e)[len(e) // 2])


def core(a, path):
    """One gated_delta_net forward below no_grad at the 27B shapes, with a sync after each call."""
    import torch
    import gdn
    r = lambda *s: torch.randn(*s, device="xpu")
    q, k, v = (r(1, a.seq, h, 128).bfloat16() for h in (16, 16, 48))
    g, b = -torch.nn.functional.softplus(r(1, a.seq, 48)).bfloat16(), r(1, a.seq, 48).sigmoid().bfloat16()
    with torch.no_grad():
        pp = gdn._preprocess(q, k, v, g, b, 64, True)[:6]
        fns = {"preprocess": lambda: gdn._preprocess(q, k, v, g, b, 64, True),
               "scan torch": lambda: gdn._scan(*pp, None), "scan kernel": lambda: gdn.scan_auto(*pp, None),
               "forward torch": lambda: gdn.gated_delta_net(q, k, v, g, b, scan=gdn._scan),
               "forward kernel": lambda: gdn.gated_delta_net(q, k, v, g, b, scan=gdn.scan_auto)}
        for rd in range(a.rounds):
            for n, f in fns.items():
                s, p = measure.repeat(f, a.secs, path)
                emit(part="core", round=rd, what=n, ms=round(s * 1e3, 2), **p)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--variants", nargs="+", default=["nr:stack", "nr:hf", "nr:fnreplay", "re:stack", "re:fastfwd"])
    ap.add_argument("--layers", type=int, default=8)
    ap.add_argument("--seq", type=int, default=4096)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--secs", type=float, default=15)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--core", action="store_true")
    ap.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float32"], help="for --check")
    a = ap.parse_args()
    path, stop = measure.sampler()  # forks, so it must start before torch
    import gdn
    assert gdn.scan_kernel() is not None, "gdn_scan.so is not built: the kernel variants would measure torch"
    if a.check:
        check(a)
    elif a.core:
        core(a, path)
    else:
        speed(a, path)
    stop.set()


if __name__ == "__main__":
    main()
