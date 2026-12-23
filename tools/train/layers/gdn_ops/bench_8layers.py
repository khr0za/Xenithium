#!/usr/bin/env python3
"""8 layers of Qwen3.8-27B (6 linear + 2 full attention) on one card: tok/s for each form of the scan.

Uses the model build, the stage and the power sampler of ../../../speed/measure.py (the source of
the 1,561 and 1,936 tok/s baselines), so the numbers compare. One model, one process; the variants
take turns in each round, so a drift of clock or temperature hits all of them.

A variant is <checkpoint mode>:<scan>.
  nr = use_reentrant=False, as in ft.py and in the baselines. Both forward passes run with grad on.
  keep = no checkpointing of the layer. Only the gated-delta operator is recomputed.
  none = no recompute at all.
  hf      the transformers code
  stack   gated_delta_net with the torch scan
  kernel  gated_delta_net with scan_fn.scan (SYCL kernel, forward and backward)
  core    core_fn.gated_delta_core (the kernel, and a hand-written backward for the whole operator)
  norms   core, and the two RMS norms of norm_fn
To add a form, add one line to forms().

Modes: --rounds N (speed), --check (loss and gradients against the first variant), --loss (training on
one repeated batch), --core (the operator alone).
Run it with card4.sh, which takes gpu4.lock and shows only card 4. Do not set ZE_AFFINITY_MASK: it does
not keep the other cards closed. The bench does not read the other cards.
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
import norm_fn  # noqa: E402

measure.HERE = HERE  # samples go here, not in the folder of the speed session
measure.others = lambda: (time.time(), {})  # do not read the energy counters of the other cards
os.makedirs(f"{HERE}/logs", exist_ok=True)


CALLS = {"kernel": 0}


def forms():
    from functools import partial
    from transformers.models.qwen3_5 import modeling_qwen3_5 as M
    from core_fn import gated_delta_core
    from gdn import gated_delta_net

    def core(query, key, value, g, beta, initial_state=None, output_final_state=False, use_qk_l2norm_in_kernel=False, **_):
        assert initial_state is None and not output_final_state and use_qk_l2norm_in_kernel
        return gated_delta_core(query, key, value, g, beta), None
    return {"hf": M.torch_chunk_gated_delta_rule, "stack": partial(gated_delta_net, torch_scan=True), "kernel": gated_delta_net,
            "core": core, "norms": core}


def watch_kernel():
    """Count the launches of the SYCL kernel, and stop when scan_fn falls back to torch."""
    import scan_fn
    ext = scan_fn._kernel()
    assert ext is not None, "build_recur/gdn_recur.so is not built: `kernel` would measure torch"

    def recur(*a):
        CALLS["kernel"] += 1
        return ext.recur(*a)

    def no_fallback(*_):
        raise RuntimeError("scan_fn used recur_torch: the kernel did not run")
    scan_fn._ext, scan_fn.recur_torch = SimpleNamespace(recur=recur), no_fallback


def burst(f, secs, path):
    """Seconds for each call and power, for a window of calls with one sync at the end."""
    import torch
    f(); f(); torch.xpu.synchronize()
    t0 = time.time(); f(); torch.xpu.synchronize()
    n = max(3, int(secs / (time.time() - t0)))
    t0 = time.time()
    for _ in range(n):
        f()
    torch.xpu.synchronize()
    t1 = time.time()
    return (t1 - t0) / n, measure.power(path, t0, t1)


def emit(**kw):
    print(json.dumps(kw), flush=True)
    with open(f"{HERE}/results_8layers.jsonl", "a") as f:
        f.write(json.dumps(dict(kw, t=time.strftime("%F %T"))) + "\n")


class Model:
    def __init__(self, layers, dtype=None):
        from transformers.models.qwen3_5 import modeling_qwen3_5 as M
        self.M, self.fns = M, forms()
        self.norms = {c: c.forward for c in (M.Qwen3_5RMSNorm, M.Qwen3_5RMSNormGated)}
        self.m, self.cfg, _ = measure.build(SimpleNamespace(model="27b", gdn="hf", cmd="layers"), layers, True, dtype)

    def use(self, variant):
        import torch
        from torch.utils.checkpoint import checkpoint
        mode, scan = variant.split(":")
        fn = self.fns[scan]
        for c, forward in self.norms.items():
            c.forward = forward
        if scan == "norms":
            norm_fn.connect_norms(self.M)
        if mode == "nr":
            self.m.gradient_checkpointing_enable({"use_reentrant": False})
        elif mode == "none":
            self.m.gradient_checkpointing_disable()
        elif mode == "keep":
            self.m.gradient_checkpointing_disable()
            inner, fn = fn, lambda *ar, **kw: checkpoint(inner, *ar, use_reentrant=False, **kw)
        else:
            raise ValueError(variant)
        self.M.torch_chunk_gated_delta_rule = fn
        torch.xpu.empty_cache()


def speed(a, path):
    import torch
    mm = Model(a.layers)
    torch.manual_seed(1)
    x = (torch.randn(1, a.seq, mm.cfg.hidden_size, device="xpu", dtype=torch.bfloat16) * 0.02).requires_grad_()
    gr = torch.randn_like(x) * 1e-3

    steps = [0]

    def stage():
        steps[0] += 1
        mm.m(inputs_embeds=x, use_cache=False).last_hidden_state.backward(gr)

    res = {v: [] for v in a.variants}
    for r in range(a.rounds):
        for v in a.variants:
            mm.use(v)
            torch.xpu.reset_peak_memory_stats()
            CALLS["kernel"] = steps[0] = 0
            s, p = measure.repeat(stage, a.secs, path)
            res[v].append(s)
            emit(part="stage", round=r, variant=v, layers=a.layers, seq=a.seq, tok_s=round(a.seq / s, 1), ms=round(s * 1e3, 1),
                 joules=round(s * p["watts"], 1), kernel_calls=CALLS["kernel"] / steps[0], vram_gib=round(torch.xpu.max_memory_allocated() / 2**30, 2),
                 reserved_gib=round(torch.xpu.max_memory_reserved() / 2**30, 2), **p)
    for v, s in res.items():
        t = sorted(a.seq / i for i in s)
        emit(part="summary", variant=v, tok_s=round(sum(t) / len(t), 1), lo=round(t[0], 1), hi=round(t[-1], 1), rounds=len(t))


def check(a):
    """Loss (cross-entropy on 512 classes), input gradient and all weight gradients, against the first
    variant. With --ref32: against the transformers code in FP32 on the same weights. This shows which
    BF16 form is nearer to the exact gradient; two BF16 forms differ from each other by rounding."""
    import torch
    F = torch.nn.functional
    dt = getattr(torch, a.dtype)
    mm = Model(a.layers, dt)
    D = mm.cfg.hidden_size
    names = ["input"] + [n for n, _ in mm.m.layers.named_parameters()]

    def grads(variant, x, head, ids):
        mm.use(variant)
        x = x.detach().requires_grad_()
        mm.m.zero_grad(set_to_none=True)
        loss = F.cross_entropy(mm.m(inputs_embeds=x, use_cache=False).last_hidden_state[0].float() @ head, ids)
        loss.backward()
        got = [x.grad.cpu()] + [p.grad.cpu() for p in mm.m.layers.parameters()]
        mm.m.zero_grad(set_to_none=True)
        return loss.item(), got

    for seed in range(1, a.seeds + 1):
        torch.manual_seed(seed)
        x = torch.randn(1, a.seq, D, device="xpu", dtype=dt) * 0.02
        head = torch.randn(D, 512, device="xpu") * 0.02
        ids = torch.randint(0, 512, (a.seq,), device="xpu")
        if a.ref32:
            mm.m.float()
            loss0, ref = grads("nr:hf", x.float(), head, ids)
            mm.m.to(dt)
        else:
            loss0, ref = grads(a.variants[0], x, head, ids)
        for v in a.variants:
            loss, got = grads(v, x, head, ids)
            e = [((p.float() - q.float()).norm() / (q.float().norm() + 1e-30)).item() for p, q in zip(got, ref)]
            w = max(range(len(e)), key=e.__getitem__)
            emit(part="check", variant=v, ref="nr:hf FP32" if a.ref32 else a.variants[0], seed=seed, dtype=a.dtype, layers=a.layers,
                 seq=a.seq, loss=loss, loss_diff=loss - loss0, n_grads=len(e), exact=sum(i == 0 for i in e), worst=names[w],
                 worst_err=e[w], median_err=sorted(e)[len(e) // 2], input_err=e[0])


def train(a):
    """Cross-entropy on one repeated batch: BF16 on the card, FP32 AdamW in RAM. The same start for each variant."""
    import torch
    F = torch.nn.functional
    torch.set_num_threads(24)
    mm = Model(a.layers)
    torch.manual_seed(1)
    head = torch.nn.Parameter((torch.randn(mm.cfg.hidden_size, 512, device="xpu") * 0.02).bfloat16())
    ids = torch.randint(0, 512, (1, a.seq + 1), device="xpu")
    ps = [*mm.m.parameters(), head]
    init = [p.detach().float().cpu() for p in ps]
    for v in a.variants:
        mm.use(v)
        master = [i.clone() for i in init]
        opt = torch.optim.AdamW(master, lr=a.lr, betas=(0.9, 0.95), weight_decay=0.0, fused=True)
        losses = []
        for _ in range(a.steps):
            with torch.no_grad():
                for p, q in zip(ps, master):
                    p.copy_(q)
                    p.grad = None
            h = mm.m(input_ids=ids[:, :-1], use_cache=False).last_hidden_state[0]
            loss = F.cross_entropy((h @ head).float(), ids[0, 1:])
            loss.backward()
            for p, q in zip(ps, master):
                q.grad = p.grad.float().cpu()
            opt.step()
            losses.append(round(loss.item(), 4))
        emit(part="loss", variant=v, layers=a.layers, seq=a.seq, lr=a.lr, losses=losses)


def core(a, path):
    """The operator alone at the 27B shapes, many calls with one sync at the end: forward below no_grad,
    and forward + backward."""
    import torch
    from gdn import _preprocess
    r = lambda *s: torch.randn(*s, device="xpu")
    q, k, v = (r(1, a.seq, h, 128).bfloat16() for h in (16, 16, 48))
    g, b = -torch.nn.functional.softplus(r(1, a.seq, 48)).bfloat16(), r(1, a.seq, 48).sigmoid().bfloat16()
    ts = [t.requires_grad_() for t in (q, k, v, g, b)]
    dy = (r(1, a.seq, 48, 128) * 1e-3).bfloat16()
    fns = {n: (lambda f=f: f(*ts, use_qk_l2norm_in_kernel=True)) for n, f in forms().items()}
    for rd in range(a.rounds):
        for n, f in {"preprocess": lambda: _preprocess(*ts, 64, True), **fns}.items():
            with torch.no_grad():
                s, p = burst(f, a.secs, path)
            emit(part="core", round=rd, what=f"{n} fwd", ms=round(s * 1e3, 2), joules=round(s * p["watts"], 2), **p)
            if n in fns:
                s, p = burst(lambda: torch.autograd.grad(f()[0], ts, dy), a.secs, path)
                emit(part="core", round=rd, what=f"{n} fwd+bwd", ms=round(s * 1e3, 2), joules=round(s * p["watts"], 2), **p)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--variants", nargs="+", default=["nr:stack", "nr:core", "keep:core"])
    ap.add_argument("--layers", type=int, default=8)
    ap.add_argument("--seq", type=int, default=4096)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--secs", type=float, default=15)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--ref32", action="store_true", help="--check against the transformers code in FP32")
    ap.add_argument("--seeds", type=int, default=1, help="for --check")
    ap.add_argument("--core", action="store_true")
    ap.add_argument("--loss", action="store_true")
    ap.add_argument("--steps", type=int, default=12, help="for --loss")
    ap.add_argument("--lr", type=float, default=1e-3, help="for --loss")
    ap.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float32"], help="for --check")
    a = ap.parse_args()
    path, stop = measure.sampler()  # forks, so it must start before torch
    watch_kernel()
    if a.check:
        check(a)
    elif a.loss:
        train(a)
    elif a.core:
        core(a, path)
    else:
        speed(a, path)
    stop.set()


if __name__ == "__main__":
    main()
