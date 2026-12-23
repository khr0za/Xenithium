"""One card's 5-layer share of Qwen4-35B-A3B: tok/s, time shares, and a check of the scan kernel.

40 layers = 30 linear + 10 full, so six cards hold 4 linear + 1 full and two cards hold
3 linear + 2 full. The slowest card sets the speed of the pipeline. This drives the speed
harness (measure.py, owned by the ft.py session) without a change to it. The experts are `bmm`.

    speed   tok/s of both forms, for each scan in the same run
    split   ms of each part of a linear and of a full layer (forward + backward + recompute)
    check   loss and gradients against the transformers scan: FP32 on 1 linear layer, BF16 on 5 layers

The expert routes are fixed (seeded), because the load of the largest expert moves the speed by 10%.
Only the sensors of the card under test are read. Run on core5 in the card 4 sandbox:
    CARD_BDF=0000:83:00.0 <...>/ops/layers/card4.sh <venv python> sample5.py speed \\
        --measure <folder of measure.py> --ops <folder of the scan operator>
"""
import argparse
import json
import os
import sys
import time
import types

HERE = os.path.dirname(os.path.abspath(__file__))
FORMS = {"4 linear + 1 full": slice(0, 5), "3 linear + 2 full": slice(3, 8)}
SEQ = 4096


def show(**kw):
    print(json.dumps(kw), flush=True)


def setup(a):
    """Import the harness, send its files to this folder, and let build() also accept gdn='kernel'."""
    sys.path[:0] = [HERE, a.measure]
    import measure  # imports no torch at the top, so its sampler process can fork first

    measure.HERE = HERE
    os.makedirs(os.path.join(HERE, "logs"), exist_ok=True)
    build = measure.build

    def build_with_scan(args, *rest, **kw):
        out = build(args, *rest, **kw)
        use_scan(measure, args.gdn, a.ops)
        fix_routes(out[0], args.sigma)
        return out
    measure.build = build_with_scan
    return measure


def fix_routes(m, sigma):
    """The router of measure.py makes its popularity and noise from a seed that changes for each model."""
    import torch
    for i, layer in enumerate(m.layers):
        gen, n = torch.Generator().manual_seed(i), m.config.num_experts
        layer.mlp.gate.pop = (torch.randn(n, generator=gen) * sigma).to("xpu")
        u = torch.rand(SEQ, n, generator=gen).clamp(1e-6, 1 - 1e-6)
        layer.mlp.gate.noise = {SEQ: -torch.log(-torch.log(u)).to("xpu")}


def timed(measure, fn, secs, path):
    """Warm up, then run fn for at least `secs` seconds. Returns ms for each call, watts and MHz.
    host_ms is the time until fn returns: near the full time, the CPU limits the speed, not the card."""
    import torch
    for _ in range(2):
        fn()
    torch.xpu.synchronize()
    n, host, t0 = 0, 0.0, time.time()
    while n < 2 or time.time() - t0 < secs:
        t = time.time()
        fn()
        host += time.time() - t
        torch.xpu.synchronize()
        n += 1
    t1 = time.time()
    return (t1 - t0) / n * 1e3, dict(measure.power(path, t0, t1), host_ms=round(host / n * 1e3, 1))


def behind_queue(measure, fn, secs, path):
    """ms of fn when the card already has work in its queue: the time that the card itself needs,
    without the time in which it waits for the next launch. fn must have no host sync."""
    import torch
    w = torch.randn(4096, 4096, device="xpu", dtype=torch.bfloat16)

    def queue():
        for _ in range(150):
            w @ w
    alone, _ = timed(measure, queue, secs, path)
    both, p = timed(measure, lambda: (queue(), fn()), secs, path)
    return both - alone, dict(p, queue_ms=round(alone, 1))


def use_scan(measure, name, ops):
    from scan_connect import connect
    from transformers.models.qwen4_moe import modeling_qwen4_moe as M
    if not hasattr(M, "hf_rule"):
        M.hf_rule = M.torch_chunk_gated_delta_rule if M.torch_chunk_gated_delta_rule is not measure.gdn_stack else None
    if name == "kernel":
        connect(M, ops)
    else:
        M.torch_chunk_gated_delta_rule = {"stack": measure.gdn_stack, "hf": M.hf_rule}[name]
    return M


def args_for(gdn, layers=5, ckpt=(1,), secs=6.0):
    return types.SimpleNamespace(cmd="layers", model="35b", layers=layers, batch=[1], ckpt=list(ckpt), seq=SEQ,
                                 experts="bmm", gdn=gdn, sigma=0.8, ple=False, parts=False, secs=secs)


def set_form(measure, form, source={}):
    if not source:
        source.update(json.load(open(measure.CFG["35b"])))
        source["kinds"] = list(source["text_config"]["layer_types"])
    source["text_config"]["layer_types"] = source["kinds"][FORMS[form]]
    path = os.path.join(HERE, "logs", "sample5-config.json")
    with open(path, "w") as f:
        json.dump(source, f)
    measure.CFG["35b"] = path


def speed(measure, a):
    path, stop = measure.sampler()
    import torch
    for form in FORMS:
        set_form(measure, form)
        m, cfg, _ = measure.build(args_for("stack"), 5, True)
        x = (torch.randn(1, SEQ, cfg.hidden_size, device="xpu", dtype=torch.bfloat16) * 0.02).requires_grad_()
        gr = torch.randn_like(x) * 1e-3

        def stage():
            m(inputs_embeds=x, use_cache=False).last_hidden_state.backward(gr)
        for r in range(a.rounds):  # one model, and the scans take turns: A B, B A, ...
            for scan in a.scans[::-1 if r % 2 else 1]:
                use_scan(measure, scan, a.ops)
                torch.xpu.reset_peak_memory_stats()
                ms, p = timed(measure, stage, a.secs, path)
                n = torch.stack([torch.bincount(l.mlp.gate.last.view(-1), minlength=cfg.num_experts) for l in m.layers]).float()
                show(form=form, scan=scan, round=r, tok_s=round(SEQ / ms * 1e3), ms=round(ms, 1), **p,
                     vram_gib=round(torch.xpu.max_memory_allocated() / 2**30, 2),
                     spread_max_over_mean=round((n.max(1).values / n.mean(1)).mean().item(), 2))
        del m, x, gr
        torch.xpu.empty_cache()
    stop.set()


def split(measure, a):
    path, stop = measure.sampler()
    import torch
    set_form(measure, "4 linear + 1 full")
    m, cfg, _ = measure.build(args_for("stack"), 5, False)
    lin, full, cap = m.layers[0], m.layers[3], {}
    mods = {"linear layer": lin, "linear attention": lin.linear_attn, "MoE block": lin.mlp, "experts": lin.mlp.experts,
            "full layer": full, "full attention": full.self_attn}
    hooks = [mod.register_forward_pre_hook(lambda _, ar, kw, k=k: cap.__setitem__(k, (ar, kw)), with_kwargs=True)
             for k, mod in mods.items()]
    x = torch.randn(1, SEQ, cfg.hidden_size, device="xpu", dtype=torch.bfloat16) * 0.02
    M = use_scan(measure, "stack", a.ops)

    def spy(*ar, **kw):
        cap.setdefault("scan core", (ar, kw))
        return measure.gdn_stack(*ar, **kw)
    M.torch_chunk_gated_delta_rule = spy
    with torch.no_grad():
        m(inputs_embeds=x, use_cache=False)
    for h in hooks:
        h.remove()
    leaf = lambda v: v.detach().requires_grad_() if torch.is_tensor(v) and v.is_floating_point() else v

    for scan in a.scans:
        M = use_scan(measure, scan, a.ops)
        ms = {}
        for k in ("linear layer", "linear attention", "scan core", "MoE block", "experts", "full layer", "full attention"):
            ar, kw = cap[k]
            ar = [leaf(v) for v in ar]
            if k == "scan core":  # g and beta carry a gradient in the layer
                kw = {n: leaf(v) for n, v in kw.items()}
            fn = M.torch_chunk_gated_delta_rule if k == "scan core" else mods[k]

            def fwd():
                y = fn(*ar, **kw)
                return y[0] if isinstance(y, tuple) else y
            g = torch.randn_like(fwd()) * 1e-3
            sf, _ = timed(measure, fwd, a.secs / 2, path)
            sb, p = timed(measure, lambda: fwd().backward(g), a.secs, path)
            ms[k] = sf + sb
            if k == "scan core":
                for what, f in (("forward", fwd), ("forward + backward", lambda: fwd().backward(g))):
                    q, pq = behind_queue(measure, f, a.secs, path)
                    show(scan=scan, part=f"scan core, {what}, behind a full queue", ms=round(q, 2), **pq)
            show(scan=scan, part=k, ms_fwd=round(sf, 2), ms_fwd_bwd=round(sb, 2), ms_with_recompute=round(ms[k], 2), **p)
        for form, (nl, nf) in {"4 linear + 1 full": (4, 1), "3 linear + 2 full": (3, 2)}.items():
            parts = {
                "experts": 5 * ms["experts"],
                "rest of MoE block": 5 * (ms["MoE block"] - ms["experts"]),
                "scan core": nl * ms["scan core"],
                "rest of linear attention": nl * (ms["linear attention"] - ms["scan core"]),
                "full attention": nf * ms["full attention"],
                "residual mixing": nl * (ms["linear layer"] - ms["linear attention"] - ms["MoE block"])
                + nf * (ms["full layer"] - ms["full attention"] - ms["MoE block"])}
            total = sum(parts.values())
            show(shares=form, scan=scan, sum_ms=round(total), **{k: [round(v), f"{100 * v / total:.0f}%"] for k, v in parts.items()})
    stop.set()


def check(measure, a):
    import torch
    F = torch.nn.functional

    def rel(p, q):  # in pieces, so that a 0.5-billion-element expert gradient needs little VRAM
        d = n = 0.0
        for u, v in zip(p.reshape(-1).split(2**26), q.reshape(-1).split(2**26)):
            v = v.to("xpu").float()
            d, n = d + (u.float() - v).square().sum().item(), n + v.square().sum().item()
        return (d / max(n, 1e-60)) ** 0.5

    set_form(measure, "4 linear + 1 full")
    for dt, layers in ((torch.float32, 1), (torch.bfloat16, 5)):
        m, cfg, _ = measure.build(args_for("hf"), layers, True, dt)
        gen = torch.Generator("xpu").manual_seed(3)
        x = (torch.randn(1, SEQ, cfg.hidden_size, device="xpu", dtype=dt, generator=gen) * 0.02).requires_grad_()
        head = torch.randn(cfg.hidden_size, 512, device="xpu", generator=gen) * 0.02
        ids = torch.randint(0, 512, (SEQ,), device="xpu", generator=gen)
        ref = None
        for scan in ("hf", "hf", "stack", "kernel"):  # the second hf run shows the noise of the card
            use_scan(measure, scan, a.ops)
            m.zero_grad(set_to_none=True)
            x.grad = None
            loss = F.cross_entropy(m(inputs_embeds=x, use_cache=False).last_hidden_state[0].float() @ head, ids)
            loss.backward()
            grads = {"input": x.grad, **{n: p.grad for n, p in m.layers.named_parameters() if p.grad is not None}}
            if ref is None:
                ref = {n: g.cpu() for n, g in grads.items()}
                show(check=str(dt), layers=layers, scan=scan, loss=loss.item(), n_grads=len(grads))
                continue
            assert grads.keys() == ref.keys(), grads.keys() ^ ref.keys()
            err = sorted((rel(g, ref[n]), n) for n, g in grads.items())
            show(check=str(dt), layers=layers, scan=scan, loss=loss.item(), input_grad_err=rel(x.grad, ref["input"]),
                 median_err=err[len(err) // 2][0], worst=[[n, round(e, 8)] for e, n in err[-3:]])
        del m, x, ref, grads
        torch.xpu.empty_cache()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["speed", "split", "check"])
    ap.add_argument("--measure", required=True)
    ap.add_argument("--ops", required=True)
    ap.add_argument("--scans", nargs="+", default=["stack", "kernel"])
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--secs", type=float, default=6)
    a = ap.parse_args()
    {"speed": speed, "split": split, "check": check}[a.mode](setup(a), a)
