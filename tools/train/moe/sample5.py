"""One card's 5-layer share of Qwen4-35B-A3B: tok/s, time shares, and parity checks.

Supports:
  --scans stack core hf kernel   (core = a7b82ffe gdn_ops.connect with fast Core + light norms)
  --recompute all|core|core_moe|none
  --experts bmm|xmx
  --hc-count 1|4                 (default: keep config's hc_count, which is 4 in Qwen4-35B)

Modes:
  speed   tok/s of both forms (4 linear + 1 full, 3 linear + 2 full), fixed expert routes
  split   ms of each part of a linear and full layer (including fine-grained "other 18%" breakdown)
  check   loss and gradients against transformers reference: FP32 1-layer, BF16 5-layer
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
    """Import measure.py and wire scan/expert/recompute selection."""
    sys.path[:0] = [HERE, os.path.join(HERE, "experts_ext"), a.measure]
    # ops/layers parent for `import gdn_ops`
    ops_parent = os.path.dirname(os.path.abspath(a.ops))
    if ops_parent not in sys.path:
        sys.path.insert(0, ops_parent)
    import measure  # imports no torch at top so sampler can fork

    measure.HERE = HERE
    os.makedirs(os.path.join(HERE, "logs"), exist_ok=True)
    build = measure.build

    def build_with_opts(args, *rest, **kw):
        out = build(args, *rest, **kw)
        use_experts(a.experts)
        use_scan(measure, args.gdn, a.ops)
        fix_routes(out[0], args.sigma)
        return out
    measure.build = build_with_opts
    return measure


def fix_routes(m, sigma):
    import torch
    for i, layer in enumerate(m.layers):
        gen, n = torch.Generator().manual_seed(i), m.config.num_experts
        layer.mlp.gate.pop = (torch.randn(n, generator=gen) * sigma).to("xpu")
        u = torch.rand(SEQ, n, generator=gen).clamp(1e-6, 1 - 1e-6)
        layer.mlp.gate.noise = {SEQ: -torch.log(-torch.log(u)).to("xpu")}


def timed(measure, fn, secs, path):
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


def use_experts(name):
    from transformers.models.qwen4_moe import modeling_qwen4_moe as M
    if name == "bmm":
        import moe_experts
        M.Qwen4MoeTextExperts.forward = moe_experts.qwen4moe_experts_forward
    elif name == "xmx":
        import moe_experts_xpu
        M.Qwen4MoeTextExperts.forward = moe_experts_xpu.qwen4moe_experts_xmx
    else:
        raise ValueError(f"unknown experts: {name}")


def use_scan(measure, name, ops):
    from transformers.models.qwen4_moe import modeling_qwen4_moe as M
    if not hasattr(M, "_orig_gdr"):
        M._orig_gdr = M.torch_chunk_gated_delta_rule
        M._orig_rmsnorm = M.Qwen4MoeTextRMSNorm.forward
        M._orig_rmsnorm_gated = M.Qwen4MoeTextRMSNormGated.forward
    # Always restore norms first so stack/hf run unmodified norms
    M.Qwen4MoeTextRMSNorm.forward = M._orig_rmsnorm
    M.Qwen4MoeTextRMSNormGated.forward = M._orig_rmsnorm_gated
    if name == "core":
        from gdn_ops.connect import connect
        M.torch_chunk_gated_delta_rule = M._orig_gdr
        connect(M)
    elif name == "kernel":
        from scan_connect import connect as scan_connect
        scan_connect(M, ops)
    elif name == "stack":
        M.torch_chunk_gated_delta_rule = measure.gdn_stack
    elif name == "hf":
        M.torch_chunk_gated_delta_rule = M._orig_gdr
    else:
        raise ValueError(f"unknown scan: {name}")
    return M


def args_for(gdn, layers=5, ckpt=(1,), secs=6.0):
    return types.SimpleNamespace(cmd="layers", model="35b", layers=layers, batch=[1], ckpt=list(ckpt), seq=SEQ,
                                 experts="bmm", gdn=gdn, sigma=0.8, ple=False, parts=False, secs=secs)


def set_form(measure, form, hc_count=None, source={}):
    if not source:
        source.update(json.load(open(measure.CFG["35b"])))
        source["kinds"] = list(source["text_config"]["layer_types"])
        source["orig_hc"] = source["text_config"].get("hc_count", 4)
    source["text_config"]["layer_types"] = source["kinds"][FORMS[form]]
    if hc_count is not None:
        source["text_config"]["hc_count"] = hc_count
    else:
        source["text_config"]["hc_count"] = source["orig_hc"]
    path = os.path.join(HERE, "logs", "sample5-config.json")
    with open(path, "w") as f:
        json.dump(source, f)
    measure.CFG["35b"] = path


def run_layers(m, x, recompute, use_run_layer):
    import torch
    from transformers.masking_utils import create_compression_mask
    pos = torch.arange(x.shape[1], device=x.device)[None]
    pe = m.rotary_emb(x, pos)
    amask = create_compression_mask(config=m.config, inputs_embeds=x, attention_mask=None, cache=None)
    h = x
    if getattr(m.config, "hc_count", 1) > 1 and h.shape[-1] == m.config.hidden_size:
        h = h.repeat(1, 1, m.config.hc_count)
    if use_run_layer:
        from gdn_ops.connect import run_layer
        for layer in m.layers:
            h = run_layer(layer, h, recompute=recompute, attention_mask=amask, position_ids=pos, position_embeddings=pe)
    else:
        from torch.utils.checkpoint import checkpoint
        for layer in m.layers:
            h = checkpoint(layer, h, use_reentrant=False, attention_mask=amask, position_ids=pos, position_embeddings=pe)
    return h


def speed(measure, a):
    path, stop = measure.sampler()
    import torch
    tot = torch.xpu.get_device_properties(0).total_memory / (1024 ** 3)
    torch.xpu.set_per_process_memory_fraction(min(1.0, 30.0 / tot), 0)
    for form in FORMS:
        set_form(measure, form, a.hc_count)
        m, cfg, _ = measure.build(args_for("stack"), 5, False)
        m.gradient_checkpointing_disable()
        if getattr(a, "fast_other", False):
            import fast_other
            fast_other.patch_qwen4_other(m)
        x = (torch.randn(1, SEQ, cfg.hidden_size, device="xpu", dtype=torch.bfloat16) * 0.02).requires_grad_()
        h_dim = cfg.hidden_size * getattr(cfg, "hc_count", 1)
        gr = torch.randn(1, SEQ, h_dim, device="xpu", dtype=torch.bfloat16) * 1e-3

        for r in range(a.rounds):
            for scan in a.scans[::-1 if r % 2 else 1]:
                use_scan(measure, scan, a.ops)
                use_experts(a.experts)
                if getattr(a, "fast_other", False):
                    import fast_other
                    fast_other.patch_qwen4_other(m)
                recomp = a.recompute if scan == "core" else "all"
                use_rl = (scan == "core")

                def stage():
                    y = run_layers(m, x, recomp, use_rl)
                    y.backward(gr)

                torch.xpu.reset_peak_memory_stats()
                ms, p = timed(measure, stage, a.secs, path)
                n = torch.stack([torch.bincount(l.mlp.gate.last.view(-1), minlength=cfg.num_experts) for l in m.layers]).float()
                show(form=form, scan=scan, experts=a.experts, recompute=recomp, hc_count=cfg.hc_count,
                     fast_other=bool(a.fast_other), round=r,
                     tok_s=round(SEQ / ms * 1e3), ms=round(ms, 1), **p,
                     vram_alloc_gib=round(torch.xpu.max_memory_allocated() / 2**30, 2),
                     vram_res_gib=round(torch.xpu.max_memory_reserved() / 2**30, 2),
                     spread_max_over_mean=round((n.max(1).values / n.mean(1)).mean().item(), 2))
        del m, x, gr
        torch.xpu.empty_cache()
    stop.set()


def split(measure, a):
    path, stop = measure.sampler()
    import torch
    tot = torch.xpu.get_device_properties(0).total_memory / (1024 ** 3)
    torch.xpu.set_per_process_memory_fraction(min(1.0, 30.0 / tot), 0)
    set_form(measure, "4 linear + 1 full", a.hc_count)
    m, cfg, _ = measure.build(args_for("stack"), 5, False)
    m.gradient_checkpointing_disable()
    if getattr(a, "fast_other", False):
        import fast_other
        fast_other.patch_qwen4_other(m)
    lin, full, cap = m.layers[0], m.layers[3], {}
    mods = {
        "linear layer": lin,
        "attn_hc": lin.attn_hyper_connection,
        "mlp_hc": lin.mlp_hyper_connection,
        "linear attention": lin.linear_attn,
        "MoE block": lin.mlp,
        "router": lin.mlp.gate,
        "shared_expert": lin.mlp.shared_expert,
        "experts": lin.mlp.experts,
        "full layer": full,
        "full attention": full.self_attn,
        "full indexer": full.self_attn.indexer,
    }
    hooks = [mod.register_forward_pre_hook(lambda _, ar, kw, k=k: cap.__setitem__(k, (ar, kw)), with_kwargs=True)
             for k, mod in mods.items()]
    x = torch.randn(1, SEQ, cfg.hidden_size, device="xpu", dtype=torch.bfloat16) * 0.02
    M = use_scan(measure, "stack", a.ops)
    use_experts(a.experts)

    def spy(*ar, **kw):
        cap.setdefault("scan core", (ar, kw))
        return measure.gdn_stack(*ar, **kw)
    M.torch_chunk_gated_delta_rule = spy
    with torch.no_grad():
        run_layers(m, x, "all", False)
    for h in hooks:
        h.remove()
    leaf = lambda v: v.detach().requires_grad_() if torch.is_tensor(v) and v.is_floating_point() else v

    for scan in a.scans:
        M = use_scan(measure, scan, a.ops)
        use_experts(a.experts)
        if getattr(a, "fast_other", False):
            import fast_other
            fast_other.patch_qwen4_other(m)
        ms = {}
        order = ("linear layer", "attn_hc", "mlp_hc", "linear attention", "scan core",
                 "MoE block", "router", "shared_expert", "experts",
                 "full layer", "full attention", "full indexer")
        for k in order:
            ar, kw = cap[k]
            ar = [leaf(v) for v in ar]
            if k == "scan core":
                kw = {n: leaf(v) for n, v in kw.items()}
            fn = M.torch_chunk_gated_delta_rule if k == "scan core" else mods[k]

            def fwd():
                y = fn(*ar, **kw)
                return y[0] if isinstance(y, tuple) else y

            out0 = fwd()
            if not out0.requires_grad:
                sf, p = timed(measure, fwd, a.secs / 2, path)
                ms[k] = sf * 2
                show(scan=scan, experts=a.experts, part=k, ms_fwd=round(sf, 2), ms_fwd_bwd=0.0, ms_with_recompute=round(sf * 2, 2), **p)
                continue
            g = torch.randn_like(out0) * 1e-3
            sf, _ = timed(measure, fwd, a.secs / 2, path)
            sb, p = timed(measure, lambda: fwd().backward(g), a.secs, path)
            ms[k] = sf + sb
            show(scan=scan, experts=a.experts, part=k, ms_fwd=round(sf, 2), ms_fwd_bwd=round(sb, 2), ms_with_recompute=round(ms[k], 2), **p)
        for form, (nl, nf) in {"4 linear + 1 full": (4, 1), "3 linear + 2 full": (3, 2)}.items():
            parts = {
                "experts": 5 * ms["experts"],
                "shared_expert": 5 * ms["shared_expert"],
                "router+moe_other": 5 * (ms["MoE block"] - ms["experts"] - ms["shared_expert"]),
                "scan core": nl * ms["scan core"],
                "rest of linear attention": nl * (ms["linear attention"] - ms["scan core"]),
                "full attention": nf * ms["full attention"],
                "hc_mixers (attn+mlp)": 5 * (ms["attn_hc"] + ms["mlp_hc"]),
                "residual_inject_other": nl * (ms["linear layer"] - ms["linear attention"] - ms["MoE block"] - ms["attn_hc"] - ms["mlp_hc"])
                + nf * (ms["full layer"] - ms["full attention"] - ms["MoE block"] - ms["attn_hc"] - ms["mlp_hc"]),
            }
            total = sum(parts.values())
            show(shares=form, scan=scan, expert_impl=a.experts, sum_ms=round(total, 1),
                 **{k: [round(v, 1), f"{100 * v / total:.1f}%"] for k, v in parts.items()})
    stop.set()


def check(measure, a):
    import torch
    F = torch.nn.functional
    tot = torch.xpu.get_device_properties(0).total_memory / (1024 ** 3)
    torch.xpu.set_per_process_memory_fraction(min(1.0, 30.0 / tot), 0)

    def rel(p, q):
        d = n = 0.0
        for u, v in zip(p.reshape(-1).split(2**26), q.reshape(-1).split(2**26)):
            v = v.to("xpu").float()
            d, n = d + (u.float() - v).square().sum().item(), n + v.square().sum().item()
        return (d / max(n, 1e-60)) ** 0.5

    set_form(measure, "4 linear + 1 full", a.hc_count)
    for dt, layers in ((torch.float32, 1), (torch.bfloat16, 5)):
        m, cfg, _ = measure.build(args_for("hf"), layers, False, dt)
        m.gradient_checkpointing_disable()
        gen = torch.Generator("xpu").manual_seed(3)
        x = (torch.randn(1, SEQ, cfg.hidden_size, device="xpu", dtype=dt, generator=gen) * 0.02).requires_grad_()
        h_dim = cfg.hidden_size * getattr(cfg, "hc_count", 1)
        head = torch.randn(h_dim, 512, device="xpu", generator=gen) * 0.02
        ids = torch.randint(0, 512, (SEQ,), device="xpu", generator=gen)
        ref = None
        for scan in ("stack", "core"):
            use_scan(measure, scan, a.ops)
            use_experts("bmm" if scan == "stack" else a.experts)
            if scan == "core" and getattr(a, "fast_other", False):
                import fast_other
                fast_other.patch_qwen4_other(m)
            recomp = a.recompute if scan == "core" else "all"
            m.zero_grad(set_to_none=True)
            x.grad = None
            h_out = run_layers(m, x, recomp, scan == "core")
            loss = F.cross_entropy(h_out[0].float() @ head, ids)
            loss.backward()
            grads = {"input": x.grad, **{n: p.grad for n, p in m.layers.named_parameters() if p.grad is not None}}
            if ref is None:
                ref = {n: g.cpu() for n, g in grads.items()}
                show(check=str(dt), layers=layers, scan=scan, experts=a.experts, loss=loss.item(), n_grads=len(grads))
                continue
            assert grads.keys() == ref.keys(), grads.keys() ^ ref.keys()
            err = sorted((rel(g, ref[n]), n) for n, g in grads.items())
            show(check=str(dt), layers=layers, scan=scan, experts=a.experts, recompute=recomp,
                 loss=loss.item(), input_grad_err=round(rel(x.grad, ref["input"]), 8),
                 median_err=round(err[len(err) // 2][0], 8), worst=[[n, round(e, 8)] for e, n in err[-3:]])
        del m, x, ref, grads
        torch.xpu.empty_cache()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["speed", "split", "check"])
    ap.add_argument("--measure", required=True)
    ap.add_argument("--ops", required=True)
    ap.add_argument("--scans", nargs="+", default=["stack", "core"])
    ap.add_argument("--experts", choices=["bmm", "xmx"], default="bmm")
    ap.add_argument("--recompute", choices=["all", "core", "core_moe", "none"], default="all")
    ap.add_argument("--hc-count", type=int, default=None)
    ap.add_argument("--fast-other", action="store_true")
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--secs", type=float, default=5)
    a = ap.parse_args()
    {"speed": speed, "split": split, "check": check}[a.mode](setup(a), a)
