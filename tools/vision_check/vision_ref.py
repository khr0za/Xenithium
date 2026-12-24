#!/usr/bin/env python3
"""Reference for image input: the model's own Transformers code on the CPU, and the engine's distance from it.

  vision_ref.py hf     --model DIR --images DIR --out REF [--max-pixels N] [--tokens 48] [--threads N] [--prompts]
  vision_ref.py score  --ref REF --images DIR --base-url http://127.0.0.1:PORT --model NAME [--tokens 48] [--max-kld 0.02]
  vision_ref.py hf     --model DIR --images DIR --out REF --force REF/served.json
  vision_ref.py score  --ref REF [--max-kld 0.02]
  vision_ref.py embeds --ref REF --dump DIR

The order above is the full check. Shorter: `hf --prompts`, `score --base-url`, `hf --force`, `score` (one pass per image, no
greedy tokens of the reference's own). `hf` writes, for each image with one question, the prompt, the ids, the resized
image (all that --prompts does, without the weights), the image rows as they enter the text model (IMAGE.fp32.npy from
the tower in fp32 = the truth, IMAGE.bf16.npy from the tower in bf16) and N greedy tokens with their full-vocabulary log-probs (IMAGE.logp.npy). `score --base-url` lets the server write its own N
greedy tokens with top-20 log-probs into REF/served.json, `hf --force` scores exactly those tokens with the reference
(IMAGE.forced.npy), and `score` without a server gives KLD(P_ref || P_server) in nats per token. Before the forced
run, `score` takes the rows up to the first token that differs from the reference's own.

The text model calculates in fp32 on its bf16 weights and the fp32 tower's rows.
--trust-remote-code runs the Python files of the model folder: read them first. Qwen4 needs it for its processor.
"""
import argparse
import base64
import datetime
import json
import math
import mimetypes
import pathlib
import sys
import time
import types
import urllib.error
import urllib.request

import numpy as np

QUESTION = "Describe this image in detail and write out all the text in it."
VISION = ("visual", "vision_tower", "vision_adapter", "vision_projection", "perception_emb_norm")
SUFFIXES = (".png", ".jpg", ".jpeg", ".webp")


def say(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def images_in(path):
    out = sorted(p for p in pathlib.Path(path).iterdir() if p.suffix.lower() in SUFFIXES)
    if not out:
        sys.exit(f"{path}: no images")
    if len({p.stem for p in out}) != len(out):
        sys.exit(f"{path}: two images with the same name")
    return out


def refs_in(path):
    out = {p.stem: json.loads(p.read_text()) for p in sorted(pathlib.Path(path).glob("*.json")) if p.name != "served.json"}
    out = {name: j for name, j in out.items() if "ids" in j}
    if not out:
        sys.exit(f"{path}: no reference")
    return out


def write_json(path, value):
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False))
    tmp.replace(path)


def distance(x, truth):
    """(relative RMS, mean cosine, min cosine, row of the min) of the rows x against the truth."""
    x, truth = x.astype(np.float64), truth.astype(np.float64)
    cos = (x * truth).sum(-1) / np.maximum(np.linalg.norm(x, axis=-1) * np.linalg.norm(truth, axis=-1), 1e-30)
    return float(np.linalg.norm(x - truth) / np.linalg.norm(truth)), float(cos.mean()), float(cos.min()), int(cos.argmin())


# ---- hf


def bf16_through_fp32():
    """torch's bf16 products of many rows and its bf16 depthwise convolutions are slow on a CPU without AVX512: take them
    in fp32 and round the result to bf16.

    That is what a bf16 product is (fp32 sums, one rounding at the end). torch's own is fast for one row.
    """
    import torch
    import torch.nn.functional as F

    linear, conv1d, sdpa, bf16, buffer = F.linear, F.conv1d, F.scaled_dot_product_attention, torch.bfloat16, torch.empty(0)

    def fast_linear(x, w, bias=None):
        nonlocal buffer
        if x.dtype == torch.float32 and w.dtype == bf16:  # the text model in fp32 (text_in_fp32): bf16 weights, no rounding of the result
            if buffer.numel() < w.numel():
                buffer = torch.empty(w.numel())
            return linear(x, buffer[: w.numel()].view(w.shape).copy_(w), None if bias is None else bias.float())
        if x.dtype != bf16 or w.dtype != bf16 or x.numel() == x.shape[-1]:
            return linear(x, w, bias)
        if buffer.numel() < w.numel():
            buffer = torch.empty(w.numel())
        wide = buffer[: w.numel()].view(w.shape).copy_(w)
        return linear(x.float(), wide, None if bias is None else bias.float()).to(bf16)

    def fast_conv1d(input, weight, bias=None, *a, **kw):
        if weight.dtype != bf16:
            return conv1d(input, weight, bias, *a, **kw)
        return conv1d(input.float(), weight.float(), None if bias is None else bias.float(), *a, **kw).to(bf16)

    def fast_sdpa(q, k, v, attn_mask=None, **kw):
        if q.dtype != bf16:
            return sdpa(q, k, v, attn_mask=attn_mask, **kw)
        if attn_mask is not None and attn_mask.dtype == bf16:
            attn_mask = attn_mask.float()
        return sdpa(q.float(), k.float(), v.float(), attn_mask=attn_mask, **kw).to(bf16)

    F.linear, F.conv1d, F.scaled_dot_product_attention = fast_linear, fast_conv1d, fast_sdpa


def text_in_fp32(model):
    """The text model calculates in fp32 on its bf16 weights: its embeddings come out in fp32, and its convolutions, which round
    their input to their weights' type, get fp32 weights. In bf16 the rounding alone moves Qwen4's answers by 0.1 nats."""
    import torch

    for m in model.modules():
        if isinstance(m, torch.nn.Embedding):
            m.register_forward_hook(lambda m, args, out: out.float())
        elif isinstance(m, torch.nn.Conv1d):
            m.float()


def fp8_experts(model, folder):
    """Qwen4's experts and n-gram table from its FP8 checkpoint, widened to fp32 at each use: what the FP8 weights alone change."""
    import torch
    import torch.nn.functional as F
    from safetensors import safe_open

    where = {}
    for f in sorted(pathlib.Path(folder).glob("*.safetensors")):
        h = safe_open(f, "pt")
        where.update((k, h) for k in h.keys())
    get = lambda k: where[k].get_tensor(k)

    def block(name):  # one scale for each 128 x 128 weights
        return get(name + ".weight").to(torch.float32) * get(name + ".weight_scale_inv").repeat_interleave(128, 0).repeat_interleave(128, 1)

    def forward(m, at, x, index, weights):
        out = torch.zeros_like(x)
        for e in index.unique().tolist():
            if e >= m.num_experts:
                continue
            token, place = torch.where(index == e)
            h = x[token].float()
            h = m.act_fn(F.linear(h, block(f"{at}{e}.gate_proj"))) * F.linear(h, block(f"{at}{e}.up_proj"))
            out.index_add_(0, token, (F.linear(h, block(f"{at}{e}.down_proj")) * weights[token, place, None]).to(out.dtype))
        return out

    layers = model.model.language_model.layers
    for i, layer in enumerate(layers):
        m, at = layer.mlp.experts, f"model.language_model.layers.{i}.mlp.experts."
        m.forward = lambda x, index, weights, m=m, at=at: forward(m, at, x, index, weights)
        if layer.ple is not None:
            t = f"model.language_model.layers.{i}.ple.ple_embedding.ngram_embedding."
            shards, scale = [get(f"{t}shard_{j}.weight") for j in range(128)], get(t + "weight_scale").float()
            n = shards[0].shape[0]
            layer.ple.ple_embedding.ngram_embedding.forward = lambda ids: (
                torch.stack([shards[j // n][j % n].to(torch.float32) for j in ids.reshape(-1).tolist()]) * scale).reshape(*ids.shape, -1)


class Reference:
    def __init__(self, a):
        import copy

        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor

        self.torch = torch
        torch.set_num_threads(a.threads)
        torch.set_grad_enabled(False)
        self.proc = AutoProcessor.from_pretrained(a.model, trust_remote_code=a.trust_remote_code)
        ip = self.proc.image_processor
        if hasattr(ip, "max_image_tokens"):  # Muse: a cap on merged tokens
            ip.max_image_tokens = min(ip.max_image_tokens, a.max_pixels // (ip.patch_size * ip.merge_size) ** 2)
        else:
            ip.size = type(ip.size)(shortest_edge=ip.size["shortest_edge"], longest_edge=min(ip.size["longest_edge"], a.max_pixels))
        self.resized, resize = [], ip.resize

        def keep_resized(*args, **kw):
            self.resized.append((resize(*args, **kw), kw.get("resample")))
            return self.resized[-1][0]

        ip.resize = keep_resized
        self.template_kwargs = dict(a.template_kwargs)
        if "current_date" in (getattr(self.proc, "chat_template", None) or ""):  # the engine must render the same day
            self.template_kwargs.setdefault("current_date", datetime.date.today().isoformat())
        if a.prompts:
            return
        bf16_through_fp32()
        if a.positions == "own":  # undo the swap of height and width in Muse's read of its position table
            from transformers.models.muse_glimmer import modeling_muse_glimmer as muse

            taps = muse.get_vision_interpolation_indices_and_weights
            muse.get_vision_interpolation_indices_and_weights = lambda grid, **kw: taps(grid[:, [0, 2, 1]], **kw)
        t = time.time()
        self.m = AutoModelForImageTextToText.from_pretrained(a.model, dtype=torch.bfloat16, device_map=None, trust_remote_code=False).eval()
        text_in_fp32(self.m.model.language_model)
        rounded = [n for n, b in self.m.named_buffers() if b.dtype == torch.bfloat16]
        say(f"loaded in {time.time() - t:.0f} s; buffers in bf16: {rounded or 'none'}")
        self.towers = {torch.bfloat16: {n: c for n, c in self.m.model.named_children() if n in VISION}}
        self.towers[torch.float32] = {n: copy.deepcopy(c).float() for n, c in self.towers[torch.bfloat16].items()}

    def prompt(self, image, question, turns=()):
        """(rendered text with one placeholder per image, the processor's model inputs). turns: the messages after the question."""
        from PIL import Image

        messages = [{"role": "user", "content": [{"type": "image", "image": Image.open(image)}, {"type": "text", "text": question}]}, *turns]
        kw = {"add_generation_prompt": True, **self.template_kwargs}
        text = self.proc.apply_chat_template(messages, tokenize=False, **kw)
        return text, self.proc.apply_chat_template(messages, tokenize=True, return_dict=True, return_tensors="pt", **kw)

    def image_rows(self, inputs, dtype):
        for n, c in self.towers[dtype].items():
            setattr(self.m.model, n, c)
        out = self.m.model.get_image_features(inputs["pixel_values"].to(dtype), inputs["image_grid_thw"], return_dict=True)
        for n, c in self.towers[self.torch.bfloat16].items():
            setattr(self.m.model, n, c)
        return self.torch.cat(tuple(out.pooler_output)).float()

    def log_probs(self, h):
        tc = self.m.config.text_config
        x = self.torch.cat([h.float() @ w.float().T for w in self.m.lm_head.weight.split(16384)], -1)
        cap = getattr(tc, "final_logit_softcapping", None)
        if cap:  # Muse: 20 tanh(raw x output_multiplier / 20)
            x = cap * self.torch.tanh(x * tc.output_multiplier / cap)
        return x.log_softmax(-1)

    def first_pass(self, inputs, rows, tokens=()):
        """The text model over the prompt (its placeholders filled with rows) and the given tokens."""
        ids = inputs["input_ids"]
        more = self.torch.tensor([list(tokens)], dtype=ids.dtype)
        kw = {"input_ids": self.torch.cat([ids, more], 1), "image_grid_thw": inputs["image_grid_thw"]}
        if "mm_token_type_ids" in inputs:
            kw["mm_token_type_ids"] = self.torch.cat([inputs["mm_token_type_ids"], self.torch.zeros_like(more)], 1)
        return self.m.model(mm_encoder_outputs={"image": types.SimpleNamespace(pooler_output=[rows])}, use_cache=True, **kw)

    def greedy(self, inputs, rows, n):
        """(n tokens, their log-prob rows, seconds of the prompt, seconds per token), one token at a time with the KV cache."""
        t0 = time.time()
        out = self.first_pass(inputs, rows)
        t1 = time.time()
        tokens, logp = [], []
        while True:
            logp.append(self.log_probs(out.last_hidden_state[0, -1:]))
            tokens.append(int(logp[-1].argmax()))
            if len(tokens) == n:
                return tokens, self.torch.cat(logp).numpy(), t1 - t0, (time.time() - t1) / max(n - 1, 1)
            out = self.m.model(input_ids=self.torch.tensor([tokens[-1:]]), cache=out.cache, use_cache=True)

    def forced(self, inputs, rows, tokens):
        """The log-prob rows of the given tokens, from one pass."""
        h = self.first_pass(inputs, rows, tokens[:-1]).last_hidden_state[0, -len(tokens):]
        return self.log_probs(h).numpy()


def full_kld(p, q):
    p, q = p.astype(np.float64), q.astype(np.float64)
    return (np.exp(p) * (p - q)).sum(-1)


def cmd_hf(a):
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    images = images_in(a.images)
    served = json.loads(pathlib.Path(a.force).read_text()) if a.force else None
    want = {"question": a.question, "max_pixels": a.max_pixels, "positions": a.positions}
    turns = json.loads(pathlib.Path(a.turns).read_text()) if a.turns else {}
    if served is None:  # a second start continues after the last complete image
        for p in list(images):
            j = json.loads((out / f"{p.stem}.json").read_text()) if (out / f"{p.stem}.json").exists() else {}
            if "tokens" in j:
                if {k: j[k] for k in want} != want or len(j["tokens"]) != a.tokens:
                    sys.exit(f"{out}/{p.stem}.json: made with other options; use a new --out")
                say(f"{p.stem}: done before")
                images.remove(p)
        if not images:
            return
    from PIL import Image

    ref = Reference(a)
    torch = ref.torch
    for p in images:
        meta = out / f"{p.stem}.json"
        if a.pause_file and pathlib.Path(a.pause_file).exists():
            say(f"waits: {a.pause_file} exists")
            while pathlib.Path(a.pause_file).exists():
                time.sleep(5)
        if served is not None:
            if p.stem not in served:
                continue
            j = json.loads(meta.read_text())
            ref.template_kwargs = j["template_kwargs"]
            _, inputs = ref.prompt(p, j["question"], j.get("turns", ()))
            if inputs["input_ids"][0].tolist() != j["ids"]:
                sys.exit(f"{p.stem}: the prompt is not the one of {meta}")
            s, t = served[p.stem], time.time()  # {"text": ...} instead of tokens: a transcription written by hand
            tokens = s["tokens"] if "tokens" in s else ref.proc.tokenizer.encode(s["text"], add_special_tokens=False)[: a.tokens]
            rows = {d: out / f"{p.stem}.{d}.npy" for d in ("fp32", "bf16")}
            for d, f in rows.items():
                if not f.exists():
                    np.save(f, ref.image_rows(inputs, getattr(torch, {"fp32": "float32", "bf16": "bfloat16"}[d])).numpy())
            logp = ref.forced(inputs, torch.from_numpy(np.load(rows["fp32"])), tokens)
            np.save(out / f"{p.stem}.forced.npy", logp)
            j["forced_tokens"] = tokens
            write_json(meta, j)
            say(f"{p.stem}: {len(tokens)} given tokens scored in {time.time() - t:.0f} s, mean log-prob {logp[np.arange(len(tokens)), tokens].mean():.4f}")
            continue
        ref.resized.clear()
        text, inputs = ref.prompt(p, a.question, turns.get(p.stem, ()))
        pixels, resample = ref.resized[-1]
        Image.fromarray(pixels.reshape(-1, *pixels.shape[-2:]).permute(1, 2, 0).numpy()).save(out / f"{p.stem}.resized.png")
        ids, grid = inputs["input_ids"][0].tolist(), inputs["image_grid_thw"][0].tolist()
        ip, image_id = ref.proc.image_processor, ref.proc.image_token_id
        j = {**want, **({"turns": turns[p.stem]} if p.stem in turns else {}), "image": p.name, "size": list(Image.open(p).size), "resized": [grid[2] * ip.patch_size, grid[1] * ip.patch_size], "grid_thw": grid,
             "resample": str(resample), "image_rows": ids.count(image_id), "image_token_id": image_id, "template_kwargs": ref.template_kwargs, "prompt": text, "ids": ids}
        write_json(meta, j)
        say(f"{p.stem}: {j['size'][0]}x{j['size'][1]} -> {j['resized'][0]}x{j['resized'][1]} (resample {resample}, {pixels.dtype}), {len(ids)} prompt tokens, {j['image_rows']} of the image")
        if a.prompts:
            continue
        t = time.time()
        rows = {d: ref.image_rows(inputs, d) for d in (torch.float32, torch.bfloat16)}
        tower_s = time.time() - t
        fp32, bf16 = rows[torch.float32], rows[torch.bfloat16]
        if ids.count(image_id) != len(fp32):
            sys.exit(f"{p.stem}: {ids.count(image_id)} placeholders, {len(fp32)} image rows")
        np.save(out / f"{p.stem}.fp32.npy", fp32.numpy())
        np.save(out / f"{p.stem}.bf16.npy", bf16.numpy())
        tokens, logp, prompt_s, token_s = ref.greedy(inputs, fp32, a.tokens)
        np.save(out / f"{p.stem}.logp.npy", logp)
        # What bf16 rounding alone does: the same tokens on the bf16 tower's rows, in one pass
        noise = full_kld(logp, ref.forced(inputs, bf16, tokens))
        rel, cos, cos_min, _ = distance(bf16.numpy(), fp32.numpy())
        write_json(meta, {**j, "tokens": tokens, "text": ref.proc.tokenizer.decode(tokens), "bf16_rel_rms": rel, "bf16_cos_mean": cos, "bf16_cos_min": cos_min,
                          "bf16_kld": float(noise.mean())})
        say(f"{p.stem}: tower {tower_s:.0f} s, prompt {prompt_s:.0f} s, {token_s:.2f} s per token; bf16 rounding: rows {rel:.4f} rel RMS, KLD mean {noise.mean():.5f} max {noise.max():.5f}")


# ---- score


def post(url, body, timeout):
    req = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.load(r)
    except urllib.error.HTTPError as e:
        raise RuntimeError(f"HTTP {e.code}: {e.read().decode(errors='replace')[:500]}") from e


def token_id(s):
    if not s.startswith("token_id:"):
        sys.exit(f"the server gave the token {s!r}, not its id")
    return int(s[9:])


def ask(a, image, j):
    """What the server writes for the reference's prompt: its tokens, their top-20 log-probs, its prompt's length and ids."""
    mime = mimetypes.guess_type(image.name)[0]
    data = f"data:{mime};base64," + base64.b64encode(image.read_bytes()).decode()
    body = {"model": a.model, "temperature": 0, "return_tokens_as_token_ids": True, "chat_template_kwargs": j["template_kwargs"],
            "messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": data}}, {"type": "text", "text": j["question"]}]}, *j.get("turns", ())]}
    url = a.base_url.rstrip("/") + "/v1/chat/completions"
    r = post(url, {**body, "max_tokens": a.tokens, "ignore_eos": True, "logprobs": True, "top_logprobs": 20}, a.timeout)
    rows = r["choices"][0]["logprobs"]["content"]
    if len(rows) != a.tokens:
        sys.exit(f"{image.name}: {len(rows)} tokens with log-probs, {a.tokens} asked for")
    out = {"tokens": [token_id(x["token"]) for x in rows], "prompt_tokens": r["usage"]["prompt_tokens"],
           "top": [[[token_id(t["token"]), t["logprob"]] for t in x["top_logprobs"]] for x in rows]}
    try:  # a request of its own: prompt log-probs take another path through the prefill
        r = post(url, {**body, "max_tokens": 1, "prompt_logprobs": 0}, a.timeout)
        out["prompt_ids"] = [None if x is None else int(next(iter(x))) for x in r["prompt_logprobs"]]
    except RuntimeError as e:
        print(f"{image.name}: no prompt ids from the server ({e}); only the token count is checked")
    return out


def prompt_check(j, s):
    if s["prompt_tokens"] != len(j["ids"]):
        return f"{s['prompt_tokens']} tokens, reference {len(j['ids'])}"
    if "prompt_ids" not in s:
        return "same count"
    bad = [i for i, (x, y) in enumerate(zip(j["ids"], s["prompt_ids"])) if y is not None and x != j["image_token_id"] and x != y]
    return f"ids differ from position {bad[0]}" if bad else "same ids"


def kl_coarse(logp, top):
    """The estimator of the engine's text checks (src/eval/logprobs.cpp kl_coarse): the reference's top 20 one by one, the rest as one
    lump; an id outside the server's top 20 counts with the server's lowest listed log-prob."""
    q_of, floor = dict(top), min(v for _, v in top)
    best = np.argpartition(-logp, 20)[:20]
    p, q = logp[best], np.array([q_of.get(int(i), floor) for i in best])
    rest_p, rest_q = 1 - np.exp(p).sum(), max(1 - np.exp(q).sum(), 1e-30)
    return max((np.exp(p) * (p - q)).sum() + (rest_p * math.log(rest_p / rest_q) if rest_p > 1e-6 else 0), 0)


def kl_listed(logp, top):
    """The same with the server's top 20 as the listed ids: both sides are exact there, so it is a true lower bound of the KLD."""
    ids, q = np.array([i for i, _ in top]), np.array([v for _, v in top])
    p = logp[ids]
    rest_p, rest_q = 1 - np.exp(p).sum(), max(1 - np.exp(q).sum(), 1e-30)
    return max((np.exp(p) * (p - q)).sum() + (rest_p * math.log(rest_p / rest_q) if rest_p > 1e-6 else 0), 0)


def cmd_score(a):
    ref = pathlib.Path(a.ref)
    refs, path = refs_in(ref), ref / "served.json"
    if a.base_url:
        if not a.images or not a.model:
            sys.exit("--base-url needs --images and --model")
        files = {p.stem: p for p in images_in(a.images)}
        served = {}
        for name, j in refs.items():
            served[name] = ask(a, files[name], j)
            write_json(path, served)
    else:
        served = json.loads(path.read_text())
    print(f"{'image':<14} {'rows':>7} {'KLD':>9} {'KLD max':>9} {'KLD listed':>10} {'top-1':>6} {'bf16 KLD':>9}  prompt")
    total, ok, short = [], True, False
    for name, j in refs.items():
        if name not in served:
            continue
        s = served[name]
        tokens = s["tokens"]
        if j.get("forced_tokens") != tokens and "tokens" not in j:
            print(f"{name:<14} served, the reference has no rows yet: hf --force {path}   {prompt_check(j, s)}")
            continue
        if j.get("forced_tokens") == tokens:
            logp, n = np.load(ref / f"{name}.forced.npy", mmap_mode="r"), len(tokens)
        else:  # the row of the first different token still has the same context
            logp = np.load(ref / f"{name}.logp.npy", mmap_mode="r")
            same = next((i for i, (x, y) in enumerate(zip(j["tokens"], tokens)) if x != y), None)
            n = min(len(j["tokens"]), len(tokens)) if same is None else same + 1
        short |= n < len(tokens)
        rows = [(kl_coarse(p, t), kl_listed(p, t), p.argmax() == max(t, key=lambda x: x[1])[0])
                for p, t in ((np.asarray(logp[i], np.float64), s["top"][i]) for i in range(n))]
        k, listed, top1 = np.array(rows, np.float64).T
        prompt = prompt_check(j, s)
        ok &= prompt.startswith("same")
        total += rows
        print(f"{name:<14} {f'{n}/{len(tokens)}':>7} {k.mean():9.5f} {k.max():9.5f} {listed.mean():10.5f} {top1.mean():6.1%} {j.get('bf16_kld', math.nan):9.5f}  {prompt}")
    if not total:
        return
    k, listed, top1 = np.array(total, np.float64).T
    mean = max(k.mean(), listed.mean())
    ok &= mean <= a.max_kld
    print(f"{'all':<14} {len(total):>7} {k.mean():9.5f} {k.max():9.5f} {listed.mean():10.5f} {top1.mean():6.1%}")
    print(f"VERDICT {'PASS' if ok else 'FAIL'}: {mean:.5f} nats per token, limit {a.max_kld}")
    if short:
        print(f"The server left the reference's tokens; for all rows run: hf --model DIR --images DIR --out {ref} --force {path}, then score --ref {ref}")
    sys.exit(0 if ok else 1)


# ---- embeds


def read_dump(path, shape):
    n = shape[0] * shape[1]
    size = path.stat().st_size
    if size == 4 * n:
        return np.fromfile(path, np.float32).reshape(shape)
    if size == 2 * n:
        return (np.fromfile(path, np.uint16).astype(np.uint32) << 16).view(np.float32).reshape(shape)
    return None


def cmd_embeds(a):
    files = [p for p in sorted(pathlib.Path(a.dump).iterdir()) if p.is_file()]
    print(f"{'image':<14} {'rows':>5}  {'':<6} {'rel RMS':>8} {'cos mean':>9} {'cos min':>9} {'at row':>6}  file")
    for name, j in refs_in(a.ref).items():
        truth = np.load(pathlib.Path(a.ref) / f"{name}.fp32.npy")
        # A dump belongs to the image in its name; without one, the nearest dump of the right size is taken
        named = [p for p in files if name in p.name] or files
        dumps = [(distance(x, truth), p.name) for p in named if (x := read_dump(p, truth.shape)) is not None]
        for side, d, file in [("bf16", distance(np.load(pathlib.Path(a.ref) / f"{name}.bf16.npy"), truth), "the reference's own rounding"),
                              *([("engine", *min(dumps))] if dumps else [])]:
            print(f"{name:<14} {len(truth):>5}  {side:<6} {d[0]:8.5f} {d[1]:9.6f} {d[2]:9.6f} {d[3]:>6}  {file}")
        if not dumps:
            print(f"{name:<14} {len(truth):>5}  no dump of {truth.shape[0]} x {truth.shape[1]} in bf16 or fp32")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("hf")
    p.add_argument("--model", required=True)
    p.add_argument("--images", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--max-pixels", type=int, default=1048576, help="the engine's XEN_VISION_MAX_PIXELS")
    p.add_argument("--tokens", type=int, default=48)
    p.add_argument("--question", default=QUESTION)
    p.add_argument("--turns", help='JSON file {image name without its ending: [messages after the question]}: text after a picture')
    p.add_argument("--template-kwargs", type=json.loads, default={}, help="JSON, sent to the server too")
    p.add_argument("--force", help="served.json of `score`: score the server's tokens")
    p.add_argument("--positions", choices=("transformers", "own"), default="transformers", help="own: each patch of Muse reads the position table at its own row and column")
    p.add_argument("--threads", type=int, default=24)
    p.add_argument("--prompts", action="store_true", help="only the prompts, ids and resized images: loads no weights")
    p.add_argument("--trust-remote-code", action="store_true", help="run the Python files of the model folder (Qwen4's processor)")
    p.add_argument("--pause-file", help="wait before an image while this file exists")
    p.set_defaults(run=cmd_hf)
    p = sub.add_parser("score")
    p.add_argument("--ref", required=True)
    p.add_argument("--images")
    p.add_argument("--base-url")
    p.add_argument("--model")
    p.add_argument("--tokens", type=int, default=48)
    p.add_argument("--max-kld", type=float, default=0.02)
    p.add_argument("--timeout", type=float, default=300)
    p.set_defaults(run=cmd_score)
    p = sub.add_parser("embeds")
    p.add_argument("--ref", required=True)
    p.add_argument("--dump", required=True)
    p.set_defaults(run=cmd_embeds)
    a = ap.parse_args()
    a.run(a)


if __name__ == "__main__":
    main()
