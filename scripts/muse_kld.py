#!/usr/bin/env python3
"""KLD(P_ref || P_test) of Muse-Glimmer-1.5 in nats per token, over the full vocabulary. See docs/muse-glimmer-kld.md.

  muse_kld.py tokens --model DIR --text FILE --chunks 20 --ctx 512 --out SET.tok
  muse_kld.py hf     --model DIR --tokens SET.tok --out REF.kld [--threads N]
  muse_kld.py score  --tokens SET.tok --ref REF --test TEST [--uncapped ref,test] [--max-kld 0.02]
  muse_kld.py selftest

SET.tok is the token file of `probe model --ppl`: int32 chunks, then per chunk int32 length + ids. Every chunk has the
same length here and starts with <|begin_of_text|>. Positions ctx/2 .. ctx-2 of each chunk are scored.
REF and TEST are .kld (include/xenithium/eval/kld_file.hpp) or .f32 (fp32 logits [chunks][ctx-1-ctx/2][vocab]).
"""
import argparse
import sys

import numpy as np

MULT, CAP = 0.19611613513818404, 20.0  # text_config output_multiplier, final_logit_softcapping
BOS = 200000


def cap_logits(raw):
    """The head's raw output -> the model's logits: 20 tanh(raw x multiplier / 20)."""
    return CAP * np.tanh(np.asarray(raw, np.float64) * MULT / CAP)


def log_softmax(x):
    x = np.asarray(x, np.float64)
    m = x.max(-1, keepdims=True)
    return x - m - np.log(np.exp(x - m).sum(-1, keepdims=True))


def kld(logp, logq):
    return (np.exp(logp) * (logp - logq)).sum(-1)


def rows_of(ctx):
    return ctx // 2, ctx - 1 - ctx // 2  # first scored position, rows


def read_tokens(path):
    a = np.fromfile(path, np.int32)
    n, ctx = int(a[0]), int(a[1])
    if a.size != 1 + n * (ctx + 1) or (a[1 :: ctx + 1] != ctx).any():
        sys.exit(f"{path}: not {n} chunks of {ctx} ids each")
    return a[1:].reshape(n, ctx + 1)[:, 1:]


def write_kld_header(f, tokens, vocab):
    f.write(b"_logits_")
    np.array([tokens.shape[1], vocab, tokens.shape[0]], np.int32).tofile(f)
    tokens.astype(np.int32).tofile(f)


def write_kld_rows(f, logp):
    """Per row: fp32 scale, fp32 min log-prob, u16 codes, padded to an even count. The full range is kept (llama.cpp cuts it at 16)."""
    lo = logp.min(-1, keepdims=True)
    scale = np.maximum((logp.max(-1, keepdims=True) - lo) / 65535, 1e-12)
    codes = np.rint((logp - lo) / scale).clip(0, 65535).astype(np.uint16)
    for s, m, c in zip(scale, lo, codes):
        np.array([s[0], m[0]], np.float32).tofile(f)
        np.pad(c, (0, c.size % 2)).tofile(f)


class Side:
    """One side's log-probs, by row over all chunks."""

    def __init__(self, path, tokens, vocab, uncapped):
        n, ctx = tokens.shape
        self.path, self.vocab, self.uncapped = path, vocab, uncapped
        self.rows = n * rows_of(ctx)[1]
        self.kld = open(path, "rb").read(8) == b"_logits_"
        if not self.kld:
            self.a = np.memmap(path, np.float32, "r")
            if self.a.size != self.rows * vocab:
                sys.exit(f"{path}: {self.a.size} values, {self.rows} rows x {vocab} expected")
            self.a = self.a.reshape(self.rows, vocab)
            return
        if uncapped:
            sys.exit(f"{path}: a .kld holds log-probs, so --uncapped cannot apply to it")
        if list(np.fromfile(path, np.int32, 3, offset=8)) != [ctx, vocab, n]:
            sys.exit(f"{path}: its ctx, vocabulary or chunks differ from the token file")
        if (np.fromfile(path, np.int32, n * ctx, offset=20) != tokens.ravel()).any():
            sys.exit(f"{path}: made from other tokens")
        self.a = np.memmap(path, np.uint16, "r", offset=20 + 4 * n * ctx).reshape(self.rows, 4 + vocab + vocab % 2)

    def logp(self, i, j):
        if self.kld:
            r = np.array(self.a[i:j])
            head = r[:, :4].copy().view(np.float32).astype(np.float64)
            x = head[:, :1] * r[:, 4 : 4 + self.vocab] + head[:, 1:]
            top = np.ptp(x, -1).max() / 2
        else:
            x = np.array(self.a[i:j])
            if not np.isfinite(x).all():
                sys.exit(f"{self.path}: a logit is not finite in rows {i}..{j - 1}")
            x = cap_logits(x) if self.uncapped else x
            top = np.abs(x).max()
        if top > CAP * 1.0001:
            sys.exit(f"{self.path}: rows {i}..{j - 1} go outside +-{CAP}: the tanh cap was not applied (--uncapped for raw logits)")
        return log_softmax(x)


def score(tokens, ref, test, batch=16):
    n, ctx = tokens.shape
    first, _ = rows_of(ctx)
    target = tokens[:, first + 1 :].ravel()
    out = []
    for i in range(0, ref.rows, batch):
        j = min(i + batch, ref.rows)
        p, q, t = ref.logp(i, j), test.logp(i, j), target[i:j, None]
        out.append(np.stack([kld(p, q), p.argmax(-1) == q.argmax(-1), -np.take_along_axis(p, t, -1)[:, 0], -np.take_along_axis(q, t, -1)[:, 0]]))
    k, top1, nll_p, nll_q = np.concatenate(out, 1)
    return {"rows": k.size, "mean": k.mean(), "median": np.median(k), "p99": np.quantile(k, 0.99), "max": k.max(),
            "top1": top1.mean(), "ppl_ref": np.exp(nll_p.mean()), "ppl_test": np.exp(nll_q.mean())}


def cmd_tokens(a):
    from tokenizers import Tokenizer

    ids = Tokenizer.from_file(a.model + "/tokenizer.json").encode(open(a.text, encoding="utf-8").read(), add_special_tokens=False).ids
    step = a.ctx - 1
    if len(ids) < a.chunks * step:
        sys.exit(f"{a.text}: {len(ids)} tokens, {a.chunks * step} needed")
    with open(a.out, "wb") as f:
        np.array([a.chunks], np.int32).tofile(f)
        for c in range(a.chunks):
            np.array([a.ctx, BOS, *ids[c * step : (c + 1) * step]], np.int32).tofile(f)


def cmd_hf(a):
    import torch
    from transformers import AutoModelForImageTextToText

    if a.threads:
        torch.set_num_threads(a.threads)
    tokens = read_tokens(a.tokens)
    first, rows = rows_of(tokens.shape[1])
    m = AutoModelForImageTextToText.from_pretrained(a.model, dtype=torch.bfloat16, device_map=None).eval()
    text = m.config.text_config
    if (text.output_multiplier, text.final_logit_softcapping) != (MULT, CAP):
        sys.exit("config.json: another output_multiplier or final_logit_softcapping than this script's")
    with torch.inference_mode(), open(a.out, "wb") as f:
        head = m.lm_head.weight  # applied in fp32 below, a slice at a time: bf16 logits near 10 are 1/16 apart
        write_kld_header(f, tokens, head.shape[0])
        for c, ids in enumerate(tokens):
            h = m.model(input_ids=torch.tensor(ids[None], dtype=torch.long), use_cache=False).last_hidden_state[0, first : first + rows]
            for i in range(0, rows, 16):
                raw = torch.cat([h[i : i + 16].float() @ w.float().T for w in head.split(16384)], -1)
                write_kld_rows(f, log_softmax(cap_logits(raw.numpy())))
            print(f"chunk {c + 1}/{len(tokens)}", flush=True)


def cmd_score(a):
    tokens = read_tokens(a.tokens)
    raw = set(filter(None, a.uncapped.split(",")))
    if raw - {"ref", "test"}:
        sys.exit("--uncapped takes ref, test or ref,test")
    r = score(tokens, *(Side(p, tokens, a.vocab, s in raw) for s, p in (("ref", a.ref), ("test", a.test))))
    ok = r["mean"] < a.max_kld
    print(f"{r['rows']} rows: KLD mean {r['mean']:.6f} median {r['median']:.6f} p99 {r['p99']:.6f} max {r['max']:.6f} nats/token, "
          f"top-1 same {100 * r['top1']:.2f}%, ppl ref {r['ppl_ref']:.4f} test {r['ppl_test']:.4f}: {'PASS' if ok else 'FAIL'} (limit {a.max_kld})")
    return 0 if ok else 1


def cmd_selftest(_):
    import os
    import tempfile

    rng = np.random.default_rng(1)
    # two outcomes, by hand: p = (3/4, 1/4), q = (1/2, 1/2)
    want = 0.75 * np.log(1.5) + 0.25 * np.log(0.5)
    assert abs(kld(np.log([0.75, 0.25]), np.log([0.5, 0.5])) - want) < 1e-15
    x = np.array([1e4, 0.0, -1e4])
    assert np.allclose(cap_logits(x), [20, 0, -20]) and np.isclose(cap_logits(1.0), MULT, rtol=1e-4)
    assert np.isclose(np.exp(log_softmax(x)).sum(), 1)
    # small noise of variance s^2 on the logits: KLD -> s^2 / 2 x (1 - sum p^2) on average
    vocab, s = 4001, 0.05
    tokens = rng.integers(0, vocab, (2, 64)).astype(np.int32)
    raw = rng.normal(0, 12, (2 * rows_of(64)[1], vocab)).astype(np.float32)
    noisy = np.arctanh((cap_logits(raw) + rng.normal(0, s, raw.shape)) / CAP) * CAP / MULT
    p = log_softmax(cap_logits(raw))
    expect = (s * s / 2 * (1 - np.exp(2 * p).sum(-1))).mean()
    with tempfile.TemporaryDirectory() as d:
        f = lambda n: os.path.join(d, n)
        raw.tofile(f("ref.f32")), noisy.astype(np.float32).tofile(f("test.f32")), cap_logits(raw).astype(np.float32).tofile(f("capped.f32"))
        with open(f("ref.kld"), "wb") as h:
            write_kld_header(h, tokens, vocab), write_kld_rows(h, p)
        side = lambda n, u: Side(f(n), tokens, vocab, u)
        got = score(tokens, side("ref.f32", True), side("test.f32", True))["mean"]
        assert abs(got / expect - 1) < 0.1, (got, expect)
        assert abs(score(tokens, side("ref.kld", False), side("test.f32", True))["mean"] - got) < 1e-6
        same = score(tokens, side("ref.kld", False), side("capped.f32", False))
        assert 0 <= same["mean"] < 1e-6 and same["top1"] == 1, same
        try:
            side("ref.f32", False).logp(0, 4)
        except SystemExit as e:
            assert "cap was not applied" in str(e)
        else:
            raise AssertionError("uncapped logits were accepted")
    print(f"selftest ok: KLD {got:.6f}, expected {expect:.6f} for logit noise {s}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(required=True)

    def cmd(name, fn, *req):
        p = sub.add_parser(name)
        p.set_defaults(fn=fn)
        for r in req:
            p.add_argument("--" + r, required=True)
        return p

    p = cmd("tokens", cmd_tokens, "model", "text", "out")
    p.add_argument("--chunks", type=int, default=20)
    p.add_argument("--ctx", type=int, default=512)
    cmd("hf", cmd_hf, "model", "tokens", "out").add_argument("--threads", type=int, default=0)
    p = cmd("score", cmd_score, "tokens", "ref", "test")
    p.add_argument("--uncapped", default="", help="sides (ref,test) whose .f32 holds the head's raw output")
    p.add_argument("--max-kld", type=float, default=0.02)
    p.add_argument("--vocab", type=int, default=202048)
    cmd("selftest", cmd_selftest)
    a = ap.parse_args()
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
