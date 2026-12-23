# DeepSeek 400K client. python3 -I client.py <mode> ... ; modes: kld, one, shared, compare. Greedy, streamed, stdlib only.
import http.client, json, math, re, sys, threading, time
from pathlib import Path
HOST, PORT = "127.0.0.1", 8100
FACTS = [("near the start", 0.01, "The access code of the north lighthouse is AMBER-4471."),
         ("before token 262,080", 0.62, "The access code of the river station is COBALT-9038."),
         ("after token 262,080", 0.70, "The access code of the hill archive is MAGENTA-2675."),
         ("near the end", 0.99, "The access code of the south harbour is SAFFRON-6152.")]
CODES = [f[2].split()[-1].rstrip(".") for f in FACTS]
SYS = "You are a precise assistant. Answer directly."
ASK = ("\n\nThe text above contains four sentences about access codes: north lighthouse, river station, hill archive, south harbour. "
       "First write the four access codes, one per line. Then write a long description of the program in the text, file by file.")

def post(body, timeout):
    c = http.client.HTTPConnection(HOST, PORT, timeout=timeout)
    c.request("POST", "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    return c, c.getresponse()

def body(doc, ask, n, **kw):
    return {"model": "default", "messages": [{"role": "system", "content": SYS}, {"role": "user", "content": doc + ask}], "max_tokens": n,
            "temperature": 0.0, "seed": 1, "ignore_eos": True, "chat_template_kwargs": {"enable_thinking": False}, **kw}

def count(doc, ask):
    """Prompt tokens by the server's own tokenizer: a request that is too long is refused with the count. No GPU work."""
    c, r = post(body(doc, ask, 9_000_000), 120)
    t = r.read().decode(); c.close()
    m = re.search(r"your prompt contains (\d+) input tokens", t)
    if r.status != 400 or not m: raise SystemExit(f"token count failed: HTTP {r.status} {t[:300]}")
    return int(m[1])

def fit(lines, want, facts=True):
    # the middle two facts go to about 250,000 and 278,000 tokens at any prompt length: on both sides of the old limit
    if want > 300000: FACTS[1:3] = [(w, t / want, s) for (w, _, s), t in zip(FACTS[1:3], (250000, 278000))]
    """The longest prefix of whole lines (with the facts put in) of at most `want` prompt tokens."""
    def make(n):
        part = list(lines[:n])
        if facts:
            for _, at, s in sorted(FACTS, key=lambda f: -f[1]): part.insert(int(n * at), s)
        return "\n".join(part)
    lo, hi = 1, len(lines)
    tot = count(make(hi), ASK)
    if tot <= want: raise SystemExit(f"source text too short: {tot} tokens")
    n = int(hi * want / tot)
    while hi - lo > 1:
        t = count(make(n), ASK)
        if t <= want: lo = n
        else: hi = n
        if t <= want and want - t < 150: break
        n = min(hi - 1, max(lo + 1, n + int((want - t) * len(lines) / tot))) if hi - lo > 1 else lo
    return make(lo), count(make(lo), ASK)

def stream(doc, ask, n, timeout, start=None, out=None, i=None, **kw):
    if start: start.wait()
    t0 = time.monotonic(); ev, txt, usage, done, err, fin = [], [], {}, False, None, None
    try:
        c, r = post(body(doc, ask, n, stream=True, stream_options={"include_usage": True}, **kw), timeout)
        if r.status != 200: raise RuntimeError(f"HTTP {r.status} {r.read(300)!r}")
        for raw in r:
            s = raw.decode("utf-8", "replace").strip()
            if s == "data: [DONE]": done = True; break
            if not s.startswith("data: "): continue
            d = json.loads(s[6:]); usage = d.get("usage") or usage
            if d.get("error"): raise RuntimeError(str(d["error"]))
            for ch in d.get("choices") or []:
                fin = ch.get("finish_reason") or fin
                x = (ch.get("delta") or {}).get("content") or (ch.get("delta") or {}).get("reasoning_content")
                if x: ev.append(time.monotonic()); txt.append(x)
        c.close()
    except Exception as e: err = f"{type(e).__name__}: {e}"
    if not err and not done: err = "no [DONE]"
    rec = {"i": i, "finish": fin, "ok": err is None and bool(ev), "err": err, "t0": t0, "ev": ev, "text": "".join(txt), "prompt": usage.get("prompt_tokens", 0),
           "cached": (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0), "gen": usage.get("completion_tokens", 0)}
    if ev: rec["ttft_s"] = ev[0] - t0; rec["decode_s"] = ev[-1] - ev[0]
    if out is not None: out.append(rec)
    return rec

def summary(tag, r, facts=True):
    if not r["ok"]: print(f"RESULT {tag} FAILED {r['err']}"); return False
    new = r["prompt"] - r["cached"]
    print(f"RESULT {tag} prompt={r['prompt']} cached={r['cached']} ttft_s={r['ttft_s']:.2f} read_tok_s={new / r['ttft_s']:.1f} gen={r['gen']} "
          f"write_tok_s={(r['gen'] - 1) / max(r['decode_s'], 1e-6):.2f}")
    if facts: print(f"FACTS {tag} " + " ".join(f"[{w[0]}: {'FOUND' if c in r['text'] else 'MISSING'}]" for w, c in zip(FACTS, CODES)))
    return True

def window(rs):
    a, b = max(r["ev"][0] for r in rs), min(r["ev"][-1] for r in rs)
    if b <= a: return 0.0, 0.0
    return sum(r["gen"] * sum(a <= t <= b for t in r["ev"]) / len(r["ev"]) for r in rs) / (b - a), b - a

def main():
    mode, src, out = sys.argv[1], sys.argv[2], Path(sys.argv[3])
    if mode == "compare":
        def load(p): return json.loads(Path(p).read_text())
        def cmp(a, b):
            n, kl, mx = 0, [], 0.0
            for x, y in zip(a, b):
                p, q = {t["token"]: t["logprob"] for t in x["top_logprobs"]}, {t["token"]: t["logprob"] for t in y["top_logprobs"]}
                common = p.keys() & q.keys()
                kl.append(sum(math.exp(p[t]) * (p[t] - q[t]) for t in common)); mx = max([mx] + [abs(p[t] - q[t]) for t in common])
                n += 1
                if x["token"] != y["token"]: break
            return n, len(a), sum(kl) / len(kl), mx, a == b
        old, new, ok = load(src), load(out), True
        for k in ("short", "60k"):
            for name, a, b in ((f"{k}: old run 1 / old run 2 (control)", old[k][0], old[k][1]), (f"{k}: old / new", old[k][0], new[k][0]), (f"{k}: new run 1 / new run 2", new[k][0], new[k][1])):
                n, tot, kl, mx, same = cmp(a, b)
                print(f"KLD {name}: identical={same} positions={n}/{tot} mean_kld={kl:.6f} max_logprob_diff={mx:.6f}")
        return
    lines = Path(src).read_text(errors="replace").splitlines()
    if mode == "kld":
        res = {}
        for name, want in (("short", 600), ("60k", 60000)):
            doc, n = fit(lines[: 400 if name == "short" else 9000], want, facts=False); res[name] = []
            for _ in range(2):
                c, r = post(body(doc, ASK, 64, logprobs=True, top_logprobs=20), 180); t = r.read().decode(); c.close()
                if r.status != 200: raise SystemExit(f"HTTP {r.status} {t[:300]}")
                res[name].append([{"token": x["token"], "logprob": x["logprob"], "top_logprobs": [{"token": y["token"], "logprob": y["logprob"]} for y in x["top_logprobs"]]} for x in json.loads(t)["choices"][0]["logprobs"]["content"]])
            print(f"KLD_RUN {name} prompt={n}")
        out.write_text(json.dumps(res)); return
    want = int(sys.argv[4]); tmo = float(sys.argv[5])
    doc, n = fit(lines, want); print(f"PROMPT tokens={n} chars={len(doc)}", flush=True)
    for w, _, s in FACTS: print(f"FACT_AT {w}: token {count(doc[:doc.index(s)], '')}", flush=True)
    if mode == "one":
        r = stream(doc, ASK, 512, tmo); out.write_text(json.dumps(r)); sys.exit(0 if summary("cold_1_stream", r) else 1)
    if mode == "shared":
        S, extra = int(sys.argv[6]), lines[-9000:]
        LONG = " Describe at least 40 files, with at least three sentences for each file. Write at least 2,500 words."
        def private(i, toks=3000, more=LONG):  # about 3,000 tokens for each stream: the snapshot continues only prompts 2,541 tokens or more past it
            seg = extra[i * 400: i * 400 + 400]; t = ""
            for ln in seg:
                t += ln + "\n"
                if len(t) > toks * 3.2: break
            return f"\n\nReviewer {i}. This extra file belongs only to you:\n{t}" + ASK + f" Start your description with file number {i + 1}." + more
        a, b = [], []
        ta = threading.Thread(target=stream, args=(doc, ASK, 256, tmo, None, a)); ta.start(); time.sleep(2)
        tb = threading.Thread(target=stream, args=(doc, private(S), 8, tmo, None, b)); tb.start(); ta.join(); tb.join()
        ok = summary("cold_first_of_shared", a[0]) & summary("second_from_cache", b[0], False)
        if not ok or b[0]["cached"] < 0.9 * n: out.write_text(json.dumps([a, b])); print("RESULT shared STOP: the second prompt did not use the cache"); sys.exit(1)
        ev, rs = threading.Event(), []
        ts = [threading.Thread(target=stream, args=(doc, private(i), 1200, tmo, ev, rs, i)) for i in range(S)]
        # A new prompt of about 20,000 tokens (10 s) keeps the engine busy until all streams wait. The engine then reads all their
        # private parts before it writes (XEN_PREFILL_COHORT). Else they start one after the other.
        gate = threading.Thread(target=stream, args=("\n".join(lines[-16000:])[:64000], "\nSay OK.", 1, tmo))
        [t.start() for t in ts]; gate.start(); time.sleep(0.5); ev.set(); [t.join() for t in ts]; gate.join()
        out.write_text(json.dumps({"a": a, "b": b, "s": rs})); good = [r for r in rs if r["ok"]]
        print(f"SHARED ok={len(good)}/{S} cached_min={min((r['cached'] for r in good), default=0)} prompt_max={max((r['prompt'] for r in good), default=0)}")
        for r in rs:
            if not r["ok"]: print("SHARED_ERR", r["err"])
        # a stream whose visible text ends early or loops has broken state, although the server counts its tokens
        for r in sorted(good, key=lambda r: r["ev"][0]):
            w = r["text"][-600:].split()
            print(f"STREAM first_s={r['ttft_s']:.1f} text_s={r['decode_s']:.1f} gen={r['gen']} chars={len(r['text'])} last_words_unique={len(set(w)) / max(len(w), 1):.2f} "
                  f"facts={sum(c in r['text'] for c in CODES)} end={r['text'][-60:]!r}")
        if not good: sys.exit(1)
        rate, sec = window(good); t0 = min(r["t0"] for r in good)
        print(f"RESULT shared_{S}_streams write_tok_s={rate:.1f} window_s={sec:.1f} ttft_first_s={min(r['ev'][0] for r in good) - t0:.2f} ttft_last_s={max(r['ev'][0] for r in good) - t0:.2f} "
              f"per_stream_tok_s={rate / len(good):.2f} facts_all_four={sum(all(c in r['text'] for c in CODES) for r in good)}/{len(good)}")
        # Is a row of numbers at the end of a text broken state, or only the text after the model's stop token (ignore_eos)?
        # The same prompt alone, with the stop token active: it must stop where the numbers start in the text of the 16.
        num = lambda t: re.split(r"(?:\| [\d.]+ ){8}", t)[0]
        todo = [(r["i"], r["text"], LONG) for r in good if num(r["text"]) != r["text"]][:2]
        old = out.parent.parent / "run2/shared.json"
        if old.exists(): todo += [(i, next(r["text"] for r in json.loads(old.read_text())["s"] if r["prompt"] == p), "") for i, p in ((15, 406238), (1, 405674))]
        res = []
        for i, t, more in todo:
            r = stream(doc, private(i, more=more), 1200, 60, i=i, ignore_eos=False); res.append(r); a, n = r["text"], num(t)
            same = next((k for k, (x, y) in enumerate(zip(a, t)) if x != y), min(len(a), len(t)))
            print(f"ALONE i={i} finish={r['finish']} gen={r['gen']} chars={len(a)} same_chars={same} numbers_start_at={len(n) if n != t else None} "
                  f"end={a[-70:]!r} then_in_16={t[len(a):len(a) + 90]!r}", flush=True)
        (out.parent / "alone.json").write_text(json.dumps(res))
        sys.exit(0 if len(good) == S and sec > 0 and all(len(r["text"]) > 2 * r["gen"] for r in good) else 1)
main()
