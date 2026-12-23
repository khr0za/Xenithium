# DeepSeek 400K client. python3 -I client.py <mode> ... ; modes: kld, repeat, one, shared, stop, chat, verdict, compare. Greedy, streamed, stdlib only.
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

def stream(doc, ask, n, timeout, start=None, out=None, i=None, raw=None, **kw):
    if start: start.wait()
    t0 = time.monotonic(); ev, txt, usage, done, err, fin = [], [], {}, False, None, None
    try:
        c, r = post(raw or body(doc, ask, n, stream=True, stream_options={"include_usage": True}, **kw), timeout)
        if r.status != 200: raise RuntimeError(f"HTTP {r.status} {r.read(300)!r}")
        for line in r:
            s = line.decode("utf-8", "replace").strip()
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
    if mode == "verdict":  # verdict - <repeat.json> <oldest valid time>
        if not all(p.exists() and p.stat().st_mtime >= int(sys.argv[4]) for p in (out, out.with_name("no_fault"))): return
        res = json.loads(out.read_text())
        if {k: len(v) for k, v in res.items()} != {"short": 4, "60k": 3}: return
        print("repeat=ok" if all(x == v[0] for v in res.values() for x in v[1:]) else "repeat=fail"); return
    if mode == "chat":
        q = {"model": "default", "messages": [{"role": "user", "content": "How do I keep basil alive on a kitchen windowsill in winter?"}], "max_tokens": 1500, "stream": True,
             "stream_options": {"include_usage": True}, "chat_template_kwargs": {"enable_thinking": True}}
        r = stream(None, None, 0, 100, raw=q); out.write_text(json.dumps(r)); summary("chat", r, False); print(f"CHAT finish={r['finish']} end={r['text'][-200:]!r}"); return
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
    if mode == "repeat":  # repeat <source> <out> <kept values of the old build>
        old, res = json.loads(Path(sys.argv[4]).read_text()), {}
        for name, want, times in (("short", 600, 4), ("60k", 60000, 3)):
            doc, n = fit(lines[: 400 if name == "short" else 9000], want, facts=False); res[name] = []
            for k in range(times):
                c, r = post(body(doc, ASK, 64, logprobs=True, top_logprobs=20), 180); t = r.read().decode(); c.close()
                if r.status != 200: raise SystemExit(f"HTTP {r.status} {t[:300]}")
                res[name].append([{"token": x["token"], "logprob": x["logprob"], "top_logprobs": [{"token": y["token"], "logprob": y["logprob"]} for y in x["top_logprobs"]]} for x in json.loads(t)["choices"][0]["logprobs"]["content"]])
                new = res[name][-1]
                if k == 0:
                    # the first token: its KLD against both old runs, beside the KLD between these two
                    p = [{y["token"]: y["logprob"] for y in x[0]["top_logprobs"]} for x in (old[name][0], old[name][1], new)]
                    kl = lambda a, b: sum(math.exp(a[y]) * (a[y] - b[y]) for y in a.keys() & b.keys())
                    print(f"REPEAT {name} first token KLD old1/new={kl(p[0], p[2]):.4f} old2/new={kl(p[1], p[2]):.4f} old1/old2={kl(p[0], p[1]):.4f} text={''.join(x['token'] for x in new)[:110]!r}", flush=True)
                    if min(kl(p[0], p[2]), kl(p[1], p[2])) > 1.0: out.write_text(json.dumps(res)); raise SystemExit("REPEAT STOP: the new build is wrong")
            same = [x == res[name][0] for x in res[name][1:]]
            d = max(abs(a["top_logprobs"][0]["logprob"] - b["top_logprobs"][0]["logprob"]) for x in res[name][1:] for a, b in [(x[0], res[name][0][0])])
            print(f"REPEAT {name} prompt={n} runs={times} identical_to_run_1={same} first_token_max_logprob_diff={d:.6f}", flush=True)
        out.write_text(json.dumps(res)); return
    want = int(sys.argv[4]); tmo = float(sys.argv[5])
    if mode == "stop": doc = out.with_name("shared_doc.txt").read_text()  # the shared prompt of the mode `shared`, from the cache
    else: doc, n = fit(lines, want); print(f"PROMPT tokens={n} chars={len(doc)}", flush=True)
    for w, _, s in FACTS if mode != "stop" else (): print(f"FACT_AT {w}: token {count(doc[:doc.index(s)], '')}", flush=True)
    if mode == "one":
        r = stream(doc, ASK, 512, tmo); out.write_text(json.dumps(r)); sys.exit(0 if summary("cold_1_stream", r) else 1)
    if mode in ("shared", "stop"):
        S, extra = int(sys.argv[6]), lines[-9000:]
        LONG = " Describe at least 40 files, with at least three sentences for each file. Write at least 2,500 words."
        def private(i, toks=3000, more=LONG):  # about 3,000 tokens for each stream: the snapshot continues only prompts 2,541 tokens or more past it
            seg = extra[i * 400: i * 400 + 400]; t = ""
            for ln in seg:
                t += ln + "\n"
                if len(t) > toks * 3.2: break
            return f"\n\nReviewer {i}. This extra file belongs only to you:\n{t}" + ASK + f" Start your description with file number {i + 1}." + more
        a, b = [], []
        if mode == "shared":
            out.with_name("shared_doc.txt").write_text(doc)
            ta = threading.Thread(target=stream, args=(doc, ASK, 256, tmo, None, a)); ta.start(); time.sleep(2)
            tb = threading.Thread(target=stream, args=(doc, private(S), 8, tmo, None, b)); tb.start(); ta.join(); tb.join()
            ok = summary("cold_first_of_shared", a[0]) & summary("second_from_cache", b[0], False)
            if not ok or b[0]["cached"] < 0.9 * n: out.write_text(json.dumps([a, b])); print("RESULT shared STOP: the second prompt did not use the cache"); sys.exit(1)
        num = lambda t: re.split(r"(?:\| [\d.]+ ){8}", t)[0]  # the text before a row of numbers
        def burst(tag, n_max, more, **kw):
            """All 16 streams together. The engine reads the prompts that wait when a group starts, then it writes. Two short prompts
            with one token each form the first group (8,000 tokens or more: 8 s), so all 16 streams wait for the second one."""
            ev, rs = threading.Event(), []
            ts = [threading.Thread(target=stream, args=(doc, private(i, more=more), n_max, tmo, ev, rs, i), kwargs=kw) for i in range(S)]
            gates = [threading.Thread(target=stream, args=(f"Gate {tag} {g}\n" + "\n".join(lines[-20000 + 2000 * g:])[:40000], "\nSay OK.", 1, tmo)) for g in range(2)]
            [t.start() for t in gates]; time.sleep(1.0); [t.start() for t in ts]; ev.set(); [t.join() for t in ts + gates]
            good = [r for r in rs if r["ok"]]
            print(f"SHARED {tag} ok={len(good)}/{S} cached_min={min((r['cached'] for r in good), default=0)} prompt_max={max((r['prompt'] for r in good), default=0)}")
            for r in rs:
                if not r["ok"]: print("SHARED_ERR", tag, r["err"])
            for r in sorted(good, key=lambda r: r["ev"][0]):  # the server counts tokens also when the visible text is broken
                w = r["text"][-600:].split()
                print(f"STREAM {tag} i={r['i']} first_s={r['ttft_s']:.1f} text_s={r['decode_s']:.1f} gen={r['gen']} finish={r['finish']} chars={len(r['text'])} number_row={num(r['text']) != r['text']} "
                      f"last_words_unique={len(set(w)) / max(len(w), 1):.2f} facts={sum(c in r['text'] for c in CODES)} end={r['text'][-60:]!r}")
            if not good: return rs, False
            rate, sec = window(good); t0 = min(r["t0"] for r in good)
            print(f"RESULT {tag}_{S}_streams all_write_tok_s={rate:.1f} window_s={sec:.1f} ttft_first_s={min(r['ev'][0] for r in good) - t0:.2f} ttft_last_s={max(r['ev'][0] for r in good) - t0:.2f} "
                  f"all_answers_s={max(r['ev'][-1] for r in good) - t0:.1f} tokens={sum(r['gen'] for r in good)} facts_all_four={sum(all(c in r['text'] for c in CODES) for r in good)}/{len(good)}", flush=True)
            return rs, len(good) == S and all(num(r["text"]) == r["text"] and all(c in r["text"] for c in CODES) for r in good)
        # stop: the prompts of the run with rows of numbers, with the stop token active. shared: long answers of equal length, for the speed.
        r, ok = burst("stop", 1200, "", ignore_eos=False) if mode == "stop" else burst("speed", 1200, LONG)
        out.write_text(json.dumps({"a": a, "b": b, mode: r})); sys.exit(0 if ok else 1)
main()
