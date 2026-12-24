#!/usr/bin/env python3
# Changed by khr0za.
"""Do requests that run at the same time stay apart? Needs a running server.

Every request has its own secret word and topic. No word of another request may appear in its answer. The answers have very
different lengths, a new request starts when one ends, and the number of requests goes up and down, so the engine
changes the draft rows of a step all the time. The JSON kind shortens the drafts by its constraint: a recorded step graph that
is found without its number of rows shows there. Nemochonk's accept graph had this fault (December 2026): `mix_check.py 110 6 1`
gave 31 of 110 answers with broken text and without their own word, and 0 of 110 after the correction. 16 at the same time, or
text only, did not show it.

  mix_check.py REQUESTS PARALLEL [KINDS]      KINDS: digits of 0 tool call, 1 JSON by a schema, 2 text (default 2)
  PORT=8000  TEMP=1  WAVE=0 (a steady number of requests)

Exit 1 when a request has a word of another one or lacks its own.
"""
import json
import os
import random
import re
import sys
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
P = "http://127.0.0.1:%s/v1/" % os.environ.get("PORT", "8000"); model = json.load(urllib.request.urlopen(P + "models"))["data"][0]["id"]
total, par = int(sys.argv[1]), int(sys.argv[2]); K = [int(c) for c in (sys.argv[3] if len(sys.argv) > 3 else "2")]; TEMP = float(os.environ.get("TEMP", "1"))
R = random.Random(7); syl = "ba ke li mo nu ra se ti vo zu fa ge hi jo pu qua xe yo dri slo".split()
words = set()
while len(words) < total: words.add("".join(R.choice(syl) for _ in range(4)))
words = sorted(words); R.shuffle(words)
TOPICS = "tides,bread,clocks,whales,glass,tea,railways,maps,violins,bees,salt,paper,volcanoes,wool,bridges,chess,rain,compasses,soap,owls".split(",")
S = {"type": "object", "properties": {"secret": {"type": "string"}, "topic": {"type": "string"}, "facts": {"type": "array", "items": {"type": "string"}}}, "required": ["secret", "topic", "facts"]}
gate = threading.Semaphore(par); limit = [par]; run = 0; lk = threading.Condition()
def wave():  # the number of requests at the same time: up and down
    t = 0
    while True:
        time.sleep(4); t += 1
        with lk: limit[0] = [par, 9, 8, 6, 5, 3, 7, 10][t % 8] if par >= 10 else max(1, par - t % par); lk.notify_all()
def one(i):
    global run
    w, topic, kind, n = words[i], TOPICS[i % 20], K[i % len(K)], R.choice([1, 2, 4, 8, 14])
    q = f"Your secret word is {w}. " + (f"Write {n} sentences about {topic}. Begin the answer with the secret word and end it with the secret word." if kind == 2 else f"Store the secret word, the topic {topic} and {n} short facts about it with the tool." if kind == 0 else f"Give the secret word, the topic {topic} and {n} short facts about it as JSON.")
    d = {"model": model, "messages": [{"role": "user", "content": q}], "temperature": TEMP, "top_p": 1.0, "min_p": 0.005, "max_tokens": 3000, "reasoning_effort": R.choice(["low", "high"])}
    if kind == 0: d["tools"] = [{"type": "function", "function": {"name": "store", "description": "Store facts.", "parameters": S}}]
    if kind == 1: d["response_format"] = {"type": "json_schema", "json_schema": {"name": "r", "schema": S}}
    with lk:
        while run >= limit[0]: lk.wait()
        run += 1
    try: m = json.load(urllib.request.urlopen(urllib.request.Request(P + "chat/completions", json.dumps(d).encode(), {"Content-Type": "application/json"}), timeout=600)); c = m["choices"][0]
    except Exception as e: c = {"message": {"content": "ERROR " + repr(e)}, "finish_reason": "error"}
    with lk: run -= 1; lk.notify_all()
    m = c["message"]; text = json.dumps(m, ensure_ascii=False).lower(); found = set(re.findall(r"[a-z]+", text)); other = [x for x in words if x != w and x in found]
    try: ok = w in m["content"].lower() if kind == 2 else (json.loads(m["tool_calls"][0]["function"]["arguments"]) if kind == 0 else json.loads(m["content"]))["secret"].lower() == w
    except Exception: ok = False
    return i, kind, ok, other, c["finish_reason"], w, text
if os.environ.get('WAVE', '1') != '0': threading.Thread(target=wave, daemon=True).start()
t0 = time.time()
with ThreadPoolExecutor(par) as p: g = list(p.map(one, range(total)))
bad = [x for x in g if not x[2] or x[3]]
print(f"TRAFFIC {total} requests, up to {par} at the same time, kinds {K}, temperature {TEMP}, {"steady" if os.environ.get("WAVE") == "0" else "up and down"}: with a word of another request {sum(bool(x[3]) for x in g)}, own word missing {sum(not x[2] for x in g)}, cut {sum(x[4] == 'length' for x in g)}, errors {sum(x[4] == 'error' for x in g)}, {time.time() - t0:.0f} s", flush=True)
for x in bad[:6]: print("   ", x[0], "kind", x[1], x[4], "own", x[5], "others", x[3][:4], x[6][-260:])
sys.exit(1 if bad else 0)
