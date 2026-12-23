#!/usr/bin/env python3
"""Ask a running model server for single lines of a long uniform list, to see how well a model finds a fact in a long prompt.
usage: long_list_questions.py PORT [--lines 20300 3400] [--think]
Line i is "Record <i>: warehouse <i % 97> holds <(i * 7919) % 9973> units." 3,400 lines are 66,187 Qwen4 tokens, 20,300 are 410,860.
Each question comes two times: alone after the list, and as the second message of a chat (after a question about record 11234 or 1234)."""
import argparse, http.client, json, re, time

IDS = [345, 77, 1345, 2500, 3301, 5000, 7777, 9999, 12345, 15000, 17321, 19999]

def unit(i):
    return i * 7919 % 9973

def number(text):
    """The first number of the answer. Some answers are "**1410** units (Record 77: ...)"."""
    found = re.search(r"\d[\d,]*", text)
    return int(found[0].replace(",", "")) if found else None

def question(i):
    return f"How many units does record {i} hold? Reply with the number only."

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("port", type=int)
    ap.add_argument("--lines", type=int, nargs="+", default=[20300, 3400])
    ap.add_argument("--think", action="store_true", help="for a model that always thinks: no thinking switch, 4,000 tokens for the answer")
    a = ap.parse_args()

    def ask(messages):
        more = {"max_tokens": 4000} if a.think else {"max_tokens": 40, "chat_template_kwargs": {"enable_thinking": False}}
        c = http.client.HTTPConnection("127.0.0.1", a.port, timeout=900)
        c.request("POST", "/v1/chat/completions", json.dumps({"messages": messages, "temperature": 0, **more}), {"Content-Type": "application/json"})
        r = c.getresponse()
        d = json.loads(r.read())
        if r.status != 200:
            raise SystemExit(f"HTTP {r.status}: {d}")
        return (d["choices"][0]["message"].get("content") or "").strip(), d["usage"]

    for n in a.lines:
        doc = "\n".join(f"Record {i}: warehouse {i % 97} holds {unit(i)} units." for i in range(1, n))
        start = 11234 if n > 11234 else 1234
        chat = [{"role": "user", "content": doc + "\n\n" + question(start)}]
        t = time.time()
        answer, use = ask(chat)
        print(json.dumps({"lines": n, "tokens": use["prompt_tokens"], "first_record": start, "right": number(answer) == unit(start), "seconds": round(time.time() - t, 1)}), flush=True)
        right = {"alone": 0, "second": 0}
        ids = [i for i in IDS if i < n]
        for i in ids:
            for how, messages in (("alone", [{"role": "user", "content": doc + "\n\n" + question(i)}]),
                                  ("second", [*chat, {"role": "assistant", "content": answer}, {"role": "user", "content": question(i)}])):
                said, use = ask(messages)
                ok = number(said) == unit(i)
                right[how] += ok
                print(json.dumps({"lines": n, "record": i, "how": how, "expected": unit(i), "said": said[:80], "right": ok,
                                  "cached": (use.get("prompt_tokens_details") or {}).get("cached_tokens")}), flush=True)
        print(json.dumps({"lines": n, "score": right, "of_each": len(ids)}), flush=True)

if __name__ == "__main__":
    main()
