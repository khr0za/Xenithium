"""Streaming web-chat workload. Use an idle local server, metrics are process-wide.

Run once for each --drafter 0/1 server launch, using the same preset and slot count.
python3 scripts/bench-nemochonk.py --label mtp --repeat 3 > mtp.jsonl
python3 scripts/bench-nemochonk.py --label chat --conversation --tokens 1600 --repeat 1
--payload accepts a saved /v1/chat/completions request body instead of synthetic
history. Response content is never printed. Tools are never executed.
For a growing history start from an empty prefix cache and run
python3 scripts/bench-nemochonk.py --label test --growing --repeat 1 --tokens 192 --records 450 1800 3500 6900
To replay the final log as a conversation, use the same record count, e.g.
python3 scripts/bench-nemochonk.py --label chat200 --log-chat --repeat 1 --tokens 8192 --records 10560
The digest covers streamed reasoning and text in order, excluding tool calls.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
import threading
import time
import urllib.request


def request(url, body=None):
    headers = {"Content-Type": "application/json"}
    if os.getenv("XEN_BENCH_KEY"):
        headers["Authorization"] = "Bearer " + os.environ["XEN_BENCH_KEY"]
    return urllib.request.urlopen(urllib.request.Request(url, body, headers), timeout=1800)


def metrics(root):
    with request(root + "/metrics") as response:
        return {line.split("{")[0].split()[0]: float(line.rsplit(None, 1)[1])
                for line in response.read().decode().splitlines()
                if line.startswith(("vllm:spec_decode_num_", "vllm:request_queue_time_seconds_sum", "vllm:request_prefill_time_seconds_sum",
                                    "vllm:time_to_first_token_seconds_sum", "vllm:e2e_request_latency_seconds_sum"))
                and "per_pos" not in line}


def measure(root, payload, *, concurrent=False):
    body = json.dumps(payload).encode()
    before = {} if concurrent else metrics(root)
    first = last = usage = None
    text = []
    digest = hashlib.sha256()
    start = time.perf_counter()
    with request(root + "/v1/chat/completions", body) as response:
        for line in response:
            if not line.startswith(b"data:"):
                continue
            data = line[5:].strip()
            if data == b"[DONE]":
                break
            event = json.loads(data)
            if "error" in event:
                raise RuntimeError(event["error"])
            usage = event.get("usage") or usage
            for choice in event.get("choices", []):
                delta = choice.get("delta", {})
                for k in ("content", "reasoning_content", "reasoning"):
                    if delta.get(k):
                        digest.update(delta[k].encode())
                if any(delta.get(k) for k in ("content", "reasoning_content", "reasoning", "tool_calls")):
                    last = time.perf_counter()
                    first = first or last
                if delta.get("content"):
                    text.append(delta["content"])
    if not usage or first is None:
        raise RuntimeError("Missing streaming usage or output")
    after = {} if concurrent else metrics(root)

    def diff(key):
        name = "vllm:" + key
        if name in before and name in after:
            return after[name] - before[name]

    steps = diff("spec_decode_num_drafts_total")
    accepted = diff("spec_decode_num_accepted_tokens_total")
    proposed = diff("spec_decode_num_draft_tokens_total")
    prompt = usage["prompt_tokens"]
    cached = usage["prompt_tokens_details"]["cached_tokens"]
    n = usage["completion_tokens"]
    e2e = diff("e2e_request_latency_seconds_sum")
    ttft = diff("time_to_first_token_seconds_sum")
    decode = e2e - ttft if e2e is not None and ttft is not None else None
    return "".join(text).strip(), dict(
        digest=digest.hexdigest(), prompt=prompt, cached=cached, uncached=prompt-cached, generated=n,
        queue_s=diff("request_queue_time_seconds_sum"), ttft_ms=1000*(first-start), admission_to_first_s=diff("request_prefill_time_seconds_sum"),
        server_decode_tps=(n-1)/decode if decode and decode > 0 and n > 1 else None,
        stream_tps_est=(n-1)/(last-first) if last > first else None,
        steps=steps, proposed=proposed, accepted=accepted,
        accepted_per_step=accepted/steps if steps and accepted is not None else None)


def conversation(args, run):
    """Replay a long history, sending only visible assistant text on subsequent turns."""
    history = [dict(role="system", content="You are a precise engineering assistant. Give concise, concrete recommendations and state assumptions.")]
    for i in range(100):
        history.extend([
            dict(role="user", content=f"Worker {i} is serving {i+9} queues on two CPUs, p99 is {30+i}ms and the budget is 100ms. What should I check first?"),
            dict(role="assistant", content=f"Measure queue wait separately from processing time on worker {i}. Compare CPU saturation, request mix and retry rate with the last release, and replay the same load before adding capacity.")])
    payload = dict(model=args.model, messages=history, temperature=0.7, top_p=0.95, presence_penalty=0.6,
                   stream=True, stream_options={"include_usage": True}, max_tokens=args.tokens, seed=49+run)
    questions = ["Summarize the main pattern in our numbers. Give the first worker over budget and two practical steps in under 80 words.",
                 "Which metric should I graph first and why? One paragraph.",
                 "How would I implement this in Python? Show me a concise example."]
    for i, question in enumerate(questions):
        history.append(dict(role="user", content=question))
        reply, stats = measure(args.root.rstrip("/"), payload)
        print(json.dumps(dict(label=args.label, run=run, phase=f"turn{i}", visible=len(reply), **stats)), flush=True)
        if not reply:
            break
        history.append(dict(role="assistant", content=reply))


def incident_log(size):
    return "".join(f"Incident {j}: worker {j%11} queued {j%37} tasks with latency {13+j%97} ms.\n"
                   for j in range(size))


def paired(args):
    """Compare one and two slots with two overlapping requests, after individual warm-ups."""
    root = args.root.rstrip("/")
    notes = incident_log(450)
    prompts = []
    for i, question in enumerate(("Explain the failure patterns and give a recovery checklist.",
                                  "Write a Python script that parses these incident logs.")):
        payload = dict(model=args.model, seed=43+i, temperature=0.7, top_p=0.95, presence_penalty=0.6,
                       stream=True, stream_options={"include_usage": True}, max_tokens=args.tokens,
                       messages=[dict(role="system", content="Review these operational logs."),
                                 dict(role="user", content=notes+question)])
        prompts.append(payload)
        _, stats = measure(root, payload)
        print(json.dumps(dict(label=args.label, mode="alone", index=i, **stats)), flush=True)

    # Process-wide metric deltas cannot be attributed to a single overlapping stream.
    for run in range(args.repeat):
        barrier = threading.Barrier(2)

        def request_one(i):
            barrier.wait()
            start = time.perf_counter()
            _, stats = measure(root, prompts[i], concurrent=True)
            return dict(index=i, wall=time.perf_counter()-start,
                        **{key: stats[key] for key in ("prompt", "generated", "digest", "cached",
                                                       "ttft_ms", "stream_tps_est")})

        with ThreadPoolExecutor(max_workers=2) as pool:
            results = list(pool.map(request_one, range(2)))
        tps = sum(r["generated"] for r in results) / max(r["wall"] for r in results)
        print(json.dumps(dict(label=args.label, mode="pair", rep=run, results=results, tps=tps)), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default="http://127.0.0.1:8000")
    parser.add_argument("--label", required=True)
    parser.add_argument("--model", default="nemochonk-nano-95b-a7b")
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--records", type=int, nargs="+", default=[16, 128, 512, 1536])
    parser.add_argument("--tokens", type=int, default=512)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--paired", action="store_true", help="Send a pair of overlapping 8K requests after warm-up")
    source.add_argument("--growing", action="store_true", help="Extend a shared log, repeat, then check greedy output")
    source.add_argument("--log-chat", action="store_true", help="Ask two follow-ups after each incident log response")
    source.add_argument("--conversation", action="store_true", help="Replay 100 turns, then ask three follow-ups")
    source.add_argument("--payload", type=argparse.FileType("r"))
    args = parser.parse_args()
    if args.paired:
        paired(args)
        return
    if args.conversation:
        for run in range(args.repeat):
            conversation(args, run)
        return
    if args.growing and args.repeat != 1:
        parser.error("--growing requires --repeat 1 to isolate each extension from its repeat")
    saved = json.load(args.payload) if args.payload else None
    for size in ([None] if saved else args.records):
        for run in range(args.repeat):
            if saved:
                payload = dict(saved, messages=list(saved["messages"]))
            else:
                notes = incident_log(size)
                payload = dict(model=args.model, temperature=0.7, top_p=0.95, presence_penalty=0.6,
                               messages=[dict(role="system", content=f"Review {size}-{run}. Analyze the incident log."),
                                         dict(role="user", content=notes+"Explain bottlenecks and propose a detailed remediation plan.")])
            payload.update(stream=True, stream_options={"include_usage": True}, max_tokens=args.tokens, seed=42+run)
            phases = ("initial", "repeat", "followup")
            if args.growing or args.log_chat:
                payload["messages"][0]["content"] = "You are a systems engineer. Review the incident log and explain your conclusions."
                phases = ("extend", "repeat", "greedy")
            if args.log_chat:
                questions = ("What would you measure first to check this? Answer in under 80 words.",
                             "Give me a short Python example that aggregates the latency by worker.")
                for i in range(len(questions) + 1):
                    reply, stats = measure(args.root.rstrip("/"), payload)
                    print(json.dumps(dict(label=args.label, records=size, run=run, phase=f"turn{i}",
                                          visible=len(reply), **stats)), flush=True)
                    if not reply or i == len(questions):
                        break
                    payload["messages"].extend([dict(role="assistant", content=reply),
                                                dict(role="user", content=questions[i])])
                continue
            for phase in phases:
                if phase == "greedy":
                    payload.update(temperature=0, max_tokens=64, presence_penalty=0)
                reply, stats = measure(args.root.rstrip("/"), payload)
                print(json.dumps(dict(label=args.label, records=size, run=run, phase=phase, **stats)), flush=True)
                if phase == "repeat" and not args.growing:
                    if not reply:
                        break
                    # web-chat replays visible text, omitting reasoning and tool traces.
                    payload["messages"].extend([dict(role="assistant", content=reply),
                                                dict(role="user", content="Explain the tradeoffs and give a concrete example.")])

if __name__ == "__main__":
    main()
