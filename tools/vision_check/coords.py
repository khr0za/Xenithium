#!/usr/bin/env python3
"""Which coordinate form does a model use for click(x, y)?

Sends each question of targets.json (browser.mjs, mode "coords") with its screenshot, keeps the raw x and y, and scores
every form on them: pixels, 0..1000, 0..1, and pixels of the scaled image that the model sees.

  coords.py --targets DIR/targets.json --base-url URL/v1 --model NAME [--coord-hint "pixels of the screenshot"]
"""
import argparse
import base64
import concurrent.futures
import json
import os
import re
import statistics

from loop import SYSTEM, Server, chat, click_tool, image_part, mock_call, scaled_size, start_mock, text_part, wh


def sizes(target, args):
    """form -> (width, height) of its coordinate space. The page position is x * page width / form width."""
    page = target["width"], target["height"]
    forms = {"pixel": page, "rel1000": (1000, 1000), "frac": (1, 1)}
    if args.scaled:
        forms["scaled"] = args.scaled
    else:
        for factor in args.factor:
            forms[f"scaled{factor}"] = scaled_size(*page, factor, args.max_pixels)
    return forms


def ask(args, server, point, hint, target):
    with open(os.path.join(os.path.dirname(args.targets), target["image"]), "rb") as f:
        image = image_part(f.read())
    body = server.body([{"role": "system", "content": SYSTEM}, {"role": "user", "content": [image, text_part(target["question"])]}], tools=[click_tool(hint, point)], temperature=0, max_tokens=args.max_tokens)
    r = chat(server, body)
    row = {"hint": (hint or "says nothing about the form") + (", one argument coordinate [x, y]" if point else ""), **target, "status": r["status"], "error": r["error"], "seconds": r["seconds"], "usage": r["usage"], "message": r["message"], "raw": None, "raw_from": None, "forms": {}}
    calls = (r["message"] or {}).get("tool_calls") or []
    text = calls[0]["function"]["arguments"] if calls else (r["message"] or {}).get("content") or ""
    try:
        arguments = json.loads(text)
        row["raw"], row["raw_from"] = [float(v) for v in (arguments["coordinate"] if point else (arguments["x"], arguments["y"]))][:2], "tool call"
    except (ValueError, TypeError, LookupError):
        listed = re.search(r"\[([^\[\]]*\d[^\[\]]*)\]", text)  # {"point_2d": [393, 703]}: not the 2 of the name
        numbers = re.findall(r"-?\d+(?:\.\d+)?", listed[1] if listed else text)
        if len(numbers) >= 2:
            row["raw"], row["raw_from"] = [float(v) for v in numbers[:2]], "first two numbers of the " + ("arguments" if calls else "text")
    if row["raw"]:
        left, top, w, h = target["rect"]
        for form, (fw, fh) in sizes(target, args).items():
            x, y = row["raw"][0] * target["width"] / fw, row["raw"][1] * target["height"] / fh
            row["forms"][form] = {"x": round(x, 1), "y": round(y, 1), "hit": left <= x <= left + w and top <= y <= top + h,
                                  "distance": round(((x - left - w / 2) ** 2 + (y - top - h / 2) ** 2) ** 0.5, 1)}
    return row


def locate(args, server, target, page):
    """The separate small call of docs/images.md on the picture of `page`: the point, None for "not shown", and the seconds."""
    with open(os.path.join(os.path.dirname(args.targets), page), "rb") as f:
        image = image_part(f.read())
    system = "You find controls on screenshots. Coordinates are [x, y], not pixels: [0, 0] is the top left corner of the picture, [1000, 1000] the bottom right corner, [500, 500] the middle."
    question = f"""Find the control for this step: {target['question']}. First look if the picture shows this control. Answer only with JSON: {{"shown": true or false, "point_2d": [x, y] or null, "label": "the text on the control"}}."""
    r = chat(server, server.body([{"role": "system", "content": system}, {"role": "user", "content": [text_part(question), image]}], temperature=0, max_tokens=args.max_tokens))
    if r["error"]:
        raise SystemExit(r["error"])
    text = r["message"].get("content") or ""
    point = None if re.search(r'"shown":\s*false', text) else re.search(r"\[\s*([\d.]+)\s*,\s*([\d.]+)\s*\]", text)
    return point and (float(point[1]) * target["width"] / 1000, float(point[2]) * target["height"] / 1000), r["seconds"]


def report_locate(args, server, targets):
    pages = sorted({t["image"] for t in targets})
    hits, refused, seconds, wrong = 0, 0, [], []
    for t in targets:
        point, took = locate(args, server, t, t["image"])
        left, top, w, h = t["rect"]
        hit = bool(point) and left <= point[0] <= left + w and top <= point[1] <= top + h
        hits += hit
        seconds.append(took)
        if not hit:
            wrong.append(t["name"])
        same_size = [i for i in pages if i.split("_")[-1] == t["image"].split("_")[-1]]
        refused += locate(args, server, t, same_size[(same_size.index(t["image"]) + 1) % len(same_size)])[0] is None
    print(f"separate call: hits {hits} of {len(targets)}, median {statistics.median(seconds):.2f} s; on the picture of another page it says \"not shown\" {refused} of {len(targets)}" + (f"; missed: {', '.join(wrong)}" if wrong else ""))


def report(args, rows):
    for hint in dict.fromkeys(r["hint"] for r in rows):
        for size in dict.fromkeys((r["width"], r["height"]) for r in rows):
            part = [r for r in rows if r["hint"] == hint and (r["width"], r["height"]) == size]
            raw = [r["raw"] for r in part if r["raw"]]
            print(f"\n{size[0]}x{size[1]}, tool text: {hint}")
            print(f"  {len(raw)} of {len(part)} answers have a position ({sum(r['raw_from'] == 'tool call' for r in part)} in a correct tool call), {sum(bool(r['error']) for r in part)} errors")
            if not raw:
                continue
            print("  raw x {:g} to {:g}, raw y {:g} to {:g}".format(*(f(v[i] for v in raw) for i in (0, 1) for f in (min, max))))
            for form, space in sizes(part[0], args).items():
                scores = [r["forms"][form] for r in part if r["raw"]]
                misses = [r["name"] for r in part if not r["forms"].get(form, {}).get("hit")]
                print(f"  {form:<9} {space[0]:>5}x{space[1]:<5} hits {sum(s['hit'] for s in scores):>2} of {len(part)}   median distance {statistics.median(s['distance'] for s in scores):>7.1f} px"
                      + (f"   missed: {', '.join(misses)}" if 0 < len(misses) <= 8 else ""))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--targets", required=True)
    p.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    p.add_argument("--model", default="default")
    p.add_argument("--api-key-env", help="name of the environment variable with the key")
    p.add_argument("--extra-json", type=json.loads, default={}, help="fields for each request body")
    p.add_argument("--max-tokens", type=int, default=4096)
    p.add_argument("--coord-hint", help="ask a second time with this form in the tool text, for example \"pixels of the screenshot\"")
    p.add_argument("--point", action="store_true", help="ask again with a click tool that takes one argument coordinate [x, y]")
    p.add_argument("--locate", action="store_true", help="only the separate small call that finds one control (docs/images.md)")
    p.add_argument("--size", type=wh, help="only the pages of this size, for example 1280x800")
    p.add_argument("--scaled", type=wh, help="WxH of the image that the model sees (use it with --size)")
    p.add_argument("--factor", type=int, nargs="+", default=[32, 28])
    p.add_argument("--max-pixels", type=int, default=1310720, help="pixel limit of the server")
    p.add_argument("--parallel", type=int, default=1)
    p.add_argument("--out", default="coords.json")
    p.add_argument("--mock", help="no server: a built-in one that answers in this form, for example rel1000")
    args = p.parse_args()
    with open(args.targets) as f:
        targets = [t for t in json.load(f) if not args.size or (t["width"], t["height"]) == args.size]

    def mock_answer(body):
        image, question = body["messages"][1]["content"]
        head = base64.b64decode(image["image_url"]["url"].split(",", 1)[1][:64])
        size = int.from_bytes(head[16:20], "big"), int.from_bytes(head[20:24], "big")
        t = next(t for t in targets if t["question"] == question["text"] and (t["width"], t["height"]) == size)
        fw, fh = sizes(t, args)[args.mock]
        x, y, w, h = t["rect"]
        return 200, {"role": "assistant", "content": None, "tool_calls": [mock_call("click", {"x": round((x + w / 2) * fw / size[0], 3), "y": round((y + h / 2) * fh / size[1], 3)})]}

    if args.mock:
        args.base_url = start_mock(mock_answer)
    server = Server(args.base_url, args.model, os.environ[args.api_key_env] if args.api_key_env else "", extra=args.extra_json)
    if args.locate:
        return report_locate(args, server, targets)
    work = [(point, hint, t) for point in ([False, True] if args.point else [False]) for hint in [None] + ([args.coord_hint] if args.coord_hint else []) for t in targets]
    with concurrent.futures.ThreadPoolExecutor(args.parallel) as pool:
        rows = list(pool.map(lambda w: ask(args, server, *w), work))
    with open(args.out, "w") as f:
        json.dump(rows, f, indent=1)
    report(args, rows)
    print(f"\nraw data: {args.out}")


if __name__ == "__main__":
    main()
