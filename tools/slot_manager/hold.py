#!/usr/bin/env python3
"""Ask the model server for cards for another program, keep them, and give them back. HOLDS.md explains it.

  hold.py ask (--cards 0,1 | --count 2 [--same-cpu]) --who WHO --purpose TEXT [--minutes 60] [--yield-to-chats] [--wait]
  hold.py renew ID [--minutes 60]
  hold.py release ID
  hold.py status [ID]
  hold.py watch ID      ends with 0: released, 3: somebody asks for the cards, 4: the hold expired or was taken back,
                        5: renew it now, 10 minutes are left

Exit codes: 0 good, 1 refused or no answer, 2 wrong usage.
--who: the default is the environment variable COORDINATOR_SESSION. API: another address than http://127.0.0.1:8000.
The secret of each hold is in ~/.local/state/gpu-holds/<id>.json, only for you. No command prints it."""
import argparse, functools, http.client, json, math, os, re, secrets, shlex, sys, time, urllib.error, urllib.request
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

API = os.environ.get("API", "http://127.0.0.1:8000")
HOLDS = Path.home() / ".local/state/gpu-holds"
say = functools.partial(print, flush=True)  # A watch in the background writes to a file: each line must be there at once.


def api_key():
    here = Path(__file__).resolve().parent
    env = here / "local.env"
    found = re.search(r'^KEY_FILE="?(.*?)"?$', env.read_text(), re.M) if env.exists() else None
    path = os.environ.get("KEY_FILE") or (found[1] if found else here / "api.key")
    try:
        return Path(path).read_text().strip()
    except OSError as e:
        sys.exit(f"cannot read the API key: {e}")


def call(path="", body=None, secret=None, patience_s=120):
    """The HTTP status and the answer. The service restarts in about 10 s, so no answer or a 5xx means: the same call again."""
    headers = {"Authorization": f"Bearer {api_key()}", "Content-Type": "application/json"}
    if secret:
        headers["X-Hold-Secret"] = secret
    data = None if body is None else json.dumps(body).encode()
    began, told = time.monotonic(), False
    while True:
        try:
            with urllib.request.urlopen(urllib.request.Request(f"{API}/manager/holds{path}", data, headers), timeout=30) as r:
                return r.status, json.load(r)
        except urllib.error.HTTPError as e:
            problem = f"HTTP {e.code}"
            if e.code < 500:
                try:
                    return e.code, {"error": {"message": json.load(e)["error"]["message"]}}
                except (OSError, http.client.HTTPException, ValueError, KeyError, TypeError):
                    return e.code, {"error": {"message": problem}}
        except (OSError, http.client.HTTPException, ValueError) as e:
            problem = str(e) or type(e).__name__
        waited = time.monotonic() - began
        if waited > patience_s:
            sys.exit(f"no good answer from the service for {waited:.0f} s: {problem}. Try the same command again.")
        if waited > 60 and not told:
            say(f"no good answer from the service for 60 s: {problem}. Still trying.")
            told = True
        time.sleep(3)


def good(status, answer):
    if status >= 400:
        sys.exit(f"refused: {answer['error']['message']}")
    return answer


def eastern(ms):
    return datetime.fromtimestamp(ms / 1000, ZoneInfo("America/New_York")).strftime("%b %-d, %-I:%M %p %Z")


def saved_secret(hold_id):
    try:
        return json.loads((HOLDS / f"{hold_id}.json").read_text())["secret"]
    except FileNotFoundError:
        return None


def handoff_text(handoff):
    askers = ", ".join(f"{a['who'] or 'somebody'} ({a['kind']}: {a['purpose'] or 'no purpose given'})" for a in handoff.get("asked_by") or [])
    return f"HAND-OFF ({handoff['why']}): {askers or 'no name given'}. Release the cards by {eastern(handoff['release_by_ms'])}."


def line(hold):
    cards = "cards " + ",".join(map(str, hold["cards"])) if hold.get("cards") else f"{hold['count']} cards"
    text = f"{hold['id']} {hold['state']}: {cards}, {hold['who']}, {hold['purpose']}"
    if hold["state"] == "queued":
        text += f", place {hold['place']} of {hold['of']}, waits for: {hold['detail']}"
        text += f", ready by {eastern(hold['ready_at_ms'])} at the latest" if hold.get("ready_at_ms") else ""
    elif hold["state"] == "active":
        text += f", until {eastern(hold['ends_at_ms'])}"
    elif hold.get("why"):
        text += f", {hold['why']}"
    return text + (f". {handoff_text(hold['handoff'])}" if hold.get("handoff") else "")


def show(hold):
    say(line(hold))
    if hold["state"] == "active":
        variables = [f"{name}={value}" for name, value in hold["sandbox_env"].items()]
        say("Put this before your command. The program then sees only these cards:")
        say(shlex.join(["env", *variables, *hold["sandbox"]]))


def save_request(body):
    """Save the request with its secret before the call, and give both. If an ask with the same words died before its answer, use its secret."""
    HOLDS.mkdir(mode=0o700, parents=True, exist_ok=True)
    mine = HOLDS / f"pending-{os.getpid()}.json"
    for old in HOLDS.glob("pending-*.json"):
        if Path("/proc", old.stem.split("-")[1]).exists():
            continue  # This ask still runs: it is another request.
        try:
            saved = json.loads(old.read_text())
            if saved == {**body, "secret": saved["secret"]}:
                old.rename(mine)
                return mine, saved
        except (FileNotFoundError, ValueError):
            continue  # Another ask took it, or it was cut before the call.
    saved = {**body, "secret": secrets.token_hex(32)}
    with open(os.open(mine, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), "w") as f:
        json.dump(saved, f)
    return mine, saved


def ask(args):
    body = {"cards": args.cards} if args.cards else {"count": args.count, "same_cpu": args.same_cpu}
    body |= {"who": args.who, "purpose": args.purpose, "minutes": args.minutes, "yield_to_chats": args.yield_to_chats}
    pending, saved = save_request(body)
    status, hold = call(body=saved)
    if status >= 400:
        pending.unlink()
    good(status, hold)
    pending.rename(HOLDS / f"{hold['id']}.json")
    show(hold)
    detail = hold["detail"]
    while args.wait and hold["state"] == "queued":
        time.sleep(20)
        hold = good(*call(f"/{hold['id']}", secret=saved["secret"]))
        if hold["state"] != "queued" or hold["detail"] != detail:
            show(hold)
            detail = hold["detail"]
    return 0 if hold["state"] in ("queued", "active") else 1


def watch(hold_id, secret):
    while True:
        status, hold = call(f"/{hold_id}", secret=secret, patience_s=math.inf)
        if status == 404:
            say(f"{hold_id}: the service does not know this hold any more")
            return 4
        good(status, hold)
        if hold["state"] in ("ended", "still_in_use"):
            say(line(hold))
            return 0 if hold["why"] in ("released", "cancelled") else 4
        if hold["handoff"]:
            say(f"{hold_id}: {handoff_text(hold['handoff'])}")
            return 3
        if hold["state"] == "active" and hold["left_s"] <= min(600, (hold["ends_at_ms"] - hold["began_at_ms"]) / 2000):
            say(f"{hold_id}: {hold['left_s'] // 60} minutes are left, until {eastern(hold['ends_at_ms'])}. Renew it and start the watch again, or release it.")
            return 5
        time.sleep(15)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    p = commands.add_parser("ask")
    which = p.add_mutually_exclusive_group(required=True)
    which.add_argument("--cards", type=lambda text: [int(card) for card in text.split(",")], help="for example 0,1")
    which.add_argument("--count", type=int)
    p.add_argument("--same-cpu", action="store_true", help="with --count: all cards at one CPU")
    p.add_argument("--who", default=os.environ.get("COORDINATOR_SESSION"))
    p.add_argument("--purpose", required=True)
    p.add_argument("--minutes", type=float, default=60)
    p.add_argument("--yield-to-chats", action="store_true", help="give the cards back in 60 seconds when a chat needs them")
    p.add_argument("--wait", action="store_true", help="wait until the hold is active")
    for name in ("renew", "release", "status", "watch"):
        p = commands.add_parser(name)
        p.add_argument("id", nargs="?" if name == "status" else None)
        if name == "renew":
            p.add_argument("--minutes", type=float, default=60)
    args = parser.parse_args()

    if args.command == "ask":
        if not args.who:
            parser.error("--who is missing: say who you are, so that others can ask you for the cards")
        if args.cards and args.same_cpu:
            parser.error("--same-cpu goes only with --count")
        return ask(args)
    if args.command == "status" and not args.id:
        holds = good(*call())["holds"]
        say("\n".join(map(line, holds)) or "no holds")
        return 0
    secret = saved_secret(args.id)
    if args.command == "status":
        show(good(*call(f"/{args.id}", secret=secret)))
        return 0
    if not secret:
        parser.error(f"no secret for {args.id} in {HOLDS}: only the user and computer that asked can do this")
    if args.command == "watch":
        return watch(args.id, secret)
    body = {"secret": secret} | ({"minutes": args.minutes} if args.command == "renew" else {})
    say(line(good(*call(f"/{args.id}/{args.command}", body))))
    if args.command == "release":
        (HOLDS / f"{args.id}.json").unlink(missing_ok=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
