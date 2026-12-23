#!/usr/bin/env bash
# Exit 0 if a chat or a load waits for cards in the live API (port 8000), else 1. Also 1 if the API does not answer.
# A chat waits for cards if it is in "queue", and its model is on no slot and does not take the place of another model. A load is in "queue" only while it waits for cards. Look before each test step.
SERVE=$(cd "$(dirname "$(readlink -f "$0")")" && pwd)
KEY_FILE=$SERVE/api.key
[ ! -f "$SERVE/local.env" ] || . "$SERVE/local.env"
KEY=$(cat "$KEY_FILE")
curl -sf -m 5 -H @<(printf 'Authorization: Bearer %s' "$KEY") "${API:-http://127.0.0.1:8000}/manager/state" | python3 -I -c '
import json, sys
try: s = json.load(sys.stdin)
except ValueError: sys.exit(1)
there = {x[k] for x in s["slots"] for k in ("model", "claimed_by")}  # claimed_by: it takes the place of an idle model now.
waits = [q for q in s["queue"] if q.get("priority") != "agent"]  # An agent never stops a test.
waits = [q for q in waits if q.get("kind") == "load" or q["model"] not in there]
for q in waits: print("waits for cards:", q["model"], q["waited_s"], "s")
sys.exit(0 if waits else 1)'
