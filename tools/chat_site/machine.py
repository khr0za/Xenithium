"""The picture of the computer: what runs on which cards, from the state of the inference API. It never makes up a value: an unknown one is None."""
import re


def seconds(ms):
    return ms / 1000 if ms else None


def from_slot(card, slot):
    """The fields that an API without holds does not give, from the slot of the card."""
    note, state = slot.get("note") or "", slot["state"]
    does = "working" if slot.get("running") else "asleep" if card.get("asleep") else "quiet" if state in ("ready", "draining", "stopping") else None
    if state == "external":
        program = re.search(r"PID (\d+) \((.+?)(?:,|\)$)", note)
        return {"state": "in_use_without_hold", "activity": does, "used_by": {"kind": "program", "name": program[2] if program else "Another program", "pids": [program[1]] if program else []}}
    if state == "reserved":
        return {"state": "reserved", "activity": does, "used_by": {"kind": "reserved", "name": note}}
    return {"state": "loading" if state == "loading" else "free" if state == "free" else does, "activity": does,
            "used_by": {"kind": "model", "name": slot["model"]} if slot.get("model") else None}


def machine(state, models):
    """`state`: /manager/state. `models`: the site's models by id."""
    slots, cards, blocks = {s["slot"]: s for s in state["slots"]}, [], []
    holds = {h["id"]: h for h in state.get("holds", [])}
    for c in state["cards"]:
        slot = slots[c["slot"]]
        if "used_by" not in c:
            c = {**c, **from_slot(c, slot)}
        works, by, model = c["activity"] == "working", c["used_by"] or {}, models.get(c["model"])
        cards.append({"n": c["card"], "cpu": c.get("cpu", slot["socket"]), "state": c["state"], "does": c["activity"], "warning": c.get("warning"),
                      "used": c["vram_used_gib"], "total": c["vram_total_gib"], "watts": c.get("watts"), "temp": c.get("temp_c"), "vram_temp": c.get("vram_temp_c"),
                      # A time says that the value is old. A card that works is measured now.
                      "used_at": None if works else seconds(c.get("vram_at_ms")), "watts_at": None if works else seconds(c.get("watts_at_ms")),
                      "temp_at": None if works else seconds(c.get("temp_at_ms"))})
        hold = holds.get(by.get("hold_id"), {})
        if model:
            wide = model["cards_needed"] > 2
            block = {"kind": "model", "key": f"{model['id']} {'all' if wide else slot['slot']}", "title": model["title"], "text": f"{model['quant']} {model['kv']}",
                     "model": model["id"], "running": slot.get("running") or 0, "agents": slot.get("agents") or 0, "unload_in_s": slot.get("unload_in_s"),
                     "speed": (slot.get("tokens_per_s") or {}).get("answer") if slot.get("running") else None}
        elif not by:
            block = {"kind": "free", "key": f"free {slot['slot']}", "title": "Free", "slot": slot["slot"]}
        else:
            name = re.split(r" \(|, ", re.sub(r"^cards (?:of|for) ", "", by.get("name") or ""))[0]
            block = {"kind": by["kind"], "key": f"{c['state']} {by.get('hold_id') or str(by.get('name')) + ('' if by['kind'] == 'reserved' else str(by.get('pids')))}", "title": name or "Held", "who": by.get("who"), "note": slot.get("note"),
                     "hold": by.get("hold_id"), "ends": seconds(c.get("ends_at_ms")), "handoff": seconds((hold.get("handoff") or {}).get("release_by_ms")),
                     "taken": (hold.get("handoff") or {}).get("why") == "taken_back"}
        block["state"] = c["state"]
        if blocks and blocks[-1]["key"] == block["key"]:
            blocks[-1]["cards"].append(c["card"])
            if works:
                blocks[-1]["state"] = c["state"]
        else:
            blocks.append({**block, "cards": [c["card"]]})
    title = {m["id"]: m["title"] for m in models.values()}

    def request(r, wait):
        return {"kind": r["kind"], "session": r.get("session_id"), "agent": r.get("priority") == "agent", "title": title.get(r["model"], r["model"]), "seconds": r.get(wait)}
    return {"cards": cards, "blocks": blocks, "active": [request(r, "running_s") for r in state.get("active", [])], "queue": [request(r, "waited_s") for r in state.get("queue", [])],
            "running": sum(b.get("running") or 0 for b in blocks), "agents": sum(b.get("agents") or 0 for b in blocks),
            "waiting_holds": [{"title": h["purpose"], "who": h["who"], "cards": h["cards"], "count": h["count"], "ready": seconds(h.get("ready_at_ms")), "place": h["place"]}
                              for h in holds.values() if h["state"] == "queued"]}
