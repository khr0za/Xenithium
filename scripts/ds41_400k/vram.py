# vram.py <pid>: VRAM of that process on each card. vram.py --free-check: exit 1 if any process holds more than 300 MiB on a card.
import collections, glob, re, sys
seen, use = set(), collections.defaultdict(collections.Counter)
pids = "[0-9]*" if sys.argv[1] == "--free-check" else sys.argv[1]
for f in glob.glob(f"/proc/{pids}/fdinfo/*"):
    try: t = open(f).read(); name = open(f"/proc/{f.split('/')[2]}/comm").read().strip()
    except OSError: continue
    g = lambda k: (re.search(k + r":\s*(\S+)", t) or [0, ""])[1]
    if g("drm-driver") != "xe" or (g("drm-pdev"), g("drm-client-id")) in seen: continue
    seen.add((g("drm-pdev"), g("drm-client-id")))
    use[g("drm-pdev")][f"{name}:{f.split('/')[2]}"] += int(g("drm-total-vram0") or 0) // 1024
if pids != "[0-9]*": print("VRAM_MiB " + " ".join(f"{k[5:7]}={sum(v.values())}" for k, v in sorted(use.items())))
else:
    big = {k: {p: m for p, m in v.items() if m > 300} for k, v in use.items()}
    big = {k: v for k, v in big.items() if v}
    print("CARDS_IN_USE", big) if big else print("CARDS_FREE")
    sys.exit(1 if big else 0)
