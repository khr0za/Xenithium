# vram.py <pid>: VRAM of that process on each card. vram.py --free-check: exit 1 if any process holds more than 300 MiB on a card.
# vram.py --dimm: the highest temperature of the memory modules (degrees C, from the board controller; one read takes 5 s).
# vram.py --cool <limit>: exit 0 if that is below <limit>. vram.py --guard <pid> <limit> <csv> <flag file>: reads it every 15 s;
# at <limit> or more, or after 3 failed reads, writes the reason to <flag file> and sends TERM to <pid>.
import collections, glob, os, re, signal, subprocess, sys, time
def dimm():
    try: out = subprocess.run(["sudo", "-n", "ipmitool", "sdr", "type", "temperature"], capture_output=True, text=True, timeout=30).stdout
    except (OSError, subprocess.TimeoutExpired): return None
    return max((int(x) for x in re.findall(r"^TEMP_DDR4\w*\s.*?(\d+) degrees C", out, re.M)), default=None)
if sys.argv[1] == "--dimm": print(dimm()); sys.exit()
if sys.argv[1] == "--cool":
    t = dimm(); print(f"DIMM_MAX {t} C, the start needs less than {sys.argv[2]} C")
    sys.exit(0 if t is not None and t < int(sys.argv[2]) else 1)
if sys.argv[1] == "--guard":
    os.closerange(3, 256)  # the locks of the launcher: this process must not hold them
    pid, limit, bad = int(sys.argv[2]), int(sys.argv[3]), 0
    while os.path.exists(f"/proc/{pid}"):
        t0, t = time.time(), dimm(); bad = bad + 1 if t is None else 0
        with open(sys.argv[4], "a") as f: f.write(f"{int(t0)},{t}\n")
        if bad == 3 or (t is not None and t >= limit):
            with open(sys.argv[5], "w") as f: f.write(f"the memory modules are at {t} C, the limit is {limit} C" if t is not None else "3 reads of the memory temperature failed")
            os.kill(pid, signal.SIGTERM); break
        time.sleep(max(0, t0 + 15 - time.time()))
    sys.exit()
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
