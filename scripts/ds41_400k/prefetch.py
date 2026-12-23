# prefetch.py <seconds> <limit C> <file>...: reads the files into the page cache, 4 parts at a time, only parts of files that are not all
# in RAM. Reads nothing new after <seconds>. Waits while the memory modules are at <limit> C or more, or while they cannot be read.
import os, subprocess, sys, threading, time
end, limit, files, V = time.time() + float(sys.argv[1]), sys.argv[2], sys.argv[3:], os.path.join(os.path.dirname(os.path.abspath(__file__)), "vram.py")
PART, go, lock = 256 << 20, threading.Event(), threading.Lock()
def resident():
    out = subprocess.run(["fincore", "--bytes", "--noheadings", "--output", "RES,SIZE", *files], capture_output=True, text=True).stdout
    return [tuple(map(int, l.split())) for l in out.splitlines()]
def report(tag):
    r = resident(); print(f"PREFETCH {tag}: {sum(a for a, _ in r) / 1e9:.0f} of {sum(b for _, b in r) / 1e9:.0f} GB in RAM", flush=True); return r
def temperature():
    while time.time() < end:
        t = subprocess.run(["python3", "-I", V, "--cool", limit], capture_output=True, text=True)
        if (t.returncode == 0) != go.is_set() or not seen: seen.append(1); print(f"PREFETCH {'reads' if t.returncode == 0 else 'waits'}: {t.stdout.strip().split(',')[0]}", flush=True)
        go.set() if t.returncode == 0 else go.clear()
        time.sleep(10)
seen, r = [], report("start")
if all(a >= 0.99 * b for a, b in r): sys.exit()
parts = iter([(f, o) for f, (a, b) in zip(files, r) if a < 0.99 * b for o in range(0, b, PART)])
def reader():
    buf = bytearray(8 << 20)
    while True:
        while not go.wait(1):
            if time.time() > end: return
        with lock: p = next(parts, None)
        if p is None: return
        fd = os.open(p[0], os.O_RDONLY); at = p[1]
        while at < p[1] + PART and time.time() < end:
            n = os.preadv(fd, [buf], at); at += n
            if n == 0: break
        os.close(fd)
        if time.time() > end: return
threading.Thread(target=temperature, daemon=True).start()
ts = [threading.Thread(target=reader) for _ in range(4)]
[t.start() for t in ts]; [t.join() for t in ts]; report("end")
