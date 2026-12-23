"""Mean watts of each card over N seconds, from two energy reads. Between them it reads only files that do not wake a card."""
import glob, sys, time
N = float(sys.argv[1]) if len(sys.argv) > 1 else 60
D = ["/sys/bus/pci/devices/0000:%s:00.0" % b for b in ("03", "07", "25", "29", "83", "87", "a3", "a7")]
rd = lambda p: open(p).read().strip()
E = [glob.glob(d + "/hwmon/hwmon*/energy1_input")[0] for d in D]
S = [d + "/power/runtime_suspended_time" for d in D]
s0 = [int(rd(p)) for p in S]; e0 = [int(rd(p)) for p in E]; t0 = time.monotonic()
wakes = [0] * 8; was = [None] * 8
while time.monotonic() - t0 < N:
    for i, d in enumerate(D):
        st = rd(d + "/power/runtime_status")
        wakes[i] += st == "active" and was[i] == "suspended"; was[i] = st
    time.sleep(0.25)
s1 = [int(rd(p)) for p in S]; e1 = [int(rd(p)) for p in E]; dt = time.monotonic() - t0
for i, d in enumerate(D):
    print(f"ZE{i} {d[-12:]} {(e1[i]-e0[i])/1e6/dt:6.1f} W  suspended {100*(s1[i]-s0[i])/1000/dt:5.1f}%  wakes {wakes[i]}")
