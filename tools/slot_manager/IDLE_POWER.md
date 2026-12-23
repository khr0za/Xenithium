# Idle power of the 8 cards on core5 (measured 2026-12-22, 9:46 PM to 9:55 PM EST)

Result: with PCIe ASPM L1 on and `power/control=on`, card 2 went from 41.6 W to 5.8 W on 2026-12-23. The next section has the
settings. No power setting is installed, and all values are back at their old values.

## The test that worked (card 2, 2026-12-23, 12:21 AM to 12:26 AM EST)
Settings, in this order:
1. `power/control=on` for the card (PCI 25:00.0). This must be first: a port that sleeps loses the L1 write when it wakes.
2. ASPM L1 on at both ends of the three links of the card: `setpci -s DEV CAP_EXP+10.w=0002:0003`, upstream port first. For
   card 2: 20:03.1, 23:00.0, 24:01.0, 25:00.0, 24:02.0, 26:00.0. L1.1 and L1.2 stay off.
3. Open and close the debugfs file `forcewake_all` once.

| Phase | Card | Package state | Memory | Fan |
|---|---|---|---|---|
| Old settings, 20 s | 41.6 W | G2 53%, G8 47% | 44 C | 1067 RPM |
| All three steps, 121 s | 5.8 W | G8 100% | 44 to 34 C | 894 to 18 RPM |
| After one sensor read, 121 s | 5.6 W | G8 100% | 34 to 32 C | 18 to 15 RPM |

- State at the end: runtime active, GT0 in gt-c6 at 0 MHz, card link 2.5 GT/s x1, L1 on at all six ends.
- Reads by Coordinator (12:24:14 AM) and `landscape-sysinfo` (12:22:57, 12:23:58, 12:25:10 AM) did not lock the card.
- 8 cards would save about 285 W. This is an estimate from one card. The watts come from the counter of the card, not from a wall meter.
- The kernel log had no PCIe or GPU message.
- A process of another session opened card 2 at the end, so the script put the old values back and stopped.
- To turn it off: lower end first, then the upstream port, while `power/control` is still `on`. Then set `auto`.

Limits: one card and one run. Not tested: which of the three steps are necessary, one sensor read each second, the model speed
with L1 on, a first job after a long idle time, and the effect on the machine-check fault.

## Speed check, first half (cards 1 and 2, Qwen4 FP8 on 2 cards, 2026-12-23, 1:09 AM to 1:13 AM EST)
| Run | 1 stream, tok/s | 16 streams, tok/s | 16K prefill, tok/s |
|---|---|---|---|
| A1, old settings | 253.9 | 688.0 | 8,825 |
| B1, L1 on | 254.3 | 685.4 | 8,791 |

- The largest difference is 0.4%. This is one pair of runs. A2 and B2 did not run, because a Chrome of another session opened both cards.
- Before the runs, the two empty cards drew 42.1 and 44.3 W (5 s). After the model of B1 stopped, they fell by themselves to 5.9 and 6.5 W
  (45 s average, from 15 s after the stop). No new `forcewake_all` was necessary. At the end of the 45 s, two Chrome processes had
  both cards open. So an open card alone did not keep the watts high in this state.
- No kernel message about these cards or a machine check, and no new PCIe error bit.
- `idle_power.sh off` left one link end of card 2 (24:02.0) at L1 one time, and reported it. The port slept during the write.
  A second `off` corrected it. The read-back now wakes the port first.

## The scripts (prepared, not installed)
- `idle_power.sh on|off|status <cards>` does the three steps, saves the old values in `/run/idle_power`, reads each value back, and
  restores the card if one is wrong. It does not change a card that a process has open.
- `l1_speed_check.sh <cards> <command>` compares the model speed with the setting off and on, in the order A B A B. It stops at a new PCIe
  error bit or a kernel error. An error bit that was already set before the run cannot show a new error of the same type.
- The slot manager applies the setting by itself when `models.json` has this key at the top level:
  `"idle_power": "/home/agents/asrock-llm/serve/idle_power.sh"`. Add the key only after the speed check passes, then start the service again.
  It does this at the start, after each unload for the cards of that slot, and each 5 minutes (`"idle_power_minutes"`) for each card that
  no process has open. It skips slots with a model, and it does nothing while another program holds `gpu.lock`. If a card does not take
  the setting (exit 2), the manager logs it and leaves that slot alone until the next start. Tested with mock servers only.
- Tested with fake cards only. On the real cards, only the search for the six link ends was tested (all 8 cards).

## Probable cause (from public reports; the test above agrees with it)
Arc Pro B-series cards lock in package state G2 at about 43 W, although the chip is idle. Healthy idle is state G8 at 0 to 8 W.
Three things cause this, and core5 has all three:
1. ASPM L1 is off on all links from the CPU to the cards. One B70 owner saw a constant 46 to 47 W with L1 off, and low
   power only with L1 on [1]. A B60 on an AMD B550 board went from 33 W to 7 W in 2 minutes, and to 6 W in 10, with L1 alone [2].
2. Runtime suspend (`power/control=auto`, D3hot) is worse than no suspend. Same card model as ours (1849:6025) on an AMD
   Ryzen 9900X board: 32 W suspended, 4.75 W with `power/control=on`. The wall meter showed a difference of about 25 W [3].
3. Sensor reads while a card goes idle lock it in G2, in 5 of 5 runs with a read each 2 s. A 50 ms hold of the debugfs file
   `forcewake_all` frees it [4]. Coordinator and `idle_watts.py` read these sensors.

L1 was never on in our first tests. We wrote 1 to `link/l1_aspm`, but the kernel still showed 0: with the policy `default` it
keeps the BIOS value. So the two rows "ASPM L1" and the row "`auto` with L1 and L1.1" in the table below prove nothing about L1.
`setpci` on the Link Control register of both ends of a link can turn L1 on.

## Risks
- Do not use L1.1 or `pcie_aspm.policy=powersupersave`: a B70 behind the same type of AMD root port did not start with it [5].
- A B60 with L1 had GuC crashes in the first job after a long idle time: 6 of 55 jobs after more than 45 minutes [2]. That
  owner had such crashes before the L1 change also.
- The firmware keeps AER for itself, so the kernel log can miss PCIe errors on the SlimSAS cables.
- No BIOS change is necessary. L1 of a PCIe link is not one of the CPU settings (Global C-states, DF C-states, APBDIS). That
  L1 has no effect on the machine-check fault is probable, but not tested.

## BIOS and hardware facts
- Core5 runs BIOS L3.62, which is not public. The public image 3.50 contains the strings "NB Root Port ASPM Mode Control" (L0s, L1,
  L0sL1), "ASPM Support", "LTR Mechanism Enable", "D3 Cold Support", "Hot Plug Handling mode" and a CLKREQ# item. It has no string for
  L1 substates. A string does not prove that the menu shows the item. The board manual (January 2022) has no ASPM item.
- The kernel can set L1 without the BIOS: the FADT does not forbid ASPM, and the OS controls the PCIe capability. The firmware refused
  AER, LTR and DPC. The ACPI tables have no `_PR3`, so D3cold (card power off) is not possible.
- Our root ports offer L1 and L1.1, not L1.2. The same AMD bridge type shows the same on desktop boards (B450, X470, X570), so our
  BIOS does not hide it alone. We found no AMD document that says if the silicon or AMD's common firmware is the reason.
- If the SlimSAS cables carry CLKREQ# is unknown: no pin table was found. L1 does not need it. Only L1.1 and L1.2 do.
- The energy counter is probably correct in the low state: three owners compared it with a wall meter. To prove it here, put a
  wall meter on core5 and compare all 8 cards in the high and the low state. The memory temperature is a second proof: it
  falls from about 70 C to about 30 C. The board has no power reading of its own.
- Driver here: kernel 7.0.0-48, GuC 70.58.0, DMC 2.6. The driver issues [3] and [4] are open. Intel asked owners on Dec 21 to try Windows
  driver 32.0.101.9261, which can bring new card firmware. No result is known.

Sources: [1] and more B70 data: https://github.com/IGCIT/Intel-GPU-Community-Issue-Tracker-IGCIT/issues/1574
[2] https://github.com/oalterg/HomeBrain/pull/289
[3] https://gitlab.freedesktop.org/drm/xe/kernel/-/issues/9267
[4] https://gitlab.freedesktop.org/drm/xe/kernel/-/issues/9462
[5] https://ratatoskr.run/dri-devel/2026/05/8035933
Intel: "ASPM L1 is required for all power states greater than G2":
https://www.intel.com/content/www/us/en/support/articles/000092564/graphics.html (written for the A-series)

## Numbers
Watts are for the card, from the hwmon energy counters. "Suspended" is the share of the time in runtime suspend.

| Test | Result |
|---|---|
| All idle cards, 60 s, GPU monitor `watch.py` stopped | 39.6 to 43.5 W for each card, suspended 75 to 84% |
| Card 3 (ZE order) at the same time, with ComfyUI on it | 146.4 W |
| Card 7, baseline, 17 s | 40.7 W |
| Card 7, ASPM L1 on, 17 s | 41.9 W |
| Card 7, ASPM L1 and L1.1 on, 17 s | 41.4 W |
| Card 5, no change, during the same three periods | 40.8, 41.4, 41.4 W |
| Card 6, no change, during the same three periods | 39.5, 40.8, 40.3 W |
| Card 7, `power/control=on`, 14 s | 44.2 W (chip 25.8 W, state G2 100%) |
| Card 7, `power/control=auto`, 14 s (the normal value) | 40.8 W (chip 21.4 W, suspended 83%, state G8 49%) |
| Card 7, `auto` with L1 and L1.1, 14 s | 41.7 W (chip 22.7 W, suspended 58%, state G8 34%) |

The deepest package state, G10, was always 0.

## What the first tests show
- Runtime suspend saves about 3 W for each card in the high state (44.2 W to 40.8 W).
- The L1 rows are not valid: L1 did not turn on.
- The cards stay near 40 W without the monitor `watch.py`. This does not clear sensor reads: a card that is locked in G2 stays there.

## Browsers that open all GPUs
A browser that opens all GPUs can keep idle cards awake. On 2026-12-22 at about 10:57 PM EST, Chrome had all 8 cards open in
38 of 38 samples (40 s). It ran with `--use-angle=vulkan`. We did not measure the watts that this costs. An open card also
blocks the idle test.

The Vulkan driver of Mesa looks at every card when Chrome starts. A Chrome option that selects a card does not prevent this.
We ran Chrome with `strace` and with all cards hidden:

| Start | Searches all cards | Tries `renderD128` (card 2) |
|---|---|---|
| `--use-angle=vulkan` (used now) | yes, 28 times | yes |
| `--use-angle=swiftshader` | yes, 14 times | yes |
| `VK_DRIVER_FILES=/usr/share/vulkan/icd.d/lvp_icd.json` with either option | no | yes |
| `--disable-gpu` | no | yes |

So no option or environment value that we tested keeps Chrome away from card 2. Hide the cards with `bwrap` (installed) instead.
Save this as a script, and give its path as `CHROME` (the `pomerium-render` scripts use `executablePath: process.env.CHROME`):

```bash
#!/usr/bin/env bash
N=/dev/dri/renderD129   # The one card that Chrome can use.
exec bwrap --dev-bind / / --tmpfs /dev/dri --dev-bind $N $N /home/agents/pomerium-render/chrome-linux64/chrome "$@"
```

- For no GPU, remove `--dev-bind $N $N`. Chrome then renders on the CPU, which is probably much slower.
- Card numbers: 0 = `renderD130`, 1 = `renderD131`, 2 = `renderD128`, 3 = `renderD129`, 4 = `renderD134`, 5 = `renderD135`, 6 = `renderD132`, 7 = `renderD133`.
- Tested: `ls /dev/dri` in this sandbox shows only the one card. Chrome also starts with no card.
- Not tested: a page rendered with one card, or on the CPU. Our headless test pages gave no output before the time limit.

## Method
- `idle_watts.py SECONDS` reads each energy counter at the start and at the end only, because a read wakes the card.
- The ASPM test changed `link/l1_aspm` and `link/l1_1_aspm` of the card's PCIe links for one period, and then put the
  old values back.
- Limits: the periods are short (14 to 60 s), and the board has no BMC power reading, so the wall power is unknown.
- Browsers from `/home/agents/pomerium-render` open the cards and wake them. Close them before you measure.
