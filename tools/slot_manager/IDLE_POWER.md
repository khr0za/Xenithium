# Idle power of the 8 cards on core5 (measured 2026-12-22, 9:46 PM to 9:55 PM EST)

Result: no setting that we tested lowers the idle power. No power setting is installed. All sysfs values are back at
their old values.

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

## What this shows
- Runtime suspend works and is on. It saves about 3 W for each card.
- ASPM L1 and L1.1 save nothing. The change is in the noise of the cards that we did not touch.
- The GPU monitor is not the main cause: the cards stay near 40 W without it.
- The ACPI/PCIe ports offer no L1.2 and no D3cold. This is the probable cause, but it is not proven. The 5 to 7 W of
  the earlier audit were not seen on this computer.
- An unload still helps: a card with a loaded and busy model draws much more. `live_test.py idle` measures this.

## Method
- `idle_watts.py SECONDS` reads each energy counter at the start and at the end only, because a read wakes the card.
- The ASPM test changed `link/l1_aspm` and `link/l1_1_aspm` of the card's PCIe links for one period, and then put the
  old values back.
- Limits: the periods are short (14 to 60 s), and the board has no BMC power reading, so the wall power is unknown.
- Browsers from `/home/agents/pomerium-render` open the cards and wake them. Close them before you measure.
