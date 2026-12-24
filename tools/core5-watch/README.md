# core5-watch

A log service for the computer that serves the models, and one command that prints the problems. It reads what the server and the kernel
write. It does not change the server. Python standard library only.

```
core5-watch report --hours 24              # a summary, the problems (the worst first), and the last 10 requests with the state of the cards
core5-watch report --hours 24 --json       # the same for a program
core5-watch power --days 7                 # for each day: average and highest watts, kWh, hours with all cards unused
sudo core5-watch watts                     # the CPUs and the cards now: the average of 60 s, after 60 to 120 s. It keeps no card awake
python3 -m unittest test_core5_watch.py    # the tests, no GPU necessary
./install.sh                               # on the computer: installs or updates the unit core5-watch and the command
```

The settings are in `~/.config/core5-watch.json`. `config.example.json` shows them, and `CONFIG` in the program has the defaults. `cards` is the
PCI address of each card, in the order of the card numbers.

## The files

JSON lines, one file for each UTC day. `t` is the time in Unix seconds. A file is compressed after its day and deleted after 14 days.

| File | One line for |
|---|---|
| `cards-DAY.jsonl` | each used card, each 5 s: watts (average since the last line), power cap, GPU clock, core and memory temperature, used memory, and the model or program |
| `system-DAY.jsonl` | each 60 s: health check of the API, CPU watts and temperature, free RAM and disk, network links, RAM error counters, and the numbers of the used cards |
| `events-DAY.jsonl` | each request, load, start, stop, crash and kernel fault. `n` and `last` count equal lines that came together |
| `power-MONTH.csv` | each 5 minutes: the average watts. The next section has the columns. It is not deleted |
| `state.json` | the position in the journal, so that a restart loses nothing. Also the RAM errors of each day for each place, from the first error |
| `paused.json` | exists only while the service does not write, because the disk or the folder is full |

The logs hold no text of a chat. Of a request line, only the fields in `REQUEST` are copied, and the session is a short hash.

## The power file

Each line is an average, from the energy counters of the cards and the CPUs. The reads are 15 s after the full 5 minutes. The reason: a read can
lock an unused card at 42 W, and `idle-power.timer` wakes each unused card at second 20 of each minute. So a lock lasts about 5 s. The service
does not read a sleeping card if the timer is off, or if a program has the lock `gpu_lock`, because the timer wakes no card then.

- `cardN_w`: the average of a card since the last read of its counter. After a skipped read, the next value covers the longer time.
- `cardN_max_w`: the highest average of 5 s, only for a card in use.
- `assumed_cards`: cards without a read for this line. For the time that such a card was unused, the value is one that was measured before:
  `low_idle_w` (6 W) if the idle-power service has the card in low power, else `idle_w` (41 W).
- `sum_w`: all cards and both CPUs. If `used_cards` is `not read`, only the CPUs.
- `wall_w_estimate`: (`sum_w` + `fixed_w`) / `supply_efficiency`. **This is an estimate.** The board controller has inputs for the power supplies, but
  they give no reading. `fixed_w` is 150 W, added from typical values and not measured: 32 RAM modules at 3 W, board with controller and
  network chip 30 W, 4 fans at 3 W, SSD 5 W, and some loss of the CPU voltage converters. The efficiency is 0.92. A wall meter can correct both.

## Unused cards: read this before you add a sensor

A sensor read can lock an unused card at 42 W in place of 6 W. So the service reads only the list `clients` of the DRM core for each card. It
reads the sensors of a card only while a program that was there 5 s before still has it open. After the last program closes the card, it
reads nothing more. The one exception is the energy counter for the power file, see above.
Do not add another read of hwmon, frequency or PCIe link files outside `Cards.measure`.

## Add a problem rule

- **A new log line:** add `(kind, pattern)` to `KERNEL` or `SERVICE`. The named groups `model`, `who` and `pci` go into the report.
  Add the kind to `PROBLEMS` with its rank and its cause. Add a recorded line to the test.
- **A new limit for a request, a card or the system:** add the kind to `PROBLEMS`, and call `add(kind, detail, event)` in `report()`.
- **A new field of the request line:** add its name to `REQUEST`. Never add a field that can hold the text of a chat.

## Limits

- The firmware of this board keeps the PCIe error reports (AER) for itself. So the kernel log can miss PCIe errors.
- An answer is slow if it has less than 70% of the speed of a normal chat: `speed.normal_chat` in `models.json`, else `normal_chat` in the settings.
  For more requests at a time, the table `speed.streams` gives the ratio. An answer below 200 tokens gets no check.
- `refused_logged: false` in the settings: the server does not log a request that it refuses before it selects a model. The report then says so.
