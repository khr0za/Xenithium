# core5-watch

A log service for the computer that serves the models, and one command that prints the problems. It reads what the server and the kernel
write. It does not change the server. Python standard library only.

```
core5-watch report --hours 24              # a summary, the problems (the worst first), and the last 10 requests with the state of the cards
core5-watch report --hours 24 --json       # the same for a program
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
| `state.json` | the position in the journal. After a restart, the service continues there |
| `paused.json` | exists only while the service does not write, because the disk or the folder is full |

The logs hold no text of a chat. Of a request line, only the fields in `REQUEST` are copied, and the session is a short hash.

## Unused cards: read this before you add a sensor

A sensor read can lock an unused card at 42 W in place of 6 W. So the service reads only the list `clients` of the DRM core for each card. It
reads the sensors of a card only while a program that was there 5 s before still has it open. After the last program closes the card, it
reads nothing more. Do not add a read of hwmon, frequency or PCIe link files outside `Cards.measure`.

## Add a problem rule

- **A new log line:** add `(kind, pattern)` to `KERNEL` or `SERVICE`. The named groups `model`, `who` and `pci` go into the report.
  Add the kind to `PROBLEMS` with its rank and its cause. Add a recorded line to the test.
- **A new limit for a request, a card or the system:** add the kind to `PROBLEMS`, and call `add(kind, detail, event)` in `report()`.
- **A new field of the request line:** add its name to `REQUEST`. Never add a field that can hold the text of a chat.

## Limits

- The firmware of this board keeps the PCIe error reports (AER) for itself. So the kernel log can miss PCIe errors.
- An answer is slow if it has less than 70% of the speed in `models.json` for the same number of requests at a time. There is no check for
  a variant without a speed in that file, or for an answer below 200 tokens.
- `refused_logged: false` in the settings: the server does not log a request that it refuses before it selects a model. The report then says so.
