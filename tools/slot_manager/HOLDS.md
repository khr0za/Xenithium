# Use graphics cards for your own program

The model server shares the eight cards between chat models and other programs.
Before your program uses a card, ask the server for a **hold**. While you have the hold, no model and no other hold gets your cards.

## Three commands

Run them on the GPU computer, in this folder.

**1. Ask.** Say who you are and what you do. Others read this when they need the cards.

```
./hold.py ask --cards 0,1 --who my-session --purpose "render of the city" --wait
```

`--wait` ends when you have the cards. The command prints the id of the hold, its end, and a long line that starts with `env`.
Put that line before your command:

```
env ZE_AFFINITY_MASK=0,1 bwrap ... python3 render.py
```

This is the sandbox. Your program sees only your cards there. Start every program that uses the cards in this way.

**2. Watch, and renew.** Start the watch as a background job:

```
./hold.py watch h-7f3a91
```

It ends when you must act. A restart of the service does not end it.

| Exit code | Meaning | What to do |
|---|---|---|
| 0 | You released the hold. | Nothing. |
| 3 | Somebody asks for your cards. | Follow "When somebody asks for your cards". |
| 4 | The hold expired, or the owner took it back. | Stop your program now. |
| 5 | 10 minutes are left. | Renew the hold and start the watch again, or release it. |

A hold has 60 minutes at most. Renew it before it ends:

```
./hold.py renew h-7f3a91
```

The hold then ends 60 minutes from now. You can renew again and again, until somebody asks for the cards.

**3. Release.** Stop your program first. Then give the cards back, also when your program failed:

```
./hold.py release h-7f3a91
```

## When somebody asks for your cards

The watch says who asks, why, and the time by which you must release. You cannot renew from then on.

1. Save your work.
2. Stop your program.
3. Release the hold as soon as you can, and before the time in the message.
4. If you need cards again, ask again with `--wait`. You get a place in the queue.

If the owner takes the cards back, you have 60 seconds.

## Which cards

- Cards 0 to 3 are at CPU 0. Cards 4 to 7 are at CPU 1.
- `--count 2` takes any two cards. `--count 2 --same-cpu` takes two cards of one CPU.
- `--minutes 20` asks for less time. Ask only for the time and the cards that you need.
- One pair of cards always stays possible for chats. If your hold takes the last pair, the server refuses it without `--yield-to-chats`.
- With `--yield-to-chats`, you must release within 60 seconds when a chat needs the cards. Use it only if your program can stop that fast.

## Rules

- **Do not take `slotN.lock` or `gpu.lock` yourself.** The service holds these locks for you.
- **The service never stops your program.** After the end of a hold, its cards stay "still in use" until your program ends. Nobody else can use them until then.
- **Do not read the sensors of quiet cards.** A read of the power or the temperature can keep a card awake. `GET /manager/state` shows the last values and wakes nothing.
- **Do not change the power limit.** It stays at 150 W for each card.
- An old script that takes a lock file still works. The server shows its cards as "held by a script". Nobody can ask such a script for the cards, so use a hold for new work.

## If something is not clear

- `./hold.py status` shows all holds. `./hold.py status h-7f3a91` shows one hold, and your `env` line again.
- Without `--wait`, a request stays in the queue only if you run `status` with its id at least every 10 minutes.
- If `ask` stops before it prints an id, run the same command again. You get the same hold, not a second one.
- If `ask --wait` stops after it printed an id, do not ask again. Use `status` with that id.
- Exit codes of all commands: 0 is good. 1 means that the server refused or did not answer, and the message says why. 2 means wrong usage.
- `API.md` has the HTTP calls, in the section "Holds: cards for other work".
