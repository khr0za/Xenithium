# Blueshift console

The engine's endpoints are described in `docs/engine-endpoints.md`.

| Command                                        | What it does                                                                   |
| ---------------------------------------------- | ------------------------------------------------------------------------------ |
| `npm ci`                                       | installs (Node 20.19 or later to build, 22.18 or later for tests and the fake) |
| `npm run dev`                                  | the app on the fake backend; `XEN_FAKE_SCENARIO=stopped` picks a scenario      |
| `XEN_CONSOLE_URL=http://host:port npm run dev` | the app on a real console backend                                              |
| `npm run build`                                | `dist/`                                                                        |
| `npm run check`, `npm run lint`                | types; ESLint and Prettier                                                     |
| `npm test`                                     | unit tests                                                                     |
| `npm run e2e`                                  | Playwright on `dist/` and the fake (build first)                               |
| `npm run shots`                                | screenshots of every screen, written to `test-results/shots/`                  |

Scenarios of the fake: `serving`, `reference`, `stopped`, `loading`, `card-timeout`, `no-floor`, `minimal`, `empty`, `over-budget`, `locked` (the token is `open-sesame`), `lan-open`, `env-token`. The fake keeps everything in memory: it is gone when the fake stops.

- `src/design/`: `tokens.json` is the kit's. `tokens.extra.json` holds colours the reference screens use beyond it. `npm run tokens` writes `tokens.css` and `tokens.gen.ts` from both.
- `src/lib/logic/`: everything that decides or words something, free of components and unit tested.
- `src/lib/state/app.svelte.ts`: the shared state, fed by both event streams.
- `test/`: the fake, the recordings and the tests. Never part of a build.
- Licences: the console is part of the engine and under its Apache License 2.0 (the repository's root `LICENSE`). `THIRD-PARTY-NOTICES.md` lists the fonts and libraries and what their licences require. Every build writes `dist/THIRD-PARTY-NOTICES.txt` with the full texts; ship it with every copy of `dist/`. Never subset or convert Source Serif 4: it reserves the name "Source".

<!-- Changed by khr0za. -->
