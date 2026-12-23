# Third-party software and fonts

The Blueshift console contains, or is built from, the third-party works below. Each one stays under its own licence. Those licences allow commercial use and do not apply to the console's own code. The console's own code is part of the engine and under its Apache License 2.0 (the repository's root `LICENSE`).

## Fonts in this folder

The fonts are in `src/design/fonts/`. Each one's copyright notice and the full licence text are in the `OFL-*.txt` file beside it.

| Font           | Files                                                                            | Copyright                                    | Licence                                            | Changed                                     |
| -------------- | -------------------------------------------------------------------------------- | -------------------------------------------- | -------------------------------------------------- | ------------------------------------------- |
| Archivo        | `archivo-variable.woff2`                                                         | 2020 The Archivo Project Authors             | SIL Open Font License 1.1, `OFL-Archivo.txt`       | Latin subset; no reserved font name         |
| JetBrains Mono | `jetbrains-mono-latin-400-normal.woff2`, `jetbrains-mono-latin-600-normal.woff2` | 2020 The JetBrains Mono Project Authors      | SIL Open Font License 1.1, `OFL-JetBrainsMono.txt` | Latin subset; no reserved font name         |
| Source Serif 4 | `SourceSerif4Variable-Roman.ttf.woff2`                                           | 2014–2023 Adobe, Reserved Font Name "Source" | SIL Open Font License 1.1, `OFL-SourceSerif4.txt`  | No: Adobe's release 4.005R file, unmodified |

The OFL lets the fonts be bundled with and sold as part of software, as long as:

- every copy keeps its copyright notice and licence;
- no font is sold on its own;
- a changed font stays under the OFL;
- a changed font drops any reserved font name.

Source Serif 4 reserves the name "Source", so it must stay Adobe's unmodified file. Do not subset it, convert it or edit it under that name.

## Libraries in the built console

The build (`npm run build`) bundles these npm packages into `dist/assets/`. They are not in this folder: npm fetches them.

| Package                 | Licence |
| ----------------------- | ------- |
| `svelte`                | MIT     |
| `clsx` (used by Svelte) | MIT     |
| `uplot`                 | MIT     |

Every build writes `dist/THIRD-PARTY-NOTICES.txt`, which holds each bundled package's licence text with its copyright notice, and every font's licence. The list comes from the modules actually bundled, so a new dependency adds itself (see `thirdPartyNotices()` in `vite.config.ts`). The build fails if a bundled package has no licence file. Wherever `dist/` goes, that file has to go with it, including in the launcher binary and the Docker image.

## Tools used only to build and test

Vite, TypeScript, Svelte's compiler, ESLint, Prettier, Vitest, Playwright and axe-core run on the developer's machine. They are not shipped, so their licences place no obligation on the console. Their licence files are in `node_modules/` after `npm ci`.

<!-- Changed by khr0za. -->
