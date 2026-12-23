# Versions and releases

## Version numbers

Releases are numbered `X.Y.Z` (semantic versioning) and tagged `vX.Y.Z` in git. While `X` is 0:

- `Y` moves for a new model family or feature, and for any change you must act on: a setting renamed or removed, a
  change to the HTTP API, to the presets' format or to a baked checkpoint's format.
- `Z` moves for fixes and speed-ups that change nothing you rely on.

The git tag is the only place a version is written. A build reads it with `git describe`, and the server reports it
in `GET /version` and as `build` in `GET /v1/models`:

| Build | Reports |
| :--- | :--- |
| a release | `v0.2.0` |
| five commits past a release | `v0.2.0-5-gabc1234` (`abc1234`: the commit) |
| with uncommitted changes | `...-dirty` |
| a Docker build without `XEN_BUILD_REV` (`scripts/docker.sh build` sets it) | `unknown` |

## Running a release

A release is its tag and its page on GitHub (Releases), with the text of what it brings. There is no prebuilt image:
check out the tag and build, on the host or with Docker:

```bash
git fetch --tags && git checkout v0.2.0
scripts/build-console.sh             # the host: the console and the server
scripts/docker.sh build              # or the image (it reports v0.2.0)
```

## Making a release (maintainers)

1. Run the gates on the release commit (`scripts/test.sh` with the cards free: host and GPU). Nothing runs them after
   the tag: GitHub's machines have no Arc cards.
2. Merge it to `main` and push.
3. Write the release's text to a file (Markdown: a line on what the release is, then a few points in plain words,
   with commit hashes where they help), then tag and push:

   ```bash
   git tag -a v0.2.0 --cleanup=verbatim -F notes.md
   git push origin v0.2.0
   ```

   `--cleanup=verbatim` keeps the text as written (without it git drops the lines that start with `#`, the Markdown
   headings).
4. The tag starts `.github/workflows/release.yml`: it checks the tag (`vX.Y.Z`, annotated with a message, on `main`
   or a `release/*` branch) and publishes the GitHub Release with the tag's message as its text, marked latest when it
   is the highest version. It builds nothing and takes about a minute; follow it under the Actions tab.

A fix to an older version goes on a branch from its tag and is released from there:

```bash
git switch -c release/0.2 v0.2.0
# commit the fix, git push -u origin release/0.2
git tag -a v0.2.1 --cleanup=verbatim -F notes.md && git push origin v0.2.1   # stays below the newer release
```

If the workflow refuses the tag, nothing is published: delete it (`git push origin :refs/tags/vX.Y.Z && git tag -d
vX.Y.Z`), fix what it names, and tag again. A published tag is never moved.

<!-- Changed by khr0za. -->
