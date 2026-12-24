#!/usr/bin/env bash
# publish.sh MESSAGE_FILE [--commit | --push]: brings the files of this branch to the public repo https://github.com/khr0za/blueshift, as one commit.
#
# This branch and khr0za/Xenithium have the same files as the public repo, but not the same history. The public history has the
# commits of Xenithium with their authors, then our work as khr0za with the noreply address. Never merge a branch of khr0za/Xenithium into it.
# This script is the only file that stays out of the public repo.
#
#   1. Commit your work here. README.md: a new speed or KLD needs its build, date and settings in "How we measured".
#   2. Each file of another author that you change needs the comment "Changed by khr0za." NOTICE names each source of copied code.
#   3. If commits of another author are new here (an update of Xenithium), put them on the public main in a worktree of its own with
#      `git cherry-pick -x -X theirs`, so that the authors stay. BASE=<the last of these commits> puts our commit on top of them.
#   4. scripts/publish.sh MESSAGE_FILE           shows the files and checks them. It pushes nothing.
#   5. scripts/publish.sh MESSAGE_FILE --commit  checks, then makes the commit and prints its id, for a test of a clean clone before the push.
#   6. scripts/publish.sh MESSAGE_FILE --push    checks, then pushes. HITS_OK=1 permits hits that you read and found harmless.
#
# The check reads the new lines, the file names and the message. Its patterns hold private names, so they are in the private repo
# khr0za/blueshift-draft: private-patterns.txt, one Perl pattern on each line. Add a pattern there when a new private name comes up.
set -euo pipefail; export LC_ALL=C.UTF-8
cd "$(dirname "$(readlink -f "$0")")/.."
msg=$(readlink -f "$1"); repo=git@github.com:khr0za/blueshift.git; self=scripts/publish.sh
[ -z "$(git status --porcelain)" ] || { echo "commit your work first"; exit 1; }
tmp=$(mktemp -d); trap 'rm -rf "$tmp"' EXIT
gh api repos/khr0za/blueshift-draft/contents/private-patterns.txt -H 'Accept: application/vnd.github.raw' > "$tmp/patterns"
[ -s "$tmp/patterns" ] || { echo "no patterns"; exit 1; }
git fetch -q "$repo" main; old=$(git rev-parse FETCH_HEAD)
base=${BASE:-$old}; git merge-base --is-ancestor "$old" "$base" || { echo "BASE is not on top of the public main"; exit 1; }

export GIT_INDEX_FILE=$tmp/index; git read-tree HEAD; git rm -q --cached "$self"; tree=$(git write-tree); unset GIT_INDEX_FILE
git diff --stat --no-renames "$old" "$tree" | tail -40
[ "$(git rev-parse "$old^{tree}")" != "$tree" ] || { echo "the public repo has these files already"; exit 0; }

bad=0
{ git diff --no-renames -U0 "$old" "$tree" | grep -a '^+' || true; { cat "$msg"; git log --format='%an %ae %cn %ce %B' "$old..$base"; } | sed 's/^/message: /'; } > "$tmp/new"
while IFS= read -r p; do [ -z "$p" ] || grep -a -n -i -P -- "$p" "$tmp/new" | cut -c1-200 || true; done < "$tmp/patterns" | sort -u > "$tmp/hits"
[ ! -s "$tmp/hits" ] || { echo "PRIVATE VALUE?"; cat "$tmp/hits"; [ -n "${HITS_OK:-}" ] || bad=1; }

# a file that another author wrote or changed, and that we changed too, needs the notice
touched() { git log --perl-regexp --author="$1" --no-renames --name-only --format= "$base" | sort -u; }
touched '^(?!khr0za <)' > "$tmp/theirs"
{ touched '^khr0za <'; git diff --name-only --no-renames "$base" "$tree"; } | sort -u | comm -12 - "$tmp/theirs" | while IFS= read -r f; do
  git cat-file -e "$tree:$f" 2>/dev/null || continue  # deleted
  git show "$tree:$f" > "$tmp/f"; grep -q -I . "$tmp/f" || continue  # a binary file
  case $f in dashboard/console/src/design/tokens.json|tests/data/settings_catalog.json) continue;; esac  # NOTICE names these two
  grep -a -q 'Changed by khr0za' "$tmp/f" || echo "NO NOTICE: $f"
done > "$tmp/notice"
[ ! -s "$tmp/notice" ] || { cat "$tmp/notice"; bad=1; }
[ $bad = 0 ] || { echo "nothing pushed"; exit 1; }

[ -n "${2:-}" ] || { echo "checks passed, nothing pushed"; exit 0; }
export GIT_AUTHOR_NAME=khr0za GIT_AUTHOR_EMAIL=36711461+khr0za@users.noreply.github.com
export GIT_COMMITTER_NAME=$GIT_AUTHOR_NAME GIT_COMMITTER_EMAIL=$GIT_AUTHOR_EMAIL
new=$(git commit-tree "$tree" -p "$base" -F "$msg")
[ "$2" = --push ] || { echo "not pushed: $new"; exit 0; }
git push -q "$repo" "$new:refs/heads/main"; echo "pushed $new"
