#!/usr/bin/env bash
# Changed by khr0za.
# Download a Hugging Face model repository into the models folder, ready to serve.
#
#   scripts/download-model.sh <huggingface-repo> [local-name]
#
# Writes the whole repository into <models folder>/<local-name> (the repo's own name when the
# second argument is omitted). The folder is $MODELS_DIR, else the launcher's $XEN_MODELS_DIR when
# it is exported, else ~/models. Uses `hf` (huggingface_hub) when it is on PATH, then
# `huggingface-cli`, then a shallow `git clone` — which needs git-lfs for a repository that keeps
# its weights in git-LFS, as nearly every checkpoint does. A gated repo needs HF_TOKEN set first.
#
# What the folder must contain to be a usable checkpoint is documented in docs/models.md; the
# Hugging Face repository for every checkpoint and drafter Blueshift is tested with is in the
# README's "Supported models" table. Point the server (or a per-model settings file) at the
# folder it creates:  XEN_MODEL=~/models/<local-name>.
set -euo pipefail
cd "$(dirname "$0")/.."

# What the first bytes of a git-LFS pointer file are: what a weight looks like when its LFS
# content was never fetched.
readonly kLfsPointer='version https://git-lfs.github.com/spec/v1'

usage() {
  echo "usage: $(basename "$0") <huggingface-repo> [local-name]" >&2
  echo "       e.g. $(basename "$0") Intel/Qwen3.8-Flash-Next-W4A16-AutoRound qwen38-w4a16" >&2
  exit 1
}

# The files under $1 whose content is a git-LFS pointer instead of the file itself: the prefix
# says what a file is without reading the weights behind it.
lfs_pointers() {
  local f
  while IFS= read -r f; do
    if head -c "${#kLfsPointer}" "$f" 2>/dev/null | grep -qF "$kLfsPointer"; then printf '%s\n' "$f"; fi
  done < <(find "$1" -maxdepth 1 -type f 2>/dev/null)
  return 0  # a folder without pointers is the normal case, not a failure for the caller
}

[[ $# -ge 1 ]] || usage
repo=$1
# a bare name, or org/name
name=${repo##*/}
local_name=${2:-$name}

# Both come from the command line. An HF repo id is `org/name` of alphanumerics and `. _ -`;
# a local name is a single folder (no path separators, so it cannot escape the models dir).
# Reject anything else before it reaches a path or a URL.
if [[ ! $repo =~ ^[A-Za-z0-9._-]+(/[A-Za-z0-9._-]+)?$ ]]; then
  echo "download-model: not a Hugging Face repo id (org/name): $repo" >&2
  exit 1
fi
if [[ ! $local_name =~ ^[A-Za-z0-9._-]+$ ]]; then
  echo "download-model: local-name must be a single folder name (no / or ..): $local_name" >&2
  exit 1
fi

# One folder for the checkpoints: this script's MODELS_DIR, else the launcher's XEN_MODELS_DIR
# (only when exported: the settings file is the launcher's to read), else ~/models. The script ran
# the `cd` above, so a relative path would land inside the repository — refuse it instead.
models_dir=${MODELS_DIR:-${XEN_MODELS_DIR:-$HOME/models}}
models_dir=${models_dir/#\~/$HOME}  # a settings file writes the folder with a ~
if [[ $models_dir != /* ]]; then
  echo "download-model: the models folder must be an absolute path or start with ~: $models_dir" >&2
  exit 1
fi
dest=$models_dir/$local_name
if [[ -e $dest && -n "$(ls -A "$dest" 2>/dev/null)" ]]; then
  echo "download-model: $dest already has files; not re-downloading (remove it first to replace)" >&2
  exit 1
fi
mkdir -p "$dest"

echo "download-model: $repo -> $dest"
if command -v hf >/dev/null 2>&1; then
  hf download "$repo" --local-dir "$dest"
elif command -v huggingface-cli >/dev/null 2>&1; then
  huggingface-cli download "$repo" --local-dir "$dest"
else
  echo 'download-model: neither hf nor huggingface-cli found; using git clone'
  # a public repo; a gated one will refuse without a token in the URL / a credential helper
  git clone --depth 1 "https://huggingface.co/$repo" "$dest"
  # The weights of a checkpoint are git-LFS files. With git-lfs installed the clone already
  # smudged them; pull anyway, because a clone made before git-lfs was configured leaves pointers.
  if git lfs version >/dev/null 2>&1; then git -C "$dest" lfs pull; fi
  pointers=$(lfs_pointers "$dest")
  if [[ -n $pointers ]]; then
    # Without git-lfs the clone leaves a 130-byte pointer where every weight is: the folder looks
    # complete and the server fails on it later. Refuse, and leave .git so the pull can be finished.
    echo "download-model: $dest holds git-LFS pointer files instead of the weights:" >&2
    while IFS= read -r f; do echo "  $f" >&2; done <<<"$pointers"
    echo "download-model: install git-lfs and run  git -C \"$dest\" lfs pull , or install" >&2
    echo "                huggingface_hub for the hf command and download again" >&2
    exit 1
  fi
  # git clone leaves a .git; the checkpoint is the working tree, drop it
  rm -rf "$dest/.git"
fi

# what a checkpoint needs (docs/models.md); warn if the essentials are missing
for f in config.json tokenizer.json; do
  [[ -f $dest/$f ]] || echo "download-model: warning: $dest/$f not found (a checkpoint needs config.json and tokenizer.json)" >&2
done
shards=$(find "$dest" -maxdepth 1 -name '*.safetensors' 2>/dev/null | wc -l | tr -d ' ')
[[ $shards -gt 0 ]] || echo "download-model: warning: no .safetensors files in $dest" >&2

echo "download-model: done. Serve it with:  XEN_MODEL=$dest   (or --model $dest)"
