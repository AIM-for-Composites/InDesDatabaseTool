#!/usr/bin/env bash
# macOS/Linux equivalent of push_space_update.ps1. Run from this folder:
#   bash push_space_update.sh
# Git prompts for credentials on push: username = your HF username,
# password = a FRESH write token from https://huggingface.co/settings/tokens.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
space="https://huggingface.co/spaces/aim4composites/AutonomousAgent"
base="73849a1224a3bdbd3c97573809d110b13a67f6ab"
target="94bae56c7df591853e7d951e745cab235c3a3941"
bundle="$here/space_update_20260922.bundle"
work="$(mktemp -d "${TMPDIR:-/tmp}/AutonomousAgent_push_XXXXXX")"

[ -f "$bundle" ] || { echo "bundle not found: $bundle"; exit 1; }
echo "Cloning $space ..."
git clone --quiet "$space" "$work"
cd "$work"
head="$(git rev-parse HEAD)"
if [ "$head" != "$base" ]; then
  echo "The Space is at $head, not $base. Someone pushed since these commits were prepared (the Sep 17 bundle?); stop and merge instead of pushing."
  exit 1
fi
echo "Fetching the prepared commits from the bundle ..."
git fetch --quiet "$bundle" sprint-a-20260922:refs/heads/update
git merge --ff-only update
[ "$(git rev-parse HEAD)" = "$target" ] || { echo "unexpected HEAD after fast-forward"; exit 1; }
git log --oneline -9
echo
echo "Pushing to the Space (credential prompt: HF username + write token) ..."
git push origin HEAD:main
echo
echo "Done. The Space rebuilds in 3-5 min; then check Runs & Logs for the boot 'schema migration' event."
