#!/usr/bin/env bash
# macOS/Linux equivalent of push_space_update.ps1. Run from this folder:
#   bash push_space_update.sh
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
space="https://huggingface.co/spaces/aim4composites/AutonomousAgent"
base="5caa5bdd1fe0dbe113a4dc9b05a2008d7205f0c9"
target="27b2b6d6198594ea1f557c534ae35103267a17db"
bundle="$here/space_update_20260928b.bundle"
work="$(mktemp -d "${TMPDIR:-/tmp}/AutonomousAgent_push_XXXXXX")"

[ -f "$bundle" ] || { echo "bundle not found: $bundle"; exit 1; }
echo "Cloning $space ..."
git clone --quiet "$space" "$work"
cd "$work"
head="$(git rev-parse HEAD)"
if [ "$head" != "$base" ]; then
  echo "The Space is at $head, not $base. Someone pushed since these commits were prepared; rebase instead of pushing on top."
  exit 1
fi
echo "Fetching the prepared commits from the bundle ..."
git fetch --quiet "$bundle" lanes-20260928:refs/heads/update
git merge --ff-only update
[ "$(git rev-parse HEAD)" = "$target" ] || { echo "unexpected HEAD after fast-forward"; exit 1; }
git log --oneline --graph -5
echo
echo "Pushing to the Space (credential prompt: HF username + write token) ..."
git push origin HEAD:main
echo
echo "Done. The Space rebuilds in 3-5 min. Then Run Control: Target new PDFs per cycle = 25, Max new PDFs = 25, Semantic Scholar ticked, Save."
