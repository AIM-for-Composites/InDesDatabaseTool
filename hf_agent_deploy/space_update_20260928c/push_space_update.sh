#!/usr/bin/env bash
# macOS/Linux equivalent of push_space_update.ps1. Run from this folder:
#   bash push_space_update.sh
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
space="https://huggingface.co/spaces/aim4composites/AutonomousAgent"
target="00f9c01a13415e5c4641e97ed2533583ddbb5f15"
bundle="$here/space_update_20260928c.bundle"
work="$(mktemp -d "${TMPDIR:-/tmp}/AutonomousAgent_push_XXXXXX")"

[ -f "$bundle" ] || { echo "bundle not found: $bundle"; exit 1; }
echo "Cloning $space ..."
git clone --quiet "$space" "$work"
cd "$work"
head="$(git rev-parse HEAD)"
case "$head" in
  5caa5bdd1fe0dbe113a4dc9b05a2008d7205f0c9|27b2b6d6198594ea1f557c534ae35103267a17db) ;;
  *) echo "The Space is at $head, not at 5caa5bd or 27b2b6d; rebase instead of pushing on top."; exit 1 ;;
esac
echo "Fetching the prepared commits from the bundle ..."
git fetch --quiet "$bundle" queue-20260928:refs/heads/update
git merge --ff-only update
[ "$(git rev-parse HEAD)" = "$target" ] || { echo "unexpected HEAD after fast-forward"; exit 1; }
git log --oneline --graph -7
echo
echo "Pushing to the Space (credential prompt: HF username + write token) ..."
git push origin HEAD:main
echo
echo "Done. The Space rebuilds in 3-5 min; the empty queue triggers a discovery pass at boot."
echo "Then Run Control: Target new PDFs per cycle = 25, Max new PDFs = 25, Semantic Scholar ticked, Save."
