#!/usr/bin/env bash
# Push the 2026-09-17 "more papers" update to the AutonomousAgent Space.
#   1. clones the Space, 2. verifies it is still at 73849a1 (the Sep 15
#   keep-running commit), 3. fast-forwards main to the bundled commit,
#   4. pushes (git prompts for your HF username + access token).
# Run from the folder that holds space_update_20260917.bundle.
set -euo pipefail
BASE=73849a1224a3bdbd3c97573809d110b13a67f6ab
BUNDLE="$(cd "$(dirname "$0")" && pwd)/space_update_20260917.bundle"
[ -f "$BUNDLE" ] || { echo "bundle not found next to this script: $BUNDLE"; exit 1; }
WORK="$(mktemp -d)"
echo "cloning into $WORK"
git clone --quiet https://huggingface.co/spaces/aim4composites/AutonomousAgent "$WORK/AutonomousAgent"
cd "$WORK/AutonomousAgent"
HEAD=$(git rev-parse HEAD)
if [ "$HEAD" != "$BASE" ]; then
  echo "Space HEAD is $HEAD, expected $BASE (73849a1). Someone pushed since Sep 15 —"
  echo "rebase the patch (agent_space_more_papers.patch) instead of fast-forwarding."
  exit 2
fi
git fetch --quiet "$BUNDLE" more-papers-20260917:more-papers-20260917
git merge --ff-only more-papers-20260917
echo "--- about to push:"
git log --oneline "$BASE"..HEAD
echo "--- pushing (enter HF username and a WRITE access token when asked)"
git push origin main
echo "done — watch the Space build at https://huggingface.co/spaces/aim4composites/AutonomousAgent"
