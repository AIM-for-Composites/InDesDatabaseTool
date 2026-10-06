# Push the 2026-09-17 "more papers" update to the AutonomousAgent Space.
#   1. clones the Space, 2. verifies it is still at 73849a1 (the Sep 15
#   keep-running commit), 3. fast-forwards main to the bundled commit,
#   4. pushes (git prompts for your HF username + access token).
# Run from the folder that holds space_update_20260917.bundle:
#   powershell -ExecutionPolicy Bypass -File .\push_space_update.ps1
$ErrorActionPreference = "Stop"
$Base = "73849a1224a3bdbd3c97573809d110b13a67f6ab"
$Bundle = Join-Path $PSScriptRoot "space_update_20260917.bundle"
if (-not (Test-Path $Bundle)) { throw "bundle not found next to this script: $Bundle" }
$Work = Join-Path $env:TEMP ("aim_space_" + [guid]::NewGuid().ToString("N").Substring(0, 8))
New-Item -ItemType Directory -Path $Work | Out-Null
Write-Host "cloning into $Work"
git clone --quiet https://huggingface.co/spaces/aim4composites/AutonomousAgent (Join-Path $Work "AutonomousAgent")
Set-Location (Join-Path $Work "AutonomousAgent")
$Head = (git rev-parse HEAD).Trim()
if ($Head -ne $Base) {
  Write-Host "Space HEAD is $Head, expected $Base (73849a1). Someone pushed since Sep 15 -"
  Write-Host "rebase the patch (agent_space_more_papers.patch) instead of fast-forwarding."
  exit 2
}
git fetch --quiet $Bundle "more-papers-20260917:more-papers-20260917"
git merge --ff-only more-papers-20260917
Write-Host "--- about to push:"
git log --oneline "$Base..HEAD"
Write-Host "--- pushing (enter HF username and a WRITE access token when asked)"
git push origin main
Write-Host "done - watch the Space build at https://huggingface.co/spaces/aim4composites/AutonomousAgent"
