# Push the 28 Sep 2026 lanes + candidate-queue update to the HF Space.
# Run in PowerShell from this folder:   .\push_space_update.ps1
#
# Clones the Space, checks it is at 5caa5bd (this morning's hotfix) or at
# 27b2b6d (if you pushed the earlier "b" bundle), fast-forwards to 00f9c01
# and pushes. Credentials: HF username + a write token (the credential
# manager may already have them).
$ErrorActionPreference = "Stop"
$space  = "https://huggingface.co/spaces/aim4composites/AutonomousAgent"
$bases  = @("5caa5bdd1fe0dbe113a4dc9b05a2008d7205f0c9", "27b2b6d6198594ea1f557c534ae35103267a17db")
$target = "00f9c01a13415e5c4641e97ed2533583ddbb5f15"
$bundle = Join-Path $PSScriptRoot "space_update_20260928c.bundle"
$work   = Join-Path $env:TEMP ("AutonomousAgent_push_" + (Get-Date -Format "yyyyMMdd_HHmmss"))

if (-not (Test-Path $bundle)) { throw "bundle not found next to this script: $bundle" }
git --version | Out-Null

Write-Host "Cloning $space ..."
git -c core.autocrlf=false clone --quiet $space $work
Set-Location $work
$head = (git rev-parse HEAD).Trim()
if ($bases -notcontains $head) {
    Write-Host "The Space is at $head, not at 5caa5bd or 27b2b6d. Someone pushed since these commits were prepared."
    Write-Host "Stop here: rebase the update onto the new HEAD instead of pushing on top of it."
    exit 1
}

Write-Host "Fetching the prepared commits from the bundle ..."
git fetch --quiet $bundle queue-20260928:refs/heads/update
git -c core.autocrlf=false merge --ff-only update
$now = (git rev-parse HEAD).Trim()
if ($now -ne $target) { throw "unexpected HEAD after fast-forward: $now" }
git log --oneline --graph -7

Write-Host ""
Write-Host "Pushing to the Space (credential prompt: HF username + write token) ..."
git push origin HEAD:main
Write-Host ""
Write-Host "Done. The Space rebuilds in 3-5 min: https://huggingface.co/spaces/aim4composites/AutonomousAgent"
Write-Host "At boot the empty queue triggers a discovery pass (Runs & Logs: a 'discovery' run), then the"
Write-Host "cycles drain it. One Run Control visit afterwards: Target new PDFs per cycle = 25, Max new PDFs = 25, Semantic Scholar ticked, Save."
Set-Location $PSScriptRoot
