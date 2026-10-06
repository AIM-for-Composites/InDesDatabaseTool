# Push the 28 Sep 2026 "lanes" update (discovery lanes + parallel ingestion)
# to the HF Space.
# Run in PowerShell from this folder:   .\push_space_update.ps1
#
# What it does: clones the Space, checks it is still at 5caa5bd (the hotfix
# pushed earlier today, which this update was built on), fast-forwards to the
# bundled commits (27b2b6d), and pushes. Git prompts for credentials on the
# push unless the credential manager already has them:
#   username = your Hugging Face username
#   password = a write token from https://huggingface.co/settings/tokens
$ErrorActionPreference = "Stop"
$space  = "https://huggingface.co/spaces/aim4composites/AutonomousAgent"
$base   = "5caa5bdd1fe0dbe113a4dc9b05a2008d7205f0c9"
$target = "27b2b6d6198594ea1f557c534ae35103267a17db"
$bundle = Join-Path $PSScriptRoot "space_update_20260928b.bundle"
$work   = Join-Path $env:TEMP ("AutonomousAgent_push_" + (Get-Date -Format "yyyyMMdd_HHmmss"))

if (-not (Test-Path $bundle)) { throw "bundle not found next to this script: $bundle" }
git --version | Out-Null

Write-Host "Cloning $space ..."
git -c core.autocrlf=false clone --quiet $space $work
Set-Location $work
$head = (git rev-parse HEAD).Trim()
if ($head -ne $base) {
    Write-Host "The Space is at $head, not $base. Someone pushed since these commits were prepared."
    Write-Host "Stop here: rebase the update onto the new HEAD instead of pushing on top of it."
    exit 1
}

Write-Host "Fetching the prepared commits from the bundle ..."
git fetch --quiet $bundle lanes-20260928:refs/heads/update
git -c core.autocrlf=false merge --ff-only update
$now = (git rev-parse HEAD).Trim()
if ($now -ne $target) { throw "unexpected HEAD after fast-forward: $now" }
git log --oneline --graph -5

Write-Host ""
Write-Host "Pushing to the Space (credential prompt: HF username + write token) ..."
git push origin HEAD:main
Write-Host ""
Write-Host "Done. The Space rebuilds in 3-5 min: https://huggingface.co/spaces/aim4composites/AutonomousAgent"
Write-Host "Then: Run Control -> Target new PDFs per cycle = 25, Max new PDFs = 25, Semantic Scholar ticked, Save."
Write-Host "Runs & Logs should show 'query frontier: seeded 455 grid queries' at boot and per-lane counts per round."
Set-Location $PSScriptRoot
