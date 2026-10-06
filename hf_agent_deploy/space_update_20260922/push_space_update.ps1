# Push the 22 Sep 2026 Sprint A commits to the HF Space.
# Run in PowerShell from this folder:   .\push_space_update.ps1
#
# What it does: clones the Space, checks it is still at 73849a1 (the base the
# commits were built on), fast-forwards to the bundled commits, and pushes.
# Git will prompt for credentials on the push:
#   username = your Hugging Face username
#   password = a FRESH write token from https://huggingface.co/settings/tokens
#              (role: Write; fine-grained tokens need write access to the
#              aim4composites org's Spaces).
# Before pushing, add the Space secret OPENALEX_API_KEY (see DEPLOY_20260922.md).
$ErrorActionPreference = "Stop"
$space  = "https://huggingface.co/spaces/aim4composites/AutonomousAgent"
$base   = "73849a1224a3bdbd3c97573809d110b13a67f6ab"
$target = "94bae56c7df591853e7d951e745cab235c3a3941"
$bundle = Join-Path $PSScriptRoot "space_update_20260922.bundle"
$work   = Join-Path $env:TEMP ("AutonomousAgent_push_" + (Get-Date -Format "yyyyMMdd_HHmmss"))

if (-not (Test-Path $bundle)) { throw "bundle not found next to this script: $bundle" }
git --version | Out-Null

Write-Host "Cloning $space ..."
git -c core.autocrlf=false clone --quiet $space $work
Set-Location $work
$head = (git rev-parse HEAD).Trim()
if ($head -ne $base) {
    Write-Host "The Space is at $head, not $base. Someone pushed since these commits were prepared (the Sep 17 bundle?)."
    Write-Host "Stop here: the two updates must be merged, not pushed on top of each other."
    exit 1
}

Write-Host "Fetching the prepared commits from the bundle ..."
git fetch --quiet $bundle sprint-a-20260922:refs/heads/update
git -c core.autocrlf=false merge --ff-only update
$now = (git rev-parse HEAD).Trim()
if ($now -ne $target) { throw "unexpected HEAD after fast-forward: $now" }
git log --oneline -9

Write-Host ""
Write-Host "Pushing to the Space (credential prompt: HF username + write token) ..."
git push origin HEAD:main
Write-Host ""
Write-Host "Done. The Space rebuilds in 3-5 min: https://huggingface.co/spaces/aim4composites/AutonomousAgent"
Write-Host "Then open Runs & Logs: the boot should log 'schema migration: added Polymers: origin, figure_id, figure_ref, ...'."
Set-Location $PSScriptRoot
