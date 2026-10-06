# Push the 28 Sep 2026 hotfix (frontier rotation on dry cycles + orphan
# re-queue) to the HF Space.
# Run in PowerShell from this folder:   .\push_space_update.ps1
#
# What it does: clones the Space, checks it is still at 94bae56 (the 22 Sep
# Sprint A commit the hotfix was built on), fast-forwards to the bundled
# commit 5caa5bd, and pushes. Git will prompt for credentials on the push:
#   username = your Hugging Face username
#   password = a FRESH write token from https://huggingface.co/settings/tokens
#              (role: Write; fine-grained tokens need write access to the
#              aim4composites org's Spaces).
# No secrets or variables need to change for this update (DEPLOY_20260928.md).
$ErrorActionPreference = "Stop"
$space  = "https://huggingface.co/spaces/aim4composites/AutonomousAgent"
$base   = "94bae56c7df591853e7d951e745cab235c3a3941"
$target = "5caa5bdd1fe0dbe113a4dc9b05a2008d7205f0c9"
$bundle = Join-Path $PSScriptRoot "space_update_20260928.bundle"
$work   = Join-Path $env:TEMP ("AutonomousAgent_push_" + (Get-Date -Format "yyyyMMdd_HHmmss"))

if (-not (Test-Path $bundle)) { throw "bundle not found next to this script: $bundle" }
git --version | Out-Null

Write-Host "Cloning $space ..."
git -c core.autocrlf=false clone --quiet $space $work
Set-Location $work
$head = (git rev-parse HEAD).Trim()
if ($head -ne $base) {
    Write-Host "The Space is at $head, not $base. Someone pushed since this commit was prepared."
    Write-Host "Stop here: rebase the hotfix onto the new HEAD instead of pushing on top of it."
    exit 1
}

Write-Host "Fetching the prepared commit from the bundle ..."
git fetch --quiet $bundle hotfix-20260928:refs/heads/update
git -c core.autocrlf=false merge --ff-only update
$now = (git rev-parse HEAD).Trim()
if ($now -ne $target) { throw "unexpected HEAD after fast-forward: $now" }
git log --oneline -3

Write-Host ""
Write-Host "Pushing to the Space (credential prompt: HF username + write token) ..."
git push origin HEAD:main
Write-Host ""
Write-Host "Done. The Space rebuilds in 3-5 min: https://huggingface.co/spaces/aim4composites/AutonomousAgent"
Write-Host "Then open Runs & Logs: the boot should log 'boot repair: re-queued N download(s) ...' and the"
Write-Host "next cycles' Candidates / Skipped / URL seen columns should stop being identical."
Set-Location $PSScriptRoot
