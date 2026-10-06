# One-commit follow-up to update "c": clear the discovery lock at boot.
# Run in PowerShell from this folder:   .\push_space_update.ps1
$ErrorActionPreference = "Stop"
$space  = "https://huggingface.co/spaces/aim4composites/AutonomousAgent"
$base   = "00f9c01a13415e5c4641e97ed2533583ddbb5f15"
$target = "61e0cf5cfdfe0938252b057c848adeab8c28df00"
$bundle = Join-Path $PSScriptRoot "space_update_20260928d.bundle"
$work   = Join-Path $env:TEMP ("AutonomousAgent_push_" + (Get-Date -Format "yyyyMMdd_HHmmss"))
if (-not (Test-Path $bundle)) { throw "bundle not found next to this script: $bundle" }
git --version | Out-Null
Write-Host "Cloning $space ..."
git -c core.autocrlf=false clone --quiet $space $work
Set-Location $work
$head = (git rev-parse HEAD).Trim()
if ($head -ne $base) { Write-Host "The Space is at $head, not $base (update c). Stop and rebase."; exit 1 }
git fetch --quiet $bundle queue-20260928:refs/heads/update
git -c core.autocrlf=false merge --ff-only update
$now = (git rev-parse HEAD).Trim()
if ($now -ne $target) { throw "unexpected HEAD after fast-forward: $now" }
git log --oneline -3
Write-Host "Pushing ..."
git push origin HEAD:main
Write-Host "Done. Rebuild 3-5 min; the boot clears the stale discovery lock and starts the first discovery pass."
Set-Location $PSScriptRoot
