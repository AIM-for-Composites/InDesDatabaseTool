# "kg2" = second Knowledge Graph update, on top of "kg" (78f2057). Adds to the graph: every figure with its
# picture, the review queue marked on each value (with the flag reason) and a switch All / Verified / Review queue,
# and for every value the page and quoted sentence it was found in, the date added, model and prompt.
# Also updates cost_ab.py to prompt 2.1. No schema change, no new secret, no model calls.
# Run in PowerShell from this folder:
#   .\push_space_update.ps1
$ErrorActionPreference = "Stop"
$space  = "https://huggingface.co/spaces/aim4composites/AutonomousAgent"
$base   = "78f20574603a1f2348112e77ab835539f70b68b4"
$target = "3d349536d7ed574086733abaa73ac497da07d18b"
$bundle = Join-Path $PSScriptRoot "space_update_20261005_kg2.bundle"
$work   = Join-Path $env:TEMP ("AutonomousAgent_push_" + (Get-Date -Format "yyyyMMdd_HHmmss"))
if (-not (Test-Path $bundle)) { throw "bundle not found next to this script: $bundle" }
git --version | Out-Null
Write-Host "Cloning $space ..."
git -c core.autocrlf=false clone --quiet $space $work
Set-Location $work
$head = (git rev-parse HEAD).Trim()
if ($head -ne $base) { Write-Host "The Space is at $head, not at kg (78f2057). Stop and rebase."; Set-Location $PSScriptRoot; exit 1 }
git fetch --quiet $bundle kg2-20261005:refs/heads/update
git -c core.autocrlf=false merge --ff-only update
$now = (git rev-parse HEAD).Trim()
if ($now -ne $target) { throw "unexpected HEAD after fast-forward: $now" }
git log --oneline -3
Write-Host "Pushing ..."
git push origin HEAD:main
Write-Host "Done. Rebuild 3-5 min. Then open 'Knowledge Graph': the switch All values / Verified / Review queue is at the top right of the graph,"
Write-Host "'Figures' is a new filter under Find, and the arrow at the start of a value row opens where it was found."
Write-Host "Figure pictures are copied from the database in the background after each restart; give them a few minutes."
Set-Location $PSScriptRoot
