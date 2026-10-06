# "kg" = Knowledge Graph page, on top of "g" (03f160f). The whole database as one graph: every row of the three
# material tables (flagged rows included), rebuilt when the tables change (after each cycle, every 10 minutes,
# on page view); the open page swaps the new graph in by itself. No schema change, no new secret, no model calls.
# Run in PowerShell from this folder:
#   .\push_space_update.ps1
$ErrorActionPreference = "Stop"
$space  = "https://huggingface.co/spaces/aim4composites/AutonomousAgent"
$base   = "03f160f6d834fce30bd87c5a2019c871203df629"
$target = "78f20574603a1f2348112e77ab835539f70b68b4"
$bundle = Join-Path $PSScriptRoot "space_update_20261005_kg.bundle"
$work   = Join-Path $env:TEMP ("AutonomousAgent_push_" + (Get-Date -Format "yyyyMMdd_HHmmss"))
if (-not (Test-Path $bundle)) { throw "bundle not found next to this script: $bundle" }
git --version | Out-Null
Write-Host "Cloning $space ..."
git -c core.autocrlf=false clone --quiet $space $work
Set-Location $work
$head = (git rev-parse HEAD).Trim()
if ($head -ne $base) { Write-Host "The Space is at $head, not at g (03f160f). Stop and rebase."; Set-Location $PSScriptRoot; exit 1 }
git fetch --quiet $bundle kg-20261005:refs/heads/update
git -c core.autocrlf=false merge --ff-only update
$now = (git rev-parse HEAD).Trim()
if ($now -ne $target) { throw "unexpected HEAD after fast-forward: $now" }
git log --oneline -3
Write-Host "Pushing ..."
git push origin HEAD:main
Write-Host "Done. Rebuild 3-5 min. Then open 'Knowledge Graph' in the left menu (under Database)."
Write-Host "The container log shows 'knowledge graph refresh every 10 min' and, about 20 s after boot, 'knowledge graph rebuilt in ...'."
Write-Host "Data file, always matching the database: https://aim4composites-autonomousagent.hf.space/app/static/kg/kg-data.json"
Set-Location $PSScriptRoot
