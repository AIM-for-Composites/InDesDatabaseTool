# "g" = process type + process conditions on every property row (prompt 2.1), on top of "f" (b52c5a0).
# New columns process_type / process_name / process_conditions / process_quote / process_page / process_status
# are added by the boot migration; Database, Review Queue and Dashboard show them. Run in PowerShell from this folder:
#   .\push_space_update.ps1
$ErrorActionPreference = "Stop"
$space  = "https://huggingface.co/spaces/aim4composites/AutonomousAgent"
$base   = "b52c5a0290937e1eed1f10ff26425bd2ea21bea9"
$target = "03f160f6d834fce30bd87c5a2019c871203df629"
$bundle = Join-Path $PSScriptRoot "space_update_20261001g.bundle"
$work   = Join-Path $env:TEMP ("AutonomousAgent_push_" + (Get-Date -Format "yyyyMMdd_HHmmss"))
if (-not (Test-Path $bundle)) { throw "bundle not found next to this script: $bundle" }
git --version | Out-Null
Write-Host "Cloning $space ..."
git -c core.autocrlf=false clone --quiet $space $work
Set-Location $work
$head = (git rev-parse HEAD).Trim()
if ($head -ne $base) { Write-Host "The Space is at $head, not at f (b52c5a0). Stop and rebase."; Set-Location $PSScriptRoot; exit 1 }
git fetch --quiet $bundle process-20261001:refs/heads/update
git -c core.autocrlf=false merge --ff-only update
$now = (git rev-parse HEAD).Trim()
if ($now -ne $target) { throw "unexpected HEAD after fast-forward: $now" }
git log --oneline -3
Write-Host "Pushing ..."
git push origin HEAD:main
Write-Host "Done. Rebuild 3-5 min. The boot event log shows 'schema migration: added ... process_type, process_name, ...' once."
Write-Host "New rows are stamped prompt_version 2.1 and carry the processing route; rows stored before keep an empty route."
Write-Host "Check after the first cycle with credits: Dashboard 'Processing routes' card, Database 'Process' column."
Set-Location $PSScriptRoot
