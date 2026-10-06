# "h" = keep the page text of every PDF (agent_doc_text), 50 PDFs every 30 min (2,400/day ceiling) with an in-cycle
# time budget, catch-up cycles, an optional daily Gemini budget, discovery every 6 h (60 x 200, 50 topic pages of 200,
# low-water 500, 90-min gap), keyed lanes with a live check, and the duplicate check on the partial dedup index.
# Built on top of kg2 (3d34953, live since 5 Oct). Tables and columns are added at boot; no schema step by hand.
# Autonomy is never switched by the update: leave it OFF until the model and a daily budget are chosen (DEPLOY doc).
# Run in PowerShell from this folder:
#   .\push_space_update.ps1
$ErrorActionPreference = "Stop"
$space  = "https://huggingface.co/spaces/aim4composites/AutonomousAgent"
$base   = "3d349536d7ed574086733abaa73ac497da07d18b"
$target = "0bc6a01775268f83ca980dafc14260a6cf578964"
$bundle = Join-Path $PSScriptRoot "space_update_20261005_h.bundle"
$work   = Join-Path $env:TEMP ("AutonomousAgent_push_" + (Get-Date -Format "yyyyMMdd_HHmmss"))
if (-not (Test-Path $bundle)) { throw "bundle not found next to this script: $bundle" }
git --version | Out-Null
Write-Host "Cloning $space ..."
git -c core.autocrlf=false clone --quiet $space $work
Set-Location $work
$head = (git rev-parse HEAD).Trim()
if ($head -ne $base) { Write-Host "The Space is at $head, not at kg2 (3d34953). Stop and rebase."; Set-Location $PSScriptRoot; exit 1 }
git fetch --quiet $bundle h-20261005:refs/heads/update
git -c core.autocrlf=false merge --ff-only update
$now = (git rev-parse HEAD).Trim()
if ($now -ne $target) { throw "unexpected HEAD after fast-forward: $now" }
git log --oneline -14
Write-Host "Pushing ..."
git push origin HEAD:main
Write-Host "Done. Rebuild 3-5 min. Autonomy stays as it was - keep it OFF for now."
Write-Host "Then Runs & Logs, events not tied to a cycle (Level = warn shows them): 'throughput defaults (h) applied: ...',"
Write-Host "'discovery defaults (h) applied: ...', 'page text: kept from now on ...' and, with a key set, 'lane check (boot): ...'."
Write-Host "Next: Run Control -> Gemini cost -> set the daily budget and the model, then one cycle and one discovery pass by hand."
Set-Location $PSScriptRoot
