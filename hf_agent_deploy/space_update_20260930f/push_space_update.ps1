# "f" = "e" (thinking low, figure mining off, budget hold, discovery-lock fix) + the 30 Sep cost work:
# real per-model prices in Runs & Logs, thinking/vision token breakdown, text/vision model switch,
# near-duplicate gate, cost_ab.py. Replaces "e" (don't push "e" separately). Run in PowerShell from this folder:
#   .\push_space_update.ps1
$ErrorActionPreference = "Stop"
$space  = "https://huggingface.co/spaces/aim4composites/AutonomousAgent"
$bases  = @("00f9c01a13415e5c4641e97ed2533583ddbb5f15", "61e0cf5cfdfe0938252b057c848adeab8c28df00", "c473e9127eacdce25f3dc6434fa16e39cda075a2")
$target = "b52c5a0290937e1eed1f10ff26425bd2ea21bea9"
$bundle = Join-Path $PSScriptRoot "space_update_20260930f.bundle"
$work   = Join-Path $env:TEMP ("AutonomousAgent_push_" + (Get-Date -Format "yyyyMMdd_HHmmss"))
if (-not (Test-Path $bundle)) { throw "bundle not found next to this script: $bundle" }
git --version | Out-Null
Write-Host "Cloning $space ..."
git -c core.autocrlf=false clone --quiet $space $work
Set-Location $work
$head = (git rev-parse HEAD).Trim()
if ($bases -notcontains $head) { Write-Host "The Space is at $head, not at c (00f9c01), d (61e0cf5) or e (c473e91). Stop and rebase."; exit 1 }
git fetch --quiet $bundle cost-20260930:refs/heads/update
git -c core.autocrlf=false merge --ff-only update
$now = (git rev-parse HEAD).Trim()
if ($now -ne $target) { throw "unexpected HEAD after fast-forward: $now" }
git log --oneline -8
Write-Host "Pushing ..."
git push origin HEAD:main
Write-Host "Done. Rebuild 3-5 min. Boot logs 'cost defaults applied: figure_mining = False, gemini_thinking = low, min_new_pdfs_per_cycle = 25'."
Write-Host "Runs & Logs now shows real cost (gemini-3.5-flash at 1.50/9.00 per M) and $/PDF; older runs are re-priced."
Write-Host "With no Gemini credits the cycles stay on budget hold (one probe call each); add credits and they resume by themselves."
Set-Location $PSScriptRoot
