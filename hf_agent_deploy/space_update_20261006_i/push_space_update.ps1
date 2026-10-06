# Update "h" + "i" in one push (the fix plan of 6 Oct 2026: "build on top of update h and push the two together").
# "h" = page text kept, 50 PDFs every 30 min, discovery cadence, keyed lanes (DEPLOY_20261005_h.md).
# "i" = download / sighting / gate / query logs, credit at ingest, health job + webhook alerts, failure stop,
#       Health page, raw replies kept, model fallback, staging cycle, nightly backups (DEPLOY_20261006_i.md).
# Built on top of kg2 (3d34953, live). Tables and columns are added at boot; no schema step by hand.
# Autonomy is never switched by the update.
# Tags: the live commit is tagged deploy-20261005-kg2 (the rollback target) and the new HEAD deploy-20261006-i,
# both pushed with the branch.
# Run in PowerShell from this folder:
#   .\push_space_update.ps1
$ErrorActionPreference = "Stop"
$space  = "https://huggingface.co/spaces/aim4composites/AutonomousAgent"
$base   = "3d349536d7ed574086733abaa73ac497da07d18b"
$target = "18162f2ec5d75e7357e820931903f75a4676f199"
$bundle = Join-Path $PSScriptRoot "space_update_20261006_i.bundle"
$work   = Join-Path $env:TEMP ("AutonomousAgent_push_" + (Get-Date -Format "yyyyMMdd_HHmmss"))
if (-not (Test-Path $bundle)) { throw "bundle not found next to this script: $bundle" }
git --version | Out-Null
Write-Host "Cloning $space ..."
git -c core.autocrlf=false clone --quiet $space $work
Set-Location $work
$head = (git rev-parse HEAD).Trim()
if ($head -ne $base) { Write-Host "The Space is at $head, not at kg2 (3d34953). Stop: something was pushed meanwhile."; Set-Location $PSScriptRoot; exit 1 }
git tag -a deploy-20261005-kg2 $base -m "Live before update h+i (rollback target)"
git fetch --quiet $bundle i-logging-robustness-20261006:refs/heads/update
git -c core.autocrlf=false merge --ff-only update
$now = (git rev-parse HEAD).Trim()
if ($now -ne $target) { throw "unexpected HEAD after fast-forward: $now" }
git tag -a deploy-20261006-i $now -m "Update h + i (fix plan of 6 Oct 2026, phases 5 and 6)"
git log --oneline -18
Write-Host "Pushing branch and tags ..."
git push origin HEAD:main
git push origin deploy-20261005-kg2 deploy-20261006-i
Write-Host "Done. Rebuild 3-5 min. Autonomy stays as it was."
Write-Host "Then: Health page (new, last in the menu) - it should say 'healthy' or list what is wrong."
Write-Host "Secrets to add when ready (each restart is fine): AGENT_ALERT_WEBHOOK_URL, AGENT_BACKUP_REPO + HF_TOKEN."
Write-Host "Rollback (code only): see OPERATIONS.md in the Space, 'Deploys: tag every one'."
Set-Location $PSScriptRoot
