# Copy the five pipeline files the Space now carries back into the pipeline
# repo (this project folder), so the two stop diverging. Run from this folder
# in PowerShell:   .\apply_pipeline_sync.ps1
# Then in the repo:  git add -A ; git commit -m "sync from agent Space (22 Sep 2026)"
$ErrorActionPreference = "Stop"
$repo = (Resolve-Path (Join-Path $PSScriptRoot "..\..\..")).Path
foreach ($f in @("extraction.py", "figures.py", "batch_ingest.py", "pg_mirror.py", "pdf_crawler.py")) {
    Copy-Item (Join-Path $PSScriptRoot $f) (Join-Path $repo $f) -Force
    Write-Host "updated $f"
}
Write-Host "Done. Run the suite: python -m pytest tests/ (needs PyMuPDF + pint; 4 tests need eval/ and data_loader.py, which only this repo has)."
