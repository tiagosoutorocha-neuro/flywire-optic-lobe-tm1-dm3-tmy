# Runs every notebook in order and saves the outputs inside each notebook.
# Usage (with .venv created):  powershell -ExecutionPolicy Bypass -File scripts\run_all.ps1
$ErrorActionPreference = "Stop"
Set-Location (Join-Path (Split-Path $PSScriptRoot -Parent) "notebooks")
$py = "..\.venv\Scripts\python.exe"
Get-ChildItem "0*.ipynb" | Sort-Object Name | ForEach-Object {
    Write-Host "Running $($_.Name) ..." -ForegroundColor Cyan
    & $py -m jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 `
        --ExecutePreprocessor.kernel_name=ol-connectome $_.Name
}
Write-Host "All notebooks executed. Figures and tables are in results\" -ForegroundColor Green

Set-Location ..
Write-Host "Rebuilding README.md from the results ..." -ForegroundColor Cyan
& ".\.venv\Scripts\python.exe" scripts\build_readme.py
