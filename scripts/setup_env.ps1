# Creates .venv with Python 3.11, installs dependencies and the project package,
# and registers the Jupyter kernel "Python (ol-connectome)".
# Usage (from the repository root):  powershell -ExecutionPolicy Bypass -File scripts\setup_env.ps1
param([string]$Python = "")

$ErrorActionPreference = "Stop"
Set-Location (Split-Path $PSScriptRoot -Parent)

if (-not $Python) {
    if (Get-Command py -ErrorAction SilentlyContinue) { $Python = "py -3.11" }
    elseif (Test-Path "$env:LOCALAPPDATA\Programs\Python\Python311\python.exe") { $Python = "$env:LOCALAPPDATA\Programs\Python\Python311\python.exe" }
    else { $Python = "python" }
}
Write-Host "Creating .venv with: $Python" -ForegroundColor Cyan
Invoke-Expression "$Python -m venv .venv"

$py = ".\.venv\Scripts\python.exe"
& $py -m pip install --upgrade pip
& $py -m pip install -r requirements.txt
& $py -m pip install -e .
& $py -m ipykernel install --user --name ol-connectome --display-name "Python (ol-connectome)"

& $py -c "import ol_connectome, numpy, pandas, scipy, matplotlib, networkx, pyarrow, navis, flybrains; print('Environment OK')"
Write-Host "Done. Activate with: .\.venv\Scripts\Activate.ps1" -ForegroundColor Green
