$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $root

$activate = Join-Path $root ".venv\Scripts\Activate.ps1"
if (-not (Test-Path $activate)) {
    Write-Error "Virtual environment activation script not found: $activate"
    Write-Host "Create it with: py -3.10 -m venv .venv"
    exit 1
}

Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass -Force
. $activate

Write-Host "[OK] .venv activated at $root"
python --version
