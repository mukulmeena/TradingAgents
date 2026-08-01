# Longer paper-trading session — LIVE_UNIVERSE, LLM off, Lighter cost profile.
# Run from repo root:
#   powershell -File scripts/run_paper_session.ps1
# Optional:
#   powershell -File scripts/run_paper_session.ps1 -SessionId paper-20260718
#   powershell -File scripts/run_paper_session.ps1 -Execution binance-testnet

param(
    [string]$SessionId = ("paper-" + (Get-Date -Format "yyyyMMdd-HHmmss")),
    [ValidateSet("paper", "binance-testnet")]
    [string]$Execution = "paper",
    [ValidateSet("frictionless", "binance", "binance-testnet", "lighter")]
    [string]$ExchangeProfile = "lighter"
)

$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot\..
$env:PYTHONIOENCODING = "utf-8"

$sessionDir = "tradingagents\live\sessions"
New-Item -ItemType Directory -Force -Path $sessionDir | Out-Null
$log = Join-Path $sessionDir "$SessionId.log"

Write-Host "Starting paper session $SessionId"
Write-Host "  execution=$Execution  exchange-profile=$ExchangeProfile"
Write-Host "  log=$log"

& .\.venv\Scripts\python.exe -m tradingagents.live.bot `
  --execution $Execution `
  --exchange-profile $ExchangeProfile `
  *>&1 | Tee-Object -FilePath $log
