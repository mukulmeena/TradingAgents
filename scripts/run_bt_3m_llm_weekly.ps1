# 3-month universe backtest — Phase 1–4, LLM ON, weekly reflection + weekly model retrain
# Run from repo root:
#   powershell -File scripts/run_bt_3m_llm_weekly.ps1

$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot\..
$env:PYTHONIOENCODING = "utf-8"

$runId = "bt-3m-phase4-llm-weekly"
$log = "tradingagents\live\backtest\$runId.log"
New-Item -ItemType Directory -Force -Path "tradingagents\live\backtest" | Out-Null

Write-Host "Starting $runId (LLM=ON, reflect/retrain every 7d) ..."
& .\.venv\Scripts\python.exe scripts\backtest_walkforward.py `
  --months 3 `
  --all `
  --reflect-every 7 `
  --retrain-every 7 `
  --meta-model latest `
  --pwin-enforce `
  --pwin-threshold 0.40 `
  --run-id $runId `
  *>&1 | Tee-Object -FilePath $log

Write-Host "Done. Log: $log"
Write-Host "Trades: tradingagents\live\backtest\$runId\trades.csv"
Write-Host "Summary: tradingagents\live\backtest\$runId\summary.json"
