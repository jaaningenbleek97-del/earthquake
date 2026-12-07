# Post-close auto-scorer: refreshes global & regional earthquake catalogs right after
# the daily 00:00 UTC window boundary (13:30 local NZ time) and grades every newly
# closed 1-day, 3-day, 7-day, and 30-day card across all ledgers.
# Registered as the Windows task "eqpred auto score" (13:30 every day, StartWhenAvailable=True).
# Never modifies or overwrites issued cards, frozen recipes, or past forecasts.

$ErrorActionPreference = "Continue"
$repo = Split-Path -Parent $PSScriptRoot
Set-Location $repo
$logs = Join-Path $repo "data\logs"
New-Item -ItemType Directory -Force $logs | Out-Null
$log = Join-Path $logs ("score_closed_{0}.log" -f (Get-Date -Format "yyyyMMdd_HHmm"))
$env:PYTHONUNBUFFERED = "1"
$eqpred = Join-Path $repo ".venv\Scripts\eqpred.exe"
$now = (Get-Date).ToUniversalTime()
$start = $now.Date.AddDays(-10).ToString("yyyy-MM-dd")
$end = $now.Date.AddDays(1).ToString("yyyy-MM-dd")

function Wait-NetworkReady([int]$TimeoutSeconds = 90) {
    if (-not $eqpred.EndsWith(".exe")) { return }
    $deadline = (Get-Date).AddSeconds($TimeoutSeconds)
    while ((Get-Date) -lt $deadline) {
        try {
            $null = [System.Net.Dns]::GetHostAddresses("earthquake.usgs.gov")
            return
        } catch {
            "waiting for Wi-Fi / DNS after wake..." | Out-File -FilePath $log -Append -Encoding utf8
            Start-Sleep -Seconds 5
        }
    }
}

function Invoke-Step([string]$Name, [string[]]$Arguments) {
    "=== $Name started $(Get-Date -Format o)" | Out-File -FilePath $log -Append -Encoding utf8
    $output = & $eqpred @Arguments 2>&1
    $code = $LASTEXITCODE
    if ($null -ne $output) {
        $output | ForEach-Object { "$_" } | Out-File -FilePath $log -Append -Encoding utf8
    }
    "=== $Name finished with exit code $code at $(Get-Date -Format o)" | Out-File -FilePath $log -Append -Encoding utf8
    return $code
}

Wait-NetworkReady
$ingestRc = Invoke-Step "ingest earthquake catalogs" @("ingest", "--wave", "catalogs", "--start", $start, "--end", $end)
if ($ingestRc -ne 0) {
    "warning: ingest earthquake catalogs exited with code $ingestRc" | Out-File -FilePath $log -Append -Encoding utf8
}
$scoreRc = Invoke-Step "score closed windows" @("score")
if ($scoreRc -ne 0 -or $ingestRc -ne 0) { exit 1 }
exit 0
