# 3-day strategy deck pipeline: refreshes all feeds (earthquakes + sensors + CMT),
# rebuilds daily features and the v2 strategy tape, rebuilds all 75 causal strategy signals,
# issues non-overlapping 3-day cards for all 144 strategies, and grades closed windows.
# Registered as Windows task "eqpred strategy cards 3d" (every 3 days at 05:00 NZDT).

$ErrorActionPreference = "Continue"
$repo = Split-Path -Parent $PSScriptRoot
Set-Location $repo
$logs = Join-Path $repo "data\logs"
New-Item -ItemType Directory -Force $logs | Out-Null
$log = Join-Path $logs ("strategy_cards_3d_{0}.log" -f (Get-Date -Format "yyyyMMdd_HHmm"))
$env:PYTHONUNBUFFERED = "1"
$eqpred = Join-Path $repo ".venv\Scripts\eqpred.exe"
$now = (Get-Date).ToUniversalTime()
$utcToday = $now.Date
$issueDate = if ($now.TimeOfDay.TotalSeconds -gt 0) { $utcToday.AddDays(1) } else { $utcToday }
$start = $utcToday.AddDays(-14).ToString("yyyy-MM-dd")
$cmtStart = $utcToday.AddDays(-30).ToString("yyyy-MM-dd")
$issueDay = $issueDate.ToString("yyyy-MM-dd")
$end = $issueDate.AddDays(1).ToString("yyyy-MM-dd")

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
$ingestCodes = @(
    (Invoke-Step "ingest all live daily feeds" @("ingest", "--wave", "daily", "--start", $start, "--end", $end)),
    (Invoke-Step "ingest Global CMT" @("ingest", "--wave", "4", "--only", "gcmt.cmt", "--start", $cmtStart, "--end", $end)),
    (Invoke-Step "ingest GeoNet CMT" @("ingest", "--wave", "4", "--only", "geonet.cmt", "--start", $cmtStart, "--end", $end))
)
$badIngest = @($ingestCodes | Where-Object { $_ -ne 0 })
if ($badIngest.Count -gt 0) {
    "warning: one or more ingest steps exited non-zero ($($ingestCodes -join ', ')); deferring to watchdog freshness gate" | Out-File -FilePath $log -Append -Encoding utf8
}
if ((Invoke-Step "watchdog" @("watchdog", "--as-of", $issueDay)) -ne 0) {
    "required feeds are stale, so no 3-day strategy card was issued" | Out-File -FilePath $log -Append -Encoding utf8
    exit 2
}
if ((Invoke-Step "features" @("features", "--through", $issueDay)) -ne 0) { exit 1 }
if ((Invoke-Step "strategy tape v2" @("tape", "--label", "2")) -ne 0) { exit 1 }
if ((Invoke-Step "build strategy signals" @("build-strategy-signals", "--tape", "strategy_tape_2008_v2")) -ne 0) { exit 1 }
if ((Invoke-Step "issue 3d strategy cards" @("issue-strategy-cards", "--horizon", "3", "--tape", "strategy_tape_2008_v2", "--issue-day", $issueDay, "--min-gap-days", "3")) -ne 0) { exit 1 }
if ((Invoke-Step "score closed windows" @("score")) -ne 0) { exit 1 }
Invoke-Step "notify" @("notify", "--reason", "strategy-cards-3d") | Out-Null
$publishScript = Join-Path $PSScriptRoot "publish_site.ps1"
if ($eqpred.EndsWith(".exe") -and (Test-Path $publishScript)) {
    "=== publish static site started $(Get-Date -Format o)" | Out-File -FilePath $log -Append -Encoding utf8
    & powershell.exe -NoProfile -ExecutionPolicy Bypass -File $publishScript *>> $log
    "=== publish static site finished at $(Get-Date -Format o)" | Out-File -FilePath $log -Append -Encoding utf8
}
exit 0
