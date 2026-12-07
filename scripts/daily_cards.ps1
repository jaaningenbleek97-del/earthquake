# Daily cards: refresh all live Wave 1-4 feeds (earthquakes + geophysical sensors),
# rebuild daily features, issue today's v1 + v2 + batch + rehearsal cards, and score closed windows.
# Registered as the Windows task "eqpred daily cards" (07:00 every day, StartWhenAvailable=True).
# A card written more than a day late does not count as a forecast, so this run
# is the morning job. It does not replace frozen recipe files or old ledger rows.
# Sundays the weekly tape rebuild starts at 03:00 and is finished before this.

$ErrorActionPreference = "Continue"
$repo = Split-Path -Parent $PSScriptRoot
Set-Location $repo
$logs = Join-Path $repo "data\logs"
New-Item -ItemType Directory -Force $logs | Out-Null
$log = Join-Path $logs ("daily_cards_{0}.log" -f (Get-Date -Format "yyyyMMdd_HHmm"))
$env:PYTHONUNBUFFERED = "1"
$eqpred = Join-Path $repo ".venv\Scripts\eqpred.exe"
$now = (Get-Date).ToUniversalTime()
$utcToday = $now.Date
# Issue for the upcoming UTC 00:00Z morning so written_at precedes valid_from,
# while also catching up utcToday once if it has no card on disk yet.
$issueDate = if ($now.TimeOfDay.TotalSeconds -gt 0) { $utcToday.AddDays(1) } else { $utcToday }
$start = $utcToday.AddDays(-10).ToString("yyyy-MM-dd")
$today = $utcToday.ToString("yyyy-MM-dd")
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
# Refresh all live feeds across Waves 1-4 (earthquakes + sensors) before checking the freshness gate.
$ingestRc = Invoke-Step "ingest all live daily feeds" @("ingest", "--wave", "daily", "--start", $start, "--end", $end)
if ($ingestRc -ne 0) {
    "warning: ingest all live daily feeds exited with code $ingestRc; deferring to watchdog freshness gate" | Out-File -FilePath $log -Append -Encoding utf8
}
if ((Invoke-Step "watchdog" @("watchdog", "--as-of", $issueDay)) -ne 0) {
    "required feeds are stale, so no new card was written" | Out-File -FilePath $log -Append -Encoding utf8
    exit 2
}
if ((Invoke-Step "features" @("features", "--through", $issueDay)) -ne 0) { exit 1 }
if ((Invoke-Step "mainshock" @("mainshock", "--reuse-sidecars")) -ne 0) { exit 1 }
if ((Invoke-Step "mainshock v2" @("mainshock-v2")) -ne 0) { exit 1 }
if ((Invoke-Step "predict today" @("predict", "--start", $today, "--end", $end, "--skip-existing")) -ne 0) { exit 1 }
$sigRc = Invoke-Step "build strategy signals" @("build-strategy-signals")
if ($sigRc -ne 0) {
    "warning: build-strategy-signals exited with code $sigRc" | Out-File -FilePath $log -Append -Encoding utf8
}
$scardRc = Invoke-Step "issue 3d strategy cards" @("issue-strategy-cards", "--horizon", "3", "--issue-day", $today)
if ($scardRc -ne 0) {
    "warning: issue-strategy-cards exited with code $scardRc" | Out-File -FilePath $log -Append -Encoding utf8
}
$archiveRc = Invoke-Step "archive strategy forecasts" @("archive-forecasts")
if ($archiveRc -ne 0) {
    "warning: archive strategy forecasts exited with code $archiveRc" | Out-File -FilePath $log -Append -Encoding utf8
}
$scoreRc = Invoke-Step "score ledger" @("score")
if ($scoreRc -ne 0 -or $archiveRc -ne 0) { exit 1 }
exit 0
