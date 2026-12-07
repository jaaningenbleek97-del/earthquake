# Weekly refresh: full 45-day refresh of all live feeds + heavy 240-station GNSS & CMT catalogs,
# rebuilt features, strategy tapes (label v1 & v2), and ledger scoring.
# Registered as the Windows task "eqpred weekly refresh" (Sundays 03:00). Safe to run by hand.
# It never writes issued cards, frozen files, or new forecast rows.

$ErrorActionPreference = "Continue"
$repo = Split-Path -Parent $PSScriptRoot
Set-Location $repo
$logs = Join-Path $repo "data\logs"
New-Item -ItemType Directory -Force $logs | Out-Null
$log = Join-Path $logs ("weekly_refresh_{0}.log" -f (Get-Date -Format "yyyyMMdd_HHmm"))
$env:PYTHONUNBUFFERED = "1"
$eqpred = Join-Path $repo ".venv\Scripts\eqpred.exe"
$now = (Get-Date).ToUniversalTime()
$start = $now.AddDays(-45).ToString("yyyy-MM-dd")
$issueDay = $now.Date.AddDays(-1).ToString("yyyy-MM-dd")
$end = $now.AddDays(1).ToString("yyyy-MM-dd")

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
    (Invoke-Step "ingest all live feeds (45d)" @("ingest", "--wave", "daily", "--start", $start, "--end", $end)),
    (Invoke-Step "ingest full NGL GNSS network" @("ingest", "--wave", "2", "--only", "ngl.gnss", "--start", $start, "--end", $end)),
    (Invoke-Step "ingest NGL MIDAS velocities" @("ingest", "--wave", "2", "--only", "ngl.midas", "--start", $start, "--end", $end)),
    (Invoke-Step "ingest Global CMT" @("ingest", "--wave", "4", "--only", "gcmt.cmt", "--start", $start, "--end", $end)),
    (Invoke-Step "ingest GeoNet CMT" @("ingest", "--wave", "4", "--only", "geonet.cmt", "--start", $start, "--end", $end))
)
$badIngest = @($ingestCodes | Where-Object { $_ -ne 0 })
if ($badIngest.Count -gt 0) {
    "warning: one or more weekly ingest steps exited non-zero ($($ingestCodes -join ', '))" | Out-File -FilePath $log -Append -Encoding utf8
}
if ((Invoke-Step "features" @("features", "--through", $issueDay)) -ne 0) { exit 1 }
$v1 = Invoke-Step "strategy tape, answer key version 1" @("tape", "--label", "1")
$v2 = Invoke-Step "strategy tape, answer key version 2" @("tape", "--label", "2")
$scoreRc = Invoke-Step "score ledger" @("score")
if ($v1 -ne 0 -or $v2 -ne 0 -or $scoreRc -ne 0) { exit 1 }
exit 0
