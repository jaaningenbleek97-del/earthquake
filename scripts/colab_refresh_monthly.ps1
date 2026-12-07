# Monthly Google Colab Pro GPU pack export + reminder digest.
# Registered as Windows task "eqpred colab refresh monthly" (day 1 at 03:30 NZDT).

$ErrorActionPreference = "Continue"
$repo = Split-Path -Parent $PSScriptRoot
Set-Location $repo
$logs = Join-Path $repo "data\logs"
New-Item -ItemType Directory -Force $logs | Out-Null
$log = Join-Path $logs ("colab_refresh_monthly_{0}.log" -f (Get-Date -Format "yyyyMMdd_HHmm"))
$env:PYTHONUNBUFFERED = "1"
$eqpred = Join-Path $repo ".venv\Scripts\eqpred.exe"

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

if ((Invoke-Step "export-colab-lab" @("export-colab-lab")) -ne 0) { exit 1 }
Invoke-Step "notify monthly-colab-pack" @("notify", "--reason", "monthly-colab-pack") | Out-Null
exit 0
