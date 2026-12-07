# Durable, resumable launcher for the Hikurangi-7 ambient-noise v2 measurement.
#
#   powershell.exe -NoProfile -ExecutionPolicy Bypass -File ^
#     C:\Users\User\earthquake\scripts\research\run_hikurangi7_ambient_noise_v2.ps1
#
# Behaviour:
#  * refuses to start a second copy while another holds the lock (exit 2)
#  * takes over a stale lock whose PID is gone
#  * runs protocol -> plan -> acquire -> verify -> measure -> report -> manifest
#  * every stage is idempotent: protocol/plan are frozen, acquire skips verified
#    objects, measure re-uses the hash-keyed CC cache
#  * one log per invocation under data/eval/research/hikurangi7_ambient_noise_v2/logs
#  * -DryRun prints the plan without touching the network or the lock
#
# Local only: no commit, no push, no publish, no schedule edit, no branch change.

param(
    [switch]$DryRun,
    [string[]]$Stages = @("protocol", "plan", "acquire", "verify", "measure", "report", "manifest")
)

$ErrorActionPreference = "Continue"
$root = "C:/Users/User/earthquake"
$py = Join-Path $root ".venv/Scripts/python.exe"
$script = Join-Path $root "scripts/research/hikurangi7_ambient_noise_v2.py"
$out = Join-Path $root "data/eval/research/hikurangi7_ambient_noise_v2"
$logs = Join-Path $out "logs"
$lock = Join-Path $out ".run.lock"

if (-not (Test-Path $py)) { Write-Host "missing interpreter $py"; exit 1 }
if (-not (Test-Path $script)) { Write-Host "missing script $script"; exit 1 }
New-Item -ItemType Directory -Force -Path $logs | Out-Null

if ($DryRun) {
    Write-Host "dry run: stages = $($Stages -join ', ')"
    Write-Host "python  = $py"
    Write-Host "script  = $script"
    Write-Host "output  = $out"
    exit 0
}

if (Test-Path $lock) {
    $pidTxt = (Get-Content $lock -ErrorAction SilentlyContinue | Select-Object -First 1)
    $alive = $false
    if ($pidTxt -match '^\d+$') {
        $alive = [bool](Get-Process -Id ([int]$pidTxt) -ErrorAction SilentlyContinue)
    }
    if ($alive) {
        Write-Host "another run holds $lock (pid $pidTxt); refusing a duplicate"
        exit 2
    }
    Write-Host "stale lock from pid $pidTxt; taking over"
    Remove-Item $lock -Force -ErrorAction SilentlyContinue
}

Set-Content -Path $lock -Value $PID -Encoding ascii
$stamp = Get-Date -Format "yyyyMMdd_HHmmss"
$log = Join-Path $logs "run_$stamp.log"

function Write-Log([string]$text) {
    Add-Content -Path $log -Value $text -Encoding UTF8
    Write-Host $text
}

try {
    Write-Log "=== hikurangi7 ambient-noise v2 run $stamp pid $PID ==="
    foreach ($s in $Stages) {
        Write-Log "--- stage $s $(Get-Date -Format o) ---"
        $outText = (& $py $script $s 2>&1 | Out-String)
        $code = $LASTEXITCODE
        Write-Log $outText
        Write-Log "--- stage $s exit $code $(Get-Date -Format o) ---"
        if ($code -ne 0) {
            Write-Log "ABORT at stage $s (exit $code)"
            exit $code
        }
    }
    Write-Log "DONE $(Get-Date -Format o)"
    exit 0
}
finally {
    Remove-Item $lock -Force -ErrorAction SilentlyContinue
}
