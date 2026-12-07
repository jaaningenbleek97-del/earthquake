# Weekly Self-Learning AI Lab cycle: evaluates closed live E-values, evolves and
# Skeptic-gates new causal strategies on pre-2009 + surrogate nulls, retires chronic
# losers, refreshes the Google Colab Pro GPU bundle, and updates scoreboards.
# Registered as Windows task "eqpred ai evolve weekly" (Sundays 04:00 NZDT).

$ErrorActionPreference = "Continue"
$repo = Split-Path -Parent $PSScriptRoot
Set-Location $repo
$logs = Join-Path $repo "data\logs"
New-Item -ItemType Directory -Force $logs | Out-Null
$log = Join-Path $logs ("ai_evolve_weekly_{0}.log" -f (Get-Date -Format "yyyyMMdd_HHmm"))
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

if ((Invoke-Step "ai-evolve" @("ai-evolve", "--generations", "4", "--population", "24", "--max-graduate", "3", "--surrogates", "150")) -ne 0) { exit 1 }
if ((Invoke-Step "export-colab-lab" @("export-colab-lab")) -ne 0) { exit 1 }
if ((Invoke-Step "score" @("score")) -ne 0) { exit 1 }
Invoke-Step "notify" @("notify", "--reason", "ai-evolve-weekly") | Out-Null
exit 0
