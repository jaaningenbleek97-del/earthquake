# Builds ./site/ from local eqpred state and pushes it to the gh-pages branch
# without disturbing the active working checkout.

$ErrorActionPreference = "Stop"
$repo = Split-Path -Parent $PSScriptRoot
Set-Location $repo
$python = Join-Path $repo ".venv\Scripts\python.exe"
$builder = Join-Path $repo "scripts\site_build.py"

& $python $builder
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

$siteDir = Join-Path $repo "site"
$wt = Join-Path $env:TEMP ("eqpred-gh-pages-" + [guid]::NewGuid().ToString("N").Substring(0, 8))

try {
    git fetch origin gh-pages | Out-Null
    $hasRemote = $LASTEXITCODE -eq 0
    if ($hasRemote) {
        git worktree add --force $wt origin/gh-pages | Out-Null
    } else {
        git worktree add --orphan -b gh-pages $wt | Out-Null
    }
    if ($LASTEXITCODE -ne 0) { throw "Failed to prepare temporary gh-pages worktree" }

    Get-ChildItem -Path $wt -Force | Where-Object { $_.Name -ne ".git" } | Remove-Item -Recurse -Force
    Get-ChildItem -Path $siteDir -Force | Copy-Item -Destination $wt -Recurse -Force

    Push-Location $wt
    try {
        git add -A
        $status = git status --porcelain
        if ($status) {
            $headShort = (git -C $repo rev-parse --short HEAD)
            git commit -m ("Update static eqpred forecast site (" + $headShort + ")") | Out-Null
            git push origin HEAD:gh-pages | Out-Null
            if ($LASTEXITCODE -ne 0) { throw "Failed pushing gh-pages" }
            Write-Output "Published updated site to origin/gh-pages ($headShort)"
        } else {
            Write-Output "Static site unchanged; nothing to push to gh-pages"
        }
    } finally {
        Pop-Location
    }
} finally {
    git worktree remove --force $wt 2>$null | Out-Null
    if (Test-Path $wt) { Remove-Item -Recurse -Force $wt -ErrorAction SilentlyContinue }
}
