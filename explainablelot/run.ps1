param(
    [ValidateSet('Setup', 'Check', 'Smoke', 'Real', 'Finish')][string]$Mode = 'Check',
    [string]$Raw,
    [string]$Python,
    [int]$PerClass = 10000,
    [switch]$LabelsFromFolders
)
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$venvPython = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
if ($Mode -eq 'Setup') {
    if (-not (Test-Path -LiteralPath $venvPython)) {
        if (-not $Python) {
            $candidates = @(
                (Join-Path $env:LOCALAPPDATA 'Programs\Python\Python313\python.exe'),
                (Join-Path $env:LOCALAPPDATA 'Programs\Python\Python312\python.exe')
            )
            $Python = $candidates | Where-Object { Test-Path -LiteralPath $_ } | Select-Object -First 1
        }
        if (-not $Python) { throw 'Pass -Python with the full path to Python 3.12 or 3.13.' }
        & $Python -m venv (Join-Path $PSScriptRoot '.venv')
        if ($LASTEXITCODE -ne 0) { throw 'Could not create virtual environment.' }
    }
    & $venvPython -m pip install -r requirements.txt --retries 0 --timeout 30
    if ($LASTEXITCODE -ne 0) { throw 'Dependency installation failed. Check network access; no training has run.' }
    & $venvPython -m pip freeze | Set-Content -LiteralPath 'requirements.installed.txt' -Encoding UTF8
    exit $LASTEXITCODE
}
if (-not (Test-Path -LiteralPath $venvPython)) { throw 'Run .\run.ps1 Setup first.' }
if ($Mode -eq 'Check') {
    & $venvPython -m compileall -q src scripts tests
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    & $venvPython -m unittest discover -s tests -v
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    & $venvPython scripts\check_environment.py
} elseif ($Mode -eq 'Smoke') {
    & $venvPython scripts\run_pipeline.py smoke
} elseif ($Mode -eq 'Finish') {
    if (-not (Test-Path -LiteralPath 'data\ready\clean.csv')) {
        throw 'Curated data is not ready. See README section Hoan tat de tai.'
    }
    & $venvPython scripts\run_pipeline.py smoke
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    & $venvPython scripts\run_pipeline.py real --raw data\ready --per-class $PerClass
} else {
    if (-not $Raw) { throw 'Use .\run.ps1 Real -Raw <CSV directory>.' }
    $extraArgs = @()
    if ($LabelsFromFolders) { $extraArgs += '--labels-from-folders' }
    & $venvPython scripts\run_pipeline.py real --raw $Raw --per-class $PerClass @extraArgs
}
exit $LASTEXITCODE
