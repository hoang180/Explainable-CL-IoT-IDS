param(
    [string]$DataUrl,
    [string]$Python,
    [switch]$RunExperiment = $true,
    [switch]$SetupOnly
)
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
try {
    $venvPython = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
    if (-not (Test-Path -LiteralPath $venvPython)) {
        if (-not $Python) {
            foreach ($version in @('3.12', '3.13')) {
                if (Get-Command py -ErrorAction SilentlyContinue) {
                    $found = & py "-$version" -c 'import sys; print(sys.executable)' 2>$null
                    if ($LASTEXITCODE -eq 0 -and $found) { $Python = "$found".Trim(); break }
                }
                $folder = 'Python' + $version.Replace('.', '')
                $candidate = Join-Path $env:LOCALAPPDATA "Programs\Python\$folder\python.exe"
                if (Test-Path -LiteralPath $candidate) { $Python = $candidate; break }
            }
        }
        if (-not $Python -and (Get-Command python -ErrorAction SilentlyContinue)) {
            $found = & python -c 'import sys; assert sys.version_info[:2] in [(3,12),(3,13)]; print(sys.executable)' 2>$null
            if ($LASTEXITCODE -eq 0) { $Python = "$found".Trim() }
        }
        if (-not $Python) {
            if (-not (Get-Command winget -ErrorAction SilentlyContinue)) {
                throw 'Install Python 3.12 from https://www.python.org/downloads/windows/ then run this file again.'
            }
            & winget install --id Python.Python.3.12 --exact --source winget --scope user --silent --accept-package-agreements --accept-source-agreements
            if ($LASTEXITCODE -ne 0) { throw 'Automatic Python installation failed.' }
            $Python = Join-Path $env:LOCALAPPDATA 'Programs\Python\Python312\python.exe'
            if (-not (Test-Path -LiteralPath $Python)) { throw 'Python installed at another location. Rerun with -Python <path>.' }
        }
        & $Python -m venv (Join-Path $PSScriptRoot '.venv')
        if ($LASTEXITCODE -ne 0) { throw 'Could not create Python environment.' }
    }
    & $venvPython -m pip install -r requirements.txt 'playwright>=1.51,<2' --retries 3 --timeout 60
    if ($LASTEXITCODE -ne 0) { throw 'Dependency installation failed. Check internet access and retry.' }
    & $venvPython scripts/check_environment.py
    if ($LASTEXITCODE -ne 0) { throw 'Library verification failed.' }
    $downloadArgs = @('scripts/download_data.py', '--register')
    if ($DataUrl) { $downloadArgs += @('--url', $DataUrl) }
    & $venvPython @downloadArgs
    if ($LASTEXITCODE -ne 0) { throw 'Dataset setup incomplete. See the download message above.' }
    if (-not (Test-Path -LiteralPath 'data/candidates/sampling.json')) {
        & $venvPython scripts/sample_raw.py --raw data/raw --out data/candidates --per-class 20000
        if ($LASTEXITCODE -ne 0) { throw 'Sampling failed.' }
    }
    if (-not (Test-Path -LiteralPath 'data/ready/curation.json')) {
        & $venvPython scripts/curate_candidates.py --source data/candidates/sample.csv --out data/ready --per-class 10000
        if ($LASTEXITCODE -ne 0) { throw 'Data cleaning failed.' }
    }
    Write-Host 'SETUP COMPLETE: libraries, raw data, candidate pool and cleaned data are ready.' -ForegroundColor Green
    if ($RunExperiment -and -not $SetupOnly) {
        & powershell.exe -NoProfile -ExecutionPolicy Bypass -File (Join-Path $PSScriptRoot 'run.ps1') Finish
        if ($LASTEXITCODE -ne 0) { throw 'Experiment failed.' }
    } else {
        Write-Host 'To train and generate reports: powershell -ExecutionPolicy Bypass -File .\run.ps1 Finish'
    }
    exit 0
} catch {
    Write-Host $_.Exception.Message -ForegroundColor Red
    exit 1
}
