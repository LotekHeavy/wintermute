[CmdletBinding()]
param()

$ErrorActionPreference = "Stop"

$RootDir = "D:\Wintermute"
$AppDir = Join-Path $RootDir "app"
$VenvDir = Join-Path $AppDir ".venv"
$VenvPython = Join-Path $VenvDir "Scripts\python.exe"
$ReqFile = Join-Path $AppDir "requirements.txt"
$EnvExample = Join-Path $AppDir ".env.example"
$EnvFile = Join-Path $AppDir ".env"

Write-Host "=== Wintermute Setup ===" -ForegroundColor Cyan

# 1. Ensure directory structure under D:\Wintermute
$SubDirs = @("app", "llama.cpp", "models", "rag", "docs", "data", "logs")
foreach ($dir in $SubDirs) {
    $full = Join-Path $RootDir $dir
    if (-not (Test-Path $full)) {
        New-Item -ItemType Directory -Path $full -Force | Out-Null
        Write-Host "Created directory: $full"
    }
}

# 2. Create .venv (prefer uv with Python 3.12 for pre-built ML wheels, fallback to system python)
if (-not (Test-Path $VenvPython)) {
    $uvCmd = Get-Command uv -ErrorAction SilentlyContinue
    if ($uvCmd) {
        Write-Host "Creating .venv with uv (Python 3.12)..." -ForegroundColor Green
        & uv venv --python 3.12 $VenvDir
        if ($LASTEXITCODE -ne 0) {
            Write-Warning "uv venv --python 3.12 failed; falling back to default python -m venv."
            & python -m venv $VenvDir
        }
    } else {
        Write-Host "Creating .venv with python -m venv..." -ForegroundColor Green
        & python -m venv $VenvDir
    }
} else {
    Write-Host ".venv already exists at $VenvDir"
}

if (-not (Test-Path $VenvPython)) {
    throw "Failed to create virtual environment at $VenvPython"
}

# 3. Install dependencies
$uvCmd = Get-Command uv -ErrorAction SilentlyContinue
if ($uvCmd) {
    Write-Host "Installing dependencies via uv pip..." -ForegroundColor Green
    & uv pip install --python $VenvPython -r $ReqFile
    if ($LASTEXITCODE -ne 0) {
        throw "uv pip install failed with exit code $LASTEXITCODE"
    }
} else {
    Write-Host "Installing dependencies via pip..." -ForegroundColor Green
    & $VenvPython -m pip install --upgrade pip
    & $VenvPython -m pip install -r $ReqFile
    if ($LASTEXITCODE -ne 0) {
        throw "pip install failed with exit code $LASTEXITCODE"
    }
}

# 4. Initialize .env with generated bearer token if missing
if (-not (Test-Path $EnvFile) -and (Test-Path $EnvExample)) {
    $content = Get-Content $EnvExample -Raw
    $bytes = New-Object byte[] 32
    [System.Security.Cryptography.RandomNumberGenerator]::Create().GetBytes($bytes)
    $token = ($bytes | ForEach-Object { $_.ToString("x2") }) -join ""
    $content = $content -replace "CHANGE_ME_GENERATE_A_LONG_RANDOM_SECRET", $token
    Set-Content -Path $EnvFile -Value $content -Encoding UTF8
    Write-Host "Created $EnvFile with generated API_BEARER_TOKEN." -ForegroundColor Green
}

# 5. Initialize Git repository in D:\Wintermute
$GitDir = Join-Path $RootDir ".git"
if (-not (Test-Path $GitDir)) {
    Write-Host "Initializing Git repository in $RootDir..." -ForegroundColor Green
    Push-Location $RootDir
    try {
        & git init
    } finally {
        Pop-Location
    }
} else {
    Write-Host "Git repository already initialized in $RootDir"
}

Write-Host "=== Setup complete! Python: $VenvPython ===" -ForegroundColor Cyan
