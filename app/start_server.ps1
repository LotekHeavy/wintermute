[CmdletBinding()]
param(
    [ValidateSet("start", "stop", "restart", "status")]
    [string]$Action = "start",
    [string]$ModelPath = "",
    [int]$CtxSize = 0,
    [int]$Port = 0,
    [int]$Parallel = 0
)

$ErrorActionPreference = "Stop"

$AppDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$EnvFile = Join-Path $AppDir ".env"

function Import-DotEnv {
    param([string]$Path)
    $vars = @{}
    if (-not (Test-Path $Path)) { return $vars }
    foreach ($line in Get-Content $Path) {
        $trimmed = $line.Trim()
        if ($trimmed -eq "" -or $trimmed.StartsWith("#")) { continue }
        $idx = $trimmed.IndexOf("=")
        if ($idx -gt 0) {
            $k = $trimmed.Substring(0, $idx).Trim()
            $v = $trimmed.Substring($idx + 1).Trim().Trim('"').Trim("'")
            $vars[$k] = $v
        }
    }
    return $vars
}

$envVars = Import-DotEnv -Path $EnvFile

$RootDir = if ($envVars["WINTERMUTE_ROOT"]) { $envVars["WINTERMUTE_ROOT"] } else { "D:\Wintermute" }
$ServerExe = if ($envVars["LLAMA_SERVER_PATH"]) { $envVars["LLAMA_SERVER_PATH"] } else { Join-Path $RootDir "llama.cpp\llama-server.exe" }
$ModelsDir = Join-Path $RootDir "models"
$LogsDir = Join-Path $RootDir "logs"
$HostAddr = if ($envVars["LLAMA_HOST"]) { $envVars["LLAMA_HOST"] } else { "127.0.0.1" }
$ServerPort = if ($Port -gt 0) { $Port } elseif ($envVars["LLAMA_PORT"]) { [int]$envVars["LLAMA_PORT"] } else { 8080 }
$ServerCtx = if ($CtxSize -gt 0) { $CtxSize } elseif ($envVars["LLAMA_CTX_SIZE"]) { [int]$envVars["LLAMA_CTX_SIZE"] } else { 16384 }
$ServerParallel = if ($Parallel -gt 0) { $Parallel } elseif ($envVars["LLAMA_PARALLEL"]) { [int]$envVars["LLAMA_PARALLEL"] } else { 2 }
$ServerNgl = if ($envVars["LLAMA_NGL"]) { [int]$envVars["LLAMA_NGL"] } else { 99 }

if (-not (Test-Path $LogsDir)) {
    New-Item -ItemType Directory -Path $LogsDir -Force | Out-Null
}

function Resolve-ModelFile {
    param([string]$ExplicitPath)
    if ($ExplicitPath -and (Test-Path $ExplicitPath)) { return $ExplicitPath }
    if ($envVars["LLAMA_MODEL_PATH"] -and (Test-Path $envVars["LLAMA_MODEL_PATH"])) {
        return $envVars["LLAMA_MODEL_PATH"]
    }
    if (Test-Path $ModelsDir) {
        $defaultExact = Join-Path $ModelsDir "gemma-4-12b-it-qat-q4_0.gguf"
        if (Test-Path $defaultExact -PathType Leaf) { return $defaultExact }
        $gemmaIt = Get-ChildItem -Path $ModelsDir -Filter "*gemma-4-12b-it*.gguf" -File -ErrorAction SilentlyContinue | Sort-Object Name | Select-Object -First 1
        if ($gemmaIt) { return $gemmaIt.FullName }
        $gemma = Get-ChildItem -Path $ModelsDir -Filter "*gemma*4*12b*.gguf" -File -ErrorAction SilentlyContinue | Sort-Object Name | Select-Object -First 1
        if ($gemma) { return $gemma.FullName }
        $anyGguf = Get-ChildItem -Path $ModelsDir -Filter "*.gguf" -File -ErrorAction SilentlyContinue | Sort-Object Name | Select-Object -First 1
        if ($anyGguf) { return $anyGguf.FullName }
    }
    return $null
}

function Get-LlamaProcesses {
    return Get-Process -Name "llama-server" -ErrorAction SilentlyContinue
}

function Stop-LlamaServer {
    $procs = Get-LlamaProcesses
    if (-not $procs) {
        Write-Host "llama-server.exe is not running."
        return
    }
    foreach ($p in $procs) {
        Write-Host "Stopping llama-server.exe (PID $($p.Id))..."
        Stop-Process -Id $p.Id -Force -ErrorAction SilentlyContinue
    }
    $deadline = (Get-Date).AddSeconds(15)
    while ((Get-LlamaProcesses) -and ((Get-Date) -lt $deadline)) {
        Start-Sleep -Milliseconds 300
    }
    if (Get-LlamaProcesses) {
        throw "Timed out waiting for llama-server.exe to exit."
    }
    Write-Host "llama-server.exe stopped and VRAM released." -ForegroundColor Yellow
}

function Start-LlamaServer {
    $existing = Get-LlamaProcesses
    if ($existing) {
        $pids = ($existing | ForEach-Object { $_.Id }) -join ", "
        Write-Host "llama-server.exe is already running (PID: $pids)." -ForegroundColor Green
        return
    }

    if (-not (Test-Path $ServerExe)) {
        throw "llama-server.exe not found at: $ServerExe"
    }

    $resolvedModel = Resolve-ModelFile -ExplicitPath $ModelPath
    if (-not $resolvedModel) {
        throw "No GGUF model found. Place a Gemma 4 12B GGUF in $ModelsDir or set LLAMA_MODEL_PATH in .env."
    }

    $stdoutLog = Join-Path $LogsDir "llama-server-stdout.log"
    $stderrLog = Join-Path $LogsDir "llama-server-stderr.log"

    $args = @(
        "-m", $resolvedModel,
        "--host", $HostAddr,
        "--port", "$ServerPort",
        "-ngl", "$ServerNgl",
        "--jinja",
        "--ctx-size", "$ServerCtx",
        "--parallel", "$ServerParallel",
        "--flash-attn", "on",
        "--cache-type-k", "q8_0",
        "--cache-type-v", "q8_0",
        "--batch-size", "2048",
        "--ubatch-size", "512"
    )

    Write-Host "Starting llama-server.exe on http://${HostAddr}:${ServerPort} with model: $resolvedModel" -ForegroundColor Cyan
    $proc = Start-Process -FilePath $ServerExe -ArgumentList $args -RedirectStandardOutput $stdoutLog -RedirectStandardError $stderrLog -PassThru -WindowStyle Hidden

    $healthUrl = "http://${HostAddr}:${ServerPort}/health"
    $ready = $false
    for ($i = 0; $i -lt 30; $i++) {
        if ($proc.HasExited) {
            throw "llama-server.exe exited prematurely with code $($proc.ExitCode). Check $stderrLog"
        }
        try {
            $resp = Invoke-RestMethod -Uri $healthUrl -Method Get -TimeoutSec 2 -ErrorAction Stop
            if ($resp.status -eq "ok" -or $resp) {
                $ready = $true
                break
            }
        } catch {
            Start-Sleep -Milliseconds 1000
        }
    }

    if ($ready) {
        Write-Host "llama-server.exe is ready (PID $($proc.Id)) at $healthUrl" -ForegroundColor Green
    } else {
        Write-Warning "llama-server.exe started (PID $($proc.Id)), still loading model. Check $stderrLog"
    }
}

function Show-LlamaStatus {
    $procs = Get-LlamaProcesses
    if (-not $procs) {
        Write-Host "Status: STOPPED" -ForegroundColor Yellow
        return
    }
    $pids = ($procs | ForEach-Object { $_.Id }) -join ", "
    Write-Host "Process: RUNNING (PID: $pids)" -ForegroundColor Green
    $healthUrl = "http://${HostAddr}:${ServerPort}/health"
    try {
        $resp = Invoke-RestMethod -Uri $healthUrl -Method Get -TimeoutSec 2 -ErrorAction Stop
        Write-Host "Health ($healthUrl): $($resp | ConvertTo-Json -Compress)" -ForegroundColor Green
    } catch {
        Write-Host "Health ($healthUrl): UNREACHABLE ($($_.Exception.Message))" -ForegroundColor Red
    }
}

switch ($Action) {
    "start"   { Start-LlamaServer }
    "stop"    { Stop-LlamaServer }
    "restart" { Stop-LlamaServer; Start-LlamaServer }
    "status"  { Show-LlamaStatus }
}
