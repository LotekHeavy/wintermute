[CmdletBinding()]
param(
    [ValidateSet("start", "stop", "status")]
    [string]$Action = "start",
    [switch]$NoChat
)

$ErrorActionPreference = "Stop"

$AppDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$RootDir = Split-Path -Parent $AppDir
$VenvPython = Join-Path $AppDir ".venv\Scripts\python.exe"
$StartLlamaScript = Join-Path $AppDir "start_server.ps1"
$LogsDir = Join-Path $RootDir "logs"

if (-not (Test-Path $LogsDir)) {
    New-Item -ItemType Directory -Path $LogsDir -Force | Out-Null
}

function Test-PortListening {
    param([int]$Port)
    $conn = Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue | Select-Object -First 1
    return $null -ne $conn
}

function Get-ListeningPid {
    param([int]$Port)
    $conn = Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue | Select-Object -First 1
    if ($conn) { return [int]$conn.OwningProcess }
    return $null
}

function Start-PythonService {
    param(
        [string]$Name,
        [string]$ScriptName,
        [int]$Port,
        [string]$PidFile,
        [string]$StdoutLog,
        [string]$StderrLog
    )
    if (Test-PortListening -Port $Port) {
        $existingPid = Get-ListeningPid -Port $Port
        Write-Host "$Name is already listening on port $Port (PID $existingPid)." -ForegroundColor Green
        return
    }
    if (-not (Test-Path $VenvPython)) {
        throw "Python venv not found at $VenvPython. Run setup_venv.ps1 first."
    }

    Write-Host "Starting $Name on port $Port..." -ForegroundColor Cyan
    $proc = Start-Process -FilePath $VenvPython `
        -ArgumentList $ScriptName `
        -WorkingDirectory $AppDir `
        -RedirectStandardOutput $StdoutLog `
        -RedirectStandardError $StderrLog `
        -PassThru `
        -WindowStyle Hidden

    Set-Content -Path $PidFile -Value $proc.Id -Encoding ASCII

    for ($i = 0; $i -lt 20; $i++) {
        if ($proc.HasExited) {
            throw "$Name exited prematurely with code $($proc.ExitCode). Check $StderrLog"
        }
        if (Test-PortListening -Port $Port) {
            Write-Host "$Name ready on port $Port (PID $($proc.Id))." -ForegroundColor Green
            return
        }
        Start-Sleep -Milliseconds 300
    }
    Write-Warning "$Name started (PID $($proc.Id)), still initializing. Check $StderrLog"
}

function Stop-PythonService {
    param(
        [string]$Name,
        [int]$Port,
        [string]$PidFile
    )
    $stopped = $false
    if (Test-Path $PidFile) {
        $rawPid = (Get-Content $PidFile -ErrorAction SilentlyContinue | Select-Object -First 1)
        if ($rawPid -match '^\d+$') {
            $pidVal = [int]$rawPid
            $proc = Get-Process -Id $pidVal -ErrorAction SilentlyContinue
            if ($proc) {
                Write-Host "Stopping $Name (PID $pidVal)..."
                Stop-Process -Id $pidVal -Force -ErrorAction SilentlyContinue
                $stopped = $true
            }
        }
        Remove-Item $PidFile -Force -ErrorAction SilentlyContinue
    }

    $portPid = Get-ListeningPid -Port $Port
    if ($portPid) {
        Write-Host "Stopping $Name listening on port $Port (PID $portPid)..."
        Stop-Process -Id $portPid -Force -ErrorAction SilentlyContinue
        $stopped = $true
    }

    if (-not $stopped) {
        Write-Host "$Name is not running."
    }
}

$ProxyPidFile = Join-Path $LogsDir "proxy.pid"
$ApiPidFile = Join-Path $LogsDir "api_mcp.pid"

switch ($Action) {
    "start" {
        & $StartLlamaScript -Action start
        Start-PythonService -Name "VS Code Proxy" -ScriptName "proxy_server.py" -Port 8081 `
            -PidFile $ProxyPidFile `
            -StdoutLog (Join-Path $LogsDir "proxy-stdout.log") `
            -StderrLog (Join-Path $LogsDir "proxy-stderr.log")

        Start-PythonService -Name "Remote API & MCP" -ScriptName "api_mcp_server.py" -Port 8082 `
            -PidFile $ApiPidFile `
            -StdoutLog (Join-Path $LogsDir "api-mcp-stdout.log") `
            -StderrLog (Join-Path $LogsDir "api-mcp-stderr.log")

        if (-not $NoChat) {
            Write-Host "`nLaunching Wintermute CLI Chat...`n" -ForegroundColor Cyan
            Push-Location $AppDir
            $chatExit = 0
            try {
                & $VenvPython cli.py chat
                $chatExit = $LASTEXITCODE
            } finally {
                Pop-Location
            }
            if ($chatExit -ne 0) {
                exit $chatExit
            }
        }
    }
    "stop" {
        Stop-PythonService -Name "Remote API & MCP" -Port 8082 -PidFile $ApiPidFile
        Stop-PythonService -Name "VS Code Proxy" -Port 8081 -PidFile $ProxyPidFile
        & $StartLlamaScript -Action stop
    }
    "status" {
        Write-Host "=== Wintermute Stack Status ===" -ForegroundColor Cyan
        & $StartLlamaScript -Action status
        $p8081 = Get-ListeningPid -Port 8081
        $p8082 = Get-ListeningPid -Port 8082
        Write-Host ("VS Code Proxy (8081):   " + ($(if ($p8081) { "RUNNING (PID $p8081)" } else { "STOPPED" })))
        Write-Host ("Remote API/MCP (8082):  " + ($(if ($p8082) { "RUNNING (PID $p8082)" } else { "STOPPED" })))
    }
}
