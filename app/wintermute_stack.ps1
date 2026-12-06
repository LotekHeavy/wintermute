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
$SshTunnelPidFile = Join-Path $LogsDir "ssh_tunnel.pid"
$CliPidFile = Join-Path $LogsDir "cli.pid"
$EnvFilePath = Join-Path $AppDir ".env"

function Read-DotEnv {
    param([string]$Path)
    $map = @{}
    if (-not (Test-Path $Path)) {
        return $map
    }
    foreach ($line in Get-Content -Path $Path -Encoding UTF8) {
        $trimmed = $line.Trim()
        if (-not $trimmed -or $trimmed.StartsWith("#")) {
            continue
        }
        $eqIdx = $trimmed.IndexOf("=")
        if ($eqIdx -gt 0) {
            $k = $trimmed.Substring(0, $eqIdx).Trim()
            $v = $trimmed.Substring($eqIdx + 1).Trim()
            if (($v.StartsWith('"') -and $v.EndsWith('"')) -or ($v.StartsWith("'") -and $v.EndsWith("'"))) {
                if ($v.Length -ge 2) {
                    $v = $v.Substring(1, $v.Length - 2)
                }
            }
            $map[$k] = $v
        }
    }
    return $map
}

function Get-SshTunnelPid {
    if (-not (Test-Path $SshTunnelPidFile)) {
        return $null
    }
    $rawPid = (Get-Content $SshTunnelPidFile -ErrorAction SilentlyContinue | Select-Object -First 1)
    if ($rawPid -match '^\d+$') {
        $pidVal = [int]$rawPid
        $proc = Get-Process -Id $pidVal -ErrorAction SilentlyContinue
        if ($proc -and -not $proc.HasExited) {
            return $pidVal
        }
    }
    Remove-Item $SshTunnelPidFile -Force -ErrorAction SilentlyContinue
    return $null
}

function Start-SshTunnel {
    $envMap = Read-DotEnv -Path $EnvFilePath
    $enabled = ($envMap["SSH_TUNNEL_ENABLED"] + "").Trim().ToLowerInvariant()
    if ($enabled -notin @("true", "1", "yes")) {
        return
    }

    $existingPid = Get-SshTunnelPid
    if ($existingPid) {
        Write-Host "SSH Tunnel is already running (PID $existingPid)." -ForegroundColor Green
        return
    }

    $sshCmd = Get-Command ssh -ErrorAction SilentlyContinue
    if (-not $sshCmd) {
        Write-Warning "OpenSSH 'ssh.exe' not found; skipping Reverse SSH Tunnel."
        return
    }

    $sshHost = if ($envMap["SSH_TUNNEL_HOST"]) { $envMap["SSH_TUNNEL_HOST"] } else { "neuromancer.heavy.ch" }
    $sshUser = if ($envMap["SSH_TUNNEL_USER"]) { $envMap["SSH_TUNNEL_USER"] } else { "marcel" }
    $sshPort = if ($envMap["SSH_TUNNEL_PORT"]) { $envMap["SSH_TUNNEL_PORT"] } else { "22" }
    $keyPath = ($envMap["SSH_TUNNEL_KEY_PATH"] + "").Trim()
    $remoteBind = if ($envMap["SSH_TUNNEL_REMOTE_BIND"]) { $envMap["SSH_TUNNEL_REMOTE_BIND"] } else { "172.18.0.1" }
    $remotePort = if ($envMap["SSH_TUNNEL_REMOTE_PORT"]) { $envMap["SSH_TUNNEL_REMOTE_PORT"] } else { "18082" }
    $localPort = if ($envMap["SSH_TUNNEL_LOCAL_PORT"]) { $envMap["SSH_TUNNEL_LOCAL_PORT"] } else { "8082" }

    $forwardSpec = "${remoteBind}:${remotePort}:127.0.0.1:${localPort}"
    $sshArgs = @(
        "-N",
        "-o", "BatchMode=yes",
        "-o", "ExitOnForwardFailure=yes",
        "-o", "ServerAliveInterval=30",
        "-o", "ServerAliveCountMax=3",
        "-R", $forwardSpec
    )
    if ($keyPath) {
        $sshArgs += @("-i", $keyPath)
    }
    $sshArgs += @("-p", $sshPort, "${sshUser}@${sshHost}")

    $sshStdout = Join-Path $LogsDir "ssh-tunnel-stdout.log"
    $sshStderr = Join-Path $LogsDir "ssh-tunnel-stderr.log"

    Write-Host "Starting Reverse SSH Tunnel ($forwardSpec -> ${sshUser}@${sshHost}:${sshPort})..." -ForegroundColor Cyan
    $proc = Start-Process -FilePath $sshCmd.Source `
        -ArgumentList $sshArgs `
        -WorkingDirectory $AppDir `
        -RedirectStandardOutput $sshStdout `
        -RedirectStandardError $sshStderr `
        -PassThru `
        -WindowStyle Hidden

    Set-Content -Path $SshTunnelPidFile -Value $proc.Id -Encoding ASCII

    for ($i = 0; $i -lt 5; $i++) {
        Start-Sleep -Milliseconds 300
        if ($proc.HasExited) {
            Remove-Item $SshTunnelPidFile -Force -ErrorAction SilentlyContinue
            Write-Warning "Reverse SSH Tunnel exited with code $($proc.ExitCode). Check $sshStderr"
            return
        }
    }
    Write-Host "Reverse SSH Tunnel active (PID $($proc.Id))." -ForegroundColor Green
}

function Stop-SshTunnel {
    $pidVal = Get-SshTunnelPid
    if ($pidVal) {
        Write-Host "Stopping Reverse SSH Tunnel (PID $pidVal)..."
        Stop-Process -Id $pidVal -Force -ErrorAction SilentlyContinue
        Remove-Item $SshTunnelPidFile -Force -ErrorAction SilentlyContinue
    } else {
        Write-Host "Reverse SSH Tunnel is not running."
    }
}

function Stop-CliChat {
    $stopped = $false
    if (Test-Path $CliPidFile) {
        $rawPid = (Get-Content $CliPidFile -ErrorAction SilentlyContinue | Select-Object -First 1)
        Remove-Item $CliPidFile -Force -ErrorAction SilentlyContinue
        if ($rawPid -match '^\d+$') {
            $pidVal = [int]$rawPid
            $proc = Get-Process -Id $pidVal -ErrorAction SilentlyContinue
            if ($proc) {
                Write-Host "Stopping Wintermute CLI Chat (PID $pidVal)..."
                Stop-Process -Id $pidVal -Force -ErrorAction SilentlyContinue
                $stopped = $true
            }
        }
    }

    $cliProcs = Get-CimInstance Win32_Process -Filter "Name='python.exe'" -ErrorAction SilentlyContinue |
        Where-Object { $_.CommandLine -and $_.CommandLine -match 'cli\.py\s+chat' }
    foreach ($p in $cliProcs) {
        Write-Host "Stopping Wintermute CLI Chat (PID $($p.ProcessId))..."
        Stop-Process -Id ([int]$p.ProcessId) -Force -ErrorAction SilentlyContinue
        $stopped = $true
    }

    if (-not $stopped) {
        Write-Host "Wintermute CLI Chat is not running."
    }
}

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

        Start-SshTunnel

        if (-not $NoChat) {
            Write-Host "`nLaunching Wintermute CLI Chat...`n" -ForegroundColor Cyan
            $cliProc = Start-Process -FilePath $VenvPython `
                -ArgumentList @("cli.py", "chat") `
                -WorkingDirectory $AppDir `
                -NoNewWindow `
                -PassThru
            Set-Content -Path $CliPidFile -Value $cliProc.Id -Encoding ASCII
            $cliProc.WaitForExit()
            $stoppedExternally = -not (Test-Path $CliPidFile)
            Remove-Item $CliPidFile -Force -ErrorAction SilentlyContinue
            if ($stoppedExternally) {
                exit 0
            }
            if ($cliProc.ExitCode -ne 0) {
                exit $cliProc.ExitCode
            }
        }
    }
    "stop" {
        Stop-CliChat
        Stop-SshTunnel
        Stop-PythonService -Name "Remote API & MCP" -Port 8082 -PidFile $ApiPidFile
        Stop-PythonService -Name "VS Code Proxy" -Port 8081 -PidFile $ProxyPidFile
        & $StartLlamaScript -Action stop
    }
    "status" {
        Write-Host "=== Wintermute Stack Status ===" -ForegroundColor Cyan
        & $StartLlamaScript -Action status
        $p8081 = Get-ListeningPid -Port 8081
        $p8082 = Get-ListeningPid -Port 8082
        $sshPid = Get-SshTunnelPid
        Write-Host ("VS Code Proxy (8081):   " + ($(if ($p8081) { "RUNNING (PID $p8081)" } else { "STOPPED" })))
        Write-Host ("Remote API/MCP (8082):  " + ($(if ($p8082) { "RUNNING (PID $p8082)" } else { "STOPPED" })))
        Write-Host ("SSH Tunnel (Hetzner):   " + ($(if ($sshPid) { "RUNNING (PID $sshPid)" } else { "STOPPED" })))
    }
}
