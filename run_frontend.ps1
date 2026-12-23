$ErrorActionPreference = "Stop"
Set-Location -Path "$PSScriptRoot\frontend"

function Test-PortAvailable {
    param([int]$Port)

    $getConnections = Get-Command Get-NetTCPConnection -ErrorAction SilentlyContinue
    if ($getConnections) {
        $listeners = @(Get-NetTCPConnection -State Listen -LocalPort $Port -ErrorAction SilentlyContinue)
        if ($listeners.Count -gt 0) {
            $owners = @($listeners | ForEach-Object {
                $process = Get-Process -Id $_.OwningProcess -ErrorAction SilentlyContinue
                if ($process) { "$($process.ProcessName) (PID $($_.OwningProcess))" }
                else { "PID $($_.OwningProcess)" }
            } | Select-Object -Unique)
            Write-Error "Port $Port is already in use by $($owners -join ', '). Doca will not stop or replace that process."
            return $false
        }
        return $true
    }

    $listener = New-Object System.Net.Sockets.TcpListener([System.Net.IPAddress]::Loopback, $Port)
    $listener.ExclusiveAddressUse = $true
    try {
        $listener.Start()
        return $true
    }
    catch {
        Write-Error "Port $Port is already in use. Doca will not stop or replace the existing process."
        return $false
    }
    finally {
        $listener.Stop()
    }
}

if (!(Test-PortAvailable -Port 3000)) { exit 1 }

$npm = Get-Command "npm.cmd" -ErrorAction SilentlyContinue
if (!$npm) {
    Write-Error "Node.js and npm were not found. Install a supported Node.js release, then rerun run_frontend.ps1."
    exit 1
}

if (!(Test-Path (Join-Path $PSScriptRoot "frontend\node_modules\next\package.json"))) {
    Write-Host "Installing the locked frontend dependencies..." -ForegroundColor Cyan
    & $npm.Source ci --no-audit --no-fund
    if ($LASTEXITCODE -ne 0) {
        Write-Error "Frontend dependency installation failed. Review the npm output and retry run_frontend.ps1."
        exit 1
    }
}

$env:NEXT_TELEMETRY_DISABLED = "1"
Write-Host "=== Starting Doca frontend at http://127.0.0.1:3000 ===" -ForegroundColor Cyan
& $npm.Source run dev -- -p 3000 --hostname 127.0.0.1
