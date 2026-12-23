$ErrorActionPreference = "Stop"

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
            Write-Host "Port $Port is already in use by $($owners -join ', '). Nothing was stopped or changed." -ForegroundColor Yellow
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
        Write-Host "Port $Port is already in use. Nothing was stopped or changed." -ForegroundColor Yellow
        return $false
    }
    finally {
        $listener.Stop()
    }
}

if (!(Test-PortAvailable -Port 8000) -or !(Test-PortAvailable -Port 3000)) {
    Write-Error "Doca needs ports 8000 (backend) and 3000 (frontend). Stop the occupying app yourself, or configure a coordinated port change."
    exit 1
}

Write-Host "=== Starting Doca for Tunisian universities ===" -ForegroundColor Green
$backendArgs = @("-NoExit", "-ExecutionPolicy", "Bypass", "-File", "`"$PSScriptRoot\run_backend.ps1`"")
$frontendArgs = @("-NoExit", "-ExecutionPolicy", "Bypass", "-File", "`"$PSScriptRoot\run_frontend.ps1`"")
$backendProcess = Start-Process -FilePath "powershell.exe" -ArgumentList $backendArgs -PassThru
$frontendProcess = Start-Process -FilePath "powershell.exe" -ArgumentList $frontendArgs -PassThru

Write-Host "Backend process: $($backendProcess.Id) (http://127.0.0.1:8000)" -ForegroundColor Yellow
Write-Host "Frontend process: $($frontendProcess.Id) (http://127.0.0.1:3000)" -ForegroundColor Yellow
Write-Host "The app's readiness panel will explain any missing local model or regulation data." -ForegroundColor Cyan
