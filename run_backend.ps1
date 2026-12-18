$ErrorActionPreference = "Stop"
Set-Location -Path $PSScriptRoot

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

if (!(Test-PortAvailable -Port 8000)) { exit 1 }

$pythonExe = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
if (!(Test-Path $pythonExe)) {
    $pythonLauncher = Get-Command "py.exe" -ErrorAction SilentlyContinue
    if ($pythonLauncher) {
        & $pythonLauncher.Source -3 -m venv (Join-Path $PSScriptRoot ".venv")
    }
    else {
        $pythonCommand = Get-Command "python.exe" -ErrorAction SilentlyContinue
        if (!$pythonCommand) {
            Write-Error "Python 3 was not found. Install Python 3, then rerun run_backend.ps1."
            exit 1
        }
        & $pythonCommand.Source -m venv (Join-Path $PSScriptRoot ".venv")
    }
    if ($LASTEXITCODE -ne 0 -or !(Test-Path $pythonExe)) {
        Write-Error "Could not create the local Python environment at .venv. Check that Python's venv support is installed."
        exit 1
    }
}

& $pythonExe -c "import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)"
if ($LASTEXITCODE -ne 0) {
    Write-Error "Doca requires Python 3.10 or newer. Install a supported Python version and recreate .venv."
    exit 1
}

$moduleCheck = "import importlib.util,sys; names=['fastapi','uvicorn','chromadb','sentence_transformers','sse_starlette','yaml','requests','streamlit','tabulate','fitz','pytesseract','PIL','numpy','bs4']; missing=[name for name in names if importlib.util.find_spec(name) is None]; print('Missing Python packages: ' + ', '.join(missing)) if missing else None; sys.exit(bool(missing))"
& $pythonExe -c $moduleCheck
if ($LASTEXITCODE -ne 0) {
    Write-Host "Installing Doca's declared Python dependencies into .venv..." -ForegroundColor Cyan
    & $pythonExe -m pip install -r (Join-Path $PSScriptRoot "requirements.txt")
    if ($LASTEXITCODE -ne 0) {
        Write-Error "Python dependency installation failed. Review the pip output and retry run_backend.ps1."
        exit 1
    }
}

Write-Host "=== Starting Doca local API at http://127.0.0.1:8000 ===" -ForegroundColor Cyan
& $pythonExe -m uvicorn backend.api:app --host 127.0.0.1 --port 8000
