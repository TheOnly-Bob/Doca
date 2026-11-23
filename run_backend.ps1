Write-Host "=== Starting Doca FastAPI Backend Server ===" -ForegroundColor Cyan
Set-Location -Path $PSScriptRoot
& .\.venv\Scripts\python.exe -m uvicorn backend.api:app --host 127.0.0.1 --port 8000
