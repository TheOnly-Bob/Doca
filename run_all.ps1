Write-Host "=== Launching Doca ( دوكا ) 5+5 Full Stack ===" -ForegroundColor Green
$backendProcess = Start-Process powershell -ArgumentList "-NoExit", "-File", "$PSScriptRoot\run_backend.ps1" -PassThru
$frontendProcess = Start-Process powershell -ArgumentList "-NoExit", "-File", "$PSScriptRoot\run_frontend.ps1" -PassThru

Write-Host "Backend PID: $($backendProcess.Id)" -ForegroundColor Yellow
Write-Host "Frontend PID: $($frontendProcess.Id)" -ForegroundColor Yellow
Write-Host "Doca will be reachable at http://localhost:3000" -ForegroundColor Cyan
