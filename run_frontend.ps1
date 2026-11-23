Write-Host "=== Starting Doca Next.js Frontend ===" -ForegroundColor Cyan
Set-Location -Path "$PSScriptRoot\frontend"
$env:NEXT_TELEMETRY_DISABLED = "1"
npm run dev -- -p 3000
