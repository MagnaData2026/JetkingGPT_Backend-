Set-Location $PSScriptRoot

if (-not (Test-Path "venv\Scripts\python.exe")) {
    Write-Error "venv not found. Run setup.bat from the project root first."
    exit 1
}

Write-Host "Starting backend on http://127.0.0.1:8000"
& ".\venv\Scripts\python.exe" -m uvicorn main:app --host 127.0.0.1 --port 8000 --reload
