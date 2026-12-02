@echo off
cd /d "%~dp0"
if not exist "venv\Scripts\python.exe" (
  echo venv not found. Run setup.bat from the project root first.
  pause
  exit /b 1
)
echo Starting backend on http://127.0.0.1:8000
venv\Scripts\python.exe -m uvicorn main:app --host 127.0.0.1 --port 8000 --reload
