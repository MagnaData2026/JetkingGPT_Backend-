@echo off
cd /d C:\Users\User\Desktop\Agent\backend
venv\Scripts\python.exe -m uvicorn main:app --host 0.0.0.0 --port 8000 --log-level info
