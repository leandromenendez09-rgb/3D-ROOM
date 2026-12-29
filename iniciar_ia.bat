@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo Ejecuta setup_local.bat primero.
  pause
  exit /b 1
)
".venv\Scripts\python.exe" scriptsun.py
pause
