@echo off
cd /d "%~dp0"
py -3.11 scripts\setup.py %*
if errorlevel 1 (
  echo Instala Python 3.11 y comprueba la conexion a Internet.
  pause
  exit /b 1
)
pause
