@echo off
cd /d "%~dp0"
py -3.11 scripts\setup.py --cuda
if errorlevel 1 echo Error al instalar. Revisa Python 3.11 y los controladores NVIDIA.
pause
