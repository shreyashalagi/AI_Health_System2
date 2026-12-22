@echo off
cd /d "%~dp0"
echo ====================================================
echo Starting AI Health Prediction System Development Server
echo ====================================================
set "PYTHONPATH=%~dp0venv\Lib\site-packages"
set "PY_EXE=C:\Users\DELL\AppData\Roaming\uv\python\cpython-3.15-windows-x86_64-none\python.exe"
if not exist "%PY_EXE%" set "PY_EXE=python3.15"
"%PY_EXE%" manage.py runserver 127.0.0.1:8000
pause
