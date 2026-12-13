@echo off
setlocal enabledelayedexpansion
cd /d "%~dp0"

set PORT=8765
set URL=http://127.0.0.1:%PORT%

:: If server is already running, just open the browser immediately
powershell -NoProfile -Command "try { Invoke-WebRequest -UseBasicParsing -TimeoutSec 1 '%URL%/api/status' | Out-Null; exit 0 } catch { exit 1 }" >nul 2>&1
if %errorlevel%==0 (
    start "" "%URL%"
    exit /b 0
)

:: First-time setup if .venv does not exist
if not exist ".venv\Scripts\python.exe" (
    echo [Focal] Creating Python virtual environment...
    where py >nul 2>&1
    if %errorlevel%==0 (
        py -3.12 -m venv .venv 2>nul || py -3.11 -m venv .venv 2>nul || py -3.10 -m venv .venv 2>nul || py -3 -m venv .venv
    ) else (
        python -m venv .venv
    )
    if not exist ".venv\Scripts\python.exe" (
        echo [Focal] ERROR: Python 3.10-3.12 is required. Download it from https://www.python.org/downloads/
        pause
        exit /b 1
    )
    echo [Focal] Detecting hardware and installing minimal required dependencies...
    .venv\Scripts\python.exe scripts\setup_runtime.py --install-deps
    if errorlevel 1 (
        echo [Focal] Setup failed. Check the messages above and ensure Python 3.10-3.12 is installed.
        pause
        exit /b 1
    )
    powershell -NoProfile -ExecutionPolicy Bypass -File "scripts\create_windows_shortcut.ps1" >nul 2>&1 || ver >nul
)

if not exist "data" mkdir data

:: Launch uvicorn silently using pythonw.exe (no console window)
start "" /b ".venv\Scripts\pythonw.exe" -m uvicorn app:app --host 127.0.0.1 --port %PORT%

:: Wait up to 15s for server readiness, then open default browser
for /L %%i in (1,1,40) do (
    powershell -NoProfile -Command "try { Invoke-WebRequest -UseBasicParsing -TimeoutSec 1 '%URL%/api/status' | Out-Null; exit 0 } catch { exit 1 }" >nul 2>&1
    if !errorlevel!==0 (
        start "" "%URL%"
        exit /b 0
    )
    timeout /t 1 /nobreak >nul
)

echo [Focal] Server took too long to start. Check your Python installation.
if not "%1"=="--silent" pause
exit /b 1
