@echo off
setlocal enabledelayedexpansion
cd /d "%~dp0"

echo [Focal] Searching for Python 3.10-3.12...
set "VENV_CREATED=0"
if not exist ".venv\Scripts\python.exe" (
    where py >nul 2>&1
    if !errorlevel!==0 (
        py -3.12 -m venv .venv 2>nul || py -3.11 -m venv .venv 2>nul || py -3.10 -m venv .venv 2>nul || py -3 -m venv .venv
    ) else (
        python -m venv .venv
    )
    if not exist ".venv\Scripts\python.exe" (
        echo [Focal] ERROR: Python 3.10-3.12 is required. Download it from https://www.python.org/downloads/
        pause
        exit /b 1
    )
    set "VENV_CREATED=1"
)

.venv\Scripts\python.exe -c "import sys; raise SystemExit(0 if (3, 10) <= sys.version_info[:2] <= (3, 12) else 1)" >nul 2>&1
if errorlevel 1 (
    echo [Focal] WARNING: Existing .venv Python version is outside 3.10-3.12.
)

echo [Focal] Detecting hardware and installing minimal required dependencies...
.venv\Scripts\python.exe scripts\setup_runtime.py --install-deps
if errorlevel 1 (
    echo [Focal] Setup failed. Check the messages above and ensure Python 3.10-3.12 is installed.
    pause
    exit /b 1
)

if not exist "data" mkdir data

echo [Focal] Creating Desktop shortcut with Focal icon...
powershell -NoProfile -ExecutionPolicy Bypass -File "scripts\create_windows_shortcut.ps1"
if errorlevel 1 (
    echo [Focal] Note: Desktop shortcut creation skipped. You can always double-click "Launch Focal.vbs".
)

echo.
echo [Focal] Setup complete!
echo   Double-click the "Focal" shortcut on your Desktop (or "Launch Focal.vbs" in this folder).
pause
