@echo off
setlocal enabledelayedexpansion
cd /d "%~dp0"

set "PORT=8765"
set "URL=http://127.0.0.1:%PORT%"
set "SILENT=0"
if /I "%~1"=="--silent" set "SILENT=1"

:: If server is already running, open the browser immediately
powershell -NoProfile -Command "try { $r = Invoke-WebRequest -UseBasicParsing -TimeoutSec 2 '%URL%/api/status'; if ($r.StatusCode -eq 200) { exit 0 } else { exit 1 } } catch { exit 1 }" >nul 2>&1
if !errorlevel!==0 (
    start "" "%URL%"
    exit /b 0
)

:: First-time setup if .venv does not exist (delegates to install.bat as single source of truth)
if not exist ".venv\Scripts\python.exe" (
    call "%~dp0install.bat" --no-pause
    if !errorlevel! neq 0 (
        if "!SILENT!"=="1" (
            powershell -NoProfile -Command "Add-Type -AssemblyName System.Windows.Forms; [System.Windows.Forms.MessageBox]::Show('Focal setup failed. Please run install.bat to see the full error details.', 'Focal', 'OK', 'Error')" >nul 2>&1
        ) else (
            pause
        )
        exit /b 1
    )
)

if not exist "data" mkdir data

:: Launch Focal silently via run_server.py (redirects stdout/stderr to data\server.log so pythonw.exe never crashes)
set "PY_RUNNER=.venv\Scripts\pythonw.exe"
if not exist "!PY_RUNNER!" set "PY_RUNNER=.venv\Scripts\python.exe"
start "" /b "!PY_RUNNER!" "scripts\run_server.py" --port %PORT% --headless

:: Single fast PowerShell readiness poll (300ms interval, up to 25s)
powershell -NoProfile -Command "$deadline = (Get-Date).AddSeconds(25); while ((Get-Date) -lt $deadline) { try { $r = Invoke-WebRequest -UseBasicParsing -TimeoutSec 2 '%URL%/api/status'; if ($r.StatusCode -eq 200) { exit 0 } } catch {}; Start-Sleep -Milliseconds 300 }; exit 1" >nul 2>&1
if !errorlevel!==0 (
    start "" "%URL%"
    exit /b 0
)

echo [Focal] Server failed to start within 25s. Check data\server.log for crash details.
if "!SILENT!"=="1" (
    powershell -NoProfile -Command "Add-Type -AssemblyName System.Windows.Forms; [System.Windows.Forms.MessageBox]::Show('Focal could not start the local server.' + [Environment]::NewLine + [Environment]::NewLine + 'Check data\server.log inside your Focal folder for the exact error.', 'Focal - Launch Error', 'OK', 'Warning')" >nul 2>&1
) else (
    pause
)
exit /b 1
