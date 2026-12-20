@echo off
chcp 65001 >nul 2>&1
setlocal enabledelayedexpansion
cd /d "%~dp0"

set "FOCAL_LANG=en"
for /f "usebackq" %%L in (`powershell -NoProfile -Command "(Get-UICulture).TwoLetterISOLanguageName" 2^>nul`) do (
    if /I "%%L"=="fr" set "FOCAL_LANG=fr"
)

echo.
echo ============================================================
if "!FOCAL_LANG!"=="fr" (
    echo   Focal - Installation automatique Windows
) else (
    echo   Focal - Automatic Windows Setup
)
echo ============================================================
echo.

:: Warn if Focal is placed inside a OneDrive synced folder
echo %CD% | findstr /I "OneDrive" >nul
if !errorlevel!==0 (
    if "!FOCAL_LANG!"=="fr" (
        echo [Focal] ATTENTION : Focal se trouve actuellement dans un dossier OneDrive :
        echo         %CD%
        echo         La synchronisation OneDrive peut verrouiller les DLL Python et casser .venv.
        echo         En cas d'échec, déplacez Focal vers C:\Focal ou %%USERPROFILE%%\Focal.
    ) else (
        echo [Focal] WARNING: Focal is currently inside a OneDrive folder:
        echo         %CD%
        echo         OneDrive syncing can lock Python DLLs and break .venv.
        echo         If setup fails, move the Focal folder to C:\Focal or %%USERPROFILE%%\Focal.
    )
    echo.
)

:: Check if an existing .venv uses a compatible Python (3.10 - 3.13)
set "NEED_VENV=0"
if not exist ".venv\Scripts\python.exe" (
    set "NEED_VENV=1"
) else (
    ".venv\Scripts\python.exe" -c "import sys; raise SystemExit(0 if (3, 10) <= sys.version_info[:2] <= (3, 13) else 1)" >nul 2>&1
    if !errorlevel! neq 0 (
        if "!FOCAL_LANG!"=="fr" (
            echo [Focal] Le .venv existant utilise une version de Python incompatible. Recréation de .venv...
        ) else (
            echo [Focal] Existing .venv uses an incompatible Python version. Recreating .venv...
        )
        rmdir /s /q ".venv" 2>nul
        set "NEED_VENV=1"
    )
)

if "!NEED_VENV!"=="1" (
    set "PY_EXE="
    for /f "usebackq tokens=1,* delims==" %%A in (`powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\ensure_python.ps1" -ProjectRoot "%CD%"`) do (
        if "%%A"=="FOCAL_PYTHON" (
            set "PY_EXE=%%B"
        ) else (
            echo %%A
        )
    )
    if "!PY_EXE!"=="" (
        echo.
        if "!FOCAL_LANG!"=="fr" (
            echo [Focal] Impossible d'obtenir une version compatible de Python ^(3.10-3.13^).
        ) else (
            echo [Focal] Setup could not obtain a compatible Python ^(3.10-3.13^).
        )
        if not "%1"=="--no-pause" pause
        exit /b 1
    )
    if "!FOCAL_LANG!"=="fr" (
        echo [Focal] Création de l'environnement virtuel ^(.venv^) avec "!PY_EXE!"...
    ) else (
        echo [Focal] Creating virtual environment ^(.venv^) using "!PY_EXE!"...
    )
    "!PY_EXE!" -m venv .venv
    if !errorlevel! neq 0 (
        if "!FOCAL_LANG!"=="fr" (
            echo [Focal] ERREUR : Échec de la création de l'environnement virtuel .venv.
        ) else (
            echo [Focal] ERROR: Failed to create virtual environment .venv.
        )
        if not "%1"=="--no-pause" pause
        exit /b 1
    )
)

if "!FOCAL_LANG!"=="fr" (
    echo [Focal] Détection du matériel et installation des dépendances minimales...
) else (
    echo [Focal] Detecting hardware and installing minimal required dependencies...
)
".venv\Scripts\python.exe" scripts\setup_runtime.py --install-deps
if !errorlevel! neq 0 (
    echo.
    if "!FOCAL_LANG!"=="fr" (
        echo [Focal] L'installation a échoué. Vérifiez les erreurs affichées ci-dessus.
        echo         Si votre réseau bloque HTTPS/TLS, essayez un autre réseau ou vérifiez votre proxy.
    ) else (
        echo [Focal] Setup failed. Check the error details above.
        echo         If your network blocks HTTPS/TLS checks, try another network or check your proxy.
    )
    if not "%1"=="--no-pause" pause
    exit /b 1
)

if not exist "data" mkdir data

if "!FOCAL_LANG!"=="fr" (
    echo [Focal] Création du raccourci Bureau avec l'icône Focal...
) else (
    echo [Focal] Creating Desktop shortcut with Focal icon...
)
powershell -NoProfile -ExecutionPolicy Bypass -File "scripts\create_windows_shortcut.ps1"
if !errorlevel! neq 0 (
    if "!FOCAL_LANG!"=="fr" (
        echo [Focal] Note : Raccourci Bureau ignoré. Vous pouvez toujours double-cliquer sur "Launch Focal.vbs".
    ) else (
        echo [Focal] Note: Desktop shortcut creation skipped. You can always double-click "Launch Focal.vbs".
    )
)

echo.
echo ============================================================
if "!FOCAL_LANG!"=="fr" (
    echo   [Focal] Installation terminée ! Tout est prêt.
) else (
    echo   [Focal] Setup complete! Everything is ready.
)
echo ============================================================
echo.
if "!FOCAL_LANG!"=="fr" (
    echo   Prochaine étape :
    echo     1. Double-cliquez sur l'icône "Focal" sur votre Bureau
    echo        ^(ou double-cliquez sur "Launch Focal.vbs" dans ce dossier^).
    echo     2. Votre navigateur ouvrira Focal automatiquement.
    echo     3. En cas de souci au démarrage, consultez : data\server.log
) else (
    echo   Next step:
    echo     1. Double-click the "Focal" icon on your Desktop
    echo        ^(or double-click "Launch Focal.vbs" in this folder^).
    echo     2. Your browser will open Focal automatically.
    echo     3. If anything ever fails to start, check: data\server.log
)
echo.
if not "%1"=="--no-pause" pause
exit /b 0
