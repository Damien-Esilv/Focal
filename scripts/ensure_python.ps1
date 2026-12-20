<#
.SYNOPSIS
  Ensures a compatible Python (3.10 - 3.13) is available for Focal on Windows.
  If missing or incompatible (e.g. <3.10 or 3.14+/3.15), asks the user whether to
  install Python 3.12 isolated inside Focal (.python\) or at the default dev system
  location (%LocalAppData%\Programs\Python\Python312), and downloads it automatically.
#>
param(
    [string]$ProjectRoot = (Split-Path -Parent $PSScriptRoot)
)

$ErrorActionPreference = "Stop"
$IsFr = ((Get-UICulture).TwoLetterISOLanguageName -ieq "fr")

function Msg([string]$Fr, [string]$En) {
    if ($IsFr) { return $Fr }
    return $En
}

function Test-CompatiblePython {
    param([string]$ExePath)
    if (-not $ExePath -or -not (Test-Path $ExePath)) { return $null }
    try {
        $verOut = & $ExePath -c "import sys; v=sys.version_info; print(f'{v[0]}.{v[1]}.{v[2]}|{(3,10)<=v[:2]<=(3,13)}')" 2>$null
        if ($LASTEXITCODE -ne 0 -or -not $verOut) { return $null }
        $parts = ($verOut.Trim() -split '\|')
        return @{
            Path       = $ExePath
            Version    = $parts[0]
            Compatible = ($parts[1] -eq "True")
        }
    } catch {
        return $null
    }
}

function Find-ExistingPython {
    $candidates = New-Object System.Collections.Generic.List[string]

    # 1. Focal isolated Python (.python\)
    $localPy = Join-Path $ProjectRoot ".python\python.exe"
    if (Test-Path $localPy) { $candidates.Add($localPy) }
    $localPyNested = Join-Path $ProjectRoot ".python\python\python.exe"
    if (Test-Path $localPyNested) { $candidates.Add($localPyNested) }

    # 2. Windows py launcher in preferred order: 3.12, 3.11, 3.13, 3.10
    if (Get-Command py -ErrorAction SilentlyContinue) {
        foreach ($tag in @("-3.12", "-3.11", "-3.13", "-3.10")) {
            try {
                $resolved = & py $tag -c "import sys; print(sys.executable)" 2>$null
                if ($LASTEXITCODE -eq 0 -and $resolved) {
                    $candidates.Add($resolved.Trim())
                }
            } catch {}
        }
    }

    # 3. Standard Windows user dev install paths
    $localApp = $env:LOCALAPPDATA
    if ($localApp) {
        foreach ($v in @("Python312", "Python311", "Python313", "Python310")) {
            $p = Join-Path $localApp "Programs\Python\$v\python.exe"
            if (Test-Path $p) { $candidates.Add($p) }
        }
    }

    # 4. PATH fallback (skip WindowsApps Store stub)
    foreach ($cmd in (Get-Command python -All -ErrorAction SilentlyContinue)) {
        if ($cmd.Source -and ($cmd.Source -notlike "*\WindowsApps\*")) {
            $candidates.Add($cmd.Source)
        }
    }

    $incompatibleFound = $null
    $seen = @{}
    foreach ($cand in $candidates) {
        if ($seen.ContainsKey($cand)) { continue }
        $seen[$cand] = $true
        $info = Test-CompatiblePython $cand
        if ($info) {
            if ($info.Compatible) { return @{ Found = $info; Incompatible = $null } }
            if (-not $incompatibleFound) { $incompatibleFound = $info }
        }
    }

    # Check if default `py -3` exists with an incompatible version (e.g. 3.14 / 3.15)
    if (-not $incompatibleFound -and (Get-Command py -ErrorAction SilentlyContinue)) {
        try {
            $resolved = & py -3 -c "import sys; print(sys.executable)" 2>$null
            if ($LASTEXITCODE -eq 0 -and $resolved) {
                $info = Test-CompatiblePython $resolved.Trim()
                if ($info -and -not $info.Compatible) { $incompatibleFound = $info }
            }
        } catch {}
    }

    return @{ Found = $null; Incompatible = $incompatibleFound }
}

function Install-IsolatedPython312 {
    $destDir = Join-Path $ProjectRoot ".python"
    $arch = if ($env:PROCESSOR_ARCHITECTURE -eq "ARM64") { "aarch64" } else { "x86_64" }
    Write-Host (Msg "[Focal] Téléchargement de Python 3.12 isolé ($arch) dans $destDir ..." "[Focal] Downloading standalone Python 3.12 ($arch) into $destDir ...") -ForegroundColor Cyan

    $headers = @{ "User-Agent" = "Focal-Installer"; "Accept" = "application/vnd.github+json" }
    $release = Invoke-RestMethod -Uri "https://api.github.com/repos/astral-sh/python-build-standalone/releases/latest" -Headers $headers -TimeoutSec 20
    $pattern = "^cpython-3\.12\.\d+\+\d+-$arch-pc-windows-msvc-install_only\.tar\.gz$"
    $asset = $release.assets | Where-Object { $_.name -match $pattern } | Select-Object -First 1
    if (-not $asset) {
        throw "Could not find standalone Python 3.12 archive for Windows $arch."
    }

    $tmpTar = Join-Path $env:TEMP ("focal-" + $asset.name)
    Invoke-WebRequest -UseBasicParsing -Uri $asset.browser_download_url -OutFile $tmpTar -TimeoutSec 180
    if (Test-Path $destDir) { Remove-Item -Recurse -Force $destDir }
    New-Item -ItemType Directory -Force -Path $destDir | Out-Null

    & tar -xzf $tmpTar -C $destDir
    Remove-Item -Force $tmpTar -ErrorAction SilentlyContinue

    $pyExe = Join-Path $destDir "python\python.exe"
    if (-not (Test-Path $pyExe)) { $pyExe = Join-Path $destDir "python.exe" }
    if (-not (Test-Path $pyExe)) {
        throw "Standalone Python extraction succeeded but python.exe was not found in $destDir."
    }
    return $pyExe
}

function Install-SystemPython312 {
    Write-Host (Msg "[Focal] Installation de Python 3.12 à l'emplacement dev Windows par défaut (%LocalAppData%\Programs\Python\Python312)..." "[Focal] Installing Python 3.12 at the default Windows dev location (%LocalAppData%\Programs\Python\Python312)...") -ForegroundColor Cyan
    $installed = $false

    if (Get-Command winget -ErrorAction SilentlyContinue) {
        Write-Host (Msg "[Focal] Utilisation de winget (Python.Python.3.12)..." "[Focal] Using winget (Python.Python.3.12)...")
        & winget install -e --id Python.Python.3.12 --scope user --accept-package-agreements --accept-source-agreements --silent
        if ($LASTEXITCODE -eq 0) { $installed = $true }
    }

    if (-not $installed) {
        $archSuffix = if ($env:PROCESSOR_ARCHITECTURE -eq "ARM64") { "arm64" } else { "amd64" }
        $pyUrl = "https://www.python.org/ftp/python/3.12.9/python-3.12.9-$archSuffix.exe"
        $installer = Join-Path $env:TEMP "focal-python-3.12.9-$archSuffix.exe"
        Write-Host (Msg "[Focal] Téléchargement de l'installeur officiel Python 3.12 depuis python.org..." "[Focal] Downloading official Python 3.12 installer from python.org...")
        Invoke-WebRequest -UseBasicParsing -Uri $pyUrl -OutFile $installer -TimeoutSec 180
        Write-Host (Msg "[Focal] Lancement de l'installeur officiel Python 3.12..." "[Focal] Running official Python 3.12 installer...")
        $proc = Start-Process -FilePath $installer -ArgumentList "/quiet", "InstallAllUsers=0", "PrependPath=1", "Include_launcher=1", "Include_test=0" -Wait -PassThru
        Remove-Item -Force $installer -ErrorAction SilentlyContinue
        if ($proc.ExitCode -ne 0) {
            throw (Msg "L'installeur officiel Python s'est terminé avec le code $($proc.ExitCode)." "Official Python installer exited with code $($proc.ExitCode).")
        }
    }

    # Refresh PATH and re-scan
    $env:PATH = [Environment]::GetEnvironmentVariable("PATH", "Machine") + ";" + [Environment]::GetEnvironmentVariable("PATH", "User")
    $rescan = Find-ExistingPython
    if ($rescan.Found) { return $rescan.Found.Path }
    $defaultPath = Join-Path $env:LOCALAPPDATA "Programs\Python\Python312\python.exe"
    if (Test-Path $defaultPath) { return $defaultPath }
    throw (Msg "Python 3.12 a été installé mais n'a pas pu être détecté automatiquement. Rouvrez le Terminal et relancez install.bat." "Python 3.12 was installed, but could not be located automatically. Please reopen Terminal and re-run install.bat.")
}

$scan = Find-ExistingPython
if ($scan.Found) {
    Write-Host (Msg "[Focal] Python compatible trouvé : $($scan.Found.Version) ($($scan.Found.Path))" "[Focal] Compatible Python found: $($scan.Found.Version) ($($scan.Found.Path))") -ForegroundColor Green
    Write-Output "FOCAL_PYTHON=$($scan.Found.Path)"
    exit 0
}

Write-Host ""
if ($scan.Incompatible) {
    Write-Host (Msg "[Focal] Version de Python incompatible détectée : $($scan.Incompatible.Version) ($($scan.Incompatible.Path))" "[Focal] Incompatible Python version detected: $($scan.Incompatible.Version) ($($scan.Incompatible.Path))") -ForegroundColor Yellow
    Write-Host (Msg "[Focal] Focal nécessite Python 3.10 à 3.13 (3.12 recommandé) pour les librairies IA précompilées." "[Focal] Focal requires Python 3.10 to 3.13 (3.12 recommended) for prebuilt AI wheels.") -ForegroundColor Yellow
} else {
    Write-Host (Msg "[Focal] Python n'est pas encore installé sur cet ordinateur." "[Focal] Python is not installed on this computer yet.") -ForegroundColor Yellow
    Write-Host (Msg "[Focal] Focal peut télécharger et installer Python 3.12 automatiquement pour vous." "[Focal] Focal can download and install Python 3.12 automatically for you.") -ForegroundColor Yellow
}

Write-Host ""
Write-Host (Msg "Où souhaitez-vous installer Python 3.12 ?" "Where would you like to install Python 3.12?") -ForegroundColor White
Write-Host (Msg "  [1] Uniquement dans Focal (.python\) - Isolé, ne touche pas au PATH système (Recommandé)" "  [1] Inside Focal only (.python\)     - Isolated, never touches your system PATH (Recommended)")
Write-Host (Msg "  [2] Emplacement dev Windows standard - %LocalAppData%\Programs\Python\Python312 (réutilisable via py -3.12)" "  [2] Default Windows dev location     - %LocalAppData%\Programs\Python\Python312 (reusable in other projects via py -3.12)")
Write-Host (Msg "  [3] Annuler" "  [3] Cancel")
Write-Host ""
$choice = Read-Host (Msg "Votre choix [1/2/3] (par défaut : 1)" "Your choice [1/2/3] (default: 1)")
if ([string]::IsNullOrWhiteSpace($choice)) { $choice = "1" }

try {
    if ($choice -eq "1") {
        $chosenPy = Install-IsolatedPython312
    } elseif ($choice -eq "2") {
        $chosenPy = Install-SystemPython312
    } else {
        Write-Host (Msg "[Focal] Installation annulée. Vous pouvez installer Python 3.12 depuis https://www.python.org/downloads/" "[Focal] Installation cancelled. You can install Python 3.12 manually from https://www.python.org/downloads/")
        exit 2
    }
} catch {
    Write-Host (Msg "[Focal] ERREUR : Le téléchargement automatique de Python a échoué : $_" "[Focal] ERROR: Automatic Python download failed: $_") -ForegroundColor Red
    Write-Host (Msg "[Focal] Vous pouvez installer Python 3.12 manuellement depuis https://www.python.org/downloads/ (cochez 'Add Python to PATH') puis relancer install.bat." "[Focal] You can install Python 3.12 manually from https://www.python.org/downloads/ (check 'Add Python to PATH') then re-run install.bat.") -ForegroundColor Yellow
    exit 1
}

$verified = Test-CompatiblePython $chosenPy
if (-not $verified -or -not $verified.Compatible) {
    Write-Host (Msg "[Focal] ERREUR : Le Python installé dans $chosenPy n'a pas passé la vérification." "[Focal] ERROR: Installed Python at $chosenPy failed verification.") -ForegroundColor Red
    exit 1
}

Write-Host (Msg "[Focal] Python $($verified.Version) prêt : $($verified.Path)" "[Focal] Python $($verified.Version) ready: $($verified.Path)") -ForegroundColor Green
Write-Output "FOCAL_PYTHON=$($verified.Path)"
exit 0
