$Root = Split-Path -Parent $PSScriptRoot
$Desktop = [Environment]::GetFolderPath("Desktop")
if (-not $Desktop -or -not (Test-Path $Desktop)) {
    $Desktop = Join-Path $env:USERPROFILE "Desktop"
}
if (-not (Test-Path $Desktop)) {
    Write-Warning "Desktop folder not found ($Desktop). Skipping shortcut creation."
    exit 1
}

$ShortcutPath = Join-Path $Desktop "Focal.lnk"
$WshShell = New-Object -ComObject WScript.Shell
$Shortcut = $WshShell.CreateShortcut($ShortcutPath)
$Shortcut.TargetPath = Join-Path $Root "Launch Focal.vbs"
$Shortcut.WorkingDirectory = $Root
$IconPath = Join-Path $Root "assets\icon.ico"
if (Test-Path $IconPath) {
    $Shortcut.IconLocation = $IconPath
}
$Shortcut.Description = "Focal - Local AI Photo Search"
$Shortcut.Save()
Write-Host "Shortcut created on Desktop: $ShortcutPath"
