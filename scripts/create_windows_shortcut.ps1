$Root = Split-Path -Parent $PSScriptRoot
$Desktop = [Environment]::GetFolderPath("Desktop")
$ShortcutPath = Join-Path $Desktop "Focal.lnk"
$WshShell = New-Object -ComObject WScript.Shell
$Shortcut = $WshShell.CreateShortcut($ShortcutPath)
$Shortcut.TargetPath = Join-Path $Root "Launch Focal.vbs"
$Shortcut.WorkingDirectory = $Root
$Shortcut.IconLocation = Join-Path $Root "assets\icon.ico"
$Shortcut.Description = "Focal — Local AI Photo Search"
$Shortcut.Save()
Write-Host "Shortcut created on Desktop: $ShortcutPath"
