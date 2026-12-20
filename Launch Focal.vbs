Set fso = CreateObject("Scripting.FileSystemObject")
Set shell = CreateObject("WScript.Shell")
baseDir = fso.GetParentFolderName(WScript.ScriptFullName)
batPath = baseDir & "\Launch Focal.bat"
venvPython = baseDir & "\.venv\Scripts\python.exe"

' Show console window on first run (setup & Python check), run completely hidden afterwards
If fso.FileExists(venvPython) Then
    shell.Run """" & batPath & """ --silent", 0, False
Else
    shell.Run """" & batPath & """", 1, False
End If
