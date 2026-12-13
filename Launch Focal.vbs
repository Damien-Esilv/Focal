Set fso = CreateObject("Scripting.FileSystemObject")
Set shell = CreateObject("WScript.Shell")
baseDir = fso.GetParentFolderName(WScript.ScriptFullName)
batPath = baseDir & "\Launch Focal.bat"
venvPythonw = baseDir & "\.venv\Scripts\pythonw.exe"

' Show console window on first run (dependency install), run completely hidden afterwards
If fso.FileExists(venvPythonw) Then
    shell.Run """" & batPath & """ --silent", 0, False
Else
    shell.Run """" & batPath & """", 1, False
End If
