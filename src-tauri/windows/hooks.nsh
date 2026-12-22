; During an update, Focal starts this installer and then exits. The installer checks at once whether Focal is
; running, and Windows may refuse access to a process that is still closing: "Insufficient permissions to close
; Focal". So wait until its .exe is free (Windows refuses to open a running .exe for writing), at most 20 s.
!macro NSIS_HOOK_PREINSTALL
  ${If} $UpdateMode = 1
  ${AndIf} ${FileExists} "$INSTDIR\${MAINBINARYNAME}.exe"
    Push $R0
    Push $R1
    ${For} $R1 1 80
      ClearErrors
      FileOpen $R0 "$INSTDIR\${MAINBINARYNAME}.exe" a
      ${IfNot} ${Errors}
        FileClose $R0
        ${ExitFor}
      ${EndIf}
      Sleep 250
    ${Next}
    ClearErrors
    Pop $R1
    Pop $R0
  ${EndIf}
!macroend
