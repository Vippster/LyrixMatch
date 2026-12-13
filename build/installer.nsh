; Installer page: offer the optional AI add-ons. The installer itself stays small; it only records
; the choice in %LOCALAPPDATA%\LyrixMatch\addons\setup-choice.json, and the app downloads, checks and
; installs the add-ons when it first opens (the same code as Settings > AI add-ons).
!include MUI2.nsh ; for MUI_HEADER_TEXT (this file is read before electron-builder includes it)
!include nsDialogs.nsh
!include LogicLib.nsh
!include "${BUILD_RESOURCES_DIR}\addon-sizes.nsh" ; download sizes, written by helper\release.py

; The uninstaller is compiled from this file too, without the page: keep its parts out of that pass.
!ifndef BUILD_UNINSTALLER
Var aiPack     ; word | line | none (empty when the page was not shown, e.g. a silent update)
Var aiVariant  ; nvidia | cpu
Var aiWord
Var aiLine
Var aiNone
Var aiNvidia
Var aiCpu

!macro customPageAfterChangeDir
  Page custom aiPageShow aiPageLeave
!macroend

Function aiPageShow
  !insertmacro MUI_HEADER_TEXT "AI add-ons (optional)" "The AI that times lyrics for you. You can add or remove it later in Settings."
  nsDialogs::Create 1018
  Pop $0
  ${NSD_CreateLabel} 0 0 100% 20u "LyrixMatch works without the AI: syncing by hand, the editors, lyrics search, export and embedding. Chosen add-ons download when the app first opens."
  Pop $0
  ${NSD_CreateRadioButton} 0 26u 100% 12u "Line and word timing"
  Pop $aiWord
  ${NSD_AddStyle} $aiWord ${WS_GROUP}
  ${NSD_CreateRadioButton} 0 40u 100% 12u "Line timing only"
  Pop $aiLine
  ${NSD_CreateRadioButton} 0 54u 100% 12u "Not now"
  Pop $aiNone
  ${NSD_CreateLabel} 0 74u 100% 10u "Run the AI on:"
  Pop $0
  ${NSD_CreateRadioButton} 0 86u 100% 12u "NVIDIA graphics card (much faster)"
  Pop $aiNvidia
  ${NSD_AddStyle} $aiNvidia ${WS_GROUP}
  ${NSD_CreateRadioButton} 0 100u 100% 12u "Any PC (processor only)"
  Pop $aiCpu
  ${NSD_CreateLabel} 0 118u 100% 20u "Download: line timing ${AI_LINE_CPU} (any PC) or ${AI_LINE_NVIDIA} (NVIDIA); word timing adds ${AI_WORD}."
  Pop $0

  ; "Not now" unless this page was already answered (Back, then Next): the AI is a big download.
  ${If} $aiPack == "line"
    ${NSD_Check} $aiLine
  ${ElseIf} $aiPack == "word"
    ${NSD_Check} $aiWord
  ${Else}
    ${NSD_Check} $aiNone
  ${EndIf}
  ; NVIDIA's driver puts nvapi.dll in the 32-bit system folder, which is what this installer sees.
  ${If} $aiVariant == "cpu"
    ${NSD_Check} $aiCpu
  ${ElseIf} $aiVariant == "nvidia"
  ${OrIf} ${FileExists} "$SYSDIR\nvapi.dll"
    ${NSD_Check} $aiNvidia
  ${Else}
    ${NSD_Check} $aiCpu
  ${EndIf}
  nsDialogs::Show
FunctionEnd

Function aiPageLeave
  ${NSD_GetState} $aiLine $0
  ${NSD_GetState} $aiNone $1
  ${If} $0 == ${BST_CHECKED}
    StrCpy $aiPack "line"
  ${ElseIf} $1 == ${BST_CHECKED}
    StrCpy $aiPack "none"
  ${Else}
    StrCpy $aiPack "word"
  ${EndIf}
  ${NSD_GetState} $aiCpu $0
  ${If} $0 == ${BST_CHECKED}
    StrCpy $aiVariant "cpu"
  ${Else}
    StrCpy $aiVariant "nvidia"
  ${EndIf}
FunctionEnd

!endif

!macro customInstall
  ${If} $aiPack == "line"
  ${OrIf} $aiPack == "word"
    ; The user's own LOCALAPPDATA (the shell-folder variable points elsewhere for an all-users install).
    ReadEnvStr $0 LOCALAPPDATA
    CreateDirectory "$0\LyrixMatch\addons"
    FileOpen $1 "$0\LyrixMatch\addons\setup-choice.json" w
    FileWrite $1 '{"pack":"$aiPack","variant":"$aiVariant"}'
    FileClose $1
  ${EndIf}
!macroend
